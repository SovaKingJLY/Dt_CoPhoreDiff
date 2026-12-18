import contextlib
import copy
import math
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from .warmup import GradualWarmupScheduler


def clean_state_dict_key(key: str) -> str:
    """Strip torch.compile '_orig_mod.' prefixes from parameter/buffer keys."""
    return key.replace('._orig_mod.', '.').replace('_orig_mod.', '')


class ModelEMA:
    """Exponential Moving Average of model parameters only (buffers stay exact; compile & DDP safe)."""

    def __init__(self, model, decay=0.999, warmup_steps=True):
        self.decay = float(decay)
        if not 0.0 < self.decay < 1.0:
            raise ValueError(f'EMA decay must be in (0, 1), got {self.decay}')
        self.warmup_steps = bool(warmup_steps)
        self.num_updates = 0
        self.shadow = {}
        with torch.no_grad():
            for k, p in model.named_parameters():
                ck = clean_state_dict_key(k)
                self.shadow[ck] = p.detach().clone().float() if p.is_floating_point() else p.detach().clone()

    def _effective_decay(self):
        if not self.warmup_steps:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = self._effective_decay()
        one_minus_d = 1.0 - d
        for k, p in model.named_parameters():
            ck = clean_state_dict_key(k)
            if ck not in self.shadow:
                self.shadow[ck] = p.detach().clone().float() if p.is_floating_point() else p.detach().clone()
            elif p.is_floating_point():
                self.shadow[ck].mul_(d).add_(p.detach().float(), alpha=one_minus_d)
            else:
                self.shadow[ck].copy_(p.detach())

    def state_dict(self, model=None):
        """Return inference-ready state_dict (EMA parameters + exact unsmoothed model buffers)."""
        if model is None:
            return {k: v.clone() for k, v in self.shadow.items()}
        out = {}
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ck = clean_state_dict_key(k)
                if ck in self.shadow:
                    out[ck] = self.shadow[ck].to(dtype=v.dtype).clone()
                else:
                    out[ck] = v.detach().clone()
        return out

    def full_state_dict(self):
        return {
            'decay': self.decay,
            'warmup_steps': self.warmup_steps,
            'num_updates': self.num_updates,
            'shadow': {k: v.clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state):
        if isinstance(state, dict) and 'shadow' in state and 'num_updates' in state:
            self.decay = float(state.get('decay', self.decay))
            self.warmup_steps = bool(state.get('warmup_steps', self.warmup_steps))
            self.num_updates = int(state['num_updates'])
            raw = state['shadow']
        else:
            raw = state
        for k, v in raw.items():
            ck = clean_state_dict_key(k)
            if ck in self.shadow:
                self.shadow[ck].copy_(v.to(device=self.shadow[ck].device, dtype=self.shadow[ck].dtype))

    @contextlib.contextmanager
    def average_parameters(self, model):
        """Temporarily copy EMA parameters into model in-place (buffers untouched; compile & DDP safe)."""
        param_backups = {}
        with torch.no_grad():
            for k, p in model.named_parameters():
                ck = clean_state_dict_key(k)
                if ck in self.shadow:
                    param_backups[k] = p.data.clone()
                    p.data.copy_(self.shadow[ck].to(device=p.device, dtype=p.dtype))
        try:
            yield model
        finally:
            with torch.no_grad():
                for k, p in model.named_parameters():
                    if k in param_backups:
                        p.data.copy_(param_backups[k])


class WarmupCosineLR(torch.optim.lr_scheduler._LRScheduler):
    """Pickle-safe linear warmup followed by cosine decay to min_lr."""

    def __init__(self, optimizer, warmup_iters=2000, total_iters=250000, min_lr=1e-5, last_epoch=-1):
        self.warmup_iters = max(0, int(warmup_iters))
        self.total_iters = max(self.warmup_iters + 1, int(total_iters))
        self.min_lr = float(min_lr)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        step = self.last_epoch
        lrs = []
        for base_lr in self.base_lrs:
            min_ratio = min(1.0, max(0.0, self.min_lr / max(float(base_lr), 1e-12)))
            if self.warmup_iters > 0 and step < self.warmup_iters:
                scale = float(step + 1) / float(self.warmup_iters)
            else:
                progress = min(
                    1.0,
                    max(0.0, float(step - self.warmup_iters) / float(max(self.total_iters - self.warmup_iters, 1))),
                )
                scale = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
            lrs.append(base_lr * scale)
        return lrs


#customize exp lr scheduler with min lr
class ExponentialLR_with_minLr(torch.optim.lr_scheduler.ExponentialLR):
    def __init__(self, optimizer, gamma, min_lr=1e-4, last_epoch=-1, verbose=False):
        self.gamma = gamma    
        self.min_lr = min_lr
        super(ExponentialLR_with_minLr, self).__init__(optimizer, gamma, last_epoch, verbose)    
        
    def get_lr(self):
        if not self._get_lr_called_within_step:
            warnings.warn("To get the last learning rate computed by the scheduler, "
                          "please use `get_last_lr()`.", UserWarning)

        if self.last_epoch == 0:
            return self.base_lrs
        return [max(group['lr'] * self.gamma, self.min_lr)
                for group in self.optimizer.param_groups]

    def _get_closed_form_lr(self):
        return [max(base_lr * self.gamma ** self.last_epoch, self.min_lr)
                for base_lr in self.base_lrs]


def repeat_data(data: Data, num_repeat) -> Batch:
    datas = [copy.deepcopy(data) for i in range(num_repeat)]
    return Batch.from_data_list(datas)


def repeat_batch(batch: Batch, num_repeat) -> Batch:
    datas = batch.to_data_list()
    new_data = []
    for i in range(num_repeat):
        new_data += copy.deepcopy(datas)
    return Batch.from_data_list(new_data)


def inf_iterator(iterable):
    iterator = iterable.__iter__()
    while True:
        try:
            yield iterator.__next__()
        except StopIteration:
            iterator = iterable.__iter__()


def get_optimizer(cfg, model):
    if cfg.type == 'adam':
        return torch.optim.Adam(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(cfg.beta1, cfg.beta2, )
        )
    elif cfg.type == 'adamw':
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(cfg.beta1, cfg.beta2, )
        )
    else:
        raise NotImplementedError('Optimizer not supported: %s' % cfg.type)


def get_scheduler(cfg, optimizer):
    if cfg.type == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=cfg.factor,
            patience=cfg.patience,
            min_lr=cfg.min_lr
        )
    elif cfg.type == 'warmup_plateau':
        return GradualWarmupScheduler(
            optimizer,
            multiplier = cfg.multiplier,
            total_epoch = cfg.total_epoch,
            after_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                factor=cfg.factor,
                patience=cfg.patience,
                min_lr=cfg.min_lr
            )
        )
    elif cfg.type == 'expmin':
        return ExponentialLR_with_minLr(
            optimizer,
            gamma=cfg.factor,
            min_lr=cfg.min_lr,
        )
    elif cfg.type == 'expmin_milestone':
        gamma = np.exp(np.log(cfg.factor) / cfg.milestone)
        return ExponentialLR_with_minLr(
            optimizer,
            gamma=gamma,
            min_lr=cfg.min_lr,
        )
    elif cfg.type == 'warmup_cosine':
        return WarmupCosineLR(
            optimizer,
            warmup_iters=getattr(cfg, 'warmup_iters', 2000),
            total_iters=getattr(cfg, 'total_iters', 250000),
            min_lr=getattr(cfg, 'min_lr', 1e-5),
        )
    else:
        raise NotImplementedError('Scheduler not supported: %s' % cfg.type)

