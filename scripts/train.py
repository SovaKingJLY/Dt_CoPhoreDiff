import contextlib
import json
import random
import sys
import os
import shutil
import argparse
import numpy as np
sys.path.append('.')
if '--compile-blocks' in sys.argv:
    os.environ.setdefault('COPHOREDIFF_NATIVE_SCATTER', '1')

from tqdm import tqdm
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
torch.multiprocessing.set_sharing_strategy('file_system')
from sklearn.metrics import roc_auc_score
from torch.nn.utils import clip_grad_norm_
import torch.utils.tensorboard
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose

from models.model import DiffGui
from utils.phore_data import phore_loss_args
from utils.phore_prior import CountPrior
import utils.transforms as transforms
from utils.dataset import get_dataset
from utils.misc import *
from utils.train_utils import *


def get_auroc(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    classes = np.unique(y_true)
    sum_auroc = 0
    for c in classes:
        y_pred_class = np.nan_to_num(y_pred[:, c], nan=0, posinf=1e10, neginf=-1e10)
        auroc = roc_auc_score((y_true == c).astype(int), y_pred_class, multi_class='ovr', labels=[c])
        sum_auroc += auroc * np.sum(y_true == c)
    avg_auroc = sum_auroc / len(y_true)
    return avg_auroc

class _DDPLossWrapper(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, **kwargs):
        return self.module.get_loss(**kwargs)


def ddp_inf_iterator(loader, sampler=None):
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1


def train(args, config, model, train_iterator, optimizer, scaler, logger, writer, it,
          raw_model=None, is_main=True, ema=None, per_iter_scheduler=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    is_ddp_model = hasattr(model, 'module') and hasattr(model.module, 'module')
    if raw_model is None:
        raw_model = model.module.module if is_ddp_model else model
    batch = next(train_iterator).to(args.device)
    batch_size = batch.num_graphs

    batch_logp = torch.tensor([float(item) for item in batch.logp], device=args.device).unsqueeze(-1)
    batch_tpsa = torch.tensor([float(item) for item in batch.tpsa], device=args.device).unsqueeze(-1)
    batch_sa = torch.tensor([float(item) for item in batch.sa], device=args.device).unsqueeze(-1)
    batch_qed = torch.tensor([float(item) for item in batch.qed], device=args.device).unsqueeze(-1)
    batch_aff = torch.tensor([float(item) for item in batch.aff], device=args.device).unsqueeze(-1)
    batch_lab = torch.cat((batch_logp, batch_tpsa, batch_sa, batch_qed, batch_aff), dim=1)
    batch_lab[np.where(np.random.rand(batch_size)<config.train.threshold)] = 0
    
    protein_noise = torch.randn_like(batch.protein_pos) * config.train.pos_noise_std
    pos_noise = torch.randn_like(batch.ligand_pos) * config.train.pos_noise_std
    loss_kwargs = dict(
        protein_node = batch.protein_atom_feat.float(), 
        protein_pos = batch.protein_pos + protein_noise, 
        protein_batch = batch.protein_element_batch,
        ligand_node = batch.ligand_atom_feat_full,
        ligand_pos = batch.ligand_pos + pos_noise,
        ligand_batch = batch.ligand_element_batch,
        halfedge_type = batch.ligand_halfedge_type,
        halfedge_index = batch.ligand_halfedge_index,
        halfedge_batch = batch.ligand_halfedge_type_batch,
        num_mol = batch.num_graphs,
        batch_lab = batch_lab,
        **phore_loss_args(raw_model, batch)
    )
    with torch.autocast(device_type='cuda', dtype=torch.float32, enabled=config.train.use_amp):
        if is_ddp_model:
            loss_dict, _ = model(**loss_kwargs)
        else:
            loss_dict, _ = model.get_loss(**loss_kwargs)
    loss = loss_dict['loss']
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    orig_grad_norm = clip_grad_norm_(raw_model.parameters(), config.train.max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    if per_iter_scheduler is not None:
        per_iter_scheduler.step()
    if ema is not None:
        ema.update(raw_model)
    if torch.cuda.is_available():
        total_mem = torch.cuda.get_device_properties(args.device).total_memory
        if torch.cuda.memory_reserved(args.device) > int(total_mem * 0.72):
            torch.cuda.empty_cache()

    if is_main and it % config.train.train_report_iter == 0:
        log_info = '[Train] Iter %d | ' % it + ' | '.join([
        '%s: %.6f' % (k, v.item()) for k, v in loss_dict.items()
    ])
        logger.info(log_info)
        for k, v in loss_dict.items():
            writer.add_scalar('train/%s' % k, v.item(), it)
        writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], it)
        writer.add_scalar('train/grad', orig_grad_norm, it)
        writer.flush()

@contextlib.contextmanager
def _fixed_rng_context(enabled, seed, device):
    """Temporarily switch RNG to a fixed seed for low-variance validation and restore afterward."""
    if not enabled:
        yield
        return
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    use_cuda = torch.cuda.is_available() and str(device).startswith('cuda')
    cuda_state = torch.cuda.get_rng_state(device) if use_cuda else None
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if use_cuda:
            torch.cuda.manual_seed(seed)
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)
        if use_cuda and cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)


def validate(args, config, model, val_loader, scheduler, logger, writer, it):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    sum_n =  0   # num of loss
    sum_loss_dict = {} 
    all_pred_v, all_true_v = [], []
    all_pred_half_e, all_true_half_e = [], []
    phore_recovery_rows = []
    low_t_lig_mse, mid_t_lig_mse, high_t_lig_mse = [], [], []
    fixed_val_seed = bool(getattr(config.train, 'fixed_val_seed', False))
    val_seed = int(getattr(config.train, 'val_seed', int(config.train.seed) + 10000))
    with _fixed_rng_context(fixed_val_seed, val_seed, args.device):
        with torch.no_grad():
            model.eval()
            for batch in tqdm(val_loader, desc='Validate'):
                batch = batch.to(args.device)
                batch_size = batch.num_graphs

                batch_logp = torch.tensor([float(item) for item in batch.logp], device=args.device).unsqueeze(-1)
                batch_tpsa = torch.tensor([float(item) for item in batch.tpsa], device=args.device).unsqueeze(-1)
                batch_sa = torch.tensor([float(item) for item in batch.sa], device=args.device).unsqueeze(-1)
                batch_qed = torch.tensor([float(item) for item in batch.qed], device=args.device).unsqueeze(-1)
                batch_aff = torch.tensor([float(item) for item in batch.aff], device=args.device).unsqueeze(-1)
                batch_lab = torch.cat((batch_logp, batch_tpsa, batch_sa, batch_qed, batch_aff), dim=1)
                batch_lab[np.where(np.random.rand(batch_size)<config.train.threshold)] = 0

                with torch.autocast(device_type='cuda', dtype=torch.float32, enabled=config.train.use_amp):
                    loss_dict, pred_dict = model.get_loss(
                        protein_node = batch.protein_atom_feat.float(), 
                        protein_pos = batch.protein_pos, 
                        protein_batch = batch.protein_element_batch,
                        ligand_node = batch.ligand_atom_feat_full,
                        ligand_pos = batch.ligand_pos,
                        ligand_batch = batch.ligand_element_batch,
                        halfedge_type = batch.ligand_halfedge_type,
                        halfedge_index = batch.ligand_halfedge_index,
                        halfedge_batch = batch.ligand_halfedge_type_batch,
                        num_mol = batch.num_graphs,
                        batch_lab = batch_lab,
                        **phore_loss_args(model, batch)
                    )
                if model.phore_enabled:
                    dir_keys = (
                        'phore_direction_mse', 'phore_direction_cosine_error',
                        'phore_direction_valid_accuracy', 'phore_direction_valid_count',
                    ) if model.phore_direction_enabled else ()
                    for graph in range(batch.num_graphs):
                        row = dict(iteration=it, sample_id=batch.sample_id[graph])
                        for key in ('phore_timestep', 'phore_pos_mse', 'phore_type_mse',
                                    'phore_type_accuracy', 'ligand_pos_mse') + dir_keys:
                            row[key] = pred_dict[key][graph].item()
                        if model.phore_direction_enabled and row['phore_direction_valid_count'] == 0:
                            row['phore_direction_cosine_error'] = None
                        if 'ligand_timestep' in pred_dict:
                            row['ligand_timestep'] = pred_dict['ligand_timestep'][graph].item()
                        t_g = row.get('ligand_timestep', row['phore_timestep'])
                        mse_g = row['ligand_pos_mse']
                        if t_g < 300:
                            low_t_lig_mse.append(mse_g)
                        elif t_g < 600:
                            mid_t_lig_mse.append(mse_g)
                        else:
                            high_t_lig_mse.append(mse_g)
                        phore_recovery_rows.append(json.dumps(row))
                elif 'timestep' in pred_dict and 'ligand_pos_mse' in pred_dict:
                    sample_ids = getattr(batch, 'sample_id', None)
                    for graph in range(batch.num_graphs):
                        t_g = pred_dict['timestep'][graph].item()
                        mse_g = pred_dict['ligand_pos_mse'][graph].item()
                        if t_g < 300:
                            low_t_lig_mse.append(mse_g)
                        elif t_g < 600:
                            mid_t_lig_mse.append(mse_g)
                        else:
                            high_t_lig_mse.append(mse_g)
                        sid = sample_ids[graph] if sample_ids is not None else str(graph)
                        phore_recovery_rows.append(json.dumps(dict(
                            iteration=it, sample_id=sid, timestep=t_g, ligand_pos_mse=mse_g
                        )))
                if len(sum_loss_dict) == 0:
                    sum_loss_dict = {k: v.item() for k, v in loss_dict.items()}
                else:
                    for key in sum_loss_dict.keys():
                        sum_loss_dict[key] += loss_dict[key].item()
                sum_n += 1
                all_pred_v.append(pred_dict["pred_ligand_node"].cpu().numpy())
                all_true_v.append(batch.ligand_atom_feat_full.cpu().numpy())
                all_pred_half_e.append(pred_dict["pred_ligand_halfedge"].cpu().numpy())
                all_true_half_e.append(batch.ligand_halfedge_type.cpu().numpy())
    
    # finish all batches
    if phore_recovery_rows and writer is not None:
        recovery_filename = 'phore_recovery.jsonl' if model.phore_enabled else 'ligand_recovery.jsonl'
        metrics_path = os.path.join(writer.log_dir, recovery_filename)
        with open(metrics_path, 'a', encoding='utf8') as handle:
            handle.write('\n'.join(phore_recovery_rows) + '\n')
    avg_loss_dict = {k: v / sum_n for k, v in sum_loss_dict.items()}
    if low_t_lig_mse:
        avg_loss_dict['lig_pos_mse_low'] = float(np.mean(low_t_lig_mse))
    if mid_t_lig_mse:
        avg_loss_dict['lig_pos_mse_mid'] = float(np.mean(mid_t_lig_mse))
    if high_t_lig_mse:
        avg_loss_dict['lig_pos_mse_high'] = float(np.mean(high_t_lig_mse))
    avg_loss = avg_loss_dict['loss']
    # update lr scheduler (only for validation-stepped schedulers; warmup_cosine steps per iteration)
    if scheduler is not None and config.train.scheduler.type != 'warmup_cosine':
        if config.train.scheduler.type == 'plateau':
            scheduler.step(avg_loss)
        elif config.train.scheduler.type == 'warmup_plateau':
            scheduler.step_ReduceLROnPlateau(avg_loss)
        else:
            scheduler.step()

    atom_auroc = get_auroc(np.concatenate(all_true_v), np.concatenate(all_pred_v, axis=0))
    bond_auroc = get_auroc(np.concatenate(all_true_half_e), np.concatenate(all_pred_half_e, axis=0))
    avg_loss_dict['atom_auroc'] = atom_auroc
    avg_loss_dict['bond_auroc'] = bond_auroc

    log_info = '[Validate] Iter %d | ' % it + ' | '.join([
        '%s: %.6f' % (k, v) for k, v in avg_loss_dict.items()
    ])
    if logger is not None:
        logger.info(log_info)
    if writer is not None:
        for k, v in avg_loss_dict.items():
            writer.add_scalar('val/%s' % k, v, it)
        writer.flush()
    return avg_loss_dict

def _clean_state_dict(module):
    """Strip torch.compile '_orig_mod.' prefixes so checkpoints stay 100% compatible."""
    sd = module.state_dict()
    return {k.replace('._orig_mod.', '.').replace('_orig_mod.', ''): v for k, v in sd.items()}


def main(args):
    # Enable TF32 on Ampere/Hopper/Blackwell (matches PyTorch 1.11 default; no BF16)
    if torch.cuda.is_available() and not getattr(args, 'no_tf32', False):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    # DDP setup (automatically enabled under torchrun with WORLD_SIZE > 1)
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    is_ddp = world_size > 1
    if is_ddp:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
        rank = dist.get_rank()
        args.device = f'cuda:{local_rank}'
    else:
        local_rank = 0
        rank = 0
    is_main = (rank == 0)

    # Load configs
    config = load_config(args.config)
    if getattr(args, 'batch_size', 0) > 0:
        config.train.batch_size = int(args.batch_size)
    if getattr(args, 'max_iters', 0) > 0:
        config.train.max_iters = int(args.max_iters)
        if getattr(config.train.scheduler, 'type', '') == 'warmup_cosine':
            config.train.scheduler.total_iters = int(args.max_iters)
    elif getattr(config.train.scheduler, 'type', '') == 'warmup_cosine' and not hasattr(config.train.scheduler, 'total_iters'):
        config.train.scheduler.total_iters = int(config.train.max_iters)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    seed_all(config.train.seed + rank)

    # Logging
    logger = None
    writer = None
    log_dir = None
    success_ckpt_dir = None
    fail_ckpt_dir = None
    if is_main:
        log_dir = get_new_log_dir(args.logdir, prefix=config_name)
        ckpt_dir = os.path.join(log_dir, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        success_ckpt_dir = os.path.join(ckpt_dir, 'success')
        os.makedirs(success_ckpt_dir, exist_ok=True)
        fail_ckpt_dir = os.path.join(ckpt_dir, 'fail')
        os.makedirs(fail_ckpt_dir, exist_ok=True)

        logger = get_logger('train', log_dir)
        writer = torch.utils.tensorboard.SummaryWriter(log_dir)
        logger.info(args)
        logger.info(config)
        if is_ddp:
            logger.info(f'DDP enabled: world_size={world_size}, per_gpu_batch={config.train.batch_size}, effective_batch={config.train.batch_size * world_size}')
        shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))

    # Transforms
    featurizer = transforms.FeatureComplex(
        config.data.transform.ligand_atom_mode, 
        phore=config.model.get("phore", {}).get("enabled", False),
        sample=config.data.transform.sample
    )
    transform_list = [featurizer]
    if config.data.transform.random_rot:
        transform_list.append(transforms.RandomRotation())
    transform = Compose(transform_list)

    # Datasets and loaders
    if is_main:
        logger.info('Loading dataset...')
    dataset, subsets = get_dataset(
        config = config.data,
        transform = transform,
    )
    phore_cfg = config.model.get("phore", {})
    phore_enabled = bool(phore_cfg.get("enabled", False))
    if config.data.name == "protein_ligand_phore":
        subsets["val"].transform = Compose([featurizer])
    if phore_enabled:
        if config.data.name != "protein_ligand_phore":
            raise ValueError("Joint training requires protein_ligand_phore dataset")
        if is_main:
            prior = CountPrior.from_dataset(
                dataset, subsets["train"].sample_ids,
                smooth_k=bool(phore_cfg.get("prior_smooth_k", True)),
            )
            prior.save(os.path.join(log_dir, "phore_count_prior.npz"))
            phore_prior_state = prior.to_state_dict()
        else:
            phore_prior_state = None
    else:
        phore_prior_state = None
    loader_exclude_keys = list(featurizer.exclude_keys)
    if not phore_enabled:
        loader_exclude_keys.extend([
            "phore_pos", "phore_type", "phore_original_rows",
            "phore_direction", "phore_has_direction",
        ])
    train_set, val_set = subsets['train'], subsets['val']
    if is_main:
        logger.info(f'Train dataset: {len(train_set)}, Validation dataset: {len(val_set)}.')
    train_sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=config.train.seed
    ) if is_ddp else None
    train_loader = DataLoader(
        train_set, 
        batch_size = config.train.batch_size, 
        shuffle = (train_sampler is None),
        sampler = train_sampler,
        num_workers = config.train.num_workers,
        pin_memory = config.train.pin_memory,
        follow_batch = featurizer.follow_batch,
        exclude_keys = loader_exclude_keys,
    )
    train_iterator = ddp_inf_iterator(train_loader, train_sampler) if is_ddp else inf_iterator(train_loader)
    val_loader = DataLoader(
        val_set, 
        config.train.batch_size, 
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=config.train.pin_memory,
        follow_batch=featurizer.follow_batch, 
        exclude_keys=loader_exclude_keys
    )

    # Model
    if is_main:
        logger.info('Building model...')
    if config.model.name == 'diffgui':
        raw_model = DiffGui(
            config=config.model,
            protein_node_types=featurizer.protein_feat_dim,
            ligand_node_types=featurizer.atom_feat_dim,
            num_edge_types=featurizer.bond_feat_dim
        ).to(args.device)
    else:
        raise NotImplementedError('Model %s not implemented' % config.model.name)
    if is_main:
        num_parameters = np.sum([p.numel() for p in raw_model.parameters() if p.requires_grad])
        logger.info(f'Num of trainable parameters: {num_parameters / 1e6:.4f} M.')
        logger.info(f'protein feature dim: {featurizer.protein_feat_dim}, ligand atom feature dim: {featurizer.atom_feat_dim}, ligand bond feature dim: {featurizer.bond_feat_dim}.')

    # Optimizer, scheduler, and optional EMA (rank 0 tracks EMA shadow weights)
    optimizer = get_optimizer(config.train.optimizer, raw_model)
    scheduler = get_scheduler(config.train.scheduler, optimizer)
    per_iter_scheduler = scheduler if config.train.scheduler.type == 'warmup_cosine' else None
    scaler = torch.cuda.amp.GradScaler(enabled=config.train.use_amp)
    ema_decay = float(getattr(config.train, 'ema_decay', 0.0))
    ema_warmup = bool(getattr(config.train, 'ema_warmup', True))
    ema = ModelEMA(raw_model, decay=ema_decay, warmup_steps=ema_warmup) if (is_main and ema_decay > 0.0) else None
    if is_main and ema is not None:
        logger.info(f'ModelEMA enabled on rank 0 (decay={ema_decay}, warmup_steps={ema_warmup}).')

    # Resume or not
    resume_step = 0
    if config.train.resume:
        resume_path = config.train.resume_ckpt
        if is_main and not os.path.isfile(resume_path):
            resume_path = os.path.join(fail_ckpt_dir, resume_path)
        checkpoint = torch.load(resume_path, map_location=args.device, weights_only=False)
        resume_step = int(checkpoint['iteration'])
        if is_main:
            logger.info(f"Loading model from checkpoint: {resume_path} at step {resume_step}.")
            if raw_model.phore_enabled:
                saved_prior = checkpoint.get('phore_prior')
                if saved_prior != phore_prior_state:
                    raise ValueError('Resume requires the same training split and pharmacophore count prior')
        # When EMA checkpoints are saved, 'model_raw' stores live training weights while 'model' holds EMA weights.
        raw_model.load_state_dict(checkpoint.get('model_raw', checkpoint['model']))
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        if ema is not None:
            ema.load_state_dict(checkpoint.get('ema', checkpoint['model']))
        raw_model.to(args.device)

    # Load previous model parameters or not
    if config.train.prev_model:
        if is_main:
            logger.info(f"Loading model from checkpoint: {config.train.prev_ckpt}.")
        checkpoint = torch.load(config.train.prev_ckpt, map_location=args.device, weights_only=False)
        incompatible = raw_model.load_state_dict(checkpoint['model'], strict=False)
        if any(not key.startswith('phore_') for key in incompatible.missing_keys) or incompatible.unexpected_keys:
            raise ValueError(f'Incompatible baseline checkpoint: {incompatible}')
        if is_main:
            logger.info(f'Initialized new pharmacophore parameters: {incompatible.missing_keys}')
        raw_model.to(args.device)
        if ema is not None:
            ema = ModelEMA(raw_model, decay=ema_decay, warmup_steps=ema_warmup)

    if getattr(args, 'compile_blocks', False):
        try:
            torch._dynamo.config.cache_size_limit = 64
        except Exception:
            pass
        if is_main:
            logger.info('Compiling EGNN NodeBlock & EdgeBlock modules with torch.compile(dynamic=True)...')
        for i in range(len(raw_model.denoiser.node_blocks_with_edge)):
            raw_model.denoiser.node_blocks_with_edge[i] = torch.compile(
                raw_model.denoiser.node_blocks_with_edge[i], dynamic=True
            )
        for i in range(len(raw_model.denoiser.edge_blocks)):
            raw_model.denoiser.edge_blocks[i] = torch.compile(
                raw_model.denoiser.edge_blocks[i], dynamic=True
            )
    elif getattr(args, 'compile', False):
        if is_main:
            logger.info('Compiling raw_model.denoiser with torch.compile(dynamic=True)...')
        raw_model.denoiser = torch.compile(raw_model.denoiser, dynamic=True)

    if is_ddp:
        model = DDP(_DDPLossWrapper(raw_model), device_ids=[local_rank], output_device=local_rank)
    else:
        model = raw_model

    try:
        model.train()
        early_stop = 0
        best_loss, best_atom_auroc, best_bond_auroc, best_it = 1e9, 0, 0, 0
        for it in range(int(resume_step)+1, config.train.max_iters+1):
            try:
                train(
                    args, config, model, train_iterator, optimizer, scaler, logger, writer, it,
                    raw_model=raw_model, is_main=is_main, ema=ema, per_iter_scheduler=per_iter_scheduler,
                )
            except RuntimeError as e:
                if is_ddp:
                    raise
                logger.error('Runtime Error ' + str(e))
                logger.error('Skipping Iteration %d' % it)
            if it % config.train.val_freq == 0 or it == config.train.max_iters:
                if is_ddp:
                    dist.barrier()
                avg_loss_val = 0.0
                if is_main:
                    val_ctx = ema.average_parameters(raw_model) if ema is not None else contextlib.nullcontext()
                    with val_ctx:
                        loss_dict = validate(args, config, raw_model, val_loader, None if is_ddp else scheduler, logger, writer, it)
                    avg_loss_val = float(loss_dict['loss'])
                    ckpt_payload = {
                        'config': config,
                        'model': ema.state_dict(raw_model) if ema is not None else _clean_state_dict(raw_model),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'iteration': it,
                        'phore_prior': phore_prior_state,
                    }
                    if ema is not None:
                        ckpt_payload['model_raw'] = _clean_state_dict(raw_model)
                        ckpt_payload['ema'] = ema.full_state_dict()
                    if loss_dict['loss'] < best_loss:
                        best_loss, best_atom_auroc, best_bond_auroc, best_it = loss_dict['loss'], loss_dict['atom_auroc'], loss_dict['bond_auroc'], it
                        ckpt_path = os.path.join(success_ckpt_dir, '%d.pt' % it)
                        torch.save(ckpt_payload, ckpt_path)
                        early_stop = 0
                    else:
                        ckpt_path = os.path.join(fail_ckpt_dir, '%d.pt' % it)
                        torch.save(ckpt_payload, ckpt_path)
                        early_stop += 1
                        logger.info(
                                    f"Val loss is not improved at Iter {it}. Best val loss: {best_loss:.6f} and Best atom auroc: {best_atom_auroc:.6f} and Best bond auroc: {best_bond_auroc:.6f} are achieved at Iter {best_it}."
                                )
                        logger.info('Early stop is {} for Iter {}'.format(early_stop, it))
                    raw_model.train()
                if is_ddp:
                    loss_tensor = torch.tensor([avg_loss_val], device=args.device)
                    dist.broadcast(loss_tensor, src=0)
                    synced_loss = float(loss_tensor.item())
                    if per_iter_scheduler is None:
                        if config.train.scheduler.type == 'plateau':
                            scheduler.step(synced_loss)
                        elif config.train.scheduler.type == 'warmup_plateau':
                            scheduler.step_ReduceLROnPlateau(synced_loss)
                        else:
                            scheduler.step()
                    dist.barrier()

    except KeyboardInterrupt:
        if is_main:
            logger.info('Terminating...')
    finally:
        if is_ddp:
            dist.destroy_process_group()


if __name__ == '__main__':
    # Usage: python scripts/train.py --config ./configs/train/train.yml --device cuda:0 --logdir ./logs
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/train/train.yml')
    parser.add_argument('--device', type=str, default='cuda:1')
    parser.add_argument('--logdir', type=str, default='logs')
    parser.add_argument('--compile', action='store_true', help='Use torch.compile(dynamic=True) on denoiser')
    parser.add_argument('--compile-blocks', action='store_true', help='Compile EGNN NodeBlock & EdgeBlock with torch.compile(dynamic=True)')
    parser.add_argument('--batch-size', type=int, default=0, help='Override config.train.batch_size (0 = use config)')
    parser.add_argument('--max-iters', type=int, default=0, help='Override config.train.max_iters (0 = use config)')
    parser.add_argument('--no-tf32', action='store_true', help='Disable TF32 matmul/cudnn acceleration')
    args = parser.parse_args()

    main(args)
