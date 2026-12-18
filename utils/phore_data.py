"""Read-only AncPhore records, using the original DiffGui featurizer."""
import hashlib
import json
import os
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset


_ENVS = {}


def environment(path):
    pid = os.getpid()
    for key in list(_ENVS):
        if key[0] != pid:
            _ENVS.pop(key).close()
    key = (pid, str(Path(path).resolve()))
    if key not in _ENVS:
        _ENVS[key] = lmdb.open(key[1], subdir=Path(path).is_dir(), readonly=True,
                               lock=False, create=False, readahead=False)
    return _ENVS[key]


def load_splits(path, available):
    split = json.loads(Path(path).read_text(encoding='utf8'))
    seen = set()
    for name, ids in split.items():
        if not isinstance(ids, list) or any(not isinstance(s, str) for s in ids):
            raise ValueError('Split must contain sample IDs, not LMDB row numbers')
        if len(ids) != len(set(ids)) or seen.intersection(ids) or set(ids) - set(available):
            raise ValueError('Duplicate, overlapping or missing IDs in split ' + name)
        seen.update(ids)
    if not split.get('train') or not split.get('val'):
        raise ValueError('Explicit nonempty train and val splits are required')
    return split


class AncPhoreDataset(Dataset):
    def __init__(self, path, transform=None, training=False, seed=2026, max_phores=6,
                 sample_ids=None, index=None):
        self.path = str(Path(path).resolve())
        self.transform, self.training, self.seed = transform, training, seed
        if max_phores != 6:
            raise ValueError('The agreed pharmacophore cap is 6')
        self.max_phores = max_phores
        if index is None:
            index = {}
            with environment(self.path).begin() as txn:
                for key, value in txn.cursor():
                    record = pickle.loads(value)
                    sid = str(record['sample_id'])
                    if sid in index:
                        raise ValueError('Duplicate sample ID: ' + sid)
                    index[sid] = bytes(key)
        self.index = index
        self.sample_ids = list(index) if sample_ids is None else list(sample_ids)
        if set(self.sample_ids) - set(index):
            raise ValueError('Unknown sample IDs')
        self._source_fingerprint = None

    @property
    def source_fingerprint(self):
        if self._source_fingerprint is None:
            digest = hashlib.sha256()
            with open(self.path, 'rb') as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            self._source_fingerprint = digest.hexdigest()
        return self._source_fingerprint

    def __len__(self):
        return len(self.sample_ids)

    def raw_record(self, sample_id):
        with environment(self.path).begin() as txn:
            return pickle.loads(txn.get(self.index[str(sample_id)]))

    def __getitem__(self, item):
        from utils.dataset import ProteinLigandData
        sid = self.sample_ids[item]
        raw = self.raw_record(sid)
        count = len(raw['phore_type'])
        if count < 1:
            raise ValueError('Empty functional pharmacophores: ' + sid)
        if self.training:
            selected = torch.randperm(count)[:min(count, 6)].sort().values.numpy()
        else:
            seed = int.from_bytes(hashlib.sha256(f'{self.seed}\0{sid}'.encode()).digest()[:8], 'little')
            selected = np.sort(np.random.default_rng(seed).choice(count, min(count, 6), replace=False))
        keys = ('protein_element', 'protein_pos', 'protein_atom_to_aa_type', 'protein_is_backbone',
                'ligand_element', 'ligand_pos', 'ligand_bond_type', 'ligand_bond_index',
                'ligand_atom_feature', 'ligand_hybridization', 'protein_filename', 'ligand_filename',
                'logp', 'tpsa', 'sa', 'qed', 'aff')
        data = {}
        for key in keys:
            value = raw[key]
            if isinstance(value, np.ndarray):
                value = torch.from_numpy(value.copy()) if value.dtype.kind not in 'USO' else value.tolist()
            data[key] = value
        # Do not allow the legacy aromatic featurizer's fallback-to-hydrogen.
        supported = {1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53}
        if set(data['ligand_element'].tolist()) - supported:
            raise ValueError(f'{sid}: ligand element outside the original DiffGui vocabulary')
        data.update(sample_id=sid, phore_pos=torch.as_tensor(raw['phore_pos'][selected]).float(),
                    phore_type=torch.as_tensor(raw['phore_type'][selected]).long(),
                    phore_original_rows=torch.as_tensor(selected).long(),
                    ligand_num_atoms=len(raw['ligand_element']),
                    ligand_num_bonds=len(raw['ligand_bond_type']) // 2)
        if 'phore_direction' in raw and 'phore_has_direction' in raw:
            data['phore_direction'] = torch.as_tensor(raw['phore_direction'][selected]).float()
            data['phore_has_direction'] = torch.as_tensor(raw['phore_has_direction'][selected]).bool()
        data = ProteinLigandData(**data)
        return self.transform(data) if self.transform is not None else data


def joint_datasets(config, transform=None, validation_transform=None):
    dataset = AncPhoreDataset(config.path, transform=transform, seed=config.get('seed', 2026))
    split = load_splits(config.split, dataset.sample_ids)
    subsets = {name: AncPhoreDataset(config.path, training=name == 'train',
                                    transform=transform if name == 'train' else (validation_transform or transform),
                                    seed=dataset.seed, sample_ids=ids, index=dataset.index)
               for name, ids in split.items()}
    return dataset, subsets


def phore_loss_args(model, batch):
    if not model.phore_enabled:
        return {}
    args = dict(phore_pos=batch.phore_pos, phore_type=batch.phore_type, phore_batch=batch.phore_type_batch)
    if getattr(model, 'phore_direction_enabled', True):
        args.update(phore_direction=batch.phore_direction, phore_has_direction=batch.phore_has_direction)
    return args
