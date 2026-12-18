"""Input pharmacophores and reference-ligand tensors for constrained sampling / optimization."""
import json
from pathlib import Path

import torch

PHORE_TYPES = ('MB', 'HD', 'AR', 'PO', 'HA', 'HY', 'NE', 'CV', 'CR', 'XB')


def load_phore_file(path, max_phores=6, require_direction=True):
    """Read [{"type": "HD", "pos": [x, y, z], "direction": [dx, dy, dz], "has_direction": true}, ...]
    in the coordinate frame of the pocket file.

    Returns (pos [K, 3] float, type [K] long, direction [K, 3] float or None, has_direction [K] bool or None).
    """
    from models.phore_direction import validate_directions
    items = json.loads(Path(path).read_text(encoding='utf8'))
    if isinstance(items, dict):
        items = items.get('pharmacophores', items.get('phores'))
    if not isinstance(items, list) or not 1 <= len(items) <= max_phores:
        raise ValueError(f'Pharmacophore file must hold 1..{max_phores} entries')
    pos, types = [], []
    for item in items:
        name = str(item.get('type', '')).upper()
        if name not in PHORE_TYPES:
            raise ValueError(f'Unknown pharmacophore type {item.get("type")!r}; expected one of {PHORE_TYPES}')
        xyz = item.get('pos')
        if not isinstance(xyz, (list, tuple)) or len(xyz) != 3 or not all(isinstance(v, (int, float)) for v in xyz):
            raise ValueError('Each pharmacophore needs "pos": [x, y, z]')
        pos.append([float(v) for v in xyz])
        types.append(PHORE_TYPES.index(name))
    pos, types = torch.tensor(pos, dtype=torch.float), torch.tensor(types, dtype=torch.long)
    if not torch.isfinite(pos).all():
        raise ValueError('Pharmacophore positions must be finite')
    has_dir_fields = all('direction' in item and 'has_direction' in item for item in items)
    if not has_dir_fields:
        if require_direction:
            raise ValueError('Pharmacophore input requires direction and has_direction on every entry')
        return pos, types, None, None
    direction = torch.tensor([item['direction'] for item in items], dtype=torch.float)
    valid_values = torch.tensor([item['has_direction'] for item in items])
    validate_directions(direction, valid_values, len(items))
    return pos, types, direction, valid_values.bool()


def halfedge_types(num_atoms, bond_index, bond_type):
    """Upper-triangle bond types (0 = no bond) in the order of torch.triu_indices(n, n, 1)."""
    mat = torch.zeros([num_atoms, num_atoms], dtype=torch.long)
    if bond_index.numel():
        mat[bond_index[0], bond_index[1]] = bond_type
        mat[bond_index[1], bond_index[0]] = bond_type
    idx = torch.triu_indices(num_atoms, num_atoms, offset=1)
    return mat[idx[0], idx[1]]


def tile_phores(pos, types, n_graphs, device, direction=None, has_direction=None):
    """Repeat one pharmacophore set for every graph of a sampling batch."""
    from models.phore_direction import validate_directions
    k = len(types)
    batch = torch.arange(n_graphs, device=device).repeat_interleave(k)
    out = dict(pos=pos.to(device).repeat(n_graphs, 1), type=types.to(device).repeat(n_graphs), batch=batch)
    if direction is not None or has_direction is not None:
        validate_directions(direction, has_direction, k)
        out['direction'] = direction.to(device).repeat(n_graphs, 1)
        out['has_direction'] = has_direction.to(device).repeat(n_graphs)
    return out
