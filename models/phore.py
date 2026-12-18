"""Pharmacophore additions to the original DiffGui graph (receiver first)."""
import torch
from torch_cluster import knn


def _sorted_subset(mask, batch):
    idx = mask.nonzero(as_tuple=False).flatten()
    if idx.numel() == 0:
        return idx, batch[idx]
    b = batch[idx]
    order = torch.argsort(b, stable=True)
    return idx[order], b[order]


def phore_edges(pos, batch, ligand_mask, phore_mask, ligand_k=6, protein_k=32, phore_k=None):
    """Relations: 0 protein->phore, 1 phore->ligand, 2 ligand->phore (only when phore_k is set)."""
    p_idx, p_batch = _sorted_subset(phore_mask, batch)
    l_idx, l_batch = _sorted_subset(ligand_mask, batch)
    r_idx, r_batch = _sorted_subset(~ligand_mask & ~phore_mask, batch)

    # Original EGNN aggregates into edge_index[0], not edge_index[1].
    specs = [(l_idx, l_batch, p_idx, p_batch, ligand_k, 1),
             (p_idx, p_batch, r_idx, r_batch, protein_k, 0)]
    if phore_k:
        specs.append((p_idx, p_batch, l_idx, l_batch, phore_k, 2))

    edges, relations = [], []
    for rec_idx, rec_batch, snd_idx, snd_batch, k, relation in specs:
        k = int(k)
        if k > 0 and rec_idx.numel() > 0 and snd_idx.numel() > 0:
            rec_local, snd_local = knn(pos[snd_idx], pos[rec_idx], k=k,
                                       batch_x=snd_batch, batch_y=rec_batch)
            if rec_local.numel() > 0:
                edges.append(torch.stack((rec_idx[rec_local], snd_idx[snd_local]), dim=0))
                relations.append(torch.full((rec_local.numel(),), relation, device=pos.device, dtype=torch.long))
    if not edges:
        return torch.empty((2, 0), device=pos.device, dtype=torch.long), torch.empty(0, device=pos.device, dtype=torch.long)
    return torch.cat(edges, dim=1), torch.cat(relations, dim=0)
