"""Optional joint direction diffusion: invariant edge features and equivariant vector readout.

AncPhore labels are treated as directed polar vectors (endpoint minus centre).
No type-specific axial/sign equivalence is assumed. Only noisy validity/direction
states enter the denoiser; clean labels are used exclusively for supervision.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch_cluster import knn
from torch_scatter import scatter_mean


def validate_directions(direction, valid, count):
    if direction is None or valid is None:
        raise ValueError('Direction-enabled model requires direction and has_direction labels')
    if direction.shape != (count, 3) or valid.shape != (count,):
        raise ValueError('Expected direction [K,3] and has_direction [K]')
    if not torch.isfinite(direction).all() or not ((valid == 0) | (valid == 1)).all():
        raise ValueError('Invalid direction or validity values')
    norms = direction.norm(dim=-1)
    mask = valid.bool()
    if not torch.allclose(norms[mask], torch.ones_like(norms[mask]), atol=1e-4, rtol=1e-4):
        raise ValueError('Valid directions must be unit vectors')
    if torch.any(norms[~mask] > 1e-6):
        raise ValueError('Absent directions must be zero')


class PhoreDirection(nn.Module):
    def __init__(self, node_dim, edge_dim):
        super().__init__()
        # Three PhoreGen dot products, two validity values and two endpoint roles.
        self.edge_mlp = nn.Sequential(nn.Linear(7, edge_dim), nn.SiLU(), nn.Linear(edge_dim, edge_dim))
        self.vector_weight = nn.Sequential(nn.Linear(2 * node_dim + 1, node_dim), nn.SiLU(), nn.Linear(node_dim, 1))
        self.self_weight = nn.Linear(node_dim, 1)
        self.valid_head = nn.Sequential(nn.Linear(node_dim, node_dim), nn.SiLU(), nn.Linear(node_dim, 2))

    def _build_local_vectors(self, pos, ligand_mask, phore_mask, batch, direction, validity,
                             ligand_ids=None, sorted_lig=None):
        vectors = torch.zeros_like(pos)
        flags = pos.new_zeros(len(pos))
        # Soft value here is the current noisy categorical state, NOT the clean mask.
        vectors[phore_mask] = direction.to(pos.dtype)
        flags[phore_mask] = validity[:, 1].to(pos.dtype)
        # PhoreGen's local ligand vector, batched via knn with safe handling for 1..3 atoms.
        if sorted_lig is not None:
            sorted_ids, sorted_batch = sorted_lig
        else:
            if ligand_ids is None:
                ligand_ids = ligand_mask.nonzero(as_tuple=False).flatten()
            if ligand_ids.numel() > 1:
                lig_batch = batch[ligand_ids]
                order = torch.argsort(lig_batch, stable=True)
                sorted_ids = ligand_ids[order]
                sorted_batch = lig_batch[order]
            else:
                sorted_ids = ligand_ids
                sorted_batch = None
        if sorted_ids.numel() > 1:
            sorted_pos = pos[sorted_ids]
            row, col = knn(sorted_pos, sorted_pos, k=4, batch_x=sorted_batch, batch_y=sorted_batch)
            keep = row != col
            row, col = row[keep], col[keep]
            if row.numel() > 3:
                drop = torch.zeros(row.numel(), dtype=torch.bool, device=row.device)
                drop[3:] = row[3:] == row[:-3]
                row, col = row[~drop], col[~drop]
            if row.numel() > 0:
                nbr_mean = scatter_mean(sorted_pos[col], row, dim=0, dim_size=len(sorted_ids))
                has_nbr = pos.new_zeros(len(sorted_ids))
                has_nbr.index_fill_(0, row, 1.0)
                vectors[sorted_ids] = (nbr_mean - sorted_pos) * has_nbr[:, None]
                flags[sorted_ids] = has_nbr
        return vectors, flags

    def _active_mlp(self, pos, edges, ligand_mask, phore_mask, batch, direction, validity,
                    active_idx, ligand_ids=None, sorted_lig=None):
        vectors, flags = self._build_local_vectors(
            pos, ligand_mask, phore_mask, batch, direction, validity,
            ligand_ids=ligand_ids, sorted_lig=sorted_lig,
        )
        receiver = edges[0, active_idx]
        sender = edges[1, active_idx]
        u, v = vectors[receiver], vectors[sender]
        r = pos[receiver] - pos[sender]  # receiver-first convention of this EGNN
        r_scaled = r / (1 + r.norm(dim=-1, keepdim=True))
        features = torch.stack(((u*v).sum(-1), (u*r_scaled).sum(-1), (v*r_scaled).sum(-1),
            flags[receiver], flags[sender], phore_mask[receiver].to(pos), phore_mask[sender].to(pos)), -1)
        return self.edge_mlp(features)

    def edge_features(self, pos, edges, ligand_mask, phore_mask, batch, direction, validity,
                      ligand_ids=None, active_idx=None, sorted_lig=None):
        if active_idx is None:
            active_idx = (phore_mask[edges[0]] ^ phore_mask[edges[1]]).nonzero(as_tuple=False).flatten()
        edge_dim = self.edge_mlp[-1].out_features
        out = pos.new_zeros((edges.shape[1], edge_dim))
        if active_idx.numel() == 0:
            return out
        active_out = self._active_mlp(
            pos, edges, ligand_mask, phore_mask, batch, direction, validity,
            active_idx, ligand_ids=ligand_ids, sorted_lig=sorted_lig,
        )
        return out.index_copy(0, active_idx, active_out.to(out.dtype))

    def add_edge_features(self, edge_h, pos, edges, ligand_mask, phore_mask, batch, direction, validity,
                          ligand_ids=None, active_idx=None, sorted_lig=None):
        if active_idx is None:
            active_idx = (phore_mask[edges[0]] ^ phore_mask[edges[1]]).nonzero(as_tuple=False).flatten()
        if active_idx.numel() == 0:
            return edge_h
        active_out = self._active_mlp(
            pos, edges, ligand_mask, phore_mask, batch, direction, validity,
            active_idx, ligand_ids=ligand_ids, sorted_lig=sorted_lig,
        )
        return edge_h.index_add(0, active_idx, active_out.to(edge_h.dtype))

    def predict(self, h, pos, edges, phore_mask, direction):
        receiver, sender = edges
        keep = phore_mask[receiver]
        receiver, sender = receiver[keep], sender[keep]
        rel = pos[sender] - pos[receiver]
        distance = rel.norm(dim=-1, keepdim=True)
        weight = self.vector_weight(torch.cat((h[receiver], h[sender], distance), -1))
        contribution = weight * rel / (1 + distance)
        summed = torch.zeros_like(pos).index_add(0, receiver, contribution)
        count = torch.bincount(receiver, minlength=len(pos)).to(pos).clamp_min(1)
        vector = summed[phore_mask] / count[phore_mask, None]
        vector = vector + self.self_weight(h[phore_mask]) * direction
        return vector, self.valid_head(h[phore_mask])
