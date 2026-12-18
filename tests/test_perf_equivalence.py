"""Numerical equivalence tests for vectorized pharmacophore ops and batched CFG."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F

from models.model import DiffGui
from models.phore import phore_edges
from models.phore_direction import PhoreDirection
from test_phore_direction import direction_config, forward_args, labels
from test_phore_inplace import config


def _ref_phore_edges(pos, batch, ligand_mask, phore_mask, ligand_k=6, protein_k=32, phore_k=None):
    edges, relations = [], []
    for graph in batch.unique():
        local = batch == graph
        p = (local & phore_mask).nonzero().flatten()
        l = (local & ligand_mask).nonzero().flatten()
        r = (local & ~ligand_mask & ~phore_mask).nonzero().flatten()
        specs = [(l, p, ligand_k, 1), (p, r, protein_k, 0)]
        if phore_k:
            specs.append((p, l, phore_k, 2))
        for receivers, senders, k, relation in specs:
            k = min(int(k), len(senders))
            if k and len(receivers):
                nearest = torch.cdist(pos[receivers], pos[senders]).topk(k, largest=False).indices
                edges.append(torch.stack((receivers.repeat_interleave(k), senders[nearest].flatten())))
                relations.append(torch.full((len(receivers) * k,), relation, device=pos.device, dtype=torch.long))
    if not edges:
        return torch.empty((2, 0), device=pos.device, dtype=torch.long), torch.empty(0, device=pos.device, dtype=torch.long)
    return torch.cat(edges, 1), torch.cat(relations)


def _ref_edge_features(module, pos, edges, ligand_mask, phore_mask, batch, direction, validity):
    vectors = torch.zeros_like(pos)
    flags = pos.new_zeros(len(pos))
    vectors[phore_mask] = direction
    flags[phore_mask] = validity[:, 1]
    for graph in batch.unique():
        ids = ((batch == graph) & ligand_mask).nonzero().flatten()
        if len(ids) > 1:
            d = torch.cdist(pos[ids], pos[ids])
            d = d.masked_fill(torch.eye(len(ids), device=pos.device, dtype=torch.bool), float('inf'))
            near = d.topk(min(3, len(ids) - 1), largest=False).indices
            vectors[ids] = pos[ids[near]].mean(1) - pos[ids]
            flags[ids] = 1
    receiver, sender = edges
    u, v = vectors[receiver], vectors[sender]
    r = pos[receiver] - pos[sender]
    r_scaled = r / (1 + r.norm(dim=-1, keepdim=True))
    features = torch.stack(((u * v).sum(-1), (u * r_scaled).sum(-1), (v * r_scaled).sum(-1),
                            flags[receiver], flags[sender], phore_mask[receiver].to(pos), phore_mask[sender].to(pos)), -1)
    active = phore_mask[receiver] ^ phore_mask[sender]
    return module.edge_mlp(features) * active[:, None]


class PerfEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_phore_edges_matches_reference(self):
        torch.manual_seed(11)
        # 3 graphs with varying sizes: 1-atom, 3-atom, 7-atom ligands and 1/2/5 phores
        batch = torch.tensor([0] * 6 + [1] * 9 + [2] * 17)
        ligand = torch.zeros(len(batch), dtype=torch.bool)
        phore = torch.zeros(len(batch), dtype=torch.bool)
        ligand[[4, 11, 12, 13, 20, 21, 22, 23, 24, 25, 26]] = True
        phore[[5, 14, 27, 28, 29, 30, 31]] = True
        pos = torch.randn(len(batch), 3)

        for phore_k in (None, 4):
            e_new, r_new = phore_edges(pos, batch, ligand, phore, ligand_k=3, protein_k=4, phore_k=phore_k)
            e_ref, r_ref = _ref_phore_edges(pos, batch, ligand, phore, ligand_k=3, protein_k=4, phore_k=phore_k)
            set_new = {(int(e_new[0, i]), int(e_new[1, i]), int(r_new[i])) for i in range(e_new.shape[1])}
            set_ref = {(int(e_ref[0, i]), int(e_ref[1, i]), int(r_ref[i])) for i in range(e_ref.shape[1])}
            self.assertEqual(set_new, set_ref)

    def test_edge_features_matches_reference_all_sizes(self):
        torch.manual_seed(17)
        module = PhoreDirection(16, 8).eval()
        # Graphs with 1, 2, 3, and 6 ligand atoms
        batch = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3])
        ligand = torch.tensor([True, False, True, True, False, True, True, True, False,
                               True, True, True, True, True, True, False])
        phore = ~ligand
        pos = torch.randn(len(batch), 3)
        edges, _ = phore_edges(pos, batch, ligand, phore, ligand_k=3, protein_k=4, phore_k=4)
        direction = torch.randn(int(phore.sum()), 3)
        validity = F.softmax(torch.randn(int(phore.sum()), 2), dim=-1)

        out_new = module.edge_features(pos, edges, ligand, phore, batch, direction, validity)
        out_ref = _ref_edge_features(module, pos, edges, ligand, phore, batch, direction, validity)
        torch.testing.assert_close(out_new, out_ref, atol=1e-6, rtol=1e-6)

    def test_batched_cfg_matches_sequential_forward(self):
        for phore_enabled in (False, True):
            with self.subTest(phore_enabled=phore_enabled):
                torch.manual_seed(23)
                cfg = direction_config() if phore_enabled else config(False)
                model = DiffGui(cfg, 28, 16, 5).eval()
                args = forward_args(labels())
                phore_kw = {}
                if phore_enabled:
                    for k in ('phore_pos_pert', 'phore_type_pert', 'phore_batch',
                              'phore_direction_pert', 'phore_valid_pert'):
                        phore_kw[k] = args[k]
                with torch.no_grad():
                    batched = model.classifier_free(
                        args['protein_node'], args['protein_pos'], args['protein_batch'],
                        args['ligand_node_pert'], args['ligand_pos_pert'], args['ligand_batch'],
                        args['ligand_edge_pert'], args['ligand_edge_index'], args['ligand_edge_batch'],
                        1.5, args['t'], args['lab'], **phore_kw
                    )
                    # Sequential reference
                    p_cond = model(
                        args['protein_node'], args['protein_pos'], args['protein_batch'],
                        args['ligand_node_pert'], args['ligand_pos_pert'], args['ligand_batch'],
                        args['ligand_edge_pert'], args['ligand_edge_index'], args['ligand_edge_batch'],
                        args['t'], args['lab'], **phore_kw
                    )
                    p_uncond = model(
                        args['protein_node'], args['protein_pos'], args['protein_batch'],
                        args['ligand_node_pert'], args['ligand_pos_pert'], args['ligand_batch'],
                        args['ligand_edge_pert'], args['ligand_edge_index'], args['ligand_edge_batch'],
                        args['t'], torch.zeros_like(args['lab']), **phore_kw
                    )
                    eps_c = model._predict_eps_from_x0(args['ligand_pos_pert'], args['t'], p_cond['pred_ligand_pos'], args['ligand_batch'])
                    eps_u = model._predict_eps_from_x0(args['ligand_pos_pert'], args['t'], p_uncond['pred_ligand_pos'], args['ligand_batch'])
                    ref_pos = model._predict_x0_from_eps(args['ligand_pos_pert'], 2.5 * eps_c - 1.5 * eps_u, args['t'], args['ligand_batch'])
                    ref_node = p_cond['pred_ligand_node'] + p_uncond['pred_ligand_node']
                    ref_edge = p_cond['pred_ligand_halfedge'] + p_uncond['pred_ligand_halfedge']
                    ref = [ref_pos, ref_node, ref_edge]
                    if phore_enabled:
                        for k in ('pred_phore_pos', 'pred_phore_type', 'pred_phore_direction', 'pred_phore_valid'):
                            ref.append(2.5 * p_cond[k] - 1.5 * p_uncond[k])
                for a, b in zip(batched, ref):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
