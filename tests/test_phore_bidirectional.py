"""Ligand -> pharmacophore messages: the pharmacophore reads the current ligand state."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from models.model import DiffGui
from models.phore import phore_edges
from test_phore_inplace import config, inputs


def forward_args(d):
    return dict(protein_node=d['protein_node'], protein_pos=d['protein_pos'], protein_batch=d['protein_batch'],
                ligand_node_pert=torch.nn.functional.one_hot(d['ligand_node'], 16).float(),
                ligand_pos_pert=d['ligand_pos'], ligand_batch=d['ligand_batch'],
                ligand_edge_pert=torch.nn.functional.one_hot(d['halfedge_type'].repeat(2), 5).float(),
                ligand_edge_index=torch.cat((d['halfedge_index'], d['halfedge_index'].flip(0)), 1),
                ligand_edge_batch=d['halfedge_batch'].repeat(2), t=torch.tensor([1, 2]), lab=d['batch_lab'],
                phore_pos_pert=d['phore_pos'], phore_type_pert=torch.randn(5, 10), phore_batch=d['phore_batch'],
                phore_direction_pert=d['phore_direction'],
                phore_valid_pert=torch.nn.functional.one_hot(d['phore_has_direction'].long(), 2).float())


def model_with(bidirectional, num_blocks=None):
    cfg = config()
    if num_blocks is not None:
        cfg.denoiser.num_blocks = num_blocks
    if bidirectional is None:
        del cfg.phore['bidirectional']
    else:
        cfg.phore.bidirectional = bidirectional
    torch.manual_seed(3)
    return DiffGui(cfg, 28, 16, 5).eval()


class BidirectionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_edges_ligand_to_phore(self):
        pos = torch.tensor([[0., 0, 0], [2., 0, 0], [3., 0, 0], [8., 0, 0], [9., 0, 0], [10., 0, 0]])
        batch = torch.tensor([0, 0, 0, 1, 1, 1])
        ligand = torch.tensor([False, True, False, False, True, False])
        phore = torch.tensor([False, False, True, False, False, True])
        edges, rel = phore_edges(pos, batch, ligand, phore, phore_k=4)
        self.assertTrue(torch.equal(batch[edges[0]], batch[edges[1]]))
        self.assertTrue(phore[edges[0, rel == 2]].all())
        self.assertTrue(ligand[edges[1, rel == 2]].all())
        self.assertEqual(int((rel == 2).sum()), 2)  # one ligand atom per graph, one phore per graph
        _, rel_default = phore_edges(pos, batch, ligand, phore)
        self.assertFalse((rel_default == 2).any())

    def test_direct_ligand_to_phore_path_only_when_bidirectional(self):
        # After one block the pharmacophore hidden state (hence its type prediction) can only depend on the
        # ligand through a direct ligand->pharmacophore edge. Pharmacophore positions also change in the
        # one-way model, because the protein node states absorbed the ligand before the position update.
        d = inputs()
        for flag, expect_change in ((True, True), (False, False), (None, False)):
            model = model_with(flag, num_blocks=1)
            args = forward_args(d)
            with torch.no_grad():
                a = model(**args)
                args['ligand_pos_pert'] = args['ligand_pos_pert'] + 1.5
                args['ligand_node_pert'] = torch.nn.functional.one_hot((d['ligand_node'] + 1) % 16, 16).float()
                b = model(**args)
            changed = not torch.allclose(a['pred_phore_type'], b['pred_phore_type'], atol=1e-6)
            self.assertEqual(changed, expect_change, f'bidirectional={flag}')

    def test_relation_embedding_size_and_legacy_state_dict(self):
        self.assertEqual(model_with(True).phore_edge_embedder.num_embeddings, 3)
        legacy = model_with(None)
        self.assertEqual(legacy.phore_edge_embedder.num_embeddings, 2)
        self.assertFalse(legacy.phore_bidirectional)
        restored = model_with(False)
        restored.load_state_dict(legacy.state_dict(), strict=True)
        with self.assertRaises(RuntimeError):
            model_with(True).load_state_dict(legacy.state_dict(), strict=True)

    def test_bidirectional_training_and_sampling(self):
        model = model_with(True)
        d = inputs()
        loss, _ = model.get_loss(**d)
        loss['loss'].backward()
        self.assertGreater(model.phore_edge_embedder.weight.grad[2].abs().sum().item(), 0)
        out = model.sample(2, **{k: d[k] for k in ('protein_node', 'protein_pos', 'protein_batch', 'ligand_batch',
                                                    'halfedge_index', 'halfedge_batch', 'batch_lab')},
                           gui_strength=1., phore_counts=[2, 3])
        self.assertTrue(torch.isfinite(out['phore']['pos']).all())


if __name__ == '__main__':
    unittest.main()
