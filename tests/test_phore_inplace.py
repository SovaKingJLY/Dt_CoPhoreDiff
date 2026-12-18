"""Integration checks against the original DiffGui/EGNN, using real PyG ops."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import yaml
from easydict import EasyDict
from models.model import DiffGui
from models.egnn import EgnnNet
from models.phore import phore_edges
from models.diffusion import advance_schedule


def config(joint=True):
    cfg = EasyDict(yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/train/phore.yml').read_text()))
    c = cfg.model
    c.node_dim, c.edge_dim, c.knn = 32, 32, 3
    c.denoiser.num_blocks = 2
    c.diff.num_timesteps = 4
    c.diff.diff_bond.time_segment = [2, 2]
    c.phore.enabled = joint
    return c


def inputs():
    torch.manual_seed(4)
    has_dir = torch.tensor([True, False, True, False, True])
    direction = torch.nn.functional.normalize(torch.randn(5, 3), dim=-1) * has_dir[:, None]
    return dict(protein_node=torch.randn(10, 28), protein_pos=torch.randn(10, 3),
                protein_batch=torch.tensor([0] * 5 + [1] * 5),
                ligand_node=torch.tensor([2, 4, 6, 2, 4, 6]), ligand_pos=torch.randn(6, 3),
                ligand_batch=torch.tensor([0, 0, 0, 1, 1, 1]),
                halfedge_index=torch.tensor([[0, 0, 1, 3, 3, 4], [1, 2, 2, 4, 5, 5]]),
                halfedge_type=torch.tensor([1, 0, 1, 1, 0, 1]),
                halfedge_batch=torch.tensor([0, 0, 0, 1, 1, 1]), num_mol=2,
                batch_lab=torch.randn(2, 5), phore_pos=torch.randn(5, 3),
                phore_type=torch.tensor([0, 3, 5, 7, 9]), phore_batch=torch.tensor([0, 0, 1, 1, 1]),
                phore_direction=direction, phore_has_direction=has_dir)


class InplaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_baseline_weights_preserved_and_optional_branch(self):
        torch.manual_seed(9)
        base = DiffGui(config(False), 28, 16, 5)
        torch.manual_seed(9)
        joint = DiffGui(config(True), 28, 16, 5)
        self.assertIsInstance(joint.denoiser, EgnnNet)
        for key, value in base.state_dict().items():
            torch.testing.assert_close(value, joint.state_dict()[key], rtol=0, atol=0)
        result = joint.load_state_dict(base.state_dict(), strict=False)
        self.assertFalse(result.unexpected_keys)
        self.assertTrue(all(k.startswith('phore_') for k in result.missing_keys))
        data = {k: v for k, v in inputs().items() if not k.startswith('phore_')}
        torch.manual_seed(12)
        loss, pred = base.get_loss(**data)
        cfg = config(False)
        del cfg.phore
        legacy = DiffGui(cfg, 28, 16, 5)
        legacy.load_state_dict(base.state_dict(), strict=True)
        torch.manual_seed(12)
        loss2, pred2 = legacy.get_loss(**data)
        for key in pred:
            torch.testing.assert_close(pred[key], pred2[key], rtol=0, atol=0)
        torch.testing.assert_close(loss['loss'], loss2['loss'], rtol=0, atol=0)

    def test_fixed_gamma_clocks_and_checkpoint(self):
        cfg = config()
        legacy = DiffGui(cfg, 28, 16, 5)
        cfg = copy.deepcopy(cfg)
        cfg.phore.time_mode = 'fixed_gamma'
        model = DiffGui(cfg, 28, 16, 5)
        model.load_state_dict(legacy.state_dict(), strict=True)
        t = torch.tensor([1, 2, 1, 2])
        l, p = model.local_times(t)
        torch.testing.assert_close(l, t)
        torch.testing.assert_close(p, 3 * (t.float()/3)**1.5)
        data = inputs()
        loss, pred = model.get_loss(**data)
        l = pred['ligand_timestep']
        torch.testing.assert_close(pred['phore_timestep'], 3 * (l.float()/3)**1.5)
        self.assertTrue(torch.isfinite(loss['loss']))
        loss['loss'].backward()
        out = model.sample(2, **{k: data[k] for k in ('protein_node', 'protein_pos', 'protein_batch',
                           'ligand_batch', 'halfedge_index', 'halfedge_batch', 'batch_lab')},
                           gui_strength=1., phore_counts=[2, 3])
        self.assertTrue(torch.isfinite(out['phore']['pos']).all())

    def test_joint_backward_and_sampling(self):
        model = DiffGui(config(), 28, 16, 5)
        data = inputs()
        loss, pred = model.get_loss(**data)
        self.assertTrue(torch.isfinite(loss['loss']))
        loss['loss'].backward(retain_graph=True)
        self.assertGreater(model.phore_type_decoder.net[-1].weight.grad.abs().sum().item(), 0)
        model.zero_grad()
        pred['pred_ligand_pos'].square().sum().backward()
        self.assertGreater(model.phore_node_embedder.weight.grad.abs().sum().item(), 0)
        self.assertEqual(pred['phore_timestep'].shape, (2,))
        out = model.sample(2, **{k: data[k] for k in ('protein_node', 'protein_pos', 'protein_batch',
                           'ligand_batch', 'halfedge_index', 'halfedge_batch', 'batch_lab')},
                           gui_strength=1., phore_counts=[2, 3])
        self.assertEqual(out['phore']['pos'].shape, (5, 3))
        self.assertEqual(out['phore']['pos_traj'].shape, (5, 5, 3))
        self.assertTrue(torch.isfinite(out['phore']['pos']).all())
        self.assertTrue(torch.isfinite(out['pred'][1]).all())

    def test_directed_knn_no_cross_graph(self):
        pos = torch.tensor([[0., 0, 0], [2., 0, 0], [3., 0, 0], [8., 0, 0],
                            [9., 0, 0], [10., 0, 0]])
        batch = torch.tensor([0, 0, 0, 1, 1, 1])
        ligand = torch.tensor([False, True, False, False, True, False])
        phore = torch.tensor([False, False, True, False, False, True])
        edges, rel = phore_edges(pos, batch, ligand, phore)
        self.assertTrue(torch.equal(batch[edges[0]], batch[edges[1]]))
        self.assertTrue(ligand[edges[0, rel == 1]].all())
        self.assertTrue(phore[edges[1, rel == 1]].all())
        self.assertTrue(phore[edges[0, rel == 0]].all())
        self.assertFalse((ligand | phore)[edges[1, rel == 0]].any())

    def test_joint_equivariance_and_fixed_protein(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        args = dict(protein_node=d['protein_node'], protein_pos=d['protein_pos'], protein_batch=d['protein_batch'],
                    ligand_node_pert=torch.nn.functional.one_hot(d['ligand_node'], 16).float(),
                    ligand_pos_pert=d['ligand_pos'], ligand_batch=d['ligand_batch'],
                    ligand_edge_pert=torch.nn.functional.one_hot(d['halfedge_type'].repeat(2), 5).float(),
                    ligand_edge_index=torch.cat((d['halfedge_index'], d['halfedge_index'].flip(0)), 1),
                    ligand_edge_batch=d['halfedge_batch'].repeat(2), t=torch.tensor([1, 2]), lab=d['batch_lab'],
                    phore_pos_pert=d['phore_pos'], phore_type_pert=torch.randn(5, 10), phore_batch=d['phore_batch'],
                    phore_direction_pert=d['phore_direction'],
                    phore_valid_pert=torch.nn.functional.one_hot(d['phore_has_direction'].long(), 2).float())
        def fixed_protein(module, unused, kwargs, output):
            fixed = ~kwargs['coordinate_update_mask']
            torch.testing.assert_close(output[1][fixed], kwargs['node_pos'][fixed], rtol=0, atol=0)
        handle = model.denoiser.register_forward_hook(fixed_protein, with_kwargs=True)
        pred = model(**args)
        q, _ = torch.linalg.qr(torch.randn(3, 3))
        shift = torch.tensor([2., -1., 3.])
        for key in ('protein_pos', 'ligand_pos_pert', 'phore_pos_pert'):
            args[key] = args[key] @ q + shift
        args['phore_direction_pert'] = args['phore_direction_pert'] @ q
        rotated = model(**args)
        handle.remove()
        for key in ('pred_ligand_pos', 'pred_phore_pos'):
            torch.testing.assert_close(rotated[key], pred[key] @ q + shift, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(rotated['pred_phore_direction'], pred['pred_phore_direction'] @ q, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(rotated['pred_phore_type'], pred['pred_phore_type'], atol=5e-5, rtol=5e-5)

    def test_schedule(self):
        import numpy as np
        _, a = advance_schedule(1000, .9999, .0001, 3, True)
        _, p = advance_schedule(1000, .9999, .0001, 3, True, gamma=1.5)
        np.testing.assert_allclose(a[[0, -1]], p[[0, -1]])
        self.assertTrue(np.all(p[1:-1] > a[1:-1]))

    def test_no_phore_v1clean_config_and_logging(self):
        cfg = EasyDict(yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/train/no_phore.yml').read_text()))
        c = cfg.model
        c.node_dim, c.edge_dim, c.knn = 32, 32, 3
        c.denoiser.num_blocks = 2
        c.diff.num_timesteps = 4
        c.diff.diff_bond.time_segment = [2, 2]
        model = DiffGui(c, 28, 16, 5)
        self.assertFalse(model.phore_enabled)
        self.assertEqual(model.discrete_cfg, 'logprob')
        self.assertFalse(any(k.startswith('phore_') for k in model.state_dict()))
        data = {k: v for k, v in inputs().items() if not k.startswith('phore_')}
        loss, pred = model.get_loss(**data)
        self.assertTrue(torch.isfinite(loss['loss']))
        self.assertNotIn('loss_phore', loss)
        self.assertEqual(pred['timestep'].shape, (2,))
        self.assertEqual(pred['ligand_pos_mse'].shape, (2,))
        self.assertTrue(torch.isfinite(pred['ligand_pos_mse']).all())
        loss['loss'].backward()
        sample_kwargs = {k: data[k] for k in (
            'protein_node', 'protein_pos', 'protein_batch',
            'ligand_batch', 'halfedge_index', 'halfedge_batch', 'batch_lab'
        )}
        for d_cfg in ('logprob', 'legacy'):
            out = model.sample(2, **sample_kwargs, gui_strength=1.5, discrete_cfg=d_cfg)
            self.assertNotIn('phore', out)
            self.assertTrue(torch.isfinite(out['pred'][1]).all())


if __name__ == '__main__':
    unittest.main()
