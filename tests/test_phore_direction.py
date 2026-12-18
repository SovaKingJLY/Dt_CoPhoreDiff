"""Synthetic code-level checks; no training or molecular quality evaluation."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F
from test_phore_inplace import config, inputs
from test_phore_optimize import sample_args, phore_args
from models.model import DiffGui
from models.phore_direction import PhoreDirection, validate_directions
from utils.phore_input import load_phore_file, tile_phores
from utils.transforms import RandomRotation
from utils.dataset import ProteinLigandData


def direction_config():
    return config()


def labels():
    return inputs()


def forward_args(d):
    return dict(protein_node=d['protein_node'], protein_pos=d['protein_pos'], protein_batch=d['protein_batch'],
        ligand_node_pert=F.one_hot(d['ligand_node'], 16).float(), ligand_pos_pert=d['ligand_pos'],
        ligand_batch=d['ligand_batch'], ligand_edge_pert=F.one_hot(d['halfedge_type'].repeat(2), 5).float(),
        ligand_edge_index=torch.cat((d['halfedge_index'], d['halfedge_index'].flip(0)), 1),
        ligand_edge_batch=d['halfedge_batch'].repeat(2), t=torch.tensor([1, 2]), lab=d['batch_lab'],
        phore_pos_pert=d['phore_pos'], phore_type_pert=F.one_hot(d['phore_type'], 10).float()/4,
        phore_batch=d['phore_batch'], phore_direction_pert=d['phore_direction'],
        phore_valid_pert=F.one_hot(d['phore_has_direction'].long(), 2).float())


class DirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_loss_backward_and_all_absent_or_valid(self):
        model = DiffGui(direction_config(), 28, 16, 5)
        for flag in (None, False, True):
            d = labels()
            if flag is not None:
                d['phore_has_direction'].fill_(flag)
                d['phore_direction'] = F.normalize(torch.randn(5,3), dim=-1) * flag
            model.zero_grad()
            loss, _ = model.get_loss(**d)
            self.assertTrue(all(torch.isfinite(v) for v in loss.values()))
            loss['loss'].backward()
            for parameter in model.phore_direction_net.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_equivariance_translation_and_fixed_protein(self):
        model = DiffGui(direction_config(), 28, 16, 5).eval()
        args = forward_args(labels())
        def fixed(module, unused, kw, out):
            mask = ~kw['coordinate_update_mask']
            torch.testing.assert_close(out[1][mask], kw['node_pos'][mask], atol=0, rtol=0)
        hook = model.denoiser.register_forward_hook(fixed, with_kwargs=True)
        pred = model(**args)
        q, _ = torch.linalg.qr(torch.randn(3,3))
        shift = torch.tensor([4., -3., 1.])
        for key in ('protein_pos', 'ligand_pos_pert', 'phore_pos_pert'):
            args[key] = args[key] @ q + shift
        args['phore_direction_pert'] = args['phore_direction_pert'] @ q
        out = model(**args)
        hook.remove()
        for key in ('pred_ligand_pos', 'pred_phore_pos'):
            torch.testing.assert_close(out[key], pred[key] @ q + shift, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(out['pred_phore_direction'], pred['pred_phore_direction'] @ q, atol=5e-5, rtol=5e-5)
        for key in ('pred_phore_valid', 'pred_phore_type', 'pred_ligand_node'):
            torch.testing.assert_close(out[key], pred[key], atol=5e-5, rtol=5e-5)

    def test_direction_affects_ligand_and_graphs_are_isolated(self):
        model = DiffGui(direction_config(), 28, 16, 5).eval()
        args = forward_args(labels())
        a = model(**args)
        args['phore_direction_pert'] = args['phore_direction_pert'].clone()
        args['phore_direction_pert'][:2] *= -3
        b = model(**args)
        self.assertGreater((a['pred_ligand_node'][:3]-b['pred_ligand_node'][:3]).abs().max().item(), 1e-8)
        for key in ('pred_ligand_node', 'pred_ligand_pos'):
            torch.testing.assert_close(a[key][3:], b[key][3:], atol=0, rtol=0)

    def test_sampling_cfg_and_unconditional_modes(self):
        d = labels()
        for mode in ('ori', 'no_lab'):
            c = direction_config(); c.train_mode = mode
            model = DiffGui(c, 28, 16, 5).eval()
            out = model.sample(**sample_args(d), phore_counts=[2,3])['phore']
            self.assertEqual(out['direction_traj'].shape, (5,5,3))
            validate_directions(out['direction'], out['has_direction'], 5)
            self.assertTrue(torch.isfinite(out['direction_raw']).all())

    def test_constraints_and_low_noise(self):
        d = labels(); model = DiffGui(direction_config(), 28,16,5).eval()
        for freeze in (False, True):
            p = phore_args(d, direction=d['phore_direction'], has_direction=d['phore_has_direction'], t_phore=1, freeze=freeze)
            out = model.sample(**sample_args(d), phore_start=p)['phore']
            validate_directions(out['direction'], out['has_direction'], 5)
            if freeze:
                torch.testing.assert_close(out['direction'], d['phore_direction'], atol=0, rtol=0)
                self.assertTrue(torch.equal(out['has_direction'], d['phore_has_direction']))
        bad = dict(pos=d['phore_pos'], type=d['phore_type'], batch=d['phore_batch'])
        with self.assertRaises(ValueError):
            model.sample(**sample_args(d), phore_start=bad)

    def test_validation_and_input_tiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'input.json'
            p.write_text(json.dumps([dict(type='HD', pos=[0,0,0], direction=[1,0,0], has_direction=True)]))
            pos, types, direction, mask = load_phore_file(p)
            tiled = tile_phores(pos, types, 2, 'cpu', direction, mask)
            self.assertEqual(tiled['direction'].shape, (2,3))
            p.write_text(json.dumps([dict(type='HD', pos=[0,0,0])]))
            with self.assertRaises(ValueError): load_phore_file(p)
        with self.assertRaises(ValueError): validate_directions(torch.ones(2,3), torch.ones(2), 2)

    def test_rotation_and_small_ligand(self):
        data = ProteinLigandData(ligand_pos=torch.randn(2,3), protein_pos=torch.randn(3,3),
            phore_pos=torch.tensor([[1.,0,0]]), phore_direction=torch.tensor([[1.,0,0]]))
        out = RandomRotation()(data)
        torch.testing.assert_close(out.phore_pos, out.phore_direction)
        module = PhoreDirection(8,4)
        pos = torch.randn(2,3)
        # One ligand atom: no nearest neighbors exist; should remain finite.
        result = module.edge_features(pos, torch.tensor([[0,1],[1,0]]), torch.tensor([True,False]),
            torch.tensor([False,True]), torch.zeros(2,dtype=torch.long), torch.randn(1,3), torch.tensor([[0.,1.]]))
        self.assertTrue(torch.isfinite(result).all())

    def test_protein_to_phore_direction_edge_and_zero_distance(self):
        module = PhoreDirection(8, 4).eval()
        # Node 0: protein, Node 1: ligand, Node 2: phore (at same pos as protein for r=0 check)
        pos = torch.tensor([[0., 0., 0.], [2., 0., 0.], [0., 0., 0.]])
        edges = torch.tensor([[2, 1, 0, 1], [0, 0, 1, 2]])  # p<-prot, l<-prot, prot<-l, l<-p
        lig_mask = torch.tensor([False, True, False])
        phore_mask = torch.tensor([False, False, True])
        batch = torch.zeros(3, dtype=torch.long)
        valid = torch.tensor([[0., 1.]])
        f0 = module.edge_features(pos, edges, lig_mask, phore_mask, batch, torch.tensor([[1., 0., 0.]]), valid)
        self.assertTrue(torch.isfinite(f0).all())
        # Non-phore edges (l<-prot, prot<-l) must be strictly zero; p<-prot and l<-p active.
        torch.testing.assert_close(f0[1:3], torch.zeros_like(f0[1:3]), atol=0, rtol=0)
        # Moving protein away from phore and flipping phore direction must change protein->phore edge feature.
        pos[2] = torch.tensor([0., 3., 0.])
        fa = module.edge_features(pos, edges, lig_mask, phore_mask, batch, torch.tensor([[0., 1., 0.]]), valid)
        fb = module.edge_features(pos, edges, lig_mask, phore_mask, batch, torch.tensor([[0., -1., 0.]]), valid)
        self.assertGreater((fa[0] - fb[0]).abs().max().item(), 1e-6)

    def test_dataset_direction_subset_and_batch_alignment(self):
        import pickle
        import lmdb
        import numpy as np
        import test_phore_data as fixture
        from utils.phore_data import AncPhoreDataset
        from torch_geometric.data import Batch
        f = fixture.DataTests(); f.setUp()
        try:
            env = lmdb.open(str(f.path), subdir=False, map_size=1024*1024)
            with env.begin(write=True) as txn:
                for key in (b'0', b'1', b'2'):
                    r = pickle.loads(txn.get(key)); k = len(r['phore_type'])
                    r['phore_has_direction'] = np.arange(k) % 2 == 0
                    r['phore_direction'] = np.zeros((k,3), dtype='float32')
                    r['phore_direction'][r['phore_has_direction'],0] = 1
                    txn.put(key,pickle.dumps(r))
            env.close()
            ds = AncPhoreDataset(f.path, training=True)
            a, b = ds[0], ds[1]
            np.testing.assert_array_equal(a.phore_has_direction.numpy(), a.phore_original_rows.numpy() % 2 == 0)
            batched = Batch.from_data_list([a,b], follow_batch=['phore_type'])
            validate_directions(batched.phore_direction, batched.phore_has_direction, 8)
            self.assertEqual(batched.phore_type_batch.tolist(), [0]*6+[1]*2)
        finally:
            f.tearDown()

    def test_baseline_checkpoint_compatibility(self):
        torch.manual_seed(7); base = DiffGui(config(False), 28, 16, 5)
        torch.manual_seed(7); new = DiffGui(config(True), 28, 16, 5)
        for k, v in base.state_dict().items():
            torch.testing.assert_close(v, new.state_dict()[k], atol=0, rtol=0)
        missing = new.load_state_dict(base.state_dict(), strict=False)
        self.assertFalse(missing.unexpected_keys)
        self.assertTrue(all(k.startswith('phore_') for k in missing.missing_keys))
        self.assertTrue(any(k.startswith('phore_direction_net.') for k in missing.missing_keys))
        self.assertTrue(any(k.startswith('phore_valid_transition.') for k in missing.missing_keys))
        no_dir = {k: v for k, v in inputs().items() if k not in ('phore_direction', 'phore_has_direction')}
        with self.assertRaises(ValueError): new.get_loss(**no_dir)


if __name__ == '__main__': unittest.main()
