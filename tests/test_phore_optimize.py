"""Reference-ligand start (optimization) and input-pharmacophore sampling."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from models.model import DiffGui
from test_phore_inplace import config, inputs
from utils.phore_input import PHORE_TYPES, halfedge_types, load_phore_file, tile_phores

KEYS = ('protein_node', 'protein_pos', 'protein_batch', 'ligand_batch', 'halfedge_index', 'halfedge_batch', 'batch_lab')


def sample_args(d):
    return dict(n_graphs=2, gui_strength=1., **{k: d[k] for k in KEYS})


def start_args(d, t_start):
    return dict(t_start=t_start, ligand_pos=d['ligand_pos'], ligand_node=d['ligand_node'],
                ligand_halfedge=d['halfedge_type'])


def phore_args(d, **extra):
    base = dict(pos=d['phore_pos'], type=d['phore_type'], batch=d['phore_batch'],
                direction=d['phore_direction'], has_direction=d['phore_has_direction'])
    base.update(extra)
    return base


class OptimizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_start_from_reference_runs_only_remaining_steps(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        out = model.sample(**sample_args(d), start=start_args(d, 1), phore_start=phore_args(d))
        self.assertEqual(out['traj'][1].shape, (3, 6, 3))  # initial state + steps t=1, 0
        self.assertEqual(out['phore']['pos_traj'].shape, (3, 5, 3))
        self.assertTrue(torch.isfinite(out['pred'][1]).all())
        self.assertTrue(torch.isfinite(out['phore']['pos']).all())
        # the first trajectory entry is the diffused reference, not pure noise
        torch.manual_seed(0)
        low = model.sample(**sample_args(d), start=start_args(d, 0), phore_start=phore_args(d))
        self.assertEqual(low['traj'][1].shape, (2, 6, 3))
        self.assertLess((low['traj'][1][0] - d['ligand_pos']).abs().max().item(), 0.5)

    def test_ligand_only_optimization_with_joint_model(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        out = model.sample(**sample_args(d), start=start_args(d, 2), phore_counts=[2, 3])
        self.assertEqual(out['phore']['pos'].shape, (5, 3))

    def test_frozen_phore_is_reported_unchanged(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        out = model.sample(**sample_args(d), start=start_args(d, 3), phore_start=phore_args(d, freeze=True))
        torch.testing.assert_close(out['phore']['pos'], d['phore_pos'], atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(out['phore']['type'], d['phore_type']))
        self.assertEqual(out['phore']['pred_pos'].shape, (5, 3))

    def test_constraint_generation_from_noise_with_input_phore(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        out = model.sample(**sample_args(d), phore_start=phore_args(d, freeze=True))
        self.assertEqual(out['traj'][1].shape, (5, 6, 3))
        torch.testing.assert_close(out['phore']['pos'], d['phore_pos'], atol=1e-5, rtol=1e-5)

    def test_low_noise_phore_variant(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        out = model.sample(**sample_args(d), start=start_args(d, 3), phore_start=phore_args(d, t_phore=1))
        self.assertEqual(out['phore']['pos_traj'].shape, (5, 5, 3))
        self.assertLess((out['phore']['pos_traj'][0] - d['phore_pos']).abs().max().item(), 3.0)

    def test_invalid_requests(self):
        d = inputs()
        joint = DiffGui(config(), 28, 16, 5).eval()
        with self.assertRaises(ValueError):
            joint.sample(**sample_args(d), start=start_args(d, 4), phore_counts=[2, 3])
        with self.assertRaises(ValueError):
            joint.sample(**sample_args(d), start=start_args(d, 1), phore_start=phore_args(d, t_phore=2))
        short = start_args(d, 1)
        short['ligand_node'] = short['ligand_node'][:-1]
        with self.assertRaises(ValueError):
            joint.sample(**sample_args(d), start=short, phore_counts=[2, 3])
        with self.assertRaises(ValueError):
            joint.sample(**sample_args(d), phore_start=dict(phore_args(d), batch=torch.tensor([0, 0, 0, 0, 0])))
        base = DiffGui(config(False), 28, 16, 5).eval()
        with self.assertRaises(ValueError):
            base.sample(**sample_args(d), phore_start=phore_args(d))
        out = base.sample(**sample_args(d), start=start_args(d, 1))  # baseline model can also refine a ligand
        self.assertEqual(out['traj'][1].shape, (3, 6, 3))

    def test_default_sampling_unchanged_by_new_arguments(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        torch.manual_seed(5)
        a = model.sample(**sample_args(d), phore_counts=[2, 3])
        torch.manual_seed(5)
        b = model.sample(**sample_args(d), phore_counts=[2, 3], start=None, phore_start=None)
        torch.testing.assert_close(a['pred'][1], b['pred'][1], rtol=0, atol=0)
        torch.testing.assert_close(a['phore']['pos'], b['phore']['pos'], rtol=0, atol=0)
        self.assertEqual(a['traj'][1].shape, (5, 6, 3))

    def test_semi_constrained_release_t_in_sample(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        torch.manual_seed(7)
        semi = model.sample(**sample_args(d), phore_start=phore_args(d, release_t=2))
        self.assertEqual(semi['traj'][1].shape, (5, 6, 3))
        self.assertEqual(semi['phore']['pos_traj'].shape, (5, 5, 3))
        self.assertTrue(torch.isfinite(semi['pred'][1]).all())
        self.assertTrue(torch.isfinite(semi['phore']['pos']).all())
        # Semi-constrained allows the final pharmacophore to be refined rather than reporting raw input
        self.assertNotIn('pred_pos', semi['phore'])
        self.assertGreater((semi['phore']['pos'] - d['phore_pos']).abs().max().item(), 1e-6)
        with self.assertRaises(ValueError):
            model.sample(**sample_args(d), phore_start=phore_args(d, release_t=4))

    def test_sample_frag_with_phore_and_async_t_start(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        # Use first 2 atoms of each 3-atom ligand as the kept fragment (total ligand = 6 > frag = 4)
        frag_idx = torch.tensor([0, 1, 3, 4])
        frag_node = d['ligand_node'][frag_idx]
        frag_pos = d['ligand_pos'][frag_idx]
        frag_batch = torch.tensor([0, 0, 1, 1])
        frag_halfedge_index = torch.tensor([[0, 2], [1, 3]])
        frag_halfedge_type = torch.tensor([1, 2])
        frag_halfedge_batch = torch.tensor([0, 1])
        frag_kwargs = dict(
            **sample_args(d),
            frag_node=frag_node, frag_pos=frag_pos, frag_batch=frag_batch,
            frag_halfedge_type=frag_halfedge_type, frag_halfedge_index=frag_halfedge_index,
            frag_halfedge_batch=frag_halfedge_batch, gen_mode='frag_diff',
        )
        # Async-window start at t_start=2 (runs steps 2, 1, 0 -> 4 trajectory entries) with free/semi phore
        out = model.sample_frag(**frag_kwargs, t_start=2, phore_start=phore_args(d))
        self.assertEqual(out['traj'][1].shape, (4, 6, 3))
        self.assertEqual(out['phore']['pos_traj'].shape, (4, 5, 3))
        self.assertTrue(torch.isfinite(out['pred'][1]).all())
        self.assertTrue(torch.isfinite(out['phore']['pos']).all())

        # Hard-constrained frag_diff keeps input pharmacophore unchanged
        frozen = model.sample_frag(**frag_kwargs, t_start=2, phore_start=phore_args(d, freeze=True))
        torch.testing.assert_close(frozen['phore']['pos'], d['phore_pos'], atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(frozen['phore']['type'], d['phore_type']))

        # Semi-constrained frag_diff releases pharmacophore below release_t
        semi = model.sample_frag(**frag_kwargs, t_start=3, phore_start=phore_args(d, release_t=2))
        self.assertEqual(semi['traj'][1].shape, (5, 6, 3))
        self.assertNotIn('pred_pos', semi['phore'])

        # Baseline (no phore) still works and rejects phore_start
        base = DiffGui(config(False), 28, 16, 5).eval()
        base_out = base.sample_frag(**frag_kwargs)
        self.assertNotIn('phore', base_out)
        self.assertEqual(base_out['traj'][1].shape, (5, 6, 3))
        with self.assertRaises(ValueError):
            base.sample_frag(**frag_kwargs, phore_start=phore_args(d))

    def _make_frag_kwargs(self, d):
        frag_idx = torch.tensor([0, 1, 3, 4])
        return dict(
            **sample_args(d),
            frag_node=d['ligand_node'][frag_idx],
            frag_pos=d['ligand_pos'][frag_idx],
            frag_batch=torch.tensor([0, 0, 1, 1]),
            frag_halfedge_type=torch.tensor([1, 2]),
            frag_halfedge_index=torch.tensor([[0, 2], [1, 3]]),
            frag_halfedge_batch=torch.tensor([0, 1]),
            gen_mode='frag_diff',
        )

    def test_unified_dual_scale_full_horizon_matches_sample_frag(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        frag_kwargs = self._make_frag_kwargs(d)
        # Full horizon t = T-1 -> 0: fragment clamped through t=0 (frag_release_t=0), phore released at t=2
        torch.manual_seed(11)
        out_wrapper = model.sample_frag(
            **frag_kwargs, frag_release_t=0, phore_start=phore_args(d, release_t=2)
        )
        torch.manual_seed(11)
        frag_start = dict(
            frag_node=frag_kwargs['frag_node'], frag_pos=frag_kwargs['frag_pos'],
            frag_batch=frag_kwargs['frag_batch'], frag_halfedge_type=frag_kwargs['frag_halfedge_type'],
            frag_halfedge_index=frag_kwargs['frag_halfedge_index'],
            frag_halfedge_batch=frag_kwargs['frag_halfedge_batch'],
            gen_mode='frag_diff', release_t=0,
        )
        out_unified = model.sample(
            **sample_args(d), frag_start=frag_start, phore_start=phore_args(d, release_t=2)
        )
        self.assertEqual(out_wrapper['traj'][1].shape, (5, 6, 3))
        self.assertEqual(out_wrapper['phore']['pos_traj'].shape, (5, 5, 3))
        self.assertTrue(out_wrapper['phore']['fix_mask'].all())
        torch.testing.assert_close(out_wrapper['pred'][1], out_unified['pred'][1], rtol=0, atol=0)
        torch.testing.assert_close(out_wrapper['phore']['pos'], out_unified['phore']['pos'], rtol=0, atol=0)

    def test_partial_pharmacophore_completion_semi_and_freeze(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        # d has 2 anchors on graph 0 and 3 anchors on graph 1 -> complete to [4, 5] (total 9)
        expected_mask = torch.tensor([True, True, False, False, True, True, True, False, False])

        torch.manual_seed(13)
        semi = model.sample(**sample_args(d), phore_start=phore_args(d, release_t=2, total_counts=[4, 5]))
        self.assertEqual(semi['phore']['pos'].shape, (9, 3))
        self.assertEqual(semi['phore']['pos_traj'].shape, (5, 9, 3))
        self.assertTrue(torch.equal(semi['phore']['fix_mask'], expected_mask))
        self.assertTrue(torch.isfinite(semi['phore']['pos']).all())
        self.assertNotIn('pred_pos', semi['phore'])

        torch.manual_seed(17)
        frozen = model.sample(**sample_args(d), phore_start=phore_args(d, freeze=True, total_counts=[4, 5]))
        self.assertEqual(frozen['phore']['pos'].shape, (9, 3))
        self.assertTrue(torch.equal(frozen['phore']['fix_mask'], expected_mask))
        # Anchored entries match input verbatim; free entries match network predictions
        torch.testing.assert_close(frozen['phore']['pos'][expected_mask], d['phore_pos'], atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(frozen['phore']['type'][expected_mask], d['phore_type']))
        torch.testing.assert_close(
            frozen['phore']['pos'][~expected_mask], frozen['phore']['pred_pos'][~expected_mask], rtol=0, atol=0
        )
        self.assertTrue(torch.equal(
            frozen['phore']['type'][~expected_mask], frozen['phore']['pred_type'][~expected_mask]
        ))

        # Invalid total_counts (< fixed count or > 6) must raise ValueError
        with self.assertRaises(ValueError):
            model.sample(**sample_args(d), phore_start=phore_args(d, release_t=2, total_counts=[1, 3]))
        with self.assertRaises(ValueError):
            model.sample(**sample_args(d), phore_start=phore_args(d, release_t=2, total_counts=[4, 7]))

    def test_partial_pharmacophore_completion_with_fragment_growth(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        frag_kwargs = self._make_frag_kwargs(d)
        out = model.sample_frag(
            **frag_kwargs,
            phore_start=phore_args(d, release_t=2, total_counts=[4, 5]),
        )
        self.assertEqual(out['traj'][1].shape, (5, 6, 3))
        self.assertEqual(out['phore']['pos'].shape, (9, 3))
        self.assertEqual(int(out['phore']['fix_mask'].sum().item()), 5)
        self.assertTrue(torch.isfinite(out['pred'][1]).all())
        self.assertTrue(torch.isfinite(out['phore']['pos']).all())

    def test_frag_scheduled_release_and_validation(self):
        model = DiffGui(config(), 28, 16, 5).eval()
        d = inputs()
        frag_kwargs = self._make_frag_kwargs(d)
        torch.manual_seed(19)
        keep_all = model.sample_frag(**frag_kwargs, frag_release_t=0, phore_counts=[2, 3])
        torch.manual_seed(19)
        relax_late = model.sample_frag(**frag_kwargs, frag_release_t=2, phore_counts=[2, 3])
        self.assertEqual(relax_late['traj'][1].shape, (5, 6, 3))
        self.assertTrue(torch.isfinite(relax_late['pred'][1]).all())
        # Releasing the fragment below step 2 changes the final ligand trajectory
        self.assertGreater((keep_all['pred'][1] - relax_late['pred'][1]).abs().max().item(), 1e-6)

        with self.assertRaises(ValueError):
            model.sample_frag(**frag_kwargs, frag_release_t=4, phore_counts=[2, 3])
        with self.assertRaises(ValueError):
            model.sample(**sample_args(d), phore_start=phore_args(d, freeze=True, release_t=2))
        with self.assertRaises(ValueError):
            model.sample(
                **sample_args(d), start=start_args(d, 2),
                frag_start=dict(
                    frag_node=frag_kwargs['frag_node'], frag_pos=frag_kwargs['frag_pos'],
                    frag_batch=frag_kwargs['frag_batch'], frag_halfedge_type=frag_kwargs['frag_halfedge_type'],
                    frag_halfedge_index=frag_kwargs['frag_halfedge_index'],
                    frag_halfedge_batch=frag_kwargs['frag_halfedge_batch'],
                ),
                phore_counts=[2, 3],
            )


class InputTests(unittest.TestCase):
    def write(self, items):
        path = Path(tempfile.mkdtemp()) / 'phore.json'
        path.write_text(json.dumps(items), encoding='utf8')
        return path

    def test_load_phore_file(self):
        pos, types, direction, valid = load_phore_file(self.write([
            {'type': 'hd', 'pos': [1, 2, 3], 'direction': [1, 0, 0], 'has_direction': True},
            {'type': 'AR', 'pos': [0, 0, 1.5], 'direction': [0, 0, 0], 'has_direction': False},
        ]))
        self.assertEqual(types.tolist(), [PHORE_TYPES.index('HD'), PHORE_TYPES.index('AR')])
        self.assertEqual(pos.shape, (2, 3))
        self.assertEqual(direction.shape, (2, 3))
        self.assertEqual(valid.tolist(), [True, False])
        pos, _, _, _ = load_phore_file(self.write({'pharmacophores': [
            {'type': 'HA', 'pos': [0, 0, 0], 'direction': [0, 1, 0], 'has_direction': True}]}))
        self.assertEqual(len(pos), 1)

    def test_rejects_bad_files(self):
        for bad in ([], [{'type': 'EX', 'pos': [0, 0, 0], 'direction': [0, 0, 0], 'has_direction': False}],
                    [{'type': 'HD', 'pos': [0, 0], 'direction': [1, 0, 0], 'has_direction': True}],
                    [{'type': 'HD', 'pos': [0, 0, 0]}],
                    [{'type': 'HD', 'pos': [0, 0, 0], 'direction': [0, 0, 0], 'has_direction': False}] * 7):
            with self.assertRaises(ValueError):
                load_phore_file(self.write(bad))

    def test_halfedge_types_follow_triu_order(self):
        bonds = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        types = torch.tensor([2, 2, 1, 1])
        self.assertEqual(halfedge_types(3, bonds, types).tolist(), [2, 0, 1])
        self.assertEqual(halfedge_types(2, torch.empty(2, 0, dtype=torch.long), torch.empty(0, dtype=torch.long)).tolist(), [0])

    def test_tile_phores(self):
        tiled = tile_phores(torch.zeros(2, 3), torch.tensor([1, 2]), 3, 'cpu',
                            torch.tensor([[1., 0., 0.], [0., 0., 0.]]), torch.tensor([True, False]))
        self.assertEqual(tiled['batch'].tolist(), [0, 0, 1, 1, 2, 2])
        self.assertEqual(tiled['type'].tolist(), [1, 2] * 3)
        self.assertEqual(tiled['direction'].shape, (6, 3))
        self.assertEqual(tiled['has_direction'].tolist(), [True, False] * 3)


if __name__ == '__main__':
    unittest.main()
