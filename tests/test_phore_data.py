import hashlib
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lmdb
import numpy as np
import torch
from torch_geometric.data import Batch
from utils.phore_data import AncPhoreDataset, _ENVS, load_splits
from utils.phore_prior import CountPrior
from utils.transforms import FeatureComplex, RandomRotation


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'records.lmdb'
        env = lmdb.open(str(self.path), subdir=False, map_size=1024 * 1024)
        with env.begin(write=True) as txn:
            for i, (k, m) in enumerate(((12, 7), (2, 8), (3, 30))):
                rng = np.random.default_rng(i)
                raw = dict(sample_id=str(i), protein_element=np.full(m, 6),
                           protein_pos=rng.normal(size=(m, 3)).astype('float32'),
                           protein_atom_to_aa_type=np.zeros(m, dtype='int64'), protein_is_backbone=np.zeros(m, dtype=bool),
                           ligand_element=np.array([6, 7, 8]), ligand_pos=rng.normal(size=(3, 3)).astype('float32'),
                           ligand_bond_index=np.array([[0, 1, 1, 2], [1, 0, 2, 1]]), ligand_bond_type=np.ones(4, dtype='int64'),
                           ligand_atom_feature=np.zeros((3, 8), dtype='int64'), ligand_hybridization=np.array(['SP3'] * 3),
                           phore_type=np.arange(k) % 10, phore_pos=np.arange(k * 3).reshape(k, 3).astype('float32'),
                           protein_filename='p.pdb', ligand_filename='l.sdf', logp=1., tpsa=2., sa=3., qed=.5, aff=6.)
                txn.put(str(i).encode(), pickle.dumps(raw))
        env.close()

    def tearDown(self):
        for key in list(_ENVS):
            if key[1] == str(self.path.resolve()):
                _ENVS.pop(key).close()
        self.tmp.cleanup()

    def test_cap_random_training_fixed_validation_and_batch(self):
        before = hashlib.sha256(self.path.read_bytes()).hexdigest()
        feat = FeatureComplex('aromatic', phore=True)
        train = AncPhoreDataset(self.path, feat, training=True)
        val = AncPhoreDataset(self.path, feat)
        self.assertEqual(len(train), 3)
        subsets = {tuple(train[0].phore_original_rows.tolist()) for _ in range(12)}
        self.assertGreater(len(subsets), 1)
        a, b = val[0], val[0]
        torch.testing.assert_close(a.phore_pos, b.phore_pos)
        self.assertEqual(len(a.phore_type), 6)
        batch = Batch.from_data_list([a, val[1]], follow_batch=feat.follow_batch, exclude_keys=feat.exclude_keys)
        self.assertEqual(batch.phore_type_batch.tolist(), [0] * 6 + [1] * 2)
        self.assertEqual(batch.ligand_halfedge_index[:, 3:].min().item(), 3)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), before)

    def test_prior_train_only_and_no_fallback(self):
        data = AncPhoreDataset(self.path)
        prior = CountPrior.from_dataset(data, ['0', '1'])
        self.assertEqual(prior.histogram[6, 7], 1)
        self.assertEqual(prior.histogram.sum(), 2)
        with self.assertRaises(ValueError):
            prior.sample(30)
        self.assertEqual(prior.sample(30, k=6), 6)
        target = Path(self.tmp.name) / 'prior.npz'
        prior.save(target)
        np.testing.assert_array_equal(CountPrior.load(target).probs, prior.probs)

    def test_rotation_shared_and_split_overlap_rejected(self):
        data = AncPhoreDataset(self.path, FeatureComplex('aromatic', phore=True))[0]
        before = torch.cat((data.protein_pos, data.ligand_pos, data.phore_pos))
        transformed = RandomRotation()(data)
        after = torch.cat((transformed.protein_pos, transformed.ligand_pos, transformed.phore_pos))
        torch.testing.assert_close(torch.cdist(before, before), torch.cdist(after, after), atol=2e-5, rtol=1e-5)
        path = Path(self.tmp.name) / 'split.json'
        path.write_text('{"train":["0"], "val":["0"]}')
        with self.assertRaises(ValueError):
            load_splits(path, ['0', '1'])


if __name__ == '__main__':
    unittest.main()
