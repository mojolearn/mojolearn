# SPDX-License-Identifier: Apache-2.0
"""Random projection inverse_transform without compute_inverse_components (the public boundary).

scikit-learn's ``inverse_transform`` computes the pseudo-inverse of ``components_`` when
``compute_inverse_components=False``; Mojolearn computes it at the first call and keeps it with the fitted state
until the next fit (Andrew and the orchestrator, 2026-12-06). The numbers are the Mojo check
checks/native_tests/rp_inverse_pinv.mojo; here: the call is accepted, it gives the same bits as the model that
stored the inverse at fit (one routine, one order) on every call, no attribute is added, ``components_`` is frozen
under the kept inverse, and an assigned ``components_`` or a refit is followed.
"""
import pickle
import unittest

import numpy as np

from mojolearn import GaussianRandomProjection, SparseRandomProjection


class RandomProjectionInverseTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(3).random((40, 12), dtype=np.float32)

    def check(self, cls, **kwargs):
        plain = cls(n_components=5, random_state=7, **kwargs).fit(self.x)
        stored = cls(n_components=5, random_state=7, compute_inverse_components=True, **kwargs).fit(self.x)
        self.assertFalse(hasattr(plain, "inverse_components_"))
        y = np.asarray(plain.transform(self.x[:6]))
        first = np.asarray(plain.inverse_transform(y))
        second = np.asarray(plain.inverse_transform(y))
        self.assertEqual(first.shape, (6, 12))
        self.assertEqual(first.dtype, np.float32)
        expected = np.asarray(stored.inverse_transform(y)).view(np.uint32)
        np.testing.assert_array_equal(first.view(np.uint32), expected)
        np.testing.assert_array_equal(second.view(np.uint32), expected)
        # kept with the state, never published
        self.assertFalse(hasattr(plain, "inverse_components_"))
        # a pickled model carries no inverse and makes the same one again
        again = pickle.loads(pickle.dumps(plain))
        self.assertFalse(hasattr(again, "inverse_components_"))
        np.testing.assert_array_equal(np.asarray(again.inverse_transform(y)).view(np.uint32), expected)
        # the kept inverse is made from components_: their words are frozen under it
        with self.assertRaises((ValueError, TypeError)):
            plain.components_[0, 0] = 1.0
        # an assigned components_ is followed (the inverse is made again from the new words)
        other = cls(n_components=5, random_state=8, compute_inverse_components=True, **kwargs).fit(self.x)
        plain.components_ = np.array(np.asarray(other.components_), copy=True)
        np.testing.assert_array_equal(np.asarray(plain.inverse_transform(y)).view(np.uint32),
                                      np.asarray(other.inverse_transform(y)).view(np.uint32))
        # a refit drops it
        plain.fit(self.x)
        np.testing.assert_array_equal(np.asarray(plain.inverse_transform(y)).view(np.uint32), expected)

    def test_gaussian(self):
        self.check(GaussianRandomProjection)

    def test_sparse(self):
        self.check(SparseRandomProjection, density=0.5)


if __name__ == "__main__":
    unittest.main()
