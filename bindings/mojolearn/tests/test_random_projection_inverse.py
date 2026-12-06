# SPDX-License-Identifier: Apache-2.0
"""Random projection inverse_transform without compute_inverse_components (the public boundary).

scikit-learn's ``inverse_transform`` computes the pseudo-inverse of ``components_`` on each call when
``compute_inverse_components=False`` and keeps nothing; Mojolearn does the same (Andrew, 2026-12-06). The numbers
are the Mojo check checks/native_tests/rp_inverse_pinv.mojo; here: the call is accepted, it gives the same bits as
the model that stored the inverse at fit (one routine, one order), and no attribute is added.
"""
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
        np.testing.assert_array_equal(first.view(np.uint32), second.view(np.uint32))
        np.testing.assert_array_equal(first.view(np.uint32),
                                      np.asarray(stored.inverse_transform(y)).view(np.uint32))
        # computed per call, never kept
        self.assertFalse(hasattr(plain, "inverse_components_"))

    def test_gaussian(self):
        self.check(GaussianRandomProjection)

    def test_sparse(self):
        self.check(SparseRandomProjection, density=0.5)


if __name__ == "__main__":
    unittest.main()
