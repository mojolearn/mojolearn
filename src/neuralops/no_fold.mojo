# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The one reduction shape of the neural-operator family and of the graph layers it shares with x_cnn (lane
nf-neural-ops, 2026-12-01; round 2). Its own file so the adapters and x_cnn/ops.mojo import it without a cycle. No
GPU import: the host bindings compile it.

IT IS THE PINNED GEMM CONTRACT'S FOLD (gemm/contract.mojo, mojolearn.identical.gemm.fp32.v1), spelled with the
contract's own helpers, not a second copy of them: the k terms of a reduction are cut into leaves of
`contract_leaf_size(k)` consecutive terms (one leaf, the plain ordered chain, for k <= 128); each leaf is
accumulated left to right from +0.0; each leaf partial ftz(acc) enters the contract's balanced tree through
`_fold_push` and the root comes out of `_fold_drain` (gemm/checks/gemm_fold.mojo, the host-safe
block of gemm/checks/gemm_identical.mojo that the tuned GEMM kernels and x_cnn use). So:
  - a channel dot (`push_mul_add`: `rtf_mul_add`, the contract's exact multiply-add step) gives the pinned GEMM's
    cell bit for bit: this family's dense layers and x_cnn's GEMM agree word for word;
  - a sum of terms (`push`: ftz(acc + ftz(term))) is x_cnn's graph row fold for rows of at most 128 terms, and the
    contract's tree above that.
The shape depends only on the term count, never on a thread, a task or a vendor.
"""
from checks.numerics import ftz
from checks.rtf_seam import rtf_mul_add
from gemm.checks.gemm_oracle import contract_leaf_size
from gemm.checks.gemm_fold import GEMM_FOLD_SLOTS, _fold_push, _fold_drain


struct NoFold(Copyable, Movable):
    """One reduction of a known term count in progress (module docstring)."""
    var stack: SIMD[DType.float32, GEMM_FOLD_SLOTS]
    var occ: Int
    var acc: Float32
    var leaf: Int
    var fill: Int

    @always_inline
    def __init__(out self, k: Int):
        self.stack = SIMD[DType.float32, GEMM_FOLD_SLOTS](0.0)
        self.occ = 0
        self.acc = Float32(0)
        self.leaf = contract_leaf_size(k)
        self.fill = 0

    @always_inline
    def _close(mut self):
        _ = _fold_push(self.stack, self.occ, ftz(self.acc))
        self.acc = Float32(0)
        self.fill = 0

    @always_inline
    def push(mut self, v: Float32):
        """Add the next term (in the stated order) to the open leaf."""
        self.acc = ftz(self.acc + ftz(v))
        self.fill += 1
        if self.fill == self.leaf:
            self._close()

    @always_inline
    def push_mul_add(mut self, a: Float32, b: Float32):
        """The contract's leaf step: acc = rtf_mul_add(ftz(a), ftz(b), acc)."""
        self.acc = rtf_mul_add(ftz(a), ftz(b), self.acc)
        self.fill += 1
        if self.fill == self.leaf:
            self._close()

    @always_inline
    def result(mut self) -> Float32:
        """The root: the open leaf closes, then the contract's drain; +0 for no term."""
        if self.fill > 0:
            self._close()
        return ftz(_fold_drain(self.stack, self.occ))
