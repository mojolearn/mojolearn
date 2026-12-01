# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The one reduction shape of the neural-operator family (lane nf-neural-ops, 2026-12-01; hazard row 2 of
neuralops/no_body.mojo). Its own file so the adapters (pde/neuralops_spectral.mojo, chem/neuralops_features.mojo)
and the body import it without a cycle. No GPU import: the host binding compiles it.

The terms, in the order the caller states, are added in leaves of NO_LEAF consecutive terms (left to right); the
leaf sums combine by the binary-counter tree: after leaf j closes, while the count of closed leaves is even, the top
two partial sums are replaced by (lower + upper); at the end the remaining partials combine from the top down,
(lower + upper). For a power-of-two leaf count that is the balanced pairwise tree. The shape depends only on the
term count, never on a thread, a task or a vendor; every add is flushed (`ftz`).
"""
from checks.numerics import ftz

#: The leaf width of every reduction.
comptime NO_LEAF = 16


struct NoFold(Copyable, Movable):
    """One reduction in progress. At most 2**31 leaves, so the stack of partial sums never holds more than 32
    words (a register vector, indexed by the depth)."""
    var stack: SIMD[DType.float32, 32]
    var depth: Int
    var leaves: Int
    var acc: Float32
    var fill: Int

    @always_inline
    def __init__(out self):
        self.stack = SIMD[DType.float32, 32](0)
        self.depth = 0
        self.leaves = 0
        self.acc = Float32(0)
        self.fill = 0

    @always_inline
    def _close(mut self):
        self.stack[self.depth] = self.acc
        self.depth += 1
        self.leaves += 1
        self.acc = Float32(0)
        self.fill = 0
        var c = self.leaves
        while c % 2 == 0:  # the binary counter's carries: equal-size partials combine, lower + upper
            self.stack[self.depth - 2] = ftz(self.stack[self.depth - 2] + self.stack[self.depth - 1])
            self.depth -= 1
            c = c // 2

    @always_inline
    def push(mut self, v: Float32):
        """Add the next term (in the stated order)."""
        self.acc = ftz(self.acc + v)
        self.fill += 1
        if self.fill == NO_LEAF:
            self._close()

    @always_inline
    def result(mut self) -> Float32:
        """The fold of every term pushed (+0 for none): the open leaf closes, then the partials combine top down."""
        if self.fill > 0:
            self._close()
        if self.depth == 0:
            return Float32(0)
        while self.depth > 1:  # the remaining partials, top down: lower + upper
            self.stack[self.depth - 2] = ftz(self.stack[self.depth - 2] + self.stack[self.depth - 1])
            self.depth -= 1
        return self.stack[0]
