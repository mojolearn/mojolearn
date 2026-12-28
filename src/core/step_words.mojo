# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF A STEP, AND THE ONE PLACE THEY ARE READ AND WRITTEN (audit w1000a, 2026-12-28). core/step_run.mojo hands a
step's item the call's int32 words and 64-bit words as two pointers; a body that takes them as `StepWords` names a word by
its place, `i.load(k)`, and the raw pointer is touched in the methods below and nowhere else.

Cost: none. One pointer, no check, every method inlined: a load is the load and a store the store the body had. The field is
MutUntrackedOrigin, as a struct field must be (AGENTS.md part 6); the owner is the run's buffer, which outlives its steps
(core/step_run.mojo LIFETIMES). Leaf; no state."""
from std.atomic import Atomic


struct StepWords[D: DType](ImplicitlyCopyable, Movable):
    var at: MutPointer[Scalar[Self.D], MutUntrackedOrigin]

    @always_inline
    def __init__[o: MutOrigin, //](out self, at: MutPointer[Scalar[Self.D], o]):
        self.at = at.unsafe_origin_cast[MutUntrackedOrigin]()

    @always_inline
    def load(self, k: Int) -> Scalar[Self.D]:
        return self.at.unsafe_load(k)

    @always_inline
    def store(self, k: Int, v: Scalar[Self.D]):
        self.at.unsafe_store(k, v)

    @always_inline
    def lanes[W: Int](self, k: Int) -> SIMD[Self.D, W]:
        """The W words from k on, as one vector of a host loop."""
        return self.at.unsafe_load[width=W](k)

    @always_inline
    def put_lanes[W: Int](self, k: Int, v: SIMD[Self.D, W]):
        self.at.unsafe_store(k, v)

    @always_inline
    def lower_to(self, k: Int, v: Scalar[Self.D]):
        """Word k becomes the lesser of itself and v, whichever items ask at the same time."""
        _ = Atomic.min(self.at.unsafe_offset(k), v)

    @always_inline
    def raise_to(self, k: Int, v: Scalar[Self.D]):
        """The greater, likewise."""
        _ = Atomic.max(self.at.unsafe_offset(k), v)

    @always_inline
    def add_to(self, k: Int, v: Scalar[Self.D]) -> Scalar[Self.D]:
        """Word k += v; the word before. For integers: their sum does not depend on the order the items land in."""
        return Atomic.fetch_add(self.at.unsafe_offset(k), v)


comptime StepInt32s = StepWords[DType.int32]
comptime StepUInt64s = StepWords[DType.uint64]
