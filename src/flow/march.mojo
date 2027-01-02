# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WALK OVER A SIMULATION'S TIME STEPS, FORWARD AND BACK (lane S15), the one of every scheme of this unit: flow/mode_steps.mojo in Fourier space,
flow/walls.mojo on the staggered grid, flow/volumes.mojo over cells, flow/lattice.mojo over a lattice. A scheme says how one step is taken and how its
transpose is, over words of its own E (pkpd/width_steps.mojo).

WHAT A BACKWARD KEEPS: every k-th state (autograd/solver_node.mojo `SolverStates`, the rule of pde's finite differences), and those of one segment
at a time; the states between are made again. The gradient does not depend on k: the same steps from the same words make the same words.

CARE: nothing here waits, reads back or allocates inside the steps (a scheme's own Fourier passes do: flow/transform.mojo). The step has the length that the caller
says, so no step is decided on the host and no speed comes home. State: none."""
from autograd.solver_node import SOLVER_DEFAULT_ROOT, SolverStates, solver_keep
from flow.transform import Laid
from stiff.column import StiffArgsOf, StiffColumn, StiffWords, word_bytes


trait MarchStep:
    """One step of a scheme, on states of `words` words E."""

    comptime ON_DEVICE: Bool
    comptime E: DType

    def words(self) -> Int:
        ...

    def step(mut self, mut col: StiffColumn[Self.ON_DEVICE], step: Int, y: Int, new: Int) raises:
        """Step `step`, from the state at y into `new`."""
        ...

    def step_back(mut self, mut col: StiffColumn[Self.ON_DEVICE], step: Int, y: Int, lam: Int) raises:
        """`lam`, the gradient in the state after step `step`, becomes the one in the state y before it; the gradients in the scheme's numbers gain
        theirs."""
        ...


def marched[S: MarchStep & Movable & Deinitable](mut scheme: S, mut col: StiffColumn[S.ON_DEVICE], first: Int, count: Int, y: Int,
                                                other: Int) raises -> Int:
    """`count` steps from the state y, step `first` the first; the address of the last state, y or `other`."""
    var at = y
    var next = other
    for k in range(count):  # driver-loop: over the time steps
        scheme.step(col, first + k, at, next)
        swap(at, next)
    return at


def marched_back[S: MarchStep & Movable & Deinitable](mut scheme: S, mut col: StiffColumn[S.ON_DEVICE], steps: Int, every: Int, y: Int, other: Int,
                                                     lam: Int) raises:
    """From the gradient `lam` in the state after `steps` steps from y to the one in y, in place. y and `other` are written over."""
    var held = SolverStates(steps, solver_keep(steps, every, SOLVER_DEFAULT_ROOT), 1, 0, True)
    var words = scheme.words()
    var each = word_bytes[S.E]() * words
    var kept = col.room[S.E](held.segments() * words)
    var window = col.room[S.E](held.keep * words) if held.keep > 1 else 0
    var at = y
    var next = other
    for s in range(held.segments()):  # driver-loop: over the kept states
        copied[S.E](col, kept + s * each, at, words)
        if s + 1 < held.segments():
            at = marched(scheme, col, s * held.keep, held.keep, at, next)
            next = y if at == other else other
    for back in range(held.segments()):  # driver-loop: over the segments, the last first
        var s = held.segments() - 1 - back
        var first = s * held.keep
        var count = min(held.keep, steps - first)
        if window != 0:
            copied[S.E](col, window, kept + s * each, words)
            for k in range(1, count):  # driver-loop: over the segment's steps
                scheme.step(col, first + k - 1, window + (k - 1) * each, window + k * each)
        for k in range(count - 1, -1, -1):  # driver-loop: over the segment's steps, the last first
            scheme.step_back(col, first + k, window + k * each if window != 0 else kept + s * each, lam)


def copied[DEVICE: Bool, //, W: DType](mut col: StiffColumn[DEVICE], into: Int, src: Int, words: Int) raises:
    """`words` words W at `src` into those at `into`."""
    col.word_cells[Laid[W, 1]](words, 1, StiffArgsOf[W](), StiffWords(a=into, b=src))
