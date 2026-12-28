# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SEQUENCES OF THE FILTER DESIGNS' STEPS that one launch takes (lane w796, 2026-12-23): the steps are
signal/design_cells.mojo's, their order is here, once for every column. `DesignSteps` runs one step whole before the next one
begins: on the device a team of threads shares a step's elements and meets at a barrier, on the host the cores share them
(signal/design_run.mojo). So a sequence takes no launch a step, and what it decides on the way (how many extremes are too
many, when the conjugate gradients end) costs no wait: every thread of a team reads the deciding word between the barrier
after its step and the next one, and no sequence writes such a word in the step that follows.

  DQ_POINTS      remez: the deviation and the polynomial through the present extremes
  DQ_EXCHANGE    remez: the extremes of the error, from the blocks' lists, for the next points; the verdict's four words
  DQ_EQUATIONS   firls: stages of the normal equations and their Cholesky solution
  DQ_LEAST_NORM  firls: the solution of least norm of equations that do not determine the taps
  DQ_RIPPLES, DQ_LEAST  minimum_phase: the two words its logarithm needs

`RemezWords` and `LeastSquaresWords` are the places of a design's arrays among its words. No state, no allocation, no
launch."""
from core.d64_words import D64, D64_ZERO, ddiv, dgt, dmul
from signal.design_cells import (
    DC_BACK, DC_CHOLESKY, DC_COPY, DC_DROP_END, DC_DROP_PAIR, DC_EQUATIONS, DC_GATHER, DC_JOIN, DC_LEAST, DC_LEAST_POSITIVE,
    DC_LEVEL, DC_MOMENTS, DC_MOST, DC_MOST_SIZE, DC_MOVED, DC_NEIGHBOURS, DC_NORM_IMAGE, DC_NORM_START, DC_NORM_STEP,
    DC_NORM_TURN, DC_RIPPLES, DC_SUM, DC_SYMMETRIC, DC_TERMS, DC_TWO, DC_WEIGH, DC_WHERE_LEAST, DESIGN_BLOCK, DESIGN_FOLD,
    RG_ARRAYS, RG_ERROR, RX_ARRAYS, RX_BARY, RX_ONE, RX_TWO, StepArgs,
)
from signal.design_words import DW

comptime DQ_POINTS = 0
comptime DQ_EXCHANGE = 1
comptime DQ_EQUATIONS = 2
comptime DQ_LEAST_NORM = 3
comptime DQ_RIPPLES = 4
comptime DQ_LEAST = 5

#: the verdict of an exchange, the first words of a remez design: the number of the error's extremes, the deviation, 1 when a
#: point moved, the largest error
comptime RV_COUNT = 0
comptime RV_DEVIATION = 1
comptime RV_MOVED = 2
comptime RV_LARGEST = 3
comptime RV_WORDS = 4


trait DesignSteps:
    def step[CELL: Int](self, w: DW, units: Int, work: Int, a: StepArgs):
        """The step CELL over its elements 0 .. units - 1, all of them made when it returns; `work` its scalar operations,
        about."""
        ...


def design_fold_words(count: Int) -> Int:
    """The scratch of a fold: count / 32, then a thirty-second of that, .., each rounded up."""
    return count // 16 + 8


@always_inline
def _folded[CELL: Int, S: DesignSteps](s: S, w: DW, src: Int, count: Int, scratch: Int, keys: Int = 0) -> Int:
    """`count` words at `src` folded into one by a step of design_cells' folds; answers its place. `scratch`:
    `design_fold_words(count)` words of their own. `keys`: DC_WHERE_LEAST's, whose `src` may be -1."""
    var units = (count + DESIGN_FOLD - 1) // DESIGN_FOLD
    s.step[CELL](w, units, 2 * count, StepArgs(src, scratch, count, keys))
    var at = scratch
    while units > 1:  # the folds' levels (four for a million elements)
        var left = units
        var to = at + left
        units = (left + DESIGN_FOLD - 1) // DESIGN_FOLD
        s.step[CELL](w, units, 2 * left, StepArgs(at, to, left, keys))
        at = to
    return at


# ---------------------------------------------------------------- remez


struct RemezWords(ImplicitlyCopyable, Movable):
    """The places of an exchange over a grid of `grid` points with `nz` extremes: the verdict, the grid's arrays, the extremes',
    two lists of extremes and their counts, the errors two neighbours make, two folds' scratch."""

    var grid: Int
    var nz: Int
    var blocks: Int
    var room: Int
    var g: Int
    var error: Int
    var z: Int
    var found: Int
    var spare: Int
    var held: Int
    var held_spare: Int
    var pairs: Int
    var fold_one: Int
    var fold_two: Int
    var end: Int

    @always_inline
    def __init__(out self, grid: Int, nz: Int):
        self.grid = grid
        self.nz = nz
        self.blocks = (grid + DESIGN_BLOCK - 1) // DESIGN_BLOCK
        self.room = self.blocks * DESIGN_BLOCK
        self.g = RV_WORDS
        self.error = self.g + RG_ERROR * grid
        self.z = self.g + RG_ARRAYS * grid
        self.found = self.z + RX_ARRAYS * nz
        self.spare = self.found + self.room
        self.held = self.spare + self.room
        self.held_spare = self.held + self.blocks
        self.pairs = self.held_spare + self.blocks
        self.fold_one = self.pairs + grid
        self.fold_two = self.fold_one + design_fold_words(grid)
        self.end = self.fold_two + design_fold_words(grid)


@always_inline
def _remez_points[S: DesignSteps](s: S, w: DW, p: RemezWords):
    """The words of the polynomial through the extremes, whose errors alternate and are one size over the weights."""
    var nz = p.nz
    s.step[DC_GATHER](w, nz, 4 * nz, StepArgs(p.g, p.grid, p.z, nz))
    s.step[DC_WEIGH](w, nz, 3 * nz * nz, StepArgs(p.z, nz))
    var most = _folded[DC_MOST_SIZE](s, w, p.z + RX_BARY * nz, nz, p.fold_one)
    s.step[DC_TERMS](w, nz, 5 * nz, StepArgs(p.z, nz, most))
    var top = _folded[DC_SUM](s, w, p.z + RX_ONE * nz, nz, p.fold_one)
    var low = _folded[DC_SUM](s, w, p.z + RX_TWO * nz, nz, p.fold_two)
    s.step[DC_LEVEL](w, nz, 4 * nz, StepArgs(p.z, nz, top, low, RV_DEVIATION))


@always_inline
def _remez_exchange[S: DesignSteps](s: S, w: DW, p: RemezWords):
    """The blocks' lists of extremes joined in pairs, the extra ones dropped, and the next points. Fewer extremes than points:
    the points stay, and the verdict's count says so."""
    var nz = p.nz
    var found = p.found
    var spare = p.spare
    var held = p.held
    var held_spare = p.held_spare
    var parts = p.blocks
    var width = DESIGN_BLOCK
    while parts > 1:  # the joins
        s.step[DC_JOIN](w, p.room, 10 * p.room, StepArgs(found, held, spare, held_spare, width, p.error, parts))
        swap(found, spare)
        swap(held, held_spare)
        parts = (parts + 1) // 2
        width *= 2
    var count = Int(w[unsafe_offset=held])
    s.step[DC_COPY](w, 1, 1, StepArgs(held, RV_COUNT))
    if count < nz:
        return
    # too many: the smaller end goes, or the neighbours of the smallest error
    while count > nz:  # the extra extremes
        if count == nz + 1:
            s.step[DC_DROP_END](w, nz, 4 * nz, StepArgs(found, spare, p.error, nz))
            count -= 1
        else:
            s.step[DC_NEIGHBOURS](w, count - 1, 4 * count, StepArgs(found, p.pairs, p.error))
            var least = _folded[DC_WHERE_LEAST](s, w, -1, count - 1, p.fold_one, p.pairs)
            s.step[DC_DROP_PAIR](w, count - 2, 2 * count, StepArgs(found, spare, least))
            count -= 2
        swap(found, spare)
    s.step[DC_MOVED](w, nz, 4 * nz, StepArgs(found, p.error, p.z, nz))
    var moved = _folded[DC_MOST](s, w, p.z + RX_ONE * nz, nz, p.fold_one)
    var largest = _folded[DC_MOST](s, w, p.z + RX_TWO * nz, nz, p.fold_two)
    s.step[DC_TWO](w, 1, 1, StepArgs(moved, largest, RV_MOVED))


# ---------------------------------------------------------------- firls


struct LeastSquaresWords(ImplicitlyCopyable, Movable):
    """The places of the equations of `numtaps` taps over `bands` bands: a word set when they do not determine the taps, the
    bands' edges, weights, slopes and lines at 0, the taps, the integrals, the diagonal's rest, the matrix with the right side
    as its last row, then the five arrays of the least norm (the unknowns first) and its folds' scratch."""

    var numtaps: Int
    var bands: Int
    var order: Int
    var edges: Int
    var weights: Int
    var slopes: Int
    var lines: Int
    var taps: Int
    var integrals: Int
    var rest: Int
    var matrix: Int
    var side: Int
    var unknowns: Int
    var fold: Int
    var end: Int

    @always_inline
    def __init__(out self, numtaps: Int, bands: Int):
        self.numtaps = numtaps
        self.bands = bands
        self.order = (numtaps - 1) // 2 + 1
        self.edges = 1
        self.weights = self.edges + 2 * bands
        self.slopes = self.weights + bands
        self.lines = self.slopes + bands
        self.taps = self.lines + bands
        self.integrals = self.taps + numtaps
        self.rest = self.integrals + numtaps
        self.matrix = self.rest + self.order
        self.side = self.matrix + self.order * self.order
        self.unknowns = self.side + self.order
        self.fold = self.unknowns + 5 * self.order
        self.end = self.fold + design_fold_words(self.order)

    @always_inline
    def stages(self) -> Int:
        """The equations, the first pivot, a column each, an unknown each, the taps."""
        return 2 * self.order + 3


@always_inline
def _least_squares_moments[S: DesignSteps](s: S, w: DW, p: LeastSquaresWords):
    s.step[DC_MOMENTS](w, p.numtaps, 160 * p.numtaps * p.bands,
                       StepArgs(p.integrals, p.side, p.order, p.edges, p.weights, p.slopes, p.lines, p.bands))


@always_inline
def _least_squares_taps[S: DesignSteps](s: S, w: DW, p: LeastSquaresWords):
    s.step[DC_SYMMETRIC](w, p.numtaps, p.numtaps, StepArgs(p.unknowns, p.taps, p.order - 1))


@always_inline
def _least_squares_stages[S: DesignSteps](s: S, w: DW, p: LeastSquaresWords, first: Int, last: Int, share: D64):
    """Stages first .. last - 1 of `LeastSquaresWords.stages`; `share`: DC_CHOLESKY's d0."""
    var n = p.order
    for stage in range(first, last):  # driver-loop: over the factor's columns and the unknowns, each after the one before
        if stage == 0:
            _least_squares_moments(s, w, p)
            s.step[DC_EQUATIONS](w, n * n, n * n, StepArgs(p.matrix, p.integrals, n, p.rest))
        elif stage <= n + 1:
            var j = stage - 2  # -1: the first pivot alone
            s.step[DC_CHOLESKY](w, 1 if j < 0 else n - j, 2 * (j + 2) * (n - j), StepArgs(p.matrix, p.rest, n, j, 0, d0=share))
        elif stage <= 2 * n + 1:
            var k = 2 * n + 2 - stage  # n: the last unknown alone
            s.step[DC_BACK](w, 1 if k == n else k, 2 * k, StepArgs(p.matrix, p.unknowns, n, k))
        else:
            _least_squares_taps(s, w, p)


@always_inline
def _least_norm[S: DesignSteps](s: S, w: DW, p: LeastSquaresWords, share: D64):
    """The solution of least norm, which scipy.signal.firls answers where the equations do not determine the taps: the
    conjugate gradients from 0, whose unknowns never leave the matrix's own range, until the square of what is
    left of the right side is `share` of the right side's. They end after as many turns as the matrix has eigenvalues that count, few here; the
    bound on the turns is for a right side that rounding keeps above that."""
    var n = p.order
    _least_squares_moments(s, w, p)  # the right side again: the factor's last row was written over it
    s.step[DC_NORM_START](w, n, 4 * n, StepArgs(p.unknowns, n, p.side))
    var terms = p.unknowns + 4 * n
    var left = w[unsafe_offset=_folded[DC_SUM](s, w, terms, n, p.fold)]
    var enough = dmul(left, share)
    for _ in range(4 * n + 8):  # the turns, each from the one before
        if not dgt(left, enough):
            break
        s.step[DC_NORM_IMAGE](w, n, 3 * n * n, StepArgs(p.unknowns, n, p.integrals))
        var curve = w[unsafe_offset=_folded[DC_SUM](s, w, terms, n, p.fold)]
        if not dgt(curve, D64_ZERO):
            break
        s.step[DC_NORM_STEP](w, n, 6 * n, StepArgs(p.unknowns, n, d0=ddiv(left, curve)))
        var after = w[unsafe_offset=_folded[DC_SUM](s, w, terms, n, p.fold)]
        s.step[DC_NORM_TURN](w, n, 2 * n, StepArgs(p.unknowns, n, d0=ddiv(after, left)))
        left = after
    _least_squares_taps(s, w, p)


# ---------------------------------------------------------------- one sequence


@always_inline
def design_sequence[SEQUENCE: Int, S: DesignSteps](s: S, w: DW, a: StepArgs):
    """The sequence SEQUENCE (module note). DQ_POINTS, DQ_EXCHANGE: i0 the grid's length, i1 the extremes' number.
    DQ_EQUATIONS, DQ_LEAST_NORM: i0 the taps' number, i1 the bands', d0 the share; the first takes stages i2 .. i3 - 1.
    DQ_RIPPLES, DQ_LEAST: i0 the response, i1 its length, i2 the folds' scratch, i3 the answer's place."""
    comptime if SEQUENCE == DQ_POINTS:
        _remez_points(s, w, RemezWords(a.i0, a.i1))
    elif SEQUENCE == DQ_EXCHANGE:
        _remez_exchange(s, w, RemezWords(a.i0, a.i1))
    elif SEQUENCE == DQ_EQUATIONS:
        _least_squares_stages(s, w, LeastSquaresWords(a.i0, a.i1), a.i2, a.i3, a.d0)
    elif SEQUENCE == DQ_LEAST_NORM:
        _least_norm(s, w, LeastSquaresWords(a.i0, a.i1), a.d0)
    elif SEQUENCE == DQ_RIPPLES:
        var most = _folded[DC_MOST](s, w, a.i0, a.i1, a.i2)
        var least = _folded[DC_LEAST](s, w, a.i0, a.i1, a.i2 + design_fold_words(a.i1))
        s.step[DC_RIPPLES](w, 1, 1, StepArgs(most, least, a.i3))
    else:  # DQ_LEAST
        s.step[DC_COPY](w, 1, 1, StepArgs(_folded[DC_LEAST_POSITIVE](s, w, a.i0, a.i1, a.i2), a.i3))
