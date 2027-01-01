# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The words of the quadrature functions (lane w751: scipy.integrate's quad, nquad, quad_vec, cubature, tanhsinh, nsum,
fixed_quad and qmc_quad): what a column holds between two launches, and where. No state.

THE WORK WORDS of a column are one run of 64-bit words: float64 bit patterns, or plain integers where a line below says
so. A driver (optimize/quad_adaptive.mojo, optimize/quad_elementwise.mojo) lays them out and passes the places of
each part as the launch's integers (`QuadArgs`). (The one import is the compiler's word for a define: QUAD_PRODUCT_KEPT.)

A RULE of n nodes in d dimensions:
  QR_TABLE    n x d nodes (a row a node), n weights, n weights of the lower rule (0 where it has no such node)
  QR_PRODUCT  the d-fold product of a rule of n1 nodes: n1 nodes, n1 weights, n1 lower weights; node j's digits in base
              n1 are its places, the last dimension's the lowest
  QR_CELL     n nodes of one dimension; each cell brings its own 3 n words: a factor of the value, a weight, a lower one
  QR_ONES     no nodes: every value counts once

A CELL (an interval, a box) is CELL_DIM words a dimension, then `tail` words, the program's inputs after the rule's:
  0 the centre, 1 the half width, 2 the shift, 3 the change of variable (an integer, QT_*); of t = centre + half node:
  QT_NONE  x = t
  QT_UP    x = shift + (1 - t) / t, the value times 1 / t^2     an interval [shift, inf)
  QT_DOWN  x = shift - (1 - t) / t, the value times 1 / t^2     (-inf, shift]
  QT_BOTH  x = (1 - |t|) / t, the value times 1 / t^2           (-inf, inf), t from -1 to 1
  QT_FOLD  x = (1 - t) / t, (f(x) + f(-x)) / t^2                (-inf, inf), t from 0 to 1 (QUADPACK's qagi)
"""
from std.sys import is_defined

comptime CELL_DIM = 4
comptime QT_NONE = 0
comptime QT_UP = 1
comptime QT_DOWN = 2
comptime QT_BOTH = 3
comptime QT_FOLD = 4

comptime QR_TABLE = 0
comptime QR_PRODUCT = 1
comptime QR_CELL = 2
comptime QR_ONES = 3

#: The values one thread sums, and one sum's words: the weighted sum, the lower rule's, the weighted sum of |f|. A
#: longer sum is runs of this length, each ascending, met ascending: the same words however the runs are launched.
comptime QUAD_RUN = 1024
comptime RUN_WORDS = 3
#: The answer of one cell and output: those three, and the weighted sum of |f - half the first| (one run only).
comptime SUM_WORDS = 4

# ---- the launches (optimize/quad_cells.mojo `quad_cell`)
comptime QC_POINTS = 0     # one value: node j of cell c
comptime QC_AT = 1         # one value: the program at inputs given in full
comptime QC_SAMPLE = 2     # one value: the program at a point of a sample
comptime QC_RUN = 3        # one run of a cell's sum
comptime QC_SUM = 4        # one cell's answer
comptime QC_LEGENDRE = 5   # one node of the Gauss-Legendre rule
comptime QC_SPREAD = 6     # one element's own words of arrays that broadcast
comptime QC_TS_PAIR = 7    # tanhsinh: one abscissa and its weight
comptime QC_TS_BEGIN = 8   # one integral's start: tanhsinh's, or one of the two of an nsum
comptime QC_TS_POINT = 9   # tanhsinh: one value
comptime QC_TS_RUN = 10    # tanhsinh: one run of a side of a level
comptime QC_TS_STEP = 11   # tanhsinh: one element's estimate, its error and whether it goes on
comptime QC_NS_BEGIN = 12  # nsum: which of its sums an element takes
comptime QC_NS_VALUE = 13  # nsum: one term, of the sum or of the search for the last one summed
comptime QC_NS_PICK = 14   # nsum: that last term, and the limits of the integral after it
comptime QC_PPOLY = 15     # one value of a piecewise polynomial
comptime QC_NS_FOLD = 16   # nsum: one run of terms
comptime QC_NS_GATHER = 17  # nsum: an element's runs into its sum
comptime QC_NS_END = 18    # nsum: an element's answer
comptime QC_FIELD = 19     # words that stand apart, side by side
comptime QC_AXIS = 20      # an answer with the points' axes in the middle, from the one with them in front
# (21 .. 40 are solve_bvp's: optimize/bvp_cells.mojo BV_*)
comptime QC_LOG_PEAK = 41  # qmc_quad(log=True): the largest of a run of values (optimize/quad_log_cells.mojo)
comptime QC_LOG_LIFT = 42  # and one value over the largest of its estimate
comptime QC_RISING = 55    # whether a run of a polynomial's breakpoints is finite and rises
# lane w1318, the answers of a call that leaves them on the device (optimize/quad_answer_cells.mojo):
comptime QC_ANSWER_NUMBERS = 56  # an element's value and its error, float64
comptime QC_ANSWER_WHOLES = 57   # two elements' whole numbers, int32, in one word
comptime QC_ANSWER_SCALED = 58   # fixed_quad: one output's sum times half the range
comptime QC_ANSWER_QMC = 59      # qmc_quad: the mean of the estimates and its standard error
comptime QC_MEETS = 60     # whether a run of QUAD_MEETS_RUN elements holds one whose word is, or is not, a number
comptime QUAD_MEETS_RUN = 64
comptime QC_KEPT_WEIGHT = 61     # a product rule's weight, or its lower rule's, at one node: what QUAD_PRODUCT_KEPT keeps
#: OWED A/B (lane w1441; w1356 18): -D MOJOLEARN_OPTIMIZE_FAST_PRODUCT_WEIGHTS, default off. A product rule's n weights and n
#: lower weights are made once, by one launch, behind the rule's words, where the default multiplies d factors again for every
#: node, cell and output. A rule of more nodes than QUAD_KEPT_NODES keeps none. The same words; nothing was run
comptime QUAD_PRODUCT_KEPT = is_defined["MOJOLEARN_OPTIMIZE_FAST_PRODUCT_WEIGHTS"]()
comptime QUAD_KEPT_NODES = 262144
# (43 .. 54 are a density's: optimize/density_cells.mojo DN_*; from 256 on, past every sum of the two below, a program's over
# an array: optimize/program_cells.mojo PG_*)
comptime QC_LOGS = 64      # tanhsinh and nsum with log=True: a launch 7 .. 18 plus this, every value a logarithm
comptime QC_PICKS = 128    # tanhsinh with preserve_shape=True: QC_TS_BEGIN and QC_TS_POINT plus this (and QC_LOGS): the
                           # element's own value of a program that answers several, its number after the other inputs
#
# HOW MANY KERNELS. A launch is a kernel of its own where its body is: one body is launched with a word of its arguments
# for what differs (the rule's layout and the change of variable in QC_POINTS and QC_SUM, the sum or the search in
# QC_NS_VALUE, whose integral starts in QC_TS_BEGIN, rows or columns in QC_FIELD). Bodies that share no loop stay
# apart: a kernel that holds several, chosen at run time, compiles all of them and holds the largest frame.


struct QuadArgs(ImplicitlyCopyable, Movable):
    """A launch's integers; each function of optimize/quad_cells.mojo names those it reads."""

    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var i4: Int
    var i5: Int
    var i6: Int
    var i7: Int
    var i8: Int
    var i9: Int
    var i10: Int
    var i11: Int
    var i12: Int

    def __init__(out self, i0: Int = 0, i1: Int = 0, i2: Int = 0, i3: Int = 0, i4: Int = 0, i5: Int = 0, i6: Int = 0,
                 i7: Int = 0, i8: Int = 0, i9: Int = 0, i10: Int = 0, i11: Int = 0, i12: Int = 0):
        self.i0 = i0
        self.i1 = i1
        self.i2 = i2
        self.i3 = i3
        self.i4 = i4
        self.i5 = i5
        self.i6 = i6
        self.i7 = i7
        self.i8 = i8
        self.i9 = i9
        self.i10 = i10
        self.i11 = i11
        self.i12 = i12


# ---- one element of tanhsinh (float64 words but for the integers named)
comptime TS_STATUS = 0    # an integer: TSS_*
comptime TS_A = 1         # the limits after the change of variable, a <= b
comptime TS_B = 2
comptime TS_A0 = 3        # the finite limit of a half line
comptime TS_FORM = 4      # an integer: TSF_*
comptime TS_FLIP = 5      # an integer: 1 when b < a was given
comptime TS_MODE = 6      # an integer: TSM_*
comptime TS_XR = 7        # the last valid abscissa on the right, its value and weight; then the left's
comptime TS_FR = 8
comptime TS_WR = 9
comptime TS_XL = 10
comptime TS_FL = 11
comptime TS_WL = 12
comptime TS_S1 = 13       # the estimates of the last level and of the one before
comptime TS_S2 = 14
comptime TS_ERR = 15
comptime TS_NFEV = 16     # an integer
comptime TS_NIT = 17      # an integer: the estimates made
comptime TS_LEN = 18
comptime TSS_DONE = 0
comptime TSS_GOES_ON = 1
comptime TSS_LIMIT = 2    # scipy's -2
comptime TSS_VALUE = 3    # scipy's -3
comptime TSS_IDLE = 4     # not integrated in this pass (nsum)
comptime TSF_PLAIN = 0
comptime TSF_LINE = 1     # x = t / (1 - t^2)
comptime TSF_UP = 2       # x = 1 / t - 1 + a0
comptime TSF_DOWN = 3     # x = -(1 / t - 1 + a0)
comptime TSM_PLAIN = 0    # f(x)
comptime TSM_NEGATED = 1  # f(-x)
comptime TSM_EVEN = 2     # f(x) + f(-x), halved at 0
#: One run of a side: the last valid abscissa (NaN: none), its value and weight, the sum of f w, the sum of w where f is
#: not finite, the largest |f w| and the largest w where f is not finite.
comptime TS_RUN = 7
#: The base step's divisions of [0, tmax] at level 0 (scipy's _N_BASE_STEPS).
comptime TS_BASE = 8

# ---- one element of nsum, after its tanhsinh words
comptime NS_KIND = 0      # an integer: NSK_*
comptime NS_A = 1
comptime NS_B = 2
comptime NS_STEP = 3
comptime NS_COUNT = 4     # an integer: the terms summed one by one
comptime NS_TOL = 5
comptime NS_FK = 6        # the first term left out, and f(b)
comptime NS_FB = 7
comptime NS_SUM = 8
comptime NS_ERR = 9
comptime NS_STATUS = 10   # an integer: scipy's status, its sign dropped
comptime NS_NFEV = 11     # an integer
comptime NS_SHORT = 12    # an integer: 1 when no term within maxterms is small enough
comptime NS_MODE = 13     # an integer: TSM_*
comptime NS_LEN = 14
comptime NSK_INVALID = 0
comptime NSK_EMPTY = 1
comptime NSK_DIRECT = 2
comptime NSK_BOUND = 3


@always_inline
def ts_level_count(k: Int) -> Int:
    """The abscissas of a side that level k adds."""
    return TS_BASE + 1 if k == 0 else TS_BASE << (k - 1)


@always_inline
def ts_level_first(k: Int) -> Int:
    """Where level k's pairs begin among those of every level."""
    return 0 if k == 0 else (TS_BASE << (k - 1)) + 1


@always_inline
def quad_runs(count: Int) -> Int:
    return max((count + QUAD_RUN - 1) // QUAD_RUN, 1)
