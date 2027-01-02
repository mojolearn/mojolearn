# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The words of the ensemble Kalman methods: the launches, and the layout of a described sum. No import, no state.

A DESCRIBED SUM (EC_SUM) is one matrix product or mean of the method, written as a row of ED_LEN words that the launch's units read:

  dst[o0, o1, o2, o3] = scale * sum over f0, f1 of a[...] b[...] w[...]      (w: of the weighted kind alone)

Each array is a place and a step for each of the axes o0 .. o3, f0, f1 (a step of 0: the array has no such axis). An extent of 0 is the launch's
own count: how many local analyses it holds. Beside that an array has a step for the FIRST local analysis of the launch, and the launch adds a
shift to each place (the step of time). The sum runs over f0, then f1, ascending, on every column.
A DESCRIBED MIX (EC_MIX) is dst = ca a + cb b + cw w over the axes o0 .. o3 alone; an array whose place is ED_NONE is left out.
Every driver lays its rows once, before its first launch: one upload a call."""

# ---- the launches (assimilation/cells.mojo)
comptime EC_SUM = 0          # KIND 1: weighted
comptime EC_MIX = 1
comptime EC_PRODUCT = 2      # products of square matrices, a unit an element: KIND EP_*
comptime EC_TRACE = 3
comptime EC_ROOT_BEGIN = 4   # KIND 1: a direction too
comptime EC_ROOT_END = 5     # KIND 1: the root, 0: the inverse root
comptime EC_PEAK = 6
comptime EC_SWEEP = 7
comptime EC_RIDGE = 8
comptime EC_DRAW = 9
comptime EC_SEEN = 10
comptime EC_CLEAN = 11
# (12: a program's values at the members, composed/points.mojo's launch since lane w1474)
comptime EC_PULL = 13
comptime EC_LAY = 14
comptime EC_TAKEN = 15
comptime EC_TAPER = 16
comptime EC_MISFIT = 17
comptime EC_JUDGE = 18
comptime EC_TIMES = 19
comptime EC_SPREAD = 20      # the root of each number (KIND 0), or one over it (KIND 1)
comptime EC_SPREAD_PULL = 21 # and their pulls
comptime EC_GASPARI_COHN = 22
comptime EC_RESIDUE = 23
comptime EC_LENGTH_PULL = 24 # the gradient in a step's length, and what it is in the misfits the length was chosen by
comptime EC_MISFIT_PULL = 25

# ---- the products
comptime EP_ONE = 0          # a b
comptime EP_STEP = 1         # (3 I - a b) / 2
comptime EP_TWO = 2          # a b + c d
comptime EP_STEP_TWO = 3     # -(a b + c d) / 2

# ---- a described sum or mix
comptime ED_EXTENTS = 0      # o0 .. o3, f0, f1
comptime ED_DST = 6          # place, six steps, the step of the first analysis
comptime ED_A = 14
comptime ED_B = 22
comptime ED_W = 30
comptime ED_SCALE = 38       # the sum's factor, or the mix's three
comptime ED_KEEP = 41        # 1: added to what is there
comptime ED_LEN = 42
comptime ED_FIRST = 7        # in an array's eight words
comptime ED_NONE = UInt64(0xFFFFFFFFFFFFFFFF)

# ---- the methods
comptime EM_ENKF = 0         # perturbed observations
comptime EM_ETKF = 1         # the symmetric transform

# ---- the draws' streams: the high bits of a stream's upper word, the step of time below them
comptime ET_MOVE = UInt32(0x40000000)
comptime ET_SIGHT = UInt32(0x80000000)
comptime ENSEMBLE_MOST_STEPS = 16777216

# ---- what EC_JUDGE answers
comptime EJ_MEAN = 0         # the mean member's whitened misfit, squared, over the count of observations
comptime EJ_AVERAGE = 1      # the members' data misfits: their mean
comptime EJ_SPREAD = 2       # and their variance
comptime EJ_LEN = 3

# ---- what chose a length of the data misfit controller (assimilation/run.mojo `ensemble_chosen`)
comptime EL_REST = 0         # what was left to the time 1
comptime EL_AVERAGE = 1      # m / (2 average)
comptime EL_SPREAD = 2       # sqrt(m / (2 variance))
# ---- what a length's pull leaves (EC_LENGTH_PULL)
comptime EB_REST = 0         # what each length before it gets more: the gradient in "what was left", less
comptime EB_AVERAGE = 1      # the gradient in the misfits' mean, over sqrt(h)
comptime EB_SPREAD = 2       # and in their variance
comptime EB_LEN = 3

#: the turns of a root whose condition is not known beforehand: an eigenvalue above 1e-12 of the trace has settled by then, and what rounding makes of
#: a 0 (1e-17 of it, 2.25 times as much a turn) has not grown to 1e-2
comptime ENSEMBLE_BLIND_TURNS = 40
