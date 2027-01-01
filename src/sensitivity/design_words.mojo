# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF THE DESIGN OF EXPERIMENTS, a leaf beside sensitivity/words.mojo: the steps' numbers (sensitivity/cells.mojo `sens_cell` is
the one door, so they go on where that file's end) and the layouts that two files read.

THE STATE of a selection of k of N candidates, whole numbers but the last two: the candidate in each of the k places, how often each
candidate stands there (N words), then `ds_counts(k, N)` on: the places filled, the exchanges made, 1 where the last round found none, the
same as a float64 word that is above 0 while rounds go on, and the criterion of the set that stands.

A BASE, `ds_base(d)` words: the matrix, its lower triangle; its factor; its criterion, in the first of d words that the factor is worked with.

THE SCORES of a launch set: one a unit, then the best of each block of them.

THE PACK of a gain: the samples' log weights and weights, S each, both normalized, then the gradient given, D numbers."""

# ---- the criteria
comptime DC_D = 0  # the logarithm of the determinant
comptime DC_A = 1  # the trace of the inverse
comptime DC_E = 2  # the smallest eigenvalue

# ---- the steps of optimality and select (sensitivity/cells_design.mojo), and the numbers `p` of each
comptime SC_DS_FIRST = 160
comptime SC_DS_TURN = 160  # the places before the candidates' axis, the candidates, the places after it, the parameters
comptime SC_DS_START = 161  # KIND 1 with a prior; the candidates, the parameters, the ridge
comptime SC_DS_BASES = 162  # the places, the parameters, a candidate's rows
comptime SC_DS_SCORE = 163  # KIND DC_*; DP_*'s words
comptime SC_DS_CLEAR = 164  # none
comptime SC_DS_BEST = 165  # the scores
comptime SC_DS_TAKE = 166  # KIND DC_*; DT_*'s words
comptime SC_DS_SWAP = 167  # the same
comptime SC_DS_TOTAL = 168  # KIND 1 with a prior; the places, the parameters, a candidate's rows
comptime SC_DS_OPTIMAL = 169  # KIND DC_*; the parameters
comptime SC_DS_FACTOR = 170  # KIND DC_*; the parameters
comptime SC_DS_STAND = 171  # KIND DC_*; DT_*'s words
comptime SC_DS_DIAGONAL = 172  # the candidates, the parameters, a candidate's rows, the blocks

#: a scoring's words: the first unit of the range, the candidates, the parameters, 1 where a candidate may be taken again, 1 where each
#: base is a place whose own candidate is left out of it, the places, and a candidate's rows (0: it is held as its matrix)
comptime DP_FIRST = 0
comptime DP_N = 1
comptime DP_D = 2
comptime DP_AGAIN = 3
comptime DP_PLACES_APART = 4
comptime DP_K = 5
comptime DP_R = 6

#: the words of what follows a scoring: the scores, their blocks, the places, the candidates, the parameters, a candidate's rows, and tol, a
#: float64 word
comptime DT_UNITS = 0
comptime DT_BLOCKS = 1
comptime DT_K = 2
comptime DT_N = 3
comptime DT_D = 4
comptime DT_R = 5
comptime DT_TOL = 6

# ---- the steps of expected_information_gain and its gradient (sensitivity/cells_gain.mojo). GP_*'s words, each of them
comptime SC_EG_FIRST = 180
comptime SC_EG_WEIGHTS = 180  # KIND 1 with log weights
comptime SC_EG_SCALED = 181
comptime SC_EG_NOISE = 182
comptime SC_EG_GAIN = 183
comptime SC_EG_OWN = 184  # KIND 0 of the lower bound, 1 of the upper one; so SC_EG_BACK and SC_EG_TO_WEIGHTS
comptime SC_EG_BACK = 185
comptime SC_EG_TO_Y = 186
comptime SC_EG_TO_SIGMA = 187
comptime SC_EG_TO_WEIGHTS = 188
comptime SC_EG_CENTRE = 189

#: a gain's words: the designs, the samples, the observations, the draws a sample, the numbers of sigma, the stream's key
comptime GP_D = 0
comptime GP_S = 1
comptime GP_M = 2
comptime GP_K = 3
comptime GP_SIGMA = 4
comptime GP_KEY = 5


@always_inline
def ds_counts(k: Int, n: Int) -> Int:
    """Where the counts of a selection's state begin."""
    return k + n


@always_inline
def ds_state(k: Int, n: Int) -> Int:
    """A selection's words."""
    return k + n + 5


@always_inline
def ds_base(d: Int) -> Int:
    """A base's words (module note)."""
    return 2 * d * d + d


@always_inline
def ds_scratch(d: Int) -> Int:
    """A criterion's own words: the matrix, and as many for what is made of it."""
    return 2 * d * d


@always_inline
def ds_score_scratch(kind: Int, r: Int, d: Int) -> Int:
    """A scoring's own words: log det of a candidate of r rows takes those rows and an r x r matrix, any other the whole matrix."""
    return r * (d + r) if kind == DC_D and r > 0 else ds_scratch(d)
