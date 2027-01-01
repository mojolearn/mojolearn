# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF mojolearn.streaming: the two records a stream is kept in, the frame of a column's words, the launches. Places only; no state.

A RECORD is one float64 array, whole numbers included (each below 2^53), so it is saved, copied and lent like any other array and a NaN rule over
it changes nothing. In a column it is the same words (optimize/word_column.mojo). A word that stands outside a record (the frame, the scratch) is a
plain integer where a line says so. A SESSION'S TENSOR HOLDS A RECORD IN FLOAT32, exact to 2^24: so what a draw is found by is kept in parts that
float32 holds, a seed in two of 16 bits (`seed_of`), the rows behind a record in one of 24 bits and the rest (`rows_behind`).

A DETECTOR'S RECORD (streaming/drift_cells.mojo) is a row a stream: DT_HEAD words, then its own.

A MODEL'S RECORD (streaming/tree_cells.mojo) is TH_HEAD + d words, then a part a member:
  the member's head, its routes, its two detectors (a forest), its nodes, its nodes' detectors (the adaptive tree), its leaves
A ROUTE is a tree a row goes down: route 0 the member's own, another one an alternate that stands beside node `hang`. A LEAF is its head, the
statistics of the labels, the line a regressor fits, a word a feature (whether it is looked at), then `obs` words a feature."""
from core.d64_words import D64, dfrom_int, dto_int
from optimize.word_column import WordP

# ---------------------------------------------------------------- a detector

comptime DT_KIND = 0
comptime DT_DRIFT = 1      # 1: the last value was a change, and the next one begins again
comptime DT_WARN = 2
comptime DT_FOUND = 3      # the changes so far
comptime DT_HEAD = 4

comptime DK_ADWIN = 1
comptime DK_DDM = 2
comptime DK_EDDM = 3
comptime DK_PAGE_HINKLEY = 4
comptime DK_KSWIN = 5
comptime DK_QUANTILE = 6

# ---- ADWIN
comptime AD_DELTA = 4
comptime AD_CLOCK = 5
comptime AD_MOST = 6       # the buckets a level keeps
comptime AD_LEAST = 7      # the fewest values of a side
comptime AD_GRACE = 8
comptime AD_TICK = 9
comptime AD_WIDTH = 10
comptime AD_TOTAL = 11
comptime AD_VARIANCE = 12  # the sum of squares about the mean
comptime AD_USED = 13      # the levels in use, at least 1
comptime AD_COUNTS = 16    # the buckets of each level
comptime AD_LEVELS = 24
comptime AD_BUCKETS = AD_COUNTS + AD_LEVELS  # a level's buckets, the oldest first: total, sum of squares
#: the detector inside a tree: River's max_buckets
comptime AD_INNER = 5

# ---- DDM
comptime DD_WARM = 4
comptime DD_WARN_AT = 5
comptime DD_DRIFT_AT = 6
comptime DD_N = 7
comptime DD_P = 8
comptime DD_P_LEAST = 9
comptime DD_S_LEAST = 10
comptime DD_SUM_LEAST = 11
comptime DD_LEN = 12

# ---- EDDM
comptime ED_WARM = 4
comptime ED_ALPHA = 5
comptime ED_BETA = 6
comptime ED_N = 7
comptime ED_LAST = 8       # the place of the last error
comptime ED_ERRORS = 9
comptime ED_MEAN = 10
comptime ED_SQUARES = 11
comptime ED_LARGEST = 12
comptime ED_LEN = 13

# ---- Page-Hinkley
comptime PH_LEAST = 4
comptime PH_DELTA = 5
comptime PH_THRESHOLD = 6
comptime PH_ALPHA = 7
comptime PH_MODE = 8       # 0 both, 1 up, 2 down
comptime PH_N = 9
comptime PH_MEAN = 10
comptime PH_UP = 11
comptime PH_DOWN = 12
comptime PH_UP_LEAST = 13
comptime PH_DOWN_MOST = 14
comptime PH_LEN = 15

# ---- KSWIN
comptime KW_ALPHA = 4
comptime KW_WINDOW = 5
comptime KW_STAT = 6
comptime KW_SEED_LOW = 7   # `seed_of`
comptime KW_SEED_HIGH = 8
comptime KW_ROWS = 9       # the values ever seen, the place of a draw: `rows_behind`, with KW_ROWS_HIGH
comptime KW_FILL = 10
comptime KW_FIRST = 11     # the place of the oldest value in the ring
comptime KW_CRITICAL = 12  # the least distance, in steps of 1 / stat_size, that is a change
comptime KW_DISTANCE = 13  # the last distance, in those steps
comptime KW_ROWS_HIGH = 14
comptime KW_RING = 16

# ---- the P-square quantile
comptime QT_Q = 4
comptime QT_N = 5
comptime QT_HEIGHT = 6     # five of each
comptime QT_PLACE = 11
comptime QT_WANTED = 16
comptime QT_LEN = 21


@always_inline
def adwin_words(most: Int) -> Int:
    """The words of an ADWIN whose levels keep `most` buckets (and one more while two are joined)."""
    return AD_BUCKETS + 2 * AD_LEVELS * (most + 1)


# ---------------------------------------------------------------- a model

#: the record's mark and version: 23281 was one whose leaves did not say which they are (LF_USED), and is refused
comptime TREE_MAGIC = 23291

comptime TH_MAGIC = 0
comptime TH_KIND = 1
comptime TH_D = 2
comptime TH_C = 3          # the classes; 0 of a regressor
comptime TH_T = 4          # the members
comptime TH_NODES = 5
comptime TH_LEAVES = 6
comptime TH_OBS = 7        # words a feature of a leaf
comptime TH_ROUTES = 8
comptime TH_GRACE = 9
comptime TH_DEPTH = 10     # the deepest a leaf may stand
comptime TH_CRITERION = 11
comptime TH_DELTA = 12
comptime TH_TAU = 13
comptime TH_PREDICTION = 14
comptime TH_NB_LEAST = 15
comptime TH_SPLITS = 16
comptime TH_SHARE = 17
comptime TH_BRANCH = 18
comptime TH_BINARY = 19
comptime TH_SEED_LOW = 20  # `seed_of`
comptime TH_SEED_HIGH = 21
comptime TH_LAMBDA = 22    # 0: a row counts as often as it was given
comptime TH_SUBSET = 23    # the features a leaf looks at; 0: every one
comptime TH_ROWS = 24      # the rows ever learned, the place of a draw: `rows_behind`, with TH_ROWS_HIGH
comptime TH_WARN_DELTA = 25
comptime TH_DRIFT_DELTA = 26
comptime TH_SWITCH = 27
comptime TH_WINDOW = 28
comptime TH_WEIGHTED = 29
comptime TH_DECAY = 30
comptime TH_RADIUS = 31
comptime TH_LEAST_SPLIT = 32
comptime TH_PREPRUNE = 33
comptime TH_POOR = 34
comptime TH_RATE = 35
comptime TH_CATEGORIES = 36  # the most categories of a feature; 0: every one is a number
comptime TH_MEDIAN = 37    # a forest's numbers: 1 their median, 0 their mean
comptime TH_ROWS_HIGH = 38
comptime TH_HEAD = 40     # then a word a feature: 0 a number, else the count of its categories

comptime TK_TREE = 1
comptime TK_REGRESSOR = 2
comptime TK_ADAPTIVE = 3
comptime TK_FOREST = 4
comptime TK_BAGGING = 5
comptime TK_BOOSTING = 6
comptime TK_ADAPTIVE_REGRESSOR = 7
comptime TK_FOREST_REGRESSOR = 8


@always_inline
def is_adaptive(kind: Int) -> Bool:
    """A tree whose every node has a detector."""
    return kind == TK_ADAPTIVE or kind == TK_ADAPTIVE_REGRESSOR


@always_inline
def is_forest(kind: Int) -> Bool:
    """Trees with two detectors each."""
    return kind == TK_FOREST or kind == TK_FOREST_REGRESSOR


@always_inline
def is_regressor(kind: Int) -> Bool:
    return kind == TK_REGRESSOR or kind == TK_ADAPTIVE_REGRESSOR or kind == TK_FOREST_REGRESSOR

comptime TC_INFO_GAIN = 0
comptime TC_GINI = 1
comptime TC_HELLINGER = 2

comptime TP_MAJORITY = 0   # 'mc', or 'mean'
comptime TP_BAYES = 1      # 'nb', or 'model'
comptime TP_ADAPTIVE = 2   # 'nba', or 'adaptive'

#: the slots of a numeric feature's observer in a regressor (quantization), and the words of one
comptime QO_SLOTS = 64
comptime QO_WORDS = 5      # key, count, mean of x, mean of y, sum of squares of y

# ---- ALMA's record (streaming/alma_cells.mojo): a head as long as a tree's, so one read tells which of the two a record is, then the weights
comptime ALMA_MAGIC = 23282
comptime AL_D = 2          # (TH_D's place)
comptime AL_SLACK = 3      # 1 - alpha
comptime AL_B = 4
comptime AL_STEP = 5       # C
comptime AL_TURN = 6       # 1 + the rows that moved the weights
comptime AL_HEAD = TH_HEAD

# ---- a member's head
comptime MB_MADE = 0       # the leaves ever made: the place of a leaf's draw of features
comptime MB_RIGHT = 1      # a forest's: the rows it answered right, of MB_SEEN; boosting's: the weight of them
comptime MB_SEEN = 2       # boosting's: the weight of the rows answered wrong
comptime MB_WARNINGS = 3
comptime MB_DRIFTS = 4
comptime MB_SQUARES = 5    # a regressor's whose error is watched: the sum of the squares of it, over MB_SEEN rows
comptime MB_ROUTES = 8     # two a route: the node it hangs beside, its root (-1: none)

# ---- a node
comptime ND_STATUS = 0
comptime ND_PARENT = 1     # -1: a root
comptime ND_FEATURE = 2
comptime ND_VALUE = 3
comptime ND_FORM = 4
comptime ND_FIRST = 5
comptime ND_COUNT = 6
comptime ND_DEPTH = 7
comptime ND_LEAF = 8       # the leaf's place among the leaves
comptime ND_ROUTE = 9      # of a root: its route
comptime ND_ALTERNATE = 10 # the route that hangs beside it, 0 for none
comptime ND_WORDS = 11

comptime NS_FREE = 0
comptime NS_LEAF = 1
comptime NS_BRANCH = 2

comptime NF_AT_MOST = 0    # x <= value goes first
comptime NF_IS = 1         # x == value goes first
comptime NF_EACH = 2       # a child a category

# ---- a leaf's head
comptime LF_WEIGHT = 0
comptime LF_TRIED = 1      # its weight when a split was last sought, or when it was made
comptime LF_FIRST = 2      # the weight the majority answered right; a regressor's: the faded error of the mean
comptime LF_SECOND = 3     # the naive Bayes' weight; the faded error of the line
comptime LF_USED = 4       # which of the member's leaves it is, counted from 1 as they were made; 0: a free place
comptime LF_HEAD = 5

# ---------------------------------------------------------------- the frame of a column: plain integers

comptime FR_STATE = 0
comptime FR_X = 1
comptime FR_Y = 2
comptime FR_GIVEN = 3      # the rows' weights, 0 for none
comptime FR_N = 4
comptime FR_W = 5          # the rows of a round
comptime FR_T = 6          # the members of a run, from member FR_BASE on
comptime FR_BASE = 7
comptime FR_D = 8
comptime FR_C = 9
comptime FR_P = 10
comptime FR_MEMBER = 11    # a member's words, then the places of its parts
comptime FR_DETECTORS = 12
comptime FR_NODES_AT = 13
comptime FR_WATCH = 14     # the nodes' detectors, 0 for none
comptime FR_LEAVES_AT = 15
comptime FR_NODES = 16
comptime FR_LEAVES = 17
comptime FR_LEAF = 18      # a leaf's words, then the places of its parts
comptime FR_STATS = 19
comptime FR_LINE = 20
comptime FR_LOOKED = 21
comptime FR_SEEN = 22
comptime FR_OBS = 23
comptime FR_KIND = 24
comptime FR_HEAD = 25      # the words before the first member
# ---- the scratch of a round
comptime FR_AT = 26        # a member's round: RD_*
comptime FR_ROUTED = 27    # a row, member and route: 1 + the leaf's node, 0 for none
comptime FR_WEIGHT = 28    # a row and member: its weight, a float64
comptime FR_LABELS = 29    # the statistics of the labels as they stood at a row
comptime FR_LIKELY = 30    # the logarithms of the likelihoods at a row
comptime FR_SAYS = 31      # a row, member and route: what its leaf answers
comptime FR_MERIT = 32
comptime FR_ACTS = 33
comptime FR_KEPT = 34      # the members as they stood before a round
comptime FR_TOLD = 35      # a member's answer of each row, 0 when none is asked
comptime FR_AFTER = 36     # 1: what it answers once it has learned the row, too
comptime FR_LATE = 37      # that answer, a row
comptime FR_TIMES = 38     # boosting: how often a row is learned, 0 for none
comptime FR_BAYES = 39     # 1: the leaves' naive Bayes is asked
comptime FR_LANES = 40
comptime FR_POISSON = 41   # the eight words of a draw's mean
comptime FR_LINES = 42     # a regressor's: the line's answer at a row, member and route
comptime FR_TAPE = 43      # what the gradient of a regressor's answers reads (streaming/back_cells.mojo), 0 for none
comptime FR_BIRTHS = 44    # with it: the most children of a split
comptime FR_PARTED = 45    # and a member and route: what the round's split down it read (streaming/tree_cells.mojo PD_*)
comptime FR_LEN = 46

# ---- a member's round: plain integers, then a route's event
comptime RD_CURSOR = 0     # the next row
comptime RD_CUT = 1        # the rows of this round that count
comptime RD_LIMIT = 2      # a round that is done again ends here, 0 for none
comptime RD_AGAIN = 3
comptime RD_ACTS = 4       # the changes of structure found at the last row
comptime RD_EVENT = 5      # a route: 1 + the node whose leaf seeks a split, 0 for none

# ---- what a feature offers a leaf: float64, FORM and FEATURE included
comptime MT_MERIT = 0
comptime MT_FORM = 1
comptime MT_VALUE = 2
comptime MT_WORDS = 3

# ---- a change of structure: the node, what is done
comptime AC_START = 1
comptime AC_SWITCH = 2
comptime AC_PRUNE = 3
comptime AC_WARN = 4
comptime AC_DRIFT = 5

# ---------------------------------------------------------------- the launches

comptime SC_DETECT = 0
comptime SC_ROUTE = 1
comptime SC_LABELS = 2
comptime SC_OBSERVE = 3
comptime SC_SAY = 4
comptime SC_JUDGE = 5
comptime SC_MERIT = 6
comptime SC_DECIDE = 7
comptime SC_KEEP = 8
comptime SC_RESTORE = 9
comptime SC_LEFT = 10
comptime SC_LINE = 11
comptime SC_LATE = 12
comptime SC_TIMES = 13
comptime SC_REWEIGH = 14
comptime SC_ANSWER = 15
comptime SC_CHECK = 16
comptime SC_ADD = 17
comptime SC_NODE = 18
comptime SC_BOUND = 19
comptime SC_TALLY = 20
comptime SC_VOTE = 21
comptime SC_TELL = 22
comptime SC_CLEAR = 23
comptime SC_PULL = 24
comptime SC_WINDOW_PULL = 25
comptime SC_ALMA_MARGIN = 26
comptime SC_ALMA_FOLD = 27
comptime SC_ALMA_ANSWER = 28
comptime SC_ALMA_PULL = 29
comptime SC_HEIR = 31
comptime SC_LEARN_BACK = 32
comptime SC_QUANTILE_BACK = 33
comptime SC_MICRO_LEARN = 34
comptime SC_MICRO_NEAREST = 35
comptime SC_MICRO_TELL = 36
comptime SC_MICRO_REPLAY = 37
comptime SC_MICRO_BACK = 38
comptime SC_MACRO_PICTURE = 39
comptime SC_MACRO_PACK = 40
comptime SC_MACRO_COUNT = 41
comptime SC_MACRO_LABEL = 42
comptime SC_MACRO_TELL = 43
comptime SC_MACRO_NEAREST = 44
comptime SC_MICRO_NEAR = 45
comptime SC_MICRO_FIRST = 46
comptime SC_MICRO_FIRST_BACK = 47
comptime SC_MICRO_TELL_BACK = 48


# ---------------------------------------------------------------- whole numbers of a record

@always_inline
def whole(w: WordP, at: Int) -> Int:
    """The whole number a float64 word of a record holds."""
    return dto_int(w[unsafe_offset=at])


@always_inline
def put_whole(w: WordP, at: Int, value: Int):
    w[unsafe_offset=at] = dfrom_int(value)


@always_inline
def seed_of(w: WordP, low: Int, high: Int) -> UInt64:
    """The seed of 32 bits whose halves stand at `low` and `high`."""
    return UInt64(whole(w, low)) | (UInt64(whole(w, high)) << 16)


comptime ROWS_PART = 16777216  # 2^24


@always_inline
def rows_behind(w: WordP, low: Int, high: Int) -> Int:
    """The rows a record has seen, in two parts of which float32 holds each."""
    return whole(w, low) + ROWS_PART * whole(w, high)


@always_inline
def put_rows_behind(w: WordP, low: Int, high: Int, rows: Int):
    put_whole(w, high, rows // ROWS_PART)
    put_whole(w, low, rows % ROWS_PART)


@always_inline
def place(w: WordP, at: Int) -> Int:
    """A plain integer: a word of the frame or of the scratch."""
    return Int(w[unsafe_offset=at])


@always_inline
def put_place(w: WordP, at: Int, value: Int):
    w[unsafe_offset=at] = UInt64(value)
