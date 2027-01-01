# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF THE TIME SERIES STEPS (tsml/body.mojo runs them, tsml/run.mojo launches them). A step's number is OT_FIRST + its kind
times OT_BITS + its bits (formats/list_words.mojo); the kinds below TK_FIRST are the steps over lists and matrices of the arena itself
(formats/list_cells.mojo), the others are this family's. A leaf: words alone, no state."""

comptime TK_FIRST = 32

# ---------------------------------------------------------------- alignments of pairs of series (tsml/dp_cells.mojo)
comptime TK_LENGTH = 32     # the length of series t of a set (its trailing rows of NaN are padding); a NaN or an infinity before them
# raises the call's flag
comptime TK_BLOCK = 33      # a tile of the recurrence of a pair, along the tiles' anti-diagonals: bits TB_*
comptime TK_BACK = 34       # a tile of the expected alignment, backward: bits TB_*
comptime TK_WALK = 35       # the best alignment of a pair, walked back; bit 1: its steps listed too; bit 2: a second one raises a flag
comptime TK_ENDS = 36       # a pair's distance from the last cell: bits TB_SOFT, TB_GAK
comptime TK_CHAIN = 37      # what the last cell of a pair gets of the answer's gradient
comptime TK_PULL = 38       # a time of one side of a pair: its coordinates' gradient; bit TB_SIDE the second side
comptime TK_GATHER = 39     # a number of a set's gradient: the sum over the pairs its series is in; bit TB_SIDE the second set
comptime TK_ALIGNED = 40    # a time of a pair's first series: the second's numbers aligned with it, and their mass
comptime TK_CLUSTER = 41    # a run of the pairs of one center: their aligned numbers and masses
comptime TK_CENTER = 42     # a number of a center: aligned numbers over mass, or what it was where no mass is
comptime TK_ALIGNED_BACK = 43  # a time of a pair's second series: what it gets of the centers' gradient
comptime TK_ENVELOPE = 44   # the least and the greatest of a series within a radius of a time
comptime TK_KEOGH = 45      # how far a time of a query is outside the envelope, squared
comptime TK_KEOGH_BACK = 46  # the gradient of that in the query, and the times its envelope's numbers stand at
comptime TK_KEOGH_SEND = 47  # a number of the candidate's gradient: the sum over the times whose envelope stands on it
# ---- what an alignment does when its first series moves along a direction (tsml/bend_cells.mojo)
comptime TK_BD_ALONG = 48   # a tile, forward: how every cell of the recurrence moves
comptime TK_BD_BACK = 49    # a tile, backward: how every cell's share moves
comptime TK_BD_TURN = 50    # a time of the first series: half the second derivative of the distance times the direction
comptime TK_BD_SEND = 51    # a number of the second set's gradient through that
comptime TK_BD_WEIGHT = 52  # a time of the first series: the aligned numbers less its own, times the direction

#: the cells a tile has on a side. A pair of m by n times is (m + n) / TILE launches of at most min(m, n) / TILE threads, TILE^2 cells
#: each. A launch costs the queue some microseconds and a cell tens of operations on 64-bit words made of 32-bit ones, about a hundredth of
#: that a cell: with 256 cells a thread's work is as long as what its launch costs, and a front of short series still has several threads a
#: pair, the pairs in flight filling the device. A side half or twice as long moves launches against threads by 2 and changes no answer.
#: The side comes from the cost of a launch against a cell's, which no length enters: series of up to 16 times are one launch, of 17 to 32
#: three, and the pairs in flight give the threads that short series lack. Not timed: sides of 8 and 32 are owed on a box, on lengths 24,
#: 100 and 700 (docs/plans/OPEN_WORK_0.9.2.md).
comptime TILE = 16
#: bits of a step
comptime TB_SOFT = 1        # the soft minimum, else the least
comptime TB_GAK = 2         # the local cost of the global alignment kernel, else the squared distance
comptime TB_KEEP = 4        # every cell is kept
comptime TB_SIDE = 8

#: the description of a run of pairs: int32 words from its place in the arena on
comptime TQ_A = 0           # the first set's words at; a series' rows, and where the series' lengths stand
comptime TQ_SA = 1
comptime TQ_LA = 2
comptime TQ_B = 3
comptime TQ_SB = 4
comptime TQ_LB = 5
comptime TQ_D = 6           # the coordinates
comptime TQ_NB = 7          # the second set's series: pair p is series p / NB of the first and p % NB of the second,
comptime TQ_IA = 8          # or, where this is not -1, the series int IA + p of the first and p of the second
comptime TQ_H = 9           # a pair's last row so far, its last column so far, its tiles' corners
comptime TQ_V = 10
comptime TQ_K = 11
comptime TQ_TILES = 12      # the tiles of a column, and the corners a pair has
comptime TQ_CORNERS = 13
comptime TQ_M = 14          # every cell, where they are kept
comptime TQ_E = 15          # the alignment
comptime TQ_GAMMA = 16      # words: gamma, 1 / gamma, the scale of the kernel's cost
comptime TQ_BAND = 17       # 0 none, 1 Sakoe-Chiba, 2 Itakura
comptime TQ_RADIUS = 18
comptime TQ_SLOPE = 19      # words: the greatest slope, the least
comptime TQ_LAST = 20       # a pair's last cell
comptime TQ_WP = 21         # its gradient
comptime TQ_PULLED = 22     # a pair's numbers a time: PULLED_EACH words a time
comptime TQ_WAY = 23        # a direction of the first set, of its shape (-1: none)
comptime TQ_ALONG = 24      # how every cell, and every share, moves along it
comptime TQ_BENT = 25
comptime TQ_WORDS = 26

# ---------------------------------------------------------------- convolution kernels (tsml/rocket_cells.mojo)
comptime TK_RK_KERNEL = 64  # kernel t of ROCKET drawn
comptime TK_RK_SCALE = 65   # a channel of a series by its mean and its deviation (float32 bits)
comptime TK_RK_APPLY = 66   # kernel k over series n: the share of positive sums, and the greatest
comptime TK_RK_BACK = 67    # where the greatest sum of kernel k over series n begins
comptime TK_RK_SEND = 68    # a number of the series' gradient from those
comptime TK_MR_CONV = 69    # a sum of one of the 84 kernels at a dilation over the series drawn for it, as a 64-bit word
comptime TK_MR_KEY = 70     # the list a sorted sum belongs to
comptime TK_MR_BIAS = 71    # a feature's bias: a quantile of its list
comptime TK_MR_APPLY = 72   # a feature of a series; bit 1: all four of MultiRocket's
comptime TK_MR_DIFF = 73    # the series' first differences
comptime TK_RK_SCALE_BACK = 74  # the gradient of a series through its own scaling
comptime TK_MR_TALLY = 75   # a feature of a series: its mean's gradient over the places above the bias, and what the bias gets
comptime TK_MR_SEND = 76    # a number of the series' gradient from those
comptime TK_MR_FIT_SEND = 77  # a number of the fitted series' gradient from the biases'
comptime TK_MR_DIFF_BACK = 78  # the gradient of a series through its first differences

comptime RK_LONGEST = 11    # the longest kernel; the channels one may read
comptime MR_KERNELS = 84
comptime MR_LENGTH = 9
#: the description of a ROCKET run
comptime RQ_X = 0           # ints: the series, float32 bits, (n, channels, times)
comptime RQ_C = 1
comptime RQ_T = 2
comptime RQ_K = 3
comptime RQ_LENGTH = 4      # ints, one a kernel
comptime RQ_DILATION = 5
comptime RQ_PADDING = 6
comptime RQ_COUNT = 7       # the channels it reads
comptime RQ_CHANNEL = 8     # ints (K, RQ_WIDE)
comptime RQ_BIAS = 9        # float32 bits
comptime RQ_WEIGHT = 10     # float32 bits (K, RQ_WIDE, RK_LONGEST)
comptime RQ_WIDE = 11
comptime RQ_OUT = 12        # float32 bits (n, 2 K)
comptime RQ_WORDS = 13
#: of a MiniROCKET run
comptime MQ_X = 0           # float32 bits (n, times)
comptime MQ_T = 1
comptime MQ_DIL = 2         # ints: a feature's dilation, its padding form and its kernel
comptime MQ_FORM = 3
comptime MQ_KERNEL = 4
comptime MQ_BIAS = 5        # float32 bits, one a feature
comptime MQ_OUT = 6
comptime MQ_F = 7           # the features of this representation, those of an answer's row, and where these begin
comptime MQ_ROW = 8
comptime MQ_AT = 9
comptime MQ_WORDS = 10
#: of a MiniROCKET fit's gradient
comptime FQ_T = 0
comptime FQ_LIST = 1        # ints: a feature's list
comptime FQ_LISTS = 2       # ints, three a list: its series, its kernel's 2s, its dilation
comptime FQ_BY_LIST = 3     # ints: the order of the sums within their lists (kernel_calls.mojo `_Sorted`)
comptime FQ_BY_VALUE = 4
comptime FQ_GRAD = 5        # words: the biases' gradient
comptime FQ_WORDS = 6

# ---------------------------------------------------------------- shapelets (tsml/shapelet_cells.mojo)
comptime TK_SH_NEAR = 96    # shapelet k and series n: the least mean squared distance to a window, and where
comptime TK_SH_BACK_S = 97  # a number of a shapelet's gradient, over a run of the series
comptime TK_SH_BACK_X = 98  # a number of a series' gradient
comptime TK_SH_LOGIT = 99   # a class' score of a series
comptime TK_SH_ERROR = 100  # the softmax less the label
comptime TK_SH_SLOPE = 101  # a weight's gradient, over a run of the series; column K the bias
comptime TK_SH_DRAW = 102   # a shapelet's start: a window drawn
#: the terms one thread adds of a sum over series or pairs; the runs' sums are added in their order
comptime SH_RUN = 128
#: the description of a run of shapelets
comptime HQ_X = 0           # words: the series, (n, T, d); ints: their lengths
comptime HQ_T = 1
comptime HQ_D = 2
comptime HQ_LX = 3
comptime HQ_S = 4           # words: the shapelets, (K, L, d); ints: their lengths
comptime HQ_K = 5
comptime HQ_L = 6
comptime HQ_LS = 7
comptime HQ_WHERE = 8       # ints: where each distance's window begins
comptime HQ_WORDS = 9
#: a flag of a call (beside formats/list_words.mojo OF_NUMBER and OF_NEGATIVE): a series shorter than a shapelet
comptime TF_SHORT = 2
#: and two best alignments of one pair
comptime TF_TIED = 3

# ---------------------------------------------------------------- the matrix profile (tsml/profile_cells.mojo)
comptime TK_MP_STATS = 128  # a window's mean and the inverse of its deviation times the root of its length, 0 where it is constant
comptime TK_MP_BEST = 129   # a tile of the distance matrix: every window's greatest correlation; bit 1: a self join
comptime TK_MP_WHERE = 130  # the same tile again: the least place that has it
comptime TK_MP_END = 131    # the profile and its places from those
comptime TK_MP_DISTANCE = 132  # the distance of a query to a window
comptime TK_MP_PICK = 133   # a run's least (bit 1: greatest) finite number, and where
comptime TK_MP_TAKE = 134   # the best of the runs: the pick, where it is within the limit
comptime TK_MP_BLANK = 135  # a number within the zone of a pick is out
comptime TK_MP_LIMIT = 136  # max(mean - 2 deviations, least) of the finite numbers
comptime TK_MP_QUERY = 137  # the window a pick names, copied
comptime MP_ROWS = 64       # the rows a tile goes down a diagonal by the recurrence, from a product made whole
# (the whole product costs the window's m terms, the rows after it two each: 64 rows share the first and keep the error's run short, and a
# series of some thousand windows still gives a thread for every diagonal and tens of tiles down each. A tile costs m + 2 * 64 terms for 64
# rows, so the whole product is less than half of it for every window up to 128 and a window of 1000 pays 18 terms a row, where tiles of 256
# would pay 6 with a quarter of the threads. Not timed: 32 and 256 are owed on a box, windows of 16, 100 and 1000:
# docs/plans/OPEN_WORK_0.9.2.md)

#: the description of a profile's run
comptime PQ_A = 0           # words: the first series' numbers, its windows, their means and inverse deviations
comptime PQ_NA = 1
comptime PQ_MA = 2
comptime PQ_IA = 3
comptime PQ_B = 4
comptime PQ_NB = 5
comptime PQ_MB = 6
comptime PQ_IB = 7
comptime PQ_M = 8           # a window's length
comptime PQ_ZONE = 9        # a self join: the first diagonal that is no trivial match
comptime PQ_RIGHT = 10      # ints: the best correlation (ordered bits) after a window, and before it; then their places
comptime PQ_LEFT = 11
comptime PQ_RIGHT_AT = 12
comptime PQ_LEFT_AT = 13
comptime PQ_POWER = 14      # words: the power of the windows taken as they are, and its inverse
comptime PQ_WORDS = 15

# ---------------------------------------------------------------- chains and snippets (tsml/chain_cells.mojo)
comptime TK_CH_CHECK = 144  # a window's neighbours before and after it are that, or a flag is raised
comptime TK_CH_LINK = 145   # the window before this one in its chain, or itself
comptime TK_CH_JUMP = 146   # that of twice the steps
comptime TK_CH_ENDS = 147   # where a part of a list begins
comptime TK_CH_LENGTH = 148  # a chain's length; bit 1: the begin and the length of the chain an int names
comptime TK_CH_WALK = 149   # the chain that goes on from one window
comptime TK_SN_CROSS = 150  # a diagonal of the distances of a piece's parts from all windows as long as they
comptime TK_SN_DOWN = 151   # the least of them over the piece's parts
comptime TK_SN_RUNS = 152   # the least so far in a run of a part's distances, from the run's begin and from its end
comptime TK_SN_KTH = 153    # the distance of a piece to a window: one of the sorted least distances of the parts of both
comptime TK_SN_AREA = 154   # a run of the area under the lesser of a piece's distances and the present ones
comptime TK_SN_JOIN = 155   # the present ones with the chosen piece's
comptime TK_SN_OWNER = 156  # the first snippet that is nearest to a window
comptime TK_SN_COUNT = 157  # a run of the windows a snippet has
comptime TK_SN_REGIME = 158  # the stretches of windows of one snippet: bits 0 a begin, 1 its key, 2 its row
#: the description of a run of pieces
comptime NQ_SERIES = 0      # words: the series; the windows of S times: their means and inverse deviations
comptime NQ_MEANS = 1
comptime NQ_OVERS = 2
comptime NQ_M = 3           # a piece's length, a part's, the parts of a piece, the windows of S times and those of M
comptime NQ_S = 4
comptime NQ_U = 5
comptime NQ_W = 6
comptime NQ_N = 7
comptime NQ_CELLS = 8       # words, (pieces in flight, U, W): the distances; the least so far of their runs
comptime NQ_LEAST = 9
comptime NQ_DOWN = 10       # words, (pieces in flight, W)
comptime NQ_RANK = 11       # which of the sorted ones
comptime NQ_POWER = 12
comptime NQ_WORDS = 13

# ---------------------------------------------------------------- series scaled and resampled, neighbours (tsml/series_cells.mojo)
comptime TK_SC_STATS = 160  # a coordinate of a series: its mean and deviation (bit 1: its least and greatest)
comptime TK_SC_APPLY = 161
comptime TK_SC_RESIZE = 162  # a time of a series resampled by lines
comptime TK_KN_NEAR = 163   # a query's k nearest, ascending, the first of equal ones
comptime TK_KN_VOTE = 164   # the classes' shares of a query's neighbours, and the greatest's label
comptime TK_KM_DRAW = 165   # a series drawn by weights, from their runs' sums
comptime TK_KM_NEAREST = 166  # the squared distance to the nearest center so far
comptime TK_KM_COPY = 167   # a number of a drawn series as a center's
comptime TK_LB_KEY = 168    # the key of a label
comptime TK_LB_CODE = 169   # a label's class, and a class' label
comptime TK_KM_SPREAD = 170  # the centers' gradient over their mass, by TK_CLUSTER's sums
comptime TK_KM_LENGTH = 171  # the length of a drawn series as a center's
comptime TK_SC_PART = 172   # a series' part of a coordinate's sum over all series (bits: TK_SC_PART's in tsml/series_cells.mojo)
comptime TK_SC_PAIR = 173   # a coordinate's two numbers of all series, from the folded parts
