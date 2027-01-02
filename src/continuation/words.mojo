# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF integrate.continuation AND integrate.bifurcation_point: the steps, the numbers they read, and where a problem's own words stand. All
64-bit: float64 numbers, or whole numbers as such.

THE UNKNOWNS of a problem, Y numbers in this order: the n of the state u; one more (`W`) of two kinds, the frequency w of a Hopf point or the period T
of an orbit; the PY parameters that move, the one that counts along the branch LAST. Its E equations are fewer by one on a branch and as many at a
located point (continuation/cells_system.mojo states them):

  CK_EQUILIBRIUM  f(u, p) = 0
  CK_FOLD         f(u, p) = 0 and g(u, p) = 0, g the last number of [J b; c' 0]^-1 (0, 1): 0 where J = df/du is singular
  CK_HOPF         f(u, p) = 0 and g(u, w, p) = 0, a complex number, the same of J - i w
  CK_ORBIT        the state after the time T less the state, and a phase: u moves by nothing along f at the predicted point

A ROW OF THE SYSTEM holds the matrix of the equations by M numbers, E x M (the unknowns' columns; where more parameters than move are asked, theirs in
their places behind), and then the E values.

No state; words alone."""
from core.words_up import TailsP

comptime CK_EQUILIBRIUM = 0
comptime CK_FOLD = 1
comptime CK_HOPF = 2
comptime CK_ORBIT = 3

# ---- the numbers of a run (`p` of every step)
comptime CH_N = 0
comptime CH_K = 1        # the numbers of args
comptime CH_W = 2
comptime CH_PY = 3
comptime CH_E = 4
comptime CH_M = 5
comptime CH_Y = 6
comptime CH_FS = 7       # the slots of f's plan, which stands first in the plans' array
comptime CH_PP = 8       # where the product's plan begins, and its slots
comptime CH_PS = 9
comptime CH_TOL = 10
comptime CH_STEP = 11    # the first step, the least and the longest
comptime CH_LEAST = 12
comptime CH_MOST = 13
comptime CH_LOW = 14     # the ends of the parameter
comptime CH_HIGH = 15
comptime CH_NEWTON = 16  # the most corrections of a point
comptime CH_POINTS = 17  # the most points of a branch
comptime CH_SECANT = 18
comptime CH_NATURAL = 19
comptime CH_DIRECTION = 20  # 1 or -1, a float64
comptime CH_STABLE = 21  # how far past the axis (the unit circle) an eigenvalue counts as unstable
comptime CH_ROWS = 22    # the branches
comptime CH_SELF = 23    # the place in args of the first parameter that moves
comptime CH_TIMES = 24   # an orbit: the numbers a state of the scaled equation holds, n + 1 + K
comptime CH_NEV = 25     # the eigenvalues a point has: n, or of a large state the rightmost few
comptime CH_LARGE = 26   # 1: a large state, solved by products (continuation/large.mojo): its rows and its points hold no matrix, and E and M are 0
comptime CH_FREE = 27    # the places in args of the columns behind the state and W, M - n - W of them

# ---- the steps
comptime CT_BEGIN = 0    # branch u: its start into its row
comptime CT_COLUMN = 1   # problem u // M, column u mod M of f's part of the matrix, f itself with the first
comptime CT_EDGE = 2     # problem u: the border's first vectors
comptime CT_BORDER = 3   # problem u: the two solves of the singular equation
comptime CT_ORBIT_IN = 4    # word u of the starts of the scaled equation, two float32 a word
comptime CT_ORBIT = 5    # problem u: an orbit's return, from the end state and its derivative
comptime CT_STEP = 6     # branch u: one correction, and what follows from it
comptime CT_LEFT = 7     # how many go on
comptime CT_STACK = 8    # word u of the stack of matrices whose eigenvalues are asked, two float32 a word
comptime CT_COUNT = 9    # point u: its eigenvalues past the axis
comptime CT_EVENT = 10   # interval u: what lies in it (CE_*, one bit each)
comptime CT_PART = 11    # number u of an answer out of the rows of the points
comptime CT_BRACKET = 12  # found point u: the interval it lies in, as a problem of its own
comptime CT_LOCATE = 13  # found point u: one correction, or the next place
comptime CT_REFINE = 14  # found point u: the unknowns of its defining system
comptime CT_NEWTON = 15  # problem u: one Newton step of a square system
comptime CT_NORMAL = 16  # problem u: the normal form's number out of the products of its vectors
comptime CT_SWITCH = 17  # found point u: the other tangent at a branch point, out of its second derivatives
comptime CT_DOUBLED = 18  # found point u: the vector that an orbit turns over
comptime CT_MOVES = 19   # problem u: the derivatives of its unknowns in args
comptime CT_TAKE = 20    # number u of an answer: p the first place and the step
comptime CT_GUESS = 21   # problem u: the frequency of the pair of eigenvalues nearest to the axis
comptime CT_LARGE = 22   # one branch of a large state: f and its slope in the parameter
comptime CT_JOIN = 23    # the same: the correction and the tangent from the two solves with J
comptime CT_NARROW = 24  # word u of an array as float32, two a word
comptime CT_ROWS_IN = 25  # number u of a batch's rows out of an array that one row, or every row, gives
comptime CT_PHASE = 26   # problem u: an orbit's phase
comptime CT_BORDERED = 27  # problem u: g and its rows, and the border moved to the null vectors
comptime CT_PULL = 28    # problem u: one pullback of f's product
comptime CT_ALONG = 29   # problem u: a second derivative along two vectors
comptime CT_THIRD = 30   # problem u: a third one along three
comptime CT_VECTORS = 31  # problem u: the null vectors of a normal form, scaled
comptime CT_RESPONSE = 32  # problem u: a Hopf point's two solves with the second derivatives
comptime CT_NULLS = 33   # found point u: the null space at a branch point
comptime CT_SPECTRUM = 34  # eigenvalue u of the points, its two parts
comptime CT_GATHER = 35  # found point u's row of the answers' table (`ct_found`)
comptime CT_LAY = 36     # word u of an array into another one from a place on

# ---- why a branch ended
comptime CB_RUNS = 0
comptime CB_POINTS = 1
comptime CB_BOUND = 2
comptime CB_LEAST = 3
comptime CB_START = 4

# ---- where a branch is
comptime CP_DONE = 0
comptime CP_START = 1    # its first point is corrected at the given parameter
comptime CP_GIVEN = 2    # its first point and tangent are taken as they are
comptime CP_RUN = 3
comptime CP_LAND = 4     # the last point, on an end of the parameter

# ---- what an interval holds
comptime CE_FOLD = 1
comptime CE_HOPF = 2
comptime CE_BRANCH = 4
comptime CE_DOUBLE = 8

# ---- a row's own numbers behind its vectors
comptime CS_PHASE = 0
comptime CS_COUNT = 1
comptime CS_STATUS = 2
comptime CS_ITER = 3
comptime CS_STEP = 4
comptime CS_ERROR = 5
comptime CS_CODE = 6
comptime CS_FROM = 7     # the interval's ends along its chord, the test there, and the place now
comptime CS_TO = 8
comptime CS_TEST_FROM = 9
comptime CS_TEST_TO = 10
comptime CS_AT = 11
comptime CS_TRIES = 12
comptime CS_SIDE = 13
comptime CS_SCALE = 14   # the logarithm of the test's size at the interval's first end; of a large state's Hopf point the frequency
comptime CS_FOUND = 15
comptime CS_WORDS = 16


# ---- the vectors of a normal form, by their place among those of n numbers behind a border (`CtEdge.h`)
comptime EH_QR = 0       # the right null vector's two parts, then the left one's
comptime EH_QI = 1
comptime EH_PR = 2
comptime EH_PI = 3
comptime EH_RR = 4       # B(qr, qr), B(qi, qi), B(qr, qi)
comptime EH_II = 5
comptime EH_RI = 6
comptime EH_MEAN = 7     # A^-1 B(q, q~)
comptime EH_TWICE = 8    # (2 i w - A)^-1 B(q, q): two of them
comptime EH_R_MEAN = 10  # B(qr, mean), B(qi, mean)
comptime EH_I_MEAN = 11
comptime EH_R_TWICE = 12  # B(qr, each part of twice)
comptime EH_I_TWICE = 14  # B(qi, each part of twice)
comptime EH_THIRDS = 16  # p . C: the four numbers
# ---- at a branch point: two vectors of n + 1 numbers, the left null vector, and the three second derivatives
comptime EB_FIRST = 0
comptime EB_SECOND = 2
comptime EB_LEFT = 4
comptime EB_ONE = 6
comptime EB_BOTH = 7
comptime EB_TWO = 8


@always_inline
def ct_n(p: TailsP, k: Int) -> Int:
    return Int(p[unsafe_offset=k])


struct CtRow(ImplicitlyCopyable, Movable):
    """Where a problem's words stand in its row."""
    var size: Int   # Y
    var x: Int      # the last point
    var t: Int      # its unit tangent
    var d: Int      # the line the next point is constrained by
    var y: Int      # the point now
    var z: Int      # the predicted one
    var q: Int      # args
    var s: Int      # CS_*
    var r: Int      # two vectors, a matrix and its exchanges, one of n x n and its own: the thread's
    var v: Int
    var a: Int
    var piv: Int
    var block: Int
    var turns: Int
    var width: Int

    @always_inline
    def __init__(out self, p: TailsP):
        self = Self(ct_n(p, CH_N), ct_n(p, CH_K), ct_n(p, CH_Y), ct_n(p, CH_LARGE) != 0)

    @always_inline
    def __init__(out self, n: Int, k: Int, size: Int, large: Bool = False):
        self.size = size
        self.x = 0
        self.t = size
        self.d = 2 * size
        self.y = 3 * size
        self.z = 4 * size
        self.q = 5 * size
        self.s = self.q + k
        self.r = self.s + CS_WORDS
        self.v = self.r + size
        self.a = self.v + size
        self.piv = self.a + size * size
        self.block = self.piv + size
        self.turns = self.block + n * n
        self.width = self.a if large else self.turns + n


struct CtEdge(ImplicitlyCopyable, Movable):
    """Where the border of a fold's or a Hopf point's system stands, and the thread's own words beside it. The complex vectors are the real part, then
    the imaginary one. D = 1 + n + K numbers are what f takes, 2 D + n what the program of its product takes (continuation/program.mojo)."""
    var n: Int
    var given: Int  # D
    var b: Int      # 2 n: of norm 1, towards the left null vector
    var c: Int      # 2 n: towards the right one
    var v: Int      # 2 n + 2: the right null vector, not scaled, and g
    var w: Int      # 2 n + 2: the left one
    var a: Int      # (2 n + 2)^2
    var piv: Int
    var flat: Int   # 2 D + n: what the product's program is given
    var pull: Int   # the same: a gradient in them
    var along: Int  # the same: a direction
    var h: Int      # 16 n + 4: the vectors of a normal form (EH_*, n numbers each), then four numbers
    var scratch: Int  # 4 times the slots of the product's program
    var width: Int

    @always_inline
    def __init__(out self, p: TailsP):
        self = Self(ct_n(p, CH_N), ct_n(p, CH_K), ct_n(p, CH_PS))

    @always_inline
    def __init__(out self, n: Int, k: Int, slots: Int):
        var wide = 2 * n + 2
        self.n = n
        self.given = 1 + n + k
        self.b = 0
        self.c = 2 * n
        self.v = 4 * n
        self.w = self.v + wide
        self.a = self.w + wide
        self.piv = self.a + wide * wide
        self.flat = self.piv + wide
        self.pull = self.flat + 2 * self.given + n
        self.along = self.pull + 2 * self.given + n
        self.h = self.along + 2 * self.given + n
        self.scratch = self.h + 16 * n + 4
        self.width = self.scratch + 4 * slots


@always_inline
def ct_found(n: Int) -> Int:
    """The numbers of a found point's row: n of its state, the parameter, a period, the normal form's number, n + 1 of the line another branch starts
    along, and whether it was found, a whole number."""
    return 2 * n + 5


@always_inline
def ct_system(p: TailsP) -> Int:
    """The numbers of a row of the system."""
    return ct_n(p, CH_E) * (ct_n(p, CH_M) + 1)


@always_inline
def ct_point(p: TailsP) -> Int:
    """The numbers kept of a point: the unknowns, the tangent, the matrix, and the sign of the bordered determinant (0: not known)."""
    return 2 * ct_n(p, CH_Y) + ct_n(p, CH_E) * ct_n(p, CH_M) + 1
