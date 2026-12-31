# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The words of the interpolation functions (lane w764): the launches, their integers and how values are laid out. No
import, no state.

VALUES. An array of values with the interpolation axis in its middle is (A, n, B): A the product of the extents before
the axis, B of those after it. Its curves are numbered v = a B + b, V = A B of them; the value of curve v at place i is
word (a n + i) B + b. A function that answers an array with the axis in front is the case A = 1. LINES hold a curve's n
words side by side: word v n + i (the solver's own layout).

THREE BUFFERS of a run (interpolate/run.mojo): w the inputs, the tables and the answers; s a system's band; y its
right-hand sides and solutions, one line a curve; and mp, places as int32 words. A cell names the integers it reads.

HOW MANY KERNELS. One a launch below; what differs inside a family (the kind of a line, what a point outside takes, the
condition at an end) is a word of the launch, read once a unit."""

#: The curves one unit answers at one point, so that the point's place and weights are found once for all of them.
comptime IP_BLOCK = 32
#: The values one thread adds up; a longer sum is runs of this length, met in ascending order.
comptime IP_RUN = 512

comptime IC_LINE = 0        # interp1d's and interp's values: linear, nearest, previous, next
comptime IC_TAKE = 1        # the places mp of an array of values
comptime IC_PCHIP = 2       # the slopes of the monotone cubic at one knot
comptime IC_AKIMA_SCALE = 3  # one run of the largest weight of Akima's slopes
comptime IC_AKIMA = 4       # Akima's slopes, and the modified ones
comptime IC_CUBIC_ROW = 5   # one equation of the cubic spline's bends (half its second derivatives)
comptime IC_CUBIC_SIDE = 6  # its right-hand side for one curve
comptime IC_CUBIC_WRAP = 7  # the bends of a periodic spline from the condensed system
comptime IC_HERMITE = 8     # the four coefficients of a piece from its values and slopes
comptime IC_HERMITE_AT = 9  # the value or a derivative of such a piece at a point
comptime IC_PIECE_SHIFT = 10  # one piece of a derivative or of an antiderivative
comptime IC_SCAN = 11       # running sums: inside a block, over the blocks, and their join
comptime IC_PIECE_AREA = 12  # the integral of one curve
comptime IC_ROOTS = 13      # the real roots in one piece
comptime IC_BERNSTEIN = 14  # one piece from the Bernstein to the power basis, or back
comptime IC_BSPLINE = 15    # the value or a derivative of a B-spline at a point
comptime IC_COLLOCATION = 16  # one equation of a spline through data
comptime IC_LINES = 17      # values as the solver's lines, or back
comptime IC_BASIS = 18      # the B-splines that are not zero at a data site
comptime IC_NORMAL = 19     # one run of an entry of the normal equations
comptime IC_NORMAL_JOIN = 20  # that entry: its runs, and the penalty's part
comptime IC_JUMP = 21       # the jump of the highest derivative at an interior knot
comptime IC_RESIDUAL = 22   # one run of the squared residuals between two knots
comptime IC_SPLINE_SHIFT = 23  # one coefficient of a derivative or of an antiderivative
comptime IC_INSERT = 24     # one coefficient after a knot more
comptime IC_SPLINE_PIECE = 25  # one piece of a spline in the power basis
comptime IC_SMOOTH_ROW = 26   # one equation of the smoothing spline
comptime IC_SMOOTH_VALUE = 27  # its value at a data site
comptime IC_GCV = 28        # the generalized cross-validation score of one parameter
comptime IC_BARY_WEIGHT = 29  # one node's weight
comptime IC_BARY = 30       # the barycentric formula at a point
comptime IC_NEWTON = 31     # the divided differences of one curve
comptime IC_NEWTON_AT = 32  # Newton's form at a point
comptime IC_NEWTON_POWERS = 33  # Newton's form in powers of x
comptime IC_GRID = 34       # the values of a grid at a point, linear or nearest
comptime IC_GRID_PCHIP = 35  # the monotone cubic along each axis in turn
comptime IC_GRID_SPLINE = 36  # the tensor product of B-splines at a point
comptime IC_RBF_ROW = 37    # + the kernel's class (3): one row of a radial basis system
comptime IC_RBF_SIDE = 40   # its right-hand side
comptime IC_RBF_AT = 41     # + the kernel's class (3): the value at a point
comptime IC_BERNSTEIN_AT = 44  # the value or a derivative of a piece in the Bernstein basis
comptime IC_RBF_FRAME = 45  # the middle and half range of one coordinate of a system's points
comptime IC_QR_RUN = 46     # one run of a knot interval's rows of the observation matrix, made a triangle
comptime IC_QR_SIDE = 47    # one curve's data of that run under its rotations
comptime IC_QR_CHAIN = 48   # the triangles, in order, taken into the banded factor
comptime IC_QR_TURN = 49    # one curve's words of the triangles under the chain's rotations
comptime IC_WRAP_ROW = 50   # one equation of a periodic spline, without the unknowns taken out
comptime IC_WRAP_SMALL = 51  # one word of the system of the unknowns taken out
comptime IC_WRAP_JOIN = 52  # one coefficient of a periodic spline
comptime IC_DESIGN_ROW = 53  # one row of the matrix of the B-splines at points
comptime IC_PERIOD = 54     # one place less its whole periods
comptime IC_PERIOD_ENDS = 55  # the sorted places of a period with one more at each end
comptime IC_BERNSTEIN_SHIFT = 56  # one piece of a derivative or of an antiderivative in the Bernstein basis
comptime IC_AXIS = 57       # an answer with the points' axes in the middle, from the one with them in front

# ---- scattered points (interpolate/triangle_cells.mojo, interpolate/facet_cells.mojo)
comptime IC_SNAP = 58       # a coordinate measured from the least one, and its place on the grid of the triangulation
comptime IC_SAME = 59       # the sort key of a point's place, and which of the sorted points stand on a new place
comptime IC_RING = 60       # one point's neighbours counterclockwise
comptime IC_FACE = 61       # the triangles that the cell on the left of an edge is cut into, counted
comptime IC_FAN = 62        # those triangles
comptime IC_BESIDE = 63     # the triangle across one side of a triangle
comptime IC_PLACE = 64      # the triangle that holds a point, and the point's weights in it
comptime IC_MIX = 65        # the value at a point from its place's weights
comptime IC_CLOUGH = 66     # Clough and Tocher's cubic at a point
comptime IC_SLOPE_ROW = 67  # the 2 x 2 block of one point in the slopes' system
comptime IC_SLOPE_TIMES = 68  # that system times a direction, one point's two words
comptime IC_SLOPE_SUM = 69  # the sums of the conjugate gradients, and what follows from them
comptime IC_SLOPE_MOVE = 70  # their steps, one point's words
comptime IC_SPREAD = 71     # how far the points reach out of the flat of the directions found so far
comptime IC_FACET = 72      # the simplex that holds a point in any dimension, and the point's weights in it
comptime IC_STACK = 73      # one coordinate of the points asked for, from an array that broadcasts to their extents
comptime IC_KEPT = 74       # a point that stands on a place of its own: its row, and its float32 coordinates
comptime IC_GRAPH = 75      # the triangulation's graph over all the rows, from the one over the kept points
comptime IC_CURVE = 76      # a point's place along a curve that keeps neighbours together
comptime IC_BOXES = 77      # the least and greatest coordinates of a run of points

# ---- what the interpolator objects' further methods run
comptime IC_BARY_ALL = 78   # the barycentric formula at a point, the first derivatives of every order asked for
comptime IC_NEWTON_ALL = 79  # Newton's form at a point, the same
comptime IC_BARY_MORE = 80  # one node's weight after further nodes
comptime IC_JOIN = 81       # one word of two arrays of values, one behind the other along their axis
comptime IC_EXTEND = 82     # one piece of a piecewise polynomial and the pieces put beside it
comptime IC_HERMITE_ENDS = 83  # one piece in the Bernstein basis from the derivatives at its two ends
comptime IC_BLOSSOM = 84    # one B-spline coefficient from a piece's powers
comptime IC_MISS = 85       # the squared weighted distance of one datum from a spline
comptime IC_WITHIN = 86     # the values of a point whose nearest one lies too far away: none
comptime IC_RATIONAL = 87   # one node's weight of Floater and Hormann's rational interpolant

# ---- tensor products in several dimensions (interpolate/tensor_cells.mojo)
comptime IC_TENSOR = 88     # a partial derivative of a tensor product of B-splines at a point
comptime IC_TENSOR_PIECE = 89  # one of a piecewise tensor product polynomial
comptime IC_TENSOR_ROW = 90  # one row of the matrix of the products of B-splines at points
comptime IC_MASS = 91       # the integral of one B-spline
comptime IC_MASS_ROW = 92   # one row of coefficients times the integrals of both axes
comptime IC_FOLD = 93       # one run of a sum of words a step apart

# ---- curves smoothed on knots (interpolate/curve_cells.mojo)
comptime IC_SITE_MISS = 94  # a data site's squared distance from the curves
comptime IC_RING_ROW = 95   # the normal equations of a periodic spline, without the unknowns taken out
comptime IC_RING_SMALL = 96  # one word of the system of the unknowns taken out

# ---- the older Rbf's distances (interpolate/norm_cells.mojo)
comptime IC_NORM_SUM = 97   # the metrics made of sums of differences
comptime IC_NORM_DOT = 98   # those made of products
comptime IC_NORM_LOG = 99   # the one with a logarithm
comptime IC_NORM_FLAG = 100  # those of truth values
comptime IC_NORM_ROW = 101  # + the kernel's class (3): one word of the system over given distances
comptime IC_NORM_AT = 104   # + the kernel's class (3): the value at a point
comptime IC_LAY = 107       # one word of a full system laid from the run's words

# ---- surfaces through scattered points and grids (interpolate/surface_cells.mojo)
comptime IC_PATCH_TABLE = 108  # the B-splines of both axes at a datum, and its patch
comptime IC_PATCH_RUN = 109  # one run of a row of a patch's products
comptime IC_PATCH_SIDE = 110  # one run of a patch's products with the data's distances
comptime IC_PATCH_BAND = 111  # one word of the normal equations
comptime IC_PATCH_REST = 112  # what the coefficients leave of the equations' right-hand side
comptime IC_PATCH_MISS = 113  # a datum's weighted distance from the surface
comptime IC_PATCH_ADD = 114  # a step of one coefficient
comptime IC_PATCH_SPREAD = 115  # one run of a patch's squared distances, plain and by the place
comptime IC_BALL_HALF = 116  # the equations times one row of the pole conditions' matrix
comptime IC_BALL_BAND = 117  # one word of the equations under the pole conditions
comptime IC_BALL_SIDE = 118  # their right-hand side
comptime IC_BALL_ADD = 119  # a step of one coefficient under the conditions
comptime IC_GRID_MISS = 120  # the squared distance of a grid's datum from the surface

# ---- the AAA approximation (interpolate/aaa_cells.mojo)
comptime IC_AAA_LAY = 121   # one word of the Loewner matrix, or of the unit matrix below it
comptime IC_AAA_TURN = 122  # two columns made orthogonal
comptime IC_AAA_LENGTH = 123  # a column's squared length
comptime IC_AAA_ERROR = 124  # the approximation's distance from a datum
comptime IC_AAA_WORST = 125  # the largest of a run of them
comptime IC_AAA_AT = 126    # the approximation at a point
comptime IC_AAA_ROOT = 127  # one step of one zero of a sum of fractions
comptime IC_AAA_RESIDUE = 128  # the residue at a pole, and how near the pole is to the data
# lane w842: the float32 coordinates of a neighbour search (interpolate/coordinate_cells.mojo)
comptime IC_RANGE_PART = 129  # a coordinate's least and greatest over a block of points
comptime IC_RANGE = 130       # over all of them, and the axis's scale
comptime IC_NARROW = 131      # two coordinates, less the least and over the scale, as float32
#: the points of one block of IC_RANGE_PART
comptime RANGE_BLOCK = 256

# (lane w831's cell; 129 to 131 are lane w842's above, which the join took first)
comptime IC_SITE_REST = 132  # what a spline leaves of one datum (interpolate/curve_cells.mojo)
# (lane w869)
comptime IC_CUBIC_PIECE = 133  # the four coefficients of a cubic spline's piece from its values and bends
# (lane w912: a curve's parameter, interpolate/curve_cells.mojo)
comptime IC_CHORD = 134  # the length of the chord from the point before one to it
comptime IC_PART = 135   # a word over another one
# (lane w912a: a sphere's data that lie on the device, interpolate/surface_cells.mojo)
comptime IC_MEAN_PART = 136  # a block of points' weighted sum and weights
comptime IC_MEAN_REST = 137  # what the mean leaves of a block of points
comptime IC_BALL_GRID = 138  # the curves around a sphere from its grid and its poles' values and gradients
# (lane w992: the data of an AAA approximation, interpolate/aaa_cells.mojo)
comptime IC_AAA_PAIR = 139   # a datum as two complex numbers, and its keys
comptime IC_AAA_ONCE = 140   # whether a datum counts, of the data in order
comptime IC_AAA_SUMS = 141   # what a run of the values adds up to
comptime IC_AAA_SEAT = 142   # a datum becomes a support point
comptime IC_AAA_MASK = 143   # which of a run of the data are support points
# (lane w992: transposed evaluations and place derivatives, interpolate/back_cells.mojo)
comptime IC_BACK_OVER = 144   # the barycentric formula's denominator at a point, or the node it stands on
comptime IC_BACK_SHARE = 145  # what a run of the points sends back to a node's value
comptime IC_BACK_MEET = 146   # the runs' parts, added up
comptime IC_RBF_SLOPE = 147   # + the kernel's class (3): the value's derivative along a coordinate
comptime IC_RBF_PULL = 150    # + the class (3): a row's kernel or monomial times a run of the points' numbers
comptime IC_RBF_REACH = 153   # + the class (3): a row's kernel or monomial at the system's own point
comptime IC_RBF_KEEP = 156    # the data points' words of a solution's line, to the run's words
comptime IC_MEMBER_KEY = 157  # a place's number as a sorting key
comptime IC_PULL_RUN = 158    # what a run of the neighbourhoods' members, by data point, adds up to
comptime IC_PULL_AT = 159     # a data point's members, added up from whole runs and the ends of two
comptime IC_CLOUGH_SLOPE = 160  # the derivatives of Clough and Tocher's cubic at a point
comptime IC_CORNERS = 161     # a place's corners and weights as an answer
comptime IC_CORNER_SLOPE = 162  # the weights' derivatives along the coordinates
# (lane w1281: places and knots that lie on the device, interpolate/knot_cells.mojo)
comptime IC_KNOTS = 163      # a knot of the spline through places
comptime IC_KNOT_FIND = 164  # how many knots lie below a place, and how many not above it
comptime IC_KNOT_PUT = 165   # a knot after some more were put in at one place
comptime IC_ELEMENT = 166    # a knot and a coefficient of one B-spline alone
comptime IC_ENDS_PART = 167  # a curve's integral from its antiderivative at the ends
comptime IC_GAP_KEY = 168    # whether an interval between two knots is empty
comptime IC_FILLED = 169     # how many places a row holds before the NaN that fill its end
comptime IC_PADE_ROW = 170   # the equations of a Pade denominator (interpolate/field_cells.mojo)
comptime IC_PADE = 171       # the coefficients of the approximant
comptime IC_RATIONAL_BACK = 172  # a node's weight at the node's own place
# (Schoenberg and Whitney's condition, interpolate/knot_cells.mojo)
comptime IC_SITES_HEAVY = 173  # how many sites of a run have a weight above 0
comptime IC_SITES_REACH = 174  # one doubling of a sum, or of a greatest number, up to each run
comptime IC_SITES_OWN = 175  # the sites that one B-spline holds, by those counts
comptime IC_SITES_DETERMINE = 176  # whether each B-spline of a run has one of its own
comptime IC_SITES_MOST = 177  # the greatest first site of a run of B-splines
# (a sphere's: interpolate/surface_cells.mojo)
comptime IC_POLE_MEAN = 180  # what a block of the grid's row nearest to a pole adds up to
comptime IC_POLE_PART = 181  # the sums that a pole's gradient is made of
comptime IC_GRID_POINT = 182  # a grid's place as a point's
comptime IC_WAVE = 178   # the cosine and the sine at a place
comptime IC_AROUND = 179  # a ring's pairs written on past its end, the first words, then the second ones

# ---- the knots of a spline through data
comptime KNOTS_BETWEEN = 0   # no condition at the ends: the places without the first and last few
comptime KNOTS_ENDS = 1      # every place, for conditions at the ends
comptime KNOTS_RING = 2      # a period's
comptime KNOTS_SITES = 3     # degree 0: the places, and the last end

#: The grid of a triangulation: the points' places are integers from 0 to 2^GRID_BITS along the longer axis, sixteen units of the
#: last place of a coordinate at the axis's far end (24 before lane w834: points nearer than 6e-8 of the axis were one place, and
#: the surface did not pass through all but one of them). Two float32 words hold a place (x_neighbors/spatial_par.mojo
#: SP_PLACE_BITS each).
comptime GRID_BITS = 48
#: What is added to a grid place, so that a point asked for beyond the data has one too.
comptime GRID_SHIFT = 1 << (GRID_BITS + 2)
#: The most coordinates of a point whose simplex is sought (a kernel's frame).
comptime FACET_AXES = 10
#: The points of one box: a pivot looks into a box point by point only where the box may hold the point it wants. The boxes
#: looked at grow with n / FACET_RUN and the points with FACET_RUN: 64 is their balance for some thousands of points.
comptime FACET_RUN = 64

# ---- the kind of a line (interp1d's words)
comptime LINE_LINEAR = 0
comptime LINE_NEAREST = 1
comptime LINE_NEAREST_UP = 2
comptime LINE_PREVIOUS = 3
comptime LINE_NEXT = 4
comptime LINE_ZERO = 5      # the previous value, the first one below them all
comptime LINE_QUADRATIC = 6  # (splines through the data: IC_BSPLINE)
comptime LINE_CUBIC = 7

# ---- what a point outside takes
comptime OUT_NAN = 0
comptime OUT_EXTEND = 1     # the end piece
comptime OUT_PERIOD = 2     # its place in the period
comptime OUT_ZERO = 3
comptime OUT_EDGE = 4       # the value at the end
comptime OUT_WORDS = 5      # a word below, another above

# ---- the condition at an end of a cubic spline
comptime END_NOT_A_KNOT = 0
comptime END_FIRST = 1      # the first derivative is given
comptime END_SECOND = 2     # the second one is
comptime END_PERIODIC = 3
comptime END_PARABOLA = 4   # three points and not-a-knot at both ends: the parabola through them
comptime END_CHORD = 5      # two points: the first derivative is their chord's slope

#: The words of a piece's answer before its roots: how many there are, the polynomial's value at the piece's two ends
#: (less the level sought).
comptime ROOT_HEAD = 3
#: The orders of derivative of one polynomial through all the data that one is asked for alone (a kernel's frame):
#: 0 .. POLY_ORDERS - 1. A higher one, and all of them at once, are held where the answer is (IC_BARY_ALL, IC_NEWTON_ALL).
comptime POLY_ORDERS = 16
#: Those a float64 can hold: 170! is the last factorial of one.
comptime POLY_MOST = 171
#: The most axes of a grid, and the integers of an axis's head: its places, where they are, the step of its index.
comptime GRID_AXES = 7
comptime GRID_HEAD = 3
#: The integers of an axis's head of a tensor product (interpolate/tensor_cells.mojo), and the B-splines or powers of all its
#: axes at a point that a kernel's frame holds, as many as GRID_AXES axes of core/spline_cells.mojo SPLINE_WIDE each have;
#: more are words of the run (interpolate/run.mojo `run_lent`).
comptime TENSOR_HEAD = 6
comptime TENSOR_WIDE = 112
#: The products of B-splines that are not 0 at a point of a surface, of degree 5 along both axes at most, and the integers of
#: a surface's head (interpolate/surface_cells.mojo).
comptime PATCH_WIDE = 36
comptime PATCH_HEAD = 24

# ---- the radial functions, by the kernel's class
comptime RBF_LINEAR = 0
comptime RBF_CUBIC = 1
comptime RBF_QUINTIC = 2
comptime RBF_MULTIQUADRIC = 3
comptime RBF_INVERSE_MULTIQUADRIC = 4
comptime RBF_INVERSE_QUADRATIC = 5
comptime RBF_THIN_PLATE = 6
comptime RBF_GAUSSIAN = 7
comptime RBF_PLAIN = 0      # the classes
comptime RBF_LOG = 1
comptime RBF_EXP = 2

# ---- the older Rbf's norm: those of sums, of products, of logarithms, of truth values, in this order
comptime NORM_EUCLIDEAN = 0
comptime NORM_SQEUCLIDEAN = 1
comptime NORM_CITYBLOCK = 2
comptime NORM_CHEBYSHEV = 3
comptime NORM_CANBERRA = 4
comptime NORM_BRAYCURTIS = 5
comptime NORM_HAMMING = 6
comptime NORM_SEUCLIDEAN = 7
comptime NORM_COSINE = 8
comptime NORM_CORRELATION = 9
comptime NORM_MAHALANOBIS = 10
comptime NORM_JENSENSHANNON = 11
comptime NORM_DICE = 12
comptime NORM_JACCARD = 13
comptime NORM_ROGERSTANIMOTO = 14
comptime NORM_RUSSELLRAO = 15
comptime NORM_SOKALSNEATH = 16
comptime NORM_YULE = 17


struct InterpArgs(ImplicitlyCopyable, Movable):
    """A launch's integers; each cell names those it reads."""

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


@always_inline
def ip_root_step(powers: Int) -> Int:
    """The words of a piece's answer: the head, at most powers - 1 roots, and the two of a piece that is the level."""
    return powers + ROOT_HEAD + 1


@always_inline
def ip_blocks(curves: Int) -> Int:
    """The units that answer `curves` curves at one point."""
    return (curves + IP_BLOCK - 1) // IP_BLOCK
