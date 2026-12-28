# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METRIC'S SPACE (lane w709): scikit-learn's `metric_params` of the neighbours estimators and DBSCAN, served by
moving the rows once instead of teaching every search kernel a second distance.

scikit-learn 1.9.1's DistanceMetric (sklearn/metrics/_dist_metrics.pyx.tp) takes keywords for three metrics, and each
of them is an UNWEIGHTED distance between rows that were moved by one linear map M:

  minkowski, w      sum_i w_i |x_i - y_i|^p              = sum_i |s_i x_i - s_i y_i|^p, s_i = w_i^(1/p)
  seuclidean, V     sum_i (x_i - y_i)^2 / V_i            = the squared euclidean distance of s_i x_i, s_i = V_i^(-1/2)
  mahalanobis, VI   (x - y)^T VI (x - y), VI = C C^T     = the squared euclidean distance of C^T x
  mahalanobis, V    VI = V^-1, V = C C^T                 = the squared euclidean distance of C^-1 x

So a fit maps its rows once, a query maps its rows once, and every search (the tiled k-NN, the resident index, the ball
cover, the radius passes, DBSCAN's fit and predict) runs the statements it ran before on the mapped rows: nothing is
read per pair, no kernel gains a branch, and a caller without metric_params maps nothing (one compare a call). The
distances are the metric's own, so radius, eps, weights='distance' and the reported distances need no conversion.

This departs on purpose from the per-pair bodies of neighbors/impl/distance/detail/distance_cells.mojo (PD_SEUCLIDEAN,
PD_MAHALANOBIS, the weighted PD_MINKOWSKI), which spatial.distance.cdist runs: those divide or multiply inside the
pair's loop. Both compute the same distance; the last bits may differ (AGENTS.md "One body per operation", the stated
exception: the steps are taken in another order because the order is what makes the search fast). The judged verify
tests identity.metric-params.* hold these answers to the hand-worked values.

THE CENTRE. A row is moved as M (x - c) with c the first fitted row. A distance does not see c, but float32 does: far
from the origin, M x would round away the small differences between rows that scikit-learn takes before it weighs them.
Every row a search compares is moved with the same c.

THE ONE CELL is `metric_space_cell`, the host column's and the device kernel's (neighbors/metric_space_device.mojo). M
itself is made on the host in float64 (d or d x d words, once per fit), every product pinned, and rounded to float32
once, so every column holds the same words.

THE WORDS (the tail the schema hook neighbors/metric_params_schema.mojo appends to the eight NEW words of both
members): [8] the form (MSPACE_FORM_*), [9] the size d, [10] the dict's p or 0, [11 ..] the float64 values as
given: d of them (w, seuclidean's V) or d x d row by row (mahalanobis' V or VI). No dict: no tail.
"""
from std.math import isfinite, sqrt
from checks.numerics import ftz, identical_mul, identical_mul_add, identical_pow64
from cholesky.trsm_cell import trsm_term64  # lane w886: the one step of a float64 factor or substitution
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.step_words import StepWords

#: seuclidean / mahalanobis without the matrix or the variances they need
comptime MSPACE_FORM_MISSING_V = -1
comptime MSPACE_FORM_MISSING_VI = -2
comptime MSPACE_FORM_NONE = 0
#: minkowski's w
comptime MSPACE_FORM_W = 1
#: seuclidean's V, the variances
comptime MSPACE_FORM_V = 2
#: mahalanobis' V, the covariance matrix
comptime MSPACE_FORM_COV = 3
#: mahalanobis' VI, its inverse
comptime MSPACE_FORM_VI = 4

#: the map's kinds: none, one factor a column, a lower or an upper triangular matrix
comptime MSPACE_OFF = 0
comptime MSPACE_SCALE = 1
comptime MSPACE_LOWER = 2
comptime MSPACE_UPPER = 3

#: the refusals of a metric without what it needs (the schema's hook and the member's fit: one text each)
comptime MSPACE_TEXT_NO_V: StaticString = "TypeError: metric 'seuclidean' needs the variances: pass metric_params={'V': one number per feature}"
comptime MSPACE_TEXT_NO_VI: StaticString = "ValueError: Must provide either V or VI for Mahalanobis distance: pass metric_params={'V': the covariance matrix} or {'VI': its inverse}"

comptime MSPACE_TAIL = 8
comptime MSPACE_TAIL_VALUES = 11

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
#: 2 ** -52
comptime _EPS64 = 2.220446049250313e-16


struct MetricSpace(Copyable, Movable, Defaultable):
    """One state's metric_params: the values as given (from NEW) and the map made from them at every fit and import."""
    var form: Int
    var size: Int
    var p_given: Bool
    var given: List[Float64]
    # the map: `kind` MSPACE_OFF until a fit made it; `words` d factors or d x d, `centre` d
    var kind: Int
    var words: List[Float32]
    var centre: List[Float32]

    def __init__(out self):
        self.form = MSPACE_FORM_NONE
        self.size = 0
        self.p_given = False
        self.given = List[Float64]()
        self.kind = MSPACE_OFF
        self.words = List[Float32]()
        self.centre = List[Float32]()

    def on(self) -> Bool:
        """The fitted rows are held in the metric's space."""
        return self.kind != MSPACE_OFF


def metric_space_take(words: MutPointer[Float64, MutUntrackedOrigin], count: Int, missing: Int) -> MetricSpace:
    """The metric_params of a member's NEW words (module note THE WORDS). `missing`: the form of a metric that needs
    values when the tail holds none (MSPACE_FORM_MISSING_*, MSPACE_FORM_NONE for a metric that needs none). Never
    raises: a value the schema refuses packs no tail and is refused there; the fit refuses the rest. Once per NEW."""
    var space = MetricSpace()
    space.form = missing
    if count < MSPACE_TAIL_VALUES:
        return space^
    space.p_given = words[unsafe_offset=MSPACE_TAIL + 2] != 0.0  # the dict's p, 0 when it gave none
    var form = Int(words[unsafe_offset=MSPACE_TAIL])
    if form == MSPACE_FORM_NONE:
        return space^
    space.form = form
    space.size = Int(words[unsafe_offset=MSPACE_TAIL + 1])
    for k in range(count - MSPACE_TAIL_VALUES):  # small-loop(the metric's own values, once per construction)
        space.given.append(words[unsafe_offset=MSPACE_TAIL_VALUES + k])
    return space^


def metric_space_take_list(words: List[Float64], first: Int) -> MetricSpace:
    """`metric_space_take` for a member that holds its NEW words as a list and whose metric_params tail starts at
    word `first` (lane w997: HDBSCAN, whose own words are fifteen; the tail's layout is THE WORDS': the form, the
    size, the dict's p, the values). A metric that needs values and has none is refused by the schema's hook, so no
    `missing` form is made here. Never raises. Once per NEW."""
    var space = MetricSpace()
    if len(words) < first + (MSPACE_TAIL_VALUES - MSPACE_TAIL):
        return space^
    space.p_given = words[first + 2] != 0.0
    var form = Int(words[first])
    if form == MSPACE_FORM_NONE:
        return space^
    space.form = form
    space.size = Int(words[first + 1])
    for k in range(first + (MSPACE_TAIL_VALUES - MSPACE_TAIL), len(words)):  # small-loop(the metric's own values, once)
        space.given.append(words[k])
    return space^


def _factor(space: MetricSpace, strict: Bool) raises -> List[Float64]:
    """The lower triangular C of S = C C^T, float64, S the symmetric part of the given d x d matrix (a quadratic form
    sees no other part). `strict`: S must be positive definite (its inverse is taken); otherwise a zero pivot whose
    column is zero too is kept as a zero column (a direction the metric does not see). Each column's rows are
    independent and are split over the host's cores."""
    var d = space.size
    var s = List[Float64](length=d * d, fill=0.0)
    var c = List[Float64](length=d * d, fill=0.0)
    for i in range(d):  # small-loop(the metric's own matrix, once per fit)
        for j in range(d):  # small-loop(one row of it)
            s[i * d + j] = 0.5 * (space.given[i * d + j] + space.given[j * d + i])
    var ps = _F64P(unsafe_from_address=Int(s.unsafe_ptr()))
    var pc = _F64P(unsafe_from_address=Int(c.unsafe_ptr()))
    for j in range(d):  # driver-loop: over the columns of the factor, each from the ones before it
        var pivot = ps[unsafe_offset=j * d + j]
        for k in range(j):  # small-loop(the columns before)
            pivot = trsm_term64(pc[unsafe_offset=j * d + k], pc[unsafe_offset=j * d + k], pivot)
        var slack = Float64(d) * _EPS64 * abs(ps[unsafe_offset=j * d + j])
        var root = 0.0
        if pivot > slack:
            root = sqrt(pivot)
        elif strict or pivot < -slack or ps[unsafe_offset=j * d + j] < 0.0:
            raise Error("ValueError: metric 'mahalanobis' needs a symmetric positive "
                + ("definite V: V is not (its inverse is what the distance weighs with)" if strict
                   else "semi-definite VI: VI is not"))
        pc.unsafe_store(j * d + j, root)
        if j + 1 < d:
            _factor_column(ps, pc, d, j, root)
        if root == 0.0:
            for i in range(j + 1, d):  # small-loop(one column's remainders: they must be zero with the pivot)
                var bound = Float64(d) * _EPS64 * sqrt(abs(ps[unsafe_offset=i * d + i]) * abs(ps[unsafe_offset=j * d + j]))
                if abs(pc[unsafe_offset=i * d + j]) > bound:
                    raise Error("ValueError: metric 'mahalanobis' needs a symmetric positive semi-definite VI: VI is "
                        + "not")
                pc.unsafe_store(i * d + j, 0.0)
    _ = len(s)  # read through its address above
    return c^


def _factor_column(ps: _F64P, pc: _F64P, d: Int, j: Int, root: Float64):
    """Column `j` of the factor below its pivot `root` (a zero pivot: the undivided remainders, which the caller
    tests), its rows split over the host's cores."""
    var below = d - j - 1
    var tasks = max(host_predict_task_count_work(below, below * (j + 1)), 1)
    var chunk = host_predict_chunk(below, tasks)

    def _rows(t: Int) {imm ps, imm pc, imm d, imm j, imm root, imm below, imm chunk}:
        for q in range(t * chunk, min(t * chunk + chunk, below)):  # small-loop(this task's rows of one column)
            var i = j + 1 + q
            var r = ps.unsafe_load(i * d + j)
            for k in range(j):  # small-loop(the columns before)
                r = trsm_term64(pc.unsafe_load(i * d + k), pc.unsafe_load(j * d + k), r)
            pc.unsafe_store(i * d + j, r / root if root > 0.0 else r)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)


def _inverse_lower(c: List[Float64], d: Int) -> List[Float64]:
    """C^-1 of a lower triangular C with a positive diagonal, float64: each column one forward substitution, the
    columns split over the host's cores."""
    var inverse = List[Float64](length=d * d, fill=0.0)
    var pc = _F64P(unsafe_from_address=Int(c.unsafe_ptr()))
    var pa = _F64P(unsafe_from_address=Int(inverse.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(d, d * d * d // 6), 1)
    var chunk = host_predict_chunk(d, tasks)

    def _columns(t: Int) {imm pc, imm pa, imm d, imm chunk}:
        for col in range(t * chunk, min(t * chunk + chunk, d)):  # small-loop(this task's columns)
            pa.unsafe_store(col * d + col, 1.0 / pc.unsafe_load(col * d + col))
            for i in range(col + 1, d):  # small-loop(one column, downward)
                var r = 0.0
                for k in range(col, i):  # small-loop(the entries above)
                    r = trsm_term64(pc.unsafe_load(i * d + k), pa.unsafe_load(k * d + col), r)
                pa.unsafe_store(i * d + col, r / pc.unsafe_load(i * d + i))

    if tasks <= 1:
        _columns(0)
    else:
        host_parallelize(_columns, tasks)
    _ = len(c)  # read through its address above
    return inverse^


def metric_space_inverse(given: List[Float64], size: Int, features: Int) raises -> List[Float64]:
    """mahalanobis' VI from its covariance V (`given`, size x size, row by row), float64: V = C C^T, VI = A^T A with
    A = C^-1. For a run that weighs a pair with VI itself (spatial/distance_fn_entry.mojo). Once per fit; the rows of VI
    are split over the host's cores. Refuses as `metric_space_build` does."""
    if size != features:
        raise Error("ValueError: Mahalanobis dist: size of V does not match")
    var space = MetricSpace()
    space.size = size
    space.given = given.copy()
    var c = _factor(space, True)
    var a = _inverse_lower(c, size)
    var made = List[Float64](length=size * size, fill=0.0)
    var pa = StepWords[DType.float64](a.unsafe_ptr())
    var pm = StepWords[DType.float64](made.unsafe_ptr())
    var tasks = max(host_predict_task_count_work(size, size * size * size // 3), 1)
    var chunk = host_predict_chunk(size, tasks)

    def _rows(t: Int) {imm pa, imm pm, imm size, imm chunk}:
        for i in range(t * chunk, min(t * chunk + chunk, size)):  # small-loop(this task's rows of the metric's matrix)
            for j in range(size):  # small-loop(one row of it)
                var total = 0.0
                for k in range(max(i, j), size):  # small-loop(the rows of A with both columns)
                    total = trsm_term64(-pa.load(k * size + i), pa.load(k * size + j), total)
                pm.store(i * size + j, total)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = len(a)  # read through its words above
    return made^


def _narrow(values: List[Float64], what: String) raises -> List[Float32]:
    """The map's words in float32, a value float32 cannot hold refused."""
    var words = List[Float32](capacity=len(values))
    for k in range(len(values)):  # small-loop(the map's words, once per fit)
        var v = ftz(Float32(values[k]))
        if not isfinite(v):
            raise Error("ValueError: metric_params[" + what + "] weighs a feature by " + String(values[k])
                + ", which float32 cannot hold")
        words.append(v)
    return words^


def metric_space_build(mut space: MetricSpace, p: Float64, features: Int, centre: Int) raises:
    """The map M of a state's metric_params (module note), for rows of `features` columns; `centre` the address of the
    row every row is moved from (the first fitted row). `p` minkowski's exponent. The refusals are scikit-learn's, in
    its words where it has them (_dist_metrics.pyx.tp :1123, :1448, :1639). Nothing for a state without metric_params.
    Once per fit and per import."""
    space.kind = MSPACE_OFF
    if space.form == MSPACE_FORM_NONE:
        return
    if space.form == MSPACE_FORM_MISSING_V:
        raise Error(String(MSPACE_TEXT_NO_V))
    if space.form == MSPACE_FORM_MISSING_VI:
        raise Error(String(MSPACE_TEXT_NO_VI))
    if space.size != features:
        if space.form == MSPACE_FORM_W:
            raise Error("ValueError: MinkowskiDistance: the size of w must match the number of features ("
                + String(features) + "). Currently len(w)=" + String(space.size) + ".")
        if space.form == MSPACE_FORM_V:
            raise Error("ValueError: SEuclidean dist: size of V does not match")
        raise Error("ValueError: Mahalanobis dist: size of V does not match")
    var d = features
    var kind = MSPACE_SCALE
    var wide = List[Float64](capacity=len(space.given))
    var what = String("'w'")
    if space.form == MSPACE_FORM_W:
        for i in range(d):  # small-loop(one factor a feature, once per fit)
            var w = space.given[i]
            wide.append(w if p == 1.0 or w == 0.0 else (sqrt(w) if p == 2.0 else identical_pow64(w, 1.0 / p)))
    elif space.form == MSPACE_FORM_V:
        what = String("'V'")
        for i in range(d):  # small-loop(one factor a feature, once per fit)
            wide.append(1.0 / sqrt(space.given[i]))
    elif space.form == MSPACE_FORM_COV:
        what = String("'V'")
        kind = MSPACE_LOWER
        var c = _factor(space, True)
        wide = _inverse_lower(c, d)
    else:
        what = String("'VI'")
        kind = MSPACE_UPPER
        var c = _factor(space, False)
        wide = List[Float64](length=d * d, fill=0.0)
        for i in range(d):  # small-loop(the metric's own matrix, once per fit)
            for j in range(i, d):  # small-loop(one row of C transposed)
                wide[i * d + j] = c[j * d + i]
    space.words = _narrow(wide, what)
    space.centre = List[Float32](capacity=d)
    var first = _F32P(unsafe_from_address=centre)
    for i in range(d):  # small-loop(one row's features, once per fit)
        space.centre.append(first[unsafe_offset=i])
    space.kind = kind


@always_inline
def metric_space_cell[o: MutOrigin, //, LINEAR: Bool](x: MutPointer[Float32, o], c: MutPointer[Float32, o],
                                                      m: MutPointer[Float32, o], row: Int, i: Int, d: Int,
                                                      lower: Bool) -> Float32:
    """Coordinate `i` of one moved row, M (x - c): THE ONE CELL of the host column and the device kernel. A factor a
    column (LINEAR False): (x_i - c_i) s_i. A triangular M: the sum over its nonzero entries of row i in ascending j,
    one pinned multiply-add each."""
    comptime if not LINEAR:
        return ftz(identical_mul(ftz(x[unsafe_offset=row * d + i] - c[unsafe_offset=i]), m[unsafe_offset=i]))
    var first = 0 if lower else i
    var last = i + 1 if lower else d
    var total = Float32(0.0)
    for j in range(first, last):  # driver-loop: over the entries of one row of the map
        total = ftz(identical_mul_add(ftz(x[unsafe_offset=row * d + j] - c[unsafe_offset=j]), m[unsafe_offset=i * d + j], total))
    return total


def _host_rows[LINEAR: Bool](x: Int, centre: Int, map_words: Int, dst: Int, rows: Int, d: Int, lower: Bool) -> Bool:
    var work = rows * d * ((d + 1) // 2 if LINEAR else 1)
    var tasks = max(host_predict_task_count_work(rows, work), 1)
    var chunk = host_predict_chunk(rows, tasks)
    var bad = List[Int32](length=tasks, fill=Int32(0))
    var px = _F32P(unsafe_from_address=x)
    var pc = _F32P(unsafe_from_address=centre)
    var pm = _F32P(unsafe_from_address=map_words)
    var po = _F32P(unsafe_from_address=dst)
    var pb = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))

    def _move(t: Int) {imm px, imm pc, imm pm, imm po, imm pb, imm rows, imm d, imm lower, imm chunk}:
        var finite = True
        for r in range(t * chunk, min(t * chunk + chunk, rows)):  # native data loop (this task's rows)
            for i in range(d):  # native data loop (one row's coordinates)
                var v = metric_space_cell[LINEAR](px, pc, pm, r, i, d, lower)
                finite = finite and isfinite(v)
                po.unsafe_store(r * d + i, v)
        if not finite:
            pb.unsafe_store(t, Int32(1))

    if tasks <= 1:
        _move(0)
    else:
        host_parallelize(_move, tasks)
    var overflowed = False
    for t in range(tasks):  # driver-loop: over the tasks' flags
        overflowed = overflowed or bad[t] != 0
    return overflowed


def metric_space_host(x: Int, centre: Int, map_words: Int, dst: Int, rows: Int, d: Int, kind: Int) raises -> Int:
    """The host column of the move: `rows` x `d` float32 rows at `x` into `dst`, the rows split over the host's cores.
    1 when a moved value is not finite (float32 overflowed), else 0."""
    metric_space_check(x, centre, map_words, dst, rows, d, kind)
    if rows == 0:
        return 0
    if kind == MSPACE_SCALE:
        return Int(_host_rows[False](x, centre, map_words, dst, rows, d, False))
    return Int(_host_rows[True](x, centre, map_words, dst, rows, d, kind == MSPACE_LOWER))


def metric_space_check(x: Int, centre: Int, map_words: Int, dst: Int, rows: Int, d: Int, kind: Int) raises:
    """The request's words, for both columns (an internal error, never a caller's)."""
    if kind < MSPACE_SCALE or kind > MSPACE_UPPER or rows < 0 or d < 1:
        raise Error("metric space: kind " + String(kind) + ", " + String(rows) + " rows of " + String(d) + " columns")
    if rows > 0 and (x == 0 or centre == 0 or map_words == 0 or dst == 0):
        raise Error("metric space: null buffer address")


def metric_space_overflow(status: Int) raises:
    """The refusal of a moved row float32 cannot hold (scikit-learn weighs in float64)."""
    if status != 0:
        raise Error("ValueError: X weighed by metric_params is outside float32's range: rescale X or the parameters")
