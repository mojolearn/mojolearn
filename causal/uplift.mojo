# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The uplift and Qini curves and their area scores (lane nf-causal, 2026-12-01): scikit-uplift's
`uplift_curve`, `qini_curve`, `perfect_uplift_curve`, `perfect_qini_curve`, `uplift_auc_score` and
`qini_auc_score` (sklift.metrics).

THE ORDER (pinned). The rows are ordered by uplift descending (the sort key is -uplift, ascending, ties by row:
core/host_sort64.mojo). A curve point is taken at the LAST row of every run of equal uplift (equality of the float64
words; -0.0 equals 0.0), so the points do not depend on the order inside a tie: scikit-uplift's thresholds
(`np.diff(uplift) != 0`, then the last index).

At the point after the first k rows (num_all = k), with num_t treated among them, num_c = k - num_t, y_t and y_c the
outcome sums of the treated and control rows among them (fixed prefix sums, causal/common.mojo):
  uplift curve  (y_t / num_t - y_c / num_c) k, a ratio with a zero denominator read as 0
  Qini curve    y_t - y_c num_t / num_c, the ratio with num_c = 0 read as 0
Both curves start at (0, 0) (scikit-uplift prepends it whenever the first point is not (0, 0), which is always).

PERFECT CURVES (binary outcome). perfect uplift: with cr the control responders and tn the treated non-responders,
the uplift curve of 2 (y == t) + (y if cr > tn else t). perfect Qini with negative_effect: the points (0, 0),
(sum_t y, sum_t y), (n, r); without: (0, 0), (r, r), (n, r); r = sum_t y - n_t sum_c y / n_c.

AREAS. The trapezoid rule (sklearn.metrics.auc): the fixed fold of (x_{i+1} - x_i) (y_i + y_{i+1}) / 2. A score is
(area - baseline) / (perfect area - baseline), the baseline the triangle under the line from (0, 0) to the perfect
curve's last point.

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from causal.common import F64P, mul, fixed_sum, fixed_prefix, tasks_for, ptr64, ptri, rows_where, canon_nan


struct Curve(Movable):
    """The curve's points: x (number of rows targeted) and y (the curve's value), float64."""
    var x: List[Float64]
    var y: List[Float64]

    def __init__(out self, var x: List[Float64], var y: List[Float64]):
        self.x = x^
        self.y = y^


def curve(y: F64P, u: F64P, t: F64P, n: Int, qini: Bool) -> Curve:
    """The uplift (qini False) or Qini curve of the n rows (module docstring)."""
    var keys = List[Float64](length=n, fill=0.0)
    var kp = ptr64(keys)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def negate(unit: Int) {imm chunk, imm n, imm u, imm kp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            kp[i] = -u[i]

    host_parallelize(negate, units)
    var order = host_sort_ids64(kp, n)
    var op = ptri(order)
    var tr = List[Float64](length=n, fill=0.0)
    var yt = List[Float64](length=n, fill=0.0)
    var yc = List[Float64](length=n, fill=0.0)
    var last = List[Float64](length=n, fill=0.0)
    var trp = ptr64(tr)
    var ytp = ptr64(yt)
    var ycp = ptr64(yc)
    var lp = ptr64(last)

    def place(unit: Int) {imm chunk, imm n, imm op, imm y, imm t, imm u, imm trp, imm ytp, imm ycp, imm lp}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var i = op[r]
            if t[i] == 1.0:
                trp[r] = 1.0
                ytp[r] = y[i]
            else:
                ycp[r] = y[i]
            lp[r] = 1.0 if (r == n - 1 or u[i] != u[op[r + 1]]) else 0.0

    host_parallelize(place, units)
    var cnt = List[Float64](length=n, fill=0.0)
    var sy1 = List[Float64](length=n, fill=0.0)
    var sy0 = List[Float64](length=n, fill=0.0)
    fixed_prefix(trp, n, ptr64(cnt))
    fixed_prefix(ytp, n, ptr64(sy1))
    fixed_prefix(ycp, n, ptr64(sy0))
    var at = rows_where(lp, n, 1.0)
    var m = len(at)
    var xs = List[Float64](length=m + 1, fill=0.0)
    var ys = List[Float64](length=m + 1, fill=0.0)
    var xp = ptr64(xs)
    var yp = ptr64(ys)
    var ap = ptri(at)
    var cp = ptr64(cnt)
    var s1p = ptr64(sy1)
    var s0p = ptr64(sy0)
    var units2 = tasks_for(m, m)
    var chunk2 = host_predict_chunk(m, units2)

    def point(unit: Int) {imm chunk2, imm m, imm ap, imm cp, imm s1p, imm s0p, imm xp, imm yp, imm qini}:
        for q in range(unit * chunk2, min((unit + 1) * chunk2, m)):  # this task's points
            var r = ap[q]
            var k = Float64(r + 1)
            var nt = cp[r]
            var nc = k - nt
            var value = Float64(0.0)
            if qini:
                var ratio = nt / nc if nc != 0.0 else 0.0
                value = s1p[r] - mul(s0p[r], ratio)
            else:
                var a = s1p[r] / nt if nt != 0.0 else 0.0
                var b = s0p[r] / nc if nc != 0.0 else 0.0
                value = mul(a - b, k)
            xp[q + 1] = k
            yp[q + 1] = value

    host_parallelize(point, units2)
    _ = len(keys)
    _ = len(order)
    _ = len(tr)
    _ = len(yt)
    _ = len(yc)
    _ = len(last)
    _ = len(cnt)
    _ = len(sy1)
    _ = len(sy0)
    _ = len(at)
    return Curve(xs^, ys^)


def _counts(y: F64P, t: F64P, n: Int) -> Tuple[Float64, Float64, Float64, Float64, Float64]:
    """(control responders, treated non-responders, treated rows, treated outcome sum, control outcome sum)."""
    var cr = List[Float64](length=n, fill=0.0)
    var tn = List[Float64](length=n, fill=0.0)
    var y1 = List[Float64](length=n, fill=0.0)
    var y0 = List[Float64](length=n, fill=0.0)
    var crp = ptr64(cr)
    var tnp = ptr64(tn)
    var y1p = ptr64(y1)
    var y0p = ptr64(y0)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm y, imm t, imm crp, imm tnp, imm y1p, imm y0p}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if t[i] == 1.0:
                y1p[i] = y[i]
                tnp[i] = 1.0 if y[i] == 0.0 else 0.0
            else:
                y0p[i] = y[i]
                crp[i] = 1.0 if y[i] == 1.0 else 0.0

    host_parallelize(run, units)
    var n1 = fixed_sum(t, n)
    var tally = (fixed_sum(crp, n), fixed_sum(tnp, n), n1, fixed_sum(y1p, n), fixed_sum(y0p, n))
    _ = len(cr)
    _ = len(tn)
    _ = len(y1)
    _ = len(y0)
    return tally


def perfect_uplift(y: F64P, t: F64P, n: Int) -> Curve:
    """The perfect uplift curve of a binary outcome (module docstring)."""
    var c = _counts(y, t, n)
    var use_y = c[0] > c[1]
    var pu = List[Float64](length=n, fill=0.0)
    var pp = ptr64(pu)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm y, imm t, imm pp, imm use_y}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var same = 2.0 if y[i] == t[i] else 0.0
            pp[i] = same + (y[i] if use_y else t[i])

    host_parallelize(run, units)
    var cv = curve(y, pp, t, n, False)
    _ = len(pu)
    return cv^


def perfect_qini(y: F64P, t: F64P, n: Int, negative_effect: Bool) -> Curve:
    """The perfect Qini curve of a binary outcome (module docstring)."""
    var c = _counts(y, t, n)
    var n1 = c[2]
    var n0 = Float64(n) - n1
    var r = c[3] - mul(n1, c[4]) / n0
    var xs = List[Float64](length=3, fill=0.0)
    var ys = List[Float64](length=3, fill=0.0)
    xs[2] = Float64(n)
    if negative_effect:
        xs[1] = c[3]
        ys[1] = c[3]
    else:
        xs[1] = r
        ys[1] = r
    ys[2] = r
    return Curve(xs^, ys^)


def auc(c: Curve) -> Float64:
    """The trapezoid area under the curve (module docstring)."""
    var m = len(c.x)
    if m < 2:
        return 0.0
    var terms = List[Float64](length=m - 1, fill=0.0)
    var tp = ptr64(terms)
    var xp = ptr64(c.x)
    var yp = ptr64(c.y)
    var units = tasks_for(m - 1, m)
    var chunk = host_predict_chunk(m - 1, units)

    def run(unit: Int) {imm chunk, imm m, imm xp, imm yp, imm tp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m - 1)):  # this task's segments
            tp[i] = mul(xp[i + 1] - xp[i], yp[i] + yp[i + 1]) / 2.0

    host_parallelize(run, units)
    var a = fixed_sum(tp, m - 1)
    _ = len(terms)
    return a


def _score(actual: Curve, perfect: Curve) -> Float64:
    var k = len(perfect.x) - 1
    var baseline = mul(perfect.x[k], perfect.y[k]) / 2.0
    return canon_nan((auc(actual) - baseline) / (auc(perfect) - baseline))


def uplift_auc(y: F64P, u: F64P, t: F64P, n: Int) -> Float64:
    """scikit-uplift's uplift_auc_score."""
    return _score(curve(y, u, t, n, False), perfect_uplift(y, t, n))


def qini_auc(y: F64P, u: F64P, t: F64P, n: Int, negative_effect: Bool) -> Float64:
    """scikit-uplift's qini_auc_score."""
    return _score(curve(y, u, t, n, True), perfect_qini(y, t, n, negative_effect))
