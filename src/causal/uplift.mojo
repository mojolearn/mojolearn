# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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

THE DEVICE COLUMN (lane cov-nf-c-gpu-causal, 2026-12-01): causal/device.mojo sorts on the device
(core/device_sort64.mojo, this order), places, scans and folds with the bodies of causal/bodies.mojo, which every
host loop here calls too: host bits unchanged.

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from std.memory import bitcast
from causal.common import F64P, mul, fixed_sum, fixed_prefix, tasks_for, ptr64, ptri, rows_where, canon_nan
from core.d64_words import dneg, dfrom_int
from causal.bodies import (
    w64, wu32, curve_place_row, curve_point, counts_row, perfect_uplift_value, perfect_qini_r, trapezoid, auc_score,
)


struct Curve(Movable):
    """The curve's points: x (number of rows targeted) and y (the curve's value), float64."""
    var x: List[Float64]
    var y: List[Float64]

    def __init__(out self, var x: List[Float64], var y: List[Float64]):
        self.x = x^
        self.y = y^


def curve(y: F64P, u: F64P, t: F64P, n: Int, qini: Bool) -> Curve:
    """The uplift (qini False) or Qini curve of the n rows (module docstring). The row steps are causal/bodies.mojo's,
    which the device column (causal/device.mojo `dev_curve`) runs too."""
    var keys = List[Float64](length=n, fill=0.0)
    var kw = w64(Int(keys.unsafe_ptr()))
    var uw = w64(Int(u))
    var yw = w64(Int(y))
    var tw = w64(Int(t))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def negate(unit: Int) {imm chunk, imm n, imm uw, imm kw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            kw[unsafe_offset=i] = dneg(uw[unsafe_offset=i])

    host_parallelize(negate, units)
    var order = host_sort_ids64(ptr64(keys), n)
    var ids = List[UInt32](length=n, fill=UInt32(0))
    var iw = wu32(Int(ids.unsafe_ptr()))
    var op = ptri(order)

    def narrow(unit: Int) {imm chunk, imm n, imm op, imm iw}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions (n < 2^32)
            iw[unsafe_offset=r] = UInt32(op[unsafe_offset=r])

    host_parallelize(narrow, units)
    var cols = List[Float64](length=4 * n, fill=0.0)  # treated flag, treated outcome, control outcome, last-of-run
    var cw = w64(Int(cols.unsafe_ptr()))

    def place(unit: Int) {imm chunk, imm n, imm iw, imm yw, imm tw, imm uw, imm cw}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            curve_place_row(r, n, iw, yw, tw, uw, cw)

    host_parallelize(place, units)
    var pre = List[Float64](length=3 * n, fill=0.0)
    var cp = ptr64(cols)
    var pp = ptr64(pre)
    for v in range(3):  # driver-loop: over the three prefix sums (each one fixed prefix of n words)
        fixed_prefix(cp.unsafe_offset(v * n), n, pp.unsafe_offset(v * n))
    var at = rows_where(cp.unsafe_offset(3 * n), n, 1.0)
    var m = len(at)
    var xs = List[Float64](length=m + 1, fill=0.0)
    var ys = List[Float64](length=m + 1, fill=0.0)
    var xw = w64(Int(xs.unsafe_ptr()))
    var yw2 = w64(Int(ys.unsafe_ptr()))
    var ap = ptri(at)
    var pw = w64(Int(pre.unsafe_ptr()))
    var units2 = tasks_for(m, m)
    var chunk2 = host_predict_chunk(m, units2)

    def point(unit: Int) {imm chunk2, imm m, imm n, imm ap, imm pw, imm xw, imm yw2, imm qini}:
        for q in range(unit * chunk2, min((unit + 1) * chunk2, m)):  # this task's points
            var r = ap[unsafe_offset=q]
            xw[unsafe_offset=q + 1] = dfrom_int(r + 1)
            yw2[unsafe_offset=q + 1] = curve_point(r, pw[unsafe_offset=r], pw[unsafe_offset=n + r], pw[unsafe_offset=2 * n + r], qini)

    host_parallelize(point, units2)
    _ = len(keys)
    _ = len(order)
    _ = len(ids)
    _ = len(cols)
    _ = len(pre)
    _ = len(at)
    return Curve(xs^, ys^)


def _counts(y: F64P, t: F64P, n: Int) -> Tuple[Float64, Float64, Float64, Float64, Float64]:
    """(control responders, treated non-responders, treated rows, treated outcome sum, control outcome sum): the
    folds of the five vectors of causal/bodies.mojo `counts_row` (the device's `dev_counts`)."""
    var cols = List[Float64](length=5 * n, fill=0.0)
    var cw = w64(Int(cols.unsafe_ptr()))
    var yw = w64(Int(y))
    var tw = w64(Int(t))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm yw, imm tw, imm cw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            counts_row(i, n, yw, tw, cw)

    host_parallelize(run, units)
    var cp = ptr64(cols)
    var tally = (fixed_sum(cp.unsafe_offset(n), n), fixed_sum(cp.unsafe_offset(2 * n), n), fixed_sum(cp, n), fixed_sum(cp.unsafe_offset(3 * n), n),
                 fixed_sum(cp.unsafe_offset(4 * n), n))
    _ = len(cols)
    return tally


def perfect_uplift(y: F64P, t: F64P, n: Int) -> Curve:
    """The perfect uplift curve of a binary outcome (module docstring)."""
    var c = _counts(y, t, n)
    var use_y = c[0] > c[1]
    var pu = List[Float64](length=n, fill=0.0)
    var pw = w64(Int(pu.unsafe_ptr()))
    var yw = w64(Int(y))
    var tw = w64(Int(t))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm yw, imm tw, imm pw, imm use_y}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            pw[unsafe_offset=i] = perfect_uplift_value(yw[unsafe_offset=i], tw[unsafe_offset=i], use_y)

    host_parallelize(run, units)
    var cv = curve(y, ptr64(pu), t, n, False)
    _ = len(pu)
    return cv^


def perfect_qini(y: F64P, t: F64P, n: Int, negative_effect: Bool) -> Curve:
    """The perfect Qini curve of a binary outcome (module docstring)."""
    var c = _counts(y, t, n)
    var r = bitcast[DType.float64](perfect_qini_r(n, bitcast[DType.uint64](c[2]), bitcast[DType.uint64](c[3]),
                                                  bitcast[DType.uint64](c[4])))
    var xs = List[Float64](length=3, fill=0.0)
    var ys = List[Float64](length=3, fill=0.0)
    xs[2] = bitcast[DType.float64](dfrom_int(n))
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

    var tw = w64(Int(tp))
    var xw = w64(Int(xp))
    var yw = w64(Int(yp))

    def run(unit: Int) {imm chunk, imm m, imm xw, imm yw, imm tw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m - 1)):  # this task's segments
            tw[unsafe_offset=i] = trapezoid(xw[unsafe_offset=i], xw[unsafe_offset=i + 1], yw[unsafe_offset=i], yw[unsafe_offset=i + 1])

    host_parallelize(run, units)
    var a = fixed_sum(tp, m - 1)
    _ = len(terms)
    return a


def _score(actual: Curve, perfect: Curve) -> Float64:
    var k = len(perfect.x) - 1
    return bitcast[DType.float64](auc_score(bitcast[DType.uint64](auc(actual)), bitcast[DType.uint64](auc(perfect)),
                                            bitcast[DType.uint64](perfect.x[k]), bitcast[DType.uint64](perfect.y[k])))


def uplift_auc(y: F64P, u: F64P, t: F64P, n: Int) -> Float64:
    """scikit-uplift's uplift_auc_score."""
    return _score(curve(y, u, t, n, False), perfect_uplift(y, t, n))


def qini_auc(y: F64P, u: F64P, t: F64P, n: Int, negative_effect: Bool) -> Float64:
    """scikit-uplift's qini_auc_score."""
    return _score(curve(y, u, t, n, True), perfect_qini(y, t, n, negative_effect))
