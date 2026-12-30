# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random survival forest's native checks (lane nf-portfolio-rsf, 2026-12-01). `run_checks()` runs them all; the
one entry is checks/native_tests/survx_rsf_check.mojo (cpu gpu; a module with `main()` cannot be imported, AGENTS.md part 6).
The forest fit needs the host builder's log-rank branch (survx/registration/rf_oracle_logrank.patch) on the CPU build.

CLOSED FORMS (worked in each check's comment; no external oracle):
  * the log-rank statistic of four events at times 1, 2 (left) and 3, 4 (right): observed minus expected
    0.5 + 2/3, variance 0.25 + 2/9, statistic 1.1666667 / sqrt(0.4722222) = 1.6977494.
  * a node whose rows share one code: zero variance, the split rejected (F2).
  * a leaf with one event at each of four times: H = (0, 1/4, 7/12, 13/12, 25/12), S = (1, 3/4, 1/2, 1/4, 0).
  * the grid and codes of five subjects (G1, G2), with a censoring before the first event time (slot 0).
  * the walk and the average over a hand-built two-tree forest (F5, F6), equality going left.
  * a fitted forest: survival in [0, 1] and non-increasing in time, the cumulative hazard non-decreasing, the risk
    the sum of the hazards; on the GPU build the host table's words equal the device's (grid, fit, predict).
"""
from std.memory import bitcast
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from ensemble.rsf_body import RsfLogRank, rsf_lr_step, rsf_lr_value, rsf_host_logrank_gain, rsf_leaf_curves, RF32
from ensemble.rsf_body import RSF_NO_SPLIT
from ensemble.rsf_grid import rsf_grid
from survx.rsf_words import (
    RSF_OP_GRID, RSF_OP_FIT, RSF_OP_PREDICT, GI_LEN, FI_LEN, FI_NODES, RSF_OUT_ALL,
)
from survx.rsf_run import rsf_fit_plan, rsf_fit_ints, rsf_fit_floats
from ensemble.rsf_host_native import rsf_native_operation as host_operation
from ensemble.rsf_native import rsf_native_operation as device_operation


def _near(got: Float32, want: Float64, tol: Float64, what: String) raises:
    require(abs(Float64(got) - want) <= tol, what + ": got " + String(got) + ", want " + String(want))


def check_logrank_closed_form() raises:
    """Slots 0..4 (ten classes), two cumulative bins: bin 0 the left child (events at slots 1, 2), bin 1 the node."""
    var counts = List[UInt32](length=20, fill=UInt32(0))
    # class 2s + 1 (an event at slot s): [left, node]
    counts[(2 * 1 + 1) * 2 + 0] = 1
    counts[(2 * 1 + 1) * 2 + 1] = 1
    counts[(2 * 2 + 1) * 2 + 0] = 1
    counts[(2 * 2 + 1) * 2 + 1] = 1
    counts[(2 * 3 + 1) * 2 + 1] = 1
    counts[(2 * 4 + 1) * 2 + 1] = 1
    _near(rsf_host_logrank_gain(counts, 0, 2, 10), 1.6977494, 1e-5, "log-rank statistic")


def check_logrank_pure_node() raises:
    """Every row censored at slot 2: no events, zero variance, the split rejected."""
    var a = RsfLogRank()
    var s = 3
    while s >= 0:
        rsf_lr_step(a, s, 2 if s == 2 else 0, 0, 5 if s == 2 else 0, 0)
        s -= 1
    require(rsf_lr_value(a) == RSF_NO_SPLIT, "pure node: split not rejected")


def check_leaf_curves() raises:
    """One event at each of slots 1..4 (shares 1/4): H and S as in the module docstring."""
    var p = List[Float32](length=10, fill=Float32(0))
    for s in range(1, 5):
        p[2 * s + 1] = Float32(0.25)
    var c = List[Float32](length=10, fill=Float32(-1))
    rsf_leaf_curves(RF32(unsafe_from_address=Int(p.unsafe_ptr())), RF32(unsafe_from_address=Int(c.unsafe_ptr())), 5)
    _ = p^
    var H: List[Float64] = [0.0, 0.25, 0.5833333333, 1.0833333333, 2.0833333333]
    var S: List[Float64] = [1.0, 0.75, 0.5, 0.25, 0.0]
    for j in range(5):
        _near(c[j], H[j], 1e-6, "Nelson-Aalen slot " + String(j))
        _near(c[5 + j], S[j], 1e-6, "Kaplan-Meier slot " + String(j))


def check_grid() raises:
    """times (3, 1, 2, 1, 5, 0.5), events (1, 1, 0, 1, 0, 0): the grid (1, 3); codes (5, 3, 2, 3, 4, 0)."""
    var t: List[Float32] = [3.0, 1.0, 2.0, 1.0, 5.0, 0.5]
    var e: List[Float32] = [1.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    var g = List[Float32](length=6, fill=Float32(-1))
    var codes = List[Int32](length=6, fill=Int32(-1))
    var T = rsf_grid(Int(t.unsafe_ptr()), Int(e.unsafe_ptr()), 6, Int(g.unsafe_ptr()), Int(codes.unsafe_ptr()))
    _ = e^
    _ = t^
    require(T == 2 and g[0] == Float32(1) and g[1] == Float32(3), "grid: T " + String(T))
    var want: List[Int32] = [5, 3, 2, 3, 4, 0]
    assert_same_words[DType.int32](codes, want, "grid codes")


def _predict_on[host: Bool](x: List[Float32], n: Int, d: Int, offsets: List[Int32], colid: List[Int32],
                            quesval: List[Float32], left: List[Int32], curves: List[Float32], n_trees: Int,
                            slots: Int, mut chf: List[Float32], mut surv: List[Float32], mut risk: List[Float32],
                            form: Int = 0) raises -> Int:
    var a: List[Int] = [Int(x.unsafe_ptr()), Int(offsets.unsafe_ptr()), Int(colid.unsafe_ptr()),
                        Int(quesval.unsafe_ptr()), Int(left.unsafe_ptr()), Int(curves.unsafe_ptr()),
                        Int(chf.unsafe_ptr()), Int(surv.unsafe_ptr()), Int(risk.unsafe_ptr())]
    # every output: the suite compares all three; `form` 1: `colid` holds the MISSING model's words
    var p: List[Int] = [n, d, n_trees, slots, len(colid), RSF_OUT_ALL, form]
    comptime if host:
        return host_operation(RSF_OP_PREDICT, a, p, List[Float64]())
    else:
        return device_operation(RSF_OP_PREDICT, a, p, List[Float64]())


def check_walk_and_average() raises:
    """Two stumps on feature 0 at 0.0 (slots 3: two event times). Tree 0: left H = (0, 1, 2), right (0, 0, 0);
    tree 1: left (0, 1, 1), right (0, 2, 2); survival words 1 everywhere. Row x0 = 0.0 goes left in both (equality):
    chf = ((1 + 1) / 2, (2 + 1) / 2) = (1, 1.5), risk 2.5; row x0 = 1 goes right: (1, 1), risk 2."""
    var offsets: List[Int32] = [0, 3, 6]
    var colid: List[Int32] = [0, 0, 0, 0, 0, 0]
    var quesval: List[Float32] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var left: List[Int32] = [1, -1, -1, 1, -1, -1]
    var curves = List[Float32](length=36, fill=Float32(1))
    var hz: List[Float32] = [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 2.0]
    for node in range(6):
        for j in range(3):
            curves[node * 6 + j] = hz[node * 3 + j]
    var x: List[Float32] = [0.0, 5.0, 1.0, 5.0]
    var chf = List[Float32](length=4, fill=Float32(-1))
    var surv = List[Float32](length=4, fill=Float32(-1))
    var risk = List[Float32](length=2, fill=Float32(-1))
    comptime if CPU_COLUMN_BUILD:
        _ = _predict_on[True](x, 2, 2, offsets, colid, quesval, left, curves, 2, 3, chf, surv, risk)
    else:
        _ = _predict_on[False](x, 2, 2, offsets, colid, quesval, left, curves, 2, 3, chf, surv, risk)
        var hchf = List[Float32](length=4, fill=Float32(-1))
        var hsurv = List[Float32](length=4, fill=Float32(-1))
        var hrisk = List[Float32](length=2, fill=Float32(-1))
        _ = _predict_on[True](x, 2, 2, offsets, colid, quesval, left, curves, 2, 3, hchf, hsurv, hrisk)
        assert_same_words[DType.float32](chf, hchf, "rsf predict chf: device vs host column")
        assert_same_words[DType.float32](risk, hrisk, "rsf predict risk: device vs host column")
    _near(chf[0], 1.0, 0.0, "row 0 chf at t1")
    _near(chf[1], 1.5, 0.0, "row 0 chf at t2")
    _near(risk[0], 2.5, 0.0, "row 0 risk")
    _near(chf[2], 1.0, 0.0, "row 1 chf at t1")
    _near(risk[1], 2.0, 0.0, "row 1 risk")
    _near(surv[0], 1.0, 0.0, "survival words")
    # a NaN in row 0: the plain columns answer 1 and write nothing; by the MISSING model's words (4 * column + side: tree
    # 0's root left, 0; tree 1's right, 1) the row reads (0, 1, 2) and (0, 2, 2): chf (1.5, 2), risk 3.5
    x[0] = bitcast[DType.float32](UInt32(0x7FC00000))
    var words: List[Int32] = [0, 0, 0, 1, 0, 0]
    risk[0] = Float32(-1)
    comptime if CPU_COLUMN_BUILD:
        require(_predict_on[True](x, 2, 2, offsets, colid, quesval, left, curves, 2, 3, chf, surv, risk) == 1, "a NaN is told")
        _near(risk[0], -1.0, 0.0, "nothing written for a NaN")
        _ = _predict_on[True](x, 2, 2, offsets, words, quesval, left, curves, 2, 3, chf, surv, risk, 1)
    else:
        require(_predict_on[False](x, 2, 2, offsets, colid, quesval, left, curves, 2, 3, chf, surv, risk) == 1, "a NaN is told")
        _near(risk[0], -1.0, 0.0, "nothing written for a NaN")
        _ = _predict_on[False](x, 2, 2, offsets, words, quesval, left, curves, 2, 3, chf, surv, risk, 1)
    _near(chf[0], 1.5, 0.0, "a NaN's chf at t1")
    _near(risk[0], 3.5, 0.0, "a NaN's risk")
    _near(risk[1], 2.0, 0.0, "the finite row beside it")


struct RsfFit(Movable):
    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var curves: List[Float32]
    var info: List[Float32]
    var rows: List[Int32]

    def __init__(out self, n_trees: Int, bound: Int, slots: Int):
        self.offsets = List[Int32](length=n_trees + 1, fill=Int32(-7))
        self.colid = List[Int32](length=n_trees * bound, fill=Int32(-7))
        self.quesval = List[Float32](length=n_trees * bound, fill=Float32(-7))
        self.left = List[Int32](length=n_trees * bound, fill=Int32(-7))
        self.curves = List[Float32](length=n_trees * bound * 2 * slots, fill=Float32(-7))
        self.info = List[Float32](length=FI_LEN, fill=Float32(-7))
        self.rows = List[Int32](length=n_trees * bound, fill=Int32(-7))


def _fit_on[host: Bool](x: List[Float32], codes: List[Int32], p: List[Int], f: List[Float64], mut r: RsfFit) raises:
    var a: List[Int] = [Int(x.unsafe_ptr()), Int(codes.unsafe_ptr()), Int(r.offsets.unsafe_ptr()),
                        Int(r.colid.unsafe_ptr()), Int(r.quesval.unsafe_ptr()), Int(r.left.unsafe_ptr()),
                        Int(r.curves.unsafe_ptr()), Int(r.info.unsafe_ptr()), Int(r.rows.unsafe_ptr())]
    comptime if host:
        _ = host_operation(RSF_OP_FIT, a, p, f)
    else:
        _ = device_operation(RSF_OP_FIT, a, p, f)


def check_fit_properties() raises:
    """60 subjects, 2 features: time 1 + (i mod 10), shorter for a larger first feature; a third censored. 3 trees."""
    var n = 60
    var d = 2
    var x = List[Float32](length=n * d, fill=Float32(0))
    var t = List[Float32](length=n, fill=Float32(0))
    var e = List[Float32](length=n, fill=Float32(0))
    for i in range(n):
        var f0 = Float32(i % 7) - Float32(3)
        x[i * d] = f0
        x[i * d + 1] = Float32((i * 5) % 11)
        t[i] = Float32(1 + (i % 10)) + (Float32(4) if f0 < Float32(0) else Float32(0))
        e[i] = Float32(0) if i % 3 == 0 else Float32(1)
    var g = List[Float32](length=n, fill=Float32(0))
    var codes = List[Int32](length=n, fill=Int32(0))
    var T = rsf_grid(Int(t.unsafe_ptr()), Int(e.unsafe_ptr()), n, Int(g.unsafe_ptr()), Int(codes.unsafe_ptr()))
    _ = e^
    _ = g^
    _ = t^
    var n_trees = 3
    # the door's fit request (survx/rsf_run.mojo): max_depth 4, no leaf cap, 16 bins, min_samples_leaf 3,
    # min_samples_split 6, bootstrap, seed 7; every feature, every sample, no impurity floor
    var plan = rsf_fit_plan(n, d, T, n_trees, 4, 0, 16, 3, 6, True, 7, 1.0)
    var slots = plan.slots
    var bound = plan.bound
    var p = rsf_fit_ints(plan)
    var f = rsf_fit_floats(1.0, 1.0, 0.0)
    var r = RsfFit(n_trees, bound, slots)
    comptime if CPU_COLUMN_BUILD:
        _fit_on[True](x, codes, p, f, r)
    else:
        _fit_on[False](x, codes, p, f, r)
        var h = RsfFit(n_trees, bound, slots)
        _fit_on[True](x, codes, p, f, h)
        assert_same_words[DType.int32](r.offsets, h.offsets, "rsf fit offsets: device vs host column")
        assert_same_words[DType.int32](r.colid, h.colid, "rsf fit columns: device vs host column")
        assert_same_words[DType.float32](r.quesval, h.quesval, "rsf fit thresholds: device vs host column")
        assert_same_words[DType.float32](r.curves, h.curves, "rsf fit curves: device vs host column")
        assert_same_words[DType.int32](r.rows, h.rows, "rsf fit node rows: device vs host column")
    var nodes = Int(r.info[FI_NODES])
    require(nodes >= n_trees and Int(r.offsets[n_trees]) == nodes, "rsf fit: node count " + String(nodes))
    for t in range(n_trees):
        var lo = Int(r.offsets[t])
        require(Int(r.rows[lo]) == n, "rsf fit: a root's rows")  # (the bootstrap draws n of n, counted with repeats)
        for k in range(lo, Int(r.offsets[t + 1])):
            if r.left[k] >= Int32(0):
                var child = lo + Int(r.left[k])
                require(r.rows[k] == r.rows[child] + r.rows[child + 1], "rsf fit: a node's rows are its children's")
    var chf = List[Float32](length=n * T, fill=Float32(-1))
    var surv = List[Float32](length=n * T, fill=Float32(-1))
    var risk = List[Float32](length=n, fill=Float32(-1))
    var colid = List[Int32](length=nodes, fill=Int32(0))
    var quesval = List[Float32](length=nodes, fill=Float32(0))
    var left = List[Int32](length=nodes, fill=Int32(0))
    var curves = List[Float32](length=nodes * 2 * slots, fill=Float32(0))
    for k in range(nodes):
        colid[k] = r.colid[k]
        quesval[k] = r.quesval[k]
        left[k] = r.left[k]
    for k in range(nodes * 2 * slots):
        curves[k] = r.curves[k]
    comptime if CPU_COLUMN_BUILD:
        _ = _predict_on[True](x, n, d, r.offsets, colid, quesval, left, curves, n_trees, slots, chf, surv, risk)
    else:
        _ = _predict_on[False](x, n, d, r.offsets, colid, quesval, left, curves, n_trees, slots, chf, surv, risk)
    for i in range(n):
        var total = Float64(0)
        for j in range(T):
            var s = surv[i * T + j]
            require(s >= Float32(0) and s <= Float32(1), "survival outside [0, 1]")
            if j > 0:
                require(s <= surv[i * T + j - 1], "survival increases")
                require(chf[i * T + j] >= chf[i * T + j - 1], "cumulative hazard decreases")
            total += Float64(chf[i * T + j])
        _near(risk[i], total, 1e-3 * (1.0 + total), "risk is the summed hazard")


def run_checks() raises:
    check_logrank_closed_form()
    check_logrank_pure_node()
    check_leaf_curves()
    check_grid()
    check_walk_and_average()
    check_fit_properties()
    print("survx rsf checks: PASS")
