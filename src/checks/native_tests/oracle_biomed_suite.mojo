# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The biomedical additions against their pinned reference fixtures (lane NEW-BIOMED, 2026-12-06; suite module, no
`main`: checks/native_tests/oracle_biomed.mojo runs `run_checks`).

One file per public name under checks/oracle_fixtures/biomed/ (written once, offline, by tools/oracle/gen_biomed.py:
lifelines' CoxTimeVaryingFitter and add_covariate_to_timeline, neuroCombat, wfdb's compare_annotations /
correct_peaks / calc_rr / calc_mean_hr, the MIT-BIH expert annotations for the Pan-Tompkins detector,
scikit-survival's CoxnetSurvivalAnalysis for the path; the family's words are in the generator's docstring). Each
case runs the host column's core function the C entry calls (survival/cox_tv.mojo with survival/run.mojo
`run_host`, survival/cox_tv_long.mojo, combat/combat.mojo, ecg/qrs.mojo, survival/cox_path.mojo) and compares every
output slot. The files are independent units across the host cores (`check_cases`). RUN OWED: the generator.
"""
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from survival.common import F64P, I32P
from survival.cox import COX_EFRON, COX_BRESLOW
from survival.run import run_host
from std.math import nan
from survival.cox_tv import (
    CoxTvRoles, CoxTvOptions, CoxTvPlan, cox_tv_table, cox_tv_finish, cox_tv_eta_host, cox_tv_concordance_host,
    COX_TV_STEP_SIZE, COX_TV_PRECISION, COX_TV_R_PRECISION, COX_TV_MAX_STEPS, COX_TV_SOFT_BASE, COX_TV_MIN_STEP,
)
from survival.cox_tv_long import covariate_timeline
from survival.cox_path import CoxPathSpec, cox_path_host
from combat.combat_work import CombatSpec
from combat.combat import combat_fit, combat_transform
from ecg.qrs import pt_design, pt_detect_host, correct_peaks_host, compare_host, rr_host, mean_hr_host
from ecg.qrs_body import CMP_WORDS

#: One file per public name of the lane.
comptime BIOMED_ORACLE_FILES = 8


def _f64(values: List[Float32]) -> List[Float64]:
    var out = List[Float64](length=max(len(values), 1), fill=0.0)
    for i in range(len(values)):  # driver-loop: over one slot's words (a widening copy)
        out[i] = Float64(values[i])
    return out^


def _i32(values: List[Float64]) -> List[Int32]:
    var out = List[Int32](length=max(len(values), 1), fill=Int32(-1))
    for i in range(len(values)):  # driver-loop: over one slot's values (integral sample indices)
        out[i] = Int32(Int(values[i]))
    return out^


def _from_i32(values: List[Int32], count: Int) -> List[Float64]:
    var out = List[Float64](length=max(count, 1), fill=0.0)
    for i in range(count):  # driver-loop: over one output's words
        out[i] = Float64(Int(values[i]))
    return out^


def _same_default(c: OracleCase, word: String, ours: Float64) raises:
    """The fixture's record of a lifelines default (a missing word reads NaN and fails too)."""
    var theirs = c.real(word, nan[DType.float64]())
    require(theirs == ours, "lifelines' CoxTimeVaryingFitter " + word + " is " + String(theirs)
        + " in the fixture; the C form's is " + String(ours)
        + ": update survival/cox_tv.mojo (COX_TV_*) and core/schema/biomed.json, or regenerate the fixture")


def _cox_tv(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var cols = c.word("C", 0)
    var table = c.ins[0].words.copy()
    var roles = CoxTvRoles(c.word("START_COL", 0), c.word("STOP_COL", 1), c.word("EVENT_COL", 2),
                           c.word("ID_COL", -1), c.word("WEIGHTS_COL", -1), c.word("STRATA_COL", -1))
    # the reference's Newton settings as the generator read them from the installed lifelines: a fixture made by a
    # lifelines whose defaults differ from the C form's stops here, loudly, instead of passing on a tolerance
    _same_default(c, "REF_STEP_SIZE", COX_TV_STEP_SIZE)
    _same_default(c, "REF_PRECISION", COX_TV_PRECISION)
    _same_default(c, "REF_MAX_STEPS", Float64(COX_TV_MAX_STEPS))
    _same_default(c, "REF_SOFT_BASE", COX_TV_SOFT_BASE)
    _same_default(c, "REF_MIN_STEP", COX_TV_MIN_STEP)
    _same_default(c, "REF_RELATIVE_RULE", 1.0 if COX_TV_R_PRECISION > 0.0 else 0.0)
    var options = CoxTvOptions()
    options.ties = COX_BRESLOW if c.word("TIES", 0) == 1 else COX_EFRON
    options.penalizer = c.real("PENALIZER", 0.0)
    options.l1_ratio = c.real("L1_RATIO", 0.0)
    options.robust = c.word("ROBUST", 0) != 0
    var t = cox_tv_table(Int(table.unsafe_ptr()), n, cols, roles)
    var plan = CoxTvPlan(t^, options, List[Float64]())
    run_host(plan.address(), plan.count())
    var p = plan.table.p
    var params = List[Float64](length=max(p, 1), fill=0.0)
    for j in range(p):  # driver-loop: p coefficients
        params[j] = plan.beta[j] / plan.std[j]
    var eta = cox_tv_eta_host(plan.table, plan.mean, params)
    var fit = cox_tv_finish(plan, cox_tv_concordance_host(plan.table, eta))
    _ = len(table)
    var res = List[List[Float64]]()
    res.append(fit.summary.params.copy())
    res.append(fit.summary.se.copy())
    var ll: List[Float64] = [fit.loglik]
    res.append(ll^)
    if c.word("BASELINE", 0) != 0:
        var times = List[Float64](length=max(fit.n_times, 1), fill=0.0)
        var cum = List[Float64](length=max(fit.n_times, 1), fill=0.0)
        for u in range(fit.n_times):  # driver-loop: the baseline's event times (column 0)
            times[u] = fit.times[u]
            cum[u] = fit.cumulative[u * fit.k]
        res.append(times^)
        res.append(cum^)
    return res^


def _timeline(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var cols = c.word("C", 0)
    var m = c.word("M", 0)
    var q = c.word("Q", 0)
    var base = c.ins[0].wide.copy()
    var cid = c.ins[1].wide.copy()
    var ct = c.ins[2].wide.copy()
    var cv = c.ins[3].wide.copy()
    var tl = covariate_timeline(F64P(unsafe_from_address=Int(base.unsafe_ptr())), n, cols, c.word("ID_COL", 0),
                                c.word("START_COL", 0), c.word("STOP_COL", 0), c.word("EVENT_COL", 0),
                                F64P(unsafe_from_address=Int(cid.unsafe_ptr())),
                                F64P(unsafe_from_address=Int(ct.unsafe_ptr())),
                                F64P(unsafe_from_address=Int(cv.unsafe_ptr())), m, q, c.word("CUMSUM", 0) != 0,
                                c.real("DELAY", 0.0))
    _ = len(base)
    _ = len(cid)
    _ = len(ct)
    _ = len(cv)
    var res = List[List[Float64]]()
    var rows: List[Float64] = [Float64(tl.rows)]
    res.append(rows^)
    res.append(tl.base.copy())
    res.append(tl.covariates.copy())
    return res^


def _combat(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var cols = c.word("C", 0)
    var spec = CombatSpec()
    spec.batch_col = c.word("BATCH_COL", 0)
    for k in range(c.word("N_CAT", 0)):  # driver-loop: the categorical columns
        spec.categorical.append(c.word("CAT" + String(k), -1))
    for k in range(c.word("N_CONT", 0)):  # driver-loop: the continuous columns
        spec.continuous.append(c.word("CONT" + String(k), -1))
    spec.eb = c.word("EB", 1) != 0
    spec.parametric = c.word("PARAMETRIC", 1) != 0
    spec.mean_only = c.word("MEAN_ONLY", 0) != 0
    spec.has_ref = c.word("HAS_REF", 0) != 0
    spec.ref_label = c.real("REF", 0.0)
    var table = c.ins[0].words.copy()
    var model = combat_fit(Int(table.unsafe_ptr()), n, cols, spec, True)
    var d = model.d
    var out = List[Float32](length=max(n * d, 1), fill=Float32(0))
    combat_transform(model, spec, Int(table.unsafe_ptr()), n, cols, Int(out.unsafe_ptr()), True)
    var res = List[List[Float64]]()
    res.append(_f64(out))
    res.append(model.gamma_star.copy())
    res.append(model.delta_star.copy())
    res.append(model.var_pooled.copy())
    var held = c.word("HELD", 0)
    if held > 0:
        var ht = c.ins[1].words.copy()
        var hout = List[Float32](length=max(held * d, 1), fill=Float32(0))
        combat_transform(model, spec, Int(ht.unsafe_ptr()), held, cols, Int(hout.unsafe_ptr()), True)
        res.append(_f64(hout))
        _ = len(ht)
    _ = len(table)
    return res^


def _compare(c: OracleCase) raises -> List[List[Float64]]:
    var m = c.word("M", 0)
    var a = c.word("A", 0)
    var b = c.word("B", 0)
    var ref_i = _i32(c.ins[0].wide)
    var test = _i32(c.ins[1].wide)
    var matching = List[Int32](length=max(m * a, 1), fill=Int32(-1))
    var stats = List[List[Float64]]()
    var addresses = List[Int]()
    for j in range(CMP_WORDS):  # driver-loop: the statistics' buffers
        stats.append(List[Float64](length=max(m, 1), fill=0.0))
    for j in range(CMP_WORDS):  # driver-loop: their addresses (the lists no longer grow)
        addresses.append(Int(stats[j].unsafe_ptr()))
    compare_host(m, Int(ref_i.unsafe_ptr()), a, Int(test.unsafe_ptr()), b, c.word("WINDOW", 1),
                 Int(matching.unsafe_ptr()), addresses)
    var res = List[List[Float64]]()
    for j in range(6):  # driver-loop: tp, fp, fn, sensitivity, positive predictivity, false positive rate
        res.append(stats[j].copy())
    res.append(_from_i32(matching, m * a))
    _ = len(ref_i)
    _ = len(test)
    return res^


def _correct(c: OracleCase) raises -> List[List[Float64]]:
    var m = c.word("M", 0)
    var n = c.word("N", 0)
    var k = c.word("K", 0)
    var sig = c.ins[0].words.copy()
    var peaks = _i32(c.ins[1].wide)
    var out = List[Int32](length=max(m * k, 1), fill=Int32(-1))
    correct_peaks_host(Int(sig.unsafe_ptr()), m, n, Int(peaks.unsafe_ptr()), k, c.word("RADIUS", 1),
                       c.word("SMOOTH", 1), c.word("DIR", 3), Int(out.unsafe_ptr()))
    _ = len(sig)
    _ = len(peaks)
    var res = List[List[Float64]]()
    res.append(_from_i32(out, m * k))
    return res^


def _rr(c: OracleCase) raises -> List[List[Float64]]:
    var m = c.word("M", 0)
    var k = c.word("K", 0)
    var seconds = c.word("UNITS", 0) == 1
    var fs = c.real("FS", 0.0)
    var lo = c.real("MIN_RR", -1.0)
    var hi = c.real("MAX_RR", -1.0)
    var beats = _i32(c.ins[0].wide)
    var rr = List[Float64](length=max(m * k, 1), fill=0.0)
    var counts = List[Int32](length=max(m, 1), fill=Int32(0))
    # the C form's stand-ins: MIN_RR -1 and MAX_RR -1 are None (ecg/ecg_entry.mojo: min_rr >= 0, max_rr > 0 given)
    rr_host(m, Int(beats.unsafe_ptr()), k, fs, seconds, lo, lo >= 0.0, hi, hi > 0.0, Int(rr.unsafe_ptr()),
            Int(counts.unsafe_ptr()))
    var hr = List[Float64](length=max(m, 1), fill=0.0)
    mean_hr_host(m, Int(rr.unsafe_ptr()), k, fs, seconds, 0.0, False, -1.0, False, Int(hr.unsafe_ptr()))
    _ = len(beats)
    _ = len(counts)
    var res = List[List[Float64]]()
    res.append(rr.copy())
    res.append(hr.copy())
    return res^


def _detect(c: OracleCase) raises -> List[List[Float64]]:
    var m = c.word("M", 1)
    var n = c.word("N", 0)
    var a = c.word("A", 0)
    var fs = c.real("FS", 360.0)
    var sig = c.ins[0].words.copy()
    var ref_i = _i32(c.ins[1].wide)
    var design = pt_design(fs, 5.0, 15.0, 3, n)
    var beats = List[Int32](length=max(m * n, 1), fill=Int32(-1))
    var counts = List[Int32](length=max(m, 1), fill=Int32(0))
    pt_detect_host(Int(sig.unsafe_ptr()), m, n, fs, design, Int(beats.unsafe_ptr()), Int(counts.unsafe_ptr()))
    # native-fix2 (2026-12-08): the detections are scored on the reference's own span. The generator leaves out the
    # expert beats within 0.5 s of either end (gen_biomed.py `gen_detect`: int(0.5 fs) < sample < N - int(0.5 fs)),
    # so a true beat the detector finds there had no reference to match and counted as a false positive (record
    # 119: 32 of 34, positive predictivity 0.941; 208: 25 of 26, 0.962). The same rule drops those detections.
    var lo = Int(0.5 * fs)
    var hi = n - Int(0.5 * fs)
    for i in range(m):  # driver-loop: the signals
        var kept = 0
        for j in range(n):  # driver-loop: the signal's detections (-1 ends them)
            var b = Int(beats[i * n + j])
            if b < 0:
                break
            if b > lo and b < hi:
                beats[i * n + kept] = Int32(b)
                kept += 1
        for j in range(kept, n):  # driver-loop: the dropped words
            if beats[i * n + j] < 0:
                break
            beats[i * n + j] = Int32(-1)
    var matching = List[Int32](length=max(m * a, 1), fill=Int32(-1))
    var stats = List[List[Float64]]()
    var addresses = List[Int]()
    for j in range(CMP_WORDS):  # driver-loop: the statistics' buffers
        stats.append(List[Float64](length=max(m, 1), fill=0.0))
    for j in range(CMP_WORDS):  # driver-loop: their addresses
        addresses.append(Int(stats[j].unsafe_ptr()))
    compare_host(m, Int(ref_i.unsafe_ptr()), a, Int(beats.unsafe_ptr()), n, c.word("WINDOW", 54),
                 Int(matching.unsafe_ptr()), addresses)
    _ = len(sig)
    _ = len(ref_i)
    _ = len(counts)
    # lane native-fix (2026-12-08): the beats and the matching named after compare_host reads / writes them by
    # address (their last named use was `Int(...unsafe_ptr())`: compare_host wrote freed storage, rc 139 at de88929710)
    _ = len(beats)
    _ = len(matching)
    var res = List[List[Float64]]()
    res.append(stats[3].copy())
    res.append(stats[4].copy())
    res.append(stats[6].copy())
    return res^


def _path(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var p = c.word("P", 0)
    var x = c.ins[0].wide.copy()
    var t = c.ins[1].wide.copy()
    var e = c.ins[2].wide.copy()
    var alphas = c.ins[3].wide.copy()
    var w = List[Float64](length=n, fill=1.0)
    var codes = List[Int32](length=n, fill=Int32(0))
    var entry = List[Float64](length=1, fill=0.0)
    var factor = List[Float64](length=p, fill=1.0)
    var spec = CoxPathSpec()
    spec.ties = COX_BRESLOW if c.word("TIES", 1) == 1 else COX_EFRON
    spec.l1_ratio = c.real("L1_RATIO", 0.5)
    spec.alpha_min_ratio = c.real("ALPHA_MIN_RATIO", -1.0)
    # the reference's grid length (its alphas_ may be shorter: the early stop)
    spec.n_alphas = c.word("N_ALPHAS", c.word("R", 1))
    # the reference's settings as the fixture records them (scikit-survival's tol, max_iter, normalize)
    spec.tol = c.real("TOL", 1.0e-7)
    spec.max_iter = c.word("MAX_ITER", 100000)
    spec.normalize = c.word("NORMALIZE", 0) != 0
    var given = cox_path_host(F64P(unsafe_from_address=Int(x.unsafe_ptr())), F64P(unsafe_from_address=Int(t.unsafe_ptr())),
                              F64P(unsafe_from_address=Int(e.unsafe_ptr())), F64P(unsafe_from_address=Int(w.unsafe_ptr())),
                              I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False, 1,
                              F64P(unsafe_from_address=Int(entry.unsafe_ptr())), False, n, p, factor, alphas, spec, True)
    var grid = cox_path_host(F64P(unsafe_from_address=Int(x.unsafe_ptr())), F64P(unsafe_from_address=Int(t.unsafe_ptr())),
                             F64P(unsafe_from_address=Int(e.unsafe_ptr())), F64P(unsafe_from_address=Int(w.unsafe_ptr())),
                             I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False, 1,
                             F64P(unsafe_from_address=Int(entry.unsafe_ptr())), False, n, p, factor, List[Float64](),
                             spec, True)
    _ = len(x)
    _ = len(t)
    _ = len(e)
    _ = len(w)
    _ = len(codes)
    _ = len(entry)
    # the paths as long as they ran (the early stop may end them before their capacity, as scikit-survival's alphas_)
    var res = List[List[Float64]]()
    res.append(_head(given.coef, given.r * p))
    res.append(_head(grid.alphas, grid.r))
    res.append(_head(given.dev_ratio, given.r))
    return res^


def _head(values: List[Float64], count: Int) -> List[Float64]:
    var kept = List[Float64](length=max(count, 1), fill=0.0)
    for i in range(count):  # driver-loop: over one output's words
        kept[i] = values[i]
    return kept^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "BIO_OP_COX_TV":
        return _cox_tv(c)
    if c.op == "BIO_OP_TIMELINE":
        return _timeline(c)
    if c.op == "BIO_OP_COMBAT":
        return _combat(c)
    if c.op == "BIO_OP_COMPARE":
        return _compare(c)
    if c.op == "BIO_OP_CORRECT":
        return _correct(c)
    if c.op == "BIO_OP_RR":
        return _rr(c)
    if c.op == "BIO_OP_DETECT":
        return _detect(c)
    if c.op == "BIO_OP_PATH":
        return _path(c)
    raise Error("unknown biomed operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # driver-loop: the case's output slots
        oracle_check_out(c, o, results[o])


def _biomed_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("biomed")
    var fx = oracle_read(paths[unit], "biomed")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def run_checks() raises:
    var n = len(oracle_index("biomed"))
    require(n == BIOMED_ORACLE_FILES, "src/checks/oracle_fixtures/biomed/INDEX lists " + String(n) + " files, expected "
            + String(BIOMED_ORACLE_FILES) + " (one per public name)")
    check_cases("biomed oracle", n, _biomed_file)
