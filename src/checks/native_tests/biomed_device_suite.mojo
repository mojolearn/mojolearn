# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The biomedical additions' GPU column equals their host column, word for word (lane NEW-BIOMED, 2026-12-06;
suite module, no `main`: checks/native_tests/biomed_device.mojo runs `run_checks` on a GPU build). The same bodies run
on both columns (ecg/qrs_body.mojo, combat/combat_body.mojo, survival/cox_tv.mojo, survival/cox_tv_diag.mojo, the
shared Cox step), so the beat indices, the harmonized features, the fitted ComBat words, the concordance, the path
survival and the Cox path's coefficients must be the same bits: the cross-vendor contract, checked on one device
against the host here, and across vendors by the release's verification.
"""
from std.math import exp
from checks.native_tests.testsuite_cases import require
from survival.common import F64P, I32P
from survival.cox import COX_BRESLOW
from survival.cox_tv import CoxTvTable, cox_tv_concordance_host
from survival.cox_tv_device import cox_tv_concordance_device, tv_path_device
from survival.cox_tv_diag import tv_path_bounds, tv_path_host
from survival.cox_path import CoxPathSpec, cox_path_host
from survival.cox_path_device import cox_path_device
from survival.cox_tv_entry import survival_tv_schoenfeld, survival_tv_ph_test, tv_ties, survival_tv_timeline
from survival.cox_tv_diag_device import cox_tv_diag_device
from survival.cox_tv_long_device import covariate_timeline_device
from combat.combat_work import CombatSpec
from combat.combat import combat_fit, combat_transform
from ecg.qrs import pt_design, pt_detect_host, correct_peaks_host, compare_host
from ecg.qrs_device import pt_detect_device, correct_peaks_device, compare_device
from ecg.qrs_body import CMP_WORDS, CP_COMPARE


def _p(values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def _ecg_lines(m: Int, n: Int) -> List[Float32]:
    """m lines of beats every 250 + 20 line samples (a different rhythm per line), Gaussian QRS of width 4."""
    var sig = List[Float32](length=m * n, fill=Float32(0))
    for line in range(m):  # small-loop(the fixture's lines)
        var period = 250 + 20 * line
        for t in range(n):
            var v = 0.0
            var p0 = 200
            while p0 < n:
                var d = Float64(t - p0) / 4.0
                if abs(d) < 10.0:
                    v += exp(-0.5 * d * d)
                p0 += period
            sig[line * n + t] = Float32(v)
    return sig^


def check_ecg_columns() raises:
    var m = 4
    var n = 360 * 10
    var sig = _ecg_lines(m, n)
    var design = pt_design(360.0, 5.0, 15.0, 3, n)
    var hb = List[Int32](length=m * n, fill=Int32(-1))
    var hc = List[Int32](length=m, fill=Int32(0))
    var db = List[Int32](length=m * n, fill=Int32(-1))
    var dc = List[Int32](length=m, fill=Int32(0))
    pt_detect_host(Int(sig.unsafe_ptr()), m, n, 360.0, design, Int(hb.unsafe_ptr()), Int(hc.unsafe_ptr()))
    pt_detect_device(Int(sig.unsafe_ptr()), m, n, 360.0, design, Int(db.unsafe_ptr()), Int(dc.unsafe_ptr()))
    for line in range(m):  # small-loop(the lines)
        require(hc[line] == dc[line], "line " + String(line) + ": the device found " + String(dc[line])
                + " beats, the host " + String(hc[line]))
    for i in range(m * n):  # small-loop(every index word)
        require(hb[i] == db[i], "beat word " + String(i) + " differs between the columns")
    # correct_peaks and compare_annotations on both columns: the detected beats moved 5 samples off, corrected back
    # ('compare'), then matched against the detections
    var k = 0
    for line in range(m):  # small-loop(the lines' beat counts)
        k = max(k, Int(hc[line]))
    var guess = List[Int32](length=max(m * k, 1), fill=Int32(-1))
    for line in range(m):  # small-loop(the lines)
        for q in range(Int(hc[line])):
            guess[line * k + q] = hb[line * n + q] - Int32(5) if hb[line * n + q] >= 5 else hb[line * n + q]
    var hcp = List[Int32](length=max(m * k, 1), fill=Int32(-1))
    var dcp = List[Int32](length=max(m * k, 1), fill=Int32(-1))
    correct_peaks_host(Int(sig.unsafe_ptr()), m, n, Int(guess.unsafe_ptr()), k, 20, 50, CP_COMPARE,
                       Int(hcp.unsafe_ptr()))
    correct_peaks_device(Int(sig.unsafe_ptr()), m, n, Int(guess.unsafe_ptr()), k, 20, 50, CP_COMPARE,
                         Int(dcp.unsafe_ptr()))
    for i in range(m * k):  # small-loop(every corrected index)
        require(hcp[i] == dcp[i], "corrected peak word " + String(i) + " differs between the columns")
    var hm = List[Int32](length=max(m * k, 1), fill=Int32(-1))
    var dm = List[Int32](length=max(m * k, 1), fill=Int32(-1))
    var hs = List[List[Float64]]()
    var ds = List[List[Float64]]()
    var ha = List[Int]()
    var da = List[Int]()
    for j in range(CMP_WORDS):  # small-loop(the statistics' buffers)
        hs.append(List[Float64](length=m, fill=0.0))
        ds.append(List[Float64](length=m, fill=0.0))
    for j in range(CMP_WORDS):  # small-loop(their addresses)
        ha.append(Int(hs[j].unsafe_ptr()))
        da.append(Int(ds[j].unsafe_ptr()))
    compare_host(m, Int(hcp.unsafe_ptr()), k, Int(guess.unsafe_ptr()), k, 10, Int(hm.unsafe_ptr()), ha)
    compare_device(m, Int(hcp.unsafe_ptr()), k, Int(guess.unsafe_ptr()), k, 10, Int(dm.unsafe_ptr()), da)
    _ = sig^
    _ = guess^
    _ = hcp^
    for i in range(m * k):  # small-loop(every matching word)
        require(hm[i] == dm[i], "matching word " + String(i) + " differs between the columns")
    for j in range(CMP_WORDS):  # small-loop(the statistics)
        for line in range(m):
            var a = hs[j][line]
            var b = ds[j][line]
            require(a == b or (a != a and b != b), "statistic " + String(j) + " of line " + String(line)
                    + " differs between the columns")


def _combat_table() -> List[Float32]:
    var t = List[Float32](length=30 * 5, fill=Float32(0))
    for i in range(30):  # small-loop(three sites of ten subjects, an age covariate, three features)
        var site = i // 10
        t[i * 5] = Float32(site + 1)
        t[i * 5 + 1] = Float32(20 + (i * 7) % 50)
        for f in range(3):
            t[i * 5 + 2 + f] = Float32(0.03 * Float64(20 + (i * 7) % 50) + Float64(site) * (0.5 + 0.2 * Float64(f))
                                       + 0.1 * Float64((i * (f + 3)) % 7))
    return t^


def check_combat_columns() raises:
    var table = _combat_table()
    for form in range(5):  # small-loop(parametric, non-parametric, least squares; least squares and mean_only with
        # a reference site)
        var spec = CombatSpec()
        spec.batch_col = 0
        spec.continuous.append(1)
        spec.parametric = form != 1
        spec.eb = form != 2 and form != 3
        spec.mean_only = form == 4
        spec.has_ref = form >= 3
        spec.ref_label = 2.0
        var hm = combat_fit(Int(table.unsafe_ptr()), 30, 5, spec, True)
        var dm = combat_fit(Int(table.unsafe_ptr()), 30, 5, spec, False)
        for i in range(len(hm.scalars)):  # small-loop(the fitted scalars: iterations, the confounding diagnostic)
            require(hm.scalars[i] == dm.scalars[i], "ComBat form " + String(form) + ": scalar " + String(i)
                    + " differs")
        for i in range(len(hm.gamma_star)):  # small-loop(the fitted words)
            require(hm.gamma_star[i] == dm.gamma_star[i] and hm.delta_star[i] == dm.delta_star[i],
                    "ComBat form " + String(form) + ": gamma* / delta* word " + String(i) + " differs")
        var hout = List[Float32](length=90, fill=Float32(0))
        var dout = List[Float32](length=90, fill=Float32(0))
        combat_transform(hm, spec, Int(table.unsafe_ptr()), 30, 5, Int(hout.unsafe_ptr()), True)
        combat_transform(dm, spec, Int(table.unsafe_ptr()), 30, 5, Int(dout.unsafe_ptr()), False)
        for i in range(90):  # small-loop(the harmonized words)
            require(hout[i] == dout[i], "ComBat form " + String(form) + ": harmonized word " + String(i)
                    + " differs")
    _ = table^  # (audit lane cxb-checks, 2026-12-11) the last transform reads the table through its address


def check_survival_columns() raises:
    var t = CoxTvTable()
    t.n = 6
    t.p = 1
    t.start = [0.0, 0.0, 0.0, 4.0, 2.0, 0.0]
    t.stop = [5.0, 8.0, 3.0, 8.0, 6.0, 6.0]
    t.event = [1.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    t.x = [2.0, 1.0, 0.0, 3.0, 1.0, 2.0]
    var mean: List[Float64] = [0.0]
    var one: List[Float64] = [1.0]
    var host = cox_tv_concordance_host(t, t.x)
    var dev = cox_tv_concordance_device(t, mean, one)
    require(host == dev, "the start-stop concordance differs between the columns")
    var ids: List[Float64] = [1.0, 2.0, 2.0]
    var start: List[Float64] = [0.0, 0.0, 3.0]
    var stop: List[Float64] = [10.0, 3.0, 10.0]
    var x: List[Float64] = [1.0, 0.0, 1.0]
    var codes = List[Int32](length=3, fill=Int32(0))
    var params: List[Float64] = [0.5]
    var bt: List[Float64] = [2.0, 5.0, 9.0]
    var bh: List[Float64] = [0.1, 0.3, 0.45]
    var times: List[Float64] = [1.0, 5.0, 9.5]
    var hc = List[Float64](length=6, fill=0.0)
    var hs = List[Float64](length=6, fill=0.0)
    var dcum = List[Float64](length=6, fill=0.0)
    var dsur = List[Float64](length=6, fill=0.0)
    var bounds = tv_path_bounds(_p(ids), _p(start), 3)
    tv_path_host(bounds, _p(start), _p(stop), _p(x), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False,
                 _p(mean), _p(params), 1, _p(bt), _p(bh), 3, 1, _p(times), 3, _p(hc), _p(hs))
    tv_path_device(bounds, Int(start.unsafe_ptr()), Int(stop.unsafe_ptr()), Int(x.unsafe_ptr()),
                   Int(codes.unsafe_ptr()), False, 3, Int(mean.unsafe_ptr()), Int(params.unsafe_ptr()), 1,
                   Int(bt.unsafe_ptr()), Int(bh.unsafe_ptr()), 3, 1, Int(times.unsafe_ptr()), 3,
                   Int(dcum.unsafe_ptr()), Int(dsur.unsafe_ptr()))
    _ = ids^
    _ = start^
    _ = stop^
    _ = x^
    _ = codes^
    _ = mean^
    _ = params^
    _ = bt^
    _ = bh^
    _ = times^
    for i in range(6):  # small-loop(the subjects x times words)
        require(hc[i] == dcum[i] and hs[i] == dsur[i], "path survival word " + String(i) + " differs")


def check_path_columns() raises:
    var n = 30
    var p = 2
    var x = List[Float64](length=n * p, fill=0.0)
    var tt = List[Float64](length=n, fill=0.0)
    var e = List[Float64](length=n, fill=1.0)
    for i in range(n):  # small-loop(the fixture's rows)
        x[i * p] = Float64(i % 5) - 2.0
        x[i * p + 1] = Float64((i * 7) % 11) / 5.0
        tt[i] = 1.0 + Float64((i * 13) % 17)
    var w = List[Float64](length=n, fill=1.0)
    var codes = List[Int32](length=n, fill=Int32(0))
    var entry = List[Float64](length=1, fill=0.0)
    var factor = List[Float64](length=p, fill=1.0)
    var spec = CoxPathSpec()
    spec.n_alphas = 4
    spec.ties = COX_BRESLOW
    for form in range(2):  # small-loop(normalize False, then True: the uploaded scale is the device's divisor)
        spec.normalize = form == 1
        var hp = cox_path_host(_p(x), _p(tt), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False,
                               1, _p(entry), False, n, p, factor, List[Float64](), spec, True)
        var dp = cox_path_device(Int(x.unsafe_ptr()), Int(tt.unsafe_ptr()), Int(e.unsafe_ptr()), Int(w.unsafe_ptr()),
                                 Int(codes.unsafe_ptr()), False, 1, Int(entry.unsafe_ptr()), False, n, p, factor,
                                 List[Float64](), spec, True)
        require(hp.r == dp.r, "the path lengths differ")
        for i in range(hp.r * p):  # small-loop(the path's words)
            require(hp.coef[i] == dp.coef[i], "path coefficient word " + String(i) + " differs between the columns")
        for i in range(hp.r):  # small-loop(the path's alphas)
            require(hp.alphas[i] == dp.alphas[i] and hp.dev_ratio[i] == dp.dev_ratio[i]
                    and hp.n_nonzero[i] == dp.n_nonzero[i], "path alpha " + String(i) + " differs between the columns")
    # (audit lane cxb-checks, 2026-12-11) the last device path reads these through their addresses: named after it
    _ = x^
    _ = tt^
    _ = e^
    _ = w^
    _ = codes^
    _ = entry^


def _ip(values: List[Int]) -> MutPointer[Int, MutUntrackedOrigin]:
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))


def check_diag_columns() raises:
    """Lane gpu-gaps: the Schoenfeld residuals and every transform of the proportional-hazards test on the device
    (survival/cox_tv_diag_device.mojo) equal the host column's entry (survival/cox_tv_entry.mojo), word for word, on
    two strata with late entries and tied event times."""
    var n = 8
    var p = 2
    var x: List[Float64] = [2.0, 0.5, 1.0, -1.0, 0.0, 0.25, 3.0, 1.5, 1.0, 0.0, 2.0, -0.5, 0.5, 1.0, 1.5, 0.75]
    var start: List[Float64] = [0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 3.0, 0.0]
    var stop: List[Float64] = [5.0, 8.0, 3.0, 8.0, 6.0, 6.0, 7.0, 4.0]
    var event: List[Float64] = [1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    var labels: List[Float64] = [1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0, 2.0]
    var params: List[Float64] = [0.3, -0.2]
    var variance: List[Float64] = [0.5, 0.1, 0.1, 0.4]
    var mean: List[Float64] = [1.0, 0.5]
    var std: List[Float64] = [1.0, 0.8]
    var se: List[Float64] = [0.7, 0.6]
    var hres = List[Float64](length=n * p, fill=0.0)
    var hsc = List[Float64](length=n * p, fill=0.0)
    var hrows = List[Float64](length=n, fill=0.0)
    var htimes = List[Float64](length=n, fill=0.0)
    var dres = List[Float64](length=n * p, fill=0.0)
    var dsc = List[Float64](length=n * p, fill=0.0)
    var drows = List[Float64](length=n, fill=0.0)
    var dtimes = List[Float64](length=n, fill=0.0)
    var a = List[Int](length=14, fill=0)
    a[0] = Int(x.unsafe_ptr())
    a[1] = Int(start.unsafe_ptr())
    a[2] = Int(stop.unsafe_ptr())
    a[3] = Int(event.unsafe_ptr())
    a[5] = Int(labels.unsafe_ptr())
    a[6] = Int(params.unsafe_ptr())
    a[7] = Int(variance.unsafe_ptr())
    a[8] = Int(mean.unsafe_ptr())
    a[9] = Int(std.unsafe_ptr())
    a[10] = Int(hres.unsafe_ptr())
    a[11] = Int(hsc.unsafe_ptr())
    a[12] = Int(hrows.unsafe_ptr())
    a[13] = Int(htimes.unsafe_ptr())
    var q = List[Int](length=12, fill=0)
    q[0] = n
    q[1] = p
    var he = survival_tv_schoenfeld(_ip(a), _ip(q))
    var de = cox_tv_diag_device(a[0], a[1], a[2], a[3], 0, a[5], a[6], a[7], a[8], a[9], n, p, tv_ties(0), False, 0, 0,
                                Int(drows.unsafe_ptr()), Int(dtimes.unsafe_ptr()), Int(dres.unsafe_ptr()),
                                Int(dsc.unsafe_ptr()), 0, 0)
    require(he == de and he > 1, "the Schoenfeld event counts differ between the columns")
    for i in range(he * p):  # small-loop(the residuals' words)
        require(hres[i] == dres[i] and hsc[i] == dsc[i], "Schoenfeld residual word " + String(i) + " differs")
    for i in range(he):  # small-loop(the event rows)
        require(hrows[i] == drows[i] and htimes[i] == dtimes[i], "Schoenfeld event row " + String(i) + " differs")
    var hstat = List[Float64](length=p, fill=0.0)
    var hpv = List[Float64](length=p, fill=0.0)
    var dstat = List[Float64](length=p, fill=0.0)
    var dpv = List[Float64](length=p, fill=0.0)
    a[10] = Int(se.unsafe_ptr())
    a[11] = Int(hstat.unsafe_ptr())
    a[12] = Int(hpv.unsafe_ptr())
    for transform in range(4):  # small-loop(identity, log, rank, km)
        q[3] = transform
        survival_tv_ph_test(_ip(a), _ip(q))
        _ = cox_tv_diag_device(a[0], a[1], a[2], a[3], 0, a[5], a[6], a[7], a[8], a[9], n, p, tv_ties(0), True,
                               transform, Int(se.unsafe_ptr()), 0, 0, 0, 0, Int(dstat.unsafe_ptr()),
                               Int(dpv.unsafe_ptr()))
        for j in range(p):  # small-loop(covariates)
            require(hstat[j] == dstat[j] and hpv[j] == dpv[j], "PH test transform " + String(transform)
                    + " covariate " + String(j) + " differs between the columns")
    _ = len(x)
    _ = len(start)
    _ = len(stop)
    _ = len(event)
    _ = len(labels)
    _ = len(params)
    _ = len(variance)
    _ = len(mean)
    _ = len(std)
    _ = len(se)
    # lane w697: a[10..13] still held these addresses while the PH tests read `a` (a[13] is never replaced)
    _ = len(hres)
    _ = len(hsc)
    _ = len(hrows)
    _ = len(htimes)
    _ = len(a)
    _ = len(q)


def check_timeline_columns() raises:
    """Lane gpu-gaps: add_covariate_to_timeline on the device (survival/cox_tv_long_device.mojo) equals the host
    column's entry word for word, with and without cumulative sums (a redundant change, a change before entry, a
    late base row)."""
    var n = 3
    var c = 4
    var m = 5
    var qv = 1
    var cap = 20
    var base: List[Float64] = [1.0, 0.0, 10.0, 1.0, 2.0, 0.0, 5.0, 0.0, 2.0, 5.0, 8.0, 1.0]
    var cv_id: List[Float64] = [1.0, 1.0, 2.0, 2.0, 1.0]
    var cv_time: List[Float64] = [2.0, 6.0, 3.0, 7.0, 0.0]
    var cv_val: List[Float64] = [1.0, 2.0, 0.5, 0.5, 4.0]
    var hb = List[Float64](length=cap * c, fill=0.0)
    var hc = List[Float64](length=cap * qv, fill=0.0)
    var he = List[Float64](length=cap, fill=0.0)
    var db = List[Float64](length=cap * c, fill=0.0)
    var dc = List[Float64](length=cap * qv, fill=0.0)
    var de = List[Float64](length=cap, fill=0.0)
    var a = List[Int](length=14, fill=0)
    a[0] = Int(base.unsafe_ptr())
    a[1] = Int(cv_id.unsafe_ptr())
    a[2] = Int(cv_time.unsafe_ptr())
    a[3] = Int(cv_val.unsafe_ptr())
    a[4] = Int(hb.unsafe_ptr())
    a[5] = Int(hc.unsafe_ptr())
    a[6] = Int(he.unsafe_ptr())
    var q = List[Int](length=12, fill=0)
    q[0] = n
    q[1] = c
    q[2] = m
    q[3] = qv
    q[4] = 0
    q[5] = 1
    q[6] = 2
    q[7] = 3
    q[9] = 1
    q[10] = 1
    q[11] = cap
    var f = List[Float64](length=1, fill=0.0)
    for cumulative in range(2):  # small-loop(plain, then cumulative sums)
        q[8] = cumulative
        var hrows = survival_tv_timeline(_ip(a), _ip(q), _p(f))
        var drows = covariate_timeline_device(a[0], n, c, 0, 1, 2, 3, a[1], a[2], a[3], m, qv, cumulative != 0, 0.0,
                                              cap, Int(db.unsafe_ptr()), Int(dc.unsafe_ptr()), Int(de.unsafe_ptr()))
        require(hrows == drows and hrows > n, "the timeline interval counts differ between the columns")
        for i in range(hrows * c):  # small-loop(the base block's words)
            require(hb[i] == db[i], "timeline base word " + String(i) + " differs (cumulative "
                    + String(cumulative) + ")")
        for i in range(hrows * qv):  # small-loop(the covariate block's words; NaN before a first change)
            require(hc[i] == dc[i] or (hc[i] != hc[i] and dc[i] != dc[i]), "timeline covariate word " + String(i)
                    + " differs (cumulative " + String(cumulative) + ")")
        for i in range(hrows):  # small-loop(the interval numbers)
            require(he[i] == de[i], "timeline interval number " + String(i) + " differs")
    _ = len(base)
    _ = len(cv_id)
    _ = len(cv_time)
    _ = len(cv_val)
    _ = len(a)
    _ = len(q)
    _ = len(f)


def run_checks() raises:
    check_ecg_columns()
    check_combat_columns()
    check_survival_columns()
    check_path_columns()
    check_diag_columns()
    check_timeline_columns()
