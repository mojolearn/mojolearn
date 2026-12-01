# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE DRUG-DEVELOPMENT FAMILY'S LANES (lane nf-pharmadev, 2026-12-01; RECORD OWED: the next release record):
# mojolearn.pharmadev.nca, bioequivalence, drm and pbpk_simulate. tools/identity_break.py executes this file in its own namespace after
# functions.py (fragments load in id order: "functions" < "pharmadev"), so the `_functions_*` helpers and `_hw` are
# defined. Every helper here is prefixed `_pharmadev_` (the loader refuses a rebound name).
#
# LIGHT, DEDICATED FIXTURES (AGENTS.md "Verification has light fixtures"): literal profiles and the hashed stream
# `_hw` with fixed seeds; nothing is read from the harness fixture X and no input is formed with a transcendental
# (np.exp differs between hosts: the inputs must be the same bytes everywhere). Each lane reaches each code path it
# exists for once, at the smallest size: three subjects of a few samples. The device-agnostic contract of functions.py
# holds: no `device=`, `form="scalar"`. Fault arms: pharmadev/checks/sabotage/ (listed in pharmadev/REGISTRATION.md).


def _pharmadev_profiles():
    """Three subjects: a full oral profile (subject 1); a profile whose largest concentration occurs twice and with a
    missing sample (subject 2: the Tmax tie rule, NaN skipped); a profile with too few points after Tmax for a
    terminal slope (subject 3: lambda_z and every extrapolated quantity NaN)."""
    nan = np.float32("nan")
    t = np.array([0, 0.5, 1, 2, 4, 6, 8, 12, 24,
                  0, 1, 2, 3, 4, 8, 12, 16,
                  0, 1, 2, 4], dtype=np.float32)
    c = np.array([0, 3.2, 5.1, 6.0, 4.4, 3.1, 2.2, 1.1, 0.14,
                  0, 2.0, 4.0, 4.0, nan, 1.5, 0.6, 0.25,
                  0, 1.0, 0.5, 0], dtype=np.float32)
    ids = np.array([1] * 9 + [2] * 8 + [3] * 4, dtype=np.int64)
    return t, c, ids


@lane("fn-pharmadev-nca")
def _(ml, X, yc, yr, Xh=None):
    """pharmadev.nca: the three subjects with the default rules (lin up/log down, first Tmax, a dose per subject);
    linear trapezoids with the last Tmax and Tmax allowed in the terminal fit; lin-log on the intravascular route with
    an infusion duration (MRT corrected, Vss) and min_hl_points 4."""
    t, c, ids = _pharmadev_profiles()
    dose = np.array([100.0, 80.0, 20.0], dtype=np.float32)
    return _functions_resident(ml, "pharmadev.nca", lambda p: dict(
        default=_functions_d(ml.pharmadev.nca(p(c), p(t), subject=p(ids), dose=p(dose))),
        linear=_functions_d(ml.pharmadev.nca(p(c), p(t), subject=p(ids), dose=50.0, auc_method="linear",
                                             first_tmax=False, allow_tmax_in_half_life=True)),
        iv=_functions_d(ml.pharmadev.nca(p(c), p(t), subject=p(ids), dose=p(dose), route="intravascular",
                                         duration=0.5, auc_method="lin-log", min_hl_points=4))), form="scalar")


@lane("fn-pharmadev-bioequivalence")
def _(ml, X, yc, yr, Xh=None):
    """pharmadev.bioequivalence: eight subjects and two metrics (AUC- and Cmax-like) in the 2x2 crossover (both
    sequences), the paired design on the same rows, and a parallel design with a reference group of six."""
    test = _hw((8, 2), "fn-pharmadev-bioequivalence:test", 60.0, 140.0).astype(np.float64)
    ref = _hw((8, 2), "fn-pharmadev-bioequivalence:ref", 70.0, 130.0).astype(np.float64)
    seq = np.array([0, 1, 0, 1, 0, 1, 1, 0], dtype=np.int32)
    ref6 = np.ascontiguousarray(ref[:6])
    return _functions_resident(ml, "pharmadev.bioequivalence", lambda p: dict(
        crossover=_functions_d(ml.pharmadev.bioequivalence(p(test), p(ref), p(seq))),
        paired=_functions_d(ml.pharmadev.bioequivalence(p(test), p(ref), design="paired", alpha=0.025)),
        parallel=_functions_d(ml.pharmadev.bioequivalence(p(test), p(ref6), design="parallel", theta1=0.75))),
        form="scalar")


def _pharmadev_curves():
    """Four dose-response curves (literal responses: a decreasing and an increasing log-logistic curve, an Emax and
    a sigmoid Emax curve, each with a small fixed perturbation)."""
    d12 = np.array([0, 0.1, 0.3, 1, 3, 10, 30, 100, 0.3, 1, 3, 10, 30, 100, 300], dtype=np.float32)
    y12 = np.array([100.8, 97.92, 94.66, 79.35, 52.9, 22.93, 11.14, 6.09,
                    5.14, 8.32, 15.41, 25.7, 36.12, 43.33, 47.29], dtype=np.float32)
    id12 = np.array([1] * 8 + [2] * 7, dtype=np.int64)
    d3 = np.array([0, 0.5, 1, 2, 4, 8, 16], dtype=np.float32)
    y3 = np.array([1.08, 2.95, 4.363, 5.94, 7.707, 8.98, 9.939], dtype=np.float32)
    d4 = np.array([0, 1, 2, 4, 8, 16, 32], dtype=np.float32)
    y4 = np.array([0.16, 0.669, 2.819, 7.685, 14.462, 18.181, 19.623], dtype=np.float32)
    return d12, y12, id12, d3, y3, d4, y4


@lane("fn-pharmadev-drm")
def _(ml, X, yc, yr, Xh=None):
    """pharmadev.drm: LL.4 on two curves at once (the self-start, a decreasing and an increasing curve), LL.4 with
    weights, LL.5 on the first curve from a given start, emax and sigEmax on their own curves."""
    d12, y12, id12, d3, y3, d4, y4 = _pharmadev_curves()
    w = _hw((15,), "fn-pharmadev-drm:w", 0.5, 2.0)
    s5 = np.array([1.0, 5.0, 100.0, 3.0, 1.0], dtype=np.float32)
    return _functions_resident(ml, "pharmadev.drm", lambda p: dict(
        ll4=_functions_d(ml.pharmadev.drm(p(d12), p(y12), curveid=p(id12))),
        weighted=_functions_d(ml.pharmadev.drm(p(d12), p(y12), curveid=p(id12), weights=p(w))),
        ll5=_functions_d(ml.pharmadev.drm(p(d12[:8]), p(y12[:8]), fct="LL.5", start=p(s5))),
        emax=_functions_d(ml.pharmadev.drm(p(d3), p(y3), fct="emax")),
        sigemax=_functions_d(ml.pharmadev.drm(p(d4), p(y4), fct="sigEmax"))), form="scalar")


def _pharmadev_pbpk_records():
    """Three subjects: an intravenous bolus then a one-hour infusion into the venous blood (subject 1); an oral dose
    with two additional doses every 12 h (subject 2); an oral steady state (SS 1, every 12 h) (subject 3)."""
    rows = [
        # id, time, amt, rate, ii, evid, cmt, ss, addl
        (1, 0.0, 100.0, 0.0, 0.0, 1, 2, 0, 0),
        (1, 0.25, 0.0, 0.0, 0.0, 0, 2, 0, 0),
        (1, 2.0, 50.0, 50.0, 0.0, 1, 2, 0, 0),
        (1, 2.5, 0.0, 0.0, 0.0, 0, 2, 0, 0),
        (1, 8.0, 0.0, 0.0, 0.0, 0, 2, 0, 0),
        (2, 0.0, 200.0, 0.0, 12.0, 1, 1, 0, 2),
        (2, 1.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (2, 13.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (2, 30.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (3, 0.0, 200.0, 0.0, 12.0, 1, 1, 1, 0),
        (3, 3.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (3, 11.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
    ]
    cols = list(zip(*rows))  # glue: the fixture's columns
    i32 = lambda c: np.asarray(c, dtype=np.int32)  # noqa: E731
    f32 = lambda c: np.asarray(c, dtype=np.float32)  # noqa: E731
    return dict(id=np.asarray(cols[0], dtype=np.int64), time=f32(cols[1]), amt=f32(cols[2]), rate=f32(cols[3]),
                ii=f32(cols[4]), evid=i32(cols[5]), cmt=i32(cols[6]), ss=i32(cols[7]), addl=i32(cols[8]))


def _pharmadev_pbpk(ml, p, rec, **kw):
    r = ml.pharmadev.pbpk_simulate(p(rec["time"]), p(rec["amt"]), id=p(rec["id"]), evid=p(rec["evid"]),
                                   cmt=p(rec["cmt"]), rate=p(rec["rate"]), ii=p(rec["ii"]), ss=p(rec["ss"]),
                                   addl=p(rec["addl"]), **kw)
    return _functions_d(r)


@lane("fn-pharmadev-pbpk")
def _(ml, X, yc, yr, Xh=None):
    """pharmadev.pbpk_simulate: the three subjects with per-subject partition coefficients and clearances, a
    bioavailability and lag on the oral doses, by BDF with the saturable hepatic term; the linear model by the exact
    exponential (the steady state by repeated intervals); and the first subject alone over its first hours by RK45."""
    rec = _pharmadev_pbpk_records()
    kp = np.ascontiguousarray(_hw((3, 12), "fn-pharmadev-pbpk:kp", 0.5, 4.0))
    clint = np.array([20.0, 35.0, 10.0], dtype=np.float32)
    ss_tol = dict(ss_rtol=1e-3, ss_atol=1e-6)   # the repeated intervals and their convergence branch, few of them
    first = {k: v[:5] for k, v in rec.items()}
    return _functions_resident(ml, "pharmadev.pbpk_simulate", lambda p: dict(
        bdf=_pharmadev_pbpk(ml, p, rec, partition_coefficients=p(kp), hepatic_clint=p(clint), renal_clearance=3.0,
                            fraction_unbound=0.3, blood_to_plasma=0.9, bioavailability=0.7, lag=0.5, vmax=40.0,
                            km=2.0, rtol=1e-4, atol=1e-7, **ss_tol),
        expm=_pharmadev_pbpk(ml, p, rec, partition_coefficients=p(kp), hepatic_clint=p(clint), renal_clearance=3.0,
                             fraction_unbound=0.3, method="expm", **ss_tol),
        rk45=_pharmadev_pbpk(ml, p, first, partition_coefficients=p(kp[0]), hepatic_clint=20.0, method="RK45"))),
        form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-pharmadev-nca", "fn-pharmadev-bioequivalence", "fn-pharmadev-drm",
            "fn-pharmadev-pbpk")
