# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE DRUG-DEVELOPMENT FAMILY'S LANES (lane nf-pharmadev, 2026-12-01; RECORD OWED: the next release record):
# mojolearn.pharmadev.nca, bioequivalence and drm. tools/identity_break.py executes this file in its own namespace after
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


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-pharmadev-nca", "fn-pharmadev-bioequivalence", "fn-pharmadev-drm")
