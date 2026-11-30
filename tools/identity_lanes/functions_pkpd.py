# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE PHARMACOMETRICS NUMERICS' LANES (lane pk-ode-1, 2026-11-29; RECORD OWED: the next release record):
# mojolearn.pharmacometrics.expm, expm_multiply and simulate (lane pkpd-unify-1: was mojolearn.pkpd; the lane ids
# keep the native family's name `pkpd`). tools/identity_break.py executes this file in its own namespace
# after functions.py (fragments load in id order), so the `_functions_*` helpers and `_hw` are defined.
#
# LIGHT, DEDICATED FIXTURES (AGENTS.md "Verification has light fixtures"): every input is generated here from the
# hashed stream `_hw` with a fixed seed; nothing is read from the harness fixture X. Each lane reaches each code path it
# exists for once, at the smallest size: a handful of matrices, two or three subjects of a few records. The device-
# agnostic contract of functions.py holds: no `device=`, `form="scalar"` (the functions read host inputs; there is no
# resident form). Fault arms: tools/identity_lanes/coverage_sabotage.tsv `coverage-pkpd-*`.


def _functions_pkpd_stack(n, b, scales, seed):
    """b matrices of order n: hashed-stream entries in (-1, 1), matrix i scaled by scales[i] (so the Pade degree
    and the squaring count differ across the stack)."""
    a = _hw((b, n, n), seed, -1.0, 1.0)
    for i in range(b):  # glue: the fixture's per-matrix scale
        a[i] *= np.float32(scales[i])
    return np.ascontiguousarray(a)


def _functions_pkpd_rate(n, seed):
    """An n-state rate matrix of a linear compartment system: nonnegative transfers off the diagonal (column j is
    compartment j's outflows), each column's total outflow plus an elimination on the diagonal."""
    k = _hw((n, n), seed, 0.05, 0.6)
    for j in range(n):  # glue: the diagonal of each column
        k[j, j] = 0.0
        k[j, j] = -(k[:, j].sum() + np.float32(0.1))
    return np.ascontiguousarray(k.astype(np.float32))


@lane("fn-pkpd-expm")
def _(ml, X, yc, yr, Xh=None):
    """pharmacometrics.expm: one stack of six 4 x 4 matrices whose norms reach the Pade degrees 3, 5, 7, 9 and 13 and the
    scaled branch; a 17 x 17 matrix (the largest order) and a 1 x 1 matrix."""
    stack = _functions_pkpd_stack(4, 6, (0.002, 0.04, 0.2, 0.5, 1.2, 9.0), "fn-pkpd-expm:stack")
    big = _functions_pkpd_stack(17, 1, (0.3,), "fn-pkpd-expm:big")[0]
    one = np.array([[0.75]], dtype=np.float32)
    return _functions_resident(ml, "pharmacometrics.expm", lambda p: dict(
        stack=_functions_d(ml.pharmacometrics.expm(p(stack))),
        big=_functions_d(ml.pharmacometrics.expm(p(big))),
        one=_functions_d(ml.pharmacometrics.expm(p(one)))), form="scalar")


@lane("fn-pkpd-expm-multiply")
def _(ml, X, yc, yr, Xh=None):
    """pharmacometrics.expm_multiply: a 5-state rate matrix on SciPy's grid (start, stop, num) without input, with an
    infusion input u, and a stack of two systems at a list of times."""
    k = _functions_pkpd_rate(5, "fn-pkpd-expm-multiply:k")
    x0 = _hw((5,), "fn-pkpd-expm-multiply:x0", 0.0, 10.0)
    u = _hw((5,), "fn-pkpd-expm-multiply:u", 0.0, 2.0)
    ks = np.ascontiguousarray(np.stack([k, _functions_pkpd_rate(5, "fn-pkpd-expm-multiply:k2")]))
    xs = np.ascontiguousarray(np.stack([x0, x0[::-1]]))
    t = np.array([0.0, 0.5, 3.0, 24.0], dtype=np.float32)
    return _functions_resident(ml, "pharmacometrics.expm_multiply", lambda p: dict(
        grid=_functions_d(ml.pharmacometrics.expm_multiply(p(k), p(x0), 0.0, 12.0, 7)),
        infusion=_functions_d(ml.pharmacometrics.expm_multiply(p(k), p(x0), 0.0, 12.0, 7, u=p(u))),
        stack=_functions_d(ml.pharmacometrics.expm_multiply(p(ks), p(xs), t=p(t)))), form="scalar")


def _functions_pkpd_records():
    """Three subjects of NONMEM-style records: a bolus with ADDL, an infusion, a reset and dose (EVID 4) and
    observations (subject 1); a steady-state bolus (SS 1) and a steady-state infusion longer than II (SS 2)
    (subject 2); a modelled-duration infusion (RATE -2) and a modelled-rate one (RATE -1) (subject 3)."""
    rows = [
        # id, time, amt, rate, ii, evid, cmt, ss, addl
        (1, 0.0, 100.0, 0.0, 12.0, 1, 1, 0, 2),
        (1, 1.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (1, 6.0, 50.0, 25.0, 0.0, 1, 1, 0, 0),
        (1, 7.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (1, 12.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (1, 30.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (1, 36.0, 80.0, 0.0, 0.0, 4, 1, 0, 0),
        (1, 40.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (2, 0.0, 100.0, 0.0, 8.0, 1, 1, 1, 0),
        (2, 2.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (2, 8.0, 40.0, 4.0, 6.0, 1, 1, 2, 1),
        (2, 10.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (2, 20.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (3, 0.0, 60.0, -2.0, 0.0, 1, 1, 0, 0),
        (3, 2.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
        (3, 5.0, 30.0, -1.0, 0.0, 1, 1, 0, 0),
        (3, 9.0, 0.0, 0.0, 0.0, 3, 1, 0, 0),
        (3, 10.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),
    ]
    cols = list(zip(*rows))  # glue: the fixture's columns
    i32 = lambda c: np.asarray(c, dtype=np.int32)  # noqa: E731
    f32 = lambda c: np.asarray(c, dtype=np.float32)  # noqa: E731
    return dict(id=i32(cols[0]), time=f32(cols[1]), amt=f32(cols[2]), rate=f32(cols[3]), ii=f32(cols[4]),
                evid=i32(cols[5]), cmt=i32(cols[6]), ss=i32(cols[7]), addl=i32(cols[8]))


def _functions_pkpd_sim(ml, p, rec, **kw):
    r = ml.pharmacometrics.simulate(p(rec["time"]), p(rec["amt"]), id=p(rec["id"]), evid=p(rec["evid"]), cmt=p(rec["cmt"]),
                         rate=p(rec["rate"]), ii=p(rec["ii"]), ss=p(rec["ss"]), addl=p(rec["addl"]), **kw)
    return _functions_d(r.amounts, r.subject_starts, r.nfev, r.njev, r.nlu, r.nsteps)


@lane("fn-pkpd-simulate-analytic")
def _(ml, X, yc, yr, Xh=None):
    """pharmacometrics.simulate, model='three_compartment': the three subjects' records on the IV route (bolus, ADDL,
    infusion, reset and dose, SS 1 bolus, SS 2 infusion longer than II, modelled duration and rate) with one
    parameter row per subject, and on the oral route with bioavailability and a lag time on the depot."""
    rec = _functions_pkpd_records()
    prm = np.ascontiguousarray(np.array([[2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 1.1],
                                         [1.5, 12.0, 2.0, 15.0, 0.6, 30.0, 0.9],
                                         [3.0, 8.0, 4.0, 25.0, 1.2, 50.0, 1.4]], dtype=np.float32))
    mr = np.array([10.0, 0.0, 0.0], dtype=np.float32)
    md = np.array([3.0, 0.0, 0.0], dtype=np.float32)
    oral = dict(rec)
    oral["ss"] = np.where(rec["ss"] == 2, 1, rec["ss"]).astype(np.int32)  # SS 2 with a lag is refused by name
    return _functions_resident(ml, "pharmacometrics.simulate", lambda p: dict(
        iv=_functions_pkpd_sim(ml, p, rec, model="three_compartment", params=p(prm), modeled_rate=p(mr),
                               modeled_duration=p(md)),
        oral=_functions_pkpd_sim(ml, p, oral, model="three_compartment", route="oral", params=p(prm),
                                 bioavailability=p(np.array([0.8, 1.0, 1.0, 1.0], dtype=np.float32)),
                                 lag=p(np.array([0.5, 0.0, 0.0, 0.0], dtype=np.float32)),
                                 modeled_rate=p(np.array([10.0, 0, 0, 0], dtype=np.float32)),
                                 modeled_duration=p(np.array([3.0, 0, 0, 0], dtype=np.float32)))), form="scalar")


@lane("fn-pkpd-simulate-expm")
def _(ml, X, yc, yr, Xh=None):
    """pharmacometrics.simulate, model='linear', method='expm': a depot, a transit chain of two written into the rate matrix,
    a central and a peripheral compartment (five states), the three subjects' records (the steady states by
    repeated intervals), one rate matrix per subject; and model='two_compartment_oral' (the estimator's name and
    parameters, its rate matrix built from them) on the same records."""
    rec = _functions_pkpd_records()
    ks = np.ascontiguousarray(np.stack([_functions_pkpd_rate(5, "fn-pkpd-simulate-expm:k%d" % i)
                                        for i in range(3)]))  # glue: the fixture's three subjects
    return _functions_resident(ml, "pharmacometrics.simulate", lambda p: dict(
        linear=_functions_pkpd_sim(ml, p, rec, rate_matrix=p(ks), method="expm",
                                   modeled_rate=p(np.full(5, 10.0, dtype=np.float32)),
                                   modeled_duration=p(np.full(5, 3.0, dtype=np.float32)),
                                   # lane fixtures-light-2, 2026-11-29: steady-state tolerances 1e-3 / 1e-6 (the
                                   # defaults 1e-6 / 1e-9 repeat intervals tens of times): the repeated intervals
                                   # from zero, the comparison and its convergence branch are reached as before,
                                   # and the squaring arms move every exponential of every interval
                                   ss_rtol=1e-3, ss_atol=1e-6),
        # lane pmx-gaps-1: the estimator's model names (one model set for both entry points): the two-compartment
        # oral model from its parameters (KA, CL, V1, Q, V2), one row per subject
        two_oral=_functions_pkpd_sim(ml, p, rec, model="two_compartment_oral",
                                     params=p(np.array([[1.2, 2.0, 10.0, 3.0, 30.0], [0.9, 1.5, 12.0, 2.0, 25.0],
                                                        [1.5, 3.0, 8.0, 4.0, 35.0]], dtype=np.float32)),
                                     modeled_rate=p(np.full(3, 10.0, dtype=np.float32)),
                                     modeled_duration=p(np.full(3, 3.0, dtype=np.float32)))), form="scalar")


def _functions_pkpd_mm_idr():
    """Four states: depot, central, a response, and the transit term's one compartment between them."""
    k = np.zeros((4, 4), dtype=np.float32)
    k[0, 0] = -1.0          # depot -> transit (the transit term moves it on)
    k[3, 0] = 1.0
    k[1, 1] = -0.05         # central linear elimination
    terms = [("transit", (3, 1, 1), (1.5,)),
             ("michaelis_menten", (1,), (4.0, 2.0, 10.0)),
             ("indirect_response", (2, 1, 1), (10.0, 5.0, 0.5, 0.8, 1.5, 1.0))]
    return np.ascontiguousarray(k), terms


@lane("fn-pkpd-simulate-rk45")
def _(ml, X, yc, yr, Xh=None):
    """pharmacometrics.simulate, method='RK45': a transit compartment, Michaelis-Menten elimination and an indirect
    response (type 1), the three subjects' records, the response starting at its baseline kin / kout; with dense
    output and with every observation a breakpoint."""
    rec = _functions_pkpd_records()
    k, terms = _functions_pkpd_mm_idr()
    x0 = np.array([0.0, 0.0, 10.0, 0.0], dtype=np.float32)
    # lane fixtures-light-2, 2026-11-29: steady-state tolerances 1e-3 / 1e-6 (were the defaults 1e-6 / 1e-9): the
    # repeated intervals and their convergence branch are reached as before; the ode_safety arms move every step
    kw = dict(rate_matrix=k, terms=terms, initial=x0, rtol=1e-4, atol=1e-6, ss_rtol=1e-3, ss_atol=1e-6,
              modeled_rate=np.full(4, 10.0, dtype=np.float32), modeled_duration=np.full(4, 3.0, dtype=np.float32))
    return _functions_resident(ml, "pharmacometrics.simulate", lambda p: dict(
        dense=_functions_pkpd_sim(ml, p, rec, method="RK45", **kw),
        stops=_functions_pkpd_sim(ml, p, rec, method="RK45", dense_output=False, **kw)), form="scalar")


@lane("fn-pkpd-simulate-bdf")
def _(ml, X, yc, yr, Xh=None):
    """pharmacometrics.simulate, method='BDF': target-mediated drug disposition (free drug, target, complex; fast binding,
    a stiff system) with target synthesis, the three subjects' records (steady states iterated)."""
    rec = _functions_pkpd_records()
    k = np.zeros((3, 3), dtype=np.float32)
    k[0, 0] = -0.1          # free drug elimination
    k[1, 1] = -0.2          # target degradation
    k[2, 2] = -0.05         # complex internalisation
    # smoke-fix-pharm, 2026-11-30: kon 5 (was 50). The solver's time is float32 and its smallest step is SciPy's
    # 10 * spacing(t) (pkpd/ode_bodies.mojo `_bdf_step`): 1.9e-5 h at t = 24, 3.8e-5 h at t = 36. kon 50 makes the
    # binding transient after each bolus about 1 / (kon (C + R)) = 2e-4 h, which order-1 BDF at rtol 1e-4 can only
    # follow with steps near 1e-5 h, below that floor: subject 1 was refused at its ADDL dose of t = 24 ("a step size
    # below the smallest representable step", L40S smoke of 1a2b017793). kon 5 keeps the system stiff (binding
    # about 5,000 times faster than elimination 0.1) with steps above the floor at every dose time of the records.
    terms = [("tmdd", (0, 1, 2), (5.0, 1.0)), ("zero_order", (1,), (2.0,))]
    x0 = np.array([0.0, 10.0, 0.0], dtype=np.float32)
    return _functions_resident(ml, "pharmacometrics.simulate", lambda p: dict(
        tmdd=_functions_pkpd_sim(ml, p, rec, rate_matrix=p(k), terms=terms, initial=p(x0), method="BDF",
                                 rtol=1e-4, atol=1e-7, modeled_rate=p(np.full(3, 10.0, dtype=np.float32)),
                                 modeled_duration=p(np.full(3, 3.0, dtype=np.float32)),
                                 # lane fixtures-light-2, 2026-11-29: 1e-3 / 1e-6 (were 1e-5 / 1e-7), as the
                                 # expm and RK45 lanes: fewer repeated stiff intervals, the same branches
                                 ss_rtol=1e-3, ss_atol=1e-6)), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-pkpd-expm", "fn-pkpd-expm-multiply", "fn-pkpd-simulate-analytic",
            "fn-pkpd-simulate-expm", "fn-pkpd-simulate-rk45", "fn-pkpd-simulate-bdf")
