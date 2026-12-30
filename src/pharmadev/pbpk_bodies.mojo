# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The flow-limited whole-body PBPK model of one subject (lane nf-pharmadev, 2026-12-01): a NATIVE parameterized
system built from the subject's physiology and drug parameters, integrated by the pharmacometrics family's dosing
engine (pkpd/engine.mojo `pk_subject_run`, CALLED, not copied: its BDF, RK45 or exact matrix-exponential propagator,
its NONMEM-style records, steady state, lag and bioavailability). This file only writes the engine's parameter row
(the rate matrix and the saturable hepatic term) and reads the amounts back into concentrations. ONE body: the device
kernel (pharmadev/kernels.mojo, one thread per subject) and the host column (pharmadev/pharmadev_host_run.mojo) both
call `pb_subject`. Float32, every operation through the IDENTICAL seams (pkpd/bodies.mojo); no Float64 (Metal).

THE MODEL (amounts A, volumes V, tissue-to-plasma partition coefficients Kp, blood-to-plasma ratio BP; the blood
leaving tissue T carries C_T BP / Kp_T; states in pharmadev/codes.mojo order PB_*):
    gut lumen    dA/dt = -ka A_lumen                                    (the oral dose: CMT 1)
    venous       dA/dt = sum over T in {adipose, bone, brain, heart, kidney, muscle, skin, rest, liver}
                         Q_T C_T BP / Kp_T  -  Q_co C_ven              (the intravenous dose: CMT 2)
    lung         dA/dt = Q_co (C_ven - C_lung BP / Kp_lung)
    arterial     dA/dt = Q_co (C_lung BP / Kp_lung - C_art)
    tissue T     dA/dt = Q_T (C_art - C_T BP / Kp_T)                    (adipose, bone, brain, heart, muscle, skin,
                                                                         rest; kidney also - CLr C_kid / Kp_kid)
    gut, spleen  the same, draining into the liver (portal flow); the gut also receives ka A_lumen
    liver        dA/dt = Q_ha C_art + Q_gut C_gut BP / Kp_gut + Q_spl C_spl BP / Kp_spl
                         - (Q_ha + Q_gut + Q_spl) C_liv BP / Kp_liv - CLint fu C_liv / Kp_liv
                         [- Vmax Cu / (Km + Cu), Cu = fu C_liv / Kp_liv: the saturable term, pkpd's PK_TERM_MM]
Q_co is the sum of the eleven arterial outflows, so every outflow of the arterial blood returns to the venous blood
and the mass balance holds by construction. The renal clearance acts on the plasma concentration in equilibrium with
the kidney (C_kid / Kp_kid), the hepatic intrinsic clearance on the unbound one (fu C_liv / Kp_liv, well stirred).

THE PINNED DECISIONS: the rate matrix's entries are formed in the fixed order of `pb_rate_matrix` (each a sum of at
most three products, added in code order); Q_co is folded over the flows ascending; the integrator's step control,
event handling and steady-state test are the pkpd engine's pinned ones (pkpd/ode_bodies.mojo, pkpd/engine.mojo).
"""
from pkpd.bodies import FPtr, IPtr, pk_a, pk_s, pk_m, pk_q, pk_finite
from pkpd.codes import PK_MMAX, PK_STAT_WORDS, PK_ERR_PARAMS, PK_OK
from pkpd.engine import PkOptions, pk_subject_run
from pharmadev.codes import (
    PB_LUMEN, PB_VEN, PB_ART, PB_LUNG, PB_ADIPOSE, PB_BONE, PB_BRAIN, PB_HEART, PB_KIDNEY, PB_MUSCLE, PB_SKIN,
    PB_LIVER, PB_GUT, PB_SPLEEN, PB_REST, PB_N, PB_V0, PB_NV, PB_Q0, PB_NQ, PB_KP0, PB_NKP, PB_BP, PB_FU, PB_CLINT,
    PB_CLR, PB_KA, PB_VMAX, PB_KM, PB_PHYS, PB_PRM, PB_CONC,
)


@always_inline
def _vol(phys: FPtr, pb: Int, state: Int) -> Float32:
    """The volume of a state PB_VEN .. PB_REST."""
    return phys[unsafe_offset=pb + PB_V0 + state - PB_VEN]


@always_inline
def _add(k: FPtr, kb: Int, i: Int, j: Int, v: Float32):
    """K[i, j] += v (column-major: column j holds compartment j's outflows)."""
    k[unsafe_offset=kb + i + j * PB_N] = pk_a(k[unsafe_offset=kb + i + j * PB_N], v)


@always_inline
def _drain(k: FPtr, kb: Int, phys: FPtr, pb: Int, state: Int, q: Float32, kp: Float32, into: Int, v_art: Float32):
    """Tissue `state` perfused at flow q from the arterial blood and drained into `into` (venous or liver)."""
    var r = pk_q(pk_m(q, phys[unsafe_offset=pb + PB_BP]), pk_m(kp, _vol(phys, pb, state)))   # Q BP / (Kp V)
    _add(k, kb, state, state, -r)
    _add(k, kb, into, state, r)
    _add(k, kb, state, PB_ART, pk_q(q, v_art))


def pb_phys_ok(phys: FPtr, pb: Int, mm: Bool) -> Bool:
    """Volumes, Kp and BP positive and finite; flows, clearances and ka finite and >= 0; fu in (0, 1]; with the
    saturable term, Vmax >= 0 and Km > 0."""
    for i in range(PB_NV):
        var v = phys[unsafe_offset=pb + PB_V0 + i]
        if not (v > Float32(0)) or not pk_finite(v):
            return False
    for i in range(PB_NKP):
        var v = phys[unsafe_offset=pb + PB_KP0 + i]
        if not (v > Float32(0)) or not pk_finite(v):
            return False
    for i in range(PB_NQ):
        var v = phys[unsafe_offset=pb + PB_Q0 + i]
        if not (v >= Float32(0)) or not pk_finite(v):
            return False
    var bp = phys[unsafe_offset=pb + PB_BP]
    var fu = phys[unsafe_offset=pb + PB_FU]
    if not (bp > Float32(0)) or not pk_finite(bp) or not (fu > Float32(0)) or not (fu <= Float32(1.0)):
        return False
    for w in range(PB_CLINT, PB_KA + 1):
        var v = phys[unsafe_offset=pb + w]
        if not (v >= Float32(0)) or not pk_finite(v):
            return False
    if mm:
        var vmax = phys[unsafe_offset=pb + PB_VMAX]
        var km = phys[unsafe_offset=pb + PB_KM]
        if not (vmax >= Float32(0)) or not pk_finite(vmax) or not (km > Float32(0)) or not pk_finite(km):
            return False
    return True


def pb_rate_matrix(phys: FPtr, pb: Int, mm: Bool, k: FPtr, kb: Int):
    """The engine's parameter row at k[kb ..]: the PB_N x PB_N rate matrix, then (with the saturable term) Vmax, Km
    and the volume V with C = A_liver / V the unbound concentration."""
    for i in range(PB_PRM):
        k[unsafe_offset=kb + i] = Float32(0)
    var v_ven = _vol(phys, pb, PB_VEN)
    var v_art = _vol(phys, pb, PB_ART)
    var bp = phys[unsafe_offset=pb + PB_BP]
    var fu = phys[unsafe_offset=pb + PB_FU]
    var qco = Float32(0)
    for i in range(PB_NQ):  # the cardiac output: every arterial outflow, ascending
        qco = pk_a(qco, phys[unsafe_offset=pb + PB_Q0 + i])
    # the flows (PB_Q0 order) and the Kp (PB_KP0 order) of each perfused tissue
    var q_gut = phys[unsafe_offset=pb + PB_Q0 + 7]
    var q_spl = phys[unsafe_offset=pb + PB_Q0 + 8]
    var q_ha = phys[unsafe_offset=pb + PB_Q0 + 9]
    # non-portal tissues into the venous blood
    _drain(k, kb, phys, pb, PB_ADIPOSE, phys[unsafe_offset=pb + PB_Q0 + 0], phys[unsafe_offset=pb + PB_KP0 + 1], PB_VEN, v_art)
    _drain(k, kb, phys, pb, PB_BONE, phys[unsafe_offset=pb + PB_Q0 + 1], phys[unsafe_offset=pb + PB_KP0 + 2], PB_VEN, v_art)
    _drain(k, kb, phys, pb, PB_BRAIN, phys[unsafe_offset=pb + PB_Q0 + 2], phys[unsafe_offset=pb + PB_KP0 + 3], PB_VEN, v_art)
    _drain(k, kb, phys, pb, PB_HEART, phys[unsafe_offset=pb + PB_Q0 + 3], phys[unsafe_offset=pb + PB_KP0 + 4], PB_VEN, v_art)
    _drain(k, kb, phys, pb, PB_KIDNEY, phys[unsafe_offset=pb + PB_Q0 + 4], phys[unsafe_offset=pb + PB_KP0 + 5], PB_VEN, v_art)
    _drain(k, kb, phys, pb, PB_MUSCLE, phys[unsafe_offset=pb + PB_Q0 + 5], phys[unsafe_offset=pb + PB_KP0 + 6], PB_VEN, v_art)
    _drain(k, kb, phys, pb, PB_SKIN, phys[unsafe_offset=pb + PB_Q0 + 6], phys[unsafe_offset=pb + PB_KP0 + 7], PB_VEN, v_art)
    _drain(k, kb, phys, pb, PB_REST, phys[unsafe_offset=pb + PB_Q0 + 10], phys[unsafe_offset=pb + PB_KP0 + 11], PB_VEN, v_art)
    # renal clearance on C_kid / Kp_kid
    var kp_kid = phys[unsafe_offset=pb + PB_KP0 + 5]
    _add(k, kb, PB_KIDNEY, PB_KIDNEY, -pk_q(phys[unsafe_offset=pb + PB_CLR], pk_m(kp_kid, _vol(phys, pb, PB_KIDNEY))))
    # the portal tissues into the liver; the gut also absorbs from the lumen
    _drain(k, kb, phys, pb, PB_GUT, q_gut, phys[unsafe_offset=pb + PB_KP0 + 9], PB_LIVER, v_art)
    _drain(k, kb, phys, pb, PB_SPLEEN, q_spl, phys[unsafe_offset=pb + PB_KP0 + 10], PB_LIVER, v_art)
    var ka = phys[unsafe_offset=pb + PB_KA]
    _add(k, kb, PB_LUMEN, PB_LUMEN, -ka)
    _add(k, kb, PB_GUT, PB_LUMEN, ka)
    # the liver: hepatic artery in, the total hepatic outflow to the venous blood, the intrinsic clearance
    var kp_liv = phys[unsafe_offset=pb + PB_KP0 + 8]
    var v_liv = _vol(phys, pb, PB_LIVER)
    var q_out = pk_a(pk_a(q_ha, q_gut), q_spl)
    var r_liv = pk_q(pk_m(q_out, bp), pk_m(kp_liv, v_liv))
    _add(k, kb, PB_LIVER, PB_LIVER, -r_liv)
    _add(k, kb, PB_VEN, PB_LIVER, r_liv)
    _add(k, kb, PB_LIVER, PB_ART, pk_q(q_ha, v_art))
    _add(k, kb, PB_LIVER, PB_LIVER, -pk_q(pk_m(phys[unsafe_offset=pb + PB_CLINT], fu), pk_m(kp_liv, v_liv)))
    # the lung between the venous and the arterial blood
    var r_lung = pk_q(pk_m(qco, bp), pk_m(phys[unsafe_offset=pb + PB_KP0 + 0], _vol(phys, pb, PB_LUNG)))
    _add(k, kb, PB_LUNG, PB_LUNG, -r_lung)
    _add(k, kb, PB_ART, PB_LUNG, r_lung)
    _add(k, kb, PB_LUNG, PB_VEN, pk_q(qco, v_ven))
    _add(k, kb, PB_VEN, PB_VEN, -pk_q(qco, v_ven))
    _add(k, kb, PB_ART, PB_ART, -pk_q(qco, v_art))
    if mm:
        k[unsafe_offset=kb + PB_N * PB_N] = phys[unsafe_offset=pb + PB_VMAX]
        k[unsafe_offset=kb + PB_N * PB_N + 1] = phys[unsafe_offset=pb + PB_KM]
        k[unsafe_offset=kb + PB_N * PB_N + 2] = pk_q(pk_m(kp_liv, v_liv), fu)


# ---------------------------------------------------------------- lane w1116: the row's derivative in a physiology word
# pbpk_simulate(sensitivity=...) runs the engine's tangent units (pkpd/codes.mojo THE TANGENT RUNS): each needs the
# derivative of `pb_rate_matrix`'s row with respect to ONE word of the subject's physiology row. Every entry of the row
# is a sum of terms a b / (c d), a / b or a, so the derivative is written term by term, in `pb_rate_matrix`'s order,
# with the two rules below; a word that a term does not read contributes an exact 0 to it. Reached only by a call
# that asks for sensitivities (the door, on the host, for both columns).
@always_inline
def _one(word: Int, j: Int) -> Float32:
    """d phys[j] / d phys[word]."""
    return Float32(1.0) if word == j else Float32(0.0)


@always_inline
def _dm(a: Float32, da: Float32, b: Float32, db: Float32) -> Float32:
    """d (a b) = da b + a db."""
    return pk_a(pk_m(da, b), pk_m(a, db))


@always_inline
def _dq(a: Float32, da: Float32, b: Float32, db: Float32) -> Float32:
    """d (a / b) = (da - (a / b) db) / b."""
    return pk_q(pk_s(da, pk_m(pk_q(a, b), db)), b)


@always_inline
def _drain_tangent(dk: FPtr, db: Int, phys: FPtr, pb: Int, word: Int, state: Int, qi: Int, kpi: Int, into: Int):
    """`_drain`'s three entries differentiated: r = Q BP / (Kp V) out of `state` (and into `into`), Q / V_art into it
    from the arterial blood; Q the flow word qi and Kp the partition word kpi of the physiology row."""
    var q = phys[unsafe_offset=pb + qi]
    var dq = _one(word, qi)
    var bp = phys[unsafe_offset=pb + PB_BP]
    var kp = phys[unsafe_offset=pb + kpi]
    var vi = PB_V0 + state - PB_VEN
    var v = phys[unsafe_offset=pb + vi]
    var v_art = _vol(phys, pb, PB_ART)
    var dr = _dq(pk_m(q, bp), _dm(q, dq, bp, _one(word, PB_BP)), pk_m(kp, v), _dm(kp, _one(word, kpi), v, _one(word, vi)))
    _add(dk, db, state, state, -dr)
    _add(dk, db, into, state, dr)
    _add(dk, db, state, PB_ART, _dq(q, dq, v_art, _one(word, PB_V0 + PB_ART - PB_VEN)))


def pb_rate_matrix_tangent(phys: FPtr, pb: Int, word: Int, mm: Bool, dk: FPtr, db: Int):
    """The derivative of `pb_rate_matrix`'s row (the PB_N x PB_N rate matrix, then with the saturable term Vmax, Km and
    the volume V = Kp_liv V_liv / fu) with respect to word `word` of the subject's physiology row (PB_V0 .. PB_KM; any
    other value, as -1: the zero row), PB_PRM words at dk[db ..]. Term by term in `pb_rate_matrix`'s order."""
    for i in range(PB_PRM):
        dk[unsafe_offset=db + i] = Float32(0)
    var v_ven = _vol(phys, pb, PB_VEN)
    var v_art = _vol(phys, pb, PB_ART)
    var dv_ven = _one(word, PB_V0)
    var dv_art = _one(word, PB_V0 + PB_ART - PB_VEN)
    var bp = phys[unsafe_offset=pb + PB_BP]
    var dbp = _one(word, PB_BP)
    var fu = phys[unsafe_offset=pb + PB_FU]
    var dfu = _one(word, PB_FU)
    var qco = Float32(0)
    for i in range(PB_NQ):  # the cardiac output: every arterial outflow, ascending
        qco = pk_a(qco, phys[unsafe_offset=pb + PB_Q0 + i])
    var dqco = Float32(1.0) if word >= PB_Q0 and word < PB_Q0 + PB_NQ else Float32(0.0)
    # non-portal tissues into the venous blood (the flow and partition words `pb_rate_matrix` reads for each)
    _drain_tangent(dk, db, phys, pb, word, PB_ADIPOSE, PB_Q0 + 0, PB_KP0 + 1, PB_VEN)
    _drain_tangent(dk, db, phys, pb, word, PB_BONE, PB_Q0 + 1, PB_KP0 + 2, PB_VEN)
    _drain_tangent(dk, db, phys, pb, word, PB_BRAIN, PB_Q0 + 2, PB_KP0 + 3, PB_VEN)
    _drain_tangent(dk, db, phys, pb, word, PB_HEART, PB_Q0 + 3, PB_KP0 + 4, PB_VEN)
    _drain_tangent(dk, db, phys, pb, word, PB_KIDNEY, PB_Q0 + 4, PB_KP0 + 5, PB_VEN)
    _drain_tangent(dk, db, phys, pb, word, PB_MUSCLE, PB_Q0 + 5, PB_KP0 + 6, PB_VEN)
    _drain_tangent(dk, db, phys, pb, word, PB_SKIN, PB_Q0 + 6, PB_KP0 + 7, PB_VEN)
    _drain_tangent(dk, db, phys, pb, word, PB_REST, PB_Q0 + 10, PB_KP0 + 11, PB_VEN)
    # renal clearance: -CLr / (Kp_kid V_kid)
    var kp_kid = phys[unsafe_offset=pb + PB_KP0 + 5]
    var v_kid = _vol(phys, pb, PB_KIDNEY)
    _add(dk, db, PB_KIDNEY, PB_KIDNEY,
         -_dq(phys[unsafe_offset=pb + PB_CLR], _one(word, PB_CLR), pk_m(kp_kid, v_kid),
              _dm(kp_kid, _one(word, PB_KP0 + 5), v_kid, _one(word, PB_V0 + PB_KIDNEY - PB_VEN))))
    # the portal tissues into the liver; the gut absorbs from the lumen at ka
    _drain_tangent(dk, db, phys, pb, word, PB_GUT, PB_Q0 + 7, PB_KP0 + 9, PB_LIVER)
    _drain_tangent(dk, db, phys, pb, word, PB_SPLEEN, PB_Q0 + 8, PB_KP0 + 10, PB_LIVER)
    var dka = _one(word, PB_KA)
    _add(dk, db, PB_LUMEN, PB_LUMEN, -dka)
    _add(dk, db, PB_GUT, PB_LUMEN, dka)
    # the liver: r_liv = (Q_ha + Q_gut + Q_spl) BP / (Kp_liv V_liv) out, Q_ha / V_art in, CLint fu / (Kp_liv V_liv) out
    var q_gut = phys[unsafe_offset=pb + PB_Q0 + 7]
    var q_spl = phys[unsafe_offset=pb + PB_Q0 + 8]
    var q_ha = phys[unsafe_offset=pb + PB_Q0 + 9]
    var dq_ha = _one(word, PB_Q0 + 9)
    var kp_liv = phys[unsafe_offset=pb + PB_KP0 + 8]
    var v_liv = _vol(phys, pb, PB_LIVER)
    var q_out = pk_a(pk_a(q_ha, q_gut), q_spl)
    var dq_out = pk_a(pk_a(dq_ha, _one(word, PB_Q0 + 7)), _one(word, PB_Q0 + 8))
    var den_liv = pk_m(kp_liv, v_liv)
    var dden_liv = _dm(kp_liv, _one(word, PB_KP0 + 8), v_liv, _one(word, PB_V0 + PB_LIVER - PB_VEN))
    var dr_liv = _dq(pk_m(q_out, bp), _dm(q_out, dq_out, bp, dbp), den_liv, dden_liv)
    _add(dk, db, PB_LIVER, PB_LIVER, -dr_liv)
    _add(dk, db, PB_VEN, PB_LIVER, dr_liv)
    _add(dk, db, PB_LIVER, PB_ART, _dq(q_ha, dq_ha, v_art, dv_art))
    var clint = phys[unsafe_offset=pb + PB_CLINT]
    _add(dk, db, PB_LIVER, PB_LIVER, -_dq(pk_m(clint, fu), _dm(clint, _one(word, PB_CLINT), fu, dfu), den_liv, dden_liv))
    # the lung between the venous and the arterial blood
    var kp_lung = phys[unsafe_offset=pb + PB_KP0 + 0]
    var v_lung = _vol(phys, pb, PB_LUNG)
    var dr_lung = _dq(pk_m(qco, bp), _dm(qco, dqco, bp, dbp), pk_m(kp_lung, v_lung),
                      _dm(kp_lung, _one(word, PB_KP0 + 0), v_lung, _one(word, PB_V0 + PB_LUNG - PB_VEN)))
    _add(dk, db, PB_LUNG, PB_LUNG, -dr_lung)
    _add(dk, db, PB_ART, PB_LUNG, dr_lung)
    var dq_ven = _dq(qco, dqco, v_ven, dv_ven)
    _add(dk, db, PB_LUNG, PB_VEN, dq_ven)
    _add(dk, db, PB_VEN, PB_VEN, -dq_ven)
    _add(dk, db, PB_ART, PB_ART, -_dq(qco, dqco, v_art, dv_art))
    if mm:
        dk[unsafe_offset=db + PB_N * PB_N] = _one(word, PB_VMAX)
        dk[unsafe_offset=db + PB_N * PB_N + 1] = _one(word, PB_KM)
        dk[unsafe_offset=db + PB_N * PB_N + 2] = _dq(den_liv, dden_liv, fu, dfu)


def pb_subject[METHOD: Int](opt: PkOptions, phys: FPtr, mm: Bool, spec: IPtr, rf: FPtr, ri: IPtr, off: IPtr,
                            dmod: FPtr, x0: FPtr, dst: FPtr, conc: FPtr, stat: IPtr, ws: FPtr, piv: IPtr, words: Int,
                            n_rec: Int, s: Int):
    """Subject s: its parameter row into the head of its workspace span, the engine over its rows [off[s],
    off[s + 1]) (amounts into dst[row * PB_N ..], the statistics row into stat[s * PK_STAT_WORDS ..]), then the
    concentrations of every row into conc[row * PB_CONC ..]."""
    var pb = s * PB_PHYS
    var base = s * words
    var r0 = Int(off[unsafe_offset=s])
    var r1 = Int(off[unsafe_offset=s + 1])
    if not pb_phys_ok(phys, pb, mm):
        stat[unsafe_offset=s * PK_STAT_WORDS] = Int32(PK_ERR_PARAMS)
        stat[unsafe_offset=s * PK_STAT_WORDS + 1] = Int32(r0)
        for w in range(2, PK_STAT_WORDS):
            stat[unsafe_offset=s * PK_STAT_WORDS + w] = Int32(0)
        return
    pb_rate_matrix(phys, pb, mm, ws, base)
    pk_subject_run[METHOD](opt, ws, base + PB_PRM, piv, s * PK_MMAX, ws, base, spec, dmod, s * 4 * PB_N, x0,
                           s * PB_N, rf, ri, r0, r1, dst, stat, s * PK_STAT_WORDS)
    if Int(stat[unsafe_offset=s * PK_STAT_WORDS]) != PK_OK:
        return
    var bp = phys[unsafe_offset=pb + PB_BP]
    for r in range(r0, r1):  # the subject's rows: amounts into concentrations
        conc[unsafe_offset=r * PB_CONC + PB_LUMEN] = dst[unsafe_offset=r * PB_N + PB_LUMEN]
        for i in range(PB_VEN, PB_N):
            conc[unsafe_offset=r * PB_CONC + i] = pk_q(dst[unsafe_offset=r * PB_N + i], _vol(phys, pb, i))
        conc[unsafe_offset=r * PB_CONC + PB_N] = pk_q(dst[unsafe_offset=r * PB_N + PB_VEN], pk_m(_vol(phys, pb, PB_VEN), bp))


# ---------------------------------------------------------------- lane w1121: the concentrations' derivative, one body
# pbpk_simulate(sensitivity=...) answers `concentration_sensitivities` beside `sensitivities`. ONE unit here, called by
# the device kernel (pharmadev/kernels.mojo `pd_conc_kernel`, one thread per unit) and by the host column
# (pharmadev/pharmadev_host_run.mojo `pd_conc_host`, unit ranges across the cores), so a GPU request is served on the
# GPU: lane w1116 ran this pass on the host for both columns (pharmadev/door_run.mojo `pd_pbpk_concentration_tangent`,
# deleted with this change; audit w1116a open item 1).
@always_inline
def pb_conc_tangent_unit(sens: FPtr, amounts: FPtr, phys: FPtr, off: IPtr, dirs: Int, first_word: Int, s: Int,
                         d: Int, dst: FPtr):
    """Unit (subject s, direction d): the derivative of subject s's concentration columns along direction d, from the
    derivative of its amounts. `pb_subject` writes a concentration as the lumen's own amount, a state's amount over its
    volume, and the venous plasma A_ven / (V_ven BP); with A the amount, sA its derivative, V the volume and dV = 1
    where the direction IS that volume's word, else 0:
        d (A / V) = (sA - (A / V) dV) / V;   plasma: d (A / (V BP)) = (sA - (A / (V BP)) (dV BP + V dBP)) / (V BP).
    Direction d moves word `first_word + d` of the physiology row (first_word < 0: an initial amount or a dose
    modifier, which no volume depends on). sens is (rows, PB_N, dirs), amounts (rows, PB_N), dst (rows, PB_CONC, dirs),
    row-major; the subject's rows are [off[s], off[s + 1]). Reached only by a call that asks for sensitivities."""
    var pb = s * PB_PHYS
    var bp = phys[unsafe_offset=pb + PB_BP]
    var word = first_word + d if first_word >= 0 else -1
    var v_ven = phys[unsafe_offset=pb + PB_V0]
    var den = pk_m(v_ven, bp)
    var dden = pk_a(pk_m(Float32(1.0) if word == PB_V0 else Float32(0.0), bp),
                    pk_m(v_ven, Float32(1.0) if word == PB_BP else Float32(0.0)))
    for r in range(Int(off[unsafe_offset=s]), Int(off[unsafe_offset=s + 1])):  # the subject's rows
        var sa = r * PB_N * dirs + d   # sens[r, state, d] at sa + state * dirs
        var ca = r * PB_CONC * dirs + d
        dst[unsafe_offset=ca + PB_LUMEN * dirs] = sens[unsafe_offset=sa + PB_LUMEN * dirs]
        for st in range(PB_VEN, PB_N):  # small-loop(states: an amount over its volume)
            var vi = PB_V0 + st - PB_VEN
            var v = phys[unsafe_offset=pb + vi]
            var c = pk_q(amounts[unsafe_offset=r * PB_N + st], v)
            var dv = Float32(1.0) if word == vi else Float32(0.0)
            dst[unsafe_offset=ca + st * dirs] = pk_q(pk_s(sens[unsafe_offset=sa + st * dirs], pk_m(c, dv)), v)
        var cp = pk_q(amounts[unsafe_offset=r * PB_N + PB_VEN], den)
        dst[unsafe_offset=ca + PB_N * dirs] = pk_q(pk_s(sens[unsafe_offset=sa + PB_VEN * dirs], pk_m(cp, dden)), den)
