# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Cumulative incidence from cause-specific Cox models (lane nf-survx, 2026-12-01).

THE MODELS. One Cox proportional hazards model per cause k, fitted by the survival family's `CoxPHFitter` machinery
(bindings/survival_cox_door.mojo `survival_cox_fit`, called unchanged) with the events of the other causes treated
as censored. Every model is fitted on the same subjects, so every model's Breslow baseline is on the same grid, the
unique durations u_1 < ... < u_U, and has the same covariate means (the published hazard is at the mean covariate:
h_k(u | x) = h0_k(u) exp((x - mean) . beta_k)).

THE CURVE of cause k for a subject x (the plug-in Aalen-Johansen form):
    CIF_k(t | x) = sum over u_j <= t of S(u_{j-1} | x) h_k(u_j | x),
    S(u_{j-1} | x) = exp(-(sum over u_i < u_j of sum over causes c of h_c(u_i | x)))       (S(u_0) = 1),
read at the caller's times (sorted ascending) as a right-continuous step: a time before u_1 reads 0.
FIXED ORDER: eta_c = sum_j (x_j - mean_j) beta_cj with j ascending; the causes' hazards of one time summed in cause
order (the causes ascending); the times in ascending order. Every product through `mul`, exp through the portable
`expd`.

PARALLEL PLAN. One subject per task unit (its curve is a pass over the U baseline times: sequential within the
subject by nature, independent across subjects). Each task holds one K-word scratch for its subjects' relative
hazards, allocated once per task, not per subject. No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, mul, expd, tasks_for


@always_inline
def csh_row_body(i: Int, x: F64P, p: Int, mean: F64P, params: F64P, k_count: Int, which: Int, base_t: F64P,
                 u_count: Int, hazard: F64P, times: F64P, nt: Int, rel: F64P, dst: F64P, m: Int):
    """Subject i's cumulative incidence of cause `which` (index into the causes) at the nt ascending `times`, into
    dst[c * m + i] (one row per time, one column per subject, lifelines' layout). `rel` is the task's K words."""
    for k in range(k_count):  # causes, ascending
        var eta = 0.0
        for j in range(p):  # covariates, ascending
            eta += mul(x[i * p + j] - mean[j], params[k * p + j])
        rel[k] = expd(eta)
    var cum_all = 0.0
    var cif = 0.0
    var c = 0
    for u in range(u_count):  # the baseline times, ascending
        while c < nt and times[c] < base_t[u]:  # small-loop(the evaluation times before this baseline time)
            dst[c * m + i] = cif
            c += 1
        var s_prev = expd(-cum_all)
        cif += mul(s_prev, mul(hazard[which * u_count + u], rel[which]))
        var step = 0.0
        for k in range(k_count):  # causes, ascending
            step += mul(hazard[k * u_count + u], rel[k])
        cum_all += step
    while c < nt:  # small-loop(the evaluation times after the last baseline time)
        dst[c * m + i] = cif
        c += 1


def csh_predict(x: F64P, m: Int, p: Int, mean: F64P, params: F64P, k_count: Int, which: Int, base_t: F64P,
                u_count: Int, hazard: F64P, times: F64P, nt: Int, dst: F64P):
    """The cumulative incidence of cause index `which` for the m subjects of `x` at the nt ascending `times`
    (module docstring), one subject per task unit."""
    var units = tasks_for(m, m * (u_count * k_count + p * k_count + nt))
    var chunk = host_predict_chunk(m, units)
    var scratch = List[Float64](length=max(units, 1) * max(k_count, 1), fill=0.0)
    var scp = F64P(unsafe_from_address=Int(scratch.unsafe_ptr()))

    def rows(unit: Int) {imm chunk, imm m, imm x, imm p, imm mean, imm params, imm k_count, imm which, imm base_t,
                         imm u_count, imm hazard, imm times, imm nt, imm scp, imm dst}:
        var rel = scp + unit * k_count
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's subjects
            csh_row_body(i, x, p, mean, params, k_count, which, base_t, u_count, hazard, times, nt, rel, dst, m)

    host_parallelize(rows, units)
    _ = len(scratch)
