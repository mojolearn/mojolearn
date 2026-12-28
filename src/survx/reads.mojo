# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survx reads on both columns (lane cov-nf-b, GPU-gap round, 2026-12-01): ONE body per read, over binary64
words (core/d64_words.mojo), run by the host column here (`survx_reads_host`, one row per task unit) and by the
device column (survx/survx_device.mojo, one row per thread). The host column keeps the words it wrote before this
round: each body is the float64 body it replaces, statement for statement (survx/dmath.mojo for the special
functions).

  READ_AFT        <AFT model>.predict_survival_function / predict_cumulative_hazard / predict_percentile /
                  predict_expectation (was survx/aft.mojo `aft_predict_body`)
  READ_CSH        CauseSpecificCoxFitter.predict_cumulative_incidence (was survx/csh.mojo `csh_row_body`). One Cox
                  model per cause k, every model on the same subjects, so every Breslow baseline is on the same grid
                  u_1 < ... < u_U with the same covariate means; h_k(u | x) = h0_k(u) exp((x - mean) . beta_k) and
                  A_j = sum over causes c of h_c(u_j | x) (the all-cause step), S(u_j | x) = S(u_{j-1} | x)
                  exp(-A_j) (S(u_0) = 1) and CIF_k(t | x) = sum over u_j <= t of S(u_{j-1} | x) (1 - exp(-A_j))
                  h_k(u_j | x) / A_j (a step with A_j = 0 adds nothing): the Aalen-Johansen estimate with each
                  step's transition matrix taken as the exponential of its hazard matrix, R survival's
                  `survfit.coxphms` (stype 2, `survexpm` with one state of departure). The causes' incidences
                  sum to 1 - S, every incidence is in [0, 1] and non-decreasing for EVERY covariate value (the
                  product-limit form S(u_j) = S(u_{j-1}) (1 - A_j) goes negative once a step exceeds 1, which a
                  large x . beta reaches). Read at the caller's ascending times as a right-continuous step (0
                  before u_1). FIXED ORDER: eta_c over the covariates ascending, the causes' hazards of one time
                  in cause order, the times ascending.
  READ_FG         FineGrayFitter.predict_cumulative_incidence: the survival family's Cox curve body
                  (survival/cox.mojo `cox_predict_body`, survival function) and 1 - S in the same thread (was the
                  survival host predict, then survx/finegray.mojo `fg_one_minus`)
  READ_AJ         AalenJohansenFitter.predict and cumulative_density_at_times (was survx/aj.mojo `aj_read`)

THE REQUEST. The door (bindings/survx_*_door.mojo, host binding) writes R_LEN Int words (`ReadWords`), keeps every
buffer they name alive for the call and runs them here or in the GPU image's typed table `x_survx_native_api_v1`
(bindings/_mojolearn_x_survx.mojo, survx/native_entry.mojo). Word buffers are the door's float64 lists read as binary64 words (same bytes).
No module state.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import D64, D64_ZERO, D64_ONE, dadd, dsub, dmul, ddiv, dexp, dlog, dlt, dgt, dneg
from survival.common import tasks_for
from survival.w64 import WP64, IP32, wp, ip, w_between, w_last_at_or_before
from survival.cox import COX_SURVIVAL_FUNCTION, cox_predict_body, cox_predict_at_body
from survx.dmath import d_aft_expectation
from core.special_d64 import sd_softplus_core  # lane w530-t1: the one softplus (survx/dmath d_softplus deleted)
from core.tails_d64 import d_log_ndtr  # lane w530-t2: log Q(w) = log_ndtr(-w), the one tail body (d_log_q deleted)

comptime READ_AFT = 1
comptime READ_CSH = 2
comptime READ_FG = 3
comptime READ_AJ = 4

# the request words
comptime R_OP = 0
comptime R_M = 1  # rows (AJ: the read times)
comptime R_P = 2  # covariates
comptime R_NT = 3  # evaluation times
comptime R_KIND = 4  # AFT model kind (survx/aft.mojo AFT_*); AJ: AJ_STEP or AJ_INTERPOLATE
comptime R_READ = 5  # AFT read (AFT_SURVIVAL .. AFT_EXPECTATION)
comptime R_K = 6  # CSH causes
comptime R_WHICH = 7  # CSH cause index, or CSH_ALL_CAUSES
comptime R_NB = 8  # baseline times (CSH u_count, FG baseline rows, AJ fitted times)
comptime R_EPS = 9  # AFT percentile eps (a binary64 word)
comptime R_LOGS = 10  # AFT log scale (a binary64 word)
comptime R_X = 11
comptime R_PARAMS = 12
comptime R_MEAN = 13
comptime R_TIMES = 14
comptime R_BASE = 15
comptime R_CURVE = 16  # CSH hazards (K x u), FG cumulative baseline, AJ incidence
comptime R_DST = 17
comptime R_NPARAMS = 18
comptime R_NDST = 19
comptime R_OWN = 20  # AFT: 1 when the parameters are not the plain form (the four words after it are then read)
comptime R_XA = 21  # AFT: the ancillary covariates, m x q
comptime R_IC = 22  # AFT: 1 with a location intercept
comptime R_Q = 23
comptime R_SC = 24  # AFT: 1 with an ancillary intercept
comptime R_LEN = 25

#: R_KIND of an AJ read: the step function, or linear between the fitted times (predict(interpolate=True))
comptime AJ_STEP = 0
comptime AJ_INTERPOLATE = 1

#: R_WHICH for every cause at once: the (K, nt, m) block, cause k at offset k * nt * m (`csh_read_row`)
comptime CSH_ALL_CAUSES: Int = -1

# the AFT reads (survx/aft.mojo AFT_SURVIVAL ..), spelled here so this file imports nothing of the host-only fit
comptime _SURVIVAL = 0
comptime _PERCENTILE = 2
comptime _EXPECTATION = 3
comptime _LOGNORMAL = 2
comptime _LOGLOGISTIC = 3


struct ReadWords(Movable):
    """The R_LEN request words of one read, owned by the door for the call."""
    var w: List[Int]

    def __init__(out self, op: Int):
        self.w = List[Int](length=R_LEN, fill=0)
        self.w[R_OP] = op

    def set(mut self, at: Int, value: Int):
        self.w[at] = value

    def set_word(mut self, at: Int, value: Float64):
        """A binary64 parameter (eps, log scale) as its word."""
        self.w[at] = Int(bitcast[DType.int64](value))

    def address(self) -> Int:
        return Int(self.w.unsafe_ptr())

    def count(self) -> Int:
        return len(self.w)


@always_inline
def word_at(words: MutPointer[Int, MutAnyOrigin], at: Int) -> D64:
    return bitcast[DType.uint64](Int64(words[unsafe_offset=at]))


@always_inline
def request_ptr(address: Int) -> MutPointer[Int, MutAnyOrigin]:
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


# ================================================================ the bodies (one row each)


@always_inline
def aft_read_body[PLAIN: Bool = True](i: Int, kind: Int, read_kind: Int, eps: D64, x: WP64, p: Int, params: WP64,
                                      log_scale_in: D64, times: WP64, nt: Int, dst: WP64, m: Int, xa: WP64, ic: Int,
                                      q: Int, sc: Int):
    """Row i of an AFT prediction: eta = intercept + x . beta (j ascending); then the survival function or the
    cumulative hazard at the nt times (dst[c * m + i]), the time exp(eta + sigma eps) of a percentile, or the
    expectation. `PLAIN`: one log scale for every row, `log_scale_in` (`xa`, `ic`, `q` and `sc` are not read); else the
    row's own from its q ancillary covariates `xa`, by the published parameters after the location's (survx/aft_body.mojo
    `AftLayout`), and either intercept may be absent."""
    var eta = params[unsafe_offset=p] if PLAIN or ic != 0 else D64_ZERO
    for j in range(p):  # covariates, ascending
        eta = dadd(eta, dmul(x[unsafe_offset=i * p + j], params[unsafe_offset=j]))
    var log_scale = log_scale_in
    comptime if not PLAIN:
        var a = params[unsafe_offset=p + ic + q] if sc != 0 else D64_ZERO
        for k in range(q):  # ancillary covariates, ascending
            a = dadd(a, dmul(xa[unsafe_offset=i * q + k], params[unsafe_offset=p + ic + k]))
        log_scale = a if kind == _LOGNORMAL else dneg(a)  # (published as log rho or log beta: minus the log scale)
    var sigma = dexp(log_scale)
    if read_kind == _PERCENTILE:
        dst[unsafe_offset=i] = dexp(dadd(eta, dmul(sigma, eps)))
        return
    if read_kind == _EXPECTATION:
        dst[unsafe_offset=i] = d_aft_expectation(kind, eta, log_scale)
        return
    var inv = dexp(dneg(log_scale))
    for c in range(nt):  # the evaluation times
        var tc = times[unsafe_offset=c]
        var surv = D64_ONE
        var cum = D64_ZERO
        if dgt(tc, D64_ZERO):
            var w = dmul(dsub(dlog(tc), eta), inv)
            if kind == _LOGNORMAL:
                var lq = d_log_ndtr(dneg(w))
                surv = dexp(lq)
                cum = dneg(lq)
            elif kind == _LOGLOGISTIC:
                cum = sd_softplus_core(w)
                surv = dexp(dneg(cum))
            else:
                cum = dexp(w)
                surv = dexp(dneg(cum))
        dst[unsafe_offset=c * m + i] = surv if read_kind == _SURVIVAL else cum


@always_inline
def csh_read_body(i: Int, x: WP64, p: Int, mean: WP64, params: WP64, k_count: Int, which: Int, base_t: WP64,
                  u_count: Int, hazard: WP64, times: WP64, nt: Int, rel: WP64, dst: WP64, m: Int):
    """Subject i's cumulative incidence of cause index `which` at the nt ascending `times`, into dst[c * m + i]
    (survx/csh.mojo module docstring: the causes ascending, the covariates ascending, the times ascending). `rel`
    is this row's K words."""
    for k in range(k_count):  # causes, ascending
        var eta = D64_ZERO
        for j in range(p):  # covariates, ascending
            eta = dadd(eta, dmul(dsub(x[unsafe_offset=i * p + j], mean[unsafe_offset=j]), params[unsafe_offset=k * p + j]))
        rel[unsafe_offset=k] = dexp(eta)
    # Aalen-Johansen, each step's transition the exponential of its hazard matrix (R survival `survfit.coxphms`,
    # stype 2): `surv` is S(u_{j-1} | x); the step leaves the event-free state with probability 1 - exp(-A_j),
    # shared out by cause as h_k / A_j. Lane audit-num (2026-12-05): lane numfix's product-limit S (1 - A_j) went
    # negative once A_j > 1 (a large x . beta), so incidences passed 1 and fell; before it, exp(-cumulative) times
    # h_k (lane nf-survx) also summed past 1. One dexp and one ddiv per baseline time (the original body had the dexp).
    var surv = D64_ONE
    var cif = D64_ZERO
    var c = 0
    for u in range(u_count):  # the baseline times, ascending
        while c < nt and dlt(times[unsafe_offset=c], base_t[unsafe_offset=u]):  # small-loop(the evaluation times before this baseline time)
            dst[unsafe_offset=c * m + i] = cif
            c += 1
        var step = D64_ZERO
        for k in range(k_count):  # causes, ascending
            step = dadd(step, dmul(hazard[unsafe_offset=k * u_count + u], rel[unsafe_offset=k]))
        if dgt(step, D64_ZERO):
            var stay = dexp(dneg(step))
            var share = ddiv(dmul(hazard[unsafe_offset=which * u_count + u], rel[unsafe_offset=which]), step)
            cif = dadd(cif, dmul(dmul(surv, dsub(D64_ONE, stay)), share))
            surv = dmul(surv, stay)
    while c < nt:  # small-loop(the evaluation times after the last baseline time)
        dst[unsafe_offset=c * m + i] = cif
        c += 1


@always_inline
def csh_read_row(i: Int, x: WP64, p: Int, mean: WP64, params: WP64, k_count: Int, which: Int, base_t: WP64,
                 u_count: Int, hazard: WP64, times: WP64, nt: Int, rel: WP64, dst: WP64, m: Int):
    """Subject i's read on both columns: `csh_read_body` of cause index `which`, or, for which = CSH_ALL_CAUSES,
    of every cause in cause order, cause k into dst[k * nt * m + c * m + i] (the (K, nt, m) block of
    `predict_cumulative_incidence(event_of_interest=None)`; lane fault-verify-2, 2026-12-02: `check` compares every
    cause's incidence from one call). Each cause is the one-cause body unchanged, so cause k's block holds the bits of
    `event_of_interest=causes_[k]`."""
    if which != CSH_ALL_CAUSES:
        csh_read_body(i, x, p, mean, params, k_count, which, base_t, u_count, hazard, times, nt, rel, dst, m)
        return
    for k in range(k_count):  # causes, ascending: each the one-cause body into its own block
        csh_read_body(i, x, p, mean, params, k_count, k, base_t, u_count, hazard, times, nt, rel, dst.unsafe_offset(k * nt * m),
                      m)


@always_inline
def fg_read_body(i: Int, x: WP64, params: WP64, mean: WP64, times: WP64, nt: Int, at_idx: IP32, base_t: WP64,
                 nb: Int, strata: IP32, cum: WP64, dst: WP64, m: Int, p: Int):
    """Subject i's cumulative incidence 1 - S(t | x) at the nt times: the survival family's survival-function body
    over the subdistribution baseline (one stratum), then 1 - S of each word this thread wrote."""
    cox_predict_body(i, COX_SURVIVAL_FUNCTION, D64_ZERO, x, params, mean, times, nt, at_idx, base_t, nb, strata, 1,
                     cum, dst, m, p)
    for c in range(nt):  # the evaluation times this row wrote
        dst[unsafe_offset=c * m + i] = dsub(D64_ONE, dst[unsafe_offset=c * m + i])


@always_inline
def aj_read_body[INTERPOLATE: Bool](j: Int, times: WP64, cif: WP64, count: Int, xs: WP64, dst: WP64):
    """The fitted incidence at xs[j] as a right-continuous step, or with INTERPOLATE linear between the fitted times
    around it (0 before the first fitted time)."""
    var at = w_last_at_or_before(times, count, xs[unsafe_offset=j])
    comptime if INTERPOLATE:
        dst[unsafe_offset=j] = w_between(times, cif, count, at, xs[unsafe_offset=j]) if at >= 0 else D64_ZERO
    else:
        dst[unsafe_offset=j] = cif[unsafe_offset=at] if at >= 0 else D64_ZERO


# ================================================================ the host column


def survx_reads_host(address: Int, count: Int) raises:
    """RUN of one read request on the host cores (one row per task unit)."""
    if count != R_LEN:
        raise Error("RuntimeError: survx read request of " + String(count) + " words")
    var r = request_ptr(address)
    var op = r[unsafe_offset=R_OP]
    var m = r[unsafe_offset=R_M]
    var p = r[unsafe_offset=R_P]
    var nt = r[unsafe_offset=R_NT]
    var x = wp(r[unsafe_offset=R_X])
    var params = wp(r[unsafe_offset=R_PARAMS])
    var mean = wp(r[unsafe_offset=R_MEAN])
    var times = wp(r[unsafe_offset=R_TIMES])
    var base_t = wp(r[unsafe_offset=R_BASE])
    var curve = wp(r[unsafe_offset=R_CURVE])
    var dst = wp(r[unsafe_offset=R_DST])
    var nb = r[unsafe_offset=R_NB]
    if op == READ_AFT:
        var kind = r[unsafe_offset=R_KIND]
        var read_kind = r[unsafe_offset=R_READ]
        var eps = word_at(r, R_EPS)
        var log_scale = word_at(r, R_LOGS)
        var units = tasks_for(m, m * (2 * p + 128 * (nt + 1)))  # a time: a logarithm and two exponentials or a tail
        var chunk = host_predict_chunk(m, units)

        var xa = wp(r[unsafe_offset=R_XA])
        var ic = r[unsafe_offset=R_IC]
        var q = r[unsafe_offset=R_Q]
        var sc = r[unsafe_offset=R_SC]
        var plain = r[unsafe_offset=R_OWN] == 0

        def aft_rows(unit: Int) {imm chunk, imm m, imm kind, imm read_kind, imm eps, imm x, imm p, imm params,
                                 imm log_scale, imm times, imm nt, imm dst, imm xa, imm ic, imm q, imm sc, imm plain}:
            if plain:  # once per task
                for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
                    aft_read_body[True](i, kind, read_kind, eps, x, p, params, log_scale, times, nt, dst, m, xa, 1, 0, 1)
                return
            for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
                aft_read_body[False](i, kind, read_kind, eps, x, p, params, log_scale, times, nt, dst, m, xa, ic, q, sc)

        host_parallelize(aft_rows, units)
        return
    if op == READ_CSH:
        var k_count = r[unsafe_offset=R_K]
        var which = r[unsafe_offset=R_WHICH]
        # every cause (which = CSH_ALL_CAUSES) reads the row K times
        var cause_reads = k_count if which == CSH_ALL_CAUSES else 1
        var units = tasks_for(m, m * cause_reads * (nb * (2 * k_count + 48) + 3 * p * k_count + nt))  # a time: an exp
        var chunk = host_predict_chunk(m, units)
        # one K-word scratch per task, allocated once per call (not per subject)
        var scratch = List[UInt64](length=max(units, 1) * max(k_count, 1), fill=UInt64(0))
        var scp = wp(Int(scratch.unsafe_ptr()))

        def csh_rows(unit: Int) {imm chunk, imm m, imm x, imm p, imm mean, imm params, imm k_count, imm which,
                                 imm base_t, imm nb, imm curve, imm times, imm nt, imm scp, imm dst}:
            var rel = scp.unsafe_offset(unit * k_count)
            for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's subjects
                csh_read_row(i, x, p, mean, params, k_count, which, base_t, nb, curve, times, nt, rel, dst, m)

        host_parallelize(csh_rows, units)
        _ = len(scratch)
        return
    if op == READ_FG:
        # each evaluation time's baseline row once per call, then one subject per task unit
        var at_list = List[Int32](length=max(nt, 1), fill=Int32(-1))
        var aw = ip(Int(at_list.unsafe_ptr()))
        var strata = List[Int32](length=max(m, 1), fill=Int32(0))
        var sw = ip(Int(strata.unsafe_ptr()))
        var t_units = tasks_for(nt, nt)
        var t_chunk = host_predict_chunk(nt, t_units)

        def at_times(unit: Int) {imm nt, imm t_chunk, imm times, imm base_t, imm nb, imm aw}:
            for c in range(unit * t_chunk, min((unit + 1) * t_chunk, nt)):  # this task's evaluation times
                cox_predict_at_body(c, times, base_t, nb, aw)

        if nt > 0:
            host_parallelize(at_times, t_units)
        var units = tasks_for(m, m * (3 * p + 48 * (nt + 1)))  # survival/run.mojo `cox_predict_host`'s count
        var chunk = host_predict_chunk(m, units)

        def fg_rows(unit: Int) {imm chunk, imm m, imm x, imm params, imm mean, imm times, imm nt, imm aw,
                                imm base_t, imm nb, imm sw, imm curve, imm dst, imm p}:
            for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's subjects
                fg_read_body(i, x, params, mean, times, nt, aw, base_t, nb, sw, curve, dst, m, p)

        host_parallelize(fg_rows, units)
        _ = len(at_list)
        _ = len(strata)
        return
    if op == READ_AJ:
        if r[unsafe_offset=R_KIND] == AJ_INTERPOLATE:
            _aj_reads_host[True](m, base_t, curve, nb, times, dst)
        else:
            _aj_reads_host[False](m, base_t, curve, nb, times, dst)
        return
    raise Error("RuntimeError: unknown survx read " + String(op))


def _aj_reads_host[INTERPOLATE: Bool](m: Int, base_t: WP64, curve: WP64, nb: Int, times: WP64, dst: WP64):
    """READ_AJ over the host's cores, a chunk of the read times a task."""
    var units = tasks_for(m, m * 64)  # a read time: a binary search and the read
    var chunk = host_predict_chunk(m, units)

    def aj_rows(unit: Int) {imm chunk, imm m, imm base_t, imm curve, imm nb, imm times, imm dst}:
        for j in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's read times
            aj_read_body[INTERPOLATE](j, base_t, curve, nb, times, dst)

    host_parallelize(aj_rows, units)


# TOMBSTONE: `survx_run_host` (the host column behind the host image's by-name `x_survx_run` mirror, its one reader;
# no door read that mirror: the doors run the host column in-image, `survx_reads_host` and the fits' own bodies)
# deleted 2026-12-04 by lane typed-core-L8 wave 5 with the mirror; code recoverable at b3f99d47dd.
