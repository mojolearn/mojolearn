# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of `NonlinearMixedEffects`' outputs and fitted lookups (lane typed-core-L9, wave 6): the loops over records,
subjects and replicates, and the arithmetic on fitted values, that the family's door
(bindings/nlme_native_door.mojo, bindings/nlme_saem_unpack.mojo) ran between its typed RUN and its PACK. MOVED
UNCHANGED from those files (`_scatter`, `_rows32`, `_scatter_replicates`, the predict's eta lookup, `_omega_se`, the
fit's log-likelihood and criteria, saem `_m64` / `_r32`): the same task counts, the same loops, the same stores, the
same expressions. The door allocates each public array (PACK), hands its data address here and wraps it; the GIL
is released by the door around each call exactly where it was released before. Typed values and addresses only: no
Python object, no Python import. Split across the host's cores as before (host_parallelize over chunks)."""
from core.host_parallel import host_parallelize
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from core.host_predict_threads import host_predict_task_count_work
from checks.numerics import identical_mul64, identical_log64
from nlme.layout import MQ
from nlme.driver import NlmeShape

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _NLME_PI = Float64(3.141592653589793)   # nlme/saem_driver.mojo `_PI` (the log-likelihood constant)


def nlme_scatter_word(dst_address: Int, src_address: Int, stride: Int, order_address: Int, n: Int, word: Int):
    """Word `word` of every sorted record (`stride` words each) at `src_address`, back in input order (`order`, n
    Ints) into the n float32 words at `dst_address` (parallel over chunks). The door's `_scatter`."""
    var dst = _F32P(unsafe_from_address=dst_address)
    var src = _F32P(unsafe_from_address=src_address)
    var op = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=order_address)
    # the host's task count with its grain floor (perf-audit-12: was capped at 64 tasks whatever the host's cores)
    var tasks = max(1, host_predict_task_count_work(n, n))
    var chunk = (n + tasks - 1) // tasks

    def task(t: Int) {imm dst, imm src, imm op, imm chunk, imm n, imm word, imm stride}:
        for p in range(t * chunk, min(n, t * chunk + chunk)):  # driver-loop: over one chunk's records (parallel chunks)
            dst[unsafe_offset=op[unsafe_offset=p]] = src[unsafe_offset=p * stride + word]

    host_parallelize(task, tasks)


def nlme_rows_words(dst_address: Int, src_address: Int, src_stride: Int, rows: Int, width: Int):
    """The first `width` words (one when width is 0, a vector) of each `src_stride`-word float32 row at
    `src_address` into the (rows, width) float32 words at `dst_address` (parallel over chunks of rows). The door's
    `_rows32`."""
    var w = max(width, 1)
    var dst = _F32P(unsafe_from_address=dst_address)
    var sp = _F32P(unsafe_from_address=src_address)
    var tasks = max(1, host_predict_task_count_work(rows, rows * w))  # the host's task count (was capped at 64)
    var chunk = (rows + tasks - 1) // tasks

    def task(t: Int) {imm dst, imm sp, imm chunk, imm rows, imm w, imm src_stride}:
        for s in range(t * chunk, min(rows, t * chunk + chunk)):  # driver-loop: over one chunk's rows (parallel chunks)
            for a in range(w):  # driver-loop: over a row's words (model size)
                dst[unsafe_offset=s * w + a] = sp[unsafe_offset=s * src_stride + a]

    host_parallelize(task, tasks)


def nlme_scatter_replicates(dst_address: Int, src_address: Int, n_rep: Int, order_address: Int, n: Int):
    """A (n_rep, n) float32 block at `dst_address`: replicate r's sorted records (src[r n ..]) back in input order,
    parallel over (replicate, chunk) units (lane nlme-sim-1). The door's `_scatter_replicates`."""
    var dst = _F32P(unsafe_from_address=dst_address)
    var src = _F32P(unsafe_from_address=src_address)
    var op = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=order_address)
    # the host's task count over every replicate's records, split per replicate (was capped at 64 chunks)
    var units = max(1, host_predict_task_count_work(n * n_rep, n * n_rep))
    var chunks = max(1, (units + max(n_rep, 1) - 1) // max(n_rep, 1))
    var chunk = (n + chunks - 1) // chunks

    def task(t: Int) {imm dst, imm src, imm op, imm chunk, imm chunks, imm n}:
        var r = t // chunks
        var c = t % chunks
        for p in range(c * chunk, min(n, c * chunk + chunk)):  # driver-loop: over one chunk's records (parallel units)
            dst[unsafe_offset=r * n + op[unsafe_offset=p]] = src[unsafe_offset=r * n + p]

    host_parallelize(task, n_rep * chunks, 4 * n * n_rep)  # (a replicate a task at least, however small)


@always_inline
def nlme_fitted_at[ids_origin: Origin, //](ids: Pointer[Float32, ids_origin], nf: Int, want: Float32) -> Int:
    """Where `want` stands among the `nf` ascending fitted ids, or -1: a binary search (one body with the device's
    lookup, nlme/records_device.mojo `nlme_fitted_eta_kernel`)."""
    var lo = 0
    var hi = nf
    while lo < hi:  # driver-loop: one binary search over the fitted ids
        var mid = (lo + hi) // 2
        if ids[unsafe_offset=mid] < want:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < nf and ids[unsafe_offset=lo] == want else -1


def nlme_fitted_etas(sub_id: List[Float32], n_sub: Int, fitted_ids: List[Float32], fitted_eta: List[Float32],
                     q: Int) -> List[Float32]:
    """The fitted subjects' etas by id for the `n_sub` subjects whose ids are `sub_id`: each
    subject's MQ words, zero for an id the fit did not see (ascending fitted ids, binary search per subject; chunks
    of subjects per task). The predict's lookup, moved from the door's `_nlme_predict`."""
    var eta = List[Float32](length=n_sub * MQ, fill=Float32(0.0))
    var etp = eta.unsafe_ptr()
    var sip = sub_id.unsafe_ptr()
    var fip = fitted_ids.unsafe_ptr()
    var fep = fitted_eta.unsafe_ptr()
    var nf = len(fitted_ids)

    # perf-audit-12: chunks of subjects per task (the host's task count), not one task per subject for a single
    # binary search each
    var l_tasks = max(1, host_predict_task_count_work(n_sub, n_sub * 16))
    var l_chunk = (n_sub + l_tasks - 1) // l_tasks

    def look(t: Int) {imm etp, imm sip, imm fip, imm fep, imm nf, imm q, imm l_chunk, imm n_sub}:
        for s in range(t * l_chunk, min(n_sub, t * l_chunk + l_chunk)):  # this task's subjects
            var at = nlme_fitted_at(fip, nf, sip[unsafe_offset=s])
            if at >= 0:
                for a in range(q):  # driver-loop: over the etas
                    etp[unsafe_offset=s * MQ + a] = fep[unsafe_offset=at * q + a]

    host_parallelize(look, l_tasks)
    return eta^


def nlme_omega_se_words(dst_address: Int, sh: NlmeShape, se: List[Float64]):
    """OMEGA's standard errors as the q x q float64 words at `dst_address` (NaN where OMEGA has no parameter: the
    off-diagonal of a diagonal OMEGA). The door's `_omega_se`."""
    var q = sh.q
    var p = _F64P(unsafe_from_address=dst_address)
    var nan = nan_f64()
    for i in range(q * q):  # driver-loop: over OMEGA's entries
        p[unsafe_offset=i] = nan
    var base = sh.k + sh.c
    for a in range(q):  # driver-loop: over the etas
        p[unsafe_offset=a * q + a] = se[base + a]
    if sh.full:
        var idx = base + q
        for a in range(1, q):  # driver-loop: over OMEGA's rows
            for b in range(a):  # driver-loop: over OMEGA's columns
                p[unsafe_offset=a * q + b] = se[idx]
                p[unsafe_offset=b * q + a] = se[idx]
                idx += 1


@fieldwise_init
struct NlmeCriteria(Copyable, Movable):
    """The fit's log-likelihood with its constant and the criteria nlmixr2 prints beside its OBJF."""
    var loglik: Float64
    var aic: Float64
    var bic: Float64


def nlme_fit_criteria(ofv: Float64, n_obs: Int, p_est: Int) -> NlmeCriteria:
    """lane pmx-e2e-1 (moved from the door's `_nlme_pack_fit`): -2 LL = OFV + N log(2 pi) with N the observations,
    AIC = -2 LL + 2 p, BIC = -2 LL + p log N, p the estimated parameters. Once per fit; with SAEM the OFV is the
    importance-sampling one, so loglik_ = loglik_is_."""
    var m2ll = ofv + identical_mul64(Float64(n_obs), identical_log64(identical_mul64(Float64(2.0), _NLME_PI)))
    return NlmeCriteria(identical_mul64(Float64(-0.5), m2ll), m2ll + Float64(2 * p_est),
                        m2ll + identical_mul64(Float64(p_est), identical_log64(Float64(n_obs))))


def saem_copy_words(dst_address: Int, src_address: Int, n: Int):
    """n float64 words from `src_address` to `dst_address` (parallel chunks). bindings/nlme_saem_unpack.mojo
    `_m64`'s copy."""
    var p = _F64P(unsafe_from_address=dst_address)
    var src = _F64P(unsafe_from_address=src_address)
    var tasks = max(1, host_predict_task_count_work(n, n))  # the host's task count (perf-audit-12: was capped at 64)
    var chunk = (n + tasks - 1) // tasks

    def task(t: Int) {imm p, imm src, imm chunk, imm n}:
        for i in range(t * chunk, min(n, t * chunk + chunk)):  # driver-loop: over one chunk's words (parallel chunks)
            p[i] = src[i]

    host_parallelize(task, tasks)


def saem_rows_words(dst_address: Int, src_address: Int, rows: Int, width: Int):
    """(rows, width) float32 of the first `width` words of each MQ-word row (parallel chunks of rows).
    bindings/nlme_saem_unpack.mojo `_r32`'s copy."""
    var dst = _F32P(unsafe_from_address=dst_address)
    var sp = _F32P(unsafe_from_address=src_address)
    var tasks = max(1, host_predict_task_count_work(rows, rows * max(width, 1)))  # the host's task count (was capped at 64)
    var chunk = (rows + tasks - 1) // tasks

    def task(t: Int) {imm dst, imm sp, imm chunk, imm rows, imm width}:
        for s in range(t * chunk, min(rows, t * chunk + chunk)):  # driver-loop: over one chunk's rows (parallel chunks)
            for a in range(width):  # driver-loop: over a row's etas (model size)
                dst[unsafe_offset=s * width + a] = sp[unsafe_offset=s * MQ + a]

    host_parallelize(task, tasks)
