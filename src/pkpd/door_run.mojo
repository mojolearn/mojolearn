# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the pharmacometrics numerics door's data passes (lane FW-FN1, wave 6): the loops over records, subjects
and time points that the door (bindings/pkpd_native_door.mojo) ran around its typed `PkpdDriver` call, MOVED
UNCHANGED from it: simulate's record packing (with NONMEM's EVID default), the subjects found from ID (count,
exclusive prefix, place), the per-subject rows (`_per_subject`'s fill and copy), the one- and two-compartment rate matrices (`_catalogue_matrices` / `_catalogue_fill`), three_compartment_oral's reorder, the
rate matrix's transpose, and the statistics PACK's per-subject pass. The same task counts, chunks, loops, stores and
expressions. The door admits each column (UNPACK), allocates each list or public array, hands the data addresses
here and names each buffer again after the call. Typed values and addresses only: no Python object, no Python
import. Split across the host's cores as before (host_parallelize over chunks). expm_multiply's time grid is
pkpd/expm_call.mojo's (lane w814): linalg alone calls it, and its library compiles none of this file."""
from core.host_parallel import host_parallelize
from pkpd.codes import PK_REC_F, PK_REC_I, PK_STAT_WORDS, PK3_PARAMS

#: Records per host task of simulate's record packing (lane audit-devices): a record is nine word moves.
comptime PK_PACK_CHUNK = 16384
#: Subjects per host task of simulate's per-subject rows (lane audit-devices): a row is a few to PK_NMAX^2 words.
comptime PK_SUBJECTS_PER_TASK = 512

# ---- lane pmx-gaps-1: the population estimator's model names (one model set for both entry points). The four
# one- and two-compartment closed forms are linear systems: their rate matrix is built here from the subject's
# parameters (CL, V, ... in the estimator's order) and they run as model='linear' (exact by expm, or RK45 / BDF).
comptime PK_CAT_NONE = 0
comptime PK_CAT_ONE = 1        # one_compartment: CL, V; compartment 1 central
comptime PK_CAT_ONE_ORAL = 2   # one_compartment_oral: KA, CL, V; 1 depot, 2 central
comptime PK_CAT_TWO = 3        # two_compartment: CL, V1, Q, V2; 1 central, 2 peripheral
comptime PK_CAT_TWO_ORAL = 4   # two_compartment_oral: KA, CL, V1, Q, V2; 1 depot, 2 central, 3 peripheral

comptime _F32A = MutPointer[Float32, MutAnyOrigin]
comptime _I32A = MutPointer[Int32, MutAnyOrigin]


@always_inline
def _faddr(addr: Int, i: Int) -> Float32:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)[unsafe_offset=i]


@always_inline
def _iaddr(addr: Int, i: Int) -> Int32:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr)[unsafe_offset=i]


def pk_pack_records(rf_address: Int, ri_address: Int, a_time: Int, a_amt: Int, a_rate: Int, a_ii: Int, a_evid: Int,
                    a_cmt: Int, a_ss: Int, a_addl: Int, rows: Int):
    """ONE pass over the records, split over the host's cores, writing each record's engine words (lane
    audit-devices). An absent column (address 0) keeps its word's zero fill (0 for amt, rate, ii, cmt, ss, addl), and
    an absent EVID is NONMEM's convention: a record with an amount is a dose."""
    var rfp = _F32A(unsafe_from_address=rf_address)
    var rip = _I32A(unsafe_from_address=ri_address)
    var chunk = PK_PACK_CHUNK
    var tasks = (rows + chunk - 1) // chunk

    def pack(task: Int) {imm rfp, imm rip, imm a_time, imm a_amt, imm a_rate, imm a_ii, imm a_evid, imm a_cmt,
                         imm a_ss, imm a_addl, imm rows, imm chunk}:
        for r in range(task * chunk, min(rows, (task + 1) * chunk)):  # the task's records
            rfp[unsafe_offset=r * PK_REC_F] = _faddr(a_time, r)
            var dose = Float32(0)
            if a_amt != 0:
                dose = _faddr(a_amt, r)
                rfp[unsafe_offset=r * PK_REC_F + 1] = dose
            if a_rate != 0:
                rfp[unsafe_offset=r * PK_REC_F + 2] = _faddr(a_rate, r)
            if a_ii != 0:
                rfp[unsafe_offset=r * PK_REC_F + 3] = _faddr(a_ii, r)
            if a_evid != 0:
                rip[unsafe_offset=r * PK_REC_I] = _iaddr(a_evid, r)
            else:
                rip[unsafe_offset=r * PK_REC_I] = Int32(1) if dose != Float32(0) else Int32(0)
            if a_cmt != 0:
                rip[unsafe_offset=r * PK_REC_I + 1] = _iaddr(a_cmt, r)
            if a_ss != 0:
                rip[unsafe_offset=r * PK_REC_I + 2] = _iaddr(a_ss, r)
            if a_addl != 0:
                rip[unsafe_offset=r * PK_REC_I + 3] = _iaddr(a_addl, r)

    host_parallelize(pack, tasks, 32 * rows)


def pk_subject_changes(id_address: Int, rows: Int, mut offsets: List[Int32], mut id_values: List[Int64]):
    """The subjects: a new one wherever ID changes (NONMEM). `offsets` holds [0] and `id_values` [id[0]] on entry;
    the ID-change records found in parallel (count per task, the tasks' exclusive prefix, then each task places its
    records in record order; lane audit-devices), the same offsets and IDs in the same order."""
    var idp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=id_address)
    var chunk = PK_PACK_CHUNK
    var tasks = (rows - 1 + chunk - 1) // chunk if rows > 1 else 0
    var task_counts = List[Int](length=max(tasks, 1), fill=0)
    var tcp = task_counts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def count_changes(task: Int) {imm idp, imm tcp, imm rows, imm chunk}:
        var c = 0
        for r in range(1 + task * chunk, min(rows, 1 + (task + 1) * chunk)):  # the task's records
            if idp[unsafe_offset=r] != idp[unsafe_offset=r - 1]:
                c += 1
        tcp[unsafe_offset=task] = c

    host_parallelize(count_changes, tasks, 2 * rows)
    var total = 0
    for t in range(tasks):  # driver-loop: over the tasks' counts (one per chunk of records), exclusive prefix
        var c = task_counts[t]
        task_counts[t] = total
        total += c
    offsets.resize(1 + total, Int32(0))
    id_values.resize(1 + total, Int64(0))
    var op = offsets.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ip = id_values.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def place_changes(task: Int) {imm idp, imm tcp, imm op, imm ip, imm rows, imm chunk}:
        var at = 1 + tcp[unsafe_offset=task]
        for r in range(1 + task * chunk, min(rows, 1 + (task + 1) * chunk)):  # the task's records
            if idp[unsafe_offset=r] != idp[unsafe_offset=r - 1]:
                op[unsafe_offset=at] = Int32(r)
                ip[unsafe_offset=at] = idp[unsafe_offset=r]
                at += 1

    host_parallelize(place_changes, tasks, 2 * rows)
    _ = len(task_counts)  # read by every task above
    _ = len(offsets)  # written by every task above
    _ = len(id_values)


def pk_rows_fill(dst_address: Int, s: Int, width: Int, dst_stride: Int, dst_off: Int, fill: Float32):
    """`_per_subject` with no source: every word of each subject's row `fill`, written into
    dst[subject * dst_stride + dst_off ..] across the host's cores (lane audit-devices)."""
    var dp = _F32A(unsafe_from_address=dst_address)
    var per = PK_SUBJECTS_PER_TASK
    var tasks = (s + per - 1) // per

    def fill_rows(task: Int) {imm dp, imm s, imm per, imm width, imm dst_stride, imm dst_off, imm fill}:
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            for k in range(width):  # small-loop(the row's words: a model-sized width)
                dp[unsafe_offset=i * dst_stride + dst_off + k] = fill

    host_parallelize(fill_rows, tasks, s * width)


def pk_rows_copy(dst_address: Int, src: Int, s: Int, width: Int, dst_stride: Int, dst_off: Int, shared: Bool):
    """`_per_subject` with a source of `width` words (`shared`: one row for every subject) or (subjects, width),
    written into dst[subject * dst_stride + dst_off ..] across the host's cores (lane audit-devices)."""
    var dp = _F32A(unsafe_from_address=dst_address)
    var per = PK_SUBJECTS_PER_TASK
    var tasks = (s + per - 1) // per

    def copy_rows(task: Int) {imm dp, imm src, imm s, imm per, imm width, imm dst_stride, imm dst_off, imm shared}:
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            for k in range(width):  # small-loop(the row's words: a model-sized width)
                dp[unsafe_offset=i * dst_stride + dst_off + k] = _faddr(src, k if shared else i * width + k)

    host_parallelize(copy_rows, tasks, s * width)


@always_inline
def pk_catalogue_params(code: Int) -> Int:
    return code + 1


def pk_catalogue_matrices(code: Int, given_address: Int, w: Int, s: Int, n: Int, prm_address: Int,
                          nparams: Int) -> Int:
    """Every subject's rate matrix (`pk_catalogue_fill`) across the host's cores, chunks of subjects per task
    (perf-audit-12: was a serial loop over the subjects). Returns the lowest failing subject (each task stops at
    its first failing subject, and the lowest one over the tasks is returned), or -1; the door raises it by name,
    as the serial loop did."""
    var gp = _F32A(unsafe_from_address=given_address)  # read only
    var pp = _F32A(unsafe_from_address=prm_address)
    var per = PK_SUBJECTS_PER_TASK
    var tasks = (s + per - 1) // per
    var first = List[Int](length=max(tasks, 1), fill=-1)
    var fp = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(first.unsafe_ptr()))

    def rows(task: Int) {imm gp, imm pp, imm fp, imm code, imm w, imm s, imm n, imm nparams, imm per}:
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            if not pk_catalogue_fill(code, gp, i * w, n, pp, i * nparams):
                fp[unsafe_offset=task] = i
                return

    host_parallelize(rows, tasks, 4 * s * nparams)
    for t in range(tasks):  # small-loop(tasks: the lowest failing subject)
        if first[t] >= 0:
            return first[t]
    _ = len(first)
    return -1


def pk_catalogue_fill(code: Int, p: MutPointer[Float32, MutAnyOrigin], pb: Int, n: Int,
                      prm: MutPointer[Float32, MutAnyOrigin], kb: Int) -> Bool:
    """The rate matrix (column-major, K[i, j] = d x_i / d x_j) of a one- or two-compartment model from one
    subject's parameters p[pb ..] in the estimator's order; False (nothing written) when a parameter is not
    finite and positive."""
    var w = pk_catalogue_params(code)
    for k in range(w):  # small-loop(parameters: the model's 2 to 5)
        var v = p[unsafe_offset=pb + k]
        if not (v > Float32(0)) or not ((v - v) == Float32(0)):
            return False
    for k in range(n * n):  # small-loop(states: the n x n matrix, n <= 3)
        prm[unsafe_offset=kb + k] = Float32(0)
    var o = 1 if code == PK_CAT_ONE_ORAL or code == PK_CAT_TWO_ORAL else 0
    var c = o   # the central compartment (0-based)
    var k10 = p[unsafe_offset=pb + o] / p[unsafe_offset=pb + o + 1]
    if o == 1:
        var ka = p[unsafe_offset=pb]
        prm[unsafe_offset=kb + 0 + 0 * n] = -ka
        prm[unsafe_offset=kb + c + 0 * n] = ka
    if code == PK_CAT_ONE or code == PK_CAT_ONE_ORAL:
        prm[unsafe_offset=kb + c + c * n] = -k10
        return True
    var k12 = p[unsafe_offset=pb + o + 2] / p[unsafe_offset=pb + o + 1]
    var k21 = p[unsafe_offset=pb + o + 2] / p[unsafe_offset=pb + o + 3]
    prm[unsafe_offset=kb + c + c * n] = -(k10 + k12)
    prm[unsafe_offset=kb + c + (c + 1) * n] = k21
    prm[unsafe_offset=kb + (c + 1) + c * n] = k12
    prm[unsafe_offset=kb + (c + 1) + (c + 1) * n] = -k21
    return True


def pk_reorder3(given_address: Int, prm_address: Int, s: Int, nparams: Int):
    """three_compartment_oral: params (KA, CL, V1, Q2, V2, Q3, V3) as the estimator's theta, into the closed form's
    order (CL, V1, Q2, V2, Q3, V3, KA) across the host's cores (perf-audit-12: was a serial loop)."""
    var gp3 = _F32A(unsafe_from_address=given_address)
    var pp3 = _F32A(unsafe_from_address=prm_address)
    var per3 = PK_SUBJECTS_PER_TASK
    var tasks3 = (s + per3 - 1) // per3

    def reorder(task: Int) {imm gp3, imm pp3, imm s, imm per3, imm nparams}:
        for i in range(task * per3, min(s, (task + 1) * per3)):  # the task's subjects
            for k in range(6):  # small-loop(parameters: CL .. V3)
                pp3[unsafe_offset=i * nparams + k] = gp3[unsafe_offset=i * PK3_PARAMS + 1 + k]
            pp3[unsafe_offset=i * nparams + 6] = gp3[unsafe_offset=i * PK3_PARAMS]

    host_parallelize(reorder, tasks3, 8 * s)


def pk_rate_rows(prm_address: Int, ka: Int, kshared: Bool, n: Int, nparams: Int, s: Int):
    """K row-major (K[i, j] = d x_i / d x_j; `kshared`: one matrix for every subject) into each subject's
    column-major words, the subjects split over the host's cores (lane audit-devices)."""
    var pp = _F32A(unsafe_from_address=prm_address)
    var per = PK_SUBJECTS_PER_TASK

    def kcopy(task: Int) {imm pp, imm ka, imm kshared, imm n, imm nparams, imm s, imm per}:
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            var base = 0 if kshared else i * n * n
            for r in range(n):  # small-loop(states: the rate matrix's rows, at most PK_NMAX)
                for c in range(n):  # small-loop(states: the rate matrix's columns, at most PK_NMAX)
                    pp[unsafe_offset=i * nparams + r + c * n] = _faddr(ka, base + r * n + c)

    host_parallelize(kcopy, (s + per - 1) // per, 2 * s * nparams)


def pk_pack_subjects(stats_address: Int, offsets_address: Int, count_address: Int, starts_address: Int, s: Int):
    """The four statistics arrays (nfev, njev, nlu, nsteps; their data addresses at `count_address`, 4 Ints) and
    the subjects' first records, written in one pass over the subjects split over the host's cores (lane
    audit-devices)."""
    var stp = _I32A(unsafe_from_address=stats_address)
    var ofp = _I32A(unsafe_from_address=offsets_address)
    var cap = MutPointer[Int, MutAnyOrigin](unsafe_from_address=count_address)
    var sta = starts_address
    var per = PK_SUBJECTS_PER_TASK

    def pack_subjects(task: Int) {imm stp, imm ofp, imm cap, imm sta, imm s, imm per}:
        var sp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=sta)
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            for w in range(2, PK_STAT_WORDS):  # small-loop(statistics: nfev, njev, nlu, nsteps)
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cap[unsafe_offset=w - 2])[unsafe_offset=i] = stp[unsafe_offset=i * PK_STAT_WORDS + w]
            sp[unsafe_offset=i] = ofp[unsafe_offset=i]

    host_parallelize(pack_subjects, (s + per - 1) // per, 32 * s)
