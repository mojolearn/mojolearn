# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the pharmacometrics numerics door's data passes (lane FW-FN1, wave 6): the loops over records, subjects
and time points that the door (bindings/pkpd_native_door.mojo) ran around its typed `PkpdDriver` call, MOVED
UNCHANGED from it (the records are laid out by the library's own column: pkpd/records.mojo): the subjects found from ID (count,
exclusive prefix, place), the per-subject rows (`_per_subject`'s fill and copy), the one- and two-compartment rate matrices (`_catalogue_matrices` / `_catalogue_fill`), three_compartment_oral's reorder, the
rate matrix's transpose, and the statistics PACK's per-subject pass. The same task counts, chunks, loops, stores and
expressions. The door admits each column (UNPACK), allocates each list or public array, hands the data addresses
here and names each buffer again after the call. Typed values and addresses only: no Python object, no Python
import. Split across the host's cores as before (host_parallelize over chunks). expm_multiply's time grid is
pkpd/expm_call.mojo's (lane w814): linalg alone calls it, and its library compiles none of this file."""
from core.host_parallel import host_parallelize
from core.pinned_scalar import pk_a, pk_q
from pkpd.codes import PK_STAT_WORDS, PK3_PARAMS

#: Records per host task of the subjects' search in ID (lane audit-devices).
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
    var k10 = pk_q(p[unsafe_offset=pb + o], p[unsafe_offset=pb + o + 1])
    if o == 1:
        var ka = p[unsafe_offset=pb]
        prm[unsafe_offset=kb + 0 + 0 * n] = -ka
        prm[unsafe_offset=kb + c + 0 * n] = ka
    if code == PK_CAT_ONE or code == PK_CAT_ONE_ORAL:
        prm[unsafe_offset=kb + c + c * n] = -k10
        return True
    var k12 = pk_q(p[unsafe_offset=pb + o + 2], p[unsafe_offset=pb + o + 1])
    var k21 = pk_q(p[unsafe_offset=pb + o + 2], p[unsafe_offset=pb + o + 3])
    prm[unsafe_offset=kb + c + c * n] = -pk_a(k10, k12)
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


# ---------------------------------------------------------------- lane w1116: the tangent units of `sensitivity`
# simulate(sensitivity=...) runs the engine once more over one unit per (direction, subject) (pkpd/codes.mojo THE
# TANGENT RUNS; pkpd/tangent_bodies.mojo). These passes lay the units out and read the answer back: once per call,
# split over the host's cores, and reached only by a caller who asked.
#: What a direction moves (the group `sensitivity` names; the direction's index d counts within it).
comptime PK_DIR_INITIAL = 0    # initial amount d
comptime PK_DIR_RATE = 1       # rate_matrix entry (d // m, d % m), the caller's row-major order
comptime PK_DIR_TERM = 2       # word d of the terms' parameters, in the terms' order
comptime PK_DIR_CATALOGUE = 3  # parameter d of a one- or two-compartment model, the estimator's order
comptime PK_DIR_THREE = 4      # parameter d of the three-compartment model, the closed form's order (CL .. V3, KA)
comptime PK_DIR_GIVEN = 5      # the caller's own direction rows: unit u's dK and dterms at given[u given_w ..] (a
                               # model built from other parameters: pharmadev's PBPK, pharmadev/door_run.mojo)
comptime PK_DIR_BIO = 6        # compartment d's bioavailability (lane w1116c: the engine's dose directions; K and the
comptime PK_DIR_LAG = 7        # terms do not move), compartment d's lag time,
comptime PK_DIR_MRATE = 8      # its modelled rate and its modelled duration (audit w1116a). THE FOUR ARE CONSECUTIVE IN
comptime PK_DIR_MDUR = 9       # THE DOSE MODIFIERS' BLOCK ORDER: block b's direction is PK_DIR_BIO + b (`pk_tangent_units`)


def pk_catalogue_tangent(code: Int, p: MutPointer[Float32, MutAnyOrigin], pb: Int, n: Int, d: Int,
                         dk: MutPointer[Float32, MutAnyOrigin], kb: Int):
    """The derivative of `pk_catalogue_fill`'s rate matrix with respect to its parameter d (the estimator's order: an
    oral model's KA first, then CL, V and for two compartments Q, V2), n x n column-major at dk[kb ..]. With
    k10 = CL / V, k12 = Q / V, k21 = Q / V2 and c the central compartment:
        KA:  K[0, 0] = -ka, K[c, 0] = ka                      -> -1, +1
        CL:  K[c, c] = -(k10 + k12)                           -> -1 / V
        V:   K[c, c], K[c + 1, c] = k12                       -> (k10 + k12) / V, -k12 / V
        Q:   K[c, c], K[c, c + 1] = k21, K[c + 1, c], K[c + 1, c + 1] = -k21
                                                              -> -1 / V, 1 / V2, 1 / V, -1 / V2
        V2:  K[c, c + 1], K[c + 1, c + 1]                     -> -k21 / V2, k21 / V2
    Quotients and one sum, as the fill's own (core/pinned_scalar.mojo's: a lent call makes them on the device)."""
    for k in range(n * n):  # small-loop(states: the n x n matrix, n <= 3)
        dk[unsafe_offset=kb + k] = Float32(0)
    var o = 1 if code == PK_CAT_ONE_ORAL or code == PK_CAT_TWO_ORAL else 0
    var c = o
    var two = code == PK_CAT_TWO or code == PK_CAT_TWO_ORAL
    var cl = p[unsafe_offset=pb + o]
    var v = p[unsafe_offset=pb + o + 1]
    var k10 = pk_q(cl, v)
    if o == 1 and d == 0:
        dk[unsafe_offset=kb + 0 + 0 * n] = Float32(-1.0)
        dk[unsafe_offset=kb + c + 0 * n] = Float32(1.0)
        return
    var which = d - o   # 0 CL, 1 V, 2 Q, 3 V2
    if which == 0:
        dk[unsafe_offset=kb + c + c * n] = -pk_q(Float32(1.0), v)
        return
    if not two:
        if which == 1:
            dk[unsafe_offset=kb + c + c * n] = pk_q(k10, v)
        return
    var q = p[unsafe_offset=pb + o + 2]
    var v2 = p[unsafe_offset=pb + o + 3]
    var k12 = pk_q(q, v)
    var k21 = pk_q(q, v2)
    if which == 1:
        dk[unsafe_offset=kb + c + c * n] = pk_q(pk_a(k10, k12), v)
        dk[unsafe_offset=kb + (c + 1) + c * n] = -pk_q(k12, v)
    elif which == 2:
        dk[unsafe_offset=kb + c + c * n] = -pk_q(Float32(1.0), v)
        dk[unsafe_offset=kb + c + (c + 1) * n] = pk_q(Float32(1.0), v2)
        dk[unsafe_offset=kb + (c + 1) + c * n] = pk_q(Float32(1.0), v)
        dk[unsafe_offset=kb + (c + 1) + (c + 1) * n] = -pk_q(Float32(1.0), v2)
    elif which == 3:
        dk[unsafe_offset=kb + c + (c + 1) * n] = -pk_q(k21, v2)
        dk[unsafe_offset=kb + (c + 1) + (c + 1) * n] = pk_q(k21, v2)


def pk_three_matrix(p: MutPointer[Float32, MutAnyOrigin], pb: Int, n: Int, d: Int,
                    k: MutPointer[Float32, MutAnyOrigin], kb: Int):
    """The three-compartment model's system matrix (pkpd/linear3_bodies.mojo `pk3_setup`'s A: n = 3 the IV route, 4
    the oral one with the depot first), or with d >= 0 its derivative with respect to parameter d of the closed
    form's row (0 CL, 1 V1, 2 Q2, 3 V2, 4 Q3, 5 V3, 6 KA), n x n column-major at k[kb ..]. With k10 = CL / V1,
    k12 = Q2 / V1, k21 = Q2 / V2, k13 = Q3 / V1, k31 = Q3 / V3 and c the central compartment:
        A[c, c] = -(k10 + k12 + k13), A[c, c + 1] = k21, A[c, c + 2] = k31, A[c + 1, c] = k12, A[c + 1, c + 1] = -k21,
        A[c + 2, c] = k13, A[c + 2, c + 2] = -k31; oral: A[0, 0] = -KA, A[1, 0] = KA.
    The sensitivities of this model are those of this linear system, the function its closed form evaluates."""
    for w in range(n * n):  # small-loop(states: the n x n matrix, n <= 4)
        k[unsafe_offset=kb + w] = Float32(0)
    var c = 1 if n == 4 else 0
    var cl = p[unsafe_offset=pb + 0]
    var v1 = p[unsafe_offset=pb + 1]
    var q2 = p[unsafe_offset=pb + 2]
    var v2 = p[unsafe_offset=pb + 3]
    var q3 = p[unsafe_offset=pb + 4]
    var v3 = p[unsafe_offset=pb + 5]
    var k10 = pk_q(cl, v1)
    var k12 = pk_q(q2, v1)
    var k21 = pk_q(q2, v2)
    var k13 = pk_q(q3, v1)
    var k31 = pk_q(q3, v3)
    if d < 0:
        k[unsafe_offset=kb + c + c * n] = -pk_a(pk_a(k10, k12), k13)
        k[unsafe_offset=kb + c + (c + 1) * n] = k21
        k[unsafe_offset=kb + c + (c + 2) * n] = k31
        k[unsafe_offset=kb + (c + 1) + c * n] = k12
        k[unsafe_offset=kb + (c + 1) + (c + 1) * n] = -k21
        k[unsafe_offset=kb + (c + 2) + c * n] = k13
        k[unsafe_offset=kb + (c + 2) + (c + 2) * n] = -k31
        if n == 4:
            var ka = p[unsafe_offset=pb + 6]
            k[unsafe_offset=kb + 0] = -ka
            k[unsafe_offset=kb + 1] = ka
        return
    if d == 0:    # CL
        k[unsafe_offset=kb + c + c * n] = -pk_q(Float32(1.0), v1)
    elif d == 1:  # V1
        k[unsafe_offset=kb + c + c * n] = pk_q(pk_a(pk_a(k10, k12), k13), v1)
        k[unsafe_offset=kb + (c + 1) + c * n] = -pk_q(k12, v1)
        k[unsafe_offset=kb + (c + 2) + c * n] = -pk_q(k13, v1)
    elif d == 2:  # Q2
        k[unsafe_offset=kb + c + c * n] = -pk_q(Float32(1.0), v1)
        k[unsafe_offset=kb + c + (c + 1) * n] = pk_q(Float32(1.0), v2)
        k[unsafe_offset=kb + (c + 1) + c * n] = pk_q(Float32(1.0), v1)
        k[unsafe_offset=kb + (c + 1) + (c + 1) * n] = -pk_q(Float32(1.0), v2)
    elif d == 3:  # V2
        k[unsafe_offset=kb + c + (c + 1) * n] = -pk_q(k21, v2)
        k[unsafe_offset=kb + (c + 1) + (c + 1) * n] = pk_q(k21, v2)
    elif d == 4:  # Q3
        k[unsafe_offset=kb + c + c * n] = -pk_q(Float32(1.0), v1)
        k[unsafe_offset=kb + c + (c + 2) * n] = pk_q(Float32(1.0), v3)
        k[unsafe_offset=kb + (c + 2) + c * n] = pk_q(Float32(1.0), v1)
        k[unsafe_offset=kb + (c + 2) + (c + 2) * n] = -pk_q(Float32(1.0), v3)
    elif d == 5:  # V3
        k[unsafe_offset=kb + c + (c + 2) * n] = -pk_q(k31, v3)
        k[unsafe_offset=kb + (c + 2) + (c + 2) * n] = pk_q(k31, v3)
    elif d == 6 and n == 4:  # KA (the IV route does not read it: its derivative is 0)
        k[unsafe_offset=kb + 0] = Float32(-1.0)
        k[unsafe_offset=kb + 1] = Float32(1.0)


def pk_tangent_units(group: Int, three: Bool, code: Int, ka_first: Bool, linear: Bool, m: Int, s: Int, dirs: Int,
                     base_address: Int, base_stride: Int, given_address: Int, given_w: Int, dmod_address: Int,
                     x0_address: Int, row_address: Int, row_stride: Int, tdmod_address: Int, tx0_address: Int,
                     half: Int):
    """The tangent units' parameter rows, dose modifiers and initial states: unit u = d s + i is subject i along
    direction d of `group` (PK_DIR_*), 2 m states.
    The subject's K: the first m m words of its row at base[i base_stride ..] (column-major), or with `three` the
    matrix of its closed-form row there (`pk_three_matrix`). dK by the group: one entry 1 (PK_DIR_RATE), the
    catalogue's derivative (PK_DIR_CATALOGUE, from the subject's parameters at given[i given_w ..]), the closed
    form's (PK_DIR_THREE; `ka_first`: the caller's order is KA, CL .. V3), else 0.
    `linear` (the unit runs as PK_METHOD_EXPM_TANGENT): the row is the 2 m x 2 m matrix [[K, 0], [dK, K]],
    column-major, row_stride = 4 m m. Else (an ODE method): the subject's row (K and the terms' parameters: the
    first `half` words of its base row, which lies at the stride base_stride) and then the direction's (dK and the
    terms' dparameters: word d is 1 for PK_DIR_TERM; the caller's own words for PK_DIR_GIVEN), row_stride = 2 half.
    Dose modifiers (4 blocks of 2 m a unit): the subject's own for the amounts; in the words of the derivative's
    compartments, which no record doses, the direction of the modifiers: 1 at bioavailability d (PK_DIR_BIO), at
    lag time d (PK_DIR_LAG), at modelled rate d (PK_DIR_MRATE) or at modelled duration d (PK_DIR_MDUR), 0 everywhere
    else (pkpd/engine.mojo THE DOSE DIRECTIONS). Initial states: the subject's, then e_d for
    PK_DIR_INITIAL, else 0. Units are split over the host's cores (each writes its own rows)."""
    var base = _F32A(unsafe_from_address=base_address)      # read only
    var given = _F32A(unsafe_from_address=given_address)    # read only (0 unless PK_DIR_CATALOGUE)
    var dmod = _F32A(unsafe_from_address=dmod_address)      # read only
    var x0 = _F32A(unsafe_from_address=x0_address)          # read only
    var row = _F32A(unsafe_from_address=row_address)
    var tdmod = _F32A(unsafe_from_address=tdmod_address)
    var tx0 = _F32A(unsafe_from_address=tx0_address)
    var units = dirs * s
    var per = PK_SUBJECTS_PER_TASK
    var tasks = (units + per - 1) // per
    var mm = m * m
    # one unit's K and dK, 2 m m words a task
    var scratch = List[Float32](length=max(tasks, 1) * 2 * mm, fill=Float32(0))
    var sp = _F32A(unsafe_from_address=Int(scratch.unsafe_ptr()))

    def fill(task: Int) {imm base, imm given, imm dmod, imm x0, imm row, imm tdmod, imm tx0, imm sp, imm group,
                         imm three, imm code, imm ka_first, imm linear, imm m, imm s, imm units, imm per, imm mm,
                         imm base_stride, imm given_w, imm row_stride, imm half}:
        for u in range(task * per, min(units, (task + 1) * per)):  # the task's units
            pk_tangent_unit(base, given, dmod, x0, row, tdmod, tx0, sp, task * 2 * mm, group, three, code, ka_first, linear,
                            m, s, base_stride, given_w, row_stride, half, u)

    host_parallelize(fill, tasks, units * (4 * mm + half + 10 * m))
    _ = len(scratch)  # written by every task above


@always_inline
def pk_tangent_unit(base: _F32A, given: _F32A, dmod: _F32A, x0: _F32A, row: _F32A, tdmod: _F32A, tx0: _F32A, sp: _F32A,
                    kat: Int, group: Int, three: Bool, code: Int, ka_first: Bool, linear: Bool, m: Int, s: Int,
                    base_stride: Int, given_w: Int, row_stride: Int, half: Int, u: Int):
    """Unit u of `pk_tangent_units`, its K and dK made in the 2 m m scratch words at sp[kat ..]: the one body of the host's
    pass and of a lent call's launch (pkpd/door_device.mojo)."""
    var mm = m * m
    var n2 = 2 * m
    var dat = kat + mm
    var d = u // s
    var i = u % s
    # K and dK of this unit
    if three:
        pk_three_matrix(base, i * base_stride, m, -1, sp, kat)
    else:
        for w in range(mm):  # small-loop(states: the subject's m x m matrix)
            sp[unsafe_offset=kat + w] = base[unsafe_offset=i * base_stride + w]
    for w in range(mm):  # small-loop(states: dK, 0 unless the group moves K)
        sp[unsafe_offset=dat + w] = Float32(0)
    if group == PK_DIR_RATE:
        sp[unsafe_offset=dat + (d // m) + (d % m) * m] = Float32(1.0)
    elif group == PK_DIR_CATALOGUE:
        pk_catalogue_tangent(code, given, i * given_w, m, d, sp, dat)
    elif group == PK_DIR_THREE:
        var dd = d
        if ka_first:
            dd = 6 if d == 0 else d - 1
        pk_three_matrix(base, i * base_stride, m, dd, sp, dat)
    elif group == PK_DIR_GIVEN:
        for w in range(mm):  # small-loop(states: the caller's dK of this unit)
            sp[unsafe_offset=dat + w] = given[unsafe_offset=u * given_w + w]
    var rb = u * row_stride
    if linear:
        for c in range(m):  # small-loop(states: the 2 m x 2 m matrix's four blocks, by column)
            for r in range(m):  # small-loop(states: one column's rows)
                var kv = sp[unsafe_offset=kat + r + c * m]
                row[unsafe_offset=rb + r + c * n2] = kv
                row[unsafe_offset=rb + m + r + c * n2] = sp[unsafe_offset=dat + r + c * m]
                row[unsafe_offset=rb + r + (m + c) * n2] = Float32(0)
                row[unsafe_offset=rb + m + r + (m + c) * n2] = kv
    else:
        for w in range(half):  # small-loop(the subject's row: K and the terms' parameters)
            row[unsafe_offset=rb + w] = base[unsafe_offset=i * base_stride + w]
            row[unsafe_offset=rb + half + w] = Float32(0)
        for w in range(mm):  # small-loop(states: dK)
            row[unsafe_offset=rb + half + w] = sp[unsafe_offset=dat + w]
        if group == PK_DIR_TERM:
            row[unsafe_offset=rb + half + mm + d] = Float32(1.0)
        elif group == PK_DIR_GIVEN:
            for w in range(mm, half):  # small-loop(the caller's dterms of this unit)
                row[unsafe_offset=rb + half + w] = given[unsafe_offset=u * given_w + w]
    for b in range(4):  # small-loop(the four dose modifiers)
        for k in range(m):  # small-loop(states)
            tdmod[unsafe_offset=u * 4 * n2 + b * n2 + k] = dmod[unsafe_offset=i * 4 * m + b * m + k]
            # the derivative's compartments: THE DIRECTION of the dose modifiers (pkpd/engine.mojo THE DOSE DIRECTIONS),
            # 1 at the compartment a dose direction asks and 0 everywhere else (block b of F, ALAG, R, D is the group
            # PK_DIR_BIO + b)
            tdmod[unsafe_offset=u * 4 * n2 + b * n2 + m + k] = (
                Float32(1.0) if k == d and group == PK_DIR_BIO + b else Float32(0))
    for k in range(m):  # small-loop(states)
        tx0[unsafe_offset=u * n2 + m + k] = Float32(1.0) if group == PK_DIR_INITIAL and k == d else Float32(0)
        tx0[unsafe_offset=u * n2 + k] = x0[unsafe_offset=i * m + k]


def pk_tangent_columns(columns_f: Int, columns_i: Int, rows: Int, dirs: Int, tiled_f: Int, tiled_i: Int):
    """The record columns of the tangent units: each given column of `rows` values (a block of four addresses of
    float32 columns and four of int32 ones; 0: not given, left as it is) repeated `dirs` times, direction d's records
    at [d rows, (d + 1) rows) of the column at tiled_f[k] / tiled_i[k] (their addresses, written by the caller for
    the given columns). Split over the host's cores by record."""
    var cf = MutPointer[Int, MutAnyOrigin](unsafe_from_address=columns_f)
    var ci = MutPointer[Int, MutAnyOrigin](unsafe_from_address=columns_i)
    var tf = MutPointer[Int, MutAnyOrigin](unsafe_from_address=tiled_f)
    var ti = MutPointer[Int, MutAnyOrigin](unsafe_from_address=tiled_i)
    var chunk = PK_PACK_CHUNK
    var total = rows * dirs
    var tasks = (total + chunk - 1) // chunk

    def tile(task: Int) {imm cf, imm ci, imm tf, imm ti, imm rows, imm total, imm chunk}:
        for k in range(4):  # small-loop(the four float32 columns, then the four int32 ones)
            var src_f = cf[unsafe_offset=k]
            if src_f != 0:
                var sfp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src_f)
                var dfp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=tf[unsafe_offset=k])
                for r in range(task * chunk, min(total, (task + 1) * chunk)):  # the task's records
                    dfp[unsafe_offset=r] = sfp[unsafe_offset=r % rows]
            var src_i = ci[unsafe_offset=k]
            if src_i != 0:
                var sip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src_i)
                var dip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ti[unsafe_offset=k])
                for r in range(task * chunk, min(total, (task + 1) * chunk)):  # the task's records
                    dip[unsafe_offset=r] = sip[unsafe_offset=r % rows]

    host_parallelize(tile, tasks, 8 * total)


def pk_tangent_offsets(offsets_address: Int, s: Int, rows: Int, dirs: Int, unit_offsets_address: Int):
    """The first record of every tangent unit (dirs s + 1 words): unit d s + i starts at d rows + offsets[i]; the
    last word is dirs rows."""
    var ofp = _I32A(unsafe_from_address=offsets_address)
    var uop = _I32A(unsafe_from_address=unit_offsets_address)
    var units = dirs * s
    var per = PK_SUBJECTS_PER_TASK
    var tasks = (units + per - 1) // per

    def place(task: Int) {imm ofp, imm uop, imm s, imm rows, imm units, imm per}:
        for u in range(task * per, min(units, (task + 1) * per)):  # the task's units
            uop[unsafe_offset=u] = Int32((u // s) * rows) + ofp[unsafe_offset=u % s]

    host_parallelize(place, tasks, 2 * units)
    uop[unsafe_offset=units] = Int32(dirs * rows)


def pk_tangent_pack(amounts_address: Int, rows: Int, m: Int, dirs: Int, dst_address: Int):
    """The answer: sensitivities[r, i, d] = the tangent run's state m + i of record d rows + r (its amounts are
    (dirs rows, 2 m); the answer is (rows, m, dirs), row-major). Split over the host's cores by record."""
    var src = _F32A(unsafe_from_address=amounts_address)  # read only
    var dst = _F32A(unsafe_from_address=dst_address)
    var chunk = PK_PACK_CHUNK
    var tasks = (rows + chunk - 1) // chunk
    var n2 = 2 * m

    def pack(task: Int) {imm src, imm dst, imm rows, imm m, imm dirs, imm chunk, imm n2}:
        for r in range(task * chunk, min(rows, (task + 1) * chunk)):  # the task's records
            for i in range(m):  # small-loop(states)
                for d in range(dirs):  # small-loop(directions: the group's parameters)
                    dst[unsafe_offset=(r * m + i) * dirs + d] = src[unsafe_offset=(d * rows + r) * n2 + m + i]

    host_parallelize(pack, tasks, rows * m * dirs)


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
