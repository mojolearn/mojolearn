# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEQUENTIAL-MODELS FAMILY AS A MEMBER: family 46 SEQMC (core/member_abi.mojo; lane N-SEQSS, pass 3 wave 1,
docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, 5.3). One entry, `seqmc_member_v2`, named directly by the C library's route
row (core/member_route_rows_p3seqss.mojo); the schema is core/schema/seqmc.json, its hooks seqmc/seqmc_schema.mojo.

ONE BODY. The member writes the requests of seqmc/words.mojo (the hidden Markov models: seqmc/hmm_run.mojo
`HmmRequest.read`'s order; the particle filter: seqmc/pf_run.mojo `PfRequest.read`'s) and runs them through the
family's typed entry the route names (`route.entry`: seqmc/host_native_entry.mojo `seqmc_host_native_v1` over
seqmc/run.mojo `run_host` on the CPU column, seqmc/native_entry.mojo `seqmc_native_v1` over seqmc/device.mojo
`run_device` on a GPU column), operation SEQMC_OP_DEVICE_RUN: the RUN the Python door reaches (bindings/seqmc_unpack.mojo
`seq_run`), on the same words, so the bits are the door's on every column. What the door decides in UNPACK from the
Python objects (the observations and lengths, the initialization flags of hmmlearn's `_needs_init`, the parameters'
shapes and sums, the model block of `_read_model`, the data's shape) is decided HERE, in the door's order and words
(`seqmc_hmm_fit_job`, `seqmc_hmm_infer_job`, `seqmc_model_words`, `seqmc_pf_job`): the Python pass switches the doors to
these functions and deletes their copies (one body).

Kinds: 0 CategoricalHMM, 1 GaussianHMM, 2 ParticleFilter, 3 LinearGauss, 4 MVLinearGauss, 5 StochVol, 6 BearingsOnly,
7 UserStateSpace (3-7 are SPEC values: NEW keeps their words, ParticleFilter copies them; no operation of their own).

MEMBER_OP_NEW words (core/schema/seqmc.json; float64 each):
  the HMMs (19): [0] kind, [1] n_components, [2] startprob_prior, [3] transmat_prior, [4] emissionprob_prior (1.0
    Gaussian), [5] n_features, [6] n_features given, [7] algorithm (1 viterbi, 2 map, 3 another value), [8] seed,
    [9] n_iter, [10] tol, [11] params bits, [12] init_params bits (seqmc/hmm_em.mojo HMM_P_*), [13] spherical,
    [14] min_covar, [15] means_prior, [16] means_weight, [17] covars_prior, [18] covars_weight.
  ParticleFilter (8 + the model): [0] 2, [1] N, [2] resampling (0 systematic, 1 stratified, 2 qmc=True), [3] ESSrmin,
    [4] auxiliary, [5] seed, [6] the model's kind (-1 none), [7] its word count S, then its S words, then for a
    UserStateSpace the byte counts of its two program paths and their bytes (seqmc/seqmc_schema.mojo).
  LinearGauss (6): [1] sigmaX [2] sigmaY [3] rho [4] sigma0 [5] sigma0 given. MVLinearGauss (19 + data): matrix_words
    headers F 1, G 4, covX 7, covY 10, mu0 13, cov0 16, their float32 data after word 18 in that order. StochVol (4):
    [1] mu [2] rho [3] sigma. BearingsOnly (11 + sigma0): [1] sigmaX [2] sigmaY [3] dt [4..7] x0 [8] [9] sensor
    [10] sigma0's count, its values after word 10. UserStateSpace (7 + data): mu0 header 1, cov0 header 4.

THE CALLS. HMMs: FIT (X, the fit's option words: lengths given (1) or None (0) at 0, its count at 1 and its values
after it), SCORE (call.value), SCORE_SAMPLES (dst one value, the log-likelihood; call.y n x K float64 posteriors),
PREDICT_PROBA (dst n x K), PREDICT (dst n states), PREDICT + MEMBER_FAMILY_QUERY 0 = decode (dst one value; call.y n
int64 states; option word 0 the algorithm, 1 lengths given, 2 lengths' count). X: categorical one column of symbols; Gaussian n x D. Every dst is written in the
dtype the core hands it (float32 / float64 / int32 / int64). IMPORT (float64 or float32 host words) of FAMILY ..
FAMILY+3 and SCALARS on any state: hmmlearn's way to start a fit or answer from set parameters. ParticleFilter: FIT =
`filter(data)` (X: one filter of x.rows steps, or x.steps = T with x.rows filters).

Blocks (EXPORT by name; float64 unless said): HMMs FAMILY startprob 1 x K, FAMILY+1 transmat K x K, FAMILY+2
emissionprob K x M / means K x D, FAMILY+3 covars K x D*D (hmmlearn's full form), FAMILY+4 the monitor's history
1 x h, SCALARS [K, M or D, iterations, converged, h, spherical]. ParticleFilter FAMILY logLt b x 1, FAMILY+1 logLts
b x T, FAMILY+2 ESSs b x T, FAMILY+3 rs_flags b x T int64, FAMILY+4 means (b T) x dx, FAMILY+5 vars, FAMILY+6 X_
(b N) x dx, FAMILY+7 lw b x N.

PARALLEL PLAN: the sequences, the particles and the filters are the independent units: RUN splits them over the host's
cores (seqmc/hmm_run.mojo `tasks_for`, seqmc/pf_run.mojo) or the device's threads. The member adds per call: one
parallel scan of X (finiteness; the symbols' check and maximum), the lengths (integer work over the sequences: the
door's), K-sized parameter checks and copies, and the widening of the outputs into the caller's dtype or the float64
blocks (one parallel pass over the output's elements, `_widen`). A single sequence's or filter's recursion is serial by
nature (RUN's). SERIAL BY NATURE here: the store's bookkeeping, K-sized words.

THE STATE STORE: a process-wide store of fixed chunks (the core/manifold_member.mojo form), one slot by name, so two
binaries that compile this file share it. LIFETIME: nothing points into a caller's buffer after a call. THE GIL:
MEMBER_GIL_FREE (the RUN entries are the ones the door calls with the GIL released; the store has its own lock).
"""
from std.memory import unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_SCORE,
    MEMBER_CAN_SCORE_SAMPLES, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_GIL_FREE, MEMBER_IGNORES_Y,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_core import MEMBER_BLOCK_BY_INDEX  # lane w19-core: the HMMs' state walk
from core.member_walk import walk_name
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT
from core.abi.abi_given import MEMBER_ROWS_TOGETHER
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_PREDICT
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_finite, member_handoff_route, member_word_view
# lane w1132b
from core.io.io_core import member_handoff_free
from core.io.io_words import member_handoff_label_codes
from std.memory import bitcast
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.entry_table import entry_ref_call
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_finite_scan import host_all_finite_f32
from core.seed_u64 import seed_of_word
from core.cluster_member_words import member_words_take_f32, member_words_f32_slots, member_words_take_text, member_words_byte_slots
from seqmc.native_abi import SEQMC_OP_DEVICE_RUN
from seqmc.words import Words
from seqmc.arith import ml, sb, dv
from seqmc.hmm import EMIT_CATEGORICAL, EMIT_GAUSSIAN
from seqmc.hmm_em import HMM_P_START, HMM_P_TRANS, HMM_P_EMIT, HMM_P_COVARS
from seqmc.hmm_run import RUN_HMM_FIT, RUN_HMM_POSTERIOR, RUN_HMM_VITERBI, HMM_OUT_ITER, HMM_OUT_CONVERGED, HMM_OUT_WORDS, tasks_for
from seqmc.pf import SEQ_PF_DIM, OBS_LINEAR, OBS_SV, OBS_BEARING, OBS_USER, RESAMPLE_QMC
from seqmc.pf_run import RUN_PF_FILTER, PM_C, PM_F, PM_COVX, PM_MU0, PM_COV0, PM_G, PM_COVY, PM_SX, PM_SY, PM_WORDS
from seqmc.seqmc_schema import (
    SEQMC_KIND_CATEGORICAL, SEQMC_KIND_GAUSSIAN, SEQMC_KIND_FILTER, SEQMC_KIND_LINEAR_GAUSS, SEQMC_KIND_MV_LINEAR_GAUSS,
    SEQMC_KIND_STOCH_VOL, SEQMC_KIND_BEARINGS, SEQMC_KIND_USER, SEQMC_PF_WORDS, SEQMC_PF_MODEL_TEXT,
    SEQMC_PF_MODEL_KIND_WORD, SEQMC_PF_MODEL_COUNT_WORD, SEQMC_PF_QMC,
)
from core.seqmc_pf_words import SEQMC_PF_STORE_HISTORY_WORD  # task T17
from usermodel.lower import um_lower_file, um_plan_header
from usermodel.words import UH_NIN, uh_in_size, UH_OUTN, UH_SLOTS

#: the largest symbol, row count and particle count the family takes (bindings/seqmc_unpack.mojo SEQ_INDEX_LIMIT)
comptime SEQMC_INDEX_LIMIT = 16777216
#: the words of each kind before its data (core/schema/seqmc.json "words")
comptime SEQMC_HMM_WORDS = 19
comptime SEQMC_LG_WORDS = 6
comptime SEQMC_MVLG_WORDS = 19
comptime SEQMC_SV_WORDS = 4
comptime SEQMC_BO_WORDS = 11
comptime SEQMC_USER_WORDS = 7
#: the decode query (core/schema/seqmc.json "decode": PREDICT query 0)
comptime SEQMC_QUERY_DECODE = 0
comptime SEQMC_HMM_SCALARS = 6
comptime SEQMC_BLOCKS = 8
# task T17 (2026-12-22), ParticleFilter by name only (their own range): store_history=True's ancestors A_ and their
# genealogy B_ (int64 (n_filters * T) x N each; `_export`, `_pf_genealogy`)
comptime _BLOCK_PF_ANCESTORS = MEMBER_BLOCK_FAMILY + 30
comptime _BLOCK_PF_GENEALOGY = MEMBER_BLOCK_FAMILY + 31

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _IP = MutPointer[Int, MutUntrackedOrigin]
# MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the store has its lock; the entries
# (seqmc/native_entry.mojo) are API tables published once, the model programs (usermodel) are built from the call's
# words; no other state is reached. So its C calls take no process lock.
comptime _HMM_CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_SCORE
    | MEMBER_CAN_SCORE_SAMPLES | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE | MEMBER_IGNORES_Y
    | MEMBER_ROWS_TOGETHER)
comptime _PF_CAPABILITIES = MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_GIL_FREE | MEMBER_IGNORES_Y
comptime _SPEC_CAPABILITIES = MEMBER_GIL_FREE


struct SeqmcMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var words: List[Float64]          # every NEW word (a filter's include its model's)
    var blocks: List[List[Float64]]   # FAMILY + j (j < SEQMC_BLOCKS), float64
    var rows: List[Int]
    var cols: List[Int]
    var given: List[Bool]             # HMMs: the block is set (fitted or imported)
    var rs: List[Int64]               # ParticleFilter rs_flags_ (FAMILY+3), int64
    var scalars: List[Float64]        # HMMs: SEQMC_HMM_SCALARS words
    var fitted_features: Int          # HMMs: the n_features a fit wrote (0 none): hmmlearn's attribute
    var has_result: Bool              # ParticleFilter: filter ran
    # task T17 (V4): ParticleFilter with store_history=True: every step's ancestors A_ (n_filters x T x N, int64) as
    # the filter wrote them, and the genealogy B_ made from them at its first read (empty until then); both empty
    # for a filter without store_history
    var anc: List[Int64]
    var gen: List[Int64]

    def __init__(out self):
        self.anc = List[Int64]()
        self.gen = List[Int64]()
        self.kind = 0
        self.words = List[Float64]()
        self.blocks = List[List[Float64]]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.given = List[Bool]()
        for _ in range(SEQMC_BLOCKS):  # small-loop(the eight block slots, once per construction)
            self.blocks.append(List[Float64]())
            self.rows.append(0)
            self.cols.append(0)
            self.given.append(False)
        self.rs = List[Int64]()
        self.scalars = List[Float64](length=SEQMC_HMM_SCALARS, fill=0.0)
        self.fitted_features = 0
        self.has_result = False


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# SeqmcMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's state is freed after the unlock). V3: the store became MemberStoreTable[SeqmcMemberSlot] (generation / live
# moved from the slot to the store's cell); name and version moved together.
# V4 (task T17, 2026-12-22): SeqmcMemberSlot gained `anc` and `gen` (ParticleFilter's store_history ancestors).
comptime _STORE = MemberStore[SeqmcMemberSlot, "MojolearnSeqmcMemberStoreV4", 4, "sequential-models", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[SeqmcMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var slot_value: SeqmcMemberSlot) raises -> Int:
    """A new handle holding the state the caller built (outside the store's lock)."""
    return _STORE.mint(slot_value^)


def _class_name(kind: Int) -> String:
    if kind == SEQMC_KIND_CATEGORICAL:
        return "CategoricalHMM"
    if kind == SEQMC_KIND_GAUSSIAN:
        return "GaussianHMM"
    if kind == SEQMC_KIND_FILTER:
        return "ParticleFilter"
    if kind == SEQMC_KIND_LINEAR_GAUSS:
        return "LinearGauss"
    if kind == SEQMC_KIND_MV_LINEAR_GAUSS:
        return "MVLinearGauss"
    if kind == SEQMC_KIND_STOCH_VOL:
        return "StochVol"
    if kind == SEQMC_KIND_BEARINGS:
        return "BearingsOnly"
    return "UserStateSpace"


# ---------------------------------------------------------------- shared helpers


def _run(call: _CallPtr, words: Words) raises:
    """RUN through the route's typed entry (host or device column), the request words read in place; the entry
    raises the family's refusal in its words."""
    var addresses: List[Int] = [words.address()]
    var counts: List[Int] = [words.count()]
    _ = entry_ref_call(call[].route.entry, SEQMC_OP_DEVICE_RUN, addresses, counts, List[Float64]())
    _ = words.count()  # read in place by the entry above


def _widen(dst: Int, dst_dtype: Int, src: Int, src_int: Bool, count: Int):
    """`count` float32 (or int32, `src_int`) words at `src` written into `dst` in `dst_dtype` (float32, float64, int32,
    int64): exact widening, the door's `seq_f32_wide` / `seq_i64_out`. One parallel pass over the elements (the
    dtype is chosen once per task, outside the element loop)."""
    if count <= 0:
        return
    var tasks = tasks_for(count, count)
    var chunk = host_predict_chunk(count, tasks)

    def task(t: Int) {imm dst, imm dst_dtype, imm src, imm src_int, imm count, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        if src_int:
            var s = _I32P(unsafe_from_address=src)
            if dst_dtype == MEMBER_I64:
                var d = _I64P(unsafe_from_address=dst)
                for i in range(lo, hi):  # this task's elements
                    d[unsafe_offset=i] = Int64(s[unsafe_offset=i])
            elif dst_dtype == MEMBER_F64:
                var d = _F64P(unsafe_from_address=dst)
                for i in range(lo, hi):  # this task's elements
                    d[unsafe_offset=i] = Float64(s[unsafe_offset=i])
            elif dst_dtype == MEMBER_F32:
                var d = _F32P(unsafe_from_address=dst)
                for i in range(lo, hi):  # this task's elements
                    d[unsafe_offset=i] = Float32(s[unsafe_offset=i])
            else:
                var d = _I32P(unsafe_from_address=dst)
                for i in range(lo, hi):  # this task's elements
                    d[unsafe_offset=i] = s[unsafe_offset=i]
            return
        var s = _F32P(unsafe_from_address=src)
        if dst_dtype == MEMBER_F64:
            var d = _F64P(unsafe_from_address=dst)
            for i in range(lo, hi):  # this task's elements
                d[unsafe_offset=i] = Float64(s[unsafe_offset=i])
        else:
            var d = _F32P(unsafe_from_address=dst)
            for i in range(lo, hi):  # this task's elements
                d[unsafe_offset=i] = s[unsafe_offset=i]

    host_parallelize(task, tasks)


def _widened(src: List[Float32], count: Int) -> List[Float64]:
    """The first `count` float32 words as float64 (exact; one parallel pass)."""
    var out = List[Float64](length=max(count, 0), fill=0.0)
    _widen(Int(out.unsafe_ptr()), MEMBER_F64, Int(src.unsafe_ptr()), False, count)
    _ = len(src)
    return out^


def _put_scalar(dst: MemberMatrix, value: Float64) raises:
    """A scalar output (one element) into the core's dst view, in its dtype."""
    if not dst.given():
        return
    if dst.dtype == MEMBER_F64:
        _F64P(unsafe_from_address=dst.data)[unsafe_offset=0] = value
    elif dst.dtype == MEMBER_F32:
        _F32P(unsafe_from_address=dst.data)[unsafe_offset=0] = Float32(value)
    else:
        raise Error("TypeError: the output buffer of a single value is float32 or float64")


def _need_dst(dst: MemberMatrix, rows: Int, cols: Int, who: String, what: StaticString) raises:
    """A dense host output view of rows x cols; the refusal names `who` + `what` (built only when it refuses:
    care-trees-stats, was one String concatenation per call on the accepting path)."""
    if not dst.given() or dst.rows * dst.cols != rows * cols or dst.stride != dst.cols or dst.offset != 0:
        raise Error("ValueError: " + who + String(what) + ": the output buffer has shape (" + String(rows) + ", " + String(cols) + "), contiguous and row-major")


from core.member_call_words import member_option_span as _options


# ---------------------------------------------------------------- the observations


struct SeqObs(Movable):
    """The admitted observations (the door's `_Obs`): float32 rows (Gaussian) or int32 symbols (categorical), the
    sequences' offsets and lengths."""
    var sym: List[Int32]
    var sym_word: Int  # the symbols' hand-off slot, a negative word (`sym` is then empty); 0: `sym`
    var x: Int
    var top: Int
    var n: Int
    var d: Int
    var off: List[Int32]
    var lens: List[Int32]

    def __init__(out self):
        self.sym = List[Int32]()
        self.sym_word = 0
        self.x = 0
        self.top = -1
        self.n = 0
        self.d = 1
        self.off = List[Int32]()
        self.lens = List[Int32]()


def seqmc_symbols(x: MemberMatrix, who: String, mut dst: List[Int32]) raises -> Int:
    """Categorical observations (n x 1) as int32 symbols (the door's `seq_symbols`): finite, one column, every value
    a non-negative integer below SEQMC_INDEX_LIMIT; the largest symbol. One parallel pass."""
    var n = x.rows
    if not host_all_finite_f32(_F32P(unsafe_from_address=x.data), n * x.cols):
        raise Error("ValueError: " + who + ": X must be finite (NaN or infinity found)")
    if x.cols != 1:
        raise Error("ValueError: " + who + ": X must have one column of symbols, got " + String(x.cols))
    dst = List[Int32](length=max(n, 1), fill=Int32(0))
    var src = x.data
    var dstp = Int(dst.unsafe_ptr())
    var tasks = tasks_for(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var best = List[Int](length=tasks, fill=0)
    var bp = Int(best.unsafe_ptr())

    def scan(task: Int) {imm src, imm dstp, imm bp, imm n, imm chunk}:
        var s = _F32P(unsafe_from_address=src)
        var d = _I32P(unsafe_from_address=dstp)
        var hi = -1
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # this task's rows
            var v = Float64(s[unsafe_offset=i])
            var iv = Int(v)
            if v < 0.0 or Float64(iv) != v or iv >= SEQMC_INDEX_LIMIT:
                hi = -2
                break
            d[unsafe_offset=i] = Int32(iv)
            hi = max(hi, iv)
        _IP(unsafe_from_address=bp)[unsafe_offset=task] = hi

    host_parallelize(scan, tasks)
    var top = -1
    for t in range(tasks):  # small-loop(the scan's tasks)
        if best[t] == -2:
            raise Error("ValueError: " + who + ": symbols must be non-negative integers below "
                        + String(SEQMC_INDEX_LIMIT))
        top = max(top, best[t])
    return top


def seqmc_lengths(options: Int, option_count: Int, at: Int, n: Int, who: String, mut off: List[Int32],
                  mut lens: List[Int32]) raises:
    """hmmlearn's `lengths` (the door's `seq_lengths`) from the call's option words: the given flag at word `at - 1`
    (the schema's none_flag_word: 1 for a given list, 0 for None), the count at word `at`, the values after it
    (count_tail); None (no keyword, or the flag 0): one sequence of every row; else positive integers summing to n.
    WHETHER lengths was given decides, never its emptiness (audit-p3-n-seqss: a count of 0 read as None, so
    lengths=[] fitted one sequence where the door refuses it: 0 rows sum to n only for n 0, refused before)."""
    off = List[Int32]()
    lens = List[Int32]()
    if n >= SEQMC_INDEX_LIMIT:
        raise Error("ValueError: " + who + ": at most " + String(SEQMC_INDEX_LIMIT - 1) + " rows, got " + String(n))
    var given = False
    var count = 0
    if options != 0 and at >= 1 and option_count > at:
        given = _F64P(unsafe_from_address=options)[unsafe_offset=at - 1] != 0.0
        count = Int(_F64P(unsafe_from_address=options)[unsafe_offset=at])
    if not given:
        off.append(Int32(0))
        lens.append(Int32(n))
        return
    if count < 0:
        raise Error("mojolearn: internal error (please report it): the lengths' count word is negative")
    if at + 1 + count > option_count:
        raise Error("mojolearn: internal error (please report it): the lengths' option words end before their values")
    var p = _F64P(unsafe_from_address=options)
    var total = 0
    # the sequences' room once (lane care-survival: both lists grew sequence by sequence)
    off.reserve(count)
    lens.reserve(count)
    for q in range(count):  # driver-loop: over the sequences (integer bounds)
        var v = p[unsafe_offset=at + 1 + q]
        var iv = Int(v) if v == v and v < 9.0e18 and v > -9.0e18 else -1
        if v < 1.0 or Float64(iv) != v:
            raise Error("ValueError: " + who + ": lengths must be positive integers")
        off.append(Int32(total))
        lens.append(Int32(iv))
        total += iv
        if total > n:
            break
    if total != n:
        raise Error("ValueError: " + who + ": lengths array doesn't sum to " + String(n) + " samples")


def seqmc_observations(kind: Int, x: MemberMatrix, options: Int, option_count: Int, at: Int,
                       who: String) raises -> SeqObs:
    """The door's `_observations`: X (symbols or finite float32 rows), at least one, then the lengths."""
    var o = SeqObs()
    if not x.dense_host(MEMBER_F32):
        raise Error("ValueError: " + who + ": X must hold at least one observation")
    if kind == SEQMC_KIND_CATEGORICAL and x.data < 0:
        # a hand-off slot (lane w833): made symbols and tested by the device entry (seqmc/hmm_device.mojo `up_symbols`)
        if x.cols != 1:
            raise Error("ValueError: " + who + ": X must have one column of symbols, got " + String(x.cols))
        o.sym_word = x.data
        o.n = x.rows
    elif kind == SEQMC_KIND_CATEGORICAL:
        o.top = seqmc_symbols(x, who, o.sym)
        o.n = x.rows if o.top >= 0 else 0
    else:
        # (a slot's rows were tested where they are, by the caller)
        if x.data >= 0 and not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
            raise Error("ValueError: " + who + ": X must be finite (NaN or infinity found)")
        o.x = x.data
        o.n = x.rows
        o.d = x.cols
    if o.n < 1:
        raise Error("ValueError: " + who + ": X must hold at least one observation")
    seqmc_lengths(options, option_count, at, o.n, who, o.off, o.lens)
    return o^


# ---------------------------------------------------------------- the HMM parameters


struct SeqParams(Movable):
    """The model's parameters as float32 words the call owns (in and out for a fit): the door's `_Params`."""
    var pi: List[Float32]
    var a: List[Float32]
    var emit: List[Float32]
    var var_: List[Float32]

    def __init__(out self, k: Int, dm: Int):
        self.pi = List[Float32](length=max(k, 1), fill=Float32(0.0))
        self.a = List[Float32](length=max(k * k, 1), fill=Float32(0.0))
        self.emit = List[Float32](length=max(k * dm, 1), fill=Float32(0.0))
        self.var_ = List[Float32](length=max(k * dm, 1), fill=Float32(0.0))


def _check_sum(w: List[Float64], rows: Int, cols: Int, who: String, name: String) raises:
    """hmmlearn's `_check` (the door's `_check_sum`): every row of a probability parameter sums to 1 (numpy.allclose's
    tolerances)."""
    for r in range(rows):  # small-loop(a K-sized parameter's rows; admission)
        var total = 0.0
        for c in range(cols):  # small-loop(the row's words)
            if w[r * cols + c] < 0.0:
                raise Error("ValueError: " + who + ": " + name + " must be non-negative")
            total += w[r * cols + c]
        if abs(total - 1.0) > 1.0e-8 + 1.0e-5:
            raise Error("ValueError: " + who + ": " + name + " must sum to 1 (got " + String(total) + ")")


def _attr_param(slot: _SlotPtr, j: Int, name: String, rows: Int, cols: Int, who: String,
                probability: Bool) raises -> List[Float32]:
    """A set parameter (block FAMILY + j) of shape (rows, cols) (or (rows,) when cols is 0) as float32 words (the
    door's `_attr_param`): set, finite, of the shape, a distribution where it is one."""
    if not slot[].given[j]:
        raise Error("ValueError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate arguments "
                    + "before using this estimator (" + name + " is not set).")
    ref w = slot[].blocks[j]
    # the door's `seq_f64` admits the attribute (finite) before `_attr_param` checks its shape
    for i in range(slot[].rows[j] * slot[].cols[j]):  # small-loop(a K-sized parameter block: the door's finite test)
        if not (abs(w[i]) <= 1.7976931348623157e308):
            raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    var want_cols = cols if cols > 0 else rows
    var want_rows = rows if cols > 0 else 1
    if slot[].rows[j] != want_rows or slot[].cols[j] != want_cols:
        raise Error("ValueError: " + who + ": " + name + " must have shape " + (
            "(" + String(rows) + ",)" if cols == 0 else "(" + String(rows) + ", " + String(cols) + ")"))
    var count = rows * (cols if cols > 0 else 1)
    if probability:
        if cols == 0:
            _check_sum(w, 1, rows, who, name)
        else:
            _check_sum(w, rows, cols, who, name)
    var out = List[Float32](length=max(count, 1), fill=Float32(0.0))
    for i in range(count):  # small-loop(a K-sized parameter block)
        out[i] = Float32(w[i])
    return out^


def _attr_covars(slot: _SlotPtr, k: Int, d: Int, who: String) raises -> List[Float32]:
    """`covars_` as K x D float32 variances (the door's `_attr_covars`): the full form K x D*D (its diagonal), the
    diagonal form K x D, or the spherical form (K values: 1 x K or K x 1), positive."""
    var j = 3
    if not slot[].given[j]:
        raise Error("ValueError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate arguments "
                    + "before using this estimator (covars_ is not set).")
    ref w = slot[].blocks[j]
    var r = slot[].rows[j]
    var c = slot[].cols[j]
    var out = List[Float32](length=max(k * d, 1), fill=Float32(0.0))
    if r == k and c == d * d:
        for s in range(k):  # small-loop(states)
            for f in range(d):  # small-loop(features)
                out[s * d + f] = Float32(w[s * d * d + f * d + f])
    elif r == k and c == d:
        for i in range(k * d):  # small-loop(K x D)
            out[i] = Float32(w[i])
    elif r * c == k and (r == 1 or c == 1):
        for s in range(k):  # small-loop(states)
            for f in range(d):  # small-loop(features)
                out[s * d + f] = Float32(w[s])
    else:
        raise Error("ValueError: " + who + ": covars_ must have shape (" + String(k) + ", " + String(d) + ", "
                    + String(d) + "), (" + String(k) + ", " + String(d) + ") or (" + String(k) + ",)")
    for i in range(k * d):  # small-loop(K x D)
        if not (out[i] > Float32(0.0)):
            raise Error("ValueError: " + who + ": covars must be positive")
    return out^


def _header(mut words: Words, kind: Int, k: Int, dm: Int, o: SeqObs, prm: SeqParams, out_loglik: Int,
            out_post: Int, out_path: Int, want_map: Bool, out_mapsum: Int, out_total: Int):
    """The door's `_header` (bindings/seqmc_hmm_door.mojo:209): seqmc/hmm_run.mojo `HmmRequest.read`'s order."""
    words.put(kind)
    words.put(k)
    words.put(dm)
    words.put(len(o.lens))
    words.put(o.n)
    words.put(o.x if kind == EMIT_GAUSSIAN else 0)
    words.put(Int(o.sym.unsafe_ptr()) if kind == EMIT_CATEGORICAL and len(o.sym) > 0 else o.sym_word)
    words.put(Int(o.off.unsafe_ptr()))
    words.put(Int(o.lens.unsafe_ptr()))
    words.put(Int(prm.pi.unsafe_ptr()))
    words.put(Int(prm.a.unsafe_ptr()))
    words.put(Int(prm.emit.unsafe_ptr()))
    words.put(Int(prm.var_.unsafe_ptr()) if kind == EMIT_GAUSSIAN else 0)
    words.put(out_loglik)
    words.put(out_post)
    words.put(out_path)
    words.putb(want_map)
    words.put(out_mapsum)
    words.put(out_total)


def _set_block(slot: _SlotPtr, j: Int, var values: List[Float64], rows: Int, cols: Int):
    slot[].blocks[j] = values^
    slot[].rows[j] = rows
    slot[].cols[j] = cols
    slot[].given[j] = True


def _publish_params(slot: _SlotPtr, kind: Int, k: Int, dm: Int, prm: SeqParams):
    """The fitted parameters widened to float64 blocks (the door's `_publish_params`; K-sized, once per fit)."""
    var pi = List[Float64](length=k, fill=0.0)
    for i in range(k):  # small-loop(K words)
        pi[i] = Float64(prm.pi[i])
    _set_block(slot, 0, pi^, 1, k)
    var a = List[Float64](length=k * k, fill=0.0)
    for i in range(k * k):  # small-loop(K x K words)
        a[i] = Float64(prm.a[i])
    _set_block(slot, 1, a^, k, k)
    var e = List[Float64](length=k * dm, fill=0.0)
    for i in range(k * dm):  # small-loop(K x M words)
        e[i] = Float64(prm.emit[i])
    _set_block(slot, 2, e^, k, dm)
    if kind == EMIT_GAUSSIAN:
        # hmmlearn's `covars_` reads back in the full form (K, D, D): the variances on each state's diagonal
        var full = List[Float64](length=k * dm * dm, fill=0.0)
        for s in range(k):  # small-loop(states)
            for c in range(dm):  # small-loop(features)
                full[s * dm * dm + c * dm + c] = Float64(prm.var_[s * dm + c])
        _set_block(slot, 3, full^, k, dm * dm)
    slot[].fitted_features = dm


# ---------------------------------------------------------------- the HMM calls


def _handed_finite(kind: Int, call: _CallPtr, who: String) raises:
    """A GaussianHMM's rows in a hand-off slot, tested where they lie, in the words of a host X. One compare otherwise."""
    if (kind == SEQMC_KIND_GAUSSIAN and call[].x.data < 0
            and not member_handoff_finite(call[].route, member_word_view(call[].x.data, call[].x.rows, call[].x.cols))):
        raise Error("ValueError: " + who + ": X must be finite (NaN or infinity found)")


def _handed_symbols(call: _CallPtr, who: String) raises -> Int:
    """n_features of a CategoricalHMM fitted on symbols in a hand-off slot with none given (lane w1132b): one more than the
    largest symbol, the last of the column's distinct values as the device's label encoder finds them; the symbols stay
    where they are (the entry makes them int32 there, seqmc/hmm_device.mojo `up_symbols`). Once per such fit."""
    var distinct = List[UInt64]()
    var codes = member_handoff_label_codes(call[].route, member_word_view(call[].x.data, call[].x.rows, call[].x.cols),
                                           distinct)
    if codes.given():
        member_handoff_free(codes)
        if len(distinct) > 0:
            var least = bitcast[DType.float64](distinct[0])
            var largest = bitcast[DType.float64](distinct[len(distinct) - 1])
            if least >= 0.0 and largest < 16777216.0:
                return Int(largest) + 1
    raise Error("ValueError: " + who + ": symbols must be non-negative integers below 16777216")


def seqmc_hmm_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """CategoricalHMM.fit / GaussianHMM.fit (the door's `seqmc_hmm_fit` after its parameter reads, which the schema
    made at the fit stages in its order and words): the observations and lengths, hmmlearn's `_needs_init`, n_features,
    the set parameters, RUN, the fitted parameters and the monitor."""
    var kind = slot[].kind
    var who = _class_name(kind)
    ref w = slot[].words
    var k = Int(w[1])
    var n_iter = Int(w[9])
    var tol = w[10]
    var pflags = Int(w[11])
    var iflags = Int(w[12])
    var seed = seed_of_word(w[8])  # the seed's int64 bits (seqmc.json pack word_bits; parity-wiring, seeds W9)
    var spherical = w[13] != 0.0
    var opts = _options(call)
    _handed_finite(kind, call, who)
    var o = seqmc_observations(kind, call[].x, opts[0], opts[1], 1, who)
    # hmmlearn's `_needs_init`: a letter in init_params, or a parameter that is not set yet
    if not slot[].given[0]:
        iflags |= HMM_P_START
    if not slot[].given[1]:
        iflags |= HMM_P_TRANS
    var dm = o.d
    if kind == SEQMC_KIND_CATEGORICAL:
        if not slot[].given[2]:
            iflags |= HMM_P_EMIT
        var known = slot[].fitted_features if slot[].fitted_features > 0 else (Int(w[5]) if w[6] != 0.0 else -1)
        if known < 0 and o.sym_word < 0:
            dm = _handed_symbols(call, who)
        elif known < 0:
            dm = o.top + 1
        else:
            dm = known
            if dm - 1 < o.top:
                raise Error("ValueError: " + who + ": Largest symbol is " + String(o.top) + " but the model only "
                            + "emits symbols up to " + String(dm - 1))
    else:
        if not slot[].given[2]:
            iflags |= HMM_P_EMIT
        if not slot[].given[3]:
            iflags |= HMM_P_COVARS
    var prm = SeqParams(k, dm)
    if (iflags & HMM_P_START) == 0:
        prm.pi = _attr_param(slot, 0, "startprob_", k, 0, who, True)
    if (iflags & HMM_P_TRANS) == 0:
        prm.a = _attr_param(slot, 1, "transmat_", k, k, who, True)
    if kind == SEQMC_KIND_CATEGORICAL:
        if (iflags & HMM_P_EMIT) == 0:
            prm.emit = _attr_param(slot, 2, "emissionprob_", k, dm, who, True)
    else:
        if (iflags & HMM_P_EMIT) == 0:
            prm.emit = _attr_param(slot, 2, "means_", k, dm, who, False)
        if (iflags & HMM_P_COVARS) == 0:
            prm.var_ = _attr_covars(slot, k, dm, who)
    var hist = List[Float32](length=max(n_iter, 1), fill=Float32(0.0))
    var ints = List[Int64](length=HMM_OUT_WORDS, fill=Int64(0))
    var words = Words(RUN_HMM_FIT)
    var emit_kind = EMIT_CATEGORICAL if kind == SEQMC_KIND_CATEGORICAL else EMIT_GAUSSIAN
    _header(words, emit_kind, k, dm, o, prm, 0, 0, 0, False, 0, 0)
    words.put(n_iter)
    words.putf(tol)
    words.put(pflags)
    words.put(iflags)
    words.put(seed)
    words.putf(w[2])
    words.putf(w[3])
    words.putf(w[4] if kind == SEQMC_KIND_CATEGORICAL else 1.0)
    words.putf(w[15] if kind == SEQMC_KIND_GAUSSIAN else 0.0)
    words.putf(w[16] if kind == SEQMC_KIND_GAUSSIAN else 0.0)
    words.putf(w[17] if kind == SEQMC_KIND_GAUSSIAN else 0.0)
    words.putf(w[18] if kind == SEQMC_KIND_GAUSSIAN else 0.0)
    words.putf(w[14] if kind == SEQMC_KIND_GAUSSIAN else 0.0)
    words.putb(spherical if kind == SEQMC_KIND_GAUSSIAN else False)
    words.put(Int(hist.unsafe_ptr()))
    words.put(Int(ints.unsafe_ptr()))
    _run(call, words)
    _ = len(o.sym)  # the admitted inputs stay alive through the run above
    _ = len(o.off)
    _ = len(o.lens)
    _publish_params(slot, emit_kind, k, dm, prm)
    var iterations = Int(ints[HMM_OUT_ITER])
    var keep = min(iterations, 2)  # hmmlearn's history is a deque of the last two values
    var last = List[Float64](length=keep, fill=0.0)
    for i in range(keep):  # small-loop(at most two words)
        last[i] = Float64(hist[iterations - keep + i])
    _set_block(slot, 4, last^, 1, keep)
    slot[].scalars[0] = Float64(k)
    slot[].scalars[1] = Float64(dm)
    slot[].scalars[2] = Float64(iterations)
    slot[].scalars[3] = 1.0 if ints[HMM_OUT_CONVERGED] != Int64(0) else 0.0
    slot[].scalars[4] = Float64(keep)
    slot[].scalars[5] = 1.0 if spherical else 0.0
    _ = len(hist)
    _ = len(prm.pi)


def seqmc_hmm_infer(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """score, score_samples, predict_proba, predict, decode (the door's `seqmc_hmm_infer`, in its order and words):
    not fitted first, the algorithm (predict / decode), the observations and lengths, n_features, the set
    parameters, RUN, the outputs in the core's dtypes."""
    var kind = slot[].kind
    var who = _class_name(kind)
    # hmmlearn's check_is_fitted(self, "startprob_"), before any argument is read
    if not slot[].given[0]:
        raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    ref w = slot[].words
    var k = Int(w[1])
    var decode = operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0
    if decode and call[].block != SEQMC_QUERY_DECODE:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + who + " has no query " + String(call[].block))
    var opts = _options(call)
    var viterbi = False
    var want_path = operation == MEMBER_OP_PREDICT
    if want_path:
        var algorithm = Int(w[7])
        if decode and opts[0] != 0 and opts[1] > 0:
            var given = Int(_F64P(unsafe_from_address=opts[0])[unsafe_offset=0])
            if given != 0:
                algorithm = given
        if algorithm != 1 and algorithm != 2:
            raise Error("ValueError: " + who + ": algorithm must be 'viterbi' or 'map'")
        viterbi = algorithm == 1
    _handed_finite(kind, call, who)
    var o = seqmc_observations(kind, call[].x, opts[0], opts[1], 2 if decode else 1, who)
    var dm = o.d
    if kind == SEQMC_KIND_CATEGORICAL:
        var known = slot[].fitted_features if slot[].fitted_features > 0 else (Int(w[5]) if w[6] != 0.0 else -1)
        if known < 0:
            raise Error("ValueError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                        + "arguments before using this estimator (n_features is not set).")
        dm = known
        if dm - 1 < o.top:
            raise Error("ValueError: " + who + ": Largest symbol is " + String(o.top) + " but the model only "
                        + "emits symbols up to " + String(dm - 1))
    var prm = SeqParams(k, dm)
    prm.pi = _attr_param(slot, 0, "startprob_", k, 0, who, True)
    prm.a = _attr_param(slot, 1, "transmat_", k, k, who, True)
    if kind == SEQMC_KIND_CATEGORICAL:
        prm.emit = _attr_param(slot, 2, "emissionprob_", k, dm, who, True)
    else:
        prm.emit = _attr_param(slot, 2, "means_", k, dm, who, False)
        prm.var_ = _attr_covars(slot, k, dm, who)
    var s = len(o.lens)
    var n = o.n
    var loglik = List[Float32](length=max(s, 1), fill=Float32(0.0))
    var total = List[Float32](length=1, fill=Float32(0.0))
    var mapsum = List[Float32](length=1, fill=Float32(0.0))
    var want_post = operation == MEMBER_OP_SCORE_SAMPLES or operation == MEMBER_OP_PREDICT_PROBA
    var want_map = want_path and not viterbi
    # lane design-choices (care-survival design choice 3): the caller's output view is checked BEFORE the run, and a
    # dense host view already in the run's dtype (float32 posteriors, int32 states) is handed to the run, which writes
    # it in place; only another dtype goes through a buffer and one widening pass (was: always a buffer and a pass)
    var post_given = operation == MEMBER_OP_PREDICT_PROBA or (operation == MEMBER_OP_SCORE_SAMPLES
                                                               and call[].y.given())
    var post_view = call[].y if operation == MEMBER_OP_SCORE_SAMPLES else call[].dst
    if post_given:
        if operation == MEMBER_OP_SCORE_SAMPLES:
            _need_dst(post_view, n, k, who, ".score_samples' posteriors")
        else:
            _need_dst(post_view, n, k, who, ".predict_proba's output")
    var path_given = want_path and (not decode or call[].y.given())
    var path_view = call[].y if decode else call[].dst
    if path_given:
        if decode:
            _need_dst(path_view, n, 1, who, ".decode's state sequence")
        else:
            _need_dst(path_view, n, 1, who, ".predict's output")
    var post_in_place = post_given and post_view.dense_host(MEMBER_F32)
    var path_in_place = path_given and path_view.dense_host(MEMBER_I32)
    var post = List[Float32](length=max(n * k, 1) if (want_post and not post_in_place) else 1, fill=Float32(0.0))
    var path = List[Int32](length=max(n, 1) if (want_path and not path_in_place) else 1, fill=Int32(0))
    var post_at = post_view.data if post_in_place else Int(post.unsafe_ptr())
    var path_at = path_view.data if path_in_place else Int(path.unsafe_ptr())
    var emit_kind = EMIT_CATEGORICAL if kind == SEQMC_KIND_CATEGORICAL else EMIT_GAUSSIAN
    var words = Words(RUN_HMM_VITERBI if (want_path and viterbi) else RUN_HMM_POSTERIOR)
    _header(words, emit_kind, k, dm, o, prm, Int(loglik.unsafe_ptr()), post_at if want_post else 0,
            path_at if want_path else 0, want_map, Int(mapsum.unsafe_ptr()) if want_map else 0,
            Int(total.unsafe_ptr()))
    _run(call, words)
    _ = len(o.sym)
    _ = len(o.off)
    _ = len(o.lens)
    _ = len(prm.pi)
    _ = len(prm.a)
    _ = len(prm.emit)
    _ = len(prm.var_)
    _ = len(loglik)  # the run writes loglik through its address: keep it alive past the call
    # PACK into the core's views
    var logprob = Float64(total[0])
    if operation == MEMBER_OP_SCORE:
        call[].value = logprob
        return
    if operation == MEMBER_OP_SCORE_SAMPLES:
        _put_scalar(call[].dst, logprob)
        if post_given and not post_in_place:
            _widen(post_view.data, post_view.dtype, Int(post.unsafe_ptr()), False, n * k)
        _ = len(post)
        return
    if operation == MEMBER_OP_PREDICT_PROBA:
        if not post_in_place:
            _widen(post_view.data, post_view.dtype, Int(post.unsafe_ptr()), False, n * k)
        _ = len(post)
        return
    if not decode:
        if not path_in_place:
            _widen(path_view.data, path_view.dtype, Int(path.unsafe_ptr()), True, n)
        _ = len(path)
        return
    if want_map:
        # hmmlearn's `_decode_map`: the sum of every observation's largest posterior
        logprob = Float64(mapsum[0])
    _put_scalar(call[].dst, logprob)
    if path_given and not path_in_place:
        _widen(path_view.data, path_view.dtype, Int(path.unsafe_ptr()), True, n)
    _ = len(path)


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """An HMM's set parameters (blocks FAMILY .. FAMILY+3 as float64 or float32 host words, SCALARS): hmmlearn's
    attribute assignment before a fit or an answer. MEMBER_IMPORT_DONE alone completes nothing more: a state with
    startprob_ answers, as the door's check_is_fitted reads."""
    if slot[].kind != SEQMC_KIND_CATEGORICAL and slot[].kind != SEQMC_KIND_GAUSSIAN:
        member_unsupported(_class_name(slot[].kind), MEMBER_OP_IMPORT)
    var block = call[].block
    if block == 0 and (call[].flags & MEMBER_IMPORT_DONE) != 0:
        return
    var x = call[].x
    var count = x.rows * x.cols
    # lane w21-audit: an EMPTY block (the monitor's history of a fit that kept none: `keep` 0, exported 1 x 0 with no
    # address) is taken as empty; `dense_host` asks for an address, so the state walk refused its own export
    if count > 0 and not (x.dense_host(MEMBER_F64) or x.dense_host(MEMBER_F32)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _class_name(slot[].kind) + " block is dense host float64 or float32 words")
    var values = List[Float64](length=max(count, 0), fill=0.0)
    if x.dtype == MEMBER_F64:
        if count > 0:
            unsafe_memcpy(dest=values.unsafe_ptr(), src=_F64P(unsafe_from_address=x.data), count=count)
    else:
        var s = _F32P(unsafe_from_address=x.data)
        for i in range(count):  # small-loop(a K-sized parameter block, once per import)
            values[i] = Float64(s[unsafe_offset=i])
    if block == MEMBER_BLOCK_SCALARS:
        if count != SEQMC_HMM_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the HMM scalars block is " + String(SEQMC_HMM_SCALARS) + " words")
        for i in range(SEQMC_HMM_SCALARS):  # small-loop(the six scalars)
            slot[].scalars[i] = values[i]
        slot[].fitted_features = Int(values[1])
        return
    var j = block - MEMBER_BLOCK_FAMILY
    if j < 0 or j > 4:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _class_name(slot[].kind) + " member has no block " + String(block))
    if j == 3 and slot[].kind != SEQMC_KIND_GAUSSIAN:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CategoricalHMM member has no covars block")
    _set_block(slot, j, values^, x.rows, x.cols)


# ---------------------------------------------------------------- the particle filter's model


struct SeqModel(Movable):
    """The model words of seqmc/pf_run.mojo and the model's shape (the door's `_Model`)."""
    var w: List[Float32]
    var dx: Int
    var dy: Int
    var obs: Int
    var factor_x: Bool
    var ut: List[Float32]
    var uo: List[Float32]
    var user_w: Int

    def __init__(out self):
        self.w = List[Float32](length=PM_WORDS, fill=Float32(0.0))
        self.dx = 1
        self.dy = 1
        self.obs = OBS_LINEAR
        self.factor_x = False
        self.ut = List[Float32]()
        self.uo = List[Float32]()
        self.user_w = 0


struct _Mat(Movable):
    var given: Bool
    var rows: Int
    var cols: Int
    var data: List[Float32]

    def __init__(out self):
        self.given = False
        self.rows = 0
        self.cols = 0
        self.data = List[Float32]()


def _spec_mats(sw: _F64P, count: Int, base: Int, heads: List[Int]) raises -> List[_Mat]:
    """A specification's matrix_words arrays (header [given, rows, cols]; float32 data after `base`, in order)."""
    var out = List[_Mat]()
    var cursor = base
    for h in range(len(heads)):  # small-loop(the specification's arrays: at most six)
        var at = heads[h]
        var m = _Mat()
        if at + 2 < count and sw[unsafe_offset=at] != 0.0:
            m.given = True
            m.rows = Int(sw[unsafe_offset=at + 1])
            m.cols = Int(sw[unsafe_offset=at + 2])
            var n = m.rows * m.cols
            if n < 0 or cursor + member_words_f32_slots(n) > count:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a specification's array words end before its data")
            m.data = member_words_take_f32(Int(sw), cursor, n)
            cursor += member_words_f32_slots(n)
        out.append(m^)
    return out^


def _finite_words(sw: _F64P, at: Int, count: Int) -> Bool:
    """Every one of `count` float64 words from `at` is finite (a handful of a specification's words)."""
    for i in range(count):  # small-loop(a specification's words: at most four)
        if not (abs(sw[unsafe_offset=at + i]) <= 1.7976931348623157e308):
            return False
    return True


def _stationary(sigma: Float32, rho: Float32, who: String) raises -> Float32:
    """sigma^2 / (1 - rho^2), the stationary variance of an AR(1) state (|rho| < 1): the door's `_stationary`."""
    if not (rho < Float32(1.0) and rho > Float32(-1.0)):
        raise Error("ValueError: " + who + ": rho must be strictly between -1 and 1 for the stationary start")
    return dv(ml(sigma, sigma), sb(Float32(1.0), ml(rho, rho)))


def _mat_into(m: _Mat, name: String, rows: Int, cols: Int, mut dst: List[Float32], at: Int, who: String) raises:
    """A (rows, cols) parameter into the words at `at`, row stride SEQ_PF_DIM; a (rows,) vector (one row) when cols is
    0, into `rows` consecutive words: the door's `_matrix` (finite, then the shape)."""
    var count = m.rows * m.cols
    if not host_all_finite_f32(_F32P(unsafe_from_address=Int(m.data.unsafe_ptr())), count):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    var ok: Bool
    if cols > 0:
        ok = m.rows == rows and m.cols == cols
    else:
        ok = (m.rows == 1 and m.cols == rows) or (rows == 1 and count == 1)
    if not ok:
        raise Error("ValueError: " + who + ": " + name + " must have shape (" + String(rows)
                    + (",)" if cols == 0 else ", " + String(cols) + ")"))
    var stride = SEQ_PF_DIM if cols > 0 else 1
    var want = cols if cols > 0 else 1
    for i in range(rows):  # small-loop(a model parameter's rows, at most SEQ_PF_DIM)
        for j in range(want):  # small-loop(its columns)
            if cols > 0:
                dst[at + i * stride + j] = m.data[i * cols + j]
            else:
                dst[at + i] = m.data[i]


def _plan_of(path: String, who: String, role: String) raises -> List[Float32]:
    """A program's plan from its saved path (the door's `usermodel_plan` for a str); a missing program in the door's
    words for a value that is not a path."""
    if path.byte_length() == 0:
        raise Error("TypeError: " + who + ": the program must be the path of a saved mojolearn.ops Program or the "
                    + "record tuple (int_words, float_words, parameters)")
    _ = role
    return um_lower_file(path)


def seqmc_model_words(spec_kind: Int, sw: _F64P, count: Int, paths: List[String]) raises -> SeqModel:
    """The model block of a specification's words (the door's `_read_model`, in its order, arithmetic and words)."""
    var m = SeqModel()
    if spec_kind == SEQMC_KIND_LINEAR_GAUSS:
        var who = String("LinearGauss")
        var sx = Float32(sw[unsafe_offset=1])
        var sy = Float32(sw[unsafe_offset=2])
        var rho = Float32(sw[unsafe_offset=3])
        m.w[PM_F] = rho
        m.w[PM_COVX] = ml(sx, sx)
        m.w[PM_G] = Float32(1.0)
        m.w[PM_COVY] = ml(sy, sy)
        if sw[unsafe_offset=5] == 0.0:
            m.w[PM_COV0] = _stationary(sx, rho, who)
        else:
            var v = Float32(sw[unsafe_offset=4])
            m.w[PM_COV0] = ml(v, v)
        return m^
    if spec_kind == SEQMC_KIND_STOCH_VOL:
        var who = String("StochVol")
        var mu = Float32(sw[unsafe_offset=1])
        var rho = Float32(sw[unsafe_offset=2])
        var sigma = Float32(sw[unsafe_offset=3])
        m.obs = OBS_SV
        m.w[PM_C] = ml(mu, sb(Float32(1.0), rho))
        m.w[PM_F] = rho
        m.w[PM_COVX] = ml(sigma, sigma)
        m.w[PM_MU0] = mu
        m.w[PM_COV0] = _stationary(sigma, rho, who)
        return m^
    if spec_kind == SEQMC_KIND_BEARINGS:
        var sx = Float32(sw[unsafe_offset=1])
        var sy = Float32(sw[unsafe_offset=2])
        var dt = Float32(sw[unsafe_offset=3])
        m.dx = 4
        m.obs = OBS_BEARING
        m.factor_x = True
        # constant velocity over dt: position += dt velocity; the noise enters as an acceleration held over the step,
        # so the factor of cov_X is sigmaX (dt^2 / 2, dt) per axis (lower triangular in the order x, y, vx, vy)
        for i in range(4):  # small-loop(the state's four coordinates)
            m.w[PM_F + i * SEQ_PF_DIM + i] = Float32(1.0)
        m.w[PM_F + 0 * SEQ_PF_DIM + 2] = dt
        m.w[PM_F + 1 * SEQ_PF_DIM + 3] = dt
        var half = ml(sx, ml(Float32(0.5), ml(dt, dt)))
        var full = ml(sx, dt)
        m.w[PM_COVX + 0 * SEQ_PF_DIM + 0] = half
        m.w[PM_COVX + 1 * SEQ_PF_DIM + 1] = half
        m.w[PM_COVX + 2 * SEQ_PF_DIM + 0] = full
        m.w[PM_COVX + 3 * SEQ_PF_DIM + 1] = full
        m.w[PM_COVY] = ml(sy, sy)
        # x0, sigma0 and sensor in the door's order, each admitted finite first (`seq_f64`)
        if not _finite_words(sw, 4, 4):
            raise Error("ValueError: BearingsOnly: x0 must be finite (NaN or infinity found)")
        for i in range(4):  # small-loop(x0's four coordinates)
            m.w[PM_MU0 + i] = Float32(sw[unsafe_offset=4 + i])
        var s0 = Int(sw[unsafe_offset=10]) if count > 10 else 0
        if SEQMC_BO_WORDS + s0 > count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: BearingsOnly's sigma0 words end before its values")
        if not _finite_words(sw, SEQMC_BO_WORDS, s0):
            raise Error("ValueError: BearingsOnly: sigma0 must be finite (NaN or infinity found)")
        if s0 != 1 and s0 != 4:
            raise Error("ValueError: BearingsOnly: sigma0 must be a number or four numbers")
        for i in range(4):  # small-loop(the state's four coordinates)
            var v = Float32(sw[unsafe_offset=SEQMC_BO_WORDS] if s0 == 1 else sw[unsafe_offset=SEQMC_BO_WORDS + i])
            m.w[PM_COV0 + i * SEQ_PF_DIM + i] = ml(v, v)
        if not _finite_words(sw, 8, 2):
            raise Error("ValueError: BearingsOnly: sensor must be finite (NaN or infinity found)")
        m.w[PM_SX] = Float32(sw[unsafe_offset=8])
        m.w[PM_SY] = Float32(sw[unsafe_offset=9])
        return m^
    if spec_kind == SEQMC_KIND_MV_LINEAR_GAUSS:
        var who = String("MVLinearGauss")
        var heads: List[Int] = [1, 4, 7, 10, 13, 16]
        var mats = _spec_mats(sw, count, SEQMC_MVLG_WORDS, heads)
        var dims_text = ("ValueError: MVLinearGauss: F must be (dx, dx) and G (dy, dx) with dx and dy at most "
                         + String(SEQ_PF_DIM))
        var names: List[String] = ["F", "G", "covX", "covY"]
        for j in range(4):  # small-loop(the four required arrays)
            if not mats[j].given:
                raise Error(dims_text)
        for j in range(2):  # small-loop(F and G: the door's `_dims` admits them first)
            if not host_all_finite_f32(_F32P(unsafe_from_address=Int(mats[j].data.unsafe_ptr())),
                                       mats[j].rows * mats[j].cols):
                raise Error("ValueError: " + who + ": " + names[j] + " must be finite (NaN or infinity found)")
        var dx = mats[0].rows
        var dy = mats[1].rows
        if dx < 1 or dx > SEQ_PF_DIM or mats[0].cols != dx or dy < 1 or dy > SEQ_PF_DIM or mats[1].cols != dx:
            raise Error(dims_text)
        m.dx = dx
        m.dy = dy
        _mat_into(mats[0], "F", dx, dx, m.w, PM_F, who)
        _mat_into(mats[1], "G", dy, dx, m.w, PM_G, who)
        _mat_into(mats[2], "covX", dx, dx, m.w, PM_COVX, who)
        _mat_into(mats[3], "covY", dy, dy, m.w, PM_COVY, who)
        if mats[4].given:
            _mat_into(mats[4], "mu0", dx, 0, m.w, PM_MU0, who)
        if mats[5].given:
            _mat_into(mats[5], "cov0", dx, dx, m.w, PM_COV0, who)
        else:
            for i in range(SEQ_PF_DIM * SEQ_PF_DIM):  # small-loop(the 4 x 4 block: particles' default cov0 = covX)
                m.w[PM_COV0 + i] = m.w[PM_COVX + i]
        return m^
    if spec_kind == SEQMC_KIND_USER:
        var who = String("UserStateSpace")
        m.ut = _plan_of(paths[0], who, "the transition")
        m.uo = _plan_of(paths[1], who, "the observation log-density")
        var dx = um_plan_header(m.ut, uh_in_size(0))
        var t_ok = (um_plan_header(m.ut, UH_NIN) == 2 and dx >= 1 and dx <= SEQ_PF_DIM
                    and um_plan_header(m.ut, uh_in_size(1)) == dx and um_plan_header(m.ut, UH_OUTN) == dx)
        if not t_ok:
            raise Error("ValueError: " + who + ": the transition program takes two inputs, the state x and the "
                        + "standard normal noise z (each dx numbers, dx at most " + String(SEQ_PF_DIM) + "), and "
                        + "returns the next state (dx numbers)")
        var dy = 0  # a program of another input count has no second size word
        if um_plan_header(m.uo, UH_NIN) == 2:
            dy = um_plan_header(m.uo, uh_in_size(1))
        var o_ok = (um_plan_header(m.uo, uh_in_size(0)) == dx and dy >= 1
                    and dy <= SEQ_PF_DIM and um_plan_header(m.uo, UH_OUTN) == 1)
        if not o_ok:
            raise Error("ValueError: " + who + ": the observation program takes two inputs, the state x (" + String(dx)
                        + " numbers) and the observation y (at most " + String(SEQ_PF_DIM) + " numbers), and "
                        + "returns one number, log p(y | x)")
        m.dx = dx
        m.dy = dy
        m.obs = OBS_USER
        m.user_w = max(2 * um_plan_header(m.ut, UH_SLOTS), 2 * um_plan_header(m.uo, UH_SLOTS))
        var heads: List[Int] = [1, 4]
        var mats = _spec_mats(sw, count, SEQMC_USER_WORDS, heads)
        if mats[0].given:
            _mat_into(mats[0], "mu0", dx, 0, m.w, PM_MU0, who)
        if mats[1].given:
            _mat_into(mats[1], "cov0", dx, dx, m.w, PM_COV0, who)
        else:
            for i in range(dx):  # small-loop(state dimensions: the default cov0 is the identity)
                m.w[PM_COV0 + i * SEQ_PF_DIM + i] = Float32(1.0)
        return m^
    raise Error(String(SEQMC_PF_MODEL_TEXT))


def _filter_model(w: List[Float64]) raises -> SeqModel:
    """The model block of a ParticleFilter's words: its specification's words (and a user model's two paths) after
    word SEQMC_PF_WORDS (seqmc/seqmc_schema.mojo `seqmc_pf_model_hook`)."""
    # task T17: the model's kind and count words by name (they moved from 6 and 7 to 7 and 8 when word 6 became
    # store_history: core/seqmc_pf_words.mojo)
    var spec_kind = Int(w[SEQMC_PF_MODEL_KIND_WORD]) if len(w) > SEQMC_PF_MODEL_KIND_WORD else -1
    var count = Int(w[SEQMC_PF_MODEL_COUNT_WORD]) if len(w) > SEQMC_PF_MODEL_COUNT_WORD else 0
    if spec_kind < SEQMC_KIND_LINEAR_GAUSS or spec_kind > SEQMC_KIND_USER or SEQMC_PF_WORDS + count > len(w):
        raise Error(String(SEQMC_PF_MODEL_TEXT))
    var sw = _F64P(unsafe_from_address=Int(w.unsafe_ptr()) + 8 * SEQMC_PF_WORDS)
    var paths = List[String]()
    if spec_kind == SEQMC_KIND_USER:
        var at = SEQMC_PF_WORDS + count
        var l1 = Int(w[at]) if at < len(w) else 0
        var l2 = Int(w[at + 1]) if at + 1 < len(w) else 0
        var first = at + 2
        var second = first + member_words_byte_slots(l1)
        if second + member_words_byte_slots(l2) > len(w):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UserStateSpace's program paths end before their bytes")
        paths.append(member_words_take_text(Int(w.unsafe_ptr()), first, l1))
        paths.append(member_words_take_text(Int(w.unsafe_ptr()), second, l2))
    else:
        paths.append(String(""))
        paths.append(String(""))
    var m = seqmc_model_words(spec_kind, sw, count, paths)
    _ = len(w)  # read through `sw` above
    return m^


def seqmc_pf_filter(slot: _SlotPtr, call: _CallPtr) raises:
    """ParticleFilter.filter(data) (the door's `seqmc_pf_filter` after its parameter reads, which the schema made at
    the fit stage in its order and words): the model, the data, RUN, the results as float64 / int64 blocks."""
    comptime assert SEQMC_PF_QMC == RESAMPLE_QMC, "ParticleFilter's qmc word is the filter's scheme"
    var who = String("ParticleFilter")
    ref w = slot[].words
    var n = Int(w[1])
    var scheme = Int(w[2])
    var essmin = w[3]
    var aux = w[4] != 0.0
    var seed = seed_of_word(w[5])  # the seed's int64 bits (seqmc_pf_model_hook; parity-wiring, seeds W9)
    var m = _filter_model(w)
    var x = call[].x
    if not x.dense_host(MEMBER_F32):
        raise Error("ValueError: " + who + ": data must hold at least one step")
    var nb = 1
    var nt = x.rows
    var dy = x.cols
    if x.steps > 0:
        if x.cols % x.steps != 0:
            raise Error("ValueError: " + who + ": data must hold at least one step")
        nb = x.rows
        nt = x.steps
        dy = x.cols // x.steps
    # (observations in a slot, a negative word, are tested there, and read there by the run's one upload, `_up_into`)
    var finite = member_handoff_finite(call[].route, member_word_view(x.data, x.rows, x.cols)) if x.data < 0 else (
        host_all_finite_f32(_F32P(unsafe_from_address=x.data), nb * nt * dy))
    if not finite:
        raise Error("ValueError: " + who + ": data must be finite (NaN or infinity found)")
    if nt < 1 or nb < 1:
        raise Error("ValueError: " + who + ": data must hold at least one step")
    if dy != m.dy:
        raise Error("ValueError: " + who + ": data has " + String(dy) + " numbers per step; the model observes "
                    + String(m.dy))
    if nb * n >= SEQMC_INDEX_LIMIT * 8:
        raise Error("ValueError: " + who + ": too many particles over every filter (" + String(nb * n) + ")")
    var dx = m.dx
    var steps = nb * nt
    var units = nb * n
    var loglts = List[Float32](length=steps, fill=Float32(0.0))
    var ess = List[Float32](length=steps, fill=Float32(0.0))
    var rs = List[Int32](length=steps, fill=Int32(0))
    var means = List[Float32](length=steps * dx, fill=Float32(0.0))
    var vars_ = List[Float32](length=steps * dx, fill=Float32(0.0))
    var xs = List[Float32](length=units * dx, fill=Float32(0.0))
    var lws = List[Float32](length=units, fill=Float32(0.0))
    # task T17: store_history=True keeps every step's ancestors (int32 n_filters x T x N, written by the filter's
    # PF_OP_KEEP_ANC step); without it nothing is allocated and the request's word is 0 (no step launched)
    var store = w[SEQMC_PF_STORE_HISTORY_WORD] != 0.0
    var ancs = List[Int32](length=steps * n if store else 0, fill=Int32(0))
    var words = Words(RUN_PF_FILTER)
    words.put(nb)
    words.put(nt)
    words.put(n)
    words.put(dx)
    words.put(m.dy)
    words.put(m.obs)
    words.putb(m.factor_x)
    words.putb(aux)
    words.put(scheme)
    words.putf(essmin)
    words.put(seed)
    words.put(x.data)
    words.put(Int(m.w.unsafe_ptr()))
    words.put(Int(loglts.unsafe_ptr()))
    words.put(Int(ess.unsafe_ptr()))
    words.put(Int(rs.unsafe_ptr()))
    words.put(Int(means.unsafe_ptr()))
    words.put(Int(vars_.unsafe_ptr()))
    words.put(Int(xs.unsafe_ptr()))
    words.put(Int(lws.unsafe_ptr()))
    words.put(Int(m.ut.unsafe_ptr()) if len(m.ut) > 0 else 0)
    words.put(len(m.ut))
    words.put(Int(m.uo.unsafe_ptr()) if len(m.uo) > 0 else 0)
    words.put(len(m.uo))
    words.put(m.user_w)
    words.put(Int(ancs.unsafe_ptr()) if store else 0)  # task T17: the request's last word (seqmc/pf_run.mojo read)
    slot[].has_result = False
    slot[].anc = List[Int64]()
    slot[].gen = List[Int64]()
    _run(call, words)
    _ = len(m.w)  # the model's words stay alive through the run above
    _ = len(m.ut)
    _ = len(m.uo)
    if store:
        # A_: the ancestors widened to int64 as rs_flags_ is (the same widening body)
        var kept = List[Int64](length=steps * n, fill=Int64(0))
        _widen(Int(kept.unsafe_ptr()), MEMBER_I64, Int(ancs.unsafe_ptr()), True, steps * n)
        slot[].anc = kept^
    _ = len(ancs)  # written by the run, read by the widening above
    # PACK: float64 blocks widened exactly from float32 (the door's `seq_f32_wide`), rs_flags_ int64
    var final_lt = List[Float64](length=nb, fill=0.0)
    for f in range(nb):  # small-loop(filters: one word each, the last step's estimate)
        final_lt[f] = Float64(loglts[f * nt + nt - 1])
    _set_block(slot, 0, final_lt^, nb, 1)
    _set_block(slot, 1, _widened(loglts, steps), nb, nt)
    _set_block(slot, 2, _widened(ess, steps), nb, nt)
    var flags = List[Int64](length=steps, fill=Int64(0))
    _widen(Int(flags.unsafe_ptr()), MEMBER_I64, Int(rs.unsafe_ptr()), True, steps)
    _ = len(rs)
    slot[].rs = flags^
    slot[].rows[3] = nb
    slot[].cols[3] = nt
    slot[].given[3] = True
    _set_block(slot, 4, _widened(means, steps * dx), steps, dx)
    _set_block(slot, 5, _widened(vars_, steps * dx), steps, dx)
    _set_block(slot, 6, _widened(xs, units * dx), units, dx)
    _set_block(slot, 7, _widened(lws, units), nb, n)
    slot[].has_result = True


# ---------------------------------------------------------------- the entry


def _pf_genealogy(slot: _SlotPtr, nb: Int, nt: Int, np: Int) -> Int:
    """B_ (task T17): the genealogy of the final particles, made from A_ at its first read and kept until the next
    filter: B[b, T - 1, j] = j and B[b, t, j] = A[b, t + 1, B[b, t + 1, j]] (the particle of step t that particle j of
    the last step descends from; particles' ParticleHistory.compute_trajectory). Each (filter, final particle) line is
    independent (split across the host's workers); each line walks back over the steps, serial by nature. Returns
    the address of its words. Cost: nothing for a caller who never reads it."""
    if len(slot[].gen) != nb * nt * np:
        var gen = List[Int64](length=nb * nt * np, fill=Int64(0))
        var g = _I64P(unsafe_from_address=Int(gen.unsafe_ptr()))
        var a = _I64P(unsafe_from_address=Int(slot[].anc.unsafe_ptr()))
        var lines = nb * np
        if lines > 0 and nt > 0:
            var tasks = tasks_for(lines, lines * nt)
            var chunk = host_predict_chunk(lines, tasks)

            def task(unit: Int) {imm g, imm a, imm chunk, imm lines, imm nt, imm np}:
                for line in range(unit * chunk, min((unit + 1) * chunk, lines)):  # native data loop (one task's lines)
                    var b = line // np
                    var j = line % np
                    var at = Int64(j)
                    g[unsafe_offset=(b * nt + nt - 1) * np + j] = at
                    for t in range(nt - 2, -1, -1):  # driver-loop: over the steps, backwards (one line's walk)
                        at = a[unsafe_offset=(b * nt + t + 1) * np + Int(at)]
                        g[unsafe_offset=(b * nt + t) * np + j] = at

            host_parallelize(task, tasks)
        slot[].gen = gen^
    return Int(slot[].gen.unsafe_ptr())


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one kept block; the slot owns the words until this state's next fit, import or free."""
    var kind = slot[].kind
    var who = _class_name(kind)
    if kind > SEQMC_KIND_FILTER:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " specification has no fitted block")
    var block = call[].block
    if kind == SEQMC_KIND_FILTER and not slot[].has_result:
        raise Error("NotFittedError: This ParticleFilter instance is not fitted yet. Call 'filter' with appropriate "
            + "arguments before using this estimator.")
    var walked = -1
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0  # (the kind is not a flag: kept off the flags line)
    if by_index and kind != SEQMC_KIND_FILTER:
        # lane w19-core: THE STATE WALK of an HMM (core/member_walk.mojo; was refused "has no block 0", so the C smoke's
        # restore check skipped both): SCALARS, then every parameter block the state holds (startprob_, transmat_,
        # emissionprob_ / means_, covars_ (Gaussian), the monitor's history), which `_import` reads back by name
        if not slot[].given[0]:
            raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                + "arguments before using this estimator.")
        var names: List[Int] = [MEMBER_BLOCK_SCALARS]
        for j in range(5):  # small-loop(the five parameter blocks)
            if slot[].given[j] and not (kind == SEQMC_KIND_CATEGORICAL and j == 3):
                names.append(MEMBER_BLOCK_FAMILY + j)
        block = walk_name(names, block, who)
        walked = len(names)
        call[].block = block
    if block == MEMBER_BLOCK_SCALARS and kind != SEQMC_KIND_FILTER:
        if not slot[].given[0]:
            raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                + "arguments before using this estimator.")
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, SEQMC_HMM_SCALARS, MEMBER_F64)
        call[].out_cols = walked if walked >= 0 else 6
        return
    if kind == SEQMC_KIND_FILTER and not by_index and (block == _BLOCK_PF_ANCESTORS or block == _BLOCK_PF_GENEALOGY):
        # task T17: store_history=True's ancestors (A_) and their genealogy (B_, made at its first read)
        var nb = slot[].rows[0]
        var nt = slot[].cols[1]
        var np = Int(slot[].words[1])
        if len(slot[].anc) != nb * nt * np or len(slot[].anc) == 0:
            raise Error("AttributeError: 'ParticleFilter' object has no attribute '"
                + ("A_" if block == _BLOCK_PF_ANCESTORS else "B_")
                + "'; construct it with store_history=True to keep every step's ancestors")
        if block == _BLOCK_PF_ANCESTORS:
            call[].dst = MemberMatrix(Int(slot[].anc.unsafe_ptr()), nb * nt, np, MEMBER_I64)
        else:
            call[].dst = MemberMatrix(_pf_genealogy(slot, nb, nt, np), nb * nt, np, MEMBER_I64)
        call[].out_cols = 9
        return
    var j = block - MEMBER_BLOCK_FAMILY
    var top = 7 if kind == SEQMC_KIND_FILTER else 4
    if j < 0 or j > top or (kind == SEQMC_KIND_CATEGORICAL and j == 3):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member has no block " + String(block))
    if not slot[].given[j]:
        raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    if kind == SEQMC_KIND_FILTER and j == 3:
        call[].dst = MemberMatrix(Int(slot[].rs.unsafe_ptr()), slot[].rows[3], slot[].cols[3], MEMBER_I64)
    else:
        call[].dst = MemberMatrix(Int(slot[].blocks[j].unsafe_ptr()), slot[].rows[j], slot[].cols[j], MEMBER_F64)
    call[].out_cols = walked if walked >= 0 else top + 2


def _new_slot(words: _F64P, count: Int) raises -> SeqmcMemberSlot:
    if count < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a sequential-models member takes its kind word and its parameters")
    var kind = Int(words[unsafe_offset=0])
    if kind < SEQMC_KIND_CATEGORICAL or kind > SEQMC_KIND_USER:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown sequential-models member kind " + String(kind))
    var least = SEQMC_HMM_WORDS
    if kind == SEQMC_KIND_FILTER:
        least = SEQMC_PF_WORDS
    elif kind == SEQMC_KIND_LINEAR_GAUSS:
        least = SEQMC_LG_WORDS
    elif kind == SEQMC_KIND_MV_LINEAR_GAUSS:
        least = SEQMC_MVLG_WORDS
    elif kind == SEQMC_KIND_STOCH_VOL:
        least = SEQMC_SV_WORDS
    elif kind == SEQMC_KIND_BEARINGS:
        least = SEQMC_BO_WORDS
    elif kind == SEQMC_KIND_USER:
        least = SEQMC_USER_WORDS
    if count < least:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _class_name(kind) + " member takes " + String(least) + " words, got "
            + String(count))
    var slot = SeqmcMemberSlot()
    slot.kind = kind
    slot.words = List[Float64](length=count, fill=0.0)
    unsafe_memcpy(dest=slot.words.unsafe_ptr(), src=words, count=count)
    return slot^


def _capabilities(kind: Int) -> Int:
    if kind == SEQMC_KIND_CATEGORICAL or kind == SEQMC_KIND_GAUSSIAN:
        return _HMM_CAPABILITIES
    if kind == SEQMC_KIND_FILTER:
        return _PF_CAPABILITIES
    return _SPEC_CAPABILITIES


def _outputs(kind: Int, states: Int, call: _CallPtr):
    """The width and dtype of an HMM operation's dst (MEMBER_OP_OUTPUTS: `call.flags` the operation): predict_proba
    K float64 columns, predict one int64, score_samples' log-likelihood one float64; none for the others. `kind` and
    K (`states`) are the state's, or, asked before any state exists, the construction words' ([0] and [1]; lane w876:
    such a question was answered float64 whatever the operation, so a search or cross_val_score by a clustering score
    refused an HMM's states as float labels and every score was NaN)."""
    var operation = call[].flags
    call[].out_cols = 0
    call[].out_dtype = MEMBER_F64
    if kind != SEQMC_KIND_CATEGORICAL and kind != SEQMC_KIND_GAUSSIAN:
        return
    if operation == MEMBER_OP_PREDICT_PROBA:
        call[].out_cols = states
    elif operation == MEMBER_OP_PREDICT:
        call[].out_cols = 1
        call[].out_dtype = MEMBER_I64
    elif operation == MEMBER_OP_SCORE_SAMPLES:
        call[].out_cols = 1
        # the SECOND output's width (the posteriors, n x K in call.y), answered as `dst.cols` as a member answers a
        # second output of another width than the first (core/member_host_door.mojo `member_host_call_result`)
        call[].dst.cols = states


def _seqmc_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0:
            return _HMM_CAPABILITIES | _PF_CAPABILITIES
        var probe = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        var kind = probe[].kind
        if (kind == SEQMC_KIND_CATEGORICAL or kind == SEQMC_KIND_GAUSSIAN) and member_handoff_route(call[].route):
            # (lane w833: seqmc/hmm_device.mojo `up_f`; audit w1041a: predict_proba's rows, `down_f`)
            # (lane w1132) and a fit, whose passes read the rows through the same upload; it keeps none (lane w1132b: a
            # CategoricalHMM's too, its largest symbol found where they lie, `_handed_symbols`)
            return (_capabilities(kind) | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_DST_CODES
                    | MEMBER_DEVICE_X_FIT)
        if kind == SEQMC_KIND_FILTER and member_handoff_route(call[].route):
            return _capabilities(kind) | MEMBER_DEVICE_X_FIT  # (filter(data): `seqmc_pf_filter`; it keeps none of them)
        return _capabilities(kind)
    if operation == MEMBER_OP_NEW:
        if not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a sequential-models member takes its kind word and its parameters")
        call[].state = _mint(_new_slot(_F64P(unsafe_from_address=call[].params), call[].param_count))
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        if call[].state != 0:
            var sized = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            _outputs(sized[].kind, Int(sized[].words[1]) if len(sized[].words) > 1 else 0, call)
        elif call[].params != 0 and call[].param_count > 1:
            var words = _F64P(unsafe_from_address=call[].params)
            _outputs(Int(words[unsafe_offset=0]), Int(words[unsafe_offset=1]), call)
        else:
            _outputs(-1, 0, call)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    var hmm = kind == SEQMC_KIND_CATEGORICAL or kind == SEQMC_KIND_GAUSSIAN
    if operation == MEMBER_OP_FIT:
        if call[].fit_output != 0:
            member_unsupported(_class_name(kind), call[].fit_output)
        if hmm:
            seqmc_hmm_fit(slot, call)
        elif kind == SEQMC_KIND_FILTER:
            seqmc_pf_filter(slot, call)
        else:
            member_unsupported(_class_name(kind), operation)
    elif hmm and (operation == MEMBER_OP_SCORE or operation == MEMBER_OP_SCORE_SAMPLES
                  or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_PREDICT):
        seqmc_hmm_infer(slot, call, operation)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_class_name(kind), operation)
    return 0


def seqmc_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the sequential-models family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, "SEQMC", False, True)
        var left = MemberHandedDst(call, operation)  # (one compare for a host dst)
        var word = 0
        try:
            if left.given and not left.open_codes(call):  # (lane w1132b: predict's states in an int32 slot)
                left.refuse("hidden Markov", operation == MEMBER_OP_PREDICT, (call[].flags & MEMBER_FAMILY_QUERY) != 0)
                left.open_slot(call)  # float32 rows, which the run writes in place (`seqmc_hmm_infer`)
            word = _seqmc_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
