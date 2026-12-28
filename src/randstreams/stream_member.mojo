# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RANDSTREAM FAMILY (53) AS A MEMBER (lane N-RAND, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1,
7.1 row N-RAND): `RandomStream`, `Sobol` and `Halton` of bindings/mojolearn/randstreams.py as states of the C library
made by name (core/schema/randstream.json), with no Python object and no table a Python image publishes.

ONE BODY. Every draw is one request of randstreams/run.mojo (`RsRequest`, the words the Python door writes) run by
the SAME bodies the door runs: `rs_run_host` on the CPU column, `rs_run_device` on a GPU column (randstreams/
device.mojo; the former GPU image's typed table over it is gone). So a C state and a Python object of
the same seed, stream and calls draw the same bits on the same column, and the columns agree with each other as the
family's contract says (randstreams/INTERFACE.md: a draw is a function of (seed, stream, call, element) only). The
door's value checks are randstreams/stream_admit.mojo (the Python pass switches the door to them); the Sobol / Halton
tables are randstreams/qmc.mojo `sobol_table` / `halton_table`, built ONCE at NEW as the door builds them at
__init__, placed on the device by the first draw (`_table_there`: a later one reads a field, no lock) and released with
the state.

KINDS (NEW word 0) AND NEW WORDS (core/schema/randstream.json "source" gives the same table):
  0 RandomStream  [1] [2] seed (split32: low, high 32 bits), [3] stream, [4] seed given (0: None, the fixed seed of
                  core/seed_none.mojo SEED_NONE_SAMPLER, read once here; the calls of one object still advance)
  1 Sobol         [1] d, [2] scramble, [3] [4] rng (split32), [5] rng given, [6] [7] seed (SciPy's legacy keyword of
                  rng), [8] seed given, [9] bits (None 30)
  2 Halton        [1] d, [2] scramble, [3] [4] rng, [5] rng given, [6] [7] seed, [8] seed given
                  (rng and seed both given: SciPy's TypeError; neither and scramble on: the same fixed seed)
  3 LatinHypercube (lane w765b)  as Sobol's, [9] strength (1, 2); neither rng nor seed: the fixed seed, scrambled or not
  4 MultivariateNormalQMC, 5 MultinomialQMC, 6 PoissonDisk (audit w769): the section at the end of this file gives their
                  words; their points are float64
The state holds what the door keeps as the object's attributes: RandomStream's seed, stream and call counter (each
call k draws from stream id (stream << 32) | k: calls never share a block); Sobol / Halton's table, point limit and
`num_generated`.

METHODS: op TRANSFORM with a query (`flags` = query + 1 on the C call), X-less, keywords in the call's option words
(the method's view of the schema packs them: core/schema/randstream.json gives each method's word layout), the
outputs a RESULT (export blocks read right after the call):
  RandomStream  0 random  1 uniform  2 normal  3 standard_normal  4 exponential  5 standard_exponential  6 gamma
                7 standard_gamma  -> values (FAMILY, float32), shape (FAMILY+1, int64)
                8 integers -> values (FAMILY+2, int64), shape (FAMILY+1)
                9 permutation -> values (FAMILY+8, choice's: int64 positions of an int x, an array x's entries in its
                own element type; lane w680)
                10 state_dict -> seed (FAMILY+3), stream (FAMILY+4), counter (FAMILY+5), int64 words
                11 load_state_dict -> counter (FAMILY+5)
                (12 the seed query of core/seed_stream_words.mojo, no method)
                13 beta  16 dirichlet  17 multivariate_normal  19 standard_t  20 lognormal -> values (FAMILY)
                14 binomial  15 poisson -> values (FAMILY+2, int64); 18 choice -> values (FAMILY+8: int64 indices, or
                an array a's entries in a's own element type, lane w560-array-params); each with its shape (FAMILY+1)
                (lane w530-t18)
  Sobol, Halton, LatinHypercube
                0 random  1 random_base2 (Sobol)  -> points (FAMILY+6, n x d float32)
                2 reset  3 fast_forward -> num_generated (FAMILY+7, int64)
`values` is the draw row-major whatever its shape; `shape` the dimensions of `size` (empty for size=None, whose one
value is Python's scalar). MEMBER_BLOCK_SCALARS: [num_generated, d, limit] (float64; Sobol / Halton's
`num_generated` attribute).

EXACT 64-BIT VALUES (lane AUDIT-P3-N-RAND; the lane refused both): a seed in [2**63, 2**64) travels as its decimal
text (a C INT is an int64), read exactly by randstreams/stream_schema.mojo `rs_seed_hook`; load_state_dict takes
state_dict's three int64 words as a MOJOLEARN_VALUE_INTEGERS value (exact for every seed) beside Python's dict (whose
C values are doubles, exact to 2**53; an entry past it is refused in words naming the exact form). `integers(dtype=)`
other than int64 is refused (Python refuses it too). Everything of the three classes is served.

ONE STREAM, SEVERAL THREADS. A stream's seed, stream id and call counter are read and advanced under the state's own
lock word (`_turn`), so every call and every seed drawn for a `random_state` parameter (query 12,
core/seed_stream_words.mojo) takes its own call index: two threads on one stream never draw the same values, in
whatever order they arrive, and no draw is lost or handed out twice. The word is a leaf: nothing else is locked while it
is held. The answer's buffers belong to the state, so its public calls also hold the state's lock to the end of the call
(MEMBER_STATE_LOCKED). A draw is never given back (core/seed_stream_words.mojo NO GIVING BACK).
A FORKED PROCESS: the lock word holds the process id of its holder (`_turn_lock`), so a child forked while a thread of its
parent held the word (that thread does not exist in the child) takes the word over instead of spinning forever; the
child's stream is a copy of its parent's and goes on from the same place (as a forked NumPy Generator does: give the
child its own stream id). ANOTHER LIBRARY OF THE PROCESS (the GPU library beside the CPU one): a seed drawn there for one
of its estimators calls THIS library's member entry on this store's state (core/seed_stream.mojo LIBRARIES), so both
take this one word.

SECOND BINARY: compiled into the C library only (it imports the C library's column constant); its state store is a
process slot by name, `MojolearnRandStreamMemberStoreV9` (core/member_store.mojo): a second C library in the process has its own store and
handles (a handle of the other library is refused by the generation check of its own store). Nothing here publishes a
member entry. The bodies it calls are the Python images' too; they keep no state but the device context slot of the
GPU image (randstreams/device.mojo `_RS_DEVCTX_SLOT`, one per binding name: the C library's GPU column compiles its
own copy under the same name rule, a process slot each library resolves by name, which the device-work lock
(core/member_abi.mojo `member_call`) serializes per device).

Cost (AGENTS.md "Care"): per call one store lookup under the store's lock, the option words read once, one output
buffer of the draw's size (the door allocates the returned Array once too) and one request; the draw itself is the
family's parallel body (every host core on the CPU column, the device fill on a GPU column). Nothing per element here.
"""
from std.memory import bitcast
from core.member_abi import MEMBER_GIL_FREE, MEMBER_STATE_LOCKED
from core.member_dtypes import member_dtype_name
from std.atomic import Atomic, Ordering
from std.ffi import c_int, external_call
from core.seed_stream_words import SEED_STREAM_TAKE, SEED_STREAM_SPAN
from randstreams.stream import RandStream, rs_stream, rs_integer_at, rs_u32_at
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I64, MEMBER_F32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX,
    MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call_from_spans, member_unsupported,
)
from core.member_abi import MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE  # lane w776: a position handed to a save and back
from core.member_walk import walk_row_i32, walk_take_i32, walk_take_i64
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, saved_part, saved_row_i64, saved_row_u64, saved_take_u64,
    saved_damaged,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from randstreams.run import RsRequest, RS_RUN_DRAW, RS_RUN_INT, RS_RUN_PERM, rs_run_host
from randstreams.device import disk_run_on_device, law_run_on_device, points_run_on_device, rs_run_device
from randstreams.device import table_place_for_quad, table_place_on_device
from randstreams.qmc_disk import DiskPlan, DiskState, disk_run_host
from randstreams.qmc_laws import LawRun, LawU64P, law_run_host
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, dabs, dadd, ddiv, deq, dfrom_f32, dfrom_int, dgt, dle, dlt, dmax, dmul, dneg, dsqrt, dsub, dto_f32,
    dv, dw,
)
from cholesky.trsm_cell import trsm_term_d64  # lane w886: the one step of a float64 factor
from randstreams.fill import RS_UNIFORM, RS_NORMAL, RS_EXPONENTIAL, RS_GAMMA
from randstreams.qmc import QmcTable, sobol_table, halton_table, QMC_SOBOL, QMC_HALTON, SOBOL_WIDE_BITS
from randstreams.qmc import given_table, latin_begin, latin_table, LATIN_MAX_DIM, QMC_GIVEN, qmc_fill_host
from randstreams.qmc_improve import QMC_AS_DRAWN, QMC_LLOYD, QMC_RANDOM_CD, qmc_improve_admit
from randstreams.run import RS_RUN_IMPROVE
from randstreams.stream_admit import (
    RS_TWO_POW_32, rs_draw_who, rs_check_stream_state, rs_draw_params, rs_shape_count, rs_integers_range,
    rs_permutation_count, rs_load_state_check, rs_qmc_take, rs_qmc_base2_count, rs_qmc_forward_check,
    RsArg, rs_scalar_arg, rs_draw_shape, rs_count_of, rs_arg_finite32, rs_check_positive, rs_check_non_negative,
    rs_check_unit_interval, rs_check_lam, rs_check_binomial_n, rs_check_dirichlet_alpha,
)
from randstreams.stream_admit import rs_shaped_arg  # lane w560-array-params: a parameter's true shape
# lane w530-t18: the parameterised draws (randstreams/draws.mojo), the factor's bodies and the notice of check_valid
from randstreams.stream import rs_gamma_consts, rs_poisson_consts, rs_permutation_half, rs_t_shape
from randstreams.draws import (
    RsDraw, rsd_run_host, RSD_OP_ELEMENT, RSD_OP_DIRICHLET, RSD_OP_MVN, RSD_OP_WEIGHTED, RSD_BETA, RSD_BINOMIAL,
    RSD_POISSON, RSD_STANDARD_T, RSD_LOGNORMAL, RSD_CHOICE_INT, RSD_CHOICE_CDF, RSD_CHOICE_PERM,
)
from randstreams.device import rsd_run_device
from x_decomp.cells import chol_serial, F32Ptr
from x_decomp.eigh_ops_host import eigh_op_sym_host
from core.member_abi import MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES
from core.member_notices import MEMBER_NOTICE_MVN_NOT_PSD
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_task_count_work, host_predict_chunk
from checks.numerics import ftz, identical_log, identical_mul, identical_mul_add, identical_sqrt
# lane w680 (T11): THE meaning of a None seed (RandomStream(seed=None), Sobol / Halton rng=None): the samplers' group,
# the fixed seed, read once at NEW
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER

# ---- kinds (NEW word 0)
comptime RANDSTREAM_KIND_STREAM = 0
comptime RANDSTREAM_KIND_SOBOL = 1   # = QMC_SOBOL
comptime RANDSTREAM_KIND_HALTON = 2  # = QMC_HALTON
comptime RANDSTREAM_KIND_LATIN = 3   # LatinHypercube (lane w765b), = QMC_LATIN
comptime RANDSTREAM_KIND_NORMAL_QMC = 4  # MultivariateNormalQMC (audit w769), a law over an engine's points
comptime RANDSTREAM_KIND_COUNTS_QMC = 5  # MultinomialQMC (audit w769)
comptime RANDSTREAM_KIND_DISK = 6        # PoissonDisk (audit w769)

# ---- NEW words
comptime RS_W_KIND = 0
comptime RS_W_SEED = 1      # RandomStream: [1] [2] the seed's low / high 32 bits
comptime RS_W_STREAM = 3    # RandomStream: the stream id
comptime RS_W_SEED_GIVEN = 4  # lane w680 (T11): 1 for a given seed, 0 for None (the fixed seed)
comptime RS_STREAM_WORDS = 5
comptime QMC_W_D = 1
comptime QMC_W_SCRAMBLE = 2
comptime QMC_W_RNG = 3      # Sobol / Halton: [3] [4] rng's low / high 32 bits (lane w680: was `seed`)
comptime QMC_W_RNG_GIVEN = 5
comptime QMC_W_LEGACY_SEED = 6   # [6] [7] `seed`, SciPy's legacy keyword of rng (`_transition_to_rng('seed')`)
comptime QMC_W_LEGACY_GIVEN = 8
comptime QMC_W_BITS = 9     # Sobol: bits (None packed as 30, SciPy's default)
comptime QMC_WORDS = 9      # Halton's count; Sobol's is QMC_WORDS + 1 (bits)
comptime QMC_BITS_DEFAULT = 30
comptime QMC_W_STRENGTH = 9  # LatinHypercube: strength, 1 or 2 (its count is Sobol's)
#: optimization, randstreams/qmc_improve.mojo's word: the last one of each engine (Halton has no word of its own at 9)
comptime QMC_W_IMPROVE = 10
comptime QMC_W_IMPROVE_HALTON = 9
#: a Latin hypercube engine draws a hypercube a call: its point count has no end of its own
comptime QMC_LATIN_LIMIT = 9007199254740992

# ---- queries (the C call's flags = query + 1)
comptime RS_Q_RANDOM = 0
comptime RS_Q_UNIFORM = 1
comptime RS_Q_NORMAL = 2
comptime RS_Q_STANDARD_NORMAL = 3
comptime RS_Q_EXPONENTIAL = 4
comptime RS_Q_STANDARD_EXPONENTIAL = 5
comptime RS_Q_GAMMA = 6
comptime RS_Q_STANDARD_GAMMA = 7
comptime RS_Q_INTEGERS = 8
comptime RS_Q_PERMUTATION = 9
comptime RS_Q_STATE_DICT = 10
comptime RS_Q_LOAD_STATE_DICT = 11
comptime QMC_Q_RANDOM = 0
comptime QMC_Q_RANDOM_BASE2 = 1
comptime QMC_Q_RESET = 2
comptime QMC_Q_FAST_FORWARD = 3
comptime QMC_Q_FILL_SPACE = 4  # PoissonDisk's (audit w769)

# ---- the option words of each method (core/schema/randstream.json packs them in these places; a size's dimensions
# are its count word's tail, so its count word is each method's last word)
comptime RS_O_A = 0          # low / loc / scale (exponential) / shape (gamma)
comptime RS_O_B = 1          # high / scale (normal, gamma)
comptime RS_O_SIZE_GIVEN = 2
comptime RS_O_SIZE = 3       # the size's rank, then its dimensions
comptime RS_O_INT_LOW = 0    # integers: [0] [1] low (split32), [2] [3] high (split32), [4] high given, [5] endpoint,
comptime RS_O_INT_HIGH = 2   # [7] size given, [8] the size's rank then its dimensions
comptime RS_O_INT_HIGH_GIVEN = 4
comptime RS_O_INT_ENDPOINT = 5
comptime RS_O_INT_SIZE_GIVEN = 7
comptime RS_O_INT_SIZE = 8
#: permutation(x, axis) (lane w680, T11; was [0] [1] x split32): x @0 as choice's `a` ([0] form, [1] number, [2] count,
#: [3] cols), [4] axis, [5] x's rank, [6] x's element type; the tail x
comptime RS_O_PERM_AXIS = 4
comptime RS_O_PERM_RANK = 5
comptime RS_O_PERM_DTYPE = 6
comptime RS_O_LOAD_SEED = 0  # load_state_dict(state): the hook's words (randstreams/stream_schema.mojo rs_state_hook):
comptime RS_O_LOAD_STREAM = 2  # [0] [1] seed, [2] stream, [3] counter, [4] 1: the state was read
comptime RS_O_LOAD_COUNTER = 3
comptime RS_O_LOAD_READ = 4
comptime QMC_O_N = 0         # random(n) / random_base2(m) / fast_forward(n)
comptime QMC_O_WORKERS = 1   # random's workers (lane w680: SciPy's keyword, checked in its words)

# ---- export blocks
comptime RS_BLOCK_VALUES = MEMBER_BLOCK_FAMILY          # float32 draws, 1 x n
comptime RS_BLOCK_SHAPE = MEMBER_BLOCK_FAMILY + 1       # int64 dimensions of `size`
comptime RS_BLOCK_INTS = MEMBER_BLOCK_FAMILY + 2        # int64 draws (integers, permutation), 1 x n
comptime RS_BLOCK_SEED = MEMBER_BLOCK_FAMILY + 3        # int64 1 x 1 (the seed's 64 bits)
comptime RS_BLOCK_STREAM = MEMBER_BLOCK_FAMILY + 4
comptime RS_BLOCK_COUNTER = MEMBER_BLOCK_FAMILY + 5
comptime RS_BLOCK_POINTS = MEMBER_BLOCK_FAMILY + 6      # float32 n x d
comptime RS_BLOCK_GENERATED = MEMBER_BLOCK_FAMILY + 7   # int64 1 x 1
#: lane w530-t18: choice's answer, its own dtype (the indices as int64 for an int a, an array a's entries as float64)
comptime RS_BLOCK_CHOICE = MEMBER_BLOCK_FAMILY + 8
comptime RS_BLOCK_COUNT = 10                            # 9 family blocks and MEMBER_BLOCK_SCALARS (index 9)

# MEMBER_CAN_NOTICES (lane w530-t18): multivariate_normal's check_valid='warn' leaves NumPy's RuntimeWarning as the
# state's notice (MEMBER_BLOCK_NOTICES, its last call's; core/member_notices.mojo MEMBER_NOTICE_MVN_NOT_PSD)
comptime _CAPABILITIES = MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_NOTICES
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def randstream_kind_name(kind: Int) -> String:
    if kind == RANDSTREAM_KIND_SOBOL:
        return String("Sobol")
    if kind == RANDSTREAM_KIND_HALTON:
        return String("Halton")
    if kind == RANDSTREAM_KIND_LATIN:
        return String("LatinHypercube")
    if kind == RANDSTREAM_KIND_NORMAL_QMC:
        return String("MultivariateNormalQMC")
    if kind == RANDSTREAM_KIND_COUNTS_QMC:
        return String("MultinomialQMC")
    if kind == RANDSTREAM_KIND_DISK:
        return String("PoissonDisk")
    return String("RandomStream")


# ---------------------------------------------------------------- the state store


struct RandStreamSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var seed: UInt64
    var stream: UInt64
    var counter: UInt64
    var d: Int
    # a Sobol / Halton engine's table, placed on this family's device context by its first draw and only read after it
    # (lanes w793, w796); `quad` the same on qmc_quad's context, from its first call on; `table`: the few words of the other kinds
    var sequence: Optional[QmcTable]
    var quad: Optional[QmcTable]
    var table: List[UInt32]
    var limit: Int
    var generated: Int
    var values: List[Float32]
    var ints: List[Int64]
    var shape: List[Int64]
    var state: List[Int64]
    var scalars: List[Float64]
    # the lock word of seed / stream / counter (module note, ONE STREAM, SEVERAL THREADS)
    var turn_lock: List[Int64]
    # lane w530-t18: choice's answer of an array a (float64 bits), which of ints / words choice answered last, and the
    # last call's notice words (MEMBER_NOTICE_WORDS each)
    var words64: List[UInt64]
    var choice_words: Bool
    var notices: List[Float64]
    # lane w560-array-params: the element type choice's last answer of an array a is written in (a's own)
    var choice_dtype: Int
    # audit w769: what an engine does with a sample after it is drawn (randstreams/qmc_improve.mojo's word)
    var improve: Int
    # audit w769, the classes of float64 points (section at the end): the engine a law draws from (its state, and whether
    # this state made it), the parameters as float64 numbers, the last sample's words by rows, a PoissonDisk's sample
    var engine: Int
    var owned: Bool
    var numbers: List[Float64]
    var wide: List[UInt64]
    var disk: DiskState
    # lane w776 (THE SAVED PARTS): one save's words and its copy of a PoissonDisk's sample; a load's until its last part
    var saved: List[Int64]
    var saved_disk: DiskState

    def __init__(out self):
        self.saved = List[Int64]()
        self.saved_disk = DiskState()
        self.engine = 0
        self.owned = False
        self.numbers = List[Float64]()
        self.wide = List[UInt64]()
        self.disk = DiskState()
        self.turn_lock = List[Int64](length=1, fill=Int64(0))
        self.words64 = List[UInt64]()
        self.choice_words = False
        self.choice_dtype = MEMBER_F64
        self.improve = QMC_AS_DRAWN
        self.notices = List[Float64]()
        self.kind = 0
        self.seed = 0
        self.stream = 0
        self.counter = 0
        self.d = 0
        self.sequence = Optional[QmcTable]()
        self.quad = Optional[QmcTable]()
        self.table = List[UInt32]()
        self.limit = 0
        self.generated = 0
        self.values = List[Float32]()
        self.ints = List[Int64]()
        self.shape = List[Int64]()
        self.state = List[Int64](length=4, fill=Int64(0))
        self.scalars = List[Float64](length=3, fill=0.0)


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# RandStreamStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's state is freed after the unlock). V3: the store became MemberStoreTable[RandStreamSlot] (generation / live
# moved from the slot to the store's cell); name and version moved together. V4: the state gained `turn_lock`. V5 (lane
# w530-t18): the state gained `words64`, `choice_words` and `notices`. V6 (lane w560-array-params): the state gained
# `choice_dtype`. V7 (audit w769): the state gained `improve`, `engine`, `owned`, `numbers`, `wide` and `disk`.
# V8 (lane w776): the state gained `saved` and `saved_disk`. V9 (lane w793): the state gained `sequence` and `quad`.
comptime _STORE = MemberStore[RandStreamSlot, "MojolearnRandStreamMemberStoreV9", 9, "RANDSTREAM", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[RandStreamSlot, MutUntrackedOrigin]


def _slot_of(handle: Int) raises -> _SlotPtr:
    """The state a live handle of this store names (a law's engine), refused when it is gone. Once per call that reads
    one; the one place an engine's address becomes a slot (lane w784)."""
    return _SlotPtr(unsafe_from_address=_STORE.lookup(handle))


def _mint(var slot_in: RandStreamSlot) raises -> Int:
    """A new handle holding the state the caller built (outside the store's lock)."""
    return _STORE.mint(slot_in^)


# ---------------------------------------------------------------- the call's option words


@fieldwise_init
struct _Options(ImplicitlyCopyable, Movable):
    """The call's option words (the method's keywords packed by its schema view): `count` 0 when the caller gave no
    keyword (every keyword at its default)."""
    var address: Int
    var count: Int

    def given(self) -> Bool:
        return self.count > 0

    def word(self, k: Int, default: Float64) -> Float64:
        if k < 0 or k >= self.count:
            return default
        return _F64P(unsafe_from_address=self.address)[unsafe_offset=k]

    def bits(self, k: Int) -> UInt64:
        """A split32 pair (low 32 bits at k, high at k + 1) as its 64-bit word."""
        var lo = UInt64(Int(self.word(k, 0.0))) & UInt64(0xFFFFFFFF)
        var hi = UInt64(Int(self.word(k + 1, 0.0))) & UInt64(0xFFFFFFFF)
        return (hi << 32) | lo

    def dims(self, given_at: Int, count_at: Int, mut dims: List[Int]) raises -> Bool:
        """`size` (none_flag_word `given_at`, count_tail `count_at`): False for None (one draw, Python's scalar),
        else its dimensions into `dims`."""
        dims = List[Int]()
        if self.word(given_at, 0.0) == 0.0:
            return False
        var rank = Int(self.word(count_at, 0.0))
        if rank < 0 or count_at + rank >= self.count:
            raise Error("mojolearn: internal error (please report it): a RANDSTREAM call's size words are short")
        for k in range(rank):  # driver-loop: over the size's rank
            dims.append(Int(self.word(count_at + 1 + k, 0.0)))
        return True


def _options(call: _CallPtr) -> _Options:
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count <= 0:
        return _Options(0, 0)
    return _Options(call[].params, call[].param_count)


def _missing(method: String, name: String) -> Error:
    """Python's words for a required argument not given (no keyword at all on the C call)."""
    return Error("TypeError: " + method + "() missing 1 required positional argument: '" + name + "'")


def _signed(bits: UInt64) -> Int64:
    """A split32 pair's 64 bits as the int64 the C caller gave (two's complement)."""
    return bitcast[DType.int64](bits)


# ---------------------------------------------------------------- RUN of one request on this library's column


def _rs_run(q: RsRequest) raises:
    """The request on this library's column: the CPU column's host body or the GPU column's device body (the same
    bodies the Python door reaches through the host image and the GPU image's typed table). The words are named
    again after the call: the body reads them by address."""
    var words = q.write()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        rs_run_host(Int(words.unsafe_ptr()), len(words))
    else:
        rs_run_device(Int(words.unsafe_ptr()), len(words))
    _ = len(words)


# ---------------------------------------------------------------- RandomStream


@fieldwise_init
struct _Turn(ImplicitlyCopyable, Movable):
    """One call's place in the stream: the seed, the stream id the call draws from, (stream << 32) | index, and the
    index itself."""
    var seed: UInt64
    var stream: UInt64
    var index: UInt64


def _turn_word(slot: _SlotPtr) -> MutPointer[Int64, MutUntrackedOrigin]:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].turn_lock.unsafe_ptr()))


def _turn_lock(word: MutPointer[Int64, MutUntrackedOrigin]):
    """Spin until this thread holds the stream's lock word: 0 free, else the process id of its holder (module note, A
    FORKED PROCESS). A word held by another process id was copied from the parent at a fork while a parent thread held
    it: no thread here will let it go, so it is taken over. One getpid and one compare-exchange when free."""
    var me = Int64(Int(external_call["getpid", c_int]()))
    while True:  # driver-loop: spin on a stream's lock word (held for a few loads and stores)
        var expected = Int64(0)
        if Atomic.compare_exchange[success_ordering=Ordering.SEQUENTIAL, failure_ordering=Ordering.RELAXED](
                word, expected, me):
            return
        if expected != me and expected != Int64(0):
            var stale = expected
            if Atomic.compare_exchange[success_ordering=Ordering.SEQUENTIAL, failure_ordering=Ordering.RELAXED](
                    word, stale, me):
                return


def _turn_unlock(word: MutPointer[Int64, MutUntrackedOrigin]):
    Atomic.store[ordering=Ordering.RELEASE](word, Int64(0))


def _turn(slot: _SlotPtr, who: String, advance: Bool = True) raises -> _Turn:
    """The stream's next call index, taken and counted under its lock word (module note); refused in the stream's words
    when its 2**32 calls are made. `advance` False: the place as it is (state_dict, a read). One uncontended lock per
    call of a stream."""
    var word = _turn_word(slot)
    _turn_lock(word)
    var t = _Turn(slot[].seed, (slot[].stream << 32) | slot[].counter, slot[].counter)
    var stream = slot[].stream
    if advance and stream < UInt64(RS_TWO_POW_32) and t.index < UInt64(RS_TWO_POW_32):
        slot[].counter = t.index + 1
    _turn_unlock(word)
    rs_check_stream_state(stream, t.index, who)  # (nothing was counted when this refuses)
    return t


def _seed_take(slot: _SlotPtr, call: _CallPtr) raises:
    """SEED_STREAM_TAKE (core/seed_stream_words.mojo): the seed of one `random_state` parameter, the value
    `integers(0, 2**31)` returns at this place of the stream; `call.classes` the place. Host integer arithmetic on every
    column."""
    var t = _turn(slot, String("RandomStream"))
    call[].value = Float64(Int(rs_integer_at(rs_stream(t.seed, t.stream), UInt64(0), Int64(0), SEED_STREAM_SPAN)))
    call[].classes = Int(t.index)


def _shape_words(mut slot: RandStreamSlot, dims: List[Int], sized: Bool):
    slot.shape = List[Int64](capacity=max(len(dims), 1))
    if sized:
        for k in range(len(dims)):  # driver-loop: over the size's rank
            slot.shape.append(Int64(dims[k]))


def _draw(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """random / uniform / normal / standard_normal / exponential / standard_exponential / gamma / standard_gamma
    (bindings/randstreams_door.mojo `rs_draw` :214-283, its order): the stream's state, the size, the parameters,
    one request, the call counter advanced."""
    var o = _options(call)
    var kind = RS_UNIFORM
    var a = 0.0
    var b = 1.0
    if query == RS_Q_UNIFORM:
        a = o.word(RS_O_A, 0.0)
        b = o.word(RS_O_B, 1.0)
    elif query == RS_Q_NORMAL or query == RS_Q_STANDARD_NORMAL:
        kind = RS_NORMAL
        if query == RS_Q_NORMAL:
            a = o.word(RS_O_A, 0.0)
            b = o.word(RS_O_B, 1.0)
    elif query == RS_Q_EXPONENTIAL or query == RS_Q_STANDARD_EXPONENTIAL:
        kind = RS_EXPONENTIAL
        a = 1.0
        b = 0.0
        if query == RS_Q_EXPONENTIAL:
            a = o.word(RS_O_A, 1.0)
    elif query == RS_Q_GAMMA or query == RS_Q_STANDARD_GAMMA:
        kind = RS_GAMMA
        var method = String("RandomStream.gamma") if query == RS_Q_GAMMA else String("RandomStream.standard_gamma")
        if not o.given():
            raise _missing(method, "shape")
        a = o.word(RS_O_A, 0.0)
        b = o.word(RS_O_B, 1.0) if query == RS_Q_GAMMA else 1.0
    var who = rs_draw_who(kind)
    rs_check_stream_state(slot[].stream, slot[].counter, who)
    var dims = List[Int]()
    var sized = o.dims(RS_O_SIZE_GIVEN, RS_O_SIZE, dims)
    var n = rs_shape_count(dims, who) if sized else 1
    var p = rs_draw_params(kind, a, b, who)
    var t = _turn(slot, who)
    var q = RsRequest(RS_RUN_DRAW)
    q.n = n
    q.seed = t.seed
    q.stream = t.stream
    q.kind = kind
    q.a = p.a
    q.b = p.b
    slot[].values = List[Float32](unsafe_uninit_length=n)
    q.out = Int(slot[].values.unsafe_ptr())
    if n > 0:
        _rs_run(q)
    _shape_words(slot[], dims, sized)


def _integers(slot: _SlotPtr, call: _CallPtr) raises:
    """integers(low, high=None, size=None, dtype='int64', endpoint=False) (bindings/randstreams_door.mojo
    `rs_integers` :297-349, its order: the stream's state, the range, the size). dtype is the schema's (only int64)."""
    var o = _options(call)
    var who = String("RandomStream.integers")
    if not o.given():
        raise _missing(who, "low")
    rs_check_stream_state(slot[].stream, slot[].counter, who)
    var r = rs_integers_range(_signed(o.bits(RS_O_INT_LOW)), _signed(o.bits(RS_O_INT_HIGH)),
                              o.word(RS_O_INT_HIGH_GIVEN, 0.0) != 0.0, o.word(RS_O_INT_ENDPOINT, 0.0) != 0.0, who)
    var dims = List[Int]()
    var sized = o.dims(RS_O_INT_SIZE_GIVEN, RS_O_INT_SIZE, dims)
    var n = rs_shape_count(dims, who) if sized else 1
    var t = _turn(slot, who)
    var q = RsRequest(RS_RUN_INT)
    q.n = n
    q.seed = t.seed
    q.stream = t.stream
    q.low = r.low
    q.width = r.width
    slot[].ints = List[Int64](unsafe_uninit_length=n)
    q.out = Int(slot[].ints.unsafe_ptr())
    if n > 0:
        _rs_run(q)
    _shape_words(slot[], dims, sized)


def _permutation(slot: _SlotPtr, call: _CallPtr) raises:
    """permutation(x, axis=0) (numpy/random/_generator.pyx Generator.permutation; lane w680, T11). An int x (a bool
    too: NumPy's isinstance(x, int)): the stream's permutation of range(n) (bindings/randstreams_door.mojo
    `rs_permutation` :352-381), n at most 2**32; a negative n is NumPy's arange(n), empty. An array x of any rank: its
    copy shuffled along `axis`, ONE BODY with the int form and with choice: choice's draw without replacement over
    pop = x.shape[axis], taken whole (RSD_CHOICE_PERM: index i is rs_permutation_walk(s, pop, h, i) of this call's
    stream place, element i of the int form's permutation of range(pop)), then choice's take along the axis
    (`_take_along`, randstreams/draws.mojo rsd_gather_unit), in x's own element type. The array form answers entries,
    not positions, so it marks the call `positions_off` (core/member_abi.mojo; a 1-based language's state adds no
    index base to them). One call index of the stream either way. Cost: as choice's (x's words read and narrowed once
    per call, one draw over pop indices, one gather); the int form does what it did."""
    var who = String("RandomStream.permutation")
    var o = _begin(slot, call, who, "x")
    if Int(o.word(0, 0.0)) != RS_FORM_ARRAY:
        var n = rs_permutation_count(Int64(max(Int(o.word(1, 0.0)), 0)), who)
        slot[].ints = List[Int64](unsafe_uninit_length=n)
        var t = _turn(slot, who)
        if n > 0:
            var q = RsRequest(RS_RUN_PERM)
            q.n = n
            q.seed = t.seed
            q.stream = t.stream
            q.out = Int(slot[].ints.unsafe_ptr())
            _rs_run(q)
        var dims: List[Int] = [n]
        _shape_words(slot[], dims, True)
        slot[].choice_words = False  # the answer's block is choice's: these int64 positions
        return
    if Int(o.word(RS_O_PERM_RANK, 0.0)) < 1:
        raise Error("IndexError: x must be an integer or at least 1-dimensional")
    var counts: List[Int] = [2, RS_O_PERM_RANK]
    var tail = _Tail(o, counts)
    var x_words = List[UInt64]()
    var x = _arg_typed(o, tail, 0, False, 0.0, who, "x", RS_O_PERM_RANK, RS_O_PERM_DTYPE, x_words)
    var x_dtype = Int(o.word(RS_O_PERM_DTYPE, Float64(RS_DT_F64)))
    if _choice_bytes(x_dtype) == 0:
        raise Error("TypeError: " + who + ": x of dtype " + member_dtype_name(x_dtype) + " is not shuffled here; give an "
                    + "integer, bool, float32 or float64 array")
    var axis = Int(o.word(RS_O_PERM_AXIS, 0.0))
    var ax = axis + x.rank if axis < 0 else axis
    if ax < 0 or ax >= x.rank:
        # NumPy's normalize_axis_index: an AxisError, a ValueError (and an IndexError)
        raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension " + String(x.rank))
    var outer = 1
    var inner = 1
    for k in range(x.rank):  # driver-loop: over x's rank (at most eight)
        if k < ax:
            outer *= x.extents[k]
        elif k > ax:
            inner *= x.extents[k]
    var pop = x.extents[ax]
    if pop > RS_TWO_POW_32:
        raise Error("ValueError: " + who + ": x.shape[axis] must be at most 2**32 here")
    var t = _turn(slot, who)
    var q = RsDraw(RSD_OP_ELEMENT, RSD_CHOICE_PERM, pop, t.seed, t.stream)
    q.h = rs_permutation_half(UInt64(max(pop, 1)))
    slot[].ints = List[Int64](unsafe_uninit_length=pop)
    q.outi = Int(slot[].ints.unsafe_ptr())
    var dims: List[Int] = [pop]
    var shape = _take_along(slot, q, x, x_words^, x_dtype, ax, outer, inner, pop, dims)
    slot[].choice_words = True
    slot[].choice_dtype = x_dtype
    call[].positions_off = True
    if pop > 0:
        _rsd_run(q)
    _shape_of(slot[], shape)


def _state_dict(slot: _SlotPtr) raises:
    """state_dict() (bindings/randstreams_door.mojo `rs_state` :384-394): the state's three words, after the door's
    `_stream_state` checks. The seed is its 64 bits as an int64 word."""
    var t = _turn(slot, String("RandomStream.state_dict"), False)
    slot[].state[0] = _signed(t.seed)
    slot[].state[1] = Int64(Int(t.stream >> 32))
    slot[].state[2] = Int64(Int(t.index))


def _load_state_dict(slot: _SlotPtr, call: _CallPtr) raises:
    """load_state_dict(state) (bindings/randstreams_door.mojo `rs_load_state` :397-417): `state` the dict state_dict
    returns (a C DICT value with text keys), read and refused in the door's order by the schema's hook
    (randstreams/stream_schema.mojo `rs_state_hook`) into the option words; here the words become the state."""
    var o = _options(call)
    var who = String("RandomStream.load_state_dict")
    if not o.given() or o.word(RS_O_LOAD_READ, 0.0) == 0.0:
        raise _missing(who, "state")
    var stream = UInt64(Int(o.word(RS_O_LOAD_STREAM, 0.0)))
    var counter = UInt64(Int(o.word(RS_O_LOAD_COUNTER, 0.0)))
    rs_load_state_check(stream, counter, who)  # the hook checked it; one compare keeps a hand-made word list honest
    var word = _turn_word(slot)
    _turn_lock(word)
    slot[].seed = o.bits(RS_O_LOAD_SEED)
    slot[].stream = stream
    slot[].counter = counter
    _turn_unlock(word)
    slot[].state[2] = Int64(Int(counter))


# ---------------------------------------------------------------- Sobol and Halton


def _qmc_who(slot: _SlotPtr, method: String) -> String:
    return randstream_kind_name(slot[].kind) + "." + method


def _points_taken(engine: _SlotPtr, n: Int, who: String) raises -> Int:
    """The number of the first of an engine's next n points, which are the caller's: the engine's place is read and moved on
    under its lock word, so an engine's own call and a law's over it, or two laws', never take the same points (audit w775;
    the engine's own calls read and wrote its place outside the word). Refused in the engine's words, its place unmoved.
    One uncontended lock per call."""
    var word = _turn_word(engine)
    _turn_lock(word)
    var first = engine[].generated
    var limit = engine[].limit
    var fits = n >= 0 and first + n <= limit
    if fits:
        engine[].generated = first + n
    _turn_unlock(word)
    if not fits:
        if n > 0 and engine[].kind == RANDSTREAM_KIND_SOBOL:
            raise _sobol_maxn(engine, n)
        rs_qmc_take(first, n, limit, who)
    return first


def _table_there(engine: _SlotPtr) raises:
    """A Sobol / Halton engine's table on the device for the draw about to be made: its first draw places it (one wait),
    every later one reads the field (one branch a call). No lock of its own: a device library's member call and function
    call hold that device's work lock from end to end (core/member_abi.mojo `member_call`), so the engine's own call, a
    law's over it and qmc_quad's never meet here. Before the points are taken: a device that refuses the table takes none."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if not engine[].sequence.value().placed:
            table_place_on_device(engine[].sequence.value())


def _qmc_draw(slot: _SlotPtr, n: Int, who: String) raises:
    """Points num_generated .. num_generated + n - 1 (bindings/randstreams_door.mojo `_qmc_draw` :462-494) as an
    n x d float32 block; num_generated advanced."""
    qmc_improve_admit(slot[].improve, n, slot[].d)
    if n > 0:
        _table_there(slot)
    var first = _points_taken(slot, n, who)
    slot[].values = _qmc_points(slot[], first, n)


def _qmc_points(engine: RandStreamSlot, first: Int, n: Int) raises -> List[Float32]:
    """Points first .. first + n - 1 of a Sobol / Halton engine, improved as it says; the engine is only read (what is read
    here never changes after its first draw)."""
    var values = List[Float32](unsafe_uninit_length=n * engine.d)
    if n > 0:
        _points_run(engine.sequence.value(), first, n, values)
        _improved(engine.improve, engine.d, engine.seed, first, n, values)
    return values^


def _points_run(table: QmcTable, first: Int, n: Int, mut values: List[Float32]) raises:
    """Points first .. first + n - 1 (n > 0) of a table on this library's column; a device reads the engine's table where
    its first draw placed it (`_table_there`)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        qmc_fill_host(table, UInt64(first), n, host_list_ptr(values))
        _ = len(values)  # written through its pointer
    else:
        points_run_on_device(table, first, n, values)


def _improved(improve: Int, d: Int, seed: UInt64, first: Int, n: Int, mut points: List[Float32]) raises:
    """The n points just drawn, after the engine's `optimization` (one compare for an engine without). Its random choices
    are the engine's seed's and the place `first`'s, so the same call of the same engine makes the same ones."""
    if improve == QMC_AS_DRAWN:
        return
    var q = RsRequest(RS_RUN_IMPROVE)
    q.n = n
    q.d = d
    q.kind = improve
    q.seed = seed
    q.first = UInt64(first)
    q.out = Int(points.unsafe_ptr())
    _rs_run(q)


def _latin_draw(slot: _SlotPtr, n: Int, who: String) raises:
    """LatinHypercube.random: a hypercube of n points of its own, the one of the points drawn before it (so fast_forward(n)
    stands where random(n) would, and reset starts again)."""
    qmc_improve_admit(slot[].improve, n, slot[].d)
    # (built before the points are taken: what it refuses takes none)
    var table = latin_table(slot[].d, Int(slot[].table[0]), slot[].table[1] != 0, slot[].seed, UInt64(0), n)
    var first = _points_taken(slot, n, who)
    latin_begin(table, slot[].seed, UInt64(first))
    slot[].values = _latin_points(slot[], table, first, n)


def _latin_points(engine: RandStreamSlot, table: QmcTable, first: Int, n: Int) raises -> List[Float32]:
    """The n points of the hypercube `table` of a LatinHypercube, improved as the engine says; the engine is only read."""
    var values = List[Float32](unsafe_uninit_length=n * engine.d)
    if n > 0:
        _points_run(table, 0, n, values)
        _improved(engine.improve, engine.d, engine.seed, first, n, values)
    return values^


#: The seeds of the engines made from an engine (`qmc_engine_tables`): draws of this stream of its own seed.
comptime RS_TAG_SPAWN: UInt64 = 0x59A3000000000001


def _spawned(spawn: RandStream, k: Int) -> UInt64:
    """The seed of the k-th engine made from one."""
    return (UInt64(rs_u32_at(spawn, UInt64(2 * k + 1))) << 32) | UInt64(rs_u32_at(spawn, UInt64(2 * k)))


def _latin_tables(slot: _SlotPtr, n: Int, count: Int, mut tables: List[QmcTable]) raises -> Int:
    """`qmc_engine_tables` of a LatinHypercube: each estimate a hypercube of n points of its own, the first the one random(n)
    would draw, the others of new engines of its strength, scrambled (SciPy's). The first point is 0: a table is one
    hypercube."""
    var d = slot[].d
    var strength = Int(slot[].table[0])
    tables.append(latin_table(d, strength, slot[].table[1] != 0, slot[].seed, UInt64(0), n))
    latin_begin(tables[0], slot[].seed, UInt64(_points_taken(slot, n, _qmc_who(slot, "random"))))
    slot[].state[3] = Int64(slot[].generated)
    var spawn = rs_stream(slot[].seed, RS_TAG_SPAWN)
    for k in range(1, count):  # driver-loop: over the engines (one an estimate)
        tables.append(latin_table(d, strength, True, _spawned(spawn, k), UInt64(0), n))
    return 0


def _sequence(kind: Int, d: Int, scramble: Bool, seed: UInt64, bits: Int) raises -> QmcTable:
    """The table of a Sobol (of `bits` bits) or Halton sequence, in the form this library's column draws from. Once per
    engine."""
    if kind == RANDSTREAM_KIND_SOBOL:
        return sobol_table(d, scramble, seed, bits, on_device=not MEMBER_ROUTE_COLUMN_HOST)
    return halton_table(d, scramble, seed)


def _engine_like(slot: _SlotPtr, seed: UInt64, bits: Int) raises -> RandStreamSlot:
    """A new engine of `slot`'s class and parameters, scrambled (SciPy's `_init_quad`), of its own seed: the caller's own, in
    no store."""
    var own = RandStreamSlot()
    own.kind = slot[].kind
    own.d = slot[].d
    own.seed = seed
    own.limit = slot[].limit
    own.improve = slot[].improve
    if own.kind == RANDSTREAM_KIND_SOBOL or own.kind == RANDSTREAM_KIND_HALTON:
        own.sequence = _sequence(own.kind, own.d, True, seed, bits)
    else:
        own.table = [slot[].table[0], UInt32(1)]  # (a LatinHypercube's: its strength, scrambled)
    return own^


def _disk_table(wide: List[UInt64], d: Int, n: Int, radius: Float64) raises -> QmcTable:
    """The n points a PoissonDisk drew for one estimate as a table of given points, refused where there was room for fewer:
    SciPy's qmc_quad says each sample is of n_points points, yet adds up the values of those it got and divides by n_points,
    which is that share of the integral and no estimate of it."""
    if len(wide) < n * d:
        raise Error("ValueError: qmc_quad: the unit cube has room for " + String(len(wide) // d) + " of the " + String(n)
                    + " points of a PoissonDisk of radius " + String(radius) + ": take a smaller radius, or fewer n_points")
    return given_table(d, wide)


def _drawn_tables(slot: _SlotPtr, bits: Int, n: Int, count: Int, mut tables: List[QmcTable]) raises -> Int:
    """`qmc_engine_tables` of an engine whose sample is drawn whole, a PoissonDisk or one with an `optimization`: every
    estimate the random(n) of an engine of its own, improved as its class's is (SciPy's), as a table of given points
    (randstreams/qmc.mojo QMC_GIVEN). The later engines are this call's own: they stand in no store and take no lock."""
    var d = slot[].d
    var spawn = rs_stream(slot[].seed, RS_TAG_SPAWN)
    if slot[].kind == RANDSTREAM_KIND_DISK:
        var radius = slot[].numbers[0]
        for j in range(d):  # driver-loop: over the box's axes
            if slot[].numbers[1 + j] != 0.0 or slot[].numbers[1 + d + j] != 1.0:
                raise Error("ValueError: qmc_quad: the points of `qrng` must fill the unit cube: make the PoissonDisk without "
                            + "l_bounds and u_bounds")
        var wide = List[UInt64]()
        _disk_draw(slot, Float64(n), wide)
        slot[].state[3] = Int64(slot[].generated)
        tables.append(_disk_table(wide, d, n, radius))
        for k in range(1, count):  # driver-loop: over the engines (one an estimate, its draw on every core or the device)
            var disk = DiskState()
            _disk_more(slot[].numbers, slot[].table, d, _spawned(spawn, k), slot[].improve, disk, Float64(n), wide)
            tables.append(_disk_table(wide, d, n, radius))
        return 0
    var latin = slot[].kind == RANDSTREAM_KIND_LATIN
    if latin:
        _latin_draw(slot, n, _qmc_who(slot, "random"))
    else:
        _qmc_draw(slot, n, _qmc_who(slot, "random"))
    slot[].state[3] = Int64(slot[].generated)
    tables.append(given_table(d, _widened(slot[].values)))
    for k in range(1, count):  # driver-loop: over the engines (one an estimate, its draw on every core or the device)
        var own = _engine_like(slot, _spawned(spawn, k), bits)
        if latin:
            var table = latin_table(d, Int(own.table[0]), True, own.seed, UInt64(0), n)
            tables.append(given_table(d, _widened(_latin_points(own, table, 0, n))))
        else:
            tables.append(given_table(d, _widened(_qmc_points(own, 0, n))))
    return 0


def qmc_engine_tables(state: Int, kind_in: Int, d_in: Int, bits: Int, n: Int, count: Int,
                      mut tables: List[QmcTable]) raises -> Int:
    """`count` sequences for one estimate each (lane w751: scipy.integrate.qmc_quad): the engine `state` itself from the
    point it is at, which the call moves on by n points, or for state 0 a new scrambled sequence of the fixed seed
    (core/seed_none.mojo's samplers); then new engines of its kind and dimension, scrambled, their seeds drawn from the
    first one's. Answers the first point of the first sequence. Once per call."""
    var kind = kind_in
    var d = d_in
    var first = 0
    var seed: UInt64
    if state != 0:
        var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(state))
        kind = slot[].kind
        d = slot[].d
        seed = slot[].seed
        if kind == RANDSTREAM_KIND_DISK or slot[].improve != QMC_AS_DRAWN:
            return _drawn_tables(slot, bits, n, count, tables)
        if kind == RANDSTREAM_KIND_LATIN:
            return _latin_tables(slot, n, count, tables)
        if kind != RANDSTREAM_KIND_SOBOL and kind != RANDSTREAM_KIND_HALTON:
            raise Error("TypeError: `qrng` must be an instance of scipy.stats.qmc.QMCEngine.")
        first = _points_taken(slot, n, _qmc_who(slot, "random"))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            tables.append(slot[].sequence.value().copy())  # (the engine's own words)
        else:
            # the table on the context qmc_quad draws on, the engine's too. Only qmc_quad reads or writes `quad`, and the
            # device's work lock (`_table_there`) keeps an engine's own draws out of this call
            if not slot[].quad:
                slot[].quad = slot[].sequence.value().copy()
            table_place_for_quad(slot[].quad.value())
            tables.append(slot[].quad.value().copy())
        slot[].state[3] = Int64(slot[].generated)
    else:
        seed = seed_of_none(SEED_NONE_SAMPLER, String("qmc_quad"))
        tables.append(_sequence(kind, d, True, seed, bits))
    var spawn = rs_stream(seed, RS_TAG_SPAWN)
    for k in range(1, count):  # driver-loop: over the engines (one an estimate)
        var own = _spawned(spawn, k)
        tables.append(_sequence(kind, d, True, own, bits))
    return first


def _sobol_maxn(slot: _SlotPtr, n: Int) -> Error:
    """SciPy's words when a Sobol' draw passes its 2**bits points (stats/_qmc.py Sobol._random :1852-1860; lane w680,
    T11), the bits read back from the limit (2**bits, 2**53 for more bits) on this refusal only."""
    var bits = 0
    for k in range(SOBOL_WIDE_BITS + 1):  # small-loop(the exponent of the limit, on the refusal only)
        if (1 << k) == slot[].limit:
            bits = k
    var total = slot[].generated + n
    var text = ("ValueError: At most 2**" + String(bits) + "=" + String(slot[].limit) + " distinct points can be "
                + "generated. " + String(slot[].generated) + " points have been previously generated, then: n="
                + String(slot[].generated) + "+" + String(n) + "=" + String(total) + ". ")
    if bits < SOBOL_WIDE_BITS:
        text += "Consider increasing `bits`."
    return Error(text)


def _qmc_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var o = _options(call)
    if query == QMC_Q_RANDOM:
        # SciPy's workers (stats/_qmc.py `_validate_workers` :2892-2919): 0 or below -1 in its words. A valid count
        # changes no answer: the fill runs on every core (or the GPU), as the parameter's doc says (audit w769). Two
        # compares per call
        var workers = Int(o.word(QMC_O_WORKERS, -1.0))
        if workers == 0 or workers < -1:
            raise Error("ValueError: Invalid number of workers: " + String(workers) + ", must be -1 or > 0")
        if slot[].kind == RANDSTREAM_KIND_LATIN:
            _latin_draw(slot, Int(o.word(QMC_O_N, 1.0)), _qmc_who(slot, "random"))
        else:
            _qmc_draw(slot, Int(o.word(QMC_O_N, 1.0)), _qmc_who(slot, "random"))
    elif query == QMC_Q_RANDOM_BASE2 and slot[].kind == RANDSTREAM_KIND_SOBOL:
        var who = String("Sobol.random_base2")
        if not o.given():
            raise _missing(who, "m")
        _qmc_draw(slot, rs_qmc_base2_count(slot[].generated, Int(o.word(QMC_O_N, 0.0)), who), who)
    elif query == QMC_Q_RESET:
        slot[].generated = 0
    elif query == QMC_Q_FAST_FORWARD:
        if not o.given():
            raise _missing(_qmc_who(slot, "fast_forward"), "n")
        var n = Int(o.word(QMC_O_N, 0.0))
        rs_qmc_forward_check(slot[].generated, n, slot[].limit)
        _ = _points_taken(slot, n, _qmc_who(slot, "fast_forward"))
    else:
        member_unsupported(randstream_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)
    slot[].state[3] = Int64(slot[].generated)


# ---------------------------------------------------------------- the entry


def _qmc_seed(w: _Options, kind: Int, scramble: Bool) raises -> UInt64:
    """Sobol / Halton's scrambling seed (lane w680, T11): `rng`, or `seed`, SciPy 1.18's legacy keyword of it
    (scipy/_lib/_util.py `_transition_to_rng('seed')`, no end_version: the same meaning, no warning); both given is
    SciPy's TypeError, in its words; neither: the fixed seed of the samplers' group of core/seed_none.mojo (SciPy's
    default_rng(None) scrambles anew each time) when the sequence is scrambled, else 0 (an unscrambled
    sequence reads no seed). Once per construction."""
    var rng_given = w.word(QMC_W_RNG_GIVEN, 0.0) != 0.0
    var seed_given = w.word(QMC_W_LEGACY_GIVEN, 0.0) != 0.0
    if rng_given and seed_given:
        raise Error("TypeError: __init__() got multiple values for argument now known as `rng`. Specify one of "
                    + "`rng` or `seed`.")
    if rng_given:
        return w.bits(QMC_W_RNG)
    if seed_given:
        return w.bits(QMC_W_LEGACY_SEED)
    if scramble:
        return seed_of_none(SEED_NONE_SAMPLER, randstream_kind_name(kind))
    return UInt64(0)


def _new(call: _CallPtr) raises:
    """NEW from the schema's words (module note): a RandomStream's seed and stream as given (the schema refused what
    the door refuses, in its words), or for seed None the samplers' fixed seed (core/seed_none.mojo, where
    numpy.random.default_rng(None) takes a new one); a Sobol / Halton table built once (`sobol_table` /
    `halton_table`: the door's d range refusal, its words) from `_qmc_seed`'s seed, Sobol's of `bits` bits. Once per
    construction."""
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RANDSTREAM member takes its NEW words")
    var w = _Options(call[].params, call[].param_count)
    var kind = Int(w.word(RS_W_KIND, -1.0))
    var slot = RandStreamSlot()
    slot.kind = kind
    if kind == RANDSTREAM_KIND_STREAM:
        if call[].param_count < RS_STREAM_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RandomStream takes " + String(RS_STREAM_WORDS) + " words")
        slot.seed = w.bits(RS_W_SEED)
        if w.word(RS_W_SEED_GIVEN, 0.0) == 0.0:
            # seed None: the samplers' group of core/seed_none.mojo, the same fixed seed at every construction
            # (state_dict reports it)
            slot.seed = seed_of_none(SEED_NONE_SAMPLER, String("RandomStream"))
        slot.stream = UInt64(Int(w.word(RS_W_STREAM, 0.0)))
        slot.counter = 0
    elif kind == RANDSTREAM_KIND_SOBOL or kind == RANDSTREAM_KIND_HALTON:
        if call[].param_count < QMC_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Sobol / Halton state takes " + String(QMC_WORDS) + " words")
        var d = Int(w.word(QMC_W_D, 0.0))
        var scramble = w.word(QMC_W_SCRAMBLE, 1.0) != 0.0
        var seed = _qmc_seed(w, kind, scramble)
        var bits = Int(w.word(QMC_W_BITS, Float64(QMC_BITS_DEFAULT)))  # Sobol's (the schema checked 1 .. 64)
        var table = _sequence(kind, d, scramble, seed, bits)
        slot.d = d
        slot.seed = seed
        slot.limit = Int(table.limit)
        slot.improve = Int(w.word(QMC_W_IMPROVE if kind == RANDSTREAM_KIND_SOBOL else QMC_W_IMPROVE_HALTON, 0.0))
        slot.sequence = table^
        slot.generated = 0
    elif kind == RANDSTREAM_KIND_LATIN:
        if call[].param_count < QMC_WORDS + 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LatinHypercube state takes " + String(QMC_WORDS + 1) + " words")
        var d = Int(w.word(QMC_W_D, 0.0))
        if d < 1 or d > LATIN_MAX_DIM:
            raise Error("ValueError: LatinHypercube: d must be in [1, " + String(LATIN_MAX_DIM) + "], got " + String(d))
        slot.d = d
        # (its permutations are drawn whether the points are scrambled within their cells or not)
        slot.seed = _qmc_seed(w, kind, True)
        slot.limit = QMC_LATIN_LIMIT
        slot.improve = Int(w.word(QMC_W_IMPROVE, 0.0))
        # what a call builds its table from (randstreams/qmc.mojo `latin_table`): the strength, scramble
        slot.table = [UInt32(Int(w.word(QMC_W_STRENGTH, 1.0))), UInt32(1 if w.word(QMC_W_SCRAMBLE, 1.0) != 0.0 else 0)]
        slot.generated = 0
    elif kind == RANDSTREAM_KIND_NORMAL_QMC or kind == RANDSTREAM_KIND_COUNTS_QMC:
        _law_new(slot, w)
    elif kind == RANDSTREAM_KIND_DISK:
        _disk_new(slot, w)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown RANDSTREAM member kind " + String(kind))
    call[].state = _mint(slot^)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block (module note); the slot owns the words until this state's next call or free."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= RS_BLOCK_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RANDSTREAM member has " + String(RS_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == RS_BLOCK_COUNT - 1 else MEMBER_BLOCK_FAMILY + block
    var state_at = Int(slot[].state.unsafe_ptr())
    if block == RS_BLOCK_VALUES:
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), 1, len(slot[].values), MEMBER_F32)
    elif block == RS_BLOCK_SHAPE:
        call[].dst = MemberMatrix(Int(slot[].shape.unsafe_ptr()), 1, len(slot[].shape), MEMBER_I64)
    elif block == RS_BLOCK_INTS:
        call[].dst = MemberMatrix(Int(slot[].ints.unsafe_ptr()), 1, len(slot[].ints), MEMBER_I64)
    elif block == RS_BLOCK_SEED:
        # rt4r2-walk (2026-12-08): the words refreshed from the slot at the read, as RS_BLOCK_GENERATED is (they were
        # written only by a draw or state_dict, so a read after load_state_dict or construction saw stale words)
        slot[].state[0] = _signed(slot[].seed)
        call[].dst = MemberMatrix(state_at, 1, 1, MEMBER_I64)
    elif block == RS_BLOCK_STREAM:
        slot[].state[1] = Int64(Int(slot[].stream))
        call[].dst = MemberMatrix(state_at + 8, 1, 1, MEMBER_I64)
    elif block == RS_BLOCK_COUNTER:
        slot[].state[2] = Int64(Int(slot[].counter))
        call[].dst = MemberMatrix(state_at + 16, 1, 1, MEMBER_I64)
    elif block == RS_BLOCK_POINTS and slot[].kind >= RANDSTREAM_KIND_NORMAL_QMC:
        var rows = len(slot[].wide) // slot[].d if slot[].d > 0 else 0
        call[].dst = MemberMatrix(Int(slot[].wide.unsafe_ptr()), rows, slot[].d, MEMBER_F64)
    elif block == RS_BLOCK_POINTS:
        var rows = len(slot[].values) // slot[].d if slot[].d > 0 else 0
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), rows, slot[].d, MEMBER_F32)
    elif block == RS_BLOCK_GENERATED:
        slot[].state[3] = Int64(slot[].generated)
        call[].dst = MemberMatrix(state_at + 24, 1, 1, MEMBER_I64)
    elif block == RS_BLOCK_CHOICE:
        if slot[].choice_words:
            # (lane w560-array-params) in a's own element type (`_choice_narrow` wrote the words in it; the codes of
            # the one dtype table are MEMBER_*'s)
            call[].dst = MemberMatrix(Int(slot[].words64.unsafe_ptr()), 1, len(slot[].words64), slot[].choice_dtype)
        else:
            call[].dst = MemberMatrix(Int(slot[].ints.unsafe_ptr()), 1, len(slot[].ints), MEMBER_I64)
    elif block == MEMBER_BLOCK_NOTICES:
        # the last call's notices (rows 0: none), read by core/member_notices.mojo `member_notices_take`
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // 3, 3, MEMBER_F64)
    elif block == MEMBER_BLOCK_SCALARS:
        slot[].scalars[0] = Float64(slot[].generated)
        slot[].scalars[1] = Float64(slot[].d)
        slot[].scalars[2] = Float64(slot[].limit)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RANDSTREAM member has no block " + String(block))
    call[].block = block
    call[].out_cols = RS_BLOCK_COUNT


# ---------------------------------------------------------------- the saved parts (lane w776; core/saved_parts.mojo)
#
# THE POSITION of every class, so a loaded one draws what the saved one would draw next: part 0 int64 [kind, seed, stream,
# counter, generated, whether it made its own engine, that engine's seed and generated count, a PoissonDisk's pool words
# gone and tries]; parts 1 and 2 a PoissonDisk's points (float64 bits) and pool. The point tables are functions of the
# settings and the seed, made with the state; a law's given engine is a state of its own, saved beside it.

comptime _SAVED_WORDS = 10


def _export_saved(slot: _SlotPtr, call: _CallPtr) raises:
    if (call[].flags & MEMBER_SAVED_ASK) != 0:
        call[].out_cols = 1
        return
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        slot[].saved = List[Int64]()
        slot[].saved_disk = DiskState()
        return
    var part = saved_part(call[])
    if part == 0:
        # (under the stream's lock word: another state's call may be drawing from this one)
        var word = _turn_word(slot)
        _turn_lock(word)
        slot[].saved = [Int64(slot[].kind), _signed(slot[].seed), _signed(slot[].stream), _signed(slot[].counter),
                        Int64(slot[].generated), Int64(1 if slot[].owned else 0), Int64(0), Int64(0),
                        Int64(slot[].disk.gone), _signed(slot[].disk.tried)]
        slot[].saved_disk = slot[].disk.copy()
        _turn_unlock(word)
        if slot[].owned:
            # (lane w784: the engine's place under its own lock word, as every draw from it takes it: `_points_taken`)
            var engine = _slot_of(slot[].engine)
            var turn = _turn_word(engine)
            _turn_lock(turn)
            slot[].saved[6] = _signed(engine[].seed)
            slot[].saved[7] = Int64(engine[].generated)
            _turn_unlock(turn)
        call[].dst = saved_row_i64(slot[].saved)
    elif part == 1:
        call[].dst = saved_row_u64(slot[].saved_disk.points)
    else:
        call[].dst = walk_row_i32(slot[].saved_disk.pool)
    call[].out_cols = 3


def _seed_agrees(slot: _SlotPtr, seed: Int64, owner: String) raises:
    """A point sequence is made with its state from the settings' seed, so the saved one must be it (they differ only when
    the seed was left out and the default one is another now)."""
    if _signed(slot[].seed) != seed:
        raise Error("ValueError: mojolearn: the saved " + owner + " was made with another default seed than this library's: "
                    + "make it with rng given to save and load its position")


def _import_saved(slot: _SlotPtr, call: _CallPtr) raises:
    var owner = randstream_kind_name(slot[].kind)
    var part = saved_part(call[])
    if part > 2 or ((call[].flags & MEMBER_IMPORT_DONE) != 0) != (part == 2):
        raise saved_damaged(owner, "it has not its three parts")
    if part == 0:
        slot[].saved = walk_take_i64(call[].x, owner, "words")
        return
    if part == 1:
        slot[].saved_disk.points = saved_take_u64(call[].x, owner, "points")
        return
    slot[].saved_disk.pool = walk_take_i32(call[].x, owner, "pool")
    var w = slot[].saved.copy()
    if len(w) != _SAVED_WORDS or w[0] != Int64(slot[].kind) or w[4] < 0 or (w[5] != 0) != slot[].owned:
        raise saved_damaged(owner, "its words are not a " + owner + "'s")
    if slot[].kind == RANDSTREAM_KIND_STREAM:
        var stream = bitcast[DType.uint64](w[2])
        var counter = bitcast[DType.uint64](w[3])
        if stream >= UInt64(RS_TWO_POW_32) or counter > UInt64(RS_TWO_POW_32):
            raise saved_damaged(owner, "its stream or counter is out of range")
        slot[].seed = bitcast[DType.uint64](w[1])
        slot[].stream = stream
        slot[].counter = counter
    elif slot[].kind != RANDSTREAM_KIND_NORMAL_QMC and slot[].kind != RANDSTREAM_KIND_COUNTS_QMC:
        _seed_agrees(slot, w[1], owner)
        if Int(w[4]) > slot[].limit:
            raise saved_damaged(owner, "it drew more points than it has")
    if slot[].owned:
        var engine = _slot_of(slot[].engine)
        _seed_agrees(engine, w[6], owner)
        if w[7] < 0 or Int(w[7]) > engine[].limit:
            raise saved_damaged(owner, "its engine drew more points than it has")
        engine[].generated = Int(w[7])
    if slot[].kind == RANDSTREAM_KIND_DISK:
        _disk_whole(slot, owner)
        slot[].saved_disk.gone = Int(w[8])
        slot[].saved_disk.tried = bitcast[DType.uint64](w[9])
        if slot[].saved_disk.gone < 0 or slot[].saved_disk.gone > len(slot[].saved_disk.pool):
            raise saved_damaged(owner, "its pool is not whole")
        swap(slot[].disk, slot[].saved_disk)
    slot[].generated = Int(w[4])
    slot[].saved = List[Int64]()
    slot[].saved_disk = DiskState()


def _disk_whole(slot: _SlotPtr, owner: String) raises:
    """A loaded sample's points are in the box and its pool names points of it: a draw finds a point's cell and a pool's
    point by them. One pass, once per load."""
    ref disk = slot[].saved_disk
    var d = slot[].d
    var rows = len(disk.points) // d
    var whole = rows * d == len(disk.points)
    for e in range(len(disk.points) if whole else 0):  # small-loop(the numbers of one sample, once per load)
        var low = dw(slot[].numbers[1 + e % d])
        var high = dw(slot[].numbers[1 + d + e % d])
        whole = whole and dle(low, disk.points[e]) and dle(disk.points[e], high)
    for k in range(len(disk.pool) if whole else 0):  # small-loop(the pool of one sample, once per load)
        whole = whole and disk.pool[k] >= 0 and Int(disk.pool[k]) < rows
    if not whole:
        raise saved_damaged(owner, "its sample is not in its box")


def _randstream_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        var gone = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        if gone.owned:  # the engine a law made for itself goes with it (audit w769; one test a free)
            _ = _STORE.release(gone.engine)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        raise Error("NotImplementedError: mojolearn core: a RANDSTREAM member's outputs are data-sized: call the "
                    + "method with mojolearn_member_call_named and read its RESULT")
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    if operation == MEMBER_OP_EXPORT:
        if call[].block >= MEMBER_BLOCK_SAVED:
            _export_saved(slot, call)
        else:
            _export(slot, call)
        return 0
    if operation == MEMBER_OP_IMPORT and call[].block >= MEMBER_BLOCK_SAVED:
        _import_saved(slot, call)
        return 0
    if operation != MEMBER_OP_TRANSFORM or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(randstream_kind_name(kind), operation)
    var query = call[].block
    if kind == RANDSTREAM_KIND_STREAM:
        if query != SEED_STREAM_TAKE and len(slot[].notices) > 0:
            # the notices are the LAST call's (audit w530-t18a: they were cleared by the parameterised draws only, so a
            # random() after a warned multivariate_normal raised its RuntimeWarning again; an adapter reads the notices
            # after every call of a kind that keeps them). One length test per call; the seed query, which another
            # state's call makes from inside its own, touches no buffer of the state
            slot[].notices = List[Float64]()
        if query >= RS_Q_RANDOM and query <= RS_Q_STANDARD_GAMMA:
            _draw(slot, call, query)
        elif query == RS_Q_INTEGERS:
            _integers(slot, call)
        elif query == RS_Q_PERMUTATION:
            _permutation(slot, call)
        elif query == RS_Q_STATE_DICT:
            _state_dict(slot)
        elif query == RS_Q_LOAD_STATE_DICT:
            _load_state_dict(slot, call)
        elif query == SEED_STREAM_TAKE:
            _seed_take(slot, call)
        elif query >= RS_Q_BETA and query <= RS_Q_LOGNORMAL:
            if query == RS_Q_BETA:
                _beta(slot, call)
            elif query == RS_Q_BINOMIAL:
                _binomial(slot, call)
            elif query == RS_Q_POISSON:
                _poisson(slot, call)
            elif query == RS_Q_DIRICHLET:
                _dirichlet(slot, call)
            elif query == RS_Q_MULTIVARIATE_NORMAL:
                _multivariate_normal(slot, call)
            elif query == RS_Q_CHOICE:
                _choice(slot, call)
            elif query == RS_Q_STANDARD_T:
                _standard_t(slot, call)
            else:
                _lognormal(slot, call)
        else:
            member_unsupported(randstream_kind_name(kind), operation)
    elif kind == RANDSTREAM_KIND_DISK:
        _disk_call(slot, call, query)
    elif kind >= RANDSTREAM_KIND_NORMAL_QMC:
        _law_call(slot, call, query)
    else:
        _qmc_call(slot, call, query)
    return 0


def randstream_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the RANDSTREAM family (schema `MEMBER_ABI`)."""
    try:
        var word = _randstream_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock, the stream entries are API tables published once, a stream's counter is its state's own;
            # no other state is reached. So its C calls take no process lock.
            # MEMBER_STATE_LOCKED: the draws a call answers are the state's own buffers, read after the member returned;
            # two threads calling one stream (or one Sobol / Halton) wait for each other, two streams never do. The seed
            # queries touch no buffer and take the stream's lock word only (`_turn`), from inside any other call.
            word |= MEMBER_GIL_FREE | MEMBER_STATE_LOCKED
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


# ---------------------------------------------------------------- MultivariateNormalQMC, MultinomialQMC, PoissonDisk
# (audit w769) scipy.stats.qmc's laws over an engine's points (randstreams/qmc_laws.mojo) and its dart throwing
# (randstreams/qmc_disk.mojo): float64 samples by rows, block RS_BLOCK_POINTS.
# NEW WORDS. All: [0] kind, [3] .. [8] rng and seed as Sobol's.
#   the two laws: [1] inv_transform, or n_trials; [9] [10] mean's or pvals' count and columns; [11] .. [13] cov given, count,
#     columns; [14] .. [16] cov_root's; [17] .. [21] the engine's state words (given, member word, handle); the lists' numbers
#     follow the words in that order. The engine is the caller's own object, held while this state lives and moved on by every
#     sample; None makes a scrambled Sobol' engine of rng's seed, which belongs to this state.
#   PoissonDisk: [1] d, [2] hypersphere (0 volume, 1 surface), [9] optimization, [10] ncandidates, [11] radius,
#     [12] [13] l_bounds given, count; [14] [15] u_bounds'; [16] [17] their columns
comptime LAW_W_INVERSE = 1
comptime LAW_W_TRIALS = 1
comptime LAW_W_LIST = 9
comptime LAW_W_COV = 11
comptime LAW_W_ROOT = 14
comptime LAW_W_ENGINE = 17
comptime LAW_WORDS = 22
comptime DISK_W_SURFACE = 2
comptime DISK_W_IMPROVE = 9
comptime DISK_W_TRIES = 10
comptime DISK_W_RADIUS = 11
comptime DISK_W_LOWER = 12
comptime DISK_W_UPPER = 14
comptime DISK_W_LOWER_COLS = 16
comptime DISK_W_UPPER_COLS = 17
comptime DISK_WORDS = 18
#: the largest dimension of a disk sample and count of its candidates
comptime DISK_MAX_DIM = 1024
comptime DISK_MAX_TRIES = 65536


def _list_of(mut tail: _Tail, n: Int) raises -> List[Float64]:
    """The next list of the words' tail: a parameter's numbers."""
    var at = _F64P(unsafe_from_address=tail.take(n))
    var values = List[Float64](capacity=n)
    for k in range(n):  # driver-loop: over one parameter's numbers, once per construction
        values.append(at[unsafe_offset=k])
    return values^


def _law_factor(cov: List[Float64], d: Int) raises -> List[Float64]:
    """F by rows with F' F = cov: the transpose of the lower Cholesky factor. A pivot that is no more than its rounding error
    is 0, and so is its column (a semidefinite covariance, whose factor SciPy takes from the eigenvectors: another factor of
    the same matrix); SciPy's refusals of one that is not symmetric or has a negative direction: a pivot below 0 by more than
    1e-8, the eigenvalue SciPy still takes for 0, or a column under a pivot of 0 that no such matrix has. Row k, what is left
    of the covariance's column k, is made of the rows before it, a part of it a core. Once per construction."""
    for i in range(d):  # driver-loop: over the covariance (a parameter), once per construction
        for j in range(d):  # driver-loop: over the covariance's columns
            var a = dw(cov[i * d + j])
            var b = dw(cov[j * d + i])
            if not (deq(a, b) or dle(dabs(dsub(a, b)), dadd(dw(1e-08), dmul(dw(1e-05), dabs(b))))):
                raise Error("ValueError: Covariance matrix is not symmetric.")
    var f = List[D64](length=d * d, fill=D64_ZERO)  # f[k d + i] = L[i][k]
    for k in range(d):  # driver-loop: over the factor's columns
        var long = d - k
        var tasks = max(host_predict_task_count_work(long, long * (k + 1) * 4), 1)
        var chunk = host_predict_chunk(long, tasks)

        def rests(t: Int) {imm cov, mut f, imm d, imm k, imm chunk}:
            var lo = k + t * chunk
            var hi = min(lo + chunk, d)
            for i in range(lo, hi):  # this task's part of the row
                f[k * d + i] = dw(cov[i * d + k])
            for u in range(k):  # the rows before
                var by = f[u * d + k]
                for i in range(lo, hi):  # this task's part of the row
                    f[k * d + i] = trsm_term_d64(f[u * d + i], by, f[k * d + i])

        host_parallelize(rests, tasks)
        var whole = dabs(dw(cov[k * d + k]))
        var least = dmul(dmul(dfrom_int(d), dw(2.220446049250313e-16)), whole)
        var under = dmax(least, dw(1e-08))
        var rest = f[k * d + k]
        if dgt(rest, least):
            var pivot = dsqrt(rest)
            f[k * d + k] = pivot
            for i in range(k + 1, d):  # driver-loop: over the row
                f[k * d + i] = ddiv(f[k * d + i], pivot)
            continue
        if not dle(dneg(under), rest):
            raise Error("ValueError: Covariance matrix not PSD.")
        f[k * d + k] = D64_ZERO
        for i in range(k + 1, d):  # driver-loop: over the row
            rest = f[k * d + i]
            if not dle(dmul(rest, rest), dmul(dmul(dw(4.0), under), dmax(dabs(dw(cov[i * d + i])), under))):
                raise Error("ValueError: Covariance matrix not PSD.")
            f[k * d + i] = D64_ZERO
    var values = List[Float64](capacity=d * d)
    for e in range(d * d):  # driver-loop: over the factor
        values.append(dv(f[e]))
    return values^


def _law_new(mut slot: RandStreamSlot, w: _Options) raises:
    """The state of a MultivariateNormalQMC or MultinomialQMC (section note)."""
    if w.count < LAW_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a law over an engine takes " + String(LAW_WORDS) + " words")
    var normal = slot.kind == RANDSTREAM_KIND_NORMAL_QMC
    var counts: List[Int] = [LAW_W_LIST, LAW_W_COV + 1, LAW_W_ROOT + 1]
    var tail = _Tail(w, counts)
    var first = _list_of(tail, Int(w.word(LAW_W_LIST, 0.0)))
    var d = len(first)
    var engine_d = 1
    slot.d = d
    if Int(w.word(LAW_W_LIST + 1, 0.0)) != 0 or d < 1:
        raise Error("ValueError: " + randstream_kind_name(slot.kind) + ": " + ("mean" if normal else "pvals")
                    + " must be a vector of at least one number")
    if normal:
        var cov = _list_of(tail, Int(w.word(LAW_W_COV + 1, 0.0)))
        var root = _list_of(tail, Int(w.word(LAW_W_ROOT + 1, 0.0)))
        slot.numbers = first^
        if w.word(LAW_W_COV, 0.0) != 0.0:
            var cols = Int(w.word(LAW_W_COV + 2, 0.0))
            if cols == 0:  # (a number, or a vector: one row)
                cols = len(cov)
            if len(cov) != d * cols:
                raise Error("ValueError: Dimension mismatch between mean and covariance.")
            if cols != d:
                raise Error("ValueError: Covariance matrix is not symmetric.")
            slot.numbers.extend(_law_factor(cov, d))
        elif w.word(LAW_W_ROOT, 0.0) != 0.0:
            var cols = Int(w.word(LAW_W_ROOT + 2, 0.0))
            if cols == 0:  # (a number, or a vector: one row)
                cols = len(root)
            if len(root) != d * cols:
                raise Error("ValueError: Dimension mismatch between mean and covariance.")
            if cols != d:
                raise Error("ValueError: MultivariateNormalQMC: cov_root must be a square matrix, got " + String(d) + " rows of "
                            + String(cols))
            slot.numbers.extend(root^)
        var inverse = w.word(LAW_W_INVERSE, 1.0) != 0.0
        slot.table = [UInt32(0 if inverse else 1)]
        engine_d = d if inverse else 2 * ((d + 1) // 2)
    else:
        var total = 0.0
        for j in range(d):  # driver-loop: over the categories, once per construction
            if first[j] < 0.0:
                raise Error("ValueError: Elements of pvals must be non-negative.")
        for j in range(d):  # driver-loop: over the categories, once per construction
            total += first[j]
            slot.numbers.append(total)
        if not (abs(total - 1.0) <= 1.001e-05):
            raise Error("ValueError: Elements of pvals must sum to 1.")
        slot.limit = Int(w.word(LAW_W_TRIALS, 0.0))
        if slot.limit < 0:
            raise Error("ValueError: MultinomialQMC: n_trials must be >= 0")
    # (lane w844: read before the engine, which has its own: rng and seed both given is SciPy's TypeError with an engine too)
    var seed = _qmc_seed(w, slot.kind, True)
    if w.word(LAW_W_ENGINE, 0.0) != 0.0:
        slot.engine = Int(w.word(LAW_W_ENGINE + 1, 0.0)) + Int(w.word(LAW_W_ENGINE + 2, 0.0)) * RS_TWO_POW_32
        var engine = _slot_of(slot.engine)
        if engine[].d != engine_d:
            if normal:
                raise Error("ValueError: Dimension of `engine` must be consistent with dimensions of mean and covariance. If "
                            + "`inv_transform` is False, it must be an even number.")
            raise Error("ValueError: Dimension of `engine` must be 1.")
        return
    var table = _sequence(RANDSTREAM_KIND_SOBOL, engine_d, True, seed, QMC_BITS_DEFAULT)
    var own = RandStreamSlot()
    own.kind = RANDSTREAM_KIND_SOBOL
    own.d = engine_d
    own.seed = seed
    own.limit = Int(table.limit)
    own.sequence = table^
    slot.engine = _mint(own^)
    slot.owned = True


def _law_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """random(n) of a law: the engine's next points, n of them or n n_trials, and one run (randstreams/qmc_laws.mojo)."""
    if query != QMC_Q_RANDOM:
        member_unsupported(randstream_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)
    var n = Int(_options(call).word(QMC_O_N, 1.0))
    var who = _qmc_who(slot, "random")
    var counting = slot[].kind == RANDSTREAM_KIND_COUNTS_QMC
    var d = slot[].d
    if n < 0:
        raise Error("ValueError: " + who + ": n must be >= 0")
    var engine = _slot_of(slot[].engine)
    var r = LawRun()
    r.n = n
    r.kind = engine[].kind
    r.engine_d = engine[].d
    r.seed = engine[].seed
    r.improve = engine[].improve
    var per = n
    var points = n
    if counting:
        r.trials = slot[].limit
        per = r.trials
        points = n * r.trials
        r.cumulative = List[D64](capacity=d)
        for j in range(d):  # driver-loop: over the categories (a parameter)
            r.cumulative.append(dw(slot[].numbers[j]))
    else:
        r.d = d
        r.paired = Int(slot[].table[0])
        r.mean = List[D64](capacity=d)
        r.root = List[D64](capacity=max(len(slot[].numbers) - d, 0))
        for j in range(d):  # driver-loop: over the mean (a parameter)
            r.mean.append(dw(slot[].numbers[j]))
        for e in range(d, len(slot[].numbers)):  # driver-loop: over the covariance's factor (a parameter)
            r.root.append(dw(slot[].numbers[e]))
    var made = Optional[QmcTable]()  # the table this call makes; a Sobol or Halton engine's own is read where it is
    if r.kind == RANDSTREAM_KIND_DISK:
        # its sample is drawn whole, and improved where the engine says so, before the run: as many points as there is room
        # for, so perhaps fewer samples than n, or trials than n_trials (SciPy's)
        var wide = List[UInt64]()
        _disk_draw(engine, Float64(points), wide)
        var table = given_table(r.engine_d, wide)
        r.kind = QMC_GIVEN
        r.improve = QMC_AS_DRAWN
        r.limit = table.limit
        made = table^
        if not counting:
            r.n = Int(r.limit)
    elif r.kind == RANDSTREAM_KIND_LATIN:
        qmc_improve_admit(r.improve, per, r.engine_d)
        # (built before the points are taken: what it refuses takes none)
        var table = latin_table(r.engine_d, Int(engine[].table[0]), engine[].table[1] != 0, r.seed, UInt64(0), per)
        r.first = UInt64(_points_taken(engine, points, _qmc_who(engine, "random")))
        r.place = r.first
        latin_begin(table, r.seed, r.first)
        r.limit = UInt64(per)
        made = table^
        if not counting:
            r.first = 0  # (the table is one hypercube, its points from the first)
    else:
        qmc_improve_admit(r.improve, per, r.engine_d)
        if points > 0:
            _table_there(engine)
        r.first = UInt64(_points_taken(engine, points, _qmc_who(engine, "random")))
        r.place = r.first
        r.limit = UInt64(engine[].limit)
    slot[].wide = List[UInt64](length=r.n * d, fill=UInt64(0))
    if r.n > 0:
        var dst = LawU64P(unsafe_from_address=Int(slot[].wide.unsafe_ptr()))
        if r.kind == RANDSTREAM_KIND_SOBOL or r.kind == RANDSTREAM_KIND_HALTON:
            _law_run(r, engine[].sequence.value(), dst)  # (`_table_there`, above)
        else:
            _law_run(r, made.value(), dst)
    slot[].generated += r.n


def _law_run(r: LawRun, table: QmcTable, dst: LawU64P) raises:
    """The run on this library's column; the table is only read."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        law_run_host(r, table, dst)
    else:
        law_run_on_device(r, table, dst)


def _disk_side(w: _Options, mut tail: _Tail, given: Int, cols: Int, d: Int, default: Float64) raises -> List[Float64]:
    """l_bounds or u_bounds: d numbers, or one for all."""
    var values = _list_of(tail, Int(w.word(given + 1, 0.0)))
    if w.word(given, 0.0) == 0.0:
        return List[Float64](length=d, fill=default)
    if Int(w.word(cols, 0.0)) != 0 or (len(values) != d and len(values) != 1):
        raise Error("ValueError: 'l_bounds' and 'u_bounds' must be broadcastable and respect the sample dimension")
    if len(values) == 1:
        return List[Float64](length=d, fill=values[0])
    return values^


def _disk_new(mut slot: RandStreamSlot, w: _Options) raises:
    """The state of a PoissonDisk (section note): its numbers are the radius, the lower and the upper bounds."""
    if w.count < DISK_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PoissonDisk state takes " + String(DISK_WORDS) + " words")
    var d = Int(w.word(QMC_W_D, 0.0))
    if d < 1 or d > DISK_MAX_DIM:
        raise Error("ValueError: PoissonDisk: d must be in [1, " + String(DISK_MAX_DIM) + "], got " + String(d))
    var tries = Int(w.word(DISK_W_TRIES, 30.0))
    if tries < 1 or tries > DISK_MAX_TRIES:
        raise Error("ValueError: PoissonDisk: ncandidates must be in [1, " + String(DISK_MAX_TRIES) + "], got " + String(tries))
    var radius = w.word(DISK_W_RADIUS, 0.05)
    if not (radius > 0.0 and radius < 1.0e150):
        raise Error("ValueError: PoissonDisk: radius must be a positive number")
    var counts: List[Int] = [DISK_W_LOWER + 1, DISK_W_UPPER + 1]
    var tail = _Tail(w, counts)
    var lower = _disk_side(w, tail, DISK_W_LOWER, DISK_W_LOWER_COLS, d, 0.0)
    var upper = _disk_side(w, tail, DISK_W_UPPER, DISK_W_UPPER_COLS, d, 1.0)
    for j in range(d):  # driver-loop: over the box's axes, once per construction
        if not (lower[j] < upper[j]) or upper[j] - lower[j] > 1.0e150:
            raise Error("ValueError: Bounds are not consistent 'l_bounds' < 'u_bounds'")
    slot.d = d
    slot.seed = _qmc_seed(w, slot.kind, True)
    slot.limit = QMC_LATIN_LIMIT
    slot.improve = Int(w.word(DISK_W_IMPROVE, 0.0))
    slot.table = [UInt32(1 if w.word(DISK_W_SURFACE, 0.0) != 0.0 else 0), UInt32(tries)]
    slot.numbers = [radius]
    slot.numbers.extend(lower^)
    slot.numbers.extend(upper^)


def _disk_draw(slot: _SlotPtr, want: Float64, mut wide: List[UInt64]) raises:
    """Up to `want` points more (infinite: until no more are found), their rows in `wide`. The engine's lock word is held to
    the end of the draw, since a draw changes the sample itself: an engine's own call and a law's over it take turns. A call
    that fails leaves the engine as it was."""
    var word = _turn_word(slot)
    _turn_lock(word)
    var points = len(slot[].disk.points)
    var pool = len(slot[].disk.pool)
    var gone = slot[].disk.gone
    var tried = slot[].disk.tried
    # (an improvement can fail after the last round, which writes among the pool's older numbers: only then a copy is kept)
    var numbers = slot[].disk.pool.copy() if slot[].improve != QMC_AS_DRAWN else List[Int32]()
    try:
        _disk_more(slot[].numbers, slot[].table, slot[].d, slot[].seed, slot[].improve, slot[].disk, want, wide)
        slot[].generated += len(wide) // slot[].d
    except error:
        slot[].disk.back_to(points, pool, gone, tried)
        if slot[].improve != QMC_AS_DRAWN:
            swap(slot[].disk.pool, numbers)
        _turn_unlock(word)
        raise error^
    _turn_unlock(word)


def _disk_more(numbers: List[Float64], table: List[UInt32], d: Int, seed: UInt64, improve: Int, mut disk: DiskState,
               want: Float64, mut wide: List[UInt64]) raises:
    """`_disk_draw`'s draw into the sample `disk` of an engine of these parameters (`_disk_new`'s words), and the improvement of
    what it drew."""
    var lower = List[D64](capacity=d)
    var upper = List[D64](capacity=d)
    for j in range(d):  # driver-loop: over the box's axes
        lower.append(dw(numbers[1 + j]))
        upper.append(dw(numbers[1 + d + j]))
    if improve != QMC_AS_DRAWN:
        qmc_improve_admit(improve, 2, d)
    var before = len(disk.points)
    if want > 0.0:
        var plan = DiskPlan(d, dw(numbers[0]), table[0] != 0, Int(table[1]), seed, lower, upper)
        plan.choose(before // d, want)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            disk_run_host(plan, disk, want)
        else:
            disk_run_on_device(plan, disk, want)
    wide = List[UInt64](capacity=len(disk.points) - before)
    wide.extend(Span(disk.points)[before : len(disk.points)])
    var rows = len(wide) // d
    # (an exchange has nothing to do for one point or one dimension: the sample stays as it was drawn)
    if improve == QMC_AS_DRAWN or rows < 2 or (improve == QMC_RANDOM_CD and d == 1):
        return
    if _outside_cube(wide):
        raise Error("ValueError: `sample` is not in unit hypercube" if improve == QMC_LLOYD
                    else "ValueError: Sample is not in unit hypercube.")
    qmc_improve_admit(improve, rows, d)
    var narrow = _narrowed(wide)
    _improved(improve, d, seed, before // d, rows, narrow)
    wide = _widened(narrow)


def _outside_cube(wide: List[UInt64]) -> Bool:
    """Whether a number (float64 words) is outside [0, 1]."""
    var count = len(wide)
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var found = List[Int32](length=tasks, fill=Int32(0))

    def look(t: Int) {imm wide, mut found, imm count, imm chunk}:
        for e in range(t * chunk, min((t + 1) * chunk, count)):  # this task's numbers
            if dlt(wide[e], D64_ZERO) or dgt(wide[e], D64_ONE):
                found[t] = Int32(1)
                break

    host_parallelize(look, tasks)
    for t in range(tasks):  # small-loop(the tasks)
        if found[t] != 0:
            return True
    return False


def _narrowed(wide: List[UInt64]) -> List[Float32]:
    """Float64 words as the float32 points an optimization works on."""
    var count = len(wide)
    var narrow = List[Float32](length=count, fill=Float32(0))
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)

    def cast(t: Int) {imm wide, mut narrow, imm count, imm chunk}:
        for e in range(t * chunk, min((t + 1) * chunk, count)):  # this task's numbers
            narrow[e] = dto_f32(wide[e])

    host_parallelize(cast, tasks)
    return narrow^


def _widened(narrow: List[Float32]) -> List[UInt64]:
    """Float32 points as float64 words."""
    var count = len(narrow)
    var wide = List[UInt64](length=count, fill=UInt64(0))
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)

    def cast(t: Int) {imm narrow, mut wide, imm count, imm chunk}:
        for e in range(t * chunk, min((t + 1) * chunk, count)):  # this task's numbers
            wide[e] = dfrom_f32(narrow[e])

    host_parallelize(cast, tasks)
    return wide^


def _disk_answer(slot: _SlotPtr, want: Float64) raises:
    """A draw as the call's answer, the state's own block."""
    var wide = List[UInt64]()
    _disk_draw(slot, want, wide)
    swap(slot[].wide, wide)


def _disk_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """random, reset, fast_forward (which draws, as SciPy's) and fill_space of a PoissonDisk."""
    var o = _options(call)
    if query == QMC_Q_RANDOM or query == QMC_Q_FAST_FORWARD:
        if query == QMC_Q_FAST_FORWARD and not o.given():
            raise _missing("PoissonDisk.fast_forward", "n")
        if query == QMC_Q_RANDOM:
            var workers = Int(o.word(QMC_O_WORKERS, -1.0))
            if workers == 0 or workers < -1:
                raise Error("ValueError: Invalid number of workers: " + String(workers) + ", must be -1 or > 0")
        var n = Int(o.word(QMC_O_N, 1.0))
        if n < 0:
            raise Error("ValueError: " + _qmc_who(slot, "random") + ": n must be >= 0")
        _disk_answer(slot, Float64(n))
    elif query == QMC_Q_RESET:
        slot[].disk = DiskState()
        slot[].generated = 0
    elif query == QMC_Q_FILL_SPACE:
        _disk_answer(slot, 1.7976931348623157e308)
    else:
        member_unsupported(randstream_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)
    slot[].state[3] = Int64(slot[].generated)


# ---------------------------------------------------------------- the parameterised draws (lane w530-t18, task T18)
# beta, binomial, poisson, dirichlet, multivariate_normal, choice, standard_t, lognormal: NumPy Generator's names and
# signatures (core/schema/randstream.json), queries after SEED_STREAM_TAKE. Each admits in NumPy's order and words
# (randstreams/stream_admit.mojo), takes the stream's next call index, and runs ONE RsDraw (randstreams/draws.mojo) on
# this library's column. OPTION WORDS: an array-like keyword takes four words from its base m: [m] its form (0 not
# given, 1 a number, 2 an array), [m + 1] the number, [m + 2] the array's element count (its count_tail), [m + 3] the
# array's columns (0 for a vector); a size its none flag and count_tail as the other draws'. The tails (the arrays'
# elements, the size's dimensions) follow the fixed words in the keywords' order (`_Tail`). Cost (AGENTS.md "Care"):
# per call the option words read once, one pass over each parameter's elements (the checks, the float32 rounding and
# the hoisted consts, on the host cores where a parameter can be large), the output buffer, one RsDraw; nothing per
# element here.
# RANK AND DTYPE (lane w560-array-params; was audit w530-t18a's note that nothing of a parameter's rank or element type
# arrived here, so a 3-D lam was read as a matrix and an integer `a` came back as float64). Each array-like keyword's
# row asks the packer for its RANK (core/schema/randstream.json "rank_word"; core/member_schema.mojo `_array_pack`):
# the rank at that word, the extents after the elements in the tail, so the tail of an array keyword is count + rank
# words (`_Tail` sums both words). A parameter of ANY rank NumPy accepts is read with its true shape (`_arg` ->
# randstreams/stream_admit.mojo `rs_shaped_arg`) and broadcast by NumPy's rule (`rs_draw_shape`); when any parameter
# has three or more dimensions the call runs the WIDE units, which read each output element's parameter position
# through 1 + 3R axis words (`_widen`; randstreams/draws.mojo BROADCASTING; audit w560a: the parameters stay their own
# size, where they were laid out to the output's shape on the host), and a call of vectors and matrices pays nothing
# more. choice's `a` and `p` also ask for their ELEMENT
# TYPE ("dtype_word"): an integer or bool `a` travels as its int64 bits and comes back in its own dtype
# (`_choice_narrow`), a float32 one as float32; p's sum-to-one tolerance is NumPy's for p's dtype.

comptime RS_Q_BETA = 13
comptime RS_Q_BINOMIAL = 14
comptime RS_Q_POISSON = 15
comptime RS_Q_DIRICHLET = 16
comptime RS_Q_MULTIVARIATE_NORMAL = 17
comptime RS_Q_CHOICE = 18
comptime RS_Q_STANDARD_T = 19
comptime RS_Q_LOGNORMAL = 20
comptime RS_FORM_NUMBER = 1
comptime RS_FORM_ARRAY = 2
#: multivariate_normal's option words after its size: check_valid (0 warn, 1 raise, 2 ignore), tol, method (0 svd,
#: 1 eigh, 2 cholesky)
comptime RS_O_MVN_CHECK = 10
comptime RS_O_MVN_TOL = 11
comptime RS_O_MVN_METHOD = 12
comptime RS_MVN_RAISE = 1
comptime RS_MVN_IGNORE = 2
comptime RS_MVN_EIGH = 1
comptime RS_MVN_CHOLESKY = 2
#: choice's option words: a @0, size 4 / 5, replace 6, p @7 (form 7, count 8, cols 9), axis 10, shuffle 11, a's rank
#: 12 and element type 13, p's rank 14 and element type 15
comptime RS_O_CHOICE_REPLACE = 6
comptime RS_O_CHOICE_AXIS = 10
comptime RS_O_CHOICE_RANK_A = 12
comptime RS_O_CHOICE_DTYPE_A = 13
comptime RS_O_CHOICE_RANK_P = 14
comptime RS_O_CHOICE_DTYPE_P = 15
#: the rank words of the array keywords (lane w560-array-params; core/schema/randstream.json "rank_word", after each
#: method's other words): beta / binomial / lognormal's first and second parameter 10 and 11; poisson / standard_t /
#: dirichlet's one parameter 6; multivariate_normal's mean 13 and cov 14
comptime RS_O_RANK_A = 10
comptime RS_O_RANK_B = 11
comptime RS_O_RANK_ONE = 6
comptime RS_O_MVN_RANK_MEAN = 13
comptime RS_O_MVN_RANK_COV = 14
#: float32 resolution floor of the positive-semidefinite test (module note at `_mvn_factor`): 64 ulps of the largest
#: covariance entry
comptime RS_MVN_ULPS = Float32(64.0 * 1.1920928955078125e-07)
#: the atol of choice's sum-to-one test, NumPy's max(sqrt(eps64), sqrt(eps of p's dtype)) for a floating p, else
#: sqrt(eps64) (numpy/random/_generator.pyx Generator.choice). Lane w560-array-params: p's element type now arrives
#: (its dtype word), so the tolerance is NumPy's for it: float64 (and a list, an integer array) sqrt(2**-52), float32
#: sqrt(2**-23), float16 sqrt(2**-10), bfloat16 sqrt(2**-7). (Audit w530-t18a took float32's for every p, the dtype
#: being unknown here: a float64 p off by 1e-6 was accepted, which NumPy refuses.)
comptime RS_CHOICE_ATOL_F64 = 1.4901161193847656e-08
comptime RS_CHOICE_ATOL_F32 = 3.4526698300124393e-04
comptime RS_CHOICE_ATOL_F16 = 3.125e-02
comptime RS_CHOICE_ATOL_BF16 = 8.838834764831845e-02


def _choice_atol(dtype: Int) -> Float64:
    """NumPy's sum-to-one tolerance for a p of element type `dtype` (RS_CHOICE_ATOL_*)."""
    if dtype == RS_DT_F32:
        return RS_CHOICE_ATOL_F32
    if dtype == RS_DT_F16:
        return RS_CHOICE_ATOL_F16
    if dtype == RS_DT_BF16:
        return RS_CHOICE_ATOL_BF16
    return RS_CHOICE_ATOL_F64


def _choice_bytes(dtype: Int) -> Int:
    """The bytes of one answer element of choice for an array `a` of element type `dtype` (its own dtype, NumPy's):
    8 int64 / uint64 / float64, 4 int32 / uint32 / float32 / R's 4-byte logical, 2 int16 / uint16, 1 int8 / uint8 /
    bool; 0 a type this family does not answer in (refused in words)."""
    if dtype == RS_DT_F64 or dtype == 3 or dtype == 19:
        return 8
    if dtype == RS_DT_F32 or dtype == 2 or dtype == 9 or dtype == 22:
        return 4
    if dtype == 17 or dtype == 18:
        return 2
    if dtype == 4 or dtype == 10 or dtype == 16:
        return 1
    return 0


def _choice_narrow(mut words: List[UInt64], dtype: Int):
    """choice's `a` as its row sent it (an integer a's int64 bits, a float one's float64 bits) narrowed IN PLACE to
    a's own element type (lane w560-array-params; NumPy's choice answers in a's dtype), before the gather moves its
    elements as bits (audit w560a: parameter-sized host preparation; it narrowed the answer on the host after the
    device gather): element k is written at byte k x size, which never passes byte 8k it reads from, so one forward
    pass is safe. float32: the float64 rounded back (exact: it was a float32's value); an integer type: its low bytes
    (the value fits: it was one of a's). Once per call, over a's entries."""
    var size = _choice_bytes(dtype)
    if size == 8:
        return
    var n = len(words)
    var base = Int(words.unsafe_ptr())
    var src = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=base)
    if dtype == RS_DT_F32:
        var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=base)
        for k in range(n):  # driver-loop: over a's entries, once per call (in place, forward)
            dst[unsafe_offset=k] = Float32(bitcast[DType.float64](src[unsafe_offset=k]))
    elif size == 4:
        var dst = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=base)
        for k in range(n):  # driver-loop: over a's entries, once per call (in place, forward)
            dst[unsafe_offset=k] = UInt32(src[unsafe_offset=k] & UInt64(0xFFFFFFFF))
    elif size == 2:
        var dst = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=base)
        for k in range(n):  # driver-loop: over a's entries, once per call (in place, forward)
            dst[unsafe_offset=k] = UInt16(src[unsafe_offset=k] & UInt64(0xFFFF))
    elif size == 1:
        var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base)
        for k in range(n):  # driver-loop: over a's entries, once per call (in place, forward)
            dst[unsafe_offset=k] = UInt8(src[unsafe_offset=k] & UInt64(0xFF))
    _ = len(words)


struct _Tail(Movable):
    """The tails of a call's option words (module note): they start at the count of words minus the tails' total."""
    var o: _Options
    var next: Int

    def __init__(out self, o: _Options, count_words: List[Int]) raises:
        # (audit w530-t18a: the refusal comes before any field is set, so no partly made self is left by it)
        var total = 0
        for c in range(len(count_words)):  # driver-loop: over the method's tail keywords (a handful)
            total += Int(o.word(count_words[c], 0.0))
        if total < 0 or total > o.count:
            raise Error("mojolearn: internal error (please report it): a RANDSTREAM call's option words are shorter than its arrays")
        self.o = o
        self.next = o.count - total

    def take(mut self, n: Int) raises -> Int:
        """The address of the next n tail words."""
        if n < 0 or self.next + n > self.o.count:
            raise Error("mojolearn: internal error (please report it): a RANDSTREAM call's option words end before an array of " + String(n))
        var at = self.o.address + 8 * self.next
        self.next += n
        return at


#: the element types of the one dtype table (core/member_dtypes.mojo; MOJOLEARN_DTYPE_*) this family reads by number
comptime RS_DT_F32 = 0
comptime RS_DT_F64 = 1
comptime RS_DT_F16 = 6
comptime RS_DT_BF16 = 7


@always_inline
def _rs_int_dtype(dtype: Int) -> Bool:
    """An integer or bool element type (I32 2, I64 3, U8 4, U32 9, I8 10, BOOL 16, I16 17, U16 18, U64 19, BOOL32
    22): the packer sends such an array's elements as their int64 bits (core/member_schema.mojo `_dtype_is_integer`)."""
    return (dtype == 2 or dtype == 3 or dtype == 4 or dtype == 9 or dtype == 10 or dtype == 16 or dtype == 17
            or dtype == 18 or dtype == 19 or dtype == 22)


def _arg(o: _Options, mut tail: _Tail, m: Int, has_default: Bool, default: Float64, who: String,
         name: String, rank_at: Int) raises -> RsArg:
    """The array-like keyword at base word m (module note), its tail taken in order; its rank at word `rank_at`."""
    var raw = List[UInt64]()
    return _arg_typed(o, tail, m, has_default, default, who, name, rank_at, -1, raw)


def _arg_typed(o: _Options, mut tail: _Tail, m: Int, has_default: Bool, default: Float64, who: String,
               name: String, rank_at: Int, dtype_at: Int, mut raw: List[UInt64], count_at: Int = -1) raises -> RsArg:
    """`_arg` of a keyword whose row also sends its element type at word `dtype_at` (-1: none, float64): an integer
    array's tail words are its int64 bits (the values read as their float64), and `raw` receives the tail words as
    given (choice's gather moves them unchanged). The rank's extents follow the elements (module note RANK AND DTYPE).
    `count_at`: the word of the element count (-1: m + 2, after a number form's value word); (lane w695) choice's p has
    no number form, so its schema row packs [7] form, [8] count, [9] cols (core/schema/randstream.json `count_tail` 8,
    the tail's count word `_choice` sums): read at m + 2 = 9 (the cols word, 0 for a vector), p was taken as no
    elements and every choice with p refused "a and p must have same size" (the first verify run, local-units-r9:
    identity.random-stream-draws.choice-cdf, .choice-weighted, .choice-p-sum-refused)."""
    var form = Int(o.word(m, 0.0))
    if form == RS_FORM_NUMBER:
        return rs_scalar_arg(o.word(m + 1, 0.0))
    if form == RS_FORM_ARRAY:
        var cnt = Int(o.word(count_at if count_at >= 0 else m + 2, 0.0))
        var rank = Int(o.word(rank_at, 0.0))
        var ints = dtype_at >= 0 and _rs_int_dtype(Int(o.word(dtype_at, Float64(RS_DT_F64))))
        var src = _F64P(unsafe_from_address=tail.take(cnt))
        var vals = List[Float64](capacity=cnt)
        if dtype_at >= 0:
            raw = List[UInt64](capacity=cnt)
        for k in range(cnt):  # driver-loop: over one parameter's elements, once per call
            var w = src[unsafe_offset=k]
            vals.append(Float64(bitcast[DType.int64](w)) if ints else w)
            if dtype_at >= 0:
                raw.append(bitcast[DType.uint64](w))
        if rank < 1 or rank > 8:
            raise Error("mojolearn: internal error (please report it): a RANDSTREAM call's " + name + " has rank " + String(rank))
        var ext_src = _F64P(unsafe_from_address=tail.take(rank))
        var extents = List[Int](capacity=rank)
        for k in range(rank):  # driver-loop: over the parameter's rank (at most eight)
            extents.append(Int(ext_src[unsafe_offset=k]))
        return rs_shaped_arg(vals^, extents^, who, name)
    if has_default:
        return rs_scalar_arg(default)
    raise _missing(who, name)


def _wide(a: RsArg, b: RsArg) -> Bool:
    """A call with a parameter of three or more dimensions (`_widen` writes its axis words)."""
    return a.rank >= 3 or b.rank >= 3


def _axis_strides(mut axes: List[Int64], a: RsArg, r: Int):
    """Parameter `a`'s element strides on each of the output's r axes, appended (aligned from the last axis, NumPy's
    broadcast; 0 on an axis it broadcasts along: an extent of 1, or no axis of its own). Parameter-sized."""
    var pdims = a.dims()
    var pr = len(pdims)
    var strides = List[Int64](length=max(r, 1), fill=Int64(0))
    var run = 1
    for k in range(pr - 1, -1, -1):  # driver-loop: over the parameter's rank (at most eight)
        if pdims[k] != 1:
            strides[r - pr + k] = Int64(run)
        run *= pdims[k]
    for ax in range(r):  # driver-loop: over the output's axes
        axes.append(strides[ax])


def _widen(mut q: RsDraw, shape: List[Int], n: Int, a: RsArg, b: RsArg):
    """A call with a parameter of three or more dimensions (module note RANK AND DTYPE; audit w560a): the WIDE form's
    axis words (randstreams/draws.mojo module note BROADCASTING), [R, the output's R extents, a's R strides, b's R
    strides]: `a` the p0 / c0 parameter, `b` the p1 / c1 one (a scalar: strides 0). The parameters and their hoisted
    consts stay their own size: the units read element e's position through these words (was: every parameter laid
    out to the output's shape on the host, an output-sized host pass on the GPU path). 1 + 3R words once per such
    call."""
    if n <= 0:
        return
    var r = len(shape)
    q.axes = List[Int64](capacity=1 + 3 * r)
    q.axes.append(Int64(r))
    for ax in range(r):  # driver-loop: over the output's axes
        q.axes.append(Int64(shape[ax]))
    _axis_strides(q.axes, a, r)
    _axis_strides(q.axes, b, r)


def _tail_dims(o: _Options, mut tail: _Tail, given_at: Int, count_at: Int, mut dims: List[Int]) raises -> Bool:
    """`size` (its none flag at `given_at`, its rank at `count_at`, its dimensions in the tail): False for None."""
    dims = List[Int]()
    var rank = Int(o.word(count_at, 0.0))
    var src = _F64P(unsafe_from_address=tail.take(rank))
    if o.word(given_at, 0.0) == 0.0:
        return False
    for k in range(rank):  # driver-loop: over the size's rank
        dims.append(Int(src[unsafe_offset=k]))
    return True


def _shape_of(mut slot: RandStreamSlot, dims: List[Int]):
    """The answer's shape words (empty: Python's scalar)."""
    slot.shape = List[Int64](capacity=max(len(dims), 1))
    for k in range(len(dims)):  # driver-loop: over the answer's rank
        slot.shape.append(Int64(dims[k]))


def _bcast_words(mut q: RsDraw, shape: List[Int]):
    """The output's last two extents (draws.mojo module note BROADCASTING), at least 1 each."""
    var r = len(shape)
    q.oc = max(shape[r - 1], 1) if r >= 1 else 1
    q.orows = max(shape[r - 2], 1) if r >= 2 else 1


def _params(mut q: RsDraw, which: Int, var values: List[Float32], arg: RsArg):
    if which == 0:
        q.p0 = values^
        q.r0 = arg.rows
        q.k0 = arg.cols
    else:
        q.p1 = values^
        q.r1 = arg.rows
        q.k1 = arg.cols


def _gamma_consts_of(shapes: List[Float32], half: Bool) -> List[Float32]:
    """(d, c) of every shape (of df / 2 when `half`: standard_t), once per parameter element, on the host cores."""
    var n = len(shapes)
    var out = List[Float32](unsafe_uninit_length=max(2 * n, 1))
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(shapes.unsafe_ptr()))
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(n, n * 8), 1)
    var chunk = host_predict_chunk(n, tasks) if n > 0 else 1

    def task(t: Int) {imm src, imm dst, imm n, imm half, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # this task's parameter elements
            var sh = rs_t_shape(src[unsafe_offset=i]) if half else src[unsafe_offset=i]
            var dc = rs_gamma_consts(sh)
            dst[unsafe_offset=2 * i] = dc[0]
            dst[unsafe_offset=2 * i + 1] = dc[1]

    if n > 0:
        host_parallelize(task, tasks)
    return out^


def _poisson_consts_of(lams: List[Float32]) -> List[Float32]:
    """rs_poisson_consts of every lam, once per parameter element, on the host cores."""
    var n = len(lams)
    var out = List[Float32](unsafe_uninit_length=max(8 * n, 1))
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(lams.unsafe_ptr()))
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(n, n * 16), 1)
    var chunk = host_predict_chunk(n, tasks) if n > 0 else 1

    def task(t: Int) {imm src, imm dst, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # this task's parameter elements
            var k8 = rs_poisson_consts(src[unsafe_offset=i])
            for w in range(8):  # small-loop(eight consts words)
                dst[unsafe_offset=8 * i + w] = k8[w]

    if n > 0:
        host_parallelize(task, tasks)
    return out^


def _rsd_run(q: RsDraw) raises:
    """The draw on this library's column (the C library's CPU column runs the host body, a GPU column the device's)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        rsd_run_host(q)
    else:
        rsd_run_device(q)


def _begin(slot: _SlotPtr, call: _CallPtr, who: String, first: String) raises -> _Options:
    var o = _options(call)
    if not o.given():
        raise _missing(who, first)
    rs_check_stream_state(slot[].stream, slot[].counter, who)
    return o


def _float_out(slot: _SlotPtr, mut q: RsDraw, shape: List[Int], n: Int) raises:
    """A float32 answer of n draws in `shape`: the slot's values, the run, the shape."""
    slot[].values = List[Float32](unsafe_uninit_length=n)
    q.outf = Int(slot[].values.unsafe_ptr())
    if n > 0:
        _rsd_run(q)
    _shape_of(slot[], shape)


def _int_out(slot: _SlotPtr, mut q: RsDraw, shape: List[Int], n: Int) raises:
    """An int64 answer of n counts in `shape`."""
    slot[].ints = List[Int64](unsafe_uninit_length=n)
    q.outi = Int(slot[].ints.unsafe_ptr())
    if n > 0:
        _rsd_run(q)
    _shape_of(slot[], shape)


def _two_shapes(a: RsArg, b: RsArg) -> List[List[Int]]:
    var shapes = List[List[Int]]()
    shapes.append(a.dims())
    shapes.append(b.dims())
    return shapes^


def _one_shape(a: RsArg) -> List[List[Int]]:
    var shapes = List[List[Int]]()
    shapes.append(a.dims())
    return shapes^


def _beta(slot: _SlotPtr, call: _CallPtr) raises:
    """beta(a, b, size=None): NumPy's CONS_POSITIVE on a, then b."""
    var who = String("RandomStream.beta")
    var o = _begin(slot, call, who, "a")
    var counts: List[Int] = [2, RS_O_RANK_A, 6, RS_O_RANK_B, 9]
    var tail = _Tail(o, counts)
    var a = _arg(o, tail, 0, False, 0.0, who, "a", RS_O_RANK_A)
    var b = _arg(o, tail, 4, False, 0.0, who, "b", RS_O_RANK_B)
    var dims = List[Int]()
    var sized = _tail_dims(o, tail, 8, 9, dims)
    rs_check_positive(a, "a")
    rs_check_positive(b, "b")
    var a32 = rs_arg_finite32(a, who, "a")
    var b32 = rs_arg_finite32(b, who, "b")
    var shape = rs_draw_shape(sized, dims, _two_shapes(a, b))
    var n = rs_count_of(shape, who)
    var t = _turn(slot, who)
    var q = RsDraw(RSD_OP_ELEMENT, RSD_BETA, n, t.seed, t.stream)
    _bcast_words(q, shape)
    q.c0 = _gamma_consts_of(a32, False)
    q.c1 = _gamma_consts_of(b32, False)
    _params(q, 0, a32^, a)
    _params(q, 1, b32^, b)
    if _wide(a, b):
        _widen(q, shape, n, a, b)
    _float_out(slot, q, shape, n)


def _binomial(slot: _SlotPtr, call: _CallPtr) raises:
    """binomial(n, p, size=None): NumPy's order, p (CONS_BOUNDED_0_1) before n (CONS_NON_NEGATIVE)."""
    var who = String("RandomStream.binomial")
    var o = _begin(slot, call, who, "n")
    var counts: List[Int] = [2, RS_O_RANK_A, 6, RS_O_RANK_B, 9]
    var tail = _Tail(o, counts)
    var na = _arg(o, tail, 0, False, 0.0, who, "n", RS_O_RANK_A)
    var pa = _arg(o, tail, 4, False, 0.0, who, "p", RS_O_RANK_B)
    var dims = List[Int]()
    var sized = _tail_dims(o, tail, 8, 9, dims)
    rs_check_unit_interval(pa, "p", na.scalar() and pa.scalar())
    var n32 = rs_check_binomial_n(na, who)
    var p32 = rs_arg_finite32(pa, who, "p")
    var shape = rs_draw_shape(sized, dims, _two_shapes(na, pa))
    var n = rs_count_of(shape, who)
    var t = _turn(slot, who)
    var q = RsDraw(RSD_OP_ELEMENT, RSD_BINOMIAL, n, t.seed, t.stream)
    _bcast_words(q, shape)
    _params(q, 0, n32^, na)
    _params(q, 1, p32^, pa)
    if _wide(na, pa):
        _widen(q, shape, n, na, pa)
    _int_out(slot, q, shape, n)


def _poisson(slot: _SlotPtr, call: _CallPtr) raises:
    """poisson(lam=1.0, size=None): CONS_POISSON in NumPy's order, then this family's bound (2**24)."""
    var who = String("RandomStream.poisson")
    var o = _options(call)
    rs_check_stream_state(slot[].stream, slot[].counter, who)
    var counts: List[Int] = [2, RS_O_RANK_ONE, 5]
    var tail = _Tail(o, counts)
    var lam = _arg(o, tail, 0, True, 1.0, who, "lam", RS_O_RANK_ONE)
    var dims = List[Int]()
    var sized = _tail_dims(o, tail, 4, 5, dims)
    rs_check_lam(lam, who)
    var l32 = rs_arg_finite32(lam, who, "lam")
    var shape = rs_draw_shape(sized, dims, _one_shape(lam))
    var n = rs_count_of(shape, who)
    var t = _turn(slot, who)
    var q = RsDraw(RSD_OP_ELEMENT, RSD_POISSON, n, t.seed, t.stream)
    _bcast_words(q, shape)
    q.c0 = _poisson_consts_of(l32)
    _params(q, 0, l32^, lam)
    if lam.rank >= 3:
        _widen(q, shape, n, lam, rs_scalar_arg(0.0))
    _int_out(slot, q, shape, n)


def _standard_t(slot: _SlotPtr, call: _CallPtr) raises:
    """standard_t(df, size=None): CONS_POSITIVE `df <= 0`."""
    var who = String("RandomStream.standard_t")
    var o = _begin(slot, call, who, "df")
    var counts: List[Int] = [2, RS_O_RANK_ONE, 5]
    var tail = _Tail(o, counts)
    var df = _arg(o, tail, 0, False, 0.0, who, "df", RS_O_RANK_ONE)
    var dims = List[Int]()
    var sized = _tail_dims(o, tail, 4, 5, dims)
    rs_check_positive(df, "df")
    var d32 = rs_arg_finite32(df, who, "df")
    var shape = rs_draw_shape(sized, dims, _one_shape(df))
    var n = rs_count_of(shape, who)
    var t = _turn(slot, who)
    var q = RsDraw(RSD_OP_ELEMENT, RSD_STANDARD_T, n, t.seed, t.stream)
    _bcast_words(q, shape)
    q.c0 = _gamma_consts_of(d32, True)
    _params(q, 0, d32^, df)
    if df.rank >= 3:
        _widen(q, shape, n, df, rs_scalar_arg(0.0))
    _float_out(slot, q, shape, n)


def _lognormal(slot: _SlotPtr, call: _CallPtr) raises:
    """lognormal(mean=0.0, sigma=1.0, size=None): CONS_NON_NEGATIVE `sigma < 0`."""
    var who = String("RandomStream.lognormal")
    var o = _options(call)
    rs_check_stream_state(slot[].stream, slot[].counter, who)
    var counts: List[Int] = [2, RS_O_RANK_A, 6, RS_O_RANK_B, 9]
    var tail = _Tail(o, counts)
    var mean = _arg(o, tail, 0, True, 0.0, who, "mean", RS_O_RANK_A)
    var sigma = _arg(o, tail, 4, True, 1.0, who, "sigma", RS_O_RANK_B)
    var dims = List[Int]()
    var sized = _tail_dims(o, tail, 8, 9, dims)
    rs_check_non_negative(sigma, "sigma")
    var m32 = rs_arg_finite32(mean, who, "mean")
    var s32 = rs_arg_finite32(sigma, who, "sigma")
    var shape = rs_draw_shape(sized, dims, _two_shapes(mean, sigma))
    var n = rs_count_of(shape, who)
    var t = _turn(slot, who)
    var q = RsDraw(RSD_OP_ELEMENT, RSD_LOGNORMAL, n, t.seed, t.stream)
    _bcast_words(q, shape)
    _params(q, 0, m32^, mean)
    _params(q, 1, s32^, sigma)
    if _wide(mean, sigma):
        _widen(q, shape, n, mean, sigma)
    _float_out(slot, q, shape, n)


def _dirichlet(slot: _SlotPtr, call: _CallPtr) raises:
    """dirichlet(alpha, size=None): alpha one-dimensional and non-negative; the answer size + (k,)."""
    var who = String("RandomStream.dirichlet")
    var o = _begin(slot, call, who, "alpha")
    var counts: List[Int] = [2, RS_O_RANK_ONE, 5]
    var tail = _Tail(o, counts)
    var alpha = _arg(o, tail, 0, False, 0.0, who, "alpha", RS_O_RANK_ONE)
    var dims = List[Int]()
    var sized = _tail_dims(o, tail, 4, 5, dims)
    var a32 = rs_check_dirichlet_alpha(alpha, who)
    var k = len(a32)
    var rows = rs_count_of(dims, who) if sized else 1
    var shape = dims.copy()
    shape.append(k)
    var n = rs_count_of(shape, who)
    var t = _turn(slot, who)
    var q = RsDraw(RSD_OP_DIRICHLET, 0, rows, t.seed, t.stream)
    q.k = k
    q.c0 = _gamma_consts_of(a32, False)
    q.p0 = a32^
    _float_out(slot, q, shape, n)


def _mvn_factor(
    slot: _SlotPtr, cov: List[Float32], k: Int, method: Int, check: Int, tol: Float64
) raises -> List[Float32]:
    """The k x k factor F (x = mean + F z) ONCE per call, on the host, in the library's own bodies, rounded to the
    float32 words every column reads (draws.mojo module note THE FACTOR): 'cholesky' the lower Cholesky factor
    (x_decomp/cells.mojo `chol_serial`; not positive definite: NumPy's LinAlgError words); 'eigh' and 'svd' U
    diag(sqrt|w|) of the symmetric eigendecomposition (x_decomp/eigh_ops_host.mojo `eigh_op_sym_host`, the host
    eigensolver every eigh of the library runs) of the matrix NumPy's method reads ('eigh': the lower triangle; 'svd':
    for a symmetric matrix its singular vectors are its eigenvectors, so the symmetric part). Any F with F F^T = cov
    gives the same distribution; NumPy's own factor differs in sign and order, not in law. THE TEST (check_valid other
    than 'ignore'), NumPy's: 'eigh' every eigenvalue >= -tol; 'svd' U |w| U^T allclose to cov at rtol = atol = tol.
    The decomposition is float32 here, so tol is raised to a floor of 64 float32 ulps of the largest entry (NumPy's
    float64 rounding is far below its default 1e-8; float32's is not). Not passed: 'raise' refuses in NumPy's words,
    'warn' leaves NumPy's RuntimeWarning (notice 28). Host float32 arithmetic with every product pinned."""
    var f = List[Float32](length=max(k * k, 1), fill=Float32(0.0))
    if k == 0:
        return f^
    if method == RS_MVN_CHOLESKY:
        var a = cov.copy()
        var info = List[Float32](length=1, fill=Float32(0.0))
        chol_serial(F32Ptr(unsafe_from_address=Int(a.unsafe_ptr())), k,
                    F32Ptr(unsafe_from_address=Int(info.unsafe_ptr())))
        if info[0] != Float32(0.0):
            raise Error("LinAlgError: Matrix is not positive definite")
        return a^
    var m = List[Float32](unsafe_uninit_length=k * k)
    var top = Float32(0.0)
    for i in range(k):  # driver-loop: over the covariance's rows, once per call
        for j in range(k):  # small-loop(one row of the k x k covariance)
            var v: Float32
            if method == RS_MVN_EIGH:
                v = cov[max(i, j) * k + min(i, j)]
            else:
                v = ftz(identical_mul(Float32(0.5), ftz(cov[i * k + j] + cov[j * k + i])))
            m[i * k + j] = v
            top = max(top, abs(cov[i * k + j]))
    var w = List[Float32](unsafe_uninit_length=k)
    var vec = List[Float32](unsafe_uninit_length=k * k)
    var mp = F32Ptr(unsafe_from_address=Int(m.unsafe_ptr()))
    var wq = F32Ptr(unsafe_from_address=Int(w.unsafe_ptr()))
    var vq = F32Ptr(unsafe_from_address=Int(vec.unsafe_ptr()))
    if eigh_op_sym_host(mp, wq, vq, k) != 0:
        raise Error("LinAlgError: Eigenvalues did not converge")
    var root = List[Float32](unsafe_uninit_length=k)
    for j in range(k):  # driver-loop: over the eigenvalues, once per call
        root[j] = ftz(identical_sqrt(abs(w[j])))
    for i in range(k):  # driver-loop: over the factor's rows, once per call
        for j in range(k):  # small-loop(one row of the factor)
            f[i * k + j] = ftz(identical_mul(vec[i * k + j], root[j]))
    if check != RS_MVN_IGNORE:
        var floor_tol = ftz(identical_mul(RS_MVN_ULPS, top))
        var t32 = Float32(tol)
        var eff = t32 if t32 > floor_tol else floor_tol
        var psd = True
        if method == RS_MVN_EIGH:
            for j in range(k):  # driver-loop: over the eigenvalues, once per call
                if w[j] < Float32(0.0) - eff:
                    psd = False
        else:
            psd = _mvn_allclose(cov, vec, w, k, eff)
        if not psd:
            if check == RS_MVN_RAISE:
                raise Error("ValueError: covariance is not symmetric positive-semidefinite.")
            slot[].notices.append(Float64(MEMBER_NOTICE_MVN_NOT_PSD))
            slot[].notices.append(0.0)
            slot[].notices.append(0.0)
    _ = len(m)
    _ = len(w)
    _ = len(vec)
    return f^


def _mvn_allclose(cov: List[Float32], vec: List[Float32], w: List[Float32], k: Int, eff: Float32) raises -> Bool:
    """NumPy's svd test `allclose(U |w| U^T, cov, rtol=tol, atol=tol)`: each entry's reconstruction folded over the
    eigenvalues ascending (fma), one row of entries per host task."""
    var bad = List[Int32](length=k, fill=Int32(0))
    var cp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(cov.unsafe_ptr()))
    var vp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(vec.unsafe_ptr()))
    var wp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(w.unsafe_ptr()))
    var bp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))

    def row(i: Int) {imm cp, imm vp, imm wp, imm bp, imm k, imm eff}:
        for j in range(k):
            var acc = Float32(0.0)
            for c in range(k):
                acc = ftz(identical_mul_add(ftz(identical_mul(vp[unsafe_offset=i * k + c], abs(wp[unsafe_offset=c]))), vp[unsafe_offset=j * k + c], acc))
            var target = cp[unsafe_offset=i * k + j]
            if not (abs(ftz(acc - target)) <= ftz(eff + ftz(identical_mul(eff, abs(target))))):
                bp[unsafe_offset=i] = 1

    host_parallelize(row, k, 2 * k * k * k)
    var ok = True
    for i in range(k):  # driver-loop: over the rows' flags
        if bad[i] != 0:
            ok = False
    _ = len(bad)
    return ok


def _multivariate_normal(slot: _SlotPtr, call: _CallPtr) raises:
    """multivariate_normal(mean, cov, size=None, check_valid='warn', tol=1e-8, *, method='svd'): NumPy's shape checks
    and words, the factor once (`_mvn_factor`), the answer size + (k,)."""
    var who = String("RandomStream.multivariate_normal")
    var o = _begin(slot, call, who, "mean")
    var counts: List[Int] = [2, RS_O_MVN_RANK_MEAN, 6, RS_O_MVN_RANK_COV, 9]
    var tail = _Tail(o, counts)
    var mean = _arg(o, tail, 0, False, 0.0, who, "mean", RS_O_MVN_RANK_MEAN)
    var cov = _arg(o, tail, 4, False, 0.0, who, "cov", RS_O_MVN_RANK_COV)
    var dims = List[Int]()
    var sized = _tail_dims(o, tail, 8, 9, dims)
    var check = Int(o.word(RS_O_MVN_CHECK, 0.0))
    var tol = o.word(RS_O_MVN_TOL, 1.0e-8)
    var method = Int(o.word(RS_O_MVN_METHOD, 0.0))
    if mean.rank != 1:
        raise Error("ValueError: mean must be 1 dimensional")
    if cov.rank != 2 or cov.rows != cov.cols:
        raise Error("ValueError: cov must be 2 dimensional and square")
    if mean.count() != cov.rows:
        raise Error("ValueError: mean and cov must have same length")
    var k = mean.count()
    var m32 = rs_arg_finite32(mean, who, "mean")
    var c32 = rs_arg_finite32(cov, who, "cov")
    var factor = _mvn_factor(slot, c32, k, method, check, tol)
    var rows = rs_count_of(dims, who) if sized else 1
    var shape = dims.copy()
    shape.append(k)
    var n = rs_count_of(shape, who)
    var t = _turn(slot, who)
    var q = RsDraw(RSD_OP_MVN, 0, rows, t.seed, t.stream)
    q.k = k
    q.p0 = m32^
    q.p1 = factor^
    _float_out(slot, q, shape, n)


def _take_along(slot: _SlotPtr, mut q: RsDraw, a: RsArg, var a_words: List[UInt64], a_dtype: Int, axis: Int,
                outer: Int, inner: Int, m: Int, dims: List[Int]) -> List[Int]:
    """THE TAKE OF AN ARRAY a ALONG `axis` by the draw's m indices (NumPy's a.take(idx, axis)): choice's of an array a,
    and permutation's of an array x (lane w680, T11: moved here unchanged from `_choice`, so the two run one body). a's
    elements in a's own element type (lane w560-array-params: was each entry's float64 bits): the row's words (an
    integer a's int64 bits, a float one's float64 bits) narrowed once here, over a's own entries (audit w560a:
    parameter-sized, before the draw; it was the answer, narrowed on the host after the device gather), then moved as
    bits of q.esize bytes by the gather on the column that draws (randstreams/draws.mojo rsd_gather_unit). Answers the
    answer's shape: a's axes before `axis`, the indices' (`dims`), then a's axes after it. Once per call."""
    _choice_narrow(a_words, a_dtype)
    q.esize = _choice_bytes(a_dtype)
    q.gather = a_words^
    q.outer = outer
    q.inner = inner
    q.pop = UInt64(a.extents[axis])
    slot[].words64 = List[UInt64](unsafe_uninit_length=outer * m * inner)
    q.outw = Int(slot[].words64.unsafe_ptr())
    var shape = List[Int]()
    for k in range(axis):  # driver-loop: over a's leading axes
        shape.append(a.extents[k])
    for k in range(len(dims)):  # driver-loop: over the indices' rank
        shape.append(dims[k])
    for k in range(axis + 1, a.rank):  # driver-loop: over a's trailing axes
        shape.append(a.extents[k])
    return shape^


def _choice(slot: _SlotPtr, call: _CallPtr) raises:
    """choice(a, size=None, replace=True, p=None, axis=0, shuffle=True) in NumPy's order and words
    (numpy/random/_generator.pyx Generator.choice). The indices: replace without p, integers in [0, pop); replace with
    p, the bisection of NumPy's cumulative table (cumsum, divided by its last entry); without replace and p, the first
    draws of the stream's permutation of [0, pop) (a uniform sample in random order: shuffle=False gives the same, a
    speed hint NumPy makes no promise of order for); without replace with p, the exponential race (rs_weighted_key),
    NumPy's successive weighted draw. An int a answers the indices (int64); an array a (of any rank) its entries along
    `axis`, in a's OWN element type, as NumPy does (lane w560-array-params; audit w530-t18a's float64 answer came from
    the C value carrying no element type): a's row sends its element type (its dtype word) and an integer or bool a's
    elements as their int64 bits, so the gather moves a's words unchanged and `_choice_narrow` writes them in a's type
    (int8 .. int64, uint8 .. uint64, bool, float32, float64); float16, bfloat16 and complex a are refused in words.
    Probabilities are resolved to float32's 2**-24 (the table's bisection takes one float32 uniform); the sum-to-one
    test takes NumPy's tolerance for p's element type (`_choice_atol`)."""
    var who = String("RandomStream.choice")
    var o = _begin(slot, call, who, "a")
    var counts: List[Int] = [2, RS_O_CHOICE_RANK_A, 5, 8, RS_O_CHOICE_RANK_P]
    var tail = _Tail(o, counts)
    var a_form = Int(o.word(0, 0.0))
    var a_words = List[UInt64]()
    var a = _arg_typed(o, tail, 0, False, 0.0, who, "a", RS_O_CHOICE_RANK_A, RS_O_CHOICE_DTYPE_A, a_words)
    var a_dtype = Int(o.word(RS_O_CHOICE_DTYPE_A, Float64(RS_DT_F64)))
    if a_form == RS_FORM_ARRAY and _choice_bytes(a_dtype) == 0:
        raise Error("TypeError: " + who + ": a of dtype " + member_dtype_name(a_dtype) + " is not sampled here; give an "
                    + "integer, bool, float32 or float64 array")
    var dims = List[Int]()
    var sized = _tail_dims(o, tail, 4, 5, dims)
    var p_given = Int(o.word(7, 0.0)) == RS_FORM_ARRAY
    var p = rs_scalar_arg(0.0)
    var p_words = List[UInt64]()
    if p_given:
        p = _arg_typed(o, tail, 7, False, 0.0, who, "p", RS_O_CHOICE_RANK_P, RS_O_CHOICE_DTYPE_P, p_words, 8)
    var p_atol = _choice_atol(Int(o.word(RS_O_CHOICE_DTYPE_P, Float64(RS_DT_F64))))
    var replace = o.word(RS_O_CHOICE_REPLACE, 1.0) != 0.0
    var axis = Int(o.word(RS_O_CHOICE_AXIS, 0.0))
    var m = rs_count_of(dims, who) if sized else 1
    var pop = 0
    var outer = 1
    var inner = 1
    var is_array = a_form == RS_FORM_ARRAY
    if not is_array:
        pop = Int(a.values[0])
        if pop <= 0 and m != 0:
            raise Error("ValueError: a must be a positive integer unless no samples are taken")
    else:
        var ax = axis + a.rank if axis < 0 else axis
        if ax < 0 or ax >= a.rank:
            raise Error("IndexError: tuple index out of range")
        # (lane w560-array-params: any rank) the axes before `axis` are the outer blocks, those after it the inner
        for k in range(a.rank):  # driver-loop: over a's rank (at most eight)
            if k < ax:
                outer *= a.extents[k]
            elif k > ax:
                inner *= a.extents[k]
        pop = a.extents[ax]
        axis = ax
        if pop == 0 and m != 0:
            raise Error("ValueError: a cannot be empty unless no samples are taken")
    var cdf = List[Float32]()
    var logp = List[Float32]()
    var positive = 0
    if p_given:
        if p.rank != 1:
            raise Error("ValueError: p must be 1-dimensional")
        if p.count() != pop:
            raise Error("ValueError: a and p must have same size")
        # kahan_sum (NumPy's): adds only, no product to pin
        var total = 0.0
        var comp = 0.0
        for k in range(p.count()):  # SERIAL BY NATURE: a compensated sum (NumPy's order), once per call
            var y = p.values[k] - comp
            var t2 = total + y
            comp = (t2 - total) - y
            total = t2
        if total != total:
            raise Error("ValueError: Probabilities contain NaN")
        for k in range(p.count()):  # driver-loop: over p's entries, once per call
            if p.values[k] < 0.0:
                raise Error("ValueError: Probabilities are not non-negative")
            if p.values[k] > 0.0:
                positive += 1
        if abs(total - 1.0) > p_atol:
            raise Error("ValueError: Probabilities do not sum to 1. See Notes section of docstring for more "
                        + "information.")
    if not replace:
        if m > pop:
            raise Error("ValueError: Cannot take a larger sample than population when replace is False")
        if p_given and positive < m:
            raise Error("ValueError: Fewer non-zero entries in p than size")
    if pop > RS_TWO_POW_32:
        raise Error("ValueError: " + who + ": the population must be at most 2**32 here")
    if p_given:
        if replace:
            # NumPy's table: cdf = p.cumsum(); cdf /= cdf[-1] (float64, in order), rounded once to float32, the last
            # entry 1 so that every u < 1 lands below pop. SERIAL BY NATURE: a prefix sum, once per call
            cdf = List[Float32](unsafe_uninit_length=pop)
            var run = List[Float64](unsafe_uninit_length=pop)
            var acc = 0.0
            for k in range(pop):  # SERIAL BY NATURE: the prefix sum
                acc += p.values[k]
                run[k] = acc
            for k in range(pop):  # driver-loop: over the table, once per call
                cdf[k] = Float32(run[k] / acc)
            if pop > 0:
                cdf[pop - 1] = Float32(1.0)
        else:
            logp = List[Float32](unsafe_uninit_length=pop)
            for k in range(pop):  # driver-loop: over p's entries, once per call
                logp[k] = ftz(identical_log(Float32(p.values[k])))
    var t = _turn(slot, who)
    var q: RsDraw
    if p_given and not replace:
        q = RsDraw(RSD_OP_WEIGHTED, 0, pop, t.seed, t.stream)
        q.take = m
        q.p0 = logp^
    elif p_given:
        q = RsDraw(RSD_OP_ELEMENT, RSD_CHOICE_CDF, m, t.seed, t.stream)
        q.p0 = cdf^
    elif replace:
        q = RsDraw(RSD_OP_ELEMENT, RSD_CHOICE_INT, m, t.seed, t.stream)
    else:
        q = RsDraw(RSD_OP_ELEMENT, RSD_CHOICE_PERM, m, t.seed, t.stream)
        q.h = rs_permutation_half(UInt64(max(pop, 1)))
    q.pop = UInt64(max(pop, 1))
    slot[].ints = List[Int64](unsafe_uninit_length=m)
    q.outi = Int(slot[].ints.unsafe_ptr())
    var shape = List[Int]()
    if is_array:
        shape = _take_along(slot, q, a, a_words^, a_dtype, axis, outer, inner, m, dims)
    else:
        shape = dims.copy()
    slot[].choice_words = is_array
    slot[].choice_dtype = a_dtype if is_array else RS_DT_F64
    if m > 0 and pop > 0:
        _rsd_run(q)
    _shape_of(slot[], shape)
