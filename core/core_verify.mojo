# SPDX-License-Identifier: Apache-2.0
"""THE CORE VERIFY (lane CORE-VERIFY, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md section 7, M-DIGEST and V1):
the verify of the bits of a library, INSIDE the core, served through the C interface (mojolearn_verify_*) and through
it every generated adapter's `verify()`. No Python; nothing under bindings/ imports this file, and Python's
`python -m mojolearn verify` (bindings/mojolearn/_verify*.py, its fixtures, records and ledger) is untouched: this
verify is ADDED beside it (a later lane switches Python's to it once it reproduces it).

ONE LANE per served estimator (its conformance case: capi/tests/conformance.json, the schema's tiny fixture, a few
rows) and one per public function with a conformance case whose outputs have a digest (its first succeeding case of
capi/tests/function_conformance.json). The lanes, their inputs and their RECORDED REFERENCES are the generated table
core/verify_table.mojo (tools/ops/gen_verify_table.py; references in core/verify_references.json, recorded from a
run's report by `gen_verify_table.py --record`, never from a failing column).

A lane runs on THIS library's column:
  estimator  made by name with its construct values (core/member_host_params.mojo `member_host_named_state`, the C
             construction's body), minted into the state table and fitted on its fixture through the C fit's own
             core steps (core/member_state_ops.mojo `member_state_fit`; the fixture handed to the fit exactly as
             capi/tests/capi_smoke.c `case_fit_of` / `case_fit_call` hand it: the conformance case is the one
             specification of both), its digest taken BY THE CORE'S DIGEST (core/member_digest.mojo
             `member_digest_hex`: no second hash here), the state freed
  function   called with its case's named values and arrays (core/function_route.mojo `function_run`, the C call's
             body), every visible output kept, the RESULT's digest taken by core/member_digest.mojo
             `result_digest_hex` (the C library's `mojolearn_result_digest` reads the same function), the RESULT freed
and its digest is compared with the lane's ONE recorded reference: in `identical` mode the same digest is expected on
every column (CPU, Metal, sm_80, sm_89, gfx942), so a lane has one value, never one per vendor. A lane with no
reference reports OWED, never a pass. A fast library refuses the verify whole (fast promises no identical bits).

IT CAN FAIL: VERIFY_FLAG_TAMPER changes the lane's first input word by one unit in its last place (its raw word + 1)
and compares the digest with the reference (or, while the reference is OWED, with this run's untampered digest), so a
verify that cannot see a one-ULP change of its input reports MATCHED where DIFFERS is expected
(capi/tests/smoke_verify.h runs it).

PARALLEL PLAN. The lanes are independent units (each a few kilobytes of state). Every estimator lane whose kind
answers MEMBER_GIL_FREE runs on the host's worker pool (`host_parallelize`: the worker count is the pool's, the host's
cores; the device lock, taken inside the core's member entries, serializes their device work on a GPU column). A lane
of a kind WITHOUT MEMBER_GIL_FREE, every META lane (its construction runs its nested kinds' NEW on the calling
thread) and every function lane (no function answers MOJOLEARN_GIL_FREE: capi/mojolearn_core.h THREADS) runs after
the split, one after another on the calling thread: those kinds' host registries are process-wide and untraced, so
the header's one process-wide lock is what the verify keeps for them. Inside a pool task a lane's own host splits run
on its thread (core/host_parallel.mojo, the nested rule); a serial lane's run parallel inside as its family does.

THREADS (the C entries): the verify makes, fits and frees its own states and calls functions: an adapter holds its
process-wide lock for the call, as for any call of a kind without MOJOLEARN_GIL_FREE.

Cost: nothing on any other path (no existing call reads this file). A verify run: per lane one construction, one fit
on a few rows, one digest, one free (or one function call and one digest): the whole verify runs in seconds on a CPU.
"""
from std.memory import bitcast
from core.verify_types import (
    VerifyLane, VerifyArray, VerifyFixture, verify_hex_bytes, VERIFY_ALL, VERIFY_FLAG_TAMPER, VERIFY_KIND_ESTIMATOR,
    VERIFY_KIND_FUNCTION, VERIFY_OUTCOME_MATCHED, VERIFY_OUTCOME_DIFFERS, VERIFY_OUTCOME_OWED, VERIFY_OUTCOME_REFUSED,
    VERIFY_OUTCOME_NOT_ON_COLUMN, VERIFY_FIT_LABEL_COUNTS, VERIFY_FIT_Y_COLUMN, VERIFY_FIT_Y_PAIRS, VERIFY_FIT_EPOCHS,
)
from core.verify_table import (
    VERIFY_TABLE_SCHEMA_HASH, VERIFY_LANE_COUNT, VERIFY_ESTIMATOR_LANES, VERIFY_LANE_NAMES, verify_lane,
    verify_fixture, VERIFY_COVERAGE_COUNT, VERIFY_COVERAGE_NAMES, VERIFY_COVERAGE_FLAGS, VERIFY_COVERAGE_WHY,
)
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_GIL_FREE, MEMBER_OP_PARTIAL_FIT,
)
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_schema_table import SCHEMA_HASH
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_schema_types import (
    SchemaValue, SCHEMA_INPUT_X, SCHEMA_INPUT_Y, SCHEMA_INPUT_Y_CODES, SCHEMA_INPUT_NO_X, SCHEMA_INPUT_X3,
)
from core.member_host_door import member_host_named_refusal
from core.member_host_params import member_host_named_state
from core.member_state_ops import member_state_mint_made, member_state_fit, member_state_free
from core.member_state_table import MemberStatePtr, member_state_at, member_state_find
from core.member_digest import member_digest_hex, result_digest_hex
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_DEVICE
from core.device_route import DEVICE_CPU
from core.function_route import function_find, function_sizes, function_run, function_plan_at
from core.function_call import FunctionView, FUNCTION_SIZE_WORDS, FUNCTION_OUTPUT_SCALAR
from core.result_store import ResultArray, result_at, result_release, result_mint, RESULT_DTYPE_TEXT
from core.host_parallel import host_parallelize

comptime _WORDS = "mojolearn core verify: "


struct VerifyOutcome(Copyable, Movable, Defaultable):
    """One lane's outcome: VERIFY_OUTCOME_*, the digest it got ("" none), the digest expected ("" none) and the
    refusal's or the note's text ("" none)."""
    var outcome: Int
    var digest: String
    var expected: String
    var text: String

    def __init__(out self):
        self.outcome = VERIFY_OUTCOME_REFUSED
        self.digest = String("")
        self.expected = String("")
        self.text = String("RuntimeError: " + _WORDS + "the lane did not run")

    def __init__(out self, outcome: Int, var digest: String, var expected: String, var text: String):
        self.outcome = outcome
        self.digest = digest^
        self.expected = expected^
        self.text = text^


# ---- the lane list (the generated table's names; no lane is built to answer them)


def _lines(text: StaticString) -> List[String]:
    """The "\\n"-separated values of a generated table text. Once per entry call (a few thousand bytes)."""
    var out = List[String]()
    var whole = String(text)
    if whole.byte_length() == 0:
        return out^
    var parts = whole.split("\n")
    for k in range(len(parts)):  # small-loop(the table's names, once per entry call)
        out.append(String(parts[k]))
    _ = whole.byte_length()  # the slices above read it
    return out^


def verify_lane_count() -> Int:
    """The number of lanes this library's verify runs (estimator lanes first, then function lanes)."""
    return VERIFY_LANE_COUNT


def verify_lane_kind(which: Int) raises -> Int:
    """VERIFY_KIND_ESTIMATOR or VERIFY_KIND_FUNCTION of lane `which` (0 .. count - 1), refused in words outside."""
    if which < 0 or which >= VERIFY_LANE_COUNT:
        raise Error("ValueError: " + _WORDS + "lane " + String(which) + " is not 0 .. " + String(VERIFY_LANE_COUNT - 1))
    return VERIFY_KIND_ESTIMATOR if which < VERIFY_ESTIMATOR_LANES else VERIFY_KIND_FUNCTION


def verify_lane_name(which: Int) raises -> String:
    """Lane `which`'s name: the estimator's class name or the function's path."""
    _ = verify_lane_kind(which)  # the range check, in its words
    var names = _lines(VERIFY_LANE_NAMES)
    if which >= len(names):
        raise Error("RuntimeError: " + _WORDS + "the verify table names " + String(len(names)) + " lanes of "
            + String(VERIFY_LANE_COUNT) + ": run python3 tools/ops/gen_verify_table.py")
    return names[which].copy()


def verify_lane_find(name: String) raises -> Int:
    """The lane named `name`, refused in words when there is none."""
    var names = _lines(VERIFY_LANE_NAMES)
    for k in range(len(names)):  # small-loop(the lanes' names, once per lookup)
        if names[k] == name:
            return k
    raise Error("ValueError: " + _WORDS + "no lane named '" + name + "' (mojolearn_verify_count and "
        + "mojolearn_verify_name list the lanes)")


def verify_ready() raises:
    """The refusals every verify run makes first: a table generated from another schema than the library's, and a
    fast library."""
    if VERIFY_TABLE_SCHEMA_HASH != SCHEMA_HASH:
        raise Error("RuntimeError: " + _WORDS + "the verify table (core/verify_table.mojo) is of schema "
            + String(VERIFY_TABLE_SCHEMA_HASH) + " and this library of schema " + String(SCHEMA_HASH)
            + ": run python3 tools/ops/gen_verify_table.py and rebuild")
    if MEMBER_ROUTE_MODE == 0:
        # digest_'s own words for a fast model (core/member_digest.mojo `_admit`)
        raise Error("ValueError: " + _WORDS + "verify exists in identical mode only: fast mode promises no identical "
            + "bits, so a fast library has no reference to verify against")


# ---- one estimator lane


@always_inline
def _view(data: Int, rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    """A dense row-major host view; not given when the address or rows is 0 (the C library's `_view`)."""
    if data == 0 or rows <= 0:
        return MemberMatrix()
    return MemberMatrix(data, rows, cols, dtype)


def _fit_inputs(index: Int) raises -> Int:
    """The fit method's SCHEMA_INPUT_* mask of schema estimator `index` (what mojolearn_estimator_method answers in
    *inputs: the C smoke's `case_fit_of` reads the same word)."""
    ref e = schema_estimator_ref(index)[]
    var m = schema_method_find(e, "fit")
    if m < 0:
        raise Error("RuntimeError: " + _WORDS + e.name + " has no fit method")
    return e.methods[m].inputs


def _bump_f32(mut values: List[Float32]):
    """VERIFY_FLAG_TAMPER of a float32 fixture array: its first element's raw word + 1 (one ULP away from zero)."""
    if len(values) > 0:
        values[0] = bitcast[DType.float32](bitcast[DType.uint32](values[0]) + 1)


def _fixture_fit_digest(entry: MemberStatePtr, index: Int, lane: VerifyLane, mut fx: VerifyFixture,
                        tamper: Bool) raises -> String:
    """The lane's state fitted on its fixture as capi/tests/capi_smoke.c `case_fit_of` / `case_fit_call` fit it (the
    same rules, in the same order), then its digest by the core's digest."""
    var inputs = _fit_inputs(index)
    var ones = List[Float32]()
    var pairs = List[Float32]()
    var x_at = 1      # 1: the fixture's X, 2: the ones column, 0: none
    var x_rows = fx.rows
    var x_cols = fx.cols
    var y_at = 0      # 0: none, 1: the codes, 2: the float y, 3: the pairs
    var y_rows = 0
    var y_cols = 0
    var y_dtype = MEMBER_F32
    var classes = 0
    if (inputs & SCHEMA_INPUT_Y_CODES) != 0:
        y_at = 1
        y_rows = fx.rows
        y_cols = 1
        y_dtype = MEMBER_I32
        classes = fx.classes
    elif (inputs & SCHEMA_INPUT_Y) != 0:
        y_at = 2
        y_rows = fx.rows
        y_cols = 1
    if (inputs & SCHEMA_INPUT_NO_X) != 0 and (inputs & SCHEMA_INPUT_Y_CODES) != 0:
        # a label-only transformer (LabelEncoder, LabelBinarizer): y alone, no X
        x_at = 0
        x_rows = 0
        x_cols = 0
    if lane.fit_form == VERIFY_FIT_LABEL_COUNTS:
        # MultiLabelBinarizer's ragged input: X each row's label count (one label a row)
        ones = List[Float32](length=fx.rows, fill=Float32(1.0))
        x_at = 2
        x_rows = fx.rows
        x_cols = 1
    if ((inputs & SCHEMA_INPUT_NO_X) != 0 and (inputs & SCHEMA_INPUT_X) == 0 and (inputs & SCHEMA_INPUT_Y) != 0
            and (inputs & SCHEMA_INPUT_Y_CODES) == 0):
        # a fit with no X input at all (a forecaster's series): y one series of `rows` observations
        x_at = 0
        x_rows = 0
        x_cols = 0
        y_rows = 1
        y_cols = fx.rows
    if ((inputs & SCHEMA_INPUT_NO_X) != 0
            and (inputs & (SCHEMA_INPUT_X | SCHEMA_INPUT_Y | SCHEMA_INPUT_Y_CODES)) == 0):
        # a fit whose inputs name no data (its arrays are the constructor's)
        x_at = 0
        x_rows = 0
        x_cols = 0
        y_at = 0
        y_rows = 0
        y_cols = 0
    if ((inputs & SCHEMA_INPUT_X) != 0 and (inputs & SCHEMA_INPUT_Y) != 0 and (inputs & SCHEMA_INPUT_Y_CODES) == 0
            and fx.name == "series_times"):
        # a forecaster that takes its times beside the series: y series-major
        y_rows = 1
        y_cols = fx.rows
    if lane.fit_form == VERIFY_FIT_Y_COLUMN:
        x_at = 0
        x_rows = 0
        x_cols = 0
        y_at = 2
        y_rows = fx.rows
        y_cols = 1
        y_dtype = MEMBER_F32
        classes = 0
    elif lane.fit_form == VERIFY_FIT_Y_PAIRS:
        pairs = List[Float32](length=2 * fx.rows, fill=Float32(0.0))
        for i in range(fx.rows):  # small-loop(the fixture's rows: a dozen, once per lane)
            pairs[2 * i] = fx.codes[i].cast[DType.float32]()
            pairs[2 * i + 1] = fx.y[i]
        y_at = 3
        y_rows = fx.rows
        y_cols = 2
        y_dtype = MEMBER_F32
        classes = 0
    var steps = fx.cols if (inputs & SCHEMA_INPUT_X3) != 0 else 0
    if lane.fit_form == VERIFY_FIT_EPOCHS and (inputs & SCHEMA_INPUT_X3) != 0:
        steps = 1
    if tamper:
        # the first input word the fit reads (module note: VERIFY_FLAG_TAMPER)
        if x_at == 1:
            _bump_f32(fx.x)
        elif x_at == 2:
            _bump_f32(ones)
        elif y_at == 2:
            _bump_f32(fx.y)
        elif y_at == 3:
            _bump_f32(pairs)
        elif y_at == 1 and len(fx.codes) > 0:
            fx.codes[0] = fx.codes[0] + 1
        else:
            raise Error("ValueError: " + _WORDS + lane.name + "'s fit reads no input word to tamper with")
    var x_data = 0
    if x_at == 1:
        x_data = Int(fx.x.unsafe_ptr())
    elif x_at == 2:
        x_data = Int(ones.unsafe_ptr())
    var y_data = 0
    if y_at == 1:
        y_data = Int(fx.codes.unsafe_ptr())
    elif y_at == 2:
        y_data = Int(fx.y.unsafe_ptr())
    elif y_at == 3:
        y_data = Int(pairs.unsafe_ptr())
    if lane.before_fit:
        # conformance_before_fit: the X-less, keyword-free partial fit the estimator's fit needs first (AutoARIMA's
        # search), as the C smoke's `case_fit_call` runs it
        var first = MemberCall(entry[].plan.route, entry[].state)
        first.flags = 0
        first.fit_output = 0
        member_state_fit(entry, first, MEMBER_OP_PARTIAL_FIT, 0, 0, List[String](), List[SchemaValue]())
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = _view(x_data, x_rows, x_cols, MEMBER_F32)
    call.x.steps = steps
    call.y = _view(y_data, y_rows, y_cols, y_dtype)
    call.weights = MemberMatrix()
    call.classes = classes
    call.flags = 0
    call.fit_output = 0
    member_state_fit(entry, call, 0, x_rows, x_cols, lane.fit_keys, lane.fit_values)
    # the fit's views read these lists: alive past the fit (AGENTS.md part 6)
    _ = len(fx.x)
    _ = len(fx.y)
    _ = len(fx.codes)
    _ = len(ones)
    _ = len(pairs)
    return member_digest_hex(entry[].plan, entry[].record, entry[].state)


def _estimator_state(lane: VerifyLane) raises -> Int:
    """The lane's estimator made by name with its construct values (the C construction's body: the c_pending /
    unrouted refusal first, then `member_host_named_state`) and minted into the state table: its handle."""
    var index = schema_find(lane.name)
    if index < 0:
        raise Error("RuntimeError: " + _WORDS + "no estimator named '" + lane.name + "' in the core schema")
    ref e = schema_estimator_ref(index)[]
    var first = member_host_named_refusal(e)
    if first.byte_length() > 0:
        raise Error(first)
    var made = member_host_named_state(index, lane.keys, lane.values)
    return member_state_mint_made(made^)


def _free_made(lane: VerifyLane, handle: Int):
    """Free an estimator lane's state made earlier (`made` of `_estimator_digest`) that no digest took; 0: nothing."""
    if handle == 0:
        return
    var index = schema_find(lane.name)
    try:
        member_state_free(schema_estimator_ref(index)[].family, handle)
    except:
        pass  # the lane's own outcome is the one reported


def _estimator_digest(lane: VerifyLane, tamper: Bool, made: Int) raises -> String:
    """One estimator lane's digest (module note), its state freed on every path. `made`: the lane's state already
    made by `_estimator_state` and not yet fitted (the pool's GIL_FREE probe hands it over: lane AUDIT-VERIFY, was a
    second construction per lane), taken over and freed here; 0: made here."""
    var index = schema_find(lane.name)
    var family = schema_estimator_ref(index)[].family if index >= 0 else -1
    var handle = made if made != 0 else _estimator_state(lane)
    var digest = String("")
    try:
        # lane AUDIT-VERIFY: the fixture is read inside the try (a refused fixture left the made state in the table)
        var fx = verify_fixture(lane.fixture)
        digest = _fixture_fit_digest(member_state_at(family, handle), index, lane, fx, tamper)
    except error:
        try:
            member_state_free(family, handle)
        except:
            pass  # the lane's refusal is the one reported
        raise error^
    member_state_free(family, handle)
    return digest^


# ---- one function lane


def _bump_bytes(mut bytes: List[UInt8], width: Int):
    """VERIFY_FLAG_TAMPER of a function array: its first element's raw little-endian word + 1 (the first `width`
    bytes; a 16-byte complex128 element its real part's 8)."""
    var at = Int(bytes.unsafe_ptr())
    if width == 1:
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)[] += 1
    elif width == 2:
        MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=at)[] += 1
    elif width == 4:
        MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=at)[] += 1
    else:
        MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=at)[] += 1
    _ = len(bytes)


def _element_width(dtype: Int) -> Int:
    """The bytes of one element of a lane array's dtype (THE ONE dtype table; TEXT 0: never tampered with)."""
    if dtype == RESULT_DTYPE_TEXT:
        return 0
    if dtype == MEMBER_F32 or dtype == MEMBER_I32 or dtype == 9:  # 9: MEMBER_U32
        return 4
    if dtype == MEMBER_F64 or dtype == MEMBER_I64 or dtype == 11 or dtype == 15:  # C64, DATETIME_NS
        return 8
    if dtype == 4 or dtype == 10:  # U8, I8
        return 1
    if dtype == 6 or dtype == 7:  # F16, BF16 bits
        return 2
    if dtype == 12:  # C128
        return 16
    return 0


def _function_digest(lane: VerifyLane, tamper: Bool) raises -> String:
    """One function lane's digest (module note): the call with every visible output kept, the visible scalars as
    rank-0 float64 fields beside the RESULT's fields, `result_digest_hex`, the RESULT released on every path."""
    var id = function_find(lane.name)
    var arrays = lane.arrays.copy()  # this run's own bytes (a tamper changes them)
    var tampered = not tamper
    for k in range(len(arrays)):  # small-loop(the lane's arrays: a few)
        if len(arrays[k].bytes) == 0:
            # an empty array is GIVEN with no elements (the C smoke passes a non-NULL address): one zero word to
            # point at, never read (its extents say 0 elements)
            arrays[k].bytes = List[UInt8](length=16, fill=UInt8(0))
        elif not tampered:
            var width = _element_width(arrays[k].dtype)
            if width > 0 and len(arrays[k].bytes) >= min(width, 8):
                _bump_bytes(arrays[k].bytes, width)
                tampered = True
    if not tampered:
        raise Error("ValueError: " + _WORDS + lane.name + " has no numeric input word to tamper with")
    var keys = List[String](capacity=len(arrays))
    var views = List[FunctionView](capacity=len(arrays))
    for k in range(len(arrays)):  # small-loop(the lane's arrays)
        keys.append(arrays[k].key.copy())
        views.append(FunctionView.ranked(Int(arrays[k].bytes.unsafe_ptr()), len(arrays[k].shape),
                                         Int(arrays[k].shape.unsafe_ptr()) if len(arrays[k].shape) > 0 else 0,
                                         arrays[k].dtype))
    var plan = function_plan_at(id)
    var n_scalars = len(plan[].scalars)
    var scalars = List[Float64](length=n_scalars if n_scalars > 0 else 1, fill=0.0)
    # which outputs exist for these values (dtype -1: absent); no data is read
    var sizes = function_sizes(id, lane.keys, lane.values, keys, views)
    var handle = function_run(id, lane.keys, lane.values, keys, views, List[FunctionView](),
                              Int(scalars.unsafe_ptr()), n_scalars)
    _ = len(arrays)  # the views above read the arrays' bytes and shapes: alive past the call (AGENTS.md part 6)
    var fields = List[ResultArray]()
    var digest = String("")
    try:
        var s = 0
        # lane AUDIT-VERIFY: a result-object function keeps its scalars as RESULT fields in their own dtype and writes
        # nothing into `values` (core/function_call.mojo `function_call_body`): its scalars were hashed twice, once as
        # the never-written 0.0 under the field's own name
        var scalars_in_values = not plan[].layout.result_object
        for k in range(len(plan[].visible) if scalars_in_values else 0):  # small-loop(the function's visible outputs)
            ref o = plan[].layout.outputs[plan[].visible[k]]
            if o.kind != FUNCTION_OUTPUT_SCALAR:
                continue
            var present = sizes[FUNCTION_SIZE_WORDS * k + 1] >= 0
            if present and s < len(scalars):
                var word = List[UInt8](length=8, fill=UInt8(0))
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(word.unsafe_ptr()))[] = scalars[s]
                fields.append(ResultArray(o.name.copy(), MEMBER_F64, 0, 1, 0, word^))
            s += 1
        if handle != 0:
            var kept = result_at(handle)
            for k in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
                fields.append(kept[].arrays[k].copy())
        digest = result_digest_hex(lane.name, fields)
    except error:
        result_release(handle)  # a handle 0 or a stale one is left alone
        raise error^
    result_release(handle)
    return digest^


# ---- a lane's outcome


def _is_gpu_only_here(lane: VerifyLane) -> Bool:
    return lane.gpu_only and MEMBER_ROUTE_DEVICE == DEVICE_CPU


def _lane_digest(lane: VerifyLane, tamper: Bool, made: Int) raises -> String:
    """`made`: an estimator lane's unfitted state made earlier (taken over and freed on every path), 0 none."""
    if lane.kind == VERIFY_KIND_FUNCTION:
        return _function_digest(lane, tamper)
    return _estimator_digest(lane, tamper, made)


def _outcome_of(lane: VerifyLane, tamper: Bool, made: Int) -> VerifyOutcome:
    """Lane `lane` run on this column and compared (module note); never raises: a refusal is the REFUSED outcome with
    its words. `made`: an estimator lane's unfitted state the pool made (its first digest takes it over), 0 none; it
    is freed on every path."""
    var pending = made
    if _is_gpu_only_here(lane):
        _free_made(lane, pending)
        return VerifyOutcome(VERIFY_OUTCOME_NOT_ON_COLUMN, String(""), lane.expected.copy(),
                             String("its kernels exist on a GPU column only, and this library is the CPU column"))
    try:
        var expected = lane.expected.copy()
        var note = String("")
        if tamper and expected.byte_length() == 0:
            # no reference yet: the tampered digest is compared with this run's own untampered one
            var first = pending
            pending = 0  # handed over: `_lane_digest` frees it on every path
            expected = _lane_digest(lane, False, first)
            note = String("tamper: compared with this run's untampered digest (no reference recorded)")
        var use = pending
        pending = 0
        var digest = _lane_digest(lane, tamper, use)
        if expected.byte_length() == 0:
            return VerifyOutcome(VERIFY_OUTCOME_OWED, digest^, String(""),
                                 String("no reference recorded (tools/ops/gen_verify_table.py --record)"))
        if digest == expected:
            return VerifyOutcome(VERIFY_OUTCOME_MATCHED, digest^, expected^, note^)
        return VerifyOutcome(VERIFY_OUTCOME_DIFFERS, digest^, expected^, note^)
    except error:
        _free_made(lane, pending)  # not yet handed over (0 once it was)
        return VerifyOutcome(VERIFY_OUTCOME_REFUSED, String(""), lane.expected.copy(), String(error))


def _parallel_outcome(which: Int, tamper: Bool, mut deferred: Bool, mut kept: Int) -> VerifyOutcome:
    """A pool task's lane (module note, PARALLEL PLAN): an estimator lane of a GIL_FREE kind runs here; any other
    lane is left for the serial pass (`deferred`). The kind is known only once a state exists (a construction is safe
    on any thread, capi/mojolearn_core.h THREADS): a GIL_FREE lane's state is the one its digest fits, and a lane
    whose state is not GIL_FREE hands its unfitted state to the serial pass in `kept` (lane AUDIT-VERIFY: both were
    freed here and made again, one wasted construction per estimator lane); `kept` 0: nothing handed."""
    deferred = True
    kept = 0
    try:
        var lane = verify_lane(which)
        if lane.kind != VERIFY_KIND_ESTIMATOR or _is_gpu_only_here(lane):
            return VerifyOutcome()
        var index = schema_find(lane.name)
        if index < 0 or schema_estimator_ref(index)[].family == MEMBER_FAMILY_ENSEMBLE:
            return VerifyOutcome()
        var family = schema_estimator_ref(index)[].family
        var handle = _estimator_state(lane)
        var free_kind = False
        try:
            free_kind = (member_state_at(family, handle)[].record.mask & MEMBER_GIL_FREE) != 0
        except:
            pass
        if not free_kind:
            kept = handle  # the serial pass fits it on the calling thread
            return VerifyOutcome()
        deferred = False
        return _outcome_of(lane, tamper, handle)
    except:
        # anything refused here (the table, the construction) is run again, and reported, by the serial pass
        deferred = True
        return VerifyOutcome()


def verify_outcomes(which: Int, flags: Int) raises -> List[VerifyOutcome]:
    """THE VERIFY: lane `which` (VERIFY_ALL: every lane, in lane order), with VERIFY_FLAG_TAMPER or 0; one outcome per
    lane run. Refused whole (in words) for a table of another schema, a fast library, an unknown lane or flag."""
    verify_ready()
    if flags != 0 and flags != VERIFY_FLAG_TAMPER:
        raise Error("ValueError: " + _WORDS + "flags is 0 or MOJOLEARN_VERIFY_FLAG_TAMPER, got " + String(flags))
    var tamper = flags == VERIFY_FLAG_TAMPER
    var out = List[VerifyOutcome]()
    if which != VERIFY_ALL:
        _ = verify_lane_kind(which)  # the range check, in its words
        out.append(_outcome_of(verify_lane(which), tamper, 0))
        return out^
    var n = VERIFY_LANE_COUNT
    out = List[VerifyOutcome](length=n, fill=VerifyOutcome())
    var later = List[Int](length=n, fill=1)
    # an unfitted state a pool task made for a lane it left to the serial pass (0 none; lane AUDIT-VERIFY)
    var made = List[Int](length=n, fill=0)
    var out_at = Int(out.unsafe_ptr())
    var later_at = Int(later.unsafe_ptr())
    var made_at = Int(made.unsafe_ptr())

    def task(k: Int) {imm out_at, imm later_at, imm made_at, imm tamper}:
        var deferred = True
        var kept = 0
        var got = _parallel_outcome(k, tamper, deferred, kept)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=made_at)[k] = kept
        if not deferred:
            MutPointer[VerifyOutcome, MutUntrackedOrigin](unsafe_from_address=out_at)[k] = got^
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=later_at)[k] = 0

    # the estimator lanes only: a function lane is never GIL_FREE (module note)
    host_parallelize(task, VERIFY_ESTIMATOR_LANES)
    for k in range(n):  # driver-loop: over the lanes the pool left (kinds without GIL_FREE, METAs, functions)
        if later[k] != 0:
            try:
                out[k] = _outcome_of(verify_lane(k), tamper, made[k])
            except error:
                # verify_lane refused (the pool read the same lane, so never expected): a made state still goes
                if made[k] != 0:
                    try:
                        member_state_free(member_state_find(made[k])[].family, made[k])
                    except:
                        pass
                out[k] = VerifyOutcome(VERIFY_OUTCOME_REFUSED, String(""), String(""), String(error))
    _ = len(later)  # read through later_at by the tasks
    _ = len(made)  # read through made_at by the tasks
    return out^


# ---- the report as a RESULT (read by mojolearn_result_get / _shape / _count / _name: no new reader)


def _text_field(var name: String, values: List[String]) -> ResultArray:
    """A TEXT field of `values` (each NUL-ended, back to back; core/result_store.mojo RESULT_DTYPE_TEXT)."""
    var data = List[UInt8]()
    for i in range(len(values)):  # small-loop(the report's rows: one value a lane)
        var raw = values[i].as_bytes()
        for b in range(len(raw)):  # small-loop(one value's bytes)
            data.append(raw[b])
        data.append(UInt8(0))
    return ResultArray(name^, RESULT_DTYPE_TEXT, 1, len(values), 0, data^)


def _int_field(var name: String, values: List[Int]) -> ResultArray:
    """An int64 vector field."""
    var data = List[UInt8](length=8 * len(values), fill=UInt8(0))
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(the report's rows)
        words[i] = Int64(values[i])
    return ResultArray(name^, MEMBER_I64, 1, len(values), 0, data^)


def verify_run_report(which: Int, flags: Int) raises -> Int:
    """`verify_outcomes` kept as a RESULT handle (core/result_store.mojo), one row per lane run, its fields:
      lane      TEXT   the lane's name (an estimator's class name, a function's path)
      kind      int64  VERIFY_KIND_*
      outcome   int64  VERIFY_OUTCOME_*
      digest    TEXT   the digest the lane got ("" none)
      expected  TEXT   the recorded reference ("" OWED; under a tamper with no reference, this run's untampered one)
      text      TEXT   the refusal's or the note's words ("" none)"""
    var outcomes = verify_outcomes(which, flags)
    var lanes = List[String]()
    var kinds = List[Int]()
    var codes = List[Int]()
    var digests = List[String]()
    var expected = List[String]()
    var texts = List[String]()
    var names = _lines(VERIFY_LANE_NAMES)
    for k in range(len(outcomes)):  # small-loop(the report's rows: one a lane)
        var lane = which if which != VERIFY_ALL else k
        lanes.append(names[lane].copy() if lane < len(names) else String(""))
        kinds.append(verify_lane_kind(lane))
        codes.append(outcomes[k].outcome)
        digests.append(outcomes[k].digest.copy())
        expected.append(outcomes[k].expected.copy())
        texts.append(outcomes[k].text.copy())
    var fields = List[ResultArray]()
    fields.append(_text_field(String("lane"), lanes))
    fields.append(_int_field(String("kind"), kinds))
    fields.append(_int_field(String("outcome"), codes))
    fields.append(_text_field(String("digest"), digests))
    fields.append(_text_field(String("expected"), expected))
    fields.append(_text_field(String("text"), texts))
    return result_mint(-1, fields^)


def verify_coverage_report() raises -> Int:
    """THE COVERAGE LISTING as a RESULT: one row per estimator and per function of the library's manifest, so missing
    coverage is visible and counted. Fields:
      name       TEXT   the estimator's class name or the function's path
      kind       int64  VERIFY_KIND_*
      lane       int64  1: the verify has a lane for it
      fixture    int64  1: it has a conformance fixture (an estimator) or a succeeding conformance case (a function)
      digest     int64  1: a digest of its fit or its outputs is defined (a served estimator; a function with outputs)
      reference  int64  1: a reference is recorded for its lane
      why        TEXT   why it has no lane ("" when it has one)
    Read from the generated table (tools/ops/gen_verify_table.py writes each row and its reason)."""
    var names = _lines(VERIFY_COVERAGE_NAMES)
    var whys = _lines(VERIFY_COVERAGE_WHY)
    var flags = VERIFY_COVERAGE_FLAGS.as_bytes()  # the static table's bytes (no temporary to outlive)
    var n = VERIFY_COVERAGE_COUNT
    if len(names) != n or len(whys) != n or len(flags) != 5 * n:
        raise Error("RuntimeError: " + _WORDS + "the coverage table is not " + String(n)
            + " rows: run python3 tools/ops/gen_verify_table.py")
    var kinds = List[Int]()
    var has_lane = List[Int]()
    var has_fixture = List[Int]()
    var has_digest = List[Int]()
    var has_reference = List[Int]()
    for k in range(n):  # small-loop(the manifest's estimators and functions, once per listing)
        kinds.append(Int(flags[5 * k]) - 48)
        has_lane.append(Int(flags[5 * k + 1]) - 48)
        has_fixture.append(Int(flags[5 * k + 2]) - 48)
        has_digest.append(Int(flags[5 * k + 3]) - 48)
        has_reference.append(Int(flags[5 * k + 4]) - 48)
    for k in range(n):  # small-loop(the listing's rows): "-" marks a row with a lane (no reason)
        if whys[k] == "-":
            whys[k] = String("")
    var fields = List[ResultArray]()
    fields.append(_text_field(String("name"), names))
    fields.append(_int_field(String("kind"), kinds))
    fields.append(_int_field(String("lane"), has_lane))
    fields.append(_int_field(String("fixture"), has_fixture))
    fields.append(_int_field(String("digest"), has_digest))
    fields.append(_int_field(String("reference"), has_reference))
    fields.append(_text_field(String("why"), whys))
    return result_mint(-1, fields^)
