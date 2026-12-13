# SPDX-License-Identifier: Apache-2.0
"""THE FAMILY THREAD CASE, LINKED (lane w40-heavy-import, 2026-12-12; helper module, no `main`). Was
checks/native_tests/lock_device_threads.mojo and checks/native_tests/lock_device_explicit.mojo (lanes lock-device
2026-12-09 and lock-audit-b 2026-12-10), which drove the core's member code in place (core/member_state_ops.mojo
`member_state_new_named` / `member_state_fit`, core/member_abi.mojo `member_call`): every lock_device_*_check program
compiled the whole member route (core/member_route_resolve.mojo `member_route`, every family's entry) and took about
50 minutes and 20 to 22 GB to compile alone (job 0101, native/logs/testsuite-units*-cpu.txt). Here the same case runs
through the built C library's entries, reached by the Mojo adapter (mojo_api/member.mojo `Member`), as every language
calls them: the program LINKS the library (src/mojo_api/LINKING.md) and compiles nothing of core/, capi/ or a family.
The two harnesses' bodies are one here (`_run_once`): a family case builds its two seeds' inputs (`_family_inputs`),
an explicit case brings its own.

A family whose kinds carry MOJOLEARN_GIL_FREE takes no process lock at its member calls (capi/mojolearn_core.h
THREADS: the entries take the process lock only for a kind without it), so two states of it must run at once and
give what one thread gives. What one case does: each of two seeds' inputs is made, fitted, asked (PREDICT, TRANSFORM
or SCORE_SAMPLES into a dst the case sizes; with keywords by name when the case gives them: a forecaster's
predict(h)) and freed ONCE on the calling thread first (the single-thread reference: the dst words and the fitted
state's blob, mojolearn_state_save, whose inner bytes are the state's hand-over bytes the in-place harness hashed);
the reference must have written its dst and given a blob; then 8 units run at once, each on its own pthread
(testsuite_base.mojo `check_cases_threads`), unit u on seed u % 2, each on its OWN state (one state, one thread stays
the caller's rule), and every unit's dst words and blob bytes must equal its seed's reference bit for bit; the kind
must carry MOJOLEARN_GIL_FREE (mojolearn_member_capabilities' mask). A kind that is not fitted (`fit = False`: an
imported model made from its text) asks without a fit and compares the answer only; `features` sets the input's
columns for a kind that reads a fixed count; an `operation` below 0 (LOCK_DEVICE_FIT_ONLY) asks nothing after the
fit and compares the fitted state's blob only (a kind whose labels or embedding are fitted attributes: DBSCAN, TSNE).
The units only READ the case's input words (a member copies what it keeps: the fit's lifetime rule), so a seed's
inputs are shared by its units.

What changed against the in-place form (said, not hidden): the units now run the C entries' own lock wrappers, which
take no process lock for a GIL-free kind's member calls (the property the in-place form proved without them) and the
per-state lock of its own state; a construction by name goes through the entry as every caller's does. The digest is
the blob's bytes compared whole (was their SHA-256: the same comparison, no hash module in a linked program).

Fault arm (by hand, unchanged): give a family registry's step back early (core/registry_lock.mojo `RegistryHold.give`
before the Dict insert in x_ann/resident.mojo or ivf/resident.mojo, or drop a store's `shared_slot_lock`), BUILD THE
LIBRARY with it (tools/ops/capi_build.sh: a linked check runs the library it links), and units on one device race: a
wrong answer, a refused handle or a crash.

THE ROOT-0 CASE (lane pin-rest: units bound to plan roots in the device-work table) stays in place in
checks/native_tests/lock_device_threads.mojo: the binding is the in-process table's (`device_work_plan_bind`), which
no C entry offers."""
from std.atomic import Atomic, Ordering
from checks.native_tests.testsuite_base import check_cases_threads, require
from mojo_api.member import Member
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_I32, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, CAPI_GIL_FREE,
    mojolearn_member_capabilities,
)
from mojo_api.capi_pack import capi_check

comptime LOCK_DEVICE_ROWS = 40
comptime LOCK_DEVICE_FEATURES = 3
comptime _UNITS = 8
#: a case's `operation` when nothing is asked after the fit (the blob is the comparison)
comptime LOCK_DEVICE_FIT_ONLY = -1

#: what a family case's y is: none (a clusterer, an embedding), a float target, or class codes 0..2 (int32)
comptime Y_NONE = 0
comptime Y_TARGET = 1
comptime Y_CLASSES = 2


struct LockDeviceCase(Copyable, Movable):
    """One family's case: the estimator's public name, its construction keywords, the operation asked after the fit
    (a MEMBER_OP_* code, or LOCK_DEVICE_FIT_ONLY), the dst's columns and dtype (MEMBER_F32 or MEMBER_I32) and the y
    kind (a family case's inputs; an explicit case brings its own)."""
    var name: String
    var keys: List[String]
    var values: List[SchemaValue]
    var operation: Int
    var dst_cols: Int
    var dst_dtype: Int
    var y_kind: Int
    #: the input's columns (LOCK_DEVICE_FEATURES unless the case sets it: an imported model reads its own count)
    var features: Int
    #: False: the kind is not fitted (an imported model: made from its text, then asked)
    var fit: Bool

    def __init__(out self, var name: String, operation: Int, dst_cols: Int, dst_dtype: Int, y_kind: Int):
        self.name = name^
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.operation = operation
        self.dst_cols = dst_cols
        self.dst_dtype = dst_dtype
        self.y_kind = y_kind
        self.features = LOCK_DEVICE_FEATURES
        self.fit = True

    def int_param(mut self, var key: String, value: Int):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String("")))

    def float_param(mut self, var key: String, value: Float64):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, value, String("")))

    def text_param(mut self, var key: String, value: String):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.copy()))


struct ExplicitInputs(Copyable, Movable):
    """One seed's inputs: the fit's X and float32 y (row-major; 0 rows: not given) or its int32 class codes with their
    count (`fit_codes`, `classes`: a classifier's y), the ask's X (0 rows: none) and keywords by name (empty: none),
    and the dst's rows (its columns are the case's `dst_cols`)."""
    var fit_x: List[Float32]
    var fit_x_rows: Int
    var fit_x_cols: Int
    var fit_y: List[Float32]
    var fit_y_rows: Int
    var fit_y_cols: Int
    var fit_codes: List[Int32]
    var classes: Int
    var ask_x: List[Float32]
    var ask_x_rows: Int
    var ask_x_cols: Int
    var ask_keys: List[String]
    var ask_values: List[SchemaValue]
    var dst_rows: Int

    def __init__(out self):
        self.fit_x = List[Float32]()
        self.fit_x_rows = 0
        self.fit_x_cols = 0
        self.fit_y = List[Float32]()
        self.fit_y_rows = 0
        self.fit_y_cols = 0
        self.fit_codes = List[Int32]()
        self.classes = 0
        self.ask_x = List[Float32]()
        self.ask_x_rows = 0
        self.ask_x_cols = 0
        self.ask_keys = List[String]()
        self.ask_values = List[SchemaValue]()
        self.dst_rows = 0

    def int_option(mut self, var key: String, value: Int):
        """One keyword of the ask, by name (a forecaster's predict(h), ARIMA's start / end)."""
        self.ask_keys.append(key^)
        self.ask_values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String("")))


struct ExplicitCase(Copyable, Movable):
    """The estimator, its keywords, the ask and the dst's columns (`base`: its y kind and features are not read here)
    and the two seeds' inputs."""
    var base: LockDeviceCase
    var inputs: List[ExplicitInputs]

    def __init__(out self, var base: LockDeviceCase, var seed0: ExplicitInputs, var seed1: ExplicitInputs):
        self.base = base^
        self.inputs = List[ExplicitInputs]()
        self.inputs.append(seed0^)
        self.inputs.append(seed1^)


def lcg_words(seed: Int, count: Int, low: Float32, span: Float32) -> List[Float32]:
    """`count` float32 words in [low, low + span) from the harness's fixed linear congruential generator."""
    var values = List[Float32](length=count, fill=Float32(0.0))
    var s = UInt64(seed * 7919 + 17)
    for i in range(count):  # small-loop: the fixed test words (a few hundred at most)
        s = s * 6364136223846793005 + 1442695040888963407
        values[i] = low + span * Float32(Float64(Int(s >> 40)) / 16777216.0)
    return values^


def _rows(seed: Int, features: Int) -> List[Float32]:
    """LOCK_DEVICE_ROWS x `features` float32 rows in [0, 4) from the same generator, in three loose groups (so a
    clusterer and a classifier both have something to find)."""
    var n = LOCK_DEVICE_ROWS * features
    var values = List[Float32](length=n, fill=Float32(0.0))
    var s = UInt64(seed * 7919 + 17)
    for i in range(n):  # small-loop: the fixed test rows (at most a few hundred words)
        s = s * 6364136223846793005 + 1442695040888963407
        var group = Float32((i // features) % 3)
        values[i] = group + Float32(Float64(Int(s >> 40)) / 16777216.0)
    return values^


def _family_inputs(scenario: LockDeviceCase, seed: Int) -> ExplicitInputs:
    """A family case's inputs for seed `seed`: X = `_rows`, y by the case's y kind (float targets 2 x0 - x1 + 0.5, or
    class codes r % 3 as int32 with 3 classes: GaussianNB, LinearDiscriminantAnalysis and NearestCentroid read y as
    codes), the ask over the same rows into a LOCK_DEVICE_ROWS-row dst."""
    var features = scenario.features
    var inp = ExplicitInputs()
    inp.fit_x = _rows(seed, features)
    inp.fit_x_rows = LOCK_DEVICE_ROWS
    inp.fit_x_cols = features
    if scenario.y_kind == Y_TARGET:
        var y = List[Float32](length=LOCK_DEVICE_ROWS, fill=Float32(0.0))
        for r in range(LOCK_DEVICE_ROWS):  # small-loop: the fixed test targets (40 words)
            if features >= 2:
                y[r] = inp.fit_x[r * features] * Float32(2.0) - inp.fit_x[r * features + 1] + Float32(0.5)
            else:
                y[r] = inp.fit_x[r * features] * Float32(2.0) + Float32(0.5)
        inp.fit_y = y^
        inp.fit_y_rows = LOCK_DEVICE_ROWS
        inp.fit_y_cols = 1
    elif scenario.y_kind == Y_CLASSES:
        var codes = List[Int32](length=LOCK_DEVICE_ROWS, fill=Int32(0))
        for r in range(LOCK_DEVICE_ROWS):  # small-loop: the fixed test codes (40 words)
            codes[r] = Int32(r % 3)
        inp.fit_codes = codes^
        inp.classes = 3
    inp.ask_x = inp.fit_x.copy()
    inp.ask_x_rows = LOCK_DEVICE_ROWS
    inp.ask_x_cols = features
    inp.dst_rows = LOCK_DEVICE_ROWS
    return inp^


def _view(words: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    if rows <= 0 or cols <= 0:
        return MemberMatrix()
    return MemberMatrix(Int(words.unsafe_ptr()), rows, cols, MEMBER_F32)


def lock_same_words(a: List[Float32], b: List[Float32]) -> Bool:
    """The two answers' words are equal bit for bit."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop: the answer's words (a few hundred at most)
        if a[i].to_bits() != b[i].to_bits():
            return False
    return True


def _same_bytes(a: List[UInt8], b: List[UInt8]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop: one small fitted state's blob
        if a[i] != b[i]:
            return False
    return True


struct _Answer(Movable):
    var words: List[Float32]
    var blob: List[UInt8]

    def __init__(out self, var words: List[Float32], var blob: List[UInt8]):
        self.words = words^
        self.blob = blob^


def _run_once(scenario: ExplicitCase, seed: Int) raises -> _Answer:
    """Make, fit (unless the kind is not fitted), ask (when the case asks) and free one state of the case on seed
    `seed`'s inputs; its dst words (int32 answers as floats) and the fitted state's blob (empty when not fitted)."""
    ref inp = scenario.inputs[seed]
    ref base = scenario.base
    var rows = inp.dst_rows
    var cols = base.dst_cols
    var n = max(rows * cols, 1)
    var dst32 = List[Float32](length=n, fill=Float32(-7.0))
    var dsti = List[Int32](length=n, fill=Int32(-7))
    var blob = List[UInt8]()
    var member = Member(base.name, base.keys.copy(), base.values.copy())
    if base.fit:
        var y = _view(inp.fit_y, inp.fit_y_rows, inp.fit_y_cols)
        if len(inp.fit_codes) > 0:
            y = MemberMatrix(Int(inp.fit_codes.unsafe_ptr()), len(inp.fit_codes), 1, MEMBER_I32)
        member.fit(_view(inp.fit_x, inp.fit_x_rows, inp.fit_x_cols), y, MemberMatrix(), inp.classes)
    if base.operation >= 0:
        var dst = MemberMatrix(Int(dst32.unsafe_ptr()), rows, cols, MEMBER_F32)
        if base.dst_dtype == MEMBER_I32:
            dst = MemberMatrix(Int(dsti.unsafe_ptr()), rows, cols, MEMBER_I32)
        var ask_x = _view(inp.ask_x, inp.ask_x_rows, inp.ask_x_cols)
        if len(inp.ask_keys) > 0:
            _ = member.call_named(base.operation, -1, ask_x, MemberMatrix(), MemberMatrix(), inp.ask_keys,
                                  inp.ask_values, dst, MemberMatrix())
        else:
            _ = member.apply(base.operation, ask_x, dst)
    if base.fit:
        # an imported model's state is its text (the same for every unit): only the answer is compared
        blob = member.state_save()
    _ = member.handle  # the state is freed here (its Member's last use), after every call above
    _ = len(dst32)  # the dst words were written through their addresses (AGENTS.md part 6)
    _ = len(dsti)
    if base.dst_dtype == MEMBER_I32:
        for i in range(n):  # small-loop: the answer's words (a few hundred at most)
            dst32[i] = Float32(dsti[i])
    return _Answer(dst32^, blob^)


def _gil_free(base: LockDeviceCase) raises -> Bool:
    """The kind's MOJOLEARN_GIL_FREE bit: one state made by name and its mask read (mojolearn_member_capabilities)."""
    var probe = Member(base.name, base.keys.copy(), base.values.copy())
    var mask = List[Int64](length=1, fill=Int64(0))
    capi_check(mojolearn_member_capabilities(probe.state_family, probe.handle, Int(mask.unsafe_ptr()), 0, 0))
    _ = probe.handle
    return (Int(mask[0]) & CAPI_GIL_FREE) != 0


def _thread_unit(unit: Int, context: Int) raises:
    """One unit of the thread case, a file-scope `ThreadBody` (checks/native_tests/testsuite_base.mojo: a thread's
    entry cannot be generic over a closure type). `context`: the address of three words, the references' list, the
    case and the differing-unit counter."""
    var words = UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=context)
    var refs = words[unsafe_offset=0]
    var case_at = words[unsafe_offset=1]
    var bad_at = words[unsafe_offset=2]
    var mine = _run_once(UnsafePointer[ExplicitCase, MutAnyOrigin](unsafe_from_address=case_at)[], unit % 2)
    ref want = UnsafePointer[List[_Answer], MutAnyOrigin](unsafe_from_address=refs)[][unit % 2]
    if not lock_same_words(mine.words, want.words) or not _same_bytes(mine.blob, want.blob):
        _ = Atomic[Int64].fetch_add(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=bad_at), Int64(1))
        raise Error("unit " + String(unit) + " (seed " + String(unit % 2) + ") differs from the single-thread run")


def lock_device_explicit_case(scenario: ExplicitCase) raises:
    """The family thread case (module note) over the case's own inputs: 8 units on two seeds at once, each equal to its
    seed's single-thread reference, words and blob; the kind carries MOJOLEARN_GIL_FREE."""
    ref base = scenario.base
    var reference = List[_Answer]()
    for seed in range(2):  # driver-loop: the two single-thread references
        reference.append(_run_once(scenario, seed))
        # lock-audit (2026-12-10): a reference that asked nothing real would make every unit "equal" to it: an ask
        # must have written its dst (the -7 fill gone somewhere), a fit must have given a blob
        if base.operation >= 0:
            var wrote = False
            for i in range(len(reference[seed].words)):  # small-loop: the answer's words (a few hundred at most)
                if reference[seed].words[i] != Float32(-7.0):
                    wrote = True
            require(wrote, base.name + ": the single-thread ask wrote its dst (seed " + String(seed) + ")")
        if base.fit:
            require(len(reference[seed].blob) > 0,
                    base.name + ": the single-thread fit gave a state blob (seed " + String(seed) + ")")
    require(_gil_free(base), base.name + ": the kind carries MOJOLEARN_GIL_FREE (its C calls take no process lock)")
    var refs = Int(UnsafePointer(to=reference))
    var case_at = Int(UnsafePointer(to=scenario))
    var bad = List[Int64](length=1, fill=Int64(0))
    var bad_at = Int(bad.unsafe_ptr())

    # the thread body's three words (refs, the case, the differing-unit counter), read by `_thread_unit` through
    # their address until check_cases_threads returns
    var words = List[Int](length=3, fill=0)
    words[0] = refs
    words[1] = case_at
    words[2] = bad_at
    check_cases_threads(base.name + " threads", _UNITS, _thread_unit, Int(words.unsafe_ptr()))
    _ = len(words)
    require(Atomic.load[ordering=Ordering.ACQUIRE](MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=bad_at)) == 0,
            base.name + ": a concurrent unit differed")
    _ = len(reference)
    _ = len(bad)
    _ = len(scenario.inputs)


def lock_device_family_case(scenario: LockDeviceCase) raises:
    """The family thread case over the harness's own inputs (`_family_inputs`: 40 rows of `features` float32 columns
    in [0, 4), y by the case's y kind)."""
    var seed0 = _family_inputs(scenario, 0)
    var seed1 = _family_inputs(scenario, 1)
    lock_device_explicit_case(ExplicitCase(scenario.copy(), seed0^, seed1^))
