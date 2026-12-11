# SPDX-License-Identifier: Apache-2.0
"""THE FAMILY THREAD CASE WITH THE CASE'S OWN INPUTS (lane lock-audit-b, 2026-12-10): checks/native_tests/
lock_device_threads.mojo's case for the converted kinds whose inputs that harness does not build (a square positive
definite A, a series x observations y with no X, durations with no X, an X-less ask with option words). Suite module
(no `main`; AGENTS.md part 6): each `lock_device_*_check.mojo` that needs it builds an `ExplicitCase` and calls
`lock_device_explicit_case`.

What one case does (the harness's rule, unchanged): each of the two seeds' inputs is made, fitted, asked (when the
case asks: its X, its option words, a float32 dst of the case's shape) and freed ONCE on the calling thread first (the
single-thread reference: the dst words and the fitted model's model_sha256); then 8 units run across the host cores at
once (`check_cases`), unit u on seed u % 2, each on its OWN state, and every unit's dst words and digest must equal its
seed's reference bit for bit; the kind must carry MEMBER_GIL_FREE (its C calls take no process lock). The member calls
are the core bodies the C entries run (core/member_state_ops.mojo, core/member_abi.mojo `member_call`), minus the C
root's lock wrapper. The units only READ the case's input words (a member copies what it keeps: the fit's lifetime
rule), so the two seeds' inputs are shared by the units of that seed."""
from std.atomic import Atomic, Ordering
from checks.native_tests.testsuite_cases import check_cases, require
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_GIL_FREE, MEMBER_FIT_OPTIONS, member_call
from core.member_schema import schema_find
from core.member_schema_types import SchemaValue
from core.member_state_ops import member_state_new_named, member_state_free, member_state_fit
from core.member_state_table import member_state_find
from core.model_sha256 import model_sha256_hex
from checks.native_tests.lock_device_threads import LockDeviceCase

comptime _UNITS = 8


struct ExplicitInputs(Copyable, Movable):
    """One seed's inputs: the fit's X and y (float32, row-major; 0 rows: not given), the ask's X (0 rows: none) and
    option words (empty: none; else MEMBER_FIT_OPTIONS with these words), and the dst's rows (its columns are the
    case's `dst_cols`)."""
    var fit_x: List[Float32]
    var fit_x_rows: Int
    var fit_x_cols: Int
    var fit_y: List[Float32]
    var fit_y_rows: Int
    var fit_y_cols: Int
    var ask_x: List[Float32]
    var ask_x_rows: Int
    var ask_x_cols: Int
    var ask_options: List[Float64]
    var dst_rows: Int

    def __init__(out self):
        self.fit_x = List[Float32]()
        self.fit_x_rows = 0
        self.fit_x_cols = 0
        self.fit_y = List[Float32]()
        self.fit_y_rows = 0
        self.fit_y_cols = 0
        self.ask_x = List[Float32]()
        self.ask_x_rows = 0
        self.ask_x_cols = 0
        self.ask_options = List[Float64]()
        self.dst_rows = 0


struct ExplicitCase(Copyable, Movable):
    """The estimator, its keywords, the ask (`operation`: a MEMBER_OP_* code, or LOCK_DEVICE_FIT_ONLY: the digest is
    the comparison) and the dst's columns (`base`, lock_device_threads.mojo's case: its y kind, features, horizon and
    fit flag are not read here), and the two seeds' inputs."""
    var base: LockDeviceCase
    var inputs: List[ExplicitInputs]

    def __init__(out self, var base: LockDeviceCase, var seed0: ExplicitInputs, var seed1: ExplicitInputs):
        self.base = base^
        self.inputs = List[ExplicitInputs]()
        self.inputs.append(seed0^)
        self.inputs.append(seed1^)


def _matrix(words: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    if rows <= 0 or cols <= 0:
        return MemberMatrix()
    return MemberMatrix(Int(words.unsafe_ptr()), rows, cols, MEMBER_F32)


struct _ExplicitAnswer(Movable):
    var words: List[Float32]
    var digest: String

    def __init__(out self, var words: List[Float32], var digest: String):
        self.words = words^
        self.digest = digest^


def _explicit_once(scenario: ExplicitCase, seed: Int) raises -> _ExplicitAnswer:
    """Make, fit, ask (when the case asks) and free one state of `case` on seed `seed`'s inputs; the dst words and the
    fitted model's model_sha256."""
    ref inp = scenario.inputs[seed]
    var handle = member_state_new_named(schema_find(scenario.base.name), scenario.base.keys, scenario.base.values)
    var family = member_state_find(handle)[].family
    var rows = inp.dst_rows
    var cols = scenario.base.dst_cols
    var dst = List[Float32](length=max(rows * cols, 1), fill=Float32(-7.0))
    var digest = String("")
    try:
        var entry = member_state_find(handle)
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = _matrix(inp.fit_x, inp.fit_x_rows, inp.fit_x_cols)
        call.y = _matrix(inp.fit_y, inp.fit_y_rows, inp.fit_y_cols)
        call.weights = MemberMatrix()
        call.classes = 0
        call.flags = 0
        call.fit_output = 0
        member_state_fit(entry, call, 0, inp.fit_x_rows, inp.fit_x_cols, List[String](), List[SchemaValue]())
        entry = member_state_find(handle)
        if scenario.base.operation >= 0:
            var ask = MemberCall(entry[].plan.route, entry[].state)
            ask.x = _matrix(inp.ask_x, inp.ask_x_rows, inp.ask_x_cols)
            ask.dst = MemberMatrix(Int(dst.unsafe_ptr()), rows, cols, MEMBER_F32)
            if len(inp.ask_options) > 0:
                ask.flags = MEMBER_FIT_OPTIONS
                ask.params = Int(inp.ask_options.unsafe_ptr())
                ask.param_count = len(inp.ask_options)
            _ = member_call(entry[].plan.member, scenario.base.operation, ask)
        digest = model_sha256_hex(entry[].plan, entry[].record, entry[].state)
    except error:
        member_state_free(family, handle)
        raise error^
    member_state_free(family, handle)
    return _ExplicitAnswer(dst^, digest^)


def _same(a: List[Float32], b: List[Float32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop: the answer's words (a few hundred at most)
        if a[i].to_bits() != b[i].to_bits():
            return False
    return True


def lock_device_explicit_case(scenario: ExplicitCase) raises:
    """The family thread case (module note): 8 units on two seeds across the host cores, each equal to its seed's
    single-thread reference, words and digest; the kind carries MEMBER_GIL_FREE."""
    var reference = List[_ExplicitAnswer]()
    for seed in range(2):  # driver-loop: the two single-thread references
        reference.append(_explicit_once(scenario, seed))
    var probe = member_state_new_named(schema_find(scenario.base.name), scenario.base.keys, scenario.base.values)
    var probe_family = member_state_find(probe)[].family
    var entry_mask_free = (member_state_find(probe)[].record.mask & MEMBER_GIL_FREE) != 0
    member_state_free(probe_family, probe)
    require(entry_mask_free, scenario.base.name + ": the kind carries MEMBER_GIL_FREE (its C calls take no process lock)")
    var refs = Int(UnsafePointer(to=reference))
    var case_at = Int(UnsafePointer(to=scenario))
    var bad = List[Int64](length=1, fill=Int64(0))
    var bad_at = Int(bad.unsafe_ptr())

    def body(unit: Int) raises {imm refs, imm case_at, imm bad_at}:
        var mine = _explicit_once(UnsafePointer[ExplicitCase, MutAnyOrigin](unsafe_from_address=case_at)[], unit % 2)
        ref want = UnsafePointer[List[_ExplicitAnswer], MutAnyOrigin](unsafe_from_address=refs)[][unit % 2]
        if not _same(mine.words, want.words) or mine.digest != want.digest:
            _ = Atomic[Int64].fetch_add(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=bad_at), Int64(1))
            raise Error("unit " + String(unit) + " (seed " + String(unit % 2) + ") differs from the single-thread run")

    check_cases(scenario.base.name + " threads", _UNITS, body)
    require(Atomic.load[ordering=Ordering.ACQUIRE](MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=bad_at)) == 0,
            scenario.base.name + ": a concurrent unit differed")
    _ = len(reference)
    _ = len(bad)
    _ = scenario.base.name


def lcg_words(seed: Int, count: Int, low: Float32, span: Float32) -> List[Float32]:
    """`count` float32 words in [low, low + span) from the harness's fixed linear congruential generator."""
    var values = List[Float32](length=count, fill=Float32(0.0))
    var s = UInt64(seed * 7919 + 17)
    for i in range(count):  # small-loop: the fixed test words (a few hundred at most)
        s = s * 6364136223846793005 + 1442695040888963407
        values[i] = low + span * Float32(Float64(Int(s >> 40)) / 16777216.0)
    return values^
