# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FAMILY THREAD CASE IN PLACE, FOR THE ROOT-0 CASE ONLY (lane lock-device, 2026-12-09): a family whose kinds carry
MEMBER_GIL_FREE takes no process lock at its C calls (core/process_lock.mojo), so two states of it must run at once and
give what one thread gives. Suite module (no `main`; AGENTS.md part 6).

Lane w40-heavy-import (2026-12-12): every family case (lock_device_*_check.mojo) now runs LINKED, through
tests/native/lock_device_threads.mojo over the built C library: driving the member code in place made each such program
compile the whole member route (about 50 minutes and 21 GB alone, job 0101). Only lock_device_root0_check.mojo calls
this module: its units bind plan roots in the in-process device-work table (`lock_roots`, `device_work_plan_bind`),
which no C entry offers. checks/native_tests/lock_device_explicit.mojo (the explicit-input case) went with the family
cases (its one body is the linked harness's).

What one case does: two seeds' inputs (light: 40 rows, 3 features); each seed is made, fitted, asked (PREDICT or
TRANSFORM into a dst the case sizes) and freed ONCE on the calling thread first (the single-thread reference: the dst
words and the fitted state's hand-over digest); then 8 units run across the host cores at once (`check_cases`), unit u on
seed u % 2, each on its OWN state (one state, one thread stays the caller's rule), and every unit's dst words and
digest must equal its seed's reference bit for bit. The member calls go through the same core bodies the C entries run
(core/member_state_ops.mojo `member_state_new_named` / `member_state_fit`, core/member_abi.mojo `member_call`), minus the
C root's lock wrapper: the check proves the family's own shared state is safe with no process lock at all. A case of a
kind that is not fitted (`fit = False`: an imported model, made from its text) asks without a fit and compares the
answer only; `features` sets the input's columns for a kind that reads a fixed count; an `operation` below 0
(LOCK_DEVICE_FIT_ONLY) asks nothing after the fit and compares the fitted model's digest only (a kind whose labels
or embedding are fitted attributes: DBSCAN, TSNE).

Fault arm: give a family registry's step back early (core/registry_lock.mojo `RegistryHold.give` before the Dict
insert in x_ann/resident.mojo or ivf/resident.mojo, or drop a store's `shared_slot_lock`), and units on one device race:
a wrong digest, a refused handle or a crash."""
from std.atomic import Atomic, Ordering
from checks.native_tests.testsuite_cases import check_cases, require
from core.abi.abi_core import MemberCall, MemberMatrix, MEMBER_GIL_FREE, member_call
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_schema import schema_find
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT
from core.member_state_ops import member_state_new_named, member_state_free, member_state_fit
from core.member_state_table import member_state_find, MemberStatePtr
from core.member_meta_archive import meta_handover_bytes
from core.sha256 import sha256_hex
from core.device_work_lock import device_work_plan_bind, device_work_plan_unbind

comptime LOCK_DEVICE_ROWS = 40
comptime LOCK_DEVICE_FEATURES = 3
comptime _UNITS = 8
#: a case's `operation` when nothing is asked after the fit (the digest is the comparison)
comptime LOCK_DEVICE_FIT_ONLY = -1

#: what the case's y is: none (a clusterer, an embedding), a float target, or class codes 0..2 as floats
comptime Y_NONE = 0
comptime Y_TARGET = 1
comptime Y_CLASSES = 2


struct LockDeviceCase(Copyable, Movable):
    """One family's case: the estimator's public name, its construction keywords, the operation asked after the fit
    (a MEMBER_OP_* code), the dst's columns and dtype (MEMBER_F32 or MEMBER_I32) and the y kind."""
    var name: String
    var keys: List[String]
    var values: List[SchemaValue]
    var operation: Int
    var dst_cols: Int
    var dst_dtype: Int
    var y_kind: Int
    #: the input's columns (LOCK_DEVICE_FEATURES unless the case sets it: an imported model reads its own count)
    var features: Int
    #: False: the kind is not fitted (an imported model: made from its text, then asked); the case's two seeds then
    #: differ in the rows asked, not in a fit
    var fit: Bool
    # (lane nf-rest, 2026-12-12) the forecast form (`horizon`: y 40 x 1, read series-major by
    # every forecaster made by name as 40 series of one observation, and an ask with no option words) is gone; the
    # forecasters run the explicit case (y 1 x 40, predict(h)), now tests/native/lock_device_threads.mojo
    # `lock_device_explicit_case`, as the forecast_x kinds already did
    #: > 1 (lane pin-rest, THE ROOT-0 CASE): unit u binds plan root u % lock_roots in the device-work table
    #: (core/device_work_lock.mojo `device_work_plan_bind`, the lock's view of a multi-GPU driver's thread; no
    #: device plan, so every context stays where it is). Only for a family whose contexts are fixed at device 0:
    #: its units then hold device 0's record whatever root they bound, or race on device 0's context.
    var lock_roots: Int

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
        self.lock_roots = 1

    def int_param(mut self, var key: String, value: Int):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String("")))

    def float_param(mut self, var key: String, value: Float64):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, value, String("")))

    def text_param(mut self, var key: String, value: String):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.copy()))


def _rows(seed: Int, features: Int) -> List[Float32]:
    """LOCK_DEVICE_ROWS x `features` float32 rows in [0, 4) from a fixed linear congruential generator, in three loose
    groups (so a clusterer and a classifier both have something to find)."""
    var n = LOCK_DEVICE_ROWS * features
    var values = List[Float32](length=n, fill=Float32(0.0))
    var s = UInt64(seed * 7919 + 17)
    for i in range(n):  # small-loop: the fixed test rows (at most a few hundred words)
        s = s * 6364136223846793005 + 1442695040888963407
        var group = Float32((i // features) % 3)
        values[i] = group + Float32(Float64(Int(s >> 40)) / 16777216.0)
    return values^


def _y(x: List[Float32], features: Int) -> List[Float32]:
    """The float targets of a Y_TARGET case (a Y_CLASSES case reads `_codes`)."""
    var y = List[Float32](length=LOCK_DEVICE_ROWS, fill=Float32(0.0))
    for r in range(LOCK_DEVICE_ROWS):  # small-loop: the fixed test targets (40 words)
        if features >= 2:
            y[r] = x[r * features] * Float32(2.0) - x[r * features + 1] + Float32(0.5)
        else:
            y[r] = x[r * features] * Float32(2.0) + Float32(0.5)
    return y^


def _codes() -> List[Int32]:
    """The class codes 0..2 of a Y_CLASSES case as int32 (lane nf-rest, 2026-12-12: GaussianNB,
    LinearDiscriminantAnalysis and NearestCentroid read y as an int32 / int64 column of class codes; was the codes as
    float32 words, refused in words)."""
    var codes = List[Int32](length=LOCK_DEVICE_ROWS, fill=Int32(0))
    for r in range(LOCK_DEVICE_ROWS):  # small-loop: the fixed test codes (40 words)
        codes[r] = Int32(r % 3)
    return codes^


def lock_state_digest(entry: MemberStatePtr) raises -> String:
    """The fitted state's digest the thread cases compare: the SHA-256 of its hand-over bytes
    (core/member_meta_archive.mojo `meta_handover_bytes`: the class's model file, else the "mojolearn-meta-1" walk of
    the state). Lane nf-rest, 2026-12-12: was model_sha256, which every class whose Python `save` refuses (NMF,
    MLPRegressor, the forecasters, the scalers but two, ...) refuses too, so its case never reached its threads."""
    return sha256_hex(meta_handover_bytes(entry[].plan, entry[].record, entry[].state))


def lock_same_words(a: List[Float32], b: List[Float32]) -> Bool:
    """The two answers' words are equal bit for bit."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop: the answer's words (a few hundred at most)
        if a[i].to_bits() != b[i].to_bits():
            return False
    return True


struct _Answer(Movable):
    var words: List[Float32]
    var digest: String

    def __init__(out self, var words: List[Float32], var digest: String):
        self.words = words^
        self.digest = digest^


def _run_once(scenario: LockDeviceCase, seed: Int) raises -> _Answer:
    """Make, fit, ask and free one state of `case` on seed `seed`'s inputs; its dst words (int32 answers as floats) and
    the fitted state's digest (`lock_state_digest`)."""
    var features = scenario.features
    var x = _rows(seed, features)
    var y = _y(x, features)
    var codes = _codes()
    var handle = member_state_new_named(schema_find(scenario.name), scenario.keys, scenario.values)
    var family = member_state_find(handle)[].family
    var n = LOCK_DEVICE_ROWS
    var cols = scenario.dst_cols
    var dst32 = List[Float32](length=n * cols, fill=Float32(-7.0))
    var dsti = List[Int32](length=n * cols, fill=Int32(-7))
    var digest = String("")
    try:
        var entry = member_state_find(handle)
        if scenario.fit:
            var call = MemberCall(entry[].plan.route, entry[].state)
            call.x = MemberMatrix(Int(x.unsafe_ptr()), n, features, MEMBER_F32)
            if scenario.y_kind == Y_CLASSES:
                call.y = MemberMatrix(Int(codes.unsafe_ptr()), n, 1, MEMBER_I32)
            elif scenario.y_kind == Y_TARGET:
                call.y = MemberMatrix(Int(y.unsafe_ptr()), n, 1, MEMBER_F32)
            else:
                call.y = MemberMatrix()
            call.weights = MemberMatrix()
            call.classes = 3 if scenario.y_kind == Y_CLASSES else 0
            call.flags = 0
            call.fit_output = 0
            member_state_fit(entry, call, 0, n, features, List[String](), List[SchemaValue]())
            entry = member_state_find(handle)
        var ask = MemberCall(entry[].plan.route, entry[].state)
        ask.x = MemberMatrix(Int(x.unsafe_ptr()), n, features, MEMBER_F32)
        if scenario.dst_dtype == MEMBER_I32:
            ask.dst = MemberMatrix(Int(dsti.unsafe_ptr()), n, cols, MEMBER_I32)
        else:
            ask.dst = MemberMatrix(Int(dst32.unsafe_ptr()), n, cols, MEMBER_F32)
        if scenario.operation >= 0:
            _ = member_call(entry[].plan.member, scenario.operation, ask)
        if scenario.fit:
            # an imported model's bytes are its text (the same for every unit): only the answer is compared
            digest = lock_state_digest(entry)
    except error:
        member_state_free(family, handle)
        raise error^
    member_state_free(family, handle)
    _ = len(x)  # the fit's and the ask's words stay alive past the member calls
    _ = len(y)
    _ = len(codes)
    if scenario.dst_dtype == MEMBER_I32:
        for i in range(n * cols):  # small-loop: the answer's words (a few hundred at most)
            dst32[i] = Float32(dsti[i])
    return _Answer(dst32^, digest^)


def _run_bound(scenario: LockDeviceCase, unit: Int) raises -> _Answer:
    """`_run_once` for unit `unit` (seed unit % 2), with plan root unit % lock_roots bound in the device-work table
    for its length when the case asks for it (THE ROOT-0 CASE, field note)."""
    if scenario.lock_roots <= 1:
        return _run_once(scenario, unit % 2)
    device_work_plan_bind(unit % scenario.lock_roots)
    try:
        var answer = _run_once(scenario, unit % 2)
        device_work_plan_unbind()
        return answer^
    except error:
        device_work_plan_unbind()
        raise error^


def lock_device_family_case(scenario: LockDeviceCase) raises:
    """The family thread case (module note): 8 units on two seeds across the host cores, each equal to its seed's
    single-thread reference, words and digest; the kind carries MEMBER_GIL_FREE (so its C calls take no process lock)."""
    var reference = List[_Answer]()
    for seed in range(2):  # driver-loop: the two single-thread references
        reference.append(_run_once(scenario, seed))
        # lock-audit (2026-12-10): a reference that asked nothing real would make every unit "equal" to it: an ask
        # must have written its dst (the -7 fill gone somewhere), a fit must have given a digest.
        if scenario.operation >= 0:
            var wrote = False
            for i in range(len(reference[seed].words)):  # small-loop: the answer's words (a few hundred at most)
                if reference[seed].words[i] != Float32(-7.0):
                    wrote = True
            require(wrote, scenario.name + ": the single-thread ask wrote its dst (seed " + String(seed) + ")")
        if scenario.fit:
            require(reference[seed].digest.byte_length() > 0,
                    scenario.name + ": the single-thread fit gave a model digest (seed " + String(seed) + ")")
    var entry_mask_free = False
    var probe = member_state_new_named(schema_find(scenario.name), scenario.keys, scenario.values)
    var probe_family = member_state_find(probe)[].family
    entry_mask_free = (member_state_find(probe)[].record.mask & MEMBER_GIL_FREE) != 0
    member_state_free(probe_family, probe)
    require(entry_mask_free, scenario.name + ": the kind carries MEMBER_GIL_FREE (its C calls take no process lock)")
    var refs = Int(Pointer(to=reference))
    var case_at = Int(Pointer(to=scenario))
    var bad = List[Int64](length=1, fill=Int64(0))
    var bad_at = Int(bad.unsafe_ptr())

    def body(unit: Int) raises {imm refs, imm case_at, imm bad_at}:
        var mine = _run_bound(Pointer[LockDeviceCase, MutAnyOrigin](unsafe_from_address=case_at)[], unit)
        ref want = Pointer[List[_Answer], MutAnyOrigin](unsafe_from_address=refs)[][unit % 2]
        if not lock_same_words(mine.words, want.words) or mine.digest != want.digest:
            _ = Atomic[Int64].fetch_add(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=bad_at), Int64(1))
            raise Error("unit " + String(unit) + " (seed " + String(unit % 2) + ") differs from the single-thread run")

    check_cases(scenario.name + " threads", _UNITS, body)
    require(Atomic.load[ordering=Ordering.ACQUIRE](MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=bad_at)) == 0,
            scenario.name + ": a concurrent unit differed")
    _ = len(reference)
    _ = len(bad)
    _ = scenario.name
