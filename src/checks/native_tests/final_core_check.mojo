# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Lane final-core (wave 6): the core changes that run without a GPU or a second library.

1. ONE OUT= RULE (core/function_call.mojo `_takes_no_dst`, del2 doubt 2): an output the core keeps in the RESULT (a
   data-sized one, an entry-made one, an ANY-rank one, a "split_by" output and the sizes output that cuts it, a per-item
   or list output, a result object's field) takes no dst, so `_check_dsts` refuses an out= for it in one set of words
   for every language; a plain ARRAY output takes one.
2. A ONE-COLUMN COLUMN-MAJOR OUT= IS FLAT (`_dst_flat`, del2 doubt 1): an n x 1 (or 1 x n) Fortran dst holds its words
   in row-major order and is taken for a vector output; an a x b one (a, b > 1) is not flat; a row-major one is; a
   NULL one never is.
3. THE "device" VALUE OF A CALL (core/column_forward.mojo `column_forward_named_device`): read from the caller's C words
   (keys, kinds, texts): the TEXT under "device", "" when absent, not TEXT or keys NULL.
4. THE LAST-ERROR SLOT IN CORE (core/last_error.mojo): `last_error_store` keeps a text as given, `last_error_get`
   answers its length and copies it NUL-ended. (capi/capi_error.mojo `capi_error_set`, which classes then stores, is
   checked through the built library: tests/native/core9_check.mojo.)
5. THE ROOT-0 WORK ADDRESS (core/device_work_lock.mojo DEVICE_WORK_ROOT0, lock-fix2 2(b)): on a thread bound to a plan
   rooted at device 3, a plain take selects device 3's record and a ROOT-0 take device 0's; a plain take made while the
   thread holds device 0's record nests in it (no second record taken); `member_family_root0_context` names x_decomp,
   x_neighbors and the neural layers and not the neural blocks. Lane pin-rest: a ROOT-0 `DeviceWorkHold` takes device
   3's record first, then device 0's, and `give()` frees both (fault arm: drop the `own` take in `DeviceWorkHold`).

FAIL-PROOF EDITS (each must make a case fail): drop the DATA test in `_takes_no_dst` (case 1); drop the split_by scan
(case 1, the sizes output); make `_dst_flat` row-major only (case 2); compare kinds without the `& 63` mask (case 3, the
flagged TEXT); store without classing in `capi_error_set` (tests/native/core9_check.mojo); ignore `pinned` in `_record` (case 5: device 3's
record); drop the record-0 owner test (case 5: the nested take answers device 3's record).
Not checked here (RUN OWED, two GPUs or two libraries): the device pool's context key (core/device_pool.mojo), the C
root's member device rule at construction / set_params (capi `_new_named`, `_estimator_set_params_locked`).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require, CPU_COLUMN_BUILD
from core.function_call import (
    FunctionLayout, FunctionOutputSpec, FunctionView, FUNCTION_OUTPUT_ARRAY, FUNCTION_OUTPUT_DATA,
    FUNCTION_RANK_ANY, FUNCTION_LAYOUT_COLUMN_MAJOR, _takes_no_dst, _dst_flat,
)
from core.member_dtypes import MEMBER_F32
from core.column_forward import column_forward_named_device
from core.last_error import last_error_store, last_error_get
from core.device_work_lock import (
    device_work_at, device_work_at_root0, device_work_take, device_work_give, device_work_plan_bind,
    device_work_plan_unbind, DEVICE_WORK_ROOT0, DeviceWorkHold, device_work_lend_at, device_work_lend_end,
)
from core.member_families import (
    member_family_root0_context, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_XNEIGHBORS, MEMBER_FAMILY_NN_LAYER,
    MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_NN_BLOCK,
)


def _layout() -> FunctionLayout:
    """Outputs: 0 a plain ARRAY, 1 a DATA one, 2 an entry-made one, 3 a "split_by" output cut by 4 (its sizes), 5 an
    ANY-rank one."""
    var lay = FunctionLayout(String("f"), String("x.f"), String("t"), 0, 0, 0, 0, 0)
    lay.outputs.append(FunctionOutputSpec(String("plain"), FUNCTION_OUTPUT_ARRAY, MEMBER_F32, 1, 0))
    lay.outputs.append(FunctionOutputSpec(String("rows"), FUNCTION_OUTPUT_DATA, MEMBER_F32, 1, 1))
    var made = FunctionOutputSpec(String("made"), FUNCTION_OUTPUT_ARRAY, MEMBER_F32, 1, 2)
    made.by_entry = True
    lay.outputs.append(made^)
    var cut = FunctionOutputSpec(String("parts"), FUNCTION_OUTPUT_ARRAY, MEMBER_F32, 1, 3)
    cut.split_by = 4
    lay.outputs.append(cut^)
    lay.outputs.append(FunctionOutputSpec(String("sizes"), FUNCTION_OUTPUT_ARRAY, MEMBER_F32, 1, 4))
    lay.outputs.append(FunctionOutputSpec(String("any"), FUNCTION_OUTPUT_ARRAY, MEMBER_F32, FUNCTION_RANK_ANY, 5))
    return lay^


def test_one_out_rule() raises:
    var lay = _layout()
    require(not _takes_no_dst(lay, 0), "a plain ARRAY output takes a dst")
    require(_takes_no_dst(lay, 1), "a data-sized output takes no dst")
    require(_takes_no_dst(lay, 2), "an entry-made output takes no dst")
    require(_takes_no_dst(lay, 3), "a split_by output takes no dst")
    require(_takes_no_dst(lay, 4), "the sizes output that cuts another takes no dst")
    require(_takes_no_dst(lay, 5), "an ANY-rank output takes no dst")
    lay.result_object = True
    require(_takes_no_dst(lay, 0), "a result object's field takes no dst")


def test_one_column_column_major_is_flat() raises:
    var words = List[Float32](length=12, fill=Float32(0))
    var at = Int(words.unsafe_ptr())
    var col = FUNCTION_LAYOUT_COLUMN_MAJOR
    require(_dst_flat(FunctionView(at, 12, 1, MEMBER_F32 | col)), "an n x 1 column-major dst is flat")
    require(_dst_flat(FunctionView(at, 1, 12, MEMBER_F32 | col)), "a 1 x n column-major dst is flat")
    require(not _dst_flat(FunctionView(at, 3, 4, MEMBER_F32 | col)), "a 3 x 4 column-major dst is not flat")
    require(_dst_flat(FunctionView(at, 3, 4, MEMBER_F32)), "a row-major dst is flat")
    require(_dst_flat(FunctionView(at, 12, 0, MEMBER_F32 | col)), "a vector dst is flat")
    require(not _dst_flat(FunctionView(0, 12, 1, MEMBER_F32)), "a NULL dst is never flat")
    _ = words


def _c(text: String) -> List[UInt8]:
    """`text`'s bytes and a NUL: a C string the caller keeps alive."""
    var b = text.as_bytes()
    var held = List[UInt8](capacity=len(b) + 1)
    for k in range(len(b)):  # small-loop(the bytes of one short key)
        held.append(b[k])
    held.append(UInt8(0))
    return held^


def test_named_device() raises:
    var k0 = _c(String("alpha"))
    var k1 = _c(String("device"))
    var t1 = _c(String("gpu"))
    var keys = List[Int](length=2, fill=0)
    var kinds = List[Int64](length=2, fill=Int64(0))
    var texts = List[Int](length=2, fill=0)
    keys[0] = Int(k0.unsafe_ptr())
    keys[1] = Int(k1.unsafe_ptr())
    kinds[0] = 1
    kinds[1] = 3 | 64  # MOJOLEARN_VALUE_TEXT with a flag bit above the base kind
    texts[1] = Int(t1.unsafe_ptr())
    var got = column_forward_named_device(2, Int(keys.unsafe_ptr()), Int(kinds.unsafe_ptr()), Int(texts.unsafe_ptr()))
    require(got == "gpu", "the device TEXT is read: got '" + got + "'")
    kinds[1] = 1
    require(column_forward_named_device(2, Int(keys.unsafe_ptr()), Int(kinds.unsafe_ptr()), Int(texts.unsafe_ptr()))
            == "", "a non-TEXT device value reads as none")
    require(column_forward_named_device(2, 0, Int(kinds.unsafe_ptr()), Int(texts.unsafe_ptr())) == "",
            "NULL keys read as none")
    _ = k0
    _ = k1
    _ = t1
    _ = keys
    _ = kinds
    _ = texts


def _error_is(expected: String) -> Bool:
    """This thread's last refusal equals `expected`, byte for byte (its length, its bytes, the NUL after them)."""
    var want = expected.as_bytes()
    var n = last_error_get(0, 0)
    if n != len(want):
        return False
    var bytes = List[UInt8](length=n + 1, fill=UInt8(1))
    _ = last_error_get(Int(bytes.unsafe_ptr()), len(bytes))
    var same = bytes[n] == 0
    for k in range(n):  # small-loop(the bytes of one short text)
        same = same and bytes[k] == want[k]
    _ = len(bytes)
    return same


def test_last_error_in_core() raises:
    last_error_store(String("RuntimeError: kept as given"))
    require(_error_is(String("RuntimeError: kept as given")), "the core store keeps the text")
    # (lane w11-checks-capi: the C layer's classing before it stores, capi/capi_error.mojo `capi_error_set`, is asked of
    # the built library by tests/native/core9_check.mojo `test_default_class_added`; nothing outside src/capi imports
    # capi)


def test_root0_work_address() raises:
    comptime if CPU_COLUMN_BUILD:
        var at = device_work_at(1)
        require(at != 0 and (at & DEVICE_WORK_ROOT0) == 0, "the table is 8-byte aligned")
        require(device_work_at_root0(1) == at | DEVICE_WORK_ROOT0, "the ROOT-0 address is the table's with bit 1")
        require(device_work_at_root0(0) == 0, "a CPU route takes nothing")
        device_work_plan_bind(3)
        try:
            var plain = device_work_take(at)
            require(plain == at + 3 * 8 * 8, "a bound thread's plain take is its plan root's record")
            device_work_give(plain)
            var pinned = device_work_take(at | DEVICE_WORK_ROOT0)
            require(pinned == at, "a ROOT-0 take is device 0's record")
            var nested = device_work_take(at)
            require(nested == at, "a plain take while holding device 0's record nests there")
            device_work_give(nested)
            device_work_give(pinned)
            # lane pin-rest: a ROOT-0 HOLD takes the thread's own record (device 3's) first, then device 0's
            var hold = DeviceWorkHold(at | DEVICE_WORK_ROOT0)
            require(hold.own == at + 3 * 8 * 8, "a ROOT-0 hold takes the caller's own record first")
            require(hold.token == at, "then device 0's record")
            hold.give()
            require(hold.own == 0 and hold.token == 0, "give() returns both records")
            # the thread owns no record any more (a lend finds none to lend)
            var lent = device_work_lend_at(at)
            device_work_lend_end(lent)
            require(lent == 0, "both records were freed")
        finally:
            device_work_plan_unbind()
    require(member_family_root0_context(MEMBER_FAMILY_XDECOMP), "x_decomp runs on device 0's context")
    require(member_family_root0_context(MEMBER_FAMILY_XNEIGHBORS), "x_neighbors runs on device 0's context")
    # lane pin-rest: the neural layers run on the one sequence context (device 0); the blocks follow the plan root
    require(member_family_root0_context(MEMBER_FAMILY_NN_LAYER), "the neural layers run on device 0's context")
    require(not member_family_root0_context(MEMBER_FAMILY_NN_BLOCK), "the neural blocks follow the plan root")
    require(not member_family_root0_context(MEMBER_FAMILY_KMEANS), "a multi-GPU driver family follows its plan")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
