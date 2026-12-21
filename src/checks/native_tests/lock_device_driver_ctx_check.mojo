# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIVER-CONTEXT CASE (lane driver-ctx, 2026-12-10): a multi-GPU driver's context for a device is keyed by
(the device of the record the driving thread's work takes, the target device) (core/driver_device_ctx.mojo, KEYED
BY THE CALLER'S DEVICE), so two drivers holding two different records never share one context. Before, every
driver got the one process context of each device, and a driver holding record 0 and one holding record 1 used
device k's context at once.

One GPU is enough: the threads register as bound to plan roots 0 and 1 in the device-work table only
(`device_work_plan_bind`, the lock's view of a multi-GPU driver's thread, as lane pin-rest's `lock_roots`), and every
driver here targets device 0, so a thread on record 1 is exactly a caller whose record is not the target's.

Cases:
  1. no plan bound: the caller is device 0 and rank 0 on device 0 gets the slot's process context of device 0 (the
     single-GPU path, unchanged), in the list, plan and `_on` forms;
  2. bound to root 1 on this thread: the caller is device 1; device 0's driver context is a different context (its
     `ctx_cache_key` differs), the same one on every call (created once), and a second slot name gets its own;
     unbound again, the old context comes back;
  3. 8 units across the host cores, unit u bound to root u % 2 and holding its record (`DeviceWorkHold`): each takes
     device 0's driver context and runs an upload / readback loop on it; every even unit must get the root context,
     every odd unit the one keyed (1, 0) context, and every readback must equal what it wrote.

  4. (lane driver-ctx2, item 2: core/neural_context.mojo `process_ctx` with a root above 0) a thread that owns device
     0's record and binds root 1 still holds record 0 (`device_work_held_device` is 0: ROOT-0 NESTING), and a root of
     0 still gives the slot's root context. TWO GPUS: under that hold `process_ctx` on a plan rooted at 1 is NOT device
     1's own context (the defect: the retired layer-placed causal LM class's Mamba layers retargeted to owner 1 under record 0) but the keyed
     (0, 1) one, the same one a driver gets (`driver_keyed_ctx(0, 1)`); a thread bound to root 1 without record 0
     gets device 1's own. On one GPU the two-GPU part prints that it did not run (the two-GPU leg runs it).
  5. (item 3, the kept-context rule the IsolationForest shards use) a context opened under record 1 on device 0 (the
     (1, 0) context) with its `driver_key`: `driver_kept_ctx` gives it back under record 1, gives device 0's context
     of record 0 (the root one) under record 0, and gives it back whatever the record when the rank's context is its
     own.
  6. (item 3, the resident forest pool) a one-owner `PooledForest` opened under record 1 holds the (1, 0) context; a
     predict under record 0 moves the owner to the root context (`_rekey`) and returns the one leaf's value.

FAULT ARMS (each must make a case fail): (a) return `device_slot_ctx[name](device)` from `driver_keyed_ctx` for
every pair (the old shared context): cases 2 and 3 fail on their key checks on any GPU (and case 3 can also crash or
read another unit's bytes on Metal, where two threads on one queue fault); (b) drop the held-record compare in
`process_ctx` (always `_slot_ctx`): case 4's two-GPU part fails; (c) return `kept` from `driver_kept_ctx` always:
case 5 fails on any GPU; (d) make `PooledForest._rekey` return at once: case 6 fails on any GPU.

RUN OWED (GPU leg, one GPU): `bash tools/ops/native_testsuite.sh one gpu lock_device_driver_ctx_check`. Two-GPU box:
`CUDA_VISIBLE_DEVICES=0,1 bash tools/ops/native_testsuite.sh one gpu lock_device_driver_ctx_check` (then the keyed
context sits on a device that also has its own record's work, the real case, and case 4's two-GPU part runs).
"""
from std.atomic import Atomic, Ordering
from std.testing import TestSuite
from checks.native_tests.kit import roundtrip_host_buffers
from max.gpu.host import DeviceContext

from checks.native_tests.testsuite_cases import check_cases, require
from core.ctx_key import ctx_cache_key
from core.device_plan import DevicePlan
from core.device_work_lock import (
    DeviceWorkHold, device_work_at, device_work_held_device, device_work_plan_bind, device_work_plan_unbind,
)
from core.driver_device_ctx import (
    MULTI_GPU_DRIVER_CTX, DriverKey, driver_caller_device, driver_device_ctx, driver_device_ctx_on, driver_keyed_ctx,
    driver_key, driver_kept_ctx,
)
from core.neural_context import device_slot_ctx, keyed_device_ctx, process_ctx
from ensemble.forest_inference_pool import PooledForest

comptime _UNITS = 8
comptime _ROUNDS = 16
comptime _WORDS = 4096
#: a second `_NeuralContext` slot name, only this check's
comptime _OTHER_CTX = "MojolearnDriverCtxCheckContextV3"


def _root_key() raises -> Int:
    return ctx_cache_key(device_slot_ctx[MULTI_GPU_DRIVER_CTX](0))


def _list_key() raises -> Int:
    var ids: List[Int] = [0]
    return ctx_cache_key(driver_device_ctx(ids, 0))


def test_single_gpu_path_unchanged() raises:
    require(driver_caller_device() == 0, "no plan bound: the caller is device 0")
    var root = _root_key()
    require(_list_key() == root, "list form: rank 0 on device 0 gets the process context of device 0")
    var ids: List[Int] = [0]
    var plan = DevicePlan(String(""), 1, 0, ids^, True)
    require(ctx_cache_key(driver_device_ctx(plan, 0)) == root, "plan form rooted at 0: the process context")
    var seen = List[Int]()
    require(ctx_cache_key(driver_device_ctx_on(0, seen)) == root, "_on form: the process context")


def test_keyed_by_caller() raises:
    var root = _root_key()
    var other_root = ctx_cache_key(device_slot_ctx[_OTHER_CTX](0))
    device_work_plan_bind(1)
    try:
        require(driver_caller_device() == 1, "bound to root 1: the caller is device 1")
        var keyed = _list_key()
        require(keyed != root, "caller 1 on device 0: not the process context of device 0")
        require(_list_key() == keyed, "caller 1 on device 0: the same context on every call (created once)")
        require(ctx_cache_key(driver_keyed_ctx[MULTI_GPU_DRIVER_CTX](1, 0)) == keyed, "the (1, 0) entry")
        var other = ctx_cache_key(driver_keyed_ctx[_OTHER_CTX](1, 0))
        require(other != keyed and other != other_root, "a second slot name keeps its own (1, 0) context")
        require(ctx_cache_key(driver_keyed_ctx[MULTI_GPU_DRIVER_CTX](0, 0)) == root, "(0, 0) is the process context")
        device_work_plan_unbind()
    except error:
        device_work_plan_unbind()
        raise error^
    require(driver_caller_device() == 0, "unbound again: the caller is device 0")
    require(_list_key() == root, "unbound again: the process context of device 0")


def _unit_run(unit: Int) raises -> Int:
    """Unit `unit` bound to root unit % 2, holding its record: device 0's driver context's key, after `_ROUNDS`
    upload / readback rounds of a unit-specific pattern on it (a raise on any wrong word)."""
    device_work_plan_bind(unit % 2)
    try:
        var hold = DeviceWorkHold(device_work_at(1))
        var ids: List[Int] = [0]
        var ctx = driver_device_ctx(ids, 0)
        var key = ctx_cache_key(ctx)
        var host = ctx.enqueue_create_host_buffer[DType.float32](_WORDS)
        var back = ctx.enqueue_create_host_buffer[DType.float32](_WORDS)
        var dev = ctx.enqueue_create_buffer[DType.float32](_WORDS)
        ctx.synchronize()
        var hp = host.unsafe_ptr()
        var bp = back.unsafe_ptr()
        for r in range(_ROUNDS):  # small-loop: the check's fixed rounds
            for i in range(_WORDS):  # small-loop: the check's fixed words (host side of one upload)
                hp[i] = Float32(unit * 100000 + r * _WORDS + i)
            roundtrip_host_buffers(ctx, dev, host, back)
            for i in range(_WORDS):  # small-loop: the check's fixed words (readback compare)
                if bp[i] != hp[i]:
                    raise Error("unit " + String(unit) + " round " + String(r) + " word " + String(i)
                                + ": read back another value")
        _ = host^
        _ = back^
        _ = len(ids)
        hold.give()
        device_work_plan_unbind()
        return key
    except error:
        device_work_plan_unbind()
        raise error^


def test_threads_never_share_a_driver_context() raises:
    var root = _root_key()
    var keys = List[Int64](length=_UNITS, fill=Int64(0))
    var keys_at = Int(keys.unsafe_ptr())

    def body(unit: Int) raises {imm keys_at}:
        var key = _unit_run(unit)
        Atomic.store[ordering=Ordering.RELEASE](MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=keys_at) + unit,
                                                Int64(key))

    check_cases(String("driver contexts by caller"), _UNITS, body)
    var keyed = Int(keys[1])
    require(keyed != root, "odd units (record 1): not the process context of device 0")
    for u in range(_UNITS):  # small-loop: the check's units
        if u % 2 == 0:
            require(Int(keys[u]) == root, "unit " + String(u) + " (record 0): the process context of device 0")
        else:
            require(Int(keys[u]) == keyed, "unit " + String(u) + " (record 1): the one (1, 0) context")
    _ = len(keys)


def _second_gpu() -> Bool:
    """Whether device 1 exists: the check's own slot opens its kept context there (never destroyed: a context
    destroyed and then recreated in one process has hung on HIP). On one GPU it prints that the two-GPU part is the
    two-GPU leg's."""
    try:
        _ = device_slot_ctx[_OTHER_CTX](1)
        return True
    except:
        print("lock_device_driver_ctx_check: one GPU here: case 4's two-GPU part runs on the two-GPU leg")
        return False


def _plan_rooted(root: Int) -> DevicePlan:
    var ids: List[Int] = [root]
    return DevicePlan(String(""), 1, root, ids^, True)


def test_process_ctx_root_follows_the_held_record() raises:
    var root = _root_key()
    var second = _second_gpu()
    var hold = DeviceWorkHold(device_work_at(1))  # unbound: device 0's record, owned by this thread
    device_work_plan_bind(1)
    try:
        require(device_work_held_device() == 0, "owner of record 0 bound to root 1: still holds record 0")
        require(ctx_cache_key(process_ctx[MULTI_GPU_DRIVER_CTX](_plan_rooted(0))) == root,
                "a root of 0: the slot's root context, unchanged")
        if second:
            var got = ctx_cache_key(process_ctx[MULTI_GPU_DRIVER_CTX](_plan_rooted(1)))
            require(got != ctx_cache_key(device_slot_ctx[MULTI_GPU_DRIVER_CTX](1)),
                    "record 0 on root 1: not device 1's own context (the shared context of the defect)")
            require(got == ctx_cache_key(keyed_device_ctx[MULTI_GPU_DRIVER_CTX](0, 1)),
                    "record 0 on root 1: the keyed (0, 1) context")
            require(got == ctx_cache_key(driver_keyed_ctx[MULTI_GPU_DRIVER_CTX](0, 1)),
                    "a driver on record 0 and process_ctx under record 0 share the one (0, 1) context")
            require(ctx_cache_key(process_ctx[MULTI_GPU_DRIVER_CTX](_plan_rooted(1))) == got,
                    "record 0 on root 1: the same context on every call (created once)")
        device_work_plan_unbind()
        hold.give()
    except error:
        device_work_plan_unbind()
        hold.give()
        raise error^
    if second:
        device_work_plan_bind(1)  # record 0 given back: this thread now holds root 1's record
        try:
            require(device_work_held_device() == 1, "bound to root 1, record 0 not owned: holds record 1")
            require(ctx_cache_key(process_ctx[MULTI_GPU_DRIVER_CTX](_plan_rooted(1)))
                    == ctx_cache_key(device_slot_ctx[MULTI_GPU_DRIVER_CTX](1)),
                    "record 1 on root 1: device 1's own context, as before")
            device_work_plan_unbind()
        except error:
            device_work_plan_unbind()
            raise error^


def test_kept_context_follows_the_calling_record() raises:
    var root = _root_key()
    var ids: List[Int] = [0]
    var key = DriverKey(0, 0, False)
    var kept = device_slot_ctx[MULTI_GPU_DRIVER_CTX](0)
    device_work_plan_bind(1)
    try:
        key = driver_key(False)
        kept = driver_device_ctx(ids, 0)  # caller 1 on device 0: the (1, 0) context
        require(key.caller == 1, "opened under record 1: the key holds caller 1")
        require(ctx_cache_key(driver_kept_ctx(key, kept)) == ctx_cache_key(kept),
                "used under the opener's record: the kept context")
        device_work_plan_unbind()
    except error:
        device_work_plan_unbind()
        raise error^
    require(ctx_cache_key(kept) != root, "opened under record 1: the kept context is the (1, 0) one")
    require(ctx_cache_key(driver_kept_ctx(key, kept)) == root,
            "used under record 0: record 0's context of device 0, not the opener's")
    var own = DriverKey(key.work, key.caller, True)
    require(ctx_cache_key(driver_kept_ctx(own, kept)) == ctx_cache_key(kept),
            "a rank's own context: kept whatever the record")
    _ = len(ids)


def _pool_under_record_one() raises -> PooledForest:
    """A one-owner, one-tree, one-leaf forest pool (leaf value 0.5, 2 features) opened under record 1."""
    var offsets: List[Int32] = [0, 1]
    var columns: List[Int32] = [0]
    var thresholds: List[Float32] = [0.0]
    var left: List[Int32] = [-1]
    var leaves: List[Float32] = [0.5]
    device_work_plan_bind(1)
    try:
        var pool = PooledForest(offsets, columns, thresholds, left, leaves, 2, 1, 1)
        device_work_plan_unbind()
        return pool^
    except error:
        device_work_plan_unbind()
        raise error^


def test_forest_pool_moves_to_the_calling_record() raises:
    var root = _root_key()
    var pool = _pool_under_record_one()
    require(len(pool.owners) == 1, "one owner")
    require(ctx_cache_key(pool.owners[0].ctx.value()) != root, "opened under record 1: the owner holds (1, 0)")
    var x: List[Float32] = [1.0, 2.0]
    var y = List[Float32](length=1, fill=Float32(-1.0))
    pool.predict_into[True](MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x.unsafe_ptr())),
                            MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(y.unsafe_ptr())), 1)
    require(ctx_cache_key(pool.owners[0].ctx.value()) == root,
            "predicted under record 0: the owner moved to record 0's context of device 0")
    require(y[0] == Float32(0.5), "the one-leaf forest predicts its leaf")
    _ = len(x)
    _ = pool^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
