# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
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

FAULT ARM (each must make a case fail): return `process_device_ctx[name](device)` from `driver_keyed_ctx` for every
pair (the old shared context): cases 2 and 3 fail on their key checks on any GPU (and case 3 can also crash or read
another unit's bytes on Metal, where two threads on one queue fault).

RUN OWED (GPU leg, one GPU): `bash tools/ops/native_testsuite.sh one gpu lock_device_driver_ctx_check`. Two-GPU box:
the same command with CUDA_VISIBLE_DEVICES=0,1 (then the keyed context sits on a device that also has its own
record's work, the real case).
"""
from std.atomic import Atomic, Ordering
from std.testing import TestSuite
from max.gpu.host import DeviceContext

from checks.native_tests.testsuite_cases import check_cases, require
from core.ctx_key import ctx_cache_key
from core.device_plan import DevicePlan
from core.device_work_lock import DeviceWorkHold, device_work_at, device_work_plan_bind, device_work_plan_unbind
from core.driver_device_ctx import (
    MULTI_GPU_DRIVER_CTX, driver_caller_device, driver_device_ctx, driver_device_ctx_on, driver_keyed_ctx,
)
from core.process_device_ctx import process_device_ctx

comptime _UNITS = 8
comptime _ROUNDS = 16
comptime _WORDS = 4096
#: a second `_NeuralContext` slot name, only this check's
comptime _OTHER_CTX = "MojolearnDriverCtxCheckContextV3"


def _root_key() raises -> Int:
    return ctx_cache_key(process_device_ctx[MULTI_GPU_DRIVER_CTX](0))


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
    var other_root = ctx_cache_key(process_device_ctx[_OTHER_CTX](0))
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
            ctx.enqueue_copy(dst_buf=dev, src_buf=host)
            ctx.enqueue_copy(dst_buf=back, src_buf=dev)
            ctx.synchronize()
            for i in range(_WORDS):  # small-loop: the check's fixed words (readback compare)
                if bp[i] != hp[i]:
                    raise Error("unit " + String(unit) + " round " + String(r) + " word " + String(i)
                                + ": read back another value")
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
