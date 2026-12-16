# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Compare two explicitly selected plans for output digests and throughput.

Compares FNV-1a64 over the raw output bits of `identical_gemm_with_plan`
on `choose_gemm_plan_untuned`'s plan against `identical_gemm_into` (the
dispatcher, `choose_gemm_plan`) at every row of `bench/gemm_shapes.mojo`,
both outputs POISONED first and the poison counted, then times the pair
call by call. `MOJOLEARN_GEMM_PLAN=<id>` forces one plan on the second arm;
`MOJOLEARN_SPEED_SHAPES` and `MOJOLEARN_SPEED_ROUNDS` as in the speed lane.
`MOJOLEARN_GEMM_BASELINE_PLAN=<id>` selects a named baseline; -2 selects
current dispatch, and -1 (default) retains the pre-tuned plan.
"""
from std.memory import bitcast
from std.os import getenv
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer, DeviceContext

from bench.gemm_shapes import (
    GEMM_SHAPE_COUNT, gemm_shape_k, gemm_shape_m, gemm_shape_n,
    gemm_shape_name, gemm_shape_op,
)
from bench.gemm_shapes import OP_NN as TBL_NN
from bench.gemm_shapes import OP_NT as TBL_NT
from bench.gemm_shapes import OP_TN as TBL_TN
from gemm.checks.gemm_identical import (
    GEMM_PLAN_COUNT, choose_gemm_plan, choose_gemm_plan_untuned,
    gemm_plan_name, identical_gemm_into, identical_gemm_with_plan,
    identical_gemm_workspace_floats, identical_gemm_workspace_max_floats,
)
from gemm.contract import OP_NN, OP_NT, OP_TN

comptime POISON = Float32(-1.0e37)


def _oop(t: Int) -> Int:
    if t == TBL_NT: return OP_NT
    if t == TBL_TN: return OP_TN
    return OP_NN


def _mix(i: Int, salt: Int) -> UInt64:
    var z = UInt64(i) + UInt64(salt) + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


def _val(i: Int, salt: Int) -> Float32:
    var h = _mix(i, salt)
    var b = UInt32(0x3F800000) | UInt32(h & UInt64(0x7FFFFF))
    if (h >> 23) & UInt64(1) == UInt64(1):
        b = b | UInt32(0x80000000)
    return bitcast[DType.float32](b)


def _fill(ctx: DeviceContext, mut d: DeviceBuffer[DType.float32], n: Int, salt: Int) raises:
    if n < 1: return
    var h = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    for i in range(n): h.unsafe_ptr().unsafe_store(i, _val(i, salt))
    ctx.enqueue_copy(dst_buf=d, src_ptr=h.unsafe_ptr()); ctx.synchronize(); _ = h


def _poison(ctx: DeviceContext, mut d: DeviceBuffer[DType.float32], n: Int) raises:
    var h = ctx.enqueue_create_host_buffer[DType.float32](n if n > 0 else 1)
    ctx.synchronize()
    for i in range(n): h.unsafe_ptr().unsafe_store(i, POISON)
    ctx.enqueue_copy(dst_buf=d, src_ptr=h.unsafe_ptr()); ctx.synchronize(); _ = h


def _digest(ctx: DeviceContext, mut d: DeviceBuffer[DType.float32], n: Int) raises -> Tuple[UInt64, Int]:
    var h = ctx.enqueue_create_host_buffer[DType.float32](n if n > 0 else 1)
    ctx.synchronize(); ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d); ctx.synchronize()
    var acc = UInt64(0xCBF29CE484222325); var left = 0
    for i in range(n):
        var v = h.unsafe_ptr().unsafe_load(i)
        if bitcast[DType.uint32](v) == bitcast[DType.uint32](POISON): left += 1
        var b = UInt64(bitcast[DType.uint32](v))
        for s in range(4):
            acc = (acc ^ ((b >> UInt64(8 * s)) & UInt64(0xFF))) * UInt64(0x100000001B3)
    _ = h
    return (acc, left)


def _env_int(name: String, dflt: Int) -> Int:
    var s = String(getenv(name))
    if s.byte_length() == 0:
        return dflt
    try:
        return Int(s)
    except:
        return dflt


def _shape_selected(name: String) -> Bool:
    var spec = String(getenv("MOJOLEARN_SPEED_SHAPES"))
    if spec.byte_length() == 0:
        return True
    return (String(",") + spec + ",").find(String(",") + name + ",") >= 0


def _second(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    m: Int, n: Int, k: Int, op: Int, forced: Int,
) raises:
    if forced >= 0:
        identical_gemm_with_plan(ctx, c, a, b, ws, m, n, k, op, forced)
    else:
        identical_gemm_into(ctx, c, a, b, ws, m, n, k, op)


def main() raises:
    print("== selected baseline vs candidate, BITS and FP32 TFLOP/s ==")
    var same = 0; var moved = 0; var refused = 0
    var forced = _env_int("MOJOLEARN_GEMM_PLAN", -1)
    var baseline = _env_int("MOJOLEARN_GEMM_BASELINE_PLAN", -1)
    var rounds = _env_int("MOJOLEARN_SPEED_ROUNDS", 3)
    if forced < -1 or forced >= GEMM_PLAN_COUNT:
        raise Error("gemm_tuned_probe: invalid forced plan")
    if baseline < -2 or baseline >= GEMM_PLAN_COUNT:
        raise Error("gemm_tuned_probe: invalid baseline plan")
    if rounds < 1:
        raise Error("gemm_tuned_probe: rounds must be positive")
    print("baseline_selector=" + String(baseline) + " candidate_selector=" + String(forced)
          + " (-2 baseline=current dispatch; -1 baseline=pre-tuned, candidate=current dispatch; >=0 explicit plan)")
    print("timing=host-synchronized arithmetic-mean-ms; raw samples below; digest passes serve as warmup")
    for i in range(GEMM_SHAPE_COUNT):
        if not _shape_selected(gemm_shape_name(i)):
            continue
        var k = gemm_shape_k(i)
        var op = _oop(gemm_shape_op(i))
        var m = gemm_shape_m(i); var n = gemm_shape_n(i)
        while m > 1 and m * n * k > 50_000_000_000: m = (m + 1) // 2
        while n > 1 and m * n * k > 50_000_000_000: n = (n + 1) // 2
        var mn = m * n
        var na = k * m if op == OP_TN else m * k
        var nb = n * k if op == OP_NT else k * n
        var old_plan = choose_gemm_plan_untuned(m, n, k)
        if baseline == -2:
            old_plan = choose_gemm_plan(m, n, k)
        elif baseline >= 0:
            old_plan = baseline
        var new_plan = forced if forced >= 0 else choose_gemm_plan(m, n, k)
        var w1 = identical_gemm_workspace_floats(m, n, k, old_plan)
        var w2 = identical_gemm_workspace_floats(m, n, k, new_plan)
        var w3 = identical_gemm_workspace_max_floats(m, n, k)
        var nw = w1 if w1 > w2 else w2
        if w3 > nw: nw = w3
        var ctx = DeviceContext()
        var da = ctx.enqueue_create_buffer[DType.float32](na if na > 0 else 1)
        var db = ctx.enqueue_create_buffer[DType.float32](nb if nb > 0 else 1)
        var dc = ctx.enqueue_create_buffer[DType.float32](mn if mn > 0 else 1)
        var dw = ctx.enqueue_create_buffer[DType.float32](nw if nw > 0 else 1)
        ctx.synchronize()
        _fill(ctx, da, na, 11 + i); _fill(ctx, db, nb, 22 + i)
        _poison(ctx, dc, mn)
        identical_gemm_with_plan(ctx, dc, da, db, dw, m, n, k, op, old_plan); ctx.synchronize()
        var dp = _digest(ctx, dc, mn)
        _poison(ctx, dc, mn)
        try:
            _second(ctx, dc, da, db, dw, m, n, k, op, forced); ctx.synchronize()
        except e:
            print("   REFUSED " + gemm_shape_name(i) + " [" + gemm_plan_name(new_plan) + "]: " + String(e))
            refused += 1
            _ = da^; _ = db^; _ = dc^; _ = dw^; _ = ctx^
            continue
        var dt = _digest(ctx, dc, mn)
        print("DIGEST " + gemm_shape_name(i) + " baseline=" + hex(dp[0])
              + " candidate=" + hex(dt[0]) + " elements=" + String(mn))
        var ns_p = 0
        var ns_t = 0
        for r in range(rounds):
            var sample_p = 0
            var sample_t = 0
            # Alternate ordering within one thermal window; retain raw samples.
            for arm in range(2):
                var candidate_first = (r % 2) == 1
                var candidate = (arm == 0) == candidate_first
                var t0 = perf_counter_ns()
                if candidate:
                    _second(ctx, dc, da, db, dw, m, n, k, op, forced)
                else:
                    identical_gemm_with_plan(ctx, dc, da, db, dw, m, n, k, op, old_plan)
                ctx.synchronize()
                if candidate:
                    sample_t = perf_counter_ns() - t0
                else:
                    sample_p = perf_counter_ns() - t0
            ns_p += sample_p
            ns_t += sample_t
            print("SAMPLE " + gemm_shape_name(i) + " round=" + String(r)
                  + " candidate_first=" + String((r % 2) == 1)
                  + " baseline_ns=" + String(sample_p) + " candidate_ns=" + String(sample_t))
        var ms_p = Float64(ns_p) / (Float64(rounds) * 1.0e6)
        var ms_t = Float64(ns_t) / (Float64(rounds) * 1.0e6)
        var nm = gemm_shape_name(i) + " [" + gemm_plan_name(old_plan) + " -> " + gemm_plan_name(new_plan) + "]"
        if dp[1] != 0 or dt[1] != 0:
            print("   REFUSED " + nm + ": poison left baseline=" + String(dp[1]) + " candidate=" + String(dt[1]))
            refused += 1
        elif dp[0] == dt[0]:
            print("   OK  " + nm + "  m=" + String(m) + " n=" + String(n) + " k=" + String(k)
                  + "  BITS MATCH  baseline=" + String(ms_p) + "ms candidate=" + String(ms_t)
                  + "ms  baseline_tflops=" + String(Float64(2) * Float64(m) * Float64(n) * Float64(k) / (ms_p * 1.0e9))
                  + " candidate_tflops=" + String(Float64(2) * Float64(m) * Float64(n) * Float64(k) / (ms_t * 1.0e9)))
            same += 1
        else:
            print("   MOVED   " + nm + "  m=" + String(m) + " n=" + String(n) + " k=" + String(k)
                  + "  baseline=" + hex(dp[0]) + " candidate=" + hex(dt[0]))
            moved += 1
        _ = da^; _ = db^; _ = dc^; _ = dw^
        # The context dies LAST, after every value built on it (DEVIATION 1946).
        _ = ctx^
    print()
    print("   " + String(same) + " match, " + String(moved) + " MOVED, " + String(refused) + " refused.")
    if refused != 0 or same + moved == 0:
        raise Error("gemm_tuned_probe: refused or empty comparison")
    if moved != 0:
        raise Error("gemm_tuned_probe: the candidate MOVED BITS on " + String(moved)
                    + " shapes. A faster plan that changes the answer is not this profile.")
