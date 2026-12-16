# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`compute_quantiles_fast` (the `fast` build's fused route) against `compute_quantiles` on the same device.

A suite module: `run_checks()` runs every case; its one TestSuite entry (and its `# native-check: gpu` registration) is
checks/native_tests/quantiles_fast_check.mojo, which the device column's plan runs. That entry imports this suite
inside its fast branch: a fast build runs it, an identical build reads neither this file nor quantiles_fast.mojo.

The routes differ only where the bin index or identical's subnormal
flush would, and these shapes and data reach neither. Shapes are chosen so the old Float64 bin index equals the
exact integer one (`sample_count / max_n_bins` is a dyadic rational, so every product is exact in Float64 and both
round half away from zero the same), so the two routes must agree bit for bit on `n_bins` and on every quantile:
  * fused, PCG sample:     n_rows 1000, max_n_bins 128 -> sample 512
  * fused, every row:      n_rows 300,  max_n_bins 128 -> sample 300 (no RNG; padded to 512)
  * fused, row-major:      n_rows 1000, max_n_bins 64  -> sample 256
  * large (device sort):   n_rows 5000, max_n_bins 1024 -> sample 4096 > FQ_CAP
The data repeats values (unique collapses runs), carries -0.0 and +0.0, and one column is constant (n_bins 1).
"""

from max.gpu.host import DeviceContext
from std.memory import bitcast

from checks.native_tests.kit import download_host_into, upload_host_into
from ensemble.decisiontree.batched_levelalgo.quantiles import compute_quantiles
from ensemble.decisiontree.batched_levelalgo.quantiles_fast import compute_quantiles_fast

comptime N_COLS = 5


def _value(row: Int, col: Int) -> Float32:
    if col == 0:
        return Float32(row % 37)
    if col == 1:
        return Float32(((row * 7919) % 1009)) * Float32(0.25) - Float32(100.0)
    if col == 2:
        return Float32(3.5)
    if col == 3:
        # -0.0 and +0.0 alternate with a few negatives and positives
        if row % 4 == 0:
            return Float32(-0.0)
        if row % 4 == 1:
            return Float32(0.0)
        return Float32((row % 11) - 5)
    return Float32(row) * Float32(1.0e-3)


def _one(ctx: DeviceContext, n_rows: Int, max_n_bins: Int, row_major: Bool, label: String) raises -> Int:
    var n = n_rows * N_COLS
    var h = ctx.enqueue_create_host_buffer[DType.float32](n)
    for r in range(n_rows):
        for c in range(N_COLS):
            var at = r * N_COLS + c if row_major else c * n_rows + r
            h.unsafe_ptr().unsafe_store(at, _value(r, c))
    var d = ctx.enqueue_create_buffer[DType.float32](n)
    upload_host_into[DType.float32](ctx, d, h)
    ctx.synchronize()
    var seed = UInt64(0x9E3779B97F4A7C15)
    var want = compute_quantiles(ctx, d, max_n_bins, n_rows, N_COLS, 4, seed, row_major)
    var got = compute_quantiles_fast(ctx, d, max_n_bins, n_rows, N_COLS, 4, seed, row_major)
    var wq = ctx.enqueue_create_host_buffer[DType.float32](N_COLS * max_n_bins)
    var gq = ctx.enqueue_create_host_buffer[DType.float32](N_COLS * max_n_bins)
    var wn = ctx.enqueue_create_host_buffer[DType.int32](N_COLS)
    var gn = ctx.enqueue_create_host_buffer[DType.int32](N_COLS)
    download_host_into[DType.float32](ctx, want.quantiles_array, wq)
    download_host_into[DType.float32](ctx, got.quantiles_array, gq)
    download_host_into[DType.int32](ctx, want.n_bins_array, wn)
    download_host_into[DType.int32](ctx, got.n_bins_array, gn)
    ctx.synchronize()
    var bad = 0
    for c in range(N_COLS):
        var a = Int(wn.unsafe_ptr().unsafe_load(c))
        var b = Int(gn.unsafe_ptr().unsafe_load(c))
        if a != b:
            print("  ", label, "col", c, "n_bins want", a, "got", b)
            bad += 1
            continue
        for k in range(a):
            var x = bitcast[DType.uint32](wq.unsafe_ptr().unsafe_load(c * max_n_bins + k))
            var y = bitcast[DType.uint32](gq.unsafe_ptr().unsafe_load(c * max_n_bins + k))
            if x != y:
                print("  ", label, "col", c, "bin", k, "bits want", x, "got", y)
                bad += 1
                break
    print("quantiles_fast", label, "PASS" if bad == 0 else "FAIL", "bad", bad)
    _ = d^
    _ = h^
    return bad


def run_checks() raises:  # lane w47-orphans: was main(); its TestSuite entry is checks/native_tests/quantiles_fast_check.mojo
    var ctx = DeviceContext()
    var bad = 0
    bad += _one(ctx, 1000, 128, False, "fused-pcg")
    bad += _one(ctx, 300, 128, False, "fused-every-row")
    bad += _one(ctx, 1000, 64, True, "fused-row-major")
    bad += _one(ctx, 5000, 1024, False, "large-device-sort")
    if bad != 0:
        raise Error("quantiles_fast_check: " + String(bad) + " mismatches")
    print("PASS quantiles_fast_check")
