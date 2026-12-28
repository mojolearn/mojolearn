# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MiniBatchKMeans, FAST on Apple: X uploaded straight from the caller's
array (lane/apple-fast-mbkspeed, 2026-10-03). Switch: `MBK_ZEROCOPY`
below, DEFAULT on FAST+Apple since the M3 A/B (lane/apple-fast-mbkspeed
d844f180a, n=1: minibatch-kmeans istella 351 -> 256 ms, taxi 51.1 -> 48.5 ms,
silhouette identical .1182 / .138; the old `-D MOJOLEARN_MBK_ZEROCOPY` is
harmless); taken by bindings/_mojolearn_x_cluster.mojo for ENTRY_MINIBATCH.

Cause: the binding copies X into a FRESH host list (`read_f32`,
bindings/_mojolearn_x_cluster.mojo `call_binding`) before `ops.put` uploads
it. At the board shape (Istella 1M x 220 float32, 880 MB) that list's first
touch is ~21 ms per 64 MB of page faults (memory
metal-transfer-costs-on-apple: ~290 ms on the M4), most of the fit
(minibatch-kmeans Istella 358 ms on the M3 vs scikit-learn 124 ms), while
an upload from a raw host pointer runs at ~2 ms per 64 MB.

Here X is uploaded from the caller's pointer (`ctx.enqueue_copy(src_ptr=)`,
no host list), and X is never read on the host: the validation and init
samples and the picked init centers are gathered from the resident X on
the device (`_gather_slot` and the one k-means++ body; lane cpu3-core). Everything
else is `minibatch_fit`'s FAST path word for word (the same seeded draws in
the same order, `ops.minibatch_fast` for the steps, `nearest_all` for the
labels), so a fit returns what the copying path returns. Unit weights only
(weights return False and the binding takes the copying path).
IDENTICAL compiles none of this.
"""
from core.classical_fast_nvamd import CF_MBK_IDN_RESIDENT
from max.gpu.host import DeviceBuffer
from core.accelerator_target import TARGET_HAS_APPLE_GPU

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
from x_cluster.bodies import SplitMix64
from core.fold_x_device import fold_x_fill
from x_cluster.common import nearest_all, sum_f64
from cluster.plus_plus_cells import FM_VAL
from x_cluster.device_ops import DeviceOps
from x_cluster.minibatch import MiniBatchParams, minibatch_fit
from x_cluster.minibatch_fast_gate import MINIBATCH_FAST_DEV
from core.device_pool import pool_give, pool_take
from core.device_scan import device_first_nonfinite
from x_cluster.out import ClusterOut

# TOMBSTONE: MOJOLEARN_MBK_ZEROCOPY_OFF (old path: the copying FAST Apple MiniBatchKMeans fit; EXP:486 KEPT 51493c7a8, promoted on Apple M3 only; FAST is Apple only, so no other vendor A/B is owed) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 238261963f.
# Restore: git apply experiments/removed/MOJOLEARN_MBK_ZEROCOPY_OFF.patch; record in docs/TOMBSTONES.md.
comptime MBK_ZEROCOPY = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and MINIBATCH_FAST_DEV
)  # default since the M3 A/B (docstring above); MINIBATCH_FAST_DEV is required

#: lane/apple-fast-s-linalg (2026-10-04), FAST + Apple only (default since
#: verdicts batch 6). What: MiniBatchKMeans.fit refuses NaN/inf
#: with the base binding's `all_finite_f32` (bindings/mojolearn/_expansion_cluster.py
#: `_f32`), a single-thread host loop with an early-exit branch over every
#: value: 220 million floats (880 MB) at the board's istella 1M x 220, on the
#: host, before this path uploads X anyway. With the define, Python skips that
#: scan and sets ip[12] = 1; this path scans the uploaded device copy
#: (`core/device_scan.mojo device_first_nonfinite`, one device read) and
#: raises the same message; the binding's copying fallback scans its host
#: list instead. Expect: minibatch-kmeans istella 145 -> ~80-110 ms (the host
#: scan is ~1 cycle a float); no arithmetic change.
#: MBK_FAST_DEVSCAN OUTCOME (M3 afc_ab_def, full board size, 1 run per arm,
#: 2026-10-05, rab15-mbkdevscan): minibatch-kmeans istella 142.3 -> 83.5 ms,
#: taxi 40.4 -> 37.2 ms, silhouette identical. KEEP: the FAST + Apple
#: default wherever MBK_ZEROCOPY is.
# TOMBSTONE: MOJOLEARN_MBK_FAST_DEVSCAN_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at a16e423aa4.
# Restore: git apply experiments/removed/MOJOLEARN_MBK_FAST_DEVSCAN_OFF.patch; record in docs/TOMBSTONES.md.
comptime MBK_FAST_DEVSCAN = MBK_ZEROCOPY
#: the message Python maps back to its ValueError
comptime MBK_NONFINITE_MSG = "mojolearn: X contains NaN or infinity"

#: lane/neighbors-small-ports (2026-10-11, idea D7a), IDENTICAL, DEFAULT OFF
#: (OPEN): `-D MOJOLEARN_IDN_MBK_RESIDENT`. Structural reason: the IDENTICAL
#: fit copies X into a fresh host list (`read_f32`, 880 MB at 1M x 220 with
#: page faults), Python scans every value on the host (`all_finite`), and
#: `minibatch_fit` gathers its samples from the host list then re-uploads
#: them. Here X is uploaded from the caller's pointer once, scanned on the
#: device (`device_first_nonfinite`, Python skips its scan through
#: x_cluster_mbk_devscan), and `minibatch_fit` runs on the resident slot
#: (`xs_res`): the validation/init samples, the k-means++ picks and the
#: reassigned rows are device gathers of the same rows, the steps are the
#: IDENTICAL group loop unchanged. Same words as the copying fit on NVIDIA,
#: AMD and the host column (which keeps its list; the gathers are exact
#: copies). Sample weights are a second slot (lane w1011). No shape
#: rule. Expected minibatch-kmeans istella NV 510 -> ~350 ms (the host copy
#: and scan, ~150-200 ms); the device step loop (D7b) is a separate step.
#: PROMOTED to the IDENTICAL default 2026-10-11 (lane/w2-decide-algos, same-box A/B on main c8ef6c66d,
#: one run per arm, NV L40S / AMD MI325X, digests NV==AMD): minibatch-kmeans istella 0.309 (NV 0.195,
#: AMD 0.423), taxi 0.555 (NV 0.421, AMD 0.690); same bits; runs v0107/a1689 vs A v0106/a1688.
# TOMBSTONE: MOJOLEARN_IDN_MBK_RESIDENT_OFF (old path: the IDENTICAL copying MiniBatchKMeans fit; EXP:2050 KEEP, promoted 2026-10-11 on NVIDIA and AMD) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at ddca540bed.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MBK_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_MBK_IDN_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime MBK_IDN_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_MBK_IDN_RESIDENT
#: the binding scans X on the device (Python skips its host scan)
comptime MBK_DEVSCAN_ANY = MBK_FAST_DEVSCAN or MBK_IDN_RESIDENT

comptime XPtr = MutPointer[Float32, MutUntrackedOrigin]


# `minibatch_entry_ptr` (the FAST zero-copy entry) and its helper `_gather_slot`, with the
# TOMBSTONES inside them, live in x_cluster/minibatch_ptr_fast.mojo, a fast-only module:
# x_cluster/device_execution.mojo imports the entry inside `comptime if MBK_ZEROCOPY`.


def minibatch_entry_ptr_idn(
    mut ops: DeviceOps, xp: XPtr, nx: Int, a: List[Float32], ip: List[Int], fp: List[Float64],
    mut out: ClusterOut, weights: Int,
) raises -> Bool:
    """IDN_MBK_RESIDENT: `entries.minibatch_entry` with X uploaded from `xp`
    (nx values, alive for the call) and the fit run on the resident slot.
    A negative `xp` is THE FOLD X WORD, taken in every mode (lane vdf2-tail:
    the `fast` build's slot form of a model-selection fold; `minibatch_fit`'s
    resident form is mode-generic). `weights` (lane w1011; read when the
    request has weights): the address of the n float32 sample weights, or a
    slot's word, put once into a float slot of the column, so a weighted fit
    reads X in its slot too (it took the copying path). `a` holds the init
    centers alone. False (nothing done) for host words in a `fast` build or
    for a size mismatch: the binding then copies X and runs `minibatch_entry`."""
    if MBK_IDN_RESIDENT or Int(xp) < 0:
        var n = ip[0]
        var d = ip[1]
        var has_w = len(ip) > 11 and ip[11] != 0
        if n * d != nx:
            return False
        var p = MiniBatchParams(
            k=ip[2], max_iter=ip[3], batch_size=ip[4], tol=fp[0], max_no_improvement=ip[5],
            init_size=ip[6], n_init=ip[7], reassignment_ratio=fp[1], seed=UInt64(ip[9]),
            has_init=ip[8] != 0, init_random=len(ip) > 10 and ip[10] != 0,
            history=ip[13] if len(ip) > 13 else 0,  # store_history (lane w530-t11b)
            labels=len(ip) <= 14 or ip[14] != 0,  # compute_labels
        )
        var n_c = p.k * d if p.has_init else 0
        if len(a) < n_c:
            return False
        var centers = List[Float32](capacity=n_c)
        for t in range(n_c):  # small-loop(n_c: user init center words): the k x d init array
            centers.append(a[t])
        var xbuf = ops.ctx.enqueue_create_buffer[DType.float32](nx)
        if Int(xp) < 0:
            fold_x_fill(ops.ctx, xbuf, Int(xp), nx)  # THE FOLD X WORD (lane vdf-scope-cluster3)
        else:
            ops.ctx.enqueue_copy(dst_buf=xbuf, src_ptr=xp)
        if len(ip) > 12 and ip[12] != 0:
            # Python skipped its host scan: scan the device copy (one word back)
            if device_first_nonfinite(ops.ctx, xbuf, nx) >= 0:
                ops.ctx.synchronize()
                raise Error(MBK_NONFINITE_MSG)
        ops.f.append(xbuf^)
        var xs = len(ops.f) - 1
        var labels = List[Int32]()
        var counts = List[Float32]()
        var ws = ops.put_addr(weights, n) if has_w else -1
        var r = minibatch_fit(ops, List[Float32](), n, d, p, centers, labels, counts, List[Float32](), xs, ws)
        # nearest_all read its labels back; drain before `xp` is released
        ops.ctx.synchronize()
        out.f.append(centers^)
        out.f.append(counts^)
        out.i.append(labels^)
        out.s.append(r.inertia)
        out.s.append(Float64(r.n_steps))
        out.s.append(Float64(r.n_iter))
        # the fit loop's nanoseconds (lane ab-loop-mode; iterations = n_steps)
        out.s.append(Float64(r.loop_ns))
        return True
    return False
