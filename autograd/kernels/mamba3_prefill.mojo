# SPDX-License-Identifier: Apache-2.0
"""The Mamba-3 zero-state prefill VJP's result types and the scratch helpers
its launches allocate with. The device VJP is assembled on the tape
(autograd/rules_mamba3.mojo::mamba3_tape_backward_on); the CPU column's hand
walk is mamba/host/mamba3_prefill_chain.mojo.
"""
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from mamba.impl.modeling.modeling_mamba import mamba_zeros

# TOMBSTONE: MOJOLEARN_AFN_MAMBA3_BWD_ARENA (MERGED-UNMEASURED opt-in arm) deleted 2026-11-15 by lane/expdel2-23-neural; code recoverable at cca09a09f6.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA3_BWD_ARENA.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): opt-in arm back, default off, Apple fast only (Andrew: a paused programme's arms are kept).
# TOMBSTONE: MOJOLEARN_AFN_SAMBA_ALL (MERGED-UNMEASURED opt-in umbrella) read deleted 2026-11-15 by lane/expdel2-23-neural; code recoverable at cca09a09f6.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_SAMBA_ALL.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): opt-in arm back, default off, Apple fast only (Andrew: a paused programme's arms are kept).
# lane afn-samba (2026-10-03), Apple FAST only:
#   MOJOLEARN_AFN_MAMBA3_BWD_ARENA: the VJP's ~70 scratch buffers are views
#     of the pass's own device arena (core/device_arena.mojo), taken at the
#     pass's start and released after its wait, instead of ~70 fresh Metal
#     buffers per backward (each live buffer taxes every launch).
#   MOJOLEARN_AFN_MAMBA3_BWD_CHUNK: the angle stage's chunked chains
#     (mamba3_backward.mojo) with their chunk-sum scratch.
# `_m3_scratch`'s other arm is exactly the `mamba_zeros[False]` call it
# replaces; the ten gradient outputs stay real buffers.
from std.sys.compile import is_defined
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch) term deleted 2026-11-15 by lane/expdel2-23-neural (non-owner, owner expdel2-37-series); code recoverable at 62f98b1ca0.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-23-neural.patch; record in docs/TOMBSTONES.md.
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import NUMERIC_FAST
from core.device_arena import DeviceArena

#: lane nr-mamba (2026-10-04) IDN_M3_BWD_SKIP_DEAD (IDENTICAL): the Mamba-3
#: prefill backward ran its angle stage twice,
#: once on the pre-join d_theta whose results (and those of the join
#: current, dt partial, dt_bias reduce and adt product around it) no
#: returned gradient reads. Every column skips them; no bit moves.
# TOMBSTONE: MOJOLEARN_IDN_M3_BWD_SKIP_DEAD_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-23-neural; code recoverable at 8e12418241.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M3_BWD_SKIP_DEAD_OFF.patch; record in docs/TOMBSTONES.md.
from core.neural_fast_nvamd import NF_M3_BWD_SKIP_DEAD  # lane fast-2-neural: the NVIDIA/AMD `fast` set takes this route too
comptime IDN_M3_BWD_SKIP_DEAD = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_M3_BWD_SKIP_DEAD)
comptime AFN_M3_BWD_ARENA = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and not is_defined["MOJOLEARN_COLUMN_CPU"]()
) and (
    is_defined["MOJOLEARN_AFN_MAMBA3_BWD_ARENA"]()
    or is_defined["MOJOLEARN_AFN_SAMBA_ALL"]()
)


struct _AfnM3Arena(Movable):
    """The pass's handle to its OWNER's arena under
    MOJOLEARN_AFN_MAMBA3_BWD_ARENA (a `DeviceArena` of core/device_arena.mojo
    that the Samba session keeps for its Mamba-3 layers): `close` after the
    pass's wait REWINDS it, so the next layer and the next step carve the
    same chunks again with no pool lock. Without an owner (a caller with no
    session), or in every other build, it is None and every scratch is a
    fresh buffer. Lane arena-session (2026-11-23): was a bracket on the one
    process-wide active arena, left open from the scratch's construction to
    the walk's end, so any other thread's allocations in between took views
    of it."""

    var arena: Optional[UnsafePointer[DeviceArena, MutUntrackedOrigin]]
    #: scratch the AFN arms enqueue work on, kept alive past the pass's wait
    var keep: List[DeviceBuffer[DType.float32]]

    def __init__(out self, owner: Optional[UnsafePointer[DeviceArena, MutUntrackedOrigin]]) raises:
        self.arena = None
        self.keep = List[DeviceBuffer[DType.float32]]()
        comptime if AFN_M3_BWD_ARENA:
            self.arena = owner

    def own(self) -> Optional[UnsafePointer[DeviceArena, MutUntrackedOrigin]]:
        """The handle `_m3_scratch` takes: None unless the define is on and
        the pass has an owner's arena."""
        return self.arena

    def close(mut self) raises:
        """After the pass's wait: every view is done, the owner's arena
        rewinds (no lock, no chunk changes hands)."""
        comptime if AFN_M3_BWD_ARENA:
            if self.arena:
                self.keep = List[DeviceBuffer[DType.float32]]()
                var p = self.arena.value()
                p[].rewind()


@always_inline
def _m3_scratch(
    own: Optional[UnsafePointer[DeviceArena, MutUntrackedOrigin]], ctx: DeviceContext, n: Int
) raises -> DeviceBuffer[DType.float32]:
    """A zero-filled scratch of `n` floats: a view of this pass's own arena
    under MOJOLEARN_AFN_MAMBA3_BWD_ARENA (`own`, from `_AfnM3Arena.own`),
    else `mamba_zeros[False]`."""
    comptime if AFN_M3_BWD_ARENA:
        if own:
            var want = n
            if want < 1:
                want = 1
            var p = own.value()
            var view = p[].take(ctx, want)
            view.enqueue_fill(Float32(0.0))
            return view^
    return mamba_zeros[False](ctx, n)


struct Mamba3PrefillGradients(Movable):
    var x: List[Float32]
    var block_norm_weight: List[Float32]
    var in_proj_weight: List[Float32]
    var dt_bias: List[Float32]
    var B_norm_weight: List[Float32]
    var C_norm_weight: List[Float32]
    var B_bias: List[Float32]
    var C_bias: List[Float32]
    var D: List[Float32]
    var out_proj_weight: List[Float32]

    def __init__(out self):
        self.x = List[Float32]()
        self.block_norm_weight = List[Float32]()
        self.in_proj_weight = List[Float32]()
        self.dt_bias = List[Float32]()
        self.B_norm_weight = List[Float32]()
        self.C_norm_weight = List[Float32]()
        self.B_bias = List[Float32]()
        self.C_bias = List[Float32]()
        self.D = List[Float32]()
        self.out_proj_weight = List[Float32]()


def _mtick(ctx: DeviceContext, on: Bool, mut t: Int, name: String) raises:
    """MOJOLEARN_MAMBA_TIMING (lane/neural-apple2): synchronize, print
    `timing m3bwd.<name> <ms> ms`, advance `t`. A no-op when off."""
    if not on:
        return
    ctx.synchronize()
    var now = Int(perf_counter_ns())
    print("timing m3bwd." + name + " " + String(Float64(now - t) / 1000000.0) + " ms")
    t = now


struct Mamba3DeviceGradients(Movable):
    """The ten gradients of one zero-state prefill VJP, on the device, in
    the public order (x, then the nine weights in forward order). The
    session binding downloads them straight to the caller's arrays;
    `mamba3_tape_backward` downloads them into lists."""
    var x: DeviceBuffer[DType.float32]
    var block_norm_weight: DeviceBuffer[DType.float32]
    var in_proj_weight: DeviceBuffer[DType.float32]
    var dt_bias: DeviceBuffer[DType.float32]
    var B_norm_weight: DeviceBuffer[DType.float32]
    var C_norm_weight: DeviceBuffer[DType.float32]
    var B_bias: DeviceBuffer[DType.float32]
    var C_bias: DeviceBuffer[DType.float32]
    var D: DeviceBuffer[DType.float32]
    var out_proj_weight: DeviceBuffer[DType.float32]

    def __init__(
        out self,
        var x: DeviceBuffer[DType.float32],
        var block_norm_weight: DeviceBuffer[DType.float32],
        var in_proj_weight: DeviceBuffer[DType.float32],
        var dt_bias: DeviceBuffer[DType.float32],
        var B_norm_weight: DeviceBuffer[DType.float32],
        var C_norm_weight: DeviceBuffer[DType.float32],
        var B_bias: DeviceBuffer[DType.float32],
        var C_bias: DeviceBuffer[DType.float32],
        var D: DeviceBuffer[DType.float32],
        var out_proj_weight: DeviceBuffer[DType.float32],
    ):
        self.x = x^
        self.block_norm_weight = block_norm_weight^
        self.in_proj_weight = in_proj_weight^
        self.dt_bias = dt_bias^
        self.B_norm_weight = B_norm_weight^
        self.C_norm_weight = C_norm_weight^
        self.B_bias = B_bias^
        self.C_bias = C_bias^
        self.D = D^
        self.out_proj_weight = out_proj_weight^


# TOMBSTONE: MOJOLEARN_AUTOGRAD_MAMBA3_OFF (the hand Mamba-3 prefill backward glue, mamba3_prefill_backward and mamba3_prefill_backward_on; superseded by the tape) deleted 2026-10-19 by bc0a9a24e; code recoverable at ba37327dc^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MAMBA3_OFF.patch
# (the CPU column keeps the same walk as generator input: mamba/host/mamba3_prefill_chain.mojo)
