# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FAST-only block reductions of the SMO block solve (Apple; `fast_block_solve.mojo`).

The block solve spends each inner iteration in arg-reductions over the working
set. These fold the 32 lanes of a warp, then the warps, with `shuffle_xor`
butterflies (the second over the warp slots, log2(warps) steps, every warp
redundantly, no broadcast), fold the `f_u` argmin and the `f_max` argmax in one
pass, and take their shared slots from the caller, so each call site owns
distinct memory and needs no trailing barrier: the next write to a slot is
always behind a later barrier that every reader has passed.

The order is the grid solve's (value, then the smaller key; keys are unique for
real elements) with the element position as a last tie-break, which only
padding reaches: the same element wins.
"""

from max.gpu import WARP_SIZE, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.primitives.id import lane_id
from max.gpu.primitives.warp import shuffle_xor
from max.gpu.sync import barrier


@always_inline
def fast_beats[
    MAX: Bool
](ov: Float32, ok: Int32, op: Int32, mv: Float32, mk: Int32, mp: Int32) -> Bool:
    """Does (ov, ok, op) beat (mv, mk, mp)? Value, then smaller key, then
    smaller position (only padding ties on value and key)."""
    var tie = ov == mv and (ok < mk or (ok == mk and op < mp))
    comptime if MAX:
        return ov > mv or tie
    else:
        return ov < mv or tie


@always_inline
def _warp_fold2[
    STEPS_TO: Int
](
    mut nv: Float32, mut nk: Int32, mut nt: Int32,
    mut xv: Float32, mut xk: Int32, mut xt: Int32,
):
    """Butterfly over offsets 1 .. STEPS_TO/2: min triple and max triple
    folded together (independent chains, interleaved)."""
    comptime for s in range(6):
        comptime off = 1 << s
        comptime if off < STEPS_TO:
            var anv = shuffle_xor(nv, UInt32(off))
            var ank = shuffle_xor(nk, UInt32(off))
            var ant = shuffle_xor(nt, UInt32(off))
            var axv = shuffle_xor(xv, UInt32(off))
            var axk = shuffle_xor(xk, UInt32(off))
            var axt = shuffle_xor(xt, UInt32(off))
            if fast_beats[False](anv, ank, ant, nv, nk, nt):
                nv = anv
                nk = ank
                nt = ant
            if fast_beats[True](axv, axk, axt, xv, xk, xt):
                xv = axv
                xk = axk
                xt = axt


@always_inline
def _warp_fold1[
    MAX: Bool, STEPS_TO: Int
](mut v: Float32, mut k: Int32, mut t: Int32):
    comptime for s in range(6):
        comptime off = 1 << s
        comptime if off < STEPS_TO:
            var ov = shuffle_xor(v, UInt32(off))
            var ok = shuffle_xor(k, UInt32(off))
            var ot = shuffle_xor(t, UInt32(off))
            if fast_beats[MAX](ov, ok, ot, v, k, t):
                v = ov
                k = ok
                t = ot


@always_inline
def fast_argmin_argmax[
    o1: MutOrigin, o2: MutOrigin, o3: MutOrigin, //, block_size: Int
](
    vmin: Float32,
    kmin: Int32,
    pmin: Int32,
    vmax: Float32,
    kmax: Int32,
    pmax: Int32,
    sv: MutPointer[Float32, o1, address_space = AddressSpace.SHARED],
    sk: MutPointer[Int32, o2, address_space = AddressSpace.SHARED],
    st: MutPointer[Int32, o3, address_space = AddressSpace.SHARED],
) -> Tuple[Float32, Int32, Float32]:
    """(f_u, the position of f_u, f_max) to every thread. `sv`, `sk`, `st`
    hold 2 * block_size / WARP_SIZE slots owned by this call site."""
    comptime WARPS = block_size // WARP_SIZE
    var tid = Int(thread_idx.x)
    var nv = vmin
    var nk = kmin
    var nt = pmin
    var xv = vmax
    var xk = kmax
    var xt = pmax
    _warp_fold2[WARP_SIZE](nv, nk, nt, xv, xk, xt)
    var lane = Int(lane_id())
    if lane == 0:
        var w = tid // WARP_SIZE
        sv[unsafe_offset=w] = nv
        sk[unsafe_offset=w] = nk
        st[unsafe_offset=w] = nt
        sv[unsafe_offset=WARPS + w] = xv
        sk[unsafe_offset=WARPS + w] = xk
        st[unsafe_offset=WARPS + w] = xt
    barrier()
    var j = lane % WARPS
    nv = sv[unsafe_offset=j]
    nk = sk[unsafe_offset=j]
    nt = st[unsafe_offset=j]
    xv = sv[unsafe_offset=WARPS + j]
    xk = sk[unsafe_offset=WARPS + j]
    xt = st[unsafe_offset=WARPS + j]
    _warp_fold2[WARPS](nv, nk, nt, xv, xk, xt)
    return (nv, nt, xv)


@always_inline
def fast_argmax[
    o1: MutOrigin, o2: MutOrigin, o3: MutOrigin, //, block_size: Int
](
    value: Float32,
    key: Int32,
    pos: Int32,
    sv: MutPointer[Float32, o1, address_space = AddressSpace.SHARED],
    sk: MutPointer[Int32, o2, address_space = AddressSpace.SHARED],
    st: MutPointer[Int32, o3, address_space = AddressSpace.SHARED],
) -> Int:
    """The position of the argmax to every thread; `block_size / WARP_SIZE`
    slots owned by this call site."""
    comptime WARPS = block_size // WARP_SIZE
    var tid = Int(thread_idx.x)
    var v = value
    var k = key
    var t = pos
    _warp_fold1[True, WARP_SIZE](v, k, t)
    var lane = Int(lane_id())
    if lane == 0:
        var w = tid // WARP_SIZE
        sv[unsafe_offset=w] = v
        sk[unsafe_offset=w] = k
        st[unsafe_offset=w] = t
    barrier()
    var j = lane % WARPS
    v = sv[unsafe_offset=j]
    k = sk[unsafe_offset=j]
    t = st[unsafe_offset=j]
    _warp_fold1[True, WARPS](v, k, t)
    return Int(t)
