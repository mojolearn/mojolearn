# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The shared parts of the Mamba-3 backward S17 chunk-end tail checks: the
operand generator, the dACS fill, the FNV-1a 64 digest and the float64
restatement of every `d_dacs_rec` cell with its bound.

Two checks use it, so the reference arithmetic has one spelling:
mamba/checks/mamba3_s17_tail_tree_check.mojo (the host column: the operands
kernel's cell in a loop on a CPU context, the tail inside the cell) and
mamba/checks/mamba3_s17_device_tail_check.mojo (a device column: the product
entry `mamba3_backward_s17_operands_into`, which launches the operands kernel
and `mamba3_s17_tail_tree_kernel`). The reference is the mathematics of the
S17 term in float64, written from mamba/IDENTICAL_MAMBA3_CONTRACT.md
"Backward S17 chunk-end tail", not from the kernels' code: the terms are the
same, the order is not, and a dropped, doubled or misplaced term (a chunk's
tail on the wrong token, a lane or a chunk lost) is far outside the bound.

Layouts (row = (bb x l + token) x nh + h; the kernels' own):
  k, q [row][n], v, d_y [row][p], dacs [(bb x nh + h) x nc + c][j],
  states, d_states [((bb x nc + c) x nh + h) x M3_HEADDIM + p][n].
"""
from std.math import exp
from std.memory import bitcast

from mamba.checks.mamba3_fixture import M3_D_STATE, M3_HEADDIM

#: the bound on |column - float64| as a fraction of the sum of absolute terms.
#: A float32 chain of T fused steps is within about T x 2^-24 of the exact
#: sum relative to that scale; the tail's lane chains are (qs + 1) x
#: M3_HEADDIM steps (4,160 at qs = 64: 2.5e-4 worst case) before the
#: 7-level tree, and the serial order (deleted) was (qs + 1) x M3_HEADDIM x
#: M3_D_STATE = 40,960 steps at qs = 4 (2.4e-3 worst case, about sqrt(T) x
#: 2^-24 = 1.2e-5 typical). 1e-3 passes both orders and fails a dropped or
#: doubled term (one term of 40,960 equal ones is 2.4e-5; the operands here
#: are spread over [-1, 1), so a lost chunk or lane is far over).
comptime S17_TOL: Float64 = 1e-3


def s17_next(mut state: UInt64) -> Float32:
    """A fixed 32-bit LCG mapped to [-1, 1) on a 2^-23 grid."""
    state = (state * UInt64(1664525) + UInt64(1013904223)) & UInt64(0xFFFFFFFF)
    var top = Int(state >> UInt64(8))
    return Float32(top) / Float32(8388608.0) - Float32(1.0)


def s17_fill(dst: MutPointer[Float32, MutAnyOrigin], count: Int, mut state: UInt64):
    """`count` generator values into `dst`, the state carried across calls."""
    for i in range(count):
        dst.unsafe_store(i, s17_next(state))


def s17_fill_dacs(dacs: MutPointer[Float32, MutAnyOrigin], runs: Int, qs: Int):
    """dACS, a chunk-local inclusive cumsum of negative steps: `runs` =
    b x nh x nc runs of qs cells."""
    for cell in range(runs):
        var run = Float32(0.0)
        for j in range(qs):
            run = run - Float32(0.03125) * Float32(1 + ((cell + j) % 3))
            dacs.unsafe_store(cell * qs + j, run)


def s17_fnv(src: MutPointer[Float32, MutAnyOrigin], count: Int) -> UInt64:
    """FNV-1a 64 over the float32 words, ascending."""
    var hash = UInt64(14695981039346656037)
    for i in range(count):
        hash = (hash ^ UInt64(bitcast[DType.uint32](src.unsafe_load(i)))) * UInt64(1099511628211)
    return hash


def s17_reference_bad(
    rec: MutPointer[Float32, MutAnyOrigin],
    k: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    states: MutPointer[Float32, MutAnyOrigin],
    d_states: MutPointer[Float32, MutAnyOrigin],
    b: Int,
    l: Int,
    nh: Int,
    qs: Int,
) -> Int:
    """The number of `d_dacs_rec` cells (`rec`, b x l x nh) outside the bound
    around their float64 sum, each printed:

      d_dacs_rec[row] = - sum_p v[row][p] x dec x sum_n d_states[c+1][p][n] x k[row][n]
                        + (at the chunk's last token, or the row's last token)
                          sum_j sum_p sum_n d_states[c+1][p][n] x v[j][p] x k[j][n] x exp(last - dacs[j])
                          + sum_p sum_n d_states[c+1][p][n] x states[c][p][n] x exp(last)

    with dec = exp(last - dacs[token]), last = dacs[c][qs - 1], j over the
    chunk's tokens below l. The last chunk carries no state (c + 1 = nc), so
    every cell of it must be exactly zero."""
    var nc = (l + qs - 1) // qs
    var bad = 0
    for th in range(b * l * nh):
        var h = th % nh
        var token = (th // nh) % l
        var bb = th // (nh * l)
        var c = token // qs
        var inner = token % qs
        var base = ((bb * nh + h) * nc + c) * qs
        var last = Float64(dacs.unsafe_load(base + qs - 1))
        var dec = exp(last - Float64(dacs.unsafe_load(base + inner)))
        var has_carry = c + 1 < nc
        var carry_base = ((bb * nc + c + 1) * nh + h) * M3_HEADDIM
        var state_base = ((bb * nc + c) * nh + h) * M3_HEADDIM
        var total = Float64(0.0)
        var scale = Float64(0.0)
        var tail = Float64(0.0)
        if has_carry:
            for p in range(M3_HEADDIM):
                var dv = Float64(0.0)
                for n in range(M3_D_STATE):
                    dv += Float64(d_states.unsafe_load((carry_base + p) * M3_D_STATE + n)) * Float64(k.unsafe_load(th * M3_D_STATE + n))
                var term = dv * dec * Float64(v.unsafe_load(th * M3_HEADDIM + p))
                total -= term
                scale += abs(term)
            if inner == qs - 1 or token == l - 1:
                for j in range(qs):
                    var tj = c * qs + j
                    if tj < l:
                        var de = exp(last - Float64(dacs.unsafe_load(base + j)))
                        var row = (bb * l + tj) * nh + h
                        for p in range(M3_HEADDIM):
                            for n in range(M3_D_STATE):
                                var term = (
                                    Float64(d_states.unsafe_load((carry_base + p) * M3_D_STATE + n))
                                    * Float64(v.unsafe_load(row * M3_HEADDIM + p))
                                    * Float64(k.unsafe_load(row * M3_D_STATE + n))
                                    * de
                                )
                                tail += term
                                scale += abs(term)
                var el = exp(last)
                for p in range(M3_HEADDIM):
                    for n in range(M3_D_STATE):
                        var term = (
                            Float64(d_states.unsafe_load((carry_base + p) * M3_D_STATE + n))
                            * Float64(states.unsafe_load((state_base + p) * M3_D_STATE + n))
                            * el
                        )
                        tail += term
                        scale += abs(term)
        var want = total + tail
        var got = Float64(rec.unsafe_load(th))
        var bound = S17_TOL * scale
        if not has_carry and got != 0.0:
            print("FAIL last-chunk cell", th, "carries no state and must be zero, got", got)
            bad += 1
        elif abs(got - want) > bound:
            print("FAIL cell", th, "token", token, "head", h, "got", got, "float64", want, "bound", bound)
            bad += 1
    return bad
