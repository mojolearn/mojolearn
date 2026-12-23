# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LEADING AXES OF A STACK OF MATRIX PRODUCTS (lane w705b, 2026-12-22): numpy.matmul of (..., m, k) by (..., k, n).

A stack is `count` products of one shape. Its request (the linalg table's LIN_OP_GEMM_STACK, gemm/linalg_dispatch.mojo
and gemm/host/linalg_dispatch.mojo) names, for each leading axis of the broadcast, STACK_AXIS_WORDS integers: its
extent, and the MATRICES a and b advance by along it (0: that operand is stretched over the axis). Product t (row-major
over the axes, the last fastest) multiplies matrix `stack_product_at(...)[0]` of a by matrix `[1]` of b and writes
matrix t of the product.

Integers only and no GPU import: the function entry, the host column and the device kernel read this one leaf. State:
none.
"""
from gemm.contract import OP_NN, OP_NT, OP_TN

#: one axis: extent, a's step, b's step (in matrices)
comptime STACK_AXIS_WORDS = 3


def stack_axes_collapsed(extents: List[Int], step_a: List[Int], step_b: List[Int]) -> List[Int]:
    """The axes as STACK_AXIS_WORDS each, those of extent 1 dropped and neighbours that both operands walk as one axis
    joined (a plain stack of any rank is one axis), so a product's position costs one division a remaining axis. Once
    per call; at most the array rank's axes."""
    var words = List[Int]()
    for j in range(len(extents)):  # small-loop(the broadcast's axes)
        var e = extents[j]
        if e == 1:
            continue
        var last = len(words) - STACK_AXIS_WORDS
        if last >= 0 and words[last + 1] == step_a[j] * e and words[last + 2] == step_b[j] * e:
            words[last] *= e
            words[last + 1] = step_a[j]
            words[last + 2] = step_b[j]
        else:
            words.append(e)
            words.append(step_a[j])
            words.append(step_b[j])
    return words^


def stack_request_axes(a: List[Int], p: List[Int]) raises -> List[Int]:
    """The request of LIN_OP_GEMM_STACK checked, on both columns: addresses (product, a, b), params (m, n, k, op, then
    each axis' STACK_AXIS_WORDS); its axes. The function entry made every user-facing refusal (the shapes, the
    broadcast, the zero extents, which never reach here)."""
    if len(a) != 3 or len(p) < 4 or (len(p) - 4) % STACK_AXIS_WORDS != 0:
        raise Error("linalg native ABI: gemm_stack takes 3 addresses (c, a, b) and 4 params (m, n, k, op) with three "
                    + "words an axis")
    if p[0] < 1 or p[1] < 1 or p[2] < 1 or p[0] > 2147483647 or p[1] > 2147483647 or p[2] > 2147483647:
        raise Error("linalg native ABI: gemm_stack takes extents in [1, 2^31 - 1]")
    if p[3] != OP_NN and p[3] != OP_NT and p[3] != OP_TN:
        raise Error("linalg native ABI: gemm_stack takes op 0 (OP_NN), 1 (OP_NT) or 2 (OP_TN)")
    var axes = List[Int](capacity=len(p) - 4)
    for j in range(4, len(p)):  # small-loop(the axes' words)
        axes.append(p[j])
    return axes^


def stack_axes_count(axes: List[Int]) -> Int:
    """The products of the stack: the axes' extents multiplied (1 without an axis)."""
    var count = 1
    for j in range(0, len(axes), STACK_AXIS_WORDS):  # small-loop(the collapsed axes)
        count *= axes[j]
    return count


def stack_axes_matrices(axes: List[Int], which: Int) -> Int:
    """The matrices operand `which` (1 a, 2 b) holds: one past the last position the axes reach."""
    var last = 0
    for j in range(0, len(axes), STACK_AXIS_WORDS):  # small-loop(the collapsed axes)
        last += (axes[j] - 1) * axes[j + which]
    return last + 1


def stack_axes_words(axes: List[Int]) raises -> List[Int32]:
    """The axes as the int32 words the host tasks and the device kernel read (one form for both columns)."""
    var words = List[Int32](capacity=len(axes) + 1)
    for j in range(len(axes)):  # small-loop(the collapsed axes' words)
        if axes[j] > 2147483647:
            raise Error("mojolearn.linalg.matmul: a stack holds at most 2^31 - 1 matrices")
        words.append(Int32(axes[j]))
    if len(words) == 0:
        words.append(Int32(0))  # no axis: one product, the words never read
    return words^


@always_inline
def stack_product_at[o: MutOrigin, //](t: Int, lead: Int, axes: MutPointer[Int32, o]) -> Tuple[Int, Int]:
    """(a's matrix, b's matrix) of product t: t's coordinates over the `lead` axes, last axis fastest, each times the
    operand's step."""
    var rest = t
    var at_a = 0
    var at_b = 0
    for back in range(lead):  # small-loop(the collapsed axes, last first)
        var w = STACK_AXIS_WORDS * (lead - 1 - back)
        var e = Int(axes.unsafe_load(w))
        var c = rest % e
        rest = rest // e
        at_a += c * Int(axes.unsafe_load(w + 1))
        at_b += c * Int(axes.unsafe_load(w + 2))
    return (at_a, at_b)
