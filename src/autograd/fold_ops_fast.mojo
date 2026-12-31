# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE `fast` BODIES OF THE TAPE'S BLOCKED FOLD: a chain of at most 64 adds folded into four sums (lane w1195,
2026-12-30).

Compiled into a build only where it does NOT promise identical bits (`checks/mode_policy.mojo` `FAST_BUILD`), and there
only with its define, an experiment DEFAULT OFF until its A/B (AGENTS.md "Experiments"; docs/apple-fast/EXPERIMENTS.md):

  -D MOJOLEARN_NEURAL_FAST_FOLD_WIDE=1    FOLD_WIDE

Reached by one dispatch each from `_fold_chain` and `_vjp_chain` (autograd/ops.mojo: every leaf, tree level and last
level of a reduction, and a broadcast operand's gradient), `_loss_chain` (autograd/fold_ops.mojo: a reduced loss's leaf)
and `ag_fold_staged_kernel` (autograd/fold_kernels.mojo: the adds over the staged leaf). Their identical bodies are what
they were. An identical build refuses the define (`_fold_chain`).

WHAT CHANGES. The identical chain is s = ((v0 + v1) + v2) + ...: every add waits out the one before it, 64 add latencies
a leaf. Here term k goes into sum k mod 4 and the four are joined as (c0 + c1) + (c2 + c3): 16 + 2. The loads are the
same loads, eight ahead of their adds. The tree (leaves of 64, fan-in 64), the launches and the partials' layout do not
change.

WHY FOUR. A dependent add waits about four cycles on the GPUs (sequence/ops_fast.mojo `gemm_dot_fast` has the same
reason and the same count): four chains keep a thread's adder busy, and eight would hold four more registers a thread
beside the eight loaded words for no further cycle. The count is the same at every size.

WHAT IT DOES TO THE ANSWER. The same terms in another association, so the bits move. A sum of m float32 terms in which
no term passes through more than d rounded adds is within d u / (1 - d u) of sum |v|, u = 2^-24 (Higham, Accuracy and
Stability of Numerical Algorithms, section 4.2). The identical chain has d = m - 1. Here d = ceil(m / 4) - 1 + 2 for
m >= 3 (and 1 for m = 2: an add of +0.0 rounds nothing), which is never above m - 1: 17 against 63 for a leaf of 64;
over a sum of 4,096 terms (two levels) 34 against 126. The bound is smaller, so no precision is given up; a sum whose
partial sums overflow may overflow at another term, as in any reordering.

Self-contained: it imports the sequence ops' leaves and never autograd/ops.mojo; the terms that live there come in as
compile-time functions, so the dispatch adds no import cycle. State: none."""
from std.sys.compile import is_defined
from max.gpu.memory import AddressSpace
from checks.numerics import ftz
from sequence.ops import Args, FP, ld, add

comptime FOLD_WIDE = is_defined["MOJOLEARN_NEURAL_FAST_FOLD_WIDE"]()

#: Words loaded (or terms computed) ahead of their adds: autograd/ops.mojo AG_FOLD_LOADS, two rounds of the four sums.
comptime WIDE_LOADS = 8

#: Term i of a launch, with the arguments in the order the binary VJP's body has and in the order the loss terms' has.
comptime TermAt = def(Int, Args) thin -> Float32
comptime TermOf = def(Args, Int) thin -> Float32


@always_inline
def fold_chain_wide(p: FP, base: Int, stride: Int, count: Int) -> Float32:
    """The sum of p[base + k * stride], k = 0 .. count - 1, in four sums (the module note). count <= 0 gives +0.0."""
    var c0 = Float32(0)
    var c1 = Float32(0)
    var c2 = Float32(0)
    var c3 = Float32(0)
    var k = 0
    while k + WIDE_LOADS <= count:
        var i = base + k * stride
        var v0 = ld(p, i)
        var v1 = ld(p, i + stride)
        var v2 = ld(p, i + 2 * stride)
        var v3 = ld(p, i + 3 * stride)
        var v4 = ld(p, i + 4 * stride)
        var v5 = ld(p, i + 5 * stride)
        var v6 = ld(p, i + 6 * stride)
        var v7 = ld(p, i + 7 * stride)
        c0 = add(c0, v0)
        c1 = add(c1, v1)
        c2 = add(c2, v2)
        c3 = add(c3, v3)
        c0 = add(c0, v4)
        c1 = add(c1, v5)
        c2 = add(c2, v6)
        c3 = add(c3, v7)
        k += WIDE_LOADS
    if k + 4 <= count:
        var i = base + k * stride
        c0 = add(c0, ld(p, i))
        c1 = add(c1, ld(p, i + stride))
        c2 = add(c2, ld(p, i + 2 * stride))
        c3 = add(c3, ld(p, i + 3 * stride))
        k += 4
    # at most three terms are left: sums 0, 1 and 2
    if k < count:
        c0 = add(c0, ld(p, base + k * stride))
    if k + 1 < count:
        c1 = add(c1, ld(p, base + (k + 1) * stride))
    if k + 2 < count:
        c2 = add(c2, ld(p, base + (k + 2) * stride))
    return add(add(c0, c1), add(c2, c3))


@always_inline
def terms_chain_wide[term: TermOf](a: Args, base: Int, stride: Int, count: Int) -> Float32:
    """`fold_chain_wide` over the computed terms term(a, base + k * stride): each group of eight is computed before its
    adds."""
    var c0 = Float32(0)
    var c1 = Float32(0)
    var c2 = Float32(0)
    var c3 = Float32(0)
    var k = 0
    while k + WIDE_LOADS <= count:
        var i = base + k * stride
        var v0 = term(a, i)
        var v1 = term(a, i + stride)
        var v2 = term(a, i + 2 * stride)
        var v3 = term(a, i + 3 * stride)
        var v4 = term(a, i + 4 * stride)
        var v5 = term(a, i + 5 * stride)
        var v6 = term(a, i + 6 * stride)
        var v7 = term(a, i + 7 * stride)
        c0 = add(c0, v0)
        c1 = add(c1, v1)
        c2 = add(c2, v2)
        c3 = add(c3, v3)
        c0 = add(c0, v4)
        c1 = add(c1, v5)
        c2 = add(c2, v6)
        c3 = add(c3, v7)
        k += WIDE_LOADS
    # at most seven terms are left. One site of the term here, not seven: a term's body is inlined at every site (a loss
    # formula, a division), and a kernel's size is what it holds once inlined (AGENTS.md part 6).
    while k < count:
        var v = term(a, base + k * stride)
        var lane = k & 3
        if lane == 0:
            c0 = add(c0, v)
        elif lane == 1:
            c1 = add(c1, v)
        elif lane == 2:
            c2 = add(c2, v)
        else:
            c3 = add(c3, v)
        k += 1
    return add(add(c0, c1), add(c2, c3))


@always_inline
def _flushed[term: TermAt](a: Args, i: Int) -> Float32:
    """The word `_vjp_chain` adds: the term, flushed as a store and a load would flush it."""
    return ftz(term(i, a))


@always_inline
def vjp_chain_wide[term: TermAt](a: Args, base: Int, stride: Int, count: Int) -> Float32:
    """`_vjp_chain`'s terms (autograd/ops.mojo `_bin_vjp_at`, passed in) in four sums."""
    return terms_chain_wide[_flushed[term]](a, base, stride, count)


@always_inline
def fold_staged_wide(
    tile: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED], base: Int, count: Int,
) -> Float32:
    """The staged leaf's words tile[base .. base + count - 1] (flushed when they were staged) in four sums: a word of
    threadgroup memory is read beside its add, as the identical loop does."""
    var c0 = Float32(0)
    var c1 = Float32(0)
    var c2 = Float32(0)
    var c3 = Float32(0)
    var k = 0
    while k + 4 <= count:
        c0 = add(c0, tile[unsafe_offset=base + k])
        c1 = add(c1, tile[unsafe_offset=base + k + 1])
        c2 = add(c2, tile[unsafe_offset=base + k + 2])
        c3 = add(c3, tile[unsafe_offset=base + k + 3])
        k += 4
    if k < count:
        c0 = add(c0, tile[unsafe_offset=base + k])
    if k + 1 < count:
        c1 = add(c1, tile[unsafe_offset=base + k + 1])
    if k + 2 < count:
        c2 = add(c2, tile[unsafe_offset=base + k + 2])
    return add(add(c0, c1), add(c2, c3))
