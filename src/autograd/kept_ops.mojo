# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE FORWARD'S INTERMEDIATE, KEPT FOR THE BACKWARD (lane w1194, 2026-12-30; the proof and the count of operations:
# ~/mojolearn-evidence/w1194/backward_reuse.md). An activation whose derivative is written in a word its value is made
# from: the forward stores that word beside the value, the backward reads it where it computed it again.
#
#   activation       the kept word (one a value)      what the backward no longer computes
#   silu             1 + exp(-x)                      exp(-x) (it divides 1 by the word: the logistic function)
#   gelu, tanh form  tanh(k (x + c x^3))              the cubic and the tanh
#   mish             tanh(softplus(x))                exp, log1p and tanh
#
# AN EXPERIMENT, DEFAULT OFF: -D MOJOLEARN_NEURAL_KEEP_INTERMEDIATE=1 (docs/apple-fast/EXPERIMENTS.md, "written, A/B
# owed"). It costs one more buffer of the value's size (4 bytes an element) for every recorded node a gradient flows
# through, held until the tape is reset, and nothing in inference. An `identical` build takes the define: every word of
# the value and of the gradient is the word the build without it stores, so the name carries no FAST (the name it was
# written under, MOJOLEARN_NEURAL_FAST_KEEP_INTERMEDIATE, was a fast-only name on a pass every build may take; renamed by
# the read of lane w1201). It is memory for time and new kernels, so it is no default before its A/B. Without the define
# nothing launches these bodies, so no column compiles a kernel of them.
#
# WHO CALLS IT: autograd/import_api.mojo `imp_unary` (the forward, when it records a value a gradient flows through) and
# autograd/import_rules.mojo `ImportRules.apply` (the backward of a node whose saved.i2 is 1). The bodies' mathematics is
# checks/numerics.mojo's (`identical_*_from`, `identical_*_vjp_from`); one thread an element, no order to declare. The
# activation is a compile-time parameter of the launch (AGENTS.md part 6: no kernel chooses among float formulas by a
# run-time code).
#
# Codes OP_KEPT_FIRST .. OP_KEPT_LAST are the last six of the import family's range (autograd/import_ops.mojo 4600..4619);
# sequence/dispatch.mojo routes them here before that family's own.
from std.sys.compile import is_defined
from sequence.exec_trait import Exec
from sequence.ops import Args, ld, st
from autograd.import_ops import IMP_SILU, IMP_GELU_TANH, IMP_MISH
from checks.numerics import (
    ftz, identical_mul, identical_silu_divisor, identical_silu_from, identical_sigmoid_from, identical_silu_vjp_from,
    identical_gelu_tanh_inner, identical_gelu_tanh_from, identical_gelu_tanh_vjp_from, identical_mish_inner,
    identical_mish_vjp_from,
)

comptime KEEP_INTERMEDIATE = is_defined["MOJOLEARN_NEURAL_KEEP_INTERMEDIATE"]()

comptime OP_KEPT_SILU_FWD = 4614
comptime OP_KEPT_GELU_FWD = 4615
comptime OP_KEPT_MISH_FWD = 4616
comptime OP_KEPT_SILU_VJP = 4617
comptime OP_KEPT_GELU_VJP = 4618
comptime OP_KEPT_MISH_VJP = 4619
comptime OP_KEPT_FIRST = 4614
comptime OP_KEPT_LAST = 4619


def kept_kind(kind: Int) -> Bool:
    """Whether unary kind `kind` (autograd/import_ops.mojo IMP_*) has a word to keep."""
    return kind == IMP_SILU or kind == IMP_GELU_TANH or kind == IMP_MISH


@always_inline
def op_kept_fwd[OP: Int](t: Int, a: Args):
    """p1[t] = the activation of p0[t], p2[t] = its kept word."""
    var x = ld(a.p0, t)
    comptime if OP == OP_KEPT_SILU_FWD:
        var d = identical_silu_divisor(x)
        st(a.p2, t, d)
        st(a.p1, t, identical_silu_from(x, d))
    elif OP == OP_KEPT_GELU_FWD:
        var u = identical_gelu_tanh_inner(x)
        st(a.p2, t, u)
        st(a.p1, t, identical_gelu_tanh_from(x, u))
    else:
        var m = identical_mish_inner(x)
        st(a.p2, t, m)
        st(a.p1, t, identical_mul(x, m))


@always_inline
def op_kept_vjp[OP: Int](t: Int, a: Args):
    """p3[t] = the gradient at element t: p0 the input, p1 the kept words, p2 the upstream."""
    var x = ld(a.p0, t)
    var w = ld(a.p1, t)
    var g = ld(a.p2, t)
    comptime if OP == OP_KEPT_SILU_VJP:
        st(a.p3, t, identical_silu_vjp_from(g, x, ftz(identical_sigmoid_from(x, w))))
    elif OP == OP_KEPT_GELU_VJP:
        st(a.p3, t, identical_gelu_tanh_vjp_from(g, x, w))
    else:
        st(a.p3, t, identical_mish_vjp_from(g, x, w))


@always_inline
def apply_kept[OP: Int](t: Int, a: Args):
    """The OP_KEPT_FIRST..OP_KEPT_LAST codes (sequence/dispatch.mojo)."""
    comptime if OP <= OP_KEPT_MISH_FWD:
        op_kept_fwd[OP](t, a)
    else:
        op_kept_vjp[OP](t, a)


def launch_kept_fwd[E: Exec](mut ex: E, a: Args, kind: Int, n: Int) raises:
    """One launch over n elements: the value into a.p1 and the kept words into a.p2 (`kept_kind(kind)` holds)."""
    if kind == IMP_SILU:
        ex.launch[OP_KEPT_SILU_FWD](a, n)
    elif kind == IMP_GELU_TANH:
        ex.launch[OP_KEPT_GELU_FWD](a, n)
    else:
        ex.launch[OP_KEPT_MISH_FWD](a, n)


def launch_kept_vjp[E: Exec](mut ex: E, a: Args, kind: Int, n: Int) raises:
    """One launch over n elements: the gradient into a.p3 from the input a.p0, the kept words a.p1, the upstream a.p2."""
    if kind == IMP_SILU:
        ex.launch[OP_KEPT_SILU_VJP](a, n)
    elif kind == IMP_GELU_TANH:
        ex.launch[OP_KEPT_GELU_VJP](a, n)
    else:
        ex.launch[OP_KEPT_MISH_VJP](a, n)
