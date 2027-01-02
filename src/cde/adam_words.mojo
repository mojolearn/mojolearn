# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ADAMW'S ELEMENT OVER THE WORD W (lane w1475; pkpd/width_steps.mojo): float32, or a binary64 in 64 bits. The statements are the library's one
body, sequence/opt_torch_body.mojo `torch_adam_step`, in both widths; here are the float64 value it computes with (`WideElement`), and the host's
numbers of a step: float32's are that file's own (`amsgrad_element_scalars`, `torch_adam_scalars`), float64's the same formulas in the same order
over core/d64_words.mojo, beta^t by squaring (sequence/opt_torch_scalars64.mojo `torch_beta_power64`).

WHY BESIDE the body and not in it: every optimizer's library compiles that file, and none of them computes in float64.

`@always_inline` bodies of values: no launch, no allocation, no state; a second binary that compiles this file holds nothing."""
from core.d64_words import D64, D64_ONE, dadd, ddiv, dfma, dgt, disnan, dmul, dneg, dsqrt, dsub
from sequence.opt_torch_body import AdamValue, amsgrad_element_scalars, torch_adam_element, torch_adam_scalars, torch_adam_step
from sequence.opt_torch_scalars64 import torch_beta_power64


@fieldwise_init
struct WideElement(AdamValue):
    """One element in binary64: each statement rounded once, nothing flushed."""

    comptime S = DType.uint64
    var v: UInt64

    @staticmethod
    @always_inline
    def every(x: UInt64) -> Self:
        return Self(x)

    @staticmethod
    @always_inline
    def against(x: UInt64) -> Self:
        return Self(dneg(x))

    @always_inline
    def flushed(self) -> Self:
        return self

    @always_inline
    def plus(self, rhs: Self) -> Self:
        return Self(dadd(self.v, rhs.v))

    @always_inline
    def times(self, rhs: Self) -> Self:
        return Self(dmul(self.v, rhs.v))

    @always_inline
    def times_plus(self, rhs: Self, addend: Self) -> Self:
        return Self(dfma(self.v, rhs.v, addend.v))

    @always_inline
    def root(self) -> Self:
        return Self(dsqrt(self.v))

    @always_inline
    def over(self, rhs: Self) -> Self:
        return Self(ddiv(self.v, rhs.v))

    @always_inline
    def larger(self, rhs: Self) -> Self:
        return rhs if (dgt(rhs.v, self.v) or disnan(rhs.v)) else self


@always_inline
def adamw_element[W: DType](
    w: Scalar[W], g: Scalar[W], m: Scalar[W], v: Scalar[W], decay: Scalar[W], decay_mul: Scalar[W], beta1: Scalar[W], c1: Scalar[W],
    beta2: Scalar[W], c2: Scalar[W], rt_bc2: Scalar[W], eps: Scalar[W], step_size: Scalar[W],
) -> Tuple[Scalar[W], Scalar[W], Scalar[W]]:
    """(w', m', v') of one weight (`torch_adam_step`'s arguments)."""
    comptime if W == DType.uint64:
        var r = torch_adam_step(
            WideElement(rebind[D64](w)), WideElement(rebind[D64](g)), WideElement(rebind[D64](m)), WideElement(rebind[D64](v)), True,
            rebind[D64](decay), rebind[D64](decay_mul), rebind[D64](beta1), rebind[D64](c1), rebind[D64](beta2), rebind[D64](c2),
            rebind[D64](rt_bc2), rebind[D64](eps), rebind[D64](step_size))
        return (rebind[Scalar[W]](r.p.v), rebind[Scalar[W]](r.m.v), rebind[Scalar[W]](r.v.v))
    else:
        var r = torch_adam_element[False](
            rebind[Float32](w), rebind[Float32](g), rebind[Float32](m), rebind[Float32](v), True, rebind[Float32](decay),
            rebind[Float32](decay_mul), rebind[Float32](beta1), rebind[Float32](c1), rebind[Float32](beta2), rebind[Float32](c2),
            rebind[Float32](rt_bc2), rebind[Float32](eps), rebind[Float32](step_size))
        return (rebind[Scalar[W]](r[0]), rebind[Scalar[W]](r[1]), rebind[Scalar[W]](r[2]))


@always_inline
def adamw_fixed[W: DType](rate: Scalar[W], decay: Scalar[W], beta1: Scalar[W], beta2: Scalar[W]) -> Tuple[Scalar[W], Scalar[W], Scalar[W]]:
    """(1 - rate decay, 1 - beta1, 1 - beta2): once a fit, on the host."""
    comptime if W == DType.uint64:
        return (rebind[Scalar[W]](dsub(D64_ONE, dmul(rebind[D64](rate), rebind[D64](decay)))),
                rebind[Scalar[W]](dsub(D64_ONE, rebind[D64](beta1))), rebind[Scalar[W]](dsub(D64_ONE, rebind[D64](beta2))))
    else:
        var r = amsgrad_element_scalars(rebind[Float32](rate), rebind[Float32](decay), rebind[Float32](beta1), rebind[Float32](beta2))
        return (rebind[Scalar[W]](r[0]), rebind[Scalar[W]](r[1]), rebind[Scalar[W]](r[2]))


@always_inline
def adamw_of_step[W: DType](rate: Scalar[W], beta1: Scalar[W], beta2: Scalar[W], t: Int) -> Tuple[Scalar[W], Scalar[W]]:
    """(rate / (1 - beta1^t), root(1 - beta2^t)) of the one-based step t: on the host."""
    comptime if W == DType.uint64:
        return (rebind[Scalar[W]](ddiv(rebind[D64](rate), dsub(D64_ONE, torch_beta_power64(rebind[D64](beta1), t)))),
                rebind[Scalar[W]](dsqrt(dsub(D64_ONE, torch_beta_power64(rebind[D64](beta2), t)))))
    else:
        var s = torch_adam_scalars(rebind[Float32](rate), rebind[Float32](beta1), rebind[Float32](beta2), t)
        return (rebind[Scalar[W]](s[4]), rebind[Scalar[W]](s[5]))
