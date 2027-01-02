# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE ELEMENT BODY OF torch.optim.SGD, Adam AND AdamW (lane w605a, 2026-12-22; AGENTS.md "One body per operation").

Before this file the element update of these three optimizers was written twice: the standalone optimizer's
(training/checks/optimizer_oracle.mojo `adam_element_oracle` / `sgd_element_oracle`, training/IDENTICAL_OPTIMIZER_
CONTRACT.md seams O1 .. O14 and S1 .. S5) and the compiled fit's (sequence/ops.mojo op_opt's OPT_SGD / OPT_ADAM /
OPT_ADAMW arms). Both were PyTorch's update term by term (torch 2.14.1 torch/optim/adam.py `_single_tensor_adam`,
sgd.py `_single_tensor_sgd`): L2 weight decay added to the gradient (`grad.add(param, alpha=weight_decay)`), AdamW's
decoupled decay on the parameter (`param.mul_(1 - lr * weight_decay)`), the moments, the bias corrections as host
scalars (step_size = lr / (1 - beta1^t), sqrt(1 - beta2^t)), eps OUTSIDE the square root
(`exp_avg_sq.sqrt() / bias_correction2_sqrt + eps`), SGD's momentum buffer started as the first gradient itself
(`torch.clone(grad)`, no dampening on that step), dampening and nesterov after. They differed only in which product
of each moment's sum is fused: the fit's `fma(beta1, m, (1 - beta1) g)` and `fma(beta2, v, ((1 - beta2) g) g)`, the
contract's `fma(1 - beta1, g, beta1 m)` and `fma(1 - beta2, g g, beta2 v)` (SGD: `fma(mu, buf, (1 - damp) g)` against
`fma(1 - damp, g, mu buf)`). Neither is PyTorch's own rounding (its CPU kernels round `exp_avg.lerp_(grad, 1 - beta1)`
and `mul_(beta2).addcmul_(grad, grad, value=1 - beta2)` without a fused product, its CUDA foreach and fused kernels
otherwise), so PyTorch decides nothing between them; the contract's order is the one with the written seams, the
standalone optimizers' checks and fault arms, and the byte language model's trainer, so it is the one body. The
compiled fit, a bound optimizer's step in the model's library (sequence/model_live_step.mojo), the GradScaler's gated
step (autograd/amp_ops.mojo op_amp_step) and the standalone optimizers now compute the same element update.
BITS CHANGE for the compiled fit's SGD (momentum steps after the first), Adam and AdamW, on every column together.

A body takes typed values and has no load, store, launch or allocation: op_opt loads and stores, the oracle returns.
FAST is sequence/ops.mojo SEQ_FAST_FMA (`fast` on an Apple GPU: one fused multiply-add as every sequence `fma3`); the
standalone optimizers' oracle passes False (it is the identical contract)."""
from std.math import fma
from checks.numerics import (
    GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt,
)
from training.maximize import maximize_negate


@always_inline
def _fused[FAST: Bool](a: Float32, b: Float32, c: Float32) -> Float32:
    """a b + c rounded once (the pinned fused multiply-add of the identical contract; FAST: std's)."""
    comptime if FAST:
        return ftz(fma(a, b, c))
    return ftz(identical_mul_add(a, b, c))


@always_inline
def torch_sgd_element[FAST: Bool](
    p_in: Float32, g_in: Float32, buf_in: Float32, buf_initialized: Bool, momentum: Float32, c_damp: Float32,
    weight_decay: Float32, nesterov: Bool, neg_lr: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """(p', buf', direction) of one element of torch.optim.SGD: contract 7.3, seams S1 .. S5. c_damp = 1 - dampening
    and neg_lr = -lr (host scalars); `buf_initialized` False: the buffer starts as this step's gradient."""
    var g = ftz(g_in)  # S1
    var p = ftz(p_in)  # S2
    if weight_decay != Float32(0.0):
        g = _fused[FAST](weight_decay, p, g)  # S3, FUSED
    var b = ftz(buf_in)
    if momentum != Float32(0.0):
        if not buf_initialized:
            b = g
        else:
            b = _fused[FAST](c_damp, g, ftz(identical_mul(momentum, b)))  # a PRODUCT, then FUSED
        if nesterov:
            g = _fused[FAST](momentum, b, g)  # 7.3c, FUSED
        else:
            g = b
    return (_fused[FAST](neg_lr, g, p), b, g)  # S5, FUSED


trait AdamValue(TrivialRegisterPassable):
    """What the Adam element body computes with: one element (`OneElement`, the device kernels and the host oracle) or
    the host's lanes (training/optimizer_host_rows.mojo `HostLanes`, whose statements equal the scalar ones on every
    bit pattern: training/checks/host_lanes_sqrt_check.mojo). Each method is ONE rounded statement, inlined: no call
    remains in a kernel or a host loop. (The form of ensemble/block_scan.mojo BlockScanElement: the width is the
    implementing type's own, never a word of the trait's signatures.) S is the word of the step's host scalars: float32
    of both, or a binary64 in 64 bits of cde/adam_words.mojo `WideElement` (lane w1475), so the statements below name no
    operation on a scalar but `every` and `against`."""

    comptime S: DType

    @staticmethod
    def every(x: Scalar[Self.S]) -> Self:
        """The host scalar x on every lane."""
        ...

    @staticmethod
    def against(x: Scalar[Self.S]) -> Self:
        """-x on every lane (exact)."""
        ...

    def flushed(self) -> Self:
        """The value with a subnormal flushed to its signed zero (a load)."""
        ...

    def plus(self, rhs: Self) -> Self:
        """The sum, flushed."""
        ...

    def times(self, rhs: Self) -> Self:
        """The product, fenced (no later sum fuses with it), flushed."""
        ...

    def times_plus(self, rhs: Self, addend: Self) -> Self:
        """self rhs + addend, one rounding, flushed."""
        ...

    def root(self) -> Self:
        """The square root, flushed."""
        ...

    def over(self, rhs: Self) -> Self:
        """The quotient (a true division), flushed."""
        ...

    def larger(self, rhs: Self) -> Self:
        """rhs where it is above self or a NaN, else self (torch.maximum of two running squares: one stated select, so
        two equal values keep self's word on every column)."""
        ...


@fieldwise_init
struct OneElement[FAST: Bool](AdamValue):
    """One element, the identical contract's statements (checks/numerics.mojo). FAST (a `fast` build of an Apple GPU):
    std's fused multiply-add in place of the pinned one (module note)."""
    comptime S = DType.float32
    var v: Float32

    @staticmethod
    @always_inline
    def every(x: Float32) -> Self:
        return Self(x)

    @staticmethod
    @always_inline
    def against(x: Float32) -> Self:
        return Self(-x)

    @always_inline
    def flushed(self) -> Self:
        return Self(ftz(self.v))

    @always_inline
    def plus(self, rhs: Self) -> Self:
        return Self(ftz(self.v + rhs.v))

    @always_inline
    def times(self, rhs: Self) -> Self:
        return Self(ftz(identical_mul(self.v, rhs.v)))

    @always_inline
    def times_plus(self, rhs: Self, addend: Self) -> Self:
        return Self(_fused[Self.FAST](self.v, rhs.v, addend.v))

    @always_inline
    def root(self) -> Self:
        return Self(ftz(identical_sqrt(self.v)))

    @always_inline
    def over(self, rhs: Self) -> Self:
        return Self(ftz(identical_div(self.v, rhs.v)))

    @always_inline
    def larger(self, rhs: Self) -> Self:
        return rhs if (rhs.v > self.v or rhs.v != rhs.v) else self


@fieldwise_init
struct AdamStepped[V: AdamValue](TrivialRegisterPassable):
    """What one Adam step leaves of an element (or of the host's lanes)."""
    var p: Self.V
    var m: Self.V
    var v: Self.V
    var denom: Self.V
    var q: Self.V


@always_inline
def _adam_moments[V: AdamValue](
    p_in: V, g_in: V, m_in: V, v_in: V, adamw: Bool, weight_decay: Scalar[V.S], decay_mul: Scalar[V.S],
    beta1: Scalar[V.S], c1: Scalar[V.S], beta2: Scalar[V.S], c2: Scalar[V.S],
) -> Tuple[V, V, V]:
    """Seams O1 .. O9 of `torch_adam_step`: the decayed parameter and the two new moments."""
    var g = g_in.flushed()  # O1
    var p = p_in.flushed()  # O2
    var mp = m_in.flushed()  # O3
    var vp = v_in.flushed()  # O3
    if weight_decay != Scalar[V.S](0):  # (+0 is the word 0 in every S)
        if adamw:
            p = V.every(decay_mul).times(p)  # O4b, DECOUPLED: a PRODUCT on the parameter
        else:
            g = V.every(weight_decay).times_plus(p, g)  # O4a, COUPLED: FUSED into the gradient
    var ms = V.every(beta1).times(mp)  # O5, PRODUCT
    var m = V.every(c1).times_plus(g, ms)  # O6, FUSED
    var g2 = g.times(g)  # O7, PRODUCT (the square FIRST)
    var vs = V.every(beta2).times(vp)  # O8, PRODUCT
    return (p, m, V.every(c2).times_plus(g2, vs))  # O9, FUSED


@always_inline
def _adam_move[V: AdamValue](
    p: V, m: V, square: V, rt_bc2: Scalar[V.S], eps: Scalar[V.S], step_size: Scalar[V.S],
) -> Tuple[V, V, V]:
    """Seams O10 .. O14 of `torch_adam_step`: (p', denom, q) with `square` under the root."""
    var s = square.root()  # O10
    var sd = s.over(V.every(rt_bc2))  # O11
    var dn = sd.plus(V.every(eps))  # O12, eps OUTSIDE the sqrt
    var q = m.over(dn)  # O13, a TRUE divide
    return (V.against(step_size).times_plus(q, p), dn, q)  # O14, FUSED


@always_inline
def torch_adam_step[V: AdamValue](
    p_in: V, g_in: V, m_in: V, v_in: V, adamw: Bool, weight_decay: Scalar[V.S], decay_mul: Scalar[V.S],
    beta1: Scalar[V.S], c1: Scalar[V.S], beta2: Scalar[V.S], c2: Scalar[V.S], rt_bc2: Scalar[V.S], eps: Scalar[V.S],
    step_size: Scalar[V.S],
) -> AdamStepped[V]:
    """(p', m', v', denom, q) of torch.optim.Adam / AdamW: contract 7.2, seams O1 .. O14, THE ONE SPELLING (lane w995,
    2026-12-28): the compiled fit's op_opt, a bound optimizer's step and the GradScaler's gated step (through
    `torch_adam_element`), the standalone optimizers' device kernels (training/checks/optimizer.mojo
    adam_update_kernel, its gated form and the out-of-place pair), the host oracle and the host's lane schedule
    (training/optimizer_host_rows.mojo adam_lanes) all run these statements. decay_mul = 1 - lr weight_decay (AdamW),
    c1 = 1 - beta1, c2 = 1 - beta2, rt_bc2 = sqrt(1 - beta2^t), step_size = lr / (1 - beta1^t): host scalars, each
    one rounding (`torch_adam_scalars`), the same on every lane. The statements stand in two inlined halves, the moments
    and the move, because AMSGrad's step (`torch_amsgrad_step`) puts one select between them."""
    var r = _adam_moments(p_in, g_in, m_in, v_in, adamw, weight_decay, decay_mul, beta1, c1, beta2, c2)
    var moved = _adam_move(r[0], r[1], r[2], rt_bc2, eps, step_size)
    return AdamStepped[V](moved[0], r[1], r[2], moved[1], moved[2])


@always_inline
def torch_amsgrad_step[V: AdamValue](
    p_in: V, g_in: V, m_in: V, v_in: V, vmax_in: V, adamw: Bool, weight_decay: Scalar[V.S], decay_mul: Scalar[V.S],
    beta1: Scalar[V.S], c1: Scalar[V.S], beta2: Scalar[V.S], c2: Scalar[V.S], rt_bc2: Scalar[V.S], eps: Scalar[V.S],
    step_size: Scalar[V.S],
) -> Tuple[V, V, V, V]:
    """(p', m', v', vmax') of torch.optim.Adam / AdamW with amsgrad=True (lane w1047a; torch/optim/adam.py
    `_single_tensor_adam`): `torch_adam_step`'s statements with vmax' = maximum(vmax, v') under the root. Both are sums
    of squares, never -0.0, and `larger` states which word a tie keeps, so the maximum is one word on every column."""
    var r = _adam_moments(p_in, g_in, m_in, v_in, adamw, weight_decay, decay_mul, beta1, c1, beta2, c2)
    var vmax = vmax_in.flushed().larger(r[2])
    var moved = _adam_move(r[0], r[1], vmax, rt_bc2, eps, step_size)
    return (moved[0], r[1], r[2], vmax)


@always_inline
def torch_adam_element[FAST: Bool](
    p_in: Float32, g_in: Float32, m_in: Float32, v_in: Float32, adamw: Bool, weight_decay: Float32,
    decay_mul: Float32, beta1: Float32, c1: Float32, beta2: Float32, c2: Float32, rt_bc2: Float32, eps: Float32,
    step_size: Float32,
) -> Tuple[Float32, Float32, Float32, Float32, Float32]:
    """(p', m', v', denom, q) of one element of torch.optim.Adam / AdamW: `torch_adam_step` at one element."""
    var r = torch_adam_step(
        OneElement[FAST](p_in), OneElement[FAST](g_in), OneElement[FAST](m_in), OneElement[FAST](v_in), adamw,
        weight_decay, decay_mul, beta1, c1, beta2, c2, rt_bc2, eps, step_size)
    return (r.p.v, r.m.v, r.v.v, r.denom.v, r.q.v)


@always_inline
def torch_beta_power(base: Float32, t: Int) -> Float32:
    """base^t for a step count t >= 0, THE ONE RULE of every bias correction (lane w995, 2026-12-28): powers by
    squaring from the count's low bit up, each product the identical contract's and flushed, so the word is a function
    of (base, t) alone and costs about 2 log2(t) products. The standalone optimizers' contract always took it
    (training/IDENTICAL_OPTIMIZER_CONTRACT.md 5.1, DEVIATION 1171; training/checks/optimizer_contract.mojo
    `pow_int_f32` is this function); the compiled fit, a bound optimizer's step, the public optimizers over arrays, the
    GradScaler's cell and LAMB (sequence/lamb_core.mojo lamb_bias) kept a running product (one product a step,
    t - 1 roundings in a row), which is another word from step 4 on. No state is read: a resumed or replayed step needs
    no walk over the steps before it."""
    var acc = Float32(1.0)
    var b = base
    var e = t
    while e > 0:
        if (e & 1) != 0:
            acc = ftz(identical_mul(acc, b))
        b = ftz(identical_mul(b, b))
        e = e >> 1
    return acc


@always_inline
def torch_adam_scalars(
    lr: Float32, beta1: Float32, beta2: Float32, t: Int,
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32]:
    """(beta1^t, beta2^t, bc1, bc2, step_size, rt_bc2) of Adam / AdamW's step t (one-based): contract 7.1, the host
    scalars `torch_adam_step` reads. bc = 1 - beta^t, step_size = lr / bc1, rt_bc2 = sqrt(bc2), each one rounding.
    One body for training/checks/optimizer_contract.mojo step_scalars, sequence/recurrent.mojo opt_scalars,
    autograd/optim.mojo optimizer_scalars and the GradScaler's prepare thread (autograd/amp_ops.mojo)."""
    var b1t = torch_beta_power(beta1, t)
    var b2t = torch_beta_power(beta2, t)
    var bc1 = ftz(Float32(1.0) - b1t)
    var bc2 = ftz(Float32(1.0) - b2t)
    return (b1t, b2t, bc1, bc2, ftz(identical_div(lr, bc1)), ftz(identical_sqrt(bc2)))


# amsgrad=True, one place for every form of the step: over arrays (training/amsgrad_step.mojo and training/host/
# amsgrad_host.mojo), bound to a model (sequence/model_live_amsgrad.mojo, sequence/model_live_host.mojo) and a compiled fit's
# (sequence/ops.mojo op_opt). An `identical` library, on every column, runs `torch_amsgrad_step`; a `fast` one the plain
# float32 element of sequence/ops_fast.mojo.


def amsgrad_step_scalars(lr: Float64, beta1: Float64, beta2: Float64, t: Int) -> Tuple[Float32, Float32]:
    """(lr / (1 - beta1^t), sqrt(1 - beta2^t)) of the one-based step t: Adam's own scalars (`torch_adam_scalars`). Once a
    step."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.ops_fast import amsgrad_scalars
        return amsgrad_scalars(lr, beta1, beta2, t)
    else:
        var s = torch_adam_scalars(Float32(lr), Float32(beta1), Float32(beta2), t)
        return (s[4], s[5])


@always_inline
def amsgrad_element_scalars(
    lr: Float32, weight_decay: Float32, beta1: Float32, beta2: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """(decay_mul, c1, c2) = (1 - lr weight_decay, 1 - beta1, 1 - beta2), each one rounding: the contract's host scalars
    H5 and H6 (training/checks/optimizer_contract.mojo step_scalars' statements), which `amsgrad_update` is handed. Once a
    step (a parameter group) on the host, never a thread: the element formed them itself before the sweep's third pass,
    by these statements, so the words are the same."""
    return (
        ftz(Float32(1.0) - ftz(identical_mul(lr, weight_decay))), ftz(Float32(1.0) - beta1), ftz(Float32(1.0) - beta2),
    )


@always_inline
def amsgrad_update(
    p: Float32, g: Float32, m: Float32, v: Float32, vmax: Float32, adamw: Bool, maximize: Bool, beta1: Float32,
    beta2: Float32, eps: Float32, weight_decay: Float32, lr: Float32, step_size: Float32, rt_bc2: Float32,
    decay_mul: Float32, c1: Float32, c2: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """(p', m', v', v_max') of one element of torch.optim.Adam / AdamW with amsgrad=True. `decay_mul`, `c1` and `c2`:
    `amsgrad_element_scalars`, given (an identical library reads them; a `fast` one forms its own from `lr`)."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.ops_fast import amsgrad_element
        return amsgrad_element(p, g, m, v, vmax, adamw, maximize, beta1, beta2, eps, weight_decay, lr, step_size, rt_bc2)
    else:
        var r = torch_amsgrad_step(
            OneElement[False](p), OneElement[False](maximize_negate(g) if maximize else g), OneElement[False](m),
            OneElement[False](v), OneElement[False](vmax), adamw, weight_decay, decay_mul, beta1, c1, beta2, c2, rt_bc2,
            eps, step_size)
        return (r[0].v, r[1].v, r[2].v, r[3].v)


@always_inline
def amsgrad_update_formed(
    p: Float32, g: Float32, m: Float32, v: Float32, vmax: Float32, adamw: Bool, maximize: Bool, beta1: Float32,
    beta2: Float32, eps: Float32, weight_decay: Float32, lr: Float32, step_size: Float32, rt_bc2: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """`amsgrad_update` with its three scalars formed here, an element: the compiled fit's op_opt arm alone
    (sequence/ops.mojo), whose launch has no word left to hand them in; its Adam arm forms the same three an element.
    A `fast` library's element reads none of them and none is formed."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return amsgrad_update(
            p, g, m, v, vmax, adamw, maximize, beta1, beta2, eps, weight_decay, lr, step_size, rt_bc2, Float32(0.0),
            Float32(0.0), Float32(0.0))
    else:
        var es = amsgrad_element_scalars(lr, weight_decay, beta1, beta2)
        return amsgrad_update(
            p, g, m, v, vmax, adamw, maximize, beta1, beta2, eps, weight_decay, lr, step_size, rt_bc2, es[0], es[1],
            es[2])
