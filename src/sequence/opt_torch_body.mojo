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
from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt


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


trait OptSeams:
    """The five rounded statements the Adam element body is written in, at one width W: one element (W = 1, the
    device kernels and the host oracle) or the host's W lanes (training/optimizer_host_rows.mojo `LaneSeams`, whose
    lane statements equal the scalar ones on every bit pattern: training/checks/host_lanes_sqrt_check.mojo). Static
    and inlined: a seam is the statement it names, no call remains in a kernel or a host loop."""
    comptime W: Int

    @staticmethod
    def flush(x: SIMD[DType.float32, Self.W]) -> SIMD[DType.float32, Self.W]: ...

    @staticmethod
    def product(a: SIMD[DType.float32, Self.W], b: SIMD[DType.float32, Self.W]) -> SIMD[DType.float32, Self.W]: ...

    @staticmethod
    def fused(
        a: SIMD[DType.float32, Self.W], b: SIMD[DType.float32, Self.W], c: SIMD[DType.float32, Self.W],
    ) -> SIMD[DType.float32, Self.W]: ...

    @staticmethod
    def root(x: SIMD[DType.float32, Self.W]) -> SIMD[DType.float32, Self.W]: ...

    @staticmethod
    def quotient(a: SIMD[DType.float32, Self.W], b: SIMD[DType.float32, Self.W]) -> SIMD[DType.float32, Self.W]: ...


struct IdenticalSeams(OptSeams):
    """One element, the identical contract's statements (checks/numerics.mojo): the flushed load, the fenced
    product, the pinned fused multiply-add, portable_sqrtf and portable_divf, each flushed."""
    comptime W = 1

    @staticmethod
    @always_inline
    def flush(x: Float32) -> Float32:
        return ftz(x)

    @staticmethod
    @always_inline
    def product(a: Float32, b: Float32) -> Float32:
        return ftz(identical_mul(a, b))

    @staticmethod
    @always_inline
    def fused(a: Float32, b: Float32, c: Float32) -> Float32:
        return _fused[False](a, b, c)

    @staticmethod
    @always_inline
    def root(x: Float32) -> Float32:
        return ftz(identical_sqrt(x))

    @staticmethod
    @always_inline
    def quotient(a: Float32, b: Float32) -> Float32:
        return ftz(identical_div(a, b))


struct FastSeams(OptSeams):
    """One element of a `fast` Apple GPU build: IdenticalSeams with std's fused multiply-add (module note, FAST)."""
    comptime W = 1

    @staticmethod
    @always_inline
    def flush(x: Float32) -> Float32:
        return ftz(x)

    @staticmethod
    @always_inline
    def product(a: Float32, b: Float32) -> Float32:
        return ftz(identical_mul(a, b))

    @staticmethod
    @always_inline
    def fused(a: Float32, b: Float32, c: Float32) -> Float32:
        return _fused[True](a, b, c)

    @staticmethod
    @always_inline
    def root(x: Float32) -> Float32:
        return ftz(identical_sqrt(x))

    @staticmethod
    @always_inline
    def quotient(a: Float32, b: Float32) -> Float32:
        return ftz(identical_div(a, b))


@always_inline
def torch_adam_lanes[S: OptSeams](
    p_in: SIMD[DType.float32, S.W], g_in: SIMD[DType.float32, S.W], m_in: SIMD[DType.float32, S.W],
    v_in: SIMD[DType.float32, S.W], adamw: Bool, weight_decay: Float32, decay_mul: Float32, beta1: Float32,
    c1: Float32, beta2: Float32, c2: Float32, rt_bc2: Float32, eps: Float32, step_size: Float32,
) -> Tuple[
    SIMD[DType.float32, S.W], SIMD[DType.float32, S.W], SIMD[DType.float32, S.W], SIMD[DType.float32, S.W],
    SIMD[DType.float32, S.W],
]:
    """(p', m', v', denom, q) of S.W elements of torch.optim.Adam / AdamW: contract 7.2, seams O1 .. O14, THE ONE
    SPELLING (lane w995, 2026-12-28): the compiled fit's op_opt, a bound optimizer's step and the GradScaler's gated
    step (through `torch_adam_element`), the standalone optimizers' device kernels (training/checks/optimizer.mojo
    adam_update_kernel, its gated form and the out-of-place pair), the host oracle and the host's lane schedule
    (training/optimizer_host_rows.mojo adam_lanes) all run these statements. decay_mul = 1 - lr weight_decay (AdamW),
    c1 = 1 - beta1, c2 = 1 - beta2, rt_bc2 = sqrt(1 - beta2^t), step_size = lr / (1 - beta1^t): host scalars, each
    one rounding (`torch_adam_scalars`), the same on every lane."""
    var g = S.flush(g_in)  # O1
    var p = S.flush(p_in)  # O2
    var mp = S.flush(m_in)  # O3
    var vp = S.flush(v_in)  # O3
    if weight_decay != Float32(0.0):
        if adamw:
            p = S.product(SIMD[DType.float32, S.W](decay_mul), p)  # O4b, DECOUPLED: a PRODUCT on the parameter
        else:
            g = S.fused(SIMD[DType.float32, S.W](weight_decay), p, g)  # O4a, COUPLED: FUSED into the gradient
    var m = S.fused(SIMD[DType.float32, S.W](c1), g, S.product(SIMD[DType.float32, S.W](beta1), mp))  # O5 PRODUCT, O6 FUSED
    var v = S.fused(  # O7, O8 PRODUCTS (the square FIRST), O9 FUSED
        SIMD[DType.float32, S.W](c2), S.product(g, g), S.product(SIMD[DType.float32, S.W](beta2), vp))
    var s = S.root(v)  # O10
    var sd = S.quotient(s, SIMD[DType.float32, S.W](rt_bc2))  # O11
    var dn = S.flush(sd + SIMD[DType.float32, S.W](eps))  # O12, eps OUTSIDE the sqrt
    var q = S.quotient(m, dn)  # O13, a TRUE divide
    return (S.fused(SIMD[DType.float32, S.W](-step_size), q, p), m, v, dn, q)  # O14, FUSED


@always_inline
def torch_adam_element[FAST: Bool](
    p_in: Float32, g_in: Float32, m_in: Float32, v_in: Float32, adamw: Bool, weight_decay: Float32,
    decay_mul: Float32, beta1: Float32, c1: Float32, beta2: Float32, c2: Float32, rt_bc2: Float32, eps: Float32,
    step_size: Float32,
) -> Tuple[Float32, Float32, Float32, Float32, Float32]:
    """(p', m', v', denom, q) of one element of torch.optim.Adam / AdamW: `torch_adam_lanes` at one element (the
    statements, the seams and the bits it had when the body was written here)."""
    comptime if FAST:
        return torch_adam_lanes[FastSeams](
            p_in, g_in, m_in, v_in, adamw, weight_decay, decay_mul, beta1, c1, beta2, c2, rt_bc2, eps, step_size)
    return torch_adam_lanes[IdenticalSeams](
        p_in, g_in, m_in, v_in, adamw, weight_decay, decay_mul, beta1, c1, beta2, c2, rt_bc2, eps, step_size)


@always_inline
def torch_beta_power(base: Float32, t: Int) -> Float32:
    """base^t for a step count t >= 0, THE ONE RULE of every bias correction (lane w995, 2026-12-28): powers by
    squaring, each product the identical contract's and flushed, so the word is a function of (base, t) alone and
    costs about 2 log2(t) products. The standalone optimizers' contract always took it (training/IDENTICAL_OPTIMIZER_
    CONTRACT.md 5.1, DEVIATION 1171; training/checks/optimizer_contract.mojo `pow_int_f32` is this function); the
    compiled fit, a bound optimizer's step, the public optimizers over arrays and the GradScaler's cell kept a
    running product (one product a step, t - 1 roundings in a row), which is another word from step 4 on. No state
    is read: a resumed or replayed step needs no walk over the steps before it."""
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
    scalars `torch_adam_lanes` reads. bc = 1 - beta^t, step_size = lr / bc1, rt_bc2 = sqrt(bc2), each one rounding.
    One body for training/checks/optimizer_contract.mojo step_scalars, sequence/recurrent.mojo opt_scalars,
    autograd/optim.mojo optimizer_scalars and the GradScaler's prepare thread (autograd/amp_ops.mojo)."""
    var b1t = torch_beta_power(beta1, t)
    var b2t = torch_beta_power(beta2, t)
    var bc1 = ftz(Float32(1.0) - b1t)
    var bc2 = ftz(Float32(1.0) - b2t)
    return (b1t, b2t, bc1, bc2, ftz(identical_div(lr, bc1)), ftz(identical_sqrt(bc2)))
