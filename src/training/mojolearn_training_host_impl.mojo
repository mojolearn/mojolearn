# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed code moved word for word from bindings/_mojolearn_training_host.mojo."""
from std.os import abort
from core.hostptr import f32_ptr, i32_ptr, read_f32, read_i32
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from training.checks.loss_oracle import (
    REDUCTION_MEAN,
    REDUCTION_NONE,
    REDUCTION_SUM,
    CeConfig,
    ce_backward_oracle,
    ce_forward_oracle,
)
from training.maximize import maximize_negate
from training.checks.optimizer_oracle import (
    OPT_ADAM,
    OPT_ADAMW,
    OPT_SGD,
    OptimizerConfig,
    clip_grad_norm_oracle,
    microbatch_split_is_identical,
    optimizer_step_oracle,
    refuse_nonfinite_scalar,
)
from training.host.samba_ops_oracle import (
    host_samba_accumulate,
    host_samba_embedding_backward,
    host_samba_embedding_forward,
    host_samba_linear_backward,
    host_samba_linear_forward,
    host_samba_rms_norm_backward,
    host_samba_rms_norm_forward,
)
from training.checks.chunked_lm_head_oracle import (
    chunked_lm_head_v2_oracle,
    chunked_lm_head_v2_oracle_forward,
)
from core.neural_context import process_ctx
from core.philox_neural import neural_rng_host, neural_rng_host_direct
from core.host_column import HOST_COLUMN
from training.host.mlp_oracle import MLP_ORACLE_HOST_SABOTAGE
from training.neural_identical_experiments import IDN_CHUNKED_LM_HEAD_V2
from gemm.contract import CONTRACT_K_LEAF_MIN


def _host_offsets(offsets_ptr: MutPointer[Int32, MutUntrackedOrigin], n_tensors: Int) raises -> List[Int]:
    """`_offsets_from_ptr`, `training/estimator.mojo:131`, in its words."""
    if n_tensors < 1:
        raise Error(
            String("mojolearn training: n_tensors must be at least 1, got ")
            + String(n_tensors)
        )
    var offsets = List[Int]()
    for j in range(n_tensors + 1):
        offsets.append(Int(offsets_ptr[unsafe_offset=j]))
    if offsets[0] != 0:
        raise Error(
            String("mojolearn training: offsets[0] is ")
            + String(offsets[0])
            + String(", must be 0 (offsets index the flat buffer from its")
            + String(" first element)")
        )
    for j in range(n_tensors):
        var count = offsets[j + 1] - offsets[j]
        if count < 1:
            raise Error(
                String("mojolearn training: tensor ")
                + String(j)
                + String(" spans ")
                + String(count)
                + String(" elements (offsets ")
                + String(offsets[j])
                + String(" .. ")
                + String(offsets[j + 1])
                + String("); offsets must be strictly ascending and an empty")
                + String(" tensor is REFUSED, not skipped")
            )
    return offsets^


def _host_refuse_hyperparameters(cfg: OptimizerConfig) raises:
    """`_refuse_hyperparameters`, `training/estimator.mojo:186`."""
    refuse_nonfinite_scalar(String("lr"), cfg.lr)
    refuse_nonfinite_scalar(String("beta1"), cfg.beta1)
    refuse_nonfinite_scalar(String("beta2"), cfg.beta2)
    refuse_nonfinite_scalar(String("eps"), cfg.eps)
    refuse_nonfinite_scalar(String("weight_decay"), cfg.weight_decay)
    refuse_nonfinite_scalar(String("momentum"), cfg.momentum)
    refuse_nonfinite_scalar(String("dampening"), cfg.dampening)
    refuse_nonfinite_scalar(String("max_norm"), cfg.max_norm)
    if cfg.kind != OPT_SGD:
        if cfg.beta1 < Float32(0.0) or cfg.beta1 >= Float32(1.0):
            raise Error(
                String("mojolearn training: beta1 must be in [0, 1), got ")
                + String(cfg.beta1)
                + String(" (at beta1 = 1 the bias correction 1 - beta1^t is")
                + String(" exactly 0 and step_scalars divides by it)")
            )
        if cfg.beta2 < Float32(0.0) or cfg.beta2 >= Float32(1.0):
            raise Error(
                String("mojolearn training: beta2 must be in [0, 1), got ")
                + String(cfg.beta2)
            )
        if cfg.eps < Float32(0.0):
            raise Error(
                String("mojolearn training: eps must be >= 0, got ")
                + String(cfg.eps)
            )


def _write_f32(values: List[Float32], dst: MutPointer[Float32, MutUntrackedOrigin]):
    for i in range(len(values)):
        dst[unsafe_offset=i] = values[i]


def neural_rng_host_into(
    a0: Int, a1: Int, n: Int, offset: Int, seed_lo: Int, seed_hi: Int, stream_id: Int, kind: Int,
    pa: Float32, pb: Float32,
) raises -> Int:
    var count = 0
    comptime if HOST_COLUMN:
        # lane r8-go-py-audit (round 8 Go SIGSEGV): the host column draws with no context
        # (core/philox_neural.mojo `neural_rng_host_direct`: two Generators on two threads shared this slot's one
        # context, off the process lock)
        count = neural_rng_host_direct(f32_ptr(a0), f32_ptr(a1), n, offset, seed_lo, seed_hi, stream_id, kind, pa, pb)
    else:
        # the process-lifetime context of this binding (core/neural_context.mojo), not one per call
        var ctx = process_ctx["MojolearnTrainingHostRngContextV1"]()
        count = neural_rng_host(
            ctx, f32_ptr(a0), f32_ptr(a1), n, offset, seed_lo, seed_hi,
            stream_id, kind, pa, pb,
        )
    return count


def clip_grad_norm_host_into(gp: MutPointer[Float32, MutUntrackedOrigin], op: MutPointer[Int32, MutUntrackedOrigin], fp: MutPointer[Float32, MutUntrackedOrigin], n_tensors: Int, max_norm: Float32, refuse_nonfinite: Bool = True) raises -> Int:
    # lane w642 (N4): refuse_nonfinite False is clip_grad_norm_'s error_if_nonfinite=False (torch's default)
    var n_total = 0
    if max_norm <= Float32(0.0):
        raise Error(
            String("mojolearn training: max_norm must be > 0, got ")
            + String(max_norm)
            + String("; this entry point IS the clip, and 'no clipping' is")
            + String(" spelled by not calling it (the optimizer step takes")
            + String(" max_norm <= 0 as OFF because it has another job)")
        )
    refuse_nonfinite_scalar(String("max_norm"), max_norm)
    var offsets = _host_offsets(op, n_tensors)
    n_total = offsets[n_tensors]
    var grads = List[Float32](length=n_total, fill=Float32(0.0))
    for i in range(n_total):
        grads[i] = gp[unsafe_offset=i]
    var sumsq = List[Float32]()
    var norms = List[Float32]()
    var total = List[Float32]()
    _ = clip_grad_norm_oracle(grads, offsets, max_norm, sumsq, norms, total, refuse_nonfinite)
    for i in range(n_total):
        gp[unsafe_offset=i] = grads[i]
    fp[unsafe_offset=0] = total[1]
    fp[unsafe_offset=1] = total[2]
    return n_total


# TOMBSTONE: mlp_sum_rows_host_into, mlp_relu_backward_host_into, mlp_bias_activation_host_into (the CPU column's small-MLP primitive entries) deleted 2026-11-09 by lane/m2-neural-leftovers; code recoverable at 0ce88411d3.
# Restore: git apply experiments/removed/M2_SMALL_MLP_PRIMITIVES.patch


def ce_loss_host_into(
    lp: MutPointer[Float32, MutUntrackedOrigin], rp: Optional[MutPointer[Float32, MutUntrackedOrigin]], dp: MutPointer[Float32, MutUntrackedOrigin], x_address: Int, t_address: Int, n_rows: Int, vocab: Int,
    ignore_index: Int, reduction: Int, num_items: Int, want_grad: Int, label_smoothing: Float32,
) raises -> Int:
    var count = 0
    if reduction != REDUCTION_NONE:
        if reduction != REDUCTION_SUM and reduction != REDUCTION_MEAN:
            raise Error(
                String("mojolearn training: reduction must be 0 (none), 1")
                + String(" (sum) or 2 (mean), got ")
                + String(reduction)
            )
    if want_grad != 0 and reduction == REDUCTION_NONE:
        raise Error(
            String("mojolearn training: REDUCTION_NONE has no backward")
            + String("; ask for a gradient with")
            + String(" reduction 'sum' or 'mean'")
        )
    if n_rows < 1:
        raise Error(
            String("mojolearn training: n_rows must be at least 1, got ")
            + String(n_rows)
        )
    if vocab < 1:
        raise Error(
            String("mojolearn training: vocab must be at least 1, got ")
            + String(vocab)
        )
    var cfg = CeConfig(vocab, ignore_index, reduction, label_smoothing, num_items)
    var logits = read_f32(x_address, n_rows * vocab)
    var targets = read_i32(t_address, n_rows)
    var st = ce_forward_oracle(logits, targets, cfg)
    count = st.count
    if want_grad != 0:
        ce_backward_oracle(st, targets, cfg)
    if rp:  # row N118: no row buffer (None: SUM or MEAN) is not written
        var row_out = rp.value()
        for i in range(n_rows):
            row_out[unsafe_offset=i] = st.row[i]
    if reduction != REDUCTION_NONE:
        lp[unsafe_offset=0] = st.loss[0]
    else:
        lp[unsafe_offset=0] = Float32(0.0)
    if want_grad != 0:
        for i in range(n_rows * vocab):
            dp[unsafe_offset=i] = st.dlogits[i]
    return count


def optimizer_step_host_into(
    pp: MutPointer[Float32, MutUntrackedOrigin], gp: MutPointer[Float32, MutUntrackedOrigin], mp: MutPointer[Float32, MutUntrackedOrigin], vp: MutPointer[Float32, MutUntrackedOrigin], op: MutPointer[Int32, MutUntrackedOrigin], ip: MutPointer[Int32, MutUntrackedOrigin], fp: MutPointer[Float32, MutUntrackedOrigin],
    n_tensors: Int, kind: Int, t: Int, nesterov: Int, lr: Float32, beta1: Float32, beta2: Float32,
    eps: Float32, weight_decay: Float32, momentum: Float32, dampening: Float32, max_norm: Float32,
    maximize: Bool,
) raises -> Int:
    var n_total = 0
    if kind != OPT_SGD and kind != OPT_ADAM and kind != OPT_ADAMW:
        raise Error(
            String("mojolearn training: kind must be 0 (SGD), 1 (Adam) or 2")
            + String(" (AdamW), got ")
            + String(kind)
        )
    if t < 1:
        raise Error(
            String("mojolearn training: t is ONE-BASED and the first step of")
            + String(" a run is t = 1, got ")
            + String(t)
            + String(" (at t = 0 the bias correction 1 - beta^0 is exactly 0")
            + String(" and step_scalars divides by it)")
        )
    var offsets = _host_offsets(op, n_tensors)
    n_total = offsets[n_tensors]
    var cfg = OptimizerConfig(
        kind, lr, beta1, beta2, eps, weight_decay, momentum, dampening,
        nesterov != 0, max_norm,
    )
    _host_refuse_hyperparameters(cfg)
    var param = List[Float32](length=n_total, fill=Float32(0.0))
    var grad = List[Float32](length=n_total, fill=Float32(0.0))
    var m_state = List[Float32](length=n_total, fill=Float32(0.0))
    var v_state = List[Float32](length=n_total, fill=Float32(0.0))
    for i in range(n_total):
        param[i] = pp[unsafe_offset=i]
        grad[i] = maximize_negate(gp[unsafe_offset=i]) if maximize else gp[unsafe_offset=i]
        m_state[i] = mp[unsafe_offset=i]
        v_state[i] = vp[unsafe_offset=i]
    var buf_initialized = List[Bool]()
    for j in range(n_tensors):
        buf_initialized.append(ip[unsafe_offset=j] != Int32(0))
    var stages = optimizer_step_oracle(
        param, grad, m_state, v_state, buf_initialized, offsets, cfg, t
    )
    for i in range(n_total):
        pp[unsafe_offset=i] = param[i]
        mp[unsafe_offset=i] = m_state[i]
        vp[unsafe_offset=i] = v_state[i]
    if max_norm > Float32(0.0):
        for i in range(n_total):
            gp[unsafe_offset=i] = maximize_negate(grad[i]) if maximize else grad[i]
    for j in range(n_tensors):
        ip[unsafe_offset=j] = Int32(1) if buf_initialized[j] else Int32(0)
    fp[unsafe_offset=0] = Float32(0.0)
    fp[unsafe_offset=1] = Float32(0.0)
    fp[unsafe_offset=2] = Float32(0.0)
    if max_norm > Float32(0.0):
        fp[unsafe_offset=0] = Float32(1.0)
        fp[unsafe_offset=1] = stages.clip_total[1]
        fp[unsafe_offset=2] = stages.clip_total[2]
    return n_total


def embedding_forward_host_into(a: List[Int], n_positions: Int, vocab: Int, width: Int) raises -> Int:
    var count = 0
    if n_positions < 1 or vocab < 1 or width < 1:
        raise Error("mojolearn samba ops: embedding shape must be positive")
    var y = host_samba_embedding_forward(
        read_f32(a[1], vocab * width), read_i32(a[2], n_positions),
        n_positions, vocab, width,
    )
    _write_f32(y, f32_ptr(a[0]))
    count = n_positions * width
    return count


def embedding_backward_host_into(a: List[Int], n_positions: Int, vocab: Int, width: Int) raises -> Int:
    var count = 0
    if n_positions < 1 or vocab < 1 or width < 1:
        raise Error("mojolearn samba ops: embedding shape must be positive")
    var dw = host_samba_embedding_backward(
        read_f32(a[1], n_positions * width), read_i32(a[2], n_positions),
        n_positions, vocab, width,
    )
    _write_f32(dw, f32_ptr(a[0]))
    count = vocab * width
    return count


def rms_norm_forward_host_into(a: List[Int], m: Int, dm: Int, eps: Float32) raises -> Int:
    var count = 0
    if m < 1 or dm < 1:
        raise Error("mojolearn samba ops: rms_norm shape must be positive")
    var y = host_samba_rms_norm_forward(
        read_f32(a[1], m * dm), read_f32(a[2], dm), m, dm, eps
    )
    _write_f32(y, f32_ptr(a[0]))
    count = m * dm
    return count


def rms_norm_backward_host_into(a: List[Int], m: Int, dm: Int, eps: Float32) raises -> Int:
    var count = 0
    if m < 1 or dm < 1:
        raise Error("mojolearn samba ops: rms_norm shape must be positive")
    var r = host_samba_rms_norm_backward(
        read_f32(a[2], m * dm), read_f32(a[3], m * dm), read_f32(a[4], dm),
        m, dm, eps,
    )
    _write_f32(r[0], f32_ptr(a[0]))
    _write_f32(r[1], f32_ptr(a[1]))
    count = m * dm
    return count


def linear_forward_host_into(a: List[Int], m: Int, n: Int, k: Int) raises -> Int:
    var count = 0
    if m < 1 or n < 1 or k < 1:
        raise Error("mojolearn samba ops: linear shape must be positive")
    var c = host_samba_linear_forward(read_f32(a[1], m * k), read_f32(a[2], n * k), m, n, k)
    _write_f32(c, f32_ptr(a[0]))
    count = m * n
    return count


def linear_backward_host_into(a: List[Int], m: Int, n: Int, k: Int) raises -> Int:
    var count = 0
    if m < 1 or n < 1 or k < 1:
        raise Error("mojolearn samba ops: linear shape must be positive")
    var r = host_samba_linear_backward(
        read_f32(a[2], m * n), read_f32(a[3], m * k), read_f32(a[4], n * k), m, n, k
    )
    _write_f32(r[0], f32_ptr(a[0]))
    _write_f32(r[1], f32_ptr(a[1]))
    count = m * k
    return count


def accumulate_host_into(a: List[Int], n: Int, steps: Int, t_tokens: Int) raises -> Int:
    var count = 0
    if n < 1 or steps < 1:
        raise Error("mojolearn samba ops: accumulate n and accumulation_steps must be at least 1")
    var out = host_samba_accumulate(read_f32(a[1], n * steps), n, steps, t_tokens)
    _write_f32(out, f32_ptr(a[0]))
    count = n
    return count


def chunked_lm_head_v2_loss_host_into(a: List[Int], rows: Int, vocab: Int, width: Int) raises -> Int:
    var count = 0
    if rows < 1 or vocab < 2 or width < 1:
        raise Error("chunked lm head v2: rows/width must be positive and vocab >= 2")
    var r = chunked_lm_head_v2_oracle_forward(
        read_f32(a[3], rows * width), read_f32(a[4], vocab * width),
        read_i32(a[5], rows), rows, vocab, width,
    )
    f32_ptr(a[0])[unsafe_offset=0] = r.loss
    _write_f32(r.row_max, f32_ptr(a[1]))
    _write_f32(r.row_denom, f32_ptr(a[2]))
    count = rows
    return count


def chunked_lm_head_v2_train_host_into(a: List[Int], rows: Int, vocab: Int, width: Int) raises -> Int:
    var count = 0
    if rows < 1 or vocab < 2 or width < 1:
        raise Error("chunked lm head v2: rows/width must be positive and vocab >= 2")
    var r = chunked_lm_head_v2_oracle(
        read_f32(a[5], rows * width), read_f32(a[6], vocab * width),
        read_i32(a[7], rows), rows, vocab, width,
    )
    f32_ptr(a[0])[unsafe_offset=0] = r.loss
    _write_f32(r.row_max, f32_ptr(a[1]))
    _write_f32(r.row_denom, f32_ptr(a[2]))
    _write_f32(r.d_hidden, f32_ptr(a[3]))
    _write_f32(r.d_weight, f32_ptr(a[4]))
    count = rows
    return count
