# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SEQUENTIAL IN FLOAT64 AND FLOAT16 (lane seq-dtypes, 2026-12-07; fast-kernels-RESULT.md "Designs", row 21).

WHAT. `model.to(dtype='float64')` (PyTorch's `model.double()`) and `model.to(dtype='float16')` (`model.half()`) make
the model's parameters, activations, gradients and optimizer state that dtype; fit, predict and predict_proba then
run in it and the checkpoint carries it. The float32 model is untouched: its executor, its hand-tuned kernels, its
tape and its bits are the float32 path's own, and nothing here is reachable from it (the member tests the model's
dtype once per public call, sequence/sequential_member.mojo `_wide_of`).

ONE BODY PER LAYER, GENERIC OVER THE ELEMENT TYPE. Every operation below is one element body `wide_apply[S, A, OP]`
over the storage type S and the compute (accumulation) type A:
  float64 model: S = A = float64 (every product, sum and transcendental in binary64);
  float16 model: S = float16, A = float32: PyTorch's opmath rule for a half tensor (each operation computes in
    float32 and rounds its output to half; matmul accumulates in float32, cuBLAS's and the CPU's half GEMM rule;
    layer_norm and softmax keep their statistics in float32; the optimizer's buffers are half, each foreach-free
    step op rounded to half as `torch.optim` with foreach=False does).
The GPU columns launch the body as one thread per element (`wide_kernel`); the CPU column runs the same body in a
host_parallelize split (`wide_host`), so both columns compute the same words by construction.

BITS (identical mode). Every product is pinned (checks/numerics.mojo identical_mul / identical_mul64), every fused
step is an explicit `fma` (correctly rounded on every target), float32 compute words are flushed by `ftz` as the
float32 path's are, and the transcendentals are the portable seams (float64: identical_exp64 / identical_log64 and the
cephes tanh below; float32: identical_exp / log / sqrt / tanh / sigmoid). Every reduction is one thread's ascending
fold, so the order never depends on the launch shape or the vendor. float64 sqrt and division are IEEE (correctly
rounded on the host, NVIDIA's sqrt.rn / div.rn, AMD's lowered sequences: a doubt to confirm on the MI300X, RESULT).

THE APPLE GPU'S FLOAT64 (lane w524, 2026-12-20). Metal has no float64 type, so the Apple column instantiates the same
bodies over `W64` (DType.uint64): S = A = the binary64 bit patterns as UInt64 words, every operation through
core/soft_f64.mojo's correctly rounded integer arithmetic (Berkeley SoftFloat's construction). The host, NVIDIA and
AMD keep S = A = float64 and their hardware operations, unchanged. The seams below are the one place the two word
types differ: each takes the hardware operation on Float64 and its soft_f64 twin on W64 (sf64_add / sub / mul / div /
fma / sqrt / exp / log; the transcendental twin sf64_tanh of tails64's `identical` form; log1p, expm1 and erfc are
ONE body each over both word types, core/special_d64.mojo's, lane w530-t1a). IEEE-754 fixes the result of add, sub,
mul, div, fma and sqrt in round-to-nearest-even, every product is pinned on the hardware columns and every fused
step is an explicit fma on both, so each operation gives the same word on every column; the bodies never use a raw
arithmetic operator, comparison, negation or literal on a compute word (each is a seam: `_add`, `_lt_w`, `_neg_w`,
`_one_w`, `_k`, `_fi` ...), which is what makes the W64 instantiation compute binary64 and not integers. Speed on
Apple: one soft operation is some tens of integer instructions (a multiply about 40, an fma about 80, a division
about 200 with its loop): slow is not broken.

SCOPE (the layers PyTorch's dense stack is made of; every other layer kind is refused by name in `seq_wide_plan`,
with the alternative): linear, relu, sigmoid, tanh, softmax (last axis), layer_norm (last axis), dropout, residual,
flatten, reshape, identity, on samples of any rank (a layer acts on the last axis, as the float32 path's version-2
description). Losses mse, l1, cross_entropy (mean or sum); optimizers sgd / momentum (nesterov), adam, adamw;
schedules constant, step, exponential; n_iter_no_change / tol by the float32 path's EpochMonitor. Initialisation is
the float32 path's own (OP_AGM_INIT_UNIFORM's Philox words, PyTorch's bounds) widened or rounded once, PyTorch's
`.double()` / `.half()` of a float32-initialised module; the epoch order is the float32 path's keyed permutation
(sequence/mlp.mojo op_mlp_perm's Feistel rows), so a float64 fit visits the rows a float32 fit of the same seed visits.

OPTIONS (lane w1422), those the float32 model serves: batch_norm's affine=False and track_running_stats=False, the
convolutions' padding modes (pad layers), bias=False of the recurrent and the transformer layers, nonlinearity='relu',
attention's added keys, and the loss objects' label_smoothing, log_target, eps and weight. What an option leaves out of a
layer stands as a constant in the call's own scratch, so the bodies are the ones every model runs.

GPU PATH: GPU only and parallel. The caller's X and y are uploaded as their bytes and cast on the device; the label
sort is the device one (sequence/label_cast_device.mojo); the epoch's permutation, the gathers, the forward, the loss,
its blocked fold, the backward and the optimizer are device launches. Host loops run over the model's layers, the
epochs and the batches only (driver loops); the host reads one word per epoch (the curve) and the trained buffers once.

SERIAL BY NATURE: `W_TOTAL` (one thread adds the batch's at most bs / 64 block sums: the fold's last level) and the
driver loops. Everything else is split across every element, row or column.

NOT A SECOND COPY OF A TUNED KERNEL: the float32 path's GEMMs, fused tiles and tape are not touched and not called;
these bodies are the generic dtype form, one per layer, the brief's rule for a non-float32 dtype.
"""
from std.math import fma, sqrt
from std.memory import bitcast, unsafe_memcpy
from std.sys.info import size_of, is_amd_gpu, is_apple_gpu
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_CPU, COLUMN_APPLE
from checks.numerics import (
    ftz, identical_mul, identical_mul64, identical_div, identical_exp, identical_log, identical_sqrt, identical_tanh,
    identical_sigmoid, identical_pow64, identical_mul_add, identical_log1p, f32_to_bf16_bits_rne,
)
from core.cast_in import CastIn, CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_BOOL, CAST_KIND_BFLOAT, label_kind_of
from core.soft_f64 import (
    sf64_to_f32, sf64_add, sf64_sub, sf64_mul, sf64_div, sf64_fma, sf64_sqrt, sf64_exp, sf64_log, sf64_lt,
    sf64_is_nan, sf64_from_f32, sf64_from_i64, sf64_from_u64, sf64_to_int, sf64_tanh, SF64_ONE, SF64_SIGN, SF64_ZERO,
)
from core.fold_x_device import fold_x_store_into
from core.fold_x_wide import fold_x_wide_store
from core.philox import philox4x32_10
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.label_cast import host_unique_inverse_cast
from sequence.label_cast_device import device_unique_inverse_cast
from core.session_context import sequence_ctx
from sequence.ops import Args, FP, OPT_ADAM_AMSGRAD, OPT_ADAMW_AMSGRAD
from sequence.mlp import mlp_epoch_key
from core.murmur3 import murmur3_fmix32
from autograd.model_ops import op_agm_init_uniform, op_agm_init_normal
from autograd.epoch_monitor import EpochMonitor
# the description alone (lane w1421): every optimizer's 16-bit step imports this file (sequence/half_optim.mojo), and the
# float32 models' training loop (autograd/model.mojo) is not its business
from autograd.model_description import (
    ModelSpec, SPEC2_VERSION, LAYER_LINEAR, LAYER_RELU, LAYER_SIGMOID, LAYER_TANH, LAYER_SOFTMAX, LAYER_LAYER_NORM,
    model_class_count,
    LAYER_DROPOUT, LAYER_RESIDUAL, LAYER_RESHAPE, LAYER_FLATTEN,
)
from autograd.nn_activations import LAYER_IDENTITY
# lane seq-dtypes2 (2026-12-07): the next layers (conv, pools, batch_norm, embedding, the activations, log_softmax,
# the recurrent cells, multi-head attention and the containers), their descriptions' codes and tables
from autograd.nn_activations import LAYER_LEAKY_RELU, LAYER_ELU
from autograd.model_description import (
    LAYER_CONV2D, LAYER_MAXPOOL2D, LAYER_AVGPOOL2D, LAYER_CONV1D, LAYER_MAXPOOL1D, LAYER_AVGPOOL1D,
    LAYER_ADAPTIVE_AVGPOOL1D, LAYER_BRANCH, LAYER_CONCAT, CONCAT_UNUSED, SPEC2_ARGS, conv_groups, conv_dilation,
    ln_bare, model_fan_in_bound,
)
from autograd.model_blocks import (
    LAYER_SILU, LAYER_GELU, LAYER_SOFTPLUS, LAYER_MULTIPLY, LAYER_EMBEDDING, LAYER_RECURRENT, LAYER_BATCH_NORM,
    LAYER_LOG_SOFTMAX, BLOCK_CELL_RNN, BLOCK_CELL_RNN_RELU, BLOCK_CELL_LSTM, BLOCK_CELL_GRU, BLOCK_INIT_S4D, BLOCK_INIT_NORMAL,
    bn_momentum, bn_state, block_param_sizes, block_init_bounds,
)
from autograd.nn_conv_blocks import LAYER_CONV_TRANSPOSE1D, LAYER_CONV_TRANSPOSE2D, LAYER_ADAPTIVE_AVGPOOL2D
from autograd.nn_conv_blocks import LAYER_CONSTANT_PAD, LAYER_REFLECTION_PAD, LAYER_REPLICATION_PAD
from autograd.nn_attention import LAYER_NN_MHA, NN_MHA_BIAS, NN_MHA_CAUSAL, NN_MHA_KEY_PADDING, NN_MHA_SELF, nn_mha_kdim
from autograd.nn_attention import NN_INIT_NORMAL_BY_SIZE, NN_MHA_EXTRA_BIAS_KV, NN_MHA_EXTRA_ZERO
from x_cnn.ops import _pad_src, PAD_CIRCULAR, PAD_REFLECT, PAD_REPLICATE, PAD_ZEROS
from autograd.nn_log_softmax import log_softmax_axis
from autograd.import_ops import (
    imp_unary_value, imp_unary_vjp_value, IMP_GELU_ERF, IMP_GELU_TANH, IMP_SOFTPLUS, IMP_SILU, IMP_LEAKY_RELU,
    IMP_ELU,
)
from autograd.nn_optim import (
    NN_SCHED_MULTI_STEP, nn_multi_step_count, nn_sched_per_step,
)
from core.normal_dist_helpers_run import erfc64
from core.tails64 import log1p64, expm1_64, tanh64
# lane w530-t1a: log1p, expm1 and erfc are ONE body each (core/special_d64.mojo), run on the W64 words of the Apple
# column too (the soft twins sf64_log1p / sf64_expm1 / sf64_erfc are deleted)
from core.special_d64 import sd_log1p, sd_expm1, sd_erfc
# lane mathlint (2026-12-09): the host scalars' float64 sqrt (_att_args, _radam64, _opt_launch) is the owned dsqrt64
# (IEEE on the host: the same words); `_sqrt` keeps std sqrt on the host and NVIDIA, dsqrt64 on AMD (its note)
from core.d64_words import dsqrt64
from core.gemm_contract_leaf import contract_leaf_size
from autograd.optim import CLIP_CELL_WORDS, ClipPlan
# w95-census-c (2026-12-14): the float64 exp / log seams through the owned binary64 words (core/d64_words.mojo
# dexp / dlog): the pinned device twins (_dev_exp64 / _dev_log64) in an NVIDIA or AMD kernel, identical_exp64 /
# identical_log64 on the host. A float64 model's kernels called the host-only portable_exp64 / portable_log64, whose
# bare products the GPU backends fused on their own (census sites: the wide_kernel float64 instantiations)
from core.d64_words import dexp as _d64_exp, dlog as _d64_log, dw as _d64_w, dv as _d64_v
# lane audit-wide (2026-12-07): the embedding's run-sorted scatter-add (the float32 tape's bodies, one body), the
# schedules' binary64 cosine, the training session's store
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.nan_canon import NAN_CANON_ON
from autograd.embedding_ops import (
    op_emb_scan_begin, op_emb_scan_perm, op_emb_sort_pack, op_emb_sort_stage, op_emb_sort_begin, embedding_plan,
    embedding_sort_length, AG_EMB_PLAN_AUTO, AG_EMB_PLAN_SORT,
)
from autograd.nn_optim import (
    nn_cos_pi64, nn_cosine_rate64, nn_cosine_whole,
    NN_SCHED_COSINE, NN_SCHED_WARM_RESTARTS, NN_SCHED_LINEAR_WARMUP, NN_SCHED_ONE_CYCLE, NN_SCHED_CYCLIC,
    NN_SCHED_LINEAR, NN_SCHED_CONSTANT_FACTOR, NN_SCHED_POLYNOMIAL, NN_SCHED_WARMUP_COSINE, nn_factor,
    nn_cyclic_value,
)

comptime BP = MutPointer[UInt8, MutUntrackedOrigin]

#: the member's dtype codes of a wide model (core/member_abi.mojo MEMBER_F64; sequence/sequential_member_args.mojo
#: SEQ_DTYPE_F16), restated here so this module imports no member file
comptime WIDE_F64 = 1
comptime WIDE_F16 = 6

#: the losses, optimizers and schedules a wide model trains with (their compile codes:
#: autograd/sequential_compile_admit.mojo, sequence/ops.mojo OPT_*, autograd/model.mojo SCHED_*)
comptime WIDE_LOSS_MSE = 0
comptime WIDE_LOSS_CE = 1
comptime WIDE_LOSS_L1 = 5
comptime WIDE_OPT_SGD = 0
comptime WIDE_OPT_ADAM = 1
comptime WIDE_OPT_ADAMW = 2

#: the Apple GPU's float64 word type (module note "THE APPLE GPU'S FLOAT64"): a float64 model's S = A there; the host,
#: NVIDIA and AMD instantiate DType.float64 (the public entries' one compile-time choice of the column)
comptime W64 = DType.uint64

# ---------------------------------------------------------------- the operations (one element body each)
comptime W_FILL = 1          # p0[t] (S) = f0
comptime W_FILL_A = 2        # p0[t] (A) = f0
comptime W_FILL32 = 3        # p0[t] (float32) = bits i0
comptime W_CAST_IN = 4       # p1[t] (S) = the caller's element t of the raw span p0 (kind i0, size i1, cols i2,
                             # origin i3, strides i4 i5)
comptime W_INIT32 = 5        # op_agm_init_uniform into float32 p0: first i0, seed words i1..i4, bound bits i5
comptime W_WIDEN32 = 6       # p1[t] (S) = float32 p0[t]
comptime W_PERM = 7          # int32 p0[t] = the epoch's row at position t (n i0, half-bits i1, key words i2..i5)
comptime W_GATHER = 9        # p2[t] (S) = p0[perm p1[i1 + t // i0] * i0 + t % i0]
comptime W_GATHER_I32 = 10   # int32 p2[t] = p0[perm p1[i1 + t]]
comptime W_COPY = 11         # p1[t] (S) = p0[t]
comptime W_LINEAR_FWD = 12   # p3 (R, O) = p0 (R, K) @ p1 (K, O) + p2 (O; i2 has bias); i0 K, i1 O
comptime W_LINEAR_DW = 13    # p2 (K, O) = p0^T (R, K) @ p1 (R, O); i0 R, i1 K, i2 O
comptime W_COLSUM = 14       # p1[o] = sum_r p0[r, o]; i0 R, i1 O
comptime W_LINEAR_DX = 15    # p2 (R, K) += p0 (R, O) @ p1^T (K, O); i0 K, i1 O
comptime W_ACT_FWD = 16      # p1[t] = act i0 (p0[t])
comptime W_ACT_BWD = 17      # p2[t] += act i0's VJP at its output p0[t] of the gradient p1[t]
comptime W_SOFTMAX_FWD = 18  # rows of i0: p1 = softmax(p0)
comptime W_SOFTMAX_BWD = 19  # rows of i0: p2 += p0 * (p1 - sum(p1 * p0))
comptime W_LN_FWD = 20       # rows of i0: p3 = layer_norm(p0) * p1 + p2; A stats p4 (mean), p5 (rstd); f0 eps
comptime W_LN_BWD = 21       # rows of i0: p5 += layer_norm's input VJP (x p0, gamma p1, dy p2, mean p3, rstd p4)
comptime W_LN_DPARAM = 22    # column t of i1 over i0 rows: p4 = sum dy x_hat, p5 = sum dy (x p0, dy p1, p2 p3 stats)
comptime W_DROP_FWD = 23     # p1[t] = keep ? p0[t] * f0 : 0 (mask id i0, seed i1 i2, threshold i3)
comptime W_DROP_BWD = 24     # p1[t] += keep ? p0[t] * f0 : 0 (the same mask)
comptime W_ADD = 25          # p2[t] = p0[t] + p1[t]
comptime W_ADD_INTO = 26     # p1[t] += p0[t]
comptime W_MSE = 27          # row t of i0: A p2[t] = sum d^2, p3 = d * f0, d = p0 - p1 (rounded to S)
comptime W_L1 = 28           # row t of i0: A p2[t] = sum |d|, p3 = sgn(d) * f0
comptime W_CE = 29           # row t of i0 logits p0, int32 class p1[t]: A p2[t] = -log_softmax[c], p3 = its VJP x f0
comptime W_FOLD = 30         # A p1[t] = sum of A p0 over rows [t i1, min((t + 1) i1, i0))
comptime W_TOTAL = 31        # one thread: loss = S(sum of i0 blocks p0 * f0); A p1[1] = loss; p1[0] += loss * f1
comptime W_OPT = 32          # the optimizer step of element t (module note of `_opt_body`)
comptime W_ARGMAX = 33       # int32 p1[t] = argmax of row t of p0 (i0 wide), first max wins
comptime W_LABELS = 34       # bytes p2[t i0 ..] = classes p1[code p0[t] i0 ..]
# lane seq-dtypes2: the next layers' bodies (module note of each in its `_*_body` below). Geometry words of the
# convolutions and pools pack two 32-bit or four 16-bit fields in one integer (`_lo`, `_hi`, `_q`).
comptime W_ACT2_FWD = 40     # p1[t] = activation i0 (gelu's approximate i1; f0 slope / alpha) of p0[t]
comptime W_ACT2_BWD = 41     # p2[t] += its VJP at the layer's input p0[t] of the gradient p1[t]
comptime W_SMAX_AX_FWD = 42  # (outer, inner) t: (log_)softmax along an axis of width i0, inner stride i1, i2 log
comptime W_SMAX_AX_BWD = 43  # p2 += the VJP at the output p0 of the gradient p1 (the same words)
comptime W_CONV_DIRECT = 44  # dst[b, d, p] = sum src[b, s, p S - P + k D] w(s, d, k) (+ bias): conv, conv_t's dx
comptime W_CONV_ADJ = 45     # dst[b, d, q] = sum over (q + P - k D) / S of the same: conv's dx, conv_t
comptime W_CONV_DW = 46      # dw[a, b_local, k] = sum A[n, a, p] B[n, b, p S - P + k D]: both kinds' weights
comptime W_CHSUM = 47        # p1[c] = sum over (batch, rest) of p0 (Bn i2, C i0, rest i1): a channel's bias grad
comptime W_POOL_FWD = 48     # max (first max, NaN wins), average (padding counted) or adaptive average windows
comptime W_POOL_BWD = 49     # p2 += each window's share at the input element t
comptime W_BN_STATS = 50     # channel t: batch mean and 1 / sqrt(var + eps) (train: running update), or running
comptime W_BN_FWD = 51       # p3 = (x - mean) rstd gamma + beta
comptime W_BN_DPARAM = 52    # channel t: dgamma, dbeta and the two sums the input VJP reads (A scratch p6)
comptime W_BN_DX = 53        # p5 += gamma rstd (dy - mean(dy) - x_hat mean(dy x_hat))
comptime W_CAST_IDS = 54     # int32 p1[t] = the caller's element t as an embedding id (num i6), flag p2 on a bad id
comptime W_GATHER32 = 55     # int32 p2[t] = p0[perm p1[i1 + t // i0] i0 + t % i0]
comptime W_EMB_FWD = 56      # p2[t] = table p1[id p0[t // i0] i0 + t % i0]
comptime W_EMB_BWD = 57      # dtable p2[t] = sum of p1's rows at positions perm p4[run_begin p3[t // i0] .. [+1]) (i0 dim)
comptime W_MM_NT = 58        # p3 (R, O) = p0 (R, K) @ p1^T (O, K) + p2 (i2 bias); i0 K, i1 O
comptime W_MM_ACC = 59       # p2 (R, K) += p0 (R, O) @ p1 (O, K); i0 K, i1 O
comptime W_RNN_STEP = 60     # (b, j) at time i1 from time i2 (-1: the zero state): one step of cell i3
comptime W_RNN_BSTEP = 61    # (b, j): the step's VJP at time i1, the next walked time i2
comptime W_RNN_LAST = 62     # p1[b, j] = p0[b, i1, j] (the final state's copy); i0 H | T << 32
comptime W_ATT_PROBS = 63    # row (b, h, i): scores (q scale) . k, the masks, the softmax, the dropout
comptime W_ATT_CTX = 64      # (b, i, h, d): sum_j probs_drop v
comptime W_ATT_DP = 65       # (b, h, i, j): the dropped probabilities' gradient
comptime W_ATT_DS = 66       # row (b, h, i): the softmax VJP in place
comptime W_ATT_DQ = 67       # (b, i, h, d): dq = (ds k) scale
comptime W_ATT_DKV = 68      # (b, j, h, d): dk = ds^T (q scale), dv = probs_drop^T dctx
comptime W_CONCAT = 69       # out[t] = the source holding t's position on the joined axis (p0..p5, widths i0..i5)
comptime W_SLICE_ADD = 70    # p1[t] += p0 at source t's position in the joined output (width i0, W i1, start i2)
comptime W_MUL2 = 71         # p2[t] = p0[t] p1[t]
comptime W_MUL_ACC = 72      # p2[t] += p0[t] p1[t] (a product's VJP)
comptime W_OPT2 = 73         # the remaining optimizers' step of element t (module note of `_opt2_body`)
comptime W_SQSUM = 74        # clip_grad_norm_: one thread a group of a tensor's leaves (`_clip_group_body`)
comptime W_SCALE = 75        # p0[t] = p0[t] * f0, or clamp to [-f1, f1] when i0 (clip_grad_value)
comptime W_ACC_GRAD = 76     # p1[t] = p1[t] + p0[t] (accumulation), or p1[t] = p0[t] when i0
comptime W_LOSS2 = 77        # row t of i0: the remaining losses (module note of `_loss2_body`)
comptime W_LABEL_CODE = 78   # int32 p1[t] = the class (bytes p2, i6 of them) equal to label t (CastIn words), flag p3
comptime W_CLIP_COEF = 79    # one thread: A p1[0] = clip_grad_norm_'s coefficient (`_clip_coef_body`)
# lane audit-wide: the embedding backward's runs, by the float32 tape's own bodies (autograd/embedding_ops.mojo: the
# scan's or the bitonic sort's launches, i7 which: 0 scan_begin, 1 scan_perm, 2 sort_pack, 3 sort_stage, 4 sort_begin;
# p0 .. p2 and i0 .. i2 are its Args words)
comptime W_EMB_RUN = 80
# lane w640 (S5): op_agm_init_normal into float32 p0 (nn.Embedding's N(0, 1)): first i0, seed words i1..i4, std bits i5
comptime W_INIT_NORMAL32 = 81
# lane w640b (PyTorch's batch_first=False): W_CAST_IN / W_CAST_IDS over a stepped view (core/cast_in.mojo
# CastIn.stepped: the caller's (length, batch, inner) X read as the (batch, length * inner) rows), the step stride in
# f0 and inner in f1 (`_cast_args`); the transpose is the input cast's one launch
comptime W_CAST_IN_STEPS = 82
comptime W_CAST_IDS_STEPS = 83
# lane w703e: a bce_with_logits classifier's two class probabilities (the float32 path's OP_PROBA2 over its sigmoid)
comptime W_PROBA2 = 84       # p1[2 t], p1[2 t + 1] = 1 - p, p with p = sigmoid(p0[t]) as a tensor of S
comptime W_OPT_AMSGRAD = 85  # lane w1065: W_OPT of adam / adamw with amsgrad=True, p4 the running maximum (`_opt_body`)
# the three optimizer steps whose parameter goes to the caller after the step (`_stp`): the standalone optimizers' only
comptime W_OPT_HOME = 86
comptime W_OPT_AMSGRAD_HOME = 87
comptime W_OPT2_HOME = 88
# lane w1422: the layers' and losses' options (module note OPTIONS). Each is a body of its own or a compile-time form of one
# above, so that a model without them runs the kernels it ran
comptime W_RNN_STEP_RELU = 89    # W_RNN_STEP of the plain cell with relu for tanh (nonlinearity='relu')
comptime W_RNN_BSTEP_RELU = 90   # its VJP
comptime W_ATT_PROBS_ADDED = 91  # W_ATT_PROBS whose first i4 >> 8 keys are added ones, which no mask hides
comptime W_KV_JOIN = 92          # the added keys and values before the projected ones (`_kv_join_body`)
comptime W_KV_SPLIT = 93         # the gradient of the projected ones out of the joined one's
comptime W_PAD_FWD = 94          # a padded plane's word t: the input's that stands there, or f0 (`_pad_body`)
comptime W_PAD_BWD = 95          # input word t: += the gradients of the places it stands at
comptime W_CE_OPT = 96           # W_CE with label smoothing and class weights; nll's with class weights (`_ce_opt_body`)
comptime W_ROW_WEIGHT = 97       # A p2[t] = p0[class p1[t]]
comptime W_WEIGHT_INV = 98       # one thread: A p1[0] = 1 / the sum of i0 blocks p0
comptime W_LOSS2_OPT = 99        # W_LOSS2 with a weight an output, and kl_div of log-probabilities (`_loss2_opt_coded`)


@always_inline
def _w_cast_off[STEPPED: Bool](t: Int, a: WArgs) -> Int:
    """The byte offset of row-major element t of the cast's view: row r at i4, column c at i5 (a stepped view's
    column: step j at f0, element e of the step at i5), from element (0, 0) at i3."""
    var r = t // a.i2
    var c = t - r * a.i2
    comptime if STEPPED:
        var inner = Int(a.f1)
        var j = c // inner
        return a.i3 + r * a.i4 + j * Int(a.f0) + (c - j * inner) * a.i5
    return a.i3 + r * a.i4 + c * a.i5

comptime _TPB = 256
comptime _FOLD_ROWS = 64
comptime _DROP_STREAM: UInt32 = 0x44524F50  # "DROP": the dropout masks' Philox stream


@fieldwise_init
struct WArgs(ImplicitlyCopyable, Movable):
    """An operation's slots: eight byte pointers, eight integers and eight float words (a word holds the bits of a
    Scalar[A]: `wide_word`), 25 kernel arguments with the count (Metal binds at most 31)."""
    var p0: BP
    var p1: BP
    var p2: BP
    var p3: BP
    var p4: BP
    var p5: BP
    var p6: BP
    var p7: BP
    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var i4: Int
    var i5: Int
    var i6: Int
    var i7: Int
    var f0: Int64
    var f1: Int64
    var f2: Int64
    var f3: Int64
    var f4: Int64
    var f5: Int64
    var f6: Int64
    var f7: Int64

    def __init__(out self):
        var d = BP(unsafe_from_address=64)  # a placeholder, never dereferenced
        self.p0 = d
        self.p1 = d
        self.p2 = d
        self.p3 = d
        self.p4 = d
        self.p5 = d
        self.p6 = d
        self.p7 = d
        self.i0 = 0
        self.i1 = 0
        self.i2 = 0
        self.i3 = 0
        self.i4 = 0
        self.i5 = 0
        self.i6 = 0
        self.i7 = 0
        self.f0 = 0
        self.f1 = 0
        self.f2 = 0
        self.f3 = 0
        self.f4 = 0
        self.f5 = 0
        self.f6 = 0
        self.f7 = 0


@always_inline
def _bp(addr: Int) -> BP:
    return BP(unsafe_from_address=addr)


def wide_word[A: DType](v: Float64) -> Int64:
    """The float word of host scalar v in the compute type A (host side only: a float16 model's scalars become
    float32, PyTorch's opmath conversion of a Python float; a float64 model's, on either word type, its binary64
    bits). A float32 word is flushed here, once a launch (audit w1065a, `_lds`' rule: a scalar such as an eps of 1e-40
    is a float32 subnormal, which a GPU's product reads as 0 and a CPU's does not)."""
    comptime if A == DType.float64 or A == W64:
        return bitcast[DType.int64](v)
    else:
        return Int64(Int(bitcast[DType.uint32](ftz(Float32(v)))))


@always_inline
def _fw[A: DType](w: Int64) -> Scalar[A]:
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64:
        return rebind[Scalar[A]](bitcast[DType.uint64](w))
    elif not is_apple_gpu() and A == DType.float64:
        return rebind[Scalar[A]](bitcast[DType.float64](w))
    else:
        return rebind[Scalar[A]](bitcast[DType.float32](UInt32(w & 0xFFFFFFFF)))


# ---------------------------------------------------------------- the compute type's arithmetic (identical seams)

# Fit, step and predict specialize Metal on float16 storage and float32 arithmetic, and (lane w524) on W64 words for
# a float64 model. Each seam below asserts that no hardware float64 reaches a Metal kernel (lane cxb-core): without the
# assert an Apple instantiation with A = float64 would take the float32 arm and rebind a Float32 to a Scalar[float64].
# Every seam's W64 arm is the soft_f64 twin of its hardware Float64 arm (the module note); its float32 arm (a half
# model's opmath) is unchanged. A W64 word is read as its UInt64 by `rebind` (the same register).


@always_inline
def _one_w[A: DType]() -> Scalar[A]:
    """1 in the compute type (on W64 the word of 1.0, never the integer 1)."""
    comptime if A == W64:
        return rebind[Scalar[A]](SF64_ONE)
    else:
        return Scalar[A](1)


@always_inline
def _k[A: DType](w: UInt64, f: Float32) -> Scalar[A]:
    """A constant of the bodies: `w` its binary64 word (a comptime word: `_K_*` below), `f` the same literal as a
    float32 (rounded once from the literal, as `Scalar[float32](literal)` was): the word on W64 and float64 (a
    bitcast of a constant: free), `f` in a half model's float32 opmath."""
    comptime if A == W64:
        return rebind[Scalar[A]](w)
    elif not is_apple_gpu() and A == DType.float64:
        return rebind[Scalar[A]](bitcast[DType.float64](w))
    else:
        return rebind[Scalar[A]](f)


#: the bodies' constants as binary64 words (comptime bitcasts of the literals the float64 arms used)
comptime _K_HALF = UInt64(0x3FE0000000000000)
comptime _K_NEG_HALF = UInt64(0xBFE0000000000000)
comptime _K_NEG_ONE = UInt64(0xBFF0000000000000)
comptime _K_TWENTY = UInt64(0x4034000000000000)
comptime _K_NEG_100 = UInt64(0xC059000000000000)
comptime _K_2P31 = UInt64(0x41E0000000000000)       # 2147483648.0
comptime _K_NEG_2P31 = UInt64(0xC1E0000000000000)   # -2147483648.0
comptime _K_1EM6 = bitcast[DType.uint64](Float64(1.0e-6))
comptime _K_1EM12 = bitcast[DType.uint64](Float64(1.0e-12))
comptime _K_TAU = bitcast[DType.uint64](Float64(6.283185307179586))


@always_inline
def _fi[A: DType](n: Int) -> Scalar[A]:
    """An integer count as the compute type (the nearest, as `Scalar[A](n)` converts)."""
    comptime if A == W64:
        return rebind[Scalar[A]](sf64_from_i64(n))
    else:
        return Scalar[A](n)


@always_inline
def _toi[A: DType](x: Scalar[A]) -> Int:
    """A finite compute word below 2^31 in magnitude truncated toward zero (`Int(x)`)."""
    comptime if A == W64:
        return sf64_to_int(rebind[UInt64](x))
    else:
        return Int(x)


@always_inline
def _neg_w[A: DType](x: Scalar[A]) -> Scalar[A]:
    """-x (the sign flipped: exact, a NaN's sign too)."""
    comptime if A == W64:
        return rebind[Scalar[A]](rebind[UInt64](x) ^ SF64_SIGN)
    else:
        return -x


@always_inline
def _isnan_w[A: DType](x: Scalar[A]) -> Bool:
    comptime if A == W64:
        return sf64_is_nan(rebind[UInt64](x))
    else:
        return x != x


@always_inline
def _lt_w[A: DType](a: Scalar[A], b: Scalar[A]) -> Bool:
    """`a < b`: False when either is NaN; +0 == -0."""
    comptime if A == W64:
        if sf64_is_nan(rebind[UInt64](a)) or sf64_is_nan(rebind[UInt64](b)):
            return False
        return sf64_lt(rebind[UInt64](a), rebind[UInt64](b))
    else:
        return a < b


@always_inline
def _le_w[A: DType](a: Scalar[A], b: Scalar[A]) -> Bool:
    """`a <= b`: False when either is NaN."""
    comptime if A == W64:
        if sf64_is_nan(rebind[UInt64](a)) or sf64_is_nan(rebind[UInt64](b)):
            return False
        return not sf64_lt(rebind[UInt64](b), rebind[UInt64](a))
    else:
        return a <= b


@always_inline
def _gt_w[A: DType](a: Scalar[A], b: Scalar[A]) -> Bool:
    comptime if A == W64:
        return _lt_w[A](b, a)
    else:
        return a > b


@always_inline
def _ge_w[A: DType](a: Scalar[A], b: Scalar[A]) -> Bool:
    comptime if A == W64:
        return _le_w[A](b, a)
    else:
        return a >= b


@always_inline
def _eq_w[A: DType](a: Scalar[A], b: Scalar[A]) -> Bool:
    """`a == b`: the same value (+0 == -0), False for a NaN."""
    comptime if A == W64:
        if sf64_is_nan(rebind[UInt64](a)) or sf64_is_nan(rebind[UInt64](b)):
            return False
        return rebind[UInt64](a) == rebind[UInt64](b) or ((rebind[UInt64](a) | rebind[UInt64](b)) & ~SF64_SIGN) == 0
    else:
        return a == b


@always_inline
def _ne_w[A: DType](a: Scalar[A], b: Scalar[A]) -> Bool:
    """`a != b`: True for a NaN (IEEE's unordered)."""
    comptime if A == W64:
        return not _eq_w[A](a, b)
    else:
        return a != b


@always_inline
def _widen32[S: DType](f: Float32) -> Scalar[S]:
    """A float32 word in the storage type (exact for float64; one rounding for float16)."""
    comptime if S == W64:
        return rebind[Scalar[S]](sf64_from_f32(f))
    else:
        return f.cast[S]()


@always_inline
def _fz[A: DType](x: Scalar[A]) -> Scalar[A]:
    """The float32 path's denormal policy on a float32 compute word; float64 words are kept as they are."""
    comptime if A == DType.float32:
        return rebind[Scalar[A]](ftz(rebind[Float32](x)))
    else:
        return x


@always_inline
def _add[A: DType](a: Scalar[A], b: Scalar[A]) -> Scalar[A]:
    comptime if A == W64:
        return rebind[Scalar[A]](sf64_add(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return _fz[A](a + b)


@always_inline
def _sub[A: DType](a: Scalar[A], b: Scalar[A]) -> Scalar[A]:
    comptime if A == W64:
        return rebind[Scalar[A]](sf64_sub(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return _fz[A](a - b)


@always_inline
def _mul[A: DType](a: Scalar[A], b: Scalar[A]) -> Scalar[A]:
    """The pinned product (never fused into a neighbour)."""
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64:
        return rebind[Scalar[A]](sf64_mul(rebind[UInt64](a), rebind[UInt64](b)))
    elif not is_apple_gpu() and A == DType.float64:
        return rebind[Scalar[A]](identical_mul64(rebind[Float64](a), rebind[Float64](b)))
    else:
        return rebind[Scalar[A]](ftz(identical_mul(rebind[Float32](a), rebind[Float32](b))))


@always_inline
def _fma[A: DType](a: Scalar[A], b: Scalar[A], c: Scalar[A]) -> Scalar[A]:
    """a b + c, one rounding (an explicit fma: correctly rounded on every target)."""
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64:
        return rebind[Scalar[A]](sf64_fma(rebind[UInt64](a), rebind[UInt64](b), rebind[UInt64](c)))
    elif not is_apple_gpu() and A == DType.float64:
        return fma(a, b, c)
    else:
        return rebind[Scalar[A]](ftz(identical_mul_add(rebind[Float32](a), rebind[Float32](b), rebind[Float32](c))))


@always_inline
def _div[A: DType](a: Scalar[A], b: Scalar[A]) -> Scalar[A]:
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64:
        return rebind[Scalar[A]](sf64_div(rebind[UInt64](a), rebind[UInt64](b)))
    elif not is_apple_gpu() and A == DType.float64:
        return a / b
    else:
        return rebind[Scalar[A]](ftz(identical_div(rebind[Float32](a), rebind[Float32](b))))


@always_inline
def _exp[A: DType](x: Scalar[A]) -> Scalar[A]:
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64:
        return rebind[Scalar[A]](sf64_exp(rebind[UInt64](x)))
    elif not is_apple_gpu() and A == DType.float64:
        return rebind[Scalar[A]](_d64_v(_d64_exp(_d64_w(rebind[Float64](x)))))
    else:
        return rebind[Scalar[A]](ftz(identical_exp(rebind[Float32](x))))


@always_inline
def _log[A: DType](x: Scalar[A]) -> Scalar[A]:
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64:
        return rebind[Scalar[A]](sf64_log(rebind[UInt64](x)))
    elif not is_apple_gpu() and A == DType.float64:
        return rebind[Scalar[A]](_d64_v(_d64_log(_d64_w(rebind[Float64](x)))))
    else:
        return rebind[Scalar[A]](ftz(identical_log(rebind[Float32](x))))


@always_inline
def _sqrt[A: DType](x: Scalar[A]) -> Scalar[A]:
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64:
        # the Apple column: sf64_sqrt, correctly rounded (the word AMD's dsqrt64 below and the host / NVIDIA give)
        return rebind[Scalar[A]](sf64_sqrt(rebind[UInt64](x)))
    elif not is_apple_gpu() and A == DType.float64:
        # mathlint audit (2026-12-09): binary64 sqrt per target, chosen at compile time. The host and NVIDIA
        # (sqrt.rn.f64) are IEEE correctly rounded: the hardware word. AMD lowers a float64 sqrt to a v_rsq_f64 seed
        # and refinement, which tools/ops/hip_contract.py refuses in an identical library (APPROX_OPS; only the f64
        # DIVISION expansion is admitted) and which is the MI300X doubt of the module note: AMD takes dsqrt64, the
        # integer sf64_sqrt (correctly rounded: the same word as the host and NVIDIA; a fast build's
        # CF_D64_DEVICE_NATIVE gives it the hardware back). Apple takes the W64 arm above.
        comptime if is_amd_gpu():
            return rebind[Scalar[A]](dsqrt64(rebind[Float64](x)))
        else:
            return sqrt(x)
    else:
        return rebind[Scalar[A]](ftz(identical_sqrt(rebind[Float32](x))))


# tanh64 (cephes tanh in binary64) moved word for word to core/tails64.mojo (lane mathlint, 2026-12-09), imported
# above, so the recipe's data generator reads the same owned tanh; the bodies below call it unchanged (lane w524: its
# statement-for-statement W64 twin is core/soft_f64.mojo sf64_tanh).


@always_inline
def _tanh[A: DType](x: Scalar[A]) -> Scalar[A]:
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64:
        return rebind[Scalar[A]](sf64_tanh(rebind[UInt64](x)))
    elif not is_apple_gpu() and A == DType.float64:
        return rebind[Scalar[A]](tanh64(rebind[Float64](x)))
    else:
        return rebind[Scalar[A]](ftz(identical_tanh(rebind[Float32](x))))


@always_inline
def _sigmoid[A: DType](x: Scalar[A]) -> Scalar[A]:
    """1 / (1 + exp(-x)) (PyTorch's sigmoid on a double, one body over the seams for both float64 word types; the
    float32 seam on a half model's opmath words)."""
    comptime if A == DType.float64 or A == W64:
        return _div[A](_one_w[A](), _add[A](_one_w[A](), _exp[A](_neg_w[A](x))))
    else:
        return rebind[Scalar[A]](ftz(identical_sigmoid(rebind[Float32](x))))


@always_inline
def _erfc[A: DType](x: Scalar[A]) -> Scalar[A]:
    """erfc in binary64 (a float64 model only: gelu's exact form): core/special_d64.mojo `sd_erfc`, on
    the double (normal_dist_helpers_run erfc64) or on the W64 words."""
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if not is_apple_gpu() and A == DType.float64:
        return rebind[Scalar[A]](erfc64(rebind[Float64](x)))
    else:
        return rebind[Scalar[A]](sd_erfc(rebind[UInt64](x)))  # W64 (the Apple column): the one body on its words


@always_inline
def _expm1[A: DType](x: Scalar[A]) -> Scalar[A]:
    """exp(x) - 1 in binary64 (a float64 model only: elu): core/special_d64.mojo `sd_expm1` (tails64
    expm1_64 on the double, the body itself on the W64 words)."""
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if not is_apple_gpu() and A == DType.float64:
        return rebind[Scalar[A]](expm1_64(rebind[Float64](x)))
    else:
        return rebind[Scalar[A]](sd_expm1(rebind[UInt64](x)))  # W64 (the Apple column): the one body on its words


# ---------------------------------------------------------------- loads and stores


@always_inline
def _lds[S: DType, A: DType](p: BP, i: Int) -> Scalar[A]:
    # a bfloat16 or float32 word can be a float32 subnormal: flushed as it is read (sequence/ops.mojo `ld`'s rule), since a
    # GPU's product flushes its inputs and a CPU's does not. A float16 subnormal is a normal float32
    comptime if S == DType.bfloat16:
        return _fz[A](rebind[Scalar[A]](_bf16_f32(p.unsafe_bitcast[UInt16]().unsafe_load(i))))
    elif S == DType.float32:
        return _fz[A](p.unsafe_bitcast[Scalar[S]]().unsafe_load(i).cast[A]())
    else:
        return p.unsafe_bitcast[Scalar[S]]().unsafe_load(i).cast[A]()


@always_inline
def _sts[S: DType, A: DType](p: BP, i: Int, v: Scalar[A]):
    comptime if S == DType.bfloat16:
        p.unsafe_bitcast[UInt16]().unsafe_store(i, f32_to_bf16_bits_rne(rebind[Float32](v)))
    else:
        p.unsafe_bitcast[Scalar[S]]().unsafe_store(i, v.cast[S]())


@always_inline
def _stp[S: DType, A: DType, HOME: Bool](p: BP, i: Int, v: Scalar[A]):
    """The parameter an optimizer step stores. HOME (compile time: the W_*_HOME operations of sequence/half_optim.mojo, whose
    parameter goes to the caller after the step): a NaN the step computed is a different word on each vendor, so
    `identical` stores S's one word; a bfloat16 word has it from its rounding."""
    comptime if HOME and NAN_CANON_ON and S != DType.bfloat16:
        p.unsafe_bitcast[Scalar[S]]().unsafe_store(i, _quiet_nan[S]() if _isnan_w[A](v) else v.cast[S]())
    else:
        _sts[S, A](p, i, v)


@always_inline
def _bf16_f32(bits: UInt16) -> Float32:
    """A bfloat16 word as the float32 it is (lane w1065: bfloat16 storage, compute type float32, is read and rounded as
    integer words, so no column needs a bfloat16 instruction and every column rounds alike)."""
    return bitcast[DType.float32](UInt32(bits) << 16)


@always_inline
def _quiet_nan[S: DType]() -> Scalar[S]:
    """The one quiet NaN word of storage type S (sign clear, quiet bit set, payload empty): float32 0x7FC00000,
    float64 0x7FF8000000000000, float16 0x7E00, bfloat16 0x7FC0 (core/nan_canon.mojo), a constant."""
    comptime if S == DType.float64:
        return rebind[Scalar[S]](bitcast[DType.float64](UInt64(0x7FF8000000000000)))
    elif S == W64:
        return rebind[Scalar[S]](UInt64(0x7FF8000000000000))
    elif S == DType.float16:
        return rebind[Scalar[S]](bitcast[DType.float16](UInt16(0x7E00)))
    elif S == DType.bfloat16:
        return rebind[Scalar[S]](bitcast[DType.bfloat16](UInt16(0x7FC0)))
    else:
        return rebind[Scalar[S]](bitcast[DType.float32](UInt32(0x7FC00000)))


@always_inline
def _lda[A: DType](p: BP, i: Int) -> Scalar[A]:
    return p.unsafe_bitcast[Scalar[A]]().unsafe_load(i)


@always_inline
def _sta[A: DType](p: BP, i: Int, v: Scalar[A]):
    p.unsafe_bitcast[Scalar[A]]().unsafe_store(i, v)


@always_inline
def _rnd[S: DType, A: DType](v: Scalar[A]) -> Scalar[A]:
    """v rounded to the storage type and back: a stored intermediate tensor (the identity for float64)."""
    comptime if S == DType.bfloat16:
        return rebind[Scalar[A]](_bf16_f32(f32_to_bf16_bits_rne(rebind[Float32](v))))
    else:
        return v.cast[S]().cast[A]()


@always_inline
def _acc_into[S: DType, A: DType](p: BP, i: Int, v: Scalar[A]):
    """p[i] += v as autograd accumulates a second gradient into a tensor's: the contribution is a tensor of the
    storage type first, then the sum is rounded once more."""
    _sts[S, A](p, i, _add[A](_lds[S, A](p, i), _rnd[S, A](v)))


@always_inline
def _raw[A: DType](bits: UInt64, kind: Int, size: Int) -> Scalar[A]:
    """The caller's element of (kind, size) as the compute type (the admission cast): floats by value (a float64
    input of a float16 model narrowed through the soft binary64 rounding, no float64 instruction on any GPU),
    integers by value, bool 0 / 1. On W64 (the Apple column's float64) every conversion is the integer twin of the
    hardware one: a float64 word as it is, float32 / float16 / bfloat16 widened exactly (through float32), integers
    rounded to nearest (sf64_from_i64 / sf64_from_u64: cvt.rn's word), bool the word of 0 or 1."""
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64:
        if kind == CAST_KIND_FLOAT:
            if size == 8:
                return rebind[Scalar[A]](bits)
            if size == 4:
                return rebind[Scalar[A]](sf64_from_f32(bitcast[DType.float32](UInt32(bits & 0xFFFFFFFF))))
            var h = bitcast[DType.float16](UInt16(bits & 0xFFFF))
            return rebind[Scalar[A]](sf64_from_f32(h.cast[DType.float32]()))
        if kind == CAST_KIND_BFLOAT:
            return rebind[Scalar[A]](sf64_from_f32(bitcast[DType.float32](UInt32(bits & 0xFFFF) << 16)))
        if kind == CAST_KIND_BOOL:
            return _one_w[A]() if bits != 0 else Scalar[A](0)
        if kind == CAST_KIND_SIGNED:
            var shw = UInt64(64 - 8 * size)
            return rebind[Scalar[A]](sf64_from_i64(Int(bitcast[DType.int64](bits << shw) >> Int64(Int(shw)))))
        return rebind[Scalar[A]](sf64_from_u64(bits))
    else:
        if kind == CAST_KIND_FLOAT:
            if size == 8:
                comptime if not is_apple_gpu() and A == DType.float64:
                    return rebind[Scalar[A]](bitcast[DType.float64](bits))
                else:
                    return rebind[Scalar[A]](sf64_to_f32(bits))
            if size == 4:
                return bitcast[DType.float32](UInt32(bits & 0xFFFFFFFF)).cast[A]()
            return bitcast[DType.float16](UInt16(bits & 0xFFFF)).cast[A]()
        if kind == CAST_KIND_BFLOAT:
            return bitcast[DType.float32](UInt32(bits & 0xFFFF) << 16).cast[A]()
        if kind == CAST_KIND_BOOL:
            return Scalar[A](1) if bits != 0 else Scalar[A](0)
        if kind == CAST_KIND_SIGNED:
            var sh = UInt64(64 - 8 * size)
            var v = bitcast[DType.int64](bits << sh) >> Int64(Int(sh))
            return v.cast[A]()
        return bits.cast[A]()


# ---------------------------------------------------------------- the element bodies


@always_inline
def _perm_body(t: Int, a: WArgs):
    """sequence/mlp.mojo op_mlp_perm's Feistel rows, word for word (integers only), as int32."""
    var n = UInt32(a.i0)
    var h = UInt32(a.i1)
    var mask = (UInt32(1) << h) - UInt32(1)
    var k0 = UInt32(a.i2) | (UInt32(a.i3) << UInt32(16))
    var k1 = UInt32(a.i4) | (UInt32(a.i5) << UInt32(16))
    var x = UInt32(t)
    while True:
        var l = (x >> h) & mask
        var r = x & mask
        for rd in range(6):
            var rk = murmur3_fmix32(k0 + UInt32(rd) * UInt32(0x9E3779B9)) ^ k1
            var f = murmur3_fmix32(r + rk) & mask
            var tmp = l ^ f
            l = r
            r = tmp
        x = (l << h) | r
        if x < n:
            break
    a.p0.unsafe_bitcast[Int32]().unsafe_store(t, Int32(Int(x)))


@always_inline
def _keep(t: Int, a: WArgs) -> Bool:
    """Dropout's keep decision of element t under mask i0 (one Philox word against the integer threshold i3:
    P(keep) = 1 - i3 / 2^32 = 1 - p)."""
    var key = SIMD[DType.uint32, 2](UInt32(a.i1 & 0xFFFFFFFF), UInt32(a.i2 & 0xFFFFFFFF))
    var ctr = SIMD[DType.uint32, 4](UInt32(t & 0xFFFFFFFF), UInt32(a.i0 & 0xFFFFFFFF), _DROP_STREAM,
                                    UInt32((a.i0 >> 32) & 0xFFFFFFFF))
    var word = philox4x32_10(ctr, key)[0]
    return Int(word) >= a.i3


@always_inline
def _act[A: DType](code: Int, x: Scalar[A]) -> Scalar[A]:
    if code == LAYER_RELU:
        # torch.relu (clamp_min(0)): a NaN stays NaN
        if _isnan_w[A](x):
            return x
        return x if _gt_w[A](x, Scalar[A](0)) else Scalar[A](0)
    if code == LAYER_SIGMOID:
        return _sigmoid[A](x)
    return _tanh[A](x)


@always_inline
def _act_vjp[A: DType](code: Int, y: Scalar[A], g: Scalar[A]) -> Scalar[A]:
    """ATen's backward formulas at the output y: threshold_backward (y <= 0 ? 0 : g, so a NaN output passes g:
    lane audit-wide, it read y > 0 before), sigmoid_backward g (1 - y) y, tanh_backward g (1 - y y)."""
    if code == LAYER_RELU:
        return Scalar[A](0) if _le_w[A](y, Scalar[A](0)) else g
    if code == LAYER_SIGMOID:
        return _mul[A](_mul[A](g, _sub[A](_one_w[A](), y)), y)
    return _mul[A](g, _sub[A](_one_w[A](), _mul[A](y, y)))


@always_inline
def _lerp[A: DType](s: Scalar[A], e: Scalar[A], w: Scalar[A]) -> Scalar[A]:
    """torch.lerp: |w| < 0.5 ? s + w (e - s) : e - (e - s) (1 - w)."""
    var d = _sub[A](e, s)
    var aw = w if _ge_w[A](w, Scalar[A](0)) else _neg_w[A](w)
    if _lt_w[A](aw, _k[A](_K_HALF, 0.5)):
        return _fma[A](w, d, s)
    return _sub[A](e, _mul[A](d, _sub[A](_one_w[A](), w)))


@always_inline
def _opt_body[S: DType, A: DType, AMSGRAD: Bool = False, HOME: Bool = False](t: Int, a: WArgs):
    """One parameter's step, torch.optim's single-tensor (foreach=False) formulas, each tensor op rounded to the
    storage type. p0 params, p1 grads, p2 first buffer (momentum / exp_avg), p3 second (exp_avg_sq). i0 kind (0 sgd,
    1 sgd with momentum, 2 adam, 3 adamw), i1 nesterov, i2 the momentum buffer's first step. f0 lr, f1 momentum or
    beta1, f2 beta2, f3 eps, f4 weight_decay, f5 adam's step size lr / (1 - beta1^t), f6 sqrt(1 - beta2^t), f7 adamw's
    1 - lr wd. AMSGRAD (a kernel of its own; kinds 2 and 3): torch.maximum(max_exp_avg_sq, exp_avg_sq), kept in p4, in
    the place of exp_avg_sq under the root."""
    var kind = a.i0
    var p = _lds[S, A](a.p0, t)
    var g = _lds[S, A](a.p1, t)
    var wd = _fw[A](a.f4)
    if kind <= 1:
        if _ne_w[A](wd, Scalar[A](0)):
            g = _rnd[S, A](_fma[A](p, wd, g))  # d_p = d_p.add(param, alpha=wd)
        if kind == 1:
            var mom = _fw[A](a.f1)
            var buf: Scalar[A]
            if a.i2 != 0:
                buf = g  # torch.clone(d_p).detach()
            else:
                # mul_(m).add_(d_p, alpha=1 - dampening) (lane seq-dtypes2: i3 1 when dampening, f5 1 - dampening)
                var gd = g
                if a.i3 != 0:
                    gd = _mul[A](g, _fw[A](a.f5))
                buf = _rnd[S, A](_add[A](_rnd[S, A](_mul[A](_lds[S, A](a.p2, t), mom)), gd))
            _sts[S, A](a.p2, t, buf)
            if a.i1 != 0:
                g = _rnd[S, A](_fma[A](buf, mom, g))  # d_p.add(buf, alpha=momentum)
            else:
                g = buf
        _stp[S, A, HOME](a.p0, t, _fma[A](g, _neg_w[A](_fw[A](a.f0)), p))  # param.add_(d_p, alpha=-lr)
        return
    if kind == 3:
        p = _rnd[S, A](_mul[A](p, _fw[A](a.f7)))  # param.mul_(1 - lr * weight_decay)
    elif _ne_w[A](wd, Scalar[A](0)):
        g = _rnd[S, A](_fma[A](p, wd, g))  # grad = grad.add(param, alpha=weight_decay)
    var b1 = _fw[A](a.f1)
    var b2 = _fw[A](a.f2)
    var m = _rnd[S, A](_lerp[A](_lds[S, A](a.p2, t), g, _sub[A](_one_w[A](), b1)))  # exp_avg.lerp_(grad, 1 - beta1)
    var v = _rnd[S, A](_mul[A](_lds[S, A](a.p3, t), b2))  # exp_avg_sq.mul_(beta2)
    v = _rnd[S, A](_add[A](v, _mul[A](_mul[A](_sub[A](_one_w[A](), b2), g), g)))  # .addcmul_(grad, grad, 1 - beta2)
    _sts[S, A](a.p2, t, m)
    _sts[S, A](a.p3, t, v)
    comptime if AMSGRAD:
        var top = _lds[S, A](a.p4, t)
        if not (_gt_w[A](v, top) or _isnan_w[A](v)):
            v = top
        _sts[S, A](a.p4, t, v)
    var denom = _rnd[S, A](_div[A](_rnd[S, A](_sqrt[A](v)), _fw[A](a.f6)))  # exp_avg_sq.sqrt() / bc2_sqrt
    denom = _rnd[S, A](_add[A](denom, _fw[A](a.f3)))  # .add_(eps)
    # addcdiv_(m, denom, -step_size)
    _stp[S, A, HOME](a.p0, t, _add[A](p, _mul[A](_neg_w[A](_fw[A](a.f5)), _div[A](m, denom))))


# ---------------------------------------------------------------- lane seq-dtypes2: the next layers' bodies
#
# Every body is element t of one launch, the same on both columns (one thread per element on a GPU, the host split
# on the CPU), every fold one thread's ascending loop, every product pinned, every fused step an explicit fma.


@always_inline
def _lo(v: Int) -> Int:
    return v & 0xFFFFFFFF


@always_inline
def _hi(v: Int) -> Int:
    return (v >> 32) & 0xFFFFFFFF


@always_inline
def _q(v: Int, k: Int) -> Int:
    return (v >> (16 * k)) & 0xFFFF


@always_inline
def _i32(p: BP, i: Int) -> Int:
    return Int(p.unsafe_bitcast[Int32]().unsafe_load(i))


#: `_len_at`'s "no lengths" word (no distance inside one arena is this large).
comptime NO_LENGTHS = 1 << 62


@always_inline
def _f32p(p: BP) -> FP:
    """A slot as the float32 path's pointer: a recast, never an address and back (`_len_at`'s rule)."""
    return p.unsafe_bitcast[Float32]()


def _lengths_from(lens: Int, p: BP) -> Int:
    """The lengths' place as a kernel reads it: their distance in bytes from slot pointer `p` (host side, before the
    launch; every address of a run is in its one arena), or NO_LENGTHS."""
    return lens - Int(p) if lens != 0 else NO_LENGTHS


@always_inline
def _len_at(p: BP, off: Int, b: Int) -> Int:
    """Row b's sequence length (the batch's int32 lengths `off` bytes from slot pointer p, `_lengths_from`), or a very
    large length when there are none. NEVER AN ADDRESS WORD (2026-12-17): a Metal kernel that makes a pointer from an
    integer reads zeros (the float16 models of an Apple GPU column differed from every other column)."""
    if off == NO_LENGTHS:
        return 1 << 40
    return Int((p.unsafe_offset(off)).unsafe_bitcast[Int32]().unsafe_load(b))


comptime _SQRT1_2 = 0.70710678118654752440
comptime _INV_SQRT_2PI = 0.39894228040143267794
comptime _GELU_K = 0.79788456080286535588  # sqrt(2 / pi)
comptime _GELU_C = 0.044715
comptime _GELU_C3 = 0.134145               # 3 * 0.044715


def _imp_kind(code: Int, approx: Int) -> Int:
    """The import family's unary kind of an activation layer (the float32 seams a half model's opmath runs)."""
    if code == LAYER_GELU:
        return IMP_GELU_TANH if approx == 1 else IMP_GELU_ERF
    if code == LAYER_SILU:
        return IMP_SILU
    if code == LAYER_SOFTPLUS:
        return IMP_SOFTPLUS
    if code == LAYER_LEAKY_RELU:
        return IMP_LEAKY_RELU
    return IMP_ELU


#: the activations' constants as binary64 words (the float64 model's: the literals above, rounded once)
comptime _W_SQRT1_2 = bitcast[DType.uint64](Float64(_SQRT1_2))
comptime _W_INV_SQRT_2PI = bitcast[DType.uint64](Float64(_INV_SQRT_2PI))
comptime _W_GELU_K = bitcast[DType.uint64](Float64(_GELU_K))
comptime _W_GELU_C = bitcast[DType.uint64](Float64(_GELU_C))
comptime _W_GELU_C3 = bitcast[DType.uint64](Float64(_GELU_C3))


@always_inline
def _k64_w[A: DType](w: UInt64) -> Scalar[A]:
    """A binary64 constant word in a float64 model's compute type (float64 or W64 only: a bitcast of a constant)."""
    comptime if not is_apple_gpu() and A == DType.float64:
        return rebind[Scalar[A]](bitcast[DType.float64](w))
    else:
        return rebind[Scalar[A]](w)  # W64 (the Apple column)


@always_inline
def _act2_w[A: DType](code: Int, approx: Int, x: Scalar[A], f: Scalar[A]) -> Scalar[A]:
    """PyTorch's double forms (a float64 model, on either word type: one body): gelu x Phi(x) (erf: 0.5 x
    erfc(-x / sqrt 2), the cancellation-free spelling of 0.5 x (1 + erf(x / sqrt 2)); tanh: 0.5 x (1 + tanh(sqrt(2 /
    pi) (x + 0.044715 x^3)))), silu x / (1 + e^-x), softplus (beta 1, threshold 20) x past 20 else log1p(e^x),
    leaky_relu x or slope x, elu x or alpha expm1(x). lane w524: the former Float64 `_act2_64` operation for operation
    over the seams (on Float64 each seam is the operation it wrote: identical_mul64, fma, +, /, tanh64, erfc64,
    log1p64, expm1_64), so the hardware columns compute what they did and the W64 instantiation is its twin."""
    var one = _one_w[A]()
    var half = _k64_w[A](_K_HALF)
    if code == LAYER_GELU:
        if approx == 1:
            var u = _mul[A](_k64_w[A](_W_GELU_K), _fma[A](_mul[A](_k64_w[A](_W_GELU_C), _mul[A](x, x)), x, x))
            return _mul[A](_mul[A](half, x), _add[A](one, _tanh[A](u)))
        return _mul[A](_mul[A](half, x), _erfc[A](_neg_w[A](_mul[A](x, _k64_w[A](_W_SQRT1_2)))))
    if code == LAYER_SILU:
        return _div[A](x, _add[A](one, _exp[A](_neg_w[A](x))))
    if code == LAYER_SOFTPLUS:
        if _gt_w[A](x, _k64_w[A](_K_TWENTY)):
            return x
        return _log1p[A](_exp[A](x))
    if code == LAYER_LEAKY_RELU:
        if _gt_w[A](x, Scalar[A](0)):
            return x
        return _mul[A](x, f)
    if _gt_w[A](x, Scalar[A](0)):
        return x
    return _mul[A](f, _expm1[A](x))


@always_inline
def _act2_vjp_w[A: DType](code: Int, approx: Int, x: Scalar[A], g: Scalar[A], f: Scalar[A]) -> Scalar[A]:
    """ATen's backward formulas of the forms above at the input x (lane w524: the former `_act2_vjp64` over the
    seams, one body for both float64 word types)."""
    var one = _one_w[A]()
    var half = _k64_w[A](_K_HALF)
    if code == LAYER_GELU:
        if approx == 1:
            var x2 = _mul[A](x, x)
            var u = _mul[A](_k64_w[A](_W_GELU_K), _fma[A](_mul[A](_k64_w[A](_W_GELU_C), x2), x, x))
            var th = _tanh[A](u)
            var left = _mul[A](half, _add[A](one, th))
            var du = _mul[A](_k64_w[A](_W_GELU_K), _fma[A](_k64_w[A](_W_GELU_C3), x2, one))
            var right = _mul[A](_mul[A](_mul[A](half, x), _sub[A](one, _mul[A](th, th))), du)
            return _mul[A](g, _add[A](left, right))
        var cdf = _mul[A](half, _erfc[A](_neg_w[A](_mul[A](x, _k64_w[A](_W_SQRT1_2)))))
        var pdf = _mul[A](_k64_w[A](_W_INV_SQRT_2PI), _exp[A](_mul[A](_k64_w[A](_K_NEG_HALF), _mul[A](x, x))))
        return _mul[A](g, _fma[A](x, pdf, cdf))
    if code == LAYER_SILU:
        var s = _div[A](one, _add[A](one, _exp[A](_neg_w[A](x))))
        return _mul[A](g, _mul[A](s, _fma[A](x, _sub[A](one, s), one)))
    if code == LAYER_SOFTPLUS:
        if _gt_w[A](x, _k64_w[A](_K_TWENTY)):
            return g
        var z = _exp[A](x)
        return _mul[A](g, _div[A](z, _add[A](z, one)))
    if code == LAYER_LEAKY_RELU:
        if _gt_w[A](x, Scalar[A](0)):
            return g
        return _mul[A](g, f)
    if _gt_w[A](x, Scalar[A](0)):
        return g
    return _mul[A](g, _mul[A](f, _exp[A](x)))


@always_inline
def _act2[A: DType](code: Int, approx: Int, x: Scalar[A], f: Scalar[A]) -> Scalar[A]:
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64 or (not is_apple_gpu() and A == DType.float64):
        return _act2_w[A](code, approx, x, f)
    else:
        return rebind[Scalar[A]](imp_unary_value(_imp_kind(code, approx), rebind[Float32](x), rebind[Float32](f),
                                                 Float32(0)))


@always_inline
def _act2_vjp[A: DType](code: Int, approx: Int, x: Scalar[A], g: Scalar[A], f: Scalar[A]) -> Scalar[A]:
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64 or (not is_apple_gpu() and A == DType.float64):
        return _act2_vjp_w[A](code, approx, x, g, f)
    else:
        return rebind[Scalar[A]](imp_unary_vjp_value(_imp_kind(code, approx), rebind[Float32](g), rebind[Float32](x),
                                                     rebind[Float32](x), rebind[Float32](f), Float32(0)))


@always_inline
def _smax_ax_fwd[S: DType, A: DType](t: Int, a: WArgs):
    """Softmax or log_softmax (i2) along an axis of width i0 and inner stride i1: ATen's x - max - log(sum exp)
    and exp(x - max) / sum."""
    var W = a.i0
    var inner = a.i1
    var o = t // inner
    var base = o * W * inner + (t - o * inner)
    var m = _lds[S, A](a.p0, base)
    for j in range(1, W):
        var v = _lds[S, A](a.p0, base + j * inner)
        if _gt_w[A](v, m) or _isnan_w[A](v):
            m = v
    var s = Scalar[A](0)
    for j in range(W):
        s = _add[A](s, _exp[A](_sub[A](_lds[S, A](a.p0, base + j * inner), m)))
    if a.i2 != 0:
        var ls = _log[A](s)
        for j in range(W):
            _sts[S, A](a.p1, base + j * inner, _sub[A](_sub[A](_lds[S, A](a.p0, base + j * inner), m), ls))
    else:
        for j in range(W):
            _sts[S, A](a.p1, base + j * inner, _div[A](_exp[A](_sub[A](_lds[S, A](a.p0, base + j * inner), m)), s))


@always_inline
def _smax_ax_bwd[S: DType, A: DType](t: Int, a: WArgs):
    """ATen's _log_softmax_backward_data g - exp(y) sum(g), _softmax_backward_data y (g - sum(g y))."""
    var W = a.i0
    var inner = a.i1
    var o = t // inner
    var base = o * W * inner + (t - o * inner)
    var s = Scalar[A](0)
    if a.i2 != 0:
        for j in range(W):
            s = _add[A](s, _lds[S, A](a.p1, base + j * inner))
        for j in range(W):
            var i = base + j * inner
            _acc_into[S, A](a.p2, i, _sub[A](_lds[S, A](a.p1, i), _mul[A](_exp[A](_lds[S, A](a.p0, i)), s)))
    else:
        for j in range(W):
            s = _fma[A](_lds[S, A](a.p1, base + j * inner), _lds[S, A](a.p0, base + j * inner), s)
        for j in range(W):
            var i = base + j * inner
            _acc_into[S, A](a.p2, i, _mul[A](_lds[S, A](a.p0, i), _sub[A](_lds[S, A](a.p1, i), s)))


@always_inline
def _cw(wmode: Int, s: Int, d: Int, Sg: Int, Dg: Int, KK: Int, k: Int) -> Int:
    """The weight word of (source channel s, destination channel d, tap k): mode 0 w[d][s mod Sg][k] (a
    convolution's (out, in / groups, k) read from the input side), mode 1 w[s][d mod Dg][k] (its read from the
    output side, and a transposed convolution's (in, out / groups, k))."""
    if wmode == 0:
        return (d * Sg + s % Sg) * KK + k
    return (s * Dg + d % Dg) * KK + k


@always_inline
def _conv_body[S: DType, A: DType, ADJ: Bool](t: Int, a: WArgs):
    """One destination word of a grouped 2-D cross-correlation (1-D: H = KH = SH = 1, PH = 0) in its direct form
    (dst[b, d, y, x] = sum src[b, s, y SH - PH + ky DH, x SW - PW + kx DW] w) or its adjoint (dst[b, d, y, x] =
    sum over the source positions whose window reads (y, x)). p0 src, p1 w, p2 bias, p3 dst; i0 Cs | Cd << 32,
    i1 Hs | Ws << 32, i2 Hd | Wd << 32, i3 KH KW SH SW, i4 PH PW DH DW, i5 groups, i6 bias, i7 wmode | acc << 1.
    The fold runs over (source channel, ky, kx) ascending; the bias is added last (a Linear's epilogue)."""
    var Cs = _lo(a.i0)
    var Cd = _hi(a.i0)
    var Hs = _lo(a.i1)
    var Ws = _hi(a.i1)
    var Hd = _lo(a.i2)
    var Wd = _hi(a.i2)
    var KH = _q(a.i3, 0)
    var KW = _q(a.i3, 1)
    var SH = _q(a.i3, 2)
    var SW = _q(a.i3, 3)
    var PH = _q(a.i4, 0)
    var PW = _q(a.i4, 1)
    var DH = _q(a.i4, 2)
    var DW = _q(a.i4, 3)
    var G = a.i5
    var Sg = Cs // G
    var Dg = Cd // G
    var wmode = a.i7 & 1
    var xo = t % Wd
    var r1 = t // Wd
    var yo = r1 % Hd
    var r2 = r1 // Hd
    var d = r2 % Cd
    var b = r2 // Cd
    var g = d // Dg
    var KK = KH * KW
    var acc = Scalar[A](0)
    for sl in range(Sg):
        var s = g * Sg + sl
        var plane = (b * Cs + s) * Hs
        for ky in range(KH):
            var iy: Int
            comptime if ADJ:
                var ny = yo + PH - ky * DH
                if ny < 0 or ny % SH != 0:
                    continue
                iy = ny // SH
            else:
                iy = yo * SH - PH + ky * DH
                if iy < 0:
                    continue
            if iy >= Hs:
                continue
            for kx in range(KW):
                var ix: Int
                comptime if ADJ:
                    var nx = xo + PW - kx * DW
                    if nx < 0 or nx % SW != 0:
                        continue
                    ix = nx // SW
                else:
                    ix = xo * SW - PW + kx * DW
                    if ix < 0:
                        continue
                if ix >= Ws:
                    continue
                acc = _fma[A](_lds[S, A](a.p0, (plane + iy) * Ws + ix),
                              _lds[S, A](a.p1, _cw(wmode, s, d, Sg, Dg, KK, ky * KW + kx)), acc)
    if a.i6 != 0:
        acc = _add[A](acc, _lds[S, A](a.p2, d))
    if (a.i7 & 2) != 0:
        _acc_into[S, A](a.p3, t, acc)
    else:
        _sts[S, A](a.p3, t, acc)


@always_inline
def _conv_dw_body[S: DType, A: DType](t: Int, a: WArgs):
    """dw[a, b_l, ky, kx] = sum over (n, ay, ax) of A[n, a, ay, ax] B[n, b, ay SH - PH + ky DH, ax SW - PW + kx DW]
    (A the strided, low-resolution side: a convolution's output gradient, a transposed convolution's input).
    p0 A, p1 B, p2 dw; i0 CA | CB << 32, i1 AH | AW << 32, i2 BH | BW << 32, i3 kernel and stride, i4 padding and
    dilation, i5 groups, i6 the batch rows."""
    var CA = _lo(a.i0)
    var CB = _hi(a.i0)
    var AH = _lo(a.i1)
    var AW = _hi(a.i1)
    var BH = _lo(a.i2)
    var BW = _hi(a.i2)
    var KH = _q(a.i3, 0)
    var KW = _q(a.i3, 1)
    var SH = _q(a.i3, 2)
    var SW = _q(a.i3, 3)
    var PH = _q(a.i4, 0)
    var PW = _q(a.i4, 1)
    var DH = _q(a.i4, 2)
    var DW = _q(a.i4, 3)
    var G = a.i5
    var CAg = CA // G
    var CBg = CB // G
    var KK = KH * KW
    var k = t % KK
    var r = t // KK
    var bl = r % CBg
    var ac = r // CBg
    var bc = (ac // CAg) * CBg + bl
    var ky = k // KW
    var kx = k - ky * KW
    var acc = Scalar[A](0)
    for n in range(a.i6):
        var pa = (n * CA + ac) * AH
        var pb = (n * CB + bc) * BH
        for ay in range(AH):
            var by = ay * SH - PH + ky * DH
            if by < 0 or by >= BH:
                continue
            for ax in range(AW):
                var bx = ax * SW - PW + kx * DW
                if bx < 0 or bx >= BW:
                    continue
                acc = _fma[A](_lds[S, A](a.p0, (pa + ay) * AW + ax), _lds[S, A](a.p1, (pb + by) * BW + bx), acc)
    _sts[S, A](a.p2, t, acc)


@always_inline
def _chsum_body[S: DType, A: DType](t: Int, a: WArgs):
    """Channel t's sum over (batch row, rest): a convolution's bias gradient, batch_norm's dbeta."""
    var C = a.i0
    var R = a.i1
    var acc = Scalar[A](0)
    for n in range(a.i2):
        var base = (n * C + t) * R
        for r in range(R):
            acc = _add[A](acc, _lds[S, A](a.p0, base + r))
    _sts[S, A](a.p1, t, acc)


@always_inline
def _win(o: Int, In: Int, On: Int, K: Int, St: Int, P: Int, mode: Int) -> Tuple[Int, Int]:
    """The input range [lo, hi) window o reads (padding positions included for the fixed windows; the adaptive
    windows are PyTorch's floor(o In / On) .. ceil((o + 1) In / On))."""
    if mode == 2:
        return ((o * In) // On, ((o + 1) * In + On - 1) // On)
    var lo = o * St - P
    return (lo, lo + K)


@always_inline
def _pool_max_at[S: DType, A: DType](a: WArgs, plane: Int, H: Int, W: Int, y0: Int, y1: Int, x0: Int,
                                     x1: Int) -> Tuple[Int, Scalar[A]]:
    """The window's max and its flat position: ATen's max_pool rule `(val > maxval) || isnan(val)` in row-major order
    (the first of equal maxima; a NaN wins, the last NaN's position; lane audit-wide: the first NaN's before)."""
    var best = Scalar[A](0)
    var at = -1
    for y in range(max(y0, 0), min(y1, H)):
        for x in range(max(x0, 0), min(x1, W)):
            var v = _lds[S, A](a.p0, (plane + y) * W + x)
            if at < 0 or _gt_w[A](v, best) or _isnan_w[A](v):
                best = v
                at = y * W + x
    return (at, best)


@always_inline
def _pool_fwd_body[S: DType, A: DType](t: Int, a: WArgs):
    """Window t of a max (i5 0), average (1: the window's size divides, padding counted) or adaptive average (2)
    pool. p0 x, p1 out; i1 H | W << 32, i2 OH | OW << 32, i3 KH KW SH SW, i4 PH PW. A training max pool (i6 1) also
    keeps the window's argmax (its flat position in the plane, int32) at p2[t] for the backward (lane audit-wide: the
    backward recomputed every window that reads an input element, KH KW loads a window, before)."""
    var H = _lo(a.i1)
    var W = _hi(a.i1)
    var OH = _lo(a.i2)
    var OW = _hi(a.i2)
    var mode = a.i5
    var ox = t % OW
    var r = t // OW
    var oy = r % OH
    var plane = (r // OH) * H
    var wy = _win(oy, H, OH, _q(a.i3, 0), _q(a.i3, 2), _q(a.i4, 0), mode)
    var wx = _win(ox, W, OW, _q(a.i3, 1), _q(a.i3, 3), _q(a.i4, 1), mode)
    if mode == 0:
        var mx = _pool_max_at[S, A](a, plane, H, W, wy[0], wy[1], wx[0], wx[1])
        _sts[S, A](a.p1, t, mx[1])
        if a.i6 != 0:
            a.p2.unsafe_bitcast[Int32]().unsafe_store(t, Int32(mx[0]))
        return
    var s = Scalar[A](0)
    for y in range(max(wy[0], 0), min(wy[1], H)):
        for x in range(max(wx[0], 0), min(wx[1], W)):
            s = _add[A](s, _lds[S, A](a.p0, (plane + y) * W + x))
    var cnt = (wy[1] - wy[0]) * (wx[1] - wx[0])
    _sts[S, A](a.p1, t, _div[A](s, _fi[A](cnt)))


@always_inline
def _pool_bwd_body[S: DType, A: DType](t: Int, a: WArgs):
    """Input element t's gradient: the sum of the windows that read it (a max window only when t is its argmax, the
    forward's kept word p3), each window's gradient times 1 (max) or 1 / its size. p0 x, p1 gout, p2 gin."""
    var H = _lo(a.i1)
    var W = _hi(a.i1)
    var OH = _lo(a.i2)
    var OW = _hi(a.i2)
    var KH = _q(a.i3, 0)
    var KW = _q(a.i3, 1)
    var SH = _q(a.i3, 2)
    var SW = _q(a.i3, 3)
    var PH = _q(a.i4, 0)
    var PW = _q(a.i4, 1)
    var mode = a.i5
    var ix = t % W
    var r = t // W
    var iy = r % H
    var pl = r // H
    var oplane = pl * OH
    var acc = Scalar[A](0)
    var oy0 = 0
    var oy1 = OH
    var ox0 = 0
    var ox1 = OW
    if mode != 2:
        var ly = iy + PH - KH + 1
        oy0 = 0 if ly <= 0 else (ly + SH - 1) // SH
        oy1 = min(OH, (iy + PH) // SH + 1)
        var lx = ix + PW - KW + 1
        ox0 = 0 if lx <= 0 else (lx + SW - 1) // SW
        ox1 = min(OW, (ix + PW) // SW + 1)
    for oy in range(oy0, oy1):
        var wy = _win(oy, H, OH, KH, SH, PH, mode)
        if iy < wy[0] or iy >= wy[1]:
            continue
        for ox in range(ox0, ox1):
            var wx = _win(ox, W, OW, KW, SW, PW, mode)
            if ix < wx[0] or ix >= wx[1]:
                continue
            var g = _lds[S, A](a.p1, (oplane + oy) * OW + ox)
            if mode == 0:
                if _i32(a.p3, (oplane + oy) * OW + ox) == iy * W + ix:
                    acc = _add[A](acc, g)
            else:
                acc = _add[A](acc, _div[A](g, _fi[A]((wy[1] - wy[0]) * (wx[1] - wx[0]))))
    _acc_into[S, A](a.p2, t, acc)


@always_inline
def _bn_stats_body[S: DType, A: DType](t: Int, a: WArgs):
    """Channel t of batch_norm over (Bn i2, C i0, R i1): in training the batch mean and biased variance (the
    normalisation's), 1 / sqrt(var + eps), and PyTorch's running update r = (1 - m) r + m stat (the variance
    unbiased, N / (N - 1)) in the model's dtype; otherwise the running statistics. p0 x, p1 mean (A), p2 rstd (A),
    p3 running_mean, p4 running_var; f0 eps, f1 momentum; i3 train."""
    var C = a.i0
    var R = a.i1
    var Bn = a.i2
    var eps = _fw[A](a.f0)
    if a.i3 == 0:
        _sta[A](a.p1, t, _lds[S, A](a.p3, t))
        _sta[A](a.p2, t, _div[A](_one_w[A](), _sqrt[A](_add[A](_lds[S, A](a.p4, t), eps))))
        return
    var N = Bn * R
    var s = Scalar[A](0)
    for n in range(Bn):
        for r in range(R):
            s = _add[A](s, _lds[S, A](a.p0, (n * C + t) * R + r))
    var mean = _div[A](s, _fi[A](N))
    var q = Scalar[A](0)
    for n in range(Bn):
        for r in range(R):
            var d = _sub[A](_lds[S, A](a.p0, (n * C + t) * R + r), mean)
            q = _fma[A](d, d, q)
    var var_b = _div[A](q, _fi[A](N))
    _sta[A](a.p1, t, mean)
    _sta[A](a.p2, t, _div[A](_one_w[A](), _sqrt[A](_add[A](var_b, eps))))
    var m = _fw[A](a.f1)
    var keep = _sub[A](_one_w[A](), m)
    var unbiased = _div[A](q, _fi[A](N - 1))
    _sts[S, A](a.p3, t, _fma[A](m, mean, _mul[A](keep, _lds[S, A](a.p3, t))))
    _sts[S, A](a.p4, t, _fma[A](m, unbiased, _mul[A](keep, _lds[S, A](a.p4, t))))


@always_inline
def _bn_dparam_body[S: DType, A: DType](t: Int, a: WArgs):
    """Channel t: sum dy and sum dy x_hat (A, into the scratch p6 [sum dy C | sum dy x_hat C]) and the gradients
    dbeta, dgamma (p5, p4). p0 x, p1 dy, p2 mean, p3 rstd; i0 C, i1 R, i2 Bn."""
    var C = a.i0
    var R = a.i1
    var mean = _lda[A](a.p2, t)
    var rstd = _lda[A](a.p3, t)
    var sdy = Scalar[A](0)
    var sdx = Scalar[A](0)
    for n in range(a.i2):
        for r in range(R):
            var i = (n * C + t) * R + r
            var dy = _lds[S, A](a.p1, i)
            sdy = _add[A](sdy, dy)
            sdx = _fma[A](dy, _mul[A](_sub[A](_lds[S, A](a.p0, i), mean), rstd), sdx)
    _sta[A](a.p6, t, sdy)
    _sta[A](a.p6, C + t, sdx)
    _sts[S, A](a.p4, t, sdx)
    _sts[S, A](a.p5, t, sdy)


@always_inline
def _bn_dx_body[S: DType, A: DType](t: Int, a: WArgs):
    """dx = gamma rstd (dy - sum dy / N - x_hat sum(dy x_hat) / N) (ATen's batch_norm_backward in training).
    p0 x, p1 gamma, p2 dy, p3 mean, p4 rstd, p5 gin, p6 the channel sums; i0 C, i1 R, i2 N."""
    var C = a.i0
    var c = (t // a.i1) % C
    var mean = _lda[A](a.p3, c)
    var rstd = _lda[A](a.p4, c)
    var nn = _fi[A](a.i2)
    var xh = _mul[A](_sub[A](_lds[S, A](a.p0, t), mean), rstd)
    var mdy = _div[A](_lda[A](a.p6, c), nn)
    var mdx = _div[A](_lda[A](a.p6, C + c), nn)
    var inner = _sub[A](_sub[A](_lds[S, A](a.p2, t), mdy), _mul[A](xh, mdx))
    _acc_into[S, A](a.p5, t, _mul[A](_mul[A](_lds[S, A](a.p1, c), rstd), inner))


@always_inline
def _rnn_gates(cell: Int) -> Int:
    if cell == BLOCK_CELL_LSTM:
        return 4
    if cell == BLOCK_CELL_GRU:
        return 3
    return 1


@always_inline
def _rnn_gt(cell: Int, H: Int) -> Int:
    """The words a step keeps a (b, t) row: the activated gates, and for a GRU also its W_hn h + b_hn."""
    if cell == BLOCK_CELL_GRU:
        return 4 * H
    return _rnn_gates(cell) * H


@always_inline
def _rnn_step_body[S: DType, A: DType, RELU: Bool = False](t: Int, a: WArgs):
    """Hidden unit j of batch row b at time s (i1) from the state at time sp (i2; -1 the zero state), PyTorch's
    cells: rnn tanh(xg + W_hh h + b_hh) (RELU: relu of it); lstm i, f, g, o = sig, sig, tanh, sig of xg + hg, c = f c' + i g, h = o
    tanh(c); gru r, z = sig(xr + hr), sig(xz + hz), n = tanh(xn + r (W_hn h + b_hn)), h = n + z (h' - n). A padded
    step (s at or past the row's length) carries the state. p0 xg (B, T, G H), p1 w_hh (G H, H), p2 b_hh, p3 hs, p4
    cs, p5 gt, p6 hp (the previous state a step); i0 H | T << 32, i3 cell, i5 the lengths' distance from p0
    (`_lengths_from`)."""
    var H = _lo(a.i0)
    var T = _hi(a.i0)
    var s = a.i1
    var sp = a.i2
    var cell = a.i3
    var G = _rnn_gates(cell)
    var GH = G * H
    var GT = _rnn_gt(cell, H)
    var b = t // H
    var j = t - b * H
    var row = b * T + s
    var prow = b * T + sp
    var hpj = Scalar[A](0)
    var cpj = Scalar[A](0)
    if sp >= 0:
        hpj = _lds[S, A](a.p3, prow * H + j)
        if cell == BLOCK_CELL_LSTM:
            cpj = _lds[S, A](a.p4, prow * H + j)
    _sts[S, A](a.p6, row * H + j, hpj)
    if s >= _len_at(a.p0, a.i5, b):
        _sts[S, A](a.p3, row * H + j, hpj)
        if cell == BLOCK_CELL_LSTM:
            _sts[S, A](a.p4, row * H + j, cpj)
        for g in range(GT // H):
            _sts[S, A](a.p5, row * GT + g * H + j, Scalar[A](0))
        return
    var pre0 = Scalar[A](0)
    var pre1 = Scalar[A](0)
    var pre2 = Scalar[A](0)
    var pre3 = Scalar[A](0)
    var hgn = Scalar[A](0)
    for g in range(G):
        var o = g * H + j
        var acc = Scalar[A](0)
        if sp >= 0:
            for k in range(H):
                acc = _fma[A](_lds[S, A](a.p1, o * H + k), _lds[S, A](a.p3, prow * H + k), acc)
        var hg = _rnd[S, A](_add[A](acc, _lds[S, A](a.p2, o)))
        var xg = _lds[S, A](a.p0, row * GH + o)
        var v = _add[A](xg, hg)
        if cell == BLOCK_CELL_GRU and g == 2:
            hgn = hg
            v = xg
        if g == 0:
            pre0 = v
        elif g == 1:
            pre1 = v
        elif g == 2:
            pre2 = v
        else:
            pre3 = v
    if cell == BLOCK_CELL_LSTM:
        var ig = _sigmoid[A](pre0)
        var fg = _sigmoid[A](pre1)
        var gg = _tanh[A](pre2)
        var og = _sigmoid[A](pre3)
        var c = _fma[A](fg, cpj, _mul[A](ig, gg))
        _sts[S, A](a.p5, row * GT + j, ig)
        _sts[S, A](a.p5, row * GT + H + j, fg)
        _sts[S, A](a.p5, row * GT + 2 * H + j, gg)
        _sts[S, A](a.p5, row * GT + 3 * H + j, og)
        _sts[S, A](a.p4, row * H + j, c)
        _sts[S, A](a.p3, row * H + j, _mul[A](og, _tanh[A](_rnd[S, A](c))))
    elif cell == BLOCK_CELL_GRU:
        var rg = _sigmoid[A](pre0)
        var zg = _sigmoid[A](pre1)
        var ng = _tanh[A](_fma[A](rg, hgn, pre2))
        _sts[S, A](a.p5, row * GT + j, rg)
        _sts[S, A](a.p5, row * GT + H + j, zg)
        _sts[S, A](a.p5, row * GT + 2 * H + j, ng)
        _sts[S, A](a.p5, row * GT + 3 * H + j, hgn)
        _sts[S, A](a.p3, row * H + j, _fma[A](zg, _sub[A](hpj, ng), ng))
    else:
        var h = _tanh[A](pre0)
        comptime if RELU:
            h = _act[A](LAYER_RELU, pre0)
        _sts[S, A](a.p5, row * GT + j, h)
        _sts[S, A](a.p3, row * H + j, h)


@always_inline
def _rnn_bstep_body[S: DType, A: DType, RELU: Bool = False](t: Int, a: WArgs):
    """The step's VJP at (b, j), time s (i1), the next walked time sn (i2; -1: s was walked last), the previous
    sp (i6): dh = the output's gradient + W_hh^T dhg(sn) (+ z(sn) dh(sn) for a GRU; a padded next step passes dh
    and dc through); then the cell's gate gradients dxg (the input side) and dhg (the hidden side: a GRU's n gate
    takes r dxn), dh and dc kept for the step before. p0 gy, p1 w_hh, p2 gt, p3 cs, p4 hp, p5 dxg, p6 dhg, p7 dht
    (A); f0 dct's distance in bytes from p7 (A); i0 H | T << 32, i3 cell, i4 the final step's time (-1: every step
    is an output), i5 the lengths' distance from p0 (`_lengths_from`)."""
    var H = _lo(a.i0)
    var T = _hi(a.i0)
    var s = a.i1
    var sn = a.i2
    var cell = a.i3
    var G = _rnn_gates(cell)
    var GH = G * H
    var GT = _rnn_gt(cell, H)
    var dct = a.p7.unsafe_offset(Int(a.f0))  # (a distance from p7, never an address: `_len_at`)
    var b = t // H
    var j = t - b * H
    var row = b * T + s
    var L = _len_at(a.p0, a.i5, b)
    var dh = Scalar[A](0)
    if a.i4 < 0:
        dh = _lds[S, A](a.p0, row * H + j)
    elif s == a.i4:
        dh = _lds[S, A](a.p0, b * H + j)
    var dcin = Scalar[A](0)
    if sn >= 0:
        var rown = b * T + sn
        if sn < L:
            var acc = Scalar[A](0)
            for o in range(GH):
                acc = _fma[A](_lds[S, A](a.p6, rown * GH + o), _lds[S, A](a.p1, o * H + j), acc)
            dh = _add[A](dh, acc)
            if cell == BLOCK_CELL_GRU:
                dh = _fma[A](_lda[A](a.p7, rown * H + j), _lds[S, A](a.p2, rown * GT + H + j), dh)
            if cell == BLOCK_CELL_LSTM:
                dcin = _mul[A](_lda[A](dct, rown * H + j), _lds[S, A](a.p2, rown * GT + H + j))
        else:
            dh = _add[A](dh, _lda[A](a.p7, rown * H + j))
            if cell == BLOCK_CELL_LSTM:
                dcin = _lda[A](dct, rown * H + j)
    if s >= L:
        _sta[A](a.p7, row * H + j, dh)
        _sta[A](dct, row * H + j, dcin)
        for g in range(G):
            _sts[S, A](a.p5, row * GH + g * H + j, Scalar[A](0))
            _sts[S, A](a.p6, row * GH + g * H + j, Scalar[A](0))
        return
    var one = _one_w[A]()
    if cell == BLOCK_CELL_LSTM:
        var ig = _lds[S, A](a.p2, row * GT + j)
        var fg = _lds[S, A](a.p2, row * GT + H + j)
        var gg = _lds[S, A](a.p2, row * GT + 2 * H + j)
        var og = _lds[S, A](a.p2, row * GT + 3 * H + j)
        var tc = _tanh[A](_lds[S, A](a.p3, row * H + j))
        var sp = a.i6
        var cp = Scalar[A](0)
        if sp >= 0 and sp < T:
            cp = _lds[S, A](a.p3, (b * T + sp) * H + j)
        var dc = _add[A](dcin, _mul[A](_mul[A](dh, og), _sub[A](one, _mul[A](tc, tc))))
        _sta[A](dct, row * H + j, dc)
        var di = _mul[A](_mul[A](dc, gg), _mul[A](ig, _sub[A](one, ig)))
        var df = _mul[A](_mul[A](dc, cp), _mul[A](fg, _sub[A](one, fg)))
        var dg = _mul[A](_mul[A](dc, ig), _sub[A](one, _mul[A](gg, gg)))
        var do_ = _mul[A](_mul[A](dh, tc), _mul[A](og, _sub[A](one, og)))
        _sts[S, A](a.p5, row * GH + j, di)
        _sts[S, A](a.p5, row * GH + H + j, df)
        _sts[S, A](a.p5, row * GH + 2 * H + j, dg)
        _sts[S, A](a.p5, row * GH + 3 * H + j, do_)
    elif cell == BLOCK_CELL_GRU:
        var rg = _lds[S, A](a.p2, row * GT + j)
        var zg = _lds[S, A](a.p2, row * GT + H + j)
        var ng = _lds[S, A](a.p2, row * GT + 2 * H + j)
        var hn = _lds[S, A](a.p2, row * GT + 3 * H + j)
        var hp = _lds[S, A](a.p4, row * H + j)
        var dn = _mul[A](dh, _sub[A](one, zg))
        var dz = _mul[A](dh, _sub[A](hp, ng))
        var dxn = _mul[A](dn, _sub[A](one, _mul[A](ng, ng)))
        var dxr = _mul[A](_mul[A](dxn, hn), _mul[A](rg, _sub[A](one, rg)))
        var dxz = _mul[A](dz, _mul[A](zg, _sub[A](one, zg)))
        _sts[S, A](a.p5, row * GH + j, dxr)
        _sts[S, A](a.p5, row * GH + H + j, dxz)
        _sts[S, A](a.p5, row * GH + 2 * H + j, dxn)
        _sts[S, A](a.p6, row * GH + j, dxr)
        _sts[S, A](a.p6, row * GH + H + j, dxz)
        _sts[S, A](a.p6, row * GH + 2 * H + j, _mul[A](dxn, rg))
    else:
        var h = _lds[S, A](a.p2, row * GT + j)
        comptime if RELU:
            _sts[S, A](a.p5, row * GH + j, _act_vjp[A](LAYER_RELU, h, dh))
        else:
            _sts[S, A](a.p5, row * GH + j, _mul[A](dh, _sub[A](one, _mul[A](h, h))))
    _sta[A](a.p7, row * H + j, dh)


@always_inline
def _keep_at(e: Int, mask: Int, seed: Int64, thr: Int) -> Bool:
    """A dropout keep decision (`_keep`'s Philox word) of element e under mask id `mask`."""
    var key = SIMD[DType.uint32, 2](UInt32(Int(seed) & 0xFFFFFFFF), UInt32((Int(seed) >> 32) & 0xFFFFFFFF))
    var ctr = SIMD[DType.uint32, 4](UInt32(e & 0xFFFFFFFF), UInt32(mask & 0xFFFFFFFF), _DROP_STREAM,
                                    UInt32((mask >> 32) & 0xFFFFFFFF))
    return Int(philox4x32_10(ctr, key)[0]) >= thr


@always_inline
def _att_probs_body[S: DType, A: DType, ADDED: Bool = False](t: Int, a: WArgs):
    """Row (b, h, i) of PyTorch's MultiheadAttention weights: q scaled by 1 / sqrt(head_dim) (a tensor of the
    storage type), the scores q . k (rounded to it), the causal (j > i) and key padding (j >= length) masks, the
    softmax, then the dropout of the weights (p2 the weights, p3 the dropped weights; a row with every key masked is
    NaN, as PyTorch's). p0 q buffer, p1 k / v buffer; i0 T | S << 32, i1 heads | head_dim << 32, i2 the q and k / v
    row strides, i3 k and v column offsets, i4 flags, i5 the lengths' distance from p0
    (`_lengths_from`), i6 mask id, i7 threshold; f0 scale, f1
    the dropout scale (A words), f2 the seed. ADDED: the first i4 >> 8 keys are added ones (`_kv_join_body`), before those
    the masks count."""
    var T = _lo(a.i0)
    var Sk = _hi(a.i0)
    var Hn = _lo(a.i1)
    var hd = _hi(a.i1)
    var qs = _lo(a.i2)
    var ks = _hi(a.i2)
    var koff = _lo(a.i3)
    var i = t % T
    var bh = t // T
    var h = bh % Hn
    var b = bh // Hn
    var scale = _fw[A](a.f0)
    var jmax = Sk
    if (a.i4 & NN_MHA_CAUSAL) != 0:
        jmax = min(jmax, i + 1)
    if (a.i4 & NN_MHA_KEY_PADDING) != 0:
        jmax = min(jmax, _len_at(a.p0, a.i5, b))
    comptime if ADDED:
        jmax = min(Sk, jmax + (a.i4 >> 8))
    var base = t * Sk
    var qrow = (b * T + i) * qs + h * hd
    if jmax <= 0:
        # every key masked: PyTorch's NaN row, written as the one quiet NaN word of the storage type (a constant: a
        # computed 0 / 0 is the hardware's word, and a NaN cast to bfloat16 / float16 is the converter's)
        var nan = _quiet_nan[S]()
        for j in range(Sk):
            a.p2.unsafe_bitcast[Scalar[S]]().unsafe_store(base + j, nan)
            a.p3.unsafe_bitcast[Scalar[S]]().unsafe_store(base + j, nan)
        return
    var m = Scalar[A](0)
    for j in range(jmax):
        var krow = (b * Sk + j) * ks + koff + h * hd
        var acc = Scalar[A](0)
        for d in range(hd):
            acc = _fma[A](_rnd[S, A](_mul[A](_lds[S, A](a.p0, qrow + d), scale)), _lds[S, A](a.p1, krow + d), acc)
        var sc = _rnd[S, A](acc)
        _sts[S, A](a.p2, base + j, sc)
        if j == 0 or _gt_w[A](sc, m) or _isnan_w[A](sc):
            m = sc
    var s = Scalar[A](0)
    for j in range(jmax):
        s = _add[A](s, _exp[A](_sub[A](_lds[S, A](a.p2, base + j), m)))
    var drop = (a.i4 & 8) != 0
    var dsc = _fw[A](a.f1)
    for j in range(Sk):
        var p = Scalar[A](0)
        if j < jmax:
            p = _div[A](_exp[A](_sub[A](_lds[S, A](a.p2, base + j), m)), s)
        _sts[S, A](a.p2, base + j, p)
        if drop:
            var pd = Scalar[A](0)
            if _keep_at(base + j, a.i6, a.f2, a.i7):
                pd = _mul[A](_rnd[S, A](p), dsc)
            _sts[S, A](a.p3, base + j, pd)


@always_inline
def _att_ctx_body[S: DType, A: DType](t: Int, a: WArgs):
    """ctx[b, i, h hd + d] = sum_j probs_drop[b, h, i, j] v[b, j, h hd + d]. p0 the weights, p1 k / v, p2 ctx."""
    var T = _lo(a.i0)
    var Sk = _hi(a.i0)
    var Hn = _lo(a.i1)
    var hd = _hi(a.i1)
    var ks = _hi(a.i2)
    var voff = _hi(a.i3)
    var E = Hn * hd
    var c = t % E
    var bi = t // E
    var i = bi % T
    var b = bi // T
    var h = c // hd
    var base = ((b * Hn + h) * T + i) * Sk
    var acc = Scalar[A](0)
    for j in range(Sk):
        acc = _fma[A](_lds[S, A](a.p0, base + j), _lds[S, A](a.p1, (b * Sk + j) * ks + voff + c), acc)
    _sts[S, A](a.p2, t, acc)


@always_inline
def _att_dp_body[S: DType, A: DType](t: Int, a: WArgs):
    """(b, h, i, j): the weights' gradient dctx . v, through the dropout's mask and scale. p0 dctx, p1 k / v,
    p2 out."""
    var T = _lo(a.i0)
    var Sk = _hi(a.i0)
    var Hn = _lo(a.i1)
    var hd = _hi(a.i1)
    var ks = _hi(a.i2)
    var voff = _hi(a.i3)
    var E = Hn * hd
    var j = t % Sk
    var r = t // Sk
    var i = r % T
    var bh = r // T
    var h = bh % Hn
    var b = bh // Hn
    var acc = Scalar[A](0)
    var crow = (b * T + i) * E + h * hd
    var vrow = (b * Sk + j) * ks + voff + h * hd
    for d in range(hd):
        acc = _fma[A](_lds[S, A](a.p0, crow + d), _lds[S, A](a.p1, vrow + d), acc)
    var dp = _rnd[S, A](acc)
    if (a.i4 & 8) != 0:
        if _keep_at(t, a.i6, a.f2, a.i7):
            dp = _mul[A](dp, _fw[A](a.f1))
        else:
            dp = Scalar[A](0)
    _sts[S, A](a.p2, t, dp)


@always_inline
def _att_ds_body[S: DType, A: DType](t: Int, a: WArgs):
    """Row (b, h, i): the softmax's VJP p (dp - sum p dp), in place over dp (p2). p0 the weights."""
    var Sk = _hi(a.i0)
    var base = t * Sk
    var s = Scalar[A](0)
    for j in range(Sk):
        s = _fma[A](_lds[S, A](a.p0, base + j), _lds[S, A](a.p2, base + j), s)
    for j in range(Sk):
        var p = _lds[S, A](a.p0, base + j)
        _sts[S, A](a.p2, base + j, _mul[A](p, _sub[A](_lds[S, A](a.p2, base + j), s)))


@always_inline
def _att_dq_body[S: DType, A: DType](t: Int, a: WArgs):
    """(b, i, h, d): dq = (sum_j ds k) scale into the q gradient (row stride qs, offset 0). p0 ds, p1 k / v,
    p2 dq."""
    var T = _lo(a.i0)
    var Sk = _hi(a.i0)
    var Hn = _lo(a.i1)
    var hd = _hi(a.i1)
    var qs = _lo(a.i2)
    var ks = _hi(a.i2)
    var koff = _lo(a.i3)
    var E = Hn * hd
    var c = t % E
    var bi = t // E
    var i = bi % T
    var b = bi // T
    var h = c // hd
    var base = ((b * Hn + h) * T + i) * Sk
    var acc = Scalar[A](0)
    for j in range(Sk):
        acc = _fma[A](_lds[S, A](a.p0, base + j), _lds[S, A](a.p1, (b * Sk + j) * ks + koff + c), acc)
    _sts[S, A](a.p2, bi * qs + c, _mul[A](_rnd[S, A](acc), _fw[A](a.f0)))


@always_inline
def _att_dkv_body[S: DType, A: DType](t: Int, a: WArgs):
    """(b, j, h, d): dk = sum_i ds (q scale), dv = sum_i probs_drop dctx, into the k / v gradient (the k / v
    buffer's strides). p0 ds, p1 q, p2 the dropped weights, p3 dctx, p4 dkv."""
    var T = _lo(a.i0)
    var Sk = _hi(a.i0)
    var Hn = _lo(a.i1)
    var hd = _hi(a.i1)
    var qs = _lo(a.i2)
    var ks = _hi(a.i2)
    var koff = _lo(a.i3)
    var voff = _hi(a.i3)
    var E = Hn * hd
    var scale = _fw[A](a.f0)
    var c = t % E
    var bj = t // E
    var j = bj % Sk
    var b = bj // Sk
    var h = c // hd
    var dk = Scalar[A](0)
    var dv = Scalar[A](0)
    for i in range(T):
        var w = ((b * Hn + h) * T + i) * Sk + j
        dk = _fma[A](_lds[S, A](a.p0, w), _rnd[S, A](_mul[A](_lds[S, A](a.p1, (b * T + i) * qs + c), scale)), dk)
        dv = _fma[A](_lds[S, A](a.p2, w), _lds[S, A](a.p3, (b * T + i) * E + c), dv)
    _sts[S, A](a.p4, bj * ks + koff + c, dk)
    _sts[S, A](a.p4, bj * ks + voff + c, dv)


@always_inline
def _kv_join_body[S: DType, SPLIT: Bool](t: Int, a: WArgs):
    """ATTENTION'S ADDED KEYS (add_bias_kv, add_zero_attn). The keys and values a query reads as rows of their own, (b, j, c) with
    c over [k | v], i1 wide: the i3 added rows first (the learned pair p1 where i4 is 1, then zeros), then the i0 (low) projected
    ones, which lie at p0 in rows of i2 (low) words from word i2 (high) on. PyTorch puts the added ones last: a sum over the
    keys runs in another order here. SPLIT: unit t of (b, j, c) over the projected rows alone, their part of the joined
    gradient p0 back to their place at p1."""
    var W = a.i1
    var Sn = _lo(a.i0)
    var Sj = Sn + a.i3
    var rs = _lo(a.i2)
    var c = t % W
    var r = t // W
    comptime if SPLIT:
        var j = r % Sn
        var b = r // Sn
        a.p1.unsafe_bitcast[Scalar[S]]().unsafe_store(
            (b * Sn + j) * rs + _hi(a.i2) + c, a.p0.unsafe_bitcast[Scalar[S]]().unsafe_load((b * Sj + a.i3 + j) * W + c))
    else:
        var j = r % Sj
        var b = r // Sj
        var word = Scalar[S](0)
        if j >= a.i3:
            word = a.p0.unsafe_bitcast[Scalar[S]]().unsafe_load((b * Sn + j - a.i3) * rs + _hi(a.i2) + c)
        elif j == 0 and a.i4 != 0:
            word = a.p1.unsafe_bitcast[Scalar[S]]().unsafe_load(c)
        a.p2.unsafe_bitcast[Scalar[S]]().unsafe_store(t, word)


@always_inline
def _pad_body[S: DType, A: DType, BACK: Bool](t: Int, a: WArgs):
    """A pad layer over planes of i0 by i1 words, i2 rows above and i3 columns before them, padded to i4 by i5, by the rule i6 of
    x_cnn/ops.mojo `_pad_src`: word t of the padded planes p1, f0 outside where nothing stands there. BACK: word t of the input
    planes takes into p1 the gradients p0 of every place it stands at, ascending: the margin before, its own place, the margin
    behind."""
    var H = a.i0
    var W = a.i1
    comptime if BACK:
        var w = t % W
        var r = t // W
        var h = r % H
        var plane = (r // H) * a.i4
        var acc = Scalar[A](0)
        for sh in range(3):
            var y0 = 0 if sh == 0 else (max(h + a.i2, 0) if sh == 1 else max(a.i2 + H, 0))
            var y1 = a.i2 if sh == 0 else (min(h + a.i2 + 1, a.i4) if sh == 1 else a.i4)
            for y in range(y0, min(y1, a.i4)):
                if _pad_src(y, a.i2, H, a.i6) != h:
                    continue
                for sw in range(3):
                    var x0 = 0 if sw == 0 else (max(w + a.i3, 0) if sw == 1 else max(a.i3 + W, 0))
                    var x1 = a.i3 if sw == 0 else (min(w + a.i3 + 1, a.i5) if sw == 1 else a.i5)
                    for x in range(x0, min(x1, a.i5)):
                        if _pad_src(x, a.i3, W, a.i6) == w:
                            acc = _add[A](acc, _lds[S, A](a.p0, (plane + y) * a.i5 + x))
        _acc_into[S, A](a.p1, t, acc)
    else:
        var r = t // a.i5
        var h = _pad_src(r % a.i4, a.i2, H, a.i6)
        var w = _pad_src(t % a.i5, a.i3, W, a.i6)
        if h >= 0 and w >= 0:
            a.p1.unsafe_bitcast[Scalar[S]]().unsafe_store(t, a.p0.unsafe_bitcast[Scalar[S]]().unsafe_load(((r // a.i4) * H + h) * W + w))
        else:
            _sts[S, A](a.p1, t, _fw[A](a.f0))


@always_inline
def _concat_body[S: DType, A: DType](t: Int, a: WArgs):
    """out[t] of sources p0..p5 joined on one axis: widths i0..i5 (0: unused), the joined width i6, the inner
    stride i7."""
    var Wt = a.i6
    var inner = a.i7
    var r = t // inner
    var pos = r % Wt
    var outer = r // Wt
    var rest = t - r * inner
    var start = 0
    var w = a.i0
    var src = a.p0
    if pos >= a.i0:
        start = a.i0
        w = a.i1
        src = a.p1
        if pos >= start + a.i1:
            start += a.i1
            w = a.i2
            src = a.p2
            if pos >= start + a.i2:
                start += a.i2
                w = a.i3
                src = a.p3
                if pos >= start + a.i3:
                    start += a.i3
                    w = a.i4
                    src = a.p4
                    if pos >= start + a.i4:
                        start += a.i4
                        w = a.i5
                        src = a.p5
    a.p6.unsafe_bitcast[Scalar[S]]().unsafe_store(t, src.unsafe_bitcast[Scalar[S]]().unsafe_load((outer * w + pos - start) * inner
                                                                                    + rest))


#: the Sequential loss codes the wide model trains beyond mse, cross_entropy and l1 (autograd/model.mojo LOSS_*)
comptime WIDE_LOSS_BCE_LOGITS = 2
comptime WIDE_LOSS_HUBER = 3
comptime WIDE_LOSS_SMOOTH_L1 = 6
comptime WIDE_LOSS_NLL = 7
comptime WIDE_LOSS_KL_DIV = 8
comptime WIDE_LOSS_BCE = 12
comptime WIDE_LOSS_POISSON = 13
comptime WIDE_LOSS_SOFT_MARGIN = 14
comptime WIDE_LOSS_MULTILABEL = 15
comptime WIDE_LOSS_HINGE = 16
#: KLDivLoss(log_target=True) as `_loss2_opt_coded` names it (no code of the member's)
comptime WIDE_LOSS_KL_LOG = 40


@always_inline
def _log1p[A: DType](x: Scalar[A]) -> Scalar[A]:
    comptime assert not (is_apple_gpu() and A == DType.float64), (
        "seq_wide: a hardware float64 compute type reached an Apple GPU kernel; the Apple column's float64 is W64"
    )
    comptime if A == W64:
        return rebind[Scalar[A]](sd_log1p(rebind[UInt64](x)))  # the one body on the W64 words
    elif not is_apple_gpu() and A == DType.float64:
        return rebind[Scalar[A]](log1p64(rebind[Float64](x)))
    else:
        return rebind[Scalar[A]](ftz(identical_log1p(rebind[Float32](x))))


@always_inline
def _abs[A: DType](x: Scalar[A]) -> Scalar[A]:
    return x if _ge_w[A](x, Scalar[A](0)) else _neg_w[A](x)


@always_inline
def _sgn[A: DType](x: Scalar[A]) -> Scalar[A]:
    if _gt_w[A](x, Scalar[A](0)):
        return _one_w[A]()
    if _lt_w[A](x, Scalar[A](0)):
        return _k[A](_K_NEG_ONE, -1.0)
    return Scalar[A](0)


@always_inline
def _loss2_term[A: DType](kind: Int, variant: Int, p: Scalar[A], y: Scalar[A], k: Scalar[A]) -> Tuple[Scalar[A], Scalar[A]]:
    """(the element's loss term, its derivative in p), PyTorch's definitions: huber (delta k), smooth_l1 (beta k),
    bce_with_logits (pos_weight k; multilabel_soft_margin is its k = 1 body), kl_div (log_target False), bce on
    probabilities (logs clamped at -100, the derivative's denominator at 1e-12), poisson_nll (variant 0 log_input,
    1 not, 2 log_input and full, 3 full; eps k), soft_margin, hinge_embedding (margin k)."""
    var one = _one_w[A]()
    var zero = Scalar[A](0)
    var half = _k[A](_K_HALF, 0.5)
    if kind == WIDE_LOSS_HUBER or kind == WIDE_LOSS_SMOOTH_L1:
        var d = _sub[A](p, y)
        var ad = _abs[A](d)
        if kind == WIDE_LOSS_HUBER:
            # ATen's huber_loss: |d| < delta takes the square (lane audit-wide: `<=` before; the two forms meet at
            # |d| = delta in exact arithmetic, not always in its rounding); its backward is d up to |d| = delta
            if _lt_w[A](ad, k):
                return (_mul[A](half, _mul[A](d, d)), d)
            return (_mul[A](k, _sub[A](ad, _mul[A](half, k))), _mul[A](k, _sgn[A](d)))
        if _eq_w[A](k, zero):
            return (ad, _sgn[A](d))
        if _lt_w[A](ad, k):
            return (_div[A](_mul[A](half, _mul[A](d, d)), k), _div[A](d, k))
        return (_sub[A](ad, _mul[A](half, k)), _sgn[A](d))
    if kind == WIDE_LOSS_BCE_LOGITS or kind == WIDE_LOSS_MULTILABEL:
        var w = _fma[A](_sub[A](k, one), y, one)  # 1 + (pos_weight - 1) y
        var mx = _neg_w[A](p) if _lt_w[A](p, zero) else zero
        var sp = _add[A](_log1p[A](_exp[A](_neg_w[A](_abs[A](p)))), mx)
        var term = _fma[A](_sub[A](one, y), p, _mul[A](w, sp))
        return (term, _sub[A](_mul[A](_sigmoid[A](p), w), _mul[A](k, y)))
    if kind == WIDE_LOSS_KL_DIV:
        var term = zero
        if _gt_w[A](y, zero):
            term = _mul[A](y, _sub[A](_log[A](y), p))
        return (term, _neg_w[A](y))
    if kind == WIDE_LOSS_BCE:
        var lp = _log[A](p)
        var lq = _log[A](_sub[A](one, p))
        var log_cap = _k[A](_K_NEG_100, -100.0)
        if _lt_w[A](lp, log_cap):
            lp = log_cap
        if _lt_w[A](lq, log_cap):
            lq = log_cap
        var term = _neg_w[A](_fma[A](y, lp, _mul[A](_sub[A](one, y), lq)))
        var den = _mul[A](_sub[A](one, p), p)
        var lo = _k[A](_K_1EM12, 1.0e-12)
        if _lt_w[A](den, lo):
            den = lo
        return (term, _div[A](_sub[A](p, y), den))
    if kind == WIDE_LOSS_POISSON:
        var term: Scalar[A]
        var dp: Scalar[A]
        if variant == 0 or variant == 2:
            var e = _exp[A](p)
            term = _sub[A](e, _mul[A](y, p))
            dp = _sub[A](e, y)
        else:
            var pe = _add[A](p, k)
            term = _sub[A](p, _mul[A](y, _log[A](pe)))
            dp = _sub[A](one, _div[A](y, pe))
        if (variant == 2 or variant == 3) and _gt_w[A](y, one):
            var tau = _k[A](_K_TAU, 6.283185307179586)
            var st = _sub[A](_mul[A](y, _log[A](y)), y)
            term = _add[A](term, _add[A](st, _mul[A](half, _log[A](_mul[A](tau, y)))))
        return (term, dp)
    if kind == WIDE_LOSS_SOFT_MARGIN:
        var z = _neg_w[A](_mul[A](y, p))
        return (_log1p[A](_exp[A](z)), _neg_w[A](_mul[A](y, _sigmoid[A](z))))
    # hinge_embedding: x where y != -1, plus max(0, margin - x) where y != 1
    var term = zero
    var dp = zero
    if _ne_w[A](y, _neg_w[A](one)):
        term = p
        dp = one
    if _ne_w[A](y, one):
        var mm = _sub[A](k, p)
        if _gt_w[A](mm, zero):
            term = _add[A](term, mm)
            dp = _sub[A](dp, one)
    return (term, dp)


@always_inline
def _loss2_coded[S: DType, A: DType](t: Int, a: WArgs, code: Int):
    """Row t's sum of loss terms (A p2[t]) and its gradient (p3 = the term's derivative times the norm f0). p0 the
    output, p1 the targets (int32 class codes for nll, else dense of the storage type); i0 O, i1 the loss code,
    i2 the poisson variant; f1 the loss scalar. nll: -x[c] (a NaN class word cannot occur: codes are labels)."""
    var O = a.i0
    var norm = _fw[A](a.f0)
    var k = _fw[A](a.f1)
    var acc = Scalar[A](0)
    if code == WIDE_LOSS_NLL:
        var c = _i32(a.p1, t)
        for j in range(O):
            var g = Scalar[A](0)
            if j == c:
                acc = _neg_w[A](_lds[S, A](a.p0, t * O + j))
                g = _neg_w[A](norm)
            _sts[S, A](a.p3, t * O + j, g)
        _sta[A](a.p2, t, acc)
        return
    for j in range(O):
        var i = t * O + j
        # i3: the targets are the class codes of a bce_with_logits classifier (one logit, the code 0 / 1 its target)
        var y = _fi[A](_i32(a.p1, t)) if a.i3 != 0 else _lds[S, A](a.p1, i)
        var r = _loss2_term[A](code, a.i2, _lds[S, A](a.p0, i), y, k)
        acc = _add[A](acc, r[0])
        _sts[S, A](a.p3, i, _mul[A](r[1], norm))
    _sta[A](a.p2, t, acc)


@always_inline
def _loss2_body[S: DType, A: DType](t: Int, a: WArgs):
    """`_loss2_coded` with the loss code read from the arguments (a.i1)."""
    _loss2_coded[S, A](t, a, a.i1)


@always_inline
def _loss2_opt_coded[S: DType, A: DType](t: Int, a: WArgs, code: Int):
    """`_loss2_coded` of a loss object with options (lane w1422): each element's term and derivative times its output's weight
    p4[j] where i4 is 1 (PyTorch's BCELoss, BCEWithLogitsLoss and MultiLabelSoftMarginLoss: the weights rescale, they do not
    normalize), and KLDivLoss(log_target=True), whose targets y are logs: e^y (y - p), with the derivative -e^y."""
    var O = a.i0
    var norm = _fw[A](a.f0)
    var k = _fw[A](a.f1)
    var acc = Scalar[A](0)
    for j in range(O):
        var i = t * O + j
        var p = _lds[S, A](a.p0, i)
        var y = _fi[A](_i32(a.p1, t)) if a.i3 != 0 else _lds[S, A](a.p1, i)
        var term: Scalar[A]
        var dp: Scalar[A]
        if code == WIDE_LOSS_KL_LOG:
            var e = _exp[A](y)
            term = _mul[A](e, _sub[A](y, p))
            dp = _neg_w[A](e)
        else:
            var told = _loss2_term[A](code, a.i2, p, y, k)
            term = told[0]
            dp = told[1]
        if a.i4 != 0:
            var w = _lds[S, A](a.p4, j)
            term = _mul[A](term, w)
            dp = _mul[A](dp, w)
        acc = _add[A](acc, term)
        _sts[S, A](a.p3, i, _mul[A](dp, norm))
    _sta[A](a.p2, t, acc)


@always_inline
def _ce_opt_body[S: DType, A: DType](t: Int, a: WArgs):
    """Row t of cross_entropy with label smoothing e and class weights w, or (i1 1) of nll with class weights: with the class c the
    row's target is a_j = (1 - e) w_c [j = c] + (e / C) w_j, its loss - sum a_j log p_j, and its derivative in the logits
    p_j sum(a) - a_j (nll's, whose inputs are the logs: - a_j). p0 the logits, p1 int32 classes, p2 the rows' losses (A), p3
    the gradient; i0 C; f1 1 - e, f2 e / C; i2 1: the weights p4, and i3 1: one over the sum of the rows' class weights
    at p5 (A), by which the loss and the gradient are multiplied here (PyTorch's weighted mean); else the gradient by f0."""
    var O = a.i0
    var base = t * O
    var c = _i32(a.p1, t)
    var own = _fw[A](a.f1)
    var each = _fw[A](a.f2)
    var norm = _fw[A](a.f0)
    if a.i3 != 0:
        norm = _lda[A](a.p5, 0)
    if a.i2 != 0:
        own = _mul[A](own, _lds[S, A](a.p4, c))
    var m = Scalar[A](0)
    var ls = Scalar[A](0)
    var whole = own
    if a.i1 == 0:
        m = _lds[S, A](a.p0, base)
        for j in range(1, O):
            var v = _lds[S, A](a.p0, base + j)
            if _gt_w[A](v, m):
                m = v
        var s = Scalar[A](0)
        for j in range(O):
            s = _add[A](s, _exp[A](_sub[A](_lds[S, A](a.p0, base + j), m)))
            whole = _add[A](whole, _mul[A](each, _lds[S, A](a.p4, j)) if a.i2 != 0 else each)
        ls = _log[A](s)
    var loss = Scalar[A](0)
    for j in range(O):
        var lp = _lds[S, A](a.p0, base + j)
        var share = _mul[A](each, _lds[S, A](a.p4, j)) if a.i2 != 0 else each
        if j == c:
            share = _add[A](share, own)
        var g = _neg_w[A](share)
        if a.i1 == 0:
            lp = _rnd[S, A](_sub[A](_sub[A](lp, m), ls))
            g = _sub[A](_mul[A](_exp[A](lp), whole), share)
        if _ne_w[A](share, Scalar[A](0)):  # (a class without a share adds nothing, even at a log of - infinity)
            loss = _sub[A](loss, _mul[A](share, lp))
        _sts[S, A](a.p3, base + j, _mul[A](g, norm))
    _sta[A](a.p2, t, _mul[A](loss, norm) if a.i3 != 0 else loss)


@always_inline
def _opt2_coded[S: DType, A: DType, HOME: Bool = False](t: Int, a: WArgs, code: Int):
    """One parameter's step of the remaining optimizers, torch.optim's single-tensor formulas, each tensor op rounded
    to the storage type. p0 params, p1 grads, p2 / p3 / p4 the buffers; i0 kind (sequence/ops.mojo OPT_*: 3 rmsprop,
    4 adagrad, 7 lion, 8 adamax, 9 nadam; 12 radam, 13 adadelta), i1 flags (rmsprop centered, nadam / radam
    decoupled weight decay); f0 lr (nadam / radam: 1 - lr wd), f1 momentum or beta1 (adagrad lr_decay unused here),
    f2 alpha / beta2 / rho, f3 eps, f4 weight_decay, f5 .. f7 the step's host scalars (the caller's notes).
      rmsprop  p2 momentum buffer (centered: the gradient average, its momentum in p4), p3 square_avg
      adagrad  p3 the sum of squares; f5 lr / (1 + (t - 1) lr_decay)
      adamax   p2 exp_avg, p3 exp_inf; f5 lr / (1 - beta1^t)
      nadam    p2, p3 the moments; f5 -lr (1 - mu_t) / (1 - prod mu), f6 -lr mu_t+1 / (1 - prod mu mu_t+1), f7 1 - beta2^t
      radam    p2, p3 the moments; f5 its step size A, f6 1 when rectified (opt_torch_scalars64.mojo torch_radam_scalars)
      adadelta p2 acc_delta, p3 square_avg
      lion     p2 exp_avg; f1 beta1, f2 beta2"""
    var kind = code
    var one = _one_w[A]()
    var p = _lds[S, A](a.p0, t)
    var g = _lds[S, A](a.p1, t)
    var wd = _fw[A](a.f4)
    var eps = _fw[A](a.f3)
    var decoupled = (a.i1 & 1) != 0 and (kind == 9 or kind == 12)
    if kind == 7:
        var lr = _fw[A](a.f0)
        if _ne_w[A](wd, Scalar[A](0)):
            p = _rnd[S, A](_mul[A](p, _sub[A](one, _mul[A](lr, wd))))
        var m = _lds[S, A](a.p2, t)
        var u = _sgn[A](_rnd[S, A](_lerp[A](m, g, _sub[A](one, _fw[A](a.f1)))))
        _stp[S, A, HOME](a.p0, t, _sub[A](p, _mul[A](lr, u)))
        _sts[S, A](a.p2, t, _lerp[A](m, g, _sub[A](one, _fw[A](a.f2))))
        return
    if decoupled:
        if _ne_w[A](wd, Scalar[A](0)):
            p = _rnd[S, A](_mul[A](p, _fw[A](a.f0)))
    elif _ne_w[A](wd, Scalar[A](0)):
        g = _rnd[S, A](_fma[A](p, wd, g))
    if kind == 3:
        var alpha = _fw[A](a.f2)
        var centered = (a.i1 & 1) != 0
        var v = _rnd[S, A](_mul[A](_lds[S, A](a.p3, t), alpha))
        v = _rnd[S, A](_add[A](v, _mul[A](_mul[A](_sub[A](one, alpha), g), g)))
        _sts[S, A](a.p3, t, v)
        var avg: Scalar[A]
        if centered:
            var ga = _rnd[S, A](_lerp[A](_lds[S, A](a.p2, t), g, _sub[A](one, alpha)))
            _sts[S, A](a.p2, t, ga)
            avg = _rnd[S, A](_sqrt[A](_rnd[S, A](_sub[A](v, _mul[A](ga, ga)))))
        else:
            avg = _rnd[S, A](_sqrt[A](v))
        avg = _rnd[S, A](_add[A](avg, eps))
        var mom = _fw[A](a.f1)
        var lr = _fw[A](a.f0)
        if _gt_w[A](mom, Scalar[A](0)):
            var mb = a.p4 if centered else a.p2
            var buf = _rnd[S, A](_add[A](_rnd[S, A](_mul[A](_lds[S, A](mb, t), mom)), _div[A](g, avg)))
            _sts[S, A](mb, t, buf)
            _stp[S, A, HOME](a.p0, t, _add[A](p, _mul[A](_neg_w[A](lr), buf)))
        else:
            _stp[S, A, HOME](a.p0, t, _add[A](p, _mul[A](_neg_w[A](lr), _div[A](g, avg))))
        return
    if kind == 4:
        var v = _rnd[S, A](_add[A](_lds[S, A](a.p3, t), _mul[A](g, g)))
        _sts[S, A](a.p3, t, v)
        var std = _rnd[S, A](_add[A](_rnd[S, A](_sqrt[A](v)), eps))
        _stp[S, A, HOME](a.p0, t, _add[A](p, _mul[A](_neg_w[A](_fw[A](a.f5)), _div[A](g, std))))
        return
    var b1 = _fw[A](a.f1)
    var b2 = _fw[A](a.f2)
    if kind == 13:
        # adadelta: rho is f2
        var v = _rnd[S, A](_mul[A](_lds[S, A](a.p3, t), b2))
        v = _rnd[S, A](_add[A](v, _mul[A](_mul[A](_sub[A](one, b2), g), g)))
        _sts[S, A](a.p3, t, v)
        var std = _rnd[S, A](_sqrt[A](_rnd[S, A](_add[A](v, eps))))
        var acc = _lds[S, A](a.p2, t)
        var delta = _rnd[S, A](_sqrt[A](_rnd[S, A](_add[A](acc, eps))))
        delta = _rnd[S, A](_mul[A](_rnd[S, A](_div[A](delta, std)), g))
        acc = _rnd[S, A](_mul[A](acc, b2))
        acc = _rnd[S, A](_add[A](acc, _mul[A](_mul[A](_sub[A](one, b2), delta), delta)))
        _sts[S, A](a.p2, t, acc)
        _stp[S, A, HOME](a.p0, t, _add[A](p, _mul[A](_neg_w[A](_fw[A](a.f0)), delta)))
        return
    var m = _rnd[S, A](_lerp[A](_lds[S, A](a.p2, t), g, _sub[A](one, b1)))
    _sts[S, A](a.p2, t, m)
    if kind == 8:
        var ei = _rnd[S, A](_mul[A](_lds[S, A](a.p3, t), b2))
        var ag = _rnd[S, A](_add[A](_abs[A](g), eps))
        if _gt_w[A](ag, ei) or _isnan_w[A](ag):
            ei = ag
        _sts[S, A](a.p3, t, ei)
        _stp[S, A, HOME](a.p0, t, _add[A](p, _mul[A](_neg_w[A](_fw[A](a.f5)), _div[A](m, ei))))
        return
    var v = _rnd[S, A](_mul[A](_lds[S, A](a.p3, t), b2))
    v = _rnd[S, A](_add[A](v, _mul[A](_mul[A](_sub[A](one, b2), g), g)))
    _sts[S, A](a.p3, t, v)
    if kind == 9:
        var denom = _rnd[S, A](_add[A](_rnd[S, A](_sqrt[A](_rnd[S, A](_div[A](v, _fw[A](a.f7))))), eps))
        p = _rnd[S, A](_add[A](p, _mul[A](_fw[A](a.f5), _div[A](g, denom))))
        _stp[S, A, HOME](a.p0, t, _add[A](p, _mul[A](_fw[A](a.f6), _div[A](m, denom))))
        return
    # radam
    if a.f6 != 0:
        var den = _rnd[S, A](_add[A](_rnd[S, A](_sqrt[A](v)), eps))
        _stp[S, A, HOME](a.p0, t, _sub[A](p, _mul[A](_fw[A](a.f5), _div[A](m, den))))
    else:
        _stp[S, A, HOME](a.p0, t, _sub[A](p, _mul[A](_fw[A](a.f5), m)))


# clip_grad_norm_ in the library's one order (autograd/optim.mojo "clip_grad_norm_, ONE ORDER": the leaves of each
# tensor, the tree over them, its square root; the norms' squares by the same leaves and tree; the coefficient), its
# schedule and its table (`clip_tensor_table`), in this model's words A. The arithmetic is another type's, so the
# statements are written again here; the order, the grouping and the table are that module's.
@always_inline
def _clip_tree[A: DType](nodes: BP, at: Int, count: Int, stride: Int) -> Scalar[A]:
    """The fixed balanced tree over `count` words from nodes[at], `stride` apart, in place."""
    var width = count
    while width > 1:
        var pairs = width // 2
        for q in range(pairs):
            _sta[A](nodes, at + q * stride,
                    _add[A](_lda[A](nodes, at + 2 * q * stride), _lda[A](nodes, at + (2 * q + 1) * stride)))
        if width % 2 != 0:
            _sta[A](nodes, at + pairs * stride, _lda[A](nodes, at + (width - 1) * stride))
        width = width - pairs
    return _lda[A](nodes, at)


@always_inline
def _clip_group_body[S: DType, A: DType](t: Int, a: WArgs):
    """W_SQSUM: group t of every tensor's groups of i1 leaves: p0 the gradient, p1 the nodes (one a leaf), p2 the
    table, i0 the tensors."""
    var nt = a.i0
    var starts = 2 * (nt + 1)  # each tensor's first group
    var j = 0
    var hi = nt - 1
    while j < hi:
        var mid = (j + hi + 1) // 2
        if _i32(a.p2, starts + mid) <= t:
            j = mid
        else:
            hi = mid - 1
    var first = _i32(a.p2, j)
    var end = _i32(a.p2, j + 1)
    var node = _i32(a.p2, nt + 1 + j)
    var leaf = contract_leaf_size(end - first)
    var at = (t - _i32(a.p2, starts + j)) * a.i1
    var count = min(a.i1, (end - first + leaf - 1) // leaf - at)
    for q in range(count):
        var lo = first + (at + q) * leaf
        var acc = Scalar[A](0)
        for r in range(lo, min(lo + leaf, end)):
            var v = _lds[S, A](a.p0, r)
            acc = _fma[A](v, v, acc)
        _sta[A](a.p1, node + at + q, acc)
    _ = _clip_tree[A](a.p1, node + at, count, 1)


@always_inline
def _clip_coef_body[A: DType](a: WArgs):
    """W_CLIP_COEF, one thread: every tensor's norm from its group nodes (p0; p2 the table, i0 the tensors, i1 the
    leaves a group), their total, and min(1, f0 / (total + 1e-6)) into p1[0]. p1 holds CLIP_CELL_WORDS: [2] the open
    leaf's sum, [3 ..] a word a level of the closed ones (autograd/optim.mojo clip_total_add)."""
    var nt = a.i0
    var leaf = contract_leaf_size(nt)
    for j in range(nt):
        var node = _i32(a.p2, nt + 1 + j)
        var groups = (_i32(a.p2, nt + 2 + j) - node + a.i1 - 1) // a.i1
        var norm = _sqrt[A](_clip_tree[A](a.p0, node, groups, a.i1))
        var s = Scalar[A](0) if j % leaf == 0 else _lda[A](a.p1, 2)
        s = _fma[A](norm, norm, s)
        var last = j + 1 == nt
        if (j + 1) % leaf != 0 and not last:
            _sta[A](a.p1, 2, s)
            continue
        var closed = j // leaf
        var level = 0
        while closed > 0 and (last or (closed & 1) != 0):
            if (closed & 1) != 0:
                s = _add[A](_lda[A](a.p1, 3 + level), s)
            closed = closed >> 1
            level += 1
        if not last:
            _sta[A](a.p1, 3 + level, s)
            continue
        var coef = _div[A](_fw[A](a.f0), _add[A](_sqrt[A](s), _k[A](_K_1EM6, 1.0e-6)))
        if _gt_w[A](coef, _one_w[A]()):
            coef = _one_w[A]()
        _sta[A](a.p1, 0, coef)


@always_inline
def _opt2_body[S: DType, A: DType](t: Int, a: WArgs):
    """`_opt2_coded` with the optimizer kind read from the arguments (a.i0)."""
    _opt2_coded[S, A](t, a, a.i0)


# ---------------------------------------------------------------- one formula per kernel on the Apple column
# Audit w524a (AGENTS.md part 6: "a kernel does not choose among many float formulas by a run-time code", after Apple's
# shader compiler looped for ever on the elementwise losses). Four operations pick their formula from a run-time code:
# W_ACT2_FWD / W_ACT2_BWD (the activation, a.i0), W_LOSS2 (the loss, a.i1) and W_OPT2 (the optimizer, a.i0). On the
# Apple column's W64 words every formula is tens to hundreds of soft_f64 integer instructions, so there each is
# launched with its code fixed at compile time: OP + _W_CODED (code + 1), one formula per kernel (`_launch_coded`
# picks it once per launch on the host; `_wide_coded` puts the constant code where the body reads it, and the
# bodies, all inlined, fold to that one formula). The bodies are the same functions: one body, the same words. Every
# other instantiation (the host, NVIDIA and AMD float64, every float16 model) launches the plain OP and reads the
# code at run time, as before: their kernels and bits do not change.
comptime _W_CODED = 1 << 12  # above every W_* code


@always_inline
def _wide_coded[S: DType, A: DType, BASE: Int, CODE: Int](t: Int, a: WArgs):
    """`wide_apply`'s arm of BASE with its run-time code replaced by the compile-time CODE (the note above)."""
    comptime assert BASE == W_ACT2_FWD or BASE == W_ACT2_BWD or BASE == W_LOSS2 or BASE == W_LOSS2_OPT or BASE == W_OPT2, (
        "seq_wide: a compile-time code is only given to the activation, loss and optimizer operations"
    )
    # (the argument struct is never copied and changed in a kernel: that form reads zeros on an Apple GPU,
    # tools/ops/check_metal_pointers.py "args-copy"; the code goes to the body as its own parameter)
    comptime if BASE == W_ACT2_FWD:
        _sts[S, A](a.p1, t, _act2[A](CODE, a.i1, _lds[S, A](a.p0, t), _fw[A](a.f0)))
    elif BASE == W_ACT2_BWD:
        _acc_into[S, A](a.p2, t, _act2_vjp[A](CODE, a.i1, _lds[S, A](a.p0, t), _lds[S, A](a.p1, t), _fw[A](a.f0)))
    elif BASE == W_LOSS2:
        _loss2_coded[S, A](t, a, CODE)
    elif BASE == W_LOSS2_OPT:
        _loss2_opt_coded[S, A](t, a, CODE)
    else:
        _opt2_coded[S, A](t, a, CODE)


@always_inline
def wide_apply[S: DType, A: DType, OP: Int](t: Int, a: WArgs):
    """Element t of operation OP (the W_* notes above), the one body of both columns."""
    comptime if OP >= _W_CODED:
        _wide_coded[S, A, OP % _W_CODED, OP // _W_CODED - 1](t, a)
    elif OP == W_FILL:
        _sts[S, A](a.p0, t, _fw[A](a.f0))
    elif OP == W_FILL_A:
        _sta[A](a.p0, t, _fw[A](a.f0))
    elif OP == W_FILL32:
        a.p0.unsafe_bitcast[Float32]().unsafe_store(t, bitcast[DType.float32](UInt32(a.i0 & 0xFFFFFFFF)))
    elif OP == W_CAST_IN or OP == W_CAST_IN_STEPS:
        var off = _w_cast_off[OP == W_CAST_IN_STEPS](t, a)
        var bits = UInt64(0)
        for b in range(a.i1):
            bits = bits | (UInt64(a.p0.unsafe_load(off + b)) << UInt64(8 * b))
        _sts[S, A](a.p1, t, _raw[A](bits, a.i0, a.i1))
    elif OP == W_INIT32:
        var g = Args()
        g.p0 = _f32p(a.p0)
        g.i2 = a.i0
        g.i3 = a.i1
        g.i4 = a.i2
        g.i5 = a.i3
        g.i6 = a.i4
        g.f0 = bitcast[DType.float32](UInt32(a.i5 & 0xFFFFFFFF))
        op_agm_init_uniform(t, g)
    elif OP == W_INIT_NORMAL32:
        # lane w640 (S5): the float32 path's normal draw (the same body, the same counters), as W_INIT32's uniform
        var g = Args()
        g.p0 = _f32p(a.p0)
        g.i2 = a.i0
        g.i3 = a.i1
        g.i4 = a.i2
        g.i5 = a.i3
        g.i6 = a.i4
        g.f0 = bitcast[DType.float32](UInt32(a.i5 & 0xFFFFFFFF))
        op_agm_init_normal(t, g)
    elif OP == W_WIDEN32:
        a.p1.unsafe_bitcast[Scalar[S]]().unsafe_store(t, _widen32[S](a.p0.unsafe_bitcast[Float32]().unsafe_load(t)))
    elif OP == W_PERM:
        _perm_body(t, a)
    elif OP == W_GATHER:
        var cols = a.i0
        var r = t // cols
        var c = t - r * cols
        var row = Int(a.p1.unsafe_bitcast[Int32]().unsafe_load(a.i1 + r))
        a.p2.unsafe_bitcast[Scalar[S]]().unsafe_store(t, a.p0.unsafe_bitcast[Scalar[S]]().unsafe_load(row * cols + c))
    elif OP == W_GATHER_I32:
        var row = Int(a.p1.unsafe_bitcast[Int32]().unsafe_load(a.i1 + t))
        a.p2.unsafe_bitcast[Int32]().unsafe_store(t, a.p0.unsafe_bitcast[Int32]().unsafe_load(row))
    elif OP == W_COPY:
        a.p1.unsafe_bitcast[Scalar[S]]().unsafe_store(t, a.p0.unsafe_bitcast[Scalar[S]]().unsafe_load(t))
    elif OP == W_LINEAR_FWD:
        var K = a.i0
        var O = a.i1
        var r = t // O
        var o = t - r * O
        var acc = Scalar[A](0)
        for k in range(K):
            acc = _fma[A](_lds[S, A](a.p0, r * K + k), _lds[S, A](a.p1, k * O + o), acc)
        if a.i2 != 0:
            acc = _add[A](acc, _lds[S, A](a.p2, o))
        _sts[S, A](a.p3, t, acc)
    elif OP == W_LINEAR_DW:
        var R = a.i0
        var O = a.i2
        var k = t // O
        var o = t - k * O
        var K = a.i1
        var acc = Scalar[A](0)
        for r in range(R):
            acc = _fma[A](_lds[S, A](a.p0, r * K + k), _lds[S, A](a.p1, r * O + o), acc)
        _sts[S, A](a.p2, t, acc)
    elif OP == W_COLSUM:
        var R = a.i0
        var O = a.i1
        var acc = Scalar[A](0)
        for r in range(R):
            acc = _add[A](acc, _lds[S, A](a.p0, r * O + t))
        _sts[S, A](a.p1, t, acc)
    elif OP == W_LINEAR_DX:
        var K = a.i0
        var O = a.i1
        var r = t // K
        var k = t - r * K
        var acc = Scalar[A](0)
        for o in range(O):
            acc = _fma[A](_lds[S, A](a.p0, r * O + o), _lds[S, A](a.p1, k * O + o), acc)
        _acc_into[S, A](a.p2, t, acc)
    elif OP == W_ACT_FWD:
        _sts[S, A](a.p1, t, _act[A](a.i0, _lds[S, A](a.p0, t)))
    elif OP == W_ACT_BWD:
        _acc_into[S, A](a.p2, t, _act_vjp[A](a.i0, _lds[S, A](a.p0, t), _lds[S, A](a.p1, t)))
    elif OP == W_SOFTMAX_FWD:
        var W = a.i0
        var base = t * W
        var m = _lds[S, A](a.p0, base)
        for j in range(1, W):
            var v = _lds[S, A](a.p0, base + j)
            if _gt_w[A](v, m):
                m = v
        var s = Scalar[A](0)
        for j in range(W):
            s = _add[A](s, _exp[A](_sub[A](_lds[S, A](a.p0, base + j), m)))
        for j in range(W):
            _sts[S, A](a.p1, base + j, _div[A](_exp[A](_sub[A](_lds[S, A](a.p0, base + j), m)), s))
    elif OP == W_SOFTMAX_BWD:
        var W = a.i0
        var base = t * W
        var s = Scalar[A](0)
        for j in range(W):
            s = _fma[A](_lds[S, A](a.p1, base + j), _lds[S, A](a.p0, base + j), s)
        for j in range(W):
            var y = _lds[S, A](a.p0, base + j)
            _acc_into[S, A](a.p2, base + j, _mul[A](y, _sub[A](_lds[S, A](a.p1, base + j), s)))
    elif OP == W_LN_FWD:
        var W = a.i0
        var base = t * W
        var inv_w = _div[A](_one_w[A](), _fi[A](W))
        var s = Scalar[A](0)
        for j in range(W):
            s = _add[A](s, _lds[S, A](a.p0, base + j))
        var mean = _mul[A](s, inv_w)
        var q = Scalar[A](0)
        for j in range(W):
            var d = _sub[A](_lds[S, A](a.p0, base + j), mean)
            q = _fma[A](d, d, q)
        var rstd = _div[A](_one_w[A](), _sqrt[A](_add[A](_mul[A](q, inv_w), _fw[A](a.f0))))
        _sta[A](a.p4, t, mean)
        _sta[A](a.p5, t, rstd)
        for j in range(W):
            var xh = _mul[A](_sub[A](_lds[S, A](a.p0, base + j), mean), rstd)
            _sts[S, A](a.p3, base + j, _fma[A](xh, _lds[S, A](a.p1, j), _lds[S, A](a.p2, j)))
    elif OP == W_LN_BWD:
        var W = a.i0
        var base = t * W
        var mean = _lda[A](a.p3, t)
        var rstd = _lda[A](a.p4, t)
        var s1 = Scalar[A](0)
        var s2 = Scalar[A](0)
        for j in range(W):
            var g = _mul[A](_lds[S, A](a.p2, base + j), _lds[S, A](a.p1, j))
            var xh = _mul[A](_sub[A](_lds[S, A](a.p0, base + j), mean), rstd)
            s1 = _add[A](s1, g)
            s2 = _fma[A](g, xh, s2)
        var scale = _div[A](rstd, _fi[A](W))
        for j in range(W):
            var g = _mul[A](_lds[S, A](a.p2, base + j), _lds[S, A](a.p1, j))
            var xh = _mul[A](_sub[A](_lds[S, A](a.p0, base + j), mean), rstd)
            var inner = _sub[A](_sub[A](_mul[A](_fi[A](W), g), s1), _mul[A](xh, s2))
            _acc_into[S, A](a.p5, base + j, _mul[A](scale, inner))
    elif OP == W_LN_DPARAM:
        var R = a.i0
        var W = a.i1
        var dg = Scalar[A](0)
        var db = Scalar[A](0)
        for r in range(R):
            var dy = _lds[S, A](a.p1, r * W + t)
            var xh = _mul[A](_sub[A](_lds[S, A](a.p0, r * W + t), _lda[A](a.p2, r)), _lda[A](a.p3, r))
            dg = _fma[A](dy, xh, dg)
            db = _add[A](db, dy)
        _sts[S, A](a.p4, t, dg)
        _sts[S, A](a.p5, t, db)
    elif OP == W_DROP_FWD:
        var v = Scalar[A](0)
        if _keep(t, a):
            v = _mul[A](_lds[S, A](a.p0, t), _fw[A](a.f0))
        _sts[S, A](a.p1, t, v)
    elif OP == W_DROP_BWD:
        if _keep(t, a):
            _acc_into[S, A](a.p1, t, _mul[A](_lds[S, A](a.p0, t), _fw[A](a.f0)))
        else:
            _acc_into[S, A](a.p1, t, Scalar[A](0))
    elif OP == W_ADD:
        _sts[S, A](a.p2, t, _add[A](_lds[S, A](a.p0, t), _lds[S, A](a.p1, t)))
    elif OP == W_ADD_INTO:
        _acc_into[S, A](a.p1, t, _lds[S, A](a.p0, t))
    elif OP == W_MSE or OP == W_L1:
        var O = a.i0
        var norm = _fw[A](a.f0)
        var acc = Scalar[A](0)
        for c in range(O):
            var i = t * O + c
            var d = _rnd[S, A](_sub[A](_lds[S, A](a.p0, i), _lds[S, A](a.p1, i)))  # self - target, a tensor
            comptime if OP == W_MSE:
                acc = _fma[A](d, d, acc)
                _sts[S, A](a.p3, i, _mul[A](d, norm))  # mse_backward: norm (input - target), norm 2 / n or 2
            else:
                var sg = _one_w[A]() if _gt_w[A](d, Scalar[A](0)) else (
                    _k[A](_K_NEG_ONE, -1.0) if _lt_w[A](d, Scalar[A](0)) else Scalar[A](0))
                acc = _add[A](acc, d if _ge_w[A](d, Scalar[A](0)) else _neg_w[A](d))
                _sts[S, A](a.p3, i, _mul[A](sg, norm))  # abs backward sgn(d), mean backward 1 / n
        _sta[A](a.p2, t, acc)
    elif OP == W_CE:
        # cross_entropy = nll_loss(log_softmax(x)): log_softmax's output a tensor of the storage type, nll's VJP
        # -f0 at the label, log_softmax's VJP dlp - exp(lp) sum(dlp) (ATen's _log_softmax_backward_data)
        var O = a.i0
        var base = t * O
        var c = Int(a.p1.unsafe_bitcast[Int32]().unsafe_load(t))
        var m = _lds[S, A](a.p0, base)
        for j in range(1, O):
            var v = _lds[S, A](a.p0, base + j)
            if _gt_w[A](v, m):
                m = v
        var s = Scalar[A](0)
        for j in range(O):
            s = _add[A](s, _exp[A](_sub[A](_lds[S, A](a.p0, base + j), m)))
        var ls = _log[A](s)
        var sd = _rnd[S, A](_neg_w[A](_fw[A](a.f0)))
        var loss = Scalar[A](0)
        for j in range(O):
            var lp = _rnd[S, A](_sub[A](_sub[A](_lds[S, A](a.p0, base + j), m), ls))
            var dlp = Scalar[A](0)
            if j == c:
                loss = _neg_w[A](lp)
                dlp = sd
            _sts[S, A](a.p3, base + j, _sub[A](dlp, _mul[A](_exp[A](lp), sd)))
        _sta[A](a.p2, t, loss)
    elif OP == W_FOLD:
        var R = a.i0
        var blk = a.i1
        var acc = Scalar[A](0)
        for r in range(t * blk, min(R, (t + 1) * blk)):
            acc = _add[A](acc, _lda[A](a.p0, r))
        _sta[A](a.p1, t, acc)
    elif OP == W_TOTAL:
        var tot = Scalar[A](0)
        for b in range(a.i0):
            tot = _add[A](tot, _lda[A](a.p0, b))
        var loss = _rnd[S, A](_mul[A](tot, _fw[A](a.f0)))
        _sta[A](a.p1, 1, loss)
        _sta[A](a.p1, 0, _add[A](_lda[A](a.p1, 0), _mul[A](loss, _fw[A](a.f1))))
    elif OP == W_OPT:
        _opt_body[S, A](t, a)
    elif OP == W_ARGMAX:
        var O = a.i0
        var base = t * O
        var best = _lds[S, A](a.p0, base)
        var at = 0
        for j in range(1, O):
            var v = _lds[S, A](a.p0, base + j)
            if _gt_w[A](v, best):
                best = v
                at = j
        if O == 1:
            # lane seq-dtypes2: a bce_with_logits classifier's one logit: class 1 when it is positive
            at = 1 if _gt_w[A](best, Scalar[A](0)) else 0
        a.p1.unsafe_bitcast[Int32]().unsafe_store(t, Int32(at))
    elif OP == W_LABELS:
        var item = a.i0
        var code = Int(a.p0.unsafe_bitcast[Int32]().unsafe_load(t))
        for b in range(item):
            a.p2.unsafe_store(t * item + b, a.p1.unsafe_load(code * item + b))
    elif OP == W_PROBA2:
        var p = _rnd[S, A](_sigmoid[A](_lds[S, A](a.p0, t)))
        _sts[S, A](a.p1, 2 * t, _sub[A](_one_w[A](), p))
        _sts[S, A](a.p1, 2 * t + 1, p)
    # lane seq-dtypes2: the next layers, losses and optimizers
    elif OP == W_ACT2_FWD:
        _sts[S, A](a.p1, t, _act2[A](a.i0, a.i1, _lds[S, A](a.p0, t), _fw[A](a.f0)))
    elif OP == W_ACT2_BWD:
        _acc_into[S, A](a.p2, t, _act2_vjp[A](a.i0, a.i1, _lds[S, A](a.p0, t), _lds[S, A](a.p1, t), _fw[A](a.f0)))
    elif OP == W_SMAX_AX_FWD:
        _smax_ax_fwd[S, A](t, a)
    elif OP == W_SMAX_AX_BWD:
        _smax_ax_bwd[S, A](t, a)
    elif OP == W_CONV_DIRECT:
        _conv_body[S, A, False](t, a)
    elif OP == W_CONV_ADJ:
        _conv_body[S, A, True](t, a)
    elif OP == W_CONV_DW:
        _conv_dw_body[S, A](t, a)
    elif OP == W_CHSUM:
        _chsum_body[S, A](t, a)
    elif OP == W_POOL_FWD:
        _pool_fwd_body[S, A](t, a)
    elif OP == W_POOL_BWD:
        _pool_bwd_body[S, A](t, a)
    elif OP == W_BN_STATS:
        _bn_stats_body[S, A](t, a)
    elif OP == W_BN_FWD:
        var c = (t // a.i1) % a.i0
        var xh = _mul[A](_sub[A](_lds[S, A](a.p0, t), _lda[A](a.p4, c)), _lda[A](a.p5, c))
        _sts[S, A](a.p3, t, _fma[A](xh, _lds[S, A](a.p1, c), _lds[S, A](a.p2, c)))
    elif OP == W_BN_DPARAM:
        _bn_dparam_body[S, A](t, a)
    elif OP == W_BN_DX:
        _bn_dx_body[S, A](t, a)
    elif OP == W_CAST_IDS or OP == W_CAST_IDS_STEPS:
        # PyTorch's embedding ids (the float32 path's rule: a negative id counts from the end; a NaN, a fraction or
        # an id outside the table flags the call, refused on the host before any row is read)
        var off = _w_cast_off[OP == W_CAST_IDS_STEPS](t, a)
        var bits = UInt64(0)
        for b in range(a.i1):
            bits = bits | (UInt64(a.p0.unsafe_load(off + b)) << UInt64(8 * b))
        var v = _raw[A](bits, a.i0, a.i1)
        var num = a.i6
        var id = -1
        if (not _isnan_w[A](v) and _gt_w[A](v, _k[A](_K_NEG_2P31, -2147483648.0))
                and _lt_w[A](v, _k[A](_K_2P31, 2147483648.0))):
            var iv = _toi[A](v)
            if _eq_w[A](_fi[A](iv), v):
                if iv < 0:
                    iv += num
                if iv >= 0 and iv < num:
                    id = iv
        if id < 0:
            a.p2.unsafe_bitcast[Int32]().unsafe_store(0, Int32(1))
            id = 0
        a.p1.unsafe_bitcast[Int32]().unsafe_store(t, Int32(id))
    elif OP == W_GATHER32:
        var cols = a.i0
        var r = t // cols
        var c = t - r * cols
        var row = _i32(a.p1, a.i1 + r)
        a.p2.unsafe_bitcast[Int32]().unsafe_store(t, Int32(_i32(a.p0, row * cols + c)))
    elif OP == W_EMB_FWD:
        var Dm = a.i0
        var n = t // Dm
        a.p2.unsafe_bitcast[Scalar[S]]().unsafe_store(t, a.p1.unsafe_bitcast[Scalar[S]]().unsafe_load(_i32(a.p0, n) * Dm + t - n * Dm))
    elif OP == W_EMB_BWD:
        # lane audit-wide: the run-sorted scatter-add (the row's positions in ascending order, from the runs below):
        # O(ids) work a table word's run, where the scan over every id of the batch was O(vocab ids) a step; the same
        # fold order (ascending position), so the same words
        var Dm = a.i0
        var row = t // Dm
        var d = t - row * Dm
        var acc = Scalar[A](0)
        for r in range(_i32(a.p3, row), _i32(a.p3, row + 1)):
            acc = _add[A](acc, _lds[S, A](a.p1, _i32(a.p4, r) * Dm + d))
        _sts[S, A](a.p2, t, acc)
    elif OP == W_EMB_RUN:
        var g = Args()
        g.p0 = _f32p(a.p0)
        g.p1 = _f32p(a.p1)
        g.p2 = _f32p(a.p2)
        g.i0 = a.i0
        g.i1 = a.i1
        g.i2 = a.i2
        if a.i7 == 0:
            op_emb_scan_begin(t, g)
        elif a.i7 == 1:
            op_emb_scan_perm(t, g)
        elif a.i7 == 2:
            op_emb_sort_pack(t, g)
        elif a.i7 == 3:
            op_emb_sort_stage(t, g)
        else:
            op_emb_sort_begin(t, g)
    elif OP == W_MM_NT:
        var K = a.i0
        var O = a.i1
        var r = t // O
        var o = t - r * O
        var acc = Scalar[A](0)
        for k in range(K):
            acc = _fma[A](_lds[S, A](a.p0, r * K + k), _lds[S, A](a.p1, o * K + k), acc)
        if a.i2 != 0:
            acc = _add[A](acc, _lds[S, A](a.p2, o))
        _sts[S, A](a.p3, t, acc)
    elif OP == W_MM_ACC:
        var K = a.i0
        var O = a.i1
        var r = t // K
        var k = t - r * K
        var acc = Scalar[A](0)
        for o in range(O):
            acc = _fma[A](_lds[S, A](a.p0, r * O + o), _lds[S, A](a.p1, o * K + k), acc)
        _acc_into[S, A](a.p2, t, acc)
    elif OP == W_RNN_STEP:
        _rnn_step_body[S, A](t, a)
    elif OP == W_RNN_BSTEP:
        _rnn_bstep_body[S, A](t, a)
    elif OP == W_RNN_LAST:
        var H = _lo(a.i0)
        var T = _hi(a.i0)
        var b = t // H
        a.p1.unsafe_bitcast[Scalar[S]]().unsafe_store(t, a.p0.unsafe_bitcast[Scalar[S]]().unsafe_load((b * T + a.i1) * H + t - b * H))
    elif OP == W_ATT_PROBS:
        _att_probs_body[S, A](t, a)
    elif OP == W_ATT_CTX:
        _att_ctx_body[S, A](t, a)
    elif OP == W_ATT_DP:
        _att_dp_body[S, A](t, a)
    elif OP == W_ATT_DS:
        _att_ds_body[S, A](t, a)
    elif OP == W_ATT_DQ:
        _att_dq_body[S, A](t, a)
    elif OP == W_ATT_DKV:
        _att_dkv_body[S, A](t, a)
    elif OP == W_CONCAT:
        _concat_body[S, A](t, a)
    elif OP == W_SLICE_ADD:
        var w = a.i0
        var inner = a.i3
        var r = t // inner
        var pos = r % w
        var outer = r // w
        _acc_into[S, A](a.p1, t, _lds[S, A](a.p0, (outer * a.i1 + a.i2 + pos) * inner + t - r * inner))
    elif OP == W_MUL2:
        _sts[S, A](a.p2, t, _mul[A](_lds[S, A](a.p0, t), _lds[S, A](a.p1, t)))
    elif OP == W_MUL_ACC:
        _acc_into[S, A](a.p2, t, _mul[A](_lds[S, A](a.p0, t), _lds[S, A](a.p1, t)))
    elif OP == W_OPT2:
        _opt2_body[S, A](t, a)
    elif OP == W_SQSUM:
        _clip_group_body[S, A](t, a)
    elif OP == W_SCALE:
        var v = _lds[S, A](a.p0, t)
        if a.i0 != 0:
            var c = _fw[A](a.f1)
            if _gt_w[A](v, c):
                v = c
            elif _lt_w[A](v, _neg_w[A](c)):
                v = _neg_w[A](c)
            _sts[S, A](a.p0, t, v)
        elif a.i1 != 0:
            _sts[S, A](a.p0, t, _mul[A](v, _lda[A](a.p1, 0)))
        else:
            _sts[S, A](a.p0, t, _mul[A](v, _fw[A](a.f0)))
    elif OP == W_CLIP_COEF:
        _clip_coef_body[A](a)
    elif OP == W_LABEL_CODE:
        var off = a.i3 + t * a.i4
        var item = a.i1
        var code = -1
        for c in range(a.i6):
            var same = True
            for b in range(item):
                if a.p0.unsafe_load(off + b) != a.p2.unsafe_load(c * item + b):
                    same = False
                    break
            if same:
                code = c
                break
        if code < 0:
            a.p3.unsafe_bitcast[Int32]().unsafe_store(0, Int32(1))
            code = 0
        a.p1.unsafe_bitcast[Int32]().unsafe_store(t, Int32(code))
    elif OP == W_ACC_GRAD:
        if a.i0 != 0:
            a.p1.unsafe_bitcast[Scalar[S]]().unsafe_store(t, a.p0.unsafe_bitcast[Scalar[S]]().unsafe_load(t))
        else:
            _sts[S, A](a.p1, t, _add[A](_lds[S, A](a.p1, t), _lds[S, A](a.p0, t)))
    elif OP == W_LOSS2:
        _loss2_body[S, A](t, a)
    elif OP == W_OPT_AMSGRAD:
        _opt_body[S, A, True](t, a)
    elif OP == W_OPT_HOME:
        _opt_body[S, A, False, True](t, a)
    elif OP == W_OPT_AMSGRAD_HOME:
        _opt_body[S, A, True, True](t, a)
    elif OP == W_OPT2_HOME:
        _opt2_coded[S, A, True](t, a, a.i0)
    # lane w1422: the options
    elif OP == W_RNN_STEP_RELU:
        _rnn_step_body[S, A, True](t, a)
    elif OP == W_RNN_BSTEP_RELU:
        _rnn_bstep_body[S, A, True](t, a)
    elif OP == W_ATT_PROBS_ADDED:
        _att_probs_body[S, A, True](t, a)
    elif OP == W_KV_JOIN or OP == W_KV_SPLIT:
        _kv_join_body[S, OP == W_KV_SPLIT](t, a)
    elif OP == W_PAD_FWD or OP == W_PAD_BWD:
        _pad_body[S, A, OP == W_PAD_BWD](t, a)
    elif OP == W_CE_OPT:
        _ce_opt_body[S, A](t, a)
    elif OP == W_ROW_WEIGHT:
        _sta[A](a.p2, t, _lds[S, A](a.p0, _i32(a.p1, t)))
    elif OP == W_WEIGHT_INV:
        var tot = Scalar[A](0)
        for b in range(a.i0):
            tot = _add[A](tot, _lda[A](a.p0, b))
        _sta[A](a.p1, 0, _div[A](_one_w[A](), tot))
    elif OP == W_LOSS2_OPT:
        _loss2_opt_coded[S, A](t, a, a.i1)


def wide_kernel[S: DType, A: DType, OP: Int](
    p0: BP, p1: BP, p2: BP, p3: BP, p4: BP, p5: BP, p6: BP, p7: BP,
    i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64,
    f0: Int64, f1: Int64, f2: Int64, f3: Int64, f4: Int64, f5: Int64, f6: Int64, f7: Int64,
    n: Int64,
):
    """One thread per element of operation OP (the GPU columns)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n):
        var a = WArgs(p0, p1, p2, p3, p4, p5, p6, p7, Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6),
                      Int(i7), f0, f1, f2, f3, f4, f5, f6, f7)
        wide_apply[S, A, OP](t, a)


def wide_host[S: DType, A: DType, OP: Int](a: WArgs, n: Int, work: Int):
    """Operation OP on the CPU column: contiguous element ranges across the host's workers (`work`: the call's
    scalar operations, the grain rule's measure), the same body per element."""
    var tasks = host_predict_task_count_work(max(1, n), max(1, work))
    var chunk = host_predict_chunk(max(1, n), tasks)
    def task(worker: Int) {imm a, imm n, imm chunk}:
        for t in range(worker * chunk, min((worker + 1) * chunk, n)):
            wide_apply[S, A, OP](t, a)
    host_parallelize(task, tasks)


def _launch_coded[S: DType, A: DType, OP: Int, DEV: Bool](mut rt: WideRun[DEV], a: WArgs, code: Int, n: Int,
                                                          work: Int = 0) raises:
    """Operation OP (W_ACT2_FWD / W_ACT2_BWD, W_LOSS2, W_OPT2) whose run-time code is `code`: on W64 (the Apple
    column) the kernel of that one formula (the note above `_wide_coded`), chosen here once per launch (one compare
    per code on the host, outside every element loop); on every other word type the plain OP, which reads the code
    from its arguments, as before."""
    comptime if A == W64:
        comptime if OP == W_ACT2_FWD or OP == W_ACT2_BWD:
            if code == LAYER_GELU:
                rt.launch[S, A, OP + _W_CODED * (LAYER_GELU + 1)](a, n, work)
                return
            if code == LAYER_SILU:
                rt.launch[S, A, OP + _W_CODED * (LAYER_SILU + 1)](a, n, work)
                return
            if code == LAYER_SOFTPLUS:
                rt.launch[S, A, OP + _W_CODED * (LAYER_SOFTPLUS + 1)](a, n, work)
                return
            if code == LAYER_LEAKY_RELU:
                rt.launch[S, A, OP + _W_CODED * (LAYER_LEAKY_RELU + 1)](a, n, work)
                return
            if code == LAYER_ELU:
                rt.launch[S, A, OP + _W_CODED * (LAYER_ELU + 1)](a, n, work)
                return
        elif OP == W_LOSS2:
            if code == WIDE_LOSS_BCE_LOGITS:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_BCE_LOGITS + 1)](a, n, work)
                return
            if code == WIDE_LOSS_HUBER:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_HUBER + 1)](a, n, work)
                return
            if code == WIDE_LOSS_SMOOTH_L1:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_SMOOTH_L1 + 1)](a, n, work)
                return
            if code == WIDE_LOSS_NLL:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_NLL + 1)](a, n, work)
                return
            if code == WIDE_LOSS_KL_DIV:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_KL_DIV + 1)](a, n, work)
                return
            if code == WIDE_LOSS_BCE:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_BCE + 1)](a, n, work)
                return
            if code == WIDE_LOSS_POISSON:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_POISSON + 1)](a, n, work)
                return
            if code == WIDE_LOSS_SOFT_MARGIN:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_SOFT_MARGIN + 1)](a, n, work)
                return
            if code == WIDE_LOSS_MULTILABEL:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_MULTILABEL + 1)](a, n, work)
                return
            if code == WIDE_LOSS_HINGE:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_HINGE + 1)](a, n, work)
                return
        elif OP == W_LOSS2_OPT:  # lane w1422: the losses `_loss_launch` gives options
            if code == WIDE_LOSS_BCE_LOGITS:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_BCE_LOGITS + 1)](a, n, work)
                return
            if code == WIDE_LOSS_BCE:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_BCE + 1)](a, n, work)
                return
            if code == WIDE_LOSS_MULTILABEL:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_MULTILABEL + 1)](a, n, work)
                return
            if code == WIDE_LOSS_KL_LOG:
                rt.launch[S, A, OP + _W_CODED * (WIDE_LOSS_KL_LOG + 1)](a, n, work)
                return
        elif OP == W_OPT2:
            # _opt2_body's kinds: 3 rmsprop, 4 adagrad, 7 lion, 8 adamax, 9 nadam, 12 radam, 13 adadelta
            if code == 3:
                rt.launch[S, A, OP + _W_CODED * 4](a, n, work)
                return
            if code == 4:
                rt.launch[S, A, OP + _W_CODED * 5](a, n, work)
                return
            if code == 7:
                rt.launch[S, A, OP + _W_CODED * 8](a, n, work)
                return
            if code == 8:
                rt.launch[S, A, OP + _W_CODED * 9](a, n, work)
                return
            if code == 9:
                rt.launch[S, A, OP + _W_CODED * 10](a, n, work)
                return
            if code == 12:
                rt.launch[S, A, OP + _W_CODED * 13](a, n, work)
                return
            if code == 13:
                rt.launch[S, A, OP + _W_CODED * 14](a, n, work)
                return
        # the lists hold every code the member admits (sequential_member.mojo, the wide config: the five activations
        # of `_forward2`, the ten losses past mse / l1 / cross_entropy, the seven optimizers past sgd / adam / adamw),
        # so the many-formula W64 kernel is never instantiated
        raise Error("seq_wide: no compile-time formula for code " + String(code) + " of operation " + String(OP))
    else:
        rt.launch[S, A, OP](a, n, work)


# ---------------------------------------------------------------- the run: one arena, launches, copies


struct WideRun[DEV: Bool](Movable):
    """One call's storage (one arena: a device buffer on a GPU column, host words on the CPU column) and its
    launches, on the image's one sequence context (core/session_context.mojo).

    lane wide-left (2026-12-08): a step / predict call of a model with a training session (`sess`, its arena
    address) BORROWS the session's scratch arena (`_ws_lend`: sized once, grown only when a larger call arrives,
    freed with the session) instead of allocating one a call (cudaMalloc + free, or a zero-filled host list); the
    run gives it back when it goes (`__del__`, after its launches finish). A session whose scratch is out (another
    call of the same model) or a store at its byte cap: the run allocates its own, as before."""
    var ctx: Optional[DeviceContext]
    var dev: Optional[DeviceBuffer[DType.uint8]]
    var host: List[Float64]
    var base: Int
    var lent: Int  # the session arena whose scratch this run borrowed (0: the run's own storage)

    def __init__(out self, nbytes: Int, sess: Int = 0) raises:
        self.host = List[Float64]()
        self.ctx = None
        self.dev = None
        self.base = 0
        self.lent = 0
        var size = max(nbytes, 64)
        comptime if Self.DEV:
            var c = sequence_ctx()
            if sess != 0 and _ws_lend(sess, size, self.dev, self.host):
                self.lent = sess
                self.base = Int(self.dev.value().unsafe_ptr())
            else:
                var b = c.enqueue_create_buffer[DType.uint8](size)
                self.base = Int(b.unsafe_ptr())
                self.dev = Optional[DeviceBuffer[DType.uint8]](b^)
            self.ctx = Optional[DeviceContext](c^)
        else:
            if sess != 0 and _ws_lend(sess, size, self.dev, self.host):
                self.lent = sess
            else:
                self.host = List[Float64](length=(size + 7) // 8, fill=0.0)
            self.base = Int(self.host.unsafe_ptr())

    def __deinit__(deinit self):
        # a borrowed scratch goes back to its session once this run's launches are done (the next call reuses it)
        if self.lent != 0:
            try:
                comptime if Self.DEV:
                    self.ctx.value().synchronize()
                _ws_return(self.lent, self.dev, self.host)
            except:
                pass

    def at(self, off: Int) -> Int:
        return self.base + off

    def launch[S: DType, A: DType, OP: Int](mut self, a: WArgs, n: Int, work: Int = 0) raises:
        """Operation OP over elements 0 .. n - 1 (`work`: the call's scalar operations, 0 for n)."""
        if n <= 0:
            return
        comptime if Self.DEV:
            self.ctx.value().enqueue_function[wide_kernel[S, A, OP]](
                a.p0, a.p1, a.p2, a.p3, a.p4, a.p5, a.p6, a.p7,
                Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5), Int64(a.i6),
                Int64(a.i7), a.f0, a.f1, a.f2, a.f3, a.f4, a.f5, a.f6, a.f7, Int64(n),
                grid_dim=(n + _TPB - 1) // _TPB, block_dim=_TPB,
            )
        else:
            wide_host[S, A, OP](a, n, work if work > 0 else n)

    def put(mut self, off: Int, src: Int, nbytes: Int) raises:
        """Host bytes at `src` into the arena at `off` (queued on a GPU column)."""
        if nbytes <= 0:
            return
        comptime if Self.DEV:
            var view = self.dev.value().create_sub_buffer[DType.uint8](off, nbytes)
            self.ctx.value().enqueue_copy(dst_buf=view, src_ptr=MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=src))
            _ = view^
        else:
            unsafe_memcpy(dest=_bp(self.base + off), src=_bp(src), count=nbytes)

    def get(mut self, dst: Int, off: Int, nbytes: Int) raises:
        """The arena's bytes at `off` into host memory at `dst`, waited for."""
        if nbytes <= 0:
            return
        self.get_queued(dst, off, nbytes)
        self.wait()

    def get_queued(mut self, dst: Int, off: Int, nbytes: Int) raises:
        """`get` without the wait (lane w1065: several copies, one `wait`): the bytes are there after it."""
        if nbytes <= 0:
            return
        comptime if Self.DEV:
            var view = self.dev.value().create_sub_buffer[DType.uint8](off, nbytes)
            self.ctx.value().enqueue_copy(dst_ptr=MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=dst), src_buf=view)
            _ = view^
        else:
            unsafe_memcpy(dest=_bp(dst), src=_bp(self.base + off), count=nbytes)

    def wait(mut self) raises:
        """Every queued launch and copy done."""
        comptime if Self.DEV:
            self.ctx.value().synchronize()

    def leave(mut self, word: Int, off: Int, n: Int, item: Int = 8) raises:
        """The arena's `n` float values at `off` (`item` bytes each: float64 ones rounded once to float32 on the device,
        float32 ones as they are) into the slot of the hand-off store the negative word names (lane w1041); waited
        for."""
        comptime if Self.DEV:
            var view = self.dev.value().create_sub_buffer[DType.uint8](off, item * n)
            if item == 8:
                var words = view.create_sub_buffer[DType.uint64](0, n)
                fold_x_wide_store(self.ctx.value(), words, word, n)
                _ = words^
            else:
                var words = view.create_sub_buffer[DType.float32](0, n)
                fold_x_store_into(self.ctx.value(), word, words, n)
                _ = words^
            _ = view^
        else:
            raise Error("the CPU column keeps no device slot (an answer is host words here)")


@always_inline
def _take(mut size: Int, nbytes: Int) -> Int:
    """The next 64-byte-aligned range of `nbytes` in the arena being laid out."""
    var at = (size + 63) // 64 * 64
    size = at + max(nbytes, 0)
    return at


# ---------------------------------------------------------------- the training session (lane audit-wide)
#
# Before this lane every wide train_step / train_steps / loss_and_grads / apply_gradients uploaded params_ and the
# three optimizer buffers and downloaded them again (4 n words each way and four waits a call). As the float32 model
# does (sequence/model_train_session_device.mojo), a wide model's steps now keep them in a SESSION between calls: one
# arena of four ranges [params | moment | variance | third], each 64-byte aligned (`wide_session_span`), owned by this
# store, keyed by the member slot's address and a token. The first step uploads the slot's arrays once (or leaves the
# ranges for the step to initialise); every later step reads and writes the arena in place, its launches addressing
# it directly (an arena offset relative to the call's own run: `_step`), and uploads only its batch and downloads only
# its loss words. The member slot's arrays are stale while the session is held; every other member operation settles
# first (one download of the four ranges into the slot's arrays, then the session ends), and a freed model's session
# is dropped. The store keeps at most _WS_SLOTS sessions and _WS_KEEP_BYTES bytes (memory reasoning: a few models
# trained at once; not any model or data shape); past that a step runs as before (no session). A session is pinned
# from its lookup until its step has run. Module state: this one SharedSlot (named per numeric tier, as the float32
# store), no other module variable.

comptime _WS_SLOTS = 16
comptime _WS_KEEP_BYTES = 1 << 32
comptime _WS_DEV = TARGET_COLUMN != COLUMN_CPU


struct WideSessionStore(Defaultable, Movable):
    var owners: List[Int]
    var tokens: List[Int]
    var sizes: List[Int]
    var pins: List[Int]
    var dev: List[DeviceBuffer[DType.uint8]]
    var host: List[List[Float64]]
    # lane wide-left: each session's scratch arena for its step / predict calls (WideRun borrows it by swap)
    var sdev: List[Optional[DeviceBuffer[DType.uint8]]]
    var shost: List[List[Float64]]
    var ssize: List[Int]   # the scratch's bytes (0: none yet); counted in `bytes`
    var slent: List[Bool]  # out with a running call
    var bytes: Int
    var next: Int
    var lock: List[Int64]

    def __init__(out self):
        self.owners = List[Int]()
        self.tokens = List[Int]()
        self.sizes = List[Int]()
        self.pins = List[Int]()
        self.dev = List[DeviceBuffer[DType.uint8]]()
        self.host = List[List[Float64]]()
        self.sdev = List[Optional[DeviceBuffer[DType.uint8]]]()
        self.shost = List[List[Float64]]()
        self.ssize = List[Int]()
        self.slent = List[Bool]()
        self.bytes = 0
        self.next = 0
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _WS_NAME = (
    "MojolearnSequentialWideSessionIdenticalV2" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnSequentialWideSessionFastV2"
)  # V2 (lane wide-left): the store's fields grew (the scratch arenas)
comptime _WSTORE = SharedSlot[WideSessionStore, _WS_NAME]
comptime _WSP = MutPointer[WideSessionStore, MutUntrackedOrigin]


def wide_session_span(n: Int, dtype: Int) -> Int:
    """The bytes of one of a session's four ranges (n words of the model dtype, 64-byte aligned)."""
    return (n * wide_item(dtype) + 63) // 64 * 64


def _ws_store() raises -> _WSP:
    return _WSP(unsafe_from_address=Int(_WSTORE.get_or_create_ptr()))


def _ws_lock(s: _WSP):
    shared_slot_lock(rebind[MutPointer[Int64, MutUntrackedOrigin]](s[].lock.unsafe_ptr()))


def _ws_unlock(s: _WSP):
    shared_slot_unlock(rebind[MutPointer[Int64, MutUntrackedOrigin]](s[].lock.unsafe_ptr()))


def _ws_find(s: _WSP, owner: Int) -> Int:
    for i in range(len(s[].owners)):  # driver-loop: over kept sessions (at most _WS_SLOTS), owner lookup
        if s[].owners[i] == owner:
            return i
    return -1


def _ws_base(s: _WSP, i: Int) -> Int:
    comptime if _WS_DEV:
        return Int(s[].dev[i].unsafe_ptr())
    else:
        return Int(s[].host[i].unsafe_ptr())


def _ws_free(s: _WSP, i: Int) raises:
    """Free session i (unpinned), after every queued launch that may still read it."""
    comptime if _WS_DEV:
        sequence_ctx().synchronize()
        _ = s[].dev.pop(i)
    else:
        _ = s[].host.pop(i)
    # the scratch goes with its session (an unpinned session's scratch is home: no call holds it)
    _ = s[].sdev.pop(i)
    _ = s[].shost.pop(i)
    s[].bytes -= s[].ssize[i]
    _ = s[].ssize.pop(i)
    _ = s[].slent.pop(i)
    s[].bytes -= s[].sizes[i]
    _ = s[].owners.pop(i)
    _ = s[].tokens.pop(i)
    _ = s[].sizes.pop(i)
    _ = s[].pins.pop(i)


def _ws_copy(s: _WSP, i: Int, off: Int, host: Int, nbytes: Int, up: Bool) raises:
    """nbytes between host memory and session i's arena at `off` (up: into the arena, queued; else out, waited)."""
    if host == 0 or nbytes <= 0:
        return
    comptime if _WS_DEV:
        var ctx = sequence_ctx()
        var view = s[].dev[i].create_sub_buffer[DType.uint8](off, nbytes)
        if up:
            ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=host))
        else:
            ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=host), src_buf=view)
            ctx.synchronize()
        _ = view^
    else:
        var base = _ws_base(s, i)
        if up:
            unsafe_memcpy(dest=_bp(base + off), src=_bp(host), count=nbytes)
        else:
            unsafe_memcpy(dest=_bp(host), src=_bp(base + off), count=nbytes)


def seq_wide_session_find(owner: Int, token: Int) raises -> Int:
    """The arena address of the owner's session with this token, PINNED (seq_wide_session_unpin after the step), or 0
    when the store holds none: the caller's token then names a session that is gone (`seq_wide_session_lost`)."""
    var s = _ws_store()
    _ws_lock(s)
    var i = _ws_find(s, owner)
    var at = 0
    if i >= 0 and s[].tokens[i] == token:
        s[].pins[i] += 1
        at = _ws_base(s, i)
    _ws_unlock(s)
    return at


def seq_wide_session_lost() -> Error:
    return Error("RuntimeError: Sequential: the model's training session was lost; the steps since its parameters "
                 + "were last read cannot be recovered")


def seq_wide_session_open(
    owner: Int, n: Int, dtype: Int, p: Int, m: Int, v: Int, w: Int, clip_words: List[Float32],
) raises -> Tuple[Int, Int]:
    """Open the owner's session (PINNED): the four ranges of n words, each given host array (address; 0: none, the
    step initialises that range) uploaded once, and after them `clip_words`, the plan's table of parameter tensors
    (`WidePlan.clip_words`), which a clipped step reads in place. Returns (token, arena address), or (0, 0) when the
    store is full (the step then runs on the slot's arrays, as before). A stale session of the owner (no live token
    names it) goes."""
    var span = wide_session_span(n, dtype)
    var size = 4 * span + (4 * len(clip_words) + 63) // 64 * 64
    var s = _ws_store()
    _ws_lock(s)
    try:
        var old = _ws_find(s, owner)
        if old >= 0:
            if s[].pins[old] > 0:
                raise Error("RuntimeError: Sequential: the model's training session is in use by another call")
            _ws_free(s, old)
        if len(s[].owners) >= _WS_SLOTS or s[].bytes + size > _WS_KEEP_BYTES:
            _ws_unlock(s)
            return (0, 0)
        comptime if _WS_DEV:
            s[].dev.append(sequence_ctx().enqueue_create_buffer[DType.uint8](size))
        else:
            s[].host.append(List[Float64](length=size // 8, fill=0.0))
        s[].next += 1
        var token = s[].next
        s[].owners.append(owner)
        s[].tokens.append(token)
        s[].sizes.append(size)
        s[].pins.append(1)
        s[].sdev.append(Optional[DeviceBuffer[DType.uint8]](None))
        s[].shost.append(List[Float64]())
        s[].ssize.append(0)
        s[].slent.append(False)
        s[].bytes += size
        var i = len(s[].owners) - 1
        var item_bytes = n * wide_item(dtype)
        _ws_copy(s, i, 0, p, item_bytes, True)
        _ws_copy(s, i, span, m, item_bytes, True)
        _ws_copy(s, i, 2 * span, v, item_bytes, True)
        _ws_copy(s, i, 3 * span, w, item_bytes, True)
        _ws_copy(s, i, 4 * span, Int(clip_words.unsafe_ptr()), 4 * len(clip_words), True)
        comptime if _WS_DEV:
            # the host arrays may go right after this call (a caller's zeros): the uploads are done first (once a
            # session)
            sequence_ctx().synchronize()
        var at = _ws_base(s, i)
        _ws_unlock(s)
        return (token, at)
    except error:
        _ws_unlock(s)
        raise error^


def seq_wide_session_unpin(owner: Int):
    """Drop the pin of seq_wide_session_find / _open. Non-raising."""
    try:
        var s = _ws_store()
        _ws_lock(s)
        var i = _ws_find(s, owner)
        if i >= 0 and s[].pins[i] > 0:
            s[].pins[i] -= 1
        _ws_unlock(s)
    except:
        pass


def _ws_at(s: _WSP, sess: Int) -> Int:
    """The index of the session whose arena is at `sess` (-1: none)."""
    for i in range(len(s[].owners)):  # driver-loop: over kept sessions (at most _WS_SLOTS), arena lookup
        if _ws_base(s, i) == sess:
            return i
    return -1


def _ws_lend(
    sess: Int, nbytes: Int, mut dev: Optional[DeviceBuffer[DType.uint8]], mut host: List[Float64],
) raises -> Bool:
    """Lend the scratch arena of the session at `sess` (pinned by the caller) to a run, by swap into `dev` (GPU
    column) or `host` (CPU column), grown to `nbytes` when it is smaller (the old one freed: it is home, so no
    launch reads it). False (the run allocates its own, as before) when the session is gone, its scratch is out
    with another call of the model, or growing it would pass the store's byte cap."""
    var s = _ws_store()
    _ws_lock(s)
    try:
        var i = _ws_at(s, sess)
        if i < 0 or s[].slent[i]:
            _ws_unlock(s)
            return False
        if s[].ssize[i] < nbytes:
            var grow = nbytes - s[].ssize[i]
            if s[].bytes + grow > _WS_KEEP_BYTES:
                _ws_unlock(s)
                return False
            comptime if _WS_DEV:
                s[].sdev[i] = Optional[DeviceBuffer[DType.uint8]](
                    sequence_ctx().enqueue_create_buffer[DType.uint8](nbytes))
            else:
                s[].shost[i] = List[Float64](length=(nbytes + 7) // 8, fill=0.0)
            s[].bytes += grow
            s[].ssize[i] = nbytes
        comptime if _WS_DEV:
            swap(dev, s[].sdev[i])
        else:
            swap(host, s[].shost[i])
        s[].slent[i] = True
        _ws_unlock(s)
        return True
    except error:
        _ws_unlock(s)
        raise error^


def _ws_return(sess: Int, mut dev: Optional[DeviceBuffer[DType.uint8]], mut host: List[Float64]) raises:
    """A run's borrowed scratch back to the session at `sess` (its launches finished); dropped with the run when
    the session is gone."""
    var s = _ws_store()
    _ws_lock(s)
    var i = _ws_at(s, sess)
    if i >= 0 and s[].slent[i]:
        comptime if _WS_DEV:
            swap(dev, s[].sdev[i])
        else:
            swap(host, s[].shost[i])
        s[].slent[i] = False
    _ws_unlock(s)


def seq_wide_session_settle(owner: Int, token: Int, n: Int, dtype: Int, p: Int, m: Int, v: Int, w: Int) raises:
    """End the owner's session: its four ranges into the host arrays p, m, v, w (n words each; an address 0 is
    skipped: a drop), then it is freed. Raises when the token names a session the store no longer holds."""
    var s = _ws_store()
    _ws_lock(s)
    try:
        var i = _ws_find(s, owner)
        if i < 0 or s[].tokens[i] != token:
            raise seq_wide_session_lost()
        if s[].pins[i] > 0:
            raise Error("RuntimeError: Sequential: the model's training session is in use by another call")
        var span = wide_session_span(n, dtype)
        var item_bytes = n * wide_item(dtype)
        _ws_copy(s, i, 0, p, item_bytes, False)
        _ws_copy(s, i, span, m, item_bytes, False)
        _ws_copy(s, i, 2 * span, v, item_bytes, False)
        _ws_copy(s, i, 3 * span, w, item_bytes, False)
        _ws_free(s, i)
        _ws_unlock(s)
    except error:
        _ws_unlock(s)
        raise error^


def seq_wide_session_drop(owner: Int):
    """Free the owner's session without reading it (a freed model). Non-raising."""
    try:
        var s = _ws_store()
        _ws_lock(s)
        var i = _ws_find(s, owner)
        if i >= 0 and s[].pins[i] == 0:
            try:
                _ws_free(s, i)
            except:
                pass
        _ws_unlock(s)
    except:
        pass


# ---------------------------------------------------------------- the plan (model structure, once per call)


struct WidePlan(Copyable, Movable):
    """The layers a wide model runs, from the parsed description (autograd/model.mojo ModelSpec): per layer its code,
    per-sample input and output value counts, last-axis widths, parameter offset, bias flag, float argument (the
    user's float64 value: eps, p) and residual source; D inputs, O outputs and NP parameters a sample."""
    var n: Int
    var kinds: List[Int]
    var in_count: List[Int]
    var out_count: List[Int]
    var in_w: List[Int]
    var out_w: List[Int]
    var off: List[Int]
    var bias: List[Int]
    var farg: List[Float64]
    var src: List[Int]
    var D: Int
    var O: Int
    var NP: Int
    # lane seq-dtypes2: the description itself (the next layers read their six integer arguments and per-sample
    # shapes from it), whether the model's first layer is an embedding reading the input's ids, and the parameter
    # words the optimizer never updates (batch_norm's running statistics, a bias-free attention's held biases:
    # autograd/model_blocks.mojo bn_state) as (first, count) pairs
    var spec: ModelSpec
    var ids: Bool
    var state: List[Int]
    var num_ids: Int
    # lane audit-wide: per layer batch_norm's momentum as the user's binary64 (`_dec64` of the description's float32
    # word), once per plan (0 for every other layer)
    var mom: List[Float64]
    #: per layer its order among the layers that draw random numbers (autograd/model.mojo `ModelSpec.draws`), once per plan
    var draw: List[Int]
    #: lane w1422: a batch_norm without running statistics normalizes a call's rows together, a prediction's too: no chunks
    var together: Bool
    #: clip_grad_norm_'s table over the model's parameter tensors and its shape (autograd/optim.mojo
    #: clip_layout_table), made with the kept plan (sequence/sequential_member.mojo `_wide_plan`; none: 0 tensors)
    var clip_words: List[Float32]
    var clip: ClipPlan

    def __init__(out self):
        self.clip_words = List[Float32]()
        self.clip = ClipPlan(0, 0, 1, 0)
        self.mom = List[Float64]()
        self.draw = List[Int]()
        self.together = False
        self.n = 0
        self.kinds = List[Int]()
        self.in_count = List[Int]()
        self.out_count = List[Int]()
        self.in_w = List[Int]()
        self.out_w = List[Int]()
        self.off = List[Int]()
        self.bias = List[Int]()
        self.farg = List[Float64]()
        self.src = List[Int]()
        self.spec = ModelSpec()
        self.ids = False
        self.state = List[Int]()
        self.num_ids = 0
        self.D = 0
        self.O = 0
        self.NP = 0


def wide_dtype_name(dtype: Int) -> String:
    return String("float64") if dtype == WIDE_F64 else String("float16")


def _wide_layer_name(k: Int) -> String:
    if k == LAYER_LINEAR:
        return "linear"
    if k == LAYER_RELU:
        return "relu"
    if k == LAYER_SIGMOID:
        return "sigmoid"
    if k == LAYER_TANH:
        return "tanh"
    if k == LAYER_SOFTMAX:
        return "softmax"
    if k == LAYER_LAYER_NORM:
        return "layer_norm"
    if k == LAYER_DROPOUT:
        return "dropout"
    if k == LAYER_RESIDUAL:
        return "residual"
    # lane seq-dtypes2: the public names of the description's other codes (bindings/sequential_description_pack.mojo)
    if k == LAYER_RESHAPE:
        return "reshape"
    if k == LAYER_PERMUTE_CODE:
        return "permute"
    if k == LAYER_FLATTEN:
        return "flatten"
    if k == LAYER_CONV2D:
        return "conv2d"
    if k == LAYER_MAXPOOL2D:
        return "max_pool2d"
    if k == LAYER_AVGPOOL2D:
        return "avg_pool2d"
    if k == LAYER_CONV1D:
        return "conv1d"
    if k == LAYER_MAXPOOL1D:
        return "max_pool1d"
    if k == LAYER_AVGPOOL1D:
        return "avg_pool1d"
    if k == LAYER_ADAPTIVE_AVGPOOL1D:
        return "adaptive_avg_pool1d"
    if k == LAYER_BRANCH:
        return "branch"
    if k == LAYER_CONCAT:
        return "concat"
    if k == LAYER_SILU:
        return "silu"
    if k == LAYER_GELU:
        return "gelu"
    if k == LAYER_SOFTPLUS:
        return "softplus"
    if k == LAYER_MULTIPLY:
        return "multiply"
    if k == LAYER_EMBEDDING:
        return "embedding"
    if k == LAYER_RECURRENT:
        return "recurrent (rnn / lstm / gru)"
    if k == LAYER_BATCH_NORM:
        return "batch_norm"
    if k == LAYER_LOG_SOFTMAX:
        return "log_softmax"
    if k == LAYER_IDENTITY:
        return "identity"
    if k == LAYER_LEAKY_RELU:
        return "leaky_relu"
    if k == LAYER_ELU:
        return "elu"
    if k == LAYER_CONV_TRANSPOSE1D:
        return "conv_transpose1d"
    if k == LAYER_CONV_TRANSPOSE2D:
        return "conv_transpose2d"
    if k == LAYER_ADAPTIVE_AVGPOOL2D:
        return "adaptive_avg_pool2d"
    if k == LAYER_NN_MHA:
        return "multihead_attention"
    # the kinds a wide model refuses, by their public names (bindings/sequential_description_pack.mojo)
    var names: List[String] = [
        "rms_norm", "rotary", "multiply", "narrow", "embedding", "attention", "recurrent", "selective_scan",
        "ssd_scan", "trapezoid_scan", "lm_head", "batch_norm", "identity", "leaky_relu", "elu", "prelu", "mish",
        "hardswish", "hardsigmoid", "group_norm", "instance_norm", "conv_transpose1d", "conv_transpose2d",
        "adaptive_avg_pool2d", "adaptive_max_pool2d", "adaptive_max_pool1d", "global_max_pool", "constant_pad",
        "reflection_pad", "replication_pad", "upsample", "pixel_shuffle", "multihead_attention", "", "", "", "",
        "positional_encoding", "conv3d", "max_pool3d", "avg_pool3d", "adaptive_avg_pool3d", "log_softmax",
        "projected_lstm", "conv_transpose3d", "upsample3d", "flip", "afno2d", "relu6", "hardtanh", "selu", "celu",
        "softsign", "tanhshrink", "logsigmoid", "hardshrink", "softshrink", "threshold", "softmin", "glu",
        "mamba1_block", "mamba2_block", "mamba3_block", "transformer_block", "moe", "gcn_conv", "sage_conv",
        "gat_conv", "gin_conv", "spectral_conv1d", "sparsemax", "quadratic_program", "equilibrium",
        "spectral_conv2d", "spectral_conv3d",
    ]
    if k >= 35 and k - 35 < len(names) and names[k - 35].byte_length() > 0:
        return names[k - 35]
    return "code " + String(k)


comptime LAYER_PERMUTE_CODE = 10  # autograd/model.mojo LAYER_PERMUTE (named here for the refusal's words)

#: the layer kinds a wide model runs, in the refusal's words
comptime _WIDE_KINDS = ("linear, relu, sigmoid, tanh, softmax, log_softmax, layer_norm, batch_norm, dropout, "
    + "residual, branch, concat, multiply, flatten, reshape, identity, gelu, silu, softplus, leaky_relu, elu, "
    + "embedding (the first layer), conv1d, conv2d, conv_transpose1d, conv_transpose2d, max_pool1d, max_pool2d, "
    + "avg_pool1d, avg_pool2d, adaptive_avg_pool1d, adaptive_avg_pool2d, constant_pad, reflection_pad, replication_pad "
    + "(the convolutions' padding modes), rnn / lstm / gru and "
    + "multihead_attention (the transformer encoder layer's parts)")


def _wide_kind(k: Int) -> Bool:
    return (k == LAYER_LINEAR or k == LAYER_RELU or k == LAYER_SIGMOID or k == LAYER_TANH or k == LAYER_SOFTMAX
            or k == LAYER_LAYER_NORM or k == LAYER_DROPOUT or k == LAYER_RESIDUAL or k == LAYER_RESHAPE
            or k == LAYER_FLATTEN or k == LAYER_IDENTITY or k == LAYER_CONV2D or k == LAYER_MAXPOOL2D
            or k == LAYER_AVGPOOL2D or k == LAYER_CONV1D or k == LAYER_MAXPOOL1D or k == LAYER_AVGPOOL1D
            or k == LAYER_ADAPTIVE_AVGPOOL1D or k == LAYER_BRANCH or k == LAYER_CONCAT or k == LAYER_SILU
            or k == LAYER_GELU or k == LAYER_SOFTPLUS or k == LAYER_MULTIPLY or k == LAYER_EMBEDDING
            or k == LAYER_RECURRENT or k == LAYER_BATCH_NORM or k == LAYER_LOG_SOFTMAX or k == LAYER_LEAKY_RELU
            or k == LAYER_ELU or k == LAYER_CONV_TRANSPOSE1D or k == LAYER_CONV_TRANSPOSE2D
            or k == LAYER_ADAPTIVE_AVGPOOL2D or k == LAYER_NN_MHA or _is_pad(k))


def _is_pad(k: Int) -> Bool:
    return k == LAYER_CONSTANT_PAD or k == LAYER_REFLECTION_PAD or k == LAYER_REPLICATION_PAD


def _xa(spec: ModelSpec, i: Int, k: Int) -> Int:
    """Layer i's k-th integer argument (a version-2 description's six)."""
    return spec.xargs[SPEC2_ARGS * i + k]


def _dec64(m: Float32) -> Float64:
    """The binary64 the user wrote for a word the description keeps in float32 (batch_norm's momentum: its a1 holds
    the float32's bits, autograd/model_blocks.mojo bn_momentum): the shortest decimal of at most 9 significant digits
    that rounds to m, as the nearest binary64 (PyTorch keeps the Python float: 0.1, not 0.100000001490116). lane
    audit-wide: a float64 model's running statistics used the float32 word widened. A word outside (1e-22, 1) is
    widened as it is. Host integer and binary64 arithmetic (powers of ten exact to 10^22, one correctly rounded
    division), no libm: the same word on every column. Once per plan and batch_norm layer."""
    var v = Float64(m)
    if not (v > 1.0e-22 and v < 1.0):
        return v
    var p = 1.0
    while v * p < 1.0:  # small-loop(the decimal exponent of a word in (1e-22, 1): at most 22)
        p *= 10.0
    var q = p
    for _ in range(9):  # small-loop(significant digits, at most 9)
        if q > 1.0e22:
            break
        # w95-census-c (2026-12-14): the product pinned (the default build fused it into the + 0.5 on its own;
        # census site seq_wide_plan 1/0, every library)
        var c = Float64(Int(identical_mul64(v, q) + 0.5)) / q
        if Float32(c) == m:
            return c
        q *= 10.0
    return v


def seq_wide_plan(spec: ModelSpec, scal: List[Float64], dtype: Int) raises -> WidePlan:
    """The plan of a parsed description for a model of `dtype`, refusing by name a layer with no wide form (before
    anything is read or uploaded). `scal`: the description's one float per layer as the user passed it."""
    var plan = WidePlan()
    var n = spec.n_layers()
    plan.n = n
    var v2 = spec.version == SPEC2_VERSION
    var dn = wide_dtype_name(dtype)
    for i in range(n):  # driver-loop: over layers (description only)
        var k = spec.kinds[i]
        if not _wide_kind(k):
            raise Error("ValueError: Sequential(dtype='" + dn + "'): layer " + String(i) + " ("
                + _wide_layer_name(k) + ") has no " + dn + " form; a " + dn + " model is made of " + _WIDE_KINDS
                + " layers (call .to(dtype='float32') to run this model in float32)")
        if k == LAYER_BATCH_NORM and _xa(spec, i, 4) != 0:
            plan.together = True
        # lane seq-dtypes2: the arguments a wide layer refuses (each in the reference's terms)
        if k == LAYER_EMBEDDING and i != 0:
            raise Error("ValueError: Sequential(dtype='" + dn + "'): layer " + String(i) + " (embedding) reads "
                + "integer ids; a " + dn + " model takes them as its input, so the embedding must be the first "
                + "layer (call .to(dtype='float32') for an embedding of an earlier output)")
        if i > 0 and spec.kinds[0] == LAYER_EMBEDDING and _reads_input(spec, i):
            raise Error("ValueError: Sequential(dtype='" + dn + "'): layer " + String(i) + " ("
                + _wide_layer_name(k) + ") reads the model input, which is the embedding's integer ids")
        plan.kinds.append(k)
        plan.in_w.append(spec.in_width[i])
        plan.out_w.append(spec.out_width[i])
        if v2:
            plan.in_count.append(spec.in_shape[i].count())
            plan.out_count.append(spec.out_shape[i].count())
        else:
            plan.in_count.append(spec.in_width[i])
            plan.out_count.append(spec.out_width[i])
        plan.off.append(spec.param_off[i])
        plan.bias.append(spec.arg1[i] if k == LAYER_LINEAR else 0)
        plan.farg.append(scal[i] if i < len(scal) else Float64(spec.farg[i]))
        plan.src.append(spec.arg0[i] if k == LAYER_RESIDUAL else -2)
        plan.mom.append(_dec64(bn_momentum(spec.xargs, i)) if k == LAYER_BATCH_NORM else 0.0)
        plan.draw.append(spec.draw_order(i))
    plan.D = spec.n_inputs
    plan.O = spec.out_features()
    plan.NP = spec.n_params  # (0: a model run forward only; a fit refuses it before its plan, autograd/model.mojo)
    # lane seq-dtypes2: the words the optimizer never updates, and the embedding's table size
    for i in range(n):  # driver-loop: over layers (description only)
        var k = spec.kinds[i]
        if v2 and spec.param_off[i] >= 0 and (k == LAYER_BATCH_NORM or k == LAYER_NN_MHA):
            var st = bn_state(k, spec.xargs, i)
            if st[1] > 0:
                plan.state.append(spec.param_off[i] + st[0])
                plan.state.append(st[1])
    plan.ids = n > 0 and spec.kinds[0] == LAYER_EMBEDDING
    if plan.ids:
        plan.num_ids = _xa(spec, 0, 0)
    plan.spec = spec.copy()
    return plan^


def _reads_input(spec: ModelSpec, i: Int) -> Bool:
    """Whether layer i reads the model input besides through its predecessor (a residual, branch, multiply or
    attention source of -1, a concat part of -1)."""
    var k = spec.kinds[i]
    if k == LAYER_RESIDUAL or k == LAYER_BRANCH or k == LAYER_MULTIPLY:
        return spec.arg0[i] == -1
    if k == LAYER_NN_MHA:
        return _xa(spec, i, 2) == -1
    if k == LAYER_CONCAT:
        for q in range(SPEC2_ARGS):  # small-loop(six source words)
            if _xa(spec, i, q) == -1:
                return True
    return False


struct _Lay(Movable):
    """A call's arena layout: per layer its output's and its gradient's byte offsets (-1: the model input, or no
    gradient), whether the output is its input's storage (shape layers, an inactive dropout), the layer_norm
    statistics; the gradient region (zeroed before each backward)."""
    var act: List[Int]
    var grad: List[Int]
    var alias: List[Bool]
    var mean: List[Int]
    var rstd: List[Int]
    var grad_lo: Int
    var grad_hi: Int
    var grad_x: Int  # lane w914: the inputs' gradient (inside the zeroed region), -1 when it is not asked

    # lane seq-dtypes2: per layer its forward scratch (fx[fx_at[i] ..]) and its backward scratch (bx[bx_at[i] ..],
    # inside the zeroed gradient region): the recurrent steps' words, the attention's projections and weights, the
    # batch_norm channel sums (the module note of `_layout`)
    var fx: List[Int]
    var fx_at: List[Int]
    var bx: List[Int]
    var bx_at: List[Int]

    def __init__(out self):
        self.act = List[Int]()
        self.grad = List[Int]()
        self.alias = List[Bool]()
        self.mean = List[Int]()
        self.rstd = List[Int]()
        self.grad_lo = 0
        self.grad_hi = 0
        self.grad_x = -1
        self.fx = List[Int]()
        self.fx_at = List[Int]()
        self.bx = List[Int]()
        self.bx_at = List[Int]()

    def f(self, i: Int, k: Int) -> Int:
        return self.fx[self.fx_at[i] + k]

    def b(self, i: Int, k: Int) -> Int:
        return self.bx[self.bx_at[i] + k]


@fieldwise_init
struct _Mha(ImplicitlyCopyable, Movable):
    """A multihead_attention layer's sizes: T queries, S keys, E embed_dim, kd the source's features, Hn heads,
    src the key / value source (NN_MHA_SELF, -1 the input, or a layer), flags; lane w1422: `learned`, whether it has
    add_bias_kv's key and value, and the keys `added` in all (add_zero_attn's too)."""
    var T: Int
    var S: Int
    var E: Int
    var kd: Int
    var Hn: Int
    var src: Int
    var flags: Int
    var learned: Bool
    var added: Int


def _mha(spec: ModelSpec, i: Int) -> _Mha:
    var T = spec.in_shape[i].d[0]
    var E = spec.in_shape[i].d[1]
    var src = _xa(spec, i, 2)
    var S = T
    if src == -1:
        S = spec.sample.d[0]
    elif src >= 0:
        S = spec.out_shape[src].d[0]
    var extra = _xa(spec, i, 5)
    var learned = (extra & NN_MHA_EXTRA_BIAS_KV) != 0
    return _Mha(T, S, E, nn_mha_kdim(spec.xargs, i), _xa(spec, i, 0), src, _xa(spec, i, 1), learned,
                (1 if learned else 0) + (1 if (extra & NN_MHA_EXTRA_ZERO) != 0 else 0))


@fieldwise_init
struct _Rnn(ImplicitlyCopyable, Movable):
    """A recurrent layer's sizes: T steps, F features, H hidden, its public cell (BLOCK_CELL_*), reverse, final."""
    var T: Int
    var F: Int
    var H: Int
    var cell: Int
    var reverse: Bool
    var final: Bool
    var bare: Bool  # lane w1422: bias=False


def _rnn(spec: ModelSpec, i: Int) -> _Rnn:
    return _Rnn(spec.in_shape[i].d[0], spec.in_shape[i].d[1], _xa(spec, i, 0), _xa(spec, i, 1),
                _xa(spec, i, 2) == 1, _xa(spec, i, 3) == 1, _xa(spec, i, 5) == 1)


def _rest(spec: ModelSpec, i: Int) -> Int:
    """The per-sample values of layer i's input past its first (channel) axis."""
    return spec.in_shape[i].count() // spec.in_shape[i].d[0]


def _src_of(plan: WidePlan, i: Int) -> Int:
    """The earlier output a branch or multiply layer reads (-1 the input)."""
    return plan.spec.arg0[i]


def _layout(mut lay: _Lay, mut size: Int, plan: WidePlan, rows: Int, train: Bool, es: Int, ea: Int,
            input_grad: Bool = False):
    """Lay out the activations (and in training the gradients and the layer_norm statistics) of `rows` samples.
    lane seq-dtypes2: a branch is its source's output and gradient; per layer the scratch of the next layers:
      batch_norm      mean, rstd (C A words each; `mean` / `rstd`); backward: the channel sums (2 C A)
      recurrent       forward: xg (B T G H), cs (B T H), gt (B T GT), hp (B T H), hs (B T H; the output itself
                      unless `final`); backward: dxg, dhg (a GRU's; else dxg), dht, dct (B T H A each)
      attention       forward: the q (self: q | k | v) projection, the k / v projection (cross), the weights, the
                      dropped weights (else the weights), ctx; backward: dctx, the weights' gradient, dq (self: the
                      q | k | v gradient), dkv (cross)
    lane w1422, of the layers that have the option alone: a batch_norm without affine or running statistics 4 C words (a
    scale of ones, then zeros: the shift, and running statistics nobody reads) and backward the gradients of a scale and a
    shift it has not (2 C); a layer_norm or a recurrent layer without bias the zeros that stand for it (backward the norm's
    W); attention with added keys the joined k / v, 2 E wide, in the k / v projection's place, and that projection behind
    ctx (backward likewise)."""
    ref spec = plan.spec
    for i in range(plan.n):  # driver-loop: over layers
        var k = plan.kinds[i]
        var in_act = lay.act[i - 1] if i > 0 else -1
        var shape_only = (k == LAYER_FLATTEN or k == LAYER_RESHAPE or k == LAYER_IDENTITY
                          or (k == LAYER_DROPOUT and (not train or not (plan.farg[i] > 0.0))))
        lay.alias.append(shape_only or k == LAYER_BRANCH)
        lay.fx_at.append(len(lay.fx))
        if k == LAYER_BRANCH:
            var s = _src_of(plan, i)
            lay.act.append(lay.act[s] if s >= 0 else -1)
        elif k == LAYER_RECURRENT:
            var r = _rnn(spec, i)
            var G = _rnn_gates(r.cell)
            var n = rows * r.T
            lay.fx.append(_take(size, n * G * r.H * es))                  # xg
            lay.fx.append(_take(size, n * r.H * es))                      # cs
            lay.fx.append(_take(size, n * _rnn_gt(r.cell, r.H) * es))     # gt
            lay.fx.append(_take(size, n * r.H * es))                      # hp
            if r.final:
                lay.fx.append(_take(size, n * r.H * es))                  # hs
                lay.act.append(_take(size, rows * plan.out_count[i] * es))
            else:
                var hs = _take(size, n * r.H * es)
                lay.fx.append(hs)
                lay.act.append(hs)
            if r.bare:
                lay.fx.append(_take(size, G * r.H * es))
        elif k == LAYER_NN_MHA:
            var m = _mha(spec, i)
            var self_attn = m.src == NN_MHA_SELF
            var keys = m.S + m.added
            var q = _take(size, rows * m.T * (3 * m.E if self_attn else m.E) * es)
            lay.fx.append(q)
            lay.fx.append(q if self_attn and m.added == 0 else _take(size, rows * keys * 2 * m.E * es))
            var w = _take(size, rows * m.Hn * m.T * keys * es)
            lay.fx.append(w)
            lay.fx.append(_take(size, rows * m.Hn * m.T * keys * es) if train and plan.farg[i] > 0.0 else w)
            lay.fx.append(_take(size, rows * m.T * m.E * es))
            if m.added > 0:
                lay.fx.append(q if self_attn else _take(size, rows * m.S * 2 * m.E * es))
            lay.act.append(_take(size, rows * plan.out_count[i] * es))
        else:
            lay.act.append(in_act if shape_only else _take(size, rows * plan.out_count[i] * es))
            if train and (k == LAYER_MAXPOOL1D or k == LAYER_MAXPOOL2D):
                # lane audit-wide: the windows' argmax words (int32) the backward reads
                lay.fx.append(_take(size, rows * plan.out_count[i] * 4))
            elif train and k == LAYER_EMBEDDING:
                # lane audit-wide: the backward's runs (autograd/embedding_ops.mojo): run_begin (V + 1), perm and the
                # sort's keys (the padded power of two of the batch's ids: the larger plan's words)
                var ids = embedding_sort_length(rows * plan.in_count[i])
                lay.fx.append(_take(size, (_xa(spec, i, 0) + 1) * 4))
                lay.fx.append(_take(size, ids * 4))
                lay.fx.append(_take(size, ids * 4))
        if k == LAYER_LAYER_NORM:
            var r = rows * plan.in_count[i] // plan.in_w[i]
            lay.mean.append(_take(size, r * ea))
            lay.rstd.append(_take(size, r * ea))
            if ln_bare(spec, i):
                lay.fx.append(_take(size, plan.in_w[i] * es))
        elif k == LAYER_BATCH_NORM:
            var c = spec.in_shape[i].d[0]
            if _xa(spec, i, 3) + _xa(spec, i, 4) != 0:
                lay.fx.append(_take(size, 4 * c * es))
            lay.mean.append(_take(size, c * ea))
            lay.rstd.append(_take(size, c * ea))
        else:
            lay.mean.append(-1)
            lay.rstd.append(-1)
    lay.grad_lo = _take(size, 0)
    if input_grad:  # lane w914: loss_and_grads(input_grad=True); once per such call
        lay.grad_x = _take(size, rows * plan.D * es)
    for i in range(plan.n):  # driver-loop: over layers
        var k = plan.kinds[i]
        lay.bx_at.append(len(lay.bx))
        if not train:
            lay.grad.append(-1)
        elif k == LAYER_BRANCH:
            var s = _src_of(plan, i)
            lay.grad.append(lay.grad[s] if s >= 0 else lay.grad_x)
        elif lay.alias[i]:
            lay.grad.append(lay.grad[i - 1] if i > 0 else lay.grad_x)
        else:
            lay.grad.append(_take(size, rows * plan.out_count[i] * es))
        if not train:
            continue
        if k == LAYER_BATCH_NORM:
            lay.bx.append(_take(size, 2 * spec.in_shape[i].d[0] * ea))
            if _xa(spec, i, 3) != 0:
                lay.bx.append(_take(size, 2 * spec.in_shape[i].d[0] * es))
        elif k == LAYER_LAYER_NORM:
            if ln_bare(spec, i):
                lay.bx.append(_take(size, plan.in_w[i] * es))
        elif k == LAYER_RECURRENT:
            var r = _rnn(spec, i)
            var n = rows * r.T
            var GH = _rnn_gates(r.cell) * r.H
            var dxg = _take(size, n * GH * es)
            lay.bx.append(dxg)
            lay.bx.append(_take(size, n * GH * es) if r.cell == BLOCK_CELL_GRU else dxg)
            lay.bx.append(_take(size, n * r.H * ea))
            lay.bx.append(_take(size, n * r.H * ea))
        elif k == LAYER_NN_MHA:
            var m = _mha(spec, i)
            var self_attn = m.src == NN_MHA_SELF
            lay.bx.append(_take(size, rows * m.T * m.E * es))
            lay.bx.append(_take(size, rows * m.Hn * m.T * (m.S + m.added) * es))
            var dq = _take(size, rows * m.T * (3 * m.E if self_attn else m.E) * es)
            lay.bx.append(dq)
            lay.bx.append(dq if self_attn and m.added == 0 else _take(size, rows * (m.S + m.added) * 2 * m.E * es))
            if m.added > 0:
                lay.bx.append(dq if self_attn else _take(size, rows * m.S * 2 * m.E * es))
    lay.grad_hi = _take(size, 0)


# ---------------------------------------------------------------- forward and backward (driver loops over layers)


def _addr[DEV: Bool](rt: WideRun[DEV], off: Int, x_addr: Int) -> Int:
    return x_addr if off == -1 else rt.at(off)


def _filled[S: DType, A: DType, DEV: Bool](mut rt: WideRun[DEV], at: Int, n: Int, value: Float64) raises:
    """n words at address `at`, all `value`: what stands for a parameter that a layer's option leaves out (lane w1422)."""
    var a = WArgs()
    a.p0 = _bp(at)
    a.f0 = wide_word[A](value)
    rt.launch[S, A, W_FILL](a, n)


def _forward[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], plan: WidePlan, lay: _Lay, B: Int, x_addr: Int, o_p: Int, seed: UInt64, step: Int,
    train: Bool = True, lens: Int = 0,
) raises:
    """The forward of B samples at x_addr; layer i's output at lay.act[i]. lane seq-dtypes2: `train` (batch_norm's
    batch statistics, the attention's dropout) and `lens` (the batch rows' int32 lengths on the column, 0: none)."""
    comptime ES = size_of[Scalar[S]]()
    for i in range(plan.n):  # driver-loop: over layers
        if lay.alias[i]:
            continue
        var k = plan.kinds[i]
        if k > LAYER_RESIDUAL and k != LAYER_RESHAPE and k != LAYER_FLATTEN:
            # lane seq-dtypes2: the next layers (one Int compare a layer for the first lane's kinds)
            _forward2[S, A, DEV](rt, plan, lay, B, x_addr, o_p, seed, step, train, lens, i)
            continue
        var a = WArgs()
        a.p0 = _bp(_addr(rt, lay.act[i - 1] if i > 0 else -1, x_addr))
        var out = rt.at(lay.act[i])
        var cnt = B * plan.out_count[i]
        if k == LAYER_LINEAR:
            var K = plan.in_w[i]
            var O = plan.out_w[i]
            var R = B * plan.in_count[i] // K
            var w = rt.at(o_p) + plan.off[i] * ES
            a.p1 = _bp(w)
            a.p2 = _bp(w + K * O * ES if plan.bias[i] == 1 else w)
            a.p3 = _bp(out)
            a.i0 = K
            a.i1 = O
            a.i2 = plan.bias[i]
            rt.launch[S, A, W_LINEAR_FWD](a, R * O, R * O * K)
        elif k == LAYER_RELU or k == LAYER_SIGMOID or k == LAYER_TANH:
            a.p1 = _bp(out)
            a.i0 = k
            rt.launch[S, A, W_ACT_FWD](a, cnt)
        elif k == LAYER_SOFTMAX:
            var W = plan.in_w[i]
            a.p1 = _bp(out)
            a.i0 = W
            rt.launch[S, A, W_SOFTMAX_FWD](a, cnt // W, 3 * cnt)
        elif k == LAYER_LAYER_NORM:
            var W = plan.in_w[i]
            var g = rt.at(o_p) + plan.off[i] * ES
            a.p1 = _bp(g)
            a.p2 = _bp(g + W * ES)
            a.p3 = _bp(out)
            a.p4 = _bp(rt.at(lay.mean[i]))
            a.p5 = _bp(rt.at(lay.rstd[i]))
            a.i0 = W
            a.f0 = wide_word[A](plan.farg[i])
            if ln_bare(plan.spec, i):
                a.p2 = _bp(rt.at(lay.f(i, 0)))
                _filled[S, A, DEV](rt, rt.at(lay.f(i, 0)), W, 0.0)
            rt.launch[S, A, W_LN_FWD](a, cnt // W, 3 * cnt)
        elif k == LAYER_DROPOUT:
            _drop_args[A](a, plan, i, seed, step)
            a.p1 = _bp(out)
            rt.launch[S, A, W_DROP_FWD](a, cnt)
        elif k == LAYER_RESIDUAL:
            var s = plan.src[i]
            a.p1 = _bp(_addr(rt, lay.act[s] if s >= 0 else -1, x_addr))
            a.p2 = _bp(out)
            rt.launch[S, A, W_ADD](a, cnt)


def _drop_args[A: DType](mut a: WArgs, plan: WidePlan, i: Int, seed: UInt64, step: Int):
    """Dropout layer i's mask words at optimizer step `step` (one mask per (seed, step, order among the layers that
    draw), as the float32 path's) and its scale 1 / (1 - p)."""
    var p = plan.farg[i]
    a.i0 = step * plan.spec.draws + plan.draw[i]
    a.i1 = Int(seed & UInt64(0xFFFFFFFF))
    a.i2 = Int((seed >> 32) & UInt64(0xFFFFFFFF))
    var thr = p * 4294967296.0
    a.i3 = Int(thr) if thr < 4294967295.0 else 4294967295
    a.f0 = wide_word[A](1.0 / (1.0 - p))


def _backward[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], plan: WidePlan, lay: _Lay, B: Int, x_addr: Int, o_p: Int, o_g: Int, seed: UInt64,
    step: Int, lens: Int = 0,
) raises:
    """The backward of the batch: each layer's parameter gradients into o_g (assigned), its input's gradient added
    into the input's (autograd's accumulation), last layer first. The model input takes one where it is asked (lay.grad_x)."""
    comptime ES = size_of[Scalar[S]]()
    for j in range(plan.n):  # driver-loop: over layers, last first
        var i = plan.n - 1 - j
        if lay.alias[i]:
            continue
        var k = plan.kinds[i]
        if k > LAYER_RESIDUAL and k != LAYER_RESHAPE and k != LAYER_FLATTEN:
            # lane seq-dtypes2: the next layers (one Int compare a layer for the first lane's kinds)
            _backward2[S, A, DEV](rt, plan, lay, B, x_addr, o_p, o_g, seed, step, lens, i)
            continue
        var gi = rt.at(lay.grad[i])
        var gin = lay.grad[i - 1] if i > 0 else lay.grad_x
        var xin = _addr(rt, lay.act[i - 1] if i > 0 else -1, x_addr)
        var cnt = B * plan.out_count[i]
        var a = WArgs()
        if k == LAYER_LINEAR:
            var K = plan.in_w[i]
            var O = plan.out_w[i]
            var R = B * plan.in_count[i] // K
            var g = rt.at(o_g) + plan.off[i] * ES
            a.p0 = _bp(xin)
            a.p1 = _bp(gi)
            a.p2 = _bp(g)
            a.i0 = R
            a.i1 = K
            a.i2 = O
            rt.launch[S, A, W_LINEAR_DW](a, K * O, K * O * R)
            if plan.bias[i] == 1:
                var b = WArgs()
                b.p0 = _bp(gi)
                b.p1 = _bp(g + K * O * ES)
                b.i0 = R
                b.i1 = O
                rt.launch[S, A, W_COLSUM](b, O, O * R)
            if gin >= 0:
                var d = WArgs()
                d.p0 = _bp(gi)
                d.p1 = _bp(rt.at(o_p) + plan.off[i] * ES)
                d.p2 = _bp(rt.at(gin))
                d.i0 = K
                d.i1 = O
                rt.launch[S, A, W_LINEAR_DX](d, R * K, R * K * O)
        elif k == LAYER_RELU or k == LAYER_SIGMOID or k == LAYER_TANH:
            if gin >= 0:
                a.p0 = _bp(rt.at(lay.act[i]))
                a.p1 = _bp(gi)
                a.p2 = _bp(rt.at(gin))
                a.i0 = k
                rt.launch[S, A, W_ACT_BWD](a, cnt)
        elif k == LAYER_SOFTMAX:
            if gin >= 0:
                var W = plan.in_w[i]
                a.p0 = _bp(rt.at(lay.act[i]))
                a.p1 = _bp(gi)
                a.p2 = _bp(rt.at(gin))
                a.i0 = W
                rt.launch[S, A, W_SOFTMAX_BWD](a, cnt // W, 3 * cnt)
        elif k == LAYER_LAYER_NORM:
            var W = plan.in_w[i]
            var R = cnt // W
            var g = rt.at(o_g) + plan.off[i] * ES
            a.p0 = _bp(xin)
            a.p1 = _bp(gi)
            a.p2 = _bp(rt.at(lay.mean[i]))
            a.p3 = _bp(rt.at(lay.rstd[i]))
            a.p4 = _bp(g)
            a.p5 = _bp(rt.at(lay.b(i, 0)) if ln_bare(plan.spec, i) else g + W * ES)
            a.i0 = R
            a.i1 = W
            rt.launch[S, A, W_LN_DPARAM](a, W, W * R)
            if gin >= 0:
                var d = WArgs()
                d.p0 = _bp(xin)
                d.p1 = _bp(rt.at(o_p) + plan.off[i] * ES)
                d.p2 = _bp(gi)
                d.p3 = _bp(rt.at(lay.mean[i]))
                d.p4 = _bp(rt.at(lay.rstd[i]))
                d.p5 = _bp(rt.at(gin))
                d.i0 = W
                rt.launch[S, A, W_LN_BWD](d, R, 4 * cnt)
        elif k == LAYER_DROPOUT:
            if gin >= 0:
                _drop_args[A](a, plan, i, seed, step)
                a.p0 = _bp(gi)
                a.p1 = _bp(rt.at(gin))
                rt.launch[S, A, W_DROP_BWD](a, cnt)
        elif k == LAYER_RESIDUAL:
            if gin >= 0:
                a.p0 = _bp(gi)
                a.p1 = _bp(rt.at(gin))
                rt.launch[S, A, W_ADD_INTO](a, cnt)
            var s = plan.src[i]
            var sg = lay.grad[s] if s >= 0 else lay.grad_x
            if sg >= 0:
                var b = WArgs()
                b.p0 = _bp(gi)
                b.p1 = _bp(rt.at(sg))
                rt.launch[S, A, W_ADD_INTO](b, cnt)


# ---------------------------------------------------------------- lane seq-dtypes2: the next layers' drivers


@fieldwise_init
struct _Conv(ImplicitlyCopyable, Movable):
    """A convolution's (or transposed convolution's) geometry: input (C, H, W), output (O, OH, OW), kernel, stride,
    padding and dilation per axis (a 1-D layer has H = OH = KH = SH = DH = 1, PH = 0), groups, bias, transposed."""
    var C: Int
    var H: Int
    var W: Int
    var O: Int
    var OH: Int
    var OW: Int
    var KH: Int
    var KW: Int
    var SH: Int
    var SW: Int
    var PH: Int
    var PW: Int
    var DH: Int
    var DW: Int
    var G: Int
    var bias: Bool
    var tr: Bool

    def kk(self) -> Int:
        return self.KH * self.KW

    def kern(self) -> Int:
        return self.KH | (self.KW << 16) | (self.SH << 32) | (self.SW << 48)

    def pads(self) -> Int:
        return self.PH | (self.PW << 16) | (self.DH << 32) | (self.DW << 48)

    def weights(self) -> Int:
        """The weight's words: (O, C / G, k) or, transposed, (C, O / G, k)."""
        if self.tr:
            return self.C * (self.O // self.G) * self.kk()
        return self.O * (self.C // self.G) * self.kk()


def _conv(spec: ModelSpec, i: Int) -> _Conv:
    var k = spec.kinds[i]
    var si = spec.in_shape[i]
    var so = spec.out_shape[i]
    var two = si.ndim == 3
    var H = si.d[1] if two else 1
    var W = si.d[2] if two else si.d[1]
    var OH = so.d[1] if two else 1
    var OW = so.d[2] if two else so.d[1]
    var ks = _xa(spec, i, 1)
    var st = _xa(spec, i, 2)
    var pd = _xa(spec, i, 3)
    var tr = k == LAYER_CONV_TRANSPOSE1D or k == LAYER_CONV_TRANSPOSE2D
    var G: Int
    var bias: Bool
    var dl = 1
    if tr:
        G = _xa(spec, i, 5) // 2
        bias = _xa(spec, i, 5) % 2 == 1
        dl = Int(spec.farg[i])
    else:
        G = conv_groups(spec, i)
        bias = _xa(spec, i, 4) == 1
        dl = conv_dilation(spec, i)  # lane w640: PyTorch's dilation, packed above the groups
    return _Conv(si.d[0], H, W, so.d[0], OH, OW, ks if two else 1, ks, st if two else 1, st, pd if two else 0, pd,
                 dl if two else 1, dl, G, bias, tr)


def _conv_args(mut a: WArgs, c: _Conv, Cs: Int, Hs: Int, Ws: Int, Cd: Int, Hd: Int, Wd: Int, wmode: Int, acc: Bool):
    a.i0 = Cs | (Cd << 32)
    a.i1 = Hs | (Ws << 32)
    a.i2 = Hd | (Wd << 32)
    a.i3 = c.kern()
    a.i4 = c.pads()
    a.i5 = c.G
    a.i7 = wmode | (2 if acc else 0)


# (hand-numbers, 2026-12-08: named `_PoolShape`, not `_Pool`, the process slot struct of x_decomp/resident.mojo; a
# reader of slot layouts keys structs by name, and this pooling layer's shape is no slot.)
@fieldwise_init
struct _PoolShape(ImplicitlyCopyable, Movable):
    var H: Int
    var W: Int
    var OH: Int
    var OW: Int
    var KH: Int
    var KW: Int
    var SH: Int
    var SW: Int
    var PH: Int
    var PW: Int
    var mode: Int


def _pool(spec: ModelSpec, i: Int) -> _PoolShape:
    var k = spec.kinds[i]
    var si = spec.in_shape[i]
    var so = spec.out_shape[i]
    var two = si.ndim == 3
    var H = si.d[1] if two else 1
    var W = si.d[2] if two else si.d[1]
    var OH = so.d[1] if two else 1
    var OW = so.d[2] if two else so.d[1]
    if k == LAYER_ADAPTIVE_AVGPOOL1D or k == LAYER_ADAPTIVE_AVGPOOL2D:
        return _PoolShape(H, W, OH, OW, 1, 1, 1, 1, 0, 0, 2)
    var mode = 0 if (k == LAYER_MAXPOOL1D or k == LAYER_MAXPOOL2D) else 1
    var ks = _xa(spec, i, 0)
    var st = _xa(spec, i, 1)
    var pd = 0 if two else _xa(spec, i, 2)
    return _PoolShape(H, W, OH, OW, ks if two else 1, ks, st if two else 1, st, 0, pd, mode)


def _pool_args(mut a: WArgs, p: _PoolShape):
    a.i1 = p.H | (p.W << 32)
    a.i2 = p.OH | (p.OW << 32)
    a.i3 = p.KH | (p.KW << 16) | (p.SH << 32) | (p.SW << 48)
    a.i4 = p.PH | (p.PW << 16)
    a.i5 = p.mode


def _pad_args[A: DType](mut a: WArgs, plan: WidePlan, i: Int):
    """Pad layer i's planes, margins, rule and value (`_pad_body`)."""
    ref spec = plan.spec
    var si = spec.in_shape[i]
    var so = spec.out_shape[i]
    var two = si.ndim == 3
    a.i0 = si.d[1] if two else 1
    a.i1 = si.d[2] if two else si.d[1]
    a.i2 = _xa(spec, i, 2)
    a.i3 = _xa(spec, i, 0)
    a.i4 = so.d[1] if two else 1
    a.i5 = so.d[2] if two else so.d[1]
    var k = plan.kinds[i]
    a.i6 = PAD_ZEROS
    if k == LAYER_REFLECTION_PAD:
        a.i6 = PAD_REFLECT
    elif k == LAYER_REPLICATION_PAD:
        a.i6 = PAD_CIRCULAR if _xa(spec, i, 5) == 1 else PAD_REPLICATE
    a.f0 = wide_word[A](plan.farg[i] if k == LAYER_CONSTANT_PAD else 0.0)


def _att_args[A: DType](mut a: WArgs, m: _Mha, qs: Int, ks: Int, koff: Int, voff: Int, drop: Bool, mask: Int,
                        p: Float64, seed: UInt64):
    var hd = m.E // m.Hn
    a.i0 = m.T | ((m.S + m.added) << 32)
    a.i1 = m.Hn | (hd << 32)
    a.i2 = qs | (ks << 32)
    a.i3 = koff | (voff << 32)
    a.i4 = (m.flags & (NN_MHA_CAUSAL | NN_MHA_KEY_PADDING)) | (8 if drop else 0) | (m.added << 8)
    a.i6 = mask
    var thr = p * 4294967296.0
    a.i7 = Int(thr) if thr < 4294967295.0 else 4294967295
    a.f0 = wide_word[A](dsqrt64(1.0 / Float64(hd)))
    a.f1 = wide_word[A](1.0 / (1.0 - p) if drop else 1.0)
    a.f2 = Int64(Int(seed))


def _join_args(mut a: WArgs, m: _Mha, qs: Int):
    """`_kv_join_body`'s sizes: the projected keys and values are columns E .. 3 E of the queries' rows (self-attention), or rows
    of their own."""
    var self_attn = m.src == NN_MHA_SELF
    a.i0 = m.S
    a.i1 = 2 * m.E
    a.i2 = (qs if self_attn else 2 * m.E) | ((m.E if self_attn else 0) << 32)
    a.i3 = m.added
    a.i4 = 1 if m.learned else 0


def _rnn_walk(r: _Rnn, idx: Int) -> Int:
    """The time of the idx-th step walked (reverse walks from the last time down); -1 outside."""
    if idx < 0 or idx >= r.T:
        return -1
    return r.T - 1 - idx if r.reverse else idx


def _forward2[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], plan: WidePlan, lay: _Lay, B: Int, x_addr: Int, o_p: Int, seed: UInt64, step: Int,
    train: Bool, lens: Int, i: Int,
) raises:
    """Layer i's forward, one of the next layers (module note of each body)."""
    comptime ES = size_of[Scalar[S]]()
    ref spec = plan.spec
    var k = plan.kinds[i]
    var xin = _addr(rt, lay.act[i - 1] if i > 0 else -1, x_addr)
    var out = rt.at(lay.act[i])
    var cnt = B * plan.out_count[i]
    var par = rt.at(o_p) + plan.off[i] * ES
    var a = WArgs()
    a.p0 = _bp(xin)
    if (k == LAYER_CONV1D or k == LAYER_CONV2D or k == LAYER_CONV_TRANSPOSE1D or k == LAYER_CONV_TRANSPOSE2D):
        var c = _conv(spec, i)
        a.p1 = _bp(par)
        a.p2 = _bp(par + c.weights() * ES)
        a.p3 = _bp(out)
        a.i6 = 1 if c.bias else 0
        if c.tr:
            _conv_args(a, c, c.C, c.H, c.W, c.O, c.OH, c.OW, 1, False)
            rt.launch[S, A, W_CONV_ADJ](a, cnt, cnt * (c.C // c.G) * c.kk())
        else:
            _conv_args(a, c, c.C, c.H, c.W, c.O, c.OH, c.OW, 0, False)
            rt.launch[S, A, W_CONV_DIRECT](a, cnt, cnt * (c.C // c.G) * c.kk())
    elif (k == LAYER_MAXPOOL1D or k == LAYER_MAXPOOL2D or k == LAYER_AVGPOOL1D or k == LAYER_AVGPOOL2D
          or k == LAYER_ADAPTIVE_AVGPOOL1D or k == LAYER_ADAPTIVE_AVGPOOL2D):
        var p = _pool(spec, i)
        a.p1 = _bp(out)
        _pool_args(a, p)
        if train and p.mode == 0:
            a.p2 = _bp(rt.at(lay.f(i, 0)))  # lane audit-wide: the argmax words the backward reads
            a.i6 = 1
        rt.launch[S, A, W_POOL_FWD](a, cnt, cnt * max(1, (p.H // p.OH + 1) * (p.W // p.OW + 1)))
    elif k == LAYER_BATCH_NORM:
        var C = spec.in_shape[i].d[0]
        var R = _rest(spec, i)
        # lane w1422: affine=False, track_running_stats=False (`_layout`: ones, then zeros, in the place of what is left out;
        # without running statistics the call's rows normalize themselves in a prediction too)
        var bare = _xa(spec, i, 3) != 0
        var tracked = _xa(spec, i, 4) == 0
        var gamma = par
        var beta = par + C * ES
        var running = par + (0 if bare else 2 * C * ES)
        if bare or not tracked:
            var held = rt.at(lay.f(i, 0))
            _filled[S, A, DEV](rt, held, C, 1.0)
            _filled[S, A, DEV](rt, held + C * ES, 3 * C, 0.0)
            if bare:
                gamma = held
                beta = held + C * ES
            if not tracked:
                running = held + 2 * C * ES
        var of_rows = train or not tracked
        if of_rows and B * R <= 1:
            raise Error("ValueError: Expected more than 1 value per channel when training, got input size ["
                + String(B) + ", " + String(C) + "]")
        var st = WArgs()
        st.p0 = _bp(xin)
        st.p1 = _bp(rt.at(lay.mean[i]))
        st.p2 = _bp(rt.at(lay.rstd[i]))
        st.p3 = _bp(running)
        st.p4 = _bp(running + C * ES)
        st.i0 = C
        st.i1 = R
        st.i2 = B
        st.i3 = 1 if of_rows else 0
        st.f0 = wide_word[A](plan.farg[i])
        st.f1 = wide_word[A](plan.mom[i])  # lane audit-wide: the user's binary64 momentum, not its float32 word
        rt.launch[S, A, W_BN_STATS](st, C, B * R * C)
        a.p1 = _bp(gamma)
        a.p2 = _bp(beta)
        a.p3 = _bp(out)
        a.p4 = _bp(rt.at(lay.mean[i]))
        a.p5 = _bp(rt.at(lay.rstd[i]))
        a.i0 = C
        a.i1 = R
        rt.launch[S, A, W_BN_FWD](a, cnt)
    elif _is_pad(k):
        a.p1 = _bp(out)
        _pad_args[A](a, plan, i)
        rt.launch[S, A, W_PAD_FWD](a, cnt)
    elif k == LAYER_EMBEDDING:
        a.p1 = _bp(par)
        a.p2 = _bp(out)
        a.i0 = _xa(spec, i, 1)
        rt.launch[S, A, W_EMB_FWD](a, cnt)
    elif k == LAYER_GELU or k == LAYER_SILU or k == LAYER_SOFTPLUS or k == LAYER_LEAKY_RELU or k == LAYER_ELU:
        a.p1 = _bp(out)
        a.i0 = k
        a.i1 = _xa(spec, i, 0) if k == LAYER_GELU else 0
        a.f0 = wide_word[A](plan.farg[i])
        _launch_coded[S, A, W_ACT2_FWD, DEV](rt, a, k, cnt, 8 * cnt)
    elif k == LAYER_LOG_SOFTMAX:
        var sh = spec.in_shape[i]
        var ax = log_softmax_axis(_xa(spec, i, 0), sh)
        var inner = 1
        for q in range(ax + 1, sh.ndim):  # small-loop(the sample rank, at most 8): shape metadata
            inner *= sh.d[q]
        a.p1 = _bp(out)
        a.i0 = sh.d[ax]
        a.i1 = inner
        a.i2 = 1
        rt.launch[S, A, W_SMAX_AX_FWD](a, cnt // sh.d[ax], 3 * cnt)
    elif k == LAYER_RECURRENT:
        var r = _rnn(spec, i)
        var cell = r.cell
        var GH = _rnn_gates(cell) * r.H
        var w_hh = par + GH * r.F * ES
        var b_ih = w_hh + GH * r.H * ES
        var mm = WArgs()
        mm.p0 = _bp(xin)
        mm.p1 = _bp(par)
        mm.p2 = _bp(b_ih)
        mm.p3 = _bp(rt.at(lay.f(i, 0)))
        mm.i0 = r.F
        mm.i1 = GH
        mm.i2 = 0 if r.bare else 1
        rt.launch[S, A, W_MM_NT](mm, B * r.T * GH, B * r.T * GH * r.F)
        var sa = WArgs()
        sa.p0 = _bp(rt.at(lay.f(i, 0)))
        sa.p1 = _bp(w_hh)
        sa.p2 = _bp(b_ih + GH * ES)
        sa.p3 = _bp(rt.at(lay.f(i, 4)))
        sa.p4 = _bp(rt.at(lay.f(i, 1)))
        sa.p5 = _bp(rt.at(lay.f(i, 2)))
        sa.p6 = _bp(rt.at(lay.f(i, 3)))
        sa.i0 = r.H | (r.T << 32)
        sa.i3 = cell
        sa.i5 = _lengths_from(lens, sa.p0)
        if r.bare:
            sa.p2 = _bp(rt.at(lay.f(i, 5)))
            _filled[S, A, DEV](rt, rt.at(lay.f(i, 5)), GH, 0.0)
        for idx in range(r.T):  # driver-loop: over time steps (each step reads the previous one's state)
            sa.i1 = _rnn_walk(r, idx)
            sa.i2 = _rnn_walk(r, idx - 1)
            if cell == BLOCK_CELL_RNN_RELU:
                rt.launch[S, A, W_RNN_STEP_RELU](sa, B * r.H, B * r.H * GH)
            else:
                rt.launch[S, A, W_RNN_STEP](sa, B * r.H, B * r.H * GH)
        if r.final:
            var la = WArgs()
            la.p0 = _bp(rt.at(lay.f(i, 4)))
            la.p1 = _bp(out)
            la.i0 = r.H | (r.T << 32)
            la.i1 = _rnn_walk(r, r.T - 1)
            rt.launch[S, A, W_RNN_LAST](la, B * r.H)
    elif k == LAYER_NN_MHA:
        var m = _mha(spec, i)
        var self_attn = m.src == NN_MHA_SELF
        var bias = 1 if (m.flags & NN_MHA_BIAS) != 0 else 0
        var w_out = par + m.E * (m.E + 2 * m.kd) * ES
        var b_in = w_out + m.E * m.E * ES
        var b_out = b_in + 3 * m.E * ES
        var q = rt.at(lay.f(i, 0))
        var kv = rt.at(lay.f(i, 1))
        var beside = self_attn and m.added == 0  # the keys and values are columns of the queries' rows
        var qs = 3 * m.E if self_attn else m.E
        var ks = 3 * m.E if beside else 2 * m.E
        var koff = m.E if beside else 0
        var voff = 2 * m.E if beside else m.E
        var projected = rt.at(lay.f(i, 5)) if m.added > 0 else kv
        var pa = WArgs()
        pa.p0 = _bp(xin)
        pa.p1 = _bp(par)
        pa.p2 = _bp(b_in)
        pa.p3 = _bp(q)
        pa.i0 = m.E
        pa.i1 = qs
        pa.i2 = bias
        rt.launch[S, A, W_LINEAR_FWD](pa, B * m.T * qs, B * m.T * qs * m.E)
        if not self_attn:
            var mem = x_addr if m.src == -1 else rt.at(lay.act[m.src])
            var pk = WArgs()
            pk.p0 = _bp(mem)
            pk.p1 = _bp(par + m.E * m.E * ES)
            pk.p2 = _bp(b_in + m.E * ES)
            pk.p3 = _bp(projected)
            pk.i0 = m.kd
            pk.i1 = 2 * m.E
            pk.i2 = bias
            rt.launch[S, A, W_LINEAR_FWD](pk, B * m.S * 2 * m.E, B * m.S * 2 * m.E * m.kd)
        if m.added > 0:
            var jo = WArgs()
            _join_args(jo, m, qs)
            jo.p0 = _bp(projected)
            jo.p1 = _bp(b_out + (m.E * ES if m.learned else 0))  # (bias_k and bias_v stand behind out_proj's bias)
            jo.p2 = _bp(kv)
            rt.launch[S, A, W_KV_JOIN](jo, B * (m.S + m.added) * 2 * m.E)
        var drop = train and plan.farg[i] > 0.0
        var at = WArgs()
        _att_args[A](at, m, qs, ks, koff, voff, drop, step * plan.spec.draws + plan.draw[i], plan.farg[i], seed)
        at.p0 = _bp(q)
        at.i5 = _lengths_from(lens, at.p0)
        at.p1 = _bp(kv)
        at.p2 = _bp(rt.at(lay.f(i, 2)))
        at.p3 = _bp(rt.at(lay.f(i, 3)))
        if m.added > 0:
            rt.launch[S, A, W_ATT_PROBS_ADDED](at, B * m.Hn * m.T, 4 * B * m.T * (m.S + m.added) * m.E)
        else:
            rt.launch[S, A, W_ATT_PROBS](at, B * m.Hn * m.T, 4 * B * m.T * m.S * m.E)
        var ca = at
        ca.p0 = _bp(rt.at(lay.f(i, 3)))
        ca.p1 = _bp(kv)
        ca.p2 = _bp(rt.at(lay.f(i, 4)))
        rt.launch[S, A, W_ATT_CTX](ca, B * m.T * m.E, B * m.T * m.E * m.S)
        var oa = WArgs()
        oa.p0 = _bp(rt.at(lay.f(i, 4)))
        oa.p1 = _bp(w_out)
        oa.p2 = _bp(b_out)
        oa.p3 = _bp(out)
        oa.i0 = m.E
        oa.i1 = m.E
        oa.i2 = bias
        rt.launch[S, A, W_LINEAR_FWD](oa, cnt, cnt * m.E)
    elif k == LAYER_CONCAT:
        var so = spec.out_shape[i]
        var ax = Int(plan.farg[i])
        var inner = 1
        for q in range(ax + 1, so.ndim):  # small-loop(the sample rank): shape metadata
            inner *= so.d[q]
        var ca = WArgs()
        var at = 0
        for q in range(SPEC2_ARGS):  # small-loop(six source words): the parts' addresses and widths
            var v = _xa(spec, i, q)
            if v == CONCAT_UNUSED:
                continue
            var sh = spec.sample if v == -1 else spec.out_shape[v]
            var addr = _bp(_addr(rt, lay.act[v] if v >= 0 else -1, x_addr))
            var w = sh.d[ax]
            if at == 0:
                ca.p0 = addr
                ca.i0 = w
            elif at == 1:
                ca.p1 = addr
                ca.i1 = w
            elif at == 2:
                ca.p2 = addr
                ca.i2 = w
            elif at == 3:
                ca.p3 = addr
                ca.i3 = w
            elif at == 4:
                ca.p4 = addr
                ca.i4 = w
            else:
                ca.p5 = addr
                ca.i5 = w
            at += 1
        ca.p6 = _bp(out)
        ca.i6 = so.d[ax]
        ca.i7 = inner
        rt.launch[S, A, W_CONCAT](ca, cnt)
    elif k == LAYER_MULTIPLY:
        var s = _src_of(plan, i)
        a.p1 = _bp(_addr(rt, lay.act[s] if s >= 0 else -1, x_addr))
        a.p2 = _bp(out)
        rt.launch[S, A, W_MUL2](a, cnt)
    else:
        raise Error("model: the wide forward has no layer code " + String(k))


def _backward2[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], plan: WidePlan, lay: _Lay, B: Int, x_addr: Int, o_p: Int, o_g: Int, seed: UInt64,
    step: Int, lens: Int, i: Int,
) raises:
    """Layer i's backward, one of the next layers: its parameters' gradients assigned into o_g, its inputs'
    gradients added into theirs (the model input takes none)."""
    comptime ES = size_of[Scalar[S]]()
    ref spec = plan.spec
    var k = plan.kinds[i]
    var gi = rt.at(lay.grad[i])
    var gin = lay.grad[i - 1] if i > 0 else lay.grad_x
    var xin = _addr(rt, lay.act[i - 1] if i > 0 else -1, x_addr)
    var cnt = B * plan.out_count[i]
    var par = rt.at(o_p) + plan.off[i] * ES
    var gpar = rt.at(o_g) + plan.off[i] * ES
    var a = WArgs()
    if (k == LAYER_CONV1D or k == LAYER_CONV2D or k == LAYER_CONV_TRANSPOSE1D or k == LAYER_CONV_TRANSPOSE2D):
        var c = _conv(spec, i)
        var dw = WArgs()
        dw.p2 = _bp(gpar)
        dw.i3 = c.kern()
        dw.i4 = c.pads()
        dw.i5 = c.G
        dw.i6 = B
        if c.tr:
            dw.p0 = _bp(xin)
            dw.p1 = _bp(gi)
            dw.i0 = c.C | (c.O << 32)
            dw.i1 = c.H | (c.W << 32)
            dw.i2 = c.OH | (c.OW << 32)
        else:
            dw.p0 = _bp(gi)
            dw.p1 = _bp(xin)
            dw.i0 = c.O | (c.C << 32)
            dw.i1 = c.OH | (c.OW << 32)
            dw.i2 = c.H | (c.W << 32)
        var nw = c.weights()
        rt.launch[S, A, W_CONV_DW](dw, nw, nw * B * (c.H * c.W if c.tr else c.OH * c.OW))
        if c.bias:
            var db = WArgs()
            db.p0 = _bp(gi)
            db.p1 = _bp(gpar + nw * ES)
            db.i0 = c.O
            db.i1 = c.OH * c.OW
            db.i2 = B
            rt.launch[S, A, W_CHSUM](db, c.O, cnt)
        if gin >= 0:
            a.p0 = _bp(gi)
            a.p1 = _bp(par)
            a.p3 = _bp(rt.at(gin))
            var n_in = B * c.C * c.H * c.W
            if c.tr:
                _conv_args(a, c, c.O, c.OH, c.OW, c.C, c.H, c.W, 0, True)
                rt.launch[S, A, W_CONV_DIRECT](a, n_in, n_in * (c.O // c.G) * c.kk())
            else:
                _conv_args(a, c, c.O, c.OH, c.OW, c.C, c.H, c.W, 1, True)
                rt.launch[S, A, W_CONV_ADJ](a, n_in, n_in * (c.O // c.G) * c.kk())
    elif (k == LAYER_MAXPOOL1D or k == LAYER_MAXPOOL2D or k == LAYER_AVGPOOL1D or k == LAYER_AVGPOOL2D
          or k == LAYER_ADAPTIVE_AVGPOOL1D or k == LAYER_ADAPTIVE_AVGPOOL2D):
        if gin >= 0:
            var p = _pool(spec, i)
            a.p0 = _bp(xin)
            a.p1 = _bp(gi)
            a.p2 = _bp(rt.at(gin))
            if p.mode == 0:
                a.p3 = _bp(rt.at(lay.f(i, 0)))  # the forward's argmax words
            _pool_args(a, p)
            var n_in = B * plan.in_count[i]
            rt.launch[S, A, W_POOL_BWD](a, n_in, n_in * 4 * p.KH * p.KW)
    elif k == LAYER_BATCH_NORM:
        var C = spec.in_shape[i].d[0]
        var R = _rest(spec, i)
        var sums = rt.at(lay.b(i, 0))
        var bare = _xa(spec, i, 3) != 0  # (the forward's ones, and two gradients nobody reads: lane w1422)
        var gamma = rt.at(lay.f(i, 0)) if bare else par
        var d_gamma = rt.at(lay.b(i, 1)) if bare else gpar
        a.p0 = _bp(xin)
        a.p1 = _bp(gi)
        a.p2 = _bp(rt.at(lay.mean[i]))
        a.p3 = _bp(rt.at(lay.rstd[i]))
        a.p4 = _bp(d_gamma)
        a.p5 = _bp(d_gamma + C * ES)
        a.p6 = _bp(sums)
        a.i0 = C
        a.i1 = R
        a.i2 = B
        rt.launch[S, A, W_BN_DPARAM](a, C, 2 * cnt)
        if gin >= 0:
            var d = WArgs()
            d.p0 = _bp(xin)
            d.p1 = _bp(gamma)
            d.p2 = _bp(gi)
            d.p3 = _bp(rt.at(lay.mean[i]))
            d.p4 = _bp(rt.at(lay.rstd[i]))
            d.p5 = _bp(rt.at(gin))
            d.p6 = _bp(sums)
            d.i0 = C
            d.i1 = R
            d.i2 = B * R
            rt.launch[S, A, W_BN_DX](d, cnt)
    elif _is_pad(k):
        if gin >= 0:
            a.p0 = _bp(gi)
            a.p1 = _bp(rt.at(gin))
            _pad_args[A](a, plan, i)
            rt.launch[S, A, W_PAD_BWD](a, B * plan.in_count[i], 4 * cnt)
    elif k == LAYER_EMBEDDING:
        # lane audit-wide: the float32 tape's run-sorted scatter-add (autograd/embedding_ops.mojo
        # embedding_runs_into's launches, its plan rule), then one fold a table word over its own run
        var V = _xa(spec, i, 0)
        var n = B * plan.in_count[i]
        var begin = rt.at(lay.f(i, 0))
        var perm = rt.at(lay.f(i, 1))
        var keys = rt.at(lay.f(i, 2))
        var ra = WArgs()
        ra.p0 = _bp(xin)
        ra.p1 = _bp(begin)
        ra.i0 = n
        ra.i1 = -1  # no padding_idx (the description's embedding has none)
        if embedding_plan(AG_EMB_PLAN_AUTO, V, n) == AG_EMB_PLAN_SORT:
            var padded = embedding_sort_length(n)
            var pk = WArgs()
            pk.p0 = _bp(xin)
            pk.p1 = _bp(keys)
            pk.p2 = _bp(perm)
            pk.i0 = n
            pk.i1 = -1
            pk.i2 = V
            pk.i7 = 2
            rt.launch[S, A, W_EMB_RUN](pk, padded)
            var kk = 2
            while kk <= padded:  # driver-loop: over sort network merge sizes (log2 of the batch's ids)
                var jj = kk // 2
                while jj > 0:  # driver-loop: over sort network stages
                    var sa = WArgs()
                    sa.p0 = _bp(keys)
                    sa.p1 = _bp(perm)
                    sa.i0 = kk
                    sa.i1 = jj
                    sa.i7 = 3
                    rt.launch[S, A, W_EMB_RUN](sa, padded // 2)
                    jj //= 2
                kk *= 2
            var sb = WArgs()
            sb.p0 = _bp(keys)
            sb.p1 = _bp(begin)
            sb.i0 = padded
            sb.i7 = 4
            rt.launch[S, A, W_EMB_RUN](sb, V + 1, (V + 1) * 32)
        else:
            ra.i7 = 0
            rt.launch[S, A, W_EMB_RUN](ra, V + 1, (V + 1) * n)
            var pm = ra
            pm.p2 = _bp(perm)
            pm.i7 = 1
            rt.launch[S, A, W_EMB_RUN](pm, V, V * n)
        a.p1 = _bp(gi)
        a.p2 = _bp(gpar)
        a.p3 = _bp(begin)
        a.p4 = _bp(perm)
        a.i0 = _xa(spec, i, 1)
        var nt = V * a.i0
        rt.launch[S, A, W_EMB_BWD](a, nt, nt + n * a.i0)
    elif k == LAYER_GELU or k == LAYER_SILU or k == LAYER_SOFTPLUS or k == LAYER_LEAKY_RELU or k == LAYER_ELU:
        if gin >= 0:
            a.p0 = _bp(xin)
            a.p1 = _bp(gi)
            a.p2 = _bp(rt.at(gin))
            a.i0 = k
            a.i1 = _xa(spec, i, 0) if k == LAYER_GELU else 0
            a.f0 = wide_word[A](plan.farg[i])
            _launch_coded[S, A, W_ACT2_BWD, DEV](rt, a, k, cnt, 8 * cnt)
    elif k == LAYER_LOG_SOFTMAX:
        if gin >= 0:
            var sh = spec.in_shape[i]
            var ax = log_softmax_axis(_xa(spec, i, 0), sh)
            var inner = 1
            for q in range(ax + 1, sh.ndim):  # small-loop(the sample rank, at most 8): shape metadata
                inner *= sh.d[q]
            a.p0 = _bp(rt.at(lay.act[i]))
            a.p1 = _bp(gi)
            a.p2 = _bp(rt.at(gin))
            a.i0 = sh.d[ax]
            a.i1 = inner
            a.i2 = 1
            rt.launch[S, A, W_SMAX_AX_BWD](a, cnt // sh.d[ax], 3 * cnt)
    elif k == LAYER_RECURRENT:
        var r = _rnn(spec, i)
        var cell = r.cell
        var GH = _rnn_gates(cell) * r.H
        var w_hh = par + GH * r.F * ES
        var g_hh = gpar + GH * r.F * ES
        var g_bih = g_hh + GH * r.H * ES
        var dxg = rt.at(lay.b(i, 0))
        var dhg = rt.at(lay.b(i, 1))
        var ba = WArgs()
        ba.p0 = _bp(gi)
        ba.p1 = _bp(w_hh)
        ba.p2 = _bp(rt.at(lay.f(i, 2)))
        ba.p3 = _bp(rt.at(lay.f(i, 1)))
        ba.p4 = _bp(rt.at(lay.f(i, 3)))
        ba.p5 = _bp(dxg)
        ba.p6 = _bp(dhg)
        ba.p7 = _bp(rt.at(lay.b(i, 2)))
        ba.f0 = Int64(rt.at(lay.b(i, 3)) - Int(ba.p7))
        ba.i0 = r.H | (r.T << 32)
        ba.i3 = cell
        ba.i4 = _rnn_walk(r, r.T - 1) if r.final else -1
        ba.i5 = _lengths_from(lens, ba.p0)
        for j in range(r.T):  # driver-loop: over time steps, the last walked first
            var idx = r.T - 1 - j
            ba.i1 = _rnn_walk(r, idx)
            ba.i2 = _rnn_walk(r, idx + 1)
            ba.i6 = _rnn_walk(r, idx - 1)
            if cell == BLOCK_CELL_RNN_RELU:
                rt.launch[S, A, W_RNN_BSTEP_RELU](ba, B * r.H, B * r.H * GH)
            else:
                rt.launch[S, A, W_RNN_BSTEP](ba, B * r.H, B * r.H * GH)
        var R = B * r.T
        var wa = WArgs()
        wa.p0 = _bp(dxg)
        wa.p1 = _bp(xin)
        wa.p2 = _bp(gpar)
        wa.i0 = R
        wa.i1 = GH
        wa.i2 = r.F
        rt.launch[S, A, W_LINEAR_DW](wa, GH * r.F, GH * r.F * R)
        if not r.bare:
            var wb = WArgs()
            wb.p0 = _bp(dxg)
            wb.p1 = _bp(g_bih)
            wb.i0 = R
            wb.i1 = GH
            rt.launch[S, A, W_COLSUM](wb, GH, GH * R)
        var wh = WArgs()
        wh.p0 = _bp(dhg)
        wh.p1 = _bp(rt.at(lay.f(i, 3)))
        wh.p2 = _bp(g_hh)
        wh.i0 = R
        wh.i1 = GH
        wh.i2 = r.H
        rt.launch[S, A, W_LINEAR_DW](wh, GH * r.H, GH * r.H * R)
        if not r.bare:
            var hb = WArgs()
            hb.p0 = _bp(dhg)
            hb.p1 = _bp(g_bih + GH * ES)
            hb.i0 = R
            hb.i1 = GH
            rt.launch[S, A, W_COLSUM](hb, GH, GH * R)
        if gin >= 0:
            var da = WArgs()
            da.p0 = _bp(dxg)
            da.p1 = _bp(par)
            da.p2 = _bp(rt.at(gin))
            da.i0 = r.F
            da.i1 = GH
            rt.launch[S, A, W_MM_ACC](da, R * r.F, R * r.F * GH)
    elif k == LAYER_NN_MHA:
        _mha_backward[S, A, DEV](rt, plan, lay, B, x_addr, o_p, o_g, seed, step, lens, i, gi, gin, xin, par, gpar)
    elif k == LAYER_CONCAT:
        var so = spec.out_shape[i]
        var ax = Int(plan.farg[i])
        var inner = 1
        for q in range(ax + 1, so.ndim):  # small-loop(the sample rank): shape metadata
            inner *= so.d[q]
        var start = 0
        for q in range(SPEC2_ARGS):  # driver-loop: over the concat's parts
            var v = _xa(spec, i, q)
            if v == CONCAT_UNUSED:
                continue
            var sh = spec.sample if v == -1 else spec.out_shape[v]
            var w = sh.d[ax]
            var gv = lay.grad[v] if v >= 0 else lay.grad_x
            if gv >= 0:
                var sa = WArgs()
                sa.p0 = _bp(gi)
                sa.p1 = _bp(rt.at(gv))
                sa.i0 = w
                sa.i1 = so.d[ax]
                sa.i2 = start
                sa.i3 = inner
                rt.launch[S, A, W_SLICE_ADD](sa, B * sh.count())
            start += w
    elif k == LAYER_MULTIPLY:
        var s = _src_of(plan, i)
        var other = _addr(rt, lay.act[s] if s >= 0 else -1, x_addr)
        if gin >= 0:
            a.p0 = _bp(gi)
            a.p1 = _bp(other)
            a.p2 = _bp(rt.at(gin))
            rt.launch[S, A, W_MUL_ACC](a, cnt)
        var gs = lay.grad[s] if s >= 0 else lay.grad_x
        if gs >= 0:
            var b = WArgs()
            b.p0 = _bp(gi)
            b.p1 = _bp(xin)
            b.p2 = _bp(rt.at(gs))
            rt.launch[S, A, W_MUL_ACC](b, cnt)
    else:
        raise Error("model: the wide backward has no layer code " + String(k))


def _mha_backward[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], plan: WidePlan, lay: _Lay, B: Int, x_addr: Int, o_p: Int, o_g: Int, seed: UInt64,
    step: Int, lens: Int, i: Int, gi: Int, gin: Int, xin: Int, par: Int, gpar: Int,
) raises:
    """multihead_attention's backward (module note of `_layout`): the output projection's dW, db and dctx; the
    weights' gradient through the dropout, the softmax VJP, dq and dk / dv; the input projections' dW, db and the
    input's (and a cross source's) gradient."""
    comptime ES = size_of[Scalar[S]]()
    ref spec = plan.spec
    var m = _mha(spec, i)
    var self_attn = m.src == NN_MHA_SELF
    var bias = (m.flags & NN_MHA_BIAS) != 0
    var E = m.E
    var w_out = par + E * (E + 2 * m.kd) * ES
    var g_out = gpar + E * (E + 2 * m.kd) * ES
    var g_bin = g_out + E * E * ES
    var g_bout = g_bin + 3 * E * ES
    var beside = self_attn and m.added == 0  # (as `_forward2`: lane w1422)
    var keys = m.S + m.added
    var qs = 3 * E if self_attn else E
    var ks = 3 * E if beside else 2 * E
    var koff = E if beside else 0
    var voff = 2 * E if beside else E
    var RT = B * m.T
    var RS = B * m.S
    var ctx = rt.at(lay.f(i, 4))
    var dctx = rt.at(lay.b(i, 0))
    var dw = rt.at(lay.b(i, 1))
    var dq = rt.at(lay.b(i, 2))
    var dkv = rt.at(lay.b(i, 3))
    var wo = WArgs()
    wo.p0 = _bp(ctx)
    wo.p1 = _bp(gi)
    wo.p2 = _bp(g_out)
    wo.i0 = RT
    wo.i1 = E
    wo.i2 = E
    rt.launch[S, A, W_LINEAR_DW](wo, E * E, E * E * RT)
    if bias:
        var bo = WArgs()
        bo.p0 = _bp(gi)
        bo.p1 = _bp(g_bout)
        bo.i0 = RT
        bo.i1 = E
        rt.launch[S, A, W_COLSUM](bo, E, E * RT)
    var dc = WArgs()
    dc.p0 = _bp(gi)
    dc.p1 = _bp(w_out)
    dc.p2 = _bp(dctx)
    dc.i0 = E
    dc.i1 = E
    rt.launch[S, A, W_LINEAR_DX](dc, RT * E, RT * E * E)
    var drop = plan.farg[i] > 0.0
    var at = WArgs()
    _att_args[A](at, m, qs, ks, koff, voff, drop, step * plan.spec.draws + plan.draw[i], plan.farg[i], seed)
    var dp = at
    dp.p0 = _bp(dctx)
    dp.p1 = _bp(rt.at(lay.f(i, 1)))
    dp.p2 = _bp(dw)
    var nw = B * m.Hn * m.T * keys
    rt.launch[S, A, W_ATT_DP](dp, nw, nw * (E // m.Hn))
    var ds = at
    ds.p0 = _bp(rt.at(lay.f(i, 2)))
    ds.p2 = _bp(dw)
    rt.launch[S, A, W_ATT_DS](ds, B * m.Hn * m.T, 2 * nw)
    var dqa = at
    dqa.p0 = _bp(dw)
    dqa.p1 = _bp(rt.at(lay.f(i, 1)))
    dqa.p2 = _bp(dq)
    rt.launch[S, A, W_ATT_DQ](dqa, RT * E, RT * E * keys)
    var dka = at
    dka.p0 = _bp(dw)
    dka.p1 = _bp(rt.at(lay.f(i, 0)))
    dka.p2 = _bp(rt.at(lay.f(i, 3)))
    dka.p3 = _bp(dctx)
    dka.p4 = _bp(dkv)
    rt.launch[S, A, W_ATT_DKV](dka, B * keys * E, 2 * B * keys * E * m.T)
    if m.added > 0:
        # the joined gradient's rows of the projected keys and values back to their projection, and the learned row's, which
        # every sample reads, summed over the batch into bias_k and bias_v
        if m.learned:
            var lb = WArgs()
            lb.p0 = _bp(dkv)
            lb.p1 = _bp(g_bout + E * ES)
            lb.i0 = B
            lb.i1 = keys * 2 * E
            rt.launch[S, A, W_COLSUM](lb, 2 * E, 2 * E * B)
        var sp = WArgs()
        _join_args(sp, m, qs)
        sp.p0 = _bp(dkv)
        dkv = rt.at(lay.b(i, 4))
        sp.p1 = _bp(dkv)
        rt.launch[S, A, W_KV_SPLIT](sp, RS * 2 * E)
    # the input projections
    var wi = WArgs()
    wi.p0 = _bp(xin)
    wi.p1 = _bp(dq)
    wi.p2 = _bp(gpar)
    wi.i0 = RT
    wi.i1 = E
    wi.i2 = qs
    rt.launch[S, A, W_LINEAR_DW](wi, E * qs, E * qs * RT)
    if bias:
        var bi = WArgs()
        bi.p0 = _bp(dq)
        bi.p1 = _bp(g_bin)
        bi.i0 = RT
        bi.i1 = qs
        rt.launch[S, A, W_COLSUM](bi, qs, qs * RT)
    if gin >= 0:
        var dx = WArgs()
        dx.p0 = _bp(dq)
        dx.p1 = _bp(par)
        dx.p2 = _bp(rt.at(gin))
        dx.i0 = E
        dx.i1 = qs
        rt.launch[S, A, W_LINEAR_DX](dx, RT * E, RT * E * qs)
    if not self_attn:
        var mem = x_addr if m.src == -1 else rt.at(lay.act[m.src])
        var wk = WArgs()
        wk.p0 = _bp(mem)
        wk.p1 = _bp(dkv)
        wk.p2 = _bp(gpar + E * E * ES)
        wk.i0 = RS
        wk.i1 = m.kd
        wk.i2 = 2 * E
        rt.launch[S, A, W_LINEAR_DW](wk, m.kd * 2 * E, m.kd * 2 * E * RS)
        if bias:
            var bk = WArgs()
            bk.p0 = _bp(dkv)
            bk.p1 = _bp(g_bin + E * ES)
            bk.i0 = RS
            bk.i1 = 2 * E
            rt.launch[S, A, W_COLSUM](bk, 2 * E, 2 * E * RS)
        var gm = lay.grad[m.src] if m.src >= 0 else (lay.grad_x if m.src == -1 else -1)
        if gm >= 0:
            var dm = WArgs()
            dm.p0 = _bp(dkv)
            dm.p1 = _bp(par + E * E * ES)
            dm.p2 = _bp(rt.at(gm))
            dm.i0 = m.kd
            dm.i1 = 2 * E
            rt.launch[S, A, W_LINEAR_DX](dm, RS * m.kd, RS * m.kd * 2 * E)


# ---------------------------------------------------------------- fit


struct WideConfig(Copyable, Movable):
    """A wide fit's options (the member's compile words and fit options, admitted by `seq_wide_admit`)."""
    var loss: Int
    var reduction_sum: Bool
    var opt: Int
    var lr: Float64
    var f1: Float64
    var f2: Float64
    var eps: Float64
    var wd: Float64
    var sched: Int
    var step_size: Int
    var gamma: Float64
    var batch: Int
    var epochs: Int
    var shuffle: Bool
    var seed: UInt64
    var patience: Int
    var tol: Float64
    # lane seq-dtypes2: the fit options the first lane refused (module note of `_fit`)
    var loss_k: Float64            # the loss scalar: huber delta, smooth_l1 beta, pos_weight, margin, poisson variant
    var batchmean: Bool            # kl_div's reduction='batchmean'
    var flags: Int                 # compile's optimizer flags (nesterov / centered / decoupled)
    var f7: Float64                # dampening (sgd), momentum (rmsprop), momentum_decay (nadam)
    var sched_args: List[Float64]  # the schedule's eight argument words (and MultiStepLR's further milestones)
    var clip_norm: Float64         # clip_grad_norm_'s max_norm (0: none)
    var clip_value: Float64        # clip_grad_value_'s bound (0: none)
    var accum: Int                 # accumulation_steps (1: none)
    var start_epoch: Int           # resume: the next epoch's index
    var start_step: Int            # resume: the optimizer steps taken
    var mu_prod: Float64           # resume: nadam's running product of mu
    var restore_best: Bool
    var given_params: Bool         # resume or load_state_dict's weights: the fit starts from the caller's params
    var given_moments: Bool        # resume: and from its optimizer buffers
    var codes: Bool                # the targets are class codes (cross_entropy, nll, a bce_with_logits classifier)
    #: param_groups: per run (first word, words, lr, flags, f1, f2, eps, weight_decay, f7) of the parameter vector
    #: (empty: one group, the compile words)
    var runs: List[Float64]
    # lane w1422: the loss object's options
    var weights: List[Float64]     # weight=: one a class (cross_entropy, nll) or an output (empty: none)
    var smoothing: Float64         # CrossEntropyLoss's label_smoothing
    var log_target: Bool           # KLDivLoss's log_target
    var poisson_eps: Float64       # PoissonNLLLoss's eps

    def __init__(out self):
        self.loss = WIDE_LOSS_MSE
        self.reduction_sum = False
        self.opt = WIDE_OPT_ADAM
        self.lr = 0.001
        self.f1 = 0.9
        self.f2 = 0.999
        self.eps = 1e-8
        self.wd = 0.0
        self.sched = 0
        self.step_size = 1
        self.gamma = 1.0
        self.batch = 32
        self.epochs = 1
        self.shuffle = True
        self.seed = 0
        self.patience = 0
        self.tol = 0.0
        self.loss_k = 1.0
        self.batchmean = False
        self.flags = 0
        self.f7 = 0.0
        self.sched_args = List[Float64](length=8, fill=0.0)
        self.clip_norm = 0.0
        self.clip_value = 0.0
        self.accum = 1
        self.start_epoch = 0
        self.start_step = 0
        self.mu_prod = 1.0
        self.restore_best = False
        self.given_params = False
        self.given_moments = False
        self.codes = False
        self.runs = List[Float64]()
        self.weights = List[Float64]()
        self.smoothing = 0.0
        self.log_target = False
        self.poisson_eps = 1e-8


def _base_epoch_lr(cfg: WideConfig, base: Float64, epoch: Int) raises -> Float64:
    """autograd/model.mojo epoch_lr's schedules in float64 (constant, step: lr gamma^(epoch // step), exponential:
    lr gamma^epoch). The epoch's rate from a base rate (compile's lr, or a parameter group's: one schedule scales every group, as a
    torch scheduler scales each group's initial rate). lane seq-dtypes2: multi_step (lr gamma^k, k the milestones
    passed). lane audit-wide: cosine, cosine_warm_restarts, linear, constant_factor and polynomial in binary64 too
    (PyTorch computes a rate as a Python float; they were the float32 path's float32 words widened, so a float64
    model's rate was rounded to float32): the same closed forms and epoch rules as autograd/nn_optim.mojo
    nn_epoch_lr / nn_factor, the cosine by sequence/lr_table.mojo's portable binary64 series. Host scalars, once an
    epoch and run."""
    if cfg.sched == 0:
        return base
    if cfg.sched <= 2:
        var k = epoch // cfg.step_size if cfg.sched == 1 else epoch
        if k == 0:
            return base
        return base * identical_pow64(cfg.gamma, Float64(k))
    if cfg.sched == NN_SCHED_MULTI_STEP:
        var km = nn_multi_step_count(cfg.sched_args, epoch)
        if km == 0:
            return base
        return base * identical_pow64(cfg.gamma, Float64(km))
    if nn_sched_per_step(cfg.sched):
        return base
    ref args = cfg.sched_args
    if cfg.sched == NN_SCHED_COSINE:
        # torch CosineAnnealingLR's closed form at every epoch (period 2 T_max: past T_max it rises again)
        if not nn_cosine_whole(args[0]):
            return nn_cosine_rate64(base, args[1], epoch, args[0])  # a fractional T_max (lane w854)
        var period = Int(abs(args[0]))
        var done = epoch % (2 * period)
        if done > period:
            done = 2 * period - done
        return nn_cosine_rate64(base, args[1], done, Float64(period))
    if cfg.sched == NN_SCHED_WARM_RESTARTS:
        var period = Int(args[0])
        var mult = Int(args[2])
        var cur = epoch
        while cur >= period:  # driver-loop: over the restarts before this epoch (logarithmic for T_mult > 1)
            cur -= period
            period *= mult
        return nn_cosine_rate64(base, args[1], cur, Float64(period))
    if cfg.sched == NN_SCHED_LINEAR or cfg.sched == NN_SCHED_CONSTANT_FACTOR or cfg.sched == NN_SCHED_POLYNOMIAL:
        return identical_mul64(base, nn_factor(cfg.sched, args, epoch))
    return base


def _step_rate64(sched: Int, lr: Float64, args: List[Float64], t: Int) -> Float64:
    """The binary64 rate of one-based optimizer step t of a per-step schedule (lane audit-wide; the float32 path's
    table is autograd/nn_optim.mojo nn_step_lrs, the float32 word of the same values):
      linear_warmup  lr t / w over the warmup, then lr + (0 - lr) (t - w) / (total - w), 0 from total on
      warmup_cosine  the same warmup, then eta + (lr - eta)(1 + cos(pi (t - w) / (total - w))) / 2, eta from total on
      cyclic         nn_cyclic_value (already binary64), unrounded
      one_cycle      torch OneCycleLR's phases at its step t - 1: (end, start rate, end rate), linear
                     (end - start) pct + start or cosine end + (start - end) / 2 (cos(pi pct) + 1)."""
    if sched == NN_SCHED_CYCLIC:
        var base = lr if args[0] == -1.0 else args[0]
        return nn_cyclic_value(base, args, t - 1)
    if sched == NN_SCHED_ONE_CYCLE:
        var total = Int(args[0])
        var linear = args[4] != 0.0
        var three = args[5] != 0.0
        var init = lr / args[2]
        var low = init / args[3]
        var e1 = identical_mul64(args[1], Float64(total)) - 1.0
        var e2 = identical_mul64(identical_mul64(2.0, args[1]), Float64(total)) - 2.0
        # the phase of torch's step s: the first whose end is >= s, the last one past every end
        var s = Float64(t - 1)
        var start = 0.0
        var end = e1
        var pa = init
        var pb = lr
        if s > e1:
            start = e1
            if three and s <= e2:
                end = e2
                pa = lr
                pb = init
            else:
                if three:
                    start = e2
                    pa = init
                else:
                    pa = lr
                end = Float64(total - 1)
                pb = low
        if end == start:
            return pb
        var pct = (s - start) / (end - start)
        if linear:
            return identical_mul64(pb - pa, pct) + pa
        return pb + identical_mul64((pa - pb) / 2.0, nn_cos_pi64(pct) + 1.0)
    var w = Int(args[0])
    var total = Int(args[1])
    var lo = args[2] if sched == NN_SCHED_WARMUP_COSINE else 0.0
    if t <= w:
        return identical_mul64(lr, Float64(t)) / Float64(w)
    if total < 0:
        return lr
    if t >= total:
        return lo
    var k = Float64(t - w)
    var span = Float64(total - w)
    if sched == NN_SCHED_LINEAR_WARMUP:
        return lr + identical_mul64(lo - lr, k) / span
    return lo + identical_mul64(lr - lo, 1.0 + nn_cos_pi64(k / span)) / 2.0


def _step_lrs64(sched: Int, lr: Float64, args: List[Float64], first: Int, count: Int) raises -> List[Float64]:
    """The binary64 rates of one-based optimizer steps first .. first + count - 1 of a per-step schedule, filled once
    a fit or call (nn_step_lrs' refusal of one_cycle past total_steps), split across the host's workers."""
    if sched == NN_SCHED_ONE_CYCLE:
        var total = Int(args[0])
        if first + count - 1 > total:
            raise Error("ValueError: model fit: one_cycle's total_steps is " + String(total)
                        + " and this fit runs optimizer steps " + String(first) + " to " + String(first + count - 1))
    var n = max(count, 1)
    var rates = List[Float64](length=n, fill=lr)
    var dst = Int(rates.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, 64 * n)
    var chunk = host_predict_chunk(n, tasks)
    def task(worker: Int) {imm dst, imm sched, imm lr, imm args, imm first, imm count, imm chunk}:
        for k in range(worker * chunk, min((worker + 1) * chunk, count)):
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=k] = _step_rate64(sched, lr, args,
                                                                                               first + k)
    host_parallelize(task, tasks)
    _ = rates.unsafe_ptr()
    return rates^


def _cast_args(mut a: WArgs, c: CastIn, raw_addr: Int):
    """W_CAST_IN's words for the caller's array c whose span starts at raw_addr."""
    a.p0 = _bp(raw_addr)
    a.i0 = c.kind
    a.i1 = c.itemsize
    a.i2 = c.cols
    a.i3 = c.origin()
    a.i4 = c.s0
    a.i5 = c.s1
    if c.steps > 0:  # lane w640b: a stepped view's words (its launches are W_CAST_IN_STEPS / W_CAST_IDS_STEPS)
        a.f0 = Int64(c.s2)
        a.f1 = Int64(c.inner)


struct WideData(Movable):
    """A wide fit's arrays (lane seq-dtypes2): X and y (labels: class codes made on the column, the sorted classes
    into classes_addr), the rows' sequence lengths (int32 host words; empty: none) and validation_data (its X, y and
    lengths)."""
    var X: CastIn
    var Y: CastIn
    var labels: Bool
    var classes_addr: Int
    var lens: List[Int32]
    var has_val: Bool
    var VX: CastIn
    var VY: CastIn
    var vlens: List[Int32]

    def __init__(out self, X: CastIn, Y: CastIn, labels: Bool, classes_addr: Int):
        self.X = X
        self.Y = Y
        self.labels = labels
        self.classes_addr = classes_addr
        self.lens = List[Int32]()
        self.has_val = False
        self.VX = X
        self.VY = Y
        self.vlens = List[Int32]()


struct WideState(Movable):
    """A wide fit's buffers in and out (lane seq-dtypes2): params, the optimizer buffers (m, v and centered rmsprop's
    third, in the model's dtype), this fit's curve words (and validation losses), the optimizer steps taken in all,
    the epochs run, the best validation epoch (-1: none) and nadam's running product."""
    var params: List[UInt8]
    var moment: List[UInt8]
    var variance: List[UInt8]
    var third: List[UInt8]
    var curve: List[Float64]
    var val_curve: List[Float64]
    var steps: Int
    var epochs_run: Int
    var best_epoch: Int
    var mu_prod: Float64

    def __init__(out self):
        self.params = List[UInt8]()
        self.moment = List[UInt8]()
        self.variance = List[UInt8]()
        self.third = List[UInt8]()
        self.curve = List[Float64]()
        self.val_curve = List[Float64]()
        self.steps = 0
        self.epochs_run = 0
        self.best_epoch = -1
        self.mu_prod = 1.0


@fieldwise_init
struct _Run(ImplicitlyCopyable, Movable):
    """A run of parameter words one optimizer configuration steps: first word, words, base rate, flags, f1, f2, eps,
    weight_decay, f7."""
    var first: Int
    var count: Int
    var lr: Float64
    var flags: Int
    var f1: Float64
    var f2: Float64
    var eps: Float64
    var wd: Float64
    var f7: Float64


def _runs(plan: WidePlan, cfg: WideConfig) -> List[_Run]:
    """The optimizer's runs: compile's configuration over every parameter word, or param_groups' runs; either way cut
    around the words the optimizer never updates (plan.state)."""
    var src = List[_Run]()
    if len(cfg.runs) == 0:
        src.append(_Run(0, plan.NP, cfg.lr, cfg.flags, cfg.f1, cfg.f2, cfg.eps, cfg.wd, cfg.f7))
    else:
        var k = 0
        while k + 9 <= len(cfg.runs):  # driver-loop: over the groups' runs (model structure)
            ref r = cfg.runs
            src.append(_Run(Int(r[k]), Int(r[k + 1]), r[k + 2], Int(r[k + 3]), r[k + 4], r[k + 5], r[k + 6],
                            r[k + 7], r[k + 8]))
            k += 9
    var out = List[_Run]()
    for j in range(len(src)):  # driver-loop: over runs (model structure)
        var lo = src[j].first
        var hi = lo + src[j].count
        var s = 0
        while s + 1 < len(plan.state) and lo < hi:  # driver-loop: over the held ranges (model structure)
            var a0 = plan.state[s]
            var a1 = a0 + plan.state[s + 1]
            if a1 > lo and a0 < hi:
                if a0 > lo:
                    var piece = src[j]
                    piece.first = lo
                    piece.count = a0 - lo
                    out.append(piece)
                lo = max(lo, a1)
            s += 2
        if hi > lo:
            var piece = src[j]
            piece.first = lo
            piece.count = hi - lo
            out.append(piece)
    return out^


def _radam64(b1: Float64, b2: Float64, t: Int, lr: Float64) -> Tuple[Float64, Float64]:
    """opt_torch_scalars64.mojo torch_radam_scalars in float64 throughout (a float64 model's step size is not rounded to
    float32): (A, 1 when rectified)."""
    var T = Float64(t)
    var p1 = identical_pow64(b1, T)
    var p2 = identical_pow64(b2, T)
    var bc1 = 1.0 - p1
    var bc2 = 1.0 - p2
    var rho_inf = 2.0 / (1.0 - b2) - 1.0
    var rho_t = rho_inf - identical_mul64(identical_mul64(2.0, T), p2) / bc2
    if rho_t > 5.0:
        var num = identical_mul64(identical_mul64(rho_t - 4.0, rho_t - 2.0), rho_inf)
        var den = identical_mul64(identical_mul64(rho_inf - 4.0, rho_inf - 2.0), rho_t)
        var rect = dsqrt64(num / den)
        return (identical_mul64(identical_mul64(lr, rect), dsqrt64(bc2)) / bc1, 1.0)
    return (lr / bc1, 0.0)


def _clip_planned(plan: WidePlan, clips: Bool) raises:
    """A fit or step that clips needs the plan's table of parameter tensors (`WidePlan.clip`; one test a call)."""
    if clips and plan.clip.tensors < 1:
        raise Error("RuntimeError: mojolearn core: a wide model's plan names no parameter tensors to clip")


def _clip_launch[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], plan: WidePlan, gp: Int, o_sq: Int, o_coef: Int, o_ctab: Int, max_norm: Float64,
) raises:
    """clip_grad_norm_(max_norm) of the gradient at `gp`, in place: the nodes, the coefficient, the scale."""
    var sq = WArgs()
    sq.p0 = _bp(gp)
    sq.p1 = _bp(rt.at(o_sq))
    sq.p2 = _bp(rt.at(o_ctab))
    sq.i0 = plan.clip.tensors
    sq.i1 = plan.clip.group
    rt.launch[S, A, W_SQSUM](sq, plan.clip.threads, plan.NP)
    var cc = WArgs()
    cc.p0 = _bp(rt.at(o_sq))
    cc.p1 = _bp(rt.at(o_coef))
    cc.p2 = _bp(rt.at(o_ctab))
    cc.i0 = plan.clip.tensors
    cc.i1 = plan.clip.group
    cc.f0 = wide_word[A](max_norm)
    rt.launch[S, A, W_CLIP_COEF](cc, 1)
    var sc = WArgs()
    sc.p0 = _bp(gp)
    sc.p1 = _bp(rt.at(o_coef))
    sc.i1 = 1
    rt.launch[S, A, W_SCALE](sc, plan.NP)


def _opt_launch[S: DType, A: DType, DEV: Bool, HOME: Bool = False](
    mut rt: WideRun[DEV], cfg: WideConfig, r: _Run, lr: Float64, t: Int, mut mu_prod: Float64, o_p: Int, gp: Int,
    o_m: Int, o_v: Int, o_w: Int,
) raises:
    """One optimizer step (one-based step t at rate lr) over run r: W_OPT for sgd / adam / adamw (the first lane's
    body), W_OPT2 for the others, the host scalars once a step and run. HOME: their W_*_HOME forms (`_stp`)."""
    comptime ES = size_of[Scalar[S]]()
    var off = r.first * ES
    var a = WArgs()
    a.p0 = _bp(rt.at(o_p) + off)
    a.p1 = _bp(gp + off)
    a.p2 = _bp(rt.at(o_m) + off)
    a.p3 = _bp(rt.at(o_v) + off)
    a.p4 = _bp(rt.at(o_w) + off)
    a.f0 = wide_word[A](lr)
    a.f1 = wide_word[A](r.f1)
    a.f2 = wide_word[A](r.f2)
    a.f3 = wide_word[A](r.eps)
    a.f4 = wide_word[A](r.wd)
    var kind = cfg.opt
    var amsgrad = kind == OPT_ADAM_AMSGRAD or kind == OPT_ADAMW_AMSGRAD  # lane w1065
    if kind == WIDE_OPT_SGD or kind == WIDE_OPT_ADAM or kind == WIDE_OPT_ADAMW or amsgrad:
        if kind == WIDE_OPT_SGD:
            a.i0 = 1 if r.f1 != 0.0 else 0
            a.i1 = r.flags & 1
            a.i2 = 1 if t == 1 else 0
            if r.f7 != 0.0:
                a.i3 = 1
                a.f5 = wide_word[A](1.0 - r.f7)
        else:
            a.i0 = 2 if kind == WIDE_OPT_ADAM or kind == OPT_ADAM_AMSGRAD else 3
            var bc1 = 1.0 - identical_pow64(r.f1, Float64(t))
            var bc2 = 1.0 - identical_pow64(r.f2, Float64(t))
            a.f5 = wide_word[A](lr / bc1)
            a.f6 = wide_word[A](dsqrt64(bc2))
            # w95-census-c (2026-12-14): every host scalar's product below is pinned (two roundings on every
            # column, never the compiler's fusion choice; census site _opt_launch 6/0, host and device libraries)
            a.f7 = wide_word[A](1.0 - identical_mul64(lr, r.wd))
        comptime PLAIN = W_OPT_HOME if HOME else W_OPT
        comptime KEPT_MAXIMUM = W_OPT_AMSGRAD_HOME if HOME else W_OPT_AMSGRAD
        if amsgrad:
            rt.launch[S, A, KEPT_MAXIMUM](a, r.count)
        else:
            rt.launch[S, A, PLAIN](a, r.count)
        return
    a.i0 = kind
    a.i1 = r.flags
    if kind == 3:
        a.f1 = wide_word[A](r.f7)  # rmsprop: momentum (compile's f7), alpha f2
    elif kind == 4:
        a.f5 = wide_word[A](lr / (1.0 + identical_mul64(Float64(t - 1), r.f1)))
    elif kind == 8:
        a.f5 = wide_word[A](lr / (1.0 - identical_pow64(r.f1, Float64(t))))
    elif kind == 9:
        var md = r.f7
        var mu = identical_mul64(r.f1, 1.0 - identical_mul64(0.5, identical_pow64(0.96, Float64(t) * md)))
        var mu_next = identical_mul64(r.f1, 1.0 - identical_mul64(0.5, identical_pow64(0.96, Float64(t + 1) * md)))
        mu_prod = identical_mul64(mu_prod, mu)
        a.f0 = wide_word[A](1.0 - identical_mul64(lr, r.wd))
        a.f5 = wide_word[A](-lr * (1.0 - mu) / (1.0 - mu_prod))
        a.f6 = wide_word[A](-lr * mu_next / (1.0 - identical_mul64(mu_prod, mu_next)))
        a.f7 = wide_word[A](1.0 - identical_pow64(r.f2, Float64(t)))
    elif kind == 12:
        var sc = _radam64(r.f1, r.f2, t, lr)
        a.f0 = wide_word[A](1.0 - identical_mul64(lr, r.wd))
        a.f5 = wide_word[A](sc[0])
        a.f6 = wide_word[A](sc[1])
    comptime if HOME:  # (its compute type is float32: never the Apple column's W64)
        rt.launch[S, A, W_OPT2_HOME](a, r.count)
    else:
        _launch_coded[S, A, W_OPT2, DEV](rt, a, kind, r.count)


def _loss_room(mut size: Int, cfg: WideConfig, O: Int, es: Int, ea: Int) -> Int:
    """The offset of the loss's weights, one a class or an output, with one A word behind them; -1 without weights."""
    if len(cfg.weights) == 0:
        return -1
    var at = _take(size, O * es)
    _ = _take(size, ea)
    return at


def _loss_weights_up[S: DType, DEV: Bool](mut rt: WideRun[DEV], cfg: WideConfig, at: Int) raises -> Int:
    """The loss's weights into the arena at `at` (`_loss_room`), once a call: their address, 0 without weights."""
    if at < 0:
        return 0
    comptime ES = size_of[Scalar[S]]()
    var n = len(cfg.weights)
    var words = List[UInt8](length=n * ES, fill=0)
    seq_wide_convert(Int(cfg.weights.unsafe_ptr()), WIDE_F64, Int(words.unsafe_ptr()), WIDE_F64 if ES == 8 else WIDE_F16, n)
    rt.put(at, Int(words.unsafe_ptr()), n * ES)
    rt.wait()
    _ = len(words)  # read by the copy above
    return rt.at(at)


def _loss_of_classes[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], cfg: WideConfig, B: Int, var la: WArgs, blocks: Int, weights: Int, lscale: Float64,
) raises -> Float64:
    """cross_entropy with label smoothing or class weights, nll with class weights (`_ce_opt_body`); the scale of the
    rows' sum. A weighted mean is over the sum of the rows' class weights, which is folded on the column first."""
    comptime ES = size_of[Scalar[S]]()
    var O = la.i0
    la.f0 = wide_word[A](lscale)
    la.f1 = wide_word[A](1.0 - cfg.smoothing)
    la.f2 = wide_word[A](cfg.smoothing / Float64(O))
    la.i1 = 1 if cfg.loss == WIDE_LOSS_NLL else 0
    var scale = lscale
    if weights != 0:
        la.i2 = 1
        la.p4 = _bp(weights)
        if not cfg.reduction_sum:
            var inverse = weights + (O * ES + 63) // 64 * 64
            var rw = WArgs()
            rw.p0 = _bp(weights)
            rw.p1 = la.p1
            rw.p2 = la.p2
            rt.launch[S, A, W_ROW_WEIGHT](rw, B)
            var nbb = (B + _FOLD_ROWS - 1) // _FOLD_ROWS
            var fo = WArgs()
            fo.p0 = la.p2
            fo.p1 = _bp(blocks)
            fo.i0 = B
            fo.i1 = _FOLD_ROWS
            rt.launch[S, A, W_FOLD](fo, nbb, B)
            var iv = WArgs()
            iv.p0 = _bp(blocks)
            iv.p1 = _bp(inverse)
            iv.i0 = nbb
            rt.launch[S, A, W_WEIGHT_INV](iv, 1)
            la.i3 = 1
            la.p5 = _bp(inverse)
            scale = 1.0
    rt.launch[S, A, W_CE_OPT](la, B, 4 * B * O)
    return scale


def _loss_launch[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], cfg: WideConfig, B: Int, O: Int, y_out: Int, y: Int, rows: Int, grad: Int, blocks: Int, weights: Int,
) raises -> Tuple[Float64, Float64]:
    """The batch's loss rows (A words at rows) and its gradient into grad; returns (the loss's scale over the rows'
    sums, the batch's curve factor: its rows for a mean, 1 for a sum). `weights`: the loss's weights
    (`_loss_weights_up`; 0 none), `blocks` the fold's words."""
    var la = WArgs()
    la.p0 = _bp(y_out)
    la.p1 = _bp(y)
    la.p2 = _bp(rows)
    la.p3 = _bp(grad)
    la.i0 = O
    var per_row = cfg.loss == WIDE_LOSS_CE or cfg.loss == WIDE_LOSS_NLL or cfg.batchmean
    var total = Float64(B) if per_row else Float64(B * O)
    var lscale = 1.0 if cfg.reduction_sum else 1.0 / total
    if cfg.loss == WIDE_LOSS_MULTILABEL and cfg.reduction_sum:
        lscale = 1.0 / Float64(O)  # MultiLabelSoftMarginLoss sums each sample's mean over the classes
    if cfg.smoothing != 0.0 or (weights != 0 and (cfg.loss == WIDE_LOSS_CE or cfg.loss == WIDE_LOSS_NLL)):
        lscale = _loss_of_classes[S, A, DEV](rt, cfg, B, la, blocks, weights, lscale)
    elif cfg.loss == WIDE_LOSS_MSE:
        la.f0 = wide_word[A](2.0 if cfg.reduction_sum else 2.0 / total)
        rt.launch[S, A, W_MSE](la, B, B * O)
    elif cfg.loss == WIDE_LOSS_L1:
        la.f0 = wide_word[A](lscale)
        rt.launch[S, A, W_L1](la, B, B * O)
    elif cfg.loss == WIDE_LOSS_CE:
        la.f0 = wide_word[A](lscale)
        rt.launch[S, A, W_CE](la, B, 3 * B * O)
    else:
        la.f0 = wide_word[A](lscale)
        la.f1 = wide_word[A](1.0 if cfg.loss == WIDE_LOSS_MULTILABEL else
                             (cfg.poisson_eps if cfg.loss == WIDE_LOSS_POISSON else cfg.loss_k))
        la.i1 = cfg.loss
        la.i2 = Int(cfg.loss_k) if cfg.loss == WIDE_LOSS_POISSON else 0
        la.i3 = 1 if cfg.loss == WIDE_LOSS_BCE_LOGITS and cfg.codes else 0
        if weights != 0 or cfg.log_target:
            var code = WIDE_LOSS_KL_LOG if cfg.log_target else cfg.loss
            la.i1 = code
            if weights != 0:
                la.i4 = 1
                la.p4 = _bp(weights)
            _launch_coded[S, A, W_LOSS2_OPT, DEV](rt, la, code, B, 8 * B * O)
        else:
            _launch_coded[S, A, W_LOSS2, DEV](rt, la, cfg.loss, B, 8 * B * O)
    return (lscale, 1.0 if cfg.reduction_sum else Float64(B))


def _fold_total[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], B: Int, rows: Int, blocks: Int, acc: Int, lscale: Float64, factor: Float64,
) raises:
    var nbb = (B + _FOLD_ROWS - 1) // _FOLD_ROWS
    var fo = WArgs()
    fo.p0 = _bp(rows)
    fo.p1 = _bp(blocks)
    fo.i0 = B
    fo.i1 = _FOLD_ROWS
    rt.launch[S, A, W_FOLD](fo, nbb, B)
    var ta = WArgs()
    ta.p0 = _bp(blocks)
    ta.p1 = _bp(acc)
    ta.i0 = nbb
    ta.f0 = wide_word[A](lscale)
    ta.f1 = wide_word[A](factor)
    rt.launch[S, A, W_TOTAL](ta, 1)


def _read_word[S: DType, A: DType, DEV: Bool](mut rt: WideRun[DEV], off: Int) raises -> Float64:
    """One A word of the arena, read to the host (one read an epoch: the curve's)."""
    var word = List[Float64](length=1, fill=0.0)
    comptime EA = size_of[Scalar[A]]()
    rt.get(Int(word.unsafe_ptr()), off, EA)
    var v: Float64
    comptime if A == DType.float64 or A == W64:
        v = word[0]
    else:
        v = Float64(bitcast[DType.float32](UInt32(Int(bitcast[DType.uint64](word[0])) & 0xFFFFFFFF)))
    _ = word.unsafe_ptr()
    return v


def _read_flag[DEV: Bool](mut rt: WideRun[DEV], off: Int) raises -> Bool:
    var word = List[Int32](length=1, fill=0)
    rt.get(Int(word.unsafe_ptr()), off, 4)
    var v = word[0] != 0
    _ = word.unsafe_ptr()
    return v


def _cast_x[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], plan: WidePlan, X: CastIn, o_raw: Int, o_x: Int, o_flag: Int,
) raises:
    """The caller's X into the arena: its bytes as they are, cast on the column (to the model's dtype; an embedding
    model's ids to int32, a bad id refused here, before any row is read: PyTorch's IndexError)."""
    from sequence.seq_member_store import seq_member_store_ptr  # function scope: an import cannot sit in a branch

    var xs = X.start()
    comptime if DEV:
        if X.addr < 0:
            # a slot of the image's member store (lane w833: a hand-off X the member adopted), cast where it lies
            xs = seq_member_store_ptr(-X.addr - 1, X.count())
        else:
            rt.put(o_raw, X.start(), X.nbytes())
            xs = rt.at(o_raw)
    var ca = WArgs()
    _cast_args(ca, X, xs)
    ca.p1 = _bp(rt.at(o_x))
    if plan.ids:
        var z = WArgs()
        z.p0 = _bp(rt.at(o_flag))
        z.i0 = 0
        rt.launch[S, A, W_FILL32](z, 1)
        ca.p2 = _bp(rt.at(o_flag))
        ca.i6 = plan.num_ids
        if X.steps > 0:
            rt.launch[S, A, W_CAST_IDS_STEPS](ca, X.rows * X.cols)  # lane w640b: batch_first=False ids
        else:
            rt.launch[S, A, W_CAST_IDS](ca, X.rows * X.cols)
        if _read_flag[DEV](rt, o_flag):
            raise Error("IndexError: index out of range in self (an embedding id is not an integer in [-"
                + String(plan.num_ids) + ", " + String(plan.num_ids) + "))")
    elif X.steps > 0:
        rt.launch[S, A, W_CAST_IN_STEPS](ca, X.rows * X.cols)  # lane w640b: batch_first=False X
    else:
        rt.launch[S, A, W_CAST_IN](ca, X.rows * X.cols)


def _fit[S: DType, A: DType](
    plan: WidePlan, cfg: WideConfig, data: WideData, mut st: WideState,
) raises -> Int:
    """The fit (module note; lane seq-dtypes2 adds the module note's options below); returns the class count (0 for
    dense targets).

    OPTIONS (lane seq-dtypes2), PyTorch's training loop's own semantics:
      resume / load_state_dict: the fit starts from st.params (and, resuming, its buffers, epoch and step: the
        shuffle and the schedule continue at the next epoch, the bias corrections at the next step);
      validation_data: after every epoch the validation loss (the eval forward: batch_norm's running statistics, no
        dropout), the val curve, n_iter_no_change monitoring it; restore_best_weights keeps the best epoch's
        parameters on the column and puts them back at the end;
      lengths: the rows' sequence lengths, gathered per batch (the recurrent cells' packed steps, the attention's
        key padding);
      accumulation_steps k: the batches of a group sum their gradients and the group's last batch steps with their
        mean; clip_grad_norm_ (the norm of the parameter tensors' norms, one coefficient min(1, max_norm / (norm +
        1e-6)) on the column, every word scaled) and clip_grad_value_, after it;
      param_groups: one optimizer configuration a run of parameter words (cfg.runs);
      the losses and optimizers of `_loss2_body` / `_opt2_body`; the schedules of `_base_epoch_lr` and the
        per-step ones (linear_warmup, one_cycle, cyclic, warmup_cosine: `_step_lrs64`, the binary64 values of the
        float32 path's nn_step_lrs table)."""
    comptime DEV = TARGET_COLUMN != COLUMN_CPU
    comptime ES = size_of[Scalar[S]]()
    comptime EA = size_of[Scalar[A]]()
    var X = data.X
    var Y = data.Y
    var labels = data.labels
    var N = X.rows
    var D = plan.D
    var O = plan.O
    var NP = plan.NP
    var XE = 4 if plan.ids else ES
    var bs = min(cfg.batch, N)
    var has_len = len(data.lens) > 0
    var size = 0
    var o_x = _take(size, N * D * XE)
    var o_y = _take(size, N * 4 if labels else N * O * ES)
    var o_xraw = -1
    var o_yraw = -1
    comptime if DEV:
        o_xraw = _take(size, X.nbytes())
        if not labels:
            o_yraw = _take(size, Y.nbytes())
    var o_flag = _take(size, 64)
    var o_perm = _take(size, N * 4 if cfg.shuffle else 0)
    var o_p = _take(size, NP * ES)
    var o_g = _take(size, NP * ES)
    var o_m = _take(size, NP * ES)
    var o_v = _take(size, NP * ES)
    var o_w = _take(size, NP * ES)
    var o_acc_g = _take(size, NP * ES if cfg.accum > 1 else 0)
    var o_best = _take(size, NP * ES if cfg.restore_best else 0)
    var clips = cfg.clip_norm > 0.0
    _clip_planned(plan, clips)
    var o_sq = _take(size, plan.clip.leaves * EA if clips else 0)
    var o_coef = _take(size, CLIP_CELL_WORDS * EA if clips else 0)
    var o_ctab = _take(size, 4 * len(plan.clip_words) if clips else 0)
    var o_p32 = _take(size, NP * 4)
    # a shuffled batch's gathered rows, targets and lengths
    var o_xb = _take(size, bs * D * XE if cfg.shuffle else 0)
    var o_yb = _take(size, (bs * 4 if labels else bs * O * ES) if cfg.shuffle else 0)
    var o_len = _take(size, N * 4 if has_len else 0)
    var o_lb = _take(size, bs * 4 if has_len and cfg.shuffle else 0)
    var nb = (bs + _FOLD_ROWS - 1) // _FOLD_ROWS
    var o_rows = _take(size, bs * EA)
    var o_blocks = _take(size, nb * EA)
    var o_acc = _take(size, 4 * EA)
    var o_lw = _loss_room(size, cfg, O, ES, EA)
    var lay = _Lay()
    _layout(lay, size, plan, bs, True, ES, EA)
    # validation_data: its inputs, targets, lengths and one inference layout of its chunk
    var NV = data.VX.rows if data.has_val else 0
    var vchunk = max(NV, 1) if plan.together else min(max(NV, 1), _PREDICT_CHUNK)
    var o_vx = _take(size, NV * D * XE)
    var o_vy = _take(size, NV * 4 if labels else NV * O * ES)
    var o_vxraw = -1
    var o_vyraw = -1
    comptime if DEV:
        if data.has_val:
            o_vxraw = _take(size, data.VX.nbytes())
            o_vyraw = _take(size, data.VY.nbytes())
    var o_cls = _take(size, NV * data.Y.itemsize if labels and data.has_val else 0)
    var o_vlen = _take(size, NV * 4 if has_len and data.has_val else 0)
    var o_vg = _take(size, vchunk * O * ES if data.has_val else 0)
    var o_vrows = _take(size, vchunk * EA if data.has_val else 0)
    var o_vblocks = _take(size, ((vchunk + _FOLD_ROWS - 1) // _FOLD_ROWS) * EA if data.has_val else 0)
    var o_vacc = _take(size, 4 * EA)
    var lay_v = _Lay()
    if data.has_val:
        _layout(lay_v, size, plan, vchunk, False, ES, EA)
    var rt = WideRun[DEV](size)
    var weights = _loss_weights_up[S, DEV](rt, cfg, o_lw)
    _cast_x[S, A, DEV](rt, plan, X, o_xraw, o_x, o_flag)
    var k = 0
    if labels:
        var kind = label_kind_of(Y.kind, Y.itemsize, "y")
        comptime if DEV:
            k = device_unique_inverse_cast(rt.ctx.value(), Y, kind, data.classes_addr, rt.at(o_y), True)
        else:
            k = host_unique_inverse_cast(Y, kind, data.classes_addr, rt.at(o_y))
        k = model_class_count(k, O, 2 if cfg.loss == WIDE_LOSS_BCE_LOGITS else 1)
    else:
        var ys = Y.start()
        comptime if DEV:
            rt.put(o_yraw, Y.start(), Y.nbytes())
            ys = rt.at(o_yraw)
        var cy = WArgs()
        _cast_args(cy, Y, ys)
        cy.p1 = _bp(rt.at(o_y))
        rt.launch[S, A, W_CAST_IN](cy, N * O)
    if has_len:
        rt.put(o_len, Int(data.lens.unsafe_ptr()), N * 4)
    if clips:
        rt.put(o_ctab, Int(plan.clip_words.unsafe_ptr()), 4 * len(plan.clip_words))  # once a fit
    if data.has_val:
        _cast_x[S, A, DEV](rt, plan, data.VX, o_vxraw, o_vx, o_flag)
        var vys = data.VY.start()
        comptime if DEV:
            rt.put(o_vyraw, data.VY.start(), data.VY.nbytes())
            vys = rt.at(o_vyraw)
        var cv = WArgs()
        _cast_args(cv, data.VY, vys)
        if labels:
            # the validation labels' codes among the fit's classes (the same dtype; an unseen label is refused)
            rt.put(o_cls, data.classes_addr, k * Y.itemsize)
            var zf = WArgs()
            zf.p0 = _bp(rt.at(o_flag))
            rt.launch[S, A, W_FILL32](zf, 1)
            cv.p1 = _bp(rt.at(o_vy))
            cv.p2 = _bp(rt.at(o_cls))
            cv.p3 = _bp(rt.at(o_flag))
            cv.i6 = k
            rt.launch[S, A, W_LABEL_CODE](cv, NV, NV * k)
            if _read_flag[DEV](rt, o_flag):
                raise Error("ValueError: validation_data's y has a label the training y does not have")
        else:
            cv.p1 = _bp(rt.at(o_vy))
            rt.launch[S, A, W_CAST_IN](cv, NV * O)
        if has_len:
            rt.put(o_vlen, Int(data.vlens.unsafe_ptr()), NV * 4)
    # the initial parameters: the caller's (resume, load_state_dict), else the float32 path's words
    # (model_init_params) widened or rounded once
    if cfg.given_params:
        rt.put(o_p, Int(st.params.unsafe_ptr()), NP * ES)
    else:
        _init_params[S, A, DEV](rt, plan, cfg.seed, o_p32)
        var wa = WArgs()
        wa.p0 = _bp(rt.at(o_p32))
        wa.p1 = _bp(rt.at(o_p))
        rt.launch[S, A, W_WIDEN32](wa, NP)
    var za = WArgs()
    za.p0 = _bp(rt.at(o_g))
    za.f0 = wide_word[A](0.0)
    rt.launch[S, A, W_FILL](za, NP)
    if cfg.given_moments:
        rt.put(o_m, Int(st.moment.unsafe_ptr()), NP * ES)
        rt.put(o_v, Int(st.variance.unsafe_ptr()), NP * ES)
        if len(st.third) == NP * ES:
            rt.put(o_w, Int(st.third.unsafe_ptr()), NP * ES)
        else:
            za.p0 = _bp(rt.at(o_w))
            rt.launch[S, A, W_FILL](za, NP)
    else:
        za.p0 = _bp(rt.at(o_m))
        rt.launch[S, A, W_FILL](za, NP)
        za.p0 = _bp(rt.at(o_w))
        rt.launch[S, A, W_FILL](za, NP)
        var zv = WArgs()
        zv.p0 = _bp(rt.at(o_v))
        # adagrad's state_sum starts at initial_accumulator_value (compile's f2)
        zv.f0 = wide_word[A](cfg.f2 if cfg.opt == 4 else 0.0)
        rt.launch[S, A, W_FILL](zv, NP)
    var runs = _runs(plan, cfg)
    var nbatch = (N + bs - 1) // bs
    var per_epoch = (nbatch + cfg.accum - 1) // cfg.accum
    # the per-step schedules' rates, once a fit (one table a run's base rate; binary64, lane audit-wide)
    var tables = List[List[Float64]]()
    if nn_sched_per_step(cfg.sched):
        for j in range(len(runs)):  # driver-loop: over runs (once a fit)
            tables.append(_step_lrs64(cfg.sched, runs[j].lr, cfg.sched_args, cfg.start_step + 1,
                                      cfg.epochs * per_epoch))
    # the epoch's rate of each run, once an epoch (lane audit-wide: it was recomputed every batch and run)
    var elrs = List[Float64](length=len(runs), fill=0.0)
    var mus = List[Float64](length=len(runs), fill=cfg.mu_prod)
    # the monitored loss's finite range is the accumulator's (lane wide-left): a float64 model's loss above float32's
    # largest value is finite and monitored; float16 accumulates in float32 and keeps float32's range
    var monitor = EpochMonitor(cfg.tol, cfg.patience)
    comptime if A == DType.float64 or A == W64:
        monitor = EpochMonitor.float64(cfg.tol, cfg.patience)
    var step = cfg.start_step
    var best = Float64(0)
    var have_best = False
    st.curve.clear()
    st.val_curve.clear()
    st.best_epoch = -1
    var run_epochs = 0
    for ep in range(cfg.epochs):  # driver-loop: over epochs
        var e = cfg.start_epoch + ep
        if len(tables) == 0:
            for j in range(len(runs)):  # driver-loop: over the optimizer's runs (model structure), once an epoch
                elrs[j] = _base_epoch_lr(cfg, runs[j].lr, e)
        if cfg.shuffle:
            var pa = WArgs()
            pa.p0 = _bp(rt.at(o_perm))
            var key = mlp_epoch_key(cfg.seed, e)
            var bits = 1
            while (1 << bits) < N:  # small-loop(at most 24: the row count's bits)
                bits += 1
            pa.i0 = N
            pa.i1 = (bits + 1) // 2
            pa.i2 = Int(key & UInt64(0xFFFF))
            pa.i3 = Int((key >> 16) & UInt64(0xFFFF))
            pa.i4 = Int((key >> 32) & UInt64(0xFFFF))
            pa.i5 = Int((key >> 48) & UInt64(0xFFFF))
            rt.launch[S, A, W_PERM](pa, N, 24 * N)
        var fa = WArgs()
        fa.p0 = _bp(rt.at(o_acc))
        fa.f0 = wide_word[A](0.0)
        rt.launch[S, A, W_FILL_A](fa, 2)
        var pos = 0
        var bi = 0
        while pos < N:  # driver-loop: over the epoch's batches
            var B = min(bs, N - pos)
            # without shuffling a batch is the rows where they lie, as a step call reads them (`_step`)
            var xb = rt.at(o_x) + pos * D * XE
            var yb = rt.at(o_y) + (pos * 4 if labels else pos * O * ES)
            var lens = rt.at(o_len) + pos * 4 if has_len else 0
            if cfg.shuffle:
                xb = rt.at(o_xb)
                yb = rt.at(o_yb)
                var ga = WArgs()
                ga.p0 = _bp(rt.at(o_x))
                ga.p1 = _bp(rt.at(o_perm))
                ga.p2 = _bp(xb)
                ga.i0 = D
                ga.i1 = pos
                if plan.ids:
                    rt.launch[S, A, W_GATHER32](ga, B * D)
                else:
                    rt.launch[S, A, W_GATHER](ga, B * D)
                var gy = WArgs()
                gy.p0 = _bp(rt.at(o_y))
                gy.p1 = _bp(rt.at(o_perm))
                gy.p2 = _bp(yb)
                gy.i1 = pos
                if labels:
                    rt.launch[S, A, W_GATHER_I32](gy, B)
                else:
                    gy.i0 = O
                    rt.launch[S, A, W_GATHER](gy, B * O)
                if has_len:
                    var gl = WArgs()
                    gl.p0 = _bp(rt.at(o_len))
                    gl.p1 = _bp(rt.at(o_perm))
                    gl.p2 = _bp(rt.at(o_lb))
                    gl.i1 = pos
                    rt.launch[S, A, W_GATHER_I32](gl, B)
                    lens = rt.at(o_lb)
            _forward[S, A, DEV](rt, plan, lay, B, xb, o_p, cfg.seed, step, True, lens)
            var zg = WArgs()
            zg.p0 = _bp(rt.at(lay.grad_lo))
            zg.f0 = wide_word[A](0.0)
            rt.launch[S, A, W_FILL](zg, (lay.grad_hi - lay.grad_lo) // ES)
            var last = plan.n - 1
            var ls = _loss_launch[S, A, DEV](rt, cfg, B, O, rt.at(lay.act[last]), yb, rt.at(o_rows),
                                             rt.at(lay.grad[last]), rt.at(o_blocks), weights)
            _fold_total[S, A, DEV](rt, B, rt.at(o_rows), rt.at(o_blocks), rt.at(o_acc), ls[0], ls[1])
            _backward[S, A, DEV](rt, plan, lay, B, xb, o_p, o_g, cfg.seed, step, lens)
            pos += B
            # accumulation: the group's last batch (every k-th, and the epoch's last) steps with the group's mean
            var gp = rt.at(o_g)
            if cfg.accum > 1:
                var in_group = bi % cfg.accum
                var ac = WArgs()
                ac.p0 = _bp(rt.at(o_g))
                ac.p1 = _bp(rt.at(o_acc_g))
                ac.i0 = 1 if in_group == 0 else 0
                rt.launch[S, A, W_ACC_GRAD](ac, NP)
                bi += 1
                if in_group + 1 < cfg.accum and pos < N:
                    continue
                if in_group > 0:
                    var sc = WArgs()
                    sc.p0 = _bp(rt.at(o_acc_g))
                    sc.f0 = wide_word[A](1.0 / Float64(in_group + 1))
                    rt.launch[S, A, W_SCALE](sc, NP)
                gp = rt.at(o_acc_g)
            else:
                bi += 1
            if clips:
                _clip_launch[S, A, DEV](rt, plan, gp, o_sq, o_coef, o_ctab, cfg.clip_norm)
            if cfg.clip_value > 0.0:
                var cv = WArgs()
                cv.p0 = _bp(gp)
                cv.i0 = 1
                cv.f1 = wide_word[A](cfg.clip_value)
                rt.launch[S, A, W_SCALE](cv, NP)
            step += 1
            var local = step - cfg.start_step - 1
            for j in range(len(runs)):  # driver-loop: over the optimizer's runs (model structure)
                var lr = tables[j][local] if len(tables) > 0 else elrs[j]
                var mu = mus[j]
                _opt_launch[S, A, DEV](rt, cfg, runs[j], lr, step, mu, o_p, gp, o_m, o_v, o_w)
                mus[j] = mu
        # the epoch's curve word: one read an epoch (the float32 path's)
        st.curve.append(_read_word[S, A, DEV](rt, o_acc) / Float64(N))
        run_epochs += 1
        var monitored = st.curve[len(st.curve) - 1]
        if data.has_val:
            var vl = _val_loss[S, A, DEV](rt, plan, cfg, lay_v, NV, vchunk, o_vx, o_vy, o_vlen if has_len else -1,
                                          o_p, o_vg, o_vrows, o_vblocks, o_vacc, XE, labels, weights)
            st.val_curve.append(vl)
            monitored = vl
            if cfg.restore_best and (not have_best or vl < best):
                best = vl
                have_best = True
                st.best_epoch = e
                var cp = WArgs()
                cp.p0 = _bp(rt.at(o_p))
                cp.p1 = _bp(rt.at(o_best))
                rt.launch[S, A, W_COPY](cp, NP)
        if cfg.patience > 0:
            _ = monitor.observe(monitored, e + 1)
            if monitor.stop():
                break
    if cfg.restore_best and have_best:
        var cb = WArgs()
        cb.p0 = _bp(rt.at(o_best))
        cb.p1 = _bp(rt.at(o_p))
        rt.launch[S, A, W_COPY](cb, NP)
    st.params = List[UInt8](length=NP * ES, fill=0)
    st.moment = List[UInt8](length=NP * ES, fill=0)
    st.variance = List[UInt8](length=NP * ES, fill=0)
    st.third = List[UInt8](length=NP * ES, fill=0)
    rt.get_queued(Int(st.params.unsafe_ptr()), o_p, NP * ES)
    rt.get_queued(Int(st.moment.unsafe_ptr()), o_m, NP * ES)
    rt.get_queued(Int(st.variance.unsafe_ptr()), o_v, NP * ES)
    rt.get_queued(Int(st.third.unsafe_ptr()), o_w, NP * ES)
    rt.wait()
    st.steps = step
    st.epochs_run = run_epochs
    st.mu_prod = mus[0] if len(mus) > 0 else cfg.mu_prod
    _ = data.lens.unsafe_ptr()
    _ = data.vlens.unsafe_ptr()
    _ = rt^
    return k


def _init_params[S: DType, A: DType, DEV: Bool](mut rt: WideRun[DEV], plan: WidePlan, seed: UInt64, o_p32: Int) raises:
    """The float32 path's initial words (autograd/model.mojo model_init_params) into the float32 scratch: Linear's
    and the convolutions' PyTorch bound 1 / sqrt(fan_in) (`model_fan_in_bound`; lane w640, S5: was Glorot's),
    layer_norm's constants, and every block layer's per-tensor bound, normal draw or constant (block_param_sizes /
    block_init_bounds; BLOCK_INIT_NORMAL an N(0, 1) draw, another negative bound -v fills v - 1)."""
    ref spec = plan.spec
    for i in range(plan.n):  # driver-loop: over layers
        var kd = plan.kinds[i]
        var off = plan.off[i]
        if off < 0:
            continue
        if kd == LAYER_LINEAR:
            var fi = plan.in_w[i]
            var fo = plan.out_w[i]
            _init_uniform32[S, A, DEV](rt, o_p32, off, fi * fo + (fo if plan.bias[i] == 1 else 0), seed,
                                       model_fan_in_bound(fi))
        elif kd == LAYER_LAYER_NORM:
            var w = plan.in_w[i]
            _fill32[S, A, DEV](rt, o_p32, off, w, Float32(1))
            if not ln_bare(spec, i):
                _fill32[S, A, DEV](rt, o_p32, off + w, w, Float32(0))
        elif kd == LAYER_CONV2D or kd == LAYER_CONV1D:
            var c = _conv(spec, i)
            var cg = c.C // c.G
            _init_uniform32[S, A, DEV](rt, o_p32, off, c.O * cg * c.kk() + (c.O if c.bias else 0), seed,
                                       model_fan_in_bound(cg * c.kk()))
        else:
            var sizes = block_param_sizes(kd, spec.xargs, i, spec.in_shape[i])
            var bounds = block_init_bounds(kd, spec.xargs, i, spec.in_shape[i])
            var o = off
            for j in range(len(sizes)):  # small-loop(at most four parameter tensors of the layer)
                if bounds[j] == BLOCK_INIT_NORMAL:
                    _init_normal32[S, A, DEV](rt, o_p32, o, sizes[j], seed, Float32(1))
                elif bounds[j] == NN_INIT_NORMAL_BY_SIZE:
                    _init_normal32[S, A, DEV](rt, o_p32, o, sizes[j], seed, model_fan_in_bound(sizes[j]))
                elif bounds[j] < Float32(0):
                    _fill32[S, A, DEV](rt, o_p32, o, sizes[j], -bounds[j] - Float32(1))
                else:
                    _init_uniform32[S, A, DEV](rt, o_p32, o, sizes[j], seed, bounds[j])
                o += sizes[j]


def _init_uniform32[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], o_p32: Int, first: Int, n: Int, seed: UInt64, bound: Float32,
) raises:
    var a = WArgs()
    a.p0 = _bp(rt.at(o_p32) + first * 4)
    a.i0 = first
    a.i1 = Int(seed & UInt64(0xFFFF))
    a.i2 = Int((seed >> 16) & UInt64(0xFFFF))
    a.i3 = Int((seed >> 32) & UInt64(0xFFFF))
    a.i4 = Int((seed >> 48) & UInt64(0xFFFF))
    a.i5 = Int(bitcast[DType.uint32](bound))
    rt.launch[S, A, W_INIT32](a, n)


def _init_normal32[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], o_p32: Int, first: Int, n: Int, seed: UInt64, std: Float32,
) raises:
    """n seeded N(0, std^2) float32 draws at parameter positions first .. (W_INIT_NORMAL32; lane w640, S5)."""
    var a = WArgs()
    a.p0 = _bp(rt.at(o_p32) + first * 4)
    a.i0 = first
    a.i1 = Int(seed & UInt64(0xFFFF))
    a.i2 = Int((seed >> 16) & UInt64(0xFFFF))
    a.i3 = Int((seed >> 32) & UInt64(0xFFFF))
    a.i4 = Int((seed >> 48) & UInt64(0xFFFF))
    a.i5 = Int(bitcast[DType.uint32](std))
    rt.launch[S, A, W_INIT_NORMAL32](a, n)


def _fill32[S: DType, A: DType, DEV: Bool](mut rt: WideRun[DEV], o_p32: Int, first: Int, n: Int, v: Float32) raises:
    var a = WArgs()
    a.p0 = _bp(rt.at(o_p32) + first * 4)
    a.i0 = Int(bitcast[DType.uint32](v))
    rt.launch[S, A, W_FILL32](a, n)


def _val_loss[S: DType, A: DType, DEV: Bool](
    mut rt: WideRun[DEV], plan: WidePlan, cfg: WideConfig, lay: _Lay, NV: Int, chunk: Int, o_vx: Int, o_vy: Int,
    o_vlen: Int, o_p: Int, o_vg: Int, o_vrows: Int, o_vblocks: Int, o_vacc: Int, XE: Int, labels: Bool, weights: Int,
) raises -> Float64:
    """The validation loss after an epoch: the eval forward over the validation rows in chunks, each chunk's loss
    rows folded and weighted as the training curve's (its rows for a mean), one host read."""
    comptime ES = size_of[Scalar[S]]()
    var O = plan.O
    var D = plan.D
    var fa = WArgs()
    fa.p0 = _bp(rt.at(o_vacc))
    fa.f0 = wide_word[A](0.0)
    rt.launch[S, A, W_FILL_A](fa, 2)
    var pos = 0
    while pos < NV:  # driver-loop: over the validation chunks
        var B = min(chunk, NV - pos)
        var xa = rt.at(o_vx) + pos * D * XE
        var lens = rt.at(o_vlen) + pos * 4 if o_vlen >= 0 else 0
        _forward[S, A, DEV](rt, plan, lay, B, xa, o_p, cfg.seed, 0, False, lens)
        var out = _addr(rt, lay.act[plan.n - 1], xa)
        var ya = rt.at(o_vy) + (pos * 4 if labels else pos * O * ES)
        var ls = _loss_launch[S, A, DEV](rt, cfg, B, O, out, ya, rt.at(o_vrows), rt.at(o_vg), rt.at(o_vblocks), weights)
        _fold_total[S, A, DEV](rt, B, rt.at(o_vrows), rt.at(o_vblocks), rt.at(o_vacc), ls[0], ls[1])
        pos += B
    return _read_word[S, A, DEV](rt, o_vacc) / Float64(NV)


def seq_wide_fit(dtype: Int, plan: WidePlan, cfg: WideConfig, data: WideData, mut st: WideState) raises -> Int:
    """A wide model's fit on the library's column; returns the class count (0: dense targets). `st` carries the
    starting buffers in (resume, load_state_dict) and the fitted ones out."""
    if dtype == WIDE_F64:
        # lane w524: the Apple GPU's float64 is the W64 words (module note), every other column the hardware double
        comptime if TARGET_COLUMN == COLUMN_APPLE:
            return _fit[W64, W64](plan, cfg, data, st)
        else:
            return _fit[DType.float64, DType.float64](plan, cfg, data, st)
    return _fit[DType.float16, DType.float32](plan, cfg, data, st)


# ---------------------------------------------------------------- lane seq-dtypes2: the training steps

#: the parts of a wide step call (sequence/sequential_member.mojo's STEP_PART_* meanings, and forward)
comptime WIDE_PART_STEP = 0     # train_step / train_steps: forward, loss, backward, clip, one optimizer step a batch
comptime WIDE_PART_GRADS = 1    # loss_and_grads: forward, loss, backward; the gradient out, no step
comptime WIDE_PART_APPLY = 2    # apply_gradients: the caller's gradient, one optimizer step
comptime WIDE_PART_EVAL = 3     # evaluate: the eval forward and the loss
comptime WIDE_PART_FORWARD = 4  # forward: the training-mode output (dropout at the held step), nothing written
comptime WIDE_PART_GRADS_X = 5  # lane w914: WIDE_PART_GRADS, and the inputs' gradient after the parameters' in grads_out


def _step[S: DType, A: DType](
    plan: WidePlan, cfg: WideConfig, part: Int, X: CastIn, Y: CastIn, lens: List[Int32], nsteps: Int, batch: Int,
    mut st: WideState, grads_in: Int, mut grads_out: List[UInt8], mut losses: List[Float64], out_addr: Int,
    sess: Int = 0,
) raises:
    """One wide step call (the parts above) on the column. Targets: class indices (the float32 step's rule:
    cross_entropy / nll in [0, outputs), bce_with_logits 0 or 1) or dense values. cfg.start_epoch is the held epoch
    (the schedule's), cfg.start_step the optimizer steps taken (the bias corrections', the dropout masks').
    lane audit-wide: `sess` is the model's training session's arena (module note of the session store; 0: none). With
    a session the parameters and the optimizer buffers are its ranges, read and written in place (cfg.given_params /
    given_moments then mean "already there": nothing is uploaded, and nothing but the losses and a requested gradient
    is read back); without one the call uploads st's buffers and reads back what it changed, as before. The
    optimizer buffers are set up only for the parts that step (train_step / train_steps / apply_gradients) and for a
    session's first call."""
    comptime DEV = TARGET_COLUMN != COLUMN_CPU
    comptime ES = size_of[Scalar[S]]()
    comptime EA = size_of[Scalar[A]]()
    var D = plan.D
    var O = plan.O
    var NP = plan.NP
    var XE = 4 if plan.ids else ES
    var n = X.rows if part != WIDE_PART_APPLY else 0
    var has_len = len(lens) > 0
    var stepping = part == WIDE_PART_STEP or part == WIDE_PART_APPLY
    var size = 0
    var o_x = _take(size, n * D * XE)
    var o_y = _take(size, n * 4 if cfg.codes else n * O * ES)
    var o_xraw = -1
    var o_yraw = -1
    comptime if DEV:
        if n > 0:
            o_xraw = _take(size, X.nbytes())
            if part != WIDE_PART_FORWARD:
                o_yraw = _take(size, Y.nbytes())
    var o_flag = _take(size, 64)
    var o_len = _take(size, n * 4 if has_len else 0)
    var held = NP * ES if sess == 0 else 0
    var o_p = _take(size, held)
    var o_g = _take(size, NP * ES)
    var o_m = _take(size, held if stepping else 0)
    var o_v = _take(size, held if stepping else 0)
    var o_w = _take(size, held if stepping else 0)
    var o_p32 = _take(size, NP * 4 if not cfg.given_params else 0)
    var clips = stepping and cfg.clip_norm > 0.0
    _clip_planned(plan, clips)
    var o_sq = _take(size, plan.clip.leaves * EA if clips else 0)
    var o_coef = _take(size, CLIP_CELL_WORDS * EA if clips else 0)
    var o_ctab = _take(size, 4 * len(plan.clip_words) if clips and sess == 0 else 0)
    var bmax = max(batch, 1)
    var o_rows = _take(size, bmax * EA)
    var o_blocks = _take(size, ((bmax + _FOLD_ROWS - 1) // _FOLD_ROWS) * EA)
    var o_acc = _take(size, 4 * EA * max(nsteps, 1))
    var o_eg = _take(size, bmax * O * ES if part == WIDE_PART_EVAL else 0)
    var o_lw = _loss_room(size, cfg, O, ES, EA) if part != WIDE_PART_APPLY and part != WIDE_PART_FORWARD else -1
    var lay = _Lay()
    _layout(lay, size, plan, bmax, part != WIDE_PART_EVAL, ES, EA, part == WIDE_PART_GRADS_X)
    # the scratch is the session's (sized once, grown for a larger call; lane wide-left), else this call's own
    var rt = WideRun[DEV](size, sess)
    var weights = _loss_weights_up[S, DEV](rt, cfg, o_lw)
    if n > 0:
        _cast_x[S, A, DEV](rt, plan, X, o_xraw, o_x, o_flag)
        if has_len:
            rt.put(o_len, Int(lens.unsafe_ptr()), n * 4)
        if part != WIDE_PART_FORWARD:
            var ys = Y.start()
            comptime if DEV:
                rt.put(o_yraw, Y.start(), Y.nbytes())
                ys = rt.at(o_yraw)
            var cy = WArgs()
            _cast_args(cy, Y, ys)
            cy.p1 = _bp(rt.at(o_y))
            if cfg.codes:
                var z = WArgs()
                z.p0 = _bp(rt.at(o_flag))
                rt.launch[S, A, W_FILL32](z, 1)
                cy.p2 = _bp(rt.at(o_flag))
                var classes = 2 if cfg.loss == WIDE_LOSS_BCE_LOGITS else O
                cy.i6 = classes
                rt.launch[S, A, W_CAST_IDS](cy, n)
                if _read_flag[DEV](rt, o_flag):
                    raise Error("ValueError: y must hold class indices in [0, " + String(classes) + ")")
            else:
                rt.launch[S, A, W_CAST_IN](cy, n * O)
    if sess != 0:
        # the session's ranges, addressed as offsets from this call's run (rt.at(o) is the absolute address)
        var span = (NP * ES + 63) // 64 * 64
        o_p = sess - rt.base
        o_m = o_p + span
        o_v = o_p + 2 * span
        o_w = o_p + 3 * span
        o_ctab = o_p + 4 * span  # the clip's table, uploaded when the session was opened
    elif clips:
        rt.put(o_ctab, Int(plan.clip_words.unsafe_ptr()), 4 * len(plan.clip_words))
    if not cfg.given_params:
        _init_params[S, A, DEV](rt, plan, cfg.seed, o_p32)
        var wa = WArgs()
        wa.p0 = _bp(rt.at(o_p32))
        wa.p1 = _bp(rt.at(o_p))
        rt.launch[S, A, W_WIDEN32](wa, NP)
    elif sess == 0:
        rt.put(o_p, Int(st.params.unsafe_ptr()), NP * ES)
    var za = WArgs()
    za.p0 = _bp(rt.at(o_g))
    za.f0 = wide_word[A](0.0)
    rt.launch[S, A, W_FILL](za, NP)
    if stepping or sess != 0:
        if cfg.given_moments:
            if sess == 0:
                rt.put(o_m, Int(st.moment.unsafe_ptr()), NP * ES)
                rt.put(o_v, Int(st.variance.unsafe_ptr()), NP * ES)
                if len(st.third) == NP * ES:
                    rt.put(o_w, Int(st.third.unsafe_ptr()), NP * ES)
                else:
                    za.p0 = _bp(rt.at(o_w))
                    rt.launch[S, A, W_FILL](za, NP)
        elif part != WIDE_PART_EVAL and part != WIDE_PART_FORWARD:
            # a fresh optimizer state (the parts that step, and a session's first loss_and_grads); evaluate and forward
            # never touch a session's buffers
            za.p0 = _bp(rt.at(o_m))
            rt.launch[S, A, W_FILL](za, NP)
            za.p0 = _bp(rt.at(o_w))
            rt.launch[S, A, W_FILL](za, NP)
            var zv = WArgs()
            zv.p0 = _bp(rt.at(o_v))
            zv.f0 = wide_word[A](cfg.f2 if cfg.opt == 4 else 0.0)
            rt.launch[S, A, W_FILL](zv, NP)
    var runs = _runs(plan, cfg)
    var mus = List[Float64](length=len(runs), fill=cfg.mu_prod)
    var step = cfg.start_step
    # the rates, once a call (binary64, lane audit-wide): a per-step schedule's table, else the held epoch's rate
    var tables = List[List[Float64]]()
    var elrs = List[Float64](length=len(runs), fill=0.0)
    if stepping:
        for j in range(len(runs)):  # driver-loop: over runs (once a call)
            if nn_sched_per_step(cfg.sched):
                tables.append(_step_lrs64(cfg.sched, runs[j].lr, cfg.sched_args, step + 1, max(nsteps, 1)))
            else:
                elrs[j] = _base_epoch_lr(cfg, runs[j].lr, cfg.start_epoch)
    losses.clear()
    var count = nsteps if part == WIDE_PART_STEP else 1
    # (lane w927: once a call, so a batch of train_steps tests one word where it compared with WIDE_PART_GRADS)
    var grads_only = part == WIDE_PART_GRADS or part == WIDE_PART_GRADS_X
    for s in range(count):  # driver-loop: over the call's batches (train_steps' steps)
        var gp = rt.at(o_g)
        if part == WIDE_PART_APPLY:
            rt.put(o_g, grads_in, NP * ES)
        else:
            var B = batch
            var x0 = rt.at(o_x) + s * B * D * XE
            var ln = rt.at(o_len) + s * B * 4 if has_len else 0
            var train = part != WIDE_PART_EVAL
            _forward[S, A, DEV](rt, plan, lay, B, x0, o_p, cfg.seed, step, train, ln)
            var last = plan.n - 1
            var outp = _addr(rt, lay.act[last], x0)
            if part == WIDE_PART_FORWARD:
                # lane w716a: a model whose layers only pass their input on (Flatten, Identity; -1) answers the input, as
                # torch does (it was refused)
                rt.get(out_addr, lay.act[last] if lay.act[last] >= 0 else o_x, B * O * ES)
                break
            var ya = rt.at(o_y) + (s * B * 4 if cfg.codes else s * B * O * ES)
            var gl = rt.at(lay.grad[last]) if train else rt.at(lay.grad_lo)
            if train:
                var zg = WArgs()
                zg.p0 = _bp(rt.at(lay.grad_lo))
                zg.f0 = wide_word[A](0.0)
                rt.launch[S, A, W_FILL](zg, (lay.grad_hi - lay.grad_lo) // ES)
            else:
                gl = rt.at(o_eg)  # the eval loss's gradient words land in a scratch nobody reads
            var fa = WArgs()
            fa.p0 = _bp(rt.at(o_acc) + 4 * EA * s)
            fa.f0 = wide_word[A](0.0)
            rt.launch[S, A, W_FILL_A](fa, 2)
            var ls = _loss_launch[S, A, DEV](rt, cfg, B, O, outp, ya, rt.at(o_rows), gl, rt.at(o_blocks), weights)
            # the batch's loss: the reduction's value (the curve factor 1: the word is the loss itself)
            _fold_total[S, A, DEV](rt, B, rt.at(o_rows), rt.at(o_blocks), rt.at(o_acc) + 4 * EA * s, ls[0], 1.0)
            if part == WIDE_PART_EVAL:
                continue
            _backward[S, A, DEV](rt, plan, lay, B, x0, o_p, o_g, cfg.seed, step, ln)
            if grads_only:
                continue
        if clips:
            _clip_launch[S, A, DEV](rt, plan, gp, o_sq, o_coef, o_ctab, cfg.clip_norm)
        if cfg.clip_value > 0.0:
            var cv = WArgs()
            cv.p0 = _bp(gp)
            cv.i0 = 1
            cv.f1 = wide_word[A](cfg.clip_value)
            rt.launch[S, A, W_SCALE](cv, NP)
        step += 1
        for j in range(len(runs)):  # driver-loop: over the optimizer's runs (model structure)
            var lr = tables[j][step - cfg.start_step - 1] if len(tables) > 0 else elrs[j]
            var mu = mus[j]
            _opt_launch[S, A, DEV](rt, cfg, runs[j], lr, step, mu, o_p, gp, o_m, o_v, o_w)
            mus[j] = mu
    if part != WIDE_PART_APPLY and part != WIDE_PART_FORWARD:
        # the call's loss words in one read (lane audit-wide: one read and one wait a batch before)
        var words = List[Float64](length=(4 * EA * count + 7) // 8, fill=0.0)
        rt.get(Int(words.unsafe_ptr()), o_acc, 4 * EA * count)
        var wp = Int(words.unsafe_ptr())
        for s in range(count):  # driver-loop: over the call's batches (one loss word each, host words)
            comptime if A == DType.float64 or A == W64:
                losses.append(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=wp)[unsafe_offset=4 * s + 1])
            else:
                losses.append(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=wp)[unsafe_offset=4 * s + 1]))
        _ = words.unsafe_ptr()
    if part == WIDE_PART_GRADS:
        grads_out = List[UInt8](length=NP * ES, fill=0)
        rt.get(Int(grads_out.unsafe_ptr()), o_g, NP * ES)
    elif part == WIDE_PART_GRADS_X:  # lane w914: the inputs' gradient after the parameters'
        grads_out = List[UInt8](length=(NP + batch * D) * ES, fill=0)
        rt.get_queued(Int(grads_out.unsafe_ptr()), o_g, NP * ES)
        rt.get_queued(Int(grads_out.unsafe_ptr()) + NP * ES, lay.grad_x, batch * D * ES)
        rt.wait()
    if stepping:
        if sess == 0:
            st.params = List[UInt8](length=NP * ES, fill=0)
            st.moment = List[UInt8](length=NP * ES, fill=0)
            st.variance = List[UInt8](length=NP * ES, fill=0)
            st.third = List[UInt8](length=NP * ES, fill=0)
            rt.get_queued(Int(st.params.unsafe_ptr()), o_p, NP * ES)
            rt.get_queued(Int(st.moment.unsafe_ptr()), o_m, NP * ES)
            rt.get_queued(Int(st.variance.unsafe_ptr()), o_v, NP * ES)
            rt.get_queued(Int(st.third.unsafe_ptr()), o_w, NP * ES)
            rt.wait()
        st.steps = step
        st.mu_prod = mus[0] if len(mus) > 0 else cfg.mu_prod
    comptime if DEV:
        if sess != 0 and rt.lent == 0:
            # lane audit-wide: nothing read the session's last writes back (apply_gradients reads nothing): the
            # call's launches finish before its own arena goes and before the session can be settled or freed (a
            # run on the session's lent scratch waits in its __del__ before giving it back: one wait either way)
            rt.ctx.value().synchronize()
    _ = lens.unsafe_ptr()
    _ = rt^


def seq_wide_step(
    dtype: Int, plan: WidePlan, cfg: WideConfig, part: Int, X: CastIn, Y: CastIn, lens: List[Int32], nsteps: Int,
    batch: Int, mut st: WideState, grads_in: Int, mut grads_out: List[UInt8], mut losses: List[Float64],
    out_addr: Int, sess: Int = 0,
) raises:
    """A wide model's step call (WIDE_PART_*) on the library's column; `sess` its training session's arena (0: none;
    lane audit-wide, the module note of the session store)."""
    if dtype == WIDE_F64:
        comptime if TARGET_COLUMN == COLUMN_APPLE:
            _step[W64, W64](plan, cfg, part, X, Y, lens, nsteps, batch, st, grads_in, grads_out, losses, out_addr,
                            sess)
        else:
            _step[DType.float64, DType.float64](plan, cfg, part, X, Y, lens, nsteps, batch, st, grads_in, grads_out,
                                                losses, out_addr, sess)
        return
    _step[DType.float16, DType.float32](plan, cfg, part, X, Y, lens, nsteps, batch, st, grads_in, grads_out, losses,
                                        out_addr, sess)


# ---------------------------------------------------------------- predict

#: predict's transforms: the raw outputs, the class probabilities (softmax over the outputs), the two class
#: probabilities [1 - p, p] of one logit (p its sigmoid; lane w703e), the class labels: the float32 path's codes
#: (autograd/model.mojo OUT_RAW, OUT_SOFTMAX, OUT_PROBA2, OUT_ARGMAX)
comptime WIDE_OUT_RAW = 0
comptime WIDE_OUT_PROBA = 1
comptime WIDE_OUT_PROBA2 = 3
comptime WIDE_OUT_LABELS = 4
comptime _PREDICT_CHUNK = 4096


def _predict[S: DType, A: DType](
    plan: WidePlan, params: List[UInt8], X: CastIn, transform: Int, classes: List[UInt8], class_item: Int,
    dst_addr: Int, lens: List[Int32], sess: Int = 0,
) raises:
    """lane audit-wide: `sess` the model's training session's arena (0: none): its parameter range is read in place
    (a held session's words are the model's; nothing is uploaded), else `params` is uploaded."""
    comptime DEV = TARGET_COLUMN != COLUMN_CPU
    comptime ES = size_of[Scalar[S]]()
    comptime EA = size_of[Scalar[A]]()
    var N = X.rows
    var D = plan.D
    var O = plan.O
    var NP = plan.NP
    var XE = 4 if plan.ids else ES
    var chunk = N if plan.together else min(N, _PREDICT_CHUNK)
    var size = 0
    var o_x = _take(size, N * D * XE)
    var o_xraw = -1
    comptime if DEV:
        o_xraw = _take(size, X.nbytes())
    var o_flag = _take(size, 64)
    var o_len = _take(size, N * 4 if len(lens) > 0 else 0)
    var o_p = _take(size, NP * ES if sess == 0 else 0)
    var labels = transform == WIDE_OUT_LABELS
    if transform == WIDE_OUT_PROBA2 and O != 1:
        raise Error("model predict: binary probabilities and labels need a model with one output")
    var OW = 2 if transform == WIDE_OUT_PROBA2 else O  # the values written a row
    var o_out = _take(size, N * 4 if labels else N * OW * ES)
    var o_cls = _take(size, len(classes))
    var o_lab = _take(size, N * class_item if labels else 0)
    var lay = _Lay()
    _layout(lay, size, plan, chunk, False, ES, EA)
    # the scratch is the session's (sized once, grown for a larger call; lane wide-left), else this call's own
    var rt = WideRun[DEV](size, sess)
    _cast_x[S, A, DEV](rt, plan, X, o_xraw, o_x, o_flag)
    if sess != 0:
        o_p = sess - rt.base  # the session's parameter range, addressed from this call's run
    else:
        rt.put(o_p, Int(params.unsafe_ptr()), NP * ES)
    if len(lens) > 0:
        rt.put(o_len, Int(lens.unsafe_ptr()), N * 4)
    if labels:
        rt.put(o_cls, Int(classes.unsafe_ptr()), len(classes))
    var last = plan.n - 1
    var pos = 0
    while pos < N:  # driver-loop: over row chunks
        var B = min(chunk, N - pos)
        var xa = rt.at(o_x) + pos * D * XE
        _forward[S, A, DEV](rt, plan, lay, B, xa, o_p, 0, 0, False, rt.at(o_len) + pos * 4 if len(lens) > 0 else 0)
        var a = WArgs()
        a.p0 = _bp(_addr(rt, lay.act[last], xa))
        if transform == WIDE_OUT_RAW:
            a.p1 = _bp(rt.at(o_out) + pos * O * ES)
            rt.launch[S, A, W_COPY](a, B * O)
        elif transform == WIDE_OUT_PROBA:
            a.p1 = _bp(rt.at(o_out) + pos * O * ES)
            a.i0 = O
            rt.launch[S, A, W_SOFTMAX_FWD](a, B, 3 * B * O)
        elif transform == WIDE_OUT_PROBA2:
            a.p1 = _bp(rt.at(o_out) + pos * OW * ES)
            rt.launch[S, A, W_PROBA2](a, B, 4 * B)
        else:
            a.p1 = _bp(rt.at(o_out) + pos * 4)
            a.i0 = O
            rt.launch[S, A, W_ARGMAX](a, B, B * O)
        pos += B
    if labels:
        var la = WArgs()
        la.p0 = _bp(rt.at(o_out))
        la.p1 = _bp(rt.at(o_cls))
        la.p2 = _bp(rt.at(o_lab))
        la.i0 = class_item
        rt.launch[S, A, W_LABELS](la, N)
        if dst_addr < 0:
            rt.leave(dst_addr, o_lab, N, class_item)  # float labels in a hand-off slot (the member refuses the others)
        else:
            rt.get(dst_addr, o_lab, N * class_item)
    elif dst_addr < 0:
        rt.leave(dst_addr, o_out, N * OW)  # a float64 model's hand-off slot (lane w1041; the member refuses the others)
    else:
        rt.get(dst_addr, o_out, N * OW * ES)
    _ = params.unsafe_ptr()
    _ = classes.unsafe_ptr()
    _ = lens.unsafe_ptr()
    _ = rt^


def seq_wide_predict(
    dtype: Int, plan: WidePlan, params: List[UInt8], X: CastIn, transform: Int, classes: List[UInt8],
    class_item: Int, dst_addr: Int, lens: List[Int32], sess: Int = 0,
) raises:
    """A wide model's predict (WIDE_OUT_*) of X into the caller's dst (the model's dtype, or the classes' for labels);
    `lens` the rows' sequence lengths (empty: none); `sess` the model's session arena (0: none; lane audit-wide)."""
    if dtype == WIDE_F64:
        comptime if TARGET_COLUMN == COLUMN_APPLE:
            _predict[W64, W64](plan, params, X, transform, classes, class_item, dst_addr, lens, sess)
        else:
            _predict[DType.float64, DType.float64](plan, params, X, transform, classes, class_item, dst_addr, lens,
                                                   sess)
        return
    _predict[DType.float16, DType.float32](plan, params, X, transform, classes, class_item, dst_addr, lens, sess)


# ---------------------------------------------------------------- conversions between the model dtypes (to())


def seq_wide_convert(src: Int, src_dtype: Int, dst: Int, dst_dtype: Int, n: Int):
    """n values at src (float32, float64 or float16: the member's codes 0, WIDE_F64, WIDE_F16) into dst in
    dst_dtype: PyTorch's Module.to(dtype) of the parameters (one IEEE conversion each, round to nearest even through
    binary64, which is exact for every pair here except float64 -> float16, a single correctly rounded narrowing).
    Host memory both (the member's state); contiguous ranges across the host's workers."""
    var tasks = host_predict_task_count_work(max(1, n), max(1, n))
    var chunk = host_predict_chunk(max(1, n), tasks)
    def task(worker: Int) {imm src, imm src_dtype, imm dst, imm dst_dtype, imm n, imm chunk}:
        for i in range(worker * chunk, min((worker + 1) * chunk, n)):
            var v: Float64
            if src_dtype == WIDE_F64:
                v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i]
            elif src_dtype == WIDE_F16:
                v = Float64(MutPointer[Float16, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])
            else:
                v = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])
            if dst_dtype == WIDE_F64:
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=i] = v
            elif dst_dtype == WIDE_F16:
                MutPointer[Float16, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=i] = Float16(v)
            else:
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=i] = Float32(v)
    host_parallelize(task, tasks)


def seq_wide_gather(dst: Int, src: Int, index: Int, off: Int, size: Int, item: Int):
    """dst[j] = src[index[off + j]] for j < size (item bytes a word; `index` the float32 layout map's words, exact
    integers below 2^24): one tensor of state_dict's PACK in the model's dtype, contiguous ranges across the host's
    workers (lane audit-wide: a serial per-word copy before)."""
    var tasks = host_predict_task_count_work(max(1, size), max(1, size))
    var chunk = host_predict_chunk(max(1, size), tasks)
    def task(worker: Int) {imm dst, imm src, imm index, imm off, imm size, imm item, imm chunk}:
        var ix = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=index)
        for j in range(worker * chunk, min((worker + 1) * chunk, size)):
            unsafe_memcpy(dest=_bp(dst + item * j), src=_bp(src + item * Int(ix[unsafe_offset=off + j])), count=item)
    host_parallelize(task, tasks)


#: load_state_dict's source word kinds (`seq_wide_place`)
comptime WIDE_SRC_F32 = 0
comptime WIDE_SRC_F64 = 1
comptime WIDE_SRC_F16 = 2
comptime WIDE_SRC_BF16 = 3


def seq_wide_place(dst: Int, dst_dtype: Int, src: Int, src_kind: Int, index: Int, off: Int, size: Int):
    """dst[index[off + j]] = src[j] for j < size, each word converted once from its kind (WIDE_SRC_*: exact to
    binary64) into the model's dtype (float64 as it is, float16 one rounding): one tensor of load_state_dict's
    admission, contiguous ranges across the host's workers (lane audit-wide: a serial per-word loop before)."""
    var tasks = host_predict_task_count_work(max(1, size), max(1, size))
    var chunk = host_predict_chunk(max(1, size), tasks)
    def task(worker: Int) {imm dst, imm dst_dtype, imm src, imm src_kind, imm index, imm off, imm size, imm chunk}:
        var ix = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=index)
        for j in range(worker * chunk, min((worker + 1) * chunk, size)):
            var v: Float64
            if src_kind == WIDE_SRC_F64:
                v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=j]
            elif src_kind == WIDE_SRC_F32:
                v = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=j])
            else:
                var bits = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=j]
                if src_kind == WIDE_SRC_F16:
                    v = Float64(bitcast[DType.float16](bits))
                else:
                    v = Float64(bitcast[DType.float32](UInt32(bits) << 16))
            var at = Int(ix[unsafe_offset=off + j])
            if dst_dtype == WIDE_F64:
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=at] = v
            else:
                MutPointer[Float16, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=at] = Float16(v)
    host_parallelize(task, tasks)


def wide_item(dtype: Int) -> Int:
    """The bytes of one value of a model dtype (the member's codes)."""
    if dtype == WIDE_F64:
        return 8
    if dtype == WIDE_F16:
        return 2
    return 4
