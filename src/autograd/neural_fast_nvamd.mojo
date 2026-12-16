# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`fast` on NVIDIA and AMD for the neural families: the identical-only faster routes as the fast default
(lane fast-2-neural, 2026-12-02; Andrew 2026-12-02: no A/B, what is known faster is THE fast path).

The shipped `fast` set of NVIDIA and AMD is the legacy form (`packaging/linux/build_sets.sh`
MOJOLEARN_NUMERIC_MODE=fast -> `bindings/merged_build.sh`: no `-D MOJOLEARN_NUMERIC_IDENTICAL`, so
`GLOBAL_NUMERIC_MODE == NUMERIC_FAST`). Many neural routes that won (or are plumbing that cannot lose: a cache
in place of an allocation per call, one wait in place of two, a device refusal in place of a host walk, dead
work skipped) were written behind `GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL`. In that `fast` set the gate is
False, so the NVIDIA and AMD `fast` binaries ran the OLDER route: slower than `identical` itself.

Each constant below opens ONE such route on the NVIDIA and AMD columns of every `fast` build (`FAST_BUILD`).
Every route was read before it was listed: none needs a symbol that exists only in an identical build, and none
is the companion of a fast-only route the legacy set already takes on NVIDIA/AMD (those stay as they are:
`DIRECT_CONV_NVAMD`, whose fast form is the AFN direct path; `RNN_BIAS_EPI`, `RNN_STEP_GEMM`,
`RNN_BPTT_LSTM_GEMM`, whose fast form has its own split; the training dev-tensor trio, whose bindings register
per set and need a boundary review). Apple keeps its own `afn_*` routes (never opened here) and the host column
has no device route.

The decision lives here, in this fast-only module; each shared file carries only the import and the dispatch
term `or NF_<NAME>` on its existing identical gate, so the identical body of that file is unchanged and every
identical build compiles the same constants as before (every NF_* is False when `FAST_BUILD` is False).

    constant                        opens (gate, file)                                              estimators
    NF_LLAMA_REFUSE_BATCH           IDN_LLAMA_REFUSE_BATCH, transformer/impl/llama/modeling_llama   LM, Transformer, Samba
    NF_LLAMA_REFUSE_WATERMARK       LLAMA_FAST_REFUSE_WATERMARK (A/B rounds 1+3: decode 2-6 %)       LM decode, generation
    NF_ATTN_CACHE_NOWAIT            IDN_ATTN_CACHE_NOWAIT (one wait per layer call less)             every Llama attention
    NF_ATTN_SCAN_CACHE              IDN_ATTN_SCAN_CACHE, fused_attention (scan/flag buffers cached)  fused attention fwd/bwd
    NF_ATTN_BWD_SCAN_REUSE          IDN_ATTN_BWD_SCAN_REUSE (backward reuses the forward's maxima)   LM train step
    NF_ATTN_SCRATCH_CACHE           IDN_ATTN_SCRATCH_CACHE (score / y / dy stashes cached)           fused attention fwd/bwd
    NF_ATTN_ONE_FLAG_WAIT           IDN_ATTN_ONE_FLAG_WAIT (one wait per flag read, not two)         fused attention fwd/bwd
    NF_BWD_ENTRY_ALIAS              IDN_BWD_ENTRY_ALIAS, autograd/kernels/transformer (no d_out copy) LM train step
    NF_OPT_SCRATCH_POOL             IDN_OPT_SCRATCH_POOL, training/estimator                         optimizers in fits
    NF_CE_PIPE_UP                   IDN_CE_PIPE_UP, training/estimator (pipelined CE uploads)        LM loss
    NF_SAMBA_DEV_REFUSE             IDN_SAMBA_DEV_REFUSE, training/samba_ops (device refusal)        Samba
    NF_MAMBA_DEVICE                 _IDN_MAMBA_DEVICE, mamba/impl/modules/afn_defines (arena, no-wait  Mamba-1/2/3 blocks
                                    allocs, device refusal, session stage reuse, conv cell: I09 0.78-0.81)
    NF_MAMBA_GEMM_WS                IDN_MAMBA_GEMM_WS, mamba/impl/modules/idn_gemm_ws (retained ws)   Mamba projections
    NF_M3_ANGLE_CARRY_CACHE         IDN_M3_ANGLE_CARRY_CACHE, autograd/kernels/mamba3 (EXP:1755)      Mamba-3 backward
    NF_M3_BWD_SKIP_DEAD             IDN_M3_BWD_SKIP_DEAD, autograd/kernels/mamba3_prefill (dead work) Mamba-3 backward
    NF_M2_TILE_SWEEP                _M2_TILE_SWEEP, mamba/impl/modules/ssd_minimal (YD rows 8: 0.648) Mamba-2
    NF_M2_RETAIN_GL                 M2_RETAIN_GL, ssd_minimal (0.660)                                Mamba-2
    NF_SSD_OCCUPANCY                IDN_SSD_OCCUPANCY, ssd_minimal (old path 1.50 slower)             Mamba-2
    NF_M1_PERSISTENT_SCAN           IDN_M1_PERSISTENT_SCAN, mamba/impl/ops/selective_scan_interface   Mamba-1
    NF_ONES_CACHE                   ONES_CACHE, x_cnn/device (resident ones operand)                  CNN backward
    NF_BN_FOLD_BLOCK                BN_FOLD_BLOCK, x_cnn/ops (blocked channel folds, not one thread   BatchNorm1d/2d, CNN
                                    per channel)
    NF_BN_GRID_STATS                IDN_BN_GRID_STATS, x_cnn/ops (grid statistics, promoted 2026-10-11) BatchNorm1d/2d, CNN
    NF_DROPOUT2D_CH_MASK            DROPOUT2D_CH_MASK, x_cnn/ops (one draw per channel)               Dropout2d
    NF_AVGPOOL_BWD_TILE             IDN_AVGPOOL_BWD_TILE, x_cnn/ops (one window, not KH x KW)          AvgPool2d backward
    NF_PAD_BWD_BOUNDED              IDN_PAD_BWD_BOUNDED, x_cnn/ops                                    pad backward
    NF_ADAPT_BWD_BOUNDED            IDN_ADAPT_BWD_BOUNDED, x_cnn/ops                                  adaptive pool backward
    NF_SEQ_PIPE_UP                  _SEQ_IDN (pipelined uploads), sequence/exec_device                Sequential, MLP, RNN fits
    NF_SEQ_COOP                     SEQ_COOP_NVAMD, SEQ_AF_COOP, SEQ_LN_COOP, sequence/exec_device    Sequential, LayerNorm,
                                    (cooperative folds in place of one thread per row)               Adafactor
    NF_ROW_COOP                     ROW_COOP, autograd/row_ops (cooperative softmax / CE rows)       Session, Sequential losses
    NF_AG_ELEM_VEC4                 AG_ELEM_VEC4, autograd/fold_kernels (vector-4 elementwise)        Session / ops.*
    NF_AG_TRANSPOSE_TILE            AG_TRANSPOSE_TILE, autograd/fold_kernels (tiled transpose)         Session / ops.*
    NF_EMB_RADIX_SORT               EMB_RADIX_SORT, autograd/kernels/embedding_sort (I11 NV 0.49-0.68) Embedding backward

Lane fast-3-neural (2026-12-02, Andrew: no A/B, what is known faster is THE fast path) adds four more. The first and
the last are new fast-only bodies in their own files; the middle two open identical-set routes like the ones above:
    NF_ATTN_FLASH                   transformer/impl/llama/fused_attention_fast (one-pass online-softmax  Llama attention
                                    forward, no regime scan, no corner flag, no host wait) at the top of  forward (LM,
                                    fused_forward_launch_ran                                            Transformer, Samba)
    NF_M2_CB_LOWER                  IDN_M2_CB_LOWER, autograd/kernels/mamba2_ssd_body (G = C.B only on    Mamba-2 SSD
                                    and below the diagonal: the half L masks to zero is not computed)
    NF_M2_BWD_CELL                  IDN_M2_BWD_CELL (+ _FOLD_TILED), mamba2_ssd_body (conv / dt / A       Mamba-2 backward
                                    backward one thread per cell and row-tile folds, not one thread per
                                    channel or head walking B x T)
    NF_EMB_ATOMIC_BWD               autograd/kernels/embedding_fast (one relaxed f32 atomic scatter-add  Embedding backward
                                    over dY in place of counts / sort / perm / run fold) at the top of   (LM, Samba,
                                    _emb_backward_launch's fold                                         byte LM trainers)

Lane fast-4-neural (2026-12-03, Andrew: "separate fast from identical ... something else identical can't use") adds
one numeric constant, the first here that is not an identical route:
    NF_FAST_EXP                     core/neural_fast_math fast_exp (ex2.approx / v_exp_f32 after x log2 e) Mamba-1 decay
                                    in place of the stdlib exp at the Mamba-1 decay seam (m1_decay,        (fwd + bwd),
                                    autograd/kernels/mamba1_scan_body) and the Mamba-2 SSD exp seam         Mamba-2 SSD
                                    (m2_exp_step, autograd/kernels/mamba2_ssd_body); relative error about
                                    2^-22, FP32 state. The flash attention forward and the recurrent
                                    sigmoid take the same functions directly (fast-only files).

Quality: the same estimator, the same stopping rule, FP32 accumulation; most routes move no bit at all (they
are plumbing), the fold-shape ones (BN, the cooperative folds) are the identical set's own folds.
"""
from std.sys.compile import is_defined
from checks.mode_policy import FAST_BUILD
from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU

#: The NVIDIA and AMD columns of every `fast` build: never Apple (its own routes), never the host column, never
#: an identical build.
comptime NEURAL_FAST_NVAMD = (
    FAST_BUILD
    and (TARGET_HAS_NVIDIA_GPU or TARGET_HAS_AMD_GPU)
    and not TARGET_HAS_APPLE_GPU
    and not is_defined["MOJOLEARN_COLUMN_CPU"]()
)

comptime NF_LLAMA_REFUSE_BATCH = NEURAL_FAST_NVAMD
comptime NF_LLAMA_REFUSE_WATERMARK = NEURAL_FAST_NVAMD
comptime NF_ATTN_CACHE_NOWAIT = NEURAL_FAST_NVAMD
comptime NF_ATTN_SCAN_CACHE = NEURAL_FAST_NVAMD
comptime NF_ATTN_BWD_SCAN_REUSE = NEURAL_FAST_NVAMD
comptime NF_ATTN_SCRATCH_CACHE = NEURAL_FAST_NVAMD
comptime NF_ATTN_ONE_FLAG_WAIT = NEURAL_FAST_NVAMD
comptime NF_BWD_ENTRY_ALIAS = NEURAL_FAST_NVAMD
comptime NF_OPT_SCRATCH_POOL = NEURAL_FAST_NVAMD
comptime NF_CE_PIPE_UP = NEURAL_FAST_NVAMD
comptime NF_SAMBA_DEV_REFUSE = NEURAL_FAST_NVAMD
comptime NF_MAMBA_DEVICE = NEURAL_FAST_NVAMD
comptime NF_MAMBA_GEMM_WS = NEURAL_FAST_NVAMD
comptime NF_M3_ANGLE_CARRY_CACHE = NEURAL_FAST_NVAMD
comptime NF_M3_BWD_SKIP_DEAD = NEURAL_FAST_NVAMD
comptime NF_M2_TILE_SWEEP = NEURAL_FAST_NVAMD
comptime NF_M2_RETAIN_GL = NEURAL_FAST_NVAMD
comptime NF_SSD_OCCUPANCY = NEURAL_FAST_NVAMD
comptime NF_M1_PERSISTENT_SCAN = NEURAL_FAST_NVAMD
comptime NF_ONES_CACHE = NEURAL_FAST_NVAMD
comptime NF_BN_FOLD_BLOCK = NEURAL_FAST_NVAMD
comptime NF_BN_GRID_STATS = NEURAL_FAST_NVAMD
comptime NF_DROPOUT2D_CH_MASK = NEURAL_FAST_NVAMD
comptime NF_AVGPOOL_BWD_TILE = NEURAL_FAST_NVAMD
comptime NF_PAD_BWD_BOUNDED = NEURAL_FAST_NVAMD
comptime NF_ADAPT_BWD_BOUNDED = NEURAL_FAST_NVAMD
comptime NF_SEQ_PIPE_UP = NEURAL_FAST_NVAMD
comptime NF_SEQ_COOP = NEURAL_FAST_NVAMD
comptime NF_AG_ELEM_VEC4 = NEURAL_FAST_NVAMD
comptime NF_AG_TRANSPOSE_TILE = NEURAL_FAST_NVAMD
comptime NF_EMB_RADIX_SORT = NEURAL_FAST_NVAMD
comptime NF_ROW_COOP = NEURAL_FAST_NVAMD
comptime NF_ATTN_FLASH = NEURAL_FAST_NVAMD
comptime NF_M2_CB_LOWER = NEURAL_FAST_NVAMD
comptime NF_M2_BWD_CELL = NEURAL_FAST_NVAMD
comptime NF_EMB_ATOMIC_BWD = NEURAL_FAST_NVAMD
comptime NF_FAST_EXP = NEURAL_FAST_NVAMD
