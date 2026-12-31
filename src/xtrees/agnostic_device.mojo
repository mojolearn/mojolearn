# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The model-agnostic explainers on the device (lane cgr2-metrics-shap,
2026-10-03): xtrees/agnostic.mojo's units, one thread per unit, every stage
one launch on one stream, a chunk of rows per call. The caller's model runs
between the two calls of each explainer (`*_synth`, then `*_solve` /
`*_values`); the second call rebuilds the masks or permutations from the
same draws instead of keeping them, so nothing waits on the host between
the calls but the model. The host column (xtrees/agnostic_host.mojo) runs
the same units in the same stage order: the same words."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
# lane tier-sep-trees (2026-12-02): fast-only gates (xtrees/fast_pass_switches.mojo; False in identical)
from xtrees.fast_pass_switches import FAST_AGN_SYN_POOL, FAST_AGN_DEVICE_MODEL
from core.neural_context import process_ctx
from x_decomp.ops import fa as lin_fa, fexp as lin_fexp, ld as lin_ld, row_dot as lin_row_dot
from checks.numerics import identical_sigmoid as lin_identical_sigmoid, ftz as lin_ftz, identical_mul_add as lin_mul_add
# lane w994: the cells and the row links the linear models' own predicts run
from core.pinned_nt_cell import pinned_nt_cell
from gemm.checks.gemm_fold import contract_partition
from gemm.fold_cell import WordLoad, fold_cell
from glm.estimators_impl import qn_sigmoid_kernel, qn_softmax_kernel
from glm.py2mojo_rows import ROWS_LRCV_PROBA, ROWS_SGD_PROBA, rows_kernel
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_store_into  # THE DEVICE HAND-OFF: a slot where an address may stand
from xtrees.glue_abi import (
    AGN_LINK_PINNED, AGN_LINK_QN, AGN_LINK_CONTRACT, AGN_HEAD_NONE, AGN_HEAD_SGD_PROBA, AGN_HEAD_LRCV_PROBA,
    AGN_HEAD_QN_PROBA, AGN_HEAD_SIDE,
)
from xtrees.agnostic import (
    narrow_unit, lin_label_unit,
    F32P, I32P, U64P, I64P, kshap_mask_unit, kshap_synth_unit, bg_mean_unit, logit_unit, kshap_gram_unit,
    kshap_rhs_unit, kshap_pivot_unit, kshap_elim_unit, kshap_back_unit, fx_unit, pshap_perm_unit,
    pshap_synth_unit, pshap_marginal_unit, agn_model_unit, pshap_dcount_unit, scan_step_unit, pshap_dindex_unit,
    pshap_dsynth_unit, pshap_dmap_unit, bg_mean_mapped_unit,
)
from xtrees.agnostic_l1 import (
    KL1_NONE, KL1_FEATURES, KL1_CRITERION, kl1_words, kl1_ints, kl1_turns, kl1_runs, kl1_sample_unit, kl1_gram_unit,
    kl1_rhs_unit, kl1_output_unit, kl1_scale_unit, kl1_center_unit, kl1_copy_cell, kl1_sweep_cell, kl1_pivot_unit,
    kl1_begin_unit, kl1_start_unit, kl1_lead_unit, kl1_product_unit, kl1_step_unit, kl1_keep_unit, kl1_reduce_cell,
    kl1_answer_unit,
)
from core.soft_f64 import sf64_sub
from std.memory import bitcast
from core.shared_slot import SharedSlot

comptime AGN_TPB = 128
#: lane apple-fast-gap-kapprox2 (2026-10-03), the FAST + Apple path
#: (IDENTICAL and the other columns take the per-chunk path):
#: MOJOLEARN_KSHAP_FAST_BATCH  the explainers' synthetic matrix lives in one
#:   pooled device buffer (no per-chunk 100-400 MB allocation), the Python
#:   glue reuses one host buffer for it across chunks (no fresh pages per
#:   row), and KernelExplainer's solve runs once over many rows after every
#:   chunk's background means (`kshap_means` + `kshap_solve_ey`): the 2 (d-1)
#:   pivot/elimination launches per ROW become 2 (d-1) per solve batch.
#:   Bit-inert (the same units in the same order per row). M3 A/B
#:   kap2-kshap-batch-istella: kernel-shap istella 27,011 -> 15,325 ms
#:   (-43.3%), rel_error_vs_exact 4.378e-09 both arms.
comptime _AGN_FAST_APPLE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
# TOMBSTONE: MOJOLEARN_KSHAP_FAST_BATCH_OFF (old path; KSHAP_FAST_BATCH KEPT: kap2-kshap-batch-istella 27,011 -> 15,325 ms,
# kap2-pshap-batch-istella 34,198 -> 28,236 ms, M3) deleted 2026-11-15 by lane/expdel-05-trees; code recoverable at
# 073a9cc375. The per-chunk path stays: it is every other build's path.
# Restore: git apply experiments/removed/MOJOLEARN_KSHAP_FAST_BATCH_OFF.patch
comptime KSHAP_FAST_BATCH = _AGN_FAST_APPLE
#: lane idn-shap-pca (2026-10-04), the IDENTICAL default on NVIDIA, AMD and
#: Apple:
#: MOJOLEARN_AGN_IDN_SYN_POOL  the explainers' synthetic matrix is built in
#:   the one pooled device buffer (no 100-400 MB device allocation per
#:   chunk; Permutation SHAP on a 220-feature table is one chunk a row) and
#:   the Python glue hands every chunk the same host buffer (no fresh pages
#:   per chunk), the FAST + Apple MOJOLEARN_KSHAP_FAST_BATCH buffer handling.
#:   Bit-inert: the same units write the same words to the same offsets; the
#:   host column builds the matrix in the caller's buffer either way.
# TOMBSTONE: MOJOLEARN_AGN_IDN_SYN_POOL_OFF (old path; AGN_IDN_SYN_POOL default kept, no A/B recorded for the old path) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at f0bdc4bfd9.
# Restore: git apply experiments/removed/MOJOLEARN_AGN_IDN_SYN_POOL_OFF.patch; record in docs/TOMBSTONES.md.
# lane care-2-trees (2026-12-02): fast NVIDIA/AMD takes the pool too (bit-inert buffer plumbing; it ran a 100-400 MB
# device allocation per chunk). Apple fast keeps its own KSHAP_FAST_BATCH pool handling unchanged.
comptime AGN_IDN_SYN_POOL = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or FAST_AGN_SYN_POOL  # fast NVIDIA/AMD (fast_pass_switches.mojo); False in identical
comptime _AGN_SYN_POOL = KSHAP_FAST_BATCH or AGN_IDN_SYN_POOL
#: lane fam2-forests (2026-10-04), the IDENTICAL default on NVIDIA, AMD and
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path master switch; owner lane expdel2-37-series, EXP:2438 DELETED) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at ef6b727b53.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-46-trees.patch; record in docs/TOMBSTONES.md.
#: Apple:
#: MOJOLEARN_IDN_SHAP_DEVICE_MODEL  Kernel and Permutation SHAP over one of
#:   this library's flat forests (RandomForest*, ExtraTrees*, DecisionTree*
#:   predicting through the strict increasing-tree kernel) evaluate the
#:   model on the device, inside the explainer's own stream: the forest and
#:   the background are uploaded once per `shap_values` call (`model_load`),
#:   then each chunk is masks/permutations -> `model_kernel` (one thread per
#:   synthetic row, reading x or the background per node, never building the
#:   synthetic matrix) -> background means -> solve / marginals. Before, per
#:   chunk: build the (R m nb) x d synthetic matrix, download it, call the
#:   model's predict (its own upload, kernel, download), upload the outputs.
#:   Bit-inert: `agn_model_unit` is the forest's IDENTICAL predict
#:   arithmetic over the same compared values (the sequential engine's
#:   strict increasing-tree sum; lane explainers-1 restored it after a
#:   grove-fold change). The host column and every other model keep the
#:   callback.
# TOMBSTONE: MOJOLEARN_IDN_SHAP_DEVICE_MODEL_OFF (old path; AGN_IDN_DEVICE_MODEL default kept, no A/B recorded for the old path) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at c41fff16e3.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SHAP_DEVICE_MODEL_OFF.patch; record in docs/TOMBSTONES.md.
# lane care-2-trees (2026-12-02): fast NVIDIA/AMD takes the device model too (fast-trees leftover). Per chunk fast
# built the synthetic matrix, downloaded it, ran the model's predict (its own upload, kernel, download) and uploaded
# the outputs; the device model reads x / the background per node with no synthetic matrix and no round trip. Same
# algorithm (the explained forest's trees and leaves); in fast the forest's own predict may fold its trees in
# another order (parallel groves), so the explanation's sum matches the prediction to float rounding, not bit for
# bit, which fast never promises. Apple fast is unchanged (its programme is paused).
comptime AGN_IDN_DEVICE_MODEL = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or FAST_AGN_DEVICE_MODEL  # fast NVIDIA/AMD (fast_pass_switches.mojo); False in identical
# TOMBSTONE: MOJOLEARN_KSHAP_FAST_DEVICE_MODEL (never measured, deleted) deleted 2026-11-09 by e2adeea367; code
# recoverable at f59d913b0b. Same commit: its twin MOJOLEARN_PSHAP_FAST_DEVICE_MODEL (bits 1024 / 2048).
# Restore: git apply experiments/removed/MOJOLEARN_KSHAP_FAST_DEVICE_MODEL.patch
#: lane/neighbors-small-ports (2026-10-11, idea D5), IDENTICAL, DEFAULT OFF
#: (OPEN): `-D MOJOLEARN_IDN_PSHAP_RESIDENT`. PermutationExplainer over one of
#: this library's linear regressors (predict = link(X W^T + b), x_linear
#: `decision_kernel`): the chunk's synthetic rows stay on the device and
#: the linear decision runs on them there (`pshap_values_linear`), then
#: the background means and the marginals, phi alone crossing back.
#: Structural reason: today each chunk builds R (2d+1) np nb x d synthetic
#: floats, downloads them, the model's predict re-uploads them, and the
#: outputs are uploaded again (77.6 GB of PCIe traffic at the board's
#: istella permutation-shap); and the chunk budget (2^25 words) is sized
#: for that host matrix. Here no synthetic word crosses, so the chunk
#: budget is the device's (AGN_BUDGET_RESIDENT, xtrees/agnostic_values_run.mojo,
#: a memory bound, not a shape rule). Same words: the same synthetic rows
#: (`psynth_kernel`), the per-output `decision_one` statements of x_linear
#: (`_lin_decision_one` below repeats them: the fold first, the intercept
#: last, then the link) or the other linear families' own cells
#: (`_lin_outputs`), the same mean/marginal kernels. The host column
#: calls the model's member (the same decision statements on the host).
#: Expected: permutation-shap istella NV 7394 -> ~2000 ms.
#: PROMOTED to the IDENTICAL default 2026-10-11 (lane/w2-decide-algos, same-box A/B on main c8ef6c66d,
#: one run per arm, NV L40S / AMD MI325X, digests NV==AMD): permutation-shap istella 0.097 (NV 3873 ->
#: 258 ms), taxi 0.022 (NV 66 -> 0.68 ms; AMD 0.128/0.033); kernel-shap 1.02 untouched; same bits; runs
#: v0109/a1691 vs A v0108/a1690.
# TOMBSTONE: MOJOLEARN_IDN_PSHAP_RESIDENT_OFF (old path; PSHAP_IDN_RESIDENT default kept, EXP:2051 KEEP (promoted 2026-10-11, NV 0.097 / AMD 0.128)) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at 5002a250c9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_PSHAP_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
comptime PSHAP_IDN_RESIDENT = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
#: Default FAST + Apple.
#: M3 w2-pdelta-pshap-istella: 28,222.8 -> 14,788.6 ms (-47.6%).
#: w2-pdelta-quality: linear/tanh/two-output phi byte-identical, identical
#: additivity errors; model rows 2,713,500 -> 2,215,900. Measured source
#: 20bbdc37256bd00ef09fc97970f79f6967fa4f2a, no arithmetic changes here.
#: Device counts/compaction/mapping, same background mean/marginal order;
#: callback retains the existing chunked, row-independent model contract.
# TOMBSTONE: MOJOLEARN_PSHAP_DELTA_OFF (old path; PSHAP_DELTA FAST+Apple default kept (M3 28,222.8 -> 14,788.6 ms), EXP:1595 OPEN) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at 7f82ef0243.
# Restore: git apply experiments/removed/MOJOLEARN_PSHAP_DELTA_OFF.patch; record in docs/TOMBSTONES.md.
comptime PSHAP_DELTA = _AGN_FAST_APPLE
#: SHAP_PERM_CACHE (FAST + Apple DEFAULT, on top of PSHAP_DELTA). M3 afc_ab_def, full board size, 1 run
#: per arm, 2026-10-04 (ab1 d51f4b4bf): permutation-shap taxi 102.77 -> 85.42
#: ms, istella 15229.5 -> 14991.0 ms; rel_error_vs_exact identical.
#: `pshap_dsynth` keeps its
#: chunk's `_Delta` (permutations, uploaded x and background, counts, the
#: prefix sum, the varying-row index and its total) for the process, and the
#: matching `pshap_dvalues` (same addresses, counts, seed and row0: the next
#: call of the same chunk, after the caller's model) takes it instead of
#: rebuilding it: per chunk one permutation draw, two uploads, the count
#: launch, ceil(log2 G) scan launches, the index launch and one host wait
#: fewer. Same buffers, same kernels after: no bit moves. Source
#: lane/apple-fast-shap@13343dd51 (commit 2f0029ac5), recovered 2026-10-04.
#: Prior: never compiled on M3 (the branch failed to parse at
#: providers/python/xtrees_api_pyapi.mojo:715, a parameter named `out`, and :811); never timed;
#: board context permutation-shap istella ratio 1.20. Fixed: the old
#: candidate cached the four buffers of `perm_device.perm_synthetic`, a
#: per-row host-permutation path main has since replaced with PSHAP_DELTA
#: (and pooled the synthetic buffer under KSHAP_FAST_BATCH), so the same
#: idea, caching the per-chunk device state, is re-aimed at the work
#: PSHAP_DELTA still does twice per chunk.
# TOMBSTONE: MOJOLEARN_SHAP_PERM_CACHE_OFF (old path; SHAP_PERM_CACHE FAST+Apple default kept, EXP:1403 READY-AB) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at 7669424c25.
# Restore: git apply experiments/removed/MOJOLEARN_SHAP_PERM_CACHE_OFF.patch; record in docs/TOMBSTONES.md.
comptime SHAP_PERM_CACHE = PSHAP_DELTA
#: TOMBSTONE: MOJOLEARN_KSHAP_FAST_OVERLAP (DROPPED-noise: kernel-shap istella neutral, verdicts batch 6) deleted 2026-10-09
#: on lane/owed-deletions-D1 (next chunk's synthetic rows + download overlapped with the model); code recoverable at b639a2bd2.
#: Restore: git apply experiments/removed/MOJOLEARN_KSHAP_FAST_OVERLAP.patch; record in docs/TOMBSTONES.md.
#: TOMBSTONE: MOJOLEARN_PSHAP_FAST_OVERLAP (DROPPED-slower: permutation-shap taxi +26.6%, verdicts batch 6) deleted 2026-10-09
#: on lane/owed-deletions-D1 (next chunk's delta rows + download overlapped with the model); code recoverable at b639a2bd2.
#: Restore: git apply experiments/removed/MOJOLEARN_PSHAP_FAST_OVERLAP.patch; record in docs/TOMBSTONES.md.
comptime AGN_MAX_BLOCKS = 65535 * 16
comptime _CTX = "MojolearnXTreesAgnosticIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXTreesAgnosticFastV1"


def _ctx() raises -> DeviceContext:
    return process_ctx[_CTX]()


@always_inline
def _blocks(total: Int) -> Int:
    return max(1, min((total + AGN_TPB - 1) // AGN_TPB, AGN_MAX_BLOCKS))


from core.launch_words import launch_tid as _t0


@always_inline
def _stride() -> Int:
    return Int(grid_dim.x) * Int(block_dim.x)


def mask_kernel(total: Int64, M: Int32, m: Int32, nfixed: Int64, nfull: Int32, npaired: Int32, L: Int32,
                seed: Int64, row0: Int64, size_off: I64P, size_w: U64P, cdf: U64P, wrand: UInt64, perm: I32P,
                masks: I32P, w: U64P):
    var t = _t0()
    while t < Int(total):
        kshap_mask_unit(t, Int(M), Int(m), Int(nfixed), Int(nfull), Int(npaired), Int(L), Int(seed), Int(row0),
                        size_off, size_w, cdf, wrand, perm, masks, w)
        t += _stride()


def ksynth_kernel(total: Int64, nb: Int32, d: Int32, m: Int32, x: F32P, bg: F32P, masks: I32P, syn: F32P):
    var t = _t0()
    while t < Int(total):
        kshap_synth_unit(t, Int(nb), Int(d), Int(m), x, bg, masks, syn)
        t += _stride()


def mean_kernel(total: Int64, nb: Int32, k: Int32, y: F32P, res: U64P):
    var t = _t0()
    while t < Int(total):
        bg_mean_unit(t, Int(nb), Int(k), y, res)
        t += _stride()


def logit_kernel(total: Int64, x: U64P):
    var t = _t0()
    while t < Int(total):
        logit_unit(t, x)
        t += _stride()


def fx_kernel(total: Int64, y: F32P, res: U64P):
    var t = _t0()
    while t < Int(total):
        fx_unit(t, y, res)
        t += _stride()


def gram_kernel(total: Int64, d: Int32, m: Int32, masks: I32P, w: U64P, A: U64P, perm0: I32P):
    var t = _t0()
    while t < Int(total):
        kshap_gram_unit(t, Int(d), Int(m), masks, w, A, perm0)
        t += _stride()


def rhs_kernel(total: Int64, d: Int32, m: Int32, k: Int32, masks: I32P, w: U64P, ey: U64P, fx: U64P,
               fnull: U64P, B: U64P):
    var t = _t0()
    while t < Int(total):
        kshap_rhs_unit(t, Int(d), Int(m), Int(k), masks, w, ey, fx, fnull, B)
        t += _stride()


def pivot_kernel(total: Int64, q: Int32, col: Int32, A: U64P, pin: I32P, pout: I32P):
    var t = _t0()
    while t < Int(total):
        kshap_pivot_unit(t, Int(q), Int(col), A, pin, pout)
        t += _stride()


def elim_kernel(total: Int64, q: Int32, k: Int32, col: Int32, A: U64P, B: U64P, perm: I32P):
    var t = _t0()
    while t < Int(total):
        kshap_elim_unit(t, Int(q), Int(k), Int(col), A, B, perm)
        t += _stride()


def back_kernel(total: Int64, d: Int32, k: Int32, A: U64P, B: U64P, perm: I32P, fx: U64P, fnull: U64P,
                sol: U64P, phi: U64P):
    var t = _t0()
    while t < Int(total):
        kshap_back_unit(t, Int(d), Int(k), A, B, perm, fx, fnull, sol, phi)
        t += _stride()


# lane w1060: l1_reg (xtrees/agnostic_l1.mojo), one thread a unit


def l1_sample_kernel(total: Int64, d: Int32, masks: I32P, w: U64P, aug: U64P):
    var t = _t0()
    while t < Int(total):
        kl1_sample_unit(t, Int(d), masks, w, aug)
        t += _stride()


def l1_gram_kernel(total: Int64, d: Int32, m: Int32, masks: I32P, w: U64P, aug: U64P, G: U64P, P: U64P):
    var t = _t0()
    while t < Int(total):
        kl1_gram_unit(t, Int(d), Int(m), masks, w, aug, G, P)
        t += _stride()


def l1_rhs_kernel(total: Int64, d: Int32, m: Int32, k: Int32, masks: I32P, w: U64P, aug: U64P, ey: U64P, fx: U64P,
                  fnull: U64P, xy: U64P, q: U64P):
    var t = _t0()
    while t < Int(total):
        kl1_rhs_unit(t, Int(d), Int(m), Int(k), masks, w, aug, ey, fx, fnull, xy, q)
        t += _stride()


def l1_output_kernel(total: Int64, m: Int32, k: Int32, aug: U64P, ey: U64P, fx: U64P, fnull: U64P, tot: U64P):
    var t = _t0()
    while t < Int(total):
        kl1_output_unit(t, Int(m), Int(k), aug, ey, fx, fnull, tot)
        t += _stride()


def l1_scale_kernel(total: Int64, d: Int32, m: Int32, mode: Int32, masks: I32P, aug: U64P, G: U64P, mu: U64P, sd: U64P):
    var t = _t0()
    while t < Int(total):
        kl1_scale_unit(t, Int(d), Int(m), Int(mode), masks, aug, G, mu, sd)
        t += _stride()


def l1_center_kernel(total: Int64, d: Int32, m: Int32, G: U64P, mu: U64P, sd: U64P, H: U64P):
    var t = _t0()
    while t < Int(total):
        kl1_center_unit(t, Int(d), Int(m), G, mu, sd, H)
        t += _stride()


# Block u of a batch is the (row, output) pair first + u: its words at wk + u * kl1_words(d), its int32 words at iw + u *
# kl1_ints(d). `total` counts blocks, cells of blocks (d x d a block) or features of blocks.


def l1_begin_kernel(first: Int64, total: Int64, d: Int32, m: Int32, k: Int32, mode: Int32, xy: U64P, mu: U64P, sd: U64P,
                    tot: U64P, wk: U64P, iw: I32P):
    var M = Int(d)
    var u = _t0()
    while u < Int(total):
        var t = Int(first) + u
        var row = t // Int(k)
        kl1_begin_unit(M, Int(m), Int(k), Int(mode), xy.unsafe_offset(row * M * Int(k) + t - row * Int(k)),
                       mu.unsafe_offset(row * M), sd.unsafe_offset(row * M), tot.unsafe_offset(2 * t),
                       wk.unsafe_offset(u * kl1_words(M)), iw.unsafe_offset(u * kl1_ints(M)))
        u += _stride()


def l1_copy_kernel(first: Int64, total: Int64, d: Int32, k: Int32, H: U64P, wk: U64P):
    var M = Int(d)
    var t = _t0()
    while t < Int(total):
        var u = t // (M * M)
        kl1_copy_cell(t - u * M * M, H.unsafe_offset((Int(first) + u) // Int(k) * M * M),
                      wk.unsafe_offset(u * kl1_words(M)))
        t += _stride()


def l1_pivot_kernel(total: Int64, d: Int32, f: Int32, wk: U64P, iw: I32P):
    var M = Int(d)
    var u = _t0()
    while u < Int(total):
        kl1_pivot_unit(Int(f), M, wk.unsafe_offset(u * kl1_words(M)), iw.unsafe_offset(u * kl1_ints(M)))
        u += _stride()


def l1_sweep_kernel(total: Int64, d: Int32, wk: U64P, iw: I32P):
    var M = Int(d)
    var t = _t0()
    while t < Int(total):
        var u = t // (M * M)
        kl1_sweep_cell(t - u * M * M, M, wk.unsafe_offset(u * kl1_words(M)), iw.unsafe_offset(u * kl1_ints(M)))
        t += _stride()


def l1_start_kernel(total: Int64, d: Int32, m: Int32, mode: Int32, wk: U64P, iw: I32P):
    var M = Int(d)
    var u = _t0()
    while u < Int(total):
        kl1_start_unit(M, Int(m), Int(mode), wk.unsafe_offset(u * kl1_words(M)), iw.unsafe_offset(u * kl1_ints(M)))
        u += _stride()


def l1_lead_kernel(total: Int64, d: Int32, m: Int32, mode: Int32, limit: Int32, word: UInt64, wk: U64P, iw: I32P):
    var M = Int(d)
    var u = _t0()
    while u < Int(total):
        kl1_lead_unit(M, Int(m), Int(mode), Int(limit), word, wk.unsafe_offset(u * kl1_words(M)),
                      iw.unsafe_offset(u * kl1_ints(M)))
        u += _stride()


def l1_product_kernel(total: Int64, d: Int32, wk: U64P, iw: I32P):
    var M = Int(d)
    var t = _t0()
    while t < Int(total):
        var u = t // M
        kl1_product_unit(t - u * M, M, wk.unsafe_offset(u * kl1_words(M)), iw.unsafe_offset(u * kl1_ints(M)))
        t += _stride()


def l1_step_kernel(total: Int64, d: Int32, mode: Int32, wk: U64P, iw: I32P):
    var M = Int(d)
    var u = _t0()
    while u < Int(total):
        kl1_step_unit(M, Int(mode), wk.unsafe_offset(u * kl1_words(M)), iw.unsafe_offset(u * kl1_ints(M)))
        u += _stride()


def l1_runs_kernel(total: Int64, d: Int32, iw: I32P, flag: I32P):
    """flag[0] = 1 when a path of the batch goes on (every writer stores the same 1, so the flag has no order)."""
    var u = _t0()
    while u < Int(total):
        if kl1_runs(Int(d), iw.unsafe_offset(u * kl1_ints(Int(d)))):
            flag[unsafe_offset=0] = Int32(1)
        u += _stride()


def l1_keep_kernel(first: Int64, total: Int64, d: Int32, k: Int32, mode: Int32, P: U64P, q: U64P, fx: U64P, fnull: U64P,
                   wk: U64P, iw: I32P):
    var M = Int(d)
    var u = _t0()
    while u < Int(total):
        var t = Int(first) + u
        var row = t // Int(k)
        var j = t - row * Int(k)
        kl1_keep_unit(M, Int(k), Int(mode), P.unsafe_offset(row * M * M), q.unsafe_offset(row * M * Int(k) + j),
                      sf64_sub(fx[unsafe_offset=t], fnull[unsafe_offset=j]), wk.unsafe_offset(u * kl1_words(M)),
                      iw.unsafe_offset(u * kl1_ints(M)))
        u += _stride()


def l1_reduce_kernel(first: Int64, total: Int64, d: Int32, k: Int32, P: U64P, wk: U64P, iw: I32P):
    var M = Int(d)
    var t = _t0()
    while t < Int(total):
        var u = t // (M * M)
        kl1_reduce_cell(t - u * M * M, M, P.unsafe_offset((Int(first) + u) // Int(k) * M * M),
                        wk.unsafe_offset(u * kl1_words(M)), iw.unsafe_offset(u * kl1_ints(M)))
        t += _stride()


def l1_answer_kernel(first: Int64, total: Int64, d: Int32, k: Int32, fx: U64P, fnull: U64P, wk: U64P, iw: I32P,
                     phi: U64P):
    var M = Int(d)
    var u = _t0()
    while u < Int(total):
        var t = Int(first) + u
        var row = t // Int(k)
        var j = t - row * Int(k)
        kl1_answer_unit(M, Int(k), sf64_sub(fx[unsafe_offset=t], fnull[unsafe_offset=j]),
                        wk.unsafe_offset(u * kl1_words(M)), iw.unsafe_offset(u * kl1_ints(M)),
                        phi.unsafe_offset(row * M * Int(k) + j))
        u += _stride()


def perm_kernel(total: Int64, d: Int32, np: Int32, seed: Int64, row0: Int64, perm: I32P, inv: I32P):
    var t = _t0()
    while t < Int(total):
        pshap_perm_unit(t, Int(d), Int(np), Int(seed), Int(row0), perm, inv)
        t += _stride()


def psynth_kernel(total: Int64, nb: Int32, d: Int32, np: Int32, x: F32P, bg: F32P, inv: I32P, syn: F32P):
    var t = _t0()
    while t < Int(total):
        pshap_synth_unit(t, Int(nb), Int(d), Int(np), x, bg, inv, syn)
        t += _stride()


def marginal_kernel(total: Int64, d: Int32, k: Int32, np: Int32, inv: I32P, ey: U64P, phi: U64P):
    var t = _t0()
    while t < Int(total):
        pshap_marginal_unit(t, Int(d), Int(k), Int(np), inv, ey, phi)
        t += _stride()


def dcount_kernel(total: Int64, nb: Int32, d: Int32, np: Int32, x: F32P, bg: F32P, perm: I32P, cnt: I64P):
    var t = _t0()
    while t < Int(total):
        pshap_dcount_unit(t, Int(nb), Int(d), Int(np), x, bg, perm, cnt)
        t += _stride()


def scan_kernel(total: Int64, off: Int64, src: I64P, dst: I64P):
    var t = _t0()
    while t < Int(total):
        scan_step_unit(t, Int(off), src, dst)
        t += _stride()


def dindex_kernel(total: Int64, nb: Int32, d: Int32, np: Int32, x: F32P, bg: F32P, perm: I32P, incl: I64P,
                  cnt: I64P, idx: I64P, src: I64P):
    var t = _t0()
    while t < Int(total):
        pshap_dindex_unit(t, Int(nb), Int(d), Int(np), x, bg, perm, incl, cnt, idx, src)
        t += _stride()


def dsynth_kernel(total: Int64, nb: Int32, d: Int32, np: Int32, x: F32P, bg: F32P, inv: I32P, src: I64P,
                  syn: F32P):
    var t = _t0()
    while t < Int(total):
        pshap_dsynth_unit(t, Int(nb), Int(d), Int(np), x, bg, inv, src, syn)
        t += _stride()


def dmap_kernel(total: Int64, nb: Int32, idx: I64P, mp: I64P):
    var t = _t0()
    while t < Int(total):
        pshap_dmap_unit(t, Int(nb), idx, mp)
        t += _stride()


def mmean_kernel(total: Int64, nb: Int32, k: Int32, y: F32P, mp: I64P, res: U64P):
    var t = _t0()
    while t < Int(total):
        bg_mean_mapped_unit(t, Int(nb), Int(k), y, mp, res)
        t += _stride()


def _up_f32(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    var b = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    if n > 0:
        ctx.enqueue_copy(dst_buf=b.create_sub_buffer[DType.float32](0, n), src_ptr=F32P(unsafe_from_address=addr))
    return b^


def _rows_f32(ctx: DeviceContext, word: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """`_up_f32`, or for a negative `word` (THE FOLD X WORD, core/fold_x_device.mojo: a slot the explainer keeps) one
    device copy of its first n words. Lane w1027: the model's outputs of a chunk's synthetic rows are read through this
    too (`kshap_solve`, `kshap_means`, `pshap_values`, `pshap_dvalues`): a member that leaves them in a slot
    (core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT) is read there, and none of them visits the host; host words are
    uploaded as before (one compare added to that upload)."""
    if word >= 0 or n <= 0:
        return _up_f32(ctx, word, n)
    var b = ctx.enqueue_create_buffer[DType.float32](n)
    fold_x_fill(ctx, b, word, n)
    return b^


def _values_out(ctx: DeviceContext, phi: Int, dphi: DeviceBuffer[DType.uint64]) raises:
    """A chunk's explanation values, every word of `dphi`, into the caller's host float64 words at `phi`, enqueued; or (lane
    w1184) into the slot of float64 words that a negative `phi` names, their place in the answer's own device memory."""
    if phi < 0:
        var words = 2 * len(dphi)
        fold_x_store_into(ctx, phi, dphi.create_sub_buffer[DType.float32](0, words), words)  # (waits)
        return
    ctx.enqueue_copy(dst_ptr=U64P(unsafe_from_address=phi), src_buf=dphi)


def _up_u64(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    var b = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    if n > 0:
        ctx.enqueue_copy(dst_buf=b.create_sub_buffer[DType.uint64](0, n), src_ptr=U64P(unsafe_from_address=addr))
    return b^


def _up_i64(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int64]:
    var b = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    if n > 0:
        ctx.enqueue_copy(dst_buf=b.create_sub_buffer[DType.int64](0, n), src_ptr=I64P(unsafe_from_address=addr))
    return b^


struct _Masks(Movable):
    """A chunk's coalition masks and weights, on the device."""
    var masks: DeviceBuffer[DType.int32]
    var w: DeviceBuffer[DType.uint64]
    var perm: DeviceBuffer[DType.int32]
    var so: DeviceBuffer[DType.int64]
    var sw: DeviceBuffer[DType.uint64]
    var cdf: DeviceBuffer[DType.uint64]

    def __init__(out self, ctx: DeviceContext, size_off: Int, size_w: Int, cdf: Int, R: Int, d: Int, m: Int,
                 nfixed: Int, nfull: Int, npaired: Int, L: Int, seed: Int, row0: Int, wrand: UInt64) raises:
        self.so = _up_i64(ctx, size_off, nfull + 1)
        self.sw = _up_u64(ctx, size_w, nfull)
        self.cdf = _up_u64(ctx, cdf, L)
        self.masks = ctx.enqueue_create_buffer[DType.int32](max(R * m * d, 1))
        self.perm = ctx.enqueue_create_buffer[DType.int32](max(R * m * d, 1))
        self.w = ctx.enqueue_create_buffer[DType.uint64](max(R * m, 1))
        var total = R * m
        if total > 0:
            ctx.enqueue_function[mask_kernel](
                Int64(total), Int32(d), Int32(m), Int64(nfixed), Int32(nfull), Int32(npaired), Int32(L),
                Int64(seed), Int64(row0), self.so.unsafe_ptr(), self.sw.unsafe_ptr(), self.cdf.unsafe_ptr(),
                wrand, self.perm.unsafe_ptr(), self.masks.unsafe_ptr(), self.w.unsafe_ptr(),
                grid_dim=_blocks(total), block_dim=AGN_TPB,
            )


struct _AgnPool(Defaultable, Movable):
    """The process's pooled synthetic-matrix device buffer
    (MOJOLEARN_KSHAP_FAST_BATCH, MOJOLEARN_AGN_IDN_SYN_POOL): grown on
    demand, never shrunk while an explanation runs. One pool per tier (its
    buffer belongs to that tier's device context). IDENTICAL frees it when
    the explanation ends (`pool_release`)."""
    var syn: Optional[DeviceBuffer[DType.float32]]
    var cap: Int

    def __init__(out self):
        self.syn = Optional[DeviceBuffer[DType.float32]]()
        self.cap = 0


comptime _AGN_POOL_NAME = (
    "MojolearnXTreesAgnosticSynPoolIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnXTreesAgnosticSynPoolFastV1"
)
comptime AGN_POOL = SharedSlot[_AgnPool, _AGN_POOL_NAME]


def _pool_syn(ctx: DeviceContext, total: Int) raises -> F32P:
    """A device pointer to >= total floats of the pooled synthetic buffer.
    Every user synchronizes before returning, so a regrow never frees a
    buffer in flight."""
    var slot = AGN_POOL.get_or_create_ptr()
    if slot[].cap < total:
        slot[].syn = Optional[DeviceBuffer[DType.float32]]()
        slot[].syn = ctx.enqueue_create_buffer[DType.float32](total)
        slot[].cap = total
    return F32P(unsafe_from_address=Int(slot[].syn.value().unsafe_ptr()))


def pool_release() raises:
    """Lane idn-all (the review of idn-shap-pca): frees the pooled synthetic
    buffer. The IDENTICAL explainers call it when a `shap_values` call ends
    (python/mojolearn/_expansion_trees.py), so the pool lives for one
    explanation, reused by its chunks, and never holds the largest chunk for
    the life of the process. Every pool user synchronizes before returning,
    so nothing in flight reads the buffer. The FAST pool is left as it is."""
    comptime if AGN_IDN_SYN_POOL:
        var slot = AGN_POOL.get_or_create_ptr()
        slot[].syn = Optional[DeviceBuffer[DType.float32]]()
        slot[].cap = 0


def _pool_give(ctx: DeviceContext, dst: Int, total: Int) raises:
    """The pooled buffer's first `total` floats to `dst` for the model: a host address (one download), or a negative
    word, the hand-off slot its member reads (one device copy: no row visits the host). Waits."""
    var slot = AGN_POOL.get_or_create_ptr()
    fold_x_emit(ctx, slot[].syn.value(), dst, total)


def kshap_synth(x: Int, bg: Int, size_off: Int, size_w: Int, cdf: Int, syn: Int, R: Int, nb: Int, d: Int, m: Int,
                nfixed: Int, nfull: Int, npaired: Int, L: Int, seed: Int, row0: Int, wrand: UInt64) raises:
    """The chunk's synthetic rows ((row, sample, background row) x d) to `syn`: a host address or a hand-off slot's word
    (`_pool_give`); `bg` too may name a slot (`_rows_f32`)."""
    var total = R * m * nb * d
    if total <= 0:
        return
    var ctx = _ctx()
    var mk = _Masks(ctx, size_off, size_w, cdf, R, d, m, nfixed, nfull, npaired, L, seed, row0, wrand)
    var dx = _rows_f32(ctx, x, R * d)
    var dbg = _rows_f32(ctx, bg, nb * d)
    comptime if _AGN_SYN_POOL:
        var ps = _pool_syn(ctx, total)
        ctx.enqueue_function[ksynth_kernel](
            Int64(total), Int32(nb), Int32(d), Int32(m), dx.unsafe_ptr(), dbg.unsafe_ptr(), mk.masks.unsafe_ptr(),
            ps, grid_dim=_blocks(total), block_dim=AGN_TPB,
        )
        _pool_give(ctx, syn, total)
    else:
        var dsyn = ctx.enqueue_create_buffer[DType.float32](total)
        ctx.enqueue_function[ksynth_kernel](
            Int64(total), Int32(nb), Int32(d), Int32(m), dx.unsafe_ptr(), dbg.unsafe_ptr(), mk.masks.unsafe_ptr(),
            dsyn.unsafe_ptr(), grid_dim=_blocks(total), block_dim=AGN_TPB,
        )
        fold_x_emit(ctx, dsyn, syn, total)  # (waits)
        _ = dsyn^
    _ = mk^
    _ = dx^
    _ = dbg^


# TOMBSTONE: MOJOLEARN_KSHAP_FAST_OVERLAP (DROPPED-noise: kernel-shap istella neutral, verdicts batch 6) deleted 2026-10-09
# on lane/owed-deletions-D1 (next chunk's synthetic rows + download overlapped with the model); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_KSHAP_FAST_OVERLAP.patch; record in docs/TOMBSTONES.md.


#: the binary64 scratch words of one launch of the l1 selection: 2^24 (128 MiB)
comptime _L1_SCRATCH = 1 << 24
#: the turns between two questions whether every path has ended: a turn is four launches, a question a wait
comptime _L1_ASK = 4


def _kselect_core(ctx: DeviceContext, mut mk: _Masks, ey: U64P, dfx: U64P, dnull: U64P, phi: Int, R: Int, d: Int,
                  k: Int, m: Int, mode: Int, limit: Int, word: UInt64) raises:
    """`_ksolve_core` with a feature selection first (l1_reg; xtrees/agnostic_l1.mojo, its units one thread each): the
    rows' matrices, then the path and the regression on the kept features of every (row, output), a batch of them one
    turn at a time, the scratch of a batch within _L1_SCRATCH; phi to the host address phi; synchronizes."""
    var cells = R * d * d
    var units = R * k
    var aug = ctx.enqueue_create_buffer[DType.uint64](max(4 * R * m, 1))
    var G = ctx.enqueue_create_buffer[DType.uint64](cells)
    var P = ctx.enqueue_create_buffer[DType.uint64](cells)
    var xy = ctx.enqueue_create_buffer[DType.uint64](units * d)
    var q = ctx.enqueue_create_buffer[DType.uint64](units * d)
    var tot = ctx.enqueue_create_buffer[DType.uint64](2 * units)
    var mu = ctx.enqueue_create_buffer[DType.uint64](R * d)
    var sd = ctx.enqueue_create_buffer[DType.uint64](R * d)
    var centred = mode != KL1_FEATURES
    var H = ctx.enqueue_create_buffer[DType.uint64](cells if centred else 1)
    var dphi = ctx.enqueue_create_buffer[DType.uint64](units * d)
    if m > 0:
        ctx.enqueue_function[l1_sample_kernel](Int64(R * m), Int32(d), mk.masks.unsafe_ptr(), mk.w.unsafe_ptr(),
                                               aug.unsafe_ptr(), grid_dim=_blocks(R * m), block_dim=AGN_TPB)
    ctx.enqueue_function[l1_gram_kernel](
        Int64(cells), Int32(d), Int32(m), mk.masks.unsafe_ptr(), mk.w.unsafe_ptr(), aug.unsafe_ptr(), G.unsafe_ptr(),
        P.unsafe_ptr(), grid_dim=_blocks(cells), block_dim=AGN_TPB)
    ctx.enqueue_function[l1_rhs_kernel](
        Int64(units * d), Int32(d), Int32(m), Int32(k), mk.masks.unsafe_ptr(), mk.w.unsafe_ptr(), aug.unsafe_ptr(), ey,
        dfx, dnull, xy.unsafe_ptr(), q.unsafe_ptr(), grid_dim=_blocks(units * d), block_dim=AGN_TPB)
    var pH = G.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if centred:
        ctx.enqueue_function[l1_output_kernel](
            Int64(units), Int32(m), Int32(k), aug.unsafe_ptr(), ey, dfx, dnull, tot.unsafe_ptr(),
            grid_dim=_blocks(units), block_dim=AGN_TPB)
        ctx.enqueue_function[l1_scale_kernel](
            Int64(R * d), Int32(d), Int32(m), Int32(mode), mk.masks.unsafe_ptr(), aug.unsafe_ptr(), G.unsafe_ptr(),
            mu.unsafe_ptr(), sd.unsafe_ptr(), grid_dim=_blocks(R * d), block_dim=AGN_TPB)
        ctx.enqueue_function[l1_center_kernel](
            Int64(cells), Int32(d), Int32(m), G.unsafe_ptr(), mu.unsafe_ptr(), sd.unsafe_ptr(), H.unsafe_ptr(),
            grid_dim=_blocks(cells), block_dim=AGN_TPB)
        pH = H.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var batch = max(1, min(units, _L1_SCRATCH // kl1_words(d)))
    var wk = ctx.enqueue_create_buffer[DType.uint64](batch * kl1_words(d))
    var iw = ctx.enqueue_create_buffer[DType.int32](batch * kl1_ints(d))
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    var hflag = ctx.enqueue_create_host_buffer[DType.int32](1)
    var D = Int32(d)
    var K = Int32(k)
    var kind = Int32(mode)
    var first = 0
    while first < units:  # driver-loop: over batches of (row, output) pairs (the scratch bounds a launch)
        var count = min(batch, units - first)
        var square = count * d * d
        ctx.enqueue_function[l1_begin_kernel](
            Int64(first), Int64(count), D, Int32(m), K, kind, xy.unsafe_ptr(), mu.unsafe_ptr(), sd.unsafe_ptr(),
            tot.unsafe_ptr(), wk.unsafe_ptr(), iw.unsafe_ptr(), grid_dim=_blocks(count), block_dim=AGN_TPB)
        if mode == KL1_CRITERION:
            # sigma^2: the least squares on every feature
            ctx.enqueue_function[l1_copy_kernel](Int64(first), Int64(square), D, K, pH, wk.unsafe_ptr(),
                                                 grid_dim=_blocks(square), block_dim=AGN_TPB)
            _l1_least_squares(ctx, wk, iw, count, d)
        ctx.enqueue_function[l1_start_kernel](Int64(count), D, Int32(m), kind, wk.unsafe_ptr(), iw.unsafe_ptr(),
                                              grid_dim=_blocks(count), block_dim=AGN_TPB)
        ctx.enqueue_function[l1_copy_kernel](Int64(first), Int64(square), D, K, pH, wk.unsafe_ptr(),
                                             grid_dim=_blocks(square), block_dim=AGN_TPB)
        for turn in range(kl1_turns(mode, limit)):  # driver-loop: over the turns of the paths, at most kl1_turns
            ctx.enqueue_function[l1_lead_kernel](
                Int64(count), D, Int32(m), kind, Int32(limit), word, wk.unsafe_ptr(), iw.unsafe_ptr(),
                grid_dim=_blocks(count), block_dim=AGN_TPB)
            if turn % _L1_ASK == _L1_ASK - 1:
                # has every path of the batch ended (a turn of an ended one does nothing)
                ctx.enqueue_memset(flag, Int32(0))
                ctx.enqueue_function[l1_runs_kernel](Int64(count), D, iw.unsafe_ptr(), flag.unsafe_ptr(),
                                                     grid_dim=_blocks(count), block_dim=AGN_TPB)
                ctx.enqueue_copy(dst_ptr=hflag.unsafe_ptr(), src_buf=flag)
                ctx.synchronize()
                if hflag.unsafe_ptr().unsafe_load(0) == Int32(0):
                    break
            ctx.enqueue_function[l1_sweep_kernel](Int64(square), D, wk.unsafe_ptr(), iw.unsafe_ptr(),
                                                  grid_dim=_blocks(square), block_dim=AGN_TPB)
            ctx.enqueue_function[l1_product_kernel](Int64(count * d), D, wk.unsafe_ptr(), iw.unsafe_ptr(),
                                                    grid_dim=_blocks(count * d), block_dim=AGN_TPB)
            ctx.enqueue_function[l1_step_kernel](Int64(count), D, kind, wk.unsafe_ptr(), iw.unsafe_ptr(),
                                                 grid_dim=_blocks(count), block_dim=AGN_TPB)
        ctx.enqueue_function[l1_keep_kernel](
            Int64(first), Int64(count), D, K, kind, P.unsafe_ptr(), q.unsafe_ptr(), dfx, dnull, wk.unsafe_ptr(),
            iw.unsafe_ptr(), grid_dim=_blocks(count), block_dim=AGN_TPB)
        ctx.enqueue_function[l1_reduce_kernel](Int64(first), Int64(square), D, K, P.unsafe_ptr(), wk.unsafe_ptr(),
                                               iw.unsafe_ptr(), grid_dim=_blocks(square), block_dim=AGN_TPB)
        _l1_least_squares(ctx, wk, iw, count, d)
        ctx.enqueue_function[l1_answer_kernel](
            Int64(first), Int64(count), D, K, dfx, dnull, wk.unsafe_ptr(), iw.unsafe_ptr(), dphi.unsafe_ptr(),
            grid_dim=_blocks(count), block_dim=AGN_TPB)
        first += count
    _values_out(ctx, phi, dphi)
    ctx.synchronize()
    _ = aug^
    _ = G^
    _ = P^
    _ = xy^
    _ = q^
    _ = tot^
    _ = mu^
    _ = sd^
    _ = H^
    _ = dphi^
    _ = wk^
    _ = iw^
    _ = flag^
    _ = hflag^


def _l1_least_squares(ctx: DeviceContext, mut wk: DeviceBuffer[DType.uint64], mut iw: DeviceBuffer[DType.int32],
                      count: Int, d: Int) raises:
    """The normal equations of every block of a batch solved, a pair of launches a feature (xtrees/agnostic_l1.mojo
    `kl1_pivot_unit`). Enqueued only."""
    var square = count * d * d
    for f in range(d):  # driver-loop: over the features (the elimination's pivots)
        ctx.enqueue_function[l1_pivot_kernel](Int64(count), Int32(d), Int32(f), wk.unsafe_ptr(), iw.unsafe_ptr(),
                                              grid_dim=_blocks(count), block_dim=AGN_TPB)
        ctx.enqueue_function[l1_sweep_kernel](Int64(square), Int32(d), wk.unsafe_ptr(), iw.unsafe_ptr(),
                                              grid_dim=_blocks(square), block_dim=AGN_TPB)


def _ksolve_core(ctx: DeviceContext, mut mk: _Masks, ey: U64P, dfx: U64P, dnull: U64P, phi: Int, R: Int, d: Int,
                 k: Int, m: Int, l1_mode: Int, l1_limit: Int, l1_word: Int) raises:
    """From the chunk's (linked) background means ey (R x m x k) and fx (R x
    k) on the device: the normal equations, the elimination, the back
    substitution, phi (R x d x k binary64) to the host address phi;
    synchronizes. l1_mode (xtrees/agnostic_l1.mojo KL1_*; one compare a
    chunk), l1_limit, l1_word: the feature selection, `_kselect_core`."""
    if l1_mode != KL1_NONE and d > 1:
        _kselect_core(ctx, mk, ey, dfx, dnull, phi, R, d, k, m, l1_mode, l1_limit, bitcast[DType.uint64](Int64(l1_word)))
        return
    var q = d - 1
    var dA = ctx.enqueue_create_buffer[DType.uint64](max(R * q * q, 1))
    var dB = ctx.enqueue_create_buffer[DType.uint64](max(R * q * k, 1))
    var p0 = ctx.enqueue_create_buffer[DType.int32](max(R * q, 1))
    var p1 = ctx.enqueue_create_buffer[DType.int32](max(R * q, 1))
    var sol = ctx.enqueue_create_buffer[DType.uint64](max(R * k * q, 1))
    var dphi = ctx.enqueue_create_buffer[DType.uint64](R * d * k)
    if q > 0:
        ctx.enqueue_function[gram_kernel](
            Int64(R * q * q), Int32(d), Int32(m), mk.masks.unsafe_ptr(), mk.w.unsafe_ptr(), dA.unsafe_ptr(),
            p0.unsafe_ptr(), grid_dim=_blocks(R * q * q), block_dim=AGN_TPB,
        )
        ctx.enqueue_function[rhs_kernel](
            Int64(R * q * k), Int32(d), Int32(m), Int32(k), mk.masks.unsafe_ptr(), mk.w.unsafe_ptr(),
            ey, dfx, dnull, dB.unsafe_ptr(), grid_dim=_blocks(R * q * k), block_dim=AGN_TPB,
        )
    var pa = p0.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pb = p1.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var in0 = True
    for col in range(q):
        var pin = pa if in0 else pb
        var pout = pb if in0 else pa
        ctx.enqueue_function[pivot_kernel](Int64(R), Int32(q), Int32(col), dA.unsafe_ptr(), pin, pout,
                                           grid_dim=_blocks(R), block_dim=AGN_TPB)
        var nr = q - 1 - col
        var units = R * nr * (nr + k)
        if units > 0:
            ctx.enqueue_function[elim_kernel](Int64(units), Int32(q), Int32(k), Int32(col), dA.unsafe_ptr(),
                                              dB.unsafe_ptr(), pout, grid_dim=_blocks(units), block_dim=AGN_TPB)
        in0 = not in0
    var pfin = pa if in0 else pb
    ctx.enqueue_function[back_kernel](
        Int64(R * k), Int32(d), Int32(k), dA.unsafe_ptr(), dB.unsafe_ptr(), pfin, dfx,
        dnull, sol.unsafe_ptr(), dphi.unsafe_ptr(), grid_dim=_blocks(R * k), block_dim=AGN_TPB,
    )
    _values_out(ctx, phi, dphi)
    ctx.synchronize()
    _ = dA^
    _ = dB^
    _ = p0^
    _ = p1^
    _ = sol^
    _ = dphi^


def _fx_dev(ctx: DeviceContext, fx: Int, R: Int, k: Int, link: Bool,
            mut dfx32: DeviceBuffer[DType.float32], mut dfx: DeviceBuffer[DType.uint64]) raises:
    """The rows' own outputs (Float32 R x k at host address fx, or in the
    slot a negative fx names) as linked binary64 on the device."""
    fold_x_fill(ctx, dfx32.create_sub_buffer[DType.float32](0, R * k), fx, R * k)
    ctx.enqueue_function[fx_kernel](Int64(R * k), dfx32.unsafe_ptr(), dfx.unsafe_ptr(), grid_dim=_blocks(R * k),
                                    block_dim=AGN_TPB)
    if link:
        ctx.enqueue_function[logit_kernel](Int64(R * k), dfx.unsafe_ptr(), grid_dim=_blocks(R * k), block_dim=AGN_TPB)


def kshap_solve(yout: Int, fx: Int, fnull: Int, size_off: Int, size_w: Int, cdf: Int, phi: Int, R: Int, nb: Int,
                d: Int, k: Int, m: Int, nfixed: Int, nfull: Int, npaired: Int, L: Int, seed: Int, row0: Int,
                wrand: UInt64, link: Bool, l1_mode: Int = 0, l1_limit: Int = 0, l1_word: Int = 0) raises:
    """phi (R x d x k binary64) of the chunk from the model outputs `out` of
    its synthetic rows, `fx` of its own rows (Float32 R x k) and the linked
    background value `fnull` (binary64 k)."""
    if R <= 0:
        return
    var ctx = _ctx()
    var mk = _Masks(ctx, size_off, size_w, cdf, R, d, m, nfixed, nfull, npaired, L, seed, row0, wrand)
    var dout = _rows_f32(ctx, yout, R * m * nb * k)
    var ey = ctx.enqueue_create_buffer[DType.uint64](max(R * m * k, 1))
    if R * m * k > 0:
        ctx.enqueue_function[mean_kernel](
            Int64(R * m * k), Int32(nb), Int32(k), dout.unsafe_ptr(), ey.unsafe_ptr(),
            grid_dim=_blocks(R * m * k), block_dim=AGN_TPB,
        )
        if link:
            ctx.enqueue_function[logit_kernel](Int64(R * m * k), ey.unsafe_ptr(), grid_dim=_blocks(R * m * k),
                                               block_dim=AGN_TPB)
    var dfx32 = ctx.enqueue_create_buffer[DType.float32](max(R * k, 1))
    var dfx = ctx.enqueue_create_buffer[DType.uint64](max(R * k, 1))
    _fx_dev(ctx, fx, R, k, link, dfx32, dfx)
    var dnull = _up_u64(ctx, fnull, k)
    _ksolve_core(ctx, mk, ey.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                 dfx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                 dnull.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), phi, R, d, k, m,
                 l1_mode, l1_limit, l1_word)
    _ = mk^
    _ = dout^
    _ = ey^
    _ = dfx32^
    _ = dfx^
    _ = dnull^


def kshap_means(yout: Int, ey: Int, R: Int, nb: Int, k: Int, m: Int, link: Bool) raises:
    """MOJOLEARN_KSHAP_FAST_BATCH: a chunk's (linked) background means ey
    (binary64 R x m x k, to the host address ey) from the model outputs of
    its synthetic rows; `kshap_solve`'s first stage, the same words."""
    var total = R * m * k
    if total <= 0:
        return
    var ctx = _ctx()
    var dout = _rows_f32(ctx, yout, R * m * nb * k)
    var dey = ctx.enqueue_create_buffer[DType.uint64](total)
    ctx.enqueue_function[mean_kernel](Int64(total), Int32(nb), Int32(k), dout.unsafe_ptr(), dey.unsafe_ptr(),
                                      grid_dim=_blocks(total), block_dim=AGN_TPB)
    if link:
        ctx.enqueue_function[logit_kernel](Int64(total), dey.unsafe_ptr(), grid_dim=_blocks(total), block_dim=AGN_TPB)
    ctx.enqueue_copy(dst_ptr=U64P(unsafe_from_address=ey), src_buf=dey)
    ctx.synchronize()
    _ = dout^
    _ = dey^


def kshap_solve_ey(ey: Int, fx: Int, fnull: Int, size_off: Int, size_w: Int, cdf: Int, phi: Int, R: Int, d: Int,
                   k: Int, m: Int, nfixed: Int, nfull: Int, npaired: Int, L: Int, seed: Int, row0: Int,
                   wrand: UInt64, link: Bool, l1_mode: Int = 0, l1_limit: Int = 0, l1_word: Int = 0) raises:
    """MOJOLEARN_KSHAP_FAST_BATCH: `kshap_solve` from the rows' background
    means (`kshap_means`, binary64 R x m x k at host address ey) over a
    batch of R rows starting at row0: one pivot/elimination sweep for all
    of them."""
    if R <= 0:
        return
    var ctx = _ctx()
    var mk = _Masks(ctx, size_off, size_w, cdf, R, d, m, nfixed, nfull, npaired, L, seed, row0, wrand)
    var dey = _up_u64(ctx, ey, R * m * k)
    var dfx32 = ctx.enqueue_create_buffer[DType.float32](max(R * k, 1))
    var dfx = ctx.enqueue_create_buffer[DType.uint64](max(R * k, 1))
    _fx_dev(ctx, fx, R, k, link, dfx32, dfx)
    var dnull = _up_u64(ctx, fnull, k)
    _ksolve_core(ctx, mk, dey.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                 dfx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                 dnull.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), phi, R, d, k, m,
                 l1_mode, l1_limit, l1_word)
    _ = mk^
    _ = dey^
    _ = dfx32^
    _ = dfx^
    _ = dnull^


def _perms(ctx: DeviceContext, R: Int, d: Int, np: Int, seed: Int, row0: Int,
           mut perm: DeviceBuffer[DType.int32], mut inv: DeviceBuffer[DType.int32]) raises:
    ctx.enqueue_function[perm_kernel](
        Int64(R * np), Int32(d), Int32(np), Int64(seed), Int64(row0), perm.unsafe_ptr(), inv.unsafe_ptr(),
        grid_dim=_blocks(R * np), block_dim=AGN_TPB,
    )


def pshap_synth(x: Int, bg: Int, syn: Int, R: Int, nb: Int, d: Int, np: Int, seed: Int, row0: Int) raises:
    """The chunk's synthetic rows ((row, permutation, coalition, background
    row) x d)."""
    var total = R * np * (2 * d + 1) * nb * d
    if total <= 0:
        return
    var ctx = _ctx()
    var perm = ctx.enqueue_create_buffer[DType.int32](R * np * d)
    var inv = ctx.enqueue_create_buffer[DType.int32](R * np * d)
    _perms(ctx, R, d, np, seed, row0, perm, inv)
    var dx = _rows_f32(ctx, x, R * d)
    var dbg = _rows_f32(ctx, bg, nb * d)
    comptime if _AGN_SYN_POOL:
        var ps = _pool_syn(ctx, total)
        ctx.enqueue_function[psynth_kernel](
            Int64(total), Int32(nb), Int32(d), Int32(np), dx.unsafe_ptr(), dbg.unsafe_ptr(), inv.unsafe_ptr(),
            ps, grid_dim=_blocks(total), block_dim=AGN_TPB,
        )
        _pool_give(ctx, syn, total)
    else:
        var dsyn = ctx.enqueue_create_buffer[DType.float32](total)
        ctx.enqueue_function[psynth_kernel](
            Int64(total), Int32(nb), Int32(d), Int32(np), dx.unsafe_ptr(), dbg.unsafe_ptr(), inv.unsafe_ptr(),
            dsyn.unsafe_ptr(), grid_dim=_blocks(total), block_dim=AGN_TPB,
        )
        fold_x_emit(ctx, dsyn, syn, total)  # (waits)
        _ = dsyn^
    _ = perm^
    _ = inv^
    _ = dx^
    _ = dbg^


def pshap_values(yout: Int, phi: Int, R: Int, nb: Int, d: Int, k: Int, np: Int, seed: Int, row0: Int) raises:
    """phi (R x d x k binary64) from the model outputs of the chunk's
    synthetic rows."""
    var mm = np * (2 * d + 1)
    if R * d * k <= 0 or mm <= 0:
        return
    var ctx = _ctx()
    var perm = ctx.enqueue_create_buffer[DType.int32](R * np * d)
    var inv = ctx.enqueue_create_buffer[DType.int32](R * np * d)
    _perms(ctx, R, d, np, seed, row0, perm, inv)
    var dout = _rows_f32(ctx, yout, R * mm * nb * k)
    var ey = ctx.enqueue_create_buffer[DType.uint64](R * mm * k)
    ctx.enqueue_function[mean_kernel](
        Int64(R * mm * k), Int32(nb), Int32(k), dout.unsafe_ptr(), ey.unsafe_ptr(),
        grid_dim=_blocks(R * mm * k), block_dim=AGN_TPB,
    )
    var dphi = ctx.enqueue_create_buffer[DType.uint64](R * d * k)
    ctx.enqueue_function[marginal_kernel](
        Int64(R * d * k), Int32(d), Int32(k), Int32(np), inv.unsafe_ptr(), ey.unsafe_ptr(), dphi.unsafe_ptr(),
        grid_dim=_blocks(R * d * k), block_dim=AGN_TPB,
    )
    _values_out(ctx, phi, dphi)
    ctx.synchronize()
    _ = perm^
    _ = inv^
    _ = dout^
    _ = ey^
    _ = dphi^


def bg_mean(y: Int, res: Int, m: Int, nb: Int, k: Int) raises:
    """`block_mean` on the device: res (binary64 m x k) = the means over nb
    consecutive rows of y (Float32 (m nb) x k)."""
    if m * k <= 0:
        return
    var ctx = _ctx()
    var dy = _up_f32(ctx, y, m * nb * k)
    var dr = ctx.enqueue_create_buffer[DType.uint64](m * k)
    ctx.enqueue_function[mean_kernel](Int64(m * k), Int32(nb), Int32(k), dy.unsafe_ptr(), dr.unsafe_ptr(),
                                      grid_dim=_blocks(m * k), block_dim=AGN_TPB)
    ctx.enqueue_copy(dst_ptr=U64P(unsafe_from_address=res), src_buf=dr)
    ctx.synchronize()
    _ = dy^
    _ = dr^


# ------------------------------------------- MOJOLEARN_IDN_SHAP_DEVICE_MODEL
def model_kernel[RF_INPUT: Bool, PERM: Bool](total: Int64, nb: Int32, d: Int32, mc: Int32, k: Int32, trees: Int32,
                                             off: I32P, col: I32P, thr: F32P, left: I32P, leaf: F32P, x: F32P,
                                             bg: F32P, sel: I32P, y: F32P):
    """One thread per synthetic row: the forest on it (`agn_model_unit`)."""
    var t = _t0()
    while t < Int(total):
        agn_model_unit[RF_INPUT, PERM](t, Int(nb), Int(d), Int(mc), Int(k), Int(trees), off, col, thr, left, leaf,
                                       x, bg, sel, y)
        t += _stride()


def nonfinite_kernel(total: Int64, v: F32P, flag: I32P):
    """flag[0] = 1 when any of v's first `total` values is inf or NaN
    (core/forest_inference.mojo `forest_nonfinite_kernel`'s predicate; every
    writer stores the same 1, so the flag has no order)."""
    var t = _t0()
    while t < Int(total):
        if (bitcast[DType.uint32](v[unsafe_offset=t]) & UInt32(0x7f800000)) == UInt32(0x7f800000):
            flag[unsafe_offset=0] = Int32(1)
        t += _stride()


def model_check_kernel(trees: Int32, nodes: Int32, d: Int32, off: I32P, col: I32P, left: I32P, flag: I32P):
    """`model_load`'s bounds walk (lane/review-fixes). Index t < trees: tree
    t's offsets (flag[0] = 1 unless 0 <= off[t] < off[t + 1] <= nodes).
    Index trees + i: node i, its tree found by a binary search over the
    offsets (in bounds whatever they hold; its answer counts only when
    flag[0] stays 0); flag[1] = 1 when a split node's local child or feature
    is out of range. Every writer stores the same 1, so no order."""
    var nt = Int(trees)
    var nn = Int(nodes)
    var t = _t0()
    while t < nt + nn:
        if t < nt:
            var base = Int(off[unsafe_offset=t])
            var end = Int(off[unsafe_offset=t + 1])
            if base < 0 or end <= base or end > nn:
                flag[unsafe_offset=0] = Int32(1)
        else:
            var i = t - nt
            var lo = 0
            var hi = nt - 1
            while lo < hi:
                var mid = (lo + hi + 1) // 2
                if Int(off[unsafe_offset=mid]) <= i:
                    lo = mid
                else:
                    hi = mid - 1
            var base = Int(off[unsafe_offset=lo])
            var end = Int(off[unsafe_offset=lo + 1])
            var child = Int(left[unsafe_offset=i])
            if child != -1:
                var f = Int(col[unsafe_offset=i])
                if child < 0 or child + 1 >= end - base or f < 0 or f >= Int(d):
                    flag[unsafe_offset=1] = Int32(1)
        t += _stride()


def _up_i32(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    var b = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    if n > 0:
        ctx.enqueue_copy(dst_buf=b.create_sub_buffer[DType.int32](0, n), src_ptr=I32P(unsafe_from_address=addr))
    return b^


struct _AgnModel(Defaultable, Movable):
    """The explained forest and the background on the device, for one
    `shap_values` call (`model_load` .. `model_release`). One per tier (its
    buffers belong to that tier's device context)."""
    var off: Optional[DeviceBuffer[DType.int32]]
    var col: Optional[DeviceBuffer[DType.int32]]
    var thr: Optional[DeviceBuffer[DType.float32]]
    var left: Optional[DeviceBuffer[DType.int32]]
    var leaf: Optional[DeviceBuffer[DType.float32]]
    var bg: Optional[DeviceBuffer[DType.float32]]
    var trees: Int
    var k: Int
    var d: Int
    var nb: Int
    var rf_input: Bool
    var loaded: Bool

    def __init__(out self):
        self.off = Optional[DeviceBuffer[DType.int32]]()
        self.col = Optional[DeviceBuffer[DType.int32]]()
        self.thr = Optional[DeviceBuffer[DType.float32]]()
        self.left = Optional[DeviceBuffer[DType.int32]]()
        self.leaf = Optional[DeviceBuffer[DType.float32]]()
        self.bg = Optional[DeviceBuffer[DType.float32]]()
        self.trees = 0
        self.k = 0
        self.d = 0
        self.nb = 0
        self.rf_input = False
        self.loaded = False


comptime _AGN_MODEL_NAME = (
    "MojolearnXTreesAgnosticModelIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnXTreesAgnosticModelFastV1"
)
comptime AGN_MODEL = SharedSlot[_AgnModel, _AGN_MODEL_NAME]


def model_release() raises:
    """Frees the device forest and background (the explainers call it when
    `shap_values` ends). Every user synchronizes before returning, so
    nothing in flight reads the buffers."""
    var slot = AGN_MODEL.get_or_create_ptr()
    slot[].off = Optional[DeviceBuffer[DType.int32]]()
    slot[].col = Optional[DeviceBuffer[DType.int32]]()
    slot[].thr = Optional[DeviceBuffer[DType.float32]]()
    slot[].left = Optional[DeviceBuffer[DType.int32]]()
    slot[].leaf = Optional[DeviceBuffer[DType.float32]]()
    slot[].bg = Optional[DeviceBuffer[DType.float32]]()
    slot[].loaded = False


def model_load(off: Int, col: Int, thr: Int, left: Int, leaf: Int, bg: Int, trees: Int, nodes: Int, k: Int, d: Int,
               nb: Int, rf_input: Bool) raises:
    """Uploads a flat forest (offsets Int32 trees + 1, feature ids Int32
    nodes, thresholds Float32 nodes, local left children Int32 nodes, leaf
    values Float32 nodes x k) and the background (Float32 nb x d). The
    caller hands the snapshot the forest's own predict validated (acyclic,
    finite); `model_check_kernel` re-checks on the device only what keeps
    a kernel in bounds. Synchronizes, so the host arrays need
    not outlive the call."""
    if trees < 1 or nodes < 1 or k < 1 or d < 1 or nb < 1:
        raise Error("x_trees_agn_model_load: needs trees, nodes, outputs, features and background rows")
    if nodes > 2147483647 // k or nb > 2147483647 // d:
        raise Error("x_trees_agn_model_load: element counts exceed Int32 range")
    var po = I32P(unsafe_from_address=off)
    if Int(po[unsafe_offset=0]) != 0 or Int(po[unsafe_offset=trees]) != nodes:
        raise Error("x_trees_agn_model_load: offsets must cover all nodes")
    model_release()
    var ctx = _ctx()
    var slot = AGN_MODEL.get_or_create_ptr()
    slot[].off = _up_i32(ctx, off, trees + 1)
    slot[].col = _up_i32(ctx, col, nodes)
    slot[].thr = _up_f32(ctx, thr, nodes)
    slot[].left = _up_i32(ctx, left, nodes)
    slot[].leaf = _up_f32(ctx, leaf, nodes * k)
    slot[].bg = _rows_f32(ctx, bg, nb * d)
    # lane/review-fixes: the bounds walk over every tree and node runs on
    # the device on the uploaded forest (was a serial host loop per call):
    # one thread per tree and per node, two flags read back.
    var dflag = ctx.enqueue_create_buffer[DType.int32](2)
    var hflag = ctx.enqueue_create_host_buffer[DType.int32](2)
    ctx.enqueue_memset(dflag, Int32(0))
    ctx.enqueue_function[model_check_kernel](
        Int32(trees), Int32(nodes), Int32(d),
        I32P(unsafe_from_address=Int(slot[].off.value().unsafe_ptr())),
        I32P(unsafe_from_address=Int(slot[].col.value().unsafe_ptr())),
        I32P(unsafe_from_address=Int(slot[].left.value().unsafe_ptr())),
        dflag.unsafe_ptr(),
        grid_dim=_blocks(trees + nodes), block_dim=AGN_TPB,
    )
    ctx.enqueue_copy(dst_ptr=hflag.unsafe_ptr(), src_buf=dflag)
    ctx.synchronize()
    var bad_off = hflag.unsafe_ptr().unsafe_load(0) != Int32(0)
    var bad_idx = hflag.unsafe_ptr().unsafe_load(1) != Int32(0)
    _ = dflag^
    _ = hflag^
    if bad_off:
        model_release()
        raise Error("x_trees_agn_model_load: offsets must be strictly increasing")
    if bad_idx:
        model_release()
        raise Error("x_trees_agn_model_load: feature/child index out of bounds")
    slot[].trees = trees
    slot[].k = k
    slot[].d = d
    slot[].nb = nb
    slot[].rf_input = rf_input
    slot[].loaded = True


def _model_need(nb: Int, d: Int, k: Int, who: String) raises:
    """Refuses a call that does not match the loaded model's shapes."""
    var slot = AGN_MODEL.get_or_create_ptr()
    if not slot[].loaded:
        raise Error(who + ": no model loaded (x_trees_agn_model_load)")
    if slot[].nb != nb or slot[].d != d or slot[].k != k:
        raise Error(who + ": background rows/features/outputs differ from the loaded model")


def _model_launch(ctx: DeviceContext, perm: Bool, total: Int, d: Int, mc: Int, x: F32P, sel: I32P, y: F32P,
                  flag: I32P) raises:
    """The loaded forest on `total` synthetic rows of a chunk into y (total
    x k), then the finiteness scan of y (the forest predict's output
    check) into flag."""
    if total <= 0:
        return
    var slot = AGN_MODEL.get_or_create_ptr()
    var nb = slot[].nb
    var k = slot[].k
    var trees = slot[].trees
    var off = I32P(unsafe_from_address=Int(slot[].off.value().unsafe_ptr()))
    var col = I32P(unsafe_from_address=Int(slot[].col.value().unsafe_ptr()))
    var thr = F32P(unsafe_from_address=Int(slot[].thr.value().unsafe_ptr()))
    var left = I32P(unsafe_from_address=Int(slot[].left.value().unsafe_ptr()))
    var leaf = F32P(unsafe_from_address=Int(slot[].leaf.value().unsafe_ptr()))
    var bg = F32P(unsafe_from_address=Int(slot[].bg.value().unsafe_ptr()))
    if slot[].rf_input:
        if perm:
            ctx.enqueue_function[model_kernel[True, True]](
                Int64(total), Int32(nb), Int32(d), Int32(mc), Int32(k), Int32(trees), off, col, thr, left, leaf,
                x, bg, sel, y, grid_dim=_blocks(total), block_dim=AGN_TPB,
            )
        else:
            ctx.enqueue_function[model_kernel[True, False]](
                Int64(total), Int32(nb), Int32(d), Int32(mc), Int32(k), Int32(trees), off, col, thr, left, leaf,
                x, bg, sel, y, grid_dim=_blocks(total), block_dim=AGN_TPB,
            )
    else:
        if perm:
            ctx.enqueue_function[model_kernel[False, True]](
                Int64(total), Int32(nb), Int32(d), Int32(mc), Int32(k), Int32(trees), off, col, thr, left, leaf,
                x, bg, sel, y, grid_dim=_blocks(total), block_dim=AGN_TPB,
            )
        else:
            ctx.enqueue_function[model_kernel[False, False]](
                Int64(total), Int32(nb), Int32(d), Int32(mc), Int32(k), Int32(trees), off, col, thr, left, leaf,
                x, bg, sel, y, grid_dim=_blocks(total), block_dim=AGN_TPB,
            )
    ctx.enqueue_function[nonfinite_kernel](Int64(total * k), y, flag, grid_dim=_blocks(total * k),
                                           block_dim=AGN_TPB)


def kshap_solve_model(x: Int, fx: Int, fnull: Int, size_off: Int, size_w: Int, cdf: Int, phi: Int, R: Int, nb: Int,
                      d: Int, k: Int, m: Int, nfixed: Int, nfull: Int, npaired: Int, L: Int, seed: Int, row0: Int,
                      wrand: UInt64, link: Bool, l1_mode: Int = 0, l1_limit: Int = 0, l1_word: Int = 0) raises:
    """`kshap_synth` + the model + `kshap_solve` for a chunk, on the device:
    phi (R x d x k binary64, to the host address phi) from the rows x
    (Float32 R x d), their own outputs fx (Float32 R x k) and the linked
    background value fnull (binary64 k), over the loaded forest and
    background. Refuses non-finite rows or outputs as the forest's predict
    does."""
    if R <= 0:
        return
    _model_need(nb, d, k, "x_trees_kshap_solve_model")
    var ctx = _ctx()
    var mk = _Masks(ctx, size_off, size_w, cdf, R, d, m, nfixed, nfull, npaired, L, seed, row0, wrand)
    var dx = _rows_f32(ctx, x, R * d)
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    var pflag = flag.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pdx = dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[nonfinite_kernel](Int64(R * d), pdx, pflag, grid_dim=_blocks(R * d), block_dim=AGN_TPB)
    var total = R * m * nb
    var dout = ctx.enqueue_create_buffer[DType.float32](max(total * k, 1))
    var ey = ctx.enqueue_create_buffer[DType.uint64](max(R * m * k, 1))
    if total > 0:
        _model_launch(ctx, False, total, d, m, pdx, mk.masks.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                      dout.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), pflag)
        ctx.enqueue_function[mean_kernel](
            Int64(R * m * k), Int32(nb), Int32(k), dout.unsafe_ptr(), ey.unsafe_ptr(),
            grid_dim=_blocks(R * m * k), block_dim=AGN_TPB,
        )
        if link:
            ctx.enqueue_function[logit_kernel](Int64(R * m * k), ey.unsafe_ptr(), grid_dim=_blocks(R * m * k),
                                               block_dim=AGN_TPB)
    var hflag = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=hflag.unsafe_ptr(), src_buf=flag)
    var dfx32 = ctx.enqueue_create_buffer[DType.float32](max(R * k, 1))
    var dfx = ctx.enqueue_create_buffer[DType.uint64](max(R * k, 1))
    _fx_dev(ctx, fx, R, k, link, dfx32, dfx)
    var dnull = _up_u64(ctx, fnull, k)
    _ksolve_core(ctx, mk, ey.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                 dfx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                 dnull.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), phi, R, d, k, m,
                 l1_mode, l1_limit, l1_word)
    var bad = hflag.unsafe_ptr().unsafe_load(0) != Int32(0)
    _ = hflag^
    _ = flag^
    _ = mk^
    _ = dx^
    _ = dout^
    _ = ey^
    _ = dfx32^
    _ = dfx^
    _ = dnull^
    if bad:
        raise Error("resident forest requires finite Float32 values")


def pshap_values_model(x: Int, phi: Int, R: Int, nb: Int, d: Int, k: Int, np: Int, seed: Int,
                       row0: Int) raises:
    """`pshap_synth` + the model + `pshap_values` for a chunk, on the device:
    phi (R x d x k binary64, to the host address phi) from the rows x
    (Float32 R x d), over the loaded forest and background. Refuses
    non-finite rows or outputs as the forest's predict does."""
    var mm = np * (2 * d + 1)
    if R * d * k <= 0 or mm <= 0:
        return
    _model_need(nb, d, k, "x_trees_pshap_values_model")
    var ctx = _ctx()
    var perm = ctx.enqueue_create_buffer[DType.int32](R * np * d)
    var inv = ctx.enqueue_create_buffer[DType.int32](R * np * d)
    _perms(ctx, R, d, np, seed, row0, perm, inv)
    var dx = _rows_f32(ctx, x, R * d)
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    var pflag = flag.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pdx = dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[nonfinite_kernel](Int64(R * d), pdx, pflag, grid_dim=_blocks(R * d), block_dim=AGN_TPB)
    var total = R * mm * nb
    var dout = ctx.enqueue_create_buffer[DType.float32](total * k)
    _model_launch(ctx, True, total, d, np, pdx, inv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                  dout.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), pflag)
    var ey = ctx.enqueue_create_buffer[DType.uint64](R * mm * k)
    ctx.enqueue_function[mean_kernel](
        Int64(R * mm * k), Int32(nb), Int32(k), dout.unsafe_ptr(), ey.unsafe_ptr(),
        grid_dim=_blocks(R * mm * k), block_dim=AGN_TPB,
    )
    var dphi = ctx.enqueue_create_buffer[DType.uint64](R * d * k)
    ctx.enqueue_function[marginal_kernel](
        Int64(R * d * k), Int32(d), Int32(k), Int32(np), inv.unsafe_ptr(), ey.unsafe_ptr(), dphi.unsafe_ptr(),
        grid_dim=_blocks(R * d * k), block_dim=AGN_TPB,
    )
    var hflag = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=hflag.unsafe_ptr(), src_buf=flag)
    _values_out(ctx, phi, dphi)
    ctx.synchronize()
    var bad = hflag.unsafe_ptr().unsafe_load(0) != Int32(0)
    _ = hflag^
    _ = flag^
    _ = perm^
    _ = inv^
    _ = dx^
    _ = dout^
    _ = ey^
    _ = dphi^
    if bad:
        raise Error("resident forest requires finite Float32 values")


struct _Delta(Movable):
    """MOJOLEARN_PSHAP_DELTA: a chunk's permutations and its varying-row
    index on the device. idx[(group, r)] = the compact row, or -1 when the
    row repeats its predecessor's; src[compact row] = (group, r); `total`
    = the compact rows (one small download, the only sync before the
    synthetic rows are sized)."""
    var perm: DeviceBuffer[DType.int32]
    var inv: DeviceBuffer[DType.int32]
    var dx: DeviceBuffer[DType.float32]
    var dbg: DeviceBuffer[DType.float32]
    var cnt: DeviceBuffer[DType.int64]
    var sa: DeviceBuffer[DType.int64]
    var sb: DeviceBuffer[DType.int64]
    var idx: DeviceBuffer[DType.int64]
    var src: DeviceBuffer[DType.int64]
    var total: Int

    def __init__(out self, ctx: DeviceContext, x: Int, bg: Int, tot: Int, R: Int, nb: Int, d: Int, np: Int,
                 seed: Int, row0: Int) raises:
        var G = R * np * (2 * d + 1)
        var perm = ctx.enqueue_create_buffer[DType.int32](R * np * d)
        var inv = ctx.enqueue_create_buffer[DType.int32](R * np * d)
        _perms(ctx, R, d, np, seed, row0, perm, inv)
        var dx = _rows_f32(ctx, x, R * d)
        var dbg = _rows_f32(ctx, bg, nb * d)
        var cnt = ctx.enqueue_create_buffer[DType.int64](G)
        var sa = ctx.enqueue_create_buffer[DType.int64](G)
        var sb = ctx.enqueue_create_buffer[DType.int64](G)
        var idx = ctx.enqueue_create_buffer[DType.int64](G * nb)
        var src = ctx.enqueue_create_buffer[DType.int64](G * nb)
        ctx.enqueue_function[dcount_kernel](
            Int64(G), Int32(nb), Int32(d), Int32(np), dx.unsafe_ptr(), dbg.unsafe_ptr(), perm.unsafe_ptr(),
            cnt.unsafe_ptr(), grid_dim=_blocks(G), block_dim=AGN_TPB,
        )
        # inclusive prefix sum of the group counts: ceil(log2 G) parallel
        # steps between two buffers (the first launch copies the counts)
        var pa = sa.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pb = sb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[scan_kernel](Int64(G), Int64(G), cnt.unsafe_ptr(), pa, grid_dim=_blocks(G),
                                          block_dim=AGN_TPB)
        var in_a = True
        var off = 1
        while off < G:
            var pin = pa if in_a else pb
            var pout = pb if in_a else pa
            ctx.enqueue_function[scan_kernel](Int64(G), Int64(off), pin, pout, grid_dim=_blocks(G),
                                              block_dim=AGN_TPB)
            in_a = not in_a
            off *= 2
        var incl = pa if in_a else pb
        ctx.enqueue_function[dindex_kernel](
            Int64(G * nb), Int32(nb), Int32(d), Int32(np), dx.unsafe_ptr(), dbg.unsafe_ptr(), perm.unsafe_ptr(),
            incl, cnt.unsafe_ptr(), idx.unsafe_ptr(), src.unsafe_ptr(), grid_dim=_blocks(G * nb), block_dim=AGN_TPB,
        )
        if in_a:
            ctx.enqueue_copy(dst_ptr=I64P(unsafe_from_address=tot), src_buf=sa.create_sub_buffer[DType.int64](G - 1, 1))
        else:
            ctx.enqueue_copy(dst_ptr=I64P(unsafe_from_address=tot), src_buf=sb.create_sub_buffer[DType.int64](G - 1, 1))
        ctx.synchronize()
        self.total = Int(I64P(unsafe_from_address=tot)[unsafe_offset=0])
        self.perm = perm^
        self.inv = inv^
        self.dx = dx^
        self.dbg = dbg^
        self.cnt = cnt^
        self.sa = sa^
        self.sb = sb^
        self.idx = idx^
        self.src = src^


struct _DeltaSlot(Defaultable, Movable):
    """SHAP_PERM_CACHE: the last `pshap_dsynth` chunk's `_Delta` and its key
    (x, bg, tot, R, nb, d, np, seed, row0)."""
    var dl: Optional[_Delta]
    var key: List[Int]

    def __init__(out self):
        self.dl = Optional[_Delta]()
        self.key = List[Int]()


comptime AGN_DELTA_SLOT = SharedSlot[_DeltaSlot, "MojolearnXTreesAgnosticDeltaFastV1"]


def _delta_key(x: Int, bg: Int, tot: Int, R: Int, nb: Int, d: Int, np: Int, seed: Int, row0: Int) -> List[Int]:
    return [x, bg, tot, R, nb, d, np, seed, row0]


def _delta_take(ctx: DeviceContext, x: Int, bg: Int, tot: Int, R: Int, nb: Int, d: Int, np: Int, seed: Int,
                row0: Int) raises -> _Delta:
    """SHAP_PERM_CACHE: the kept `_Delta` when its key matches (the slot is
    emptied either way), else a fresh one."""
    var slot = AGN_DELTA_SLOT.get_or_create_ptr()
    var hit = False
    if slot[].dl:
        hit = slot[].key == _delta_key(x, bg, tot, R, nb, d, np, seed, row0)
    if hit:
        slot[].key = List[Int]()
        return slot[].dl.take()
    slot[].dl = Optional[_Delta]()
    slot[].key = List[Int]()
    return _Delta(ctx, x, bg, tot, R, nb, d, np, seed, row0)


def pshap_dsynth(x: Int, bg: Int, syn: Int, tot: Int, R: Int, nb: Int, d: Int, np: Int, seed: Int,
                 row0: Int) raises:
    """MOJOLEARN_PSHAP_DELTA: the chunk's VARYING synthetic rows, in full
    (row, permutation, coalition, background row) order, to the host
    address syn (room for every row); their count to the host Int64 at
    tot."""
    if R * np * (2 * d + 1) * nb * d <= 0:
        return
    var ctx = _ctx()
    var dl = _Delta(ctx, x, bg, tot, R, nb, d, np, seed, row0)
    var total = dl.total * d
    if total > 0:
        var ps = _pool_syn(ctx, total)
        ctx.enqueue_function[dsynth_kernel](
            Int64(total), Int32(nb), Int32(d), Int32(np), dl.dx.unsafe_ptr(), dl.dbg.unsafe_ptr(),
            dl.inv.unsafe_ptr(), dl.src.unsafe_ptr(), ps, grid_dim=_blocks(total), block_dim=AGN_TPB,
        )
        _pool_give(ctx, syn, total)
    comptime if SHAP_PERM_CACHE:
        var slot = AGN_DELTA_SLOT.get_or_create_ptr()
        slot[].dl = Optional[_Delta](dl^)
        slot[].key = _delta_key(x, bg, tot, R, nb, d, np, seed, row0)
    else:
        _ = dl^


# TOMBSTONE: MOJOLEARN_PSHAP_FAST_OVERLAP (DROPPED-slower: permutation-shap taxi +26.6%, verdicts batch 6) deleted 2026-10-09
# on lane/owed-deletions-D1 (next chunk's delta rows + download overlapped with the model); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_PSHAP_FAST_OVERLAP.patch; record in docs/TOMBSTONES.md.


def pshap_dvalues(x: Int, bg: Int, yout: Int, phi: Int, tot: Int, R: Int, nb: Int, d: Int, k: Int, np: Int,
                  seed: Int, row0: Int) raises:
    """MOJOLEARN_PSHAP_DELTA: phi (R x d x k binary64) from the model
    outputs of the chunk's varying rows (`pshap_dsynth`'s order): every
    (coalition, background row) reads its latest varying predecessor's
    output, then `pshap_values`' means and marginals."""
    var mm = np * (2 * d + 1)
    if R * d * k <= 0 or mm <= 0:
        return
    var ctx = _ctx()
    var dl: _Delta
    comptime if SHAP_PERM_CACHE:
        dl = _delta_take(ctx, x, bg, tot, R, nb, d, np, seed, row0)
    else:
        dl = _Delta(ctx, x, bg, tot, R, nb, d, np, seed, row0)
    var G = R * mm
    var mp = ctx.enqueue_create_buffer[DType.int64](G * nb)
    ctx.enqueue_function[dmap_kernel](Int64(G * nb), Int32(nb), dl.idx.unsafe_ptr(), mp.unsafe_ptr(),
                                      grid_dim=_blocks(G * nb), block_dim=AGN_TPB)
    var dout = _rows_f32(ctx, yout, dl.total * k)
    var ey = ctx.enqueue_create_buffer[DType.uint64](G * k)
    ctx.enqueue_function[mmean_kernel](
        Int64(G * k), Int32(nb), Int32(k), dout.unsafe_ptr(), mp.unsafe_ptr(), ey.unsafe_ptr(),
        grid_dim=_blocks(G * k), block_dim=AGN_TPB,
    )
    var dphi = ctx.enqueue_create_buffer[DType.uint64](R * d * k)
    ctx.enqueue_function[marginal_kernel](
        Int64(R * d * k), Int32(d), Int32(k), Int32(np), dl.inv.unsafe_ptr(), ey.unsafe_ptr(), dphi.unsafe_ptr(),
        grid_dim=_blocks(R * d * k), block_dim=AGN_TPB,
    )
    _values_out(ctx, phi, dphi)
    ctx.synchronize()
    _ = dl^
    _ = mp^
    _ = dout^
    _ = ey^
    _ = dphi^


# ---- MOJOLEARN_IDN_PSHAP_RESIDENT (lane/neighbors-small-ports, idea D5) ----


def _lin_decision_one(x: F32P, i: Int, d: Int, wb: F32P, c: Int, link: Int) -> Float32:
    """x_linear/dispatch.mojo `decision_one`, statement for statement (the
    row fold `row_dot`, then `fa` with the intercept, then the link), so a
    linear model's output here is its predict's word."""
    var woff = c * (d + 1)
    var z = lin_fa(lin_row_dot(x, i, d, wb, woff), lin_ld(wb, woff + d))
    if link == 1:  # x_linear LINK_EXP
        return lin_fexp(z)
    if link == 2:  # x_linear LINK_SIGMOID
        return lin_ftz(lin_identical_sigmoid(z))
    return z


@always_inline
def _lin_cell[CELL: Int](x: F32P, i: Int, d: Int, wb: F32P, c: Int, word: Int, leaves: Int) -> Float32:
    """Score c of row i as the model's own predict writes it (xtrees/glue_abi.mojo AGN_LINK_*): the cell its matrix
    product runs on every column, then its own intercept statement. `word`: x_linear's link, or CONTRACT's leaf size.

      PINNED    core/pinned_nt_cell.mojo (its step repairs Apple's flush, which `row_dot`'s does not); the intercept
                flushed and added unless it is 0.0 (glm/p3_linear_impl.mojo `ols_predict_epilogue_kernel`,
                core/classical_host_predict.mojo `host_ols_predict_into`).
      QN        the same cell (glm/impl/qn/glm_base.mojo `linear_fwd`: gemv_n and gemm_nt); the intercept added as it
                is, in one rounding (`add_bias_kernel`, `add_bias_multi_kernel`; the host's `host_qn_decision_into`). A
                model without one holds 0.0 here, and 0.0 changes no score: the cell ends in +0.0, never -0.0.
      CONTRACT  gemm/fold_cell.mojo, the float32 product's one cell (solver/impl/functions/linear_reg.mojo
                `linear_reg_h`: its X' by columns and these rows name the same products in the same order); the
                intercept as it is unless it is 0.0 (`add_scalar_kernel`), told by its bits: Metal flushes a compare."""
    var woff = c * (d + 1)
    comptime if CELL == AGN_LINK_PINNED:
        var z = pinned_nt_cell(x, i * d, wb, woff, d)
        var b = lin_ld(wb, woff + d)
        if b != Float32(0.0):
            z = lin_fa(z, b)
        return z
    elif CELL == AGN_LINK_QN:
        var z = pinned_nt_cell(x, i * d, wb, woff, d)
        return lin_ftz(lin_mul_add(Float32(1.0), lin_ld(wb, woff + d), z))
    elif CELL == AGN_LINK_CONTRACT:
        var z = fold_cell[WordLoad, WordLoad](x, wb, UInt32(0), UInt32(0), i * d, 1, woff, 1, d, word, leaves, 0)
        var b = lin_ld(wb, woff + d)
        if (bitcast[DType.uint32](b) & UInt32(0x7FFFFFFF)) != UInt32(0):
            z = lin_ftz(z + b)
        return z
    else:
        return _lin_decision_one(x, i, d, wb, c, word)


def lin_decision_kernel[CELL: Int](x: F32P, wb: F32P, n: Int64, d: Int32, k: Int32, word: Int32, leaves: Int32,
                                   res: F32P):
    """The linear model's scores of resident rows (`_lin_cell`): one thread per (row, score), grid-strided (n may exceed
    a launch)."""
    var t = _t0()
    var total = Int(n) * Int(k)
    while t < total:
        var i = t // Int(k)
        var c = t % Int(k)
        res.unsafe_store(t, _lin_cell[CELL](x, i, Int(d), wb, c, Int(word), Int(leaves)))
        t += _stride()


def _lin_enqueue[CELL: Int](ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], mut wb: DeviceBuffer[DType.float32],
                            rows: Int, d: Int, k: Int, word: Int, leaves: Int,
                            mut res: DeviceBuffer[DType.float32]) raises:
    ctx.enqueue_function[lin_decision_kernel[CELL]](
        x.unsafe_ptr(), wb.unsafe_ptr(), Int64(rows), Int32(d), Int32(k), Int32(word), Int32(leaves), res.unsafe_ptr(),
        grid_dim=_blocks(rows * k), block_dim=AGN_TPB,
    )


def _lin_launch(ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], mut wb: DeviceBuffer[DType.float32], rows: Int,
                d: Int, k: Int, link: Int, mut res: DeviceBuffer[DType.float32]) raises:
    """The scores of the linear model `link` names on `rows` resident rows into res (rows x k): one launch, its cell
    chosen here, outside every thread's loop."""
    if link == AGN_LINK_PINNED:
        _lin_enqueue[AGN_LINK_PINNED](ctx, x, wb, rows, d, k, 0, 0, res)
    elif link == AGN_LINK_QN:
        _lin_enqueue[AGN_LINK_QN](ctx, x, wb, rows, d, k, 0, 0, res)
    elif link == AGN_LINK_CONTRACT:
        var part = contract_partition(d)
        _lin_enqueue[AGN_LINK_CONTRACT](ctx, x, wb, rows, d, k, part[0], part[1], res)
    else:
        _lin_enqueue[0](ctx, x, wb, rows, d, k, link, 0, res)


def lin_narrow_kernel(total: Int64, src: U64P, dst: F32P):
    var t = _t0()
    while t < Int(total):
        narrow_unit(t, src, dst)
        t += _stride()


def lin_label_kernel(n: Int64, fits: Int32, side: Int32, scores: F32P, labels: F32P, y: F32P):
    var i = _t0()
    while i < Int(n):
        lin_label_unit(i, Int(fits), side != 0, scores, labels, y)
        i += _stride()


struct _LinHead(Movable):
    """What a model with a head (xtrees/glue_abi.mojo AGN_HEAD_*) keeps on the device between its launches: the scores,
    LogisticRegression's binary64 probabilities, the label table, and the one-word buffers glm/py2mojo_rows.mojo
    `rows_kernel` takes for its other modes. The caller holds it until its wait."""
    var scores: DeviceBuffer[DType.float32]
    var words: DeviceBuffer[DType.uint64]
    var labels: DeviceBuffer[DType.float32]
    var none64: DeviceBuffer[DType.uint64]
    var none32: DeviceBuffer[DType.float32]
    var none8: DeviceBuffer[DType.uint8]

    def __init__(out self, ctx: DeviceContext, rows: Int, fits: Int, words: Int, labels: Int, n_labels: Int) raises:
        self.scores = ctx.enqueue_create_buffer[DType.float32](max(rows * fits, 1))
        self.words = ctx.enqueue_create_buffer[DType.uint64](max(words, 1))
        self.labels = _up_f32(ctx, labels, n_labels)
        self.none64 = ctx.enqueue_create_buffer[DType.uint64](1)
        self.none32 = ctx.enqueue_create_buffer[DType.float32](1)
        self.none8 = ctx.enqueue_create_buffer[DType.uint8](1)


def _lin_outputs(ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], mut wb: DeviceBuffer[DType.float32], rows: Int,
                 d: Int, k: Int, link: Int, fits: Int, head: Int, labels: Int, n_labels: Int,
                 mut res: DeviceBuffer[DType.float32]) raises -> Optional[_LinHead]:
    """The explained outputs of the linear model on `rows` resident rows into res (rows x k): its scores, then the row
    link or the label its own predict_proba or predict makes of them, by the kernels those run (the binary64
    probabilities of LogisticRegression rounded to float32, as the member route rounds them). No wait: the caller holds
    the answer until its own."""
    if head == AGN_HEAD_NONE:
        _lin_launch(ctx, x, wb, rows, d, k, link, res)
        return Optional[_LinHead]()
    var h = _LinHead(ctx, rows, fits, rows * k if head == AGN_HEAD_QN_PROBA else 1, labels, n_labels)
    _lin_launch(ctx, x, wb, rows, d, fits, link, h.scores)
    if head == AGN_HEAD_QN_PROBA:
        if fits == 1:
            ctx.enqueue_function[qn_sigmoid_kernel](h.scores.unsafe_ptr(), h.words.unsafe_ptr(), Int64(rows),
                                                    grid_dim=_blocks(rows), block_dim=AGN_TPB)
        else:
            ctx.enqueue_function[qn_softmax_kernel](h.scores.unsafe_ptr(), h.words.unsafe_ptr(), Int64(rows),
                                                    Int64(fits), grid_dim=_blocks(rows), block_dim=AGN_TPB)
        ctx.enqueue_function[lin_narrow_kernel](Int64(rows * k), h.words.unsafe_ptr(), res.unsafe_ptr(),
                                                grid_dim=_blocks(rows * k), block_dim=AGN_TPB)
    elif head == AGN_HEAD_SGD_PROBA or head == AGN_HEAD_LRCV_PROBA:
        var mode = ROWS_SGD_PROBA if head == AGN_HEAD_SGD_PROBA else ROWS_LRCV_PROBA
        ctx.enqueue_function[rows_kernel](
            Int32(mode), h.scores.unsafe_ptr(), h.none64.unsafe_ptr(), Int32(fits), Int64(rows), res.unsafe_ptr(),
            h.words.unsafe_ptr(), h.none32.unsafe_ptr(), UInt64(0), h.none8.unsafe_ptr(),
            grid_dim=_blocks(rows), block_dim=AGN_TPB,
        )
    else:
        ctx.enqueue_function[lin_label_kernel](
            Int64(rows), Int32(fits), Int32(1 if head == AGN_HEAD_SIDE else 0), h.scores.unsafe_ptr(),
            h.labels.unsafe_ptr(), res.unsafe_ptr(), grid_dim=_blocks(rows), block_dim=AGN_TPB,
        )
    return Optional[_LinHead](h^)


def pshap_values_linear(x: Int, bg: Int, wb: Int, phi: Int, R: Int, nb: Int, d: Int, k: Int, np: Int,
                        seed: Int, row0: Int, link: Int, fits: Int, head: Int, labels: Int, n_labels: Int) raises:
    """PSHAP_IDN_RESIDENT: `pshap_synth` + the linear model's predict +
    `pshap_values` for a chunk without leaving the device: x Float32 R x d,
    bg Float32 nb x d, wb Float32 fits x (d + 1) ([w | b] per score), phi
    binary64 R x d x k to the host address phi. bg and wb may name slots
    (`_rows_f32`). `link`, `fits`, `head`, `labels`: `_lin_outputs`."""
    var mm = np * (2 * d + 1)
    if R * d * k <= 0 or mm <= 0:
        return
    var rows = R * mm * nb
    var total = rows * d
    var ctx = _ctx()
    var perm = ctx.enqueue_create_buffer[DType.int32](R * np * d)
    var inv = ctx.enqueue_create_buffer[DType.int32](R * np * d)
    _perms(ctx, R, d, np, seed, row0, perm, inv)
    var dx = _rows_f32(ctx, x, R * d)
    var dbg = _rows_f32(ctx, bg, nb * d)
    var dwb = _rows_f32(ctx, wb, fits * (d + 1))
    var dsyn = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.enqueue_function[psynth_kernel](
        Int64(total), Int32(nb), Int32(d), Int32(np), dx.unsafe_ptr(), dbg.unsafe_ptr(), inv.unsafe_ptr(),
        dsyn.unsafe_ptr(), grid_dim=_blocks(total), block_dim=AGN_TPB,
    )
    var dout = ctx.enqueue_create_buffer[DType.float32](rows * k)
    var held = _lin_outputs(ctx, dsyn, dwb, rows, d, k, link, fits, head, labels, n_labels, dout)
    var ey = ctx.enqueue_create_buffer[DType.uint64](R * mm * k)
    ctx.enqueue_function[mean_kernel](
        Int64(R * mm * k), Int32(nb), Int32(k), dout.unsafe_ptr(), ey.unsafe_ptr(),
        grid_dim=_blocks(R * mm * k), block_dim=AGN_TPB,
    )
    var dphi = ctx.enqueue_create_buffer[DType.uint64](R * d * k)
    ctx.enqueue_function[marginal_kernel](
        Int64(R * d * k), Int32(d), Int32(k), Int32(np), inv.unsafe_ptr(), ey.unsafe_ptr(), dphi.unsafe_ptr(),
        grid_dim=_blocks(R * d * k), block_dim=AGN_TPB,
    )
    _values_out(ctx, phi, dphi)
    ctx.synchronize()
    _ = perm^
    _ = inv^
    _ = dx^
    _ = dbg^
    _ = dwb^
    _ = dsyn^
    _ = held^
    _ = dout^
    _ = ey^
    _ = dphi^


# ---- KernelExplainer over the resident linear block (lane vdf-explain, 2026-11-24) ----
# The KernelExplainer twin of `pshap_values_linear` (PSHAP_IDN_RESIDENT, same define, same tier): before, a
# KernelExplainer over this library's linear `link(X W^T + b)` took the member route on a GPU build, so each chunk
# built R m nb x d synthetic floats on the device, downloaded them, the member's predict uploaded them again, its
# outputs came back to the host and were uploaded once more for the means and the solve (and the explained rows'
# own outputs, fx, made a fourth crossing). Here the coalition masks, the synthetic rows, the linear decision on
# them and on the explained rows, the background means, the link, the weighted normal equations and their solve
# all run on the device; only the chunk's rows, the background, [w | b], the schedule and fnull go up and phi comes
# back. Same words as the member route: the same masks (`mask_kernel`), synthetic rows (`ksynth_kernel`), the
# member's own predict (`_lin_outputs`), the same mean, link, fx and
# solve kernels in the same order. The host column keeps the member route (the same decision statements on the
# host), so no column moves.


def kshap_solve_linear(x: Int, bg: Int, wb: Int, fnull: Int, size_off: Int, size_w: Int, cdf: Int, phi: Int,
                       R: Int, nb: Int, d: Int, k: Int, m: Int, nfixed: Int, nfull: Int, npaired: Int, L: Int,
                       seed: Int, row0: Int, wrand: UInt64, link: Bool, model_link: Int, fits: Int, head: Int,
                       labels: Int, n_labels: Int, l1_mode: Int = 0, l1_limit: Int = 0, l1_word: Int = 0) raises:
    """`kshap_synth` + the linear model's predict + `kshap_solve` for a chunk without leaving the device: x Float32
    R x d (the explained rows), bg Float32 nb x d, wb Float32 fits x (d + 1) ([w | b] per score), fnull binary64 k
    (the linked background value), phi binary64 R x d x k to the host address phi. bg and wb may name slots
    (`_rows_f32`). `link`: KernelExplainer's 'logit' link on the means and on fx; `model_link` (AGN_LINK_*), `fits`,
    `head`, `labels`: the model's own (`_lin_outputs`)."""
    if R <= 0:
        return
    var ctx = _ctx()
    var mk = _Masks(ctx, size_off, size_w, cdf, R, d, m, nfixed, nfull, npaired, L, seed, row0, wrand)
    var dx = _rows_f32(ctx, x, R * d)
    var dbg = _rows_f32(ctx, bg, nb * d)
    var dwb = _rows_f32(ctx, wb, fits * (d + 1))
    var rows = R * m * nb
    var total = rows * d
    var dsyn = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    var dout = ctx.enqueue_create_buffer[DType.float32](max(rows * k, 1))
    var ey = ctx.enqueue_create_buffer[DType.uint64](max(R * m * k, 1))
    var held = Optional[_LinHead]()
    if total > 0:
        ctx.enqueue_function[ksynth_kernel](
            Int64(total), Int32(nb), Int32(d), Int32(m), dx.unsafe_ptr(), dbg.unsafe_ptr(), mk.masks.unsafe_ptr(),
            dsyn.unsafe_ptr(), grid_dim=_blocks(total), block_dim=AGN_TPB,
        )
        held = _lin_outputs(ctx, dsyn, dwb, rows, d, k, model_link, fits, head, labels, n_labels, dout)
        ctx.enqueue_function[mean_kernel](
            Int64(R * m * k), Int32(nb), Int32(k), dout.unsafe_ptr(), ey.unsafe_ptr(),
            grid_dim=_blocks(R * m * k), block_dim=AGN_TPB,
        )
        if link:
            ctx.enqueue_function[logit_kernel](Int64(R * m * k), ey.unsafe_ptr(), grid_dim=_blocks(R * m * k),
                                               block_dim=AGN_TPB)
    # fx: the linear decision on the explained rows themselves (the member's `explained()` word), then the
    # binary64 widening and the link, as `_fx_dev` does for a host fx.
    var dfx32 = ctx.enqueue_create_buffer[DType.float32](max(R * k, 1))
    var dfx = ctx.enqueue_create_buffer[DType.uint64](max(R * k, 1))
    var held_fx = _lin_outputs(ctx, dx, dwb, R, d, k, model_link, fits, head, labels, n_labels, dfx32)
    ctx.enqueue_function[fx_kernel](Int64(R * k), dfx32.unsafe_ptr(), dfx.unsafe_ptr(), grid_dim=_blocks(R * k),
                                    block_dim=AGN_TPB)
    if link:
        ctx.enqueue_function[logit_kernel](Int64(R * k), dfx.unsafe_ptr(), grid_dim=_blocks(R * k), block_dim=AGN_TPB)
    var dnull = _up_u64(ctx, fnull, k)
    _ksolve_core(ctx, mk, ey.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                 dfx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                 dnull.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), phi, R, d, k, m,
                 l1_mode, l1_limit, l1_word)
    _ = mk^
    _ = dx^
    _ = dbg^
    _ = dwb^
    _ = dsyn^
    _ = held^
    _ = held_fx^
    _ = dout^
    _ = ey^
    _ = dfx32^
    _ = dfx^
    _ = dnull^
