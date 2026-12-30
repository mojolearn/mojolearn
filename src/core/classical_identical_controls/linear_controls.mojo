# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""C13-C28 classical IDENTICAL controls, folded to constants.

Every opt-in arm and `_OFF` rollback this file read was deleted 2026-11-15 (lane expdel2-06-base,
docs/TOMBSTONES.md): each name below is the constant of its kept default, still imported by the
code that used to branch on it. Numerical profiles are shared by the host and all three device columns.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

comptime CLASSICAL_IDN = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
# T.C13.only, measured source 6fe3cfce38fd (2026-10-07): remain opt-in/off.
# Full LassoCV Taxi/Istella, ElasticNetCV Taxi/Istella; candidate/baseline time
# ratios NVIDIA sm90: 4.0132/1.1120/0.7913/1.1144; AMD gfx942:
# 1.3997/1.1302/1.3511/1.0997. Both Taxi CV quality gates fail on both vendors.
# One excluded warmup + one scored sample per arm; same-arm NV/AMD outputs and
# complete declared model state match. Apple/host/PTX identity remains pending.
# Evidence: experiments/six_lane_integration/measurements/20261006/retained-pairs.json
# and BOARD.md. C13+C18 reproduces the saved C13 quality loss; no promotion.
# C13 split (lane/ridgecv-c13, 2026-10-07). C13_FOLD_STATS now covers RidgeCV
# only (x_linear/ridgecv.mojo, the RidgeCV route in x_linear/device.mojo and
# the host binding's RidgeCV scratch). Default ON in IDENTICAL: in the six-lane
# campaign (source 55a815e, all candidates on, one excluded warmup + one scored
# run per arm) RidgeCV full Taxi ran 2.75 s vs 29.95 s incumbent on NVIDIA
# sm90 (0.092x) and 2.38 s vs 28.03 s on AMD gfx942 (0.085x); full Istella
# 46.4 s vs 57.9 s (0.80x) and 89.9 s vs 104.0 s (0.86x). r2/rmse identical to
# the incumbent on both vendors, NVIDIA and AMD output hashes equal. C13 is the
# only candidate control on the RidgeCV route (catalog.json). Evidence:
# experiments/six_lane_integration/measurements/20261006/BOARD.md (ridge-cv rows).
# The `-D MOJOLEARN_CLASSICAL_C13_FOLD_STATS_OFF` switch (per-fold passes in an
# IDENTICAL build) was tried 2026-10-08 (lane grid-act-3, run ge123e6f9): ridge-cv
# NV/AMD 1.19x/1.11x istella, 19.5x/18.0x taxi SLOWER, quality SAME. The switch is
# deleted and the define refused: the fold cache is the only IDENTICAL RidgeCV route.
# FAST builds keep the per-fold passes (C13_FOLD_STATS is False outside IDENTICAL).
# Recoverable at main bc10b8b56.
comptime C13_FOLD_STATS = CLASSICAL_IDN
# The LassoCV/ElasticNetCV fold cache (C13_CD_FOLD_STATS) was deleted on
# lane/classical-cv (2026-10-07): T.C13.only measured it 4.0x/1.4x slower on
# Taxi and quality-failing on both vendors (row in docs/apple-fast/EXPERIMENTS.md).
# lane/classical-cv (2026-10-07), NEW, opt-in, NOT MEASURED: LassoCV /
# ElasticNetCV fold statistics from fold-aligned compensated block partials
# (x_linear/enetcv_blocks.mojo). Each fold's row span is cut into
# ENETCV_FB_CHUNKS chunks (one switch, arms = chunks per fold 16|32|64, a
# fixed count, not a data shape); every row is read once per pass, each
# chunk's sums are compensated (TwoSum / Dot2), chunks merge ascending, and
# the training sets combine fold statistics ascending by the parallel-axis
# rule. Changes bits (host column and both GPU vendors together).
# PROMOTED to the IDENTICAL default 2026-10-10 (lane/grid-act-6, grid freeze
# 20261010 @50ebe26a5, runs g50ebe26a5/h/m: NVIDIA L40S sm_89 nv2 + AMD
# MI325X gfx942, full board data, one run per arm, incumbent once + stored
# floors). NV / AMD ms, incumbent (staged means + Gram) -> 64 chunks:
#   enet-cv  istella 531.3 -> 459.1 / 907.2 -> 868.4 (0.909x combined),
#            taxi 92.1 -> 20.0 / 346.0 -> 226.7 (0.377x);
#   lasso-cv istella 526.1 -> 428.6 / 934.4 -> 823.0 (0.847x),
#            taxi 89.8 -> 17.8 / 372.4 -> 229.7 (0.350x).
# Other arms, combined enet-cv / lasso-cv istella, taxi: 16 = 0.888/0.839,
# 0.398/0.388; 32 = 0.922/0.860, 0.403/0.417. 64 wins three of the four
# cells and the geo-mean (0.565 vs 0.582 / 0.604). Cost reasoning: the work
# is one read of every row per pass for any chunk count; more chunks per fold
# put more blocks on the device for the same fold span (span / 64 rows per
# chunk), and the extra merge is 64 TwoSum steps per (fold, cell), small
# against the row reads for any fold span above a few thousand rows. The
# chunk count is a fixed constant, not a data shape. Bits change vs the old
# default (the fold order of the prep statistics) on the host column and both
# GPU vendors together; NV and AMD output hashes must match per arm.
# 64 chunks per fold in IDENTICAL (the =16|32 arms were deleted 2026-11-15); the _OFF rollback to the old staged
# means + Gram path was deleted 2026-11-15. FAST keeps the old path.
# TOMBSTONE: MOJOLEARN_CLASSICAL_ENETCV_FOLD_BLOCKS_OFF (old path, superseded by the measured IDENTICAL default) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at a483990d2f.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_ENETCV_FOLD_BLOCKS_OFF.patch; record in docs/TOMBSTONES.md.
comptime ENETCV_FOLD_BLOCKS = CLASSICAL_IDN
# TOMBSTONE: MOJOLEARN_CLASSICAL_ENETCV_FOLD_BLOCKS (losing arms =16|32) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 4eb80b4abf.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_ENETCV_FOLD_BLOCKS.patch; record in docs/TOMBSTONES.md.
comptime ENETCV_FB_CHUNKS = 64
# TOMBSTONE: MOJOLEARN_CLASSICAL_C13_CD_FOLD_STATS (quality loss) deleted 2026-10-07 by f4de82db4; code recoverable at f4de82db4^.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C13_CD_FOLD_STATS.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C14_GROUP_RHS (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 9b13c93ee0.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C14_GROUP_RHS.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C14_GROUP_RHS removed; nothing read it.)
# lane/classical-cv-folds (2026-10-07), NEW, opt-in, NOT MEASURED: RidgeCV's
# float-float fallback (x_linear/ridge_ff_blocks.mojo). The incumbent runs one
# thread per statistic serially over every training row (`kf_ff_unit_kernel`,
# `ridge_ff_unit_kernel`) and the float-float Cholesky of each untrusted alpha
# on ONE thread (`kf_ff_solve_kernel` at grid 1 / block 1). Here every
# float-float statistic is FOLD_BLOCK-row block partials (one thread per
# (statistic, block), the rw_gram_parts_kernel shape) folded blocks
# ascending, and the solve is one block team per alpha (`t_ff_cholesky`, the
# t_cholesky split: every entry keeps its own chain). Changes bits (the block
# fold order of the float-float sums; the host column and both GPU vendors
# together). Cost reasoning: the work n * (d+1)^2 / 2 float-float adds is
# unchanged; the thread count goes from (d+1)^2 / 2 to n / FOLD_BLOCK times
# that, with each block's threads reading the same row tile. No shape rule.
# TOMBSTONE: MOJOLEARN_CLASSICAL_RIDGECV_FF_BLOCKED (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 49c61a4093.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_RIDGECV_FF_BLOCKED.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime RIDGECV_FF_BLOCKED removed; nothing read it.)
# lane/classical-cv-folds (2026-10-07); PROMOTED to the IDENTICAL default
# 2026-10-08 (lane/grid-act-2, grid run ge123e6f9: NVIDIA L40S sm_89 + AMD
# MI325X gfx942, full board data, one run per arm; r2 and rmse identical A vs
# B on every cell; NV hash == AMD hash on every arm). LassoCV / ElasticNetCV
# held-out scoring as (path, alpha, row-block) partials. The old
# `ecv_score_staged_kernel` is ONE block per (fold, l1_ratio) path walking
# every held-out row for every alpha. Here each block owns
# ENETCV_SCORE_BLOCKS rows of the fold's span (rows per block, legal
# 1024 | 4096, a fixed count, not a data shape), thread k folds alpha k's
# squared errors over them from zero, and a thread per (path, alpha) folds
# the block partials ascending (`fold_parts`, the kf_sq / kf_score shape).
# Changes bits (the block fold order; host column and both GPU vendors
# together). Grid ge123e6f9, NV / AMD ms, unblocked -> 4096:
#   enet-cv  istella 1052.9 -> 555.2 / 3567.8 -> 818.1 (0.348x combined),
#            taxi 122.4 -> 101.6 / 483.8 -> 359.2 (0.785x);
#   lasso-cv istella 1041.8 -> 555.9 / 3530.4 -> 848.7 (0.358x),
#            taxi 122.6 -> 97.9 / 513.2 -> 364.5 (0.753x).
# 1024 is also faster (0.541x) but 4096 wins every cell. Cost reasoning: the
# score is n_heldout * A * d multiply-adds per path; one block per path
# serializes all of it on one SM, while span / ESB_ROWS blocks per path
# spread it over the device. 4096 rows per block keeps each block's work
# (4096 * A * d) large against its launch and staging cost and makes the
# second-level fold short (span / 4096 partials per alpha), which is why it
# beats 1024 (four times the partials to write and fold for the same work).
# Absent = 1024 in IDENTICAL (promoted 2026-10-11, lane/owed-decide; same-box
# A/B at main 2afa942e3, one run per arm, NV v0063/v0064, AMD a1645/a1646,
# 4096 -> 1024 ms NV / AMD:
#   enet-cv  istella NV 464.6 -> 453.5, AMD 854.8 -> 823.1;
#            taxi    NV 19.44 -> 17.15, AMD 222.8 -> 195.7;
#   lasso-cv istella NV 428.9 -> 428.1, AMD 836.6 -> 799.2;
#            taxi    NV 18.05 -> 18.57, AMD 198.7 -> 158.9;
#   average B/A ratio 0.935, quality identical, NV digest == AMD digest).
# The grid ge123e6f9 verdict above (4096 over 1024) predates the later
# fold-block and staging changes on this path; the newer same-box A/B wins.
# The _OFF rollback to the old 4096 default was deleted 2026-11-15; the =N arm define was deleted 2026-11-15. FAST keeps the unblocked path (0).
# TOMBSTONE: MOJOLEARN_CLASSICAL_ENETCV_SCORE_BLOCKS (losing arm =4096) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 7d1eee8179.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_ENETCV_SCORE_BLOCKS.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_ENETCV_SCORE_BLOCKS_OFF (old path, superseded by the measured IDENTICAL default) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 6ac3a7434d.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_ENETCV_SCORE_BLOCKS_OFF.patch; record in docs/TOMBSTONES.md.
comptime ENETCV_SCORE_BLOCKS = 1024 if CLASSICAL_IDN else 0
# TOMBSTONE: MOJOLEARN_CLASSICAL_C15_FACTOR_SOLVE (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 72270680f8.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C15_FACTOR_SOLVE.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C15_FACTOR_SOLVE removed; nothing read it.)
# lane/classical-structural (2026-10-07): LINEAR_GRAM_SOLVE (OLS and Ridge).
# One resident centered-Gram fit (glm/impl/gram_solve.mojo) instead of OLS's
# 14-panel TSQR of a centered copy and Ridge's four PCIe crossings + untiled
# U = A V. Bits change; the host column (glm/host/gram_solve_host.mojo)
# follows the same comptime flag.
# PROMOTED to the IDENTICAL default (lane/grid-flips-1, 2026-10-08, Andrew
# 13:00Z "flip all of these"): grid run ge123e6f9 (NVIDIA L40S sm_89 + AMD
# MI325X gfx942, full board data, one scored run per arm), baseline -> gram:
#   OLS taxi     NV 34.04 -> 17.47 ms (0.513x)  AMD 14.46 -> 8.07 ms (0.558x)
#   Ridge taxi   AMD 16.32 -> 3.06 ms (0.188x); NV single-arm cell unmeasured,
#                the ridge all_on cell (gram + c02_linear_pair, which alone is
#                neutral 0.98x) read NV 49.95 -> 4.77 ms (0.096x)
#   Ridge istella AMD 1020.6 -> 1027.2 ms (1.006x, neutral)
#   OLS istella  NV 816.2 -> 1008.3 ms (1.235x)  AMD 468.9 -> 532.2 ms (1.135x)
#                SLOWER: the one cell that reads slower. The route is
#                fallback-gated: when the Gram does not factor or a pivot
#                fails the trust gate, linear_gram_fit returns status 1 and
#                the caller then runs the incumbent TSQR, paying both. Whether
#                this cell took that fallback was not isolated in the run.
#   Geometric mean over all measured cells 0.80x. Quality identical (r2 and
#   rmse within 1e-6 in every cell); NV vs AMD output hashes MATCH.
# The `_OFF` rollback to the incumbent routes (the grid's "off" arm) was
# deleted 2026-11-15. The old opt-in define is refused in
# core/six_lane_experiment_guards.mojo.
# TOMBSTONE: MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE_OFF (old path, superseded by the measured IDENTICAL default) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 439c466840.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE_OFF.patch; record in docs/TOMBSTONES.md.
comptime LINEAR_GRAM_SOLVE = CLASSICAL_IDN
# TOMBSTONE: MOJOLEARN_CLASSICAL_C16_GLM_FUSED (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 2a301a3aa3.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C16_GLM_FUSED.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C16_GLM_FUSED removed; nothing read it.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C17_OVR (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 8c1b568a83.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C17_OVR.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C17_OVR removed; nothing read it.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C17_LS_TRIALS (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 10e3cad6a6.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C17_LS_TRIALS.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C17_LS_TRIALS removed; nothing read it.)
# T.C18.residual-only, measured source 6fe3cfce38fd: remain opt-in/off, pending
# qualification. Full LassoCV Taxi/Istella, ElasticNetCV Taxi/Istella ratios
# (candidate/baseline): NVIDIA sm90 1.0088/1.0061/0.9697/1.0067;
# AMD gfx942 1.0039/1.0336/0.9464/0.9740. Mixed timing; no blanket win claimed.
# Saved quality metrics match the incumbent in all eight vendor/workload cells;
# independent quality admission and required Apple/host/PTX identity are pending.
# NV/AMD same-arm outputs and complete declared model state match. One excluded
# warmup + one scored sample per arm; combination/scope qualification incomplete.
# Evidence: experiments/six_lane_integration/measurements/20261006/retained-pairs.json
# and BOARD.md; C13+C18 quality failures do not establish C18 as their cause.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C18_RESIDUAL_NEXT (unqualified opt-in arm, neutral) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 7ca2a3400c.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C18_RESIDUAL_NEXT.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C18_RESIDUAL_NEXT removed; nothing read it.)
# C19: ONE integer sweep (was ORDERED_128/ORDERED_32, two defines where 32
# silently won when both were on). SGD_PS samples per ordered launch; legal
# set {32, 128, 2048}; absent = 2048 = incumbent. Sample order, time index and
# per-sample updates are unchanged; only the launch/witness granularity moves.
# Legal set enforced in core/six_lane_experiment_guards.mojo. The 32 / 128 arms were
# deleted 2026-11-15 (unmeasured): 2048 is the only chunk.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C19_SGD_CHUNK (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 6690c70fa8.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C19_SGD_CHUNK.patch; record in docs/TOMBSTONES.md.
# (Lane w1141, 2026-12-30: comptime C19_SGD_CHUNK removed; nothing read it.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C20_ROW_CACHE (serial shape) deleted 2026-10-07 by fc5c573f7; code recoverable at fc5c573f7^.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C20_ROW_CACHE.patch; record in docs/TOMBSTONES.md.
# C20_ROW_CACHE deleted 2026-10-07 (serial per-row host loop); refused in core/six_lane_experiment_guards.mojo.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C20_PAIR_LOAD (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 911bf993d5.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C20_PAIR_LOAD.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C20_PAIR_LOAD removed; nothing read it.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C21_EXTREMA (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 9aca9aa819.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C21_EXTREMA.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C21_EXTREMA removed; nothing read it.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C22_TRIANGLE (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 45379ff055.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C22_TRIANGLE.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C22_TRIANGLE removed; nothing read it.)
# lane classical-decomp (2026-10-07): the old C23_CENTERED_PANELS define is
# split per algorithm family. Its PCA use (the ONE_PASS arm of
# MOJOLEARN_CLASSICAL_PCA_COV, =23) was deleted 2026-10-08 (below); its MCD use is C23_MCD. Both run
# row-parallel (core/blocked_moments.mojo); the per-cell serial kernels
# (one GPU thread per covariance cell over every row) are deleted.
# C23_MCD: MinCovDet/EllipticEnvelope `emp_cov_at` as the centered Gram
# around the candidate location, leaves of 256 rows folded by the binary
# counter: the old C23 cell's value (x_decomp/classical_cells.mojo, the host
# column), now computed in parallel. NOT MEASURED.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C23_MCD (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 4ab2967a7e.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C23_MCD.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C23_MCD removed; nothing read it.)
# PCA covariance: MOJOLEARN_CLASSICAL_PCA_COV is gone; the incumbent
# (column_mean_launch, then split-K or shift + gemm_tn) is the only route.
# Tried 2026-10-08 (MOJOLEARN_CLASSICAL_PCA_COV=23, the C23 one-pass Chan covariance arm, run ge123e6f9): NV/AMD pca
# istella 2.28x/1.27x SLOWER, taxi 0.90x/0.78x faster (dimension-dependent; combined 1.195x SLOWER) -> deleted.
# Recoverable at main 42d1e42c6; row in docs/apple-fast/EXPERIMENTS.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_PCA_COV=4 (arm c04, slower) deleted 2026-10-10 by lane/grid-act-6; code recoverable at 328b0ae58.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_PCA_COV-arm4.patch; record in docs/TOMBSTONES.md.
# Grid g50ebe26a5 (2026-10-10): c04 (two-pass centered Gram read straight from X) pca NV/AMD istella 1.31x/1.25x
# SLOWER (1.281x combined), taxi 0.94x/0.82x (0.878x); geo-mean ~1.06x: noise/slower. Both arms are deleted; any
# -D MOJOLEARN_CLASSICAL_PCA_COV is refused in core/six_lane_experiment_guards.mojo.
# TOMBSTONE: MOJOLEARN_CLASSICAL_TSVD_FUSED_STATS (slower) deleted 2026-10-10 by lane/grid-act-6; code recoverable at 328b0ae58.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_TSVD_FUSED_STATS.patch; record in docs/TOMBSTONES.md.
# Grid g50ebe26a5: tsvd NV/AMD istella 2.34x/3.46x, taxi 1.83x/1.38x SLOWER (combined 2.84x / 1.59x).
# TOMBSTONE: MOJOLEARN_CLASSICAL_C24_PANEL8 (measured arm not promoted) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 2d9d6f1bd4.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C24_PANEL8.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C24_PANEL8 removed; nothing read it.)
# C24 ROWS2048: TSQR leaf blocks of 2048 rows instead of 4096
# (x_decomp/tsqr_core.mojo TS_ROWS; twice the leaf blocks in flight per
# panel, a fixed row count, not a data shape). Bits change (the leaf
# boundaries move); the host column reads the same TS_ROWS.
# PROMOTED to the IDENTICAL default (lane/grid-flips-1, 2026-10-08, Andrew
# 13:00Z "flip all of these"). Grid run ge123e6f9 (NVIDIA L40S sm_89 + AMD
# MI325X gfx942, full board data, one scored run per arm), 4096 -> 2048 rows:
#   OLS taxi    NV 34.04 -> 21.52 ms (0.632x)  AMD 14.46 -> 13.78 ms (0.953x)
#   OLS istella NV 816.2 -> 733.8 ms (0.899x)  AMD 468.9 -> 432.2 ms (0.922x)
#   Geometric mean 0.84x. Quality SAME; NV vs AMD output hashes MATCH.
#   randomized-svd (rsvd_tsqr_ortho route) cells were not measured.
#   Measured with LINEAR_GRAM_SOLVE off; with it on, OLS reaches TSQR only
#   when the Gram is not trusted.
# The `_ROWS2048_OFF` rollback to 4096-row leaves (the grid's "rows4096" arm)
# and the PANEL8 / TREE4 opt-in arms were deleted 2026-11-15. The
# old opt-in define is refused in core/six_lane_experiment_guards.mojo.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C24_ROWS2048_OFF (old path, superseded by the measured IDENTICAL default) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at b4348c8a12.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C24_ROWS2048_OFF.patch; record in docs/TOMBSTONES.md.
# (Lane w1141, 2026-12-30: comptime C24_ROWS2048 removed; nothing read it. The promoted 2048 is TS_ROWS.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C24_TREE4 (measured arm not promoted) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at ba795517d7.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C24_TREE4.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C24_TREE4 removed; nothing read it.)
# C25_PROJECTION_REUSE (IDENTICAL default since 2026-10-10): RBFSampler's projection
# runs as classical_projection_kernel (kernel_methods/rbf_fused.mojo), four rows per
# thread reusing each projection weight, the GEMM-v1 leaf/tree fold, for every d.
# grid pass 2 (run ge123e6f9r2, NVIDIA) with pass 1 (ge123e6f9, AMD + NVIDIA), vendor-averaged scored ms on/off:
#  nystroem istella 0.890x, taxi 0.937x; rbf-sampler istella 0.891x, taxi 0.895x; 8 vendor cells,
#  geo-mean 0.903x, worst 0.983x (consistent small win), kernel_rel_error SAME -> PROMOTE
#  (~/mojolearn-evidence/grid-lq/decisions_act_0600_c25.json). Deleted 2026-10-08 (ab4e8e543) on pass-1 data
#  alone as noise; restored 2026-10-10 from the tombstone patch after grid pass 2.
# The `_OFF` rollback to the old path (the d <= 64 chain under RBF_IDN_FUSED, the
# identical GEMM above it) was deleted 2026-11-15. The old opt-in define is
# refused in core/six_lane_experiment_guards.mojo.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C25_PROJECTION_REUSE_OFF (old path, superseded by the measured IDENTICAL default) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 935328056e.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C25_PROJECTION_REUSE_OFF.patch; record in docs/TOMBSTONES.md.
comptime C25_PROJECTION_REUSE = CLASSICAL_IDN
# TOMBSTONE: MOJOLEARN_CLASSICAL_C26_PRODUCTS (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 5f3b85c06c.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C26_PRODUCTS.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C26_PRODUCTS removed; nothing read it.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C26_UPDATE_FUSED (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 749e439c5c.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C26_UPDATE_FUSED.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C26_UPDATE_FUSED removed; nothing read it.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C27_COMPONENTS (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 82b2284405.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C27_COMPONENTS.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C27_COMPONENTS removed; nothing read it.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 272ae35230.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C28_BUCKET_SOLVES removed; nothing read it.)

# Additional independent component/residual sub-arms; the header status applies.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C18_TILE64 (unmeasured) deleted 2026-10-07 by f4de82db4; code recoverable at f4de82db4^.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C13_CD_FOLD_STATS.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C18_GRAM_PREFETCH (unmeasured) deleted 2026-10-07 by f4de82db4; code recoverable at f4de82db4^.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C13_CD_FOLD_STATS.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C27_FA_COMPONENTS (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at f0d29c7b95.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C27_FA_COMPONENTS.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C27_FA_COMPONENTS removed; nothing read it.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C27_NORM_VECTOR (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 5bdab7e3c8.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C27_NORM_VECTOR.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C27_NORM_VECTOR removed; nothing read it.)
# TOMBSTONE: MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-06-base; code recoverable at 337c096a5b.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime C13_LOGCV_WEIGHTS removed; nothing read it.)
