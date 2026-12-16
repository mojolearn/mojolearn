# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GBDT `fast` pass (lane fast-trees, 2026-12-02): the `fast` NVIDIA/AMD defaults, by reasoning (Andrew
2026-12-02, no A/B).

Every truth below is True exactly in a `fast` build (`FAST_BUILD`, checks/mode_policy.mojo: every fast build form) off Apple, with no
define and no switch. This file is compiled only for that dispatch: the `identical` builds therefore read False here and their switches
(`IDN_*`, `T22`, `ORD_*`, `LG_EXACT_ID`, ...) keep exactly the value they had: identical code, bits and bytes do not
move. Apple `fast` keeps its own bundles (`ORD_ALL`, `LG_EXACT_BATCH`'s Apple arm, `NS_INHERIT_PARTITION`).

What these are: schedule, launch and drain winners that `identical` already takes on NVIDIA and AMD (measured
there, bit-neutral by construction) but the `fast` NVIDIA/AMD build never compiled in, because each was written
as `GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL`. `fast` NVIDIA/AMD then ran the older, slower schedule. None of them
changes an estimator's arithmetic or stopping rule: same trees, same leaves (in `fast`, up to its float-atomic
histogram order, which is unchanged). Quality metric for each A/B: the estimator's held-out metric of the board
row (AUC / logloss, RMSE, NDCG) as the published `fast` board reports it.

Each one has a row in docs/apple-fast/EXPERIMENTS.md (verdict: fast default by reasoning). No device API is imported here: host and device units share these gates.
NOT COMPILED.
"""

from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU
from checks.mode_policy import FAST_BUILD

#: `fast` on a non-Apple target (NVIDIA, AMD; the CPU build reads it too, where the
#: device paths below never run)
comptime _FAST_OFF_APPLE = FAST_BUILD and not TARGET_HAS_APPLE_GPU

# ---- Ordered boosting (gbdt-ordered, gbdt-categorical ordered fits) ----

#: `ORD_SKIP_UNSEARCHED_PERM` (trees_identical_switches.mojo, the IDENTICAL default since
#: lane fg-gbdt-ordered): the last learn permutation is never searched on, so its fold
#: tasks, partition sort and resident buffers are skipped. Pure waste removal; the rng
#: stream and every exported leaf are unchanged.
comptime FAST_ORD_SKIP_UNSEARCHED_PERM = _FAST_OFF_APPLE

#: `ORD_STD_GRIDFOLD` (IDENTICAL default since grid ge123e6f9: taxi NV 0.966 / AMD 0.921,
#: istella NV 0.997 / AMD 0.974): the score-noise / scale-magnitude sums over the full
#: grid instead of the 256 serial lane chains of `_ord_std_lanes_kernel`. A different
#: float fold order of three sums (the noise scale), FP32 accumulation kept.
comptime FAST_ORD_STD_GRIDFOLD = _FAST_OFF_APPLE

#: `IDN_ORD_CAT_PLANES` (IDENTICAL default): each learn permutation's fold cursors in one
#: concatenated buffer, the fold derivatives in ONE launch over `total` plus one plane
#: scatter (2F launches -> 2 per tree at F folds), and the searcher's fold bins from a
#: fit-long start table in one launch (no 2F staging buffers, copies and drain a tree).
comptime FAST_ORD_CAT_PLANES = _FAST_OFF_APPLE

# ---- Depthwise / Lossguide (non-symmetric trees) ----

#: The Lossguide exact best-first batch (`LG_EXACT_BATCH`): the device splits up to
#: `LG_EXACT_BATCH_WIDTH` candidate leaves per round and the exact replay admits them in
#: global best-first order, instead of one leaf per round with its own host round trip.
#: IDENTICAL takes it at width 128 (T17, NV 0.908-0.935 / AMD 0.918-0.929 vs width 32);
#: Apple FAST takes it at width 128. `fast` NVIDIA/AMD took neither. In `fast` NVIDIA/AMD
#: the width is 128 (the measured IDENTICAL width). Same leaves admitted in the same
#: best-first order (the replay), so the same tree.
comptime FAST_LG_EXACT_BATCH = _FAST_OFF_APPLE

#: `NS_INHERIT_PARTITION`: the leaf estimator inherits the searcher's final row
#: partition (rows already grouped by leaf in model leaf order) instead of rebuilding it
#: from the model (one tree walk per row, a radix sort and a host wait per tree).
#: IDENTICAL and Apple FAST default. I17 (2026-10-06, IDENTICAL) NVIDIA: the rebuild
#: lost 1.06-1.12x on Depthwise.
comptime FAST_NS_INHERIT = _FAST_OFF_APPLE

# ---- Leaf estimation (symmetric / every grow policy through the doc-parallel estimator) ----

#: `IDN_GBDT_MC_ONE_STEP_DEVICE`: the one-step MultiClass Newton estimation solved on the
#: device (one thread per leaf: the k x k Cholesky in soft-float64), one drain per task
#: instead of three (gradient readback, Hessian rows, tail) and no host solve.
comptime FAST_MC_ONE_STEP_DEVICE = _FAST_OFF_APPLE

#: `IDN_GBDT_SYM_EST_DEFER_DRAIN`: on the symmetric arm (one permutation, no eval set) a
#: task on a one-step / device-walk path leaves its tail queued; the next tree's search
#: drain settles it (`finish_deferred_estimation` synchronizes before its host reads).
#: Two drains per tree become one. Schedule only.
comptime FAST_SYM_EST_DEFER_DRAIN = _FAST_OFF_APPLE

# ---- predict ----

#: `IDN_NS_PREDICT_PACKED`: Depthwise / Lossguide `predict` packs every tree's node table
#: once (eight uploads for the ensemble), reuses one bins buffer and drains ONCE instead
#: of sixteen buffers and two drains per tree. Same kernels and tree order.
comptime FAST_NS_PREDICT_PACKED = _FAST_OFF_APPLE

#: `IDN_PREDICT_FOUR`: the non-resident oblivious `predict` applies four trees per launch
#: (`compute_bins_and_add_four_kernel`, the resident path's grouping) instead of one
#: launch per tree. Same ordered adds per row.
comptime FAST_PREDICT_FOUR = _FAST_OFF_APPLE

# ---- lane fast-2-trees (2026-12-02, wave D second pass): more identical-only / Apple-only routes opened ----
# Same rule as above: True exactly in a `fast` build off Apple, False in every identical build, so every
# identical switch keeps its value. Rows: docs/apple-fast/EXPERIMENTS.md "Fast pass 2: trees".

#: `IDN_ORD_STD_SCALE_DEVICE` (ordered_boosting.mojo, lane ml-gbdt T5 + cpu3-gbdt-a): the ordered fit's
#: score-noise std dev and fixed-point scale formed on the device (`_ord_std_scale_kernel`, one thread: the
#: host's statements, `sf64_sqrt` correctly rounded, `choose_scale_kernel`'s exact search) and read by the
#: snap, histogram and score kernels as device words. `fast` NVIDIA/AMD read the sums back and drained once
#: per tree for them. Same statements on the same sums: the same std and scale, one drain per tree fewer.
comptime FAST_ORD_STD_SCALE_DEVICE = _FAST_OFF_APPLE

#: `CTR_PERM_BATCH` (doc_parallel_boosting.mojo; IDENTICAL every vendor `IDN_CTR_PERM_BATCH`, Apple FAST
#: M3 -2.7%): a categorical Depthwise / Lossguide fit's per-permutation leaf estimations run as one lock-step
#: walk behind shared drains instead of one after the other with their own drains. Each task launches the
#: kernels of its serial run on the same inputs in the same order: the same leaves.
comptime FAST_CTR_PERM_BATCH = _FAST_OFF_APPLE

#: `IDN_NS_RESIDENT_PACK` (add_non_symmetric_tree_doc_parallel.mojo; IDENTICAL NV L40S ab3 2026-11-18: the
#: per-call pack lost 1.034 geomean, depthwise taxi prebinned infer 1.34): a resident Depthwise / Lossguide
#: model packs its node planes and leaf values ONCE at its first predict. `fast` NVIDIA/AMD (packed predict
#: since FAST_NS_PREDICT_PACKED) re-packed and re-uploaded the whole ensemble every call. Same kernels, same
#: tree order, same adds.
comptime FAST_NS_RESIDENT_PACK = _FAST_OFF_APPLE

#: PairLogit group kernel (`pairlogit_group_fused_for`, pair_logit_group.mojo; IDENTICAL every vendor
#: `IDN_PAIRLOGIT_GROUP`, Apple FAST M3 4,802 -> 3,760 ms, then the estimation reuse 3,765 -> 3,480 ms):
#: generated pairs enumerated on the device per query group instead of streaming a host-generated pair list
#: twice per target call. Same PairLogit objective (every generated pair, same weights); the per-group fold
#: moves only `fast` float sums. GPU columns only (NVIDIA, AMD): the CPU build keeps its pair-list oracle.
comptime FAST_PAIRLOGIT_GROUP = _FAST_OFF_APPLE

#: YetiRank block kernel on AMD (`yeti_block_parallel_for`, yeti_rank.mojo; IDENTICAL AMD default
#: `IDN_YETI_BLOCK_AMD`, its _OFF dropped EXP:1584; NVIDIA takes it in both modes): a task on a 256-thread
#: block (`yeti_rank_task_block_kernel`) instead of ONE GPU thread running its permutations, its 1024-key
#: sort and its pairs. Same bits (DEVIATION 3040); 32 KiB of block shared memory (the MI300X gives 64 KiB).
comptime FAST_YETI_BLOCK_AMD = _FAST_OFF_APPLE

#: `IDN_PREDICT_FOUR` on the RESIDENT oblivious predict (resident_model.mojo `_apply`): identical NVIDIA/AMD
#: launches four trees per `compute_bins_and_add_four_kernel`; `fast` NVIDIA/AMD launched one kernel per tree
#: there. FAST_PREDICT_FOUR (above) is the same grouping on the non-resident predict; the resident site reads
#: it too (one dispatch term), no new constant.

# ---- lane fast-3-trees (2026-12-02, wave E): MultiClass Hessian layout opened to `fast` NVIDIA/AMD ----

#: `MULTICLASS_HESSIAN_BATCH` (pointwise_oracle.mojo; Apple FAST default since the M3 A/B 2026-10-03, taximc
#: 18,603 -> 17,857 ms, mlogloss and accuracy unchanged): the MultiClass Hessian's whole lower triangle in ONE
#: second-derivative launch and ONE partition reduce (`launch_multilogit_second_der_all_rows`, layout 1), where
#: `fast` NVIDIA/AMD launched one kernel and one reduce per class row (2k launches for k classes). The device
#: walk already reads layout 1. The one-step device solve (`FAST_MC_ONE_STEP_DEVICE`, `multiclass_one_step_kernel`)
#: reads layout 0; its inputs now come from the same one launch and one reduce, scattered into layout 0 by one
#: small kernel (gbdt/methods/leaves_estimation/mc_hessian_tri_fast.mojo). Same element values, the same
#: Newton step; only the partition reduce's float fold (`fast` bits) moves. GPU columns only (NVIDIA, AMD).
comptime FAST_MC_HESSIAN_BATCH = FAST_BUILD and (TARGET_HAS_NVIDIA_GPU or TARGET_HAS_AMD_GPU)
