# SPDX-License-Identifier: Apache-2.0
"""GBDT `fast` pass (lane fast-trees, 2026-12-02): fast-only candidates, all default OFF.

Every truth below is False unless the build is `fast` (`GLOBAL_NUMERIC_MODE == NUMERIC_FAST`), off Apple, AND
its `-D MOJOLEARN_GBDT_FAST_<NAME>` is given. The `identical` builds therefore read False here and their switches
(`IDN_*`, `T22`, `ORD_*`, `LG_EXACT_ID`, ...) keep exactly the value they had: identical code, bits and bytes do not
move. Apple `fast` keeps its own bundles (`ORD_ALL`, `LG_EXACT_BATCH`'s Apple arm, `NS_INHERIT_PARTITION`).

What these are: schedule, launch and drain winners that `identical` already takes on NVIDIA and AMD (measured
there, bit-neutral by construction) but the `fast` NVIDIA/AMD build never compiled in, because each was written
as `GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL`. `fast` NVIDIA/AMD then ran the older, slower schedule. None of them
changes an estimator's arithmetic or stopping rule: same trees, same leaves (in `fast`, up to its float-atomic
histogram order, which is unchanged). Quality metric for each A/B: the estimator's held-out metric of the board
row (AUC / logloss for classifiers, RMSE for regressors, NDCG for rankers) beside the time.

Each one has a row in docs/apple-fast/EXPERIMENTS.md and docs/plans/FAST_PASS_AB_QUEUE_2026-12-02.tsv (A/B owed,
NVIDIA L40S). No device API is imported here: host and device units share these gates.
NOT COMPILED — NOT MEASURED.
"""

from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

#: `fast` on a non-Apple target (NVIDIA, AMD; the CPU build reads it too, where the
#: device paths below never run)
comptime _FAST_OFF_APPLE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and not TARGET_HAS_APPLE_GPU

# ---- Ordered boosting (gbdt-ordered, gbdt-categorical ordered fits) ----

#: `ORD_SKIP_UNSEARCHED_PERM` (trees_identical_switches.mojo, the IDENTICAL default since
#: lane fg-gbdt-ordered): the last learn permutation is never searched on, so its fold
#: tasks, partition sort and resident buffers are skipped. Pure waste removal; the rng
#: stream and every exported leaf are unchanged.
comptime FAST_ORD_SKIP_UNSEARCHED_PERM = _FAST_OFF_APPLE and is_defined[
    "MOJOLEARN_GBDT_FAST_ORD_SKIP_UNSEARCHED_PERM"
]()

#: `ORD_STD_GRIDFOLD` (IDENTICAL default since grid ge123e6f9: taxi NV 0.966 / AMD 0.921,
#: istella NV 0.997 / AMD 0.974): the score-noise / scale-magnitude sums over the full
#: grid instead of the 256 serial lane chains of `_ord_std_lanes_kernel`. A different
#: float fold order of three sums (the noise scale), FP32 accumulation kept.
comptime FAST_ORD_STD_GRIDFOLD = _FAST_OFF_APPLE and is_defined[
    "MOJOLEARN_GBDT_FAST_ORD_STD_GRIDFOLD"
]()

#: `IDN_ORD_CAT_PLANES` (IDENTICAL default): each learn permutation's fold cursors in one
#: concatenated buffer, the fold derivatives in ONE launch over `total` plus one plane
#: scatter (2F launches -> 2 per tree at F folds), and the searcher's fold bins from a
#: fit-long start table in one launch (no 2F staging buffers, copies and drain a tree).
comptime FAST_ORD_CAT_PLANES = _FAST_OFF_APPLE and is_defined[
    "MOJOLEARN_GBDT_FAST_ORD_CAT_PLANES"
]()

# ---- Depthwise / Lossguide (non-symmetric trees) ----

#: The Lossguide exact best-first batch (`LG_EXACT_BATCH`): the device splits up to
#: `LG_EXACT_BATCH_WIDTH` candidate leaves per round and the exact replay admits them in
#: global best-first order, instead of one leaf per round with its own host round trip.
#: IDENTICAL takes it at width 128 (T17, NV 0.908-0.935 / AMD 0.918-0.929 vs width 32);
#: Apple FAST takes it at width 128. `fast` NVIDIA/AMD took neither. Under this define
#: the width is 128 (the measured IDENTICAL width). Same leaves admitted in the same
#: best-first order (the replay), so the same tree.
comptime FAST_LG_EXACT_BATCH = _FAST_OFF_APPLE and is_defined[
    "MOJOLEARN_GBDT_FAST_LG_EXACT_BATCH"
]()

#: `NS_INHERIT_PARTITION`: the leaf estimator inherits the searcher's final row
#: partition (rows already grouped by leaf in model leaf order) instead of rebuilding it
#: from the model (one tree walk per row, a radix sort and a host wait per tree).
#: IDENTICAL and Apple FAST default. I17 (2026-10-06, IDENTICAL) NVIDIA: the rebuild
#: lost 1.06-1.12x on Depthwise.
comptime FAST_NS_INHERIT = _FAST_OFF_APPLE and is_defined[
    "MOJOLEARN_GBDT_FAST_NS_INHERIT"
]()

# ---- Leaf estimation (symmetric / every grow policy through the doc-parallel estimator) ----

#: `IDN_GBDT_MC_ONE_STEP_DEVICE`: the one-step MultiClass Newton estimation solved on the
#: device (one thread per leaf: the k x k Cholesky in soft-float64), one drain per task
#: instead of three (gradient readback, Hessian rows, tail) and no host solve.
comptime FAST_MC_ONE_STEP_DEVICE = _FAST_OFF_APPLE and is_defined[
    "MOJOLEARN_GBDT_FAST_MC_ONE_STEP_DEVICE"
]()

#: `IDN_GBDT_SYM_EST_DEFER_DRAIN`: on the symmetric arm (one permutation, no eval set) a
#: task on a one-step / device-walk path leaves its tail queued; the next tree's search
#: drain settles it (`finish_deferred_estimation` synchronizes before its host reads).
#: Two drains per tree become one. Schedule only.
comptime FAST_SYM_EST_DEFER_DRAIN = _FAST_OFF_APPLE and is_defined[
    "MOJOLEARN_GBDT_FAST_SYM_EST_DEFER_DRAIN"
]()

# ---- predict ----

#: `IDN_NS_PREDICT_PACKED`: Depthwise / Lossguide `predict` packs every tree's node table
#: once (eight uploads for the ensemble), reuses one bins buffer and drains ONCE instead
#: of sixteen buffers and two drains per tree. Same kernels and tree order.
comptime FAST_NS_PREDICT_PACKED = _FAST_OFF_APPLE and is_defined[
    "MOJOLEARN_GBDT_FAST_NS_PREDICT_PACKED"
]()

#: `IDN_PREDICT_FOUR`: the non-resident oblivious `predict` applies four trees per launch
#: (`compute_bins_and_add_four_kernel`, the resident path's grouping) instead of one
#: launch per tree. Same ordered adds per row.
comptime FAST_PREDICT_FOUR = _FAST_OFF_APPLE and is_defined[
    "MOJOLEARN_GBDT_FAST_PREDICT_FOUR"
]()
