#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BENCHMARK BOARD: one script, the same file on every box.

    python3 tools/bench_board.py --mojolearn-version 0.8.18 --out ~/board-run
    python3 tools/bench_board.py --dry-run                 # the plan, nothing run
    python3 tools/bench_board.py --out ~/board-run --render-only
    python3 tools/bench_board.py --families neural --neural-shape small ...   # neural smoke

WHAT IT DOES
------------
On ONE box (a Mac with Apple Metal, an NVIDIA Linux box, an AMD Linux box) it
times mojolearn from the INSTALLED PyPI wheel against the opponent libraries in
the SAME run, on the SAME box, with the SAME settings, interleaved round by
round (one warm-up, then `--rounds` timed rounds), and records QUALITY beside
every time. It writes ONE result directory: `board.json` (the box fingerprint
and every cell) and `BOARD.md` rendered from it.

  * Vendor: detected (Metal on macOS; nvidia-smi / rocm-smi on Linux), or
    `--vendor`. Apple runs BOTH numeric modes, `fast` and `identical`,
    interleaved in the same race, for trees, classical AND (since the Apple
    FAST neural pass, 2026-10-03) the neural family's GPU lanes: the wheel
    builds its neural surface FAST on Apple, and the neural FAST arm is
    `ours-fast`. NVIDIA and AMD run `identical` by default; `--modes fast`
    there (lane fast-measure-prep, 2026-12-03: `fast` is reopened and their
    wheels carry a fast set) runs the one `ours` arm fast in every family
    (fast_only_ours), read back per cell. The neural CPU lanes (the
    *-infer lanes and lm-host-train-step) never race in any mode.
  * mojolearn comes from `pip install mojolearn==<V>` into a venv this script
    creates (or `--python-env` an interpreter that already has it). No source
    build. The wheel's sha256 is recorded.
  * Opponents are pinned from tools/opponent_wheels.sh; `--opponent-wheels DIR`
    installs them offline from a set staged out of R2.
  * DEFAULT = OUR GPU ARM(S) ONLY (Andrew, Oct 3 2026). Opponents are scored
    once and stored (the opponent store); a default run races only our arms
    and joins the opponents the store already holds. An opponent missing from
    the store is NOT raced unless `--with-opponents` (or `--retime-opponents`)
    asks; the race records it under `skipped_opponents`.
  * Datasets: taxi and Istella-S, the decoded caches staged from R2
    (docs/REMOTE_DATA_R2.md). This script NEVER downloads data; a missing file
    is a refusal that prints the staging command. `--rows N` shrinks for a
    smoke test and the board then says it is a smoke run.
  * ONE seed (7, the drivers' own), no multi-seed statistics.
  * Resumable: every race (family, lane, dataset, rows) is written to
    board.json as it finishes, and a rerun skips the finished ones.

WHAT IT REUSES (it re-implements no measurement)
------------------------------------------------
  trees      bench/speed/forest_speed_arm.py (tools/speed_gbdt_arm.py pins every
             parameter per opponent; FSPEED lines; FSPEED-FIT-VERDICT). The Apple
             FAST arm is its `--ours-ab numeric_mode='fast'`, interleaved.
  classical  tools/classical_two_datasets.py prep + race (CTD JSON; quality from
             one float64 NumPy function per lane; CTD-SPAN). The Apple FAST arm
             is its `ours-fast` arm; torch runs on MPS there.
  classical2 tools/bench_board_more.py prep + race (the classical racer's worker
             protocol and JSON shape): UMAP, GaussianMixture, the linear models,
             TruncatedSVD, k-NN classifier and regressor, spectral and
             agglomerative clustering, GP regressor and classifier, ARIMA,
             ExponentialSmoothing, IVFIndex, SVR, KernelRidge, Nystroem,
             RBFSampler and SpectralEmbedding against scikit-learn, umap-learn,
             statsmodels, FAISS, cuML and cuVS. The Apple FAST arm is its
             `ours-fast` arm. Every lane's settings and mismatches are its
             LANE_CONFIG.
  neural     tools/bench_board_neural.py race (the classical racer's worker
             protocol and JSON shape): the wheel's public neural surface
             (LanguageModelTrainer train step and logits, linalg.matmul,
             TransformerBlock, Mamba1/2/3Block, and the CPU *Inference
             classes) against
             torch at every fast setting it supports on the box: eager and
             torch.compile, fp32, TF32 (NVIDIA CUDA only) and bf16 autocast,
             one arm each, the precision in the arm name (bench_board_neural's
             `opponents`). The torch models are the repo's twins
             (tools/torch_lm_step_opponent.py, tools/speed_torch_seq.py
             LlamaEager, checks/native_tests/fixtures/mamba/gen_corpus.py). `--neural-shape full` is
             the board; `small` is a smoke. The Apple FAST arm is its
             `ours-fast` arm (MOJOLEARN_NUMERIC_MODE=fast in that worker, the
             same FAST binaries the wheel ships on Apple; quality columns
             against `ours`, the IDENTICAL arm, like every opponent).
  inference  tools/bench_board_infer.py: the trees driver's `--infer` phase
             (FSPEED-INFER lines, batches `test` and `large`) and the classical
             racer's `race --infer` (kmeans/pca/ols/svc), each arm predicting
             with its own model from the race's fit rounds; `--no-infer` skips.
  parsing    tools/bench_all_summarize.py's FSPEED parser.
  rosters    tools/bench_all_ours.sh's per-lane NVIDIA rosters.

NEURAL, NOT COVERED: bench_board_neural.NOT_COVERED and NOT_PLANNED (the
Mamba torch twins are pure-PyTorch references, not mamba-ssm's fused
kernels, and are refused by name: FAIRNESS FIX 2026-10-13 audit, they were
reported as opponents before; the blocks' backward and decode are not raced; TF32 exists on NVIDIA CUDA
only; the GPT-3-small target shape is off the board). tools/speed_gemm_arm.py,
tools/speed_torch_seq.py's timing harness and bench/model/harness.py time
source-built Mojo binaries, not the wheel, and are not used here (the board
reuses speed_torch_seq.py's LlamaEager twin only).

THE BOARD NEVER STATES A DIRECTION. It prints times, ratios and quality
numbers only (CONTRIBUTING.md, "never say we are faster"). A ratio column is
`ours median / that arm's median`: below 1.0 our median time is the lower one.
"""
import argparse
import glob
import copy
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

SCHEMA = "mojolearn-bench-board/1"
#: Fields added to schema /1 without breaking a resume: per cell `peak_host_mb`,
#: `peak_gpu_mb` and `memory`. An old record's `ours-cpu` cells and
#: `ratio_ours_cpu_over` are dropped on load (strip_our_cpu).
SEED = 7                 # the drivers' own seed (lane_config seed=7); one seed only
# One seed, one scored run per arm by default (Andrew 2026-10-14): alpha, no noise fighting; just get measurements.
DEFAULT_ROUNDS = 1
TREE_ROW_FLOOR = 1_000_000

#: gbdt-symmetric-1000 is gbdt-symmetric at 1000 trees (CatBoost's own default
#: iteration count; oblivious trees are weaker per tree), same arms and datasets.
TREE_LANES = ("gbdt-symmetric", "gbdt-symmetric-1000", "gbdt-depthwise", "gbdt-lossguide",
              "rf", "et", "iforest")
CLASSICAL_LANES = ("kmeans", "pca", "ols", "knn", "kde", "svc", "dbscan", "hdbscan")
FAMILIES = ("trees", "classical", "classical2", "neural", "algos")
NEURAL_SHAPES = ("full", "small", "target")   # target: the 162 M LM shape, LM lanes only (NEURAL.LM_ONLY_SHAPES)
DATASETS = ("taxi", "istella")
VENDORS = ("apple", "nvidia", "amd")
MODES = ("fast", "identical")
VENDOR_API = {"apple": "metal", "nvidia": "cuda", "amd": "hip"}

#: Where the loaders read the decoded caches (under GBM_BENCH_DATA) and the R2
#: key each is staged from (bench/results/dataset_store/manifest.tsv).
DATA_FILES = {"taxi": "taxi/taxi_speed.npz", "istella": "istella/istella_speed.npz"}
R2_KEYS = {"taxi": "gbm-bench/taxi/taxi_speed.npz",
           "istella": "gbm-bench/istella/istella_speed.npz"}
DATA_FILES["higgs"] = "higgs/higgs_speed.npz"
R2_KEYS["higgs"] = "gbm-bench/higgs/higgs_speed.npz"

# ---------------------------------------------------------------------------
# Rosters. The opponent set is per vendor AND per lane; it is never a global
# list (bench_all_ours.sh records what a global list did: every rf/et/iforest
# cell silently ran ours-only).
# ---------------------------------------------------------------------------

#: Tree opponents, exact arm names built by tools/speed_gbdt_arm.py.
TREE_OPPONENTS = {
    # Apple: no vendor GPU path exists, so the opponents are their CPU learners
    # on every core (resolve_devices' `auto` is cpu on the Mac).
    "apple": {
        "gbdt-symmetric": ("catboost-cpu",),
        "gbdt-symmetric-1000": ("catboost-cpu",),
        "gbdt-depthwise": ("catboost-cpu", "xgboost-cpu"),
        "gbdt-lossguide": ("catboost-cpu", "xgboost-cpu", "lightgbm-cpu"),
        "rf": ("sklearn-rf-cpu", "lightgbm-cpu"),
        "et": ("sklearn-et-cpu", "lightgbm-cpu"),
        "iforest": ("sklearn-iforest-cpu",),
    },
    # NVIDIA: the vendor GPU path only; bench_all_ours.sh's tree_arms_for.
    "nvidia": {
        "gbdt-symmetric": ("catboost-gpu",),
        "gbdt-symmetric-1000": ("catboost-gpu",),
        "gbdt-depthwise": ("catboost-gpu", "xgboost-gpu"),
        "gbdt-lossguide": ("catboost-gpu", "xgboost-gpu", "lightgbm-cuda"),
        "rf": ("cuml-rf-gpu",),
        "et": ("sklearn-et-cpu",),          # no GPU ExtraTrees exists anywhere
        "iforest": ("cuml-iforest-gpu",),
    },
    # AMD (CONTRIBUTING.md, comparing against libraries without a GPU path):
    # a library with an AMD GPU path runs on the GPU, one without runs on this
    # box's CPU on every core. xgboost-gpu needs a ROCm build of XGBoost.
    # FAIRNESS FIX (2026-10-13 audit): the board now installs AMD's ROCm build
    # amd_xgboost 3.2.0 on AMD (opponent_requirements), so xgboost-gpu races on
    # the GPU; before, the pinned PyPI CUDA wheel made it refuse and XGBoost raced
    # only on the host CPU (a crippled opponent). Results raced before this change
    # were wrong for the AMD tree lanes; apply extra scrutiny.
    "amd": {
        "gbdt-symmetric": ("catboost-cpu",),
        "gbdt-symmetric-1000": ("catboost-cpu",),
        "gbdt-depthwise": ("catboost-cpu", "xgboost-gpu", "xgboost-cpu"),
        # FAIRNESS FIX (2026-10-30): AMD's ROCm LightGBM (amd_lightgbm) races on the GPU, as lightgbm-cuda on NVIDIA
        "gbdt-lossguide": ("catboost-cpu", "xgboost-gpu", "xgboost-cpu", "lightgbm-cuda", "lightgbm-cpu"),
        "rf": ("sklearn-rf-cpu", "lightgbm-cpu"),
        "et": ("sklearn-et-cpu", "lightgbm-cpu"),
        "iforest": ("sklearn-iforest-cpu",),
    },
}


# ---------------------------------------------------------------------------
# THE GBDT TASK LANES (lane bench-board-gbdt-tasks). Ranking, multiclass and
# categorical fits of the public GradientBoosting, raced in the trees family
# through the same driver. Each lane runs only the board datasets it has a
# task for, mapped to the driver's dataset name; the objectives and every
# mismatch are tools/speed_gbdt_arm.py's TASK_LANES (the race's lane_config).
# ---------------------------------------------------------------------------

TREE_TASK_LANES = ("gbdt-rank-yetirank", "gbdt-rank-pairlogit", "gbdt-multiclass",
                   "gbdt-categorical", "gbdt-ordered")

#: board dataset -> the driver's --dataset, per task lane. Istella-S is the
#: learning-to-rank set (query ids from istella_rank.npz); multiclass is
#: taxi's tip-share band (4 classes) and Istella-S's grade (5 classes);
#: categorical is taxi with its id columns declared categorical. criteo, the
#: categorical set the driver also knows, is not in the R2 store, so it is
#: not a board dataset (docs/BENCH_BOARD.md, "The GBDT task lanes").
TREE_TASK_DATASETS = {
    "gbdt-rank-yetirank": {"istella": "istellarank"},
    "gbdt-rank-pairlogit": {"istella": "istellarank"},
    "gbdt-multiclass": {"taxi": "taximc", "istella": "istellamc"},
    "gbdt-categorical": {"taxi": "taxicat"},
    "gbdt-ordered": {"taxi": "taxi", "istella": "istella"},
}

#: data files a driver dataset reads beyond its board dataset's own cache
#: (keys of DATA_FILES).
TREE_TASK_EXTRA_DATA = {"istellarank": ("istella-rank",)}

#: The rosters. The libraries run each lane's closest objective (TASK_LANES);
#: LightGBM has no pairwise logistic objective, so gbdt-rank-pairlogit has no
#: LightGBM arm. Same device policy as the gbdt lanes.
_TASK_APPLE = ("catboost-cpu", "xgboost-cpu", "lightgbm-cpu")
_TASK_NVIDIA = ("catboost-gpu", "xgboost-gpu", "lightgbm-cuda")
_TASK_AMD = ("catboost-cpu", "xgboost-gpu", "xgboost-cpu", "lightgbm-cpu")


def _no_lgbm(arms):
    return tuple(a for a in arms if not a.startswith("lightgbm-"))


for _v, _arms in (("apple", _TASK_APPLE), ("nvidia", _TASK_NVIDIA), ("amd", _TASK_AMD)):
    for _lane in TREE_TASK_LANES:
        TREE_OPPONENTS[_v][_lane] = _no_lgbm(_arms) if _lane == "gbdt-rank-pairlogit" else _arms
    # Ordered boosting: CatBoost only, as gbdt-symmetric
    TREE_OPPONENTS[_v]["gbdt-ordered"] = TREE_OPPONENTS[_v]["gbdt-symmetric"]
    # smoke-fixes (2026-10-14; gbdt-multiclass: "missing parameter/version probe: xgboost-gpu,
    # lightgbm-cuda"): the driver refuses both by name on every device (speed_gbdt_arm.py
    # xgboost_arms DIFFERENT-GROWER: no oblivious grower for MultiClass; lightgbm_arms MIN-CHILD),
    # so a roster listing them only refused the preflight. CatBoost is the lane's opponent, as
    # on gbdt-symmetric.
    TREE_OPPONENTS[_v]["gbdt-multiclass"] = TREE_OPPONENTS[_v]["gbdt-symmetric"]
    # smoke-fixes (2026-10-14; AMD trees/gbdt-categorical/taxi, gbdt-rank-pairlogit/istella,
    # gbdt-rank-yetirank/istella: "missing parameter/version probe: xgboost-gpu"): the same for the
    # other task lanes. The driver refuses XGBoost and LightGBM by name on every device there
    # (speed_gbdt_arm.py xgboost_arms / lightgbm_arms CATEGORICAL-ALGORITHM on declared categorical
    # columns; xgboost_rank_arms / lightgbm_rank_arms DIFFERENT-ALGORITHM, unconditional). On AMD the
    # GPU-first roster kept only xgboost-gpu, so the race had no opponent that can build. CatBoost is
    # these lanes' opponent, as on gbdt-symmetric (catboost-gpu on NVIDIA; on AMD, with no AMD GPU
    # build, catboost-cpu under the CPU-where-no-GPU-path rule, as gbdt-symmetric already races).
    for _task in ("gbdt-categorical", "gbdt-rank-pairlogit", "gbdt-rank-yetirank"):
        TREE_OPPONENTS[_v][_task] = TREE_OPPONENTS[_v]["gbdt-symmetric"]
DATA_FILES["istella-rank"] = "istella/istella_rank.npz"

#: FAIRNESS FIX (lane quality-fix-identical, 2026-10-15): opponent arms a trees task lane refuses by
#: name in tools/speed_gbdt_arm.py (2026-10-13 audit) are refused on every board too. The rosters above
#: stopped racing them, but cells measured before the audit still came back through the main-board
#: ingest's opponent copy (tools/main_board_ingest.py copy_opponents): trees/gbdt-rank-pairlogit/istella
#: showed xgboost-gpu (depthwise rank:pairwise, sampled pairs) as its best opponent, ndcg10 0.7384 vs
#: ours 0.7200; against CatBoost's PairLogit on oblivious trees ours is NEAR (0.71995 vs 0.71962).
#: Unconditional refusals only (gbdt-categorical's depends on declared categorical columns).
#: lane -> ((arm prefix, reason), ...)
REFUSED_LANE_ARMS = {
    "gbdt-rank-pairlogit": (
        ("xgboost-", "DIFFERENT-ALGORITHM: XGBoost rank:pairwise grows depthwise trees over sampled pairs; "
                     "ours and CatBoost fit PairLogit over every pair on oblivious trees (2026-10-13 audit)"),
        ("lightgbm-", "DIFFERENT-ALGORITHM: LightGBM has no pairwise logistic objective without NDCG "
                      "weighting (2026-10-13 audit)"),
    ),
    "gbdt-rank-yetirank": (
        ("xgboost-", "DIFFERENT-ALGORITHM: XGBoost rank:ndcg on depthwise trees vs YetiRank on oblivious "
                     "trees (2026-10-13 audit)"),
        ("lightgbm-", "DIFFERENT-ALGORITHM: LightGBM lambdarank on leaf-wise trees vs YetiRank on oblivious "
                      "trees (2026-10-13 audit)"),
    ),
    "gbdt-multiclass": (
        ("xgboost-", "DIFFERENT-GROWER: one depthwise tree per class per round vs one oblivious vector-leaf "
                     "tree (2026-10-13 audit)"),
        ("lightgbm-", "DIFFERENT-GROWER: one leaf-wise tree per class per round vs one oblivious vector-leaf "
                      "tree (2026-10-13 audit)"),
    ),
}


_CLASSICAL_REFUSED = None


def classical_refused_arms():
    """tools/classical_two_datasets.py REFUSED_ARMS ({(lane, arm): reason}), read from its source as a literal
    (that module imports numpy at load; the board and the main-board ingest are standard library only)."""
    global _CLASSICAL_REFUSED
    if _CLASSICAL_REFUSED is None:
        import ast
        table = {}
        try:
            tree = ast.parse(Path(__file__).with_name("classical_two_datasets.py").read_text())
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "REFUSED_ARMS"
                                                        for t in node.targets):
                    table = ast.literal_eval(node.value)
        except (OSError, SyntaxError, ValueError):
            table = {}
        _CLASSICAL_REFUSED = dict(table)
    return _CLASSICAL_REFUSED


def refused_lane_arm(lane, arm, family=None):
    """The refusal reason when `lane` refuses opponent `arm` by name, else None: REFUSED_LANE_ARMS (trees,
    by prefix) and, since 2026-10-22, every by-name refusal of the drivers' own tables (exact arm):
    classical_two_datasets.REFUSED_ARMS (torch-gpu-eigh on ols, harness-written torch k-means / kNN / PCA),
    bench_board_more.REFUSED (cuML ridge / lasso / elasticnet, scikit-learn linearsvc / linearsvr, tsvd, ...)
    and each algos lane's `refused`. Before, the main-board ingest copied cells of those arms forward from
    boards measured before the 2026-10-13 audit and showed them as the best opponent (LinearRegression vs
    torch-gpu-eigh, Ridge vs cuML: ~/mojolearn-evidence/audit-20261022/measurement_coverage.md section 5).
    `family` scopes the exact tables when the caller knows it (lane names are unique per family)."""
    arm = str(arm or "")
    for prefix, why in REFUSED_LANE_ARMS.get(lane, ()):
        if arm.startswith(prefix):
            return why
    if family in (None, "classical"):
        why = classical_refused_arms().get((lane, arm))
        if why:
            return "refused by name (2026-10-13 audit): " + why
    if family in (None, "classical2"):
        why = MORE.REFUSED.get((lane, arm))
        if why:
            return "refused by name (2026-10-13 audit): " + why
    if family in (None, "algos"):
        why = ((ALGOS.LANES.get(lane) or {}).get("refused") or {}).get(arm)
        if why:
            return "refused by name (2026-10-13 audit): " + why
    return None


def refuse_lane_arm_cells(lane, cells, family=None):
    """Mark every cell of an arm `lane` refuses REFUSED(reason) (`_refuse_cell`: times and quality
    withdrawn, kept under `withdrawn`). Returns the number refused. Our own cells are never touched."""
    n = 0
    for c in cells or []:
        if c.get("library") == "mojolearn" or str(c.get("arm", "")).startswith("ours"):
            continue
        why = refused_lane_arm(lane, c.get("arm"), family or c.get("family"))
        if why and not str(c.get("status", "")).startswith("REFUSED"):
            _refuse_cell(c, why)
            n += 1
    return n
R2_KEYS["istella-rank"] = "gbm-bench/istella/istella_rank.npz"


def tree_task_datasets(lane, datasets):
    """The board datasets a trees lane runs: every requested one for the
    original lanes, only those with a task for a task lane."""
    table = TREE_TASK_DATASETS.get(lane)
    return list(datasets) if table is None else [d for d in datasets if d in table]


def tree_driver_dataset(lane, dataset):
    return TREE_TASK_DATASETS.get(lane, {}).get(dataset, dataset)


def race_data_keys(race):
    """DATA_FILES keys a race needs (its dataset and any side file)."""
    keys = [race["dataset"]]
    if race["family"] == "trees":
        keys += list(TREE_TASK_EXTRA_DATA.get(tree_driver_dataset(race["lane"], race["dataset"]), ()))
    return keys


def tree_devices(vendor, lane):
    """forest_speed_arm.py --devices for this vendor and lane."""
    if vendor == "apple":
        return "cpu"
    if vendor == "amd":
        return "cpu,gpu"
    return "cpu,gpu" if lane == "et" else "gpu"


#: Classical opponents, exact arm names built by tools/classical_two_datasets.py.
#: FAIRNESS FIX (2026-10-13 audit): kmeans and knn listed `torch-gpu`, k-means
#: and kNN that tools/classical_two_datasets.py writes from torch ops (not a
#: library), as the GPU opponent on every vendor. It is dropped from those two
#: lanes (the driver also refuses it by name, REFUSED_ARMS); AMD and Apple
#: have no library GPU k-means or kNN installed, so those races have only the
#: CPU opponent. Results raced before this change were wrong for these lanes;
#: apply extra scrutiny.
# FAIRNESS FIX (2026-10-13 audit): pca raced torch-gpu, a covariance eigh our harness wrote from
# torch ops (classical_two_datasets.TorchPCA), as an opponent on every vendor. It is removed from
# the pca rosters below (Apple and AMD keep scikit-learn, NVIDIA cuML). Results raced before this
# change were wrong for this lane; apply extra scrutiny.
CLASSICAL_OPPONENTS = {
    "apple": {
        "kmeans": ("sklearn-cpu",),
        "pca": ("sklearn-cpu",),
        # FAIRNESS FIX (2026-10-13 audit): torch-gpu-eigh is harness-written and refused
        # (classical_two_datasets.REFUSED_ARMS); torch-gpu is torch.linalg.lstsq(driver='gels'),
        # which MPS does not implement, so Apple has no torch OLS arm. Results raced before this
        # change were wrong for this lane; apply extra scrutiny.
        "ols": ("sklearn-cpu",),
        "knn": ("sklearn-cpu",),
        "kde": ("sklearn-cpu",),
        "svc": ("sklearn-cpu",),
        "dbscan": ("sklearn-cpu",),
        "hdbscan": ("sklearn-cpu",),
    },
    "nvidia": {                              # bench_all_ours.sh's classical_arms_for
        "kmeans": ("cuml-gpu",),
        "pca": ("cuml-gpu",),
        "ols": ("cuml-gpu", "torch-gpu"),    # FAIRNESS FIX (2026-10-13 audit): -eigh refused
        "knn": ("cuml-gpu",),
        "kde": ("cuml-gpu",),
        "svc": ("cuml-gpu",),
        "dbscan": ("cuml-gpu",),             # cuml-gpu-rbc overflows at 1M rows
        "hdbscan": ("cuml-gpu",),
    },
    "amd": {                                 # the AMD arms (first raced by the Hot Aisle classical leg, removed 2026-11-18)
        # FAIRNESS FIX (2026-10-13 audit, the author's correction): the harness-written torch
        # k-means / kNN are REPLACED by a library on AMD, hipVS (AMD's cuVS port, AMD_HIPVS
        # below): hipvs-gpu races, and scikit-learn on the CPU drops out by gpu_opponents_first.
        # UNVERIFIED AT RUNTIME (no AMD box has run hipVS). Results raced before this change were
        # wrong for these lanes; apply extra scrutiny.
        "kmeans": ("sklearn-cpu", "hipvs-gpu"),
        "pca": ("sklearn-cpu",),
        "ols": ("sklearn-cpu", "torch-gpu"), # FAIRNESS FIX (2026-10-13 audit): -eigh refused
        "knn": ("sklearn-cpu", "hipvs-gpu"),
        "kde": ("sklearn-cpu",),
        "svc": ("sklearn-cpu",),
        "dbscan": ("sklearn-cpu",),
        "hdbscan": ("sklearn-cpu",),
    },
}

def family_lanes(fam):
    return {"trees": TREE_LANES + TREE_TASK_LANES, "classical": CLASSICAL_LANES,
            "classical2": MORE_LANES,
            "neural": NEURAL_LANES, "algos": ALGOS_LANES}[fam]


#: classical2 opponent pins, per vendor, installed beside the trees set when
#: the family is planned. umap-learn's numba and pynndescent are pinned with
#: it so the resolver cannot move them. NVIDIA races cuML and cuVS (the
#: rapids set) and statsmodels; an opponent that is not pinned for a vendor
#: is named in bench_board_more.NOT_PLANNED, never dropped silently.
MORE_PINS = {
    "apple": ["umap-learn==0.5.12", "pynndescent==0.6.0", "numba==0.67.0",
              "statsmodels==0.15.0", "faiss-cpu==1.15.1"],
    "amd": ["umap-learn==0.5.12", "pynndescent==0.6.0", "numba==0.67.0",
            "statsmodels==0.15.0", "faiss-cpu==1.15.1"],
    "nvidia": ["statsmodels==0.15.0"],
}


#: Per-round ceilings for the classical racer. A DBSCAN round on Istella-S is
#: about 337 s on an H100 (bench_all_ours.sh); a CPU opponent on a Mac is
#: longer, so the defaults here are generous. Long runs are expected.
def classical_round_seconds(lane, dataset, vendor):
    if lane in ("dbscan", "hdbscan"):
        return 3600 if dataset == "istella" else 1800
    return 1800 if vendor == "apple" else 900


#: DBSCAN eps and min_samples: the cuML benchmark's (eps=3, min_samples=2 on
#: every dataset, tools/bench_board_harness.py), constants of the racer
#: (classical_two_datasets.DBSCAN_EPS / DBSCAN_MIN_SAMPLES) since 2026-09-29.

#: Classical block each lane reads (classical_two_datasets.BLOCK_OF).
CLASSICAL_BLOCK = {"kmeans": "big", "pca": "big", "ols": "big", "knn": "knn",
                   "kde": "kde", "svc": "svc", "dbscan": "dbscan", "hdbscan": "dbscan"}

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

#: Torch pins. Mac: the version the skgpu pixi env solved (pixi.lock
#: osx-arm64/pytorch-2.13.0). AMD: torch==2.13.0+rocm7.1 from the PyTorch
#: ROCm 7.1 index since the 2026-10-13 fairness audit (before: the ROCm 6.4.1
#: cp312 wheels of tools/classical_two_datasets_leg.sh, torch 2.6.0; see
#: AMD_TORCH_ROCM below). NVIDIA: the Mac's torch
#: version built for CUDA 12.9 (torch==2.13.0+cu129 from the PyTorch cu129
#: index, which requires cuda-toolkit 12.9.1, inside the RAPIDS 26.8 sets'
#: cuda-toolkit 12.*), in a CLEAN venv. 2026-09-29: the image's torch
#: 2.4.1+cu124 through --system-site-packages broke cuML: the image's
#: dist-packages/nvidia/__init__.py is a regular package, which shadows the
#: venv's `nvidia` namespace, so nvidia.libnvcomp did not import, libcudf.so
#: did not load, and every cuML arm refused (ImportError: libcudf.so).
#: --system-site-packages is refused on NVIDIA for that reason.
# FAIRNESS FIX (2026-10-13 audit): the AMD default was torch 2.6.0+rocm6.4.1 (the hash-pinned
# repo.radeon.com cp312 wheels kept here as AMD_TORCH_ROCM_OLD), an outdated release: the
# opponents-20261006 AMD board's /root/opponent-venv held it, and on the same MI325X host torch
# 2.13.0+rocm7.1 (the 2026-09-30 board, --torch-spec torch==2.13.0+rocm7.1 --torch-index-url
# https://download.pytorch.org/whl/rocm7.1) ran the same torch arms 1.7-9.4x faster. The AMD default
# is now the current release, torch==2.13.0+rocm7.1 from the PyTorch ROCm 7.1 index, the same
# torch version as Apple and NVIDIA. A venv built before this change (or with --skip-install over
# an old venv) must be rebuilt. Results raced before this change were wrong for every AMD torch
# arm; apply extra scrutiny.
AMD_TORCH_ROCM_OLD = (
    "https://repo.radeon.com/rocm/manylinux/rocm-rel-6.4.1/pytorch_triton_rocm-3.2.0%2Brocm6.4.1."
    "git6da9e660-cp312-cp312-linux_x86_64.whl"
    "#sha256=1d97c15798bf178299328032141a21d9777e7cdef59d5a7e3ac74e297c17198e "
    "https://repo.radeon.com/rocm/manylinux/rocm-rel-6.4.1/torch-2.6.0%2Brocm6.4.1.git1ded221d-"
    "cp312-cp312-linux_x86_64.whl"
    "#sha256=6b141e1a03148b007c6217519cd9947d760123ded5caebadffec22cba7358d2d")
AMD_TORCH_ROCM = "torch==2.13.0+rocm7.1"
#: FAIRNESS FIX (2026-10-13 audit, the author's correction): hipVS, AMD's ROCm-DS port of cuVS
#: (the same `cuvs` Python API: cluster.kmeans, neighbors.brute_force / ivf_flat / ivf_pq /
#: cagra), is the AMD GPU opponent that replaces the harness-written torch k-means and kNN and
#: joins the IVF / CAGRA lanes (arm `hipvs-gpu`). Installed exactly as its install page gives it
#: (rocm.docs.amd.com/projects/hipVS/en/latest/install/install.html, 2026-10-13: Python 3.11 or
#: 3.12, `pip install amd-hipvs==1.0.0 --extra-index-url=https://pypi.amd.com/rocm-7.2.3/simple/`);
#: its Python packages need CuPy with ROCM_HOME set (its build page). UNVERIFIED AT RUNTIME: no AMD
#: box has installed or run it (2026-10-13), and the index targets ROCm 7.2.3, so a box on an older
#: ROCm may fail the install, which leaves the hipvs-gpu arms refusing by name. Results raced
#: before this change were wrong for those lanes; apply extra scrutiny.
AMD_HIPVS_INDEX = "https://pypi.amd.com/rocm-7.2.3/simple/"
AMD_HIPVS = ["amd-hipvs==1.0.0", "amd-cupy==13.5.1"]
DEFAULT_TORCH_SPEC = {"apple": "torch==2.13.0", "nvidia": "torch==2.13.0+cu129",
                      "amd": AMD_TORCH_ROCM}
#: FAIRNESS FIX (2026-10-13 audit): torchvision's build for each default torch (torch 2.13 pairs
#: with torchvision 0.28), installed from the same index right after torch.
DEFAULT_TORCHVISION_SPEC = {"apple": "torchvision==0.28.0", "nvidia": "torchvision==0.28.0+cu129",
                            "amd": "torchvision==0.28.0+rocm7.1"}
#: an EXTRA index for the default torch spec (PyPI stays the main index)
DEFAULT_TORCH_EXTRA_INDEX = {"nvidia": "https://download.pytorch.org/whl/cu129",
                             "amd": "https://download.pytorch.org/whl/rocm7.1"}
#: OUR CPU IS NEVER RACED (Andrew, Oct 2 2026, hard rule). `ours-cpu` is the
#: name old records used for our IDENTICAL estimator under MOJOLEARN_VENDOR=cpu;
#: nothing plans, runs, times, ratios or renders it now, and strip_our_cpu drops
#: it (and any other cell of ours on the CPU) from a record on load and render.
#: The host column gives same-bits digests only (lq ID, tools/aft_idcheck.sh).
CPU_ARM = "ours-cpu"


#: The neural family's one extra pin: einops, which checks/native_tests/fixtures/mamba/gen_corpus.py's
#: verbatim selective_scan_ref (the Mamba-1 torch twin) imports (pixi.toml
#: carries einops >= 0.8 for the same reference).
NEURAL_PINS = ["einops==0.8.1",
               # FAIRNESS FIX (2026-10-13 audit): the LM and transformer torch arms ran
               # harness-written twins; they now run transformers' own Llama classes
               # (bench_board_neural.TRANSFORMERS_PIN, the version lane/mamba-opp pinned for
               # mamba_ssm), on every vendor. Results raced before this change were wrong for
               # these lanes; apply extra scrutiny.
               "transformers==5.17.0"]
#: 2026-10-19 (lane ag-bench): the fit lanes' MLX opponent (bench_board_neural.MlxFitArm), Apple only.
#: The orchestrator may raise the pin; the arm refuses by name on an mlx whose Adam has no bias_correction.
NEURAL_APPLE_PINS = ["mlx==0.26.1"]

# FAIRNESS FIX (2026-10-13 audit): THE REAL MAMBA OPPONENT (tools/bench_board_neural.py
# MAMBA_SSM_VENDOR_ARMS), from lane/mamba-opp facde18cc: mamba_ssm's fused kernels, pinned to the
# state-spaces/mamba commit checks/native_tests/fixtures/mamba/gen_corpus.py cites (its Mamba3 is the heavy-tail A our
# Mamba3Block implements; PyPI's 2.3.2.post1 is an older Mamba-3). Both packages BUILD FROM SOURCE in
# the board's venv against its torch (--no-build-isolation, --no-deps: mamba-ssm's install_requires
# pull tilelang, quack-kernels and an unpinned transformers; transformers is pinned in NEURAL_PINS):
#   nvidia  the pod's CUDA toolkit (/usr/local/cuda nvcc, CUDA 12.x) against torch 2.13.0+cu129;
#           causal-conv1d (the fused path of Mamba/Mamba2 needs it) and mamba-ssm with
#           MAMBA_KEEP_CUDA_BUILD=TRUE (the selective-scan kernel Mamba-1 runs). As built and run on
#           the L40S on 2026-09-29 (release-board-resume-r2).
#   amd     NEW, NEVER BUILT OR RUN (unverified at runtime): both setup.py files take their HIP path
#           when torch is a ROCm build (torch 2.13.0+rocm7.1, AMD_TORCH_ROCM), with ROCm's hipcc
#           (ROCM_HOME=/opt/rocm), PYTORCH_ROCM_ARCH=gfx942 (MI300X / MI325X); the Mamba-2 SSD and
#           Mamba-3 SISO kernels are Triton (ROCm Triton from pytorch-triton-rocm). mamba-ssm-fp32
#           only (TF32 is a CUDA mode).
# A failed build is not fatal: the mamba-ssm arms then refuse by name (mamba_ssm or causal_conv1d does
# not import) in their cells; the pure-PyTorch references are never raced instead. Results raced before this change were wrong for
# these lanes; apply extra scrutiny.
MAMBA_SSM_COMMIT = "e9594ce1c732d97440f0332fdc43170a2294dbfa"
_MAMBA_SSM_TOOLS = ["ninja==1.13.2", "wheel==0.48.0", "packaging==26.3", "setuptools==84.0.0"]
MAMBA_SSM_PINS = {"nvidia": list(_MAMBA_SSM_TOOLS), "amd": list(_MAMBA_SSM_TOOLS)}
MAMBA_SSM_BUILD = {v: ["causal-conv1d==1.7.0",
                       "mamba-ssm @ git+https://github.com/state-spaces/mamba@" + MAMBA_SSM_COMMIT]
                   for v in ("nvidia", "amd")}
MAMBA_SSM_BUILD_ENV = {"MAMBA_FORCE_BUILD": "TRUE", "MAMBA_KEEP_CUDA_BUILD": "TRUE",
                       "CAUSAL_CONV1D_FORCE_BUILD": "TRUE"}
#: the AMD build's extra environment (gfx942: MI300X and MI325X)
MAMBA_SSM_BUILD_ENV_AMD = {"PYTORCH_ROCM_ARCH": "gfx942", "HIP_ARCHITECTURES": "gfx942"}


def mamba_ssm_install_steps(python, vendor, opponent_wheels=None):
    """[(argv, extra env)] that install the mamba-ssm opponent into `python`'s venv on `vendor`
    ([] where it is not planned: Apple). With --opponent-wheels the two builds come from that
    directory's prebuilt wheels instead."""
    if vendor not in MAMBA_SSM_BUILD:
        return []
    pip = [python, "-m", "pip", "install", "--no-input", "--disable-pip-version-check"]
    local = ["--no-index", "--find-links", os.path.abspath(opponent_wheels)] if opponent_wheels else []
    env = dict(MAMBA_SSM_BUILD_ENV)
    env["MAX_JOBS"] = str(max(1, min(32, os.cpu_count() or 1)))
    if vendor == "nvidia":
        if os.path.isdir("/usr/local/cuda") and not os.environ.get("CUDA_HOME"):
            env["CUDA_HOME"] = "/usr/local/cuda"
    else:
        env.update(MAMBA_SSM_BUILD_ENV_AMD)
        if os.path.isdir("/opt/rocm") and not os.environ.get("ROCM_HOME"):
            env["ROCM_HOME"] = "/opt/rocm"
    builds = MAMBA_SSM_BUILD[vendor]
    if opponent_wheels:           # a wheel directory holds the built wheels by name
        builds = [b.split(" @ ", 1)[0] for b in builds]
    return [(pip + local + MAMBA_SSM_PINS[vendor], {}),
            (pip + local + ["--no-build-isolation", "--no-deps"] + builds, env)]


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


#: {(abs path, size, mtime_ns): sha256} of the data files this process has hashed (lane ab-harness-speed,
#: 2026-11-24): a timed board process hashed every race's dataset files twice per race (the plan audit and the race's
#: own evidence), the istella and taxi blocks of 0.4-1.8 GB each, outside any timed call but between timed races.
#: A file is hashed once per process for one (size, mtime): a rewritten file changes its stamp and is hashed again,
#: the same rule the smoke worker's _box_once key has always used.
_SHA256_SEEN = {}


def sha256_file(path, chunk=1 << 20):
    """sha256 of a file, once per process for one (path, size, mtime)."""
    st = os.stat(path)
    key = ("sha256", os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if _in_smoke_worker():
        return _box_once(key, lambda: _sha256_file(path, chunk))
    if key not in _SHA256_SEEN:
        _SHA256_SEEN[key] = _sha256_file(path, chunk)
    return _SHA256_SEEN[key]


def _sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


_SMALL_ROWS = []


def _small_rows():
    """tools/bench_board_small_rows.py, loaded once per process."""
    if not _SMALL_ROWS:
        _SMALL_ROWS.append(_load_tool("bench_board_small_rows"))
    return _SMALL_ROWS[0]


def _load_tool(name):
    """A tools/ module by path (tools/ is not a package)."""
    path = os.path.join(HERE, name + ".py")
    spec = importlib.util.spec_from_file_location("bench_board_" + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _smoke_inproc():
    """tools/smoke_inproc.py (one module per process): the campaign smoke's in-process seams."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import smoke_inproc
    return smoke_inproc


def _in_smoke_worker():
    """True only inside the campaign smoke's one worker process (tools/smoke_worker.py)."""
    return os.environ.get("MOJOLEARN_SMOKE_IN_PROCESS") == str(os.getpid())


def _box_once(key, fn):
    """fn(), or inside the smoke worker fn() once per process for `key`: box facts that cannot change between
    two recipes of one smoke (the box fingerprint, the repo commit, a data file's bytes, the driver version)."""
    return _smoke_inproc().once(key, fn) if _in_smoke_worker() else fn()


#: The classical2 driver's tables (its module imports nothing beyond the
#: standard library at import time, so the orchestrator can read them).
MORE = _load_tool("bench_board_more")
MORE_LANES = MORE.LANE_ORDER

#: The algorithm-expansion driver's tables (standard library only at import):
#: one race per new algorithm and dataset, its opponents per vendor, its R2
#: keys; our side SKIPS by name ("SKIPPED: not built yet") until the lane's
#: class is in the installed wheel.
ALGOS = _load_tool("bench_board_algos")
ALGOS_LANES = ALGOS.LANE_ORDER

#: The neural driver's tables (standard library only at import time): its
#: lanes, the data each reads (no R2 dataset: inputs are built from seed 7)
#: and the torch arms per vendor and lane, one per fast setting torch
#: supports there (eager/compile x fp32/tf32/bf16; TF32 on NVIDIA CUDA only;
#: the CPU *Inference lanes race torch on the CPU).
NEURAL = _load_tool("bench_board_neural")
NEURAL_LANES = NEURAL.LANES
NEURAL_DATA = dict(NEURAL.DATA_OF)
NEURAL_OPPONENTS = {v: {lane: NEURAL.opponents(v, lane) for lane in NEURAL_LANES} for v in VENDORS}

#: INFERENCE cells (tools/bench_board_infer.py): after a race's fit rounds each
#: arm predicts with its own fitted model, timed and raced the same way. Trees
#: and the classical kmeans/pca/ols/svc lanes; on unless --no-infer. The cells
#: live in a race record's `infer_cells`, apart from the fit `cells`.
INFER = _load_tool("bench_board_infer")

#: NVIDIA's harnesses (tools/bench_board_harness.py): which lanes take their
#: values, and from which file and commit (standard library only).
HARNESS = _load_tool("bench_board_harness")

#: The opponent store (tools/bench_board_store.py): an opponent is measured once
#: per key (box, device, library version, settings, data, ...) and reused.
STORE = _load_tool("bench_board_store")
WATCHDOG = _load_tool("bench_board_watchdog")

#: Per-arm memory and the our-CPU refusal (standard library only at import).
PROBE = _load_tool("bench_board_probe")

#: A/B LOOP MODE (lane ab-loop-mode, 2026-11-24; AGENTS.md "Candidate evaluation"): the capped-iteration table and the
#: per-race plan each driver applies to our arms (standard library only).
LOOP = _load_tool("ab_loop")


def loop_cap_arg(text):
    """--loop-cap: 'off' (None), 'table' (each valid row's own cap) or a positive integer cap for every valid row."""
    if text in (None, "", "off"):
        return None
    if text == "table":
        return "table"
    k = int(text)
    if k < 1:
        raise argparse.ArgumentTypeError("--loop-cap: off, table or a positive integer")
    return k


def loop_env(ctx, race):
    """{ab_loop.ENV: the race's JSON plan} when the board runs in loop mode, else {}. The plan names the lane's PUBLIC
    cap parameter, the cap and the pins (early stopping off), or mode 'whole' with the table's reason; the driver
    applies it to our arms only (both arms of an A/B are ours, so the cap is equal on both)."""
    cap = ctx.get("loop_cap")
    if cap is None:
        return {}
    plan = LOOP.race_plan(race["family"], race["lane"], None if cap == "table" else cap)
    return {LOOP.ENV: json.dumps(plan, sort_keys=True)}

#: Our PyPI wheels with byte provenance (standard library only): download, SHA-256 against PyPI's
#: JSON digests, install those files, and the loaded-from-those-files check (Andrew 2026-10-14).
PYPI = _load_tool("pypi_wheel_install")


def pypi_wheel_record(manifest):
    """The box's mojolearn.wheel from a PyPI wheel manifest: the core file's name, sha256 and bytes
    (what box_key and the race data hash read) plus the whole manifest under `pypi`."""
    # the package's distribution: mojolearn-core on Linux (0.8.56+), mojolearn on Apple and before
    core = next((f for f in manifest.get("files") or [] if f.get("distribution") in ("mojolearn-core", "mojolearn")), {})
    source = 'candidate' if manifest.get('schema') == 'mojolearn-candidate-wheel-manifest/1' else 'pypi'
    return {"file": core.get("file"), "sha256": core.get("sha256"), "bytes": core.get("bytes"),
            "source": source, "index_url": manifest.get("index_url"),
            "requested": manifest.get("requested"), source: manifest}


def pypi_wheel_guard(args, python, vendor):
    """(wheel record or None, refusal or None). With --wheel-manifest, our timing starts only when
    `python` loads mojolearn (and the vendor plugin) from site-packages, at the manifest's version,
    installed from the manifest's files. A GPU box timing ours with --mojolearn-version and no
    manifest refuses: the cell would carry no wheel provenance."""
    path = getattr(args, "wheel_manifest", None)
    if not path:
        if vendor in ("nvidia", "amd") and args.mojolearn_version and not args.mojolearn_wheel \
                and not getattr(args, "opponents_only", False):
            return None, ("--mojolearn-version %s without --wheel-manifest: ours must come from "
                          "tools/pypi_wheel_install.py files" % args.mojolearn_version)
        return None, None
    try:
        manifest, why = PYPI.verify(os.path.abspath(path), python)
    except (OSError, ValueError) as e:
        return None, "unreadable wheel manifest %s: %s" % (path, e)
    if not why and manifest.get("vendor") != vendor:
        why = "wheel manifest is for %s, this board is %s" % (manifest.get("vendor"), vendor)
    if not why and args.mojolearn_version and manifest.get("version") != args.mojolearn_version:
        why = "wheel manifest is %s, --mojolearn-version %s" % (manifest.get("version"), args.mojolearn_version)
    if why:
        return None, why
    if not args.mojolearn_version:
        args.mojolearn_version = manifest["version"]
    return pypi_wheel_record(manifest), None


def preflight_wheel_record(args, python, vendor, box_checked):
    """Reuse the checked wheel identity without repeating its installed probe."""
    if not box_checked:
        return pypi_wheel_guard(args, python, vendor)
    if args.wheel_manifest:
        return pypi_wheel_record(PYPI.load_manifest(args.wheel_manifest)), None
    return None, None


def installed_artifact_record(wheel, artifact_identity):
    """Distinguish an incremental install from its retained base wheel."""
    components = (artifact_identity or {}).get("component_sources")
    if not components:
        return wheel
    import copy
    record = copy.deepcopy(wheel or {})
    record["base_distribution_source"] = record.get("base_distribution_source", record.get("source"))
    record["source"] = "incremental"
    record["component_sources"] = copy.deepcopy(components)
    record["qualification_scope"] = "Base wheel provenance plus pinned rebuilt components; not the unmodified published wheel"
    return record

#: The two clocks (tools/board_clock_audit.py, standard library only): per cell
#: the whole-operation clock (incl. the host-to-device copy) and the kernel-only
#: clock where stored fields give them, and each opponent ratio on its clock
#: (kernel for a torch GPU arm, whole otherwise; AGENTS.md measurement item 6).
#: Derived at render time only; the stored cells and ratios are untouched.
CLOCKS = _load_tool("board_clock_audit")
#: The box table and the per-row hardware / version fields (standard library only).
# Andrew 2026-10-10: every row names its exact hardware and version; never mix GPU models in a column.
HW = _load_tool("board_hardware")
# lane harness-evidence (2026-10-14): which recorded quality errors are scorer failures, and the call line per arm
BQ = _load_tool("board_quality")
CALLS = _load_tool("race_call_line")
# smoke-fixes r13 (Andrew 2026-10-14): lanes racing more than one explicit own configuration, each
# paired with the opponents it matches (standard library only)
PAIR = _load_tool("board_pairing")
#: every own arm a paired lane adds beside `ours` (an own arm: library mojolearn)
PAIRED_OWN_ARMS = frozenset(a for t in PAIR.OUR_PAIRINGS.values() for a in t if a != "ours")


def _bb():
    """This module's helpers, for bench_board_infer (it imports nothing from here)."""
    return types.SimpleNamespace(**globals())


# ---------------------------------------------------------------------------
# Vendor and modes
# ---------------------------------------------------------------------------

def detect_vendor(system=None, which=shutil.which, exists=os.path.exists):
    """'apple', 'nvidia' or 'amd'. NVIDIA wins when both tools exist (a CUDA
    image with rocm-smi installed is still an NVIDIA box), as in
    speed_gbdt_arm.accel_vendor. None when nothing is recognized."""
    system = system or platform.system()
    if system == "Darwin":
        return "apple"
    if which("nvidia-smi"):
        return "nvidia"
    if which("rocm-smi") or exists("/dev/kfd"):
        return "amd"
    return None


def modes_for(vendor, requested=None):
    """Apple: fast AND identical by default. NVIDIA and AMD: identical by default.
    `requested` narrows that set, or names `fast` on NVIDIA and AMD: `fast` is
    reopened there (AGENTS.md part 2, Andrew 2026-11-22) and their wheels carry
    a fast core library (mojolearn_core_<target>_fast beside _identical),
    so a fast measurement (tools/ops/paper_compare_job.sh PC_NUMERIC_MODE=fast,
    lane fast-measure-prep 2026-12-03) asks for it by name."""
    default = ("fast", "identical") if vendor == "apple" else ("identical",)
    if not requested:
        return list(default)
    want = [m.strip().lower() for m in requested.split(",") if m.strip()]
    bad = [m for m in want if m not in MODES]
    if bad:
        raise SystemExit(
            "bench_board: REFUSING --modes %s on %s: the modes are %s"
            % (",".join(want), vendor, ",".join(MODES)))
    # stable order: fast before identical
    return [m for m in MODES if m in want]


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------

def rows_tag(rows):
    return "full" if not rows else str(int(rows))


def race_id(family, lane, dataset, rows, shape=None):
    if family == "neural":
        return "neural/%s/%s/shape=%s" % (lane, dataset, shape or "full")
    return "%s/%s/%s/rows=%s" % (family, lane, dataset, rows_tag(rows))


#: the mode of the `ours` arm in a driver's worker (tools/classical_two_datasets.py ours_arm_mode): set by this
#: board for a race whose `ours` arm is fast (fast_only_ours), read by every driver's _worker_env
OURS_MODE_ENV = "MOJOLEARN_BENCH_OURS_MODE"


def fast_only_ours(modes, vendor):
    """A fast-only plan off Apple (lane fast-measure-prep, 2026-12-03): the box's one own arm is `ours`, run fast,
    so a fast measurement keeps the arm names of the identical board and the compare's rows (tools/paper_compare.py,
    tools/ops/targeted_rows.py) match by arm as before; the cell's mode says fast. Apple keeps `ours-fast`."""
    return vendor not in (None, "apple") and list(modes) == ["fast"]


def ours_mode_env(race):
    """The driver environment that runs a race's `ours` arm in its planned mode ({} for identical)."""
    mode = (race.get("our_arms") or {}).get("ours")
    return {OURS_MODE_ENV: mode} if mode and mode != "identical" else {}


def our_arms(family, modes, lane=None, vendor=None):
    """driver arm name -> numeric mode, for our arms in one race. Our GPU
    only: the board never races our CPU (Andrew, Oct 2 2026)."""
    if fast_only_ours(modes, vendor):
        out = {"ours": "fast"}
        if family == "trees":
            for arm in PAIR.extra_own_arms(lane):
                out[arm] = "fast"
        return out
    if family == "neural":
        # identical on every vendor; FAST (`ours-fast`) only where modes_for
        # admits fast, which is the Apple box (the Apple FAST neural tier)
        out = {}
        if "identical" in modes:
            out["ours"] = "identical"
        if "fast" in modes:
            out["ours-fast"] = "fast"
        return out
    if family == "classical2" and lane and not MORE.has_fast(lane):
        # an estimator whose binding ships no FAST tier is identical only
        return {"ours": "identical"} if "identical" in modes else {}
    if family == "trees":
        if modes == ["fast", "identical"]:
            out = {"ours": "identical", "ours-ab": "fast"}
        else:
            out = {"ours": modes[0]}
        # smoke-fixes r13: a paired lane's other own configurations (tools/board_pairing.py), in
        # the primary arm's mode; the driver builds each of them beside `ours`
        for arm in PAIR.extra_own_arms(lane):
            out[arm] = out["ours"]
        return out
    out = {}
    if "identical" in modes:
        out["ours"] = "identical"
    if "fast" in modes:
        out["ours-fast"] = "fast"
    return out


def _is_cpu_arm(arm):
    return re.search(r"-cpu(?:-|$)", arm) is not None


def gpu_opponents_first(opp):
    """Andrew, Oct 2 2026: when a race has any GPU opponent, only GPU opponents
    race and every CPU opponent is dropped (sklearn included). A race with no
    GPU opponent at all keeps its CPU opponents."""
    gpu = [a for a in opp if not _is_cpu_arm(a)]
    return gpu if gpu else list(opp)


def _ours_runs_on_cpu(family, lane, arm):
    """True when a planned `ours*` arm would time our CPU: the ours-cpu arm, or a
    neural lane whose public class is the host binding."""
    if arm == CPU_ARM or PROBE.is_our_cpu_arm(arm):
        return True
    return arm_library(arm) == "mojolearn" and family == "neural" and \
        NEURAL.DEVICE_OF.get(lane) == "cpu"


def enforce_gpu_only(races):
    """LOCKED (Andrew, Oct 2 2026): the board races only OUR GPU, and our GPU races
    GPU opponents only unless a race has no GPU opponent at all. Any plan that
    breaks this stops the board before anything runs. There is no switch."""
    bad = []
    for r in races:
        for a in r["our_arms"]:
            if _ours_runs_on_cpu(r["family"], r["lane"], a):
                bad.append("%s: our arm %s runs on the CPU" % (r["id"], a))
        opp = r.get("opponents") or []
        if any(_is_cpu_arm(a) for a in opp) and any(not _is_cpu_arm(a) for a in opp):
            bad.append("%s: CPU opponents %s race beside GPU ones" % (
                r["id"], ",".join(a for a in opp if _is_cpu_arm(a))))
    if bad:
        raise SystemExit("bench_board: GPU-only board violated (our CPU never races; CPU "
                         "opponents only where no GPU opponent exists):\n  " + "\n  ".join(bad))
    return races


def gpu_opponents_only(races, vendor):
    """Explicit GPU-only scope, including races with no GPU library opponent."""
    out = []
    for race in races:
        opponents = [a for a in race["opponents"] if arm_device(a, vendor) == "gpu"]
        ours = dict(race["our_arms"])
        if race.get("our_pairing"):
            # FAIRNESS FIX (2026-10-13 audit): a CPU-only pairing must not
            # add an unpaired own configuration to a GPU-only campaign.
            pairing = race["our_pairing"]
            ours = {a: mode for a, mode in ours.items()
                    if any(PAIR.pairs({PAIR.PAIRS_FIELD: pairing.get("ours" if a == "ours-ab" else a, [])}, opponent)
                           for opponent in opponents)}
        arms = [a for a in race["arms"] if a in ours or a in opponents]
        out.append(dict(race, opponents=opponents, our_arms=ours, arms=arms))
    return out


def box_persisted_out(out, env=None):
    """True when this run is wrapped by tools/box_persist_run.sh (MOJOLEARN_BOX_PERSIST=1) and `out` lies inside
    the results dir it persists to R2 (MOJOLEARN_RESULTS_DIR): the evidence then reaches R2 with the whole dir."""
    env = os.environ if env is None else env
    res = env.get("MOJOLEARN_RESULTS_DIR")
    if env.get("MOJOLEARN_BOX_PERSIST") != "1" or not res:
        return False
    res, out = os.path.realpath(res), os.path.realpath(out)
    return out == res or out.startswith(res.rstrip(os.sep) + os.sep)


def composed_stored(path):
    """{lane: the latest stored cell} of the composed-model consistency rows (one JSON object per line with lane,
    status, modules_source_sha256, measured_at); {} when there is no store yet."""
    out = {}
    if path and os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    cell = json.loads(line)
                    out[cell["lane"]] = cell
    return out


def plan_races(vendor, modes, families=FAMILIES, lanes=None, datasets=DATASETS, rows=None,
               neural_shape="full", composed=False, composed_store=None):
    """composed (2026-11-23, Andrew): the composed-model consistency rows (bench_board_neural.ROW_CLASS, read
    only here) are planned ONLY by the once-per-release composed measurement, and then only those whose stored
    cell is missing or whose modules' source changed (bench_board_seqfit.needs_measure); the routine full board
    and the paper set never plan them."""
    races = []
    stored = composed_stored(composed_store) if composed else {}
    for fam in families:
        for lane in family_lanes(fam):
            if lanes and lane not in lanes:
                continue
            if fam == "neural":
                row_class = NEURAL.ROW_CLASS.get(lane)
                if bool(row_class) != bool(composed):
                    continue                  # composed rows only in the composed measurement, and only they
                if row_class and not NEURAL.SEQFIT.needs_measure(lane, stored.get(lane), REPO):
                    continue                  # stored, and no module it uses changed: not measured again
                if NEURAL.DEVICE_OF.get(lane) == "cpu":
                    continue                  # ours would run on the CPU: never raced, no mode
                if neural_shape in NEURAL.LM_ONLY_SHAPES and NEURAL.MODEL_OF.get(lane) != "lm":
                    continue                  # an LM-only shape (target): no dimensions for this model
                # one race per lane: its own data, not taxi/Istella; IDENTICAL
                # everywhere, plus the FAST arm (`ours-fast`) on Apple
                ours = our_arms(fam, modes, lane, vendor)
                # FAIRNESS FIX (2026-10-13 audit): the obsolete Apple fast-only
                # rule silently omitted fit lanes from identical startup checks.
                # The shared identical plan covers Apple, NVIDIA and AMD.
                if not ours:
                    continue
                opp = gpu_opponents_first(NEURAL_OPPONENTS[vendor][lane])
                ds = NEURAL_DATA[lane]
                races.append({
                    "id": race_id(fam, lane, ds, None, neural_shape),
                    "family": fam, "lane": lane, "dataset": ds, "rows": None,
                    "shape": neural_shape,
                    "modes": sorted(set(ours.values()), key=MODES.index), "our_arms": ours,
                    "opponents": list(opp), "arms": list(ours) + list(opp),
                })
                if row_class:
                    races[-1]["row_class"] = row_class
                continue
            if fam == "algos":
                ours = our_arms(fam, modes, lane, vendor)
                only = ALGOS.LANES[lane].get("modes_only")
                if only:
                    # lane measure-lists (2026-12-08): a fast-only feature (mixed-precision training,
                    # tools/bench_board_families.py seq-amp-fit) is planned only in the modes it runs in
                    ours = {arm: m for arm, m in ours.items() if m in only}
                if not ours:
                    continue
                opp = gpu_opponents_first(ALGOS.opponents(vendor, lane))
                # taxi/Istella follow --datasets; a lane's own data (text,
                # taxi-hourly, synthetic, ...) runs whatever --datasets says
                for ds in [d for d in ALGOS.datasets_of(lane) if d not in DATASETS or d in datasets]:
                    races.append({
                        "id": race_id(fam, lane, ds, rows),
                        "family": fam, "lane": lane, "dataset": ds, "rows": rows,
                        "modes": sorted(set(ours.values()), key=MODES.index), "our_arms": ours,
                        "ours_class": list(ALGOS.LANES[lane]["ours"]),
                        "opponents": list(opp), "arms": list(ours) + list(opp),
                    })
                continue
            if fam == "classical2":
                ours = our_arms(fam, modes, lane, vendor)
                if not ours:
                    continue
                opp = gpu_opponents_first(MORE.OPPONENTS[vendor][lane])
                own = MORE.datasets_of(lane)
                # a lane on its own synthetic data runs once, whatever
                # --datasets says; taxi/Istella lanes follow --datasets
                dss = [d for d in datasets if d in own] if set(own) <= set(DATASETS) else list(own)
                for ds in dss:
                    races.append({
                        "id": race_id(fam, lane, ds, rows),
                        "family": fam, "lane": lane, "dataset": ds, "rows": rows,
                        "modes": sorted(set(ours.values()), key=MODES.index), "our_arms": ours,
                        "opponents": list(opp), "arms": list(ours) + list(opp),
                    })
                continue
            for ds in (tree_task_datasets(lane, datasets) if fam == "trees" else datasets):
                opp = gpu_opponents_first(
                    (TREE_OPPONENTS if fam == "trees" else CLASSICAL_OPPONENTS)[vendor][lane])
                ours = our_arms(fam, modes, lane, vendor)
                if fam == "trees" and lane == "gbdt-categorical":
                    # FAIRNESS FIX (2026-10-13 audit): retain only configurations
                    # paired with an opponent actually selected on this vendor.
                    # In particular, CatBoost GPU's no-floor categorical policy
                    # must not create an unused extra arm on Apple or AMD.
                    pairing = PAIR.lane_pairing(lane)
                    ours = {a: mode for a, mode in ours.items()
                            if any(PAIR.pairs({PAIR.PAIRS_FIELD: pairing.get(
                                "ours" if a == "ours-ab" else a, [])}, opponent)
                                   for opponent in opp)}
                races.append({
                    "id": race_id(fam, lane, ds, rows),
                    "family": fam, "lane": lane, "dataset": ds, "rows": rows,
                    "modes": list(modes), "our_arms": ours,
                    "opponents": list(opp),
                    "arms": list(ours) + list(opp),
                })
                if fam == "trees" and PAIR.lane_pairing(lane):
                    # {own arm: [opponent arm globs]}: each opponent is compared with its own arm only
                    races[-1]["our_pairing"] = PAIR.lane_pairing(lane)
    for race in races:
        unsupported = unsupported_our_arms(race)
        if unsupported:
            race["unsupported_arms"] = unsupported
        if race.get("family") == "neural" and race.get("lane") == "gemm-bf16" and "fast" in race.get("our_arms", {}).values():
            race["capability_checks_pending"] = ["installed native Apple FAST BF16 and generic aliases"]
    return enforce_gpu_only(races)


def unsupported_our_arms(race, ctx=None):
    """Public API capabilities, never benchmark-shape exceptions.

    INT8 still requires IDENTICAL. BF16 is an optional native Apple FAST
    capability; planning cannot infer whether the worker's wheel enabled it.
    Execution checks the actual binding before preparation or timing.
    """
    if race.get("family") != "neural" or race.get("lane") not in ("gemm-bf16", "gemm-int8"):
        return {}
    fast = [arm for arm, mode in race.get("our_arms", {}).items() if mode == "fast"]
    if not fast:
        return {}
    if race["lane"] == "gemm-int8":
        return {arm: "UNSUPPORTED(FAST INT8 API requires IDENTICAL: _lowbit_binding.require_identical)"
                for arm in fast}
    probe = (race.get("capability_probes") or {}).get("fast_bf16")
    if ctx is not None:
        probe = probe_fast_bf16_capability(ctx)
        race.setdefault("capability_probes", {})["fast_bf16"] = probe
        race.pop("capability_checks_pending", None)
    if probe is None or probe["supported"]:
        return {}
    return {arm: "UNSUPPORTED(%s)" % probe["reason"] for arm in fast}


def probe_fast_bf16_capability(ctx):
    """Retain a no-compute probe of the same interpreter/binding as the worker."""
    import tempfile
    root = Path(ctx["out"], "raw", "params-only", "capabilities")
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="fast-bf16-", dir=root))
    command = [ctx["python"], "-u", ctx["neural_driver"], "capability-fast-bf16"]
    env = dict(os.environ, MOJOLEARN_NUMERIC_MODE="fast")
    if ctx.get("vendor"):
        # the probe asks the fast core library of this board's vendor (python_capi/README.md MOJOLEARN_LIB_NAME)
        env["MOJOLEARN_BOARD_VENDOR"] = ctx["vendor"]
        env["MOJOLEARN_LIB_NAME"] = ours_library_name("fast", env)
    receipt = dict(command=command, numeric_mode="fast", started=now_utc(),
                   log=str(directory / "probe.log"), gpu_work_submitted=False)
    try:
        with open(directory / "probe.log", "w") as log:
            done = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=60)
        receipt["exit_code"] = done.returncode
        if done.returncode:
            raise RuntimeError("FAST BF16 capability probe failed; inspect " + receipt["log"])
        lines = (directory / "probe.log").read_text().splitlines()
        result = json.loads(lines[-1])
        if result.get("schema") != "mojolearn.fast-bf16-capability.v1" or type(result.get("supported")) is not bool:
            raise ValueError("invalid FAST BF16 capability receipt")
        receipt.update(result, finished=now_utc())
    except Exception as exc:
        receipt.update(status="failed", error=str(exc), finished=now_utc())
        (directory / "probe.json").write_text(json.dumps(receipt, indent=2) + "\n")
        # A crashed or missing probe is never converted into expected unsupported.
        raise
    receipt.update(status="complete", receipt=str(directory / "probe.json"))
    (directory / "probe.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def plan_summary(races):
    by_fam = {}
    for r in races:
        f = by_fam.setdefault(r["family"], {"races": 0, "cells": 0})
        f["races"] += 1
        f["cells"] += len(r["arms"])
    return {"races": len(races), "cells": sum(len(r["arms"]) for r in races),
            "unsupported_races": sum(bool(r.get("our_arms")) and set(r["our_arms"]) <= set(unsupported_our_arms(r)) for r in races),
            "by_family": by_fam}


# ---------------------------------------------------------------------------
# Library / device labels for an arm name
# ---------------------------------------------------------------------------

def arm_library(arm):
    if arm in ("ours", "ours-ab", "ours-fast", "ours-base", CPU_ARM) or arm in PAIRED_OWN_ARMS:
        return "mojolearn"
    head = arm.split("-", 1)[0]
    # FAIRNESS FIX (2026-10-13 audit): the mamba-ssm-* arms (mamba_ssm's own kernels) are
    # library mamba-ssm. Results raced before this change were wrong for this lane; apply extra
    # scrutiny.
    return {"sklearn": "scikit-learn", "umap": "umap-learn", "hf": "tokenizers",
            "mamba": "mamba-ssm"}.get(head, head)


def arm_device(arm, vendor):
    if arm == CPU_ARM:
        return "cpu"
    if arm_library(arm) == "mojolearn":
        return "gpu"
    if arm.endswith("-cpu") or "-cpu-" in arm:
        return "cpu"
    return "gpu"


# ---------------------------------------------------------------------------
# Opponent pins (tools/opponent_wheels.sh is the single source)
# ---------------------------------------------------------------------------

def opponent_pins(path=None):
    """{set name: (extra index or None, [requirement, ...])} parsed from the
    setspec block of tools/opponent_wheels.sh, so the pins cannot drift."""
    path = path or os.path.join(HERE, "opponent_wheels.sh")
    out = {}
    with open(path) as fh:
        for line in fh:
            m = re.match(r'^"([A-Za-z0-9_.-]+)\t(\S+)\t([^"]+)"', line.strip())
            if m:
                idx = None if m.group(2) == "-" else m.group(2)
                out[m.group(1)] = (idx, m.group(3).split())
    return out


#: FAIRNESS FIX (2026-10-13 audit): the pypi.amd.com indexes that publish amd_xgboost 3.2.0 (AMD's
#: ROCm build of the release NVIDIA races, rocm.docs.amd.com/projects/xgboost install page),
#: newest first. Results raced before this change were wrong for the AMD tree lanes; apply extra
#: scrutiny.
AMD_XGB_ROCM_INDEXES = ("7.2.3", "7.1.1", "7.0.2")
#: read by amd_xgboost_index / amd_lightgbm_index; bench_board_provenance.rocm_version falls back when it is absent
ROCM_VERSION_FILE = "/opt/rocm/.info/version"


def _version_tuple(text):
    m = re.match(r"\s*(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    return tuple(int(g or 0) for g in m.groups()) if m else None


def amd_xgboost_index(default, version_file=ROCM_VERSION_FILE):
    """The pypi.amd.com index whose amd_xgboost matches this box's ROCm: the newest of
    AMD_XGB_ROCM_INDEXES at or below the box's version, `default` when the version cannot be
    read, None when the box's ROCm is older than every index (no amd_xgboost 3.2.0 for it).
    MOJOLEARN_AMD_XGB_INDEX overrides.

    FAIRNESS FIX (2026-10-13 audit): see AMD_XGB_ROCM_INDEXES. Results raced before this
    change were wrong for the AMD tree lanes; apply extra scrutiny."""
    over = os.environ.get("MOJOLEARN_AMD_XGB_INDEX", "").strip()
    if over:
        return over
    # ROCm 7 board setup (2026-10-30): no /opt/rocm/.info/version on the DO "AMD AI/ML Ready" image (ROCm 7.14);
    # bench_board_provenance.rocm_version falls back to amd-smi, then hipconfig
    box = _version_tuple(_load_tool("bench_board_provenance").rocm_version(version_file)[0])
    if box is None:
        return default
    for v in AMD_XGB_ROCM_INDEXES:
        if _version_tuple(v) <= box:
            return "https://pypi.amd.com/rocm-%s/simple" % v
    return None


#: FAIRNESS FIX (2026-10-30): the pypi.amd.com indexes that publish amd_lightgbm 4.6.0.99, newest first.
AMD_LGBM_ROCM_INDEXES = ("7.0.2", "6.4.4")


def amd_lightgbm_index(default, version_file=ROCM_VERSION_FILE):
    """The pypi.amd.com index whose amd_lightgbm matches this box's ROCm (the newest of AMD_LGBM_ROCM_INDEXES at
    or below it), `default` when the version cannot be read, None below every index. MOJOLEARN_AMD_LGBM_INDEX
    overrides."""
    over = os.environ.get("MOJOLEARN_AMD_LGBM_INDEX", "").strip()
    if over:
        return over
    # ROCm 7 board setup (2026-10-30): no /opt/rocm/.info/version on the DO "AMD AI/ML Ready" image (ROCm 7.14);
    # bench_board_provenance.rocm_version falls back to amd-smi, then hipconfig
    box = _version_tuple(_load_tool("bench_board_provenance").rocm_version(version_file)[0])
    if box is None:
        return default
    for v in AMD_LGBM_ROCM_INDEXES:
        if _version_tuple(v) <= box:
            return "https://pypi.amd.com/rocm-%s/simple" % v
    return None


def amd_xgboost_fallback(pins):
    """The PyPI xgboost pin installed when amd_xgboost cannot be: its CPU arm still races and
    its GPU arm refuses by name (NO ROCm BUILD, speed_gbdt_arm._xgb_gpu_refusal)."""
    trees = next((v for k, v in pins.items() if k.startswith("trees-")), None)
    return [r for r in (trees[1] if trees else []) if r.lower().startswith("xgboost==")]


#: The ours-only venv's packages besides scikit-learn, at the versions the repo pins (pixi.lock; the `bench`
#: environment every recorded timing was taken under first): pandas (the pandas-input rows, forest_speed_arm and
#: the trees data helpers) and huggingface_hub (bench_board_neural.lm_checkpoint fetches the causal-lm-generate
#: checkpoint in the arm's own python when the box lacks it). Read from the lock, never written here, so the pin
#: cannot drift (lane candidate-build replaced measure-prep's literal pandas==2.2.3, which no file pinned).
OURS_ONLY_LOCKED = ("pandas", "huggingface_hub")
LOCK_ENV_ORDER = ("bench", "gbmbench", "default", "test")


def locked_version(name, lock=None, envs=LOCK_ENV_ORDER):
    """NAME's version in pixi.lock (the linux-64 package of the first environment in ENVS that has it), or None.
    pixi.lock lists each environment's packages by URL: conda `.../linux-64/<name>-<ver>-<build>.conda`, PyPI
    `.../<name>-<ver>-py3-none-any.whl`."""
    lock = lock or os.path.join(REPO, "pixi.lock")
    try:
        lines = open(lock).read().splitlines()
    except OSError:
        return None
    found, env, platform = {}, None, None
    want = re.compile(r"/" + re.escape(name) + r"-(\d+(?:\.\d+)*)-")
    for line in lines:
        if line == "packages:":
            break
        m = re.match(r"^  ([a-z][\w-]*):$", line)
        if m:
            env, platform = m.group(1), None
            continue
        m = re.match(r"^      ([a-z0-9-]+):$", line)
        if m:
            platform = m.group(1)
            continue
        m = want.search(line)
        if m and env and platform == "linux-64":
            found.setdefault(env, m.group(1))
    return next((found[e] for e in envs if e in found), None)


def ours_only_requirements(pins, lock=None):
    """The third-party packages an ours-only board venv installs beside our wheels: the scikit-learn pin of
    the trees opponent set (the drivers' data helpers and metrics; it pulls numpy, scipy, joblib and
    threadpoolctl), its catboost pin (the border oracle of our pre-binned arms, never raced here), then OURS_ONLY_LOCKED at their pixi.lock versions. Every other third-party import of the
    drivers is an opponent arm's (lazy, inside that arm) or a download step's (pyarrow for parquet)."""
    trees = next((v for k, v in pins.items() if k.startswith("trees-")), None)
    sk = [r for r in (trees[1] if trees else []) if r.lower().startswith("scikit-learn==")]
    out = sk or ["scikit-learn"]
    # SMOKE-NOT-RUN FIX (2026-11-13, candidate 4c2340386abc): our own pre-binned arms (`ours-prebinned` on
    # gbdt-depthwise, `ours-gain0` on gbdt-lossguide; tools/board_pairing.py) fit on the GreedyLogSum bin ids that
    # CatBoost's own Pool.quantize computes (tools/speed_gbdt_arm.py prebinned_data, untimed, the border oracle).
    # Without catboost in this venv the trees driver refused both own arms ("No module named 'catboost'"), the
    # probe built nothing and the four rows smoked as "arm=- not run". The oracle's pin is the trees set's.
    out += [r for r in (trees[1] if trees else []) if r.lower().startswith("catboost==")][:1] or ["catboost"]
    for name in OURS_ONLY_LOCKED:
        version = locked_version(name, lock)
        out.append("%s==%s" % (name, version) if version else name)
    return out


def opponent_requirements(vendor, pins):
    """[(extra index or None, [reqs])] to install for this vendor.

    FAIRNESS FIX (2026-10-13 audit): on AMD, XGBoost is AMD's ROCm build amd_xgboost (the
    rocm-xgboost-* set of tools/opponent_wheels.sh, the same 3.2.0 release, from the index
    matching the box's ROCm) instead of PyPI's CUDA xgboost, so the AMD xgboost-gpu arm races on
    the GPU with the same pinned settings as on NVIDIA (device='cuda' is also ROCm's device
    string). Results raced before this change were wrong for the AMD tree lanes; apply extra
    scrutiny."""
    trees = next((v for k, v in pins.items() if k.startswith("trees-")), None)
    rapids = next((v for k, v in pins.items() if k.startswith("rapids-")), None)
    rocm_xgb = next((v for k, v in pins.items() if k.startswith("rocm-xgboost-")), None)
    rocm_lgbm = next((v for k, v in pins.items() if k.startswith("rocm-lightgbm-")), None)
    groups = []
    if trees:
        idx = amd_xgboost_index(rocm_xgb[0]) if (vendor == "amd" and rocm_xgb) else None
        lidx = amd_lightgbm_index(rocm_lgbm[0]) if (vendor == "amd" and rocm_lgbm) else None
        drop = (("xgboost==",) if idx else ()) + (("lightgbm==",) if lidx else ())
        if drop:
            groups.append((trees[0], [r for r in trees[1] if not r.lower().startswith(drop)]))
            if idx:
                groups.append((idx, list(rocm_xgb[1])))
            if lidx:
                # FAIRNESS FIX (2026-10-30): AMD's ROCm LightGBM, so lightgbm-cuda races on the AMD GPU
                # (device_type='cuda' is the ROCm build's device string too)
                groups.append((lidx, list(rocm_lgbm[1])))
        else:
            groups.append(trees)
    if vendor == "nvidia" and rapids:
        groups.append(rapids)
    return groups


# ---------------------------------------------------------------------------
# Small process helpers
# ---------------------------------------------------------------------------

def capture(cmd, timeout=60, env=None):
    """stdout of `cmd`, or None if it cannot run. Never raises."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           check=False, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return p.stdout.strip()


#: What the host-memory watchdog killed (tools/bench_board_watchdog.py), in
#: order; run_race reads the entries its race added.
HOST_MEMORY_KILLS = []


def run_logged(cmd, env, log_path, timeout, cwd=REPO, nice=0):
    """Run `cmd` with stdout+stderr to `log_path`, in its own process group,
    killed as a GROUP at `timeout` seconds (macOS has no timeout(1), and a
    driver that forks leaves children behind a plain kill). Returns rc;
    124 means the timeout fired."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    if nice:
        cmd = ["nice", "-n", str(nice)] + list(cmd)
    with open(log_path, "a") as log:
        log.write("\n=== %s %s\n" % (now_utc(), " ".join(shlex.quote(c) for c in cmd)))
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                cwd=cwd, start_new_session=True)
        dog = None
        try:
            dog = WATCHDOG.HostMemoryWatchdog(proc.pid, log).start()
        except Exception as exc:      # noqa: BLE001 - recorded; the race still runs
            log.write("\n=== bench_board: host-memory watchdog not started: %r\n" % (exc,))
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait()
            log.write("\n=== bench_board: KILLED at the %d s race ceiling\n" % timeout)
            return 124
        finally:
            if dog is not None:
                HOST_MEMORY_KILLS.extend(dog.stop())


#: ROCm 7 board setup (2026-10-30): the libomp-only directory tree_cmd hands child_env for a race with a LightGBM arm
LIBOMP_DIR_ENV = "MOJOLEARN_BOARD_LIBOMP_DIR"
ROCM_LIBOMP = "/opt/rocm/llvm/lib/libomp.so"


def _system_loader_has(soname):
    """True when the system loader cache (ldconfig -p) lists `soname`; None when it cannot be read."""
    ldconfig = shutil.which("ldconfig") or ("/sbin/ldconfig" if os.path.exists("/sbin/ldconfig") else None)
    out = capture([ldconfig, "-p"], timeout=30) if ldconfig else None
    return None if out is None else (soname in out)


def amd_worker_lib_dirs(python):
    """The loader directories every AMD worker (and the setup hipVS probe) gets on LD_LIBRARY_PATH."""
    # FAIRNESS FIX (2026-10-13 audit): AMD's hipVS wheels put native
    # libraries in package-local lib64 directories; retain their paths in
    # worker receipts. A successful pip install alone did not prove import.
    # (site-packages/{libcuvs,libraft,librmm}/lib64: libcuvs_c.so needs librmm.so too.)
    prefix = os.path.dirname(os.path.dirname(os.path.abspath(python)))
    dirs = sorted(glob.glob(os.path.join(prefix, "lib", "python*", "site-packages", "*", "lib64")))
    # ROCm 7 board setup (2026-10-30): on the DO "AMD AI/ML Ready" image (ROCm 7.14) /opt/rocm/lib is not on the
    # system loader path, so `import cuvs.neighbors` failed with "libamdhip64.so.7: cannot open shared object file".
    # Setup registers it with the system loader when it runs as root (rocm_system_loader_path); this is the fallback
    # for a box where it could not. Added only when the loader cache lacks the HIP runtime: on LD_LIBRARY_PATH,
    # /opt/rocm/lib takes precedence over a wheel's own RUNPATH copies (torch's bundled ROCm libraries).
    if dirs and os.path.isdir("/opt/rocm/lib") and _system_loader_has("libamdhip64.so") is False:
        dirs.append("/opt/rocm/lib")
    return dirs


def rocm_system_loader_path(log):
    """ROCm 7 board setup (2026-10-30): the DO "AMD AI/ML Ready" image (ROCm 7.14) leaves /opt/rocm/lib out of the
    system loader path (hipVS: "libamdhip64.so.7: cannot open shared object file"). As root, register it the way
    ROCm's own packages do (an /etc/ld.so.conf.d entry, then ldconfig): the cache ranks after every wheel's RUNPATH,
    so no bundled ROCm library is shadowed. Returns True when the loader then finds the HIP runtime."""
    if not os.path.isdir("/opt/rocm/lib") or _system_loader_has("libamdhip64.so") is not False:
        return bool(_system_loader_has("libamdhip64.so"))
    if os.geteuid() != 0:
        print("bench_board: /opt/rocm/lib is not on the system loader path and setup is not root; AMD workers get "
              "it on LD_LIBRARY_PATH instead (amd_worker_lib_dirs)", flush=True)
        return False
    try:
        with open("/etc/ld.so.conf.d/zz-mojolearn-rocm.conf", "w") as fh:
            fh.write("/opt/rocm/lib\n")
    except OSError as exc:
        print("bench_board: cannot register /opt/rocm/lib with the system loader (%s)" % exc, flush=True)
        return False
    ldconfig = shutil.which("ldconfig") or "/sbin/ldconfig"
    run_logged([ldconfig], None, log, 600)
    ok = bool(_system_loader_has("libamdhip64.so"))
    print("bench_board: registered /opt/rocm/lib with the system loader (HIP runtime %s)"
          % ("found" if ok else "STILL MISSING"), flush=True)
    return ok


def amd_libomp_dir(python):
    """A directory holding one symlink, libomp.so -> ROCm's LLVM OpenMP runtime, beside the board venv; None when
    ROCm ships no libomp.so. ROCm 7 board setup (2026-10-30): AMD's ROCm LightGBM (amd_lightgbm 4.6.0.99) failed to
    import on the DO "AMD AI/ML Ready" image (ROCm 7.14) with "libomp.so: cannot open shared object file"; ROCm keeps
    it in /opt/rocm/llvm/lib, which is not put on the loader path whole (it can shadow system libraries)."""
    if not os.path.exists(ROCM_LIBOMP):
        return None
    shim = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(python))), "rocm-libomp")
    link = os.path.join(shim, "libomp.so")
    try:
        os.makedirs(shim, exist_ok=True)
        if os.path.realpath(link) != os.path.realpath(ROCM_LIBOMP):
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(ROCM_LIBOMP, link)
    except OSError:
        return None
    return shim


_CTD_LIB = []


def ours_library_name(mode, environ):
    """The core library our arm of `mode` loads: tools/classical_two_datasets.py ours_library_name, the one
    mapping every driver's worker uses (loaded once per process, outside every clock)."""
    if not _CTD_LIB:
        _CTD_LIB.append(_load_tool("classical_two_datasets").ours_library_name)
    return _CTD_LIB[0](mode, environ)


def child_env(ctx, extra=None):
    env = dict(os.environ)
    for k in THREAD_ENV:              # a cap inherited from a shell throttles CPU arms silently
        env.pop(k, None)
    env.pop("PYTHONPATH", None)       # nothing may shadow the installed wheel
    env["MOJOLEARN_BENCH_INSTALLED"] = "1"
    env["GBM_BENCH_DATA"] = ctx["data_root"]
    env["MOJOLEARN_REPO_COMMIT"] = ctx.get("commit") or "unknown"
    env["PYTHONUNBUFFERED"] = "1"
    env["MOJOLEARN_BOARD_VENDOR"] = ctx["vendor"]     # tools/bench_board_probe.py
    # one NUMA plan per job (lane fx-numa-bind-smoke, 2026-11-19; tools/numa_place.py job_plan): made once here and
    # inherited by every driver, so a race's parameter probe and its timed worker carry the same placement
    numa = _numa_place()
    env[numa.PLAN_ENV] = json.dumps(numa.job_plan(), sort_keys=True)
    # the GPU's NUMA node is read once here too (2026-11-24): a driver that inherited the plan read the node only
    # after its parameter probe, so the timed worker's environment had MOJOLEARN_BENCH_GPU_NUMA_NODE and the probe's
    # did not, and bench_board_evidence refused every neural-only smoke ("worker runtime settings changed": job
    # nvc1-0006, small-mlp-generic and seq-tiled-predict-off never timed)
    numa.gpu_numa_node()
    env[numa.GPU_NODE_ENV] = os.environ[numa.GPU_NODE_ENV]
    if ctx["vendor"] == "amd":
        # FAIRNESS FIX (2026-10-13 audit): setup set this only in its own
        # process. A later smoke/timing worker could not import HIP CuPy, so
        # every hipVS parameter probe refused despite an installed opponent.
        env.setdefault("ROCM_HOME", "/opt/rocm")
        native = amd_worker_lib_dirs(ctx["python"])
        # ROCm 7 board setup (2026-10-30): AMD's ROCm LightGBM needs libomp.so, which the DO "AMD AI/ML Ready" image
        # (ROCm 7.14) has only in /opt/rocm/llvm/lib; tree_cmd names a one-library directory for races with a
        # LightGBM arm (amd_libomp_dir), never all of /opt/rocm/llvm/lib (it would shadow system libraries)
        omp = (extra or {}).get(LIBOMP_DIR_ENV)
        if omp:
            native = [omp] + native
        # entries already on the path are not added again: the campaign smoke's worker starts with this
        # environment and its drivers' environments must not differ from it (tools/smoke_inproc.py)
        have = [p for p in (env.get("LD_LIBRARY_PATH") or "").split(os.pathsep) if p]
        native = [p for p in native if p not in have]
        if native:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(native + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    if ctx.get("measurement_receipts"):
        env["MOJOLEARN_MEASUREMENT_RECEIPTS"] = ctx["measurement_receipts"]
    if ctx["vendor"] == "nvidia" and ctx.get("ptxas"):
        env.setdefault("MODULAR_NVPTX_COMPILER_PATH", ctx["ptxas"])
    if ctx.get("artifact_manifest"):
        env["MOJOLEARN_BOARD_ARTIFACT_MANIFEST"] = ctx["artifact_manifest"]
        if ctx.get("receipt_dir"):
            env["MOJOLEARN_BOARD_RECEIPTS"] = ctx["receipt_dir"]
    if extra:
        env.update(extra)
        if extra.get("MOJOLEARN_NUMERIC_MODE") and not extra.get("MOJOLEARN_LIB_NAME"):
            # the adapter's column is the library it loads (python_capi/README.md): name it for this driver's mode
            env["MOJOLEARN_LIB_NAME"] = ours_library_name(extra["MOJOLEARN_NUMERIC_MODE"], env)
    # Resource policy wins over shell and per-run diagnostic overrides.
    _load_tool("cpu_quota").apply_cpu_quota(env)
    return env


# ---------------------------------------------------------------------------
# The box fingerprint
# ---------------------------------------------------------------------------

def repo_sync(repo=REPO):
    """The patch sync's provenance (tools/dev_pod.sh writes .git/devpod_synced
    on a pod): {commit, worktree_dirty, base, patch_sha256, ...}, or None when
    this tree was not patch-synced or its HEAD is no longer that sync's base."""
    gd = capture(["git", "-C", repo, "rev-parse", "--absolute-git-dir"], timeout=20)
    head = capture(["git", "-C", repo, "rev-parse", "HEAD"], timeout=20)
    if not gd or not head:
        return None
    try:
        with open(os.path.join(gd, "devpod_synced")) as fh:
            rec = dict(l.strip().split("=", 1) for l in fh if "=" in l)
    except OSError:
        return None
    if rec.get("base") != head or not rec.get("commit"):
        return None
    return rec


def repo_commit(repo=REPO):
    """_repo_commit, once per smoke worker process."""
    return _box_once(("repo_commit", os.path.abspath(repo)), lambda: _repo_commit(repo))


def _repo_commit(repo=REPO):
    """The repo commit this script shipped in: on a patch-synced pod the synced
    commit (repo_sync; the box's HEAD is only the merge base), git, else
    SHIPPED_COMMIT.txt (legs ship `git archive`, which has no .git), else the
    environment."""
    sync = repo_sync(repo)
    if sync:
        return sync["commit"] + ("-dirty" if sync.get("worktree_dirty") == "1" else "")
    c = capture(["git", "-C", repo, "rev-parse", "HEAD"], timeout=20)
    if c:
        dirty = capture(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"], timeout=20)
        return c + ("-dirty" if dirty else "")
    p = os.path.join(repo, "SHIPPED_COMMIT.txt")
    if os.path.exists(p):
        with open(p) as fh:
            return fh.read().strip() or None
    return os.environ.get("MOJOLEARN_REPO_COMMIT")


def _cpu_model():
    s = capture(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    if s:
        return s
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _mem_bytes():
    s = capture(["sysctl", "-n", "hw.memsize"], timeout=10)
    if s and s.isdigit():
        return int(s)
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _os_name():
    if platform.system() == "Darwin":
        return "macOS " + (platform.mac_ver()[0] or "?")
    try:
        with open("/etc/os-release") as fh:
            for line in fh:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return platform.system()


def gpu_info(vendor):
    info = {"vendor": vendor, "api": VENDOR_API.get(vendor)}
    if vendor == "nvidia":
        s = capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                     "--format=csv,noheader"], timeout=30)
        if s:
            first = [x.strip() for x in s.splitlines()[0].split(",")]
            info.update(name=first[0], driver=first[1] if len(first) > 1 else None,
                        memory=first[2] if len(first) > 2 else None,
                        count=len(s.splitlines()))
        info["cuda_driver_raw"] = capture(["nvidia-smi"], timeout=30)
        if info["cuda_driver_raw"]:
            info["cuda_driver_raw"] = info["cuda_driver_raw"].splitlines()[:4]
    elif vendor == "amd":
        s = capture(["rocm-smi", "--showproductname"], timeout=30)
        if s:
            for line in s.splitlines():
                if "Card Series" in line and ":" in line:
                    info["name"] = line.rsplit(":", 1)[1].strip()
                    break
        d = capture(["rocm-smi", "--showdriverversion"], timeout=30)
        if d:
            m = re.search(r"Driver version:\s*(\S+)", d)
            info["driver"] = m.group(1) if m else d.splitlines()[-1].strip()
        # ROCm 7 board setup (2026-10-30): the DO "AMD AI/ML Ready" image (ROCm 7.14) has no /opt/rocm/.info/version
        info["rocm"], info["rocm_source"] = _load_tool("bench_board_provenance").rocm_version()
    elif vendor == "apple":
        s = capture(["system_profiler", "SPDisplaysDataType", "-json"], timeout=60)
        try:
            gpus = json.loads(s)["SPDisplaysDataType"] if s else []
            g = gpus[0] if gpus else {}
            info["name"] = g.get("sppci_model") or g.get("_name")
            info["cores"] = g.get("sppci_cores")
            info["metal"] = g.get("spdisplays_mtlgpufamilysupport")
        except (ValueError, KeyError, IndexError, TypeError):
            pass
        info["driver"] = "macOS " + (platform.mac_ver()[0] or "?")
    return info


def python_packages(python):
    s = capture([python, "-m", "pip", "list", "--format=json", "--disable-pip-version-check"],
                timeout=120)
    try:
        return {p["name"].lower(): p["version"] for p in json.loads(s)} if s else {}
    except (ValueError, KeyError, TypeError):
        return {}


def box_fingerprint(ctx):
    """_box_fingerprint, once per smoke worker process (the same interpreter, vendor, commit and wheel)."""
    key = ("box_fingerprint", ctx["python"], ctx["vendor"], ctx.get("commit"), ctx.get("mojolearn_version"),
           json.dumps(ctx.get("wheel"), sort_keys=True, default=str))
    box = _box_once(key, lambda: _box_fingerprint(ctx))
    return json.loads(json.dumps(box)) if _in_smoke_worker() else box


def _box_fingerprint(ctx):
    python = ctx["python"]
    pyver = capture([python, "-c", "import sys,platform;print(sys.version.split()[0], platform.python_implementation())"],
                    timeout=60)
    distribution = PYPI.distributions(ctx["vendor"])[0]
    mj = capture([python, "-c", "import importlib.metadata as m;print(m.version(%r))" % distribution],
                 timeout=60)
    script = os.path.abspath(__file__)
    return {
        "host": {"hostname": platform.node(), "machine": platform.machine(),
                 "cpu_model": _cpu_model(), "cpu_count": os.cpu_count(),
                 "memory_bytes": _mem_bytes()},
        "os": {"name": _os_name(), "system": platform.system(),
               "release": platform.release(), "platform": platform.platform()},
        "gpu": gpu_info(ctx["vendor"]),
        "python": {"executable": python, "version": pyver,
                   "orchestrator": sys.version.split()[0]},
        "packages": python_packages(python),
        "mojolearn": {"version": mj, "requested": ctx.get("mojolearn_version"),
                      "wheel": ctx.get("wheel")},
        "repo": {"commit": ctx.get("commit"), "sync": repo_sync(),
                 "script": os.path.relpath(script, REPO),
                 "script_sha256": sha256_file(script)},
        "env": {k: os.environ.get(k) for k in THREAD_ENV + ("MODULAR_NVPTX_COMPILER_PATH",)},
    }


def pinned_package_names():
    """Every library the board pins (the opponents' sets, per family, and
    torch): their installed versions are part of an NVIDIA resume key."""
    names = {"torch"}
    reqs = [r for _, rs in opponent_pins().values() for r in rs]
    reqs += [r for rs in MORE_PINS.values() for r in rs] + list(NEURAL_PINS) + list(NEURAL_APPLE_PINS)
    # FAIRNESS FIX (2026-10-13 audit): the mamba-ssm opponent's pins and builds are part of the
    # resume key. Results raced before this change were wrong for this lane; apply extra scrutiny.
    reqs += [r for rs in MAMBA_SSM_PINS.values() for r in rs]
    reqs += [r for rs in MAMBA_SSM_BUILD.values() for r in rs]
    reqs += list(DEFAULT_TORCHVISION_SPEC.values())
    reqs += [r for rs in ALGOS.PINS.values() for r in rs]
    reqs += [r for rs in ALGOS.RAPIDS_EXTRA.values() for r in rs]
    reqs += list(AMD_HIPVS)                # FAIRNESS FIX (2026-10-13 audit): hipVS on AMD
    for r in reqs:
        m = re.match(r"^([A-Za-z0-9_.-]+)", r)
        if m:
            names.add(m.group(1).lower())
    return sorted(names)


def box_key(box):
    """What must not change between a run and its resume: the same box and
    the same library bytes. A board mixing two boxes is the patchwork that
    produced a wrong CatBoost headline (bench_all_ours.sh).

    NVIDIA (2026-09-29): a shared RunPod pod deletes
    itself when idle, and each race holds ours and its opponents measured
    together in one run, so a race is valid on its own. An NVIDIA board
    therefore resumes on a NEW pod when the GPU model, the driver major
    version, the wheel and every pinned library version are the same; the
    hostname is not in its key, and every race records the host it ran on
    (race_host). A different GPU model refuses: start a new --out. The
    opponent store keeps its own machine key (a reused opponent must come
    from the same machine)."""
    w = (box.get("mojolearn") or {}).get("wheel") or {}
    gpu = box.get("gpu") or {}
    key = {"vendor": gpu.get("vendor"),
           "gpu": gpu.get("name"),
           "hostname": (box.get("host") or {}).get("hostname"),
           "mojolearn": (box.get("mojolearn") or {}).get("version"),
           "wheel_sha256": w.get("sha256")}
    if box.get("artifact_identity"):
        key["artifact_identity"] = box["artifact_identity"]
        key["artifact_hardware"] = box.get("artifact_hardware")
    if gpu.get("vendor") == "nvidia":
        del key["hostname"]
        key["driver_major"] = str(gpu.get("driver") or "").split(".")[0] or None
        pk = box.get("packages") or {}
        key["pinned"] = {n: pk.get(n) for n in pinned_package_names() if pk.get(n)}
    return key


#: the system state of this process (load_host_probe): GPU uuid and driver from the box's probe, the kernel release and
#: boot id read here. A board resumed after a pod restart is a new process with a new boot id, so each race's record
#: says which side of the restart it was timed on (fb-harness, 2026-11-17).
_RACE_SOFTWARE = {}


def boot_id():
    """/proc/sys/kernel/random/boot_id, or None (not Linux)."""
    try:
        with open("/proc/sys/kernel/random/boot_id") as fh:
            return fh.read().strip() or None
    except OSError:
        return None


def race_host():
    """Where a race ran: the hostname, on RunPod the pod id, and the host probe's host_id (MOJOLEARN_HOST_ID, set by
    main from --host-probe): tools/paper_compare.py refuses to compare races of two host ids (2026-11-14). Plus the
    system state it ran under (gpu_uuid, driver, kernel, boot_id): paper_compare gives a verdict only when both arms
    ran under one and the same (2026-11-17)."""
    return {"hostname": platform.node(), "pod_id": os.environ.get("RUNPOD_POD_ID"),
            "host_id": os.environ.get("MOJOLEARN_HOST_ID") or None,
            "gpu_uuid": _RACE_SOFTWARE.get("gpu_uuid"), "driver": _RACE_SOFTWARE.get("driver"),
            "kernel": platform.release() or None, "boot_id": boot_id()}


def load_host_probe(path):
    """The host probe (tools/ops/host_probe.py) of this box, or None without one. Sets MOJOLEARN_HOST_ID for
    race_host (the drivers and workers inherit it). An unreadable probe refuses: a board without its box's identity
    can not be compared (AGENTS.md "Times are compared only on the same box")."""
    if not path:
        return None
    try:
        with open(path) as fh:
            probe = json.load(fh)
    except (OSError, ValueError) as exc:
        raise SystemExit("bench_board: cannot read the host probe %s: %s" % (path, exc))
    if not probe.get("host_id"):
        raise SystemExit("bench_board: the host probe %s has no host_id" % path)
    os.environ["MOJOLEARN_HOST_ID"] = probe["host_id"]
    _RACE_SOFTWARE.update(gpu_uuid=probe.get("gpu_uuid"), driver=(probe.get("gpu") or {}).get("driver"))
    return probe


# ---------------------------------------------------------------------------
# The environment: venv, the wheel, the opponents
# ---------------------------------------------------------------------------

def cache_dir(args, out):
    """Bulky reusable state (venv, downloaded wheel, classical blocks) lives
    here, NOT beside board.json, so fetching a result directory home never
    drags gigabytes of blocks and a torch install with it."""
    return os.path.abspath(os.path.expanduser(args.cache or os.path.join(out, "cache")))



def hipvs_system_libraries(python, log):
    """smoke-fixes (2026-10-14; classical/knn/taxi and every hipvs-gpu arm on the MI325X refused with
    "missing parameter/version probe: hipvs-gpu": the worker's `from cuvs.neighbors import brute_force`
    raised ImportError('libopenblas.so.0: cannot open shared object file')). amd-hipvs 1.0.0's libcuvs links
    the system OpenBLAS, which its wheel does not ship and a fresh Ubuntu image lacks. Probe the import; when
    only that library is missing, install the distribution's OpenBLAS (libopenblas0) and probe again. The
    outcome is logged; a failure leaves the hipvs-gpu arms refusing by name."""
    probe = [python, "-c", "import cuvs.neighbors"]
    # ROCm 7 board setup (2026-10-30): the probe runs under the workers' loader path (amd_worker_lib_dirs: the
    # wheels' libcuvs/libraft/librmm lib64 and, when the system loader lacks it, /opt/rocm/lib). Without it, on the
    # DO "AMD AI/ML Ready" image (ROCm 7.14) the probe failed on libcuvs_c.so, librmm.so and libamdhip64.so.7 and
    # never reached the libopenblas.so.0 case below.
    env = dict(os.environ)
    dirs = amd_worker_lib_dirs(python) + [p for p in (env.get("LD_LIBRARY_PATH") or "").split(os.pathsep) if p]
    if dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(dirs)
    if run_logged(probe, env, log, 600) == 0:
        return True
    try:
        with open(log, errors="replace") as fh:
            missing = "libopenblas.so.0" in fh.read()[-20000:]
    except OSError:
        missing = False
    if not missing or not shutil.which("apt-get") or os.geteuid() != 0:
        print("bench_board: hipVS does not import (see %s); the hipvs-gpu arms will refuse by name" % log,
              flush=True)
        return False
    run_logged(["apt-get", "install", "-y", "--no-install-recommends", "libopenblas0"],
               dict(os.environ, DEBIAN_FRONTEND="noninteractive"), log, 1800)
    if run_logged(probe, env, log, 600) == 0:
        print("bench_board: hipVS imports after installing the system OpenBLAS (libopenblas0)", flush=True)
        return True
    print("bench_board: hipVS still does not import after libopenblas0 (see %s); the hipvs-gpu arms will "
          "refuse by name" % log, flush=True)
    return False


def amd_lightgbm_import(python, log):
    """ROCm 7 board setup (2026-10-30): probe AMD's ROCm LightGBM import at setup, under the environment its tree
    races get (amd_libomp_dir on the loader path), so a failure is logged by name instead of only refusing inside
    a race. On the DO "AMD AI/ML Ready" image (ROCm 7.14) it failed with "libomp.so: cannot open shared object file"."""
    env = dict(os.environ)
    omp = amd_libomp_dir(python)
    dirs = ([omp] if omp else []) + amd_worker_lib_dirs(python)
    have = [p for p in (env.get("LD_LIBRARY_PATH") or "").split(os.pathsep) if p and p not in dirs]
    if dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + have)
    if run_logged([python, "-c", "import lightgbm; print('lightgbm', lightgbm.__version__)"], env, log, 600) == 0:
        print("bench_board: AMD ROCm LightGBM imports (libomp from %s)" % (omp or "the system loader path"), flush=True)
        return True
    print("bench_board: AMD ROCm LightGBM does not import (see %s; libomp shim %s); the lightgbm arms will refuse "
          "by name" % (log, omp or "absent: no %s" % ROCM_LIBOMP), flush=True)
    return False


def setup_python(args, vendor, out, log):
    """Returns (python, wheel record or None). Creates the venv and installs
    unless --python-env/--skip-install say otherwise. The wheel is DOWNLOADED
    first so its bytes can be hashed, then installed from that file."""
    if args.python_env:
        python = args.python_env
        venv_dir = None
    else:
        venv_dir = os.path.abspath(args.venv or os.path.join(cache_dir(args, out), "venv"))
        python = os.path.join(venv_dir, "bin", "python")
        if not os.path.exists(python):
            cmd = [args.base_python, "-m", "venv"]
            if args.system_site_packages:
                cmd.append("--system-site-packages")
            cmd.append(venv_dir)
            rc = run_logged(cmd, None, log, 1800)
            if rc != 0:
                raise SystemExit("bench_board: venv creation failed (rc %d); see %s" % (rc, log))
    wheel = None
    if args.skip_install:
        if getattr(args, 'candidate_wheel', None):
            raise SystemExit('candidate artifact setup requires installing the explicit local wheels')
        return python, wheel
    pip = [python, "-m", "pip", "install", "--no-input", "--disable-pip-version-check"]
    wheels = os.path.join(cache_dir(args, out), "wheels")
    os.makedirs(wheels, exist_ok=True)
    if getattr(args, 'candidate_wheel', None):
        if not args.mojolearn_version or not args.candidate_source_commit or args.mojolearn_wheel:
            raise SystemExit('candidate wheels require version/source commit and cannot mix with mojolearn-wheel')
        manifest_path = os.path.abspath(args.wheel_manifest or os.path.join(out, 'wheel-manifest.json'))
        cmd = [sys.executable, os.path.join(HERE, 'candidate_wheel_install.py'),
               '--version', args.mojolearn_version, '--vendor', vendor, '--python', python,
               '--source-commit', args.candidate_source_commit, '--manifest', manifest_path, '--log', log+'.candidate']
        for path in args.candidate_wheel:
            cmd += ['--wheel', os.path.abspath(path)]
        if run_logged(cmd, None, log, 7200):
            raise SystemExit('candidate wheel installation/provenance failed; see '+log)
        args.wheel_manifest = manifest_path
        wheel = pypi_wheel_record(PYPI.load_manifest(manifest_path))
    elif vendor in ("nvidia", "amd") and not args.mojolearn_wheel:
        # PyPI provenance (Andrew 2026-10-14): ours on a GPU box is the PyPI release, core plus the
        # vendor plugin, downloaded from pypi.org/simple, hashed, checked against PyPI's JSON digests
        # and installed from exactly those files (tools/pypi_wheel_install.py). Every cell's
        # measurement then carries the manifest (controller_hardware.mojolearn.wheel).
        if not args.mojolearn_version:
            raise SystemExit("bench_board: --mojolearn-version is required to install the wheel")
        manifest_path = os.path.abspath(args.wheel_manifest or os.path.join(out, "wheel-manifest.json"))
        ddir = os.path.join(cache_dir(args, out), "pypi-wheels",
                            "%s-%s-%d" % (args.mojolearn_version, vendor, int(time.time())))
        rc = run_logged([sys.executable, os.path.join(HERE, "pypi_wheel_install.py"), "install",
                         "--version", args.mojolearn_version, "--vendor", vendor, "--python", python,
                         "--dir", ddir, "--manifest", manifest_path, "--log", log + ".pypi"], None, log, 7200)
        if rc != 0:
            raise SystemExit("bench_board: PyPI wheel install with provenance failed (rc %d); see %s"
                             % (rc, log))
        args.wheel_manifest = manifest_path
        wheel = pypi_wheel_record(PYPI.load_manifest(manifest_path))
    elif args.mojolearn_wheel:
        wfile = os.path.abspath(args.mojolearn_wheel)
    else:
        if not args.mojolearn_version:
            raise SystemExit("bench_board: --mojolearn-version is required to install the wheel")
        rc = run_logged([python, "-m", "pip", "download", "--no-input", "--no-deps",
                         "--disable-pip-version-check", "-d", wheels,
                         "mojolearn==%s" % args.mojolearn_version], None, log, 3600)
        cands = sorted(f for f in os.listdir(wheels)
                       if f.startswith("mojolearn-%s-" % args.mojolearn_version) and f.endswith(".whl"))
        if rc != 0 or not cands:
            raise SystemExit("bench_board: could not download mojolearn==%s (rc %d); see %s"
                             % (args.mojolearn_version, rc, log))
        wfile = os.path.join(wheels, cands[-1])
    if wheel is None:
        wheel = {"file": os.path.basename(wfile), "sha256": sha256_file(wfile),
                 "bytes": os.path.getsize(wfile)}
        if run_logged(pip + [wfile], None, log, 3600) != 0:
            raise SystemExit("bench_board: installing %s failed; see %s" % (wfile, log))
    if getattr(args, "ours_install_only", False):
        # OURS-ONLY VENV (lane measure-prep, 2026-11-09): an ours-only board (no --with-opponents) times no
        # opponent, so torch, RAPIDS, the ROCm builds, hipVS, mamba-ssm and the neural/algos opponent sets are
        # dead weight (the 0.8.66 paper smoke venv was 13 GB per shard). Only what our drivers and the quality
        # metrics import beside our wheel: scikit-learn (pinned with the trees opponents; brings scipy) and pandas.
        if args.with_opponents or getattr(args, "opponents_only", False):
            raise SystemExit("bench_board: --ours-install-only is for ours-only boards (no --with-opponents, "
                             "no --opponents-only)")
        deps = ours_only_requirements(opponent_pins())
        if run_logged(pip + deps, None, log, 3600) != 0:
            raise SystemExit("bench_board: ours-only dependencies %s failed; see %s" % (" ".join(deps), log))
        return python, wheel
    # torch FIRST: the opponent sets that depend on torch (torch-geometric,
    # gpytorch, ...) then resolve against the pinned build instead of pulling
    # PyPI's newest torch (another CUDA major on Linux)
    torch_spec = args.torch_spec if args.torch_spec is not None else DEFAULT_TORCH_SPEC[vendor]
    if torch_spec:
        cmd = list(pip)
        if args.torch_index_url:
            cmd += ["--index-url", args.torch_index_url]
        elif args.torch_spec is None and DEFAULT_TORCH_EXTRA_INDEX.get(vendor):
            cmd += ["--extra-index-url", DEFAULT_TORCH_EXTRA_INDEX[vendor]]
        if run_logged(cmd + shlex.split(torch_spec), None, log, 3600) != 0:
            print("bench_board: torch install failed (%s); torch arms will refuse by name"
                  % torch_spec, flush=True)
        # FAIRNESS FIX (2026-10-13 audit): torchvision (the resnet-block lane's opponent is
        # torchvision's own BasicBlock, not the harness's), the build matching the default torch,
        # from the same index; its own pip call, so a failure only refuses that arm by name.
        # Unverified at runtime (the +cu129 / +rocm7.1 builds of 0.28.0). Results raced before
        # this change were wrong for this lane; apply extra scrutiny.
        tv_spec = DEFAULT_TORCHVISION_SPEC.get(vendor) if args.torch_spec is None else None
        if tv_spec and run_logged(cmd + ["--no-deps", tv_spec], None, log, 3600) != 0:
            print("bench_board: torchvision install failed (%s); the resnet-block torch arms will "
                  "refuse by name" % tv_spec, flush=True)
    for idx, reqs in opponent_requirements(vendor, opponent_pins()):
        cmd = list(pip)
        if args.opponent_wheels:
            cmd += ["--no-index", "--find-links", os.path.abspath(args.opponent_wheels)]
        elif idx:
            cmd += ["--extra-index-url", idx]
        # A failed opponent install is NOT fatal: that arm then refuses by
        # name inside its race, which is visible on the board.
        rc = run_logged(cmd + reqs, None, log, 3600)
        if rc == 0 and vendor == "amd" and any(r.lower().startswith("amd_lightgbm") for r in reqs):
            amd_lightgbm_import(python, log)    # ROCm 7 board setup (2026-10-30): libomp.so, logged by name
        if rc != 0:
            print("bench_board: opponent install rc %d for %s (their arms will refuse by name)"
                  % (rc, " ".join(reqs)), flush=True)
            # FAIRNESS FIX (2026-10-13 audit): when AMD's ROCm build cannot install, PyPI's
            # xgboost still gives the CPU arm, and the GPU arm refuses by name (NO ROCm BUILD).
            # Results raced before this change were wrong for the AMD tree lanes; apply extra
            # scrutiny.
            fallback = (amd_xgboost_fallback(opponent_pins())
                        if any(r.lower().startswith("amd_xgboost") for r in reqs) else [])
            if fallback:
                fcmd = list(pip)
                if args.opponent_wheels:
                    fcmd += ["--no-index", "--find-links", os.path.abspath(args.opponent_wheels)]
                if run_logged(fcmd + fallback, None, log, 3600) != 0:
                    print("bench_board: fallback install of %s failed too (the XGBoost arms will "
                          "refuse by name)" % " ".join(fallback), flush=True)
    if vendor == "amd" and any(f in (args.families or "") for f in ("classical", "algos")):
        # FAIRNESS FIX (2026-10-13 audit): hipVS (AMD_HIPVS), the AMD GPU k-means / kNN / IVF /
        # CAGRA opponent; a failed install is not fatal (its arms refuse by name).
        os.environ.setdefault("ROCM_HOME", "/opt/rocm")
        cmd = list(pip)
        if args.opponent_wheels:
            cmd += ["--no-index", "--find-links", os.path.abspath(args.opponent_wheels)]
        else:
            cmd += ["--extra-index-url", AMD_HIPVS_INDEX]
        if run_logged(cmd + AMD_HIPVS, None, log, 3600) != 0:
            print("bench_board: hipVS install failed (%s); the hipvs-gpu arms will refuse by name"
                  % " ".join(AMD_HIPVS), flush=True)
        else:
            rocm_system_loader_path(log)    # ROCm 7 board setup (2026-10-30): libamdhip64.so.7
            hipvs_system_libraries(python, log)
    if "classical2" in (args.families or ""):
        cmd = list(pip)
        if args.opponent_wheels:
            cmd += ["--no-index", "--find-links", os.path.abspath(args.opponent_wheels)]
        rc = run_logged(cmd + MORE_PINS[vendor], None, log, 3600)
        if rc != 0:
            print("bench_board: classical2 opponent install rc %d for %s (their arms will refuse "
                  "by name)" % (rc, " ".join(MORE_PINS[vendor])), flush=True)
    if "algos" in (args.families or ""):
        cmd = list(pip)
        if args.opponent_wheels:
            cmd += ["--no-index", "--find-links", os.path.abspath(args.opponent_wheels)]
        rc = run_logged(cmd + ALGOS.PINS[vendor], None, log, 3600)
        if rc != 0:
            print("bench_board: algos opponent install rc %d for %s (their arms will refuse "
                  "by name)" % (rc, " ".join(ALGOS.PINS[vendor])), flush=True)
        extra = ALGOS.RAPIDS_EXTRA.get(vendor)
        if extra:
            idx = next((v[0] for k, v in opponent_pins().items() if k.startswith("rapids-")), None)
            cmd = list(pip)
            if args.opponent_wheels:
                cmd += ["--no-index", "--find-links", os.path.abspath(args.opponent_wheels)]
            elif idx:
                cmd += ["--extra-index-url", idx]
            if run_logged(cmd + extra, None, log, 3600) != 0:
                print("bench_board: %s install failed (the cugraph-gpu arms will refuse by name)"
                      % " ".join(extra), flush=True)
    if "neural" in (args.families or ""):
        cmd = list(pip)
        if args.opponent_wheels:
            cmd += ["--no-index", "--find-links", os.path.abspath(args.opponent_wheels)]
        rc = run_logged(cmd + NEURAL_PINS, None, log, 3600)
        if rc != 0:
            print("bench_board: neural opponent install rc %d for %s (the transformers torch arms "
                  "will refuse by name)" % (rc, " ".join(NEURAL_PINS)), flush=True)
        if vendor == "apple":
            rc = run_logged(cmd + NEURAL_APPLE_PINS, None, log, 3600)
            if rc != 0:
                print("bench_board: neural Apple opponent install rc %d for %s (the mlx-fp32 arms will "
                      "refuse by name)" % (rc, " ".join(NEURAL_APPLE_PINS)), flush=True)
        # FAIRNESS FIX (2026-10-13 audit): the mamba-ssm arms: two source builds (MAMBA_SSM_BUILD's
        # comment), CUDA on NVIDIA, ROCm/HIP on AMD (unverified at runtime). Results raced before
        # this change were wrong for this lane; apply extra scrutiny.
        for argv, extra in mamba_ssm_install_steps(python, vendor, args.opponent_wheels):
            env = dict(os.environ, **extra) if extra else None
            for bindir in ("/usr/local/cuda/bin", "/opt/rocm/bin"):
                if env is not None and os.path.isdir(bindir):
                    env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
            rc = run_logged(argv, env, log, 3 * 3600)
            if rc != 0:
                print("bench_board: mamba-ssm opponent install rc %d (%s); the mamba-ssm arms "
                      "will refuse by name" % (rc, " ".join(argv[6:])), flush=True)
                break
    return python, wheel


#: Run in the board's interpreter: can the installed wheel's GPU set load on
#: this device? (2026-09-29: an A40 is sm_86 and 0.8.25 carries sm_89 and
#: sm_90a only; the wheel fell back to its CPU set and 18 NVIDIA races
#: refused our arm one by one.)
_GPU_SET_PROBE = r"""
import importlib.util, sys
if importlib.util.find_spec("mojolearn_capi") is None:
    print("NO-MOJOLEARN"); sys.exit(0)
try:
    import mojolearn_capi as ml
    col = ml.column()
except Exception as e:
    print("%s: %s" % (type(e).__name__, e)); sys.exit(3)
if col.get("device") in (None, "", "cpu"):
    print("the loaded library %s is the CPU column, not a GPU library (set MOJOLEARN_LIB_NAME)" % col.get("library"))
    sys.exit(3)
print("OK")
"""
# (2026-12-08, lane old-python-tools: the adapter over the C library is the product; the old package's
# _backend.tier_dir probe is gone with it, ml.column() names the loaded library's device)


def gpu_set_refusal(python, vendor):
    """None when our GPU set loads here (or on Apple, or no mojolearn is
    installed in the interpreter, as in the unit tests); else the wheel's own
    reason."""
    if vendor not in ("nvidia", "amd"):
        return None
    try:
        p = subprocess.run([python, "-c", _GPU_SET_PROBE], capture_output=True, text=True,
                           timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "the probe did not run: %s" % e
    if p.returncode == 0:
        return None
    return ((p.stdout or "") + (p.stderr or "")).strip()[-2000:] or "rc %d" % p.returncode


#: written into an arm venv after its pinned install succeeded: the pins it holds, one per line
ARM_VENV_MARKER = ".mojolearn-arm-pins"


def arm_venv_dir(cache, arm):
    return os.path.join(cache, "venv-" + arm)


def arm_venv_ready(cache, arm, reqs):
    """The arm venv's interpreter when it was installed with exactly `reqs`, else None."""
    vdir = arm_venv_dir(cache, arm)
    py = os.path.join(vdir, "bin", "python")
    try:
        with open(os.path.join(vdir, ARM_VENV_MARKER)) as fh:
            held = fh.read()
    except OSError:
        return None
    return py if os.path.exists(py) and held == "\n".join(reqs) + "\n" else None


def prepare_arm_venvs(cache, base_python, vendor, arms, log):
    """Create and install the clean venv of each arm in `arms` that tools/bench_board_algos.py ARM_VENVS
    names for `vendor`, once per pin set (the marker keeps a prepared venv from being reinstalled).
    Returns ({arm: interpreter}, {arm: problem}); a failed arm refuses by name in its race."""
    got, problems = {}, {}
    for arm, reqs in sorted(ALGOS.ARM_VENVS.get(vendor, {}).items()):
        if arm not in arms:
            continue
        py = arm_venv_ready(cache, arm, reqs)
        if py:
            got[arm] = py
            continue
        vdir = arm_venv_dir(cache, arm)
        py = os.path.join(vdir, "bin", "python")
        if not os.path.exists(py) and run_logged([base_python, "-m", "venv", vdir], None, log, 1800) != 0:
            problems[arm] = "venv for %s failed (it refuses by name)" % arm
            continue
        cmd = [py, "-m", "pip", "install", "--no-input", "--disable-pip-version-check",
               "--extra-index-url", ALGOS.ARM_VENV_INDEX] + list(reqs)
        if run_logged(cmd, None, log, 3600) != 0:
            problems[arm] = "%s install failed for %s (it refuses by name)" % (" ".join(reqs), arm)
            continue
        os.makedirs(vdir, exist_ok=True)
        with open(os.path.join(vdir, ARM_VENV_MARKER), "w") as fh:
            fh.write("\n".join(reqs) + "\n")
        got[arm] = py
    return got, problems


def setup_arm_venvs(args, vendor, out, log, arms=None):
    """{arm: interpreter} for the arms whose library needs its own clean venv
    (tools/bench_board_algos.py ARM_VENVS), created and installed under the
    cache. A failed install is not fatal: the arm then refuses by name in its
    race, in the board's venv."""
    if "algos" not in (args.families or "") or getattr(args, "ours_install_only", False):
        return {}       # --ours-install-only: these are opponent libraries' venvs; an ours-only board races none
    cache = cache_dir(args, out)
    wanted = set(ALGOS.ARM_VENVS.get(vendor, {})) if arms is None else set(arms)
    if args.skip_install or args.python_env:
        # smoke-fixes (2026-10-14; algos/als/taxi-zones: "missing parameter/version probe: implicit-gpu",
        # "missing worker GPU/driver/OS evidence: implicit-gpu"): tools/gpu_gap_campaign.py runs every recipe
        # with --python-env and --skip-install, and this returned {} for them, so implicit-gpu ran in the
        # board venv, whose implicit 0.7.3 GPU extension found no libcublas.so.13 (implicit/gpu/__init__.py
        # disabled CUDA; the worker refused "implicit.gpu.HAS_CUDA is False"). The arm venv is not the
        # board's interpreter: install nothing here, but use the one the campaign prepared once per box
        # (prepare_arm_venvs, marker-checked against the current pins).
        return {arm: py for arm, reqs in sorted(ALGOS.ARM_VENVS.get(vendor, {}).items())
                if arm in wanted for py in [arm_venv_ready(cache, arm, reqs)] if py}
    got, problems = prepare_arm_venvs(cache, args.base_python, vendor, wanted, log)
    for why in problems.values():
        print("bench_board: " + why, flush=True)
    return got


def data_needs(races, datasets=DATASETS):
    """(the R2 dataset names the races read, the algos corpus keys missing on this box).
    tools/gpu_gap_campaign.py --smoke checks the same list once for a whole manifest."""
    # Neural fit-recipe parameter probes read HIGGS too, even without fitting.
    needed = [ds for ds in datasets if any(r["dataset"] == ds for r in races
                                           if r["family"] != "neural")]
    needed += sorted({k for r in races if r["family"] == "trees"
                      for k in race_data_keys(r) if k not in needed})
    if any(r["family"] == "neural" and r["dataset"] == "higgs" for r in races) and "higgs" not in needed:
        needed.append("higgs")
    # the algos family's own taxi-derived data (taxi-hourly, taxi-zones)
    if "taxi" not in needed and any(r["family"] == "algos" and "gbm-bench/taxi/taxi_speed.npz"
                                    in ALGOS.r2_keys(r["lane"], r["dataset"]) for r in races):
        needed.append("taxi")
    corpus_missing = sorted({k for r in races if r["family"] == "algos"
                             for k in ALGOS.r2_keys(r["lane"], r["dataset"])
                             if k.startswith("corpus/") and not os.path.isfile(ALGOS.corpus_path(k))})
    return needed, corpus_missing


def data_status(data_root, datasets, verify=False):
    """{dataset: {path, present, bytes, pinned_bytes, sha256_ok}}."""
    pins = {}
    manifest = os.path.join(REPO, "bench", "results", "dataset_store", "manifest.tsv")
    try:
        with open(manifest) as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) >= 3:
                    pins[f[0]] = (f[1], f[2])
    except OSError:
        pass
    out = {}
    for ds in datasets:
        path = os.path.join(data_root, DATA_FILES[ds])
        if ds == "higgs":
            path = os.environ.get("MOJOLEARN_BENCH_HIGGS") or path
        rec = {"path": path, "present": os.path.isfile(path), "r2_key": R2_KEYS[ds]}
        pin = pins.get(R2_KEYS[ds])
        if pin:
            rec["pinned_bytes"] = int(pin[0])
            rec["pinned_sha256"] = pin[1]
        if rec["present"]:
            rec["bytes"] = os.path.getsize(path)
            rec["size_ok"] = (rec["bytes"] == rec.get("pinned_bytes")) if pin else None
            if verify and pin:
                rec["sha256_ok"] = sha256_file(path) == pin[1]
        out[ds] = rec
    return out


# ---------------------------------------------------------------------------
# Result file
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# --invalidate-memory: a GPU figure read with the wrong counter, withdrawn
# ---------------------------------------------------------------------------

#: The GPU counters that are only valid for a torch arm (tools/bench_board_probe.py).
TORCH_GPU_METHODS = ("torch.cuda.max_memory_allocated", "torch.mps.driver_allocated_memory")


def _wrong_gpu_counter(cell):
    """A GPU cell of a non-torch arm whose GPU figure came from torch's
    allocator (before bench_board_probe took the arm's library, 2026-09-29)."""
    m = cell.get("memory") or {}
    return (cell.get("device") == "gpu"
            and str(cell.get("library") or "") not in PROBE.TORCH_LIBRARIES
            and str(m.get("gpu_method") or "").startswith(TORCH_GPU_METHODS))


def _withdraw_gpu_figure(cell, note):
    cell["peak_gpu_mb"] = None
    m = cell.setdefault("memory", {})
    m["peak_gpu_mb"] = None
    m["warmup_gpu_mb"] = None
    m["gpu_method_withdrawn"] = m.get("gpu_method")
    m["gpu_method"] = note


def invalidate_memory(out, prefixes, reason, fixed_at, store_path=None):
    """Mark the GPU memory of every finished cell whose figure came from the
    wrong counter (_wrong_gpu_counter) as not measured, in the races whose id
    starts with one of `prefixes` (comma list; "all" for every race). The
    times are untouched: the probe only read memory. The opponent store gets
    a corrected copy of each such record (the store keeps the latest per
    key). Idempotent: a withdrawn figure no longer carries a torch counter.
    Returns (board cells marked, store records corrected)."""
    rpath = os.path.join(out, "board.json")
    result = load_result(rpath)
    if result is None:
        raise SystemExit("--invalidate-memory: no board.json under %s" % out)
    want = [x.strip() for x in (prefixes or "").split(",") if x.strip()]
    note = "not measured (%s; fixed at %s)" % (reason, fixed_at)
    n_board = 0
    for rid, rec in (result.get("races") or {}).items():
        if not ("all" in want or any(rid.startswith(x) for x in want)):
            continue
        for c in rec.get("cells") or []:
            if _wrong_gpu_counter(c):
                _withdraw_gpu_figure(c, note)
                n_board += 1
    n_store = 0
    if store_path and os.path.exists(store_path):
        for r in STORE.load(store_path).values():
            k = r.get("key") or {}
            rid = "%s/%s/%s" % (k.get("family"), k.get("lane"), k.get("dataset"))
            cell = r.get("cell") or {}
            if ("all" in want or any(rid.startswith(x) for x in want)) and _wrong_gpu_counter(cell):
                fixed = json.loads(json.dumps(r))
                _withdraw_gpu_figure(fixed["cell"], note)
                fixed["corrected_at"] = now_utc()
                STORE.append(store_path, fixed)
                n_store += 1
    if n_board:
        result.setdefault("corrections", []).append(
            {"at": now_utc(), "what": "peak_gpu_mb withdrawn", "prefixes": want, "note": note,
             "cells": n_board, "store_records": n_store})
        save_result(rpath, result)
        write_board(out, result)
    return n_board, n_store


# ---------------------------------------------------------------------------
# --invalidate-arm: an arm that did not run what its name says, refused after the fact
# ---------------------------------------------------------------------------

def _refuse_cell(cell, reason):
    cell["status"] = "REFUSED(%s)" % reason
    cell["withdrawn"] = {"median_ms": cell.get("median_ms"), "min_ms": cell.get("min_ms"),
                         "max_ms": cell.get("max_ms"), "times_ms": cell.get("times_ms"),
                         "quality": cell.get("quality")}
    for k in ("median_ms", "min_ms", "max_ms", "warmup_ms", "quality", "peak_gpu_mb", "peak_host_mb",
              "ratio_ours_identical_over", "ratio_ours_fast_over"):
        if k in cell:
            cell[k] = None
    cell["times_ms"] = []
    cell["rounds"] = 0


def invalidate_arm(out, arm, reason, store_path=None, vendor=None):
    """Mark every finished cell of `arm` (fit and inference, run or stored) as
    REFUSED(reason): its times and quality are withdrawn (kept under
    `withdrawn`), the rest of the race stays, and the ratios are recomputed
    without it. For an arm whose measurement was not what its name says (on
    do-amd, 2026-09-29, `xgboost-gpu` trained on the host CPU), so the races
    need not be run again. The opponent store gets a refused copy of each of
    its records of the arm (of `vendor` when given). Idempotent. Returns
    (board cells refused, store records refused)."""
    rpath = os.path.join(out, "board.json")
    result = load_result(rpath)
    if result is None:
        raise SystemExit("--invalidate-arm: no board.json under %s" % out)
    n_board = 0
    for rid, rec in (result.get("races") or {}).items():
        hit = False
        for c in rec.get("cells") or []:
            if c.get("arm") == arm and not str(c.get("status", "")).startswith("REFUSED"):
                _refuse_cell(c, reason)
                n_board += 1
                hit = True
        infer = rec.get("infer_cells") or []
        for c in infer:
            if c.get("arm") == arm and not str(c.get("status", "")).startswith("REFUSED"):
                _refuse_cell(c, reason)
                n_board += 1
                hit = True
        if hit:
            rec["cells"] = add_ratios(rec.get("cells") or [])
            if infer:
                INFER._ratios(infer, _bb())
    n_store = 0
    if store_path and os.path.exists(store_path):
        for r in STORE.load(store_path).values():
            k = r.get("key") or {}
            cell = r.get("cell") or {}
            if k.get("arm") != arm or (vendor and k.get("vendor") != vendor) \
                    or str(cell.get("status", "")).startswith("REFUSED"):
                continue
            fixed = json.loads(json.dumps(r))
            _refuse_cell(fixed["cell"], reason)
            for ic in fixed.get("infer_cells") or []:
                _refuse_cell(ic, reason)
            fixed["corrected_at"] = now_utc()
            STORE.append(store_path, fixed)
            n_store += 1
    if n_board:
        result.setdefault("corrections", []).append(
            {"at": now_utc(), "what": "arm refused after the fact", "arm": arm, "reason": reason,
             "cells": n_board, "store_records": n_store})
        save_result(rpath, result)
        write_board(out, result)
    return n_board, n_store


def load_result(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return strip_our_cpu(json.load(fh))


def save_result(path, result):
    result["updated"] = now_utc()
    # Andrew 2026-10-10: every row names its exact hardware and version; never mix GPU models in a column.
    HW.annotate_release(result)
    # Andrew 2026-10-22: no stored ratio from an opponent pair whose parameters are not MATCHED
    enforce_pairs(result)
    tmp = path + ".tmp"
    encoded = json.dumps(result, indent=1, sort_keys=True, default=str)
    if len(encoded.encode()) > 50 * 1024 * 1024:
        # Preserve every value; machine-readable boards need not duplicate
        # indentation bytes once they reach the repository's file-size limit.
        encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), default=str)
    with open(tmp, "w") as fh:
        # Audit history makes these machine-readable boards large. One-space
        # indentation preserves every value while avoiding needless size;
        # BOARD.md is the human-facing rendering.
        fh.write(encoded)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Trees: run forest_speed_arm.py, parse its FSPEED lines
# ---------------------------------------------------------------------------

_KV = re.compile(r"(\S+?)=(.*?)(?=\s+\S+?=|$)")


def _kv(text):
    return {m.group(1): m.group(2).strip() for m in _KV.finditer(text.strip())}


def parse_tree_log(path):
    """{arms: {arm: rec}, verdict, verdict_line, shape, notes, bindings}."""
    summ = _load_tool("bench_all_summarize")
    arms, verdict, shape = summ.parse_tree_log(path)
    bindings, warm, notes, verdict_line, mem, libs = {}, {}, [], None, {}, {}
    states, calls, loops = {}, {}, {}
    small = _small_rows()
    with open(path, errors="replace") as fh:
        for line in fh:
            head, _, rest = line.rstrip("\n").partition(" ")
            if head == "FSPEED":
                # SMALL ROWS (2026-11-15): a scored round of more than one call carries calls= min_ms= max_ms=
                f = _kv(rest)
                rec = small.parse_suffix(f)
                if rec is not None and f.get("arm"):
                    calls.setdefault(f["arm"], []).append(dict(rec, round=f.get("round")))
            elif head == "BENCH_BINDING":
                f = _kv(rest)
                bindings[f.get("arm")] = f
            elif head == "FSPEED-WARMUP":
                f = _kv(rest)
                try:
                    warm[f.get("arm")] = float(f["ms"])
                except (KeyError, ValueError):
                    pass
            elif head == "FSPEED-NOTE":
                notes.append(rest[:300])
            elif head == "FSPEED-LIBRARY":
                try:
                    d = json.loads(rest)
                    libs[d.get("arm")] = d
                except ValueError:
                    pass
            elif head == "FSPEED-STATE":
                d = json.loads(rest)
                states[d["arm"]] = d["receipt"]
            elif head == "FSPEED-FIT-VERDICT":
                verdict_line = rest[:300]
            elif head == "LOOP_MODE":
                # A/B LOOP MODE (tools/ab_loop.py): `LOOP_MODE arm=<arm> <json record>`, one per own arm
                arm_kv, _, js = rest.partition(" ")
                try:
                    loops[arm_kv.partition("=")[2]] = json.loads(js)
                except ValueError:
                    pass
            elif head == "FSPEED-MEM":
                f = _kv(rest)
                try:
                    r = int(f.get("round"))
                except (TypeError, ValueError):
                    continue
                num = {}
                for k in ("host_mb", "gpu_mb", "children_mb"):
                    try:
                        num[k] = float(f[k])
                    except (KeyError, ValueError):
                        num[k] = None
                num["host_method"] = f.get("host_method")
                num["gpu_method"] = f.get("gpu_method")
                mem.setdefault(f.get("arm"), {})[r] = num
    return {"arms": arms, "verdict": verdict, "verdict_line": verdict_line,
            "shape": shape, "notes": notes, "bindings": bindings, "warmup": warm,
            "mem": {a: [rs[k] for k in sorted(rs)] for a, rs in mem.items()},
            "libraries": libs, "state_receipts": states, "scored_calls": calls, "loop_mode": loops}


#: attribution runs only: the own arms (and their order) a tree race times; see select_own_arms
OWN_ARMS_ENV = "MOJOLEARN_BENCH_OWN_ARMS"


def select_own_arms(races, environ=None):
    """ATTRIBUTION RUNS ONLY (tools/ops/attribution_job.sh): MOJOLEARN_BENCH_OWN_ARMS (comma list) narrows every tree
    race to exactly those planned own arms, in that order (one arm alone, or the arm-order test); a board never sets
    it. The race's `our_arms` and `arms` are narrowed, not only the driver command: fb3-attr-tool (2026-11-17, L40S
    attribution job) -- the env used to reach tree_cmd alone, so the preflight still expected a probe of every
    planned own arm and refused `ours-prebinned` / `ours-gain0` alone with "missing parameter/version probe: ours"
    (bench_board rc 1, four runs on each wheel). An arm the race does not plan is refused by name."""
    env = os.environ if environ is None else environ
    forced = [a.strip() for a in (env.get(OWN_ARMS_ENV) or "").split(",") if a.strip()]
    if not forced:
        return races
    out = []
    for race in races:
        ours = race.get("our_arms") or {}
        own = [a for a in ours if a != "ours-ab"]
        if race.get("family") != "trees" or not own:
            out.append(race)
            continue
        unknown = [a for a in forced if a not in own]
        if unknown:
            raise ValueError("%s names arms the race does not plan: %s (planned: %s)"
                             % (OWN_ARMS_ENV, ",".join(unknown), ",".join(own)))
        keep = {a: ours[a] for a in forced}
        if "ours-ab" in ours:
            keep["ours-ab"] = ours["ours-ab"]
        out.append(dict(race, our_arms=keep, arms=list(keep) + [a for a in race["arms"] if a not in ours]))
    return out


def tree_cmd(ctx, race):
    ours = race["our_arms"]
    # the mode of the race's own arms: `ours`, else its paired own arms' (gbdt-categorical on NVIDIA keeps only
    # ours-catboost-gpu; a fast-only board must not fall back to identical there; lane fast-measure-prep, 2026-12-03)
    primary = ours.get("ours") or next((m for a, m in ours.items() if a != "ours-ab"), "identical")
    cmd = [ctx["python"], "-u", ctx["tree_driver"], "--lane", race["lane"],
           "--dataset", tree_driver_dataset(race["lane"], race["dataset"])]
    if race["rows"]:
        cmd += ["--rows", str(int(race["rows"]))]
    if race["opponents"]:
        cmd += ["--devices", tree_devices(ctx["vendor"], race["lane"]),
                "--arms", ",".join(race["opponents"])]
    else:
        cmd += ["--ours-only"]
    # board-smoke-3 (2026-11-16): only the planned own arms are built and timed (the driver otherwise
    # times every paired own arm, e.g. gbdt-categorical's `ours` whose catboost-cpu is not on a GPU board,
    # and its unplanned cells refuse the race). `ours-ab` stays --ours-ab's.
    # ATTRIBUTION RUNS: MOJOLEARN_BENCH_OWN_ARMS already narrowed and ordered race["our_arms"] (select_own_arms)
    own = [a for a in ours if a != "ours-ab"]
    if own and not ctx.get("opponents_only"):
        cmd += ["--own-arms", ",".join(own)]
    if "ours-ab" in ours:
        cmd += ["--ours-ab", "numeric_mode='%s'" % ours["ours-ab"]]
    if ctx.get("opponents_only"):
        if ours or not race["opponents"]:
            raise ValueError("opponents-only tree command requires only opponents")
        cmd += ["--opponents-only"]
    cmd += ["--mem"]
    if ctx.get("infer"):
        cmd += INFER.driver_args(race)
    env = {"MOJOLEARN_NUMERIC_MODE": primary,
           "MOJOLEARN_SPEED_EXPECTED_VENDOR": VENDOR_API[ctx["vendor"]],
           "MOJOLEARN_SPEED_ROUNDS": str(ctx["rounds"]),
           "MOJOLEARN_SPEED_SIZE": "shipped",
           "MOJOLEARN_SPEED_BUDGET_S": str(ctx["arm_budget_s"]),
           "MOJOLEARN_SPEED_DEADLINE_S": str(ctx["race_deadline_s"])}
    # ROCm 7 board setup (2026-10-30): AMD's ROCm LightGBM loads libomp.so, absent from the loader path on the DO
    # "AMD AI/ML Ready" image (ROCm 7.14); child_env puts this one-library directory first for races with that arm
    if ctx["vendor"] == "amd" and any(a.startswith("lightgbm-") for a in (race["opponents"] or ())):
        omp = amd_libomp_dir(ctx["python"])
        if omp:
            env[LIBOMP_DIR_ENV] = omp
    return cmd, env


def _status(ms, refused, rounds):
    if refused and not ms:
        return "REFUSED(%s)" % refused
    if not ms:
        return "UNKNOWN(no rounds)"
    if len(ms) < rounds:
        return "PARTIAL(%d/%d rounds)" % (len(ms), rounds)
    return "ok"


NOT_SCORED = "not-scored"
#: COMPILE-IN-CLOCK (Andrew 2026-10-14): a cell timed with a torch.compile (re)compile inside a scored
#: call; shown as measured and flagged, never hidden (tools/bench_board_compile_guard.py).
COMPILE = _load_tool("bench_board_compile_guard")
RECOMPILED = COMPILE.STATUS
#: statuses whose median is a complete timing, shown with a ratio
TIMED_STATUSES = ("ok", NOT_SCORED, RECOMPILED)


def flag_recompiles(cells):
    """Relabel each cell whose scored calls compiled ("recompiled-in-clock"); its times stay as measured."""
    for c in cells:
        COMPILE.flag_cell(c, c.get("recompiles_in_timed_run"))
    return cells


#: a cell's explicit reason for a quality it does not record (bench_board_infer, bench_board_neural); shown with the
#: cell, never a gate and never a quality failure of the arm
QUALITY_UNAVAILABLE = "quality_unavailable"
#: quality keys that are not a score: a cell holding only these recorded no quality
QUALITY_NON_METRIC = ("scorer", "reference", "rows", QUALITY_UNAVAILABLE)


#: inference batches the scorer is defined not to score, per family: the trees `large` batch is the first
#: --infer-large-rows TRAINING rows (bench/speed/forest_speed_arm.py), a throughput batch; only `test` is scored, and
#: the 0.8.55 record is "not-scored" too. The completion check never asks these for quality (records written before
#: bench_board_infer stated quality_unavailable included).
UNSCORED_INFER_BATCHES = {"trees": ("large",)}


def unscored_by_design(rec, phase, cell):
    """The reason a cell has no quality by design (no scorer is defined for it), else None."""
    if phase == "infer" and cell.get("batch") in UNSCORED_INFER_BATCHES.get(rec.get("family"), ()):
        return "%s infer batch %s: training rows, no scorer by design (the test batch is scored)" % (
            rec.get("family"), cell.get("batch"))
    return None


def mark_not_scored(cells):
    """"ok" only if scored (lane harness-evidence, 2026-10-14). A cell timed in every round whose quality scorer
    failed or never ran gets status "not-scored" and `scorer_error`; its times stay exactly as measured. The
    board shows "quality not scored (scorer failed)"; it is a display status, never an exclusion (quality is
    always shown and never gates a race, Andrew 2026-10-14), and never a quality failure of the arm.
    A context cell (not an opponent) is left alone: it is never judged."""
    for c in cells:
        if c.get("status") != "ok" or c.get("mode") == "context":
            continue
        q = c.get("quality") or {}
        why = BQ.scorer_failure(q)
        if why is None and not any(k not in QUALITY_NON_METRIC for k in q):
            why = (("quality unavailable: " + str(q[QUALITY_UNAVAILABLE])) if q.get(QUALITY_UNAVAILABLE) else
                   "the race recorded no quality for this arm (its scorer did not run)")
        if why is not None:
            c.update(status=NOT_SCORED, scorer_error=why[:2000])
    return cells


def measurement_completion(rec):
    """Report missing time/quality after execution, without judging score quality.

    This is not a smoke, admission gate, or reason to stop the next recipe.
    Preserve every original timing, quality value and execution status.
    """
    def finite(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    issues = []
    checked = 0
    for phase, field in (("fit", "cells"), ("infer", "infer_cells")):
        cells = [c for c in rec.get(field) or []
                 if c.get("status") in TIMED_STATUSES and c.get("mode") != "context"]
        # Existing scorers define these metrics; requiring recorded fields does
        # not invent a new quality threshold or hide a poor result.
        metrics = set().union(*(set(c.get("quality") or {}) for c in cells))
        metrics &= set(BQ.ABSOLUTE) | set(BQ.RELATIVE) | set(BQ.REFERENCE) | set(BQ.AGREEMENT)
        if rec.get("family") == "algos" and rec.get("lane") in ("rnn-clf", "gru-clf", "lstm-clf"):
            metrics |= {"accuracy", "logloss"}
        for cell in cells:
            checked += 1
            missing = []
            times, rounds = cell.get("times_ms"), cell.get("rounds")
            if (not isinstance(times, list) or not times
                    or type(rounds) is not int or rounds != len(times)
                    or any(not finite(t) or t < 0 for t in times)):
                missing.append("complete finite timing samples")
            for key in ("median_ms", "warmup_ms"):
                if not finite(cell.get(key)) or cell[key] < 0:
                    missing.append(key)
            quality = cell.get("quality") or {}
            why = BQ.scorer_failure(quality)
            declared = quality.get(QUALITY_UNAVAILABLE) or unscored_by_design(rec, phase, cell)
            if why:
                missing.append("quality scorer: " + str(why))
            elif declared and not any(k not in QUALITY_NON_METRIC for k in quality):
                # QUALITY-MISSING FIX (2026-11-13): a cell that states why it records no quality (the trees large
                # batch: training rows) is recorded with its reason, not incomplete; the reason is shown
                pass
            elif cell.get("status") == NOT_SCORED:
                missing.append("quality scorer: " + str(cell.get("scorer_error") or "not scored"))
            elif not any(k not in ("scorer", "reference", "rows") for k in quality):
                missing.append("quality scores")
            for metric in sorted(metrics):
                if declared and metric not in quality:
                    continue    # the cell's own reason covers the metrics it does not record
                if not finite(BQ.metric_value(cell, quality, metric)):
                    missing.append("quality metric: " + metric)
            if missing:
                issues.append(dict(arm=cell.get("arm"), phase=phase, batch=cell.get("batch"), missing=missing))
    return dict(status="incomplete" if issues else ("recorded" if checked else "not measured"),
                checked_cells=checked, issues=issues,
                scope="time and quality presence only; no quality acceptance threshold")


def _from_wheel(path, ctx):
    if not path:
        return "UNKNOWN(no binding path)"
    # an in-repo adapter or library tree is not the installed wheel (bindings/ is the retired old package's tree)
    for tree in ("python_capi", "bindings"):
        if os.path.abspath(path).startswith(os.path.join(REPO, tree) + os.sep):
            return "NOT-FROM-WHEEL(%s)" % path
    return "wheel" if "site-packages" in path or "dist-packages" in path else "UNKNOWN(%s)" % path


def tree_cells(ctx, race, parsed):
    cells = []
    seen = set()
    rounds = ctx["rounds"]
    names = list(race["arms"]) + [a for a in parsed["arms"] if a not in race["arms"]]
    for arm in names:
        if arm in seen or arm in ("all", "*-cpu"):
            continue
        seen.add(arm)
        a = parsed["arms"].get(arm)
        mode = race["our_arms"].get(arm)
        cell = base_cell(ctx, race, arm, mode)
        if a is None:
            cell["status"] = "UNKNOWN(not in log)"
            cells.append(cell)
            continue
        ms = a["ms"]
        cell.update(times_ms=ms, warmup_ms=parsed["warmup"].get(arm),
                    median_ms=float(statistics.median(ms)) if ms else None,
                    min_ms=min(ms) if ms else None, max_ms=max(ms) if ms else None,
                    rounds=len(ms), status=_status(ms, a["refused"], rounds),
                    quality=dict(a["acc"]),
                    hash=(a["hashes"][-1] if a["hashes"] else None),
                    hash_stable=(len(set(a["hashes"])) == 1) if a["hashes"] else None,
                    state_receipts=([parsed["state_receipts"][arm]]
                                    if arm in parsed.get("state_receipts", {}) else []),
                    fit=a["fit"], shape=parsed["shape"],
                    comparability={"fit_verdict": parsed["verdict"] or "UNKNOWN",
                                   "span": {"input_home": "host", "inside_clock": "model construction, fit, arm.sync",
                                            "outside_clock": "operation_prepare, score, consumed-output hashing",
                                            "source": "tools/speed_gbdt_arm.py run"},
                                   "fit_verdict_line": parsed["verdict_line"]},
                    verdict=parsed["verdict"] or "UNKNOWN")
        # SMALL ROWS (2026-11-15): calls per scored run and the spread of every call (median_ms is their median)
        cell.update(_small_rows().cell_fields((parsed.get("scored_calls") or {}).get(arm)))
        cell.update(memory_fields(parsed.get("mem", {}).get(arm)))
        # A/B LOOP MODE (tools/ab_loop.py): the trees driver's LOOP_MODE line of this arm
        if arm in (parsed.get("loop_mode") or {}):
            cell["loop_mode"] = parsed["loop_mode"][arm]
        lib = (parsed.get("libraries") or {}).get(arm) or {}
        cell["library_version"] = lib.get("version")
        cell["device_name"] = lib.get("device_name")
        if mode:
            b = parsed["bindings"].get(arm) or {}
            cell["binding"] = b
            cell["mode_witness"] = b.get("compiled")
            cell["installed_wheel"] = _from_wheel(b.get("path"), ctx)
            if b and (b.get("compiled") != mode or b.get("resolved") != mode):
                cell["status"] = "MODE-MISMATCH(requested %s, compiled %s)" % (mode, b.get("compiled"))
        cells.append(cell)
    return strip_our_cpu_cells(cells)


def memory_fields(samples):
    """peak_host_mb / peak_gpu_mb and the `memory` record of one cell from
    its per-round samples (warm-up first; tools/bench_board_probe.py)."""
    if not samples:
        return {"peak_host_mb": None, "peak_gpu_mb": None,
                "memory": {"host_method": "not sampled", "gpu_method": "not sampled"}}
    m = PROBE.summarize(samples)
    return {"peak_host_mb": m["peak_host_mb"], "peak_gpu_mb": m["peak_gpu_mb"], "memory": m}


def is_our_cpu_cell(c):
    """A cell of ours that ran on the CPU: the old `ours-cpu` arm, any arm of
    ours on the host (bench_board_probe.is_our_cpu_arm), or a mojolearn cell
    whose device is the CPU (an old neural *-infer / host train lane)."""
    if c.get("library") != "mojolearn" and not str(c.get("arm", "")).startswith("ours"):
        return False
    return c.get("arm") == CPU_ARM or PROBE.is_our_cpu_arm(c.get("arm")) \
        or c.get("device") == "cpu"


def strip_our_cpu_cells(cells):
    """Our CPU is never on a board (Andrew, Oct 2 2026): drop every cell of ours
    on the CPU and every our-CPU ratio, whatever an old record holds."""
    out = []
    for c in cells or []:
        if is_our_cpu_cell(c):
            continue
        c.pop("ratio_ours_cpu_over", None)
        out.append(c)
    return out


def strip_our_cpu(result):
    """strip_our_cpu_cells over a whole board record, in place. A race whose
    every cell of ours ran on the CPU (and has none on the GPU) is dropped."""
    races = (result or {}).get("races") or {}
    for rid in list(races):
        rr = races[rid]
        if rr.get("infer_cells"):
            rr["infer_cells"] = strip_our_cpu_cells(rr["infer_cells"])
        cells = rr.get("cells")
        if not cells:
            continue
        had_ours = any(c.get("library") == "mojolearn" for c in cells)
        kept = strip_our_cpu_cells(cells)
        if had_ours and not any(c.get("library") == "mojolearn" for c in kept):
            del races[rid]
            continue
        rr["cells"] = kept
    return result


# ---------------------------------------------------------------------------
# Classical: prep once, race per (lane, dataset); read the race JSON
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# --inputs synthetic: the release measurement smoke's inputs, generated on the box (tools/smoke_inputs.py)
# ---------------------------------------------------------------------------

#: {race id: {input, verify_lanes, files}} from --inputs-map (tools/release_measurement_smoke.py smoke_inputs); empty
#: outside the smoke's synthetic mode
INPUT_MAP = {}
INPUT_VERIFY = "verify fixture"
#: a fixture race's data directories carry this after their rows tag, so its fixture blocks never meet the blocks a
#: sliced-file or no-verify-lane race of the same (block, dataset) reads
FIXTURE_DIR_TAG = "-verify-fixtures"


def fixture_race(race):
    """True for a race whose prep takes fixture `base` instead of its dataset: on the verify fixture in the map
    and reading a data file (a race reading no file keeps the driver's own seeded inputs)."""
    rec = INPUT_MAP.get(race.get("id")) if INPUT_MAP else None
    return bool(rec and rec.get("input") == INPUT_VERIFY and rec.get("files"))


def set_inputs(args):
    """--inputs: 'datasets' (every timed run) or 'synthetic' (--smoke only, with --inputs-map): THE SMOKE STAGES NO
    DATA. A race on the verify fixture preps from fixture `base`; every dataset file another race's loader opens is
    generated on the box in its own schema (tools/smoke_inputs.py), under <out>/work/, which --drop-race-scratch
    deletes once the race's record is written. The mode reaches every driver through this process's environment
    (child_env copies it)."""
    mode = getattr(args, "inputs", None) or "datasets"
    if mode == "datasets":
        if getattr(args, "inputs_map", None):
            raise SystemExit("bench_board: --inputs-map is for --inputs synthetic")
        return mode
    if not args.smoke:
        raise SystemExit("bench_board: --inputs synthetic is for --smoke runs (a timed board reads its datasets)")
    if not getattr(args, "inputs_map", None):
        raise SystemExit("bench_board: --inputs synthetic needs --inputs-map (release_measurement_smoke.py writes it)")
    with open(args.inputs_map) as fh:
        doc = json.load(fh)
    INPUT_MAP.clear()
    INPUT_MAP.update(doc.get("recipes", doc))
    SI = _smoke_inputs()
    os.environ[SI.MODE_ENV] = mode
    os.environ[SI.SYNTH_DIR_ENV] = os.path.join(os.path.abspath(os.path.expanduser(args.out)), "work",
                                                "smoke-synthetic")
    return mode


_SMOKE_INPUTS = []


def _smoke_inputs():
    if not _SMOKE_INPUTS:
        _SMOKE_INPUTS.append(_load_tool("smoke_inputs"))
    return _SMOKE_INPUTS[0]


def _synthetic_on():
    return os.environ.get("MOJOLEARN_BOARD_INPUTS", "datasets") == "synthetic"


def _fixture_tag(race):
    return FIXTURE_DIR_TAG if race is not None and fixture_race(race) else ""


def classical_data_dir(ctx, rows, race=None):
    base = ctx["ctd_data"] or os.path.join(ctx["out"], "ctd-data")
    return os.path.join(base, "rows-" + rows_tag(rows) + _fixture_tag(race))


def ensure_classical_prep(ctx, races):
    """Untimed block prep, once per box and row cap; skipped when every block
    the races need already has its JSON record."""
    need = {}
    for r in races:
        if r["family"] == "classical":
            need.setdefault((r["rows"], fixture_race(r)), (r, set()))[1].add((r["lane"], r["dataset"]))
    for (rows, fixture), (r0, pairs) in need.items():
        d = classical_data_dir(ctx, rows, r0)
        missing = sorted(p for p in pairs if not os.path.exists(
            os.path.join(d, "%s-%s.json" % (CLASSICAL_BLOCK[p[0]], p[1]))))
        if not missing:
            continue
        lanes = sorted({p[0] for p in missing})
        dss = sorted({p[1] for p in missing})
        cmd = [ctx["python"], "-u", ctx["classical_driver"], "prep", "--data", d,
               "--lanes", ",".join(lanes), "--datasets", ",".join(dss)]
        if rows:
            cmd += ["--max-rows", str(int(rows))]
        if fixture:
            cmd += ["--inputs", "verify-fixtures"]
        log = os.path.join(ctx["out"], "logs", "classical-prep-rows-%s%s.log" % (rows_tag(rows), _fixture_tag(r0)))
        print("bench_board: classical prep rows=%s lanes=%s datasets=%s"
              % (rows_tag(rows), ",".join(lanes), ",".join(dss)), flush=True)
        rc = run_logged(cmd, child_env(ctx), log, 6 * 3600, nice=ctx["nice"])
        if rc != 0:
            print("bench_board: classical prep rc %d (see %s); its races will fail by name"
                  % (rc, log), flush=True)


def race_round_seconds(path):
    """{race id: seconds} from a --race-round-seconds file ({"round_seconds": {...}}), or {} without one."""
    if not path:
        return {}
    with open(path) as fh:
        doc = json.load(fh)
    return {str(k): int(v) for k, v in (doc.get("round_seconds") or {}).items() if v}


def round_seconds_for(ctx, race, default):
    """The per-round ceiling of one race: its own cap (--race-round-seconds, a stored-base A/B arm), else
    --round-seconds, else the family default DEFAULT."""
    return (ctx.get("race_round_seconds") or {}).get(race.get("id")) or ctx["round_seconds"] or default


def classical_cmd(ctx, race):
    lane, ds = race["lane"], race["dataset"]
    rsec = round_seconds_for(ctx, race, classical_round_seconds(lane, ds, ctx["vendor"]))
    cmd = [ctx["python"], "-u", ctx["classical_driver"], "race",
           "--lane", lane, "--dataset", ds,
           "--data", classical_data_dir(ctx, race["rows"], race),
           "--out", os.path.join(ctx["out"], "raw", "classical", "rows-" + rows_tag(race["rows"])),
           "--work", os.path.join(ctx["out"], "work"),
           "--root", REPO,
           "--arms", ",".join(race["arms"]),
           "--rounds", str(ctx["rounds"]),
           "--round-seconds", str(rsec),
           "--warmup-seconds", str(max(rsec, 600)),
           "--ours-python", shlex.quote(ctx["python"]),
           "--theirs-python", shlex.quote(ctx["python"])]
    if ctx.get("infer"):
        cmd += INFER.driver_args(race)
    env = {}
    ceiling = 600 + max(rsec, 600) * len(race["arms"]) + rsec * ctx["rounds"] * len(race["arms"]) + 900
    return cmd, env, ceiling


def more_data_dir(ctx, rows, race=None):
    base = ctx.get("more_data") or os.path.join(ctx["out"], "more-data")
    return os.path.join(base, "rows-" + rows_tag(rows) + _fixture_tag(race))


def ensure_more_prep(ctx, races):
    """classical2 block prep, untimed, once per box and row cap; skipped when
    every block the races need already has its JSON record."""
    need = {}
    for r in races:
        if r["family"] == "classical2":
            need.setdefault((r["rows"], fixture_race(r)), (r, set()))[1].add((r["lane"], r["dataset"]))
    for (rows, fixture), (r0, pairs) in need.items():
        d = more_data_dir(ctx, rows, r0)
        missing = sorted(p for p in pairs if not os.path.exists(
            os.path.join(d, "%s-%s.json" % (MORE.block_of(p[0]), p[1]))))
        if not missing:
            continue
        lanes = sorted({p[0] for p in missing})
        dss = sorted({p[1] for p in missing if p[1] in DATASETS}) or ["taxi"]
        cmd = [ctx["python"], "-u", ctx["more_driver"], "prep", "--data", d,
               "--lanes", ",".join(lanes), "--datasets", ",".join(dss)]
        if rows:
            cmd += ["--max-rows", str(int(rows))]
        if fixture:
            cmd += ["--inputs", "verify-fixtures"]
        log = os.path.join(ctx["out"], "logs", "classical2-prep-rows-%s%s.log" % (rows_tag(rows), _fixture_tag(r0)))
        print("bench_board: classical2 prep rows=%s lanes=%s datasets=%s"
              % (rows_tag(rows), ",".join(lanes), ",".join(dss)), flush=True)
        rc = run_logged(cmd, child_env(ctx), log, 6 * 3600, nice=ctx["nice"])
        if rc != 0:
            print("bench_board: classical2 prep rc %d (see %s); its races will fail by name"
                  % (rc, log), flush=True)


def more_round_seconds(rows):
    return 600 if rows else 3600


def more_cmd(ctx, race):
    """tools/bench_board_more.py race for one classical2 (lane, dataset)."""
    rsec = round_seconds_for(ctx, race, more_round_seconds(race["rows"]))
    cmd = [ctx["python"], "-u", ctx["more_driver"], "race",
           "--lane", race["lane"], "--dataset", race["dataset"],
           "--data", more_data_dir(ctx, race["rows"], race),
           "--arms", ",".join(race["arms"]),
           "--rounds", str(ctx["rounds"]),
           "--out", os.path.join(ctx["out"], "raw", "classical2", "rows-" + rows_tag(race["rows"])),
           "--work", os.path.join(ctx["out"], "work"),
           "--ours-python", shlex.quote(ctx["python"]),
           "--theirs-python", shlex.quote(ctx["python"]),
           "--ready-seconds", str(rsec), "--warmup-seconds", str(rsec),
           "--round-seconds", str(rsec)]
    n = len(race["arms"])
    ceiling = 600 + rsec * n * 2 + rsec * ctx["rounds"] * n + 900
    return cmd, {}, ceiling


def more_json_path(ctx, race):
    return os.path.join(ctx["out"], "raw", "classical2", "rows-" + rows_tag(race["rows"]),
                        "%s-%s.json" % (race["lane"], race["dataset"]))


def algos_data_dir(ctx, rows, race=None):
    base = ctx.get("algos_data") or os.path.join(ctx["out"], "algos-data")
    return os.path.join(base, "rows-" + rows_tag(rows) + _fixture_tag(race))


def ensure_algos_prep(ctx, races):
    """algos block prep, untimed, once per box and row cap (the driver skips
    every block whose JSON record exists)."""
    need = {}
    for r in races:
        if r["family"] == "algos":
            need.setdefault((r["rows"], fixture_race(r)), (r, set()))[1].add((r["lane"], r["dataset"]))
    for (rows, fixture), (r0, pairs) in need.items():
        lanes = sorted({p[0] for p in pairs})
        dss = sorted({p[1] for p in pairs if p[1] in DATASETS}) or ["taxi"]
        cmd = [ctx["python"], "-u", ctx["algos_driver"], "prep", "--data", algos_data_dir(ctx, rows, r0),
               "--lanes", ",".join(lanes), "--datasets", ",".join(dss)]
        if rows:
            cmd += ["--max-rows", str(int(rows))]
        if fixture:
            cmd += ["--inputs", "verify-fixtures"]
        if INPUT_MAP:
            # the smoke's inputs: exactly the races' datasets, so no block is built from data its group did not stage
            cmd += ["--race-datasets", ",".join(sorted({p[1] for p in pairs}))]
        log = os.path.join(ctx["out"], "logs", "algos-prep-rows-%s%s.log" % (rows_tag(rows), _fixture_tag(r0)))
        print("bench_board: algos prep rows=%s lanes=%d datasets=%s"
              % (rows_tag(rows), len(lanes), ",".join(dss)), flush=True)
        if _in_smoke_worker():
            # smoke-fixes r14 (2026-10-14; algos recipes STARTED at 5 s): inside the campaign smoke's worker every
            # algos recipe started a `bench_board_algos.py prep` interpreter (imports included) inside its own
            # 5 s, only for the driver to find every block prepared by the smoke's stage. The same prep (its
            # main(argv): it skips every block whose JSON record exists) now runs as a function call there
            # (probe_run; another interpreter or loader environment still gets a subprocess)
            rc = probe_run(cmd, child_env(ctx), log, 6 * 3600, nice=ctx["nice"])[0]
        else:
            rc = run_logged(cmd, child_env(ctx), log, 6 * 3600, nice=ctx["nice"])
        if rc != 0:
            print("bench_board: algos prep rc %d (see %s); its races will fail by name"
                  % (rc, log), flush=True)


#: The neural-layer fixtures (tools/neural_fixtures.py) are the one place torch makes the inputs and initial weights
#: of our arm on the algos layer lanes (conv2d, gcn, graphsage, moe, ...). SMOKE-NOT-RUN FIX (2026-11-13, candidate
#: 4c2340386abc): the ours-only measurement job staged no fixture set, so every such row's parameter probe refused
#: ("neural fixtures missing ... no <cache>/algos-data/neural-fixtures/manifest.json"), preflight dropped the
#: recipe, and the smoke reported "arm=- not run" on both vendors. With --fixtures-venv the board makes the set
#: itself, untimed and before any probe: a CPU-torch venv (FIXTURES_TORCH_INDEX, torch at the board's pinned
#: version without its device suffix, torch-geometric at the algos pin) that only runs `neural_fixtures.py
#: generate`; our arm never imports torch, and CPU torch gives every vendor the same bytes.
FIXTURES_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
FIXTURES_VENV_MARKER = ".mojolearn-fixtures-venv"


def fixtures_requirements(vendor):
    """[numpy, torch==<board pin, no +cuda/+rocm suffix>, torch-geometric==<algos pin>, NEURAL_PINS...].

    QUALITY-MISSING FIX (2026-11-13, candidate ba08dac006 L40S): the same CPU-torch venv is the interpreter of the
    neural forward lanes' untimed eager FP32 quality reference (bench_board_neural --reference-python), which needs
    einops (the Mamba-1 reference scan) and transformers (the transformer twin); the ours-only measurement venv has
    no torch, so rel_fro_vs_torch_eager_fp32 was silently missing on mamba1/2/3-forward and transformer-forward."""
    torch = DEFAULT_TORCH_SPEC.get(vendor) or DEFAULT_TORCH_SPEC["apple"]
    torch = torch.split()[0].split("+")[0]
    pyg = [r for r in ALGOS.PINS_COMMON if r.lower().startswith("torch-geometric==")]
    return ["numpy", torch] + pyg[:1] + list(NEURAL_PINS)


def ensure_reference_python(ctx, races):
    """The CPU-torch reference interpreter for the neural races whose quality has a torch reference
    (bench_board_neural.TORCH_REFERENCE_LANES), made from --fixtures-venv; ctx["reference_python"]. Without
    --fixtures-venv nothing is made and the reference runs in the race's own --theirs-python (a full opponent
    venv has torch); when that fails the arm's cell says quality_unavailable, never a silent gap."""
    lanes = set(NEURAL_TORCH_REFERENCE_LANES)
    if not ctx.get("fixtures_venv") or not any(r["family"] == "neural" and r["lane"] in lanes for r in races):
        return None
    log = os.path.join(ctx["out"], "logs", "neural-fixtures.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    py = ensure_fixtures_venv(ctx["fixtures_venv"], ctx["vendor"], log)
    if not py:
        print("bench_board: the reference venv failed (see %s); the torch quality reference says "
              "quality_unavailable" % log, flush=True)
        return None
    ctx["reference_python"] = py
    return py


#: bench_board_neural.TORCH_REFERENCE_LANES (kept literal: this module never imports the neural driver)
NEURAL_TORCH_REFERENCE_LANES = ("transformer-forward", "mamba1-forward", "mamba2-forward", "mamba3-forward")


def layer_races(races):
    """The algos races whose own arm reads the neural fixtures (lane kind "layer")."""
    return [r for r in races if r["family"] == "algos"
            and (ALGOS.LANES.get(r["lane"]) or {}).get("kind") == "layer"]


def ensure_fixtures_venv(vdir, vendor, log):
    """The generator interpreter at `vdir` (made once; parallel smoke shards share it under a lock), or None."""
    import fcntl
    reqs = fixtures_requirements(vendor)
    py = os.path.join(vdir, "bin", "python")
    marker = os.path.join(vdir, FIXTURES_VENV_MARKER)
    os.makedirs(os.path.dirname(os.path.abspath(vdir)) or ".", exist_ok=True)
    with open(os.path.abspath(vdir) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with open(marker) as fh:
                if fh.read().split() == reqs and os.path.exists(py):
                    return py
        except OSError:
            pass
        if not os.path.exists(py) and run_logged([sys.executable, "-m", "venv", vdir], None, log, 1800) != 0:
            return None
        pip = [py, "-m", "pip", "install", "--no-input", "--disable-pip-version-check"]
        if run_logged(pip + ["--index-url", FIXTURES_TORCH_INDEX, "--extra-index-url", "https://pypi.org/simple"]
                      + reqs[:2], None, log, 3600) != 0:
            return None
        if len(reqs) > 2 and run_logged(pip + reqs[2:], None, log, 3600) != 0:
            return None
        with open(marker, "w") as fh:
            fh.write("\n".join(reqs) + "\n")
        return py


def fixtures_cover(fixdir, races, data_dirs):
    """Whether the manifest in `fixdir` was generated over every data dir and lane these races read."""
    try:
        with open(os.path.join(fixdir, "manifest.json")) as fh:
            man = json.load(fh)
    except (OSError, ValueError):
        return False
    have_dirs = {os.path.abspath(d) for d in man.get("data_dirs") or []}
    have_lanes = {e.get("lane") for e in (man.get("entries") or {}).values()}
    return (set(data_dirs) <= have_dirs) and {r["lane"] for r in races} <= have_lanes


def ensure_neural_fixtures(ctx, races):
    """Untimed: make the neural-layer fixture set the layer races' own arm reads, beside their algos blocks
    (tools/neural_fixtures.default_dir), when --fixtures-venv is given and the set there does not cover them.
    Without it (or on a failure) nothing is made and those races refuse by name in their probe, which the
    preflight and the smoke verdict now carry ("probe refused: ... neural fixtures missing"), never "not run"."""
    layer = layer_races(races)
    if not layer:
        return None
    NF = _load_tool("neural_fixtures")
    dirs = sorted({os.path.abspath(algos_data_dir(ctx, r["rows"], r)) for r in layer})
    fixdir = NF.default_dir(dirs[0])
    if fixtures_cover(fixdir, layer, dirs):
        return fixdir
    if not ctx.get("fixtures_venv"):
        print("bench_board: neural fixtures missing for %d layer race(s) under %s and no --fixtures-venv; "
              "their own arm refuses by name" % (len(layer), fixdir), flush=True)
        return None
    log = os.path.join(ctx["out"], "logs", "neural-fixtures.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    py = ensure_fixtures_venv(ctx["fixtures_venv"], ctx["vendor"], log)
    if not py:
        print("bench_board: the fixtures venv failed (see %s); the layer races refuse by name" % log, flush=True)
        return None
    # every algos mirror present beside them (the board's c1 cache holds the smoke's rows and the full rows): one
    # manifest covers both, so the timed board does not regenerate what its smoke shard made
    base = os.path.dirname(dirs[0])
    present = os.listdir(base) if os.path.isdir(base) else []
    mirrors = sorted({os.path.join(base, d) for d in present
                      if d.startswith("rows-") and os.path.isdir(os.path.join(base, d))} | set(dirs))
    lanes = sorted({r["lane"] for r in layer} | _fixture_lanes(fixdir))
    tmp = fixdir + ".new"
    shutil.rmtree(tmp, ignore_errors=True)
    cmd = [py, "-u", os.path.join(HERE, "neural_fixtures.py"), "generate", "--out", tmp, "--lanes", ",".join(lanes)]
    for d in mirrors:
        cmd += ["--data", d]
    env = child_env(ctx)
    env.pop(NF.ENV_DIR, None)
    print("bench_board: neural fixtures: generating %s over %d mirror(s) into %s" % (",".join(lanes), len(mirrors),
                                                                                    fixdir), flush=True)
    rc = run_logged(cmd, env, log, 3600, nice=ctx["nice"])
    if rc == 0:
        rc = run_logged([sys.executable, os.path.join(HERE, "neural_fixtures.py"), "verify", "--dir", tmp],
                        None, log, 1800)
    if rc != 0:
        print("bench_board: neural fixtures generate/verify rc %d (see %s); the layer races refuse by name"
              % (rc, log), flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
        return None
    shutil.rmtree(fixdir, ignore_errors=True)
    os.replace(tmp, fixdir)
    return fixdir


def _fixture_lanes(fixdir):
    try:
        with open(os.path.join(fixdir, "manifest.json")) as fh:
            return {e.get("lane") for e in (json.load(fh).get("entries") or {}).values()} - {None}
    except (OSError, ValueError):
        return set()


def algos_cmd(ctx, race):
    """tools/bench_board_algos.py race for one algos (lane, dataset)."""
    rsec = round_seconds_for(ctx, race, more_round_seconds(race["rows"]))
    cmd = [ctx["python"], "-u", ctx["algos_driver"], "race",
           "--lane", race["lane"], "--dataset", race["dataset"],
           "--data", algos_data_dir(ctx, race["rows"], race),
           "--arms", ",".join(race["arms"]),
           "--rounds", str(ctx["rounds"]),
           "--out", os.path.join(ctx["out"], "raw", "algos", "rows-" + rows_tag(race["rows"])),
           "--work", os.path.join(ctx["out"], "work"),
           "--ours-python", shlex.quote(ctx["python"]),
           "--theirs-python", shlex.quote(ctx["python"]),
           "--ready-seconds", str(rsec), "--warmup-seconds", str(rsec),
           "--round-seconds", str(rsec)]
    for arm, py in sorted((ctx.get("arm_python") or {}).items()):
        if arm in race["arms"]:
            cmd += ["--arm-python", "%s=%s" % (arm, py)]
    if race["rows"]:
        cmd += ["--smoke-rows", str(int(race["rows"]))]
    n = len(race["arms"])
    ceiling = 600 + rsec * n * 2 + rsec * ctx["rounds"] * n + 900
    cmd, ceiling = _compile_warmup(cmd, ceiling, race["arms"], rsec)   # FAIRNESS FIX (2026-10-13 audit)
    return cmd, {}, ceiling


def algos_json_path(ctx, race):
    return os.path.join(ctx["out"], "raw", "algos", "rows-" + rows_tag(race["rows"]),
                        "%s-%s.json" % (race["lane"], race["dataset"]))


ALGOS_SKIPPED = "SKIPPED: not built yet"


def algos_skips(cells, r):
    """An `ours` arm whose class the installed wheel does not export reads
    SKIPPED, never an error (the algorithm lanes merge classes all day)."""
    arms = (r or {}).get("arms") or {}
    for c in cells:
        a = arms.get(c["arm"]) or {}
        if a.get("status") == "skipped":
            c["status"] = ALGOS_SKIPPED
            c["skip_reason"] = a.get("error")
    return cells


def neural_round_seconds(shape):
    return 600 if shape == "small" else 1800


def neural_cmd(ctx, race):
    """tools/bench_board_neural.py race for one neural lane."""
    rsec = round_seconds_for(ctx, race, neural_round_seconds(race.get("shape")))
    cmd = [ctx["python"], "-u", ctx["neural_driver"], "race",
           "--lane", race["lane"], "--shape", race.get("shape") or "full",
           "--arms", ",".join(race["arms"]),
           "--rounds", str(ctx["rounds"]),
           "--out", os.path.join(ctx["out"], "raw", "neural", "shape-" + (race.get("shape") or "full")),
           "--work", os.path.join(ctx["out"], "work"),
           "--ours-python", shlex.quote(ctx["python"]),
           "--theirs-python", shlex.quote(ctx["python"]),
           "--ready-seconds", str(rsec), "--warmup-seconds", str(rsec),
           "--round-seconds", str(rsec)]
    if ctx.get("reference_python") and race["lane"] in NEURAL_TORCH_REFERENCE_LANES:
        cmd += ["--reference-python", shlex.quote(ctx["reference_python"])]
    if race.get("dataset") == "higgs":
        cmd += ["--higgs", race_data_files(ctx, race)[0][1]]
    n = len(race["arms"])
    ceiling = 600 + rsec * n * 2 + rsec * ctx["rounds"] * n + 900
    cmd, ceiling = _compile_warmup(cmd, ceiling, race["arms"], rsec)
    return cmd, {}, ceiling


#: FAIRNESS FIX (2026-10-13 audit): a torch.compile arm compiles in its untimed warm-up round and
#: gets COMPILE_WARMUP_FACTOR x the round deadline for it (4 h on the full neural shape): with the
#: eager arms' deadline samba-train-step's compile arms timed out at 1800 s and the eager arm
#: silently became the opponent. The race records the warm-up as compile_warmup_ms. Results raced
#: before this change were wrong for this lane; apply extra scrutiny.
COMPILE_WARMUP_FACTOR = 8


def _compile_warmup(cmd, ceiling, arms, rsec):
    """(cmd + --compile-warmup-seconds, ceiling + the extra warm-up) when a compile arm races."""
    n_compile = sum(1 for a in arms if "-compile-" in a)
    if not n_compile:
        return cmd, ceiling
    csec = COMPILE_WARMUP_FACTOR * rsec
    return (cmd + ["--compile-warmup-seconds", str(csec)],
            ceiling + n_compile * max(0, csec - rsec))


def neural_json_path(ctx, race):
    return os.path.join(ctx["out"], "raw", "neural", "shape-" + (race.get("shape") or "full"),
                        "%s-%s.json" % (race["lane"], race["dataset"]))


def classical_json_path(ctx, race):
    return os.path.join(ctx["out"], "raw", "classical", "rows-" + rows_tag(race["rows"]),
                        "%s-%s.json" % (race["lane"], race["dataset"]))


def classical_measured_shape(r, lane=None):
    """Actual consumed rows, including declared slices of a staged block."""
    shapes = (r.get("block") or {}).get("arrays", {})
    first = shapes.get("X") or shapes.get("index") or {}
    dimensions = list(first.get("shape") or [])
    # FAIRNESS FIX (2026-10-13 audit): HDBSCAN consumes the declared prefix,
    # while its shared DBSCAN staging file can contain more rows. This reads
    # the recipe's slice, never a benchmark-size dispatch or inferred cap.
    if (lane or r.get("lane")) == "hdbscan":
        rows = ((r.get("block") or {}).get("hdbscan") or {}).get("rows")
        if not dimensions or type(rows) is not int or not 0 < rows <= dimensions[0]:
            return None
        dimensions[0] = rows
    # the neural racer names its shape itself (no classical block)
    return r.get("shape") or "x".join(str(s) for s in dimensions) or None


def classical_cells(ctx, race, r):
    cells = []
    rounds = ctx["rounds"]
    shape = classical_measured_shape(r, race.get("lane"))
    qual = r.get("quality") or {}
    spans = r.get("spans") or {}
    ours_span = (((r.get("arms") or {}).get("ours") or {}).get("span")
                 or spans.get("ours") or {})
    names = list(race["arms"]) + [a for a in (r.get("arms") or {}) if a not in race["arms"]]
    for arm in names:
        a = (r.get("arms") or {}).get(arm)
        mode = race["our_arms"].get(arm)
        cell = base_cell(ctx, race, arm, mode)
        if a is None:
            cell["status"] = "UNKNOWN(not in race json)"
            cells.append(cell)
            continue
        ms = a.get("ms") or []
        info = a.get("info") or {}
        refused = None if a.get("status") == "ok" else "%s: %s" % (
            a.get("status"), json.dumps(a.get("error"))[:200])
        q = {k: v for k, v in (qual.get(arm) or {}).items() if k != "reference"}
        # FAIRNESS FIX (2026-10-13 audit): a failed whole-race scorer was
        # previously discarded while extracting per-arm scores.
        if qual.get("error"):
            q["error"] = qual["error"]
        if qual.get("status") and qual["status"] != "ok":
            q["error"] = "quality computation incomplete: " + str(qual["status"])
        span = a.get("span") or spans.get(arm) or {}
        asym = []
        if arm_library(arm) != "mojolearn":
            if span.get("input_home") == "device" and ours_span.get("input_home") == "host":
                asym.append("upload_outside_its_clock")
            if span.get("pre_clock_fit") and not ours_span.get("pre_clock_fit"):
                asym.append("fit_before_its_clock")
        verdict = ("SPAN-ASYMMETRIC(%s)" % "+".join(asym)) if asym else "LIKE-FOR-LIKE-SPAN"
        cell.update(times_ms=ms, warmup_ms=a.get("warmup_ms"),
                    median_ms=float(statistics.median(ms)) if ms else None,
                    min_ms=min(ms) if ms else None, max_ms=max(ms) if ms else None,
                    rounds=len(ms), status=_status(ms, refused, rounds),
                    # the last round digest; a race whose rounds carry none (the neural training
                    # lanes) falls back to its saved-outputs digest (bench_board_neural.outputs_digest)
                    quality=q, hash=(a.get("digests") or [None])[-1] or a.get("outputs_digest"),
                    hash_stable=a.get("digest_stable"), shape=shape,
                    state_receipts=a.get("state_receipts", []), operations=a.get("operations", []),
                    iteration_receipts=a.get("iteration_receipts"), fitted_parameters=a.get("fitted_parameters"),
                    loop_mode=a.get("loop_mode"),
                    device=info.get("device", cell["device"]),
                    device_name=info.get("device_name") or info.get("cpu_model"),
                    library_version=info.get("version"),
                    comparability={"span": span, "span_asymmetry": asym},
                    verdict=verdict)
        # SMALL ROWS (2026-11-15): calls per scored run and the spread of every call (median_ms is their median)
        cell.update(_small_rows().cell_fields(a.get("scored_calls")))
        cell.update(host_fields(info, a.get("host_usage"), "fit"))
        # FAIRNESS FIX (2026-10-13 audit): an arm the driver marks `not_opponent` (a sibling of
        # a compile arm that timed out: bench_board_neural.mark_not_opponents) was recorded as
        # an ordinary opponent and silently became the fastest opponent. It is now a "context"
        # cell: shown, never an opponent, no ratio (add_ratios). Results raced before this
        # change were wrong for this lane; apply extra scrutiny.
        if a.get("compile_warmup_ms") is not None:
            # FAIRNESS FIX (2026-10-13 audit): torch.compile's warm-up (the compile), untimed,
            # recorded beside the timed median. Results raced before this change were wrong for
            # this lane; apply extra scrutiny.
            cell.update(compile_warmup_ms=a["compile_warmup_ms"],
                        warmup_deadline_s=a.get("warmup_deadline_s"))
        # COMPILE-IN-CLOCK (Andrew 2026-10-14): torch.compile counters around the scored calls
        # (tools/bench_board_compile_guard.py); flag_recompiles relabels a cell that compiled in its clock
        if a.get("recompiles_in_timed_run") is not None:
            cell["recompiles_in_timed_run"] = a["recompiles_in_timed_run"]
        if a.get("warmup_settle") is not None:
            cell["warmup_settle"] = a["warmup_settle"]
        if a.get("not_opponent") and arm_library(arm) != "mojolearn":
            cell.update(mode="context", not_opponent=a["not_opponent"],
                        verdict="NOT-AN-OPPONENT(%s)" % a["not_opponent"])
        cell.update(memory_fields(a.get("mem")))
        if a.get("call"):
            cell["call"] = a["call"]           # the driver's call line (attach_params refines it from BOARD-PARAMS)
        if mode:
            cell["mode_witness"] = info.get("numeric_mode_used")
            cell["installed_wheel"] = _from_wheel(info.get("module_path"), ctx)
            if info and info.get("numeric_mode_used") not in (None, mode):
                cell["status"] = "MODE-MISMATCH(requested %s, read back %s)" % (
                    mode, info.get("numeric_mode_used"))
        cells.append(cell)
    return strip_our_cpu_cells(cells)


# ---------------------------------------------------------------------------
# Cells and ratios
# ---------------------------------------------------------------------------

_NUMA_PLACE = []


def _numa_place():
    """tools/numa_place.py, loaded once per process."""
    if not _NUMA_PLACE:
        _NUMA_PLACE.append(_load_tool("numa_place"))
    return _NUMA_PLACE[0]


def host_fields(info, host_usage, phase):
    """Lane fx-harness (2026-11-18): what a cell records about the host under its scored calls.
    worker_numa   the NUMA node(s) the worker ran and allocated on, and the placement asked (tools/numa_place.py)
    host_usage    system time, user time, minor and major faults of the scored calls (per call and summed), and
                  host_stall: system time above half the wall (tools/paper_compare.py HOST-STALL, never a REGRESSION)
    harness_clock the revision of what the harness keeps inside this lane's clock, when a lane declares one
                  (tools/paper_compare.py HARNESS-CLOCK: a row whose baseline was timed under another revision is
                  shown and never counted as FASTER)
    Only the fields a worker recorded are written (older workers record none)."""
    out = {}
    info = info or {}
    if info.get("worker_numa") is not None:
        out["worker_numa"] = info["worker_numa"]
    if info.get("harness_clock"):
        out["harness_clock"] = info["harness_clock"]
    use = _numa_place().phase_summary(host_usage, phase) if host_usage else None
    if use is not None:
        out["host_usage"] = use
        out["host_stall"] = use["host_stall"]
    return out


def base_cell(ctx, race, arm, mode):
    lib = arm_library(arm)
    if _ours_runs_on_cpu(race["family"], race["lane"], arm):
        raise SystemExit("bench_board: refusing to record %s for %s: our CPU never races "
                         "(GPU-only board, Andrew Oct 2 2026)" % (arm, race["id"]))
    return {
        "family": race["family"], "lane": race["lane"], "dataset": race["dataset"],
        "rows": race["rows"], "rows_tag": rows_tag(race["rows"]),
        "neural_shape": race.get("shape"),
        "arm": arm, "library": lib,
        "mode": mode if lib == "mojolearn" else "opponent",
        "device": arm_device(arm, ctx["vendor"]),
        "settings": race_settings(ctx, race),
        "times_ms": [], "warmup_ms": None, "median_ms": None, "min_ms": None,
        "max_ms": None, "rounds": 0, "status": "UNKNOWN",
        "quality": {}, "hash": None, "hash_stable": None, "verdict": "UNKNOWN",
        "comparability": {},
        # peak memory over the timed rounds; the method is in `memory`
        "peak_host_mb": None, "peak_gpu_mb": None, "memory": {},
        **_pairs_with(race, arm, lib),
    }


def _pairs_with(race, arm, lib):
    """{"pairs_with": [opponent arm globs]} for an own cell of a paired race (smoke-fixes r13,
    tools/board_pairing.py), else {}. `ours-ab` is `ours` with one key changed, so it pairs as `ours`."""
    pairing = race.get("our_pairing") or {}
    if lib != "mojolearn" or not pairing:
        return {}
    globs = pairing.get("ours" if arm == "ours-ab" else arm)
    return {PAIR.PAIRS_FIELD: list(globs)} if globs is not None else {}


_SETTINGS_CACHE = {}


def race_settings(ctx, race):
    key = (race["family"], race["lane"], race.get("shape"), race.get("rows"),
           ctx["rounds"], ctx["vendor"], tuple(race.get("modes") or []))
    if key not in _SETTINGS_CACHE:
        s = {"seed": SEED, "rounds": ctx["rounds"], "warmup_rounds": 1,
             "interleaved": True, "rows_cap": race["rows"]}
        if race["family"] == "neural":
            s["driver"] = "tools/bench_board_neural.py"
            s["numeric_mode"] = (
                "fast (`ours`, the box's fast set)" if (race.get("our_arms") or {}).get("ours") == "fast" else
                "identical (`ours`); fast (`ours-fast`, the Apple FAST neural tier) on Apple"
                if "fast" in (race.get("modes") or []) else
                "identical (`ours`; the neural FAST tier is Apple only)")
            s["opponent_mode"] = ("torch at every fast setting it supports on this box, one arm "
                                  "each (eager/compile x fp32/tf32/bf16 autocast; "
                                  "tools/torch_lm_step_opponent.py COLUMNS); the arm name "
                                  "carries the setting")
            s["shape"] = race.get("shape")
            s["shape_dims"] = NEURAL.shape_text(race["lane"], race.get("shape") or "full")
            s.update(NEURAL.lane_settings(race["lane"]))
        elif race["family"] == "algos":
            s["driver"] = "tools/bench_board_algos.py"
            s["lane_config"] = ALGOS.lane_config(race["lane"])
        elif race["family"] == "classical2":
            s["driver"] = "tools/bench_board_more.py"
            s["block"] = MORE.block_of(race["lane"])
            s["lane_config"] = MORE.LANE_CONFIG[race["lane"]]
        elif race["family"] == "trees":
            s["driver"] = "bench/speed/forest_speed_arm.py"
            s["devices"] = tree_devices(ctx["vendor"], race["lane"])
            try:
                spec = _load_tool("speed_gbdt_arm")
                s["lane_config"] = spec.lane_config(race["lane"], "shipped")
            except Exception as exc:          # noqa: BLE001  (numpy absent here)
                s["lane_config"] = "tools/speed_gbdt_arm.py lane_config (%s)" % exc.__class__.__name__
        else:
            s["driver"] = "tools/classical_two_datasets.py"
            s["block"] = CLASSICAL_BLOCK[race["lane"]]
            s["shape_rule"] = ("the lane's own shape (kmeans/pca/ols 4,000,000 rows or the "
                               "Istella train split; knn 400,000 x 4,000 queries, k=64; kde "
                               "100,000 x 2,000; svc 10,000 + 10,000; dbscan 1,000,000)")
            if race["lane"] == "dbscan":
                s["dbscan_eps_min_samples"] = "eps=3, min_samples=2 (cuML benchmark DBSCAN)"
        # where this lane's values come from: an NVIDIA harness, or the board's own
        hid = ("algos/" + race["lane"]) if race["family"] == "algos" else race["lane"]
        src = HARNESS.harness_source(hid) if race["family"] != "neural" else None
        s["config"] = src or "the board's own settings (no NVIDIA harness entry)"
        if race["family"] != "neural":
            s["seed"] = _params_mod().seed_for(hid)     # 42 where cuML's benchmark sets it
        _SETTINGS_CACHE[key] = s
    return dict(_SETTINGS_CACHE[key])


def ours_of(cells, which):
    """Our GPU cell of one kind: 'identical' or 'fast'. A cell of ours on the
    CPU is never picked (Andrew, Oct 2 2026)."""
    if which not in ("identical", "fast"):
        raise ValueError("ours_of: %r: our CPU is never on a board" % (which,))
    for c in cells:
        if c["library"] != "mojolearn" or is_our_cpu_cell(c):
            continue
        if c["mode"] == which:
            return c
    return None


def add_ratios(cells, race=None):
    """ratio_ours_identical_over / ratio_ours_fast_over: our GPU median divided
    by this OPPONENT arm median, computed only when both sides completed every
    round. Our CPU is never in a ratio (Andrew, Oct 2 2026).
    Andrew 2026-10-10: every row names its exact hardware and version; never mix GPU models in a column.
    An opponent row whose hardware differs from ours (tools/board_hardware.py comparable) gets no ratio:
    `hardware_comparable` False, rendered NOT-COMPARABLE (different hardware).
    Andrew 2026-10-22: with `race` given, an opponent whose parameter pairing with ours is not MATCHED
    (board_pairing.params_state: unchecked legacy copy, or refused) gets no ratio; save_result and
    render_board apply the same rule to every race, so no board shows a ratio from an unmatched pair."""
    HW.mark(cells)
    # 2026-10-22: an opponent arm its lane refuses by name never stands as an opponent, whichever board or
    # store the cell came from (refused_lane_arm); its times are withdrawn before any ratio or best opponent
    for c in cells:
        if c.get("lane") and c.get("library") != "mojolearn":
            refuse_lane_arm_cells(c["lane"], [c], c.get("family"))
    # a "not-scored" cell is timed in full; quality is shown, never gated (Andrew, 2026-10-14)
    # a "recompiled-in-clock" cell too: shown with its ratio, flagged (Andrew, 2026-10-14)
    ok = [c for c in cells if c["status"] in TIMED_STATUSES and c["median_ms"]]
    # smoke-fixes r13: on a paired race (own cells carrying `pairs_with`, tools/board_pairing.py) each
    # opponent is divided into its own paired cell only; elsewhere the first own cell of the mode
    mine = {m: [c for c in ok if c["library"] == "mojolearn" and not is_our_cpu_cell(c) and c["mode"] == m]
            for m in ("identical", "fast")}
    done = {id(c) for c in ok}
    for c in cells:
        c["ratio_ours_identical_over"] = None
        c["ratio_ours_fast_over"] = None
        c.pop("ratio_ours_cpu_over", None)
        # Opponents only. FAST over IDENTICAL is the cost of identity, an
        # internal number that never reaches a board (ENGINEERING_RULES 0b-iii).
        if id(c) not in done or c["library"] == "mojolearn" or c.get("hardware_comparable") is False:
            continue
        # FAIRNESS FIX (2026-10-13 audit): a context cell (not_opponent: a sibling of a compile
        # arm that timed out) got a ratio like an opponent. It gets none now. Results raced
        # before this change were wrong for this lane; apply extra scrutiny.
        if c.get("mode") == "context":
            continue
        ours_id = PAIR.paired_ours(mine["identical"], c)
        ours_fast = PAIR.paired_ours(mine["fast"], c)
        if ours_id and c is not ours_id:
            c["ratio_ours_identical_over"] = ours_id["median_ms"] / c["median_ms"]
        if ours_fast and c is not ours_fast:
            c["ratio_ours_fast_over"] = ours_fast["median_ms"] / c["median_ms"]
        if (ours_id or ours_fast) and any(PAIR.PAIRS_FIELD in o for o in (ours_id, ours_fast) if o):
            c["ratio_ours_arm"] = {m: o["arm"] for m, o in (("identical", ours_id), ("fast", ours_fast)) if o}
        else:
            c.pop("ratio_ours_arm", None)
    if race is not None:
        PAIR.enforce_params(dict(race, cells=cells, infer_cells=[]))
    return cells


def enforce_pairs(result):
    """board_pairing.enforce_params over every race (and page-only extra race) of a board, in place."""
    for group in ("races", "extra_races"):
        for rr in (result.get(group) or {}).values():
            PAIR.enforce_params(rr)
    return result


def pair_report(result):
    """The release gate's pair check of a board (Andrew, 2026-10-22): every judged opponent pair (an opponent
    cell with a completed time on comparable hardware, the cells a ratio would be printed for) and its
    board_pairing.params_state. -> {"matched": n, "unchecked": [{race, arm, reason}], "refused": [...]}."""
    out = {"matched": 0, "unchecked": [], "refused": []}
    for group in ("races", "extra_races"):
        for rid, rr in sorted((result.get(group) or {}).items()):
            for kind in ("cells", "infer_cells"):
                for c in rr.get(kind) or []:
                    if (not PAIR.is_opponent(c) or c.get("status") not in TIMED_STATUSES or not c.get("median_ms")
                            or c.get("hardware_comparable") is False):
                        continue
                    state, why = PAIR.params_state(rr, c)
                    if state == PAIR.PAIR_MATCHED:
                        out["matched"] += 1
                        continue
                    row = {"race": rid, "arm": c.get("arm"), "reason": why}
                    if kind == "infer_cells":
                        row["batch"] = c.get("batch")
                    out[state].append(row)
    return out


HASH_MATCH_CHARS = 16   # box_job.sh / main_board_ingest keep the first 16 hex characters of an output digest


def _hash_key(h):
    h = str(h or "").strip().lower()
    return h[:HASH_MATCH_CHARS] if len(h) >= HASH_MATCH_CHARS and all(ch in "0123456789abcdef" for ch in h) else None


def stored_identity_quality(cells):
    """Our cell with no quality (empty, or a refusal such as "Own host reference failed") whose output hash
    equals a completed opponent cell's output hash gets quality {"identical_to": <arm>}: the outputs are the
    same bits, so the quality is proven without any reference (lane/board-quality-bf16, 2026-10-09; the
    embedding lane's stored torch hash equals ours). A string compare of the two stored digests, nothing
    recomputed. A cell with a numeric quality is left alone; the replaced refusal is kept in
    `quality_superseded`. Returns the cells."""
    opps = [c for c in cells if c.get("library") != "mojolearn" and c.get("status") == "ok" and _hash_key(c.get("hash"))]
    for c in cells:
        if c.get("library") != "mojolearn" or c.get("status") != "ok":
            continue
        q = c.get("quality") or {}
        if q and set(q) != {"error"}:
            continue
        mine = _hash_key(c.get("hash"))
        twin = next((o for o in opps if mine and _hash_key(o.get("hash")) == mine), None)
        if twin is None:
            continue
        if q:
            c["quality_superseded"] = q
        c["quality"] = {"identical_to": twin["arm"]}
        c["quality_source"] = ("output hash %s equals the stored %s output hash: the same bits"
                               % (mine, twin["arm"]))
    return cells


# The neural headline (Andrew 2026-10-09): what customers run is torch in bf16, so for a neural lane the
# headline ratio is ours IDENTICAL over torch's FASTEST bf16 arm (eager or compile); the fp32 twin (torch's
# fastest fp32 arm) stays beside it. The per-arm ratio columns are unchanged, and a race with no neural
# kind gets no headline, so release boards' classical columns keep their meaning.
NEURAL_ALGOS_KINDS = ("layer", "optim", "seqmodel", "cnnclf")
IDENTITY_TAX_NOTE = ("torch bf16 uses tensor cores; IDENTICAL does not (vendor matrix units are not bit-identical "
                     "across vendors): the gap is the identity tax")


def is_neural_race(rr):
    fam = rr.get("family")
    if fam == "neural":
        return True
    if fam != "algos":
        return False
    try:
        return ALGOS.LANES[rr.get("lane")]["kind"] in NEURAL_ALGOS_KINDS
    except (KeyError, TypeError):
        return False


def _torch_gpu_precision(arm):
    """'torch-eager-bf16' -> 'bf16', 'torch-compile-fp32' -> 'fp32'; None for CPU torch and other arms."""
    arm = str(arm or "")
    if not arm.startswith("torch-") or arm.startswith("torch-cpu"):
        return None
    tail = arm.rsplit("-", 1)[-1]
    return tail if tail in ("bf16", "fp32") and arm.split("-")[1] in ("eager", "compile") else None


def neural_headline(rr):
    """-> None for a race that is not neural, else {ours_ms, bf16: {arm, ms, ratio} | None, fp32: {...} | None,
    note}. Only completed cells with a median count; the fastest arm of each precision is the one with the
    lowest stored median."""
    if not is_neural_race(rr):
        return None
    cells = rr.get("cells") or []
    ok = [c for c in cells if c.get("status") == "ok" and c.get("median_ms")]
    ours = ours_of(ok, "identical")
    out = {"ours_ms": ours["median_ms"] if ours else None, "note": IDENTITY_TAX_NOTE}
    for prec in ("bf16", "fp32"):
        # Andrew 2026-10-10: every row names its exact hardware and version; never mix GPU models in a column.
        # 2026-10-22: only an arm whose parameter pairing is MATCHED can stand as the best opponent
        arms = [c for c in ok if c.get("library") != "mojolearn" and _torch_gpu_precision(c.get("arm")) == prec
                and c.get("hardware_comparable") is not False
                and PAIR.params_state(rr, c)[0] == PAIR.PAIR_MATCHED]
        best = min(arms, key=lambda c: c["median_ms"]) if arms else None
        out[prec] = None if best is None else {
            "arm": best["arm"], "ms": best["median_ms"],
            "ratio": (ours["median_ms"] / best["median_ms"]) if ours else None}
    return out


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# The opponent store: keys, lookup before a race, append after it
# ---------------------------------------------------------------------------

def _machine(box):
    return ((box.get("gpu") or {}).get("name") or (box.get("host") or {}).get("cpu_model")
            or (box.get("host") or {}).get("machine"))


def _device_text(box, arm, vendor, device_name=None):
    """'gpu (NVIDIA H100 80GB HBM3)' / 'cpu (Apple M3 Ultra)': the arm's device and
    the name its own worker reported (a CPU arm: the box's CPU model)."""
    dev = arm_device(arm, vendor)
    name = device_name if dev == "gpu" else (box.get("host") or {}).get("cpu_model")
    if dev == "gpu":
        name = HW.canonical_model(name) or name
    return "%s (%s)" % (dev, name) if name else None


_R2_TO_DATA = {v: k for k, v in R2_KEYS.items()}


def race_data_files(ctx, race):
    """[(name, path)] of the data files a race reads; [] for seeded data. In the smoke's synthetic mode: [] for a race
    on the verify fixture, and each file's synthetic stand-in (written on the box when the race's loader opens it)."""
    if fixture_race(race):
        return []
    if _synthetic_on():
        SI = _smoke_inputs()
        return [(n, os.path.join(SI.synthetic_dir(), SI._schema_of(p))) for n, p in _race_data_files(ctx, race)]
    return _race_data_files(ctx, race)


def _race_data_files(ctx, race):
    fam, lane, ds = race["family"], race["lane"], race["dataset"]
    if fam == "neural":
        # FAIRNESS FIX (2026-10-13 audit), repaired 2026-10-27: HIGGS fit
        # recipes read pinned data, not seeded synthetic inputs. Retain the
        # actual input hash and report missing data before parameter probes.
        if ds == "higgs":
            return [("higgs", os.environ.get("MOJOLEARN_BENCH_HIGGS") or
                     os.path.join(ctx["data_root"], DATA_FILES["higgs"]))]
        return []
    if fam == "algos":
        out = []
        for key in ALGOS.r2_keys(lane, ds):
            if key in _R2_TO_DATA:
                out.append((_R2_TO_DATA[key], os.path.join(ctx["data_root"], DATA_FILES[_R2_TO_DATA[key]])))
            else:
                out.append((key, ALGOS.corpus_path(key)))
        return out
    return [(k, os.path.join(ctx["data_root"], DATA_FILES[k])) for k in race_data_keys(race)
            if k in DATA_FILES]


def race_input_files(files):
    """{name: identity} of the files a race reads (race_data_files), for its measurement recipe: a dataset file's
    sha256 (None when it is missing: the recipe refuses before timing). In the smoke's synthetic mode a file is the
    seeded stand-in tools/smoke_inputs.py generates from its schema alone (_rng(rel)), written by the race's loader
    when it opens it; its identity is that schema. gate-soft-1 (2026-12-01): the synthetic files were hashed from
    disk, but the prep deletes them as soon as its blocks are written (main: shutil.rmtree of synthetic_dir before
    audit_plan), so every synthetic-file recipe had a None file, its batch exited 1 "measurement input identity is
    missing" and took its verify-fixture recipes with it (136 of 140 failures of the f2929bd12ddd AMD smoke)."""
    if _synthetic_on():
        SI = _smoke_inputs()
        return {name: "synthetic smoke input %s (tools/smoke_inputs.py)" % SI._schema_of(path) for name, path in files}
    return {name: sha256_file(path) if os.path.isfile(path) else None for name, path in files}


def race_data_sha(ctx, race, box):
    """sha256 of what the race reads (one hash over several files); the neural
    family's inputs come from the installed wheel's sources, so its wheel; a
    seeded synthetic set is named as such. None when a file is missing."""
    if race["family"] == "neural" and race.get("dataset") != "higgs":
        w = ((box.get("mojolearn") or {}).get("wheel") or {}).get("sha256")
        v = (box.get("mojolearn") or {}).get("version")
        if w or v:
            return "mojolearn-sources:%s" % (w or v)
        # A source tree on PYTHONPATH (lq, six_lane_grid_bb) has no dist-info:
        # name the tree's commit instead, a dirty tree as <sha>+dirty.
        c = (box.get("repo") or {}).get("commit") or ctx.get("commit") or repo_commit()
        if c and c != "unknown":
            return "mojolearn-sources:git %s" % (c[:-len("-dirty")] + "+dirty" if c.endswith("-dirty") else c)
        return None
    files = race_data_files(ctx, race)
    if not files and fixture_race(race):
        return "identity fixture %s (tools/smoke_inputs.py; the old tools/identity_break.py rule, at 838ad63a2e)" % (
            _smoke_inputs().FIXTURE)
    if files and _synthetic_on():
        return "synthetic smoke inputs (tools/smoke_inputs.py: %s)" % ", ".join(
            _smoke_inputs()._schema_of(p) for _, p in files)
    if not files:
        return "synthetic (seed %d)" % SEED
    cache = ctx.setdefault("data_sha", {})
    shas = []
    for name, path in files:
        if name not in cache:
            cache[name] = sha256_file(path) if path and os.path.isfile(path) else None
        if cache[name] is None:
            return None
        shas.append(cache[name])
    return shas[0] if len(shas) == 1 else STORE.sha256_json(shas)


def opponent_key(box, race, arm, settings, data_sha, rounds, params=None, version=None,
                 device_name=None):
    """The store key of one opponent arm. `params` is its canonical read-back
    (BOARD-PARAMS), `version` and `device_name` what its own worker reported."""
    vendor = (box.get("gpu") or {}).get("vendor")
    return {"box": (box.get("host") or {}).get("hostname"), "machine": HW.canonical_model(_machine(box)) or _machine(box),
            "vendor": vendor, "device": _device_text(box, arm, vendor, device_name),
            "os": (box.get("os") or {}).get("platform"),
            "library": arm_library(arm), "library_version": version,
            "family": race["family"], "lane": race["lane"], "dataset": race["dataset"],
            "rows": race.get("rows"), "neural_shape": race.get("shape"), "arm": arm,
            "params_sha256": STORE.sha256_json(params) if params is not None else None,
            "settings_sha256": STORE.sha256_json(settings) if settings else None,
            "data_sha256": data_sha, "rounds": rounds}


_PARAMS_ONLY_CMD = {"classical": "classical_cmd", "classical2": "more_cmd", "algos": "algos_cmd",
                    "neural": "neural_cmd"}


def probe_run(cmd, env, log, ceiling, nice=0):
    """Run one --params-only driver command: (returncode, process record). The board's own path is a
    subprocess (run_logged). Inside the campaign smoke's worker process (tools/smoke_worker.py, everything
    already loaded) the same driver's main(argv) runs as a function call under the same environment, its output
    into the same log; a driver needing another interpreter or loader environment still gets a subprocess."""
    if _in_smoke_worker():
        SI = _smoke_inproc()
        if SI.can_run_here(cmd, env):
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, "a") as fh:
                fh.write("\n=== %s in-process %s\n" % (now_utc(), " ".join(shlex.quote(c) for c in cmd)))
            return SI.run_driver(cmd, env, log, cwd=REPO)
        rc = run_logged(cmd, env, log, ceiling, nice=nice)
        return rc, {"process": "subprocess (another interpreter or loader environment)"}
    return run_logged(cmd, env, log, ceiling, nice=nice), {"process": "subprocess"}


def params_probe(ctx, race, arms, scorer=None):
    """Construct `arms` (no fit, no timed round) through the race's own driver
    (--params-only) and read back what each got: {arm: {"params": canonical
    read-back, "version", "device_name"}}. An arm that did not construct is
    absent (it then runs normally)."""
    probe_dir = os.path.join(ctx["out"], "raw", "params-only", race["id"].replace("/", "."))
    os.makedirs(probe_dir, exist_ok=True)
    sub = dict(race, arms=list(arms), opponents=list(arms))
    log = os.path.join(probe_dir, "probe.log")
    out = {}
    if race["family"] == "trees":
        # board-smoke-3 (2026-11-16): the trees driver's --arms names opponents only; own arm names
        # there were refused "not built here" (ours-catboost-gpu), and every own arm was built. Own arms
        # go to --own-arms (tree_cmd), the rest to --arms.
        own = race.get("our_arms") or {}
        sub = dict(sub, our_arms={a: m for a, m in own.items() if a in arms or a == "ours-ab"},
                   opponents=[a for a in arms if a not in own])
        cmd, extra = tree_cmd(ctx, sub)
        extra = dict(extra, **loop_env(ctx, race), **ours_mode_env(race))     # A/B LOOP MODE: the probe reads back the capped params too
        cmd = cmd + ["--params-only"]
        rc, process = probe_run(cmd, child_env(ctx, extra), log, ctx["race_deadline_s"] + 900, nice=ctx["nice"])
        try:
            with open(log, errors="replace") as fh:
                text = fh.read()
        except OSError:
            return {}
        reps = _params_mod().parse_lines(text)
        rep = reps[-1] if reps else {}
        libs = {}
        for line in text.splitlines():
            if line.startswith("FSPEED-LIBRARY {"):
                try:
                    d = json.loads(line[len("FSPEED-LIBRARY "):])
                    libs[d.get("arm")] = d
                except ValueError:
                    pass
        for arm in arms:
            a = (rep.get("arms") or {}).get(arm)
            if a is None or arm not in libs:
                continue
            out[arm] = {"probe_rc": rc, "params": a.get("params"), "version": libs[arm].get("version"),
                        "record": a, "exceptions": rep.get("exceptions", []),
                        "hardware": libs[arm].get("hardware_receipt"),
                        "environment": libs[arm].get("runtime_environment"),
                        "device_name": libs[arm].get("device_name"), "probe_process": process}
        if rc:
            # measure-smoke-trees-1 (2026-11-30): a driver that exits non-zero before its read-back (the
            # ParamsRefused traceback of gbdt-depthwise/-symmetric/-lossguide in nvc-measure-smoke-r11-...-1cbce2)
            # left its arms absent, and the smoke said only "no parameter records; missing parameter/version
            # probe: ours". Each arm without a read-back now carries the rc and the driver's last line, so the
            # preflight reports "parameter probe failed (rc N): <arm>: <cause>" (a FAILED recipe, as before).
            last = probe_last_error(text)
            for arm in arms:
                if arm not in out:
                    out[arm] = {"probe_rc": rc, "probe_error": last, "probe_process": process}
        return out
    cmd, extra, ceiling = globals()[_PARAMS_ONLY_CMD[race["family"]]](ctx, sub)
    extra = dict(extra, **loop_env(ctx, race), **ours_mode_env(race))         # A/B LOOP MODE: the probe reads back the capped params too
    cmd = list(cmd)
    cmd[cmd.index("--out") + 1] = probe_dir
    cmd.append("--params-only")
    if scorer is not None:
        cmd.append("--scorer-preflight")
    for f in os.listdir(probe_dir):
        if f.endswith(".params.json"):
            os.remove(os.path.join(probe_dir, f))
    rc, process = probe_run(cmd, child_env(ctx, extra), log, ceiling, nice=ctx["nice"])
    found = [f for f in os.listdir(probe_dir) if f.endswith(".params.json")]
    if not found:
        return {}
    r = load_result(os.path.join(probe_dir, found[0])) or {}
    if scorer is not None and r.get("scorer_preflight") is not None:
        scorer["receipt"] = r["scorer_preflight"]
    rep = r.get("params_check") or {}
    for arm in arms:
        a = (r.get("arms") or {}).get(arm) or {}
        p = (rep.get("arms") or {}).get(arm)
        if arm in r.get("startup_failures", {}):
            out[arm] = {"startup_failure": r["startup_failures"][arm], "probe_rc": rc}
            continue
        if a.get("status") not in (None, "ok", "params_only") or p is None:
            continue
        info = a.get("info") or {}
        out[arm] = {"probe_rc": rc, "params": p.get("params"), "version": info.get("version"),
                    "record": p, "exceptions": rep.get("exceptions", []),
                    "hardware": info.get("hardware_receipt"),
                    "environment": info.get("runtime_environment"),
                    "device_name": info.get("device_name"),
                    # where the record was taken: the driver call's process and, in the smoke worker, the
                    # environment the arm was constructed under (tools/smoke_inproc.py)
                    "probe_process": dict(process, arm=info.get("probe_process")) if info.get("probe_process")
                    else process}
    return out


def probe_last_error(text):
    """The last non-empty line of the last probe run in a probe log (the exception line of a traceback), at most 400
    characters; None when the run printed nothing."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if re.match(r"=== \d{4}-\d\d-\d\dT", line)]
    tail = [line.strip() for line in lines[starts[-1] + 1 if starts else 0:] if line.strip()]
    return tail[-1][:400] if tail else None


#: A driver's refusal line for one arm in a probe log: FSPEED-REFUSED (trees), ALGOS-REFUSED (algos), ...
_PROBE_REFUSAL = re.compile(r"^([A-Z0-9]+-REFUSED)\b.*?\barm=(\S+)\s+(.*)$")


def probe_refusals(log_path, arms):
    """{arm: first refusal text} the race's driver printed for `arms` in its probe log. SMOKE-NOT-RUN FIX
    (2026-11-13, candidate 4c2340386abc): the preflight said only "missing parameter/version probe: ours" and the
    smoke "arm=- not run" for ten rows whose probe log named the cause ("neural fixtures missing", "No module named
    'catboost'"); the cause now travels with the problem. A generic "not built here" follow-up never replaces an
    earlier specific line."""
    out = {}
    try:
        with open(log_path, errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return out
    starts = [i for i, line in enumerate(lines) if re.match(r"=== \d{4}-\d\d-\d\dT", line)]
    for line in lines[starts[-1] if starts else 0:]:     # the last probe run only (the log is appended to)
        m = _PROBE_REFUSAL.match(line)
        if not m or m.group(2) not in arms:
            continue
        text = m.group(3).strip()
        if m.group(2) in out and "not built here" in text:
            continue
        if m.group(2) not in out or "not built here" in out[m.group(2)]:
            out[m.group(2)] = text[:400]
    return out


def real_implementation(record):
    """Whether an opponent arm's parameter record names the real library class it constructed: a module
    that is not the harness itself (__main__, bench_*, tools.*). A wrapper defined in the harness is
    not the library, so its read-back cannot show what the library ran (preflight_check refuses it).
    refused-param-mappings (2026-10-15): split out of preflight_check so the replayed 0.8.45 smoke
    read-backs (tools/test_refused_param_mappings.py) are checked by the same rule."""
    impl = (record or {}).get("implementation") or {}
    module = impl.get("module") or ""
    return bool(module) and module != "__main__" and not module.startswith(("bench_", "tools."))


def preflight_check(ctx, race, arms):
    """Construct both arms and audit the complete parameter union before timing."""
    scorer = {} if ctx.get("scorer_preflight") else None
    # preflight-smoke (2026-10-14): an arm the driver refuses by name before any worker starts (the Mamba
    # lanes' torch-* arms are pure-PyTorch references, bench_board_neural.REFERENCE_TWIN_LANES) is never
    # constructed or timed. It is recorded as excluded with that reason instead of failing the whole race as
    # a "missing parameter/version probe"; ours and the real opponents (mamba-ssm-*) are still probed.
    excluded = {a: NEURAL.REFERENCE_TWIN_LANES[race["lane"]] for a in arms
                if race["family"] == "neural" and race["lane"] in NEURAL.REFERENCE_TWIN_LANES
                and a.startswith("torch-")}
    arms = [a for a in arms if a not in excluded]
    probes = params_probe(ctx, race, arms) if scorer is None else params_probe(ctx, race, arms, scorer=scorer)
    # smoke-fixes (2026-10-14; trees/gbdt-lossguide/taxi: "missing parameter/version probe: lightgbm-cuda",
    # "missing worker GPU/driver/OS evidence: lightgbm-cuda", "missing real library implementation read-back:
    # lightgbm-cuda"): the trees driver refuses every LightGBM arm by name before constructing it
    # (tools/speed_gbdt_arm.py lightgbm_arms: MIN-CHILD, ROW-SAMPLING, CATEGORICAL-ALGORITHM;
    # lightgbm_rank_arms: DIFFERENT-ALGORITHM), so it has no read-back and is never timed. An arm the probe
    # did not build is excluded with its reason ONLY when PLANNED_REFUSALS names it for this vendor and race
    # (the same table the smoke verdict accepts a named REFUSED cell from); an arm the probe did build is
    # checked like any other, and an unplanned missing probe still refuses the race.
    planned = {a: _planned_refusal(ctx.get("vendor") or "", smoke_key(race), a) for a in arms if a not in probes}
    planned = {a: "refused by name by its driver before construction (PLANNED_REFUSALS): " + why
               for a, why in planned.items() if why}
    excluded.update(planned)
    arms = [a for a in arms if a not in planned]
    missing = [a for a in arms if a not in probes or not probes[a].get("version")]
    records = {a: dict(p["record"], __record__=True) for a, p in probes.items() if p.get("record")}
    lane = ("algos/" if race["family"] == "algos" else "") + race["lane"]
    P = _params_mod()
    try:
        # Only the source-reviewed central exceptions apply. A probe cannot
        # grant itself an exception by emitting a reason string.
        report = P.check(lane, records, family=race["family"], pairing=race.get("our_pairing"))
    except P.ParamsRefused as exc:
        report = dict(verdict="REFUSED", arms=records, problems=[str(exc)], exceptions=[])
    report["problems"].extend("missing parameter/version probe: " + a for a in missing)
    # the probe log is read only for a missing arm (the causes it names are for those); a race with every probe
    # present reads no file (fb12, 2026-11-17: the call read it on every race and needed ctx/race keys it never used)
    refused = probe_refusals(os.path.join(ctx["out"], "raw", "params-only", race["id"].replace("/", "."),
                                          "probe.log"), missing) if missing else {}
    report["problems"].extend("probe refused %s: %s" % kv for kv in sorted(refused.items()))
    # Failed probes still retain their settings for diagnosis; partial output
    # from a failed process can never admit a timed race.
    report["problems"].extend("parameter probe failed (rc %s): %s%s" % (
        p["probe_rc"], a, (": " + p["probe_error"]) if p.get("probe_error") else "")
        for a, p in probes.items() if p.get("probe_rc"))
    report["startup_failures"] = {a: p["startup_failure"] for a, p in probes.items()
                                  if p.get("startup_failure")}
    report["problems"].extend("worker startup failed: " + a for a in report["startup_failures"])
    hardware = None
    for arm in arms:
        if arm_device(arm, ctx.get("vendor")) == "gpu":
            actual = (probes.get(arm) or {}).get("hardware") or {}
            if actual.get("status") != "verified":
                report["problems"].append("missing worker GPU/driver/OS evidence: " + arm)
            elif hardware is not None and actual != hardware:
                report["problems"].append("different physical GPU, driver or OS: " + arm)
            else:
                hardware = actual
        if arm in race.get("our_arms", {}):
            continue
        if not real_implementation(records.get(arm)):
            report["problems"].append("missing real library implementation read-back: " + arm)
        exclusions = _load_tool("race_fairness").exclusions(dict(lane=race["lane"], cells=[
            dict(arm=arm, mode="opponent", params=records.get(arm),
                 hardware=((probes.get(arm) or {}).get("hardware") or {}).get("host", ""))]))
        if arm in exclusions:
            report["problems"].append(arm + ": " + exclusions[arm])
    report["probe_workers"] = {a: {k: p.get(k) for k in ("version", "device_name", "hardware", "environment",
                                                          "probe_process")}
                               for a, p in probes.items()}
    if excluded:
        report["excluded_arms"] = excluded
    if scorer is not None:
        # --preflight-scorer (preflight smoke, 2026-10-14): the same scorer preflight the timed race runs
        # first. A refusal there refuses the race here, so it is found before any GPU time is spent.
        receipt = scorer.get("receipt")
        if race["family"] == "trees":
            receipt = dict(status="not-checked", reason="the trees driver scores inside its timed run; "
                                                        "it has no separate scorer preflight")
        elif receipt is None:
            report["problems"].append("missing scorer preflight receipt (the probe wrote none)")
        elif receipt.get("status") == "refused":
            report["problems"].append(str(receipt.get("reason") or "quality scorer unavailable"))
        report["scorer_preflight"] = receipt
    if report["problems"]:
        report["verdict"] = "REFUSED"
    return report


def preflight_disposition(race, audit):
    """Separate a comparison refusal from an own-arm startup failure."""
    if audit.get("startup_failures") or any(str(p).startswith("parameter probe failed (rc ")
                                            for p in audit.get("problems", [])):
        return "FAILED"
    own = set(race.get("our_arms") or {})
    prefixes = ("missing parameter/version probe: ", "parameter probe failed (rc ")
    if any(str(p).startswith(prefixes) and str(p).rsplit(": ", 1)[-1] in own
           for p in audit.get("problems", [])):
        return "FAILED"
    verdict = audit.get("verdict")
    return verdict if verdict in ("MATCHED", "REFUSED") else "FAILED"


def select_after_preflight(races, report):
    """Only matched recipes may time; keep refused/failed recipes in the report."""
    admitted, skipped, failed = [], {}, {}
    for race in races:
        entry = report.get("races", {}).get(race["id"], {})
        audit = entry.get("audit") or {}
        status = preflight_disposition(race, audit)
        if status == "MATCHED":
            admitted.append(race)
        else:
            record = dict(status=status, problems=list(audit.get("problems") or
                          ["missing or incomplete preflight verdict"]), recipe=entry.get("recipe"))
            (skipped if status == "REFUSED" else failed)[race["id"]] = record
    return admitted, skipped, failed


def audit_plan(ctx, races):
    """Audit the entire selection, without entering any timed driver."""
    E = _load_tool("bench_board_evidence")
    report = dict(schema="mojolearn.plan-preflight.v1", races={}, verdict="MATCHED",
                  status="running", expected=len(races), completed=0)
    checkpoint = os.path.join(ctx["out"], "evidence", "preflight.json")
    E.write(checkpoint, report)
    for race in races:
        unsupported = unsupported_our_arms(race, ctx)
        arms = [a for a in race["arms"] if a not in unsupported]
        # FAIRNESS FIX (2026-10-13 audit): the own-only default used to
        # construct every missing opponent during the plan audit, even though
        # run_race would skip it. Audit the arms actually scheduled or reused;
        # an unselected library must not block our measurements.
        if not (ctx.get("with_opponents") or ctx.get("retime") or ctx.get("opponents_only")):
            retained = stored_opponents(ctx, race)
            arms = [a for a in arms if a in race.get("our_arms", {}) or a in retained]
        files = race_data_files(ctx, race)
        data = dict(name=race["dataset"], rows_requested=race.get("rows"),
                    identity=race_data_sha(ctx, race, ctx["box"]),
                    files=race_input_files(files),
                    # the same record run_race writes, so the race can keep this recipe (ONE PROBE PER RACE below)
                    generator="retained source and recorded seed" if not files else None)
        directory, recipe = E.begin(ctx, race, race_settings(ctx, race), data)
        sub = dict(ctx, measurement_receipts=str(directory / "workers"))
        has_ours = any(a in arms for a in race.get("our_arms", {}))
        # smoke-fixes (2026-10-14; neural/gemm-bf16 Apple fast: "no supported own arm"): the verdict was
        # already UNSUPPORTED, but its problem line did not say why; it now names each own arm's capability
        # reason (including the installed native BF16 capability, not a shape rule).
        entry = (preflight_check(sub, race, arms) if arms and (has_ours or ctx.get("opponents_only")) else
                 dict(verdict="UNSUPPORTED", problems=["no supported own arm (%s); no opponent-only timing" % (
                     "; ".join("%s: %s" % kv for kv in sorted(unsupported.items())) or "no own arm planned")],
                      unsupported_arms=unsupported))
        if race.get("capability_probes"):
            entry["capability_probes"] = race["capability_probes"]
        E.write(directory / "preflight.json", entry)
        report["races"][race["id"]] = dict(recipe=recipe, audit=entry)
        # ONE PROBE PER RACE (lane ab-harness-speed, 2026-11-24): run_race of this same process used to begin a second
        # evidence directory, hash the data files again and run the --params-only probe again for the arms just
        # audited (2-6 s a race: 566 s of the 6913 s tg-board of nvc-ab-20261124T095727Z-92fd9f). It now takes this
        # audit's directory, recipe and entry when it probes the same arms; any other arm set probes as before.
        ctx.setdefault("audited_races", {})[race["id"]] = dict(
            directory=directory, recipe=recipe, entry=entry, arms=sorted(arms), data=data)
        if entry["verdict"] == "REFUSED":
            report["verdict"] = "REFUSED"
        report["completed"] = len(report["races"])
        # Retain partial coverage under a deadman; a killed full-plan audit
        # must not look like an empty or completed campaign.
        E.write(checkpoint, report)
    report["status"] = "complete"
    report["source"] = E.public_ref(ctx["measurement_source"]) if races else None
    E.write(os.path.join(ctx["out"], "evidence", "preflight.json"), report)
    # evidence/preflight.json and the raw/params-only logs are the record, no archive of them (AGENTS.md "What a run
    # keeps")
    report["artifacts"] = dict(E.NOT_ARCHIVED)
    return report


def successful_opponent_cell(cell):
    """Admission for missing-only runs: finite scores, warmup, no quality error."""
    def finite(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
    def quality_ok(v):
        if isinstance(v, dict):
            return "error" not in v and v.get("finite") is not False and all(quality_ok(x) for x in v.values())
        if isinstance(v, list):
            return all(quality_ok(x) for x in v)
        return not isinstance(v, (int, float)) or math.isfinite(v)
    times = cell.get("times_ms") or []
    return (cell.get("status") == "ok" and cell.get("rounds") == len(times)
            and len(times) >= 1 and all(finite(t) for t in times) and finite(cell.get("median_ms"))
            and finite(cell.get("warmup_ms")) and quality_ok(cell.get("quality")))


def successful_opponent_inference(race, arms, cells):
    sub = dict(race, arms=list(arms))
    expected = set(INFER.plan_cells(sub))
    if race["family"] == "algos" and ALGOS.has_infer(race["lane"]):
        expected = {(a, "Xq") for a in arms}
    by_key = {(c.get("arm"), c.get("batch")): c for c in cells}
    return all(k in by_key and successful_opponent_cell(by_key[k]) for k in expected)


def evidenced_opponent(cell):
    """Reuse only successful timings with complete, retained measurement evidence."""
    m = cell.get("measurement") or {}
    return (cell.get("status") == "ok" and m.get("completeness") == "complete"
            and not m.get("missing")
            and all((m.get(k) or {}).get("status") == "verified" and
                    (m.get(k) or {}).get("sha256") and (m.get(k) or {}).get("r2_key")
                    for k in ("source", "artifacts")))


def stored_opponents(ctx, race):
    """{arm: stored record} for the race's opponents the store holds under the
    same key, read-back included: a candidate (the fields known before
    construction match) is constructed through its driver and reused only when
    its read-back, library version and device equal the stored ones. None with
    --retime-opponents or without a store."""
    if not ctx.get("store_path") or ctx.get("retime") or not ctx.get("box"):
        return {}
    store = STORE.load(ctx["store_path"])
    if not store:
        return {}
    settings = race_settings(ctx, race)
    dsha = race_data_sha(ctx, race, ctx["box"])
    cands = [a for a in race.get("opponents") or []
             if STORE.candidates(store, opponent_key(ctx["box"], race, a, settings, dsha,
                                                     ctx["rounds"]))]
    if not cands:
        return {}
    probe = params_probe(ctx, race, cands)
    out = {}
    for arm in cands:
        pr = probe.get(arm)
        if pr is None or pr.get("probe_rc") or pr.get("startup_failure"):
            continue
        key = opponent_key(ctx["box"], race, arm, settings, dsha, ctx["rounds"],
                           params=pr.get("params"), version=pr.get("version"),
                           device_name=pr.get("device_name"))
        hit = STORE.lookup(store, key)
        if hit is not None:
            cell = hit.get("cell") or {}
            measurement = cell.get("measurement") or {}
            if not evidenced_opponent(cell):
                continue
            if (race.get("family") == "algos"
                    and race.get("lane") in ("rnn-clf", "gru-clf", "lstm-clf")
                    and arm.startswith("torch-")):
                # FAIRNESS FIX (2026-10-13 audit), repaired 2026-10-27:
                # older recurrent opponents discarded probabilities, leaving
                # accuracy but no log loss. Reuse complete quality evidence;
                # select only these incomplete opponents for a fresh run.
                # This checks metric presence, never how good the score is.
                quality_cells = [cell, *(hit.get("infer_cells") or [])]
                losses = [(c.get("quality") or {}).get("logloss") for c in quality_cells]
                if any(not isinstance(v, (int, float)) or isinstance(v, bool)
                       or not math.isfinite(v) for v in losses):
                    continue
            if (race.get("family") == "classical" and measurement
                    and (measurement.get("retained_outputs") or {}).get("status") != "verified"):
                continue  # hashes/logs alone did not retain classical outputs
            if ctx.get("retime_cpu_opponents") and cell.get("device") == "cpu" and hit.get("commit") != ctx["commit"]:
                continue
            if ctx.get("opponents_only") and (not successful_opponent_cell(cell)):
                continue
            if ctx.get("opponents_only") and ctx.get("infer") and not successful_opponent_inference(race, [arm], hit.get("infer_cells") or []):
                continue
            out[arm] = hit
    return out


def store_opponents(ctx, race, rec):
    """Append every opponent cell measured in this race to the store, keyed by
    the race's own read-back and each arm's reported version and device;
    returns how many were stored."""
    if not ctx.get("store_path") or not ctx.get("box"):
        return 0
    settings = race_settings(ctx, race)
    dsha = race_data_sha(ctx, race, ctx["box"])
    params = ((rec.get("params") or {}).get("arms") or {})
    n = 0
    for c in rec.get("cells") or []:
        if c.get("library") == "mojolearn" or c.get("stored"):
            continue
        key = opponent_key(ctx["box"], race, c["arm"], settings, dsha, ctx["rounds"],
                           params=(params.get(c["arm"]) or {}).get("params"),
                           version=c.get("library_version"), device_name=c.get("device_name"))
        if STORE.missing(key):
            c["store"] = "not stored (key fields missing: %s)" % ", ".join(STORE.missing(key))
            continue
        infer = [ic for ic in rec.get("infer_cells") or [] if ic.get("arm") == c["arm"]]
        STORE.append(ctx["store_path"], STORE.record(
            key, c, measured_at=rec.get("finished"), commit=ctx.get("commit"),
            params=params.get(c["arm"]), infer_cells=infer))
        n += 1
    return n


def _manifest_pins():
    """{R2 key: (bytes, sha256)} from bench/results/dataset_store/manifest.tsv."""
    pins = {}
    try:
        with open(os.path.join(REPO, "bench", "results", "dataset_store", "manifest.tsv")) as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) >= 3 and f[1].isdigit():
                    pins[f[0]] = (int(f[1]), f[2])
    except OSError:
        pass
    return pins


def _venv_version(python, library, started):
    """(version, why) of `library` in the board's recorded venv, read from its
    dist-info, and only when that dist-info was last written before the board
    started (the venv then still holds what the board imported)."""
    import glob
    import importlib.metadata as md
    if not python:
        return None, "no recorded venv"
    venv = os.path.dirname(os.path.dirname(python))
    sites = glob.glob(os.path.join(venv, "lib", "python*", "site-packages"))
    if not sites:
        return None, "the recorded venv %s is not on this box" % venv
    name = PROBE.IMPORT_NAME.get(library, library)
    try:
        started_ts = datetime.datetime.strptime(started, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=datetime.timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None, "the board's start time is unknown"
    for site in sites:
        for dist in md.distributions(path=[site]):
            dname = (dist.metadata.get("Name") or "").lower()
            top = (dist.read_text("top_level.txt") or "").split()
            if dname != library.lower() and not dname.startswith(library.lower() + "-") \
                    and name not in top:
                continue
            info = getattr(dist, "_path", None)
            mtime = os.path.getmtime(str(info)) if info is not None else None
            if mtime is None:
                return None, "the dist-info of %s has no time" % dname
            if mtime >= started_ts:
                return None, "%s changed in the venv after the board started" % dname
            return dist.version, None
    return None, "%s is not in the recorded venv" % library


def backfill_store(board_json, store_path):
    """Import the opponent cells of an existing board.json into the store, the
    key and provenance from the board's box, config and each cell's settings,
    read-back and reported version. Returns (imported, {reason: skipped})."""
    res = load_result(board_json)
    if res is None:
        raise SystemExit("bench_board: cannot read %s" % board_json)
    box = res.get("box") or {}
    cfg = res.get("config") or {}
    data = cfg.get("data") or {}
    shas = dict(cfg.get("data_sha256") or {})
    for name, d in data.items():         # a pinned file whose size matched its pin
        if name not in shas and d.get("size_ok") and d.get("pinned_sha256"):
            shas[name] = d["pinned_sha256"]
    pins = _manifest_pins()
    ctx = {"data_root": cfg.get("data_root") or "", "data_sha": shas}
    started = res.get("created")
    python = (box.get("python") or {}).get("executable")
    imported, skipped = 0, {}

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for rid, rr in sorted((res.get("races") or {}).items()):
        race = {"family": rr.get("family"), "lane": rr.get("lane"), "dataset": rr.get("dataset"),
                "rows": rr.get("rows"), "shape": rr.get("shape")}
        if not race["family"]:
            continue
        dsha, why_data = None, None
        try:
            files = race_data_files(ctx, race)
        except Exception as exc:        # noqa: BLE001
            files, why_data = None, "the race's data files cannot be named (%s)" % exc
        if files is not None:
            for name, path in files:
                if name in shas:
                    continue
                pin = pins.get(name)      # a corpus key: its pin, when the staged file matches
                if pin and path and os.path.isfile(path) and os.path.getsize(path) == pin[0]:
                    shas[name] = pin[1]
            missing = [n for n, _ in files if n not in shas]
            if missing:
                why_data = "no sha256 for %s (not recorded, and no pinned file of the pinned size here)" \
                    % ", ".join(missing)
            else:
                dsha = race_data_sha(ctx, race, box)
        params = ((rr.get("params") or {}).get("arms") or {})
        for c in rr.get("cells") or []:
            if c.get("library") == "mojolearn" or c.get("stored"):
                continue
            if why_data:
                skip(why_data)
                continue
            version = c.get("library_version")
            if not version:
                version, why = _venv_version(python, c.get("library"), started)
                if not version:
                    skip("library version: " + why)
                    continue
            key = opponent_key(box, race, c.get("arm"), c.get("settings"), dsha,
                               (c.get("settings") or {}).get("rounds") or cfg.get("rounds"),
                               params=(params.get(c.get("arm")) or {}).get("params"),
                               version=version, device_name=c.get("device_name"))
            miss = STORE.missing(key)
            if miss:
                skip("key fields missing: " + ", ".join(miss))
                continue
            infer = [ic for ic in rr.get("infer_cells") or [] if ic.get("arm") == c.get("arm")]
            STORE.append(store_path, STORE.record(
                key, c, measured_at=rr.get("finished"), commit=(box.get("repo") or {}).get("commit"),
                params=params.get(c.get("arm")), infer_cells=infer))
            imported += 1
    return imported, skipped


def backfill_evidenced_store(board_json, store_path):
    """Recover GPU candidates from per-cell receipts on an aggregated board.

    Aggregated boards lack a single host/OS/data receipt. Never substitute the
    aggregate's synthetic box for the actual worker and input evidence.
    """
    board = load_result(board_json) or {}
    imported = 0
    for rr in board.get("races", {}).values():
        for cell in rr.get("cells", []):
            if cell.get("library") == "mojolearn" or not evidenced_opponent(cell):
                continue
            m = cell["measurement"]
            hw, data, params = m.get("hardware") or {}, m.get("dataset") or {}, m.get("parameters") or {}
            if hw.get("status") != "verified" or cell.get("device") != "gpu" or not params.get("params"):
                continue
            model = HW.canonical_model(cell.get("device_name"))
            if not model:
                continue
            box = {"host": {"hostname": hw.get("host")}, "os": {"platform": hw.get("os")},
                   "gpu": {"vendor": hw.get("vendor"), "name": model}}
            race = {"family": rr.get("family"), "lane": rr.get("lane"), "dataset": rr.get("dataset"),
                    "rows": rr.get("rows"), "shape": rr.get("shape")}
            key = opponent_key(box, race, cell.get("arm"), cell.get("settings"), data.get("identity"),
                               cell.get("rounds"), params=params["params"],
                               version=(m.get("software") or {}).get("version"), device_name=cell.get("device_name"))
            if STORE.missing(key):
                continue
            STORE.append(store_path, STORE.record(key, cell, measured_at=rr.get("finished"),
                         commit=(m.get("source") or {}).get("commit"), params=params))
            imported += 1
    return imported


def note_host_memory(rec, kills, arms):
    """The host-memory watchdog killed something of this race: the race fails
    by name (HOST MEMORY) and the killed arm's cell says so."""
    if not kills:
        return
    rec["host_memory"] = list(kills)
    named = []
    for k in kills:
        arm = WATCHDOG.arm_of(k.get("command") or "", arms)
        named.append("%s at %.1f GB (%s)" % (arm or "the driver", k["mb"] / 1024.0, k["why"]))
        for c in rec.get("cells") or []:
            if arm is not None and c.get("arm") == arm:
                c["status"] = "HOST-MEMORY(killed at %.1f GB: %s)" % (k["mb"] / 1024.0, k["why"])
    rec["status"] = "failed"
    rec["failure"] = "HOST MEMORY: the watchdog killed " + "; ".join(named)
    print("bench_board:   %s" % rec["failure"], flush=True)


def run_race(ctx, race):
    """Run one race and return its record (status, rc, log, cells). Opponents
    the store already holds for this key are not run; their stored cells join
    the race (tools/bench_board_store.py). Default is our arm(s) only: an
    opponent the store does not hold is skipped unless ctx["with_opponents"]
    (--with-opponents / --retime-opponents)."""
    evidence = None
    # this process's plan audit of the same race (audit_plan: ONE PROBE PER RACE), taken once
    audited = (ctx.get("audited_races") or {}).pop(race["id"], None)
    if ctx.get("capture_measurements"):
        E = _load_tool("bench_board_evidence")
        files = race_data_files(ctx, race)
        data = {"name": race["dataset"], "rows_requested": race.get("rows"),
                "identity": race_data_sha(ctx, race, ctx["box"]),
                "files": race_input_files(files),
                "generator": "retained source and recorded seed" if not files else None}
        if audited and audited["data"] == data:
            evidence = (audited["directory"], audited["recipe"])
        else:
            audited = None
            evidence = E.begin(ctx, race, race_settings(ctx, race), data)
        # the workers record the scored output and model hashes, never their bytes (AGENTS.md "What a run keeps")
        ctx = dict(ctx, measurement_receipts=str(evidence[0] / "workers"))
    unsupported = unsupported_our_arms(race, ctx)
    all_unsupported = bool(race.get("our_arms")) and set(race["our_arms"]) <= set(unsupported)
    stored = {} if all_unsupported else stored_opponents(ctx, race)
    skipped = [] if (ctx.get("with_opponents") or ctx.get("retime")) else [
        a for a in race.get("opponents") or [] if a not in stored]
    full = race
    if stored or skipped:
        drop = set(stored) | set(skipped)
        race = dict(race, opponents=[a for a in race["opponents"] if a not in drop],
                    arms=[a for a in race["arms"] if a not in drop])
    if stored:
        print("bench_board:   stored (not run): %s" % ", ".join(
            "%s [%s]" % (a, STORE.source_text(r)) for a, r in sorted(stored.items())), flush=True)
    if skipped:
        print("bench_board:   opponents not stored, not raced (ours-only default; "
              "--with-opponents races them): %s" % ", ".join(skipped), flush=True)
    declared_race = race
    if unsupported:
        race = dict(race, arms=[a for a in race["arms"] if a not in unsupported],
                    our_arms={a: m for a, m in race["our_arms"].items() if a not in unsupported})
    mark = len(HOST_MEMORY_KILLS)
    if ctx.get("artifact_identity"):
        import tempfile
        ctx = dict(ctx)
        root = os.path.join(ctx["out"], "provenance")
        os.makedirs(root, exist_ok=True)
        ctx["receipt_dir"] = tempfile.mkdtemp(prefix="race-", dir=root)
    if race["arms"] and (race["our_arms"] or ctx.get("opponents_only")):
        # FAIRNESS FIX (2026-10-13 audit): check both newly executed and reused
        # arms before timing. A cached opponent is not proof of pairing parity.
        preflight = None
        if evidence:
            probe_arms = race["arms"] + list(stored)
            if audited and audited["arms"] == sorted(probe_arms):
                preflight = audited["entry"]         # probed seconds ago in this process, same arms, same venv
            else:
                preflight = preflight_check(ctx, full, probe_arms)
            E.write(evidence[0] / "preflight.json", preflight)
        if preflight and preflight["verdict"] == "REFUSED":
            rec = dict(id=race["id"], family=race["family"], lane=race["lane"], dataset=race["dataset"],
                       rows=race["rows"], cells=[], started=now_utc(), finished=now_utc(),
                       status="failed", rc=2, params=preflight, params_check="REFUSED",
                       failure="preflight refused before timing", preflight=preflight)
        else:
            rec = _run_race(ctx, race)
            if preflight:
                rec["preflight"] = preflight
    else:
        rec = dict(id=race["id"], family=race["family"], lane=race["lane"], dataset=race["dataset"],
                   rows=race["rows"], our_arms=declared_race["our_arms"], cells=[],
                   started=now_utc(), finished=now_utc(), status="unsupported", rc=0,
                   params_check="NOT APPLICABLE (public API unsupported)")
    if declared_race.get("capability_probes"):
        rec["capability_probes"] = declared_race["capability_probes"]
    if unsupported:
        rec["unsupported_arms"] = unsupported
        for arm, reason in unsupported.items():
            cell = base_cell(ctx, declared_race, arm, declared_race["our_arms"][arm])
            cell["status"] = reason
            rec["cells"].append(cell)
    if ctx.get("artifact_identity"):
        try:
            rows = _load_tool("bench_board_provenance").read_receipts(
                ctx["receipt_dir"], ctx["artifact_identity"], race["our_arms"])
            if any(row.get("hardware") != ctx["artifact_hardware"] for row in rows):
                raise ValueError("Worker ran on a different physical GPU or driver")
            rec["worker_provenance"] = rows
        except (OSError, ValueError) as exc:
            rec.update(status="failed", failure="WORKER PROVENANCE: " + str(exc))
            for cell in rec.get("cells", []) + (rec.get("infer_cells") or []):
                if cell.get("arm") in race["our_arms"]:
                    _refuse_cell(cell, "WORKER PROVENANCE: " + str(exc))
        rec["provenance_dir"] = os.path.relpath(ctx["receipt_dir"], ctx["out"])
    note_host_memory(rec, HOST_MEMORY_KILLS[mark:], race["arms"])
    if ctx.get("opponents_only") and any(c.get("library") == "mojolearn" or str(c.get("arm", "")).startswith("ours") for c in rec["cells"]):
        raise RuntimeError("opponents-only safety violation: own arm appeared")
    if ctx.get("opponents_only") and not race["arms"]:
        rec["status"] = "done"
        rec["no_execution"] = True
    rec["arms"] = [a for a in full["arms"] if a not in skipped]
    rec["stored_arms"] = sorted(stored)
    rec["skipped_opponents"] = list(skipped)
    for c in rec["cells"]:
        if c.get("library") != "mojolearn":
            c["source"] = "measured this run"
    if ctx.get("infer"):
        rec.setdefault("infer_cells", [])
    for arm, r in sorted(stored.items()):
        rec["cells"].append(STORE.stored_cell(r))
        if r.get("infer_cells") and rec.get("infer_cells") is not None:
            for ic in r["infer_cells"]:
                ic = dict(ic, source=STORE.source_text(r))
                rec["infer_cells"].append(ic)
    rec["cells"] = add_ratios(stored_identity_quality(rec["cells"]))
    rec["opponent_clock_changed"] = mark_opponent_clock(rec["cells"], race["family"])
    if ctx.get("opponents_only"):
        cells = {c["arm"]: c for c in rec["cells"]}
        rec["status"] = "done" if rec["rc"] == 0 and all(successful_opponent_cell(cells.get(a, {})) for a in full["opponents"]) and (not ctx.get("infer") or successful_opponent_inference(full, full["opponents"], rec.get("infer_cells") or [])) else "failed"
    rec["measurement_completion"] = measurement_completion(rec)
    if rec["measurement_completion"]["status"] == "incomplete":
        print("MEASUREMENT_INCOMPLETE " + json.dumps(dict(id=race["id"], **rec["measurement_completion"])), flush=True)
    if evidence:
        E.seal(ctx, *evidence, rec)
        # the row's quality and hashes are recorded now; the arrays the race wrote go
        E.discard_race_arrays(ctx, evidence[0], rec)
    rec["stored_now"] = store_opponents(ctx, full, rec)
    return rec


def _run_race(ctx, race):
    """Run one race and return its record (status, rc, log, cells)."""
    rec = {"id": race["id"], "family": race["family"], "lane": race["lane"],
           "dataset": race["dataset"], "rows": race["rows"], "arms": race["arms"],
           "our_arms": race["our_arms"], "started": now_utc()}
    tag = "%s.%s.rows-%s" % (race["lane"], race["dataset"], rows_tag(race["rows"]))
    if race["family"] == "trees":
        cmd, extra = tree_cmd(ctx, race)
        extra = dict(extra, **loop_env(ctx, race), **ours_mode_env(race))
        log = os.path.join(ctx["out"], "raw", "trees", tag + ".log")
        if os.path.exists(log):
            os.replace(log, log + ".previous")
        rc = run_logged(cmd, child_env(ctx, extra), log, ctx["race_deadline_s"] + 900,
                        nice=ctx["nice"])
        rec.update(command=cmd, env=extra, log=os.path.relpath(log, ctx["out"]), rc=rc)
        parsed = parse_tree_log(log)
        rec["notes"] = parsed["notes"]
        rec["fit_verdict_line"] = parsed["verdict_line"]
        cells = tree_cells(ctx, race, parsed)
        if ctx.get("infer"):
            rec["infer_cells"] = INFER.tree_cells(_bb(), ctx, race, log, cells)
    elif race["family"] == "neural":
        cmd, extra, ceiling = neural_cmd(ctx, race)
        extra = dict(extra, **loop_env(ctx, race), **ours_mode_env(race))
        tag = "%s.%s.shape-%s" % (race["lane"], race["dataset"], race.get("shape") or "full")
        log = os.path.join(ctx["out"], "logs", "neural." + tag + ".log")
        jpath = neural_json_path(ctx, race)
        if os.path.exists(jpath):
            os.replace(jpath, jpath + ".previous")
        rc = run_logged(cmd, child_env(ctx, extra), log, ceiling, nice=ctx["nice"])
        rec.update(command=cmd, env=extra, log=os.path.relpath(log, ctx["out"]), rc=rc,
                   race_json=os.path.relpath(jpath, ctx["out"]), shape=race.get("shape"))
        r = load_result(jpath) if os.path.exists(jpath) else None
        if r is None:
            cells = [dict(base_cell(ctx, race, a, race["our_arms"].get(a)),
                          status="UNKNOWN(no race json, rc %d)" % rc) for a in race["arms"]]
        else:
            rec["inputs"] = r.get("inputs")
            cells = classical_cells(ctx, race, r)
    elif race["family"] == "algos":
        cmd, extra, ceiling = algos_cmd(ctx, race)
        extra = dict(extra, **loop_env(ctx, race), **ours_mode_env(race))
        log = os.path.join(ctx["out"], "logs", "algos." + tag + ".log")
        jpath = algos_json_path(ctx, race)
        if os.path.exists(jpath):
            os.replace(jpath, jpath + ".previous")
        rc = run_logged(cmd, child_env(ctx, extra), log, ceiling, nice=ctx["nice"])
        rec.update(command=cmd, env=extra, log=os.path.relpath(log, ctx["out"]), rc=rc,
                   race_json=os.path.relpath(jpath, ctx["out"]))
        r = load_result(jpath) if os.path.exists(jpath) else None
        if r is None:
            cells = [dict(base_cell(ctx, race, a, race["our_arms"].get(a)),
                          status="UNKNOWN(no race json, rc %d)" % rc) for a in race["arms"]]
        else:
            rec["lane_config"] = r.get("lane_config")
            cells = algos_skips(classical_cells(ctx, race, r), r)
            if ctx.get("infer"):
                rec["infer_cells"] = algos_skips(INFER.classical_cells(_bb(), ctx, race, r), r)
                for c in rec["infer_cells"]:
                    n = ((r.get("arms") or {}).get(c.get("arm")) or {}).get("recompiles_in_timed_infer")
                    if n is not None:
                        c["recompiles_in_timed_run"] = n
    elif race["family"] == "classical2":
        cmd, extra, ceiling = more_cmd(ctx, race)
        extra = dict(extra, **loop_env(ctx, race), **ours_mode_env(race))
        log = os.path.join(ctx["out"], "logs", "classical2." + tag + ".log")
        jpath = more_json_path(ctx, race)
        if os.path.exists(jpath):
            os.replace(jpath, jpath + ".previous")
        rc = run_logged(cmd, child_env(ctx, extra), log, ceiling, nice=ctx["nice"])
        rec.update(command=cmd, env=extra, log=os.path.relpath(log, ctx["out"]), rc=rc,
                   race_json=os.path.relpath(jpath, ctx["out"]))
        r = load_result(jpath) if os.path.exists(jpath) else None
        if r is None:
            cells = [dict(base_cell(ctx, race, a, race["our_arms"].get(a)),
                          status="UNKNOWN(no race json, rc %d)" % rc) for a in race["arms"]]
        else:
            rec["lane_config"] = r.get("lane_config")
            cells = classical_cells(ctx, race, r)
    else:
        cmd, extra, ceiling = classical_cmd(ctx, race)
        extra = dict(extra, **loop_env(ctx, race), **ours_mode_env(race))
        log = os.path.join(ctx["out"], "logs", "classical." + tag + ".log")
        jpath = classical_json_path(ctx, race)
        if os.path.exists(jpath):
            os.replace(jpath, jpath + ".previous")
        rc = run_logged(cmd, child_env(ctx, extra), log, ceiling, nice=ctx["nice"])
        rec.update(command=cmd, env=extra, log=os.path.relpath(log, ctx["out"]), rc=rc,
                   race_json=os.path.relpath(jpath, ctx["out"]))
        r = load_result(jpath) if os.path.exists(jpath) else None
        if r is None:
            cells = [dict(base_cell(ctx, race, a, race["our_arms"].get(a)),
                          status="UNKNOWN(no race json, rc %d)" % rc) for a in race["arms"]]
        else:
            cells = classical_cells(ctx, race, r)
            # the classical driver's settings and mismatch lines reach BOARD.md
            rec["lane_config"] = r.get("lane_config")
            if ctx.get("infer"):
                rec["infer_cells"] = INFER.classical_cells(_bb(), ctx, race, r)
        # FAIRNESS FIX (2026-10-13 audit): these are the scored output bytes,
        # not disposable quality-pass scratch. Keep them for E.seal and later
        # verified retention; deleting them here left only hashes in R2.
    rec["cells"] = add_ratios(flag_recompiles(mark_not_scored(cells)))
    # A/B LOOP MODE: the mode this race ran in (tools/measure_owed.py base-share shares a base only between races of
    # the same mode and cap); absent: the whole operation (loop mode off)
    lplan = loop_env(ctx, race)
    if lplan:
        p = json.loads(lplan[LOOP.ENV])
        rec["loop_mode"] = {"mode": p["mode"], "k": p.get("k"), "param": p.get("param")}
    for c in rec["cells"]:
        # PER-CELL PHASE SPLIT (tools/bench_board_probe.py phase_split): beside the scored time, read from what the
        # cell already holds; it changes nothing that is timed
        if c.get("library") == "mojolearn" and c.get("median_ms") is not None:
            c["phase_split"] = PROBE.phase_split(c)
    if rec.get("infer_cells"):
        flag_recompiles(mark_not_scored(rec["infer_cells"]))
    rec["finished"] = now_utc()
    rec["status"] = "done" if rc == 0 else "failed"
    rec["host"] = race_host()
    attach_params(ctx, rec)
    return rec


def _params_mod():
    spec = importlib.util.spec_from_file_location("bench_board_params",
                                                  os.path.join(HERE, "bench_board_params.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def attach_params(ctx, rec):
    """tools/bench_board_params.py: the driver printed one BOARD-PARAMS line
    per race (every arm's parameters, read back from the constructed object).
    The report goes on the race and each arm's resolved parameters on its
    cell. A REFUSED report fails the race by name, whatever the driver's rc.
    No line means the driver ran without the check: `params_check` says so."""
    try:
        with open(os.path.join(ctx["out"], rec["log"]), errors="replace") as fh:
            reports = _params_mod().parse_lines(fh.read())
    except (OSError, KeyError, TypeError):
        reports = []
    if not reports:
        rec["params_check"] = "NOT CHECKED (the driver printed no BOARD-PARAMS line)"
        return
    rep = reports[-1]
    rec["params"] = rep
    rec["params_check"] = rep.get("verdict")
    for c in (rec.get("cells") or []) + (rec.get("infer_cells") or []):
        arm = rep.get("arms", {}).get(c.get("arm"))
        if arm is not None:
            c["params"] = arm
            # the readable call line of this arm, stored at measurement time (tools/race_call_line.py)
            CALLS.set_call(c, overwrite=True)
    if rep.get("verdict") == "REFUSED":
        rec["status"] = "failed"
        rec["failure"] = "PARAMS REFUSED: " + " | ".join(rep.get("problems") or [])


def status_text(c):
    """A cell's status; a "not-scored" cell names its scorer error (its times are shown as measured)."""
    if c.get("status") == NOT_SCORED:
        return "not-scored: quality not scored (scorer failed): %s" % str(c.get("scorer_error") or "-")[:200]
    if c.get("status") == RECOMPILED:
        return "recompiled-in-clock: %s torch.compile compile(s) inside the timed run%s" % (
            c.get("recompiles_in_timed_run"), "; quality not scored" if c.get("also_not_scored") else "")
    return str(c.get("status"))


def render_calls(cells):
    """One readable call line per arm (tools/race_call_line.py), under the race's table."""
    L = []
    for c in cells:
        line = CALLS.arm_call_text(c)
        if line:
            L.append("- `%s`: `%s`" % (c.get("arm"), clean(line).replace("`", "'")))
    return (["", "calls:"] + L) if L else []


def render_params(rr):
    """The resolved parameters of every arm side by side, under the race."""
    L = [""]
    rep = rr.get("params")
    if not rep:
        L.append("parameters: %s" % clean(rr.get("params_check") or "NOT CHECKED"))
        return L
    arms = list(rep.get("arms") or {})
    names = sorted({p for a in arms for p in rep["arms"][a].get("params", {})})
    L.append("parameters (tools/bench_board_params.py, read back from each constructed arm; "
             "reference `%s`, seed %s): %s" % (rep.get("reference"), rep.get("seed"),
                                                clean(rep.get("verdict"))))
    L.append("")
    L.append("| parameter | %s |" % " | ".join(arms))
    L.append("|---|%s" % "---|" * len(arms))
    L.append("| library (source) | %s |" % " | ".join(
        "%s (%s)" % (rep["arms"][a].get("library"), rep["arms"][a].get("source")) for a in arms))
    for n in names:
        L.append("| %s | %s |" % (n, " | ".join(
            clean(json.dumps(rep["arms"][a]["params"][n])) if n in rep["arms"][a].get("params", {})
            else "-" for a in arms)))
    for e in rep.get("exceptions") or []:
        L.append("")
        L.append("accepted difference: %s %s: %s" % (e.get("arm"), e.get("param"), clean(e.get("reason"))))
    for pr in rep.get("problems") or []:
        L.append("")
        L.append("REFUSED: %s" % clean(pr))
    return L


def all_cells(result):
    out = []
    for rid in sorted(result.get("races", {})):
        out.extend(result["races"][rid].get("cells", []))
    return out


# ---------------------------------------------------------------------------
# The board (Markdown). Numbers and ratios only; no direction words.
# ---------------------------------------------------------------------------

_BANNED = re.compile(r"\b(faster|slower)\b", re.I)


def clean(text):
    """Driver-sourced free text (a refusal reason, a note) goes through here:
    the board states no direction, whoever wrote the sentence."""
    s = " ".join(str(text).split())
    s = s.replace("|", "/")
    return _BANNED.sub(lambda m: "[direction word removed]", s)


def _f(v, nd=1):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if v != 0 and (abs(v) >= 1e6 or abs(v) < 1e-3):
            return "%.4g" % v
        return "%.*f" % (nd, v)
    return clean(v)


def _q(q):
    if not q:
        return "-"
    return ", ".join("%s=%s" % (k, _f(v, 6) if isinstance(v, float) else clean(v))
                     for k, v in sorted(q.items()))


def _arm_label(c):
    if c["library"] == "mojolearn":
        if c.get(PAIR.PAIRS_FIELD) is not None:
            # smoke-fixes r13: a paired own configuration names itself and the opponents it is compared with
            return "mojolearn %s (%s, vs %s)" % ((c["mode"] or "?").upper(), c["arm"],
                                                  ", ".join(c[PAIR.PAIRS_FIELD]))
        return "mojolearn %s" % (c["mode"] or "?").upper()
    return c["arm"]


QUALITY_NOTE = {
    "auc": "higher is better", "accuracy": "higher is better", "logloss": "lower is better",
    "rmse": "lower is better", "r2": "higher is better", "inertia": "lower is better",
    "explained_variance_ratio_sum": "higher is better", "recall_at_10": "higher is better", "recall_at_k": "higher is better",
    "mean_log_likelihood": "higher is better",
    "ndcg10": "higher is better", "ndcg5": "higher is better", "map": "higher is better",
    "mlogloss": "lower is better",
    "loss_first_step": "same init and batches on every arm",
    "loss_last_step": "same init and batches on every arm",
    "loss_last_abs_diff_vs_ours": "0 is our value exactly",
    "loss_first_abs_diff_vs_ours": "0 is our value exactly",
    "max_rel_diff_vs_ours": "0 is our output exactly",
    "mean_nll": "lower is better", "max_abs_diff_vs_ours": "0 is our output exactly",
    "max_rel_err_vs_fp64": "lower is better",
    "trustworthiness_k15": "higher is better, 1 at most",
    "bic": "lower is better", "silhouette": "higher is better",
    "ari_vs_ours": "1 is our partition exactly",
    "relative_reconstruction_error": "lower is better",
    "kernel_rel_error": "lower is better",
    "mean_log_predictive_density": "higher is better",
    "forecast_rmse": "lower is better", "insample_rmse": "lower is better",
    "mean_llf": "higher is better", "mean_aic": "lower is better",
    "bits_equal_vs_ours_identical": "yes is the product's promise",
    # scorer gaps (lane quality-scorers, 2026-10-15; rules in tools/board_quality.py v7)
    "rel_fro_vs_torch_eager_fp32": "0 is the eager FP32 torch output exactly",
    "l1_vs_networkx_over_stop_bound": "0 is networkx's scores exactly, 1 the stopping rule's bound",
    "partition_disagreement_vs_networkx": "0 is networkx's partition exactly",
    "jaccard_vs_sklearn": "1 is scikit-learn's flags exactly",
    "flag_agreement_vs_statsmodels": "1 is statsmodels' decisions exactly",
    "d_agreement_vs_statsmodels": "1 is statsmodels' orders exactly",
    "mean_canonical_corr": "higher is better", "mean_r2": "higher is better",
    "mean_abs_excess_kurtosis": "higher is more non-Gaussian",
    "max_mean_shift_over_std": "lower is better",
}


#: The clock columns beside the stored ratios (tools/board_clock_audit.py).
CLOCK_HEADER = ("whole ms | kernel ms | copy ms (source) | ours IDENTICAL / arm (clock) | "
                "ours FAST / arm (clock)")
CLOCK_COLUMNS = 5


def _clock_ratio(r):
    if not r or r.get("value") is None:
        return "-"
    return "%s (%s)" % (_f(r["value"], 3), clean(r["label"]))


def ratio_text(c, field):
    """A stored ratio, or NOT-COMPARABLE (different hardware) for an opponent row whose hardware differs from ours.
    Andrew 2026-10-10: every row names its exact hardware and version; never mix GPU models in a column.
    Andrew 2026-10-22: an opponent whose parameter pairing is not MATCHED shows `unchecked` (a legacy copy)
    or `refused: <reason>`, never a ratio (board_pairing.enforce_params).
    2026-11-30: a stored opponent cell timed on a part-only clock against our whole-operation time keeps its ratio,
    marked CLOCK-CHANGED (mark_opponent_clock)."""
    if c.get("hardware_comparable") is False:
        return HW.NOT_COMPARABLE
    txt = PAIR.pair_text(c)
    if txt is not None:
        return clean(txt)
    if c.get("clock_vs_ours") and c.get(field) is not None:
        return "%s (%s)" % (_f(c.get(field), 3), OPPONENT_CLOCK_CHANGED)
    return _f(c.get(field), 3)


#: the board's and the compare's mark for a stored opponent cell timed on a part-only clock (2026-11-30)
OPPONENT_CLOCK_CHANGED = "CLOCK-CHANGED"
#: the drivers whose scored clock became the whole operation on 2026-11-30 (construction, prepare, call, consume)
WHOLE_CLOCK_FAMILIES = ("classical", "classical2", "algos")
WHOLE_SCOPE = "prepare-fit-consume"


def cell_clock_scope(cell):
    """The scored rounds' operation scope of a cell (WHOLE_SCOPE, `call-consume`, ...), or None when none recorded."""
    ops = [o for o in ((cell or {}).get("operations") or []) if isinstance(o, dict) and not o.get("warmup")]
    scopes = {o.get("scope") for o in ops if o.get("scope")}
    return scopes.pop() if len(scopes) == 1 else ("mixed" if scopes else None)


def mark_opponent_clock(cells, family):
    """OPPONENT CLOCK (orchestrator decision 2026-11-30, from "every row is one call, end to end"): on the classical,
    classical2 and algos drivers our scored time is the whole operation; a STORED opponent cell (never re-scored,
    AGENTS.md part 3 item 6) whose recorded scope is not WHOLE_SCOPE (the old part-only `call-consume`, or none
    recorded) is a different clock. It keeps its time and ratio and carries `clock_vs_ours`, which the board renders
    as CLOCK-CHANGED beside the ratio and tools/paper_compare.py reads. An opponent measured this run is timed by the
    same driver as ours (whole operation) and is not marked. Returns the number marked."""
    if family not in WHOLE_CLOCK_FAMILIES:
        return 0
    ours_whole = any(c.get("library") == "mojolearn" and cell_clock_scope(c) == WHOLE_SCOPE for c in cells)
    n = 0
    for c in cells:
        if c.get("library") == "mojolearn" or c.get("source") == "measured this run":
            continue
        scope = cell_clock_scope(c)
        if ours_whole and scope != WHOLE_SCOPE:
            c["clock_vs_ours"] = ("stored opponent on a part-only clock (%s) against our whole operation (%s)"
                                  % (scope or "no scope recorded", WHOLE_SCOPE))
            n += 1
        else:
            c.pop("clock_vs_ours", None)
    return n


def clock_cells(c):
    """The five clock cells of one board row, joined with ` | ` (the caller's
    format string supplies the outer bars). Derived by CLOCKS.annotate_cells;
    a cell rendered without it shows dashes."""
    k = c.get("clock") or {}
    copy_txt = "-"
    if k.get("copy_ms") is not None:
        copy_txt = "%s (%s)" % (_f(k["copy_ms"], 2), clean(k.get("copy_source")))
    elif k.get("stored") in ("whole", "kernel") and k.get("median_ms") is not None:
        copy_txt = "- (stored %s)" % k["stored"]
    return " | ".join((_f(k.get("whole_ms")), _f(k.get("kernel_ms")), copy_txt,
                       _clock_ratio(c.get("ratio_ours_identical_clock")),
                       _clock_ratio(c.get("ratio_ours_fast_clock"))))


def render_board(result):
    result = copy.deepcopy(result)
    # Historical page-only races are measurements too; include them in the main board.
    result.setdefault("races", {}).update(result.get("extra_races") or {})
    result = strip_our_cpu(result)
    # Andrew 2026-10-10: every row names its exact hardware and version; never mix GPU models in a column.
    # Rows an older board stored without them get them from the run's own box record (never guessed), and a row
    # whose hardware differs from ours is NOT-COMPARABLE before the clock ratios are derived.
    HW.annotate_release(result)
    for _rr in (result.get("races") or {}).values():
        HW.mark(_rr.get("cells") or [])
        _ic = _rr.get("infer_cells") or []
        for _b in sorted({str(c.get("batch")) for c in _ic}):
            HW.mark([c for c in _ic if str(c.get("batch")) == _b])
    CLOCKS.annotate_result(result)      # derived `clock` + ratio-clock fields, this copy only
    enforce_pairs(result)               # 2026-10-22: an unmatched pair shows unchecked / refused, no ratio
    CALLS.annotate_board(result)        # the call line of cells stored before it existed, this copy only
    box = result.get("box") or {}
    cfg = result.get("config") or {}
    gpu = box.get("gpu") or {}
    mj = box.get("mojolearn") or {}
    w = mj.get("wheel") or {}
    L = []
    L.append("# mojolearn benchmark board")
    L.append("")
    L.append("Generated %s from `board.json` (schema `%s`)." % (result.get("updated") or now_utc(), SCHEMA))
    L.append("")
    if cfg.get("smoke"):
        why = []
        if cfg.get("rows"):
            why.append("`--rows %s` is below the 1,000,000-row tree floor or the classical lane "
                       "shapes" % cfg.get("rows"))
        if cfg.get("neural_shape") == "small" and "neural" in (cfg.get("families") or []):
            why.append("`--neural-shape small` is a plumbing shape")
        L.append("> SMOKE RUN: %s. These numbers are plumbing checks, not results."
                 % ("; ".join(why) or "a reduced shape"))
        L.append("")
    # Board-level header notes a result assembler sets (tools/main_board_ingest.py: the
    # rolling main board's label, cell span and rules). Release boards carry none.
    for note in result.get("board_notes") or []:
        L.extend(["> " + clean(note), ""])
    # Pre-built Markdown sections from the same assembler (the main board's identity and
    # FAILED tables), placed above the box; direction words are removed, tables kept.
    for sec in result.get("board_sections") or []:
        L.extend(["## " + clean(sec.get("title")), ""])
        L.extend(_BANNED.sub(lambda m: "[direction word removed]", str(x)) for x in sec.get("lines") or [])
        L.append("")
    for note in result.get("opponent_resource_notes", []):
        L.extend(["> " + note, ""])
    L.append("## Box")
    L.append("")
    L.append("| field | value |")
    L.append("|---|---|")
    host = box.get("host") or {}
    rows = [
        ("vendor / API", "%s / %s" % (gpu.get("vendor"), gpu.get("api"))),
        ("GPU", gpu.get("name")), ("GPU driver", gpu.get("driver")),
        ("CPU", "%s (%s logical cores)" % (host.get("cpu_model"), host.get("cpu_count"))),
        ("memory bytes", host.get("memory_bytes")),
        ("OS", (box.get("os") or {}).get("name")),
        ("Python", (box.get("python") or {}).get("version")),
        ("mojolearn", "%s (wheel %s, sha256 %s)" % (mj.get("version"), w.get("file"), w.get("sha256"))),
        ("script commit", (box.get("repo") or {}).get("commit")),
        ("patch sync", ("synced commit %s over base %s, patch sha256 %s" % (
            sy.get("commit"), sy.get("base"), sy.get("patch_sha256")))
         if (sy := (box.get("repo") or {}).get("sync")) else "-"),
        ("modes", ", ".join(cfg.get("modes") or [])),
        ("rounds", "%s timed after 1 warm-up, arms interleaved round by round" % cfg.get("rounds")),
        ("seed", SEED),
    ]
    for k, v in rows:
        L.append("| %s | %s |" % (k, _f(v)))
    pk = box.get("packages") or {}
    # FAIRNESS FIX (2026-10-13 audit): AMD's ROCm XGBoost is the distribution amd-xgboost
    opp = ["catboost", "xgboost", "amd-xgboost", "amd_xgboost", "lightgbm", "scikit-learn",
           "cuml-cu12", "cuvs-cu12", "torch",
           "umap-learn", "pynndescent", "numba", "statsmodels", "faiss-cpu", "numpy"]
    L.append("| opponent versions | %s |" % ", ".join(
        "%s %s" % (p, pk[p]) for p in opp if p in pk) or "-")
    L.append("")
    L.append("## How to read this board")
    L.append("")
    L.append("- Times are wall milliseconds of the public fit call (trees) or the lane's timed "
             "call (classical), median of the timed rounds; min..max beside it.")
    L.append("- `ours IDENTICAL / arm` is our IDENTICAL median divided by that opponent's median; "
             "`ours FAST / arm` likewise. Below 1.0 our median time is the lower one, above 1.0 "
             "the higher one. A ratio is shown only when both arms completed every round in this run, "
             "and only against an opponent: our two modes are never divided by each other here.")
    L.append("- Two clocks (AGENTS.md measurement item 6): `whole ms` is the operation including the "
             "host-to-device copy of its inputs, `kernel ms` the same with the inputs already on the "
             "device; `copy ms` comes only from a stored field, named beside it (`upload_ms_separate`: "
             "our separate upload probe, kernel = median - copy; `upload_ms_untimed`: an opponent's "
             "pre-clock upload, whole = median + copy; `cpu-arm`: no device copy exists). A clock the "
             "stored fields cannot give is `-`, never estimated. `ours IDENTICAL / arm (clock)` reads "
             "a torch GPU arm on kernel/kernel and every other arm on whole/whole; when that clock is "
             "missing on a side it falls back to the other common clock (labelled), and with no "
             "common clock it is the two stored medians labelled MIXED with each side's clock.")
    L.append("- Quality comes from the drivers: FSPEED-ACC for trees (held-out rows), one float64 "
             "NumPy function per lane for classical.")
    L.append("- Comparability: trees carry FSPEED-FIT-VERDICT (total leaves within 10% across "
             "arms is COMPARABLE); classical carry the clock span (SPAN-ASYMMETRIC names an arm "
             "whose clock excludes an upload or a fit that ours includes).")
    L.append("- Classical, wave 2 (`classical2`, tools/bench_board_more.py): the same worker "
             "protocol as classical; every lane's parameters, rows, timed span and each "
             "unavoidable mismatch with its reason are in the cells' `settings.lane_config`. "
             "Quality is one float64 NumPy function per lane over each arm's saved outputs.")
    L.append("- Neural: our IDENTICAL arm only (the neural surface builds no other tier, on any "
             "vendor) against torch at every fast setting it supports on this box, one arm each, "
             "the setting in the arm name: `torch-eager-fp32` (TF32 off), `torch-compile-fp32` "
             "(torch.compile, inductor), `torch-eager-tf32` / `torch-compile-tf32` (NVIDIA CUDA "
             "only), `torch-eager-bf16` / `torch-compile-bf16` (bf16 autocast mixed precision). "
             "TF32 and bf16 arms are ANOTHER PRECISION than ours; their quality columns show how "
             "far. An arm torch cannot run on this box is REFUSED by name in its cell. Every "
             "clock is host in, host out, synchronized. Every arm starts from the same "
             "parameters and reads the same inputs, so losses and outputs are comparable; "
             "`max_abs_diff_vs_ours` / `max_rel_diff_vs_ours` are the arm's output against ours. "
             # FAIRNESS FIX (2026-10-13 audit): the models are library classes now (they were the
             # harness's twins and pure-PyTorch references). Results raced before this change were
             # wrong for these lanes; apply extra scrutiny.
             "The torch models are library classes: transformers' LlamaForCausalLM / "
             "LlamaDecoderLayer for the LM and transformer lanes; the Mamba lanes' opponent is mamba_ssm's "
             "own fused kernels (`mamba-ssm-fp32`, and `mamba-ssm-tf32` on NVIDIA), and their "
             "pure-PyTorch reference torch arms are REFUSED by name. A compile arm compiles in its "
             "untimed warm-up (`compile_warmup_ms`).")
    L.append("- `installed_wheel` confirms our binding loaded from site-packages, not the repo tree.")
    L.append("- Our CPU is never raced or reported: the board races only our GPU, against GPU "
             "opponents; a race keeps CPU opponents only when it has no GPU opponent (Andrew, "
             "Oct 2 2026). A cell of ours on the CPU in an old record is dropped before rendering.")
    L.append("- Memory: `peak host MB` and `peak GPU MB` are the highest per-round peaks over the "
             "timed rounds, read outside the clock; each arm's method is listed under its table "
             "(host: the resettable peak RSS on Linux, the peak physical footprint on macOS, which "
             "holds Metal buffers too; GPU: torch's own counter for torch arms, the driver's "
             "per-process figure for the rest, none on Apple).")
    L.append("- Inference: after a race's fit rounds each arm predicts with its own fitted model "
             "(no fit retimed), same rows, same output kind, one warm-up then the timed rounds "
             "interleaved. Trees: batch `test` (the held-out split) and `large` (1,000,000 "
             "training rows, capped at the training rows), host rows in and host predictions "
             "out on every arm; each arm's call is printed under its table. Classical: kmeans "
             "predict, pca transform, ols predict and svc predict on the eval rows, with the "
             "fit's clock span. Ratios are per batch, ours over each opponent.")
    L.append("")
    races = result.get("races") or {}
    planned = result.get("plan") or []
    done = sum(1 for r in races.values() if r.get("status") == "done")
    failed = sum(1 for r in races.values() if r.get("status") == "failed")
    unsupported = sum(1 for r in races.values() if r.get("status") == "unsupported")
    cells = all_cells(result)
    st = {}
    for c in cells:
        k = c["status"].split("(")[0]
        st[k] = st.get(k, 0) + 1
    L.append("## Coverage")
    L.append("")
    L.append("Races: %d planned, %d done, %d failed, %d unsupported, %d pending. Cells: %d (%s)."
             % (len(planned), done, failed, unsupported, max(0, len(planned) - done - failed - unsupported), len(cells),
                ", ".join("%s %d" % kv for kv in sorted(st.items())) or "none"))
    icov = INFER.coverage(races)
    if icov:
        L.append("")
        L.append(icov)
    L.append("")

    # Quality at a glance
    L.append("## Quality at a glance")
    L.append("")
    L.append("Per lane and dataset: our FAST value, our IDENTICAL value, and each opponent's.")
    L.append("")
    L.append("| family | lane | dataset | metric | ours FAST | ours IDENTICAL | opponents |")
    L.append("|---|---|---|---|---|---|---|")
    for rid in sorted(races):
        rc = races[rid].get("cells") or []
        metrics = []
        for c in rc:
            for m, v in (c.get("quality") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and m not in metrics:
                    metrics.append(m)
        for m in metrics:
            fast = ours_of(rc, "fast")
            ident = ours_of(rc, "identical")
            opps = [c for c in rc if c["library"] != "mojolearn"]
            # smoke-fixes r13: a paired race's other own configurations, by name, beside the opponents
            others = [c for c in rc if c["library"] == "mojolearn" and c is not fast and c is not ident
                      and not is_our_cpu_cell(c)]
            q = lambda c: _f((c.get("quality") or {}).get(m), 6) if c else "-"   # noqa: E731
            L.append("| %s | %s | %s | %s%s | %s | %s | %s |" % (
                races[rid]["family"], races[rid]["lane"], races[rid]["dataset"], m,
                (" (%s)" % QUALITY_NOTE[m]) if m in QUALITY_NOTE else "",
                q(fast), q(ident),
                "; ".join("%s %s" % (c["arm"], q(c)) for c in others + opps) or "-"))
    L.append("")
    L.extend(INFER.render_glance(_bb(), races))
    L.extend(render_neural_headline(races))

    for fam in FAMILIES:
        fam_races = [races[r] for r in sorted(races) if races[r]["family"] == fam]
        if not fam_races:
            continue
        L.append("## %s" % {"trees": "Trees", "classical": "Classical",
                             "classical2": "Classical, wave 2", "neural": "Neural",
                             "algos": "Algorithm expansion"}[fam])
        L.append("")
        for rr in fam_races:
            rc = rr.get("cells") or []
            shape = next((c.get("shape") for c in rc if c.get("shape")), None)
            if fam == "neural":
                L.append("### %s / %s (neural shape %s: %s)" % (
                    rr["lane"], rr["dataset"], _f(rr.get("shape") or "full"), _f(shape)))
            else:
                L.append("### %s / %s (rows %s, shape %s)" % (rr["lane"], rr["dataset"],
                                                             rows_tag(rr["rows"]) if "rows" in rr else "unrecorded", _f(shape)))
            L.append("")
            rh = rr.get("host") or {"hostname": (box.get("host") or {}).get("hostname")}
            L.append("race: %s, driver rc %s, log `%s`, ran on %s%s" % (
                rr.get("status"), rr.get("rc"), rr.get("log"), _f(rh.get("hostname")),
                " (pod %s)" % rh["pod_id"] if rh.get("pod_id") else ""))
            L.append("")
            hl = neural_headline(rr)
            if hl is not None:
                L.append("headline: %s" % headline_text(hl))
                L.append("")
            # Andrew 2026-10-10: every row names its exact hardware and version; never mix GPU models in a column.
            L.append("| arm | library | device | hardware | version | mode | median ms | min..max ms | rounds | "
                     "ours IDENTICAL / arm | ours FAST / arm | " + CLOCK_HEADER + " | peak host MB | "
                     "peak GPU MB | quality | hash stable | comparability | installed_wheel | "
                     "status |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|" + "---|" * CLOCK_COLUMNS
                     + "---|---|---|---|---|---|---|")
            for c in rc:
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | "
                         "%s | %s | %s |" % (
                             _arm_label(c), c["library"], c["device"], _f(c.get("hardware")),
                             _f(c.get("version")), c["mode"],
                             _f(c["median_ms"]),
                             "%s..%s" % (_f(c["min_ms"]), _f(c["max_ms"]))
                             if c["min_ms"] is not None else "-",
                             c["rounds"],
                             ratio_text(c, "ratio_ours_identical_over"),
                             ratio_text(c, "ratio_ours_fast_over"),
                             clock_cells(c),
                             _f(c.get("peak_host_mb")), _f(c.get("peak_gpu_mb")),
                             _q(c.get("quality")), _f(c.get("hash_stable")),
                             clean(c.get("verdict")), clean(c.get("installed_wheel", "-")),
                             clean(status_text(c)) + (" (%s)" % clean(c["source"])
                                                      if c.get("source") else "")))
            L.extend(render_calls(rc))
            L.extend(render_memory_methods(rc))
            lc = rr.get("lane_config") or {}
            if lc:
                L.append("")
                L.append("settings: %s. Rows%s: %s. Timed: %s." % (
                    clean(lc.get("params")),
                    " (the full board; this run caps them at --rows %s)" % rr["rows"] if rr.get("rows") else "",
                    clean(lc.get("rows")), clean(lc.get("timed"))))
                for mm in lc.get("mismatches") or []:
                    L.append("")
                    L.append("mismatch: %s" % clean(mm))
            if rr.get("fit_verdict_line"):
                L.append("")
                L.append("FSPEED-FIT-VERDICT: `%s`" % clean(rr["fit_verdict_line"]))
            src = next((c.get("settings", {}).get("config") for c in rr.get("cells") or []
                        if c.get("settings", {}).get("config")), None)
            if src:
                L.append("")
                L.append("config: %s" % clean(src if isinstance(src, str) else
                                              "%s, %s (%s)" % (src.get("harness"), src.get("entry"),
                                                               src.get("url"))))
            L.extend(render_params(rr))
            L.extend(INFER.render_race(_bb(), rr))
            L.append("")
    L.append("## Not covered by this board")
    L.append("")
    vendor = (gpu.get("vendor") or cfg.get("vendor"))
    L.append("- Classical, wave 2: RadiusNeighbors, the preprocessing scalers, HDBSCAN's "
             "prediction data, Cholesky and the parallel_* and Distributed* wrappers are "
             "public and not raced here; taxi-derived time series are not used (the ARIMA "
             "and ExponentialSmoothing lanes fit seeded synthetic series, as the repo's own "
             "ARIMA quality work does).")
    for why in MORE.NOT_PLANNED.get(vendor, []):
        L.append("- Classical, wave 2, not planned on this vendor: %s" % clean(why))
    for why in INFER.NOT_COVERED:
        L.append("- %s" % clean(why))
    for why in cpu_not_covered(cfg):
        L.append("- %s" % clean(why))
    for why in NEURAL.NOT_COVERED:
        L.append("- Neural: %s" % clean(why))
    for why in NEURAL.NOT_PLANNED.get(vendor, []):
        L.append("- Neural, not planned on this vendor: %s" % clean(why))
    L.append("")
    return "\n".join(L) + "\n"


def headline_text(hl):
    def side(prec):
        h = hl.get(prec)
        if not h:
            return "ours IDENTICAL / torch %s: - (no completed torch %s arm)" % (prec, prec)
        return "ours IDENTICAL / torch %s (%s, %s ms) = %s" % (prec, h["arm"], _f(h["ms"]), _f(h["ratio"], 3))
    return clean("%s; fp32 twin: %s. Note: %s." % (side("bf16"), side("fp32"), hl["note"]))


def render_neural_headline(races):
    """The neural headline table: one row per neural race, ours IDENTICAL against torch's fastest bf16 arm
    (the headline) and its fastest fp32 arm (the fp32 twin, the second column). Empty for a board with no
    neural race."""
    rows = []
    for rid in sorted(races):
        hl = neural_headline(races[rid])
        if hl is None:
            continue
        b, f = hl.get("bf16") or {}, hl.get("fp32") or {}
        rows.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            clean(races[rid].get("lane")), clean(races[rid].get("dataset")), _f(hl.get("ours_ms")),
            "%s (%s)" % (_f(b.get("ms")), clean(b["arm"])) if b else "-", _f(b.get("ratio"), 3),
            "%s (%s)" % (_f(f.get("ms")), clean(f["arm"])) if f else "-", _f(f.get("ratio"), 3),
            clean(IDENTITY_TAX_NOTE) if b else "no torch bf16 arm on this lane"))
    if not rows:
        return []
    return ["", "## Neural headline: ours IDENTICAL against torch bf16", "",
            "What customers run is torch in bf16. The headline divides our IDENTICAL median by torch's fastest "
            "bf16 arm (eager or compile, the lower stored median); the fp32 twin (torch's fastest fp32 arm) is "
            "the second column. Per-arm ratios stay in each race's table below.", "",
            "| lane | dataset | ours IDENTICAL ms | torch bf16 ms (fastest arm) | ours / torch bf16 | "
            "torch fp32 twin ms (fastest arm) | ours / torch fp32 | note |",
            "|---|---|---|---|---|---|---|---|"] + rows + [""]


def render_memory_methods(cells):
    """One line per distinct (host method, GPU method) pair, naming the arms."""
    groups = {}
    for c in cells:
        m = c.get("memory") or {}
        key = (m.get("host_method") or "not sampled", m.get("gpu_method") or "not sampled")
        groups.setdefault(key, []).append(c["arm"])
    if not groups or set(groups) == {("not sampled", "not sampled")}:
        return []
    out = []
    for (host, gpu), arms in groups.items():
        out.append("")
        out.append("memory, %s: host %s; GPU %s" % (", ".join(arms), clean(host), clean(gpu)))
    return out


def cpu_not_covered(cfg):
    """The board's 'Not covered' lines for the CPU arm and for memory."""
    out = []
    out.append("Our CPU: never raced or reported; the board races only our GPU (Andrew, Oct 2 "
               "2026). The host column gives same-bits digests only (lq ID).")
    lanes = sorted(l for l in NEURAL_LANES if NEURAL.DEVICE_OF.get(l) == "cpu")
    if lanes:
        out.append("Neural, not planned: %s: ours runs the CPU binding, and our CPU is never "
                   "raced, in no numeric mode (the Apple FAST neural tier is the GPU lanes "
                   "only)." % ", ".join(lanes))
    out.append("Memory: GPU memory on Apple has no per-process counter (Metal buffers are inside "
               "the host footprint); the trees driver runs every arm in one process, so its GPU "
               "figure is the process total; a figure taken at the round's end misses a buffer "
               "freed inside the round; inference cells carry memory only on the classical lanes.")
    return out


def write_board(out, result):
    with open(os.path.join(out, "BOARD.md"), "w") as fh:
        fh.write(render_board(result))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# The smoke check: every planned race, small, must produce a time, a quality
# and a MATCHED parameter check on every arm before a full board may start
# ---------------------------------------------------------------------------

SMOKE_SCHEMA = "mojolearn-bench-board-smoke/1"
#: the per-step bound in a smoke run (warm-up, round, trees arm budget), seconds
SMOKE_STEP_S = 300
SMOKE_ROWS = 2000
#: The board and driver files a smoke result vouches for (with the vendor).
SMOKE_FILE_GLOBS = ("tools/bench_board*.py", "tools/speed_gbdt_arm.py", "tools/board_pairing.py",
                    "tools/classical_two_datasets.py", "bench/speed/forest_speed_arm.py")
#: Arms the plan races although they refuse by name on that vendor. A smoke
#: race passes with such an arm only when its cell is a named REFUSED(...).
#: (vendor glob, race key glob family/lane/dataset, arm glob, why)
PLANNED_REFUSALS = [
    # FAIRNESS FIX (2026-10-13 audit): the tree driver refuses CPU LightGBM
    # for the same algorithm/settings reasons as CUDA, but the smoke table
    # named only CUDA. CPU fallback smoke therefore reported a missing probe.
    # This does not apply to the algos/dart arms, which have a real library path.
    ("*", "trees/*", "lightgbm-cpu",
     "the driver refuses every LightGBM tree arm by name (tools/speed_gbdt_arm.py lightgbm_arms "
     "MIN-CHILD / ROW-SAMPLING / CATEGORICAL-ALGORITHM, lightgbm_rank_arms DIFFERENT-ALGORITHM)"),
    # smoke-fixes (2026-10-14; trees/gbdt-lossguide/taxi): the reason named the old refusal; since the
    # 2026-10-13 audit the driver refuses every LightGBM tree arm by name whatever the build.
    # FAIRNESS FIX (2026-10-30; AMD trees/gbdt-lossguide/taxi refused the whole race with "missing parameter/version
    # probe: lightgbm-cuda" once AMD's ROCm LightGBM joined the AMD roster): the refusal is the driver's, by name, on
    # every vendor that lists the arm (NVIDIA, and AMD with ROCm LightGBM), so it is planned on both; Apple has
    # no CUDA/ROCm LightGBM arm, so an Apple refusal stays unplanned.
    ("nvidia", "trees/*", "lightgbm-cuda",
     "the driver refuses every LightGBM tree arm by name (tools/speed_gbdt_arm.py lightgbm_arms "
     "MIN-CHILD / ROW-SAMPLING / CATEGORICAL-ALGORITHM, lightgbm_rank_arms DIFFERENT-ALGORITHM): "
     "LightGBM 4.7.0 aborts at the lanes' min_child_samples 1 and min_child_weight 0"),
    ("amd", "trees/*", "lightgbm-cuda",
     "the driver refuses every LightGBM tree arm by name (tools/speed_gbdt_arm.py lightgbm_arms "
     "MIN-CHILD / ROW-SAMPLING / CATEGORICAL-ALGORITHM, lightgbm_rank_arms DIFFERENT-ALGORITHM): "
     "LightGBM 4.7.0 aborts at the lanes' min_child_samples 1 and min_child_weight 0"),
    ("amd", "*", "xgboost-gpu",
     "the pinned XGBoost wheel is CUDA; the image carries no ROCm build"),
    ("nvidia", "classical2/spectral*", "cuml-gpu",
     "cuML SpectralClustering / SpectralEmbedding are absent from the pinned cuML 26.8.0"),
]
#: Race keys whose arms produce no comparable output (a random mask), so a
#: smoke pass needs a time but no quality value.
QUALITY_EXEMPT = ("algos/dropout2d/*",)


def smoke_files_sha256(repo=REPO):
    return _box_once(("smoke_files_sha256", os.path.abspath(repo)), lambda: _smoke_files_sha256(repo))


def _smoke_files_sha256(repo=REPO):
    import glob
    h = hashlib.sha256()
    for pat in SMOKE_FILE_GLOBS:
        for path in sorted(glob.glob(os.path.join(repo, pat))):
            h.update(os.path.relpath(path, repo).encode())
            h.update(sha256_file(path).encode())
    return h.hexdigest()


def smoke_key(race):
    """family/lane/dataset: the same race in a smoke run and a full run."""
    return "%s/%s/%s" % (race["family"], race["lane"], race.get("dataset", ""))


def shard_races(races, shard):
    """'i/n': the i-th of n round-robin shares of the races, ordered by race id."""
    try:
        i, n = (int(x) for x in shard.split("/"))
    except (AttributeError, ValueError):
        raise SystemExit("--shard wants i/n (1 <= i <= n), got %r" % (shard,))
    if not 1 <= i <= n:
        raise SystemExit("--shard wants i/n (1 <= i <= n), got %r" % (shard,))
    ordered = sorted(races, key=lambda r: r["id"])
    return [r for k, r in enumerate(ordered) if k % n == i - 1]


def select_race_ids(races, spec):
    """--race-ids: keep exactly the listed race ids (a comma list, or @FILE holding a JSON list or one id per
    line). An id the plan does not hold is refused by name, never dropped silently (preflight smoke,
    2026-10-14: one board process audits a whole campaign manifest instead of one process per recipe)."""
    if spec.startswith("@"):
        text = open(spec[1:]).read()
        try:
            wanted = json.loads(text)
        except ValueError:
            wanted = [line.strip() for line in text.splitlines() if line.strip()]
    else:
        wanted = [x.strip() for x in spec.split(",") if x.strip()]
    if not isinstance(wanted, list) or not wanted:
        raise SystemExit("--race-ids wants a nonempty list of race ids")
    by_id = {r["id"]: r for r in races}
    unknown = [rid for rid in wanted if rid not in by_id]
    if unknown:
        raise SystemExit("--race-ids: not in this plan: " + ", ".join(sorted(unknown)))
    return [by_id[rid] for rid in dict.fromkeys(wanted)]


def select_opponent_arms(races, spec):
    """Narrow an opponents-only job to the arms whose evidence needs renewal.

    Kept opponent measurements retain their original machine/store keys; this
    selector schedules missing arms without pretending old records ran here.
    """
    wanted = {name.strip() for name in spec.split(',') if name.strip()}
    available = {arm for race in races for arm in race['opponents']}
    if not wanted or wanted - available:
        raise SystemExit('--opponent-arms: name opponents in the selected race plan: '
                         + ', '.join(sorted(wanted - available)))
    selected = []
    for race in races:
        if race['our_arms']:
            raise SystemExit('--opponent-arms requires --opponents-only')
        opponents = [arm for arm in race['opponents'] if arm in wanted]
        if opponents:
            selected.append(dict(race, opponents=opponents, arms=list(opponents)))
    return selected


#: FAIRNESS FIX (2026-10-30): (race key glob, arm glob) the "trees/*" LightGBM rows above no longer cover:
#: the driver builds LightGBM on gbdt-lossguide (tools/speed_gbdt_arm.py lightgbm_arms, paired with
#: `ours-gain0`), so a missing probe or a refusal there is a failure, never a planned refusal.
PLANNED_REFUSAL_EXEMPT = [("trees/gbdt-lossguide/*", "lightgbm-*")]


def _planned_refusal(vendor, key, arm):
    import fnmatch
    if any(fnmatch.fnmatch(key, kg) and fnmatch.fnmatch(arm, ag) for kg, ag in PLANNED_REFUSAL_EXEMPT):
        return None
    for v, kg, ag, why in PLANNED_REFUSALS:
        if fnmatch.fnmatch(vendor, v) and fnmatch.fnmatch(key, kg) and fnmatch.fnmatch(arm, ag):
            return why
    return None


def _evidence_failure_text(rec):
    """Why the evidence seal failed this record (tools/bench_board_evidence.py seal sets `evidence_failure`, not
    `failure`), with the first missing items of each incomplete own cell, or None.

    0.8.66 AMD measurement smoke: classical2/ets, classical2/ivf (istella, taxi) and trees/gbdt-categorical/taxi
    reported only "status failed" (rc 0): the seal's "incomplete worker evidence" and its missing list stayed on
    the box."""
    why = rec.get("evidence_failure")
    if not why:
        return None
    gaps = []
    for field in ("cells", "infer_cells"):
        for c in rec.get(field) or []:
            missing = (c.get("measurement") or {}).get("missing") or []
            if c.get("status") == "ok" and missing:
                gaps.append("%s %s: %s" % (c.get("arm"), "infer" if field == "infer_cells" else "fit",
                                           ", ".join(str(m) for m in missing[:4])))
    return why + ("; missing " + " | ".join(gaps[:3]) if gaps else "")


def preflight_dropped(result, race_id):
    """The preflight record of a race the plan audit kept from running ({"status", "problems", ...}), or None."""
    for field in ("failed_preflight_recipes", "skipped_recipes"):
        rec = (result.get(field) or {}).get(race_id)
        if rec is not None:
            return dict(rec, status=rec.get("status") or ("FAILED" if field.startswith("failed") else "REFUSED"))
    return None


def smoke_verdict(race, rec, vendor, preflight=None):
    """[(arm, reason)] of what keeps this race from passing ([] = PASS). `preflight` is the race's record in
    failed_preflight_recipes / skipped_recipes (preflight_dropped) when the plan audit kept it from running.

    SMOKE-NOT-RUN FIX (2026-11-13, candidate 4c2340386abc): a race dropped by the preflight had no record and was
    reported as "arm=- not run" on ten paper rows on both vendors; its preflight problems (with the driver's own
    refusal line, probe_refusals) are now the reason. "not run" is left only for a race nothing ever reached."""
    import fnmatch
    if rec is None:
        if preflight is not None:
            problems = [str(p) for p in preflight.get("problems") or []] or ["no problem recorded"]
            # the driver's refusal first: it names the cause the generic "missing probe" lines only imply
            problems.sort(key=lambda p: not p.startswith("probe refused "))
            return [("-", "preflight %s: %s" % (preflight.get("status"), "; ".join(problems[:4])[:600]))]
        return [("-", "not run")]
    fails = []
    # Resume/review may reconstruct the plan; use the retained actual binding
    # witness rather than assuming a fresh plan proved support or absence.
    capability_race = dict(race, capability_probes=rec.get("capability_probes") or race.get("capability_probes") or {})
    unsupported = unsupported_our_arms(capability_race)
    all_unsupported = bool(race.get("our_arms")) and set(race["our_arms"]) <= set(unsupported)
    if rec.get("status") == "unsupported" and all_unsupported:
        cells = {c.get("arm"): c for c in rec.get("cells") or []}
        if rec.get("unsupported_arms") != unsupported or any(
                cells.get(a, {}).get("status") != reason or cells[a].get("median_ms") is not None
                for a, reason in unsupported.items()):
            return [("-", "missing explicit unsupported capability record")]
        return []
    if rec.get("status") != "done":
        why = rec.get("failure") or _evidence_failure_text(rec)
        fails.append(("-", "status %s%s" % (rec.get("status"), (": " + str(why)) if why else "")))
    if rec.get("params_check") != "MATCHED":
        fails.append(("-", "BOARD-PARAMS %s" % rec.get("params_check")))
    key = smoke_key(race)
    cells = {c.get("arm"): c for c in rec.get("cells") or []}
    exempt = any(fnmatch.fnmatch(key, g) for g in QUALITY_EXEMPT)
    skipped = set(rec.get("skipped_opponents") or []) & set(race.get("opponents") or [])
    for arm in race["arms"]:
        if arm in skipped:
            continue
        c = cells.get(arm)
        if c is None:
            fails.append((arm, "no cell"))
            continue
        status = str(c.get("status"))
        if arm in unsupported and status == unsupported[arm] and c.get("median_ms") is None:
            continue
        why = _planned_refusal(vendor, key, arm)
        if why and status.startswith("REFUSED"):
            continue
        if status != "ok":
            fails.append((arm, "status %s" % status[:200]))
            continue
        if not isinstance(c.get("median_ms"), (int, float)):
            fails.append((arm, "no time"))
        quality = c.get("quality") or {}
        if "error" in quality:
            fails.append((arm, "quality error: " + str(quality["error"])))
        if not exempt and not any(v is not None for k, v in quality.items() if k != "error"):
            fails.append((arm, "no quality value"))
    return fails


def drop_race_scratch(out, rec, keep_evidence=False):
    """--drop-race-scratch (the release measurement smoke, 2026-11-08: its scratch filled an 80 GB pod): once a race's
    record is in board.json, its driver scratch (out/work, the scored arrays the drivers write there) and its local
    evidence directory (the per-race archives of those arrays) are deleted. The record, the logs and raw/ (the
    drivers' small JSON results) stay. Nothing outside `out` is touched. Returns the bytes freed.
    KEEP_EVIDENCE (a timed board, fb-harness 2026-11-17: the full-board job filled the 80 GB pod): only out/work goes,
    and only when the race's evidence was retained (its archive holds every work/ file the race wrote:
    bench_board_evidence seal). Why nothing in work/ is shared between races: every driver writes there only the
    files of its own race, named by lane, dataset (and shape, arm) and written during that race (the classical,
    classical2 and algos scored arrays and quality references, the neural race's input file, which a timed race
    always writes afresh: bench_board_neural.make_inputs); no driver reads a file another race wrote, and the shared
    generated inputs (the prepared blocks) live in the cache (--cache), not in work/."""
    import shutil
    root = os.path.realpath(out)
    if keep_evidence and rec.get("evidence_failure"):
        return 0
    targets = [os.path.join(root, "work")]
    if rec.get("evidence_directory") and not keep_evidence:
        targets.append(os.path.join(root, str(rec["evidence_directory"])))
    freed = 0
    for t in targets:
        t = os.path.realpath(t)
        if t == root or not t.startswith(root + os.sep) or not os.path.isdir(t):
            continue
        for dirpath, _, files in os.walk(t):
            for f in files:
                try:
                    freed += os.lstat(os.path.join(dirpath, f)).st_size
                except OSError:
                    pass
        shutil.rmtree(t, ignore_errors=True)
    return freed


def write_smoke(out, races, result, vendor, shard):
    """smoke.json and the SMOKE PASS/FAIL lines; returns the number failing."""
    verdicts = {}
    for r in races:
        fails = smoke_verdict(r, result["races"].get(r["id"]), vendor, preflight_dropped(result, r["id"]))
        verdicts[smoke_key(r)] = {"id": r["id"], "pass": not fails,
                                  "unsupported": unsupported_our_arms(r),
                                  "eligible": not (bool(r.get("our_arms")) and set(r["our_arms"]) <= set(unsupported_our_arms(r))),
                                  "failures": [{"arm": a, "reason": w} for a, w in fails]}
    bad = sorted(k for k, v in verdicts.items() if not v["pass"])
    unsupported_count = sum(not v["eligible"] for v in verdicts.values())
    eligible_count = len(verdicts) - unsupported_count
    doc = {"schema": SMOKE_SCHEMA, "created": now_utc(), "commit": repo_commit(),
           "files_sha256": smoke_files_sha256(), "vendor": vendor, "shard": shard,
           "artifact_identity": (result.get("config") or {}).get("artifact_identity"),
           "modes": sorted({m for r in races for m in r.get("our_arms", {}).values()}),
           "rows": SMOKE_ROWS, "total": len(verdicts), "eligible": eligible_count,
           "unsupported": unsupported_count,
           "passed": sum(v["pass"] and v["eligible"] for v in verdicts.values()),
           "races": verdicts}
    with open(os.path.join(out, "smoke.json"), "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    if bad:
        print("SMOKE FAIL %d/%d" % (len(bad), len(verdicts)), flush=True)
        for k in bad:
            for f in verdicts[k]["failures"]:
                print("SMOKE-FAIL %s arm=%s %s" % (verdicts[k]["id"], f["arm"], f["reason"]), flush=True)
    else:
        print("SMOKE PASS %d/%d eligible (%d unsupported, %d planned)"
              % (eligible_count, eligible_count, unsupported_count, len(verdicts)), flush=True)
    return len(bad)


def smoke_gate(out, vendor, races, extra_paths=(), artifact_identity=None):
    """None when every planned race passed a smoke run of the same board and
    driver files on this vendor (the union of every smoke.json found: the
    <out>-smoke* directories beside --out and --smoke-json), else why not."""
    import glob
    paths = list(extra_paths or ()) + sorted(glob.glob(os.path.abspath(out) + "-smoke*/smoke.json"))
    want = smoke_files_sha256()
    passed, seen = set(), []
    wanted_modes = sorted({m for r in races for m in r.get("our_arms", {}).values()})
    for p in paths:
        try:
            with open(p) as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        if doc.get("schema") != SMOKE_SCHEMA or doc.get("vendor") != vendor \
                or doc.get("files_sha256") != want:
            continue
        if doc.get("modes") is not None and doc["modes"] != wanted_modes:
            continue
        if doc.get("artifact_identity") != artifact_identity:
            continue
        seen.append(p)
        passed |= {k for k, v in (doc.get("races") or {}).items() if v.get("pass")}
    missing = sorted({smoke_key(r) for r in races} - passed)
    if not missing:
        return None
    return ("no SMOKE PASS for %d of %d planned races with these board and driver files on %s "
            "(smoke results read: %s): %s%s. Run `tools/bench_board.py --smoke --out %s` (or its "
            "--shard halves) first, or pass --no-smoke-gate."
            % (len(missing), len({smoke_key(r) for r in races}), vendor, ", ".join(seen) or "none",
               ", ".join(missing[:12]), " ..." if len(missing) > 12 else "", out))


def build_parser():
    p = argparse.ArgumentParser(prog="bench_board", description=__doc__.split("\n")[0])
    p.add_argument("--out", default=None, help="the run's result directory (resumable)")
    p.add_argument("--vendor", default="auto", choices=("auto",) + VENDORS)
    p.add_argument("--modes", default=None,
                   help="the modes our arms run (default Apple: fast,identical; others: identical; `fast` alone off Apple "
                        "runs the one `ours` arm fast)")
    p.add_argument("--families", default=",".join(FAMILIES))
    # 2026-11-23 (Andrew): the composed-model consistency rows. AD HOC ONLY: nothing runs this on a schedule or at a
    # release; it runs when Andrew asks for it and someone types the flag.
    p.add_argument("--composed", action="store_true",
                   help="plan only the composed-model consistency rows (bench_board_neural.ROW_CLASS) that have no "
                        "stored cell or whose modules' source changed; the routine board never plans them")
    p.add_argument("--composed-store", default=os.path.join(REPO, "bench", "results", "composed_rows.jsonl"),
                   help="the stored composed-row cells (JSONL: lane, status, modules_source_sha256, ...)")
    p.add_argument("--lanes", default=None, help="comma list; default every lane of the families")
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--rows", default="full",
                   help="full (default) or a row cap for a smoke test (the board says SMOKE)")
    p.add_argument("--neural-shape", default="full", choices=NEURAL_SHAPES,
                   help="neural family shape: full (the board; the 20.45 M-parameter LM "
                        "control shape, 4096^3 GEMM, L2048 blocks), small (a smoke; the board "
                        "says SMOKE) or target (the 162.15 M-parameter LM shape; LM lanes only). "
                        "--rows does not apply to neural lanes")
    p.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS,
                   help="timed rounds after one warm-up (default 1)")
    p.add_argument("--evidence-local-only", action="store_true",
                   help="retain evidence locally for an offline smoke; full measurements require verified R2 retention")
    p.add_argument("--mojolearn-version", default=None, help="pip install mojolearn==<V>")
    p.add_argument('--candidate-wheel', action='append', help='explicit unpublished core/vendor artifact; repeat for each required wheel')
    p.add_argument('--candidate-source-commit', help='full frozen source SHA required with candidate wheels')
    p.add_argument("--mojolearn-wheel", default=None,
                   help="install this wheel file instead of downloading one (sha256 recorded)")
    p.add_argument("--wheel-manifest", default=None,
                   help="PyPI wheel manifest (tools/pypi_wheel_install.py); timing refuses unless ours "
                        "loads from its files, and every cell records it. A GPU box installing "
                        "--mojolearn-version writes <out>/wheel-manifest.json itself")
    p.add_argument("--host-probe", default=os.environ.get("MOJOLEARN_HOST_PROBE") or None,
                   help="tools/ops/host_probe.py JSON of this box (default $MOJOLEARN_HOST_PROBE): stored as "
                        "box.host_probe and its host_id in every race's host record, so tools/paper_compare.py "
                        "compares a time only with a time from the same box (AGENTS.md, 2026-11-14)")
    p.add_argument("--cache", default=None,
                   help="venv, wheel download and classical blocks (default <out>/cache; "
                        "a leg puts it outside the fetched directory)")
    p.add_argument("--venv", default=None, help="venv to create or reuse (default <cache>/venv)")
    p.add_argument("--python-env", default=None,
                   help="use this existing interpreter instead of a venv")
    p.add_argument("--base-python", default=sys.executable,
                   help="interpreter that creates the venv (default: this one)")
    p.add_argument("--system-site-packages", action="store_true",
                   help="venv sees the image's packages (the CUDA or ROCm torch on a rented box)")
    p.add_argument("--skip-install", action="store_true",
                   help="install nothing; the interpreter already holds mojolearn and the opponents")
    p.add_argument("--ours-install-only", action="store_true",
                   help="ours-only board: install our wheels plus scikit-learn and pandas, no opponent stack")
    p.add_argument("--install-only", action="store_true",
                   help="make the venv, install, check the wheel and our GPU set, print BOARD-INSTALL and exit")
    p.add_argument("--opponent-wheels", default=None,
                   help="offline opponent install from this staged wheel dir (tools/opponent_wheels.sh)")
    p.add_argument("--torch-spec", default=None,
                   help="pip spec for torch; default per vendor: Apple torch==2.13.0, AMD "
                        "torch==2.13.0+rocm7.1 (PyTorch ROCm 7.1 index; 2026-10-13 fairness "
                        "audit, was 2.6.0+rocm6.4.1), NVIDIA torch==2.13.0+cu129")
    p.add_argument("--torch-index-url", default=None)
    p.add_argument("--data-root", default=os.environ.get(
        "GBM_BENCH_DATA", os.path.join(os.path.expanduser("~"), "datasets", "gbm-bench")),
        help="GBM_BENCH_DATA: where the R2-staged taxi/istella npz caches live")
    p.add_argument("--ctd-data", default=None,
                   help="classical block dir (default <cache>/ctd-data); prep is untimed and once")
    p.add_argument("--verify-data", action="store_true", help="sha256 the dataset files too")
    p.add_argument("--arm-budget-s", type=int, default=3600,
                   help="trees: per-arm budget (MOJOLEARN_SPEED_BUDGET_S)")
    p.add_argument("--race-deadline-s", type=int, default=6 * 3600,
                   help="trees: process deadline per race (MOJOLEARN_SPEED_DEADLINE_S)")
    p.add_argument("--round-seconds", type=int, default=0,
                   help="classical per-round ceiling (0: per lane default)")
    p.add_argument("--race-round-seconds", default=None,
                   help="a JSON file whose \"round_seconds\" maps race ids to their own per-round ceiling (classical, "
                        "more, algos, neural): tools/measure_owed.py writes it for an A/B arm capped at a stored base "
                        "time; a round that reaches it stops and the cell records the timeout")
    p.add_argument("--nice", type=int, default=0)
    p.add_argument("--loop-cap", type=loop_cap_arg, default=None, metavar="off|table|K",
                   help="A/B LOOP MODE (tools/ab_loop.py): full-size data with the iteration cap of "
                        "tools/ab_loop_caps.tsv (table) or K on every valid lane, set through the estimator's public "
                        "parameter on our arms; the cells record the loop region per executed iteration. Off by "
                        "default (the whole operation, as before)")
    p.add_argument("--skip-failed", action="store_true",
                   help="on resume, do not retry races that failed (default: retry them)")
    p.add_argument("--no-infer", action="store_true",
                   help="time training only: skip the inference cells (trees, and the classical "
                        "kmeans/pca/ols/svc lanes) that are timed after each race's fit rounds")
    p.add_argument("--no-cpu-arm", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--rerun", default=None,
                   help="comma list of race id prefixes (e.g. trees/rf/,trees/et/) to run again "
                        "although done; the old record is kept under `superseded`")
    p.add_argument("--rerun-before", default=None,
                   help="with --rerun: only races that finished before this UTC time "
                        "(ISO, e.g. 2026-09-29T13:00:00Z)")
    p.add_argument("--opponent-store", default=None,
                   help="the opponent store, JSONL (default <out>/../opponent-store.jsonl): an "
                        "opponent already measured for the same key is not run again; its stored "
                        "cell joins the race (tools/bench_board_store.py)")
    p.add_argument("--retime-opponents", action="store_true",
                   help="measure every opponent again (and store the new measurement); "
                        "implies --with-opponents")
    p.add_argument("--gpu-opponents-only", action="store_true",
                   help="remove all CPU opponents, including fallback opponents where no GPU library exists")
    p.add_argument("--prep-only", action="store_true",
                   help="with --preflight-only: run the selected races' untimed block prep and stop (the campaign "
                        "smoke stages all data once)")
    p.add_argument("--preflight-only", action="store_true",
                   help="construct and audit the selected arms and retain the report; no warmups, fits or scored rounds")
    p.add_argument("--preflight-scorer", action="store_true",
                   help="with --preflight-only: also run each race's quality-scorer preflight in the parameter "
                        "probe (untimed; the heavy algos references are deferred to the timed race) and refuse "
                        "the race when it fails (tools/gpu_gap_campaign.py --smoke)")
    p.add_argument("--box-checked", default=None, metavar="RECEIPT",
                   help="with --preflight-only: the wheel and GPU-set checks already passed once on this box "
                        "(tools/gpu_gap_campaign.py --smoke names its smoke.json); skip repeating them")
    p.add_argument("--measurement-source", default=None, metavar="JSON",
                   help="with --preflight-only: reuse this retained source snapshot {source, inventory} "
                        "(tools/gpu_gap_campaign.py --smoke writes it once)")
    p.add_argument("--inputs", default="datasets", choices=("datasets", "synthetic"),
                   help="with --smoke: synthetic stages no data: every race named on the verify fixture in "
                        "--inputs-map runs on the identity verification's fixture `base`, every dataset loader on a "
                        "file generated on the box in its own schema (tools/smoke_inputs.py); the timed board always "
                        "reads its datasets")
    p.add_argument("--inputs-map", default=None, metavar="JSON",
                   help="with --inputs synthetic: {race id: {input, verify_lanes, files}} "
                        "(tools/release_measurement_smoke.py smoke_inputs)")
    p.add_argument("--drop-race-scratch", action="store_true",
                   help="delete each race's driver scratch (work/) once its record is written to board.json; with "
                        "--smoke also its local evidence directory (the smoke judges the record only). A timed board "
                        "keeps its evidence, and its work/ when the evidence was not retained")
    p.add_argument("--race-ids", default=None, metavar="IDS|@FILE",
                   help="keep exactly these planned race ids (comma list or @file); unknown ids are refused")
    p.add_argument("--retime-cpu-opponents", action="store_true", help="fresh CPU opponents for this harness; GPU opponents stay missing-only")
    p.add_argument("--opponents-only", action="store_true", help="run missing or failed opponent cells only; never run our arms")
    p.add_argument("--opponent-arms", help="with --opponents-only: comma-separated opponent arms to run in the selected races")
    p.add_argument("--with-opponents", action="store_true",
                   help="also race the opponents the store does not hold (default: our GPU "
                        "arm(s) only; stored opponent cells still join the race)")
    p.add_argument("--invalidate-memory", default=None, metavar="PREFIXES",
                   help="before the run (or alone with --render-only): in the finished races whose "
                        "id starts with one of these (comma list, or all), withdraw every GPU memory "
                        "figure a non-torch arm read from torch's allocator; needs "
                        "--invalidate-reason and --invalidate-fixed-at")
    p.add_argument("--invalidate-reason", default=None)
    p.add_argument("--invalidate-arm", action="append", default=[], metavar="ARM",
                   help="before the run (or alone with --render-only): mark every finished cell "
                        "of this arm REFUSED(--invalidate-arm-reason), times withdrawn and ratios "
                        "recomputed, for an arm that did not run what its name says (repeatable)")
    p.add_argument("--invalidate-arm-reason", default=None)
    p.add_argument("--invalidate-fixed-at", default=None, metavar="COMMIT")
    p.add_argument("--backfill-store", default=None, metavar="BOARD_JSON",
                   help="import the opponent cells of an existing board.json into the store, "
                        "print how many were imported and skipped, and exit")
    p.add_argument("--artifact-manifest", help="pin installed numerical artifacts and require actual worker path receipts; mandatory for forced PTX")
    p.add_argument("--smoke", action="store_true",
                   help="the measurement check: every planned race at --rows %d, one round, the "
                        "small neural shape, into <out>-smoke (never the board's own directory), "
                        "no opponent store; writes smoke.json and prints SMOKE PASS n/n or SMOKE "
                        "FAIL k/n (exit 1)" % SMOKE_ROWS)
    p.add_argument("--shard", default=None, metavar="I/N",
                   help="run the I-th of N round-robin shares of the planned races (by race id), "
                        "so two boxes can run halves")
    p.add_argument("--smoke-json", action="append", default=[],
                   help="a smoke.json the gate reads besides <out>-smoke*/smoke.json (repeatable; "
                        "e.g. another box's shard)")
    p.add_argument("--no-smoke-gate", action="store_true",
                   help="start a full board without a SMOKE PASS for every planned race (recorded "
                        "in board.json as overridden)")
    p.add_argument("--guarded-smoke-override-reason", default=None,
                   help="explicit operator reason for skipping smoke on an artifact-guarded full run; runtime provenance remains mandatory")
    p.add_argument("--dry-run", action="store_true", help="print the plan and run nothing")
    p.add_argument("--render-only", action="store_true", help="re-render BOARD.md from board.json")
    p.add_argument("--tree-driver", default=os.path.join(REPO, "bench", "speed", "forest_speed_arm.py"),
                   help=argparse.SUPPRESS)
    p.add_argument("--classical-driver", default=os.path.join(HERE, "classical_two_datasets.py"),
                   help=argparse.SUPPRESS)
    p.add_argument("--more-driver", default=os.path.join(HERE, "bench_board_more.py"),
                   help=argparse.SUPPRESS)
    p.add_argument("--more-data", default=None,
                   help="classical2 block dir (default <cache>/more-data); prep is untimed and once")
    p.add_argument("--neural-driver", default=os.path.join(HERE, "bench_board_neural.py"),
                   help=argparse.SUPPRESS)
    p.add_argument("--algos-driver", default=os.path.join(HERE, "bench_board_algos.py"),
                   help=argparse.SUPPRESS)
    p.add_argument("--algos-data", default=None,
                   help="algos block dir (default <cache>/algos-data); prep is untimed and once")
    p.add_argument("--fixtures-venv", default=None, metavar="DIR",
                   help="make the neural-layer fixtures our arm reads on the algos layer lanes (untimed, before "
                        "any probe) with a CPU-torch venv at DIR (made once, shared under a lock); without it a "
                        "box with no fixture set refuses those races by name")
    return p


_DRIVER_KEY = {"trees": "tree_driver", "classical": "classical_driver", "classical2": "more_driver",
               "neural": "neural_driver", "algos": "algos_driver"}


def _driver_has_params_check(ctx, family):
    """Does this family's driver call tools/bench_board_params.py? A finished
    race whose record has no MATCHED check is run again once it does, so every
    race on the board ends up checked (2026-09-29: same seed, same tuning
    parameters, enforced). Only the driver this run uses is read: the
    trees driver (bench/speed/forest_speed_arm.py) calls the check itself, and
    reading tools/speed_gbdt_arm.py beside it made a driver without the check
    (a stub, an older driver) rerun its finished races on every resume."""
    paths = [ctx.get(_DRIVER_KEY.get(family, ""), "")]
    for p in paths:
        try:
            with open(p, errors="replace") as fh:
                if "bench_board_params" in fh.read():
                    return True
        except OSError:
            pass
    return False


def _rerun_wanted(args, race_id, prev):
    """--rerun: a finished race whose id starts with one of the prefixes and
    that finished before --rerun-before (UTC, ISO) runs again. The earlier
    record is kept under `superseded` in board.json. The time bound makes a
    resumed rerun job skip the races it already reran."""
    if not args.rerun:
        return False
    if not any(race_id.startswith(p.strip()) for p in args.rerun.split(",") if p.strip()):
        return False
    return str(prev.get("finished") or "") < (args.rerun_before or "9999")


def parse_rows(text):
    if text in (None, "", "full"):
        return None
    n = int(text)
    if n <= 0:
        raise SystemExit("--rows must be positive or 'full'")
    return n


def _csv(text, allowed, what):
    vals = [v.strip() for v in (text or "").split(",") if v.strip()]
    bad = [v for v in vals if v not in allowed]
    if bad:
        raise SystemExit("unknown %s: %s (known: %s)" % (what, ",".join(bad), ",".join(allowed)))
    return vals


def print_plan(vendor, modes, races, args, rows, data):
    s = plan_summary(races)
    print("BENCH-BOARD PLAN (dry run: nothing installed, nothing run)")
    print("vendor=%s api=%s modes=%s rounds=%d warmup=1 seed=%d rows=%s"
          % (vendor, VENDOR_API[vendor], ",".join(modes), args.rounds, SEED, rows_tag(rows)))
    if any(r["family"] == "neural" for r in races):
        print("neural: ours %s; opponents torch %s on the GPU, %s on the CPU for the "
              "*-infer lanes; shape %s (LM %s; GEMM %s)" % (
                  "FAST (ours, this box's fast set)" if fast_only_ours(modes, vendor) else
                  "IDENTICAL + FAST (ours-fast, the Apple tier)" if "fast" in modes else "IDENTICAL",
                  "/".join(NEURAL.GPU_SETTINGS[vendor]), "/".join(NEURAL.CPU_SETTINGS),
                  args.neural_shape, NEURAL.shape_text("lm-train-step", args.neural_shape),
                  "n/a (LM-only shape)" if args.neural_shape in NEURAL.LM_ONLY_SHAPES
                  else NEURAL.shape_text("gemm", args.neural_shape)))
        for why in NEURAL.NOT_PLANNED[vendor]:
            print("neural not planned: %s" % why)
    print("mojolearn=%s (from the installed wheel; %s)" % (
        args.mojolearn_version or "<--mojolearn-version>",
        "python %s" % args.python_env if args.python_env else "venv %s" % (args.venv or "<cache>/venv")))
    for idx, reqs in opponent_requirements(vendor, opponent_pins()):
        print("opponents pinned: %s%s" % (" ".join(reqs), (" (index %s)" % idx) if idx else ""))
    if vendor == "amd":                    # FAIRNESS FIX (2026-10-13 audit): hipVS on AMD
        print("hipVS (the AMD GPU k-means / kNN / IVF / CAGRA opponent, hipvs-gpu): %s (index %s; "
              "unverified at runtime)" % (" ".join(AMD_HIPVS), AMD_HIPVS_INDEX))
    ts = args.torch_spec if args.torch_spec is not None else DEFAULT_TORCH_SPEC[vendor]
    print("torch: %s%s" % (ts or "the image's own (use --system-site-packages)",
                           " (extra index %s)" % DEFAULT_TORCH_EXTRA_INDEX[vendor]
                           if args.torch_spec is None and DEFAULT_TORCH_EXTRA_INDEX.get(vendor) else ""))
    if any(r["family"] == "classical2" for r in races):
        print("classical2 opponents pinned: %s" % " ".join(MORE_PINS[vendor]))
        for why in MORE.NOT_PLANNED[vendor]:
            print("classical2 NOT PLANNED: %s" % why)
    algos = [r for r in races if r["family"] == "algos"]
    if algos:
        print("algos opponents pinned: %s%s" % (" ".join(ALGOS.PINS[vendor]), (
            " + %s (rapids index)" % " ".join(ALGOS.RAPIDS_EXTRA[vendor])
            if ALGOS.RAPIDS_EXTRA.get(vendor) else "")))
        for why in ALGOS.not_planned(vendor):
            print("algos NOT PLANNED: %s" % why)
        built = ALGOS.source_exports()
        for key in sorted({k for r in algos for k in ALGOS.r2_keys(r["lane"], r["dataset"])
                           if k.startswith("corpus/")}):
            p = ALGOS.corpus_path(key)
            print("data corpus %s %s (R2 key %s)" % ("present" if os.path.isfile(p) else "MISSING",
                                                    p, key))
    for ds, rec in data.items():
        print("data %-8s %s %s (R2 key %s)" % (ds, "present" if rec["present"] else "MISSING",
                                              rec["path"], rec["r2_key"]))
    print("")
    for r in races:
        if r["family"] == "algos":
            cls = [c for c in r["ours_class"] if c.split(".")[-1] in built or c in built]
            print("RACE %-40s arms=%s class=%s[%s] rows=%s data=%s" % (
                r["id"], ",".join("%s[%s]" % (a, r["our_arms"][a]) if a in r["our_arms"] else a
                                  for a in r["arms"]),
                "|".join(r["ours_class"]), "in source" if cls else "not built yet: SKIPPED",
                ALGOS.rows_text(r["lane"], r["rows"]),
                ",".join(ALGOS.r2_keys(r["lane"], r["dataset"])) or "seed 7"))
            continue
        print("RACE %-40s arms=%s" % (r["id"], ",".join(
            "%s[%s]" % (a, r["our_arms"][a]) if a in r["our_arms"] else a for a in r["arms"])))
    print("")
    for fam, f in sorted(s["by_family"].items()):
        print("family %-10s races=%d cells=%d" % (fam, f["races"], f["cells"]))
    print("TOTAL races=%d cells=%d eligible=%d unsupported=%d"
          % (s["races"], s["cells"], s["races"] - s["unsupported_races"], s["unsupported_races"]))
    print("our CPU: never raced (the board races only our GPU)")
    print("memory: peak_host_mb and peak_gpu_mb per arm and cell (tools/bench_board_probe.py)")
    if not args.no_infer:
        inf = {}
        for r in races:
            n = len(INFER.plan_cells(r)) if r["family"] != "algos" else (
                len(r["arms"]) if ALGOS.has_infer(r["lane"]) else 0)
            if n:
                inf[r["family"]] = inf.get(r["family"], 0) + n
        print("INFER cells=%d (%s; each arm's own model after the fit rounds; --no-infer skips)"
              % (sum(inf.values()), ", ".join("%s %d" % kv for kv in sorted(inf.items())) or "none"))


def validate_guarded_smoke_override(args, artifact_identity):
    reason = (args.guarded_smoke_override_reason or "").strip()
    if args.guarded_smoke_override_reason is not None and (not reason or not args.no_smoke_gate or args.smoke):
        raise SystemExit("bench_board: override reason requires a full run with --no-smoke-gate")
    if artifact_identity and args.no_smoke_gate and not reason:
        raise SystemExit("bench_board: guarded path comparison cannot bypass smoke without an explicit --guarded-smoke-override-reason")
    return reason or None


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.rounds < 1:
        raise SystemExit("--rounds must be >= 1")
    if args.loop_cap is not None and (args.with_opponents or args.opponents_only or args.retime_opponents
                                      or args.retime_cpu_opponents or args.gpu_opponents_only):
        # A/B LOOP MODE caps OUR arms only: an opponent timed beside a capped arm would be a broken race
        raise SystemExit("bench_board: --loop-cap is for our own A/B arms; it never runs with opponents")
    if args.smoke:
        # small and once, into its own directory, never the board's
        args.rows, args.rounds, args.neural_shape = str(SMOKE_ROWS), 1, "small"
        # a hang fails fast: at the smoke's rows anything needing minutes is already a
        # failure (the full board's 600 s steps and 1 h trees budget cost 10 min per hung
        # arm in the 2026-09-29 proof); the bound still covers a first compile
        args.round_seconds = args.round_seconds or SMOKE_STEP_S
        args.arm_budget_s = min(args.arm_budget_s, SMOKE_STEP_S)
        args.race_deadline_s = min(args.race_deadline_s, 4 * SMOKE_STEP_S)
        if not args.dry_run and not args.out:
            raise SystemExit("bench_board: --smoke needs --out (it writes <out>-smoke)")
        if args.out and not os.path.abspath(args.out).rstrip("/").endswith("-smoke"):
            args.out = os.path.abspath(os.path.expanduser(args.out)).rstrip("/") + "-smoke"

    if args.backfill_store:
        board_json = os.path.abspath(os.path.expanduser(args.backfill_store))
        store = args.opponent_store or os.path.join(os.path.dirname(os.path.dirname(board_json)),
                                                    "opponent-store.jsonl")
        imported, skipped = backfill_store(board_json, os.path.abspath(os.path.expanduser(store)))
        print("bench_board: backfill %s -> %s: imported %d opponent cells, skipped %d"
              % (board_json, store, imported, sum(skipped.values())), flush=True)
        for why, n in sorted(skipped.items(), key=lambda kv: -kv[1]):
            print("bench_board:   skipped %d: %s" % (n, why), flush=True)
        return 0

    if args.invalidate_memory:
        if not (args.out and args.invalidate_reason and args.invalidate_fixed_at):
            raise SystemExit("--invalidate-memory needs --out, --invalidate-reason and "
                             "--invalidate-fixed-at")
        iout = os.path.abspath(os.path.expanduser(args.out))
        store = os.path.abspath(os.path.expanduser(
            args.opponent_store or os.path.join(os.path.dirname(iout), "opponent-store.jsonl")))
        nb, ns = invalidate_memory(iout, args.invalidate_memory, args.invalidate_reason,
                                   args.invalidate_fixed_at, store)
        print("bench_board: --invalidate-memory %s: withdrew %d GPU memory figures on the board, "
              "corrected %d opponent-store records" % (args.invalidate_memory, nb, ns), flush=True)

    if args.invalidate_arm:
        if not (args.out and args.invalidate_arm_reason):
            raise SystemExit("--invalidate-arm needs --out and --invalidate-arm-reason")
        iout = os.path.abspath(os.path.expanduser(args.out))
        store = os.path.abspath(os.path.expanduser(
            args.opponent_store or os.path.join(os.path.dirname(iout), "opponent-store.jsonl")))
        for arm in args.invalidate_arm:
            nb, ns = invalidate_arm(iout, arm, args.invalidate_arm_reason, store,
                                    vendor=None if args.vendor == "auto" else args.vendor)
            print("bench_board: --invalidate-arm %s: refused %d cells on the board, %d opponent-store "
                  "records" % (arm, nb, ns), flush=True)

    if args.render_only:
        if not args.out:
            raise SystemExit("--render-only needs --out")
        result = load_result(os.path.join(args.out, "board.json"))
        if result is None:
            raise SystemExit("no board.json under %s" % args.out)
        write_board(args.out, result)
        print(os.path.join(args.out, "BOARD.md"))
        return 0

    vendor = detect_vendor() if args.vendor == "auto" else args.vendor
    if vendor is None:
        raise SystemExit("bench_board: no Metal, nvidia-smi or rocm-smi found; pass --vendor")
    if vendor == "nvidia" and args.system_site_packages:
        raise SystemExit("bench_board: REFUSING --system-site-packages on NVIDIA: an image's "
                         "dist-packages/nvidia/__init__.py shadows the venv's CUDA libraries and "
                         "cuML cannot load libcudf (2026-09-29). The board installs its own torch "
                         "(%s)." % DEFAULT_TORCH_SPEC["nvidia"])
    modes = modes_for(vendor, args.modes)
    families = _csv(args.families, FAMILIES, "family")
    lanes = (_csv(args.lanes, TREE_LANES + TREE_TASK_LANES + CLASSICAL_LANES + MORE_LANES
                  + NEURAL_LANES + ALGOS_LANES, "lane")
             if args.lanes else None)
    datasets = _csv(args.datasets, DATASETS, "dataset")
    rows = parse_rows(args.rows)
    races = plan_races(vendor, modes, families, lanes, datasets, rows, args.neural_shape,
                       composed=args.composed, composed_store=args.composed_store)
    if args.gpu_opponents_only:
        races = gpu_opponents_only(races, vendor)
    if args.opponents_only:
        races = [dict(r, our_arms={}, arms=list(r["opponents"])) for r in races]
    if getattr(args, "race_ids", None):
        races = select_race_ids(races, args.race_ids)
    races = select_own_arms(races)
    if args.opponent_arms:
        if not args.opponents_only:
            raise SystemExit('--opponent-arms requires --opponents-only')
        races = select_opponent_arms(races, args.opponent_arms)
    if args.shard:
        races = shard_races(races, args.shard)
    # the smoke's synthetic inputs need no dataset on the box: nothing is checked, nothing is staged
    needed, corpus_missing = data_needs(races, datasets) if set_inputs(args) == "datasets" else ([], [])
    data = data_status(os.path.abspath(os.path.expanduser(args.data_root)), needed)

    if args.dry_run:
        print_plan(vendor, modes, races, args, rows, data)
        return 0

    if not args.out:
        raise SystemExit("bench_board: --out is required (one result directory per run)")
    missing = [ds for ds, rec in data.items() if not rec["present"]]
    if missing:
        raise SystemExit(
            "bench_board: REFUSING: dataset(s) %s missing under %s. This script never downloads. "
            "Stage from R2 on the Mac that holds the credential:\n  sh tools/dataset_store.sh stage "
            "\"<ssh flags+target>\" %s\n(a remote Mac: prefix MOJOLEARN_STAGE_BOX_HOME=<its home>)"
            % (",".join(missing), args.data_root, " ".join(R2_KEYS[d] for d in missing)))
    if corpus_missing:
        raise SystemExit(
            "bench_board: REFUSING: corpus key(s) %s missing (looked in $MOJOLEARN_CORPUS_ROOT, "
            "<repo>/training, ~/r2-stage, ~/CascadeProjects/mojolearn/training and "
            "~/mojolearn-wt/*/training). This script never downloads. Stage from R2 on the Mac "
            "that holds the credential:\n  sh tools/dataset_store.sh stage \"<ssh flags+target>\" %s\n"
            "(a remote Mac: prefix MOJOLEARN_STAGE_BOX_HOME=<its home>)"
            % (",".join(corpus_missing), " ".join(corpus_missing)))
    if args.verify_data:
        data = data_status(os.path.abspath(os.path.expanduser(args.data_root)), needed, verify=True)
        bad = [d for d, r in data.items() if r.get("sha256_ok") is False]
        if bad:
            raise SystemExit("bench_board: sha256 mismatch against the manifest for %s" % ",".join(bad))

    out = os.path.abspath(os.path.expanduser(args.out))
    # THE SMOKE GATE: a full board (full rows, the full neural shape) starts only
    # after every planned race passed a smoke run of these board and driver files
    full = not args.smoke and rows is None and not (
        any(r["family"] == "neural" for r in races) and args.neural_shape != "full")
    if args.evidence_local_only and not (args.smoke or args.preflight_only or box_persisted_out(out)):
        # smoke-fixes (2026-10-14): the campaign smoke's preflight-only recipes keep their preflight archive local;
        # the campaign uploads each recipe's evidence to R2 right after the recipe, outside its 5 s timer.
        # A box-persisted run (tools/box_persist_run.sh, MOJOLEARN_BOX_PERSIST=1) whose --out lies inside the
        # persisted results dir keeps its evidence there: the wrapper uploads that dir to R2 with presigned PUTs
        # minted on the Mac, so no R2 credential is needed on the rented box (2026-10-28).
        raise SystemExit("bench_board: --evidence-local-only is for smoke, preflight-only and box-persisted runs only")
    try:
        artifact_identity = _load_tool("bench_board_provenance").identity(args.artifact_manifest)
    except (OSError, ValueError) as exc:
        raise SystemExit("bench_board: artifact guard: " + str(exc))
    guarded_smoke_override = validate_guarded_smoke_override(args, artifact_identity)
    if artifact_identity and (modes != ["identical"] or
            {"nvidia": "cuda", "amd": "hip"}.get(vendor) != artifact_identity.get("vendor", "cuda")):
        raise SystemExit("bench_board: guarded board vendor/mode must match its explicit IDENTICAL artifact identity")
    gate = None
    if full and not args.preflight_only and args.no_smoke_gate:
        gate = "overridden (--no-smoke-gate)"
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    rpath = os.path.join(out, "board.json")
    result = load_result(rpath)

    python, wheel = setup_python(args, vendor, out, os.path.join(out, "logs", "setup.log"))
    arm_python = setup_arm_venvs(args, vendor, out, os.path.join(out, "logs", "setup.log"))
    if getattr(args, "prep_only", False) and not args.preflight_only:
        raise SystemExit("bench_board: --prep-only is for --preflight-only runs")
    box_checked = bool(getattr(args, "box_checked", None)) and args.preflight_only
    if getattr(args, "box_checked", None) and not args.preflight_only:
        raise SystemExit("bench_board: --box-checked is for --preflight-only runs")
    # preflight smoke (2026-10-14): the campaign smoke checks the PyPI wheel and our GPU set ONCE per box and
    # names its receipt here; each recipe's preflight-only process then reaches its parameter probe sooner.
    # Timed runs always check both themselves.
    # FAIRNESS FIX (2026-10-13 audit), repaired 2026-10-27: skipping a
    # repeated installed-wheel check must not discard its verified identity.
    # Linux installs mojolearn-core, so dropping this record made every neural
    # smoke refuse with a missing input identity before constructing its arms.
    pypi_wheel, why = preflight_wheel_record(args, python, vendor, box_checked)
    if why:
        raise SystemExit("bench_board: REFUSING to time ours: " + why)
    if pypi_wheel:
        wheel = pypi_wheel        # with the fresh loaded-from receipt
    why = None if getattr(args, "opponents_only", False) or box_checked else gpu_set_refusal(python, vendor)
    if why:
        raise SystemExit("bench_board: REFUSING: our IDENTICAL GPU set cannot load on this %s box, "
                         "so every race would refuse our arm:\n%s" % (vendor, why))
    if getattr(args, "install_only", False):
        # ONE INSTALL PER BOX (lane measure-prep): the venv and its wheel manifest are made once; every smoke
        # shard and the timed board then take --python-env <it> --skip-install --wheel-manifest <it>
        print("BOARD-INSTALL python=%s manifest=%s source=%s sha256=%s"
              % (python, args.wheel_manifest, (wheel or {}).get("source"), (wheel or {}).get("sha256")), flush=True)
        return 0
    if artifact_identity:
        # Validate installed bytes before spending GPU time, using the exact
        # interpreter handed to workers. This is not a worker-load receipt.
        verify = subprocess.run([python, os.path.join(HERE, "bench_board_provenance.py"),
                                 "--verify", os.path.abspath(args.artifact_manifest)],
                                capture_output=True, text=True)
        if verify.returncode:
            raise SystemExit("bench_board: installed artifact guard: " + verify.stderr[-1500:])
    if wheel is None and result:
        wheel = ((result.get("box") or {}).get("mojolearn") or {}).get("wheel")
    wheel = installed_artifact_record(wheel, artifact_identity)
    ptxas = None
    if vendor == "nvidia":
        drv = _box_once(("nvidia-driver",), lambda: capture(["nvidia-smi", "--query-gpu=driver_version",
                                                              "--format=csv,noheader"]))
        try:
            if drv and int(drv.splitlines()[0].split(".")[0]) < 580 and os.access(
                    "/usr/local/cuda/bin/ptxas", os.X_OK):
                ptxas = "/usr/local/cuda/bin/ptxas"   # drivers below 580 (bench_all_ours.sh)
        except ValueError:
            pass
    ctx = {"vendor": vendor, "modes": modes, "python": python, "out": out,
           "rounds": args.rounds, "data_root": os.path.abspath(os.path.expanduser(args.data_root)),
           "ctd_data": os.path.abspath(args.ctd_data or os.path.join(cache_dir(args, out), "ctd-data")),
           "commit": repo_commit(), "mojolearn_version": args.mojolearn_version,
           "wheel": wheel, "arm_budget_s": args.arm_budget_s,
           "race_deadline_s": args.race_deadline_s, "round_seconds": args.round_seconds,
           "race_round_seconds": race_round_seconds(args.race_round_seconds),
           "loop_cap": args.loop_cap,
           "nice": args.nice, "ptxas": ptxas, "infer": not args.no_infer,
           "tree_driver": os.path.abspath(args.tree_driver),
           "classical_driver": os.path.abspath(args.classical_driver),
           "neural_driver": os.path.abspath(args.neural_driver),
           "more_driver": os.path.abspath(args.more_driver),
           "more_data": os.path.abspath(args.more_data or os.path.join(cache_dir(args, out), "more-data")),
           "algos_driver": os.path.abspath(args.algos_driver), "arm_python": arm_python,
           "algos_data": os.path.abspath(args.algos_data or os.path.join(cache_dir(args, out), "algos-data")),
           "fixtures_venv": (os.path.abspath(os.path.expanduser(args.fixtures_venv))
                             if getattr(args, "fixtures_venv", None) else None)}
    ctx["artifact_manifest"] = os.path.abspath(args.artifact_manifest) if args.artifact_manifest else None
    ctx["artifact_identity"] = artifact_identity
    box = box_fingerprint(ctx)
    probe = load_host_probe(getattr(args, "host_probe", None))
    if probe:
        box["host_probe"] = probe
    if artifact_identity:
        box["artifact_identity"] = artifact_identity
        box["artifact_hardware"] = _load_tool("bench_board_provenance").hardware_receipt(
            "cuda" if vendor == "nvidia" else "hip")
        ctx["artifact_hardware"] = box["artifact_hardware"]
    ctx["box"] = box
    ctx["capture_measurements"] = True
    ctx["scorer_preflight"] = bool(getattr(args, "preflight_scorer", False) and args.preflight_only)
    if getattr(args, "measurement_source", None):
        # preflight smoke (2026-10-14): one retained source snapshot for the whole campaign smoke instead of a
        # fresh archive and upload in every recipe's process (bench_board_evidence.begin reuses it). The
        # inventory still pins every file's bytes; a changed file is refused at seal time as before.
        if not args.preflight_only:
            raise SystemExit("bench_board: --measurement-source is for --preflight-only runs")
        with open(args.measurement_source) as fh:
            snap = json.load(fh)
        ctx["measurement_source"], ctx["measurement_inventory"] = snap["source"], snap["inventory"]
    ctx["evidence_r2"] = not args.evidence_local_only
    ctx["retime"] = args.retime_opponents
    ctx["retime_cpu_opponents"] = args.retime_cpu_opponents
    ctx["opponents_only"] = args.opponents_only
    ctx["with_opponents"] = bool(args.with_opponents or args.retime_opponents or args.opponents_only)
    ctx["store_path"] = os.path.abspath(os.path.expanduser(
        args.opponent_store or os.path.join(os.path.dirname(out), "opponent-store.jsonl")))
    ctx["data_sha"] = {}
    if args.smoke:
        ctx["store_path"] = None          # a smoke run neither reads nor writes the store

    if result is None:
        result = {"schema": SCHEMA, "created": now_utc(), "box": box, "races": {}}
    else:
        if result.get("schema") != SCHEMA:
            raise SystemExit("bench_board: %s has schema %r, not %r" % (rpath, result.get("schema"), SCHEMA))
        old, new = box_key(result.get("box") or {}), box_key(box)
        if old != new:
            raise SystemExit(
                "bench_board: REFUSING to resume %s on a different box or wheel:\n  was %s\n  now %s\n"
                "One board is one box and one set of library bytes; use a new --out."
                % (out, json.dumps(old, sort_keys=True), json.dumps(new, sort_keys=True)))
        result.setdefault("box_history", []).append({"resumed": now_utc(), "packages": box["packages"],
                                                     "boot_id": boot_id(), "kernel": platform.release() or None,
                                                     "driver": (box.get("gpu") or {}).get("driver")})
        result["box"] = box
    # every boot this board's races ran under (a job resumed after a pod restart carries two): tools/paper_compare.py
    # prints them per arm and gives no verdict across two (fb-harness, 2026-11-17)
    b_id = boot_id()
    if b_id and b_id not in result.setdefault("boot_ids", []):
        result["boot_ids"].append(b_id)
    result["config"] = {"artifact_identity": artifact_identity,
                        "harness_sha256": smoke_files_sha256(), "vendor": vendor, "modes": modes, "families": families,
                        "lanes": lanes, "datasets": datasets, "rows": rows,
                        "rounds": args.rounds, "seed": SEED, "infer": not args.no_infer,
                        "neural_shape": args.neural_shape if "neural" in families else None,
                        "smoke": (bool(rows) and rows < TREE_ROW_FLOOR
                                  and any(r["family"] != "neural" for r in races))
                                 or ("neural" in families and args.neural_shape == "small"),
                        "data": data, "data_root": ctx["data_root"],
                        # sha256 of each data file a race read (the store's data key)
                        "data_sha256": ctx["data_sha"],
                        "opponent_store": ctx["store_path"],
                        "retime_opponents": ctx["retime"],
                        "gpu_opponents_only": args.gpu_opponents_only,
                        "preflight_only": args.preflight_only,
                        "box_checked": getattr(args, "box_checked", None),
                        "opponents_only": args.opponents_only,
                        "retime_cpu_opponents": args.retime_cpu_opponents,
                        "smoke_check": bool(args.smoke), "shard": args.shard,
                        "smoke_gate": gate,
                        "guarded_smoke_override_reason": guarded_smoke_override}
    result["plan"] = [r["id"] for r in races]
    save_result(rpath, result)
    write_board(out, result)

    todo = []
    for r in races:
        if args.preflight_only:
            todo.append(r)
            continue
        prev = result["races"].get(r["id"])
        # Missing historical evidence changes publication eligibility, not the
        # operator's requested work. Never silently remeasure a completed cell.
        if prev and prev.get("status") == "done" and not _rerun_wanted(args, r["id"], prev):
            print("bench_board: skip %s (done %s)" % (r["id"], prev.get("finished")), flush=True)
            continue
        if prev and prev.get("status") == "done":
            print("bench_board: RERUN %s (done %s, before --rerun-before %s)"
                  % (r["id"], prev.get("finished"), args.rerun_before), flush=True)
            result.setdefault("superseded", []).append(prev)
        if prev and prev.get("status") == "failed":
            if args.skip_failed and not _rerun_wanted(args, r["id"], prev):
                print("bench_board: skip %s (failed earlier; --skip-failed)" % r["id"], flush=True)
                continue
            # An explicitly selected repair retries only its failed race and
            # preserves the refusal/failure receipt beside the replacement.
            result.setdefault("superseded", []).append(prev)
        todo.append(r)
    if any(r["family"] == "classical2" for r in todo):
        ensure_more_prep(ctx, todo)
    if any(r["family"] == "algos" for r in todo):
        ensure_algos_prep(ctx, todo)
        ensure_neural_fixtures(ctx, todo)
    if any(r["family"] == "neural" for r in todo):
        ensure_reference_python(ctx, todo)
    if any(r["family"] == "classical" for r in todo):
        ensure_classical_prep(ctx, todo)
    if _synthetic_on():
        # the prep's synthetic files are read into its blocks now: they go at once (a race's loader writes its own)
        import shutil
        shutil.rmtree(_smoke_inputs().synthetic_dir(), ignore_errors=True)
    if getattr(args, "prep_only", False):
        # smoke-fixes (2026-10-14): the campaign smoke stages every recipe's untimed block prep ONCE before its
        # per-recipe loop, so no recipe's 5 s check is spent preparing data
        print("bench_board: prep only (%d races); stopping before the parameter probes" % len(todo), flush=True)
        return 0
    if ctx.get("capture_measurements") and todo:
        # Audit all selected recipes before the first warm-up, not after
        # spending money on the first several hundred rows of a bad plan.
        result["preflight"] = audit_plan(ctx, todo)
        # Owner policy (2026-10-27): quietly skip refused comparisons; record
        # recipe failures and continue independent matched work. Neither gets
        # a timing cell or a fabricated pass.
        todo, skipped, failed = select_after_preflight(todo, result["preflight"])
        result["skipped_recipes"] = skipped
        result["failed_preflight_recipes"] = failed
        result["measurement_selection"] = dict(admitted=[r["id"] for r in todo],
                                               skipped=list(skipped), failed=list(failed))
        save_result(rpath, result)
    if args.preflight_only:
        return 1 if result.get("failed_preflight_recipes") else 0
    # Refused recipes must not block the smoke gate for independent admitted
    # measurements. The gate itself is unchanged and still checks every timed recipe.
    if full and todo and not args.no_smoke_gate:
        why = smoke_gate(out, vendor, todo, args.smoke_json, artifact_identity)
        if why:
            raise SystemExit("bench_board: REFUSING to start a full board: " + why)
        result["config"]["smoke_gate"] = "passed for admitted recipes (files %s)" % smoke_files_sha256()[:16]
        save_result(rpath, result)
    for i, r in enumerate(todo):
        print("bench_board: [%d/%d] %s arms=%s" % (i + 1, len(todo), r["id"], ",".join(r["arms"])),
              flush=True)
        t0 = time.time()
        rec = run_race(ctx, r)
        rec["wall_s"] = round(time.time() - t0, 1)
        result["races"][r["id"]] = rec
        _load_tool("race_fairness").apply(result)
        save_result(rpath, result)
        write_board(out, result)
        # Outside the measured operation; preserve partial/failed boards too.
        _load_tool('retain_run_summary').try_retain(
            _load_tool('retain_run_summary').retain_board, out, result, smoke=args.smoke)
        print("bench_board:   %s rc=%s %.0fs" % (rec["status"], rec["rc"], rec["wall_s"]), flush=True)
        if getattr(args, "drop_race_scratch", False):
            drop_race_scratch(out, rec, keep_evidence=not args.smoke)   # a timed board keeps its evidence
        if _load_tool("bench_board_evidence").blocks_campaign(rec):
            print("bench_board: stopped after retaining local evidence: " + rec["evidence_failure"], flush=True)
            return 1
    print("bench_board: board %s" % os.path.join(out, "BOARD.md"), flush=True)
    if args.smoke:
        code = 1 if write_smoke(out, races, result, vendor, args.shard) else 0
        _load_tool('retain_run_summary').try_retain(
            _load_tool('retain_run_summary').retain_board, out, result, smoke=True, exit_code=code)
        return code
    failed = [rid for rid, rec in result["races"].items()
              if rid in result["plan"] and rec.get("status") not in ("done", "unsupported")]
    code = 1 if failed or result.get("failed_preflight_recipes") else 0
    _load_tool('retain_run_summary').try_retain(
        _load_tool('retain_run_summary').retain_board, out, result, exit_code=code)
    return code


if __name__ == "__main__":
    sys.exit(main())
