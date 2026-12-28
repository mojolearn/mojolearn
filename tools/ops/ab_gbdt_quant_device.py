#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""tools/ops/ab_gbdt_quant_device.py -- THE NVIDIA L40S A/B OF `-D MOJOLEARN_GBDT_QUANT_DEVICE` (lane w100-gbdt-ab,
2026-12-14), the driver of tools/ops/ab_gbdt_quant_device_job.sh. Test tooling only, never product execution.

DECIDED 2026-12-15: PROMOTED. Jobs nvc1-0001..0003 on one NVIDIA L40S host (32cf01adaae2, source bfe054a002 with this
tooling; tags nvc-w100-gbdt-ab-20261215T022804Z-e5c607, nvc-w100-gbdt-ab-20261215T034117Z-7ad301,
nvc-w100-gbdt-ab-20261215T035116Z-b0d57f): 14 cases, geometric mean ratio 0.8751, mean noise floor 0.1529 (a noisy
host), slower covtype2 gbc_plain 1.098 and taxicat gb_cat 1.010, same bits, quality equal; the GPU-path rule decided
the tie. The device quantizer is the default on every GPU image; `-D MOJOLEARN_GBDT_QUANT_DEVICE_OFF` keeps the staged
path; the record is docs/apple-fast/EXPERIMENTS.md row `MOJOLEARN_GBDT_QUANT_DEVICE` (and its `_OFF` row) and the
comment beside the switch in src/gbdt/gpu_data/sym_feat_switches.mojo. This file is kept as the record of how the
measurement was made. On a tree after the promotion, `-D MOJOLEARN_GBDT_QUANT_DEVICE` is refused
(src/core/experiment_guards_trees.mojo): a new run of the owed covtype2 follow-up (that EXPERIMENTS row) builds arm A
as the default library and arm B with `-D MOJOLEARN_GBDT_QUANT_DEVICE_OFF`, which this file and the job do not do yet.

    <gbmbench python> tools/ops/ab_gbdt_quant_device.py plan [--grid lean|full]
    <gbmbench python> tools/ops/ab_gbdt_quant_device.py run --run B1|A|B2 --dataset DS --out DIR [--grid lean|full]
                                                             [--cases a,b]
    <gbmbench python> tools/ops/ab_gbdt_quant_device.py summary --rows DIR --out DIR [--arms TSV] [--samplers TSV]
                                                                 [--probe JSON]

THE SWITCH. gbdt/gpu_data/sym_feat_switches.mojo GBDT_QUANT_DEVICE (default off since df186b87a8): on, the GPU image's
GBDT trainer keeps the float columns resident once (a row-major X uploaded as handed over and transposed on the
device), the border and index builds read them in place, and the image answers XG_CAP_FIT_SLOT_X, so a model-selection
fold reaches the fit as the fold X word (core/fold_x_device.mojo). Off (arm B, the default image), the member fit of a
fold gathers the fold's rows on the HOST (gbdt/gbdt_member.mojo `_fold_op`, `member_fold_take_f32`), a C-order X is
laid out column-major on the host before the staged per-chunk upload, and a device hand-off X is read back to the host
(`_handoff_op`): host work inside a GPU fit (AGENTS.md part 2, "The GPU path"). The code says the same border kernels
and the same binarize arithmetic on both sides, and the native checks src/checks/native_tests/vdf2_gbdtcat_fold.mojo and
vdf_scope_trees4_fold.mojo assert the fold word's model text equals the host gather's byte for byte: so the two arms
are MEANT TO GIVE THE SAME MODEL BITS (audit w100a-gbdt-ab, re-read: the border build samples its rows on the device
on both arms, `border_sample_kernel`, with the same key, and arm A only reads the chunk from the resident matrix
instead of uploading it, grid_creator/gls_borders_device.mojo `use_dev`; the index is `binarize_float_feature_kernel`
on both, after the same `nan_substitute_kernel`, train.mojo `_cindex_from_device_columns` against the staged ring;
the device transpose and the fold slot move float words, no arithmetic). The summary asserts equal model and prediction hashes between the arms; a
difference is a finding, never averaged away.

WHY A PYTHON DRIVER OVER THE SHIPPED ADAPTER. The race drivers that time a GBDT fit through the C library already
exist: bench/speed/forest_speed_arm.py (our arm through `mojolearn_capi`, python_capi/, over libmojolearn_core; the
board's trees family) with its datasets, its hyper-parameters (tools/speed_gbdt_arm.py lane_config: the board's, set
explicitly, the same on every arm) and its metrics. Its runner races opponents, times a plain fit only and loads ONE
library per process; the A/B needs two of OUR libraries, model selection (cross_validate, GridSearchCV) and the
resident scope, and no opponent. So this file is the smallest honest driver: it IMPORTS that driver's builder
(`our_gbdt_arm`), loader (`load_with_fallback`), config (`lane_config`), input preparation (`prepare_our_inputs`) and
metrics, never a copy of them, and adds the cases. Each arm runs in a process of its own with its library chosen by
arm.env (MOJOLEARN_LIB_DIR / MOJOLEARN_LIB_NAME, tools/capi_ab_arm.py), and the loaded library is read back
(`mojolearn_capi.column()`, its file hashed) before anything is timed.

WHICH BYTES EACH ARM RAN (audit w100a-gbdt-ab). Arm A differs from arm B only in the libraries the define can change
(the job's holders, GBDT_AB_HOLDERS: the trees unit, and any other library whose closure holds the switch file); the
front library is often the SAME file in both arms, so the front's hash proves nothing. The front opens its units from
its own directory (core/split_unit.mojo: dladdr, never a path from the environment). So every row records (a) the
holders' files in this arm's directory and their sha256 (`holders`) and (b) every libmojolearn_* file this process has
mapped (/proc/self/maps, `mapped_libraries`, each hashed once). A run whose process mapped a mojolearn library from
another directory than its arm's stops (exit 1); a run that never mapped a holder fails; the summary marks a cell
SAME-LIBRARY, holds the decision and exits 3 when arm A's holders carry arm B's bytes (or B1's and B2's differ).

THE CLOCK (AGENTS.md part 3). The whole public operation is inside it: the estimator's construction, the fit (or the
cross_validate / GridSearchCV call) with X a host C-order float32 array, so the host-to-device copy of X, the fit and
the synchronization (every call returns host results: the return is the synchronization) are timed together. One
excluded warm-up call of the same operation, then ONE scored call; a call whose warm-up took under 10 ms is scored as
the median of 20 consecutive calls with the spread recorded (none of these cases is that small; the rule is applied
anyway). Inputs are prepared before every clock; metrics and hashes after it. The host-to-device copy is NOT timed
apart: the C library serves no separate upload (tools/bench_board_algos.py `_ours_upload_probe` says the same), so
`upload_ms_separate` is recorded as unavailable. What the job adds instead: the fit inside a `resident()` scope (X
uploaded by the warm-up call, the scored call reading it on the device, resident_stats [uploads, hits] before and after
the scored call), so (plain fit - resident fit) is a DERIVED copy-and-preparation figure, labelled as derived.

THE CASES (every public GBDT kind the define changes: GradientBoosting, GradientBoostingClassifier,
GradientBoostingRegressor, the member kinds of the fold route, gbdt/gbdt_member.mojo `_fold_kind`; there is no
HistGradientBoosting class in the API). NOT OrderedRMSE (audit w100a-gbdt-ab): the define does not reach it. Its member
fit always lays X out column-major on the host (gbdt_member.mojo `_fit_ordered`, `_column_major`) and its trainer
builds the borders with no resident columns (gbdt/train.mojo `train_ordered_rmse_ptr`: `device_float_borders` without
`dev_cols`, so gls_borders_device.mojo's `use_dev` stays False), and `permutation=None` is refused as a missing
keyword (`_ORDERED_NO_PERMUTATION`): the case timed the same code twice, or a refusal on every arm.
    plain      fit + predict on a dataset with no categorical feature (the dense path: resident float columns,
               the device transpose and binning)
    cat        fit + predict with cat_features (taxicat: the board's gbdt-categorical row)
    resident   the plain fit inside mojolearn_capi.resident()
    cv         cross_validate(estimator, X, y, cv=KFold(3), scoring explicit, n_jobs=1, error_score='raise'): THE
               FOLD PATH (arm B gathers each fold on the host; arm A hands the fold X word to the fit)
    cv_res     the same inside a resident() scope
    grid       GridSearchCV(GradientBoostingClassifier, {'learning_rate': [lr, lr / 2]}, cv=KFold(3), n_jobs=1,
               refit=True)
n_jobs=1 on both arms (audit w100a-gbdt-ab; the adapter's default None runs as many fold fits at once as there are
cores): the fold fits share the one GPU, so concurrent fits would time the device's interleaving of three full-row fits
(and hold three of them in its memory at once) instead of the fit path the define changes; one at a time, explicit and
the same on both arms, the clock reads that path.
THE SCHEDULE (`--grid`, the job's GBDT_AB_GRID). `lean`, the default (audit w100a-gbdt-ab: the rules ask the full
dataset of every affected estimator, not every estimator x form x dataset): each estimator, each form and each dataset
at least once, the board datasets' neighbouring synthetic shapes with the dense case they neighbour:
    taxi gb_plain, gb_resident, gb_cv, gbc_grid; taxireg gbr_cv; taxicat gb_cat, gb_cat_cv, gb_cat_cv_res;
    istella gb_plain, gb_cv; covtype2 gbc_plain; each synthetic set gb_plain.
`full`: every case of DATASETS below (about twice the GPU hours).
DATASETS (FULL rows: size 'shipped', no row cap; the R2 store's decoded caches, staged with tools/dataset_store.sh):
the board's GBDT datasets taxi (binary), taxireg (fare regression of the same file), taxicat (taxi with its id columns
categorical) and istella (Istella-S, 220 features); ONE non-board dataset, covtype2 (Forest covertype, 581,012 x 54,
class 2 against the rest: tools/speed_gbdt_arm.py load_covtype; not a board row); and three synthetic binary sets of
shapes next to the board's and to no board row, generated here by tools/speed_gbdt_arm.py `_synth_binary` (seeded
normal X, seed 7, a label from a fixed linear-plus-product score; a 10% tail split): 2,500,000 x 20 (beside taxi's
16 columns), 600,000 x 200 (beside istella's 220) and 1,000,000 x 48. No rule anywhere keys on a dataset.
PARAMETERS: the board lane's lane_config, every work-changing one explicit and equal on both arms (iterations,
depth, learning_rate, l2_leaf_reg, border_count, grow_policy, random_seed=7, bootstrap_type='No',
leaf_estimation_method/iterations, score_function, random_strength, nan_mode, boosting_type='Plain', the loss, the
class weights), early stopping off (no eval set, od_type unset), numeric_mode='identical'. The exact values are in
every row (`params`, the estimator's get_params()).

SERIAL BY NATURE: the cases are timed calls on one GPU and must not share it, and the arms never run at once (AGENTS.md
part 3). The parallel work of the A/B is the library builds (the job). Each process loads its dataset once, outside the
clocks.
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "python_capi", ROOT / "tools", ROOT / "bench" / "speed"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SCHEMA = "mojolearn-gbdt-quant-ab/1"
DEFINE = "MOJOLEARN_GBDT_QUANT_DEVICE"
SMALL_MS = 10.0     # AGENTS.md "Small rows": a warm-up under 10 ms is scored as the median of SMALL_N calls
SMALL_N = 20
RUNS = ("B1", "A", "B2")   # the job's order per dataset: B timed twice, A between them (the noise floor)

#: dataset -> (board lane whose lane_config it takes, kind, the cases it runs, synthetic shape or None)
DATASETS = {
    "taxi": ("gbdt-symmetric", "board", ("gb_plain", "gbc_plain", "gb_resident", "gb_cv", "gb_cv_res", "gbc_grid"),
             None),
    "taxireg": ("gbdt-symmetric", "board", ("gbr_plain", "gbr_cv"), None),
    "taxicat": ("gbdt-categorical", "board", ("gb_cat", "gb_cat_cv", "gb_cat_cv_res"), None),
    "istella": ("gbdt-symmetric", "board", ("gb_plain", "gb_cv"), None),
    "covtype2": ("gbdt-symmetric", "non-board", ("gb_plain", "gbc_plain", "gb_cv"), None),
    "synth-2500000x20": ("gbdt-symmetric", "non-board synthetic", ("gb_plain", "gb_cv"), (2500000, 20)),
    "synth-600000x200": ("gbdt-symmetric", "non-board synthetic", ("gb_plain", "gb_cv"), (600000, 200)),
    "synth-1000000x48": ("gbdt-symmetric", "non-board synthetic", ("gb_plain", "gb_cv"), (1000000, 48)),
}

#: the default schedule (`--grid lean`, module note THE SCHEDULE): each estimator, form and dataset at least once
LEAN = {
    "taxi": ("gb_plain", "gb_resident", "gb_cv", "gbc_grid"),
    "taxireg": ("gbr_cv",),
    "taxicat": ("gb_cat", "gb_cat_cv", "gb_cat_cv_res"),
    "istella": ("gb_plain", "gb_cv"),
    "covtype2": ("gbc_plain",),
    "synth-2500000x20": ("gb_plain",),
    "synth-600000x200": ("gb_plain",),
    "synth-1000000x48": ("gb_plain",),
}
GRIDS = ("lean", "full")


def cases_of(dataset, grid):
    """The dataset's cases in the schedule `grid` (lean: LEAN; full: DATASETS)."""
    if grid not in GRIDS:
        raise SystemExit("--grid is one of " + ", ".join(GRIDS))
    return LEAN[dataset] if grid == "lean" else DATASETS[dataset][2]

#: case -> (estimator kind, operation, in a resident scope)
CASES = {
    "gb_plain": ("GradientBoosting", "fit", False),
    "gbc_plain": ("GradientBoostingClassifier", "fit", False),
    "gbr_plain": ("GradientBoostingRegressor", "fit", False),
    "gb_cat": ("GradientBoosting", "fit", False),
    "gb_resident": ("GradientBoosting", "fit", True),
    "gb_cv": ("GradientBoosting", "cv", False),
    "gbr_cv": ("GradientBoostingRegressor", "cv", False),
    "gb_cat_cv": ("GradientBoosting", "cv", False),
    "gb_cv_res": ("GradientBoosting", "cv", True),
    "gb_cat_cv_res": ("GradientBoosting", "cv", True),
    "gbc_grid": ("GradientBoostingClassifier", "grid", False),
}

#: the explicit scorer of a model-selection call, by task (the booster has no score method of its own)
SCORING = {"binary": "neg_log_loss", "regression": "neg_mean_squared_error"}
CV_SPLITS = 3
#: the most fold fits at once, explicit and equal on both arms (module note: n_jobs=1)
CV_JOBS = 1


def _np():
    import numpy as np
    return np


def _ml():
    import mojolearn_capi
    return mojolearn_capi


def _spec():
    import speed_gbdt_arm  # tools/: datasets, lane_config, metrics (imports no mojolearn)
    return speed_gbdt_arm


def _fsa():
    import forest_speed_arm  # bench/speed/: our GBDT arm's builder and input preparation
    return forest_speed_arm


def _hash_array(values):
    """tools/speed_gbdt_arm.py hash_predictions: sha256 over dtype, shape and the exact bytes (16 hex)."""
    if values is None:
        return None
    return _spec().hash_predictions(_np().asarray(values))


def _timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000.0


def scored(fn):
    """One excluded warm-up call, then the scored call (or, after a warm-up under SMALL_MS, the median of SMALL_N
    consecutive calls). Returns (last result, {ms, warmup_ms, calls, spread_ms})."""
    _, warm = _timed(fn)
    if warm >= SMALL_MS:
        out, ms = _timed(fn)
        return out, {"ms": ms, "warmup_ms": warm, "calls": 1, "spread_ms": None}
    times = []
    out = None
    for _ in range(SMALL_N):
        out, ms = _timed(fn)
        times.append(ms)
    return out, {"ms": statistics.median(times), "warmup_ms": warm, "calls": SMALL_N,
                 "spread_ms": [min(times), max(times)]}


def load(dataset):
    """The dataset's Data (FULL rows) and its board lane's config, inputs prepared for our arm outside every clock."""
    spec, fsa = _spec(), _fsa()
    lane, _kind, _cases, shape = DATASETS[dataset]
    if shape is not None:
        rows, feats = shape
        x, y = spec._synth_binary(rows, feats, seed=7)
        data = spec._split_tail(x, y, "binary", dataset, 2)
    else:
        data = spec.load_with_fallback(dataset, "shipped")
    cfg = spec.lane_config(lane, "shipped")
    fsa.prepare_our_inputs(data)   # C-order float32 X (the row-major path), no Fortran copy
    return data, cfg, lane


def _jsonable(params):
    out = {}
    for k, v in sorted(params.items()):
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = repr(v)
    return out


def make_factory(kind, lane, cfg, data):
    """A no-argument constructor of the case's estimator, every parameter explicit (the board's GradientBoosting
    builder; the classifier and regressor take its values for the parameters they have), and those parameters."""
    ml, fsa = _ml(), _fsa()
    arm = fsa.our_gbdt_arm(lane, cfg, data, extra={"numeric_mode": "identical"})
    base = arm.make()
    params = dict(base.get_params())
    if kind == "GradientBoosting":
        return arm.make, params
    cls = getattr(ml, kind)
    sklearn_names = {"iterations": "n_estimators", "depth": "max_depth", "random_seed": "random_state"}
    p = {sklearn_names.get(k, k): v for k, v in params.items() if sklearn_names.get(k, k) in cls._PARAMS}
    p["numeric_mode"] = "identical"
    return (lambda: cls(**p)), p


def _predict_fn(model, data):
    if data.task == "regression":
        return lambda: model.predict(data._ours_Xtest)
    return lambda: model.predict_proba(data._ours_Xtest)


def _quality(data, out):
    """The task's metric on the held-out tail (tools/speed_gbdt_arm.py metrics), from the scored predict's output."""
    np, spec = _np(), _spec()
    if data.task == "regression":
        p = np.asarray(out, dtype=np.float64).ravel()
        return {"rmse": spec.rmse(data.y_test, p)}, p
    proba = np.asarray(out, dtype=np.float64)
    if proba.ndim == 1:
        proba = np.column_stack((1.0 - proba, proba))
    p1 = proba[:, 1]
    return {"logloss": spec.logloss(data.y_test, p1), "auc": spec.auc(data.y_test, p1)}, proba


def _stats(scope):
    try:
        s = scope.stats()
        return json.loads(s) if isinstance(s, (str, bytes)) else s
    except Exception as exc:  # noqa: BLE001
        return {"unavailable": repr(exc)[:300]}


def run_case(case, data, cfg, lane):
    """One case: its clock, its predict clock, quality, hashes. Raises on a refusal (the caller records it)."""
    ml = _ml()
    kind, op, in_scope = CASES[case]
    make, params = make_factory(kind, lane, cfg, data)
    X, y = data._ours_X, data._ours_y
    row = {"estimator": kind, "operation": op, "resident_scope": in_scope, "params": _jsonable(params),
           "upload_ms_separate": None,
           "upload_separate_unavailable": "the C library serves no separate host-to-device upload",
           "x_layout": "C-order float32 host array (%d x %d)" % X.shape}
    scope = ml.resident() if in_scope else None
    if scope is not None:
        scope.__enter__()
    try:
        if op == "fit":
            fit = lambda: make().fit(X, y)  # noqa: E731
            if scope is not None:
                _, warm = _timed(fit)
                row["resident_stats_after_warmup"] = _stats(scope)
                model, ms = _timed(fit)
                clock = {"ms": ms, "warmup_ms": warm, "calls": 1, "spread_ms": None}
                if warm < SMALL_MS:  # the small-row rule, inside the same scope
                    model, clock = scored(fit)
                row["resident_stats_after_scored"] = _stats(scope)
            else:
                model, clock = scored(fit)
            row.update(fit_ms=clock["ms"], fit_warmup_ms=clock["warmup_ms"], fit_calls=clock["calls"],
                       fit_spread_ms=clock["spread_ms"])
            try:
                row["model_sha256"] = model.model_sha256()
            except Exception as exc:  # noqa: BLE001
                row["model_sha256"] = None
                row["model_sha256_unavailable"] = repr(exc)[:300]
            try:
                row["fit_loop"] = _np().asarray(model.fit_loop_).tolist()
            except Exception:  # noqa: BLE001
                row["fit_loop"] = None
            out, pclock = scored(_predict_fn(model, data))
            row.update(predict_ms=pclock["ms"], predict_warmup_ms=pclock["warmup_ms"], predict_calls=pclock["calls"],
                       predict_spread_ms=pclock["spread_ms"])
            quality, vec = _quality(data, out)
            row["quality"] = quality
            row["pred_hash"] = _hash_array(vec)
        elif op == "cv":
            scoring = SCORING[data.task]
            row["scoring"] = scoring
            row["cv"] = "KFold(n_splits=%d, shuffle=False)" % CV_SPLITS
            row["n_jobs"] = CV_JOBS
            # cross_validate is a FUNCTION of the package's model_selection module (the estimators and splitters sit at
            # the top level, the functions in their modules): `ml.cross_validate` does not exist, and the first three
            # jobs (2026-12-14) therefore timed no cross-validation case on either arm
            call = lambda: ml.model_selection.cross_validate(make(), X, y, scoring=scoring,  # noqa: E731
                                                             cv=ml.KFold(n_splits=CV_SPLITS), n_jobs=CV_JOBS,
                                                             error_score="raise")
            result, clock = scored(call)
            if scope is not None:
                row["resident_stats_after_scored"] = _stats(scope)
            row.update(fit_ms=clock["ms"], fit_warmup_ms=clock["warmup_ms"], fit_calls=clock["calls"],
                       fit_spread_ms=clock["spread_ms"])
            # cross_validate answers a dict (its Python result form; scikit-learn's too): the two jobs of 2026-12-15
            # read `result.test_score` as an attribute and timed no cross-validation case
            def _field(name):
                return result[name] if isinstance(result, dict) else getattr(result, name)
            scores = _np().asarray(_field("test_score"), dtype=_np().float64).ravel()
            row["quality"] = {"cv_mean_" + scoring: float(scores.mean())}
            row["cv_test_score"] = scores.tolist()
            row["pred_hash"] = _hash_array(scores)
            try:
                row["cv_fit_time"] = _np().asarray(_field("fit_time"), dtype=_np().float64).ravel().tolist()
            except Exception:  # noqa: BLE001
                row["cv_fit_time"] = None
        elif op == "grid":
            scoring = SCORING[data.task]
            lr = float(cfg["learning_rate"])
            grid = {"learning_rate": [lr, lr / 2.0]}
            row.update(scoring=scoring, param_grid=grid, cv="KFold(n_splits=%d, shuffle=False)" % CV_SPLITS,
                       n_jobs=CV_JOBS)

            def call():
                gs = ml.GridSearchCV(make(), grid, scoring=scoring, cv=ml.KFold(n_splits=CV_SPLITS), refit=True,
                                     n_jobs=CV_JOBS, error_score="raise")
                gs.fit(X, y)
                return gs

            gs, clock = scored(call)
            row.update(fit_ms=clock["ms"], fit_warmup_ms=clock["warmup_ms"], fit_calls=clock["calls"],
                       fit_spread_ms=clock["spread_ms"])
            best = gs.best_estimator_
            try:
                row["best_params"] = _jsonable(dict(gs.best_params_))
            except Exception:  # noqa: BLE001
                row["best_params"] = repr(gs.best_params_)[:300]
            row["best_score"] = float(gs.best_score_)
            try:
                row["model_sha256"] = best.model_sha256()
            except Exception as exc:  # noqa: BLE001
                row["model_sha256"] = None
                row["model_sha256_unavailable"] = repr(exc)[:300]
            out, pclock = scored(_predict_fn(best, data))
            row.update(predict_ms=pclock["ms"], predict_warmup_ms=pclock["warmup_ms"], predict_calls=pclock["calls"],
                       predict_spread_ms=pclock["spread_ms"])
            quality, vec = _quality(data, out)
            quality["grid_best_score"] = row["best_score"]
            row["quality"] = quality
            row["pred_hash"] = _hash_array(vec)
        else:
            raise ValueError("unknown operation " + op)
    finally:
        if scope is not None:
            scope.__exit__(None, None, None)
    return row


_SHA = {}


def _sha_once(path):
    """sha256 of a library file, once per process (outside every clock)."""
    key = str(path)
    if key not in _SHA:
        import capi_ab_arm
        _SHA[key] = capi_ab_arm.sha256(key)
    return _SHA[key]


def holder_files(library):
    """{holder: {file, sha256}}: the libraries of this arm's directory the define can change (the job's
    GBDT_AB_HOLDERS: "front" and unit names, tools/ops/check_overlay.py holders), named as the split build names them
    (tools/ops/capi_split.py: libmojolearn_core<suffix>, libmojolearn_unit_<unit><suffix>)."""
    front = Path(library["path"])
    stem = library["library"]                      # mojolearn_core_<target>_<mode>
    suffix = stem[len("mojolearn_core"):] + front.suffix
    out = {}
    for h in os.environ.get("GBDT_AB_HOLDERS", "").split():
        f = front.parent / (front.name if h == "front" else "libmojolearn_unit_" + h + suffix)
        out[h] = {"file": str(f), "sha256": _sha_once(f) if f.is_file() else None}
    return out


def mapped_libraries():
    """{path: sha256} of every libmojolearn_* file this process has mapped (/proc/self/maps; the front opens its
    units at first use, from its own directory), or None where the map cannot be read."""
    try:
        text = Path("/proc/self/maps").read_text()
    except OSError:
        return None
    paths = set()
    for line in text.splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6 and os.path.basename(parts[5].strip()).startswith("libmojolearn_"):
            paths.add(parts[5].strip())
    return {p: _sha_once(p) for p in sorted(paths) if os.path.isfile(p)}


def check_mapped(mapped, lib_dir):
    """The mapped mojolearn libraries that are NOT in this arm's directory (a process that ran another arm's
    bytes)."""
    if mapped is None:
        return ["/proc/self/maps unreadable: the libraries this process ran cannot be shown"]
    return [p for p in mapped if Path(p).resolve().parent != lib_dir]


def cmd_run(args):
    if args.run not in RUNS:
        raise SystemExit("--run is one of " + ", ".join(RUNS))
    if args.dataset not in DATASETS:
        raise SystemExit("unknown dataset %r (known: %s)" % (args.dataset, ", ".join(DATASETS)))
    arm = args.run.rstrip("0123456789")
    lane, kind, _full, shape = DATASETS[args.dataset]
    cases = cases_of(args.dataset, args.grid)
    if args.cases:
        wanted = [c for c in args.cases.split(",") if c]
        cases = tuple(c for c in DATASETS[args.dataset][2] if c in wanted)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / ("rows-%s-%s.jsonl" % (args.dataset, args.run))
    import capi_ab_arm  # tools/: names the library this process loaded (refuses another mode)
    library = capi_ab_arm.loaded_library(vendor="cuda", mode="identical")
    if library["device"] != "gpu":
        raise SystemExit("GBDT-AB: the loaded library %s is not a GPU column (%s)" % (library["path"], library))
    lib_dir = Path(library["path"]).resolve().parent
    holders = holder_files(library)
    if not holders or any(h["sha256"] is None for h in holders.values()):
        raise SystemExit("GBDT-AB FAIL: the libraries the define changes are not all in %s (GBDT_AB_HOLDERS=%r: %s)"
                         % (lib_dir, os.environ.get("GBDT_AB_HOLDERS", ""), holders))
    t_load = time.time()
    data, cfg, lane = load(args.dataset)
    load_s = time.time() - t_load
    head = {"schema": SCHEMA, "run": args.run, "arm": arm, "define": DEFINE if arm == "A" else None,
            "dataset": args.dataset, "dataset_kind": kind, "lane": lane, "shape": data.tag, "task": data.task,
            "library": library, "holders": holders, "grid": args.grid,
            "host_id": os.environ.get("GBDT_AB_HOST_ID"), "load_s": round(load_s, 2), "pid": os.getpid()}
    print("GBDT-AB run=%s arm=%s dataset=%s shape=%s library=%s sha256=%s holders=%s cases=%s" % (
        args.run, arm, args.dataset, data.tag, library["path"], library["sha256"][:16],
        ",".join("%s:%s" % (h, (v["sha256"] or "-")[:16]) for h, v in sorted(holders.items())), ",".join(cases)),
        flush=True)
    worst = 0
    holder_mapped = False
    with out_file.open("a") as fh:
        for case in cases:
            row = dict(head, case=case, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            t0 = time.time()
            try:
                row.update(run_case(case, data, cfg, lane))
                row["status"] = "ok"
            except Exception as exc:  # noqa: BLE001
                row["status"] = "REFUSED"
                row["error"] = " ".join(str(exc).split())[:600]
                row["traceback_tail"] = traceback.format_exc().splitlines()[-3:]
                worst += 1
            row["seconds"] = round(time.time() - t0, 2)
            # WHICH BYTES RAN (module note): read after the case, outside its clocks
            mapped = mapped_libraries()
            row["mapped_libraries"] = mapped
            foreign = check_mapped(mapped, lib_dir)
            row["mapped_foreign"] = foreign
            holder_mapped = holder_mapped or any(
                Path(p).resolve() == Path(h["file"]).resolve() for p in (mapped or {}) for h in holders.values())
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            if foreign:
                print("GBDT-AB FAIL run=%s dataset=%s case=%s: this process ran mojolearn libraries outside its arm's "
                      "directory %s: %s" % (args.run, args.dataset, case, lib_dir, "; ".join(foreign)), flush=True)
                return 1
            print("GBDT-AB case run=%s dataset=%s case=%s status=%s fit_ms=%s predict_ms=%s quality=%s model=%s "
                  "pred=%s%s" % (args.run, args.dataset, case, row["status"], _fmt(row.get("fit_ms")),
                                 _fmt(row.get("predict_ms")), json.dumps(row.get("quality")),
                                 (row.get("model_sha256") or "-")[:16], row.get("pred_hash") or "-",
                                 (" error=" + row["error"][:200]) if row["status"] != "ok" else ""), flush=True)
    # a refused case is a recorded row (the summary reads it), not a failed run: exit 0 when every case was attempted,
    # so a non-zero exit always means the process itself failed
    print("GBDT-AB done run=%s dataset=%s cases=%d refused=%d" % (args.run, args.dataset, len(cases), worst), flush=True)
    if cases and not holder_mapped:
        print("GBDT-AB FAIL run=%s dataset=%s: no case opened a library the define changes (%s): the arms cannot "
              "differ on these rows" % (args.run, args.dataset, ", ".join(sorted(holders))), flush=True)
        return 1
    return 0


def _fmt(v, digits=1):
    return "-" if v is None else ("%.*f" % (digits, v))


# ---- the summary ---------------------------------------------------------------------------------------------------

def read_rows(dirs):
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob("rows-*.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    # a dataset run again (a later submit) supersedes the earlier lines of the same (dataset, case, run)
    latest = {}
    for r in rows:
        latest[(r["dataset"], r["case"], r["run"])] = r
    return latest


def _same(values):
    vals = [v for v in values if v is not None]
    return None if len(vals) < 2 else len(set(vals)) == 1


def _holder_sig(r):
    h = (r or {}).get("holders") or {}
    return tuple(sorted((n, (d or {}).get("sha256")) for n, d in h.items())) or None


def library_proof(b1, a, b2):
    """'ok' when the three runs provably ran the arms they name (module note WHICH BYTES EACH ARM RAN), else why
    not, in words."""
    problems = []
    sa, s1, s2 = _holder_sig(a), _holder_sig(b1), _holder_sig(b2)
    if not (sa and s1 and s2):
        problems.append("a run records no holder libraries")
    elif sa == s1 or sa == s2:
        problems.append("arm A's holder libraries carry arm B's bytes (the define changed nothing that ran)")
    elif s1 != s2:
        problems.append("B1 and B2 ran different bytes")
    dirs = {k: str(Path(((v or {}).get("library") or {}).get("path") or "?").parent)
            for k, v in (("B1", b1), ("A", a), ("B2", b2))}
    if dirs["A"] in (dirs["B1"], dirs["B2"]):
        problems.append("arm A loaded its library from arm B's directory " + dirs["A"])
    for k, v in (("B1", b1), ("A", a), ("B2", b2)):
        if (v or {}).get("mapped_foreign"):
            problems.append("%s mapped libraries outside its directory: %s" % (k, "; ".join(v["mapped_foreign"])))
    return "; ".join(problems) or "ok"


def judge(cells):
    """Per (dataset, case): ratio A / mean(B1, B2), the noise floor |B2 - B1| / mean(B1, B2), the verdict, the
    identity of the arms' bits, the quality delta and the proof of the bytes each arm ran (`library_proof`: a cell
    whose proof fails is SAME-LIBRARY, never a time)."""
    out = []
    for (ds, case), runs in sorted(cells.items()):
        b1, a, b2 = runs.get("B1"), runs.get("A"), runs.get("B2")
        cell = {"dataset": ds, "case": case, "kind": (a or b1 or b2 or {}).get("dataset_kind"),
                "estimator": (a or b1 or b2 or {}).get("estimator"), "shape": (a or b1 or b2 or {}).get("shape")}
        status = {k: (v or {}).get("status", "missing") for k, v in (("B1", b1), ("A", a), ("B2", b2))}
        cell["status"] = status
        cell["errors"] = {k: v.get("error") for k, v in (("B1", b1), ("A", a), ("B2", b2)) if v and v.get("error")}
        hosts = {k: v.get("host_id") for k, v in (("B1", b1), ("A", a), ("B2", b2)) if v}
        cell["same_host"] = len(set(hosts.values())) == 1 and None not in hosts.values()
        for k, v in (("B1", b1), ("A", a), ("B2", b2)):
            cell[k + "_fit_ms"] = (v or {}).get("fit_ms")
            cell[k + "_predict_ms"] = (v or {}).get("predict_ms")
            cell[k + "_quality"] = (v or {}).get("quality")
        if all(s == "ok" for s in status.values()):
            bm = (b1["fit_ms"] + b2["fit_ms"]) / 2.0
            cell["ratio"] = a["fit_ms"] / bm
            cell["noise"] = abs(b2["fit_ms"] - b1["fit_ms"]) / bm
            cell["verdict"] = ("FASTER" if cell["ratio"] < 1.0 - cell["noise"] else
                               "SLOWER" if cell["ratio"] > 1.0 + cell["noise"] else "NOISE")
            if a.get("predict_ms") and b1.get("predict_ms") and b2.get("predict_ms"):
                pm = (b1["predict_ms"] + b2["predict_ms"]) / 2.0
                cell["predict_ratio"] = a["predict_ms"] / pm
            cell["bits_same_model"] = _same([b1.get("model_sha256"), a.get("model_sha256"), b2.get("model_sha256")])
            cell["bits_same_output"] = _same([b1.get("pred_hash"), a.get("pred_hash"), b2.get("pred_hash")])
            cell["b_repeatable"] = _same([b1.get("pred_hash"), b2.get("pred_hash")])
            qa, qb = a.get("quality") or {}, b1.get("quality") or {}
            cell["quality_delta"] = {k: qa[k] - qb[k] for k in qa if k in qb
                                     and isinstance(qa[k], (int, float)) and isinstance(qb[k], (int, float))}
            ra, rb = a.get("resident_stats_after_scored"), b1.get("resident_stats_after_scored")
            if ra is not None or rb is not None:
                cell["resident_stats"] = {"A": ra, "B1": rb}
            cell["library_proof"] = library_proof(b1, a, b2)
            if cell["library_proof"] != "ok":
                cell["verdict"] = "SAME-LIBRARY"
                for k in ("ratio", "noise", "predict_ratio"):
                    cell.pop(k, None)
        else:
            if a and b1 and b2:  # (a missing run is INCOMPLETE, not a proof failure)
                cell["library_proof"] = library_proof(b1, a, b2)
            cell["verdict"] = "INCOMPLETE"
            if status["A"] != "ok" and status["B1"] == "ok" and status["B2"] == "ok":
                cell["verdict"] = "A-REFUSED"
            elif status["A"] == "ok" and (status["B1"] != "ok" or status["B2"] != "ok"):
                cell["verdict"] = "B-REFUSED"
        out.append(cell)
    return out


def overall(cells):
    # audit w100a-gbdt-ab: a cell timed on two hosts is never a verdict (AGENTS.md "Times are compared only on the
    # same box"), a cell whose arms cannot be shown to have run their own bytes is never a time, and missing
    # coverage (a case refused on both arms, or on B only) leaves the decision pending: before, those cells were
    # averaged in or ignored and a PROMOTE could stand on the cases that happened to run
    same_lib = [c for c in cells if c["verdict"] == "SAME-LIBRARY" or c.get("library_proof", "ok") != "ok"]
    not_same_host = [c for c in cells if "ratio" in c and not c["same_host"]]
    ok = [c for c in cells if "ratio" in c and c["same_host"]]
    names = lambda cs: [c["dataset"] + "/" + c["case"] for c in cs]  # noqa: E731
    if not ok:
        return {"verdict": "NO DATA", "cases": 0, "decision": "HOLD (no cell with all three runs on one host)",
                "same_library": names(same_lib), "not_same_host": names(not_same_host)}
    geo = math.exp(sum(math.log(c["ratio"]) for c in ok) / len(ok))
    noise = sum(c["noise"] for c in ok) / len(ok)
    speed = "FASTER" if geo < 1.0 - noise else "SLOWER" if geo > 1.0 + noise else "NOISE"
    bits_diff = [c for c in ok if c.get("bits_same_model") is False or c.get("bits_same_output") is False]
    a_refused = [c for c in cells if c["verdict"] == "A-REFUSED"]
    slower = [c for c in ok if c["verdict"] == "SLOWER"]
    incomplete = [c for c in cells if c["verdict"] in ("INCOMPLETE", "B-REFUSED")]
    if same_lib or bits_diff or a_refused or incomplete or not_same_host:
        found = []
        if same_lib:
            found.append("SAME-LIBRARY: the arms are not shown to have run different bytes on "
                         + ", ".join(names(same_lib)))
        if bits_diff:
            found.append("bits differ on " + ", ".join(names(bits_diff)))
        if a_refused:
            found.append("arm A refused " + ", ".join(names(a_refused)))
        if incomplete:
            found.append("coverage missing (refused on both arms or on B, or a run missing) on "
                         + ", ".join(names(incomplete)))
        if not_same_host:
            found.append("runs on more than one host on " + ", ".join(names(not_same_host)))
        decision = "HOLD (a finding: %s)" % "; ".join(found)
    elif speed == "SLOWER":
        decision = "RETIRE (arm A slower beyond the noise floor; record the loss, delete nothing without Andrew)"
    elif speed == "FASTER":
        decision = "PROMOTE (arm A faster, same bits)"
    else:
        decision = ("PROMOTE (arm A at least as fast: within the noise floor, same bits; the GPU-path rule decides "
                    "the tie, arm B does host work inside a GPU fit)")
    return {"verdict": speed, "decision": decision, "geomean_ratio": geo, "mean_noise": noise, "cases": len(ok),
            "slower_cases": [c["dataset"] + "/" + c["case"] for c in slower],
            "bits_differ": [c["dataset"] + "/" + c["case"] for c in bits_diff],
            "a_refused": [c["dataset"] + "/" + c["case"] for c in a_refused],
            "incomplete": [c["dataset"] + "/" + c["case"] for c in incomplete],
            "not_same_host": [c["dataset"] + "/" + c["case"] for c in not_same_host],
            "same_library": names(same_lib)}


def cmd_summary(args):
    latest = read_rows(args.rows)
    cells = {}
    for (ds, case, run), r in latest.items():
        cells.setdefault((ds, case), {})[run] = r
    judged = judge(cells)
    verdict = overall(judged)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ("dataset", "kind", "case", "estimator", "shape", "B1_fit_ms", "A_fit_ms", "B2_fit_ms", "ratio", "noise",
            "verdict", "predict_ratio", "bits_same_model", "bits_same_output", "b_repeatable", "quality_delta",
            "B1_quality", "A_quality", "same_host", "library_proof", "status", "errors")
    with (out / "ab_table.tsv").open("w") as fh:
        fh.write("\t".join(cols) + "\n")
        for c in judged:
            fh.write("\t".join(json.dumps(c.get(k)) if isinstance(c.get(k), (dict, list)) else
                               ("-" if c.get(k) is None else str(c.get(k))) for k in cols) + "\n")
    doc = {"schema": SCHEMA, "define": DEFINE, "cells": judged, "overall": verdict}
    for name, path in (("arms", args.arms), ("samplers", args.samplers)):
        if path and Path(path).is_file():
            doc[name] = Path(path).read_text()
    if args.probe and Path(args.probe).is_file():
        try:
            doc["host_probe"] = json.loads(Path(args.probe).read_text())
        except ValueError:
            doc["host_probe"] = Path(args.probe).read_text()[:2000]
    (out / "ab_verdict.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    lines = ["# A/B of -D %s on the NVIDIA L40S (lane w100-gbdt-ab)" % DEFINE, "",
             "Arm B: the default sm_89 identical split library (the staged path). Arm A: the same library with the "
             "units whose closure reads gbdt/gpu_data/sym_feat_switches.mojo rebuilt with -D %s. Same commit, same box, "
             "same job; per dataset the runs B1, A, B2 in that order, each its own process, one GPU, serial." % DEFINE,
             "", "Clock: construction + fit (or the whole cross_validate / GridSearchCV call) with X a host C-order "
             "float32 array, so the host-to-device copy of X is inside; one excluded warm-up; one scored call. "
             "upload_ms_separate: unavailable (the C library serves no separate upload); the resident cases are the "
             "fit with X already resident (derived copy = plain - resident, labelled derived).", "",
             "Ratio = A / mean(B1, B2); noise floor = |B2 - B1| / mean(B1, B2); FASTER below 1 - noise, SLOWER above "
             "1 + noise, else NOISE.", "",
             "| dataset | kind | case | estimator | B1 ms | A ms | B2 ms | ratio | noise | verdict | same model | "
             "same output | quality A | quality B1 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in judged:
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            c["dataset"], c.get("kind"), c["case"], c.get("estimator"), _fmt(c.get("B1_fit_ms")),
            _fmt(c.get("A_fit_ms")), _fmt(c.get("B2_fit_ms")), _fmt(c.get("ratio"), 3), _fmt(c.get("noise"), 3),
            c["verdict"], c.get("bits_same_model"), c.get("bits_same_output"),
            json.dumps(c.get("A_quality"), sort_keys=True), json.dumps(c.get("B1_quality"), sort_keys=True)))
    for c in judged:
        if c.get("library_proof", "ok") != "ok":
            lines.append("- %s/%s SAME-LIBRARY: %s" % (c["dataset"], c["case"], c["library_proof"][:600]))
        if c.get("errors"):
            lines.append("- %s/%s refusals: %s" % (c["dataset"], c["case"], json.dumps(c["errors"])[:600]))
        if c.get("resident_stats"):
            lines.append("- %s/%s resident_stats [uploads, hits] after the scored call: %s" % (
                c["dataset"], c["case"], json.dumps(c["resident_stats"], sort_keys=True)[:600]))
    lines += ["", "## Verdict (AGENTS.md: a winner, faster with quality equal, becomes the default with a _OFF define; "
              "the NVIDIA L40S alone decides while part 8's temporary direction stands)", "",
              "- speed: %s, geometric mean ratio %s over %d cases, mean noise floor %s" % (
                  verdict["verdict"], _fmt(verdict.get("geomean_ratio"), 4), verdict.get("cases", 0),
                  _fmt(verdict.get("mean_noise"), 4)),
              "- slower cases (flagged, they do not block the average): %s" % (
                  ", ".join(verdict.get("slower_cases") or []) or "none"),
              "- bits: the code says the same kernels and words on both arms; cases whose model or output hash "
              "differs: %s" % (", ".join(verdict.get("bits_differ") or []) or "none"),
              "- arm A refused where B ran: %s; incomplete: %s; not on one host: %s" % (
                  ", ".join(verdict.get("a_refused") or []) or "none",
                  ", ".join(verdict.get("incomplete") or []) or "none",
                  ", ".join(verdict.get("not_same_host") or []) or "none"),
              "- which bytes ran (each row's holders and mapped libraries): cases not shown to run arm A's own "
              "bytes (SAME-LIBRARY): %s" % (", ".join(verdict.get("same_library") or []) or "none"),
              "- GPU path (AGENTS.md part 2): arm B does host work inside a GPU fit (gbdt/gbdt_member.mojo `_fold_op` "
              "gathers each model-selection fold's rows on the host and fits from host rows; `_handoff_op` reads a "
              "device hand-off X back to the host first). Arm A removes it.",
              "- DECISION: %s" % verdict.get("decision"), ""]
    # THE RECORD (audit w100a-gbdt-ab; evidence is kept once, in the repository): this file and the results directory
    # are the job's evidence in R2; the permanent record is the EXPERIMENTS.md row and the comment beside the switch
    # (the prepared outcome branches carry <PLACEHOLDERS> for exactly these figures)
    ratios = "; ".join("%s %s %s (noise %s)" % (c["dataset"], c["case"], _fmt(c.get("ratio"), 3),
                                                 _fmt(c.get("noise"), 3)) if "ratio" in c else
                       "%s %s %s" % (c["dataset"], c["case"], c["verdict"]) for c in judged)
    lines += ["## The record", "",
              "docs/apple-fast/EXPERIMENTS.md row `MOJOLEARN_GBDT_QUANT_DEVICE` and the comment beside the switch "
              "(gbdt/gpu_data/sym_feat_switches.mojo), from lane/w100a-gbdt-ab-promote or -retire: fill <TAG>, <SHA>, "
              "<JOB IDS>, <HOST ID> from the job, and the ratios field with:", "",
              "    " + ratios, "",
              "    geometric mean %s over %d cases, mean noise floor %s: %s" % (
                  _fmt(verdict.get("geomean_ratio"), 4), verdict.get("cases", 0), _fmt(verdict.get("mean_noise"), 4),
                  verdict["verdict"]), ""]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("GBDT-AB SUMMARY verdict=%s decision=%s geomean=%s noise=%s cases=%d -> %s" % (
        verdict["verdict"], verdict.get("decision"), _fmt(verdict.get("geomean_ratio"), 4),
        _fmt(verdict.get("mean_noise"), 4), verdict.get("cases", 0), out / "SUMMARY.md"))
    if verdict.get("same_library"):
        # fail loudly: a run where the arms ran the same bytes measured nothing
        print("GBDT-AB SUMMARY FAIL SAME-LIBRARY on %s" % ", ".join(verdict["same_library"]))
        return 3
    return 0


def cmd_plan(args):
    for ds, (lane, kind, _full, shape) in DATASETS.items():
        cases = cases_of(ds, args.grid)
        print("%-18s %-20s lane=%-17s %s cases=%s%s" % (ds, kind, lane, args.grid, ",".join(cases),
                                                     "" if shape is None else " generated %dx%d" % shape))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--grid", default="lean", choices=GRIDS, help="the schedule (module note THE SCHEDULE)")
    r = sub.add_parser("run")
    r.add_argument("--run", required=True, help="B1, A or B2 (the arm is the name less its digit)")
    r.add_argument("--dataset", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--grid", default="lean", choices=GRIDS, help="the schedule (module note THE SCHEDULE)")
    r.add_argument("--cases", default="", help="comma list: only these of the dataset's full cases (overrides --grid)")
    s = sub.add_parser("summary")
    s.add_argument("--rows", action="append", required=True, help="a directory of rows-*.jsonl (repeatable)")
    s.add_argument("--out", required=True)
    s.add_argument("--arms", default="")
    s.add_argument("--samplers", default="")
    s.add_argument("--probe", default="")
    args = ap.parse_args(argv)
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "run":
        return cmd_run(args)
    return cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
