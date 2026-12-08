#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Which public names the measurement board covers (static; no fit, no GPU, no driver run).

    python3 tools/measurement_coverage.py --out coverage.tsv [--boards DIR ...] [--summary] [--api]

--api (lane measure-lists, 2026-12-08) answers the same columns for the C library's public names (every
estimator and function of capi/mojolearn_api.json; API_NOT_MEASURED holds their n/a reasons).

For every public name of tools/public_runtime_inventory.py (the 418-name runtime inventory) it answers, from
the repository and the stored boards only:

  recipe     the board lanes (bench_board.plan_races on NVIDIA and AMD, identical) that call the name, with
             the phases the lane clocks: fit (the lane's own clock) and infer (predict / transform / search
             on held-out rows, where the lane has one)
  smoke      whether every one of those recipes is in the gate smoke's plan
             (gpu_gap_campaign.selected_plan(vendor, None, smoke=True, cpu_fallback=True), the selection
             tools/gate_smoke_box.py smoke runs)
  opponent   the planned opponent arms per vendor (nv:..., amd:...), "none" for an ours-only lane
  params_state  the stored main boards' board_pairing.params_state counts for those lanes'
             opponent cells (MATCHED / unchecked / refused), or "not raced" when no stored race exists
  action     covered | race (a planned line never raced with a parameter check) | re-race (stored pairs
             are legacy copies or refused: the gate's measure stage re-races them) | add-recipe | n/a: <why>

A name is n/a only for a reason in NOT_MEASURED (a pure getter or container, a refusal path, multi-GPU,
a CPU-only host binding the board never times, an I/O or metadata object). Everything else with no lane is
add-recipe. tools/test_measurement_coverage.py keeps both tables honest.
"""
import argparse
import collections
import fnmatch
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

VENDORS = ("nvidia", "amd")
MAIN_BOARDS = {"nvidia": "bench/results/bench_board/main-nvidia-l40s/board.json",
               "amd": "bench/results/bench_board/main-amd-mi325x/board.json"}

#: The public classes the trees / classical / classical2 drivers construct (the algos lanes name theirs in
#: bench_board_algos.LANES[lane]["ours"], the neural lanes in bench_board_neural.LANE_TEXT). Read from the
#: drivers: tools/speed_gbdt_arm.py and bench/speed/forest_speed_arm.py (trees),
#: tools/classical_two_datasets.py (classical), tools/bench_board_more.py (classical2).
DRIVER_CLASSES = {
    "trees/gbdt-symmetric": ("GradientBoosting", "GradientBoostingRegressor", "GradientBoostingClassifier"),
    "trees/gbdt-symmetric-1000": ("GradientBoosting",),
    "trees/gbdt-depthwise": ("GradientBoosting",),
    "trees/gbdt-lossguide": ("GradientBoosting",),
    "trees/gbdt-rank-yetirank": ("GradientBoosting",),
    "trees/gbdt-rank-pairlogit": ("GradientBoosting",),
    "trees/gbdt-multiclass": ("GradientBoosting", "GradientBoostingClassifier"),
    "trees/gbdt-categorical": ("GradientBoosting",),
    "trees/gbdt-ordered": ("GradientBoosting",),
    "trees/rf": ("RandomForest", "RandomForestClassifier", "RandomForestRegressor"),
    "trees/et": ("ExtraTrees", "ExtraTreesClassifier", "ExtraTreesRegressor"),
    "trees/iforest": ("IsolationForest",),
    "classical/kmeans": ("KMeans",),
    "classical/pca": ("PCA",),
    "classical/ols": ("LinearRegression",),
    "classical/knn": ("NearestNeighbors",),
    "classical/kde": ("KernelDensity",),
    "classical/svc": ("SVC",),
    "classical/dbscan": ("DBSCAN",),
    "classical/hdbscan": ("HDBSCAN",),
    "classical2/umap": ("UMAP",),
    "classical2/spectral-embedding": ("SpectralEmbedding",),
    "classical2/gmm": ("GaussianMixture",),
    "classical2/logreg": ("LogisticRegression",),
    "classical2/linearsvc": ("LinearSVC",),
    "classical2/ridge": ("Ridge",),
    "classical2/lasso": ("Lasso",),
    "classical2/elasticnet": ("ElasticNet",),
    "classical2/linearsvr": ("LinearSVR",),
    "classical2/tsvd": ("TruncatedSVD",),
    "classical2/knn-clf": ("KNeighborsClassifier",),
    "classical2/knn-reg": ("KNeighborsRegressor",),
    "classical2/spectral": ("SpectralClustering",),
    "classical2/agglomerative": ("AgglomerativeClustering",),
    "classical2/gpr": ("GaussianProcessRegressor", "RBF", "ConstantKernel", "WhiteKernel"),
    "classical2/gpc": ("GaussianProcessClassifier", "RBF", "ConstantKernel"),
    "classical2/svr": ("SVR",),
    "classical2/kernel-ridge": ("KernelRidge",),
    "classical2/nystroem": ("Nystroem",),
    "classical2/rbf-sampler": ("RBFSampler",),
    "classical2/arima": ("ARIMA",),
    "classical2/ets": ("ExponentialSmoothing",),
    "classical2/ivf": ("IVFIndex",),
}

#: Neural lanes whose LANE_TEXT names no constructor call (`mojolearn.X(`).
NEURAL_EXTRA = {
    "neural/sequential-predict": ("Sequential",),
    "neural/program-run": ("ops.Session", "ops.Program"),
    "neural/ops-session-step": ("ops.Session",),
}

#: Public names whose compute a lane times through another public entry (the lane, and why). The algos
#: driver's own list of such names is bench_board_algos.NOT_RACED; this table holds them by canonical name.
INDIRECT = {
    "mojolearn.importers._program.ImportedProgram": (
        "neural/program-run", "returned imported program executes the same ops.Program kernels"),
    "mojolearn.DampedETS": ("algos/damped-ets", "ETS(model='AAN', damped=True) by construction, the model the "
                                                "damped-ets lane races (bench_board_algos.NOT_RACED)"),
    "mojolearn.sparse_encode": ("algos/sparse-coder", "the encoder SparseCoder.transform runs, raced as "
                                                      "algos/sparse-coder (bench_board_algos.NOT_RACED)"),
    "mojolearn.lu_solve": ("algos/lu-factor", "the lane times lu_factor(A) then lu_solve(., B)"),
    "mojolearn.manifold.spectral_embedding": ("classical2/spectral-embedding",
                                              "the function form of SpectralEmbedding (cuML's "
                                              "manifold.spectral_embedding), the class the lane races"),
    "mojolearn.OrderedRMSE": ("trees/gbdt-ordered", "a fixed GradientBoosting configuration (loss RMSE, "
                                                    "ordered boosting) of the gbdt-ordered lane's estimator"),
}

#: Public names the board does not time, each with its reason (fnmatch patterns over the canonical name).
#: Andrew 2026-10-22: every exposed API is measured "if appropriate"; these are the ones where it is not.
NOT_MEASURED = (
    # (The adapters._torch_compile._Compiled row went with the retired
    # graph-capture backend, 2ce2b0d7b9; the inventory no longer lists it.)
    # multi-GPU: excluded from the board by the standing rule (Andrew 2026-09-29, COVERAGE.md)
    ("mojolearn.Parallel*", "multi-GPU, excluded from the single-GPU board (Andrew 2026-09-29, COVERAGE.md)"),
    ("mojolearn.parallel_*", "multi-GPU (explicit devices / worker processes), excluded from the single-GPU "
                             "board (COVERAGE.md)"),
    ("mojolearn.models.Parallel*", "multi-GPU model, excluded from the single-GPU board (COVERAGE.md)"),
    # CPU host bindings: the CPU is never timed (AGENTS.md "Measurement and fairness": our CPU is never raced or timed)
    # (the `mojolearn.*Inference` row left, lane measure-lists round 2 2026-12-08: LanguageModelInference has none of
    # the inventory's operations (logits / loss / next-token methods), so the runtime inventory lists no *Inference
    # name and the row was dead; API_NOT_MEASURED keeps its reason for --api)
    ("mojolearn.Host*", "CPU host binding; the board never times a CPU route (AGENTS.md)"),
    ("mojolearn.host_*", "CPU host binding; the board never times a CPU route (AGENTS.md)"),
    # no peer library implements it
    ("mojolearn.resample.monte_carlo_integrate", "no pinned library has a plain seeded Monte Carlo integrator "
                                                 "(scipy.integrate.qmc_quad is quasi-Monte Carlo); "
                                                 "bench_board_algos.NOT_RACED"),
    ("mojolearn.ExperimentalTwoLevelFeatureFreq", "experimental one-tree depth-two helper; no peer library "
                                                  "implements it"),
    # getters, factories and metadata: no compute of their own
    ("mojolearn.model_selection.check_cv", "returns a splitter object; no compute"),
    ("mojolearn.model_selection.get_scorer", "returns a scorer object; its compute is the metric lanes'"),
    ("mojolearn.model_selection.get_scorer_names", "returns names; no compute"),
    ("mojolearn.model_selection.make_scorer", "returns a scorer object; its compute is the metric lanes'"),
    ("mojolearn.model_selection.default_folds", "returns fold row indices; no model compute"),
    ("mojolearn.model_selection.split_descriptor", "returns a split description; no compute"),
    ("mojolearn.training.accumulation_is_aligned", "a boolean check of two sizes; no compute"),
    ("mojolearn.training.numeric_mode_used", "getter; no compute"),
    ("mojolearn.training.vendor_used", "getter; no compute"),
    # `mojolearn.runtime_report` and `mojolearn.check` are `not_algorithm` rows of
    # packaging/native_only/manifest.json (like `vendor`, `gpu_arch`, `numeric_mode`), so the public inventory
    # leaves them out and they need no n/a row here; a row for them would be dead
    # (test_not_measured_and_indirect_rows_are_live).
    ("mojolearn.ensemble.catboost_auto_learning_rate", "a scalar formula of the row count; no array compute"),
    ("mojolearn.models.plan_for", "returns an import plan record; no compute"),
    ("mojolearn.import_model", "one-time model import (parse and weight load, disk-bound); the imported "
                               "program's compute is ops.Program, timed by neural/program-run"),
    # lane measure-lists-1 (2026-11-30): the 0.9.0 names the board does not time; every other 0.9.0 family has an
    # own-arm lane in tools/bench_board_families.py
    ("mojolearn.KaplanMeierFitter", "a sort and blocked scans over the unique times (lane gpu-owed: on the GPU "
                                    "too); no pinned GPU peer to race"),
    ("mojolearn.logrank_test", "runs on the CPU only ('gpu' raises ValueError); the board never times a CPU route"),
    ("mojolearn.multivariate_logrank_test", "runs on the CPU only ('gpu' raises ValueError); the board never times "
                                            "a CPU route"),
    ("mojolearn.false_discovery_control", "a float64 correction, a sort and one pass per set (lane gpu-owed: on "
                                          "the GPU too); no pinned GPU peer to race"),
    ("mojolearn.multipletests", "a float64 correction, a sort and one pass (lane gpu-owed: on the GPU too); no "
                                "pinned GPU peer to race"),
    ("mojolearn.select_features_by_iv", "a model-sized read of a fitted binning's d totals (one thread per "
                                        "feature); no array compute"),
    ("mojolearn.digest", "a digest of the caller's arrays (a hashing helper of the verification tooling); not a race"),
    ("mojolearn.johnson_lindenstrauss_min_dim", "a closed-form bound on a few scalars; no array compute"),
)


#: --api (lane measure-lists, 2026-12-08): the C library's public names (capi/mojolearn_api.json estimators and
#: functions) the board does not time, beyond NOT_MEASURED. Kept apart from NOT_MEASURED because these patterns
#: name C-library entries the 418-name runtime inventory does not list (that table's rows must stay live there).
API_NOT_MEASURED = (
    ("mojolearn.*StepLR", "learning-rate schedule: host lr_at calls, call overhead and not a race (Andrew "
                         "2026-11-17; race_fairness.lane_class rule 1c)"),
    ("mojolearn.*ExponentialLR", "learning-rate schedule: call overhead, not a race (Andrew 2026-11-17)"),
    ("mojolearn.*OneCycleLR", "learning-rate schedule: call overhead, not a race (Andrew 2026-11-17)"),
    ("mojolearn.*Inference", "CPU host binding (inference); the board never times a CPU route (AGENTS.md)"),
    ("mojolearn.verify*", "the verify command's own entries (a testing tool, never product work to time)"),
    ("mojolearn.conformance_*", "the cross-language conformance tooling; no compute"),
    ("mojolearn.check_verdict", "a verdict getter of the check tooling; no compute"),
    ("mojolearn.activity_*", "an activity marker pair; no compute"),
    ("mojolearn.*numeric_profile*", "getter or setter of the numeric profile; no compute"),
    ("mojolearn.set_numeric_mode", "a setter; no compute"),
    ("mojolearn.gpu_arch*", "getter; no compute"),
    ("mojolearn.runtime_report", "getter; no compute"),
    ("mojolearn.*.from_checkpoint*", "a loader (disk-bound parse and weight load); the loaded model's compute is "
                                     "its family's lane"),
    ("mojolearn.*.from_pretrained", "a loader (disk-bound); the loaded model's compute is its family's lane"),
    ("mojolearn.*.load", "a loader (disk-bound); the loaded model's compute is its family's lane"),
    ("mojolearn.*.from_file", "a loader (disk-bound); the loaded model's compute is its family's lane"),
    ("mojolearn.*.from_config", "a constructor from a config record; no compute"),
    ("mojolearn.*.parameter_registry", "a getter of the trainer's parameter names; no compute"),
    ("mojolearn.Distributed*", "multi-GPU, excluded from the single-GPU board (Andrew 2026-09-29, COVERAGE.md)"),
    ("mojolearn.PartitionedProgram", "multi-GPU program partition, excluded from the single-GPU board"),
    ("mojolearn.ReferenceShardedNeighbors", "multi-GPU (sharded reference), excluded from the single-GPU board"),
    ("mojolearn.Coordinator", "multi-GPU worker coordination, excluded from the single-GPU board"),
    ("mojolearn.*KFold", "a splitter: returns fold row indices, no model compute (the model_selection lanes time "
                         "the search that uses it)"),
    ("mojolearn.*Leave*Out", "a splitter: returns fold row indices, no model compute"),
    ("mojolearn.*ShuffleSplit", "a splitter: returns fold row indices, no model compute"),
    ("mojolearn.TimeSeriesSplit", "a splitter: returns fold row indices, no model compute"),
    ("mojolearn.PredefinedSplit", "a splitter: returns fold row indices, no model compute"),
    ("mojolearn._IterableCV", "a splitter wrapper; no compute"),
    ("mojolearn.ParameterGrid", "enumerates parameter combinations; no compute"),
    ("mojolearn.model_selection.ordered_fold", "returns fold row indices; no model compute"),
    ("mojolearn.model_selection.fold_pair", "returns fold row indices; no model compute"),
    ("mojolearn.*State", "a model state container (decode / training state); its compute is the block's lane"),
    ("mojolearn.*DecodeSession", "the decode session of a block: timed by the neural *-decode-n rows (one decode "
                                 "call for all tokens); a per-token loop is never a board row"),
    ("mojolearn.GenerationStream", "a token stream over CausalLM.generate; per-token Python iteration is never a "
                                   "board row"),
    ("mojolearn.Checkpoint*", "a checkpoint file reader (disk-bound); no compute"),
    ("mojolearn.SafetensorsFile", "a weight file reader (disk-bound); no compute"),
    ("mojolearn.TensorInfo", "metadata record; no compute"),
    ("mojolearn.ModelPlan", "an import plan record; no compute"),
    ("mojolearn.HFConfig*", "a config record; no compute"),
    ("mojolearn.LearningRateTable", "a precomputed learning-rate table: call overhead, not a race (Andrew "
                                    "2026-11-17)"),
    ("mojolearn.*LR", "learning-rate schedule: call overhead, not a race (Andrew 2026-11-17)"),
    ("mojolearn.ParamGroup", "an optimizer parameter-group record; no compute"),
    ("mojolearn.BatchFeed", "a batch supplier record; its compute is the training lane's"),
    ("mojolearn.BatchSource*", "a batch supplier record; its compute is the training lane's"),
    ("mojolearn.UserObjective", "a user-objective record; its compute is the optimizer lane's"),
    ("mojolearn.UserModel", "a user-model record; its compute is the MCMC lane's"),
    ("mojolearn.UserStateSpace", "a user state-space record; its compute is the filter lane's"),
    ("mojolearn.GraphIR", "a graph description; its compute is ops.Program (neural/program-run)"),
    ("mojolearn.BF16Weight", "a weight wrapper record; no compute"),
    ("mojolearn.Int8Weight", "a weight wrapper record; no compute"),
    ("mojolearn.*.has_*", "a capability getter; no compute"),
    ("mojolearn.state_hash", "a digest of a state; no compute to time"),
    ("mojolearn.*.write_*", "a file writer (disk-bound): the readers are timed (algos/reader-*)"),
    ("mojolearn.*.catalog", "a catalog listing; no compute"),
    ("mojolearn.*.supported_ops", "a listing; no compute"),
    ("mojolearn.*.verify_catalog_entry", "the verify tooling; no compute"),
    # (multi-GPU names match NOT_MEASURED's mojolearn.Parallel*; the several-GPU Sequential fit is a keyword,
    # Sequential.fit(devices=...), of a name the single-GPU lanes cover: excluded by the same standing rule)
)


def not_measured(name, api=False):
    for pattern, why in NOT_MEASURED + (API_NOT_MEASURED if api else ()):
        if fnmatch.fnmatchcase(name, pattern):
            return why
    return None


def _bb():
    import bench_board as B
    return B


def lane_tokens(family, lane):
    """The public-name tokens (as the drivers spell them, without `mojolearn.`) a lane calls."""
    B = _bb()
    key = "%s/%s" % (family, lane)
    if family == "algos":
        spec = B.ALGOS.LANES[lane]
        # a SelectKBest lane calls its score function inside the timed fit (bench_board_algos select-* lanes)
        return tuple(spec["ours"]) + ((spec["score_func"],) if spec.get("score_func") else ())
    if family == "neural":
        text = (B.NEURAL.LANE_TEXT.get(lane) or ("",))[0]
        found = re.findall(r"mojolearn\.([A-Za-z_][\w.]*?)\(", text)
        found = [re.sub(r"\.(load|from_pretrained|decode_session)$", "", t) for t in found]
        return tuple(dict.fromkeys(found + list(NEURAL_EXTRA.get(key, ()))))
    return DRIVER_CLASSES.get(key, ())


class Names:
    """Public alias -> inventory canonical name (aliases from public_runtime_inventory.public_names)."""

    def __init__(self, canonicals, groups):
        self.canonicals = set(canonicals)
        self.full, self.tail = {}, collections.defaultdict(set)
        for aliases in groups:
            members = set(aliases)
            target = next((c for c in sorted(members) if c in self.canonicals), None)
            if target is None:
                continue
            for a in members:
                self.full[a] = target
                self.tail[a.rsplit(".", 1)[-1]].add(target)
        for c in self.canonicals:
            self.full.setdefault(c, c)
            self.tail[c.rsplit(".", 1)[-1]].add(c)

    def resolve(self, token):
        """The canonical name of a lane token, or None (an unknown or ambiguous short name)."""
        hit = self.full.get("mojolearn." + token) or self.full.get(token)
        if hit:
            return hit
        cands = self.tail.get(token.rsplit(".", 1)[-1]) or set()
        return next(iter(cands)) if len(cands) == 1 else None


def inventory(root=REPO, tsv=None):
    """({canonical: {"family", "methods"}}, Names)."""
    import public_runtime_inventory as P
    rows = {}
    if tsv:
        for rec in P.read_tsv(Path(tsv)):
            r = rows.setdefault(rec["class"], {"family": rec["family"], "methods": []})
            r["methods"].append(rec["method"])
    else:
        for rec in P.inventory_rows(Path(root)):
            r = rows.setdefault(rec.public, {"family": rec.family, "methods": []})
            r["methods"].append(rec.method)
    groups = [[c, *aliases] for c, _origin, aliases in P.public_names(Path(root))]
    return rows, Names(rows, groups)


API_JSON = "capi/mojolearn_api.json"


def api_inventory(root=REPO):
    """({canonical: {"family", "methods"}}, Names) over the C library's public names (lane measure-lists,
    2026-12-08): every estimator of capi/mojolearn_api.json as mojolearn.<name>, every function as
    mojolearn.<path> (its module path: signal.lfilter, adapters.h5ad.read_h5ad), each function's bare name an alias
    when no other public name ends with it. Reads only the committed JSON (standard library)."""
    with open(Path(root, API_JSON)) as fh:
        doc = json.load(fh)
    rows, groups = {}, []
    for e in doc.get("estimators") or []:
        rows["mojolearn." + e["name"]] = {"family": e.get("family") or "", "methods": []}
    for f in doc.get("functions") or []:
        path = f.get("path") or f["name"]
        canon = "mojolearn." + path
        module = f.get("module") or (path.rsplit(".", 1)[0] if "." in path else "")
        rows[canon] = {"family": module, "methods": []}
        if path != f["name"]:
            groups.append([canon, "mojolearn." + f["name"]])
    return rows, Names(rows, groups)


def plans():
    """{vendor: {race id: race}} of the board plan and {vendor: set(race ids)} of the gate smoke plan."""
    B = _bb()
    import gpu_gap_campaign as G
    plan = {v: {r["id"]: r for r in B.plan_races(v, ["identical"])} for v in VENDORS}
    smoke = {v: {r["id"] for r in G.selected_plan(v, None, smoke=True, cpu_fallback=True)} for v in VENDORS}
    return plan, smoke


def stored_pairs(boards=None, root=REPO):
    """{vendor: {"family/lane": Counter(MATCHED|unchecked|refused)}} over the stored main boards."""
    B = _bb()
    out = {}
    for vendor, rel in (boards or MAIN_BOARDS).items():
        path = Path(root, rel)
        counts = collections.defaultdict(collections.Counter)
        if path.is_file():
            doc = json.loads(path.read_text())
            rep = B.pair_report(doc)
            for state in ("unchecked", "refused"):
                for row in rep[state]:
                    counts[lane_key(row["race"])][state] += 1
            for rid, rr in (doc.get("races") or {}).items():
                for c in rr.get("cells") or []:
                    if (B.PAIR.is_opponent(c) and c.get("median_ms") and c.get("status") in B.TIMED_STATUSES
                            and B.PAIR.params_state(rr, c)[0] == B.PAIR.PAIR_MATCHED):
                        counts[lane_key(rid)]["MATCHED"] += 1
                counts[lane_key(rid)]["raced"] += 1
        out[vendor] = counts
    return out


def refused_by_name(keys):
    """'arm: reason; ...' of the opponents the algos lanes `keys` refuse by name (bench_board_algos LANES
    `refused`, printed by not_planned), or ''."""
    B = _bb()
    out = []
    for k in keys:
        fam, lane = k.split("/", 1)
        if fam == "algos":
            out += ["%s: %s" % (a, str(why)[:160]) for a, why in sorted(B.ALGOS.LANES[lane].get("refused", {}).items())]
    return "; ".join(out)


def lane_key(race_id):
    return "/".join(str(race_id).split("/")[:2])


def lane_map(plan):
    """{"family/lane": {"vendors": {vendor: [race ids]}, "tokens", "opponents": {vendor: [...]}, "infer"}}."""
    B = _bb()
    lanes = {}
    for vendor, races in plan.items():
        for rid, r in races.items():
            key = "%s/%s" % (r["family"], r["lane"])
            e = lanes.setdefault(key, {"vendors": {}, "opponents": {}, "tokens": lane_tokens(r["family"], r["lane"]),
                                       "infer": _has_infer(B, r)})
            e["vendors"].setdefault(vendor, []).append(rid)
            e["opponents"][vendor] = sorted(set(e["opponents"].get(vendor, [])) | set(r.get("opponents") or []))
    return lanes


def _has_infer(B, race):
    if race["family"] == "algos":
        return bool(B.ALGOS.has_infer(race["lane"]))
    try:
        return bool(B.INFER.plan_cells(dict(race)))
    except Exception:  # noqa: BLE001 - a planner without inference cells for this family
        return False


def coverage(root=REPO, inventory_tsv=None, boards=None, api=False):
    """`api` (lane measure-lists, 2026-12-08): the C library's names (api_inventory) instead of the runtime
    inventory, with API_NOT_MEASURED beside NOT_MEASURED."""
    rows, names = api_inventory(root) if api else inventory(root, inventory_tsv)
    plan, smoke = plans()
    lanes = lane_map(plan)
    pairs = stored_pairs(boards, root)
    by_name = collections.defaultdict(list)
    unresolved = {}
    for key, e in sorted(lanes.items()):
        for token in e["tokens"]:
            canonical = names.resolve(token)
            if canonical is None:
                unresolved.setdefault(key, []).append(token)
                continue
            by_name[canonical].append(key)
    out = []
    for name in sorted(rows):
        r = rows[name]
        keys = sorted(set(by_name.get(name, [])))
        if not keys and name in INDIRECT and INDIRECT[name][0] in lanes:
            lane, why = INDIRECT[name]
            out.append(dict(name=name, family=r["family"], recipe="%s[indirect]" % lane,
                            smoke="yes" if all(rid in smoke[v] for v, rids in lanes[lane]["vendors"].items()
                                               for rid in rids) else "NO",
                            opponent="-", params_state="see " + lane, action="covered (indirect: %s)" % why))
            continue
        if not keys:
            why = not_measured(name, api)
            out.append(dict(name=name, family=r["family"], recipe="-", smoke="-", opponent="-",
                            params_state="-", action=("n/a: " + why) if why else "add-recipe"))
            continue
        recipe = ",".join("%s[%s]" % (k, "fit+infer" if lanes[k]["infer"] else "fit") for k in keys)
        in_smoke = all(rid in smoke[v] for k in keys for v, rids in lanes[k]["vendors"].items() for rid in rids)
        opp = ";".join("%s:%s" % (v[:2] if v == "nvidia" else v, "|".join(
            sorted({a for k in keys for a in lanes[k]["opponents"].get(v, [])})) or "none") for v in VENDORS)
        counts = collections.Counter()
        raced = 0
        for v in VENDORS:
            for k in keys:
                c = pairs.get(v, {}).get(k) or {}
                raced += c.get("raced", 0)
                for s in ("MATCHED", "unchecked", "refused"):
                    counts[s] += c.get(s, 0)
        has_opp = any(lanes[k]["opponents"].get(v) for k in keys for v in VENDORS)
        if not has_opp:
            refused = refused_by_name(keys)
            if refused:
                state = "refused-by-name"
                action = "covered (ours alone; opponent refused by name, listed in not_planned: %s)" % refused
            else:
                state, action = "no-opponent", "covered (ours alone: no peer library implements it on these vendors)"
        elif not raced:
            state, action = "not raced", "race"
        else:
            state = "MATCHED=%d unchecked=%d refused=%d" % (counts["MATCHED"], counts["unchecked"], counts["refused"])
            action = "covered" if counts["MATCHED"] and not (counts["unchecked"] or counts["refused"]) else "re-race"
        if not in_smoke:
            action += "; smoke-missing"
        out.append(dict(name=name, family=r["family"], recipe=recipe, smoke="yes" if in_smoke else "NO",
                        opponent=opp, params_state=state, action=action))
    return out, unresolved


COLUMNS = ("name", "family", "recipe", "smoke", "opponent", "params_state", "action")


def to_tsv(rows):
    lines = ["\t".join(COLUMNS)]
    lines += ["\t".join(str(r[c]) for c in COLUMNS) for r in rows]
    return "\n".join(lines) + "\n"


def summary(rows):
    c = collections.Counter(r["action"].split(":")[0].split(";")[0].split(" (")[0] for r in rows)
    return dict(names=len(rows), actions=dict(sorted(c.items())),
                smoke_missing=sum(r["smoke"] == "NO" for r in rows))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path)
    p.add_argument("--inventory-tsv", help="a saved public_runtime_inventory.py --out TSV (faster than the walk)")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--api", action="store_true",
                   help="the C library's public names (capi/mojolearn_api.json estimators and functions) instead of "
                        "the runtime inventory")
    args = p.parse_args(argv)
    rows, unresolved = coverage(REPO, args.inventory_tsv, api=args.api)
    if args.out:
        args.out.write_text(to_tsv(rows))
    s = summary(rows)
    s["unresolved_lane_tokens"] = unresolved
    print(json.dumps(s, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
