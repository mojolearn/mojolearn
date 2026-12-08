#!/usr/bin/env python3
"""Source metadata bridge: Apple FAST tree ideas -> core library arms -> shared A/B runner.

No product imports, compiler invocation or device work occurs in this module.
The original lane JSON remains the single source of idea/switch definitions.
Uncompiled, unverified, unmeasured: these are source-level route descriptions.

Rewritten 2026-12-08 (lane old-python-tools round 2, G5): the old text (`git show
78147d0095:tools/apple_fast_tree_integration.py`) named one old Python binding per tree family
(`bindings/build_<family>.sh` -> `_mojolearn_<family>.so`) and an identical-mode `_mojolearn.so` as input
transport. That package is not used (AGENTS.md "The old Python-only code is not used"). Every family is now
in ONE core C library per column and mode, so an arm is ONE library: the Metal column in the fast mode,
`libmojolearn_core_metal_fast`, compiled by `tools/ops/capi_build.sh --target metal --mode fast` with the
arm's `-D` defines, and loaded by the shipped adapter (`mojolearn_capi`) through MOJOLEARN_LIB_DIR (the
arm's directory) and MOJOLEARN_LIB_NAME. The adapter owns input transport, so there are no support
libraries and no identical-mode transport artifact (both removed: the decision they made is gone).
The tree families an idea touches are kept as metadata (`core_families`); they are source closure, not
build artifacts.
"""
from __future__ import annotations

from pathlib import Path

TREE_IDS = tuple(f"AFT_{lane}{i:02d}" for lane in "FGNP" for i in range(1, 13))
PIPELINE = "experiments/apple_fast_trees/pipeline.py"
FOREST_DRIVER = "bench/speed/forest_speed_arm.py"
EXPANDED_DRIVER = "tools/bench_board_algos.py"
GBDT_LANES = (
    "gbdt-symmetric", "gbdt-symmetric-1000", "gbdt-depthwise", "gbdt-lossguide",
    "gbdt-categorical", "gbdt-ordered", "gbdt-multiclass",
    "gbdt-rank-pairlogit", "gbdt-rank-yetirank",
)
RF_EXPANDED = (
    "decision-tree-clf", "decision-tree-reg", "bagging-clf", "bagging-reg",
    "adaboost-clf", "adaboost-reg", "dart", "dart-reg",
)

# The one core library an Apple FAST tree arm is: column metal, mode fast (capi_build.sh names it
# libmojolearn_core_<target>_<mode>; the adapter takes the name without the lib prefix and suffix).
LIBRARY_TARGET = "metal"
LIBRARY_MODE = "fast"
LIBRARY_NAME = f"mojolearn_core_{LIBRARY_TARGET}_{LIBRARY_MODE}"
LIBRARY_BUILDER = "tools/ops/capi_build.sh"
LIBRARY_BUILD_ARGV = ("bash", LIBRARY_BUILDER, "--target", LIBRARY_TARGET, "--mode", LIBRARY_MODE)
LIBRARY_OUTPUT = f"build/capi/lib{LIBRARY_NAME}.dylib"
# capi_build.sh takes the column's and the mode's defines only: it has no channel for an arm's extra
# `-D MOJOLEARN_..._FAST_...` defines yet (and writes one fixed output path per column and mode). Until it
# has one, an A/B arm cannot be built from it; say so rather than reach for the old bindings/build_*.sh.
LIBRARY_DEFINES_GAP = ("tools/ops/capi_build.sh accepts no per-arm -D defines and writes one fixed "
                       "build/capi path per column/mode: an arm build needs an extra-defines channel there")


def library_environment(arm_dir: str = "{arm_dir}") -> dict[str, str]:
    """How a worker loads an arm's library through the shipped adapter (`import mojolearn_capi`)."""
    return {"MOJOLEARN_LIB_DIR": arm_dir, "MOJOLEARN_LIB_NAME": LIBRARY_NAME}


def route(ident: str) -> dict:
    """Core families and source recipes, never proof of candidate dispatch."""
    lane, number = ident[0], int(ident[1:])
    families, forest, expanded, gaps = [], [], [], []
    if lane == "F":
        if number <= 5:
            families, forest, expanded = ["rf"], ["rf"], list(RF_EXPANDED)
        elif number <= 9:
            families, forest, expanded = ["trees"], ["et"], ["random-trees-embedding"]
            gaps.append("DecisionTree splitter=random needs its own full recipe; saved decision-tree rows use best")
        else:
            families, forest = ["svm"], ["iforest"]
            gaps.append("Declare resident IsolationForest fit, score_samples and decision_function boundaries separately")
        if number == 3:
            gaps.append("Must reach the device-loop small-node histogram route")
        if number == 8:
            gaps.append("Need workloads whose complete-tree groups exceed the old row-slot budget")
        if number == 9:
            gaps.append("Existing tiled range admission must be reached")
    elif lane == "G":
        families = ["gbdt"]
        if number <= 4:
            forest = ["gbdt-symmetric", "gbdt-symmetric-1000", "gbdt-ordered"]
            gaps.append("Categorical SymmetricTree needs a separate recipe; gbdt-categorical selects Lossguide")
        elif number in (5, 6, 8):
            forest = list(GBDT_LANES)
            if number == 8:
                forest.remove("gbdt-ordered")
                gaps.append("Ordered fused apply is G12; G08 needs a caller of the shared partition apply")
        elif number == 7:
            forest = ["gbdt-symmetric", "gbdt-symmetric-1000", "gbdt-depthwise", "gbdt-lossguide"]
            gaps.append("Single-target Apple walker required; categorical CTR_PERM_BATCH can bypass it")
        elif number in (9, 10):
            forest = ["gbdt-categorical"]
            gaps.append("Ordered categorical recipe required; saved ordered datasets declare no categorical columns")
        else:
            forest = ["gbdt-ordered"]
            gaps.append("Single-iteration ordered batch route only; multi-iteration fallback needs separate quality coverage")
    elif lane == "N":
        families = ["gbdt"]
        if number == 1:
            forest = ["gbdt-lossguide", "gbdt-categorical"]
        elif number in (2, 4):
            forest = ["gbdt-depthwise", "gbdt-lossguide", "gbdt-categorical"]
        elif number in (3, 6):
            forest = ["gbdt-depthwise"]
            gaps.append("Fused row-index partition required; Lossguide bypasses this chain")
        elif number == 5:
            gaps.append("Depthwise device selection requires min_split_gain unset/negative; board sets 0.0 and does not reach it")
        elif number in (7, 8):
            forest = ["gbdt-rank-pairlogit"]
            gaps.append("Explicit pairs/weights also need a full recipe; default board uses grouped PairLogit")
        else:
            forest = ["gbdt-rank-yetirank"]
            if number in (11, 12):
                gaps.append("Estimation paths need explicit multi-iteration/reuse coverage, not only default search derivatives")
            if number == 12:
                gaps.append("QueryRMSE recipe: tools/speed_gbdt_rank.py --library ours --loss QueryRMSE; audit its full-data boundary")
    elif lane == "P":
        if number <= 4:
            families, forest = ["rf", "trees"], ["rf", "et"]
            expanded = list(RF_EXPANDED)
            engine = "default ordered resident" if number in (2, 4) else "lane groves via the equal ORDERED_RESIDENT_OFF prerequisite"
            gaps.append(f"Inference recipe must reach {engine}; fitting alone cannot exercise P{number:02d}")
            if number == 4:
                gaps.append("Classifier label prediction must reach resident first-max argmax")
        elif number in (5, 6):
            families, forest = ["gbdt"], list(GBDT_LANES)
            gaps.append("Resident public prediction must be consumed; raw/probability/class requests need distinct coverage")
            if number == 5:
                forest = [x for x in forest if x not in ("gbdt-depthwise", "gbdt-lossguide", "gbdt-categorical")]
                gaps.append("Oblivious packed prediction only; same packed prerequisite in A and B")
        elif number <= 10:
            families, expanded = ["x_trees"], ["tree-shap"]
            gaps.append("Saved TreeSHAP has intrinsic X/Xq subsets and excludes model preparation; provide uncapped full-data preparation/use recipe")
        else:
            families, expanded = ["x_trees"], ["dart", "dart-reg"]
    else:
        raise ValueError(f"Unknown tree lane: {ident}")
    return {
        "core_families": families,
        # Every family is in the one core library: the arm's artifact is that library (kept under this key
        # for the catalog readers, tools/six_lane_catalog.py and workload_template's required_bindings).
        "candidate_bindings": [LIBRARY_NAME],
        "library_build": {"argv": list(LIBRARY_BUILD_ARGV), "output": LIBRARY_OUTPUT,
                          "environment": library_environment(), "defines_gap": LIBRARY_DEFINES_GAP},
        "saved_workloads": [
            *[{"driver": FOREST_DRIVER, "lane": x} for x in forest],
            *[{"driver": EXPANDED_DRIVER, "lane": x} for x in expanded],
        ],
        "pending_recipe_coverage": gaps,
        "coverage_status": "source_mapping_only_full_dataset_and_reach_evidence_pending",
    }


def closure(ids: list[str]) -> dict:
    """One core library per arm (A and B), each built with that arm's defines; no support artifacts."""
    routes = {ident: route(ident) for ident in ids}
    families = sorted({f for item in routes.values() for f in item["core_families"]})
    return {"core_families": families, "candidate_libraries": [LIBRARY_NAME], "support_libraries": [],
            "library_build": {"argv": list(LIBRARY_BUILD_ARGV), "output": LIBRARY_OUTPUT,
                              "environment": library_environment(), "defines_gap": LIBRARY_DEFINES_GAP},
            "routes": routes}


def manifest_path(idea: str, root: Path) -> Path:
    return root / "experiments/apple_fast_trees" / (idea[4] + ".json")


def workload_template(ids: list[str]) -> dict:
    """An intentionally non-runnable inventory; never invent dataset evidence."""
    routes = closure(ids)["routes"]
    grouped = {}
    for ident, item in routes.items():
        for workload in item["saved_workloads"]:
            grouped.setdefault((workload["driver"], workload["lane"]), []).append(ident)
    cases = []
    for (driver, lane), covers in sorted(grouped.items()):
        adapter = "capture_forest.py" if driver == FOREST_DRIVER else "capture_algos.py"
        argv = ["{python}", "{repo}/experiments/apple_fast_trees/" + adapter,
                "--lane", lane, "--dataset", "REPLACE_WITH_FULL_DATASET", "--output", "{output}"]
        if driver == FOREST_DRIVER:
            argv += ["--infer"]
        else:
            argv += ["--data", "REPLACE_WITH_FULL_PREPARED_DATA_DIRECTORY"]
        cases.append({
            "id": lane, "covers": covers, "saved_driver": driver, "saved_lane": lane,
            "argv": argv, "result_contract": "aft-full-workload-v1",
            "required_bindings": sorted({b for ident in covers for b in routes[ident]["candidate_bindings"]}),
            "environment": library_environment(),
            "dataset_files": [], "dataset_version": None, "split": None, "actual_dataset": None,
            "input_array_sha256": None,
            "dimensions": None, "estimator_settings": None, "timed_boundary": None,
            "intrinsic_caps": None, "route_conditions": None, "full_dataset_coverage": False,
            "note": "Split cases by actual estimator/task and full dataset. Recipe fields must describe the actual executed workload, including regression, weights, query and multiclass variants. The worker drives the shipped adapter (mojolearn_capi) over the arm's core library.",
        })
    return {"schema": 1, "ids": ids, "source_sha": None, "status": "template_not_runnable",
            "cases": cases, "coverage": {ident: item["pending_recipe_coverage"] for ident, item in routes.items()},
            "remaining": "Bind actual dataset hashes/splits/dimensions/settings; add missing route variants, neighboring shapes and a non-board full dataset. No inferred completion from saved board lanes."}


def manifests(root: Path) -> list[dict]:
    # Lazy metadata import avoids any product/runtime dependency and lets the
    # shared runner continue to work in older fixture roots without this catalog.
    from apple_fast_tree_ideas import load_cards, selection
    cards = load_cards(root)
    output = []
    for ident, card in sorted(cards.items()):
        pair = selection(cards, [ident])
        plan = closure([ident])
        idea = "AFT_" + ident  # Legacy F01/N01 IDs belong to other campaigns.
        common = ["{python}", PIPELINE]
        stages = {}
        for stage in ("validate", "time", "run"):
            stages[stage] = common + ["run", "--ids", ident, "--arms", "{output}/arms",
                                      "--output", "{output}/" + stage, "--stage", stage]
        output.append({
            "schema": 1, "id": idea, "title": card["title"], "mode": "fast", "vendors": ["apple"],
            "status": "source_ready", "qualification_status": card["status"], "blocker": None,
            "implementation_paths": list(dict.fromkeys(card["source_paths"] + [PIPELINE, "experiments/apple_fast_trees/capture_forest.py", "experiments/apple_fast_trees/capture_algos.py", "tools/apple_fast_tree_ideas.py", "tools/apple_fast_tree_integration.py"])),
            "validation_paths": [PIPELINE, "tools/performance_full_ab_queue.py"],
            "candidate_defines": pair["B"]["defines"], "baseline_defines": pair["A"]["defines"],
            "depends_on": [], "quality_gates": card["quality_gates"],
            "build_argv": common + ["build", "--ids", ident, "--output", "{output}/arms", "--source-sha", "{source_sha}"],
            "validation_argv": stages["validate"], "timing_argv": stages["time"], "run_argv": stages["run"],
            "paired_build": True, "build_uses_compile_slot": True, "output_kind": "directory",
            "timing_contract": "Full-dataset public operation with preparation, required synchronization and consumed outputs; fit, cold/repeated prediction and explanation preparation/use separately. Explicit frozen workload recipes required; no diagnostic substitute.",
            "source_record": f"experiments/apple_fast_trees/{ident[0]}.json", "source_card_id": ident,
            "integration": plan, "default_enabled": False, "samples": 0,
            "required_workload_environment": "MOJOLEARN_AFT_WORKLOADS",
            "full_workload_status": "pending_actual_dataset_provenance_and_complete_caller_coverage",
        })
    return output
