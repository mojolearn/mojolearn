#!/usr/bin/env python3
"""Explicit future Apple FAST tree paired build/full-workload integration.

This program was written, not executed, for the owner's source-only task.
There is no implicit build during a run and no diagnostic fixture fallback.
The shared full A/B queue owns serial warmup/scored scheduling and receipts.

Rewritten 2026-12-08 (lane old-python-tools round 2, G5b) over the core C library: the old text
(`git show d644b934fd:experiments/apple_fast_trees/pipeline.py`) built one old Python binding per tree
family plus an identical-mode transport binding, copied the old package into each worker and checked the
binding modules it reported. That package is not used (AGENTS.md "The old Python-only code is not used").
An arm (A, B) is now ONE core library, the Metal column in the fast mode, built by
`tools/ops/capi_build.sh --target metal --mode fast --define ... --out-dir <arms>/<arm>` and loaded by the
worker through the shipped adapter (`mojolearn_capi`, python_capi/ on PYTHONPATH) with MOJOLEARN_LIB_DIR =
the arm's directory and MOJOLEARN_LIB_NAME = mojolearn_core_metal_fast. Removed with it: the support
bindings, the identical transport artifact and the package copy (the adapter owns input transport).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from apple_fast_tree_ideas import ids_from_text, load_cards, selection
import apple_fast_cards  # the lane cards live in cards.json; <lane>.json is each lane's address
from apple_fast_tree_integration import (LIBRARY_BUILDER, LIBRARY_MODE, LIBRARY_NAME, LIBRARY_TARGET, closure,
                                         library_environment)

ADAPTER = ROOT / "python_capi"  # the shipped adapter package mojolearn_capi
THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "MOJOLEARN_BENCH_THREADS")


def write(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def frozen(source: str | None = None) -> str:
    current = git("rev-parse", "HEAD")
    require(source is None or current == source, "source freeze changed")
    require(not git("status", "--porcelain"), "commit source before a frozen A/B job")
    return current


def queued_host(build: bool = False) -> str:
    require(os.environ.get("MOJOLEARN_PERFORMANCE_QUEUE_JOB") == "1", "use an explicitly authorized queued job")
    require(sys.platform == "darwin", "Apple tree experiments require macOS")
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    require(("Apple M2" in chip) if build else ("Apple M3 Ultra" in chip),
            "build on the M2; full FAST A/B execution belongs on the M3 Ultra")
    return chip


def external(path: Path) -> Path:
    path = path.resolve()
    require(not path.is_relative_to(ROOT), "artifacts/evidence must be outside the source worktree")
    return path


def library_file() -> str:
    """The arm's one artifact: capi_build.sh writes lib<name>.dylib into the arm's --out-dir (macOS only here)."""
    return f"lib{LIBRARY_NAME}.dylib"


def arm_environment() -> dict[str, str]:
    env = dict(os.environ)
    for key in THREAD_LIMITS:
        env.pop(key, None)
    # The column and the mode are the library's name (the adapter reads them back through column()); the old
    # MOJOLEARN_VENDOR / MOJOLEARN_NUMERIC_MODE / MOJOLEARN_TARGET_COLUMN choices are gone with the old package.
    for key in ("MOJOLEARN_VENDOR", "MOJOLEARN_NUMERIC_MODE", "MOJOLEARN_TARGET_COLUMN", "MOJOLEARN_LIB_DIR"):
        env.pop(key, None)
    env.update(MOJOLEARN_LIB_NAME=LIBRARY_NAME)
    return env


def build(args) -> None:
    chip = queued_host(build=True)
    source = frozen(args.source_sha)
    ids = ids_from_text(args.ids)
    selected = selection(load_cards(), ids)
    plan = closure(ids)
    require(plan["candidate_libraries"] == [LIBRARY_NAME] and not plan["support_libraries"],
            "an Apple FAST tree arm is exactly one core library")
    output = external(args.output)
    output.mkdir(parents=True, exist_ok=False)
    slot = ROOT / "tools/compile_slot.sh"
    require(slot.is_file(), "existing compile-slot semaphore is required")
    receipt = {"schema": 1, "source_sha": source, "selection": selected, "binding_plan": plan,
               "numeric_mode": LIBRARY_MODE, "vendor": "apple", "column": LIBRARY_TARGET, "chip": chip,
               "status": "BUILDING", "artifacts": {}, "quality_status": "pending"}

    def one(arm: str, defines: list[str]) -> dict:
        arm_dir = output / arm
        destination = arm_dir / library_file()
        env = arm_environment()
        # One compiler job as before. MOJOLEARN_NUMERIC_MODE=fast is set for the compile slot only: it is how the
        # slot refuses a dedicated Apple FAST build while that programme is paused (tools/compile_slot.sh).
        env.update(MOJOLEARN_NUMERIC_MODE=LIBRARY_MODE, MOJOLEARN_COMPILE_JOBS="1")
        argv = ["bash", str(slot), "bash", LIBRARY_BUILDER, "--target", LIBRARY_TARGET, "--mode", LIBRARY_MODE]
        for define in defines:
            argv += ["--define", define]
        argv += ["--out-dir", str(arm_dir)]
        arm_dir.mkdir(parents=True, exist_ok=False)
        log = output / (arm + ".build.log")
        with log.open("x") as stream:
            rc = subprocess.run(argv, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        require(rc == 0, f"arm {arm} library build failed rc={rc}; full log: {log}")
        require(destination.is_file(), f"builder did not produce {destination}")
        return {"library": LIBRARY_NAME, "source_sha": source, "numeric_mode": LIBRARY_MODE, "vendor": "apple",
                "target_column": LIBRARY_TARGET, "defines": defines, "build_argv": argv[2:], "sha256": sha(destination),
                "path": str(destination.relative_to(output)), "build_log": str(log)}

    try:
        for arm in ("A", "B"):
            key = arm + "/" + library_file()
            receipt["artifacts"][key] = one(arm, selected[arm]["defines"])
        frozen(source)
        receipt["status"] = "BUILT_UNQUALIFIED"
    except Exception as error:
        receipt.update(status="BUILD_FAILED", error=str(error))
        write(output / "manifest.json", receipt)
        raise
    write(output / "manifest.json", receipt)


def read_arms(path: Path, ids: list[str]) -> dict:
    manifest = json.loads((path / "manifest.json").read_text())
    require(manifest["status"] == "BUILT_UNQUALIFIED", "build is incomplete or failed")
    source = frozen(manifest["source_sha"])
    selected = selection(load_cards(), ids)
    require(manifest["selection"] == selected, "arm selection/defines changed since build")
    require(manifest["binding_plan"] == closure(ids), "library closure changed")
    require(manifest["numeric_mode"] == LIBRARY_MODE and manifest["vendor"] == "apple"
            and manifest.get("column") == LIBRARY_TARGET, "wrong arm mode/vendor/column")
    expected = {arm + "/" + library_file() for arm in ("A", "B")}
    require(set(manifest["artifacts"]) == expected, "artifact closure is incomplete")
    for name, artifact in manifest["artifacts"].items():
        require(artifact["path"] == name and artifact["source_sha"] == source, "artifact provenance changed")
        require(artifact["library"] == LIBRARY_NAME, "artifact is another library: " + name)
        require(sha(path / name) == artifact["sha256"], "artifact hash changed: " + name)
        require(artifact["defines"] == selected[name[0]]["defines"], "artifact defines changed: " + name)
    return manifest


def read_recipes(path: Path, ids: list[str], source: str) -> dict:
    recipe = json.loads(path.read_text())
    require(recipe.get("schema") == 1, "workload schema must be 1")
    require(recipe.get("source_sha") == source and recipe.get("ids") == ids, "workloads belong to another freeze/selection")
    require(recipe.get("cases"), "no full-workload recipes supplied")
    covered = set()
    for case in recipe["cases"]:
        require(case.get("full_dataset_coverage") is True, case["id"] + ": full-dataset coverage is pending")
        require(case.get("dataset_files") and case.get("dataset_version") and case.get("split"), "missing dataset provenance")
        require(case.get("dimensions") and case.get("estimator_settings") and case.get("timed_boundary"), "missing workload contract")
        require(isinstance(case.get("intrinsic_caps"), list), "intrinsic lane caps must be audited explicitly (an empty list means none)")
        require(case.get("actual_dataset"), "actual loader dataset name is required; silent fallback is forbidden")
        require(case.get("input_array_sha256"), "freeze the actual prepared input-array digest, not only a cache-file hash")
        require(case.get("required_bindings") and case.get("covers") and case.get("route_conditions"), "missing public caller/route mapping")
        require(set(case["covers"]) <= set(ids), "case references an unselected experiment")
        require(set(case["required_bindings"]) <= set(closure(ids)["candidate_libraries"]), "case requests an unrelated candidate library")
        require(case.get("argv") and all(isinstance(x, str) and x for x in case["argv"]), "case needs an actual full-workload worker argv")
        require(case.get("result_contract") == "aft-full-workload-v1", "worker must emit the declared full-workload result protocol")
        covered.update(case["covers"])
        for dataset in case["dataset_files"]:
            require(sha(Path(dataset["path"])) == dataset["sha256"], "dataset hash does not match frozen recipe")
    require(covered == set(ids), "some selected experiments have no full-workload case")
    require(len({case["id"] for case in recipe["cases"]}) == len(recipe["cases"]), "duplicate case IDs")
    return recipe


def queue_config(args, output: Path, manifest: dict, recipe: dict, recipe_path: Path) -> dict:
    jobs = []
    for case in recipe["cases"]:
        require(case["id"] and all(c.isalnum() or c in "_-" for c in case["id"]), "case ID must be a path-safe name")
        argv = [sys.executable, str(Path(__file__).resolve()), "worker", "--ids", args.ids,
                "--arms", str(args.arms.resolve()), "--recipes", str(recipe_path), "--case", case["id"],
                "--arm", "{arm}", "--phase", "{phase}", "--output", "{output}"]
        jobs.append({
            "key": case["id"], "mode": "fast", "dataset_sha256": {x["path"]: x["sha256"] for x in case["dataset_files"]},
            "dimensions": case["dimensions"], "estimator_settings": case["estimator_settings"],
            "timed_boundary": case["timed_boundary"], "intrinsic_caps": case["intrinsic_caps"],
            "full_dataset_coverage": True, "artifact_provenance": manifest,
            "arms": {arm: {"argv": argv, "environment": {}} for arm in ("A", "B")},
            "timeout_seconds": case.get("timeout_seconds", 86400),
        })
    return {"source_sha": manifest["source_sha"], "repo": str(ROOT), "vendor": "apple", "jobs": jobs,
            "environment": {"MOJOLEARN_PERFORMANCE_QUEUE_JOB": "1"}, "quality_status": "pending"}


def run(args) -> None:
    queued_host()
    ids = ids_from_text(args.ids)
    arms = external(args.arms)
    manifest = read_arms(arms, ids)
    configured = args.recipes or os.environ.get("MOJOLEARN_AFT_WORKLOADS")
    require(bool(configured), "supply --recipes or MOJOLEARN_AFT_WORKLOADS; reduced fixtures are not substitutes")
    recipe = read_recipes(Path(configured), ids, manifest["source_sha"])
    # Only the shared runner (or an explicit manual receipt) may admit timing.
    # Validation also uses full workloads but never manufactures gate passes.
    if args.stage in ("time", "run"):
        receipt_path = args.quality_receipt or os.environ.get("MOJOLEARN_AFT_QUALITY_RECEIPT")
        require(bool(receipt_path), "time/run requires an explicit source-matched quality receipt")
        quality = json.loads(Path(receipt_path).read_text())
        require(quality.get("source_sha") == manifest["source_sha"] and quality.get("status") == "PASS", "quality receipt not admitted")
        gates = {gate for ident in ids for gate in load_cards()[ident]["quality_gates"]}
        require(all(quality.get("gates", {}).get(gate) == "PASS" for gate in gates), "not all declared quality gates passed")
        if len(ids) == 1:
            require(quality.get("id") == "AFT_" + ids[0], "quality receipt covers another idea")
        else:
            require(quality.get("ids") == ids and quality.get("selection") == manifest["selection"], "combination quality receipt mismatch")
        require(quality.get("mode") == "fast" and quality.get("vendor") == "apple", "quality receipt mode/vendor mismatch")
        require(quality.get("workload_sha256") == sha(Path(configured)), "quality receipt covers a different workload contract")
        if len(ids) == 1:
            lane_card = "experiments/apple_fast_trees/" + ids[0][0] + ".json"
            require(quality.get("manifest_sha256") == apple_fast_cards.digest(lane_card, ROOT), "quality receipt covers another idea record")
    output = external(args.output)
    output.mkdir(parents=True, exist_ok=False)
    retained = output / "workloads.json"
    write(retained, recipe)
    config = queue_config(args, output, manifest, recipe, retained)
    write(output / "queue.json", config)
    with (output / "queue.log").open("x") as stream:
        rc = subprocess.run([sys.executable, str(ROOT / "tools/performance_full_ab_queue.py"),
                             "--config", str(output / "queue.json"), "--output", str(output / "cells")],
                            cwd=ROOT, env=arm_environment(), stdout=stream, stderr=subprocess.STDOUT).returncode
    write(output / "pipeline-receipt.json", {"ids": ids, "source_sha": manifest["source_sha"], "stage": args.stage,
          "returncode": rc, "status": "CAPTURED_REQUIRES_QUALITY_REVIEW" if rc == 0 else "FAILED",
          "quality_status": "pending", "promotion_authorized": False, "coverage": recipe.get("coverage", "pending"),
          "source_route_obligations": closure(ids)["routes"], "queue_receipt": str(output / "cells/results.json")})
    require(rc == 0, "full-workload queue failed; preserve queue.log and per-cell evidence")


def worker(args) -> None:
    queued_host()
    ids = ids_from_text(args.ids)
    manifest = read_arms(args.arms.resolve(), ids)
    recipe = read_recipes(args.recipes, ids, manifest["source_sha"])
    case = next(item for item in recipe["cases"] if item["id"] == args.case)
    output = external(args.output)
    workspace = output.parent / (args.phase + "-" + args.arm + "-worker")
    workspace.mkdir(parents=True, exist_ok=False)
    # The arm's library is loaded in place from its hash-checked arm directory (read_arms); the adapter comes from
    # the frozen source tree. No package copy: the old package and its doors are not used.
    arm_dir = (args.arms / args.arm).resolve()
    key = args.arm + "/" + library_file()
    expected = {**manifest["artifacts"][key], "installed_path": str(arm_dir / library_file())}
    raw = workspace / "result.json"
    substitutions = {"repo": str(ROOT), "python": sys.executable, "output": str(raw),
                     "arm": args.arm, "phase": args.phase, "package": str(ADAPTER), "work": str(workspace),
                     "arm_dir": str(arm_dir)}
    argv = [token.format_map(substitutions) for token in case["argv"]]
    env = arm_environment()
    # User-site packages cannot silently supply another Mojolearn; the library is the arm's, named by the
    # environment, and the worker must additionally report what it loaded.
    env.update(library_environment(str(arm_dir)))
    env.setdefault("MOJOLEARN_RUNTIME_LIB_DIR", str(ROOT / ".pixi/envs/default/lib"))
    env.update(PYTHONPATH=str(ADAPTER), PYTHONNOUSERSITE="1", MOJOLEARN_BENCH_INSTALLED="1",
               MOJOLEARN_SPEED_EXPECTED_VENDOR="metal", MOJOLEARN_SPEED_SIZE="shipped",
               MOJOLEARN_SPEED_ROUNDS="1", MOJOLEARN_AFT_CAPTURE="1", MOJOLEARN_AFT_EXTERNAL_WARMUP="1",
               MOJOLEARN_REPO_COMMIT=manifest["source_sha"])
    for name in ("MOJOLEARN_ALGOS_SMOKE_ROWS", "MOJOLEARN_SPEED_FORTRAN", "MOJOLEARN_BENCH_DATA_ROWS"):
        env.pop(name, None)
    # A recipe's environment may hold the template placeholder {arm_dir}; fill it like argv.
    env.update({name: str(value).format_map(substitutions) for name, value in case.get("environment", {}).items()})
    require(env["MOJOLEARN_LIB_NAME"] == LIBRARY_NAME and Path(env["MOJOLEARN_LIB_DIR"]).resolve() == arm_dir,
            "recipe changed the arm's library (column/mode or directory)")
    require(env["PYTHONPATH"] == str(ADAPTER) and env["MOJOLEARN_BENCH_INSTALLED"] == "1", "recipe changed the adapter")
    require(env["MOJOLEARN_SPEED_SIZE"] == "shipped" and env["MOJOLEARN_SPEED_ROUNDS"] == "1", "recipe changed workload size/sample count")
    require(env["MOJOLEARN_AFT_CAPTURE"] == "1" and env["MOJOLEARN_AFT_EXTERNAL_WARMUP"] == "1", "recipe changed capture/warmup policy")
    require(not env.get("MOJOLEARN_ALGOS_SMOKE_ROWS"), "smoke row caps cannot qualify full workloads")
    require(not any(env.get(key) for key in THREAD_LIMITS), "recipe must not introduce CPU thread caps")
    with (workspace / "worker.log").open("x") as stream:
        rc = subprocess.run(argv, cwd=workspace, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    require(rc == 0 and raw.is_file(), f"full workload failed rc={rc}; see {workspace / 'worker.log'}")
    packet = json.loads(raw.read_text())
    require(packet.get("contract") == "aft-full-workload-v1", "worker result contract mismatch")
    require(packet.get("status") == "CAPTURED", "worker did not complete its requested operation")
    require(packet.get("dataset") == case["actual_dataset"], "loader changed dataset or used a fallback")
    require(packet.get("input_array_sha256") == case["input_array_sha256"], "actual loaded arrays differ from frozen full inputs")
    for name in ("dimensions", "estimator_settings", "timed_boundary"):
        require(packet.get(name) == case[name], "actual workload differs from recipe: " + name)
    require(packet.get("output_sha256") or packet.get("model_sha256"), "worker did not consume/hash outputs")
    require(packet.get("timings") and packet.get("metrics"), "worker omitted completion timings or task metrics")
    # The worker reports the library it loaded: {"library": mojolearn_capi.column()["library"],
    # "numeric_mode": column()["numeric_mode"], "vendor": column()["vendor"], "lib_dir": MOJOLEARN_LIB_DIR it ran with,
    # and optionally "path"/"sha256" of the file}.
    loaded = packet.get("loaded_library") or {}
    for library in case["required_bindings"]:
        require(loaded.get("library") == library == LIBRARY_NAME, "worker did not report required library " + library)
    require(loaded.get("numeric_mode") == LIBRARY_MODE and loaded.get("vendor") == "metal",
            "worker's loaded library is another column or mode")
    require(loaded.get("lib_dir") and Path(loaded["lib_dir"]).resolve() == arm_dir, "worker loaded a library outside its arm")
    if loaded.get("sha256") is not None:
        require(loaded["sha256"] == expected["sha256"], "worker used another binary")
    if loaded.get("path") is not None:
        require(Path(loaded["path"]).resolve() == Path(expected["installed_path"]).resolve(), "worker escaped its arm")
    packet.update(source_sha=manifest["source_sha"], ids=ids, arm=args.arm, phase=args.phase,
                  artifact_provenance={library_file(): expected}, workload_recipe=case, quality_status="pending",
                  promotion_authorized=False, dispatch_status="source mapping; inspect retained route evidence separately")
    write(output, packet)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build")
    b.add_argument("--ids", required=True)
    b.add_argument("--source-sha", required=True)
    b.add_argument("--output", type=Path, required=True)
    r = commands.add_parser("run")
    r.add_argument("--ids", required=True)
    r.add_argument("--arms", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--recipes", type=Path)
    r.add_argument("--quality-receipt", type=Path)
    r.add_argument("--stage", choices=("validate", "time", "run"), required=True)
    w = commands.add_parser("worker")
    w.add_argument("--ids", required=True)
    w.add_argument("--arms", type=Path, required=True)
    w.add_argument("--recipes", type=Path, required=True)
    w.add_argument("--case", required=True)
    w.add_argument("--arm", choices=("A", "B"), required=True)
    w.add_argument("--phase", choices=("warmup", "scored"), required=True)
    w.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"build": build, "run": run, "worker": worker}[args.command](args)


if __name__ == "__main__":
    main()
