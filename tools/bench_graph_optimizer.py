#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure native captured-graph inference from retained complete workloads.

Testing/measurement controller only. Each measured product operation is one
Program.run call. Fixture loading, complete-output hashing, pass inspection,
independent quality checks and archive retention are explicitly accounted for.
This does not measure training or turn a no-rewrite graph into pass coverage.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
import traceback

import bench_board_evidence as evidence

PASSES = ("explicit_reshape_chain", "permutation_composition", "dead_intermediates",
          "broadcast_relu_hoist", "exact_duplicate_elimination")
ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    evidence.write(path, value)


def file_record(path):
    path = Path(path)
    return {"sha256": evidence.file_hash(path), "bytes": path.stat().st_size}


def check_file(path, expected):
    if file_record(path) != {k: expected[k] for k in ("sha256", "bytes")}:
        raise ValueError("retained file changed: " + str(path))


def arrays_record(values):
    import numpy as np
    result = {}
    for name, value in values.items():
        a = np.asarray(value)
        if a.dtype.hasobject:
            raise ValueError("object arrays are not numerical evidence")
        result[name] = {"shape": list(a.shape), "dtype": a.dtype.str, "bytes": a.nbytes,
                        "sha256": hashlib.sha256(a.tobytes(order="C")).hexdigest()}
    return result


def read_recipe(path):
    """Check every saved array, including arrays not used as runtime inputs."""
    import numpy as np
    path = Path(path).resolve()
    recipe = json.loads(path.read_text())
    if recipe.get("schema") != "mojolearn.graph-optimizer-input-recipe.v1" or recipe.get("shape") != "full":
        raise ValueError("a complete full-workload input recipe is required")
    artifact = (path.parent / recipe["artifact"]["path"]).resolve()
    if not artifact.is_relative_to(path.parent):
        raise ValueError("recipe artifact must be retained beside its receipt")
    check_file(artifact, recipe["artifact"])
    with np.load(artifact, allow_pickle=False) as archive:
        arrays = {name: np.ascontiguousarray(archive[name]) for name in archive.files}
    if arrays_record(arrays) != recipe["arrays"]:
        raise ValueError("complete array inventory differs from its retained recipe")
    return recipe, artifact, arrays


def outputs_record(value):
    values = value if isinstance(value, tuple) else (value,)
    return arrays_record({"output_" + str(i): a for i, a in enumerate(values)})


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(label + ": complete output words, dtype or shape differ")


def pass_coverage(inspected, requested):
    if inspected.get("optimization") != ("structural_pass_pipeline" if requested else "none"):
        raise ValueError("native optimization readback differs from requested toggle")
    rows = inspected["pass_report"]["passes"]
    if [r["name"] for r in rows] != (list(PASSES) if requested else []):
        raise ValueError("unexpected native pass pipeline")
    return {name: next((int(r["rewrites"]) for r in rows if r["name"] == name), 0) for name in PASSES}


def backend(vendor, validation_only):
    import mojolearn
    from mojolearn import _backend
    b = _backend.binding("_mojolearn_x_sequence", "identical")
    actual = str(b.x_sequence_vendor())
    if actual != vendor or int(b.x_sequence_numeric_mode()) != 1:
        raise ValueError("actual backend/mode differs: " + actual)
    package = Path(mojolearn.__file__).resolve()
    if not validation_only:
        if vendor not in ("cuda", "hip"):
            raise ValueError("performance voting measurements require NVIDIA or AMD")
        if not package.is_relative_to(Path(sys.prefix).resolve()) or not ({"site-packages", "dist-packages"} & set(package.parts)):
            raise ValueError("measurements require an installed package, without checkout path injection")
    modules = {}
    for name, module in tuple(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if name.startswith("mojolearn.") and path and Path(path).suffix in (".so", ".pyd", ".dylib"):
            modules[name] = {"path": str(Path(path).resolve()), **file_record(path)}
    if not any("x_sequence" in name for name in modules):
        raise ValueError("actual loaded sequence extension file is not identifiable")
    return {"vendor": actual, "numeric_mode": 1, "package": str(package),
            "python": sys.executable, "native_extensions": modules,
            "environment": evidence.runtime_environment()}


def copy_input(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return file_record(target)


MERGED_INDEX = "_mojolearn_merged.json"  # python/mojolearn/_merged.py INDEX_NAME
NATIVE_SUFFIXES = (".so", ".pyd", ".dylib")


def binary_provenance(package, source_commit, built_by):
    """Receipt of every native file under the installed `package` directory.

    Each row names the file, its sha256 and the module leaf names it serves,
    resolved the way python/mojolearn/_merged.py binding_path resolves them: a
    member's own `<name>.so` wins; otherwise the merged file its directory's
    `_mojolearn_merged.json` names serves it. `members` maps
    `<directory>/<leaf>` (relative to `package`) to the file that loads it.
    """
    package = Path(package).resolve()
    files = sorted(p for p in package.rglob("*") if p.is_file() and p.suffix in NATIVE_SUFFIXES)
    served = {p: [] for p in files}
    for directory in sorted({p.parent for p in files}):
        own = {p.stem for p in files if p.parent == directory}
        index = directory / MERGED_INDEX
        merged = json.loads(index.read_text()).get("files", {}) if index.is_file() else {}
        for fname, names in merged.items():
            target = directory / fname
            if target in served:
                served[target].extend(n for n in names if n not in own)
        for p in files:
            if p.parent == directory and p.name not in merged:
                served[p].append(p.stem)
    rows, members = [], {}
    for p in files:
        rel = p.relative_to(package).as_posix()
        record = {"path": str(p), "package_relative": rel, **file_record(p), "members": sorted(served[p])}
        rows.append(record)
        for leaf in record["members"]:
            key = (p.parent.relative_to(package) / leaf).as_posix()
            members[key] = {"path": str(p), "package_relative": rel, "sha256": record["sha256"]}
    return {"source_commit": source_commit, "built_by": built_by, "package": str(package),
            "binaries": rows, "members": members}


def provenance_row(rows, loaded, package_dir):
    """The receipt row for the file a module was loaded from: same resolved
    path, else same path relative to the package, else (per-binding receipts
    written elsewhere) the one row with the same file name."""
    loaded = Path(loaded).resolve()
    for row in rows:
        if Path(row["path"]).resolve() == loaded:
            return row
    if package_dir is not None and loaded.is_relative_to(package_dir):
        rel = loaded.relative_to(package_dir).as_posix()
        for row in rows:
            if row.get("package_relative") == rel:
                return row
    named = [row for row in rows if Path(row["path"]).name == loaded.name]
    if len(named) > 1:
        raise ValueError("binary provenance names several files called " + loaded.name + "; record full paths")
    return named[0] if named else None


def check_binary_provenance(path, runtime):
    provenance = json.loads(Path(path).read_text())
    if not provenance.get("source_commit") or not isinstance(provenance.get("binaries"), list):
        raise ValueError("binary provenance requires source_commit and binaries[{path,sha256}]")
    rows = provenance["binaries"]
    package = runtime.get("package")
    package_dir = Path(package).resolve().parent if package else None
    checked = {}
    for name, meta in runtime["native_extensions"].items():
        if "x_sequence" in name or "tokenizer" in name:
            row = provenance_row(rows, meta["path"], package_dir)
            if row is None or row["sha256"] != meta["sha256"]:
                raise ValueError("loaded native closure differs from retained binary provenance: " + name)
            if "members" in row and name.rpartition(".")[2] not in row["members"]:
                raise ValueError("retained binary provenance says " + row["path"] + " does not serve " + name)
            checked[name] = meta["sha256"]
    if not checked or not any("x_sequence" in name for name in checked):
        raise ValueError("sequence native closure unproven")
    return {"source_commit": provenance["source_commit"], "matched_native_closure": checked,
            "scope": "loaded bytes match supplied source/build receipt; compiler/target acceptance remains its recorded responsibility"}


def archive_files(path, files):
    """Stream retained bytes, including large arrays/binaries, without size caps."""
    with tarfile.open(path, "w:gz", compresslevel=1) as archive:
        for name, source in sorted(files.items()):
            archive.add(source, arcname=name, recursive=False)
    return {**file_record(path), "local_path": str(Path(path).resolve()), "status": "local"}


def prepare_control(args):
    """Save the existing full board MLP verbatim; no redundant nodes are added."""
    import numpy as np
    from mojolearn import ops
    recipe, artifact, arrays = read_recipe(args.recipe)
    if recipe["recipe"] != "program-run":
        raise ValueError("this adapter only captures the saved program-run architecture")
    expected_shapes = {"X": (4096, 256), "w:w1": (256, 512), "w:b1": (1, 512),
                       "w:w2": (512, 16), "w:b2": (1, 16)}
    # Saved recipe dimensions establish workload identity, never product dispatch.
    if any(arrays[k].shape != shape for k, shape in expected_shapes.items()):
        raise ValueError("program-run must use its complete saved full-shape recipe")
    args.out.mkdir(parents=True, exist_ok=False)
    copy_input(artifact, args.out / "inputs.npz")
    copy_input(args.recipe, args.out / "recipe.json")
    with ops.Session() as s:
        x = s.tensor(arrays["X"])
        w1, b1, w2, b2 = [s.tensor(arrays["w:" + k]) for k in ("w1", "b1", "w2", "b2")]
        y = s.softmax(s.linear(s.linear(x, w1, b1, activation="relu"), w2, b2))
        program = s.capture(x, y)
        actual = program.run(arrays["X"], optimize=False)
        # Independent float64 dense-network oracle; it is fixture validation,
        # never a product implementation or an opponent timing arm.
        hidden = np.maximum(arrays["X"].astype(np.float64) @ arrays["w:w1"] + arrays["w:b1"], 0)
        logits = hidden @ arrays["w:w2"] + arrays["w:b2"]
        exponent = np.exp(logits - logits.max(axis=-1, keepdims=True))
        oracle = exponent / exponent.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(actual, oracle, rtol=1e-4, atol=1e-6)
        np.savez(args.out / "expected.npz", output_0=actual)
        program.save(args.out / "program.mjl")
        inspection = program.inspect(optimize=True)
        if any(pass_coverage(inspection, True).values()):
            raise ValueError("saved zero-rewrite control unexpectedly changed graph")
    manifest = {"schema": "mojolearn.graph-optimizer-workload.v1", "name": "program-run-overhead-control",
                "coverage": "complete_declared_synthetic_control_not_active_pass_coverage",
                "inputs": ["X"], "recipe": "recipe.json", "program": "program.mjl", "expected": "expected.npz",
                "quality": {"kind": "softmax", "labels": "y", "oracle": "independent_float64_mlp",
                            "rtol": 1e-4, "atol": 1e-6},
                "model": "softmax(linear(linear(X,W1,b1,activation=relu),W2,b2))",
                "files": {name: file_record(args.out / name) for name in
                          ("inputs.npz", "recipe.json", "program.mjl", "expected.npz")},
                "capture_inspection": inspection, "performance_measurements": []}
    write(args.out / "workload.json", manifest)
    return {"status": "control_captured", "manifest": str(args.out / "workload.json"), "active_passes": []}


def prepare_transformer(args):
    """Capture the complete saved block only after exact product equivalence."""
    import numpy as np
    from mojolearn import ops, TransformerBlock
    from mojolearn import _verify_graph as fixture
    from mojolearn._verify_native_runtime import audit_native_call
    recipe, artifact, arrays = read_recipe(args.recipe)
    if recipe["recipe"] != "transformer-forward":
        raise ValueError("Transformer capture requires its retained full block recipe")
    dims = recipe["saved_recipe"]["shape"]
    expected_dims = {"batch": 1, "length": 2048, "d_model": 384, "n_heads": 6,
                     "n_kv": 6, "head_dim": 64, "intermediate": 1024}
    if any(dims.get(k) != v for k, v in expected_dims.items()):
        raise ValueError("complete saved Transformer recipe dimensions differ")
    x = arrays["x"]
    if list(x.shape) != [dims[k] for k in ("batch", "length", "d_model")]:
        raise ValueError("full Transformer input extent differs")
    weights = {name.removeprefix("w:"): value for name, value in arrays.items() if name.startswith("w:")}
    args.out.mkdir(parents=True, exist_ok=False)
    copy_input(artifact, args.out / "inputs.npz")
    copy_input(args.recipe, args.out / "recipe.json")
    copy_input(fixture.__file__, args.out / "capture-source.py")
    config = {"n_heads": dims["n_heads"], "n_kv_heads": dims["n_kv"], "head_dim": dims["head_dim"],
              "window": 0, "rope_theta": 10000.0, "rope_scaling": None, "rope_dim": dims["head_dim"],
              "max_positions": 8192, "qkv_bias": False, "o_bias": False, "norm": "rmsnorm",
              "norm_eps": 1e-6, "norm_bias": False, "mlp": "swiglu", "mlp_bias": False,
              "qk_norm": False, "attn_softcap": None, "numeric_profile": None, "numeric_mode": "identical"}
    record = {"status": "running", "config_requested": config, "native_calls": [],
              "scope": "complete declared synthetic Transformer block; not a full language model or corpus"}
    try:
        block = TransformerBlock(weights, **config)
        record["config_readback"] = {name: getattr(block, name) for name in
                                     ("d_model", "n_heads", "n_kv_heads", "head_dim", "intermediate", "window", "numeric_profile")}
        record["native_option_words"] = list(block._opts_tail)
        audit = audit_native_call(block.forward, x)
        record["native_calls"].append(audit.report())
        specialized = audit.assert_native()
        retain_outputs(args.out / "specialized.npz", specialized)
        with ops.Session() as s:
            h, result, _ = fixture._transformer_graph(s, x, weights, dims["n_heads"], dims["n_kv"], dims["head_dim"])
            p = s.capture(h, result)
            audit = audit_native_call(p.run, x, optimize=False)
            record["native_calls"].append(audit.report())
            baseline = audit.assert_native()
            retain_outputs(args.out / "expected.npz", baseline)
            require_equal(outputs_record(baseline), outputs_record(specialized), "complete specialized/captured Transformer")
            oracle = fixture._transformer_reference64(x, weights, dims["n_heads"], dims["n_kv"], dims["head_dim"])
            np.savez(args.out / "oracle64.npz", output_0=oracle)
            np.testing.assert_allclose(baseline, oracle, rtol=1e-4, atol=2e-5)
            record["independent_oracle"] = {"rtol": 1e-4, "atol": 2e-5,
                                           "max_abs_error": float(np.max(np.abs(np.asarray(baseline)-oracle)))}
            audit = audit_native_call(p.run, x, optimize=True)
            record["native_calls"].append(audit.report())
            optimized = audit.assert_native()
            retain_outputs(args.out / "optimized.npz", optimized)
            require_equal(outputs_record(optimized), outputs_record(baseline), "complete optimized Transformer")
            inspection = p.inspect(optimize=True)
            counts = pass_coverage(inspection, True)
            if not counts["permutation_composition"] or not counts["dead_intermediates"]:
                raise ValueError("standard K layout did not activate the claimed passes")
            p.save(args.out / "program.mjl")
            restored = s.load_program(args.out / "program.mjl")
            require_equal(outputs_record(restored.run(x, optimize=True)), outputs_record(baseline), "full Transformer checkpoint")
        record.update(status="complete_forward_equivalence", pass_rewrites=counts,
                      full_backward="not executed by capture preparation; independent primitive/whole-block derivative tests are separate")
        write(args.out / "equivalence.json", record)
        manifest = {"schema": "mojolearn.graph-optimizer-workload.v1", "name": "transformer-captured-full-block",
                    "coverage": record["scope"], "inputs": ["x"], "recipe": "recipe.json",
                    "program": "program.mjl", "expected": "expected.npz",
                    "model": "saved Llama decoder block: RMSNorm, rotary causal attention, residual, RMSNorm, SwiGLU, residual",
                    "config": config, "capture_inspection": inspection,
                    "files": {p.name: file_record(p) for p in args.out.iterdir() if p.is_file()},
                    "performance_measurements": []}
        write(args.out / "workload.json", manifest)
        return {"status": record["status"], "manifest": str(args.out / "workload.json"),
                "active_passes": [name for name, count in counts.items() if count]}
    except BaseException as error:
        record.update(status="failed", error=repr(error))
        write(args.out / "equivalence.json", record)
        (args.out / "failure.log").write_text(traceback.format_exc())
        raise


def load_workload(path):
    """Native saved Program intake also supports retained real user models.

    Their manifest must carry the actual model source/configuration, complete
    input receipt, expected output arrays and honest coverage description.
    This validates bytes/extent; it cannot prove that a declared dataset is a
    complete external corpus. That claim remains reviewable in provenance.
    """
    import numpy as np
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != "mojolearn.graph-optimizer-workload.v1":
        raise ValueError("unsupported workload manifest")
    if not all(manifest.get(k) for k in ("name", "coverage", "model", "inputs", "files")):
        raise ValueError("missing model, coverage or input provenance")
    if len(set(manifest["inputs"])) != len(manifest["inputs"]):
        raise ValueError("duplicate workload input mapping")
    paths = {}
    for name, record in manifest["files"].items():
        source = (path.parent / name).resolve()
        if not source.is_relative_to(path.parent):
            raise ValueError("workload artifact escapes its retained directory")
        check_file(source, record)
        paths[name] = source
    for role in ("recipe", "program", "expected"):
        if manifest[role] not in paths:
            raise ValueError("unretained workload " + role)
    recipe, artifact, arrays = read_recipe(paths[manifest["recipe"]])
    if artifact not in paths.values():
        raise ValueError("recipe payload must be retained in workload file inventory")
    if any(key not in arrays for key in manifest["inputs"]):
        raise ValueError("missing runtime input array")
    with np.load(paths[manifest["expected"]], allow_pickle=False) as expected:
        expected_record = arrays_record({k: expected[k] for k in expected.files})
    if not expected_record or set(expected_record) != {"output_" + str(i) for i in range(len(expected_record))}:
        raise ValueError("expected outputs must be complete ordered output_N arrays")
    return manifest, recipe, paths, arrays, expected_record


def quality(value, arrays, config):
    import numpy as np
    if not config:
        return {"status": "no_task_metric_declared", "identity": "complete outputs compared"}
    if config.get("kind") != "softmax":
        raise ValueError("unsupported declared quality metric")
    probability = np.asarray(value, dtype=np.float64)
    labels = np.asarray(arrays[config["labels"]], dtype=np.int64).reshape(-1)
    if probability.ndim != 2 or probability.shape[0] != labels.size:
        raise ValueError("quality metric must cover every returned row")
    if not np.isfinite(probability).all() or (labels < 0).any() or (labels >= probability.shape[1]).any():
        raise ValueError("invalid probabilities or label extent")
    return {"status": "complete", "rows": int(labels.size),
            "accuracy": float(np.mean(probability.argmax(axis=-1) == labels)),
            "mean_nll": float(-np.log(np.maximum(probability[np.arange(labels.size), labels], 1e-300)).mean())}


def timed_call(program, inputs, optimize, clock=time.perf_counter):
    start = clock()
    value = program.run(*inputs, optimize=optimize)
    returned = clock()
    # Complete host bytes are consumed inside the declared whole-operation
    # clock. Program.run synchronizes/downloads before returning; no Python
    # traversal drives graph execution. Hashing is measurement-only processing.
    record = outputs_record(value)
    finished = clock()
    return value, {"native_call_ms": (returned - start) * 1000,
                   "output_consumption_ms": (finished - returned) * 1000,
                   "whole_operation_ms": (finished - start) * 1000, "outputs": record}


def retain_outputs(path, value):
    import numpy as np
    values = value if isinstance(value, tuple) else (value,)
    np.savez(path, **{"output_" + str(i): a for i, a in enumerate(values)})
    return file_record(path)


def measure(args, report):
    from mojolearn import ops
    from mojolearn._verify_native_runtime import audit_native_call
    report["backend"] = backend(args.vendor, args.validation_only)
    report["binary_provenance"] = check_binary_provenance(args.binary_provenance, report["backend"])
    manifest, recipe, paths, arrays, expected = load_workload(args.workload)
    report.update(workload=manifest, recipe=recipe, expected_outputs=expected,
                  hardware=evidence.hardware_context({"cuda": "nvidia", "hip": "amd", "metal": "apple"}.get(args.vendor)),
                  samples_per_arm=args.rounds, default_changed=False, training_measured=False,
                  scope="whole captured Program inference; never specialized model/training optimization",
                  timing={"repeated": "resident graph/parameters; complete host input upload, native execution/sync/download, full output SHA256 consumption",
                          "cold": "fresh input materialization plus Session creation, checkpoint load and consumed first run",
                          "excluded": "package import, validation, oracle comparison, pass inspection, profiling, artifact writes and transfers",
                          "warmup": "one additional excluded warmup per arm; preflight/audit invocations separately retained"})
    retained = args.out / "retained"
    retained.mkdir()
    files = {"workload.json": args.workload, **{"workload/" + k: p for k, p in paths.items()}}
    files.update({"native/" + name + Path(meta["path"]).suffix: Path(meta["path"])
                  for name, meta in report["backend"]["native_extensions"].items()})
    package = Path(report["backend"]["package"]).parent
    files.update({"installed-python/" + str(p.relative_to(package)): p for p in package.rglob("*.py")})
    files["binary-provenance.json"] = args.binary_provenance
    # the commit is the record of the source, no archive (AGENTS.md "What a run keeps", 2026-12-04)
    source, _ = evidence.source_commit(ROOT, drivers=[__file__])
    # --retain-local (box runs, 2026-10-21): rented boxes carry no R2 credential
    # (tools/box_evidence_r2.sh presigns from the Mac), so the archives stay
    # local with status "local" and the Mac's box archive pull retains them.
    remote = not args.validation_only and not getattr(args, "retain_local", False)
    payload = archive_files(retained / "inputs-and-native.tar.gz", files)
    payload = evidence.upload(payload) if remote else payload
    report["retention"] = {"source": source, "inputs_and_native": payload,
                           "binary_provenance": file_record(args.binary_provenance)}
    report["arms"] = {}
    baseline = None
    # One active model at a time. Explicit native close is used regardless of
    # the separately retained upstream PythonObject lifetime defect.
    for arm, optimize in (("baseline", False), ("candidate", True)):
        row = report["arms"][arm] = {"requested_optimize": optimize, "rounds": [], "status": "running"}
        s = None
        try:
            cold_start = time.perf_counter()
            import numpy as np
            input_path = paths[manifest["recipe"]].parent / recipe["artifact"]["path"]
            with np.load(input_path, allow_pickle=False) as archive:
                inputs = tuple(np.ascontiguousarray(archive[k]) for k in manifest["inputs"])
            s = ops.Session()
            p = s.load_program(paths[manifest["program"]])
            value, cold = timed_call(p, inputs, optimize)
            cold["cold_total_ms"] = (time.perf_counter() - cold_start) * 1000
            row["cold"] = cold
            cold["artifact"] = retain_outputs(args.out / (arm + "-cold.npz"), value)
            require_equal(cold["outputs"], expected, arm + " cold oracle")
            inspection = p.inspect(optimize=optimize)
            row["inspection"] = inspection
            row["pass_rewrites"] = pass_coverage(inspection, optimize)
            if optimize:
                missing = [name for name in args.require_pass if not row["pass_rewrites"][name]]
                if missing:
                    raise ValueError("required passes inactive on actual full workload: " + ", ".join(missing))
            audit = audit_native_call(p.run, *inputs, optimize=optimize)
            row["native_audit"] = audit.report()
            audit.assert_native()
            require_equal(outputs_record(audit.result), expected, arm + " native audit")
            value, warmup = timed_call(p, inputs, optimize)
            row["excluded_warmup"] = warmup
            require_equal(warmup["outputs"], expected, arm + " warmup")
            for index in range(args.rounds):
                value, sample = timed_call(p, inputs, optimize)
                row["rounds"].append(sample)
                # Persist mismatches too; failures must not erase actual bytes.
                sample["artifact"] = retain_outputs(args.out / (arm + "-" + str(index) + ".npz"), value)
                require_equal(sample["outputs"], expected, arm + " scored round " + str(index))
                sample["quality"] = quality(value, arrays, manifest.get("quality"))
            row["status"] = "passed"
            if not optimize:
                baseline = row
            else:
                report["active_passes"] = [name for name, n in row["pass_rewrites"].items() if n]
                report["coverage_status"] = "active_pass_workload" if report["active_passes"] else "zero_rewrite_overhead_control"
                # A single paired sample is a screening observation, not noise
                # qualification or a default decision; retain all raw samples.
                report["candidate_over_baseline"] = [a["whole_operation_ms"] / b["whole_operation_ms"]
                                                     for a, b in zip(row["rounds"], baseline["rounds"])]
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            raise
        finally:
            if s is not None:
                s.close()
    report["status"] = "validation_only" if args.validation_only else "paired_measurement_complete_not_campaign_qualified"
    if args.validation_only:
        # Diagnostic executions have no admissible performance observations.
        report.pop("candidate_over_baseline", None)


def compare(paths):
    reports = [json.loads(Path(path).read_text()) for path in paths]
    first = reports[0]
    fields = ("workload", "recipe", "expected_outputs", "active_passes")
    for report in reports:
        if report.get("status") not in ("validation_only", "paired_measurement_complete_not_campaign_qualified"):
            raise ValueError("incomplete or failed report")
        if report["backend"]["numeric_mode"] != 1:
            raise ValueError("wrong numeric mode")
        for field in fields:
            require_equal(report[field], first[field], "cross-vendor " + field)
        for arm in ("baseline", "candidate"):
            row = report["arms"][arm]
            if row["status"] != "passed" or len(row["rounds"]) != report["samples_per_arm"]:
                raise ValueError("missing/failed arm or samples")
            audit = row.get("native_audit", {})
            if not audit.get("passed") or any(audit.get(k) for k in
                    ("python_frames", "wrapper_work", "forbidden_native_calls", "unobserved_existing_threads", "exception")):
                raise ValueError("native runtime audit missing or failed")
            requested = arm == "candidate"
            if row.get("requested_optimize") is not requested:
                raise ValueError("arm toggle differs from its name")
            require_equal(pass_coverage(row["inspection"], requested), row["pass_rewrites"], "native pass readback")
            for sample in (row["cold"], row["excluded_warmup"], *row["rounds"]):
                require_equal(sample["outputs"], first["expected_outputs"], "cross-vendor outputs")
    return {"status": "complete_output_words_match", "vendors": [r["backend"]["vendor"] for r in reports],
            "performance_promotion": "not_decided; full affected coverage and paired noise evidence still required"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("prepare-control")
    capture.add_argument("--recipe", type=Path, required=True)
    capture.add_argument("--out", type=Path, required=True)
    transformer = sub.add_parser("prepare-transformer")
    transformer.add_argument("--recipe", type=Path, required=True)
    transformer.add_argument("--out", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("--workload", type=Path, required=True)
    run.add_argument("--binary-provenance", type=Path, required=True)
    run.add_argument("--vendor", choices=("cpu", "metal", "cuda", "hip"), required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--rounds", type=int, default=1)
    run.add_argument("--require-pass", choices=PASSES, action="append", default=[])
    run.add_argument("--validation-only", action="store_true", help="local correctness/controller checks; never performance evidence")
    run.add_argument("--retain-local", action="store_true",
                     help="keep the evidence archives local (a rented box has no R2 credential); the box archive pull retains them")
    receipt = sub.add_parser("provenance", help="write the native-file receipt of an installed package directory")
    receipt.add_argument("--package", type=Path, required=True)
    receipt.add_argument("--source-commit", required=True)
    receipt.add_argument("--built-by", default="tools/box_merged_verify.sh merged builds")
    receipt.add_argument("--out", type=Path, required=True)
    comparison = sub.add_parser("compare")
    comparison.add_argument("reports", type=Path, nargs="+")
    args = p.parse_args(argv)
    if args.command == "prepare-control":
        print(json.dumps(prepare_control(args)))
        return 0
    if args.command == "prepare-transformer":
        print(json.dumps(prepare_transformer(args)))
        return 0
    if args.command == "provenance":
        record = binary_provenance(args.package, args.source_commit, args.built_by)
        write(args.out, record)
        print(len(record["binaries"]), "binaries", len(record["members"]), "members")
        return 0
    if args.command == "compare":
        print(json.dumps(compare(args.reports)))
        return 0
    if args.rounds < 1 or not args.binary_provenance.is_file():
        p.error("positive scored rounds and retained binary provenance are required")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"schema": "mojolearn.graph-optimizer-ab.v1", "status": "running", "default_changed": False}
    status = 1
    try:
        measure(args, report)
        status = 0
    except BaseException as error:
        report.update(status="failed", error=repr(error))
        (args.out / "failure.log").write_text(traceback.format_exc())
    finally:
        write(args.out / "result.json", report)
        if not args.validation_only:
            try:
                retained = archive_files(args.out / "results.tar.gz", {
                    p.name: p for p in args.out.iterdir() if p.is_file() and p.name != "results.tar.gz"})
                if args.retain_local:
                    retained["transfer"] = "owed: the Mac pulls this box's output folder (box archive), then R2"
                    write(args.out / "result-retention.json", retained)
                else:
                    write(args.out / "result-retention.json", evidence.upload(retained))
            except BaseException as error:
                write(args.out / "retention-failure.json", {"error": repr(error),
                      "action": "retry archive transfer only; never rerun completed measurements"})
                status = 1
    print(json.dumps({"status": report["status"], "exit": status, "report": str(args.out / "result.json"),
                      "active_passes": report.get("active_passes", [])}))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
