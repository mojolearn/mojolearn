# SPDX-License-Identifier: Apache-2.0
"""Ad hoc installed-package probes. The three independent tree fixtures run in parallel.
The DLPack case is one ordered producer/consumer transaction on one GPU stream.
"""
import argparse
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib import metadata
import json
import multiprocessing
import os
from pathlib import Path
import re
import tempfile

import evidence_record as er


FIXTURES = er.ROOT / "tests/tree_import_evidence"
TREE_CASES = ("xgboost", "lightgbm", "catboost")
VENDORS = {"cpu": "cpu", "metal": "metal", "sm_80": "cuda", "sm_89": "cuda", "gfx942": "hip"}


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(record, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def words(a):
    import numpy as np
    a = np.asarray(a)
    return dict(dtype=a.dtype.str, shape=list(a.shape), sha256=hashlib.sha256(a.tobytes()).hexdigest())


def tree(ml, name, row, vendor):
    import numpy as np
    case = json.loads((FIXTURES / "cases.json").read_text())[name]
    path = FIXTURES / case["model"]
    x = np.asarray(case["inputs"], dtype=np.float32)[:, None]
    expected = np.asarray(case["raw_margin"], dtype=np.float64)
    row.update(model_sha256=er.sha256_file(path), input=words(x), producer_version=case["producer"],
               expected=words(expected), rtol=1e-5, atol=1e-6)
    model = ml.ImportedTreeModel(model_file=str(path), numeric_mode="identical",
                                 device="cpu" if vendor == "cpu" else "gpu")
    with model if hasattr(model, "__enter__") else nullcontext(model):
        if model.format_ != name:
            raise ValueError(f"model identified as {model.format_}")
        actual = np.asarray(model.predict(x, output_margin=True))
        row.update(vendor=model.vendor_used(), numeric_mode=model.numeric_mode_used())
        if row["vendor"] != vendor or row["numeric_mode"] != "identical":
            raise ValueError("estimator used a different device or numerical mode")
    row["output"] = words(actual)
    if actual.dtype != np.float32 or actual.shape != expected.shape:
        raise ValueError(f"unexpected prediction layout: {actual.dtype} {actual.shape}")
    np.testing.assert_allclose(actual, expected, rtol=row["rtol"], atol=row["atol"], equal_nan=False)


def dlpack(ml, row, vendor):
    import numpy as np
    import torch
    row.update(torch=str(torch.__version__), cuda=torch.version.cuda, hip=torch.version.hip)
    if vendor not in ("cuda", "hip") or not torch.cuda.is_available():
        raise RuntimeError("this device-input test requires a CUDA or ROCm GPU")
    if bool(torch.version.hip) != (vendor == "hip"):
        raise RuntimeError("PyTorch and Mojolearn are using different GPU backends")
    model = er.ROOT / "tests/custom_models/models/mobilenet_v3_small_tiny.onnx"
    data = er.ROOT / "tests/custom_models/inputs/image_rgb.f32"
    x = np.fromfile(data, dtype="<f4").reshape(1, 3, 32, 32)
    row.update(model_sha256=er.sha256_file(model), input=words(x), gpu=torch.cuda.get_device_name(0))
    with ml.import_model(str(model), device="gpu", numeric_mode="identical") as program:
        host = program.run({"x": x})
        stream = torch.cuda.Stream(device=0)
        with torch.cuda.stream(stream):
            # Produce the final input on this stream. No host synchronization between write and consumer.
            tensor = torch.tensor(-x, device="cuda:0").neg_()
            result = program.run_torch(tensor)
        result = result if isinstance(result, (list, tuple)) else (result,)
        host = host if isinstance(host, (list, tuple)) else (host,)
        if len(host) != 1 or len(result) != 1 or result[0].device != tensor.device:
            raise ValueError("expected one output tensor on the producer GPU")
        stream.synchronize()
        row.update(host_output=words(host[0]), output=words(result[0].detach().cpu().numpy()))
        if row["output"] != row["host_output"]:
            raise ValueError("GPU tensor and ordinary input produced different output bytes")


def check_case(name, case, vendor):
    row = dict(case=case)
    try:
        import mojolearn as ml
        if name == "tree-import":
            tree(ml, case, row, vendor)
        else:
            dlpack(ml, row, vendor)
        row["status"] = "passed"
    except Exception as e:
        row.update(status="failed", error=f"{type(e).__name__}: {e}")
    return row


def run(args):
    name = args.test
    column = er.column(args.device)
    started = er.now()
    core = er.lib_name(args.device, "identical")
    os.environ["MOJOLEARN_LIB_NAME"] = core
    libdir, rtdir, _, lib = er.column_library(args.device, "identical")
    cases = TREE_CASES if name == "tree-import" else ("nondefault-stream",)
    info = {}
    rows = []
    installed_info = None
    if name == "dlpack" and VENDORS[args.device] not in ("cuda", "hip"):
        print(f"SUMMARY dlpack {column}: not applicable; requires CUDA or ROCm")
        return 0
    try:
        dist = metadata.distribution("mojolearn")
        info["installed_version"] = dist.version
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        info["wheel_sha256"] = origin.get("archive_info", {}).get("hashes", {}).get("sha256")
        if not os.environ.get("MOJOLEARN_LIB_DIR"):
            libdir = Path(dist.locate_file("mojolearn/lib"))
            lib = libdir / lib.name
            if not os.environ.get("MOJOLEARN_RUNTIME_LIB_DIR"):
                rtdir = libdir
        import mojolearn as ml
        if Path(ml.__file__).resolve() != Path(dist.locate_file("mojolearn/__init__.py")).resolve():
            raise RuntimeError("imported module is outside the installed distribution")
        vendor = VENDORS[args.device]
        if hasattr(ml, "column"):
            actual = ml.column()
            info["loaded_column"] = actual
            if actual["library"] != core or actual["numeric_mode"] != "identical" or actual["vendor"] != vendor:
                raise RuntimeError(f"requested column differs from loaded column: {actual}")
            from mojolearn import _runtime
            lib = Path(_runtime._LIB._name).resolve()
        elif name == "tree-import":
            # The pre-C-ABI wheel selects the backend per estimator. Keep its artifact digest and
            # check vendor_used()/numeric_mode_used() after each actual prediction.
            installed_info = dict(version=dist.version, sha256=info["wheel_sha256"], kind="installed wheel")
            if not info["wheel_sha256"]:
                installed_info["record_sha256"] = hashlib.sha256(dist.read_text("RECORD").encode()).hexdigest()
        else:
            raise RuntimeError("the installed package has no C-ABI GPU tensor input column")

        if len(cases) == 1:
            rows = [check_case(name, cases[0], vendor)]
        else:
            # Each importer gets a fresh process, including independent native provider initialization.
            with ProcessPoolExecutor(max_workers=er.workers(len(cases))[0],
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = [(c, pool.submit(check_case, name, c, vendor)) for c in cases]
                for case, job in jobs:
                    try:
                        rows.append(job.result())
                    except Exception as e:
                        rows.append(dict(case=case, status="failed", error=str(e)))
    except Exception as e:
        info["setup_error"] = f"{type(e).__name__}: {e}"
        rows = [dict(case=c, status="not_run") for c in cases]
    record = er.stamp(name, args.device, "identical", lib, rtdir, started, installed_info=installed_info)
    passed = all(row["status"] == "passed" for row in rows) and not record["library"].get("load_error")
    record.update(info, schema="mojolearn.interop-evidence.v1", build_commit=args.build_commit,
                  cases=rows, status="passed" if passed else "incomplete" if "setup_error" in info else "failed")
    # One complete JSON document per column. Concurrent columns replace independent files.
    save(args.out / "record.json", record)
    latest = er.ROOT / "verification/records" / name.replace("-", "_") / "latest" / (column + ".json")
    save(latest, record)
    print(f"SUMMARY {name} {column} {record['status']} {latest}")
    return 0 if passed else 1


def compare(paths):
    docs = [json.loads(path.read_text()) for path in paths]
    columns = {d["column"] for d in docs}
    builds = {(d["build_commit"], d["installed_version"], d["library_version"]) for d in docs
              if d.get("installed_version")}
    if (len(columns) != len(docs) or len(columns) < 2 or len(builds) != 1
            or not all(next(iter(builds))) or any(d["tool"] != "tree-import" for d in docs)):
        raise ValueError("comparison needs distinct columns from the same identified product build")
    by_case = [{r["case"]: r for r in d["cases"]} for d in docs]
    issues = []
    for case in TREE_CASES:
        rows = [cases.get(case, {}) for cases in by_case]
        if any(r.get("status") != "passed" for r in rows):
            issues.append(case + " incomplete")
            continue
        keys = ("model_sha256", "input", "expected", "output")
        if any(any(r[k] != rows[0][k] for k in keys) for r in rows[1:]):
            issues.append(case + " differs")
        else:
            print(f"{case}: matching bytes on {', '.join(sorted(columns))}")
    if issues or any(d["status"] != "passed" for d in docs):
        raise ValueError(", ".join(issues) or "a column did not pass")
    print("SUMMARY all tree predictions match")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    cmd = subs.add_parser("run")
    cmd.add_argument("--device", choices=er.DEVICES, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.add_argument("--test", required=True, choices=("tree-import", "dlpack"))
    cmd.add_argument("--build-commit", help="full product source SHA from the wheel build provenance")
    subs.add_parser("compare").add_argument("records", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        try:
            compare(args.records)
        except (ValueError, KeyError, OSError) as exc:
            parser.exit(1, f"comparison failed: {exc}\n")
    else:
        if args.build_commit and not re.fullmatch("[0-9a-f]{40}", args.build_commit):
            parser.error("--build-commit must be a full Git SHA")
        raise SystemExit(run(args))
