#!/usr/bin/env python3
"""Record benchmark recipes, results and receipts independently of timings.

This is benchmark tooling, never product execution. Every measurement, race
(ours or an opponent's) and box job keeps only its results (AGENTS.md "What a
run keeps", Andrew, 2026-12-04; replaced the 2026-11-20 rule, under which a job
that scored an opponent kept source, run, receipt and module archives): each
row's times, quality, settings and flags, the scored output and model hashes,
the probe, the worker records, the commit and wheel identity and the command.
The commit is the record of the source (source_commit); no source archive, run
archive, receipt archive, module copy, scored byte copy or array is written,
and the arrays a race wrote go once its quality and hashes are recorded
(discard_race_arrays). The logs stay where the drivers wrote them; what leaves a
box is their tail (tools/box_persist_run.sh). archive/upload/fetch remain for
the campaign tools that still call them and for reading older records.
Nothing here is inside a clock.
"""
import argparse
import atexit
import hashlib
import gzip
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request

SCHEMA = "mojolearn.measurement.v1"
ROOT = Path(__file__).resolve().parents[1]
PREFIX = "measurements/records/v1"
RECEIPTS = "MOJOLEARN_MEASUREMENT_RECEIPTS"
#: the evidence scope of every record written since 2026-12-04 (AGENTS.md "What a run keeps"); older records carry
#: "own-arms" (our arms only, 2026-11-20) or "opponent" (source and run archives in R2)
RESULTS = "results"
NOT_ARCHIVED = dict(status="not-archived",
                    reason="the commit is the record of the source; results, quality, hashes, settings, the probe "
                           "and log tails are kept, no archive (AGENTS.md \"What a run keeps\")")
#: array and archive files a race writes (driver outputs, quality references, neural inputs, model exports)
ARRAY_SUFFIXES = (".npz", ".npy", ".bin", ".safetensors", ".pt")
#: a failed row keeps the arrays it wrote for its diagnosis when they total at most this
FAILED_ROW_ARRAY_BYTES = 64 * 1024 * 1024
_registered = False
_libraries = set()
_arms = {}
ENV_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
            "MOJOLEARN_BENCH_CPU_POLICY", "MOJOLEARN_NUMERIC_MODE",
            "MOJOLEARN_GPU_ARCH", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
            "LD_LIBRARY_PATH", "LIBRARY_PATH", "PYTHONPATH")


def runtime_environment(environ=None):
    """Retain numerical/runtime switches, excluding credentials and receipt paths."""
    environ = os.environ if environ is None else environ
    prefixes = ("MOJOLEARN_", "CUDA_", "HIP_", "HIPBLASLT_", "ROCR_", "ROCM_", "OMP_", "OPENBLAS_",
                "MKL_", "TORCH_", "PYTORCH_", "CUBLAS_", "CUDNN_", "NCCL_", "MODULAR_", "MAX_")
    ignored = {RECEIPTS, "MOJOLEARN_BOARD_RECEIPTS", "MOJOLEARN_BOARD_SESSION"}
    return {k: v for k, v in sorted(environ.items())
            if (k in ENV_KEYS or k.startswith(prefixes)) and k not in ignored
            and not any(word in k.upper() for word in ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "CREDS", "API_KEY", "R2_"))}


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, default=str) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(encoded(value))
    tmp.replace(path)


def _primary_rank(name):
    # The scored/ receipt is the one stored copy; any byte-identical member
    # (the driver's run/work/<lane>-<ds>-<arm>.npz) becomes a hard link to it.
    return (0 if name.startswith("scored/") else 1, name)


def archive(path, members):
    """Deterministic archive; names are controlled, never command strings.

    Byte-identical members are stored once: the first copy (scored/ first) as a
    regular file, every other as a tar hard link to it. `tarfile.extractfile`
    and `tar x` both resolve the link, so every member name still reads back
    its bytes (2026-11-14: the receipt was stored twice per race and filled
    the L40S pod).
    """
    # Full factor arrays make maximum gzip compression spend minutes on
    # retention after subsecond GPU calls. Fast compression preserves all
    # bytes and deterministic archives; it is outside every scored clock.
    primary, links = {}, []
    for name in sorted(members, key=_primary_rank):
        key = digest(members[name])
        if key in primary and len(members[name]) > 0:
            links.append((name, primary[key]))
        else:
            primary.setdefault(key, name)
    stored = sorted(set(members) - {name for name, _ in links})
    with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                                              compresslevel=1, mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as out:
            for name in stored:
                data = members[name]
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o644
                out.addfile(info, io.BytesIO(data))
            for name, target in sorted(links):
                info = tarfile.TarInfo(name)
                info.type = tarfile.LNKTYPE
                info.linkname = target
                info.mode = 0o644
                out.addfile(info)
    return dict(sha256=file_hash(path), bytes=Path(path).stat().st_size,
                local_path=str(Path(path).resolve()), status="local")


def _source_members(repo, drivers):
    """The tracked code and explicit driver files: (members, inventory, commit, manifest)."""
    repo = Path(repo)
    names = subprocess.check_output(["git", "-C", str(repo), "ls-files", "-z"]).decode().split("\0")
    suffixes = {".py", ".mojo", ".sh", ".c", ".h", ".cpp", ".hpp", ".toml", ".lock"}
    members, inventory = {}, {}
    for name in names:
        p = repo / name
        if (not name or p.suffix not in suffixes or not p.is_file()
                or name.startswith(("bench/results/", "verification/records/", "docs/", "docs-site/"))):
            continue
        members[name] = p.read_bytes()
        inventory[str(p.resolve())] = digest(members[name])
    for driver in drivers:
        p = Path(driver).resolve()
        if str(p) not in inventory:
            name = "external/" + digest(str(p).encode())[:16] + "/" + p.name
            members[name] = p.read_bytes()
            inventory[str(p)] = digest(members[name])
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(commit=commit, files={k: digest(v) for k, v in members.items()},
                    scope="tracked repository code and explicit driver files, actual working bytes")
    return members, inventory, commit, manifest


def source_commit(repo=ROOT, drivers=()):
    """Every job: the commit is the record of the source, no archive. The manifest digest names the working bytes and
    the inventory still lets seal() refuse a file that changed during the run."""
    _, inventory, commit, manifest = _source_members(repo, drivers)
    return dict(NOT_ARCHIVED, status="commit", kind="git commit", commit=commit,
                manifest_sha256=digest(encoded(manifest)), files=len(manifest["files"])), inventory


def credentials():
    # Never record credentials, signed URLs, arbitrary environment variables or
    # pip direct_url metadata in the public board or an archive.
    env = dict(os.environ)
    p = Path(os.environ.get("MOJOLEARN_R2_CREDS", str(Path.home() / ".mojolearn_r2")))
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip().removeprefix("export ")
            if line.startswith("R2_") and "=" in line:
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip("\"'"))
    import bincache
    return bincache.creds_from_env(env)


def upload(ref, request=None):
    """PUT then GET; keep the local bytes on every failure. Retry is idempotent."""
    bucket = ref.get("r2_bucket")
    if request is None:
        import bincache
        creds = credentials()
        bucket = creds["R2_BUCKET"]
        if Path(ref["local_path"]).stat().st_size > 128 * 1024 * 1024:
            return upload_streamed(ref, creds)
        request = lambda method, key, data=None: bincache.r2_request(creds, method, key, data=data, timeout=300)
    body = Path(ref["local_path"]).read_bytes()
    if digest(body) != ref["sha256"]:
        raise ValueError("local evidence bytes changed")
    key = "%s/%s.tar.gz" % (PREFIX, ref["sha256"])
    # FAIRNESS FIX (2026-10-13 audit): a transient transfer failure stopped
    # final retention even when the original upload had completed. Retry the
    # missing transfer only; never remeasure or reseal a completed race.
    uploaded = False
    for _ in range(3):
        try:
            if not uploaded:
                status, _ = request("PUT", key, body)
                if status not in (200, 201):
                    raise ValueError("R2 upload failed (HTTP %s)" % status)
                uploaded = True
            status, back = request("GET", key)
            if status != 200 or digest(back) != ref["sha256"]:
                raise ValueError("R2 evidence read-back mismatch")
            return dict(ref, r2_key=key, r2_bucket=bucket, status="verified", verification="GET sha256")
        except OSError:
            # URLError can contain a credential-bearing presigned URL.
            continue
    raise ValueError("R2 evidence request failed; local bytes retained") from None


def upload_streamed(ref, creds, opener=None):
    """Retain large archives with bounded memory and an independent GET hash.

    A retry first checks whether the previous PUT completed. Original local
    bytes survive every failure. This is transfer work, never a rerun.
    """
    import bincache
    opener = opener or urllib.request.urlopen
    path = Path(ref["local_path"])
    size = path.stat().st_size
    if file_hash(path) != ref["sha256"] or size != ref["bytes"]:
        raise ValueError("local evidence bytes changed")
    key = "%s/%s.tar.gz" % (PREFIX, ref["sha256"])

    def verified():
        h, count = hashlib.sha256(), 0
        url = bincache.presign("GET", key, 900, creds)
        with opener(urllib.request.Request(url, method="GET"), timeout=300) as response:
            if response.status != 200:
                return False
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                count += len(block)
                h.update(block)
        return count == size and h.hexdigest() == ref["sha256"]

    for _ in range(3):
        try:
            try:
                present = verified()
            except OSError:
                present = False
            if not present:
                url = bincache.presign("PUT", key, 900, creds)
                with path.open("rb") as stream:
                    request = urllib.request.Request(url, data=stream, method="PUT",
                                                     headers={"Content-Length": str(size)})
                    with opener(request, timeout=300) as response:
                        if response.status not in (200, 201):
                            raise ValueError("R2 upload failed (HTTP %s)" % response.status)
                present = verified()
            if present:
                return dict(ref, r2_key=key, r2_bucket=creds["R2_BUCKET"],
                            status="verified", verification="GET sha256")
        except OSError:
            continue  # never expose a credential-bearing URL in the error
    raise ValueError("R2 streamed evidence transfer failed; local bytes retained")


def public_ref(ref):
    return {k: v for k, v in ref.items() if k != "local_path"}


def fetch(ref, destination, request=None):
    """Download exactly the board's retained object, verifying before writing."""
    if request is None:
        import bincache
        creds = credentials()
        if ref.get("r2_bucket") and ref["r2_bucket"] != creds["R2_BUCKET"]:
            raise ValueError("configured R2 bucket differs from the measurement record")
        request = lambda key: bincache.r2_request(creds, "GET", key)
    try:
        status, body = request(ref["r2_key"])
    except urllib.error.URLError:
        raise ValueError("R2 evidence download failed") from None
    if status != 200 or digest(body) != ref["sha256"]:
        raise ValueError("downloaded evidence checksum mismatch")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)


def hardware_context(vendor=None):
    """Worker-observed physical GPU/driver and OS, outside any measured clock. Inside the campaign smoke's one
    worker process (tools/smoke_inproc.py) every arm is observed by that one process, so it is read once."""
    vendor = vendor or os.environ.get("MOJOLEARN_BOARD_VENDOR")
    if os.environ.get("MOJOLEARN_SMOKE_IN_PROCESS") == str(os.getpid()):
        import copy
        import smoke_inproc
        return copy.deepcopy(smoke_inproc.once(("hardware_context", vendor), lambda: _hardware_context(vendor)))
    return _hardware_context(vendor)


def _hardware_context(vendor):
    row = dict(vendor=vendor, host=platform.node(), os=platform.platform(),
               kernel=platform.release(), machine=platform.machine())
    try:
        if vendor in ("nvidia", "amd"):
            import bench_board_provenance
            row["gpu_driver_identity"] = bench_board_provenance.hardware_receipt(
                "cuda" if vendor == "nvidia" else "hip")
            if vendor == "amd":
                # ROCm 7 board setup (2026-10-30): the DO "AMD AI/ML Ready" image (ROCm 7.14) has no
                # /opt/rocm/.info/version; the version then comes from amd-smi or hipconfig, its source recorded
                version, source = bench_board_provenance.rocm_version()
                if not version:
                    raise ValueError("ROCm version missing")
                row["rocm_version"] = version
                row["rocm_version_source"] = source
        elif vendor == "apple":
            devices = json.loads(subprocess.check_output(
                ["system_profiler", "SPDisplaysDataType", "-json"], text=True, timeout=60))["SPDisplaysDataType"]
            if len(devices) != 1:
                raise ValueError("one unambiguous GPU required")
            g = devices[0]
            row["gpu"] = {k: g[k] for k in ("sppci_model", "_name", "sppci_cores", "spdisplays_mtlgpufamilysupport") if k in g}
            if not row["gpu"]:
                raise ValueError("GPU identity missing")
            row["driver_os_build"] = subprocess.check_output(["sw_vers", "-buildVersion"], text=True, timeout=10).strip()
        else:
            raise ValueError("GPU vendor missing")
        row["status"] = "verified"
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        row.update(status="unavailable", error=type(exc).__name__)
    return row


def worker_context():
    """The actual worker's environment, collected outside the fit clock."""
    try:
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
    except ImportError:
        pools = None
    quota = Path("/sys/fs/cgroup/cpu.max")
    runtime = {}
    torch = sys.modules.get("torch")
    if torch is not None:
        runtime["torch"] = dict(version=getattr(torch, "__version__", None),
            cuda=getattr(torch.version, "cuda", None), hip=getattr(torch.version, "hip", None),
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
    cupy = sys.modules.get("cupy")
    if cupy is not None:
        runtime["cupy"] = dict(version=cupy.__version__, driver=cupy.cuda.runtime.driverGetVersion(),
                               runtime=cupy.cuda.runtime.runtimeGetVersion())
    return dict(python=sys.version, executable=sys.executable, host=platform.node(),
                hardware=hardware_context(), runtime=runtime,
                packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                          if d.metadata.get("Name")},
                environment=runtime_environment(),
                cpu_quota=quota.read_text().strip() if quota.exists() else None,
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                thread_pools=pools)


def register_worker(library, arm=None):
    global _registered
    if not os.environ.get(RECEIPTS):
        return
    _libraries.add(library)
    if arm:
        _arms[arm] = library
    if _registered:
        return
    _registered = True
    def finish():
        row = dict(library=library, libraries=sorted(_libraries), arms=dict(_arms),
                   argv=sys.argv, pid=os.getpid(), final=True)
        try:
            import bench_board_probe
            row.update(worker_context())
            row["versions"] = {a: bench_board_probe.library_version(lib) for a, lib in _arms.items()}
            files = {}
            for name, mod in list(sys.modules.items()):
                filename = getattr(mod, "__file__", None)
                if not filename or not name.startswith("mojolearn"):
                    continue
                p = Path(filename)
                if p.is_file() and p.suffix in (".py", ".so", ".dylib"):
                    files[str(p.resolve())] = file_hash(p)
            row.update(status="recorded", loaded_mojolearn_files=files)
        except Exception as exc:
            row.update(status="failed", error=type(exc).__name__)
        write(Path(os.environ[RECEIPTS]) / (str(os.getpid()) + ".json"), row)
    atexit.register(finish)


def begin(ctx, race, settings, data):
    """Snapshot before any parameter probe or scored execution."""
    if not data.get("identity") or any(v is None for v in data.get("files", {}).values()):
        raise ValueError("measurement input identity is missing; refused before timing")
    if "measurement_source" not in ctx:
        drivers = [ctx[k] for k in ("tree_driver", "classical_driver", "more_driver", "neural_driver", "algos_driver") if ctx.get(k)]
        ctx["measurement_source"], ctx["measurement_inventory"] = source_commit(drivers=drivers)
    parent = Path(ctx["out"]) / "evidence" / "runs"
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="race-", dir=parent))
    (directory / "workers").mkdir()
    recipe = dict(schema=SCHEMA, source=public_ref(ctx["measurement_source"]), race=race,
                  settings=settings, dataset=data, hardware=ctx.get("box"),
                  artifact_identity=ctx.get("artifact_identity"),
                  policy="one excluded warmup; scored rounds recorded individually; no timer changes")
    write(directory / "recipe.json", recipe)
    return directory, recipe


def scored_state_key(phase, cell):
    """Fit and distinct inference batches must never share output receipts."""
    return (phase, cell["arm"], cell.get("batch")) if phase == "infer" else (phase, cell["arm"])


def scored_state_refs(rec):
    """Check each scored call's output and model receipts, independently of timers: (refs, missing).

    The workers keep no bytes (AGENTS.md "What a run keeps"): each row records the canonical output and model hashes
    the scored call produced (status "hash-only"). Model snapshots and output identity are separate; an unavailable
    public model export is an explicit coverage gap, not an output-identity failure. These receipts do not compare
    vendors or certify a complete fitted-state contract.
    """
    refs, missing = {}, {}
    cells = [("fit", cell) for cell in rec.get("cells") or []]
    cells += [("infer", cell) for cell in rec.get("infer_cells") or []]
    for phase, cell in cells:
        if cell.get("stored") or cell.get("arm") in rec.get("stored_arms", []):
            continue
        key = scored_state_key(phase, cell)
        receipts = cell.get("state_receipts") or []
        if not receipts:
            if (rec.get("family") in ("trees", "neural", "classical", "classical2", "algos")
                    and (phase == "fit" or rec.get("family") == "trees")
                    and cell.get("mode") in ("identical", "fast")
                    and cell.get("status") in ("ok", "not-scored", "recompiled-in-clock")):
                missing[key] = ["scored output receipt missing"]
            continue
        rows, failures = [], []
        if phase == "infer":
            expected = len(cell["times_ms"]) if "times_ms" in cell else cell.get("rounds")
            if expected is None or [r.get("round") for r in receipts] != list(range(1, expected + 1)):
                failures.append("scored inference receipt rounds do not match measured rounds")
        for index, receipt in enumerate(receipts):
            row = dict(receipt_index=index, model=dict(status="unavailable", reason="no model receipt"))
            if phase == "infer":
                row.update(phase=phase, batch=cell.get("batch"), round=receipt.get("round"),
                           input=dict(sha256=receipt.get("input_sha256"), shape=receipt.get("input_shape"),
                                      dtype=receipt.get("input_dtype")))
            try:
                if phase == "infer" and (receipt.get("phase") != phase or receipt.get("batch") != cell.get("batch")):
                    raise ValueError("scored receipt phase/batch differs from measurement")
                if receipt.get("retention_error"):
                    raise ValueError(receipt["retention_error"])
                if receipt.get("output_status") != "ok":
                    raise ValueError("scored output unavailable")
                row["output"] = dict(status="hash-only", canonical_sha256=receipt.get("output_sha256"))
            except (ValueError, TypeError, KeyError) as exc:
                failures.append("scored output %d: %s" % (index, exc))
            model = receipt.get("model") or {}
            row["model"] = ({k: model[k] for k in ("status", "class", "source", "reason", "error") if k in model}
                            or row["model"])
            if model.get("status") == "ok":
                row["model"]["sha256"] = model.get("sha256")
            elif model.get("status") == "error" and model.get("retention_error"):
                failures.append("scored model %d: %s" % (index, model.get("error", "export failed")))
            rows.append(row)
        refs[key] = rows
        if failures:
            missing[key] = failures
    return refs, missing


class LoadedBytesMissing(ValueError):
    """A worker's loaded module is gone or its bytes differ from the recorded hash."""


def loaded_module_ref(ctx, filename, sha):
    """Check one loaded native module against the worker's hash; return its record (path, sha256 and size, status
    "not-archived": the wheel identity names its bytes, no copy is made). A module that is gone or whose bytes no
    longer match the worker's hash raises LoadedBytesMissing."""
    cache = ctx.setdefault("loaded_modules", {})
    p = Path(filename)
    if not p.is_file():
        raise LoadedBytesMissing(filename)
    st = p.stat()
    # Re-hash a module only when its path, size or mtime is new to this run.
    signature = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    entry = cache.get(sha)
    if entry is None or signature not in entry["seen"]:
        if file_hash(p) != sha:
            raise LoadedBytesMissing(filename)
    if entry is None:
        entry = cache[sha] = dict(ref=dict(NOT_ARCHIVED, module_sha256=sha, module_bytes=st.st_size,
                                           module_name=p.name), seen=set())
    entry["seen"].add(signature)
    return entry["ref"]


def seal(ctx, directory, recipe, rec):
    """Check the measured records and attach each cell's measurement record.

    No archive is written (AGENTS.md "What a run keeps"): the board record holds the times, quality, hashes,
    settings and per-arm measurement record; the race directory keeps its small JSON (recipe, preflight, workers,
    loaded.json, upload.json) and the logs stay where the drivers wrote them."""
    directory = Path(directory)
    changed = [p for p, h in ctx["measurement_inventory"].items() if not Path(p).is_file() or file_hash(p) != h]
    workers = [json.loads(p.read_text()) for p in sorted((directory / "workers").glob("*.json"))]
    missing = []
    state_refs, state_missing = scored_state_refs(rec)
    for field in ("log", "race_json"):
        if rec.get(field) and not (Path(ctx["out"]) / rec[field]).is_file():
            missing.append(field)
    # The loaded product modules: path, sha256 and size of each (the wheel identity names the bytes; no copy).
    loaded = []
    for worker in workers:
        for filename, sha in worker.get("loaded_mojolearn_files", {}).items():
            try:
                shared = loaded_module_ref(ctx, filename, sha)
            except LoadedBytesMissing:
                missing.append("loaded bytes: " + filename)
                continue
            loaded.append(dict(path=filename, name=Path(filename).name, sha256=sha,
                               bytes=shared.get("module_bytes"), archive=public_ref(shared),
                               member=sha + "/" + Path(filename).name))
    write(directory / "loaded.json", dict(artifact_identity=ctx.get("artifact_identity"),
                                          modules=sorted(loaded, key=lambda m: (m["sha256"], m["path"]))))
    if changed:
        missing.append("source changed during run")
    before = (rec.get("preflight") or {}).get("arms") or {}
    after = (rec.get("params") or {}).get("arms") or {}
    if (rec.get("preflight") or {}).get("verdict") != "MATCHED":
        missing.append("preflight did not pass")
    if (rec.get("params") or {}).get("schema") != "mojolearn.parameter-parity.v2":
        missing.append("strict timed-worker parameter audit")
    # An arm whose every cell the board refused (e.g. the pure-PyTorch twin of mamba1-forward, not an
    # opponent) never runs a timed call, so it has no timed read-back to retain. Without this exemption its
    # absence marked the measured arms' cells incomplete and stopped the 0.8.49 AMD race (2026-10-16).
    # An arm refused at fit never runs inference, so its infer cells read UNKNOWN("no inference lines") rather than
    # REFUSED; judging the arm by its fit cells keeps such an arm exempt (2026-10-30: AMD trees/gbdt-lossguide/taxi,
    # where the by-name refused lightgbm-cuda arm marked the xgboost-gpu comparison INSUFFICIENT).
    refused = {}
    for cell in rec.get("cells") or []:
        arm = cell.get("arm")
        refused[arm] = refused.get(arm, True) and str(cell.get("status") or "").startswith("REFUSED")
    for arm in rec.get("arms", []):
        if arm in rec.get("stored_arms", []) or arm in rec.get("unsupported_arms", {}) or refused.get(arm):
            continue
        params = after.get(arm)
        if not params or not before.get(arm):
            missing.append("timed parameter read-back missing: " + arm)
        elif any(params.get(k) != before[arm].get(k) for k in ("params", "raw_params", "implementation")):
            missing.append("effective parameters/implementation changed after preflight: " + arm)
    ref = dict(NOT_ARCHIVED)
    write(directory / "upload.json", dict(source=ctx["measurement_source"], run=ref))
    for phase, field in (("fit", "cells"), ("infer", "infer_cells")):
        for cell in rec.get(field) or []:
            if cell.get("stored") or cell.get("arm") in rec.get("stored_arms", []):
                continue
            params = cell.get("params") or ((rec.get("params") or {}).get("arms") or {}).get(cell.get("arm"))
            absent = list(missing)
            state_key = scored_state_key(phase, cell)
            absent.extend(state_missing.get(state_key, []))
            if not params:
                absent.append("effective parameters")
            fitted = cell.get("fitted_parameters") or []
            for actual in fitted:
                if actual is not None and (actual.get("params") != (params or {}).get("raw_params")
                        or actual.get("implementation") != (params or {}).get("implementation")):
                    absent.append("actual fitted estimator settings changed after preflight")
            if cell.get("mode") == "opponent" and not (params or {}).get("implementation"):
                absent.append("library implementation read-back")
            if not (cell.get("library_version") or cell.get("version")):
                absent.append("worker library version")
            # A different arm importing the same library is not this arm's receipt.
            witnessed = [w for w in workers if w.get("status") == "recorded" and
                         cell.get("arm") in (w.get("arms") or {})]
            if not witnessed:
                absent.append("worker receipt")
            probe = ((rec.get("preflight") or {}).get("probe_workers") or {}).get(cell.get("arm")) or {}
            for w in witnessed:
                version = (w.get("versions") or {}).get(cell.get("arm"))
                if not version or version != probe.get("version") or version != (cell.get("library_version") or cell.get("version")):
                    absent.append("worker library version changed or missing: " + cell.get("arm", "?"))
                if cell.get("device") == "gpu" and ((w.get("hardware") or {}).get("status") != "verified"
                        or w.get("hardware") != probe.get("hardware")):
                    absent.append("worker GPU/driver/OS changed or missing: " + cell.get("arm", "?"))
                if w.get("environment") != probe.get("environment") or "environment" not in probe:
                    absent.append("worker runtime settings changed or missing: " + cell.get("arm", "?"))
            if cell.get("mode") != "opponent" and not any(w.get("loaded_mojolearn_files") for w in witnessed):
                absent.append("loaded product code receipt")
            if not (measured_shape(cell, rec) or cell.get("batch_rows")):
                absent.append("actual measured input shape")
            if not (cell.get("comparability") or {}).get("span"):
                absent.append("timing boundary")
            record = dict(schema=SCHEMA, phase=phase, source=recipe["source"], artifacts=public_ref(ref),
                          evidence_scope=RESULTS,
                          software=dict(library=cell.get("library"), version=cell.get("library_version") or cell.get("version")),
                          parameters=params, dataset=recipe["dataset"], shape=measured_shape(cell, rec),
                          invocation=dict(implementation=(params or {}).get("implementation"),
                              effective_arguments=(params or {}).get("raw_params"),
                              readback_source=(params or {}).get("source"),
                              note="Observed library object/function and effective settings; the exact call site is in the source commit."),
                          seed=(params or {}).get("params", {}).get("seed"),
                          iteration_receipts=cell.get("iteration_receipts"),
                          fitted_parameters=fitted,
                          parameter_exceptions=[e for e in (rec.get("params") or {}).get("exceptions", [])
                                                if e.get("arm") == cell.get("arm")],
                          hardware=witnessed[0].get("hardware") if witnessed else None,
                          controller_hardware=recipe["hardware"],
                          numeric_mode=cell.get("mode_witness") or cell.get("mode"),
                          timing=dict(span=(cell.get("comparability") or {}).get("span"), rounds=cell.get("rounds"),
                                      warmup_ms=cell.get("warmup_ms"), times_ms=cell.get("times_ms")),
                          command=rec.get("command"), workers=witnessed,
                          completeness="complete" if not absent else "incomplete", missing=absent)
            if state_key in state_refs:
                rows = state_refs[state_key]
                record["scored_state"] = dict(receipts=rows, comparison="not compared",
                    phase=phase, batch=cell.get("batch") if phase == "infer" else None,
                    scope=("final scored fit" if rec.get("family") == "trees" and phase == "fit"
                           else "each captured scored call"),
                    cross_vendor_promise=cell.get("mode") == "identical",
                    eligibility="cross-vendor output comparison requires identical mode, same numerical source, inputs, initial state and settings")
            record["id"] = digest(encoded(record))
            cell["measurement"] = record
    # The finalized record is its row in board.json; no receipt archive is written.
    rec["evidence_receipt"] = public_ref(dict(NOT_ARCHIVED))
    rec["evidence_scope"] = RESULTS
    rec["evidence_directory"] = str(directory.relative_to(Path(ctx["out"])))
    if changed:
        rec["evidence_failure"] = "source changed during measurement"
        rec["evidence_failure_kind"] = "source_changed"
    elif state_missing:
        rec["evidence_failure"] = "incomplete scored receipts; local results retained, no further races permitted"
        rec["evidence_failure_kind"] = "retention"
    elif any(c.get("status") == "ok" and (c.get("measurement") or {}).get("completeness") != "complete"
             for c in (rec.get("cells") or []) + (rec.get("infer_cells") or [])
             if not c.get("stored") and c.get("arm") not in rec.get("stored_arms", [])):
        rec["evidence_failure"] = "incomplete worker evidence; recipe excluded, raw evidence retained"
        rec["evidence_failure_kind"] = "metadata"
        rec["status"] = "failed"
    return rec


def discard_race_arrays(ctx, directory, rec):
    """Every job, once seal() has recorded the row's quality and hashes: delete every
    array and archive file the race wrote (ARRAY_SUFFIXES and *.tar.gz under out/work, out/raw, out/logs and the
    race's evidence directory, written since its recipe.json): the drivers' scored outputs and quality references,
    the neural inputs and kept outputs, model exports. Logs and JSON stay. A failed row keeps its arrays for its
    diagnosis when they total at most FAILED_ROW_ARRAY_BYTES. Records what went (or stayed) in the row; returns the
    bytes freed (AGENTS.md "What a run keeps": no arrays, locally or in R2)."""
    out, directory = Path(ctx["out"]).resolve(), Path(directory).resolve()
    started = (directory / "recipe.json").stat().st_mtime
    found = []
    for root in [out / sub for sub in ("work", "raw", "logs")] + [directory]:
        for p in root.rglob("*") if root.is_dir() else ():
            try:
                st = p.lstat()
            except OSError:
                continue
            if (p.is_file() and not p.is_symlink() and st.st_mtime >= started
                    and (p.suffix in ARRAY_SUFFIXES or p.name.endswith(".tar.gz"))):
                found.append((p, st.st_size))
    total = sum(size for _, size in found)
    if rec.get("status") not in ("done", "unsupported") and total <= FAILED_ROW_ARRAY_BYTES:
        rec["arrays_kept_for_diagnosis"] = dict(files=len(found), bytes=total)
        return 0
    freed = 0
    for p, size in found:
        try:
            p.unlink()
            freed += size
        except OSError:
            pass
    rec["arrays_discarded"] = dict(files=len(found), bytes=freed,
                                   reason="quality and hashes recorded; arrays are not kept")
    return freed


def blocks_campaign(record):
    """Shared retention/source failures stop; retained recipe metadata failures do not."""
    return bool(record.get("evidence_failure")) and record.get("evidence_failure_kind") != "metadata"


def measured_shape(cell, rec):
    shape = cell.get("shape")
    if shape:
        return shape
    params = ((cell.get("measurement") or {}).get("parameters")) or cell.get("params") or {}
    arrays = (params.get("raw_params") or params.get("params") or {}).get("input_arrays")
    if isinstance(arrays, list) and arrays and all(
            isinstance(a, dict) and isinstance(a.get("shape"), list) and a["shape"]
            and all(type(n) is int and n > 0 for n in a["shape"])
            and a.get("dtype") and isinstance(a.get("sha256"), str) and len(a["sha256"]) == 64
            for a in arrays):
        return {"input_arrays": arrays}
    return rec.get("inputs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["fetch"])
    ap.add_argument("board")
    ap.add_argument("--race")
    ap.add_argument("--arm", default="ours")
    ap.add_argument("--kind", choices=["source", "artifacts"], default="artifacts")
    ap.add_argument("--destination")
    args = ap.parse_args()
    # fetch: an archive an older record (before 2026-12-04) names in R2
    if not args.race or not args.destination:
        ap.error("fetch requires --race and --destination")
    board = json.loads(Path(args.board).read_text())
    race = board["races"][args.race]
    cell = next(c for c in race["cells"] if c.get("arm") == args.arm)
    fetch(cell["measurement"][args.kind], args.destination)
