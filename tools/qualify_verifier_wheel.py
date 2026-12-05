#!/usr/bin/env python3
"""Qualify the installed verifier CLI on one exact wheel, outside the checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import zipfile

#: the tree this runner sits in: the multi-GPU tools (tools/multi_gpu/) are not in the wheel
ROOT = Path(__file__).resolve().parent.parent
COMMAND_TIMEOUT_SECONDS = 180  # Keep this standalone shipped runner dependency-free.


#: wheel-name prefix -> distribution of the split Linux GPU plugins
#: (bindings/mojolearn/gpu_plugins.py; spelled here because this driver ships
#: alone to the box, stdlib only, with no checkout beside it).
PLUGIN_DISTRIBUTIONS = {name.replace("-", "_"): name for name in (
    "mojolearn-nvidia", "mojolearn-amd")}  # the NVIDIA wheel carries its PTX set (2026-11-05)


def require(condition, reason):
    """Evidence checks also apply when called by an optimized interpreter."""
    if not condition:
        raise AssertionError(reason)


def _self_test_sides(doc):
    """{side: row} of the sides a v2 self-test ran (2026-11-24: each side is
    nudged on its own; a side this installation lacks reads ran=False)."""
    require(doc.get("format") == "mojolearn.verify-tamper-test.v1", "unexpected tamper-test format")
    return {side: row for side, row in doc["sides"].items() if row.get("ran")}


def _gpu_side_absent(doc):
    """True when the report says this installation has no GPU side."""
    return (doc.get("sides") or {}).get("gpu_available") is False


def admit(kind, doc, models):
    if kind == "coverage":
        require(doc["lanes"] and doc["cpu_execution_counts"]["declared"] > 0, "no CPU coverage declared")
    elif kind == "self-test":
        require(doc["passed"] is True, "tamper test failed")
        ran = _self_test_sides(doc)
        require("cpu" in ran, "the self-test did not run its CPU side")
        for side, row in ran.items():
            require(row["clean"]["state"] == "IDENTICAL", (side, row["clean"]))
            require(row["perturbed"]["state"] == "DIVERGENT", (side, row["perturbed"]))
    else:
        # A v2 report has one row per cell part PER SIDE (device="cpu" and
        # device="gpu" in one process); the side is part of the key.
        cells = {(r["lane"], r["fixture"], r["part"], r.get("side")): r for r in doc["cells"]}
        require(len(cells) == len(doc["cells"]), "duplicate cell")
        no_gpu = _gpu_side_absent(doc)

        def absent_ok(row):  # the GPU side of an installation without one reads N/A, never a failure
            return no_gpu and row.get("side") == "gpu" and row["state"] == "N/A"

        if kind == "extended":
            owed = [r for r in cells.values() if r["state"] == "OWED"]
            require((doc["exit"], doc["verdict"]) == ((5, "INCOMPLETE") if owed else (0, "VERIFIED")),
                    "extended verdict disagrees with the cells")
            for row in cells.values():
                require(row["state"] in ("IDENTICAL", "N/A", "OWED"), row)
                if row["state"] == "OWED":
                    require(row["part"] in ("batchgrad", "batchscale", "ragged", "rlpair"), row)
                    require(row.get("error") is None and re.fullmatch("[0-9a-f]{16}", row["value"]), row)
        else:
            require(doc["exit"] == 0 and doc["verdict"] == "VERIFIED", "verification failed")
        if kind == "models":
            expected = {(f"portable:{m['lane']}", m["fixture"], part)
                        for m in models for part in ("model", "batch")}
            require(expected and {k[:3] for k in cells} == expected, "model cells differ from the manifest")
            require({k[:3] for k in cells if k[3] in (None, "cpu")} == expected, "a model has no CPU-side row")
            require(all(row["state"] == "IDENTICAL" or absent_ok(row) for row in cells.values()),
                    "model cell failed")
            require(doc["selection"]["models_only"] is True, "expected a models-only report")
        else:
            for part in ("train", "infer", "batch"):
                rows = [r for k, r in cells.items() if k[:3] == ("knn", "base", part)]
                require(any(r.get("side") in (None, "cpu") for r in rows), ("knn", "base", part, "no CPU side"))
                if not all(r["state"] == "IDENTICAL" or absent_ok(r) for r in rows):
                    raise AssertionError(("knn", "base", part, [(r.get("side"), r["state"]) for r in rows]))
            if kind == "extended":
                require({"batchgrad", "batchscale", "ragged", "rlpair"} <= {row["part"] for row in cells.values()},
                        "extended batch checks are missing")


EXPANDED_API_GUARD = """import hashlib,importlib,json,pathlib
from mojolearn import _backend
apis = {
    'mojolearn.models': ['CausalLM', 'ParallelCausalLM'],
    'mojolearn.parallel_ivf': ['DistributedIVFIndex'],
    'mojolearn.parallel_model_selection': ['cross_val_score'],
    'mojolearn.parallel_gaussian_process': ['fit_gaussian_process_classifier', 'predict_gaussian_process_classifier'],
    'mojolearn.parallel_forecasting': ['predict_arima', 'forecast_arima', 'predict_exponential_smoothing', 'forecast_exponential_smoothing'],
    'mojolearn.parallel_classical': ['fit_kmeans', 'fit_logistic', 'fit_svm', 'fit_gaussian_process', 'fit_arima', 'transform_rbf_sampler'],
    'mojolearn.parallel_ensemble': ['fit_forest', 'fit_boosting', 'fit_isolation_forest', 'fit_ordered_rmse', 'fit_feature_freq', 'ParallelForestPredictor'],
    'mojolearn.parallel_graph': ['fit_graph', 'transform_umap'],
    'mojolearn.parallel_neighbors': ['ParallelQueries'],
    'mojolearn.parallel_neighbors_reference': ['ReferenceShardedNeighbors'],
    'mojolearn.parallel_preprocessing': ['fit_scaler', 'transform_scaler'],
}
for name, symbols in apis.items():
    module = importlib.import_module(name)
    for symbol in symbols:
        if not callable(getattr(module, symbol, None)):
            raise RuntimeError(name + '.' + symbol + ' is unavailable')
native = _backend.binding('_mojolearn_ivf', 'identical')
symbols = ['ivf_flat_partial_search', 'ivf_finalize_distances']
for symbol in symbols:
    if not callable(getattr(native, symbol, None)):
        raise RuntimeError('rebuild IVF binding: missing ' + symbol)
gbdt = _backend.binding('_mojolearn_gbdt', 'identical')
if not callable(getattr(gbdt, 'gbdt_fit', None)):
    raise RuntimeError('GBDT binding has no fit entry for cross-validation')
gbdt_path = pathlib.Path(gbdt.__file__).resolve()
path = pathlib.Path(native.__file__).resolve()
print(json.dumps(dict(apis=apis, ivf_symbols=symbols, gbdt_symbols=['gbdt_fit'],
                     gbdt_binding=str(gbdt_path), gbdt_sha256=hashlib.sha256(gbdt_path.read_bytes()).hexdigest(),
                     binding=str(path),
                     binding_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
"""


def expanded_checks(run, python, work, output, *, vendor, scope, devices=None):
    """Use the public installed CLI; every successful command is checkpointed."""
    full = scope == 'expanded'
    if full and vendor not in ('metal', 'cuda', 'hip'):
        raise RuntimeError('expanded scope requires a physical GPU backend')
    if devices and (not full or vendor not in ('cuda', 'hip')):
        raise RuntimeError('multi-GPU qualification requires expanded CUDA/HIP scope')
    report = dict(scope=scope, release_qualified=False,
                  physical_execution_trace='OWED', native_fault_controls='SEPARATE_GATE',
                  cross_validation='OWED',
                  multi_gpu='NOT_APPLICABLE' if vendor == 'metal' else 'OWED')
    if full:
        report['apis'] = run('expanded-api', [python, '-c', EXPANDED_API_GUARD], work, True)
    for device in (('cpu', 'gpu') if full else ('cpu',)):
        run('loaded-lm-' + device, [python, '-m', 'mojolearn', 'verify-causal-lm',
            '--device', device, '--formats', 'float32', 'bfloat16', 'int8',
            '--output', str(output / ('loaded-lm-' + device + '-capture.json'))], work)
    if full:
        run('loaded-lm-cpu-gpu-compare', [python, '-m', 'mojolearn', 'verify-causal-lm',
            '--compare', str(output / 'loaded-lm-cpu-capture.json'),
            str(output / 'loaded-lm-gpu-capture.json')], work)
    if devices:
        # the two-GPU checks are not verify commands and not in the wheel (Andrew, 2026-11-26): the multi-GPU tools
        run('distributed', [python, str(ROOT / 'tools' / 'multi_gpu' / 'verify_distributed.py'),
            '--devices', ','.join(map(str, devices)), '--require-installed',
            '--out', str(output / 'distributed-capture.json')], work)
        run('cross-validation', [python, str(ROOT / 'tools' / 'multi_gpu' / 'verify_parallel_cv.py'),
            '--devices', ','.join(map(str, devices)), '--require-backend', vendor, '--require-installed',
            '--out', str(output / 'cross-validation')], work)
        report['cross_validation'] = 'NUMERICS_AND_PLACEMENT_CHECKED_EXECUTION_TRACE_OWED'
        for name, selected in [('split', devices), ('reversed', tuple(reversed(devices)))]:
            path = output / ('loaded-lm-' + name + '-capture.json')
            # the layer-to-GPU split is not a verify option (Andrew, 2026-11-26: verify is one GPU only); the
            # capture module's own entry point keeps it
            run('loaded-lm-' + name, [python, '-m', 'mojolearn._verify_causal_lm',
                '--device', 'gpu', '--formats', 'float32', 'bfloat16', 'int8',
                '--layer-devices', *map(str, selected), '--output', str(path)], work)
            run('loaded-lm-' + name + '-compare', [python, '-m', 'mojolearn', 'verify-causal-lm',
                '--compare', str(output / 'loaded-lm-gpu-capture.json'), str(path)], work)
        report['multi_gpu'] = dict(classical='NUMERICS_AND_PLACEMENT_CHECKED',
                                   loaded_lm='SPLIT_AND_REVERSED_NUMERICS_CHECKED_PLACEMENT_TRACE_OWED')
    return report


INSTALLED_GUARD = """import json,pathlib,sys,mojolearn
from mojolearn import _backend
p=pathlib.Path(mojolearn.__file__).resolve()
prefix=pathlib.Path(sys.prefix).resolve()
if not p.is_relative_to(prefix) or 'site-packages' not in p.relative_to(prefix).parts:
    raise RuntimeError(f"qualification requires an installed package in this interpreter's site-packages: {p}")
if mojolearn.__version__ != sys.argv[1]:
    raise RuntimeError(f"installed Mojolearn version {mojolearn.__version__} differs from {sys.argv[1]}")
arch=_backend.gpu_arch()
ptx=_backend.baseline_selection_receipt()
if ptx is not None:
    _backend.binding('_mojolearn', 'identical')
    ptx=_backend.baseline_selection_receipt()
print(json.dumps(dict(package=str(p),version=mojolearn.__version__,vendor=mojolearn.vendor(),
                     gpu_arch=arch,gpu_plugin=_backend.gpu_plugin(),ptx_selection=ptx,
                     ptx_payload_files=_backend.ptx_payload_files(),
                     device_arch=_backend._device_arch('cuda')[0] if mojolearn.vendor()=='cuda' else None)))
"""


def admit_ptx_selection(installed, source_commit):
    """Require the installed, source-bound PTX set, including a loaded binding."""
    if installed.get('vendor') != 'cuda' or installed.get('gpu_arch') != 'sm_80':
        raise AssertionError('PTX qualification requires the CUDA sm_80 set')
    selection = installed.get('ptx_selection')
    if not isinstance(selection, dict) or selection.get('schema') != 'mojolearn.ptx-selection.v2':
        raise AssertionError('missing PTX selection receipt')
    if (selection.get('selected') != 'ptx' or selection.get('code_format') != 'ptx'
            or selection.get('arch') != 'sm_80' or selection.get('numeric_mode') != 'identical'):
        raise AssertionError('identical PTX execution is required')
    if not source_commit or selection.get('source_commit') != source_commit:
        raise AssertionError('PTX source differs from the installed core')
    if not re.fullmatch('[0-9a-f]{64}', str(selection.get('manifest_sha256'))):
        raise AssertionError('missing PTX manifest digest')
    payloads = installed.get('ptx_payload_files')
    loaded = selection.get('loaded_files')
    if not isinstance(payloads, dict) or not isinstance(loaded, list) or not loaded:
        raise AssertionError('PTX binding load evidence is missing')
    for row in loaded:
        if (not isinstance(row, dict) or not isinstance(row.get('file'), str)
                or not row['file'].startswith('identical/')
                or not re.fullmatch('[0-9a-f]{64}', str(row.get('sha256')))
                or payloads.get(row['file']) != row['sha256']):
            raise AssertionError('loaded binding is outside the identical PTX manifest')
    return selection


def ptx_smoke_device(installed, source_commit):
    """The physical CUDA architecture proved by a PTX smoke, or None."""
    device = installed.get('device_arch')
    # The CUDA driver reports compute capability as sm_<major><minor>.
    match = re.fullmatch(r'sm_([1-9][0-9]+)', device) if isinstance(device, str) else None
    if not match or int(match[1]) < 80:
        return None
    try:
        admit_ptx_selection(installed, source_commit)
    except AssertionError:
        return None
    return device


def admit_ptx_bindings(doc, installed):
    """Bind numerical workers to the identical PTX payload, not just a preflight."""
    payloads = {digest for name, digest in installed['ptx_payload_files'].items()
                if name.startswith('identical/')}
    gpu = [row for row in doc.get('bindings', []) if row.get('kind') != 'host']
    require(gpu and not doc.get('bindings_error'), 'missing numerical worker binding evidence')
    require(all(row.get('sha256') in payloads for row in gpu),
            'numerical worker loaded a binding outside the identical PTX payload')
    return dict(bindings=len(gpu), sha256=sorted({row['sha256'] for row in gpu}))


def runner(manifest, receipt, output):
    """(save, run): the receipt checkpoint and the bounded job runner, in a
    clean environment."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MOJOLEARN_") and k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE")}
    env.update(MOJOLEARN_NUMERIC_MODE="identical", PYTHONNOUSERSITE="1")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MOJOLEARN_CPU_THREADS"):
        env[name] = "1"

    def save():
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(receipt)

    def run(name, command, cwd, json_output=False, allowed_exits=(0,)):
        import time
        started = time.monotonic()
        deadline = float(os.environ.get("MOJOLEARN_GATE_DEADLINE", "inf"))
        timeout = max(0, min(COMMAND_TIMEOUT_SECONDS, deadline - time.time()))
        timed_out = False
        path = output / (name + (".json" if json_output else ".log"))
        with path.open("w") as stdout, (output / (name + ".stderr.log")).open("w") as stderr:
            proc = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=stdout, stderr=stderr, start_new_session=True)
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                code = 124
        manifest["jobs"].append(dict(name=name, exit_code=code, output=str(path),
                                     elapsed_seconds=time.monotonic() - started, timed_out=timed_out,
                                     timeout_seconds=COMMAND_TIMEOUT_SECONDS))
        save()
        if code not in allowed_exits:
            raise RuntimeError(f"{name} failed with exit {code}; see {path}")
        if not json_output:
            return None
        text = path.read_text()
        # The document starts at its first "{" line. Native library notices printed to
        # stdout before it (0.8.63: RandomForest's "WARN: The number of bins ...") are kept
        # beside the job's output, never parsed as or dropped from the evidence.
        lines = text.splitlines(keepends=True)
        start = next((i for i, line in enumerate(lines) if line.rstrip() == "{"), 0)
        if start:
            (output / (name + ".stdout-noise.log")).write_text("".join(lines[:start]))
        return json.loads("".join(lines[start:]))

    return save, run


#: --no-identity-lanes: the jobs that execute identity lanes, dropped when the one column record ran them
IDENTITY_LANE_JOBS = ("models", "extended", "self-test")
IDENTITY_RECORDED_ONCE = "recorded-once"


def qualify_jobs(run, save, manifest, python, work, output, models, scope, devices, version):
    """The smoke's jobs against an installed package: the same for a wheel
    installed here and for a package pip resolved from an index."""
    manifest["installed"] = run("installed", [python, "-c", INSTALLED_GUARD, version], work, True)
    if manifest.get('require_ptx'):
        admit_ptx_selection(manifest["installed"], manifest["source_commit"])
    save()
    # Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a
    # reason to rerun. One fit per cell (--repeats 1), and the `batch` job is
    # deleted: `extended` runs the same knn/base train, infer and batch cells
    # (admit() requires IDENTICAL results) plus the batch checks.
    commands = {
        "coverage": ["--coverage"],
        "models": ["--models-only", "--repeats", "1"],
        "extended": ["--lanes", "knn", "--fixtures", "base", "--repeats", "1", "--batch-checks", "--no-models"],
        "self-test": ["--tamper-test"],   # the job key is the release receipts'; the flag is --tamper-test
    }
    if manifest.get("identity_lanes") == IDENTITY_RECORDED_ONCE:
        # ONE EXECUTION OF THE IDENTITY LANES PER DEVICE CLASS (Andrew 2026-11-05, release.py
        # --identity-on-wheels): the column record of these exact installed wheels
        # (tools/identity_wheel_record.py) ran every owed lane; these three re-ran a subset of them.
        commands = {name: flags for name, flags in commands.items() if name not in IDENTITY_LANE_JOBS}
    if scope == 'cpu-only':
        commands = {name: flags for name, flags in commands.items() if name in ('coverage', 'models')}
    manifest['expanded'] = expanded_checks(run, python, work, output,
        vendor=manifest['installed']['vendor'], scope=scope, devices=devices)
    save()
    for kind, flags in commands.items():
        doc = run(kind, [python, "-m", "mojolearn", "verify", *flags, "--json"], work, True,
                  (0, 5) if kind == "extended" else (0,))
        admit(kind, doc, models)
        from collections import Counter
        counts = manifest.setdefault("coverage_counts", {})
        if kind == "models":
            counts[kind] = dict(expected=len(models) * 2, completed=len(doc["cells"]),
                                states=dict(Counter(row["state"] for row in doc["cells"])))
        elif kind == "extended":
            counts[kind] = dict(completed=len(doc["cells"]),
                                states=dict(Counter(row["state"] for row in doc["cells"])))
        elif kind == "self-test":
            counts[kind] = {side: dict(controls=2, clean=row["clean"]["state"],
                                       perturbed=row["perturbed"]["state"])
                            for side, row in _self_test_sides(doc).items()}
        else:
            counts[kind] = dict(lanes=len(doc["lanes"]), cpu_declared=doc["cpu_execution_counts"]["declared"])
        save()
        if kind == "extended":
            # This gate checks the CLI's honest incomplete result;
            # it does not qualify properties lacking references.
            manifest["unqualified_properties"] = [
                dict(lane=r["lane"], fixture=r["fixture"], part=r["part"], state=r["state"])
                for r in doc["cells"] if r["state"] == "OWED"]


#: Run by the installed interpreter: where its mojolearn lives (without
#: importing it) and the installed versions of the split projects.
LOCATE_INSTALLED = """import importlib.metadata as md,importlib.util,json
spec=importlib.util.find_spec('mojolearn')
dists={}
for n in ('mojolearn','mojolearn-core','mojolearn-nvidia','mojolearn-amd'):
    try: dists[n]=md.version(n)
    except md.PackageNotFoundError: dists[n]=None
print(json.dumps(dict(package=list(spec.submodule_search_locations)[0] if spec else None,distributions=dists)))
"""


def qualify_installed(parser, args):
    """--installed-python: the jobs of main() against the package already
    installed for that interpreter (pip resolved it from an index). The
    models manifest and the source commit are read from the installed
    package, where the wheel carried them."""
    if args.multi_gpu_devices:
        parser.error('--installed-python runs the one-GPU smoke')
    if args.expected_source_commit and not re.fullmatch('[0-9a-f]{40}', args.expected_source_commit):
        parser.error('expected-source-commit must be a full lowercase SHA')
    python = str(args.installed_python)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "results.json"
    if receipt.exists():
        parser.error("use a fresh output directory")
    manifest = dict(wheel=None, wheel_sha256=None, status="INCOMPLETE", jobs=[], scope=args.scope,
                    **({"identity_lanes": IDENTITY_RECORDED_ONCE} if args.no_identity_lanes else {}),
                    source_commit=None, release_qualified=False, expanded=None,
                    require_ptx=args.require_ptx,
                    installed_from=dict(python=python, expected_version=args.expected_version))
    save, run = runner(manifest, receipt, output)
    save()
    try:
        with tempfile.TemporaryDirectory(prefix="mojolearn-verifier-installed-") as directory:
            work = Path(directory)
            located = run("locate-installed", [python, "-c", LOCATE_INSTALLED], work, True)
            manifest["installed_from"].update(located)
            wrong = {n: v for n, v in located["distributions"].items() if v is not None and v != args.expected_version}
            installed_names = {n for n, v in located["distributions"].items() if v is not None}
            # The core wheel is the install for a vendor plugin and, alone, the CPU-only install (the CPU
            # checks job installs mojolearn-core by itself); "mojolearn" is required only for the
            # single-wheel installs (the macOS wheel, the Linux meta package).
            core_install = bool(installed_names & {"mojolearn-nvidia", "mojolearn-amd"}) or (
                installed_names & {"mojolearn", "mojolearn-core"} == {"mojolearn-core"})
            required = {"mojolearn-core"} if core_install else {"mojolearn"}
            wrong.update({name: None for name in required - installed_names})
            if wrong:
                raise RuntimeError(f"installed distributions not at {args.expected_version}: {wrong}")
            package = Path(located["package"] or "")
            models = json.loads((package / "verify_reference/models/models.json").read_text())["models"]
            source_commit = (package / "identity_columns/COMMIT").read_text().strip()
            if not re.fullmatch('[0-9a-f]{40}', source_commit):
                raise RuntimeError('the installed package has no valid source commit')
            manifest["source_commit"] = source_commit
            if args.expected_source_commit and source_commit != args.expected_source_commit:
                raise RuntimeError(f'the installed package records source commit {source_commit}, '
                                   f'not {args.expected_source_commit}')
            run("dependencies", [python, "-m", "pip", "check"], work)
            qualify_jobs(run, save, manifest, python, work, output, models, args.scope, None,
                         args.expected_version)
            manifest["status"] = "PASSED" if args.scope == "expanded" else "PASSED_CPU_ONLY"
    except Exception as exc:
        manifest.update(status="FAILED", reason=repr(exc))
    save()
    print(json.dumps(manifest, indent=2))
    return 0 if manifest["status"] in ("PASSED", "PASSED_CPU_ONLY") else 1


def wheel_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_wheel_bytes(record):
    require(wheel_digest(record["wheel"]) == record["wheel_sha256"], f"wheel changed: {record['wheel']}")


def main():
    if not __debug__:
        raise RuntimeError('qualification requires assertions enabled; Python -O is refused')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", default="python3.12")
    parser.add_argument("--wheelhouse", type=Path)
    # THE SPLIT LINUX PACKAGES (bindings/mojolearn/gpu_plugins.py): the positional
    # wheel is the core `mojolearn_core-*`, and each --plugin (mojolearn_nvidia-*.whl,
    # mojolearn_amd-*.whl of the same version) is installed beside it in the
    # same pip command. The receipt names every plugin by name and sha256, so
    # tools/check_light_release.py can tie it to the plugin a release publishes.
    parser.add_argument("--plugin", type=Path, action="append", default=[],
                        help="a split GPU plugin wheel installed with the core (repeatable)")
    parser.add_argument('--scope', choices=('expanded', 'cpu-only'), default='expanded')
    parser.add_argument('--require-ptx', action='store_true',
                        help='refuse unless the installed CUDA sm_80 PTX set actually loads; does not force the route')
    parser.add_argument('--multi-gpu-devices', help='optional two distinct indices, e.g. 0,1')
    parser.add_argument('--expected-source-commit', help='full commit recorded inside the candidate wheel')
    # THE USER'S INSTALL, FROM THE INDEX (tools/index_release_check.py,
    # release_wheel_smoke.sh --from-index): no wheel file; the package pip
    # already resolved from TestPyPI or PyPI into this python's environment
    # is qualified in place, with the same jobs. The receipt names the
    # installed distributions instead of a wheel sha256.
    parser.add_argument('--installed-python', type=Path,
                        help='qualify the mojolearn already installed for this interpreter (no wheel, no install)')
    parser.add_argument('--expected-version', help='with --installed-python: the version that must be installed')
    parser.add_argument('--no-identity-lanes', action='store_true',
                        help='drop the models, extended and self-test jobs: the one identity column record of '
                             'these wheels ran their lanes (release.py --identity-on-wheels)')
    args = parser.parse_args()
    if args.require_ptx and args.scope != 'expanded':
        parser.error('--require-ptx needs expanded GPU scope')
    if args.installed_python:
        if args.wheel or args.plugin or args.wheelhouse:
            parser.error('--installed-python qualifies what is installed: no wheel, --plugin or --wheelhouse')
        if not args.expected_version:
            parser.error('--installed-python needs --expected-version')
        return qualify_installed(parser, args)
    if not args.wheel:
        parser.error('a wheel is required (or --installed-python)')
    devices = None
    if args.multi_gpu_devices:
        try:
            devices = tuple(int(x) for x in args.multi_gpu_devices.split(','))
        except ValueError:
            parser.error('multi-gpu-devices must contain integer indices')
        if len(devices) != 2 or len(set(devices)) != 2 or min(devices) < 0 or args.scope != 'expanded':
            parser.error('two distinct nonnegative device indices require expanded scope')
    if args.expected_source_commit and not re.fullmatch('[0-9a-f]{40}', args.expected_source_commit):
        parser.error('expected-source-commit must be a full lowercase SHA')
    wheel, output = args.wheel.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "results.json"
    if receipt.exists():
        parser.error("use a fresh output directory")
    digest = wheel_digest(wheel)
    with zipfile.ZipFile(wheel) as archive:
        models = json.loads(archive.read("mojolearn/verify_reference/models/models.json"))["models"]
        source_commit = archive.read('mojolearn/identity_columns/COMMIT').decode().strip()
        if not re.fullmatch('[0-9a-f]{40}', source_commit):
            parser.error('wheel has no valid packaged source commit')
        if args.expected_source_commit and source_commit != args.expected_source_commit:
            parser.error('wheel source commit differs from requested expanded candidate')
    plugins = []
    version = wheel.name.split("-")[1]
    for plugin in (p.resolve() for p in args.plugin):
        parts = plugin.name.split("-")
        if not (plugin.is_file() and parts[0] in PLUGIN_DISTRIBUTIONS and len(parts) >= 5 and parts[1] == version):
            parser.error(f"--plugin {plugin.name} is not a mojolearn_nvidia/mojolearn_amd wheel of version {version}")
        plugins.append(dict(wheel=str(plugin), wheel_sha256=wheel_digest(plugin),
                            distribution=PLUGIN_DISTRIBUTIONS[parts[0]]))
    if len({p["distribution"] for p in plugins}) != len(plugins):
        parser.error("one --plugin per distribution")
    manifest = dict(wheel=str(wheel), wheel_sha256=digest, status="INCOMPLETE", jobs=[],
                    **({"identity_lanes": IDENTITY_RECORDED_ONCE} if args.no_identity_lanes else {}),
                    scope=args.scope, source_commit=source_commit, release_qualified=False,
                    expanded=None, require_ptx=args.require_ptx)
    if plugins:
        manifest["plugins"] = plugins
    save, run = runner(manifest, receipt, output)
    save()
    try:
        with tempfile.TemporaryDirectory(prefix="mojolearn-verifier-wheel-") as directory:
            work = Path(directory)
            run("create-venv", [args.python, "-m", "venv", str(work / "venv")], work)
            python = str(work / "venv/bin/python")
            offline = ["--no-index", "--find-links", str(args.wheelhouse.resolve())] if args.wheelhouse else []
            run("install", [python, "-m", "pip", "install", "--no-input", "--only-binary=:all:",
                            *offline, str(wheel), *[p["wheel"] for p in plugins], "numpy>=1.24"], work)
            run("dependencies", [python, "-m", "pip", "check"], work)
            qualify_jobs(run, save, manifest, python, work, output, models, args.scope, devices,
                         wheel.name.split("-")[1])
            check_wheel_bytes(manifest)
            for plugin_record in plugins:
                check_wheel_bytes(plugin_record)
            manifest["status"] = "PASSED" if args.scope == "expanded" else "PASSED_CPU_ONLY"
    except Exception as exc:
        manifest.update(status="FAILED", reason=repr(exc))
    save()
    print(json.dumps(manifest, indent=2))
    return 0 if manifest["status"] in ("PASSED", "PASSED_CPU_ONLY") else 1


if __name__ == "__main__":
    raise SystemExit(main())
