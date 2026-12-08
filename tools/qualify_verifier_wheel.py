#!/usr/bin/env python3
"""Qualify the installed verifier CLI on one exact wheel, outside the checkout.

THE CORE VERIFY (lane verify-in-core round 3, sub-lane S3; Andrew 2026-12-08: "MOVE EVERYTHING TO CORE AND RUN INSIDE
CORE ... DO NOT USE OLD PYTHON ONLY CODE"). The installed package is the generated Python adapter over the core's C
library (tools/ops/capi_wheel.py); `python -m mojolearn verify` hands the core the request and prints its answer
(python_capi/mojolearn_capi/__main__.py; core/verify_documents.mojo). The jobs here run that CLI and admit what the core
really prints:

  coverage      `verify --coverage`: the adapter's `_coverage`, one line per row of the core's coverage listing
                (core/core_verify.mojo verify_coverage_report: `digest D  fixture F  kind K  lane L  lanes N  name X
                reference R  unlisted U  why W`, keys sorted) and the last line `coverage: N rows`; exit 0
  verify-quick  `verify --quick --json`: THE EVIDENCE DOCUMENT (format mojolearn.core-verify-evidence.v1: provenance,
                contract, selection, one cell per lane {lane, kind, outcome, digest, expected, text, ns}, counts,
                verdict, exit); the outcome words MATCHED DIFFERS OWED REFUSED NOT_ON_COLUMN UNSTABLE; the exit codes
                0 VERIFIED, 1 MISMATCH, 2 usage, 3 refused (a fast library), 4 CANNOT RUN, 5 NO REFERENCE. Exit 0, or
                5 when every lane that did not match is OWED with its digest (no reference recorded yet: this gate
                checks the CLI's honest answer and records the OWED lanes as unqualified)
  self-test     `verify --tamper-test --json`: the core's tamper test (format
                mojolearn.core-verify-evidence.v1-tamper-test: provenance, lanes [{lane, untouched, tampered, digest,
                tampered_digest, caught}], passed); exit 0 only when every lane's untouched run MATCHED (or is OWED with
                its digest) and its tampered run DIFFERS
The old package's verify reports (cells per lane/fixture/part/side, IDENTICAL / DIVERGENT states, the models manifest
mojolearn/verify_reference/models/models.json, the `sides` of a v2 self-test) are gone with that package (at
838ad63a2e); nothing here reads them.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import zipfile

COMMAND_TIMEOUT_SECONDS = 180  # Keep this standalone shipped runner dependency-free.


#: wheel-name prefix -> distribution of the split Linux GPU wheels (tools/ops/capi_wheel.py PROJECTS; spelled here
#: because this driver ships alone to the box, stdlib only, with no checkout beside it).
PLUGIN_DISTRIBUTIONS = {name.replace("-", "_"): name for name in (
    "mojolearn-nvidia", "mojolearn-amd")}  # the NVIDIA wheel carries its PTX set (2026-11-05)

#: the core verify's words (core/verify_documents.mojo, core/verify_types.mojo VERIFY_OUTCOME_WORDS)
EVIDENCE_FORMAT = "mojolearn.core-verify-evidence.v1"
TAMPER_FORMAT = EVIDENCE_FORMAT + "-tamper-test"
OUTCOMES = ("MATCHED", "DIFFERS", "OWED", "REFUSED", "NOT_ON_COLUMN", "UNSTABLE")
COUNT_KEYS = {"MATCHED": "matched", "DIFFERS": "differs", "OWED": "owed", "REFUSED": "refused",
              "NOT_ON_COLUMN": "not_on_column", "UNSTABLE": "unstable"}
EXIT_VERIFIED, EXIT_MISMATCH, EXIT_CANNOT_RUN, EXIT_NO_REFERENCE = 0, 1, 4, 5
#: the identical PTX column's library (tools/ops/capi_build.sh: mojolearn_core_<target>_<mode>)
PTX_LIBRARY = "mojolearn_core_sm_80_identical"
LIBRARY_RE = re.compile(r"^mojolearn_core(?:_(metal|sm_[0-9]+|gfx[0-9]+)_(identical|fast))?$")


def require(condition, reason):
    """Evidence checks also apply when called by an optimized interpreter."""
    if not condition:
        raise AssertionError(reason)


def verdict_of(counts):
    """core/verify_documents.mojo `verdict_of`: (verdict, exit) of a run's counts."""
    if counts["differs"] + counts["unstable"] > 0:
        return "MISMATCH", EXIT_MISMATCH
    if counts["refused"] > 0:
        return "CANNOT RUN", EXIT_CANNOT_RUN
    if counts["owed"] > 0:
        return "NO REFERENCE", EXIT_NO_REFERENCE
    return "VERIFIED", EXIT_VERIFIED


def parse_coverage(text):
    """The `verify --coverage` printout (the adapter's `_coverage`): {"rows": [{key: word}], "count": N}. A row's keys
    are sorted and `why` (free text) is last, so each `key value` pair is split on the two-space separator."""
    lines = [line for line in text.splitlines() if line.strip()]
    require(lines, "verify --coverage printed nothing")
    last = re.fullmatch(r"coverage: ([0-9]+) rows", lines[-1].strip())
    require(last, "verify --coverage did not end with `coverage: N rows`")
    rows = []
    for line in lines[:-1]:
        row = {}
        for part in line.split("  "):
            key, _, value = part.partition(" ")
            row[key] = value
        rows.append(row)
    return {"rows": rows, "count": int(last[1])}


def admit(kind, doc):
    if kind == "coverage":
        require(doc["count"] > 0 and len(doc["rows"]) == doc["count"], "coverage rows disagree with its count")
        require(all({"name", "lane", "reference"} <= set(row) for row in doc["rows"]), "a coverage row lacks its words")
        require(any(row["lane"] == "1" for row in doc["rows"]), "no estimator or function has a verify lane")
        return
    require(doc.get("provenance", {}).get("numeric_mode") == "identical", "the verify ran on a non-identical library")
    if kind == "self-test":
        require(doc.get("format") == TAMPER_FORMAT, "unexpected tamper-test format")
        require(doc["passed"] is True, "tamper test failed")
        require(doc["lanes"], "the tamper test ran no lane")
        for row in doc["lanes"]:
            require(row["untouched"] in ("MATCHED", "OWED") and row["digest"], (row["lane"], "untouched", row))
            require(row["tampered"] == "DIFFERS" and row["tampered_digest"] != row["digest"],
                    (row["lane"], "tampered", row))
            require(row["caught"] is True, (row["lane"], "not caught"))
        return
    require(kind == "verify-quick", kind)
    require(doc.get("format") == EVIDENCE_FORMAT, "unexpected evidence format")
    require(doc["selection"]["quick"] is True, "expected a --quick run")
    cells = doc["cells"]
    require(cells, "the verify ran no lane")
    require(len({c["lane"] for c in cells}) == len(cells), "duplicate lane")
    tally = Counter(c["outcome"] for c in cells)
    require(set(tally) <= set(OUTCOMES), ("unknown outcome", sorted(set(tally) - set(OUTCOMES))))
    counts = {COUNT_KEYS[w]: tally.get(w, 0) for w in OUTCOMES}
    require(counts == {k: doc["counts"][k] for k in counts}, "counts disagree with the cells")
    require((doc["verdict"], doc["exit"]) == verdict_of(counts), "verdict disagrees with the cells")
    require(doc["exit"] in (EXIT_VERIFIED, EXIT_NO_REFERENCE), ("verification failed", doc["verdict"]))
    for c in cells:
        if c["outcome"] in ("MATCHED", "OWED"):
            require(c["digest"], (c["lane"], "no digest"))
        if c["outcome"] == "MATCHED":
            require(c["digest"] == c["expected"], (c["lane"], "MATCHED with another reference"))


EXPANDED_API_GUARD = """import json,mojolearn
names=list(mojolearn.estimator_names())
if not names:
    raise RuntimeError('the loaded core library describes no estimator')
print(json.dumps(dict(library=mojolearn._runtime.LIBRARY_NAME,column=mojolearn.column(),estimators=len(names)),
                 default=str))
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
    # the core's verify-causal-lm (core/verify_lm_capture.mojo): --formats is one comma list, the comparison
    # --compare-left / --compare-right; exit 0 when CAPTURED_UNQUALIFIED / NUMERICAL_MATCH_UNQUALIFIED
    for device in (('cpu', 'gpu') if full else ('cpu',)):
        run('loaded-lm-' + device, [python, '-m', 'mojolearn', 'verify-causal-lm',
            '--device', device, '--formats', 'float32,bfloat16,int8',
            '--output', str(output / ('loaded-lm-' + device + '-capture.json'))], work)
    if full:
        run('loaded-lm-cpu-gpu-compare', [python, '-m', 'mojolearn', 'verify-causal-lm',
            '--compare-left', str(output / 'loaded-lm-cpu-capture.json'),
            '--compare-right', str(output / 'loaded-lm-gpu-capture.json')], work)
    if devices:
        # The two-GPU checks ran tools/multi_gpu/verify_distributed.py, tools/multi_gpu/verify_parallel_cv.py and
        # `python -m mojolearn._verify_causal_lm --layer-devices`, all deleted with the old Python verify (at
        # 838ad63a2e). Refused rather than reported as checked.
        raise RuntimeError('multi-GPU qualification ran the old Python verify\'s multi-GPU tools (deleted); '
                           'it is not available')
    return report


#: the installed adapter: where it lives, its version, and the core library it loaded (mojolearn.column(): device,
#: vendor, numeric_mode, library; tools/ops/capi_wheel.py IMPORT_PROBE)
INSTALLED_GUARD = """import json,pathlib,re,sys,mojolearn
p=pathlib.Path(mojolearn.__file__).resolve()
prefix=pathlib.Path(sys.prefix).resolve()
if not p.is_relative_to(prefix) or 'site-packages' not in p.relative_to(prefix).parts:
    raise RuntimeError(f"qualification requires an installed package in this interpreter's site-packages: {p}")
if mojolearn.__version__ != sys.argv[1]:
    raise RuntimeError(f"installed Mojolearn version {mojolearn.__version__} differs from {sys.argv[1]}")
column=mojolearn.column()
library=mojolearn._runtime.LIBRARY_NAME
m=re.fullmatch(sys.argv[2],library)
print(json.dumps(dict(package=str(p),version=mojolearn.__version__,library=library,column=column,
                      vendor=column.get('vendor'),numeric_mode=column.get('numeric_mode'),
                      gpu_arch=m.group(1) if m and m.group(1) not in (None,'metal') else None),default=str))
"""


def admit_ptx_selection(installed, source_commit=None):
    """Require the identical PTX column: the adapter loaded the sm_80 identical library (the PTX set the NVIDIA wheel
    carries for every NVIDIA GPU). `source_commit` is kept for the callers' signature: the C library's wheels record
    no source commit, so the library's name and the wheel's bytes are the evidence."""
    if installed.get('vendor') != 'cuda' or installed.get('gpu_arch') != 'sm_80':
        raise AssertionError('PTX qualification requires the CUDA sm_80 set')
    if installed.get('library') != PTX_LIBRARY or installed.get('numeric_mode') != 'identical':
        raise AssertionError('identical PTX execution is required (loaded %s)' % installed.get('library'))
    return dict(library=installed['library'], arch='sm_80', numeric_mode='identical')


def ptx_smoke_device(installed, source_commit=None):
    """The architecture a PTX smoke proved (sm_80, the PTX column's), or None."""
    try:
        admit_ptx_selection(installed, source_commit)
    except AssertionError:
        return None
    return installed['gpu_arch']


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
        # The document starts at its first line opening with "{" (the core prints `--json` documents on one line).
        # Native library notices printed to stdout before it are kept beside the job's output, never parsed as or
        # dropped from the evidence.
        lines = text.splitlines(keepends=True)
        start = next((i for i, line in enumerate(lines) if line.lstrip().startswith("{")), 0)
        if start:
            (output / (name + ".stdout-noise.log")).write_text("".join(lines[:start]))
        return json.loads("".join(lines[start:]))

    return save, run


#: --no-identity-lanes: the jobs that execute identity lanes, dropped when the one column record ran them
IDENTITY_LANE_JOBS = ("verify-quick", "self-test")
IDENTITY_RECORDED_ONCE = "recorded-once"
#: the verify jobs: (flags after `verify`, whether stdout is a JSON document, the exits the job may end with)
VERIFY_JOBS = {
    "coverage": (["--coverage"], False, (0,)),
    "verify-quick": (["--quick", "--json"], True, (EXIT_VERIFIED, EXIT_NO_REFERENCE)),
    "self-test": (["--tamper-test", "--json"], True, (0,)),   # the job key is the release receipts'
}


def qualify_jobs(run, save, manifest, python, work, output, scope, devices, version):
    """The smoke's jobs against an installed package: the same for a wheel
    installed here and for a package pip resolved from an index."""
    manifest["installed"] = run("installed", [python, "-c", INSTALLED_GUARD, version, LIBRARY_RE.pattern], work, True)
    if manifest.get('require_ptx'):
        manifest["ptx_selection"] = admit_ptx_selection(manifest["installed"], manifest["source_commit"])
    save()
    # Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a reason to rerun (each lane once).
    commands = dict(VERIFY_JOBS)
    if manifest.get("identity_lanes") == IDENTITY_RECORDED_ONCE:
        # ONE EXECUTION OF THE IDENTITY LANES PER DEVICE CLASS (Andrew 2026-11-05): the core verify's column record of
        # these exact installed wheels ran every lane; the quick run and the tamper test would re-run some of them
        commands = {name: job for name, job in commands.items() if name not in IDENTITY_LANE_JOBS}
    if scope == 'cpu-only':
        commands = {name: job for name, job in commands.items() if name in ('coverage', 'verify-quick')}
    manifest['expanded'] = expanded_checks(run, python, work, output,
        vendor=manifest['installed']['vendor'], scope=scope, devices=devices)
    save()
    counts = manifest.setdefault("coverage_counts", {})
    for kind, (flags, is_json, exits) in commands.items():
        doc = run(kind, [python, "-m", "mojolearn", "verify", *flags], work, is_json, exits)
        if not is_json:
            doc = parse_coverage((output / (kind + ".log")).read_text())
        admit(kind, doc)
        if kind == "coverage":
            counts[kind] = dict(rows=doc["count"], with_lane=sum(r["lane"] == "1" for r in doc["rows"]),
                                with_reference=sum(r["reference"] == "1" for r in doc["rows"]))
        elif kind == "verify-quick":
            counts[kind] = dict(lanes=len(doc["cells"]), verdict=doc["verdict"], exit=doc["exit"],
                                outcomes=dict(Counter(c["outcome"] for c in doc["cells"])))
            # This gate checks the CLI's honest answer; it does not qualify lanes lacking references.
            manifest["unqualified_lanes"] = [c["lane"] for c in doc["cells"] if c["outcome"] == "OWED"]
        else:
            counts[kind] = dict(lanes=len(doc["lanes"]), caught=sum(r["caught"] is True for r in doc["lanes"]))
        save()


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
    installed for that interpreter (pip resolved it from an index)."""
    if args.multi_gpu_devices:
        parser.error('--installed-python runs the one-GPU smoke')
    if args.expected_source_commit:
        parser.error('--expected-source-commit: the C library\'s wheels record no source commit')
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
            run("dependencies", [python, "-m", "pip", "check"], work)
            qualify_jobs(run, save, manifest, python, work, output, args.scope, None, args.expected_version)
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
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("wheel", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", default="python3.12")
    parser.add_argument("--wheelhouse", type=Path)
    # THE SPLIT LINUX PACKAGES (tools/ops/capi_wheel.py PROJECTS): the positional wheel is the core
    # `mojolearn_core-*`, and each --plugin (mojolearn_nvidia-*.whl, mojolearn_amd-*.whl of the same version) is
    # installed beside it in the same pip command. The receipt names every plugin by name and sha256.
    parser.add_argument("--plugin", type=Path, action="append", default=[],
                        help="a split GPU plugin wheel installed with the core (repeatable)")
    parser.add_argument('--scope', choices=('expanded', 'cpu-only'), default='expanded')
    parser.add_argument('--require-ptx', action='store_true',
                        help='refuse unless the identical sm_80 (PTX) library is the one loaded; does not force it')
    parser.add_argument('--multi-gpu-devices', help='optional two distinct indices, e.g. 0,1')
    parser.add_argument('--expected-source-commit',
                        help='refused: the C library\'s wheels record no source commit (kept so a caller is told)')
    # THE USER'S INSTALL, FROM THE INDEX: no wheel file; the package pip already resolved from TestPyPI or PyPI into
    # this python's environment is qualified in place, with the same jobs. The receipt names the installed
    # distributions instead of a wheel sha256.
    parser.add_argument('--installed-python', type=Path,
                        help='qualify the mojolearn already installed for this interpreter (no wheel, no install)')
    parser.add_argument('--expected-version', help='with --installed-python: the version that must be installed')
    parser.add_argument('--no-identity-lanes', action='store_true',
                        help='drop the verify-quick and self-test jobs: the core verify\'s column record of these '
                             'wheels ran their lanes')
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
    if args.expected_source_commit:
        parser.error('--expected-source-commit: the C library\'s wheels record no source commit')
    devices = None
    if args.multi_gpu_devices:
        try:
            devices = tuple(int(x) for x in args.multi_gpu_devices.split(','))
        except ValueError:
            parser.error('multi-gpu-devices must contain integer indices')
        if len(devices) != 2 or len(set(devices)) != 2 or min(devices) < 0 or args.scope != 'expanded':
            parser.error('two distinct nonnegative device indices require expanded scope')
    wheel, output = args.wheel.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "results.json"
    if receipt.exists():
        parser.error("use a fresh output directory")
    digest = wheel_digest(wheel)
    with zipfile.ZipFile(wheel) as archive:
        # the C library's wheel: the adapter and its core library (tools/ops/capi_wheel.py pack: mojolearn/lib/)
        names = archive.namelist()
        if "mojolearn/__main__.py" not in names or not any(n.startswith("mojolearn/lib/libmojolearn_core") for n in names):
            parser.error(f"{wheel.name} is not a wheel of the C library's adapter (no mojolearn/__main__.py and "
                         "mojolearn/lib/libmojolearn_core*)")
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
                    scope=args.scope, source_commit=None, release_qualified=False,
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
            qualify_jobs(run, save, manifest, python, work, output, args.scope, devices, version)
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
