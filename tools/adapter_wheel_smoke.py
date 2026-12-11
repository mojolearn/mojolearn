#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The framework adapters' smoke against an INSTALLED mojolearn wheel. A test controller, never product code.

    python3 tools/adapter_wheel_smoke.py --python VENV/bin/python --out DIR [--device cuda:0|mps]
                                         [--install torch,medimage] [--require torch,medimage] [--torch-index URL]

VENV holds the installed mojolearn wheel (and on Linux its vendor wheel). The
smoke asks that interpreter what is installed, then runs the adapters' own
checkers against the INSTALLED package, never this tree's:

    run-torch        tools/check_native_adapters.py (when torch imports): exported whole models through
                     mojolearn.import_model(path).run_torch on the device, close to eager and bit for bit
                     mojolearn.import_model(path).run's output
    anndata          tools/check_anndata_adapter.py (when anndata imports): the AnnData front-end
                     (mojolearn.adapters.anndata, pure Python glue over the public estimators): every live
                     row writes Scanpy's slots with the bytes of the estimator called directly. Recorded
                     under `frontends`, not `frameworks`: it ships no compiled adapter file.
    mudata           tools/check_mudata_adapter.py (when mudata imports): the MuData front-end
                     (mojolearn.adapters.mudata, over the AnnData front-end): per-modality and joint calls
                     write the slots with the bytes of the AnnData front-end on that modality. Under `frontends`;
                     mudata comes with the same `anndata` extra (--install anndata installs both).
    medimage         tools/check_medimage_adapter.py (when nibabel and pydicom import): the medical image
                     front-end (mojolearn.adapters.medimage, pure Python glue over the readers, UNet and
                     the operations): NIfTI and DICOM read, fit, predict and write back with the source's
                     geometry. Recorded under `frontends`, not `frameworks`: it ships no compiled adapter file.
    max              tools/check_max_adapter.py (when max imports): the MAX format converter
                     (mojolearn.adapters.max, to_array / to_buffer): a host Buffer in with no copy, a fit and predict
                     with the bytes of the same fit on NumPy, the result out as a Buffer over its memory, the device
                     round trip when MAX sees an accelerator, and the refusals. Under `frontends`. MAX is optional
                     (orchestrator, 2026-11-30): never installed, never required; the phase runs where MAX already
                     imports and is SKIPPED by name elsewhere (`skipped` in the report and the summary line).

The registered operator torch.ops.mojolearn.train (torch-training phase) and the MAX operations
mojolearn_train / _resume (max-training phase, the shipped _adapters/ files) were removed on 2026-11-30
(docs/TOMBSTONES.md); run_torch needs no shipped adapter file, only torch.

The adapters are whole-model only (Andrew, 2026-10-24): there is no per-operation
phase, because there is no per-operation surface.

--install first pip-installs what a user gets from `pip install "mojolearn[<extra>]"`
(on Linux the extras live on mojolearn-core): the installed wheel's own extra;
Torch from --torch-index when given (the ROCm build on AMD, the CPU build on the
CPU route: tools/adapter_gate.py TORCH_INDEX). A framework that does not import is
recorded as absent, which is not a pass.
--require makes an absent framework a failure.

Writes DIR/adapter-smoke.json:
    status   PASSED        every phase that ran passed and at least one ran
             NO_FRAMEWORK  no framework the adapters serve is installed (nothing ran)
             FAILED        a phase failed, an install failed, or --require unmet
Exit 0 for PASSED and NO_FRAMEWORK, 1 for FAILED. Phases run serially, each
bounded in its own process group; logs and exit codes stay in DIR.
"""
import argparse
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
SCHEMA = "mojolearn.adapter-wheel-smoke.v1"
#: the bound of a compile/training phase (--seconds)
PHASE_SECONDS = 900
#: the bound of an install-<framework> phase (--install-seconds): the torch install is a download of about 3 GB of
#: wheels, and at 900 s it was killed on a pod whose PyPI route ran at 160 kB/s (0.8.66 run i, 2026-11-08). Slow is
#: not broken; the compile and training phases keep PHASE_SECONDS.
INSTALL_SECONDS = 2400

PROBE = r'''
import importlib.metadata as md, importlib.util as iu, json
out = {}
def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None
for dist in ("mojolearn", "mojolearn-core", "mojolearn-nvidia", "mojolearn-amd", "torch", "numpy", "anndata",
             "mudata", "nibabel", "pydicom", "max"):
    out[dist] = version(dist)
out["torch_importable"] = iu.find_spec("torch") is not None
out["max_importable"] = iu.find_spec("max") is not None and iu.find_spec("max.driver") is not None
out["anndata_importable"] = iu.find_spec("anndata") is not None
out["mudata_importable"] = iu.find_spec("mudata") is not None
out["medimage_importable"] = iu.find_spec("nibabel") is not None and iu.find_spec("pydicom") is not None
# The extras a user installs (`pip install "mojolearn[torch]"`; on Linux they live on mojolearn-core):
# each extra's Requires-Dist lines without their markers, from the installed distribution's metadata.
try:
    try:
        from packaging.requirements import Requirement
    except ImportError:
        from pip._vendor.packaging.requirements import Requirement
    for dist in ("mojolearn-core", "mojolearn"):
        try:
            provided = md.metadata(dist).get_all("Provides-Extra") or []
        except md.PackageNotFoundError:
            continue
        if not provided:
            continue
        extras = {}
        for extra in provided:
            picked = []
            for line in md.requires(dist) or []:
                r = Requirement(line)
                if r.marker is not None and r.marker.evaluate({"extra": extra}) and not r.marker.evaluate({"extra": ""}):
                    r.marker = None
                    picked.append(str(r))
            extras[extra] = picked
        out["extras"], out["extras_distribution"] = extras, dist
        break
except Exception as exc:
    out["extras_error"] = "%s: %s" % (type(exc).__name__, exc)
print(json.dumps(out))
'''

def run(name, argv, out, seconds, env=None):
    """One bounded phase in its own process group; {'exit', 'seconds', 'log', 'timed_out'}."""
    log = out / f"{name}.log"
    started = time.monotonic()
    with open(log, "w") as f:
        f.write("argv: " + json.dumps([str(a) for a in argv]) + "\n")
        f.flush()
        proc = subprocess.Popen([str(a) for a in argv], stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
        timed_out = False
        try:
            deadline = float(os.environ.get("MOJOLEARN_GATE_DEADLINE", "inf"))
            code = proc.wait(timeout=max(0, min(seconds, deadline - time.time())))
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=0 if os.environ.get("MOJOLEARN_GATE_DEADLINE") else 20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            code = 124
    (out / f"{name}.exit").write_text(f"{code}\n")
    return dict(exit=code, seconds=round(time.monotonic() - started, 1), log=log.name, timed_out=timed_out)


def probe(python, out):
    r = run("probe", [python, "-c", PROBE], out, 120)
    text = (out / "probe.log").read_text().splitlines()
    try:
        return json.loads(text[-1]) if r["exit"] == 0 else {"probe_error": text[-5:]}
    except (ValueError, IndexError):
        return {"probe_error": text[-5:]}


def _requirement_key(text):
    """(name, specifier set) of a requirement string, enough to compare a manifest pin with an extra's line."""
    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(.*)", text.split(";", 1)[0])
    name, spec = (m.group(1), m.group(2)) if m else (text, "")
    return re.sub(r"[-_.]+", "-", name).lower(), frozenset(p.replace(" ", "") for p in spec.split(",") if p.strip())


#: the medical image checker's oracles (tools/check_medimage_adapter.py writes and re-reads its files with them): test
#: packages, at the floors the old `[medimage]` extra had (bindings/pyproject.toml at e8b04101e1^)
MEDIMAGE_ORACLES = ["nibabel>=5.3", "pydicom>=3.0"]
#: torch.onnx.export's packages (lane onnx-port, 2026-12-10: no longer in the torch extra; the core reads and writes
#: .onnx itself), installed as test packages for the check that exports PyTorch modules (check_native_adapters.py)
TORCH_EXPORT_TOOLS = ["onnx>=1.18", "onnxscript>=0.5"]


def install_commands(python, wanted, extras, test_deps=None, torch_index=None):
    """The pip commands that install what `pip install "mojolearn[<extra>]"` installs: the installed wheel's
    own extra (EXTRAS, the probe's `extras`), plus TEST_DEPS[extra] (test-only packages such as torchvision) in
    the same resolve. Torch comes from TORCH_INDEX when given (PyTorch's ROCm index on AMD, as the install guide
    says; the CPU build on the CPU route), everything else from PyPI. Raises ValueError when the wheel declares no
    such extra. (The check against the shipped adapters.json pin went with the MAX operations, 2026-11-30.)"""
    test_deps = test_deps or {}
    cmds = {}
    for w in ("torch", "anndata", "medimage"):
        if w not in wanted:
            continue
        # medimage is no extra any more (lane lost-mechanisms, 2026-12-09: NIfTI and DICOM are the core's own readers,
        # formats/formats_*.mojo): its checker's independent oracles, nibabel and pydicom, are installed as test
        # packages (MEDIMAGE_ORACLES), never through the product's metadata
        listed = list((extras or {}).get(w) or (MEDIMAGE_ORACLES if w == "medimage" else []))
        if not listed:
            raise ValueError(f"the installed wheel declares no [{w}] extra; a user cannot install {w} through it")
        # lane onnx-port (2026-12-10): the torch extra is torch alone; the run-torch check exports its modules with
        # torch's own exporter (the caller's step), so its packages come in as test packages (TORCH_EXPORT_TOOLS)
        tools = TORCH_EXPORT_TOOLS if w == "torch" else []
        cmd = [python, "-m", "pip", "install", "--disable-pip-version-check", *listed, *tools, *test_deps.get(w, ())]
        if w == "torch" and torch_index and "pypi.org" not in torch_index:
            # the backend's own index (PyTorch's ROCm wheels) and ONLY that index for torch itself, first: with PyPI
            # beside it pip took PyPI's newer CUDA build on the AMD box (torch 2.15.0, 2026-12-01) and the adapter
            # check found no GPU. The second command then adds the other requirements from PyPI and keeps that torch.
            torch_only = [r for r in listed if r.replace(" ", "").split(">")[0].split("=")[0].split("<")[0] == "torch"]
            cmds["install-torch-backend"] = [python, "-m", "pip", "install", "--disable-pip-version-check",
                                             *torch_only, "--index-url", torch_index]
        cmds["install-" + w] = cmd
    return cmds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", required=True, help="the interpreter of the venv holding the installed wheel")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--device", default="mps" if sys.platform == "darwin" else "cuda:0")
    ap.add_argument("--install", default="",
                    help="comma list of torch,anndata,medimage to pip-install first (anndata installs mudata "
                         "too; MAX is never installed: its phase runs only where MAX already imports)")
    ap.add_argument("--require", default="",
                    help="comma list of torch,anndata,mudata,medimage that must be present and run "
                         "(max is never required)")
    ap.add_argument("--seconds", type=int, default=PHASE_SECONDS, help="bound per compile/training phase")
    ap.add_argument("--install-seconds", type=int, default=INSTALL_SECONDS, help="bound per install phase")
    ap.add_argument("--torch-index", default=None,
                    help="the index torch installs from (PyTorch's ROCm index on AMD, the CPU index on the CPU route); default PyPI")
    a = ap.parse_args(argv)
    words = lambda s: [w for w in s.split(",") if w]  # glue: parse the comma lists
    install, require = words(a.install), words(a.require)
    for w in install:
        if w not in ("torch", "anndata", "medimage"):
            ap.error(f"unknown framework {w!r}")
    for w in require:
        if w not in ("torch", "anndata", "mudata", "medimage"):
            ap.error(f"unknown framework {w!r}")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = dict(schema=SCHEMA, python=a.python, device=a.device, phases={}, problems=[], frameworks={},
                  frontends={}, skipped={})
    facts = probe(a.python, out)
    report["installed"] = facts
    if facts.get("probe_error"):
        report["problems"].append("the installed wheel could not be probed: " + str(facts["probe_error"]))
    else:
        try:
            cmds = install_commands(a.python, install, facts.get("extras"), torch_index=a.torch_index)
        except ValueError as exc:
            cmds = {}
            report["problems"].append("install: %s%s" % (exc, (" (%s)" % facts["extras_error"]) if facts.get("extras_error") else ""))
        for name, cmd in cmds.items():
            report["phases"][name] = run(name, cmd, out, a.install_seconds)
            if report["phases"][name]["exit"] != 0:
                report["problems"].append(f"{name} failed (exit {report['phases'][name]['exit']})")
        if install:
            facts = probe(a.python, out)
            report["installed_after_install"] = facts
        env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0")
        if facts.get("torch_importable"):
            r = run("run-torch", [a.python, HERE / "check_native_adapters.py", "--device", a.device,
                                  "--out", out / "run-torch"], out, a.seconds, env)
            report["phases"]["run-torch"] = r
            report["frameworks"]["torch"] = "ran" if r["exit"] == 0 else "failed"
            if r["exit"] != 0:
                report["problems"].append(f"run-torch check failed (exit {r['exit']}, {r['log']})")
        else:
            report["frameworks"]["torch"] = "absent"
        if not facts.get("anndata_importable"):
            report["frontends"]["anndata"] = "absent"
        else:
            r = run("anndata", [a.python, HERE / "check_anndata_adapter.py", "--out", out / "anndata"], out, a.seconds)
            report["phases"]["anndata"] = r
            report["frontends"]["anndata"] = "ran" if r["exit"] == 0 else "failed"
            if r["exit"] != 0:
                report["problems"].append(f"AnnData front-end check failed (exit {r['exit']}, {r['log']})")
        if not facts.get("mudata_importable"):
            report["frontends"]["mudata"] = "absent"
        else:
            r = run("mudata", [a.python, HERE / "check_mudata_adapter.py", "--out", out / "mudata"], out, a.seconds)
            report["phases"]["mudata"] = r
            report["frontends"]["mudata"] = "ran" if r["exit"] == 0 else "failed"
            if r["exit"] != 0:
                report["problems"].append(f"MuData front-end check failed (exit {r['exit']}, {r['log']})")
        if not facts.get("medimage_importable"):
            report["frontends"]["medimage"] = "absent"
        else:
            r = run("medimage", [a.python, HERE / "check_medimage_adapter.py", "--out", out / "medimage"], out,
                    a.seconds)
            report["phases"]["medimage"] = r
            report["frontends"]["medimage"] = "ran" if r["exit"] == 0 else "failed"
            if r["exit"] != 0:
                report["problems"].append(f"medical image front-end check failed (exit {r['exit']}, {r['log']})")
        if not facts.get("max_importable"):
            # visible by name: the MAX converter's phase did not run because MAX is not in this venv (not a pass)
            report["frontends"]["max"] = "absent"
            report["skipped"]["max"] = ("SKIPPED: MAX is not importable in this venv (MAX is optional: never installed "
                                        "or required here)")
        else:
            r = run("max", [a.python, HERE / "check_max_adapter.py", "--out", out / "max"], out, a.seconds)
            report["phases"]["max"] = r
            report["frontends"]["max"] = "ran" if r["exit"] == 0 else "failed"
            if r["exit"] != 0:
                report["problems"].append(f"MAX converter check failed (exit {r['exit']}, {r['log']})")
        for w in require:
            state = report["frontends" if w in ("anndata", "mudata", "medimage") else "frameworks"].get(w)
            if state != "ran":
                report["problems"].append(f"--require {w}: {state}")
    ran = [w for w, state in {**report["frameworks"], **report["frontends"]}.items() if state == "ran"]
    report["status"] = "FAILED" if report["problems"] else "PASSED" if ran else "NO_FRAMEWORK"
    (out / "adapter-smoke.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    print(f"adapter smoke: {report['status']} frameworks={report['frameworks']} frontends={report['frontends']} "
          f"phases={ {n: p['exit'] for n, p in report['phases'].items()} }"
          + "".join(f" {n}: {why}" for n, why in report["skipped"].items())
          + ("" if not report["problems"] else " problems: " + "; ".join(report["problems"])))
    return 1 if report["status"] == "FAILED" else 0


if __name__ == "__main__":
    sys.exit(main())
