# SPDX-License-Identifier: Apache-2.0
"""The release gate's framework-adapter smoke against the INSTALLED wheel (test tooling, never product code).

AGENTS.md "Framework adapters are the same API in another format" (Andrew, 2026-10-24): run_torch and the
MAX adapter are qualified by loading and running the shipped `_adapters/` files from the installed wheel on each
vendor, and that smoke is part of the release gate. This module is the one place the gate runners take it from:
tools/gate_smoke_box.py (gate-nvidia, gate-amd, ON the held box) and tools/release.py gate-apple (the Mac).

    venv     a FRESH venv (never the gate's measurement venv: its torch is the opponents' pinned build) holding
             the gate's mojolearn wheels
    smoke    tools/adapter_wheel_smoke.py --install torch,max,anndata,medimage --require torch,max,anndata,mudata,medimage
             --device <vendor's device>:
             what `pip install "mojolearn[torch]"` / `[max]` installs (the installed wheel's own extras, on Linux
             mojolearn-core's: torch with onnx and onnxscript, max; MAX holding the pin the shipped adapters.json
             names; Torch from the PyTorch ROCm 7.2 index on HIP), then the two whole-model phases run-torch
             (exported models through import_model(...).run_torch, bit for bit mojolearn.import_model's output)
             and max-training (MAX mojolearn_train/_resume, bit for bit mojolearn.Sequential's fit) on that device, and the front-ends' phases anndata, mudata and medimage
             (FRONTENDS_INSTALL, FRONTENDS_REQUIRE: their extras installed, each phase required). No per-operation phase: the per-op surfaces were removed
             on 2026-10-24 (AGENTS.md "Framework adapters are the same API in another format").
    judge    ONLY a PASSED receipt with every phase of PHASES exit 0 passes. NO_FRAMEWORK is a FAILURE here (the
             frameworks must install and every phase must run), as is FAILED or a missing receipt.

MOJOLEARN_RELEASE_ADAPTERS=0 turns it off, the same switch that drops the adapters from the legs and the pack.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAMEWORKS = "torch,max"
PHASES = ("run-torch", "max-training")
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1: the torch-training
# phase went with it and torch-compile (which only ever ran import_model(...).run_torch) is named run-torch; a
# receipt from before then names the old phases and is judged on them (LEGACY_PHASES). Code recoverable at
# 1c4c1c3b4b. Restore: ~/mojolearn-evidence/experiments-removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md).
LEGACY_PHASES = ("torch-compile", "torch-training", "max-training")
#: THE FRONT-ENDS (lane adapter-smoke-1, 2026-11-30): the AnnData, MuData and medical image front-ends ship in every
#: wheel and are qualified like the framework adapters, from the installed wheel on each vendor with their extras
#: (`[anndata]` installs anndata and mudata, `[medimage]` nibabel and pydicom). The smoke installs and requires them
#: beside the frameworks, so a front-end that does not install or whose check fails makes the receipt FAILED (the
#: judge passes only PASSED). PHASES, the receipt's recorded phase set, holds the frameworks' phases only: the
#: front-ends' phases are in the receipt's own `phases` and `frontends`.
FRONTENDS_INSTALL = "anndata,medimage"
FRONTENDS_REQUIRE = "anndata,mudata,medimage"
#: the device string each vendor's framework build uses (torch-ROCm keeps the cuda device type)
DEVICE = {"nvidia": "cuda:0", "amd": "cuda:0", "apple": "mps",
          # the CPU route (release.py --identity-on-wheels): the CPU-only install refuses the framework adapters
          # by design (they run on a GPU; the CPU is for verification digests, CPU-only installs and inference),
          # so the CPU checks job records that refusal as its expected outcome (cpu_refusal below)
          "cpu": "cpu"}
RECEIPT = "adapter-smoke.json"
#: the index torch installs from per vendor (tools/adapter_wheel_smoke.py --torch-index): the ROCm build on AMD, as the
#: install guide says; PyPI elsewhere. It came from the Torch registration's adapters.json until that was removed.
TORCH_INDEX = {"amd": "https://download.pytorch.org/whl/rocm7.2"}
#: the smoke's bounds the gate passes (tools/adapter_wheel_smoke.py): each install-<framework> phase 2400 s (the
#: torch download was killed at 900 s on a pod whose PyPI route ran at 160 kB/s, 0.8.66 run i, 2026-11-08), each
#: run-torch/training phase 900 s
INSTALL_SECONDS = 2400
PHASE_SECONDS = 900


def enabled(environ=None):
    """False when MOJOLEARN_RELEASE_ADAPTERS=0 (no adapters released: legs, pack and gate alike)."""
    return (os.environ if environ is None else environ).get("MOJOLEARN_RELEASE_ADAPTERS", "1") != "0"


def venv_python(venv):
    return str(Path(venv) / "bin" / "python")


#: the file beside the adapters unit that hands the torch entries their environment: {"python", "env"} where env
#: holds only the variables that differ from the gate process's own (never a copy of the whole environment: the
#: job's environment carries credentials, and this file is fetched home with the unit's results)
TORCH_ENV = "torch-env.json"


#: what tools/adapter_wheel_smoke.py adds to its own environment for every framework phase
SMOKE_PHASE_ENV = {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}


def framework_env(vendor, venv, base=None):
    """The environment a process that imports torch from VENV runs with (BASE, default os.environ, is copied, never
    changed). On AMD, LD_LIBRARY_PATH is set to torch/lib FIRST, then the venv's */lib64 and exactly ONE ROCm lib
    dir (2026-10-26, amd-torch-interop): whichever of torch and mojolearn is imported first, the MAX runtime's
    bare-name dlopen then reaches torch's HIP/HSA copies instead of mapping second ones (python/mojolearn/
    _rocm_runtime.py; two HSA runtimes in one process fail with "Failed to initialize HSA runtime"). torch/lib
    exists only once torch is installed, so a caller that hands the environment on computes it after the
    install. Other vendors: BASE unchanged."""
    env = dict(os.environ if base is None else base)
    if vendor == "amd":
        site = str(Path(venv) / "lib" / "python*" / "site-packages")
        env["LD_LIBRARY_PATH"] = ":".join(
            sorted(glob.glob(site + "/torch/lib")) + sorted(glob.glob(site + "/*/lib64"))
            + [next((d for d in ("/opt/rocm-7.2.3/lib", "/opt/rocm-6.4.0/lib") if os.path.isdir(d)), "/opt/rocm/lib")])
    return env


def env_overrides(env, base=None):
    """The variables of ENV that differ from BASE (default os.environ); a removed variable maps to None."""
    base = os.environ if base is None else base
    changed = {k: v for k, v in env.items() if base.get(k) != v}
    changed.update({k: None for k in base if k not in env})
    return changed


def apply_overrides(overrides, base=None):
    """BASE (default os.environ) copied, with OVERRIDES applied (None removes the variable)."""
    env = dict(os.environ if base is None else base)
    for k, v in (overrides or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    return env


def venv_commands(base_python, venv, installs):
    """The argv list that makes a fresh venv at VENV and installs INSTALLS (wheel files or requirements)."""
    py = venv_python(venv)
    return [[str(base_python), "-m", "venv", "--clear", str(venv)],
            [py, "-m", "pip", "install", "--no-input", "--disable-pip-version-check", *map(str, installs), "numpy"]]


def smoke_command(vendor, venv, out, runner_python=None):
    """The adapter smoke's argv for VENDOR: frameworks installed from the shipped pins and the front-ends from their
    extras, every one required."""
    if vendor not in DEVICE:
        raise ValueError("adapter gate: vendor is one of %s, not %r" % (", ".join(sorted(DEVICE)), vendor))
    return [str(runner_python or sys.executable), str(HERE / "adapter_wheel_smoke.py"), "--python", venv_python(venv),
            "--out", str(out), "--device", DEVICE[vendor], "--install", FRAMEWORKS + "," + FRONTENDS_INSTALL,
            "--require", FRAMEWORKS + "," + FRONTENDS_REQUIRE,
            "--seconds", str(PHASE_SECONDS), "--install-seconds", str(INSTALL_SECONDS)] + (
            ["--torch-index", TORCH_INDEX[vendor]] if vendor in TORCH_INDEX else [])


def judge(receipt):
    """(status, ok, why) of an adapter-smoke.json path or document: ok only for PASSED with every phase exit 0."""
    doc = receipt
    if not isinstance(receipt, dict):
        try:
            doc = json.loads(Path(receipt).read_text())
        except (OSError, ValueError):
            return "NO_RECEIPT", False, "no adapter-smoke.json receipt"
    status = str(doc.get("status") or "NO_RECEIPT")
    if status == "NO_FRAMEWORK":
        return status, False, ("NO_FRAMEWORK: torch and MAX did not install or import, nothing ran; "
                               "the gate requires every adapter phase to run")
    if status != "PASSED":
        return status, False, "%s: %s" % (status, "; ".join(map(str, doc.get("problems") or [])) or "no problems listed")
    phases = doc.get("phases") or {}
    wanted = receipt_phases(doc)
    missing = [p for p in wanted if (phases.get(p) or {}).get("exit") != 0]
    if missing:
        return status, False, "PASSED receipt without every phase passing: " + ", ".join(missing)
    return status, True, "PASSED (%s)" % ", ".join(wanted)


def receipt_phases(doc):
    """The phase set a receipt is judged on: LEGACY_PHASES for a receipt written before 2026-11-30 (it names
    torch-compile and no run-torch), else PHASES. Old receipts stay readable; a new run always writes PHASES."""
    phases = doc.get("phases") or {}
    return LEGACY_PHASES if "torch-compile" in phases and "run-torch" not in phases else PHASES


#: the product's refusal of the framework adapters on a CPU-only install (MOJOLEARN_VENDOR=cpu)
CPU_REFUSAL = ("the framework adapters run on a GPU", "MOJOLEARN_VENDOR=cpu")


def cpu_refusal(record):
    """The CPU column's adapters outcome: a run() RECORD on vendor cpu that failed only because the installed
    wheel refused the adapters on a CPU-only install becomes status "refused-by-design", ok True, the
    refusal text kept in why. Every other record (a pass, any other failure) is returned as is."""
    why = str(record.get("why") or "")
    if record.get("vendor") == "cpu" and not record.get("ok") and all(m in why for m in CPU_REFUSAL):
        return dict(record, status="refused-by-design", ok=True, refused_why=why)
    return record


def summary(record):
    """The one-line form of a gate's adapters record."""
    if not record.get("enabled", True):
        return "adapters=DISABLED"
    return "adapters=%s" % record.get("status")


def scratch_venv():
    """A throwaway venv path under a new temp dir (the dir is the caller's to remove, `drop_venv`). The evidence
    folder holds logs and records only: 2026-11-09, gate-apple/adapters/venv and published-apple/adapter-smoke/venv
    left PyTorch inside the release's evidence."""
    return Path(tempfile.mkdtemp(prefix="adapter-venv-")) / "venv"


def drop_venv(venv):
    """Remove a `scratch_venv` and its temp dir."""
    if venv is not None:
        shutil.rmtree(Path(venv).parent, ignore_errors=True)


def run(vendor, base_python, out, installs, env=None, launch=None, venv=None):
    """Fresh venv, install, smoke, judge. Returns the record the gate keeps:
    {enabled, status, ok, why, rc, report, frameworks, phases}. LAUNCH(argv, log) -> rc (tests swap it).
    The venv is a `scratch_venv` removed before this returns, unless the caller passes VENV (a `scratch_venv` it
    keeps for later steps and drops itself)."""
    if venv is not None:
        return _run(vendor, base_python, out, installs, env, launch, Path(venv))
    venv = scratch_venv()
    try:
        return _run(vendor, base_python, out, installs, env, launch, venv)
    finally:
        drop_venv(venv)


def _run(vendor, base_python, out, installs, env, launch, venv):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def default(argv, log):
        with open(log, "ab") as fh:
            return subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
    launch = launch or default
    # the smoke's interpreter and the variables it ran with beyond the caller's (env None: inherited unchanged):
    # what tools/release_check_units.py hands the autograd torch entries
    rec = dict(enabled=True, vendor=vendor, device=DEVICE.get(vendor), report=str(out / RECEIPT),
               python=venv_python(venv), env_overrides=env_overrides(env) if env is not None else {})
    started = time.monotonic()
    for argv in venv_commands(base_python, venv, installs):
        rc = launch(argv, str(out / "adapter-venv.log"))
        if rc != 0:
            rec.update(status="VENV_FAILED", ok=False, rc=rc,
                       why="adapter venv setup failed (exit %s); see %s" % (rc, out / "adapter-venv.log"))
            return rec
    setup_elapsed = time.monotonic() - started
    rec["rc"] = launch(smoke_command(vendor, venv, out), str(out / "adapter-smoke.log"))
    status, ok, why = judge(out / RECEIPT)
    doc = {}
    try:
        doc = json.loads((out / RECEIPT).read_text())
    except (OSError, ValueError):
        pass
    rec.update(status=status, ok=ok, why=why, frameworks=doc.get("frameworks"),
               phases={n: (p or {}).get("exit") for n, p in (doc.get("phases") or {}).items() if n in PHASES},
               phase_records=doc.get("phases") or {},
               installation_elapsed_seconds=setup_elapsed + sum(float(p.get("seconds", 0)) for n, p in (doc.get("phases") or {}).items() if n.startswith("install-")),
               execution_elapsed_seconds=sum(float(p.get("seconds", 0)) for n, p in (doc.get("phases") or {}).items() if n in PHASES))
    return rec
