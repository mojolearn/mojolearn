"""The Python side of an A/B whose arms are core C libraries: build them, run one, name what was loaded.

The experiment harnesses of the Apple fast and classical identical programmes
(experiments/performance_ideas/apple_fast/, experiments/apple_fast_classical_20261006/,
experiments/classical_identical_ideas/) used to build one old Python binding per family with
bindings/build_*.sh, copy the old package beside it and read reach counters private to the Python
doors. The old package and its doors are not used (AGENTS.md "The old Python-only code is not used").
An arm is now ONE core library of one column and mode:

- build: tools/ops/capi_arms.sh, THE ONE ARM BUILDER (it calls tools/ops/capi_build.sh with each arm's -D
  defines and --out-dir <root>/<arm>, writes the generated sources once, runs the arms side by side as memory
  admits on Linux and one at a time on macOS, and writes <root>/<arm>/arm.env and <root>/arms.tsv);
- run: one process per arm, the shipped adapter (`mojolearn_capi`, python_capi/ on PYTHONPATH) with the arm's
  arm.env (MOJOLEARN_LIB_DIR = the arm's directory, MOJOLEARN_LIB_NAME = its library);
- name: the worker reads the loaded library's column back (`mojolearn_capi.column()`) and hashes the file.

Test tooling only, never product execution.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILDER = "tools/ops/capi_build.sh"  # only for --print-flags (a native check's flags); arms build through ARMS
ARMS = "tools/ops/capi_arms.sh"
ADAPTER = ROOT / "python_capi"  # the shipped adapter package mojolearn_capi
SLOT = ROOT / "tools/compile_slot.sh"
# The old binding choices: the column and the mode are now the loaded library's (column()), so a worker never
# inherits them from the controller.
STALE_CHOICES = ("MOJOLEARN_VENDOR", "MOJOLEARN_NUMERIC_MODE", "MOJOLEARN_TARGET_COLUMN",
                 "MOJOLEARN_LIB_DIR", "MOJOLEARN_LIB_NAME", "MOJOLEARN_RUNTIME_LIB_DIR")


def extension() -> str:
    return "dylib" if sys.platform == "darwin" else "so"


def library_name(target: str, mode: str) -> str:
    """capi_build.sh's name for a column and mode, as MOJOLEARN_LIB_NAME takes it (no lib prefix, no suffix)."""
    if target == "host":
        if mode != "identical":
            raise ValueError("the host column is identical only")
        return "mojolearn_core"
    return f"mojolearn_core_{target}_{mode}"


def library_path(lib_dir: str | Path, name: str) -> Path:
    return Path(lib_dir) / f"lib{name}.{extension()}"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_env(mode: str, base: dict | None = None) -> dict[str, str]:
    """A compile's environment: one compiler job (capi_build.sh's default and the laptop rule), and the mode named
    for the compile slot only (tools/compile_slot.sh refuses a dedicated Apple fast build while that programme is
    paused)."""
    env = dict(os.environ if base is None else base)
    for key in STALE_CHOICES:
        env.pop(key, None)
    env.update(MOJOLEARN_NUMERIC_MODE=mode, MOJOLEARN_COMPILE_JOBS="1")
    return env


def build_arms(arms: dict, out_root: str | Path, log: str | Path, *, target: str = "metal", mode: str = "fast",
               cwd: str | Path = ROOT, generate: bool = True, slot: str | Path | None = SLOT) -> dict:
    """Build every arm ({name: [define, ...]}) into out_root/<name> with tools/ops/capi_arms.sh (its parallel plan:
    side by side as memory admits on Linux, one at a time on macOS), under the compile slot when given. Returns
    {name: receipt} from its arms.tsv; a receipt's status is 'built' only with the library and its arm.env."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    argv = ["bash", ARMS, "--target", target, "--mode", mode, "--out-root", str(out_root)]
    if not generate:
        argv.append("--no-generate")
    argv += [name + ("=" + ",".join(defines) if defines else "") for name, defines in arms.items()]
    if slot:
        argv = ["bash", str(slot)] + argv
    with Path(log).open("x") as stream:
        rc = subprocess.run(argv, cwd=cwd, env=build_env(mode), stdout=stream, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL).returncode
    rows = {}
    table = out_root / "arms.tsv"
    if table.is_file():
        lines = table.read_text().splitlines()
        head = lines[0].split("\t") if lines else []
        rows = {cells[0]: dict(zip(head, cells)) for cells in (line.split("\t") for line in lines[1:])}
    name = library_name(target, mode)
    receipts = {}
    for arm, defines in arms.items():
        row = rows.get(arm, {})
        library = library_path(out_root / arm, name)
        built = row.get("rc") == "0" and library.is_file() and (out_root / arm / "arm.env").is_file()
        receipts[arm] = {"library": name, "target_column": target, "numeric_mode": mode, "defines": list(defines),
                         "argv": argv, "cwd": str(cwd), "exit_code": rc, "arm_rc": row.get("rc"),
                         "seconds": row.get("seconds"), "peak_kb": row.get("peak_kb"), "log": str(log),
                         "build_log": str(out_root / arm / "build.log"),
                         "status": "built" if built else "build_failed",
                         "path": str(library) if built else None, "sha256": sha256(library) if built else None}
    return receipts


def column_flags(defines, *, target: str = "metal", mode: str = "fast", cwd: str | Path = ROOT) -> list[str]:
    """The column's and the arm's compile flags (capi_build.sh --print-flags, THE ONE SOURCE of a column's
    flags) for a Mojo program that compiles the core into itself, such as a native check."""
    argv = ["bash", BUILDER, "--target", target, "--mode", mode, "--print-flags"]
    for define in defines:
        argv += ["--define", define]
    text = subprocess.run(argv, cwd=cwd, check=True, capture_output=True, text=True).stdout
    return shlex.split(text)


def arm_env(arm_dir: str | Path, base: dict | None = None, pythonpath=()) -> dict[str, str]:
    """A worker's environment: the shipped adapter on PYTHONPATH and the arm's arm.env (written by capi_arms.sh),
    so it loads the arm's library and nothing else."""
    env = dict(os.environ if base is None else base)
    for key in STALE_CHOICES:
        env.pop(key, None)
    for line in (Path(arm_dir) / "arm.env").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
    env["PYTHONPATH"] = os.pathsep.join([str(ADAPTER), *map(str, pythonpath)])
    return env


def loaded_library(*, vendor: str | None = None, mode: str | None = None) -> dict:
    """In a worker: the library the adapter loaded (its file, hash and column), refusing another column or
    mode than the arm's. Replaces the old per-binding `<family>_numeric_mode()` / `<family>_vendor()` probes."""
    import mojolearn_capi
    column = mojolearn_capi.column()
    lib_dir = os.environ.get("MOJOLEARN_LIB_DIR") or str(Path(mojolearn_capi.__file__).resolve().parent / "lib")
    path = library_path(lib_dir, column["library"]).resolve()
    if vendor is not None and column["vendor"] != vendor:
        raise RuntimeError(f"hidden library: vendor {column['vendor']}, the arm is {vendor} ({path})")
    if mode is not None and column["numeric_mode"] != mode:
        raise RuntimeError(f"hidden library: mode {column['numeric_mode']}, the arm is {mode} ({path})")
    return {"path": str(path), "sha256": sha256(path), "library": column["library"],
            "mode": column["numeric_mode"], "vendor": column["vendor"], "device": column["device"],
            "adapter": str(Path(mojolearn_capi.__file__).resolve().parent)}
