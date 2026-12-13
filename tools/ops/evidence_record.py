# SPDX-License-Identifier: Apache-2.0
"""THE EVIDENCE RECORD (lane evidence-section, 2026-12-08): the one implementation every evidence test's tool imports
(tools/ops/xlang_identity.py, tools/ops/custom_model_evidence.py, tools/ops/multi_gpu_evidence.py; the front door
tools/ops/evidence.py; the index verification/EVIDENCE.md). These experiments use special setups.
They are separate from installed public verification. The byte-LM record gates publication.

What lives here, once:
- the column's library: `column_library` (MOJOLEARN_LIB_DIR / MOJOLEARN_RUNTIME_LIB_DIR, the file name
  tools/ops/capi_build.sh writes), `open_library` (the Mojo runtime libraries first, as python_capi does) and
  `library_info` (file, SHA-256, and asked of the library itself: version, interface (ABI) version, schema hash,
  column);
- the host probes: `cpu_model`, `arch` and `column` (the CPU column carries its architecture), `gpu_probe` (GPU models, count and driver of the column's vendor), `usable_cores`, `memory_mb`,
  `workers` (the parallel plan's worker count: cores, capped by MOJOLEARN_TEST_WORKERS);
- the STAMP every record carries: `stamp` (commit, dirty flag, library version, interface version, date, host, OS,
  CPU, GPU models and count, driver, device column);
- the record: `replace_one_copy` (ONE copy per record directory, Andrew 2026-12-07: the previous record is removed
  whole before the new one is written; git history keeps the older ones; README.md stays) and `write_record`
  (RECORD_JSON and CASES_JSONL beside the README).
- small helpers: `run_cmd`, `first_line`, `sha256_file`, `git`, `now`.

Serial by nature: a handful of probes per run, each one subprocess; the tools that call it run their units in
parallel (their own PARALLEL PLAN).
"""
import ctypes
import datetime
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: the name of the section, in ONE place (Andrew has not confirmed it; a rename is this line and the heading of
#: verification/EVIDENCE.md): what we run ad hoc on special hardware or setup and keep a record of
SECTION = "Evidence"
KIND = "evidence test"

#: the record layout: every evidence record directory holds its README (committed, kept), and the tools write
#: RECORD_JSON (the stamp and the verdicts) and CASES_JSONL (one line per case) beside it
README = "README.md"
RECORD_JSON = "record.json"
CASES_JSONL = "cases.jsonl"

DEVICES = ("cpu", "metal", "sm_80", "sm_89", "gfx942")
LINUX = sys.platform.startswith("linux")
EXT = "dylib" if sys.platform == "darwin" else "so"
RUNTIME_LIBS = ("libKGENCompilerRTShared", "libAsyncRTMojoBindings")


# ---- small helpers


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def run_cmd(cmd, log, env, cwd=ROOT, timeout=None):
    """Runs cmd with its complete output appended to log; its return code (124 on a timeout, 127 when it cannot
    start)."""
    with open(log, "a") as f:
        f.write("$ %s\n" % " ".join(str(c) for c in cmd))
        f.flush()
        try:
            return subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(cwd),
                                  timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            f.write("\n(timed out after %s s)\n" % timeout)
            return 124
        except OSError as e:
            f.write("\n(could not start: %s)\n" % e)
            return 127


def output_lines(cmd, env=None, timeout=120):
    """The stripped, non-empty output lines of a probe command ([] when it cannot run)."""
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [ln.strip() for ln in (p.stdout or p.stderr or "").splitlines() if ln.strip()]


def first_line(cmd, env=None):
    """The first output line of a version command, or None."""
    lines = output_lines(cmd, env)
    return lines[0] if lines else None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return first_line(["git", "-C", str(ROOT)] + list(args))


def dirty():
    """True for tracked changes outside the evidence outputs written during a release."""
    try:
        p = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no",
                            "--", ".", ":(exclude)docs/tests/latest", ":(exclude)verification/records"],
                           capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return bool(p.stdout.strip())


# ---- the column's library


def lib_name(device, mode):
    if device == "cpu":
        return "mojolearn_core"
    return "mojolearn_core_%s_%s" % (device, mode)


def column_library(device, mode):
    """(libdir, rtdir, libname, library) of a column: MOJOLEARN_LIB_DIR (default build/capi), MOJOLEARN_RUNTIME_LIB_DIR
    (default the pixi environment's lib) and the file tools/ops/capi_build.sh writes."""
    libdir = Path(os.environ.get("MOJOLEARN_LIB_DIR") or ROOT / "build/capi").resolve()
    rtdir = Path(os.environ.get("MOJOLEARN_RUNTIME_LIB_DIR") or ROOT / ".pixi/envs/default/lib").resolve()
    libname = lib_name(device, mode)
    return libdir, rtdir, libname, libdir / ("lib%s.%s" % (libname, EXT))


def missing_library(library, device, mode):
    """The words for a column library that is not built."""
    return "%s is missing: tools/ops/capi_build.sh --target %s --mode %s builds it" % (
        library, "host" if device == "cpu" else device, mode)


def open_library(library, rtdir):
    """ctypes handle of the library, the Mojo runtime libraries opened first (as python_capi does)."""
    mode = getattr(os, "RTLD_NOW", 2) | getattr(os, "RTLD_LOCAL", 0)
    for rt in RUNTIME_LIBS:
        p = Path(rtdir) / ("%s.%s" % (rt, EXT))
        if p.is_file():
            ctypes.CDLL(str(p), mode=mode)
    return ctypes.CDLL(str(library), mode=mode)


def library_info(library, rtdir):
    """The library's file, SHA-256 and, asked of the library itself, its version, interface (ABI) version, schema hash
    and column. A library that is absent or does not load gives `load_error`, never an exception."""
    library = Path(library)
    info = dict(file=library.name, path=str(library), resolved=str(library.resolve()),
                sha256=sha256_file(library) if library.is_file() else None)
    try:
        lib = open_library(library, rtdir)
        for name in ("mojolearn_core_abi_version", "mojolearn_core_schema_hash"):
            getattr(lib, name).restype = ctypes.c_int64
        info["abi_version"] = lib.mojolearn_core_abi_version()
        info["schema_hash"] = lib.mojolearn_core_schema_hash()
        n = ctypes.c_int64(0)
        lib.mojolearn_core_version.argtypes = (ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64))
        lib.mojolearn_core_version(None, 0, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value + 1)
        if lib.mojolearn_core_version(buf, n.value + 1, ctypes.byref(n)) == 0:
            info["version"] = buf.value.decode("utf-8", "replace")
        d, v, m = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
        lib.mojolearn_core_column.argtypes = (ctypes.POINTER(ctypes.c_int64),) * 3
        if lib.mojolearn_core_column(ctypes.byref(d), ctypes.byref(v), ctypes.byref(m)) == 0:
            info["column"] = dict(device=d.value, vendor=v.value, mode=m.value)
    except (OSError, AttributeError) as e:
        info["load_error"] = str(e)
    return info


# ---- the host


def cpu_model():
    if sys.platform == "darwin":
        return first_line(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def arch():
    """The CPU architecture in one spelling: aarch64 (Linux aarch64 and macOS arm64 alike) or x86_64 (x86_64, AMD64)
    or what the platform says. A CPU column is labelled with it (`column`), so an Arm CPU and an x86 CPU are two
    columns of a record, never one."""
    m = (platform.machine() or "").lower()
    return {"arm64": "aarch64", "aarch64": "aarch64", "amd64": "x86_64", "x86_64": "x86_64"}.get(m, m or None)


def column(device):
    """The column label of a run: the device, and for the CPU the architecture too (cpu-aarch64, cpu-x86_64)."""
    return "cpu-%s" % arch() if device == "cpu" else device


def gpu_probe(device):
    """{"models": [one name per GPU], "count": GPUs shown, "driver": text or None} of the column's vendor (nvidia-smi,
    rocm-smi, system_profiler); count 0 and no models on the CPU column or when no probe answers."""
    models, driver = [], None
    if device in ("sm_80", "sm_89") and shutil.which("nvidia-smi"):
        for ln in output_lines(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]):
            name, _, drv = ln.partition(",")
            models.append(name.strip())
            driver = driver or drv.strip() or None
    elif device == "gfx942" and shutil.which("rocm-smi"):
        ids = set()
        for ln in output_lines(["rocm-smi", "--showid", "--showproductname", "--showdriverversion"]):
            if ln.startswith("GPU[") and "Card series" in ln:
                ids.add(ln.split("]")[0])
                models.append(ln.split(":", 2)[-1].strip())
            elif ln.startswith("GPU["):
                ids.add(ln.split("]")[0])
            if "Driver version" in ln:
                driver = driver or ln.split(":", 2)[-1].strip()
        if ids and not models:
            models = ["AMD GPU"] * len(ids)
    elif device == "metal" and sys.platform == "darwin":
        for ln in output_lines(["system_profiler", "SPDisplaysDataType"], timeout=60):
            if ln.startswith("Chipset Model"):
                models.append(ln.split(":", 1)[1].strip())
            elif ln.startswith("Metal") and driver is None:
                driver = ln
    return dict(models=models, count=len(models), driver=driver)


def usable_cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def memory_mb():
    """The host's physical memory in MB (None when the platform does not say): the budget a parallel plan's memory
    per unit is held against."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // (1 << 20)
    except (AttributeError, ValueError, OSError):
        return None


def workers(units):
    """(workers, cores) of a parallel plan: min(the cores this process may use, the units), capped by
    MOJOLEARN_TEST_WORKERS when it is set (the laptop sets 4); at least 1."""
    cores = usable_cores()
    n = max(1, min(cores, units))
    cap = os.environ.get("MOJOLEARN_TEST_WORKERS")
    if cap:
        n = max(1, min(n, int(cap)))
    return n, cores


# ---- the stamp and the record


def stamp(tool, device, mode, library, rtdir, started=None):
    """The fields every evidence record carries: the tool and its argv, when it started and finished (`date`), the
    commit and its dirty flag, the device and its column label (`column`: cpu-aarch64 / cpu-x86_64 on the CPU) and
    mode, the host, OS, CPU and its architecture (`arch`), the GPU models, count and driver, the
    cores, and the library (`library_info`: version, interface version `abi_version`, schema hash, SHA-256). A tool
    adds its own fields to the dict it gets."""
    gpu = gpu_probe(device)
    info = library_info(library, rtdir)
    experiment = {"xlang_identity.py": "xlang", "custom_model_evidence.py": "custom-models",
                  "multi_gpu_evidence.py": "multi-gpu", "byte_lm_evidence.py": "byte-lm"}.get(
                      Path(tool.split()[0]).name)
    return dict(evidence_key=input_key(experiment) if experiment else None, tool=tool, argv=list(sys.argv), started=started or now(), date=now(), commit=git("rev-parse", "HEAD"),
                dirty=dirty(), device=device, column=column(device), mode=mode, host=socket.gethostname(),
                os=platform.platform(), cpu=cpu_model(), arch=arch(), gpu=gpu["models"], gpu_count=gpu["count"], driver=gpu["driver"],
                cores=usable_cores(), library=info, library_version=info.get("version"),
                interface_version=info.get("abi_version"))


def replace_one_copy(directory, marker, keep=(README,)):
    """ONE COPY (Andrew, 2026-12-07): before a record is written into `directory`, what the previous record wrote
    there is removed (every entry but `keep`); git history keeps the older ones. Only a directory that holds `marker`
    (a file every record of this kind writes) is a previous record: any other existing directory is left as it is, so
    a mistaken --write never wipes an unrelated directory. The directory exists afterwards."""
    directory = Path(directory)
    if (directory / marker).is_file():
        for old in directory.iterdir():
            if old.name in keep:
                continue
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_record(directory, record, lines):
    """The record layout: `directory`/RECORD_JSON (the stamp, the verdicts) and `directory`/CASES_JSONL (one sorted
    JSON line per case), written after `replace_one_copy` removed the previous ones (the README stays)."""
    directory = replace_one_copy(directory, RECORD_JSON)
    (directory / RECORD_JSON).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    with open(directory / CASES_JSONL, "w") as f:
        for ln in lines:
            f.write(json.dumps(ln, sort_keys=True) + "\n")
    return directory


def input_key(name):
    """Hash tracked inputs at HEAD, including paths and deletions, independently of
    sparse checkout. Results, dates and docs never invalidate the experiment.
    A single git tree walk supplies object IDs without rehashing file contents.
    Byte-LM also requires the release's exact lmbyte and nnrt unit keys at publication.
    """
    common = ["pixi.toml", "pixi.lock", "packaging/native", "tools/ops/capi_build.sh",
              "tools/ops/capi_split.py", "tools/ops/capi_units.json", "tools/ops/capi_wheel.py",
              "tools/ops/evidence.py", "tools/ops/evidence_record.py", "tools/ops/evidence_status.py"]
    paths = {
        "xlang": ["src", "tools/ops/xlang_identity.py", "tests/xlang_identity", "python_capi",
                  "cpp", "go", "lean", "rust", "matlab", "r", "julia"],
        "custom-models": ["src", "python_capi", "tests/custom_models", "tools/ops/custom_model_evidence.py",
                          "tools/ops/xlang_identity.py"],
        "multi-gpu": ["src", "tools/ops/multi_gpu_evidence.py", "tools/ops/native_fault_runner.py"],
        "byte-lm": ["tools/ops/byte_lm_evidence.py", "python_capi/mojolearn_capi",
                    "src/training", "src/core", "src/gemm", "src/transformer", "src/autograd",
                    "src/sequence", "src/parallel", "src/capi/split/unit_nnrt.mojo",
                    "src/capi/split/unit_lmbyte.mojo", "src/capi/mojolearn_core_capi.mojo"],
    }[name]
    tree = subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "-r", "-z", "HEAD", "--",
                                    *common, *paths])
    if not tree:
        raise ValueError("empty experiment input tree")
    return hashlib.sha256(name.encode() + b"\0" + b"\0".join(
        row for row in tree.split(b"\0") if not row.endswith((b".md", b"\tsrc/core/package_version.mojo")))).hexdigest()
