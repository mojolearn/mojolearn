#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The unit pools of tools/ops/wheel_verify_smoke.sh: does verify still run and do the Python boundaries still work,
from a BUILT wheel installed in a venv, run from an empty directory. NOT the identity verification: it compares
nothing across vendors, records nothing and never replaces the release's one verification.

    wheel_verify_smoke.py imports --python PY --out DIR      every public module, one process per module
    wheel_verify_smoke.py tests   --python PY --out DIR --tests-root python_capi/tests
                                                             the Python tests, one process per test file
    wheel_verify_smoke.py fast    --python PY --out DIR --gpu
                                                             SMOKE_NUMERIC_MODE=fast: what fast promises
                                                             (tools/ops/fast_smoke.py), one process per case
    wheel_verify_smoke.py adapters-install --python PY --out DIR --core-wheel W [--plugin-wheel P] --venv-root R
                                                             every extra's own venv (`pip install 'W[<extra>]' P`)
    wheel_verify_smoke.py adapters --python PY --out DIR --core-wheel W [--plugin-wheel P] --venv-root R
                                   --tests-root python_capi/tests
                                                             every adapter with its extra (ADAPTERS below)
    wheel_verify_smoke.py step    --out DIR --name N -- CMD  one command, logged, its rc in SUMMARY.txt
    wheel_verify_smoke.py plan    [--gpu]                    the allocation and parallel plan header lines

GPU MODE (--gpu on imports/tests/plan; tools/ops/wheel_verify_smoke.sh SMOKE_SIDE=gpu; Andrew 2026-11-25: the
smoke runs on the GPU side too, after every build): the install holds the core wheel and one GPU plugin wheel. The
worker count is the core allocation; every unit holds its own device context, so the GPU's memory is planned per unit
(PARALLEL PLAN, GPU MEMORY). (lane verify-in-core, 2026-12-08: the `lanes` and `frames` pools, which ran the old
harness's lanes and the old package's verify fixtures, are deleted with them; the smoke's verify is the core verify,
the shell's core-verify step.)

PARALLEL PLAN (AGENTS.md "parallelize tests and experiments by default"): every pool's units are independent
processes run across all cores (one worker per core this process may use). The plan input is an earlier run's
<pool>/results.tsv: --memory-from names one, else the committed baseline tools/ops/wheel_verify_smoke_plan/<pool>.tsv
(the first smoke, wheel 91d5fdea4e, 4-core runner); GPU mode reads <pool>.gpu.tsv first (the L40S GPU smoke
nvc-gpu-smoke-r8 of wheel 79542eaaa0, 14 cores, both sides per lane; no peak_gpu_mb column yet). Units start LONGEST FIRST by their measured seconds (units the
plan does not know start first, since their length is unknown), so the long tail starts at once and the short units
fill the other workers around it. A unit starts only when its measured peak RSS (x1.25; MEM_PER_WORKER_MB when not
measured) fits in MemAvailable minus the reservations of the running units, so one heavy unit never caps the worker
count of the whole pool. The planned busy workers (sum of seconds / longest-first makespan) is printed beside the
measured one in SUMMARY.txt. Units that must not share the machine (tests marked `serial`, bindings/pytest.ini) run
afterwards one at a time.

GPU MEMORY (GPU mode; lane smoke-gpu-mem-1, 2026-11-30, after 14 units on one 46 GB L40S died of
CUDA_ERROR_OUT_OF_MEMORY under a flat 2048 MB a worker): the device is planned per unit exactly as host memory is.
(1) MEASURED: while a pool runs, GpuSampler reads the driver's per-process device memory every GPU_SAMPLE_SECONDS
(nvidia-smi --query-compute-apps; on AMD the KFD counters or rocm-smi --showpids; Apple has no per-process counter
and is not sampled) and gives each process to the unit whose process tree holds it; the unit's peak goes to the
peak_gpu_mb column of results.tsv beside peak_rss_mb, and a later run reads it back from --memory-from or the
committed plan (GPU mode reads wheel_verify_smoke_plan/<pool>.gpu.tsv, a GPU smoke's results.tsv, before <pool>.tsv).
(2) ADMITTED: a unit starts only when, besides its host RSS, its measured device peak x GPU_MEM_MARGIN fits in
GPU_MEM_SHARE of the device's free memory minus the reservations of the running units; a unit with no measured device
peak reserves the GPU_TAIL_QUANTILE quantile of the pool's measured peaks x GPU_MEM_MARGIN (GPU_MEM_PER_WORKER_MB, or
--gpu-mb-per-worker, while fewer than GPU_TAIL_MIN_MEASURED are measured). The worker count stays the core allocation:
memory admission, not a flat cap, decides how many units share the device. (3) RETRIED: a unit that fails or crashes
with an out-of-memory error from the device (DEVICE_OOM: the CUDA, HIP and Metal texts) is rerun ONCE alone when the
pool has drained; RETRIED.tsv and a SUMMARY.txt line report it `retried-alone ok` or `failed`, its first log stays as
logs/<unit>.oom-first.log, and its results.tsv row is the alone run's. A unit that fails alone stays failed, and a
failure without the device's out-of-memory error is never rerun. A SUMMARY.txt line per pool gives the largest unit
peak, the sampler's samples and how many units were measured.

Each pool writes <out>/<pool>/results.tsv (unit, rc, status, seconds, peak_rss_mb, peak_gpu_mb, log; peak_gpu_mb `-`
when not measured, always on the CPU side), one log per unit under <out>/<pool>/logs/, FAILED.txt listing the failed
units, and appends one line to <out>/SUMMARY.txt. A pool exits 1 when any unit failed; it never stops early.

ENVIRONMENT, NOT FAILURES: a test file whose every collected test was skipped (pytest -rs lists each reason:
pytest.importorskip for an absent optional dependency, a needs_* marker of bindings/pytest.ini such as needs_gpu)
gets status `env`; SUMMARY.txt lists it with its reasons, and <pool>/ENV.txt lists every file with any skipped test
and the reasons, so no skip passes silently. A file with any failure stays failed.

CRASH TRACES: a unit that exits by a signal (rc < 0, or a shell/exit form 128+n or 256-n of SIGSEGV, SIGABRT,
SIGBUS, SIGILL, SIGFPE) is run once more under `python -X faulthandler` and, when gdb is on PATH, once under
`gdb -batch -ex run -ex bt -ex 'thread apply all bt 12'`. Both outputs go to <out>/crashes/<unit>.txt and SUMMARY.txt
gets one line per crash with its top native frame (gdb) and top Python frame (faulthandler). The reruns are
diagnostics only: the unit's status stays `crash`.

NUMERIC MODE (SMOKE_NUMERIC_MODE, default identical; lane fast-tier-coexist, 2026-11-29): every unit's process gets
MOJOLEARN_NUMERIC_MODE=<mode>. A `step` whose command answers a documented exit under fast takes `--expect-rc N`
(the old package's selftest step and bindings/mojolearn/_verify.py are deleted). The `plan` header names the mode. Under identical nothing here changes.

FAST SMOKE (SMOKE_NUMERIC_MODE=fast, a GPU wheel built with MOJOLEARN_RELEASE_MODES="identical fast"; lane
fast-tier-fix-1, 2026-11-29): it asks what `fast` promises and nothing else. The `fast` pool runs
tools/ops/fast_smoke.py's cases (its docstring; written over the C library by lane leftovers-tools, 2026-12-09), one
process per case: per family one small fit and query in the fast library and in the identical one, each arm its own
process with MOJOLEARN_LIB_NAME set (a core library is one column and one mode), on the tool's seeded light fixture,
judged on finite results of the identical arm's shapes, the fast library read back and quality within the case's
stated band (never on bits); the documented refusals (device='cpu', a fast model on the host, digest_) once each in
the fast library (verify's is the selftest step). <out>/fast/PLAN.json lists the install's fast libraries, the cases
and the fast libraries no case reaches on this host (also on a SUMMARY.txt line). The tests step runs only
the test files that ask the fast tier (they name the `needs_fast_tier` marker, bindings/pytest.ini); their
identical-only tests skip in a fast process by the `needs_identical_process` marker. The pool's committed plan input,
wheel_verify_smoke_plan/fast.tsv, holds per fit case the measured seconds and peak RSS of the lane on the same fixture
in the identical L40S smoke of 5bf639d398 (both sides in one process, as a case's two arms are); the refusal cases
are unmeasured and start first. Parallel as every pool: one worker per core, each case admitted by its measured host
and device memory (GPU MEMORY).

ADAPTERS (lane adapter-smoke-1, 2026-11-30; the framework rows of tools/ops/verdict_table.py, 2026-12-16; AGENTS.md "MAX,
Torch, AnnData and MuData are ordinary adapters": their Python glue tests and checkers run here, with each extra, the one
test path of them over the INSTALLED wheel; lane w520-c1 deleted the second runner, tools/adapter_gate.py and
tools/adapter_wheel_smoke.py): every adapter and front-end is exercised in the
environment its own install option gives, never in the smoke's main venv (core + NumPy + test packages, where the
imports step lists them as environment). Per extra of ADAPTER_EXTRAS (torch, anndata):
  install   `adapters-install` (the shell starts it in the background at once; the extras in parallel, network-bound):
            a fresh venv and `pip install '<core wheel>[<extra>]' [<GPU plugin wheel>]` and nothing else, torch from
            the vendor's index (TORCH_INDEX: PyPI CUDA on NVIDIA, PyTorch's ROCm index on AMD; the CPU
            build on a CPU install). A failed install is a FAILURE of the step.
  imports   pool adapters-imports: each adapter module of the extra, on every side, BEFORE any test package is
            installed (a dependency the extra forgot fails here). Sides: GPU mode the GPU set (vendor() must be a GPU
            vendor) and the CPU on request (MOJOLEARN_VENDOR=cpu); CPU mode the CPU-only install. Every module imports on
            every side (the GPU-only framework adapters were removed on 2026-11-30).
  tests     pytest and NumPy added (ADAPTER_TEST_DEPS), then pool adapters-tests: the adapter's own test files and
            installed-wheel checkers, one unit per file and side; a file skipped because a package of the extra did
            not import FAILS (the extra is installed); the torch extra adds the run_torch round trip on every side
            (tools/check_native_adapters.py: CPU tensors on the CPU side, the GPU set's device on the GPU side; the
            release gate's run-torch phase).
  max       pool adapters-max (max-converter-1, 2026-11-30): MAX has no extra, so the MAX format converter
            (mojolearn.adapters.max) runs tools/check_max_adapter.py in the smoke's own venv, on every side, when MAX is
            installed there; otherwise the step writes `adapters max: SKIPPED ...` by name (not a pass, not a failure).
One verdict line `adapters rc=...` after the pools' own lines. Parallel plan: every pool through run_pool (one worker
per core; each unit admitted by its measured host and, in GPU mode, device memory (GPU MEMORY), and rerun alone once
on a device out-of-memory, whatever its own environment: run_pool `envs` changes only the process environment; no
committed plan yet, so the first run reserves the defaults and MEMORY_FROM's adapters-* results plan the next).
"""
import argparse
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

#: the numeric mode every unit runs under (module docstring NUMERIC MODE); read once, here
NUMERIC_MODE = (os.environ.get("SMOKE_NUMERIC_MODE") or "identical").strip().lower()
if NUMERIC_MODE not in ("identical", "fast"):
    raise SystemExit(f"SMOKE_NUMERIC_MODE is identical or fast, not {NUMERIC_MODE!r}")
#: memory reserved for a unit the plan input has not measured (MB)
MEM_PER_WORKER_MB = 2048
#: GPU mode: device memory reserved for a unit with no measured GPU peak WHEN the plan holds fewer than
#: GPU_TAIL_MIN_MEASURED measured GPU peaks (otherwise the upper tail of the measured ones is used, gpu_default_mb).
#: --gpu-mb-per-worker / SMOKE_GPU_MB_PER_WORKER override it. (lane smoke-gpu-mem-1, 2026-11-30: the flat 2048 MB a
#: worker of the first GPU smokes let 14 units share one 46 GB L40S and four of them died of CUDA_ERROR_OUT_OF_MEMORY;
#: the job's device sampler, logs/gpu.log of nvc-gpu-smoke-r8, read 41449 MB used at the peak with 14 units running,
#: about 2960 MB a unit, so the fallback is 3072 until the per-unit peaks this file now records are in the plan.)
GPU_MEM_PER_WORKER_MB = 3072
#: share of the GPU's free memory the units may plan on (the rest: the driver and fragmentation)
GPU_MEM_SHARE = 0.9
#: margin on a measured peak device memory when reserving it for a unit
GPU_MEM_MARGIN = 1.2
#: the unmeasured unit's default reservation: this quantile of the plan's measured GPU peaks (x GPU_MEM_MARGIN) ...
GPU_TAIL_QUANTILE = 0.95
#: ... once at least this many units of the pool's plan are measured
GPU_TAIL_MIN_MEASURED = 10
#: seconds between two reads of the driver's per-process device memory (GpuSampler)
GPU_SAMPLE_SECONDS = 1.0
#: an error from the DEVICE that it ran out of memory (CUDA driver and runtime, HIP, Metal command buffers). Host
#: out-of-memory (MemoryError, std::bad_alloc) is not here: it is not a GPU sharing failure.
DEVICE_OOM = re.compile(r"CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|CUDA out of memory|"
                        r"hipErrorOutOfMemory|hipErrorMemoryAllocation|HIP_ERROR_OUT_OF_MEMORY|HIP out of memory|"
                        r"kIOGPUCommandBufferCallbackErrorOutOfMemory|MTLCommandBufferErrorOutOfMemory")
#: margin on a measured peak RSS when reserving memory for a unit
MEM_MARGIN = 1.25
#: the committed plan inputs (one results.tsv per pool, from the first smoke); --memory-from overrides
PLAN_DIR = Path(__file__).resolve().parent / "wheel_verify_smoke_plan"
#: pytest: no test collected. A test file whose tests are all deselected is not a failure.
PYTEST_NO_TESTS = 5
#: fatal signals whose exit means a native crash, in the three forms a unit reports them: -n (killed by the
#: signal), 128+n (a shell's form) and 256-n (exit(-n) truncated to a byte, e.g. 245 for SIGSEGV)
_FATAL = (signal.SIGSEGV, signal.SIGABRT, signal.SIGBUS, signal.SIGILL, signal.SIGFPE)
CRASH_RC = frozenset([-int(s) for s in _FATAL] + [128 + int(s) for s in _FATAL] + [256 - int(s) for s in _FATAL])
#: crash reruns are diagnostics: capped so a rerun that hangs under the debugger cannot hold the job
CRASH_RERUN_TIMEOUT = 600.0

#: ENVIRONMENT, not a fault (smoke-triage 2026-11-15): public modules that cannot import on this CPU-only Linux
#: install by design, each with the EXACT refusal its log must carry. A unit is marked `env` (listed in SUMMARY.txt,
#: not failed) only when it exits nonzero AND its log matches; any other failure of the same module stays a failure.
#: - adapters.anndata / adapters.mudata: optional dependencies
#:   (`mojolearn[anndata]`, which installs anndata and mudata) that the smoke venv does not install; the adapter
#:   refuses by name. Each is imported and
#:   run WITH its extra, in that extra's own venv, by the adapters step (ADAPTER_EXTRAS), where absence fails.
#: (linalg_fast left this table 2026-11-24, vdf2-public: its BF16 entries resolve at first access and the host
#: binding answers fast_bf16_available False, so the module imports on a CPU-only install.)
IMPORT_ENVIRONMENT = {
    # the MAX format converter (max-converter-1, 2026-11-30; the MAX operations stay removed): MAX is optional and has
    # no extra (`pip install max`); refused by name where MAX is absent, run by the adapters step's pool adapters-max
    "mojolearn.adapters.max": (r"ImportError: mojolearn\.adapters\.max needs MAX\.", "optional dependency max absent"),
    # removed API (torch.ops.mojolearn.train, 2026-11-30, docs/TOMBSTONES.md): the module refuses on every install,
    # naming Sequential.fit and import_model(...).run_torch; any other failure of it stays a failure
    "mojolearn.adapters.torch": (r"ImportError: mojolearn\.adapters\.torch was removed: the registered operator "
                                 r"torch\.ops\.mojolearn\.train is retired\.", "removed API: refuses by name"),
    # the AnnData front-end (sc-anndata-1, 2026-11-28): optional `mojolearn[anndata]`, refused by name
    "mojolearn.adapters.anndata": (r"ImportError: mojolearn\.adapters\.anndata needs anndata\.",
                                   "optional dependency anndata absent"),
    # the MuData front-end (mudata-1, 2026-11-28): mudata comes with optional `mojolearn[anndata]`, refused by name
    "mojolearn.adapters.mudata": (r"ImportError: mojolearn\.adapters\.mudata needs mudata\.",
                                  "optional dependency mudata absent"),
    # (mojolearn.adapters.medimage left this table 2026-12-09, lane lost-mechanisms: the core reads NIfTI and DICOM
    # itself, so the module imports on every install and a failure of it is a failure)
}


def _allocation():
    """tools/ops/allocation.py of this tree (lane old-python-tools moved it out of the old package), loaded by path.
    (Its fallback to the old package's copy, bindings/mojolearn/_allocation.py, went with bindings/: lane tools-clean.)"""
    import importlib.util
    path = ROOT / "tools" / "ops" / "allocation.py"
    spec = importlib.util.spec_from_file_location("mojolearn_allocation_by_path", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ALLOCATION = _allocation()


def cores():
    """The cores of this allocation from the one allocation function (tools/ops/allocation.py `cores`: the
    job's MOJOLEARN_ALLOC_CORES, else affinity capped by the cgroup v2 or v1 quota); a rented pod's visible CPUs are
    the host's (L40S: 128 visible, 14 allocated), and a worker per visible CPU oversubscribes the pod nine times."""
    return ALLOCATION.cores()[0]


def gpu_info():
    """{name, driver, total_mb, free_mb, tool} of the first GPU (nvidia-smi, else rocm-smi), or None. Several GPUs:
    the units do not pin a device, so they share device 0 and only its memory is planned on."""
    if shutil.which("nvidia-smi"):
        try:
            p = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
            first = p.stdout.strip().splitlines()[0] if p.returncode == 0 and p.stdout.strip() else ""
            name, driver, total, free = [x.strip() for x in first.split(",")][:4]
            return dict(name=name, driver=driver, total_mb=int(float(total)), free_mb=int(float(free)),
                        tool="nvidia-smi")
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    if shutil.which("rocm-smi"):
        try:
            p = subprocess.run(["rocm-smi", "--showproductname", "--showdriverversion", "--showmeminfo", "vram",
                                "--json"], capture_output=True, text=True, timeout=60)
            doc = json.loads(p.stdout)
            card = next((v for k, v in doc.items() if k.startswith("card")), {})
            driver = next((v.get("Driver version") for v in doc.values() if isinstance(v, dict)
                           and v.get("Driver version")), "")
            total = int(card.get("VRAM Total Memory (B)", 0)) // 2 ** 20
            used = int(card.get("VRAM Total Used Memory (B)", 0)) // 2 ** 20
            return dict(name=card.get("Card series") or card.get("Card SKU") or "amd gpu", driver=driver or "",
                        total_mb=total, free_mb=max(0, total - used), tool="rocm-smi")
        except (OSError, subprocess.SubprocessError, ValueError, TypeError):
            pass
    return None


# REMOVED (lane smoke-gpu-mem-1, 2026-11-30): gpu_worker_cap, the worker count capped by the GPU's free memory at a
# flat MB a worker. Each unit is now admitted by its own measured device peak (MemoryGate's GPU budget), so the flat
# cap no longer decides anything: it lowered the workers when units were small and let them OOM when they were large.


def _pid_mb(text, sep):
    """{pid: MB} from `pid<sep>MB` lines (several GPUs: summed per pid); rows that do not parse are skipped."""
    found = {}
    for line in text.splitlines():
        f = [x.strip() for x in line.split(sep)]
        if len(f) < 2:
            continue
        try:
            pid, mb = int(f[0]), float(f[1])
        except ValueError:
            continue
        found[pid] = found.get(pid, 0.0) + mb
    return found


class GpuSampler:
    """Peak device memory per running unit (GPU mode). Every GPU_SAMPLE_SECONDS one thread reads the driver's
    per-process figure: NVIDIA `nvidia-smi --query-compute-apps=pid,used_memory` (context and every pool), AMD the
    KFD's /sys/class/kfd/kfd/proc/<pid>/vram_* counters (no subprocess), else `rocm-smi --showpids`; Apple has no
    per-process counter and gets no sampler. A process counts for the unit whose process tree holds it (the unit's own
    pid, its process group, as each unit is its own session, or an ancestor), so workers a unit starts are summed into
    it. The unit's peak is the largest per-sample sum; a unit shorter than one interval may read no sample and stays
    unmeasured. When the driver lists processes none of which maps to a running unit (a container whose pid namespace
    the driver does not see), the sample counts as `unmapped` and the SUMMARY line says so."""

    def __init__(self, tool, interval=None):
        self.tool, self.interval = tool, GPU_SAMPLE_SECONDS if interval is None else interval
        self.lock = threading.Lock()
        self.running = {}     # unit pid -> unit key
        self.peaks = {}       # unit key -> peak MB
        self.samples = self.unmapped = self.errors = 0
        self.stop_event = threading.Event()
        self.thread = None

    def begin(self, key, pid):
        with self.lock:
            self.running[pid] = key
            self.peaks.pop(key, None)        # a rerun measures afresh

    def end(self, pid):
        with self.lock:
            self.running.pop(pid, None)

    def per_process(self):
        """{pid: MB} of the processes holding device memory now; {} when the tool does not answer."""
        if self.tool == "nvidia-smi":
            try:
                p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.SubprocessError):
                return {}
            return _pid_mb(p.stdout, ",") if p.returncode == 0 else {}
        if self.tool == "rocm-smi":
            kfd = Path("/sys/class/kfd/kfd/proc")
            if kfd.is_dir():
                found = {}
                for d in kfd.iterdir():
                    if not d.name.isdigit():
                        continue
                    try:
                        used = sum(int(f.read_text().strip() or 0) for f in d.iterdir() if f.name.startswith("vram_"))
                    except (OSError, ValueError):
                        continue
                    found[int(d.name)] = used / 2 ** 20
                return found
            try:
                p = subprocess.run(["rocm-smi", "--showpids"], capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.SubprocessError):
                return {}
            found = {}
            for line in p.stdout.splitlines():
                f = line.split()
                # PID  PROCESS NAME  GPU(s)  VRAM USED (bytes)  SDMA USED  CU OCCUPANCY (tools/bench_board_probe.py)
                nums = [x for x in f[1:] if x.isdigit()]
                if len(f) >= 4 and f[0].isdigit() and len(nums) >= 2:
                    found[int(f[0])] = int(nums[1]) / 2 ** 20
            return found
        return {}

    @staticmethod
    def owner(pid, running):
        """The key of the running unit whose process tree holds pid, else None."""
        for _ in range(64):
            if pid in running:
                return running[pid]
            try:
                group = os.getpgid(pid)
            except OSError:
                return None
            if group in running:
                return running[group]
            try:
                pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                return None
            if pid <= 1:
                return None
        return None

    def sample(self):
        with self.lock:
            running = dict(self.running)
        if not running:
            return
        procs = self.per_process()
        totals = {}
        for pid, mb in procs.items():
            key = self.owner(pid, running)
            if key is not None:
                totals[key] = totals.get(key, 0.0) + mb
        with self.lock:
            self.samples += 1
            if procs and not totals:
                self.unmapped += 1
            live = set(self.running.values())
            for key, mb in totals.items():
                if key in live and mb > self.peaks.get(key, 0.0):
                    self.peaks[key] = mb

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            try:
                self.sample()
            except Exception:   # a sampler fault leaves units unmeasured (counted on the SUMMARY line), never a red
                with self.lock:
                    self.errors += 1

    def start(self):
        self.thread = threading.Thread(target=self._loop, name="gpu-sampler", daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=60)

    def describe(self, measured, units):
        text = (f"gpu_sampler={self.tool} every {self.interval:g}s samples={self.samples} "
                f"units_gpu_measured={measured}/{units}")
        if self.unmapped:
            text += (f" unmapped_samples={self.unmapped} (the driver listed processes outside this pid namespace: "
                     "their device memory could not be given to a unit)")
        if self.errors:
            text += f" sampler_errors={self.errors}"
        return text


def device_oom(log):
    """True when a unit's log carries an out-of-memory error from the device (DEVICE_OOM)."""
    try:
        return bool(DEVICE_OOM.search(Path(log).read_text(errors="replace")))
    except OSError:
        return False


def mem_available_mb():
    """Available memory in MB: MemAvailable capped by the cgroup v2 or v1 limit (`_allocation.mem_available_bytes`)."""
    avail = ALLOCATION.mem_available_bytes()
    return None if avail is None else int(avail) // 2 ** 20


def load_plan(tsv):
    """{unit: (seconds, peak_rss_mb or None, peak_gpu_mb or None)} from an earlier results.tsv or a committed plan
    file. Columns are found by the header, so a plan written before the peak_gpu_mb column existed (or a CPU run's,
    where it reads `-`) reads with every GPU peak unmeasured. {} when absent or unreadable."""
    try:
        lines = Path(tsv).read_text().splitlines()
    except OSError:
        return {}
    if not lines:
        return {}
    col = {name: i for i, name in enumerate(lines[0].split("\t"))}
    i_sec, i_rss, i_gpu = col.get("seconds", 3), col.get("peak_rss_mb", 4), col.get("peak_gpu_mb")

    def number(r, i):
        if i is None or i >= len(r) or r[i] in ("", "-"):
            return None
        try:
            return float(r[i])
        except ValueError:
            return None
    plan = {}
    for line in lines[1:]:
        r = line.split("\t")
        if len(r) <= max(i_sec, i_rss):
            continue
        seconds = number(r, i_sec)
        if seconds is not None:
            plan[r[0]] = (seconds, number(r, i_rss), number(r, i_gpu))
    return plan


def plan_source(args, name):
    """The plan input of a pool: --memory-from, else the committed wheel_verify_smoke_plan/<pool>.gpu.tsv in GPU mode
    (a GPU smoke's results.tsv: both sides per lane, the device peaks), else <pool>.tsv (the CPU smoke's)."""
    if args.memory_from:
        return args.memory_from
    for candidate in ([f"{name}.gpu.tsv"] if getattr(args, "gpu", False) else []) + [f"{name}.tsv"]:
        if (PLAN_DIR / candidate).is_file():
            return str(PLAN_DIR / candidate)
    return ""


def reserve_mb(plan, unit):
    peak = plan.get(unit, (None, None, None))[1]
    return max(64.0, peak * MEM_MARGIN) if peak else float(MEM_PER_WORKER_MB)


def gpu_default_mb(plan, fallback_mb):
    """(MB, how) the device reservation of a unit the plan has no GPU peak for: the GPU_TAIL_QUANTILE quantile of the
    plan's measured GPU peaks x GPU_MEM_MARGIN once GPU_TAIL_MIN_MEASURED are measured, else fallback_mb."""
    peaks = sorted(p[2] for p in plan.values() if p[2])
    if len(peaks) >= GPU_TAIL_MIN_MEASURED:
        tail = peaks[min(len(peaks) - 1, int(GPU_TAIL_QUANTILE * len(peaks)))]
        return max(64.0, tail * GPU_MEM_MARGIN), (f"p{GPU_TAIL_QUANTILE * 100:g} of {len(peaks)} measured "
                                                  f"x{GPU_MEM_MARGIN:g}")
    return float(fallback_mb), f"fallback, {len(peaks)} measured"


def reserve_gpu_mb(plan, unit, default_mb):
    """Device MB reserved for a unit: its measured GPU peak x GPU_MEM_MARGIN, else default_mb (gpu_default_mb)."""
    peak = plan.get(unit, (None, None, None))[2]
    return max(64.0, peak * GPU_MEM_MARGIN) if peak else default_mb


def longest_first(units, plan):
    """Units the plan knows, by measured seconds descending; unknown units first (their length is unknown)."""
    unknown = [u for u in units if u[0] not in plan]
    known = sorted((u for u in units if u[0] in plan), key=lambda u: -plan[u[0]][0])
    return unknown + known


def planned_busy(units, plan, workers):
    """(makespan seconds, busy workers) of the longest-first list schedule, from the plan's seconds (units the plan
    does not know count at the median); memory is left out, so this is the plan's upper bound."""
    known = sorted(p[0] for p in plan.values()) or [1.0]
    median = known[len(known) // 2]
    loads = [0.0] * max(1, workers)
    total = 0.0
    for uname, _ in longest_first(list(units), plan):
        s = plan.get(uname, (median,))[0]
        total += s
        i = loads.index(min(loads))
        loads[i] += s
    makespan = max(loads) if loads else 0.0
    return makespan, (total / makespan if makespan > 0 else 0.0)


class MemoryGate:
    """Admits a unit when its host reservation fits in the free host memory AND (GPU mode) its device reservation fits
    in the GPU budget. A unit larger than a whole budget runs only when nothing else runs. A budget None (no
    /proc/meminfo; no GPU tool, or CPU mode) admits everything on that resource."""

    def __init__(self, budget, gpu_budget=None):
        self.budget, self.gpu_budget = budget, gpu_budget
        self.used = self.gpu_used = 0.0
        self.running = 0
        self.cond = threading.Condition()

    def fits(self, mb, gpu_mb=0.0):
        if self.running == 0:
            return True
        return ((self.budget is None or self.used + mb <= self.budget)
                and (self.gpu_budget is None or self.gpu_used + gpu_mb <= self.gpu_budget))

    def take(self, queue, reserve):
        """Pop and reserve the first queued unit that fits (reserve(unit name) -> (host MB, device MB)); None when
        the queue is empty."""
        with self.cond:
            while True:
                if not queue:
                    return None
                for i, unit in enumerate(queue):
                    mb, gpu_mb = reserve(unit[0])
                    if self.fits(mb, gpu_mb):
                        del queue[i]
                        self.used += mb
                        self.gpu_used += gpu_mb
                        self.running += 1
                        return unit, (mb, gpu_mb)
                self.cond.wait()

    def give(self, held):
        mb, gpu_mb = held
        with self.cond:
            self.used -= mb
            self.gpu_used -= gpu_mb
            self.running -= 1
            self.cond.notify_all()


def plan_workers(args, name, units):
    """(workers, plan, host MB available, note, gpu) of one pool. workers: one per core (--jobs overrides). gpu (GPU
    mode, else None): {info, budget (GPU_MEM_SHARE of the device's free MB, None without a GPU tool), default_mb (the
    reservation of a unit with no measured device peak)}."""
    source = plan_source(args, name)
    plan = load_plan(source) if source else {}
    avail = mem_available_mb()
    workers = args.jobs or cores()
    gpu = None
    gpu_note = ""
    if getattr(args, "gpu", False):
        info = gpu_info()
        default_mb, how = gpu_default_mb(plan, args.gpu_mb_per_worker)
        gpu = dict(info=info, budget=info["free_mb"] * GPU_MEM_SHARE if info else None, default_mb=default_mb)
        measured = sum(1 for u, _ in units if (plan.get(u) or (0, None, None))[2])
        gpu_note = (f"gpu_free_mb={info['free_mb'] if info else 'unknown'} "
                    f"gpu_budget_mb={'%.0f' % gpu['budget'] if info else 'none'} "
                    f"gpu_plan_measured={measured}/{len(units)} gpu_unmeasured_reserve_mb={default_mb:.0f} ({how}) ")
    makespan, busy = planned_busy(units, plan, workers)
    note = (f"workers={workers} cores={cores()} cores_from=[{ALLOCATION.cores()[1]}] mem_available_mb={avail} "
            f"{gpu_note}"
            f"plan={source or 'none'} ({sum(1 for u, _ in units if u in plan)}/{len(units)} units measured) "
            f"planned_busy_workers={busy:.1f} planned_seconds={makespan:.0f}")
    return workers, plan, avail, note, gpu


def run_unit(argv, log, cwd, env, timeout, sampler=None, key=None):
    """Run one unit; returns (rc, status, seconds, peak_rss_mb). rc 124 on timeout. sampler (GpuSampler): the unit's
    process is registered under key while it runs; its device peak is then sampler.peaks.get(key)."""
    start = time.time()
    with open(log, "w") as fh:
        fh.write("+ " + " ".join(argv) + "\n")
        fh.flush()
        try:
            proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                                    start_new_session=True)
        except OSError as exc:
            fh.write(f"could not start: {exc}\n")
            return 127, "error", 0.0, None
        timed_out = []

        def kill():
            timed_out.append(True)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
        if sampler is not None:
            sampler.begin(key, proc.pid)
        timer = threading.Timer(timeout, kill)
        timer.start()
        try:
            _, status, usage = os.wait4(proc.pid, 0)
        finally:
            timer.cancel()
            if sampler is not None:
                sampler.end(proc.pid)
        proc.returncode = os.waitstatus_to_exitcode(status)   # reaped here: Popen must not wait again
    seconds = time.time() - start
    # ru_maxrss: kilobytes on Linux, bytes on macOS
    peak = usage.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
    rc = 124 if timed_out else proc.returncode
    return rc, None, seconds, peak


def safe_name(unit):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", unit)


_SKIP_LINE = re.compile(r"^SKIPPED \[(\d+)\] [^\n]*?: (.*)$", re.M)
_PASSED = re.compile(r"\b(\d+) passed\b")


def skipped_reasons(text):
    """(skipped count, {reason: count}) from pytest's -rs short summary, and whether any test passed."""
    reasons = {}
    for count, reason in _SKIP_LINE.findall(text):
        reasons[reason.strip()] = reasons.get(reason.strip(), 0) + int(count)
    return sum(reasons.values()), reasons, bool(_PASSED.search(text))


def with_faulthandler(argv):
    """argv with -X faulthandler after the interpreter (units run `python -I ...`, which ignores
    PYTHONFAULTHANDLER); None when argv[0] is not a Python interpreter."""
    if not argv or not os.path.basename(argv[0]).startswith("python"):
        return None
    return [argv[0], "-X", "faulthandler"] + list(argv[1:])


_GDB_STOP = re.compile(r"received signal (SIG\w+)")
_GDB_FRAME = re.compile(r"^#(\d+)\s+(.*)$", re.M)
#: frames of the signal delivery itself, skipped to name the frame that faulted or aborted
_GDB_PLUMBING = re.compile(r"libc\.so|__pthread_kill|\braise\b|\babort\b|__GI_|Py_FatalError|fatal_error|"
                           r"faulthandler|_Py_DumpTraceback|libpthread")
_PY_FATAL = re.compile(r"^(Fatal Python error: .*)$", re.M)
_PY_FRAME = re.compile(r'^\s+File "([^"]+)", line (\d+) in (\S+)', re.M)


def top_frames(fault_text, gdb_text):
    """One line: the top native frame (gdb) and the top Python frame (faulthandler)."""
    parts = []
    if gdb_text is not None:
        stop = _GDB_STOP.search(gdb_text)
        if not stop:
            parts.append("gdb: did not reproduce (no signal under gdb)")
        else:
            frames = _GDB_FRAME.findall(gdb_text[stop.end():])
            pick = next(((n, f) for n, f in frames if not _GDB_PLUMBING.search(f)), frames[0] if frames else None)
            parts.append(f"gdb {stop.group(1)} #{pick[0]} {pick[1][:200]}" if pick else f"gdb {stop.group(1)} no frames")
    fatal = _PY_FATAL.search(fault_text or "")
    if fatal:
        frame = _PY_FRAME.search(fault_text[fatal.end():])
        parts.append(f"{fatal.group(1)[:120]}" + (f" at {frame.group(1)}:{frame.group(2)} in {frame.group(3)}"
                                                  if frame else ""))
    elif fault_text is not None:
        parts.append("faulthandler: no fatal error reported on the rerun")
    return " | ".join(parts) or "no trace captured"


def crash_trace(uname, argv, out, cwd, env):
    """Rerun a crashed unit under faulthandler and (when present) gdb; write <out>/crashes/<unit>.txt; return the
    one-line top-frame summary."""
    crashes = Path(out) / "crashes"
    crashes.mkdir(parents=True, exist_ok=True)
    safe = safe_name(uname)
    timeout = CRASH_RERUN_TIMEOUT
    fault_text = gdb_text = None
    sections = []
    fh_argv = with_faulthandler(argv)
    if fh_argv is not None:
        log = crashes / f"{safe}.faulthandler.log"
        rc, _, _, _ = run_unit(fh_argv, log, cwd, env, timeout)
        fault_text = log.read_text(errors="replace")
        sections.append(f"===== rerun under faulthandler: rc={rc}\n{fault_text}")
        log.unlink()
    gdb = shutil.which("gdb")
    if gdb:
        log = crashes / f"{safe}.gdb.log"
        gdb_argv = [gdb, "-q", "-nx", "-batch", "-ex", "set pagination off", "-ex", "set confirm off",
                    "-ex", "handle SIGPIPE SIGUSR1 SIGUSR2 nostop noprint pass",
                    "-ex", "run", "-ex", "bt", "-ex", "thread apply all bt 12", "--args"] + list(argv)
        rc, _, _, _ = run_unit(gdb_argv, log, cwd, env, timeout)
        gdb_text = log.read_text(errors="replace")
        sections.append(f"===== rerun under gdb: rc={rc}\n{gdb_text}")
        log.unlink()
    else:
        sections.append("===== gdb: not on PATH; no native backtrace\n")
    top = top_frames(fault_text, gdb_text)
    (crashes / f"{safe}.txt").write_text(f"unit {uname}\nargv {' '.join(argv)}\ntop {top}\n\n" + "\n".join(sections))
    return top


def run_pool(name, units, args, cwd, env, timeout, ok_codes=(0,), serial=(), environment=None, skips=False,
             check=None, envs=None, mem_scale=None):
    """units: [(unit name, argv)]. Runs the parallel units across the planned workers, then `serial` ones alone.
    envs: {unit: environment} for units that run under their own environment (the adapters step: one per extra and
    side); every other unit runs under ENV.
    environment: {unit: (regex, reason)}; a failing unit whose log matches its regex is status `env`, not failed.
    skips: the units are pytest files run with -rs; a passing file whose every test was skipped is `env`.
    check: check(unit) -> None or a reason; called after a unit that exited ok, a reason turns it `failed` (the
    fast pool: a case whose record's verdict is not ok or n/a).
    mem_scale: {unit: factor} on its host and device reservation, for a unit that runs several processes at once (the
    fast pool: a fit case runs its identical and fast arms together, and its measured peak, ru_maxrss over its
    descendants, is one arm's)."""
    environment = dict(environment or {})
    out = Path(args.out) / name
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    workers, plan, avail, note, gpu = plan_workers(args, name, list(units))
    print(f"{name}: {len(units)} unit(s), {len(serial)} serial; {note}", flush=True)
    results = {}
    skipped = {}
    argv_of = dict(list(units) + list(serial))
    sampler = GpuSampler(gpu["info"]["tool"]).start() if gpu and gpu["info"] else None

    def one(unit):
        uname, argv = unit
        safe = safe_name(uname)
        rc, status, seconds, peak = run_unit(argv, logs / f"{safe}.log", cwd, envs.get(uname, env) if envs else env,
                                             timeout, sampler, uname)
        gpu_peak = sampler.peaks.get(uname) if sampler is not None else None
        status = status or ("timeout" if rc == 124 else "ok" if rc in ok_codes else
                            "crash" if rc < 0 or rc in CRASH_RC else "failed")
        expected = environment.get(uname)
        if status != "ok" and expected is not None:
            text = (logs / f"{safe}.log").read_text(errors="replace")
            if re.search(expected[0], text):
                status = "env"
        if check is not None and status == "ok":
            reason = check(uname)
            if reason:
                status = "failed"
                with open(logs / f"{safe}.log", "a") as fh:
                    fh.write(f"\nSMOKE CHECK FAILED: {reason}\n")
        if skips and status == "ok":
            count, reasons, passed = skipped_reasons((logs / f"{safe}.log").read_text(errors="replace"))
            if count:
                skipped[uname] = (count, reasons, passed)
                if not passed:
                    status = "env"
                    environment[uname] = (None, "; ".join(sorted(reasons))[:300])
        results[uname] = (rc, status, seconds, peak, f"logs/{safe}.log", gpu_peak)
        if status != "ok":
            print(f"  {status.upper()} {uname} rc={rc} ({seconds:.0f}s)", flush=True)

    queue = longest_first(list(units), plan)
    # 10% host headroom for the controller and page cache; the device budget is GPU_MEM_SHARE of its free memory
    gate = MemoryGate(avail * 0.9 if avail else None, gpu["budget"] if gpu else None)

    def reserve(uname):
        k = (mem_scale or {}).get(uname, 1)
        return k * reserve_mb(plan, uname), (k * reserve_gpu_mb(plan, uname, gpu["default_mb"]) if gpu else 0.0)

    def worker():
        while True:
            taken = gate.take(queue, reserve)
            if taken is None:
                return
            unit, held = taken
            try:
                one(unit)
            finally:
                gate.give(held)
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in [pool.submit(worker) for _ in range(workers)]:
            f.result()
    for unit in serial:
        one(unit)
    order = [u for u, _ in list(units) + list(serial)]
    # DEVICE OUT OF MEMORY (lane smoke-gpu-mem-1): a unit that failed or crashed with the device's out-of-memory
    # error ran beside others on a shared GPU. It is rerun ONCE, alone (the pool is drained: nothing else runs), with
    # its first log kept as logs/<unit>.oom-first.log; its row is the alone run's, and RETRIED.tsv and SUMMARY.txt
    # say `retried-alone ok` or `failed`. A unit that fails alone stays failed; any failure without that error is
    # never rerun. A `serial` unit already ran alone: its out-of-memory is its own, and it is not rerun.
    retried = {}
    shared = {u for u, _ in units}
    for u in [u for u in order if u in shared and results[u][1] in ("failed", "crash")
              and device_oom(logs / f"{safe_name(u)}.log")]:
        first = results[u]
        first_log = f"logs/{safe_name(u)}.oom-first.log"
        (logs / f"{safe_name(u)}.log").replace(out / first_log)
        skipped.pop(u, None)
        print(f"  RERUN ALONE {u}: device out of memory beside other units", flush=True)
        one((u, argv_of[u]))
        retried[u] = (first[1], first[0], first_log)
    if sampler is not None:
        sampler.stop()
    wall = time.time() - started
    crashed = [u for u in order if results[u][1] == "crash"]
    tops = {}
    if crashed:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(crashed)))) as pool:
            for u, top in zip(crashed, pool.map(lambda u: crash_trace(u, argv_of[u], args.out, cwd,
                                                                           envs.get(u, env) if envs else env), crashed)):
                tops[u] = top
    with open(out / "results.tsv", "w") as fh:
        fh.write("unit\trc\tstatus\tseconds\tpeak_rss_mb\tpeak_gpu_mb\tlog\n")
        for u in order:
            rc, status, seconds, peak, log, gpu_peak = results[u]
            fh.write(f"{u}\t{rc}\t{status}\t{seconds:.1f}\t{'-' if peak is None else f'{peak:.0f}'}\t"
                     f"{'-' if gpu_peak is None else f'{gpu_peak:.0f}'}\t{log}\n")
    failed = [u for u in order if results[u][1] not in ("ok", "env")]
    if retried:
        outcome = {u: "retried-alone ok" if results[u][1] in ("ok", "env") else f"failed ({results[u][1]} alone)"
                   for u in retried}
        (out / "RETRIED.tsv").write_text("unit\tfirst_status\tfirst_rc\tfirst_log\toutcome\tlog\n" + "".join(
            f"{u}\t{retried[u][0]}\t{retried[u][1]}\t{retried[u][2]}\t{outcome[u]}\t{results[u][4]}\n"
            for u in retried))
    marked = [u for u in order if results[u][1] == "env"]
    (out / "FAILED.txt").write_text("".join(f"{u}\t{results[u][1]}\trc={results[u][0]}\t{results[u][4]}\n"
                                            for u in failed))
    peaks = [results[u][3] for u in order if results[u][3] is not None]
    busy = sum(results[u][2] for u in order) / wall if wall > 0 else 0.0
    rc = 1 if failed or not order else 0
    label = name
    line = (f"{label} rc={rc} units={len(order)} failed={len(failed)} seconds={wall:.0f} "
            f"avg_busy_workers={busy:.1f} peak_rss_mb_max={max(peaks):.0f} {note} "
            f"results={name}/results.tsv" if peaks else
            f"{label} rc={rc} units={len(order)} failed={len(failed)} seconds={wall:.0f} {note}")
    if not order:
        line += " (NO UNITS: nothing ran, which is a failure)"
    summary(args.out, line)
    if sampler is not None:
        gpu_peaks = [results[u][5] for u in order if results[u][5] is not None]
        summary(args.out, f"  {name} gpu memory: "
                + (f"peak_gpu_mb_max={max(gpu_peaks):.0f} " if gpu_peaks else "")
                + sampler.describe(len(gpu_peaks), len(order)) + f" (per unit: {name}/results.tsv peak_gpu_mb)")
    if retried:
        summary(args.out, f"  {name} device out of memory beside other units, rerun once alone: "
                + ", ".join(f"{u} {outcome[u]}" for u in retried) + f" ({name}/RETRIED.tsv)")
    if marked:
        summary(args.out, f"  {name} environment (not failures): "
                + ", ".join(f"{u} ({environment[u][1]})" for u in marked))
    if skipped:
        (out / "ENV.txt").write_text("unit\tskipped\tany_passed\treasons\n" + "".join(
            f"{u}\t{skipped[u][0]}\t{int(skipped[u][2])}\t"
            + " | ".join(f"{n}x {r}" for r, n in sorted(skipped[u][1].items())) + "\n"
            for u in order if u in skipped))
        partial = [u for u in order if u in skipped and skipped[u][2]]
        if partial:
            summary(args.out, f"  {name} files with some tests skipped by environment: {len(partial)} "
                    f"({sum(skipped[u][0] for u in partial)} tests; reasons in {name}/ENV.txt)")
    for u in crashed:
        summary(args.out, f"  {name} crash {u} rc={results[u][0]}: {tops[u]} (crashes/{safe_name(u)}.txt)")
    if failed:
        summary(args.out, f"  {name} failed: " + ", ".join(failed[:200])
                + (f" ... (+{len(failed) - 200}, see {name}/FAILED.txt)" if len(failed) > 200 else ""))
    print(line, flush=True)
    return rc


def summary(out, line):
    with open(Path(out) / "SUMMARY.txt", "a") as fh:
        fh.write(line + "\n")


def empty_dir(out, name):
    """A fresh empty working directory: no source tree on sys.path."""
    d = Path(out) / "_cwd" / name
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


#: what the tests step's children never inherit besides child_env's: a core library chosen from anywhere but the
#: INSTALLED wheel (audit parity-tests, 2026-12-09: the tests step runs python_capi/tests, whose files import the
#: package under test as `mojolearn_capi`; with MOJOLEARN_LIB_DIR unset their conftest takes the installed `mojolearn`,
#: so the wheel's own library is what is qualified). MOJOLEARN_RUNTIME_LIB_DIR stays: the workflow sets it for the
#: core-verify step (verify-smoke.yml), and it names the Mojo runtime of the same build.
INSTALLED_LIB_DROPPED = ("MOJOLEARN_LIB_DIR", "MOJOLEARN_LIB_NAME")


def installed_env(extra=None):
    """child_env without a library override: the installed wheel's own core library is loaded."""
    env = child_env(extra)
    for k in INSTALLED_LIB_DROPPED:
        env.pop(k, None)
    return env


def child_env(extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    env.update(MOJOLEARN_NUMERIC_MODE=NUMERIC_MODE, PYTHONNOUSERSITE="1")
    env.update(extra or {})
    return env


def probe(py, code, cwd):
    p = subprocess.run([py, "-I", "-c", code], capture_output=True, text=True, cwd=cwd, env=child_env())
    if p.returncode != 0:
        raise SystemExit(f"probe failed rc={p.returncode}: {(p.stderr or p.stdout).strip()[-800:]}")
    return p.stdout.strip()


def cmd_imports(args):
    """(a) `import mojolearn` and every public module tools/public_api_surface.py lists in the INSTALLED package."""
    cwd = empty_dir(args.out, "imports")
    pkg = probe(args.python, "import importlib.util as u; print(u.find_spec('mojolearn').submodule_search_locations[0])",
                cwd)
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "public_api_surface.py"), pkg],
                       capture_output=True, text=True)
    mods = sorted({line.split(":", 1)[1] for line in p.stdout.splitlines() if line.startswith("module:")})
    if p.returncode != 0 or not mods:
        summary(args.out, f"imports rc=1 public_api_surface.py rc={p.returncode} listed {len(mods)} modules")
        return 1
    names = ["mojolearn"] + [m if m == "mojolearn" else f"mojolearn.{m}" for m in mods if m != "mojolearn"]
    units = [(n, [args.python, "-I", "-c",
                  f"import importlib, mojolearn; importlib.import_module({n!r}); "
                  f"print({n!r}, 'ok', mojolearn.__version__, mojolearn.vendor())"]) for n in names]
    return run_pool("imports", units, args, cwd, child_env(), args.timeout, environment=IMPORT_ENVIRONMENT)


# (lane verify-in-core, 2026-12-08: the `lanes` pool, the old harness's lanes through mojolearn._identity_break
# with its record checks, lane batches and family loads report, is deleted with that harness; the smoke's verify is
# the core verify, tools/ops/core_verify_column.sh, run by tools/ops/wheel_verify_smoke.sh's core-verify step.)


#: the fast smoke's cases (module docstring FAST SMOKE): run by the venv's interpreter, by path
FAST_TOOL = Path(__file__).resolve().parent / "fast_smoke.py"
#: the marker of a test that asks the fast tier (bindings/pytest.ini): the files a fast smoke's tests step runs
FAST_TIER_MARK = "needs_fast_tier"


def fast_check(jdir):
    """The fast pool's post-check: a case passes only with its record's verdict ok or n/a."""
    def check(case):
        try:
            doc = json.loads((Path(jdir) / f"{case}.json").read_text())
        except (OSError, ValueError) as exc:
            return f"no readable record: {exc}"
        if doc.get("verdict") not in ("ok", "n/a"):
            return f"verdict {doc.get('verdict')!r}: " + "; ".join(doc.get("problems") or [])[:400]
        return None
    return check


def cmd_fast(args):
    """(f) THE FAST SMOKE (SMOKE_NUMERIC_MODE=fast; module docstring FAST SMOKE): tools/ops/fast_smoke.py's cases,
    one process per case, against the INSTALLED wheel. Each family the installed fast tier carries kernels for gets one
    small GPU fit and query in fast and in identical on the harness's light fixture (finite, same shapes, the fast
    binary read back, quality within the case's stated band); each family without fast kernels its by-name refusal;
    the documented refusals once each. Compares no bits and records nothing."""
    if NUMERIC_MODE != "fast":
        summary(args.out, f"fast rc=1 the fast smoke runs under SMOKE_NUMERIC_MODE=fast, not {NUMERIC_MODE!r}")
        return 1
    if not getattr(args, "gpu", False):
        summary(args.out, "fast rc=1 the fast smoke needs a GPU install (SMOKE_SIDE=gpu); a CPU-only install has "
                          "no fast tier")
        return 1
    # (lane leftovers-tools, 2026-12-09: tools/ops/fast_smoke.py is written over the C library; the red-in-words step
    # for its absence went with the gap)
    cwd = empty_dir(args.out, "fast")
    p = subprocess.run([args.python, "-I", str(FAST_TOOL), "list"], capture_output=True, text=True, cwd=cwd,
                       env=child_env())
    try:
        listed = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else None
    except (ValueError, IndexError):
        listed = None
    if listed is None:
        summary(args.out, f"fast rc=1 fast_smoke.py list rc={p.returncode}: {(p.stderr or p.stdout).strip()[-600:]}")
        return 1
    (Path(args.out) / "fast").mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "fast" / "PLAN.json").write_text(json.dumps(listed, indent=1))
    if not listed["fast_bindings"]:
        summary(args.out, f"fast rc=1 this install carries no fast tier (vendor {listed['vendor']}): build the "
                          'wheel with MOJOLEARN_RELEASE_MODES="identical fast"')
        return 1
    jdir = Path(args.out) / "fast" / "json"
    jdir.mkdir(parents=True, exist_ok=True)
    units = [(c["name"], [args.python, "-I", str(FAST_TOOL), "run", c["name"], "--json", str(jdir / f"{c['name']}.json")])
             for c in listed["cases"]]
    # a fit case runs its two arms at once (fast_smoke.py _run_arms): two arms' memory; a refusal case one arm
    rc = run_pool("fast", units, args, cwd, child_env(), args.timeout, check=fast_check(jdir),
                  mem_scale={c["name"]: 2 for c in listed["cases"] if c["expect"] == "fit"})
    fits = [c for c in listed["cases"] if c["expect"] == "fit"]
    refusals = [c for c in listed["cases"] if c["expect"] == "refusal"]
    summary(args.out, f"  fast families with fast kernels, fit in fast and identical: {len(fits)} ("
            + ", ".join(c["family"] for c in fits) + ")")
    summary(args.out, f"  fast refusals asserted: {len(refusals)} (" + ", ".join(c["family"] for c in refusals) + ")")
    others = [c for c in listed["cases"] if c["expect"] not in ("fit", "refusal")]
    if others:
        summary(args.out, "  fast cases not applicable here: " + ", ".join(f"{c['name']} ({c['expect']})" for c in others))
    if listed["uncovered"]:
        summary(args.out, f"  installed fast libraries no fast case reaches on this host: {len(listed['uncovered'])} ("
                + ", ".join(listed["uncovered"]) + "; fast/PLAN.json)")
    return rc


def cmd_tests(args):
    """(d) the pytest files of the tests root against the INSTALLED runtime (python_test_inventory.INSTALLED_BOOTSTRAP),
    one process per file. Tests that need a GPU or an optional dependency skip themselves on this CPU-only
    install, with the reason (-rs); a file of skips only is listed as `env`, never as passed. Under
    SMOKE_NUMERIC_MODE=fast only the files that ask the fast tier (they name the `needs_fast_tier` marker) run: every
    other file is an identical-mode unit the identical smoke runs (module docstring FAST SMOKE)."""
    from python_test_inventory import inventory
    from python_test_inventory import INSTALLED_BOOTSTRAP, serial_files
    root = Path(args.tests_root).resolve()
    files = inventory(root)["pytest"]
    if NUMERIC_MODE == "fast":
        every = len(files)
        files = [f for f in files if FAST_TIER_MARK in f.read_text(errors="replace")]
        summary(args.out, f"  tests under fast: {len(files)} of {every} files ask the fast tier ({FAST_TIER_MARK}); "
                          "the others are identical-mode units of the identical smoke")
    serial = set(serial_files(files))
    cwd = empty_dir(args.out, "tests")

    def argv(path, marker=None):
        return ([args.python, "-I", "-c", INSTALLED_BOOTSTRAP, str(root), "-q", "-rfEs", "--import-mode=importlib",
                 "-p", "no:cacheprovider"] + (["-m", marker] if marker else []) + [str(path)])
    # a file with `serial` tests: its other tests in the parallel pass, the serial ones alone afterwards
    par = [(f.name, argv(f, "not serial" if f in serial else None)) for f in files]
    ser = [(f.name + "::serial", argv(f, "serial")) for f in files if f in serial]
    env = installed_env({"MOJOLEARN_TEST_DURATIONS_DIR": str(Path(args.out).resolve() / "tests" / "durations")})
    par = split_long_files(par, {f.name: f for f in files if f not in serial}, args, argv, cwd, env)
    return run_pool("tests", par, args, cwd, env, args.timeout, ok_codes=(0, PYTEST_NO_TESTS), serial=ser,
                    skips=True)


def split_long_files(par, splittable, args, argv, cwd, env):
    """A file longer than an even share of the pool (sum of planned seconds / workers) would hold one worker after
    the others drain, so it runs as one unit per test (`file.py::test[id]`, collected with --collect-only), which
    spreads it across the workers. Its plan time is the file's row, or the sum of its per-test rows when an earlier
    run split it. A collection that fails or finds fewer than two tests keeps the file as one unit. Files with
    `serial` tests are never split (their serial part already runs alone)."""
    source = plan_source(args, "tests")
    plan = load_plan(source) if source else {}
    if not plan:
        return par

    def planned(name):
        if name in plan:
            return plan[name][0]
        return sum(p[0] for u, p in plan.items() if u.startswith(name + "::")) or None
    total = sum(planned(n) or 0.0 for n, _ in par)
    share = total / max(1, args.jobs or cores())
    long_names = [n for n, _ in par if n in splittable and (planned(n) or 0.0) > share]
    if not long_names:
        return par

    def collect(name):
        path = splittable[name]
        try:
            p = subprocess.run(argv(path)[:-1] + ["--collect-only", "-q", str(path)], capture_output=True,
                               text=True, cwd=cwd, env=env, timeout=600)
        except (OSError, subprocess.SubprocessError):
            return name, []
        ids = [line.split("::", 1)[1] for line in p.stdout.splitlines() if "::" in line and line.strip()
               and not line.startswith(" ")]
        return name, (ids if p.returncode == 0 and len(ids) >= 2 else [])
    with ThreadPoolExecutor(max_workers=max(1, min(len(long_names), args.jobs or cores()))) as pool:
        nodes = dict(pool.map(collect, long_names))
    out = []
    for name, unit_argv in par:
        ids = nodes.get(name)
        if not ids:
            out.append((name, unit_argv))
            continue
        path = splittable[name]
        out.extend((f"{name}::{nid}", argv(f"{path}::{nid}")) for nid in ids)
    split = [n for n in long_names if nodes.get(n)]
    print(f"tests: split into one unit per test (longer than the {share:.0f}s even share): "
          + (", ".join(f"{n} ({len(nodes[n])})" for n in split) or "none"), flush=True)
    return out


#: ADAPTERS (module docstring): every install option (extra) of mojolearn-core that serves an adapter or front-end,
#: installed in its OWN fresh venv exactly as a user installs it (`pip install '<core wheel>[<extra>]' <vendor wheel>`):
#:   modules   the public adapter modules the extra makes importable; each is imported on every side
#:   imports   the top-level packages the extra installs: a test of the extra skipped because one of them could not
#:             be imported FAILS here (the extra is installed), it is never `env`
#:   tests     the adapter's own pytest files (python_capi/tests/framework/, under the --tests-root), one unit per
#:             file and side
#:   checkers  (unit, tools/<file>): the installed-wheel checkers of the front-ends (`--out DIR`), one unit per side
#: Test-only packages (TEST_DEPS) are installed AFTER the import units ran, so a dependency the extra's metadata
#: forgot fails the import instead of being supplied by a test package. The whole-model round trips of the framework
#: adapters: run_torch on every side (tools/check_native_adapters.py: exported models through run_torch, bit for bit
#: import_model; it needs no shipped adapter file), as the release gate's run-torch phase. The torch extra has no
#: adapter module of its own: mojolearn.adapters.torch (torch.ops.mojolearn.train) and the max extra (the MAX
#: operations) were removed on 2026-11-30 (docs/TOMBSTONES.md). mojolearn.adapters.max is now the MAX format converter,
#: with no extra: cmd_adapters runs it as pool adapters-max where MAX is installed in the smoke venv.
#: lane verify-in-core round 3: the SHIPPED package (python_capi/pyproject.toml: extras numpy and test only; its tests
#: python_capi/tests) has no adapter extra and no adapter test file; the entries of the old package's extras (torch,
#: anndata, medimage: bindings/pyproject.toml and bindings/mojolearn/tests, deleted with the old package) are gone
#: (recoverable at 838ad63a2e). An extra the shipped pyproject declares gets its entry here with its tests.
#: lane lost-mechanisms (2026-12-09): python_capi/pyproject.toml declares `torch` and `anndata` again (the old floors);
#: their entries are back, with the installed-wheel checkers that survive (tools/check_anndata_adapter.py,
#: check_mudata_adapter.py). Lane parity-tests (2026-12-09): their old test files are ported to python_capi/tests
#: (the --tests-root of the adapters step), run against the installed package: the AnnData front-end in three files
#: (three parallel units per side), the MuData one, and run_torch's PyTorch admission. No `medimage`: NIfTI and DICOM
#: are the core's own readers now (formats/formats_*.mojo), with no third-party package.
#: The framework adapters' test files live in their own folder under the tests root (python_capi/tests/framework/, its
#: README): the tests step's inventory (tools/python_test_inventory.py, the root's own test_*.py, not its folders)
#: never runs them in the smoke's base venv, where their extras are absent; only this step runs them, with the extra.
FRAMEWORK_TESTS = "framework"
#: the MAX helper's (mojolearn.adapters.max) own test files, run as each extra's are; MAX has no extra, so they run in the
#: smoke's own venv where MAX is installed (pool adapters-max, beside tools/check_max_adapter.py)
MAX_TESTS = (f"{FRAMEWORK_TESTS}/test_max_adapter.py",)
ADAPTER_EXTRAS = {
    # lane onnx-port (2026-12-10): the extra is torch alone (onnx and onnxscript left it: nothing in the package imports
    # them, and test_torch_program_module_admission.py writes its model's bytes itself); the run-torch check exports
    # its modules with torch.onnx.export, so the torch venv gets them as TEST packages (ADAPTER_TORCH_EXPORT_TOOLS)
    "torch": dict(modules=(), imports=("torch",),
                  tests=(f"{FRAMEWORK_TESTS}/test_torch_program_module_admission.py",), checkers=()),
    # one extra for both front-ends: `mojolearn[anndata]` installs anndata and mudata (python_capi/pyproject.toml)
    "anndata": dict(modules=("mojolearn.adapters.anndata", "mojolearn.adapters.mudata"),
                    imports=("anndata", "mudata"),
                    tests=(f"{FRAMEWORK_TESTS}/test_anndata_adapter.py", f"{FRAMEWORK_TESTS}/test_anndata_adapter_graphs.py",
                           f"{FRAMEWORK_TESTS}/test_anndata_adapter_spatial.py",
                           f"{FRAMEWORK_TESTS}/test_mudata_adapter.py"),
                    checkers=(("check-anndata", "check_anndata_adapter.py"), ("check-mudata", "check_mudata_adapter.py"))),
}
#: what the tests and checkers need beyond each extra (pytest pinned like the tests step), installed after the imports
ADAPTER_TEST_DEPS = ("pytest==8.3.5", "numpy")
#: lane onnx-port: torch's own exporter's packages, installed beside the torch extra as test packages (the run-torch
#: check turns PyTorch modules into .onnx files with torch.onnx.export, the caller's step a user takes the same way)
ADAPTER_TORCH_EXPORT_TOOLS = ("onnx>=1.18", "onnxscript>=0.5")
#: an install phase's bound (a CUDA torch is about 3 GB of wheels: the torch download was killed at 900 s on a pod whose
#: PyPI route ran at 160 kB/s, 0.8.66 run i, 2026-11-08; slow is not broken)
ADAPTER_INSTALL_SECONDS = 2400
#: the torch index of the CPU side (the CPU build of the extra's pin, as the test-deps step takes it): the PyPI torch
#: a CPU-only user gets is the CUDA build, about 3 GB the runner does not need to answer the same metadata question
ADAPTER_TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PYPI_SIMPLE = "https://pypi.org/simple"

#: the index torch installs from per vendor: the ROCm build on AMD, as the install guide says; PyPI elsewhere (the CPU
#: side takes ADAPTER_TORCH_CPU_INDEX). Moved here from tools/adapter_gate.py (lane w520-c1, which deleted that second
#: runner of the same checkers).
TORCH_INDEX = {"amd": "https://download.pytorch.org/whl/rocm7.2", "cpu": ADAPTER_TORCH_CPU_INDEX}
#: the device string each vendor's torch build uses on the GPU side (torch-ROCm keeps the cuda device type)
TORCH_DEVICE = {"nvidia": "cuda:0", "amd": "cuda:0", "apple": "mps", "cpu": "cpu"}
#: what every torch unit adds to its environment (a missing MPS kernel is a failure, never a silent CPU fallback)
SMOKE_PHASE_ENV = {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}


def framework_env(vendor, venv, base=None):
    """The environment a process that imports torch from VENV runs with (BASE, default os.environ, is copied, never
    changed). On AMD, LD_LIBRARY_PATH is set to torch/lib FIRST, then the venv's */lib64 and exactly ONE ROCm lib
    dir (2026-10-26, amd-torch-interop): whichever of torch and mojolearn is imported first, the runtime's bare-name
    dlopen then reaches torch's HIP/HSA copies instead of mapping second ones (two HSA runtimes in one process fail
    with "Failed to initialize HSA runtime"). torch/lib exists only once torch is installed, so a caller that hands
    the environment on computes it after the install. Other vendors: BASE unchanged."""
    env = dict(os.environ if base is None else base)
    if vendor == "amd":
        site = str(Path(venv) / "lib" / "python*" / "site-packages")
        env["LD_LIBRARY_PATH"] = ":".join(
            sorted(glob.glob(site + "/torch/lib")) + sorted(glob.glob(site + "/*/lib64"))
            + [next((d for d in ("/opt/rocm-7.2.3/lib", "/opt/rocm-6.4.0/lib") if os.path.isdir(d)), "/opt/rocm/lib")])
    return env


def adapter_vendor(plugin):
    """'nvidia' or 'amd' from the GPU plugin wheel's file name; 'cpu' without one."""
    name = Path(plugin).name if plugin else ""
    return "nvidia" if name.startswith("mojolearn_nvidia") else "amd" if name.startswith("mojolearn_amd") else "cpu"


def adapter_index_args(extra, vendor, plugin=None):
    """The index options of the extra's install: torch from the index of the vendor's torch build (PyPI for CUDA,
    PyTorch's ROCm index for HIP, TORCH_INDEX; the CPU build on a CPU install,
    ADAPTER_TORCH_CPU_INDEX), every other package from PyPI. PLUGIN is accepted for older callers."""
    if extra != "torch":
        return []
    if vendor == "cpu":
        return ["--extra-index-url", ADAPTER_TORCH_CPU_INDEX]
    index = TORCH_INDEX.get(vendor)
    return [] if not index or "pypi.org" in index else ["--index-url", index, "--extra-index-url", PYPI_SIMPLE]


def adapter_venv(root, extra):
    return Path(root) / extra / "venv"


def adapter_install_one(args, extra, vendor):
    """One extra's fresh venv: `pip install '<core>[<extra>]' [<plugin>]`, nothing else (no NumPy, no pytest), so
    a wrong pin or a dependency missing from the extra's metadata fails here or at the import units. Writes
    <out>/adapters/install/<extra>.json {rc, seconds, log}."""
    d = Path(args.out) / "adapters" / "install"
    d.mkdir(parents=True, exist_ok=True)
    venv = adapter_venv(args.venv_root, extra)
    vpy = str(venv / "bin" / "python")
    plugin = [args.plugin_wheel] if args.plugin_wheel else []
    script = " && ".join([
        " ".join(map(_q, [args.python, "-m", "venv", "--clear", str(venv)])),
        " ".join(map(_q, [vpy, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--no-cache-dir",
                          f"{args.core_wheel}[{extra}]", *plugin,
                          *adapter_index_args(extra, vendor, args.plugin_wheel)])),
        " ".join(map(_q, [vpy, "-m", "pip", "list", "--disable-pip-version-check", "--format=freeze"]))])
    rc, _, seconds, _ = run_unit(["bash", "-c", script], d / f"{extra}.log", empty_dir(args.out, "adapters-install"),
                                 child_env(), args.install_seconds)
    rec = dict(extra=extra, rc=rc, seconds=round(seconds, 1), log=f"adapters/install/{extra}.log", python=vpy,
               vendor=vendor)
    (d / f"{extra}.json").write_text(json.dumps(rec) + "\n")
    return rec


def _q(word):
    return "'" + str(word).replace("'", "'\\''") + "'"


def cmd_adapters_install(args):
    """The extras' venvs, all extras at once (network-bound: one thread each, never a core each). Run in the
    background from the start of the smoke, like extras-download; its line is not a verdict step: the `adapters`
    step reads each extra's record and fails an extra whose install failed."""
    vendor = adapter_vendor(args.plugin_wheel)
    extras = [e for e in args.extras.split(",") if e]
    with ThreadPoolExecutor(max_workers=max(1, len(extras))) as pool:
        recs = list(pool.map(lambda e: adapter_install_one(args, e, vendor), extras))
    bad = [r["extra"] for r in recs if r["rc"] != 0]
    summary(args.out, f"adapters-install rc={1 if bad else 0} vendor={vendor} "
                      + " ".join(f"{r['extra']}=rc{r['rc']}/{r['seconds']:.0f}s" for r in recs)
                      + " (the extras' own venvs; judged by the adapters step)")
    return 1 if bad else 0


def adapter_sides(gpu):
    """[(side, env)] the units run on: GPU mode the GPU set and the CPU on request (MOJOLEARN_VENDOR=cpu, the one CPU
    switch, bindings/mojolearn/_backend.py); CPU mode the CPU-only install as it is."""
    return [("gpu", {}), ("cpu", {"MOJOLEARN_VENDOR": "cpu"})] if gpu else [("cpu", {})]


def adapter_import_code(module, side):
    """The import unit: the module imports (GPU side of a GPU install: on a GPU vendor); anything else fails."""
    check = ("\nif mojolearn.vendor() not in ('cuda', 'hip', 'metal'):\n"
             "    raise SystemExit('GPU side ran on vendor ' + mojolearn.vendor())\n") if side == "gpu" else "\n"
    return (f"import importlib, mojolearn\nimportlib.import_module({module!r})\n"
            f"print({module!r}, 'ok', mojolearn.__version__, mojolearn.vendor())" + check)


def _adapter_skip_check(log, imports):
    """None, or why a passing test file of an installed extra still skipped for one of the extra's packages."""
    text = Path(log).read_text(errors="replace")
    for name in imports:
        hit = re.search(rf"^SKIPPED \[\d+\] [^\n]*?: [^\n]*(could not import '{re.escape(name)}'|No module named "
                        rf"'{re.escape(name)}'|{re.escape(name.capitalize())} is unavailable)[^\n]*$", text, re.M)
        if hit:
            return f"skipped for {name}, which this unit's extra installs: {hit.group(0)[:300]}"
    return None


def framework_artifacts(core_wheel, plugin_wheel):
    """THE FRAMEWORK ROWS' artifacts word: the sha256 of the core wheel's and the GPU plugin wheel's sha256 (each read
    once, in 1 MiB pieces), so a row is of exactly these wheels' bytes."""
    import hashlib
    outer = hashlib.sha256()
    for path in (core_wheel, plugin_wheel):
        if not path:
            continue
        inner = hashlib.sha256()
        with open(path, "rb") as fh:
            for piece in iter(lambda: fh.read(1 << 20), b""):  # small-loop(the pieces of one wheel file)
                inner.update(piece)
        outer.update(f"{Path(path).name} {inner.hexdigest()}\n".encode())
    return outer.hexdigest()


def framework_run(out, group_of, artifacts):
    """<out>/framework/ for `verdict_table.py framework --run`: per `<extra>@<side>` its rc (0 when every unit of it is
    `ok`; a unit `env`, every test skipped, is not a pass), its seconds and its units' logs one after the other; the
    artifacts word and the tooling checkout's commit."""
    rows, home = {}, {}
    for pool_name in ("adapters-tests", "adapters-max"):  # (the extras' units, and the MAX helper's)
        res = Path(out) / pool_name
        if (res / "results.tsv").is_file():
            for line in (res / "results.tsv").read_text().splitlines()[1:]:
                cells = line.split("\t")
                if len(cells) >= 7:
                    rows[cells[0]] = cells
                    home[cells[0]] = res
    fw = Path(out) / "framework"
    for sub in ("rc", "seconds", "logs"):
        (fw / sub).mkdir(parents=True, exist_ok=True)
    for name in sorted(set(group_of.values())):
        mine = [u for u, g in group_of.items() if g == name]
        green = all(u in rows and rows[u][2] == "ok" for u in mine)
        seconds = sum(float(rows[u][3]) for u in mine if u in rows)
        (fw / "rc" / name).write_text("0\n" if green else "1\n")
        (fw / "seconds" / name).write_text(f"{seconds:.0f}\n")
        with open(fw / "logs" / f"{name}.log", "w") as fh:
            for u in mine:
                log = home[u] / rows[u][6] if u in rows else Path(out) / "adapters-tests" / "logs" / f"{safe_name(u)}.log"
                status = rows[u][2] if u in rows else "not run"
                fh.write(f"==== {u}: {status}\n")
                fh.write(log.read_text(errors="replace") if log.is_file() else "(no log)\n")
    (fw / "artifacts.sha256").write_text(artifacts + "\n")
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = ""
    (fw / "commit").write_text(commit + "\n")


def cmd_adapters(args):
    """ADAPTERS (module docstring): per extra its own venv (adapters-install, run here when the background one left
    no record), the import units, the test packages, then the adapter's own tests and checkers on every side, then
    the framework round trips (GPU side). Every pool is parallel (run_pool: cores, memory, GPU memory). One verdict
    line `adapters rc=...`; an extra that did not install is a failure, never environment."""
    import verdict_table as VT
    from python_test_inventory import INSTALLED_BOOTSTRAP, serial_files
    vendor = adapter_vendor(args.plugin_wheel)
    extras = [e for e in args.extras.split(",") if e]
    unknown = [e for e in extras if e not in ADAPTER_EXTRAS]
    if unknown:
        summary(args.out, f"adapters rc=1 unknown extras {unknown}; known: {', '.join(ADAPTER_EXTRAS)}")
        return 1
    root = Path(args.tests_root).resolve()
    base = Path(args.out) / "adapters"
    problems = []
    recs = {}
    for extra in extras:
        f = base / "install" / f"{extra}.json"
        recs[extra] = json.loads(f.read_text()) if f.is_file() else None
    missing = [e for e in extras if recs[e] is None]
    if missing:
        with ThreadPoolExecutor(max_workers=len(missing)) as ex:
            for rec in ex.map(lambda e: adapter_install_one(args, e, vendor), missing):
                recs[rec["extra"]] = rec
    ok = [e for e in extras if recs[e]["rc"] == 0]
    problems += [f"{e} did not install (rc={recs[e]['rc']}, {recs[e]['log']})" for e in extras if e not in ok]
    sides = adapter_sides(args.gpu)

    def env_of(extra, side_env):
        env = child_env(side_env)
        if extra == "torch":
            env.update(SMOKE_PHASE_ENV)
            if extra == "torch":
                env["MOJOLEARN_REQUIRE_TORCH"] = "1"
            if vendor == "amd":   # torch/lib first, then one ROCm runtime (framework_env)
                env = framework_env("amd", adapter_venv(args.venv_root, extra), env)
        return env

    def pool(name, units, timeout, envs, check=None, serial=(), pytest_files=False):
        """run_pool with each unit's own environment (envs: extra and side); the plan input is MEMORY_DIR's
        <name>/results.tsv when given, else the committed plan, else none (every unit at MEM_PER_WORKER_MB)."""
        earlier = Path(args.memory_dir) / name / "results.tsv" if args.memory_dir else None
        args.memory_from = str(earlier) if earlier is not None and earlier.is_file() else ""
        return run_pool(name, units, args, empty_dir(args.out, name), child_env(), timeout,
                        ok_codes=(0, PYTEST_NO_TESTS) if pytest_files else (0,), serial=serial, skips=pytest_files,
                        check=check, envs=envs)

    # (1) imports, on the extra alone
    units, envs = [], {}
    for extra in ok:
        spec, vpy = ADAPTER_EXTRAS[extra], recs[extra]["python"]
        for module in spec["modules"]:
            for side, side_env in sides:
                u = f"{extra}:import:{module}@{side}"
                units.append((u, [vpy, "-I", "-c", adapter_import_code(module, side)]))
                envs[u] = env_of(extra, side_env)
    rc_imports = pool("adapters-imports", units, 600, envs) if units else 0
    # (2) the test packages, every extra at once (network-bound)
    def deps(extra):
        log = base / "install" / f"{extra}-test-deps.log"
        rc, _, _, _ = run_unit([recs[extra]["python"], "-m", "pip", "install", "--disable-pip-version-check",
                                "--no-input", "--no-cache-dir", *ADAPTER_TEST_DEPS,
                                *(ADAPTER_TORCH_EXPORT_TOOLS if extra == "torch" else ())], log,
                               empty_dir(args.out, "adapters-install"), child_env(), args.install_seconds)
        return extra, rc
    if ok:
        with ThreadPoolExecutor(max_workers=len(ok)) as ex:
            for extra, rc in ex.map(deps, ok):
                if rc != 0:
                    problems.append(f"{extra}: test packages did not install (rc={rc}, "
                                    f"adapters/install/{extra}-test-deps.log)")
    # (3) the adapter's own tests and checkers, every side; the run_torch round trip on every side. An extra and side
    # whose framework row passed at the key these wheels and the checkout give now is CARRIED: none of its units runs
    # (verdict_table.py THE FRAMEWORK ROWS; --no-carry runs every one)
    artifacts = framework_artifacts(args.core_wheel, args.plugin_wheel)
    names = [f"{e}@{s}" for e in ok for s, _ in sides]
    carried = {} if getattr(args, "no_carry", False) else VT.framework_carried(ROOT, names, artifacts)
    if carried:
        summary(args.out, "  adapters carried (framework rows passed at this key: "
                + "; ".join(f"{n} at {r['ran_sha'][:12]}" for n, r in sorted(carried.items())) + ")")
    units, serial, envs, imports_of, group_of = [], [], {}, {}, {}
    serial_set = set(serial_files([root / t for e in ok for t in ADAPTER_EXTRAS[e]["tests"]
                                   if (root / t).is_file()]))
    for extra in ok:
        spec, vpy = ADAPTER_EXTRAS[extra], recs[extra]["python"]
        for side, side_env in sides:
            if f"{extra}@{side}" in carried:
                continue
            first = len(units), len(serial)
            for t in spec["tests"]:
                path = root / t
                if not path.is_file():
                    problems.append(f"{extra}: test file {t} is not in {root}")
                    continue

                def argv(marker=None, path=path):
                    return ([vpy, "-I", "-c", INSTALLED_BOOTSTRAP, str(root), "-q", "-rfEs", "--import-mode=importlib",
                             "-p", "no:cacheprovider"] + (["-m", marker] if marker else []) + [str(path)])
                u = f"{extra}:{t}@{side}"
                units.append((u, argv("not serial" if path in serial_set else None)))
                envs[u] = env_of(extra, side_env)
                imports_of[u] = spec["imports"]
                if path in serial_set:
                    serial.append((u + "::serial", argv("serial")))
                    envs[u + "::serial"] = envs[u]
                    imports_of[u + "::serial"] = spec["imports"]
            for cname, tool in spec["checkers"]:
                u = f"{extra}:{cname}@{side}"
                units.append((u, [vpy, str(ROOT / "tools" / tool), "--out", str(base / extra / f"{cname}@{side}")]))
                envs[u] = env_of(extra, side_env)
            if extra == "torch":
                u = f"torch:run-torch@{side}"
                device = "cpu" if side == "cpu" else TORCH_DEVICE[vendor]
                units.append((u, [vpy, str(ROOT / "tools" / "check_native_adapters.py"), "--device", device,
                                  "--out", str(base / "torch" / f"run-torch@{side}")]))
                envs[u] = env_of(extra, side_env)
            # every unit of this extra and side is its framework row's (THE FRAMEWORK ROWS)
            for u, _argv in units[first[0]:] + serial[first[1]:]:
                group_of[u] = f"{extra}@{side}"
    logs = Path(args.out) / "adapters-tests" / "logs"

    def check(u):
        return _adapter_skip_check(logs / f"{safe_name(u)}.log", imports_of[u]) if u in imports_of else None
    rc_tests = (pool("adapters-tests", units, args.timeout, envs, check=check, serial=serial, pytest_files=True)
                if units else 0)
    # (4) the MAX format converter (max-converter-1, 2026-11-30; the MAX operations' round trip stays removed): MAX has
    # no extra, so it runs in the smoke's own venv when MAX is installed there, every side; SKIPPED by name otherwise
    rc_max, max_state = 0, "skipped"
    found = subprocess.run([args.python, "-I", "-c", "import importlib.util as u, sys; "
                            "sys.exit(0 if u.find_spec('max') and u.find_spec('max.driver') else 3)"],
                           capture_output=True, timeout=120, env=child_env())
    if found.returncode == 0:
        units, envs = [], {}
        max_names = [f"max@{s}" for s, _ in sides]
        max_carried = {} if getattr(args, "no_carry", False) else VT.framework_carried(ROOT, max_names, artifacts)
        if max_carried:
            summary(args.out, "  adapters carried (framework rows passed at this key: "
                    + "; ".join(f"{n} at {r['ran_sha'][:12]}" for n, r in sorted(max_carried.items())) + ")")
        for side, side_env in sides:
            if f"max@{side}" in max_carried:
                continue
            u = f"max:check-max@{side}"
            units.append((u, [args.python, str(ROOT / "tools" / "check_max_adapter.py"),
                              "--out", str(base / "max" / f"check-max@{side}")]))
            envs[u] = child_env(side_env)
            group_of[u] = f"max@{side}"
            # the MAX helper's own test file (as each extra's: MAX_TESTS), against the smoke venv's installed package
            for t in MAX_TESTS:
                path = root / t
                if not path.is_file():
                    problems.append(f"max: test file {t} is not in {root}")
                    continue
                u = f"max:{t}@{side}"
                units.append((u, [args.python, "-I", "-c", INSTALLED_BOOTSTRAP, str(root), "-q", "-rfEs",
                                  "--import-mode=importlib", "-p", "no:cacheprovider", str(path)]))
                envs[u] = child_env(side_env)
                group_of[u] = f"max@{side}"
        rc_max, max_state = (pool("adapters-max", units, args.timeout, envs, pytest_files=True), "ran") if units \
            else (0, "carried")
    else:
        summary(args.out, "  adapters max: SKIPPED: MAX is not importable in the smoke venv (MAX is optional: "
                          "never installed or required); the MAX converter check (tools/check_max_adapter.py) and "
                          f"the MAX helper's tests ({', '.join(MAX_TESTS)}) did not run")
    if group_of:
        framework_run(args.out, group_of, artifacts)
    bad = [n for n, rc in (("adapters-imports", rc_imports), ("adapters-tests", rc_tests),
                           ("adapters-max", rc_max)) if rc != 0]
    rc = 1 if bad or problems else 0
    summary(args.out, f"adapters rc={rc} extras={','.join(extras)} vendor={vendor} "
                      f"sides={','.join(s for s, _ in sides)} installed={','.join(ok) or 'none'} "
                      f"max={max_state} failed_pools={','.join(bad) or 'none'}")
    for p in problems:
        summary(args.out, f"  adapters problem: {p}")
    print(f"adapters rc={rc}", flush=True)
    return rc


# (lane verify-in-core, 2026-12-08: the `frames` pool, tools/ops/python_frames_census.py over the old package's verify
# fixtures and harness lanes, and the old `verify --tamper-test` OWED acceptance (--accept-owed) are deleted with the
# old verify.)


def cmd_step(args):
    """One command, its full output in <out>/<name>.log and one SUMMARY.txt line."""
    argv = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    cwd = args.cwd or empty_dir(args.out, args.name)
    rc, _, seconds, peak = run_unit(argv, Path(args.out) / f"{args.name}.log", cwd, child_env(), args.timeout)
    # --expect-rc N (default 0): the command's documented answer for this run is exit N (verify's refusal of a fast
    # process is exit 3); that exit reads rc=0 and any other one fails, with the command's own exit kept on the line.
    expect = args.expect_rc
    verdict = 0 if rc == expect else (rc if rc != 0 else 1)
    shown = f" exit={rc} expected_exit={expect}" if expect != 0 else ""
    summary(args.out, f"{args.name} rc={verdict}{shown} seconds={seconds:.0f} peak_rss_mb={peak:.0f} "
                      f"log={args.name}.log")
    if rc in CRASH_RC:
        top = crash_trace(args.name, argv, args.out, cwd, child_env())
        summary(args.out, f"  {args.name} crash rc={rc}: {top} (crashes/{safe_name(args.name)}.txt)")
    print(f"{args.name} rc={verdict}", flush=True)
    return verdict


def cmd_plan(args):
    """The header lines: the allocation (cores, memory) and, in GPU mode, the GPU (name, driver, memory) and the
    worker plan (one worker per core; units admitted by measured host and device memory, module docstring GPU
    MEMORY)."""
    w = args.jobs or cores()
    lines = [f"# allocation cores={cores()} mem_available_mb={mem_available_mb()}",
             f"# numeric mode {NUMERIC_MODE} (SMOKE_NUMERIC_MODE; every unit's MOJOLEARN_NUMERIC_MODE)"]
    if args.gpu:
        info = gpu_info()
        if info:
            lines.append(f"# gpu {info['name']} driver={info['driver']} memory_mb={info['total_mb']} "
                         f"free_mb={info['free_mb']} ({info['tool']})")
        else:
            lines.append("# gpu none found (no nvidia-smi or rocm-smi answer): GPU mode plans on cores and host "
                         "memory alone")
        budget = f"{info['free_mb'] * GPU_MEM_SHARE:.0f}" if info else "?"
        lines.append(f"# parallel plan: {w} worker(s) per pool (the core allocation); a unit starts when its measured "
                     f"peak RSS x{MEM_MARGIN:g} fits in the free host memory AND its measured peak device memory "
                     f"x{GPU_MEM_MARGIN:g} fits in the device budget {budget} MB (free x {GPU_MEM_SHARE:g}); a unit "
                     f"with no measured device peak reserves the p{GPU_TAIL_QUANTILE * 100:g} of the pool's measured "
                     f"peaks x{GPU_MEM_MARGIN:g}, or {args.gpu_mb_per_worker} MB while fewer than "
                     f"{GPU_TAIL_MIN_MEASURED} are measured; a unit that fails with the device's out-of-memory error "
                     "is rerun once alone at the end of the pool")
    else:
        lines.append(f"# parallel plan: {w} worker(s) per pool (the core allocation); each pool admits units by "
                     "measured RSS")
    print("\n".join(lines))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    gpu_mb = int(os.environ.get("SMOKE_GPU_MB_PER_WORKER") or GPU_MEM_PER_WORKER_MB)
    p = sub.add_parser("plan")
    p.set_defaults(func=cmd_plan, out="")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--jobs", type=int, default=0)
    p.add_argument("--gpu-mb-per-worker", type=int, default=gpu_mb)
    # ADAPTERS (module docstring): adapters-install builds every extra's venv (run in the background by the shell),
    # adapters runs the units in them
    for name, fn in (("adapters-install", cmd_adapters_install), ("adapters", cmd_adapters)):
        p = sub.add_parser(name)
        p.set_defaults(func=fn, memory_from="")
        p.add_argument("--out", required=True)
        p.add_argument("--python", required=True, help="the interpreter that makes the extras' venvs (the smoke's)")
        p.add_argument("--core-wheel", required=True, help="the mojolearn-core wheel file, installed with [<extra>]")
        p.add_argument("--plugin-wheel", default="", help="GPU mode: the one GPU plugin wheel installed beside it")
        p.add_argument("--venv-root", required=True, help="one venv per extra under <root>/<extra>/venv")
        p.add_argument("--extras", default=",".join(ADAPTER_EXTRAS),
                       help="comma list of extras (default %(default)s)")
        p.add_argument("--install-seconds", type=float, default=ADAPTER_INSTALL_SECONDS)
        p.add_argument("--gpu", action="store_true", help="GPU mode: units on the GPU side and on the CPU on request")
        p.add_argument("--gpu-mb-per-worker", type=int, default=gpu_mb)
        p.add_argument("--jobs", type=int, default=0, help="workers (default: planned from cores and memory)")
        p.add_argument("--timeout", type=float, default=1800, help="seconds per unit (default %(default)s)")
        p.add_argument("--memory-dir", default="", help="an earlier smoke OUT: plan each adapters pool from its "
                       "<pool>/results.tsv")
        if name == "adapters":
            p.add_argument("--tests-root", required=True)
            p.add_argument("--no-carry", action="store_true",
                           help="run every extra and side, even one whose framework row passed at this key")
    for name, fn, timeout in (("imports", cmd_imports, 300), ("fast", cmd_fast, 900), ("tests", cmd_tests, 1800),
                              ("step", cmd_step, 1800)):
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        p.add_argument("--out", required=True)
        p.add_argument("--gpu", action="store_true", help="GPU mode (module docstring): the install holds a GPU "
                       "plugin; lanes run both sides; units admitted by their measured device memory too")
        p.add_argument("--gpu-mb-per-worker", type=int, default=gpu_mb,
                       help="GPU mode: device MB reserved for a unit with no measured GPU peak while the plan holds "
                       "fewer than GPU_TAIL_MIN_MEASURED measured (default %(default)s, SMOKE_GPU_MB_PER_WORKER)")
        p.add_argument("--timeout", type=float, default=timeout, help="seconds per unit (default %(default)s)")
        if name == "step":
            p.add_argument("--name", required=True)
            p.add_argument("--cwd", default="")
            p.add_argument("--expect-rc", type=int, default=0,
                           help="the command's expected exit for this run (default 0); it reads rc=0")
            p.add_argument("cmd", nargs=argparse.REMAINDER)
            continue
        p.add_argument("--python", required=True, help="the venv's python, holding the installed wheel")
        p.add_argument("--jobs", type=int, default=0, help="workers (default: planned from cores and memory)")
        p.add_argument("--memory-from", default="", help="an earlier run's <pool>/results.tsv: the plan input "
                       "(seconds, peak RSS and peak GPU memory per unit); default "
                       "tools/ops/wheel_verify_smoke_plan/<pool>.gpu.tsv in GPU mode, else <pool>.tsv")
        if name == "tests":
            p.add_argument("--tests-root", required=True)
    args = ap.parse_args(argv)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
