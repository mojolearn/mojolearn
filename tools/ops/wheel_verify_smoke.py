#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The unit pools of tools/ops/wheel_verify_smoke.sh: does verify still run and do the Python boundaries still work,
from a BUILT wheel installed in a venv, run from an empty directory. NOT the identity verification: it compares
nothing across vendors, records nothing and never replaces the release's one verification.

    wheel_verify_smoke.py imports --python PY --out DIR      every public module, one process per module
    wheel_verify_smoke.py lanes   --python PY --out DIR      every CPU lane of verify's harness, a batch of lanes per
                                                             process, one record per lane (--lane-batch 1: one
                                                             process per lane)
    wheel_verify_smoke.py tests   --python PY --out DIR --tests-root bindings/mojolearn/tests
                                                             the Python tests, one process per test file
    wheel_verify_smoke.py frames  --python PY --out DIR      the Python frames census (tools/ops/python_frames_census.py):
                                                             the Python that runs inside every public call, one process
                                                             per public class and per harness lane; REPORTS, GATES NOTHING
    wheel_verify_smoke.py fast    --python PY --out DIR --gpu
                                                             SMOKE_NUMERIC_MODE=fast: what fast promises
                                                             (tools/ops/fast_smoke.py), one process per case
    wheel_verify_smoke.py adapters-install --python PY --out DIR --core-wheel W [--plugin-wheel P] --venv-root R
                                                             every extra's own venv (`pip install 'W[<extra>]' P`)
    wheel_verify_smoke.py adapters --python PY --out DIR --core-wheel W [--plugin-wheel P] --venv-root R
                                   --tests-root bindings/mojolearn/tests
                                                             every adapter with its extra (ADAPTERS below)
    wheel_verify_smoke.py step    --out DIR --name N -- CMD  one command, logged, its rc in SUMMARY.txt
    wheel_verify_smoke.py plan    [--gpu]                    the allocation and parallel plan header lines

GPU MODE (--gpu on imports/lanes/tests/plan; tools/ops/wheel_verify_smoke.sh SMOKE_SIDE=gpu; Andrew 2026-11-25: the
smoke runs on the GPU side too, after every build): the install holds the core wheel and one GPU plugin wheel, and
every lane runs BOTH sides in its one process (`--side both`, the GPU column to <lane>.gpu.json and the CPU column to
<lane>.cpu.json, `--require-backend` the installation's own vendor, never cpu). A refused part on EITHER side fails
the lane, exactly as a refused CPU part does in CPU mode; a side a lane declares it does not have (`_one_sided`,
registry ONE_SIDED) reads N/A in its record and is never a failure. The worker count is the core allocation; every
unit holds its own device context, so the GPU's memory is planned per unit (PARALLEL PLAN, GPU MEMORY).
NO LANE IS HIDDEN: a batch of lanes shares a process (LANE BATCHES, at `batch_argv`), and every lane of a batch
that did not finish clean (a crash, a timeout, a refusal) is run again ALONE in its own process, so no crash stops
the others and every failure is attributed to its lane (there is no consecutive-crash stop here, unlike `verify
--all`'s in bindings/mojolearn/_verify_all.py); after the pools every listed lane's record is read back, and a lane
with no record for a side it should have, no cells, a REFUSED cell, or a cell whose error says "not run after
interruption" is a failure, whatever its exit code. lanes/SIDES.tsv lists each lane's state per side; the step's
`lanes rc=` line is written after the lone reruns (the batch pool's own line is `lane-batches rc=`).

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
MOJOLEARN_NUMERIC_MODE=<mode>. `verify` itself makes the identity claim of identical only and refuses a fast process
with exit 3 (bindings/mojolearn/_verify.py EXIT_REFUSED_FAST); the shell's selftest step expects that refusal under fast
(`step --expect-rc 3`). The `plan` header names the mode. Under identical nothing here changes.

FAST SMOKE (SMOKE_NUMERIC_MODE=fast, a GPU wheel built with MOJOLEARN_RELEASE_MODES="identical fast"; lane
fast-tier-fix-1, 2026-11-29): it asks what `fast` promises and nothing else. The `fast` pool runs
tools/ops/fast_smoke.py's cases, one process per case: for every family the installed fast tier carries kernels for,
one small GPU fit and query in fast and in identical on the harness's light fixture, judged on finite results of the
identical arm's shapes, the fast binary read back and quality within the case's stated band (never on bits); for
every family without fast kernels the by-name refusal; the documented refusals (device='cpu', a fast model on the
host, digest_) once each (verify's is the selftest step). <out>/fast/PLAN.json lists the install's fast bindings,
the cases and the bindings no case covers (also on a SUMMARY.txt line). The identical-mode lanes are NOT run under fast
(the shell leaves `lanes` out of the fast STEPS: they are covered by the identical smoke), and the tests step runs only
the test files that ask the fast tier (they name the `needs_fast_tier` marker, bindings/pytest.ini); their
identical-only tests skip in a fast process by the `needs_identical_process` marker. The pool's committed plan input,
wheel_verify_smoke_plan/fast.tsv, holds per fit case the measured seconds and peak RSS of the lane on the same fixture
in the identical L40S smoke of 5bf639d398 (both sides in one process, as a case's two arms are); the refusal cases
are unmeasured and start first. Parallel as every pool: one worker per core, each case admitted by its measured host
and device memory (GPU MEMORY).

ADAPTERS (lane adapter-smoke-1, 2026-11-30; AGENTS.md "Framework adapters are the same API in another format": an
adapter is qualified by loading and running from the INSTALLED wheel): every adapter and front-end is exercised in the
environment its own install option gives, never in the smoke's main venv (core + NumPy + test packages, where the
imports step lists them as environment). Per extra of ADAPTER_EXTRAS (torch, anndata, medimage):
  install   `adapters-install` (the shell starts it in the background at once; the extras in parallel, network-bound):
            a fresh venv and `pip install '<core wheel>[<extra>]' [<GPU plugin wheel>]` and nothing else, torch from
            the vendor's index (adapter_gate.TORCH_INDEX: PyPI CUDA on NVIDIA, PyTorch's ROCm index on AMD; the CPU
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
#: the harness's error prefix for a cell a stopped sweep never ran (bindings/mojolearn/_verify_all.py)
NOT_RUN = "not run after interruption"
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
#: - adapters.anndata / adapters.mudata / adapters.medimage: optional dependencies
#:   (`mojolearn[anndata]`, which installs anndata and mudata, and
#:   `mojolearn[medimage]`) that the smoke venv does not install; the adapter refuses by name. Each is imported and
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
    # the medical image front-end (med-image-io-1, 2026-11-28): optional `mojolearn[medimage]`, refused by name
    "mojolearn.adapters.medimage": (r"ImportError: mojolearn\.adapters\.medimage needs nibabel and pydicom\.",
                                    "optional dependency nibabel or pydicom absent"),
}


def _allocation():
    """tools/ops/allocation.py of this tree (lane old-python-tools moved it out of the old package), loaded by path;
    bindings/mojolearn/_allocation.py, its byte copy, only until that move is merged into this tree."""
    import importlib.util
    path = ROOT / "tools" / "ops" / "allocation.py"
    if not path.exists():
        path = ROOT / "bindings" / "mojolearn" / "_allocation.py"
    spec = importlib.util.spec_from_file_location("mojolearn_allocation_by_path", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ALLOCATION = _allocation()


def cores():
    """The cores of this allocation from the one allocation function (bindings/mojolearn/_allocation.py `cores`: the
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


def plan_workers(args, name, units, plan_map=None):
    """(workers, plan, host MB available, note, gpu) of one pool. workers: one per core (--jobs overrides). gpu (GPU
    mode, else None): {info, budget (GPU_MEM_SHARE of the device's free MB, None without a GPU tool), default_mb (the
    reservation of a unit with no measured device peak)}. plan_map: plan -> the plan of these units, when the units
    are not the plan's own (lane batches)."""
    source = plan_source(args, name)
    plan = load_plan(source) if source else {}
    if plan_map is not None:
        plan = plan_map(plan)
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
             check=None, envs=None, plan_map=None, plan_name=None, crash_traces=True, summary_name=None):
    """units: [(unit name, argv)]. Runs the parallel units across the planned workers, then `serial` ones alone.
    envs: {unit: environment} for units that run under their own environment (the adapters step: one per extra and
    side); every other unit runs under ENV.
    environment: {unit: (regex, reason)}; a failing unit whose log matches its regex is status `env`, not failed.
    skips: the units are pytest files run with -rs; a passing file whose every test was skipped is `env`.
    check: check(unit) -> None or a reason; called after a unit that exited ok, a reason turns it `failed` (the
    lanes pool: a lane whose record is missing a side, or holds a refused or never-run cell).
    plan_map / plan_name: the plan input of pool `plan_name` (default `name`) mapped to these units (lane batches).
    crash_traces: rerun a crashed unit under faulthandler and gdb (False for a lane batch: its lanes are rerun alone,
    and a crashed lane's trace is taken then).
    summary_name: the pool's SUMMARY.txt line starts `<summary_name> rc=` (default `name`): the lane batches' line is
    `lane-batches rc=`, and the lanes step's verdict line `lanes rc=` is written after the lone reruns."""
    environment = dict(environment or {})
    out = Path(args.out) / name
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    workers, plan, avail, note, gpu = plan_workers(args, plan_name or name, list(units), plan_map)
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
        return reserve_mb(plan, uname), (reserve_gpu_mb(plan, uname, gpu["default_mb"]) if gpu else 0.0)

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
    if crashed and not crash_traces:
        tops = {u: "not traced: a lane batch; its lanes are rerun alone and traced there" for u in crashed}
    elif crashed:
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
    label = summary_name or name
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


def lane_files(jdir, lane, gpu):
    """{side: the lane's record path} of one lane unit: CPU mode one CPU record, GPU mode both sides."""
    jdir = Path(jdir)
    if gpu:
        return {"gpu": jdir / f"{lane}.gpu.json", "cpu": jdir / f"{lane}.cpu.json"}
    return {"cpu": jdir / f"{lane}.json"}


def side_state(path, declared=None, side=None, lane=None, properties=None):
    """Classify a side from the training verdict and every probe verdict present in its record."""
    from verify_surface_index import stable_digest

    try:
        doc = json.loads(Path(path).read_text())
    except OSError:
        return "missing", "no record written"
    except ValueError as exc:
        return "missing", f"record unreadable: {exc}"
    cells = doc.get("cells") if isinstance(doc, dict) else None
    if not isinstance(cells, dict) or not cells:
        return "missing", "record holds no cells"
    if lane is not None:
        if doc.get("complete") is not True:
            return "invalid", "record did not finish"
        if doc.get("side") != side or set(cells) != {lane + "/base"}:
            return "invalid", f"expected the {side} record for {lane}/base"
        if doc.get("mode") != "identical" or doc.get("repeats") != 1:
            return "invalid", "expected one identical-mode smoke fit"
        collected = doc.get("parts_collected")
        if not isinstance(collected, list) or not all(isinstance(part, str) for part in collected):
            return "invalid", "invalid collected probe list"
        if properties is not None and (collected != sorted(properties)
                                       or doc.get("parts_omitted") != ["batch", "rlpair"]
                                       or doc.get("partial_column") is not True):
            return "invalid", "record does not contain the property probes requested from the installed harness"
    applicable = False
    na_detail = ""
    reasons = set()
    for key, cell in cells.items():
        if not isinstance(cell, dict) or "verdict" not in cell:
            return "invalid", f"{key}: missing cell verdict"
        if declared is not None and not declared.get(side) and cell["verdict"] == "N/A":
            return "invalid", f"{key}: expected a computed result on the {side} side"
        error = cell.get("error")
        if NOT_RUN in str(error):
            return "not-run", f"{key}: {str(error)[:240]}"
        for part, verdict in cell.items():
            if part != "verdict" and not part.endswith("_verdict"):
                continue
            if verdict in ("STABLE", "N/A"):
                field = "hashes" if part == "verdict" else part.removesuffix("_verdict")
                values = cell.get(field)
                if not isinstance(values, list) or not values:
                    return "invalid", f"{key} {part}: missing {field} values"
                if lane is not None and len(values) != 1:
                    return "invalid", f"{key} {part}: expected one result"
                if verdict == "STABLE":
                    if not stable_digest(cell, "train" if part == "verdict" else field):
                        return "invalid", f"{key} {part}: invalid or inconsistent digest"
                    applicable = True
                else:
                    if not all(isinstance(v, str) and v.startswith("n/a:") for v in values):
                        return "invalid", f"{key} {part}: missing N/A reason"
                    reasons.update(values)
                    na_detail = values[0][:160]
                continue
            if verdict == "REFUSED":
                detail = cell.get(part.removesuffix("_verdict") + "_error") or cell.get("probe_error") or error
                return "refused", f"{key} {part}: {str(detail or verdict)[:240]}"
            if verdict in ("DIVERGENT", "MOVED", "RELOAD-MOVED", "BATCH_MOVED", "RLPAIR_MOVED"):
                return "divergent", f"{key} {part}: {verdict} {str(cell.get('oracle_errors', ''))[:240]}".rstrip()
            return "invalid", f"{key} {part}: unexpected verdict {verdict!r}"
        if cell.get("oracle_errors"):
            return "divergent", f"{key}: {str(cell['oracle_errors'])[:240]}"
        for field, detail in cell.items():
            if (field == "error" or field.endswith("_error")) and detail:
                return "refused", f"{key} {field}: {str(detail)[:240]}"
        if lane is not None:
            for part in ("infer", "model", "batch", *collected):
                if part + "_verdict" not in cell:
                    return "invalid", f"{key}: missing {part} verdict"
    if declared is not None:
        reason = declared.get(side)
        if reason and (applicable or reasons != {reason}):
            return "invalid", f"expected the installed harness to report {reason}"
        if not reason and not applicable:
            return "invalid", f"applicable side produced only N/A values: {na_detail}"
    if not applicable:
        return "n/a", na_detail
    return "ok", ""


def lane_check(jdir, gpu, declarations=None, properties=None):
    """The lanes pool's post-check (run_pool check=): a lane fails when any side it should have is not ok or n/a."""
    def check(lane):
        bad = []
        for side, path in lane_files(jdir, lane, gpu).items():
            state, detail = side_state(path, declarations[lane] if declarations is not None else None,
                                       side, lane, properties)
            if state not in ("ok", "n/a"):
                bad.append(f"{side} side {state}: {detail}")
        return "; ".join(bad) or None
    return check


def sides_report(out, jdir, lanes, gpu, declarations=None, properties=None):
    """lanes/SIDES.tsv (lane, side, state, detail) and one SUMMARY.txt line of counts per side: the lanes that never
    ran on a side are named here as failures, never left out."""
    rows, counts = [], {}
    for lane in lanes:
        for side, path in lane_files(jdir, lane, gpu).items():
            state, detail = side_state(path, declarations[lane] if declarations is not None else None,
                                       side, lane, properties)
            rows.append((lane, side, state, detail))
            counts.setdefault(side, {}).setdefault(state, 0)
            counts[side][state] += 1
    (Path(out) / "lanes" / "SIDES.tsv").write_text("lane\tside\tstate\tdetail\n" + "".join(
        "\t".join((lane, side, state, detail.replace("\t", " ").replace("\n", " "))) + "\n"
        for lane, side, state, detail in rows))
    order = ("ok", "n/a", "refused", "not-run", "missing", "divergent", "invalid")
    summary(out, "  lanes sides: " + "; ".join(
        f"{side} " + " ".join(f"{s}={counts[side].get(s, 0)}" for s in order) for side in sorted(counts, reverse=True))
            + " (lanes/SIDES.tsv)")
    return rows


def lane_argv(python, lane, jdir, gpu, vendor):
    """One lane unit: the harness on the base fixture, one fit per cell, refusals fail the process. GPU mode: both
    sides in this one process, --require-backend the installation's vendor (never cpu)."""
    files = lane_files(jdir, lane, gpu)
    argv = [python, "-I", "-m", "mojolearn._identity_break", "--lanes", lane, "--fixtures", "base", "--repeats", "1"]
    if gpu:
        argv += ["--side", "both", "--require-backend", vendor, "--json", str(files["gpu"]),
                 "--cpu-json", str(files["cpu"])]
    else:
        argv += ["--require-backend", "cpu", "--json", str(files["cpu"])]
    # REMOVED (lane fast-tier-fix-1, 2026-11-29): `--allow-fast` under SMOKE_NUMERIC_MODE=fast. The lanes are
    # identical-mode units (their records must read one identical-mode fit, `side_state`), so a fast run of them
    # could only read `invalid`; the fast smoke asks its own cases (`cmd_fast`) and `cmd_lanes` refuses fast.
    return argv + ["--fail-on-refused", "--no-batch", "--no-rlpair"]


#: LANE BATCHES (lane verify-speed-1, 2026-11-30). The L40S smoke of 79542eaaa0 ran 1,107 lane processes in 14,603
#: process-seconds; their cells took 1,538. Every lane process paid about LANE_FIXED_SECONDS before and between its
#: sides whatever it computed (x-huber: 10.2 s for 0.32 s of cells), so the pool now runs a batch of lanes per
#: process with the harness's `--record-per-lane` (each lane's records exactly as the lane alone writes them), and
#: reruns ALONE every lane of a batch that did not finish clean (`batch_reruns`), so a crash, a hang or a refusal is
#: still attributed to its lane by the per-lane form. `--lane-batch 1` (SMOKE_LANE_BATCH=1) is the per-lane form.
LANE_FIXED_SECONDS = 10.0
#: a lane's planned seconds above which it runs alone (nlme: 96 s), so no batch carries a long lane's tail
LANE_ALONE_SECONDS = 60.0
#: the most lanes one process runs
LANE_BATCH_MAX = 24
#: memory reserved per extra lane of a batch beyond its largest member's measured peak (MB). NOT MEASURED: the
#: batch's peak RSS lands in lanes/results.tsv, and lanes/LANE_SECONDS.tsv keeps the per-lane seconds.
LANE_BATCH_GROWTH_MB = 256
#: batches per worker the size aims at, so longest-first scheduling can balance the workers
LANE_BATCHES_PER_WORKER = 4


def batch_argv(python, lanes, jdir, gpu, vendor):
    """One lane batch: lane_argv's command for every lane in `lanes`, in one process, one record per lane
    (`--record-per-lane`, `{lane}` in the record paths)."""
    argv = lane_argv(python, "{lane}", jdir, gpu, vendor)
    argv[argv.index("--lanes") + 1] = ",".join(lanes)
    return argv + ["--record-per-lane"]


def lane_batch_size(args, lanes, plan, workers, avail):
    """Lanes per process: --lane-batch when given, else the smallest of LANE_BATCH_MAX, the size that leaves
    LANE_BATCHES_PER_WORKER batches per worker, and what a worker's share of the available memory holds at the
    largest measured lane peak plus LANE_BATCH_GROWTH_MB per further lane."""
    if getattr(args, "lane_batch", 0):
        return max(1, args.lane_batch)
    balance = -(-len(lanes) // max(1, workers * LANE_BATCHES_PER_WORKER))
    peaks = [plan[n][1] for n in lanes if n in plan and plan[n][1]]
    biggest = max(peaks) * MEM_MARGIN if peaks else float(MEM_PER_WORKER_MB)
    by_memory = LANE_BATCH_MAX
    if avail:
        share = avail * 0.9 / max(1, workers)
        by_memory = 1 + int(max(0.0, share - biggest) // LANE_BATCH_GROWTH_MB)
    return max(1, min(LANE_BATCH_MAX, balance, by_memory))


def declared_batch_keys(lanes, path=None):
    """{lane: batch key} for every lane bindings/lane_tests/*.json (or the map's `lane_tests`) DECLARES:
    `declared:<families>`.
    Lane post090-verify-split-1 (2026-12-01): a record of several lanes holds the loads of their one process, and
    tools/release_families.py `check --records` judges each declared lane's record against its own declaration, so a
    batch holds lanes of one declared set only (`lane_batches` groups by this key), and a declared lane never shares a
    process with a lane of another set. An undeclared lane keeps its fragment key. A file that cannot be read declares
    nothing (the batches are what they were)."""
    declared = {}
    sources = [Path(path)] if path else [ROOT / "bindings" / "release_families.json"] + sorted(
        (ROOT / "bindings" / "lane_tests").glob("*.json"))
    for src in sources:              # the map's own `lane_tests` and bindings/lane_tests/*.json
        try:
            doc = json.loads(src.read_text())
        except (OSError, ValueError):
            continue
        declared.update(doc.get("lane_tests") or {} if src.name == "release_families.json" else doc)
    out = {}
    for lane, value in declared.items():
        if lane in lanes and isinstance(value, (str, list)):
            out[lane] = "declared:" + "+".join(sorted([value] if isinstance(value, str) else value))
    return out


def lane_batches(lanes, families, plan, size, cap_seconds):
    """[[lane, ...]]: the lanes in family order (a family's lanes share a process, so its bindings load once),
    registry order within a family; a lane planned above LANE_ALONE_SECONDS alone; a batch closes at `size` lanes
    or when its planned cell seconds would pass cap_seconds (a third of the unit timeout), and where a declared set
    begins or ends (`declared_batch_keys`: a batch never mixes a declared lane with a lane of another key)."""
    order = {n: i for i, n in enumerate(lanes)}
    first = {}
    for n in lanes:
        first.setdefault(families.get(n, ""), order[n])
    ordered = sorted(lanes, key=lambda n: (first[families.get(n, "")], order[n]))
    batches, current, seconds = [], [], 0.0
    for n in ordered:
        planned = plan.get(n, (LANE_FIXED_SECONDS, None))[0]
        if planned > LANE_ALONE_SECONDS:
            batches.append([n])
            continue
        work = max(0.5, planned - LANE_FIXED_SECONDS)
        key, last = families.get(n, ""), families.get(current[-1], "") if current else ""
        border = current and key != last and (key.startswith("declared:") or last.startswith("declared:"))
        if current and (len(current) >= size or seconds + work > cap_seconds or border):
            batches.append(current)
            current, seconds = [], 0.0
        current.append(n)
        seconds += work
    if current:
        batches.append(current)
    return batches


def batch_plan(batches, names):
    """plan -> the plan of the batch units: seconds LANE_FIXED_SECONDS plus each member's planned seconds above it
    (at least 0.5), host and device peaks the largest member's plus LANE_BATCH_GROWTH_MB per further member; a batch none of whose
    lanes is measured is left out (unknown units start first)."""
    def mapped(plan):
        out = {}
        for name, members in zip(names, batches):
            known = [plan[n] for n in members if n in plan]
            if not known:
                continue
            seconds = LANE_FIXED_SECONDS + sum(max(0.5, row[0] - LANE_FIXED_SECONDS) for row in known)
            grow = LANE_BATCH_GROWTH_MB * (len(members) - 1)
            peaks = [row[1] for row in known if len(row) > 1 and row[1]]
            gpu_peaks = [row[2] for row in known if len(row) > 2 and row[2]]
            # host and device peaks alike: the largest member's plus the growth allowance per further member
            out[name] = (seconds, (max(peaks) + grow) if peaks else None,
                         (max(gpu_peaks) + grow) if gpu_peaks else None)
        return out
    return mapped


def batch_reruns(out, jdir, batches, names, gpu, declarations, properties):
    """{lane: its batch check's reason, or None} to run alone after the batch pool: in every batch whose unit was not
    `ok`, each lane whose record
    does not read ok or n/a on every side it should have (a crash or a timeout leaves the rest of its batch without
    records), or every lane of the batch when each one reads clean (the process failed outside the lanes' records).
    Their records are moved aside first, so no batch record can satisfy the lone run's check."""
    status = {}
    try:
        for line in (Path(out) / "lanes" / "results.tsv").read_text().splitlines()[1:]:
            r = line.split("\t")
            if len(r) >= 3:
                status[r[0]] = r[2]
    except OSError:
        pass
    check = lane_check(jdir, gpu, declarations, properties)
    rerun = {}
    for name, members in zip(names, batches):
        if status.get(name) == "ok":
            continue
        reasons = {n: check(n) for n in members}
        bad = {n: r for n, r in reasons.items() if r}
        rerun.update(bad or {n: None for n in members})
    aside = Path(jdir).parent / "json-batch"
    aside.mkdir(parents=True, exist_ok=True)
    for lane in rerun:
        for path in lane_files(jdir, lane, gpu).values():
            if path.exists():
                path.replace(aside / path.name)
    return rerun


def write_lane_seconds(out, jdir, lanes, gpu):
    """lanes/LANE_SECONDS.tsv (the results.tsv columns): per lane the seconds its records' run blocks took
    (`run.seconds_total`, both sides), the per-lane view of a batched pool; peak RSS is per process, so `-`."""
    rows = []
    for lane in lanes:
        total, found = 0.0, True
        for path in lane_files(jdir, lane, gpu).values():
            try:
                total += float(((json.loads(Path(path).read_text()).get("run") or {}).get("seconds_total")) or 0.0)
            except (OSError, ValueError, TypeError, AttributeError):
                found = False
        rows.append(f"{lane}\t0\t{'ok' if found else 'missing'}\t{total:.1f}\t-\t-\tjson/\n")
    (Path(out) / "lanes" / "LANE_SECONDS.tsv").write_text("unit\trc\tstatus\tseconds\tpeak_rss_mb\tpeak_gpu_mb\tlog\n"
                                                          + "".join(rows))


def cmd_lanes(args):
    """(c) every lane of verify's own harness (mojolearn._identity_break, the byte copy `verify --all` imports and
    calls per cell), on the base fixture, one fit per cell, one process per lane. The harness's own full-column
    selection: every lane but RECORD_EXCLUDED_PREFIXES; CPU mode also leaves out the lanes declared with no CPU side
    (`_one_sided(lane, missing="cpu")`, registry ONE_SIDED), GPU mode keeps them (their CPU side reads N/A) and runs
    both sides of every lane (module docstring, GPU MODE). --no-batch --no-rlpair stamp each JSON
    partial_column=true, so _verify_reference.admit() refuses it: nothing here can become a record, and nothing is
    compared with any column or reference table."""
    if NUMERIC_MODE == "fast":
        summary(args.out, "lanes rc=1 the lanes are identical-mode units (the identical smoke runs them); under "
                          "SMOKE_NUMERIC_MODE=fast the smoke's `fast` step asks what fast promises")
        return 1
    cwd = empty_dir(args.out, "lanes")
    gpu = bool(getattr(args, "gpu", False))
    vendor = "cpu"
    if gpu:
        vendor = probe(args.python, "import mojolearn as ml; print(ml.vendor())", cwd)
        if vendor not in ("cuda", "hip", "metal"):
            summary(args.out, f"lanes rc=1 GPU mode on an installation whose mojolearn.vendor() is {vendor!r}")
            return 1
    keep = "True" if gpu else "(h.one_sided(n) or ('',))[0] != 'cpu'"
    listed = probe(args.python, "import json, mojolearn as ml, mojolearn._identity_break as h; "
                   f"lanes = {{n: {{s: h.one_sided_na(n, s) "
                   f"for s in ('cpu', 'gpu')}} for n in h.record_lanes() if {keep}}}; "
                   "families = {n: f for f, ns in h.LANE_FRAGMENTS.items() for n in ns}; "
                   "print(json.dumps([lanes, h.PROPERTY_PARTS, families]))", cwd)
    declarations, properties, families = json.loads(listed)
    families.update(declared_batch_keys(lanes=declarations))
    lanes = list(declarations)
    if not lanes:
        summary(args.out, "lanes rc=1 installed harness listed no applicable record lanes")
        return 1
    jdir = Path(args.out) / "lanes" / "json"
    jdir.mkdir(parents=True, exist_ok=True)
    if any(jdir.iterdir()):
        # A child can exit before producing a record. Keep the previous run's
        # files available without letting one satisfy this invocation's check.
        import tempfile
        previous = Path(tempfile.mkdtemp(prefix="previous-", dir=jdir.parent))
        jdir.rename(previous / "json")
        jdir.mkdir()
    extra = {"MOJOLEARN_COMMIT": args.commit} if args.commit else {}
    units = [(lane, lane_argv(args.python, lane, jdir, gpu, vendor)) for lane in lanes]
    workers, plan, avail, _, _ = plan_workers(args, "lanes", units)
    size = lane_batch_size(args, lanes, plan, workers, avail)
    if size == 1:
        # THE PER-LANE FORM: one process per lane, as before batches
        rc = run_pool("lanes", units, args, cwd, child_env(extra), args.timeout,
                      check=lane_check(jdir, gpu, declarations, properties))
        sides_report(args.out, jdir, lanes, gpu, declarations, properties)
        return max(rc, lane_loads_report(args.out, jdir))
    batches = lane_batches(lanes, families, plan, size, args.timeout / 3.0)
    names = [f"batch{i:03d}-{members[0]}" + (f"+{len(members) - 1}" if len(members) > 1 else "")
             for i, members in enumerate(batches)]
    members_of = dict(zip(names, batches))
    single = lane_check(jdir, gpu, declarations, properties)

    def batch_check(name):
        bad = [f"{lane}: {reason}" for lane in members_of[name] for reason in [single(lane)] if reason]
        return "; ".join(bad) or None
    batch_units = [(name, batch_argv(args.python, members, jdir, gpu, vendor)) for name, members in zip(names, batches)]
    run_pool("lanes", batch_units, args, cwd, child_env(extra), args.timeout, check=batch_check,
             plan_map=batch_plan(batches, names), crash_traces=False, summary_name="lane-batches")
    rerun = batch_reruns(args.out, jdir, batches, names, gpu, declarations, properties)
    summary(args.out, f"  lanes batches: up to {size} lanes a process, {len(batches)} processes for {len(lanes)} lanes "
                      f"(--record-per-lane); {len(rerun)} lane(s) rerun alone"
                      + (f": {', '.join(list(rerun)[:60])}" + (" ..." if len(rerun) > 60 else "") if rerun else ""))
    if rerun:
        alone = [(lane, lane_argv(args.python, lane, jdir, gpu, vendor)) for lane in rerun]
        run_pool("lanes-alone", alone, args, cwd, child_env(extra), args.timeout, check=single, plan_name="lanes")
    write_lane_seconds(args.out, jdir, lanes, gpu)
    rows = sides_report(args.out, jdir, lanes, gpu, declarations, properties)
    bad = sorted({lane for lane, _, state, _ in rows if state not in ("ok", "n/a")})
    # A lane whose batch record was refused, divergent or invalid and whose lone run is clean: recorded, never
    # hidden. Its verdict is the lone run (the per-lane form); failing only beside other lanes means it depends on
    # what an earlier lane left in the process, a harness defect to fix. (A lane with no record after its batch
    # crashed or timed out is not one: it never ran there.)
    batch_only = [lane for lane, reason in rerun.items()
                  if lane not in bad and reason and " side missing:" not in reason]
    if batch_only:
        summary(args.out, "  lanes BATCH-ONLY failures (clean alone; the lane depends on process state another "
                          f"lane left): {', '.join(batch_only)}")
    # THE STEP'S VERDICT LINE (the shell reads the first `lanes rc=`): every lane's final state, after the lone reruns
    summary(args.out, f"lanes rc={1 if bad else 0} lanes={len(lanes)} failed={len(bad)} processes={len(batches)} "
            f"rerun_alone={len(rerun)} results=lanes/results.tsv lanes/LANE_SECONDS.tsv lanes/SIDES.tsv")
    if bad:
        summary(args.out, "  lanes failed: " + ", ".join(bad[:200])
                + (f" ... (+{len(bad) - 200}, see lanes/SIDES.tsv)" if len(bad) > 200 else ""))
    loads_rc = lane_loads_report(args.out, jdir)
    return 1 if bad or loads_rc else 0


def lane_loads_report(out, jdir):
    """THE DECLARED LANES' LOADS (lane post090-verify-split-1, 2026-12-01): every lane record under `jdir` of a lane
    bindings/release_families.json declares (`lane_tests`) must show its process loaded no binding and no Python
    glue file of a family outside the declaration and `shared` (tools/release_families.py `record_problems`, the
    check `kept_refusals` makes at the release). One verdict line, `lane-loads rc=`, and the problems in
    lanes/LANE_LOADS.txt; rc 1 when any declared lane loaded another family, so a declaration cannot rot."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import release_families as RF
        fam = RF.load()
        found, checked, read = RF.record_problems(fam, RF.record_files(jdir))
    except (SystemExit, OSError, ValueError, ImportError) as exc:
        summary(out, f"lane-loads rc=1 the check could not run: {type(exc).__name__}: {str(exc)[:200]}")
        return 1
    (Path(out) / "lanes" / "LANE_LOADS.txt").write_text("".join(line + "\n" for line in found))
    summary(out, f"lane-loads rc={1 if found else 0} records={read} declared_lanes_checked={len(checked)} "
                 f"of {len(fam.lane_tests)} problems={len(found)} results=lanes/LANE_LOADS.txt")
    for line in found[:20]:
        summary(out, "  lane-loads " + line[:400])
    return 1 if found else 0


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
    rc = run_pool("fast", units, args, cwd, child_env(), args.timeout, check=fast_check(jdir))
    fits = [c for c in listed["cases"] if c["expect"] == "fit"]
    refusals = [c for c in listed["cases"] if c["expect"] == "refusal"]
    summary(args.out, f"  fast families with fast kernels, fit in fast and identical: {len(fits)} ("
            + ", ".join(c["family"] for c in fits) + ")")
    summary(args.out, f"  fast refusals asserted: {len(refusals)} (" + ", ".join(c["family"] for c in refusals) + ")")
    others = [c for c in listed["cases"] if c["expect"] not in ("fit", "refusal")]
    if others:
        summary(args.out, "  fast cases not applicable here: " + ", ".join(f"{c['name']} ({c['expect']})" for c in others))
    if listed["uncovered"]:
        summary(args.out, f"  fast bindings in the installed fast tier with no fast case: {len(listed['uncovered'])} ("
                + ", ".join(listed["uncovered"]) + "; fast/PLAN.json)")
    return rc


def cmd_tests(args):
    """(d) the pytest files of the tests root against the INSTALLED runtime (run_python_tests.INSTALLED_BOOTSTRAP),
    one process per file. Tests that need a GPU or an optional dependency skip themselves on this CPU-only
    install, with the reason (-rs); a file of skips only is listed as `env`, never as passed. Under
    SMOKE_NUMERIC_MODE=fast only the files that ask the fast tier (they name the `needs_fast_tier` marker) run: every
    other file is an identical-mode unit the identical smoke runs (module docstring FAST SMOKE)."""
    from python_test_inventory import inventory
    from run_python_tests import INSTALLED_BOOTSTRAP, serial_files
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
    env = child_env({"MOJOLEARN_TEST_DURATIONS_DIR": str(Path(args.out).resolve() / "tests" / "durations")})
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
#:   tests     the adapter's own pytest files (bindings/mojolearn/tests), one unit per file and side
#:   checkers  (unit, tools/<file>): the installed-wheel checkers of the front-ends (`--out DIR`), one unit per side
#: Test-only packages (TEST_DEPS) are installed AFTER the import units ran, so a dependency the extra's metadata
#: forgot fails the import instead of being supplied by a test package. The whole-model round trips of the framework
#: adapters: run_torch on every side (tools/check_native_adapters.py: exported models through run_torch, bit for bit
#: import_model; it needs no shipped adapter file), as the release gate's run-torch phase. The torch extra has no
#: adapter module of its own: mojolearn.adapters.torch (torch.ops.mojolearn.train) and the max extra (the MAX
#: operations) were removed on 2026-11-30 (docs/TOMBSTONES.md). mojolearn.adapters.max is now the MAX format converter,
#: with no extra: cmd_adapters runs it as pool adapters-max where MAX is installed in the smoke venv.
ADAPTER_EXTRAS = {
    "torch": dict(modules=(), imports=("torch", "onnx", "onnxscript"),
                  tests=("test_torch_compile_backend.py", "test_torch_native_modes.py", "test_torch_state_dict.py",
                         "test_torch_program_module_admission.py", "test_onnx_reader_native_provider.py"),
                  checkers=()),
    # one extra for both front-ends: `mojolearn[anndata]` installs anndata and mudata (bindings/pyproject.toml)
    "anndata": dict(modules=("mojolearn.adapters.anndata", "mojolearn.adapters.mudata"),
                    imports=("anndata", "mudata"), tests=("test_anndata_adapter.py", "test_mudata_adapter.py"),
                    checkers=(("check-anndata", "check_anndata_adapter.py"), ("check-mudata", "check_mudata_adapter.py"))),
    "medimage": dict(modules=("mojolearn.adapters.medimage",), imports=("nibabel", "pydicom"),
                     tests=("test_medimage_adapter.py", "test_predict_float16.py"),
                     checkers=(("check-medimage", "check_medimage_adapter.py"),)),
}
#: what the tests and checkers need beyond each extra (pytest pinned like the tests step), installed after the imports
ADAPTER_TEST_DEPS = ("pytest==8.3.5", "numpy")
#: an install phase's bound (adapter_gate.INSTALL_SECONDS: a CUDA torch is about 3 GB of wheels; slow is not broken)
ADAPTER_INSTALL_SECONDS = 2400
#: the torch index of the CPU side (the CPU build of the extra's pin, as the test-deps step takes it): the PyPI torch
#: a CPU-only user gets is the CUDA build, about 3 GB the runner does not need to answer the same metadata question
ADAPTER_TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PYPI_SIMPLE = "https://pypi.org/simple"


def adapter_vendor(plugin):
    """'nvidia' or 'amd' from the GPU plugin wheel's file name; 'cpu' without one."""
    name = Path(plugin).name if plugin else ""
    return "nvidia" if name.startswith("mojolearn_nvidia") else "amd" if name.startswith("mojolearn_amd") else "cpu"


def adapter_index_args(extra, vendor, plugin=None):
    """The index options of the extra's install: torch from the index of the vendor's torch build (PyPI for CUDA,
    PyTorch's ROCm index for HIP, adapter_gate.TORCH_INDEX; the CPU build on a CPU install,
    ADAPTER_TORCH_CPU_INDEX), every other package from PyPI. PLUGIN is accepted for older callers."""
    if extra != "torch":
        return []
    if vendor == "cpu":
        return ["--extra-index-url", ADAPTER_TORCH_CPU_INDEX]
    import adapter_gate as AG
    index = AG.TORCH_INDEX.get(vendor)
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


def cmd_adapters(args):
    """ADAPTERS (module docstring): per extra its own venv (adapters-install, run here when the background one left
    no record), the import units, the test packages, then the adapter's own tests and checkers on every side, then
    the framework round trips (GPU side). Every pool is parallel (run_pool: cores, memory, GPU memory). One verdict
    line `adapters rc=...`; an extra that did not install is a failure, never environment."""
    import adapter_gate as AG
    from run_python_tests import INSTALLED_BOOTSTRAP, serial_files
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
            env.update(AG.SMOKE_PHASE_ENV)
            if extra == "torch":
                env["MOJOLEARN_REQUIRE_TORCH"] = "1"
            if vendor == "amd":   # torch/lib first, then one ROCm runtime (adapter_gate.framework_env)
                env = AG.framework_env("amd", adapter_venv(args.venv_root, extra), env)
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
                                "--no-input", "--no-cache-dir", *ADAPTER_TEST_DEPS], log,
                               empty_dir(args.out, "adapters-install"), child_env(), args.install_seconds)
        return extra, rc
    if ok:
        with ThreadPoolExecutor(max_workers=len(ok)) as ex:
            for extra, rc in ex.map(deps, ok):
                if rc != 0:
                    problems.append(f"{extra}: test packages did not install (rc={rc}, "
                                    f"adapters/install/{extra}-test-deps.log)")
    # (3) the adapter's own tests and checkers, every side; the run_torch round trip on every side
    units, serial, envs, imports_of = [], [], {}, {}
    serial_set = set(serial_files([root / t for e in ok for t in ADAPTER_EXTRAS[e]["tests"]
                                   if (root / t).is_file()]))
    for extra in ok:
        spec, vpy = ADAPTER_EXTRAS[extra], recs[extra]["python"]
        for side, side_env in sides:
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
            for side, side_env in sides:
                u = f"torch:run-torch@{side}"
                device = "cpu" if side == "cpu" else AG.DEVICE[vendor]
                units.append((u, [vpy, str(ROOT / "tools" / "check_native_adapters.py"), "--device", device,
                                  "--out", str(base / "torch" / f"run-torch@{side}")]))
                envs[u] = env_of(extra, side_env)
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
        for side, side_env in sides:
            u = f"max:check-max@{side}"
            units.append((u, [args.python, str(ROOT / "tools" / "check_max_adapter.py"),
                              "--out", str(base / "max" / f"check-max@{side}")]))
            envs[u] = child_env(side_env)
        rc_max, max_state = pool("adapters-max", units, args.timeout, envs), "ran"
    else:
        summary(args.out, "  adapters max: SKIPPED: MAX is not importable in the smoke venv (MAX is optional: "
                          "never installed or required); the MAX converter check (tools/check_max_adapter.py) did not run")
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


def cmd_frames(args):
    """(e) THE PYTHON FRAMES CENSUS (tools/ops/python_frames_census.py; AGENTS.md "No Python in the runtime"): every
    public class member and public function of the INSTALLED wheel, called with verify's own endpoint fixtures and
    harness lanes under sys.setprofile; <out>/python-frames/census.tsv lists per member the Python functions entered
    inside the call and its binding calls, SUMMARY.txt the totals, the 30 Python functions inside the most public
    calls (the remaining runtime Python: the work list) and per family totals. One unit per public class and per CPU
    lane, through run_pool (all cores, memory admission, longest first). It reports and gates nothing: the step's
    line is rc=0 whatever the census finds, and a unit that crashes is listed, never a failure of the smoke."""
    try:
        return _frames(args)
    except Exception as exc:   # reports, gates nothing: a broken census is one line, never a failed smoke
        summary(args.out, f"frames rc=0 census not taken: {type(exc).__name__}: {str(exc)[:300]} (reports; gates nothing)")
        return 0
    except SystemExit as exc:
        summary(args.out, f"frames rc=0 census not taken: {str(exc)[:300]} (reports; gates nothing)")
        return 0


def _frames(args):
    import python_frames_census as census
    fdir = Path(args.out) / "python-frames"
    fdir.mkdir(parents=True, exist_ok=True)
    cwd = empty_dir(args.out, "frames")
    tool = str(Path(__file__).resolve().parent / "python_frames_census.py")
    pkg = probe(args.python, "import importlib.util as u; print(u.find_spec('mojolearn').submodule_search_locations[0])",
                cwd)
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "public_api_surface.py"), pkg],
                       capture_output=True, text=True)
    (fdir / "surface.txt").write_text(p.stdout)
    if p.returncode != 0 or not p.stdout.strip():
        summary(args.out, f"frames rc=0 census not taken: public_api_surface.py rc={p.returncode} (reports; gates nothing)")
        return 0
    rc, _, seconds, _ = run_unit([args.python, "-I", tool, "inventory", "--surface", str(fdir / "surface.txt"),
                                  "--out", str(fdir)], fdir / "inventory.log", cwd, child_env(), args.timeout)
    if rc != 0 or not (fdir / "inventory.json").is_file():
        summary(args.out, f"frames rc=0 census not taken: inventory rc={rc} log=python-frames/inventory.log "
                          "(reports; gates nothing)")
        return 0
    inv = json.loads((fdir / "inventory.json").read_text())
    units = [(u["name"], [args.python, "-I", tool, "unit", "--inventory", str(fdir / "inventory.json"),
                          "--unit", u["name"], "--out", str(fdir / "units")]) for u in inv["units"]]
    run_pool("python-frames", units, args, cwd, child_env(), args.timeout)
    lines = census.report(fdir)
    for line in lines:
        summary(args.out, line)
    print("\n".join(lines[:1]), flush=True)
    return 0


#: verify --tamper-test's problem lines that are a reference older than the source, not a failure: the public
#: endpoint and tape checks read OWED until the release records their references (bindings/mojolearn/_verify_all.py
#: `cmd_self_test`; `_verify_api_runner._judge_side`: stale fixtures with no failure read OWED, any failure FAILED)
_OWED_PROBLEM = re.compile(r"^  - public (tape|endpoints) checks read OWED: ")


def selftest_owed_only(log):
    """The number of problem lines when `verify --tamper-test` failed ONLY because its public checks read OWED, else 0.

    THE PRE-RECORD STATE (lane smoke4-recipes-1, 2026-12-01). Between releases every change to an endpoint fixture or
    to the bits leaves the shipped references older than the source, so the selftest exits 1 with "public endpoints
    checks read OWED" and "public tape checks read OWED" until the release's one record; the identical smoke of every
    round read selftest rc=1 for it (rounds 11 and 12 on the L40S), hiding the two real endpoint failures beside it.
    This accepts that state and nothing else: the tamper test's own lines (a perturbation that did not diverge) and any
    public check that reads FAILED (an endpoint that raised or refused) are problem lines of another form, and fail."""
    try:
        text = Path(log).read_text(errors="replace")
    except OSError:
        return 0
    if "RESULT: THE VERIFIER IS NOT TRUSTWORTHY" not in text:
        return 0
    problems = [line for line in text.split("RESULT:", 1)[1].splitlines()[1:] if line.startswith("  - ")]
    if not problems or not all(_OWED_PROBLEM.match(line) for line in problems):
        return 0
    return len(problems)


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
    owed = selftest_owed_only(Path(args.out) / f"{args.name}.log") if args.accept_owed and rc == 1 else 0
    if owed:
        verdict = 0
        shown += f" exit=1 owed_only={owed} (public checks read OWED: references older than this source; recorded at the release)"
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
    for name, fn, timeout in (("imports", cmd_imports, 300), ("lanes", cmd_lanes, 900),
                              ("frames", cmd_frames, 900), ("fast", cmd_fast, 900), ("tests", cmd_tests, 1800),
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
            p.add_argument("--accept-owed", action="store_true",
                           help="verify --tamper-test only: an exit 1 whose every RESULT problem is a public check "
                                "that reads OWED (a reference older than this source, recorded at the release) "
                                "reads rc=0 with the count on the line (`selftest_owed_only`)")
            p.add_argument("cmd", nargs=argparse.REMAINDER)
            continue
        p.add_argument("--python", required=True, help="the venv's python, holding the installed wheel")
        p.add_argument("--jobs", type=int, default=0, help="workers (default: planned from cores and memory)")
        p.add_argument("--memory-from", default="", help="an earlier run's <pool>/results.tsv: the plan input "
                       "(seconds, peak RSS and peak GPU memory per unit); default "
                       "tools/ops/wheel_verify_smoke_plan/<pool>.gpu.tsv in GPU mode, else <pool>.tsv")
        if name == "lanes":
            p.add_argument("--commit", default="", help="MOJOLEARN_COMMIT for the harness's provenance")
            p.add_argument("--lane-batch", type=int, default=int(os.environ.get("SMOKE_LANE_BATCH") or 0),
                           help="lanes per process (LANE BATCHES above); 1 is one process per lane; default "
                                "(0, SMOKE_LANE_BATCH unset) planned from the workers and the memory")
        if name == "tests":
            p.add_argument("--tests-root", required=True)
    args = ap.parse_args(argv)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
