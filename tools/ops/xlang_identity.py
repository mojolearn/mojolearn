# SPDX-License-Identifier: Apache-2.0
"""THE CROSS-LANGUAGE IDENTITY CHECK (lane xlang-identity, Andrew 2026-12-06: "an adhoc test that lightly compares
bitwise identity across languages and gpus for certain select algos; should be a small test; store that evidence
somewhere organized in the repo"). Ad hoc: it is not part of `python -m mojolearn verify`, the release gate,
merge_checks or CI, and changes none of them. What a record is and how to add a device or a case:
verification/records/cross_language_identity/README.md.

    python3 tools/ops/xlang_identity.py run --device cpu|metal|sm_80|sm_89|gfx942 [--mode identical]
            [--langs c,cpp,go,rust,julia,python,r,mojo,matlab] --out <dir>
        builds and runs each language's runner (tests/xlang_identity/<lang>/) against the column's core library
        (MOJOLEARN_LIB_DIR, default build/capi; lib<mojolearn_core | mojolearn_core_<device>_<mode>>), hashes every
        output (SHA-256) and writes <dir>/rows.jsonl (one row per case, output and language) and <dir>/box.json (the
        commit, the library's file, SHA-256, ABI version and schema hash, the host, OS, CPU, GPU and driver, each
        toolchain's version). Complete build and run logs: <dir>/logs/; the raw outputs: <dir>/raw/<lang>/ (never
        committed). A language whose toolchain is missing is a row with status "skipped: <why>", never dropped.
        stdout: one line per language and one summary line. rc 0 when every language ran or was skipped, 1 when one
        failed to build or run (its rows say so), 2 on a refused argument or a missing library.

    python3 tools/ops/xlang_identity.py compare <dir> [<dir> ...] --write <record_dir> [--cases <cases.json>]
        joins the rows of any number of runs (machines, devices, languages); writes <record_dir>/table.md (one row per
        case and output, one column per language x device, a cell the first 12 hex digits of its hash, a cell whose
        hash is not the row's most common one marked "(differs)") and table.json, and copies each run's rows.jsonl and
        box.json to <record_dir>/<host>-<device>/. rc 1 when a (case, output) has more than one hash among its ok
        cells, or an expected cell (every case and output of --cases, for every language a run asked for) is
        missing or failed without a recorded skip; rc 0 otherwise.

PARALLEL PLAN (AGENTS.md hard rules): the unit is a LANGUAGE (its build, its run and the hashing of its outputs); the
languages are independent and run side by side, workers = min(the cores this process may use, the languages asked),
capped by MOJOLEARN_TEST_WORKERS when it is set (the laptop sets 4). A language's own runner is serial by nature (a
few small fits sharing one library load). The Mojo runner compiles the core into its program at ONE compiler thread
(MOJOLEARN_COMPILE_JOBS, default 1: AGENTS.md "One compiler thread per unit"), the longest unit by far.
"""
import argparse
import collections
import concurrent.futures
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
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "tests/xlang_identity"
CASES = BASE / "cases"
LANGS = ("c", "cpp", "go", "rust", "julia", "python", "r", "mojo", "matlab")
DEVICES = ("cpu", "metal", "sm_80", "sm_89", "gfx942")
MODES = ("identical", "fast")
ITEM = {"F32": 4, "I32": 4, "F64": 8, "I64": 8}
LINUX = sys.platform.startswith("linux")
EXT = "dylib" if sys.platform == "darwin" else "so"


class Skip(Exception):
    """A language that cannot run here: its toolchain (or runner) is missing. Recorded, never dropped."""


class Failed(Exception):
    """A language whose build or run failed: its rows say where, its logs say why."""


# ---- the cases


def load_cases(path):
    return json.loads(Path(path).read_text())


def expected_outputs(spec):
    """[(case, output, dtype, shape)] of every case of cases.json, the fit's own output first."""
    out = []
    for c in spec["cases"]:
        fo = c["fit"].get("output")
        for o in ([fo] if fo else []) + c["outputs"]:
            out.append((c["id"], o["name"], o["dtype"], o.get("shape")))
    return out


# ---- the run


def lib_name(device, mode):
    if device == "cpu":
        return "mojolearn_core"
    return "mojolearn_core_%s_%s" % (device, mode)


def run_cmd(cmd, log, env, cwd=ROOT, timeout=None):
    """Runs cmd with its complete output appended to log; its return code (124 on a timeout)."""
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


def first_line(cmd, env=None):
    """The first output line of a version command, or None."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (p.stdout or p.stderr or "").strip().splitlines()
    return text[0].strip() if text else None


class Run:
    def __init__(self, args):
        self.device, self.mode = args.device, args.mode
        self.out = Path(args.out).resolve()
        self.libdir = Path(os.environ.get("MOJOLEARN_LIB_DIR") or ROOT / "build/capi").resolve()
        self.rtdir = Path(os.environ.get("MOJOLEARN_RUNTIME_LIB_DIR") or ROOT / ".pixi/envs/default/lib").resolve()
        self.capidir = ROOT / "capi"
        self.libname = lib_name(self.device, self.mode)
        self.library = self.libdir / ("lib%s.%s" % (self.libname, EXT))
        self.logs, self.bins, self.build, self.raw = (self.out / d for d in ("logs", "bin", "build", "raw"))
        env = dict(os.environ)
        env.update(MOJOLEARN_CAPI_DIR=str(self.capidir), MOJOLEARN_LIB_DIR=str(self.libdir),
                   MOJOLEARN_RUNTIME_LIB_DIR=str(self.rtdir), MOJOLEARN_LIB_NAME=self.libname,
                   XLANG_DEVICE=self.device, XLANG_MODE=self.mode)
        self.env = env

    def link_flags(self):
        flags = ["-L%s" % self.libdir, "-l%s" % self.libname]
        if LINUX:
            flags.append("-Wl,--disable-new-dtags")
        return flags + ["-Wl,-rpath,%s" % self.libdir, "-Wl,-rpath,%s" % self.rtdir]


def need(tool):
    path = shutil.which(tool)
    if path is None:
        raise Skip("%s is not on PATH" % tool)
    return path


def build_or_fail(rc, what, log):
    if rc != 0:
        raise Failed("%s failed (rc %d): %s" % (what, rc, log.relative_to(log.parents[1])))


# Each language: prepare(run, log) builds what it needs and returns (argv of the runner without its two arguments,
# env, toolchain version). Raises Skip or Failed.


def prep_c(r, log):
    cc = need(os.environ.get("CC", "cc"))
    exe = r.bins / "xlang_c"
    rc = run_cmd([cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-I", r.capidir, "-I", BASE / "c", "-o", exe,
                  BASE / "c/run_cases.c"] + r.link_flags() + ["-lm"], log, r.env)
    build_or_fail(rc, "C build", log)
    return [exe], r.env, first_line([cc, "--version"])


def prep_cpp(r, log):
    cxx = need(os.environ.get("CXX", "c++"))
    exe = r.bins / "xlang_cpp"
    rc = run_cmd([cxx, "-std=c++17", "-O1", "-Wall", "-I", ROOT / "cpp/include", "-I", r.capidir, "-I", BASE / "cpp",
                  "-o", exe, BASE / "cpp/run_cases.cpp"] + (["-pthread"] if LINUX else []) + r.link_flags(), log,
                 r.env)
    build_or_fail(rc, "C++ build", log)
    return [exe], r.env, first_line([cxx, "--version"])


def prep_go(r, log):
    go = need("go")
    env = dict(r.env, CGO_ENABLED="1", CGO_CFLAGS="-I%s" % r.capidir, CGO_LDFLAGS=" ".join(r.link_flags()),
               GOWORK="off", GOFLAGS="-mod=mod")
    exe = r.bins / "xlang_go"
    rc = run_cmd([go, "build", "-o", exe, "."], log, env, cwd=BASE / "go")
    build_or_fail(rc, "Go build", log)
    return [exe], r.env, first_line([go, "version"])


def prep_rust(r, log):
    cargo = need("cargo")
    target = r.build / "rust"
    rc = run_cmd([cargo, "build", "--release", "--manifest-path", BASE / "rust/Cargo.toml", "--target-dir", target],
                 log, r.env)
    build_or_fail(rc, "Rust build", log)
    return [target / "release/xlang_rust"], r.env, first_line([need("rustc"), "--version"])


def prep_julia(r, log):
    julia = need("julia")
    project = "--project=%s" % (ROOT / "julia/Mojolearn.jl")
    # instantiate and precompile once here, so the run's log holds the run only
    rc = run_cmd([julia, project, "-e", "using Pkg; Pkg.instantiate(); using Mojolearn"], log, r.env)
    build_or_fail(rc, "Julia precompile", log)
    return [julia, project, BASE / "julia/run_cases.jl"], r.env, first_line([julia, "--version"])


def prep_python(r, log):
    py = os.environ.get("XLANG_PYTHON") or sys.executable
    path = str(ROOT / "python_capi") + (os.pathsep + r.env["PYTHONPATH"] if r.env.get("PYTHONPATH") else "")
    env = dict(r.env, PYTHONPATH=path)
    if run_cmd([py, "-c", "import numpy"], log, env) != 0:
        raise Skip("numpy is not importable by %s (the runner needs it)" % py)
    return [py, BASE / "python/run_cases.py"], env, first_line([py, "--version"])


def prep_r(r, log):
    R, rscript = need("R"), need("Rscript")
    src = r.build / "r-src/mojolearn"
    if src.exists():
        shutil.rmtree(src)
    # the package is built from a copy: R CMD INSTALL writes its Makevars and objects into the source tree
    shutil.copytree(ROOT / "r/mojolearn", src, ignore=shutil.ignore_patterns("*.o", "*.so", "*.dll", "Makevars"))
    lib = r.build / "rlib"
    lib.mkdir(parents=True, exist_ok=True)
    rc = run_cmd([R, "CMD", "INSTALL", "--no-test-load", "--library=%s" % lib, src], log, r.env)
    build_or_fail(rc, "R package install", log)
    libs = str(lib) + (os.pathsep + r.env["R_LIBS"] if r.env.get("R_LIBS") else "")
    return [rscript, BASE / "r/run_cases.R"], dict(r.env, R_LIBS=libs), first_line([R, "--version"])


def mojo_flags(device, mode):
    """The column's compile flags, as tools/ops/capi_build.sh gives them to the C library of that column (the Mojo
    adapter compiles the core into the program: its column is the build's)."""
    identical = ["-D", "MOJOLEARN_NUMERIC_IDENTICAL=1"] if mode == "identical" else []
    if device == "cpu":
        return ["-D", "MOJOLEARN_NUMERIC_IDENTICAL=1", "-D", "MOJOLEARN_COLUMN_CPU=1"]
    if device == "metal":
        return ["--target-cpu", "apple-m1", "--target-accelerator",
                os.environ.get("MOJOLEARN_APPLE_ACCELERATOR", "metal:1")] + identical
    cpu = []
    if platform.machine() in ("x86_64", "AMD64"):
        cpu = ["--target-cpu", os.environ.get("MOJOLEARN_LINUX_CPU", "x86-64-v3"), "--target-features",
               os.environ.get("MOJOLEARN_LINUX_CPU_FEATURES", "+avx,+avx2,+bmi,+bmi2,+cx16,+f16c,+fma,+lzcnt,+movbe,"
                              "+popcnt,+sahf,+sse3,+sse4.1,+sse4.2,+ssse3,+xsave")]
    return cpu + ["--target-accelerator", device] + identical


def prep_mojo(r, log):
    if (ROOT / "pixi.toml").is_file() and shutil.which("pixi"):
        mojo = ["pixi", "run", "mojo"]
    else:
        mojo = [need("mojo")]
    exe = r.bins / "xlang_mojo"
    jobs = os.environ.get("MOJOLEARN_COMPILE_JOBS", "1")
    rc = run_cmd(mojo + ["build", "-j", jobs] + mojo_flags(r.device, r.mode) +
                 ["-I", ".", "-I", "tests/xlang_identity/mojo", "-o", exe, "tests/xlang_identity/mojo/run_cases.mojo"],
                 log, r.env)
    build_or_fail(rc, "Mojo build", log)
    return [exe], r.env, first_line(mojo + ["--version"], r.env)


def prep_matlab(r, log):
    runner = BASE / "matlab/run_cases.m"
    if not runner.is_file():
        raise Skip("no MATLAB runner at tests/xlang_identity/matlab/run_cases.m (lane matlab-adapter owns it)")
    if shutil.which("octave"):
        tool = ["octave", "--no-gui", "--quiet", "--eval"]
        version = first_line(["octave", "--version"])
    elif shutil.which("matlab"):
        tool = ["matlab", "-batch"]
        version = first_line(["matlab", "-batch", "disp(version)"])
    else:
        raise Skip("neither octave nor matlab is on PATH")
    return ("matlab", tool, runner.parent), r.env, version


PREP = {"c": prep_c, "cpp": prep_cpp, "go": prep_go, "rust": prep_rust, "julia": prep_julia, "python": prep_python,
        "r": prep_r, "mojo": prep_mojo, "matlab": prep_matlab}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def one_language(r, lang, outputs):
    """Build, run and hash one language: (summary dict, its rows)."""
    t0 = time.time()
    raw = r.raw / lang
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    blog, rlog = r.logs / ("%s-build.log" % lang), r.logs / ("%s-run.log" % lang)
    state, why, version, rc = "ran", "", None, None
    try:
        argv, env, version = PREP[lang](r, blog)
        if argv and argv[0] == "matlab":
            _, tool, where = argv
            call = "addpath('%s'); run_cases('%s', '%s')" % (where, CASES, raw)
            rc = run_cmd(tool + [call], rlog, env, timeout=3600)
        else:
            rc = run_cmd(list(argv) + [CASES, raw], rlog, env, timeout=3600)
    except Skip as e:
        state, why = "skipped", str(e)
    except Failed as e:
        state, why = "build_failed", str(e)
    rows = []
    for cid, name, dtype, shape in outputs:
        row = dict(case=cid, output=name, language=lang, device=r.device, mode=r.mode, dtype=dtype, shape=shape,
                   nbytes=None, sha256=None, status=None)
        if state == "skipped":
            row["status"] = "skipped: " + why
        elif state == "build_failed":
            row["status"] = "failed: " + why
        else:
            status_file, bin_file = raw / ("%s.status" % cid), raw / ("%s.%s.bin" % (cid, name))
            text = status_file.read_text(errors="replace").strip() if status_file.is_file() else None
            if text is None:
                row["status"] = "failed: no status written (runner rc %s; logs/%s-run.log)" % (rc, lang)
            elif text != "ok":
                row["status"] = "failed: " + " ".join(text.split())[:400]
            elif not bin_file.is_file():
                row["status"] = "failed: no output file"
            else:
                row["nbytes"] = bin_file.stat().st_size
                row["sha256"] = sha256_file(bin_file)
                row["status"] = "ok"
                want = 1
                for e in shape or []:
                    want *= e
                row["elements"] = row["nbytes"] // ITEM[dtype]
                row["size_ok"] = shape is None or row["elements"] == want
        rows.append(row)
    ok = sum(1 for x in rows if x["status"] == "ok")
    if state == "ran" and ok < len(rows):
        state = "run_failed"
    return dict(language=lang, state=state, why=why, version=version, rc=rc, ok=ok, cells=len(rows),
                seconds=round(time.time() - t0, 1)), rows


def library_info(r):
    """The library's file, SHA-256 and, asked of the library itself, its ABI version, schema hash, version and
    column (ctypes; the Mojo runtime libraries opened first, as python_capi does)."""
    info = dict(file=r.library.name, path=str(r.library), sha256=sha256_file(r.library))
    try:
        mode = getattr(os, "RTLD_NOW", 2) | getattr(os, "RTLD_LOCAL", 0)
        for rt in ("libKGENCompilerRTShared", "libAsyncRTMojoBindings"):
            p = r.rtdir / ("%s.%s" % (rt, EXT))
            if p.is_file():
                ctypes.CDLL(str(p), mode=mode)
        lib = ctypes.CDLL(str(r.library), mode=mode)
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


def gpu_model(device):
    if device in ("sm_80", "sm_89") and shutil.which("nvidia-smi"):
        return first_line(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    if device == "gfx942" and shutil.which("rocm-smi"):
        try:
            p = subprocess.run(["rocm-smi", "--showproductname", "--showdriverversion"], capture_output=True,
                               text=True, timeout=60)
            keep = [ln.strip() for ln in p.stdout.splitlines() if "Card series" in ln or "Driver version" in ln]
            return "; ".join(keep[:2]) or None
        except (OSError, subprocess.TimeoutExpired):
            return None
    if device == "metal" and sys.platform == "darwin":
        try:
            p = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True, timeout=60)
            keep = [ln.strip() for ln in p.stdout.splitlines() if "Chipset Model" in ln or "Metal" in ln]
            return "; ".join(keep[:2]) or None
        except (OSError, subprocess.TimeoutExpired):
            return None
    return None


def usable_cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def git(*args):
    return first_line(["git", "-C", str(ROOT)] + list(args))


def cmd_run(args):
    if args.device not in DEVICES or args.mode not in MODES:
        print("xlang_identity: --device is one of %s, --mode one of %s" % (DEVICES, MODES))
        return 2
    if args.device == "cpu" and args.mode != "identical":
        print("xlang_identity: the CPU column is identical only")
        return 2
    langs = [x for x in args.langs.split(",") if x] if args.langs else list(LANGS)
    unknown = [x for x in langs if x not in LANGS]
    if unknown:
        print("xlang_identity: unknown language(s) %s (known: %s)" % (",".join(unknown), ",".join(LANGS)))
        return 2
    r = Run(args)
    if not r.library.is_file():
        print("xlang_identity: %s is missing: tools/ops/capi_build.sh --target %s --mode %s builds it" % (
            r.library, "host" if args.device == "cpu" else args.device, args.mode))
        return 2
    for d in (r.logs, r.bins, r.build, r.raw):
        d.mkdir(parents=True, exist_ok=True)
    outputs = [(cid, name, dtype, shape) for cid, name, dtype, shape in expected_outputs(load_cases(CASES / "cases.json"))]
    cores = usable_cores()
    workers = min(cores, len(langs))
    if os.environ.get("MOJOLEARN_TEST_WORKERS"):
        workers = max(1, min(workers, int(os.environ["MOJOLEARN_TEST_WORKERS"])))
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    print("xlang_identity: %s %s, %d language(s), %d worker(s) of %d core(s), library %s" % (
        args.device, args.mode, len(langs), workers, cores, r.library.name), flush=True)
    summaries, rows = {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one_language, r, lang, outputs): lang for lang in langs}
        for fut in concurrent.futures.as_completed(futures):
            lang = futures[fut]
            summary, lang_rows = fut.result()
            summaries[lang], rows[lang] = summary, lang_rows
            print("xlang_identity: %-6s %-12s %d/%d ok %6.1fs %s" % (
                lang, summary["state"], summary["ok"], summary["cells"], summary["seconds"], summary["why"]),
                flush=True)
    host = socket.gethostname()
    with open(r.out / "rows.jsonl", "w") as f:
        for lang in langs:
            for row in rows[lang]:
                f.write(json.dumps(dict(row, host=host), sort_keys=True) + "\n")
    box = dict(
        tool="tools/ops/xlang_identity.py run", argv=sys.argv, started=started,
        finished=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        commit=git("rev-parse", "HEAD"), dirty=bool(subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True,
            text=True).stdout.strip()),
        device=args.device, mode=args.mode, langs=langs, host=host, os=platform.platform(), cpu=cpu_model(),
        gpu=gpu_model(args.device), cores=cores, workers=workers, library=library_info(r),
        cases_sha256=sha256_file(CASES / "cases.json"),
        toolchains={lang: summaries[lang]["version"] for lang in langs},
        languages={lang: {k: summaries[lang][k] for k in ("state", "why", "rc", "ok", "cells", "seconds")}
                   for lang in langs})
    (r.out / "box.json").write_text(json.dumps(box, indent=2, sort_keys=True) + "\n")
    failed = [lang for lang in langs if summaries[lang]["state"] in ("build_failed", "run_failed")]
    skipped = [lang for lang in langs if summaries[lang]["state"] == "skipped"]
    print("xlang_identity: SUMMARY device=%s mode=%s ran=%d skipped=%d failed=%d (%s) rows=%s" % (
        args.device, args.mode, len(langs) - len(skipped) - len(failed), len(skipped), len(failed),
        ",".join(failed) or "-", r.out / "rows.jsonl"))
    return 1 if failed else 0


# ---- the compare


def read_run(d):
    d = Path(d)
    rows = [json.loads(line) for line in (d / "rows.jsonl").read_text().splitlines() if line.strip()]
    box = json.loads((d / "box.json").read_text()) if (d / "box.json").is_file() else {}
    return rows, box


def compare(run_dirs, record_dir, cases_path=None):
    """Joins the runs' rows; writes the table and copies the runs' records; returns (rc, problems)."""
    runs = []
    for d in run_dirs:
        rows, box = read_run(d)
        host = box.get("host") or (rows[0].get("host") if rows else None) or Path(d).name
        device = box.get("device") or (rows[0].get("device") if rows else "?")
        mode = box.get("mode") or (rows[0].get("mode") if rows else "identical")
        langs = box.get("langs") or sorted({row["language"] for row in rows})
        runs.append(dict(dir=Path(d), rows=rows, box=box, host=host, device=device, mode=mode, langs=langs))
    # columns: language x device (x mode when not identical); a host suffix only where two runs share the rest
    keys = collections.Counter((lang, run["device"], run["mode"]) for run in runs for lang in run["langs"])
    columns, col_of = [], {}
    for i, run in enumerate(runs):
        for lang in run["langs"]:
            label = "%s/%s" % (lang, run["device"]) + ("" if run["mode"] == "identical" else "/" + run["mode"])
            if keys[(lang, run["device"], run["mode"])] > 1:
                label += "@%s" % run["host"]
            while label in col_of.values():
                label += "+"
            col_of[(i, lang)] = label
            columns.append(dict(label=label, language=lang, device=run["device"], mode=run["mode"],
                                host=run["host"], run=str(run["dir"]),
                                library_sha256=(run["box"].get("library") or {}).get("sha256")))
    # the expected (case, output) pairs: the cases file's, then any other a run wrote
    pairs, dtypes = [], {}
    if cases_path is not None:
        for cid, name, dtype, _ in expected_outputs(load_cases(cases_path)):
            pairs.append((cid, name))
            dtypes[(cid, name)] = dtype
    for run in runs:
        for row in run["rows"]:
            key = (row["case"], row["output"])
            if key not in dtypes:
                pairs.append(key)
                dtypes[key] = row.get("dtype")
    cells = {key: {} for key in pairs}
    for i, run in enumerate(runs):
        for row in run["rows"]:
            label = col_of.get((i, row["language"]))
            if label is not None:
                cells[(row["case"], row["output"])][label] = row
    problems, table_rows = [], []
    labels = [c["label"] for c in columns]
    for key in pairs:
        got = cells[key]
        ok = [(label, got[label]["sha256"]) for label in labels if label in got and got[label]["status"] == "ok"]
        counts = collections.Counter(h for _, h in ok)
        reference = None
        if counts:
            best = max(counts.values())
            reference = next(h for _, h in ok if counts[h] == best)  # ties: the first column's
        differs = [label for label, h in ok if h != reference]
        if len(counts) > 1:
            problems.append("%s.%s: %d hashes among %d ok cells; differing: %s" % (
                key[0], key[1], len(counts), len(ok), ", ".join(differs)))
        out_cells = {}
        for label in labels:
            row = got.get(label)
            if row is None:
                problems.append("%s.%s: %s is missing (no row, no recorded skip)" % (key[0], key[1], label))
                out_cells[label] = dict(state="missing")
            elif row["status"] == "ok":
                out_cells[label] = dict(state="differs" if label in differs else "ok", sha256=row["sha256"],
                                        nbytes=row.get("nbytes"), size_ok=row.get("size_ok", True))
            elif row["status"].startswith("skipped"):
                out_cells[label] = dict(state="skipped", status=row["status"])
            else:
                problems.append("%s.%s: %s %s" % (key[0], key[1], label, row["status"][:200]))
                out_cells[label] = dict(state="failed", status=row["status"])
        table_rows.append(dict(case=key[0], output=key[1], dtype=dtypes.get(key), hashes=len(counts),
                               differs=differs, cells=out_cells))
    record = Path(record_dir)
    record.mkdir(parents=True, exist_ok=True)
    (record / "table.json").write_text(json.dumps(dict(columns=columns, rows=table_rows, problems=problems),
                                                  indent=2, sort_keys=True) + "\n")
    md = ["# Cross-language identity table", "",
          "Written by `tools/ops/xlang_identity.py compare`. A cell is the first 12 hex digits of the SHA-256 of that "
          "output's bytes; `(differs)` marks a hash that is not the row's most common one; `skip`, `FAIL` and "
          "`MISSING` are a recorded skip, a failed cell and an absent one (table.json has their texts).", "",
          "| case | output | dtype | " + " | ".join(labels) + " |",
          "|---|---|---|" + "---|" * len(labels)]
    for t in table_rows:
        shown = []
        for label in labels:
            c = t["cells"][label]
            if c["state"] in ("ok", "differs"):
                shown.append("`%s`%s" % (c["sha256"][:12], " **(differs)**" if c["state"] == "differs" else ""))
            else:
                shown.append({"skipped": "skip", "failed": "FAIL", "missing": "MISSING"}[c["state"]])
        md.append("| %s | %s | %s | %s |" % (t["case"], t["output"], t["dtype"] or "", " | ".join(shown)))
    md += ["", "Columns:", ""]
    for c in columns:
        md.append("- `%s`: %s on %s (%s), library sha256 %s" % (c["label"], c["language"], c["device"], c["host"],
                                                                 (c["library_sha256"] or "?")[:12]))
    (record / "table.md").write_text("\n".join(md) + "\n")
    used = set()
    for run in runs:
        name = "%s-%s" % (run["host"], run["device"]) + ("" if run["mode"] == "identical" else "-" + run["mode"])
        base, k = name, 2
        while name in used:
            name, k = "%s-%d" % (base, k), k + 1
        used.add(name)
        dst = record / name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run["dir"] / "rows.jsonl", dst / "rows.jsonl")
        if (run["dir"] / "box.json").is_file():
            shutil.copyfile(run["dir"] / "box.json", dst / "box.json")
    return (1 if problems else 0), problems


def cmd_compare(args):
    rc, problems = compare(args.dirs, args.write, None if args.cases == "-" else args.cases)
    for p in problems[:50]:
        print("xlang_identity: %s" % p)
    if len(problems) > 50:
        print("xlang_identity: ... %d more in %s/table.json" % (len(problems) - 50, args.write))
    print("xlang_identity: COMPARE runs=%d problems=%d table=%s" % (len(args.dirs), len(problems),
                                                                    Path(args.write) / "table.md"))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="build and run the runners of one column, hash the outputs")
    p.add_argument("--device", required=True, choices=DEVICES)
    p.add_argument("--mode", default="identical", choices=MODES)
    p.add_argument("--langs", default="", help="comma-separated (default: all of %s)" % ",".join(LANGS))
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_run)
    q = sub.add_parser("compare", help="join runs into one table; rc 1 on a difference or a missing cell")
    q.add_argument("dirs", nargs="+")
    q.add_argument("--write", required=True, help="the record directory")
    q.add_argument("--cases", default=str(CASES / "cases.json"),
                   help="the cases whose every output is expected ('-': only what the runs wrote)")
    q.set_defaults(fn=cmd_compare)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
