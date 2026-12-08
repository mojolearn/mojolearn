# SPDX-License-Identifier: Apache-2.0
"""THE CROSS-LANGUAGE IDENTITY CHECK (lane xlang-identity, Andrew 2026-12-06: "an adhoc test that lightly compares
bitwise identity across languages and gpus for certain select algos; should be a small test; store that evidence
somewhere organized in the repo"). Ad hoc: it is not part of `python -m mojolearn verify`, the release gate,
merge_checks or CI, and changes none of them. What a record is and how to add a device or a case:
verification/records/cross_language_identity/README.md.

    python3 tools/ops/xlang_identity.py run --device cpu|metal|sm_80|sm_89|gfx942 [--mode identical]
            [--langs c,cpp,go,rust,julia,python,r,mojo,matlab,lean] [--require c,python] --out <dir>
        builds and runs each language's runner (tests/xlang_identity/<lang>/) against the column's core library
        (MOJOLEARN_LIB_DIR, default build/capi; lib<mojolearn_core | mojolearn_core_<device>_identical>, the files
        tools/ops/capi_build.sh writes), hashes every output (SHA-256) and writes <dir>/rows.jsonl (one row per case,
        output and language) and <dir>/box.json (the commit, the library's file, SHA-256, ABI version and schema hash,
        what each language loads, the host, OS, CPU, GPU and driver, each toolchain's version). A linked runner (C,
        C++, Go, Rust, the R package) is checked to load THAT file (ldd / otool -L: `linked_core`), else its build
        fails; the dlopen adapters (Python, Julia, MATLAB) open MOJOLEARN_LIB_DIR/lib<MOJOLEARN_LIB_NAME>; the Mojo
        runner compiles the core in with the column's flags from `capi_build.sh --print-flags`. Identical mode only.
        Complete build and run logs: <dir>/logs/; the raw outputs: <dir>/raw/<lang>/ (never committed). A language
        whose toolchain is missing is a row with status "skipped: <why>", never dropped; an output of the wrong size is
        a failed row. stdout: one line per language and one summary line. rc 0 when every language ran (exit 0, every
        output written) or was skipped, 1 when one failed to build or run, 2 on a refused argument or a missing
        library.

    python3 tools/ops/xlang_identity.py compare <dir> [<dir> ...] --write <record_dir> [--cases <cases.json>]
        joins the rows of any number of runs (machines, devices, languages); writes <record_dir>/table.md (one row per
        case and output, one column per language x device, a cell the first 12 hex digits of its hash, a cell whose
        hash is not the row's most common one marked "(differs)") and table.json, and copies each run's rows.jsonl and
        box.json to <record_dir>/<host>-<device>/. rc 1 when a (case, output) has more than one hash among its ok
        cells, or fewer than two ok cells (nothing compared: the check cannot pass by doing nothing), or an expected
        cell (every case and output of --cases, for every language a run asked for) is missing or failed without a
        recorded skip, or a run's language failed to build or run (box.json), or a run is not identical; rc 0
        otherwise.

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
RECORD = ROOT / "verification/records/cross_language_identity/latest"
LANGS = ("c", "cpp", "go", "rust", "julia", "python", "r", "mojo", "matlab", "lean")
DEVICES = ("cpu", "metal", "sm_80", "sm_89", "gfx942")
# identical only: the contract is the same bits on every column; `fast` promises none, so a fast run would compare
# nothing (compare refuses a run of another mode too)
MODES = ("identical",)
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
        # what each language's runner loads (linked_core; the dlopen languages by MOJOLEARN_LIB_DIR / _LIB_NAME; the
        # Mojo runner compiles the core into itself): written to box.json beside the library's SHA-256
        self.loads = {}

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


def linked_core(r, lang, binary, log):
    """Checks that `binary` (a runner, or the R package's shared object) loads THE COLUMN'S library at run time, as
    the dynamic loader resolves it (ldd on Linux; otool -L on macOS, an @rpath name resolved through the rpaths the
    build gave: the core's directory, then the runtime's), and records that path in r.loads[lang]. A program linked
    against another file (a CPU library left in build/capi, an absolute install name of a library built elsewhere) is
    a FAILED build of that language, never a run whose rows would be recorded under this column's library."""
    want = r.library.resolve()
    base = r.library.name
    darwin = sys.platform == "darwin"
    cmd = ["otool", "-L", str(binary)] if darwin else ["ldd", str(binary)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=r.env)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Failed("%s could not read %s: %s" % (cmd[0], binary, e))
    with open(log, "a") as f:
        f.write("$ %s\n%s%s" % (" ".join(cmd), p.stdout, p.stderr))
    found = None
    for line in p.stdout.splitlines()[1 if darwin else 0:]:
        line = line.strip()
        if darwin:
            path = line.split(" (compatibility version")[0].strip()
            if Path(path).name != base:
                continue
            if path.startswith("@rpath/"):
                for d in (r.libdir, r.rtdir):
                    if (d / path[len("@rpath/"):]).is_file():
                        path = str(d / path[len("@rpath/"):])
                        break
            found = path
        else:
            name, _, rest = line.partition("=>")
            path = rest.strip().split(" (0x")[0].strip()
            if name.strip() != base and Path(path).name != base:
                continue
            found = path or "(not found)"
        break
    if found is None:
        raise Failed("%s does not load %s (%s: %s)" % (binary, base, cmd[0], log.relative_to(log.parents[1])))
    if not Path(found).is_file() or Path(found).resolve() != want:
        raise Failed("%s loads %s, not the column's library %s" % (binary, found, want))
    r.loads[lang] = str(want)


# Each language: prepare(run, log) builds what it needs and returns (argv of the runner without its two arguments,
# env, toolchain version). Raises Skip or Failed.


def prep_c(r, log):
    cc = need(os.environ.get("CC", "cc"))
    exe = r.bins / "xlang_c"
    rc = run_cmd([cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-I", r.capidir, "-I", BASE / "c", "-o", exe,
                  BASE / "c/run_cases.c"] + r.link_flags() + ["-lm"], log, r.env)
    build_or_fail(rc, "C build", log)
    linked_core(r, "c", exe, log)
    return [exe], r.env, first_line([cc, "--version"])


def prep_cpp(r, log):
    cxx = need(os.environ.get("CXX", "c++"))
    exe = r.bins / "xlang_cpp"
    rc = run_cmd([cxx, "-std=c++17", "-O1", "-Wall", "-I", ROOT / "cpp/include", "-I", r.capidir, "-I", BASE / "cpp",
                  "-o", exe, BASE / "cpp/run_cases.cpp"] + (["-pthread"] if LINUX else []) + r.link_flags(), log,
                 r.env)
    build_or_fail(rc, "C++ build", log)
    linked_core(r, "cpp", exe, log)
    return [exe], r.env, first_line([cxx, "--version"])


def prep_go(r, log):
    go = need("go")
    env = dict(r.env, CGO_ENABLED="1", CGO_CFLAGS="-I%s" % r.capidir, CGO_LDFLAGS=" ".join(r.link_flags()),
               GOWORK="off", GOFLAGS="-mod=mod")
    exe = r.bins / "xlang_go"
    rc = run_cmd([go, "build", "-o", exe, "."], log, env, cwd=BASE / "go")
    build_or_fail(rc, "Go build", log)
    linked_core(r, "go", exe, log)
    return [exe], r.env, first_line([go, "version"])


def prep_rust(r, log):
    cargo = need("cargo")
    target = r.build / "rust"
    rc = run_cmd([cargo, "build", "--release", "--manifest-path", BASE / "rust/Cargo.toml", "--target-dir", target],
                 log, r.env)
    build_or_fail(rc, "Rust build", log)
    linked_core(r, "rust", target / "release/xlang_rust", log)
    return [target / "release/xlang_rust"], r.env, first_line([need("rustc"), "--version"])


def prep_julia(r, log):
    julia = need("julia")
    project = "--project=%s" % (ROOT / "julia/Mojolearn.jl")
    # instantiate and precompile once here, so the run's log holds the run only
    rc = run_cmd([julia, project, "-e", "using Pkg; Pkg.instantiate(); using Mojolearn"], log, r.env)
    build_or_fail(rc, "Julia precompile", log)
    # julia/Mojolearn.jl/src/runtime.jl dlopens MOJOLEARN_LIB_DIR/lib<MOJOLEARN_LIB_NAME> (both set by Run)
    r.loads["julia"] = str(r.library.resolve())
    return [julia, project, BASE / "julia/run_cases.jl"], r.env, first_line([julia, "--version"])


def prep_python(r, log):
    py = os.environ.get("XLANG_PYTHON") or sys.executable
    path = str(ROOT / "python_capi") + (os.pathsep + r.env["PYTHONPATH"] if r.env.get("PYTHONPATH") else "")
    env = dict(r.env, PYTHONPATH=path)
    if run_cmd([py, "-c", "import numpy"], log, env) != 0:
        raise Skip("numpy is not importable by %s (the runner needs it)" % py)
    # python_capi/mojolearn_capi/_runtime.py dlopens MOJOLEARN_LIB_DIR/lib<MOJOLEARN_LIB_NAME> (both set by Run)
    r.loads["python"] = str(r.library.resolve())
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
    shared = [p for p in (lib / "mojolearn/libs").glob("mojolearn.*") if p.suffix in (".so", ".dylib", ".dll")]
    if not shared:
        raise Failed("R package install wrote no mojolearn shared object under %s" % (lib / "mojolearn/libs"))
    linked_core(r, "r", shared[0], log)
    libs = str(lib) + (os.pathsep + r.env["R_LIBS"] if r.env.get("R_LIBS") else "")
    return [rscript, BASE / "r/run_cases.R"], dict(r.env, R_LIBS=libs), first_line([R, "--version"])


def column_flags(r, log):
    """The column's compile flags from their ONE source, tools/ops/capi_build.sh --print-flags (the flags it builds the
    C library of that target and mode with): the Mojo adapter compiles the core into the program, so its column is the
    build's."""
    target = "host" if r.device == "cpu" else r.device
    cmd = ["bash", ROOT / "tools/ops/capi_build.sh", "--target", target, "--mode", r.mode, "--print-flags"]
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=str(ROOT), env=r.env,
                           timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Failed("capi_build.sh --print-flags could not run: %s" % e)
    with open(log, "a") as f:
        f.write("$ %s\n%s%s" % (" ".join(str(c) for c in cmd), p.stdout, p.stderr))
    if p.returncode != 0:
        raise Failed("capi_build.sh --print-flags failed (rc %d): %s" % (p.returncode, log.relative_to(log.parents[1])))
    return p.stdout.split()


def prep_mojo(r, log):
    if (ROOT / "pixi.toml").is_file() and shutil.which("pixi"):
        mojo = ["pixi", "run", "mojo"]
    else:
        mojo = [need("mojo")]
    exe = r.bins / "xlang_mojo"
    jobs = os.environ.get("MOJOLEARN_COMPILE_JOBS", "1")
    rc = run_cmd(mojo + ["build", "-j", jobs] + column_flags(r, log) +
                 ["-I", ".", "-I", "tests/xlang_identity/mojo", "-o", exe, "tests/xlang_identity/mojo/run_cases.mojo"],
                 log, r.env)
    build_or_fail(rc, "Mojo build", log)
    # no library: the core is compiled into the runner with the column's flags; the record is the program's own bytes
    r.loads["mojo"] = "compiled in: %s sha256 %s" % (exe, sha256_file(exe))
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
    # the MEX dlopens MOJOLEARN_LIB_DIR/lib<MOJOLEARN_LIB_NAME> at its first model (matlab/mojolearn/build_mojolearn.m;
    # MOJOLEARN_LIB_NAME set, run_cases.m does not call Model.use)
    r.loads["matlab"] = str(r.library.resolve())
    return ("matlab", tool, runner.parent), r.env, version


def prep_lean(r, log):
    """lane lean4: the runner is its own Lake package over the adapter's (tests/xlang_identity/lean/lakefile.lean
    requires lean/); `lake build` builds the adapter, its C shim and the runner on every core (Lake's own job count).
    The adapter's generated files come from python3 tools/ops/gen_adapters.py --lang lean."""
    lake = need("lake")
    pkg = BASE / "lean"
    if not (ROOT / "lean/Mojolearn/Generated.lean").is_file():
        raise Failed("lean/Mojolearn/Generated.lean is missing: run python3 tools/ops/gen_adapters.py --lang lean")
    rc = run_cmd([lake, "build"], log, r.env, cwd=pkg)
    build_or_fail(rc, "Lean build", log)
    # lean/c/mojolearn_lean.c dlopens MOJOLEARN_LIB_DIR/lib<MOJOLEARN_LIB_NAME> (both set by Run)
    r.loads["lean"] = str(r.library.resolve())
    return [pkg / ".lake/build/bin/xlang_lean"], r.env, first_line([lake, "--version"])


PREP = {"c": prep_c, "cpp": prep_cpp, "go": prep_go, "rust": prep_rust, "julia": prep_julia, "python": prep_python,
        "r": prep_r, "mojo": prep_mojo, "matlab": prep_matlab, "lean": prep_lean}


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
                want = 1
                for e in shape or []:
                    want *= e
                row["elements"] = row["nbytes"] // ITEM[dtype]
                # an output of the wrong size (an empty file, a truncated write, a wider or narrower element type) is a
                # FAILED cell, never an ok one: every runner writing the same wrong bytes must not compare equal
                row["size_ok"] = shape is not None and row["nbytes"] == want * ITEM[dtype]
                if row["size_ok"]:
                    row["status"] = "ok"
                else:
                    row["status"] = "failed: %d bytes written, cases.json expects %s %s (%d bytes)" % (
                        row["nbytes"], dtype, shape, want * ITEM[dtype])
        rows.append(row)
    ok = sum(1 for x in rows if x["status"] == "ok")
    if state == "ran" and (ok < len(rows) or rc != 0):
        # a runner that exits nonzero after writing every output (a crash at teardown, a refusal it printed) failed too
        state = "run_failed"
    return dict(language=lang, state=state, why=why, version=version, rc=rc, ok=ok, cells=len(rows),
                seconds=round(time.time() - t0, 1)), rows


def library_info(r):
    """The library's file, SHA-256 and, asked of the library itself, its ABI version, schema hash, version and
    column (ctypes; the Mojo runtime libraries opened first, as python_capi does)."""
    info = dict(file=r.library.name, path=str(r.library), resolved=str(r.library.resolve()),
                sha256=sha256_file(r.library))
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
    langs = [x for x in args.langs.split(",") if x] if args.langs else list(LANGS)
    unknown = [x for x in langs if x not in LANGS]
    if unknown:
        print("xlang_identity: unknown language(s) %s (known: %s)" % (",".join(unknown), ",".join(LANGS)))
        return 2
    required = [x for x in args.require.split(",") if x]
    if [x for x in required if x not in langs]:
        print("xlang_identity: --require %s names a language not in --langs %s" % (args.require, ",".join(langs)))
        return 2
    r = Run(args)
    if not r.library.is_file():
        print("xlang_identity: %s is missing: tools/ops/capi_build.sh --target %s --mode %s builds it" % (
            r.library, "host" if args.device == "cpu" else args.device, args.mode))
        return 2
    for d in (r.logs, r.bins, r.build, r.raw):
        d.mkdir(parents=True, exist_ok=True)
    outputs = expected_outputs(load_cases(CASES / "cases.json"))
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
    for lang in required:
        # a required language that was skipped (its toolchain missing) is a FAILED language here, in its rows and in
        # box.json, so compare fails on it too; never a recorded skip
        if summaries[lang]["state"] == "skipped":
            summaries[lang]["state"] = "build_failed"
            summaries[lang]["why"] = "required here, but " + summaries[lang]["why"]
            for row in rows[lang]:
                row["status"] = "failed: " + summaries[lang]["why"]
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
        languages={lang: dict({k: summaries[lang][k] for k in ("state", "why", "rc", "ok", "cells", "seconds")},
                              loads=r.loads.get(lang))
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


def compare(run_dirs, record_dir, cases_path=None, *, expected=None, verdicts=(), by_device=False, show="hash",
            title="Cross-language identity table", tool="tools/ops/xlang_identity.py compare"):
    """Joins the runs' rows; writes the table and copies the runs' records; returns (rc, problems).

    The custom-model evidence (tools/ops/custom_model_evidence.py, lane custom-evidence) uses this same compare with:
    `expected` its [(case, output, dtype)] instead of a cases file; `verdicts` the (case, output) pairs whose cell is a
    verdict word written by the core's own comparison (verify-model of another machine's saved model): each ok cell
    must say MATCH, and one cell is enough (the comparison happened inside the run); `by_device` one column per device
    (one adapter); `show="verdict"` cells MATCH / DIFFER instead of hash prefixes; `title` and `tool` the table's
    words."""
    verdicts = set(verdicts)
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
            label = ("%s" % run["device"] if by_device else "%s/%s" % (lang, run["device"])) + (
                "" if run["mode"] == "identical" else "/" + run["mode"])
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
    if expected is not None:
        for cid, name, dtype in expected:
            pairs.append((cid, name))
            dtypes[(cid, name)] = dtype
    elif cases_path is not None:
        for cid, name, dtype, _ in expected_outputs(load_cases(cases_path)):
            pairs.append((cid, name))
            dtypes[(cid, name)] = dtype
    for run in runs:
        if expected is not None:
            break  # the caller's list is the whole list (a run's skipped peer rows are not expected)
        for row in run["rows"]:
            key = (row["case"], row["output"])
            if key not in dtypes:
                pairs.append(key)
                dtypes[key] = row.get("dtype")
    cells = {key: {} for key in pairs}
    for i, run in enumerate(runs):
        for row in run["rows"]:
            label = col_of.get((i, row["language"]))
            if label is not None and (row["case"], row["output"]) in cells:
                cells[(row["case"], row["output"])][label] = row
    problems, table_rows = [], []
    for run in runs:
        # the contract is `identical` (fast promises no identical bits across columns: nothing to compare)
        if run["mode"] != "identical":
            problems.append("%s: mode %s; only identical runs are compared" % (run["dir"], run["mode"]))
        # a language whose build or run failed fails the compare even when every output it wrote is ok (a runner that
        # exited nonzero after writing them)
        for lang, info in sorted((run["box"].get("languages") or {}).items()):
            if info.get("state") in ("build_failed", "run_failed"):
                problems.append("%s/%s: %s (rc %s) %s" % (lang, run["device"], info.get("state"), info.get("rc"),
                                                          info.get("why") or ""))
    labels = [c["label"] for c in columns]

    def cell_ok(row):
        # an ok row whose size is wrong (size_ok false: written by an older run tool) is a failed cell
        return row["status"] == "ok" and row.get("size_ok", True) is not False

    for key in pairs:
        got = cells[key]
        ok = [(label, got[label]["sha256"]) for label in labels if label in got and cell_ok(got[label])]
        counts = collections.Counter(h for _, h in ok)
        reference = None
        if counts:
            best = max(counts.values())
            reference = next(h for _, h in ok if counts[h] == best)  # ties: the first column's
        differs = [label for label, h in ok if h != reference]
        if key in verdicts:
            # a verdict cell: the core compared inside the run; every ok cell must be MATCH, one is enough
            differs = [label for label, h in ok if h != "MATCH"]
            if differs:
                problems.append("%s.%s: the core's verdict is not MATCH in %s" % (key[0], key[1], ", ".join(differs)))
            if not ok:
                problems.append("%s.%s: no ok cell: nothing was compared" % key)
        elif len(counts) > 1:
            problems.append("%s.%s: %d hashes among %d ok cells; differing: %s" % (
                key[0], key[1], len(counts), len(ok), ", ".join(differs)))
        if key not in verdicts and len(ok) < 2:
            # the test cannot pass by doing nothing: an output that fewer than two columns produced compared nothing
            # (every language skipped, failed or absent but one)
            problems.append("%s.%s: %d ok cell(s): nothing was compared" % (key[0], key[1], len(ok)))
        out_cells = {}
        for label in labels:
            row = got.get(label)
            if row is None:
                problems.append("%s.%s: %s is missing (no row, no recorded skip)" % (key[0], key[1], label))
                out_cells[label] = dict(state="missing")
            elif cell_ok(row):
                out_cells[label] = dict(state="differs" if label in differs else "ok", sha256=row["sha256"],
                                        nbytes=row.get("nbytes"), size_ok=row.get("size_ok", True))
            elif row["status"].startswith("skipped"):
                out_cells[label] = dict(state="skipped", status=row["status"])
            else:
                status = row["status"] if row["status"] != "ok" else "failed: %s bytes, the wrong size" % row.get("nbytes")
                problems.append("%s.%s: %s %s" % (key[0], key[1], label, status[:200]))
                out_cells[label] = dict(state="failed", status=status)
        table_rows.append(dict(case=key[0], output=key[1], dtype=dtypes.get(key), hashes=len(counts),
                               differs=differs, cells=out_cells))
    # ONE COPY (Andrew, 2026-12-07): the record directory holds the last comparison only. What an earlier comparison
    # wrote there (its table and its runs' directories) is removed first; git history keeps the older ones.
    record = Path(record_dir)
    if (record / "table.json").is_file():
        for old in record.iterdir():
            if old.name == "README.md":
                continue
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    record.mkdir(parents=True, exist_ok=True)
    stamp = dict(date=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 commits=sorted({str(run["box"].get("commit")) for run in runs}),
                 library_versions=sorted({str((run["box"].get("library") or {}).get("version")) for run in runs}),
                 identical=not problems, outputs=len(table_rows), columns=len(columns))
    (record / "table.json").write_text(json.dumps(dict(stamp=stamp, columns=columns, rows=table_rows,
                                                       problems=problems), indent=2, sort_keys=True) + "\n")
    if show == "verdict":
        how = ("A cell is MATCH when that output's digest is the row's most common one and DIFFER when it is not; a "
               "verdict row's cell is the core's own verdict for another machine's saved model. table.json has the "
               "digests.")
    else:
        how = ("A cell is the first 12 hex digits of the SHA-256 of that output's bytes; `(differs)` marks a hash that "
               "is not the row's most common one.")
    md = ["# %s" % title, "",
          "Written by `%s`. %s `skip`, `FAIL` and `MISSING` are a recorded skip, a failed cell and an absent one "
          "(table.json has their texts)." % (tool, how), "",
          "Library version %s, commit %s, compared %s: %s (%d outputs, %d columns). This directory holds the last "
          "comparison only; each run overwrites it." % (
              ", ".join(stamp["library_versions"]), ", ".join(stamp["commits"]), stamp["date"],
              "IDENTICAL" if stamp["identical"] else "%d PROBLEMS" % len(problems), len(table_rows), len(columns)), "",
          "| case | output | dtype | " + " | ".join(labels) + " |",
          "|---|---|---|" + "---|" * len(labels)]
    for t in table_rows:
        shown = []
        for label in labels:
            c = t["cells"][label]
            if c["state"] in ("ok", "differs") and show == "verdict":
                if (t["case"], t["output"]) in verdicts:
                    shown.append(c["sha256"] if c["state"] == "ok" else "**%s**" % c["sha256"])
                else:
                    shown.append("MATCH" if c["state"] == "ok" else "**DIFFER**")
            elif c["state"] in ("ok", "differs"):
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
    p.add_argument("--require", default="", help="comma-separated languages that must run here: a skip of one fails "
                                                 "the run (rc 1) instead of being a recorded skip")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_run)
    q = sub.add_parser("compare", help="join runs into one table; rc 1 on a difference or a missing cell")
    q.add_argument("dirs", nargs="+")
    q.add_argument("--write", default=str(RECORD), help="the record directory, overwritten (default: the repo's one "
                                                        "copy, verification/records/cross_language_identity/latest)")
    q.add_argument("--cases", default=str(CASES / "cases.json"),
                   help="the cases whose every output is expected ('-': only what the runs wrote)")
    q.set_defaults(fn=cmd_compare)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
