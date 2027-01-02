#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Where does the compiler's contraction choice reach IDENTICAL arithmetic? (the C library's split build)

RESTORED (lane w77-census, 2026-12-14) from tools/contraction_census.py (deleted in 926415f6e6 with the old Python
package's binding build, because it drove bindings/build_*.sh; text at 59f6732427). It was the only static audit of the
claim "IDENTICAL arithmetic does not depend on the compiler's contraction mode", and nothing replaced it: the PTX .rn
pin (tools/ops/ptx_contract.py) and the native cubin audit (tools/ops/cubin_contract.py) read the shipped bytes, where
an intended `fma.rn` and one LLVM fused out of a multiply and an add look the same. Finding of 2026-12-14 it would
have caught: the NVIDIA pinned multiply spelled `fma(a, b, -0.0)` was folded to a plain multiply and fused with the
add after it (signal_check on the L40S, one unit in the last place, GPU job nvc1-0003). The compare logic, the
instruction patterns, the FAST-only tables, `locate` and the self-test are the old ones; what changed is WHAT it
builds: each library unit of the split C library (tools/ops/capi_units.json: the front and its family units), staged
and flagged exactly as tools/ops/capi_split.py `build` stages and flags them (its `stage`, `target_flags`, `plan`,
`read_peaks`, `MemoryGate` and compile_sched's order and turn, imported, never copied), compiled with `--emit asm`.

WHY. `mojo build` fuses `a*b + c` into one fma by default (`--fp-mode contract=fast`). An expression the default build
fuses and a `contract=off` build does not is an expression whose bits rest on every backend's LLVM making the same
choice. This tool finds such sites WITHOUT a GPU: it builds each unit's assembly twice, with and without contraction,
and compares the fused multiply-adds per function (host assembly) or kernel (the PTX / AMDGCN the GPU targets write).

    python3 tools/ops/contraction_census.py build --out DIR --target T[,T..] --mode M[,M..]
        [--only front,stats] [--define NAME[=V]]... [--workers N] [--reserve-gib G] [--reserve-cores C]
        [--peaks [T=]peaks.tsv]... [--cache-dir D] [--keep-cache] [--keep-stage] [--force] [--debug]
        T: host (the machine's own CPU column: x86-64-v3 on Linux x86-64, apple-m1 on macOS), sm_80 / sm_89 (PTX),
           gfx942 (AMDGCN); the GPU targets build on Linux only (tools/ops/capi_build.sh --print-flags refuses them
           elsewhere). Every target is the `identical` library: the claim is about IDENTICAL arithmetic.
        M: default, or off (`--fp-mode contract=off`).
        Each unit's `mojo build -j 1 --emit asm` writes DIR/<T>/<M>/<unit>/<unit>.s and the GPU target's kernel
        sidecars (.ptx / .amdgcn) beside it. The units of every target and mode run SIDE BY SIDE in one pool: workers
        from the cores this process may use, each compile admitted while the running compiles' peaks fit the memory
        (capi_split.MemoryGate; the box ledger's room too when run as a box job's unit), the longest first
        (compile_sched.order over THIS target's measured compiler seconds). Peaks: this target's compile history, else
        its --peaks T=PATH, else --peaks PATH / the newest peaks.tsv of the checkout, else capi_split's module
        estimate. (An `--emit asm` compile skips the link; the same unit's shared-library peak plans it.)
        A PRIVATE Mojo cache per target and mode (--cache-dir, default DIR/.mojo_cache_private, removed when the build
        ends unless --keep-cache): an `--emit asm` run must never write the shared compile cache (a probe once poisoned
        it with text entries). It never writes build/capi or any library directory (refused in words), and it sets no
        environment variable of capi_split.KEY_ENV: only the children's MODULAR_CACHE_DIR is set, in their own copy.
        A unit whose OK file holds the same key (commit, flags) is not rebuilt unless --force; a dirty tree always is.
    python3 tools/ops/contraction_census.py compare DIR/T/default DIR/T/off [--json F] [--allow FILE] [--no-pin]
        Per function (host asm) or kernel (PTX / AMDGCN sidecars): the count of fused multiply-adds in each build. A
        function whose counts differ is a CONTRACTION SITE. For PTX it also counts, in the default build, plain
        `mul.f32/f64` results consumed by a plain `add/sub`, which ptxas may fuse on its own: counted on the PTX AS THE
        LIBRARY SHIPS IT, after the .rn pin's rewrite (ptx_contract.rewrite_ptx, which every identical NVIDIA library
        of the split build gets), so a pair the pin makes `.rn` is reported (ptx_plain_pairs_raw) and is not a site;
        --no-pin counts the raw pairs as sites (the old tool's reading, for a build with MOJOLEARN_PTX_RN_PIN=0).
        --allow FILE (default tools/ops/contraction_census_allow.tsv): reviewed sites, one per line,
        `<function or kernel name, fnmatch glob><TAB><reason>`; a site it names is listed ALLOWED with its reason and
        does not fail; an entry with no reason is refused; an entry that names no site is listed STALE. The goal is an
        empty file. Prints one `UNIT <unit> sites=N allowed=N fast_only=N` line per unit. Exit 1 if any site or
        unpaired file.
    python3 tools/ops/contraction_census.py locate DIR/T/default-g DIR/T/off-g [--json F]
        From builds made with `build --debug` (line tables): the SOURCE LINES whose fused multiply-adds differ, and the
        PTX plain mul->add pairs by source line. Exit 1 if any.
    python3 tools/ops/contraction_census.py --self-test

On the CPU box: tools/ops/contraction_census_job.sh (tools/cpu_central.sh census <sha>), which builds, compares and
writes SUMMARY.md with the sites per unit and the busy cores of total.

A clean census is a static check of the claim on the targets it builds. Metal is not among them (the Apple compiler
runs in the driver, and the AIR the Metal library embeds is audited by tools/ops/air_contract.py for fast-math flags,
not for fusion), so the Metal half of the claim is the contract=off column comparison (docs/CONTRACTION.md). What
ptxas does with the PTX (the sm_89 library ships cubin compiled by the pinned ptxas with --fmad=false;
tools/ops/cubin_contract.py) and what the AMD assembler does with AMDGCN text are past what this reads.

PARALLEL PLAN (AGENTS.md hard rules): the units of every target and mode are independent compiles of one thread each
(-j 1, AGENTS.md "One compiler thread per unit, units side by side"), run side by side up to the cores and the memory.
Staging (file copies), the closure walk of `plan` and the compare (text scans of a few hundred files, seconds) are serial
by nature.
"""
import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
#: the Mojo import root: every staged module path, and every line-table path below, is relative to it
SRC = REPO / "src"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import capi_split  # noqa: E402  (staging, the column's flags, the plan, peaks, the memory gate: imported, never copied)
import compile_outcome  # noqa: E402  (exit 0 without the file it was to write is not a compile)
import compile_sched  # noqa: E402  (the start order and the admission turn)
import ptx_contract  # noqa: E402  (the .rn pin's rewrite: PTX pairs are counted on the PTX as it ships)

TARGETS = ("host", "sm_80", "sm_89", "gfx942")
MODES = ("default", "off")
#: the library mode every census target is built in: the claim is about IDENTICAL arithmetic
LIB_MODE = "identical"
DEFAULT_ALLOW = HERE / "contraction_census_allow.tsv"
STAGE_DIR = ".stage"
CACHE_DIR = ".mojo_cache_private"


# --- build ---------------------------------------------------------------------------------------------------------


def census_flags(lib_flags, mode, defines=()):
    """The compile flags of one census compile: the column's library flags (capi_split.target_flags) less what does not
    apply to an assembly build (-Xlinker pairs: the macOS link floor; -j, --emit and -o are this tool's own), plus the
    --define arms, plus `--fp-mode contract=off` for the off build."""
    out = []
    i = 0
    while i < len(lib_flags):
        a = lib_flags[i]
        if a in ("-Xlinker", "-j", "--emit", "-o"):
            i += 2
            continue
        out.append(a)
        i += 1
    for d in defines:
        out += ["-D", d]
    if mode == "off":
        out += ["--fp-mode", "contract=off"]
    return out


def compile_command(tree, root, out_s, flags):
    """One unit's assembly compile, run from its own output directory (so whatever the compiler writes beside the
    output, the GPU kernels' sidecars included, lands in that unit's directory and nowhere shared). The staged tree is
    the import root, as capi_split.compile_one's `-I .` from inside it."""
    return (["mojo", "build", "-j", "1", "--emit", "asm"] + list(flags)
            + ["-I", str(tree), "-o", str(out_s), str(Path(tree) / root)])


def child_env(base, cache):
    """The environment of one census compile: a COPY of `base` with only MODULAR_CACHE_DIR set (the private cache).
    No variable of capi_split.KEY_ENV is set or changed, here or in the caller."""
    env = dict(base)
    env["MODULAR_CACHE_DIR"] = str(cache)
    return env


def out_problems(out):
    """Why `out` may not hold a census, in words ([] when it may): never build/capi* (the libraries' directories), never
    inside the Mojo source tree, never a directory that holds a split build's manifest or a library."""
    out = Path(out).resolve()
    problems = []
    build = (REPO / "build").resolve()
    try:
        rel = out.relative_to(build)
        if rel.parts and rel.parts[0].startswith("capi"):
            problems.append("%s is under build/%s, a library directory of the C library build" % (out, rel.parts[0]))
    except ValueError:
        pass
    try:
        out.relative_to(SRC.resolve())
        problems.append("%s is inside the Mojo source tree %s" % (out, SRC))
    except ValueError:
        pass
    if out.is_dir():
        if (out / "units.json").exists():
            problems.append("%s holds a split build's units.json (a library directory)" % out)
        libs = sorted(p.name for p in out.glob("libmojolearn_*"))
        if libs:
            problems.append("%s holds libraries (%s)" % (out, ", ".join(libs[:3])))
    return problems


def mode_dir(mode, debug):
    return mode + ("-g" if debug else "")


def source_key(flags):
    """The key an OK file records: the commit, and the flags. None when the tree is dirty (then nothing is reused)."""
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    if dirty:
        return None
    return json.dumps({"commit": head, "flags": list(flags)}, sort_keys=True)


def plan_items(targets, modes, units, need_of, took_of):
    """The start order of every (target, mode, unit) compile: item names `<target>/<mode>/<unit>`, compile_sched.order
    over the compiler seconds measured for that target (`took_of(target, unit)` or None) and the memory
    (`need_of(target, unit)` GiB). Returns (sequence, need)."""
    names, need, took = [], {}, {}
    for t in targets:
        for md in modes:
            for u in units:
                n = "%s/%s/%s" % (t, md, u)
                names.append(n)
                need[n] = float(need_of(t, u))
                s = took_of(t, u)
                if s is not None:
                    took[n] = float(s)
    return compile_sched.order(names, need, took), need


def peaks_paths(values, targets):
    """{target: the peaks.tsv that plans its compiles}: `T=PATH` for that target, a bare PATH for every target without
    its own, else the checkout's newest (capi_split.newest_peaks; "" when there is none)."""
    own, common = {}, ""
    for v in values or ():
        t, eq, path = v.partition("=")
        if eq and t in TARGETS:
            own[t] = path
        else:
            common = v
    fallback = common or capi_split.newest_peaks()
    return {t: own.get(t, fallback) for t in targets}


def sidecar_counts(dest):
    counts = {"s": 0, "ptx": 0, "amdgcn": 0, "other": 0}
    for p in Path(dest).rglob("*"):
        if not p.is_file() or p.name in ("OK", "command.txt", "compile.log"):
            continue
        counts[{".s": "s", ".ptx": "ptx", ".amdgcn": "amdgcn"}.get(p.suffix, "other")] += 1
    return counts


def device_kind(target):
    return "ptx" if target.startswith("sm_") else ("amdgcn" if target.startswith("gfx") else None)


def cmd_build(ns):
    targets = [t for t in ns.target.split(",") if t]
    modes = [x for x in ns.mode.split(",") if x]
    bad = [t for t in targets if t not in TARGETS] + [x for x in modes if x not in MODES]
    if bad or not targets or not modes:
        print("contraction_census: --target is a list of %s, --mode of %s; got %s"
              % (",".join(TARGETS), ",".join(MODES), " ".join(bad) or "nothing"))
        return 2
    problems = out_problems(ns.out)
    if problems:
        print("contraction_census: REFUSING --out: " + "; ".join(problems))
        return 2
    m = capi_split.load_map()
    problems = capi_split.check(m)
    if problems:
        print("contraction_census: the unit map does not hold:\n  " + "\n  ".join(problems))
        return 2
    out = Path(ns.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    flags = {}
    for t in targets:
        try:
            lib = capi_split.target_flags(t, LIB_MODE)
        except subprocess.CalledProcessError as exc:
            print("contraction_census: REFUSING: tools/ops/capi_build.sh --print-flags refused --target %s on this "
                  "machine (rc %s; the GPU targets build on Linux)" % (t, exc.returncode))
            return 2
        for md in modes:
            flags[(t, md)] = census_flags(lib, md, ns.define)
    tree = out / STAGE_DIR
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    cache_root = Path(ns.cache_dir).resolve() if ns.cache_dir else out / CACHE_DIR
    began = time.time()
    try:
        roots = capi_split.stage(m, tree)
        if ns.only:
            wanted = {u for u in ns.only.split(",") if u}
            unknown = sorted(wanted - {r[0] for r in roots})
            if unknown:
                print("contraction_census: REFUSING: --only names no staged root: %s (roots: %s)"
                      % (" ".join(unknown), " ".join(sorted(r[0] for r in roots))))
                return 2
            roots = [r for r in roots if r[0] in wanted]
        root_of = dict(roots)
        # the memory each compile needs: this target's measured peak (compile_sched's history), else that target's
        # peaks.tsv (--peaks T=PATH, else --peaks PATH, else the checkout's newest: capi_split.read_peaks), else
        # capi_split's module estimate (`plan`, read once: it does not depend on the target)
        peaks_path = peaks_paths(ns.peaks, targets)
        peaks = {t: capi_split.read_peaks(peaks_path[t]) for t in targets}
        rows, _seams = capi_split.plan(m, tree, roots, {})
        est = {r["unit"]: r["est_gib"] for r in rows}
        history = {t: compile_sched.history_for(t, LIB_MODE, None, REPO, peaks_path[t]) for t in targets}
        target_peaks = {t: compile_sched.target_peaks(history[t]) for t in targets}

        def need_of(t, u):
            return target_peaks[t].get(u) or peaks[t].get(u) or est[u]

        def took_of(t, u):
            row = history[t].get(u)
            return row["compiler_s"] if row else None

        sequence, need = plan_items(targets, modes, [r[0] for r in roots], need_of, took_of)
        turn = compile_sched.Turn(sequence)
        cores = max(1, capi_split.fanout.cores_allowed() - ns.reserve_cores)
        gate = capi_split.MemoryGate(ns.reserve_gib, ledger=capi_split.BoxLedger.from_env())
        workers = ns.workers or max(1, min(cores, len(sequence)))
        mojo_on_path = shutil.which("mojo") is not None
        print("contraction_census: %s x %s, %d compiles, up to %d at once (%d cores allowed, %.0f GiB for compiles, "
              "peaks: %s) -> %s" % (",".join(targets), ",".join(modes), len(sequence), workers, cores, gate.base,
                                    "measured" if any(target_peaks.values()) or any(peaks.values()) else "estimated",
                                    out),
              flush=True)
        print("contraction_census: order: %s" % " ".join(sequence), flush=True)
        keys = {k: source_key(v) for k, v in flags.items()}
        lock = threading.Condition()
        results = {}
        started_at = time.time()

        def run(item):
            t, md, unit = item.split("/")
            dest = out / t / mode_dir(md, ns.debug) / unit
            key = keys[(t, md)]
            ok = dest / "OK"
            if not ns.force and key is not None and ok.is_file() and ok.read_text() == key:
                with lock:
                    turn.started(item)
                    lock.notify_all()
                results[item] = {"unit": unit, "rc": 0, "cached": True, "files": sidecar_counts(dest)}
                return
            with lock:
                while (gate.n >= workers or not turn.may_start(item, need, gate.fits)
                       or not gate.admit(need[item])):
                    lock.wait(timeout=30.0)
                turn.started(item)
                lock.notify_all()
            waited = time.time() - started_at
            try:
                if dest.exists():
                    shutil.rmtree(dest)
                dest.mkdir(parents=True)
                cache = cache_root / ("%s-%s" % (t, mode_dir(md, ns.debug)))
                cache.mkdir(parents=True, exist_ok=True)
                fl = list(flags[(t, md)]) + (["--debug-level", "line-tables"] if ns.debug else [])
                cmd = compile_command(tree, root_of[unit], dest / (unit + ".s"), fl)
                (dest / "command.txt").write_text(" ".join(cmd) + "\n")
                shell = ["bash", "-c", 'cd "$1" && shift && exec "$@"', "_", str(dest)] + compile_sched.time_prefix() + cmd
                if not mojo_on_path:
                    shell = ["pixi", "run", "--manifest-path", str(REPO / "pixi.toml")] + shell
                t0 = time.time()
                log = dest / "compile.log"
                with open(log, "wb") as sink:
                    rc = subprocess.run(shell, stdout=sink, stderr=subprocess.STDOUT, cwd=str(REPO),
                                        env=child_env(os.environ, cache)).returncode
                used = compile_sched.usage(log.read_text(errors="replace"))
                files = sidecar_counts(dest)
                if rc == 0 and compile_outcome.artifact_state(dest / (unit + ".s"))[0] != "ok":
                    rc = compile_outcome.NO_ARTIFACT_RC   # (exit 0 and no assembly: not compiled, and never cached)
                if rc == 0 and key is not None:
                    ok.write_text(key)
                results[item] = {"unit": unit, "rc": rc, "cached": False, "seconds": int(time.time() - t0),
                                 "wait_s": int(waited), "peak_gib": used["peak_gib"], "user_s": used["user_s"],
                                 "real_s": used["real_s"], "files": files}
            finally:
                with lock:
                    gate.finish(need[item])
                    lock.notify_all()
            r = results[item]
            print("contraction_census: %-6s %-7s %-14s rc=%-3d %5ds peak=%s GiB wait=%ds files: s=%d ptx=%d amdgcn=%d%s"
                  % (t, md, unit, r["rc"], r["seconds"], "?" if r["peak_gib"] < 0 else "%.1f" % r["peak_gib"],
                     r["wait_s"], files["s"], files["ptx"], files["amdgcn"],
                     "" if r["rc"] == 0 else " (see %s)" % log), flush=True)

        threads = [threading.Thread(target=run, args=(item,)) for item in sequence]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    finally:
        if not ns.keep_stage:
            shutil.rmtree(tree, ignore_errors=True)
        if not ns.keep_cache:
            shutil.rmtree(cache_root, ignore_errors=True)
    failed = sorted(i for i, r in results.items() if r["rc"] != 0)
    missing = sorted(set(sequence) - set(results))
    refusals = []
    for t in targets:
        kind = device_kind(t)
        if not kind:
            continue
        for md in modes:
            got = [r for i, r in results.items() if i.startswith("%s/%s/" % (t, md)) and r["rc"] == 0]
            if got and len(got) == len(roots) and not any(r["files"][kind] for r in got):
                refusals.append("%s/%s: no unit wrote a .%s sidecar: `--emit asm` did not give the kernels' device "
                                "assembly beside the host assembly (files seen: %s)"
                                % (t, md, kind, sorted({p.name for p in (out / t / mode_dir(md, ns.debug)).rglob("*")
                                                         if p.is_file()})[:8]))
    for t in targets:
        for md in modes:
            d = out / t / mode_dir(md, ns.debug)
            d.mkdir(parents=True, exist_ok=True)
            rows = {i.split("/")[2]: r for i, r in results.items() if i.startswith("%s/%s/" % (t, md))}
            (d / "census.json").write_text(json.dumps({
                "schema": "mojolearn.contraction-census.v1", "target": t, "mode": md, "library_mode": LIB_MODE,
                "flags": flags[(t, md)], "key": keys[(t, md)], "units": rows}, indent=1, sort_keys=True) + "\n")
    for r in refusals:
        print("contraction_census: REFUSING: " + r)
    print("contraction_census: wall=%ds compiles=%d failed=%d not_run=%d -> %s"
          % (int(time.time() - began), len(sequence), len(failed), len(missing), out))
    for i in failed + missing:
        print("contraction_census: FAILED %s" % i)
    return 1 if failed or missing or refusals else 0


# --- the comparison (the old tool's, line for line; PTX pairs counted after the pin) ------------------------------

HOST_FUSED = re.compile(
    r"^\s*(fmadd|fmsub|fnmadd|fnmsub|fmla|fmls|vfn?m(add|sub)(sub|add)?\d{3}[sp][sd])\b"
)
AMD_FUSED = re.compile(
    r"^\s*(v_fma_f(16|32|64)|v_fmac_f(16|32|64)|v_mad_f(16|32)|v_mac_f(16|32)|"
    r"v_pk_fma_f(16|32)|v_fmaak_f(16|32)|v_fmamk_f(16|32)|v_fma_mix\w*|v_mad_mix\w*|v_pk_fmac_f16)\b"
)
PTX_FUSED = re.compile(r"^\s*fma\.rn(\.ftz)?(\.sat)?\.(f32|f64|f16|bf16|f16x2|bf16x2|f32x2)\b")
PTX_ARITH = re.compile(
    r"^\s*(mul|add|sub)((?:\.r[nzmp])?)((?:\.ftz)?)((?:\.sat)?)\.(f32|f64)\s+(%\w+),\s*([^,;]+),\s*([^;]+);"
)
LABEL = re.compile(r'^("?[^\s"#;.][^"]*"?|"[^"]+"):\s*(//.*|;.*|#.*)?$')


def _functions(text, kind):
    """{function name: [instruction lines]} for one assembly file."""
    funcs = {}
    cur = None
    for line in text.splitlines():
        if kind == "ptx":
            m = re.match(r"^\s*(?:\.visible\s+|\.weak\s+)?\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)", line)
            if m:
                cur = m.group(1)
                funcs.setdefault(cur, [])
                continue
        else:
            m = LABEL.match(line)
            if m:
                name = m.group(1).strip('"')
                if not re.match(r"^(L|\.L|l_|ltmp|Ltmp|LBB|\.LBB|lCPI|LCPI|\.Ltmp|\.Lfunc)", name):
                    cur = name
                    funcs.setdefault(cur, [])
                continue
        if cur is not None:
            funcs[cur].append(line)
    return funcs


def _count(lines, kind):
    rx = {"host": HOST_FUSED, "amd": AMD_FUSED, "ptx": PTX_FUSED}[kind]
    return sum(1 for l in lines if rx.match(l))


def _ptx_fusable_pairs(lines):
    """Plain (no rounding modifier) mul results consumed by a plain add/sub."""
    plain_mul = {}
    pairs = 0
    for l in lines:
        m = PTX_ARITH.match(l)
        if not m:
            continue
        op, rnd, _ftz, _sat, ty, dst, a, b = m.groups()
        a, b = a.strip(), b.strip()
        if op == "mul":
            if not rnd:
                plain_mul[dst] = ty
            else:
                plain_mul.pop(dst, None)
            continue
        if rnd:
            continue
        for src in (a, b):
            if plain_mul.get(src) == ty:
                pairs += 1
                break
    return pairs


def _files(root: Path):
    out = {}
    for p in sorted(root.rglob("*")):
        if p.suffix in (".s", ".ptx", ".amdgcn") and p.is_file():
            out[str(p.relative_to(root))] = p
    return out


def _kind(path: Path):
    return {".ptx": "ptx", ".amdgcn": "amd"}.get(path.suffix, "host")


def _read(path: Path, kind, pin):
    """The file's text, and for PTX with `pin` the text as the library ships it (ptx_contract.rewrite_ptx: the .rn pin
    capi_split's build applies to every identical NVIDIA library), else None."""
    data = path.read_bytes()
    shipped = None
    if kind == "ptx" and pin:
        shipped = ptx_contract.rewrite_ptx(data)[0].decode("utf-8", "replace")
    return data.decode("utf-8", "replace"), shipped


def compare(dir_default: Path, dir_off: Path, pin=True):
    fd, fo = _files(dir_default), _files(dir_off)
    sites = []
    missing = sorted(set(fd) ^ set(fo))
    totals = {"files": 0, "functions": 0, "fused_default": 0, "fused_off": 0, "ptx_plain_pairs": 0,
              "ptx_plain_pairs_raw": 0}
    for rel in sorted(set(fd) & set(fo)):
        kind = _kind(fd[rel])
        text_a, shipped_a = _read(fd[rel], kind, pin)
        text_b, _ = _read(fo[rel], kind, False)
        a = _functions(text_a, kind)
        b = _functions(text_b, kind)
        s = _functions(shipped_a, kind) if shipped_a is not None else a
        totals["files"] += 1
        for name in sorted(set(a) | set(b)):
            ca = _count(a.get(name, []), kind)
            cb = _count(b.get(name, []), kind)
            raw = _ptx_fusable_pairs(a.get(name, [])) if kind == "ptx" else 0
            pp = _ptx_fusable_pairs(s.get(name, [])) if kind == "ptx" else 0
            totals["functions"] += 1
            totals["fused_default"] += ca
            totals["fused_off"] += cb
            totals["ptx_plain_pairs"] += pp
            totals["ptx_plain_pairs_raw"] += raw
            if (name in a) != (name in b) and ca == 0 and cb == 0:
                continue  # a label present in one build only (a string constant's hash), no arithmetic
            if ca != cb or pp or (name in a) != (name in b):
                sites.append({"file": rel, "function": name, "fused_default": ca,
                              "fused_off": cb, "ptx_plain_pairs": pp, "ptx_plain_pairs_raw": raw,
                              "only_in": None if (name in a) == (name in b) else ("default" if name in a else "off")})
    return {"totals": totals, "sites": sites, "unpaired_files": missing}


def load_allow(path):
    """[(pattern, reason)] of a reviewed-sites file (`<name glob><TAB><reason>`; '#' comments and blank lines skipped).
    Raises ValueError, naming the line, for an entry with no reason."""
    out = []
    if not path or not Path(path).is_file():
        return out
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        pattern, _tab, reason = line.partition("\t")
        if not pattern.strip() or not reason.strip():
            raise ValueError("%s:%d: an allowed site needs `<function or kernel name><TAB><reason>`, got %r"
                             % (path, n, line))
        out.append((pattern.strip(), reason.strip()))
    return out


def apply_allow(sites, allow):
    """(sites left, allowed sites each with its "reason", the allow entries that named no site)."""
    left, allowed, used = [], [], set()
    for s in sites:
        hit = next(((p, r) for p, r in allow if s["function"] == p or fnmatch.fnmatchcase(s["function"], p)), None)
        if hit:
            used.add(hit[0])
            allowed.append(dict(s, reason=hit[1], allowed_by=hit[0]))
        else:
            left.append(s)
    stale = [p for p, _r in allow if p not in used]
    return left, allowed, stale


def unit_of(rel):
    return rel.split("/", 1)[0]


def by_unit(res):
    """{unit: {"sites", "allowed", "fast_only"}} over a compare result (`unit_of` the file's first component)."""
    out = {}
    for key in ("sites", "allowed", "fast_only"):
        for s in res.get(key, []):
            out.setdefault(unit_of(s["file"]), {"sites": 0, "allowed": 0, "fast_only": 0})[key] += 1
    return out


def cmd_compare(ns):
    try:
        allow = load_allow(ns.allow)
    except ValueError as exc:
        print("contraction_census: REFUSING --allow: %s" % exc)
        return 2
    res = compare(Path(ns.default), Path(ns.off), pin=not ns.no_pin)
    t = res["totals"]
    print(f"files {t['files']}, functions {t['functions']}, fused ops default {t['fused_default']}, "
          f"off {t['fused_off']}, PTX plain mul->add pairs {t['ptx_plain_pairs']} as shipped"
          f"{'' if ns.no_pin else ' (after the .rn pin)'}, {t['ptx_plain_pairs_raw']} before the pin")
    fast = [s for s in res["sites"] if _fast_only_sidecar(s["file"])]
    res["sites"] = [s for s in res["sites"] if not _fast_only_sidecar(s["file"])]
    res["sites"], res["allowed"], stale = apply_allow(res["sites"], allow)
    for s in fast:
        print(f"FAST-ONLY {s['file']} default={s['fused_default']} off={s['fused_off']} gate {_fast_only_sidecar(s['file'])}")
    for s in res["allowed"]:
        print(f"ALLOWED {s['file']} :: {s['function'][:160]} default={s['fused_default']} off={s['fused_off']} "
              f"({s['reason']})")
    for s in res["sites"]:
        extra = f" ptx-plain-pairs={s['ptx_plain_pairs']}" if s["ptx_plain_pairs"] else ""
        only = f" only-in={s['only_in']}" if s["only_in"] else ""
        print(f"SITE {s['file']} :: {s['function'][:160]} default={s['fused_default']} off={s['fused_off']}{extra}{only}")
    for f in res["unpaired_files"]:
        print(f"UNPAIRED {f}")
    for p in stale:
        print(f"STALE allow entry {p}: names no site of this compare")
    res["fast_only"] = fast
    res["stale_allow"] = stale
    res["by_unit"] = by_unit(res)
    for unit, c in sorted(res["by_unit"].items()):
        print(f"UNIT {unit} sites={c['sites']} allowed={c['allowed']} fast_only={c['fast_only']}")
    if ns.json:
        Path(ns.json).write_text(json.dumps(res, indent=1))
    print(f"verdict: {'CLEAN' if not res['sites'] and not res['unpaired_files'] else 'SITES'} "
          f"({len(res['sites'])} site(s), {len(res['allowed'])} allowed, {len(res['unpaired_files'])} unpaired file(s))")
    return 0 if not res["sites"] and not res["unpaired_files"] else 1


# --- locate: the SOURCE LINES whose fused multiply-adds depend on the mode -----------------------------------------
# (builds made with `build --debug`, which carry `.loc` line tables)

FILE_DIR = re.compile(r'^\s*\.file\s+(\d+)\s+"([^"]*)"(?:\s+"([^"]*)")?')
LOC_DIR = re.compile(r"^\s*\.loc\s+(\d+)\s+(\d+)(?:\s+\d+)?(?:.*?inlined_at\s+(\d+)\s+(\d+))?")


def _loc_counts(text, kind):
    """{(source file, line): fused ops} and {(file, line): PTX plain mul->add pairs, keyed at the add}."""
    rx = {"host": HOST_FUSED, "amd": AMD_FUSED, "ptx": PTX_FUSED}[kind]
    files = {}
    for line in text.splitlines():  # PTX puts its .file table at the END
        m = FILE_DIR.match(line)
        if m:
            n, a, b = m.groups()
            files[n] = os.path.join(a, b) if b else a
    cur = ("?", 0)
    home = None
    fused = {}
    pairs = {}
    plain_mul = {}
    for line in text.splitlines():
        if FILE_DIR.match(line):
            continue
        m = LOC_DIR.match(line)
        if m:
            cur = (files.get(m.group(1), m.group(1)), int(m.group(2)))
            # A line in the stdlib or MAX inlined into ours is charged to OUR
            # call site: that is where a rewrite goes.
            if m.group(3) and not _in_repo(cur[0]):
                at = (files.get(m.group(3), m.group(3)), int(m.group(4)))
                if _in_repo(at[0]):
                    cur = at
            if _in_repo(cur[0]) and cur[1] > 0:
                home = cur
            elif home is not None:
                # line 0 (compiler-made) or a frame outside the repo with no
                # repo call site: charge the last repo line of this function
                cur = (home[0], home[1])
            continue
        if re.match(r"^\s*(?:\.visible\s+)?\.(entry|func)\b", line) or (kind != "ptx" and LABEL.match(line)
                                                                        and not line.startswith(("L", ".L", "\"L"))):
            home = None
        if rx.match(line):
            fused[cur] = fused.get(cur, 0) + 1
            continue
        if kind == "ptx":
            m = PTX_ARITH.match(line)
            if m:
                op, rnd, _f, _s, ty, dst, a, b = m.groups()
                if op == "mul":
                    if not rnd:
                        plain_mul[dst] = (ty, cur)
                    else:
                        plain_mul.pop(dst, None)
                elif not rnd:
                    for src in (a.strip(), b.strip()):
                        if src in plain_mul and plain_mul[src][0] == ty:
                            key = (cur, plain_mul[src][1])
                            pairs[key] = pairs.get(key, 0) + 1
                            break
            if re.match(r"^\s*(?:\.visible\s+)?\.(entry|func)\b", line):
                plain_mul = {}
    return fused, pairs


def _norm(path):
    """A line-table path as the path under src/ (the Mojo import root): the census compiles from its staged tree
    (DIR/.stage/core/x.mojo), and builds run from another checkout write `/abs/checkout/./pkg/file.mojo`."""
    p = str(path)
    marker = "/%s/" % STAGE_DIR
    if marker in p:
        p = p.split(marker, 1)[1]
    if "/./" in p:
        p = p.split("/./", 1)[1]
    return p


def _in_repo(path):
    p = _norm(path)
    if p.startswith("./"):
        p = p[2:]
    if p.startswith(str(SRC) + "/"):
        return True
    return not p.startswith(("oss/", "max/", "/")) and (SRC / p).exists()


_DEF = re.compile(r"^\s*def\s+(\w+)")
_def_cache = {}


def _enclosing_def(path, line):
    """The name of the `def` whose body holds source line `line` (by indentation)."""
    p = path[2:] if path.startswith("./") else path
    if p not in _def_cache:
        try:
            _def_cache[p] = (SRC / p).read_text(errors="replace").splitlines()
        except OSError:
            _def_cache[p] = None
    src = _def_cache[p]
    if not src or line <= 0 or line > len(src):
        return "?"
    for i in range(line - 1, -1, -1):
        m = _DEF.match(src[i])
        if m:
            return m.group(1)
    return "?"


# Sources compiled into an IDENTICAL library but reachable only under FAST: the
# launch sits behind a runtime `if` on a comptime FAST-only constant, so the
# kernel is emitted and never run. (file under src/, enclosing def or "*", the gate.)
# A site here is reported as FAST-ONLY and does not fail the verdict; a new
# entry needs the gate named and checked by hand.
FAST_ONLY = [
    ("cholesky/checks/fast_trsm.mojo", "*", "FAST_CHO_SOLVE / CHOL_FAST_APPLE (NUMERIC_FAST)"),
    ("max/kernels/src/linalg/", "*", "MAX linalg matmul/gemv: its importers (core/gemm.mojo, gemm/checks/gemm_identical.mojo, "
     "cholesky/checks/fast_trsm.mojo) reach it only after the IDENTICAL arm has returned or under NUMERIC_FAST"),
    ("hierarchy/impl/cluster/detail/fast_boruvka.mojo", "*", "SL_FAST_BORUVKA (NUMERIC_FAST)"),
    ("mixture/checks/estep.mojo", "fast_estep_kernel", "GMM_FAST_ESTEP (NUMERIC_FAST)"),
    ("mixture/checks/mstep.mojo", "fast_resp_colsums_partial_kernel", "GMM_FAST_GRAM (NUMERIC_FAST)"),
    ("umap/optimizer_fast.mojo", "*", "optimize_layout / optimize_sparse_layout return the IDENTICAL arm first under NUMERIC_IDENTICAL"),
    # lane w95-census-a (2026-12-14, census job cpc1-0018), each gate read by hand:
    ("hierarchy/impl/cluster/detail/fast_mma_boruvka.mojo", "*", "SL_FAST_BORUVKA (NUMERIC_FAST and Apple): reached "
     "only from fast_boruvka.mojo's fast_euclidean_mst"),
    ("x_decomp/fa_fast.mojo", "*", "FA_FAST_APPLE (fa_fast.mojo:94, FAST builds only): DevDecomp.fa_flags is 0 "
     "otherwise (decomp_owner_dev.mojo:102), so fa_owner.mojo:156 never calls fa_gram"),
    ("glm/impl/qn/glm_base.mojo", "qn_block_eval_kernel", "QN_FAST_BLOCKS (glm_base.mojo:325, FAST builds only): "
     "qn_blocks_applies is False otherwise"),
    ("glm/impl/qn/glm_base.mojo", "qn_block_fold_kernel", "QN_FAST_BLOCKS (glm_base.mojo:325, FAST builds only)"),
    # audit lane w95a-census-ab (2026-12-14): NOT the whole file: c1_codes_targets_kernel (cls1_fast.mojo:171) is
    # launched in every mode (x_linear/device.mojo:213, a runtime RidgeClassifier-codes test, no FAST gate), so only
    # the three parts kernels and the two helpers only they call are FAST-only.
    ("x_linear/cls1_fast.mojo", "c1_sq_parts_kernel", "C1_FAST_APPLE (cls1_fast.mojo:49, FAST builds only): "
     "BAYES_CLS1_PARTS gates x_linear/device.mojo:5818 c1parts, ARD_CLS1_PARTS gates ard_grid.mojo:261 g_pp"),
    ("x_linear/cls1_fast.mojo", "c1_sum_parts_kernel", "C1_FAST_APPLE: BAYES_CLS1_PARTS (x_linear/device.mojo:5738), "
     "ARD_CLS1_PARTS (ard_grid.mojo:297)"),
    ("x_linear/cls1_fast.mojo", "c1_dev_parts_kernel", "C1_FAST_APPLE: BAYES_CLS1_PARTS (x_linear/device.mojo:5738), "
     "ARD_CLS1_PARTS (ard_grid.mojo:297)"),
    ("x_linear/cls1_fast.mojo", "_block_sum", "C1_FAST_APPLE: called only by the three parts kernels"),
    ("x_linear/cls1_fast.mojo", "_gate", "C1_FAST_APPLE: called only by the three parts kernels"),
    ("x_linear/fast_gram.mojo", "*", "every caller under a FAST comptime gate (XL_RIDGE_FAST_GRAM, CF_RIDGE_GRAM, "
     "CF_XLINEAR_GRAM_ROUTES, ARD_CLS1_STATS, x_prep's GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL)"),
]


# The same FAST-only kernels as named by `compare` (no line tables): the GPU
# sidecar's file name carries the kernel's module path and a truncated name.
# Only names that are unambiguous go here; anything else is checked with
# `build --debug` + `locate`.
FAST_ONLY_SIDECARS = [
    (r"_mixture_checks_estep_fast_", "GMM_FAST_ESTEP (NUMERIC_FAST)"),
    (r"_mixture_checks_mstep_fast_", "GMM_FAST_GRAM (NUMERIC_FAST)"),
    (r"_cholesky_checks_fast_trsm_", "FAST_CHO_SOLVE / CHOL_FAST_APPLE (NUMERIC_FAST)"),
    (r"_umap_optimizer_fast_", "optimize_layout / optimize_sparse_layout return the IDENTICAL arm first"),
    # audit w102a-census-rest (2026-12-14): anchored to `<unit>_` + MAX's kernel name. MAX's kernels carry no module
    # path in the stem (`cluster_gemv_split_k_...`), ours do; the unanchored `_(gemv|gevm)_` also matched our own
    # identical kernels (`<unit>_x_decomp_eigh_tridiag_td_gemv_kernel`, `<unit>_gemm_gemm_pinned_gemv_n_kernel`,
    # `<unit>_svm_impl_svc_ovo_layout_gemv_kernel`) and would have hidden them as FAST-only, in compare and locate.
    (r"^[a-z0-9]+_(gemv|gevm|matmul_kernel_naive)_", "MAX linalg gemv/matmul, reached only by FAST routes"),
    # lane w95-census-a (2026-12-14, census job cpc1-0018), each gate read by hand:
    (r"_x_decomp_fa_fast_", "FA_FAST_APPLE (x_decomp/fa_fast.mojo:94; fa_flags is 0 outside FAST, decomp_owner_dev.mojo:102)"),
    (r"_glm_impl_qn_glm_base_qn_bloc", "QN_FAST_BLOCKS (glm/impl/qn/glm_base.mojo:325; qn_blocks_applies False outside FAST)"),
    # the parts kernels only: c1_codes_targets_kernel of the same file runs in every mode (audit w95a-census-ab)
    (r"_x_linear_cls1_fast_c1_(sq|sum|dev)_", "C1_FAST_APPLE (x_linear/cls1_fast.mojo:49; BAYES_CLS1_PARTS / ARD_CLS1_PARTS)"),
    (r"_x_linear_fast_gram_", "x_linear/fast_gram.mojo: every caller under a FAST comptime gate"),
    # The sidecar stem of every kernel of hierarchy/impl/cluster/detail/ truncates to the same prefix, so these are the
    # eight fb_nearest_other_kernel[DM in 8,16,32,64; MR] instantiations of fast_boruvka.mojo by their hash (the fused
    # counts 7/15/31/63 and 28/60 are DM - 1 and PPT-blocked DM with 0 explicit fma; no identical kernel of the
    # directory has 0 fma off). Reached only under SL_FAST_BORUVKA (single_linkage.mojo:53, NUMERIC_FAST and Apple):
    # hierarchy's call is a comptime if there, hdbscan's (hdbscan/impl/cluster/detail/single_linkage.mojo:197) a
    # runtime `use_fast` that stays False outside it. A changed kernel gets a new hash and is a site again.
    (r"_hierarchy_impl_cluster_detail6A6A6A6A6A6A_(05915fac442a4042|2d3fd220281631e9|50f0a89ce1959c8f|"
     r"7f0b6e6191fcb1ce|c83a4a54ff0c0b52|d60db2cf45af6169|dc422796b7fcc7b4|f309d7b996ceec05)\.",
     "SL_FAST_BORUVKA (fast_boruvka.mojo fb_nearest_other_kernel; single_linkage.mojo:53)"),
]


def _fast_only_sidecar(rel):
    for rx, gate in FAST_ONLY_SIDECARS:
        if rel.endswith((".ptx", ".amdgcn")) and re.search(rx, rel.split("/")[-1]):
            return gate
    return None


def _fast_only(path, fn):
    p = path[2:] if path.startswith("./") else path
    for f, d, gate in FAST_ONLY:
        if (p == f or (f.endswith("/") and p.startswith(f))) and (d == "*" or d == fn):
            return gate
    return None


def _short(path):
    p = _norm(path)
    root = str(SRC) + "/"
    if p.startswith("./"):
        p = p[2:]
    if p.startswith(root):
        return p[len(root):]
    return p


def locate(dir_default: Path, dir_off: Path):
    fd, fo = _files(dir_default), _files(dir_off)
    lines = {}
    pairs = {}
    for rel in sorted(set(fd) & set(fo)):
        # lane w102-census-rest (2026-12-14): a GPU sidecar `compare` classes FAST-only (FAST_ONLY_SIDECARS) is not
        # located either: its inlined stdlib lines (gfx942 std/simd.mojo:3290 in MAX's gemv_split_k, census
        # cpc1-0022) carry no repo path for FAST_ONLY to match and were printed as LINE rows.
        if _fast_only_sidecar(rel):
            continue
        kind = _kind(fd[rel])
        a, pa = _loc_counts(fd[rel].read_text(errors="replace"), kind)
        b, _ = _loc_counts(fo[rel].read_text(errors="replace"), kind)
        unit = unit_of(rel)
        for key in set(a) | set(b):
            if a.get(key, 0) != b.get(key, 0):
                ent = lines.setdefault((_short(key[0]), key[1]), {"default": 0, "off": 0, "where": set(), "files": []})
                ent["default"] += a.get(key, 0)
                ent["off"] += b.get(key, 0)
                ent["where"].add(f"{unit}:{kind}")
                if len(ent["files"]) < 3:
                    ent["files"].append(rel)
        for (at_add, at_mul), n in pa.items():
            ent = pairs.setdefault(((_short(at_add[0]), at_add[1]), (_short(at_mul[0]), at_mul[1])), {"n": 0, "where": set()})
            ent["n"] += n
            ent["where"].add(unit)
    return lines, pairs


def cmd_locate(ns):
    lines, pairs = locate(Path(ns.default), Path(ns.off))
    fast = {}
    for (f, ln), e in sorted(lines.items()):
        fn = _enclosing_def(f, ln) if _in_repo(f) else "?"
        gate = _fast_only(f, fn)
        e["def"] = fn
        if gate:
            fast[(f, ln)] = e
            print(f"FAST-ONLY {f}:{ln} ({fn}) fused default={e['default']} off={e['off']} gate {gate}")
            continue
        print(f"LINE {f}:{ln} ({fn}) fused default={e['default']} off={e['off']} in {','.join(sorted(e['where']))}"
              + (f" e.g. {e['files'][0]}" if e.get("files") else ""))
    for k in fast:
        del lines[k]
    for ((fa, la), (fm, lm)), e in sorted(pairs.items()):
        print(f"PTXPAIR add {fa}:{la} <- mul {fm}:{lm} x{e['n']} in {','.join(sorted(e['where']))}")
    if ns.json:
        Path(ns.json).write_text(json.dumps({
            "lines": [{"file": f, "line": ln, "def": e.get("def"), "default": e["default"], "off": e["off"], "where": sorted(e["where"]), "files": e.get("files", [])}
                      for (f, ln), e in sorted(lines.items())],
            "ptx_pairs": [{"add": list(k[0]), "mul": list(k[1]), "n": e["n"], "where": sorted(e["where"])}
                          for k, e in sorted(pairs.items())]}, indent=1))
    print(f"verdict: {len(lines)} source line(s) whose fused ops differ, {len(pairs)} PTX plain mul->add pair location(s)")
    return 0 if not lines and not pairs else 1


# --- self-test -----------------------------------------------------------------------------------------------------

SELF_ARM_A = '"_f(x)":\n\tfmadd\ts0, s0, s1, s2\n\tret\n"_g(x)":\n\tfmul\ts0, s0, s1\n\tret\n'
SELF_ARM_B = '"_f(x)":\n\tfmul\ts0, s0, s1\n\tfadd\ts0, s0, s2\n\tret\n"_g(x)":\n\tfmul\ts0, s0, s1\n\tret\n'
SELF_PTX = (".visible .entry k(\n.param .u64 p\n)\n{\n\tmul.f32 \t%r5, %r2, %r3;\n\tadd.f32 \t%r6, %r4, %r5;\n"
            "\tmul.rn.f32 \t%r7, %r2, %r3;\n\tadd.f32 \t%r8, %r4, %r7;\n\tfma.rn.f32 \t%r9, %r1, %r2, %r3;\n}\n")
#: THE DEFECT OF 2026-12-14 (signal_check, GPU job nvc1-0003): the default build fused a multiply into the add after it
#: (fma.rn.f64), the contract=off build kept the multiply and the add apart (mul.rn.f64 + add.rn.f64)
SELF_DEFECT_DEFAULT = (".visible .entry bilinear(\n.param .u64 p\n)\n{\n"
                       "\tfma.rn.f64 \t%fd3, %fd1, %fd2, %fd0;\n\tst.global.f64 \t[%rd1], %fd3;\n}\n")
SELF_DEFECT_OFF = (".visible .entry bilinear(\n.param .u64 p\n)\n{\n"
                   "\tmul.rn.f64 \t%fd4, %fd1, %fd2;\n\tadd.rn.f64 \t%fd3, %fd4, %fd0;\n"
                   "\tst.global.f64 \t[%rd1], %fd3;\n}\n")


def self_test():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "a" / "x").mkdir(parents=True)
        (d / "b" / "x").mkdir(parents=True)
        (d / "a/x/m.s").write_text(SELF_ARM_A)
        (d / "b/x/m.s").write_text(SELF_ARM_B)
        (d / "a/x/k.ptx").write_text(SELF_PTX)
        (d / "b/x/k.ptx").write_text(SELF_PTX)
        # the old reading (no pin): the plain mul->add pair of k is a site
        res = compare(d / "a", d / "b", pin=False)
        got = sorted((s["function"], s["fused_default"], s["fused_off"], s["ptx_plain_pairs"]) for s in res["sites"])
        want = [("_f(x)", 1, 0, 0), ("k", 1, 1, 1)]
        assert got == want, got
        # as shipped (the .rn pin rewrites LLVM's spelling of the pair): k is no site, its raw pair still counted
        res = compare(d / "a", d / "b")
        got = sorted((s["function"], s["fused_default"], s["fused_off"], s["ptx_plain_pairs"]) for s in res["sites"])
        assert got == [("_f(x)", 1, 0, 0)], got
        assert res["totals"]["ptx_plain_pairs_raw"] == 1, res["totals"]
        (d / "b/x/m.s").write_text(SELF_ARM_A)
        (d / "a/x/k.ptx").write_text(SELF_PTX.replace("\tmul.f32 \t%r5", "\tmul.rn.f32 \t%r5"))
        (d / "b/x/k.ptx").write_text(SELF_PTX.replace("\tmul.f32 \t%r5", "\tmul.rn.f32 \t%r5"))
        res = compare(d / "a", d / "b", pin=False)
        assert not res["sites"], res["sites"]
        # the defect: an fma in the default build where contract=off has a multiply and an add
        (d / "a/x/sig.ptx").write_text(SELF_DEFECT_DEFAULT)
        (d / "b/x/sig.ptx").write_text(SELF_DEFECT_OFF)
        res = compare(d / "a", d / "b")
        got = [(s["function"], s["fused_default"], s["fused_off"]) for s in res["sites"]]
        assert got == [("bilinear", 1, 0)], got
    print("contraction_census self-test: OK")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--self-test" in argv:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--target", required=True, help="comma list of " + ", ".join(TARGETS))
    b.add_argument("--mode", required=True, help="comma list of default, off")
    b.add_argument("--only", default="", help="comma list of units (front included by name); default all")
    b.add_argument("--define", action="append", default=[], help="NAME[=VALUE]: a -D arm on every compile")
    b.add_argument("--workers", type=int, default=0, help="0: from the cores (memory admission always applies)")
    b.add_argument("--reserve-cores", type=int, default=0)
    b.add_argument("--reserve-gib", type=float, default=2.0)
    b.add_argument("--peaks", action="append", default=[],
                   help="[T=]PATH: a peaks.tsv of an earlier library build of target T (bare: every target)")
    b.add_argument("--cache-dir", default="")
    b.add_argument("--keep-cache", action="store_true")
    b.add_argument("--keep-stage", action="store_true", help="keep DIR/.stage, the staged tree")
    b.add_argument("--force", action="store_true")
    b.add_argument("--debug", action="store_true",
                   help="add --debug-level line-tables (into <mode>-g) so `locate` can name source lines")
    l = sub.add_parser("locate")
    l.add_argument("default")
    l.add_argument("off")
    l.add_argument("--json", default="")
    c = sub.add_parser("compare")
    c.add_argument("default")
    c.add_argument("off")
    c.add_argument("--json", default="")
    c.add_argument("--allow", default=str(DEFAULT_ALLOW), help="reviewed sites: <name glob><TAB><reason> per line")
    c.add_argument("--no-pin", action="store_true",
                   help="count PTX plain mul->add pairs before the .rn pin (a build with MOJOLEARN_PTX_RN_PIN=0)")
    ns = ap.parse_args(argv)
    return {"build": cmd_build, "compare": cmd_compare, "locate": cmd_locate}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main())
