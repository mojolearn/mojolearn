#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE TEST TIERS of a change (lane w9-test-tiers, 2026-12-12; tools/cpu_central.sh check <sha> affected|release).

Andrew, 2026-12-12: "our iterative process is too slow ... we should mostly be using UNIT tests and the end to end tests
are ad hoc ... RENTING BOXES ... just to run tests we have already run". Measured (cpc1-0083): one native run 8,080 s on
32 cores, 5,698 s of it compiling 31 group programs of which 31 missed the cache; the adapter job replayed every case
through all ten adapters and ran every one of the ~3,600 verify lanes twice (C smoke, Lean). Two tiers:

  affected  (per change; the default) what the change can reach, decided by code from `git diff --name-only
            <since>..<sha>` (since: the last `release` run recorded on this box, else --since): the native checks whose
            import closure (the program keys' walk, tools/ops/native_testsuite_cache.py Sources: ONE implementation)
            holds a changed file or whose run-time data changed, then of those only the ones without a stored verdict
            for their unchanged key (native_testsuite_cache.py VERDICT REUSE); the library units whose sources changed
            (`lib`: tools/ops/capi_split.py keys against this box's last build, only those rebuilt); the adapters
            whose own files, generator template or shared value-form code changed, and the C runner alone for a core
            change (the core is tested once, not ten times); the verify lanes of the changed units only, plus the
            tamper check (MOJOLEARN_VERIFY_UNITS: src/capi/tests/smoke_verify.h, lean/Tests/Main.lean). Every check
            it skips is printed with the sha it last really ran at (`last`), so staleness is visible.
  release   once, on the frozen source (Andrew says when): every native check, every adapter replaying every case,
            the strict verify of every lane (MOJOLEARN_VERIFY_STRICT=1, MOJOLEARN_VERIFY_UNITS=all). Its record on the
            box is the next `affected` run's <since>.

    select --sha S [--since S] [--tier affected|release] --out DIR [--column cpu]
        DIR/native.txt (check names), DIR/adapters.txt (one comma line), DIR/tools.txt (tool test files),
        DIR/selection.txt (what was selected and skipped, and why); the same lines on stdout
    lib --store DIR --out-dir DIR [--target host] [--mode identical] [--all]
        the column's split library with only its changed units rebuilt (a lock unit's body: the caller holds the box's
        build lock); OUT/changed-units.txt the units rebuilt ("all" / "none" / a comma list)
    ran --ledger FILE --results DIR --sha S       append each check really run here (not reused, not NOT RUN)
    last --ledger FILE --names FILE --sha S       per check named: the sha it last really ran at (or never)
    since --store DIR [--set SHA --tier T]        the last recorded release run on this box (one small file)
    latest --run DIR --tier T [--repo R] [--tag TAG]
        THE ONE FIXED PLACE (beside docs/verification/latest and docs/measurements/latest): docs/tests/latest/<tier>/
        holds the FULL logs of the latest run of that tier (every check's result and log, every adapter's log, the
        build logs, the summary) plus verdicts.tsv and SOURCE.txt, and docs/tests/latest/README.md; the tier's
        directory is deleted and written fresh each time: idempotent, never a dated or sha-named path; credential
        lines dropped, box paths made repository-relative, a file over 20 MB refused (the orchestrator runs it and
        commits; the run history stays outside the repo: R2 and ~/mojolearn-evidence/)

Parallel: the selection is one pass over a parsed import graph (check_sources.SourceGraph parses its frontier across
worker processes and hashes across threads, workers from the allocation's cores); `lib` hands the units to
capi_split.py, which compiles them side by side as the memory admits. Nothing here is a serial loop over expensive
units. Python is a testing tool here (it drives builds and reads files; no product logic).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

ADAPTERS = ("c", "python", "cpp", "go", "rust", "julia", "r", "lean", "matlab", "mojo")
#: an adapter's own files (its tree, its tests, its runner)
ADAPTER_PATHS = {
    "c": ("src/capi/tests/", "tools/ops/capi_smoke.sh"),
    "python": ("python_capi/",),
    "cpp": ("cpp/",),
    "go": ("go/",),
    "rust": ("rust/",),
    "julia": ("julia/",),
    "r": ("r/",),
    "lean": ("lean/",),
    "matlab": ("matlab/",),
    "mojo": ("src/mojo_api/",),
}
#: generator template -> its adapter (tools/ops/adapter_templates/)
TEMPLATE_ADAPTER = {"python_template.py": "python", "cpp_template.py": "cpp", "go_template.py": "go",
                    "rust_template.py": "rust", "julia_template.py": "julia", "r_template.py": "r",
                    "lean_template.py": "lean", "matlab_template.py": "matlab", "mojo_template.py": "mojo",
                    "matlab_own_names.txt": "matlab", "r_attached_names.txt": "r"}
#: what every adapter reads or is generated from (the shared value forms, the ABI, the generator, the case format)
ALL_ADAPTERS = ("tools/ops/gen_adapters.py", "tools/ops/adapter_templates/", "src/capi/mojolearn_api.json",
                "src/capi/mojolearn_core.h", "src/capi/mojolearn_functions.h", "src/capi/mojolearn_estimators.h",
                "src/core/schema/", "tools/ops/conformance_cases.py", "tools/ops/adapter_tests_job.sh")
#: the case values the core answers: a change here is a change of the core's expectations, replayed by the C runner
CASES = ("src/capi/tests/conformance.cases",)
#: the check machinery: a change here may change any check's program or run, so every native check is selected
MACHINERY = ("tools/ops/native_testsuite.sh", "tools/ops/native_testsuite_groups.py", "tools/ops/native_testsuite_cache.py",
             "tools/ops/native_checks_report.py", "tools/ops/native_checks_steps.sh", "tools/ops/check_sources.py",
             "tools/bincache.py", "tools/generated_sources.py", "tools/ops/embed_framework_tables.py",
             "tools/fixture_packs.py", "tools/ops/box_cores_lib.sh", "tools/ops/check_tiers.py", "pixi.toml", "pixi.lock")
#: the library's build inputs besides its Mojo sources
LIBRARY_BUILD = ("tools/ops/capi_build.sh", "tools/ops/capi_split.py", "tools/ops/capi_units.json",
                 "tools/ops/host_math.py", "pixi.toml", "pixi.lock")
#: a tool test change of these runs every tool test file
TOOL_TESTS_ALL = ("tools/run_tool_tests.sh", "tools/conftest.py", "pixi.toml", "pixi.lock")


def _under(path: str, prefixes) -> bool:
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in prefixes)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True).stdout


def changed_files(repo: Path, since: str, sha: str) -> list[str]:
    return sorted(p for p in git(repo, "diff", "--name-only", since, sha).splitlines() if p)


def library_changed(changed: list[str]) -> list[str]:
    """The changed files the C library is built from: its Mojo sources (src/ outside the checks and the Mojo
    adapter), its schema and header, its build steps."""
    out = []
    for p in changed:
        if p.endswith(".mojo") and p.startswith("src/") and not p.startswith(("src/checks/", "src/mojo_api/")):
            out.append(p)
        elif _under(p, LIBRARY_BUILD) or (p.startswith("src/capi/") and not p.startswith("src/capi/tests/")
                                          and p.endswith((".json", ".h"))):
            out.append(p)
    return out


def select_adapters(changed: list[str], lib: list[str]) -> dict[str, str]:
    """{adapter: why} (module note: affected)."""
    why: dict[str, str] = {}
    for p in changed:
        if _under(p, ALL_ADAPTERS) and not (p.startswith("tools/ops/adapter_templates/")
                                            and Path(p).name in TEMPLATE_ADAPTER):
            for a in ADAPTERS:
                why.setdefault(a, f"shared adapter input {p}")
            continue
        if p.startswith("tools/ops/adapter_templates/"):
            why.setdefault(TEMPLATE_ADAPTER[Path(p).name], f"its generator template {p}")
            continue
        if _under(p, CASES):
            why.setdefault("c", f"the core's case values {p} (replayed once, by the C runner)")
        for a, prefixes in ADAPTER_PATHS.items():
            if _under(p, prefixes):
                why.setdefault(a, f"its own file {p}")
    if lib:
        why.setdefault("c", f"a library change ({lib[0]}{' and %d more' % (len(lib) - 1) if len(lib) > 1 else ''}): "
                            "the core is replayed once, by the C runner")
    return why


def select_native(repo: Path, column: str, changed: list[str], lib: list[str]) -> tuple[dict[str, str], list[str]]:
    """({check: why selected}, [every check of the column]) (module note: affected)."""
    import native_checks_report as ncr
    import native_testsuite_cache as ntc
    paths = {n: repo / rel for n, (rel, cols) in ncr.testsuite_paths(repo).items() if cols[ncr.COLUMNS.index(column)]}
    names = sorted(paths)
    hit = [p for p in changed if _under(p, MACHINERY)]
    if hit:
        return {n: f"the check machinery changed ({hit[0]})" for n in names}, names
    mojo = {(repo / p).resolve(): p for p in changed if p.endswith(".mojo")}
    data_changed = [p for p in changed if not p.endswith(".mojo") and _under(p, [r + "/" for r in ntc.DATA_ROOTS])]
    sources = ntc.Sources(repo, list(paths.values()))
    index = ntc.DataIndex(repo, data_changed) if data_changed else None
    why: dict[str, str] = {}
    named_data: set[str] = set()
    for n in names:
        closure, unresolved = sources.closure(paths[n])
        touched = sorted(mojo[f] for f in closure if f in mojo)
        if touched:
            why[n] = f"imports {touched[0]}" + (f" and {len(touched) - 1} more changed" if len(touched) > 1 else "")
            continue
        if unresolved and mojo:
            why[n] = "an import it cannot resolve, and a .mojo file changed"
            continue
        if index is not None:
            refs = index.named(closure)
            if refs:
                named_data |= refs
                why[n] = f"reads {sorted(refs)[0]}"
                continue
        if lib and ntc.is_linked(paths[n]):
            why[n] = f"a linked check, and the library changed ({lib[0]})"
    stray = [p for p in data_changed if p not in named_data and p.startswith(("src/checks/", "tests/native/"))]
    if stray:
        for n in names:
            why.setdefault(n, f"checks' data {stray[0]} changed and no check names it: every check")
    return why, names


def select_tools(repo: Path, changed: list[str]) -> dict[str, str]:
    """{tool test file: why}: a changed test file; else a test whose text names a changed file's stem or path."""
    tests = sorted(str(p.relative_to(repo)) for p in list((repo / "tools").glob("test_*.py"))
                   + list((repo / "tools" / "tests").glob("test_*.py")))
    if any(_under(p, TOOL_TESTS_ALL) for p in changed):
        return {t: "the tool test runner changed" for t in tests}
    why: dict[str, str] = {}
    probes = []
    for p in changed:
        if p in tests:
            why[p] = "changed"
        elif p.startswith(("tools/", ".github/")):
            probes.append((p, Path(p).stem))
    if probes:
        for t in tests:
            if t in why:
                continue
            text = (repo / t).read_text(errors="replace")
            for p, stem in probes:
                if p in text or (len(stem) > 3 and stem in text):
                    why[t] = f"names {p}"
                    break
    return why


def cmd_select(a) -> int:
    repo = Path(a.repo).resolve()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    since = a.since or ""
    if a.tier == "release":
        lines.append(f"TIER release at {a.sha[:10]}: every native check, every adapter, every tool test, every verify lane")
        changed = None
    elif not since:
        lines.append(f"TIER affected at {a.sha[:10]}: no recorded release run on this box and no --since: everything is "
                     "selected (verdicts are still reused)")
        changed = None
    else:
        changed = changed_files(repo, since, a.sha)
        lines.append(f"TIER affected at {a.sha[:10]} since {since[:10]}: {len(changed)} changed files")
    if changed is None:
        import native_checks_report as ncr
        names = sorted(n for n, (_, cols) in ncr.testsuite_paths(repo).items() if cols[ncr.COLUMNS.index(a.column)])
        native = {n: "every check" for n in names}
        adapters = {x: "every adapter" for x in ADAPTERS}
        tools = select_tools(repo, ["tools/run_tool_tests.sh"])
    else:
        lib = library_changed(changed)
        native, names = select_native(repo, a.column, changed, lib)
        adapters = select_adapters(changed, lib)
        tools = select_tools(repo, changed)
        lines.append(f"library: {'changed (' + str(len(lib)) + ' files)' if lib else 'unchanged'}")
    (out / "native.txt").write_text("".join(n + "\n" for n in sorted(native)))
    (out / "adapters.txt").write_text(",".join(x for x in ADAPTERS if x in adapters) + "\n")
    (out / "tools.txt").write_text("".join(t + "\n" for t in sorted(tools)))
    skipped = [n for n in names if n not in native]
    (out / "native-skipped.txt").write_text("".join(n + "\n" for n in skipped))
    lines.append(f"native: {len(native)} of {len(names)} checks selected; {len(skipped)} skipped (no changed file in "
                 "their import closure or run-time data)")
    lines += [f"  SELECT {n}: {w}" for n, w in sorted(native.items())]
    lines.append(f"adapters: {','.join(x for x in ADAPTERS if x in adapters) or 'none'}; skipped: "
                 f"{','.join(x for x in ADAPTERS if x not in adapters) or 'none'} (none of their own files, templates "
                 "or shared inputs changed)")
    lines += [f"  SELECT adapter {x}: {w}" for x, w in sorted(adapters.items())]
    lines.append(f"tool tests: {len(tools)} files selected")
    lines += [f"  SELECT {t}: {w}" for t, w in sorted(tools.items())]
    (out / "selection.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


# ---- the library: only the changed units rebuilt -----------------------------------------------------------------

def unit_keys(repo: Path, target: str, mode: str) -> dict[str, str]:
    """{unit: its reuse key} (tools/ops/capi_split.py verify_keys: the unit's closure, the front's, its tables and
    references, the flags, the toolchain; the one keying of a unit)."""
    import capi_split
    keys = capi_split.verify_keys(capi_split.load_map(), target, mode)
    return {u: v["key"] for u, v in keys.items()}


def plan_units(now: dict[str, str], before: dict[str, str]) -> str:
    """"all" (no record, or every unit's key moved: the front's closure is in every key), "none", or the changed
    units as a comma list (the front kept: its closure did not move, so its seams did not either)."""
    if not before:
        return "all"
    moved = sorted(u for u in now if before.get(u) != now[u])
    if not moved:
        return "none"
    if len(moved) == len(now):
        return "all"
    return ",".join(moved)


def cmd_lib(a) -> int:
    repo = Path(a.repo).resolve()
    store, out = Path(a.store), Path(a.out_dir)
    store.mkdir(parents=True, exist_ok=True)
    record = store / "build-keys.json"
    now = unit_keys(repo, a.target, a.mode)
    before = {} if a.all or not record.is_file() else json.loads(record.read_text()).get("units", {})
    have = any(store.glob("libmojolearn_core*"))
    plan = "all" if not have else plan_units(now, before)
    t0 = time.time()
    print(f"check_tiers lib: {a.target} {a.mode}: units to build: {plan} ({len(now)} units keyed; store {store})")
    if plan != "none":
        record.unlink(missing_ok=True)  # a failed or partial build leaves no record: the next build is whole
        cmd = ["pixi", "run", "bash", "tools/ops/capi_build.sh", "--target", a.target, "--mode", a.mode, "--split",
               "--out-dir", str(store)]
        if plan != "all":
            cmd += ["--split-args", "--units " + plan]
        env = dict(os.environ, MOJOLEARN_COMPILE_JOBS="1")
        rc = subprocess.run(cmd, cwd=repo, env=env).returncode
        if rc != 0:
            print(f"check_tiers lib: the build failed (rc {rc}) after {int(time.time() - t0)}s")
            return rc
        record.write_text(json.dumps({"target": a.target, "mode": a.mode, "units": now}, sort_keys=True, indent=1))
    if out.resolve() != store.resolve():
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(store, out, symlinks=True)
    (out / "changed-units.txt").write_text(plan + "\n")
    print(f"check_tiers lib: ready in {out} after {int(time.time() - t0)}s (rebuilt: {plan})")
    return 0


# ---- the ledger: when each check last really ran -----------------------------------------------------------------

def cmd_ran(a) -> int:
    import native_checks_report as ncr
    rows = []
    now = int(time.time())
    for r in ncr.read_results(Path(a.results)):
        if r.get("reused") or r.get("not_run"):
            continue
        rows.append(f"{r['task']}\t{a.sha}\t{now}\t{r['rc']}\n")
    ledger = Path(a.ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a") as fh:
        fh.write("".join(rows))
    print(f"check_tiers ran: {len(rows)} checks really ran at {a.sha[:10]}")
    return 0


def last_ran(ledger: Path) -> dict[str, tuple[str, int, str]]:
    """{check: (sha, epoch, rc)} of its newest line."""
    out = {}
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) == 4 and parts[2].isdigit():
                if parts[0] not in out or int(parts[2]) >= out[parts[0]][1]:
                    out[parts[0]] = (parts[1], int(parts[2]), parts[3])
    return out


def cmd_last(a) -> int:
    seen = last_ran(Path(a.ledger))
    names = [ln.strip() for ln in Path(a.names).read_text().splitlines() if ln.strip()] if Path(a.names).is_file() else []
    never = 0
    for n in names:
        if n in seen:
            sha, at, rc = seen[n]
            print(f"LAST {n}: last really ran at {sha[:10]} ({time.strftime('%Y-%m-%d', time.gmtime(at))}, rc {rc})")
        else:
            never += 1
            print(f"LAST {n}: never really ran on this box")
    print(f"check_tiers last: {len(names)} checks not run in this job; {never} never really ran on this box")
    return 0


def cmd_since(a) -> int:
    path = Path(a.store) / "last-release.json"
    if a.set:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"sha": a.set, "tier": a.tier, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
        print(a.set)
        return 0
    try:
        print(json.loads(path.read_text())["sha"])
    except (OSError, ValueError, KeyError):
        print("")
    return 0


# ---- THE ONE FIXED PLACE in the repo for the latest run of a tier --------------------------------------------------

LATEST = Path("docs") / "tests" / "latest"
#: the largest single file the repo copy takes (Andrew, 2026-12-12: a whole run is ~11 MB in ~970 files)
LATEST_MAX_BYTES = 20 * 1024 * 1024
#: run directories that hold binaries or build trees, never logs: not copied
LATEST_SKIP_DIRS = {"libs", "dist", "adapters.work", "ts-uploads", "bin", "check-keys", "verdicts", "plan"}
#: a line naming a credential is dropped whole (an environment dump, a token, an R2 or cloud key, a presigned URL)
#: (an environment variable naming a secret in an env dump, `NAME=`; an HTTP credential header; a presigned URL's
#: signature or credential; an AWS-style key id; a private key block; a JSON credential field. Narrow on purpose: a
#: log line about a tokenizer or a "key" of a table is not a credential and stays)
_SECRET = re.compile(
    r"\b[A-Z0-9_]*(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|PRIVATE_KEY|R2_KEY)[A-Z0-9_]*="
    r"|(?i:authorization:\s|bearer\s+[A-Za-z0-9._~+/-]{12,}|x-amz-(credential|signature|security-token)"
    r"|[?&](signature|x-amz-signature|sig)=|\"(access_key_id|secret_access_key|session_token|token)\"\s*:)"
    r"|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY")
#: a box's worktree path of the run (`/root/cpu-checks/wt/<tag>/`): replaced by the repository-relative path
_BOX_PATH = re.compile(r"/root/cpu-checks/wt/[^/\s'\"]+/")


def clean_text(text: str) -> tuple[str, int]:
    """(the text with every credential line dropped and box worktree paths made repository-relative, lines dropped)."""
    out, dropped = [], 0
    for line in text.splitlines():
        if _SECRET.search(line):
            dropped += 1
            continue
        out.append(_BOX_PATH.sub("", line))
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), dropped


def _is_text(path: Path) -> bool:
    with open(path, "rb") as fh:
        return b"\0" not in fh.read(8192)


def cmd_latest(a) -> int:
    """docs/tests/latest/<tier>/ from a fetched run directory: THE FULL LOGS of that run (every native check's result
    and log, every adapter's log, the build logs, the summary) plus verdicts.tsv (each check, its rc, the sha it really
    ran at), and docs/tests/latest/README.md. The tier's directory is DELETED and written fresh, so no file of an older
    run survives; the same run written twice gives the same bytes (idempotent); nothing dated or sha-named is ever
    added. A credential line is dropped, box worktree paths become repository-relative, a binary is skipped and a single
    file over 20 MB is refused in words (the run is not written). The complete history stays outside the repo: R2 and
    ~/mojolearn-evidence/."""
    import native_checks_report as ncr
    run, repo = Path(a.run).resolve(), Path(a.repo).resolve()
    files = []
    for path in sorted(run.rglob("*")):
        rel = path.relative_to(run)
        if not path.is_file() or path.is_symlink() or any(p in LATEST_SKIP_DIRS for p in rel.parts[:-1]):
            continue
        if path.stat().st_size > LATEST_MAX_BYTES:
            print(f"check_tiers latest: REFUSED: {rel} is {path.stat().st_size} bytes, over {LATEST_MAX_BYTES} "
                  "(20 MB): nothing written")
            return 1
        if _is_text(path):
            files.append((rel, path))
    dest = repo / LATEST / a.tier
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    dropped = 0
    for rel, path in files:
        text, n = clean_text(path.read_text(errors="replace"))
        dropped += n
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_text(text)
    results = ncr.read_results(run / "native") if (run / "native").is_dir() else []
    rows = ["check\trc\tran_at\treused"]
    for r in results:
        rows.append(f"{r['task']}\t{r['rc']}\t{(r.get('reused') or '').split(' ')[0] or 'this run'}\t"
                    f"{'yes' if r.get('reused') else 'no'}")
    (dest / "verdicts.tsv").write_text("\n".join(rows) + "\n")
    tag = a.tag or run.name
    stamp = run / "SUMMARY.md"
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(stamp.stat().st_mtime)) if stamp.is_file() else "date unknown"
    (dest / "SOURCE.txt").write_text(f"run {tag} ({when})\nfetch: tools/box_persist.py fetch --tag {tag}\n"
                                     f"files: {len(files)}; credential lines dropped: {dropped}\n")
    write_latest_readme(repo)
    print(f"check_tiers latest: {(dest).relative_to(repo)} rewritten from {run} ({len(files)} files, {len(results)} "
          f"checks, {sum(1 for r in results if ncr.failed(r))} failing, {dropped} credential lines dropped)")
    return 0


def write_latest_readme(repo: Path) -> None:
    """docs/tests/latest/README.md (user voice): what each tier is, the run each directory shows, how to reproduce."""
    lines = ["# Latest test runs", "",
             "Each directory here holds the complete logs of the most recent run of one test tier. A new run of a tier",
             "replaces its directory whole. Older runs are not kept here.", "",
             "- `affected`: the tests a change can reach. The native checks whose sources or data changed, the library",
             "  units whose sources changed, the language adapters whose own files changed (a core change is replayed",
             "  through the C runner once), and the verify lanes of the changed units with the tamper check. A check",
             "  whose inputs did not change keeps its earlier verdict, shown with the commit it really ran at.",
             "- `release`: every native check, every language adapter replaying every case, and the strict verify of",
             "  every lane. It runs once, on the frozen source of a release.", ""]
    for tier in ("affected", "release"):
        summary = repo / LATEST / tier / "SUMMARY.md"
        if not summary.is_file():
            continue
        text = summary.read_text(errors="replace").splitlines()
        head = next((ln for ln in text if ln.startswith("# CPU box checks")), "")
        result = next((ln for ln in text if ln.startswith("result:")), "")
        sha = head.split()[4] if len(head.split()) > 4 else "?"
        source = (repo / LATEST / tier / "SOURCE.txt").read_text().splitlines()[0] if (repo / LATEST / tier / "SOURCE.txt").is_file() else ""
        lines += [f"## {tier}", "", f"- commit {sha}; {source}; {result}",
                  f"- reproduce: `tools/cpu_central.sh check {sha} {tier}`", ""]
    (repo / LATEST / "README.md").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", default=".")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--sha", required=True)
    s.add_argument("--since", default="")
    s.add_argument("--tier", default="affected", choices=("affected", "release"))
    s.add_argument("--column", default="cpu", choices=("cpu", "gpu"))
    s.add_argument("--out", required=True)
    s = sub.add_parser("lib")
    s.add_argument("--store", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--target", default="host")
    s.add_argument("--mode", default="identical")
    s.add_argument("--all", action="store_true", help="rebuild every unit (the release)")
    s = sub.add_parser("ran")
    s.add_argument("--ledger", required=True)
    s.add_argument("--results", required=True)
    s.add_argument("--sha", required=True)
    s = sub.add_parser("last")
    s.add_argument("--ledger", required=True)
    s.add_argument("--names", required=True)
    s = sub.add_parser("since")
    s.add_argument("--store", required=True)
    s.add_argument("--set", default="")
    s.add_argument("--tier", default="release")
    s = sub.add_parser("latest")
    s.add_argument("--run", required=True)
    s.add_argument("--tier", required=True, choices=("affected", "release"))
    s.add_argument("--tag", default="")
    a = p.parse_args(argv)
    return {"select": cmd_select, "lib": cmd_lib, "ran": cmd_ran, "last": cmd_last, "since": cmd_since,
            "latest": cmd_latest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
