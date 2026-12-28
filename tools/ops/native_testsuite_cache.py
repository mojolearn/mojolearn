#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reuse of the native-check group programs between builds (tools/ops/native_testsuite.sh build, 2026-11-26).

Why: every native-check build compiled every group program again, on the CPU box and on the L40S, whatever had
changed. Counted over the last 45 commits of main (14 groups a column, the planner's own import parser): 98 percent
of the CPU column's group programs and 99 percent of the GPU column's had the same inputs as in the commit before,
and 7 of 14 (CPU) and 11 of 14 (GPU) had the same inputs 44 commits apart. A program whose inputs did not change is
copied from the cache; one whose inputs changed compiles as before. Nothing is skipped: every check still runs.

    keys --column C --gen DIR --flags "..." [--repo .]   one line per unit of DIR/plan.txt on stdout
                                                         (`group <k> <key>` / `single <name> <key>`); the fields of
                                                         each key go to DIR/keys/<key>.json
    get <key> <dst> [--fields DIR]   the program to <dst>: from NC_TS_CACHE, else from R2 through the URL map; exit 0
                                     on a hit, 1 on a miss
    put <key> <src> [--fields DIR]   keep a program that just compiled: in NC_TS_CACHE, and in R2's inbox through the
                                     URL map when there is one
(The verdict key of one check, check_fields, is THE EVIDENCE TABLE's native key: tools/ops/verdict_table.py keeps the
verdicts. The first verdict store here, NC_TS_CACHE/verdicts/ with its `check-keys` and `verdicts reuse|store|seed`
commands, went with it, lane w26-evidence 2026-12-12: two stores of one verdict.)

TWO LEVELS. (1) NC_TS_CACHE, a plain directory on the box: <dir>/<key[:2]>/<key>/{bin,meta.json}; unset or empty
means none. An entry not read for NC_TS_CACHE_DAYS (default 14) is deleted by `put`. (2) R2, shared by every box,
through tools/bincache.py's machinery in its "ts" namespace (objects tscache/v1/<partition>/<key>.tar.gz): the Mac
lists the objects and mints short-lived presigned URLs at submit (tools/nvidia_central.sh central_submit, for
tools/ops/cpu_box_checks_job.sh and tools/ops/native_checks_gpu_job.sh); the map reaches the box as a 0600 file named
by NC_TS_URLS. The box can GET objects that exist and PUT only into the job's inbox slots, and records each upload in
NC_TS_UPLOADS (uploads.tsv and keys/<key>.json, inside the job's results). The Mac promotes an inbox object to its
content address after the results come back (tools/box_persist.py fetch runs `bincache.py promote --namespace ts`),
re-deriving the key from the recorded fields and refusing a fault build. The R2 credentials never reach a box.
A fetched archive is placed only when its manifest's key and fields are the ones this box computed and every byte
matches its sha256 (bincache.verify_archive).

THE KEY is sha256 over the canonical JSON of every input that decides the program's bytes, and no path (the same
key_of as the binding cache):
  the unit's members, in order; the generated driver and member copies and every source file the members import (each
  by its code, BY THEIR CODE TOO below), transitively (the import parser of tools/ops/check_sources.py, bincache's, the
  one the binding cache used; THE IMPORTS IT COULD NOT FOLLOW are resolved in Sources below; one it still cannot
  resolve widens the key to every source file of the tree and is named in `unresolved`); the compile flags (`args`:
  defines and target); the compiler binary's sha256, its version line, the precompiled standard-library packages'
  sha256 and the locked and installed toolchain; the OS, glibc, linker and C compiler; the MOJO_/MODULAR_ environment
  the compiler reads (`ts_build_env`); on the GPU column the device architecture the build targets (sm_89, gfx942)
  and the ptxas version. The commit is not in the key: two commits with the same inputs build the same program.
A build whose flags or environment name a fault (sabotage) gets no keys: it never reads or fills either level.

BY THEIR CODE TOO (lane w984, 2026-12-28). A Mojo file (a source, the generated driver, a member copy) is keyed by the
digest of its code, the library build key's own reading (tools/ops/core_reach.py BY THEIR CODE; tools/ops/mojo_code.py,
the one reader): a comment, a docstring or a blank line compiles no program again and runs no check again. Until then an
edit of a comment in src/core/soft_f64.mojo rebuilt no library and still ran every check whose program holds that file.
Every other file (a fixture, a schema or oracle JSON, a generator's script) is keyed by its bytes, as before.
  WHAT AN EQUAL KEY CAN HIDE, the same caveats: a line number. A reused program that fails or crashes names the line its
own source had when it was compiled (a failed check's file is one comment edit apart from it; a carried pass prints no
line). A file with any doubt, one that asks for its caller's place itself (mojo_code.LOCATION_WORDS), and every file
under a flag of core_reach.raw_flags (a debug level, assertions) is keyed by its raw bytes.

THE PROGRAMS THE KEYS FOLLOW (lane w30-groups, 2026-12-12; tools/ops/native_testsuite_groups.py PROGRAMS SIZED FOR
WALL TIME and ONLY THE SELECTED CHECKS ARE PLANNED). A unit of the plan is now one program of SELECTED checks of one
library unit, sized for at most 5 minutes' estimated compile; it still gets ONE key, from its members (in order), its
generated driver and member copies and the union of its members' closures, as every unit before (unit_fields: nothing
here changed, the key follows whatever the plan holds). A program id (`<unit>_<i>`) is in no key, so the same members
key the same under another id. What re-keys: a different member set (another selection, or the box's record of
compiles moving a check to another program), as before when a group gained or lost a member. (That lane's one-time
re-key of every VERDICT key came from the check machinery being in the verdict key, `runner`; it is no longer: module
note KEYS DEPEND ON CHECK INPUTS, COMPILER AND FLAGS ONLY below.)

A cached program was linked in another checkout. Its runpath names that checkout's toolchain directory, so the
runner puts the current checkout's `.pixi/envs/default/lib` on LD_LIBRARY_PATH (same toolchain: it is in the key).
Checked 2026-11-26 with Mojo 1.2.0: a check built in one directory, the directory deleted, ran and passed from
another checkout; without the library path it could not load. The program also carries the source path of the
checkout that built it, which appears only in a failure's file name.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import bincache  # noqa: E402  (tools/ on the path above)
import check_sources  # noqa: E402  (tools/ops/ on the path above)
import mojo_code  # noqa: E402  (a Mojo file's code: its text without comments and docstrings)

#: v4: the compiler's environment only (rel-fix-1); v5: a Mojo file by its code (module note BY THEIR CODE TOO)
SCHEMA = "mojolearn.native-testsuite-program.v5"
NAMESPACE = "ts"
key_of = bincache.key_of
sha256_file = bincache.sha256_file
#: {(the file's docstrings are kept, sha256 of its bytes): its code's digest}: the check tree's copy of a source file is
#: not scanned a second time, nor is any file for a second check (Sources.hashes)
_CODE_OF: dict[tuple[bool, str], str] = {}


def raw_keyed(flags) -> bool:
    """Whether a build with FLAGS keys every file by its raw bytes (core_reach.raw_flags)."""
    import core_reach
    return bool(core_reach.raw_flags(flags))


def file_key(path: Path, raw: bool = False) -> str:
    """The digest a key holds for one generated Mojo file (the driver, a member copy)."""
    return sha256_file(path) if raw else mojo_code.digest_file((path.name, str(path)))[1]


#: THE BUILD ENVIRONMENT OF A CHECK PROGRAM IS THE COMPILER'S OWN (rel-fix-1, 2026-11-27). A check program is built by
#: one command, `pixi run mojo build $TS_FLAGS -I . -I <gen> -o <dst> <src>` (tools/ops/native_testsuite.sh
#: compile_unit). Mojo reads no environment variable of ours while it compiles: a value reaches the program only as a
#: -D define, and every define is in `args`; that command reads no MOJOLEARN_ variable to compose itself (TS_FLAGS
#: come from NC_DEFINES / NC_TARGET, again in `args`), except the compiler thread count `-j N` (MOJOLEARN_COMPILE_JOBS,
#: default 1 since 2026-12-06), which is the first word of TS_FLAGS and so in `args` as well. So no MOJOLEARN_ variable is a key field; the MOJO_ and MODULAR_
#: variables, which the compiler and its runtime do read, are, except one path whose tool is keyed by its version
#: (MODULAR_NVPTX_COMPILER_PATH: `device.ptxas`).
#: Why not a list of job variables to drop (the first fix, f34c875417): every new job-level export broke it again. Job A
#: of the two-box proof (nvc-ab-20261127T000837Z-6333cc) and job B (nvc-ab-20261127T023752Z-a99504) differed in ONE
#: field of all 17 keys, build_env.MOJOLEARN_ALLOC_CORES=14, which box_cores_lib.sh export_alloc began exporting
#: between the two trees: 17 misses. A fault named in any variable still keeps the build out of the cache
#: (unit_fields: bincache.is_sabotage over the whole build environment).
TS_KEYED_ENV_PREFIXES = ("MOJO_", "MODULAR_")
TS_NON_BUILD_ENV = ("MODULAR_NVPTX_COMPILER_PATH",)


def ts_build_env(environ) -> dict:
    """The build environment of a check program's key: the MOJO_ and MODULAR_ variables of bincache.build_env,
    without TS_NON_BUILD_ENV."""
    return {k: v for k, v in bincache.build_env(environ).items()
            if k.startswith(TS_KEYED_ENV_PREFIXES) and k not in TS_NON_BUILD_ENV}


def first_line(argv: list[str]) -> str:
    try:
        r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (r.stdout.decode(errors="replace").splitlines() or [""])[0].strip()


def read_plan(gen: Path) -> list[tuple[str, str, list[str]]]:
    """[(kind, id, members)] from DIR/plan.txt: `group <k> <name>...` and `single <name> <reason>`."""
    units = []
    for line in (gen / "plan.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "group":
            units.append(("group", parts[1], parts[2:]))
        elif len(parts) >= 2 and parts[0] == "single":
            units.append(("single", parts[1], [parts[1]]))
    return units


def plan_form(gen: Path) -> tuple[Path | None, set[str]]:
    """(the check tree a unit-front plan compiles against, its `tree` line, else None; the ids of its whole-core units,
    its `form <id> core` lines): tools/ops/native_testsuite_groups.py THE UNIT FRONT FOR CHECKS."""
    tree, core = None, set()
    for line in (gen / "plan.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "tree":
            tree = Path(parts[1])
        elif len(parts) >= 3 and parts[0] == "form" and parts[2] == "core":
            core.add(parts[1])
    return tree, core


#: THE IMPORTS THE WALKER COULD NOT FOLLOW (lane w26-evidence, 2026-12-12: the first `affected` run selected 880 of 880
#: checks; a check with an unresolved import was keyed by the whole tree, so any change reran it). Two forms:
#: (1) THE LINKED CHECKS' PACKAGE `native` (`from native.parity_a_public import ...`): tools/ops/native_testsuite.sh
#:     link_prepare links tests/native in as `native` beside checks/ and mojo_api/; the walker's roots were src/ and the
#:     repository root only. LINK_ROOTS adds tests/ as a root, so `native.x` is tests/native/x.mojo (resolve takes every
#:     file an import could mean: a further root can only add files to a closure, never drop one).
#: (2) THE GENERATED SOURCES (gitignored, written by native_testsuite.sh's prepare after the selection and the keys ran):
#:     tokenizer.impl.unicode_table_generated, tokenizer.impl.unicode_nfc_generated, core.unicode_printable_generated,
#:     core.archive_unicode_names_generated (imported by the archive core, which most checks reach) and
#:     formats.framework_tables_data. Their bytes are a function of tracked inputs (tools/generated_sources.py GENERATED
#:     and GENERATOR_DIRS, and the two below), so a key holds those inputs, present or not, and never the file: the
#:     same commit keys the same before and after generation. A generated file tools/generated_sources.py does not list
#:     is named here; a gitignored .mojo under src/ missing from GENERATED_INPUTS fails tools/tests/test_verdict_table.py.
LINK_ROOTS = ("tests",)


def generated_inputs() -> dict[str, tuple[str, ...]]:
    """{generated file (repository-relative): the tracked files and directories that decide its bytes}."""
    import generated_sources as gs
    out = {rel: tuple(dict.fromkeys((gs.GENERATOR_DIRS[rel], gs.GENERATED[rel][0], gs.GENERATED[rel][1])))
           for rel in gs.GENERATED}
    # repr(str)'s non-printable ranges: tools/tokenizer/gen_unicode_printable.py, run by gen_unicode_table.sh with the
    # tokenizer's pinned unicodedata version
    out["src/core/unicode_printable_generated.mojo"] = ("tools/tokenizer", gs.UNICODE_PIN)
    # the tokenizer steps' character tables: tools/tokenizer/gen_unicode_steps.py, the same script and pin
    out["src/tokenizer/impl/unicode_steps_generated.mojo"] = ("tools/tokenizer", gs.UNICODE_PIN)
    # the AnnData / MuData tables (tools/ops/embed_framework_tables.py SOURCES)
    out["src/formats/framework_tables_data.mojo"] = (
        "tools/ops/embed_framework_tables.py", "src/core/schema/adapters/anndata.json",
        "src/core/schema/adapters/mudata.json", "src/core/schema/adapters/single_cell_containers.json")
    return out


class Sources:
    """The transitive source closure of check files, hashed once per file (tools/ops/check_sources.py SourceGraph).
    `closure` is the Mojo files a root compiles (the group planner's); `key_closure` is what a key holds: a generated
    file replaced by its tracked inputs. Both resolve the two forms above; what is left unresolved is named
    (`<file>: import <module>`). RAW: `hashes` gives every file's raw digest (raw_keyed of the build's flags), else a
    Mojo file's is its code's."""

    def __init__(self, repo: Path, roots: list[Path], src: Path | None = None, raw: bool = False):
        self.raw = raw
        self.repo = Path(repo).resolve()   # the graph's paths are resolved: compared and made relative against these
        repo = self.repo
        # the Mojo import root (2026-12-09, the move under src/): imports resolve under it, and a file is keyed by its
        # import-root-relative path, as before the move. `src`: another import root laid out as src/ (the check tree of
        # tools/ops/check_overlay.py, THE UNIT FRONT FOR CHECKS: a unit-front program's closure is walked there)
        self.src = Path(src).resolve() if src is not None else repo / "src"
        # bench/ at the repository root (-I .); tests/ for the linked checks' package `native` (LINK_ROOTS)
        self.graph = check_sources.SourceGraph(self.src, also=(repo, *(repo / r for r in LINK_ROOTS)))
        self.graph.parse_all(roots)
        self.generated = generated_inputs()
        self.gen_modules = {rel[len("src/"):-len(".mojo")].replace("/", "."): rel for rel in self.generated}
        self.memo: dict[Path, tuple[frozenset, tuple, frozenset]] = {}
        self.key_memo: dict[Path, tuple[frozenset, tuple]] = {}
        self.gen_memo: dict[Path, frozenset] = {}
        # per file, once per Sources (each check's closure holds thousands of the same files: the path arithmetic and
        # the generated inputs' directory listings were done again for every check, 2026-12-16)
        self.rel_memo: dict[Path, str] = {}
        self.name_memo: dict[Path, str] = {}
        self.input_memo: dict[str, frozenset] = {}

    def _dotted(self, module: str, importer: Path) -> str | None:
        """MODULE as an absolute dotted name under src/ (a relative `.c` taken from IMPORTER's directory)."""
        if not module.startswith("."):
            return module
        dots = len(module) - len(module.lstrip("."))
        base = importer.parent
        for _ in range(dots - 1):
            base = base.parent
        target = base.joinpath(*[p for p in module.lstrip(".").split(".") if p])
        return ".".join(target.relative_to(self.src).parts) if target.is_relative_to(self.src) else None

    def _generated_of(self, missing) -> str | None:
        """The generated file an unresolved import names (absolute `a.b.c` or relative `.c` to its file), or None."""
        if not isinstance(missing, dict):
            return None
        dotted = self._dotted(str(missing.get("import", "")), self.src / str(missing.get("file", "")))
        return self.gen_modules.get(dotted or "")

    def _gen_imports(self, path: Path) -> frozenset:
        """The generated files PATH imports, whether or not they exist on disk. The resolver cannot say: an import of
        a module missing under an existing package (`core.unicode_printable_generated` beside core/__init__.mojo)
        resolves to the package's __init__.mojo and is reported as nothing missing, so without this a key held the
        generated file when present and nothing when absent (lane w26-evidence, the sparse laptop checkout). Read once
        per file per Sources."""
        if path not in self.gen_memo:
            hits = set()
            try:
                text = path.read_text(errors="replace")
            except OSError:
                text = ""
            if any(m.rsplit(".", 1)[-1] in text for m in self.gen_modules):
                for module, names in bincache.parse_imports(text):
                    dotted = self._dotted(module, path)
                    for name in [dotted] + [f"{dotted}.{n}" for n in names] if dotted else []:
                        if name in self.gen_modules:
                            hits.add(self.gen_modules[name])
            self.gen_memo[path] = frozenset(hits)
        return self.gen_memo[path]

    def _walk(self, root: Path) -> tuple[frozenset, tuple, frozenset]:
        root = root.resolve()
        if root not in self.memo:
            seen, unresolved, generated, todo = set(), set(), set(), [root]
            while todo:
                path = todo.pop()
                if path in seen:
                    continue
                seen.add(path)
                generated |= self._gen_imports(path)
                dependencies, missing = self.graph.nodes.get(path, ((), ()))
                for m in missing:
                    gen = self._generated_of(m)
                    if gen is not None:
                        generated.add(gen)
                    elif isinstance(m, dict):
                        unresolved.add(f"{m.get('file')}: import {m.get('import')}")
                    else:
                        unresolved.add(str(m))
                todo.extend(dependencies)
            self.memo[root] = (frozenset(seen), tuple(sorted(unresolved)), frozenset(generated))
        return self.memo[root]

    def closure(self, root: Path) -> tuple[frozenset, tuple]:
        files, unresolved, _ = self._walk(root)
        return files, unresolved

    def key_closure(self, root: Path) -> tuple[frozenset, tuple]:
        """(the files a key holds, the imports left unresolved): every generated file the closure reaches, present or
        imported before it exists, replaced by its tracked inputs (a directory input: every file under it)."""
        root = root.resolve()
        if root not in self.key_memo:
            files, unresolved, generated = self._walk(root)
            out = set()
            for path in files:
                if self._src_rel(path) in self.generated:
                    generated |= {self._src_rel(path)}
                else:
                    out.add(path)
            for rel in generated:
                for item in self.generated[rel]:
                    out |= self._input_files(item)
            self.key_memo[root] = (frozenset(out), unresolved)
        return self.key_memo[root]

    def _src_rel(self, path: Path) -> str:
        """A file of the import root by its src/-form name (the check tree's copy of a generated file is keyed by its
        inputs as the checkout's is), any other by its repository-relative path; "" outside both. Once per file."""
        rel = self.rel_memo.get(path)
        if rel is None:
            rel = ("src/" + path.relative_to(self.src).as_posix() if path.is_relative_to(self.src)
                   else str(path.relative_to(self.repo)) if path.is_relative_to(self.repo) else "")
            self.rel_memo[path] = rel
        return rel

    def _input_files(self, item: str) -> frozenset:
        """The files of one tracked input of a generated file (a directory: every file under it, no __pycache__).
        Listed once per Sources (the tree does not change under one key computation)."""
        if item not in self.input_memo:
            p = (self.repo / item).resolve()
            if p.is_dir():
                got = frozenset(f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
            elif p.is_file():
                got = frozenset((p,))
            else:
                got = frozenset()
            self.input_memo[item] = got
        return self.input_memo[item]

    def _name(self, p: Path) -> str:
        name = self.name_memo.get(p)
        if name is None:
            name = str(p.relative_to(self.src) if p.is_relative_to(self.src) else p.relative_to(self.repo))
            self.name_memo[p] = name
        return name

    def hashes(self, files) -> dict[str, str]:
        """{file: the digest a key holds for it} (module note BY THEIR CODE TOO). Each file is read once per Sources and
        each content scanned once per process, across the graph's workers (core_reach.code_items); what an earlier call
        read, `read` above all, is only looked up."""
        files = sorted(files)
        self.graph.hash_files(files)
        shas = self.graph.hashes
        if self.raw:
            return {self._name(p): shas[p] for p in files}
        code = {p: (self._name(p).startswith(mojo_code.DOCS_SHIPPED), shas[p]) for p in files if p.suffix == ".mojo"}
        todo = {key: p for p, key in code.items() if key not in _CODE_OF}
        if todo:
            import core_reach
            got = core_reach.code_items([(self._name(p), p) for p in todo.values()], self.graph.workers)
            _CODE_OF.update(zip(todo, (digest for _name, digest in got)))
        return {self._name(p): _CODE_OF[code[p]] if p in code else shas[p] for p in files}

    def read(self) -> None:
        """Digest every file the walks can reach now: a worker forked after it reads and scans none of them again."""
        self.hashes(self.graph.nodes)

    def tree(self) -> str:
        return key_of(self.hashes(Path(p).resolve() for p in bincache.tree_sources(self.src)))


def toolchain_fields(repo: Path, flags: list[str]) -> dict | None:
    """What the compiler contributes to the bytes, without its path; None when the checkout has no compiler."""
    facts = check_sources.toolchain_facts(repo)
    if not facts.get("available"):
        return None
    out = {k: facts[k] for k in ("compiler_sha256", "version", "locked", "installed", "precompiled_packages", "apple")}
    # THE COMPILER, NOT THE LOCK FILE (lane w32-tools-audit, 2026-12-12; Andrew: keys depend on check inputs, compiler
    # and flags only): the locked toolchain is its compiler packages; the sha256 of the whole pixi.lock moved every
    # program and verdict key when a test-only package (numpy, pytest) was added. The compiler's bytes, version, installed
    # packages and precompiled standard library are each keyed above.
    if isinstance(out.get("locked"), dict):
        out["locked"] = {k: v for k, v in out["locked"].items() if k != "pixi_lock_sha256"}
    system = dict(facts.get("os") or {})
    if "--target-cpu" in flags:
        system.pop("cpu", None)  # the target is pinned by the flags, so the build machine's chip is not an input
    out["os"] = system
    return out


def key_context(repo: Path, column: str, flags: list[str], environ=None) -> tuple[dict, dict] | None:
    """(the fields every key of this build shares, {check name: its path}); None when this build must not use the
    cache or keep verdicts (a fault named anywhere in the environment, or a checkout without a compiler). ONE
    implementation for the program keys (unit_fields) and the verdict keys (check_fields)."""
    import native_checks_report
    environ = os.environ if environ is None else environ
    # a fault named anywhere in the environment (dropped variables included) keeps the build out of the cache
    if bincache.is_sabotage({"build_env": bincache.build_env(environ), "args": flags}):
        return None
    environment = ts_build_env(environ)
    toolchain = toolchain_fields(repo, flags)
    if toolchain is None:
        return None
    paths = {name: repo / rel for name, (rel, _) in native_checks_report.testsuite_paths(repo).items()}
    device = None
    if column == "gpu":
        device = {"arch": bincache.device_arch(),
                  "ptxas": first_line([environ.get("MODULAR_NVPTX_COMPILER_PATH") or "ptxas", "--version"])}
    common = {"schema": SCHEMA, "column": column, "args": flags, "toolchain": toolchain, "build_env": environment,
              "device": device, "machine": platform.machine().lower()}
    return common, paths


def unit_fields(repo: Path, column: str, gen: Path, flags: list[str], environ=None) -> list[tuple[str, str, dict]]:
    """[(kind, id, fields)] for every unit of the plan; [] when this build must not use the cache."""
    ctx = key_context(repo, column, flags, environ)
    if ctx is None:
        return []
    common, paths = ctx
    units = read_plan(gen)
    missing = sorted({m for _, _, members in units for m in members} - set(paths))
    if missing:
        raise SystemExit(f"native_testsuite_cache: the plan names files that are not checks: {' '.join(missing[:5])}")
    # THE UNIT FRONT FOR CHECKS (tools/ops/check_overlay.py): a unit-front program compiles against the check tree, so
    # its closure is walked there and every file of it (the front's resolver and seams, the generated unit map and
    # hook forms, the check's own imports) is keyed by its bytes in that tree; `form` tells the two kinds of program
    # apart (the same members compile other code in each). A whole-core unit (`form <id> core`) is keyed as before.
    check_tree, whole_core = plan_form(gen)
    import check_overlay

    def front_path(member):   # the member's file in the check tree
        return check_overlay.tree_path(check_tree, paths[member], repo / "src")
    raw = raw_keyed(flags)
    sources = Sources(repo, [paths[m] for kind, ident, members in units for m in members
                             if check_tree is None or ident in whole_core], raw=raw)
    front = None
    if check_tree is not None:
        front = Sources(repo, [front_path(m) for _, ident, members in units if ident not in whole_core
                               for m in members], src=check_tree, raw=raw)
    trees: dict[int, str] = {}

    def one(unit):
        kind, ident, members = unit
        on_front = check_tree is not None and ident not in whole_core
        walk = front if on_front else sources
        files, unresolved = set(), set()
        for member in members:
            root = front_path(member) if on_front else paths[member]
            closure, missing_imports = walk.key_closure(root)
            files |= closure
            unresolved.update(missing_imports)
        generated = {}
        if kind == "group":
            for path in [gen / f"ts_group_{ident}.mojo"] + [gen / f"ts_{m}.mojo" for m in members]:
                generated[path.name.replace(f"ts_group_{ident}.mojo", "driver")] = file_key(path, raw)
        fields = dict(common, kind=kind, members=members, generated=generated, source=walk.hashes(files),
                      unresolved=sorted(unresolved))
        if on_front:
            fields["form"] = "unit-front"
        if unresolved:
            trees[id(walk)] = trees.get(id(walk)) or walk.tree()
            fields["tree"] = trees[id(walk)]
        return kind, ident, fields
    # each program keyed on its own: split over the cores (fork_map, the plan's order), every reachable file read once
    # before the split
    for walk in (sources,) + ((front,) if front is not None else ()):
        walk.read()
    return fork_map(one, units)


# --- THE VERDICT KEY of one check (lane w9-test-tiers; lane w26-evidence, 2026-12-12) --------------------------------
# Andrew, 2026-12-12: "we should mostly be using UNIT tests ... RENTING BOXES ... just to run tests we have already
# run". A check whose VERDICT KEY equals the key of its row in THE EVIDENCE TABLE (tools/ops/verdict_table.py) and
# PASSED is neither compiled nor run: its stored result (the sha it ran at) is written as its result, marked `reused:`
# (tools/ops/native_checks_report.py shows it so). The verdict key is the program key's fields for ONE check: its own
# source closure (not its group's: another member cannot change what this check runs; a generated file by its inputs,
# Sources.key_closure), the flags, the compiler (toolchain_fields), the compiler's environment, the column and device,
# what the check READS at run time that no import names (`data`: every tracked file under DATA_ROOTS that a string
# literal of its Mojo closure names), THE SOURCE COMPILED FOR IT (`copy`: the code digest of the member copy
# tools/ops/native_testsuite_groups.py copy_source writes for a grouped check, None when the file is compiled as it is)
# and the per-check timeout. A LINKED check (it imports mojo_api: its answers are the built C library's) also holds the
# LIBRARY KEY (`library`: verdict_table.library_key, over every unit's verify key); without one it gets no key and
# always runs.
# KEYS DEPEND ON CHECK INPUTS, COMPILER AND FLAGS ONLY (lane w32-tools-audit, 2026-12-12; Andrew, after box job
# cpc1-0101 compiled and ran all 884 checks because the key format moved with a tooling-only change). Before, `runner`
# held the sha256 of the check machinery (native_testsuite.sh, native_checks_steps.sh, native_testsuite_groups.py,
# tools/fixture_packs.py, RUN_INPUTS), so every edit of the scheduler, the planner or the compile runner re-keyed every
# check. Removed: what those files change in what a check COMPILES is keyed where it lands (the flags `args`, the member
# copy `copy`, the generated sources by their inputs, the data by its bytes); how a check is scheduled, grouped or run
# is not an input of its answer. A tooling defect that made a check fail is not carried: a FAILED row always runs
# again (verdict_table.plan), so a machinery fix reruns exactly the red rows. (One last re-key with this change: the
# `runner` field leaves every stored key.)
# THE CHECK MACHINERY: every tier or cache file (this module, the selection, the report reader, the import walker, the
# binary cache, the build and run scripts) is in no key and selects only the tool tests that name it
# (tools/ops/check_tiers.py MACHINERY); the toolchain moves every key through `toolchain`.
#: where the checks' run-time data lives (fixtures, oracle values, packed cases): repository-relative.
#: tests/custom_models (its input arrays and the pins of the six pretrained networks) and src/training/corpus (the
#: pinned byte-LM corpus) since 2026-12-15: the release checks tests/native/release_pretrained.mojo and
#: release_byte_lm.mojo read them by literal path, so a changed input moves their keys (before, parity_c_common2.mojo's
#: and the loss checks' reads there were in no key: their keys move once with this change)
#: python_capi/mojolearn_capi/models since lane w591 (2026-12-21): the verify's index and unit tables are data read at
#: run time there (core/verify_data.mojo, beside the packaged models core/verify_scratch.mojo names by its literal
#: "/python_capi/mojolearn_capi/models/"), so a check that runs verify lanes keys them (they were compiled into the
#: libraries, and so in the library keys)
DATA_ROOTS = ("src/checks", "tests/native", "fixtures", "bench", "tests/custom_models", "src/training/corpus",
              "python_capi/mojolearn_capi/models")
_LITERAL = re.compile(r'"([^"\n]{3,240})"')
#: THE VERIFY'S DATA (audit w984a, 2026-12-28). A check that calls the verify reads its index at run time, by a path the
#: library finds itself, so no literal of the check names it: since lane w591 took those tables out of the libraries, a
#: changed lane or reference kept such a check's old pass (verify_commands_public_check). The index lists every table's
#: sha256 and every reference, so it stands for them all. Asked of the check files alone (this expression's paths): the
#: adapter's generated modules hold every function's name, and no other check goes stale with the verify's data
VERIFY_INDEX = "python_capi/mojolearn_capi/models/verify_index.rows"
_CHECK_FILE = re.compile(r"/(?:tests/native|checks)/")
_RUNS_VERIFY = re.compile(
    r'"(?:verification\.|models\.verify)|mojolearn_verify_|^[ \t]*from core\.(?:core_verify|verify_(?:run|data|ask|'
    r'documents|profiles|conformance)) import', re.M)
# mojo_api directly, or the linked checks' package `native` (tests/native: mojo_api through it; cpc1-0098, lane w30-groups)
_LINKED = re.compile(r"^[ \t]*(from|import)[ \t]+(mojo_api|native)([.\s]|$)", re.M)


def overlay_targets(repo: Path) -> list[str]:
    """The src-relative modules through which a check's program reaches the built unit libraries in the split stage
    ([] without a map): every module tools/ops/capi_units.json's front overlay replaces, the schema hooks
    (core/member_schema_hooks.mojo: capi_split.stage rewrites it into the front's dispatch, whose hooks of a unit's
    modules ask that unit, `split_unit_hook`) and the split runtime itself (core/split_unit.mojo: the seam answers import
    it). Lane w46-plan, 2026-12-13: the overlay alone left out a check that reaches the schema hooks (through
    core/member_schema_table.mojo) and no resolver, which runs those hooks in the units with no library key."""
    try:
        m = json.loads((Path(repo) / "tools" / "ops" / "capi_units.json").read_text())
    except (OSError, ValueError):
        return []
    import capi_split   # the stage's own module names (one source)
    return sorted(set((m.get("front") or {}).get("overlay") or {}) | {capi_split.HOOKS, capi_split.SPLIT_RUNTIME})


def is_linked(path: Path) -> bool:
    """A check that imports the Mojo adapter (tools/ops/native_testsuite.sh is_linked, the same pattern)."""
    try:
        return bool(_LINKED.search(path.read_text(errors="replace")))
    except OSError:
        return False


def member_copy_sha(ntg, path: Path, raw: bool = False) -> str | None:
    """The digest (its code's, or its bytes' when RAW) of the member copy native_testsuite_groups.copy_source writes for
    PATH when it differs from the file (its `main()` rewritten to list its tests), else None (the file is compiled as it
    is, already in `source`)."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    copy, _ = ntg.copy_source(text)
    if copy is None or copy == text:
        return None
    return hashlib.sha256(copy.encode()).hexdigest() if raw else mojo_code.code_digest(path.name, copy.encode())


def tracked_data(repo: Path) -> list[str]:
    """Every tracked non-.mojo file under DATA_ROOTS (git ls-files; [] outside a git checkout)."""
    try:
        r = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "--", *DATA_ROOTS], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted(p for p in r.stdout.decode(errors="replace").split("\0") if p and not p.endswith(".mojo"))


class DataIndex:
    """Which tracked data files a set of source files names (module note VERDICT REUSE). A data file is named when a
    string literal of a closure file equals or ends with its path (repository- or src/-relative, or that of its
    unpacked case directory for a `<case>.tar` pack, tools/fixture_packs.py), lies inside it, or is a directory
    prefix of it. Literals are read once per file."""

    def __init__(self, repo: Path, data: list[str]):
        self.repo = repo
        self.data = data
        self.names: dict[str, set[str]] = {}
        for rel in data:
            for form in self.forms(rel):
                self.names.setdefault(form, set()).add(rel)
        self.literal_memo: dict[Path, frozenset] = {}
        self.lit_memo: dict[str, frozenset] = {}
        self.file_memo: dict[Path, frozenset] = {}

    @staticmethod
    def forms(rel: str) -> list[str]:
        out = [rel]
        if rel.startswith("src/"):
            out.append(rel[4:])
        if rel.endswith(".tar"):
            out += [f[:-4] for f in list(out)]
        return out

    def literals(self, path: Path) -> frozenset:
        if path not in self.literal_memo:
            try:
                text = path.read_text(errors="replace")
            except OSError:
                text = ""
            # (the comments too, on purpose, lane w984: a path a check builds from parts may stand whole only in its
            # docstring, and a key too wide only runs the check again)
            named = {m.strip("/") for m in _LITERAL.findall(text) if "/" in m}
            if _CHECK_FILE.search(path.as_posix()) and _RUNS_VERIFY.search(text):
                named.add(VERIFY_INDEX)
            self.literal_memo[path] = frozenset(named)
        return self.literal_memo[path]

    def named(self, files) -> set[str]:
        """The data files the literals of `files` name (each file's answer kept: a file is in many checks' closures)."""
        out: set[str] = set()
        for f in files:
            hit = self.file_memo.get(f)
            if hit is None:
                hit = frozenset().union(*(self.of_literal(lit) for lit in self.literals(f)))
                self.file_memo[f] = hit
            out |= hit
        return out

    def of_literal(self, lit: str) -> frozenset:
        """The data files one literal names, matched against every form once per literal (memoised: a literal
        repeats across checks, so the whole column costs unique literals x data files, not checks x both)."""
        if lit not in self.lit_memo:
            hit: set[str] = set()
            for form, rels in self.names.items():
                if form == lit or form.endswith("/" + lit) or lit.startswith(form + "/") or form.startswith(lit + "/"):
                    hit |= rels
            self.lit_memo[lit] = frozenset(hit)
        return self.lit_memo[lit]


#: checks (or keys) per worker below which `fork_map` does not fork: a pool costs more than a few checks
FORK_MIN_PER_WORKER = 8
#: (function, items) of the running fork_map, read by its forked workers (set only while the pool runs)
_FORK_WORK = None


def _fork_part(bounds):
    fn, items = _FORK_WORK
    lo, hi = bounds
    return [fn(items[i]) for i in range(lo, hi)]


def fork_map(fn, items, workers=None):
    """[fn(item) for item in items], in order, split over WORKERS forked processes (default: the allocation's cores,
    check_sources.planner_workers, at most one per FORK_MIN_PER_WORKER items). A forked worker starts with this
    process's memory, so FN and ITEMS are never sent (FN may be a closure; the parsed import graphs, the hashes and every
    memo of the caller are there already); only the answers come back, merged in the items' order, so the result is the
    serial one whatever the worker count. An exception in a worker is raised here as it was raised there (its type and
    words). Serial for one worker, or where the platform cannot fork."""
    global _FORK_WORK
    import multiprocessing
    items = list(items)
    if workers is None:
        workers = min(check_sources.planner_workers(), len(items) // FORK_MIN_PER_WORKER)
    workers = max(1, min(int(workers), len(items)))
    if workers <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        return [fn(item) for item in items]
    from concurrent.futures import ProcessPoolExecutor
    size = -(-len(items) // (4 * workers))   # four parts a worker: a slow part does not hold the others
    bounds = [(lo, min(lo + size, len(items))) for lo in range(0, len(items), size)]
    _FORK_WORK = (fn, items)
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
            return [answer for part in pool.map(_fork_part, bounds) for answer in part]
    finally:
        _FORK_WORK = None


def check_fields(repo: Path, column: str, names: list[str], flags: list[str], timeout: str = "900",
                 environ=None, library: str | None = None, units: str | None = None,
                 check_tree: Path | None = None, workers: int | None = None) -> list[tuple[str, dict]]:
    """[(name, fields)] of the verdict key of every named check (module note THE VERDICT KEY); [] when the build
    must not use the cache. A linked check is keyed only with LIBRARY (the library key); without it, and for a name
    that is not a check, it is left out (it runs). UNITS: the key of the built units a unit-front check opens (default
    LIBRARY). CHECK_TREE: the check tree (tools/ops/check_overlay.py stage_tree) a unit-front check's source is read
    in; without one it is read in the checkout (a superset of what its program compiles). WORKERS: the processes the
    checks are split over (fork_map; default the allocation's cores): the rows are the same for any count."""
    ctx = key_context(repo, column, flags, environ)
    if ctx is None:
        return []
    common, paths = ctx
    units = library if units is None else units
    keyed = [n for n in names if n in paths and (library is not None or not is_linked(paths[n]))]
    if not keyed:
        return []
    import native_testsuite_groups as ntg   # copy_source: the member copy a grouped check is compiled from
    raw = raw_keyed(flags)
    sources = Sources(repo, [paths[n] for n in keyed], raw=raw)
    targets = {(repo / "src" / t).resolve() for t in overlay_targets(repo)}
    whole_core = (os.environ if environ is None else environ).get("NC_TS_FORM", "front") == "core"
    linked = {n: is_linked(paths[n]) for n in keyed}   # each check file read once for it
    # THE UNIT-FRONT CHECKS' OWN SOURCES (lane w53-core-reach, 2026-12-13): such a check's program compiles its closure
    # in the CHECK TREE (tools/ops/check_overlay.py: the front's light resolver and seams, never every family), and the
    # families it reaches run in the built units (`units`). Its verdict held its CHECKOUT closure instead, which through
    # core/member_route_resolve.mojo reaches every family's rows and most of src/: an edit anywhere re-ran it although
    # its program and the units it opens did not change. Now its `source`, `data` and `unresolved` are read in the
    # check tree, exactly the program's compile inputs (native_testsuite_cache.unit_fields keys the program the same
    # way). The caller stages the tree once (tools/ops/verdict_table.py cmd_keys).
    # A front check is one whose checkout closure holds a target (_check_row decides it, in the worker); the tree's
    # Sources is parsed from every check that can be one (not linked): parsing more roots adds files to the graph and
    # changes no root's closure.
    front = None
    if not (whole_core or units is None or check_tree is None):
        candidates = [n for n in keyed if not linked[n]]
        if candidates:
            import check_overlay
            tree = Path(check_tree).resolve()
            files = {n: check_overlay.tree_path(tree, paths[n], repo / "src") for n in candidates}
            front = (tree, files, Sources(repo, list(files.values()), src=tree, raw=raw))
    # every file the walks can reach read once here, across the cores, before the checks are split: a forked worker
    # finds the digests and reads nothing again (the graphs hold exactly the files reachable from the roots)
    for walk in (sources,) + ((front[2],) if front is not None else ()):
        walk.read()
    state = _RowState(repo, common, paths, linked, sources, targets, whole_core, library, units, front, timeout, ntg)
    rows = fork_map(state.row, keyed, workers)
    return [row for row in rows if row is not None]


class _RowState:
    """What every check's row reads (check_fields), and the memos one process fills: the data index, the data files'
    hashes, the tree-hash fallback."""

    def __init__(self, repo, common, paths, linked, sources, targets, whole_core, library, units, front, timeout, ntg):
        self.repo, self.common, self.paths, self.linked = repo, common, paths, linked
        self.sources, self.targets, self.whole_core = sources, targets, whole_core
        self.library, self.units, self.front, self.timeout, self.ntg = library, units, front, timeout, ntg
        self.data = DataIndex(repo, tracked_data(repo))
        self.data_sha: dict[str, str] = {}
        self.trees: dict[int, str] = {}

    def row(self, name):
        return _check_row(self, name)


def _check_row(st, name):
    """One check's (name, fields), or None when it gets no key (check_fields; ST: _RowState)."""
    # THE UNIT FRONT FOR CHECKS (tools/ops/check_overlay.py): a core check whose closure holds a module the split stage
    # replaces with the front's form (the resolver, the function dispatch, a seam) runs that part of the product in the
    # built unit libraries, from the front's code, so its verdict also holds the UNITS' KEY (`units`: the built units'
    # build keys, tools/ops/verdict_table.py units_build_key; the verify keys' library key without them). Its own source
    # closure is the program's: read in the check tree (check_fields, lane w53-core-reach). A check that holds no such
    # module compiles the same code in both forms and is keyed by its checkout closure.
    repo, paths, front, data, data_sha = st.repo, st.paths, st.front, st.data, st.data_sha
    library, units, targets, whole_core, timeout = st.library, st.units, st.targets, st.whole_core, st.timeout
    # (the whole body is the loop body it was; each check's row reads only its own name and the shared state)
    walk = st.sources
    closure, unresolved = st.sources.key_closure(paths[name])
    linked = st.linked[name]
    on_front = front is not None and not linked and bool(closure & targets)
    if on_front:
        walk = front[2]
        closure, unresolved = walk.key_closure(front[1][name])
    refs = sorted(data.named(f for f in closure if f.suffix == ".mojo"))
    for rel in refs:
        if rel not in data_sha:
            data_sha[rel] = sha256_file(repo / rel) if (repo / rel).is_file() else None
    fields = dict(st.common, kind="check", members=[name], source=walk.hashes(closure),
                  unresolved=sorted(unresolved), data={rel: data_sha[rel] for rel in refs},
                  copy=None if linked else member_copy_sha(st.ntg, paths[name], st.sources.raw), timeout=str(timeout))
    if linked:
        fields.update(kind="linked-check", library=library)
    elif on_front:
        # EVERY UNIT, NOT A PER-CHECK SET (lane w48-finish, w46-plan doubt 1, decided by reading): the units a front
        # program opens are chosen at run time, not by its imports. The front's resolver and dispatch route by the
        # family number of the state in hand (core/split_unit.mojo), and that state is minted from a class or
        # function NAME the check passes at run time: parity_c_common2.method_call reads the class from the
        # handle's schema row (schema_estimator_ref), meta and compose checks name member estimators in strings,
        # and fixture-driven checks read them from data files. A set read from the closure (capi_split's
        # _class_units / _function_units over the check's literals) would miss names built or read at run time,
        # and a missed unit would carry a pass over a change to that unit. So the key holds every unit's key. (What the
        # process really opened is recorded by its run, and a passed row none of whose opened libraries moved is
        # carried: tools/ops/verdict_table.py CARRIED BY WHAT IT OPENED.)
        # `form` tells this source (the check tree's) from the checkout's.
        fields.update(form="unit-front", units=units)
    elif closure & targets and whole_core:
        # NC_TS_FORM=core (tools/ops/native_testsuite.sh): every family compiled into the program from its own
        # closure, no unit opened; said in the key so a pass in one form is never carried into the other
        fields["form"] = "whole-core"
    elif closure & targets:
        if units is None:
            # it runs part of its answer in the built units: without their key it gets none and always runs (as a
            # linked check does), never a key that a carried pass at another library would match (lane w46-plan)
            return None
        # no check tree given: its checkout closure (a superset of the families it can reach) and every unit's key
        fields["units"] = units
    if unresolved:
        # once per process and tree, not once per check (a forked worker makes its own, the same value)
        st.trees[id(walk)] = st.trees.get(id(walk)) or walk.tree()
        fields["tree"] = st.trees[id(walk)]
    return name, fields


def unit_keys(repo: Path, column: str, gen: Path, flags: list[str], environ=None) -> list[tuple[str, str, str]]:
    """[(kind, id, key)] for every unit of the plan; [] when this build must not use the cache."""
    return [(kind, ident, key_of(fields)) for kind, ident, fields in unit_fields(repo, column, gen, flags, environ)]


# --- level 1: the box's directory -------------------------------------------------------------------------------

def cache_dir(environ=None) -> Path | None:
    value = (os.environ if environ is None else environ).get("NC_TS_CACHE", "")
    return Path(value) if value else None


def entry(root: Path, key: str) -> Path:
    if not bincache.KEY_RE.match(key or ""):
        raise SystemExit(f"native_testsuite_cache: not a key: {key!r}")
    return root / key[:2] / key


def _link_or_copy(src: Path, dst: Path) -> None:
    """DST as a hard link to SRC on the same file system, else a copy (lane w32-tools-audit, 2026-12-12: the program
    cache and the job's bin/ held two copies of every program, one reason box job cpc1-0101 ran its disk down to 260 MB;
    nothing writes a program in place, and every read of the cache checks the bytes' sha256)."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _copy_executable(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=dst.name + ".")
    os.close(fd)
    os.unlink(tmp)
    _link_or_copy(src, Path(tmp))
    os.chmod(tmp, 0o755)
    os.replace(tmp, dst)


def local_get(root: Path | None, key: str, dst: Path) -> bool:
    if root is None:
        return False
    home = entry(root, key)
    try:
        meta = json.loads((home / "meta.json").read_text())
        if meta.get("key") != key or sha256_file(home / "bin") != meta.get("sha256"):
            return False
    except (OSError, ValueError):
        return False
    _copy_executable(home / "bin", dst)
    os.utime(home / "meta.json")
    return True


def prune(root: Path, days: float) -> int:
    removed, limit = 0, time.time() - days * 86400
    for meta in root.glob("??/*/meta.json"):
        try:
            if meta.stat().st_mtime < limit:
                shutil.rmtree(meta.parent)
                removed += 1
        except OSError:
            pass
    return removed


def local_put(root: Path | None, key: str, src: Path, days: float = 14.0) -> Path | None:
    """The entry directory holding `bin`, or None without a cache directory."""
    if root is None:
        return None
    home = entry(root, key)
    if (home / "meta.json").is_file():
        return home
    home.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=home.parent, prefix=key[:8] + "."))
    try:
        _link_or_copy(Path(src), tmp / "bin")
        (tmp / "meta.json").write_text(json.dumps({"schema": SCHEMA, "key": key, "sha256": sha256_file(tmp / "bin"),
                                                   "stored": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
        try:
            os.rename(tmp, home)
        except OSError:  # another build stored the same key first
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    prune(root, days)
    return home


# Kept for the callers and tests of the first version: the directory level alone.
def get(root: Path | None, key: str, dst: Path) -> bool:
    return local_get(root, key, dst)


def put(root: Path | None, key: str, src: Path, days: float = 14.0) -> bool:
    return local_put(root, key, src, days) is not None


# --- level 2: R2 through the URL map ----------------------------------------------------------------------------

def url_map(environ=None) -> dict | None:
    """The staged map (bincache.read_map) when NC_TS_URLS names one of namespace "ts"; else None."""
    path = (os.environ if environ is None else environ).get("NC_TS_URLS", "")
    if not path or not os.path.isfile(path):
        return None
    m = bincache.read_map(path)
    if m["header"].get("namespace") != NAMESPACE or not bincache.SEG_RE.match(m["header"].get("leg", "")):
        return None
    m["path"] = path
    return m


def read_fields(fields_dir: Path | None, key: str) -> dict | None:
    if fields_dir is None:
        return None
    try:
        fields = json.loads((fields_dir / f"{key}.json").read_text())
    except (OSError, ValueError):
        return None
    return fields if key_of(fields) == key else None


def remote_get(m: dict | None, key: str, fields: dict | None, dst: Path, root: Path | None) -> str:
    """'hit' (placed in dst and the directory), 'miss', or 'refused: <why>'."""
    if m is None or fields is None or key not in m["get"]:
        return "miss"
    with tempfile.TemporaryDirectory(prefix="ts-get-") as td:
        arc = Path(td) / "a.tar.gz"
        code = bincache.http_get(m["get"][key], str(arc))
        if code != 200:
            return "miss" if code == 404 else f"refused: GET HTTP {code}"
        try:
            _, blobs = bincache.verify_archive(str(arc), key, fields)
        except bincache.Reject as exc:
            return f"refused: {exc}"
        if set(blobs) != {"bin"}:
            return "refused: the archive holds other files than the program"
        prog = Path(td) / "bin"
        prog.write_bytes(blobs["bin"])
        home = local_put(root, key, prog)
        _copy_executable(home / "bin" if home else prog, dst)
    return "hit"


def first_difference(here, stored, prefix="") -> tuple[str, str, str] | None:
    """(dotted field path, this value, the stored value) of the first field, in sorted order, that differs; None when
    the two are equal."""
    if isinstance(here, dict) and isinstance(stored, dict):
        for name in sorted(set(here) | set(stored)):
            d = first_difference(here.get(name), stored.get(name), f"{prefix}.{name}" if prefix else str(name))
            if d:
                return d
        return None
    if here == stored:
        return None
    return prefix or "<root>", json.dumps(here, sort_keys=True)[:120], json.dumps(stored, sort_keys=True)[:120]


def _stored_fields(key: str, url: str, cache: Path) -> dict | None:
    """A stored program's key fields (its R2 sidecar), downloaded once per build into `cache`; None when unreadable
    or when they do not hash to their key."""
    path = cache / f"{key}.json"
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = cache / f".{key}.{os.getpid()}.part"
        if bincache.http_get(url, str(tmp)) != 200:
            tmp.unlink(missing_ok=True)
            return None
        os.replace(tmp, path)
    try:
        fields = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return fields if key_of(fields) == key else None


def nearest(m: dict | None, fields: dict | None, cache: Path) -> str:
    """THE MISS REPORT (rel-fix-1, 2026-11-27): the stored program nearest this one (the same unit, else the same
    column and kind with the most members in common) and the first key field that differs, from the field sidecars
    the map lists (bincache NAMESPACES "fields"). Fetched in parallel, once per build."""
    if m is None or fields is None:
        return "no map or no fields to compare"
    rows = sorted((m.get("fields") or {}).items())
    if not rows:
        return f"no stored key's fields to compare (the map lists {len(m['get'])} programs and no field records)"
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(16, len(rows))) as pool:
        stored = list(pool.map(lambda kv: (kv[0], _stored_fields(kv[0], kv[1], cache)), rows))
    members = set(fields.get("members") or ())

    def rank(item):
        other = item[1]
        same_unit = other.get("kind") == fields.get("kind") and other.get("members") == fields.get("members")
        return (same_unit, other.get("column") == fields.get("column"), other.get("kind") == fields.get("kind"),
                len(members & set(other.get("members") or ())))
    candidates = [(k, f) for k, f in stored if f is not None]
    if not candidates:
        return f"none of the {len(rows)} stored field records could be read"
    key, other = max(candidates, key=rank)
    diff = first_difference(fields, other)
    unit = f"{other.get('kind')} {' '.join(other.get('members') or [])[:120]}"
    if diff is None:
        return f"nearest stored key {key[:12]} ({unit}) has equal fields: its program is not in this map"
    path, here, there = diff
    return f"nearest stored key {key[:12]} ({unit}); first differing field {path}: here {here} / stored {there}"


def remote_put(m: dict | None, key: str, fields: dict | None, home: Path | None, src: Path,
               uploads: Path | None) -> str:
    """'uploaded <slot>', 'present', or 'skipped: <why>'. Records the upload for the Mac's promote."""
    if m is None or fields is None or uploads is None:
        return "skipped: no map, fields or upload record"
    if key in m["get"]:
        return "present"
    slot, url = bincache.claim_slot(m["path"], m["put"])
    if slot is None:
        return "skipped: every inbox slot of this job is used"
    with tempfile.TemporaryDirectory(prefix="ts-put-") as td:
        base = home
        if base is None:
            base = Path(td) / "entry"
            base.mkdir()
            shutil.copyfile(src, base / "bin")
        arc = Path(td) / "a.tar.gz"
        bincache.pack(str(arc), key, fields, str(base), ["bin"], {})
        code = bincache.http_put(url, str(arc))
        if code != 200:
            return f"skipped: PUT HTTP {code}"
    dest = "%s/%s/%s.tar.gz" % (bincache.NAMESPACES[NAMESPACE]["objects"], m["header"]["partition"], key)
    (uploads / "keys").mkdir(parents=True, exist_ok=True)
    (uploads / "keys" / f"{key}.json").write_text(json.dumps(fields, sort_keys=True))
    with open(uploads / "uploads.tsv", "a") as fh:  # one short line per write: O_APPEND keeps concurrent units whole
        fh.write("%s\t%s\t%s\t%s\tsabotage=0\n" % (m["header"]["leg"], slot, dest, key))
    return f"uploaded {slot}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keys")
    k.add_argument("--column", required=True, choices=("cpu", "gpu"))
    k.add_argument("--gen", required=True)
    k.add_argument("--flags", default="")
    k.add_argument("--repo", default=".")
    for name in ("get", "put"):
        s = sub.add_parser(name)
        s.add_argument("key")
        s.add_argument("path")
        s.add_argument("--fields", help="the keys/ directory `keys` wrote (needed for R2)")
    a = p.parse_args(argv)
    if a.cmd == "keys":
        gen = Path(a.gen).resolve()
        rows = unit_fields(Path(a.repo).resolve(), a.column, gen, a.flags.split())
        if rows:
            (gen / "keys").mkdir(exist_ok=True)
        for kind, ident, fields in rows:
            key = key_of(fields)
            (gen / "keys" / f"{key}.json").write_text(json.dumps(fields, sort_keys=True))
            print(kind, ident, key)
        return 0
    root, fields_dir = cache_dir(), Path(a.fields) if a.fields else None
    if a.cmd == "get":
        if local_get(root, a.key, Path(a.path)):
            return 0
        m, fields = url_map(), read_fields(fields_dir, a.key)
        verdict = remote_get(m, a.key, fields, Path(a.path), root)
        print(f"native_testsuite_cache: R2 {verdict}")
        if verdict == "miss" and m is not None and fields_dir is not None:
            print(f"native_testsuite_cache: R2 miss report: {nearest(m, fields, fields_dir.parent / 'r2-fields')}")
        return 0 if verdict == "hit" else 1
    home = local_put(root, a.key, Path(a.path), float(os.environ.get("NC_TS_CACHE_DAYS", "14")))
    uploads = Path(os.environ["NC_TS_UPLOADS"]) if os.environ.get("NC_TS_UPLOADS") else None
    m = url_map()
    if m is not None:
        print(f"native_testsuite_cache: R2 {remote_put(m, a.key, read_fields(fields_dir, a.key), home, Path(a.path), uploads)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
