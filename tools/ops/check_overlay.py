#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE UNIT FRONT FOR CHECKS (lane w44-unit-checks, 2026-12-13; Andrew: "we don't recompile the core for the library ...
so why do we recompile everything for the checks?"). A native check that reads core internals is compiled the way the
split C library's units are (tools/ops/capi_split.py): against the SPLIT STAGE, where the all-families resolver
(core/member_route_resolve.mojo `member_route`), the all-function-families dispatch (core/function_route_rows.mojo,
reached from core/function_route.mojo `_plan_build`) and every seam module are the front's forms
(capi/split/front/**, tools/ops/capi_units.json "overlay"), which ask the family's built unit library at run time
(core/split_unit.mojo) instead of compiling every family in. So a check program holds the modules it imports itself
(its unit's internals) and the front's light resolver, never every family; the other families run in the unit
libraries the library build already compiled.

Measured before (box job cpc1-0101, 32 cores): the 26 library units compiled once each in 17,268 core-seconds (longest
1,888 s, largest peak 12 GiB); the native check programs of the same job took about 160,000 core-seconds, because a
check that makes or fits a state by name reached `member_route` or `_plan_build` and recompiled the whole product
(19.6 to 25.4 GB and 1,580 to 3,840 s each).

    check_overlay.py stage --dest DIR          the check tree: every .mojo file of src/ (generated ones included), then
                                               capi_split.stage over it (the front overlay, core/split_unit.mojo, the
                                               generated unit map and schema-hook forms, the unit roots): the import
                                               root a check program compiles against (-I DIR)
    check_overlay.py reaches --tree DIR FILE   exit 0 when FILE's closure in the check tree reaches core/split_unit.mojo
                                               (its program loads the unit libraries at run time), 1 when not
    check_overlay.py rundir --program P --dir D --lib-dir L --front NAME
                                               THE RUN DIRECTORY (below) of one program
    check_overlay.py holders --tree DIR --files a,b,...
                                               the libraries of the split build (front and units) whose staged closure
                                               holds one of the files: the ones a sabotage of those files must rebuild
                                               (tools/ops/native_fault_runner.py)

THE SHARED PIECE WITH THE LIBRARY BUILD. The stage is capi_split.stage itself, called from here; capi_split.py is not
edited, so the library build key (capi_split.KEY_BUILD) does not move and no library unit is rebuilt or re-verified for
this change. The check tree adds the files the library's closure does not need (checks/, check-only helpers): a full
copy of src/'s Mojo files first, then the stage written over it, so every module of the library's closure is the
library's staged form and every other module is the checkout's.

THE RUN DIRECTORY. core/split_unit.mojo `_split_locate` (line 177) finds the unit libraries from the file its own code
was loaded from (dladdr): their directory, and the suffix after `libmojolearn_core` in its name; "never a path from the
environment". For a check program that file is the program itself (glibc's dladdr answers argv[0] for the main
program; macOS the path the program was started from). So a program that loads units runs from its run directory: a
hard link of the program named exactly as the column's front library (`libmojolearn_core.so` on the CPU column,
`libmojolearn_core_sm_89_identical.so` on the L40S's), beside one symbolic link per unit of tools/ops/capi_units.json and
one to the owned host math the units load from beside themselves (HELPERS), into the built library directory. One run
directory per program (native_testsuite.sh names it as the program: tsu/group_<k>, tsu/single_<name>). No product
code changes; the unit's HELLO words (layout, device, vendor, mode, index)
still refuse a unit of another column or build, and every piece of process state is a named SharedSlot of the one
Mojo runtime library (core/shared_slot.mojo), shared by the program and the units it opens.

WHAT STAYS WHOLE-CORE (native_testsuite_groups.py WHOLE_CORE): a check that reads an instrumentation define the
library is not built with (MOJOLEARN_RESIDENT_UPLOAD_COUNT on the GPU column: the counters are noted in the unit that
uploads, which counts nothing without the define), and a `native_testsuite.sh one -D ...` run (a define reaches only
the program, never the built units).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "src"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import capi_split  # noqa: E402  (the split stage, the unit map and the module names: one source)

SPLIT_RUNTIME = capi_split.SPLIT_RUNTIME     # core/split_unit.mojo: a closure holding it loads unit libraries
FRONT_PREFIX = "libmojolearn_core"           # core/split_unit.mojo `_split_locate`: the suffix follows this prefix
UNIT_PREFIX = "libmojolearn_unit_"
#: what a unit library loads from beside itself (audit w46-build): the owned host math, libMojolearnMath, found through
#: the unit's `$ORIGIN` (ELF) or `@loader_path` (Mach-O) search path (tools/ops/host_math.py), which is the directory
#: the unit was opened from: the run directory, whose unit names are links. Without its link there, a unit opened from
#: a run directory found the helper only when the runner happened to name the library directory in LD_LIBRARY_PATH.
HELPERS = (capi_split.host_math.HELPER["macho" if sys.platform == "darwin" else "elf"],)


def mojo_files(src: Path = SRC) -> list[str]:
    """Every .mojo file under `src` (src-relative), generated ones included; no cache or hidden directory."""
    out = []
    for top, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d != "__pycache__" and not d.startswith(".")]
        out += [os.path.relpath(os.path.join(top, f), src) for f in files if f.endswith(".mojo")]
    return sorted(out)


def stage_tree(dest, m=None) -> Path:
    """THE CHECK TREE (module note) in `dest`, rebuilt from nothing: src/'s Mojo files copied across a thread pool
    sized from the cores (file copies, independent), then capi_split.stage written over them. Seconds for the
    tree's ~6,000 files."""
    dest = Path(dest).resolve()
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    rels = mojo_files(SRC)

    def put(rel: str) -> None:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC / rel, dest / rel)

    workers = max(1, min(len(rels) or 1, capi_split.fanout.cores_allowed()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(put, rels))
    capi_split.stage(m or capi_split.load_map(), dest)
    return dest


def unit_names(m=None) -> list[str]:
    return [u["unit"] for u in (m or capi_split.load_map())["units"]]


def tree_path(tree: Path, path, src: Path = SRC) -> Path:
    """A check's file in the check tree: a path under `src` (or a repository-relative src/... or src-relative one)
    mapped under `tree`; any other absolute path as is."""
    p = Path(path)
    if p.is_absolute():
        try:
            return Path(tree) / p.resolve().relative_to(Path(src).resolve())
        except ValueError:
            return p
    parts = p.parts
    return Path(tree).joinpath(*(parts[1:] if parts and parts[0] == "src" else parts))


def closures(tree: Path, roots: list[Path]):
    """{root: the tree files it reaches}, one parsed graph for all roots (native_testsuite_cache.Sources over the check
    tree: parsed once per file, across worker processes)."""
    import native_testsuite_cache as ntc
    sources = ntc.Sources(REPO, list(roots), src=tree)
    return {r: sources.closure(r)[0] for r in roots}


def reaches_units(tree: Path, files) -> bool:
    """Whether a closure (`files`, resolved paths) holds core/split_unit.mojo: its program opens unit libraries."""
    runtime = (Path(tree) / SPLIT_RUNTIME).resolve()
    return runtime in files


def run_dir(program, directory, lib_dir, front_name: str, units: list[str]) -> Path:
    """THE RUN DIRECTORY (module note) of `program`: `directory`/<front_name> a hard link of it (a copy across file
    systems), beside `libmojolearn_unit_<unit><suffix>` -> `lib_dir`/same for every unit and the owned host math the
    units need (HELPERS) -> `lib_dir`/same (a link may dangle until the library is built: it is resolved when the unit
    is first opened). Returns the path to execute. Each name is replaced atomically, so a program rebuilt into the same
    tree is linked again in place."""
    if not front_name.startswith(FRONT_PREFIX):
        raise ValueError(f"{front_name}: the front's file name starts with {FRONT_PREFIX} (core/split_unit.mojo)")
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    target = d / front_name
    tmp = d / f".{front_name}.{os.getpid()}"
    tmp.unlink(missing_ok=True)
    try:
        os.link(program, tmp)
    except OSError:
        shutil.copy2(program, tmp)
    os.chmod(tmp, 0o755)
    os.replace(tmp, target)
    suffix = front_name[len(FRONT_PREFIX):]
    lib = Path(lib_dir).resolve()
    for name in [f"{UNIT_PREFIX}{u}{suffix}" for u in units] + list(HELPERS):
        link = d / f".{name}.{os.getpid()}"
        link.unlink(missing_ok=True)
        link.symlink_to(lib / name)
        os.replace(link, d / name)
    return target


_PATCHED = re.compile(r"^\+\+\+ b/(\S+)", re.M)


def patched_files(patch_text: str) -> list[str]:
    """The import-root-relative files a sabotage patch changes (its `+++ b/<path>` lines; applied with
    --directory=src, so they are src-relative)."""
    return sorted(set(_PATCHED.findall(patch_text)))


def holders(tree: Path, files, m=None) -> list[str]:
    """The libraries of the split build ("front" and unit names) whose staged closure in the check tree holds one of
    `files` (src-relative): the ones built from those files (tools/ops/native_fault_runner.py rebuilds exactly these
    for a sabotaged row whose driver loads units). A unit whose root is not written yet is left out, as the build
    leaves it out."""
    m = m or capi_split.load_map()
    tree = Path(tree)
    roots = {"front": tree / capi_split.ROOT_MODULE}
    roots.update({u["unit"]: tree / u["root"] for u in m["units"] if (tree / u["root"]).is_file()})
    reach = closures(tree, list(roots.values()))
    wanted = {(tree / f).resolve() for f in files}
    return [name for name, root in roots.items() if reach[root] & wanted]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--dest", required=True)
    r = sub.add_parser("reaches")
    r.add_argument("--tree", required=True)
    r.add_argument("file")
    d = sub.add_parser("rundir")
    d.add_argument("--program", required=True)
    d.add_argument("--dir", required=True)
    d.add_argument("--lib-dir", required=True)
    d.add_argument("--front", required=True, help="the column's front library file name, e.g. libmojolearn_core.so")
    h = sub.add_parser("holders")
    h.add_argument("--tree", required=True)
    h.add_argument("--files", required=True, help="comma list of src-relative files")
    a = ap.parse_args(argv)
    if a.cmd == "stage":
        print(f"check_overlay: the check tree in {stage_tree(a.dest)}")
        return 0
    if a.cmd == "reaches":
        tree = Path(a.tree).resolve()
        root = tree_path(tree, a.file).resolve()
        return 0 if reaches_units(tree, closures(tree, [root])[root]) else 1
    if a.cmd == "rundir":
        print(run_dir(a.program, a.dir, a.lib_dir, a.front, unit_names()))
        return 0
    print(" ".join(holders(Path(a.tree).resolve(), [f for f in a.files.split(",") if f])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
