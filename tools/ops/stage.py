#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CORE'S SOURCE CLOSURE READER (build-time tooling; nothing here is installed or run by a caller).

`sources(root, entries, ...)` walks the Mojo imports from `entries` (import-root-relative modules) and answers every
source file the build stages: parent package initializers and conditional imports included. It REFUSES a closure
that imports Python, reaches an adapter tree, or names a module it cannot resolve. `rel_of` places a returned path in
a stage. Read by tools/ops/capi_build.sh, core_only_build.sh, stand_in_build.sh, capi_split.py, check_single_closure.py,
capi_fanout_check.py, core_reach.py and tools/six_lane_ab.py.

(Moved here from packaging/native/stage.py on deleting packaging/native/, the second Mojo distribution of the core's
sources; its staging into a `mojolearn` package, `namespace` and `stage`, went with it: the Mojo adapter is the
precompiled lib/mojo/mojo_api.mojoc in each platform's core archive, tools/ops/native_archive.py.)

A walk over one import graph: serial by nature (each file's imports decide the next files), well under a second.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
#: The Mojo import root (2026-12-09, the move under src/): every source path below is relative to it, as the imports
#: are.
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT / "tools"))
from bincache import EXTERNAL_TOP, parse_imports, resolve  # noqa: E402

#: The adapter trees a native closure must not reach, as module prefixes: the C library root (capi/, lane CAPI: its
#: @export functions are the C adapter's, not the Mojo package's). The Mojo adapter (mojo_api/, lane MOJOAPI) is
#: core-side and may be packaged. (lane old-python-core r4, 2026-12-08: "bindings" and "providers" left this list:
#: the old Python adapter tree is deleted, so an import of it is already refused below as an unresolved import.)
ADAPTER_TOPS = ("capi",)


def rel_of(path, roots):
    """`path` relative to the first of `roots` that holds it (a staged tree keeps that layout: `core/...` from the
    import root src/, `bench/...` from the repository root beside it, as the one flat tree had them)."""
    for base in roots:
        try:
            return path.relative_to(base)
        except ValueError:
            continue
    raise ValueError(f"{path} is outside the source roots {[str(r) for r in roots]}")


def sources(root, entries, adapter_tops=None, generated=(), also=()):
    """Resolve every local import, including parent initializers and conditional imports.

    `root` is the Mojo import root (the checkout's src/ since 2026-12-09); `entries` are relative to it.
    `also`: further import roots searched after `root`, as a compile's later `-I` (the repository root, for the few
    checks under src/ that import bench/, which stays at the repository root). Place a returned path in a stage with
    `rel_of(path, (root,) + tuple(also))`.
    `generated`: dotted module prefixes the caller writes into its stage itself, after this walk (the split build's
    core/split_unit_map and core/split_hooks_<unit>: never committed). An import of one is not followed and is not
    an unresolved import; every other missing module is still refused."""
    generated = tuple(generated)
    roots = tuple(Path(r).resolve() for r in (root,) + tuple(also))
    # `adapter_tops`: the top-level trees this closure may not reach (default ADAPTER_TOPS). The C API library's own
    # build passes the set without "capi": capi/ is the root being built there, and may import core but no adapter.
    if adapter_tops is None:
        adapter_tops = ADAPTER_TOPS
    pending = [root / entry for entry in entries]
    seen = set()
    # One directory listing per directory for this walk (the tree does not change under it; bincache `_names_in`):
    # without it every import listed its directories again (122,902 listings and 19 million path operations for one
    # stage on 2026-12-23: 92 s on the laptop and 39 to 70 minutes at one busy core on the box, where three library
    # builds staged at once before any compiler started: round 5).
    listings = {}
    # THE REST OF THE WALK'S REPEATS, ONCE PER WALK (lane w645, 2026-12-23; the same reason as `listings`: the tree does
    # not change under one walk). Each import still asked the file system again for its candidates (`is_dir` /
    # `is_file`), `resolve` answered the same (module, names, importer's directory) again for every file of a
    # directory that imports it (resolve reads the importer only through its directory), every pushed path was
    # resolved again however often it was pushed, and every package initializer was looked for again per file below
    # it. Each is now asked once per walk: `exists` (a candidate path), `answers` ((module, names, directory) ->
    # resolve's set, never mutated: the walk takes `found - seen`), `real` (a pushed path -> its resolve()) and `inits`
    # (an initializer path -> is_file). The answer is the same paths in the same sorted order, so the staged tree, and
    # every key read over it, is the same.
    exists, answers, real, inits = {}, {}, {}, {}

    def present(candidate):
        got = exists.get(candidate)
        if got is None:
            got = exists[candidate] = candidate.is_dir() or candidate.with_suffix(".mojo").is_file()
        return got

    while pending:
        pushed = pending.pop()
        path = real.get(pushed)
        if path is None:
            path = real[pushed] = pushed.resolve()
        rel = rel_of(path, roots)  # refuse a dependency outside the source roots
        if path in seen:
            continue
        seen.add(path)
        for module, names in parse_imports(path.read_text()):
            if generated and module.startswith(generated):
                continue
            if module == "python" or module.startswith(("python.", "std.python")):
                raise ValueError(f"Python runtime dependency in {rel}: {module}")
            if module == "std" and "python" in names:
                raise ValueError(f"Python runtime dependency in {rel}: std.python")
            # A native closure never reaches an adapter tree (lane SPLIT, 2026-12-05): a build that reached it would
            # carry adapter code.
            if module.split(".")[0] in adapter_tops:
                raise ValueError(f"adapter dependency in {rel}: {module}")
            # bincache's conservative resolver can return a parent initializer
            # even when the final module is absent. The build must refuse
            # that case rather than stage a tree with a broken import.
            if module.startswith("."):
                dots = len(module) - len(module.lstrip("."))
                base = path.parent
                for _ in range(dots - 1):
                    base = base.parent
                candidates = [base.joinpath(*module.lstrip(".").split("."))]
            else:
                candidates = [base.joinpath(*module.split(".")) for base in roots + (path.parent,)]
            if module.split(".")[0] not in EXTERNAL_TOP and not any(present(candidate) for candidate in candidates):
                raise ValueError(f"unresolved import in {rel}: {module}")
            asked = (module, tuple(names), path.parent)
            if asked in answers:
                found = answers[asked]
            else:
                found = answers[asked] = resolve(module, names, path, list(roots), listings)
            if found is None:
                raise ValueError(f"unresolved import in {rel}: {module}")
            pending.extend(found - seen)
        # An entry point can have parent packages even if nothing imports it.
        home = next(base for base in roots if path.is_relative_to(base))
        for parent in rel.parents:
            if parent == Path("."):
                continue
            init = home / parent / "__init__.mojo"
            there = inits.get(init)
            if there is None:
                there = inits[init] = init.is_file()
            if there and init not in seen:
                pending.append(init)
    return sorted(seen)
