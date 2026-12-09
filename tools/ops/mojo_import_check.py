#!/usr/bin/env python3
"""Static import check over every .mojo file in the tree (read-only, no compile).

For each `from X import a, b as c`, `import X` and `import X as Y` (plus the
`Y.name` uses of a module alias), resolve X the way the build does
(tools/bincache.py `parse_imports` and `resolve`, import roots: the repo root,
the C library build's `-I` root (the old second root `bindings/` went with the
old package, 2026-12-08), plus the importer's own directory) and report:

  MISSING_MODULE  <file>:<line>  <module>            module X names this tree and no file matches
  MISSING_NAME    <file>:<line>  <module>  <name>    X resolves but defines / re-exports no `name`

A name counts as present when the module file defines it at top level (def,
fn, struct, trait, comptime, alias, var), re-exports it with an import (any
`as` spelling), star-imports a module that has it, or names a submodule file.
Toolchain packages (bincache.EXTERNAL_TOP) are skipped.

Parallel over files: one unit per .mojo file, worker count from the host's
cores (`--jobs`, default os.cpu_count()); each worker holds only one file's
text and a per-process module-definition cache.

    python3 tools/ops/mojo_import_check.py [--root .] [--jobs N] [--out FILE]

Exit 0 when nothing is missing, 1 otherwise.
"""
import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bincache  # noqa: E402

SKIP_DIRS = {".pixi", ".git", "__pycache__", "node_modules", ".venv"}
DEF_RE_T = r"^(?:@\w+(?:\([^)]*\))?\s+)*(?:def|fn|struct|trait|comptime|alias|var)\s+%s\b"
ALIAS_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][\w.]*)\s+as\s+(\w+)\s*$", re.M)

ROOT = None
INCS = None

#: Importers with no runner, no `.checks` entry, no test and no release step that names them, whose imports name
#: code deleted on purpose. They are reported as DEAD_IMPORTER rows and do not fail the check; deleting them is
#: the orchestrator's decision (lane drivers-sweep, 2026-12-02).
KNOWN_DEAD = {
    "experiments/performance_ideas/A07/histogram_tasks.mojo":
        "imports N07 streamed_histogram, deleted as a loser by e5ad4d891b",
    "experiments/performance_ideas/I10/check.mojo":
        "imports training/checks/step_glue_check.mojo, deleted by e1cd993f23; its arms "
        "MOJOLEARN_TRAIN_LIVE_STATUS and MOJOLEARN_STEP_GLUE_TRIAL are tombstoned",
    "experiments/performance_ideas/I22/check.mojo":
        "imports ts_free_device/ts_free_host, replaced by native TSQR owners in d35084ea7f; "
        "its arms MOJOLEARN_IDN_TSQR_REUSE and MOJOLEARN_IDN_TSQR_STRIP_UPDATE are tombstoned",
    "experiments/performance_ideas/I22/reuse_check.mojo":
        "as I22/check.mojo",
}


def _init(root):
    global ROOT, INCS
    ROOT = Path(root).resolve()
    INCS = [ROOT / "src", ROOT]  # the import root src/ (2026-12-09), then the repository root (bench/, experiments/)
    bincache.cache_directory_listings(True)


def tree_files(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            if f.endswith(".mojo"):
                out.append(os.path.join(dirpath, f))
    return sorted(out)


def _strip_docstrings(text):
    """Blank out triple-quoted blocks so a name in prose is not a definition."""
    return re.sub(r'"""(?:.|\n)*?"""', lambda m: "\n" * m.group(0).count("\n"), text)


@lru_cache(maxsize=None)
def module_text(path):
    try:
        return _strip_docstrings(Path(path).read_text(errors="replace"))
    except OSError:
        return ""


#: `packaging/native/stage.py` stages the tree as the package `mojolearn`: `mojolearn.X` is the tree's `X`, and the
#: package's generated __init__.mojo re-exports these names from `checks.numerics`.
STAGED_PACKAGE = "mojolearn"
STAGED_INIT = ("checks.numerics", ("GLOBAL_NUMERIC_MODE", "NUMERIC_IDENTICAL", "NUMERIC_FAST"))


def staged(module):
    """The tree module a `mojolearn.X` import of the staged native package names, or None."""
    if module == STAGED_PACKAGE:
        return STAGED_INIT[0]
    if module.startswith(STAGED_PACKAGE + "."):
        return module[len(STAGED_PACKAGE) + 1:]
    return None


@lru_cache(maxsize=None)
def generated_text(rel):
    """A build-time generated module (bincache.GENERATED_SOURCES) is absent from a clean tree: a name is present
    when its generator's sources spell it."""
    gen = bincache.GENERATED_SOURCES[rel][0]
    path = ROOT / "src" / gen if (ROOT / "src" / gen).exists() else ROOT / gen  # a generator in src/ or tools/
    files = [path] if path.is_file() else sorted(q for q in path.rglob("*") if q.suffix in (".py", ".mojo"))
    return "\n".join(q.read_text(errors="replace") for q in files)


def generated_module(module):
    # GENERATED_SOURCES keys are repository-relative (src/...) since the src/ move; a module name is import-root-relative
    # (audit of lane src-no-python, 2026-12-09: without the prefix no generated import was recognised)
    rel = "src/" + module.replace(".", "/") + ".mojo"
    return rel if rel in bincache.GENERATED_SOURCES else None


def module_files(module, importer):
    """The module's own files (leaf .mojo or package __init__.mojo)."""
    if module.startswith("."):
        dots = len(module) - len(module.lstrip("."))
        base = importer.parent
        for _ in range(dots - 1):
            base = base.parent
        parts = [p for p in module.lstrip(".").split(".") if p]
        search = [base]
    else:
        parts = module.split(".")
        search = INCS + [importer.parent]
    out = []
    for root in search:
        cands = [root.joinpath(*parts, "__init__.mojo")] if parts else [root / "__init__.mojo"]
        if parts:
            cands.append(root.joinpath(*parts[:-1], parts[-1] + ".mojo"))
        for c in cands:
            if bincache.exact_source_file(c, root) and c not in out:
                out.append(c)
    return out, search, parts


def has_name(path, name, seen=None):
    """True when the module file at PATH defines or re-exports NAME."""
    seen = seen if seen is not None else set()
    key = str(path)
    if key in seen:
        return False
    seen.add(key)
    text = module_text(key)
    if re.search(DEF_RE_T % re.escape(name), text, re.M):
        return True
    if re.search(r"^\s*import\s+[\w.]+\s+as\s+%s\s*$" % re.escape(name), text, re.M):
        return True
    for m in re.finditer(r"^\s*from\s+(\S+)\s+import\s+(\([^)]*\)|[^\n]+)", text, re.M):
        mod = m.group(1)
        body = m.group(2).split("#", 1)[0] if not m.group(2).startswith("(") else re.sub(r"#[^\n]*", "", m.group(2))
        for item in body.strip("() \t\n").split(","):
            toks = item.split()
            if not toks:
                continue
            bound = toks[2] if len(toks) >= 3 and toks[1] == "as" else toks[0]
            if bound == name:
                return True
            if toks[0] == "*":
                files, _, _ = module_files(mod, Path(key))
                for f in files:
                    if has_name(f, name, seen):
                        return True
    return False


def name_present(module, name, importer):
    files, search, parts = module_files(module, importer)
    for root in search:
        pkg = root.joinpath(*parts) if parts else root
        for cand in (pkg / (name + ".mojo"), pkg / name / "__init__.mojo"):
            if bincache.exact_source_file(cand, root):
                return True
    return any(has_name(f, name) for f in files)


def _line_of(lines, module):
    pat = re.compile(r"^\s*(from\s+%s\s+import|import\s+%s\b)" % (re.escape(module), re.escape(module)))
    for i, line in enumerate(lines, 1):
        if pat.match(line):
            return i
    return 0


def check_file(path):
    importer = Path(path)
    rel = os.path.relpath(path, ROOT)
    try:
        raw = importer.read_text(errors="replace")
    except OSError as exc:
        return [("UNREADABLE", rel, 0, str(exc), "")]
    lines = raw.splitlines()
    out = []
    for spelled, names in bincache.parse_imports(raw):
        module = staged(spelled) or spelled
        top = module.lstrip(".").split(".")[0]
        if not module.startswith(".") and top in bincache.EXTERNAL_TOP:
            continue
        gen = generated_module(module)
        if gen is not None:
            for name in names:
                if name != "*" and not re.search(r"\b%s\b" % re.escape(name), generated_text(gen)):
                    out.append(("MISSING_NAME", rel, _line_of(lines, spelled), spelled, name))
            continue
        found = bincache.resolve(module, names, importer, INCS)
        files = module_files(module, importer)[0]
        submodules = [n for n in names if n != "*" and found and any(
            f.stem == n or f.parent.name == n and f.name == "__init__.mojo" for f in found)]
        if found is None or (not files and len(submodules) < len([n for n in names if n != "*"])):
            out.append(("MISSING_MODULE", rel, _line_of(lines, spelled), spelled, ""))
            continue
        for name in names:
            if name in ("*",) or not name:
                continue
            if not name_present(module, name, importer):
                out.append(("MISSING_NAME", rel, _line_of(lines, spelled), spelled, name))
    code = _strip_docstrings(raw)
    for m in ALIAS_IMPORT_RE.finditer(code):
        module, alias = m.group(1), m.group(2)
        if module.split(".")[0] in bincache.EXTERNAL_TOP:
            continue
        files, _, _ = module_files(module, importer)
        if not files:
            continue
        body = re.sub(r"#[^\n]*", "", code)
        for name in sorted(set(re.findall(r"(?<![\w.])%s\.(\w+)" % re.escape(alias), body))):
            if not name_present(module, name, importer):
                out.append(("MISSING_NAME", rel, _line_of(lines, module), module, name))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = str(Path(args.root).resolve())
    files = tree_files(root)
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init, initargs=(root,)) as pool:
        results = list(pool.map(check_file, files, chunksize=32))
    rows = sorted(r if r[1] not in KNOWN_DEAD else ("DEAD_IMPORTER",) + r[1:] for rs in results for r in rs)
    text = "".join("%s %s:%d %s %s\n" % r for r in rows)
    counts = {}
    for r in rows:
        counts[r[0]] = counts.get(r[0], 0) + 1
    summary = "mojo_import_check files=%d jobs=%d %s\n" % (
        len(files), args.jobs, " ".join("%s=%d" % kv for kv in sorted(counts.items())) or "missing=0")
    if args.out:
        Path(args.out).write_text(text + summary)
    else:
        sys.stdout.write(text)
    sys.stdout.write(summary)
    return 1 if any(r[0] != "DEAD_IMPORTER" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
