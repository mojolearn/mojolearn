#!/usr/bin/env python3
"""tools/ops/check_move_dry_run.py -- the source-level proof of the Python adapter move, by dry run only.

It asks tools/ops/move_python_adapter_files.py for its plan (the renames and the full rewritten text of every file it
would edit; nothing is written), builds the tree AFTER the move in memory, and checks that tree with its own reading:
the import statements by tools/bincache.py parse_imports (the release's own reader, not the move tool's), the include
roots from the `-I` flags of every bindings/build_*.sh compile line, and its own resolver (bincache.resolve's
search: the roots, then the importer's directory; a relative import searches its package only).

THE THREE COUNTS (each must be 0):
  1  imports unresolved after the move: every import statement of every .mojo file of the planned tree that
     resolved before the move must resolve after it, and to the SAME file (followed through the renames); one that
     was already unresolved before is counted apart (pre-existing, with the list). 1b: resolves, but not to the
     same file; 1c: resolves to the same file and ALSO to another one it did not match before (a new shadow:
     which file the compiler takes then depends on its search order, which this check does not know); 1d: found
     through the include roots before, only beside the importer after (the rebuild fence's graph,
     tools/hooks/mojo_import_graph.py, searches the roots alone).
  2  core files that import a file that needs Python: a .mojo file outside the adapter tree (bindings/) and outside
     tests/, bench/, experiments/ whose import resolves to a file that needs Python. "Needs Python" is computed on
     the planned tree: the status tool's PY_RE on the REWRITTEN text (so `providers.python` imports that became
     `bindings.` ones no longer count by themselves), then the import closure. The guard's one admitted edge (a
     native check under checks/native_tests/ importing an image root, tools/python_free_dirs.sh) is counted apart.
  3  files that need Python left in a core directory (the same closure, the same directories).
And, beside them: the defined-names check of check_imports_defined.py on the planned tree (every `from M import a`
names something M defines or imports; new failures against the same check before the move), the agreement of the
move tool's statement reader with bincache.parse_imports on every file, the path references (`dir/name.mojo` in every
text file the move tool does not freeze that named a file before must name a file after), and the .py files (every
.py file the move edits still parses and keeps exactly its import statements).

  python3 tools/ops/check_move_dry_run.py [--map M] [--held] [--out FILE]
      --held   prove the tool's default plan, split-first rows held (count 3 then lists them); the default proves
               the final plan, every row moved (what the map says once its split-first files are split)
      --after  check the tree as it is on disk (after --apply), no plan: the same counts
Exit 1 when a count is not 0. Read-only: writes only --out.
Parallel: the move tool's plan runs one process per core; this check's parse of the planned tree too.
"""
import argparse
import ast
import collections
import fnmatch
import importlib.util
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


BC = load("bincache_for_check", "tools/bincache.py")
MV = load("move_python_adapter_files", "tools/ops/move_python_adapter_files.py")
PY_RE = re.compile(MV.PY_RE_TEXT, re.M)
ADAPTER = "bindings"
STAY_TOPS = ("tests", "bench", "experiments")
ADMITTED = (("checks/native_tests/*", "bindings/_mojolearn*.mojo"),)
DEF_RE = re.compile(r'^(?:@\S+\s+)*(?:def|fn|struct|trait|comptime|var|alias|let)\s+([A-Za-z_][A-Za-z0-9_]*)', re.M)
IMP_RE = re.compile(r'^from\s+([\w\.]+)\s+import\s+(\([^)]*\)|[^\n]+)', re.M)
PATH_RE = re.compile(r"(?<![A-Za-z0-9_.\-])((?:[A-Za-z0-9_\-]+/)+[A-Za-z0-9_\-]+\.mojo)(?![A-Za-z0-9_])")


def include_roots():
    """The `-I` roots of every binding compile line (bindings/build*.sh, the merged builder): their union, in the
    order first seen; '' for `.`. Independent of the move tool's reading of two of them."""
    roots = []
    for path in sorted((ROOT / "bindings").glob("*.sh")):
        text = path.read_text(errors="replace").replace("\\\n", " ")
        for line in text.splitlines():
            if line.lstrip().startswith("#"):
                continue
            for inc in re.findall(r"-I\s+(\S+)", line):
                inc = inc.strip("\"'")
                if "$" in inc:
                    continue
                r = "" if inc in (".", "./") else inc.rstrip("/") + "/"
                if r not in roots:
                    roots.append(r)
    return roots or ["", "bindings/"]


HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


def mojo_hunk_lines(text):
    """Line numbers of the hunk bodies of a patch whose target is a .mojo file: such a line is the patched file's
    own line, so a docstring or string line there stays as the file keeps it (the move leaves those)."""
    out, old_left, new_left, mojo = set(), 0, 0, False
    for n, line in enumerate(text.split("\n"), 1):
        if old_left > 0 or new_left > 0:
            tag = line[:1]
            if tag == "\\":
                continue
            if tag == "-":
                old_left -= 1
            elif tag == "+":
                new_left -= 1
            else:
                old_left -= 1
                new_left -= 1
            if mojo:
                out.add(n)
            continue
        m = HUNK_RE.match(line)
        if m:
            old_left = int(m.group(1)) if m.group(1) is not None else 1
            new_left = int(m.group(2)) if m.group(2) is not None else 1
        elif line.startswith("+++ "):
            mojo = line[4:].split("\t")[0].strip().endswith(".mojo")
    return out


def is_core(rel):
    top = rel.split("/", 1)[0]
    return top != ADAPTER and top not in STAY_TOPS


def admitted(importer, target):
    return any(fnmatch.fnmatchcase(importer, a) and fnmatch.fnmatchcase(target, b) for a, b in ADMITTED)


class Tree:
    """A planned tree: {path: text or None (read from disk at the path it had before)}."""

    def __init__(self, files, roots, external):
        self.files = set(files)
        self.dirs = {f.rsplit("/", 1)[0] for f in self.files if "/" in f}
        self.roots = roots
        self.external = external

    def resolve(self, module, names, importer, roots_only=False):
        """The files an import names (modules, named submodules, `*` packages), or None when it names this tree
        and nothing matches; an empty set for an external package. roots_only: the include roots alone, not the
        importer's directory."""
        idir = importer.rsplit("/", 1)[0] + "/" if "/" in importer else ""
        if module.startswith("."):
            dots = len(module) - len(module.lstrip("."))
            base = idir
            for _ in range(dots - 1):
                base = base.rstrip("/").rsplit("/", 1)[0] + "/" if "/" in base.rstrip("/") else ""
            parts = [p for p in module.lstrip(".").split(".") if p]
            search, ext = [base], False
        else:
            parts = module.split(".")
            search, ext = self.roots + ([] if roots_only else [idir]), parts[0] in self.external
        found = set()
        for root in search:
            for k in range(1, len(parts) + 1):
                if root + "/".join(parts[:k]) + "/__init__.mojo" in self.files:
                    found.add(root + "/".join(parts[:k]) + "/__init__.mojo")
            if parts and root + "/".join(parts) + ".mojo" in self.files:
                found.add(root + "/".join(parts) + ".mojo")
            pkg = root + "/".join(parts) + ("/" if parts else "")
            for name in names:
                if name == "*":
                    d = pkg.rstrip("/")
                    found.update(f for f in self.files if f.startswith(d + "/") and "/" not in f[len(d) + 1:])
                    continue
                for cand in (pkg + name + ".mojo", pkg + name + "/__init__.mojo"):
                    if cand in self.files:
                        found.add(cand)
        if not found and not ext:
            return None
        return found


def _parse(item):
    """(path, names Python, bincache imports, defined names, raw `from` imports, move-tool statements agree)."""
    rel, src, text = item
    if text is None:
        try:
            text = (ROOT / src).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return rel, False, [], set(), [], True
    imps = BC.parse_imports(text)
    mine = [(m, n) for _, _, _, m, n in MV.import_statements(text)]
    defined = set(DEF_RE.findall(text))
    raw = []
    for mod, body in IMP_RE.findall(text):
        names = []
        for part in body.strip("()").replace("\n", " ").split(","):
            part = part.split("#")[0].strip()
            if part:
                defined.add(part.split()[-1])
                if part != "*":
                    names.append(part.split()[0])
        raw.append((mod, names))
    return rel, bool(PY_RE.search(text)), imps, defined, raw, mine == imps


def parse_tree(items, workers):
    out = {}
    chunk = max(1, len(items) // (workers * 8) or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rel, py, imps, defined, raw, agree in pool.map(_parse, items, chunksize=chunk):
            out[rel] = (py, imps, defined, raw, agree)
    return out


def needs_python(parsed, tree, edges):
    lib = {f for f in parsed if f.split("/", 1)[0] not in STAY_TOPS}
    need = {f for f in lib if parsed[f][0]}
    rev = collections.defaultdict(set)
    for f, ts in edges.items():
        if f in lib:
            for t in ts:
                if not admitted(f, t):
                    rev[t].add(f)
    todo = list(need)
    while todo:
        t = todo.pop()
        for f in rev.get(t, ()):
            if f not in need:
                need.add(f)
                todo.append(f)
    return need


def graph(parsed, tree):
    edges, unresolved = {}, set()
    for f, (_, imps, _, _, _) in parsed.items():
        got = set()
        for module, names in imps:
            r = tree.resolve(module, names, f)
            if r is None:
                unresolved.add((f, module))
                continue
            got |= r
        got.discard(f)
        edges[f] = got
    return edges, unresolved


def undefined_names(parsed, files):
    """check_imports_defined.py on a tree: (file, module, name) for every `from M import name` with M resolved
    from the repository root that defines and imports no such name."""
    by_mod = {}
    for f in files:
        if f.endswith("/__init__.mojo"):
            by_mod[f[:-len("/__init__.mojo")].replace("/", ".")] = f
        elif f.endswith(".mojo"):
            by_mod.setdefault(f[:-len(".mojo")].replace("/", "."), f)
    tops = {f.split("/", 1)[0] for f in files if "/" in f}
    out = set()
    for f, (_, _, _, raw, _) in parsed.items():
        for mod, names in raw:
            if mod.startswith("std") or mod.startswith("."):
                continue
            target = by_mod.get(mod)
            if target is None or target not in parsed:
                if mod.split(".")[0] in tops and target is None:
                    out.add((f, mod, "<module not found>"))
                continue
            defined = parsed[target][2]
            for name in names:
                if name not in defined:
                    out.add((f, mod, name))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--map", default=MV.DEFAULT_MAP)
    ap.add_argument("--held", action="store_true", help="prove the default plan, split-first rows held")
    ap.add_argument("--after", action="store_true", help="check the tree on disk (after --apply), no plan")
    ap.add_argument("--out", help="write every list in full to this file (JSON)")
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--control-no-rewrite", action="store_true",
                    help="negative control: apply the renames but none of the rewrites (count 1 must then be large)")
    args = ap.parse_args()
    workers = MV.cores()
    roots = include_roots()
    external = set(BC.EXTERNAL_TOP)

    present = MV.present_files()
    if args.after:
        renames, new_text, frozen = [], {}, set()
    else:
        p = MV.plan(ROOT / args.map, not args.held, False, workers, record="text")
        renames = p["pending"]
        new_text = {rel: extra[0] for rel, counts, changed, ch, left, pr, dr, why, b, extra in p["results"]
                    if changed}
        frozen = {rel for rel, counts, changed, ch, left, pr, dr, why, b, extra in p["results"] if why}
        missing = [r[0] for r in p["results"] if r[2] and r[9][0] is None]
        if missing:
            sys.exit("the move tool's plan did not return the text of %d edited files" % len(missing))
        if args.control_no_rewrite:
            new_text = {}
    rename = dict(renames)
    back = {n: o for o, n in renames}
    after = (present - set(rename)) | set(rename.values())
    mojo_before = sorted(f for f in present if f.endswith(".mojo"))
    mojo_after = sorted(f for f in after if f.endswith(".mojo"))

    before_tree = Tree(mojo_before, roots, external)
    after_tree = Tree(mojo_after, roots, external)
    pb = parse_tree([(f, f, None) for f in mojo_before], workers)
    pa = parse_tree([(f, back.get(f, f), new_text.get(back.get(f, f))) for f in mojo_after], workers)
    disagree = sorted(f for f, v in pb.items() if not v[4])

    eb, ub = graph(pb, before_tree)
    ea, ua = graph(pa, after_tree)

    # 1: every import that resolved before resolves after, to the same file followed through the renames
    unresolved_new, retargeted, preexisting, shadowed, dir_only = [], [], [], [], []
    for f in mojo_after:
        src = back.get(f, f)
        imps_b = pb[src][1]
        imps_a = pa[f][1]
        if len(imps_b) != len(imps_a):
            retargeted.append("%s: %d import statements before, %d after" % (f, len(imps_b), len(imps_a)))
            continue
        for (mb, nb), (ma, na) in zip(imps_b, imps_a):
            rb = before_tree.resolve(mb, nb, src)
            ra = after_tree.resolve(ma, na, f)
            if ra is None:
                (preexisting if rb is None else unresolved_new).append("%s: from %s import %s" % (
                    f, ma, ", ".join(na[:4])))
                continue
            if rb is None:
                continue
            want = {rename.get(t, t) for t in rb if not t.endswith("/__init__.mojo")}
            got = {t for t in ra if not t.endswith("/__init__.mojo")}
            if not want <= got:
                retargeted.append("%s: `%s` meant %s, after the move %s" % (
                    f, ma, ",".join(sorted(want)), ",".join(sorted(got)) or "only package inits"))
            elif got - want:
                # the import now ALSO matches a file it did not before (a moved file under a root or beside the
                # importer shadows or is shadowed): which one the compiler takes depends on its search order
                shadowed.append("%s: `%s` meant %s, after the move also %s" % (
                    f, ma, ",".join(sorted(want)), ",".join(sorted(got - want))))
            if not ma.startswith("."):
                rb_roots = before_tree.resolve(mb, nb, src, roots_only=True)
                ra_roots = after_tree.resolve(ma, na, f, roots_only=True)
                if rb_roots is not None and rb_roots and ra_roots is None:
                    # found through the include roots before, only through the importer's directory after: the
                    # rebuild fence's graph (tools/hooks/mojo_import_graph.py) and perhaps the compiler miss it
                    dir_only.append("%s: `%s` (found only beside the importer after the move)" % (f, ma))

    # information for the build: files compiled under more than one module name (bare `x` and dotted `bindings.x`)
    def names_of_files(parsed, tree):
        seen = collections.defaultdict(set)
        for f, (_, imps, _, _, _) in parsed.items():
            for module, names in imps:
                if module.startswith("."):
                    continue
                r = tree.resolve(module, names, f) or set()
                parts = module.split(".")
                for t in r:
                    if MV.module_of(t).split(".")[-len(parts):] == parts:
                        seen[t].add(module)
        return {t: ms for t, ms in seen.items() if len(ms) > 1}
    multi_b = names_of_files(pb, before_tree)
    multi_a = names_of_files(pa, after_tree)
    multi_new = sorted("%s: %s" % (t, ", ".join(sorted(ms))) for t, ms in multi_a.items()
                       if len(multi_b.get(back.get(t, t), ())) < len(ms))

    # 2 and 3: Python-needing files and the core files that import them, on the planned tree
    need = needs_python(pa, after_tree, ea)
    core_imports, core_admitted = [], []
    for f in mojo_after:
        if not is_core(f):
            continue
        for t in sorted(ea.get(f, ())):
            if t in need:
                (core_admitted if admitted(f, t) else core_imports).append("%s imports %s" % (f, t))
    core_left = sorted(f for f in need if is_core(f))

    # beside: the defined-names check, before and after (followed through the renames)
    und_b = undefined_names(pb, set(mojo_before))
    und_a = undefined_names(pa, set(mojo_after))
    mod_map = {MV.module_of(o): MV.module_of(n) for o, n in renames}
    und_b_mapped = {(rename.get(f, f), mod_map.get(m, m), n) for f, m, n in und_b}
    und_new = sorted("%s: %s has no %s" % t for t in und_a - und_b_mapped)

    # beside: path references in text files the move edits or leaves (not the frozen ones)
    dangling, mirrored = [], []
    if not args.after:
        exists_before, exists_after = set(present), after
        for rel in sorted(present):
            if rel in frozen or rel.endswith(".mojo") or MV.protected(rel):
                continue
            if rel.startswith("docs/") and not rel.startswith(MV.DOCS_LIVE):
                continue
            text_b = None
            text_a = new_text.get(rel)
            if text_a is None:
                continue  # unchanged: its references are checked below only when they named a moved file
            try:
                text_b = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            lines_b, lines_a = text_b.split("\n"), text_a.split("\n")
            soft = mojo_hunk_lines(text_a) if rel.endswith((".patch", ".diff")) else set()
            for n, (lb, la) in enumerate(zip(lines_b, lines_a), 1):
                if any(mk in la for mk in MV.MARKERS):
                    continue
                for path in PATH_RE.findall(la):
                    if path in exists_after or path not in exists_before and path not in rename.values():
                        continue
                    (mirrored if n in soft else dangling).append("%s:%d: %s" % (rel, n, path))
        # unchanged text files that name a moved path (the tool should have rewritten them)
        moved_re = re.compile("|".join(re.escape(o) for o in sorted(rename, key=len, reverse=True)) or r"(?!x)x")
        for rel in sorted(present):
            if rel in new_text or rel in frozen or rel.endswith(".mojo") or MV.protected(rel):
                continue
            if rel.startswith("docs/") and not rel.startswith(MV.DOCS_LIVE):
                continue
            try:
                raw = (ROOT / rel).read_bytes()
            except OSError:
                continue
            if b"bindings/" not in raw and b"providers/" not in raw:
                continue
            text = raw.decode("utf-8", errors="replace")
            soft = mojo_hunk_lines(text) if rel.endswith((".patch", ".diff")) else set()
            for n, line in enumerate(text.split("\n"), 1):
                if moved_re.search(line) and not any(mk in line for mk in MV.MARKERS):
                    m = moved_re.search(line)
                    if re.match(r"[A-Za-z0-9_]", line[m.end():m.end() + 1] or " "):
                        continue  # a longer name that starts with a moved path
                    row = "%s:%d: %s (not rewritten)" % (rel, n, m.group(0))
                    (mirrored if n in soft else dangling).append(row)

    # beside: .py files the move edits still parse and keep their imports
    py_changed, py_bad = 0, []
    for rel, text_a in new_text.items():
        if not rel.endswith(".py"):
            continue
        py_changed += 1
        try:
            text_b = (ROOT / rel).read_text(encoding="utf-8")
            tb, ta = ast.parse(text_b), ast.parse(text_a)
        except SyntaxError as e:
            py_bad.append("%s: does not parse (%s)" % (rel, e))
            continue

        def imports(t):
            out = []
            for node in ast.walk(t):
                if isinstance(node, ast.Import):
                    out.extend(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    out.append("." * node.level + (node.module or "") + ":" + ",".join(a.name for a in node.names))
            return out
        if imports(tb) != imports(ta):
            py_bad.append("%s: its import statements changed" % rel)
    py_total = sum(1 for f in present if f.endswith(".py"))

    held = [] if args.after else p["held"]
    print("planned tree: %s; %d renames; %d files edited; include roots %s" % (
        "on disk" if args.after else ("default plan, split-first held (%d)" % len(held) if args.held
                                      else "final plan, every row moved"), len(renames), len(new_text), roots))
    print("Mojo files: %d before, %d after; Python-needing after: %d (adapter tree %d, tests/bench/experiments %d)"
          % (len(mojo_before), len(mojo_after), len(need) + sum(1 for f in mojo_after if f.split("/")[0] in STAY_TOPS
                                                                and pa[f][0]),
             sum(1 for f in need if f.startswith(ADAPTER + "/")),
             sum(1 for f in mojo_after if f.split("/")[0] in STAY_TOPS and pa[f][0])))
    print("the move tool's statement reader agrees with bincache.parse_imports on %d of %d files"
          % (len(mojo_before) - len(disagree), len(mojo_before)))
    imports_total = sum(len(v[1]) for v in pa.values())
    print("import statements checked after the move: %d" % imports_total)
    rows = [
        ("COUNT 1: imports unresolved after the move", unresolved_new),
        ("COUNT 1b: imports that resolve after the move but to another file", retargeted),
        ("COUNT 1c: imports that match an extra file after the move (a new shadow)", shadowed),
        ("COUNT 1d: imports found through the include roots before, only beside the importer after", dir_only),
        ("COUNT 2: core files importing a file that needs Python", core_imports),
        ("COUNT 3: files that need Python left in a core directory", core_left),
        ("imports unresolved before the move too (pre-existing, not the move's)", preexisting),
        ("admitted (checks/native_tests -> image root, the guard's one exception)", core_admitted),
        ("defined-names check: NEW failures after the move", und_new),
        ("path references that name no file after the move", dangling),
        ("left as the patched Mojo file keeps it (a docstring line inside a Mojo hunk)", mirrored),
        (".py files the move edits that no longer parse or changed imports (of %d edited, %d in the tree)"
         % (py_changed, py_total), py_bad),
        ("move tool reader disagrees with bincache.parse_imports", disagree),
    ]
    for title, items in rows:
        print("%s: %d" % (title, len(items)))
        for it in items[:args.limit]:
            print("  " + it)
        if len(items) > args.limit:
            print("  ... %d more" % (len(items) - args.limit))
    print("defined-names check before the move: %d failures; after: %d" % (len(und_b), len(und_a)))
    print("files imported under more than one module name (only a build shows how Mojo treats them): before %d, "
          "after %d; more names after the move: %d" % (len(multi_b), len(multi_a), len(multi_new)))
    for it in multi_new[:args.limit]:
        print("  " + it)
    if args.out:
        Path(args.out).write_text(json.dumps({t: i for t, i in rows}, indent=1))
    bad = (len(unresolved_new) + len(retargeted) + len(shadowed) + len(dir_only) + len(core_imports) + len(core_left) + len(und_new) + len(dangling)
           + len(py_bad) + len(disagree))
    print("PROOF %s" % ("HOLDS: every count is 0" if not bad else "FAILS: %d findings" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
