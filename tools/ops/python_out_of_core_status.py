#!/usr/bin/env python3
"""Python out of the core: where each wave stands, in one read-only command.

docs/plans/PYTHON_OUT_OF_CORE.md. Reads source files only (no import of
mojolearn, no compile, no network). Prints:

  1. per top-level directory: Mojo files, the files that name Python (the
     pattern of tools/python_free_dirs.sh: an import of `python`,
     `std.python` or `providers.python`, or the `PythonObject` type) and
     their code lines (non-blank, non-`#` lines), and every code line;
  2. per public family (tools/oracle/endpoint_map.tsv `family`): the public
     names by kind and their coverage by a Python-free core surface;
  3. with --names: one row per public name (name, kind, family, coverage,
     detail); with --tsv DIR: the three tables as TSV files in DIR.

Coverage of a public name:
  MEMBER-FULL / MEMBER-PARTIAL  a class marked `_mojolearn_member = (family,
                 kind)` whose member family is published (core/member_abi.mojo;
                 a `member_publish[MEMBER_FAMILY_<X>]` site) and dispatches the
                 member operation of every public method (PARTIAL: some not);
  ENTRY          a function listed by a family entry's operation list (a
                 `comptime <X>_OPERATIONS = "<code> <name> <param>;..."` line
                 in core/*_entry.mojo; the function form, PYTHON_OUT_OF_CORE.md);
  NATIVE-DOOR    a function whose public body names a native operation (a
                 string argument or `_OP.<name>` of its one native call) that
                 a Mojo door dispatches (`== "<name>"`, or the
                 `<X>_OPN_<NAME>` code of the operation-name tables), and none
                 of those door files holds a BY-NAME crossing (below);
  BY-NAME        the same trace reaches a door file that holds a BY-NAME
                 crossing: a compiled export called by name with boxed
                 Python values in RUN (`py_call(py_attr(image, "x_..."), ...)`,
                 `py_call(neural_descriptor_entry(...))`, a by-name
                 `neural_descriptor_entry(binding, "x_...")` read). File
                 granularity: one such site marks every function its file
                 serves; the sites themselves are listed (section "by-name
                 crossings");
  NONE           a function none of the above traces (its native call is not
                 a literal operation name, or no door dispatches it); a class
                 that is not a member; n/a for a module.

Lane typed-core-L8 wave 5: before, every function that was not on a
core/*_entry.mojo list counted NONE, so the conversions onto typed tables
(neural descriptor tables, entry tables, GIL-released typed runs) never moved
the count; NATIVE-DOOR / BY-NAME are that progress, read from the source.

The file scan is split over every core of the host (one unit per file,
worker count from os.cpu_count()); the rest is a few small tables.

  python3 -I tools/ops/python_out_of_core_status.py [--repo DIR] [--names] [--tsv DIR]
"""
import argparse
import ast
import collections
import concurrent.futures
import os
import re
import sys

PY_RE = re.compile(r"^[ \t]*(from|import)[ \t]+((std\.)?python|providers\.python)([.\s]|$)|PythonObject", re.M)
SKIP_DIRS = {".git", "build", "node_modules", ".pixi", "__pycache__", "dist"}
METHOD_OP = {
    "fit": ["FIT"], "predict": ["PREDICT"], "predict_proba": ["PREDICT_PROBA"],
    "predict_log_proba": ["PREDICT_PROBA"], "decision_function": ["DECISION"], "score": ["SCORE"],
    "transform": ["TRANSFORM"], "inverse_transform": ["INVERSE_TRANSFORM"], "partial_fit": ["PARTIAL_FIT"],
    "score_samples": ["SCORE_SAMPLES"], "fit_transform": ["FIT", "TRANSFORM"], "fit_predict": ["FIT", "PREDICT"],
    "save": ["EXPORT"], "load": ["IMPORT"],
}
BOILER = {"get_params", "set_params", "get_metadata_routing", "set_output", "get_feature_names_out",
          "fit_predict_proba", "check", "vendor_used", "numeric_mode_used"}
OP_RE = re.compile(r"operation\s*==\s*MEMBER_OP_(\w+)")
IMPORT_RE = re.compile(r"^from ([\w.]+) import", re.M)
OPS_LIST_RE = re.compile(r'^comptime \w+_OPERATIONS = "([^"]*)"', re.M)


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


SITE_RE = re.compile(r"member_publish\[MEMBER_FAMILY_(\w+)\]")
#: A door dispatching an operation: by its name (`operation == "kpss_test"`) or by the code of the operation-name
#: tables, whose constant is `<OWNER>_OPN_<NAME IN UPPER CASE>` (bindings/operation_names_*.mojo, *_keys_unpack.mojo).
OP_EQ_RE = re.compile(r'\b(?:operation|op|operation_name)\s*==\s*"([a-z][a-z0-9_]*)"')
OPN_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*?_OPN_([A-Z0-9_]+)\b")
#: The files that only DEFINE or register the codes (not doors).
OPN_TABLE_FILES = ("operation_names_", "native_operation_codes.mojo")
#: BY-NAME crossings in RUN: a compiled export called by name with boxed Python values (the form waves 4e-5 moved onto
#: typed tables). Not one: a factory read (`neural_descriptor_entry(binding, "<name>_api_v1")`), a vendor or mode
#: read-back called once at route resolution (`..._vendor`, `..._numeric_mode`), an existence probe
#: (`neural_descriptor_entry(binding, "x_...", False) is not None`).
BYNAME_RES = (
    re.compile(r'py_call\(\s*py_attr\(\s*\w+\s*,\s*"x_\w+"\s*\)'),
    re.compile(r'py_call\(\s*neural_descriptor_entry\(\s*[\w.\[\]()]+\s*,\s*"(?!\w*_(?:vendor|numeric_mode)")\w+"'),
    re.compile(r'neural_descriptor_entry\(\s*[\w.\[\]()]+\s*,\s*"x_(?!\w*_v1")\w+"'
               r'(?!\s*,\s*False\s*\)\s*is\s+(?:not\s+)?None)'),
)


#: A binding's compiled entries (`module.def_py_c_function(x_astro_c, "x_astro_call")`, `m.def_function[f]("name")`),
#: the functions a file defines and the door modules it imports: the trace of an int-coded public function (one
#: `_DOOR(code, ...)` call into its module's connected entry) to the door files behind that entry.
REG_RE = re.compile(r'def_py_c_function\(\s*(\w+)\s*,\s*"(\w+)"\s*\)|def_function\[\s*(\w+)[^\]]*\]\(\s*"(\w+)"\s*\)')
DEF_RE = re.compile(r"^def (\w+)\(", re.M)
DOOR_IMPORT_RE = re.compile(r"^from ((?:bindings|providers\.python)\.\w+) import", re.M)


def scan_file(path):
    """(path, names_python, code_lines, member families it publishes, the
    member modules it imports, the operations it dispatches, its by-name
    crossing lines, (entry registrations, defined functions, imported door
    modules)) of one Mojo file."""
    text = read(path)
    code = sum(1 for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#"))
    fams = tuple(sorted(set(SITE_RE.findall(text))))
    mods = tuple(m for m in IMPORT_RE.findall(text) if "member" in m) if fams else ()
    ops = ()
    byname = ()
    links = ((), (), ())
    base = os.path.basename(path)
    if path.startswith(("bindings/", "providers/")):
        regs = tuple((m.group(1) or m.group(3), m.group(2) or m.group(4)) for m in REG_RE.finditer(text))
        links = (regs, tuple(DEF_RE.findall(text)), tuple(sorted(set(DOOR_IMPORT_RE.findall(text)))))
    if path.startswith(("bindings/", "providers/")) and not base.startswith(OPN_TABLE_FILES):
        found = set(OP_EQ_RE.findall(text))
        if not base.endswith("_keys_unpack.mojo"):
            found |= {name.lower() for name in OPN_RE.findall(text)}
        ops = tuple(sorted(found))
        lines = []
        for rx in BYNAME_RES:
            for m in rx.finditer(text):
                lines.append(text.count("\n", 0, m.start()) + 1)
        byname = tuple(sorted(set(lines)))
    return path, bool(PY_RE.search(text)), code, fams, mods, ops, byname, links


def mojo_files(repo):
    out = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for f in files:
            if f.endswith(".mojo"):
                out.append(os.path.relpath(os.path.join(root, f), repo))
    return sorted(out)


def scan(repo, files):
    """Every file's scan, split over the host's cores."""
    workers = max(1, os.cpu_count() or 1)
    chunk = max(1, len(files) // (workers * 8))
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(scan_file, files, chunksize=chunk))
    finally:
        os.chdir(cwd)


def directory_table(rows):
    table = collections.OrderedDict()
    for path, names, code, *_ in rows:
        top = path.split("/", 1)[0] if "/" in path else "."
        if path.startswith("providers/python/"):
            top = "providers/python"
        t = table.setdefault(top, [0, 0, 0, 0])
        t[0] += 1
        t[3] += code
        if names:
            t[1] += 1
            t[2] += code
    return sorted(table.items(), key=lambda kv: (-kv[1][2], kv[0]))


# ---------------------------------------------------------------- the public surface


def member_families(repo):
    src = read(os.path.join(repo, "core/member_families.mojo"))
    fams = {}
    for m in re.finditer(r"comptime MEMBER_FAMILY_(\w+) = (\d+)", src):
        if m.group(1) != "COUNT":
            fams[int(m.group(2))] = m.group(1)
    return fams


def published_ops(repo, rows):
    """{family name: set of member operations its publish site's files dispatch}
    (the publish sites and their member imports come from the parallel scan)."""
    ops = collections.defaultdict(set)
    for path, _, _, fams, mods, *_ in rows:
        if not fams or path.startswith(("core/member_abi", "checks/", "tests/", "experiments/")):
            continue
        member = [path]
        for mod in mods:
            if mod not in ("core.member_abi", "core.member_families"):
                p = mod.replace(".", "/") + ".mojo"
                if os.path.exists(os.path.join(repo, p)) and p not in member:
                    member.append(p)
        found = set()
        for mf in member:  # a publish site and its few member modules
            found |= set(OP_RE.findall(read(os.path.join(repo, mf))))
        for fam in fams:
            ops[fam] |= found
    return ops


def entry_functions(repo):
    """{public function name: entry file} from every core/*_entry.mojo operation list."""
    out = {}
    core = os.path.join(repo, "core")
    for f in sorted(os.listdir(core)):
        if not f.endswith("_entry.mojo"):
            continue
        for listed in OPS_LIST_RE.findall(read(os.path.join(core, f))):
            for row in listed.split(";"):
                parts = row.split()
                if len(parts) >= 2:
                    # one program may answer several public names, comma-joined
                    for name in parts[1].split(","):
                        out[name] = "core/" + f
    return out


OP_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _function_ops(node):
    """The operation names a public function's body hands its native call: string constants that look like an
    operation name and `_OP.<name>`-style attribute names (the door tables decide which of them are operations)."""
    found = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and OP_NAME_RE.match(sub.value):
            found.add(sub.value)
        elif isinstance(sub, ast.Attribute) and OP_NAME_RE.match(sub.attr) and sub.attr.startswith("family_"):
            found.add(sub.attr)
    return found


def python_classes(repo, functions=None):
    """{(file, class): (methods, mark, predict_only, bases)} of python/mojolearn; with `functions` (a dict) also
    {(file, function): candidate operation names} of its module-level functions, from the same parse."""
    classes, by_name = {}, collections.defaultdict(list)
    pkg = os.path.join(repo, "python/mojolearn")
    for root, _, fs in os.walk(pkg):
        for f in fs:
            if not f.endswith(".py"):
                continue
            path = os.path.relpath(os.path.join(root, f), repo)
            try:
                tree = ast.parse(read(os.path.join(repo, path)))
            except SyntaxError:
                continue
            if functions is not None:
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        functions[(path, node.name)] = _function_ops(node)
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                methods, mark, predict_only = set(), None, False
                bases = [getattr(b, "id", getattr(b, "attr", "")) for b in node.bases]
                for st in node.body:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        decos = {getattr(d, "id", getattr(d, "attr", "")) for d in st.decorator_list}
                        if not decos & {"property", "cached_property", "setter"}:
                            methods.add(st.name)
                    elif isinstance(st, ast.Assign):
                        for t in st.targets:
                            if not isinstance(t, ast.Name):
                                continue
                            if t.id == "_mojolearn_member" and isinstance(st.value, ast.Tuple):
                                try:
                                    mark = tuple(ast.literal_eval(st.value))
                                except (ValueError, SyntaxError):
                                    mark = None
                            elif t.id == "_mojolearn_member_predict_only":
                                predict_only = True
                            elif isinstance(st.value, ast.Name) and t.id in ("fit", "predict", "transform"):
                                methods.add(t.id)
                classes[(path, node.name)] = (methods, mark, predict_only, bases)
                by_name[node.name].append((path, node.name))
    return classes, by_name


def class_view(key, classes, by_name, seen=None):
    seen = seen if seen is not None else set()
    if key in seen or key not in classes:
        return set(), None, False
    seen.add(key)
    methods, mark, predict_only, bases = classes[key]
    methods = set(methods)
    for b in bases:
        cands = by_name.get(b, [])
        if not cands:
            continue
        same = [c for c in cands if c[0] == key[0]]
        m2, mark2, po2 = class_view((same or cands)[0], classes, by_name, seen)
        methods |= m2
        mark = mark if mark is not None else mark2
        predict_only = predict_only or po2
    return methods, mark, predict_only


def door_operations(rows_scanned):
    """{operation name: {door file: its by-name crossing lines}} from the parallel scan."""
    doors = collections.defaultdict(dict)
    for path, _, _, _, _, door_ops, byname, _ in rows_scanned:
        for op in door_ops:
            doors[op][path] = byname
    return doors


def entry_doors(rows_scanned, depth=1):
    """{compiled entry name: {door file: its by-name lines}}: the file defining the function a binding registers
    under that name, and the door modules it imports, `depth` levels (a family's dispatcher and its operation
    doors; the shared helpers they import are door modules too, so the closure stays shallow)."""
    byname = {path: sites for path, _, _, _, _, _, sites, _ in rows_scanned}
    imports = {}
    defined = {}
    regs = {}
    for path, _, _, _, _, _, _, (r, defs, imps) in rows_scanned:
        imports[path] = [m.replace(".", "/") + ".mojo" for m in imps]
        for d in defs:
            defined.setdefault(d, path)
        for fn, name in r:
            # a family's one public entry is `<family>_call` (x_astro_call, x_bayes_call, ...); read-backs and
            # exports shared by name across many bindings (numeric_mode, vendor) would link a module to all of them
            if name.endswith("_call"):
                regs.setdefault(name, fn)
    out = {}
    for name, fn in regs.items():
        root = defined.get(fn)
        if root is None:
            continue
        seen = {root}
        frontier = [root]
        for _ in range(depth):
            nxt = []
            for f in frontier:  # glue: one family's few door modules, a fixed depth
                for g in imports.get(f, []):
                    if g in byname and g not in seen:
                        seen.add(g)
                        nxt.append(g)
            frontier = nxt
        out[name] = {f: byname.get(f, ()) for f in seen}
    return out


def module_entries(repo, path, entries, cache):
    """The compiled entry names a public Python module connects: string constants and attribute names that a binding
    registers, in the module and in the private sibling modules it imports (`from ._x_door import ...`, where the
    families keep their one connection)."""
    if path in cache:
        return cache[path]
    found = set()
    todo = [path]
    seen = set()
    while todo:  # glue: the module and its directly imported private siblings
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        try:
            tree = ast.parse(read(os.path.join(repo, p)))
        except SyntaxError:
            continue
        for sub in ast.walk(tree):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in entries:
                found.add(sub.value)
            elif isinstance(sub, ast.Attribute) and sub.attr in entries:
                found.add(sub.attr)
            elif p == path and isinstance(sub, ast.ImportFrom) and sub.level == 1 and sub.module \
                    and sub.module.startswith("_"):
                sibling = os.path.join(os.path.dirname(p), sub.module.replace(".", "/") + ".py")
                if os.path.exists(os.path.join(repo, sibling)):
                    todo.append(sibling)
    cache[path] = found
    return found


def function_doors(candidates, doors):
    """{door file: by-name lines} of the operations a public function's body names (its candidate strings that a
    door dispatches)."""
    out = {}
    for op in candidates:
        for path, sites in doors.get(op, {}).items():
            out[path] = sites
    return out


def surface(repo, rows_scanned):
    rows = [l.rstrip("\n").split("\t") for l in read(os.path.join(repo, "tools/oracle/endpoint_map.tsv")).splitlines()
            if l and not l.startswith("#")]
    if rows and rows[0][0] == "name":
        rows = rows[1:]
    fams = member_families(repo)
    ops = published_ops(repo, rows_scanned)
    entries = entry_functions(repo)
    functions = {}
    classes, by_name = python_classes(repo, functions)
    doors = door_operations(rows_scanned)
    by_entry = entry_doors(rows_scanned)
    module_cache = {}
    out = []
    for r in rows:
        if len(r) < 5:
            continue
        name, kind, family, at = r[0], r[2], r[3], r[4]
        path = at.partition(":")[0]
        short = name.split(".")[-1]
        cov, detail = ("n/a", "module") if kind == "module" else ("NONE", "-")
        if kind == "function" and short in entries:
            cov, detail = "ENTRY", entries[short]
        elif kind == "function":
            traced = function_doors(functions.get((path, short), set()), doors)
            if not traced and (path, short) in functions:
                # an int-coded call (`_DOOR(1, ...)`): the doors behind the compiled entry its module connects
                for entry in module_entries(repo, path, by_entry, module_cache):
                    traced.update(by_entry[entry])
            if traced:
                bad = sorted(f for f, sites in traced.items() if sites)
                if bad:
                    cov, detail = "BY-NAME", ",".join(bad)
                else:
                    cov, detail = "NATIVE-DOOR", ",".join(sorted(traced))
        elif kind == "class":
            cands = [k for k in classes if k[0] == path and k[1] == short] or by_name.get(short, [])
            if cands:
                methods, mark, predict_only = class_view(cands[0], classes, by_name)
                if mark and len(mark) == 2 and isinstance(mark[0], int):
                    fam = fams.get(mark[0], "?")
                    have = ops.get(fam)
                    if have is None:
                        detail = "member (%d,%d) %s not published" % (mark[0], mark[1], fam)
                    else:
                        public = [m for m in methods if not m.startswith("_") and m not in BOILER
                                  and not m.startswith("set_") and not m.endswith("_")]
                        missing = [m for m in public if m in METHOD_OP and any(o not in have for o in METHOD_OP[m])]
                        uncovered = [m for m in public if m not in METHOD_OP]
                        if predict_only:
                            missing.append("fit(predict_only)")
                        if missing or uncovered:
                            cov = "MEMBER-PARTIAL"
                            detail = "%s; missing %s; no member op %s" % (
                                fam, ",".join(sorted(missing)) or "-", ",".join(sorted(uncovered)) or "-")
                        else:
                            cov, detail = "MEMBER-FULL", fam
        out.append((name, kind, family, cov, detail))
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--names", action="store_true", help="print one row per public name")
    ap.add_argument("--tsv", help="write directories.tsv, families.tsv and names.tsv here")
    args = ap.parse_args(argv)
    repo = os.path.abspath(args.repo)
    files = mojo_files(repo)
    rows = scan(repo, files)
    dirs = directory_table(rows)
    names = surface(repo, rows)

    total = [sum(v[i] for _, v in dirs) for i in range(4)]
    print("# Python out of the core: %d Mojo files, %d name Python (%d of %d code lines)"
          % (total[0], total[1], total[2], total[3]))
    print("\n## per directory\ndirectory\tfiles\tfiles_naming_python\tpython_file_code_lines\tcode_lines")
    for d, v in dirs:
        if v[1]:
            print("%s\t%d\t%d\t%d\t%d" % (d, v[0], v[1], v[2], v[3]))
    clean = [d for d, v in dirs if not v[1]]
    print("Python-free directories: %d (%s)" % (len(clean), ", ".join(clean[:12]) + (" ..." if len(clean) > 12 else "")))

    fam = collections.defaultdict(collections.Counter)
    for _, kind, family, cov, _ in names:
        fam[family][cov] += 1
    covs = ["MEMBER-FULL", "MEMBER-PARTIAL", "ENTRY", "NATIVE-DOOR", "BY-NAME", "NONE", "n/a"]
    print("\n## per public family\nfamily\t" + "\t".join(covs) + "\ttotal")
    for f in sorted(fam, key=lambda k: -fam[k]["NONE"]):
        print("%s\t%s\t%d" % (f, "\t".join(str(fam[f][c]) for c in covs), sum(fam[f].values())))
    kinds = collections.Counter((k, c) for _, k, _, c, _ in names)
    print("\n## per kind\n" + "\n".join("%s\t%s\t%d" % (k, c, n) for (k, c), n in sorted(kinds.items())))

    entries = entry_functions(repo)
    listed = {n.split(".")[-1] for n, _, _, _, _ in names}
    by_file = collections.defaultdict(list)
    for fn, path in sorted(entries.items()):
        by_file[path].append(fn)
    print("\n## function-form entries (core/*_entry.mojo operation lists)\nentry\toperations\tin_endpoint_map\tnames")
    for path, fns in sorted(by_file.items()):
        print("%s\t%d\t%d\t%s" % (path, len(fns), sum(1 for f in fns if f in listed), ",".join(fns)))
    print("(in_endpoint_map 0 for the metrics entries: tools/oracle/endpoint_map.tsv lists `mojolearn.metrics` as a "
          "module, not its functions; their conversion is counted here, by entry)")

    sites = [(path, line) for path, _, _, _, _, _, byname, _ in rows for line in byname]
    files = sorted({p for p, _ in sites})
    print("\n## by-name crossings (a compiled export called by name with boxed Python values in a door)\n"
          "sites\t%d\nfiles\t%d" % (len(sites), len(files)))
    for path, line in sorted(sites):
        print("%s:%d" % (path, line))

    if args.names:
        print("\n## per public name\nname\tkind\tfamily\tcoverage\tdetail")
        for r in names:
            print("\t".join(r))
    if args.tsv:
        os.makedirs(args.tsv, exist_ok=True)
        with open(os.path.join(args.tsv, "directories.tsv"), "w") as f:
            f.write("directory\tfiles\tfiles_naming_python\tpython_file_code_lines\tcode_lines\n")
            for d, v in dirs:
                f.write("%s\t%d\t%d\t%d\t%d\n" % (d, v[0], v[1], v[2], v[3]))
        with open(os.path.join(args.tsv, "families.tsv"), "w") as f:
            f.write("family\t" + "\t".join(covs) + "\n")
            for k in sorted(fam):
                f.write("%s\t%s\n" % (k, "\t".join(str(fam[k][c]) for c in covs)))
        with open(os.path.join(args.tsv, "names.tsv"), "w") as f:
            f.write("name\tkind\tfamily\tcoverage\tdetail\n")
            for r in names:
                f.write("\t".join(x.replace("\t", " ") for x in r) + "\n")
        with open(os.path.join(args.tsv, "files.tsv"), "w") as f:
            f.write("file\tnames_python\tcode_lines\n")
            for path, py, code, *_ in rows:
                f.write("%s\t%d\t%d\n" % (path, int(py), code))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
