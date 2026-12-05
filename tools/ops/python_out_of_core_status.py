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
                 a method with no member operation counts only when the
                 door branch dispatching it passes the adapter test
                 (`_adapter_verdict`: a refusal, a member call, or a
                 stateless Python-free call with no side record; detail
                 "adapter <method>(how)");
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
  NONE           work owed: a function or class none of the above traces, one
                 whose traced door holds a BY-NAME crossing (detail "BY-NAME"),
                 or one carrying a `# py-out-owed: <door>:<line> <reason>`
                 marker (detail "OWED"; the inventory lane's class C reasons a
                 pattern cannot show: a door composing public doors through
                 Python objects, looping over data or computing on values);
                 n/a for a module.
  Classes are traced as functions are (lane typed-core-L8 wave 5b): the
  candidate names of their own and same-module base classes' native calls.
  Kinds that are no runtime object of the core: EXCEPTION (a class deriving
  from a builtin exception), HOLDER (a class with no public method: a config,
  result, state or specification holder), DATA (a constant or a literal
  alias), ALIAS (another name, a module, or a lazy name of a module
  `__getattr__`), MODULE, PACKAGE-STATE (a public function with no argument
  and no native call), VERIFY (verification tooling, `_verify*` modules).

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
#: filled by `python_classes`: {(file, class, method): candidate native-call names of that method's body} (lane L3e,
#: wave 6: a member class's method that is not a member operation is read through its own door; `_adapter_verdict`)
METHOD_CANDS = {}
METHOD_OP = {
    "fit": ["FIT"], "predict": ["PREDICT"], "predict_proba": ["PREDICT_PROBA"],
    "predict_log_proba": ["PREDICT_PROBA"], "decision_function": ["DECISION"], "score": ["SCORE"],
    "transform": ["TRANSFORM"], "inverse_transform": ["INVERSE_TRANSFORM"], "partial_fit": ["PARTIAL_FIT"],
    "score_samples": ["SCORE_SAMPLES"], "fit_transform": ["FIT", "TRANSFORM"], "fit_predict": ["FIT", "PREDICT"],
    "save": ["EXPORT"], "load": ["IMPORT"],
    # Methods a member answers with an existing operation and a family-local flag or block (audit lane A5c, wave 6;
    # core/xdecomp_member.mojo): FactorAnalysis / MinCovDet / EllipticEnvelope get_covariance, get_precision =
    # TRANSFORM with MEMBER_DERIVED; mahalanobis = SCORE_SAMPLES with XDECOMP_MCD_MAHALANOBIS;
    # LatentDirichletAllocation perplexity = SCORE with XDECOMP_LDA_PERPLEXITY; Isomap reconstruction_error =
    # TRANSFORM with XDECOMP_ISO_RECON (providers/python/member_xdecomp_boundary_door.mojo fa_public_query,
    # mcd_public_query, lda_public_query, iso_public_reconstruction_error).
    "get_covariance": ["TRANSFORM"], "get_precision": ["TRANSFORM"], "mahalanobis": ["SCORE_SAMPLES"],
    "perplexity": ["SCORE"], "reconstruction_error": ["TRANSFORM"],
    # a forecaster's `forecast` (ARIMA's steps ahead of its fitted series; Theta's and ETS's fit of a new series, then
    # its steps ahead) is THE FORECAST FORM of core/member_abi.mojo: a FORECAST-capable member's FIT and PREDICT
    # (lane L10, wave 6; read from the member's capability word, `CAN_FORECAST_RE`)
    "forecast": ["FORECAST", "FIT", "PREDICT"],
}
BOILER = {"get_params", "set_params", "get_metadata_routing", "set_output", "get_feature_names_out",
          "fit_predict_proba", "check", "vendor_used", "numeric_mode_used"}
OP_RE = re.compile(r"operation\s*==\s*MEMBER_OP_(\w+)")
FAMILY_QUERY_RE = re.compile(r"&\s*MEMBER_FAMILY_QUERY\b")
#: a member whose capability word carries MEMBER_CAN_FORECAST (`| MEMBER_CAN_FORECAST` in its capabilities)
CAN_FORECAST_RE = re.compile(r"\|\s*MEMBER_CAN_FORECAST\b")
#: a member operation called (`member_call(plan.member, MEMBER_OP_PREDICT, call)`), its definition excluded
MEMBER_CALL_RE = re.compile(r"(?<!def )\bmember_call\(")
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
    # lane typed-core-L8 wave 5b: the boxed-list call of a connected x_trees export (bindings/trees_public_inputs_door.mojo
    # `trees_call(entry, Python.list(...))`, its definition excluded) and an export fetched from the table by name and
    # called (`py_call(_entry(table, "x_..."), ...)`, bindings/trees_explainer_native_door.mojo)
    re.compile(r'(?<!def )\btrees_call\('),
    re.compile(r'py_call\(\s*_entry\(\s*\w+\s*,\s*"x_\w+"'),
)
#: An attribute of any receiver (a dotted one included) called at once: a BY-NAME crossing when the attribute is a
#: compiled entry some binding registers (bindings/randstreams_door.mojo `py_attr(image, "randstreams_run")`,
#: bindings/statespace_door.mojo `py_attr(job.image, "x_statespace_run")`); decided after the scan, against the
#: registrations (a Python method such as `copy` or `lower` is no registered entry).
ATTR_CALL_RE = re.compile(r'py_call\(\s*py_attr\(\s*[\w.\[\]]+\s*,\s*"(\w+)"\s*\)')
#: Work owed that no crossing pattern shows (the door composes public doors through Python objects, loops over data
#: or computes on values): written at the public definition as `# py-out-owed: <door file>:<line> <reason>` by the
#: inventory lane (pyout-w5-inventory.tsv, class C), checked here against the door file, and deleted by the lane
#: that converts the door.
OWED_RE = re.compile(r"#\s*py-out-owed:\s*(\S+?):(\d+)\s*(.*)")
#: Special methods that do a public operation's work (`RealSHT.__call__`, `ParameterGrid.__iter__`): a class with one
#: of them is no plain holder.
WORK_DUNDERS = {"__call__", "__iter__", "__next__", "__getitem__", "__len__"}
#: Builtin exception bases: a public class deriving from one is an exception (no runtime object of the core).
EXCEPTION_BASES = re.compile(r"^(?:Base)?Exception$|Error$|Warning$")


#: A binding's compiled entries (`module.def_py_c_function(x_astro_c, "x_astro_call")`, `m.def_function[f]("name")`),
#: the functions a file defines and the door modules it imports: the trace of an int-coded public function (one
#: `_DOOR(code, ...)` call into its module's connected entry) to the door files behind that entry.
#: (lane typed-core-L8 wave 5b: a parametric entry, `def_py_c_function(checkpoint_c[12], "checkpoint_read")` defined
#: as `def checkpoint_c[operation: Int](...)`, is read too)
REG_RE = re.compile(r'def_py_c_function\(\s*(\w+)(?:\[[^\]]*\])?\s*,\s*"(\w+)"\s*\)'
                    r'|def_function\[\s*(\w+)[^\]]*\]\(\s*"(\w+)"\s*\)')
DEF_RE = re.compile(r"^def (\w+)[\[(]", re.M)
DOOR_IMPORT_RE = re.compile(r"^from ((?:bindings|providers\.python)\.\w+) import", re.M)


def scan_file(path):
    """(path, names_python, code_lines, member families it publishes, the
    member modules it imports, the operations it dispatches, its by-name
    crossing lines, (entry registrations, defined functions, imported door
    modules, whether it is a member boundary door that runs a member
    operation)) of one Mojo file."""
    text = read(path)
    code = sum(1 for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#"))
    fams = tuple(sorted(set(SITE_RE.findall(text))))
    mods = tuple(m for m in IMPORT_RE.findall(text) if "member" in m) if fams else ()
    ops = ()
    byname = ()
    links = ((), (), (), False)
    base = os.path.basename(path)
    if path.startswith(("bindings/", "providers/")):
        regs = tuple((m.group(1) or m.group(3), m.group(2) or m.group(4)) for m in REG_RE.finditer(text))
        # a member boundary door (`member_<family>_boundary_door.mojo` and its siblings, pyout-w3.md) that calls a
        # member operation: the operations it dispatches run on the member (lane L10, wave 6)
        runs_member = base.startswith("member_") and MEMBER_CALL_RE.search(text) is not None
        links = (regs, tuple(DEF_RE.findall(text)), tuple(sorted(set(DOOR_IMPORT_RE.findall(text)))), runs_member)
    if path.startswith(("bindings/", "providers/")) and not base.startswith(OPN_TABLE_FILES):
        found = set(OP_EQ_RE.findall(text))
        if not base.endswith("_keys_unpack.mojo"):
            found |= {name.lower() for name in OPN_RE.findall(text)}
        ops = tuple(sorted(found))
        lines = []
        for rx in BYNAME_RES:
            for m in rx.finditer(text):
                lines.append(text.count("\n", 0, m.start()) + 1)
        # (line, attribute) of each attribute call; registration decides after the scan (`resolve_attr_calls`)
        for m in ATTR_CALL_RE.finditer(text):
            lines.append((text.count("\n", 0, m.start()) + 1, m.group(1)))
        byname = tuple(lines)
    return path, bool(PY_RE.search(text)), code, fams, mods, ops, byname, links


def resolve_attr_calls(rows):
    """The scan rows with each file's by-name lines final: the pattern lines, plus the attribute calls whose attribute
    is a compiled entry registered by exactly one function (a read-back registered by many, `numeric_mode` or
    `vendor`, is not a crossing)."""
    fns = collections.defaultdict(set)
    for _, _, _, _, _, _, _, (regs, _, _, _) in rows:
        for fn, name in regs:
            fns[name].add(fn)
    out = []
    for path, py, code, fams, mods, ops, byname, links in rows:
        lines = set()
        for item in byname:
            if isinstance(item, tuple):
                line, name = item
                if len(fns.get(name, ())) == 1 and not name.endswith(("_vendor", "_numeric_mode")):
                    lines.add(line)
            else:
                lines.add(item)
        out.append((path, py, code, fams, mods, ops, tuple(sorted(lines)), links))
    return out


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
            text = read(os.path.join(repo, mf))
            found |= set(OP_RE.findall(text))
            # a member that dispatches its own named queries (core/member_abi.mojo MEMBER_FAMILY_QUERY: PREDICT
            # with call.block naming the query) serves the public methods the ABI has no operation for
            # (predict_joint_log_proba, sample_y, log_marginal_likelihood(theta), latent_mean_and_variance)
            if FAMILY_QUERY_RE.search(text):
                found.add("FAMILY_QUERY")
            if CAN_FORECAST_RE.search(text):
                found.add("FORECAST")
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


def _member_ops(node):
    """The candidate names of a definition's native calls, in the door-call idiom only: the called attribute of a
    native module or runtime (`RUNTIME.neural_block_forward(...)`, `_NATIVE.model_plan_for(...)`: a registered entry
    when a binding registers it) and the operation word among a call's first two arguments (a string,
    `_NATIVE(self, "family_msel_split", ...)`, or an attribute, `_TREES(self, _OP.trees_import_predict, ...)`).
    `self.<name>` is never one; parameter defaults and other strings are not read. The door tables and the
    registrations decide which candidates are operations or entries."""
    found = set()
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        f = sub.func
        if isinstance(f, ast.Attribute) and OP_NAME_RE.match(f.attr) and not (
                isinstance(f.value, ast.Name) and f.value.id == "self"):
            found.add(f.attr)
        for a in sub.args[:2]:
            if isinstance(a, ast.Constant) and isinstance(a.value, str) and OP_NAME_RE.match(a.value):
                found.add(a.value)
            elif isinstance(a, ast.Attribute) and OP_NAME_RE.match(a.attr) and not (
                    isinstance(a.value, ast.Name) and a.value.id == "self"):
                found.add(a.attr)
    return found


def _owed(lines, node):
    """The `# py-out-owed:` markers inside a definition's source lines: ((door file, line, reason), ...)."""
    out = []
    for text in lines[node.lineno - 1:getattr(node, "end_lineno", node.lineno)]:
        m = OWED_RE.search(text)
        if m:
            out.append((m.group(1), int(m.group(2)), m.group(3).strip()))
    return tuple(out)


def python_classes(repo, functions=None, infos=None, method_ops=None):
    """{(file, class): (methods, mark, predict_only, bases)} of python/mojolearn; with `functions` (a dict) also
    {(file, function): candidate operation names} of its module-level functions, from the same parse; with `infos`
    (a dict) also {(file, name): (candidate names, owed markers, called module functions, parameter count)} of each
    class and module-level function (lane typed-core-L8 wave 5b: classes are traced as functions are); with
    `method_ops` (a dict) also {(file, class, method): the operation names its body hands the native call}."""
    classes, by_name = {}, collections.defaultdict(list)
    pkg = os.path.join(repo, "python/mojolearn")
    for root, _, fs in os.walk(pkg):
        for f in fs:
            if not f.endswith(".py"):
                continue
            path = os.path.relpath(os.path.join(root, f), repo)
            source = read(os.path.join(repo, path))
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            lines = source.splitlines()
            if functions is not None:
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        functions[(path, node.name)] = _function_ops(node)
            if infos is not None:
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        called = {c.func.id for c in ast.walk(node)
                                  if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
                        nargs = len(node.args.args) + len(node.args.kwonlyargs) + len(node.args.posonlyargs) + (
                            1 if node.args.vararg else 0) + (1 if node.args.kwarg else 0)
                        # package modules the function imports in its body (`from .ops import _SESSION_CALL`)
                        rel = {os.path.join(os.path.dirname(path), i.module.replace(".", "/") + ".py")
                               for i in ast.walk(node) if isinstance(i, ast.ImportFrom) and i.level == 1 and i.module}
                        infos[(path, node.name)] = (_member_ops(node), _owed(lines, node), called, nargs, rel)
                    elif isinstance(node, ast.ClassDef):
                        infos[(path, node.name)] = (_member_ops(node), _owed(lines, node), set(), -1, set())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                methods, mark, predict_only = set(), None, False
                bases = [getattr(b, "id", getattr(b, "attr", "")) for b in node.bases]
                for st in node.body:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        decos = {getattr(d, "id", getattr(d, "attr", "")) for d in st.decorator_list}
                        # a body that only raises AttributeError is no method (the `available_if` form of a
                        # method the class does not have: _prep_classify.py `_Classifier.fit_transform`)
                        body = [b for b in st.body if not (isinstance(b, ast.Expr) and isinstance(
                            getattr(b, "value", None), ast.Constant) and isinstance(b.value.value, str))]
                        absent = len(body) == 1 and isinstance(body[0], ast.Raise) and isinstance(
                            body[0].exc, ast.Call) and getattr(body[0].exc.func, "id", "") == "AttributeError"
                        if not decos & {"property", "cached_property", "setter"} and not absent:
                            methods.add(st.name)
                            # per method (wave 6 lane L3e): its own native-call candidates
                            METHOD_CANDS[(path, node.name, st.name)] = _member_ops(st)
                            if method_ops is not None:
                                # the operation names its body hands the native call (lane L10, wave 6)
                                method_ops[(path, node.name, st.name)] = _function_ops(st)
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


def _method_owner(key, method, classes, by_name, seen=None):
    """The (file, class, method) that defines `method` for class `key`: the class itself, else its bases in the
    order `class_view` walks them (same-module base first). None when no parsed class defines it."""
    seen = seen if seen is not None else set()
    if key in seen or key not in classes:
        return None
    seen.add(key)
    if (key[0], key[1], method) in METHOD_CANDS:
        return (key[0], key[1], method)
    for b in classes[key][3]:
        cands = by_name.get(b, [])
        if not cands:
            continue
        same = [c for c in cands if c[0] == key[0]]
        found = _method_owner((same or cands)[0], method, classes, by_name, seen)
        if found is not None:
            return found
    return None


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
    fns = collections.defaultdict(list)
    for path, _, _, _, _, _, _, (r, defs, imps, _) in rows_scanned:
        imports[path] = [m.replace(".", "/") + ".mojo" for m in imps]
        for d in defs:
            defined.setdefault(d, path)
        for fn, name in r:
            if fn not in fns[name]:
                fns[name].append(fn)  # in scan order: the first is the root, as before
    for name in fns:
        # a family's one public entry is `<family>_call` (x_astro_call, x_bayes_call, ...); any other entry only when
        # one function registers it (lane typed-core-L8 wave 5b: `ops_import_model`, `neural_block_forward`):
        # read-backs and exports shared by name across many bindings (numeric_mode, vendor) would link a module to
        # all of them
        if name.endswith("_call") or len(fns[name]) == 1:
            regs.setdefault(name, fns[name][0])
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
            elif p == path and isinstance(sub, ast.ImportFrom) and sub.level == 1 and not sub.module:
                # `from . import _stats_door`: a private sibling imported as a module (lane typed-core-L8 wave 5b)
                for alias in sub.names:
                    if alias.name.startswith("_"):
                        sibling = os.path.join(os.path.dirname(p), alias.name + ".py")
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


def _trace(repo, path, cand, doors, by_entry, module_cache, use_module):
    """{door file: by-name lines} behind a public definition: the doors dispatching its candidate operation names,
    the doors behind the registered entries it names; when neither traces, the doors behind the compiled entry its
    module (or a private sibling) connects (an int-coded call such as `_DOOR(26, ...)` or `_CALL(KM_FIT, ...)`)."""
    traced = function_doors(cand, doors)
    for c in cand:
        if c in by_entry:
            traced.update(by_entry[c])
    if not traced and use_module:
        for entry in module_entries(repo, path, by_entry, module_cache):
            traced.update(by_entry[entry])
    return traced


def _verdict(traced):
    """NATIVE-DOOR, or NONE when a traced door file holds a by-name crossing (work owed, listed with its files)."""
    bad = sorted(f for f, sites in traced.items() if sites)
    if bad:
        return "NONE", "BY-NAME " + ",".join(bad)
    return "NATIVE-DOOR", ",".join(sorted(traced))


#: The adapter test of a member class's method that is no member operation (audit lane A3e, wave 6), read from the
#: Mojo source of the door branch that dispatches the method's operation. Lane L3e's first form counted such a
#: method converted whenever its door traced NATIVE-DOOR; that also counted doors that keep fitted state in
#: Python-side records and query it there (NearestNeighbors.kneighbors / radius_neighbors) and doors that compute
#: on a fitted Python list (the selectors' get_support). The branch now passes only when it is
#:   a refusal: its whole body is one `raise`; or
#:   the member: it reaches `member_call(` within MEMBER_DEPTH calls (the member does the work); or
#:   a stateless adapter: the branch, or a function it calls, calls a function of a Python-free module (one that
#:   names no Python, the core's typed work), and neither the dispatching function's preamble nor the branch, nor
#:   a function they reach within two calls, touches a side record (RECORD_CALL_RE: fitted state or admission
#:   stamps held between calls in a file that names Python).
#: A dispatching branch is an `if` / `elif` testing the operation with `==` whose own statements return or raise;
#: one that calls nothing (`return "hidden_sequence"`, a method-name table) or only admits an argument and falls
#: through is none. A method counts only when every dispatching branch passes. A method with no such branch
#: (dispatched by a range test or through a registered entry only) does not count: the test reads branches,
#: never a whole owner. A classmethod constructor (`from_file`) is read like any method.
#: Limits. Toward NOT counting: a publication of stored state with no native call (CNNClassifier.weights,
#: GaussianProcessClassifier.log_marginal_likelihood's stored scalar) and a range-dispatched pack (the recurrent
#: models' state_dict / load_state_dict) do not count, though they are adapters. Toward counting: a stateless
#: adapter's own loops are not read, and a side record kept in a Python dict on the model (NearestNeighbors'
#: `_resident_holder`) is not seen by RECORD_CALL_RE; those neighbor queries fail on their other branches today.
MEMBER_DEPTH = 4
CALL_RE = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*(?:\[[^\]\n]*\])?\s*\(")
RECORD_CALL_RE = re.compile(
    r"(?<![\w.])(?:\w+_)?(?:prepared|records?|side)_(?:get|put|key_add|drop|stamped_get|stamped_put)\s*\(")
MOJO_KEYWORDS = {"if", "elif", "else", "for", "while", "return", "and", "or", "not", "in", "def", "var", "raise",
                 "with", "try", "except", "is", "del", "pass", "comptime", "ref", "mut", "owned", "out"}
_MOJO = {}


def _mojo(repo, path):
    """(lines, names Python, {def name: (first, end) line indexes}, {imported name: (module file, its name)}) of one
    Mojo file, read once."""
    if path in _MOJO:
        return _MOJO[path]
    text = read(os.path.join(repo, path))
    lines = text.splitlines()
    defs = {}
    starts = [i for i, l in enumerate(lines) if l.startswith("def ")]
    for i in starts:
        m = re.match(r"def (\w+)\s*[\[(]", lines[i])
        if not m:
            continue
        end = len(lines)
        for j in range(i + 1, len(lines)):  # glue: to the next top-level code line
            l = lines[j]
            if l and l[0] not in " \t#)":
                end = j
                break
        defs.setdefault(m.group(1), (i, end))
    imports = {}
    for m in re.finditer(r"^from ([\w.]+) import (\([^)]*\)|[^\n]*)", text, re.M):
        mod = m.group(1)
        if mod.startswith("std.") or mod == "std":
            continue
        base = mod.replace(".", "/")
        target = base + ".mojo" if os.path.exists(os.path.join(repo, base + ".mojo")) else base + "/__init__.mojo"
        body = "\n".join(l.split("#")[0] for l in m.group(2).strip("()").splitlines())
        for part in body.split(","):
            words = part.split()
            if not words:
                continue
            imports[words[-1]] = (target, words[0])
    _MOJO[path] = (lines, bool(PY_RE.search(text)), defs, imports)
    return _MOJO[path]


def _code(line):
    return line.split("#")[0].rstrip()


def _indent(line):
    return len(line) - len(line.lstrip())


def _calls(text):
    return {c for c in CALL_RE.findall(text) if c not in MOJO_KEYWORDS}


def _resolve(repo, path, name):
    """("def", file, name) for a function defined in `path` or imported into it from a file that names Python;
    ("core", file, name) for a name imported from a Python-free module; None otherwise (builtins, std, methods)."""
    lines, _, defs, imports = _mojo(repo, path)
    if name in defs:
        return ("def", path, name)
    if name not in imports:
        return None
    target, orig = imports[name]
    if not os.path.exists(os.path.join(repo, target)):
        return None
    _, python, defs2, _ = _mojo(repo, target)
    if not python:
        return ("core", target, orig)
    if orig in defs2:
        return ("def", target, orig)
    return None


def _body(repo, path, name):
    lines, _, defs, _ = _mojo(repo, path)
    s, e = defs[name]
    return "\n".join(_code(l) for l in lines[s:e])


def _follow(repo, path, text, depth):
    """The bodies reached from `text` (in `path`) within `depth` calls: [(file, name, body)], and whether a call of a
    Python-free module was among them (at any of those depths)."""
    seen, out, core = set(), [], False
    frontier = [(path, text)]
    for _ in range(depth):  # glue: a fixed call depth from one door branch
        nxt = []
        for p, t in frontier:
            for c in _calls(t):
                r = _resolve(repo, p, c)
                if r is None:
                    continue
                if r[0] == "core":
                    core = True
                    continue
                if r[1:] in seen:
                    continue
                seen.add(r[1:])
                body = _body(repo, r[1], r[2])
                out.append((r[1], r[2], body))
                nxt.append((r[1], body))
        frontier = nxt
    return out, core


def _site_pattern(op):
    return re.compile(r'\b(?:operation|op|operation_name)\s*==\s*"%s"(?!\w)|==\s*[A-Z]\w*?_OPN_%s\b'
                      % (re.escape(op), re.escape(op.upper())))


def _dispatch_sites(repo, path, ops):
    """(preamble text, branch text, branch is one raise) of each `if` / `elif` branch of `path` that tests the
    operation against one of `ops` with `==`."""
    lines = _mojo(repo, path)[0]
    pats = [_site_pattern(op) for op in ops]
    out = []
    for i, line in enumerate(lines):
        code = _code(line)
        if not any(p.search(code) for p in pats):
            continue
        j = i  # the header's first line: this one, or an `if (` it continues
        while j >= 0 and not _code(lines[j]).lstrip().startswith(("if ", "if(", "elif ", "elif(")):
            if j < i and (_code(lines[j]).endswith(":") or _indent(lines[j]) >= _indent(lines[i])) or j <= i - 5:
                j = -1
                break
            j -= 1
        if j < 0:
            continue
        k = i
        while k < len(lines) and not _code(lines[k]).endswith(":") and k < i + 5:
            k += 1
        if k >= len(lines) or not _code(lines[k]).endswith(":"):
            continue
        base = _indent(lines[j])
        body = []
        for m in range(k + 1, len(lines)):  # glue: the branch's own lines
            l = lines[m]
            if not l.strip() or l.lstrip().startswith("#"):
                continue
            if _indent(l) <= base:
                break
            body.append(_code(l))
        d = j
        while d >= 0 and not lines[d].startswith("def "):
            d -= 1
        pre = []
        skip = None
        for m in range(d + 1, j):  # glue: the dispatching function's lines before the branch, other branches left out
            l = lines[m]
            if not l.strip() or l.lstrip().startswith("#"):
                continue
            ind = _indent(l)
            c = _code(l).lstrip()
            if skip is not None and (ind > skip or (ind == skip and c.startswith(("elif", "else")))):
                continue
            skip = None
            if c.startswith(("if ", "if(", "elif ")) and re.search(
                    r"\b(?:operation|op|operation_name)\s*[=!]=|_OPN_", c):
                skip = ind
                continue
            pre.append(_code(l))
        statements = [b.lstrip() for b in body if _indent(b) == (_indent(body[0]) if body else 0)]
        refusal = len(statements) == 1 and statements[0].startswith("raise ")
        # a branch that ends the operation (returns its result or refuses) dispatches it; one that only admits an
        # argument and falls through to a shared dispatch further on does not (gp_public_lifecycle_pyapi_door.mojo)
        ends = any(s.startswith(("return", "raise ")) for s in statements)
        out.append(("\n".join(pre), "\n".join(body), refusal, ends))
    return out


def _adapter_verdict(repo, files, ops):
    """(True, how) when every dispatching branch of `ops` in the door `files` is a refusal, reaches the member or
    is a stateless adapter (see MEMBER_DEPTH); (False, why) otherwise."""
    working = 0
    how = set()
    for path in sorted(files):
        for pre, body, refusal, ends in _dispatch_sites(repo, path, ops):
            if not ends or not _calls(body):
                continue
            working += 1
            if refusal:
                how.add("refusal")
                continue
            reached, _ = _follow(repo, path, body, MEMBER_DEPTH)
            if "member_call(" in body or any("member_call(" in b for _, _, b in reached):
                how.add("member")
                continue
            _, core = _follow(repo, path, body, 2)
            if not core:
                return False, "no member call, no Python-free call within two calls, %s" % path
            near, _ = _follow(repo, path, body, 2)
            near_pre, _ = _follow(repo, path, pre, 2)
            texts = [pre, body] + [b for _, _, b in near] + [b for _, _, b in near_pre]
            if any(RECORD_CALL_RE.search(t) for t in texts):
                return False, "state in a side record, %s" % path
            how.add("stateless")
    if not working:
        return False, "no == dispatching branch"
    return True, "+".join(sorted(how))


def _owed_text(repo, owed):
    """The owed markers as one detail; a marker whose door file or line does not exist is called STALE."""
    parts = []
    for door, line, reason in owed:
        text = read(os.path.join(repo, door))
        ok = text and line <= text.count("\n") + 1
        parts.append("%s%s:%d %s" % ("" if ok else "STALE ", door, line, reason))
    return "OWED " + "; ".join(parts)


def method_operations(key, method, classes, by_name, method_ops, seen=None):
    """(operation names, defining file) of `method` as the class `key` resolves it (its own definition, else its
    bases', same-module first, as `class_view`); None when no class defines it."""
    seen = seen if seen is not None else set()
    if key in seen or key not in classes:
        return None
    seen.add(key)
    if (key[0], key[1], method) in method_ops:
        return method_ops[(key[0], key[1], method)], key[0]
    for b in classes[key][3]:
        cands = by_name.get(b, [])
        if cands:
            same = [c for c in cands if c[0] == key[0]]
            found = method_operations((same or cands)[0], method, classes, by_name, method_ops, seen)
            if found is not None:
                return found
    return None


def served_by_member(key, method, classes, by_name, method_ops, module_mapped, member_door_ops):
    """A public method with no ABI operation of its name that the member serves anyway (lane L10, wave 6), read from
    the source: every operation name its body hands the native call is (a) one a mapped method of a class in the same
    module issues (`step` issues `predict` / `predict_proba`'s own operation), or (b) dispatched by a member boundary
    door that runs member operations (`hidden_sequence`: providers/python/member_rnn_boundary_door.mojo)."""
    found = method_operations(key, method, classes, by_name, method_ops)
    if found is None or not found[0]:
        return False
    names, path = found
    return all(o in module_mapped.get(path, ()) or o in member_door_ops for o in names)


def class_bases(key, classes, by_name, seen=None):
    """Every base name of a class, through the package's own classes (builtin bases kept by name)."""
    seen = seen if seen is not None else set()
    if key in seen or key not in classes:
        return set()
    seen.add(key)
    out = set()
    for b in classes[key][3]:
        out.add(b)
        cands = by_name.get(b, [])
        if cands:
            same = [c for c in cands if c[0] == key[0]]
            out |= class_bases((same or cands)[0], classes, by_name, seen)
    return out


def class_info(key, classes, by_name, infos, seen=None):
    """(candidate names, owed markers) of a class and its bases defined in the same module (the family's own base
    classes; a shared mixin of another module, `ParamsMixin`, would link every class to its doors)."""
    seen = seen if seen is not None else set()
    if key in seen or key not in classes:
        return set(), ()
    seen.add(key)
    info = infos.get(key, (set(), ()))
    cand, owed = set(info[0]), tuple(info[1])
    for b in classes[key][3]:
        same = [c for c in by_name.get(b, []) if c[0] == key[0]]
        if same:
            c2, o2 = class_info(same[0], classes, by_name, infos, seen)
            cand |= c2
            owed += o2
    return cand, owed


def _data_kind(repo, kind, name, path, at, trees):
    """The coverage of a constant, an alias or a name the endpoint map could not resolve: DATA (a literal value),
    ALIAS (another name, a module or a lazy name answered by a module `__getattr__`), MODULE, or NONE."""
    if kind == "constant":
        return "DATA", "a constant"
    if kind == "alias":
        line = int(at.partition(":")[2] or 0)
        if path not in trees:
            try:
                trees[path] = ast.parse(read(os.path.join(repo, path)))
            except (SyntaxError, ValueError):
                trees[path] = None
        tree = trees[path]
        for node in (tree.body if tree is not None else ()):
            if isinstance(node, ast.Assign) and node.lineno == line:
                literal = (ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.Set, ast.JoinedStr)
                if isinstance(node.value, literal):
                    return "DATA", "a literal value"
                return "ALIAS", "of " + ast.unparse(node.value)
        return "ALIAS", "-"
    parts = name.split(".")
    pkg = os.path.join(repo, "python/mojolearn")
    if len(parts) == 1 and (os.path.exists(os.path.join(pkg, parts[0] + ".py"))
                            or os.path.isdir(os.path.join(pkg, parts[0]))):
        return "MODULE", "a submodule"
    module = os.path.join(pkg, (parts[0] + ".py") if len(parts) > 1 else "__init__.py")
    text = read(module)
    if "def __getattr__" in text and ('"%s"' % parts[-1] in text or "'%s'" % parts[-1] in text):
        return "ALIAS", "a lazy name of %s's module __getattr__" % os.path.relpath(module, repo)
    return "NONE", "-"


def surface(repo, rows_scanned):
    rows = [l.rstrip("\n").split("\t") for l in read(os.path.join(repo, "tools/oracle/endpoint_map.tsv")).splitlines()
            if l and not l.startswith("#")]
    if rows and rows[0][0] == "name":
        rows = rows[1:]
    fams = member_families(repo)
    ops = published_ops(repo, rows_scanned)
    entries = entry_functions(repo)
    functions = {}
    infos = {}
    method_ops = {}
    classes, by_name = python_classes(repo, functions, infos, method_ops)
    doors = door_operations(rows_scanned)
    # (lane L10, wave 6) the operations of a module's ABI-named methods, and those a member boundary door dispatches
    module_mapped = collections.defaultdict(set)
    for (p, _, m), names in method_ops.items():
        if m in METHOD_OP:
            module_mapped[p] |= names
    member_doors = {path for path, *_, links in rows_scanned if links[3]}
    member_door_ops = {op for op, files in doors.items() if any(f in member_doors for f in files)}
    by_entry = entry_doors(rows_scanned)
    module_cache = {}
    trees = {}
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
            cand = set(functions.get((path, short), set()))
            info = infos.get((path, short))
            rel = set()
            if info is not None:
                # the module functions it calls by name, one level (`gradcheck` -> `_gradcheck_call`), and the
                # registered entries it names (an attribute call of the native module: `_NATIVE.model_plan_for`)
                rel |= info[4]
                for g in info[2]:
                    cand |= functions.get((path, g), set())
                    rel |= infos.get((path, g), (None, None, None, None, set()))[4]
                cand |= {c for c in info[0] if c in by_entry}
            if info is not None and info[1]:
                cov, detail = "NONE", _owed_text(repo, info[1])
            elif os.path.basename(path).startswith("_verify"):
                cov, detail = "VERIFY", "verification tooling (AGENTS.md: the verify command is protected)"
            elif info is not None and info[3] == 0 and not cand:
                cov, detail = "PACKAGE-STATE", "no argument and no native call: the Python package's own state"
            else:
                traced = _trace(repo, path, cand, doors, by_entry, module_cache, (path, short) in functions)
                if not traced:
                    # its native call is a name imported from a package module in its body (`_gradcheck_call`:
                    # `from .ops import _SESSION_CALL`): the entries that module connects
                    for m in sorted(rel):
                        for entry in module_entries(repo, m, by_entry, module_cache):
                            traced.update(by_entry[entry])
                if traced:
                    cov, detail = _verdict(traced)
        elif kind in ("constant", "alias", "unresolved"):
            cov, detail = _data_kind(repo, kind, name, path, at, trees)
        elif kind == "class":
            cands = [k for k in classes if k[0] == path and k[1] == short] or by_name.get(short, [])
            if cands:
                methods, mark, predict_only = class_view(cands[0], classes, by_name)
                if not (mark and len(mark) == 2 and isinstance(mark[0], int)):
                    cand, owed = class_info(cands[0], classes, by_name, infos)
                    public = [m for m in methods if (not m.startswith("_") and m not in BOILER) or m in WORK_DUNDERS]
                    if any(EXCEPTION_BASES.search(b) for b in class_bases(cands[0], classes, by_name)):
                        cov, detail = "EXCEPTION", "an exception class"
                    elif owed:
                        cov, detail = "NONE", _owed_text(repo, owed)
                    elif not public:
                        cov, detail = "HOLDER", "no public method: a config, result, state or specification holder"
                    else:
                        traced = _trace(repo, cands[0][0], cand | {c for c in cand if c in by_entry}, doors,
                                        by_entry, module_cache, True)
                        if traced:
                            cov, detail = _verdict(traced)
                if mark and len(mark) == 2 and isinstance(mark[0], int):
                    fam = fams.get(mark[0], "?")
                    have = ops.get(fam)
                    if have is None:
                        detail = "member (%d,%d) %s not published" % (mark[0], mark[1], fam)
                    else:
                        public = [m for m in methods if not m.startswith("_") and m not in BOILER
                                  and not m.startswith("set_") and not m.endswith("_")]
                        missing = [m for m in public if m in METHOD_OP and any(o not in have for o in METHOD_OP[m])]
                        # A method that is no member operation (a classmethod constructor such as `from_file`
                        # included) counts as converted when its own door traces with no by-name crossing (lane
                        # L3e, wave 6) AND every branch dispatching it passes the adapter test (`_adapter_verdict`:
                        # a refusal, the member's call, or a stateless call into Python-free code with no side
                        # record; audit lane A3e, wave 6). The family-query mark of the publish site no longer
                        # answers every such method of the family at once: a method the member answers by its
                        # query reaches `member_call` like any other.
                        uncovered = []
                        native = []
                        for m in public:
                            if m in METHOD_OP:
                                continue
                            if served_by_member(cands[0], m, classes, by_name, method_ops, module_mapped,
                                                member_door_ops):
                                continue
                            owner = _method_owner(cands[0], m, classes, by_name)
                            if owner is None:
                                uncovered.append(m)
                                continue
                            mc = METHOD_CANDS.get(owner, set())
                            traced = _trace(repo, owner[0], mc, doors, by_entry, module_cache, False)
                            if traced and _verdict(traced)[0] == "NATIVE-DOOR":
                                ok, how = _adapter_verdict(repo, traced, {c for c in mc if c in doors})
                                (native if ok else uncovered).append("%s(%s)" % (m, how))
                            else:
                                uncovered.append(m)
                        # A predict-only member (a saved model's class) misses a fit only when the class has one.
                        if predict_only and "fit" in methods:
                            missing.append("fit(predict_only)")
                        if missing or uncovered:
                            cov = "MEMBER-PARTIAL"
                            detail = "%s; missing %s; no member op %s" % (
                                fam, ",".join(sorted(missing)) or "-", ",".join(sorted(uncovered)) or "-")
                        else:
                            cov, detail = "MEMBER-FULL", fam
                        # every method this rule counted, with how its branch passed, on FULL and PARTIAL rows
                        # alike, so a reader can open each one's door (audit lane A3e, wave 6)
                        if native:
                            detail += "; adapter " + ",".join(sorted(native))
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
    rows = resolve_attr_calls(scan(repo, files))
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
    covs = ["MEMBER-FULL", "MEMBER-PARTIAL", "ENTRY", "NATIVE-DOOR", "NONE", "EXCEPTION", "HOLDER", "DATA", "ALIAS",
            "MODULE", "PACKAGE-STATE", "VERIFY", "n/a"]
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
