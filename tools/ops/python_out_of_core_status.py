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
                 EVERY public method (a published member operation too)
                 counts only when the door branch dispatching it passes THE
                 DOOR TEST (`method_door`, lane TOOL on audit lane A3e's
                 adapter test: a refusal, a member call, a stateless
                 Python-free call, or PACK of published attributes, and no
                 record of the model's fitted state outside the member;
                 detail "adapter <method>(how)" for a method with no member
                 operation, "door owes <method>(why)" when it fails); a
                 method whose door the source does not show makes the row
                 UNTRACED (never counted); a `score` with no member SCORE
                 counts when every door site that runs it is member PREDICT
                 then one typed metric-entry call (`score_by_door`, audit
                 lane ASC; detail "adapter score(member PREDICT + typed
                 metric entry <door site>)");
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

  UNTRACED       a member class with a public method whose door the source
                 does not show (no dispatching branch, no traced door) and
                 nothing owed; a function or class nothing traces.

  python3 -I tools/ops/python_out_of_core_status.py [--repo DIR] [--names] [--methods] [--tsv DIR]
                 [--write-expected | --check]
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
#: filled by `python_classes`: {(file, class): the kind string its module maps it to} (lane TOOL, THE KIND FILTER)
CLASS_KIND = {}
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
OP_EQ_RE = re.compile(r'\b(?:operation|op|operation_name)\s*==\s*"([a-z][a-z0-9_]*)"'
                      # (lane TOOL2) an entry that names its operation `name` (bindings/classical_trees_door.mojo
                      # `if name == "host_tree_predict" or ...`), read only for the operations a family's own
                      # entries name (`host_`, `trees_`, `family_` words): `name == "classes_"` is no operation
                      r'|\bname\s*==\s*"((?:host|trees|family)_[a-z0-9_]*)"')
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


#: (lane TOOL3) a function called with the operation alone (`gmm_public_query(operation)`): a predicate or a
#: translation, read in its own (Python-free) module (THE CORE PREDICATE)
OP_ARG_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\(\s*(?:operation|op)\s*\)")
#: (lane TOOL3) a line bounding the operation by codes (THE CODE RANGE in a file that names none of the codes
#: between) or decoding it by arithmetic (`(operation - XSEQ_OPN_THETA_INITIALIZE) % 4`, THE CODE ARITHMETIC)
CODE_LINE_RE = re.compile(r"(?:>=|<=|>|<)\s*[A-Z]\w*?_OPN_\w+.*(?:>=|<=|>|<)\s*[A-Z]\w*?_OPN_\w+"
                          r"|\(\s*(?:operation|op)\s*-\s*[A-Z]\w*?_OPN_\w+\s*\)\s*(?:%|//)\s*\d+")
#: (lane TOOL3) an operation word in a string literal (THE RENAMED OPERATION: `String("family_xn_kde_score_samples")`)
OP_LITERAL_RE = re.compile(r'"((?:family|trees|host)_[a-z0-9_]+)"')


def _dispatch_facts(text):
    """(lane TOOL3) Per door file, from the parallel scan: ((imported module, name) of each function called with the
    operation alone, the code-range / code-arithmetic lines, the operation words in string literals)."""
    called = set(OP_ARG_CALL_RE.findall(text))
    imported = []
    if called:
        for m in re.finditer(r"^from ([\w.]+) import (\([^)]*\)|[^\n]*)", text, re.M):
            body = "\n".join(l.split("#")[0] for l in m.group(2).strip("()").splitlines())
            for part in body.split(","):
                words = part.split()
                if words and words[-1] in called:
                    imported.append((m.group(1), words[0]))
    lines = tuple(l.split("#")[0].strip() for l in text.splitlines() if CODE_LINE_RE.search(l.split("#")[0]))
    # THE SLICED RENAME: `var method = String(operation[byte=String("trees_public_iforest_").byte_length():])` then
    # `"trees_iforest_" + method` (bindings/iforest_public_lifecycle_pack.mojo:122, :162)
    sliced = re.findall(r'\boperation\[byte=String\(\s*"(\w+)"\s*\)\.byte_length\(\):\]', text)
    joined = re.findall(r'"(\w+_)"\s*\+\s*method\b', text)
    renames = tuple((p, q) for p in sorted(set(sliced)) for q in sorted(set(joined)))
    # THE PREFIX ROUTE: `if operation.startswith("trees_public_gbdt_adapter_"):` (bindings/trees_public_native_door.mojo)
    routes = tuple(sorted(set(re.findall(r'^\s*(?:if|elif)\s+operation\.startswith\(\s*"(\w+)"\s*\)\s*:', text,
                                         re.M))))
    return (tuple(imported), lines, tuple(sorted(set(OP_LITERAL_RE.findall(text)))), renames, routes)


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
    links = ((), (), (), False, ((), (), ()))
    base = os.path.basename(path)
    if path.startswith(("bindings/", "providers/")):
        regs = tuple((m.group(1) or m.group(3), m.group(2) or m.group(4)) for m in REG_RE.finditer(text))
        # a member boundary door (`member_<family>_boundary_door.mojo` and its siblings, pyout-w3.md) that calls a
        # member operation: the operations it dispatches run on the member (lane L10, wave 6)
        runs_member = base.startswith("member_") and MEMBER_CALL_RE.search(text) is not None
        links = (regs, tuple(DEF_RE.findall(text)), tuple(sorted(set(DOOR_IMPORT_RE.findall(text)))), runs_member,
                 _dispatch_facts(text))
    if path.startswith(("bindings/", "providers/")) and not base.startswith(OPN_TABLE_FILES):
        found = {a or b for a, b in OP_EQ_RE.findall(text)}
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
    for _, _, _, _, _, _, _, (regs, *_) in rows:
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


def _named_ops(node):
    """(lane TOOL2) THE NAMED OPERATION: a local bound to operation words (`name = "rnn_predict_proba" if self._TASK
    == 1 else "rnn_predict"`, python/mojolearn/_x_sequence_rnn.py `step`) and passed as one of a call's first two
    arguments names those words."""
    words = {}
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
            values = [sub.value.body, sub.value.orelse] if isinstance(sub.value, ast.IfExp) else [sub.value]
            found = {v.value for v in values if isinstance(v, ast.Constant) and isinstance(v.value, str)
                     and OP_NAME_RE.match(v.value)}
            if found and len(found) == len(values):
                words[sub.targets[0].id] = found
    out = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            for a in sub.args[:2]:
                if isinstance(a, ast.Name) and a.id in words:
                    out |= words[a.id]
    return out


def _owed(lines, node):
    """The `# py-out-owed:` markers inside a definition's source lines: ((door file, line, reason), ...)."""
    out = []
    for text in lines[node.lineno - 1:getattr(node, "end_lineno", node.lineno)]:
        m = OWED_RE.search(text)
        if m:
            out.append((m.group(1), int(m.group(2)), m.group(3).strip()))
    return tuple(out)


def _connected_names(repo, path, tree):
    """THE CONNECTED NAME (lane TOOL2): {module-level name: compiled entry attribute} of a module that unpacks a
    private sibling's connector at import (python/mojolearn/preprocessing.py `_STANDARD_FIT, _STANDARD_CALL,
    _STANDARD_CONTEXT = _connect_standard_scaler(StandardScaler)`, the connector imported as `from
    ._native_scaler_bridge import connect as _connect_standard_scaler`): the connector's final `return a, b, c` names
    its locals in order, and a local assigned an attribute (`entry = _binding()._module.standard_scaler_fit_native`)
    is that compiled entry. A method that calls `_STANDARD_FIT(...)` then names `standard_scaler_fit_native`."""
    imported = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            for alias in node.names:
                imported[alias.asname or alias.name] = (node.module, alias.name)
    out = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                and node.value.func.id in imported):
            continue
        module, orig = imported[node.value.func.id]
        sibling = os.path.join(os.path.dirname(path), module.replace(".", "/") + ".py")
        try:
            stree = ast.parse(read(os.path.join(repo, sibling)))
        except SyntaxError:
            continue
        for d in stree.body:
            if not (isinstance(d, ast.FunctionDef) and d.name == orig):
                continue
            attrs = {}
            for sub in ast.walk(d):
                if (isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name)
                        and isinstance(sub.value, ast.Attribute) and OP_NAME_RE.match(sub.value.attr)):
                    attrs[sub.targets[0].id] = sub.value.attr
            returns = [s for s in d.body if isinstance(s, ast.Return) and isinstance(s.value, ast.Tuple)]
            if not returns:
                continue
            values = returns[-1].value.elts
            for target, value in zip(node.targets[0].elts, values):
                if isinstance(target, ast.Name) and isinstance(value, ast.Name) and value.id in attrs:
                    out[target.id] = attrs[value.id]
    return out


def python_classes(repo, functions=None, infos=None, method_ops=None):
    """{(file, class): (methods, mark, predict_only, bases)} of python/mojolearn; with `functions` (a dict) also
    {(file, function): candidate operation names} of its module-level functions, from the same parse; with `infos`
    (a dict) also {(file, name): (candidate names, owed markers, called module functions, parameter count)} of each
    class and module-level function (lane typed-core-L8 wave 5b: classes are traced as functions are); with
    `method_ops` (a dict) also {(file, class, method): the operation names its body hands the native call}."""
    classes, by_name = {}, collections.defaultdict(list)
    pkg = os.path.join(repo, "python/mojolearn")
    # (the walk's order, as before: a class name two modules define resolves to the first, `by_name`)
    paths = [os.path.relpath(os.path.join(root, f), repo)
             for root, _, fs in os.walk(pkg) for f in fs if f.endswith(".py")]
    # (lane TOOL3, speed) one unit per module, across the host's cores (worker count from os.cpu_count()); the
    # parse was the run's serial bulk (ast walks per method)
    workers = max(1, os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_parse_module, [repo] * len(paths), paths,
                              chunksize=max(1, len(paths) // (workers * 4))))
    consts, parsed = {}, []
    for got in parts:
        if got is None:
            continue
        for k, v in got["classes"]:
            classes[k] = v
            by_name[k[1]].append(k)
        CLASS_KIND.update((k, v) for k, v in got["kind"] if k not in CLASS_KIND)
        METHOD_CANDS.update(got["cands"])
        REFUSAL_METHODS.update(got["refusals"])
        CLASSMETHODS.update(got["classmethods"])
        BASE_FROM.update(got["base_from"])
        consts.update(got["consts"])
        if functions is not None:
            functions.update(got["functions"])
        if infos is not None:
            infos.update(got["infos"])
        if method_ops is not None:
            method_ops.update(got["method_ops"])
        if got["registers"]:
            parsed.append((got["path"], ast.parse(read(os.path.join(repo, got["path"])))))
    collect_formats(repo, parsed, consts)
    return classes, by_name


def _parse_module(repo, path):
    """One module's share of `python_classes` (lane TOOL3: run in a worker): its classes, kinds, method
    candidates, refusals, classmethods, import sources, module string constants (THE SAVED FORMATS' first pass),
    functions, infos and method operations; `registers`: whether it may register formats (read again in the main
    process by `collect_formats`)."""
    out = {"path": path, "classes": [], "kind": [], "cands": {}, "refusals": set(), "classmethods": set(),
           "base_from": {}, "consts": {}, "functions": {}, "infos": {}, "method_ops": {}, "registers": False}
    source = read(os.path.join(repo, path))
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    out["registers"] = "register" in source or "formats" in source
    out["consts"] = _module_consts(path, tree)
    saved = (dict(CLASS_KIND), dict(METHOD_CANDS), set(REFUSAL_METHODS), set(CLASSMETHODS), dict(BASE_FROM))
    for g in (CLASS_KIND, METHOD_CANDS, REFUSAL_METHODS, CLASSMETHODS, BASE_FROM):
        g.clear()
    classes, by_name = {}, collections.defaultdict(list)
    functions, infos, method_ops = out["functions"], out["infos"], out["method_ops"]
    try:
        if True:  # the former per-module loop body, unchanged
            lines = source.splitlines()
            # THE KIND FILTER's table (lane TOOL): a module's dict literal from its classes to kind strings
            # (python/mojolearn/_prep_encode.py `{SimpleImputer: "simple_imputer", ..., OrdinalEncoder: "ordinal"}`)
            for d in ast.walk(tree):
                if isinstance(d, ast.Dict):
                    for k, v in zip(d.keys, d.values):
                        if isinstance(k, ast.Name) and isinstance(v, ast.Constant) and isinstance(v.value, str):
                            CLASS_KIND.setdefault((path, k.id), v.value)
                # (lane TOOL3) a registration naming the class's kind: `_native_trees_bridge.register_boost(
                # BaggingClassifier, "bagging_classifier", ...)` (python/mojolearn/_trees_bagging.py:332)
                elif (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr.startswith(
                        "register_") and len(d.args) >= 2 and isinstance(d.args[0], ast.Name)
                      and isinstance(d.args[1], ast.Constant) and isinstance(d.args[1].value, str)):
                    CLASS_KIND.setdefault((path, d.args[0].id), d.args[1].value)
            connected = _connected_names(repo, path, tree)
            aliases = {a.asname: a.name for n in tree.body if isinstance(n, ast.ImportFrom)
                       for a in n.names if a.asname and a.asname != a.name}
            for n in tree.body:
                if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module:
                    for a in n.names:
                        BASE_FROM[(path, a.name)] = os.path.join(os.path.dirname(path),
                                                                 n.module.replace(".", "/") + ".py")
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
                # (lane TOOL2) a base imported under another name (`from ._forest_protocol import ForestProtocol as
                # _ForestProtocol`, python/mojolearn/randomforest.py) is that class: its methods (predict, score)
                # are this class's too and are read
                bases = [aliases.get(n, n) for n in (getattr(b, "id", getattr(b, "attr", "")) for b in node.bases)]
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
                            if len(body) == 1 and isinstance(body[0], ast.Raise):
                                REFUSAL_METHODS.add((path, node.name, st.name))
                            if "classmethod" in decos:
                                CLASSMETHODS.add((path, node.name, st.name))
                            METHOD_CANDS[(path, node.name, st.name)] = _member_ops(st) | {
                                connected[c.func.id] for c in ast.walk(st) if isinstance(c, ast.Call)
                                and isinstance(c.func, ast.Name) and c.func.id in connected} | _named_ops(st)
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
        out["classes"] = list(classes.items())
        out["kind"] = list(CLASS_KIND.items())
        out["cands"] = dict(METHOD_CANDS)
        out["refusals"] = set(REFUSAL_METHODS)
        out["classmethods"] = set(CLASSMETHODS)
        out["base_from"] = dict(BASE_FROM)
    finally:
        for g, v in zip((CLASS_KIND, METHOD_CANDS, REFUSAL_METHODS, CLASSMETHODS, BASE_FROM), saved):
            g.clear()
            g.update(v)
    return out


#: (lane TOOL2) {(file, class, method)} whose Python body (docstring aside) is one `raise`.
REFUSAL_METHODS = set()

#: THE SAVED FORMATS (lane TOOL3): {class name: the archive format tags the package registers it under}, and
#: {context table name: the format tags it holds}; filled by `collect_formats` from the Python source.
CLASS_FORMATS = collections.defaultdict(set)
TABLE_TAGS = {}
#: every tag of CLASS_FORMATS (ANOTHER FORMAT'S ARM, `_strip_caller_arms`)
ALL_TAGS = set()
#: {(file, class, method)} defined as a `@classmethod` (a constructor such as `from_file`)
CLASSMETHODS = set()


def _module_consts(path, tree):
    """THE SAVED FORMATS' first pass, one module: {(file, NAME): [its string]} of each module-level string
    constant, and {(file, NAME.keys): [its keys]} of each module-level dict with string keys."""
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = node.value
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                consts[(path, node.targets[0].id)] = [v.value]
            elif isinstance(v, ast.Dict) and v.keys and all(isinstance(k, ast.Constant) and isinstance(
                    k.value, str) for k in v.keys):
                consts[(path, node.targets[0].id + ".keys")] = [k.value for k in v.keys]
    return consts


def collect_formats(repo, trees, consts):
    """THE SAVED FORMATS (lane TOOL3): which archive format tags each class is loaded under, read from the Python
    source, never from a list of names. A tag is a string constant, a module constant naming one (in the module, or
    imported from a sibling: `from ._gpc_impl import _GPC_FORMAT`, `_gbdt_host.GBDT_FORMAT`), a tuple of them, a
    concatenation of them (`fmt + _GROVES_SUFFIX`), or a loop name over a module dict's keys (`for fmt, family in
    _FORMATS.items()`). A class is registered under a tag by
      * a register call: `_native_archive_bridge.register(KMeans, _KMEANS_FORMAT, ...)` (python/mojolearn/cluster.py;
        the public class's own `load`);
      * a dict of tags to dicts naming classes: `register_formats({_SVC_FORMAT: {"SVC": HostSVC}, ...})`;
      * a subscript assignment `formats[<tag>] = <a value naming the class>` (the value, or the local it names, is
        built from the class: `classes = {name: HostForest for ...}`; python/mojolearn/_forest_host.py
        `_register_tree_twins`).
    A context table (`host_archive_forest_formats=forest_formats`, where `forest_formats = tuple(formats)`) holds the
    tags assigned into that dict before it was frozen; a door arm testing membership in that table tests them."""
    for path, tree in trees:
        here = os.path.dirname(path)
        imported, modules = {}, {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for a in node.names:
                    if node.module:
                        imported[a.asname or a.name] = (os.path.join(here, node.module.replace(".", "/") + ".py"),
                                                        a.name)
                    else:
                        modules[a.asname or a.name] = os.path.join(here, a.name + ".py")

        def tags(e, loops):
            if isinstance(e, ast.Constant) and isinstance(e.value, str):
                return [e.value]
            if isinstance(e, ast.Name):
                if e.id in loops:
                    return loops[e.id]
                if (path, e.id) in consts:
                    return consts[(path, e.id)]
                if e.id in imported:
                    return consts.get(imported[e.id], [])
                return []
            if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id in modules:
                return consts.get((modules[e.value.id], e.attr), [])
            if isinstance(e, ast.Tuple):
                return [t for x in e.elts for t in tags(x, loops)]
            if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):
                return [a + b for a in tags(e.left, loops) for b in tags(e.right, loops)]
            return []

        def ref(e):
            """A class reference: a capitalized Name or module attribute (`HostSVC`, `_gbdt_host.HostGBDT`)."""
            n = e.id if isinstance(e, ast.Name) else e.attr if isinstance(e, ast.Attribute) else ""
            return n if n[:1].isupper() else None

        def named(e, local):
            """The classes an {estimator name: class} table names as its VALUES (`{"SVC": HostSVC}`, `{name:
            HostForest for name, info in ...}`, `dict(classes)`, a local bound to one); a table keyed by classes
            (`{KNeighborsClassifier: True}`) names none."""
            if isinstance(e, ast.Dict):
                refs = [ref(v) for v in e.values]
                ok = refs and all(refs) and all(isinstance(k, ast.Constant) and isinstance(k.value, str)
                                                for k in e.keys)
                return set(refs) if ok else set()
            if isinstance(e, ast.DictComp):
                return {ref(e.value)} - {None}
            if isinstance(e, ast.Call) and getattr(e.func, "id", "") == "dict" and len(e.args) == 1:
                return named(e.args[0], local)
            if isinstance(e, ast.Name):
                return set(local.get(e.id, set()))
            return set()

        def walk(stmts, loops, local, frozen):
            assigned = collections.defaultdict(list)
            for st in stmts:
                for sub in ast.walk(st) if not isinstance(st, (ast.For, ast.FunctionDef)) else ():
                    if isinstance(sub, ast.Call):
                        f = sub.func
                        fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                        if fname == "register" and len(sub.args) >= 2 and isinstance(sub.args[0], ast.Name):
                            for t in tags(sub.args[1], loops):
                                CLASS_FORMATS[sub.args[0].id].add(t)
                        for kw in sub.keywords:
                            if kw.arg and isinstance(kw.value, ast.Name) and kw.value.id in frozen:
                                TABLE_TAGS[kw.arg] = set(frozen[kw.value.id])
                    if isinstance(sub, ast.Dict):
                        for k, v in zip(sub.keys, sub.values):
                            if k is not None and isinstance(v, ast.Dict):
                                for t in tags(k, loops):
                                    for n in named(v, {}):
                                        CLASS_FORMATS[n].add(t)
                if isinstance(st, ast.Assign) and len(st.targets) == 1:
                    tg = st.targets[0]
                    if isinstance(tg, ast.Subscript) and isinstance(tg.value, ast.Name):
                        for t in tags(tg.slice, loops):
                            assigned[tg.value.id].append(t)
                            for n in named(st.value, local):
                                CLASS_FORMATS[n].add(t)
                    elif isinstance(tg, ast.Name):
                        local[tg.id] = named(st.value, local)
                        v = st.value
                        if (isinstance(v, ast.Call) and getattr(v.func, "id", "") == "tuple" and v.args
                                and isinstance(v.args[0], ast.Name)):
                            frozen[tg.id] = list(assigned[v.args[0].id])
                elif isinstance(st, ast.For):
                    keys = []
                    it = st.iter
                    if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr in (
                            "items", "keys") and isinstance(it.func.value, ast.Name):
                        keys = consts.get((path, it.func.value.id + ".keys"), [])
                    target = st.target.elts[0] if isinstance(st.target, ast.Tuple) else st.target
                    inner = dict(loops)
                    if keys and isinstance(target, ast.Name):
                        inner[target.id] = keys
                    sub_assigned = walk(st.body, inner, local, frozen)
                    for k, v in sub_assigned.items():
                        assigned[k] += v
                elif isinstance(st, ast.FunctionDef):
                    walk(st.body, {}, {}, {})
            return assigned

        walk(tree.body, {}, {}, {})
    for t in CLASS_FORMATS.values():
        ALL_TAGS.update(t)


def _refusal_method(key, method, classes, by_name):
    owner = _method_owner(key, method, classes, by_name)
    return owner is not None and owner in REFUSAL_METHODS


#: (lane TOOL3) {(module file, imported class name): the module file it is imported from} of every module-level
#: `from .<module> import <Class> [as <alias>]` (filled by `python_classes`)
BASE_FROM = {}


def _base_of(key, base, cands):
    """(lane TOOL3, item 4) The class a base name of class `key` is: the same module's, else the one of the module
    the name is imported from (`from ._mode import CheckMixin as _CheckMixin`: two parsed classes may share a
    name, `Array`), else the first parsed one (as before)."""
    same = [c for c in cands if c[0] == key[0]]
    if same:
        return same[0]
    source = BASE_FROM.get((key[0], base))
    there = [c for c in cands if c[0] == source]
    return (there or cands)[0]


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
        found = _method_owner(_base_of(key, b, cands), method, classes, by_name, seen)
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
        m2, mark2, po2 = class_view(_base_of(key, b, cands), classes, by_name, seen)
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


#: (lane TOOL3) {(door file, function name): operations a Python-free predicate it calls with the operation tests}
PREDICATES = {}
#: (lane TOOL3) {operation: operations a Python-free translation maps it to} (`gmm_public_plain`: PUBLIC_AIC -> AIC)
TRANSLATIONS = collections.defaultdict(set)
#: (lane TOOL3) [(door file, code-range or code-arithmetic line)] and {operation word: files naming it in a literal}
CODE_LINES = []
LITERALS = collections.defaultdict(set)
FILE_OPS = {}
BYNAME = {}
#: (lane TOOL3) THE SLICED RENAME: {(prefix sliced off the operation, prefix the rest is joined to)}
RENAME_PREFIXES = set()
#: (lane TOOL3) THE PREFIX ROUTE: [(door file, prefix it routes with `operation.startswith`)]
ROUTES = []
#: {operation: the prefix it is routed by} (`_late_doors`; `_dispatch_sites` reads the route's `startswith` arm)
ROUTED = {}
_DOOR_SITES = {}


def _opn_names():
    """{`<OWNER>_OPN_<NAME>`: code} of every door file, filled once (THE CODE RANGE's table, shared)."""
    if len(OPN_CODES) <= 1:
        _RangePattern("x").search("")
    return OPN_CODES


def extend_doors(repo, rows_scanned, doors):
    """(lane TOOL3) The door files the source shows for operations no door NAMES (item 2's dispatch forms), added
    to `doors` ({operation: {door file: its by-name lines}}):
      THE CORE PREDICATE: a door calls a function of a Python-free module with the operation alone
        (`if gmm_public_query(operation):`, `var query = gmm_public_query(operation)`, bindings/
        mixture_public_native_pack.mojo; `if cluster_query_variants(operation):`, bindings/cluster_public_native_pack.mojo)
        whose body tests codes (`operation == MIX_OPN_..._PREDICT_PROBA or ...`, a range `operation >= A and operation
        <= B`): the door dispatches those operations (PREDICATES, read by `_dispatch_sites`);
      THE CORE TRANSLATION: such a function maps a code to another (`if operation == ..._PUBLIC_AIC: return
        ..._GMM_AIC`, mixture/mixture_door_run.mojo `gmm_public_plain`): the second operation's branches are the
        first's (TRANSLATIONS, read by `method_door`).
    The code ranges, code arithmetic and renamed literals are kept for `_late_doors` (per operation, on demand)."""
    byname = {path: sites for path, _, _, _, _, _, sites, _ in rows_scanned}
    BYNAME.update(byname)
    codes = _opn_names()
    for path, _, _, _, _, ops, _, _ in rows_scanned:
        FILE_OPS[path] = set(ops)
    for path, *_, links in rows_scanned:
        facts = links[4] if len(links) > 4 else ((), (), ())
        for line in facts[1]:
            CODE_LINES.append((path, line))
        for w in facts[2]:
            LITERALS[w].add(path)
        for p, q in (facts[3] if len(facts) > 3 else ()):
            RENAME_PREFIXES.add((p, q))
        for p in (facts[4] if len(facts) > 4 else ()):
            ROUTES.append((path, p))
        for module, name in facts[0]:
            target = module.replace(".", "/") + ".mojo"
            if not os.path.exists(os.path.join(repo, target)):
                continue
            lines, python, defs, _ = _mojo(repo, target)
            if python or name not in defs:
                continue
            body = _body(repo, target, name)
            tested = {a or b for a, b in OP_EQ_RE.findall(body)} | {n.lower() for n in OPN_RE.findall(body)}
            for line in body.splitlines():
                bounds = RANGE_BOUND_RE.findall(line)
                if len(bounds) >= 2:
                    lo = [codes.get(n) for s, n in bounds if s in (">=", ">") and n in codes]
                    hi = [codes.get(n) for s, n in bounds if s in ("<=", "<") and n in codes]
                    prefix = bounds[0][1][:bounds[0][1].index("_OPN_") + 5]
                    if lo and hi:
                        tested |= {n[len(prefix):].lower() for n, c in codes.items()
                                   if n.startswith(prefix) and lo[0] <= c <= hi[0]}
            body_lines = body.splitlines()
            for i, line in enumerate(body_lines[:-1]):
                a = re.match(r"\s*if\s+(?:operation|op)\s*==\s*[A-Z]\w*?_OPN_(\w+)\s*:\s*$", line)
                b = re.match(r"\s*return\s+[A-Z]\w*?_OPN_(\w+)\s*$", body_lines[i + 1])
                if a and b:
                    TRANSLATIONS[a.group(1).lower()].add(b.group(1).lower())
            if tested:
                PREDICATES[(path, name)] = tested
                for op in tested:
                    doors.setdefault(op, {})[path] = byname.get(path, ())


def _late_doors(op, doors, byname_of):
    """(lane TOOL3) The door files of an operation no door names, read on demand and kept in `doors`:
      THE CODE RANGE in another file: a line bounding the operation between two codes of its owner that encloses
        the operation's own declared code (`operation >= XSEQ_OPN_RNN_FIT and operation <= ..._RNN_CLASSIFIER_SCORE`,
        bindings/xseq_native_pack.mojo, for `rnn_predict_proba`);
      THE CODE ARITHMETIC: `(operation - XSEQ_OPN_THETA_INITIALIZE) % 4` (bindings/xseq_forecast_native_door.mojo),
        for an operation of that owner whose code lies at or above the base (its branch is the arm testing the
        decoded step, `_dispatch_sites`);
      THE RENAMED OPERATION: a door that dispatches the operation's family (an operation sharing its first three
        words) names, in a literal, another family's word with the same tail (`family_density_kde_score_samples`
        -> `"family_xn_kde_score_samples"`, providers/python/density_public_lifecycle_pyapi_pack.mojo:208-210):
        the renaming door and the doors dispatching the renamed word are its doors; returns the renamed words."""
    renamed = set()
    if op in _DOOR_SITES:
        return _DOOR_SITES[op]
    named = bool(doors.get(op))  # a named operation gets only THE CODE RANGE of other files
    codes = _opn_names()
    own = [(n, c) for n, c in codes.items() if n.endswith("_OPN_" + op.upper())]
    if not own:
        _DOOR_SITES[op] = renamed
        if named:
            return renamed
    for path, line in CODE_LINES if own else ():
        if "%" in line or "//" in line:
            if named:
                continue
            m = re.search(r"\(\s*(?:operation|op)\s*-\s*([A-Z]\w*?_OPN_)(\w+)\s*\)", line)
            if m and m.group(1) + m.group(2) in codes:
                base = codes[m.group(1) + m.group(2)]
                if any(n.startswith(m.group(1)) and c >= base for n, c in own):
                    doors.setdefault(op, {})[path] = byname_of(path)
        elif _RangePattern(op).search(line):
            doors.setdefault(op, {})[path] = byname_of(path)
    # THE SLICED RENAME: `trees_public_boost_fit` arrives as `"trees_boost_" + method` = `trees_boost_fit`
    if not named:
        for p, q in sorted(RENAME_PREFIXES):
            if op.startswith(p) and doors.get(q + op[len(p):]):
                renamed.add(q + op[len(p):])
    parts = op.split("_")
    if len(parts) > 3 and op not in doors:
        tail = "_".join(parts[2:])
        family = "_".join(parts[:3]) + "_"
        for w, files in LITERALS.items():
            if w == op or "_".join(w.split("_")[2:]) != tail:
                continue
            for f in files:
                if any(o.startswith(family) and o != op for o in FILE_OPS.get(f, ())):
                    doors.setdefault(op, {})[f] = byname_of(f)
                    renamed.add(w)
    # THE PREFIX ROUTE (when nothing else shows the operation): the longest prefix a door routes it by
    if not named and not renamed and op not in doors:
        fitting = [(len(p), f, p) for f, p in ROUTES if op.startswith(p)]
        if fitting:
            best = max(fitting)[0]
            for n, f, p in fitting:
                if n == best:
                    doors.setdefault(op, {})[f] = byname_of(f)
                    ROUTED[op] = p
    _DOOR_SITES[op] = renamed
    return renamed


#: Filled by `entry_doors` (lane TOOL2): {compiled entry name: (file, the function registered under it)}.
ENTRY_FN = {}


def entry_doors(rows_scanned, depth=1):
    """{compiled entry name: {door file: its by-name lines}}: the file defining the function a binding registers
    under that name, and the door modules it imports, `depth` levels (a family's dispatcher and its operation
    doors; the shared helpers they import are door modules too, so the closure stays shallow)."""
    byname = {path: sites for path, _, _, _, _, _, sites, _ in rows_scanned}
    imports = {}
    defined = {}
    regs = {}
    fns = collections.defaultdict(list)
    for path, _, _, _, _, _, _, (r, defs, imps, *_) in rows_scanned:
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
            continue
        # (lane TOOL2) an entry one function registers and another binding registers only as its "unavailable"
        # stub (bindings/_mojolearn_tokenizer_host.mojo `runtime_classical_unavailable_c` under
        # "standard_scaler_fit_native") is that one function's
        real = [fn for fn in fns[name] if "unavailable" not in fn]
        if len(real) == 1:
            regs.setdefault(name, real[0])
    out = {}
    for name, fn in regs.items():
        root = defined.get(fn)
        if root is None:
            continue
        ENTRY_FN[name] = (root, fn)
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


#: THE DOOR TEST (orchestrator standard, wave 6: "a public method is CONVERTED when its door is adapter only: it
#: converts Python objects to typed values, makes typed calls into Python-free code, and builds Python results").
#: First written by audit lane A3e (wave 6) for a member class's methods that are no member operation; lane TOOL
#: applies it to EVERY public method of a member class (the member operations included: a published FIT / PREDICT /
#: SCORE / IMPORT says the member can do the work, not that the door hands it over), and adds the PACK branch and
#: the wider side-record test. Read from the Mojo source of each door branch that dispatches the method's
#: operation; a branch passes when it is
#:   a refusal: its whole body is one `raise`;
#:   the member: it reaches `member_call(` within MEMBER_DEPTH calls (the member does the work);
#:   a stateless adapter: the branch, or a function it calls, calls a function of a Python-free module (one that
#:   names no Python, the core's typed work) within two calls;
#:   PACK only (orchestrator: "a method that only reads or copies ALREADY-PUBLISHED fitted attributes and builds a
#:   Python result from them, with no arithmetic on data and no native call, is adapter work"; a loop that only
#:   converts a Python list into a Python result is PACK): no member call, no Python-free call, no GIL release, no
#:   compiled-entry call and no float read of a Python value (`Float64(py=...)`, `Float32(py=...)`: arithmetic on
#:   data starts there) in the branch or anything it reaches within two calls;
#: AND in every case neither the dispatching function's preamble nor the branch, nor a function they reach within
#: MEMBER_DEPTH calls, keeps a record OUTSIDE the member (orchestrator: "a method whose door keeps fitted-state
#: stamps, a device handle, a cache or any record OUTSIDE the member is NOT converted"; SIDE_RECORD_RE). The
#: shared view hold (SHARED_HOLD_FILES: the owner of the member handle, the sanctioned ownership scheme) is no
#: such record.
#: A dispatching branch is an `if` / `elif` testing the operation with `==` (or bounding a range of operation codes
#: with `>=` / `<=` at the operation's own code) whose own statements return or raise; one that calls nothing
#: (`return "hidden_sequence"`, a method-name table) or only admits an argument and falls through is none. When no
#: branch dispatches the operation but exactly one function of the traced doors tests it (`var loading =
#: operation == "rnn_load_state_dict"`), that function's whole body is the branch. A method counts only when every
#: dispatching branch passes; a method whose door shows no such branch is UNTRACED, never counted.
#: Limits (state each in a reading, never hide one): Python-object computation with no float read (a loop over
#: input rows of Python objects) is not seen by the PACK test; a record kept by a name SIDE_RECORD_RE does not know
#: is not seen. The proof (pyout-w6-TOOL-RESULT.md) opens every row this test moves.
MEMBER_DEPTH = 4
CALL_RE = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*(?:\[[^\]\n]*\])?\s*\(")
RECORD_CALL_RE = re.compile(
    r"(?<![\w.])(?:\w+_)?(?:prepared|records?|side)_(?:get|put|key_add|drop|stamped_get|stamped_put)\s*\(")
#: A record outside the member: the registries above, a stamp written into a Python dict the door keeps on the model
#: (`py_setitem(holder, "admitted_lists", ...)`, bindings/neighbors_knn_native_door.mojo `_admit_knn_state`), and a
#: scan-done stamp (`knn_index_scan_done(fields, scan_key)`).
#: A drop only forgets a record (a fit clearing its queries' record), it keeps nothing: not one.
SIDE_RECORD_RE = re.compile(
    r"(?<![\w.])(?:\w+_)?(?:prepared|records?|side)_(?:get|put|key_add|stamped_get|stamped_put)\s*\("
    # (lane TOOL3) storing None in the holder keeps nothing (a loaded neighbors model's empty query holder,
    # `py_setitem(holder, nk[].k_used_query_tile_, PythonObject(None))`, bindings/host_archive_native_door.mojo)
    r"|\bpy_setitem\(\s*\w*holder\b(?![^\n]*,\s*PythonObject\(None\)\s*\)\s*$)|(?<![\w.])\w+_scan_done\s*\("
    # (lane TOOL2) a record the door keeps ON THE MODEL under a private key that names a record, a cache or a
    # resident object, given a value (`py_setitem(settings.fields, nk[].k__umap_graph_record, graph_record)`:
    # UMAP's fit keeps its config and a copy of the target outside the member for `graph_`; a resident device
    # object or session); storing None only forgets one
    # (lane TOOL3, wave 7b) the None test is a lookahead over the spaces: `,\s*(?!PythonObject\(None\))` let `\s*`
    # give back the space after the comma, so `, PythonObject(None))` matched (UMAP's fit clearing its graph cache,
    # providers/python/member_manifold_boundary_door.mojo `_umap_public_fit`)
    r"|\bpy_setitem\([^,\n]+,\s*\w+\[\]\.k__(?:\w*(?:record|cache)|resident|resident_sessions?)\s*,"
    r"(?!\s*PythonObject\(None\))")
#: What makes a model's record FITTED STATE (the standard's "fitted-state stamps, a device handle, a cache"), not a
#: hoisted admission of constructor parameters or a re-entrancy flag (AGENTS.md "hoist invariant admission"): the
#: recording function names a fitted attribute (a string or key ending in `_`: "classes_", `nk[].k_classes_`),
#: a private fitted buffer the neighbors doors stamp ("_index", "_y_cols"), or a resident (device) object.
FITTED_STATE_RE = re.compile(r'"[A-Za-z]\w*_"|\bk_\w+_\b|"_(?:index|y_cols|fp_index)"|\bresident')
#: (lane TOOL3, wave 7b) THE PACKED PUBLIC VALUE: a private cache key given a value the same function built with a
#: `*_pack(` call (`var graph = umap_graph_pack(g_stores, ...)` then `py_setitem(settings.fields,
#: nk[].k__umap_graph_cache, graph)`, providers/python/member_manifold_boundary_door.mojo `_umap_public_fit_graph`:
#: the public `graph_` of this fit, packed from the stores the member's FIT wrote, as `embedding_` is) is PACK of
#: a published attribute, which no member operation reads back: not a record. Group 1: the stored name.
PACKED_STORE_RE = re.compile(r"\bpy_setitem\([^,\n]+,\s*\w+\[\]\.k__\w*cache\s*,\s*(\w+)\s*\)\s*$")
#: (wave 7 leftovers) Both halves span a wrapped statement: the store is read as the whole call (`_statement`: the
#: line and the lines that close its parentheses), and the value may be declared first and packed by a later
#: assignment (`var graph: PythonObject` then `graph = umap_graph_pack(...)` inside a try, the obligation-4 form,
#: w7-round3-NEI-RESULT.md), so a lane that wraps a line no longer flips a class to MEMBER-PARTIAL.
PACKED_VAR_RE = r"\bvar\s+%s\s*=\s*\w+_pack\("
PACKED_DECLARED_RE = r"\bvar\s+%s\s*:\s*\w+"
PACKED_ASSIGNED_RE = r"(?<![\w.])%s\s*=\s*\w+_pack\("


def _statement(lines, i, limit=8):
    """Line `i` and the following lines up to the one that closes the parentheses it opens (at most `limit`
    lines), joined: the whole call a wrapped statement spells. A line that closes its own parentheses is itself."""
    depth = 0
    for j in range(i, min(len(lines), i + limit)):
        depth += lines[j].count("(") - lines[j].count(")")
        if depth <= 0:
            return "\n".join(lines[i:j + 1])
    return lines[i]


def _packed_value(name, text):
    """Whether `text` (the function body) builds `name` with a `*_pack(` call: `var name = x_pack(` (the
    assignment may wrap), or `var name: T` declared and later assigned `name = x_pack(`."""
    n = re.escape(name)
    if re.search(PACKED_VAR_RE % n, text):
        return True
    return bool(re.search(PACKED_DECLARED_RE % n, text) and re.search(PACKED_ASSIGNED_RE % n, text))
#: The sanctioned records (no record outside the member in the standard's sense): the shared view hold and the
#: record slot it uses (the owner of a member handle between calls, pyout-w4.md "the ownership scheme"), and the
#: one shared device-route owner (providers/python/device_route_boundary_door.mojo: the estimator's device and
#: numeric mode resolved ONCE into its entries; the route LinearRegression's worked conversion uses).
SANCTIONED_FILES = ("bindings/member_held_view_door.mojo", "bindings/member_held_owner_unpack.mojo",
                    "bindings/py_model_records.mojo", "bindings/member_held_door.mojo",
                    "providers/python/device_route_boundary_door.mojo",
                    # THE CATEGORY RECORD HOLD (lane pyout-w5-L6): the encoders' form of the view hold, whose record
                    # keeps the held member owner of the fit (bindings/prep_encode_cats_pack.mojo
                    # `encode_auto_categories`, its eighth word); it also keeps the packed category block (an open
                    # doubt for the orchestrator, pyout-w6-TOOL-RESULT.md)
                    "bindings/prep_encode_cats_unpack.mojo", "bindings/prep_encode_cats_pack.mojo")
#: A record keyed by the class or by a compiled image / binding (a hoisted admission or route check), not a model.
CLASS_KEY_RE = re.compile(r"\bcls\b|\bpy_type\(|\bbinding\b|\bimage\b|_class\b")
#: Native work in a branch that the PACK test refuses: a GIL release (a native call runs), a compiled-entry call,
#: a float read of a Python value (arithmetic on data starts there).
#: A PACK reads fields and builds a result; it runs no program: the functions its branch reaches within MEMBER_DEPTH
#: calls (door files only) number at most PACK_MAX (lane TOOL; a search's fit, an archive load or a composition of
#: public doors reaches far more).
PACK_MAX = 99
NATIVE_WORK_RE = re.compile(r"\bGILReleased\b|\bentry_ref_call\(|\bFloat(?:64|32)\(\s*py\s*="
                            # a Python object's method called by name (a nested estimator's public method: a
                            # composition of public doors through Python objects, inventory class C)
                            r"|\bpy_call\(\s*py_attr\(|(?<![\w.])\w*estimator_call\(")
#: (lane TOOL2) THE BY-NAME METRIC CALL on a branch's path: a compiled metric export read out of a score image's
#: entry table and called through CPython with boxed values (`py_call_typed(py_item(metrics, nk[].k_r2_score),
#: PythonObject(y.address), ..., Python.list(PythonObject(n)))`, bindings/trees_public_score_door.mojo `trees_r2`),
#: the form the typed metric entries (core/metrics_*_entry.mojo) replace. Read per branch path, not per file: the
#: shared files holding it serve many other operations.
PATH_BYNAME_RE = re.compile(r"\bpy_call(?:_typed)?\(\s*py_item\(\s*metrics\s*,")
#: How deep the by-name metric call is looked for: the score's own helpers (branch -> `tree_public_score` ->
#: `_score_values` -> `trees_r2`); deeper, a shared dispatcher's other operations are reached.
BYNAME_DEPTH = 3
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
        # an overloaded name (two `def host_archive_build(...)`) keeps every definition: its body is all of them
        # (lane TOOL; the first one alone hid the archive builder behind a one-line overload)
        defs.setdefault(m.group(1), []).append((i, end))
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


#: (lane TOOL3, speed) one answer per run for the pure helpers below: each door text, call set, resolution and
#: function body is computed once, however many methods read it (the tool went 5 s -> 40 s as rules re-read them)
_CALLS_CACHE, _RESOLVE_CACHE, _BODY_CACHE, _STRIP_CACHE, _FOLLOW_CACHE = {}, {}, {}, {}, {}


def _calls(text):
    got = _CALLS_CACHE.get(text)
    if got is None:
        got = _CALLS_CACHE[text] = frozenset(c for c in CALL_RE.findall(text) if c not in MOJO_KEYWORDS)
    return got


def _resolve(repo, path, name):
    """("def", file, name) for a function defined in `path` or imported into it from a file that names Python;
    ("core", file, name) for a name imported from a Python-free module; None otherwise (builtins, std, methods)."""
    key = (path, name)
    if key not in _RESOLVE_CACHE:
        _RESOLVE_CACHE[key] = _resolve_once(repo, path, name)
    return _RESOLVE_CACHE[key]


def _resolve_once(repo, path, name):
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
    key = (path, name)
    if key not in _BODY_CACHE:
        lines, _, defs, _ = _mojo(repo, path)
        _BODY_CACHE[key] = "\n".join(_code(l) for s, e in defs[name] for l in lines[s:e])
    return _BODY_CACHE[key]


def _follow(repo, path, text, depth, skip=()):
    """The bodies reached from `text` (in `path`) within `depth` calls: [(file, name, body)], and whether a call of a
    Python-free module was among them (at any of those depths). Functions of the files in `skip` are not entered.
    One answer per run for the same text, depth and reading state (the class's kind, operations and formats)."""
    key = (path, text, depth, tuple(skip), _KIND[0], frozenset(_OPS[0]), frozenset(_FORMATS[0]))
    if key not in _FOLLOW_CACHE:
        _FOLLOW_CACHE[key] = _follow_once(repo, path, text, depth, skip)
    return _FOLLOW_CACHE[key]


def _follow_once(repo, path, text, depth, skip):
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
                if r[1:] in seen or r[1] in skip:
                    continue
                seen.add(r[1:])
                # another caller's or another kind's arms are not this class's path (`_strip_caller_arms`)
                body = _strip_caller_arms(_body(repo, r[1], r[2]))
                out.append((r[1], r[2], body))
                nxt.append((r[1], body))
        frontier = nxt
    return out, core


#: {`<OWNER>_OPN_<NAME>`: its integer code} from every `comptime X_OPN_Y = N` of the door files (filled once).
OPN_CODES = {}
OPN_DEF_RE = re.compile(r"^comptime\s+([A-Z]\w*?_OPN_[A-Z0-9_]+)\s*(?::\s*Int\s*)?=\s*(\d+)\s*$", re.M)
RANGE_BOUND_RE = re.compile(r"(>=|<=|>|<)\s*([A-Z]\w*?_OPN_[A-Z0-9_]+)\b")


class _RangePattern:
    """THE CODE RANGE (lane TOOL2): a test `operation >= XSEQ_OPN_RNN_FIT and operation <= XSEQ_OPN_RNN_CLASSIFIER_SCORE`
    (bindings/xseq_native_pack.mojo `_xseq_owner`) dispatches every operation whose code (`comptime XSEQ_OPN_RNN_PREDICT
    = 3`, bindings/xseq_keys_unpack.mojo) lies between its bounds, not only the two it names. Read from the
    codes the source declares; a line with no lower and upper bound of the same owner is no range."""

    def __init__(self, op):
        self.op = op.upper()

    def search(self, line):
        if not OPN_CODES:
            for f in DOOR_FILES:
                if f.endswith(("_keys_unpack.mojo", ".mojo")) and ("_OPN_" in read_cached(f)):
                    for m in OPN_DEF_RE.finditer(read_cached(f)):
                        OPN_CODES.setdefault(m.group(1), int(m.group(2)))
            OPN_CODES.setdefault("", -1)
        lo = hi = None
        for sign, name in RANGE_BOUND_RE.findall(line):
            if name not in OPN_CODES:
                continue
            prefix = name[:name.index("_OPN_") + 5]
            own = OPN_CODES.get(prefix + self.op)
            if own is None:
                continue
            code = OPN_CODES[name]
            if sign in (">=", ">"):
                lo = (own >= code) if sign == ">=" else (own > code)
            else:
                hi = (own <= code) if sign == "<=" else (own < code)
        return bool(lo and hi)


_READ_CACHE = {}


def read_cached(rel):
    if rel not in _READ_CACHE:
        _READ_CACHE[rel] = read(os.path.join(_REPO[0], rel))
    return _READ_CACHE[rel]


_REPO = [""]


def _site_pattern(op):
    """An operation test of `op`: `operation == "<op>"`, `== <X>_OPN_<OP>`, or a range bound at the operation's own
    code (`operation >= XSEQ_OPN_RNN_STATE_DICT and operation <= XSEQ_OPN_RNN_LOAD_STATE_DICT`: lane TOOL)."""
    # the operation's variable: `operation`, `op`, `operation_name`, `method` (bindings/trees_public_meta_lifecycle_pack.mojo
    # `if method == "fit":`), `name`, `which`
    return re.compile(r'\b(?:operation|op|operation_name|method|name|which)\s*==\s*"%s"(?!\w)'
                      r'|(?:==|[<>]=)\s*[A-Z]\w*?_OPN_%s\b' % (re.escape(op), re.escape(op.upper())))


OWNER_RETURN_RE = re.compile(r"^return\s+(_?[A-Z][A-Z0-9_]*)$")
FLAG_RE = re.compile(r"^\s*var\s+(\w+)\s*=\s*\(?((?:operation|op|operation_name|method|name|which)\s*==\s*[\w\"]+"
                     r"(?:\s+or\s+(?:operation|op|operation_name|method|name|which)\s*==\s*[\w\"]+)*)\)?\s*$")
NESTED_UPPER_RE = re.compile(r"^\s*if\s+\w+\s*<=?\s*[A-Z]\w*_OPN_\w+\s*:$")
#: A branch that only names the operation's method or route (`method = "fit"`): THE TRANSLATION (`_branches`).
TRANSLATE_RE = re.compile(r'^\w+\s*=\s*"\w*"$')
#: An enclosing block that serves one kind of a shared family door (`if kind == "label_encoder":`).
KIND_HEADER_RE = re.compile(r'\bkind\s*==\s*"(\w+)"')
KIND_PREFIX_RE = re.compile(r'\bkind\.startswith\(\s*"(\w+)"\s*\)')


def _owner_sites(repo, path, word):
    """(preamble, branch, refusal, ends) of each `if` / `elif` branch of `path` testing `== <word>`: THE OWNER
    INDIRECTION (lane TOOL): a code range answered by an owner word (`return _XSEQ_STATE`,
    bindings/xseq_native_pack.mojo `_xseq_owner`) is dispatched where that word is tested (`if owner ==
    _XSEQ_STATE: result = recurrent_state(...)`); such a branch may fall through to a shared return."""
    pat = re.compile(r"==\s*%s\b" % re.escape(word))
    return [(pre, body, refusal, True, kinds) for pre, body, refusal, _, kinds in _branches(repo, path, [pat])]


def _dispatch_sites(repo, path, ops, kind=None):
    """(preamble text, branch text, branch is one raise, branch ends) of each `if` / `elif` branch of `path` that
    tests the operation against one of `ops` (`_site_pattern`); a branch that only answers an owner word is
    replaced by the branches testing that word (`_owner_sites`). One answer per run for the same file, operations
    and kind (lane TOOL3, speed)."""
    key = (path, tuple(sorted(ops)), kind)
    if key not in _SITES_CACHE:
        _SITES_CACHE[key] = _dispatch_sites_once(repo, path, ops, kind)
    return _SITES_CACHE[key]


_SITES_CACHE = {}
VAR_PRED_RE = re.compile(r"^\s*var\s+(\w+)\s*=\s*(\w+)\(\s*(?:operation|op)\s*\)\s*$")
VAR_ARITH_RE = re.compile(r"^\s*var\s+(\w+)\s*=\s*\(\s*(?:operation|op)\s*-\s*([A-Z]\w*?_OPN_)(\w+)\s*\)\s*%\s*(\d+)\s*$")


def _dispatch_sites_once(repo, path, ops, kind):
    out = []
    pats = [_site_pattern(op) for op in ops] + [_RangePattern(op) for op in ops]
    # (lane TOOL2) THE OPERATION FLAG: `var loading = operation == CLASSICAL_OPN_LOAD` then `if loading:`
    # (bindings/classical_native_pack.mojo `classical_c`): a branch testing that flag alone tests the operation
    # (lane TOOL3) THE CORE PREDICATE: `if gmm_public_query(operation):` or `var query = gmm_public_query(operation)`
    # then `if query:`, where the Python-free predicate tests one of `ops` (PREDICATES, `extend_doors`)
    # (lane TOOL3) THE PREFIX ROUTE: `if operation.startswith("<prefix>"):` for an operation routed by it
    for op in ops:
        if op in ROUTED:
            pats.append(re.compile(r'\boperation\.startswith\(\s*"%s"\s*\)' % re.escape(ROUTED[op])))
    preds = {name for (p, name), tested in PREDICATES.items() if p == path and tested & set(ops)}
    for name in preds:
        pats.append(re.compile(r"^\s*(?:if|elif)\s+%s\(\s*(?:operation|op)\s*\)\s*:$" % re.escape(name)))
    codes = _opn_names() if ops else {}
    for code in _code_lines(repo, path):
        if not code.lstrip().startswith("var "):
            continue  # every form below declares its flag with `var`
        m = FLAG_RE.match(code)
        if m and any(p.search(m.group(2)) for p in pats):
            pats.append(re.compile(r"^\s*(?:if|elif)\s+%s\s*:$" % re.escape(m.group(1))))
        m = VAR_PRED_RE.match(code)
        if m and m.group(2) in preds:
            pats.append(re.compile(r"^\s*(?:if|elif)\s+%s\s*:$" % re.escape(m.group(1))))
        # (lane TOOL3) THE CODE ARITHMETIC: `var step = (operation - XSEQ_OPN_THETA_INITIALIZE) % 4` then `if step ==
        # 1:` dispatches the operations whose code lies at base + 1 (mod 4) at or above the base
        m = VAR_ARITH_RE.match(code)
        if m and m.group(2) + m.group(3) in codes:
            base, every = codes[m.group(2) + m.group(3)], int(m.group(4))
            for op in ops:
                own = codes.get(m.group(2) + op.upper())
                if own is not None and own >= base:
                    pats.append(re.compile(r"^\s*(?:if|elif)\s+%s\s*==\s*%d\s*:$" % (re.escape(m.group(1)),
                                                                                    (own - base) % every)))
    for site in _branches(repo, path, pats):
        body = site[1]
        m = OWNER_RETURN_RE.match(body.strip()) if body.strip().count("\n") == 0 else None
        for pre, body, refusal, ends, kinds in (_owner_sites(repo, path, m.group(1)) if m else [site]):
            # THE KIND FILTER (lane TOOL): a branch inside `if kind == "label_encoder":` serves that kind only; a
            # class whose module names its kind (`{OrdinalEncoder: "ordinal", ...}`) reads its own kind's branches
            if kind is not None and kinds and not any(kind == k or (k.endswith("*") and kind.startswith(k[:-1]))
                                                      for k in kinds):
                continue
            # ... and a branch of a function every caller reaches under another kind's arm (`prep_rfe_call`, called
            # inside `kind == "rfe"` of bindings/prep_composition_native_door.mojo) serves that kind only
            if kind is not None and _caller_kinds(repo, path, pre) - {kind} and kind not in _caller_kinds(
                    repo, path, pre):
                continue
            out.append((pre, body, refusal, ends))
    return out


_CALLER_KINDS = {}
#: The door files (bindings/, providers/), set by `surface` from the scan.
DOOR_FILES = []


def _caller_kinds(repo, path, pre):
    """The kinds under whose arms the function holding a branch is called (lane TOOL, THE KIND FILTER): every call of
    the function (its name is the first `def` of the branch's preamble... read from the file's definitions) in the
    door files that import it or define it, each with the `kind == "<x>"` arms enclosing the call; an empty set
    when any call is not under such an arm (or none is found)."""
    lines, _, defs, _ = _mojo(repo, path)
    name = None
    # the function holding the branch: the definition whose lines hold the branch's first preamble line
    first = pre.splitlines()[0] if pre.strip() else ""
    for n, ranges in defs.items():
        for s, e in ranges:
            if any(_code(lines[i]) == first for i in range(s, e)):
                name = n
    if name is None:
        return set()
    key = (path, name)
    if key in _CALLER_KINDS:
        return _CALLER_KINDS[key]
    found, unguarded = set(), False
    pat = re.compile(r"(?<![\w.])%s\s*\(" % re.escape(name))
    for other in sorted(set(DOOR_FILES) | {path}):
        if other != path and name not in read(os.path.join(repo, other)):
            continue
        olines, _, odefs, oimports = _mojo(repo, other)
        if other != path and oimports.get(name, (None, None))[0] != path:
            continue
        for i, l in enumerate(olines):  # glue: one door file's lines
            if not pat.search(_code(l)) or l.startswith("def "):
                continue
            level, kinds = _indent(l), set()
            for m in range(i - 1, -1, -1):  # glue: back to the enclosing function's start
                lm = olines[m]
                if lm.startswith("def "):
                    break
                if lm.strip() and not lm.lstrip().startswith("#") and _indent(lm) < level:
                    level = _indent(lm)
                    kinds |= set(KIND_HEADER_RE.findall(_code(lm)))
            if kinds:
                found |= kinds
            else:
                unguarded = True
    _CALLER_KINDS[key] = set() if unguarded else found
    return _CALLER_KINDS[key]


def _testing_functions(repo, path, ops, most=2):
    """The functions of `path` whose body tests the operation against one of `ops` anywhere (not only in an `if`)
    and tests at most `most` operations in all (a function serving this operation, `recurrent_state`'s state_dict /
    load_state_dict pair; never a whole dispatcher of many operations; `most` None: any number, THE SELECTOR):
    [(name, body)]."""
    pats = [_site_pattern(op) for op in ops]
    if most is None:
        # (lane TOOL2) THE RANGE GUARD: `if operation < CFB_OPN_..._AGGLO_FIT or operation > ..._AGGLO_PREDICT: raise`
        # (bindings/cfb_agglo_door.mojo `cfb_agglo_operation`) names the range's end operations; the rest of the
        # function serves them
        pats += [re.compile(r"[<>]\s*[A-Z]\w*?_OPN_%s\b" % re.escape(op.upper())) for op in ops]
    out = []
    for name in sorted(_mojo(repo, path)[2]):
        body = _body(repo, path, name)
        if most is None and "PythonObject" not in body:
            # a typed table over operation codes (bindings/parallel_plan_specs.mojo `par_spec_admits`) is no door
            continue
        if any(p.search(body) for p in pats):
            tested = {a or b for a, b in OP_EQ_RE.findall(body)} | set(OPN_RE.findall(body))
            if most is None or len(tested) <= most:
                out.append((name, body))
    return out


_CODE_LINES = {}


def _code_lines(repo, path):
    """(lane TOOL3, speed) `_code` of every line of a file, once per run."""
    if path not in _CODE_LINES:
        _CODE_LINES[path] = [_code(l) for l in _mojo(repo, path)[0]]
    return _CODE_LINES[path]


def _branches(repo, path, pats):
    """(preamble text, branch text, branch is one raise, branch ends) of each `if` / `elif` branch of `path` whose
    condition matches one of `pats`."""
    lines = _mojo(repo, path)[0]
    codes = _code_lines(repo, path)
    out = []
    for i, line in enumerate(lines):
        code = codes[i]
        # (lane TOOL3, speed) the file's code lines are cut once per run (`_code_lines`); blank ones are skipped
        if not code or not any(p.search(code) for p in pats):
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
        # the preamble: the dispatching function's lines that run on the way to this branch (lane TOOL): walking back
        # from the branch, a line at or left of the current level is on the path (a statement before it at that
        # level, or the header of a block enclosing it); a line deeper than the level is inside a sibling block
        # that need not run (another operation's branch, a fold caller's `if context has cv_fixed_owner:` path)
        pre = []
        kinds = set()
        level = _indent(lines[j])
        for m in range(j - 1, d, -1):  # glue: the dispatching function's lines before the branch
            l = lines[m]
            if not l.strip() or l.lstrip().startswith("#"):
                continue
            ind = _indent(l)
            if ind > level:
                continue
            if ind < level:
                level = ind
                kinds |= set(KIND_HEADER_RE.findall(_code(l)))
                # (lane TOOL3) a kind prefix block (`elif kind.startswith("ada_"):`, bindings/trees_public_boost_door.mojo
                # `boost_operation_of`) serves the kinds it starts
                kinds |= {k + "*" for k in KIND_PREFIX_RE.findall(_code(l))}
            pre.append(_code(l))
        pre.reverse()
        if body and re.search(r">=\s*[A-Z]\w*_OPN_\w+", code) and NESTED_UPPER_RE.match(body[0]):
            # (lane TOOL2) THE NESTED RANGE: a lower bound whose block opens with the upper bound of the same range
            # (`if operation >= MANI_OPN_FAMILY_MANI_UMAP_FIT:` then `if operation <= ..._UMAP_TRANSFORM:`,
            # bindings/manifold_native_pack.mojo `manifold_operation`): the range's operations are dispatched by
            # the inner block; the outer block's later arms are other operations'
            inner = []
            for b in body[1:]:  # glue: the inner block's own lines
                if _indent(b) <= _indent(body[0]):
                    break
                inner.append(b)
            pre.append(code)
            pre.append(body[0])
            body = inner
        statements = [b.lstrip() for b in body if _indent(b) == (_indent(body[0]) if body else 0)]
        refusal = len(statements) == 1 and statements[0].startswith("raise ")
        if refusal:
            # (lane TOOL2) "single": the header tests this operation alone (`if operation == "..._save": raise`), so
            # the refusal IS the method; "range": a compound test (`if operation < A or operation > B: raise`)
            # refuses what is outside and shows nothing of where the operation runs
            header = " ".join(_code(lines[x]) for x in range(j, k + 1))
            refusal = "range" if re.search(r"\s(?:or|and)\s|[<>]|!=|\bnot\b", header) else "single"
        # a branch that ends the operation (returns its result or refuses) dispatches it; one that only admits an
        # argument and falls through to a shared dispatch further on does not (gp_public_lifecycle_pyapi_door.mojo)
        ends = any(s.startswith(("return", "raise ")) for s in statements)
        if not ends and statements:
            # (lane TOOL) the `result = <call>` chain: the branch's last statement assigns a name the function returns
            # after the chain (bindings/classical_native_pack.mojo `result = linear_public_fit(...)` ...
            # `return result.steal_data()`); an argument admitted for a shared dispatch (`args = ...`) is no such name
            m = re.match(r"(\w+)\s*=[^=]", statements[-1])
            if m is not None and m.group(1) == "_":
                m = None  # `_ = x`: a keep-alive, no result (bindings/ipca_native_door.mojo `_ipca_dispatch`)
            if m is None:
                # (lane TOOL2) the chain's name assigned before a closing block (`result = py_present(...)` then
                # `if project: result = ...`, bindings/maxabs_native_door.mojo): the last assignment at branch level
                for s in reversed(statements):
                    m = re.match(r"(\w+)\s*=[^=]", s)
                    if m and m.group(1) != "_":
                        break
                    m = None
                if m is None and "else:" in statements:
                    # (lane TOOL2) `result` assigned in every arm of an inner if / else (`if operation == FIT:
                    # result = coder_public_fit(...) else: result = coder_public_query(...)`,
                    # bindings/dict_learning_native_pack.mojo `_dict_learning_dispatch`)
                    for b in body:
                        m = re.match(r"\s*(result)\s*=[^=]", b)
                        if m:
                            break
            if m:
                after = []
                for l in lines[k + 1:]:  # glue: to the end of the dispatching function
                    if l.startswith("def "):
                        break
                    after.append(_code(l))
                # (lane TOOL2) the return may wrap the name (`return py_or_none(result).steal_data()`,
                # bindings/minmax_native_door.mojo `minmax_lifecycle_c`): a return naming it ends the chain too
                # (the return that ends the chain is the dispatching level's own, at or left of the chain's header:
                # `return manifold_finish(settings, result, ...)` after the try, never a return inside a later
                # branch that passes the name along, `return gnb_public_fit(model, fields, args, context)`)
                # The name is what the return gives (`return result`, `return py_or_none(result).steal_data()`: the
                # first argument of the calls that wrap it), or it is the dispatch's `result` handed to a finishing
                # PACK; one field among many (`return PlsPublicUnpacked(..., y_pin^, ...)`) is not.
                name = re.escape(m.group(1))
                pat = re.compile(r"^\s*return\s+(?:[\w.]+\()*%s\b" % name if m.group(1) != "result"
                                 else r"^\s*return\b[^\n]*(?<![\w.])%s\b" % name)
                ends = any(pat.match(l) and _indent(l) <= base for l in after)
        if len(statements) == 1 and TRANSLATE_RE.match(statements[0]):
            # (lane TOOL) THE TRANSLATION: a chain that only names the operation's method (`method = "fit"`,
            # bindings/trees_public_meta_lifecycle_pack.mojo) runs it in the function's lines after the chain; those
            # lines are this operation's branch (the chain's own lines join the preamble)
            rest = []
            chain = True
            for l in lines[k + 1:]:  # glue: to the end of the dispatching function
                if l.startswith("def "):
                    break
                if not l.strip() or l.lstrip().startswith("#"):
                    continue
                if chain and (_indent(l) > base or (_indent(l) == base and _code(l).lstrip().startswith(
                        ("elif", "else")))):
                    continue
                chain = False
                rest.append(_code(l))
            body, refusal, ends = rest, False, True
        out.append(("\n".join(pre), "\n".join(body), refusal, ends, tuple(sorted(kinds))))
    return out


#: An ADMISSION stamp: a record that only says "this model's objects already passed admission" so the next call
#: skips re-admitting them (a generation-stamped record, `records_stamped_get`; a slot, key or function naming the
#: admission: `_ADMIT_STAMP`, `"admitted_lists"`, `_GMM_ADMIT_SLOT`, `_admit_local_state`). UNPACK hoisting
#: (AGENTS.md "hoist invariant admission"); the orchestrator counts CNNClassifier.weights converted with its door's
#: `_ADMIT_STAMP`. Not one: a fact about the fitted data (an index scanned finite, a class set checked), derived
#: or decoded fitted state, a device handle.
#: (providers/python/xseq_public_lifecycle_pyapi_door.mojo `_owner_record_put` / `_OWNER_SLOT`: "every field is the
#: object admitted before", the recurrent models' constructor-parameter admission record, is one too.)
ADMISSION_RE = re.compile(r"admit|_stamped_|\b_?owner_record\w*|_OWNER_SLOT\b", re.I)
#: THE IDENTITY-KEY STAMP (lane TOOL2): a record whose stored value is itself an identity key, the list built by
#: `prepared_key_add(mods, key, value)` (bindings/native_prepared_owner.mojo: each field's name and the identity of
#: its object) and put as the record's value (`prepared_put(mods, _LDA_FIELDS_SLOT, model, key)`,
#: bindings/prep_lda_admission_door.mojo `lda_native_fields_plain`), says only "these objects passed admission
#: last time": an admission stamp however its slot is named. A record that keeps a value beside the key (a tuple
#: of the key and fitted or derived data) is no such stamp.
#: (also the trees form: `var key = _state_key(fields)`, a function building the key with `trees_key_fields(mods,
#: key, fields)`, put as `trees_side_put(_STATE_SLOT, model, key)`, bindings/trees_gbdt_adapter_lifecycle_door.mojo
#: `_adapter_state`)
IDENTITY_KEY_RE = re.compile(r"\b\w*_key_(?:add|fields|value)\(\s*\w+\s*,\s*(\w+)\s*,|\bvar\s+(\w+)\s*=\s*\w*_key\(")
KEY_PUT_RE = re.compile(r"\b(?:\w+_)?(?:prepared|side|records?)_put\(\s*(?:\w+\s*,\s*)?(\w+)\s*,\s*\w+\s*,\s*(\w+)\s*\)")


_RECORD_CACHE = {}


def _model_record(text, name=""):
    """`_model_record_once`, one answer per run for the same text and function (lane TOOL3, speed)."""
    key = (text, name)
    if key not in _RECORD_CACHE:
        _RECORD_CACHE[key] = _model_record_once(text, name)
    return _RECORD_CACHE[key]


def _model_record_once(text, name=""):
    """Whether `text` (the body of function `name`) keeps a record of ONE MODEL'S FITTED STATE outside the member: a
    SIDE_RECORD_RE line that is not keyed by the class or the compiled image (`prepared_put(mods, slot, cls, ...)`,
    `trees_side_get(_KM_MODE_SLOT, binding)`: an admission or route check hoisted per class or per image) and is
    no admission stamp (ADMISSION_RE, on the line or the function's name), in a function that names fitted state
    (FITTED_STATE_RE) or writes a scan-done stamp."""
    if ADMISSION_RE.search(name) and "_scan_done" not in text:
        return False
    if not FITTED_STATE_RE.search(text) and "_scan_done" not in text:
        return False
    keys = {a or b for a, b in IDENTITY_KEY_RE.findall(text)}
    # the slots whose stored value is an identity key: their put and get are THE IDENTITY-KEY STAMP
    puts = [(m.group(1), m.group(2)) for m in KEY_PUT_RE.finditer(text) if m.group(2) in keys]
    stamped = {s for s, _ in puts}
    stamp_keys = {k for _, k in puts}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        # (lane TOOL3) THE MEMBER'S CONVERSION: a record keyed by the member estimator a composition drives
        # (`trees_side_put(_SUB_COLS_SLOT, member, (identity key of member.classes_, its int32 Array))`,
        # bindings/trees_public_boost_door.mojo `_sub_cols`) holds UNPACK of ANOTHER estimator's published
        # attribute, not this model's fitted state (orchestrator: Bagging / AdaBoost are ADAPTER COMPOSITION)
        if re.search(r"\b\w*_(?:put|get|stamped_get|stamped_put)\(\s*\w+\s*,\s*member\s*[,)]", line):
            continue
        if SIDE_RECORD_RE.search(line) and not CLASS_KEY_RE.search(line) and not ADMISSION_RE.search(line):
            if stamped and any(re.search(r"\b%s\b" % re.escape(s), line) for s in stamped):
                continue
            m = IDENTITY_KEY_RE.search(line)
            if m and (m.group(1) or m.group(2)) in stamp_keys:
                continue  # building that stamp's key
            p = PACKED_STORE_RE.search(_statement(lines, i))
            if p and _packed_value(p.group(1), text):
                continue  # THE PACKED PUBLIC VALUE
            return True
    return False


def _side_record(repo, path, pre, body):
    """'<file>:<function>' of the first record of the model's fitted state outside the member that the dispatching
    function's path to the branch (`pre`) or the branch keeps, itself or through a function reached within
    MEMBER_DEPTH calls (the shared hold and the shared route owner not entered: SANCTIONED_FILES); None when there
    is none. Part of THE DOOR TEST (lane TOOL; A3e's RECORD_CALL_RE widened to SIDE_RECORD_RE)."""
    for where, text in ((path + ":preamble", pre), (path + ":branch", body)):
        if _model_record(text):
            return where
    for start in (pre, body):
        reached, _ = _follow(repo, path, start, MEMBER_DEPTH, SANCTIONED_FILES)
        for f, name, b in reached:
            if _model_record(b, name):
                return "%s:%s" % (f, name)
    return None


CALLER_ARM_RE = re.compile(r"^\s*(?:if|elif)\b.*\bcontext\b.*:$")
KIND_ARM_RE = re.compile(r'^\s*(?:if|elif)\s+\(?\s*\w*kind\s*==\s*"(\w+)"\s*\)?\s*:$')
#: The kind of the class whose method is being read (THE KIND FILTER; set by `method_door`, None otherwise).
_KIND = [None]
#: (lane TOOL3) the kinds the package maps its classes to (CLASS_KIND entries keyed by a parsed class; set by
#: `surface`): an arm `kind == "<x>"` is another class's only when x is one of them
KIND_VALUES = set()
#: The operation names of the method being read (lane TOOL2; set by `method_door`, empty otherwise).
_OPS = [set()]
OP_ARM_RE = re.compile(r'^\s*(?:if|elif)\s+(?:operation|op|operation_name|method|name|which)\s*==\s*'
                       r'(?:"([a-z][a-z0-9_]*)"|[A-Z]\w*?_OPN_([A-Z0-9_]+))\s*:$')


def _sibling_operation(op, ours):
    """Whether `op` is ANOTHER operation of the same family as one of `ours` (lane TOOL2): it shares that
    operation's family prefix (`family_mani_umap_transform` beside `family_mani_umap_fit`). An operation of another
    namespace is not one: a callee may rename the operation (`family_density_kde_fit` arrives as
    `family_xn_kde_fit`, bindings/kde_public_native_pack.mojo), and stripping its arm would hide the work. A bare
    name (`fit`) has no family prefix: nothing is stripped for it."""
    if op in ours:
        return False
    for o in ours:
        if "_" in o and op.startswith(o.rsplit("_", 1)[0] + "_"):
            return True
    return False


def _suffix_word(expr, op):
    """(lane TOOL3) The word `expr` gives for operation `op`: a literal (`String("fit")`, `"fit"`), or a chain of
    suffix tests (`"score" if operation.endswith("_score") else ("decision_function" if ... else "predict")`);
    None when the expression is of another form."""
    expr = expr.strip()
    m = re.match(r'^(?:String\()?\s*"(\w*)"\s*\)?$', expr)
    if m:
        return m.group(1)
    m = re.match(r'^"(\w*)"\s+if\s+operation\.(endswith|startswith)\(\s*"(\w+)"\s*\)\s+else\s+\(?(.*?)\)?$', expr)
    if m:
        return m.group(1) if getattr(op, m.group(2))(m.group(3)) else _suffix_word(m.group(4), op)
    return None


def _strip_caller_arms(body):
    key = (body, _KIND[0], frozenset(_OPS[0]), frozenset(_FORMATS[0]))
    if key not in _STRIP_CACHE:
        _STRIP_CACHE[key] = _strip_once(body)
    return _STRIP_CACHE[key]


def _strip_once(body):
    """The text without the arms another caller takes (lane TOOL): an `if` / `elif` arm whose condition reads the
    connection `context` (`if Bool(py=py_get(context, nk[].k_scaler_explicit_host, False)):`, the explicit host
    class's own transform; `cv_fixed_owner`, the model-selection fold caller) serves the caller that context names,
    and an arm `if kind == "<other kind>":` serves another class of a shared family door (when the class's own kind
    is known); neither is the public class this row is. An `else` arm stays."""
    out = []
    skip = None
    truth = {}
    for line in body.splitlines():
        if not line.strip():
            # (lane TOOL3) a comment line arrives blank (`_code`); its indent 0 ended the skipped arm early, so an
            # arm's statements after a comment were read as the caller's path
            continue
        ind = _indent(line)
        if skip is not None:
            if ind > skip:
                continue
            skip = None
        if not line.lstrip().startswith(("if ", "if(", "elif ", "elif(", "var ", "method", "name", "which")):
            out.append(line)  # (lane TOOL3, speed) every test below reads an arm header or a declaration
            continue
        # (lane TOOL3) THE OPERATION'S SUFFIX FLAG: `var fitting = operation.endswith("_fit")` (bindings/
        # trees_gbdt_adapter_lifecycle_door.mojo, reached by THE PREFIX ROUTE) is known for the operations being
        # read; an arm `if fitting:` / `if not fitting:` that cannot run for them is not their path
        f = re.match(r'^\s*var\s+(\w+)\s*=\s*operation\.(endswith|startswith)\(\s*"(\w+)"\s*\)\s*$', line)
        if f and _OPS[0]:
            values = {getattr(o, f.group(2))(f.group(3)) for o in _OPS[0]}
            if len(values) == 1:
                truth[f.group(1)] = values.pop()
        a = re.match(r"^\s*(?:if|elif)\s+(not\s+)?(\w+)\s*:$", line)
        if a and a.group(2) in truth and truth[a.group(2)] == bool(a.group(1)):
            skip = ind
            continue
        # ... a word chosen from the suffix (`method = "score" if operation.endswith("_score") else (...)`), then
        # `if method == "score":`; and an arm testing the suffix itself (`elif operation.endswith("_proba"):`)
        # (only the operation's own word variables, `method` / `name` / `which`, as `_site_pattern` reads them)
        w = re.match(r"^\s*(?:var\s+)?(method|name|which)\s*=\s*(.+?)\s*$", line)
        if w and _OPS[0]:
            values = {_suffix_word(w.group(2), o) for o in _OPS[0]} if _OPS[0] else set()
            if len(values) == 1 and None not in values:
                truth[w.group(1)] = values.pop()
        e = re.match(r'^\s*(?:if|elif)\s+(\w+)\s*==\s*"(\w*)"\s*:$', line)
        if e and isinstance(truth.get(e.group(1)), str) and truth[e.group(1)] != e.group(2):
            skip = ind
            continue
        s = re.match(r'^\s*(?:if|elif)\s+((?:operation\.(?:endswith|startswith)\(\s*"\w+"\s*\)\s*(?:or\s+)?)+):$', line)
        if s and _OPS[0]:
            tests = re.findall(r'operation\.(endswith|startswith)\(\s*"(\w+)"\s*\)', s.group(1))
            if not any(getattr(o, fn)(x) for o in _OPS[0] for fn, x in tests):
                skip = ind
                continue
        m = KIND_ARM_RE.match(line)
        # (lane TOOL3) only a class's kind is another kind: `kind == "float"` in the save schema's interpreter
        # (bindings/archive_schema_native_door.mojo, a schema step's kind) is no class's
        if CALLER_ARM_RE.match(line) or (m and _KIND[0] is not None and m.group(1) != _KIND[0]
                                         and m.group(1) in KIND_VALUES):
            skip = ind
            continue
        # (lane TOOL3) a kind prefix arm of other classes' kinds (`elif kind.startswith("ada_"):` read for Bagging)
        p = re.match(r'^\s*(?:if|elif)\s+\w*kind\.startswith\(\s*"(\w+)"\s*\)\s*:$', line)
        if p and _KIND[0] is not None and not _KIND[0].startswith(p.group(1)) and any(
                v.startswith(p.group(1)) for v in KIND_VALUES):
            skip = ind
            continue
        # (lane TOOL2) ANOTHER OPERATION'S ARM: a callee that dispatches on the operation again
        # (providers/python/member_manifold_boundary_door.mojo `umap_public_operation`, reached from the range
        # branch of fit, fit_transform and transform alike): an arm testing one other operation is not this one's
        o = OP_ARM_RE.match(line)
        if o and _OPS[0] and _sibling_operation(o.group(1) or o.group(2).lower(), _OPS[0]):
            skip = ind
            continue
        # (lane TOOL3) ANOTHER FORMAT'S ARM: when the class's saved formats are known, an arm testing only other
        # classes' format tags (`if fmt == "mojolearn-knn-1":` while reading HostForest.from_file) is not its path
        if _FORMATS[0] and line.lstrip().startswith(("if ", "elif ")):
            lits = set(re.findall(r'==\s*"([\w.\-]+)"', line)) & ALL_TAGS
            if lits and not lits & _FORMATS[0]:
                skip = ind
                continue
        out.append(line)
    return "\n".join(out)


def _byname_path(repo, path, body):
    """("owed", '<file>:<function>') when the branch, or a function it reaches within BYNAME_DEPTH calls, makes THE
    BY-NAME METRIC CALL; ("untraced", why) when the function that calls the one making it returns along two paths at
    different depths (`tree_public_score`: `if <classifier>: return _score_codes(...)` then `return
    _score_values(...)`, providers/python/member_tree_boundary_door.mojo: a classifier takes the typed count, a
    regressor the by-name R^2, and the source does not say which class this row is); None otherwise (lane TOOL2)."""
    if PATH_BYNAME_RE.search(body):
        return "owed", "%s:branch" % path
    frontier = [(path, body)]
    seen = set()
    for _ in range(BYNAME_DEPTH):  # glue: a fixed call depth from one door branch
        nxt = []
        for p, t in frontier:
            for c in _calls(t):
                r = _resolve(repo, p, c)
                if r is None or r[0] == "core" or r[1:] in seen:
                    continue
                seen.add(r[1:])
                b = _strip_caller_arms(_body(repo, r[1], r[2]))
                if PATH_BYNAME_RE.search(b):
                    depths = {_indent(l) for l in t.splitlines() if l.lstrip().startswith("return ")}
                    if len(depths) > 1:
                        return "untraced", "a by-name metric call at %s:%s on one of two return paths" % (r[1], r[2])
                    return "owed", "%s:%s" % (r[1], r[2])
                nxt.append((r[1], b))
        frontier = nxt
    return None


#: The archive format tags of the class whose method is being read (THE FORMAT ARMS; set by `method_door`).
_FORMATS = [set()]
#: A format arm's test: `fmt == "<tag>"`, `fmt.startswith("<prefix>")`, or membership in a context table
#: (`py_contains(py_item(context, nk[].k_host_archive_forest_formats), fmt)`).
FORMAT_TEST_RE = re.compile(r'==\s*"([\w.\-]+)"|\.startswith\(\s*"([\w.\-]+)"\s*\)'
                            r'|py_contains\(\s*py_item\(\s*\w+\s*,\s*\w+\[\]\.k_(\w+)\s*\)\s*,\s*\w+\s*\)')
#: A builder in a format arm: the arm assigns a call's result to the build's result (`result.value =
#: host_archive_kmeans(...)`, `model = host_archive_umap(...)`); a declaration (`var holder = ...`) is no builder.
BUILDER_RE = re.compile(r"^\s*(?!var\s)[\w.]+\s*=\s*(\w+)\s*\(")


def _typed_reader(repo, path, name, depth=2):
    """Whether the builder `name` (called in `path`) reads the saved members as TYPED VALUES (lane TOOL3): one of its
    parameters has a type defined in a Python-free module (`members: List[NativeArchiveDecoded]`, core/
    native_archive_read.mojo) and it passes that parameter to a function of a Python-free module (`plan =
    native_archive_kmeans_plan(members, ...)`, core/native_archive_reader.mojo), itself or through a builder it calls
    with that parameter (`depth` levels). A builder that takes only Python objects (`arrays: PythonObject`, the dict
    of every published member, then `_archive_exact(arrays, "meta", ...)` and `Float64(py=...)` reads) is not one."""
    r = _resolve(repo, path, name)
    if r is None:
        return False
    if r[0] == "core":
        return True
    f, fn = r[1], r[2]
    lines, _, defs, _ = _mojo(repo, f)
    for s, e in defs.get(fn, ()):
        k = s
        while k < e - 1 and not _code(lines[k]).endswith(":"):  # glue: the signature's lines
            k += 1
        sig = " ".join(_code(lines[x]) for x in range(s, k + 1))
        typed = set()
        for p, t in re.findall(r"(\w+)\s*:\s*([A-Za-z_][\w\[\], ]*?)\s*(?=[,)=])", sig):
            for w in re.findall(r"[A-Za-z_]\w*", t):
                rw = _resolve(repo, f, w)
                if rw is not None and rw[0] == "core":
                    typed.add(p)
        if not typed:
            continue
        pat = re.compile(r"\b(?:%s)\b" % "|".join(re.escape(p) for p in sorted(typed)))
        for x in range(k + 1, e):  # glue: one builder's lines
            code = _code(lines[x])
            if not pat.search(code):
                continue
            for c in _calls(code):
                rc = _resolve(repo, f, c)
                if rc is None:
                    continue
                if rc[0] == "core" or (depth > 1 and rc[2] != fn and _typed_reader(repo, f, c, depth - 1)):
                    return True
    return False


def _format_verdict(repo, path, body):
    """THE FORMAT ARMS (lane TOOL3; lane ARCH's typed saved-model reader, pyout-w6-ARCH-RESULT.md): a `load` or
    `from_file` door reaches ONE composition branch that serves every saved format (bindings/
    classical_composition_door.mojo -> host_archive_build -> host_archive_select_pack), and the format decides the
    work. Within MEMBER_DEPTH calls of the branch, the arms that test one of the class's format tags (THE SAVED
    FORMATS) are read; every builder such an arm assigns (`result.value = host_archive_kmeans(...)`) must be a TYPED
    READER (`_typed_reader`: typed saved members handed to the Python-free reader). (True, how) when every arm's
    builder is one, (False, why) at the first that is not (an old builder reading the dict of published members),
    None when the class has no format tag, no arm tests one, or a tag of the class has no builder arm."""
    tags = _FORMATS[0]
    if not tags:
        return None
    reached, _ = _follow(repo, path, body, MEMBER_DEPTH)
    arms = []
    covered = set()
    for f, fn, text in [(path, None, body)] + [(f, n, None) for f, n, _ in reached]:
        # the arms are read in the function's own text: a format arm may read `context` (`not
        # _host_archive_untyped_tag(fmt, context)`), which the caller-arm filter would drop
        ls = (text if fn is None else _body(repo, f, fn)).splitlines()
        for i, l in enumerate(ls):
            s = l.lstrip()
            if not s.startswith(("if ", "elif ", "if(", "elif(")):
                continue
            header, k = l, i
            while not header.rstrip().endswith(":") and k + 1 < len(ls) and k < i + 5:  # glue: a header's lines
                k += 1
                header += " " + ls[k].strip()
            hit = set()
            for m in FORMAT_TEST_RE.finditer(header):
                if m.group(1):
                    hit |= {m.group(1)} & tags
                elif m.group(2):
                    hit |= {t for t in tags if t.startswith(m.group(2))}
                elif m.group(3):
                    hit |= TABLE_TAGS.get(m.group(3), set()) & tags
            if not hit:
                continue
            block = []
            for b in ls[k + 1:]:  # glue: the arm's own lines
                if b.strip() and _indent(b) <= _indent(l):
                    break
                block.append(b)
            builders = [m.group(1) for m in (BUILDER_RE.match(b) for b in block) if m]
            if builders:
                arms.append((f, fn, builders))
                covered |= hit
    # a tag no arm tests falls to the shared refusal (`native host archive schema has not been implemented`)
    if not arms:
        return None
    for f, fn, builders in arms:
        for b in builders:
            if not _typed_reader(repo, f, b):
                return False, "the saved format's builder %s:%s reads the published members as Python objects " \
                              "(no typed reader; format arm in %s)" % (f, b, fn)
    return True, "typed reader (%s)" % ",".join(sorted({"%s:%s" % (f, b) for f, _, bs in arms for b in bs}))


#: What a door that only SEQUENCES TYPED CALLS never does (`_typed_calls`): a float read of an ELEMENT of a Python
#: container (`Float64(py=values[0])`: arithmetic on data starts there; a scalar parameter's coercion, `Float64(py=
#: family_call(b.float, p))`, is UNPACK), a Python object's method called by name (`py_call(py_attr(...))`, a nested
#: estimator's `estimator_call`), a compiled export called by name with boxed values (`py_call_typed(entry, ...)`,
#: `entry_ref_call(...)`, `py_call(<x>entry, ...)`, the by-name metric call `py_call(py_item(metrics, ...))`).
#: A definition line (`def msel_estimator_call(`) is no call; a builtin type's method (`py_call(py_attr(py_type(
#: Python.list()), "copy"), value)`: a list copy) is PACK.
UNTYPED_WORK_RE = re.compile(r"\bFloat(?:64|32)\(\s*py\s*=\s*[\w.]+\[|\bpy_call\(\s*py_attr\((?!\s*(?:py_type\(|b\.|b\[\]))"
                             r"|(?<![\w.])(?<!def )\w*estimator_call\(|\bentry_ref_call\("
                             # (a mode or vendor read-back, `py_call_typed(mode_entry)`, is no crossing: BYNAME_RES)
                             r"|\bpy_call(?:_typed)?\(\s*(?!(?:mode|vendor)_entry\b)\w*entry\b"
                             r"|\bpy_call(?:_typed)?\(\s*py_item\(\s*metrics\s*,")


#: (lane TOOL3) a call of ANOTHER estimator's public operation through its connected plan (`msel_estimator_call(best,
#: method, (X,))`, bindings/msel_estimator_native_door.mojo; `prep_estimator_call(est, "fit", ...)`,
#: bindings/prep_native_estimator_door.mojo): that estimator's own door, counted on its own row
ESTIMATOR_CALL_RE = re.compile(r"(?<![\w.])(?<!def )(\w*estimator_call)\(")


def _composition(repo, path, body):
    """ADAPTER COMPOSITION (orchestrator standard, wave 6, lane TOOL3: "a class whose door only sequences calls to
    OTHER estimators' public operations and makes typed calls for its own arithmetic is CONVERTED"; Bagging /
    AdaBoost settled so, pyout-w6-FW-TB-RESULT.md; the searches and RFE read so by lane MSL,
    pyout-w6-MSL-RESULT.md:165-183). Both halves, read from the source: (1) the branch, within MEMBER_DEPTH calls,
    calls another estimator's public operation (ESTIMATOR_CALL_RE), whose own door is not entered (it is that
    estimator's row); (2) everything else it reaches does no untyped work (UNTYPED_WORK_RE without the estimator
    call). 'composition (n typed calls)' or None."""
    seen, frontier, texts, driven, called = set(), [(path, body)], [body], False, set()
    for _ in range(MEMBER_DEPTH):  # glue: a fixed call depth from one door branch
        nxt = []
        for p, t in frontier:
            if ESTIMATOR_CALL_RE.search(t):
                driven = True
            stop = set(ESTIMATOR_CALL_RE.findall(t))
            for c in _calls(t):
                if c in stop:
                    continue
                r = _resolve(repo, p, c)
                if r is None:
                    continue
                if r[0] == "core":
                    called.add(r[1:])
                    continue
                if r[1:] in seen or r[1] in SANCTIONED_FILES:
                    continue
                seen.add(r[1:])
                b = _strip_caller_arms(_body(repo, r[1], r[2]))
                texts.append(b)
                nxt.append((r[1], b))
        frontier = nxt
    # (lane TOOL3, wave 7b) the last level's bodies are in `texts` (read for untyped work) but the loop above tests
    # only the bodies it expands: an estimator call MEMBER_DEPTH calls down (RFE's clone of its estimator,
    # `_msel_set_params_one`'s `msel_estimator_call(model, "set_params", ...)`) went unseen while the same depth's
    # typed run counted; the docstring's "within MEMBER_DEPTH calls" is every body in `texts`
    driven = driven or any(ESTIMATOR_CALL_RE.search(t) for _, t in frontier)
    if not driven:
        return None
    for t in texts:
        for line in t.splitlines():
            if UNTYPED_WORK_RE.search(ESTIMATOR_CALL_RE.sub("", line)):
                return None
    return "composition (%d typed calls)" % len(called)


def _typed_calls(repo, path, body, far):
    """SEVERAL TYPED CALLS (orchestrator decision, wave 6, lane TOOL3: "a door that makes SEVERAL typed calls into
    Python-free code is an adapter; 'one typed call' is not read literally"; LogisticRegression's fit: label
    encoding, class-weight rows, a weight multiply, then the member, bindings/logistic_native_door.mojo:183-220):
    'typed calls (n)' when the branch and the door functions it reaches within MEMBER_DEPTH calls (`far`) call
    functions of Python-free modules (n distinct ones) and do no other native work (UNTYPED_WORK_RE); None
    otherwise. Python objects handled around the calls are UNPACK / PACK. Limit (stated, never hidden): computation
    on Python objects with no float read is not seen here either."""
    if UNTYPED_WORK_RE.search(body) or any(UNTYPED_WORK_RE.search(b) for _, _, b in far):
        return _composition(repo, path, body)
    called = set()
    for p, t in [(path, body)] + [(f, b) for f, _, b in far]:
        for c in _calls(t):
            r = _resolve(repo, p, c)
            if r is not None and r[0] == "core":
                called.add(r[1:])
    return "typed calls (%d)" % len(called) if called else None


def _branch_verdict(repo, path, pre, body, refusal):
    """(True, how) or (False, why) of one dispatching branch under THE DOOR TEST (see the comment above
    MEMBER_DEPTH): refusal, member, stateless or pack, and no record outside the member. Lane TOOL (the refusal /
    member / stateless arms are audit lane A3e's)."""
    if refusal:
        return True, "refusal"
    body = _strip_caller_arms(body)
    record = _side_record(repo, path, pre, body)
    reached, _ = _follow(repo, path, body, MEMBER_DEPTH)
    byname = _byname_path(repo, path, body)
    if byname is not None:
        if byname[0] == "owed":
            # (lane TOOL2) a metric export fetched from the score image's table and called with boxed values
            return False, "a by-name metric call (boxed values) at %s" % byname[1]
        return None, byname[1]
    # (lane TOOL3) THE FORMAT ARMS: a saved-model load is decided by the arms of its class's formats
    formats = _format_verdict(repo, path, body) if _FORMATS[0] else None
    if formats is not None and not formats[0]:
        return False, formats[1]
    if formats is not None:
        how = formats[1]
    elif "member_call(" in body or any("member_call(" in b for _, _, b in reached):
        how = "member"
    else:
        near, core = _follow(repo, path, body, 2)
        far, _ = _follow(repo, path, body, MEMBER_DEPTH, SANCTIONED_FILES)
        if core:
            how = "stateless"
        elif (not NATIVE_WORK_RE.search(body) and not any(NATIVE_WORK_RE.search(b) for _, _, b in far)
              and len(far) <= PACK_MAX):
            how = "pack(%d)" % len(far)
        elif _typed_calls(repo, path, body, far):
            how = _typed_calls(repo, path, body, far)
        else:
            return False, "native work in the door (no member call, no Python-free call within two calls), %s" % path
    if record is not None:
        return False, "%s, but a record outside the member at %s" % (how, record)
    return True, how


def _foreign_kind(repo, path, body):
    """ANOTHER KIND'S BRANCH (lane TOOL3): whether a branch, on this kind's path through it, calls a function that
    dispatches on the family's kind (`if kind == "sc_rowtotal": ...`, bindings/prep_scprep_native_door.mojo
    `_transform`) with no arm for the class's kind, so that for this class it only reaches its closing `raise`
    (`scprep_dispatch`'s transform branch is the count-data kinds' path, never Binarizer's: its caller tests
    `kind.startswith("sc_")`, which THE KIND FILTER does not read). Such a branch is not the class's door."""
    # every line of the branch that stays on this kind's path (another kind's arms stripped): a call there of a
    # dispatcher with no arm for this kind can only raise for this class
    lines = _strip_caller_arms(body).splitlines() if _KIND[0] is not None else []
    for line in lines:
        for c in _calls(line):
            r = _resolve(repo, path, c)
            if r is None or r[0] != "def":
                continue
            raw = _body(repo, r[1], r[2])
            arms = [m.group(1) for m in (KIND_ARM_RE.match(l) for l in raw.splitlines()) if m]
            if not arms or _KIND[0] in arms or not set(arms) <= KIND_VALUES:
                continue
            text = _strip_caller_arms(raw).splitlines()
            head = next((i for i, l in enumerate(text) if l.rstrip().endswith(":")), 0)  # the signature's end
            rest = [l.strip() for l in text[head + 1:] if l.strip() and not l.lstrip().startswith(('"""', "'''"))]
            if rest and all(l.startswith("raise ") for l in rest):
                return True
    return False


def _adapter_verdict(repo, files, ops, kind=None):
    """THE DOOR TEST of one method (lane TOOL; first form audit lane A3e): ("ok", how) when every dispatching branch
    of `ops` in the door `files` passes `_branch_verdict`; ("owed", why) when one fails; ("untraced", why) when no
    branch dispatches the operation and no single testing function stands in for one (the source does not show
    the door, so the tool does not guess)."""
    working = 0
    how = set()
    unsettled = None
    for path in sorted(files):
        for pre, body, refusal, ends in _dispatch_sites(repo, path, ops, kind):
            if not ends or not _calls(body):
                continue
            if _foreign_kind(repo, path, body):
                continue  # (lane TOOL3) another kind's branch
            ok, why = _branch_verdict(repo, path, pre, body, refusal)
            if ok is None:
                unsettled = why  # (lane TOOL2) the source does not settle this branch
                continue
            if not ok:
                return "owed", why
            how.add(why)
            # (lane TOOL2) a refusal alone does not show where the operation runs: it passes, but it is not the
            # operation's door (a range refusal `if operation < A or operation > B: raise` names its ends)
            if refusal != "range":
                working += 1
    if not working:
        # no `if` dispatches it: exactly one function of the traced doors that tests it is read whole
        testing = [(path, name, body) for path in sorted(files) for name, body in _testing_functions(repo, path, ops)]
        if not testing:
            # (lane TOOL2) THE SELECTOR: one function of the traced doors tests the operation only to choose words
            # for a shared call further on (providers/python/member_xdecomp_boundary_door.mojo `mcd_public_query`:
            # `elif operation == MCD_OPN_DECISION_FUNCTION: op = MEMBER_OP_DECISION`, then one member call): no
            # branch of it ends, so it is read whole, without the arms that test one other operation
            testing = [(path, name, body) for path in sorted(files)
                       for name, body in _testing_functions(repo, path, ops, None)]
        if len(testing) == 1:
            path, name, body = testing[0]
            ok, why = _branch_verdict(repo, path, "", body, False)
            if ok is None:
                return "untraced", why
            return ("ok", why + " (whole %s:%s)" % (path, name)) if ok else ("owed", why)
        return "untraced", unsettled or "no dispatching branch (%d testing functions)" % len(testing)
    if unsettled:
        return "untraced", unsettled
    return "ok", "+".join(sorted(how))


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
            found = method_operations(_base_of(key, b, cands), method, classes, by_name, method_ops, seen)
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


#: Filled by `surface`: one row per public method of a member class (name, method, rule, state, how, L10 served).
METHOD_ROWS = []
#: Filled by `method_door` (lane TOOL2): {(class, method): (defining file:class.method, candidates, door files)}.
METHOD_TRACE = {}


def method_door(repo, key, method, classes, by_name, doors, by_entry, module_cache):
    """THE DOOR TEST of one public method of a member class (lane TOOL, wave 6; the standard is the comment above
    MEMBER_DEPTH): ("ok", how), ("owed", why) or ("untraced", why). The method's own native-call candidates name its
    door files (the doors dispatching those operations, or the doors behind the registered entries they name); a
    by-name crossing there is owed; the branches dispatching the operations are read by `_adapter_verdict`."""
    owner = _method_owner(key, method, classes, by_name)
    if owner is None:
        return "untraced", "no parsed definition"
    mc = set(METHOD_CANDS.get(owner, set()))
    # (lane TOOL3) an operation no door names: its code range, code arithmetic or renamed word (`_late_doors`);
    # an operation a Python-free translation maps to another: that one's branches too (TRANSLATIONS)
    for c in sorted(mc):
        if c not in by_entry:
            mc |= _late_doors(c, doors, lambda p: BYNAME.get(p, ()))
        mc |= TRANSLATIONS.get(c, set())
    traced = _trace(repo, owner[0], mc, doors, by_entry, module_cache, False)
    # (lane TOOL2) what the door test read, for `--trace NAME`: the defining method, its candidates, the door files
    METHOD_TRACE[(key[1], method)] = ("%s:%s.%s" % owner, sorted(mc), sorted(traced))
    if not traced:
        return "untraced", "no door traced from %s" % owner[0]
    # a generic operation name ("fit", "score") is dispatched by many families' doors: the class's are those behind
    # the compiled entries its Python module connects, when any of them dispatches it (THE SCORE RULE's
    # `module_doors`, audit lane ASC)
    module_doors = set()
    for entry in module_entries(repo, owner[0], by_entry, module_cache):
        module_doors |= set(by_entry[entry])
    if set(traced) & module_doors:
        traced = {f: s for f, s in traced.items() if f in module_doors}
    METHOD_TRACE[(key[1], method)] = ("%s:%s.%s" % owner, sorted(mc), sorted(traced))
    verdict, files = _verdict(traced)
    if verdict != "NATIVE-DOOR":
        return "owed", files
    _KIND[0] = CLASS_KIND.get(key)
    ops = {c for c in mc if c in doors}
    _OPS[0] = ops
    # (lane TOOL3) THE SAVED FORMATS of the class and its bases (a subclass loads its base's file), read for the
    # methods that build a model from a saved file: `load` (IMPORT) and a classmethod constructor (`from_file`)
    if method == "load" or owner in CLASSMETHODS:
        _FORMATS[0] = set(CLASS_FORMATS.get(key[1], ())).union(
            *[CLASS_FORMATS.get(b, set()) for b in class_bases(key, classes, by_name)])
    try:
        whole = [ENTRY_FN[c] for c in sorted(mc) if c in ENTRY_FN and c not in doors]
        if not ops and len(whole) == 1:
            # (lane TOOL2) THE ONE-OPERATION ENTRY: the method calls a compiled entry that serves it alone (no
            # operation word: `standard_scaler_fit_native` -> bindings/scaler_native_door.mojo `scaler_fit_c`); that
            # entry's body is the branch
            path, fn = whole[0]
            if fn in _mojo(repo, path)[2]:
                ok, why = _branch_verdict(repo, path, "", _body(repo, path, fn), False)
                return ("untraced" if ok is None else "ok" if ok else "owed"), why + " (entry %s:%s)" % (path, fn)
        return _adapter_verdict(repo, traced, ops, _KIND[0])
    finally:
        _KIND[0] = None
        _OPS[0] = set()
        _FORMATS[0] = set()


# ---------------------------------------------------------------- a `score` run by the door over the member
# THE SCORE RULE (orchestrator rule, wave 6; written by audit lane ASC at 1cdc40f92e, brought onto the current
# `method_ops` shape by lane TOOL): a member class whose member publishes no SCORE has its `score` counted as
# converted when the source shows, at every door site that runs it, the member's PREDICT followed by one typed
# metric-entry call (then PACK). Read from the source, never from a list of classes:
#   * member PREDICT: a Mojo function whose body names `MEMBER_OP_PREDICT`, or calls (resolved by name in its own
#     file, else through its `from <module> import` lines) a function that does, a few calls deep;
#   * a typed metric-entry call: a function whose body names a metrics entry DEFINED in core (`def
#     metrics_<x>_entry_v1` in core/metrics_*_entry.mojo, `def metrics_r2_entry` of the R^2 table in
#     core/metrics_entry_table.mojo), or calls one that does, a few calls deep;
#   * the door sites: in the door files that dispatch the operations of the class's fit, predict and score (its
#     Python methods' native-call candidates, inherited ones included), each `if` / `elif` whose condition names the
#     score's operation and whose block reaches a PREDICT or a metric function. Every such site must show PREDICT
#     before the metric call (two calls in the block in that order, or one called function whose body has them in
#     that order); none may show only one of them. A class whose door predicts through its own program (no member
#     PREDICT) stays "missing score".
MEMBER_PREDICT_RE = re.compile(r"\bMEMBER_OP_PREDICT\b(?!_)")
METRIC_ENTRY_NAME_RE = re.compile(r"\bmetrics_\w+_entry(?:_v1)?\b")
METRIC_ENTRY_DEF_RE = re.compile(r"^def (metrics_\w+_entry(?:_v1)?)\s*[\[(]", re.M)
FN_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
FROM_IMPORT_RE = re.compile(r"^from ([\w.]+) import (?:\(([^)]*)\)|([^\n]*))", re.M)
FUNC_DIRS = ("bindings/", "providers/", "core/")
NOT_CALLS = {"if", "elif", "while", "for", "return", "and", "or", "not", "in", "def", "raise", "with", "print",
             "String", "Int", "Float64", "Float32", "Bool", "List", "Error", "PythonObject", "Python", "len",
             "range", "min", "max", "Optional", "Array", "UInt64", "UInt32", "Int32", "Int64"}


def scan_functions(path):
    """(path, {imported name: module}, [(name, def line, [(line, called name)], first member-PREDICT line or -1,
    [(line, metrics entry name)])]) of one Mojo file's top-level functions (a definition ends at the next line
    that starts in column 0 and is no comment or closing bracket). Part of THE SCORE RULE (audit lane ASC)."""
    text = read(path)
    imports = {}
    for m in FROM_IMPORT_RE.finditer(text):
        names = m.group(2) if m.group(2) is not None else m.group(3)
        for item in names.replace("\n", " ").split(","):
            item = item.split("#", 1)[0].strip()
            if not item:
                continue
            parts = item.split()
            imports[parts[-1]] = (m.group(1), parts[0])
    lines = text.splitlines()
    out = []
    i = 0
    while i < len(lines):
        m = re.match(r"def (\w+)\s*[\[(]", lines[i])
        if not m:
            i += 1
            continue
        j = i + 1
        while j < len(lines):
            s = lines[j]
            if s and not s[0].isspace() and not s.startswith(("#", ")", "]")):
                break
            j += 1
        calls, entries, predict = [], [], -1
        for k in range(i, j):
            code = lines[k].split("#", 1)[0]
            if k == i:
                code = code[m.end():]
            for c in FN_CALL_RE.finditer(code):
                if c.group(1) not in NOT_CALLS:
                    calls.append((k + 1, c.group(1)))
            for e in METRIC_ENTRY_NAME_RE.finditer(code):
                entries.append((k + 1, e.group(0)))
            if predict < 0 and MEMBER_PREDICT_RE.search(code):
                predict = k + 1
        out.append((m.group(1), i + 1, calls, predict, entries))
        i = j
    return path, imports, out


def function_index(repo, files):
    """{(file, function): summary} and {file: imports} of the Mojo functions under FUNC_DIRS, split over the host's
    cores as the file scan is. Part of THE SCORE RULE (audit lane ASC)."""
    want = [f for f in files if f.startswith(FUNC_DIRS)]
    workers = max(1, os.cpu_count() or 1)
    chunk = max(1, len(want) // (workers * 8))
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            scanned = list(pool.map(scan_functions, want, chunksize=chunk))
    finally:
        os.chdir(cwd)
    funcs, imports = {}, {}
    for path, imp, fns in scanned:
        imports[path] = imp
        for name, line, calls, predict, entries in fns:
            funcs.setdefault((path, name), (line, calls, predict, entries))
    return funcs, imports


def _fn_resolve(path, name, funcs, imports):
    """The (file, function) a call of `name` in `path` reaches: its own file's, else the module it imports it from.
    Part of THE SCORE RULE (audit lane ASC)."""
    if (path, name) in funcs:
        return (path, name)
    got = imports.get(path, {}).get(name)
    if got is None:
        return None
    key = (got[0].replace(".", "/") + ".mojo", got[1])
    return key if key in funcs else None


def score_door_sets(repo, funcs, imports):
    """(member-PREDICT functions, typed-metric functions, resolved calls, metrics entries defined in core): the sets
    THE SCORE RULE reads, each closed over calls a few levels deep (fixed rounds: the closure is over the index, not
    a search). Audit lane ASC."""
    entry_defs = set()
    for f in os.listdir(os.path.join(repo, "core")):
        if f.startswith("metrics_") and f.endswith((".mojo",)):
            entry_defs |= set(METRIC_ENTRY_DEF_RE.findall(read(os.path.join(repo, "core", f))))
    predict = {k for k, v in funcs.items() if v[2] >= 0}
    metric = {k for k, v in funcs.items() if any(e in entry_defs and e != k[1] for _, e in v[3])}
    resolved = {k: [(line, _fn_resolve(k[0], c, funcs, imports)) for line, c in v[1]] for k, v in funcs.items()}
    for rounds, found in ((4, predict), (6, metric)):
        for _ in range(rounds):
            grow = {k for k, calls in resolved.items() if k not in found and any(r in found for _, r in calls)}
            if not grow:
                break
            found |= grow
    return predict, metric, resolved, entry_defs


def _ordered(key, funcs, resolved, predict, metric, entry_defs):
    """Whether a function's body shows member PREDICT (the operation, or a call reaching it) before a typed
    metric-entry call (an entry, or a call reaching one). Part of THE SCORE RULE (audit lane ASC)."""
    line, calls, pline, entries = funcs[key]
    p = [pline] if pline >= 0 else []
    p += [ln for ln, r in resolved[key] if r in predict and r != key]
    t = [ln for ln, e in entries if e in entry_defs]
    t += [ln for ln, r in resolved[key] if r in metric and r != key]
    return bool(p) and bool(t) and min(p) < max(t)


def score_by_door(repo, ops_of, doors, funcs, imports, sets, module_doors):
    """THE SCORE RULE (orchestrator: member predict followed by ONE typed metric-entry call and PACK is a converted
    `score`; written by audit lane ASC, wave 6): '<door file>:<line>' of the first door site when the class's
    `score` (native-call candidates `ops_of("score")`) is member PREDICT then one typed metric-entry call at every
    site that runs it, else None. `module_doors`: the door files behind the compiled entries the class's Python
    module connects; a generic operation name ("score") is dispatched by many families' doors, so the class's are
    those, when any is."""
    score_ops = ops_of("score")
    if not score_ops:
        return None
    files = None
    for method in ("fit", "predict", "score"):
        mo = ops_of(method)
        if not mo:
            continue
        fs = set()
        for o in mo:
            fs |= set(doors.get(o, {}))
        files = fs if files is None else files & fs
    if not files:
        return None
    if files & module_doors:
        files = files & module_doors
    predict, metric, resolved, entry_defs = sets
    first, ok = None, True
    for f in sorted(files):
        lines = read(os.path.join(repo, f)).splitlines()
        tokens = [re.compile(r'==\s*"%s"' % re.escape(o)) for o in score_ops]
        tokens += [re.compile(r"_OPN_%s\b" % re.escape(o.upper())) for o in score_ops]
        for k, text in enumerate(lines):
            code = text.split("#", 1)[0]
            if not any(t.search(code) for t in tokens):
                continue
            # the `if` / `elif` statement this condition line belongs to (a condition may span a few lines)
            s = k
            while s >= 0 and k - s <= 4 and not lines[s].lstrip().startswith(("if ", "elif ", "if(", "elif(")):
                if s != k and lines[s].split("#", 1)[0].rstrip().endswith(":"):
                    s = -1
                    break
                s -= 1
            if s < 0 or k - s > 4 or not lines[s].lstrip().startswith(("if ", "elif ", "if(", "elif(")):
                continue
            e = k
            while e < len(lines) and not lines[e].split("#", 1)[0].rstrip().endswith(":"):
                e += 1
            indent = len(lines[s]) - len(lines[s].lstrip())
            block = []
            for b in range(e + 1, len(lines)):
                t = lines[b]
                if t.strip() and len(t) - len(t.lstrip()) <= indent:
                    break
                block.append((b + 1, t.split("#", 1)[0]))
            calls = []
            seen_predict = -1
            for ln, code_b in block:
                if seen_predict < 0 and MEMBER_PREDICT_RE.search(code_b):
                    seen_predict = ln
                for c in FN_CALL_RE.finditer(code_b):
                    r = _fn_resolve(f, c.group(1), funcs, imports)
                    if r is not None:
                        calls.append((ln, r))
            p_lines = ([seen_predict] if seen_predict >= 0 else []) + [ln for ln, r in calls if r in predict]
            t_lines = [ln for ln, r in calls if r in metric]
            if not p_lines and not t_lines:
                continue  # a check before the run (labels, fitted state), not the score's run
            good = (bool(p_lines) and bool(t_lines) and min(p_lines) < max(t_lines)) or any(
                r in predict and r in metric and _ordered(r, funcs, resolved, predict, metric, entry_defs)
                for _, r in calls)
            if not good:
                ok = False
            elif first is None:
                first = "%s:%d" % (f, s + 1)
    return first if ok else None


def class_method_cands(key, method, classes, by_name):
    """The native-call candidates (`_member_ops`) of `method` as class `key` resolves it (own definition, else its
    bases', same module first); an empty set when no parsed class defines it. THE SCORE RULE's `ops_of` (ASC's
    `class_method_ops`, now read from METHOD_CANDS, the per-method table lane L3e added)."""
    owner = _method_owner(key, method, classes, by_name)
    return set(METHOD_CANDS.get(owner, set())) if owner is not None else set()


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
            out |= class_bases(_base_of(key, b, cands), classes, by_name, seen)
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
    KIND_VALUES.update(v for k, v in CLASS_KIND.items() if k[1] in by_name)
    doors = door_operations(rows_scanned)
    # (lane L10, wave 6) the operations of a module's ABI-named methods, and those a member boundary door dispatches
    module_mapped = collections.defaultdict(set)
    for (p, _, m), names in method_ops.items():
        if m in METHOD_OP:
            module_mapped[p] |= names
    member_doors = {path for path, *_, links in rows_scanned if links[3]}
    member_door_ops = {op for op, files in doors.items() if any(f in member_doors for f in files)}
    by_entry = entry_doors(rows_scanned)
    score_sets = None  # THE SCORE RULE's function index, built at the first class that needs it
    DOOR_FILES[:] = [r[0] for r in rows_scanned if r[0].startswith(("bindings/", "providers/"))]
    _REPO[0] = repo
    extend_doors(repo, rows_scanned, doors)  # (lane TOOL3) the core predicates and translations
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
                        # A member operation the member does not publish is missing (`score` then gets THE SCORE
                        # RULE below).
                        # (lane TOOL2) a fit_transform / fit_predict needs the member's FIT only: the rest may be
                        # PACK of the published result (SpectralEmbedding.fit_transform returns `embedding_`,
                        # bindings/cfb_spectral_door.mojo:315-322); its door test decides
                        missing = [m for m in public if m in METHOD_OP and any(
                            o not in have for o in (["FIT"] if m in ("fit_transform", "fit_predict") else METHOD_OP[m]))]
                        # (lane TOOL2) a method whose Python body only raises (KernelPCA.inverse_transform:
                        # NotImplementedError, python/mojolearn/_decomp_kernel_pca.py:193-196) is a refusal: nothing
                        # runs, no door is owed
                        refused = [m for m in public if _refusal_method(cands[0], m, classes, by_name)]
                        missing = [m for m in missing if m not in refused]
                        # EVERY other public method (a published member operation, a method with no member
                        # operation, a classmethod constructor such as `from_file`) counts only when its own door
                        # passes THE DOOR TEST (`method_door`; lane TOOL, wave 6, on audit lane A3e's adapter test).
                        # Lane L10's `served_by_member` (the method's operation names are a mapped sibling's or a
                        # member door's) no longer counts a method by itself: it is recorded beside the door's
                        # verdict (--methods) so a reader can compare.
                        uncovered = []
                        untraced = []
                        native = []
                        for m in public:
                            if m in missing:
                                continue
                            if m in refused:
                                METHOD_ROWS.append((name, m, "refusal", "ok", "the Python method only raises", "-"))
                                continue
                            state, how = method_door(repo, cands[0], m, classes, by_name, doors, by_entry,
                                                     module_cache)
                            served = served_by_member(cands[0], m, classes, by_name, method_ops, module_mapped,
                                                      member_door_ops) if m not in METHOD_OP else None
                            METHOD_ROWS.append((name, m, "member-op" if m in METHOD_OP else "no-member-op",
                                                state, how, "-" if served is None else ("served" if served else
                                                                                         "not-served")))
                            if state == "ok":
                                if m not in METHOD_OP:
                                    native.append("%s(%s)" % (m, how))
                            elif state == "owed":
                                uncovered.append("%s(%s)" % (m, how))
                            else:
                                untraced.append("%s(%s)" % (m, how))
                        # A predict-only member (a saved model's class) misses a fit only when the class has one.
                        if predict_only and "fit" in methods:
                            missing.append("fit(predict_only)")
                        if "score" in missing:
                            # THE SCORE RULE (audit lane ASC): the door's score over the member, member PREDICT
                            # then one typed metric entry, PACK
                            if score_sets is None:
                                funcs, imps = function_index(repo, [r[0] for r in rows_scanned])
                                score_sets = (funcs, imps, score_door_sets(repo, funcs, imps))
                            module_doors = set()
                            for entry in module_entries(repo, cands[0][0], by_entry, module_cache):
                                module_doors |= set(by_entry[entry])
                            site = score_by_door(
                                repo, lambda m, k=cands[0]: class_method_cands(k, m, classes, by_name),
                                doors, score_sets[0], score_sets[1], score_sets[2], module_doors)
                            if site is not None:
                                missing.remove("score")
                                native.append("score(member PREDICT + typed metric entry %s)" % site)
                            METHOD_ROWS.append((name, "score", "score-rule", "ok" if site else "owed",
                                                site or "no member SCORE and no member PREDICT + typed metric entry "
                                                "at every door site", "-"))
                        for m in missing:
                            if m != "score":
                                METHOD_ROWS.append((name, m, "member-op", "owed", "the member does not publish it",
                                                    "-"))
                        # owed (missing, or a door that fails the test) -> MEMBER-PARTIAL; else a door the source
                        # does not show -> UNTRACED; else MEMBER-FULL
                        if missing or uncovered:
                            cov = "MEMBER-PARTIAL"
                            detail = "%s; missing %s; door owes %s" % (
                                fam, ",".join(sorted(missing)) or "-", ",".join(sorted(uncovered)) or "-")
                        elif untraced:
                            cov, detail = "UNTRACED", fam
                        else:
                            cov, detail = "MEMBER-FULL", fam
                        if untraced:
                            detail += "; untraced " + ",".join(sorted(untraced))
                        # every method this rule counted, with how its branch passed, on FULL and PARTIAL rows
                        # alike, so a reader can open each one's door (audit lane A3e, wave 6)
                        if native:
                            detail += "; adapter " + ",".join(sorted(native))
        if cov == "NONE" and detail == "-":
            # (lane TOOL) nothing traces it: the source does not settle it, so it is not called owed or converted
            cov, detail = "UNTRACED", "nothing traces it"
        out.append((name, kind, family, cov, detail))
    return out


EXPECTED = "tools/ops/python_out_of_core_status_expected.tsv"


def _owed_methods(cov, detail):
    """The methods a row still owes or cannot settle, from its detail: MEMBER-PARTIAL's missing and failing methods,
    UNTRACED's untraced ones (names only, sorted); '-' when none."""
    out = set()
    for part in detail.split("; "):
        for head in ("missing ", "door owes ", "untraced "):
            if part.startswith(head) and cov in ("MEMBER-PARTIAL", "UNTRACED"):
                for item in re.split(r",(?![^(]*\))", part[len(head):]):
                    item = item.split("(")[0].strip()
                    if item and item != "-":
                        out.add(item)
    return ",".join(sorted(out)) or "-"


def expected_guard(repo, names, write):
    """THE REGRESSION GUARD (lane TOOL, wave 6): `--write-expected` writes EXPECTED (name, status, the methods still
    owed or untraced); `--check` compares the current answer with it and returns 1, printing every changed row, on
    any difference. A lane that converts a name (or changes this tool) runs --write-expected and commits the
    expected file in the same commit, so a row never flips silently."""
    path = os.path.join(repo, EXPECTED)
    current = collections.OrderedDict()
    for name, kind, _, cov, detail in names:
        current[name] = (cov, _owed_methods(cov, detail))
    if write:
        with open(path, "w") as f:
            f.write("# written by tools/ops/python_out_of_core_status.py --write-expected; checked by --check\n")
            f.write("name\tstatus\tmissing\n")
            for name, (cov, missing) in current.items():
                f.write("%s\t%s\t%s\n" % (name, cov, missing))
        print("wrote %s (%d rows)" % (EXPECTED, len(current)))
        return 0
    expected = collections.OrderedDict()
    for line in read(path).splitlines():
        if not line or line.startswith("#") or line.startswith("name\t"):
            continue
        parts = line.split("\t")
        if len(parts) == 3:
            expected[parts[0]] = (parts[1], parts[2])
    changed = []
    for name in list(expected) + [n for n in current if n not in expected]:
        old, new = expected.get(name), current.get(name)
        if old != new:
            changed.append("%s\texpected %s\tnow %s" % (
                name, "%s %s" % old if old else "(absent)", "%s %s" % new if new else "(absent)"))
    if not expected:
        print("check: %s is missing or empty; write it with --write-expected" % EXPECTED)
        return 1
    if changed:
        print("check: %d rows differ from %s (a lane that converts a name runs --write-expected and commits the file "
              "with the conversion)" % (len(changed), EXPECTED))
        for c in changed:
            print(c)
        return 1
    print("check: %d rows as expected" % len(current))
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--names", action="store_true", help="print one row per public name")
    ap.add_argument("--tsv", help="write directories.tsv, families.tsv and names.tsv here")
    ap.add_argument("--methods", action="store_true",
                    help="print one row per public method of a member class: the door test's state and how")
    guard = ap.add_mutually_exclusive_group()
    guard.add_argument("--write-expected", action="store_true",
                       help="write tools/ops/python_out_of_core_status_expected.tsv (name, status, missing methods)")
    guard.add_argument("--check", action="store_true",
                       help="compare with tools/ops/python_out_of_core_status_expected.tsv: rc 1 and the changed rows "
                            "on a difference")
    ap.add_argument("--trace", action="append", default=[], metavar="CLASS",
                    help="print, for each public method of the member class CLASS (repeatable), the method's "
                         "defining definition, its native-call candidates and the door files the door test read")
    args = ap.parse_args(argv)
    repo = os.path.abspath(args.repo)
    import time
    t0 = time.time()
    files = mojo_files(repo)
    rows = resolve_attr_calls(scan(repo, files))
    t1 = time.time()
    dirs = directory_table(rows)
    names = surface(repo, rows)
    if os.environ.get("MOJOLEARN_STATUS_TIMES"):  # (lane TOOL3) where a run's time goes, on stderr
        print("times: scan %.1f s, surface %.1f s" % (t1 - t0, time.time() - t1), file=sys.stderr)
    if args.write_expected or args.check:
        return expected_guard(repo, names, args.write_expected)
    if args.trace:
        states = {(r[0].split(".")[-1], r[1]): (r[3], r[4]) for r in METHOD_ROWS}
        for (cls, method), (owner, mc, traced) in sorted(METHOD_TRACE.items()):
            if cls in args.trace:
                state = states.get((cls, method), ("-", "-"))
                print("%s.%s\t%s\t%s\n  defined %s\n  candidates %s\n  doors %s\n  formats %s" % (
                    cls, method, state[0], state[1], owner, ",".join(mc) or "-", ",".join(traced) or "-",
                    ",".join(sorted(CLASS_FORMATS.get(cls, ()))) or "-"))
        return 0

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
    covs = ["MEMBER-FULL", "MEMBER-PARTIAL", "ENTRY", "NATIVE-DOOR", "NONE", "UNTRACED", "EXCEPTION", "HOLDER", "DATA",
            "ALIAS", "MODULE", "PACKAGE-STATE", "VERIFY", "n/a"]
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
    if args.methods:
        print("\n## per public method of a member class (THE DOOR TEST)\nname\tmethod\trule\tstate\thow\tL10_served")
        for r in METHOD_ROWS:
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
