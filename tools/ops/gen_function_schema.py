#!/usr/bin/env python3
"""THE FUNCTION SCHEMA GENERATOR (lane R2 GEN-3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md section 4).

core/schema/functions/<group>.json is the single source of truth of a public FUNCTION's C form, as core/schema/*.json
is of an estimator's: its named values (the estimator grammar's params: readings, defaults, refusal texts and their
stages), its arrays, its outputs and the core entry it routes to. A file is named by its GROUP (the lane that writes
it); several files may carry one `module`; a public path given twice is refused. This tool reads every file (imports
nothing of the package, compiles nothing) and writes:

    core/function_schema_table.mojo        the table core reads (core/function_schema.mojo, lane R1): one
                                           `SchemaFunction` per function, its params with the estimator table's
                                           fields (tools/ops/gen_member_schema.py `mojo_param`), its arrays and
                                           outputs as aligned lists, its entry (ABI table name, operation, layout)
    capi/mojolearn_functions.h             documentation of each function's keys, arrays and outputs (no symbol per
                                           function: the C caller finds a function once by its public path)
    capi/tests/function_conformance.json   one case per function (spec 4.5): its oracle fixture (or "owes_fixture"),
                                           one refusal with its exact text, the unknown keyword, the data-sized
                                           outputs read through the RESULT handle, the same call twice
    (the manifest's "functions" array is written by tools/ops/gen_member_schema.py, which calls `load_functions`:
    one writer per file, and the schema hash covers the functions)

    python3 tools/ops/gen_function_schema.py            write them
    python3 tools/ops/gen_function_schema.py --check    rc 1 when a file differs from what the JSON gives, a JSON
                                                        breaks rule zero, or a Python signature differs

RULE ZERO (as tools/ops/gen_member_schema.py): every unknown key at every level, every unknown value of an enumerated
key, every unknown {placeholder} and every value of the wrong JSON shape is refused, naming file, function, param /
array / output and key; every problem of every file is collected before the run stops.

THE ENTRY CHECK (spec 4.3): `entry.host` / `entry.device` name "<file>.mojo <function>" (the function exists);
`entry.table` is the `comptime <PREFIX>_ABI = "<table>"` (or `_ABI_NAME`) of that file or of a file it imports from;
the operation is listed by `<PREFIX>_OPERATIONS` (the machine-read "code name ...;" line, or a count) or below
`<PREFIX>_OPERATION_COUNT`; a descriptor layout's int / float / address packs are below `<PREFIX>_INTS` / `_FLOATS` /
`_ADDRESSES`, and no two values pack into one word.

The files are independent units but the outputs are three small files: serial by nature (well under a second).
"""
import argparse
import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FUNCTION_DIR = REPO / "core" / "schema" / "functions"
MOJO_OUT = REPO / "core" / "function_schema_table.mojo"
C_OUT = REPO / "capi" / "mojolearn_functions.h"
CONFORMANCE_OUT = REPO / "capi" / "tests" / "function_conformance.json"

# ---- RULE ZERO: the allow-lists (spec 4.3)

FILE_KEYS = {"module", "functions", "source", "note"}
FUNCTION_KEYS = {"name", "python", "doc", "signature", "devices", "modes", "entry", "arrays", "params", "outputs",
                 "takes_estimator", "fixture", "conformance", "c_pending", "note"}
FUNCTION_REQUIRED = ("name", "python", "doc", "signature", "devices", "modes", "entry", "arrays", "params", "outputs")
ENTRY_KEYS = {"table", "operation", "host", "device", "layout"}
#: the entry's request layout: a descriptor entry's addresses / ints / floats, or the words of a family's RUN request
LAYOUTS = {"descriptor": 0, "words": 1}
#: each layout's pack kinds for a value (params; arrays and outputs pack an address, or a word in the words layout)
PACK_KINDS = {"descriptor": ("int", "float", "address"), "words": ("word",)}
ARRAY_KEYS = {"name", "role", "dtypes", "shape", "optional", "cast", "pack", "rows_int", "cols_int", "doc"}
#: an array's accepted dtypes as a mask: bit = the MEMBER dtype code (core/member_abi.mojo: F32 0, F64 1, I32 2,
#: I64 3); "labels" (any numeric labels the core encodes) bit 8
ARRAY_DTYPE_BITS = {"F32": 0, "F64": 1, "I32": 2, "I64": 3, "labels": 8}
OUTPUT_KEYS = {"name", "kind", "dtype", "shape", "pack", "capacity_int", "doc"}
OUTPUT_DTYPES = ("F32", "F64", "I32", "I64", "labels", "text")
#: spec 4.2: "construct = before any array is read, then after the arrays' shapes, then after their contents"
FUNCTION_STAGES = ("construct", "fit_x", "fit_data")
CONFORMANCE_KEYS = {"refusal", "note"}
REFUSAL_KEYS = {"param", "kind", "value", "text"}
SHAPE_RE = re.compile(r"^\[[a-z0-9_,+*]+\](?: or \[[a-z0-9_,+*]+\])*$")
PYTHON_FILE_RE = re.compile(r"^(bindings/mojolearn/[A-Za-z0-9_/]+\.py)(?: ([A-Za-z_][A-Za-z0-9_]*))?$")
PUBLIC_PATH_RE = re.compile(r"^(mojolearn\.)?([a-z_][a-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*$")
MODULE_RE = re.compile(r"^([a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*)?$")


def member_schema():
    """tools/ops/gen_member_schema.py (the estimator grammar's checks and emitters, its rule-zero problem list)."""
    found = sys.modules.get("gen_member_schema")
    if found is not None:
        return found
    spec = importlib.util.spec_from_file_location("gen_member_schema",
                                                  Path(__file__).resolve().parent / "gen_member_schema.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["gen_member_schema"] = module
    spec.loader.exec_module(module)
    return module


# ---- loading (called by tools/ops/gen_member_schema.py `load_all`, with that module as `gen`)


def load_functions(gen, estimators, abi):
    """Every function of core/schema/functions/*.json, rule zero applied (problems go to `gen`'s list); each
    function dict gains "_module", "_path" (the public path), "_file", "_conds", "_entry" (the entry facts),
    "_manifest" (its manifest entry)."""
    out = []
    if not FUNCTION_DIR.exists():
        return out
    paths = {}
    for path in sorted(FUNCTION_DIR.glob("*.json")):
        doc = gen.parse_json(path)
        where = "functions/" + path.name
        if doc is None or not gen._keys(doc, FILE_KEYS, where):
            continue
        module = doc.get("module")
        if not isinstance(module, str) or not MODULE_RE.match(module):
            gen.problem(where, "module is the public module (\"metrics\", \"linalg_fast\", \"\" the top level)")
            continue
        if not isinstance(doc.get("functions"), list):
            gen.problem(where, "functions is a list")
            continue
        for f in doc["functions"]:
            if not isinstance(f, dict):
                gen.problem(where, "a function is an object")
                continue
            f["_file"] = path.name
            f["_module"] = module
            f["_path"] = (module + "." if module else "") + str(f.get("name"))
            if f["_path"] in paths:
                gen.problem(where, "the public path %s is given twice (also in %s)" % (f["_path"], paths[f["_path"]]))
                continue
            paths[f["_path"]] = path.name
            if check_function(gen, f):
                out.append(f)
    if not gen._PROBLEMS:
        for f in out:
            f["_manifest"] = manifest_function(gen, f, abi)
    return out


def as_estimator(f):
    """The estimator-shaped view of a function the estimator grammar's checks read: its params, its cond list, and a
    name the refusal texts' {estimator} and the text constants use (the public path, so two modules' functions of
    one name keep their texts apart)."""
    return {"name": f.get("name"), "params": f.get("params", []), "_conds": f.setdefault("_conds", []),
            "_file": f.get("_file"), "words": 0}


def check_function(gen, f):
    """Every rule of one function; True when it may be emitted (problems are collected either way)."""
    where = "functions/%s %s" % (f.get("_file"), f.get("_path"))
    if not gen._keys(f, FUNCTION_KEYS | {"_file", "_module", "_path", "_conds"}, where):
        return False
    for key in FUNCTION_REQUIRED:
        if key not in f:
            gen.problem(where, "no %r" % key)
            return False
    ok = True
    if not isinstance(f["name"], str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", f["name"]):
        gen.problem(where, "name is the public name")
        ok = False
    python = f["python"]
    if not isinstance(python, str) or not (PYTHON_FILE_RE.match(python) or PUBLIC_PATH_RE.match(python)):
        gen.problem(where, "python is the defining file (\"bindings/mojolearn/<path>.py\" [def name]) or the public path")
    if not isinstance(f["doc"], str) or not f["doc"]:
        gen.problem(where, "a doc line is required")
    for key, allowed in (("devices", gen.DEVICE_BITS), ("modes", gen.MODE_BITS)):
        v = f[key]
        if not isinstance(v, list) or not v or not set(v) <= set(allowed) or len(set(v)) != len(v):
            gen.problem(where, "%s is a nonempty list of %s" % (key, " / ".join(allowed)))
    if not isinstance(f["params"], list) or not isinstance(f["arrays"], list) or not isinstance(f["outputs"], list):
        gen.problem(where, "params, arrays and outputs are lists")
        return False
    if "c_pending" in f:
        gen.check_text(f["c_pending"], where + " c_pending", as_estimator(f))
    if "note" in f and not isinstance(f["note"], str):
        gen.problem(where, "note is text")
    layout = check_entry(gen, f, where)
    e = as_estimator(f)
    for j, p in enumerate(f["params"]):
        w = "%s param %s" % (where, p.get("name") if isinstance(p, dict) else j)
        if not isinstance(p, dict):
            gen.problem(w, "a param is an object")
            continue
        gen.check_param(e, p, j, w, {"method": None, "params": f["params"], "pending": False,
                                     "pack_kinds": PACK_KINDS.get(layout, ())})
        if p.get("stage") not in FUNCTION_STAGES:
            gen.problem(w, "a function param's stage is %s (spec 4.2: before the arrays, after their shapes, after "
                           "their contents)" % " / ".join(FUNCTION_STAGES))
        if p.get("type") == "hook":
            gen.problem(w, "a function param has no hook (its entry reads the value)")
        if any(isinstance(form, dict) and "fit_flag" in form for form in p.get("forms", []) or []):
            gen.problem(w, "a function param's form has no fit_flag")
        for key in ("pack_also",):
            if key in p:
                gen.problem(w, "%s is an estimator param's (NEW words)" % key)
    for k, a in enumerate(f["arrays"]):
        check_array(gen, f, a, "%s array %s" % (where, a.get("name") if isinstance(a, dict) else k), layout)
    for k, o in enumerate(f["outputs"]):
        check_output(gen, f, o, "%s output %s" % (where, o.get("name") if isinstance(o, dict) else k), layout)
    check_signature_names(gen, f, where)
    takes = any(isinstance(p, dict) and p.get("type") in ("estimator", "estimator_list") for p in f["params"])
    if f.get("takes_estimator", False) is not takes:
        gen.problem(where, "takes_estimator is true exactly when a param reads an estimator (spec 4.3, 3.6)")
    if "fixture" in f:
        fx = f["fixture"]
        if not isinstance(fx, str) or not re.match(r"^checks/oracle_fixtures/[A-Za-z0-9_./-]+$", fx):
            gen.problem(where, "fixture is the oracle fixture's path, checks/oracle_fixtures/<family>/<name>.oracle")
        elif not (REPO / fx).exists():
            gen.problem(where, "fixture %s does not exist (leave \"fixture\" out: the case owes one)" % fx)
    if "conformance" in f:
        check_conformance(gen, f, where)
    check_pack_words(gen, f, where, layout)
    return ok


def check_entry(gen, f, where):
    """The entry object (spec 4.3) and its facts in the entry files; returns the layout name (None on a problem).
    Sets f["_entry"]: {table, operation, layout, host, device, counts}."""
    entry = f["entry"]
    w = where + " entry"
    if not gen._keys(entry, ENTRY_KEYS, w):
        return None
    layout = entry.get("layout")
    if layout not in LAYOUTS:
        gen.problem(w, "layout %r (%s)" % (layout, " | ".join(LAYOUTS)))
        layout = None
    if not isinstance(entry.get("table"), str) or not entry["table"].startswith("mojolearn."):
        gen.problem(w, "table is the entry's ABI name (\"mojolearn.<family>.v<N>\")")
        return layout
    operation = entry.get("operation")
    if not gen._is_int(operation) or operation < 0:
        gen.problem(w, "operation is the entry's operation code")
        return layout
    refs = []
    for side in ("host", "device"):
        if side in entry:
            ref = gen.function_ref(entry[side], w, side)
            if ref is not None:
                refs.append(ref[0])
    if not ("host" in entry or "device" in entry):
        gen.problem(w, "an entry names its host and / or device \"<file>.mojo <function>\"")
    if not refs:
        return layout
    facts = entry_facts(refs, entry["table"])
    if facts is None:
        gen.problem(w, "no `comptime <PREFIX>_ABI = \"%s\"` (or _ABI_NAME) in %s or a file it imports from" % (
            entry["table"], " / ".join(refs)))
        return layout
    ops = facts.get("operations")
    if isinstance(ops, str):
        codes = {int(x.strip().split(" ")[0]) for x in ops.split(";") if re.match(r"^\d+ ", x.strip() + " ")}
        if operation not in codes:
            gen.problem(w, "operation %d is not listed by %s_OPERATIONS" % (operation, facts["prefix"]))
    elif isinstance(ops, int) and operation >= ops:
        gen.problem(w, "operation %d is not below %s's operation count %d" % (operation, facts["prefix"], ops))
    elif ops is None:
        gen.problem(w, "%s declares no _OPERATIONS / _OPERATION_COUNT (docs/plans/PYTHON_OUT_OF_CORE.md \"How a "
                       "family lists its operations\")" % facts["prefix"])
    if layout == "descriptor":
        for what in ("ADDRESSES", "INTS", "FLOATS"):
            if facts.get(what) is None:
                gen.problem(w, "%s declares no %s_%s (a descriptor entry's fixed counts)" % (facts["prefix"],
                                                                                               facts["prefix"], what))
    f["_entry"] = dict(facts, table=entry["table"], operation=operation, layout=layout,
                       host="host" in entry, device="device" in entry)
    return layout


def _imports(path):
    """The repo files a .mojo file imports from (`from a.b import ...` -> a/b.mojo), one level."""
    out = []
    for m in re.finditer(r"^from ([a-z_][a-z0-9_.]*) import", path.read_text(), re.M):
        cand = REPO / (m.group(1).replace(".", "/") + ".mojo")
        if cand.exists():
            out.append(cand)
    return out


def entry_facts(refs, table):
    """{prefix, operations (a "code name;..." text, a count, or None), ADDRESSES, INTS, FLOATS} of the entry whose
    ABI comptime holds `table`, read from the entry files and the files they import from; None when none holds it."""
    files = []
    for rel in refs:
        path = REPO / rel
        if path.exists() and path not in files:
            files.append(path)
            files += [p for p in _imports(path) if p not in files]
    text = "\n".join(p.read_text() for p in files)
    found = re.search(r'^comptime (\w+?)_ABI(?:_NAME)?(?:: \w+)? = "%s"' % re.escape(table), text, re.M)
    if not found:
        return None
    prefix = found.group(1)
    facts = {"prefix": prefix}
    # the counts may carry a shorter prefix (ASTRO_NATIVE_ABI_NAME beside ASTRO_OPERATIONS): drop trailing words
    words = prefix.split("_")
    for n in range(len(words), 0, -1):
        p = "_".join(words[:n])
        ops = re.search(r'^comptime %s_OPERATIONS(?:: \w+)? = "([^"]*)"' % p, text, re.M)
        count = re.search(r"^comptime %s_OPERATION(?:S|_COUNT)(?:: \w+)? = (\d+)" % p, text, re.M)
        if "operations" not in facts and (ops or count):
            facts["operations"] = ops.group(1) if ops else int(count.group(1))
            facts["prefix"] = p
        for what in ("ADDRESSES", "INTS", "FLOATS"):
            got = re.search(r"^comptime %s_%s(?:: \w+)? = (\d+)" % (p, what), text, re.M)
            if got and facts.get(what) is None:
                facts[what] = int(got.group(1))
    facts.setdefault("operations", None)
    for what in ("ADDRESSES", "INTS", "FLOATS"):
        facts.setdefault(what, None)
    return facts


def check_array(gen, f, a, w, layout):
    """One array (spec 4.3): name, role, dtypes, shape, optional, cast; its address pack and the int words that
    receive its rows / columns."""
    if not gen._keys(a, ARRAY_KEYS, w):
        return
    if not isinstance(a.get("name"), str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", a["name"]):
        gen.problem(w, "name is the Python argument's name")
    if not isinstance(a.get("role"), str) or not re.match(r"^[a-z_][a-z0-9_]*$", a["role"]):
        gen.problem(w, "role is a role word (x, y_true, y_pred, labels, weights, data, ...)")
    dtypes = a.get("dtypes")
    if not isinstance(dtypes, list) or not dtypes or not set(dtypes) <= set(ARRAY_DTYPE_BITS) \
            or len(set(dtypes)) != len(dtypes):
        gen.problem(w, "dtypes is a nonempty list of %s" % ", ".join(ARRAY_DTYPE_BITS))
    if not isinstance(a.get("shape"), str) or not SHAPE_RE.match(a["shape"]):
        gen.problem(w, "shape is \"[n]\", \"[n,d]\" or \"[n] or [n,k]\"")
    if "optional" in a and not isinstance(a["optional"], bool):
        gen.problem(w, "optional is true / false")
    if "cast" in a and a["cast"] not in ("F32", "F64", "I32", "I64"):
        gen.problem(w, "cast is the dtype the core casts the array to once (F32 / F64 / I32 / I64)")
    if "doc" in a and not isinstance(a["doc"], str):
        gen.problem(w, "doc is text")
    _value_pack(gen, a, w, layout, ("address",) if layout == "descriptor" else ("word",), required=True)
    for key in ("rows_int", "cols_int"):
        if key in a:
            if layout != "descriptor":
                gen.problem(w, "%s is a descriptor entry's int word" % key)
            elif not gen._is_int(a[key]) or a[key] < 0:
                gen.problem(w, "%s is an int word index" % key)


def check_output(gen, f, o, w, layout):
    """One output (spec 4.3, 4.2): name, kind (scalar to `values`, array to a caller dst sized by the shape rule,
    data to a RESULT handle), dtype, shape (a rule over the input names); an array's address pack and capacity."""
    if not gen._keys(o, OUTPUT_KEYS, w):
        return
    if not isinstance(o.get("name"), str) or not re.match(r"^[a-z_][a-z0-9_]*$", o["name"]):
        gen.problem(w, "name is an identifier")
    kind = o.get("kind")
    if kind not in gen.OUTPUT_KINDS:
        gen.problem(w, "kind %r (%s)" % (kind, " | ".join(gen.OUTPUT_KINDS)))
        return
    if o.get("dtype") not in OUTPUT_DTYPES:
        gen.problem(w, "dtype %r (%s)" % (o.get("dtype"), " ".join(OUTPUT_DTYPES)))
    shape = o.get("shape")
    if kind == "scalar" and shape is not None:
        gen.problem(w, "a scalar output has no shape (it goes to `values`)")
    if kind == "array" and not (isinstance(shape, str) and SHAPE_RE.match(shape)):
        gen.problem(w, "an array output's shape is a rule over the inputs (\"[n]\", \"[k,k]\")")
    if kind == "data" and shape is not None and not (isinstance(shape, str) and SHAPE_RE.match(shape)):
        gen.problem(w, "a data output's shape, when given, is \"[a,b]\"")
    if kind == "array":
        _value_pack(gen, o, w, layout, ("address",) if layout == "descriptor" else ("word",), required=True)
    elif "pack" in o:
        gen.problem(w, "only an array output packs its dst's address")
    if "capacity_int" in o:
        if kind != "array" or layout != "descriptor":
            gen.problem(w, "capacity_int is a descriptor entry's array output's")
        elif not gen._is_int(o["capacity_int"]) or o["capacity_int"] < 0:
            gen.problem(w, "capacity_int is an int word index")
    if "doc" in o and not isinstance(o["doc"], str):
        gen.problem(w, "doc is text")


def _value_pack(gen, x, w, layout, kinds, required):
    pack = x.get("pack")
    if pack is None:
        if required and layout is not None:
            gen.problem(w, "packs its address ({\"%s\": k})" % kinds[0])
        return
    gen.check_pack_object(pack, w + " pack", None, kinds)


def check_signature_names(gen, f, where):
    """The JSON signature names exactly the arrays and the params (one "*" at most: keyword-only after it)."""
    sig = f["signature"]
    if not isinstance(sig, list) or not all(isinstance(x, str) for x in sig):
        gen.problem(where, "signature is the Python signature's names in order (\"*\": keyword-only after it)")
        return
    names = [x for x in sig if x != "*"]
    given = [a.get("name") for a in f["arrays"] if isinstance(a, dict)] + \
            [p.get("name") for p in f["params"] if isinstance(p, dict)]
    if sig.count("*") > 1 or sorted(names) != sorted(str(x) for x in given) or len(set(names)) != len(names):
        gen.problem(where, "signature %s names other values than the arrays and params" % sig)


def check_conformance(gen, f, where):
    c = f["conformance"]
    w = where + " conformance"
    if not gen._keys(c, CONFORMANCE_KEYS, w):
        return
    if "refusal" in c:
        r = c["refusal"]
        if gen._keys(r, REFUSAL_KEYS, w + " refusal"):
            names = [p.get("name") for p in f["params"] if isinstance(p, dict)]
            if r.get("param") not in names:
                gen.problem(w, "refusal.param names a param of the function")
            if r.get("kind") not in ("int", "float", "bool", "str", "None"):
                gen.problem(w, "refusal.kind is int / float / bool / str / None")
            if not isinstance(r.get("text"), str) or not r["text"]:
                gen.problem(w, "refusal.text is the exact refusal (from the Python function's source)")


def check_pack_words(gen, f, where, layout):
    """No two values pack into one request word; a descriptor layout's words are below the entry's counts."""
    facts = f.get("_entry") or {}
    used = {}

    def take(kind, index, who):
        key = (kind, index)
        if key in used:
            gen.problem(where, "%s and %s both pack %s word %d" % (used[key], who, kind, index))
        used[key] = who
        limit = {"address": facts.get("ADDRESSES"), "int": facts.get("INTS"), "float": facts.get("FLOATS")}.get(kind)
        if layout == "descriptor" and limit is not None and gen._is_int(index) and index >= limit:
            gen.problem(where, "%s packs %s word %d; the entry has %d (%s_%s)" % (
                who, kind, index, limit, facts.get("prefix"), {"address": "ADDRESSES", "int": "INTS",
                                                               "float": "FLOATS"}[kind]))
    for p in f["params"]:
        if isinstance(p, dict):
            for kind, index in gen.param_packs(p):
                take(kind, index, "param " + str(p.get("name")))
    for x, what in [(a, "array") for a in f["arrays"]] + [(o, "output") for o in f["outputs"]]:
        if not isinstance(x, dict):
            continue
        pack = x.get("pack")
        if isinstance(pack, dict) and len(pack) == 1:
            kind, index = next(iter(pack.items()))
            take(kind, index, "%s %s" % (what, x.get("name")))
        for key in ("rows_int", "cols_int", "capacity_int"):
            if key in x:
                take("int", x[key], "%s %s %s" % (what, x.get("name"), key))


# ---- the manifest entry (written into capi/mojolearn_api.json "functions" by gen_member_schema.py)


def manifest_function(gen, f, abi):
    """The adapter-facing view of a function (spec 4.5: name, params, arrays, outputs, devices, modes,
    takes_estimator); no text but the docs, no word number."""
    by_name = {p["name"]: p for p in f["params"]}
    arrays = {a["name"]: a for a in f["arrays"]}
    signature = []
    keyword_only = False
    params = []
    for name in f["signature"]:
        if name == "*":
            keyword_only = True
            continue
        if name in by_name:
            params.append(gen.manifest_param(by_name[name], keyword_only))
        signature.append({"name": name, "array": name in arrays, "keyword_only": keyword_only})
    return {"name": f["name"], "module": f["_module"], "path": f["_path"], "doc": f["doc"],
            "devices": list(f["devices"]), "modes": list(f["modes"]), "c_pending": f.get("c_pending"),
            "signature": signature, "params": params,
            "arrays": [{"name": a["name"], "role": a["role"], "dtypes": list(a["dtypes"]), "shape": a["shape"],
                        "optional": bool(a.get("optional"))} for a in f["arrays"]],
            "outputs": [{"name": o["name"], "kind": o["kind"], "dtype": o["dtype"], "shape": o.get("shape")}
                        for o in f["outputs"]],
            "takes_estimator": bool(f.get("takes_estimator")),
            "fixture": f.get("fixture")}


# ---- THE TABLE (core/function_schema_table.mojo)

HEAD = '''# SPDX-License-Identifier: Apache-2.0
# GENERATED by tools/ops/gen_function_schema.py from core/schema/functions/*.json; do not edit (edit the JSON and
# rerun).
"""The function schema table (docs/plans/C_LIBRARY_PASS3_SPEC.md section 4; read by core/function_schema.mojo): one
SchemaFunction per public function, its params in the estimator table's form (core/member_schema_types.mojo), its
arrays and outputs as aligned lists and its entry. Pure data: no state."""
from std.math import inf, nan
from core.member_schema_types import (
    SchemaValue, SchemaParam, SchemaCond, SchemaForm, SchemaGate, SchemaFunction,
%s
)
'''


def array_mask(dtypes):
    out = 0
    for d in dtypes:
        out |= 1 << ARRAY_DTYPE_BITS[d]
    return out


def shape_rank(shape):
    """The largest rank a shape rule names ("[n] or [n,k]": 2); -1 none (a data output known after the call)."""
    if not shape:
        return -1
    return max(len(part.strip("[]").split(",")) for part in shape.split(" or "))


def function_lines(gen, i, f, abi, texts):
    e = dict(as_estimator(f), name="FN_%s_%s" % (f["_module"].replace(".", "_"), f["name"]))
    e["_conds"] = []
    out = ["", "", "def _function_%d() -> SchemaFunction:" % i,
           '    """%s (core/schema/functions/%s)."""' % (f["_path"], f["_file"]),
           "    var e = SchemaFunction(%s, %s)" % (gen.mojo_str(f["name"]), gen.mojo_str(f["_module"])),
           "    e.devices = %d" % gen.mask_of(f["devices"], gen.DEVICE_BITS),
           "    e.modes = %d" % gen.mask_of(f["modes"], gen.MODE_BITS)]
    if "c_pending" in f:
        out.append("    e.c_pending = %s" % texts.add("SCHEMA_TEXT_%s_CPENDING" % gen.c_name(e["name"]), f["c_pending"]))
    entry = f["_entry"]
    out += ["    e.entry_table = %s" % gen.mojo_str(entry["table"]),
            "    e.entry_operation = %d" % entry["operation"],
            "    e.entry_layout = %d" % LAYOUTS[entry["layout"]]]
    if entry["host"]:
        out.append("    e.entry_host = True")
    if entry["device"]:
        out.append("    e.entry_device = True")
    if f.get("takes_estimator"):
        out.append("    e.takes_estimator = True")
    body = []
    for j, p in enumerate(f["params"]):
        body.append("    # %s" % p["name"])
        gen.mojo_param(body, p, "p%d" % j, e, j, texts, "e.params", [])
    for a in f["arrays"]:
        kind, index = next(iter(a["pack"].items()))
        body += ["    e.array_names.append(%s)" % gen.mojo_str(a["name"]),
                 "    e.array_roles.append(%s)" % gen.mojo_str(a["role"]),
                 "    e.array_dtypes.append(%d)" % array_mask(a["dtypes"]),
                 "    e.array_ranks.append(%d)" % shape_rank(a["shape"]),
                 "    e.array_optional.append(%s)" % ("True" if a.get("optional") else "False"),
                 "    e.array_cast.append(%d)" % (abi[a["cast"]] if "cast" in a else -1),
                 "    e.array_pack.append(%d)" % index,
                 "    e.array_rows_int.append(%d)" % a.get("rows_int", -1),
                 "    e.array_cols_int.append(%d)" % a.get("cols_int", -1)]
    for o in f["outputs"]:
        index = next(iter(o["pack"].values())) if "pack" in o else -1
        dtype = {"labels": -1, "text": 5}.get(o["dtype"])
        body += ["    e.output_names.append(%s)" % gen.mojo_str(o["name"]),
                 "    e.output_kinds.append(%d)" % gen.OUTPUT_KINDS[o["kind"]],
                 "    e.output_dtypes.append(%d)" % (abi[o["dtype"]] if dtype is None else dtype),
                 "    e.output_ranks.append(%d)" % (0 if o["kind"] == "scalar" else shape_rank(o.get("shape"))),
                 "    e.output_shapes.append(%s)" % gen.mojo_str(o.get("shape") or ""),
                 "    e.output_pack.append(%d)" % index,
                 "    e.output_capacity_int.append(%d)" % o.get("capacity_int", -1)]
    gen.emit_cond_table(out, e)
    out += body
    out.append("    return e^")
    return out


def path_name(gen, f):
    """The C / Mojo constant suffix of a function's public path ("metrics.r2_score" -> METRICS_R2_SCORE)."""
    return gen._what(f["_path"])


def path_names(gen, functions):
    """Every function's `path_name`, refused when two paths give one name (raises SchemaError)."""
    names = [path_name(gen, f) for f in functions]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise gen.SchemaError("two public paths give one constant name: %s" % twice)
    return names


def mojo_text(gen, functions, abi, digest):
    texts = gen.Texts()
    bodies = []
    for i, f in enumerate(functions):
        bodies += function_lines(gen, i, f, abi, texts)
    out = [HEAD % gen.head_imports(), "comptime FUNCTION_COUNT = %d" % len(functions),
           "# The schema hash (tools/ops/gen_member_schema.py `schema_hash`: the manifest covers the functions).",
           "comptime FUNCTION_SCHEMA_HASH = %d" % digest,
           "# The table index of each function (by its public path)."]
    for i, name in enumerate(path_names(gen, functions)):
        out.append("comptime FUNCTION_INDEX_%s = %d" % (name, i))
    out.append("# Every refusal text, once.")
    for name, text in texts.items.items():
        out.append("comptime %s: StaticString = %s" % (name, gen.mojo_str(text)))
    out += ["", "", "def function_schema_name(index: Int) -> String:",
            '    """The public path of function `index` ("metrics.r2_score"; "" past the end)."""']
    for i, f in enumerate(functions):
        out += ["    if index == %d:" % i, "        return String(%s)" % gen.mojo_str(f["_path"])]
    out += ['    return String("")', "", "", "def function_schema(index: Int) raises -> SchemaFunction:"]
    for i, f in enumerate(functions):
        out += ["    if index == %d:" % i, "        return _function_%d()" % i]
    out.append('    raise Error("mojolearn core: no function " + String(index) + " in the function schema table")')
    out += bodies
    return "\n".join(out) + "\n"


# ---- THE C DOCUMENTATION (capi/mojolearn_functions.h)


def c_text(gen, functions, digest):
    out = ["/* SPDX-License-Identifier: Apache-2.0",
           " * GENERATED by tools/ops/gen_function_schema.py from core/schema/functions/*.json; do not edit.",
           " * The public functions of the C library (docs/plans/C_LIBRARY_PASS3_SPEC.md 4.2): find one ONCE by its",
           " * public path (mojolearn_function_find), then call it with its named values, arrays and outputs as",
           " * documented below. No symbol per function. */",
           "#ifndef MOJOLEARN_FUNCTIONS_H", "#define MOJOLEARN_FUNCTIONS_H", "",
           "#define MOJOLEARN_FUNCTION_COUNT %d" % len(functions),
           "#define MOJOLEARN_FUNCTION_SCHEMA_HASH %dLL" % digest, ""]
    for f, n in zip(functions, path_names(gen, functions)):
        out.append('#define MOJOLEARN_FN_%s "%s"' % (n, f["_path"]))
        out.append("/* %s: %s" % (f["_path"], f["doc"].replace("*/", "* /")))
        if "c_pending" in f:
            out.append(" *   (not served by the C library yet: %s)" % f["c_pending"].replace("*/", "* /"))
        out.append(" *   devices %s, modes %s%s" % (", ".join(f["devices"]), ", ".join(f["modes"]),
                                                   "; takes estimator handles" if f.get("takes_estimator") else ""))
        for a in f["arrays"]:
            out.append(" *   array  %-20s %-10s %s %s%s" % (a["name"], a["role"], "/".join(a["dtypes"]), a["shape"],
                                                          " (optional)" if a.get("optional") else ""))
        for p in f["params"]:
            out.append(" *   value  %-20s %-22s %-9s default %s" % (p["name"], p["type"], p["stage"],
                                                                    json.dumps(p.get("default_number",
                                                                                     p.get("default")))))
        for o in f["outputs"]:
            out.append(" *   output %-20s %-6s %s %s" % (o["name"], o["kind"], o["dtype"], o.get("shape") or ""))
        out.append(" */")
        out.append("")
    out.append("#endif /* MOJOLEARN_FUNCTIONS_H */")
    return "\n".join(out) + "\n"


# ---- THE CONFORMANCE CASES (capi/tests/function_conformance.json; spec 4.5)


def conformance_entry(gen, f):
    """One function's case: its fixture or "owes_fixture" (property checks only: shapes, finiteness, determinism),
    the refusal (the JSON's own, else the first param refusing a kind the generic case can state:
    gen_member_schema.py `refusal_case`), the unknown keyword in Python's words, the data-sized outputs read through
    the RESULT handle, the same call twice."""
    entry = {"function": f["_path"]}
    if "c_pending" in f:
        entry["skip"] = "c_pending"
        return entry
    entry["fixture"] = f.get("fixture")
    entry["owes_fixture"] = "fixture" not in f
    given = (f.get("conformance") or {}).get("refusal")
    if given is not None:
        entry["refusal"] = dict(given)
    else:
        try:
            r = gen.refusal_case(dict(as_estimator(f), name=f["name"]))
            entry["refusal"] = r
        except gen.SchemaError:
            entry["refusal"] = None
    entry["unknown_keyword"] = "TypeError: %s() got an unexpected keyword argument 'bogus'" % f["name"]
    entry["data_outputs"] = [o["name"] for o in f["outputs"] if o["kind"] == "data"]
    entry["twice"] = True
    return entry


def conformance_text(gen, functions, digest):
    out = {"generated": "tools/ops/gen_function_schema.py from core/schema/functions/*.json; do not edit",
           "schema_hash": digest, "functions": [conformance_entry(gen, f) for f in functions]}
    return json.dumps(out, indent=2, ensure_ascii=False) + "\n"


# ---- DEFAULTS CANNOT DRIFT: the Python signatures


def signature_problems(gen, functions):
    """Each function whose `python` names its defining file: the def's argument names, order, keyword-only mark,
    an optional array's default None and each param's default against the JSON. A `python` given as a public path
    is not checked (listed by `unchecked`)."""
    problems = []
    trees = {}
    for f in functions:
        found = PYTHON_FILE_RE.match(f["python"])
        if not found:
            continue
        rel, fn_name = found.group(1), found.group(2) or f["name"]
        path = REPO / rel
        if not path.exists():
            problems.append("%s: python module %s does not exist" % (f["_path"], rel))
            continue
        if rel not in trees:
            trees[rel] = ast.parse(path.read_text())
        tree = trees[rel]
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
        if fn is None:
            problems.append("%s: no module-level def %s in %s" % (f["_path"], fn_name, rel))
            continue
        args = fn.args
        if args.vararg is not None or args.kwarg is not None or args.posonlyargs:
            problems.append("%s: the Python def takes *args / **kwargs / positional-only arguments: the schema "
                            "cannot state it" % f["_path"])
            continue
        names = [a.arg for a in args.args] + (["*"] + [a.arg for a in args.kwonlyargs] if args.kwonlyargs else [])
        if names != f["signature"]:
            problems.append("%s: Python signature %s, schema %s" % (f["_path"], names, f["signature"]))
            continue
        defaults = {}
        first = len(args.args) - len(args.defaults)
        for k, a in enumerate(args.args):
            if k >= first:
                defaults[a.arg] = args.defaults[k - first]
        for a, d in zip(args.kwonlyargs, args.kw_defaults):
            if d is not None:
                defaults[a.arg] = d
        consts = gen._module_constants(tree)
        for a in f["arrays"]:
            has_none = isinstance(defaults.get(a["name"]), ast.Constant) and defaults[a["name"]].value is None
            if bool(a.get("optional")) != has_none:
                problems.append("%s(%s): optional %s, Python default %s" % (
                    f["_path"], a["name"], bool(a.get("optional")),
                    ast.unparse(defaults[a["name"]]) if a["name"] in defaults else "none"))
        for p in f["params"]:
            node = defaults.get(p["name"])
            if node is None:
                if not p.get("required"):
                    problems.append("%s(%s): no default in Python: the schema states it with \"required\": true" % (
                        f["_path"], p["name"]))
                continue
            if p.get("required"):
                problems.append("%s(%s): schema required, Python gives a default" % (f["_path"], p["name"]))
                continue
            ok, shown = gen._default_matches(node, p, consts)
            if not ok:
                problems.append("%s(%s): Python default %s, schema %r" % (f["_path"], p["name"], shown,
                                                                          p.get("default")))
    return problems


def unchecked(functions):
    """The functions whose `python` is a public path: their signature is not read."""
    return [f["_path"] for f in functions if not PYTHON_FILE_RE.match(f["python"])]


def outputs_of(gen, functions, abi, digest):
    return {MOJO_OUT: mojo_text(gen, functions, abi, digest), C_OUT: c_text(gen, functions, digest),
            CONFORMANCE_OUT: conformance_text(gen, functions, digest)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    gen = member_schema()
    try:
        _estimators, functions, _constants, digest = gen.load_all()
        outputs = outputs_of(gen, functions, gen.abi_numbers(), digest)
    except (gen.SchemaError, ValueError, KeyError, StopIteration) as e:
        print("gen_function_schema: %s" % e)
        return 1
    drift = signature_problems(gen, functions)
    for text in drift:
        print("SIGNATURE %s" % text)
    for path in unchecked(functions):
        print("gen_function_schema: %s: python is a public path, its signature is not checked" % path)
    differ = 0
    for path, text in outputs.items():
        old = path.read_text() if path.exists() else None
        if args.check:
            if old != text:
                print("FUNCTIONS %s differs from core/schema/functions/*.json: run python3 "
                      "tools/ops/gen_function_schema.py" % path.relative_to(REPO))
                differ += 1
        elif old != text:
            path.write_text(text)
            print("gen_function_schema: wrote %s" % path.relative_to(REPO))
    print("gen_function_schema: %d functions, %d files differ, %d signature problems" % (len(functions), differ,
                                                                                       len(drift)))
    return 1 if differ or drift else 0


if __name__ == "__main__":
    sys.exit(main())
