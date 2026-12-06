#!/usr/bin/env python3
"""THE FUNCTION SCHEMA GENERATOR (lane R2 GEN-3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md section 4, with
the CALL LAYOUT lane F0 FUNCTION-CORE implemented: ~/mojolearn-evidence/briefs-20261205/p3-f0-RESULT.md CONTRACT
DEVIATIONS 1-2 and SHARED NEEDS "R2"; the structs are core/function_call.mojo's).

core/schema/functions/<group>.json is the single source of truth of a public FUNCTION's C form, as core/schema/*.json
is of an estimator's: its named values (the estimator grammar's params), its arrays, its outputs, its shape symbols
and the core entry it calls. A file is named by its GROUP (the lane that writes it); several files may carry one
`module`; a public path given twice is refused. This tool reads every file (imports nothing of the package, compiles
nothing) and writes:

    core/function_schema_table.mojo        what core/function_route.mojo reads (lane F0): FUNCTION_SCHEMA_COUNT,
                                           FUNCTION_SCHEMA_HASH, `function_schema_path(i)`, `function_schema_params(i)`
                                           (an ordinary SchemaEstimator: the params, packed into the request's words)
                                           and `function_schema_layout(i)` (a FunctionLayout: the entry, the request's
                                           counts, the shape symbols, the arrays, the outputs). It imports no entry
                                           file (the route rows do).
    capi/mojolearn_functions.h             documentation of each function's values, arrays and outputs (no symbol per
                                           function: the C caller finds a function once by its public path)
    capi/tests/function_conformance.json   one generic case per function (spec 4.5): its lanes' cases INLINE (values,
                                           arrays as data, expectations; at most CASE_ELEMENTS_MAX elements a case;
                                           lane P3-W1B) or "owes_case", its oracle fixture as `source` (provenance,
                                           never a file a runner opens), the refusal the schema states, the unknown
                                           keyword, the data outputs
    capi/tests/function_conformance.h      the function lanes' cases (capi/tests/function_conformance_<lane>.json)
                                           as MOJOLEARN_FUNCTION_CASES (the struct is capi/tests/function_smoke.c's)
    (the manifest's "functions" array is written by tools/ops/gen_member_schema.py, which calls `load_functions`:
    one writer per file, and the schema hash covers the functions)

    python3 tools/ops/gen_function_schema.py            write them
    python3 tools/ops/gen_function_schema.py --check    rc 1 when a file differs from what the JSON gives, a JSON
                                                        breaks rule zero, or a Python signature differs

RULE ZERO (as tools/ops/gen_member_schema.py): every unknown key at every level, every unknown value of an enumerated
key, every unknown {placeholder} and every value of the wrong JSON shape is refused, naming file, function, param /
array / output and key; every problem of every file is collected before the run stops.

THE REQUEST (F0): a descriptor entry takes `addresses`, `ints` and `floats` words, a words entry one list of `words`
Int64 words. Every value, shape symbol, array, output, capacity and fixed word names the word it goes to; GEN refuses a
word outside the request and two things in one word. The params' words become the SchemaEstimator's NEW words (F0
reads the packed list AS the request's int and float spans): {"int": k} -> SCHEMA_PACK_WORD_BITS k; {"float": k} ->
SCHEMA_PACK_WORD ints + k; {"word": k} -> WORD_BITS (an integer reading) or WORD (a float reading); {"address": k}
-> SCHEMA_PACK_AUX k.

THE ENTRY CHECK (spec 4.3): `entry.host` / `entry.device` name "<file>.mojo <function>" (the function exists);
`entry.table` is the `comptime <PREFIX>_ABI = "<table>"` (or `_ABI_NAME`) of that file or of a file it imports from;
the operation is listed by `<PREFIX>_OPERATIONS` (the machine-read "code name ...;" line, or a count) or below
`<PREFIX>_OPERATION_COUNT`; a descriptor entry's counts are its `<PREFIX>_ADDRESSES` / `_INTS` / `_FLOATS` (given in the
JSON too, they must agree).

The files are independent units but the outputs are four small files: serial by nature (well under a second).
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
CASES_DIR = REPO / "capi" / "tests"
CASES_OUT = REPO / "capi" / "tests" / "function_conformance.h"

# ---- RULE ZERO: the allow-lists (spec 4.3 with F0's call layout)

FILE_KEYS = {"module", "functions", "source", "note"}
FUNCTION_KEYS = {"name", "python", "doc", "signature", "devices", "modes", "entry", "arrays", "params", "outputs",
                 "takes_estimator", "fixture", "conformance", "c_pending", "note",
                 # F0 (p3-f0-RESULT.md CONTRACT DEVIATIONS 1-2)
                 "dims", "result_object", "mismatch_text", "fixed", "mode_word",
                 # the F0 audit's contract table (p3-f0-audit-RESULT.md; lane RECONCILE): a shape symbol a param gives,
                 # a TEXT param lent by address, the element count of a value lent by address
                 "dim_params", "texts", "aux_counts"}
FUNCTION_REQUIRED = ("name", "python", "doc", "signature", "devices", "modes", "entry", "arrays", "params", "outputs")
ENTRY_KEYS = {"table", "operation", "host", "device", "layout", "addresses", "ints", "floats", "words"}
#: core/function_call.mojo FUNCTION_LAYOUT_*
LAYOUTS = {"descriptor": 0, "words": 1}
#: each layout's pack kinds for a param ("address": a value lent as an array, descriptor only)
PARAM_PACKS = {"descriptor": ("int", "float", "address"), "words": ("word",)}
ARRAY_KEYS = {"name", "role", "dtypes", "shape", "optional", "cast", "pack", "dtype_pack", "finite_text", "dtype_text",
              "shape_text", "doc",
              # the F0 audit (lane RECONCILE): the dtypes the core casts, the emptiness rule, an array written in place
              "cast_from", "min_rows", "inplace",
              # pass 3 wave 1 (wired by W1C-GEN): the entry takes the matrix column-major (audit-p3-f9 SN A), the int
              # receiving the caller's rank (lane P3-F9 SN 7), the array's own mismatch words (lane P3-F1 S3)
              "order", "rank_pack", "mismatch_text"}
#: core/function_call.mojo FUNCTION_DTYPE_*: the dtypes an array's entry takes AS GIVEN, a mask
ARRAY_DTYPE_MASK = {"F32": 1, "F64": 2, "I32": 4, "I64": 8, "labels": 64}
#: the MEMBER dtype codes (core/member_abi.mojo) of a cast target and of an output
MEMBER_DTYPES = ("F32", "F64", "I32", "I64")
#: an OUTPUT's dtypes: the four, and U8 (MEMBER_U8 4: bytes, a text's UTF-8 or a JSON document; lane P3-F9 SN 5, the
#: FORMATS lane's SN 1; core/result_store.mojo `result_item_bytes` answers 1 for it, P3-F9 SN 6)
OUTPUT_DTYPES = MEMBER_DTYPES + ("U8",)
#: an output's "text" (lane P3-F9 SN 5): how an adapter decodes its U8 bytes ("json": a JSON document)
OUTPUT_TEXTS = ("json",)
#: core/function_call.mojo FUNCTION_RANK_MAX (ABI 9's array words: a rank 0-8 and a shape; lane RECONCILE)
RANK_MAX = 8
#: core/function_call.mojo FUNCTION_RANK_1_OR_2 ("[n] or [n,k]"): outside 0 .. RANK_MAX (it was 3, now a real rank)
RANK_1_OR_2 = 12
OUTPUT_KEYS = {"name", "kind", "dtype", "shape", "pack", "result", "capacity", "elements", "bound", "count",
               "count_minus", "hidden", "doc",
               # the F0 audit (lane RECONCILE): the output exists only while a packed int param holds a value
               "when",
               # lane P3-F9 SN 5 (wired by W1C-GEN): a U8 output's text form, carried to the manifest
               "text"}
#: spec 4.2 / F0: before any array is read (construct, fit), after the shapes (fit_x, fit_xy), after the contents
FUNCTION_STAGES = ("construct", "fit", "fit_x", "fit_xy", "fit_data")
#: estimator-param keys that name NEW words or core functions an estimator has and a function does not
ESTIMATOR_ONLY = ("pack_also", "none_flag_word", "none_flag_bit", "none_flag_value", "fresh_word")
#: the placeholders of the call surface's texts (core/function_call.mojo `_fill`); lane P3-F1 S1: the F0 audit's
#: mismatch shapes
SURFACE_PLACEHOLDERS = {"fn", "name", "dim", "expected", "got", "dtype", "expected_shape", "got_shape"}
CONFORMANCE_KEYS = {"refusal", "note"}
REFUSAL_KEYS = {"param", "kind", "value", "text"}
SYMBOL_RE = re.compile(r"^[a-z][a-z0-9_]*$")
#: "[]" (rank 0), "[a]" .. "[a,b,c,...]" (rank 1 .. RANK_MAX), or "[n] or [n,k]" (RANK_1_OR_2)
SHAPE_RE = re.compile(r"^\[((?:[a-z][a-z0-9_]*)(?:,[a-z][a-z0-9_]*)*)?\]$")
SHAPE_OR_RE = re.compile(r"^\[([a-z][a-z0-9_]*)\] or \[([a-z][a-z0-9_]*),([a-z][a-z0-9_]*)\]$")
#: "<count>", or "<symbol>[ * m][ // d][ + a]" (the F0 audit's divisor: rfft's "n // 2 + 1")
BOUND_RE = re.compile(r"^(?:(\d+)|([a-z][a-z0-9_]*)(?: \* (\d+))?(?: // (\d+))?(?: \+ (\d+))?)$")
PYTHON_FILE_RE = re.compile(r"^(bindings/mojolearn/[A-Za-z0-9_/]+\.py)(?: ([A-Za-z_][A-Za-z0-9_]*))?$")
PUBLIC_PATH_RE = re.compile(r"^(mojolearn\.)?([a-z_][a-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*$")
MODULE_RE = re.compile(r"^([a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*)?$")
# the lanes' conformance cases (F0 SHARED NEEDS "R2": capi/tests/function_smoke.c `mojolearn_function_case`)
CASE_FILE_KEYS = {"cases", "source", "note"}
CASE_KEYS = {"function", "fixture", "values", "arrays", "expect", "refusal", "note"}
CASE_VALUE_KEYS = {"key", "kind", "number", "integer", "text", "tuple"}
CASE_ARRAY_KEYS = {"key", "dtype", "rows", "cols", "data"}
CASE_EXPECT_KEYS = {"name", "values", "tolerance"}
#: lane P3-W1B: a case's array elements plus expected values, at most (the cases travel inline in
#: capi/tests/function_conformance.json, which every language's runner reads: small cases only)
CASE_ELEMENTS_MAX = 4096
#: MOJOLEARN_VALUE_* of a case value's kind (capi/mojolearn_core.h)
CASE_KINDS = {"int": 0, "float": 1, "bool": 2, "str": 3, "None": 4, "numbers": 5}
CASE_C_TYPES = {"F32": ("float", "%rf"), "F64": ("double", "%r"), "I32": ("int32_t", "%d"), "I64": ("int64_t", "%dLL")}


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


# ---- loading (called by tools/ops/gen_member_schema.py `load_all`, with that module's names as `gen`)


def load_functions(gen, estimators, abi):
    """Every function of core/schema/functions/*.json, rule zero applied (problems go to `gen`'s list); each
    function dict gains "_module", "_path" (the public path: "metrics.r2_score", a top-level function its bare name),
    "_file", "_conds", "_request" (the request facts), "_manifest" (its manifest entry)."""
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
            f["_manifest"] = manifest_function(gen, f)
    return out


def as_estimator(f):
    """The estimator-shaped view of a function the estimator grammar's checks read: its params, its cond list, its
    name (the refusal texts' {estimator})."""
    return {"name": f.get("name"), "params": f.get("params", []), "_conds": f.setdefault("_conds", []),
            "_file": f.get("_file"), "words": 0}


def check_function(gen, f):
    """Every rule of one function; True when it may be emitted (problems are collected either way)."""
    where = "functions/%s %s" % (f.get("_file"), f.get("_path"))
    if not gen._keys(f, FUNCTION_KEYS, where):
        return False
    for key in FUNCTION_REQUIRED:
        if key not in f:
            gen.problem(where, "no %r" % key)
            return False
    if not isinstance(f["name"], str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", f["name"]):
        gen.problem(where, "name is the public name")
        return False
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
    e = as_estimator(f)
    for key in ("c_pending", "mismatch_text"):
        if key in f:
            gen.check_text(f[key], "%s %s" % (where, key), e, SURFACE_PLACEHOLDERS if key == "mismatch_text" else ())
    if "note" in f and not isinstance(f["note"], str):
        gen.problem(where, "note is text")
    if "result_object" in f and not isinstance(f["result_object"], bool):
        gen.problem(where, "result_object is true / false (a Python result object: every visible output kept in the "
                           "RESULT)")
    req = Request(gen, where, check_entry(gen, f, where))
    f["_request"] = req.facts
    check_dims(gen, f, where, req)
    for j, p in enumerate(f["params"]):
        w = "%s param %s" % (where, p.get("name") if isinstance(p, dict) else j)
        if not isinstance(p, dict):
            gen.problem(w, "a param is an object")
            continue
        gen.check_param(e, p, j, w, {"method": None, "params": f["params"], "pending": False,
                                     "pack_kinds": PARAM_PACKS.get(req.layout, ())})
        if p.get("stage") not in FUNCTION_STAGES:
            gen.problem(w, "a function param's stage is %s (spec 4.2: before the arrays, after their shapes, after "
                           "their contents)" % " / ".join(FUNCTION_STAGES))
        if p.get("type") == "hook":
            gen.problem(w, "a function param has no hook (its entry reads the value)")
        if any(isinstance(form, dict) and "fit_flag" in form for form in (p.get("forms") or [])):
            gen.problem(w, "a function param's form has no fit_flag")
        for key in ESTIMATOR_ONLY:
            if key in p:
                gen.problem(w, "%s is an estimator param's (NEW words)" % key)
        for kind, index in gen.param_packs(p):
            req.take(kind, index, "param " + str(p.get("name")))
    check_fixed(gen, f, where, req)
    check_dim_params(gen, f, where, req)
    check_texts_lent(gen, f, where, req)
    check_aux_counts(gen, f, where, req)
    names = [a.get("name") for a in f["arrays"] if isinstance(a, dict)]
    for k, a in enumerate(f["arrays"]):
        check_array(gen, f, a, "%s array %s" % (where, a.get("name") if isinstance(a, dict) else k), req)
    outs = [o.get("name") for o in f["outputs"] if isinstance(o, dict)]
    for k, o in enumerate(f["outputs"]):
        check_output(gen, f, o, "%s output %s" % (where, o.get("name") if isinstance(o, dict) else k), req, outs)
    for what, items in (("array", names), ("output", outs)):
        twice = sorted({n for n in items if items.count(n) > 1})
        if twice:
            gen.problem(where, "%s names appear twice: %s" % (what, twice))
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
    return req.layout is not None and "table" in req.facts


class Request:
    """The request's words as GEN checks them: each target (kind, index) once, inside the request's counts."""

    def __init__(self, gen, where, facts):
        self.gen = gen
        self.where = where
        self.facts = facts
        self.layout = facts.get("layout")
        self.used = {}

    def space(self, kind):
        """The word space of a target kind and its size (None: unknown)."""
        f = self.facts
        if self.layout == "words":
            return ("word", f.get("words")) if kind in ("word", "int") else (kind, None)
        return {"int": ("int", f.get("ints")), "float": ("float", f.get("floats")),
                "address": ("address", f.get("addresses"))}.get(kind, (kind, None))

    def take(self, kind, index, who, when=None):
        """Take target (kind, index) for `who`. `when` (lane P3-F1 S2): (int, value, equals) of an output's
        condition; two outputs whose conditions are complementary on one int (one "equals" v, the other "not" v:
        r2_score's score / scores, dpss' window / windows) may share their pack address and capacity int."""
        if not self.gen._is_int(index) or index < 0:
            return
        space, size = self.space(kind)
        key = (space, index)
        if key in self.used:
            other, other_when = self.used[key]
            shared = (when is not None and other_when is not None and when[0] == other_when[0]
                      and when[1] == other_when[1] and when[2] != other_when[2])
            if not shared:
                self.gen.problem(self.where, "%s and %s both go to %s word %d" % (other, who, space, index))
        self.used[key] = (who, when)
        if size is not None and index >= size:
            self.gen.problem(self.where, "%s goes to %s word %d; the request has %d" % (who, space, index, size))


def check_entry(gen, f, where):
    """The entry object (spec 4.3 + F0's counts) and its facts in the entry files: {table, operation, layout, host,
    device, addresses, ints, floats, words, prefix} ({} on a problem that leaves nothing to check)."""
    entry = f["entry"]
    w = where + " entry"
    if not gen._keys(entry, ENTRY_KEYS, w):
        return {}
    layout = entry.get("layout")
    if layout not in LAYOUTS:
        gen.problem(w, "layout %r (%s)" % (layout, " | ".join(LAYOUTS)))
        return {}
    for key in ("addresses", "ints", "floats", "words"):
        if key in entry and (not gen._is_int(entry[key]) or entry[key] < 0):
            gen.problem(w, "%s is a word count" % key)
    if layout == "words":
        for key in ("addresses", "ints", "floats"):
            if key in entry:
                gen.problem(w, "%s is a descriptor entry's count (a words entry has \"words\")" % key)
        if not gen._is_int(entry.get("words")) or entry["words"] < 1:
            gen.problem(w, "a words entry gives its request's word count, \"words\"")
    elif "words" in entry:
        gen.problem(w, "words is a words entry's count")
    if not isinstance(entry.get("table"), str) or not entry["table"].startswith("mojolearn."):
        gen.problem(w, "table is the entry's ABI name (\"mojolearn.<family>.v<N>\")")
        return {"layout": layout}
    operation = entry.get("operation")
    if not gen._is_int(operation) or operation < 0:
        gen.problem(w, "operation is the entry's operation code")
        return {"layout": layout}
    refs = []
    for side in ("host", "device"):
        if side in entry:
            ref = gen.function_ref(entry[side], w, side)
            if ref is not None:
                refs.append(ref[0])
    if not ("host" in entry or "device" in entry):
        gen.problem(w, "an entry names its host and / or device \"<file>.mojo <function>\"")
    facts = {"layout": layout}
    if not refs:
        return facts
    found = entry_facts(refs, entry["table"])
    if found is None:
        gen.problem(w, "no `comptime <PREFIX>_ABI = \"%s\"` (or _ABI_NAME) in %s or a file it imports from" % (
            entry["table"], " / ".join(refs)))
        return facts
    ops = found.get("operations")
    if isinstance(ops, str):
        codes = {int(x.strip().split(" ")[0]) for x in ops.split(";") if re.match(r"^\d+ ", x.strip() + " ")}
        if operation not in codes:
            gen.problem(w, "operation %d is not listed by %s_OPERATIONS" % (operation, found["prefix"]))
    elif isinstance(ops, int) and operation >= ops:
        gen.problem(w, "operation %d is not below %s's operation count %d" % (operation, found["prefix"], ops))
    elif ops is None:
        gen.problem(w, "%s declares no _OPERATIONS / _OPERATION_COUNT (docs/plans/PYTHON_OUT_OF_CORE.md \"How a "
                       "family lists its operations\")" % found["prefix"])
    facts.update(table=entry["table"], operation=operation, host="host" in entry, device="device" in entry,
                 prefix=found["prefix"])
    if layout == "descriptor":
        for what in ("addresses", "ints", "floats"):
            line = found.get(what.upper())
            given = entry.get(what)
            if line is None and given is None:
                gen.problem(w, "the request's %s: no %s_%s line, none in the JSON" % (what, found["prefix"],
                                                                                   what.upper()))
            elif line is not None and given is not None and line != given:
                gen.problem(w, "%s %d, the entry file's %s_%s %d" % (what, given, found["prefix"], what.upper(), line))
            facts[what] = given if given is not None else line
    else:
        facts.update(addresses=0, ints=entry.get("words"), floats=0, words=entry.get("words"))
    return facts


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


def int_target(gen, pack, w, req, who, when=None):
    """An int / word target ({"int": k}; {"word": k} with the words layout): its index (-1 on a problem). `when`:
    an output's condition (`Request.take`, lane P3-F1 S2)."""
    kind = "word" if req.layout == "words" else "int"
    if not isinstance(pack, dict) or set(pack) != {kind} or not gen._is_int(pack[kind]) or pack[kind] < 0:
        gen.problem(w, "%s is {\"%s\": k}" % (who, kind))
        return -1
    req.take(kind, pack[kind], who, when)
    return pack[kind]


def output_when(o):
    """An output's condition as `Request.take` compares it: (int, value, equals) or None (lane P3-F1 S2)."""
    c = o.get("when") if isinstance(o, dict) else None
    if not isinstance(c, dict):
        return None
    return (c.get("int", c.get("word")), c.get("equals", c.get("not")), "equals" in c)


def check_dims(gen, f, where, req):
    """`dims` (F0): {symbol: {"int": k} (the int, or word, its value is packed into) or null}, in order."""
    dims = f.get("dims", {})
    if not isinstance(dims, dict):
        gen.problem(where, "dims is {symbol: {\"int\": k} or null}")
        return
    for sym, pack in dims.items():
        if not SYMBOL_RE.match(sym):
            gen.problem(where, "dims: %r is not a shape symbol (a lower-case name)" % sym)
        if pack is not None:
            int_target(gen, pack, where + " dims", req, "dim " + sym)


def check_fixed(gen, f, where, req):
    """`fixed` (F0: the request's constant words): [{"int" | "float" | "word": k, "value": number}]; `mode_word`:
    {"int" | "word": k, "identical": number, "fast": number} (the run's mode word)."""
    fixed = f.get("fixed", [])
    if not isinstance(fixed, list):
        gen.problem(where, "fixed is a list of {\"int\" | \"float\" | \"word\": k, \"value\": number}")
        fixed = []
    for k, x in enumerate(fixed):
        w = "%s fixed[%d]" % (where, k)
        kinds = [key for key in ("int", "float", "word") if isinstance(x, dict) and key in x]
        if not isinstance(x, dict) or len(kinds) != 1 or set(x) != {kinds[0], "value"} \
                or not gen._is_int(x[kinds[0]]) or not gen._is_num(x["value"]):
            gen.problem(w, "is {\"int\" | \"float\" | \"word\": k, \"value\": number}")
            continue
        allowed = ("word",) if req.layout == "words" else ("int", "float")
        if kinds[0] not in allowed:
            gen.problem(w, "a %s entry's fixed word is %s" % (req.layout, " / ".join("{\"%s\": k}" % a
                                                                                     for a in allowed)))
        if kinds[0] in ("int",) and not gen._is_int(x["value"]):
            gen.problem(w, "an int word's value is an integer")
        req.take(kinds[0], x[kinds[0]], "fixed[%d]" % k)
    if "mode_word" in f:
        mw = f["mode_word"]
        kind = "word" if req.layout == "words" else "int"
        if not isinstance(mw, dict) or set(mw) != {kind, "identical", "fast"} or not gen._is_int(mw.get(kind)) \
                or not gen._is_num(mw.get("identical")) or not gen._is_num(mw.get("fast")):
            gen.problem(where, "mode_word is {\"%s\": k, \"identical\": number, \"fast\": number}" % kind)
        else:
            req.take(kind, mw[kind], "mode_word")


def shape_dims(shape):
    """(rank, [the symbol of each axis]) of an array / output shape (ABI 9 ranks, lane RECONCILE): "[]" (0, []),
    "[n]" (1, [n]), "[n,d]" (2, [n, d]), "[n,h,w,c]" (4, [n, h, w, c]) up to RANK_MAX axes, "[n] or [n,k]"
    (RANK_1_OR_2, [n, k]); None when it is none of them."""
    if not isinstance(shape, str):
        return None
    m = SHAPE_OR_RE.match(shape)
    if m:
        a, c, d = m.groups()
        return (RANK_1_OR_2, [a, d]) if c == a else None
    m = SHAPE_RE.match(shape)
    if not m:
        return None
    symbols = m.group(1).split(",") if m.group(1) else []
    if len(symbols) > RANK_MAX:
        return None
    return len(symbols), symbols


def axis_symbol(dims, k):
    """Axis k's symbol of a `shape_dims` answer (None past its axes)."""
    return dims[1][k] if dims is not None and k < len(dims[1]) else None


def check_texts(gen, x, w, f, keys):
    for key in keys:
        if key in x:
            gen.check_text(x[key], "%s %s" % (w, key), as_estimator(f), SURFACE_PLACEHOLDERS)


def check_array(gen, f, a, w, req):
    """One array (spec 4.3 + F0): name, role, the dtypes the entry takes AS GIVEN, the cast target otherwise, the
    shape over the dims' symbols, optional, its address (a word with the words layout), the word receiving the
    caller's dtype (labels), its refusal texts."""
    if not gen._keys(a, ARRAY_KEYS, w):
        return
    if not isinstance(a.get("name"), str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", a["name"]):
        gen.problem(w, "name is the Python argument's name")
    if not isinstance(a.get("role"), str) or not re.match(r"^[a-z_][a-z0-9_]*$", a["role"]):
        gen.problem(w, "role is a role word (x, y_true, y_pred, labels, weights, data, ...)")
    dtypes = a.get("dtypes")
    if not isinstance(dtypes, list) or not dtypes or not set(dtypes) <= set(ARRAY_DTYPE_MASK) \
            or len(set(dtypes)) != len(dtypes):
        gen.problem(w, "dtypes is a nonempty list of %s (what the entry takes as given)" % ", ".join(ARRAY_DTYPE_MASK))
        dtypes = []
    dims = shape_dims(a.get("shape"))
    if dims is None:
        gen.problem(w, "shape is \"[]\", \"[n]\", \"[n,d]\", ... (at most %d axes) or \"[n] or [n,k]\" over the dims' "
                       "symbols" % RANK_MAX)
    else:
        for sym in dims[1]:
            if sym not in (f.get("dims") or {}):
                gen.problem(w, "shape names %r, not a symbol of dims" % sym)
    if "optional" in a and not isinstance(a["optional"], bool):
        gen.problem(w, "optional is true / false")
    if "cast" in a and a["cast"] not in MEMBER_DTYPES:
        gen.problem(w, "cast is the dtype the core casts any other array to once (%s)" % " / ".join(MEMBER_DTYPES))
    # the F0 audit (core/function_call.mojo FunctionArraySpec cast_from / min_rows / inplace; lane RECONCILE)
    if "cast_from" in a:
        cf = a["cast_from"]
        if "cast" not in a:
            gen.problem(w, "cast_from goes with cast (the dtypes the core casts to it)")
        if not isinstance(cf, list) or not cf or not set(cf) <= set(MEMBER_DTYPES) or len(set(cf)) != len(cf):
            gen.problem(w, "cast_from is a nonempty list of %s (the dtypes cast; any other is refused with "
                           "dtype_text)" % " / ".join(MEMBER_DTYPES))
    if "min_rows" in a and (not gen._is_int(a["min_rows"]) or a["min_rows"] < 0):
        gen.problem(w, "min_rows is a row count (fewer rows refused with shape_text)")
    if "inplace" in a:
        if a["inplace"] is not True:
            gen.problem(w, "inplace takes true (the entry writes the caller's buffer)")
        elif a.get("optional"):
            gen.problem(w, "an inplace array is not optional")
        elif "cast" in a:
            gen.problem(w, "an inplace array is never cast (the entry writes the caller's own buffer): no cast")
    if "order" in a:
        # audit-p3-f9 SN A3: the entry takes the matrix column-major (core/function_call.mojo column_major)
        if a["order"] not in ("C", "F"):
            gen.problem(w, 'order is "C" (row-major, the default) or "F" (the entry takes the matrix column-major)')
        elif a["order"] == "F" and a.get("inplace"):
            gen.problem(w, 'an inplace array is written in the caller\'s own order: no order "F"')
    if "rank_pack" in a:
        # lane P3-F9 SN 7: the int receiving the caller's array rank (core/function_call.mojo rank_slot)
        int_target(gen, a["rank_pack"], w, req, "array %s rank_pack" % a.get("name"))
    if "mismatch_text" in a:
        # lane P3-F1 S3: the array's own mismatch words, one text or {shape symbol: text}
        mt = a["mismatch_text"]
        if isinstance(mt, dict):
            symbols = dims[1] if dims is not None else []
            for sym, text in mt.items():
                if sym not in symbols:
                    gen.problem(w, "mismatch_text names %r, not a symbol of the array's shape" % sym)
                gen.check_text(text, "%s mismatch_text[%s]" % (w, sym), as_estimator(f), SURFACE_PLACEHOLDERS)
        else:
            gen.check_text(mt, w + " mismatch_text", as_estimator(f), SURFACE_PLACEHOLDERS)
    if "doc" in a and not isinstance(a["doc"], str):
        gen.problem(w, "doc is text")
    check_texts(gen, a, w, f, ("finite_text", "dtype_text", "shape_text"))
    kind = "word" if req.layout == "words" else "address"
    pack = a.get("pack")
    if not isinstance(pack, dict) or set(pack) != {kind} or not gen._is_int(pack[kind]) or pack[kind] < 0:
        gen.problem(w, "packs its address: {\"%s\": k}" % kind)
    else:
        req.take(kind, pack[kind], "array " + str(a.get("name")))
    if "dtype_pack" in a:
        int_target(gen, a["dtype_pack"], w, req, "array %s dtype_pack" % a.get("name"))
    elif "labels" in dtypes:
        gen.problem(w, "an array taking labels gives dtype_pack (the word receiving the caller's dtype)")


def check_output(gen, f, o, w, req, outs):
    """One output (spec 4.3 + F0): name, kind (scalar to `values`, array to a caller dst sized by the dims, data to
    the RESULT at its bound with its count), dtype, shape, its address or the entry's result word, capacity,
    elements, bound, count, count_minus, hidden."""
    if not gen._keys(o, OUTPUT_KEYS, w):
        return
    if not isinstance(o.get("name"), str) or not re.match(r"^[a-z_][a-z0-9_]*$", o["name"]):
        gen.problem(w, "name is an identifier (the Python return / field name)")
    kind = o.get("kind")
    if kind not in gen.OUTPUT_KINDS:
        gen.problem(w, "kind %r (%s)" % (kind, " | ".join(gen.OUTPUT_KINDS)))
        return
    if o.get("dtype") not in OUTPUT_DTYPES or (o.get("dtype") == "U8" and kind == "scalar"):
        gen.problem(w, "dtype %r: the dtype the entry writes (%s; U8 an array or data output's)" % (
            o.get("dtype"), " / ".join(OUTPUT_DTYPES)))
    if "text" in o and (o["text"] not in OUTPUT_TEXTS or o.get("dtype") != "U8"):
        gen.problem(w, "text is %s, on a U8 output (how an adapter decodes its bytes)" % " / ".join(OUTPUT_TEXTS))
    shape = o.get("shape")
    if kind == "scalar" and shape is not None:
        gen.problem(w, "a scalar output has no shape (it goes to `values`)")
    dims = None
    if shape is not None or kind == "array":
        dims = shape_dims(shape)
        if dims is None or dims[0] == RANK_1_OR_2 or dims[0] == 0:
            gen.problem(w, "an %s output's shape is \"[a]\", \"[a,b]\", ... (at most %d axes) over the dims' symbols"
                        % (kind, RANK_MAX))
            dims = None
        else:
            for sym in dims[1]:
                if sym not in (f.get("dims") or {}):
                    gen.problem(w, "shape names %r, not a symbol of dims" % sym)
    if ("pack" in o) == ("result" in o):
        gen.problem(w, "an output goes to its \"pack\" ({\"address\": k}) or to the entry's \"result\" word, one of "
                       "them")
    if "result" in o and o["result"] is not True:
        gen.problem(w, "result takes true")
    if "pack" in o:
        pk = "word" if req.layout == "words" else "address"
        pack = o["pack"]
        if not isinstance(pack, dict) or set(pack) != {pk} or not gen._is_int(pack[pk]) or pack[pk] < 0:
            gen.problem(w, "pack is {\"%s\": k}" % pk)
        else:
            req.take(pk, pack[pk], "output " + str(o.get("name")), output_when(o))
    if "capacity" in o:
        int_target(gen, o["capacity"], w, req, "output %s capacity" % o.get("name"), output_when(o))
    if "elements" in o and (not gen._is_int(o["elements"]) or o["elements"] < 1 or kind == "array"):
        gen.problem(w, "elements is a count, of a scalar or hidden output")
    if "hidden" in o and o["hidden"] is not True:
        gen.problem(w, "hidden takes true")
    if kind == "data":
        if "bound" not in o:
            gen.problem(w, "a data output gives its \"bound\" (\"n + 1\": the rows it is allocated at)")
        if "count" not in o:
            gen.problem(w, "a data output gives its \"count\" ({\"output\": <hidden output>, \"at\": i} or "
                           "\"result\")")
    for key in ("count", "count_minus"):
        if key in o and kind != "data":
            gen.problem(w, "%s belongs to a data output" % key)
    if "bound" in o and kind not in ("data", "array"):
        gen.problem(w, "bound belongs to a data output (its rows' bound) or an array output (its rows from its first "
                       "symbol)")
    if "bound" in o:
        m = BOUND_RE.match(o["bound"]) if isinstance(o["bound"], str) else None
        if not m:
            gen.problem(w, "bound is \"<symbol>\", \"<symbol> * m // d + a\" or a count")
        elif m.group(2) and m.group(2) not in (f.get("dims") or {}):
            gen.problem(w, "bound names %r, not a symbol of dims" % m.group(2))
        elif m.group(4) is not None and int(m.group(4)) < 1:
            gen.problem(w, "bound's divisor is at least 1")
        elif kind == "array" and (not m.group(2) or m.group(2) != axis_symbol(dims, 0)):
            # core/function_call.mojo `function_output_shape`: an ARRAY's rows are dims[dim0] * mul // div + add
            gen.problem(w, "an array output's bound names its shape's first symbol (rfft: shape \"[m]\", bound "
                           "\"m // 2 + 1\")")
    if "when" in o:
        check_when(gen, f, o["when"], w, req)
    if "count" in o:
        c = o["count"]
        if c != "result" and not (isinstance(c, dict) and set(c) == {"output", "at"} and c.get("output") in outs
                                  and gen._is_int(c.get("at")) and c["at"] >= 0):
            gen.problem(w, "count is \"result\" or {\"output\": <a hidden output>, \"at\": i}")
        elif isinstance(c, dict):
            src = next((x for x in f["outputs"] if isinstance(x, dict) and x.get("name") == c["output"]), {})
            if not src.get("hidden") or src.get("kind") == "data" or "result" in src \
                    or c["at"] >= src.get("elements", 1):
                gen.problem(w, "count names a hidden, non-data output on the call's frame holding element %d" % c["at"])
    if "count_minus" in o and (not gen._is_int(o["count_minus"]) or o["count_minus"] < 0):
        gen.problem(w, "count_minus is a count")
    if "doc" in o and not isinstance(o["doc"], str):
        gen.problem(w, "doc is text")


def param_int_slots(gen, f, req):
    """{int slot (or word): param name} of the params packed into an int target ({"int": k}; {"word": k} with the
    words layout): what `when` and `dim_params` may read (core/function_call.mojo: the slot is read after the
    params are packed, so it must be a param's, never one a dim, an output or a route word writes)."""
    kind = "word" if req.layout == "words" else "int"
    out = {}
    for p in f["params"]:
        if isinstance(p, dict):
            for k, index in gen.param_packs(p):
                if k == kind and gen._is_int(index):
                    out[index] = p.get("name")
    return out


def check_when(gen, f, when, w, req):
    """An output's `when` (the F0 audit): {"int": k, "equals": v} or {"int": k, "not": v} ({"word": k} with the
    words layout): the output exists in a call only while that param's packed int equals (or differs from) v."""
    kind = "word" if req.layout == "words" else "int"
    ops = [x for x in ("equals", "not") if isinstance(when, dict) and x in when]
    if not isinstance(when, dict) or len(ops) != 1 or set(when) != {kind, ops[0]} or not gen._is_int(when.get(kind)) \
            or not gen._is_int(when[ops[0]]):
        gen.problem(w, "when is {\"%s\": k, \"equals\": v} or {\"%s\": k, \"not\": v}" % (kind, kind))
        return
    if when[kind] not in param_int_slots(gen, f, req):
        gen.problem(w, "when reads %s %d, which no param packs (an output's condition reads a param's int)"
                    % (kind, when[kind]))


def check_dim_params(gen, f, where, req):
    """`dim_params` (the F0 audit): {symbol: {"int": k, "fallback": symbol or null}}: the symbol takes the param's
    packed int at k when it is >= 0, else the fallback symbol's value (fft's n: the input's length)."""
    dp = f.get("dim_params", {})
    kind = "word" if req.layout == "words" else "int"
    symbols = f.get("dims") or {}
    if not isinstance(dp, dict):
        gen.problem(where, "dim_params is {symbol: {\"%s\": k, \"fallback\": symbol}}" % kind)
        return
    slots = param_int_slots(gen, f, req)
    for sym, spec in dp.items():
        w = "%s dim_params %s" % (where, sym)
        if sym not in symbols:
            gen.problem(w, "%r is not a symbol of dims" % sym)
        if not isinstance(spec, dict) or not set(spec) <= {kind, "fallback"} or not gen._is_int(spec.get(kind)):
            gen.problem(w, "is {\"%s\": k, \"fallback\": symbol or null}" % kind)
            continue
        if spec[kind] not in slots:
            gen.problem(w, "reads %s %d, which no param packs" % (kind, spec[kind]))
        fb = spec.get("fallback")
        if fb is not None and (fb not in symbols or fb == sym):
            gen.problem(w, "fallback %r is another symbol of dims" % (fb,))


def check_texts_lent(gen, f, where, req):
    """`texts` (the F0 audit): [{"param": <a TEXT param>, "address": k, "length": {"int": j}}] (words layout:
    {"word": k}, {"word": j}): the param's UTF-8 bytes lent by address and their byte count."""
    lent = f.get("texts", [])
    if not isinstance(lent, list):
        gen.problem(where, "texts is a list of {\"param\", \"address\", \"length\"}")
        return
    names = {p.get("name"): p for p in f["params"] if isinstance(p, dict)}
    at = "word" if req.layout == "words" else "address"
    ik = "word" if req.layout == "words" else "int"
    for k, t in enumerate(lent):
        w = "%s texts[%d]" % (where, k)
        if not isinstance(t, dict) or not set(t) <= {"param", at, "length"} or at not in t or "param" not in t:
            gen.problem(w, "is {\"param\": name, \"%s\": k, \"length\": {\"%s\": j}}" % (at, ik))
            continue
        p = names.get(t["param"])
        if p is None:
            gen.problem(w, "param %r is not a param of the function" % (t["param"],))
        elif "str" not in set(str(p.get("value", "")).split("|")):
            gen.problem(w, "param %r takes no str (a lent text is a TEXT value)" % t["param"])
        if not gen._is_int(t[at]) or t[at] < 0:
            gen.problem(w, "%s is a word index" % at)
        else:
            req.take(at, t[at], "text %s" % t["param"])
        if "length" in t:
            int_target(gen, t["length"], w, req, "text %s length" % t["param"])


def check_aux_counts(gen, f, where, req):
    """`aux_counts` (the F0 audit): [{"address": k, "count": {"int": j}}]: the element count of the value a param
    lends at address k ({"address": k} pack), into int j (descriptor layout only)."""
    counts = f.get("aux_counts", [])
    if not isinstance(counts, list):
        gen.problem(where, "aux_counts is a list of {\"address\": k, \"count\": {\"int\": j}}")
        return
    lent = {index for p in f["params"] if isinstance(p, dict) for k, index in gen.param_packs(p) if k == "address"}
    for k, c in enumerate(counts):
        w = "%s aux_counts[%d]" % (where, k)
        if req.layout != "descriptor":
            gen.problem(w, "a words entry lends no value by address")
            continue
        if not isinstance(c, dict) or set(c) != {"address", "count"} or not gen._is_int(c.get("address")):
            gen.problem(w, "is {\"address\": k, \"count\": {\"int\": j}}")
            continue
        if c["address"] not in lent:
            gen.problem(w, "address %d is no param's {\"address\": k} pack" % c["address"])
        int_target(gen, c["count"], w, req, "aux_counts[%d] count" % k)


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


# ---- the params' estimator form (F0 CONTRACT DEVIATIONS 2)


def float_reading(p):
    """Does the param pack a float (its float64 bits) rather than an integer's bits into a {"word": k} target?"""
    parts = set(str(p.get("value", "")).split("|"))
    return p.get("type") == "number" and "float" in parts and not p.get("truncate")


def estimator_pack(p, req):
    """The estimator pack of a function param's request target (F0): int -> word_bits k, float -> word ints + k,
    word -> word_bits / word (its reading), address -> aux k."""
    packs = []
    for kind, index in [next(iter(x.items())) for x in ([p["pack"]] if isinstance(p.get("pack"), dict) else [])]:
        if kind == "int":
            packs.append({"word_bits": index})
        elif kind == "float":
            packs.append({"word": req["ints"] + index})
        elif kind == "word":
            packs.append({"word": index} if float_reading(p) else {"word_bits": index})
        else:
            packs.append({"aux": index})
    return packs[0] if packs else None


def param_words(req):
    """The SchemaEstimator's word count: ints + floats (descriptor) or words (F0 `function_plan_make`)."""
    return req["ints"] + (req["floats"] if req["layout"] == "descriptor" else 0)


# ---- the manifest entry (written into capi/mojolearn_api.json "functions" by gen_member_schema.py)


def manifest_function(gen, f):
    """The adapter-facing view of a function (spec 4.5 and F0: name, params, arrays with dtypes / rank / optional,
    the VISIBLE outputs with kind / dtype / rank, devices, modes, takes_estimator, result_object); no text but the
    docs, no word number."""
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
            "arrays": [manifest_array(a) for a in f["arrays"]],
            "outputs": [dict({"name": o["name"], "kind": o["kind"], "dtype": o["dtype"], "shape": o.get("shape"),
                              "rank": output_rank(o), "conditional": "when" in o},
                             # lane P3-F9 SN 5: how an adapter decodes a U8 output's bytes ("json")
                             **({"text": o["text"]} if "text" in o else {}))
                        for o in f["outputs"] if not o.get("hidden")],
            "takes_estimator": bool(f.get("takes_estimator")), "result_object": bool(f.get("result_object")),
            "fixture": f.get("fixture")}


def manifest_array(a):
    """An array's manifest entry: its rank an int 0 .. RANK_MAX, or [1, 2] for "[n] or [n,k]" (the NN surface's
    C54 form: docs/plans/C_LIBRARY_NN_SURFACE.md), `inplace` (the call writes the caller's buffer) and the dtypes
    the core casts (`cast_from`, default all four when `cast` is given)."""
    rank = shape_dims(a["shape"])[0]
    return {"name": a["name"], "role": a["role"], "dtypes": list(a["dtypes"]), "cast": a.get("cast"),
            "cast_from": list(a.get("cast_from", MEMBER_DTYPES)) if "cast" in a else [],
            "shape": a["shape"], "rank": [1, 2] if rank == RANK_1_OR_2 else rank,
            "optional": bool(a.get("optional")), "inplace": bool(a.get("inplace")),
            # audit-p3-f9 SN A3: R / Julia / Fortran-order callers pass their native matrices with no copy
            "order": a.get("order", "C")}


def output_rank(o):
    if o["kind"] == "scalar" or o.get("shape") is None:
        return 0 if o["kind"] == "scalar" else 1
    return shape_dims(o["shape"])[0]


# ---- THE TABLE (core/function_schema_table.mojo; F0 SHARED NEEDS "R2")

HEAD = '''# SPDX-License-Identifier: Apache-2.0
# GENERATED by tools/ops/gen_function_schema.py from core/schema/functions/*.json; do not edit (edit the JSON and
# rerun).
"""The function schema table (docs/plans/C_LIBRARY_PASS3_SPEC.md section 4; read by core/function_route.mojo):
per public function its path, its params as an ordinary SchemaEstimator (packed into the request's words) and its
call layout (core/function_call.mojo FunctionLayout). Pure data: no state; it imports no entry file."""
from std.math import inf, nan
from std.memory import bitcast
from core.member_schema_types import (
    SchemaValue, SchemaParam, SchemaEstimator, SchemaCond, SchemaForm, SchemaGate,
%s
)
from core.function_call import (
    FunctionLayout, FunctionArraySpec, FunctionOutputSpec, FunctionTextSpec, FUNCTION_DTYPE_F32, FUNCTION_DTYPE_F64,
    FUNCTION_DTYPE_I32, FUNCTION_DTYPE_I64, FUNCTION_DTYPE_LABELS, FUNCTION_RANK_1_OR_2,
)
'''

#: the dtype mask words of core/function_call.mojo (F0's, imported by the table, never declared here)
ARRAY_DTYPE_NAMES = {"F32": "FUNCTION_DTYPE_F32", "F64": "FUNCTION_DTYPE_F64", "I32": "FUNCTION_DTYPE_I32",
                     "I64": "FUNCTION_DTYPE_I64", "labels": "FUNCTION_DTYPE_LABELS"}


def array_mask(dtypes):
    """An array's dtypes as F0's mask expression ("FUNCTION_DTYPE_F64 | FUNCTION_DTYPE_LABELS")."""
    return " | ".join(ARRAY_DTYPE_NAMES[d] for d in dtypes)


def bits_value(gen, value):
    """A fixed int word's value as F0 reads it: the float64 bitcast of its Int64."""
    return "bitcast[DType.float64](Int64(%d))" % int(value)


def params_lines(gen, i, f, texts):
    req = f["_request"]
    e = dict(as_estimator(f), name="FN_%s" % path_name(gen, f))
    e["_conds"] = []
    out = ["", "", "def _params_%d() -> SchemaEstimator:" % i,
           '    """%s: its params (core/schema/functions/%s)."""' % (f["_path"], f["_file"]),
           "    var e = SchemaEstimator(%s, -1, 0, %d)" % (gen.mojo_str(f["name"]), param_words(req)),
           # "" (C_LIBRARY_PASS3_SPEC.md 9.3, orchestrator's call): the reader's own key words then read as a
           # function's ("r2_score() ..."), never "r2_score.r2_score() ..."; F0 checks keys itself first
           '    e.function = String("")',
           "    e.devices = %d" % gen.mask_of(f["devices"], gen.DEVICE_BITS),
           "    e.modes = %d" % gen.mask_of(f["modes"], gen.MODE_BITS)]
    fixed = []
    for x in f.get("fixed", []):
        kind = next(k for k in ("int", "float", "word") if k in x)
        if kind == "float":
            fixed.append((req["ints"] + x["float"], gen.mojo_float(x["value"])))
        elif kind == "word" and not gen._is_int(x["value"]):
            fixed.append((x["word"], gen.mojo_float(x["value"])))
        else:
            fixed.append((x[kind], bits_value(gen, x["value"])))
    for index, shown in sorted(fixed):
        out.append("    e.fixed_index.append(%d)" % index)
        out.append("    e.fixed_value.append(%s)" % shown)
    if "mode_word" in f:
        mw = f["mode_word"]
        out += ["    e.mode_word = %d" % mw.get("int", mw.get("word")),
                "    e.mode_identical = %s" % bits_value(gen, mw["identical"]),
                "    e.mode_fast = %s" % bits_value(gen, mw["fast"])]
    body = []
    for j, p in enumerate(f["params"]):
        body.append("    # %s" % p["name"])
        q = dict(p)
        pack = estimator_pack(p, req)
        if pack is None:
            q.pop("pack", None)
        else:
            q["pack"] = pack
        gen.mojo_param(body, q, "p%d" % j, e, j, texts, "e.params", [])
    gen.emit_cond_table(out, e)
    out += body
    out.append("    return e^")
    return out


def layout_lines(gen, i, f, abi, texts):
    req = f["_request"]
    dims = list((f.get("dims") or {}).keys())
    tname = "SCHEMA_TEXT_FN_%s" % path_name(gen, f)
    out = ["", "", "def _layout_%d() -> FunctionLayout:" % i,
           '    """%s: its call layout (core/schema/functions/%s)."""' % (f["_path"], f["_file"]),
           "    var lay = FunctionLayout(String(%s), String(%s), String(%s), %d, %d, %d, %d, %d)" % (
               gen.mojo_str(f["name"]), gen.mojo_str(f["_path"]), gen.mojo_str(req["table"]), req["operation"],
               LAYOUTS[req["layout"]], req["addresses"], req["ints"], req["floats"])]
    for sym in dims:
        pack = f["dims"][sym]
        out.append("    lay.dims.append(String(%s))" % gen.mojo_str(sym))
        out.append("    lay.dim_slots.append(%d)" % (next(iter(pack.values())) if pack else -1))
    if f.get("dim_params"):
        # the F0 audit: a symbol a packed int param gives (else its fallback symbol's value); one entry per symbol
        for sym in dims:
            spec = f["dim_params"].get(sym)
            slot = next(x for key, x in spec.items() if key != "fallback") if spec else -1
            fb = spec.get("fallback") if spec else None
            out.append("    lay.dim_param_slots.append(%d)" % slot)
            out.append("    lay.dim_fallback.append(%d)" % (dims.index(fb) if fb is not None else -1))
    for k, a in enumerate(f["arrays"]):
        rank, symbols = shape_dims(a["shape"])
        v = "a%d" % k
        out.append("    var %s = FunctionArraySpec(String(%s), %s, %d, %s, %d)" % (
            v, gen.mojo_str(a["name"]), array_mask(a["dtypes"]), abi[a["cast"]] if "cast" in a else -1,
            rank_word(rank), next(iter(a["pack"].values()))))
        out.append("    %s.role = String(%s)" % (v, gen.mojo_str(a["role"])))
        if a.get("optional"):
            out.append("    %s.optional = True" % v)
        out += axes_lines(v, symbols, dims)
        if "dtype_pack" in a:
            out.append("    %s.dtype_slot = %d" % (v, next(iter(a["dtype_pack"].values()))))
        for key in ("finite_text", "dtype_text", "shape_text"):
            if key in a:
                out.append("    %s.%s = %s" % (v, key, texts.add("%s_%s_%s" % (tname, gen._what(a["name"]),
                                                                               key.upper()), a[key])))
        if "cast_from" in a:
            out.append("    %s.cast_from = %s" % (v, array_mask(a["cast_from"])))
        if a.get("min_rows"):
            out.append("    %s.min_rows = %d" % (v, a["min_rows"]))
        if a.get("inplace"):
            out.append("    %s.inplace = True" % v)
        if a.get("order") == "F":
            out.append("    %s.column_major = True" % v)  # audit-p3-f9 SN A3 (FunctionArraySpec.column_major)
        if "rank_pack" in a:
            out.append("    %s.rank_slot = %d" % (v, next(iter(a["rank_pack"].values()))))  # P3-F9 SN 7
        if "mismatch_text" in a:
            # lane P3-F1 S3 (FunctionArraySpec.mismatch_text / mismatch_dims / mismatch_texts)
            mt = a["mismatch_text"]
            base = "%s_%s_MISMATCH" % (tname, gen._what(a["name"]))
            if isinstance(mt, dict):
                for sym, text in mt.items():
                    out.append("    %s.mismatch_dims.append(%d)" % (v, dims.index(sym)))
                    out.append("    %s.mismatch_texts.append(%s)" % (v, texts.add("%s_%s" % (base, gen._what(sym)),
                                                                                  text)))
            else:
                out.append("    %s.mismatch_text = %s" % (v, texts.add(base, mt)))
        out.append("    lay.arrays.append(%s^)" % v)
    names = [o["name"] for o in f["outputs"]]
    for k, o in enumerate(f["outputs"]):
        v = "o%d" % k
        dims_o = shape_dims(o["shape"]) if o.get("shape") is not None else None
        out.append("    var %s = FunctionOutputSpec(String(%s), %d, %d, %d, %d)" % (
            v, gen.mojo_str(o["name"]), gen.OUTPUT_KINDS[o["kind"]], abi[o["dtype"]], output_rank(o),
            next(iter(o["pack"].values())) if "pack" in o else -1))
        if o.get("result"):
            out.append("    %s.from_result = True" % v)
        if "capacity" in o:
            out.append("    %s.capacity_slot = %d" % (v, next(iter(o["capacity"].values()))))
        if dims_o is not None:
            out += axes_lines(v, dims_o[1], dims)
        if "elements" in o:
            out.append("    %s.elements = %d" % (v, o["elements"]))
        if "bound" in o:
            m = BOUND_RE.match(o["bound"])
            if m.group(1):
                out.append("    %s.bound_add = %d" % (v, int(m.group(1))))
            else:
                if o["kind"] == "data":
                    # an ARRAY's rows come from its dim0 (`function_output_shape`), a DATA output's from bound_dim
                    out.append("    %s.bound_dim = %d" % (v, dims.index(m.group(2))))
                if m.group(3):
                    out.append("    %s.bound_mul = %d" % (v, int(m.group(3))))
                if m.group(4):
                    out.append("    %s.bound_div = %d" % (v, int(m.group(4))))
                if m.group(5):
                    out.append("    %s.bound_add = %d" % (v, int(m.group(5))))
        if "when" in o:
            w = o["when"]
            slot = next(w[key] for key in ("int", "word") if key in w)
            out.append("    %s.when_slot = %d" % (v, slot))
            out.append("    %s.when_value = %d" % (v, w["equals"] if "equals" in w else w["not"]))
            if "not" in w:
                out.append("    %s.when_equal = False" % v)
        if "count" in o:
            if o["count"] == "result":
                out.append("    %s.count_output = -1" % v)
            else:
                out.append("    %s.count_output = %d" % (v, names.index(o["count"]["output"])))
                out.append("    %s.count_at = %d" % (v, o["count"]["at"]))
        if o.get("count_minus"):
            out.append("    %s.count_minus = %d" % (v, o["count_minus"]))
        if o.get("hidden"):
            out.append("    %s.hidden = True" % v)
        out.append("    lay.outputs.append(%s^)" % v)
    if f.get("result_object"):
        out.append("    lay.result_object = True")
    out += ["    lay.devices = %d" % gen.mask_of(f["devices"], gen.DEVICE_BITS),
            "    lay.modes = %d" % gen.mask_of(f["modes"], gen.MODE_BITS)]
    if "c_pending" in f:
        out.append("    lay.c_pending = %s" % texts.add(tname + "_CPENDING", f["c_pending"]))
    if "mismatch_text" in f:
        out.append("    lay.mismatch_text = %s" % texts.add(tname + "_MISMATCH", f["mismatch_text"]))
    if f.get("takes_estimator"):
        out.append("    lay.takes_estimator = True")
    at = "word" if req["layout"] == "words" else "address"
    ik = "word" if req["layout"] == "words" else "int"
    for t in f.get("texts", []):
        # the F0 audit: a TEXT param lent by address (core/function_call.mojo FunctionTextSpec(param, slot, length))
        out.append("    lay.texts.append(FunctionTextSpec(String(%s), %d, %d))" % (
            gen.mojo_str(t["param"]), t[at], t["length"][ik] if "length" in t else -1))
    for c in f.get("aux_counts", []):
        out.append("    lay.aux_count_index.append(%d)" % c["address"])
        out.append("    lay.aux_count_slot.append(%d)" % c["count"]["int"])
    out.append("    return lay^")
    return out


def rank_word(rank):
    """An array spec's rank as the table writes it: the number, or F0's FUNCTION_RANK_1_OR_2 for "[n] or [n,k]"."""
    return "FUNCTION_RANK_1_OR_2" if rank == RANK_1_OR_2 else str(rank)


def axes_lines(v, symbols, dims):
    """An array's / output's axis symbols as F0's fields: dim0, dim1, then `axes` for every axis past the second (a
    rank > 2 shape; lane RECONCILE, ABI 9 ranks)."""
    out = []
    for k, sym in enumerate(symbols):
        if k == 0:
            out.append("    %s.dim0 = %d" % (v, dims.index(sym)))
        elif k == 1:
            out.append("    %s.dim1 = %d" % (v, dims.index(sym)))
        else:
            out.append("    %s.axes.append(%d)" % (v, dims.index(sym)))
    return out


def path_name(gen, f):
    """The constant suffix of a function's public path ("metrics.r2_score" -> METRICS_R2_SCORE)."""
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
        bodies += params_lines(gen, i, f, texts)
        bodies += layout_lines(gen, i, f, abi, texts)
    out = [HEAD % gen.head_imports(), "comptime FUNCTION_SCHEMA_COUNT = %d" % len(functions),
           "# The schema hash (tools/ops/gen_member_schema.py `schema_hash`: the manifest covers the functions).",
           "comptime FUNCTION_SCHEMA_HASH = %d" % digest,
           "# The table index of each function (by its public path)."]
    for i, name in enumerate(path_names(gen, functions)):
        out.append("comptime FUNCTION_INDEX_%s = %d" % (name, i))
    out.append("# Every refusal text, once.")
    for name, text in texts.items.items():
        out.append("comptime %s: StaticString = %s" % (name, gen.mojo_str(text)))
    out += ["", "", "def function_schema_path(index: Int) -> String:",
            '    """The public path of function `index` ("metrics.r2_score"; a top-level function its name; "" past the'
            ' end)."""']
    for i, f in enumerate(functions):
        out += ["    if index == %d:" % i, "        return String(%s)" % gen.mojo_str(f["_path"])]
    out += ['    return String("")', "", "", "def function_schema_params(index: Int) raises -> SchemaEstimator:",
            '    """Function `index`\'s params: an ordinary SchemaEstimator packing into its request\'s words."""']
    for i in range(len(functions)):
        out += ["    if index == %d:" % i, "        return _params_%d()" % i]
    out.append('    raise Error("mojolearn core: no function " + String(index) + " in the function schema table")')
    out += ["", "", "def function_schema_layout(index: Int) raises -> FunctionLayout:",
            '    """Function `index`\'s call layout."""']
    for i in range(len(functions)):
        out += ["    if index == %d:" % i, "        return _layout_%d()" % i]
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
        out.append(" *   devices %s, modes %s%s%s" % (", ".join(f["devices"]), ", ".join(f["modes"]),
                                                     "; takes estimator handles" if f.get("takes_estimator") else "",
                                                     "; every output in the RESULT" if f.get("result_object") else ""))
        for a in f["arrays"]:
            out.append(" *   array  %-20s %-10s %s %s%s" % (a["name"], a["role"], "/".join(a["dtypes"]), a["shape"],
                                                          " (optional)" if a.get("optional") else ""))
        for p in f["params"]:
            out.append(" *   value  %-20s %-22s %-9s default %s" % (p["name"], p["type"], p["stage"],
                                                                    json.dumps(p.get("default_number",
                                                                                     p.get("default")))))
        for o in f["outputs"]:
            if not o.get("hidden"):
                out.append(" *   output %-20s %-6s %s %s" % (o["name"], o["kind"], o["dtype"], o.get("shape") or ""))
        out.append(" */")
        out.append("")
    out.append("#endif /* MOJOLEARN_FUNCTIONS_H */")
    return "\n".join(out) + "\n"


# ---- THE GENERIC CASES (capi/tests/function_conformance.json; spec 4.5)


def conformance_entry(gen, f, cases=()):
    """One function's generic case: its CASES INLINE (lane P3-W1B: the lanes' cases of this function, each with its
    values, its arrays AS DATA, its expectations and its refusal, so a runner in any language replays them from this
    file alone; `source` says where each expectation comes from, for a person, never a file a runner opens), or
    "owes_case" with none (property checks only: shapes, finiteness, determinism), the refusal the schema states (the
    JSON's own, else gen_member_schema.py `refusal_case`: a value refusal, met after the arrays' keys, so a replay passes
    a case's arrays with it), the unknown keyword in Python's words, the data outputs read through the RESULT handle,
    the same call twice. `source` is the schema's oracle fixture path (provenance of its expectations: a Mojo test
    reads it; no adapter does)."""
    entry = {"function": f["_path"]}
    if "c_pending" in f:
        entry["skip"] = "c_pending"
        return entry
    entry["source"] = f.get("fixture")
    entry["cases"] = [inline_case(c) for c in cases]
    entry["owes_case"] = len(entry["cases"]) == 0
    given = (f.get("conformance") or {}).get("refusal")
    if given is not None:
        entry["refusal"] = dict(given)
    else:
        try:
            entry["refusal"] = gen.refusal_case(dict(as_estimator(f), name=f["name"]))
        except gen.SchemaError:
            entry["refusal"] = None
    entry["unknown_keyword"] = "TypeError: %s() got an unexpected keyword argument 'bogus'" % f["name"]
    entry["data_outputs"] = [o["name"] for o in f["outputs"] if o["kind"] == "data" and not o.get("hidden")]
    entry["twice"] = True
    return entry


def inline_case(c):
    """A lane's case as data (lane P3-W1B): its values, its arrays with their elements, its expectations and refusal,
    and `source` (where the expectations come from: an oracle fixture or a source file:line, for a person)."""
    return {"source": c["fixture"], "values": c.get("values", []), "arrays": c.get("arrays", []),
            "expect": c.get("expect", []), "refusal": c.get("refusal")}


def conformance_text(gen, functions, digest, cases=()):
    """capi/tests/function_conformance.json: one entry per function, each with its lanes' cases inline (`cases`: the
    [(file, case)] of `load_cases`, bounded by CASE_ELEMENTS_MAX)."""
    by_function = {}
    for _name, c in cases:
        by_function.setdefault(c["function"], []).append(c)
    out = {"generated": "tools/ops/gen_function_schema.py from core/schema/functions/*.json and "
                        "capi/tests/function_conformance_<lane>.json; do not edit",
           "schema_hash": digest, "case_elements_max": CASE_ELEMENTS_MAX,
           "functions": [conformance_entry(gen, f, by_function.get(f["_path"], ())) for f in functions]}
    return json.dumps(out, indent=2, ensure_ascii=False) + "\n"


# ---- THE LANES' CASES (capi/tests/function_conformance_<lane>.json -> capi/tests/function_conformance.h)


def load_cases(gen, functions):
    """Every case of capi/tests/function_conformance_<lane>.json (F0 SHARED NEEDS "R2"), rule zero applied: [(file,
    case)] in file order. A case names a function of the schema; its arrays and values are the call's."""
    paths = {f["_path"] for f in functions}
    out = []
    for path in sorted(CASES_DIR.glob("function_conformance_*.json")):
        doc = gen.parse_json(path)
        where = "capi/tests/" + path.name
        if doc is None or not gen._keys(doc, CASE_FILE_KEYS, where):
            continue
        if not isinstance(doc.get("cases"), list):
            gen.problem(where, "cases is a list")
            continue
        for k, c in enumerate(doc["cases"]):
            w = "%s case %d" % (where, k)
            if check_case(gen, c, w, paths):
                out.append((path.name, c))
    return out


def check_case(gen, c, w, paths):
    if not gen._keys(c, CASE_KEYS, w):
        return False
    ok = True
    if c.get("function") not in paths:
        gen.problem(w, "function %r is not a public path of the function schema" % (c.get("function"),))
        ok = False
    if not isinstance(c.get("fixture"), str) or not c["fixture"]:
        gen.problem(w, "fixture names where the expectations come from (an oracle fixture, or the source file:line)")
    for v in c.get("values", []):
        if not gen._keys(v, CASE_VALUE_KEYS, w + " value") or v.get("kind") not in CASE_KINDS \
                or not isinstance(v.get("key"), str):
            gen.problem(w, "a value is {key, kind (%s), number | integer | text | tuple}" % " / ".join(CASE_KINDS))
            ok = False
        elif v["kind"] == "numbers" and not (isinstance(v.get("tuple"), list) and all(gen._is_num(x)
                                                                                     for x in v["tuple"])):
            gen.problem(w, "a numbers value gives its tuple")
            ok = False
    for a in c.get("arrays", []):
        if not gen._keys(a, CASE_ARRAY_KEYS, w + " array") or a.get("dtype") not in CASE_C_TYPES \
                or not gen._is_int(a.get("rows")) or not gen._is_int(a.get("cols", 0)) \
                or not isinstance(a.get("data"), list) or not isinstance(a.get("key"), str):
            gen.problem(w, "an array is {key, dtype (F32 / F64 / I32 / I64), rows, cols (0: a vector), data}")
            ok = False
        elif len(a["data"]) != a["rows"] * max(a.get("cols", 0), 1):
            gen.problem(w, "array %s holds %d elements, rows x cols is %d" % (a["key"], len(a["data"]),
                                                                              a["rows"] * max(a.get("cols", 0), 1)))
            ok = False
        elif not all(gen._is_number_word(x) for x in a["data"]):
            gen.problem(w, "array %s's data are numbers (\"inf\" / \"-inf\" / \"nan\" for those)" % a["key"])
            ok = False
    elements = sum(len(a.get("data") or []) for a in c.get("arrays", []) if isinstance(a, dict))
    elements += sum(len(x.get("values") or []) for x in c.get("expect", []) if isinstance(x, dict))
    if elements > CASE_ELEMENTS_MAX:
        # lane P3-W1B: the cases travel inline in capi/tests/function_conformance.json for every language's runner
        gen.problem(w, "a conformance case carries its arrays and expectations inline: at most %d elements, this one "
                    "%d (a larger fixture belongs in the function's Mojo test)" % (CASE_ELEMENTS_MAX, elements))
        ok = False
    for x in c.get("expect", []):
        if not gen._keys(x, CASE_EXPECT_KEYS, w + " expect") or not isinstance(x.get("name"), str) \
                or not isinstance(x.get("values"), list) or not all(gen._is_number_word(v) for v in x["values"]) \
                or not gen._is_num(x.get("tolerance", 0)):
            gen.problem(w, "an expectation is {name, values, tolerance (0: the same bits)}")
            ok = False
    if c.get("refusal") is not None and not isinstance(c["refusal"], str):
        gen.problem(w, "refusal is the exact text, or null (the call succeeds)")
        ok = False
    if c.get("refusal") and c.get("expect"):
        gen.problem(w, "a refused case expects no outputs")
    return ok


def _c_number(gen, x, ctype):
    if isinstance(x, str):
        return {"inf": "INFINITY", "-inf": "(-INFINITY)", "nan": "NAN"}[x]
    if ctype in ("int32_t", "int64_t"):
        return ("%dLL" if ctype == "int64_t" else "%d") % int(x)
    return ("%rf" if ctype == "float" else "%r") % float(x)


def cases_c_text(gen, cases, digest):
    """capi/tests/function_conformance.h: the lanes' cases as MOJOLEARN_FUNCTION_CASES (the struct is
    capi/tests/function_smoke.c's, defined before this header; this header defines no type)."""
    cs = gen.c_string
    out = ["/* SPDX-License-Identifier: Apache-2.0",
           " * GENERATED by tools/ops/gen_function_schema.py from capi/tests/function_conformance_<lane>.json; do not",
           " * edit. Replayed by capi/tests/function_smoke.c `replay_case` (its mojolearn_function_case). */",
           "#ifndef MOJOLEARN_FUNCTION_CONFORMANCE_H", "#define MOJOLEARN_FUNCTION_CONFORMANCE_H", "",
           "#include <math.h>", "#include <stdint.h>", "",
           "#define MOJOLEARN_FUNCTION_CONFORMANCE_HASH %dLL" % digest, ""]
    rows = []
    for i, (_name, c) in enumerate(cases):
        p = "MOJOLEARN_FC%d" % i
        values, arrays, expect = c.get("values", []), c.get("arrays", []), c.get("expect", [])
        fields = [cs(c["function"]), cs(c["fixture"]), str(len(values))]
        if values:
            tuples = []
            for j, v in enumerate(values):
                if v["kind"] == "numbers":
                    out.append("static const double %s_T%d[] = {%s};" % (p, j, ", ".join(
                        _c_number(gen, x, "double") for x in v["tuple"])))
                    tuples.append("%s_T%d" % (p, j))
                else:
                    tuples.append("0")
            out += ["static const char *const %s_KEYS[] = {%s};" % (p, ", ".join(cs(v["key"]) for v in values)),
                    "static const int64_t %s_KINDS[] = {%s};" % (p, ", ".join(str(CASE_KINDS[v["kind"]])
                                                                            for v in values)),
                    "static const double %s_NUMBERS[] = {%s};" % (p, ", ".join(
                        _c_number(gen, v.get("number", 0.0), "double") for v in values)),
                    "static const int64_t %s_INTEGERS[] = {%s};" % (p, ", ".join(
                        "%dLL" % (len(v["tuple"]) if v["kind"] == "numbers" else int(v.get("integer", 0)))
                        for v in values)),
                    "static const char *const %s_TEXTS[] = {%s};" % (p, ", ".join(
                        cs(v["text"]) if isinstance(v.get("text"), str) else "0" for v in values)),
                    "static const double *const %s_TUPLES[] = {%s};" % (p, ", ".join(tuples))]
            fields += ["%s_%s" % (p, k) for k in ("KEYS", "KINDS", "NUMBERS", "INTEGERS", "TEXTS", "TUPLES")]
        else:
            fields += ["0"] * 6
        fields.append(str(len(arrays)))
        if arrays:
            for j, a in enumerate(arrays):
                ctype = CASE_C_TYPES[a["dtype"]][0]
                out.append("static const %s %s_A%d[] = {%s};" % (ctype, p, j, ", ".join(
                    _c_number(gen, x, ctype) for x in a["data"])))
            out += ["static const char *const %s_AKEYS[] = {%s};" % (p, ", ".join(cs(a["key"]) for a in arrays)),
                    "static const void *const %s_ARRAYS[] = {%s};" % (p, ", ".join(
                        "%s_A%d" % (p, j) for j in range(len(arrays)))),
                    "static const int64_t %s_ROWS[] = {%s};" % (p, ", ".join("%dLL" % a["rows"] for a in arrays)),
                    "static const int64_t %s_COLS[] = {%s};" % (p, ", ".join("%dLL" % a.get("cols", 0)
                                                                           for a in arrays)),
                    "static const int64_t %s_DTYPES[] = {%s};" % (p, ", ".join("MOJOLEARN_DTYPE_" + a["dtype"]
                                                                             for a in arrays))]
            fields += ["%s_%s" % (p, k) for k in ("AKEYS", "ARRAYS", "ROWS", "COLS", "DTYPES")]
        else:
            fields += ["0"] * 5
        fields.append(str(len(expect)))
        if expect:
            for j, x in enumerate(expect):
                out.append("static const double %s_E%d[] = {%s};" % (p, j, ", ".join(
                    _c_number(gen, v, "double") for v in x["values"]) or "0.0"))
            out += ["static const char *const %s_ENAMES[] = {%s};" % (p, ", ".join(cs(x["name"]) for x in expect)),
                    "static const double *const %s_EVALUES[] = {%s};" % (p, ", ".join(
                        "%s_E%d" % (p, j) for j in range(len(expect)))),
                    "static const int64_t %s_ECOUNTS[] = {%s};" % (p, ", ".join("%dLL" % len(x["values"])
                                                                              for x in expect)),
                    "static const double %s_ETOLS[] = {%s};" % (p, ", ".join(
                        _c_number(gen, x.get("tolerance", 0.0), "double") for x in expect))]
            fields += ["%s_%s" % (p, k) for k in ("ENAMES", "EVALUES", "ECOUNTS", "ETOLS")]
        else:
            fields += ["0"] * 4
        fields.append(cs(c["refusal"]) if c.get("refusal") else "0")
        rows.append("    {%s}," % ", ".join(fields))
    out += ["", "static const mojolearn_function_case MOJOLEARN_FUNCTION_CASES[] = {"]
    out += rows or ["    {0}, /* no case yet: MOJOLEARN_FUNCTION_CASE_COUNT is 0 */"]
    out += ["};", "#define MOJOLEARN_FUNCTION_CASE_COUNT %d" % len(cases), "",
            "#endif /* MOJOLEARN_FUNCTION_CONFORMANCE_H */"]
    return "\n".join(out) + "\n"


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
    """Every generated file's text; the lanes' cases are loaded (rule zero) here (raises SchemaError on a problem)."""
    del gen._PROBLEMS[:]
    cases = load_cases(gen, functions)
    if gen._PROBLEMS:
        raise gen.SchemaError("%d rule-zero problems:\n" % len(gen._PROBLEMS) + "\n".join(
            "RULE ZERO " + x for x in gen._PROBLEMS))
    return {MOJO_OUT: mojo_text(gen, functions, abi, digest), C_OUT: c_text(gen, functions, digest),
            CONFORMANCE_OUT: conformance_text(gen, functions, digest, cases),
            CASES_OUT: cases_c_text(gen, cases, digest)}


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
