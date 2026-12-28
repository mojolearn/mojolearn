#!/usr/bin/env python3
"""THE IMPORT FORMATS GENERATOR (lane FORMATS, 2026-12-06; Andrew: "generate it. do this").

core/schema/imports/<kind>.json is the ONE list of what Mojolearn imports from outside: the ONNX operations a model
import lowers (onnx_ops), the Hugging Face architectures the model loader plans (hf_architectures), the weight files
it reads (weight_formats), the tokenizer pre-tokenization patterns (tokenizers) and Mojolearn's own checkpoint
formats beside them (own_formats), and (lane onnx-port, 2026-12-10) the classical ONNX-ML model operators a model
file load reads (onnx_ml_ops). THE GRAMMAR is docs/plans/SCHEMA_READER_SPEC.md section 6; this file is its
implementation. It reads the six files (imports nothing of the package, compiles nothing) and writes, from the same
rows:

    core/import_formats_table.mojo         the typed table the core reads (transformer/checkpoint_plan.mojo's
                                           dtype admission; checks/native_tests/import_formats_drift.mojo), and the
                                           manifest text the C function `supported_formats` answers
    capi/mojolearn_import_formats.json     THE MANIFEST, beside capi/mojolearn_api.json: every language's documentation
                                           and adapter reads it
    docs-site/user_guide/import_formats.md the page "What Mojolearn imports"
    r/mojolearn/man/import_formats.Rd      the same page for the R package

It also CHECKS, in both modes, that the code that decides support names nothing the data lacks (DRIFT):
  * autograd/import_lower.mojo: every op its gates (`_unary_code`, `_is_unary`, `_is_binary`, `_is_reduce`,
    `_in_table`) compare with is a row whose `lowering` is "table", and every such row is compared with (the native
    check checks/native_tests/import_formats_drift.mojo holds the same against the compiled gate);
  * transformer/hf_config_plan.mojo: every model_type the planner branches on is a family row, and every
    `refused` row is one it branches on;
  * tokenizer/impl/pretokenize.mojo: its PATTERN_* codes are the tokenizer rows' codes;
  * core/onnx_ml_import.mojo: its `_model_op` accepts exactly the onnx_ml_ops rows' operators;
and that the generated page names nothing docs-site/api_exclude.txt excludes (AGENTS.md part 7).

    python3 tools/ops/gen_import_formats.py            write them
    python3 tools/ops/gen_import_formats.py --check    rc 1 naming each file that differs from what the JSON gives,
                                                       or any rule-zero or drift problem
    --root DIR                                         run on another tree (tools/tests/test_gen_import_formats.py)

RULE ZERO (as tools/ops/gen_member_schema.py's C1): `load()` refuses, naming file, row and key, every unknown key at
every level, every missing required key, every unknown value of an enumerated key and every value of the wrong JSON
shape. It COLLECTS every problem of every file before it stops (rc 1, one "RULE ZERO" line each).

Serial by nature: five small JSON files and four small outputs (well under a second); nothing to split.

(lane old-python-core r3 G, 2026-12-08: the fifth output, bindings/mojolearn/_import_formats.py, the old Python
package's copy of the tables, is no longer written: the old package is deleted; every adapter reads the manifest.)
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KINDS = ("onnx_ops", "hf_architectures", "weight_formats", "tokenizers", "own_formats", "onnx_ml_ops")
# repository-relative paths (the --root tree): the sources are under src/ since 2026-12-09, the docs and R pages not
DATA_DIR = "src/core/schema/imports"
MOJO_OUT = "src/core/import_formats_table.mojo"
API_OUT = "src/capi/mojolearn_import_formats.json"
DOC_OUT = "docs-site/user_guide/import_formats.md"
RD_OUT = "r/mojolearn/man/import_formats.Rd"
LOWERING = "src/autograd/import_lower.mojo"
# lane onnx-port: the classical importer, whose `_model_op` names the ONNX-ML operators onnx_ml_ops.json lists
CLASSICAL = "src/core/onnx_ml_import.mojo"
# (lane LM3 moved the planner into core: bindings/causal_model_config_run.mojo is a re-export shim with no branch;
# lane wire-gen)
PLANNER = "src/transformer/hf_config_plan.mojo"
PRETOKENIZE = "src/tokenizer/impl/pretokenize.mojo"
EXCLUDE = "docs-site/api_exclude.txt"
GENERATED = "tools/ops/gen_import_formats.py from core/schema/imports/*.json"
SCHEMA = "mojolearn.import-formats.v1"
#: the bytes the C function's result buffer holds (its schema's `bound`); a larger manifest is refused here
MANIFEST_CAPACITY = 65536

# ---- THE KEYS (rule zero: no key is read that is not in an allow-list below)
FILE_KEYS = {
    "onnx_ops": {"kind", "doc", "ops"},
    "hf_architectures": {"kind", "doc", "position_ceiling", "interface_defaults", "fixed_today", "families",
                         "layer_tables"},
    "weight_formats": {"kind", "doc", "safetensors"},
    "tokenizers": {"kind", "doc", "patterns"},
    "own_formats": {"kind", "doc", "byte_lm"},
    "onnx_ml_ops": {"kind", "doc", "ops"},
}
OP_KEYS = {"op", "subset", "listed", "lowering", "switch", "note"}
#: lane onnx-port: an onnx_ml_ops row (every key required but `note`)
ML_OP_KEYS = {"op", "estimator", "subset", "note"}
#: onnx_ops `lowering`: "table" = autograd/import_lower.mojo `_in_table` accepts the op; "masked_idiom" = it refuses
#: the op, which imports only inside the boolean-mask rewrite (autograd/import_masked.mojo)
LOWERINGS = {"table": 0, "masked_idiom": 1}
#: onnx_ops `switch`: the comptime switches of autograd/import_lower.mojo that decide whether `_in_table` accepts an op
SWITCHES = {"IMPORT_NMS_PADDED"}
FAMILY_KEYS = {"model_type", "tokenizer", "note", "refused"}
SAFETENSORS_KEYS = {"single_name", "index_name", "dtypes"}
DTYPE_KEYS = {"dtype", "typestr", "view", "itemsize", "storage"}
#: name: the public spelling of `pattern` a user may already write; property: the core's name of what it does (PATTERN_*)
PATTERN_KEYS = {"name", "property", "code", "spellings"}
BYTE_LM_KEYS = {"format", "tokenizer", "note", "fixed", "layer"}
LOWERING_GATES = ("_unary_code", "_is_unary", "_is_binary", "_is_reduce", "_in_table")

NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
OP_RE = re.compile(r"^[A-Z][A-Za-z0-9]*$")
DTYPE_RE = re.compile(r"^[A-Z][A-Z0-9]*$")

#: the value kinds of an option value in the Mojo table (the numbering of transformer/hf_config_plan.mojo's
#: CONFIG_ABSENT .. CONFIG_STR)
VALUE_KINDS = (("ABSENT", 0), ("NONE", 1), ("BOOL", 2), ("INT", 3), ("FLOAT", 4), ("TEXT", 5))


_PROBLEMS = []


def problem(where, text):
    """One problem (collected: `main` reports every one, then stops)."""
    _PROBLEMS.append("%s: %s" % (where, text))


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _text(v):
    return isinstance(v, str) and len(v) > 0


def _scalar(v):
    return v is None or isinstance(v, (bool, int, float, str))


def _keys(obj, allowed, required, where):
    """Rule zero at one level: an object whose every key is in `allowed` and that holds every `required` key."""
    if not isinstance(obj, dict):
        problem(where, "is %r, not an object" % (obj,))
        return False
    for k in obj:
        if k not in allowed:
            problem(where, "unknown key %r (rule zero; this level takes: %s)" % (k, ", ".join(sorted(allowed))))
    for k in sorted(required):
        if k not in obj:
            problem(where, "lacks the key %r" % k)
    return True


def _rows(obj, key, where):
    """obj[key] as a non-empty list, else a problem and []."""
    rows = obj.get(key)
    if not isinstance(rows, list) or not rows:
        problem(where, "%s is not a non-empty list" % key)
        return []
    return rows


def _values(d, where):
    """A non-empty object of option name -> null, bool, number or text."""
    if not isinstance(d, dict) or not d:
        problem(where, "is not a non-empty object")
        return
    for k, v in d.items():
        if not NAME_RE.match(k):
            problem(where, "key %r is not a lower-case name" % k)
        if not _scalar(v):
            problem(where + " " + k, "is %r, not null, a bool, a number or a text" % (v,))


def _pairs(rows, where):
    """A non-empty list of [block key, checkpoint name] pairs; every name carries the layer index `{i}`."""
    if not isinstance(rows, list) or not rows:
        problem(where, "is not a non-empty list")
        return
    for j, pair in enumerate(rows):
        w = "%s[%d]" % (where, j)
        if not isinstance(pair, list) or len(pair) != 2 or not _text(pair[0]) or not _text(pair[1]):
            problem(w, "is not a [block key, checkpoint name] pair of texts")
        elif "{i}" not in pair[1]:
            problem(w, "checkpoint name %r has no layer index {i}" % pair[1])


def _check_onnx(doc, where):
    seen = set()
    for i, r in enumerate(_rows(doc, "ops", where)):
        w = "%s ops[%d]" % (where, i)
        if not _keys(r, OP_KEYS, {"op"}, w):
            continue
        op = r.get("op")
        if not isinstance(op, str) or not OP_RE.match(op):
            problem(w, "op %r is not an ONNX operation name" % (op,))
            continue
        w = "%s op %s" % (where, op)
        if op in seen:
            problem(w, "is given twice")
        seen.add(op)
        listed = r.get("listed", True)
        if listed is not True and listed is not False:
            problem(w, "listed is %r, not true or false" % (listed,))
        if listed is True and not _text(r.get("subset")):
            problem(w, "a listed op needs its subset (a non-empty text)")
        if listed is False and "subset" in r:
            problem(w, "an op that is not listed has no subset (nothing shows it)")
        if r.get("lowering", "table") not in LOWERINGS:
            problem(w, "lowering %r is not one of %s" % (r.get("lowering"), ", ".join(sorted(LOWERINGS))))
        if "switch" in r and r["switch"] not in SWITCHES:
            problem(w, "switch %r is not one of %s" % (r["switch"], ", ".join(sorted(SWITCHES))))
        if "note" in r and not _text(r["note"]):
            problem(w, "note is not a non-empty text")


def _check_hf(doc, where):
    if not _is_int(doc.get("position_ceiling")) or doc.get("position_ceiling") <= 0:
        problem(where, "position_ceiling is not a positive int")
    defaults = doc.get("interface_defaults")
    _values(defaults, where + " interface_defaults")
    fixed = doc.get("fixed_today")
    _values(fixed, where + " fixed_today")
    if isinstance(defaults, dict) and isinstance(fixed, dict):
        for k in fixed:
            if k not in defaults:
                problem(where + " fixed_today", "%r is not an interface option (interface_defaults)" % k)
    seen = set()
    for i, r in enumerate(_rows(doc, "families", where)):
        w = "%s families[%d]" % (where, i)
        if not _keys(r, FAMILY_KEYS, {"model_type", "tokenizer", "note"}, w):
            continue
        mt = r.get("model_type")
        if not isinstance(mt, str) or not NAME_RE.match(mt):
            problem(w, "model_type %r is not a lower-case name" % (mt,))
        else:
            # audit FORMATS: only a valid name is added (a list value raised TypeError here instead of a problem)
            if mt in seen:
                problem(w, "model_type %r is given twice" % mt)
            seen.add(mt)
        for k in ("tokenizer", "note"):
            if not _text(r.get(k)):
                problem(w, "%s is not a non-empty text" % k)
        if r.get("refused", False) not in (True, False):
            problem(w, "refused is not true or false")
    tables = doc.get("layer_tables")
    if not isinstance(tables, dict) or not tables:
        problem(where, "layer_tables is not a non-empty object")
        return
    for name, rows in tables.items():
        if not NAME_RE.match(name):
            problem(where + " layer_tables", "table name %r is not a lower-case name" % name)
        _pairs(rows, "%s layer_tables %s" % (where, name))


def _check_weights(doc, where):
    st = doc.get("safetensors")
    w = where + " safetensors"
    if not _keys(st, SAFETENSORS_KEYS, SAFETENSORS_KEYS, w):
        return
    for k in ("single_name", "index_name"):
        if not _text(st.get(k)):
            problem(w, "%s is not a non-empty text" % k)
    seen = set()
    for i, r in enumerate(_rows(st, "dtypes", w)):
        wr = "%s dtypes[%d]" % (w, i)
        if not _keys(r, DTYPE_KEYS, DTYPE_KEYS, wr):
            continue
        if not isinstance(r.get("dtype"), str) or not DTYPE_RE.match(r["dtype"]):
            problem(wr, "dtype %r is not an upper-case safetensors dtype name" % (r.get("dtype"),))
        else:
            if r["dtype"] in seen:
                problem(wr, "dtype %r is given twice" % r["dtype"])
            seen.add(r["dtype"])
        if not _text(r.get("typestr")):
            problem(wr, "typestr is not a non-empty text")
        for k in ("view", "storage"):
            if not isinstance(r.get(k), str) or len(r[k]) != 1:
                problem(wr, "%s is not one struct / memoryview code letter" % k)
        if r.get("itemsize") not in (1, 2, 4, 8) or not _is_int(r.get("itemsize")):
            problem(wr, "itemsize is not 1, 2, 4 or 8")


def _check_tokenizers(doc, where):
    names, codes, spellings = set(), set(), set()
    for i, r in enumerate(_rows(doc, "patterns", where)):
        w = "%s patterns[%d]" % (where, i)
        if not _keys(r, PATTERN_KEYS, PATTERN_KEYS, w):
            continue
        if not isinstance(r.get("name"), str) or not NAME_RE.match(r["name"]):
            problem(w, "name %r is not a lower-case name" % (r.get("name"),))
        else:
            if r["name"] in names:
                problem(w, "name %r is given twice" % r["name"])
            names.add(r["name"])
        if not _is_int(r.get("code")) or r["code"] < 0:
            problem(w, "code is not a non-negative int")
        else:
            if r["code"] in codes:
                problem(w, "code %d is given twice" % r["code"])
            codes.add(r["code"])
        spelled = r.get("spellings")
        if not isinstance(spelled, list) or not spelled:
            problem(w, "spellings is not a non-empty list")
            continue
        for s in spelled:
            if not _text(s):
                problem(w, "a spelling is not a non-empty text")
            elif s in spellings:
                problem(w, "the spelling %r names two patterns" % s)
            spellings.add(s)


def _check_own(doc, where):
    bl = doc.get("byte_lm")
    w = where + " byte_lm"
    if not _keys(bl, BYTE_LM_KEYS, BYTE_LM_KEYS, w):
        return
    for k in ("format", "tokenizer", "note"):
        if not _text(bl.get(k)):
            problem(w, "%s is not a non-empty text" % k)
    _values(bl.get("fixed"), w + " fixed")
    _pairs(bl.get("layer"), w + " layer")


def _check_onnx_ml(doc, where):
    """onnx_ml_ops (lane onnx-port): each row an ONNX-ML operator name, the estimator it loads as and its subset."""
    seen = set()
    for i, r in enumerate(_rows(doc, "ops", where)):
        w = "%s ops[%d]" % (where, i)
        if not _keys(r, ML_OP_KEYS, ML_OP_KEYS - {"note"}, w):
            continue
        op = r.get("op")
        if not isinstance(op, str) or not OP_RE.match(op):
            problem(w, "op %r is not an ONNX operation name" % (op,))
            continue
        if op in seen:
            problem("%s op %s" % (where, op), "is given twice")
        seen.add(op)
        for k in ("estimator", "subset"):
            if not _text(r.get(k)):
                problem("%s op %s" % (where, op), "%s is not a non-empty text" % k)
        if "note" in r and not _text(r["note"]):
            problem("%s op %s" % (where, op), "note is not a non-empty text")


CHECKS = {"onnx_ops": _check_onnx, "hf_architectures": _check_hf, "weight_formats": _check_weights,
          "tokenizers": _check_tokenizers, "own_formats": _check_own, "onnx_ml_ops": _check_onnx_ml}


def load(root):
    """The five files, rule zero applied to every key (problems collected, not raised)."""
    data = {}
    for kind in KINDS:
        where = "%s/%s.json" % (DATA_DIR, kind)
        try:
            doc = json.loads((root / DATA_DIR / (kind + ".json")).read_text())
        except (OSError, ValueError) as e:
            problem(where, "not read: %s" % e)
            continue
        if _keys(doc, FILE_KEYS[kind], FILE_KEYS[kind], where):
            if doc.get("kind") != kind:
                problem(where, "kind is %r, not %r (the file's name)" % (doc.get("kind"), kind))
            if not _text(doc.get("doc")):
                problem(where, "doc is not a non-empty text")
            CHECKS[kind](doc, where)
        data[kind] = doc
    for path in sorted((root / DATA_DIR).glob("*.json")):
        if path.stem not in KINDS:
            problem("%s/%s" % (DATA_DIR, path.name), "is not one of the kinds %s" % ", ".join(KINDS))
    return data


# ---- DRIFT: the code that decides support names nothing the data lacks

def _bodies(text, names):
    """The text of each module-level function `names` of a Mojo source: from its `def` line up to the next line that
    starts at column 0 (None when the function is absent)."""
    out = {}
    for name in names:
        m = re.search(r"^def %s\(" % re.escape(name), text, re.M)
        if not m:
            out[name] = None
            continue
        start = text.index("\n", m.end()) + 1
        end = re.search(r"^\S", text[start:], re.M)
        out[name] = text[m.start(): start + (end.start() if end else len(text) - start)]
    return out


def _read(root, rel):
    try:
        return (root / rel).read_text()
    except OSError as e:
        problem(rel, "not read: %s" % e)
        return None


def drift(data, root):
    """DRIFT problems (module note)."""
    text = _read(root, LOWERING)
    if text is not None and "onnx_ops" in data:
        named = set()
        for name, body in _bodies(text, LOWERING_GATES).items():
            if body is None:
                problem(LOWERING, "has no function %s (a gate the onnx_ops rows are checked against)" % name)
                continue
            named.update(re.findall(r'\bop == "([A-Za-z0-9]+)"', body))
        rows = {r.get("op"): r for r in data["onnx_ops"].get("ops", []) if isinstance(r, dict)}
        for op in sorted(named - set(rows)):
            problem(LOWERING, "DRIFT: its gates accept op %s, which %s/onnx_ops.json has no row for" % (op, DATA_DIR))
        for op in sorted(o for o in rows if isinstance(o, str)):
            table = rows[op].get("lowering", "table") == "table"
            if table and op not in named:
                problem(LOWERING, "DRIFT: row %s says lowering 'table', and no gate names it" % op)
            if not table and op in named:
                problem(LOWERING, "DRIFT: row %s says lowering %r, and a gate accepts it" % (op, rows[op]["lowering"]))
    text = _read(root, PLANNER)
    if text is not None and "hf_architectures" in data:
        branched = set(re.findall(r'\b(?:mt|model_type) == "([^"]+)"', text))
        families = [r for r in data["hf_architectures"].get("families", []) if isinstance(r, dict)]
        types = {r.get("model_type") for r in families}
        for mt in sorted(branched - types):
            problem(PLANNER, "DRIFT: the planner branches on model_type %r, which %s/hf_architectures.json has no "
                    "row for" % (mt, DATA_DIR))
        for r in families:
            if r.get("refused") is True and r.get("model_type") not in branched:
                problem(PLANNER, "DRIFT: row %r says refused, and the planner never branches on it"
                        % r.get("model_type"))
    text = _read(root, CLASSICAL)
    if text is not None and "onnx_ml_ops" in data:
        # lane onnx-port: the classical importer's `_model_op` names exactly the operators onnx_ml_ops.json lists
        body = _bodies(text, ("_model_op",))["_model_op"]
        if body is None:
            problem(CLASSICAL, "has no function _model_op (the gate the onnx_ml_ops rows are checked against)")
        else:
            named = set(re.findall(r'\bn\.op == "([A-Za-z0-9]+)"', body))
            rows = {r.get("op") for r in data["onnx_ml_ops"].get("ops", []) if isinstance(r, dict)}
            for op in sorted(named - rows):
                problem(CLASSICAL, "DRIFT: _model_op accepts %s, which %s/onnx_ml_ops.json has no row for"
                        % (op, DATA_DIR))
            for op in sorted(o for o in rows - named if isinstance(o, str)):
                problem(CLASSICAL, "DRIFT: %s/onnx_ml_ops.json lists %s, which _model_op does not accept"
                        % (DATA_DIR, op))
    text = _read(root, PRETOKENIZE)
    if text is not None and "tokenizers" in data:
        core = {name.lower(): int(code) for name, code in
                re.findall(r"^comptime PATTERN_([A-Z0-9_]+) = (\d+)\s*$", text, re.M)}
        rows = {r.get("property"): r.get("code") for r in data["tokenizers"].get("patterns", []) if isinstance(r, dict)}
        if core != rows:
            problem(PRETOKENIZE, "DRIFT: its PATTERN_* codes %s differ from %s/tokenizers.json's %s"
                    % (sorted(core.items()), DATA_DIR, sorted(rows.items())))


def excluded_names(root):
    """The names docs-site/api_exclude.txt keeps out of the public docs (first tab field of each entry line)."""
    text = _read(root, EXCLUDE)
    if text is None:
        return set()
    return {line.split("\t")[0].strip() for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")}


def page_problems(page, names):
    """Every code span of the page that names an excluded name (AGENTS.md part 7: excluded names never appear)."""
    for span in re.findall(r"`([^`\n]+)`", page):
        if not re.match(r"^[A-Za-z0-9_.()]+$", span):
            continue
        name = span[len("mojolearn."):] if span.startswith("mojolearn.") else span
        name = name[:-2] if name.endswith("()") else name
        if name in names or any(name.endswith("." + n) for n in names):
            problem(DOC_OUT, "names %r, which %s excludes from the public docs" % (span, EXCLUDE))


# ---- THE EMITTERS (each a pure function of the data; one row per line, so a diff reads row by row)

def _listed(data):
    return [r for r in data["onnx_ops"]["ops"] if r.get("listed", True)]


def json_compact(v):
    return json.dumps(v, ensure_ascii=False, separators=(", ", ": "))


def _emit(v, indent):
    """The manifest's layout: an object not inside a list is expanded (one key per line); a list of objects is
    expanded (one object per line, compact); everything else is compact."""
    pad = " " * (indent + 1)
    if isinstance(v, dict) and v:
        return ("{\n" + ",\n".join(pad + json.dumps(k, ensure_ascii=False) + ": " + _emit(x, indent + 1)
                                   for k, x in v.items()) + "\n" + " " * indent + "}")
    if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
        return "[\n" + ",\n".join(pad + json_compact(x) for x in v) + "\n" + " " * indent + "]"
    return json_compact(v)


def manifest(data):
    """THE MANIFEST: what each language's documentation and adapter reads (the public rows; `listed` false rows,
    lowerings, switches and notes are the core's own)."""
    h, st, bl = data["hf_architectures"], data["weight_formats"]["safetensors"], data["own_formats"]["byte_lm"]
    root = {
        "generated": GENERATED + "; do not edit",
        "schema": SCHEMA,
        "onnx_ops": [{"op": r["op"], "subset": r["subset"]} for r in _listed(data)],
        "hf_architectures": {
            "position_ceiling": h["position_ceiling"],
            "interface_defaults": h["interface_defaults"],
            "fixed_today": h["fixed_today"],
            "families": [{"model_type": r["model_type"], "tokenizer": r["tokenizer"], "note": r["note"],
                          "refused": r.get("refused", False)} for r in h["families"]],
            "layer_tables": h["layer_tables"],
        },
        "weight_formats": {"safetensors": {
            "single_name": st["single_name"], "index_name": st["index_name"],
            "dtypes": [{k: r[k] for k in ("dtype", "typestr", "view", "itemsize", "storage")} for r in st["dtypes"]],
        }},
        "tokenizers": {"patterns": [{"name": r["name"], "code": r["code"], "spellings": r["spellings"]}
                                    for r in data["tokenizers"]["patterns"]]},
        "own_formats": {"byte_lm": {k: bl[k] for k in ("format", "tokenizer", "note", "fixed", "layer")}},
        # lane onnx-port: the classical ONNX-ML models a model file load reads (and exporters.onnx.write writes)
        "onnx_ml_ops": [{"op": r["op"], "estimator": r["estimator"], "subset": r["subset"]}
                        for r in data["onnx_ml_ops"]["ops"]],
    }
    return _emit(root, 0) + "\n"


# -- Mojo

def mojo_esc(text):
    return text.replace("\\", "\\\\").replace('"', '\\"')


def mojo_str(text):
    return '"' + mojo_esc(text) + '"'


def mojo_float(x):
    return repr(float(x))


def _fn_text(name, doc, arg, values):
    out = ["def %s(%s: Int) -> String:" % (name, arg), '    """%s"""' % doc]
    for i, v in enumerate(values):
        if v:
            out += ["    if %s == %d:" % (arg, i), "        return String(%s)" % mojo_str(v)]
    return out + ['    return String("")', "", ""]


def _fn_int(name, doc, arg, values, default):
    out = ["def %s(%s: Int) -> Int:" % (name, arg), '    """%s"""' % doc]
    for i, v in enumerate(values):
        if v != default:
            out += ["    if %s == %d:" % (arg, i), "        return %d" % v]
    return out + ["    return %d" % default, "", ""]


def _fn_float(name, doc, values):
    out = ["def %s(row: Int) -> Float64:" % name, '    """%s"""' % doc]
    for i, v in enumerate(values):
        if v is not None:
            out += ["    if row == %d:" % i, "        return %s" % mojo_float(v)]
    return out + ["    return 0.0", "", ""]


def _fn_bool(name, doc, values, default):
    out = ["def %s(row: Int) -> Bool:" % name, '    """%s"""' % doc]
    rows = [i for i, v in enumerate(values) if v != default]
    if rows:
        out += ["    if " + " or ".join("row == %d" % i for i in rows) + ":",
                "        return %s" % ("False" if default else "True")]
    return out + ["    return %s" % ("True" if default else "False"), "", ""]


def _fn_find(name, doc, arg, values):
    out = ["def %s(%s: String) -> Int:" % (name, arg), '    """%s"""' % doc]
    for i, v in enumerate(values):
        out += ["    if %s == %s:" % (arg, mojo_str(v)), "        return %d" % i]
    return out + ["    return -1", "", ""]


def _fn_nested(name, doc, outer, inner, tables):
    out = ["def %s(%s: Int, %s: Int) -> String:" % (name, outer, inner), '    """%s"""' % doc]
    for t, values in enumerate(tables):
        out += ["    if %s == %d:" % (outer, t)]
        for i, v in enumerate(values):
            out += ["        if %s == %d:" % (inner, i), "            return String(%s)" % mojo_str(v)]
    return out + ['    return String("")', "", ""]


def _value_kind(v):
    if v is None:
        return 1
    if isinstance(v, bool):
        return 2
    if _is_int(v):
        return 3
    if isinstance(v, float):
        return 4
    return 5


def _fn_values(stem, what, values):
    """Four functions over one table of option values (`values[i]` the value of row i, or the marker `_ABSENT` when
    the table does not give it): kind, int (a bool as 1 / 0), float, text."""
    kinds = [0 if v is _ABSENT else _value_kind(v) for v in values]
    ints = [int(v) if k in (2, 3) else 0 for k, v in zip(kinds, values)]
    floats = [v if k == 4 else None for k, v in zip(kinds, values)]
    texts = [v if k == 5 else "" for k, v in zip(kinds, values)]
    return (_fn_int(stem + "_kind", "The IMPORT_VALUE_* kind of %s." % what, "row", kinds, 0)
            + _fn_int(stem + "_int", "The int (a bool as 1 or 0) of %s; 0 for another kind." % what, "row", ints, 0)
            + _fn_float(stem + "_float", "The float of %s; 0.0 for another kind." % what, floats)
            + _fn_text(stem + "_text", "The text of %s; empty for another kind." % what, "row", texts))


_ABSENT = object()


def mojo_text(data, manifest_text):
    ops = data["onnx_ops"]["ops"]
    h, st, bl = data["hf_architectures"], data["weight_formats"]["safetensors"], data["own_formats"]["byte_lm"]
    pats = data["tokenizers"]["patterns"]
    options = list(h["interface_defaults"])
    names = [r["dtype"] for r in st["dtypes"]]
    dtypes_text = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
    tables = list(h["layer_tables"].items())
    out = [
        "# SPDX-License-Identifier: Apache-2.0",
        "# GENERATED by %s; do not edit (edit the JSON and rerun)." % GENERATED,
        '"""WHAT MOJOLEARN IMPORTS: the typed table the core reads (core/schema/imports/*.json; lane FORMATS). The ONNX',
        "operations a model import lowers, the Hugging Face architectures the model loader plans, the safetensors storage",
        "types, the tokenizer pre-tokenization patterns, the byte-LM checkpoint format, and the manifest text the C function",
        "`supported_formats` answers (capi/mojolearn_import_formats.json, byte for byte). Rows are numbered in the JSON's",
        "order. Every function is a pure function of its arguments and holds no state (a second image compiling this file",
        "in holds none). A lookup by name is a chain of compares, run once per imported node, config or tensor header,",
        'never per element."""',
        "",
        "# ---- ONNX operations (onnx_ops.json)",
        "",
        "#: how an op is imported (`import_onnx_lowering`): passed by autograd/import_lower.mojo `_in_table`, or only",
        "#: inside the boolean-mask rewrite (autograd/import_masked.mojo)",
        "comptime IMPORT_ONNX_LOWERING_TABLE = %d" % LOWERINGS["table"],
        "comptime IMPORT_ONNX_LOWERING_MASKED_IDIOM = %d" % LOWERINGS["masked_idiom"],
        "comptime IMPORT_ONNX_ROWS = %d" % len(ops),
        "",
        "",
    ]
    out += _fn_text("import_onnx_op", "The ONNX operation name of a row.", "row", [r["op"] for r in ops])
    out += _fn_text("import_onnx_subset", "The subset of attribute values and input shapes the import accepts; empty "
                    "for a row that is not listed.", "row", [r.get("subset", "") for r in ops])
    out += _fn_bool("import_onnx_listed", "True when mojolearn.importers.supported_ops() lists the row.",
                    [r.get("listed", True) for r in ops], True)
    out += _fn_int("import_onnx_lowering", "IMPORT_ONNX_LOWERING_TABLE or IMPORT_ONNX_LOWERING_MASKED_IDIOM.", "row",
                   [LOWERINGS[r.get("lowering", "table")] for r in ops], LOWERINGS["table"])
    out += _fn_text("import_onnx_switch", "The comptime switch of autograd/import_lower.mojo that decides whether "
                    "`_in_table` accepts the row's op; empty for none.", "row", [r.get("switch", "") for r in ops])
    out += _fn_find("import_onnx_row", "The row of an ONNX operation name, -1 for none.", "op", [r["op"] for r in ops])
    out += ["# ---- Hugging Face architectures (hf_architectures.json)", "",
            "#: the kind of an option value (the numbering of CONFIG_ABSENT .. CONFIG_STR,"
            " transformer/hf_config_plan.mojo)"]
    out += ["comptime IMPORT_VALUE_%s = %d" % kv for kv in VALUE_KINDS]
    out += ["comptime IMPORT_HF_POSITION_CEILING = %d" % h["position_ceiling"],
            "comptime IMPORT_HF_ROWS = %d" % len(h["families"]), "", ""]
    out += _fn_text("import_hf_model_type", "The config.json model_type of a row.", "row",
                    [r["model_type"] for r in h["families"]])
    out += _fn_text("import_hf_tokenizer", "The tokenizer family of a row.", "row",
                    [r["tokenizer"] for r in h["families"]])
    out += _fn_text("import_hf_note", "The one-line note of a row.", "row", [r["note"] for r in h["families"]])
    out += _fn_bool("import_hf_refused", "True when the planner refuses the whole family by name.",
                    [r.get("refused", False) for r in h["families"]], False)
    out += _fn_find("import_hf_row", "The row of a model_type, -1 for none.", "model_type",
                    [r["model_type"] for r in h["families"]])
    out += ["#: the block interface's options, in interface_defaults' order",
            "comptime IMPORT_HF_OPTION_ROWS = %d" % len(options), "", ""]
    out += _fn_text("import_hf_option", "The interface option name of a row.", "row", options)
    out += _fn_values("import_hf_default", "the option's interface default",
                      [h["interface_defaults"][k] for k in options])
    out += _fn_values("import_hf_fixed", "what today's TransformerBlock fixes the option to (IMPORT_VALUE_ABSENT: it "
                      "accepts the option)", [h["fixed_today"].get(k, _ABSENT) for k in options])
    out += ["#: the checkpoint layer tables, in layer_tables' order",
            "comptime IMPORT_HF_LAYER_TABLES = %d" % len(tables), "", ""]
    out += _fn_text("import_hf_layer_table", "The name of a layer table.", "table", [n for n, _ in tables])
    out += _fn_int("import_hf_layer_entries", "The entries of a layer table.", "table", [len(r) for _, r in tables], 0)
    out += _fn_nested("import_hf_layer_key", "The block key of an entry.", "table", "entry",
                      [[k for k, _ in r] for _, r in tables])
    out += _fn_nested("import_hf_layer_name", "The checkpoint name of an entry ({i}: the layer index).", "table",
                      "entry", [[n for _, n in r] for _, r in tables])
    out += ["# ---- safetensors (weight_formats.json)", "",
            "comptime IMPORT_SAFETENSORS_SINGLE_NAME = %s" % mojo_str(st["single_name"]),
            "comptime IMPORT_SAFETENSORS_INDEX_NAME = %s" % mojo_str(st["index_name"]),
            "comptime IMPORT_SAFETENSORS_ROWS = %d" % len(st["dtypes"]),
            "#: the storage dtypes in words, as the reader's refusal names them",
            "comptime IMPORT_SAFETENSORS_DTYPES_TEXT = %s" % mojo_str(dtypes_text), "", ""]
    out += _fn_text("import_safetensors_dtype", "The safetensors dtype name of a row.", "row", names)
    out += _fn_text("import_safetensors_typestr", "The Array typestr of a row.", "row",
                    [r["typestr"] for r in st["dtypes"]])
    out += _fn_text("import_safetensors_view", "The memoryview cast code of a row.", "row",
                    [r["view"] for r in st["dtypes"]])
    out += _fn_int("import_safetensors_itemsize", "The bytes per element of a row.", "row",
                   [r["itemsize"] for r in st["dtypes"]], 0)
    out += _fn_text("import_safetensors_storage", "The code the reader reads a row's stored words as.", "row",
                    [r["storage"] for r in st["dtypes"]])
    out += _fn_find("import_safetensors_row", "The row of a safetensors dtype name, -1 for none.", "dtype", names)
    out += ["# ---- tokenizer patterns (tokenizers.json)", "",
            "comptime IMPORT_TOKENIZER_ROWS = %d" % len(pats), "", ""]
    out += _fn_text("import_tokenizer_pattern", "The pattern name of a row.", "row", [r["name"] for r in pats])
    out += _fn_int("import_tokenizer_code", "The core's code of a row (tokenizer/impl/pretokenize.mojo PATTERN_*).",
                   "row", [r["code"] for r in pats], -1)
    out += _fn_int("import_tokenizer_spellings", "The regex spellings of a row.", "row",
                   [len(r["spellings"]) for r in pats], 0)
    out += _fn_nested("import_tokenizer_spelling", "Spelling k of a row (0 is canonical).", "row", "k",
                      [r["spellings"] for r in pats])
    out += _fn_find("import_tokenizer_row", "The row of a pattern name, -1 for none.", "name", [r["name"] for r in pats])
    spelled = [(s, i) for i, r in enumerate(pats) for s in r["spellings"]]
    out += ["def import_tokenizer_spelling_row(spelling: String) -> Int:",
            '    """The row of the pattern a regex spelling names, -1 for none."""']
    for s, i in spelled:
        out += ["    if spelling == %s:" % mojo_str(s), "        return %d" % i]
    out += ["    return -1", "", ""]
    fixed = list(bl["fixed"])
    out += ["# ---- the byte-LM checkpoint format (own_formats.json)", "",
            "comptime IMPORT_BYTE_LM_FORMAT = %s" % mojo_str(bl["format"]),
            "comptime IMPORT_BYTE_LM_TOKENIZER = %s" % mojo_str(bl["tokenizer"]),
            "comptime IMPORT_BYTE_LM_NOTE = %s" % mojo_str(bl["note"]),
            "comptime IMPORT_BYTE_LM_FIXED_ROWS = %d" % len(fixed),
            "comptime IMPORT_BYTE_LM_LAYER_ROWS = %d" % len(bl["layer"]), "", ""]
    out += _fn_text("import_byte_lm_fixed", "The config field name of a fixed row.", "row", fixed)
    out += _fn_values("import_byte_lm_fixed", "the one value the stack spells for the field",
                      [bl["fixed"][k] for k in fixed])
    out += _fn_text("import_byte_lm_layer_key", "The block key of a layer entry.", "row", [k for k, _ in bl["layer"]])
    out += _fn_text("import_byte_lm_layer_name", "The checkpoint name of a layer entry ({i}: the layer index).", "row",
                    [n for _, n in bl["layer"]])
    out += ["# ---- THE MANIFEST (capi/mojolearn_import_formats.json, byte for byte): what `supported_formats` answers",
            "", "comptime IMPORT_FORMATS_MANIFEST = ("]
    out += ['    "%s\\n"' % mojo_esc(line) for line in manifest_text.split("\n")[:-1]]
    out += [")", "#: the bytes the C function's result buffer holds (its schema's bound)",
            "comptime IMPORT_FORMATS_MANIFEST_CAPACITY = %d" % MANIFEST_CAPACITY]
    return "\n".join(out) + "\n"


# -- the docs page and the R page

def _cell(text):
    return text.replace("|", "\\|")


def doc_text(data):
    h, st, bl = data["hf_architectures"], data["weight_formats"]["safetensors"], data["own_formats"]["byte_lm"]
    out = [
        "% GENERATED by " + GENERATED + "; do not edit (edit the JSON and rerun).",
        "",
        "# What Mojolearn imports",
        "",
        "Models and weights trained elsewhere come into Mojolearn in the formats below. Each list is the one the",
        "importers themselves read, so it is always the list of the installed version.",
        "",
        "## ONNX operations",
        "",
        "`mojolearn.import_model` imports an ONNX model whose nodes all use these operations, each within the subset",
        "shown. `mojolearn.importers.supported_ops()` returns the same table. A model that uses anything else raises",
        "`mojolearn.importers.UnsupportedModel`, which names every node the import cannot run.",
        "",
        "| Operation | Supported subset |",
        "|---|---|",
    ]
    out += ["| `%s` | %s |" % (r["op"], _cell(r["subset"])) for r in _listed(data)]
    out += ["", "## Classical ONNX models", "",
            "An `.onnx` file holding one of these ONNX-ML models loads with `mojolearn.load_model` (or the estimator's",
            "own `load`) as the estimator shown, which then predicts with its own kernels: the same bits on every",
            "device in `identical` mode. `mojolearn.exporters.onnx.write` writes the same operators. A form the",
            "estimator cannot compute exactly is refused in `identical` and rounded to float32 in `fast`.",
            "", "| Operator | Loads as | Supported subset |", "|---|---|---|"]
    out += ["| `%s` | %s | %s |" % (r["op"], _cell(r["estimator"]), _cell(r["subset"]))
            for r in data["onnx_ml_ops"]["ops"]]
    out += ["", "## Hugging Face models", "",
            "`mojolearn.models.CausalLM.load` builds a model from a directory holding `config.json` and its safetensors",
            "weights. The `model_type` in `config.json` selects the row; any other `model_type` is refused by name.",
            "", "| `model_type` | Tokenizer | Notes |", "|---|---|---|"]
    out += ["| `%s` | %s | %s |" % (r["model_type"], _cell(r["tokenizer"]), _cell(r["note"]))
            for r in h["families"] if not r.get("refused", False)]
    out += ["", "## Weights", "",
            "Weights are read from `%s`, or from the shards that `%s` lists. These storage types are"
            % (st["single_name"], st["index_name"]),
            "read:", "", "| dtype | Bytes per element |", "|---|---|"]
    out += ["| `%s` | %d |" % (r["dtype"], r["itemsize"]) for r in st["dtypes"]]
    out += ["", "## Tokenizers", "",
            "`mojolearn.models.Tokenizer.from_pretrained` reads a Hugging Face `tokenizer.json` and gives the ids and the",
            "text Hugging Face's library gives. It runs the file's steps in the file's order, any step after any other:",
            "",
            "- `normalizer`: `NFC`, `NFD`, `NFKC`, `NFKD`, `Lowercase`, `Strip`, `StripAccents`, `Prepend`, `Replace`,",
            "  `BertNormalizer`, `Nmt`, `Precompiled`, `ByteLevel`;",
            "- `pre_tokenizer`: `ByteLevel`, `Split` (a string or a regular expression, every behavior, `invert`),",
            "  `Digits`, `Punctuation`, `Whitespace`, `WhitespaceSplit`, `BertPreTokenizer`, `Metaspace`,",
            "  `CharDelimiterSplit`, `UnicodeScripts`, `FixedLength`;",
            "- `model`: `BPE` (with `byte_fallback`, `continuing_subword_prefix`, `end_of_word_suffix`, `unk_token`,",
            "  `fuse_unk`, `ignore_merges`), `WordPiece`, `Unigram`, `WordLevel`;",
            "- `post_processor`: `TemplateProcessing`, `BertProcessing`, `RobertaProcessing`, `ByteLevel`;",
            "- `decoder`: `ByteLevel`, `WordPiece`, `Metaspace`, `BPEDecoder`, `CTC`, `Replace`, `ByteFallback`, `Fuse`,",
            "  `Strip`;",
            "",
            "and a `Sequence` of any of them. Added tokens are matched as Hugging Face's `encode` matches them, with their",
            "`normalized`, `single_word`, `lstrip` and `rstrip`: the special ones too, unless `split_special_tokens=True` (their",
            "characters are then ordinary text, for untrusted input). A truncation or padding stored in the file is not",
            "applied. `model.dropout` is refused, because it makes encoding random, and so is a regular expression with a",
            "back reference, a conditional, `\\K`, `\\G` or `\\X`.",
            "",
            "A byte-level BPE file whose cut is one of these patterns also encodes and decodes on the GPU",
            "(`mojolearn.models.tokenizer.pattern_name` names the pattern of a regex):",
            ""]
    out += ["- `%s`: %s" % (r["name"], ", ".join("`%s`" % s for s in r["spellings"]))
            for r in data["tokenizers"]["patterns"]]
    out += [
            "",
            "The release check compares these public files with Hugging Face's own ids: GPT-2, RoBERTa, BART, Pythia,",
            "Mamba (the GPT-NeoX vocabulary), OLMo, Phi-2, Phi-3, Falcon-RW, BLOOM, SmolLM, SmolLM2, StarCoder2, Qwen2.5,",
            "Qwen3, Llama 2, Llama 3.2, TinyLlama, Mistral, Gemma 2, DeepSeek-Coder, DeepSeek-V3, CLIP, Whisper, BERT,",
            "DistilBERT, MiniLM, T5, ALBERT and XLM-RoBERTa."]
    out += ["", "## Mojolearn's byte-level checkpoints", "",
            'A directory whose `config.json` has `"format": "%s"` loads with `mojolearn.models.CausalLM.load` as a'
            % bl["format"],
            "Hugging Face directory does.", "", "| Format | Tokenizer | Notes |", "|---|---|---|",
            "| `%s` | %s | %s |" % (bl["format"], _cell(bl["tokenizer"]), _cell(bl["note"]))]
    return "\n".join(out) + "\n"


def rd(text):
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("{", "\\{").replace("}", "\\}")


def rd_text(data):
    h, st, bl = data["hf_architectures"], data["weight_formats"]["safetensors"], data["own_formats"]["byte_lm"]
    out = [
        "% GENERATED by " + GENERATED + "; do not edit.",
        "\\name{import_formats}",
        "\\alias{import_formats}",
        "\\title{What Mojolearn imports}",
        "\\description{The formats of models and weights trained elsewhere that the Mojolearn core reads. Each list is "
        "the one the importers themselves read.}",
        "\\section{ONNX operations}{",
        "An ONNX model imports when every node uses one of these operations, within the subset shown.",
        "\\describe{",
    ]
    out += ["\\item{\\code{%s}}{%s}" % (rd(r["op"]), rd(r["subset"])) for r in _listed(data)]
    out += ["}", "}", "\\section{Classical ONNX models}{",
            "An ONNX file holding one of these ONNX-ML models loads as the estimator named (loads as; subset).",
            "\\describe{"]
    out += ["\\item{\\code{%s}}{%s; %s}" % (rd(r["op"]), rd(r["estimator"]), rd(r["subset"]))
            for r in data["onnx_ml_ops"]["ops"]]
    out += ["}", "}", "\\section{Hugging Face models}{",
            "A directory holding \\code{config.json} and its safetensors weights loads when its \\code{model_type} is "
            "one of these (tokenizer family; note).",
            "\\describe{"]
    out += ["\\item{\\code{%s}}{%s; %s}" % (rd(r["model_type"]), rd(r["tokenizer"]), rd(r["note"]))
            for r in h["families"] if not r.get("refused", False)]
    out += ["}", "}", "\\section{Weights}{",
            "Weights are read from \\code{%s}, or from the shards that \\code{%s} lists, stored as one of these types "
            "(bytes per element)." % (rd(st["single_name"]), rd(st["index_name"])),
            "\\describe{"]
    out += ["\\item{\\code{%s}}{%d}" % (rd(r["dtype"]), r["itemsize"]) for r in st["dtypes"]]
    out += ["}", "}", "\\section{Tokenizers}{",
            "A byte-level BPE \\code{tokenizer.json} reads when its pre-tokenization pattern is one of these: %s."
            % ", ".join("\\code{%s}" % rd(r["name"]) for r in data["tokenizers"]["patterns"]),
            "}", "\\section{Mojolearn's byte-level checkpoints}{",
            "A directory whose \\code{config.json} has the format \\code{%s} loads as a Hugging Face directory does "
            "(tokenizer family %s; %s)." % (rd(bl["format"]), rd(bl["tokenizer"]), rd(bl["note"])),
            "}"]
    return "\n".join(out) + "\n"


def outputs(data):
    """{relative path: text} of every generated file."""
    api = manifest(data)
    if len(api.encode("utf-8")) > MANIFEST_CAPACITY:
        problem(API_OUT, "the manifest has %d bytes, above MANIFEST_CAPACITY %d (the C function's result buffer): "
                "raise both together" % (len(api.encode("utf-8")), MANIFEST_CAPACITY))
    return {MOJO_OUT: mojo_text(data, api), API_OUT: api, DOC_OUT: doc_text(data),
            RD_OUT: rd_text(data)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", default=str(REPO))
    args = ap.parse_args(argv)
    root = Path(args.root)
    del _PROBLEMS[:]
    data = load(root)
    if _PROBLEMS:
        for text in _PROBLEMS:
            print("RULE ZERO %s" % text)
        print("gen_import_formats: %d problems" % len(_PROBLEMS))
        return 1
    drift(data, root)
    files = outputs(data)
    page_problems(files[DOC_OUT], excluded_names(root))
    for text in _PROBLEMS:
        print("PROBLEM %s" % text)
    differ = 0
    for rel, text in files.items():
        path = root / rel
        old = path.read_text() if path.exists() else None
        if old == text:
            continue
        if args.check:
            print("FORMATS %s differs from %s/*.json: run python3 tools/ops/gen_import_formats.py" % (rel, DATA_DIR))
            differ += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print("gen_import_formats: wrote %s" % rel)
    print("gen_import_formats: %d files differ, %d problems" % (differ, len(_PROBLEMS)))
    return 1 if differ or _PROBLEMS else 0


if __name__ == "__main__":
    sys.exit(main())
