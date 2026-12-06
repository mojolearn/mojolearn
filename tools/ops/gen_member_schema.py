#!/usr/bin/env python3
"""THE ESTIMATOR SCHEMA GENERATOR (lane CAPI, 2026-12-05).

core/schema/<family>.json is the single source of truth of a public estimator's hyperparameters (names as the
Python surface spells them, readings, defaults, the refusal texts and order of the Python door, the NEW-word
packing), its methods (member operations, input / output roles) and its fitted attributes (export blocks).
This tool reads every file (imports nothing of the package, compiles nothing) and writes:

    core/member_schema_table.mojo     the table core reads (core/member_schema.mojo packs named values with it)
    capi/mojolearn_estimators.h       the C section: one #define set per estimator, and its parameters,
                                      methods and attributes as a comment table (included by mojolearn_core.h)
    capi/mojolearn_api.json           THE MANIFEST (lane ADAPTER-GEN): the adapter-facing view every language's
                                      wrappers are generated from (tools/ops/gen_adapters.py): ABI version, schema
                                      hash, per estimator its params in SIGNATURE order (value type, default,
                                      choices, keyword-only, stage, doc), methods (operation, inputs, output dtype
                                      / shape rule / role, fit_output) and attributes (shape rule, dtype, doc). No
                                      door-internal text and no word number.
    (and CHECKS, also in --check, that every schema estimator's Python class, its "python" module read with ast and
    never imported, has exactly the JSON's "signature": the names, their order, the keyword-only mark and the
    defaults: DEFAULTS CANNOT DRIFT, lane ADAPTER-GEN item 6)
    capi/tests/conformance.json       THE CONFORMANCE CASES (language-neutral): per estimator a construction with
                                      the defaults and one refusal (parameter, value, stage, the core's exact text)
                                      on a shared fixture; capi/tests/conformance.h is the same data for C. The C
                                      smoke and the R tests replay them; a new adapter's runner replays them too.

    python3 tools/ops/gen_member_schema.py            write both
    python3 tools/ops/gen_member_schema.py --check    rc 1 when a file differs from what the JSON gives
                                                      (tools/ops/merge_checks.sh `schema`), or a JSON is invalid

THE JSON (one file per family; core/schema/scaler.json is the smallest example, forest.json the largest):
  {"family": "<MEMBER_FAMILY_ suffix>", "source": "<where the truth was read: class signature, door unpack>",
   "estimators": [{"name": <Python class>, "kind": <kind word>, "role": transformer | clusterer | regressor | classifier,
                   "python": <bindings/mojolearn/<module>.py of the class>, "doc": <the class's first line>,
                   "signature": [<the Python __init__'s names in order; "*" before the keyword-only ones>],
                   "words": <NEW word count before any slots>,
                   "fixed": {"<word>": value}, "slots": {"head", "count", "count_word"} (forests only),
                   "fixed_slots": {"<slot>": int},
                   "params": [<in the order the Python door CHECKS them>],
                   "methods": [{"name", "op", "fit_output"?, "inputs", "output", "role"?}],
                   "attributes": [{"name", "block" | "shape_query", "row"? "at"?, "shape", "dtype"}]}],
  a method: "op" / "fit_output" a MEMBER_OP_ suffix; "inputs" ["X:F32[n,d]", "y:F32[n]" | "y:I32codes[n]" (class
            codes) | "y:labels[n]" (class codes, or the caller's NUMERIC labels the core encodes: lane CORE-ADMIT),
            "sample_weight:F32[n]?" (? optional)]; "output" "self" | "F64" (a scalar: score) | "<dtype>[n,..]"
            (rows x columns: ask mojolearn_member_outputs); "role" values (absent) | class_codes | cluster_labels;
            "params" (the fit method only: its KEYWORD parameters, in the constructor's param format, keyword-only,
            each packed {"option": k} into the member's option words of that fit, MEMBER_FIT_OPTIONS; lane
            CORE-ADMIT). The table carries them as words (core/member_schema_types.mojo SchemaMethod).
  an attribute: "block" a MEMBER_BLOCK_ suffix, whole or its "row" / element "at" / "lead" (the first `outputs`
            elements from element "lead": one per target); or "labels": true with dtype "labels" (the classes of a
            fit on numeric labels, float64 or int64 as the labels were); or "shape_query" features |
            outputs | classes (a scalar I64). core/member_schema_run.mojo reads it BY NAME (SchemaAttribute).
   "stages": "<where the Python door raises each stage's checks>"}
  a param: {"name", "stage": construct | fit | fit_xy | fit_data (WHEN the Python surface raises its checks:
            the constructor; fit before any data; fit after X and y, before the weights; fit after every data
            check), "type": ignored | truthy | number | enum | mode | device | refuse_unless_default |
            max_leaves | max_features, "default": JSON value (true/false -> bool, int, float, string, null),
            "kind_texts": [5 texts for a value of kind int, float, bool, text, None; "" = accepted],
            "pack": {"word": i} | {"word_bits": i} | {"slot": k} | {"append_slot": true} (absent: none),
            "truncate": true (number read by Python int()), "none": number (None packs it),
            "min" / "max": {"value", "inclusive", "text"}, "nan_refused": true (the door's test is "inside the range", so
            NaN fails it with the low text; without it NaN passes, as an "outside" test such as alpha < 0), "spellings": {text: code}, "refused": {text: refusal},
            "enum_text", "refuse_if": "truthy" | "not_none", "refuse_text", "requires": {"param", "text"},
            "c_refused": {text: refusal} (a spelling Python takes that the C path cannot serve yet),
            "range_after": "<a later param of the same stage>" (a number's min / max checked right after that
            param's checks, its kind and reading at its own place: a door that range-checks later than it
            kind-checks), "count_text" (max_features: an int count outside [1, {n_features}] at fit_data),
            "value": the adapter-facing value type ("bool", "int", "float", "str", "None", "array", "dict" joined
            by "|": "int|None"), "doc": one line (the Python docstring's first sentence)}
  an attribute also carries "doc" (one line).
  Texts take {repr} {str} {type} {estimator}.
  ABI 7 (lane CAPI-DEVICES): the FILE carries "devices" (["cpu", "gpu"]: the columns its member family has kernels
  for) and "modes" (["identical", "fast"]), the manifest's per-estimator "devices" / "modes" (the family needs its
  route row in core/member_route_resolve.mojo first: MEMBER_ROUTE_FAMILIES); an estimator may carry "mode_word"
  {"word": i, "identical": v, "fast": v} (the NEW word its member reads the run's numeric mode from: the staged path
  writes the library's mode there); an enum param may carry "fast_spellings" {text: code} (a spelling whose meaning
  follows the run's mode: inference_engine "auto" is "parallel_groves" in fast). The conformance cases gain "digest",
  "device" and "mode" (`column_cases`), their texts read from the core's one-line constants.

The families are independent units but there are four small files: serial by nature (well under a second).
"""
import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCHEMA_DIR = REPO / "core" / "schema"
MOJO_OUT = REPO / "core" / "member_schema_table.mojo"
C_OUT = REPO / "capi" / "mojolearn_estimators.h"
API_OUT = REPO / "capi" / "mojolearn_api.json"
CONFORMANCE_OUT = REPO / "capi" / "tests" / "conformance.json"
CONFORMANCE_C_OUT = REPO / "capi" / "tests" / "conformance.h"
CAPI_ABI = REPO / "capi" / "capi_abi.mojo"
ROUTE_RESOLVE = REPO / "core" / "member_route_resolve.mojo"
ROUTE_RULE = REPO / "core" / "member_route_rule.mojo"
DEVICE_ROUTE = REPO / "core" / "device_route.mojo"
FAMILIES = REPO / "core" / "member_families.mojo"
MEMBER_ABI = REPO / "core" / "member_abi.mojo"

READS = {"ignored": "SCHEMA_IGNORED", "truthy": "SCHEMA_TRUTHY", "number": "SCHEMA_NUMBER", "enum": "SCHEMA_ENUM",
         "mode": "SCHEMA_MODE", "device": "SCHEMA_DEVICE", "refuse_unless_default": "SCHEMA_REFUSE_UNLESS_DEFAULT",
         "max_leaves": "SCHEMA_MAX_LEAVES", "max_features": "SCHEMA_MAX_FEATURES", "numbers": "SCHEMA_NUMBERS"}
PACKS = {"word": "SCHEMA_PACK_WORD", "word_bits": "SCHEMA_PACK_WORD_BITS", "slot": "SCHEMA_PACK_SLOT",
         "append_slot": "SCHEMA_PACK_APPEND_SLOT", "words": "SCHEMA_PACK_WORDS"}
# The value kinds, in SCHEMA_VALUE_* order (core/member_schema_types.mojo). A param's "kind_texts" lists the first
# five (the Python kinds); the sixth, NUMBERS (a tuple of numbers, lane AUDIT-GEN), may be given as a sixth text,
# else it is derived (`numbers_text`).
KIND_WORDS = ["SCHEMA_VALUE_INT", "SCHEMA_VALUE_FLOAT", "SCHEMA_VALUE_BOOL", "SCHEMA_VALUE_TEXT", "SCHEMA_VALUE_NONE",
              "SCHEMA_VALUE_NUMBERS"]
STAGES = {"construct": "SCHEMA_STAGE_CONSTRUCT", "fit": "SCHEMA_STAGE_FIT", "fit_xy": "SCHEMA_STAGE_FIT_XY",
          "fit_data": "SCHEMA_STAGE_FIT_DATA"}
OPS = {"FIT", "PREDICT", "PREDICT_PROBA", "DECISION", "SCORE", "TRANSFORM", "INVERSE_TRANSFORM", "PARTIAL_FIT",
       "PREDICT_STD", "SCORE_SAMPLES"}
# A method's inputs, output form and role; an attribute's storage (core/member_schema_types.mojo SCHEMA_INPUT_* ...).
INPUT_BITS = {"X": 1, "y": 2, "codes": 4, "sample_weight": 8, "labels": 16}
OUTPUT_FORMS = {"self": 0, "rows": 1, "scalar": 2}
ROLES = {"values": 0, "class_codes": 1, "cluster_labels": 2}
CLASSES_LABELS = -1  # core/member_labels.mojo MEMBER_CLASSES_LABELS (`core_words_agree` checks it)
ATTR_SOURCES = {"block": 0, "row": 1, "at": 2, "shape": 3, "lead": 4, "labels": 5}
SHAPE_QUERIES = {"features": 0, "outputs": 1, "classes": 2}
DTYPES = ("F32", "F64", "I32", "I64", "U8", "labels")  # "labels": the fit's own label dtype (F64 or I64), -1
INPUT_RE = re.compile(r"^(X|y|sample_weight):(F32|I32codes|labels)\[([a-z,]+)\](\??)$")
OUTPUT_RE = re.compile(r"^(F32|F64|I32|I64)(?:\[([a-z,]+)\])?$")


class SchemaError(Exception):
    pass


def mojo_str(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def mojo_float(x):
    r = repr(float(x))
    return r if r not in ("inf", "-inf", "nan") else {"inf": "Float64.MAX", "-inf": "-Float64.MAX"}[r]


def value_words(v):
    """(SCHEMA_VALUE_* name, number, text) of a JSON default (a list: a NUMBERS default, its elements apart)."""
    if isinstance(v, list):
        if not v or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            raise SchemaError("default %r: a list default is a nonempty tuple of numbers" % (v,))
        return "SCHEMA_VALUE_NUMBERS", 0.0, ""
    if v is None:
        return "SCHEMA_VALUE_NONE", 0.0, ""
    if isinstance(v, bool):
        return "SCHEMA_VALUE_BOOL", 1.0 if v else 0.0, ""
    if isinstance(v, int):
        return "SCHEMA_VALUE_INT", float(v), ""
    if isinstance(v, float):
        return "SCHEMA_VALUE_FLOAT", v, ""
    if isinstance(v, str):
        return "SCHEMA_VALUE_TEXT", 0.0, v
    raise SchemaError("default %r is not a JSON scalar" % (v,))


def family_numbers():
    text = FAMILIES.read_text()
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^comptime MEMBER_FAMILY_(\w+) = (\d+)", text, re.M)}


def abi_numbers():
    """MEMBER_OP_* / MEMBER_BLOCK_* / the dtype words of core/member_abi.mojo, by their suffix."""
    text = MEMBER_ABI.read_text()
    found = {m.group(1): int(m.group(2)) for m in re.finditer(r"^comptime MEMBER_(\w+) = (\d+)", text, re.M)}
    return found


def method_words(m, abi):
    """(op, fit_output, inputs mask, output form, output dtype, role) of a JSON method (raises SchemaError)."""
    mask = 0
    for spec in m["inputs"]:
        found = INPUT_RE.match(spec)
        if not found:
            raise SchemaError("method %s: input %r is not name:F32[...] / y:I32codes[...] (? optional)" % (m["name"], spec))
        role, dtype = found.group(1), found.group(2)
        mask |= INPUT_BITS[role]
        if dtype in ("I32codes", "labels"):
            if role != "y":
                raise SchemaError("method %s: only y holds class codes or labels" % m["name"])
            mask |= INPUT_BITS["codes"]
            if dtype == "labels":
                mask |= INPUT_BITS["labels"]  # numeric labels too: the core encodes them (lane CORE-ADMIT)
    if m["output"] == "self":
        form, dtype = "self", -1
    else:
        found = OUTPUT_RE.match(m["output"])
        if not found:
            raise SchemaError("method %s: output %r is self, a dtype or dtype[rows,cols]" % (m["name"], m["output"]))
        form = "rows" if found.group(2) else "scalar"
        dtype = abi[found.group(1)]
    role = m.get("role", "values")
    if role not in ROLES:
        raise SchemaError("method %s: role %r (%s)" % (m["name"], role, " | ".join(ROLES)))
    fit_output = abi["OP_" + m["fit_output"]] if "fit_output" in m else 0
    return abi["OP_" + m["op"]], fit_output, mask, OUTPUT_FORMS[form], dtype, ROLES[role]


def attribute_words(a, abi):
    """(source, block, index, rank, dtype) of a JSON attribute (raises SchemaError)."""
    if a.get("dtype") not in DTYPES:
        raise SchemaError("attribute %s: dtype %r" % (a["name"], a.get("dtype")))
    rank = 0 if a["shape"] == "scalar" else len(a["shape"].strip("[]").split(","))
    if a.get("labels") or a["dtype"] == "labels":
        if not (a.get("labels") and a["dtype"] == "labels" and rank == 1):
            raise SchemaError("attribute %s: the classes of a labelled fit are \"labels\": true, dtype \"labels\", a "
                              "vector" % a["name"])
        return ATTR_SOURCES["labels"], 0, 0, rank, -1
    if "shape_query" in a:
        if a["shape_query"] not in SHAPE_QUERIES or rank != 0 or a["dtype"] != "I64":
            raise SchemaError("attribute %s: a shape query is a scalar I64 of features | outputs | classes" % a["name"])
        return ATTR_SOURCES["shape"], 0, SHAPE_QUERIES[a["shape_query"]], rank, abi[a["dtype"]]
    if "BLOCK_" + a.get("block", "") not in abi:
        raise SchemaError("attribute %s: block %r is not a MEMBER_BLOCK_" % (a["name"], a.get("block")))
    block = abi["BLOCK_" + a["block"]]
    if "row" in a:
        return ATTR_SOURCES["row"], block, int(a["row"]), rank, abi[a["dtype"]]
    if "at" in a:
        return ATTR_SOURCES["at"], block, int(a["at"]), rank, abi[a["dtype"]]
    if "lead" in a:
        if rank != 1:
            raise SchemaError("attribute %s: a \"lead\" attribute is a vector (one element per target)" % a["name"])
        return ATTR_SOURCES["lead"], block, int(a["lead"]), rank, abi[a["dtype"]]
    return ATTR_SOURCES["block"], block, 0, rank, abi[a["dtype"]]


def schema_hash(body):
    """THE SCHEMA HASH: the first 60 bits of the SHA-256 of the canonical JSON (keys sorted, no spaces, UTF-8) of
    the manifest's ADAPTER-VISIBLE body (`manifest_body`: every estimator's name, family, kind, role, doc, params
    in signature order with their value types, defaults, choices, keyword-only marks, stages and docs, methods,
    attributes, and the word tables), never of the JSON files as written: it changes when and only when data an
    adapter is generated from changes, not for a refusal text, a packing word, a "source" or "stages" note, key
    order, whitespace or a file name (lane AUDIT-GEN). A positive int64 the library (SCHEMA_HASH), the header
    (MOJOLEARN_SCHEMA_HASH) and the manifest carry, so an adapter generated from other data refuses at load."""
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return int(hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:15], 16)


def core_words_agree():
    """The generator's input / output / role / attribute words are core/member_schema_types.mojo's (the table and
    the manifest carry them as numbers)."""
    text = (REPO / "core" / "member_schema_types.mojo").read_text()
    core = {m.group(1): int(m.group(2)) for m in re.finditer(r"^comptime (SCHEMA_\w+) = (-?\d+)", text, re.M)}
    mine = {"SCHEMA_INPUT_X": INPUT_BITS["X"], "SCHEMA_INPUT_Y": INPUT_BITS["y"],
            "SCHEMA_INPUT_Y_CODES": INPUT_BITS["codes"], "SCHEMA_INPUT_WEIGHTS": INPUT_BITS["sample_weight"],
            "SCHEMA_OUTPUT_SELF": OUTPUT_FORMS["self"], "SCHEMA_OUTPUT_ROWS": OUTPUT_FORMS["rows"],
            "SCHEMA_OUTPUT_SCALAR": OUTPUT_FORMS["scalar"], "SCHEMA_ROLE_VALUES": ROLES["values"],
            "SCHEMA_ROLE_CLASS_CODES": ROLES["class_codes"], "SCHEMA_ROLE_CLUSTER_LABELS": ROLES["cluster_labels"],
            "SCHEMA_ATTR_BLOCK": ATTR_SOURCES["block"], "SCHEMA_ATTR_BLOCK_ROW": ATTR_SOURCES["row"],
            "SCHEMA_ATTR_BLOCK_AT": ATTR_SOURCES["at"], "SCHEMA_ATTR_SHAPE": ATTR_SOURCES["shape"],
            "SCHEMA_ATTR_BLOCK_LEAD": ATTR_SOURCES["lead"], "SCHEMA_ATTR_LABELS": ATTR_SOURCES["labels"],
            "SCHEMA_INPUT_Y_LABELS": INPUT_BITS["labels"]}
    for name, value in mine.items():
        if core.get(name) != value:
            raise SchemaError("core/member_schema_types.mojo %s = %s, the generator writes %d" % (name, core.get(name), value))
    labels = (REPO / "core" / "member_labels.mojo").read_text()
    found = re.search(r"^comptime MEMBER_CLASSES_LABELS = (-?\d+)", labels, re.M)
    if not found or int(found.group(1)) != CLASSES_LABELS:
        raise SchemaError("core/member_labels.mojo MEMBER_CLASSES_LABELS is not %d" % CLASSES_LABELS)


DEVICE_BITS = {"gpu": 1 << 0, "cpu": 1 << 1}       # 1 << DEVICE_* (core/device_route.mojo: GPU 0, CPU 1)
MODE_BITS = {"fast": 1 << 0, "identical": 1 << 1}  # 1 << mode (checks/numerics.mojo: FAST 0, IDENTICAL 1)


def family_serves(doc, name, fam):
    """The family file's "devices" and "modes" (ABI 7, lane CAPI-DEVICES): the columns and numeric modes its member
    family has kernels for, every estimator of the file alike (the manifest's per-estimator data). A family the core
    resolver does not route (core/member_route_resolve.mojo MEMBER_ROUTE_FAMILIES) may not name any: its row there
    comes first."""
    devices = doc.get("devices")
    modes = doc.get("modes")
    if (not isinstance(devices, list) or not devices or any(d not in DEVICE_BITS for d in devices)
            or len(set(devices)) != len(devices)):
        raise SchemaError("%s: \"devices\" is a nonempty list of %s" % (name, " / ".join(DEVICE_BITS)))
    if (not isinstance(modes, list) or not modes or any(m not in MODE_BITS for m in modes)
            or len(set(modes)) != len(modes)):
        raise SchemaError("%s: \"modes\" is a nonempty list of %s" % (name, " / ".join(MODE_BITS)))
    routed = re.search(r'^comptime MEMBER_ROUTE_FAMILIES = "([^"]*)"', ROUTE_RESOLVE.read_text(), re.M)
    if not routed or ("(%d)" % family_numbers()[fam]) not in routed.group(1):
        raise SchemaError("%s: family %s has no route row in %s (MEMBER_ROUTE_FAMILIES)" % (
            name, fam, ROUTE_RESOLVE.relative_to(REPO)))
    return devices, modes


def mask_of(names, bits):
    out = 0
    for n in names:
        out |= bits[n]
    return out


def load():
    core_words_agree()
    families = family_numbers()
    abi = abi_numbers()
    estimators = []
    for path in sorted(SCHEMA_DIR.glob("*.json")):
        doc = json.loads(path.read_text())
        fam = doc.get("family")
        if fam not in families:
            raise SchemaError("%s: family %r is not a MEMBER_FAMILY_ of core/member_families.mojo" % (path.name, fam))
        serves = family_serves(doc, path.name, fam)
        for e in doc["estimators"]:
            e["_family"] = families[fam]
            e["_family_name"] = fam
            e["_file"] = path.name
            e["_devices"], e["_modes"] = serves
            check(e)
            e["_methods"] = [method_words(m, abi) for m in e["methods"]]
            e["_attributes"] = [attribute_words(a, abi) for a in e["attributes"]]
            estimators.append(e)
    names = [e["name"] for e in estimators]
    if len(set(names)) != len(names):
        raise SchemaError("an estimator name appears twice: %s" % names)
    return estimators, schema_hash(manifest_body(estimators))


VALUE_PARTS = {"bool", "int", "float", "str", "None", "array", "dict", "tuple"}


def kind_texts(p):
    """The six kind texts of a param (SCHEMA_VALUE_* order): the JSON's, with a derived sixth (`numbers_text`)."""
    texts = list(p["kind_texts"])
    if len(texts) == 5:
        texts.append(numbers_text(p))
    return texts


def numbers_text(p):
    """The NUMBERS kind's text of a param whose JSON gives the five Python kinds only: accepted ("") by a numbers
    reading; else the text the param gives a str value when that text names no type (a tuple fails the same
    Python check: "copy, with_mean and with_std must be bools"), else a plain TypeError naming the value types."""
    if p["type"] == "numbers":
        return ""
    t = p["kind_texts"][3]
    if t and "str" not in t:
        return t
    return "TypeError: {estimator}: %s takes %s, not a tuple of numbers; got {repr}" % (
        p["name"], " or ".join(p.get("value", "").split("|")))
ROLES_OF_ESTIMATOR = {"transformer", "clusterer", "regressor", "classifier"}


def check(e):
    where = "%s %s" % (e["_file"], e.get("name"))
    for key in ("name", "kind", "role", "python", "doc", "signature", "words", "params", "methods", "attributes"):
        if key not in e:
            raise SchemaError("%s: no %r" % (where, key))
    if e["role"] not in ROLES_OF_ESTIMATOR:
        raise SchemaError("%s: role %r (%s)" % (where, e["role"], " | ".join(sorted(ROLES_OF_ESTIMATOR))))
    sig = [x for x in e["signature"] if x != "*"]
    if e["signature"].count("*") > 1 or sorted(sig) != sorted(q["name"] for q in e["params"]) or len(set(sig)) != len(sig):
        raise SchemaError("%s: signature %s names other parameters than params" % (where, e["signature"]))
    for a in e["attributes"]:
        if not a.get("doc"):
            raise SchemaError("%s: attribute %s: no doc" % (where, a["name"]))
    if "mode_word" in e:
        mw = e["mode_word"]
        if (not isinstance(mw, dict) or set(mw) != {"word", "identical", "fast"} or not isinstance(mw["word"], int)
                or not 0 <= mw["word"] < e["words"]):
            raise SchemaError("%s: mode_word is {\"word\": a NEW word below \"words\", \"identical\": its value, "
                              "\"fast\": its value}" % where)
    check_params(e, where, e["params"], "slots" in e, False)
    for m in e["methods"]:
        if m["op"] not in OPS or m.get("fit_output", "PREDICT") not in OPS:
            raise SchemaError("%s: method %s: op %r" % (where, m["name"], m["op"]))
        if "params" in m:
            if m["op"] != "FIT" or m["name"] != "fit":
                raise SchemaError("%s: method %s: keyword params are the fit method's (fit_predict / fit_transform "
                                  "pass theirs to fit)" % (where, m["name"]))
            check_params(e, "%s method %s" % (where, m["name"]), m["params"], False, True)


def method_options(m):
    """The option word count of a method's keyword params (the highest "option" index + 1; 0 none)."""
    return max([q["pack"]["option"] + 1 for q in m.get("params", []) if "option" in q.get("pack", {})] or [0])


def check_params(e, where, params, slots, method):
    """The checks of one parameter list (an estimator's, or a fit method's keywords: `method`, packed only into
    option words: {"option": k})."""
    seen = set()
    options = set()
    for p in params:
        if method:
            pack = p.get("pack", {})
            if any(k != "option" for k in pack) or ("option" in pack and pack["option"] in options):
                raise SchemaError("%s: %s: a method keyword packs {\"option\": k} (once per k) or nothing" % (
                    where, p["name"]))
            options.update(pack.values())
            if any(k in p for k in ("range_after", "count_text", "requires")):
                raise SchemaError("%s: %s: range_after / count_text / requires are constructor rules" % (where, p["name"]))
        if not p.get("doc") or not set(p.get("value", "").split("|")) <= VALUE_PARTS:
            raise SchemaError("%s: %s: a doc and a value type (%s joined by |) are required" % (
                where, p["name"], ", ".join(sorted(VALUE_PARTS))))
        if p["name"] in seen:
            raise SchemaError("%s: parameter %s twice" % (where, p["name"]))
        seen.add(p["name"])
        if p.get("stage") not in STAGES:
            raise SchemaError("%s: %s: stage %r (construct | fit | fit_xy | fit_data)" % (where, p["name"], p.get("stage")))
        if p.get("type") not in READS:
            raise SchemaError("%s: %s: type %r" % (where, p["name"], p.get("type")))
        if len(p.get("kind_texts", [])) not in (5, 6):
            raise SchemaError("%s: %s: kind_texts must hold 5 texts (or 6 with the tuple kind's)" % (where, p["name"]))
        if p["type"] == "numbers":
            if not isinstance(p.get("length"), int) or p["length"] < 1 or not p.get("length_text"):
                raise SchemaError("%s: %s: a numbers param needs \"length\" and \"length_text\"" % (where, p["name"]))
            if "tuple" not in p.get("value", "").split("|"):
                raise SchemaError("%s: %s: a numbers param's value type includes tuple" % (where, p["name"]))
        pack = p.get("pack", {})
        if len(pack) > 1 or any(k not in PACKS and not (method and k == "option") for k in pack):
            raise SchemaError("%s: %s: pack %r" % (where, p["name"], pack))
        if "slot" in pack and not slots:
            raise SchemaError("%s: %s: a slot pack needs the estimator's slots" % (where, p["name"]))
        kind = KIND_WORDS.index(value_words(p.get("default"))[0])
        if kind_texts(p)[kind]:
            raise SchemaError("%s: %s: the default's own kind is refused" % (where, p["name"]))
        if "requires" in p and p["requires"]["param"] not in [q["name"] for q in params]:
            raise SchemaError("%s: %s: requires an unknown parameter" % (where, p["name"]))
        if "range_after" in p:
            names = [q["name"] for q in params]
            after = p["range_after"]
            if (after not in names or names.index(after) <= names.index(p["name"]) or p["type"] != "number"
                    or not ("min" in p or "max" in p) or params[names.index(after)]["stage"] != p["stage"]):
                raise SchemaError("%s: %s: range_after names a LATER param of the same stage, on a number with a "
                                  "min or max" % (where, p["name"]))
        if "count_text" in p and (p["type"] != "max_features" or p["stage"] != "fit_data"
                                  or "{n_features}" not in p["count_text"]):
            raise SchemaError("%s: %s: count_text is a fit_data max_features text with {n_features}" % (where, p["name"]))
        if "fast_spellings" in p and (p["type"] != "enum"
                                      or not set(p["fast_spellings"]) <= set(p.get("spellings", {}))):
            raise SchemaError("%s: %s: fast_spellings re-code spellings of an enum (their meaning in a fast run)" % (
                where, p["name"]))


HEAD = '''# SPDX-License-Identifier: Apache-2.0
# GENERATED by tools/ops/gen_member_schema.py from core/schema/*.json; do not edit (edit the JSON and rerun).
"""The estimator schema table (core/member_schema_types.mojo; read by core/member_schema.mojo)."""
from core.member_schema_types import (
    SchemaValue, SchemaParam, SchemaEstimator, SchemaMethod, SchemaAttribute,
    SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS,
    SCHEMA_IGNORED, SCHEMA_TRUTHY, SCHEMA_NUMBER, SCHEMA_ENUM, SCHEMA_MODE, SCHEMA_DEVICE,
    SCHEMA_REFUSE_UNLESS_DEFAULT, SCHEMA_MAX_LEAVES, SCHEMA_MAX_FEATURES, SCHEMA_NUMBERS,
    SCHEMA_PACK_NONE, SCHEMA_PACK_WORD, SCHEMA_PACK_WORD_BITS, SCHEMA_PACK_SLOT, SCHEMA_PACK_APPEND_SLOT,
    SCHEMA_PACK_WORDS,
    SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_FIT, SCHEMA_STAGE_FIT_XY, SCHEMA_STAGE_FIT_DATA,
)
'''


def const_name(e, p, what):
    """SCHEMA_TEXT_<ESTIMATOR>_<PARAM>_<WHAT>; a fit keyword's PARAM is <METHOD>_<PARAM> (`_method`)."""
    name = (p["_method"] + "_" + p["name"]) if "_method" in p else p["name"]
    return "SCHEMA_TEXT_%s_%s_%s" % (c_name(e["name"]), re.sub(r"[^A-Z0-9]", "_", name.upper()), what)


def param_texts(e, p):
    """[(constant name, text)] of every refusal text of a parameter: the constants the Python doors raise too."""
    out = []
    for k, t in enumerate(kind_texts(p)):
        if t:
            out.append((const_name(e, p, "KIND%d" % k), t))
    for key, what in (("length_text", "LENGTH"), ("finite_float32_text", "FINITE32"),
                      ("increasing_float32_text", "INCREASING32")):
        if key in p:
            out.append((const_name(e, p, what), p[key]))
    for key, what in (("min", "LOW"), ("max", "HIGH")):
        if key in p:
            out.append((const_name(e, p, what), p[key]["text"]))
    for spelling, refusal in p.get("refused", {}).items():
        out.append((const_name(e, p, "REFUSED_" + re.sub(r"[^A-Z0-9]", "_", spelling.upper())), refusal))
    for key, what in (("enum_text", "ENUM"), ("refuse_text", "REFUSE")):
        if key in p:
            out.append((const_name(e, p, what), p[key]))
    if "requires" in p:
        out.append((const_name(e, p, "REQUIRES"), p["requires"]["text"]))
    if "count_text" in p:
        out.append((const_name(e, p, "COUNT"), p["count_text"]))
    for spelling, refusal in p.get("c_refused", {}).items():
        out.append((const_name(e, p, "C_REFUSED_" + re.sub(r"[^A-Z0-9]", "_", spelling.upper())), refusal))
    return out


def mojo_param(lines, p, v_name, e, target="e.params"):
    v = value_words(p.get("default"))
    lines.append("    var " + v_name + " = SchemaParam(%s, %s)" % (mojo_str(p["name"]), READS[p["type"]]))
    if v[0] == "SCHEMA_VALUE_NUMBERS":
        lines.append("    var %s_default: List[Float64] = [%s]" % (v_name, ", ".join(mojo_float(float(x))
                                                                             for x in p["default"])))
        lines.append("    " + v_name + ".default_value = SchemaValue(%s_default^)" % v_name)
    else:
        lines.append("    " + v_name + ".default_value = SchemaValue(%s, %s, String(%s))" % (v[0], mojo_float(v[1]),
                                                                                              mojo_str(v[2])))
    for k, t in enumerate(kind_texts(p)):
        if t:
            lines.append("    " + v_name + ".kind_texts[%d] = String(%s)" % (k, const_name(e, p, "KIND%d" % k)))
    pack = p.get("pack", {})
    for kind, index in pack.items():
        # a fit keyword's {"option": k} is a word of the method's option words (its keyword view's NEW words)
        lines.append("    " + v_name + ".pack = %s" % PACKS["word" if kind == "option" else kind])
        if kind != "append_slot":
            lines.append("    " + v_name + ".index = %d" % index)
    if p["type"] == "numbers":
        lines.append("    " + v_name + ".length = %d" % p["length"])
        lines.append("    " + v_name + ".length_text = String(%s)" % const_name(e, p, "LENGTH"))
        if "finite_float32_text" in p:
            lines.append("    " + v_name + ".finite32_text = String(%s)" % const_name(e, p, "FINITE32"))
        if "increasing_float32_text" in p:
            lines.append("    " + v_name + ".increasing32_text = String(%s)" % const_name(e, p, "INCREASING32"))
        if p.get("float32"):
            lines.append("    " + v_name + ".round32 = True")
    if p.get("truncate"):
        lines.append("    " + v_name + ".truncate = True")
    if p.get("nan_refused"):
        lines.append("    " + v_name + ".nan_refused = True")
    if "none" in p:
        lines.append("    " + v_name + ".none_number = %s" % mojo_float(p["none"]))
    for key, field in (("min", "low"), ("max", "high")):
        if key in p:
            lines.append("    " + v_name + ".has_%s = True" % field)
            lines.append("    " + v_name + ".%s = %s" % (field, mojo_float(p[key]["value"])))
            lines.append("    " + v_name + ".%s_inclusive = %s" % (field, "True" if p[key]["inclusive"] else "False"))
            lines.append("    " + v_name + ".%s_text = String(%s)" % (field, const_name(e, p, field.upper())))
    for text, code in p.get("spellings", {}).items():
        lines.append("    " + v_name + ".spellings.append(%s)" % mojo_str(text))
        lines.append("    " + v_name + ".codes.append(%s)" % mojo_float(code))
    for text, code in p.get("fast_spellings", {}).items():
        lines.append("    " + v_name + ".fast_spellings.append(%s)" % mojo_str(text))
        lines.append("    " + v_name + ".fast_codes.append(%s)" % mojo_float(code))
    for text, refusal in p.get("refused", {}).items():
        lines.append("    " + v_name + ".refused.append(%s)" % mojo_str(text))
        lines.append("    " + v_name + ".refused_texts.append(String(%s))" % const_name(e, p, "REFUSED_" + re.sub(r"[^A-Z0-9]", "_", text.upper())))
    if "enum_text" in p:
        lines.append("    " + v_name + ".enum_text = String(%s)" % const_name(e, p, "ENUM"))
    if p.get("refuse_if") == "truthy":
        lines.append("    " + v_name + ".refuse_truthy = True")
    if "refuse_text" in p:
        lines.append("    " + v_name + ".refuse_text = String(%s)" % const_name(e, p, "REFUSE"))
    if "requires" in p:
        lines.append("    " + v_name + ".requires = %s" % mojo_str(p["requires"]["param"]))
        lines.append("    " + v_name + ".requires_text = String(%s)" % const_name(e, p, "REQUIRES"))
    if "count_text" in p:
        lines.append("    " + v_name + ".count_text = String(%s)" % const_name(e, p, "COUNT"))
    if "range_after" in p:
        lines.append("    " + v_name + ".range_after = %d" % [q["name"] for q in e["params"]].index(p["range_after"]))
    lines.append("    " + v_name + ".stage = %s" % STAGES[p["stage"]])
    for text in p.get("c_refused", {}):
        lines.append("    " + v_name + ".c_refused.append(%s)" % mojo_str(text))
        lines.append("    " + v_name + ".c_refused_texts.append(String(%s))" % const_name(e, p, "C_REFUSED_" + re.sub(r"[^A-Z0-9]", "_", text.upper())))
    lines.append("    " + target + ".append(" + v_name + "^)")


def mojo_text(estimators, digest):
    out = [HEAD, "comptime SCHEMA_ESTIMATOR_COUNT = %d" % len(estimators)]
    out.append("# The schema hash (tools/ops/gen_member_schema.py `schema_hash`; capi mojolearn_core_schema_hash).")
    out.append("comptime SCHEMA_HASH = %d" % digest)
    out.append("# The table index of each estimator (a door names its estimator by it: no name search).")
    for i, e in enumerate(estimators):
        out.append("comptime SCHEMA_INDEX_%s = %d" % (c_name(e["name"]), i))
    out.append("# Every refusal text, once (the C path's schema and the Python doors raise these same constants).")
    for e in estimators:
        for p in e["params"] + [q for m in e["methods"] for q in method_params(m)]:
            for name, text in param_texts(e, p):
                out.append("comptime %s: StaticString = %s" % (name, mojo_str(text)))
    out += ["", ""]
    out.append("def schema_estimator_name(index: Int) -> String:")
    for i, e in enumerate(estimators):
        out.append("    if index == %d:" % i)
        out.append("        return String(%s)" % mojo_str(e["name"]))
    out.append('    return String("")')
    out += ["", ""]
    out.append("def schema_estimator(index: Int) raises -> SchemaEstimator:")
    for i, e in enumerate(estimators):
        out.append("    if index == %d:" % i)
        out.append("        return _estimator_%d()" % i)
    out.append('    raise Error("mojolearn core: no estimator " + String(index) + " in the schema table")')
    for i, e in enumerate(estimators):
        out += ["", ""]
        out.append("def _estimator_%d() -> SchemaEstimator:" % i)
        out.append('    """%s (core/schema/%s; MEMBER_FAMILY_%s, kind %d)."""' % (e["name"], e["_file"], e["_family_name"], e["kind"]))
        out.append("    var e = SchemaEstimator(%s, %d, %d, %d)" % (mojo_str(e["name"]), e["_family"], e["kind"], e["words"]))
        out.append("    e.devices = %d" % mask_of(e["_devices"], DEVICE_BITS))
        out.append("    e.modes = %d" % mask_of(e["_modes"], MODE_BITS))
        if "mode_word" in e:
            out.append("    e.mode_word = %d" % e["mode_word"]["word"])
            out.append("    e.mode_identical = %s" % mojo_float(e["mode_word"]["identical"]))
            out.append("    e.mode_fast = %s" % mojo_float(e["mode_word"]["fast"]))
        for word, value in sorted(e.get("fixed", {}).items(), key=lambda kv: int(kv[0])):
            out.append("    e.fixed_index.append(%d)" % int(word))
            out.append("    e.fixed_value.append(%s)" % mojo_float(value))
        if "slots" in e:
            out.append("    e.slot_head = %d" % e["slots"]["head"])
            out.append("    e.slot_count = %d" % e["slots"]["count"])
            out.append("    e.count_word = %d" % e["slots"]["count_word"])
            for slot, value in sorted(e.get("fixed_slots", {}).items(), key=lambda kv: int(kv[0])):
                out.append("    e.fixed_slot_index.append(%d)" % int(slot))
                out.append("    e.fixed_slot_value.append(%d)" % value)
        for j, p in enumerate(e["params"]):
            out.append("    # %s" % p["name"])
            mojo_param(out, p, "p%d" % j, e)
        for k, (m, words) in enumerate(zip(e["methods"], e["_methods"])):
            if not m.get("params"):
                out.append("    e.methods.append(SchemaMethod(%s, %d, %d, %d, %d, %d, %d))" % ((mojo_str(m["name"]),) + words))
                continue
            # a method with keyword params (lane CORE-ADMIT): its params and option word count
            out.append("    var m%d = SchemaMethod(%s, %d, %d, %d, %d, %d, %d)" % ((k, mojo_str(m["name"])) + words))
            out.append("    m%d.options = %d" % (k, method_options(m)))
            for j, q in enumerate(method_params(m)):
                out.append("    # %s.%s" % (m["name"], q["name"]))
                mojo_param(out, q, "m%d_p%d" % (k, j), e, "m%d.params" % k)
            out.append("    e.methods.append(m%d^)" % k)
        for a, words in zip(e["attributes"], e["_attributes"]):
            out.append("    e.attributes.append(SchemaAttribute(%s, %d, %d, %d, %d, %d))" % ((mojo_str(a["name"]),) + words))
        out.append("    return e^")
    return "\n".join(out) + "\n"


def method_params(m):
    """A method's keyword params, each marked with its method (`const_name`)."""
    return [dict(q, _method=m["name"]) for q in m.get("params", [])]


def c_name(name):
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def c_text(estimators, digest):
    out = ["/* SPDX-License-Identifier: Apache-2.0",
           " * GENERATED by tools/ops/gen_member_schema.py from core/schema/*.json; do not edit.",
           " * One #define set per estimator: its name (for mojolearn_estimator_new_named), member family and kind,",
           " * and its parameter count; then its parameters (in the order the Python door checks them, with their",
           " * defaults), methods (member operations) and fitted attributes (export blocks) as comments. */",
           "#ifndef MOJOLEARN_ESTIMATORS_H", "#define MOJOLEARN_ESTIMATORS_H", "",
           "#define MOJOLEARN_ESTIMATOR_COUNT %d" % len(estimators),
           "/* the schema hash (mojolearn_core_schema_hash() of a library built from the same schema) */",
           "#define MOJOLEARN_SCHEMA_HASH %dLL" % digest, ""]
    for e in estimators:
        n = c_name(e["name"])
        out.append('#define MOJOLEARN_EST_%s "%s"' % (n, e["name"]))
        out.append("#define MOJOLEARN_EST_%s_FAMILY MOJOLEARN_FAMILY_%s" % (n, e["_family_name"]))
        out.append("#define MOJOLEARN_EST_%s_KIND %d" % (n, e["kind"]))
        out.append("#define MOJOLEARN_EST_%s_PARAMS %d" % (n, len(e["params"])))
        # ABI 7: the columns (1 << MOJOLEARN_DEVICE_*) and numeric modes (1 << MOJOLEARN_MODE_*) its family has kernels
        # for; a loaded library serves its own column of them (mojolearn_member_capabilities)
        out.append("#define MOJOLEARN_EST_%s_DEVICES %d" % (n, mask_of(e["_devices"], DEVICE_BITS)))
        out.append("#define MOJOLEARN_EST_%s_MODES %d" % (n, mask_of(e["_modes"], MODE_BITS)))
        out.append("/* %s parameters:" % e["name"])
        for p in e["params"]:
            out.append(" *   %-26s %-22s %-9s default %s" % (p["name"], p["type"], p["stage"], json.dumps(p.get("default"))))
        out.append(" * %s methods:" % e["name"])
        for m in e["methods"]:
            fo = (" fit_output " + m["fit_output"]) if "fit_output" in m else ""
            kw = "".join(", *, %s=%s" % (q["name"], json.dumps(q.get("default"))) for q in m.get("params", []))
            out.append(" *   %-18s MOJOLEARN_OP_%s%s (%s%s) -> %s" % (m["name"], m["op"], fo, ", ".join(m["inputs"]), kw,
                                                                   m["output"]))
        out.append(" * %s attributes:" % e["name"])
        for a in e["attributes"]:
            src = (("MOJOLEARN_BLOCK_" + a["block"]) if "block" in a else
                   ("the fit's numeric labels (core/member_labels.mojo)" if a.get("labels") else
                    ("mojolearn_member_shape " + a["shape_query"])))
            out.append(" *   %-22s %s %s %s" % (a["name"], src, a["shape"], a["dtype"]))
        out.append(" */")
        out.append("")
    out.append("#endif /* MOJOLEARN_ESTIMATORS_H */")
    return "\n".join(out) + "\n"


# ---- THE MANIFEST (capi/mojolearn_api.json)


def abi_version():
    m = re.search(r"^comptime CAPI_ABI_VERSION = (\d+)", CAPI_ABI.read_text(), re.M)
    if not m:
        raise SchemaError("capi/capi_abi.mojo has no CAPI_ABI_VERSION")
    return int(m.group(1))


def choices(p):
    if p["type"] == "enum":
        return list(p.get("spellings", {}))
    if p["type"] == "mode":
        return ["fast", "identical"]
    if p["type"] == "device":
        return ["gpu", "cpu"]
    if p["type"] == "max_features":
        return ["sqrt", "log2"]
    return None


def manifest_method(m):
    inputs = []
    for spec in m["inputs"]:
        found = INPUT_RE.match(spec)
        inputs.append({"name": found.group(1),
                       "dtype": "I32" if found.group(2) in ("I32codes", "labels") else found.group(2),
                       "shape": "[%s]" % found.group(3), "optional": found.group(4) == "?",
                       "class_codes": found.group(2) in ("I32codes", "labels"),
                       "labels": found.group(2) == "labels"})
    if m["output"] == "self":
        output = {"form": "self", "dtype": None, "shape": None}
    else:
        found = OUTPUT_RE.match(m["output"])
        output = {"form": "rows" if found.group(2) else "scalar", "dtype": found.group(1),
                  "shape": ("[%s]" % found.group(2)) if found.group(2) else None}
    output["role"] = m.get("role", "values")
    out = {"name": m["name"], "op": m["op"], "fit_output": m.get("fit_output"), "inputs": inputs, "output": output}
    if m.get("params"):
        # the fit method's KEYWORD parameters (lane CORE-ADMIT): keyword-only, in their order; fit_predict and
        # fit_transform take them too (they pass theirs to fit)
        out["params"] = [{"name": q["name"], "value": q["value"], "default": q.get("default"), "keyword_only": True,
                          "stage": q["stage"], "doc": q["doc"]} for q in m["params"]]
    return out


def manifest_text(estimators, digest):
    out = {"generated": "tools/ops/gen_member_schema.py from core/schema/*.json; do not edit",
           "abi_version": abi_version(), "schema_hash": digest}
    out.update(manifest_body(estimators))
    return json.dumps(out, indent=2, ensure_ascii=False) + "\n"


def manifest_body(estimators):
    """The manifest's adapter-visible body (everything but "generated", "abi_version" and "schema_hash"): what the
    schema hash is computed from."""
    out = {"value_kinds": {"int": 0, "float": 1, "bool": 2, "str": 3, "None": 4, "tuple": 5},
           "stages": {"construct": 0, "fit": 1, "fit_xy": 2, "fit_data": 3},
           "inputs": {"X": INPUT_BITS["X"], "y": INPUT_BITS["y"], "y_codes": INPUT_BITS["codes"],
                      "sample_weight": INPUT_BITS["sample_weight"], "y_labels": INPUT_BITS["labels"]},
           "outputs": OUTPUT_FORMS, "roles": ROLES,
           # `classes` of a fit whose y holds the caller's numeric labels (capi MOJOLEARN_CLASSES_LABELS; lane CORE-ADMIT)
           "classes_labels": CLASSES_LABELS,
           # ABI 7 (lane CAPI-DEVICES): the device and numeric-mode words (capi MOJOLEARN_DEVICE_* / MOJOLEARN_MODE_*;
           # "default" is None: the loaded library's own)
           "device_codes": {"gpu": 0, "cpu": 1, "default": 2},
           "mode_codes": {"fast": 0, "identical": 1, "default": -1},
           "estimators": []}
    for e in estimators:
        by_name = {p["name"]: p for p in e["params"]}
        params = []
        keyword_only = False
        for name in e["signature"]:
            if name == "*":
                keyword_only = True
                continue
            p = by_name[name]
            entry = {"name": name, "value": p["value"], "default": p.get("default"), "keyword_only": keyword_only,
                     "stage": p["stage"], "doc": p["doc"]}
            if p["type"] == "numbers":
                entry["length"] = p["length"]
            c = choices(p)
            if c is not None:
                entry["choices"] = c
            params.append(entry)
        out["estimators"].append({
            "name": e["name"], "family": e["_family_name"], "kind": e["kind"], "role": e["role"], "doc": e["doc"],
            # ABI 7 (lane CAPI-DEVICES): the devices and numeric modes its family has kernels for (an adapter offers
            # `device=` / `numeric_mode=` from them; each loaded library serves its own column and mode of them)
            "devices": list(e["_devices"]), "modes": list(e["_modes"]),
            "params": params, "methods": [manifest_method(m) for m in e["methods"]],
            "attributes": [{"name": a["name"], "shape": a["shape"], "rank": w[3],
                            "dtype": a["dtype"], "doc": a["doc"]} for a, w in zip(e["attributes"], e["_attributes"])]})
    return out


# ---- THE CONFORMANCE CASES (capi/tests/conformance.json, conformance.h)

KIND_NAMES = ["int", "float", "bool", "str", "None"]
CASE_VALUES = [7, 0.5, True, "bogus", None]  # one value per kind; displays Python and Mojo print alike
TYPE_NAMES = ["int", "float", "bool", "str", "NoneType"]


def display(kind, value):
    """(repr, str) as core/member_schema.mojo `schema_repr` / `schema_str` print them."""
    if kind == 3:
        return "'" + value + "'", value
    if kind == 2:
        return "True" if value else "False", "True" if value else "False"
    if kind == 4:
        return "None", "None"
    return repr(value), repr(value)


def refusal_case(e):
    """The first parameter (in the door's check order) with a refused kind, its first refused kind in the order
    str, None, bool, float, int: (param, kind, value, stage, text)."""
    for p in e["params"]:
        for k in (3, 4, 2, 1, 0):
            text = p["kind_texts"][k]
            if text:
                shown, plain = display(k, CASE_VALUES[k])
                text = (text.replace("{repr}", shown).replace("{str}", plain).replace("{type}", TYPE_NAMES[k])
                        .replace("{estimator}", e["name"]))
                return {"param": p["name"], "kind": KIND_NAMES[k], "value": CASE_VALUES[k], "stage": p["stage"],
                        "text": text}
    raise SchemaError("%s: no parameter refuses any kind: give the estimator a conformance refusal" % e["name"])


def fixture():
    """12 rows x 3 features in two groups (core/tests/core_member_smoke.mojo kmeans_case), float targets (the row
    number) and class codes (the group): enough for every estimator's admission and fit."""
    rows, cols, group = 12, 3, 6
    x = [float(g * 10) + float(((i + j) % 3) - 1) * 0.25 for g in range(2) for i in range(group) for j in range(cols)]
    return {"rows": rows, "cols": cols, "x": x, "y": [float(r) for r in range(rows)],
            "y_codes": [r // group for r in range(rows)], "classes": 2}


def admit_cases(e):
    """The ABI 6 cases of an estimator (lane CORE-ADMIT), replayed by every adapter:
    "unknown_keyword": a fit given the keyword `bogus` is refused with Python's words (every estimator's fit takes
      its keywords by name, its own or none);
    "labels": true when its fit's y may be numeric labels: a fit on the fixture's labels (the class codes times 10,
      as float64) predicts labels and serves classes_ ([0, 10]);
    "targets": 2 when its fit's y has a target axis ([n,t]): a fit on two targets (the fixture's y and 2 y) predicts
      two columns and its intercept_ (when it has one) holds two values."""
    fit = next(m for m in e["methods"] if m["name"] == "fit")
    y = next((spec for spec in fit["inputs"] if spec.startswith("y:")), "")
    out = {"unknown_keyword": "TypeError: %s.fit() got an unexpected keyword argument 'bogus'" % e["name"],
           "labels": y.startswith("y:labels"), "targets": 2 if ",t]" in y else 0}
    return out


def core_text(path, name):
    """A one-line `comptime NAME: StaticString = "..."` refusal text of a core file (the conformance cases replay the
    core's own words: one source)."""
    found = re.search(r'^comptime %s: StaticString = "((?:[^"\\]|\\.)*)"$' % name, path.read_text(), re.M)
    if not found:
        raise SchemaError("%s has no one-line comptime %s: StaticString" % (path.relative_to(REPO), name))
    return found.group(1).replace('\\"', '"').replace("\\\\", "\\")


def column_cases(e):
    """The ABI 7 cases of an estimator (lane CAPI-DEVICES), replayed by every adapter on the library it loaded
    (mojolearn_core_column says which column and mode):
    "digest": true: a fit on the fixture (the defaults; y as the fit's inputs take it) gives 64 lowercase hex
      digits, and a second state fitted the same way gives the SAME digest (the identity digest is a function of the
      fit; that the CPU and every GPU column give the same digest for it is the release verification's check);
    "device": the `device` parameter's case: on the CPU column `device='gpu'` is refused with `on_cpu`'s text, on a
      GPU column `device='cpu'` with `on_gpu`'s, at the parameter's stage; None and the column's own device construct;
    "mode": the `numeric_mode` parameter's case (an estimator that has one): on a FAST library
      numeric_mode='identical' is refused with `on_fast`'s text; on an IDENTICAL library numeric_mode='fast' is
      answered by the identical kernels (the fit runs) off macOS and refused with `on_identical_macos`'s text on
      macOS; at the parameter's stage."""
    out = {"digest": True}
    device = next((p for p in e["params"] if p["type"] == "device"), None)
    if device is not None:
        out["device"] = {"param": device["name"], "stage": device["stage"],
                         "on_cpu": {"value": "gpu", "text": core_text(DEVICE_ROUTE, "DEVICE_GPU_ABSENT_TEXT")},
                         "on_gpu": {"value": "cpu", "text": core_text(ROUTE_RULE, "MEMBER_ROUTE_CPU_ELSEWHERE_TEXT")}}
    mode = next((p for p in e["params"] if p["type"] == "mode"), None)
    if mode is not None:
        out["mode"] = {"param": mode["name"], "stage": mode["stage"],
                       "on_fast": {"value": "identical",
                                   "text": core_text(ROUTE_RULE, "MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT")},
                       "on_identical_macos": {"value": "fast",
                                              "text": core_text(ROUTE_RULE, "MEMBER_ROUTE_FAST_ELSEWHERE_TEXT")}}
    return out


def conformance_text(estimators, digest):
    out = {"generated": "tools/ops/gen_member_schema.py from core/schema/*.json; do not edit",
           "schema_hash": digest, "fixture": fixture(), "estimators": []}
    for e in estimators:
        entry = {"name": e["name"], "construct_defaults": True, "refusal": refusal_case(e)}
        entry.update(admit_cases(e))
        entry.update(column_cases(e))
        out["estimators"].append(entry)
    return json.dumps(out, indent=2, ensure_ascii=False) + "\n"


def c_string(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def conformance_c_text(estimators, digest):
    fx = fixture()
    out = ["/* SPDX-License-Identifier: Apache-2.0",
           " * GENERATED by tools/ops/gen_member_schema.py from the core schema JSON (the same data as",
           " * capi/tests/conformance.json); do not edit. Replayed by capi/tests/capi_smoke.c `conformance_case`. */",
           "#ifndef MOJOLEARN_CONFORMANCE_H", "#define MOJOLEARN_CONFORMANCE_H", "",
           "#include <stdint.h>", "",
           "typedef struct {",
           "    const char *estimator; /* construct with the defaults, then with param = the value below */",
           "    const char *param;",
           "    int64_t kind;          /* MOJOLEARN_VALUE_* */",
           "    double number;",
           "    int64_t integer;",
           "    const char *text;",
           "    int64_t stage;         /* 0 construct: mojolearn_estimator_new_named refuses; else the fit */",
           "    const char *refusal;   /* the exact text */",
           "    const char *unknown_keyword; /* ABI 6: the text of a fit given the keyword `bogus` */",
           "    int64_t labels;        /* ABI 6: 1 when the fit's y may be numeric labels (the codes x 10, float64) */",
           "    int64_t targets;       /* ABI 6: 2 when the fit's y has a target axis (y and 2 y) */",
           "    int64_t digest;        /* ABI 7: 1: two equal fits give the same 64-hex mojolearn_member_digest */",
           "    const char *device_param;  /* ABI 7: the device parameter (NULL: none), its stage, and the refusal */",
           "    int64_t device_stage;      /*   of device='gpu' on the CPU column and of device='cpu' on a GPU one */",
           "    const char *device_on_cpu;",
           "    const char *device_on_gpu;",
           "    const char *mode_param;    /* ABI 7: the numeric_mode parameter (NULL: none), its stage, the refusal */",
           "    int64_t mode_stage;        /*   of 'identical' on a fast library and of 'fast' on an identical one on */",
           "    const char *mode_on_fast;  /*   macOS (off macOS an identical library answers 'fast': the fit runs) */",
           "    const char *mode_on_identical_macos;",
           "} mojolearn_conformance_case;", "",
           "#define MOJOLEARN_CONFORMANCE_HASH %dLL" % digest,
           "#define MOJOLEARN_CONFORMANCE_ROWS %d" % fx["rows"],
           "#define MOJOLEARN_CONFORMANCE_COLS %d" % fx["cols"],
           "#define MOJOLEARN_CONFORMANCE_CLASSES %d" % fx["classes"],
           "static const float MOJOLEARN_CONFORMANCE_X[] = {%s};" % ", ".join("%rf" % v for v in fx["x"]),
           "static const float MOJOLEARN_CONFORMANCE_Y[] = {%s};" % ", ".join("%rf" % v for v in fx["y"]),
           "static const int32_t MOJOLEARN_CONFORMANCE_Y_CODES[] = {%s};" % ", ".join(str(v) for v in fx["y_codes"]),
           "", "static const mojolearn_conformance_case MOJOLEARN_CONFORMANCE[] = {"]
    stages = {"construct": 0, "fit": 1, "fit_xy": 2, "fit_data": 3}
    for e in estimators:
        r = refusal_case(e)
        k = KIND_NAMES.index(r["kind"])
        v = r["value"]
        number = 1.0 if v is True else (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0)
        integer = int(v) if k == 0 else (1 if v is True else 0)
        a = admit_cases(e)
        col = column_cases(e)
        dev = col.get("device")
        mode = col.get("mode")
        out.append("    {%s, %s, %d, %r, %d, %s, %d, %s, %s, %d, %d, %d, %s, %d, %s, %s, %s, %d, %s, %s}," % (
            c_string(e["name"]), c_string(r["param"]), k, number, integer,
            c_string(v) if k == 3 else "0", stages[r["stage"]], c_string(r["text"]), c_string(a["unknown_keyword"]),
            1 if a["labels"] else 0, a["targets"], 1 if col["digest"] else 0,
            c_string(dev["param"]) if dev else "0", stages[dev["stage"]] if dev else 0,
            c_string(dev["on_cpu"]["text"]) if dev else "0", c_string(dev["on_gpu"]["text"]) if dev else "0",
            c_string(mode["param"]) if mode else "0", stages[mode["stage"]] if mode else 0,
            c_string(mode["on_fast"]["text"]) if mode else "0",
            c_string(mode["on_identical_macos"]["text"]) if mode else "0"))
    out += ["};", "#define MOJOLEARN_CONFORMANCE_COUNT %d" % len(estimators), "",
            "#endif /* MOJOLEARN_CONFORMANCE_H */"]
    return "\n".join(out) + "\n"


# ---- DEFAULTS CANNOT DRIFT: the Python signatures (lane ADAPTER-GEN item 6)


def _module_constants(tree):
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass
    return consts


def _default(node, consts):
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    return ast.literal_eval(node)


def _same(a, b):
    """A Python default against the JSON's: the same type and value (1 is not 1.0); a Python tuple against a JSON
    list element by element (JSON has no tuple)."""
    if isinstance(a, tuple) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def signature_problems(estimators):
    """Every schema estimator's Python class signature against the JSON (names, order, keyword-only mark,
    defaults); one text per difference."""
    problems = []
    trees = {}
    for e in estimators:
        rel = e["python"]
        if rel not in trees:
            path = REPO / rel
            if not path.exists():
                problems.append("%s: python module %s does not exist" % (e["name"], rel))
                continue
            trees[rel] = ast.parse(path.read_text())
        tree = trees[rel]
        consts = _module_constants(tree)
        cls = next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == e["name"]), None)
        init = None if cls is None else next(
            (b for b in cls.body if isinstance(b, ast.FunctionDef) and b.name == "__init__"), None)
        if init is None:
            problems.append("%s: no class %s with its own __init__ in %s" % (e["name"], e["name"], rel))
            continue
        args = init.args
        positional = args.args[1:]
        names = [a.arg for a in positional] + (["*"] + [a.arg for a in args.kwonlyargs] if args.kwonlyargs else [])
        if args.vararg is not None or args.kwarg is not None:
            problems.append("%s.__init__ takes *args / **kwargs: the schema cannot state it" % e["name"])
        if names != e["signature"]:
            problems.append("%s: Python signature %s, schema %s" % (e["name"], names, e["signature"]))
            continue
        defaults = {}
        first = len(positional) - len(args.defaults)
        for i, a in enumerate(positional):
            if i >= first:
                defaults[a.arg] = args.defaults[i - first]
        for a, d in zip(args.kwonlyargs, args.kw_defaults):
            if d is not None:
                defaults[a.arg] = d
        by_name = {p["name"]: p for p in e["params"]}
        for name, node in defaults.items():
            try:
                value = _default(node, consts)
            except (ValueError, SyntaxError):
                problems.append("%s.%s: Python default %s is not a literal" % (e["name"], name, ast.unparse(node)))
                continue
            if not _same(value, by_name[name].get("default")):
                problems.append("%s.%s: Python default %r, schema %r" % (e["name"], name, value,
                                                                         by_name[name].get("default")))
        for name in by_name:
            if name not in defaults:
                problems.append("%s.%s: no default in Python: the schema cannot state a required argument" % (
                    e["name"], name))
        # a method's keyword params against the Python method's keyword-only arguments (lane CORE-ADMIT)
        for m in e["methods"]:
            if not m.get("params"):
                continue
            fn = next((b for b in cls.body if isinstance(b, ast.FunctionDef) and b.name == m["name"]), None)
            if fn is None:
                problems.append("%s.%s: the schema gives it keywords; the Python class defines no such method" % (
                    e["name"], m["name"]))
                continue
            py_kw = {a.arg: d for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults)}
            names = [q["name"] for q in m["params"]]
            if list(py_kw) != names:
                problems.append("%s.%s: Python keyword-only %s, schema %s" % (e["name"], m["name"], list(py_kw), names))
                continue
            for q in m["params"]:
                node = py_kw[q["name"]]
                try:
                    value = _default(node, consts) if node is not None else "<required>"
                except (ValueError, SyntaxError):
                    value = "<not a literal>"
                if not _same(value, q.get("default")):
                    problems.append("%s.%s(%s): Python default %r, schema %r" % (e["name"], m["name"], q["name"], value,
                                                                                 q.get("default")))
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    try:
        estimators, digest = load()
    except (SchemaError, ValueError, KeyError, StopIteration) as e:
        print("gen_member_schema: %s" % e)
        return 1
    outputs = {MOJO_OUT: mojo_text(estimators, digest), C_OUT: c_text(estimators, digest),
               API_OUT: manifest_text(estimators, digest), CONFORMANCE_OUT: conformance_text(estimators, digest),
               CONFORMANCE_C_OUT: conformance_c_text(estimators, digest)}
    drift = signature_problems(estimators)
    for problem in drift:
        print("SIGNATURE %s" % problem)
    differ = 0
    for path, text in outputs.items():
        old = path.read_text() if path.exists() else None
        if args.check:
            if old != text:
                print("SCHEMA %s differs from core/schema/*.json: run python3 tools/ops/gen_member_schema.py"
                      % path.relative_to(REPO))
                differ += 1
        elif old != text:
            path.write_text(text)
            print("gen_member_schema: wrote %s" % path.relative_to(REPO))
    print("gen_member_schema: %d estimators, %d files differ, %d signature problems" % (len(estimators), differ,
                                                                                      len(drift)))
    return 1 if differ or drift else 0


if __name__ == "__main__":
    sys.exit(main())
