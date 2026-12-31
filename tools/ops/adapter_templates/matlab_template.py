# SPDX-License-Identifier: Apache-2.0
"""THE MATLAB TEMPLATE (tools/ops/gen_adapters.py --lang matlab; lane matlab-adapter, 2026-12-06).

Writes, from capi/mojolearn_api.json and the member and function conformance of capi/tests/conformance.cases:

    matlab/mojolearn/+mojolearn/<Estimator>.m                 one classdef per offered estimator, a subclass of the
                                                              hand-written +mojolearn/Model.m: its constructor
                                                              (name-value parameters, the core's defaults and checks),
                                                              its fitted attributes as Dependent properties, its methods
                                                              beyond the runtime's verbs
    matlab/mojolearn/+mojolearn/+internal/ml_schema_data.m    the data Model.m reads about every estimator, one local
                                                              function each (parameter value types, readings, attribute
                                                              forms, each method's call form, outputs, keyword types
                                                              and positional names; lane adapters-thin Layer 2: was
                                                              one ml_schema_<Estimator>.m file each)
    matlab/mojolearn/+mojolearn/+internal/ml_function_spec.m  every public function's spec and MATLAB name (its file
                                                              and ml_object.m read it)
    matlab/mojolearn/+mojolearn/+internal/ml_generated.m      the core's words (input bits, output forms, roles, list
                                                              words), the ABI version, the schema hash, and the list of
                                                              what is not offered, with the reason
    matlab/mojolearn/+mojolearn/[+<module>/]<function>.m      one function file per offered public function
                                                              (mojolearn.metrics.r2_score(...)); a constant is a
                                                              function of no argument (mojolearn.astro.GM_EARTH)
    (no generated case file; 2026-12-14: tests/run_tests.m, which replayed src/capi/tests/conformance.cases, is
    deleted: the adapter's test is its forms test over the stub library, tests/run_stub_forms.m)

The runtime is hand-written and generic: matlab/mojolearn/+mojolearn/Model.m and the MEX gateway
matlab/mojolearn/private/mojolearn_mex.c. What this template knows is
MATLAB's idiom only: MATLAB's names (an identifier of at most 63 characters, not a keyword, one file per name in a
case-insensitive file system), the runtime's own names a generated name must not take, Python's protocol methods as
MATLAB methods (PROTOCOL_NAMES), and the literal forms of MATLAB values. Every name the rules leave out is listed with
its reason in ml_generated.m's header, and stays reachable through the runtime's generic forms
(m.apply_method(name, ...), m.attribute(name), mojolearn.Model(name, ...)).

THE NAMES RULE (lane matlab-mojo, wave 3, as C++ / Rust / Go / Julia / R): a generated member keeps the CORE's name.
One that is also a name of +mojolearn/Model.m (read from the file: runtime_names) FAILS generation (NameClash, both
sides named): the runtime's helper is renamed in Model.m, never the core's member left out or suffixed. One that is a
name MATLAB gives every object (MATLAB_OWN: size, sort, get, ...) takes the one suffix rule (names.RENAME_SUFFIX:
size_), its help naming the core name. Python's one name for two core methods (plan `public_taken`: Conv2d's
forward_tensor) is offered by its core name.

Never raises on a manifest of fewer keys (every key read with .get), as the other templates.

A RENDERER (lane plans, 2026-12-07): `render` turns the manifest into call plans once (tools/ops/adapter_templates/
plan.py `build_plans`) and this module reads only the plans; what MATLAB offers differently from the other languages is
the data of MATLAB_RULES (below), never a reading of its own.
"""
import functools
import json
import os
import re
import struct

from adapter_templates import names
from adapter_templates import plan
from adapter_templates import cross_language
from adapter_templates import views

LANG = "matlab"
ROOT = "matlab/mojolearn/"
PKG = ROOT + "+mojolearn/"
# lane adapter-fix (2026-12-06): the generated helpers (and the MEX gateway, build_mojolearn.m) live in the subpackage
# +mojolearn/+internal and Model.m calls them by their full names (mojolearn.internal.ml_generated()): GNU Octave 11.3
# does not search +mojolearn/private from a classdef method of the package ("'ml_generated' undefined", Model.m), MATLAB
# does; a full name resolves in both. A public module or a top-level function named `internal` would share or shadow the
# folder: refused (module_path, render's `taken`).
INTERNAL = PKG + "+internal/"
INTERNAL_NAME = "internal"
HEAD = "% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit."
#: the package tree this template owns (tools/ops/gen_adapters.py OWNED, "tree": every sub-package too): a .m file with
#: the HEAD line that the render no longer writes (a removed function or class) is deleted; the hand-written Model.m,
#: Tensor.m, Error.m, Windows.m, +internal/ml_warn.m and ml_keys.m carry no HEAD line and are kept (lane w520-d1)
OWNED = {PKG.rstrip("/"): (HEAD, ".m", "tree")}
REGEN = ("% Regenerate with python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_function_schema.py && "
         "python3 tools/ops/gen_adapters.py --lang matlab.")

#: MATLAB's reserved words (iskeyword, the classdef block words, Octave's): the one table, adapter_templates/names.py
MATLAB_KEYWORDS = names.RESERVED["matlab"]
#: namelengthmax (names.py)
NAME_MAX = names.MATLAB_NAME_MAX
#: the verbs +mojolearn/Model.m defines for every model (a method of that name is the runtime's, not generated)
RUNTIME_VERBS = {"fit", "partial_fit", "predict", "transform", "inverse_transform", "predict_proba", "score",
                 "fit_predict", "fit_transform"}
#: MATLAB'S OWN NAMES (lane matlab-mojo; was half of RUNTIME_NAMES, whose members were LEFT): the names of MATLAB's
#: handle class and of the functions MATLAB calls on any object. A generated method or property of one of these names
#: would overload MATLAB's own for the class (size, end, sort, ...), so it takes the one suffix rule
#: (names.RENAME_SUFFIX: `size` -> `size_`), its help naming the core name (`member_name`). Audit matlab-mojo: DERIVED,
#: read from matlab_own_names.txt beside this file (its sources in its header: `methods('handle')`, which
#: run_stub_forms.m checks live, and MATLAB's documented default-behavior and operator functions); the hand set it replaces
#: missed uminus / uplus / rdivide / ldivide / mrdivide / mldivide / power / mpower, the integer and text converters
#: and numArgumentsFromSubscript
MATLAB_OWN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "matlab_own_names.txt")


def _matlab_own_names(path=MATLAB_OWN_PATH):
    """The names of matlab_own_names.txt (one per line; `#` starts a comment). Raises when the file lists no handle
    method or no indexing function (a moved or emptied file)."""
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                out.add(line)
    if "delete" not in out or "subsref" not in out:
        raise ValueError("matlab_template: %s does not list MATLAB's own names" % path)
    return frozenset(out)


MATLAB_OWN = _matlab_own_names()
#: the hand-written classes beside the generated ones in +mojolearn (one file per name): an estimator of one of these
#: names FAILS generation (NameClash)
RUNTIME_CLASSES = frozenset({"Model", "Tensor", "Error", "Windows", "SessionFunctions", "SessionEstimator"})
#: +mojolearn/Model.m, the hand-written runtime every generated class extends (read by `runtime_names`)
MODEL_M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ROOT, "+mojolearn", "Model.m")


@functools.lru_cache(maxsize=None)
def runtime_names(path=MODEL_M):
    """THE RUNTIME'S OWN NAMES (lane matlab-mojo; replaces the hand list RUNTIME_NAMES, which had gone stale:
    held_params, call_rich, construct_named, rich_value, ... were missing): every method and property
    +mojolearn/Model.m defines, read from the file once per generation, MATLAB's own names (MATLAB_OWN) excepted. A
    generated member of one of these names FAILS generation (NameClash): the names rule renames the runtime's helper,
    never the core's member. Raises when the file defines no name (a moved or unreadable runtime)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    found = set(re.findall(r"^\s*function\s+(?:[^=(\n]*=\s*)?([A-Za-z]\w*)\s*(?:\(|$)", text, re.M))
    in_properties = False
    for line in text.splitlines():  # the properties blocks' names
        s = line.strip()
        if re.match(r"properties\b", s):
            in_properties = True
            continue
        if in_properties:
            if s == "end":
                in_properties = False
                continue
            m = re.match(r"([A-Za-z]\w*)\s*(?:=|%|$)", s)
            if m:
                found.add(m.group(1))
    if "apply_method" not in found or "Estimator" not in found:
        raise ValueError("matlab_template: %s defines no runtime names the template can read (apply_method, "
                         "Estimator)" % path)
    return frozenset(found - MATLAB_OWN)


def member_name(source, what, owner, core):
    """A generated member's MATLAB name (lane matlab-mojo, THE NAMES RULE): `identifier(source)`; a name MATLAB gives
    every object (MATLAB_OWN) takes the one suffix (size -> size_); a name of +mojolearn/Model.m (runtime_names) is a
    NameClash naming both sides. `owner` the class, `core` the core member's name (for the message)."""
    mname = identifier(source, what)
    if mname in MATLAB_OWN:
        return mname + names.RENAME_SUFFIX[LANG][None]
    if mname in runtime_names() or mname in RUNTIME_VERBS:
        raise NameClash("MATLAB: the %s %s.%s would be the MATLAB name %s, which +mojolearn/Model.m defines: rename "
                        "the runtime's helper in Model.m (the names rule: a generated member keeps the core's name)"
                        % (what, owner, core, mname))
    return mname
#: Python's protocol methods (the manifest's "protocol") as MATLAB methods of the class: len, items, getitem (from 0,
#: the core's positions) and invoke (Python's __call__)
PROTOCOL_NAMES = {"len": "len", "iter": "items", "getitem": "getitem", "call": "invoke",
                  # audit doors-data D: Python's obj[key] = value (WaveletPacket's node edit): setitem(obj, key, value)
                  "setitem": "setitem",
                  # lane matlab-mojo (never LEFT): Python's `key in obj` (Checkpoint / SafetensorsFile / HFConfig);
                  # audit matlab-mojo: by its CORE name, m.contains(name) (the names rule; the lane had renamed it
                  # isKey), with isKey beside it as containers.Map's word (estimator_file)
                  "contains": "contains"}
#: the inputs the runtime passes (X, y, sample_weight) and the array-valued keywords (plan.KEYWORD_INPUTS)
MATLAB_INPUTS = {"X", "y", "sample_weight"} | plan.KEYWORD_INPUTS
#: MATLAB'S OFFER RULES (plan.method_left_reason / estimator_left_reason; the differences from plan.OFFER_RULES are
#: MATLAB's): Model.m calls every form through its generic apply (mojolearn_member_fit / _call / _call_named, RESULT
#: outputs, methods without X, rank-3 X, keywords): only the C path's words, a scalar argument and an input no argument
#: of the C library carries stay out. Since adapters4 every other rule is the shared one: a class without a fit
#: (difference 1: "fitless" "rich"; before, none), a rank-3 X (difference 6: the shared rule passes it too), an admit
#: method judged by its output kinds and an estimator's `check` reached through the top-level mojolearn.check (difference
#: 6: before, MATLAB judged admit methods by their inputs and offered `check` as a method beside the function)
#: (lane w620c, a parity defect: a rank-1 X, ProphetForecaster's fit(t [o]) / predict(t [m]), was refused "the
#: runtime passes a matrix or a rank-3 array", so MATLAB alone with C++ had no ProphetForecaster: MATLAB has no rank-1
#: array, and its column vector, n x 1, is what the core takes for a vector X (Rust's View of one column, the same
#: rows x 1), so x_commas takes 0 too)
MATLAB_RULES = dict(plan.OFFER_RULES, inputs=MATLAB_INPUTS, input_word="no argument of the C library carries it",
                    x_commas=(0, 1, 2), x_word="the runtime passes a vector, a matrix or a rank-3 array")
#: (the value forms of the KEYWORD_INPUTS are the plan's, plan.KEYWORD_INPUT_WORDS: adapters4, difference 7; the
#: gateway reads a keyword by these words, a cell of texts is TEXTS, an integer-class array INTEGERS)
#: an attribute's "as" (its Python type where the stored dtype differs) as the gateway's dtype word; BOOL -2: read as
#: stored, a logical in MATLAB
AS_DTYPES = {"F32": 0, "F64": 1, "I32": 2, "I64": 3, "BOOL": -2}
SPECIAL = {"inf": "Inf", "+inf": "Inf", "-inf": "-Inf", "nan": "NaN"}


class Refused(Exception):
    """A name or a value MATLAB cannot take (the reason is the message)."""


class NameClash(Exception):
    """A core name that meets a name of the hand-written runtime (+mojolearn/Model.m, its sibling classes): generation
    FAILS (lane matlab-mojo, the names rule, as Rust's and Go's NameClash). Not a Refused, so no caller turns it into a
    LEFT line: the runtime's helper is renamed instead."""


# ---- MATLAB names and literals


#: the kind (names.KINDS) of each name `identifier` is asked for
KIND_OF = {"constructor": "method", "estimator": "estimator", "method": "method", "attribute": "attribute",
           "module": "module", "function": "function", "constant": "constant", "argument": "param", "field": "field"}


def identifier(name, what):
    """`name` as a MATLAB identifier: THE one name function of MATLAB, names.ident("matlab", name, kind) (lane
    adapter-names, 2026-12-09): a dot or any other character outside [A-Za-z0-9_] becomes "_", a leading digit or
    underscore takes "n" in front, a keyword takes "_" after it (end -> end_), a name over 63 characters keeps its
    first 54, "_" and 8 hex digits of its CRC-32. Deterministic; a renamed definition's help says its core name
    (names.renamed_doc). Refused only for a name that is no text."""
    if not isinstance(name, str) or not name:
        raise Refused("the %s %r is not a MATLAB name" % (what, name))
    return names.ident("matlab", name, KIND_OF[what])


def core_note(given, emitted, core=None):
    """The help sentence of a renamed definition (names.renamed_doc of `core`, default `given`), or "" when
    `identifier` kept the name it was `given`."""
    return "" if given == emitted else " " + names.renamed_doc(core or given)


def method_source(m):
    """The name a method plan's MATLAB method is made from (before `identifier`): its protocol's MATLAB name, else
    its public name (lane matlab-mojo: its core name when Python's public name is another core method's, plan
    `public_taken`)."""
    if m["protocol"]:
        return PROTOCOL_NAMES[m["protocol"]]
    return m["name"] if m.get("public_taken") else m["public"]


def field_ok(k):
    """True when struct field `k` (a word table's key, a fixture's name or field) is a MATLAB field name as it is
    (names.legal; a keyword such as `end` is not: `c.fixtures.end` does not parse). Such a field is never renamed:
    the runtime and run_tests.m look it up by the core's word, so one that is not is left out (as before)."""
    return isinstance(k, str) and names.legal("matlab", k, "case_field") is None


def schema_name(fname):
    """The runtime's schema function of an estimator (Model.m schema_of: 'ml_schema_' and the entry's name, its "."
    as "__"): the core's name as it is, so it is refused (never renamed) when it is no MATLAB name."""
    sname = "ml_schema_" + fname
    if names.legal("matlab", sname, "file"):
        raise Refused("its schema file name %s is not a MATLAB name of at most %d characters (Model.m finds it by "
                      "the core's name)" % (sname, NAME_MAX))
    return sname


def m_str(text):
    """A MATLAB char literal of `text` (UTF-8 in the source, as MATLAB R2020a+ and Octave read it); a text holding a
    control character as sprintf of its escaped form."""
    text = "" if text is None else str(text)
    if all(ord(ch) >= 32 and ch != "\x7f" for ch in text):
        return "'%s'" % text.replace("'", "''")
    out = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "%":
            out.append("%%")
        elif ch == "'":
            out.append("''")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif ord(ch) < 32 or ch == "\x7f":
            out.append("\\x%x" % ord(ch))
        else:
            out.append(ch)
    return "sprintf('%s')" % "".join(out)


def doc_line(text):
    """A comment line's text: one line."""
    return " ".join(str(text or "").split())


def m_double(x):
    """A double as a MATLAB literal (Python's shortest round-trip repr; a whole number as an integer literal)."""
    if isinstance(x, str):
        word = x.strip().lower()
        if word in SPECIAL:
            return SPECIAL[word]
        x = float(word)
    v = float(x)
    if v != v:
        return "NaN"
    if v in (float("inf"), float("-inf")):
        return "Inf" if v > 0 else "-Inf"
    if v == int(v) and abs(v) < 2 ** 53:
        return "-0" if (v == 0 and str(v).startswith("-")) else "%d" % int(v)
    return repr(v)


def _as_float(x):
    """A JSON number, or one of the texts "inf" / "-inf" / "nan", as a float (a caller has checked the form)."""
    v, why = plan.stated_value("float", x)
    if why:
        raise Refused(why)
    return v


def _exact_plain(v):
    """True when MATLAB reads the plain literal of v back exactly (a whole number below 2^53, or a non-finite)."""
    return v != v or v in (float("inf"), float("-inf")) or (v == int(v) and abs(v) < 2 ** 53)


def m_doubles(values, exact=False):
    """A row of doubles. `exact`: every element MATLAB could misread as a decimal is written as hex2num of its IEEE
    bits (MATLAB's and Octave's hex2num read a cell of 16-digit texts as a column)."""
    vals = [_as_float(x) for x in values]
    if not vals:
        return "zeros(1, 0)"
    if exact and not all(_exact_plain(v) for v in vals):
        return "hex2num({%s})'" % wrap(["'%s'" % struct.pack(">d", v).hex() for v in vals])
    return "[%s]" % wrap([m_double(v) for v in vals])


def m_int64(v):
    """An exact int64 literal (a double literal above 2^53 would round: written as hi * 2^32 + lo in int64)."""
    v = int(v)
    if abs(v) < 2 ** 53:
        return "int64(%d)" % v
    hi, lo = v >> 32, v & 0xFFFFFFFF
    return "(int64(%d) * int64(4294967296) + int64(%d))" % (hi, lo)


def m_int64s(values):
    vals = [int(v) for v in values]
    if not vals:
        return "zeros(1, 0, 'int64')"
    if all(abs(v) < 2 ** 53 for v in vals):
        return "int64([%s])" % wrap(["%d" % v for v in vals])
    return "[%s]" % wrap([m_int64(v) for v in vals])


def wrap(parts, sep=", ", width=110):
    """The literals `parts` joined by `sep`, broken into MATLAB continuation lines between parts (never inside one:
    a quoted text may hold the separator) when the line is long."""
    text = sep.join(parts)
    if len(text) <= width:
        return text
    out, line = [], ""
    for part in parts:
        if line and len(line) + len(part) + len(sep) > width:
            out.append(line + sep.rstrip() + " ...")
            line = part
        else:
            line = part if not line else line + sep + part
    out.append(line)
    return "\n    ".join(out)


def m_cellstr(items, column=False):
    if not items:
        return "cell(0, 1)" if column else "cell(1, 0)"
    return "{%s}" % wrap([m_str(x) for x in items], "; " if column else ", ")


def m_value(v):
    """A manifest constant (or a fixture field) as a MATLAB value: None [], a bool true / false, an int a double (an
    int64 above 2^53), a float a double, a str a char row, a list of numbers a row, a list of texts a cell row, any
    other list a cell row, a dict a containers.Map (any key)."""
    if v is None:
        return "[]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return m_double(v) if abs(v) < 2 ** 53 else m_int64(v)
    if isinstance(v, float):
        return m_double(v)
    if isinstance(v, str):
        return m_str(v)
    if isinstance(v, list):
        if v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return "[%s]" % wrap([m_value(x) for x in v])
        if all(isinstance(x, str) for x in v):
            return m_cellstr(v)
        return "{%s}" % wrap([m_value(x) for x in v])
    if isinstance(v, dict):
        if not v:
            return "containers.Map()"
        return "containers.Map({%s}, {%s}, 'UniformValues', false)" % (
            ", ".join(m_str(k) for k in v), ", ".join(m_value(x) for x in v.values()))
    return m_str(str(v))


# ---- what MATLAB offers


def matlab_method_reason(mp):
    """Why the MATLAB runtime has no form for a method plan, or None (offered): plan.method_left_reason by
    MATLAB_RULES."""
    return plan.method_left_reason(mp, MATLAB_RULES)


def matlab_estimator_reason(ep):
    """Why MATLAB does not offer an estimator plan, or None: plan.estimator_left_reason by MATLAB_RULES."""
    return plan.estimator_left_reason(ep, MATLAB_RULES)


def matlab_offered(estimators, taken):
    """(estimators, left): of the estimator plans, the ones MATLAB offers, each with `matlab_methods` [(MATLAB name,
    method plan)] and `matlab_attributes` (the attribute plans read as properties); `taken` the lower-case names already
    in +mojolearn (a case-insensitive file system holds one file per name), extended here."""
    out, left = [], []
    # lane wire-gen2 (C56): a named constructor ("Embedding.from_pretrained", "the retired distributed IVF holder.from_index") is the
    # class's STATIC method, made by the entry's name (Model.construct_named) and adopted as the class
    ctors = {}
    for e in estimators:
        made = e["constructs"]
        if made is None or e["c_pending"]:
            continue
        cls, ctor = made
        try:
            mctor = identifier(ctor, "constructor")
            schema_name("%s__%s" % (cls, ctor))
        except Refused as why:
            left.append((e["name"], None, "MATLAB: %s; make it with mojolearn.Model.construct_named('%s', "
                         "...)" % (why, e["name"])))
            continue
        ctors.setdefault(cls, []).append((mctor, e))
    for e in estimators:
        name = e["name"]
        if e["constructs"] is not None:
            continue  # the class's static method (above), its schema file written beside the class's
        reason = matlab_estimator_reason(e)
        if reason:
            left.append((name, None, reason))
            continue
        try:
            mname_e = identifier(name, "estimator")
            if mname_e != name:
                # (lane adapter-names) a class is not renamed: Model.m and tests/run_tests.m find it by the core's
                # name (feval(['mojolearn.' estimator]), ml_schema_<name>)
                raise Refused("the estimator %s would be the class %s, but the runtime finds a class by its core "
                              "name" % (name, mname_e))
            if name in RUNTIME_CLASSES:
                # lane matlab-mojo (the names rule): a core class meeting a hand-written runtime class FAILS generation
                raise NameClash("MATLAB: the estimator %s would be +mojolearn/%s.m, the runtime's own class: rename "
                                "the runtime's class (the names rule)" % (name, name))
            schema_name(name)
            if name.lower() in taken:
                raise Refused("the name %s is also %s's (one file per name, case-insensitively)" % (
                    name, taken[name.lower()]))
        except Refused as why:
            left.append((name, None, "MATLAB: %s; make it with mojolearn.Model('%s', ...)" % (why, name)))
            continue
        taken[name.lower()] = name
        members = {}
        methods = []
        for m in e["methods"]:
            why = matlab_method_reason(m)
            if why:
                left.append((name, m["name"], why))
                continue
            if m["hidden"]:
                continue  # lane adapt2 (nn2b2 W2): the core's delivery at construction ('new_block'), no public method
            if m["protocol"]:
                mname = PROTOCOL_NAMES.get(m["protocol"])
                if mname is None:
                    left.append((name, m["name"], "MATLAB: protocol %s has no MATLAB form; reach it with "
                                                  "m.apply_method('%s', ...)" % (m["protocol"], m["name"])))
                    continue
            else:
                # lane matlab-mojo (plan `public_taken`, as C++ / Rust / Go / Julia): Python's ONE name for two core
                # methods (Conv2d's forward on arrays, forward_tensor on a tape tensor) is offered by its CORE name
                # (was: LEFT, "the name forward is also the method forward's")
                mname = m["name"] if m.get("public_taken") else m["public"]
                if mname in RUNTIME_VERBS and mname == m["name"]:
                    continue  # the runtime's verb (Model.m) serves it
                if m["constructor_fit"]:
                    continue  # the constructor takes the data and fits
            try:
                # (lane matlab-mojo, the names rule: MATLAB's own name takes the suffix, a Model.m name is a NameClash;
                # was: both LEFT, "the name %s is the runtime's")
                mname = member_name(mname, "method", name, m["name"])
                if mname.lower() in members:
                    raise Refused("the name %s is also %s's" % (mname, members[mname.lower()]))
            except Refused as why:
                left.append((name, m["name"], "MATLAB: %s; reach it with m.apply_method('%s', ...)" % (
                    why, m["name"])))
                continue
            members[mname.lower()] = "the method " + m["name"]
            if m["protocol"] == "contains":
                # (audit matlab-mojo: the isKey word estimator_file writes beside `contains` is a member name too)
                if "iskey" in members:
                    raise NameClash("MATLAB: %s's isKey (the word of its contains) meets %s" % (name, members["iskey"]))
                members["iskey"] = "the isKey of " + m["name"]
            methods.append((mname, m))
        attrs = []
        for a in e["attributes"]:
            aname = a["name"]
            if a["c_pending"]:
                left.append((name, aname, "C path: %s" % a["c_pending"]))
                continue
            try:
                pname = member_name(aname, "attribute", name, aname)  # (lane matlab-mojo: the names rule, as methods)
                if pname.lower() in members:
                    raise Refused("the name %s is also %s's" % (pname, members[pname.lower()]))
            except Refused as why:
                left.append((name, aname, "MATLAB: %s; read it with m.attribute('%s')" % (why, aname)))
                continue
            members[pname.lower()] = "the attribute " + aname
            attrs.append(dict(a, matlab_name=pname))
        named = []
        for ctor, c in ctors.get(name, []):
            # (lane matlab-mojo, the names rule: MATLAB's own name takes the suffix, a Model.m name is a NameClash)
            ctor = member_name(ctor, "constructor", name, c["name"])
            if ctor.lower() in members:
                left.append((c["name"], None, "MATLAB: the name %s is also %s's; make it with "
                             "mojolearn.Model.construct_named('%s', ...)" % (ctor, members[ctor.lower()], c["name"])))
                continue
            members[ctor.lower()] = "the constructor " + ctor
            named.append((ctor, c))
        out.append(dict(e, matlab_methods=methods, matlab_attributes=attrs, matlab_ctors=named))
    offered = {e["name"] for e in out}
    for cls, items in sorted(ctors.items()):
        if cls not in offered:
            for ctor, c in items:
                left.append((c["name"], None, "MATLAB: its class %s is not offered; make it with "
                             "mojolearn.Model.construct_named('%s', ...)" % (cls, c["name"])))
    return out, left


def module_path(module):
    """The package folders of a public module ("models.config" -> ["models", "config"]), or Refused."""
    parts = [identifier(p, "module") for p in module.split(".")] if module else []
    if parts and parts[0].lower() == INTERNAL_NAME:
        raise Refused("the module %s would share +mojolearn/+%s, the runtime's helpers" % (module, INTERNAL_NAME))
    return parts


def function_dir(parts):
    return PKG + "".join("+%s/" % p for p in parts)


def register_modules(plans, taken):
    """Every module folder (+<module>, +<module>/+<sub>) of the functions and constants, registered in its parent
    folder BEFORE any file name: a function or constant file of the same name in that folder (mojolearn.metrics.m
    beside +metrics) would shadow the package, so the FILE is left out, never the module."""
    for item in list(plans["functions"]) + list(plans["constants"]):
        try:
            parts = module_path(item["module"])
        except Refused:
            continue
        for k, p in enumerate(parts):
            taken.setdefault(function_dir(parts[:k]), {}).setdefault(p.lower(), "+" + p)


def place(taken, parts, name, owner):
    """Claim file `name`.m in the folder of `parts` for `owner`, or Refused (one file per name, case-insensitively;
    a module folder of that name)."""
    names = taken.setdefault(function_dir(parts), {})
    if name.lower() in names:
        raise Refused("the name %s is also %s's (one file per name, case-insensitively)" % (name, names[name.lower()]))
    names[name.lower()] = owner


def matlab_functions(functions, taken):
    """(functions, left): of the function plans, each offered one with `matlab_dir` (its package folder) and
    `matlab_name`; a c_pending one is not offered; the name rules per folder (`taken`: {folder: {lower name: owner}}).
    MATLAB passes the plan's `public_params` / `public_arrays` (an out= destination and a C-only part are left, listed
    here)."""
    out, left = [], []
    for f in functions:
        path = f["path"]
        if f["c_pending"]:
            left.append((path, None, "C path: %s" % f["c_pending"]))
            continue
        try:
            parts = module_path(f["module"])
            name = identifier(f["name"], "function")
            folder = function_dir(parts)
            try:
                place(taken, parts, name, path)
            except Refused:
                # lane matlab-mojo (core-vs-core, the names rule: the core name, then the one suffix; never LEFT): a
                # second function whose file name another of its folder holds case-insensitively (m.foo beside m.Foo)
                # is foo_.m, its help naming the core name (qualified_note)
                name += names.RENAME_SUFFIX[LANG][None]
                place(taken, parts, name, path)
        except Refused as why:
            left.append((path, None, "MATLAB: %s" % why))
            continue
        for p in f["params"]:
            if p["dst_of"]:
                left.append((path, p["name"], "out= (%s): MATLAB writes no caller's array in place; the output %s "
                             "is returned" % (p["name"], p["dst_of"])))
        for a in f["arrays"]:
            # (lane forms-b: a C-only part of another argument is offered: that argument given as a struct of its parts
            # sends each field as the part, Model.call_function_all; before, it was LEFT, "MATLAB passes it whole")
            if "BF16" in a["dtypes"]:
                left.append((path, a["name"], "BF16: MATLAB has no bfloat16 type; the other dtypes of %s are "
                             "passed" % a["name"]))
        # lane w682b: an OPTIONAL array the core writes in place (fft's / special's / spatial's out=) is not a MATLAB
        # argument, as Python's out= value is not (above): a MEX input is read-only and copy-on-write, and the
        # function returns its output (src/capi/tests/stand_in/language_facts.json "matlab"). It was an argument, and
        # the gateway lent mxGetData of the caller's array, which the core wrote
        outs = {a["name"] for a in f["arrays"] if a.get("inplace") and a.get("optional")}
        for n in sorted(outs):
            left.append((path, n, "%s= (an array written in place): MATLAB writes no caller's array in place; the "
                         "output is returned" % n))
        out.append(dict(f, matlab_dir=folder, matlab_name=name, matlab_parts=parts,
                        public_arrays=[a for a in f["public_arrays"] if a["name"] not in outs],
                        positional=[n for n in f["positional"] if n not in outs],
                        signature_positional=[n for n in f["signature_positional"] if n not in outs]))
    return out, left


def returned_arrays(f):
    """lane w682b: the arrays the core writes that are not "overwrite" (clip_grad_norm_'s grads: read, then written),
    returned after the function's outputs under their own names (Model.call_function_all: the copies the core wrote; a
    MATLAB array is never written in place). An "overwrite" array's values are the function's own output."""
    return [a["name"] for a in f["public_arrays"] if a.get("inplace") and not a.get("overwrite")]


def matlab_constants(constants, taken):
    out, left = [], []
    for c in constants:
        full = c["full"]
        try:
            parts = module_path(c["module"])
            name = identifier(c["name"], "constant")
            folder = function_dir(parts)
            value = c["value"]
            if c["form"] == "pairs":
                text = "{%s}" % "; ".join(", ".join(m_value(x) for x in pair) for pair in value or [])
            else:
                text = m_value(value)
            try:
                place(taken, parts, name, full)
            except Refused:
                # lane matlab-mojo (core-vs-core, the names rule: the core name, then the one suffix; never LEFT): a
                # constant whose file a function of its folder holds case-insensitively (linalg.PROFILE beside
                # linalg.profile) is PROFILE_.m, its help naming the core name (qualified_note)
                name += names.RENAME_SUFFIX[LANG][None]
                place(taken, parts, name, full)
        except (Refused, TypeError) as why:
            left.append((full, None, "MATLAB: %s" % why))
            continue
        out.append(dict(c, matlab_dir=folder, matlab_name=name, matlab_value=text, matlab_parts=parts))
    return out, left


# ---- the estimators


def value_type(p):
    """The value type the gateway reads a parameter by: the manifest's, and (lane wiring-rows, plan "bools_mask":
    TotalCountNormalizer's columns) "integers" for a param that tells a mask from indices, so the gateway sends a
    logical array as INTEGERS | MOJOLEARN_VALUE_BOOLS and whole numbers as INTEGERS (mojolearn_mex.c `ml_value`).
    Lane leftovers-b (Andrew, 2026-12-08: MATLAB counts from 1 like Julia and R): "|positions" on a parameter the
    manifest marks positions, shown in the parameter's type text (no MATLAB code reads it: the test runner that did,
    run_tests.m, is gone); the gateway sends the value as given and the core takes it from the state's or the
    call's base (lane last-g2: the gateway's per-value MOJOLEARN_VALUE_BASE1 mark is deleted); the adapter shifts
    nothing."""
    return (p["value"] + ("|integers" if p.get("bools_mask") else "")
            + ("|positions" if p.get("positions") or p.get("position") else ""))


def param_doc(devices, modes, p):
    """A value plan's doc line; `devices` / `modes` the estimator's (a function's: none)."""
    default = "required" if p["required"] else (
        "default %s" % (SPECIAL.get(str(p["default_number"]).lower(), str(p["default_number"]))
                        if p["has_default_number"] else json.dumps(p["default"])))
    extra = ""
    if p["name"] == "device" and devices:
        extra = " Kernels exist for: %s; the loaded library runs one column (mojolearn.Model.column())." % ", ".join(
            devices)
    if p["name"] == "numeric_mode" and modes:
        extra = " Kernels exist for: %s." % ", ".join(modes)
    if p["named_value"]:
        # lane forms-b (plan "named_value": MultiLabelBinarizer classes): the gateway sends the value as MATLAB holds
        # it, by its "array" type: a cell of texts as TEXTS, an integer-class array as INTEGERS (exact), numbers as ARRAY
        extra += " A cell of texts, an integer array (kept exact) or numbers."
    if p.get("positions"):
        # (2026-12-16) the core takes MATLAB's 1 from a position it is given (src/core/index_base.mojo)
        extra += " A position, counted from 1 as MATLAB counts (0 and negative values are refused)."
    return "%s (%s, %s).%s" % (doc_line(p["doc"]).rstrip("."), p["value"], default, extra)


def method_doc(m):
    words = ", ".join(q["name"] for q in m["params"])
    text = "The Python method %s%s." % (m["name"], (" (keywords: %s)" % words) if words else "")
    if m.get("doc"):
        # (2026-12-16) the method's own text (the schema's method "doc"), after the line naming it
        text += " " + doc_line(m["doc"])
    return text + method_forms_doc(m)


def method_value_help(m, indent="            "):
    """(2026-12-16) The help lines below a method's H1 line: each keyword with its text, type and default
    (`param_doc`), each output with its text (the schema's param and output "doc"), as `help obj.method` shows
    them; comment lines of at most 120 characters. [] when none carries a text."""
    texts = ["%s: %s" % (a["name"], doc_line(a["doc"])) for a in m.get("arrays") or [] if a.get("doc")]
    texts += ["%s: %s" % (p["name"], param_doc((), (), p)) for p in m.get("params") or [] if p.get("doc")]
    texts += ["Returns %s: %s" % (o["name"], doc_line(o["doc"])) for o in m.get("outputs") or [] if o.get("doc")]
    lines = []
    for text in texts:  # driver-loop: over the method's documented values (generation time)
        line = ""
        for word in text.split(" "):
            if line and len(indent) + 4 + len(line) + 1 + len(word) > 120:
                lines.append("%s%%   %s" % (indent, line))
                line = "  " + word
            else:
                line = (line + " " + word) if line else word
        if line:
            lines.append("%s%%   %s" % (indent, line))
    return lines


def method_forms_doc(m):
    """Lane forms-b round 2 (wiring-core's method keys): what the method also takes, in MATLAB's words."""
    extra = ""
    if m.get("x_rank4"):
        # "x_rank4" (MOJOLEARN_INPUT_X4): the gateway passes an n x c x h x w X as n rows of c*h*w in C order
        extra += " X may be an n x c x h x w array of images."
    if m.get("fit_keywords_of"):
        # "fit_keywords_of" (RFE.fit(**fit_params)): any other name-value pair goes to that estimator's fit
        extra += " Other name-value pairs are the fit keywords of the estimator given as %s." % m["fit_keywords_of"]
    # (lane runtime-decisions: the "exog_rows" doc line is gone with the key: the core takes exog in any rank)
    return extra


def session_members(e, functions, estimators=()):
    """lane w885: the library's functions, and (lane w897) its estimators, as members of the class whose method calls them
    (Session): {"properties": [(MATLAB name, path)], "shared": {a method's name: the module it is too}, "estimators": the
    count of the last properties that are estimators}, or None for any other class. The names are the schema's
    (plan.session_names, the offered classes); one whose name the class or the runtime already has is not one (Session's own
    cumsum is the operation)."""
    if not any(m["calls_functions"] for m in e["methods"]):
        return None
    modules, top = plan.session_names(functions)
    taken = {mname for mname, _m in e["matlab_methods"]}
    own = taken | runtime_names() | RUNTIME_VERBS | {a["matlab_name"] for a in e["matlab_attributes"]}
    out = {"properties": [], "shared": {}, "estimators": 0}
    for path in sorted(modules) + top:
        mname = identifier(path, "module" if path in modules else "function")
        if mname in MATLAB_OWN:
            mname += names.RENAME_SUFFIX[LANG][None]
        if path in modules and mname in taken:
            out["shared"][mname] = path
        elif mname not in own:
            out["properties"].append((mname, path))
    used = {mname for mname, _path in out["properties"]} | own | set(out["shared"])
    made = [x["name"] for x in estimators if x is not e and x["name"] not in used and x["name"] not in MATLAB_OWN]
    out["properties"] += [(name, name) for name in sorted(made)]
    out["estimators"] = len(made)
    return out


def estimator_file(e, functions=(), estimators=()):
    name = e["name"]
    session = session_members(e, functions, estimators)
    if session:
        # (its method "function" is what every one of these members calls, Model.m session_function: no member itself)
        e = dict(e, matlab_methods=[(n, m) for n, m in e["matlab_methods"] if not m["calls_functions"]])
    lines = ["classdef %s < mojolearn.Model" % name,
             "%%%s  %s" % (name.upper(), doc_line(e["doc"])),
             "%",
             "%%   m = mojolearn.%s(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the "
             "core);" % name]
    if e["construct_input"] == "data":
        lines[-1] = ("%%   m = mojolearn.%s(data, Name, Value, ...) makes the model from data (a matrix, or a vector "
                     "for one signal) at once;" % name)
    vp = matlab_varargs(e)
    if vp is not None:
        # lane w664: the varargs form (Model.m's constructor, s.varargs_param)
        lines.append("%%   m = mojolearn.%s(item1, item2, ..., Name, Value, ...) gives %s as the leading arguments "
                     "(one list, as '%s', {item1, item2} sends; the core copies them);" % (name, vp["name"], vp["name"]))
    lines += ["%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python "
              "name."]
    if any(m.get("x_table") for m in e["methods"]):
        # lane forms-c (plan `x_table` / `text_x`, TABLE_FORM): the methods whose X may be a table, in MATLAB's words
        if e.get("text_x"):
            lines.append("%   X may be a table: numeric and logical variables as numbers, cellstr, string and categorical "
                         "variables as categories (cat_features).")
        else:
            # lane caps2-adapt (item 2): a variable of numbers in another form (a cell of numbers) is read as numbers
            # by every family (core/admission_table.mojo `table_call_in`); a text one is refused
            lines.append("%   X may be a table of numeric and logical variables (a cell of numbers is read as its "
                         "numbers; a text or categorical variable is refused).")
    lines.append("%")
    params = e["params"]
    if params:
        lines.append("%   Parameters (name-value; [] is Python's None):")
        for p in params:
            lines.append("%%     %s: %s" % (p["name"], param_doc(e["devices"], e["modes"], p)))
    methods = e["matlab_methods"]
    if methods:
        lines.append("%   Methods: " + ", ".join(mname for mname, _ in methods))
    for mname, mp in methods:
        if plan.list_form(mp):
            # lane adapters-thin (K2, THE LIST FORM): the rule's words (plan.split_doc), the same in every language
            lines.append("%%   %s: %s" % (mname, doc_line(plan.split_doc(plan.list_form(mp)))))
    if e["matlab_attributes"]:
        lines.append("%   Fitted attributes (properties): " + ", ".join(a["matlab_name"]
                                                                   for a in e["matlab_attributes"]))
    # lane w885: a session's modules and top-level functions as properties (s.signal.find_peaks(x, 'height', 0.5)); the two
    # modules a method of the class shares its name with (fft, interpolate) are that method called with no argument
    if session:
        lines.append("%   The library's functions, by their references' names, on the session's tensors (help "
                     "mojolearn.SessionFunctions): " + ", ".join(
                         m for m, _path in session["properties"][:len(session["properties"]) - session["estimators"]])
                     + ", " + ", ".join(sorted(session["shared"])))
        lines.append("%   Its estimators, by their classes' names, made in the session (help mojolearn.SessionEstimator): "
                     "pca = s.PCA('n_components', 3); pca.fit(x)")
    lines += ["%", "%" + HEAD[1:], ""]
    if session:
        lines.append("    properties (Dependent)")
        lines += ["        %s  %% %s on the session's tensors." % (m, path) for m, path in session["properties"]]
        lines += ["    end", ""]
    if e["matlab_attributes"]:
        lines.append("    properties (Dependent)")
        for a in e["matlab_attributes"]:
            lines.append("        %s  %% %s%s" % (a["matlab_name"], doc_line(a["doc"]),
                                                  core_note(a["name"], a["matlab_name"])))
        lines += ["    end", ""]
    lines += ["    methods",
              "        function obj = %s(varargin)" % name,
              "            obj@mojolearn.Model('%s', varargin{:});" % name,
              "        end"]
    getters = [(a["matlab_name"], "obj.attribute('%s')" % a["name"]) for a in e["matlab_attributes"]]
    getters += [(mname, "mojolearn.SessionFunctions(obj, '%s')" % path)
                for mname, path in (session["properties"] if session else ())]
    lines += ([""] if getters else []) + ["        function v = get.%s(obj), v = %s; end" % g for g in getters]
    if e["matlab_ctors"]:
        # lane wire-gen2 (C56): the named constructors, static: the state made by the entry's name, adopted as this
        # class (its methods and attributes are the class's)
        lines += ["    end", "", "    methods (Static)"]
        for k, (ctor, c) in enumerate(e["matlab_ctors"]):
            if k:
                lines.append("")
            lines += ["        function obj = %s(varargin)" % ctor,
                      "            %%%s  %s%s" % (ctor.upper(), doc_line(c["doc"]),
                                             core_note(c["constructs"][1], ctor, c["name"])),
                      "            obj = mojolearn.%s(mojolearn.Model.construct_named('%s', varargin));" % (
                          name, c["name"]),
                      "        end"]
        lines += ["    end", "", "    methods"]
    for mname, m in methods:
        lines.append("")
        if m["protocol"] == "getitem":
            first = m["params"][0]["name"] if m["params"] else "ind"
            lines += ["        function varargout = getitem(obj, i)",
                      "            %%GETITEM  Python's __getitem__ (%s): item i, counting from 0." % m["name"],
                      "            [varargout{1:max(nargout, 1)}] = obj.apply_method('%s', '%s', i);" % (m["name"],
                                                                                                    first),
                      "        end"]
            continue
        if m["protocol"] == "setitem":
            # audit doors-data D: Python's obj[key] = value, its two keywords (key, value) in the manifest's order
            ps = [p["name"] for p in m["params"]]
            if len(ps) != 2:
                raise ValueError("matlab_template: %s: __setitem__ takes two keywords (key, value), the manifest "
                                 "gives %d" % (m["name"], len(ps)))
            lines += ["        function setitem(obj, key, value)",
                      "            %%SETITEM  Python's __setitem__ (%s): obj[key] = value." % m["name"],
                      "            obj.apply_method('%s', '%s', key, '%s', value);" % (m["name"], ps[0], ps[1]),
                      "        end"]
            continue
        it = iterated_of(methods, m)
        if it is not None:
            # thin3-g2 (manifest "iterated": {"window", "total", "chunk"}: LeavePOut.split over split_window, as
            # python_template.py's generator and Julia's / R's lazy split): the method answers a mojolearn.Windows
            # (hasNext / next: one window call per `chunk` splits, each the core's {train, test}; the count once). The
            # whole answer stays reachable by name, m.apply_method('<name>', ...)
            window, total, chunk = it
            lines += ["        function w = %s(obj, varargin)" % mname,
                      "            %%%s  %s Lazily: a mojolearn.Windows of {train, test} (w.hasNext(), w.next()), "
                      "%d splits read at a time (%s); w.Count from %s; m.apply_method('%s', ...) answers them all.%s" % (
                          mname.upper(), method_doc(m), chunk, window, total, m["name"],
                          core_note(method_source(m), mname, m["name"])),
                      "            w = mojolearn.Windows(obj, '%s', '%s', %d, varargin);" % (window, total, chunk),
                      "        end"]
            continue
        lines += ["        function varargout = %s(obj, varargin)" % mname,
                  "            %%%s  %s%s" % (mname.upper(), method_doc(m), core_note(method_source(m), mname,
                                                                                    m["name"]))]
        lines += method_value_help(m)  # (2026-12-16) its keywords' and outputs' texts, in its help
        if session and mname in session["shared"]:
            lines += ["            %%   With no argument, the functions of the module (s.%s.<name>(x))." % mname,
                      "            if nargin == 1",
                      "                varargout = {mojolearn.SessionFunctions(obj, '%s')};" % session["shared"][mname],
                      "                return;", "            end"]
        lines += ["            [varargout{1:max(nargout, 1)}] = obj.apply_method('%s', varargin{:});" % m["name"],
                  "        end"]
        if m["protocol"] == "contains":
            # (audit matlab-mojo: Python's `key in obj` keeps its core name, `contains`; MATLAB's containers.Map word
            # `isKey` answers the same call, one line, no logic of its own)
            lines += ["", "        function varargout = isKey(obj, varargin)",
                      "            %%ISKEY  m.contains(key) by containers.Map's word: the core's found word.",
                      "            [varargout{1:max(nargout, 1)}] = obj.%s(varargin{:});" % mname,
                      "        end"]
    lines += sequence_lines(e, methods)
    lines += ["    end", "end"]
    return "\n".join(lines) + "\n"


def sequence_lines(e, methods):
    """lane w664a (the manifest's "sequence_of", plan `sequence_of`: Sequential.layers): Python's len(model) and
    model[i] in MATLAB's protocol names (PROTOCOL_NAMES: len, getitem from 0 as every getitem here counts), over that
    method's answer: the core's list, the RESULT's root, which the one nested reader answers as a cell row (Model.m).
    len counts its cells, getitem(i) answers cell i + 1 as the core nested it (a layer's tuple). Each is one call of
    the method, as Python's len(model) is; nothing is counted or built here. No numel / subsref overload (MATLAB's own
    indexing of the object stays as it is). Every other class: no line."""
    seq = e.get("sequence_of")
    got = next((mn for mn, m in methods if m["name"] == seq and not m["protocol"]), None) if seq else None
    if got is None:
        return []
    taken = {mn.lower() for mn, _m in methods} | {a["matlab_name"].lower() for a in e["matlab_attributes"]}
    if any(m["protocol"] in ("len", "getitem") for _mn, m in methods) or {"len", "getitem"} & taken:
        raise ValueError("matlab_template: %s states sequence_of %s and a len / getitem method: both would be its len / "
                         "getitem" % (e["name"], seq))
    return ["",
            "        function n = len(obj)",
            "            %%LEN  Python's len(model): the number of items %s answers (the core's list)." % got,
            "            n = numel(obj.%s());" % got,
            "        end",
            "",
            "        function v = getitem(obj, i)",
            "            %%GETITEM  Python's model[i]: item i (from 0, as every getitem counts) of %s's answer, as the core "
            "nests it." % got,
            "            items = obj.%s();" % got,
            "            v = items{i + 1};",
            "        end"]


def iterated_of(methods, m):
    """(window method's Python name, total method's Python name, chunk) of a method answered lazily (manifest
    "iterated": LeavePOut.split over split_window), or None (no "iterated", or its window / total method not offered in
    MATLAB: the method keeps its whole answer). `methods` the class's [(MATLAB name, method)]."""
    it = m.get("iterated")
    if not isinstance(it, dict) or not it.get("window"):
        return None
    offered = {x["name"] for _, x in methods}
    if it["window"] not in offered or it.get("total") not in offered:
        return None
    return it["window"], it["total"], int(it["chunk"])


def call_form(m):
    """The call form the runtime routes the method by (Model.m apply): "names" (op NAMES), "result" (several,
    data-sized, X-less or keyword-sized outputs, every one read from a RESULT), "" (the core's method answer: a sized rows
    dst, a scalar, a fit). A FIT method keeps the fit path unless it gives several or data-sized outputs (the R
    template's rule, r_template.r_call): the plan's route in MATLAB's words (the core's answer is "")."""
    return {"names": "names", "result": "result"}.get(m["route"], "")


# (thin6-g2: `OUTPUT_CONTAINERS`, `output_container`, `container_spec` and `method_container` are deleted: a method's
# and (thin6-core M1) a function's output container are the core's nested RESULT, read by Model.m's one nested reader;
# no container spec is written into the schema data)


def method_types(m):
    """[(keyword, value type)] of a method plan: its params, then its keyword inputs (plan `keyword_inputs`) in
    MATLAB's value words."""
    types = [(q["name"], value_type(q)) for q in m["params"]]
    types += list(m["keyword_input_types"])  # (adapters4, difference 7: the plan's one table)
    return types


def method_info(m):
    """One method's data for the runtime, a struct() literal (every cell field wrapped in braces: a 1 x 1 struct)."""
    types = method_types(m)
    outs = [o["name"] for o in m["outputs"]]
    positional = m["positional_all"]
    # (lane adapters2, ABI 14 row 4: no `y_cols`: y goes as MATLAB holds it and the core routes it by the schema)
    ro_attrs = m["result_object_attributes"]  # (the manifest's false: none)
    extra = ""
    # (lane runtime-decisions: "exog_series_from" and Model.exog_rows are gone: the core lays exog out from any rank)
    # (lane del-g2, core12: no 'x_table': Model.method_args / call_rich lay out every table X with table_in and the core
    # refuses it in its words for a method that takes X as an array)
    # (wave 32: no 'xform' mark: every X the gateway describes is presented in X's terms (mojolearn_mex.c
    # `ml_x_terms_dst`), as Python and Julia present it; the mark limited it to plan.X_FORM_KEYS methods and InverseRealSHT's
    # (nlat, nlon) answer came back as the member's 1 x nlat*nlon)
    if ro_attrs and m.get("result_object_has_class"):
        # lane adopt-r-matlab (core-forms B2): the Python class of the method's result object (STL fit's
        # DecomposeResult), the core's "@result_class", as R's python_class; read by the member-case runner's named_fit
        extra += ", 'result_class', %s" % m_str(m["result_object_class"])
    if m.get("grid_candidates"):
        # lane adopt-r-matlab (core-forms B3): a grid candidate's VALUES in the call's RESULT ("one" or "list"), a nested
        # estimator the handle the caller gave (Model.m call_named, the gateway's want_result 4)
        extra += ", 'grid', %s" % m_str(m["grid_candidates"])
    # (lane adapters-thin K2: no 'split_by': THE LIST FORM is the core's (Model.apply_plain reads the list nested); K6:
    # no 'nested': a nested_result RESULT arrives with dotted names. "iterated" (LeavePOut.split over split_window): the
    # class's method answers a mojolearn.Windows (class_file, thin3-g2); the method's spec here is its whole answer,
    # which m.apply keeps)
    return ("struct('call', %s, 'outputs', {%s}, 'param_names', {%s}, 'param_types', {%s}, 'positional', {%s}, "
            "'result_object', {%s}, 'rich', {%s}, 'sparse_out', %s, 'rich_kw', {%s}, "
            "'array_kw', {%s}%s)" % (
                m_str(call_form(m)), m_cellstr(outs if len(outs) > 1 else []), m_cellstr([n for n, _ in types]),
                m_cellstr([t for _, t in types]), m_cellstr(positional), m_cellstr(ro_attrs),
                rich_info(m),
                # lane wire-gen2 (C60 "output" "same" / "csr"): a sparse X answered sparse (Model.sparse_answer)
                "true" if m["sparse_output"] in ("same", "csr") else "false",
                # lane wire-gen2 (lack-a2 W10): the rich form of a fit given keyword arrays, and their names
                rich_info(m, True) if m["keyword_arrays"] else "[]",
                m_cellstr([a["name"] for a in m["keyword_arrays"]]), extra))


def rich_info(m, array_kw=False):
    """Lane wire-gen2 (ABI 13; the runtime half is Model.m `call_rich`, lane wire-gen): a method of the rich form (an
    admit method, C54 arrays, C55 outputs, lm1's byte / id inputs) as the struct call_rich reads; '[]' for any other
    method (the runtime's generic apply). Every field is the method plan's: order (`positional_order`: Python's
    positional names without the variadic array list; an admit method's `admit_order`), the input aliases, the array
    block, the outputs' kinds / classes / text forms, the RESULT fields read as raw bytes (U8)."""
    # (wave 27, matlab.log of box job cpc1-0097: a rich method that states no outputs answers the ONE output of its
    # output form, the plan's `form_outputs` named as the method, as R's rich data and the C runner read it; with none
    # named call_rich asked no RESULT and read nothing: AgglomerativeClustering.fit_predict answered no labels, the
    # Sequential's predict / predict_proba no rows. Was: `form_outputs` for the label sets only.)
    outs = m["outputs"] or m["form_outputs"]
    arrays = list(m["arrays"])
    if array_kw:
        # lane wire-gen2 (lack-a2 W10): a fit's keyword arrays (GradientBoosting's eval_set, group_id, ...) are the
        # call's array block under their keyword (a cell value: its items under the repeated key); this struct is
        # used only when one of them is given (Model.apply: 'rich_kw'), every other fit keeps its path
        arrays += m["keyword_arrays"]
        outs = []
    elif not m["rich"]:
        return "[]"
    order = m["positional_order"]
    if m["label_sets"] and not array_kw:
        # lane mlb-fix: THE LABEL SETS (plan `label_sets`: MultiLabelBinarizer's y, the samples' label sets): y is ONE
        # positional argument, the cell of sets (`fit(model, {[1 2], 3})`), the plan's `positional`, each set a block
        # entry 'y' (Model.m call_rich: a declared array's value before the call's y); its one output the plan's
        # `form_outputs` (named as the method, as the core names it), so transform / fit_transform answer the matrix
        # (with no output named, call_rich answered [] for transform and the model for fit_transform; the outputs are
        # every rich method's rule now, above)
        order = m["positional"]
    if m["call"] == "admit" and not array_kw:
        # (lane adapt2: Python's order, block_signature's: the declared arrays that are not held, a variadic one only
        # when Python takes it as ONE positional list (python_positional: step(grads)), then the values not keyword-only)
        order = m["admit_order"]
    held = [a["name"] for a in arrays if a["held"]]
    # adapters4 (genfix4 G4-2, plan "held_by"): arrays that are the held arrays of the model given as a param
    held_by = [(a["name"], a["held_by"]) for a in arrays if a["held_by"]]
    held_by_text = (", 'held_by_arrays', {%s}, 'held_by_params', {%s}" % (
        m_cellstr([a for a, _ in held_by]), m_cellstr([p for _, p in held_by]))) if held_by else ""
    # adapters4 (difference 2 closed: the rich slots are plan "rich_positional_order", which this order is; an unused
    # name keeps its slot and a value given there is dropped by Model.call_rich, as Python passes nothing)
    unused = [n for n in m["rich_unused"] if n in order]
    if unused:
        held_by_text += ", 'unused', {%s}" % m_cellstr(unused)
    holds = [a["name"] for a in arrays if a.get("holds")]
    if holds:
        # lane w667 (task O, plan "holds"): the arrays the call adds to the model's held ones (add_param_group;
        # Model.m call_rich keeps them in the model's held list after the call)
        held_by_text += ", 'holds', {%s}" % m_cellstr(holds)
    alias_from = [n for n, _ in m["input_aliases"]]
    alias_to = [t for _, t in m["input_aliases"]]
    # lane matlab-mojo (fix-cpp-args audit finding, as C++ / Rust / Go / Julia / R): 'array_optional' marks the declared
    # arrays that may be left out; Model.call_rich keeps a REQUIRED one that is not given as the one None slot, so the
    # next array is never read in its position (the core reads conformal X_train / y_train / ... by POSITION)
    return ("struct('order', {%s}, 'alias_from', {%s}, 'alias_to', {%s}, 'array_names', {%s}, "
            "'array_variadic', logical(%s), 'array_optional', logical(%s), 'array_dtypes', {{%s}}, 'arrays_named', %s, "
            "'ragged', %s, "
            "'x_dtype', %s, 'out_names', {%s}, 'out_kinds', {%s}, 'out_classes', {%s}, "
            "'raw_fields', {%s}, 'held', {%s}%s)" % (
                m_cellstr(order), m_cellstr(alias_from), m_cellstr(alias_to), m_cellstr([a["name"] for a in arrays]),
                "[%s]" % ", ".join("1" if a["variadic"] else "0" for a in arrays) if arrays else "zeros(1, 0)",
                "[%s]" % ", ".join("1" if a["optional"] else "0" for a in arrays) if arrays else "zeros(1, 0)",
                ", ".join(m_cellstr(a["block_dtypes"]) for a in arrays),
                "true" if m["arrays_named"] else "false", "true" if m["ragged"] else "false",
                m_str(m["x_dtype"] or ""), m_cellstr([o["name"] for o in outs]),
                m_cellstr([o["kind_word"] for o in outs]),
                m_cellstr([o["kind_name"] or "" for o in outs]),
                # (raw_fields: the outputs that ARE bytes; a "utf8" / "json" / "bool" one the core answers as TEXT / BOOL,
                # read as any field: lane w712, was read as bytes and decoded in Model.m `text_value`)
                m_cellstr([o["name"] for o in outs if o["dtype"] == "U8" and o["text"] in (None, "", "uint8")]),
                m_cellstr(held), held_by_text))


def matlab_varargs(e):
    """lane w664 (plan `varargs_param`): the parameter whose items MATLAB takes as the constructor's leading model
    arguments, `mojolearn.Sequential(l1, l2, l3, 'numeric_mode', 'identical')` (the Deep Learning Toolbox's layer
    list, one argument per layer), for a plain construction (no held, delivered or data form); None otherwise."""
    vp = e.get("varargs_param")
    if vp is None or e.get("held") or e.get("dict_delivered") or e.get("construct_input"):
        return None
    return vp


#: a schema's fields as most estimators have them, each the line `schema_file` writes for a class with nothing to say
#: there: ml_schema_data.m sets them once (`ml_schema_base`) and an estimator's function states only what differs
SCHEMA_BASE = (["s.construct_input = %s;" % m_str("")]
               + ["s.%s = %s;" % (field, m_cellstr([])) for field in (
                   "states", "as_names", "compose_names", "selves", "text_names", "raggeds", "answer_names",
                   "answer_forms")]
               + ["s.as_dtypes = zeros(1, 0);", "s.compose_specs = {};", "s.answer_values = {};"]
               + ["s.%s = %s;" % (field, m_str("")) for field in (
                   "held_param", "held_method", "held_array", "dict_param", "dict_method")])


def schema_file(e, fname=None):
    """An estimator's function of ml_schema_data.m: SCHEMA_BASE's fields and those that differ from them. `fname` (lane
    wire-gen2, C56): a named constructor's name ("Embedding__from_pretrained": Model.m's schema_of maps the entry's "."
    to "__")."""
    name = e["name"]
    fname = fname or name
    params = e["params"]
    attrs = e["attributes"]
    methods = e["methods"]
    as_pairs = [(a["name"], AS_DTYPES[a["as"]]) for a in attrs if a["as"] in AS_DTYPES]
    composes = [(a["name"], a["compose"]) for a in attrs if a["compose"] is not None]
    lines = ["function s = ml_schema_%s()" % fname,
             "s = ml_schema_base();",
             "s.name = %s;" % m_str(name),
             "s.role = %s;" % m_str(e["role"]),
             "s.family = %s;" % m_str(e["family"]),
             "s.construct_input = %s;" % m_str(e["construct_input"] or ""),
             "s.param_names = %s;" % m_cellstr([p["name"] for p in params]),
             "s.param_types = %s;" % m_cellstr([value_type(p) for p in params]),
             "s.readings = %s;" % m_cellstr([p["reading"] or "" for p in params]),
             "s.attributes = %s;" % m_cellstr([a["name"] for a in attrs]),
             # (thin6-g2b: no "s.lists": one state or a list of them is the core's presented form, read by the gateway's
             # 'attribute_states' from mojolearn_estimator_attribute_form)
             "s.states = %s;" % m_cellstr([a["name"] for a in attrs if a["state"] or a["result"]]),
             "s.as_names = %s;" % m_cellstr([n for n, _ in as_pairs]),
             "s.as_dtypes = %s;" % ("[%s]" % ", ".join("%d" % d for _, d in as_pairs) if as_pairs else "zeros(1, 0)"),
             "s.compose_names = %s;" % m_cellstr([n for n, _ in composes]),
             # lane wire-gen (G2) / wire-gen2: the attributes Model.m answers without a plain read: the model itself
             # ("self"), an attribute holding a text (utf8 / json, answered as a text by the core), a list of byte strings
             # (ragged_lengths). (Lane w712: "text_forms", "dict_names" and "dict_keys" deleted: the core answers a text
             # as TEXT and a mapping as its fields. An always-None attribute and the None items of an int read are the core's
             # presented form, ABI 14 attribute_form: no `nones` / `sentinel_names` here; lane adapters2)
             "s.selves = %s;" % m_cellstr([a["name"] for a in attrs if a["self"]]),
             "s.text_names = %s;" % m_cellstr([a["name"] for a in attrs if a["text"]]),
             "s.raggeds = %s;" % m_cellstr([a["name"] for a in attrs if a["ragged_lengths"]])]
    specs = []
    for _, c in composes:
        fields = c["fields"]
        cparams = c["params"]
        specs.append("{%s, %s}" % (
            ("{%s}" % "; ".join("%s, %s" % (m_str(k), m_str(v)) for k, v in fields)) if fields else "cell(0, 2)",
            ("{%s}" % "; ".join("%s, %s" % (m_str(k), m_str(v)) for k, v in cparams)) if cparams else "cell(0, 2)"))
    lines.append("s.compose_specs = {%s};" % ", ".join(specs))
    # lane adapters-thin (K4): a container attribute (tuple / list / csr, rows included) is the core's nested RESULT,
    # read by Model.attribute_plain's one nested reader: no spec here. The one container MATLAB still builds: a STATE
    # attribute keyed by another (plan `keyed_states`: SurvivalX fitters_ by causes_), a containers.Map of the core's one
    # answer (lane w712a: "keyed_from", which nothing read, deleted)
    keyed = [a for a in attrs if a["keyed_states"]]
    if keyed:
        lines.append("s.keyed_names = %s;" % m_cellstr([a["name"] for a in keyed]))
    # lane adapt2: the construction's held arrays (plan `held`: param, delivering method, its variadic array), a value
    # delivered as named arrays (plan `dict_delivered`), the attributes answered without a plain read (plan `answer`:
    # the class's constant, the construction value; a hidden method's JSON document)
    held = e["held"]
    hp = held[0] if held else {"param": "", "method": "", "array": ""}
    lines += ["s.held_param = %s;" % m_str(hp["param"]),
              "s.held_method = %s;" % m_str(hp["method"]),
              "s.held_array = %s;" % m_str(hp["array"])]
    dd = e["dict_delivered"]
    lines += ["s.dict_param = %s;" % m_str(dd[0]["param"] if dd else ""),
              "s.dict_method = %s;" % m_str(dd[0]["method"] if dd else "")]
    vp = matlab_varargs(e)
    if vp is not None:
        # lane w664 (the manifest's class-level "varargs"): the parameter whose items are the constructor's leading
        # model arguments (Model.m's constructor reads it; no field for any other class, whose file is unchanged)
        lines.append("s.varargs_param = %s;" % m_str(vp["name"]))
    answers = []
    for a in attrs:
        form = a["answer"]
        if form == "class_value":
            answers.append((a["name"], form, m_str(str(a["class_value"]))))
        elif form == "param":
            answers.append((a["name"], form, "''"))
    for attr, method in e["json_answers"]:
        answers.append((attr, "json_of", m_str(method)))
    lines += ["s.answer_names = %s;" % m_cellstr([n for n, _, _ in answers]),
              "s.answer_forms = %s;" % m_cellstr([f for _, f, _ in answers]),
              "s.answer_values = {%s};" % ", ".join(v for _, _, v in answers)]
    lines.append("s.method_names = %s;" % m_cellstr([m["name"] for m in methods]))
    lines.append("s.method_info = cell(1, %d);" % len(methods))
    for k, m in enumerate(methods):
        lines.append("s.method_info{%d} = %s;" % (k + 1, method_info(m)))
    lines.append("end")
    return "\n".join(line for line in lines if line not in SCHEMA_BASE) + "\n"


def generated_file(words, left):
    """`words` the plans' core words (plan.build_plans "words")."""
    lines = ["function c = ml_generated()",
             "%ML_GENERATED  The core's words the runtime (+mojolearn/Model.m) reads, from capi/mojolearn_api.json.",
             HEAD, REGEN, "%"]
    lines += plan.header_lines(left, "%")
    lines += ["", "c = struct();",
              "% the schema the classes were made from: Model.m refuses a library built from another (a text: a double "
              "cannot hold 60 bits)",
              "c.schema_hash = %s;" % m_str(str(words["schema_hash"])),
              "c.abi_version = %d;" % int(words["abi_version"] or 0),
              "c.package_version = %s;" % m_str(str(words["package_version"]))]

    def word_struct(d):
        good = [(k, v) for k, v in (d or {}).items() if field_ok(k) and isinstance(v, int)]
        return "struct(%s)" % ", ".join("%s, %d" % (m_str(k), v) for k, v in good)

    lines += ["c.inputs = %s;" % word_struct(words["inputs"]),
              "c.outputs = %s;" % word_struct(words["outputs"]),
              "c.roles = %s;" % word_struct(words["roles"]),
              "c.list_words = %s;" % word_struct(words["estimator_list_words"]),
              "c.classes_labels = %d;" % int(words["classes_labels"]),
              "% the integer attributes and parameters whose definition bounds them to 32 bits (the manifest's "
              "int32_names): an int32; every other integer an int64 (Model.m attribute_plain)",
              "c.int32_names = {%s};" % ", ".join(m_str(n) for n in words["int32_names"])]
    # a warning's Python class by its category code (the manifest's notice_categories, which gen_member_schema.py reads
    # from the core's own lines): cell k is code k's class, 'Warning' for a code it does not name (+internal/ml_warn.m)
    cats = words["stated"]["notice_categories"]
    by_code = {int(v): k for k, v in cats.items()}
    top = max([0] + list(by_code))
    lines += ["% a warning's Python class by its category code (cell k: code k; 'Warning' where the core names none)",
              "c.category_words = {%s};" % ", ".join(m_str(by_code.get(k, "Warning")) for k in range(1, top + 1)),
              "end"]
    return "\n".join(lines) + "\n"


# ---- the functions and constants


def function_spec(f):
    """The spec a function file hands Model.call_function: its positional names (plan `positional`: Python's,
    keyword-only ones out), arrays (names, rank codes, list / named marks), value types and output names, over the
    plan's public arrays and values."""
    arrays = f["public_arrays"]
    params = f["public_params"]
    # (lane w630a: no 'by_key', genfix4 G4-1's one RESULT field per key, deleted with read_h5ad's `elements`; the name
    # stays the variable the spec's optional words are added to below)
    by_key = ""
    # (thin3-g2, thin2-core row 18: no 'follows': the core sets an output's followed dtype,
    # mojolearn_function_output_dtypes in the gateway's function call)
    # (thin6-g2, thin6-core M1: no 'container_names' / 'container_specs': a function output's container is nested by
    # the core, plan output "nested", read with the nested outputs)
    nested = [o["name"] for o in f["outputs"] if o["nested"]]
    if nested:
        # lane adapters-thin (K3, plan output "nested"): the outputs the core answers nested in the RESULT (a cut, a
        # list's items), read by name with the one nested reader (Model.call_function_all); nothing is cut here
        by_key += ", 'nested_names', {%s}" % m_cellstr(nested)
    # (thin6-g2: no 'bool_outputs': a scalar flag is answered as MOJOLEARN_DTYPE_BOOL, the gateway's logical,
    # thin6-core M3)
    if f.get("python_frame"):
        # lane w818: a table given for the column names (Model.frame_given)
        by_key += ", 'frame', {%s}" % m_cellstr([f["python_frame"]["columns"], f["python_frame"]["dtypes"]])
    # lane w632 (a parity defect: read_h5ad's adata, import_model's program, importers.onnx.read's graph): a "state"
    # output is ONE state as the core's [family, handle] words, the one-row form of the rows; it was answered as those
    # two int64 numbers, which no method takes and no one frees. Now Model.function_forms adopts it: the caller's model
    # of the state's own class (a cell of one), as Python's object of that class; once per call, no copy of data
    state_rows = list(f["state_rows_outputs"]) + [o["name"] for o in f["outputs"] if o.get("kind") == "state"
                                                  and o["name"] not in f["state_rows_outputs"]]
    if state_rows:
        # thin3-g2 (thin2-core rows 16-17, plan `state_rows_outputs`): an output of NEW state handles the core answers
        # as (family, handle) rows, answered as models that own them (its families output is no longer in the RESULT)
        by_key += ", 'state_rows', {%s}" % m_cellstr(state_rows)
        one = [o["name"] for o in f["outputs"] if o.get("kind") == "state"]
        if len(f["outputs"]) == 1 and one:
            # audit w632a: a function whose one output is ONE new state answers the model itself (a cell of one was
            # not what a user writes: `d = mojolearn.adapters.h5ad.read_h5ad(path); d.get_('X')`), as Python's does
            by_key += ", 'state_one', {%s}" % m_cellstr(one)
    handles = [o for o in f["outputs"] if "handle_family" in o]
    if handles:
        # lane forms-b round 2 ("handle_family" + "given_param"): a scalar I64 output that is a state handle, answered
        # as a model (the caller's own object when it is the handle the caller gave as that param; 0: [])
        by_key += ", 'handle_names', {%s}, 'handle_families', [%s]" % (
            m_cellstr([o["name"] for o in handles]), ", ".join("%d" % int(o["handle_family"]) for o in handles))
    parts = [a for a in f["arrays"] if a["part_of"]]
    if parts:
        # lane forms-b (parity-large-a W-b, "part_of"): a whole argument given as a record (a struct) is sent as these
        # parts, each its field of the part's name (Model.call_function_all)
        by_key += ", 'part_names', {%s}, 'part_of', {%s}, 'part_ranks', [%s]" % (
            m_cellstr([a["name"] for a in parts]), m_cellstr([a["part_of"] for a in parts]),
            ", ".join("%d" % a["rank_code"] for a in parts))
    writes = [a["name"] for a in arrays if a.get("inplace")]
    if writes:
        # lane w682b: the arrays the core WRITES, lent as FRESH arrays (Model.fresh_arrays: an "overwrite" one zeros of
        # its class and size, nothing copied in; any other one copy), and the copies returned after the outputs
        # (`returned_arrays`); only these functions carry the fields
        by_key += ", 'inplace', {%s}, 'overwrite', {%s}, 'returned', {%s}" % (
            m_cellstr(writes), m_cellstr([a["name"] for a in arrays if a.get("inplace") and a.get("overwrite")]),
            m_cellstr(returned_arrays(f)))
    return ("struct('positional', {%s}, 'array_names', {%s}, 'array_ranks', %s, 'array_lists', logical(%s), "
            "'array_named', logical(%s), 'param_names', {%s}, 'param_types', {%s}, 'output_names', {%s}%s)" % (
                m_cellstr(f["positional"]), m_cellstr([a["name"] for a in arrays]),
                "[%s]" % ", ".join("%d" % a["rank_code"] for a in arrays) if arrays else "zeros(1, 0)",
                "[%s]" % ", ".join("1" if a["list"] else "0" for a in arrays) if arrays else "zeros(1, 0)",
                "[%s]" % ", ".join("1" if a["named"] else "0" for a in arrays) if arrays else "zeros(1, 0)",
                m_cellstr([p["name"] for p in params]), m_cellstr([value_type(p) for p in params]),
                m_cellstr(visible_outputs(f) + returned_arrays(f)), by_key))


def visible_outputs(f):
    """A function's outputs in the order MATLAB returns them: the core's sizes outputs (plan "sizes_outputs": the core
    cuts by them and leaves them out of the RESULT) are never offered."""
    cut = set(f["sizes_outputs"])
    # (round 2: a "state_family" output's families output leaves the answer too: the models carry their class)
    cut |= {o["state_family"] for o in f["outputs"] if o.get("state_family")}
    return [o["name"] for o in f["outputs"] if o["name"] not in cut]


def matlab_qualified(f):
    """The MATLAB call name of an offered function or constant: its package folders (module_path: each part through
    `identifier`) and its file name."""
    return ".".join(["mojolearn"] + list(f["matlab_parts"]) + [f["matlab_name"]])


def qualified_note(x):
    """The help sentence of a function or constant whose MATLAB name is not its core name (module.name: a module
    part or the name renamed by `identifier`), or ""."""
    core = ".".join(p for p in (x["module"], x["name"]) if p)
    return core_note("mojolearn." + core, matlab_qualified(x), core)


#: the names a function file of a filled argument takes itself (function_file): the argument never meets one
FILLED_LOCALS = ("varargout", "varargin", "nargout", "spec", "entry", "tree", "items")


def filled_argument(src):
    """The MATLAB argument of a function's one filled argument (`identifier`, then "_" while it meets a name the file
    takes itself, FILLED_LOCALS); the core still gets it by its name (m_str(src))."""
    arg = identifier(src, "argument")
    while arg in FILLED_LOCALS:
        arg += "_"
    return arg


def function_file(f):
    name = f["matlab_name"]
    # (lane forms-b: a lengths output that cuts another is not returned; lane w682b: a written array is, after them)
    outs = visible_outputs(f) + returned_arrays(f)
    sig = f["signature_positional"]
    lines = ["function varargout = %s(varargin)" % name,
             "%%%s  %s%s" % (name.upper(), doc_line(f["doc"]), qualified_note(f)),
             "%%   [%s] = %s(%s, Name, Value, ...)" % (", ".join(outs), matlab_qualified(f), ", ".join(
                 n for n in sig if n)),
             "%   Arguments that are not text may be given by position, in this order; every one by name."]
    for a in f["public_arrays"]:
        parts = [p["name"] for p in f["arrays"] if p["part_of"] == a["name"]]
        lines.append("%%     %s: an array (%s)%s%s%s.%s" % (
            a["name"], "/".join(a["dtypes"]), ", optional" if a["optional"] else "",
            ", or a cell of them" if a["list"] else "",
            # lane forms-b (parity-large-a W-b): or the record of its parts (Model.call_function_all)
            ", or a struct of its parts (%s)" % ", ".join(parts) if parts else "",
            (" " + doc_line(a["doc"])) if a.get("doc") else ""))  # (lane w846) the array's own text
    for p in f["public_params"]:
        lines.append("%%     %s: %s" % (p["name"], param_doc(None, None, p)))
    lines.append("%   Outputs, in this order: " + ", ".join(outs))
    lines += ["%%     %s: %s" % (o["name"], doc_line(o["doc"])) for o in f["outputs"]
              if o.get("doc") and o["name"] in outs]  # (lane w846) the outputs' own texts
    lines += ["%", "%" + HEAD[1:],
              # (lane adapters-thin Layer 2: its entry of the one data file +internal/ml_function_spec.m, read once)
              "persistent entry;",
              "if isempty(entry), entry = mojolearn.internal.ml_function_spec(%s); end" % m_str(f["path"])]
    # lane adapters-thin (K5, plan "tree_filled": digest(value)): the one public argument of any MATLAB value: a
    # numeric array as itself, any other value as ONE TREE under the structure param, its arrays the items list; the
    # core writes the structure text. thin4-g2 (D3): the value goes to the gateway whole, {ml_digest: {value}} with the
    # items list's name and declared rank, and THE tree packer packs it (private/mojolearn_mex.c ml_tree_node with the
    # leaf kinds) and appends its arrays to that list. (Deleted: Model.digest_tree, the second packer; before it
    # Model.digest_parts / digest_node, the structure encoder.)
    filled = f["tree_filled"]
    if filled and filled[0] and filled[2]:
        src, structure, items = filled
        arg = filled_argument(src)
        lines[0] = "function varargout = %s(%s, varargin)" % (name, arg)
        lines += ["if (isa(%s, 'single') || isa(%s, 'double') || isa(%s, 'int32') || isa(%s, 'int64')) && "
                  "~isscalar(%s) && ~isempty(%s)" % (arg, arg, arg, arg, arg, arg),
                  "    [varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function(%s, entry.spec, %s, %s, "
                  "varargin{:});" % (m_str(f["path"]), m_str(src), arg),
                  "else",
                  "    tree = struct('ml_digest', {{%s}}, 'ml_items', %s, 'ml_rank', entry.spec.array_ranks(strcmp("
                  "entry.spec.array_names, %s)));" % (arg, m_str(items), m_str(items)),
                  "    [varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function(%s, entry.spec, %s, tree, "
                  "varargin{:});" % (m_str(f["path"]), m_str(structure)),
                  "end", "end"]
        return "\n".join(lines) + "\n"
    for p in f["public_params"]:
        if plan.own_language(p, LANG):
            lines += ["if ~any(cellfun(@(a) (ischar(a) || isstring(a)) && isequal(char(a), %s), varargin))" % m_str(p["name"]),
                      "    varargin = [varargin, {%s, %s}];" % (m_str(p["name"]), m_str(plan.own_language(p, LANG))), "end"]
    lines += ["[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function(%s, entry.spec, varargin{:});" % m_str(
                  f["path"]),
              "end"]
    return "\n".join(lines) + "\n"


def frozen_file(module, fs, law=None):
    """`law`: lane w805, plan.frozen_laws' record of the module: `d.law`, what make_distribution reads of the struct given
    to it (+internal/ml_object.m).

    lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4; plan.frozen_modules): scipy.stats' frozen distribution as a
    MATLAB struct of function handles: `d = mojolearn.stats.norm.frozen(loc, scale); d.cdf(x)`. The arguments are kept
    as given (by position, then Name, Value pairs) in `d.args`, and each handle calls the function of that name with
    x then them: exactly the call `mojolearn.stats.norm.cdf(x, loc, scale)`, so the same answer, bit for bit. Audit
    w656a: SciPy's frozen object refuses a wrong argument name or count at construction (rv_frozen.__init__ runs
    dist._parse_args), so the arguments are split once (+internal/ml_held.m, as every function file splits them) and
    refused, in Python's words, when more are positional than the held positional ones or a name is not one the
    object holds (the schema's "holds", a generated list). No value is judged (each is the function form's). Lane
    w705b: a handle takes its function's own arguments: its arrays in front of the held ones (none: `d.mean()`), or its
    optional ones as Name, Value pairs after them (`d.rvs('size', 3)`)."""
    first = fs[0]
    holds = plan.frozen_modules(fs)[module][0]
    held = [n for n in first["signature_positional"] if n in holds]
    where = "%s.frozen()" % ".".join(["mojolearn"] + list(first["matlab_parts"]))
    lines = ["function d = frozen(varargin)",
             "%%FROZEN  The frozen form of mojolearn.%s (scipy.stats' frozen distribution): it keeps the arguments "
             "and each of its functions (%s) calls the function of that name with them (the same call, so the same "
             "answer, bit for bit)." % (module, ", ".join(f["matlab_name"] for f in fs)),
             "%%   d = %s.frozen(%s, Name, Value, ...)" % (".".join(["mojolearn"] + list(first["matlab_parts"])),
                                                         ", ".join(held)),
             "%%   d.%s(%s) is %s(%s, %s, Name, Value, ...); d.args holds the arguments." % (
                 first["matlab_name"], first["signature"][0]["name"], matlab_qualified(first),
                 first["signature"][0]["name"], ", ".join(held)),
             "%", "%" + HEAD[1:],
             "held = mojolearn.internal.ml_held('%s', %d, {%s}, varargin);" % (
                 where, len(held), ", ".join("'%s'" % n for n in holds)),
             "d = struct('args', {held});"]
    for f in fs:
        leading, trailing = plan.frozen_own(f)
        own = [identifier(s["name"], "argument") for s in leading]
        late = ["varargin"] if trailing else []
        lines.append("d.%s = @(%s) %s(%s);" % (f["matlab_name"], ", ".join(own + late), matlab_qualified(f), ", ".join(
            own + ["held{:}"] + ["%s{:}" % x for x in late])))
    if law:
        lines.append("d.law = struct('name', %s, 'names', {{%s}}, 'targets', {{%s}});" % (
            m_str(law["name"]), ", ".join(m_str(n) for n, _ in law["names"]), ", ".join(m_str(t) for _, t in law["names"])))
    lines.append("end")
    return "\n".join(lines) + "\n"


def object_names(functions):
    """lane w779: [(object, its MATLAB name)] of the objects MATLAB writes (plan.objects): the core's name, with "_" after
    it where a function file of its folder has the same letters (PPoly beside ppoly: macOS and Windows hold one of them). A
    row with its fit's own name (make_interp_spline) is written in the place of that function's file. A class's method
    body has no file (plan.method_bodies), so it takes no name: PPoly is PPoly beside no ppoly.m."""
    out = []
    bodies = plan.method_bodies(functions)
    for o in plan.objects(functions):
        if o["same_name"]:
            out.append((o, o["fit"]["matlab_name"]))
            continue
        taken = {f["matlab_name"].lower() for f in functions if f["module"] == o["module"] and f["path"] not in bodies}
        # (stats.Uniform beside the package folder +uniform of stats.uniform: a folder is a name of its folder too)
        below = o["module"] + "."
        taken |= {f["module"][len(below):].split(".")[0].lower() for f in functions if f["module"].startswith(below)}
        name = identifier(o["name"], "function")
        while name.lower() in taken:
            name += "_"
        out.append((o, name))
    return out


def object_method(m):
    """An object's method's field: `call` for the call itself (a struct is not callable)."""
    return "call" if m["name"] == "__call__" else identifier(m["name"], "method")


def object_file(o, name):
    """One object's constructor file: `s = mojolearn.interpolate.CubicSpline(x, y, 'bc_type', 'natural')`, a struct of what
    it holds and of its methods as function handles: `s.call(t)`, `s.derivative()`, `s.c` (+internal/ml_object.m)."""
    f = o["kind"]["methods"][0]["function"]
    where = ".".join(["mojolearn"] + list(f["matlab_parts"]) + [name])
    lines = ["function o = %s(varargin)" % name,
             "%%%s  %s%s" % (name.upper(), doc_line(o["doc"]), core_note("mojolearn.%s.%s" % (o["module"], o["name"]), where,
                                                                        "%s.%s" % (o["module"], o["name"]))),
             "%%   s = %s(%s, Name, Value, ...)" % (where, ", ".join(s["name"] for s in o["signature"])),
             "%   Arguments that are not text may be given by position, in this order; every one by name."]
    for m in o["kind"]["methods"]:
        lines.append("%%   s.%s(%s)%s" % (object_method(m), ", ".join(a["name"] for a in m["own"]),
                                         " is another %s" % m["answers"] if m["answers"] else ""))
    return "\n".join(lines + ["%", "%" + HEAD[1:], "o = mojolearn.internal.ml_object(%s, varargin);" % m_str(
        "%s.%s" % (o["module"], o["name"])), "end"]) + "\n"


def object_data_file(rows):
    """+internal/ml_object_data.m: the row of each object (+internal/ml_object.m reads it)."""
    cells = m_cellstr

    def rules(items):
        return "{%s}" % "; ".join("%s, %s, %s, %s" % (
            m_str(r["param"]), m_str(r["value"]) if isinstance(r["value"], str) else
            ("true" if r["value"] else "false") if isinstance(r["value"], bool) else "int64(%d)" % r["value"],
            m_str(r["when"][0] if r["when"] else ""), m_str(r["when"][1] if r["when"] else "")) for r in items) \
            if items else "cell(0, 4)"
    lines = ["function row = ml_object_data(name)",
             "%ML_OBJECT_DATA  The objects that hold a fit (ml_object.m): what each takes, holds and calls.", HEAD, "",
             "switch name"]
    for o, _ in rows:
        path = "%s.%s" % (o["module"], o["name"])
        methods = []
        for m in o["kind"]["methods"] if o["makes"] == o["name"] else ():
            methods.append("struct('name', %s, 'path', %s, 'own', {%s}, 'targets', {%s}, 'required', {%s}, 'falls', {%s}, "
                           "'held', {%s}, 'answers', %s, 'sets', {%s}, 'varargs', %s, 'keeps', {%s}, 'numbers', {%s}, "
                           "'replaces', {%s}, 'drops', {%s})" % (
                               m_str(object_method(m)), m_str(m["function"]["path"]), cells([a["name"] for a in m["own"]]),
                               cells([a["argument"] for a in m["own"]]),
                               cells([a["name"] for a in m["own"] if a["required"]]),
                               cells([a["name"] for a in m["own"] if a["held"]]), cells(m["held"]),
                               m_str("%s.%s" % (o["module"], m["answers"]) if m["answers"] else ""), rules(m["sets"]),
                               "true" if m.get("varargs") else "false", cells([k for k, _ in m["keeps"]]),
                               cells([k for k, value in m["keeps"] if value]),
                               cells([a["argument"] for a in m["own"] if a["replaces"]]), cells(m["drops"])))
        lines += ["    case %s" % m_str(path),
                  "        row = struct('makes', %s, 'takes', {%s}, 'fit', %s, 'fit_takes', {%s}, 'keeps', {%s}, "
                  "'numbers', {%s}, 'holds', {%s}, 'defaults', {%s}, 'takes_frozen', %s);" % (
                      m_str("%s.%s" % (o["module"], o["makes"])), cells([s["name"] for s in o["signature"]]),
                      m_str(o["fit"]["path"] if o["fit"] else ""), cells(o["fit_takes"]), cells([k for k, _ in o["keeps"]]),
                      cells([k for k, value in o["keeps"] if value]), cells(o["holds"]), rules(o["defaults"]),
                      m_str((o.get("takes_frozen") or {}).get("text", ""))),
                  # (lane w813: the held array the object is where arrays are read; the schema's "stands_for")
                  "        row.given = %s;" % m_str(plan.object_stands_for(o) or ""),
                  "        row.methods = {%s};" % (", ...\n                       ".join(methods))]
    return "\n".join(lines + ["    otherwise", "        error('mojolearn:RuntimeError', 'no object %s', name);", "end",
                              "end"]) + "\n"


def constant_file(c):
    return "\n".join(["function v = %s()" % c["matlab_name"],
                      "%%%s  %s%s" % (c["matlab_name"].upper(), doc_line(c["doc"]), qualified_note(c)),
                      HEAD,
                      "v = %s;" % c["matlab_value"],
                      "end"]) + "\n"


# ---- the conformance cases: lane adapters-thin (Layer 3) deleted tests/conformance_generated.m,
# tests/function_conformance_generated.m and their emitters (m_shaped, stated_m, m_float, pairs_m, construct_m,
# fixture_m, conformance_m, case_value_m, _exact_double, case_array_m, case_skip_reason, function_conformance_m,
# FIT_FORMS, CASE_DTYPES, WHOLE_SKIPS): tests/run_tests.m reads src/capi/tests/conformance.cases, its skip rules in its
# own table.


# ---- render


def verify_files(verify, folders):
    """ABI 12 (lane CORE-VERIFY): +mojolearn/verify.m and +mojolearn/verify_coverage.m, from the manifest's "verify"
    tables (the plans' `verify`): one call each (+mojolearn/Model.m `verify_fields`: the MEX's 'verify' command, the
    RESULT's fields), a MATLAB table of the manifest's columns, the outcome and kind codes as the manifest's words.
    Nothing is compared or hashed here. {} for a manifest without the tables."""
    if not verify:
        return {}
    for name in ("verify", "verify_coverage"):
        place(folders, [], name, "the core verify (manifest \"verify\")")

    def words(table):
        ordered = sorted(table.items(), key=lambda kv: kv[1])
        if [code for _, code in ordered] != list(range(len(ordered))):
            raise Refused("the manifest's verify words are not codes 0 .. n - 1: %s" % table)
        return "{%s}" % ", ".join("'%s'" % w for w, _ in ordered)

    def body(func, fields, coverage, flags_lines, doc):
        columns = "; ".join("'%s', '%s'" % (n, k) for n, k in fields)
        return "\n".join(
            ["function t = %s(varargin)" % func] + doc + ["%", HEAD] + flags_lines +
            ["[names, values] = mojolearn.Model.verify_fields(%s, flags, lane);" % ("true" if coverage else "false"),
             "columns = {%s};" % columns,
             "outcomes = %s;" % words(verify["outcomes"]),
             "kinds = %s;" % words(verify["kinds"]),
             "t = table();",
             "for k = 1:size(columns, 1)",
             "    name = columns{k, 1};",
             "    v = values{strcmp(names, name)};",
             "    if strcmp(name, 'outcome')",
             "        v = outcomes(double(v(:)) + 1);",
             "    elseif strcmp(name, 'kind')",
             "        v = kinds(double(v(:)) + 1);",
             "    elseif strcmp(columns{k, 2}, 'int64')",
             "        v = %s;" % ("logical(double(v(:)))" if coverage else "double(v(:))"),
             "    end",
             "    t.(name) = v(:);",
             "end",
             "end"]) + "\n"

    tamper = verify["tamper"]
    return {
        PKG + "verify.m": body(
            "verify", verify["report"], False,
            ["p = inputParser;", "addParameter(p, 'tamper', false);",
             "addParameter(p, '%s', '');" % verify["test"], "parse(p, varargin{:});",
             "flags = 0;", "if p.Results.tamper", "    flags = %d;" % tamper, "end",
             "lane = %d;" % verify["all"], "if ~isempty(p.Results.%s)" % verify["test"],
             "    lane = mojolearn.Model.verify_lane(p.Results.%s);" % verify["test"], "end"],
            ["%VERIFY  Verify this library's bits: every estimator and function lane of the core's verify runs on its",
             "%   small fixture, and the core compares its digest with the one reference recorded for the lane (the same",
             "%   on every device in identical mode). Only 'matched' is a pass: an 'owed' lane has no recorded",
             "%   reference yet, so it is not verified.",
             "%   t = mojolearn.verify()                one table row per lane: lane, kind, outcome ('matched',",
             "%                                            'differs', 'owed', 'refused', 'not_on_column', 'unstable'), digest,",
             "%                                            expected, text",
             "%   t = mojolearn.verify('tamper', true)    each lane's first input word one unit in its last place away",
             "%%   t = mojolearn.verify('%s', name)        one lane only (an estimator's class name or a function's path)"
             % verify["test"]]),
        PKG + "verify_coverage.m": body(
            "verify_coverage", verify["coverage"], True, ["flags = 0;", "lane = %d;" % verify["all"]],
            ["%VERIFY_COVERAGE  Which estimators and functions the verify covers.",
             "%   t = mojolearn.verify_coverage()   one table row per estimator and function: name, kind, whether it has",
             "%                                     a verify lane, a fixture, a digest and a recorded reference, and",
             "%                                     why it has no lane"])}


def offer_all(plans):
    """(estimators, functions, constants, folders, left) MATLAB offers: the one offer pass render and identifiers
    both read."""
    taken = {"model": "the runtime's Model", INTERNAL_NAME: "the runtime's +%s" % INTERNAL_NAME}
    estimators, left = matlab_offered(plans["estimators"], taken)
    folders = {PKG: {k: v for k, v in taken.items()}}
    register_modules(plans, folders)
    functions, fleft = matlab_functions(plans["functions"], folders)
    constants, cleft = matlab_constants(plans["constants"], folders)
    return estimators, functions, constants, folders, left + fleft + cleft


def identifiers(plans):
    """THE NAMES MATLAB EMITS (tools/ops/check_adapter_names.py; lane adapter-names): (scope, kind, core name, emitted)
    for every identifier render writes from a manifest name, by the same offer rules and the same `identifier`. One
    file per name: a "file:<folder>" scope (compared case-insensitively: macOS and Windows file systems) holds the
    classes, schema functions, function and constant files and package folders of one folder; "class:<C>" a class's
    methods, properties and static constructors; "fn:<path>" a function file's argument and its own locals;
    "struct:<s>" the fields of a generated struct."""
    estimators, functions, constants, _, _ = offer_all(plans)
    pkg, internal = "file:" + PKG, "file:" + INTERNAL
    yield (pkg, "file", "local:Model", "Model")
    yield (pkg, "module", "local:" + INTERNAL_NAME, INTERNAL_NAME)
    yield (internal, "file", "local:ml_generated", "ml_generated")
    # (lane adapters-thin Layer 2: the two data files; each estimator's schema is a local function of ml_schema_data)
    yield (internal, "file", "local:ml_schema_data", "ml_schema_data")
    yield (internal, "file", "local:ml_function_spec", "ml_function_spec")
    # (wave 27: the hand-written warning raiser, a package function the MEX's mexCallMATLAB reaches under Octave)
    yield (internal, "file", "local:ml_warn", "ml_warn")
    # (the hand-written key memory: each dotted path or shared table decoded by the core once per session)
    yield (internal, "file", "local:ml_keys", "ml_keys")
    # (the hand-written check of what a frozen distribution is given)
    yield (internal, "file", "local:ml_held", "ml_held")
    yield ("file:" + INTERNAL + "ml_schema_data.m", "file", "local:ml_schema_base", "ml_schema_base")
    for e in estimators:
        yield (pkg, "estimator", e["name"], e["name"])
        yield ("file:" + INTERNAL + "ml_schema_data.m", "file", e["name"], schema_name(e["name"]))
        cls = "class:" + e["name"]
        session = session_members(e, functions, estimators)  # (lane w885)
        for mname, m in e["matlab_methods"]:
            if not m["calls_functions"]:
                yield (cls, "method", m["name"], mname)
        for mname, path in session["properties"] if session else ():
            yield (cls, "attribute", "functions:" + path, mname)
        for a in e["matlab_attributes"]:
            yield (cls, "attribute", "attribute:" + a["name"], a["matlab_name"])
        for mctor, c in e["matlab_ctors"]:
            yield (cls, "method", c["name"], mctor)
            yield (internal, "file", c["name"], schema_name("%s__%s" % (e["name"], c["constructs"][1])))
    bodies = plan.method_bodies(functions)  # (no file of their own: their entries of ml_function_spec alone)
    for kind, items, key in (("function", functions, "path"), ("constant", constants, "full")):
        for x in items:
            if kind == "function" and x["path"] in bodies:
                continue
            parts = x["matlab_parts"]
            core = [p for p in (x["module"] or "").split(".") if p]
            for k, p in enumerate(parts):
                yield ("file:" + function_dir(parts[:k]), "module", "module:" + ".".join(core[:k + 1]), p)
            yield ("file:" + x["matlab_dir"], kind, x[key], x["matlab_name"])
    for f in functions:
        filled = f["tree_filled"]
        if filled and filled[0] and filled[2]:
            scope = "fn:" + f["path"]
            yield (scope, "param", filled[0], filled_argument(filled[0]))
            for local in FILLED_LOCALS:
                yield (scope, "local", "local:" + local, local)
    # lane w656 (T9): each frozen distribution's file (`frozen_file`) in its module's folder
    for module, (_holds, fs) in plan.frozen_modules(functions).items():
        yield ("file:" + fs[0]["matlab_dir"], "function", module + ".frozen", "frozen")
    # lane w779: each object's file (`object_file`), and the two files of +internal
    yield (internal, "file", "local:ml_object", "ml_object")
    yield (internal, "file", "local:ml_object_data", "ml_object_data")
    for o, name in object_names(functions):
        if o["same_name"]:
            continue  # (the function's own name, above)
        yield ("file:" + o["kind"]["methods"][0]["function"]["matlab_dir"], "function",
               "%s.%s" % (o["module"], o["name"]), name)
    if plans["verify"]:
        for name in ("verify", "verify_coverage"):
            yield (pkg, "function", "verify:" + name, name)
    for table in ("inputs", "outputs", "roles", "estimator_list_words"):
        for k, v in (plans["words"][table] or {}).items():
            if field_ok(k) and isinstance(v, int):
                yield ("struct:c.%s" % table, "case_field", k, k)


def _m_value(kind, value):
    """The MATLAB literal of a case's value (a state handle argument: the model `state`)."""
    if kind == "estimator":
        return "state"
    if kind == "int":
        return "int64(%d)" % int(value)
    if kind == "float":
        return repr(float(value))
    if kind == "bool":
        return "true" if value else "false"
    return m_str(value)


def forms_typed_file(plans, estimators, functions):
    """THE TYPED ENTRIES OF THE FORMS TEST (tests/run_stub_forms_typed.m, read by run_stub_forms.m): one generated
    function and one generated class per distinct signature shape (plan.forms_cases, filtered by this language's offer),
    each a test called with plain values over the stub library, its record (stub.last) checked. Every argument by name
    ("every one by name": the function files' rule). MATLAB holds no rank-1 array: a vector's record is checked by its
    sum only."""
    by_path = {f["path"]: f for f in functions}
    offered = {e["name"] for e in estimators}
    cases = plan.forms_cases(plans, lambda c: c["path"] in by_path, lambda c: c["name"] in offered, language=LANG)
    tests, bodies = [], []

    def expect_m(expect, vectors=()):
        rows = []
        for h, parts in expect:
            if h in vectors:
                parts = [p for p in parts if not p.startswith(("rank=", "shape="))]
            rows.append("{%s, {%s}}" % (m_str(h), ", ".join(m_str(p) for p in parts)))
        return "{%s}" % ", ".join(rows)

    for k, c in enumerate(cases["functions"]):
        f = by_path[c["path"]]
        # THE LEADING ARGUMENTS BY POSITION, as a MATLAB user writes them (Model.m call_function: the leading
        # arguments that are not text fill the spec's 'positional' names in order), the rest name-value pairs: a
        # positional name the generated spec maps wrongly then sends the data under another name, which the record
        # shows (by name only, the spec's positional list was never read by this test). The prefix stops at the first
        # name the case does not give and at the first text value (a text would read as a name).
        given_arrays = {n: (rank, c["offsets"][n]) for n, _form, rank in c["arrays"]}
        given_values = {n: (kind, v) for n, kind, v, _req in c["values"]}
        args, by_position = [], set()
        for n in f.get("signature_positional") or []:
            if n in given_arrays:
                args.append("typed_array(%d, %d)" % given_arrays[n])
            elif n in given_values and given_values[n][0] != "str":
                args.append(_m_value(*given_values[n]))
            else:
                break
            by_position.add(n)
        for n, _form, rank in c["arrays"]:
            if n not in by_position:
                args += [m_str(n), "typed_array(%d, %d)" % (rank, c["offsets"][n])]
        for n, kind, v, _req in c["values"]:
            if n not in by_position:
                args += [m_str(n), _m_value(kind, v)]
        name = "t_typed_function_%d" % (k + 1)
        tests.append("@" + name)
        vectors = {"array " + n for n, _form, rank in c["arrays"] if rank == 1}
        state = any(kind == "estimator" for _n, kind, _v, _r in c["values"])
        bodies += ["function %s()" % name, "%% %s" % c["path"]]
        if state:
            bodies.append("state = mojolearn.%s();" % plan.FORMS_STATE_CLASS)
        bodies += ["%s(%s);" % (matlab_qualified(f), ", ".join(args)),
                   "typed_check(last_record(), %s);" % expect_m(c["expect"], vectors), "end", ""]
    for k, c in enumerate([c for c in cases["functions"] if c["session"]]):
        # lane w885: the same function called in a session, s.<path>('name', value, ..), a tensor for each array
        args = []
        for n, _form, _rank in c["arrays"]:
            args += [m_str(n), "x"]
        for n, kind, v, _req in c["values"]:
            args += [m_str(n), _m_value(kind, v)]
        name = "t_typed_session_%d" % (k + 1)
        tests.append("@" + name)
        bodies += ["function %s()" % name, "%% %s in a session" % c["path"], "s = mojolearn.Session();",
                   "x = s.tensor([1; 2]);" if any(a == "x" for a in args) else "",
                   "s.%s(%s);" % (c["path"], ", ".join(args)),
                   "typed_check(last_record(), %s);" % expect_m(c["session"]), "end", ""]
    session_script_m(cases["session_calls"], expect_m, tests, bodies)
    for k, c in enumerate(cases["estimators"]):
        args = []
        for n, kind, v, _req in c["values"]:
            args += [m_str(n), _m_value(kind, v)]
        name = "t_typed_construction_%d" % (k + 1)
        tests.append("@" + name)
        bodies += ["function %s()" % name, "%% %s" % c["name"],
                   "m = mojolearn.%s(%s); %%#ok<NASGU>" % (c["name"], ", ".join(args)),
                   "typed_check(last_record(), %s);" % expect_m(c["expect"]), "end", ""]
    for k, e in enumerate([x for x in estimators if matlab_varargs(x) is not None]):
        # lane w664 (the manifest's class-level "varargs", Model.m's constructor): the leading model arguments make the
        # SAME C call as the list given by name (one estimator list of the same two handles): the records are equal
        vp = matlab_varargs(e)
        name = "t_typed_varargs_%d" % (k + 1)
        tests.append("@" + name)
        bodies += ["function %s()" % name, "%% %s" % e["name"],
                   "a = mojolearn.%s(); b = mojolearn.%s();" % (plan.FORMS_STATE_CLASS, plan.FORMS_STATE_CLASS),
                   "m1 = mojolearn.%s(%s, {a, b}); %%#ok<NASGU>" % (e["name"], m_str(vp["name"])),
                   "listed = last_record();",
                   "m2 = mojolearn.%s(a, b); %%#ok<NASGU>" % e["name"],
                   "assert(~isempty(strfind(listed, 'kind=ESTIMATOR_LIST')) && isequal(last_record(), listed), "
                   "'%s varargs: the records differ');" % e["name"], "end", ""]
    head = ["function tests = run_stub_forms_typed()",
            "%RUN_STUB_FORMS_TYPED  The typed entries of the forms test (tools/ops/adapter_forms.sh, run by run_stub_forms):",
            "%   ONE generated function and ONE generated class per distinct signature shape of the schema",
            "%   (tools/ops/adapter_templates/plan.py forms_cases), each called with plain values over the stub library, which",
            "%   answers these functions by their real paths and computes nothing; its record of the call (stub.last) shows",
            "%   the name, the arrays in order with their sums, and each value's kind and value.",
            "%",
            "% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.",
            "tests = {%s};" % ", ".join(tests), "end", "",
            "function rec = last_record()",
            "spec = struct('positional', {{}}, 'array_names', {{}}, 'array_named', false(1, 0), 'array_lists', false(1, 0), ...",
            "              'array_ranks', zeros(1, 0), 'output_names', {{}});",
            "[names, outs] = mojolearn.Model.call_function_all('stub.last', spec);",
            "rec = outs{strcmp(names, 'call')};", "end", "",
            "% (expected_calls.json array_data: array k is sent [1, 2, 3] + 10 k or [[1, 2], [3, 4]] + 10 k)",
            "function a = typed_array(rank, offset)", "if rank == 2", "    a = [1 2; 3 4] + offset;", "else",
            "    a = [1; 2; 3] + offset;", "end", "end", "",
            "% every expected line by its head (the arrays by name: their order is no meaning, expected_calls.json)",
            "function typed_check(rec, expect)", "lines = strsplit(rec, sprintf('\\n'));",
            "for k = 1:numel(expect)", "    head = expect{k}{1};", "    at = 0;", "    for j = 1:numel(lines)",
            "        if strcmp(lines{j}, head) || strncmp(lines{j}, [head ' '], numel(head) + 1)", "            at = j;",
            "            break;", "        end", "    end", "    if at == 0",
            "        error('stub_forms:fail', 'no line \"%s\" in the record: %s', head, rec);", "    end",
            "    parts = expect{k}{2};", "    for p = 1:numel(parts)", "        if isempty(strfind(lines{at}, parts{p}))",
            "            error('stub_forms:fail', '\"%s\" lacks \"%s\"', lines{at}, parts{p});", "        end", "    end",
            "end", "end", ""]
    return "\n".join(head + bodies)


def session_script_m(script, expect_m, tests, bodies):
    """lane w897: the session's script (expected_calls.json "session_calls") as this language writes it."""
    if script is None:
        return
    ids, cls = script["ids"], script["class"]

    def checked(expect, vectors=()):
        return "typed_check(last_record(), %s);" % expect_m(expect, vectors)

    def want(call, tensor):
        return ["t = %s;" % call, "assert(isequal(int64(t.Id), int64(%d)), '%s');" % (tensor, call.replace("'", ""))]

    def test(name, lines):
        tests.append("@" + name)
        bodies.extend(["function %s()" % name, "s = mojolearn.Session();", "x = s.tensor([1; 2]);"] + lines + ["end", ""])

    given = []
    for v in script["values"]:
        given += [m_str(v["name"]), _m_value(v["kind"], v["value"])]
    lines = ["est = s.%s(%s);" % (cls, ", ".join(given)), checked(script["made"])]
    lines += ["assert(isempty(strfind(last_record(), 't%s,')), '%s is not given, and was sent');" % (n, n)
              for n in script["absent"]]
    lines += ["r = est.fit(x);", "assert(isa(r, 'mojolearn.SessionEstimator'), 'fit answers the estimator');",
              checked(script["fit"])]
    lines += want("est.transform(x)", ids["transform"]) + [checked(script["transform"])]
    lines += want("est.fit_transform(x)", ids["fit_transform"]) + [checked(script["fit_transform"])]
    lines += want("est.%s" % script["attribute"], ids["attribute"]) + [checked(script["read"])]
    lines += ["words = '';", "try", "    est.%s(x);" % script["refused"]["member"], "catch err", "    words = err.message;",
              "end", "assert(~isempty(strfind(words, %s)), 'a member it has not');" % m_str(script["refused"]["words"]),
              "% PLANTED: a call that lost its keywords does not pass the check above", "s.%s();" % cls,
              "record = last_record();", "caught = false;", "try",
              "    typed_check(record, %s);" % expect_m(script["made"]), "catch", "    caught = true;", "end",
              "assert(caught, 'the planted lost keyword is not caught');"]
    test("t_typed_session_estimator", lines)
    one, several = script["array"], script["several"]
    if one is not None:
        # (a MATLAB vector's extents are the language's own: its line is checked by its sum)
        test("t_typed_session_array", [
            "s.%s(%s, [%s]);" % (one["path"], m_str(one["name"]), "; ".join(repr(float(v)) for v in one["data"])),
            checked(one["expect"], {"array"})])
    if several is not None:
        names = several["leading"] + several["more"]
        test("t_typed_session_several", ["[%s] = s.%s(x, 0);" % (", ".join("a%d" % k for k in range(len(names))),
                                                                several["path"])] + [
            "assert(isequal(int64(a%d.Id), int64(%d)), '%s');" % (k, ids[n], n) for k, n in enumerate(names)])


M_CLASS = {"F32": "single", "F64": "double", "I32": "int32", "I64": "int64"}


def _m_array(dtype, shape, data):
    """A case array as MATLAB holds it: a column for a vector, a rows x cols matrix (the row-major data laid out by
    MATLAB's column-major reshape and a transpose: values unchanged), in the dtype's class."""
    items = "%s([%s])" % (M_CLASS[dtype], " ".join(str(int(v)) if dtype in ("I32", "I64") else repr(float(v))
                                                   for v in data))
    if len(shape) == 1:
        return "reshape(%s, [], 1)" % items
    if len(shape) >= 3:
        # (lane w620c) a rank-3 X, rows x steps x features: the row-major data reshaped features x steps x rows
        # (MATLAB fills by its first index) and its axes reversed, so X(i, j, k) is the case's element (i, j, k);
        # (lane w651) any rank above 2 the same way: the reversed extents filled, the axes reversed
        n = len(shape)
        return _m_stated("permute(reshape(%s, %s), [%s])" % (items, ", ".join("%d" % s for s in reversed(shape)),
                                                             " ".join(str(k) for k in range(n, 0, -1))), shape)
    return "reshape(%s, %d, %d).'" % (items, shape[1], shape[0])


def _m_stated(expr, shape):
    """(audit w651a) A MATLAB array expression of rank >= 3 given in its stated shape: MATLAB drops trailing extents of
    1 at any rank (a (2, 3, 1) array is held 2 x 3), so such an array would reach the adapter of a lower rank; it goes
    as mojolearn.Model.shaped(array, [extents]) (Model.m `shaped`: the logical extents stated, the data in MATLAB's
    order, which reshape(data, extents) is), read by the MEX's array reader (ml_farray_of's mojolearn_shaped). An
    array whose last extent is not 1 keeps its own form (its rank is MATLAB's own)."""
    if len(shape) < 3 or shape[-1] != 1:
        return expr
    return "mojolearn.Model.shaped(%s, [%s])" % (expr, " ".join("%d" % s for s in shape))


def _xl_states_m(plans, estimators, by_path, digest_line):
    """(lane w651) The state cases of the cross-language test (cross_language.state_cases) in the MATLAB runner, as a
    MATLAB user writes them: `d = mojolearn.SingleCellData(); d.set_('slot', 'X', 'key', '', 'data', X)`, the
    generated write_h5ad / `back = mojolearn.adapters.h5ad.read_h5ad('path', p)` (the container it returns), get_'s
    outputs in order and its data; `p = mojolearn.import_model('source', ...)`, `p.run('arrays', X)` and the first item
    of its per-output list. The names are the ones this template offers (matlab_methods, matlab_qualified); the h5ad
    file goes in a directory the runner makes (tempname, mkdir) and removes (rmdir)."""
    states = cross_language.state_cases(plans)
    offered = {e["name"]: e for e in estimators}
    out = []

    def fail(case, part):
        return "        fprintf('XLANG\\t%%s\\t%%s\\tREFUSED\\t%%s\\n', %s, %s, regexprep(err.message, '\\s+', ' '));" % (
            m_str(case), m_str(part))

    for c in states:
        out.append("    %% %s" % c["case"])
        if c["form"] == "h5ad":
            e = offered.get("SingleCellData")
            names = {m["name"]: mname for mname, m in (e or {}).get("matlab_methods") or []}
            if e is None or "set" not in names or "get" not in names or any(p not in by_path for p in (
                    "adapters.h5ad.write_h5ad", "adapters.h5ad.read_h5ad", "adapters.single_cell.run")):
                cross_language.GAPS.append((c["case"], "the MATLAB adapter offers no SingleCellData set / get, "
                                                       "write_h5ad, read_h5ad or adapters.single_cell.run"))
                continue
            parts = c["elements"]
            out += ["    ran = ran + 1;", "    back = [];", "    dir = tempname();", "    try",
                    "        mkdir(dir);", "        d = mojolearn.SingleCellData();"]
            for slot, key, dtype, rows, cols, data, _part in parts:
                # (lane w669) the text element is MATLAB's own cell array of char (the gateway packs it once as a TEXT
                # array)
                given = ("{%s}" % ", ".join(m_str(v) for v in data) if dtype == cross_language.TEXT_DTYPE
                         else _m_array(dtype, (rows, cols), data))
                out.append("        d.%s('slot', %s, 'key', %s, 'data', %s);" % (
                    names["set"], m_str(slot), m_str(key), given))
            # (lane w657a) one workflow step run by the core on the container (its outputs written into it)
            out += ["        %s('function', %s, 'arguments', %s, 'container', d);" % (
                        matlab_qualified(by_path["adapters.single_cell.run"]), m_str(c["step"]["function"]),
                        m_str(c["step"]["arguments"])),
                    "        path = fullfile(dir, %s);" % m_str(c["file"]),
                    "        %s('filepath', path, 'adata', d);" % matlab_qualified(by_path["adapters.h5ad.write_h5ad"]),
                    "        back = %s('path', path);" % matlab_qualified(by_path["adapters.h5ad.read_h5ad"]),
                    "    catch err"]
            out += [fail(c["case"], p[6]) for p in parts]
            out += ["    end", "    if exist(dir, 'dir')", "        rmdir(dir, 's');", "    end",
                    "    if ~isempty(back)"]
            for slot, key, dtype, _rows, _cols, _data, part in parts:
                # (get_ answers its outputs in order: data is output get_position + 1)
                out += ["        part = %s;" % m_str(part), "        try",
                        "            outs = cell(1, %d);" % (c["get_position"] + 1),
                        "            [outs{:}] = back.%s('slot', %s, 'key', %s);" % (names["get"], m_str(slot),
                                                                                   m_str(key))]
                if dtype == cross_language.TEXT_DTYPE:
                    # (lane w669) the text element's answer: MATLAB's cell array of char, handed to digest as that
                    # list (the core's text digest, the same in every language); its dtype word TEXT, rows x cols its
                    # count x 1
                    out += ["            A = outs{%d};" % (c["get_position"] + 1),
                            "            t = mojolearn.Model.call_function('digest', dspec, 'value', A);",
                            "            if isa(t, 'uint8')", "                t = char(t(t ~= 0));", "            end",
                            "            fprintf('XLANG\\t%%s\\t%%s\\t%%s\\tTEXT\\t%%dx1\\n', %s, part, "
                            "reshape(char(t), 1, []), numel(A));" % m_str(c["case"])]
                    out += ["        catch err", "    " + fail(c["case"], part), "        end"]
                    continue
                out += ["    " + line for line in digest_line(c["case"], "outs{%d}" % (c["get_position"] + 1))]
                out += ["        catch err", "    " + fail(c["case"], part), "        end"]
            out += ["    end"]
        else:
            e = offered.get("ImportedProgram")
            names = {m["name"]: mname for mname, m in (e or {}).get("matlab_methods") or []}
            if e is None or "run" not in names or "import_model" not in by_path:
                cross_language.GAPS.append((c["case"], "the MATLAB adapter offers no import_model or ImportedProgram run"))
                continue
            out += ["    ran = ran + 1;", "    part = %s;" % m_str(c["output"]), "    try",
                    "        p = %s('source', %s);" % (matlab_qualified(by_path["import_model"]), m_str(c["source"]))]
            # (lane w705b: every input of the model, in input order: one array, or a cell of them; every element
            # `fill`: MATLAB's column-major array of the stated extents holds the bytes the core reads row-major)
            for j, (_key, dtype, shape, data) in enumerate(c["inputs"]):
                out.append("        X%d = %s;" % (j + 1, _m_stated("single(%r) * ones(%s, 'single')" % (
                    float(c["fill"]), ", ".join(str(s) for s in shape)), tuple(shape)) if data is None
                    else _m_array(dtype, shape, data)))
            xs = ", ".join("X%d" % (j + 1) for j in range(len(c["inputs"])))
            out += ["        Y = p.%s('arrays', %s);" % (names["run"], xs if len(c["inputs"]) == 1 else "{%s}" % xs),
                    "        if iscell(Y)", "            Y = Y{%d};" % (c["index"] + 1), "        end"]
            out += digest_line(c["case"], "Y")
            out += ["    catch err", fail(c["case"], c["output"]), "    end"]
    return out


def cross_language_m(plans, estimators, functions):
    """THE MATLAB CASE RUNNER of the one-time cross-language identity test (matlab/cross_language/cross_language.m, a
    script; adapter_templates/cross_language.py: the cases and the lines printed). Run only by that test, as the
    install check's program of tools/ops/install_checks.sh's matlab unit (INSTALL_PROGRAM=cross_language): the package
    copied and its MEX built (GNU Octave where `matlab` is not on the PATH). The generated classes and functions, every
    argument by name; every digest is the core's (fitted_digest, mojolearn.digest). MATLAB holds every answer as a
    matrix (a vector as a column): the rank-2 form of every language (adapter_templates/cross_language.py)."""
    cases = cross_language.cases(plans)
    offered = {e["name"] for e in estimators}
    by_path = {f["path"]: f for f in functions}
    out = ["% SPDX-License-Identifier: Apache-2.0", HEAD, "%"] + cross_language.notice("%") + [
        "%", "% The MATLAB case runner of the cross-language identity test (docs/verification/CROSS_LANGUAGE_ONCE.md):",
        "% every case of tools/ops/cross_language_cases.txt through the package; one line per digest. Serial by nature:",
        "% one case after another over one library load.",
        "% (no local function: GNU Octave reads a script's functions only before their first use)",
        "status = 1;", "ran = 0;", "try",
        "    % the dtype word of the class an answer is held in (the verdict compares it across languages)",
        "    words = containers.Map({'single', 'double', 'int32', 'int64'}, {'F32', 'F64', 'I32', 'I64'});",
        "    % (lane w620b) THE ANSWER'S FORM in MATLAB: mojolearn.digest hands a 1x1 numeric value to the core as a",
        "    % NUMBER (its tree branch: ~isscalar), never as a 1 x 1 array, so a 1 x 1 answer would be hashed as",
        "    % another value than every other language's 1 x 1 array: every answer goes through digest's ARRAY branch",
        "    % itself (Model.call_function with the 'value' array, what mojolearn.digest calls for any other array)",
        "    dspec = mojolearn.internal.ml_function_spec('digest');",
        "    dspec = dspec.spec;",
        "    report = mojolearn.runtime_report();",
        "    if isa(report, 'uint8')", "        report = char(report(report ~= 0));", "    end",
        "    fprintf('INSTALL_CHECK report %s\\n', reshape(char(report), 1, []));"]

    def digest_line(case, expr):
        # the answer as MATLAB holds it (A), the JSON text of the core's digest of it (a char row, or its bytes: the
        # same text), its class's dtype word and its rows x cols, one line
        return ["        A = %s;" % expr, "        t = mojolearn.Model.call_function('digest', dspec, 'value', A);",
                "        if isa(t, 'uint8')",
                "            t = char(t(t ~= 0));", "        end",
                "        fprintf('XLANG\\t%%s\\t%%s\\t%%s\\t%%s\\t%%dx%%d\\n', %s, part, reshape(char(t), 1, []), "
                "words(class(A)), size(A, 1), size(A, 2));" % m_str(case)]

    for c in cases:
        out.append("    %% %s" % c["case"])
        why = cross_language.omitted("matlab", c["case"])
        if why:
            # lane w691: a case the case list declares MATLAB omits (cross_language.py `not_applicable`: the CPU DLPack
            # element, MATLAB has no DLPack owner): counted as run, its NOT_APPLICABLE lines in place of the call
            out += ["    ran = ran + 1;"] + [
                "    fprintf('XLANG\\t%%s\\t%%s\\tNOT_APPLICABLE\\t%%s\\n', %s, %s, %s);" % (
                    m_str(c["case"]), m_str(p), m_str(why)) for p in c["parts"]]
            continue
        if c.get("dlpack"):
            cross_language.GAPS.append((c["case"], "MATLAB has no DLPack owner and the case list declares no omission "
                                                   "of it"))
            continue
        if c["kind"] in ("estimator", "attribute"):
            if c["estimator"] not in offered:
                cross_language.GAPS.append((c["case"], "the MATLAB adapter offers no %s" % c["estimator"]))
                continue
            rows, cols, xdata = c["x"]
            args = []
            for n, kind, v in c["values"]:
                args += [m_str(n), _m_value(kind, v)]
            part = "state" if c["fit"] else c["method"]
            steps = c.get("x_steps", 0)
            xshape = (rows, cols) if not steps else (rows, steps, cols // steps)
            body = ["        X = %s;" % _m_array("F32", xshape, xdata),
                    "        m = mojolearn.%s(%s);" % (c["estimator"], ", ".join(args))]
            if c["fit"]:
                if c["y"] is None:
                    body.append("        m.fit(X);")
                else:
                    form, data = c["y"]
                    body.append("        m.fit(X, %s);" % _m_array("I32" if form == "labels" else "F32", (len(data),),
                                                                   data))
                body.append("        fprintf('XLANG\\t%%s\\tstate\\t%%s\\n', %s, char(m.fitted_digest()));" % m_str(c["case"]))
            if c["method"]:
                body.append("        part = %s;" % m_str(c["method"]))
                body += digest_line(c["case"], "m.%s(X)" % c["method"])
            if c["kind"] == "attribute":
                # lane w646b (the attribute kind): the attribute read by name (the class's accessor, the core's one
                # attribute answer), a composed one's fields by their Python names, each digested
                attr = c["attribute"]
                body.append("        part = %s;" % m_str(cross_language.attribute_part(attr, c["attribute_fields"][0])))
                body.append("        V = m.%s;" % attr)
                for f in c["attribute_fields"]:
                    body.append("        part = %s;" % m_str(cross_language.attribute_part(attr, f)))
                    body += digest_line(c["case"], "V" if f == attr else "V.%s" % f)
        else:
            f = by_path.get(c["path"])
            if f is None:
                cross_language.GAPS.append((c["case"], "the MATLAB adapter offers no %s" % c["path"]))
                continue
            args = []
            for k, d, s, data, _p in c["arrays"]:
                args += [m_str(k), _m_array(d, s, data)]
            for n, kind, v in c["values"]:
                args += [m_str(n), _m_value(kind, v)]
            part = c["output_name"]
            body = digest_line(c["case"], "%s(%s)" % (matlab_qualified(f), ", ".join(args)))
        out += ["    ran = ran + 1;", "    part = %s;" % m_str(part), "    try"] + body + [
            "    catch err",
            "        fprintf('XLANG\\t%%s\\t%%s\\tREFUSED\\t%%s\\n', %s, part, regexprep(err.message, '\\s+', ' '));"
            % m_str(c["case"]), "    end"]
    out += _xl_states_m(plans, estimators, by_path, digest_line)
    out += ["    fprintf('XLANG_END\\t%d\\n', ran);", "    status = 0;", "catch err",
            "    fprintf('INSTALL_CHECK error: %s\\n', err.message);", "end", "exit(status);", ""]
    return "\n".join(out)


def render(manifest, conformance, function_conformance=None):
    """{repo-relative path: text} of every MATLAB file the manifest gives (module note): the manifest is read once, by
    plan.build_plans; everything below renders plans."""
    plan.manifest_facts_check(manifest)  # a manifest without the core's facts is refused in words (plan.MANIFEST_FACTS)
    plans = plan.build_plans(manifest, conformance, function_conformance)
    estimators, functions, constants, folders, left = offer_all(plans)
    out = {ROOT + "tests/run_stub_forms_typed.m": forms_typed_file(plans, estimators, functions),
           # the one-time cross-language identity test's runner
           cross_language.RUNNERS["matlab"]: cross_language_m(plans, estimators, functions)}
    schemas = []
    for e in estimators:
        out[PKG + "%s.m" % e["name"]] = estimator_file(e, functions, estimators)
        schemas.append((e["name"], schema_file(e)))
        for _, c in e["matlab_ctors"]:
            # (lane wire-gen2, C56: the named constructor's own params, read by Model.construct_named; its data by
            # the core's constructor name, lane adapter-names: the static method may be renamed, the data's key is not)
            fname = "%s__%s" % (e["name"], c["constructs"][1])
            schemas.append((fname, schema_file(c, fname)))
    # lane adapters-thin (Layer 2): ONE data file of every estimator's schema (a local function each, Model.schema_of
    # reads it once per name), instead of one ml_schema_<E>.m per estimator; the classdef files stay (the API)
    out[INTERNAL + "ml_schema_data.m"] = schema_data_file(schemas)
    answers = plan.object_answers(functions)  # (lane w779: make_interp_spline and its like answer an object, below)
    bodies = plan.method_bodies(functions)  # (their class calls them by path, with their entry of ml_function_spec)
    for f in functions:
        if f["path"] not in answers and f["path"] not in bodies:
            out[f["matlab_dir"] + "%s.m" % f["matlab_name"]] = function_file(f)
    # lane w656 (T9): each frozen distribution's file (`frozen_file`), beside its module's function files
    laws = plan.frozen_laws(functions)
    for module, (_holds, fs) in plan.frozen_modules(functions).items():
        target = fs[0]["matlab_dir"] + "frozen.m"
        if target in out or "frozen" in {f["matlab_name"].lower() for f in functions if f["module"] == module}:
            raise Refused("the frozen form of %s meets a function file frozen.m" % module)
        out[target] = frozen_file(module, fs, laws.get(module))
    # lane w779: the objects that hold a fit, a file each in their module's folder, and their data
    held = object_names(functions)
    for o, name in held:
        target = o["kind"]["methods"][0]["function"]["matlab_dir"] + "%s.m" % name
        if target in out:
            raise Refused("the object %s.%s meets the file %s" % (o["module"], o["name"], target))
        out[target] = object_file(o, name)
    if held:
        out[INTERNAL + "ml_object_data.m"] = object_data_file(held)
    # (Layer 2 / Layer 3: every function's spec in ONE data file, read by its function file once and by run_tests.m)
    out[INTERNAL + "ml_function_spec.m"] = function_spec_file(functions)
    for c in constants:
        out[c["matlab_dir"] + "%s.m" % c["matlab_name"]] = constant_file(c)
    out.update(verify_files(plans["verify"], folders))  # ABI 12 (lane CORE-VERIFY)
    out[INTERNAL + "ml_generated.m"] = generated_file(plans["words"], left)
    # the gateway's vendor, device, mode and warning words, its state-keeping operations and the core functions it
    # calls (ML_ENTRIES: read from the gateway itself, r_glue.adapter_entries); private/mojolearn_mex.c includes it
    out[ROOT + "private/mojolearn_mex_words.h"] = plan.c_words_header(
        plans["words"]["stated"], "/* " + HEAD.lstrip("% ") + " */", "MOJOLEARN_MEX_WORDS_H",
        entries=gateway_entries())
    # (lane adapters-thin Layer 3: no tests/conformance_generated.m / function_conformance_generated.m: run_tests.m
    # reads src/capi/tests/conformance.cases itself)
    return out


# ---- the catalog's view of an operation (adapter_templates/views.py) -----------------------------------------------

#: what holds for every MATLAB operation (views.WORDS): data for the catalog and the language's page. A package's functions
#: need no import line
VIEW = {
    "import": "",
    "arrays": {
        "dense": "a numeric or logical matrix with a row per sample; a rows x steps x features array for sequences",
        "sparse": "a sparse matrix", "table": "a table", "text": "a cell of texts, a string array or a categorical",
        "absent": "[], or left out"},
    "settings": "as a name and its value under the parameter's own name: mojolearn.KMeans('n_clusters', 3) and "
                "model.predict(X, 'return_std', true); one not given takes the default",
    "answers": "one output is an array, a number or a text; several come back in order: [a, b] = ...",
    "errors": "a MATLAB error whose identifier is mojolearn:<class> (mojolearn:ValueError, mojolearn:TypeError, ...) and "
              "whose message is the library's; err.Code is the stable code (INVALID_ARGUMENT, NOT_FITTED, ...) and "
              "err.Fields.argument the argument it is about; Octave reads both in the catch from "
              "mojolearn.Model.error_details(); mojolearn.Model.notice_details(lastwarn()) says what a warning is",
    "lifetime": "a model is a handle object: delete(model) frees its native memory now, or its last reference going does; "
                "input arrays are read during the call only",
    "function_lifetime": "nothing to free: the answers are MATLAB values",
    "comment": "% %s", "make": "%s", "run": "%s;", "keep": "answer = %s;",
}


def view_entries(plans):
    """The catalog entries this toolbox offers (views.entries), by the offer `render` uses. A named constructor's plan
    carries its static method's name ("matlab_ctor")."""
    estimators, functions, _constants, _folders, left = offer_all(plans)
    offered = {e["name"]: e for e in estimators}
    for e in estimators:
        offered.update((c["name"], dict(c, matlab_ctor=ctor)) for ctor, c in e["matlab_ctors"])
    named = {(o["module"], o["name"]): name for o, name in object_names(functions)}
    out = views.entries(plans, offered, {f["path"]: f for f in functions}, left, plan.method_bodies(functions),
                        views.object_rows(functions))
    return [dict(entry, matlab_name=named[entry["plan"]["module"], entry["plan"]["name"]]) if entry["kind"] == "object"
            else entry for entry in out]


def _view_pairs(given):
    return ["%s, %s" % (m_str(n), n) for n in given]


def _view_first(x, order, wanted):
    """The arguments of a call given by position: those of `order` that are `wanted`, to the first that is not or that may be
    a text, which +mojolearn/Model.m reads as the name of a name-value pair."""
    texts, out = {q["name"] for q in x["params"] if "str" in q["value"].split("|")}, []
    for n in order:
        if n not in wanted or n in texts:
            break
        out.append(n)
    return out


def describe_view(entry):
    """The view of one catalog entry (views.VIEW_FIELDS). A function's and a class's call line are read from the help text
    the writers above give; a method takes `varargin`, so its call is the order its data hand the runtime (`method_info`
    "positional", `rich_info`'s), its keywords as name-value pairs."""
    p, where = entry["plan"], "matlab_template: %s" % entry["path"]
    if entry["kind"] == "object":
        text = object_file(p, entry["matlab_name"])
        found = views.head(where, text, r"^%   s = (mojolearn\.[\w.]+)\(", "'\"")
        name = found["match"].group(1)
        wanted = [s["name"] for s in p["signature"] for is_array, spec in [plan.object_spec(p, s["name"])]
                  if (not spec["optional"] if is_array else spec["required"])]
        methods = []
        for m in entry["class"]["kind"]["methods"]:
            method = object_method(m)
            said = views.head("%s.%s" % (where, m["name"]), text, r"^%%   s\.%s\(" % re.escape(method), "'\"")
            methods.append((m["name"], "model.%s(%s)" % (method, ", ".join(views.own_arguments(m)[0])),
                            "model.%s(%s)" % (method, said["arguments"]),
                            views.object_answer_words(m, "its outputs in this order: %s")))
        return views.object_view(entry, "", "model = %s(%s);" % (name, ", ".join(wanted)),
                                 "%s(%s)" % (name, found["arguments"]), methods)
    if entry["kind"] == "function":
        name = matlab_qualified(p)
        found = views.head(where, function_file(p), r"^%%   \[[^\n\]]*\] = %s\(" % re.escape(name), "'\"")
        wanted = views.function_needs(p)
        first = _view_first(p, p["signature_positional"], wanted)
        return views.view(entry, "",
                          calls={"call": "%s(%s)" % (name, ", ".join(
                              first + _view_pairs(n for n in wanted if n not in first)))},
                          signatures={"call": "%s; the names: %s" % (
                              found["match"].group(0).lstrip("% ") + found["arguments"] + ")",
                              ", ".join(n for n, form, _keyword_only in p["signature_takes"] if form != "dst"))},
                          returns={"call": views.function_answer_words(p, "its outputs in this order: %s")})
    required = [q["name"] for q in p["params"] if q["required"]]
    if p["constructs"]:
        name = "mojolearn.%s.%s" % (p["constructs"][0], p["matlab_ctor"])
        return views.view(entry, "", "model = %s(%s);" % (name, ", ".join(_view_pairs(required))),
                          signatures={"construct": "%s(Name, Value, ...); the names: %s" % (
                              name, ", ".join(q["name"] for q in p["params"]))})
    found = views.head(where, estimator_file(p), r"^%%   m = mojolearn\.%s\(" % re.escape(p["name"]), "'\"")
    data = [p["construct_input"]] if p["construct_input"] else []
    construct = "model = mojolearn.%s(%s);" % (p["name"], ", ".join(data + _view_pairs(required)))
    signatures = {"construct": "mojolearn.%s(%s); the names: %s" % (p["name"], found["arguments"], ", ".join(
        q["name"] for q in p["params"]))}
    named = {m["name"]: name for name, m in p["matlab_methods"]}
    calls, returns = {}, {}
    for shown, m in views.shown_methods(p, [m for m in p["methods"] if m["name"] in named or (
            m["name"] in RUNTIME_VERBS and matlab_method_reason(m) is None and not m["constructor_fit"])]):
        name = named.get(m["name"], m["name"])
        if m["protocol"] in ("getitem", "setitem"):
            calls[shown] = signatures[shown] = "model.%s(%s)" % (name, "i" if m["protocol"] == "getitem" else "key, value")
        else:
            order = (m["positional"] if m["label_sets"] else m["rich_positional_order"] if m["rich"]
                     else m["positional_all"])
            wanted = [n for given in views.call_arguments(m, order) for n in given]
            first = _view_first(m, order, wanted)
            calls[shown] = "model.%s(%s)" % (name, ", ".join(first + _view_pairs(n for n in wanted if n not in first)))
            keywords = [n for n in dict.fromkeys([i["name"] for i in m["inputs"]] + [q["name"] for q in m["params"]])
                        if n not in order]
            signatures[shown] = "model.%s(%s)%s" % (name, ", ".join(list(order) + (["Name, Value, ..."] if keywords else [])),
                                                    "; the names: " + ", ".join(keywords) if keywords else "")
        returns[shown] = views.answer_words(m, "the model, fitted in place", "its outputs in this order: %s")
    return views.view(entry, "", construct, calls, signatures, returns)


#: the hand-written MEX gateway, whose core calls the words header lists (gateway_entries)
GATEWAY = ROOT + "private/mojolearn_mex.c"


def gateway_entries():
    """The core functions the MEX gateway calls (`ml_<name>(`), in the core header's order: the words header's
    ML_ENTRIES, which the gateway declares and resolves once at load (r_glue.adapter_entries, the one reader for the
    MATLAB and Lean C files)."""
    from adapter_templates import r_glue
    return r_glue.adapter_entries(r_glue.core_header_model(), (r_glue.REPO / GATEWAY).read_text(encoding="utf-8"))


def schema_data_file(schemas):
    """+internal/ml_schema_data.m (lane adapters-thin Layer 2): `ml_schema_data(name)` the schema struct of the
    estimator (or named constructor "Class__ctor") `name`, [] for none; each schema a local function (schema_file's
    text), chosen by one switch."""
    lines = ["function s = ml_schema_data(name)",
             "%ML_SCHEMA_DATA  The data +mojolearn/Model.m reads about every estimator (from capi/mojolearn_api.json):",
             "% the schema of `name` ('Class' or a named constructor's 'Class__ctor'), [] for none. Model.schema_of reads",
             "% each name once per session.", HEAD, "",
             "switch name"]
    lines += ["    case %s, s = ml_schema_%s();" % (m_str(name), name) for name, _ in schemas]
    lines += ["    otherwise, s = [];", "end", "end", "", "function s = ml_schema_base()",
              "% The fields as most estimators have them; an estimator's function states what differs.",
              "s = struct();"] + SCHEMA_BASE + ["end", ""]
    for _, text in schemas:
        lines.append(text)
    return "\n".join(lines).rstrip("\n") + "\n"


def function_spec_file(functions):
    """+internal/ml_function_spec.m (lane adapters-thin Layers 2 and 3): `ml_function_spec(path)` a struct of the
    function's spec (function_spec: what Model.call_function reads) and its MATLAB name, a line per function. (Deleted
    with their one reader, tests/run_tests.m, gone 2026-12-14: the list of every path that a call with no argument
    answered, whose wrapped lines one new function moved, the position outputs and the required array count.)"""
    lines = ["function out = ml_function_spec(path)",
             "%ML_FUNCTION_SPEC  Every function's data, a class's method's too: ml_function_spec(path) its spec (what",
             "% mojolearn.Model.call_function reads) and MATLAB name. Each function file reads its own entry once per",
             "% session.", HEAD, "",
             "switch path"]
    lines += ["    case %s, out = struct('spec', {%s}, 'name', %s);" % (
        m_str(f["path"]), function_spec(f), m_str(matlab_qualified(f))) for f in functions]
    lines += ["    otherwise, out = [];", "end", "end"]
    return "\n".join(lines) + "\n"
