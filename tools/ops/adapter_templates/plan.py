# SPDX-License-Identifier: Apache-2.0
"""WHAT AN ADAPTER OFFERS IN THIS PASS (spec docs/plans/SCHEMA_READER_SPEC.md 3.2 step 5; lane SCHEMA-GEN).

Shared by every template so the languages offer the same set: an estimator the C path does not serve (estimator
`c_pending`, or a family with no core route) is not offered; a method is not offered when it is `c_pending`
(C24 / C27), takes a scalar argument (steps / h / start / end: C23, Q4 open), takes no X (a y-only forecaster fit),
or takes an input the runtimes have no form for yet (classes, exog, lengths, a rank-3 X). Each generated file lists
what it leaves out, with the reason, in its header. No estimator, parameter or method name is written here: the
rules read the manifest only.
"""

# inputs a runtime passes as arrays of the call: X (rank 2; absent for an X-less method), y, sample_weight
RUNTIME_INPUTS = {"X", "y", "sample_weight"}
#: inputs a runtime passes as ARRAY-VALUED METHOD KEYWORDS of the call (W2 decision (m): exog, lengths and
#: partial_fit's classes travel as named values of MOJOLEARN_VALUE_ARRAY / _INTEGERS / _TEXTS under the input's name)
KEYWORD_INPUTS = {"exog", "lengths", "classes"}
#: the call forms of an offered method (`call_form`); a template that cannot render a form leaves the method out
#: with a LEFT line naming the form (fail soft, never a crash)
CALL_FORMS = ("self", "rows", "scalar", "result", "names", "admit")
#: lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G2): the C55 output kinds of an "admit" method (C59) and how a
#: runtime receives each: a dst of one int64 ("tensor", "int"), a dst of two int64 words (family, handle) ("state"), a
#: RESULT field ("tensors", "data"), the call's `*value` ("scalar"), nothing ("self", "none")
ADMIT_DST_KINDS = ("tensor", "int", "state")
ADMIT_RESULT_KINDS = ("tensors", "data")
ADMIT_KINDS = ADMIT_DST_KINDS + ADMIT_RESULT_KINDS + ("scalar", "self", "none")


def call_form(m):
    """How a runtime calls an offered method (lane W2-GEN; the W2 decision (m) forms):
    "self"   a fit / partial_fit: mojolearn_member_fit (X NULL for an X-less fit), returns the estimator;
    "rows"   ONE rows output written into a dst the runtime sizes with mojolearn_member_outputs;
    "scalar" one scalar answer;
    "result" every output kept in a RESULT (mojolearn_member_call_named with n_dst 0 and result != NULL; ABI 11):
             several outputs, data-sized ones, or rows whose count no X gives (X-less, keyword-sized: sample,
             a forecaster's predict(h), kneighbors);
    "names"  op NAMES (get_feature_names_out): call_named op MOJOLEARN_OP_NAMES 64, no X, RESULT field "names";
    "admit"  lane wire-gen (C59, docs/plans/SCHEMA_READER_SPEC.md; manifest "call": "admit"): no X;
             mojolearn_member_call_named with the method's values in its params' order (keywords NULL), its array
             block ("arrays": the caller's arrays in the declared order, a variadic list last; "arrays_named": the
             caller's names as array_keys), one dst per output of kind tensor / int (one int64) or state (two int64:
             family, handle: the runtime wraps the handle as an object of that class), a RESULT for tensors / data
             outputs, `*value` for a scalar; "self" returns the object, "none" nothing."""
    if m["op"] == "NAMES":
        return "names"
    if m.get("call") == "admit":
        return "admit"
    form = m["output"]["form"]
    if form == "self":
        return "self"
    outputs = m.get("outputs") or []
    names = [i["name"] for i in m["inputs"]]
    if form == "result" or len(outputs) > 1 or any(o["kind"] == "data" for o in outputs):
        return "result"
    if form == "rows" and "X" not in names:
        return "result"
    return form


def method_reason(m):
    """Why the method is not offered in this pass, or None (offered). (W2-GEN: several, data-sized, X-less and
    keyword-sized outputs are offered through the RESULT form, `call_form`; exog / lengths / classes as array
    keywords, KEYWORD_INPUTS.)"""
    if m.get("c_pending"):
        return "C path: %s" % m["c_pending"]
    if public_name(m) == "check":
        # genfix2 (leftovers2 W-LO7, misc-b2 W-CHECK): an estimator's check(X, *, method=None) is the package's
        # top-level check FUNCTION with the estimator first (core/check_entry.mojo, the core's check driver; it serves
        # admit methods over one array, CausalLM.forward(ids)), never the member's own query, which refuses naming the
        # function. Python's runtime defines `check` on every estimator over that function (python_template
        # RUNTIME_METHODS); every other language calls the generated top-level check.
        return "the top-level check(estimator, X, method=...) function is this method (the core's check driver)"
    if m.get("call") == "admit":
        # lane wire-gen (C59): no X-shaped input; every output is one of the C55 kinds
        other = [o.get("kind") for o in m.get("outputs") or [] if o.get("kind") not in ADMIT_KINDS]
        if other:
            return "an output of kind %s, which no runtime receives" % ", ".join(sorted(set(map(str, other))))
        return None
    if any(i.get("scalar") for i in m["inputs"]):
        return "takes a scalar argument (%s): its C encoding is open (spec C23, Q4)" % ", ".join(
            i["name"] for i in m["inputs"] if i.get("scalar"))
    names = [i["name"] for i in m["inputs"]]
    other = [n for n in names if n not in RUNTIME_INPUTS and n not in KEYWORD_INPUTS]
    if other:
        return "takes %s: the runtime has no form for it in this pass" % ", ".join(other)
    x = next((i for i in m["inputs"] if i["name"] == "X"), None)
    if x is not None and x["shape"] and x["shape"].count(",") != 1:
        return "takes X of shape %s: the runtime passes a matrix only in this pass" % x["shape"]
    return None


def public_name(m):
    """The method's public name in every language (audit-p3-n-mixbayes R2-F: MCMC's fit is Python's `run`)."""
    return m.get("python_name", m["name"])


def positional_keywords(m):
    """The method KEYWORDS Python takes by position, in order (manifest "python_positional"; audit-p3-n-mixbayes R2-F,
    audit-a3-python SN3): an adapter takes them positionally after the inputs, before the keyword-only marker."""
    return list(m.get("python_positional") or [])


def constructor_of(e):
    """(class name, method name) of a named constructor (C56: manifest "constructs" / "constructor"; the entry
    "BpeTokenizer.from_ranks_file" makes a BpeTokenizer), or None: a template emits it as the class's static
    constructor (Python a classmethod) that makes the state by the ENTRY's name and wraps it as the class."""
    if not e.get("constructs"):
        return None
    return e["constructs"], e.get("constructor") or e["name"].split(".")[-1]


def flag_methods(m):
    """lack-a W2 (manifest "python_flags"): [(flag keyword, method name, returns)] of a primary method whose Python
    form takes boolean flags that select another method (GaussianProcessRegressor.predict(X, return_std=True) is
    predict_std's (mean, std)); [] when none. "exclusive": the core's words when two flags are set (raised by the
    adapter before any call: they are the schema's text, not the adapter's)."""
    spec = m.get("python_flags") or {}
    return [(f["name"], f["method"], list(f.get("returns") or [])) for f in spec.get("flags", [])]


def unused_names(m):
    """lack-a W1 (manifest "unused"): Python argument names the C form leaves out because Python never reads them:
    Python's template renders them `name=None` and passes nothing; every other template skips them."""
    # (lane parity, parity-classic W2: an input's Python alias, "python_input_alias" {Y: y}, is in the positional order
    # too: Python's template renders it `Y=None` and hands it to y when y is None; every other template, which has the
    # one name y, skips it as it skips an unused name)
    return list(m.get("unused") or []) + [a for a in (m.get("python_input_alias") or {})
                                          if a not in (m.get("unused") or [])]


def estimator_reason(e):
    """Why the estimator is not offered in this pass, or None (offered)."""
    if e.get("c_pending"):
        return "C path: %s" % e["c_pending"]
    # lane parity29 (parity-nn W-NN15 in every language): a PUBLIC alias ("public_alias": true: LanguageModelTrainer,
    # LanguageModelConfig, GPT2Tokenizer) is a public name of the package, so every adapter lays it out: its manifest
    # entry is a whole entry under its own name (gen_member_schema copies the target's params and methods), which the
    # C library constructs by that name (C9), so it is offered as any estimator is (judged by the rules below).
    # Python's template lays it out as `<alias> = <target>` (python_template.python_offered skips it before this rule)
    if e.get("alias_of") and not e.get("public_alias"):
        # spec C9 / Q3 (SCHEMA-GEN by reading: the Host* classes are published in the private module
        # mojolearn._classical_host, bindings/mojolearn/_host_common.py:335): a private Python twin is no public
        # name of another language either; the C library serves it by name (lane AUDIT-GEN)
        return "an alias of %s (a private Python twin, spec C9 / Q3): reached by name through the C library only" % (
            e["alias_of"])
    if not e.get("routed", True):
        return "its family has no core route yet"
    if e.get("role") in ("spec", "splitter"):
        # pass 3 (docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1): a SPEC value has no fit; it is made by name and passed to
        # another estimator's ESTIMATOR parameter, so its constructor is offered
        return None
    if e.get("predict_only") or e.get("constructs"):
        # lane wire-gen (misc-a W-PREDICT-ONLY; C56): a class with no fit (HostForest, HostGBDT, ImportedTreeModel:
        # made from a saved model's fields) and a named constructor ("<Class>.<method>": a static constructor of
        # <Class>, `constructor_of`) are offered without a fit
        return None
    if any(m.get("call") == "admit" for m in e["methods"]) and not any(m["name"] == "fit" for m in e["methods"]):
        # lane wire-gen (C59): a family whose methods are typed core admissions (ops.Session, a block, a tokenizer)
        # has no fit of its own
        return None
    # (the fit is found by its C name "fit"; its public name may differ: `public_name`, MCMC's run)
    fit = next((m for m in e["methods"] if m["name"] == "fit"), None)
    if fit is None:
        return "no fit method"
    reason = method_reason(fit)
    if reason:
        return "fit %s" % reason
    return None


def offered(manifest):
    """(offered estimators, [(estimator, None or method, reason)] left out), in manifest order; an offered
    estimator's dict carries `offered_methods` (the methods offered, in order)."""
    out, left = [], []
    for e in manifest["estimators"]:
        reason = estimator_reason(e)
        if reason:
            left.append((e["name"], None, reason))
            continue
        methods = []
        for m in e["methods"]:
            why = method_reason(m)
            if why:
                left.append((e["name"], m["name"], why))
            else:
                methods.append(m)
        out.append(dict(e, offered_methods=methods))
    return out, left


#: the words a stated value of kind bool may be given as (a schema's conformance refusal states its value as text)
_TRUE_WORDS = {"true", "1", "yes"}
_FALSE_WORDS = {"false", "0", "no"}
_NUMBER_WORDS = {"inf": float("inf"), "+inf": float("inf"), "-inf": float("-inf"), "nan": float("nan")}


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def stated_value(kind, value):
    """A conformance value as the Python value of its KIND: (value, None), or (None, reason) when the value cannot be
    read as that kind (the template then leaves that one case out with a `LEFT: ...: <reason>` line).

    THE CAUSE (lane FIX-TEMPLATES, 2026-12-06): a function schema states its conformance refusal's value as TEXT and
    its kind as the Python type the refused call passes (core/schema/functions/runtime.json set_numeric_profile:
    kind "int", value "3": the call passes the int 3 where a profile name is read, and the core refuses the int; tsa
    select_d: kind "None", value ""). gen_member_schema.py `refusal_case` states the value natively (7, 0.5, True,
    "bogus", None). Every template reads both through this one rule, so a text "3" of kind int is the int 3 in every
    language (never the text "3", which the core would read as a profile name and refuse with another text)."""
    if kind in ("None", "none"):
        return None, None
    if kind == "int":
        if isinstance(value, int) and not isinstance(value, bool):
            return value, None
        if isinstance(value, float) and value == value and value not in (float("inf"), float("-inf")) \
                and value == int(value):
            return int(value), None
        if isinstance(value, str):
            try:
                return int(value.strip(), 10), None
            except ValueError:
                pass
        return None, "the stated value %r is no int" % (value,)
    if kind == "float":
        if _is_number(value):
            return float(value), None
        if isinstance(value, str):
            word = value.strip().lower()
            if word in _NUMBER_WORDS:
                return _NUMBER_WORDS[word], None
            try:
                return float(word), None
            except ValueError:
                pass
        return None, "the stated value %r is no float" % (value,)
    if kind == "bool":
        if isinstance(value, bool):
            return value, None
        if _is_number(value) and value in (0, 1):
            return bool(value), None
        if isinstance(value, str) and value.strip().lower() in _TRUE_WORDS | _FALSE_WORDS:
            return value.strip().lower() in _TRUE_WORDS, None
        return None, "the stated value %r is no bool" % (value,)
    if kind == "str":
        if isinstance(value, str):
            return value, None
        return None, "the stated value %r of kind str is no text" % (value,)
    if kind == "numbers":
        if isinstance(value, list) and all(_is_number(x) for x in value):
            return list(value), None
        return None, "the stated value %r is no tuple of numbers" % (value,)
    if kind == "array":
        if isinstance(value, list):
            return value, None
        return None, "the stated value %r is no array" % (value,)
    if kind == "texts":
        # W2-GEN (audit-p3-f4 S-SIG-CASE, audit-p3-f5 S7): a list of texts, MOJOLEARN_VALUE_TEXTS 12
        if isinstance(value, list) and all(isinstance(x, str) for x in value):
            return list(value), None
        return None, "the stated value %r is no list of texts" % (value,)
    if kind == "integers":
        # W2-GEN (audit-p3-f6b SN-INTS): exact int64 elements, MOJOLEARN_VALUE_INTEGERS 11
        if isinstance(value, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            return list(value), None
        return None, "the stated value %r is no list of integers" % (value,)
    return None, "a value of kind %r, which this adapter's case form does not have" % (kind,)


def stated_case_value(key, kind, value):
    """A stated value as a function case value {key, kind, integer | number | text | tuple} (the form of
    capi/tests/function_conformance.json `cases[].values`), or (None, reason) as `stated_value`."""
    v, why = stated_value(kind, value)
    if why:
        return None, why
    out = {"key": key, "kind": kind if kind != "none" else "None"}
    if kind == "int":
        out["integer"] = v
    elif kind == "float":
        out["number"] = v
    elif kind == "bool":
        out["integer"] = 1 if v else 0
    elif kind == "str":
        out["text"] = v
    elif kind == "numbers":
        out["tuple"] = v
    elif kind == "texts":
        out["texts"] = v
    elif kind == "integers":
        out["integers"] = v
    elif kind == "array":
        return None, "an array value, which a function case passes as an array, not as a named value"
    return out, None


# ---- lane adapt2 (2026-12-07): the second wave's forms, read the same way by every template ----------------------------
#
# Each helper reads the manifest only (no name of an estimator, parameter or method is written here) and answers what a
# template lays out; the core does every check, default and refusal. They are the ONE reading of each form, so the nine
# languages agree on it.


def held_arrays(e):
    """[(param, method)] of an estimator whose construction KEEPS arrays (nn2b2 W1, param reading "held_arrays": an
    optimizer's `params`): never sent at NEW; the adapter keeps the caller's arrays on the object (their buffers are the
    caller's, written in place by the core), hands them once to `method` (the param's "delivered_by", a hidden admit
    method) right after NEW, and passes them as every array of a method that is declared "held" (`held_array`). An
    estimator whose delivering method is absent from the manifest has none (the template then offers the param as a
    plain value, which the core refuses in its words)."""
    out = []
    for p in e.get("params") or []:
        if p.get("reading") != "held_arrays":
            continue
        m = next((m for m in e.get("methods") or [] if m["name"] == p.get("delivered_by")), None)
        if m is not None:
            out.append((p, m))
    return out


def dict_delivered(e):
    """[(param, method)] of a construction value whose DICT form (named arrays) is handed to `method`'s named array
    block right after NEW (lm2b GEN 3, the param's "delivered_by" on a param that is neither named_arrays nor
    held_arrays: SmallByteLanguageModelTrainer(parameters={name: array})): the value is sent as None at NEW, then the
    named arrays go to the method once (a refusal there frees the state)."""
    out = []
    for p in e.get("params") or []:
        if not p.get("delivered_by") or p.get("reading") in ("named_arrays", "held_arrays"):
            continue
        m = next((m for m in e.get("methods") or [] if m["name"] == p["delivered_by"]), None)
        if m is not None:
            out.append((p, m))
    return out


def held_array(a):
    """True when a C54 array of a method is the construction's held arrays (nn2b2 W1 "held": true): no argument of the
    caller's; the adapter passes the arrays it keeps (`held_arrays`) in its place, in the declared order."""
    return bool(a.get("held"))


def hidden(m):
    """True for a method the adapter calls itself (nn2b2 W2 "python_hidden": bind_params, an ImportedProgram's io): no
    public method in any language; a template lays it out privately (Python `_name`, C++ private, Go lower case, ...)
    so its own code (held arrays, attributes built from it) can call it."""
    return bool(m.get("python_hidden"))


def tuple_texts(p):
    """True for a keyword whose value is a list of tuples (nn1b W4, manifest "tuple_items": [item types]): each tuple
    is sent as ONE text of a TEXTS value, its fields joined by the unit separator "\\x1f" (an int in decimal, a text as
    it is); the core splits them. `tuple_text(fields)` is the one join every runtime writes."""
    return isinstance(p.get("tuple_items"), list)


#: the separator of a tuple's fields in one text of a TEXTS value (`tuple_texts`)
TUPLE_TEXT_SEPARATOR = "\x1f"


def tuple_text(fields):
    """The text of one tuple of a `tuple_texts` keyword: its fields joined by "\\x1f", an int in decimal (Python's
    str(int)), a text as it is. Documentation of the rule the runtimes write (and the conformance helper uses)."""
    return TUPLE_TEXT_SEPARATOR.join(str(int(f)) if isinstance(f, int) and not isinstance(f, bool) else str(f)
                                     for f in fields)


def attribute_answer(a):
    """How an attribute is answered without a plain C read (lane integ2 / wire-gen2 forms), or None (a plain read):
    "class_value" (nn2b2 W2: the class's constant, the manifest's text: a schedule's config kind), "param" (nn2b2 W2:
    the construction value, get_params()[name]: the record), "dict_keys" (lack-b3 W-DICT: a dict over these keys of the
    float64 values read; 0 values are an empty dict), "none_sentinel" (lack-b2 W9: this integer read is the language's
    None; an empty array is None). The adapter computes nothing: a comparison of the value read with the manifest's
    sentinel, or a lookup of its own record. ("none_negative" is the core's: core/member_schema_run.mojo answers a
    negative word as a None read, which every runtime already reads as its None.)"""
    if "class_value" in a:
        return "class_value"
    if a.get("param"):
        return "param"
    if "dict_keys" in a:
        return "dict_keys"
    if "none_sentinel" in a:
        return "none_sentinel"
    return None


def sparse_array(a):
    """True for a C54 array (or a function's array) that takes a SPARSE matrix (sparse W.5, contract A3.1 (c): the
    "dtypes" name "SPARSE"): the language's sparse matrix goes as a mojolearn_sparse descriptor whose dtype word carries
    MOJOLEARN_LAYOUT_SPARSE (1024); the core admits it (CSR / CSC / COO)."""
    return "SPARSE" in (a.get("dtypes") or [])


#: the dtype word flag of a sparse array entry (capi/mojolearn_core.h MOJOLEARN_LAYOUT_SPARSE)
LAYOUT_SPARSE = 1024


def filled_from(f):
    """(source, [array names], [param names]) of a function whose C-only arrays / params the adapter fills from one
    public argument (misc-b2 W-DIGEST, manifest "adapter_filled": the source's name), or None. The source is filled by
    the ONE structure encoder of the runtime (`DIGEST_STRUCTURE`): a numeric array goes as the source itself; any other
    value as its structure text (the param) and the arrays inside it (the array list)."""
    arrays = [a["name"] for a in f.get("arrays") or [] if a.get("adapter_filled")]
    params = [p["name"] for p in f.get("params") or [] if p.get("adapter_filled")]
    if not arrays and not params:
        return None
    src = next((a["adapter_filled"] for a in f.get("arrays") or [] if a.get("adapter_filled")), None)
    if src is None:
        src = next(p["adapter_filled"] for p in f.get("params") or [] if p.get("adapter_filled"))
    return src, arrays, params


#: THE STRUCTURE TEXT every runtime's encoder writes (core/runtime_digest_value.mojo, the one grammar; Python's
#: `_digest_parts` is the reference): one node per value, ASCII:
#:   N None / null / nothing;  T / F a bool;  i<decimal>; an int;  f<16 hex> a float's binary64 bits, most significant
#:   first;  s<hex>; a text's UTF-8 bytes;  b<hex>; bytes;  l<n>;<n nodes> a list / tuple / vector;  d<n>;<n x (key node,
#:   value node)> a dict / map / struct, in the language's iteration order;  r<hex class>;<n>;<n x (key node, value
#:   node)> an OBJECT (ABI 14, core-admission W-ADM4: a class instance or a dict subclass with EVERY field as the
#:   language holds it; the core applies the object rule: which fields count);  a<k>; item k of the array list (any
#:   array inside the value, passed as it is: a bool array with MOJOLEARN_DTYPE_BOOL, any layout described);
#:   o<hex>; any other value (its type name's UTF-8 hex; the core refuses it in Python's words when the walk reaches
#:   it). (`B<k>;`, W-LO1's bool marker, stays parsed by the core for older adapters; no runtime writes it:
#:   WIRE_MOVE_CONTRACT.md A5.)
DIGEST_STRUCTURE = "N T F i f s b l d r a o"


def lent_params(e):
    """The construction params marked "lent" (wire-gen2 A10.4, schema "keep": false): an ARRAY value given to them is
    passed with MOJOLEARN_VALUE_LENT at ANY size (the core keeps the view, never a copy, and drops it from the record)."""
    return [p["name"] for p in e.get("params") or [] if p.get("lent")]


def state_outputs(m):
    """[(index, output)] of a method's outputs of kind "state" (C55; several from one call: nn1b W1 out_states; one of
    ANOTHER family: lm3c (2), its "family" / "kinds" / "kind_name"): each is two int64 words (family, handle) the
    runtime adopts as a model of the class the core answers for the handle (mojolearn_estimator_class), never of the
    calling estimator's class."""
    return [(k, o) for k, o in enumerate(m.get("outputs") or []) if o.get("kind") == "state"]


def header_lines(left, prefix):
    """The generated file's header list of what is not offered, one line each, behind `prefix` (the comment mark)."""
    if not left:
        return []
    lines = ["%s NOT OFFERED IN THIS PASS (tools/ops/adapter_templates/offer.py; the manifest lists them):" % prefix]
    for est, method, reason in left:
        lines.append("%s   %s%s: %s" % (prefix, est, "." + method if method else "", reason.replace("\n", " ")))
    return lines
