# SPDX-License-Identifier: Apache-2.0
"""THE CALL PLANS: the one language-neutral step from the manifest to what every adapter lays out (lane plans,
2026-12-07; docs/plans/ADAPTER_GENERATOR.md).

`build_plans(manifest, conformance, function_conformance)` reads capi/mojolearn_api.json ONCE and answers plain data
(dicts and lists, no text of any language): per estimator its construction (params in signature order with their kinds,
defaults, readings, held / dict-delivered values, named constructors), per method its call form, positional order,
inputs, array block, keywords, outputs and notices, per attribute its presented form; functions, constants, the core's
words and the verify tables likewise. A converted template is a RENDERER: it reads plans only (never the manifest) and
writes its language's syntax; its differences from the other languages are DATA in its own small rule tables (the
`rules` dict handed to `method_left_reason` / `estimator_left_reason`), so a difference between adapters is visible in
one place. Every key of a plan is always present (a manifest of fewer keys gives the defaults the templates read with).

The rules first in this file (down to `header_lines`) are the ones every template read from offer.py before this lane (offer.py is now a shim
re-exporting them for the templates not yet converted).

WHAT AN ADAPTER OFFERS IN THIS PASS (spec docs/plans/SCHEMA_READER_SPEC.md 3.2 step 5; lane SCHEMA-GEN).

Shared by every template so the languages offer the same set: an estimator the C path does not serve (estimator
`c_pending`, or a family with no core route) is not offered; a method is not offered when it is `c_pending`
(C24 / C27), takes a scalar argument (steps / h / start / end: C23, Q4 open), takes no X (a y-only forecaster fit),
or takes an input the runtimes have no form for yet (classes, exog, lengths, a rank-3 X). Each generated file lists
what it leaves out, with the reason, in its header. No estimator, parameter or method name is written here: the
rules read the manifest only.
"""
# the functions that are the bodies of a class's methods: exported by no language (its module note); every template asks
# `plan.method_bodies(its offered functions)`
from method_bodies import body_doc, method_bodies  # noqa: F401 (tools/ops is on the path, as for this package itself)

#: THE LIBRARY CHOICE (lane old-python-release, 2026-12-08): which core library an adapter loads or links. The rule
#: lives in ONE place, adapters/select/mojolearn_select.c, built beside the core libraries as a shared library (the
#: adapters that open the core at run time call `entry`) and as a program (the adapters that link the core when they
#: are built run `program <libdir>`); every adapter reads the same `columns_file` through it and computes nothing
#: itself. These are its words, for every template's generated texts and the adapters' docs.
COLUMN_CHOICE = {
    "selector_source": "adapters/select/mojolearn_select.c",
    "library": "libmojolearn_select",
    "entry": "mojolearn_select_library",
    "program": "mojolearn_select",
    "columns_file": "columns.json",
    "env": "MOJOLEARN_LIB_NAME",
    "rule": ("an explicit choice wins: the adapter's argument, else MOJOLEARN_LIB_NAME",
             "else the installed GPU library of MOJOLEARN_NUMERIC_MODE's mode (identical when unset), of "
             "MOJOLEARN_VENDOR's vendor when set (cpu: none), whose device is present (NVIDIA: the library of the device's "
             "compute capability, else the PTX library of the highest target at or below it; AMD: the library of the "
             "device's gfx architecture; "
             "Apple silicon: Metal, when the Mac's macOS is not older than the library's minimum and Metal starts)",
             "else the CPU library, mojolearn_core, with one message when an installed Metal library cannot run on this "
             "Mac",
             "else an error: a GPU library is installed, its device is absent, and no CPU library is installed"),
    # which form each language asks, and the file that asks it (tools/tests/test_select_choice.py reads both)
    "at_run_time": {"python": "python_capi/mojolearn_capi/_runtime.py", "r": "r/mojolearn/R/library.R",
                    "julia": "julia/Mojolearn.jl/src/runtime.jl", "lean": "lean/c/mojolearn_lean.c",
                    "matlab": "matlab/mojolearn/private/mojolearn_mex.c"},
    # THE MESSAGE of a fall-back to the CPU library: the run-time adapters ask `note_entry` once after the choice and say
    # its text with their language's own message call (standard error is not shown in the MATLAB desktop, an R GUI or a
    # notebook); the program form writes it to standard error itself
    "note_entry": "mojolearn_select_note",
    "says_with": {"python": "warnings.warn(", "r": "packageStartupMessage(", "julia": "@warn note",
                  "lean": "fprintf(stderr, ", "matlab": "mexWarnMsgIdAndTxt("},
    # (a C program links the library the program form names, as the Mojo adapter's do)
    "at_build_time": {"rust": "rust/mojolearn-sys/build.rs", "go": "go/mojolearn/mojolearn_env.sh",
                      "cpp": "cpp/cmake/mojolearn_target.cmake", "mojo": "src/mojo_api/LINKING.md"},
}

#: THE TABLE X (lane forms-c, 2026-12-08; capi/mojolearn_core.h MOJOLEARN_X_TABLE, core/admission_table.mojo): an X
#: whose columns are not all numbers travels as ONE borrowed mojolearn_table of column pieces, passed where x goes
#: with MOJOLEARN_X_TABLE in x_dtype (a method plan's `x_table`). Every adapter takes its language's natural table
#: (`natural`) and lends its column storage by pointer: numbers as a strided rank-1 descriptor, fixed-width text by
#: its cells' address, codes by their buffer with their categories as pieces; only a language's own cells (text
#: objects, missing markers) are laid out ONCE as tag + word + UTF-8 text (CELLS). No adapter encodes, sorts, hashes,
#: parses or shifts a value or a code: the core keys the categories (the estimator's family in `families` reads them;
#: any other refuses a text column in words). LIFETIME: every piece is lent for the one call; the adapter keeps its
#: column objects and the cells it laid out alive until the call returns, and the core copies what a fitted model
#: keeps (the category map).
TABLE_FORM = {
    "families": ("GBDT",),
    # classes of another family that read text and categorical columns too (an imported CatBoost model's categorical
    # features: core/schema/explain.json ImportedTreeModel); the one table `text_x` reads, never a name in a rule
    "classes": ("ImportedTreeModel",),
    "x_dtype_word": "X_TABLE",
    "pieces": ("COLUMN_NUMBERS", "COLUMN_CELLS", "COLUMN_FIXED_TEXT", "COLUMN_ARROW", "COLUMN_CODES"),
    # a CODES piece's flags: MOJOLEARN_COLUMN_ONE_BASED for codes that count from 1 (R's factor, Julia's refs)
    "codes_one_based": "COLUMN_ONE_BASED",
    "natural": {
        "python": "a pandas DataFrame (text, category, Arrow-backed columns), a pyarrow Table / RecordBatch, a 2-D "
                  "NumPy object / U / S array, or a list of rows with text cells",
        "go": "a *mojolearn.Table of TableColumns (NumbersColumn, TextsColumn, Categorical, CategoricalOneBased)",
        "rust": "a mojolearn::Table of Column values (an enum of column vectors: numbers, texts, codes)",
        "cpp": "a mojolearn::Table of Column values (a std::variant of column vectors: numbers, texts, codes)",
        "julia": "a NamedTuple of column vectors (Tables.jl's column table shape; no dependency added): numbers, "
                 "AbstractString / missing, a CategoricalArray by its refs and levels",
        "r": "a data.frame (a tibble or data.table too): numeric, integer and logical columns as numbers (integer and "
             "logical as R's own int32 with MOJOLEARN_STRIDED_INT_NA: the core reads R's NA as NaN), character "
             "columns as text cells, factors by their codes (MOJOLEARN_COLUMN_ONE_BASED) and levels",
        "matlab": "a table: numeric and logical variables as numbers, cellstr and string variables as text cells, "
                  "categorical variables by their codes from 1 (MOJOLEARN_COLUMN_ONE_BASED) and categories",
        "mojo": "a mojolearn Table struct of typed columns (numbers, texts, codes)",
        "lean": "a Mojolearn.Table structure of typed columns (numbers, texts, codes)",
    },
}

# inputs a runtime passes as arrays of the call: X (rank 2; absent for an X-less method), y, sample_weight
RUNTIME_INPUTS = {"X", "y", "sample_weight"}
#: inputs a runtime passes as ARRAY-VALUED METHOD KEYWORDS of the call (W2 decision (m): exog, lengths and
#: partial_fit's classes travel as named values of MOJOLEARN_VALUE_ARRAY / _INTEGERS / _TEXTS under the input's name)
KEYWORD_INPUTS = {"exog", "lengths", "classes"}
#: THE VALUE WORD of each keyword input, the one table every runtime packs it by (adapters4, difference 7 closed:
#: partial_fit's `classes` whole numbers exact as INTEGERS, other numbers an ARRAY, texts TEXTS; before, MATLAB and R
#: said "array|list" for classes, so a class above 2^53 lost its last bits there)
KEYWORD_INPUT_WORDS = {"exog": "array", "lengths": "integers|array", "classes": "integers|array"}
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
        # top-level check FUNCTION with the estimator first (recipe/check_entry.mojo, the core's check driver; it serves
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
    if x is not None and x["shape"] and x["shape"].count(",") not in (1, 2):
        # (adapters4, difference 6: a rank-3 X travels as rows x (t * f) with MOJOLEARN_X_STEPS(t) in every runtime
        # with the steps word, OFFER_RULES "x_commas")
        return "takes X of shape %s: the runtime passes a matrix or a rank-3 array" % x["shape"]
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
    "BpeTokenizer.from_files" makes a BpeTokenizer), or None: a template emits it as the class's static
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
    # (w470, 2026-12-17: the private-twin rule, "an alias of X (a private Python twin, spec C9 / Q3)", went with its
    # only users HostStandardScaler and HostMinMaxScaler; gen_member_schema.py resolve_aliases refuses a private alias)
    if not e.get("routed", True):
        return "its family has no core route yet"
    if e.get("c_pending"):
        # (restored 2026-12-21: commit 1b8b6c211a removed this rule with the alias lines beside it by mistake)
        return "C path: %s" % e["c_pending"]
    if e.get("role") in ("spec", "splitter"):
        # pass 3 (docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1): a SPEC value has no fit; it is made by name and passed to
        # another estimator's ESTIMATOR parameter, so its constructor is offered
        return None
    if e.get("predict_only") or e.get("constructs"):
        # lane wire-gen (misc-a W-PREDICT-ONLY; C56): a class with no fit (HostForest, HostGBDT, ImportedTreeModel:
        # made from a saved model's fields) and a named constructor ("<Class>.<method>": a static constructor of
        # <Class>, `constructor_of`) are offered without a fit
        return None
    if any(method_plan(m)["rich"] for m in e["methods"]) and not any(m["name"] == "fit" for m in e["methods"]):
        # lane wire-gen (C59): a family whose methods are typed core admissions (ops.Session, a block, a tokenizer)
        # has no fit of its own; adapters4 (difference 1): any method of the rich form (an admit one is), as
        # OFFER_RULES "fitless" "rich" reads it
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
    the function cases' `cases[].values`, the X records of capi/tests/conformance.d), or (None, reason) as
    `stated_value`."""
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
    held_arrays: LanguageModelTrainer(parameters={name: array})): the value is sent as None at NEW, then the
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


def held_by(a):
    """HELD BY ANOTHER OBJECT (adapters4, genfix4 G4-2: GradScaler.step's `params`): the name of the estimator param of
    the method whose object's HELD arrays (`held_arrays`: the optimizer's own params) this array is, or None. The
    adapter passes that object's kept arrays here, first in the block, then the caller's arrays; the param is still
    sent as its estimator handle. No argument of the caller's (as a "held" array)."""
    v = a.get("held_by")
    return v if isinstance(v, str) and v else None


def hidden(m):
    """True for a method the adapter calls itself (nn2b2 W2 "python_hidden": bind_params, an ImportedProgram's io): no
    public method in any language; a template lays it out privately (Python `_name`, C++ private, Go lower case, ...)
    so its own code (held arrays, attributes built from it) can call it."""
    return bool(m.get("python_hidden"))


def tuple_texts(p):
    """True for a keyword whose value is a list of tuples (nn1b W4, manifest "tuple_items": [item types]): sent as ONE
    nested value, a list of tuples (an int in decimal where the language's type takes texts only), which the core
    reads."""
    return isinstance(p.get("tuple_items"), list)


#: the items a list param may state (gen_member_schema.LIST_ITEMS, the one list; restated for the templates, which
#: import nothing of the generator)
LIST_ITEMS = ("number", "text", "integer_lists", "any")


class ListItemsMissing(Exception):
    """A list param of the manifest that states no items: generation FAILS (not a ValueError, which a template's
    caller turns into a LEFT line): the manifest is regenerated, never the param typed by guess or left out."""


class RequiredParamOmitted(Exception):
    """A typed method that leaves out a REQUIRED parameter (2026-12-17): generation FAILS in words (not a ValueError,
    which a template's caller turns into a LEFT line). A required parameter a typed method cannot take cannot be given
    at all from that language (tokenizer.encode_batch had no `texts` in Mojo), so the method would only ever be
    refused by the core: the template gives the parameter a form (its items' type, a Value), never drops it."""


def check_required_given(language, where, params, given):
    """THE ONE CHECK OF EVERY TYPED TEMPLATE (Go, Mojo, C++, Rust, Lean, Julia): every required parameter of `params`
    (a method's or a function's) is among `given`, the names the typed method takes (positionally, as a keyword, an
    option or a struct field). A parameter New or the call fills itself (held / named arrays, a function's dst_of, a
    C-only one an adapter derives) is not the caller's and is not asked for. Raises RequiredParamOmitted naming each."""
    missing = [p["name"] for p in params or []
               if p.get("required") and p["name"] not in given
               and p.get("reading") not in ("named_arrays", "held_arrays") and not p.get("dst_of")
               and not p.get("adapter_filled") and not p.get("c_added")]
    if missing:
        raise RequiredParamOmitted("%s template: %s leaves out its required parameter(s) %s: give each a form of "
                                   "this language (its items' type, a Value), never drop it" % (
                                       language, where, ", ".join(missing)))


def list_items(p):
    """(2026-12-17) What the items of a list param are: its manifest "items" (one of LIST_ITEMS) when its one value
    type besides None is "list" and no other key states them (tensor ids, byte strings, tuples), else None. A list
    param of the manifest without them fails here in words (the schema generator refuses it, so only a stale manifest
    reaches this): no template types a list by guess."""
    parts = set(str(p.get("value", "")).split("|")) - {"None"}
    # (the schema generator's list_items_owned: tensor ids, byte strings, tuples, an array block's or held / named
    # arrays, a value kept as given state their items otherwise)
    if (parts != {"list"} or p.get("reading") in ("tensor", "held_arrays", "named_arrays") or p.get("bytes")
            or tuple_texts(p) or p.get("array_block") or p.get("named_value")):
        return None
    if p.get("items") not in LIST_ITEMS:
        raise ListItemsMissing("plan: list param %s states no items (one of %s): regenerate capi/mojolearn_api.json "
                               "with tools/ops/gen_member_schema.py" % (p.get("name"), ", ".join(LIST_ITEMS)))
    return p["items"]


def attribute_answer(a):
    """How an attribute is answered without a plain C read (lane integ2 / wire-gen2 forms), or None (a plain read):
    "class_value" (nn2b2 W2: the class's constant, the manifest's text: a schedule's config kind), "param" (nn2b2 W2:
    the construction value, get_params()[name]: the record), "none_sentinel" (lack-b2 W9: this integer read is the
    language's None; an empty array is None). The adapter computes nothing: a comparison of the value read with the
    manifest's sentinel, or a lookup of its own record. ("none_negative" is the core's: core/member_schema_run.mojo
    answers a negative word as a None read, which every runtime already reads as its None. Lane thin7-core: the
    "dict_keys" dict is the core's "mapping" container, read nested: `core_nested`.)"""
    if "class_value" in a:
        return "class_value"
    if a.get("param"):
        return "param"
    if "none_sentinel" in a:
        return "none_sentinel"
    return None


#: THE CORE FORMS (lane adapters-thin, 2026-12-09; Andrew: "things that can be in core to reduce the thin adapters
#: should be in core"; capi/mojolearn_core.h ABI 15, "Lane adapters-thin"). What every adapter's hand-written runtime
#: and template USED to decide is answered by the core; an adapter loads the library, converts its containers to C
#: descriptors, makes one call and wraps the result. Each adapter keeps exactly these readers and no other:
#:   ONE NESTED RESULT READER: mojolearn_result_read (lane fields-form, ONE call: the form words, the public fields'
#:     directory, then the '@' form fields' ("@nesting", "@handles", "@present", ...) after them: no '@' or notices
#:     filter in any adapter, each listed field copied from its stored bytes; mojolearn_estimator_present_read /
#:     _get_params_read the answer and its read in one call) + the "@nesting" grammar (result_store.mojo): a
#:     VALUE form is the one field itself, FIELDS a mapping (dotted names nested), a nested path a LIST / TUPLE.
#:     Every container, list answer, nested_result method and split function output arrives this way.
#:   CONTAINER ATTRIBUTES (`core_nested`): mojolearn_estimator_attribute_form answers MOJOLEARN_PRESENT_RESULT 9; read
#:     with mojolearn_estimator_result + the nested reader. The core writes each item in its stated type, the rows'
#:     width and a CSR's shape. No adapter casts, pairs, zips or squares anything.
#:   THE LIST FORM (`list_form`): a method whose fit may have several outputs asks mojolearn_member_output_form; form[7]
#:     MOJOLEARN_CALL_FORM_LIST means a RESULT call (n_dst 0) whose answer is a LIST of arrays. The dynamic languages
#:     (Python, Julia, R, MATLAB, Lean's Value) answer the list or the one array as the RESULT says; a typed language
#:     (C++, Rust, Go, Mojo) keeps its one-array method (the core refuses it for several outputs, in the core's words)
#:     and a companion `<method>_outputs` that always makes the RESULT call and answers the list (one item for one
#:     output). No adapter reads the counts attribute or cuts columns.
#:   FUNCTION OUTPUTS (`output_plan` "nested"): an output with "split_by" (cut by its sizes output, which leaves the
#:     public outputs: "sizes_of"), a "list" / "per_item" output ("<output>.<i>" fields, no "<list>_<name>_<i>"
#:     parsing) and a container output kept in the RESULT are read nested by name.
#:   VALUES IN: every construction / set_params ARRAY carries MOJOLEARN_VALUE_LENT (the core decides view or copy;
#:     `lent_params` is gone); a nested value is ONE TREE (folds included: the core recognises explicit folds;
#:     digest(value) is the TREE of the value, `tree_filled`); R and MATLAB or MOJOLEARN_VALUE_UNTYPED into a top-level
#:     FLOAT (`UNTYPED_LANGUAGES`); a rank-2 y is MOJOLEARN_LAYOUT_Y_MATRIX for the fit AND the sizing ask; a rank-3 X
#:     is ONE strided descriptor of rank 3 (no adapter computes MOJOLEARN_X_STEPS); a grid, a dict of arrays and a
#:     named estimator list are sent as the caller gave them (the core decides the single-dict grid, the counts of a
#:     delivered dict and the all-or-none names, in its words).
#:   POSITIONS AND LABELS (Andrew, 2026-12-09, decided items 3, 4; lane thin6-core; core/index_base.mojo): a method
#:     whose output role is "cluster_labels" answers the core's cluster ids, 0-based, in every language: the role is
#:     a description only (its docstring words, C++'s method literal), never a reason to add a base. A position (the
#:     schema's "positions") is written in the state's index base by the C library; "no position" is -1 in every
#:     language and base. No template or runtime adds 1 to a label or maps -1 to NA / nothing / 0 / NaN.
#: What stays in an adapter is GLUE: loading, error mapping, descriptors, packing scalars and trees, lifetime, locks,
#: notices reading, its language's types.
CORE_CONTAINERS = ("tuple", "list", "csr",
                   # lane thin4-core (D1 e): the core writes these nested too (core/member_container_result.mojo
                   # `_python_forms`): one mapping of a list read, a tuple of tuples, a tuple of rows
                   "named", "ragged", "rows_tuple",  # ("records", a mapping per row, retired: audit w540-p4a)
                   # lane thin7-core (item 1; was "dict_keys", each adapter's map): a vector read as one mapping over
                   # its item keys, each item typed by the core ("item_types_of": a param's int-ness)
                   "mapping",
                   # audit core-asks (item 3): {label: the read} over another attribute's label VALUES
                   # (LogisticRegressionCV.scores_, SCHEMA_CONTAINER_LABELS_DICT), its keys THE KEY SEGMENTS: every
                   # language reads the core's ONE answer, a mapping in its own map type (the typed languages' nested
                   # reader too; was their plain table while Python, Julia and Lean answered the map)
                   "labels_dict")
#: (Deleted, lane core-asks item 3: PYTHON_CONTAINERS, ("labels_dict",). The core answers LogisticRegressionCV.scores_
#: as {label: the read} itself, its label keys written as THE KEY SEGMENTS: core/member_container_result.mojo
#: `_labels_dict`, SCHEMA_CONTAINER_LABELS_DICT.)
#: The languages whose numbers are untyped doubles: each ors MOJOLEARN_VALUE_UNTYPED (1024) into every top-level FLOAT
#: value it sends by name, and the core applies their int-or-float rule (capi/mojolearn_core.h). (Inside a TREE each
#: keeps its own reading: open decision 3 of adapters-dedup-PLAN.md.)
UNTYPED_LANGUAGES = ("r", "matlab")
VALUE_UNTYPED = 1024
#: MOJOLEARN_CALL_FORM_LIST (capi/mojolearn_core.h): form[7] of mojolearn_member_output_form for a list answer
CALL_FORM_LIST = 2
#: MOJOLEARN_PRESENT_RESULT: mojolearn_estimator_attribute_form's kind of a container attribute
PRESENT_RESULT = 9
#: MOJOLEARN_RESULT_FORM_CSR: a RESULT holding one sparse matrix (data, indices, indptr, shape)
RESULT_FORM_CSR = 5

#: lane leftovers-b (wave 6, "every Python-only key given its form in the other nine adapters or marked
#: language-specific"): the manifest keys only the Python template reads, each with the reason no other language
#: renders it. Every one presents the C form in an object of the old Python package (a NumPy shape rule, a Python
#: type, a dict / namespace / tuple, Python's None or bool, `self`, **kwargs); the C form each other adapter answers
#: is the same values, documented in its own README. A manifest key read by no template of a language and not listed
#: here is a gap (tools/tests/test_gen_plan.py `test_python_only_keys_are_marked`). Keys whose meaning is not Python's
#: are rendered by every adapter (x_rank4, fit_keywords_of, containers, split_by / split_ends,
#: state_family, handle_family / given_param, bool_outputs, named_value, bools_mask, positions) or read by the core
#: itself (spelling_of: core/member_schema_run.mojo `_given_spelling`).
PYTHON_ONLY_KEYS = {
    # estimator keys
    "sklearn_tags": "scikit-learn's tag protocol (__sklearn_tags__) of the class",
    "sklearn_tags_when": "scikit-learn's tags that depend on a parameter's value (__sklearn_tags__)",
    # method keys
    "python_answer": "Python's answer object of a call (self for chaining, None, a dict, a SimpleNamespace, a NumPy "
                     "array shaped by the shape field, a tuple of tuples, a node object, (y, key), a lazy iterator "
                     "of (step, item), the answer with named fitted attributes as one tuple); other languages read the RESULT's named fields",
    # (lane thin4-core D1 a: x_vector_row / x_vector_column / x_any_rank / x_lead_rows moved to CORE_READ_KEYS)
    "y_structured": "NumPy's structured (event, time) array (scikit-survival's Surv); no other language has the type",
    # (lane adapter-split-key: "python_split_by" is gone; its cut is the method key "split_by_attribute", rendered by
    # every adapter: plan `split_by_attribute`)
    # param keys
    "callable_by_name": "a Python function object given where the C value is its name",
    "type_as_name": "a Python class / NumPy dtype object given where the C value is its name",
    "tree_value": "a Python tuple / list / dict given where the C value is one TREE (MATLAB's struct also reads it)",
    "item_text": "Python's bool is an int: the refusal of a bool or non-number tuple item needs the Python types the "
                 "C NUMBERS value no longer carries",
    "python_var_kwargs": "Python's **name for a dict parameter",
    # attribute keys
    # (lane thin4-core D1 d: "split_fields" moved to CORE_READ_KEYS; lane thin7-core: "item_shapes_from" too)
    # (lane thin4-core D1 e: "item_keys" moved to CORE_READ_KEYS: the core writes records / named)
    # third adapter pass merge (2026-12-10): the core answers a function's state outputs as (family, handle) rows
    # (rows 16-17); Julia, R, Go and Rust read the rows and no longer read this key; Python, C++, Lean, MATLAB and
    # Mojo still read it to know WHICH outputs are states (no decision: the family and handle are the core's)
    "state_family": "names the outputs that are states (their family column is the core's, answered as rows); read "
                    "by Python, C++, Lean, MATLAB and Mojo as a marker only",
    # thin-core audit (test_python_only_keys_are_marked, 2026-12-09): a dict KEYED by another attribute's values is a
    # presentation of two core reads, not a decision: the core answers both reads (the states / the table, and the
    # key attribute) in one order, and nothing is computed from them
    "keys_from": "a dict keyed by another attribute's values: the core's ragged parameter_shapes and labels_dict "
                 "scores_ (both answered nested by the core for every language: audit core-asks) and the keyed-states "
                 "dict (fitters_ by causes_); Go, R and "
                 "MATLAB build the same map from the same two core reads, and Julia, Rust, C++, Lean and Mojo answer "
                 "the two reads themselves (fitters_ as the core's list of states in causes_' order)",
    # function keys
    "python_kwargs_to": "Python's **kwds made into the C-only estimator parameter (others give the estimator)",
    "returns_param": "Python returns the estimator it was given (the C call fits it in place; others hold it)",
    "python_in_place": "Python writes the answer back into the SciPy matrix or NumPy array given and returns nothing, as "
                       "scikit-learn does; every other language lends a sparse matrix read-only and returns the changed one",
    "python_second": "Python's (record, list of records) pair of a record and an output of rows (to_tree's rd=True); every "
                     "other language reads the rows as the output they are",
    "python_carry": "Python's list of pairs that SciPy changes in place (lgmres' outer_v, gcrotmk's CU); every other language "
                    "gives the vectors and their images as rows and reads what is left as outputs",
    "python_grows": "Python's add_points / add_halfspaces and close on a result object; every other language calls the function "
                    "again with the points of the answer and the ones added",
    "python_frame": "a data frame in the place of the column names and dtypes, which are read from it: Python, R, MATLAB "
                    "and Julia, whose users hold tables; the others give the names and dtypes",
    "python_result": "Python's dict / SimpleNamespace of the RESULT's fields",
    "python_zip": "Python's list of tuples of the outputs' items",
    "python_gather": "Python's tuple with several outputs as one dict or object, as SciPy's (fmin_l_bfgs_b's d, brentq's "
                     "RootResults); every other language reads the outputs by name",
    "python_masked": "Python's numpy.ma.MaskedArray of an output and its mask, as scipy.stats.mstats answers; every other "
                     "language reads the two outputs by name",
    "undefined_returns": "Python returns the caller's own object when the core answers undefined (NaN); a typed "
                         "language returns the NaN",
    "python_dict_data": "Python's dict of arrays, one call per key",
    "python_bunch": "scipy's tuple-bunch result object",
    "python_class": "the estimator object Python answers for a JSON answer (others construct it from the fields)",
    # lane owed-py (the old package's return forms)
    "python_kept": "Python's tuple of outputs that keeps the call's RESULT alive (lu_factor's pair); other languages "
                   "free the RESULT when the call returns and pass lu_factor's outputs lu, piv, a and pair to "
                   "lu_solve by name",
    "python_unpack": "Python's plain (lu, piv) tuple given as lu_solve's lu_and_piv; other languages pass the arrays "
                     "lu and piv by name",
    # lane w1437
    "python_holds": "Python's result object that owns the call's RESULT (splu's SuperLU); other languages free the RESULT when "
                    "the call returns and hold its fields",
    "python_held": "Python's result object given back as its RESULT handle (splu_solve's factor); other languages solve from the "
                   "fields L, U, perm_r and perm_c",
    # lane w813
    "python_given": "SciPy's value object given as an argument (minimize's constraints=NonlinearConstraint(...), "
                    "hess=BFGS(...)), or a word in the place of an array (gausspulse's t='cutoff'), laid out as the params "
                    "that say the same; other languages pass those by name",
    "python_object_field": "Python's result field that is an object made from the call's arguments and outputs (solve_ivp's "
                           "sol); other languages make the object (OdeSolution) from the output ts themselves",
    "core_unknown": "Python's **kwargs sent for the core to refuse in its words; a typed language has no unknown "
                    "keyword to send",
    # function output keys
    "python_in": "the output's place in Python's nested dict",
    # (lane thin6-core, item 1: "python_fields" moved to CORE_READ_KEYS: the core answers the mapping by name)
    "python_namedtuple": "Python's named tuple of a fixed-length output's values (scipy's ConfidenceInterval)",
    "python_one": "Python's one object for a state output of one row (host_model's model); other languages read the "
                  "state rows as every state output",
    "python_hidden": "an output Python's answer leaves out (solve's singular: numpy returns x; the warning carries "
                     "it); other languages read the field",  # lane owed-py
    "none_when_result": "Python's None for a result word value (others read the word)",
    "result_word": "the output whose word Python's None reads",
    # (lane thin6-core, item 1: "python_nested" moved to CORE_READ_KEYS: the core answers the tuple of tuples)
    # function array keys
    "mask_of": "the array this one is the mask of (1: the value does not count): every language gives both by name; one whose "
               "own arrays say which values are missing (`array_masks`) also splits such an array into both: Python a "
               "numpy.ma.MaskedArray, R an NA, Julia a missing",
    "as_bytes": "Python's buffer protocol (any exporter's raw bytes)",
    "as_bytes_text": "Python's refusal words for an object that exports no buffer",
    # (lane last-py, core11 R7: "none_item_text" moved to CORE_READ_KEYS: the core refuses the None item in its words)
    "from_result": "a Python dict / result object passed back as an argument (others pass the field's array)",
    # an optimizer's / a schedule's load_state_dict
    "python_dict_flatten": "Python's ONE nested dict argument given as the C form's two values, its arrays by dotted "
                           "name and its numbers by dotted name; every other language passes those two values itself "
                           "(the named arrays and the dict of numbers)",
    # lane forms-c (today's additions, item 2)
    "python_shards": "Python's list of lists of shard arrays flattened into the C form's parts; every other "
                     "language passes the C form itself (the flat shard tensors and the counts param)",
    # lane deleted-api-audit (the old package's layout and spellings, bindings/mojolearn at e8b04101e1^)
    "also_modules": "Python's other import paths of one function or constant (the old package's submodules, "
                    "models.config.plan_for); every other language names it once, by its own path",
    "python_operators": "Python's operator spelling of a SPEC value (k1 + k2, k1 * k2 for the kernels); every other "
                        "language constructs the named Sum / Product itself",
    "python_one_alone": "Python takes one value alone for this ARRAY LIST of one item (SciPy's args=2.0 for args=(2.0,)); every "
                        "other language passes the list",
    "python_list": "Python takes this ARRAY LIST as ONE positional list (the old signature f(data, *, ...)), not as "
                   "*args; every other language passes the list as it always does",
    "python_value_object": "Python's == and hash() of an immutable SPEC record by its parameters (a config); other "
                           "languages compare the parameters they read back",
}


#: lane leftovers-b: keys some templates do not name because that language's RUNTIME carries the meaning from the
#: value itself (no per-entry text is needed), with the languages and the reason
RUNTIME_CARRIED_KEYS = {
    "given_param": ("r, lean", "the result directory marks borrowed function outputs with @given.<output>; "
                              "the runtime returns the original keyword object"),
    "fit_keywords_of": ("julia, r", "every keyword of a Julia `kwargs...` / R `...` fit is sent by name; the core "
                                    "forwards the nested estimator's own and refuses the rest in its words"),
    "named_value": ("julia, r", "the runtime sends an integer vector as INTEGERS, a text vector as TEXTS and numbers "
                                "as ARRAY by the value's own type, which is what named_value keeps"),
    "bools_mask": ("go, rust, cpp, lean, mojo", "a boolean array is sent with MOJOLEARN_VALUE_BOOLS by the runtime's "
                                                "own Bools / bools value (no per-param text)"),
    # audit owed-py (lane owed-py's schema "entry_omits", capi/mojolearn_core.h THE SIZING CALL): Python reads
    # "@present" only for a function with such an output (care: one probe per call of it); every other runtime reads
    # "@present" on each call that kept a RESULT, so it needs no per-output text
    "entry_omits": ("julia, r, go, rust, cpp, matlab, lean, mojo",
                    "the runtime reads the RESULT's \"@present\" on every call that kept a RESULT (an entry-omitted "
                    "output is 0 there, absent) and reads an entry-made output (sized rank -1, dtype -1 too) from the "
                    "RESULT by name"),
}


#: lane thin4-core (D1 a): the method keys of an x form (SchemaMethod.x_vector), read by the core; a template marks
#: the slot that sizes its dst through mojolearn_member_output_form_x and does nothing else with them
X_FORM_KEYS = ("x_vector_row", "x_vector_column", "x_any_rank", "x_lead_rows")


#: lane adapters-thin: manifest keys NO template reads any more, because the core applies them (THE CORE FORMS above);
#: each with where the core reads it. A template that names one again is deciding what the core decides.
CORE_READ_KEYS = {
    # lane thin7-core (item 1): each list item in the shape the named list holds (SchemaAttribute.item_shapes_at)
    "item_shapes_from": "core/member_schema_run.mojo `schema_attribute_item_shape`: each item's presented shape",
    "split_by_attribute": "core/member_host_door.mojo: the list form of a several-output fit (CALL_FORM_LIST)",
    "split_by": "core/function_call.mojo: a function output cut by its sizes output into '<output>.<j>' fields",
    "split_ends": "core/function_call.mojo: the sizes output holds ends (or CSR offsets)",
    "split_minus": "core/function_call.mojo: each size less this count",
    "container": "core/member_container_result.mojo: tuple / list / csr written nested in the attribute's RESULT",
    "container_rows": "core/member_container_result.mojo: one container per row",
    "item_types": "core/member_container_result.mojo: each item written in its stated type",
    "width": "core/member_container_result.mojo: the rows' width (else the read's columns, else pairs)",
    "csr_shape": "core/member_container_result.mojo: the CSR record's shape from the named attributes",
    "lent": "capi `_c_named_into`: every construction ARRAY may be LENT; the core decides view or copy",
    "nested_result": "core/member_host_door.mojo: a nested_result RESULT answered by dotted names",
    "adapter_filled": "core/runtime_digest_value.mojo: digest's TREE (`tree_filled`); y_ndim stays the adapter's",
    # lane thin4-core (D1 a): THE X FORMS, SchemaMethod.x_vector: X goes as the caller holds it (any rank, its strided
    # descriptor), the core takes it in the method's form and answers in X's terms (mojolearn_member_output_form_x for
    # a dst; the RESULT laid out by the core). A template only marks the slot that sizes through the _x entry
    "x_vector_row": "capi `_strided_in` / `_x_form_rows`: a vector X as one row; one value answered as a scalar",
    "x_vector_column": "capi `_strided_in` / `_x_form_rows`: a vector (or a number) as one column, answered in X's rank",
    "x_any_rank": "capi `_strided_in` / `_x_form_rows`: X's values as one column, the answer in X's shape",
    "x_lead_rows": "capi `_strided_in` / `_x_form_rows`: X (..., d) as its leading rows, the answer in X's shape",
    # lane thin4-core (D1 f): a RESULT output the core answers from the class's constant or a construction parameter
    "given": "core/member_host_door.mojo `_given_field` (SchemaMethod.out_given_*)",
    "item_keys": "core/member_container_result.mojo `_python_forms`: a records / named container's keys",
    # lane thin4-core (D1 d / g): the cut by counts (core/member_result.mojo `member_result_cut_by`)
    "split_fields": "capi mojolearn_estimator_result: a RESULT attribute's values cut by its lengths into the list",
    "python_ragged_output": "core/member_host_door.mojo: a method's values cut by its per-row counts into the list of "
                            "tuples (SchemaMethod.cut_values / cut_counts)",
    # lane thin6-core (item 1): a function output's forms the core answers nested (manifest "core_nested")
    "python_fields": "core/function_call.mojo `_contain_outputs`: a fixed-length output as a mapping by these names",
    "python_nested": "core/function_call.mojo `_contain_outputs`: a split output's parts as a tuple of tuples",
    # lane core11 (R7 / items 2, 3; marked by lane last-py): refused or answered by the core, read by no template
    "none_item_text": "core/function_call.mojo `function_list_none_items`: an ARRAY LIST's item given as no array "
                      "(NULL data: Python's None) refused by the core in these words",
    "digest": "core/function_call.mojo `_digest_outputs` (core/function_digest.mojo): a TEXT output, the digest of "
              "the listed outputs, answered as one more field of the RESULT",
    "one_item_itself": "core/function_call.mojo `_nest_outputs`: a per_item list output given ONE unnamed item "
                       "answers that item itself, not a list of one",
}


#: lane forms-c (item 2): THE C WORDS added on 2026-12-08 that some adapter does not send, with the language and its
#: reason. Every adapter not named sends each word (capi/mojolearn_core.h): MOJOLEARN_LAYOUT_Y_MATRIX exactly for a
#: matrix y (MOJOLEARN_INPUT_Y_VECTOR's DataConversionWarning), MOJOLEARN_CALL_NOTICES on a whole fit, notice
#: categories 4 .. 7, a model load's warnings read once, MOJOLEARN_SPARSE_COUNTED with the three counts, the table X
#: (TABLE_FORM), and (Julia, R) the index base 1. The device array (MOJOLEARN_LAYOUT_DEVICE) is a framework's: Python's
#: run_torch and mojolearn.adapters.max.run send it; no other language has a framework device tensor to lend.
C_WORD_REASONS = {
    "LAYOUT_Y_MATRIX": {
        "matlab": "MATLAB has no rank-1 array: an n x 1 y is MATLAB's vector, so no y is ever a column-vector matrix",
    },
    "SPARSE_COUNTED": {
        "cpp": "mojolearn::SparseMatrix is a view of raw pointers and nnz: the arrays' lengths are the caller's "
               "contract, as the header states for a descriptor without the flag",
        "python": "sends MOJOLEARN_SPARSE_STRIDED_PARTS (core12): its parts are strided descriptors, which the core "
                  "counts from their extents (the core sets COUNTED on the descriptor it reads)",
    },
    "LAYOUT_DEVICE": {
        "julia, r, go, rust, cpp, matlab, mojo, lean": "no framework device tensor in the language's adapter",
    },
    # lane old-python-core r3 NA: R lends its integer and logical X (matrix, rank-3 array, table column) as int32 with
    # this flag; the others have no in-band integer NA
    "STRIDED_INT_NA": {
        "python, julia, go, rust, cpp, matlab, mojo, lean": "the language's integer arrays have no in-band NA value "
                                                             "(a missing integer is a mask or a float NaN), so every "
                                                             "int32 element is a number",
    },
}


def python_only_reason(key):
    """The reason `key` is rendered by the Python template alone (PYTHON_ONLY_KEYS) or carried by some languages'
    runtimes (RUNTIME_CARRIED_KEYS), or None for a key every adapter renders or the core reads."""
    if key in PYTHON_ONLY_KEYS:
        return PYTHON_ONLY_KEYS[key]
    if key in RUNTIME_CARRIED_KEYS:
        return RUNTIME_CARRIED_KEYS[key][1]
    if key in CORE_READ_KEYS:
        return CORE_READ_KEYS[key]
    return None


def position_outputs_by_function(plans):
    """Lane wiring-rows (verify-forms hand-over): {function name: the output names the manifest marks positions}. A
    1-based language's generated conformance test expects such an output's conformance values plus its index base
    (the core adds it: capi `_function_add_base`); a 0-based language's values stay as stated."""
    return {f.get("name", ""): set(f.get("position_outputs") or []) for f in plans.get("functions") or []}


def expected_values(values, name, positions, base):
    """A conformance expectation's values as a language of index base `base` reads them: `base` added to each value of
    an output marked positions (`positions`: the function's set), else as stated. Layout of the test only."""
    if base and name in positions:
        return [v + base if isinstance(v, (int, float)) and not isinstance(v, bool) else v for v in values]
    return list(values)


def core_nested(x):
    """True for an ATTRIBUTE the CORE answers as a nested RESULT (THE CORE FORMS above): a container attribute
    ("container" in CORE_CONTAINERS, not a state attribute: mojolearn_estimator_attribute_form answers
    MOJOLEARN_PRESENT_RESULT and mojolearn_estimator_result reads it); for an output plan (it carries "split_by" / "list"
    / "per_item"): a function output cut by its sizes output or a list output (`output_plan` "nested"), and (lane
    thin6-core, item 1) a function output the manifest marks "core_nested" (a tuple / list container, its rows, a split
    output's tuple parts, a fixed-length output's mapping: core/function_call.mojo `_contain_outputs`). The adapter
    reads it with its one nested RESULT reader; nothing else."""
    if x.get("split_by") or x.get("list") or x.get("per_item") or x.get("core_nested"):
        return True
    return x.get("container") in CORE_CONTAINERS and not x.get("state")


def output_container(o):
    """Always None (lane thin6-core, item 1; decided item 2: the core's container everywhere). An attribute's,
    a method output's (lane thin5-core D3) and now a FUNCTION output's container (causal's band tuple,
    model_selection's fold_sizes rows) are the core's: the manifest marks the output "core_nested" and every adapter
    reads it nested by name (`output_plan` "nested"). Kept, answering None, only until the language lanes delete their
    last callers (thin6-core RESULT "FOR THE LANGUAGE LANES"); a template that still reads a container from here
    wraps nothing."""
    return None


def keyed_states(a):
    """A state-valued attribute keyed by another attribute's values ("container": "dict", "keys_from": SurvivalX's
    fitters_ by causes_), or None: the RESULT of new states (mojolearn_estimator_result) zipped with the keys read, the
    one container an adapter still builds (its language's map from two reads)."""
    if a.get("container") == "dict" and a.get("state"):
        return a.get("keys_from")
    return None


def keyed_key(a, words):
    """The key type of a keyed state attribute's map (`keyed_states`) in a typed language: `words` its words for
    {"int", "str", "float"}, by the attribute's one stated item type (none: float). The one rule: Go and C++ each had
    their own, C++'s from the keys attribute's dtype (lane w712)."""
    items = list(a.get("item_types") or [])
    return words[items[0] if items else "float"]


# (Deleted, lane core-asks item 3: `python_container`, Python's own presentation of a "labels_dict" read; the core
# answers it, core/member_container_result.mojo `_labels_dict`. Recoverable at this commit's parent.)


def sparse_array(a):
    """True for a C54 array (or a function's array) that takes a SPARSE matrix (sparse W.5, contract A3.1 (c): the
    "dtypes" name "SPARSE"): the language's sparse matrix goes as a mojolearn_sparse descriptor whose dtype word carries
    MOJOLEARN_LAYOUT_SPARSE (1024); the core admits it (CSR / CSC / COO)."""
    return "SPARSE" in (a.get("dtypes") or [])


#: the dtype word flag of a sparse array entry (capi/mojolearn_core.h MOJOLEARN_LAYOUT_SPARSE)
LAYOUT_SPARSE = 1024


def tree_filled(f):
    """(source, structure param, items array) of a function whose one public argument travels as ONE TREE (lane
    adapters-thin, row 6: digest(value); the param marked "tree_structure"), or None. The generated wrapper sends an
    ARRAY argument as the source array itself (as before); any other value as the TREE of the value (the adapter's
    one tree packer, the leaf kinds MOJOLEARN_TREE_BYTES / _BIGINT / _RECORD / _OTHER included) under the structure
    param, the arrays inside it as the items list (an ARRAY node's word is its item index). The core writes the
    structure text (core/runtime_digest_value.mojo): no adapter encoder."""
    structure = next((p for p in f.get("params") or [] if p.get("tree_structure")), None)
    if structure is None:
        return None
    items = next((a["name"] for a in f.get("arrays") or [] if a.get("adapter_filled") and a.get("list")), None)
    return structure.get("adapter_filled"), structure["name"], items


#: lane adapters-thin (row 9): every ARRAY an adapter gives a construction or set_params carries MOJOLEARN_VALUE_LENT
#: (256) and the adapter holds the array object beside the handle; the core alone decides view or copy (the size
#: rule and the "keep": false params are its: capi/mojolearn_core.h). `lent_params` is deleted.
VALUE_LENT = 256


def state_outputs(m):
    """[(index, output)] of a method's outputs of kind "state" (C55; several from one call: nn1b W1 out_states; one of
    ANOTHER family: lm3c (2), its "family" / "kinds" / "kind_name"): each is two int64 words (family, handle) the
    runtime adopts as a model of the class the core answers for the handle (mojolearn_estimator_class), never of the
    calling estimator's class."""
    return [(k, o) for k, o in enumerate(m.get("outputs") or []) if o.get("kind") == "state"]


#: a notice category's word: Python's warning class name (manifest "notice_categories"), as a regular expression
CLASS_WORD = r"[A-Z][A-Za-z]*"


def error_kind_rows(stated):
    """[(class word, identifier)] of the manifest's error_identifiers, by class word: what each language's error type
    answers as its identifier for a refusal the ADAPTER words itself, whose class word is all it has ("INTERNAL" for a word
    that is not here). A refusal of the core carries its own."""
    return sorted((kind, name) for name, row in stated["error_identifiers"].items() for kind in row["kinds"])


def c_words_header(stated, generated_line, guard, prefix="ml", entries=None):
    """A generated C header of the manifest's words the hand-written C files (the MATLAB gateway, the Lean C file) read
    instead of tables of their own, each switch rendered by r_glue.word_function (the R glue's one word renderer):
    `<prefix>_vendor_word(code)` (vendor_codes), `<prefix>_device_name(code)` (device_codes), `<prefix>_mode_name(code)`
    (mode_codes; their "default" request words left out), each "unknown" for a code the manifest does not name;
    `<prefix>_category_name(code)` (notice_categories: a warning's Python class, "Warning" for a code it does not
    name: Python's base class); and `<prefix>_op_keeps_state(op)` (1 for an operation of its ops_keep_state: it changes
    no state of the model it is called on). `entries` (r_glue.adapter_entries: the core functions the C file calls):
    the macro ML_ENTRIES(X), one X(name) per function, which the C file expands to declare and resolve one typed pointer
    each at load. `generated_line`: the file's GENERATED line (a C comment)."""
    import re
    from adapter_templates import r_glue  # (the R glue's word renderer; imported here: r_glue imports nothing of plan)
    keep = sorted(stated["op_codes"][k] for k in stated["ops_keep_state"])
    out = ["/* SPDX-License-Identifier: Apache-2.0 */", generated_line,
           "/* The manifest's vendor, device, mode and warning words, the operations that change no state and the core",
           " * functions the C file calls (tools/ops/adapter_templates/plan.py `c_words_header`). */",
           "#ifndef %s" % guard, "#define %s" % guard, "", "#include <stdint.h>", ""]
    out += r_glue.word_function("%s_vendor_word" % prefix, stated["vendor_codes"], "vendor_codes")
    out.append("")
    out += r_glue.word_function("%s_device_name" % prefix, stated["device_codes"], "device_codes")
    out.append("")
    out += r_glue.word_function("%s_mode_name" % prefix, stated["mode_codes"], "mode_codes")
    out.append("")
    out += r_glue.word_function("%s_category_name" % prefix, stated["notice_categories"], "notice_categories",
                                default="Warning", word=re.compile(CLASS_WORD))
    out += ["", "static int %s_op_keeps_state(int64_t op) {" % prefix, "    switch (op) {"]
    out += ["        case %d:" % c for c in keep]
    out += ["            return 1;", "        default:", "            return 0;", "    }", "}", ""]
    if entries:
        out += ["/* the core functions the C file calls, in src/capi/mojolearn_core.h's order (r_glue.py",
                " * `adapter_entries`): the file declares one pointer typed by the header's own prototype per name and",
                " * resolves each ONCE at load */",
                "#define ML_ENTRIES(X) \\"]
        out += ["    X(%s)%s" % (name, " \\" if k < len(entries) - 1 else "") for k, name in enumerate(entries)]
        out.append("")
    out += ["#endif", ""]
    return "\n".join(out)


def header_lines(left, prefix):
    """The generated file's header list of what is not offered, one line each, behind `prefix` (the comment mark)."""
    if not left:
        return []
    lines = ["%s NOT OFFERED IN THIS PASS (tools/ops/adapter_templates/plan.py; the manifest lists them):" % prefix]
    for est, method, reason in left:
        lines.append("%s   %s%s: %s" % (prefix, est, "." + method if method else "", reason.replace("\n", " ")))
    return lines


# ---- lane plans (2026-12-07): THE CALL PLANS ---------------------------------------------------------------------------
#
# Every builder reads one manifest entry with .get and the default every template read it with, so a plan has every key
# and a renderer indexes it (plan["name"]) without a default of its own. Raw facts (names, docs, defaults, choice words)
# are carried as the manifest states them; DECISIONS (call form, positional order, array block order, keyword arrays,
# input aliases, held arrays, presented attribute forms, offer reasons, function positional order, rank codes) are made
# here once.

#: a function array's manifest "rank" as the C library's rank code (capi/mojolearn_core.h MOJOLEARN_FUNCTION_RANK_*):
#: any rank, rank 1 or 2, rank 2 or 3; a plain int rank is itself
RANK_ANY, RANK_1_OR_2, RANK_2_OR_3 = 13, 12, 14

#: the list words of an estimator-list parameter when the manifest states none
DEFAULT_LIST_WORDS = {"drop": -1, "passthrough": -2}

#: THE OFFER RULES of `method_left_reason` / `estimator_left_reason` as offer.method_reason / offer.estimator_reason
#: apply them (the Go, Rust, C++, R, Mojo and Python templates' reading). A language whose runtime has more forms
#: hands its own table (dict(OFFER_RULES, ...)): which inputs it passes, the words of the reason, which X ranks it
#: passes (as the shape's comma count), whether `check` is the top-level function, whether an admit method is judged by
#: its output kinds, which class is offered without a fit of its own ("fitless": "admit" a predict-only class, a named
#: constructor's class or a family whose methods include an admit method; "rich" the same with any method of the rich
#: form; None no such class).
OFFER_RULES = {
    "inputs": RUNTIME_INPUTS | KEYWORD_INPUTS,
    "input_word": "the runtime has no form for it in this pass",
    # (adapters4, difference 6 closed: a rank-3 X (n x t x f, MOJOLEARN_X_STEPS) is passed by every runtime that has
    # the steps word: Python, Julia, R, MATLAB, Go, C++, Rust; before, the shared reading passed a matrix only)
    "x_commas": (1, 2),
    "x_word": "the runtime passes a matrix or a rank-3 array",
    "check_is_function": True,
    "admit_kinds": True,
    # adapters4 (difference 1, closed): one rule for every language: a class with no fit is offered when it is
    # predict-only, a named constructor's, or a family with a method of the rich form (an admit method is one); before,
    # offer.py's reading took admit families only, Julia / R / Lean the rich ones, MATLAB none
    "fitless": "rich",
}


def rank_code(a):
    """The rank code of a function array (RANK_*): its "rank" when an int, a code for [1, 2] / [2, 3], else any."""
    r = a.get("rank")
    if isinstance(r, int) and not isinstance(r, bool):
        return r
    if isinstance(r, list):
        if sorted(r) == [1, 2]:
            return RANK_1_OR_2
        if sorted(r) == [2, 3]:
            return RANK_2_OR_3
    return RANK_ANY


def param_plan(p):
    """One construction / method / function value: its facts as the manifest states them (every key of the entry the
    plan does not decide passes through as stated)."""
    return _over(p, {
        "name": p.get("name", ""),
        "doc": p.get("doc", ""),
        "value": p.get("value", ""),
        "required": bool(p.get("required")),
        # (a plan of a plan is that plan: a word that is None states no number)
        "has_default_number": p.get("default_number") is not None,
        "default_number": p.get("default_number"),
        "default": p.get("default"),
        "reading": p.get("reading"),
        "array_block": bool(p.get("array_block")),
        "keyword_only": bool(p.get("keyword_only")),
        "dst_of": p.get("dst_of"),
        "lent": bool(p.get("lent")),
        "delivered_by": p.get("delivered_by"),
        "adapter_filled": p.get("adapter_filled"),
        "choices": p.get("choices"),
        "positions": bool(p.get("positions")),
        "json_text": bool(p.get("json_text")),
        "python_dict_lift": p.get("python_dict_lift"),
        # the value may be structured (an array, a tuple / list, a dict): read by its declared type
        "structured": any(s in p.get("value", "").split("|") for s in STRUCTURED_VALUES),
        "tree": p.get("reading") == "param_grid" or bool(p.get("json_text")),
        "has_length": "length" in p,
        "length": p.get("length"),
        "list": bool(p.get("list")),
        # byte strings ALONE (a vocabulary's tokens, a checkpoint's bytes): the typed languages' own argument type. A
        # parameter that also takes a text or a model (lane w965: import_model's source, a file, its bytes or a graph)
        # keeps the open form its union has, whose byte strings are the runtime's Value of them
        "bytes": bool(p.get("bytes")) and not set(p.get("value", "").split("|")) & {"str", "estimator"},
        "tuple_texts": tuple_texts(p),
        "tuple_items_given": bool(p.get("tuple_items")),
        # (2026-12-17) a list's items (gen_member_schema.LIST_ITEMS: "number", "text", "integer_lists", "any"; None
        # for a value that is not a list alone): the typed languages' argument type (list_items)
        "items": list_items(p),
        # lane parity-wiring (round 2): an array param the core keeps as a named value (INTEGERS / ARRAY / TEXTS, as
        # the language's list holds it: ints exact, numbers, texts); every runtime's value encoder sends it as such
        "named_value": bool(p.get("named_value")),
        # lane wiring-rows (parity-main G06 W-G06-1): a param that tells a boolean mask from integer indices; every
        # runtime's value encoder sends its language's bool array as INTEGERS | MOJOLEARN_VALUE_BOOLS and an integer
        # array as INTEGERS (exact), never the float64 ARRAY (the core reads which it is)
        "bools_mask": bool(p.get("bools_mask")),
    })


def own_language(p, language):
    """THE DEFAULT THAT IS THE CALLER'S OWN LANGUAGE (the schema's "adapter_language" on a parameter: `language` of
    catalog.describe and catalog.example): `language`, the asking template's name in the catalog, for a value with the mark, else
    None. The core has no such default (it knows no language): the wrapper shows this one and, where the caller gives none, sends it."""
    return language if p.get("adapter_language") else None


def _over(raw, planned):
    """A plan entry: the manifest entry's keys as stated (the facts no rule decides pass through), the plan's keys over
    them. A renderer reads the plan's keys; a key the plan also sets is the plan's (normalized: a flag a bool, a list
    a list, a name "" when absent)."""
    out = dict(raw)
    out.update(planned)
    return out


#: lane core9: the manifest's "python_ragged" of a label-set method (MultiLabelBinarizer) and the dtypes its "y" items
#: take (numbers as given, or TEXT; core/member_call_forms.mojo member_call_label_sets)
LABEL_SETS_RAGGED = {"y": {"counts": "X", "values": "y"}}
LABEL_SETS_DTYPES = ("F32", "F64", "I32", "I64", "TEXT")


def array_plan(a):
    """One C54 array of a method's block (or a function's array): `block_dtypes` the dtypes the block states for it (an
    array that states none is F32)."""
    return _over(a, {
        "name": a.get("name", ""),
        "dtypes": list(a.get("dtypes") or []),
        "block_dtypes": list(a.get("dtypes") or ["F32"]),
        "variadic": bool(a.get("variadic")),
        "held": held_array(a),
        # lane w667 (task O): the caller's arrays the method ADDS to the held ones (add_param_group): an ordinary
        # variadic argument of the caller's, appended to the adapter's held arrays once the call succeeds
        "holds": bool(a.get("holds")),
        # adapters4 (genfix4 G4-2): the estimator param whose object's HELD arrays this array is, or None
        "held_by": held_by(a),
        "optional": bool(a.get("optional")),
        # takes a SPARSE matrix (its dtypes name "SPARSE"; the manifest's own "sparse" key passes through as stated)
        "sparse_dtype": sparse_array(a),
        "list": bool(a.get("list")),
        "named": bool(a.get("named")),
        "rank": a.get("rank"),
        "rank_code": rank_code(a),
        "part_of": a.get("part_of"),
        "adapter_filled": a.get("adapter_filled"),
        "role": a.get("role"),
        "none_positional": bool(a.get("none_positional")),
    })


def output_plan(o):
    """One output: `kind_word` its kind, an output that states none being an "array"."""
    return _over(o, {
        "name": o.get("name", ""),
        "kind": o.get("kind"),
        "kind_word": o.get("kind", "array"),
        "kind_name": o.get("kind_name"),
        "estimator": o.get("estimator"),
        "text": o.get("text"),
        "dtype": o.get("dtype"),
        "when": bool(o.get("when")),
        # lane w1214a: {"param", "values"}, the argument's values for which the output exists: a function's as the
        # manifest states it (gen_function_schema.py `output_exists_for`), a method's from its "when"; None for another
        # condition or none. A typed signature's word (python_stubs.py)
        "exists_for": o.get("exists_for") or ({"param": o["when"]["param"], "values": [bool(o["when"]["truthy"])]}
                                              if isinstance(o.get("when"), dict) else None),
        "positions": bool(o.get("positions")),
        "dtype_follows": o.get("dtype_follows"),
        "kinds": o.get("kinds"),
        "per_item": o.get("per_item"),
        "list": bool(o.get("list")),
        # a list output ("list" or "per_item"): lane adapters-thin, the core answers its items as the fields
        # "<output>.<i>" with "<output>" a LIST in "@nesting" (read nested; no name parsing). (Deleted, lane w630a
        # 2026-12-23: "fields_by_key", genfix4 G4-1's one RESULT field per key, whose one output was read_h5ad's
        # `elements`: read_h5ad answers a SingleCellData now, task L7.)
        "item_list": bool(o.get("list") or o.get("per_item")),
        # lane adapters-thin (THE CORE FORMS): the core answers this output nested in the RESULT (a "split_by" cut, a
        # list, a container kept in the RESULT): the adapter's one nested reader, by the output's name
        # (lane thin6-core, item 1: and "core_nested", a function output's container / tuple parts / mapping by name,
        # core/function_call.mojo `_contain_outputs`: no dst is given for it)
        "nested": bool(o.get("split_by") or o.get("list") or o.get("per_item") or o.get("core_nested")),
        # (lane thin6-core: no container is the adapter's any more; None, kept for the language lanes' last readers)
        "container_form": None,
        # lane adapters-thin: the output a "split_by" output is cut by, which the core uses and leaves out of the RESULT
        # (no adapter offers it: `sizes_outputs` of the function plan), or None
        "split_by": o.get("split_by") if isinstance(o.get("split_by"), str) else None,
    })


#: the dtypes a fit's keyword arrays state (adapters4, difference 4): every core real taken as given, the core casts
KEYWORD_ARRAY_DTYPES = ("F32", "F64", "I32", "I64")


#: the C55 output kinds that make a method's call the rich form (the MATLAB runtime's call_rich, the Julia runtime's
#: _call_rich: lane wire-gen G2)
RICH_KINDS = ("tensor", "tensors", "state", "int", "self", "none")


#: THE LIST FORM (lane adapters-thin, 2026-12-09, row 1; was lane adapter-split-key's SPLIT rule, which every template
#: applied by reading the counts attribute after the call and cutting the answer by columns). A method whose manifest
#: states "split_by_attribute": <attribute> (the fitted per-output counts: MultiOutputClassifier's and the forest /
#: tree / k-NN classifiers' n_classes_per_output_) is answered BY THE CORE in the list form for a fit of several
#: outputs (capi/mojolearn_core.h MOJOLEARN_CALL_FORM_LIST): mojolearn_member_output_form's form[7] is CALL_FORM_LIST,
#: the adapter makes the RESULT call (mojolearn_member_call_named, n_dst 0) and reads the list with its nested reader.
#: The counts check and the refusal are the core's words. Where the method's return type can hold "one array or a list"
#: (Python, Julia, R, MATLAB, Lean's Value), the method itself answers as the core says (one array for one output, a
#: list for several: scikit-learn's form). Where it cannot (C++, Rust, Go, Mojo), the method keeps its one-array type
#: (its dst call is refused by the core for several outputs) and the companion `<method>_outputs` (Go:
#: `<Method>Outputs`) makes the RESULT call for every fit and answers the list (one part for a one-output fit). The
#: docstrings say so in the same words in every language (split_doc). Nothing is read after the call.


def list_form(m):
    """The method's LIST FORM (above): the name of the fitted counts attribute the core reads (for the docstring and
    the companion method's existence), or None for a method without it."""
    sb = m.get("split_by_attribute")
    return sb if isinstance(sb, str) and sb else None


def split_doc(attribute, companion=None, form="list"):
    """The docstring sentence of the cut, the same words in every language (SPLIT rule). form "list": the method itself
    answers per the rule (the dynamic languages); "whole": a typed language's one-array method (it refuses several
    outputs and names `companion`); "parts": the typed companion."""
    if form == "whole":
        return ("When the fitted `%s` is not None (a fit on several outputs) this method refuses and names `%s`, "
                "which answers one array per output." % (attribute, companion))
    if form == "parts":
        return ("One array per output of the fit, output j's having `%s[j]` columns; when the fitted `%s` is None "
                "(a fit on one output), one array, the whole answer." % (attribute, attribute))
    return ("When the fitted `%s` is not None (a fit on several outputs) the answer is a list of one array per output, "
            "output j's having `%s[j]` columns; otherwise one array." % (attribute, attribute))


def method_plan(m):
    """One method's call plan (module note). Decisions: `call_form` (offer's `call_form`; `call_form_known` False when
    the entry lacks what it reads), `positional_all` (the method's positional inputs, then Python's positional keywords
    not among them), `positional_order` (positional_all without the variadic arrays), `admit_order` (an admit method's
    Python order: the declared arrays that are not held, a variadic one only when Python takes it as one positional
    list, then the values that are not keyword-only), `keyword_inputs` (the array-valued inputs that travel as keywords
    and are no param), `keyword_arrays` (the params sent in the array block, as block entries), `input_aliases`
    ([(alias, input)] sorted by input), `held_names`, `result_object_attributes`, `sparse_output`."""
    params = [param_plan(q) for q in m.get("params") or []]
    inputs = [_over(i, {"name": i.get("name"), "scalar": bool(i.get("scalar")), "shape": i.get("shape"),
                        "optional": bool(i.get("optional")), "class_codes": bool(i.get("class_codes")),
                        "labels": bool(i.get("labels")), "dtype": i.get("dtype")})
              for i in m.get("inputs") or []]
    arrays = [array_plan(a) for a in m.get("arrays") or []]
    # lane core9 (thin8-g2 FOR orchestrator; core8's label sets, core/member_call_forms.mojo member_call_label_sets):
    # MultiLabelBinarizer's fit / transform / fit_transform take y as ONE ARRAY LIST of label sets, each block entry
    # named "y" (numbers or TEXT), no X: a RICH method of one variadic array; no adapter flattens or counts
    label_sets = m.get("python_ragged") == LABEL_SETS_RAGGED
    # (Deleted, lane r8-cpp-rust: `core_inputs`, the inputs cpp_template rebuilt the core's method word from; the word
    # is the manifest's `inputs_word`, passed through as stated)
    if label_sets:
        inputs = []
        arrays = [array_plan({"name": "y", "dtypes": list(LABEL_SETS_DTYPES), "variadic": True})]
    outputs = [output_plan(o) for o in m.get("outputs") or []]
    for o, raw in zip(outputs, m.get("outputs") or []):
        if raw.get("container") in ("tuple", "list", "dict") and not (raw.get("split_by") or raw.get("list")
                                                                      or raw.get("per_item")):
            # lane thin5-core (D3; was every adapter's wrap: python_capi `_contain`): a METHOD output's tuple / list is
            # the core's (core/member_container_result.mojo `member_result_container`: fields "<output>.<i>", the
            # output a TUPLE / LIST in "@nesting"), read by the adapter's one nested reader by the output's name
            o["nested"] = True
    positional = ["y"] if label_sets else list(m.get("positional") or [])
    python_positional = positional_keywords(m)
    positional_all = positional + [n for n in python_positional if n not in positional]
    variadic = {a["name"] for a in arrays if a["variadic"]}
    listed = set(python_positional)
    have = {q["name"] for q in params}
    try:
        form, known = call_form(m), True
    except (KeyError, TypeError, AttributeError):
        form, known = None, False
    ro = m.get("result_object")
    aliases = []
    for target, names in sorted((m.get("input_names") or {}).items()):
        for n in (names if isinstance(names, list) else [names]):
            aliases.append((n, target))
    output = m.get("output") or {}
    unused = set(unused_names(m))
    plain = [a["name"] for a in arrays if not a["variadic"]]
    # (adapters4, difference 4 closed: a fit's keyword arrays state the four core reals, every one passed as given and
    # cast once by the core where it takes another; before, MATLAB's block stated none (read as float32: narrowed in
    # the adapter) and Julia its own table)
    keyword_arrays = [dict(array_plan({"name": q["name"], "dtypes": list(KEYWORD_ARRAY_DTYPES), "optional": True}),
                           variadic=False)
                      for q in params if q["array_block"]]
    values = [q["name"] for q in params if not q["keyword_only"]]
    # the output list of the rich call: the method's outputs, or (none stated) one output of its output form
    stated_form = output.get("form")
    form_outputs = [output_plan({"name": m.get("name", ""),
                                 "kind": {"self": "self", "scalar": "scalar"}.get(stated_form, "array"),
                                 "dtype": output.get("dtype")})]
    plan = _over(m, {
        "name": m.get("name", ""),
        "public": m.get("python_name", m.get("name", "")),
        # (2026-12-16) the method's own user text (the schema's method "doc", checked by gen_member_schema.py
        # `check_method_doc`); "" when the method has none and a template's text of the standard method name serves
        "doc": m.get("doc") or "",
        # lane left-cpp: True when another method of the class holds `public` as its core name (set by estimator_plan)
        "public_taken": False,
        "op": m.get("op"),
        "call": m.get("call"),
        "c_pending": m.get("c_pending"),
        "protocol": m.get("protocol"),
        "hidden": hidden(m),
        # lane w885 (Session's "function"): the method behind the library's functions in a session. A language whose
        # attributes can be names calls it as s.fft.rfft(x) (Python, Julia, R, MATLAB: the method itself is private
        # there); one that cannot calls it by the function's path
        "calls_functions": bool(m.get("calls_functions")),
        "params": params,
        "inputs": inputs,
        "arrays": arrays,
        "outputs": outputs,
        "output_form": (m.get("output") or {}).get("form"),
        "call_form": form,
        "call_form_known": known,
        "positional": positional,
        "python_positional": python_positional,
        "positional_all": positional_all,
        "positional_order": [n for n in positional_all if n not in variadic],
        # adapters4 (genfix4 G4-2): [(array, param)] of the arrays HELD BY another object given as that param
        "held_by": [(a["name"], a["held_by"]) for a in arrays if a["held_by"]],
        "admit_order": ([a["name"] for a in arrays if not a["held"] and not a["held_by"]
                         and (not a["variadic"] or a["name"] in listed)]
                        + [q["name"] for q in params if not q["keyword_only"]]),
        "keyword_inputs": [i["name"] for i in inputs if i["name"] in KEYWORD_INPUTS and i["name"] not in have],
        # adapters4 (difference 7 closed): [(input, value word)] of those keyword inputs, one table for every runtime
        "keyword_input_types": [(i["name"], KEYWORD_INPUT_WORDS[i["name"]]) for i in inputs
                                if i["name"] in KEYWORD_INPUTS and i["name"] not in have],
        "keyword_arrays": keyword_arrays,
        "held_names": [a["name"] for a in arrays if a["held"]],
        # lane w667 (task O): the arrays every adapter appends to its held arrays after the call (`holds`)
        "holds_names": [a["name"] for a in arrays if a["holds"]],
        "input_aliases": aliases,
        # the method's positional inputs without the names the C form leaves out (offer's `unused_names`), then its
        # non-variadic arrays not among them; the same over the keyword arrays (the block of a fit given keyword arrays)
        "unused": sorted(unused),
        # offer's `unused_names` in its order (the unused names, then the Python input aliases)
        "unused_names": unused_names(m),
        # offer's `flag_methods`: [(flag keyword, method, returns)]
        "flags": flag_methods(m),
        "block_positional_order": ([n for n in positional if n not in unused]
                                   + [a for a in plain if a not in positional]),
        "keyword_block_positional_order": ([n for n in positional if n not in unused]
                                           + [a["name"] for a in keyword_arrays if a["name"] not in positional]),
        "keyword_admit_order": [a["name"] for a in keyword_arrays] + values,
        "input_names_items": list((m.get("input_names") or {}).items()),
        # the manifest's positional order as stated (None: the manifest gives none)
        "stated_positional": m.get("positional"),
        "output_shape": output.get("shape"),
        "output_dtype": output.get("dtype"),
        # adapters4 (genfix4 G4-4): the output is in the model's own dtype (OUTPUTS answers F32, F64 or F16: a float64 or
        # float16 Sequential's predict): a typed language returns its dynamic array, never a fixed F32
        "output_dtype_from_block": bool(output.get("dtype_from_block")),
        "output_positions": bool(output.get("positions")),
        "form_outputs": form_outputs,
        "label_sets": label_sets,  # lane core9: y as an array list of label sets (above)
        "rich": bool(m.get("call") == "admit" or arrays or m.get("x_dtype") or m.get("ragged")
                     or any(o["kind"] in RICH_KINDS for o in outputs)),
        "result_object_attributes": (ro.get("attributes") or []) if isinstance(ro, dict) else [],
        # lane adopt-jl-lean (core-forms B3): the manifest's "grid_candidates" ("one" / "list"): the call's RESULT is
        # the candidate(s) as VALUES; None for every other method
        "grid_candidates": m.get("grid_candidates"),
        "nested_result": m.get("nested_result"),
        "sparse_output": (m.get("sparse") or {}).get("output"),
        "csr_answer": bool(m.get("csr_answer")),
        "fit_output": m.get("fit_output"),
        "query": m.get("query"),
        # lane adopt-r-matlab (core-forms B3): a grid candidate answered as its VALUES, "one" (ParameterGrid /
        # ParameterSampler __getitem__) or "list" (__iter__): a nested estimator among them is the handle the caller gave
        "grid_candidates": m.get("grid_candidates"),
        "output_role": output.get("role"),
        "result_object_given": bool(ro),
        "result_object_class": ro.get("class") if isinstance(ro, dict) else None,
        "result_object_has_class": isinstance(ro, dict) and "class" in ro,
        "x_dtype": m.get("x_dtype"),
        "ragged": bool(m.get("ragged")),
        # the ragged inputs' forms ({input: form} as the manifest states them), in its order
        "ragged_items": list(m["ragged"].items()) if isinstance(m.get("ragged"), dict) else [],
        "arrays_named": bool(m.get("arrays_named")),
        "python_attributes_from": list(m.get("python_attributes_from") or []),
        "takes_weight": any(i["name"] == "sample_weight" for i in inputs),
        "constructor_fit": False,   # set by estimator_plan: the fit the constructor runs on its data
        # lane forms-c (THE TABLE X, TABLE_FORM): the method's X may be the language's table (a mojolearn_table with
        # MOJOLEARN_X_TABLE): an X of rows given to mojolearn_member_fit / _call / _call_named, never an admit
        # method's arrays and never an X of a stated element type (x_dtype)
        "x_table": bool(any(i["name"] == "X" for i in inputs) and m.get("call") != "admit"
                        and not m.get("x_dtype")),
        # lane adapters-thin: THE LIST FORM of a rows answer (above `list_form`: the core answers a fit of several outputs
        # as a list, MOJOLEARN_CALL_FORM_LIST): the fitted counts attribute (docs, the typed companion), or None
        "list_form": list_form(m),
        # lane adapters-thin (row 10): a "nested_result" method's RESULT arrives with dotted names (the core's "a.b"
        # for the old "a__b" keys): read it nested; no key is split by an adapter
        "nested_answer": bool(m.get("nested_result")),
    })
    # adapters4 (difference 2, closed): THE RICH CALL'S POSITIONAL SLOTS, one rule for every runtime: an admit method's
    # Python order (admit_order); any other rich method's Python positions (positional_order: the positional inputs,
    # then Python's positional keywords, the variadic arrays out), an unused name keeping its slot (`rich_unused`: a
    # value given there is dropped, as Python's `name=None` passes nothing). Before, MATLAB took positional_order with
    # unused names sent, Julia block_positional_order (unused names out, so later slots shifted, and trailing arrays in)
    plan["rich_positional_order"] = plan["admit_order"] if plan["call"] == "admit" else plan["positional_order"]
    plan["rich_unused"] = [n for n in plan["rich_positional_order"] if n in unused]
    plan["route"] = route_of(plan)
    plan["head"], plan["head_refusal"] = positional_head(plan)
    plan["output_columns"] = output_columns(plan["output_shape"])
    return plan


def iterated(m):
    """(window method, total method, chunk) of a method whose answer is read lazily, a window of `chunk` items a call and the
    count once (the manifest's "iterated": LeavePOut.split over split_window), by their core names; None for any other."""
    it = m.get("iterated")
    if not isinstance(it, dict) or not it.get("window") or not it.get("total"):
        return None
    return it["window"], it["total"], int(it.get("chunk") or 1)


def iterated_of(m, offered):
    """`iterated` with what the language has for the two methods, `offered` {core name: it}; None too when it offers one of them
    not: the method then keeps its whole answer."""
    it = iterated(m)
    if it is None or it[0] not in offered or it[1] not in offered:
        return None
    return offered[it[0]], offered[it[1]], it[2]


def window_methods(methods):
    """The core names of the window methods of those of `methods` that are read lazily."""
    return {it[0] for it in map(iterated, methods) if it is not None}


def route_of(mp):
    """THE ROUTE of a method plan (the MATLAB runtime's apply, the Julia runtime's `_Method.call`): "names" (op NAMES),
    "result" (every output read from a RESULT: several, data-sized, X-less or keyword-sized outputs), "core" (the core's
    method answer: a sized rows dst, a scalar, a fit). A FIT / PARTIAL_FIT keeps the fit path unless it gives several or
    data-sized outputs or states the result form. A method whose call form is not known is routed by its output form."""
    form = mp["call_form"] if mp["call_form_known"] else mp["output_form"]
    if form == "names":
        return "names"
    if form != "result":
        return "core"
    if mp["op"] in ("FIT", "PARTIAL_FIT"):
        outs = mp["outputs"]
        several = len(outs) > 1 or any(o["kind"] == "data" for o in outs)
        return "result" if several or mp["output_form"] == "result" else "core"
    return "result"


def positional_head(mp):
    """WHICH INPUTS ARE POSITIONAL: (head, refusal). `head` the leading "X" and "y" of the manifest's positional order
    in Python's order (X; X then y; y alone; none); every name after them is a keyword. `refusal` None, ("none",) when
    the manifest states no order, or ("keyword", order, name) when a name after the head is X, y or no input."""
    order = mp["stated_positional"]
    if order is None:
        return [], ("none",)
    head = []
    for name in order:
        if name in ("X", "y") and name not in head and (name == "y" or not head):
            head.append(name)
        else:
            break
    names = {i["name"] for i in mp["inputs"]}
    for name in order[len(head):]:
        if name in ("X", "y") or name not in names:
            return head, ("keyword", order, name)
    return head, None


def output_columns(shape):
    """The column rule of a rows output: "none" (no shape), "one" ("[n]"), "d" ("[n,d]": X's columns), "t" ("[n,t]":
    y's columns), "k" (any other second axis: the core sizes it), None (more than two axes)."""
    if not shape:
        return "none"
    dims = shape.strip("[]").split(",")
    if len(dims) == 1:
        return "one"
    if len(dims) > 2:
        return None
    return {"d": "d", "t": "t"}.get(dims[1], "k")


#: the value types that make a value structured (an array, a tuple / list of numbers, a dict): a runtime reads such a
#: value by its declared type
STRUCTURED_VALUES = ("array", "tuple", "list", "dict")


#: audit adopt-jl-lean (No refactor adds cost on a hot path): the dtypes a DENSE attribute is read in straight into the
#: adapter's own buffer (mojolearn_estimator_attribute_shape_n, then mojolearn_estimator_attribute: one copy, as before
#: core-forms B1), and the manifest keys that make an attribute anything but a plain dense array (those keep
#: mojolearn_estimator_present: composed, keyed states, texts, dicts, containers, optional / None values, states)
DENSE_DTYPES = ("F32", "F64", "I32", "I64")
DENSE_NOT = ("container", "list", "result", "text", "none", "nullable", "none_sentinel", "state", "state_family",
             "compose", "self", "ragged_lengths", "item_keys", "keys_from", "csr_shape", "class_value",
             "param", "iter", "fields", "split_fields", "python_method", "converged", "dtype_from_block",
             "sparse_form")  # (coef_ of a class with sparsify: the state says which form it is presented in)


def dense_attribute(a):
    """The dtype ("F32" / "F64" / "I32" / "I64": the manifest's "as" where stated, else its "dtype") an attribute of
    rank >= 1 is read in as ONE dense copy into the adapter's buffer, or None for every other attribute (read through
    mojolearn_estimator_present). Decided here, at generation, so no adapter probes the form per call."""
    if any(a.get(k) not in (None, False) for k in DENSE_NOT) or core_nested(a):
        return None
    rank = a.get("rank")
    if not isinstance(rank, int) or rank < 1 or a.get("dtype") not in DENSE_DTYPES:
        return None
    want = a.get("as") or a["dtype"]
    return want if want in DENSE_DTYPES else None


#: the served dtypes of an `optional_number`, and whether each is an integer
OPTIONAL_NUMBERS = {"F32": "float", "F64": "float", "I32": "int", "I64": "int"}


def optional_number(a):
    """"int" / "float" when a fitted attribute is ONE number that may be the language's None (the manifest's "nullable":
    MLPRegressor.best_loss_ after early stopping, OrthogonalMatchingPursuit.n_nonzero_coefs_ with tol, an optimizer's
    total_norm_ before a step), else None (lane w698c). THE ONE RULE of the typed languages: C++ std::optional, Go a
    pointer, Rust Option, Mojo Optional (they gave a plain number and refused the None as a wrong size); the dynamic
    ones read the core's MOJOLEARN_PRESENT_NONE as their own null."""
    if not a.get("nullable") or a.get("rank") != 0 or core_nested(a) or attribute_answer(a) is not None:
        return None
    if any(a.get(k) for k in ("list", "state", "result", "compose", "self", "text", "c_pending", "shape_by_state")):
        return None
    return OPTIONAL_NUMBERS.get(a.get("as") or a.get("dtype"))


#: what a typed language's second accessor of such an attribute says of itself (audit w1107a)
SPARSE_FORM_DOC = ("%s as the sparse matrix that sparsify() makes of it (CSR: data, indices, indptr and the shape). Only "
                   "after sparsify(): before it, and after densify() or a fit, the dense accessor alone answers.")


def sparse_accessor(name):
    """The core-style name of that second accessor: coef_ -> coef_csr_ (each language spells it by its own rule)."""
    return name.rstrip("_") + "_csr_"


def attribute_plan(a):
    """One fitted attribute: `answer` its presented form when it is not a plain read (offer's `attribute_answer`)."""
    c = a.get("compose")
    return _over(a, {
        "name": a.get("name", ""),
        "doc": a.get("doc", ""),
        "c_pending": a.get("c_pending"),
        "list": bool(a.get("list")),
        "state": bool(a.get("state")),
        "result": bool(a.get("result")),
        "as": a.get("as"),
        "compose": ({"fields": list((c.get("fields") or {}).items()), "params": list((c.get("params") or {}).items()),
                     "class": c.get("class")}
                    if isinstance(c, dict) else None),
        "compose_given": bool(c),
        "dtype": a.get("dtype"),
        "rank": a.get("rank"),
        "none": bool(a.get("none")),
        "shape_by_state": bool(a.get("shape_by_state")),
        "dtype_from_block": bool(a.get("dtype_from_block")),
        "self": bool(a.get("self")),
        "text": a.get("text"),
        "ragged_lengths": bool(a.get("ragged_lengths")),
        "answer": attribute_answer(a),
        "class_value": a.get("class_value"),
        "shape": a.get("shape"),
        "has_rank": "rank" in a,
        "positions": bool(a.get("positions")),
        # the compose's class as stated, or None
        "compose_class_given": isinstance(c, dict) and "class" in c,
        # lane adapters-thin (THE CORE FORMS): the core answers this attribute nested (a tuple / list / csr container:
        # MOJOLEARN_PRESENT_RESULT, read with mojolearn_estimator_result and the one nested reader)
        "nested": core_nested(a),
        # audit w1107a: a dense array that `sparsify` makes a CSR matrix (the linear classes' coef_). A dynamic language
        # reads the form the core presents; a typed one has a second accessor (`sparse_accessor`) beside the dense read
        "sparse_form": bool(a.get("sparse_form")),
        # audit adopt-jl-lean: a dense array attribute's read dtype (one copy into the adapter's buffer), or None
        "dense": dense_attribute(a),
        # one number that may be None: "int" / "float" (the typed languages' optional type), or None
        "optional_number": optional_number(a),
        # a state attribute keyed by another attribute (`keyed_states`), or None
        "keyed_states": keyed_states(a),
        # (Deleted, lane core-asks item 3: "python_container", Python's own presentation: its one container, labels_dict,
        # is the core's, SCHEMA_CONTAINER_LABELS_DICT)
    })


def estimator_plan(e):
    """One estimator's plan: its construction and every method and attribute IN MANIFEST ORDER (offered or not: a
    renderer offers by `method_left_reason` / `estimator_left_reason` with its rules). Decisions: `constructs`
    ((class, method) of a named constructor), `held` ([{param, method, array}]: offer's `held_arrays`, `array` the
    delivering method's variadic array, else the param's name), `dict_delivered` ([{param, method}]), `reason` (offer's
    `estimator_reason`, the reading every template's conformance file states)."""
    name = e.get("name", "")
    raw_params = list(e.get("params") or [])

    def index_of(p):
        return next(k for k, q in enumerate(raw_params) if q is p)

    held = []
    for p, m in held_arrays(e):
        held.append({"param": p["name"], "method": m["name"], "param_index": index_of(p),
                     "array": next((a["name"] for a in m.get("arrays") or [] if a.get("variadic")), p["name"]),
                     # the delivering method's dict-lift word (a group dict's key lifted to one TREE value), or None
                     "lift": next((q.get("python_dict_lift") for q in m.get("params") or []
                                   if q.get("python_dict_lift")), None)})
    rc = e.get("result_class")
    methods = [method_plan(m) for m in e.get("methods") or []]
    own_names = {mp["name"] for mp in methods}
    for mp in methods:
        # the fit a class that takes its data at construction runs there (no fit method of its own)
        mp["constructor_fit"] = mp["name"] == "fit" and e.get("construct_input") == "data"
        # lane left-cpp (2026-12-10): Python's ONE method name serving two core methods (Conv2d.forward on arrays and,
        # its python_name "forward", forward_tensor on a tape tensor id): the method whose public name another method of
        # the class holds as its own core name. A language without Python's dispatch on the argument's type offers it
        # by its core name (forward_tensor) instead of leaving it out; read by the C++ template (cpp_offered)
        mp["public_taken"] = mp["public"] != mp["name"] and mp["public"] in own_names
    json_answers = []
    for mp in methods:
        # an attribute Python builds from a hidden method's JSON document: (attribute, method)
        outs = mp["outputs"]
        if mp["hidden"] and len(outs) == 1 and outs[0]["text"] == "json":
            json_answers += [(attr, mp["name"]) for attr in mp["python_attributes_from"]]
    params = [param_plan(p) for p in e.get("params") or []]
    return _over(e, {
        "name": name,
        "doc": e.get("doc", ""),
        "role": e.get("role", ""),
        "family": e.get("family", ""),
        "construct_input": e.get("construct_input"),
        "model_file": None if "model_file" not in e else bool(e["model_file"]),
        "model_file_stated": e.get("model_file"),
        "devices": list(e.get("devices") or []),
        "modes": list(e.get("modes") or []),
        "params": params,
        "methods": methods,
        "attributes": [attribute_plan(a) for a in e.get("attributes") or []],
        "json_answers": json_answers,
        # the construction's value that is a named array block (its first param read as "named_arrays"), or None
        "named_arrays_index": next((k for k, p in enumerate(params) if p["reading"] == "named_arrays"), None),
        "tree_params": [p["name"] for p in params if p["tree"]],
        "readings": [(p["name"], p["reading"]) for p in params if p["reading"]],
        "structured_params": [(p["name"], p["value"]) for p in params if p["structured"]],
        "c_pending": e.get("c_pending"),
        "routed": e.get("routed", True),
        "predict_only": bool(e.get("predict_only")),
        "constructs": ((e["constructs"], e.get("constructor") or name.split(".")[-1]) if e.get("constructs")
                       else None),
        "held": held,
        "dict_delivered": [{"param": p["name"], "method": m["name"], "param_index": index_of(p)}
                           for p, m in dict_delivered(e)],
        "reason": _reason_or_none(e),
        "construct_with": e.get("construct_with"),
        # lane w664: the class-level "varargs" fact (gen_member_schema checks it: the first params entry, an estimator
        # list) as every template's varargs form reads it: the first param's plan, or None (a named constructor's
        # "varargs", make_pipeline's, is Python's form only: the other languages' named constructors keep their list
        # form; every other class's constructor text is unchanged). Lane w664a, THE RULE for the method- and
        # named-constructor-level "varargs" (Session.einsum's operands, Sequential.parallel's branches, make_pipeline's
        # steps): the same schema fact, read by Python's template only. Elsewhere the argument stays the list it is:
        # a C++ method ends with its Keywords, a Go method with its one variadic `opts ...CallOption` (Go allows one),
        # Rust has no variadic, MATLAB's methods take name-value pairs after their positionals, Lean's and Mojo's
        # methods take keyword arguments by name; Julia and R could, but a second form of a method is a second
        # spelling the class-level case alone justifies (PyTorch's nn.Sequential(*modules), the class's one
        # constructor). Pipeline, VotingClassifier, StackingClassifier and ColumnTransformer carry no class-level
        # "varargs" (their first parameter is an estimator list too): this is None for them, their text unchanged
        "varargs_param": (params[0] if params and not e.get("constructs") and isinstance(e.get("varargs"), str)
                          and params[0]["name"] == e["varargs"] else None),
        # lane w664: the method of no input whose answer is the list that length / indexing read (Sequential.layers),
        # or None
        "sequence_of": e.get("sequence_of") if isinstance(e.get("sequence_of"), str) else None,
        # Python's results class whose instance is this fitted estimator ({"name": ...}), or None
        "result_class_name": rc.get("name") if isinstance(rc, dict) else None,
        "kwargs": e.get("kwargs"),
        "model_format": e.get("model_format"),
        # lane forms-c: the estimator's family reads a table's text and categorical columns (TABLE_FORM "families"), or
        # the class does (TABLE_FORM "classes": an imported CatBoost model); any other takes a table of numbers only
        "text_x": e.get("family", "") in TABLE_FORM["families"] or name in TABLE_FORM["classes"],
    })


def _reason_or_none(e):
    """offer's `estimator_reason` of an entry; None for an entry of too few keys to judge (never raises: a renderer
    judges such an entry by its own rules, which read every key with a default)."""
    try:
        return estimator_reason(dict(e, methods=e.get("methods") or []))
    except (KeyError, TypeError, AttributeError):
        return None


def frozen_modules(functions):
    """lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4: scipy.stats' frozen distributions): {module: (held names,
    [function plans])} of the offered `functions` whose manifest entry carries "frozen" (gen_function_schema.py
    FILE_KEYS' note: the module is also an object that holds those arguments and whose methods are these functions
    called with them), in the functions' order. Every language renders the object from this one reading; it adds no
    entry and no arithmetic: each method is one call of its function form with the held arguments. A method's own
    arguments are `frozen_own`'s. Refused: a module whose functions hold different names, or a function whose signature
    does not have the held names in their order (the schema check refuses both first)."""
    out = {}
    for f in functions:
        # (the manifest's "frozen" is {"holds": [names], "doc": the object's doc line})
        holds = (f.get("frozen") or {}).get("holds")
        if not holds or f.get("class_method_of"):
            continue
        names = [s["name"] for s in f.get("signature") or []]
        if [n for n in names if n in holds] != list(holds):
            raise ValueError("%s: frozen holds %s, its signature is %s" % (f.get("path"), holds, names))
        held, fs = out.setdefault(f.get("module", ""), (list(holds), []))
        if held != list(holds):
            raise ValueError("the module %s's functions hold different frozen names (%s, %s)" % (
                f.get("module"), held, holds))
        fs.append(f)
    return out


def frozen_own(f):
    """lane w705b: (leading, trailing) of a frozen module's function: the signature entries of the method's OWN arguments,
    the required arrays before the held names (cdf's x, interval's confidence; none for mean) and the optional ones
    after them, arrays or values, given by name (stats' moments, rvs' size and random_state, expect's lb and ub)."""
    holds = list((f.get("frozen") or {}).get("holds") or [])
    signature = f.get("signature") or []
    first = next((k for k, s in enumerate(signature) if s["name"] in holds), len(signature))
    leading = signature[:first]
    if any(not s.get("array") for s in leading):
        raise ValueError("%s: its own argument before the held ones is no array" % f.get("path"))
    return leading, [s for s in signature[first:] if s["name"] not in holds]


def frozen_methods(fs):
    """[(function, its own leading names, its own trailing names)] of a frozen module's functions, in order (`frozen_own`)."""
    return [(f, *([s["name"] for s in part] for part in frozen_own(f))) for f in fs]


def objects(functions):
    """lane w779: the objects that hold a fit (gen_function_schema.py `attach_objects`: scipy.interpolate's classes), read
    once for every language, in the schema's order: a list of {"name", "module", "doc", "makes" (the object whose methods
    it has), "kind" (that object's own record: "arrays" and "values" it holds, "methods"), "signature" [{name,
    keyword_only}], "fit" (the plan of the function called at construction, or None), "fit_takes" (the constructor's
    arguments it gets), "keeps" [(output, whether it is held as a value)], "holds" (the constructor's arguments held),
    "defaults" and a method's "sets" (rules: {param, value, when: [name, text] or None}), "same_name" (the row has the
    name of its fit: a function that answers the object)}. A method: {"name", "function" (its plan), "own" [{name,
    argument, array, required, held, replaces, spec (its plan, a required one's where the method cannot do without it)}],
    "held" (the held names it is called with), "answers" (an object's name or None), "sets", and where it answers one
    "keeps" [(output, whether it is held as a value)], "drops" (held names the answer does not get) and "in_place"}.
    Said of both for the languages that write them as data: "kept" and "numbers" (`_object_keeps`), and what the function is
    given, (the arrays, the values) in its signature's order: a row's "fit_given", a method's "given" (held names and its
    own); a method's "own_arrays", "own_values" and "replaced" (the held names its own arguments replace).
    An object with methods has "statics" [{name, function (its plan; None: the constructor), source}] of the functions
    offered, and "tuples". An object with a function that is not among `functions` (a language's offer) is left out with
    the ones it makes. No entry and no arithmetic is added by any language: a method is one call of a function it already has."""
    by_path = {f["path"]: f for f in functions}
    rows = sorted((r for f in functions for r in f.get("objects") or []), key=lambda r: (r["module"], r["order"]))
    kinds, out = {}, []
    for r in rows:
        if r.get("methods") and all(m["function"] in by_path for m in r["methods"]):
            kinds[(r["module"], r["name"])] = dict(
                r, methods=[_object_method(m, by_path[m["function"]]) for m in r["methods"]],
                statics=[dict(s, function=by_path.get(s["function"])) for s in r["statics"]
                         if s["function"] is None or s["function"] in by_path])
    for r in rows:
        kind = kinds.get((r["module"], r["makes"]))
        if kind is None or (r["fit"] and r["fit"] not in by_path):
            continue
        fit = by_path.get(r["fit"])
        out.append(dict(r, kind=kind, fit=fit, same_name=fit is not None and fit["name"] == r["name"],
                        fit_given=_arrays_and_values(fit, set(r["fit_takes"])) if fit else ([], []),
                        **_object_keeps(r["keeps"])))
    return out


def object_families(functions):
    """lane w1305 (the schema's "family" and "family_tests"; SciPy's sparray, isspmatrix): ({module: {a base class: the names
    of its classes}}, {module: {a function that asks for a class: the names of those it says yes to}}), in the objects' order."""
    bases, tests = {}, {}
    for o in objects(functions):
        if o.get("family"):
            bases.setdefault(o["module"], {}).setdefault(o["family"], []).append(o["name"])
            for name in o["family_tests"]:
                tests.setdefault(o["module"], {}).setdefault(name, []).append(o["name"])
    return bases, tests


def object_asks(functions):
    """lane w1332: `object_families` for the languages whose objects are of ONE type that holds which object it is (R, Julia,
    MATLAB): [{"module", "name", "base" (a base class; else a function), "kinds" (the "module.Name" of the objects it holds of,
    as the runtime knows an object: a row that makes another's is that one), "function" (the plan of a function of the
    module: where the language puts its names)}], the base classes first."""
    made, out = {}, []
    for o in objects(functions):
        made.setdefault(o["module"], {})[o["name"]] = (o["makes"], o["kind"]["methods"][0]["function"])
    for base, held in zip((True, False), object_families(functions)):
        for module, rows in held.items():
            for name, classes in rows.items():
                out.append({"module": module, "name": name, "base": base, "function": made[module][classes[0]][1],
                            "kinds": list(dict.fromkeys("%s.%s" % (module, made[module][c][0]) for c in classes))})
    return out


def ask_doc(ask):
    """The doc line of an `object_asks` record."""
    return "%s the objects %s" % ("The base class of" if ask["base"] else "Whether a value is one of",
                                  ", ".join(k.rsplit(".", 1)[1] for k in ask["kinds"]))


def _object_keeps(keeps):
    """What an object keeps of a function's outputs: "keeps" [(output, whether it is held as a value)], "kept" their names and
    "numbers" those held as values."""
    return {"keeps": [(k["name"], k["value"]) for k in keeps], "kept": [k["name"] for k in keeps],
            "numbers": [k["name"] for k in keeps if k["value"]]}


def _arrays_and_values(f, taken):
    """(the arrays, the values) of function `f` among the names `taken`, in its signature's order."""
    arrays = {a["name"] for a in f["arrays"]}
    order = [s["name"] for s in f["signature"] if s["name"] in taken]
    return [n for n in order if n in arrays], [n for n in order if n not in arrays]


def object_values(o):
    """The names of the constructor's arguments of an object's row that are values, not arrays, in its order."""
    return [s["name"] for s in o["signature"] if not object_spec(o, s["name"])[0]]


def _object_method(m, f):
    """A method's record with its function's plan `f` and its own arguments' (`objects`)."""
    own = []
    for a in m["own"]:
        found, required = _function_spec(f, a["argument"])
        own.append(dict(a, spec=found[1] if required or not a["required"] else _needed(*found)))
    return dict(m, function=f, own=own, own_arrays=[a for a in own if a["array"]], own_values=[a for a in own if not a["array"]],
                replaced=[a["argument"] for a in own if a["replaces"]],
                given=_arrays_and_values(f, set(m["held"]) | {a["argument"] for a in own}), **_object_keeps(m["keeps"]))


def frozen_laws(functions):
    """lane w805 (gen_function_schema.py `object_takes_frozen`: scipy.stats.make_distribution(stats.gamma)): {a frozen module:
    {"object": the row of the function that takes it, "text": that function's argument for the name, "name": the
    distribution's, "names": [(a held name, the function's argument)] in the held order}}, of the frozen modules beside the
    object's own module that have the function it needs and hold no array it has no argument for. The shapes are arrays: a
    held VALUE beside them (levy_stable's parameterization) is none, and keeps its own name, which the function has not (a
    language that writes its arguments out asks `law_names`)."""
    out = {}
    rows = [o for o in objects(functions) if o.get("takes_frozen")]
    for o in rows:
        takes = o["takes_frozen"]
        given = {s["name"] for s in o["fit"]["signature"]}
        for module, (holds, fs) in frozen_modules(functions).items():
            parent, _, name = module.rpartition(".")
            if parent != o["module"] or takes["needs"] not in {f["name"] for f in fs}:
                continue
            values = {s["name"] for s in fs[0]["signature"] if not s.get("array")}
            own = [n for n in holds if n not in ("loc", "scale") and n not in values]
            if len(own) > len(takes["shapes"]) or any(n not in given for n in holds if n in ("loc", "scale", "device")):
                continue
            shapes = dict(zip(own, takes["shapes"]))
            out[module] = {"object": o, "text": takes["text"], "name": name,
                           "names": [(n, shapes.get(n, n)) for n in holds]}
    return out


def law_names(law):
    """The (held name, argument) pairs of a `frozen_laws` record that its function has an argument for."""
    given = {s["name"] for s in law["object"]["fit"]["signature"]}
    return [(n, target) for n, target in law["names"] if target in given]


def object_answers(functions):
    """{a function's path: its object row} of the functions that answer an object (make_interp_spline a BSpline: a row with
    the name of its fit): a language writes the object's constructor under the function's name, in the place of the plain
    function, whose outputs are what the object holds."""
    return {o["fit"]["path"]: o for o in objects(functions) if o["same_name"]}


def object_may_lack(rows, o):
    """The arrays that some object with the methods of `o` (of `rows`, `objects`) is made without: a row that makes it holds
    none (aslinearoperator's args), or a method of another class answers it without them (MultilevelSolver.aspreconditioner).
    Each is optional in every method (gen_function_schema.py `object_kind`); a language whose methods read what is held by
    its name says it is none."""
    same = [r for r in rows if r["module"] == o["module"]]
    made = [set(r["holds"]) | {k for k, _ in r["keeps"]} | {d["param"] for d in r["defaults"]}
            for r in same if r["makes"] == o["name"]]
    made += [set(r["holds"]) | {k for k, _ in r["keeps"] + m["keeps"]} for r in same if r["makes"] == r["name"] != o["name"]
             for m in r["kind"]["methods"] if m["answers"] == o["name"]]
    needed = {a["name"] for m in o["kind"]["methods"] for a in m["function"]["arrays"] if not a.get("optional")}
    return [n for n in o["kind"]["arrays"] if n not in needed and any(n not in held for held in made)]


def object_stands_for(o):
    """The held array that a language whose conversion is written into the object's type gives where a function takes an
    array and is given the object (gen_function_schema.py `object_stand_ins`: the schema's "stands_for", which lane w813
    wrote "given"; one key since lane w823's merge), or None: the array of an object whose row says "all_languages". (Python
    converts every object that states one, with its values: python_template.py `object_lines`.)"""
    stands = o["kind"].get("stands_for")
    # (.get: a record that does not say it, a manifest written before the key was, is Python's alone, as its row was)
    return stands["array"] if stands and stands.get("all_languages") else None


def object_stands_with(o):
    """lane w1325 (cde.cdeint(path, func, z0, t)): what goes with the array of `object_stands_for`, [(the function's
    argument, the held array it is or None, that array's plan or None, the value or None)] in the schema's order; [] for an
    object that is its array alone. A language's array carries it, and its one function call adds each argument that the call
    does not give itself. The array's plan is that of the argument in one of the object's own methods' functions."""
    if object_stands_for(o) is None:
        return []
    plans = {a["name"]: a for m in o["kind"]["methods"] for a in m["function"]["arrays"]}
    out = []
    for name, v in (o["kind"]["stands_for"].get("with") or {}).items():
        held = v["held"] if isinstance(v, dict) else None
        out.append((name, held, (plans.get(name) or plans.get(held) or {"rank": "any"}) if held else None, None if held else v))
    return out


def array_masks(f):
    """{an array of a function: the array that is its mask} (the schema's "mask_of", lane w1241: scipy.stats.mstats)."""
    return {a["mask_of"]: a["name"] for a in f["arrays"] if a.get("mask_of")}


def object_operators(o, *further):
    """{symbol: {form: method}} of an object's operators, in the order of their symbols (gen_function_schema.py
    `object_operators`): the arithmetic that every language with operators has, and, merged symbol by symbol, the records
    `further` names: "spellings" (p[k], p == q, p(q), p / q; lane w1232a), "python_operators" (Python's alone)."""
    merged = {}
    for key in ("operators", *further):
        for symbol, forms in (o["kind"].get(key) or {}).items():
            merged.setdefault(symbol, {}).update(forms)
    return dict(sorted(merged.items()))


def object_remembers(o):
    """The arguments that an object's methods take from the last answer of one of them, in their order (the schema's
    "remembers": scipy.odr's ODR.restart, whose last_work is the last Output's work). For Python, whose objects change; the
    method's own argument everywhere."""
    return list(dict.fromkeys(name for m in o["kind"]["methods"] for name in m.get("remembers") or {}))


def object_method(o, name):
    """(the place, the plan) of an object's method called `name`: the one an operator is."""
    return next((k, m) for k, m in enumerate(o["kind"]["methods"]) if m["name"] == name)


def object_spec(o, name):
    """(whether the constructor's argument `name` is an array, its array or param plan) of an object's row: as its fit
    states it, else as the first method that takes it does; and required where a method cannot be called without what the
    object holds under that name (BarycentricInterpolator's yi, which its weights do not need). What the fit answers under
    that name (a spline's degree k, a density's weights) is held whether the caller gave it or not, so it is as the fit
    states it: UnivariateSpline(x, y) is of degree 3."""
    answered = {k for k, _ in o["keeps"]} if o["fit"] else set()
    needed = name not in answered and any(
        name in m["held"] and _function_spec(m["function"], name)[1] for m in o["kind"]["methods"])
    for f in ([o["fit"]] if o["fit"] else []) + [m["function"] for m in o["kind"]["methods"]]:
        found, required = _function_spec(f, name)
        if found is not None:
            return found[0], found[1] if required or not needed else _needed(*found)
    raise ValueError("%s.%s takes %s, which none of its functions does" % (o["module"], o["name"], name))


def _function_spec(f, name):
    """((whether it is an array, its plan), whether it is required) of a function's argument; (None, False) for no such."""
    for a in f["arrays"]:
        if a["name"] == name:
            return (True, a), not a.get("optional")
    for p in f["params"]:
        if p["name"] == name:
            return (False, p), bool(p.get("required"))
    return None, False


def _needed(is_array, spec):
    """An argument's plan as a required one's."""
    return dict(spec, optional=False) if is_array else dict(spec, required=True)


def object_rules(rules):
    """An object's rules ("defaults", a method's "sets") by the argument each is about, in order: [(param, [(value, when)])],
    `when` [name, text] or None; the first that holds counts."""
    out = {}
    for r in rules:
        out.setdefault(r["param"], []).append((r["value"], r["when"]))
    return list(out.items())


def function_plan(f):
    """One public function's plan. Decisions: `public_params` (the values without an out= destination: the output is
    returned), `public_arrays` (the arrays without the C-only parts of another: passed whole), `positional` (Python's
    positional names among those, keyword-only ones out), `signature_positional` (every name of the signature that is
    not keyword-only), `tree_filled` (the one argument sent as a TREE), `sizes_outputs` (the core's cutting outputs)."""
    params = [p for p in f.get("params") or [] if not p.get("dst_of")]
    arrays = [a for a in f.get("arrays") or [] if not a.get("part_of")]
    anames = {a.get("name") for a in arrays}
    pnames = {p.get("name") for p in params}
    signature = [_over(s, {"name": s.get("name"), "keyword_only": bool(s.get("keyword_only")),
                           "array": bool(s.get("array"))})
                 for s in f.get("signature") or []]
    signature_arrays = {s["name"] for s in signature if s["array"]}
    rc = f.get("result_class") if isinstance(f.get("result_class"), dict) else {}
    parts, parts_full = [], []
    for p in rc.get("parts") or []:
        fields = p.get("fields") or {}
        if isinstance(fields, list):
            fields = {x: x for x in fields}
        parts.append((p.get("attribute", ""), list(fields.items())))
        parts_full.append((p.get("attribute", ""), p.get("class", ""), list(fields.items())))
    return _over(f, {
        "path": f.get("path", ""),
        "module": f.get("module", ""),
        "name": f.get("name", ""),
        "doc": f.get("doc", ""),
        "c_pending": f.get("c_pending"),
        "params": [param_plan(p) for p in f.get("params") or []],
        "arrays": [array_plan(a) for a in f.get("arrays") or []],
        "public_params": [param_plan(p) for p in params],
        "public_arrays": [array_plan(a) for a in arrays],
        "signature": signature,
        "positional": [s["name"] for s in signature
                       if not s["keyword_only"] and (s["name"] in anames or s["name"] in pnames)],
        "signature_positional": [s["name"] for s in signature if not s["keyword_only"]],
        "outputs": [output_plan(o) for o in f.get("outputs") or []],
        # lane adapters-thin (row 6): (source, structure param, items array) of a function whose one argument travels as
        # ONE TREE (`tree_filled`: digest(value)), or None; replaces the structure encoders (`filled_from`, deleted)
        "tree_filled": tree_filled(f),
        # lane adapters-thin: the outputs the core cuts another output by and leaves out of the RESULT (no adapter
        # offers them: a "split_by" output's sizes); lane thin2-core (rows 16-17): a "state_family" output's families
        # too (the core answers the handles as (family, handle) rows: `state_rows_outputs`)
        "sizes_outputs": sorted({o["split_by"] for o in f.get("outputs") or [] if isinstance(o.get("split_by"), str)}
                                | {o["state_family"] for o in f.get("outputs") or []
                                   if isinstance(o.get("state_family"), str)}),
        # lane thin2-core (rows 16-17; core/member_result.mojo `member_result_state_rows`): the outputs the core answers
        # as int64 rows (family, handle) of states the caller owns (a handle 0: the language's none)
        "state_rows_outputs": [o.get("name", "") for o in f.get("outputs") or []
                               if isinstance(o.get("state_family"), str)],
        # the arrays the signature names (a C-only part is no argument), in the arrays' order
        "signature_arrays": [array_plan(a) for a in f.get("arrays") or [] if a.get("name") in signature_arrays],
        # the named values that go to the core among the arrays (`numbers_named`; [] but in a typed language's plan)
        "numbers": list(f.get("numbers") or []),
        "python_required": list(f.get("python_required") or []),
        # the result class's parts: [(attribute, [(field, name)])] (a list of fields names each as itself)
        "result_class_parts": parts,
        # the result class's name (or None) and its parts with their classes: [(attribute, class, [(field, name)])]
        "result_class_name": rc.get("name"),
        "result_class_parts_full": parts_full,
        # audit w743a: the output whose presence makes the answer the class (None: always)
        "result_class_when": rc.get("when"),
        "signature_forms": signature_forms(f, signature),
        # the same with each name's keyword-only mark: [(name, form, keyword_only)]
        "signature_takes": [(name, form, next(s["keyword_only"] for s in signature if s["name"] == name))
                            for name, form in signature_forms(f, signature)],
        # the values the signature names (not an array), in the values' order
        "signature_params": [p.get("name", "") for p in f.get("params") or []
                             if p.get("name", "") in {s["name"] for s in signature if not s["array"]}],
        # (lane wiring-core: a scalar I64 flag's "bool" is not a U8 text: `bool_outputs`)
        # (lane wiring-core: "json_tuple" is Python's tuple of a JSON array: "json" for every other language)
        "text_outputs": [(o.get("name", ""), "json" if o["text"] == "json_tuple" else o["text"])
                         for o in f.get("outputs") or [] if o.get("text") and o.get("kind") != "scalar"],
        # lane wiring-core (parity-main G14 W3): the scalar I64 outputs answered as the language's bool
        "bool_outputs": [o.get("name", "") for o in f.get("outputs") or []
                         if o.get("text") == "bool" and o.get("kind") == "scalar"],
        "state_outputs": [(o.get("name", ""), o.get("kind_name") or "") for o in f.get("outputs") or []
                          if o.get("kind") == "state"],
        "list_arrays": [a.get("name", "") for a in f.get("arrays") or [] if a.get("list")],
        "named_list_arrays": [a.get("name", "") for a in f.get("arrays") or [] if a.get("list") and a.get("named")],
        "position_outputs": [o.get("name", "") for o in f.get("outputs") or [] if o.get("positions")],
        "position_params": [p.get("name", "") for p in f.get("params") or [] if p.get("positions")],
        "dst_pairs": [(p.get("name", ""), p["dst_of"]) for p in f.get("params") or [] if p.get("dst_of")],
        "follows": [(o.get("name", ""), o["dtype_follows"]) for o in f.get("outputs") or []
                    if isinstance(o.get("dtype_follows"), str)],
        # the list outputs (a "list" or "per_item" output): lane adapters-thin, answered as "<output>.<i>" fields
        # nested by "@nesting" (read nested by the output's name). (Deleted, lane w630a: "by_key_outputs", with
        # "fields_by_key" above.)
        "item_list_outputs": [o.get("name", "") for o in f.get("outputs") or []
                              if o.get("list") or o.get("per_item")],
        "structured_params": [(p.get("name", ""), p.get("value", "")) for p in f.get("params") or []
                              if param_plan(p)["structured"]],
    })


def numbers_stated(f, constants):
    """Function `f` of the manifest with the number that each array which also takes one (the schema's "or_number": an
    orbit's mu) has by default, as its "number": what its "default_python" states, a literal or a public constant's name
    (`constants`: {name: value}). `f` itself when it has no such array."""
    if not any(a.get("or_number") for a in f.get("arrays") or []):
        return f

    def number(text):
        return constants[text] if text in constants else float(text)
    return dict(f, arrays=[dict(a, number=number(a["default_python"])) if a.get("or_number") else a for a in f["arrays"]])


def numbers_named(f, by_name=False):
    """Function `f` of the manifest (`numbers_stated`) as a TYPED language offers it: an array that also takes one number is
    the NAMED NUMBER its callers write, at its place in the signature and with its default, and no positional array. The
    parameter made of it holds the array's own entry under "array_form": a language offers the array beside the number, by
    the same name, in its own form. The runtime hands the core an array of rank 0 for a number (a value named in "numbers"
    goes among the arrays), and nothing for a default left as it is, which is the core's own. `f` itself when it has no
    such array.

    `by_name` (a language of POSITIONAL): so is an optional array the schema marks "by_name" (one a function gained after
    callers wrote it: pde.heat's coefficient), a parameter whose value is an "array" alone: a call written without it stays
    as it was."""
    held = {a["name"]: a for a in f.get("arrays") or [] if a.get("or_number") or (by_name and a.get("by_name"))}
    if not held:
        return f
    signature = [dict(s, array=False) if s["name"] in held else s for s in f["signature"]]
    order = [s["name"] for s in signature]
    params = list(f.get("params") or [])
    for name in sorted(held, key=order.index, reverse=True):  # (the last first: each goes before the value that follows it)
        after = set(order[order.index(name) + 1:])
        at = next((k for k, p in enumerate(params) if p["name"] in after), len(params))
        a = held[name]
        params.insert(at, {"name": name, "value": "float" if a.get("or_number") else "array", "doc": a.get("doc", ""),
                           "default": a.get("number"), "array_form": array_plan(a)})
    return dict(f, arrays=[a for a in f["arrays"] if a["name"] not in held], params=params, signature=signature,
                numbers=[n for n in order if n in held])


def array_absent(a):
    """What a function's doc says of an array that may be left out, after its dtypes, where a number and an array share the
    argument's one name: "" for a required one."""
    if a.get("or_number"):
        return ", or one number; default %s" % python_text(a.get("number"))
    return ", optional" if a.get("optional") else ""


#: what a typed language says of a named number that is also an array; each adds its own form of the array
OR_ARRAY = " Or an array: "


def one_state(f):
    """The output of a function whose one output is ONE new state (kind "state": read_h5ad's adata, import_model's program): the
    caller's model of the class the output declares ("kind_name"), where the language has written it. None for any other
    function, which answers its outputs."""
    outs = f.get("outputs") or []
    return outs[0] if len(outs) == 1 and outs[0].get("kind") == "state" and not outs[0].get("conditional") else None


def python_text(value):
    """A default as Python writes it (documentation only): a list as the tuple it is there; a text in its quotes with every
    backslash of it once, as the value holds it (a regular expression reads '(?u)\\b\\w\\w+\\b'), a line break still `\\n`."""
    if isinstance(value, list):
        return "(%s)" % ", ".join(map(python_text, value)) if len(value) != 1 else "(%s,)" % python_text(value[0])
    if isinstance(value, dict):
        return "{%s}" % ", ".join("%s: %s" % (python_text(k), python_text(v)) for k, v in value.items())
    return repr(value).replace("\\\\", "\\") if isinstance(value, str) else repr(value)


#: the escapes that a string literal of Lean, Mojo and Rust has in common (`quoted`)
_ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def quoted(text, control="\\x%02x"):
    """A string literal in double quotes: UTF-8 as it is; the backslash, the quote, the line's end, the return and the tab by
    their letters, any other control character by `control`, the language's form of its number."""
    return '"%s"' % "".join(
        _ESCAPES[ch] if ch in _ESCAPES else control % ord(ch) if ord(ch) < 0x20 or ord(ch) == 0x7F else ch for ch in text)


#: the parameters beside which a doc says what the owner has kernels for, and the owner's list of each (`column_doc`)
COLUMN_LISTS = {"device": "devices", "numeric_mode": "modes"}


def column_doc(owner, name, sentences):
    """The sentence said beside the parameter `name` of an estimator or function: which devices (`device`) or modes
    (`numeric_mode`) it has kernels for, in the language's words (`sentences` {parameter: text with one %s}); "" beside any
    other, and where the owner names none."""
    said = owner.get(COLUMN_LISTS[name]) if name in COLUMN_LISTS else None
    return sentences[name] % ", ".join(said) if said else ""


def table_x(e, methods):
    """What the table form of an estimator's X may hold in its `methods`: "text" (its family reads text and categorical columns
    too), "numbers", or None (none of them takes a table)."""
    if not any(method_of(m)["x_table"] for m in methods):
        return None
    return "text" if e.get("text_x") else "numbers"


#: what a method also takes, by the plan's keys, in the order a doc says it (`method_notes`): a table as X, a rank-4 X, the fit
#: keywords of the estimator given as the parameter it names, the labels of each sample
METHOD_NOTES = ("x_table", "x_rank4", "fit_keywords_of", "label_sets")


def method_notes(m, sentences):
    """The sentences of what a method also takes, in METHOD_NOTES' order, in the language's words (`sentences` {key: text; the one
    of "fit_keywords_of" holds one %s, the parameter}); a key the language says nothing of is passed over."""
    return [sentences[key] % m[key] if key == "fit_keywords_of" else sentences[key]
            for key in METHOD_NOTES if key in sentences and m.get(key)]


def signature_forms(f, signature):
    """HOW EACH SIGNATURE NAME IS TAKEN: [(name, form)] in signature order, form "array" (a required array:
    positional), "array_keyword" (an optional array, or one Python passes as None by position: a keyword defaulting to
    absent), "dst" (an out= value: a keyword, the caller's array written in place), "required" (a required value, or one
    Python requires though the C form has a default: "python_required"), "value" (a value not given: the core's
    default). A signature name with no array or value of the function is not taken."""
    params = {p.get("name", ""): p for p in f.get("params") or []}
    arrays = {a.get("name", ""): a for a in f.get("arrays") or []}
    required = set(f.get("python_required") or [])
    out = []
    for s in signature:
        name = s["name"]
        if s["array"]:
            a = arrays.get(name)
            if a is None:
                continue
            positional = (not a.get("optional") and not a.get("none_positional")) or name in required
            out.append((name, "array" if positional else "array_keyword"))
        else:
            p = params.get(name)
            if p is None:
                continue
            if p.get("dst_of"):
                out.append((name, "dst"))
            elif p.get("required") or name in required:
                out.append((name, "required"))
            else:
                out.append((name, "value"))
    return out


def constant_plan(c):
    """One constant: `full` its dotted public name."""
    return _over(c, {
        "module": c.get("module"),
        "name": c.get("name", ""),
        "full": "%s.%s" % (c.get("module"), c.get("name")) if c.get("module") else c.get("name", ""),
        "value": c.get("value"),
        "form": c.get("form"),
        "doc": c.get("doc", ""),
        # (lane w1243a: its name where a language's constants have one letter case; its own but for two that differ by case)
        "one_case": c.get("one_case") or c.get("name", ""),
    })


#: THE CORE'S FACTS every adapter writes from the manifest (tools/ops/gen_member_schema.py writes each one): the vendor
#: words, the operation codes, the operations that change no state, the 32-bit integer names; with a verify table, the
#: verify test's argument name and the lane word of every test. A manifest without one is a broken manifest: every
#: language's `render` refuses it here, in words naming the fact (agent task w281), never a default of a template's own
MANIFEST_FACTS = {"vendor_codes": dict, "op_codes": dict, "ops_keep_state": list, "int32_names": list,
                  # (the words c_words_header renders for the MATLAB and Lean C files: device, mode, warning class)
                  "device_codes": dict, "mode_codes": dict, "notice_categories": dict,
                  # (what a refusal is: its identifiers and the class words that say one; the Python constants)
                  "error_identifiers": dict}
VERIFY_FACTS = {"verify_test": str, "verify_all": int}


def manifest_facts_check(manifest):
    """Refuse (ValueError) a manifest that lacks one of MANIFEST_FACTS (and VERIFY_FACTS when it has a verify table)
    or holds one of the wrong form, or whose ops_keep_state names an operation op_codes does not. Called once by
    each language's `render` before it reads the manifest."""
    wanted = dict(MANIFEST_FACTS)
    if manifest.get("verify_report"):
        wanted.update(VERIFY_FACTS)
    missing = sorted(k for k in wanted if k not in manifest)
    if missing:
        raise ValueError("the manifest lacks the core's facts %s: it is not one tools/ops/gen_member_schema.py wrote "
                         "(regenerate capi/mojolearn_api.json)" % ", ".join(missing))
    for key, form in sorted(wanted.items()):
        value = manifest[key]
        if not isinstance(value, form) or (form is int and isinstance(value, bool)):
            raise ValueError("the manifest's %s is a %s, not a %s" % (key, type(value).__name__, form.__name__))
    unknown = sorted(set(manifest["ops_keep_state"]) - set(manifest["op_codes"]))
    if unknown:
        raise ValueError("the manifest's ops_keep_state names operations op_codes does not: %s" % ", ".join(unknown))


#: the languages whose compiler tells a number from an array (`numbers_named`); in every other one an argument that takes
#: both takes both under its one name
TYPED = ("cpp", "go", "rust", "lean")
#: those of them that give a function's optional arrays their places among the positional arguments
POSITIONAL = ("cpp", "go")


def language_plans(language, manifest, conformance=None, function_conformance=None):
    """`build_plans` for one language: a typed one's functions as `numbers_named` gives them."""
    return build_plans(manifest, conformance, function_conformance, language)


def build_plans(manifest, conformance=None, function_conformance=None, language=None):
    """THE PLANS of a manifest (module note): {"estimators", "functions", "constants": [plans in manifest order],
    "words": the core's words and versions, "verify": the verify tables or None, "conformance",
    "function_conformance": the replay data as given (test data, not the manifest; a renderer writes it in its
    language)}."""
    verify = None
    if manifest.get("verify_report"):
        verify = {"report": manifest["verify_report"], "coverage": manifest["verify_coverage"],
                  "outcomes": manifest["verify_outcomes"], "kinds": manifest["verify_kinds"],
                  # 2026-12-14: the answer words (a row's `answer` code), {} from a manifest before them
                  "answers": manifest.get("verify_answers") or {},
                  "tamper": manifest["verify_flags"]["tamper"],
                  # the optional argument naming one verify test (its lane by mojolearn_verify_find), and the lane
                  # word of every test when it is absent
                  "test": manifest["verify_test"], "all": manifest["verify_all"]}
    constants = {c["name"]: c["value"] for c in manifest.get("constants") or [] if _is_number(c.get("value"))}
    functions = [numbers_stated(f, constants) for f in manifest.get("functions") or []]
    return {
        "estimators": [estimator_plan(e) for e in manifest.get("estimators") or []],
        "functions": [function_plan(numbers_named(f, language in POSITIONAL) if language in TYPED else f) for f in functions],
        "constants": [constant_plan(c) for c in manifest.get("constants") or []],
        "words": {
            "schema_hash": manifest.get("schema_hash", ""),
            "schema_hash_or_none": manifest.get("schema_hash"),
            "abi_version": manifest.get("abi_version", 0),
            "package_version": manifest.get("package_version", ""),
            # the names whose integers are 32-bit by definition (core/schema/int_ranges/int_ranges.json; every other
            # integer is 64-bit exact): R's integer for those, an exact carrier for the rest
            "int32_names": list(manifest.get("int32_names") or []),
            "inputs": manifest.get("inputs"),
            "outputs": manifest.get("outputs"),
            "roles": manifest.get("roles"),
            "estimator_list_words": manifest.get("estimator_list_words") or DEFAULT_LIST_WORDS,
            "estimator_list_words_stated": manifest.get("estimator_list_words"),
            "classes_labels": manifest.get("classes_labels", -1),
            "value_kinds": manifest.get("value_kinds"),
            "value_lent": (manifest.get("value_flags") or {}).get("lent", 0),
            # every top-level word table as the manifest states it (absent ones absent)
            "stated": {k: v for k, v in manifest.items() if k not in ("estimators", "functions", "constants")},
        },
        "verify": verify,
        "conformance": conformance,
        "function_conformance": function_conformance,
    }


# ---- a template's helper takes a plan, or the manifest's entry (a test hands one over), whose plan it then is: told apart by a
# key that only the plan has


def plans_of(x):
    """The plans: `x` itself, or the plans of a manifest."""
    return x if "words" in x else build_plans(x)


def estimator_of(e):
    """An estimator plan, or the plan of a manifest estimator."""
    return e if "json_answers" in e else estimator_plan(e)


def method_of(m):
    """A method plan, or the plan of a manifest method."""
    return m if "call_form_known" in m else method_plan(m)


def param_of(p):
    """A value plan, or the plan of a manifest param."""
    return p if "has_default_number" in p else param_plan(p)


def function_of(f):
    """A function plan, or the plan of a manifest function."""
    return f if "signature_takes" in f else function_plan(f)


def _input_name(i):
    return i["name"] if i["name"] is not None else "?"


def method_left_reason(mp, rules=OFFER_RULES):
    """Why a language does not offer the method plan `mp`, or None (offered), by the language's `rules` (OFFER_RULES:
    offer.method_reason's reading)."""
    if mp["c_pending"]:
        return "C path: %s" % mp["c_pending"]
    if rules["check_is_function"] and mp["public"] == "check":
        return "the top-level check(estimator, X, method=...) function is this method (the core's check driver)"
    if rules["admit_kinds"] and mp["call"] == "admit":
        other = [o["kind"] for o in mp["outputs"] if o["kind"] not in ADMIT_KINDS]
        if other:
            return "an output of kind %s, which no runtime receives" % ", ".join(sorted(set(map(str, other))))
        return None
    if any(i["scalar"] for i in mp["inputs"]):
        return "takes a scalar argument (%s): its C encoding is open (spec C23, Q4)" % ", ".join(
            _input_name(i) for i in mp["inputs"] if i["scalar"])
    other = [_input_name(i) for i in mp["inputs"] if i["name"] not in rules["inputs"]]
    if other:
        return "takes %s: %s" % (", ".join(other), rules["input_word"])
    x = next((i for i in mp["inputs"] if i["name"] == "X"), None)
    # (lane w620c: a rank-0 X "[]" counts no comma, as a vector "[o]" does: never offered by a rule that takes 0 commas)
    if x is not None and x["shape"] and (x["shape"] == "[]" or x["shape"].count(",") not in rules["x_commas"]):
        return "takes X of shape %s: %s" % (x["shape"], rules["x_word"])
    return None


def offered_without_fit(ep, rules=OFFER_RULES):
    """True when the estimator plan is a class the language offers without a fit of its own (rules "fitless")."""
    if not rules["fitless"]:
        return False
    if ep["predict_only"] or ep["constructs"]:
        return True
    mark = "call" if rules["fitless"] == "admit" else "rich"
    return (not any(m["name"] == "fit" for m in ep["methods"])
            and any((m["call"] == "admit") if mark == "call" else m["rich"] for m in ep["methods"]))


def estimator_left_reason(ep, rules=OFFER_RULES, method_reason=None):
    """Why a language does not offer the estimator plan `ep`, or None (offered), by the language's `rules`
    (OFFER_RULES: offer.estimator_reason's reading); `method_reason` the language's reading of its fit (default
    `method_left_reason` by the same rules)."""
    if ep["c_pending"]:
        return "C path: %s" % ep["c_pending"]
    if not ep["routed"]:
        return "its family has no core route yet"
    if ep.get("role") in ("spec", "splitter"):
        return None
    if offered_without_fit(ep, rules):
        return None
    fit = next((m for m in ep["methods"] if m["name"] == "fit"), None)
    if fit is None:
        return "no fit method"
    why = method_reason(fit) if method_reason is not None else method_left_reason(fit, rules)
    return "fit %s" % why if why else None


#: (lane core9: STALE as a rule, kept only while julia_template.py:1317 reads it; its lane drops the read.) The C
#: library takes a call's y for every operation and ignores a y the method reads none of (capi `_y_unread`, plain and
#: named calls alike), so plan.py no longer limits which calls send y
Y_CALL_OPS = ("SCORE", "TRANSFORM")
#: the dtypes of a rows output a buffer runtime writes
BUFFER_ROW_DTYPES = ("F32", "F64", "I32", "I64", "labels", None)


def positional_refusal_text(refusal, language):
    """The words of a `positional_head` refusal."""
    if refusal[0] == "none":
        return "the manifest gives no positional order (regenerate it: tools/ops/gen_member_schema.py)"
    return "its positional order %s puts %s where the %s rule has a keyword" % (refusal[1], refusal[2], language)


def buffer_method_reason(mp, rules):
    """THE BUFFER RUNTIME'S OFFER RULE (a runtime that writes a method's one sized output into the caller's buffer, or
    reads every output of a RESULT, and passes the inputs of `rules["inputs"]`; the Julia runtime): why it has no form
    for the method plan, or None. `rules["language"]` names the language in the words. A rich method passes writable arrays by pointer. A method of
    several outputs not read from a RESULT, a scalar input, an input no argument carries, a positional order the head
    rule cannot express, class-code y, a y outside fit / SCORE / TRANSFORM, the model from a non-fit, a rows output of
    more than two axes or another dtype, another output form: not offered."""
    language = rules["language"]
    if mp["c_pending"]:
        return "C path: %s" % mp["c_pending"]
    if mp["rich"]:
        return None
    form = mp["output_form"]
    outputs = mp["outputs"]
    if form != "result" and len(outputs) > 1 and mp["route"] != "result":
        return ("gives %s into the caller's buffers: the C library sizes a method's first output only "
                "(mojolearn_member_outputs; no entry answers a second output's extents)" % ", ".join(
                    o["name"] for o in outputs))
    if any(i["scalar"] for i in mp["inputs"]):
        return "takes a scalar argument (%s): its C encoding is open (spec C23, Q4)" % ", ".join(
            i["name"] for i in mp["inputs"] if i["scalar"])
    other = [i["name"] for i in mp["inputs"] if i["name"] not in rules["inputs"]]
    if other:
        return ("takes %s: no argument of the C library carries it (the header names its input bit, no entry takes "
                "the array)" % ", ".join(other))
    if mp["head_refusal"]:
        return positional_refusal_text(mp["head_refusal"], language)
    y = next((i for i in mp["inputs"] if i["name"] == "y"), None)
    if y is not None and y["class_codes"] and not y["labels"] and mp["op"] in ("FIT", "PARTIAL_FIT"):
        # the core takes a classifier's NUMERIC labels and encodes them (MOJOLEARN_CLASSES_LABELS); audit w660a (method
        # parity): a FIT's only, as go_template.go_method_reason refuses it: a non-fit method's y of class codes
        # (LabelEncoder.inverse_transform, EllipticEnvelope.score) is passed as given, the core reading it where the
        # method does (capi `_y_unread`), as Go's Model.callResult passes it
        return "its y is class codes the core does not take as labels here: encoding labels is the core's"
    # (lane core9: the "takes y outside fit, score and transform" refusal is deleted: every call passes its y, the
    # core reads it where the method does, capi `_y_unread`)
    if form == "self" and mp["op"] not in ("FIT", "PARTIAL_FIT"):
        return "returns the model from an operation that is not a fit: the runtime has no such call"
    # (Deleted, lane w660: "one number from an operation that is not SCORE: mojolearn_member_call answers a value for
    # SCORE only". The runtime's call is mojolearn_member_call_named, and such a method is the runtime's scalar call
    # (julia_template.py `scalar_call`, src/runtime.jl `_one_number`): the RESULT's one field, else the value word, as
    # Go's `scalarAs` reads it.)
    if form == "rows" and mp["route"] == "core":
        if mp["output_columns"] is None:
            return "an output of shape %s: the runtime writes a vector or a matrix" % mp["output_shape"]
        # (audit w660a: the runtime's own rows dtypes when its rules name them, `rules["row_dtypes"]`: Julia's C64)
        if mp["output_dtype"] not in rules.get("row_dtypes", BUFFER_ROW_DTYPES):
            return "an output of dtype %s has no %s array form here" % (mp["output_dtype"], language)
    if form not in ("self", "rows", "scalar", "result"):
        return "an output of form %s has no %s form" % (form, language)
    # a training output of any width is offered: the core sizes it before the fit or refuses in its words
    return None


def call_args(mp):
    """THE DATA ARGUMENTS of a buffer call (the head rule): {"x": X positional, "x_optional": X may be omitted, "y": y
    positional, "weight": sample_weight a keyword sent with the call (a fit's; a SCORE's), "send_y": the call passes the
    y it is given (a fit's; SCORE's and TRANSFORM's)}."""
    head = mp["head"]
    names = {i["name"]: i for i in mp["inputs"]}
    has_x = "X" in head
    has_y = "y" in head
    fit = mp["op"] in ("FIT", "PARTIAL_FIT")
    return {"x": has_x, "x_optional": bool(has_x and names.get("X", {}).get("optional")), "y": has_y,
            "weight": mp["takes_weight"] and (fit or mp["op"] == "SCORE"),
            "send_y": has_y, "fit": fit}  # lane core9: y sent whenever the method states one (capi `_y_unread`)


def offered_plans(estimators, rules=OFFER_RULES):
    """THE SHARED OFFER over estimator plans, as offer.offered reads the manifest: (offered, left). An estimator that
    `estimator_left_reason` refuses by the same `rules` is left (the shared `reason` refused every fit on a vector X, so Mojo,
    whose rules take one, had no ProphetForecaster); of the others, each method `method_left_reason` refuses is left; an
    offered estimator is a copy of its plan carrying `offered_methods` (in order). `left` [(estimator, None or method,
    reason)]."""
    left = []
    return offer(estimators, lambda e: estimator_left_reason(e, rules), lambda e: dict(e, offered_methods=offer_parts(
        e, e["methods"], lambda m: (m, method_left_reason(m, rules)), left)), left), left


def offer(estimators, reason, made, left):
    """WHAT A LANGUAGE OFFERS: of the estimator plans, in order, what `made(e)` answers of each for which `reason(e)` says nothing
    (its copy, with what it offers of its parts); one with a reason is added to `left` (estimator, None, reason). A `made`
    that finds a reason of its own adds it to `left` and answers None."""
    out = []
    for e in estimators:
        why = reason(e)
        if why:
            left.append((e["name"], None, why))
            continue
        kept = made(e)
        if kept is not None:
            out.append(kept)
    return out


def offer_parts(e, parts, judge, left, said="%s"):
    """The methods or attributes of an estimator that a language offers, in order: `judge(part)` answers (what is kept of it,
    why it is not offered or None); one with a reason is added to `left` (estimator, its name as `said` writes it, reason)."""
    out = []
    for part in parts:
        kept, why = judge(part)
        if why:
            left.append((e["name"], said % part["name"], why))
        else:
            out.append(kept)
    return out


# ---- THE TYPED ENTRIES THE FORMS TEST CALLS (tools/ops/adapter_forms.sh; the stand-in library answers them) --------
#
# The cases, the values they send and every record line their tests check are NOT made here: they are the expected
# calls the schema alone gives (src/capi/tests/stand_in/expected_calls.json, written by tools/ops/gen_expected_calls.py,
# which imports nothing of this package), read by forms_cases below through adapter_templates/forms_expect.py. A
# template's plans only spell how its language calls each case, so a mistake in these plans shows as a record that
# differs instead of reappearing in the expectation.

# ---- THE LIBRARY'S FUNCTIONS IN A SESSION (lane w885: s.fft.rfft(x); autograd/function_bind.mojo binds the arguments) ----


def in_session(f):
    """Whether function `f` (its plan) can be a call of a Session: it answers more than objects, and writes no array of
    the caller's that it requires (nn.init's tensor)."""
    return (any(o.get("kind") != "state" for o in f["outputs"])
            and not any(a.get("inplace") and not a.get("optional") for a in f["arrays"]))


def session_names(functions):
    """({the first word of a module's path: its functions' paths}, [the top-level functions' names]) of the functions a
    Session can call: what a Session offers by name beside its own methods, in every language."""
    modules, top = {}, []
    for f in functions:
        if not in_session(f):
            continue
        if "." in f["path"]:
            modules.setdefault(f["path"].split(".")[0], []).append(f["path"])
        else:
            top.append(f["path"])
    return modules, sorted(top)


#: the estimator class a state handle argument is made of (with its defaults): expected_calls.json "state_class"
FORMS_STATE_CLASS = "KMeans"


def forms_cases(offered_functions, offered_estimators, language):
    """THE FORMS TEST'S TYPED CASES: {"functions", "estimators", "session_calls"}, read from the expected calls the schema alone
    gives (src/capi/tests/stand_in/expected_calls.json, tools/ops/gen_expected_calls.py; adapter_templates/forms_expect.py),
    never computed from the plans: they decide only how a language CALLS each case. Every case is a case of every language;
    one that `offered_*` (what holds the names a language offers, or a function of the case) lacks and that no exclusion
    names is a gap that fails tools/ops/gen_adapters.py."""
    from adapter_templates import forms_expect
    return forms_expect.cases(language, offered_functions, offered_estimators)
