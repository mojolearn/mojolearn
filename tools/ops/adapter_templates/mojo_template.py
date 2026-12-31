# SPDX-License-Identifier: Apache-2.0
"""THE MOJO TEMPLATE (tools/ops/gen_adapters.py --lang mojo; lane ADAPTER-GEN).

Writes mojo_api/estimators_generated.mojo from capi/mojolearn_api.json: one struct per schema estimator over the
runtime's `Member` (mojo_api/member.mojo, hand-written), made BY NAME (the core's defaults, checks, refusal texts
and stages), with keyword defaults from the manifest, one method per manifest method (fit, predict, transform,
...: the operation and inputs from the manifest) and one typed accessor per fitted attribute (read by name: the
core knows where it is stored).

Mojo's idiom (the only per-language knowledge here): a value type becomes a Mojo type (VALUE_TYPES); a parameter
whose only values are ones a Mojo program cannot hold (an array, None alone) is not offered and takes its default;
data is a row-major `List[Float32]` with its (rows, cols), class codes a `List[Int32]` with their class count. Lane
CORE-ADMIT: a method whose y may be NUMERIC labels (the manifest's input "labels") gets the overloads taking them as
a `List[Float64]` (the core encodes them; `predict_labels` returns them), and the fit method's keyword params are
keyword-only `Optional[...] = None` arguments (None: not given) of every fit form.

Lane A2-R (ABI 9 amended): a method whose y may be labels also takes TEXT labels (`y: List[String]`, fit and score:
Member.fit_text / score_text; the core encodes them) and a predict of class codes gets `<name>_text` (the class index
mapped through classes_); every output is sized by the core (Member.outputs: a query by its schema rule, a fit output
asked of the unfitted state), so no width is guessed and no fit output is left out for its shape. The conformance
cases are replayed once, by the C program (2026-12-14: the Mojo adapter's replay, conformance_runner.mojo, is deleted;
the adapter's test is its forms test over the stub library, src/mojo_api/tests/stub_forms.mojo).

Lane mojo-link-c (2026-12-11): the Mojo adapter links the built C library like every other language. This template
also writes mojo_api/capi_extern.mojo from the headers (`extern_text`: an `external_call` wrapper per C entry the adapter
calls, EXTERN_CALLS, and the header words it names, EXTERN_WORDS), and the generated files import nothing of the core.

Lane SCHEMA-GEN (spec 3.2 step 5): only the estimators and methods tools/ops/adapter_templates/plan.py offers, less
what Mojo has no form for (`mojo_reason`, `method_left`), each left-out item listed in the generated file's header;
ARRAY / DICT / LIST parameters (the ARRAY note at VALUE_TYPES); QUERY methods through `Member.call` (C24); a required parameter
(C7) has no default.

A RENDERER (lane plans, 2026-12-07): `render` turns the manifest into call plans once (plan.build_plans) and this
module reads only plans: the shared offer (plan.offered_plans), call forms, held / delivered arrays, attribute answers
and tuple-text values are the plan's; what stays here is Mojo's idiom (its types, names and Member's forms:
`mojo_reason`, `named_reason`).
"""
import json
import re

from adapter_templates import names
from adapter_templates import plan
from adapter_templates import cross_language
from adapter_templates import forms_expect
from adapter_templates import unread
from adapter_templates import views
# lane mojo-link-c: the one header reader (its parse_header) for mojo_api/capi_extern.mojo (`extern_text`)
from adapter_templates import rust_template

LANG = "mojo"

#: THE COMPACT GENERATED FORM (docs/plans/WAITING_ON_2026-12-09.md section 1c, eighth item; lanes thin6-g3 and
#: mojo-compact; the one form since 2026-12-10, its switch COMPACT_COMMON and the repeated-methods form deleted): the
#: methods every generated estimator struct repeated (clone, digest, training_digest, runtime_numeric_mode,
#: runtime_vendor; load and save_bytes where the model file serves the class) are written ONCE as default methods of two
#: traits (`COMPACT_TRAITS`: MojolearnModel, MojolearnModelFile). Each struct adopts one and writes only its required
#: methods: `core_words` (and, for a model-file class, the static `class_name`). Same public names and signatures; a
#: trait default is called as a struct's own method, on the struct, through a generic `[T: MojolearnModel]` and, for
#: the static `load`, as `T.load(bytes)`.
#: THE REQUIRED METHOD ANSWERS A VALUE: `core_words(self) -> MemberWords` (mojo_api/member.mojo: the Member's family,
#: handle and class bytes' address and length, a borrow valid for the call). The first design's `core_member(ref self)
#: -> ref [self] Member` is refused by the toolchain ("cannot return reference with incompatible origin",
#: ~/mojolearn-evidence/briefs-20261210/trait-trial-original.log); src/mojo_api/tests/trait_default_trial.mojo
#: exercises every form written here. No default releases or replaces the state (MemberWords' docstring).
#: Two structs write a default over (the override the trial exercises), each by a fact of its plan: a struct whose
#: construction lends float32 buffers (`lends_f32`) writes `clone` as `self.member.clone()` (the pins are the Member's,
#: not in the words: the LENT rule), and a model-file struct with a core member named `load` (Sequential's constructor)
#: writes `load(bytes)` itself beside that overload (STRUCT_OVERLOADS).
#: Expected size against the generated file at 561dbb7cb4 (56,771 lines, 406 estimator structs, 73 with a model file,
#: 12 lending): -20 per struct (five methods of four lines), -9 per model-file struct (load 5, save 4), +3 per struct
#: (core_words), +4 per model-file struct (class_name), +4 per lending struct (clone), +5 for Sequential's load, +47
#: once (the traits): 56,771 - 8,120 - 657 + 1,218 + 292 + 48 + 5 + 47 = about 49,600 lines.

#: The traits written once (after the imports): the bodies are the ones each struct wrote, over its Member's words.
COMPACT_TRAITS = [
    "",
    "",
    "trait MojolearnModel:",
    '    """What every generated estimator struct answers through its Member, written once (each struct answers '
    '`core_words`: its Member\'s state words, mojo_api/member.mojo MemberWords, a borrow for the call)."""',
    "",
    "    def __init__(out self, *, var wrapped: Member):",
    "        ...",
    "",
    "    def core_words(self) -> MemberWords:",
    "        ...",
    "",
    "    def clone(self) raises -> Self:",
    '        """scikit-learn\'s clone: a new unfitted model of this class with the same parameters."""',
    "        return Self(wrapped=self.core_words().clone())",
    "",
    "    def digest(self) raises -> String:",
    '        """The fitted digest (64 lowercase hex digits; core/fitted_digest.mojo): the same fit gives the same '
    'digest on every column."""',
    "        return self.core_words().digest()",
    "",
    "    def training_digest(self) raises -> String:",
    '        """The training digest (64 lowercase hex digits over the training records)."""',
    "        return self.core_words().training_digest()",
    "",
    "    def runtime_numeric_mode(self) -> String:",
    '        """Python\'s numeric_mode_used(): "identical" or "fast"."""',
    "        return member_used_mode_name(self.core_words().used()[2])",
    "",
    "    def runtime_vendor(self) raises -> String:",
    '        """Python\'s vendor_used(): "cpu", "metal", "cuda" or "hip"."""',
    "        return member_used_vendor_name(self.core_words().used()[1])",
    "",
    # (wave 32: the estimator-valued parameter form, mojo_api/member.mojo MemberWords.estimator_value; Pipeline,
    # ColumnTransformer and every meta-estimator were unusable from Mojo)
    "    def estimator_value(self) -> SchemaValue:",
    '        """This model as an estimator-valued parameter of another model or a function (a meta-estimator\'s base; '
    'a list of them through EstimatorList, a nested value\'s leaf through TreeValue.estimator)."""',
    "        return self.core_words().estimator_value()",
    "",
    "",
    "trait MojolearnModelFile(MojolearnModel):",
    '    """A generated estimator whose class the model file serves: `load` and `save_bytes`, written once."""',
    "",
    "    @staticmethod",
    "    def class_name() -> String:",
    "        ...",
    "",
    "    @staticmethod",
    "    def load(bytes: List[UInt8]) raises -> Self:",
    '        """A fitted model of this class from a model file\'s bytes (`save_bytes`, or the Python package\'s '
    'save_bytes); a file of another class is refused in the core\'s words."""',
    "        return Self(wrapped=Member.load_as(bytes, Self.class_name()))",
    "",
    # (audit w685a: the bytes form is save_bytes, Python's runtime name: a class's own core method save(path, ...),
    # Sequential.save(path, *, optimizer) and LanguageModelTrainer.save(path), then never meets it; a zero-argument
    # save() beside save(*, path=None, optimizer=None) was one call two overloads could answer)
    "    def save_bytes(self) raises -> List[UInt8]:",
    '        """The model file\'s bytes (the Python package\'s format, its save_bytes); `load` reads them back."""',
    "        return self.core_words().save()",
]

#: The trait methods a struct writes over when a core member of the same name is an overload beside it (the core's
#: static constructor `load(keys, values)` of a model-file class): the struct writes the default's body itself, so the
#: overload set is the struct's own (the override form the trial exercises), never a default beside a struct overload.
#: (audit w685a: lane w685's "save" here is gone with the helper's rename to save_bytes: nothing overloads it now)
STRUCT_OVERLOADS = ("load",)
# repository-relative (gen_adapters.py writes the repository / key): the Mojo adapter tree is under src/ since 2026-12-09
OUT = "src/mojo_api/estimators_generated.mojo"
# (lane adapters-thin Layer 3: REPO is gone with case_path_value; the runner reads a case's file at run time)

# manifest value type -> (Mojo type, named-value helper of mojo_api/member.mojo)
VALUE_TYPES = {
    "bool": ("Bool", "named_bool"),
    "int": ("Int", "named_int"),
    "float": ("Float64", "named_float"),
    "str": ("String", "named_text"),
    "int|None": ("Optional[Int]", "named_opt_int"),
    "float|None": ("Optional[Float64]", "named_opt_float"),
    "str|None": ("Optional[String]", "named_opt_text"),
}
NOT_OFFERED = {"None"}                          # only None (the default) is accepted: the core's default holds
MULTI = "Value"                                 # any other union of scalars: mojo_api/member.mojo Value
TUPLE_PREFIX = "Tuple["                         # a fixed-length number tuple ("tuple" with its "length")
# ABI 8 (spec C5 / C6; lane SCHEMA-GEN): an ARRAY parameter (its value type's only non-None part is "array") is
# `Optional[List[Float64]]` row-major with `<name>_cols` (0: a vector), named_array; a DICT parameter ("dict" alone)
# is `<name>_keys: Optional[List[String]]` with `<name>_values`, named_dict (text keys: the option dicts); a LIST
# parameter ("list" alone) is `Optional[List[Float64]]`, named_numbers. In a union with scalars the array / dict /
# list forms are not offered (Value holds scalars): the scalar forms are.
ARRAY, DICT, LIST = "array", "dict", "list"
# (2026-12-17) a list by its items (plan.list_items): numbers are LIST (`List[Float64]`, named_numbers); texts and
# lists of whole numbers their own types; a list of any form a `Value`
LIST_FORMS = {"text": ("List[String]", "named_texts"), "integer_lists": ("List[List[Int64]]", "named_integer_lists")}
# a list of byte strings ("bytes": a vocabulary's tokens, which may hold NUL): `List[List[UInt8]]`, named_bytes
BYTES_LIST = ("List[List[UInt8]]", "named_bytes")
LIST_FORM_TYPES = {ty for ty, _helper in LIST_FORMS.values()} | {BYTES_LIST[0]}
# the output element types a generated method returns, by the manifest's dtype
# (lane w646, method parity: "I64" added, a rows output of int64 words, a forest's apply, a classifier's predict of
# int64 labels: Member.call_sized[DType.int64]; was LEFT "an output of dtype I64 has no Mojo form here", 10 methods)
ELEMENTS = {"F32": ("Float32", "MEMBER_F32", "0.0"), "I32": ("Int32", "MEMBER_I32", "0"),
            "I64": ("Int64", "MEMBER_I64", "0"),
            "F64": ("Float64", "MEMBER_F64", "0.0"), "labels": ("Float64", "MEMBER_F64", "0.0")}


def mojo_literal(value, mojo_type):
    """The Mojo literal of a default for a parameter of `mojo_type`. A number default of a FLOAT parameter (`Float64`,
    `Optional[Float64]`) is written as a float literal whatever the schema's spelling (`2`, `-1`, `1000`): an integer
    literal does not convert to `Optional[Float64]` (Mojo converts it to Float64 or to Optional, not both in one step;
    `mojo precompile` refused OPTICS's `p: Optional[Float64] = 2`, which a program that never builds OPTICS did not
    see)."""
    if value is None:
        return "None"
    if value is True:
        return "True"
    if value is False:
        return "False"
    base = mojo_type[len("Optional["):-1] if mojo_type.startswith("Optional[") else mojo_type
    if base == "Float64" and isinstance(value, (int, float)):
        return repr(float(value))
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, int):
        return str(value)
    return json.dumps(value)


def param_type(p):
    p = plan.param_of(p)
    if p["value"] in NOT_OFFERED:
        return None, None
    if p["named_value"]:
        # lane forms-b (plan "named_value": MultiLabelBinarizer classes): the value as the caller's list holds it, a
        # `Value` (Value.integers exact, Value.texts, Value.array numbers), read back as given
        return MULTI, None
    if p["value"] in VALUE_TYPES:
        return VALUE_TYPES[p["value"]]
    if p["value"] == "tuple":
        if not p["has_length"]:
            # a tuple of no fixed length (hidden_layer_sizes, an order of any size): a list of numbers
            return LIST, "named_numbers"
        return TUPLE_PREFIX + ", ".join(["Float64"] * p["length"]) + "]", None
    if p.get("reading") == "param_grid":
        # (wave 33) a search's param_grid / param_distributions ("dict|list"): ONE TREE value, Value.tree(TreeValue: a
        # dict of candidate lists, or a list of such dicts), which the core takes out of the named values and checks in
        # scikit-learn's words (core/member_host_params.mojo member_host_grid_value; the Rust adapter's `grid`). Was not
        # offered (a union of dict / list forms only), so GridSearchCV and the other searches could not be fitted
        return MULTI, None
    parts = set(p["value"].split("|")) - {"None"}
    if parts == {ARRAY}:
        return ARRAY, "named_array"
    if parts == {DICT}:
        return DICT, "named_dict"
    if p.get("bytes") and parts and parts <= {LIST, "tuple"}:
        # (2026-12-17) byte strings (Tokenizer(tokens, merges)): were typed List[Float64] in the constructor, so the
        # tokenizer could not be made from Mojo
        return BYTES_LIST
    if parts == {LIST}:
        # (2026-12-17) by its items: was always numbers, so a list of texts or of id lists could not be given
        if p.get("items") == "any":
            return MULTI, None
        return LIST_FORMS.get(p.get("items"), (LIST, "named_numbers"))
    if parts & {"estimator", "estimator_list"}:
        # (wave 32) a nested estimator or a list of them, alone or in a union with other forms: a `Value`
        # (mojo_api/member.mojo): Value.estimator(model.core_words()), Value.estimators(EstimatorList: Pipeline's
        # steps), Value.tree(TreeValue with estimator leaves: ColumnTransformer's (name, transformer, columns)
        # tuples), or the union's scalar forms (Value.text("passthrough"), Value.integer(5), Value.none()). Was not
        # offered ("no Mojo form in the runtime yet", pass 3), or offered as its one scalar type: Pipeline,
        # ColumnTransformer and every meta-estimator could not be made from Mojo
        return MULTI, None
    scalars = parts - {ARRAY, DICT, LIST}
    if not scalars:
        return None, None   # a union of array / dict / list / estimator forms only: not offered (the default holds)
    if len(scalars) == 1:
        # one scalar type beside array / dict / list forms: that type (KMeans init 'k-means++' as before)
        key = next(iter(scalars)) + ("|None" if "None" in p["value"].split("|") else "")
        if key in VALUE_TYPES:
            return VALUE_TYPES[key]
    return MULTI, None


def literal_fits(p, mojo_type):
    """Can the parameter's default be written as a literal of `mojo_type` (and is it not required)?"""
    p = plan.param_of(p)
    if p["required"] or p["has_default_number"]:
        return False
    value = p["default"]
    base = mojo_type[len("Optional["):-1] if mojo_type.startswith("Optional[") else mojo_type
    if value is None:
        return mojo_type.startswith("Optional[")
    if base == "Bool":
        return isinstance(value, bool)
    if base == "Int":
        return isinstance(value, int) and not isinstance(value, bool)
    if base == "Float64":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if base == "String":
        return isinstance(value, str)
    return False


#: lane forms-b (ABI 15, PW-4): the family whose construction reads its float32 array values IN PLACE (the C entry's
#: f32_lends: NN_BLOCK, the Mamba / Transformer blocks' and states' pieces); its ARRAY params take a List[Float32] the
#: Member pins (mojo_api/member.mojo `lend_f32`)
LENDS_F32_FAMILIES = ("NN_BLOCK",)


def lends_f32(e):
    """True for an estimator plan of a family that reads lent float32 views in place (LENDS_F32_FAMILIES)."""
    return e.get("family") in LENDS_F32_FAMILIES


def mojo_varargs(e):
    """lane w664 (the manifest's class-level "varargs", plan `varargs_param`: Sequential's `layers`): the parameter
    whose items the second constructor takes as its positional arguments, for a plain construction (no held, delivered
    or data form); None for every other class (its constructor text unchanged)."""
    vp = e.get("varargs_param")
    if vp is None or e.get("held") or e.get("dict_delivered") or e.get("construct_fit") is not None:
        return None
    return vp


def sequence_method(e):
    """lane w664a (the manifest's "sequence_of", plan `sequence_of`: Sequential.layers): the method of no input it names,
    served through `Member.call_named` (its answer a NamedOutputs), or None (every other class)."""
    seq = e.get("sequence_of")
    if not seq:
        return None
    return next((m for m in e.get("named_methods", []) if m["name"] == seq and not m.get("protocol")
                 and not m.get("inputs")), None)


def sequence_text(e):
    """lane w664a: Python's len(model) and model[i] in Mojo's protocol names (MOJO_PROTOCOL: __len__, __getitem__),
    over the "sequence_of" method's answer: the core's list, the RESULT's root "" (NamedOutputs.count: its item count).
    `__getitem__(i)` answers item i (from 0) as a NestedItem (mojo_api/member.mojo: the RESULT owned, the item's fields
    read by their place). Each is one call of the method, as Python's len(model) is; nothing is counted or built here.
    Every other class: no line."""
    m = sequence_method(e)
    if m is None:
        return []
    every = list(e["offered_methods"]) + list(e.get("named_methods", []))
    if any(x.get("protocol") in ("len", "getitem") for x in every):
        raise ValueError("mojo_template: %s states sequence_of %s and a len / getitem protocol method: both would be its "
                         "__len__ / __getitem__" % (e["name"], m["name"]))
    get = method_ident(m)
    return ["", "    def __len__(mut self) raises -> Int:",
            '        """Python\'s len(model): the number of items `%s` answers (the core\'s list)."""' % get,
            '        return max(self.%s().count(""), 0)' % get,
            "", "    def __getitem__(mut self, i: Int) raises -> NestedItem:",
            '        """Python\'s model[i]: item i (from 0) of `%s`\'s answer, its fields read by their place '
            '(NestedItem)."""' % get,
            "        var answer = self.%s()" % get,
            '        var n = answer.count("")',
            "        if i < 0 or i >= n:",
            '            raise Error("IndexError: index " + String(i) + " is out of range for " + String(n) + " items")',
            "        return NestedItem(answer^, String(i))"]


def init_text(e):
    """The constructor, and (lane w664, `mojo_varargs`) for a varargs class a second one taking the list's items as
    its positional arguments: `Sequential(lin.core_words(), relu.core_words(), numeric_mode="identical")`, Mojo's
    homogeneous variadic of the models' words (`first: MemberWords, *rest: MemberWords`: at least one, so `Sequential()`
    is the first constructor's alone and no two forms take equal required arguments), gathered once into the
    EstimatorList the first form's `layers=Value.estimators(...)` takes: the same named value, the same C call; its
    other arguments and body are the first's. The words are handles the core copies at construction."""
    out = _init_text(e)
    if mojo_varargs(e) is not None:
        out += [""] + _init_text(e, varargs=True)
    return out + [
        # ABI 11 (decision (m)): a Member the core made (a loaded file, a clone) as this struct (load / clone)
        "", "    def __init__(out self, *, var wrapped: Member):",
        '        """This estimator over a state the core made and named %s (`load`, `clone`)."""' % e["name"],
        "        self.member = wrapped^"]


def _init_text(e, varargs=False):
    """One constructor (`init_text`). Every default is a LITERAL (AGENTS.md part 6: no call as a default argument
    value; lane AUDIT-GEN): a parameter of one Mojo type takes the manifest's default as its literal; a parameter of
    several types (`Value`) or a number tuple is `Optional[...] = None`, where None means NOT GIVEN, so the core's
    schema default applies (`Value.none()` is Python's None). `varargs`: the varargs form (`init_text`)."""
    vp = mojo_varargs(e) if varargs else None
    args = []
    body = ["        var keys = List[String]()", "        var values = List[SchemaValue]()"]
    star = False
    unset = []
    lent_f32 = []  # lane forms-b: the params lent as float32 pins (`lends_f32`)
    if lends_f32(e):
        body.append("        var pins = List[ArcPointer[List[Float32]]]()")
    if e.get("construct_fit") is not None:
        # ABI 11 (sigspec T1, "construct_input": "data"): Python's constructor takes the data and fits
        args += ["data: List[Float32]", "data_rows: Int", "data_cols: Int"]
    held = {h["param"]: h["method"] for h in e["held"]}
    delivered = {d["param"]: d["method"] for d in e["dict_delivered"]}
    given = set(held) | set(delivered)   # (2026-12-17) the params the constructor takes (plan.check_required_given)
    after = []
    for p in e["params"]:
        if p.get("reading") == "named_arrays":
            continue   # lane wire-gen (nn3 construct_with): an array block, never a named value (mojo_offered LEFTs it)
        if vp is not None and p["name"] == vp["name"]:
            # lane w664 (the varargs form): the items, then every later argument keyword-only (after `*rest`, no bare
            # `*`); gathered once into the one EstimatorList value (the same named value as `Value.estimators(...)`)
            args += ["first: MemberWords", "*rest: MemberWords"]
            star = True
            body += ["        var items_ = EstimatorList()",
                     "        items_.add(first)",
                     "        for w_ in rest:  # driver-loop: over the constructor's items (once per construction)",
                     "            items_.add(w_)",
                     "        put(keys, values, %s, Value.estimators(items_).named())" % json.dumps(p["name"])]
            given.add(p["name"])
            continue
        if p["name"] in held:
            # lane adapt2 (nn2b2 W1): the arrays the Member keeps (the caller's float32 buffers, viewed), bound once
            # through the hidden delivering method after the construction
            hm = held[p["name"]]
            arg = mojo_name(p["name"], "param")
            if args and not star:
                args.append("*")
                star = True
            # (lane w682c: the core writes them in place at every step, so they are lent WritableMatrix, made only from
            # the caller's `mut` borrow; the Member keeps their views)
            args.append("%s: List[WritableMatrix]" % arg)
            # adapters3 (NOT_IN_CORE row 28): the core's construction steps deliver them (lane mojo-over-c: in the one
            # construction call, Member.with_block = mojolearn_estimator_new_with_block), not a method this template
            # names
            after.append(("held", arg))
            continue
        if p["name"] in delivered:
            # lane adapt2 (lm2b GEN 3): the value as an array, or its dict form as named arrays (None at the
            # construction, then the delivering method's named array block)
            dm = delivered[p["name"]]
            arg = mojo_name(p["name"], "param")
            key = json.dumps(p["name"])
            if p["keyword_only"] and not star:
                args.append("*")
                star = True
            args += ["%s: Optional[List[Float64]] = None" % arg, "%s_cols: Int = 0" % arg,
                     "%s_keys: Optional[List[String]] = None" % arg,
                     "%s_arrays: Optional[List[MemberMatrix]] = None" % arg]
            # adapters3 (row 28; leftovers3 W-LO13): the dict form is the DICT naming each array's element count at the
            # construction, its arrays the construction's block, delivered by the core's steps (Member.with_block)
            body += ["        keys.append(String(%s))" % key,
                     "        if %s:" % arg,
                     "            values.append(named_array(%s.value(), %s_cols))" % (arg, arg),
                     "        elif %s_keys and %s_arrays:" % (arg, arg),
                     "            var counts_ = List[Float64]()",
                     "            for a_ in %s_arrays.value():  # driver-loop: over the named arrays (once)" % arg,
                     "                counts_.append(Float64(a_.rows * (a_.cols if a_.cols > 0 else 1)))",
                     "            values.append(named_dict(%s_keys.value(), counts_))" % arg,
                     "        else:",
                     "            values.append(named_none())"]
            after.append(("delivered", arg))
            continue
        mojo_type, helper = param_type(p)
        if mojo_type is None:
            if str(p["value"]) in NOT_OFFERED:
                continue   # only None is taken: the core's default holds
            # (2026-12-17) a union of structured forms only (array|list, array|dict, tuple|list): a `Value`
            # (Value.array, Value.numbers, Value.tree); was left out, so a REQUIRED one (30 constructors) could not be
            # given from Mojo at all
            mojo_type, helper = MULTI, None
        given.add(p["name"])
        # audit-w2-gen (AGENTS.md part 6: a reserved word as an argument breaks the build): the ARGUMENT is
        # mojo_name(name, "param") (Croston's `alias` -> alias_value); the core's KEY stays the Python name
        key = json.dumps(p["name"])
        p = dict(p, name=mojo_name(p["name"], "param"))
        if p["keyword_only"] and not star:
            args.append("*")
            star = True
        if mojo_type == ARRAY and lends_f32(e):
            # lane forms-b (ABI 15, PW-4: the NN blocks' in-place float32 state): the caller's List[Float32] MOVES into
            # a pin the Member keeps (mojo_api/member.mojo `lend_f32`), the core reads and writes it in place
            lent_f32.append(p["name"])
            if p.get("required"):
                if args and not star:
                    args.append("*")
                    star = True
                args += ["var %s: List[Float32]" % p["name"], "%s_cols: Int" % p["name"]]
                body += ["        put(keys, values, %s, lend_f32(pins, %s^, %s_cols))" % (key, p["name"], p["name"])]
                continue
            args += ["var %s: Optional[List[Float32]] = None" % p["name"], "%s_cols: Int = 0" % p["name"]]
            unset.append((p["name"], p["default"], False))
            body += ["        if %s:" % p["name"],
                     "            put(keys, values, %s, lend_f32(pins, %s.take(), %s_cols))" % (key, p["name"], p["name"])]
            continue
        if mojo_type in (ARRAY, LIST) or mojo_type in LIST_FORM_TYPES:
            # required (C7): no default, always given; else Optional, None: not given (the core's default). A list of
            # texts or of id lists takes its own type (LIST_FORMS)
            list_type = mojo_type if mojo_type in LIST_FORM_TYPES else "List[Float64]"
            if p.get("required"):
                if args and not star:
                    args.append("*")   # a required argument after defaulted ones: Mojo takes it by name only
                    star = True
                args.append("%s: %s" % (p["name"], list_type))
                if mojo_type == ARRAY:
                    args.append("%s_cols: Int" % p["name"])
                body.append("        put(keys, values, %s, %s(%s%s))" % (
                    key, helper, p["name"], (", %s_cols" % p["name"]) if mojo_type == ARRAY else ""))
                continue
            args.append("%s: Optional[%s] = None" % (p["name"], list_type))
            if mojo_type == ARRAY:
                args.append("%s_cols: Int = 0" % p["name"])
            unset.append((p["name"], p["default"], False))
            body.append("        if %s:" % p["name"])
            body.append("            put(keys, values, %s, %s(%s.value()%s))" % (
                key, helper, p["name"], (", %s_cols" % p["name"]) if mojo_type == ARRAY else ""))
            continue
        if mojo_type == DICT:
            args.append("%s_keys: Optional[List[String]] = None" % p["name"])
            args.append("%s_values: Optional[List[Float64]] = None" % p["name"])
            unset.append((p["name"], p["default"], False))
            body.append("        if %s_keys and %s_values:" % (p["name"], p["name"]))
            body.append("            put(keys, values, %s, named_dict(%s_keys.value(), %s_values.value()))" % (
                key, p["name"], p["name"]))
            continue
        if mojo_type != MULTI and not mojo_type.startswith(TUPLE_PREFIX) and not literal_fits(p, mojo_type):
            mojo_type = MULTI   # a default the one Mojo type cannot hold (a spelling, a list): not given = default
        if mojo_type == MULTI or mojo_type.startswith(TUPLE_PREFIX):
            args.append(optional_arg(p["name"], mojo_type, p))
            unset.append((p["name"], p["default"], mojo_type == MULTI))
            body.append("        if %s:" % p["name"])
            if mojo_type == MULTI:
                body.append("            put(keys, values, %s, %s.value().named())" % (key, p["name"]))
            else:
                count = int(mojo_type[len(TUPLE_PREFIX):].count("Float64"))
                body.append("            var numbers: List[Float64] = [%s]" % ", ".join(
                    "%s.value()[%d]" % (p["name"], k) for k in range(count)))
                body.append("            put(keys, values, %s, named_numbers(numbers))" % key)
            continue
        args.append("%s: %s = %s" % (p["name"], mojo_type, mojo_literal(p["default"], mojo_type)))
        # lane adapters-thin Layer 2: one helper call per parameter (mojo_api/member.mojo `put`), the same public API
        body.append("        put(keys, values, %s, %s(%s))" % (key, helper, p["name"]))
    if e.get("kwargs"):
        # lane w620c (a parity defect: "the aliases its Python **kwargs take: Mojo offers the named parameters only",
        # GradientBoosting's reg_alpha / lambda_l1 ..., ParamGroup's): Python's **kwargs as the keys and values they
        # are, sent beside the named ones in the one construction; the core resolves each alias, refuses an unknown
        # name or two spellings of one parameter in its words (nothing resolved here). Once per construction
        if args and not star:
            args.append("*")
            star = True
        args += ["kwargs_keys: Optional[List[String]] = None", "kwargs_values: Optional[List[SchemaValue]] = None"]
        body += ["        if kwargs_keys or kwargs_values:",
                 "            if not kwargs_keys or not kwargs_values:",
                 '                raise Error("TypeError: kwargs_keys and kwargs_values are given together")',
                 "            ref kk_ = kwargs_keys.value()",
                 "            ref kv_ = kwargs_values.value()",
                 "            if len(kk_) != len(kv_):",
                 '                raise Error("ValueError: " + String(len(kk_)) + " kwargs_keys for " + String(len(kv_)) '
                 '+ " kwargs_values")',
                 "            for k_ in range(len(kk_)):  # driver-loop: over the **kwargs given (once per construction)",
                 "                keys.append(kk_[k_].copy())",
                 "                values.append(kv_[k_].copy())"]
    plan.check_required_given(LANG, "constructor %s" % e["name"], e["params"], given)
    ename = json.dumps(e["name"])
    fits = e.get("construct_fit") is not None
    if after:
        # lane mojo-over-c: a construction with an ARRAY BLOCK is ONE call (Member.with_block,
        # mojolearn_estimator_new_with_block): the core delivers the block to the methods its construction steps name
        # and runs a construct fit on X in the same call (was: Member.construct_block after the construction, which
        # chose the delivering methods in the adapter from core/member_construct_steps.mojo)
        if len(after) != 1:
            raise ValueError("%s: %d construction array blocks; the one-call construction takes one" % (
                e["name"], len(after)))
        block_kind, arg = after[0]
        x = 'f32_matrix(data, data_rows, data_cols, "X")' if fits else "MemberMatrix()"
        if block_kind == "held":
            # (lane w682c: the views of the arrays lent writable, kept as the Member's held arrays)
            body.append("        self.member = Member.with_block(String(%s), keys^, values^, writable_views(%s), "
                        "List[String](), True, %s)" % (ename, arg, x))
        else:
            body += ["        if %s_keys and %s_arrays:" % (arg, arg),
                     "            self.member = Member.with_block(String(%s), keys^, values^, %s_arrays.value(), "
                     "%s_keys.value(), False, %s)" % (ename, arg, arg, x),
                     "        else:",
                     "            self.member = Member(String(%s), keys^, values^)" % ename]
            if fits:
                body.append('            self.member.fit(f32_matrix(data, data_rows, data_cols, "X"), MemberMatrix(), '
                            'MemberMatrix(), 0)')
        fits = False  # (the construct fit ran in the one call)
    else:
        body.append("        self.member = Member(String(%s), keys^, values^)" % ename)
    if lends_f32(e):
        # lane forms-b: the pins live with the Member (and its clones): the state reads the lent float32 views
        body.append("        self.member.pins = pins^")
    if fits:
        body.append('        self.member.fit(f32_matrix(data, data_rows, data_cols, "X"), MemberMatrix(), MemberMatrix(), 0)')
    doc = "%s (the Python class's parameters, names, order and defaults" % e["doc"].rstrip(".")
    if e.get("construct_fit") is not None:
        doc += "; it takes the data (data_rows x data_cols, row-major) and fits, as the Python constructor does"
    if unset:
        shown = ", ".join("%s=%s" % (name, ("(%s)" % ", ".join(repr(v) for v in default))
                                     if isinstance(default, list) else repr(default))
                          for name, default, _ in unset)
        doc += "; a parameter left None takes the core's default: %s" % shown
        if any(multi for _, _, multi in unset):
            doc += "; `Value.none()` is Python's None"
    if vp is not None:
        # (lane w664) the varargs form's doc names its items; the forms table keeps the first form's arguments
        doc += "; %s given as the positional arguments, each a model's core_words() (one list, as %s=Value.estimators" \
               "(...) sends it)" % (vp["name"], vp["name"])
    else:
        # the forms test's typed construction (forms_typed_mojo): each argument's Mojo type by name
        FORMS["estimators"][e["name"]] = {a.split(":", 1)[0].strip(): a.split(":", 1)[1].split("=", 1)[0].strip()
                                          for a in args if ":" in a}
    return ["    def __init__(out self%s) raises:" % "".join(", " + a for a in args), '        """%s)."""' % doc] + body


# (adapters4: `keyword_offered`, the plain-scalar test, is deleted: `fit_keyword_form` is the one keyword form of fit,
# admit and named methods)


#: MOJO'S OFFER RULES: the shared ones (lane w620c: a rank-3 X is offered, as in the other nine languages: the generated
#: methods of a rank-3 X take `x: List[Float32], rows, steps, features`, `steps_variant`, through mojo_api/member.mojo
#: `f32_steps` and MOJOLEARN_X_STEPS; was x_commas (1,), "the Mojo methods take a rows x cols list", which left CSP,
#: SPoC, Xdawn and the SEQUENCE family's methods out of the Mojo API, a parity defect)
#: A vector X (ProphetForecaster.fit's times, "[o]") is the view of rows x 1, as MATLAB passes it (x_commas 0).
MOJO_RULES = dict(plan.OFFER_RULES, x_commas=(0, 1, 2),
                  x_word="the runtime passes a vector, a matrix or a rank-3 array")


#: an optional scalar type's base and its named-value helper (adapters4, `fit_keyword_form`)
OPTIONAL_BASES = {"Optional[Int]": ("Int", "named_int"), "Optional[Float64]": ("Float64", "named_float"),
                  "Optional[String]": ("String", "named_text")}


def optional_arg(arg, mojo_type, q):
    """The argument text of a parameter that may be left out. A seed (an int, None or a RandomStream) is a
    `Seed = None`, which an Int converts to: `random_state=3` as in Python, and `Seed(rng)`-free
    `Value.estimator(rng.core_words())` for a stream (member.mojo `Seed`)."""
    kinds = set(str(q.get("value", "")).split("|"))
    if mojo_type == MULTI and {"int", "estimator"} <= kinds <= {"int", "None", "estimator"}:
        return "%s: Seed = None" % arg
    return "%s: Optional[%s] = None" % (arg, mojo_type)


def fit_keyword_form(q):
    """adapters4 (genfix4 G4-3: Sequential.fit's devices, logical_shards, checkpoint_every, checkpoint_path, the fit
    keywords every other adapter sends as named fit values): (Mojo type, the value expression with %s the argument) of a
    fit keyword the Mojo method offers as `Optional[T] = None` (not given: the core's default), or None. A plain scalar;
    an optional scalar whose default is None (not given IS Python's None); a union of scalars or a list of numbers as a
    `Value` (Value.integer, .numbers, ...: member.mojo)."""
    mojo_type, helper = param_type(q)
    if mojo_type in ("Bool", "Int", "Float64", "String"):
        return mojo_type, "%s(%%s.value())" % helper
    if mojo_type == LIST or mojo_type in LIST_FORM_TYPES:
        # (2026-12-17) a list by its items (LIST_FORMS): numbers `List[Float64]` (NUMBERS), texts `List[String]`
        # (TEXTS), id lists `List[List[Int64]]` (one TREE); was left out of an admit method (tokenizer.encode_batch had
        # no `texts`, Session.permute no `axes`)
        return ("List[Float64]" if mojo_type == LIST else mojo_type), "%s(%%s.value())" % helper
    if mojo_type in OPTIONAL_BASES and q.get("default") is None and not q.get("has_default_number"):
        base, named = OPTIONAL_BASES[mojo_type]
        return base, "%s(%%s.value())" % named
    if mojo_type == MULTI:
        return "Value", "%s.value().named()"
    if str(q.get("value", "")) in NOT_OFFERED:
        return None   # only None is taken: the core's default holds
    # (2026-12-17) every other value (an array, a dict, a fixed tuple, an optional scalar of another default, a union
    # of structured forms): a `Value`, the form any value takes (Value.array, Value.tree, Value.numbers, Value.none());
    # was left out, so a REQUIRED one (an optimizer's load_state_dict state) could not be given from Mojo at all
    return "Value", "%s.value().named()"


def admit_form(q):
    """(2026-12-17) The form of an admit method's keyword (fit_keyword_form), except that a union of a scalar and a
    structured form (Session.max_pool2d's kernel_size int|list, an optimizer's join ranks, BatchSource.load_state_dict's
    state dict|str) is a `Value` holding either: it was typed as its one scalar, so its list or dict form could not be
    given. (Plain methods keep their scalar form: their typed callers pass it.)"""
    parts = set(str(q.get("value", "")).split("|")) - {"None"}
    if len(parts) > 1 and parts & {"list", "tuple", "array", "dict"} and parts & {"int", "float", "bool", "str"} \
            and not parts & {"estimator", "estimator_list"}:
        return "Value", "%s.value().named()"
    return fit_keyword_form(q)


def array_keyword(q):
    """ABI 11 (decision (m)): a method keyword whose value is an array / list / tuple (alone or with None) travels as
    an ARRAY value: `Optional[List[Float64]] = None` (named_array, a vector)."""
    parts = set(str(q.get("value", "")).split("|")) - {"None"}
    if q.get("items") in ("text", "integer_lists", "any") or q.get("bytes"):
        return False  # (2026-12-17) a list whose items are no numbers: its own form (fit_keyword_form)
    return bool(parts) and parts <= {"array", "list", "tuple"}


def matrix_keyword(q):
    """An array keyword that may be a matrix (its value type names "array", not a list alone): it takes
    `<name>_cols: Int = 0` beside its row-major values (0: a vector), as the constructor's arrays and exog do. Without
    it NMF.fit's W and H and MDS.fit's init, which the core takes as matrices, could not be given from Mojo."""
    return array_keyword(q) and "array" in str(q.get("value", "")).split("|")


def none_only(q):
    """A keyword whose one value is its default None (Python refuses anything else in words): nothing to offer."""
    return str(q.get("value", "")) in NOT_OFFERED


def keyword_args(m, fit_params):
    """The fit keywords as arguments (`Optional[T] = None`: not given) and the body lines that turn the given ones
    into named values (`fit_keys`, `fit_values`): the plain-typed ones; ABI 11 the array-valued ones (ARRAY values)
    and the method's KEYWORD_INPUTS (exog an ARRAY of `exog_cols` columns in the schema's dtype, lengths INTEGERS, classes an ARRAY under
    the key "classes" given as `class_values`). Python's positional keywords (offer.positional_keywords) come first,
    positionally; the rest are keyword-only. Returns (positional args, keyword-only args, body)."""
    first = m["python_positional"]
    pos, args = [], []
    body = ["        var fit_keys = List[String]()", "        var fit_values = List[SchemaValue]()"]
    taken = method_names(m)
    given = set()   # (2026-12-17) the keywords offered (plan.check_required_given)
    for q in fit_params:
        # the argument is mojo_arg(name) (a reserved word, or a name of THIS method's own arguments and locals,
        # renamed: AGENTS.md part 6, lane adapter-fix); the core's key the Python name
        arg = mojo_arg(q["name"], taken)
        if matrix_keyword(q):
            text = "%s: Optional[List[Float64]] = None" % arg
            line = "named_array(%s.value(), %s_cols)" % (arg, arg)
        elif array_keyword(q):
            text, line = "%s: Optional[List[Float64]] = None" % arg, "named_array(%s.value(), 0)" % arg
        elif fit_keyword_form(q) is not None:
            # (adapters4, genfix4 G4-3: an optional scalar of default None and a union as a Value too)
            mojo_type, expr = fit_keyword_form(q)
            text, line = optional_arg(arg, mojo_type, q), expr % arg
        else:
            continue   # listed in the file's header (`keyword_left`): the core's default holds
        given.add(q["name"])
        (pos if q["name"] in first else args).append(text)
        if matrix_keyword(q):
            args.append("%s_cols: Int = 0" % arg)
        body.append("        if %s:" % arg)
        body.append("            fit_keys.append(String(%s))" % json.dumps(q["name"]))
        body.append("            fit_values.append(%s)" % line)
    plan.check_required_given(LANG, "method %s" % m["name"], fit_params, given)
    if m.get("fit_keywords_of") and m["op"] == "FIT":
        # lane forms-b round 2 (wiring-core's "fit_keywords_of": RFE.fit(**fit_params)): the nested estimator's fit
        # keywords by name, sent beside the fit's own; the core reads them by that estimator's fit view
        args += ["fit_params_keys: Optional[List[String]] = None",
                 "fit_params_values: Optional[List[SchemaValue]] = None"]
        body += ["        if fit_params_keys and fit_params_values:",
                 "            ref fk_ = fit_params_keys.value()",
                 "            ref fv_ = fit_params_values.value()",
                 "            for k_ in range(min(len(fk_), len(fv_))):  # driver-loop: over the forwarded keywords",
                 "                fit_keys.append(fk_[k_].copy())",
                 "                fit_values.append(fv_[k_].copy())"]
    for i in m["inputs"]:
        if i["name"] not in plan.KEYWORD_INPUTS:
            continue
        key = json.dumps(i["name"])
        if i["name"] == "exog" and i.get("dtype") == "F32":
            # cxa-mojo-link: exog in the schema's dtype, the one type of the fit and of forecast / predict (was
            # List[Float64] here while those took List[Float32]): lent for the call as a float32 strided ARRAY, which the
            # core admits and copies once (capi/mojolearn_core.h MOJOLEARN_VALUE_STRIDED; LENT on a fit keyword is "for
            # the call"); no copy here
            args += ["exog: Optional[List[Float32]] = None", "exog_cols: Int = 0"]
            line, var = "lent_view_f32(Int(exog.value().unsafe_ptr()), len(exog.value()), exog_cols)", "exog"
        elif i["name"] == "exog":
            args += ["exog: Optional[List[Float64]] = None", "exog_cols: Int = 0"]
            line, var = "named_array(exog.value(), exog_cols)", "exog"
        elif i["name"] == "lengths":
            args.append("lengths: Optional[List[Int64]] = None")
            line, var = "named_integers(lengths.value(), 0)", "lengths"
        else:
            # Python's classes= (every class of the partial fits, numbers): `classes` is the class-code count here
            args.append("class_values: Optional[List[Float64]] = None")
            line, var = "named_array(class_values.value(), 0)", "class_values"
        body += ["        if %s:" % var, "            fit_keys.append(String(%s))" % key,
                 "            fit_values.append(%s)" % line]
    return pos, args, body


TEXT = "text"   # the third labels form (lane A2-R, ABI 9 amended): y a List[String] of TEXT labels the core encodes


def data_args(m, weighted, labels=False, no_y=False):
    """The method's data arguments and the views they make (X, y, sample_weight, classes, targets). `weighted`:
    the overload that takes sample_weight (no default: a `List[Float32]()` default would be a call as a default
    argument value, AGENTS.md part 6; the overload without it passes no weights). `labels`: False (class codes),
    True (numeric labels, List[Float64]) or TEXT (text labels, List[String]: the runtime packs them once and the core
    encodes them; `y_view` is then the List itself, handed to Member.fit_text / score_text). `no_y` (lane w620b): the
    overload of a fit whose y is optional that takes none (`fit_without_y`): y is MemberMatrix(), classes 0, as an
    X-only fit's."""
    names = {i["name"]: i for i in m["inputs"]}
    if no_y:
        names.pop("y", None)
    if "X" not in names and "y" in names:
        return y_only_args(names["y"], labels)
    args = ["x: List[Float32]"]
    y_view = "MemberMatrix()"
    classes = "0"
    tail = []
    if "y" in names:
        y = names["y"]
        # adapters3 (NOT_IN_CORE row 4): y goes AS HELD with MEMBER_CLASSES_GIVEN, routed by the core
        # (Member._route_y: labels encoded, targets cast); only the class-codes overload keeps its count
        if y["class_codes"] and labels == TEXT:
            args.append("y: List[String]")
            y_view = "y"
            classes = "MEMBER_CLASSES_GIVEN"
            if text_outputs(m):
                tail.append("outputs: Int = 1")
        elif y["class_codes"] and labels:
            args.append("y: List[Float64]")
            y_view = 'labels_matrix(y, rows, "y")'
            classes = "MEMBER_CLASSES_GIVEN"
        elif y["class_codes"]:
            args.append("y: List[Int32]")
            y_view = 'i32_matrix(y, rows, "y")'
        else:
            args.append("y: List[Float32]")
            wide, columns = y_columns(m)
            y_view = ('f32_matrix(y, series, rows, "y")' if columns is None else
                      'f32_matrix(y, rows, %s, "y")' % columns)
            classes = "MEMBER_CLASSES_GIVEN"
            tail += ["%s: Int = 1" % wide] if wide else []
    args += ["rows: Int", "cols: Int"]
    if "y" in names and names["y"]["class_codes"] and not labels:
        args.append("classes: Int")
        classes = "classes"
    w_view = "MemberMatrix()"
    if weighted:
        args.append("sample_weight: List[Float32]")
        w_view = "weights_matrix(sample_weight, rows)"
    return args + tail, y_view, w_view, classes


def y_columns(m):
    """(the argument that says how wide a float32 y is or None, its columns in the view) by its shape in the schema: a vector
    or one column "1"; a width that is a number (a survival forest's "[n,2]") that number; any other width `targets`, 1 when
    not given (PLSRegression's "[n,c]", "[n,t]"; of a "[n,t,f]" one t * f). ("series", None): y is a series a row over the
    values of X (ProphetForecaster's y "[s,o]" at the times "[o]"), so X's rows are its columns."""
    shape = {i["name"]: (i.get("shape") or "[n]").strip("[]").split(",") for i in m["inputs"]}
    y, x = shape["y"], shape.get("X") or []
    if len(y) == 1 or y[1] == "1":
        return None, "1"
    if y[1].isdigit():
        return None, y[1]
    return ("series", None) if len(x) == 1 and y[1] == x[0] else ("targets", "targets")


def text_outputs(m):
    """True when the method's TEXT labels form takes the labels of several outputs, `outputs` a row, row by row (a fit of
    X and y, a score: Member.fit_text / score_text / score_keyworded); the core refuses more than one where the
    estimator takes one. A result fit packs its own y (result_fit_lines), a y-only fit has no rows to divide."""
    if not any(i["name"] == "X" for i in m["inputs"]):
        return False
    return m["op"] != "FIT" and m["output_form"] == "scalar" or m["op"] == "FIT" and not m.get("result_read")


def y_only_args(y, labels):
    """Audit mojo-fit-result (coordinator, 2026-12-11): the data arguments of a fit whose one array is y (`y_fit`: a
    forecaster's series, a survival fitter's durations, a label encoder's labels), Python's `fit(y, ...)`: y first, in
    each form the schema allows (data_args' words): class codes `y: List[Int32]` with their count `classes` (sent as
    "__classes__"), numeric labels `List[Float64]` and TEXT labels `List[String]` (handed as given, the core encodes),
    else float32 values: a series matrix `[s,o]` with its `rows` (series) and `cols` (observations), a vector or one
    column by its length. X is `MemberMatrix()` (`_method_variant`); the same one Member call as a data fit's.
    Returns (args, y_view, w_view, classes) as data_args."""
    if y["class_codes"] and labels == TEXT:
        return ["y: List[String]"], "y", "MemberMatrix()", "MEMBER_CLASSES_GIVEN"
    if y["class_codes"] and labels:
        return ["y: List[Float64]"], 'labels_matrix(y, len(y), "y")', "MemberMatrix()", "MEMBER_CLASSES_GIVEN"
    if y["class_codes"]:
        return ["y: List[Int32]", "classes: Int"], 'i32_matrix(y, len(y), "y")', "MemberMatrix()", "classes"
    extents = (y.get("shape") or "[n]").strip("[]").split(",")
    if len(extents) == 2 and extents[1].strip() != "1":
        return (["y: List[Float32]", "rows: Int", "cols: Int"], 'f32_matrix(y, rows, cols, "y")', "MemberMatrix()",
                "MEMBER_CLASSES_GIVEN")
    return ["y: List[Float32]"], 'f32_matrix(y, len(y), 1, "y")', "MemberMatrix()", "MEMBER_CLASSES_GIVEN"


def fit_without_y(m):
    """Lane w620b: a fit (with or without a fit output) that takes X and an OPTIONAL y (Python's fit(X, y=None), as
    UMAP's "y:F32[n,t]?"): `_method_blocks` writes its X-only overload beside the y forms (`data_args` no_y)."""
    names = {i["name"]: i for i in m["inputs"]}
    return m["op"] == "FIT" and "X" in names and "y" in names and bool(names["y"].get("optional"))


def y_fit(m):
    """Audit mojo-fit-result: a fit (no fit output) whose one array is y, every other input a keyword input
    (plan.KEYWORD_INPUTS: ARIMA's exog): ARIMA, the Theta / ETS / Croston forecasters, GARCH, KaplanMeierFitter,
    AalenJohansenFitter, LabelEncoder, LabelBinarizer. Its forms are `_method_blocks`' over `y_only_args`; it was
    LEFT "a method without X"."""
    names = [i["name"] for i in m["inputs"]]
    return (m["op"] == "FIT" and m.get("fit_output") is None and "X" not in names and "y" in names
            and all(n == "y" or n in plan.KEYWORD_INPUTS for n in names))


# (lane behind-c-b, E2: `targets_word`, the y columns the template passed to `Member.fit_output_list` for the sizing ask,
# deleted: mojolearn_member_call_form reads them from the y the fit passes)


def mojo_reason(m):
    """Why the Mojo adapter does not offer an otherwise offered method (offer.method_reason) through its method forms
    (`method_text`), or None. A fit output of any shape is offered (lane A2-R): the core sizes it, asked of the
    unfitted state (`Member.outputs`, the two-call protocol), and a member that cannot size it before the fit refuses
    in its own words. ABI 11 (lane W2-GEN T-GM): offer.py now offers methods of every call form (offer.call_form), an
    X-less method and the array-valued KEYWORD_INPUTS; what Member has no call for is LEFT here with its reason (the
    RESULT form of a rows method is a named method over `Member.call_result`: named_reason, audit-w2-gen)."""
    form = m["output_form"]
    call = m["call_form"]
    names = [i["name"] for i in m["inputs"]]
    if fit_result_output(m):
        return None   # its method forms (`_method_variant`: Member.fit_result, NamedOutputs)
    if call == "result":
        # audit-w2-gen: Member.call_result exists (mojo_api/member.mojo, W2-CAPI); a RESULT method it serves is a
        # named method (named_reason / named_method_text); this is the reason of one it does not serve
        return "call form \"result\" (%s): %s" % (", ".join(
            o["name"] for o in m.get("outputs") or []) or "outputs sized by the data or the keywords",
            named_reason(m) or "no Member form for it")
    if "X" not in names:
        return "a method without X: Mojo's method forms take X (List[Float32])"
    x = next(i for i in m["inputs"] if i["name"] == "X")
    if x.get("dtype") not in (None, "F32") and m["op"] != "FIT":
        # (a FIT of a typed X, Pelt.fit's, takes the caller's typed view: `typed_variant`)
        # W2: X "given" (datetimes as DATETIME_NS) or "C64": Mojo's X is a row-major List[Float32]
        return "takes X of dtype %s: Mojo's X is List[Float32] (no datetime or complex form in Member)" % x["dtype"]
    keyword_inputs = [n for n in names if n in plan.KEYWORD_INPUTS]
    if keyword_inputs and not (m["op"] == "FIT" and m.get("fit_output") is None) and m["op"] != "PARTIAL_FIT":
        return ("takes %s on a %s: Member's call of it takes no keywords (fit and partial_fit pass them)" % (
            ", ".join(keyword_inputs), m["op"]))
    if m["result_object_given"] and not (m["op"] == "FIT" and m.get("fit_output") is None):
        return "returns Python's %s from a %s: Mojo reads it after a fit only" % (
            m["result_object_class"], m["op"])
    if form == "rows" and m["output_dtype"] not in ELEMENTS:
        return "an output of dtype %s has no Mojo form here" % m["output_dtype"]
    if form == "scalar" and m.get("query") is not None:
        return "a scalar query: no Member call for it"
    return None


def method_left(e, m, fit_params):
    """What of an offered method the Mojo adapter leaves out (header lines): keywords of a type with no Mojo form. A
    keyword that takes None only (`none_only`) is nothing left out."""
    left = []
    if m["op"] not in ("FIT", "PARTIAL_FIT") and m.get("params"):
        # lane w660 (method parity): a non-fit method's keywords with a Mojo form are offered on every overload
        # (`call_keywords`, `_keyword_lines`); what is left is a keyword of no Mojo form, an array-block keyword, every
        # keyword of a list-form method, and (a Mojo method form has one return type) a Python flag that selects
        # another method, which is that method here
        offered = {q["name"] for q in call_keywords(m) or []}
        params = [q["name"] for q in m["params"]]
        flags = {f[0]: f[1] for f in m.get("flags") or [] if f[0] in params}
        rest = [q["name"] for q in m["params"]
                if q["name"] not in offered and q["name"] not in flags and not none_only(q)]
        if rest:
            left.append((e["name"], m["name"], "its keywords %s are not offered (the core's defaults hold)" % ", ".join(
                rest)))
        for flag, other in flags.items():
            left.append((e["name"], m["name"], "its keyword %s selects the method %s (Python's %s(X, %s=True)): a Mojo "
                         "method form has one return type, so it is %s here" % (flag, other, m["name"], flag, other)))
    own = fit_params if m["name"] == "fit" else (
        m.get("params") or [] if m["op"] in ("FIT", "PARTIAL_FIT") else [])
    skipped = [q["name"] for q in own if fit_keyword_form(q) is None and not array_keyword(q) and not none_only(q)]
    if skipped:
        left.append((e["name"], m["name"], "the keywords %s have no Mojo form here" % ", ".join(skipped)))
    return left


#: lane forms-c (plan `x_table` / `text_x`, TABLE_FORM "mojo"): the list X arguments of a method form and their table
#: form (`table_variant`)
_LIST_X = "x: List[Float32]"
_LIST_SHAPE = ", rows: Int, cols: Int"
_LIST_VIEW = 'f32_matrix(x, rows, cols, "X")'
_WORD = re.compile(r"\b(rows|cols)\b")


def table_variant(block):
    """Lane forms-c: one generated method form (its def line, docstring and body) as its TABLE overload: `mut x: Table`
    in place of `x: List[Float32], rows: Int, cols: Int`, the X view `x.matrix()` (THE TABLE X: Member admits it
    through the core's table admission), the apply / query helpers' table overloads (`x` alone), and `rows` / `cols`
    read from the table where the body still names them (y's and the weights' views, a fit output's sizing)."""
    head = block[0].replace(_LIST_X, "mut x: Table").replace(_LIST_SHAPE, "")
    body = [line.replace(_LIST_VIEW, "x.matrix()").replace("x, rows, cols)", "x)") for line in block[2:]]
    names = {w for line in body for w in _WORD.findall(line)}
    shape = ["        var %s = x.%s()" % (w, w) for w in ("rows", "cols") if w in names]
    return [head, block[1]] + shape + body


def typed_variant(block):
    """One generated method form whose X is of the caller's dtype (`x_typed`: Pelt.fit, ProphetForecaster.fit's times):
    `x: MemberMatrix`, the typed view the caller makes of its own array, in place of `x: List[Float32], rows: Int,
    cols: Int`; `rows` / `cols` read from the view where the body still names them (y's and the weights' views)."""
    head = block[0].replace(_LIST_X, "x: MemberMatrix").replace(_LIST_SHAPE, "")
    body = [line.replace(_LIST_VIEW, "x") for line in block[2:]]
    names = {w for line in body for w in _WORD.findall(line)}
    shape = ["        var %s = x.%s" % (w, w) for w in ("rows", "cols") if w in names]
    return [head, block[1]] + shape + body


#: lane w620c: THE RANK-3 X (CSP / SPoC / Xdawn's (n_epochs, n_channels, n_times), the recurrent estimators' (n, t,
#: f)): its shape arguments and view (`steps_variant`; mojo_api/member.mojo `f32_steps`, MOJOLEARN_X_STEPS)
_STEPS_SHAPE = ", rows: Int, steps: Int, features: Int"
_STEPS_VIEW = 'f32_steps(x, rows, steps, features, "X")'


def x_rank3(m):
    """True when the method's X is of rank 3 (its shape "[n,t,f]": two commas)."""
    x = next((i for i in m["inputs"] if i["name"] == "X"), None)
    return x is not None and bool(x["shape"]) and x["shape"].count(",") == 2


def steps_variant(block):
    """Lane w620c (a parity defect: Mojo's methods took no rank-3 X, so CSP, SPoC, Xdawn and the recurrent estimators
    were reached only through `Member` by hand, while the other nine languages pass a rank-3 X): one generated method
    form of a RANK-3 X, `x: List[Float32], rows: Int, steps: Int, features: Int` (row-major, rows x steps x features)
    in place of `rows: Int, cols: Int`, its view `f32_steps(...)` (rows x steps * features with MOJOLEARN_X_STEPS), the
    helpers' view overloads (`apply_float32(member, op, view)`, ...), and `cols` (steps * features) where the body still
    names it. The form REPLACES the rows x cols form (a rank-3 method has no matrix form to keep beside it)."""
    head = block[0]
    if head.count(_LIST_SHAPE) != 1:
        raise ValueError("mojo_template: a rank-3 X form has no single rows x cols pair: %s" % head.strip())
    head = head.replace(_LIST_SHAPE, _STEPS_SHAPE)
    doc = block[1]
    if doc.endswith('"""'):
        doc = doc[:-3].rstrip() + ' X is rows x steps x features, row-major."""'
    body = [line.replace(_LIST_VIEW, _STEPS_VIEW).replace("x, rows, cols)", _STEPS_VIEW + ")") for line in block[2:]]
    if any("x, rows, cols" in line or "f32_matrix(x," in line for line in body):
        raise ValueError("mojo_template: a rank-3 X form still reads X as rows x cols: %s" % head.strip())
    names = {w for line in body for w in _WORD.findall(line)}
    shape = ["        var cols = steps * features"] if "cols" in names else []
    return [head, doc] + shape + body


def _required_types(head):
    """(name, (type, ...)) of a generated `def` line: the method's name and the types of its arguments that have no
    default, before any `*` (what Mojo's overload resolution must tell apart for a positional call)."""
    start = head.index("(")
    depth, end = 0, None
    for k in range(start, len(head)):
        if head[k] in "([":
            depth += 1
        elif head[k] in ")]":
            depth -= 1
            if depth == 0:
                end = k
                break
    name = head[:start].split("def", 1)[1].strip()
    args, depth, cur = [], 0, ""
    for ch in head[start + 1:end]:
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
            continue
        depth += ch in "(["
        depth -= ch in ")]"
        cur += ch
    if cur.strip():
        args.append(cur.strip())
    types = []
    for a in args:
        if a == "*":
            break
        if a.endswith("self") or "=" in a or ":" not in a:
            continue
        types.append(a.split(":", 1)[1].strip())
    return name, tuple(types)


def _code_lines(form):
    """A method form's lines without its doc line (the forms of one method differ in their doc line's input list)."""
    return [line for line in form if not line.lstrip().startswith('"""')]


def _with_tables(blocks, tables):
    """Each method form of `blocks`, then (`tables`) its table overload (`table_variant`); blank lines between.
    (lane w620c) Two forms of one method whose arguments without a default have the same types (the table overload of
    a float-y fit, `x: Table, y: List[Float32]`, beside the table overload of its X-only weighted fit, `x: Table,
    sample_weight: List[Float32]`) are refused HERE, naming the method, never left for the compiler to find."""
    out, seen, emitted = [], {}, []
    for block in blocks:
        for form in ([block, table_variant(block)] if tables else [block]):
            key = _required_types(form[0])
            if key in seen and any(_code_lines(form) == _code_lines(e) for e in emitted):
                # the SAME code twice under different doc lines (first generation with this check, 2026-12-23:
                # AdaBoost's staged_score: a query form that sends X only, so its labels and weights variants are
                # one body four times: the committed Mojo API held four identical definitions): written once. That
                # the Mojo form drops y and sample_weight is a parity defect of the query form: lane w646's.
                continue
            if key in seen:
                raise ValueError("mojo_template: two forms of %s take the same argument types %s:\n  %s\n  %s" % (
                    key[0], ", ".join(key[1]), seen[key].strip(), form[0].strip()))
            seen[key] = form[0]
            emitted.append(form)
            if out:
                out.append("")
            out += form
    return out


def method_text(m, fit_params, tables=False):
    """One method; a method taking sample_weight is two overloads (with and without it); a method whose y may be
    numeric labels has both again with `y: List[Float64]` (the core encodes them), and a predict of class codes a
    `predict_labels` beside it; a fit form takes the fit method's keywords. Lane forms-c: `tables` (the estimator's
    plan `text_x`: its family reads a table's text and categorical columns) with the method plan's `x_table` gives each
    form a TABLE overload (`table_variant`: X a `Table`); every other estimator's table X goes through `Member` with
    `Table.matrix()` (its columns can only be numbers, which the list form already takes)."""
    # (a label-sets method takes no X: no table form; lane mlb-fix: the plan's `label_sets`, never "python_ragged")
    blocks = _method_blocks(m, fit_params)
    if x_typed(m) and not m.get("label_sets"):
        return _with_tables([typed_variant(b) for b in blocks], False)   # (a rank-3 view carries its own `steps`)
    if x_rank3(m) and not m.get("label_sets"):
        # lane w620c: a rank-3 X's forms (steps_variant: rows x steps x features); no table form (a table is a matrix)
        return _with_tables([steps_variant(b) for b in blocks], False)
    return _with_tables(blocks, bool(tables and m.get("x_table") and not m.get("label_sets")))


def label_sets_blocks(m):
    """Lane mojo-fix (core8 FOR THE LANGUAGE LANES): a method whose Python y is its samples' LABEL SETS (the plan's
    `label_sets`, its one variadic array "y": MultiLabelBinarizer fit / transform / fit_transform) takes them as
    Python does, one list of labels per sample (numbers, or texts), sent as the array list of entries named "y"
    (Member.call_label_sets); the core counts and joins them (core/member_call_forms.mojo `member_call_label_sets`).
    These forms replace the counts-and-values forms (X the per-sample counts, y the flattened labels: the caller's
    flatten-and-count). A fit answers nothing; any other form its RESULT (its output by name)."""
    if m["op"] == "FIT" and m["fit_output"] is None:
        op, query, ret = "MEMBER_OP_FIT", "-1", None
    elif m["op"] == "FIT":
        # a fit output: the flags carry its op (Member.call_admit_arrays: query + 1)
        op, query, ret = "MEMBER_OP_FIT", "MEMBER_OP_%s - 1" % m["fit_output"], "NamedOutputs"
    else:
        op, query, ret = "MEMBER_OP_" + m["op"], str(m["query"]) if m.get("query") is not None else "-1", "NamedOutputs"
    blocks = []
    for elem, what in (("Float64", "numbers"), ("String", "texts")):
        call = "self.member.call_label_sets(%s, %s, y)" % (op, query)
        blocks.append(["    def %s(mut self, y: List[List[%s]]) raises%s:" % (
                           m["name"], elem, "" if ret is None else " -> " + ret),
                       '        """`%s`: y as its samples\' label sets (one list of %s per sample)%s."""' % (
                           m["name"], what, "" if ret is None else "; the output by name"),
                       ("        _ = " if ret is None else "        return ") + call])
    return blocks


def _method_blocks(m, fit_params):
    """The method's forms as separate blocks (`method_text`)."""
    if m.get("label_sets"):
        return label_sets_blocks(m)
    if xless_fit(m):
        # lane mojo-fit-result: an X-less fit (STL.fit, VAR.fit, ...) is ONE form, its keywords only (no data, no
        # table); a result fit returns its object (audit mojo-fit-result: every X-less fit, not only a result fit)
        return [xless_fit_lines(m, fit_params)]
    takes_weights = any(i["name"] == "sample_weight" for i in m["inputs"])
    takes_labels = any(i["name"] == "y" and i.get("labels") for i in m["inputs"])
    # TEXT labels (lane A2-R, ABI 9 amended): a fit (no fit output) and a score take them; a partial fit takes class
    # codes only (capi/mojolearn_core.h THE LABELS RULE) and a fit output of a text fit has no Member form
    # (a fit answered in its RESULT, `fit_result_output`, packs its text labels as a result fit does)
    text_form = takes_labels and ((m["op"] == "FIT" and (m["fit_output"] is None or fit_result_output(m)))
                                  or m["output_form"] == "scalar")
    # a fit OUTPUT method's own keywords (NMF.fit_transform's W and H): the schema states them on the method
    output_params = (m.get("params") or None) if m["op"] == "FIT" and m["fit_output"] is not None else None
    blocks = []
    for labels in ([False, True] + ([TEXT] if text_form else []) if takes_labels else [False]):
        for weighted in ([False, True] if takes_weights else [False]):
            if m["op"] == "FIT" and m["fit_output"] is None:
                kw_params = fit_params
            elif m["op"] == "FIT":
                kw_params = output_params
            elif m["op"] == "PARTIAL_FIT":
                kw_params = m.get("params") or []   # ABI 10/11: Member.partial_fit takes its keywords
            else:
                # lane w660 (method parity): a non-fit method's keywords on THIS overload (`call_keywords`; None: the
                # form is written as before, byte for byte)
                kw_params = call_keywords(m)
            blocks.append(_method_variant(m, weighted, labels, kw_params))
    if fit_without_y(m):
        # lane w620b (a parity defect: Python's fit(X, y=None), as UMAP's, was offered here only WITH a y, so a Mojo
        # caller could not fit without one): the same fit with y left out, X (and sample_weight) only, one overload per
        # weights form; its arity and argument types differ from every y form's (no ambiguity), and no existing
        # overload's body changes
        for weighted in ([False, True] if takes_weights else [False]):
            blocks.append(_method_variant(m, weighted, False, fit_params if m["fit_output"] is None else output_params,
                                          no_y=True))
    if m["output_role"] == "class_codes" and m["op"] == "PREDICT":
        # audit w660a (method parity): the `_labels` / `_text` companions take the method's keywords as its own forms
        # do (`call_keywords`, the same arguments in the same order: keyword_args), a call given one being the
        # keyworded call (`_keyword_lines`: Member.call_keyworded as float64 labels, Member.predict_text with the
        # keywords); a method without keywords keeps both companions byte for byte (they were offered without them)
        ckw = call_keywords(m)
        kw_pos, kw_only, kw_body = keyword_args(m, ckw) if ckw else ([], [], [])
        head = ", ".join(["x: List[Float32]", "rows: Int", "cols: Int"] + kw_pos + (["*"] + kw_only if kw_only else []))
        x_view = 'f32_matrix(x, rows, cols, "X")'
        labels_block = ["    def %s_labels(mut self, %s) raises -> List[Float64]:" % (m["name"], head),
                        '        """`%s` of a fit on numeric labels: the labels themselves (the core maps the codes '
                        'back)."""' % m["name"],
                        "        return apply_float64(self.member, MEMBER_OP_%s, x, rows, cols)" % m["op"]]
        text_block = ["    def %s_text(mut self, %s) raises -> List[String]:" % (m["name"], head),
                      '        """`%s` of a fit on TEXT labels: the core writes each row\'s class index, mapped through '
                      'classes_ (read once after the fit)."""' % m["name"],
                      '        return self.member.predict_text(MEMBER_OP_%s, %s)' % (m["op"], x_view)]
        if ckw:
            labels_block = _keyword_lines(labels_block, kw_body, [
                "return self.member.call_keyworded[DType.float64](MEMBER_OP_%s, -1, %s, MemberMatrix(), MemberMatrix(), "
                "fit_keys, fit_values, MEMBER_F64)" % (m["op"], x_view)])
            text_block = _keyword_lines(text_block, kw_body, [
                "return self.member.predict_text(MEMBER_OP_%s, %s, fit_keys, fit_values)" % (m["op"], x_view)])
        blocks.append(labels_block)
        blocks.append(text_block)
    if m.get("list_form"):
        # lane adapters-thin (K2, THE LIST FORM); lane thin3-g3 (thin2-core item 3): the companion asks the core's
        # per-output counts and the core writes output j straight into List j (member.mojo list_float32 / _float64:
        # one copy of the answer, no RESULT); a one-output fit answers its one array; nothing read or cut here
        sb = m["list_form"]
        elem, elem_dtype = ELEMENTS[m["output_dtype"]][:2]
        ckw = call_keywords(m)
        kw_pos, kw_only, kw_body = keyword_args(m, ckw) if ckw else ([], [], [])
        head = ", ".join(["x: List[Float32]", "rows: Int", "cols: Int"] + kw_pos + (["*"] + kw_only if kw_only else []))
        companion = ["    def %s_outputs(mut self, %s) raises -> List[List[%s]]:" % (m["name"], head, elem),
                     '        """`%s` per output: %s"""' % (m["name"], plan.split_doc(sb, None, "parts")),
                     "        return list_float%s(self.member, MEMBER_OP_%s, x, rows, cols)" % (elem[-2:], m["op"])]
        # (a call given a keyword, a tree's check_input, is the RESULT form: a field an output, each read once)
        blocks.append(_keyword_lines(companion, kw_body, [
            "var answer = self.member.call_result(MEMBER_OP_%s, -1, %s, MemberMatrix(), MemberMatrix(), fit_keys, "
            "fit_values)" % (m["op"], 'f32_matrix(x, rows, cols, "X")'),
            "var parts = List[List[%s]](capacity=answer.field_count())" % elem,
            "for j in range(answer.field_count()):  # driver-loop: over the fit's outputs",
            "    parts.append(answer.into[DType.%s](answer.name_at(j), %s))" % (elem.lower(), elem_dtype),
            "return parts^"]) if ckw else companion)
    return blocks


def mojo_split_offered(m):
    """True when a rows method's per-output form `<method>_outputs(x, rows, cols)` is written (plan `list_form` on a
    plain X-only rows method answering float32 or float64); the conformance's split cases call only such a method."""
    return bool(m.get("list_form") and m["output_form"] == "rows" and m.get("query") is None
                and m["output_dtype"] in ("F32", "F64") and not m["output_dtype_from_block"]
                and [i["name"] for i in m["inputs"]] == ["X"] and m["op"] not in ("FIT", "PARTIAL_FIT"))


def mojo_doc_text(text):
    """(2026-12-16) A schema text inside a one-line Mojo docstring: one line, backslash and double quote escaped (a
    quote last before the closing quotes would end the string)."""
    return " ".join(str(text).split()).replace("\\", "\\\\").replace('"', '\\"')


#: what a method also takes, a sentence each (plan.method_notes)
METHOD_NOTES = {
    "x_rank4": " Images (n, c, h, w) go as x of rows n and cols c * h * w, C order.",
    "fit_keywords_of": " fit_params_keys / fit_params_values: the fit keywords of the estimator given as %s.",
}


def mojo_forms_doc(m):
    """Lane forms-b round 2 (wiring-core's method keys): what the method also takes, in Mojo's words ("" for none).
    First the method's own text (the schema's method "doc", 2026-12-16), its keywords' (name, default, text) and its
    outputs' (name, text) texts (the schema's param and output "doc"), escaped for the one-line docstring."""
    extra = (" " + mojo_doc_text(m["doc"])) if m.get("doc") else ""
    keys = ["`%s` (%s): %s" % (p["name"],
                               "required" if p.get("required") else "default %s" % mojo_doc_text(
                                   json.dumps(p.get("default"))),
                               mojo_doc_text(p["doc"]).rstrip(".")
                               + (" (row-major; `%s_cols` its columns, 0 a vector)" % p["name"]
                                  if matrix_keyword(p) and m["op"] in ("FIT", "PARTIAL_FIT") else ""))
            for p in m.get("params") or [] if p.get("doc")]
    arrays = ["`%s`: %s" % (a["name"], mojo_doc_text(a["doc"]).rstrip("."))
              for a in m.get("arrays") or [] if a.get("doc")]
    if arrays:
        extra += " Arrays: " + "; ".join(arrays) + "."
    if keys:
        extra += " Keywords: " + "; ".join(keys) + "."
    outs = ["`%s`: %s" % (o["name"], mojo_doc_text(o["doc"]).rstrip("."))
            for o in m.get("outputs") or [] if o.get("doc")]
    if outs:
        extra += " Outputs: " + "; ".join(outs) + "."
    return extra + "".join(plan.method_notes(m, METHOD_NOTES))


def _method_variant(m, weighted, labels, fit_params, no_y=False):
    args, y_view, w_view, classes = data_args(m, weighted, labels, no_y)
    kw_pos, kw_args, kw_body = keyword_args(m, fit_params) if fit_params is not None else ([], [], [])
    if not (kw_pos or kw_args):
        kw_body = []
    args = args + kw_pos
    if kw_args:
        args = args + ["*"] + kw_args
    kw_args = kw_pos + kw_args
    op = "MEMBER_OP_" + m["op"]
    # (audit mojo-fit-result: a y-only fit, `y_fit`, sends no X)
    x_view = 'f32_matrix(x, rows, cols, "X")' if any(i["name"] == "X" for i in m["inputs"]) else "MemberMatrix()"
    if fit_result_output(m):
        # (before the one-array form's words: several outputs have no one element type)
        return fit_result_output_lines(m, args, mojo_forms_doc(m), kw_body, x_view, y_view, w_view, classes, labels)
    form = m["output_form"]
    elem, elem_dtype, zero = ELEMENTS.get(m["output_dtype"] or "", (None, None, None))
    if m["output_dtype_from_block"] and m["output_dtype"] in ("F32", "F64", "F16") and form == "rows":
        # adapters4 (genfix4 G4-4): the model's own dtype (F32, F64 or F16 by OUTPUTS): read as float64, which holds
        # each exactly (Mojo's API lists have one element type: never a fixed float32)
        elem, elem_dtype, zero = ELEMENTS["F64"]
    doc ='        """`%s`: %s -> %s.%s"""' % (m["name"], ", ".join(
        i["name"] for i in m["inputs"] if (weighted or i["name"] != "sample_weight") and not (no_y and i["name"] == "y")),
                                             "self" if form == "self" else (m["output_dtype"] + (
                                                 m["output_shape"] or "")), mojo_forms_doc(m))
    if m["op"] == "FIT" and m["fit_output"] is None:
        if m.get("result_read"):
            # lane mojo-fit-result (core-forms B2): the fit returns Python's result object from its own RESULT
            return result_fit_lines(m, args, result_fit_doc(m, [
                i["name"] for i in m["inputs"] if (weighted or i["name"] != "sample_weight")
                and i["name"] not in plan.KEYWORD_INPUTS and not (no_y and i["name"] == "y")]), kw_body, x_view, y_view, w_view, classes, labels)
        if labels == TEXT:
            # text labels: packed once and encoded by the core; classes_ read once after the fit (Member.fit_text)
            return (["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc] + kw_body +
                    ["        self.member.fit_text(%s, y, %s, %s, %s%s)" % (
                        x_view, w_view, "fit_keys" if kw_args else "List[String]()",
                        "fit_values" if kw_args else "List[SchemaValue]()",
                        ", outputs" if text_outputs(m) else "")])
        if kw_args:
            return (["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc] + kw_body +
                    ["        self.member.fit(%s, %s, %s, %s, fit_keys, fit_values)" % (x_view, y_view, w_view, classes)])
        return ["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc,
                "        self.member.fit(%s, %s, %s, %s)" % (x_view, y_view, w_view, classes)]
    if m["op"] == "FIT" and kw_args:
        # a fit output WITH KEYWORDS (NMF.fit_transform(X, W=, H=)): a call given one is the one fit answered in its
        # RESULT (Member.fit_result), its first output read into the list the form returns; a call given none is the
        # form's own call below, unchanged
        kcall = []
        if classes == "classes":
            kcall += ["if classes > 0:", '    fit_keys.append(String("__classes__"))',
                      "    fit_values.append(named_int(classes))"]
        kcall += ["var answer = self.member.fit_result(%s, %s, %s, MEMBER_OP_%s, fit_keys, fit_values)" % (
                      x_view, y_view, w_view, m["fit_output"]),
                  "return answer.into[DType.%s](answer.name_at(0), %s)" % (elem.lower(), elem_dtype)]
        block = ["    def %s(mut self, %s) raises -> List[%s]:" % (m["name"], ", ".join(args), elem), doc,
                 "        return self.member.fit_output_list[DType.%s](%s, %s, %s, %s, MEMBER_OP_%s, %s)" % (
                     elem.lower(), x_view, y_view, w_view, classes, m["fit_output"], elem_dtype)]
        return _keyword_lines(block, kw_body, kcall)
    if m["op"] == "FIT":
        # a fit output, SIZED BY THE CORE (the two-call protocol): asked of this state before the fit with the fit's
        # output operation (the member answers from its constructor words, or refuses in its words), then allocated
        # ABI 10 (decision (e), lane A3-R): sized from the constructor settings and THIS input, fitted or not (the C
        # API's MOJOLEARN_SIZE_FIT_OUTPUT): a refit on wider X is never sized by the last fit. fix-csmoke audit: in the
        # form the core presents (`Member.fit_output_list`: lane behind-c-b E2, mojolearn_member_call_form with the
        # fit's own X and y, as the other eight adapters ask it; no targets word: the core reads y's columns from y): a
        # dst form written by the one fit, a RESULT form (a width only the fit decides, a forecaster's forecast(y, h))
        # the one fit through mojolearn_member_call_named. `fit_outputs` refused those
        return ["    def %s(mut self, %s) raises -> List[%s]:" % (m["name"], ", ".join(args), elem), doc,
                "        return self.member.fit_output_list[DType.%s](%s, %s, %s, %s, MEMBER_OP_%s, %s)" % (
                    elem.lower(), x_view, y_view, w_view, classes, m["fit_output"], elem_dtype)]
    if form == "self" and m["op"] == "PARTIAL_FIT" and kw_args:
        # ABI 10/11: a partial fit with its keywords (Python's classes= as class_values, exog, lengths)
        return (["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc] + kw_body +
                ["        self.member.partial_fit(%s, %s, %s, %s, fit_keys, fit_values)" % (
                    x_view, y_view, w_view, classes)])
    # lane w660 (method parity; was LEFT "its keywords ... are not offered (the core's defaults hold)"): a NON-FIT
    # method's keywords (`call_keywords`) are optional arguments of THIS overload (Python's positional keywords
    # positionally, the rest keyword-only), packed once per call into fit_keys / fit_values (`keyword_args`); a call
    # given one is the method's keyworded call (`_keyword_lines`: the RESULT form, read back into the same return
    # type); a call given none makes the form's own call, unchanged. A method without such keywords is written as
    # before, byte for byte (`kw_args` empty).
    # (a partial fit keeps its own form above: its keywords are never this path's)
    keyworded = bool(kw_args) and m["op"] != "PARTIAL_FIT"
    query = m["query"] if m.get("query") is not None else -1
    if form == "self":
        block = ["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc,
                 "        self.member.update(%s, %s, %s, %s, %s)" % (op, x_view, y_view, w_view, classes)]
        kcall = ["_ = self.member.call_result(%s, %d, %s, %s, %s, fit_keys, fit_values)" % (
            op, query, x_view, y_view, w_view), "return"]
        return _keyword_lines(block, kw_body, kcall) if keyworded else block
    if form == "scalar":
        # (audit matlab-mojo, the unused-parameter rule: a score reads the fitted model's classes, so the class-codes
        # overload's count, kept for the fit overload's argument shape, is written unnamed, `_classes`; it was named
        # `classes` and never sent, which mojo_unused_parameters now fails)
        args = ["_classes: Int" if a == "classes: Int" else a for a in args]
        several = ", outputs" if labels == TEXT and text_outputs(m) else ""
        kcall = ["return self.member.score_keyworded(%s, %s, %s, %s, fit_keys, fit_values%s)" % (
            op, x_view, "y" if labels == TEXT else y_view, w_view, several)]
        if labels == TEXT:
            block = ["    def %s(mut self, %s) raises -> Float64:" % (m["name"], ", ".join(args)), doc,
                     "        return self.member.score_text(%s, %s, y, %s%s)" % (op, x_view, w_view, several)]
        else:
            block = ["    def %s(mut self, %s) raises -> Float64:" % (m["name"], ", ".join(args)), doc,
                     "        return self.member.score(%s, %s, %s, %s)" % (op, x_view, y_view, w_view)]
        return _keyword_lines(block, kw_body, kcall) if keyworded else block
    block = _rows_form(m, args, doc, op, x_view, y_view, w_view, elem, elem_dtype, keyworded)
    if not keyworded:
        return block
    kcall = ["return self.member.call_keyworded[DType.%s](%s, %d, %s, %s, %s, fit_keys, fit_values, %s)" % (
        elem.lower(), op, query, x_view, y_view, w_view, elem_dtype)]
    if m.get("list_form"):
        # (the answer's first field is the whole answer of a fit of one output; one of several is the form's own call, which
        # the core refuses, naming `<method>_outputs`' list)
        kcall = ["if len(self.member.list_counts(%s)) == 0:" % op, "    " + kcall[0]]
    return _keyword_lines(block, kw_body, kcall)


def call_keywords(m):
    """Lane w660 (method parity): the keywords a NON-FIT method form offers (`_method_variant`): the method's params
    with a Mojo form (`array_keyword`, `fit_keyword_form`), less a Python flag that selects another method (plan
    `flags`: predict(X, return_std=True) is predict_std, `method_left`) and an array-block keyword; None when there is
    none, or for a fit or a partial fit, whose forms are written as before."""
    if m["op"] in ("FIT", "PARTIAL_FIT"):
        return None
    flags = {f[0] for f in m.get("flags") or []}
    out = [q for q in m.get("params") or [] if q["name"] not in flags and not q.get("array_block")
           and (array_keyword(q) or fit_keyword_form(q) is not None)]
    return out or None


def _keyword_lines(block, kw_body, kcall):
    """Lane w660: a method form (`block`: def line, doc line, body) with its keywords: `kw_body` (keyword_args' lines:
    fit_keys / fit_values, once per call), then the keyworded call `kcall` when one was given, then the form's own
    body unchanged. One length compare for a call given none; nothing per element."""
    return (block[:2] + kw_body + ["        if len(fit_keys) > 0:"] + ["            " + c for c in kcall]
            + block[2:])


def _rows_form(m, args, doc, op, x_view, y_view, w_view, elem, elem_dtype, keyworded):
    """A non-fit ROWS method form (`_method_variant`), as it was written before lane w660 (the branches moved here
    unchanged); `keyworded`: the forms that wrote X's three arguments literally take `args` (X's three, then the
    keywords) instead."""
    form = m["output_form"]
    x_head = ", ".join(args) if keyworded else "x: List[Float32], rows: Int, cols: Int"
    if form == "rows" and elem is not None and (y_view != "MemberMatrix()" or w_view != "MemberMatrix()"
                                                or m["output_dtype"] == "I64"):
        # lane w646 (the orchestrator's generator run: AdaBoost's staged_score, op PREDICT with a query word, inputs X,
        # y, sample_weight?, was written X only, its labels x weights overloads four identical bodies): a rows method
        # (a query or not) that takes y or sample_weight sends them, as `score` does (Member.call_sized: sized by the
        # two-call protocol, then ONE call with X, y and the weights); an int64 output is the same sized call (no y:
        # MemberMatrix()). The class-codes overload's count is the fit's argument shape, unsent here (`_classes`, as
        # score's)
        args = ["_classes: Int" if a == "classes: Int" else a for a in args]
        return ["    def %s(mut self, %s) raises -> List[%s]:" % (m["name"], ", ".join(args), elem), doc,
                "        return self.member.call_sized[DType.%s](%s, %d, %s, %s, %s, %s)" % (
                    elem.lower(), op, m["query"] if m.get("query") is not None else -1, x_view, y_view, w_view,
                    elem_dtype)]
    if m.get("query") is not None:
        # a QUERY method (C24): the base operation with the method's query word (Member.call), SIZED BY ITS OWN RULE
        # (the two-call protocol: predict_log_proba as predict_proba; a size the inputs do not give is refused in
        # words, never its base operation's width)
        return ["    def %s(mut self, %s) raises -> List[%s]:" % (m["name"], x_head, elem),
                doc,
                "        return query_%s(self.member, %s, %d, x, rows, cols)" % (elem.lower(), op, m["query"])]
    if m["output_dtype"] == "I32":
        return ["    def %s(mut self, %s) raises -> List[Int32]:" % (m["name"], x_head), doc,
                "        return apply_int32(self.member, %s, x, rows, cols)" % op]
    if m.get("list_form"):
        # lane adapters-thin (K2): the one-array form unchanged; the core refuses its dst call for a fit of several
        # outputs, in its words (no counts read here), and `<method>_outputs` answers the list (_method_blocks)
        if not mojo_split_offered(m):
            raise ValueError("mojo_template: %s has a list form but no Mojo per-output form" % m["name"])
        split = m["name"] + "_outputs"
        return ["    def %s(mut self, %s) raises -> List[%s]:" % (m["name"], x_head, elem),
                doc[:-3] + " " + plan.split_doc(m["list_form"], split, "whole") + '"""',
                "        return apply_%s(self.member, %s, x, rows, cols)" % (elem.lower(), op)]
    return ["    def %s(mut self, %s) raises -> List[%s]:" % (m["name"], x_head, elem), doc,
            "        return apply_%s(self.member, %s, x, rows, cols)" % (elem.lower(), op)]


#: names a Mojo field or argument cannot take (AGENTS.md part 6: out, read, match, case; and the language's words)
#: (lane adapter-names: the words are names.py's table, the one list of Mojo's words; the rule is names.ident's)
MOJO_RESERVED = names.RESERVED["mojo"]
#: lane adapter-fix (2026-12-06; Go's train_test_split `arrays` met its wrapper's local): a keyword argument that meets
#: a name the generated method's OWN arguments and locals take (data_args, keyword_args, named_method_text) takes
#: "_value" (mojo_arg). Lane AUDIT-ADAPTERS2: the names are the method's own (method_names / named_method_names), not
#: one set for every method: the one set renamed keywords that met nothing (MarkovSwitching-style fit's `lengths` ->
#: `lengths_value`, a permutation method's `x` -> `x_value`: the keyword the Python method takes no longer worked)


def method_names(m):
    """The names a fit / update method's own arguments and locals take in EVERY variant of it (data_args over the
    weighted and label forms, keyword_args' locals and its KEYWORD_INPUTS arguments): the same keyword name in every
    overload of one method."""
    inputs = {i["name"] for i in m["inputs"]}
    taken = {"x", "rows", "cols", "fit_keys", "fit_values"}
    if "y" in inputs:
        taken |= {"y", "targets", "series", "classes", "outputs"}
    if "sample_weight" in inputs:
        taken.add("sample_weight")
    if "exog" in inputs:
        taken |= {"exog", "exog_cols"}
    if "lengths" in inputs:
        taken.add("lengths")
    if "classes" in inputs:
        taken.add("class_values")
    if m.get("result_object_given"):
        # audit mojo-fit-result: a result fit's own locals (result_fit_lines: the RESULT `answer`, TEXT labels `packed`)
        taken |= {"answer", "packed"}
    if m["op"] == "FIT" and m.get("fit_output") is not None:
        taken |= {"answer", "packed"}   # (fit_result_output_lines' and the keyworded fit output's locals)
    if x_rank3(m):
        # lane w620c: a rank-3 X's arguments (steps_variant: rows, steps, features)
        taken |= {"steps", "features"}
    return taken


def named_method_names(m):
    """The names a named method's own arguments and locals take (named_method_text): X's three when it takes X (a
    rank-3 X's steps and features too: steps_variant), and its `keys` / `values` lists."""
    taken = {"keys", "values"}
    if any(i["name"] == "X" for i in m["inputs"]):
        taken |= {"x", "rows", "cols"}
    if x_rank3(m):
        taken |= {"steps", "features"}
    # lane w646 (method parity): y and sample_weight's arguments and views (named_y_weights)
    data = {i["name"] for i in m["inputs"]}
    if "y" in data:
        taken |= {"y", "y_view", "y_data", "targets", "series"}
    if "sample_weight" in data:
        taken |= {"sample_weight", "w_view", "w_data"}
    return taken


def named_y_weights(m):
    """Lane w646 (method parity): a named method's y and sample_weight (a scorer's y, a split's y), sent as the views
    `score` sends them (Member.call_named takes both; was LEFT "the Mojo call_named wrapper passes X only"): (positional
    args, keyword args, body lines, y view, weights view). A required y is positional after X's; an optional y and
    sample_weight are `Optional[List[...]] = None` keywords (not given: no view, the core's default). Class codes are
    List[Int32]; other y List[Float32] (a `[n,t]` y with its `targets`), routed by the core as given. Cost: the views
    are made once per call, before the one call; nothing is added to a method without y."""
    data = {i["name"]: i for i in m["inputs"]}
    pos, kw, body = [], [], []
    y_view = w_view = "MemberMatrix()"
    if "y" in data:
        y = data["y"]
        codes = bool(y.get("class_codes"))
        wide, t = (None, "1") if codes else y_columns(m)
        if wide:
            kw.append("%s: Int = 1" % wide)

        def view(v):
            if t is None:
                return 'f32_matrix(%s, series, len(%s) // series, "y")' % (v, v)
            return ('i32_matrix(%s, len(%s), "y")' % (v, v) if codes else
                    'f32_matrix(%s, len(%s) // %s, %s, "y")' % (v, v, t, t))
        lst = "List[Int32]" if codes else "List[Float32]"
        if y.get("optional"):
            kw.insert(0, "y: Optional[%s] = None" % lst)
            body += ["        var y_view = MemberMatrix()", "        if y:", "            ref y_data = y.value()",
                     "            y_view = %s" % view("y_data")]
        else:
            pos.append("y: %s" % lst)
            body.append("        var y_view = %s" % view("y"))
        y_view = "y_view"
    if "sample_weight" in data:
        kw.append("sample_weight: Optional[List[Float32]] = None")
        body += ["        var w_view = MemberMatrix()", "        if sample_weight:",
                 "            ref w_data = sample_weight.value()",
                 "            w_view = weights_matrix(w_data, len(w_data))"]
        w_view = "w_view"
    return pos, kw, body, y_view, w_view


def mojo_name(name, kind):
    """THE MOJO NAME of a manifest name (lane adapter-names: names.ident, the one rule of every adapter): as it is; a
    dot or another character no Mojo name holds "_" (`Class.method` -> Class_method); "_value" after a reserved word
    (`match` -> match_value, `out` -> out_value). Every identifier this template writes from a manifest name is this."""
    return names.ident(LANG, name, kind)


def mojo_field(name):
    """A Python name as a Mojo field name: mojo_name of kind field."""
    return mojo_name(name, "field")


def mojo_arg(name, taken):
    """A method keyword's argument name: mojo_name, then "_value" while it is a name the method's own arguments and
    locals take (`taken`: method_names / named_method_names of that method)."""
    name = mojo_name(name, "param")
    while name in MOJO_RESERVED or name in taken:
        name += "_value"
    return name


def method_ident(m):
    """A method's Mojo name: its protocol's (MOJO_PROTOCOL), else mojo_name of its PUBLIC name (MCMC's fit is run).
    Lane matlab-mojo (plan `public_taken`, the names rule as C++ / Rust / Go / Julia): Python's ONE name for two core
    methods (Conv2d's forward on arrays, forward_tensor on a tape tensor id) is the core name (was: `forward` twice, an
    overload by argument types)."""
    public = m["name"] if m.get("public_taken") else m["public"]
    protocol = MOJO_PROTOCOL.get(m.get("protocol"))
    if protocol:
        return protocol
    if public.startswith("__") and public.endswith("__"):
        # a Python special name with no Mojo protocol form above: Mojo checks a special method's operands when it
        # parses the struct (`__contains__` takes exactly (self, item)), and the generated method's shape is the
        # core's, so it takes its plain core name
        public = m["name"].strip("_") or m["name"]
    return mojo_name(public, "method")


def fn_constant(path, suffix=""):
    """A function's comptime path constant FN_<PATH><suffix>: the path's plain Mojo form (names.plain) in upper case,
    then mojo_name (an upper-case name is never a Mojo word: the form is the one FN_ had)."""
    return mojo_name("FN_" + names.plain(LANG, path).upper() + suffix, "constant")


def body_constant(path):
    """The path constant of a class's method body (plan.method_bodies), private to objects_generated.mojo."""
    return "_" + fn_constant(path)


def core_name_docs(lines, core, emitted):
    """A renamed definition's docs say its core name (names.renamed_doc): appended to the one-line docstring after
    each `def` of `lines` when the Mojo name is not the core's (an escape-free language: every change is a rename)."""
    if names.bare(LANG, emitted) == core:
        return lines
    out = list(lines)
    for i in range(len(out) - 1):
        doc = out[i + 1]
        if out[i].lstrip().startswith("def ") and doc.lstrip().startswith('"""') and doc.endswith('"""') and \
                len(doc.strip()) > 6:
            out[i + 1] = doc[:-3].rstrip() + " " + names.renamed_doc(core) + '"""'
    return out


def _renamed_defs(lines, old, new):
    """`lines` with each `def <old>(` / `def <old>_...(` of a reader made `def <new>...` (an attribute's accessors are
    written by its manifest name, then renamed here: attribute_text)."""
    if old == new:
        return lines
    head = "    def " + old
    return [("    def " + new + line[len(head):]) if line.startswith(head) and line[len(head):len(head) + 1] in "(_"
            else line for line in lines]


def record_fields(fields, attrs, via=None):
    """The (field, read expression) of a struct of reads (ABI 11: "result_object", "compose"), or raise ValueError
    for a field Mojo cannot read into List[Float64] / SchemaValue (the caller LEFTs it). fields: [(name, ("attr" |
    "param", source))]. `via`: the variable holding the core's one answer of the whole object (lane adopt-rust-mojo B1:
    a composed object's `Member.present`), whose field of the Python name each attribute field is read from (one call
    for the object, was one attribute read per field)."""
    out = []
    for name, (kind, source) in fields:
        if kind == "param":
            out.append((mojo_field(name), "SchemaValue", "self.member.get_param(String(%s))" % json.dumps(source)))
            continue
        a = attrs.get(source)
        dt = (a.get("as") or a.get("dtype")) if a else None
        if a is None or a.get("state") or a.get("none") or a["compose_given"] or a.get("list") or \
                dt in ("text", "TEXT", "C64", "C128", "BF16") or a.get("dtype_from_block"):
            raise ValueError("its field %s (attribute %s) has no float64 read in Member" % (name, source))
        if via is not None:
            out.append((mojo_field(name), "List[Float64]", "%s.f64(String(%s))" % (via, json.dumps(name))))
            continue
        out.append((mojo_field(name), "List[Float64]", "self.member.attribute_as_f64(String(%s))" % json.dumps(source)))
    return out


def record_struct_text(records, cls, read):
    """The Mojo struct of a record class (declared once per class of one field list into `records`, by class name:
    {cls: (field list, lines)}); raises ValueError for one class of two field lists."""
    key = tuple((f, t) for f, t, _ in read)
    have = records.get(cls)
    if have is not None:
        if have[0] != key:
            raise ValueError("its class %s has another field list on another estimator" % cls)
        return
    lines = ["", "", "struct %s(Movable):" % cls,
             '    """Python\'s %s object: each field read once from the core\'s answer (float64 row-major) or its '
             'parameters (get_param)."""' % cls, ""]
    lines += ["    var %s: %s" % (f, t) for f, t, _ in read]
    lines += ["", "    def __init__(out self%s):" % "".join(", var %s: %s" % (f, t) for f, t, _ in read)]
    lines += ["        self.%s = %s^" % (f, f) for f, _, _ in read] or ["        pass"]
    records[cls] = (key, lines)


def record_reader_text(method, cls, read, doc, pre=()):
    """The struct's reader on the estimator (`method`), each field read once; `pre` the lines before (the one answer
    `record_fields`' `via` names)."""
    return (["    def %s(self) raises -> %s:" % (method, cls), '        """%s"""' % doc] + list(pre)
            + ["        return %s(%s)" % (cls, ", ".join(expr for _, _, expr in read))])


def result_fit(m):
    """Lane mojo-fit-result (core-forms B2; Andrew, 2026-12-11): True for a fit (no fit output) whose schema states a
    result object (STL.fit's DecomposeResult). Every form of such a fit RETURNS the object as a generated typed struct
    (`result_fit_read`), built from the fit's own RESULT (`Member.fit_result`, the one call the fit makes: the core
    keeps the object's fields in it); the fitted-state accessors stay. A caller may ignore the return."""
    return m["op"] == "FIT" and m.get("fit_output") is None and bool(m.get("result_object_given"))


def xless_fit(m):
    """A fit (no fit output) that takes no data, only keywords (its inputs only the KEYWORD_INPUTS `keyword_args` sends:
    the series is the constructor's): STL.fit, VAR.fit, ExponentialSmoothing.fit, MixedLM.fit, MCMC.run, ... Offered as
    ONE form whose arguments are the fit's keywords (`xless_fit_lines`): the one fit call with no X, y or weights, which
    returns the result object where the schema states one (`result_fit_lines`). Audit mojo-fit-result: the lane wrote
    this form for a result fit only (STL); every other X-less fit stayed LEFT as "a method without X" though its call is
    the same one Member call with no data."""
    return (m["op"] == "FIT" and m.get("fit_output") is None
            and all(i["name"] in plan.KEYWORD_INPUTS for i in m["inputs"]))


def xless_fit_lines(m, fit_params):
    """The one form of an X-less fit (`xless_fit`): its keywords (Python's positional ones first); the result object
    returned from the fit's own RESULT when the plan carries its reads (`result_read`), else the plain fit
    (`Member.fit`, the same one call as a data fit's, no data)."""
    kw_pos, kw_args, kw_body = keyword_args(m, fit_params)
    if not (kw_pos or kw_args):
        kw_body = []
    head = kw_pos + (["*"] + kw_args if kw_args else [])
    if m.get("result_read"):
        return result_fit_lines(m, head, result_fit_doc(m, []), kw_body, "MemberMatrix()", "MemberMatrix()",
                                "MemberMatrix()", "0", False)
    doc = '        """`%s`: its keywords -> self (the data is the constructor\'s).%s"""' % (m["name"], mojo_forms_doc(m))
    call = ("        self.member.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), 0%s)"
            % (", fit_keys, fit_values" if kw_body else ""))
    return ["    def %s(mut self%s) raises:" % (m["name"], "".join(", " + a for a in head)), doc] + kw_body + [call]


def result_fit_read(m, attrs, records):
    """(struct name, its reads) of a result fit's object: each field the RESULT field of its Python name, read from the
    fit's answer (`record_fields` with `via` "answer"), the struct declared once into `records`. Raises ValueError for
    a field Mojo cannot read (the caller LEFTs it)."""
    cls = mojo_name(m["result_object_class"] or "Result", "type")
    read = record_fields([(x, ("attr", x)) for x in m["result_object_attributes"]], attrs, "answer")
    record_struct_text(records, cls, read)
    return cls, read


def result_fit_plan(m, attrs, records):
    """(the method plan its text is written from, a LEFT reason or None) of an offered method (render, identifiers):
    a result fit (`result_fit`) carries its object's reads (`result_read`); one whose object has a field with no read
    is written as the plain fit returning nothing (X-less too: `xless_fit_lines`), its object LEFT."""
    if not result_fit(m):
        return m, None
    try:
        return dict(m, result_read=result_fit_read(m, attrs, records)), None
    except ValueError as why:
        cls = mojo_name(m["result_object_class"] or "Result", "type")
        return m, "its result object %s: %s" % (cls, why)


def result_fit_lines(m, head_args, doc, kw_body, x_view, y_view, w_view, classes, labels):
    """A result fit's form (`result_fit`): its keywords and, with class codes (`classes` the argument, > 0), the fit
    entry's reserved "__classes__" keyword (as `Member.fit` sends it); ONE `Member.fit_result` (op FIT, no fit output,
    the RESULT kept); the struct from that answer. TEXT labels are packed once and handed as given (`Member.fit_text`'s
    form). `m["result_read"]`: (struct name, reads) from `result_fit_read`."""
    cls, read = m["result_read"]
    body = list(kw_body)
    if classes == "classes":
        if not body:
            body = ["        var fit_keys = List[String]()", "        var fit_values = List[SchemaValue]()"]
        body += ["        if classes > 0:", '            fit_keys.append(String("__classes__"))',
                 "            fit_values.append(named_int(classes))"]
    keys, values = ("fit_keys", "fit_values") if body else ("List[String]()", "List[SchemaValue]()")
    if labels == TEXT:
        body.append("        var packed = text_labels(y)")
        y_view = "text_matrix(packed, len(y))"
    body.append("        var answer = self.member.fit_result(%s, %s, %s, 0, %s, %s)" % (
        x_view, y_view, w_view, keys, values))
    if labels == TEXT:
        body.append("        _ = len(packed.block)  # (read through y's view above: alive past the fit, AGENTS.md part 6)")
    return (["    def %s(mut self%s) raises -> %s:" % (m["name"], "".join(", " + a for a in head_args), cls), doc] + body
            + ["        return %s(%s)" % (cls, ", ".join(expr for _, _, expr in read))])


def fit_result_output(m):
    """True for a fit method whose outputs come back in its RESULT (call form "result" with a fit output): a
    forecaster's forecast(y, h), PLS's fit_transform (x_scores, y_scores), a tree's cost_complexity_pruning_path,
    LabelEncoder.fit_transform, KNeighborsTransformer's CSR graph, IPWEstimator.estimate_ate."""
    return (m["op"] == "FIT" and m.get("fit_output") is not None and m["call_form"] == "result"
            and not m.get("label_sets"))


def fit_result_output_lines(m, head_args, forms_doc, kw_body, x_view, y_view, w_view, classes, labels):
    """One form of such a method (`fit_result_output`): its data as every fit form takes it (`data_args`), its keywords,
    then ONE `Member.fit_result` with the fit's output operation; its outputs by name (`NamedOutputs`). Class codes
    with their count and TEXT labels go as `result_fit_lines` sends them."""
    body = list(kw_body)
    if classes == "classes":
        if not body:
            body = ["        var fit_keys = List[String]()", "        var fit_values = List[SchemaValue]()"]
        body += ["        if classes > 0:", '            fit_keys.append(String("__classes__"))',
                 "            fit_values.append(named_int(classes))"]
    keys, values = ("fit_keys", "fit_values") if body else ("List[String]()", "List[SchemaValue]()")
    if labels == TEXT:
        several = text_outputs(m)   # (a tree's labels of several outputs, `outputs` a row)
        body.append("        var packed = text_labels(y%s)" % (", outputs" if several else ""))
        y_view = "text_matrix(packed, len(y) // outputs, outputs)" if several else "text_matrix(packed, len(y))"
    call ="self.member.fit_result(%s, %s, %s, MEMBER_OP_%s, %s, %s)" % (
        x_view, y_view, w_view, m["fit_output"], keys, values)
    if labels == TEXT:
        body += ["        var answer = " + call,
                 "        _ = len(packed.block)  # (read through y's view above: alive past the fit)",
                 "        return answer^"]
    else:
        body.append("        return " + call)
    what = ", ".join(o["name"] for o in m.get("outputs") or [])
    doc = '        """`%s`: fits and returns its outputs%s by name.%s"""' % (
        m["name"], " (%s)" % what if what else "", forms_doc)
    return ["    def %s(mut self, %s) raises -> NamedOutputs:" % (m["name"], ", ".join(head_args)), doc] + body


def result_fit_doc(m, inputs):
    """The doc line of a result fit's form."""
    cls = m["result_read"][0]
    return ('        """`%s`: %s -> Python\'s %s (%s), from the fit\'s own RESULT; the fitted-state accessors read the '
            'same values. The return may be ignored.%s"""' % (
                m["name"], ", ".join(inputs) or "its keywords", cls, ", ".join(m["result_object_attributes"]),
                mojo_forms_doc(m)))


def attribute_lines(a):
    """An attribute's accessors under its Mojo name (mojo_name of kind attribute; lane adapter-names): written by the
    manifest name (attribute_text: the core's key stays it), each `def` renamed, the docs saying the core name."""
    name = mojo_name(a["name"], "attribute")
    out = core_name_docs(_renamed_defs(attribute_text(a), a["name"], name), a["name"], name)
    if a.get("sparse_form"):
        # audit w1107a: coef_ after sparsify(), read as a CSR container attribute is (`container_attribute_text`)
        out += ["", "    def %s(self) raises -> CSRAnswer:" % mojo_name(plan.sparse_accessor(a["name"]), "attribute"),
                '        """%s"""' % (plan.SPARSE_FORM_DOC % a["name"]),
                "        return CSRAnswer(self.member.attribute_result(String(%s)))" % json.dumps(a["name"])]
    return out


def attribute_text(a):
    # ABI 10 (lane A3-R): a handle-valued attribute (decision (d)) is a NEW fitted Member the caller owns (item -1: the
    # attribute itself; a list's item i); a list attribute item by item; a setting-shaped one has its shape beside it
    answer = a["answer"]
    doc = (a.get("doc") or a["name"]).rstrip(".")
    if answer == "class_value":
        # lane adapt2 (nn2b2 W2): the class's constant, no read
        return ["    def %s(self) -> String:" % a["name"], '        """%s: the class\'s constant."""' % doc,
                "        return String(%s)" % json.dumps(str(a["class_value"]))]
    if answer == "param":
        # lane adapt2 (nn2b2 W2): the construction value (the record), no fitted read
        return ["    def %s(self) raises -> SchemaValue:" % a["name"],
                '        """%s: the construction value (get_param)."""' % doc,
                "        return self.member.get_param(String(%s))" % json.dumps(a["name"])]
    # (Deleted, lane adopt-rust-mojo: the `answer == "dict_keys"` branch and with it Member.attribute_dict:
    # plan.attribute_answer answers no "dict_keys" since lane thin7-core (the dict is the core's "mapping" container,
    # read nested by the container accessor), so the branch was unreachable.)
    if answer == "none_sentinel":
        # lane adapt2 (lack-b2 W9): an int read whose entries may be None; ABI 14 (lane adapters2): which entries are
        # None is the core's presented form (Member.attribute_optional), no sentinel written here
        return ["    def %s(self) raises -> List[Optional[Int]]:" % a["name"],
                '        """%s: an entry may be None (Python\'s None); an empty list is None."""' % doc,
                "        return self.member.attribute_optional(String(%s))" % json.dumps(a["name"])]
    if a.get("none"):
        # ABI 11 (audit-p3-n-rand N-1): always Python's None: no read
        return ["    def %s(self) -> Optional[List[Float64]]:" % a["name"],
                '        """%s: always Python\'s None."""' % (a.get("doc") or a["name"]).rstrip("."),
                "        return None"]
    if a.get("result"):
        # lane w646 (method parity): a RESULT attribute (a search's cv_results_, a meta-estimator's estimator_ /
        # estimators_), ONE read (Member.attribute_answer): fields by name, the fitted states it holds taken by `model(k)`
        return ["    def %s(self) raises -> AttributeAnswer:" % a["name"],
                '        """%s: its fields by name (`.fields`) and the fitted models it holds (`.model(k)`, new '
                'Members the caller owns)."""' % doc,
                "        return self.member.attribute_answer(String(%s))" % json.dumps(a["name"])]
    if a.get("nested") or a.get("keyed_states"):
        # lane adapters-thin (K4): a container attribute is the core's nested RESULT, read by name in Mojo's types
        # (lane thin5-g3: the records / named / ragged / rows_tuple containers too; the ff270fa293 flat accessor of
        # `python_container_text` is deleted; audit core-asks: a labels_dict read is the core's mapping too, NamedOutputs)
        contained = container_attribute_text(a, doc)
        if contained is not None:
            return contained
    if a.get("ragged_lengths"):
        # lane wire-gen2 (lm1 G5): a list of byte strings, item by item (Member.attribute_item_bytes)
        return ["    def %s(self, item: Int) raises -> List[UInt8]:" % a["name"],
                '        """%s: item `item`, its bytes."""' % (a.get("doc") or a["name"]).rstrip("."),
                "        return self.member.attribute_item_bytes(String(%s), item)" % json.dumps(a["name"]),
                "", "    def %s_count(self) raises -> Int:" % a["name"],
                '        """The item count of %s."""' % a["name"],
                "        return self.member.attribute_items(String(%s))" % json.dumps(a["name"])]
    if a.get("mojo_stored"):
        # lane w646 (method parity): the read decides the dtype: as stored (one copy by the core)
        return ["    def %s(self) raises -> StoredAttribute:" % a["name"],
                '        """%s: as stored (`.dtype` the MOJOLEARN_DTYPE_* word of this fit, `.rows`, `.cols`, `.bytes`; a '
                'TEXT one\'s bytes split by text_values)."""' % doc,
                "        return self.member.attribute_stored(String(%s))" % json.dumps(a["name"])]
    if a.get("mojo_texts"):
        # lane w646 (method parity): a tuple / list of texts (Member.attribute_texts)
        return ["    def %s(self) raises -> List[String]:" % a["name"],
                '        """%s: its texts in order."""' % doc,
                "        return self.member.attribute_texts(String(%s))" % json.dumps(a["name"])]
    if a.get("text"):
        # lane wire-gen2 (lm1 G2): UTF-8 text / a JSON document as its text (Member.attribute_text)
        return ["    def %s(self) raises -> String:" % a["name"],
                '        """%s (%s)."""' % ((a.get("doc") or a["name"]).rstrip("."),
                                         "its JSON text" if a["text"] == "json" else "UTF-8 text"),
                "        return self.member.attribute_text(String(%s))" % json.dumps(a["name"])]
    if a.get("state"):
        return ["    def %s(self, item: Int) raises -> Member:" % a["name"],
                '        """%s: a new fitted Member (item -1 the attribute itself, else item `item` of the list)."""'
                % a["doc"].rstrip("."),
                "        return self.member.attribute_state(String(%s), item)" % json.dumps(a["name"])]
    if a.get("list"):
        return ["    def %s(self, item: Int) raises -> List[Float64]:" % a["name"],
                '        """%s: item `item`, float64 row-major."""' % a["doc"].rstrip("."),
                "        return self.member.attribute_item_f64(String(%s), item)" % json.dumps(a["name"]),
                "", "    def %s_count(self) raises -> Int:" % a["name"],
                '        """The item count of %s."""' % a["name"],
                "        return self.member.attribute_items(String(%s))" % json.dumps(a["name"])]
    if a.get("shape_by_state"):
        return _attribute_plain(a) + [
            "", "    def %s_shape(self) raises -> List[Int]:" % a["name"],
            '        """[rank, extents...] of %s as this fit\'s settings shape it."""' % a["name"],
            "        return self.member.attribute_shape(String(%s))" % json.dumps(a["name"])]
    if (a.get("rank") or 0) > 3 or a.get("shape_block"):
        # lane forms-b (ABI 15, attribute_shape_n): a rank-4+ attribute (Conv2d weight_) is read flat, row-major; its
        # every extent beside it
        return _attribute_plain(a) + [
            "", "    def %s_shape(self) raises -> List[Int]:" % a["name"],
            '        """[rank, extents...] of %s (every extent, up to rank 8)."""' % a["name"],
            "        return self.member.attribute_shape(String(%s))" % json.dumps(a["name"])]
    return _attribute_plain(a)


#: a container item's Python type as the Mojo type and the NamedOutputs read of its rank-0 field (lane adapters-thin:
#: the core writes each item in its stated type, so the read is the item itself; no cast here)
MOJO_ITEMS = {"int": ("Int", "int_at"), "float": ("Float64", "f64_at"), "bool": ("Bool", "bool_at"),
              "str": ("String", "text")}


def _static_length(shape, at):
    """Extent `at` of a manifest shape ("[2]", "[r,4]") when it is a number, else None."""
    dims = [d.strip() for d in str(shape or "").strip("[]").split(",")]
    if at < len(dims) and dims[at].isdigit():
        return int(dims[at])
    return None


def container_attribute_text(a, doc):
    """Lane adapters-thin (K4, plan attribute "nested" / "keyed_states"): a container attribute read from the core's
    NESTED RESULT (Member.attribute_result: tuple / list items "0" .. "n-1" in their stated types, rows "<i>.<j>", a
    csr's data / indices / indptr / shape), each item by name in Mojo's fixed types (a mixed tuple of a fixed length a
    Tuple, one item type a List of it; one per row a List of them; a csr a CSRAnswer); or None (the attribute's own
    form serves it). A STATE attribute keyed by another (keyed_states) keeps its own accessors and a `<name>_keys`
    accessor (Python's dict is the pairs of the two in order). Nothing cast, paired or squared here."""
    name, key = a["name"], json.dumps(a["name"])
    types = list(a.get("item_types") or [])
    if a.get("keyed_states"):
        kt = types[0] if types else "float"
        kret, kcall = {"int": ("List[Int]", "attribute_ints"), "str": ("List[String]", "attribute_texts")}.get(
            kt, ("List[Float64]", "attribute_as_f64"))
        own = attribute_text(dict(a, keyed_states=None, nested=False))
        return own + ["", "    def %s_keys(self) raises -> %s:" % (name, kret),
                      '        """The keys of Python\'s dict %s: the values of %s, in the order of %s\'s items."""' % (
                          name, a["keyed_states"], name),
                      "        return self.member.%s(String(%s))" % (kcall, json.dumps(a["keyed_states"]))]
    container, rows = a.get("container"), bool(a.get("container_rows"))
    if container == "csr":
        return ["    def %s(self) raises -> CSRAnswer:" % name,
                '        """%s: Python\'s CSR matrix (data, indices, indptr and its shape, as the core writes them)."""'
                % doc,
                "        return CSRAnswer(self.member.attribute_result(String(%s)))" % key]
    if container == "named":
        # lane thin5-g3: THE CORE'S MAPPING of a list read (core/member_container_result.mojo `_python_forms` "named":
        # field "<key>" item j's array as stored; MCMC.last_state), read by key (`.f64(key)` / `.ints(key)`)
        return ["    def %s(self) raises -> NamedOutputs:" % name,
                '        """%s (Python\'s dict over the keys %s: each key\'s values by `.f64(key)`)."""' % (
                    doc, ", ".join(a.get("item_keys") or [])),
                "        return self.member.attribute_result(String(%s))" % key]
    if container == "labels_dict":
        # audit core-asks (item 3): THE CORE'S MAPPING over another attribute's label VALUES
        # (core/member_container_result.mojo `_labels_dict`: LogisticRegressionCV.scores_), one field per label, each
        # the whole read; the first label left out for two labels. Read by key, as every language reads the same answer
        # (was the plain table here while Python, Julia and Lean answered the map)
        return ["    def %s(self) raises -> NamedOutputs:" % name,
                '        """%s (Python\'s dict keyed by the values of %s: each label\'s table by `.f64(key)`, the key '
                'the label as the core writes it: an int label its digits, `names()` lists them)."""' % (
                    doc, a.get("keys_from") or "the labels"),
                "        return self.member.attribute_result(String(%s))" % key]
    if a.get("list") or a.get("state") or a.get("text"):
        return None  # (a list of arrays, models or a text: the attribute's own accessors are the sequence)
    if container in ("ragged", "rows_tuple"):  # ("records" retired: audit w540-p4a)
        return core_form_text(a, doc, container, types)
    if a.get("dtype") in ("text", "TEXT") and not types:
        types = ["str"]
    width = a.get("width") or _static_length(a.get("shape"), 1 if rows else 0)
    mixed = len(set(types)) > 1 and all(t in MOJO_ITEMS for t in types)
    read = "        var r = self.member.attribute_result(String(%s))" % key
    if mixed and width and width >= 2:
        items = [types[k % len(types)] for k in range(width)]
        tup = "Tuple[%s]" % ", ".join(MOJO_ITEMS[t][0] for t in items)
        if not rows:
            return ["    def %s(self) raises -> %s:" % (name, tup),
                    '        """%s (Python\'s tuple, its items in their types)."""' % doc, read,
                    "        return (%s)" % ", ".join('r.%s("%d")' % (MOJO_ITEMS[t][1], k) for k, t in enumerate(items))]
        return ["    def %s(self) raises -> List[%s]:" % (name, tup),
                '        """%s (Python\'s list of tuples, one per row, their items in their types)."""' % doc, read,
                "        var n = max(r.count(\"\"), 0)",
                "        var out = List[%s](capacity=n)" % tup,
                "        for i in range(n):  # driver-loop: over the records (one per row)",
                "            var p = String(i) + \".\"",
                "            out.append((%s))" % ", ".join(
                    'r.%s(p + "%d")' % (MOJO_ITEMS[t][1], k) for k, t in enumerate(items)),
                "        return out^"]
    one = types[0] if len(set(types)) == 1 and types[0] in MOJO_ITEMS else "float"
    elem, at = MOJO_ITEMS[one]
    if not rows:
        return ["    def %s(self) raises -> List[%s]:" % (name, elem),
                '        """%s (Python\'s %s of %s)."""' % (doc, container, one), read,
                "        var n = max(r.count(\"\"), 0)",
                "        var out = List[%s](capacity=n)" % elem,
                "        for k in range(n):  # small-loop(the container's items)",
                "            out.append(r.%s(String(k)))" % at,
                "        return out^"]
    return ["    def %s(self) raises -> List[List[%s]]:" % (name, elem),
            '        """%s (Python\'s list of %ss, one per row)."""' % (doc, container), read,
            "        var n = max(r.count(\"\"), 0)",
            "        var out = List[List[%s]](capacity=n)" % elem,
            "        for i in range(n):  # driver-loop: over the records (one per row)",
            "            var p = String(i)",
            "            var w = max(r.count(p), 0)",
            "            var row = List[%s](capacity=w)" % elem,
            "            for k in range(w):  # small-loop(one record's items)",
            "                row.append(r.%s(p + \".\" + String(k)))" % at,
            "            out.append(row^)",
            "        return out^"]


# (Deleted, lane thin5-g3: MOJO_ITEM_CASTS and `python_container_text`, the ff270fa293 flat accessors of the
# containers only Python presented (thin-g3 audit). The core writes them nested for every language: `core_form_text`.)


def core_form_text(a, doc, container, types):
    """Lane thin5-g3: a records / ragged / rows_tuple container (plan CORE_CONTAINERS) read from the core's NESTED RESULT
    (core/member_container_result.mojo `_python_forms`), item by name in Mojo's fixed types:
      records     a list of rows, each row's items by key ("<i>.<key>", the keys in their stated order): one item type a
                  List of them, mixed types a Tuple (the retired parallel query holder.last_shards_); the core's item type int by default
      ragged      a tuple of tuples ("<i>.<j>"): a List of Lists (parameter_shapes); int by default
      rows_tuple  a rank-2 read's rows (fields "<i>", rank 1) as a List of Lists; any other rank the read itself, one
                  field named as the attribute (no nesting: count -1), as a List of one row
    Nothing cut, paired or cast here: the core's fields as written."""
    name, key = a["name"], json.dumps(a["name"])
    read = "        var r = self.member.attribute_result(String(%s))" % key
    if container == "rows_tuple":
        elem, rd = ("Int", "ints") if a.get("dtype") in ("I64", "I32", "U8") else ("Float64", "f64")
        return ["    def %s(self) raises -> List[List[%s]]:" % (name, elem),
                '        """%s (Python\'s tuple of its rows; a read that is not a matrix: one row)."""' % doc, read,
                "        var n = r.count(\"\")",
                "        if n < 0:",
                "            var one = List[List[%s]](capacity=1)" % elem,
                "            one.append(r.%s(String(%s)))" % (rd, key),
                "            return one^",
                "        var out = List[List[%s]](capacity=n)" % elem,
                "        for i in range(n):  # small-loop(the read's rows)",
                "            out.append(r.%s(String(i)))" % rd,
                "        return out^"]
    # ragged: a tuple of tuples, each its own length
    one = types[0] if len(set(types)) == 1 and types[0] in MOJO_ITEMS else "int"
    elem, at = MOJO_ITEMS[one]
    return ["    def %s(self) raises -> List[List[%s]]:" % (name, elem),
            '        """%s (Python\'s tuple of %s tuples, each its own length)."""' % (doc, one), read,
            "        var n = max(r.count(\"\"), 0)",
            "        var out = List[List[%s]](capacity=n)" % elem,
            "        for i in range(n):  # small-loop(the tuples)",
            "            var p = String(i)",
            "            var w = max(r.count(p), 0)",
            "            var row = List[%s](capacity=w)" % elem,
            "            for k in range(w):  # small-loop(one tuple's items)",
            "                row.append(r.%s(p + \".\" + String(k)))" % at,
            "            out.append(row^)",
            "        return out^"]


def _attribute_plain(a):
    if a["dtype"] == "labels":
        # the classes of a fit on numeric labels, float64 or int64 as stored: read as float64 values
        return ["    def %s(self) raises -> List[Float64]:" % a["name"],
                '        """%s (shape %s, the labels\' dtype; as float64)."""' % (a["doc"].rstrip("."), a["shape"]),
                "        return self.member.attribute_as_f64(String(%s))" % json.dumps(a["name"])]
    # the dtype the core serves it as: the manifest's "as" (I64 / BOOL, spec C26) over its stored "dtype" (lane
    # AUDIT-GEN: the typed accessors reinterpret the served bytes, so int32 / int64 / one-byte values read through
    # attribute_f64 were garbage; those now go through attribute_as_f64, which converts)
    served = a.get("as") or a["dtype"]
    if a.get("optional_number"):
        # lane w698c (plan.optional_number): one number that may be Python's None
        ret, call = ("Int", "attribute_int_or_none") if a["optional_number"] == "int" else (
            "Float64", "attribute_float_or_none")
        return ["    def %s(self) raises -> Optional[%s]:" % (a["name"], ret),
                '        """%s (a scalar, %s; None when Python holds None)."""' % (a["doc"].rstrip("."), served),
                "        return self.member.%s(String(%s))" % (call, json.dumps(a["name"]))]
    if a["rank"] == 0 and served in ("I64", "I32"):
        ret, call = "Int", "attribute_int"
    elif a["rank"] == 0 and served == "F64":
        ret, call = "Float64", "attribute_float"
    elif a["rank"] == 0:
        return ["    def %s(self) raises -> Float64:" % a["name"],
                '        """%s (a scalar, %s, as float64)."""' % (a["doc"].rstrip("."), served),
                "        return self.member.attribute_as_f64(String(%s))[0]" % json.dumps(a["name"])]
    elif served == "F32":
        ret, call = "List[Float32]", "attribute_f32"
    elif served == "F64":
        ret, call = "List[Float64]", "attribute_f64"
    else:
        ret, call = "List[Float64]", "attribute_as_f64"
    return ["    def %s(self) raises -> %s:" % (a["name"], ret),
            '        """%s (shape %s, %s)."""' % (a["doc"].rstrip("."), a["shape"], served),
            "        return self.member.%s(String(%s))" % (call, json.dumps(a["name"]))]


#: Python's protocol methods (the manifest's "protocol") as the Mojo names (W1C-GEN section 3 (5)): __len__ (an Int),
#: items (the RESULT of __iter__), __getitem__(ind), __call__ (ABI 11: a callable estimator)
MOJO_PROTOCOL = {"len": "__len__", "iter": "items", "getitem": "__getitem__", "call": "__call__",
                 # audit doors-data D: Python's obj[key] = value (WaveletPacket's node edit) as a named method with its
                 # keywords (Mojo's __setitem__ would take them positionally, not as the plain keywords this form takes)
                 "setitem": "set_item",
                 # Python's `key in obj` (Checkpoint, SafetensorsFile, HFConfig) as the plain method `contains`, the
                 # name C++ and Lean give it: Mojo's `__contains__` must take exactly (self, item) and the admit form
                 # takes the output words and the key by keyword, so `mojo precompile` refused the dunder ("'__contains__'
                 # requires 2 operands")
                 "contains": "contains"}


# (2026-12-17: `names_input`, a NAMES method's text-list keyword typed by its method, is deleted: the schema states the
# items of input_features, "text", and fit_keyword_form gives it `Optional[List[String]] = None` (named_texts) as before)


def exog_result(m):
    """The C call accepts the forecast regressors directly as its borrowed float32 X (one output, or several: ARIMA's
    predict_interval)."""
    inputs = m["inputs"]
    return (m["call_form"] == "result" and m["output_form"] in ("rows", "result") and len(inputs) == 1
            and inputs[0]["name"] == "exog" and inputs[0]["dtype"] == "F32" and inputs[0]["optional"])


def named_reason(m):
    """ABI 10 (lane A3-R): why a method offer.py leaves out is not served through `Member.call_named` either, or None.
    Served: a method whose outputs are a RESULT (get_feature_names_out's names, a splitter's split / get_n_splits, a
    tree's leaf counts) or one number (a method without X: get_depth, __len__), taking X (or no X) and keywords of a
    plain type. Its outputs come back as `NamedOutputs` (fields by name) or the number."""
    if m.get("c_pending"):
        return "C path: %s" % m["c_pending"]
    form = m["output_form"]
    # audit-w2-gen: a ROWS method of call form "result" (several outputs, X-less or keyword-sized rows: kneighbors,
    # sample, a forecaster's predict(h)) is served by Member.call_result (every output in the RESULT, sized by the core)
    rows_result = form == "rows" and m["call_form"] == "result"
    # lane w646b (method parity; was LEFT "outputs of form rows / self through call_named: no Mojo form here yet", 47,
    # and with it most of "a method without X", 85): capi/mojolearn_core.h "mojolearn_member_call_named with n_dst 0
    # and result != NULL keeps EVERY output of the method in the RESULT (several outputs, outputs a keyword sizes,
    # methods without X)", so a rows method of any call form is Member.call_result's (its outputs by name), and a
    # method answering the model (Python's `return self`: a builder, a reset) is that one call with the RESULT dropped
    # (`_named_method_lines`), as C++'s call_result and Lean's RESULT call make it. Which methods take this form is
    # mojo_offered's (`named`): only those its method forms LEFT (no X, keywords on a non-fit call, a scalar query);
    # an array block's method stays the admit form and a label-sets method its own form (never captured here)
    widened = form in ("rows", "self") and not m.get("label_sets") and not m.get("arrays")
    if form not in ("result", "scalar") and not rows_result and not widened:
        return "outputs of form %s through call_named: no Mojo form here yet" % form
    names = [i["name"] for i in m["inputs"]]
    # (lane w646, method parity: y and sample_weight are sent as the views `score` sends, named_y_weights; was LEFT
    # "takes y: the Mojo call_named wrapper passes X only", 32 methods)
    other = [n for n in names if n not in ("X", "y", "sample_weight")]
    if other and not exog_result(m):
        return "takes %s: the Mojo call_named wrapper passes X, y and sample_weight only" % ", ".join(other)
    if m["op"] == "FIT" or (m["op"] == "PARTIAL_FIT" and not (form == "self" and not names)):
        # (a fit has its method forms; a PARTIAL_FIT of keywords only, AutoARIMA.search, is the named form)
        return "a fit through call_named: its method forms serve it"
    x = next((i for i in m["inputs"] if i["name"] == "X"), None)
    # (lane w620c: a rank-3 X is served, rows x steps x features: named_method_text's steps_variant)
    if x is not None and x["shape"] and x["shape"].count(",") not in MOJO_RULES["x_commas"]:
        return "takes X of shape %s" % x["shape"]
    # (a typed X of rank 3, LanguageModelTrainer.train_steps' ids: the caller's MemberMatrix carries its `steps`)
    return None  # (keywords of no plain Mojo type are left to the core's default: a header line, mojo_offered)


def x_typed(m):
    """Lane w646b (method parity; was LEFT "takes X of dtype given / C64: Mojo's X is List[Float32]", 23 methods): a
    method whose X is of the caller's dtype (datetimes, complex, the model's own) takes X as a `MemberMatrix`, the
    typed view the caller makes of its own array (`host_matrix(Int(list.unsafe_ptr()), rows, cols, MEMBER_<DTYPE>)`),
    as the admit forms take their arrays and Rust / Go pass a typed view: the core admits the dtype (converted once, in
    core) or refuses it in its words. No copy here; the caller's list stays alive through the call."""
    x = next((i for i in m["inputs"] if i["name"] == "X"), None)
    return x is not None and x.get("dtype") not in (None, "F32")


def op_word(m):
    """The operation word of a method in Mojo: MEMBER_OP_<op>, or the schema's SCHEMA_OP_NAMES (64) for the names op
    (get_feature_names_out: answered by the core, no member operation)."""
    return "SCHEMA_OP_NAMES" if m["op"] == "NAMES" else "MEMBER_OP_" + m["op"]


def csr_answer_text(m):
    """The `<method>_csr` forms of a method whose answer the model's settings make a CSR matrix (manifest "csr_answer":
    sparse_output, sparse_threshold, dense_output), of a list X and of a sparse X: ONE call with no dst and a RESULT, its
    parts a CSRAnswer. A dense answer has no `indptr`: refused in words. A fit's optional y is an argument of a second
    form. The method's own form returns the dense list and refuses a CSR answer (core/member_host_door.mojo)."""
    name = method_ident(m)
    fits = m["op"] == "FIT" and m.get("fit_output") is not None
    lines = []
    for x_args, view, rows in (("x: List[Float32], rows: Int, cols: Int", _LIST_VIEW, "rows"),
                               ("x: SparseInput", "x.matrix()", "Int(x.words[1])")):
        for with_y in ((False, True) if fits and any(i["name"] == "y" for i in m["inputs"]) else (False,)):
            y_view = 'labels_matrix(y, %s, "y")' % rows if with_y else "MemberMatrix()"
            if fits:
                call = ("self.member.fit_result(%s, %s, MemberMatrix(), MEMBER_OP_%s, List[String](), "
                        "List[SchemaValue]())" % (view, y_view, m["fit_output"]))
            else:
                call = ("self.member.call_result(%s, %d, %s, %s, MemberMatrix(), List[String](), "
                        "List[SchemaValue]())" % (op_word(m), m["query"] if m.get("query") is not None else -1, view,
                                                  y_view))
            lines += ["", "    def %s_csr(mut self, %s%s) raises -> CSRAnswer:"
                      % (name, x_args, ", y: List[Float64]" if with_y else ""),
                      '        """`%s` when its answer is a sparse matrix, as the model\'s settings make it: the CSR '
                      'parts."""' % name,
                      "        return csr_answer(%s)" % call]
    return lines


def named_method_text(m):
    """`_named_method_lines`; a RANK-3 X (lane w620c) in its rows x steps x features form (`steps_variant`: the call's
    view `f32_steps`, MOJOLEARN_X_STEPS in the call_named flags, Member._call_named)."""
    lines = _named_method_lines(m)
    if x_rank3(m) and x_typed(m):
        # the caller's typed view, its step count in the view (no rows x cols list to turn into steps)
        return [lines[0], lines[1][:-3].rstrip() + ' X is a view of rows x (steps * features) whose `steps` is set."""'
                ] + lines[2:]
    if x_rank3(m):
        return steps_variant(lines)
    return lines


def _named_method_lines(m):
    """A method served through `Member.call_named` (`named_reason`): X when it takes one, its plain keywords
    (`Optional[T] = None`: not given), the query word; a RESULT method answers `NamedOutputs`, a scalar one Float64
    (`__len__`: Int). __getitem__ takes its index positionally (Python's protocol)."""
    name = method_ident(m)
    takes_x = any(i["name"] == "X" for i in m["inputs"])
    typed = x_typed(m)   # (lane w646b: X of the caller's dtype, a MemberMatrix view: x_typed)
    args = (["x: MemberMatrix"] if typed else ["x: List[Float32]", "rows: Int", "cols: Int"]) if takes_x else []
    body = ["        var keys = List[String]()", "        var values = List[SchemaValue]()"]
    taken = named_method_names(m)
    regressors = exog_result(m)
    y_view = w_view = "MemberMatrix()"   # (lane w646: named_y_weights' views; none for a protocol call)
    if m.get("protocol") == "getitem":
        first = m["params"][0]["name"] if m.get("params") else "ind"
        # audit adopt-py (the Python template's getitem bug, in this layout too): the key in ITS stated type: a text
        # key (WaveletPacket[path]) a String sent as text; an index (a grid's ind) an Int. Was Int for every
        # __getitem__, so a node path could not be given
        value = str((m["params"][0].get("value") if m.get("params") else None) or "int")
        texts = [t for t in value.split("|") if t != "None"] == ["str"]
        args.append("%s: %s" % (mojo_arg(first, taken), "String" if texts else "Int"))
        body += ["        keys.append(String(%s))" % json.dumps(first),
                 "        values.append(%s(%s))" % ("named_text" if texts else "named_int", mojo_arg(first, taken))]
    else:
        kw = []
        given = set()   # (2026-12-17) plan.check_required_given
        for q in m.get("params", []):
            # a reserved word or a name of THIS method's arguments and locals renamed (mojo_arg); the key stays Python's
            arg = mojo_arg(q["name"], taken)
            form = fit_keyword_form(q)   # (adapters4: the one keyword form of fit, admit and named methods)
            if form is None:
                continue   # the core's default holds (a header line: mojo_offered)
            given.add(q["name"])
            mojo_type, expr = form
            if regressors and q["name"] in m["python_positional"]:
                if q.get("required"):
                    args.append("%s: %s" % (arg, mojo_type))
                    body += ["        keys.append(String(%s))" % json.dumps(q["name"]),
                             "        values.append(%s)" % (expr.replace("%s.value()", "%s") % arg)]
                    continue
                args.append(optional_arg(arg, mojo_type, q))
            else:
                kw.append(optional_arg(arg, mojo_type, q))
            body += ["        if %s:" % arg, "            keys.append(String(%s))" % json.dumps(q["name"]),
                     "            values.append(%s)" % (expr % arg)]
        plan.check_required_given(LANG, "method %s" % m["name"], m.get("params"), given)
        # lane w646 (method parity): y and sample_weight, as `score` sends them (named_y_weights)
        y_pos, y_kw, y_body, y_view, w_view = named_y_weights(m)
        args += y_pos
        kw = y_kw + kw
        body += y_body
        if regressors:
            args.append("exog: Optional[List[Float32]] = None")
            kw.append("exog_cols: Int = 1")
            body += ["        var regressors = MemberMatrix()",
                     "        if exog:",
                     "            ref data = exog.value()",
                     "            if exog_cols < 1:",
                     '                raise Error("ValueError: exog_cols must be positive")',
                     '            regressors = f32_matrix(data, len(data) // exog_cols, exog_cols, "exog")']
        if kw:
            args += ["*"] + kw
    x_view = ("x" if typed else 'f32_matrix(x, rows, cols, "X")') if takes_x else "MemberMatrix()"
    if regressors:
        x_view = "regressors"
    query = m["query"] if m.get("query") is not None else -1
    call = ("self.member.call_named(%s, %d, %s, %s, %s, keys, values, MemberMatrix(), "
            "MemberMatrix())" % (op_word(m), query, x_view, y_view, w_view))
    if m["call_form"] == "names":
        # ABI 11 (decision (a)): op NAMES, the RESULT's one TEXT field "names" as the language's string list
        return ["    def %s(mut self%s) raises -> List[String]:" % (name, "".join(", " + a for a in args)),
                '        """`%s` (the Python method %s): the output feature names (the RESULT\'s TEXT field '
                '"names")."""' % (name, m["name"])] + body + ["        return %s.texts(String(\"names\"))" % call]
    outs = m.get("outputs") or []
    container = outs[0].get("container") if len(outs) == 1 else None
    if (container in plan.CORE_CONTAINERS and container != "csr" and not outs[0].get("container_rows")
            and not outs[0].get("split_by") and m["output_form"] in ("result", "rows")):
        # the one output as Mojo's List (Session.shape: Python's tuple of ints, read exactly as int64; learning_rates:
        # a list of floats): the RESULT's field read in its type (a typed read of the core's answer, no container code)
        if m["output_form"] == "rows":
            call = "self.member.call_result(%s, %d, %s, %s, %s, keys, values)" % (
                op_word(m), query, x_view, y_view, w_view)
        ints = bool(outs[0].get("item_types")) and set(outs[0]["item_types"]) == {"int"}
        return ["    def %s(mut self%s) raises -> List[%s]:" % (name, "".join(", " + a for a in args),
                                                             "Int" if ints else "Float64"),
                '        """`%s` (the Python method %s): Python\'s %s %s."""' % (
                    name, m["name"], container, outs[0]["name"])] + body + [
            "        return %s.%s(String(%s))" % (call, "ints" if ints else "f64", json.dumps(outs[0]["name"]))]
    # (lane adapters-thin, K6: a nested_result method's RESULT arrives with dotted names, "a.b")
    nested = (" Python's result[a][b] is the field a.b." if m.get("nested_result") else "")
    doc = '        """`%s` (the Python method %s) through the core\'s call_named: %s.%s"""' % (
        name, m["name"], "its RESULT's fields by name" if m["output_form"] == "result" else "its number", nested)
    if m["output_form"] == "rows":
        # audit-w2-gen (named_reason): every output of the rows method kept in the RESULT, sized by the core
        # (Member.call_result, the C API's call_named with n_dst 0): its fields by name, in Python's tuple order
        call = "self.member.call_result(%s, %d, %s, %s, %s, keys, values)" % (
            op_word(m), query, x_view, y_view, w_view)
        what = ", ".join(o["name"] for o in m.get("outputs") or []) or m["name"]
        doc = '        """`%s` (the Python method %s): its outputs (%s) by name, kept in the core\'s RESULT."""' % (
            name, m["name"], what)
        return ["    def %s(mut self%s) raises -> NamedOutputs:" % (name, "".join(", " + a for a in args)), doc] + body + (
            ["        var answer = %s" % call, "        _ = exog", "        return answer^"] if regressors else
            ["        return %s" % call])
    if m["output_form"] == "result":
        return ["    def %s(mut self%s) raises -> NamedOutputs:" % (name, "".join(", " + a for a in args)), doc] + body + (
            ["        var answer = %s" % call, "        _ = exog", "        return answer^"] if regressors else
            ["        return %s" % call])
    if m["output_form"] == "self":
        # lane w646b (method parity; named_reason `widened`): a method answering the model (Python's `return self`) is
        # ONE call (Member.call_result: mojolearn_member_call_named with n_dst 0, as C++'s self_call makes it), its
        # RESULT freed at once; the Mojo method changes this model in place, as `fit` does (nothing returned)
        call = "self.member.call_result(%s, %d, %s, %s, %s, keys, values)" % (
            op_word(m), query, x_view, y_view, w_view)
        if m["op"] == "PARTIAL_FIT":
            # an update of keywords only (AutoARIMA.search): the update entry, as every partial fit's
            return ["    def %s(mut self%s) raises:" % (name, "".join(", " + a for a in args)),
                    '        """`%s`: updates this model by its keywords (the data is the constructor\'s).%s"""' % (
                        name, mojo_forms_doc(m))] + body + [
                "        self.member.partial_fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), 0, keys, values)"]
        doc = '        """`%s` (the Python method %s, which returns the model): runs it on this model."""' % (
            name, m["name"])
        return ["    def %s(mut self%s) raises:" % (name, "".join(", " + a for a in args)), doc] + body + (
            ["        _ = %s" % call] + (["        _ = exog"] if regressors else []))
    ret = "Int" if m.get("protocol") == "len" else "Float64"
    if m["op"] == "SCORE":
        # a score by a query word (error_norm, bic, perplexity): the RESULT's field when the core kept the number
        # there, else the value word (Member.score_keyworded's rule)
        return ["    def %s(mut self%s) raises -> %s:" % (name, "".join(", " + a for a in args), ret), doc] + body + [
            "        var answer = %s" % call,
            "        if answer.field_count() > 0:",
            "            return answer.f64_at(answer.name_at(0))",
            "        return answer.value"]
    return ["    def %s(mut self%s) raises -> %s:" % (name, "".join(", " + a for a in args), ret), doc] + body + [
        "        return %s(%s.value)" % (ret, call)]


def admit_reason(m):
    """Lane wire-gen (C59): why Member.call_admit does not serve an admit method, or None."""
    # (lane adapt2: several "state" outputs, or one beside other outputs, are Member.call_admit_states' (the new states'
    # handles beside the NamedOutputs, each adopted with Member.adopt_made); nothing is left out for its kinds)
    _ = m
    return None


def admit_method_text(m):
    """Lane wire-gen (C59; Member.call_admit): an admit method. Its declared arrays as MemberMatrix views (a variadic
    list a List[MemberMatrix]; MemberMatrix() an absent optional one), its keywords Optional (None: not given; the
    core checks them in Python's order and words, a required one refused when absent), a tensor id an Int and a list
    of them a List[Int64]. Returns the call's NamedOutputs (RESULT fields by name; `.value` a scalar) and, for a method
    with word outputs (tensor ids, ints), those words beside it."""
    name = method_ident(m)
    if m["hidden"]:
        name = "_" + name  # lane adapt2 (nn2b2 W2): the core's construction step (Member.with_block), private by name
    taken = {"keys", "values", "arrays_", "words_", "flags_", "result_", "states_", "state_names_", "array_keys_"}
    args, body = [], ["        var keys = List[String]()", "        var values = List[SchemaValue]()",
                      "        var arrays_ = List[MemberMatrix]()"]
    # audit matlab-mojo (fix-cpp-args audit, as C++ / Rust / Go and Python's _dict_of_block): a NAMED block that has
    # declared arrays (the conformal X_train / y_train / X_conformalize / y_conformalize, MoEBlock.set_weights' router
    # ...) sends each declared array under its CORE name, written here; the caller names only a variadic list's
    # entries (`<list>_keys`, one per array: a dict param's array entries). Was: the caller gave one `array_keys_` for
    # the whole block and retyped the declared names, a wrong or short list naming the wrong array (or fewer names
    # than arrays). A block of only caller-named lists (a state dict) keeps its one `array_keys_`. Not on the states
    # path (call_admit_states sends no names) nor beside held arrays (their names are the core's own order).
    arrays_of = m.get("arrays") or []
    declared_named = (bool(m.get("arrays_named")) and "state" not in [o.get("kind") for o in m.get("outputs") or []]
                      and any(not a.get("variadic") for a in arrays_of)
                      and all(not a.get("held") and not a.get("held_by") for a in arrays_of))
    if declared_named:
        body.append("        var array_keys_ = List[String]()")
    # adapters5 (core-asks CA-3; genfix4 G4-2 "held_by"): an estimator param whose held arrays the block passes
    # (GradScaler.step's optimizer) is the caller's Member, first in Python's order: its held arrays go in the declared
    # place and it travels as its ESTIMATOR value (Member.estimator_value: registered once, unregistered at its free)
    owners = {}
    holds_arg = None  # lane w667: the argument whose arrays the call adds to Member.held
    for a in m.get("arrays") or []:
        if a.get("held_by") and a["held_by"] not in owners:
            owners[a["held_by"]] = mojo_arg(a["held_by"], taken)
            taken.add(owners[a["held_by"]])
            args.append("mut %s: Member" % owners[a["held_by"]])
    for a in m.get("arrays") or []:
        if a["held"] and not m.get("arrays_named"):
            # lane adapt2 (nn2b2 W1): the construction's held arrays (Member.held), in the declared place
            body += ["        for k_ in range(len(self.member.held)):  # driver-loop: over the held arrays",
                     "            arrays_.append(self.member.held[k_])"]
            continue
        if a.get("held_by"):
            # adapters5 (CA-3): the owner's held arrays (its own views, the core writes them in place), not the caller's
            owner = owners[a["held_by"]]
            body += ["        for k_ in range(len(%s.held)):  # driver-loop: over the owner's held arrays" % owner,
                     "            arrays_.append(%s.held[k_])" % owner]
            continue
        arg = mojo_arg(a["name"], taken)
        taken.add(arg)
        # lane w682c (THE MOJO WRITABLE FORM, as Rust's ArrayMut and C++'s InOut): an array the core WRITES in place
        # (the manifest's role "inout": an optimizer's step / zero_grad / grads_to_host grads, add_param_group's params)
        # is a WritableMatrix, made only from the caller's `mut` borrow (mojo_api/member.mojo `writable_f32`), its view
        # (`.view`) what the block holds; a read-only array stays a MemberMatrix
        writes = a.get("role") == "inout"
        ty, item = ("WritableMatrix", ".view") if writes else ("MemberMatrix", "")
        if a.get("variadic") and declared_named:
            # (audit matlab-mojo: the list's entries under the caller's names, one name per array, checked once)
            akeys = mojo_arg(a["name"] + "_keys", taken)
            taken.add(akeys)
            args += ["%s: List[%s]" % (arg, ty), "%s: List[String]" % akeys]
            body += ["        if len(%s) != len(%s):" % (akeys, arg),
                     "            raise Error(\"ValueError: %s: \" + String(len(%s)) + \" names for \" + String(len(%s)) "
                     "+ \" arrays\")" % (a["name"], akeys, arg),
                     "        for k_ in range(len(%s)):  # driver-loop: over the caller's arrays" % arg,
                     "            arrays_.append(%s[k_]%s)" % (arg, item),
                     "            array_keys_.append(%s[k_])" % akeys]
        elif a.get("variadic"):
            args.append("%s: List[%s]" % (arg, ty))
            body += ["        for k_ in range(len(%s)):  # driver-loop: over the caller's arrays" % arg,
                     "            arrays_.append(%s[k_]%s)" % (arg, item)]
            if a.get("holds"):
                holds_arg = (arg, item)  # lane w667 (plan "holds"): kept in Member.held after the call
        else:
            args.append("%s: %s" % (arg, ty))
            # lane w929 (as C++ / Rust / Go): an optional array of a named block that is not given (MemberMatrix(), no
            # data) sends nothing: its name with no data reached MoEBlock.set_weights as a weight given empty
            ind = "        "
            if declared_named and a.get("optional"):
                body.append("        if %s%s.data != 0:" % (arg, item))
                ind = "            "
            body.append(ind + "arrays_.append(%s%s)" % (arg, item))
            if declared_named:
                body.append(ind + "array_keys_.append(String(%s))" % json.dumps(a["name"]))
    kw = []
    required = []   # (2026-12-17) the required lists, plain arguments before the keyword-only ones
    given = set(owners)   # the params this method takes (plan.check_required_given)
    for q in m.get("params", []):
        key = json.dumps(q["name"])
        if q["name"] in owners:
            # adapters5 (CA-3): the owner as its ESTIMATOR value (its argument named above)
            body += ["        keys.append(String(%s))" % key,
                     "        values.append(%s.estimator_value())" % owners[q["name"]]]
            continue
        arg = mojo_arg(q["name"], taken)
        taken.add(arg)
        if q.get("reading") == "tensor" or q.get("bytes") or q["tuple_texts"] or q.get("dict_arrays"):
            given.add(q["name"])   # (the forms below; any other keyword's form is admit_form's)
        if q.get("reading") == "tensor":
            ty, helper = ("List[Int64]", "named_tensors") if q.get("list") else ("Int", "named_int")
        elif q.get("bytes"):
            # lane wire-gen2 (lm1, A3.3): byte strings that may hold NUL (MOJOLEARN_VALUE_BYTES)
            ty, helper = "List[List[UInt8]]", "named_bytes"
        elif q["tuple_texts"]:
            # lane adapt2 (nn1b W4): a list of tuples, each its fields' texts (named_tuple_texts)
            ty, helper = "List[List[String]]", "named_tuple_texts"
        elif q.get("dict_arrays"):
            # lane matlab-mojo (fix-cpp-args audit, owed): a dict whose array entries travel in the method's named block
            # (the conformal fit_params / predict_params, manifest "dict_arrays"; the block's variadic list "dict_of"
            # it): the DICT naming its entries, as the C++ / Rust / Go keywords and Python's `_dict_of_value` send it.
            # `<arg>_keys` the entries' names: an ARRAY entry is given in the block under its key (the variadic list's
            # `<list>_keys` names it: declared_named), a NUMBER entry is `<arg>_values[k]` (absent: every entry is an
            # array entry). The core
            # (conformal_member.mojo `_keywords`) takes each named key from the block, else the DICT's number; a method
            # with two dicts (fit_conformalize) needs this to place an entry (the core refused it in words without it).
            # Was: not offered (fit_keyword_form has no dict form), so a Mojo caller could not give it.
            kk, kv = mojo_arg(q["name"] + "_keys", taken), mojo_arg(q["name"] + "_values", taken)
            taken.update((kk, kv))
            kw += ["%s: Optional[List[String]] = None" % kk, "%s: Optional[List[Float64]] = None" % kv]
            body += ["        if %s:" % kk,
                     "            keys.append(String(%s))" % key,
                     "            if %s:" % kv,
                     "                if len(%s.value()) != len(%s.value()):" % (kv, kk),
                     "                    raise Error(\"ValueError: %s: \" + String(len(%s.value())) + \" values for \" "
                     "+ String(len(%s.value())) + \" keys\")" % (kv, kv, kk),
                     "                values.append(named_dict(%s.value(), %s.value()))" % (kk, kv),
                     "            else:",
                     "                values.append(named_dict(%s.value(), List[Float64](length=len(%s.value()), "
                     "fill=0.0)))" % (kk, kk)]
            continue
        else:
            # (adapters4, genfix4 G4-3 / driver-gaps W-DG1: an admit method's values in the fit keywords' one form,
            # `fit_keyword_form`: a plain scalar, an optional scalar of default None, a union of scalars or numbers as a
            # Value; train_step(s)' devices / logical_shards with them. Before, an optional or union value was dropped)
            # (2026-12-17: `admit_form`, a list by its items, any other value a Value: nothing is left out)
            form = admit_form(q)
            if form is None:
                continue   # the core's default holds (a header line: mojo_offered)
            ty, expr = form
            given.add(q["name"])
            if q.get("required") and (ty == "List[Float64]" or ty in LIST_FORM_TYPES):
                # (2026-12-17) a REQUIRED list, first and plain (`texts: List[String]`): the compiler asks for it.
                # (A required keyword of another form stays `Optional[T] = None`, as its typed callers give it: the
                # core refuses a missing one in Python's words.)
                required.append("%s: %s" % (arg, ty))
                body += ["        keys.append(String(%s))" % key,
                         "        values.append(%s)" % (expr.replace("%s.value()", "%s") % arg)]
                continue
            kw.append(optional_arg(arg, ty, q))
            body += ["        if %s:" % arg, "            keys.append(String(%s))" % key,
                     "            values.append(%s)" % (expr % arg)]
            continue
        kw.append(optional_arg(arg, ty, q))
        body += ["        if %s:" % arg, "            keys.append(String(%s))" % key,
                 "            values.append(%s(%s.value()))" % (helper, arg)]
    plan.check_required_given(LANG, "method %s" % m["name"], m.get("params"), given)
    args += required
    if kw:
        args += ["*"] + kw
    kinds = [o.get("kind") for o in m.get("outputs") or []]
    query = m["query"] if m.get("query") is not None else -1
    lone_class = (m.get("outputs") or [{}])[0].get("kind_name") if kinds == ["state"] else None
    # lane w929's need, applied by lane w930 with mojo_api/member.mojo: a method that answers a NEW state sends its
    # named block's names too (CausalLM.resume_generation's checkpoint is read by name): the caller's `array_keys_`,
    # first among the arguments; a block that is not named sends none (the declared order)
    state_keys = "List[String]()"
    if "state" in kinds and m.get("arrays_named"):
        state_keys = "array_keys_"
        args = ["array_keys_: List[String]"] + args
    if "state" in kinds and (kinds != ["state"] or not lone_class):
        # lane adapt2 (nn1b W1 several states; a state beside other outputs; lm3c (2) another family's): the call's
        # NamedOutputs, the words into words_, and states_[2k] / [2k + 1] the k-th new state's member handle / kind,
        # each adopted with self.member.adopt_made(states_[2k], <its class>)
        # (a state of one of several classes, "kinds" with no "kind_name": adopt_made_kind with its family's number
        # and the kind the call answers, states_[2j + 1])
        classes = [o.get("kind_name") or "one of %s (adopt_made_kind)" % "/".join(o.get("kinds") or ["?"])
                   for o in m.get("outputs") or [] if o.get("kind") == "state"]
        body.append("        var flags_ = List[Bool]()")
        for k in kinds:
            body.append("        flags_.append(%s)" % ("True" if k in ("tensor", "int") else "False"))
        # (lane mojo-over-c: the state outputs, which the entry keeps in the call's RESULT as (family, handle) pairs
        # under each output's name (core/member_state_ops.mojo `member_state_outputs`); lane mojo-audit: read BY NAME,
        # since an output the member did not make this call has no field, so "the last n fields" misread one)
        body.append("        var state_names_ = List[String]()")
        for o in m.get("outputs") or []:
            if o.get("kind") == "state":
                body.append("        state_names_.append(String(%s))" % json.dumps(o.get("name") or "state"))
        body.append("        return self.member.call_admit_states(%s, %d, keys, values, arrays_, %s, flags_, "
                    "state_names_, words_, states_)" % (op_word(m), query, state_keys))
        doc = ('        """`%s` (the Python method %s): a typed core admission. Outputs: %s; output k\'s word (a tensor '
               'id, an int) is words_[k]; the new states (%s) are states_[2j] (their handles, 0 when not made) and '
               'states_[2j + 1] (their member families), each adopted with self.member.adopt_made(states_[2j], '
               'class)."""' % (
                   name, m["name"], ", ".join("%s (%s)" % (o.get("name"), o.get("kind"))
                                              for o in m.get("outputs") or []), ", ".join(classes)))
        sig = "".join(", " + a for a in ["mut words_: List[Int64]", "mut states_: List[Int]"] + args)
        return ["    def %s(mut self%s) raises -> NamedOutputs:" % (name, sig), doc] + body
    if kinds == ["state"]:
        # lane wire-gen2 (C55 "state"; Member.call_admit_state): the new state, adopted as a Member of its class
        cls = (m.get("outputs") or [{}])[0].get("kind_name") or ""
        body.append("        return self.member.call_admit_state(%s, %d, keys, values, arrays_, %s, String(%s))"
                    % (op_word(m), query, state_keys, json.dumps(cls)))
        doc = ('        """`%s` (the Python method %s): a typed core admission answering a NEW %s as a Member this '
               'caller owns (`%s(wrapped=...)` makes the struct of it; keep this object alive while it is '
               'used)."""' % (name, m["name"], cls, cls))
        sig = "".join(", " + a for a in args)
        return ["    def %s(mut self%s) raises -> Member:" % (name, sig), doc] + body
    named_block = bool(m.get("arrays_named"))
    if named_block and not declared_named:
        # lane wire-gen2 (C54 "named": true): the caller names the arrays (a state_dict's names); a block with declared
        # arrays names them itself (declared_named, above)
        if not arrays_of:
            # lane w929: a named block that declares no array (a layer's or an optimizer's load_state_dict) is wholly the
            # caller's. Only the names were an argument, so any call was refused ("n array names for 0 arrays")
            arg = mojo_arg("arrays", taken)
            taken.add(arg)
            args = ["%s: List[MemberMatrix]" % arg] + args
            body += ["        for k_ in range(len(%s)):  # driver-loop: over the caller's arrays" % arg,
                     "            arrays_.append(%s[k_])" % arg]
        args = ["array_keys_: List[String]"] + args
    body.append("        var flags_ = List[Bool]()")
    for k in kinds:
        body.append("        flags_.append(%s)" % ("True" if k in ("tensor", "int") else "False"))
    has_words = any(k in ("tensor", "int") for k in kinds)
    if not has_words:
        body.append("        var words_ = List[Int64]()")
    if named_block:
        body.append("        return self.member.call_admit_named(%s, %d, keys, values, arrays_, array_keys_, flags_, "
                    "words_)" % (op_word(m), query))
    elif holds_arg is not None:
        # lane w667 (task O): the added arrays kept with the held ones once the core took them (a refusal raises first)
        body += ["        var r_ = self.member.call_admit(%s, %d, keys, values, arrays_, flags_, words_)" % (
                     op_word(m), query),
                 "        for k_ in range(len(%s)):  # driver-loop: over the added arrays" % holds_arg[0],
                 "            self.member.held.append(%s[k_]%s)" % holds_arg,
                 "        return r_^"]
    else:
        body.append("        return self.member.call_admit(%s, %d, keys, values, arrays_, flags_, words_)" % (
            op_word(m), query))
    doc = '        """`%s` (the Python method %s): a typed core admission. Outputs: %s%s."""' % (
        name, m["name"], ", ".join("%s (%s)" % (o.get("name"), o.get("kind")) for o in m.get("outputs") or [])
        or "none", "; output k's word (a tensor id, an int) is words_[k]" if has_words else "")
    if has_words:
        # the word outputs into the caller's list (Mojo: one NamedOutputs return, the words beside it)
        args = ["mut words_: List[Int64]"] + args
    sig = "".join(", " + a for a in args)
    return ["    def %s(mut self%s) raises -> NamedOutputs:" % (name, sig), doc] + body


#: a core member's Mojo name that meets a helper this template writes into every struct (STRUCT_HELPERS): the helper is renamed here
NameClash = names.NameClash


#: THE HELPERS EVERY GENERATED STRUCT HAS (lane matlab-mojo): the field `member` and the methods of no argument but
#: self that the template writes beside the core's members (a core member of one of these names would be a second
#: definition of one signature: CausalLM's numeric_mode_used / vendor_used and the retired distributed IVF holder's `devices` were,
#: before the helpers were renamed runtime_numeric_mode / runtime_vendor / kernel_devices / kernel_modes). The trait
#: methods of COMPACT_TRAITS are helpers of every struct alike (`core_words`, `class_name` the required ones; a core
#: member of a trait method's name would meet the trait's signature in the struct). The static `load(bytes)` and
#: `with_arrays(...)` take arguments of their own: a core constructor of that name (Sequential.load) is an overload of
#: other argument types, not a second definition (`load`: STRUCT_OVERLOADS, the struct writes the trait's load over).
STRUCT_HELPERS = frozenset({"member", "core_words", "class_name", "clone", "classes_text", "digest", "training_digest",
                            "runtime_numeric_mode", "runtime_vendor", "save_bytes", "kernel_devices", "kernel_modes",
                            "estimator_value"})


def own_members(e, ctors):
    """[(Mojo name, core name, kind)] of the core members struct plan `e` writes (its offered, named, iterated and admit
    methods, its offered attributes, its named constructors `ctors` [(entry, method)])."""
    own = [(method_ident(m), m["name"], "method") for m in e["offered_methods"]]
    own += [(method_ident(m), m["name"], "method") for m in e.get("named_methods", [])]
    # (a hidden admit method, the core's construction step, is written "_" + its name: admit_method_text)
    own += [(("_" if m.get("hidden") else "") + method_ident(m), m["name"], "method")
            for m in e.get("admit_methods", [])]
    own += [(method_ident(m), m["name"], "method") for m, _, _, _ in e.get("iterated_methods", [])]
    own += [(mojo_name(a["name"], "attribute"), a["name"], "attribute") for a in e["offered_attributes"]]
    own += [(mojo_name(method, "method"), method, "constructor") for _, method in ctors]
    return own


def struct_names_check(e, ctors):
    """Raise NameClash when a core member of estimator plan `e` (own_members) has the Mojo name of a STRUCT_HELPERS
    helper, or the Mojo name of ANOTHER core member of the struct (method vs method: Python's one name `forward` for two
    core methods; method vs attribute accessor), naming both sides. Once per struct at generation."""
    own = own_members(e, ctors)
    # (`save_bytes` and `class_name` are written only where the model file serves the class, MojolearnModelFile. A
    # core method named save, Program.save, SCVI.save, Sequential.save, LanguageModelTrainer.save, keeps its core name:
    # the helper is save_bytes since audit w685a)
    helpers = STRUCT_HELPERS if e["model_file"] is not False else STRUCT_HELPERS - {"save_bytes", "class_name"}
    by_name = {}
    for emitted, core, kind in own:
        if emitted in helpers:
            raise NameClash("mojo_template: %s's core member %s would be the Mojo name %s, the helper every generated "
                            "struct has: rename the helper in this template (the names rule)" % (e["name"], core,
                                                                                                   emitted))
        # (audit matlab-mojo: core vs core in one struct, a method and an attribute of one name included; the same core
        # member of one kind reached by two lists is one member)
        other = by_name.setdefault(emitted, (core, kind))
        if other != (core, kind):
            raise NameClash("mojo_template: %s's core %s %s and core %s %s would both be the Mojo name %s: give each "
                            "its core name (the names rule; plan `public_taken`)" % (e["name"], other[1], other[0],
                                                                                   kind, core, emitted))


def mojo_offered(plans):
    """The shared offer (plan.offered_plans), less the methods Mojo has no form for (mojo_reason), plus the parts of
    offered methods and the attributes it leaves out: (estimators, left). ABI 10 (lane A3-R): a method the shared offer
    leaves out that `Member.call_named` serves (`named_reason`: RESULT outputs, one number, no X, keywords) is offered as
    a `named_methods` entry; list, setting-shaped and handle-valued attributes have their accessors."""
    estimators, left = plan.offered_plans(plans["estimators"], MOJO_RULES)
    offered_names = {e["name"] for e in estimators}
    still_left = []
    for est, method, reason in left:
        e = next((x for x in estimators if x["name"] == est), None) if method and est in offered_names else None
        m = next((x for x in e["methods"] if x["name"] == method), None) if e is not None else None
        if m is not None and m["call_form"] == "admit":
            still_left.append((est, method, reason))   # lane wire-gen: offer.py's reason for an admit method stands
        elif m is not None and named_reason(m) is None:
            e.setdefault("named_methods", []).append(m)
            skipped = [q["name"] for q in m.get("params", []) if fit_keyword_form(q) is None and not none_only(q)]
            if skipped and m.get("protocol") != "getitem":
                still_left.append((est, method, "its keywords %s have no Mojo form here (the core's defaults hold)"
                                   % ", ".join(skipped)))
        else:
            still_left.append((est, method, reason if m is None else named_reason(m)))
    left = still_left
    for e in estimators:
        fit_params = next((m.get("params", []) for m in e["methods"] if m["name"] == "fit"), [])
        keep = []
        for m in e["offered_methods"]:
            # (lane w620c, a parity defect: a method of an ARRAY BLOCK and no X that the manifest does not mark "call":
            # "admit", the NN blocks' load_state_dict, was LEFT "a method without X"; the C entry reads a method's
            # array block whatever its call word, capi/mojolearn_core.h "mojolearn_member_call_named's ARRAY BLOCK
            # ... (a) by a method whose manifest entry lists arrays", so it is the admit form: Member.call_admit)
            # (first full tool-test run after lane w620c, 2026-12-23: a LABEL-SETS method (one variadic array "y", no
            # X) is the label-sets form below, never the admit form: MultiLabelBinarizer's fit / transform /
            # fit_transform had become `y: List[MemberMatrix] -> NamedOutputs` and lost Member.call_label_sets)
            block_only = (bool(m.get("arrays")) and not any(i["name"] == "X" for i in m["inputs"])
                          and not m.get("label_sets"))
            if m["call_form"] == "admit" or block_only:
                # lane wire-gen (C59): Member.call_admit (admit_method_text)
                why = admit_reason(m)
                if why:
                    left.append((e["name"], m["name"], why))
                else:
                    e.setdefault("admit_methods", []).append(m)
                continue
            if e.get("construct_input") == "data" and m["name"] == "fit":
                # ABI 11 (sigspec T1): the constructor takes the data and fits (init_text); no fit method
                why = mojo_reason(m)
                if why:
                    left.append((e["name"], m["name"], "the constructor's fit: %s" % why))
                else:
                    e["construct_fit"] = m
                continue
            if m["label_sets"]:
                # lane mlb-fix: THE LABEL SETS (plan `label_sets`; no X, one variadic array "y"): the method forms of
                # Member.call_label_sets (label_sets_blocks), never the X-less named form below
                keep.append(m)
                continue
            if xless_fit(m) or y_fit(m):
                # (audit mojo-fit-result, coordinator 2026-12-11: a fit whose one array is y, `y_fit`, too: its y forms
                # by `y_only_args`, through the same one Member fit call)
                # lane mojo-fit-result (core-forms B2): an X-less fit is a method form of its keywords (_method_blocks,
                # xless_fit_lines), returning Python's result object where the schema states one (STL.fit's
                # DecomposeResult); was LEFT ("a method without X"). Audit mojo-fit-result: every X-less fit (VAR,
                # ExponentialSmoothing, MixedLM, MCMC.run, ...), not only a result fit
                left += method_left(e, m, fit_params)
                keep.append(m)
                continue
            # (lane w646b, method parity: a scalar QUERY method with X, LEFT by mojo_reason "a scalar query: no Member
            # call for it", is the named scalar form too: Member.call_named with its query word answers its number;
            # every other method with X keeps its method form, mojo_reason decides it as before)
            # (SCORE with a query word too: error_norm, bic, aic, perplexity)
            scalar_query = m["output_form"] == "scalar" and m.get("query") is not None
            # (lane w646b: X of the caller's dtype, x_typed, and a rows output of a dtype ELEMENTS has no list for
            # (C64: was LEFT "an output of dtype C64 has no Mojo form here") are the named forms: the view in, the
            # RESULT's fields out (NamedOutputs.bytes_of / dtype_of read any dtype as stored))
            rows_untyped = m["output_form"] == "rows" and m["output_dtype"] not in ELEMENTS \
                and not m["output_dtype_from_block"]
            named = named_reason(m) is None and (m["call_form"] in ("names", "result") and
                                                 m["output_form"] in ("result", "scalar", "rows") or
                                                 not any(i["name"] == "X" for i in m["inputs"]) or scalar_query
                                                 or x_typed(m) or rows_untyped)
            if named:
                # served by Member.call_named (a RESULT of form "result", get_feature_names_out, an X-less number)
                e.setdefault("named_methods", []).append(m)
                skipped = [q["name"] for q in m.get("params", []) if fit_keyword_form(q) is None and not none_only(q)]
                if skipped and m.get("protocol") != "getitem":
                    left.append((e["name"], m["name"], "its keywords %s have no Mojo form here (the core's defaults "
                                 "hold)" % ", ".join(skipped)))
                continue
            why = mojo_reason(m)
            if why:
                left.append((e["name"], m["name"], why))
                continue
            left += method_left(e, m, fit_params)
            keep.append(m)
        e["offered_methods"] = keep
        e.setdefault("named_methods", [])
        if e.get("construct_with"):
            # lane wire-gen2 (nn3 construct_with): the static `with_arrays` makes the state by name and hands the
            # arrays to that method (construct_with_text); LEFT only when the method has no admit form here
            target = next((x for x in e.get("methods") or [] if x.get("name") == e["construct_with"]), None)
            # (lane w620c, a parity defect: Mamba1Block / Mamba2Block / Mamba3Block / TransformerBlock were LEFT whole
            # because their load_state_dict is not marked "call": "admit"; the core's construction steps deliver the
            # block to the method in the one Member.with_block call whatever its call word, so a target with an
            # array block is all `with_arrays` needs: its `arrays_named` the only word it reads)
            if target is None or (target.get("call") != "admit" and not target.get("arrays")):
                left.append((e["name"], None, "its construction hands a dict of arrays to %s (construct_with), which "
                             "has no admit form here: make the state by name, then call that method" %
                             e["construct_with"]))
            else:
                e["construct_with_method"] = target
        # (lane w620c: a class whose Python constructor takes **kwargs takes them as kwargs_keys / kwargs_values,
        # init_text; the LEFT line "the aliases its Python **kwargs take" is gone)
        attrs = []
        for a in e["attributes"]:
            dt = a.get("as") or a.get("dtype")
            if a["answer"] is not None:
                attrs.append(a)  # lane adapt2: answered without a plain read (attribute_text)
                continue
            if a.get("c_pending"):
                left.append((e["name"], a["name"], "C path: %s" % a["c_pending"]))
            elif a.get("result"):
                # lane GENFIX3: a meta-estimator's RESULT attribute (mojolearn_estimator_result, its fields by name);
                # lane w646 (method parity): read once by Member.attribute_answer (its fields and the fitted states it
                # holds: attribute_text); was LEFT "no Member reader of its fields here yet"
                attrs.append(a)
            elif a.get("self"):
                left.append((e["name"], a["name"], "the estimator itself (misc-b W5): the struct is that object"))
            elif ((a.get("ragged_lengths") or a.get("text")) and a.get("dtype") == "U8") or (
                    dt in ("text", "TEXT") and a.get("shape") == "scalar" and not a.get("dtype_from_block")):
                # lm1 G2 / G5 (lane wire-gen2): Member.attribute_text / attribute_item_bytes (attribute_text); a
                # scalar text attribute (a mode word, a JSON spec) as its String
                attrs.append(dict(a, text=a.get("text") or "utf8"))
            elif a.get("none") or a["compose_given"] or a.get("state"):
                attrs.append(a)   # None (no read), a struct of reads, a new Member (attribute_text)
            elif a.get("dtype_from_block") and not a.get("list"):
                # (a list's items are read as float64 one by one whatever they are stored as: attribute_text)
                # lane w646 (method parity): an attribute whose dtype the read decides (F64, I64 or TEXT per fit) is
                # read AS STORED (Member.attribute_stored: its dtype word, rows, cols and bytes; attribute_text), as
                # Go's Attribute and C++'s stored_attribute read it; was LEFT "no Member accessor for it"
                attrs.append(dict(a, mojo_stored=True))
            elif dt in ("text", "TEXT"):
                # lane w646 (method parity): a tuple / list of texts as List[String] (Member.attribute_texts, the
                # core's NUL-ended values split once); was LEFT "no Member accessor for it"
                attrs.append(dict(a, mojo_texts=True))
            elif dt in ("C64", "C128", "BF16", "U32", "I8"):
                left.append((e["name"], a["name"], "an attribute of dtype %s: Member reads numbers as float64 only "
                             "(SHARED NEED W2-CAPI: a typed attribute read)" % dt))
            else:
                # ABI 10 (lane A3-R): a "state" attribute is a new Member (Member.attribute_state), a "list" one is
                # read item by item (Member.attribute_items / attribute_item_f64), a "shape_by_state" one has its
                # run-time shape beside its flat words (Member.attribute_shape): attribute_text
                attrs.append(a)
        e["offered_attributes"] = attrs
    # thin-g3 (the manifest's "iterated": LeavePOut.split over split_window): a method whose answer Python yields a window
    # at a time is offered as a `Windows` walk (member.mojo) when its window method is served here (Member.call_named,
    # X only); its count read once from the total method; it is no longer LEFT
    for e in estimators:
        served = {m["name"]: m for m in e.get("named_methods", [])}
        for m in e.get("methods") or []:
            it = None if m["name"] in served else plan.iterated(m)
            if it is None:
                continue
            window = served.get(it[0])
            total = next((x for x in e.get("methods") or [] if x["name"] == it[1]), None)
            if window is None or total is None or not any(i["name"] == "X" for i in window["inputs"]):
                continue
            e.setdefault("iterated_methods", []).append((m, window, total, it[2]))
            left = [x for x in left if not (x[0] == e["name"] and x[1] == m["name"])]
    return estimators, left


def iterated_method_text(m, window, total, chunk):
    """The lazy form of a method Python yields a window at a time (thin-g3; `mojo_offered`): the count once (the total
    method through Member.call_named, X only), then a `Windows` whose every `next` is ONE call of the window method.
    Nothing computed here; the splits are the core's."""
    count = ((total.get("outputs") or [{}])[0]).get("name") or total["name"]
    return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> Windows:" % method_ident(m),
            '        """Python\'s `%s`, lazily: a `Windows` of at most %d splits read from the core at a time (`%s`), the '
            'count read once (`%s`). Walk it with `while w.has_next(): var splits = w.next(model.member, '
            'f32_matrix(x, rows, cols, "X"))`, each a (train, test) `Split` of the core\'s, `x` kept alive while '
            'walking."""' % (
                m["name"], chunk, window["name"], total["name"]),
            "        var answer = self.member.call_named(%s, %d, f32_matrix(x, rows, cols, \"X\"), MemberMatrix(), "
            "MemberMatrix(), List[String](), List[SchemaValue](), MemberMatrix(), MemberMatrix())" % (
                op_word(total), total["query"] if total.get("query") is not None else -1),
            "        return Windows(count_value(answer, String(%s)), %d, %s, %d)" % (
                json.dumps(count), chunk, op_word(window), window["query"] if window.get("query") is not None else -1)]


def op_names(estimators):
    """The MEMBER_OP_* names the generated structs use (imported by name; FIT always)."""
    ops = {"FIT"}
    for e in estimators:
        for m in e["offered_methods"] + e.get("named_methods", []) + e.get("admit_methods", []):
            if m["op"] != "NAMES":   # the names op is the schema's SCHEMA_OP_NAMES (`op_word`)
                ops.add(m["op"])
            if m.get("fit_output"):
                ops.add(m["fit_output"])
    return sorted(ops)


def construct_left(estimators, conformance):
    """The offered estimators whose conformance construct values (the E records' "construct" of
    capi/tests/conformance.d, spec C29; lane cfix-shared) the generated constructor has no argument for: the
    generic case cannot be made from Mojo (header lines)."""
    left = []
    by_name = {e["name"]: e for e in estimators}
    for entry in (conformance or {}).get("estimators", []):
        e = by_name.get(entry["name"])
        if e is None:
            continue
        params = {p["name"]: p for p in e["params"]}
        # (2026-12-17: a union of structured forms is a Value argument now, init_text; only a None-only one is none)
        missing = [c["param"] for c in entry.get("construct", []) if c["param"] not in params
                   or str(params[c["param"]]["value"]) in NOT_OFFERED]
        if missing:
            left.append((e["name"], None, "its conformance construct values %s have no Mojo argument here" % ", ".join(
                missing)))
    return left


FUNCTIONS_OUT = "src/mojo_api/functions_generated.mojo"
#: lane w656 (T9): the frozen distributions (`frozen_text`)
FROZEN_OUT = "src/mojo_api/frozen_generated.mojo"
#: lane w779: the objects that hold a fit (`objects_text`)
OBJECTS_OUT = "src/mojo_api/objects_generated.mojo"


def mojo_constant(c):
    """(Mojo comptime type, literal) of a manifest constant a comptime can hold (an int, a float, a bool, a text),
    else None (a table: tuples and dicts have no comptime form here)."""
    v = c["value"]
    if isinstance(v, bool):
        return "Bool", "True" if v else "False"
    if isinstance(v, int):
        return "Int", str(v)
    if isinstance(v, float):
        return "Float64", repr(v)
    if isinstance(v, str):
        return "StaticString", json.dumps(v)
    return None


def _tree_nodes(v, out):
    """The TreeValue calls that write `v` in pre-order (mojo_table_constant_lines): a dict's count, then each key and
    its value; a list's count, then its items."""
    if v is None:
        out.append("    t.none()")
    elif isinstance(v, bool):
        out.append("    t.boolean(%s)" % ("True" if v else "False"))
    elif isinstance(v, int):
        out.append("    t.integer(%d)" % v if -2 ** 63 <= v < 2 ** 63 else "    t.big_integer(%s)" % json.dumps(str(v)))
    elif isinstance(v, float):
        out.append("    t.real(%r)" % v)
    elif isinstance(v, str):
        out.append("    t.text_value(%s)" % json.dumps(v))
    elif isinstance(v, list):
        out.append("    t.list(%d)" % len(v))
        for item in v:
            _tree_nodes(item, out)
    elif isinstance(v, dict):
        out.append("    t.dict(%d)" % len(v))
        for key, item in v.items():
            out.append("    t.text_value(%s)" % json.dumps(str(key)))
            _tree_nodes(item, out)
    else:
        raise ValueError("mojo_template: a constant holds a %s, which no Mojo form writes" % type(v).__name__)


def mojo_table_constant_lines(c):
    """Lane w620c (a parity defect: every TABLE constant, a tuple / list or a dict, was left out of the Mojo API, "a
    table (tuple / dict) has no comptime form here", while Go, Rust and C++ hold them as their own constants): a
    function of the constant's name answering Mojo's nearest native form, built at each call (a few dozen values; never
    in a loop of the product): a list of texts List[String], of ints List[Int], of numbers List[Float64]; any other (a
    dict, a list of mixed or nested values) the adapter's one nested value, TreeValue (mojo_api/member.mojo: the form
    every Mojo call that takes a nested value takes, `.value()` its SchemaValue)."""
    v = c["value"]
    name = constant_name(c)
    # (the doc as a `#:` line, as a comptime constant's: a docstring would read a backslash of it as an escape)
    doc = "#: %s%s" % (c["doc"].replace("\n", " "), (" " + names.renamed_doc(c["full"])) if constant_renamed(c) else "")
    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
        return [doc, "def %s() -> List[String]:" % name,
                "    var out: List[String] = [%s]" % ", ".join(json.dumps(x) for x in v), "    return out^"]
    if isinstance(v, list) and v and all(isinstance(x, int) and not isinstance(x, bool) and -2 ** 63 <= x < 2 ** 63
                                         for x in v):
        return [doc, "def %s() -> List[Int]:" % name,
                "    var out: List[Int] = [%s]" % ", ".join(str(x) for x in v), "    return out^"]
    if isinstance(v, list) and v and all(isinstance(x, float) for x in v):
        return [doc, "def %s() -> List[Float64]:" % name,
                "    var out: List[Float64] = [%s]" % ", ".join(repr(x) for x in v), "    return out^"]
    body = []
    if c.get("form") == "pairs" and isinstance(v, list):
        # a dict whose keys are not all texts (None, a number), as the manifest writes it: [key, value] pairs
        body.append("    t.dict(%d)" % len(v))
        for key, item in v:
            _tree_nodes(key, body)
            _tree_nodes(item, body)
    else:
        _tree_nodes(v, body)
    return [doc, "def %s() -> TreeValue:" % name, "    var t = TreeValue()"] + body + ["    return t^"]


def constant_name(c):
    """A constant's comptime name <MODULE>_<NAME>: its dotted public name's plain Mojo form (names.plain: the dots and
    any other non-identifier character "_") in upper case, then mojo_name (lane adapter-names). Two that differ by letter case
    alone (constants.g, constants.G) are told apart by the schema's "one_case" (lane w1243a)."""
    full = "%s.%s" % (c["module"], c["one_case"]) if c["module"] else c["one_case"]
    return mojo_name(names.plain(LANG, full).upper(), "constant")


def constant_renamed(c):
    """True when a constant's comptime name is more than the upper case of its dotted name with "_" for the dots (its
    docs then give the core name)."""
    full = "%s.%s" % (c["module"], c["name"]) if c["module"] else c["name"]
    return constant_name(c) != full.replace(".", "_").upper()


def function_forms_lines(f):
    """A function's nested outputs, int outputs and record parts in Mojo's words (doc lines only; lane adapters-thin
    K3: no FN_<PATH>_<OUTPUT>_SPLIT_* constants, the core cuts). An output the core answers as a list (a "split_by" cut,
    a list / per_item output): FunctionOutputs.list; an output of Python's ints: FunctionOutputs.ints; a sizes output
    the core cuts by: not offered; a whole argument Python also takes as a record: its C-only parts by name."""
    lines = []
    base = fn_constant(f["path"])[len("FN_"):]   # (lane adapter-names: the path's plain form, fn_constant)
    for o in f.get("outputs") or []:
        if o.get("nested") and (o.get("split_by") or o.get("item_list")) and o.get("one_item_itself"):
            # lane last-g3 (core11, FunctionOutputSpec.one_item_itself: resample(*arrays)): the core answers ONE unnamed
            # item as the output itself, several as the list
            lines.append("#: %s's %s: one array given answers that array itself (FunctionOutputs.get(%s)); several, "
                         "Python's list of arrays: FunctionOutputs.list(%s)." % (
                             f["path"], o["name"], json.dumps(o["name"]), json.dumps(o["name"])))
        elif o.get("nested") and (o.get("split_by") or o.get("item_list")):
            lines.append("#: %s's %s is Python's list of arrays: FunctionOutputs.list(%s)." % (
                f["path"], o["name"], json.dumps(o["name"])))
        elif o.get("digest"):
            # lane last-g3 (core11, FunctionOutputSpec.digest_of): a TEXT output the core writes from the listed outputs
            lines.append("#: %s's %s is the digest text of %s, written by the core: FunctionOutputs.text(%s)." % (
                f["path"], o["name"], ", ".join(o["digest"]), json.dumps(o["name"])))
        elif o.get("container") in ("tuple", "list") and set(o.get("item_types") or []) == {"int"}:
            lines.append("#: %s's %s is Python's %s of ints: FunctionOutputs.ints(%s)." % (
                f["path"], o["name"], o["container"], json.dumps(o["name"])))
    for s in f.get("sizes_outputs") or []:
        lines.append("#: %s's %s is the core's sizes of a cut output: not offered (the core leaves it out)." % (
            f["path"], s))
    lines += function_state_lines(f, base)
    wholes = {}
    for a in f.get("arrays") or []:
        if a.get("part_of"):
            wholes.setdefault(a["part_of"], []).append(a["name"])
    for whole, parts in wholes.items():
        lines.append("#: %s's %s may be given as its record's parts, each an array by its name: %s." % (
            f["path"], whole, ", ".join(parts)))
    return lines


def function_state_lines(f, base):
    """Lane forms-b round 2 (wiring-core's function output keys) in Mojo's words: a scalar flag (plan "bool_outputs")
    read with FunctionOutputs.flag; an output of NEW states ("state_family"), the core's (family, handle) rows, taken
    item by item (FunctionOutputs.take_state / state_count); a scalar state handle ("handle_family")
    taken with its family (FunctionOutputs.take_handle, FN_<PATH>_<OUTPUT>_HANDLE_FAMILY) unless it is the handle of the
    estimator given as FN_<PATH>_<OUTPUT>_GIVEN_PARAM (FunctionOutputs.handle compares)."""
    lines = []
    for name in f.get("bool_outputs") or []:
        lines.append("#: %s's %s is Python's bool: FunctionOutputs.flag(%s)." % (f["path"], name, json.dumps(name)))
    for o in f.get("outputs") or []:
        upper = names.plain(LANG, o["name"]).upper()  # (lane adapter-names: an identifier part)
        if o.get("state_family"):
            # (lane thin3-g3, thin2-core rows 16-17: the core answers (family, handle) rows; no families constant)
            lines += ["#: %s's %s holds new states (Python's fitted estimators): FunctionOutputs.take_state(%s, item), "
                      "item below FunctionOutputs.state_count(%s)." % (
                          f["path"], o["name"], json.dumps(o["name"]), json.dumps(o["name"]))]
        elif o.get("kind") == "state":
            # lane w632 (a parity defect: read_h5ad's adata, import_model's program, importers.onnx.read's graph): ONE
            # new state as the core's [family, handle] words, taken as the model of its class (AnsweredState.member,
            # mojo_api/functions.mojo), so its methods can be called, as on Python's object of that class
            cls = o.get("kind_name") or "the class of the state (mojolearn_estimator_class)"
            lines += ["#: %s's %s is a new %s: var s = FunctionOutputs.take_state(%s, 0), then %s(wrapped=s.member())."
                      % (f["path"], o["name"], cls, json.dumps(o["name"]), o.get("kind_name") or "<its class>")]
        if "handle_family" in o:
            lines += ["#: %s's %s is a state handle: FunctionOutputs.take_handle(%s, FN_%s_%s_HANDLE_FAMILY), unless "
                      "FunctionOutputs.handle(%s) is the estimator you gave as FN_%s_%s_GIVEN_PARAM." % (
                          f["path"], o["name"], json.dumps(o["name"]), base, upper, json.dumps(o["name"]), base, upper),
                      "comptime FN_%s_%s_HANDLE_FAMILY = %d" % (base, upper, int(o["handle_family"])),
                      "comptime FN_%s_%s_GIVEN_PARAM = %s" % (base, upper, json.dumps(o.get("given_param") or ""))]
    return lines


def frozen_struct(module):
    """The Mojo struct name of a module's frozen form ("stats.norm" -> StatsNormFrozen)."""
    return "".join(p[:1].upper() + p[1:] for p in re.split(r"[._]", module) if p) + "Frozen"


def frozen_text(plans):
    """lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4; plan.frozen_modules): src/mojo_api/frozen_generated.mojo, the
    frozen distributions in the Mojo adapter's call idiom (the named values and arrays as function_call takes them):
    `var d = StatsNormFrozen(loc=l^, scale=s^)` holds the arguments the module's functions take after their first,
    the functions' ids resolved ONCE at construction, and `d.cdf(x^)` is mojo_api/functions.mojo `frozen_call`:
    function_call of stats.norm.cdf with x under its own key in front of the held arrays (the same call, so the same
    answer, bit for bit; no held array copied per call). Audit w656a: the constructor takes the distribution's own
    arguments, typed as the other languages take them (a required shape array `FunctionArray`, an optional one
    `Optional[FunctionArray] = None`, a value its Mojo type, `Optional[...] = None`: not given), so a wrong name or
    count is a compile error, as SciPy refuses it at construction; it lays them out once in the call's lists (moved,
    never copied). No value is judged here (each is the function form's, at the call). "" when no module has a
    frozen form."""
    plans = plan.plans_of(plans)
    offered = [f for f in plans["functions"] if not f.get("c_pending")]
    frozen = plan.frozen_modules(offered)
    if not frozen:
        return ""
    consts = sorted({fn_constant(f["path"]) for _m, (_h, fs) in frozen.items() for f in fs})
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
           '"""THE MOJO ADAPTER\'S FROZEN DISTRIBUTIONS (lane w656): scipy.stats.norm(loc, scale) as a struct per module',
           "that holds the call's named values and arrays and whose methods call the module's functions with them",
           '(mojo_api/functions.mojo `frozen_call`, `frozen_call_own`)."""', "",
           "from mojo_api.functions import (",
           "    FunctionArray, FunctionOutputs, function_call, function_id, frozen_call, frozen_call_own,", ")",
           "from mojo_api.values import SchemaValue",
           "from mojo_api.member import named_bool, named_float, named_int, named_integers, named_text",
           "from mojo_api.functions_generated import %s" % ", ".join(consts), ""]
    laws = plan.frozen_laws(offered)
    if laws:
        made = sorted({mojo_name(n, "object") for law in laws.values() for n in (law["object"]["name"], law["object"]["makes"])})
        out[-1:-1] = ["from mojo_api.functions import frozen_device, frozen_held",
                      "from mojo_api.objects_generated import %s" % ", ".join(made)]
    for module, (holds, fs) in frozen.items():
        name = frozen_struct(module)
        formals, lays = frozen_formals(module, fs[0], holds)
        out += ["", "struct %s(Movable):" % name,
                '    """The frozen form of %s (scipy.stats\' frozen distribution), made with its own arguments (%s): '
                '`keys` / `values` hold the named values and `array_keys` / `arrays` the arrays, as function_call takes '
                'them; each method (%s) is the function of that name called with its own arguments and them (the '
                'same call, so the same answer, bit for bit)."""' % (module, ", ".join(holds),
                                                                     ", ".join(f["name"] for f in fs)), "",
                "    var keys: List[String]",
                "    var values: List[SchemaValue]",
                "    var array_keys: List[String]",
                "    var arrays: List[FunctionArray]",
                "    var _ids: List[Int]", "",
                "    def __init__(out self, %s) raises:" % ", ".join(formals),
                '        """Holds the arguments given (an absent optional one is not sent, as the function form leaves',
                '        it out); each method\'s function id is found here, once."""',
                "        var held_keys = List[String]()",
                "        var held_values = List[SchemaValue]()",
                "        var held_array_keys = List[String]()",
                "        var held_arrays = List[FunctionArray]()"] + lays + [
                "        var ids: List[Int] = [%s]" % ", ".join("function_id(%s)" % fn_constant(f["path"]) for f in fs),
                "        self.keys = held_keys^",
                "        self.values = held_values^",
                "        self.array_keys = held_array_keys^",
                "        self.arrays = held_arrays^",
                "        self._ids = ids^"]
        for k, f in enumerate(fs):
            method = f["name"] if f["name"] not in MOJO_RESERVED_METHOD_NAMES else f["name"] + "_"
            leading, trailing = plan.frozen_own(f)
            if trailing or len(leading) > 1:
                # lane w705b: the method's own optional arguments, each sent only when given (`frozen_call_own`).
                # (matrix_normal.pdf(X, mean): several own arrays before the held names, or own arrays on both
                # sides of them, go the same way, the required ones as required formals first)
                formals, lays = frozen_leading_formals(f, leading)
                more_formals, more_lays = frozen_own_formals(f, trailing)
                formals, lays = formals + more_formals, lays + more_lays
                out += ["",
                        "    def %s(mut self, %s) raises -> FunctionOutputs:" % (method, ", ".join(formals)),
                        '        """%s with the held arguments; its own optional ones by name."""' % f["path"],
                        "        var own_array_keys = List[String]()",
                        "        var own_arrays = List[FunctionArray]()",
                        "        var own_keys = List[String]()",
                        "        var own_values = List[SchemaValue]()"] + lays + [
                        "        return frozen_call_own(self._ids[%d], own_array_keys^, own_arrays^, own_keys^, "
                        "own_values^, self.keys, self.values, self.array_keys, self.arrays)" % k]
                continue
            if not leading:
                out += ["",
                        "    def %s(self) raises -> FunctionOutputs:" % method,
                        '        """%s of the held arguments."""' % f["path"],
                        "        return function_call(self._ids[%d], self.keys, self.values, self.array_keys, "
                        "self.arrays)" % k]
                continue
            own = leading[0]["name"]
            out += ["",
                    "    def %s(mut self, var %s: FunctionArray) raises -> FunctionOutputs:" % (method, own),
                    '        """%s(%s, the held arguments)."""' % (f["path"], own),
                    "        return frozen_call(self._ids[%d], %s, %s^, self.keys, self.values, self.array_keys, "
                    "self.arrays)" % (k, json.dumps(own), own)]
        law = laws.get(module)
        if law:
            # (lane w805, SciPy's make_distribution(stats.gamma): the object with this one's parameters, shift and scale)
            o = law["object"]
            out += ["",
                    "    def law(self) raises -> %s:" % mojo_name(o["makes"], "object"),
                    '        """%s.%s of this distribution: its arrays are copied into the object."""' % (o["module"], o["name"]),
                    "        return %s(%s)" % (mojo_name(o["name"], "object"), ", ".join(
                        ["String(%s)" % json.dumps(law["name"])]
                        + ["%s=frozen_held(self.array_keys, self.arrays, %s)" % (target, json.dumps(n))
                           for n, target in plan.law_names(law) if n != "device"]
                        + ["device=frozen_device(self.keys, self.values)"]))]
    return "\n".join(out) + "\n"


def objects_text(plans):
    """lane w779 (plan.objects): src/mojo_api/objects_generated.mojo, the objects that hold a fit (scipy.interpolate's
    classes) as structs over mojo_api/objects.mojo `HeldFit`: `var s = CubicSpline(x^, y^, bc_type=Value.text("natural"))`
    calls the fit once, `s(t^)` and `s.derivative()` are each one call of a public function with what is held. The
    arguments have the reference's names; the required ones come first, in its order. An object that makes another
    (CubicSpline a PPoly) has that one's methods. A row with its fit's own name (make_interp_spline) is a def that
    answers the object: `var s = make_interp_spline(x^, y^, k=3)`. "" when the schema has no object."""
    plans = plan.plans_of(plans)
    offered = [f for f in plans["functions"] if not f.get("c_pending")]
    rows = plan.objects(offered)
    if not rows:
        return ""
    bodies = plan.method_bodies(offered)

    def path_constant(f):
        return body_constant(f["path"]) if f["path"] in bodies else fn_constant(f["path"])

    def words(items):
        return "[%s]" % ", ".join(json.dumps(n) for n in items) if items else "List[String]()"

    def named(value):
        return "named_bool(%s)" % value if isinstance(value, bool) else \
            "named_int(%d)" % value if isinstance(value, int) else "named_text(String(%s))" % json.dumps(value)

    def lists(names_items):
        return ["        var %s: List[String] = %s" % item for item in ((n, words(v)) for n, v in names_items)]

    def kept(f, keeps):
        """The outputs of `f` that an object keeps, those held as one integer, those that are int64 arrays."""
        dtypes = {o["name"]: o.get("dtype") for o in f["outputs"]}
        return lists([("keeps", [n for n, _ in keeps]), ("numbers", [n for n, value in keeps if value]),
                      ("integers", [n for n, value in keeps if not value and dtypes[n] == "I64"])])

    def formals(what, items):
        """(the formals, the statements that put them into `into`) of [(name, function's name, spec, is array, falls)]"""
        typed, lays = [], []
        for name, target, spec, array, falls, into in items:
            arg, key = mojo_name(name, "param"), json.dumps(target)
            if arg in ("held", "got", "own", "made", "self", "changed", "uses", "replaces", "drops", "takes", "keeps",
                       "numbers", "integers"):
                raise ValueError("mojo_template: %s takes %r, a name of the generated body" % (what, name))
            if array and spec.get("or_array"):
                typed.append((True, "var %s: Points" % arg))  # (one array, or a list of its coordinates)
                lays.append("        %s.put_points(%s, %s^)" % (into, key, arg))
            elif array and spec.get("list"):
                typed.append((True, "var %s: List[FunctionArray]" % arg))
                lays.append("        %s.put_list(%s, %s^)" % (into, key, arg))
            elif array and not spec["optional"]:
                typed.append((True, "var %s: FunctionArray" % arg))
                lays.append("        %s.put_array(%s, %s^)" % (into, key, arg))
            elif array:
                typed.append((False, "var %s: Optional[FunctionArray] = None" % arg))
                lays += ["        if %s:" % arg, "            %s.put_array(%s, %s.take())" % (into, key, arg)]
            else:
                form = fit_keyword_form(spec)
                if form is None and (spec.get("type") == "refuse_unless_default"
                                     or str(spec.get("value") or "").split("|") == ["None"]):
                    # (integrate.Radau's jac_sparsity: a value only None may be given for is no Mojo argument, as
                    # frozen_own_formals leaves expect's func out)
                    continue
                if form is None:
                    raise ValueError("mojo_template: %s takes %s, a value of no Mojo type" % (what, name))
                if spec["required"]:
                    typed.append((True, "%s: %s" % (arg, form[0])))
                    lays.append("        %s.put(%s, %s)" % (into, key, form[1].replace(".value()", "") % arg))
                    continue
                typed.append((False, "%s: Optional[%s] = None" % (arg, form[0])))
                lays += ["        if %s:" % arg, "            %s.%s(%s, %s)" % (
                    into, "put_given" if falls else "put", key, form[1] % arg)]
        return [t for required, t in typed if required] + [t for required, t in typed if not required], lays
    called = sorted({f["path"] for o in rows
                     for f in [m["function"] for m in o["kind"]["methods"]] + ([o["fit"]] if o["fit"] else [])})
    consts = sorted(fn_constant(path) for path in called if path not in bodies)
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
           '"""THE MOJO ADAPTER\'S OBJECTS THAT HOLD A FIT (lane w779): scipy.interpolate\'s classes as structs whose',
           'methods call the public functions with what the object holds (mojo_api/objects.mojo `HeldFit`)."""', "",
           "from std.collections import Optional",
           "from mojo_api.functions import FunctionArray, FunctionOutputs, function_id",
           "from mojo_api.member import Value, named_bool, named_float, named_int, named_text, named_texts",
           "from mojo_api.objects import HeldFit" + (", Points" if any(
               a.get("or_array") for o in rows for m in o["kind"]["methods"] for a in m["function"]["arrays"]) else "")]
    out += ["from mojo_api.functions_generated import %s" % ", ".join(consts)] if consts else []
    out += ["from mojo_api.values import SchemaValue"] if any(plan.object_stands_with(o) for o in rows) else []
    out += ["", "# the functions that only these objects call: their paths"] if bodies else []
    out += ["comptime %s = %s" % (body_constant(path), json.dumps(path)) for path in called if path in bodies] + [""]
    for o in rows:
        name, path = mojo_name(o["name"], "object"), "%s.%s" % (o["module"], o["name"])
        specs = {s["name"]: plan.object_spec(o, s["name"]) for s in o["signature"]}
        methods = o["kind"]["methods"]
        held_arrays = {n for n in o["holds"] if specs[n][0]} | {k for k, value in o["keeps"] if not value}
        ids = "        self._ids = [%s]" % ", ".join("function_id(%s)" % path_constant(m["function"]) for m in methods)
        typed, lays = formals(path, [(s["name"], s["name"], specs[s["name"]][1], specs[s["name"]][0], False, "held")
                                     for s in o["signature"]])
        if o["same_name"]:
            out += ["", "def %s(%s) raises -> %s:" % (name, ", ".join(typed), mojo_name(o["makes"], "object")),
                    '    """%s The arrays are moved in."""' % _object_doc(o["fit"]["doc"])]
        else:
            out += ["", "struct %s(Movable):" % name, '    """%s"""' % _object_doc(o["doc"]), "",
                    "    var held: HeldFit", "    var _ids: List[Int]", "",
                    "    def __init__(out self, %s) raises:" % ", ".join(typed),
                    '        """%s %s; the arrays are moved in."""' % (
                        "Fits once and holds the answer:" if o["fit"] else "Holds the arguments:",
                        ", ".join(s["name"] for s in o["signature"]))]
        body = len(out)
        out += ["        var held = HeldFit()"] + lays
        if o["fit"]:
            out += lists(zip(("fit_arrays", "fit_values"), o["fit_given"]))
            out.append("        var got = held.fit(function_id(%s), fit_arrays, fit_values)" % path_constant(o["fit"]))
        for r in o["defaults"]:
            out += ["        if held.lacks(%s)%s:" % (json.dumps(r["param"]), " and held.says(%s, %s)" % (
                        json.dumps(r["when"][0]), json.dumps(r["when"][1])) if r["when"] else ""),
                    "            held.put(%s, %s)" % (json.dumps(r["param"]), named(r["value"]))]
        out += lists([("holds", list(dict.fromkeys(list(o["holds"]) + [r["param"] for r in o["defaults"]])))])
        out.append("        held.hold(holds)")
        if o["fit"]:
            out += kept(o["fit"], o["keeps"])
            out.append("        held.keep(got^, keeps, numbers, integers)")
        if o["same_name"]:
            # (a def's body, one step left of a method's)
            out.append("        return %s(wrapped=held^)" % mojo_name(o["makes"], "object"))
            out[body:] = [line[4:] for line in out[body:]]
            continue
        out += ["        self.held = held^", ids]
        # (a method of any class can answer it: a solver's dense_output a DenseOutput)
        if any(m["answers"] == o["name"] and r["module"] == o["module"] for r in rows for m in r["kind"]["methods"]) or any(
                r["same_name"] and r["makes"] == o["name"] for r in rows):
            out += ["", "    def __init__(out self, *, var wrapped: HeldFit) raises:",
                    '        """The object a method answers, over what it holds."""',
                    "        self.held = wrapped^", ids]
        for k, m in enumerate(methods):
            f = m["function"]
            arrays = {a["name"]: a for a in f["arrays"]}
            uses = [n for n in m["held"] if n in arrays]
            typed, lays = formals("%s.%s" % (path, m["name"]), [
                (a["name"], a["argument"], a["spec"], a["array"], a["held"], "own") for a in m["own"]])
            answer = mojo_name(m["answers"], "object") if m["answers"] else "FunctionOutputs"
            out += ["", "    def %s(mut self%s) raises -> %s:" % (
                        m["name"] if m["name"] == "__call__" else mojo_name(m["name"], "method"),
                        "".join(", " + t for t in typed), answer),
                    '        """%s. With what the object holds%s."""' % (
                        _object_doc(plan.body_doc(f["doc"])).rstrip("."),
                        ": the changed object, this one stays as it is" if m["in_place"] else ""),
                    "        var own = HeldFit()"] + lays
            out += lists([("takes", [n for n in m["held"] if n not in arrays])])
            if set(uses) == held_arrays:
                call = "self.held.call(self._ids[%d], takes, own^)" % k
            else:  # (held arrays this function does not take, or the method's own of a held one's name)
                out += lists([("uses", uses)])
                call = "self.held.call_with(self._ids[%d], takes, uses, own^)" % k
            replaces = m["replaced"]
            if replaces:
                out += lists([("replaces", replaces)]) + ["        var changed = own.picked(replaces)"]
            if not m["answers"]:
                for r in m["sets"]:  # (an own argument that was not given: derivative(x) is of order 1)
                    out += ["        if own.lacks(%s):" % json.dumps(r["param"]),
                            "            own.put(%s, %s)" % (json.dumps(r["param"]), named(r["value"]))]
                out.append("        return %s" % call)
                continue
            # (an object of another class does not get what only this one holds: every held array goes into its calls)
            theirs = next(r["kind"] for r in rows if r["module"] == o["module"] and r["name"] == m["answers"])
            foreign = [] if m["answers"] == o["name"] else sorted(
                (held_arrays | set(o["holds"])) - set(theirs["arrays"] + theirs["values"]) - set(m["drops"]))
            out += ["        var got = %s" % call] + kept(f, m["keeps"]) + lists([("drops", list(m["drops"]) + foreign)])
            out.append("        var made = self.held.answered(got^, keeps, numbers, integers, drops)")
            if replaces:
                out.append("        made.adopt(changed^)")
            if len({r["param"] for r in m["sets"]}) != len(m["sets"]):
                raise ValueError("mojo_template: %s.%s sets one argument twice" % (path, m["name"]))
            for r in m["sets"]:
                put = "made.put(%s, %s)" % (json.dumps(r["param"]), named(r["value"]))
                out += ["        if self.held.says(%s, %s):" % (json.dumps(r["when"][0]), json.dumps(r["when"][1])),
                        "            " + put] if r["when"] else ["        " + put]
            out.append("        return %s(wrapped=made^)" % answer)
        stands = plan.object_stands_for(o)
        beside = plan.object_stands_with(o) if stands else []
        if beside:  # (lane w1325: an array alone would leave out what goes with it, so it is put into the call's lists)
            out += ["", "    def given(self, name: String, mut keys: List[String], mut values: List[SchemaValue],",
                    "              mut array_keys: List[String], mut arrays: List[FunctionArray]) raises:",
                    '        """Puts this object into a call\'s arguments as its array `name`: its `%s`, with %s, each unless' % (
                        stands, ", ".join("`%s`" % n for n, _, _, _ in beside)),
                    '        the call already gives it. The lists are then those of `function_call`."""',
                    "        array_keys.append(name.copy())",
                    "        arrays.append(self.held.array(%s))" % json.dumps(stands)]
            for n, held, _, value in beside:
                out.append("        self.held.array_beside(%s, %s, array_keys, arrays)" % (json.dumps(n), json.dumps(held))
                           if held else "        if %s not in keys:" % json.dumps(n))
                if not held:
                    out += ["            keys.append(String(%s))" % json.dumps(n),
                            "            values.append(%s)" % named(value)]
        elif stands:  # (the schema's "stands_for")
            out += ["", "    def given(self) raises -> FunctionArray:",
                    '        """The array that is this object where a function takes one: its `%s`."""' % stands,
                    "        return self.held.array(%s)" % json.dumps(stands)]
        out += object_operators_mojo(o, name, lists, kept)
    return "\n".join(out) + "\n"


def object_operators_mojo(o, name, lists, kept):
    """lane w813: the operators of an object that has them (StateSpace; the schema's "operators"): with another object the
    method's own call with that one's arrays, with an array the method itself."""
    out = []
    dunders = {"*": "mul", "+": "add", "-": "sub", "/": "truediv"}
    for symbol, forms in sorted((o["kind"].get("operators") or {}).items()):
        verb = dunders[symbol]
        if forms.get("object"):
            k, m = next((k, m) for k, m in enumerate(o["kind"]["methods"]) if m["name"] == forms["object"])
            arrays = {a["name"] for a in m["function"]["arrays"]}
            out += ["", "    def __%s__(mut self, other: Self) raises -> Self:" % verb,
                    '        """`%s` with the other object\'s arrays."""' % m["name"]]
            out += lists([("operand", list(o["kind"]["operand"])), ("targets", list(o["kind"]["operand"].values())),
                          ("takes", [n for n in m["held"] if n not in arrays]), ("uses", [n for n in m["held"] if n in arrays])])
            out += ["        var own = other.held.lent(operand, targets)",
                    "        var got = self.held.call_with(self._ids[%d], takes, uses, own^)" % k]
            out += kept(m["function"], m["keeps"]) + lists([("drops", m["drops"])])
            out += ["        return Self(wrapped=self.held.answered(got^, keeps, numbers, integers, drops))"]
        for form, dunder in (("value", verb), ("reflected", "r" + verb)):
            if forms.get(form):
                out += ["", "    def __%s__(mut self, var other: FunctionArray) raises -> Self:" % dunder,
                        '        """`%s`."""' % forms[form],
                        "        return self.%s(other^)" % mojo_name(forms[form], "method")]
        if forms.get("alone"):
            out += ["", "    def __neg__(mut self) raises -> Self:", '        """`%s`."""' % forms["alone"],
                    "        return self.%s()" % mojo_name(forms["alone"], "method")]
    # lane w1232a (the schema's "spellings"): p[k], p == q, p(q) and p / q, whose methods need answer no object of the class
    named = {"==": ("__eq__", "Bool"), "()": ("__call__", "Self"), "/": ("__truediv__", "FunctionOutputs")}
    for symbol, forms in sorted((o["kind"].get("spellings") or {}).items()):
        if symbol == "[]":
            _, m = plan.object_method(o, forms["value"])
            out += ["", "    def __getitem__(mut self, k: %s) raises -> FunctionOutputs:" % fit_keyword_form(m["own"][0]["spec"])[0],
                    '        """`%s`."""' % forms["value"], "        return self.%s(k)" % mojo_name(forms["value"], "method")]
            continue
        k, m = plan.object_method(o, forms["object"])
        dunder, answer = named[symbol]
        arrays = {a["name"] for a in m["function"]["arrays"]}
        out += ["", "    def %s(mut self, other: Self) raises -> %s:" % (dunder, answer),
                '        """`%s` with the other object\'s arrays."""' % m["name"]]
        out += lists([("operand", list(o["kind"]["operand"])), ("targets", list(o["kind"]["operand"].values())),
                      ("takes", [n for n in m["held"] if n not in arrays]), ("uses", [n for n in m["held"] if n in arrays])])
        call = "self.held.call_with(self._ids[%d], takes, uses, own^)" % k
        out.append("        var own = other.held.lent(operand, targets)")
        if m["answers"]:
            out += ["        var got = %s" % call] + kept(m["function"], m["keeps"]) + lists([("drops", m["drops"])])
            out.append("        return Self(wrapped=self.held.answered(got^, keeps, numbers, integers, drops))")
        elif symbol == "==":
            out += ["        var got = %s" % call, "        return got.flag(%s)" % json.dumps(m["function"]["outputs"][0]["name"]),
                    "", "    def __ne__(mut self, other: Self) raises -> Bool:",
                    '        """Whether `%s` says no."""' % m["name"], "        return not self.__eq__(other)"]
        else:
            out.append("        return %s" % call)
    return out


def _object_doc(doc):
    """An object's doc as a docstring's text."""
    return " ".join(doc.split()).replace("\\", "\\\\").replace('"""', "'''")


def frozen_leading_formals(f, leading):
    """(the typed formals, the statements collecting them) of a frozen method's own arrays BEFORE the held names,
    where they go through `frozen_call_own`: a required one `var X: FunctionArray`, an optional one after them
    `var mean: Optional[FunctionArray] = None`. Refused: a required array after an optional one."""
    arrays = {a["name"]: a for a in f["arrays"]}
    formals, lays, optional_seen = [], [], False
    for s in leading:
        name, key = s["name"], json.dumps(s["name"])
        if name in MOJO_RESERVED_METHOD_NAMES or name == "self" or name.startswith("own_"):
            raise ValueError("mojo_template: %s takes %r, which Mojo cannot name" % (f["path"], name))
        if (arrays.get(name) or {}).get("optional"):
            optional_seen = True
            formals.append("var %s: Optional[FunctionArray] = None" % name)
            lays += ["        if %s:" % name, "            own_array_keys.append(String(%s))" % key,
                     "            own_arrays.append(%s.take())" % name]
            continue
        if optional_seen:
            raise ValueError("mojo_template: %s takes the required %s after an optional argument" % (f["path"], name))
        formals.append("var %s: FunctionArray" % name)
        lays += ["        own_array_keys.append(String(%s))" % key, "        own_arrays.append(%s^)" % name]
    return formals, lays


def frozen_own_formals(f, trailing):
    """lane w705b: (the typed formals, the statements collecting them) of a frozen method's own optional arguments: an
    array `var lb: Optional[FunctionArray] = None`, a value its Mojo type (a list of ints `Optional[List[Int64]]`). A
    value that only None may be given for (expect's func) is no Mojo argument."""
    params = {p["name"]: p for p in f["params"]}
    formals, lays = [], []
    for s in trailing:
        name, key = s["name"], json.dumps(s["name"])
        if name in MOJO_RESERVED_METHOD_NAMES or name == "self" or name.startswith("own_"):
            raise ValueError("mojo_template: %s takes %r, which Mojo cannot name" % (f["path"], name))
        if s["array"]:
            formals.append("var %s: Optional[FunctionArray] = None" % name)
            lays += ["        if %s:" % name, "            own_array_keys.append(String(%s))" % key,
                     "            own_arrays.append(%s.take())" % name]
            continue
        words = str((params.get(name) or {}).get("value") or "").split("|")
        if words == ["None"]:
            continue
        typed = _frozen_value_type(words)
        if typed is None:
            raise ValueError("mojo_template: %s takes %s, a value of no plain Mojo type (%r)" % (
                f["path"], name, words))
        if words[0] == "int" and ("tuple" in words or "list" in words):
            typed = ("int", "List[Int64]", "named_integers")
        formals.append("%s: Optional[%s] = None" % (name, typed[1]))
        lays += ["        if %s:" % name, "            own_keys.append(String(%s))" % key,
                 "            own_values.append(%s(%s.value()%s))" % (
                     typed[2], name, ", 0" if typed[2] == "named_integers" else "")]
    return formals, lays


#: audit w656a: a frozen form's held value as its Mojo type (the manifest's "value" words: device "str|None")
_FROZEN_VALUE_TYPES = (("bool", "Bool", "named_bool"), ("int", "Int", "named_int"), ("float", "Float64", "named_float"),
                       ("str", "String", "named_text"))


def _frozen_value_type(words):
    """audit w775: the row of _FROZEN_VALUE_TYPES a value of these manifest words (a list: "int|float" split) is typed
    by: the first word's, but Float64 for an int that may be a float (wishart's df, a confidence_level: a Mojo literal
    3 is a Float64 where one is asked for, and 3.5 is no Int). None: no plain Mojo type."""
    first = "float" if words[0] == "int" and "float" in words else words[0]
    return next((t for t in _FROZEN_VALUE_TYPES if first == t[0]), None)


def frozen_formals(module, f, holds):
    """audit w656a: (the typed formals, the statements laying them out) of a frozen form's constructor, from the first
    function's signature after its own first argument (`holds`, plan.frozen_modules'): a required array
    `var df: FunctionArray`, an optional one `var loc: Optional[FunctionArray] = None`, a value `device:
    Optional[String] = None` (its type from the manifest's "value" words). Every formal is positional-or-keyword, in
    the schema's order. Refused (the generator stops, naming it): a required argument after an optional one, a value
    of no plain type, a name Mojo cannot take."""
    arrays = {a["name"]: a for a in f["arrays"]}
    params = {p["name"]: p for p in f["params"]}
    formals, lays, optional_seen = [], [], False
    for held in holds:
        if (held in MOJO_RESERVED_METHOD_NAMES or held in ("ids", "self") or held.startswith("held_")
                or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", held)):  # (the constructor's own locals: held_*, ids;
            # a capital is a name of its own in Mojo: hypergeom's M beside n and N, as SciPy spells them)
            raise ValueError("mojo_template: %s's frozen form holds %r, which Mojo cannot name" % (module, held))
        key = json.dumps(held)
        if held in arrays:
            if arrays[held]["optional"]:
                optional_seen = True
                formals.append("var %s: Optional[FunctionArray] = None" % held)
                lays += ["        if %s:" % held,
                         "            held_array_keys.append(String(%s))" % key,
                         "            held_arrays.append(%s.take())" % held]
            else:
                if optional_seen:
                    raise ValueError("mojo_template: %s's frozen form takes the required %s after an optional "
                                     "argument" % (module, held))
                formals.append("var %s: FunctionArray" % held)
                lays += ["        held_array_keys.append(String(%s))" % key, "        held_arrays.append(%s^)" % held]
            continue
        p = params.get(held)
        words = str((p or {}).get("value") or "")
        typed = _frozen_value_type(words.split("|"))
        if p is None or typed is None:
            raise ValueError("mojo_template: %s's frozen form holds %s, a value of no plain Mojo type (%r)" % (
                module, held, words))
        if p.get("required") and any(later in arrays and not arrays[later]["optional"]
                                     for later in holds[holds.index(held) + 1:]):
            # (wishart / invwishart: scipy's order is (df, scale); a REQUIRED value held before a required array
            # is a required formal itself, so the array after it keeps its place and its requiredness)
            if optional_seen:
                raise ValueError("mojo_template: %s's frozen form takes the required %s after an optional "
                                 "argument" % (module, held))
            formals.append("%s: %s" % (held, typed[1]))
            lays += ["        held_keys.append(String(%s))" % key,
                     "        held_values.append(%s(%s))" % (typed[2], held)]
            continue
        optional_seen = True
        formals.append("%s: Optional[%s] = None" % (held, typed[1]))
        lays += ["        if %s:" % held,
                 "            held_keys.append(String(%s))" % key,
                 "            held_values.append(%s(%s.value()))" % (typed[2], held)]
    return formals, lays


#: method names a Mojo struct cannot take as written (keywords and the argument conventions)
MOJO_RESERVED_METHOD_NAMES = ("out", "read", "match", "case", "fn", "def", "struct", "var", "ref", "mut")


def functions_text(plans):
    """mojo_api/functions_generated.mojo (pass 3, C_LIBRARY_PASS3_SPEC.md 4.5 and 5.5): each public function's path
    (the name mojolearn_function_find takes, found once) and each public constant a comptime can hold. The calls
    themselves go through the runtime's function call (lane A-MOJO, wave 3: mojo_api has no function call yet), so
    no wrapper is generated here; a constant that is a table is a function of its name answering Mojo's nearest native
    form of it (lane w620c: `mojo_table_constant_lines`; it was listed as not offered). (`plans`: the plans, or a
    manifest a test hands over, planned first.)"""
    plans = plan.plans_of(plans)
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
           '"""THE MOJO ADAPTER\'S FUNCTIONS AND CONSTANTS, GENERATED (lane R2 GEN-3): the public path of each function',
           "of the core (FN_<MODULE>_<NAME>, for mojolearn_function_find) and each public constant a comptime holds",
           "(<MODULE>_<NAME>). Regenerate with python3 tools/ops/gen_member_schema.py && python3",
           "tools/ops/gen_adapters.py --lang mojo.", ""]
    left = []
    for f in plans["functions"]:
        if f.get("c_pending"):
            left.append("'%s': not served by the C library yet: %s" % (f["path"], f["c_pending"]))
    # (lane w620c: a table constant is no longer left out: mojo_table_constant_lines, a function of its name)
    if left:
        out.append("NOT OFFERED IN THIS PASS:")
        out += ["  " + x.replace('"""', "'''") for x in left]
    out += ['"""', ""]
    if any(mojo_constant(c) is None for c in plans["constants"]):
        # (lane w620c) the nested value a table constant of mixed or nested values answers
        out += ["from mojo_api.member import TreeValue", ""]
    # (a class's method body has no public name: its path is a private constant of objects_generated.mojo, `objects_text`)
    bodies = plan.method_bodies(f for f in plans["functions"] if not f.get("c_pending"))
    for f in plans["functions"]:
        if not f.get("c_pending") and f["path"] not in bodies:
            out.append("#: %s" % f["doc"].replace("\n", " "))
            out.append("comptime %s = %s" % (fn_constant(f["path"]), json.dumps(f["path"])))
            # (lane w630a: no FN_<PATH>_BY_KEY constant, genfix4 G4-1's one RESULT field per key, deleted with
            # read_h5ad's `elements` and mojo_api/functions.mojo function_call_by_key)
            out += function_forms_lines(f)
    for c in plans["constants"]:
        held = mojo_constant(c)
        if held is not None:
            renamed = (" " + names.renamed_doc(c["full"])) if constant_renamed(c) else ""
            out.append("#: %s%s" % (c["doc"].replace("\n", " "), renamed))
            out.append("comptime %s: %s = %s" % (constant_name(c), held[0], held[1]))
        else:
            # lane w620c: a table constant, a function of its name (Mojo's nearest native form of its value)
            out += [""] + mojo_table_constant_lines(c) + [""]
    # lane mojo-runner-fix: every output that is a state handle, as data a runner reads at run time (the conformance
    # runner's same-call-twice check: a NEW object each call, two equal calls answer two handles; the C runner compares
    # only expected outputs, the Rust one States by count)
    handles = ["%s %s" % (f["path"], o["name"]) for f in plans["functions"] if not f.get("c_pending")
               for o in f.get("outputs") or [] if "handle_family" in o]
    out.append("#: Every function output that is a state handle (the manifest's \"handle_family\"), one \"<path> "
               "<output>\" per line: a new object each call, so two equal calls answer two different handles.")
    out.append("comptime FN_STATE_HANDLE_OUTPUTS: StaticString = %s" % json.dumps("\n".join(handles)))
    # the arrays that also take one number (the schema's "or_number": an orbit's mu): a named number of that name goes to
    # the core among the arrays (mojo_api/functions.mojo `_NumbersMoved`). Asked once per `function_id`
    answers = []
    for f in plans["functions"]:
        named = [a["name"] for a in f["arrays"] if a.get("or_number")]
        if named and not f.get("c_pending"):
            answers += ["    if path == %s:" % json.dumps(f["path"]),
                        "        var names: List[String] = [%s]" % ", ".join(map(json.dumps, named)), "        return names^"]
    # (a manifest without such an array: the path is unread, and is written so, `no_unused_parameters`)
    out += ["", "", "def number_arrays(%s: String) -> List[String]:" % ("path" if answers else "_path"),
            '    """The arrays of the function at `path` that may be given as one named number."""']
    out += answers + ["    return List[String]()"]
    return "\n".join(out) + "\n"


# (Deleted, lane adapters-thin Layer 3: THE FUNCTION CONFORMANCE REPLAY's emitters, FUNCTION_CASES_OUT, MOJO_ARRAY,
# mojo_number, CASE_FILE_TOPS / CASE_DIR_TOPS, case_path_value, mojo_value, mojo_call_lines, left_print, case_lines and
# function_cases_text, which wrote src/mojo_api/function_conformance_generated.mojo; and split_cases_text, which wrote
# estimators_generated.mojo's run_split_conformance. The C program replays THE ONE CASE FILE,
# src/capi/tests/conformance.d.)


def mojo_string(text):
    """A Mojo string literal of `text` (UTF-8 kept as is; backslash, quote and control characters escaped)."""
    return plan.quoted(text)


#: what the forms test's typed constructions call, recorded as the structs are written (init_text)
FORMS = forms_expect.Written()

#: where the forms test's typed entries go (built by tools/ops/adapter_forms.sh as stub_forms.mojo is)
FORMS_OUT = "src/mojo_api/tests/stub_forms_typed.mojo"

#: the Mojo argument types a case's value is written for, and its literal by kind
_MOJO_PLAIN = {"Int": "int", "Float64": "float", "Bool": "bool", "String": "str"}


def _mojo_literal(kind, value):
    if kind == "int":
        return str(int(value))
    if kind == "float":
        return repr(float(value))
    if kind == "bool":
        return "True" if value else "False"
    return json.dumps(value)


def _mojo_named(kind, value):
    return {"int": "named_int(%s)", "float": "named_float(%s)", "bool": "named_bool(%s)",
            "str": "named_text(%s)"}[kind] % _mojo_literal(kind, value)


def forms_typed_mojo(plans):
    """THE TYPED ENTRIES OF THE FORMS TEST (src/mojo_api/tests/stub_forms_typed.mojo): one function per distinct
    signature shape called through its generated path constant (FN_<PATH>, the Mojo adapter's function entry: the
    generic function_call, no wrapper is generated) and one generated struct's constructor per shape of settings
    (each value of a plain Mojo type: Int, Float64, Bool, String or Optional of one), each over the stub library, its
    record (stub.last) checked. A function taking an estimator setting is not a Mojo case: function_call takes no
    model (its named values hold none)."""
    paths = {f["path"] for f in plans["functions"] if not f.get("c_pending")}
    # audit w682d: a function that writes an array it is given (the manifest's "inplace") is called through
    # function_call_in_place (its arrays borrowed `mut`); function_call refuses it
    writes = {f["path"] for f in plans["functions"] if any(a.get("inplace") for a in f.get("arrays") or [])}

    def ctor_ok(c):
        args = FORMS["estimators"].get(c["name"])
        if args is None:
            return False
        for n, kind, _v, _r in c["values"]:
            ty = args.get(n, "")
            inner = ty[len("Optional["):-1] if ty.startswith("Optional[") else ty
            # (a setting the struct takes as a `Value` (a wider schema type: "float|int", "int|str"): the expected
            # value is passed as one, Value.number / .integer / .boolean / .text; was refused here, so those classes
            # were never a Mojo case)
            if inner != "Value" and _MOJO_PLAIN.get(inner) != kind:
                return False
        return True

    def ctor_arg(name, n, kind, v):
        ty = FORMS["estimators"][name].get(n, "")
        inner = ty[len("Optional["):-1] if ty.startswith("Optional[") else ty
        if inner == "Value":
            return "Value.%s(%s)" % ({"int": "integer", "float": "number", "bool": "boolean", "str": "text"}[kind],
                                     _mojo_literal(kind, v))
        return _mojo_literal(kind, v)

    # (a function taking an estimator setting: forms_exclusions.json "mojo" value_kinds, with its reason; a case
    # this filter refuses is a gap gen_adapters.py names)
    cases = plan.forms_cases(paths, ctor_ok, LANG)
    consts = [fn_constant(c["path"]) for c in cases["functions"]]
    structs = [mojo_name(c["name"], "estimator") for c in cases["estimators"]]
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
           '"""The typed entries of the forms test of the Mojo adapter over the stub core library.', "",
           "ONE function per distinct signature shape of the schema (tools/ops/adapter_templates/plan.py forms_cases),",
           "called through its generated path constant, and ONE generated struct per shape of settings, each over the stub",
           "library (tools/ops/adapter_forms.sh builds it as stub_forms.mojo), which answers these functions by their real",
           "paths and computes nothing; its record of the call (stub.last) shows the name, the arrays in order with their",
           'ranks, shapes and sums, and each value\'s kind and value."""',
           "from std.sys import exit",
           "from mojo_api.functions import FunctionArray, FunctionOutputs, function_id, function_call",
           "from mojo_api.functions import function_call_in_place",
           "from mojo_api.member import named_float, named_int, named_text, named_bool, Value",
           "from mojo_api.values import SchemaValue"]
    if consts:
        out.append("from mojo_api.functions_generated import %s" % ", ".join(sorted(set(consts))))
    if structs:
        out.append("from mojo_api.estimators_generated import %s" % ", ".join(sorted(set(structs))))
    # (lane w664: the varargs check's imports go here, after the cases' own, once its classes are known)
    imports_at, varargs_structs, imports = len(out), set(), set()  # (imports: lane w885, the session's cases')
    out += ["", "",
            "def last_record() raises -> String:",
            # (audit w682d: function_call borrows its arrays read-only again, so the empty list is a temporary)
            "    var out = function_call(function_id(\"stub.last\"), List[String](), List[SchemaValue](), List[String](),",
            "                            List[FunctionArray]())",
            "    var texts = out.text(\"call\")",
            "    if len(texts) == 0:", "        return String(\"\")", "    return texts[0].copy()", "", "",
            "# (expected_calls.json array_data: array k is sent [1, 2, 3] + 10 k or [[1, 2], [3, 4]] + 10 k)",
            "def typed_array(rank: Int, offset: Float64) raises -> FunctionArray:",
            "    if rank == 2:",
            "        var m: List[Float64] = [1.0 + offset, 2.0 + offset, 3.0 + offset, 4.0 + offset]",
            "        return FunctionArray.f64(m^, 2, 2)",
            "    var v: List[Float64] = [1.0 + offset, 2.0 + offset, 3.0 + offset]", "    return FunctionArray.f64(v^, 3, 0)",
            "", "",
            "def check(record: String, heads: List[String], parts: List[String]) raises -> Bool:",
            "    # parts[k]: the parts of heads[k] joined by \"|\" (no part holds one); every line by its head (the arrays by",
            "    # name: their order is no meaning, expected_calls.json)",
            "    var lines = record.split(\"\\n\")",
            "    for k in range(len(heads)):", "        var at = -1",
            "        for j in range(len(lines)):", "            var candidate = String(lines[j])",
            "            if candidate == heads[k] or candidate.startswith(heads[k] + \" \"):", "                at = j",
            "                break", "        if at < 0:", "            print(\"  no line\", heads[k], \"in\", record)",
            "            return False", "        var found = String(lines[at])",
            "        if parts[k].byte_length() > 0:", "            for p in parts[k].split(\"|\"):",
            "                if not (String(p) in found):", "                    print(\"  \", found, \"lacks\", String(p))",
            "                    return False", "    return True", "", "",
            "def main() raises:", "    var failures = 0"]

    def expect_mojo(expect):
        heads = "[%s]" % ", ".join(json.dumps(h) for h, _p in expect)
        parts = "[%s]" % ", ".join(json.dumps("|".join(p)) for _h, p in expect)
        return heads, parts

    for k, c in enumerate(cases["functions"]):
        heads, parts = expect_mojo(c["expect"])
        out += ["    # %s" % c["path"],
                "    var keys%d: List[String] = [%s]" % (k, ", ".join(json.dumps(n) for n, _k, _v, _r in c["values"])),
                "    var values%d = List[SchemaValue]()" % k]
        out += ["    values%d.append(%s)" % (k, _mojo_named(kind, v)) for _n, kind, v, _r in c["values"]]
        out += ["    var akeys%d: List[String] = [%s]" % (k, ", ".join(json.dumps(n) for n, _f, _r in c["arrays"])),
                "    var arrays%d = List[FunctionArray]()" % k]
        out += ["    arrays%d.append(typed_array(%d, %d.0))" % (k, rank, c["offsets"][n]) for n, _f, rank in c["arrays"]]
        out += ["    var heads%d: List[String] = %s" % (k, heads), "    var parts%d: List[String] = %s" % (k, parts),
                "    try:",
                "        _ = %s(function_id(%s), keys%d, values%d, akeys%d, arrays%d)" % (
                    "function_call_in_place" if c["path"] in writes else "function_call", fn_constant(c["path"]), k,
                    k, k, k),
                "        if check(last_record(), heads%d, parts%d):" % (k, k),
                "            print(\"PASS\", %s)" % json.dumps(c["path"]), "        else:", "            failures += 1",
                "            print(\"FAIL\", %s)" % json.dumps(c["path"]),
                "    except e:", "        failures += 1",
                "        print(\"FAIL\", %s, String(e))" % json.dumps(c["path"])]
    in_session = [c for c in cases["functions"] if c["session"]]
    if in_session:
        # lane w885: the same functions called in a session, by their path constants, a tensor (id 1) for each array.
        # (lane w897: the call answers words ("leading", "state") beside its RESULT and takes the call's arrays)
        out += ["    var session_ = Session()", "    var words_ = List[Int64]()"]
        imports.update({"Session"} - set(structs))
    leaf = {"int": "integer", "float": "real", "bool": "boolean", "str": "text_value"}
    for k, c in enumerate(in_session):
        heads, parts = expect_mojo(c["session"])
        name = json.dumps(c["path"] + " in a session")
        out += ["    # %s in a session" % c["path"], "    var sargs%d = TreeValue()" % k,
                "    sargs%d.dict(%d)" % (k, len(c["arrays"]) + len(c["values"]))]
        for n, _f, _r in c["arrays"]:
            out += ["    sargs%d.text_value(%s)" % (k, json.dumps(n)), "    sargs%d.tensor(1)" % k]
        for n, kind, v, _r in c["values"]:
            out += ["    sargs%d.text_value(%s)" % (k, json.dumps(n)),
                    "    sargs%d.%s(%s)" % (k, leaf[kind], _mojo_literal(kind, v))]
        out += ["    var sheads%d: List[String] = %s" % (k, heads), "    var sparts%d: List[String] = %s" % (k, parts),
                "    try:", "        _ = session_.function(words_, List[MemberMatrix](), function=String(%s), "
                "arguments=Value(sargs%d.value()))" % (fn_constant(c["path"]), k),
                "        if check(last_record(), sheads%d, sparts%d):" % (k, k), "            print(\"PASS\", %s)" % name,
                "        else:", "            failures += 1", "            print(\"FAIL\", %s)" % name,
                "    except e:", "        failures += 1", "        print(\"FAIL\", %s, String(e))" % name]
    scripted = session_script_mojo(cases["session_calls"], expect_mojo, leaf) if in_session else []
    out += scripted
    for k, c in enumerate(cases["estimators"]):
        heads, parts = expect_mojo(c["expect"])
        args = ", ".join("%s=%s" % (n, ctor_arg(c["name"], n, kind, v)) for n, kind, v, _r in c["values"])
        out += ["    # %s" % c["name"],
                "    var eheads%d: List[String] = %s" % (k, heads), "    var eparts%d: List[String] = %s" % (k, parts),
                "    try:", "        var made%d = %s(%s)" % (k, mojo_name(c["name"], "estimator"), args),
                "        if check(last_record(), eheads%d, eparts%d):" % (k, k),
                "            print(\"PASS\", %s)" % json.dumps(c["name"]), "        else:", "            failures += 1",
                "            print(\"FAIL\", %s)" % json.dumps(c["name"]),
                "        _ = made%d^" % k,
                "    except e:", "        failures += 1",
                "        print(\"FAIL\", %s, String(e))" % json.dumps(c["name"])]
    state = mojo_name(plan.FORMS_STATE_CLASS, "estimator")
    for k, e in enumerate([x for x in mojo_offered(plans)[0] if not x["constructs"] and mojo_varargs(x) is not None]):
        # lane w664 (the manifest's class-level "varargs", `init_text`): the variadic words make the SAME C call as the
        # list form's Value.estimators (one estimator list of the same two handles): the two records are equal
        s = mojo_name(e["name"], "estimator")
        varargs_structs.update({s, state})
        out += ["    # %s varargs" % e["name"], "    try:",
                "        var a_v%d = %s()" % (k, state), "        var b_v%d = %s()" % (k, state),
                "        var items_v%d = EstimatorList()" % k,
                "        items_v%d.add(a_v%d.core_words())" % (k, k), "        items_v%d.add(b_v%d.core_words())" % (k, k),
                "        var listed_v%d = %s(Value.estimators(items_v%d))" % (k, s, k),
                "        var first_v%d = last_record()" % k,
                "        var varied_v%d = %s(a_v%d.core_words(), b_v%d.core_words())" % (k, s, k, k),
                "        var second_v%d = last_record()" % k,
                "        if \"kind=ESTIMATOR_LIST\" in first_v%d and second_v%d == first_v%d:" % (k, k, k),
                "            print(\"PASS\", %s)" % json.dumps(e["name"] + " varargs"), "        else:",
                "            failures += 1", "            print(\"FAIL\", %s, first_v%d, second_v%d)" % (
                    json.dumps(e["name"] + " varargs"), k, k),
                "        _ = listed_v%d^" % k, "        _ = varied_v%d^" % k,
                "        _ = a_v%d^" % k, "        _ = b_v%d^" % k,
                "    except e:", "        failures += 1",
                "        print(\"FAIL\", %s, String(e))" % json.dumps(e["name"] + " varargs")]
    if varargs_structs:
        # (the varargs check's structs and EstimatorList, imported beside the cases' ones: `imports_at`)
        out[imports_at:imports_at] = ["from mojo_api.member import EstimatorList",
                                      "from mojo_api.estimators_generated import %s" % ", ".join(
                                          sorted(varargs_structs - set(structs)))] if varargs_structs - set(structs) \
            else ["from mojo_api.member import EstimatorList"]
    if in_session:  # (lane w885: the session's cases' imports, a struct no line above names)
        named = sorted(imports - varargs_structs)
        out[imports_at:imports_at] = ["from mojo_api.member import TreeValue",
                                      "from mojo_api.values import MEMBER_F64, MemberMatrix"] + (
            ["from mojo_api.session_estimator import SessionEstimator"] if scripted else []) + (
            ["from mojo_api.estimators_generated import %s" % ", ".join(named)] if named else [])
    out += ["    print(\"mojo stub forms (typed entries):\", failures, \"failure(s)\")", "    if failures > 0:",
            "        exit(1)", ""]
    return "\n".join(out)


def session_script_mojo(script, expect_mojo, leaf):
    """lane w897: the session's script (expected_calls.json "session_calls") as this language writes it, its lines in the
    typed test's main() after `session_`."""
    if script is None:
        return []
    ids, cls = script["ids"], json.dumps(script["class"])
    made, wanted = [], []

    def verdict(name, held):
        return ["        if %s:" % held, "            print(\"PASS\", %s)" % json.dumps(name), "        else:",
                "            failures += 1", "            print(\"FAIL\", %s)" % json.dumps(name)]

    def record(expect):
        heads, parts = expect_mojo(expect)
        k = len(wanted) // 2
        wanted.extend(["    var qheads%d: List[String] = %s" % (k, heads), "    var qparts%d: List[String] = %s" % (k, parts)])
        return "check(last_record(), qheads%d, qparts%d)" % (k, k)

    tree = ["    var settings_ = TreeValue()", "    settings_.dict(%d)" % len(script["values"])]
    for v in script["values"]:
        tree += ["    settings_.text_value(%s)" % json.dumps(v["name"]),
                 "    settings_.%s(%s)" % (leaf[v["kind"]], _mojo_literal(v["kind"], v["value"]))]
    tree += ["    var given_: List[Int] = [%d]" % script["x"]]
    made += ["        var est_ = SessionEstimator(session_, %s, Value(settings_.value()))" % cls]
    absent = "".join(" and not (\"t%s,\" in last_record())" % n for n in script["absent"])
    made += verdict("an estimator made in a session",
                    "est_.state == %d and %s%s" % (ids["made"], record(script["made"]), absent))
    made += ["        _ = est_.call(session_, \"fit\", given_)"]
    made += verdict("fit in a session", "est_.state == %d and %s" % (ids["fitted"], record(script["fit"])))
    for member, call in (("transform", "est_.call(session_, \"transform\", given_)"),
                         ("fit_transform", "est_.call(session_, \"fit_transform\", given_)"),
                         ("attribute", "est_.attribute(session_, %s)" % json.dumps(script["attribute"]))):
        made += ["        var %s_ = %s" % (member, call)]
        made += verdict("%s in a session" % member, "%s_.ints(\"outputs\")[0] == %d and %s" % (
            member, ids[member], record(script["read" if member == "attribute" else member])))
    made += ["        var said_ = String(\"\")", "        try:",
             "            _ = est_.call(session_, %s, given_)" % json.dumps(script["refused"]["member"]),
             "        except e:", "            said_ = String(e)"]
    made += verdict("a member the class has not, in a session", "%s in said_" % json.dumps(script["refused"]["words"]))
    made += ["        # PLANTED: a call that lost its keywords does not pass the check of the first line",
             "        _ = SessionEstimator(session_, %s)" % cls]
    made += verdict("PLANTED: a lost keyword is caught", "not check(last_record(), qheads0, qparts0)")
    one, several = script["array"], script["several"]
    if one is not None:
        n = len(one["data"])
        made += ["        var numbers_: List[Float64] = [%s]" % ", ".join(repr(float(v)) for v in one["data"]),
                 "        var block_ = List[MemberMatrix]()",
                 "        block_.append(MemberMatrix(Int(numbers_.unsafe_ptr()), %d, 0, MEMBER_F64))" % n,
                 "        var named_ = TreeValue()", "        named_.dict(1)",
                 "        named_.text_value(%s)" % json.dumps(one["name"]), "        named_.array(0)",
                 "        _ = session_.function(words_, block_, function=String(%s), arguments=Value(named_.value()))"
                 % json.dumps(one["path"]), "        _ = len(numbers_)"]
        made += verdict("an array of the caller's in a session", record(one["expect"]))
    if several is not None:
        names = several["leading"] + several["more"]
        made += ["        var pair_ = TreeValue()", "        pair_.list(2)", "        pair_.tensor(%d)" % script["x"],
                 "        pair_.integer(0)",
                 "        var several_ = session_.function(words_, List[MemberMatrix](), function=String(%s), "
                 "positional=Value(pair_.value()))" % json.dumps(several["path"]),
                 "        var several_names_ = several_.texts(\"names\")",
                 "        var several_ids_ = several_.ints(\"outputs\")"]
        made += verdict("several outputs in a session", " and ".join(
            ["len(several_ids_) == %d" % len(names), "Int(words_[2]) == %d" % len(several["leading"])]
            + ["several_names_[%d] == %s and several_ids_[%d] == %d" % (k, json.dumps(n), k, ids[n])
               for k, n in enumerate(names)]))
    return (["    # an estimator, an array and several outputs in a session"] + tree + wanted + ["    try:"] + made
            + ["    except e:", "        failures += 1", "        print(\"FAIL\", \"an estimator in a session\", String(e))"])


def named_constructor_text(ce, method):
    """A named constructor `ce` ("<Class>.<method>", C56) as the static method of its class's struct: made by the entry's
    name from named values. (`render` writes it in the struct; `describe_view` reads its declaration.)"""
    cls = ce["constructs"][0]
    cname, sname = mojo_name(method, "method"), mojo_name(cls, "estimator")
    return core_name_docs([
        "", "    @staticmethod",
        "    def %s(var keys: List[String], var values: List[SchemaValue]) raises -> %s:" % (cname, sname),
        '        """Python\'s %s.%s(...): made by that constructor\'s name from named values (its params %s; '
        'the core checks them)."""' % (cls, method, ", ".join(p["name"] for p in ce["params"]) or "none"),
        "        return %s(wrapped=Member(String(%s), keys^, values^))" % (sname, json.dumps(ce["name"]))],
        method, cname)


# ---- the catalog's view of an operation (adapter_templates/views.py) -----------------------------------------------

#: what holds for every Mojo operation (views.WORDS): data for the catalog and the language's page
VIEW = {
    "import": "from mojo_api.functions import FunctionArray, function_call, function_call_in_place, function_id\n"
              "from mojo_api.values import SchemaValue",
    "arrays": {
        "dense": "a model's: a List[Float32], row after row, then its rows and cols, or a MemberMatrix view; a function's: "
                 "FunctionArray.f32(values^, rows, cols), or .f64, .i32, .i64",
        "sparse": "a model's: a SparseInput's matrix(); a function's: FunctionArray.csr(...)",
        "table": "a model's: a Table's matrix()", "text": "a List[String]; a function's: FunctionArray.text(values)",
        "absent": "the argument, or its key, left out"},
    "settings": "a model's and a method's as a keyword argument under the parameter's own name, KMeans(n_clusters=3); a "
                "function's by name: keys: List[String] holds the names, values: List[SchemaValue] their values, array_keys "
                "and arrays its arrays; one left out takes the default",
    "answers": "a method's array is a List and its number a number; a function answers FunctionOutputs, read by name with "
               "get(\"name\")",
    "errors": "a raised Error whose text is the library's, beginning with its class (ValueError, TypeError, ...); "
              "error_details() of mojo_api.capi_pack, read in the except of the refused call, holds the stable code as "
              "\"error\" (INVALID_ARGUMENT, NOT_FITTED, ...) and the argument it is about as \"argument\"; "
              "notice_details() says the same of a warning's words",
    "lifetime": "the struct owns the model and frees its native memory when it is destroyed; input lists are borrowed for "
                "the call only",
    "function_lifetime": "the arrays are borrowed for the call; the answer owns its memory",
    "comment": "# %s", "make": "%s", "run": "%s", "keep": "var answer = %s",
}


def view_entries(plans):
    """The catalog entries this package offers (views.entries), by the offer `render` uses."""
    estimators, left = mojo_offered(plans)
    structs = {e["name"] for e in estimators if not e["constructs"]}
    offered = {e["name"]: e for e in estimators if not e["constructs"] or e["constructs"][0] in structs}
    functions = [f for f in plans["functions"] if not f.get("c_pending")]
    out = views.entries(plans, offered, {f["path"]: f for f in functions}, left, plan.method_bodies(functions),
                        views.object_rows(functions))
    text = objects_text(plans)
    return [dict(entry, text=text) if entry["kind"] == "object" else entry for entry in out]


def describe_view(entry):
    """The view of one catalog entry (views.VIEW_FIELDS), its declarations read from the text the writers above give. A
    function has no wrapper of its own in Mojo: it is called by its path (functions_generated.mojo has it as a constant)."""
    p, where = entry["plan"], "mojo_template: %s" % entry["path"]
    this = ("self", "out self", "mut self")

    def signature(found, name):
        return "def %s(%s) %s" % (name, found["arguments"], found["after"].rstrip(":").strip())

    def answered(found):
        return found["after"].rstrip(":").strip().partition("-> ")[2] or "nothing"

    if entry["kind"] == "object":
        name = mojo_name(p["name"], "object")
        text = views.block(entry["text"], "struct %s(" % name, "\nstruct ")
        made = views.head(where, text, r"^    def __init__\(")
        methods = []
        for m in entry["class"]["kind"]["methods"]:
            method = m["name"] if m["name"] == "__call__" else mojo_name(m["name"], "method")
            found = views.head("%s.%s" % (where, m["name"]), text, r"^    def %s\(" % re.escape(method))
            methods.append((m["name"], "model%s(%s)" % ("" if method == "__call__" else "." + method, views.required_call(
                found["arguments"], "colon", "%s=%s", skip=this)), signature(found, method), answered(found)))
        return views.object_view(entry, "from mojo_api.objects_generated import %s" % name, "var model = %s(%s)" % (
            name, views.required_call(made["arguments"], "colon", "%s=%s", skip=this)), signature(made, name), methods)
    if entry["kind"] == "function":
        named = "function_id(%s)" % json.dumps(p["path"])
        call = "function_call_in_place" if any(a.get("inplace") and not a["optional"] for a in p["arrays"]) else (
            "function_call")
        return views.view(
            entry, VIEW["import"], calls={"call": "%s(%s, keys, values, array_keys, arrays)" % (call, named)},
            signatures={"call": "%s; array_keys, of: %s; keys, of: %s" % (
                named, ", ".join(a["name"] for a in p["public_arrays"]) or "none",
                ", ".join(q["name"] for q in p["public_params"]) or "none")},
            returns={"call": "FunctionOutputs: " + views.function_answer_words(p)})
    imports = "from mojo_api.estimators_generated import %s"
    if p["constructs"]:
        cls, method = p["constructs"]
        name = mojo_name(method, "method")
        found = views.head(where, named_constructor_text(p, method), r"^    def %s\(" % re.escape(name))
        sname = mojo_name(cls, "estimator")
        return views.view(entry, imports % sname + "\nfrom mojo_api.values import SchemaValue",
                          "var model = %s.%s(%s)" % (sname, name, views.required_call(found["arguments"], "colon")),
                          signatures={"construct": "%s; keys, of: %s" % (signature(found, name), ", ".join(
                              q["name"] for q in p["params"]) or "none")})
    sname = mojo_name(p["name"], "estimator")
    made = views.head(where, init_text(p), r"^    def __init__\(")
    attrs = {a["name"]: a for a in p["attributes"]}
    fit_params = next((m.get("params", []) for m in p["methods"] if m["name"] == "fit"), [])
    written = {}
    for m in p["offered_methods"]:
        named = dict(m, name=method_ident(m), estimator_name=p["name"])
        written[m["name"]] = method_text(result_fit_plan(named, attrs, {})[0], fit_params, tables=bool(p.get("text_x")))
    written.update((m["name"], named_method_text(m)) for m in p.get("named_methods", []))
    written.update((m["name"], iterated_method_text(m, window, total, chunk))
                   for m, window, total, chunk in p.get("iterated_methods", []))
    written.update((m["name"], admit_method_text(m)) for m in p.get("admit_methods", []))
    calls, signatures, returns = {}, {"construct": signature(made, sname)}, {}
    for shown, m in views.shown_methods(p, [m for m in p["methods"] if m["name"] in written]):
        name = method_ident(m)
        found = views.heads(written[m["name"]], r"^    def %s\(" % re.escape(name))
        if not found:
            raise views.NoDeclaration("%s.%s: the template wrote no def %s" % (where, shown, name))
        calls[shown] = "model.%s(%s)" % (name, views.required_call(found[0]["arguments"], "colon", "%s=%s", skip=this))
        signatures[shown] = "; ".join(signature(h, name) for h in found)
        returns[shown] = answered(found[0])
    renamed = {q["name"]: mojo_name(q["name"], "param") for q in p["params"] if mojo_name(q["name"], "param") != q["name"]}
    return views.view(entry, imports % sname, "var model = %s(%s)" % (
        sname, views.required_call(made["arguments"], "colon", "%s=%s", skip=this)), calls, signatures, returns, renamed)


def render(manifest, conformance, function_conformance=None):
    # `function_conformance` (lane P3-W1B): the X records of capi/tests/conformance.d, handed over by
    # gen_adapters.py (read by the plans only; its cases are replayed from the one case file by the C program)
    plan.manifest_facts_check(manifest)  # a manifest without the core's facts is refused in words (plan.MANIFEST_FACTS)
    # the manifest is read once (plan.build_plans); everything below renders plans
    plans = plan.build_plans(manifest, conformance, function_conformance)
    FORMS.start()
    conformance, function_conformance = plans["conformance"], plans["function_conformance"]
    estimators, left = mojo_offered(plans)
    # lane wire-gen (C56): "<Class>.<method>" is a static constructor of <Class> (made by the ENTRY's name)
    constructors = {}
    for e in [x for x in estimators if x["constructs"]]:
        cls, method = e["constructs"]
        constructors.setdefault(cls, []).append((e, method))
    estimators = [x for x in estimators if not x["constructs"]]
    for cls, items in constructors.items():
        if cls not in {x["name"] for x in estimators}:
            left += [(e["name"], None, "its class %s has no Mojo struct here" % cls) for e, _ in items]
    left += construct_left(estimators, conformance)
    ops = op_names(estimators)
    # the structs first (ABI 11: a record a struct cannot hold is LEFT into the header written after them)
    out, records = [], {}
    for e in estimators:
        attrs = {a["name"]: a for a in e["attributes"]}
        # (lane adapter-names: the struct's Mojo name, mojo_name of kind estimator; strings keep the class name)
        sname = mojo_name(e["name"], "estimator")
        struct_names_check(e, constructors.get(e["name"], []))
        struct_doc = e["doc"].rstrip(".") + ("" if sname == e["name"] else ". " + names.renamed_doc(e["name"]))
        # (the compact form, COMPACT_TRAITS: the struct adopts the trait that writes its common methods once and
        # answers its required methods)
        model_file = e["model_file"] is not False
        out += ["", "", "struct %s(%s, Movable):" % (sname, "MojolearnModelFile" if model_file else "MojolearnModel"),
                '    """%s"""' % struct_doc,
                "", "    var member: Member", ""]
        out += init_text(e)
        out += ["", "    def core_words(self) -> MemberWords:", "        return self.member.words()"]
        if model_file:
            out += ["", "    @staticmethod", "    def class_name() -> String:",
                    "        return String(%s)" % json.dumps(e["name"])]
        if lends_f32(e):
            # (the trait's clone over: the lent buffers' pins are the Member's, not in its words; the LENT rule)
            out += ["", "    def clone(self) raises -> Self:",
                    '        """scikit-learn\'s clone: a new unfitted %s of the same parameters, sharing the lent '
                    'buffers."""' % e["name"],
                    "        return Self(wrapped=self.member.clone())"]
        if model_file and any(emitted in STRUCT_OVERLOADS for emitted, _, _ in own_members(
                e, constructors.get(e["name"], []))):
            # (the trait's load over, beside the core member of that name: STRUCT_OVERLOADS)
            out += ["", "    @staticmethod", "    def load(bytes: List[UInt8]) raises -> Self:",
                    '        """A fitted %s from a model file\'s bytes (`save_bytes`, or the Python package\'s '
                    'save_bytes); a file of another class is refused in the core\'s words."""' % e["name"],
                    "        return Self(wrapped=Member.load_as(bytes, Self.class_name()))"]
        for ce, method in constructors.get(e["name"], []):
            out += named_constructor_text(ce, method)
        cw = e.get("construct_with_method")
        if cw is not None:
            # lane wire-gen2 (nn3 construct_with): Python's constructor takes a dict of arrays (CausalLM(plan, weights),
            # a block's state dict) that the core receives through this method's array block
            named = bool(cw.get("arrays_named"))
            # (audit matlab-mojo, the unused-parameter rule: a block in its declared order reads no names, so the
            # argument is written unnamed, `_array_keys`, the same position for every caller)
            out += ["", "    @staticmethod",
                    "    def with_arrays(var keys: List[String], var values: List[SchemaValue], %s: List[String], "
                    "arrays: List[MemberMatrix]) raises -> %s:" % ("array_keys" if named else "_array_keys", sname),
                    '        """Python\'s %s(...) with its arrays: made by name from the named values and the arrays '
                    'handed to %s (%s) in ONE call (the core delivers them: mojolearn_estimator_new_with_block)."""' % (
                        e["name"], cw["name"], "by the caller's names" if named
                        else "in its declared order; array_keys unread"),
                    # lane mojo-over-c: the core's construction steps deliver the block (was: the admit call of the
                    # method this template named, after the construction)
                    "        return %s(wrapped=Member.with_block(String(%s), keys^, values^, arrays, %s, False, "
                    "MemberMatrix()))" % (sname, json.dumps(e["name"]), "array_keys" if named else "List[String]()")]
        fit_params = next((m.get("params", []) for m in e["methods"] if m["name"] == "fit"), [])
        for m in e["offered_methods"]:
            # ABI 11: the method's PUBLIC name (offer.public_name: MCMC's fit is Python's run), a protocol's own
            # (mojo_field: a public name that is a Mojo word, `read`, `match`, ..., takes "_value"; lane adapter-fix)
            # (lane adapter-split-key: the estimator's name for a split method's refusal text, plan.split_refusal)
            # (lane adapter-names: method_ident, mojo_name of kind method; a renamed method's docs give its core name)
            mname = method_ident(m)
            # lane mojo-fit-result (core-forms B2; Andrew, 2026-12-11): a fit whose schema states a result object
            # returns it, typed, from its own RESULT (was: a separate `<snake class>()` reader of the fitted state
            # after the fit, k attribute reads; that reader is gone with this)
            m_text, why = result_fit_plan(dict(m, name=mname, estimator_name=e["name"]), attrs, records)
            if why:
                left.append((e["name"], m["name"], why))
            out.append("")
            out += core_name_docs(method_text(m_text, fit_params, tables=bool(e.get("text_x"))), m["public"],
                                  mojo_name(m["public"], "method"))
        for m in e.get("named_methods", []):
            out.append("")
            out += core_name_docs(named_method_text(m), m["public"], mojo_name(m["public"], "method"))
        out += sequence_text(e)
        for m, window, total, chunk in e.get("iterated_methods", []):
            # thin-g3 (manifest "iterated"): the lazy form, a Windows walk over the window method
            out.append("")
            out += core_name_docs(iterated_method_text(m, window, total, chunk), m["public"],
                                  mojo_name(m["public"], "method"))
        for m in e.get("admit_methods", []):
            out.append("")
            out += core_name_docs(admit_method_text(m), m["public"], mojo_name(m["public"], "method"))
        for m in e["offered_methods"]:
            if m["sparse_output"] in ("same", "csr") and m["call_form"] != "admit":
                # lane adapt2 (C60 "output" "same" / "csr", contract A3.6): a SparseInput X answered in CSR form (its
                # RESULT fields data / indices / indptr / shape; indices absent: X's own structure)
                name = method_ident(m)
                if m["op"] == "FIT" and m.get("fit_output") is not None:
                    # lane w481: a fit method's sparse answer is ONE fit with its fit output in the flags' query
                    # field, no dst and a RESULT (Member.fit_result: the core's sparse RESULT fit); was call_result of
                    # op FIT with no query, a plain fit that answered nothing
                    call = ("self.member.fit_result(x.matrix(), MemberMatrix(), MemberMatrix(), MEMBER_OP_%s, "
                            "List[String](), List[SchemaValue]())" % m["fit_output"])
                else:
                    call = ("self.member.call_result(%s, %d, x.matrix(), MemberMatrix(), MemberMatrix(), "
                            "List[String](), List[SchemaValue]())" % (
                                op_word(m), m["query"] if m.get("query") is not None else -1))
                out += ["", "    def %s_sparse(mut self, x: SparseInput) raises -> CSRAnswer:" % name,
                        '        """`%s` of a sparse X: the answer in CSR form (CSRAnswer: data, and indices / indptr / '
                        'shape where the core gives them; none: X\'s own structure)."""' % name,
                        "        return CSRAnswer(%s)" % call]
                if (m["op"] == "FIT" and m.get("fit_output") is not None
                        and any(i["name"] == "y" for i in m["inputs"])):
                    # audit w481a: the fit's y, as the dense fit_transform's labels form takes it (HighlyVariableGenes'
                    # batch labels; the core routes it as given); the form above drops it
                    out += ["", "    def %s_sparse(mut self, x: SparseInput, y: List[Float64]) raises -> CSRAnswer:"
                            % name,
                            '        """`%s` of a sparse X and its y (numeric labels, one a row): the answer in CSR '
                            'form."""' % name,
                            "        return CSRAnswer(self.member.fit_result(x.matrix(), labels_matrix(y, "
                            "Int(x.words[1]), \"y\"), MemberMatrix(), MEMBER_OP_%s, List[String](), "
                            "List[SchemaValue]()))" % m["fit_output"]]
            if m["csr_answer"] and m["call_form"] != "admit":
                out += csr_answer_text(m)
        for a in e["offered_attributes"]:
            if a["compose_given"]:
                # ABI 11 (seqss SN6): Python's composed object (monitor_) as a struct of its reads
                c = a["compose"]
                cls = mojo_name(c["class"] or a["name"], "type")
                fields = ([(k, ("attr", v)) for k, v in c["fields"]] +
                          [(k, ("param", v)) for k, v in c["params"]])
                # lane adopt-rust-mojo (B1): the fitted fields from ONE Member.present of the composed object, each by
                # its Python name (was one attribute_as_f64 per field); a parameter still its typed get_param
                via = "answer" if c["fields"] else None
                try:
                    read = record_fields(fields, attrs, via)
                    record_struct_text(records, cls, read)
                except ValueError as why:
                    left.append((e["name"], a["name"], "Python's %s object: %s" % (cls, why)))
                    continue
                out.append("")
                aname = mojo_name(a["name"], "attribute")
                pre = (["        var answer = self.member.present(String(%s))" % json.dumps(a["name"])]
                       if via else [])
                out += core_name_docs(record_reader_text(aname, cls, read,
                                                         "%s: Python's %s object, its fields from one read." % (
                                                             (a.get("doc") or a["name"]).rstrip("."), cls), pre),
                                      a["name"], aname)
                continue
            out.append("")
            out += attribute_lines(a)
        # ABI 11 (decision (m)): a model file of THIS class (its class checked by the core's record), the clone as this
        # struct; save and load only where the model file serves the class (manifest "model_file", true when absent)
        # (the compact form: load / save / clone / the digests / the words come from the adopted trait, written once;
        # the class of a model file is checked by the core, `Member.load_as`: lane thin6-g3, decided item 1)
        if not model_file:
            left.append((e["name"], None, "save / load: the model file does not serve this class"))
        if any(i["name"] == "y" and i.get("labels") for m in e["offered_methods"] for i in m["inputs"]):
            # TEXT labels (lane A2-R): the classes_ of a fit on text labels, in the core's order (Python's sort of str:
            # by code point). adapters3 (rows 5, 7): read from the core's classes_ when asked (its TEXT bytes split at
            # the NULs), no copy kept in the Member
            out += ["", "    def classes_text(self) raises -> List[String]:",
                    '        """classes_ of a fit on TEXT labels: the labels sorted by code point, as Python sorts str."""',
                    '        return text_values(self.member.attribute("classes_"))']
        # ABI 7 (lane CAPI-DEVICES): the identity digest (the trait's, ABI 10 the training digest, what the state runs on
        # through the core's ONE word tables core/member_used.mojo, the model file's bytes: COMPACT_TRAITS), and the
        # columns and modes the family has kernels for (lane matlab-mojo, the names rule as Rust / Go: runtime_numeric_mode
        # / runtime_vendor were numeric_mode_used / vendor_used, CausalLM's and the retired layer-placed causal LM class's own core methods)
        # (lane matlab-mojo, the names rule as Rust: was devices / modes, the name of the retired distributed IVF holder's and
        # the retired multi-device byte LM trainer class's own `devices` attribute, whose accessor then met this static method)
        out += ["", "    @staticmethod", "    def kernel_devices() -> List[String]:",
                '        """The devices this estimator\'s family has kernels for (the manifest\'s); a program runs on the '
                'column of the core library it links: the CPU library, or one GPU target\'s."""',
                "        var names: List[String] = [%s]" % ", ".join(json.dumps(d) for d in e["devices"]),
                "        return names^",
                "", "    @staticmethod", "    def kernel_modes() -> List[String]:",
                '        """The numeric modes its family has kernels for (the manifest\'s); a program runs the mode of '
                'the core library it links."""',
                "        var names: List[String] = [%s]" % ", ".join(json.dumps(m) for m in e["modes"]),
                "        return names^"]
    head = ["# SPDX-License-Identifier: Apache-2.0",
            "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
            '"""THE MOJO ADAPTER\'S ESTIMATORS, GENERATED (lane ADAPTER-GEN): one struct per schema',
            "estimator over the runtime's `Member` (mojo_api/member.mojo), made BY NAME from the core schema (its",
            "defaults, checks, refusal texts and stages, as the C API), with the Python class's parameter names, order and",
            "defaults; one method per schema method; one typed accessor per fitted attribute (read by name). Data:",
            "row-major `List[Float32]` with its (rows, cols); class codes `List[Int32]` (0 .. classes-1) with their class",
            "count. Positions (row, column, node) are 0-based, as Python's. Regenerate with",
            "python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py --lang mojo.",
            "",
            "One public call is one member operation (serial by nature; the member's RUN is parallel inside).",
            ""]
    head += [line.replace('"""', "'''") for line in plan.header_lines(left, "")]
    head += ['"""',
             "from std.collections import Optional",
             # lane mojo-link-c: the header's words (mojo_api/capi_extern.mojo) and the adapter's own values and word
             # tables (mojo_api/values.mojo); nothing of the core is imported (the program links the built library)
             "from mojo_api.capi_extern import (",
             "    MEMBER_F32, MEMBER_F64, MEMBER_I32, SCHEMA_OP_NAMES, MEMBER_CLASSES_LABELS, MEMBER_CLASSES_GIVEN,",
             "    MEMBER_I64,",  # lane w646: an int64 rows output (Member.call_sized)
             "    %s," % ", ".join("MEMBER_OP_" + op for op in ops),
             ")",
             "from mojo_api.values import MemberMatrix, SchemaValue, member_used_mode_name, member_used_vendor_name, "
             "lent_view_f32",
             "from mojo_api.member import (",
             "    Member, MemberWords, Seed, Value, f32_matrix, i32_matrix, labels_matrix, weights_matrix, out_matrix, apply_float32,",
             "    text_values,",
             # lane mojo-fit-result: a result fit's TEXT labels form packs them once (result_fit_lines)
             "    text_labels, text_matrix,",
             "    apply_int32, apply_float64, query_float32, query_float64, query_int32,",
             # lane w620c: a rank-3 X's view (the methods of a rank-3 X: steps_variant)
             "    f32_steps,",
             # lane thin3-g3: THE LIST FORM IN PLACE (a <method>_outputs companion)
             "    list_float32, list_float64,",
             "    named_bool, named_int, named_float, named_text, named_opt_int, named_opt_float, named_opt_text, put,",
             "    named_numbers, named_array, named_dict, named_integers, named_texts, NamedOutputs,",
             "    named_tensors, named_bytes,",
             # (2026-12-17) a list of id lists (a list param whose items are "integer_lists": decode_batch's batch)
             "    named_integer_lists,",
             # lane adapt2: None at a construction, a list of tuples' texts, a sparse X and its CSR answer
             "    named_none, named_tuple_texts, SparseInput, CSRAnswer, csr_answer,",
             # lane w646 (method parity): a RESULT attribute's one read, its fields and the fitted states it holds
             "    AttributeAnswer, StoredAttribute,",
             # lane forms-b: the NN blocks' lent float32 state (pinned by the Member)
             "    lend_f32,",
             # lane forms-c: THE TABLE X (the table overloads of a text_x estimator's x_table methods)
             "    Table,",
             # thin-g3: a method answered a window at a time (manifest "iterated": LeavePOut.split)
             "    Windows, count_value,",
             ")",
             # lane w682c: an array the core WRITES in place (role "inout": an optimizer's params and grads) is a
             # WritableMatrix, made only from a `mut` borrow (`admit_method_text`, `init_text`'s held arrays)
             "from mojo_api.values import WritableMatrix",
             "from mojo_api.member import writable_views"]
    if any(mojo_varargs(x) is not None for x in estimators):
        # lane w664: a varargs constructor gathers its items into one EstimatorList (`init_text`'s varargs form);
        # imported only where one is written (every other generated file unchanged)
        head.append("from mojo_api.member import EstimatorList")
    if any(sequence_method(x) is not None for x in estimators):
        # lane w664a: a "sequence_of" class's __getitem__ answers a NestedItem (`sequence_text`); imported only where
        # one is written
        head.append("from mojo_api.member import NestedItem")
    head += ["from std.memory import ArcPointer",
             "",
             "#: The schema these structs were generated from (mojolearn_core_schema_hash of the core built with them).",
             "comptime MOJO_API_SCHEMA_HASH = %d" % plans["words"]["schema_hash"]]
    head += COMPACT_TRAITS  # (written once; each struct adopts one)
    if plans["words"]["package_version"]:
        head += ["", "#: The Mojolearn version these structs were generated with (the manifest's package_version).",
                 "comptime MOJO_API_PACKAGE_VERSION = %s" % json.dumps(plans["words"]["package_version"])]
    for cls in records:
        head += records[cls][1]
    # (lane adapters-thin Layer 3: no run_split_conformance and no function_conformance_generated.mojo: the cases are
    # replayed by the C program from src/capi/tests/conformance.d)
    files = {OUT: "\n".join(head + out) + "\n", FUNCTIONS_OUT: functions_text(plans)}
    frozen = frozen_text(plans)
    if frozen:
        files[FROZEN_OUT] = frozen  # lane w656 (T9): the frozen distributions
    objects = objects_text(plans)
    if objects:
        files[OBJECTS_OUT] = objects  # lane w779: the objects that hold a fit
    verify = verify_text(plans["verify"])
    if verify:
        files[VERIFY_OUT] = verify  # ABI 12 (lane CORE-VERIFY)
    files[EXTERN_OUT] = extern_text()  # lane mojo-link-c: the binding to the built library
    files[WORDS_OUT] = words_text(plans["words"]["stated"])
    # (audit matlab-mojo, as rust_template's: every parameter a generated def names is sent or is written unnamed)
    for path in files:
        no_unused_parameters(path, files[path])
    files[FORMS_OUT] = forms_typed_mojo(plans)
    # the one-time cross-language identity test's runner (after the structs: it names the offered ones)
    files[cross_language.RUNNERS["mojo"]] = cross_language_mojo(plans, estimators)
    return files


MOJO_ELEM = {"F32": ("Float32", "f32"), "F64": ("Float64", "f64"), "I32": ("Int32", "i32"), "I64": ("Int64", "i64")}

CROSS_LANGUAGE_MOJO = '''from std.sys import exit
from mojo_api.capi_extern import MEMBER_CLASSES_GIVEN
from mojo_api.functions import FunctionArray, FunctionOutputs, function_call, function_call_in_place, function_id
from mojo_api.functions import dlpack_lend  # lane w691: the CPU DLPack element (a function case's arrays lent)
from mojo_api.member import Member, NamedOutputs, named_bool, named_float, named_int, named_text
from mojo_api.values import SchemaValue
'''

CROSS_LANGUAGE_MOJO_HELPERS = '''

def field_array(answer: NamedOutputs, name: String, dtype: String) raises -> FunctionArray:
    """An attribute answer's field (Member.present: the core's one attribute answer) in the dtype it declares, rank 2
    (a vector n x 1, a number 1 x 1): a float64 field as stored, an int64 one from its exact words, a float32 / int32
    one from its float64 values (each exact in the declared dtype). A runner's step of this test only (lane w646b, the
    attribute kind), once per field."""
    var shape = answer.shape_of(name)
    if len(shape) > 2:
        raise Error("the field " + name + " is of rank " + String(len(shape)) + " (the test digests rank 2 at most)")
    var rows = shape[0] if len(shape) > 0 else 1
    var cols = shape[1] if len(shape) == 2 else 1
    if dtype == "I64":
        return FunctionArray.i64(answer._i64(name), rows, cols)
    var values = answer.f64(name)
    if dtype == "F64":
        return FunctionArray.f64(values^, rows, cols)
    if dtype == "F32":
        var f = List[Float32](capacity=len(values))
        for i in range(len(values)):  # small-loop(the field's values, once: the declared dtype)
            f.append(Float32(values[i]))
        return FunctionArray.f32(f^, rows, cols)
    var n = List[Int32](capacity=len(values))
    for i in range(len(values)):  # small-loop(the field's values, once: the declared dtype)
        n.append(Int32(Int(values[i])))
    return FunctionArray.i32(n^, rows, cols)


def one_line(text: String) -> String:
    return text.replace("\\n", " ").replace("\\t", " ").replace("\\r", " ")


def line(name: String, part: String, text: String):
    print("XLANG\\t" + name + "\\t" + part + "\\t" + text)


def refused(name: String, part: String, text: String):
    line(name, part, "REFUSED\\t" + one_line(text))


def text_of(answer: FunctionOutputs) raises -> String:
    """The JSON text of a function's "value" output (one TEXT value's parts, joined)."""
    var parts = answer.text("value")
    var text = String("")
    for k in range(len(parts)):  # small-loop(the one text value's parts)
        text += parts[k]
    return text^


def digest_line(name: String, part: String, var answer: FunctionArray, dtype: String, held: String) raises:
    """THE DIGEST of one answer: the core's function digest, ONE call. THE ANSWER'S FORM (every language's rule,
    adapter_templates/cross_language.py): rank 2, rows x cols (a vector n x 1). The line names the dtype of the list
    handed over and its rows x cols, and `held` (non-empty) the dtype the Mojo API held it in before the exact retype."""
    var shape = String(answer.rows) + "x" + String(answer.cols)
    var keys = List[String]()
    keys.append("value")
    var arrays = List[FunctionArray]()
    arrays.append(answer^)
    var out = function_call(function_id("digest"), List[String](), List[SchemaValue](), keys, arrays)
    var text = text_of(out) + "\\t" + dtype + "\\t" + shape
    if len(held) > 0:
        text += "\\theld=" + held
    line(name, part, text)


def digest_texts(name: String, part: String, values: List[String]) raises:
    """(lane w669) THE DIGEST of a list of str (a text column's answer): the core's function digest of that list, ONE
    call, as a TEXT array (FunctionArray.text: the core's text digest, the same in every language). The line's dtype
    word TEXT and rows x cols its count x 1."""
    var keys = List[String]()
    keys.append("value")
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.text(values))
    var out = function_call(function_id("digest"), List[String](), List[SchemaValue](), keys, arrays)
    line(name, part, text_of(out) + "\\tTEXT\\t" + String(len(values)) + "x1")


def output_array(answer: FunctionOutputs, name: String, dtype: String) raises -> FunctionArray:
    """A function's output in the dtype it declares, rank 2 (a vector n x 1). The Mojo API answers every output as
    float64 values (FunctionOutputs.get); each was a value of the declared dtype, so the declared dtype holds it
    exactly (an int64 output from its exact words). A runner's step of this test only, once per output."""
    var k = answer.index(name)
    if k < 0:
        raise Error("no output named " + name)
    var rows = answer.rows[k]
    var cols = answer.cols[k] if answer.cols[k] > 0 else 1
    if dtype == "I64":
        return FunctionArray.i64(answer.words(name), rows, cols)
    var values = answer.get(name)
    if dtype == "F64":
        return FunctionArray.f64(values^, rows, cols)
    if dtype == "F32":
        var f = List[Float32](capacity=len(values))
        for i in range(len(values)):  # small-loop(the output's values, once: the declared dtype)
            f.append(Float32(values[i]))
        return FunctionArray.f32(f^, rows, cols)
    var n = List[Int32](capacity=len(values))
    for i in range(len(values)):  # small-loop(the output's values, once: the declared dtype)
        n.append(Int32(Int(values[i])))
    return FunctionArray.i32(n^, rows, cols)
'''


def _xl_admit_named(e):
    """(lane w658) ({name: method} of the struct's ADMIT methods, {name: method} of its NAMED methods) of an offered
    estimator (None: two empty tables): the tables the struct emitter writes those methods from (`admit_methods`:
    admit_method_text, `named_methods`: named_method_text; estimators_text). The orchestrator's generator run printed
    "CROSS_LANGUAGE GAP state_h5ad_round_trip: the Mojo adapter offers no SingleCellData set / get, write_h5ad or
    read_h5ad" and "... state_import_model: the Mojo adapter offers no import_model or ImportedProgram run": the check
    read `offered_methods` (the X-typed forms) only, where no method of an array block and no X is (SingleCellData.set,
    ImportedProgram.run: `block_only`, Member.call_admit), while the struct offered them all along."""
    e = e or {}
    return ({x["name"]: x for x in e.get("admit_methods") or []},
            {x["name"]: x for x in e.get("named_methods") or []})


def _xl_states_mojo(plans, offered):
    """(lane w651) The state cases of the cross-language test (cross_language.state_cases) in the Mojo runner, as a Mojo
    user writes them: `var data = SingleCellData()` (the generated constructor), set per element (MemberMatrix over the
    element's List), write_h5ad / read_h5ad through function_call, `SingleCellData(wrapped=
    answer.take_state("adata", 0).member())` (the container read back), get(slot=, key=) and its data field;
    import_model's ImportedProgram(wrapped=...member()) and its generated `run` on its input by name, the rank-4 input a
    `MemberMatrix(...).with_shape(extents)` (audit w651a: was Member.call_admit_arrays by hand, since the generated run
    took rank 1 or 2 only: a parity defect of the Mojo API, fixed in mojo_api/values.mojo). The method names are the
    generated ones (method_ident). (defs, calls (function, case, first part), structs, imports); the h5ad file goes in
    a directory the runner makes (mkdir) and removes, on the error path too."""
    states = cross_language.state_cases(plans)
    if not states:
        return [], [], [], []
    defs, calls, structs = [], [], set()
    by_path = {f["path"]: f for f in plans["functions"]}
    words = {"F32": "MEMBER_F32", "F64": "MEMBER_F64", "I32": "MEMBER_I32", "I64": "MEMBER_I64"}
    for k, c in enumerate(states):
        fname, case = "state_case_%d" % k, json.dumps(c["case"])
        if c["form"] == "h5ad":
            e = offered.get("SingleCellData")
            admit, named = _xl_admit_named(e)
            # (set: the admit form's arrays by position, then slot= / key=; get: slot= / key=, NamedOutputs, in the
            # admit or the named form; lane w657: the workflow step's entry too)
            m = {"set": admit.get("set"), "get": admit.get("get") or named.get("get")}
            if e is None or m["set"] is None or m["get"] is None or any(p not in by_path for p in (
                    "adapters.h5ad.write_h5ad", "adapters.h5ad.read_h5ad", "adapters.single_cell.run")):
                cross_language.GAPS.append((c["case"], "the Mojo adapter offers no SingleCellData set / get, "
                                                       "write_h5ad, read_h5ad or adapters.single_cell.run"))
                continue
            cls = mojo_name("SingleCellData", "estimator")
            structs.add(cls)
            n_arrays = len(m["set"].get("arrays") or [])
            parts = c["elements"]
            body = ["", "", "def %s() raises:" % fname, '    """%s."""' % c["case"],
                    "    var parts: List[String] = [%s]" % ", ".join(json.dumps(p[6]) for p in parts),
                    "    var dir = String(\"xlang_state_\") + String(perf_counter_ns())",
                    "    var path = dir + \"/\" + String(%s)" % json.dumps(c["file"])]
            # (lane w669) the text element: Mojo's own List[String], packed once (text_labels: the TEXT array) into
            # t<j>, which the set's MemberMatrix views (text_matrix); both named again after the last call
            held = []
            for j, (_slot, _key, dtype, _rows, _cols, data, _part) in enumerate(parts):
                if dtype == cross_language.TEXT_DTYPE:
                    body.append("    var e%d: List[String] = [%s]" % (j, ", ".join(json.dumps(v) for v in data)))
                    body.append("    var t%d = text_labels(e%d)" % (j, j))
                    held += ["e%d" % j, "t%d.block" % j]  # (PackedTexts has no length of its own: its block has)
                    continue
                elem, _ctor = MOJO_ELEM[dtype]
                body.append("    var e%d: List[%s] = [%s]" % (j, elem, ", ".join(
                    str(int(v)) if dtype in ("I32", "I64") else repr(float(v)) for v in data)))
                held.append("e%d" % j)
            body += ["    try:", "        mkdir(dir)", "        var data = %s()" % cls]
            for j, (slot, key, dtype, rows, cols, _data, _part) in enumerate(parts):
                given = ("text_matrix(t%d, %d)" % (j, rows) if dtype == cross_language.TEXT_DTYPE
                         else "MemberMatrix(Int(e%d.unsafe_ptr()), %d, %d, %s)" % (j, rows, cols, words[dtype]))
                body.append("        _ = data.%s(%s, %sslot=String(%s), "
                            "key=String(%s))" % (method_ident(m["set"]), given,
                                                 "MemberMatrix(), " * (n_arrays - 1), json.dumps(slot), json.dumps(key)))
            # (lane w657a) one workflow step run by the core on the container (its outputs written into it)
            body += ["        var step_keys: List[String] = [\"function\", \"arguments\", \"container\"]",
                     "        var step_values = List[SchemaValue]()",
                     "        step_values.append(named_text(String(%s)))" % json.dumps(c["step"]["function"]),
                     "        step_values.append(named_text(String(%s)))" % json.dumps(c["step"]["arguments"]),
                     "        step_values.append(data.member.estimator_value())",
                     "        _ = function_call(function_id(\"adapters.single_cell.run\"), step_keys, step_values, "
                     "List[String](), List[FunctionArray]())"]
            body += ["        var write_keys: List[String] = [\"filepath\", \"adata\"]",
                     "        var write_values = List[SchemaValue]()", "        write_values.append(named_text(path))",
                     "        write_values.append(data.member.estimator_value())",
                     "        _ = function_call(function_id(\"adapters.h5ad.write_h5ad\"), write_keys, write_values, "
                     "List[String](), List[FunctionArray]())",
                     "        var read_keys: List[String] = [\"path\"]",
                     "        var read_values = List[SchemaValue]()", "        read_values.append(named_text(path))",
                     # (audit w651a: never a local named `read`, AGENTS.md part 6: the parser claims the word)
                     "        var read_answer = function_call(function_id(\"adapters.h5ad.read_h5ad\"), read_keys, "
                     "read_values, List[String](), List[FunctionArray]())",
                     "        var answered = read_answer.take_state(\"adata\", 0)",
                     "        var back = %s(wrapped=answered.member())" % cls,
                     # (the elements' lists named again after the last call that read them: Mojo frees a local at its
                     # last named use)
                     "        _ = len(%s)" % ") + len(".join(held),
                     "        remove(path)", "        rmdir(dir)"]
            for slot, key, dtype, _rows, _cols, _data, part in parts:
                if dtype == cross_language.TEXT_DTYPE:
                    # (lane w669) the text element's answer: Mojo's List[String] (NamedOutputs.texts), digested as
                    # that list (digest_texts)
                    answer = "            digest_texts(%s, %s, got.texts(String(%s)))" % (
                        case, json.dumps(part), json.dumps(c["get_output"]))
                else:
                    # (the Mojo API holds a field as float64: held names it when the element is float32 / int32)
                    answer = "            digest_line(%s, %s, field_array(got, String(%s), %s), %s, %s)" % (
                        case, json.dumps(part), json.dumps(c["get_output"]), json.dumps(dtype), json.dumps(dtype),
                        json.dumps("F64" if dtype in ("F32", "I32") else ""))
                body += ["        try:",
                         "            var got = back.%s(slot=String(%s), key=String(%s))" % (
                             method_ident(m["get"]), json.dumps(slot), json.dumps(key)),
                         answer,
                         "        except error:", "            refused(%s, %s, String(error))" % (case, json.dumps(part))]
            body += ["    except error:", "        for k in range(len(parts)):  # small-loop(the case's few elements)",
                     "            refused(%s, parts[k], String(error))" % case,
                     # (audit w651a: the file and the directory removed on the error path too)
                     "        try:", "            remove(path)", "        except:", "            pass",
                     "        try:", "            rmdir(dir)", "        except:", "            pass"]
            defs += body
            calls.append((fname, c["case"], parts[0][6]))
        else:
            e = offered.get("ImportedProgram")
            # (run: the admit form, its inputs' names then the arrays: `program.run(array_keys, arrays)`)
            m = {"run": _xl_admit_named(e)[0].get("run")}
            if e is None or m["run"] is None or "import_model" not in by_path:
                cross_language.GAPS.append((c["case"], "the Mojo adapter offers no import_model or ImportedProgram run"))
                continue
            run = m["run"]
            cls = mojo_name("ImportedProgram", "estimator")
            structs.add(cls)
            part = json.dumps(c["output"])
            # (lane w705b) every input of the model: its elements, its stated extents (rank 1 and 2 are the view's own
            # rows / cols; MemberMatrix.with_shape above, the extents read in place at the call), its view
            given, held = [], []
            for j, (_key, dtype, shape, data) in enumerate(c["inputs"]):
                elem, count = MOJO_ELEM[dtype][0], cross_language.input_count(shape)
                given.append("    var x%d = List[%s](length=%d, fill=%r)" % (j, elem, count, float(c["fill"]))
                             if data is None else
                             "    var x%d: List[%s] = [%s]" % (j, elem, ", ".join(
                                 str(int(v)) if dtype in ("I32", "I64") else repr(float(v)) for v in data)))
                held.append("x%d" % j)
                view = "MemberMatrix(Int(x%d.unsafe_ptr()), %d, %d, %s)" % (
                    (j, count, 0, words[dtype]) if len(shape) != 2 else (j, shape[0], shape[1], words[dtype]))
                if len(shape) > 2:
                    given.append("    var extents%d: List[Int] = [%s]" % (j, ", ".join(str(s) for s in shape)))
                    held.append("extents%d" % j)
                    view += ".with_shape(extents%d)" % j
                given.append("    arrays.append(%s)" % view)
            defs += ["", "", "def %s() raises:" % fname, '    """%s."""' % c["case"],
                     "    var keys: List[String] = [\"source\"]", "    var values = List[SchemaValue]()",
                     "    values.append(named_text(String(%s)))" % json.dumps(c["source"]),
                     "    var imported = function_call(function_id(\"import_model\"), keys, values, List[String](), "
                     "List[FunctionArray]())",
                     "    var answered = imported.take_state(\"program\", 0)",
                     "    var program = %s(wrapped=answered.member())" % cls,
                     "    var arrays = List[MemberMatrix]()"] + given + [
                     "    var array_keys: List[String] = [%s]" % ", ".join(json.dumps(i[0]) for i in c["inputs"]),
                     "    var answer = program.%s(array_keys, arrays)" % method_ident(run),
                     # (the inputs and their extents named again after the call that read them: Mojo frees a local at
                     # its last named use)
                     "    _ = len(%s)" % ") + len(".join(held),
                     # (the run's per-output list `outputs`: its item, field "<list>.<index>", float32 held as float64)
                     "    digest_line(%s, %s, field_array(answer, String(%s), \"F32\"), \"F32\", \"F64\")" % (
                         case, part, json.dumps("%s.%d" % (c["list"], c["index"])))]
            calls.append((fname, c["case"], c["output"]))
    imports = ["from std.os import mkdir, remove, rmdir", "from std.time import perf_counter_ns",
               "from mojo_api.capi_extern import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64",
               "from mojo_api.values import MemberMatrix",
               # (lane w669) the text element's one packing (a list of str as the TEXT array) and its view
               "from mojo_api.member import text_labels, text_matrix"]
    return defs, calls, sorted(structs), imports


def cross_language_mojo(plans, estimators):
    """THE MOJO CASE RUNNER of the one-time cross-language identity test (src/mojo_api/cross_language/
    cross_language.mojo; adapter_templates/cross_language.py: the cases and the lines printed). Run only by that test,
    as the install check's program of tools/ops/install_checks.sh's mojo unit (INSTALL_PROGRAM=cross_language): built
    against the archive's Mojo package. Each estimator made by name (Member, the same construction every generated
    struct's __init__ makes) and wrapped in its generated struct for fit and the method; functions through the generic
    function_call; every digest is the core's (Member.digest, the function digest)."""
    cases = cross_language.cases(plans)
    # audit w682d: the functions that write an array they are given (the manifest's "inplace")
    writes = {f["path"] for f in plans.get("functions") or [] if any(a.get("inplace") for a in f.get("arrays") or [])}
    offered = {e["name"]: e for e in estimators}
    structs = sorted({mojo_name(c["estimator"], "estimator") for c in cases
                      if c["kind"] in ("estimator", "attribute") and c["estimator"] in offered})
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.", "#"]
    out += cross_language.notice("#")
    out += ['"""The Mojo case runner of the cross-language identity test (docs/verification/CROSS_LANGUAGE_ONCE.md): every',
            "case of tools/ops/cross_language_cases.txt through the installed Mojo API; one line per digest. Serial by",
            'nature: one case after another over one library load."""']
    out += CROSS_LANGUAGE_MOJO.rstrip("\n").split("\n")
    # (lane w651) the state cases' functions, structs and imports (_xl_states_mojo)
    state_defs, state_calls, state_structs, state_imports = _xl_states_mojo(plans, offered)
    out += state_imports
    structs = sorted(set(structs) | set(state_structs))
    if structs:
        out.append("from mojo_api.estimators_generated import %s" % ", ".join(structs))
    out += CROSS_LANGUAGE_MOJO_HELPERS.split("\n")
    out += state_defs
    # ONE FUNCTION PER CASE (its locals its own), called by run() inside a try: a refusal is printed under the case's
    # first part and the next case runs
    calls = []

    def lit(kind, v):
        return _mojo_named(kind, v)

    for k, c in enumerate(cases):
        body = ["    var keys = List[String]()", "    var values = List[SchemaValue]()"]
        for n, kind, v in c["values"]:
            body += ["    keys.append(%s)" % json.dumps(n), "    values.append(%s)" % lit(kind, v)]
        if c["kind"] in ("estimator", "attribute"):
            e = offered.get(c["estimator"])
            if e is None or (c["method"] and c["method"] not in {m["name"] for m in e["offered_methods"]}):
                cross_language.GAPS.append((c["case"], "the Mojo adapter offers no %s%s" % (
                    c["estimator"], "" if e is None else "." + str(c["method"]))))
                continue
            rows, _cols, xdata = c["x"]
            # (lane w620c) a rank-3 X: the generated forms' rows, steps, features (steps_variant)
            shape = ", ".join(map(str, c["x_array"][1]))
            body += ["    var x: List[Float32] = [%s]" % ", ".join(repr(float(v)) for v in xdata),
                     "    var model = %s(wrapped=Member(String(%s), keys^, values^))" % (
                         mojo_name(c["estimator"], "estimator"), json.dumps(c["estimator"]))]
            if c["fit"]:
                if c["y"] is None:
                    body.append("    model.fit(x, %s)" % shape)
                else:
                    form, data = c["y"]
                    if form == "labels":
                        # the labels AS GIVEN (the int32 overload with MEMBER_CLASSES_GIVEN: the route every
                        # language's fit takes; the core encodes them)
                        body += ["    var y: List[Int32] = [%s]" % ", ".join(str(int(v)) for v in data),
                                 "    model.fit(x, y, %s, MEMBER_CLASSES_GIVEN)" % shape]
                    else:
                        body += ["    var y: List[Float32] = [%s]" % ", ".join(repr(float(v)) for v in data),
                                 "    model.fit(x, y, %s)" % shape]
                body.append("    line(%s, \"state\", model.member.digest())" % json.dumps(c["case"]))
            if c["method"]:
                _elem, ctor = MOJO_ELEM[c["method_dtype"]]
                body += ["    var answer = model.%s(x, %s)" % (mojo_name(c["method"], "method"), shape),
                         "    var width = len(answer) // %d if len(answer) >= %d else 1" % (rows, rows),
                         # (the generated method's List is of the method's declared dtype: what this program holds)
                         "    digest_line(%s, %s, FunctionArray.%s(answer^, %d, width), %s, \"\")" % (
                             json.dumps(c["case"]), json.dumps(c["method"]), ctor, rows,
                             json.dumps(c["method_dtype"]))]
            if c["kind"] == "attribute":
                # lane w646b (the attribute kind): the attribute read by name, ONE Member.present (the core's one
                # attribute answer), each listed field digested in its declared dtype (field_array)
                # (a refusal after the state line is printed under the attribute's first part, never a second state)
                first_part = c["attribute_rows"][0][1]
                body += ["    try:",
                         "        var attribute = model.member.present(String(%s))" % json.dumps(c["attribute"])]
                for f, part, dt in c["attribute_rows"]:
                    body.append("        digest_line(%s, %s, field_array(attribute, String(%s), %s), %s, \"\")" % (
                        json.dumps(c["case"]), json.dumps(part),
                        json.dumps(f), json.dumps(dt), json.dumps(dt)))
                body += ["    except error:",
                         "        refused(%s, %s, String(error))" % (json.dumps(c["case"]), json.dumps(first_part))]
            first = "state" if c["fit"] else c["method"]
        else:
            body += ["    var array_keys = List[String]()", "    var arrays = List[FunctionArray]()"]
            for j, (key, dtype, shape, data, _p) in enumerate(c["arrays"]):
                elem, ctor = MOJO_ELEM[dtype]
                items = ", ".join(str(int(v)) if dtype in ("I32", "I64") else repr(float(v)) for v in data)
                body += ["    var a%d: List[%s] = [%s]" % (j, elem, items),
                         "    array_keys.append(%s)" % json.dumps(key),
                         "    arrays.append(FunctionArray.%s(a%d^, %d, %d)%s)" % (
                             ctor, j, shape[0], shape[1] if len(shape) == 2 else len(data) // max(shape[0], 1)
                             if len(shape) > 2 else 0,
                             # (lane w646: a rank-3 case array in its stated extents, cross_language.py)
                             ".with_shape([%s])" % ", ".join(str(s) for s in shape) if len(shape) > 2 else "")]
            given = "arrays"
            if c.get("dlpack"):
                # lane w691 (the CPU DLPack element, cross_language.py `_dlpack_case`): each array lent as a kDLCPU
                # tensor by the core (dlpack_lend), given as itself (FunctionArray.dlpack, the direct form); each owner
                # dropped (its deleter, once) after the call, the lent elements after the owners
                body += ["    var lent = List[FunctionArray]()"]
                for j in range(len(c["arrays"])):
                    body += ["    var t%d = dlpack_lend(arrays[%d])" % (j, j),
                             "    lent.append(FunctionArray.dlpack(t%d))" % j]
                given = "lent"
            # (audit w682d: a function that writes an array it is given goes through function_call_in_place)
            body += ["    var answer = %s(function_id(%s), keys, values, array_keys, %s)"
                     % ("function_call_in_place" if c["path"] in writes else "function_call", json.dumps(c["path"]),
                        given)]
            if c.get("dlpack"):
                body += ["    _ = t%d^  # (the deleter, once: after the call that read it)" % j
                         for j in range(len(c["arrays"]))]
                body += ["    _ = len(arrays)  # (the lent elements outlive the tensors: AGENTS.md part 6)"]
            body += [
                     # (the Mojo API holds a function's outputs as float64, an int64 one as its exact words: held
                     # names the float64 a float32 / int32 output was retyped from, exactly)
                     "    digest_line(%s, %s, output_array(answer, %s, %s), %s, %s)" % (
                         json.dumps(c["case"]), json.dumps(c["output_name"]), json.dumps(c["output_name"]),
                         json.dumps(c["output_dtype"]), json.dumps(c["output_dtype"]),
                         json.dumps("F64" if c["output_dtype"] in ("F32", "I32") else ""))]
            first = c["output_name"]
        out += ["", "", "def case_%d() raises:" % k, '    """%s."""' % c["case"]] + body
        calls.append((k, c["case"], first))
    out += ["", "", "def run() raises -> Int:",
            # (lane w682c: function_call borrows its arrays `mut`, so the empty list is a named local)
            "    var no_arrays = List[FunctionArray]()",
            "    var report = function_call(function_id(\"runtime_report\"), List[String](), List[SchemaValue](),",
            "                               List[String](), no_arrays)",
            "    print(\"INSTALL_CHECK report \" + text_of(report))", "    var ran = 0"]
    for k, case, first in calls:
        out += ["    ran += 1", "    try:", "        case_%d()" % k, "    except error:",
                "        refused(%s, %s, String(error))" % (json.dumps(case), json.dumps(first))]
    for name, case, first in state_calls:
        out += ["    ran += 1", "    try:", "        %s()" % name, "    except error:",
                "        refused(%s, %s, String(error))" % (json.dumps(case), json.dumps(first))]
    out += ["    print(\"XLANG_END\\t\" + String(ran))", "    return 0", "", "",
            "def main() raises:", "    var code = 1", "    try:", "        code = run()", "    except error:",
            "        print(\"INSTALL_CHECK error: \" + String(error))", "    exit(code)", ""]
    return "\n".join(out)


#: a parameter that a def's body never reads (unread.py). One whose name starts with "_" is unread on purpose
UnusedParameter = unread.UnusedParameter


#: a def head of the generated Mojo: its indent, its name, its parameters' bracket (and the "(" that opens its list)
_MOJO_DEF_HEAD = re.compile(r"^( *)def +([A-Za-z_]\w*) *(?:\[[^\]]*\])? *\(")


def _mojo_code_lines(lines):
    """`lines` as code: string literals (one-line '...' / "..." and triple-quoted, across lines) emptied, `#` comments
    removed; each line keeps its indent. One scan over the lines (serial by nature: a docstring spans lines)."""
    out, open_quote = [], None
    for line in lines:
        cur, k, n = [], 0, len(line)
        if open_quote is not None:
            # audit mojo-compact: a line that starts inside a triple-quoted string keeps its indent too (the closing
            # line of a docstring lost it, so the def's body ended there and every later use was missed: a false
            # unused parameter)
            cur.append(line[:n - len(line.lstrip(" "))])
        while k < n:
            if open_quote is not None:  # inside a triple-quoted string: up to its closing quotes
                end = line.find(open_quote, k)
                if end < 0:
                    k = n
                    break
                k = end + 3
                open_quote = None
                cur.append('""')
                continue
            ch = line[k]
            if ch == "#":
                break
            if line.startswith('"""', k) or line.startswith("'''", k):
                open_quote = line[k:k + 3]
                k += 3
                continue
            if ch in "\"'":
                k += 1
                while k < n and line[k] != ch:
                    k += 2 if line[k] == "\\" else 1
                k += 1
                cur.append(ch * 2)
                continue
            cur.append(ch)
            k += 1
        out.append("".join(cur))
    return out


def _mojo_parameter_names(params):
    """The named parameters of a Mojo def's parameter list: `self` in any convention, `*`, `/` and a name that starts
    with "_" give none; `mut x: T`, `var x: T = d`, `*args: T` give x / args."""
    found = []
    for part in _split_args(params):
        if ":" not in part:
            continue  # (self, mut self, out self, *, /)
        name = re.sub(r"^(?:var|mut|out|ref|owned|deinit|imm)\s+", "", part.split(":", 1)[0].strip()).lstrip("*")
        if re.fullmatch(r"[A-Za-z]\w*", name) and name != "self":
            found.append(name)
    return found


def _mojo_defs(lines):
    """The defs of the emitted lines (unread.unused): a def head holds its whole parameter list on its line (a head whose list
    does not close there FAILS: the scan must see every def); its body is the rest of the head's line after the ":" and every
    later line indented deeper than the head (or blank). A body that is only `...` (a trait's declaration) is not read."""
    code = _mojo_code_lines(lines)
    for i, line in enumerate(code):
        head = _MOJO_DEF_HEAD.match(line)
        if head is None:
            continue
        start = head.end() - 1
        close = unread.closing(line, start, "([", ")]")
        if close < 0:
            raise UnusedParameter("mojo_template: line %d: def %s's parameter list does not close on its line; the "
                                  "unused-parameter scan reads one-line heads only" % (i + 1, head.group(2)))
        indent = len(head.group(1))
        rest = line[close + 1:]
        body = [rest[rest.find(":") + 1:]] if ":" in rest else []
        j = i + 1
        while j < len(code) and (not code[j].strip() or len(code[j]) - len(code[j].lstrip(" ")) > indent):
            body.append(code[j])
            j += 1
        text_of_body = "\n".join(body)
        if text_of_body.strip() == "...":
            continue
        yield i, head.group(2), line[start + 1:close], text_of_body


def mojo_unused_parameters(text):
    """Every (line number, def, parameter) of `text` whose body never names it (unread.unused)."""
    return unread.unused(text, _mojo_defs, _mojo_parameter_names)


def no_unused_parameters(path, text):
    """`text` when no def it holds names a parameter its body does not use; else generation FAILS (UnusedParameter)."""
    return unread.none_unused("mojo_template", path, text, mojo_unused_parameters(text), ". Send each under its core name, or "
                              "write it `_name` with the reason it is unread")


# ---- THE BINDING TO THE BUILT LIBRARY (lane mojo-link-c, 2026-12-11)

#: mojo_api/capi_extern.mojo: the C entries the Mojo adapter calls and the header words it names, written from the two
#: headers by rust_template.parse_header (the one header reader). The Mojo adapter links libmojolearn_core like every
#: other language (src/mojo_api/LINKING.md); a Mojo program imports nothing of the core and compiles none of it.
EXTERN_OUT = "src/mojo_api/capi_extern.mojo"
#: The C entries the adapter calls (its runtime mojo_api/capi_pack.mojo, member.mojo, functions.mojo, the generated
#: verify and the tests), in the order written. Each must be declared by the headers, or generation stops.
EXTERN_CALLS = (
    "mojolearn_core_abi_version", "mojolearn_core_schema_hash", "mojolearn_core_column", "mojolearn_core_last_error",
    "mojolearn_core_last_error_result", "mojolearn_notice_details",
    "mojolearn_member_new", "mojolearn_member_free", "mojolearn_member_held", "mojolearn_member_call_named",
    "mojolearn_member_call_form", "mojolearn_member_outputs", "mojolearn_member_list_counts", "mojolearn_member_export",
    "mojolearn_member_shape", "mojolearn_member_digest", "mojolearn_member_training_digest", "mojolearn_member_used",
    # lane w40-heavy-import: the linked thread checks (tests/native/lock_device_threads.mojo) read a kind's
    # MOJOLEARN_GIL_FREE bit, and the linked search checks hand a param_grid entry, as every C caller does
    "mojolearn_member_capabilities", "mojolearn_estimator_grid",
    "mojolearn_model_save", "mojolearn_model_load_as", "mojolearn_model_format",
    "mojolearn_state_save", "mojolearn_state_load", "mojolearn_state_class",
    "mojolearn_estimator_new_with_handles", "mojolearn_estimator_new_with_block", "mojolearn_estimator_new_framework",
    "mojolearn_estimator_describe", "mojolearn_estimator_method", "mojolearn_estimator_method_output",
    "mojolearn_estimator_method_for", "mojolearn_estimator_class", "mojolearn_estimator_clone", "mojolearn_estimator_model_format",
    "mojolearn_estimator_closed_text", "mojolearn_estimator_attribute", "mojolearn_estimator_attribute_items",
    "mojolearn_estimator_attribute_item", "mojolearn_estimator_attribute_shape_n", "mojolearn_estimator_attribute_form",
    "mojolearn_estimator_set_attribute", "mojolearn_estimator_result", "mojolearn_estimator_present_read",
    "mojolearn_estimator_set_params", "mojolearn_estimator_get_param", "mojolearn_estimator_get_param_sizes",
    "mojolearn_estimator_get_param_items", "mojolearn_estimator_get_param_times", "mojolearn_estimator_get_param_tree",
    "mojolearn_estimator_get_params_read", "mojolearn_estimator_notice",
    "mojolearn_result_get", "mojolearn_result_shape", "mojolearn_result_count", "mojolearn_result_name",
    "mojolearn_result_notice", "mojolearn_result_key", "mojolearn_result_read", "mojolearn_result_free",
    "mojolearn_function_find", "mojolearn_function_describe", "mojolearn_function_output", "mojolearn_function_call",
    "mojolearn_function_array",  # lane w854: which arrays a function writes (mojo_api/functions.mojo `_read_meta`)
    "mojolearn_verify_run", "mojolearn_verify_coverage", "mojolearn_verify_find",
    # lane w687 (L4; ABI 17): a DLPack tensor's deleter (mojo_api/values.mojo DLPackTensor.__del__) and a RESULT's
    # device field handed out as a DLPack tensor
    "mojolearn_dlpack_free", "mojolearn_result_dlpack",
    # lane w691 (ABI 17): a host array lent as a CPU DLPack tensor (mojo_api/functions.mojo `dlpack_lend`)
    "mojolearn_dlpack_lend",
)
#: (the adapter's word, the header's #define): every dtype, operation, value-kind, layout, table, column and notice word
#: the adapter names, written with the header's value (no number copied by hand). The adapter keeps its words (the
#: generated structs and the public Mojo API name them); the header names the value.
EXTERN_WORDS = (
    ("CAPI_ABI_VERSION", "MOJOLEARN_CORE_ABI_VERSION"), ("CAPI_SCHEMA_HASH", "MOJOLEARN_SCHEMA_HASH"),
    ("MEMBER_F32", "MOJOLEARN_DTYPE_F32"), ("MEMBER_F64", "MOJOLEARN_DTYPE_F64"), ("MEMBER_I32", "MOJOLEARN_DTYPE_I32"),
    ("MEMBER_I64", "MOJOLEARN_DTYPE_I64"), ("MEMBER_U8", "MOJOLEARN_DTYPE_U8"), ("CAPI_DTYPE_TEXT", "MOJOLEARN_DTYPE_TEXT"),
    ("MEMBER_F16", "MOJOLEARN_DTYPE_F16"), ("MEMBER_BF16", "MOJOLEARN_DTYPE_BF16"), ("MEMBER_U32", "MOJOLEARN_DTYPE_U32"),
    ("MEMBER_I8", "MOJOLEARN_DTYPE_I8"), ("MEMBER_C64", "MOJOLEARN_DTYPE_C64"), ("MEMBER_C128", "MOJOLEARN_DTYPE_C128"),
    ("MEMBER_ESTIMATOR", "MOJOLEARN_DTYPE_ESTIMATOR"), ("CAPI_DTYPE_NONE_WORD", "MOJOLEARN_DTYPE_NONE"),
    ("MEMBER_DATETIME_NS", "MOJOLEARN_DTYPE_DATETIME_NS"), ("MEMBER_BOOL", "MOJOLEARN_DTYPE_BOOL"),
    ("MEMBER_TIMEDELTA", "MOJOLEARN_DTYPE_TIMEDELTA"),  # lane w8-core: duration ticks of a unit
    ("MEMBER_I16", "MOJOLEARN_DTYPE_I16"), ("MEMBER_U16", "MOJOLEARN_DTYPE_U16"), ("MEMBER_U64", "MOJOLEARN_DTYPE_U64"),
    ("MEMBER_DATETIME", "MOJOLEARN_DTYPE_DATETIME"), ("MEMBER_DATETIME_F64", "MOJOLEARN_DTYPE_DATETIME_F64"),
    ("MEMBER_BOOL32", "MOJOLEARN_DTYPE_BOOL32"),
    ("MEMBER_OP_FIT", "MOJOLEARN_OP_FIT"), ("MEMBER_OP_PREDICT", "MOJOLEARN_OP_PREDICT"),
    ("MEMBER_OP_PREDICT_PROBA", "MOJOLEARN_OP_PREDICT_PROBA"), ("MEMBER_OP_DECISION", "MOJOLEARN_OP_DECISION"),
    ("MEMBER_OP_SCORE", "MOJOLEARN_OP_SCORE"), ("MEMBER_OP_TRANSFORM", "MOJOLEARN_OP_TRANSFORM"),
    ("MEMBER_OP_INVERSE_TRANSFORM", "MOJOLEARN_OP_INVERSE_TRANSFORM"), ("MEMBER_OP_PARTIAL_FIT", "MOJOLEARN_OP_PARTIAL_FIT"),
    ("MEMBER_OP_PREDICT_STD", "MOJOLEARN_OP_PREDICT_STD"), ("MEMBER_OP_SCORE_SAMPLES", "MOJOLEARN_OP_SCORE_SAMPLES"),
    ("SCHEMA_OP_NAMES", "MOJOLEARN_OP_NAMES"),
    ("MEMBER_CLASSES_LABELS", "MOJOLEARN_CLASSES_LABELS"), ("MEMBER_CLASSES_GIVEN", "MOJOLEARN_CLASSES_GIVEN"),
    ("SCHEMA_VALUE_INT", "MOJOLEARN_VALUE_INT"), ("SCHEMA_VALUE_FLOAT", "MOJOLEARN_VALUE_FLOAT"),
    ("SCHEMA_VALUE_BOOL", "MOJOLEARN_VALUE_BOOL"), ("SCHEMA_VALUE_TEXT", "MOJOLEARN_VALUE_TEXT"),
    ("SCHEMA_VALUE_NONE", "MOJOLEARN_VALUE_NONE"), ("SCHEMA_VALUE_NUMBERS", "MOJOLEARN_VALUE_NUMBERS"),
    ("SCHEMA_VALUE_ARRAY", "MOJOLEARN_VALUE_ARRAY"), ("SCHEMA_VALUE_DICT", "MOJOLEARN_VALUE_DICT"),
    ("SCHEMA_VALUE_ESTIMATOR", "MOJOLEARN_VALUE_ESTIMATOR"), ("SCHEMA_VALUE_ESTIMATOR_LIST", "MOJOLEARN_VALUE_ESTIMATOR_LIST"),
    ("SCHEMA_VALUE_DATETIMES", "MOJOLEARN_VALUE_DATETIMES"), ("SCHEMA_VALUE_CALLABLE", "MOJOLEARN_VALUE_CALLABLE"),
    ("SCHEMA_VALUE_BYTES", "MOJOLEARN_VALUE_BYTES"), ("SCHEMA_VALUE_TREE", "MOJOLEARN_VALUE_TREE"),
    ("CAPI_VALUE_INTEGERS", "MOJOLEARN_VALUE_INTEGERS"), ("CAPI_VALUE_TEXTS", "MOJOLEARN_VALUE_TEXTS"),
    ("CAPI_VALUE_TEXT_COLUMN", "MOJOLEARN_VALUE_TEXT_COLUMN"),  # lane w663 (task L2): a list of texts, one column
    ("CAPI_VALUE_LENT", "MOJOLEARN_VALUE_LENT"), ("CAPI_VALUE_STRIDED", "MOJOLEARN_VALUE_STRIDED"),
    ("CAPI_VALUE_BOOLS", "MOJOLEARN_VALUE_BOOLS"),
    ("TREE_LIST", "MOJOLEARN_TREE_LIST"), ("TREE_TUPLE", "MOJOLEARN_TREE_TUPLE"), ("TREE_DICT", "MOJOLEARN_TREE_DICT"),
    ("TREE_ARRAY", "MOJOLEARN_TREE_ARRAY"), ("TREE_BYTES", "MOJOLEARN_TREE_BYTES"), ("TREE_BIGINT", "MOJOLEARN_TREE_BIGINT"),
    ("TREE_RECORD", "MOJOLEARN_TREE_RECORD"), ("TREE_OTHER", "MOJOLEARN_TREE_OTHER"),
    ("TREE_TENSOR", "MOJOLEARN_TREE_TENSOR"),  # lane w885: a session's tensor inside a nested value
    ("TABLE_X", "MOJOLEARN_X_TABLE"), ("TABLE_WORDS", "MOJOLEARN_TABLE_WORDS"),
    ("TABLE_COLUMN_WORDS", "MOJOLEARN_COLUMN_WORDS"), ("TABLE_COLUMN_NUMBERS", "MOJOLEARN_COLUMN_NUMBERS"),
    ("TABLE_COLUMN_CELLS", "MOJOLEARN_COLUMN_CELLS"), ("TABLE_COLUMN_CODES", "MOJOLEARN_COLUMN_CODES"),
    ("TABLE_CELL_NONE", "MOJOLEARN_CELL_NONE"), ("TABLE_CELL_TEXT", "MOJOLEARN_CELL_TEXT"),
    ("MEMBER_LAYOUT_SPARSE", "MOJOLEARN_LAYOUT_SPARSE"), ("MEMBER_Y_MATRIX", "MOJOLEARN_LAYOUT_Y_MATRIX"),
    ("ADMIT_STRIDED_WORDS", "MOJOLEARN_STRIDED_WORDS"), ("MEMBER_LAYOUT_STRIDED", "MOJOLEARN_LAYOUT_STRIDED"),
    ("CAPI_NOTICED", "MOJOLEARN_NOTICED"), ("CAPI_CALL_KEEP_FORM", "MOJOLEARN_CALL_KEEP_FORM"),
    ("CAPI_SIZE_FIT_OUTPUT", "MOJOLEARN_SIZE_FIT_OUTPUT"), ("CAPI_ITEMS_REFUSE", "MOJOLEARN_ITEMS_REFUSE"),
    ("CAPI_COLS_ZERO_WIDTH", "MOJOLEARN_COLS_ZERO_WIDTH"), ("CAPI_DEVICE_DEFAULT", "MOJOLEARN_DEVICE_DEFAULT"),
    ("CAPI_STEPS_SHIFT", "MOJOLEARN_X_STEPS_SHIFT"), ("CAPI_PRESENT_NONE", "MOJOLEARN_PRESENT_NONE"),
    ("CAPI_RESULT_FIELD_WORDS", "MOJOLEARN_RESULT_FIELD_WORDS"), ("CAPI_RESULT_READ_WORDS", "MOJOLEARN_RESULT_READ_WORDS"),
    ("CAPI_TEXT_NA", "MOJOLEARN_TEXT_NA"),
    ("SCHEMA_INPUT_X", "MOJOLEARN_INPUT_X"), ("SCHEMA_INPUT_Y", "MOJOLEARN_INPUT_Y"),
    ("SCHEMA_INPUT_Y_CODES", "MOJOLEARN_INPUT_Y_CODES"), ("SCHEMA_INPUT_NO_X", "MOJOLEARN_INPUT_NO_X"),
    ("SCHEMA_INPUT_X3", "MOJOLEARN_INPUT_X3"), ("SCHEMA_OUTPUT_RESULT", "MOJOLEARN_OUTPUT_RESULT"),
    ("DEVICE_GPU", "MOJOLEARN_DEVICE_GPU"), ("DEVICE_CPU", "MOJOLEARN_DEVICE_CPU"),
    ("VENDOR_CPU", "MOJOLEARN_VENDOR_CPU"), ("VENDOR_METAL", "MOJOLEARN_VENDOR_METAL"),
    ("VENDOR_CUDA", "MOJOLEARN_VENDOR_CUDA"), ("VENDOR_HIP", "MOJOLEARN_VENDOR_HIP"),
    ("MODE_FAST", "MOJOLEARN_MODE_FAST"), ("MODE_IDENTICAL", "MOJOLEARN_MODE_IDENTICAL"),
    ("MEMBER_FAMILY_SEARCH", "MOJOLEARN_FAMILY_SEARCH"),
    ("NOTICE_CATEGORY_USER", "MOJOLEARN_NOTICE_CATEGORY_USER"),
    ("NOTICE_CATEGORY_RUNTIME", "MOJOLEARN_NOTICE_CATEGORY_RUNTIME"),
    ("NOTICE_CATEGORY_UNDEFINED_METRIC", "MOJOLEARN_NOTICE_CATEGORY_UNDEFINED_METRIC"),
    ("NOTICE_CATEGORY_DATA_CONVERSION", "MOJOLEARN_NOTICE_CATEGORY_DATA_CONVERSION"),
    ("NOTICE_CATEGORY_DEPRECATION", "MOJOLEARN_NOTICE_CATEGORY_DEPRECATION"),
    ("NOTICE_CATEGORY_COMPLEX", "MOJOLEARN_NOTICE_CATEGORY_COMPLEX"),
    ("NOTICE_CATEGORY_NUMERIC_SPEED", "MOJOLEARN_NOTICE_CATEGORY_NUMERIC_SPEED"),
    ("NOTICE_CATEGORY_FIT_FAILED", "MOJOLEARN_NOTICE_CATEGORY_FIT_FAILED"),
    # lane w641a: SciPy's OptimizeWarning (core/member_notice_text.mojo MEMBER_NOTICE_CATEGORY_OPTIMIZE)
    ("NOTICE_CATEGORY_OPTIMIZE", "MOJOLEARN_NOTICE_CATEGORY_OPTIMIZE"),
    # audit w656a: SciPy's ConstantInputWarning (MEMBER_NOTICE_CATEGORY_CONSTANT_INPUT: pearsonr of a constant input)
    ("NOTICE_CATEGORY_CONSTANT_INPUT", "MOJOLEARN_NOTICE_CATEGORY_CONSTANT_INPUT"),
    # lane w805: SciPy's NearConstantInputWarning (pearsonr of an input all near its mean)
    ("NOTICE_CATEGORY_NEAR_CONSTANT_INPUT", "MOJOLEARN_NOTICE_CATEGORY_NEAR_CONSTANT_INPUT"),
    ("NOTICE_CATEGORY_DEGENERATE_DATA", "MOJOLEARN_NOTICE_CATEGORY_DEGENERATE_DATA"),
    ("NOTICE_CATEGORY_EFFICIENCY", "MOJOLEARN_NOTICE_CATEGORY_EFFICIENCY"),
    # lane w1048: Python's FutureWarning (criterion='friedman_mse' of the tree and forest regressors)
    ("NOTICE_CATEGORY_FUTURE", "MOJOLEARN_NOTICE_CATEGORY_FUTURE"),
    # lane w1305: SciPy's own warnings of spsolve, the integrals, odeint, the filters and savemat
    ("NOTICE_CATEGORY_MATRIX_RANK", "MOJOLEARN_NOTICE_CATEGORY_MATRIX_RANK"),
    ("NOTICE_CATEGORY_INTEGRATION", "MOJOLEARN_NOTICE_CATEGORY_INTEGRATION"),
    ("NOTICE_CATEGORY_ODEINT", "MOJOLEARN_NOTICE_CATEGORY_ODEINT"),
    ("NOTICE_CATEGORY_BAD_COEFFICIENTS", "MOJOLEARN_NOTICE_CATEGORY_BAD_COEFFICIENTS"),
    ("NOTICE_CATEGORY_MAT_WRITE", "MOJOLEARN_NOTICE_CATEGORY_MAT_WRITE"),
    ("NOTICE_CATEGORY_WAV_FILE", "MOJOLEARN_NOTICE_CATEGORY_WAV_FILE"),
    # lane w687 (L4; ABI 17): the direct DLPack form (mojo_api/values.mojo DLPackTensor) and a RESULT's device field
    ("CAPI_LAYOUT_DLPACK", "MOJOLEARN_LAYOUT_DLPACK"), ("CAPI_DLPACK_VERSIONED", "MOJOLEARN_DLPACK_VERSIONED"),
    ("CAPI_DLPACK_READ_ONLY", "MOJOLEARN_DLPACK_READ_ONLY"),
    ("CAPI_LAYOUT_DEVICE", "MOJOLEARN_LAYOUT_DEVICE"), ("CAPI_ARRAY_INOUT", "MOJOLEARN_ARRAY_INOUT"),
    # lane w40-heavy-import: the capability bit the linked thread checks require, and the export walk's index flag
    ("CAPI_GIL_FREE", "MOJOLEARN_GIL_FREE"), ("CAPI_BLOCK_BY_INDEX", "MOJOLEARN_BLOCK_BY_INDEX"),
    # lane w41-audit: the two-state-calls capability bit (the linked core10_lock_kinds_check reads it in the mask)
    ("CAPI_STATE_LOCKED", "MOJOLEARN_STATE_LOCKED"),
    # lane w41-audit: the None NaN a schedule's config() answers (the linked parity_c_optim reads it)
    ("CAPI_NONE_NAN_BITS", "MOJOLEARN_NONE_NAN_BITS"),
    # audit w682d: describe's bit of a function that writes an array it is given (mojo_api/functions.mojo: the
    # read-only function_call refuses such a function, function_call_in_place borrows its arrays `mut`)
    ("CAPI_FUNCTION_WRITES_IN_PLACE", "MOJOLEARN_FUNCTION_WRITES_IN_PLACE"),
)
#: the header parameter types (rust_template.c_param's) as Mojo words: an int64_t and every pointer is an Int (a
#: pointer passed as its address), a double a Float64
_EXTERN_SCALARS = {"i64": "Int", "f64": "Float64"}


def _extern_param(name, ctype, where):
    """One C parameter as `name: MojoType` (a Mojo keyword name takes a trailing `_`)."""
    if ctype.startswith("*"):
        mtype = "Int"
    elif ctype in _EXTERN_SCALARS:
        mtype = _EXTERN_SCALARS[ctype]
    else:
        raise rust_template.TemplateError("%s: parameter %s of C type %s has no Mojo word" % (where, name, ctype))
    return ("%s_" % name if name in MOJO_RESERVED else name), mtype


def extern_text():
    """mojo_api/capi_extern.mojo from capi/mojolearn_core.h and capi/mojolearn_estimators.h: the EXTERN_WORDS as
    `comptime` words with the header's values, and per EXTERN_CALLS entry one `@always_inline` wrapper of
    `external_call` of the exported symbol (bound by the dynamic linker once, at load: no lookup per call). Generation
    stops in words when a named entry or #define is not in the headers, or a #define is not an integer."""
    functions, defines = {}, {}
    for path in (rust_template.CORE_H, rust_template.ESTIMATORS_H):
        found, words, _ = rust_template.parse_header(path)
        functions.update((name, params) for name, params, _ in found)
        defines.update((name, (form, value)) for form, name, value, _ in words)
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_core.h and capi/mojolearn_estimators.h;"
           " do not edit.",
           '"""THE MOJO ADAPTER\'S BINDING TO THE BUILT C LIBRARY (lane mojo-link-c): every C entry the Mojo API calls, as a',
           "thin wrapper of `external_call` of the symbol libmojolearn_core exports (the column's library the program links:",
           "src/mojo_api/LINKING.md), and every header word the Mojo API names, with the header's value. An int64_t and a",
           "pointer (its address) are Int words. The dynamic linker binds each symbol once, at load: a call is one direct",
           "call of the library's entry, nothing looked up per call. No module of the core is imported or compiled here.",
           "Regenerate with python3 tools/ops/gen_adapters.py --lang mojo.",
           '"""',
           "from std.ffi import external_call",
           ""]
    for word, define in EXTERN_WORDS:
        form, value = defines.get(define, (None, None))
        seen = {define}
        while form == "alias" and value not in seen:
            seen.add(value)
            form, value = defines.get(value, (None, None))
        # lane w41-audit: an unsigned hex word (MOJOLEARN_NONE_NAN_BITS) is taken when it fits an Int (below 2^63)
        if form not in ("int", "u64") or (form == "u64" and value >= 1 << 63):
            raise rust_template.TemplateError("mojo_template: %s (the adapter's %s) is no integer #define of the "
                                              "headers that fits an Int" % (define, word))
        out.append("comptime %s = %d  # %s" % (word, value, define))
    for name in EXTERN_CALLS:
        if name not in functions:
            raise rust_template.TemplateError("mojo_template: the Mojo adapter calls %s, which the headers do not "
                                              "declare" % name)
        params = [_extern_param(p, t, name) for p, t in functions[name]]
        out += ["", "", "@always_inline",
                "def %s(%s) -> Int:" % (name, ", ".join("%s: %s" % p for p in params)),
                '    return external_call["%s", Int](%s)' % (name, ", ".join(p for p, _ in params))]
    return "\n".join(out) + "\n"


#: ABI 12 (lane CORE-VERIFY): the Mojo adapter's verify (lane mojo-over-c: through the C entries mojolearn_verify_run /
#: _coverage, called in process, its RESULT read by mojo_api/capi_pack.mojo)
VERIFY_OUT = "src/mojo_api/verify_generated.mojo"
WORDS_OUT = "src/mojo_api/words_generated.mojo"


def words_text(stated):
    """src/mojo_api/words_generated.mojo: the manifest's words the hand-written Mojo adapter reads (mojo_api/values.mojo,
    mojo_api/member.mojo) instead of tables of its own: the vendor words (vendor_codes) and the operations that change
    no state (ops_keep_state). Imports nothing."""
    vendors = sorted(stated["vendor_codes"].items(), key=lambda kv: kv[1])
    keep = sorted(stated["op_codes"][k] for k in stated["ops_keep_state"])
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
           '"""The manifest\'s vendor and warning words and the operations that change no state, read by the Mojo '
           'adapter."""',
           "", "",
           "def vendor_word(code: Int) -> String:",
           '    """The word of vendor code `code` (the manifest\'s vendor_codes); "unknown" for a code it does not name."""']
    out += ["    if code == %d:\n        return String(%s)" % (code, json.dumps(word)) for word, code in vendors]
    out += ['    return String("unknown")', "", "",
            "@always_inline",
            "def op_keeps_state(operation: Int) -> Bool:",
            '    """True for an operation that changes no state of the model it is called on (the manifest\'s',
            '    ops_keep_state)."""',
            "    return %s" % " or ".join("operation == %d" % c for c in keep), "", "",
            "def category_word(code: Int) -> String:",
            '    """A notice category\'s Python warning class (the manifest\'s notice_categories, read from the core\'s own',
            '    lines); "Warning" for a code it does not name."""']
    out += ["    if code == %d:\n        return String(%s)" % (int(code), json.dumps(word))
            for word, code in sorted(stated["notice_categories"].items(), key=lambda kv: kv[1])]
    out += ['    return String("Warning")', ""]
    return "\n".join(out)


def verify_text(verify):
    """mojo_api/verify_generated.mojo: `verify(tamper)` and `verify_coverage()` from the manifest's "verify" tables: one
    call each (the C entries mojolearn_verify_run / mojolearn_verify_coverage, the report's RESULT read by name),
    one struct row per lane, the outcome and kind codes as the manifest's words. Nothing is compared or hashed here.
    "" for a manifest without the tables."""
    if not verify:
        return ""

    def words(table):
        ordered = sorted(table.items(), key=lambda kv: kv[1])
        if [code for _, code in ordered] != list(range(len(ordered))):
            raise ValueError("the manifest's verify words are not codes 0 .. n - 1: %s" % table)
        return "[%s]" % ", ".join("String(%s)" % mojo_string(w) for w, _ in ordered)

    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
           '"""THE CORE VERIFY FOR MOJO (ABI 12, lane CORE-VERIFY): `verify(tamper)` runs every lane of the core verify',
           "on the column of the linked core library through the C entry (mojolearn_verify_run, mojo_api/capi_extern.mojo)",
           "and answers one row per lane; `verify_coverage()` (mojolearn_verify_coverage) lists which",
           "estimators and functions it covers. The core compares and hashes; this reads the report's RESULT by name",
           "(mojo_api/capi_pack.mojo). THREADS: the core takes the process-wide lock for the whole run.",
           "Regenerate with python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py --lang mojo.",
           '"""',
           "from mojo_api.capi_extern import mojolearn_verify_run, mojolearn_verify_coverage, mojolearn_verify_find",
           "from mojo_api.capi_pack import capi_check, capi_handshake, result_text_bytes, result_i64, result_free, c_text",
           "from mojo_api.member import text_values", "",
           "comptime VERIFY_TAMPER = %d" % verify["tamper"],
           "#: the lane word of every verify test (the manifest's verify_all)",
           "comptime VERIFY_ALL = %d" % verify["all"], "", "",
           "def _verify_lane(test: String) raises -> Int:",
           '    """The lane of the verify test named `test` (mojolearn_verify_find: an unknown name is refused in the',
           "    core's words).\"\"\"",
           "    var name = c_text(test)",
           "    var lane = Array[Int64, 1](fill=Int64(0))",
           "    capi_check(mojolearn_verify_find(Int(name.unsafe_ptr()), Int(lane.unsafe_ptr())))",
           "    _ = len(name)  # (alive past the call)",
           "    return Int(lane[0])", "", "",
           "def _verify_texts(handle: Int, name: String) raises -> List[String]:",
           '    """A TEXT field of the report, split at its NULs."""',
           "    return text_values(result_text_bytes(handle, name))", "", "",
           "def _verify_ints(handle: Int, name: String) raises -> List[Int64]:",
           '    """An int64 field of the report (one copy by the core)."""',
           "    return result_i64(handle, name)", "", "",
           "def _verify_word(words: List[String], code: Int64) -> String:",
           "    if code >= 0 and Int(code) < len(words):",
           "        return words[Int(code)].copy()",
           '    return String("unknown")', ""]
    for func, struct, fields, coverage, doc in (
            ("verify", "VerifyRow", verify["report"], False,
             "Verify this library's bits: every estimator and function lane of the core's verify runs on its small "
             "fixture, and the core compares its digest with the one reference recorded for the lane (the same on "
             "every device in identical mode). With `tamper`, each lane's first input word is changed by one unit in "
             "its last place first. Only \"matched\" is a pass: an \"owed\" lane has no recorded reference yet, so it "
             "is not verified. `%s` names one lane to run (an estimator's class name or a function's path); empty "
             "runs every lane." % verify["test"]),
            ("verify_coverage", "VerifyCoverageRow", verify["coverage"], True,
             "Which estimators and functions the verify covers: one row per estimator and function, whether it has a "
             "verify lane, a fixture, a digest and a recorded reference, and why it has no lane.")):
        out += ["", "struct %s(Copyable, Movable):" % struct, '    """One row of `%s`."""' % func]
        for name, kind in fields:
            mtype = "String" if kind == "text" or name in ("kind", "outcome") else ("Bool" if coverage else "Int64")
            out.append("    var %s: %s" % (mojo_field(name), mtype))
        out += ["", "    def __init__(out self):"]
        for name, kind in fields:
            mtype = "String" if kind == "text" or name in ("kind", "outcome") else ("Bool" if coverage else "Int64")
            out.append("        self.%s = %s" % (mojo_field(name), {"String": 'String("")', "Bool": "False", "Int64": "Int64(0)"}[mtype]))
        out += ["", ""]
        if coverage:
            out += ["def %s() raises -> List[%s]:" % (func, struct), '    """%s"""' % doc,
                    "    var made = Array[Int64, 1](fill=Int64(0))",
                    "    capi_check(mojolearn_verify_coverage(Int(made.unsafe_ptr())))",
                    "    var handle = Int(made[0])"]
        else:
            test = verify["test"]
            out += ["def %s(tamper: Bool = False, %s: String = String(\"\")) raises -> List[%s]:" % (func, test, struct),
                    '    """%s"""' % doc,
                    "    capi_handshake()  # the C handshake: the linked library's ABI and schema, the core's setup",
                    "    var lane = Int(VERIFY_ALL) if %s.byte_length() == 0 else _verify_lane(%s)" % (test, test),
                    "    var made = Array[Int64, 1](fill=Int64(0))",
                    "    capi_check(mojolearn_verify_run(lane, VERIFY_TAMPER if tamper else 0, "
                    "Int(made.unsafe_ptr())))",
                    "    var handle = Int(made[0])"]
        out += ["    var outcomes: List[String] = %s" % words(verify["outcomes"]),
                "    var kinds: List[String] = %s" % words(verify["kinds"]),
                "    var rows = List[%s]()" % struct,
                "    try:"]
        first = None
        for k, (name, kind) in enumerate(fields):
            reader = "_verify_texts" if kind == "text" else "_verify_ints"
            out.append("        var c%d = %s(handle, String(%s))" % (k, reader, mojo_string(name)))
            if first is None:
                first = "c%d" % k
        out += ["        for i in range(len(%s)):  # small-loop(the report's rows)" % first,
                "            var row = %s()" % struct]
        for k, (name, kind) in enumerate(fields):
            if kind == "text":
                value = "c%d[i].copy() if i < len(c%d) else String(\"\")" % (k, k)
            elif name == "outcome":
                value = "_verify_word(outcomes, c%d[i] if i < len(c%d) else Int64(-1))" % (k, k)
            elif name == "kind":
                value = "_verify_word(kinds, c%d[i] if i < len(c%d) else Int64(-1))" % (k, k)
            elif coverage:
                value = "i < len(c%d) and c%d[i] != 0" % (k, k)
            else:
                value = "c%d[i] if i < len(c%d) else Int64(0)" % (k, k)
            out.append("            row.%s = %s" % (mojo_field(name), value))
        out += ["            rows.append(row^)",
                "    except error:",
                "        result_free(handle)",
                "        raise error^",
                "    result_free(handle)",
                "    return rows^", ""]
    return "\n".join(out) + "\n"


# ---- THE NAMES THIS TEMPLATE EMITS (lane adapter-names: tools/ops/check_adapter_names.py checks them)

_DEF = re.compile(r"^    def (\w+)\((.*)\)(?: raises)?(?: -> .*)?:$")
_SELF_ARGS = {"self", "mut self", "out self", "*"}


def _split_args(text):
    """The arguments of a def line's parentheses, split at the commas outside brackets."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def _defs(lines):
    """[(def name, [argument names])] of the `    def` lines of `lines` (a method's or an accessor's text)."""
    out = []
    for line in lines:
        hit = _DEF.match(line)
        if not hit:
            continue
        args = []
        for a in _split_args(hit.group(2)):
            if a in _SELF_ARGS:
                continue
            a = re.sub(r"^(var|mut|out|ref|owned|deinit) ", "", a)
            # (lane w664: a variadic argument, `*rest: MemberWords`, is named `rest`)
            args.append(a.split(":")[0].split("=")[0].strip().lstrip("*"))
        out.append((hit.group(1), args))
    return out


def _member_rows(scope, core, main, lines, kind):
    """The rows of one method's or accessor's text: its main name under `core`, every other def name it writes (the
    `_labels`, `_outputs`, `_count`, ... forms) under "<core> (<name>)", every argument by itself in its def's scope."""
    for name, args in _defs(lines):
        yield scope, kind, core if name == main else "%s (%s)" % (core, name), name
        for a in args:
            yield "def:%s.%s(%s)" % (scope, name, ", ".join(args)), "param", a, a


def identifiers(plans):
    """Every identifier the Mojo template writes from a manifest name (tools/ops/check_adapter_names.py): (scope,
    kind, core name, emitted) over the offer `render` uses, from the same naming functions (mojo_name, method_ident,
    fn_constant, constant_name). The structs and their methods, accessors and arguments are read off the generated def
    lines themselves, so a name that bypasses mojo_name is still checked; the runtime's fixed members (load, clone,
    digest, ...) are not rows: an overload of one by a generated method is the compiler's to judge."""
    plans = plan.plans_of(plans)
    estimators, _ = mojo_offered(plans)
    module = "module:" + OUT
    for e in [x for x in estimators if x["constructs"]]:
        cls, method = e["constructs"]
        yield "struct:" + cls, "method", method, mojo_name(method, "method")
    records = {}
    for e in [x for x in estimators if not x["constructs"]]:
        sname = mojo_name(e["name"], "estimator")
        yield module, "estimator", e["name"], sname
        scope = "struct:" + e["name"]
        for _, args in _defs(init_text(e)):
            for a in args:
                yield "def:%s.__init__" % scope, "param", a, a
        attrs = {a["name"]: a for a in e["attributes"]}
        fit_params = next((m.get("params", []) for m in e["methods"] if m["name"] == "fit"), [])
        for m in e["offered_methods"]:
            mname = method_ident(m)
            # (lane mojo-fit-result: a result fit's text as render writes it)
            m_text, _ = result_fit_plan(dict(m, name=mname, estimator_name=e["name"]), attrs, records)
            lines = method_text(m_text, fit_params, tables=bool(e.get("text_x")))
            # (audit matlab-mojo: each row under the method's CORE name, so two core methods of one Python name
            # (`forward` / `forward_tensor`) that would give one Mojo name are a collision the check reports; keyed by
            # the public name they were one core name and passed)
            for row in _member_rows(scope, m["name"], mname, lines, "method"):
                yield row
            if m["sparse_output"] in ("same", "csr") and m["call_form"] != "admit":
                yield scope, "method", "%s (%s_sparse)" % (m["public"], mname), mname + "_sparse"
            if m["csr_answer"] and m["call_form"] != "admit":
                yield scope, "method", "%s (%s_csr)" % (m["public"], mname), mname + "_csr"
        for m in e.get("named_methods", []):
            for row in _member_rows(scope, m["name"], method_ident(m), named_method_text(m), "method"):
                yield row
        for m, window, total, chunk in e.get("iterated_methods", []):
            # (audit matlab-mojo: the lazy forms are struct members too; they had no rows)
            for row in _member_rows(scope, m["name"], method_ident(m), iterated_method_text(m, window, total, chunk),
                                    "method"):
                yield row
        for m in e.get("admit_methods", []):
            name = method_ident(m)
            for row in _member_rows(scope, m["name"], "_" + name if m["hidden"] else name, admit_method_text(m),
                                    "method"):
                yield row
        for a in e["offered_attributes"]:
            if a["compose_given"]:
                c = a["compose"]
                cls = mojo_name(c["class"] or a["name"], "type")
                try:
                    read = record_fields([(k, ("attr", v)) for k, v in c["fields"]] +
                                         [(k, ("param", v)) for k, v in c["params"]], attrs)
                    record_struct_text(records, cls, read)
                except ValueError:
                    continue
                yield scope, "attribute", a["name"], mojo_name(a["name"], "attribute")
                continue
            name = mojo_name(a["name"], "attribute")
            for row in _member_rows(scope, a["name"], name, attribute_lines(a), "attribute"):
                yield row
    for cls, (key, _) in records.items():
        yield module, "type", cls, cls
        for field, _ in key:
            yield "struct:" + cls, "field", field, field
    fmodule = "module:" + FUNCTIONS_OUT
    # lane w656 (T9): each frozen distribution's struct (`frozen_text`)
    for module in plan.frozen_modules([f for f in plans["functions"] if not f.get("c_pending")]):
        yield "module:" + FROZEN_OUT, "type", module + ".frozen", frozen_struct(module)
    # lane w779: each object that holds a fit (`objects_text`)
    for o in plan.objects([f for f in plans["functions"] if not f.get("c_pending")]):
        yield "module:" + OBJECTS_OUT, "function" if o["same_name"] else "type", "%s.%s" % (o["module"], o["name"]), mojo_name(
            o["name"], "object")
    bodies = plan.method_bodies(f for f in plans["functions"] if not f.get("c_pending"))
    for f in plans["functions"]:
        if f.get("c_pending"):
            continue
        if f["path"] in bodies:
            yield "module:" + OBJECTS_OUT, "constant", f["path"], body_constant(f["path"])
            continue
        yield fmodule, "constant", f["path"], fn_constant(f["path"])
        for line in function_forms_lines(f):
            hit = re.match(r"^comptime (\w+) = ", line)
            if hit:
                yield fmodule, "constant", "%s (%s)" % (f["path"], hit.group(1)), hit.group(1)
    for c in plans["constants"]:
        # (lane w620c: a table constant is the function of the same name, mojo_table_constant_lines)
        yield fmodule, "constant", c["full"], constant_name(c)
    if plans.get("verify"):
        for struct, fields in (("VerifyRow", plans["verify"]["report"]), ("VerifyCoverageRow",
                                                                          plans["verify"]["coverage"])):
            for name, _ in fields:
                yield "struct:" + struct, "field", name, mojo_field(name)
