# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the Julia template (tools/ops/adapter_templates/julia_template.py) for the manifest keys of lane
W2-GEN (capi/mojolearn_api.json ABI 11): a tiny manifest dict per capability, the template's render or helpers called,
the generated text checked for its form. No Julia, no build, no core.

    python3 -m pytest -q tools/tests/test_gen_template_julia.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import julia_template as jt  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_facts  # noqa: E402

PKG = "julia/Mojolearn.jl/"


def method(name, inputs=("X",), form="rows", op="PREDICT", outputs=None, **kw):
    shapes = {"X": "[n,d]", "y": "[n]", "exog": "[n,e]", "lengths": "[s]"}
    m = {"name": name, "op": op, "params": [],
         "inputs": [{"name": i, "shape": shapes.get(i, "[n]")} for i in inputs],
         "positional": [i for i in inputs if i in ("X", "y")],
         "output": {"form": form, "dtype": "F32", "shape": "[n]", "role": "values"},
         "outputs": outputs if outputs is not None else [{"name": name, "kind": "rows"}]}
    m.update(kw)
    return m


def fit(**kw):
    return method("fit", ("X", "y"), form="self", op="FIT", outputs=[], **kw)


def estimator(name="Est", methods=None, params=None, attributes=None, **kw):
    e = {"name": name, "doc": "An estimator.", "role": "regressor", "family": "LINEAR", "routed": True,
         "devices": ["cpu"], "modes": ["identical"],
         "params": params or [{"name": "alpha", "doc": "A number.", "value": "float", "default": 1.0,
                               "keyword_only": False}],
         "methods": methods if methods is not None else [fit(), method("predict")],
         "attributes": attributes or [{"name": "coef_", "shape": "[d]", "rank": 1}]}
    e.update(kw)
    for a in e["attributes"]:
        # every manifest attribute has a doc (gen_member_schema.py check_attribute: "no doc" is refused); the
        # template's docstring prints it
        a.setdefault("doc", "An attribute.")
    return e


def manifest(estimators, functions=None, **kw):
    m = {"schema_hash": 7, "abi_version": 11, "package_version": "0.9.2",
         # (every word src/runtime.jl reads by name: render's runtime_names_check fails a manifest without one)
         "value_kinds": {"None": 0, "int": 1, "float": 2, "array": 6, "integers": 11, "texts": 12, "bool": 3,
                         "str": 4, "tuple": 5, "list": 5, "dict": 7, "estimator": 8, "estimator_list": 9,
                         "text_column": 19},  # (lane w663: MOJOLEARN_VALUE_TEXT_COLUMN, read by src/runtime.jl)
         # (_INPUT.X: the runtime's keyword-only X, b167bce6fc; capi MOJOLEARN_INPUT_X 1, MOJOLEARN_INPUT_Y 2)
         "value_flags": {"lent": 256, "strided": 64}, "inputs": {"X": 1, "y": 2, "sparse": 4096},
         "outputs": {"rows": 0, "result": 3, "scalar": 2}, "roles": {"values": 0},
         "estimator_list_words": {"drop": -1, "passthrough": -2}, "classes_labels": -1,
         "estimators": estimators, "functions": functions or [], "constants": []}
    m.update(kw)
    return manifest_facts.with_facts(m)  # the core's facts every render requires (plan.MANIFEST_FACTS)


def render(man, conformance=None, function_conformance=None):
    conf = conformance or {"schema_hash": 7, "fixture": {"rows": 1, "cols": 1, "x": [0.0], "y": [0.0],
                                                         "y_codes": [0]}, "estimators": []}
    return jt.render(man, conf, function_conformance)


def estimators_text(man):
    return render(man)[PKG + "src/estimators_generated.jl"]


def test_constants_lent_version_abi():
    text = render(manifest([estimator()]))[PKG + "src/constants_generated.jl"]
    assert "const _ABI_VERSION = 11" in text
    assert "const _VALUE_LENT = Int64(256)" in text
    assert 'const _PACKAGE_VERSION = "0.9.2"' in text
    # lane fix-julia-r: the STRIDED flag src/runtime.jl ors into a described value's kind is generated from the
    # manifest (it was read and defined nowhere: UndefVarError at every construction); a manifest without the flags
    # fails generation instead of a package that cannot construct (before: LENT 0 was written for it)
    assert "const _VALUE_STRIDED = Int64(64)" in text
    old = manifest([estimator()])
    del old["value_flags"]
    try:
        render(old)
    except KeyError:
        pass
    else:
        raise AssertionError("a manifest without value_flags rendered")


def test_two_core_methods_of_one_julia_name_fail_generation_and_public_taken_keeps_core_name():
    # lane fix-julia-r: Conv2d's forward (arrays) and forward_tensor (python_name forward, a tape tensor id) were both
    # `forward(model::Conv2d, args...)`: precompilation refused the module. The second keeps its core name
    tensor = method("forward_tensor", op="TRANSFORM", python_name="forward")
    text = estimators_text(manifest([estimator(methods=[fit(), method("forward", op="TRANSFORM"), tensor])]))
    assert "forward_tensor(model::" in text or "Symbol(\"forward_tensor\")" in text
    plans = jt.plan.build_plans(manifest([estimator(methods=[fit(), method("forward", op="TRANSFORM"), tensor])]))
    offered, _ = jt.julia_offered(plans)
    names = [jt.method_name(m) for m in offered[0]["offered_methods"] if not m.get("julia_hidden")]
    assert names.count("forward") == 1 and "forward_tensor" in names
    # (audit) two core methods that would take one Julia generic on one type fail GENERATION, naming both
    a = method("score_a", python_name="score_both")
    b = method("score_b", python_name="score_both")
    try:
        render(manifest([estimator(methods=[fit(), a, b])]))
    except ValueError as why:
        assert "score_a" in str(why) and "score_b" in str(why)
    else:
        raise AssertionError("two core methods of one Julia generic rendered")


def test_no_generic_of_table_with_the_member_case_runner_gone():
    # (2026-12-14: `_GENERIC_OF` served only test/member_cases.jl, deleted with the Julia end-to-end suite)
    run = fit(python_name="run")
    text = estimators_text(manifest([estimator(methods=[run, method("predict")])]))
    assert "_GENERIC_OF" not in text


def test_runtime_names_check_fails_a_name_the_package_does_not_define():
    # (audit) src/runtime.jl read _VALUE_STRIDED and nothing defined it (UndefVarError at every construction): every
    # constant-like name of the runtime's code, and every manifest-table word it reads, must exist, or generation fails
    man = manifest([estimator()])
    plans = jt.plan.build_plans(man)
    files = render(man)
    runtime = {"src/runtime.jl": 'f(x) = x | _VALUE_STRIDED | _VALUE.array  # _NOT_CODE in a comment\n"_NOR_IN_TEXT"\n'}
    jt.runtime_names_check(plans, files, runtime)
    for bad, word in (("g(x) = x | _VALUE_UNDEFINED_WORD\n", "_VALUE_UNDEFINED_WORD"),
                      ("g(x) = _OUTPUT.no_such_output\n", "no_such_output"),
                      ("const _VALUE_STR = Int64(99)\n", "_VALUE_STR")):
        try:
            jt.runtime_names_check(plans, files, {"src/runtime.jl": bad})
        except ValueError as why:
            assert word in str(why), why
        else:
            raise AssertionError("runtime text %r passed" % bad)


def test_model_fields_carry_lent_and_no_estimator_name_list():
    assert "lent" in jt.MODEL_FIELDS
    text = estimators_text(manifest([estimator()]))
    assert "_ESTIMATOR_NAMES" not in text
    assert ":lent" in text


def test_plain_estimators_are_one_table_defined_by_one_loop():
    # lane thin-g2 (adapters-dedup PLAN Layer 2): the plain estimator is a row; its const, docstring, constructor,
    # traits, export and plain methods are made by src/runtime.jl `_define_estimators`, the slots stay written out
    text = estimators_text(manifest([estimator()]))
    assert "const _ESTIMATOR_ROWS = Any[" in text and "_define_estimators(_ESTIMATOR_ROWS, _KW_DOCS)" in text
    # (lane thin4-g2, docs once: the row's docstring is (head, places in _KW_DOCS, tail); its keyword lines once)
    assert '    (Estimator{:Est}, Symbol("Est"), ("    Est(; alpha)\\n\\nAn estimator.' in text
    assert "const _KW_DOCS = String[" in text and '\\n# Keywords\\n", (1,), "\\n\\n# Methods\\n' in text
    assert '((Symbol("alpha"), "alpha", false),), (Symbol("coef_"),), ("fit", "predict"), (' in text
    assert '(Symbol("fit!"), Symbol("_M_Est_fit"), 1, true, ' in text
    assert 'const _M_Est_predict = _Method("Est", "predict", :one)' in text
    assert "const Est = " not in text and "export Est\n" not in text and "_param_names(::Type{" not in text
    assert text.index("_define_estimators(_ESTIMATOR_ROWS, _KW_DOCS)") < text.index("const _M_Est_fit")
    runtime = (ROOT / PKG / "src" / "runtime.jl").read_text(encoding="utf-8")
    for made in ("const $J = $T", "_construct($T, $given, kwargs)", "_param_names(::Type{$T}) = $names",
                 "Expr(:export, J)", ":(@doc $doc $J)", "fit ? :_fit! : :_apply"):
        assert made in runtime, made


def test_result_form_outputs_positions():
    kn = method("kneighbors", outputs=[{"name": "distances", "kind": "rows"},
                                       {"name": "indices", "kind": "rows", "positions": True}])
    text = estimators_text(manifest([estimator(methods=[fit(), kn])]))
    # (lane thin8-g2: no `outputs` order: the core keeps a RESULT's fields in the output order)
    assert 'const _M_Est_kneighbors = _Method("Est", "kneighbors", :one; call = :result)' in text
    assert "outputs = String" not in text
    # thin6-g2 (decided item 4): no positions list on a method (the core writes them in Julia's base, "none" -1)
    assert "positions = String" not in text
    # (lane thin-g2, Layer 2: a plain method is its entry of the estimator table; src/runtime.jl `_define_estimators`
    # defines `kneighbors(model::Est, X; kwargs...) = _apply(model, _M_Est_kneighbors, X, nothing, nothing, kwargs)`)
    assert '(Symbol("kneighbors"), Symbol("_M_Est_kneighbors"), 1, false, false, false, false, false)' in text
    assert "kneighbors(model::Est" not in text


def test_names_form_and_x_less_result():
    names = method("get_feature_names_out", inputs=(), op="NAMES", form="result")
    sample = method("sample", inputs=())
    text = estimators_text(manifest([estimator(methods=[fit(), names, sample])]))
    assert "_Method(\"Est\", \"get_feature_names_out\", :none; call = :names" in text
    assert "_Method(\"Est\", \"sample\", :one; call = :result" in text


def test_fit_without_x_keeps_fit_path():
    ft = method("fit_transform", inputs=("y",), op="FIT")
    assert jt.julia_call(ft) == ":core"
    two = method("fit_transform", op="FIT", outputs=[{"name": "a", "kind": "rows"}, {"name": "b", "kind": "rows"}])
    assert jt.julia_call(two) == ":result"
    assert jt.julia_method_reason(two) is None


def test_keyword_inputs_and_position_params():
    m = method("predict", inputs=("X", "exog", "lengths"),
               params=[{"name": "node", "value": "int", "positions": True}])
    assert jt.julia_method_reason(m) is None
    assert 'position_params = String["node"]' in ", ".join(jt.slot_keywords({"name": "Est"}, m))


def test_public_name_positional_keywords_and_result_object():
    run = fit(python_name="run", python_positional=["rng_key"],
              result_object={"class": "DecomposeResult", "attributes": ["observed", "trend"]})
    text = estimators_text(manifest([estimator(methods=[run, method("predict")])]))
    assert "function run! end" in text
    # (lane adopt-jl-lean, core-forms B2: the fit's RESULT is the result object, src/runtime.jl `_fit!`: no wrap)
    assert ("run!(model::Est, X, y = nothing, rng_key = _UNSET; kwargs...) = "
            "_fit!(model, _M_Est_fit, X, y, nothing, _with_positional(kwargs, (rng_key = rng_key,)))") in text
    assert "_result_object(" not in text
    assert 'result_object = String["observed", "trend"]' in text


def test_dense_attribute_read_in_one_copy():
    """audit adopt-jl-lean: a plain numeric array attribute is answered (:dense, its read dtype) at generation (src/
    runtime.jl `_dense`: one copy into the Julia Array); a text or container attribute is not (the core's present)."""
    attrs = [{"name": "coef_", "shape": "[d]", "rank": 1, "dtype": "F32"},
             {"name": "labels_", "shape": "[n]", "rank": 1, "dtype": "I32", "as": "I64"},
             {"name": "names_", "shape": "[k]", "rank": 1, "dtype": "text"},
             {"name": "n_iter_", "shape": "scalar", "rank": 0, "dtype": "I64"}]
    text = estimators_text(manifest([estimator(attributes=attrs)]))
    assert '"coef_" => (:dense, _DTYPE_F32)' in text and '"labels_" => (:dense, _DTYPE_I64)' in text
    assert '"names_" => (:dense' not in text and '"n_iter_" => (:dense' not in text


def test_grid_candidates_mark_the_slot():
    """lane adopt-jl-lean (core-forms B3): a method the manifest marks "grid_candidates" reads its RESULT as the
    candidates' values (src/runtime.jl `_candidates`): its slot says grid = true; no other slot does."""
    grid = method("__getitem__", op="TRANSFORM", grid_candidates="one")
    assert "grid = true" in jt.slot_keywords({"name": "Est"}, grid)
    assert "grid = true" not in jt.slot_keywords({"name": "Est"}, method("predict"))


def test_positional_keywords_after_the_head_are_offered():
    """lane thin5-g2 (D4): a positional order whose names after the head (X, y) are Python's positional KEYWORDS (a
    splitter's split(X, y=None, groups=None)) is offered: the keyword by name or, by feature 16, as an optional
    positional after the data arguments (Base.split extended for the estimator's type). An order putting X after another
    name, or naming an input's alias, stays refused in the head rule's words."""
    groups = [{"name": "groups", "value": "array|None", "default": None}]
    split = method("split", inputs=("X", "y"), op="TRANSFORM", positional=["X", "y", "groups"],
                   python_positional=["groups"], params=groups)
    assert jt.keyword_tail(jt.plan.method_of(split))
    assert jt.julia_method_reason(split) is None
    text = estimators_text(manifest([estimator(methods=[fit(), split])]))
    assert "Base.split(model::Est, X, y = nothing, groups = _UNSET; kwargs...)" in text
    late_x = method("forecast", inputs=("y", "X"), positional=["y", "h", "X"], python_positional=["h"],
                    params=[{"name": "h", "value": "int"}])
    assert not jt.keyword_tail(jt.plan.method_of(late_x))
    # thin6-g2: an order putting X after another name is offered in Python's order (`python_order`); a name that is
    # neither an input, a keyword, an unused name nor a declared alias stays refused in the head rule's words
    assert jt.python_order(jt.plan.method_of(late_x)) == [("y", "data"), ("h", "keyword"), ("X", "data")]
    alias = method("transform", inputs=("X", "y"), positional=["X", "y", "Y"])
    assert not jt.keyword_tail(jt.plan.method_of(alias)) and jt.python_order(jt.plan.method_of(alias)) is None
    assert "where the Julia rule has a keyword" in jt.julia_method_reason(alias)


def test_python_order_methods_are_offered():
    """thin6-g2 (the 17 head refusals thin5-g2 left): a forecaster's fit(y, X=None) with X unused, PLS's fit(X, y=None,
    Y=None) with Y y's alias, and an order putting y after another input (IPWEstimator.fit(X, treatment, y, p)) are
    offered with Julia's positional arguments in Python's order."""
    forecaster = method("fit", inputs=("y",), form="self", op="FIT", outputs=[], positional=["y", "X"], unused=["X"])
    assert jt.julia_method_reason(forecaster) is None
    pls = method("fit", inputs=("X", "y"), form="self", op="FIT", outputs=[], positional=["X", "y", "Y"],
                 python_input_alias={"Y": "y"})
    pls["inputs"][1]["optional"] = True
    assert jt.julia_method_reason(pls) is None
    ipw = method("fit", inputs=("X", "treatment", "y"), form="self", op="FIT", outputs=[],
                 positional=["X", "treatment", "y", "p"], python_positional=["p"],
                 params=[{"name": "p", "value": "array|None", "default": None}])
    assert jt.python_order(jt.plan.method_of(ipw)) == [("X", "data"), ("treatment", "input"), ("y", "data"),
                                                 ("p", "keyword")]
    text = estimators_text(manifest([estimator(methods=[forecaster, method("predict")]),
                                     estimator(name="Pls", methods=[pls, method("predict")])]))
    assert "fit!(model::Est, y, X = nothing; kwargs...) = _fit!(model, _M_Est_fit, nothing, y, nothing, kwargs)" in text
    assert ("fit!(model::Pls, X, y = nothing, Y = nothing; kwargs...) = _fit!(model, _M_Pls_fit, X, "
            "(y === nothing ? Y : y), nothing, kwargs)") in text


def test_self_from_a_non_fit_and_rows_of_three_are_offered():
    """thin6-g2b (the 99 of the 393 old head refusals still refused by another rule): the model from an operation that
    is not a fit is `_apply`'s :self call; a rows output of three axes ([n,t,f]) is written at the core's rank. A rows
    output of four axes stays refused."""
    add = method("add", inputs=(), form="self", op="TRANSFORM", outputs=[])
    assert jt.julia_method_reason(add) is None
    assert jt.julia_call(add) == ":self"
    text = estimators_text(manifest([estimator(methods=[fit(), method("predict"), add])]))
    assert "call = :self" in text
    forward = method("forward", op="TRANSFORM")
    forward["output"]["shape"] = "[n,t,f]"
    assert jt.julia_method_reason(forward) is None
    four = method("forward", op="TRANSFORM")
    four["output"]["shape"] = "[n,t,f,g]"
    assert "the runtime writes a vector or a matrix" in jt.julia_method_reason(four)


def test_one_number_from_a_non_score_is_the_scalar_call():
    """lane w660 (method parity, docs/plans/method_parity_2026-12-23.tsv row 37; was LEFT "one number from an operation
    that is not SCORE"): a tree's get_depth (no X, one number, op PREDICT) is offered as `_apply`'s :scalar call (src/
    runtime.jl `_one_number`: the RESULT's one field, else the value word). A SCORE keeps :core (its value word, no
    RESULT asked): its slot carries no call keyword, as before."""
    depth = method("get_depth", inputs=(), form="scalar")
    assert jt.julia_method_reason(depth) is None
    assert jt.julia_call(depth) == ":scalar"
    score = method("score", inputs=("X", "y"), form="scalar", op="SCORE")
    assert jt.julia_method_reason(score) is None
    assert jt.julia_call(score) == ":core"
    text = estimators_text(manifest([estimator(methods=[fit(), method("predict"), depth, score])]))
    assert 'const _M_Est_get_depth = _Method("Est", "get_depth", :none; call = :scalar)' in text
    assert 'const _M_Est_score = _Method("Est", "score", :none)' in text
    assert "one number from an operation that is not SCORE" not in text
    runtime = (ROOT / PKG / "src" / "runtime.jl").read_text(encoding="utf-8")
    assert "elseif s.call === :scalar" in runtime and "function _one_number(got, value::Float64, dtype::Int64)" in runtime
    # audit w660a: a rows output of dtype C64 (RealSHT.__call__) is the presented form (`_form_x_array`, ComplexF32);
    # another dtype with no Julia array form stays left in the buffer rule's words
    c64 = method("transform")
    c64["output"] = dict(c64["output"], dtype="C64")
    assert jt.julia_method_reason(c64) is None
    bf16 = method("transform")
    bf16["output"] = dict(bf16["output"], dtype="BF16")
    assert "an output of dtype BF16 has no Julia array form here" in (jt.julia_method_reason(bf16) or "")
    # audit w660a: a NON-FIT method's y of class codes (LabelEncoder.inverse_transform) is passed as given, as Go passes
    # it; a fit's stays left (the runtime passes labels to a fit)
    codes_y = {"name": "y", "shape": "[n]", "class_codes": True, "labels": False}
    inverse = method("inverse_transform", inputs=(), op="TRANSFORM")
    inverse["inputs"], inverse["positional"] = [codes_y], ["y"]
    assert jt.julia_method_reason(inverse) is None
    coded_fit = fit()
    coded_fit["inputs"] = [{"name": "X", "shape": "[n,d]"}, codes_y]
    assert "its y is class codes" in (jt.julia_method_reason(coded_fit) or "")


def test_attributes_none_positions_compose_model_file():
    attrs = [{"name": "coef_", "shape": "[d]", "rank": 1}, {"name": "best_", "none": True, "shape": ""},
             {"name": "support_", "shape": "[k]", "rank": 1, "positions": True},
             {"name": "monitor_", "shape": "", "compose": {"class": "Monitor", "fields": {"n_iter": "n_iter_"},
                                                          "params": {"tol": "tol"}}}]
    params = [{"name": "cats", "doc": "Columns.", "value": "array|None", "default": None, "keyword_only": False,
               "positions": True}]
    text = estimators_text(manifest([estimator(attributes=attrs, params=params, model_file=False)]))
    # ABI 14 (lane adapters2): no attribute table: the core presents every attribute (attribute_form)
    assert "_A_Est" not in text and "_attributes(" not in text
    assert "_positions(::Type" not in text  # thin6-g2: attributes of positions are read as the core writes them
    assert '_position_params(::Type{Estimator{:Est}}) = ("cats",)' in text
    # (lane adopt-jl-lean, core-forms B1: the composed attribute is ONE present read; its field table is not generated)
    assert '"monitor_" => (Pair{Symbol,String}' not in text
    assert "_model_file(" not in text  # thin6-g2: the core refuses a model file of the class, in its words


def test_result_attribute_is_offered_through_the_one_present_read():
    # lane w646 (method parity): a RESULT attribute is offered (read by `attribute` / getproperty through runtime.jl
    # `_present`, as every attribute); it was LEFT ("no Julia reader of its fields here yet")
    # (lane w646b audit: an existing plain attribute beside it keeps its place: the new branch takes only what was LEFT)
    attrs = [{"name": "cv_results_", "result": True, "dtype": "F64", "rank": 0, "shape": "scalar", "doc": "C."},
             {"name": "coef_", "dtype": "F64", "rank": 1, "shape": "[k]", "doc": "W."}]
    text = estimators_text(manifest([estimator(attributes=attrs)]))
    # (both names are in the estimator's row of the generated table; the lane guessed an `_attribute_names` method)
    assert 'Symbol("cv_results_")' in text and 'Symbol("coef_")' in text
    assert "no Julia reader of its fields" not in text


def test_a_class_close_extends_base_close_for_its_type_and_still_frees():
    # lane w646 (method parity; was LEFT "Base.close is the runtime's for every model"): Python's close() is
    # Base.close of THIS type, the core's close then the runtime's free (`_close_with!`); no package generic `close`
    cl = method("close", (), form="self", op="TRANSFORM", outputs=[])
    text = estimators_text(manifest([estimator(methods=[fit(), cl])]))
    assert "Base.close(model::Est) = _close_with!(() -> " in text
    assert "Julia: Base.close is the runtime's" not in text
    assert "\nfunction close(" not in text


def test_contains_protocol_is_base_in():
    # lane w646 (method parity; was LEFT "protocol contains has no Julia form"): `key in model`
    params = [{"name": "name", "value": "str", "default": None, "keyword_only": False, "required": True}]
    ct = method("__contains__", (), form="scalar", protocol="contains", params=params,
                outputs=[{"name": "found", "kind": "int", "dtype": "I64"}])
    text = estimators_text(manifest([estimator(methods=[fit(), ct])]))
    assert "Base.in(key, model::Est) = !iszero(" in text
    assert "protocol contains has no Julia form" not in text


def test_call_protocol_and_construct_input():
    call = method("__call__", form="result", protocol="call")
    e = estimator(name="WaveletPacket", construct_input="data", methods=[fit(), call])
    text = estimators_text(manifest([e]))
    assert ("(model::WaveletPacket)(X = nothing; kwargs...) = _apply(model, _M_WaveletPacket___call__, X, nothing, "
            "nothing, kwargs)") in text
    # ABI 14 (lane adapters2, core-state row 28): the state and its fit on the data in ONE construction call
    assert ("(::Type{Estimator{:WaveletPacket}})(data; alpha = _UNSET, kwargs...) = _construct("
            "Estimator{:WaveletPacket}, (alpha = alpha,), kwargs; x = data, fits = true)") in text
    assert "function fit! end" not in text           # no fit! of its own


def test_function_slot_lists_positions_out():
    f = {"path": "signal.stack", "module": "signal", "name": "stack", "doc": "Stacks.",
         "signature": [{"name": "arrays", "array": True, "keyword_only": False},
                       {"name": "out", "array": False, "keyword_only": True}],
         "arrays": [{"name": "arrays", "dtypes": ["F64", "BF16"], "optional": False, "list": True, "named": True},
                    {"name": "lengths", "dtypes": ["I64"], "optional": False, "part_of": "arrays"}],
         "params": [{"name": "out", "doc": "Out.", "value": "array|None", "default": None, "dst_of": "stacked"}],
         "outputs": [{"name": "stacked", "kind": "array"}, {"name": "order", "kind": "array", "positions": True}]}
    text = render(manifest([estimator()], functions=[f]))[PKG + "src/functions_generated.jl"]
    assert 'const _F_signal_stack = _Function("signal.stack"; ' in text
    assert ('lists = String["arrays"], named = String["arrays"], positions = String["order"], '
            'dst_of = Dict{String,String}("out" => "stacked")') in text
    assert "stack(arrays; out = nothing, kwargs...) = Mojolearn._function_call(Mojolearn._F_signal_stack, " \
           "(arrays = arrays,), (out = out,), kwargs)" in text
    # audit-w2-gen (d5eca13fb8): a BF16 array is passed (Core.BFloat16 / BFloat16s; src/runtime.jl _is_bf16), not LEFT;
    # a BF16 CASE array is still LEFT (function_cases_jl, test_function_cases_new_forms_never_raise)
    assert "LEFT: a C-only part of arrays" in text and "LEFT: BF16" not in text


def test_no_generated_conformance_file():
    # no case file is generated (2026-12-14: the Julia end-to-end suite that read the case file is deleted); the forms
    # test's typed entries are
    files = render(manifest([estimator()]))
    assert "julia/Mojolearn.jl/test/stub_forms_typed.jl" in files
    assert not any(name.endswith("conformance_generated.jl") for name in files)
    assert not hasattr(jt, "conformance_jl") and not hasattr(jt, "function_cases_jl")


def test_x_table_slot_and_doc():
    """lane forms-c (plan TABLE_FORM): an estimator whose family reads text columns (text_x: GBDT) says so in its
    docstring, another one names a table of numbers. Lane del-g2 (core12): no slot carries `x_table` (a table X is
    always sent; the core refuses it for a method that takes X as an array)."""
    given = method("embed", x_dtype="given")
    text = estimators_text(manifest([estimator(methods=[fit(), method("predict"), given])]))
    assert 'const _M_Est_fit = _Method("Est", "fit", :none)' in text
    assert 'const _M_Est_predict = _Method("Est", "predict", :one)' in text
    assert "x_table" not in text
    embed = next(line for line in text.splitlines() if line.startswith("const _M_Est_embed"))
    # lane last-g2: no slot carries the X dtype (every X is described; the core reads the method's dtypes)
    assert "x_dtype" not in embed
    assert "table of number columns" in text and "cat_features" not in text
    assert "x_table" not in ", ".join(jt.slot_keywords({"name": "Est"}, method("sample", inputs=())))
    gbdt = estimators_text(manifest([estimator(name="Gb", family="GBDT")]))
    assert "CategoricalArrays" in gbdt and "cat_features" in gbdt


def test_x_form_slot():
    """lane behind-c-b (E2, mojolearn_member_call_form): no method slot carries `xform` any more (was lane thin5-g2's
    `xform = true` for a method stating an x form): the core answers every call's form in X's terms from the call's own
    arguments, so the runtime asks one entry and chooses nothing by the method's x form."""
    for key in ("x_vector_row", "x_vector_column", "x_any_rank", "x_lead_rows"):
        assert "xform" not in jt.slot_keywords({"name": "Est"}, method("pdf", **{key: True})), key
    assert "xform" not in jt.slot_keywords({"name": "Est"}, method("pdf"))
    runtime = (ROOT / PKG / "src" / "runtime.jl").read_text()
    assert ":mojolearn_member_call_form => _fp_member_call_form" in runtime
    assert "_fp_member_output_form_x" not in runtime and "s.xform" not in runtime


def test_never_raises_on_sparse_manifest():
    bare = {"name": "Bare", "doc": "", "role": "spec", "params": [], "methods": [], "attributes": [], "devices": [],
            "modes": []}
    big_default = estimator(name="Big", params=[{"name": "seed", "doc": "Seed.", "value": "int", "default": 2 ** 70,
                                                 "keyword_only": False}])
    files = render(manifest([bare, big_default]))
    assert '    (Estimator{:Bare}, Symbol("Bare"), ' in files[PKG + "src/estimators_generated.jl"]
    assert "default: the core's" in files[PKG + "src/estimators_generated.jl"]


# ---- the name rule (lane adapter-names: names.ident, one function for every Julia name; check_adapter_names.py)

import check_adapter_names  # noqa: E402


def scoped_function(path="LanguageModelTrainer.parameter_registry"):
    """A class-scoped function of the top level (its core name holds a dot), as the manifest states one."""
    return {"path": path, "module": "", "name": path, "doc": "Name, shape and size of every parameter.",
            "signature": [{"name": "shape", "array": False, "keyword_only": False}],
            "params": [{"name": "shape", "doc": "The shape.", "value": "estimator|None", "default": None}],
            "outputs": [{"name": "registry", "kind": "data", "text": "json"}]}


def test_dotted_function_is_defined_exported_and_documented_by_the_name_rule():
    # the seed: functions_generated.jl wrote `export LanguageModelTrainer.parameter_registry`, which Julia
    # cannot parse
    text = render(manifest([estimator()], functions=[scoped_function()]))[PKG + "src/functions_generated.jl"]
    assert "export LanguageModelTrainer_parameter_registry" in text
    assert "\nLanguageModelTrainer_parameter_registry(; shape = Mojolearn._UNSET, kwargs...) = " in text
    assert "    LanguageModelTrainer_parameter_registry(; shape, kwargs...)" in text
    assert "Its core name is `LanguageModelTrainer.parameter_registry`." in text
    # the core's path is what the slot finds the function by
    assert ('const _F_LanguageModelTrainer_parameter_registry = '
            '_Function("LanguageModelTrainer.parameter_registry"') in text
    assert "export LanguageModelTrainer.parameter_registry" not in text


def test_reserved_word_keyword_escaped_and_method_renamed():
    params = [{"name": "end", "doc": "The end.", "value": "int|None", "default": None, "keyword_only": False}]
    where = method("where", inputs=())
    text = estimators_text(manifest([estimator(params=params, methods=[fit(), method("predict"), where])]))
    # (lane thin-g2, Layer 2: the keyword and the method are the estimator table's; `_define_estimators` makes
    # `var"end" = _UNSET` of the Symbol end and defines `where_(model::Est; kwargs...)`)
    assert '(Symbol("end"), "end", false)' in text
    assert "function where_ end" in text and "Its core name is `where`." in text
    assert '(Symbol("where_"), Symbol("_M_Est_where"), 0, ' in text
    assert "is a reserved word" not in text
    assert jt.keyword("end") == 'var"end"' and jt.keyword("alpha") == "alpha"
    assert jt.identifier("export", "method") == "export_"


def test_identifiers_pass_the_name_check():
    params = [{"name": "begin", "doc": "B.", "value": "int", "default": 0, "keyword_only": False}]
    man = manifest([estimator(params=params, methods=[fit(), method("predict"), method("outer", inputs=())])],
                   functions=[scoped_function()])
    rows = list(jt.identifiers(man))
    assert ("package", "function", "LanguageModelTrainer.parameter_registry",
            "LanguageModelTrainer_parameter_registry") in rows
    assert ("call:Est", "keyword", "begin", 'var"begin"') in rows
    assert ("package", "method", "outer", "outer_") in rows
    assert check_adapter_names.check_identifiers("julia", rows) == []


def test_name_check_fails_an_illegal_or_colliding_julia_name():
    bad = check_adapter_names.check_identifiers("julia", [("package", "function", "a.b", "a.b")])
    assert len(bad) == 1 and "julia" in bad[0] and "'a.b'" in bad[0] and "package" in bad[0]
    assert check_adapter_names.check_identifiers("julia", [("package", "method", "end", "end")])
    clash = check_adapter_names.check_identifiers("julia", [("package", "function", "a.b", "a_b"),
                                                            ("package", "function", "a_b", "a_b")])
    assert len(clash) == 1 and "collides" in clash[0]


def test_label_sets_are_one_positional_vector_of_block_entries_y():
    # lane mlb-fix (plan `label_sets`: MultiLabelBinarizer's y, the samples' label sets): the rich slot takes y as ONE
    # positional argument (the vector of sets: `fit!(model, [[1, 2], [3]])`), its one variadic array "y" in the block
    # (runtime.jl `_call_rich` sends each set as a block entry "y"); no X, no y input
    ragged = {"python_ragged": {"y": {"counts": "X", "values": "y"}}}
    ins = [{"name": "X", "shape": "[n,1]"}, {"name": "y", "shape": "[m]", "class_codes": True, "labels": True}]
    f = dict(fit(**ragged), inputs=ins)
    tr = dict(method("transform", op="TRANSFORM", **ragged), inputs=ins, positional=["X", "y"])
    mp = jt.plan.method_plan(tr)
    assert mp["label_sets"] and mp["rich"]
    lit = jt.rich_literal(mp)
    assert lit.startswith('_Rich(String["y"], Tuple{String,Bool,Bool,Bool}[("y", false, false, true)]')
    text = estimators_text(manifest([estimator(methods=[f, tr])]))
    assert "_M_Est_transform = _Method(" in text and 'rich = _Rich(' in text


def test_a_named_block_states_each_declared_array_and_which_are_optional():
    # lane w929 (the behaviour C++ / Rust / Go test): the slot names every declared array of a named block (name,
    # written, optional, a list) and says the caller names the list's entries; runtime.jl `_call_rich` sends one given
    # under its name, leaves an optional one out, and keeps a required one's place
    arrays = [{"name": "X_train", "dtypes": ["F32"]}, {"name": "router", "dtypes": ["F32"], "optional": True},
              {"name": "fit_params_arrays", "dtypes": ["F32"], "optional": True, "variadic": True}]
    mp = jt.plan.method_plan(method("conformalize", (), form="result", call="admit", arrays=arrays, arrays_named=True,
                                    outputs=[{"name": "self", "kind": "self"}]))
    lit = jt.rich_literal(mp)
    assert lit.startswith('_Rich(String["X_train", "router"], ')
    assert ('[("X_train", false, false, false), ("router", false, true, false), '
            '("fit_params_arrays", false, true, true)], true, ') in lit
    runtime = (ROOT / PKG / "src" / "runtime.jl").read_text(encoding="utf-8")
    assert "                push_array!(name, a, describe)\n" in runtime
    assert '        elseif !optional && (name != "X" || x_in_block) && name != "sample_weight"\n' in runtime
    assert "        if variadic && r.arrays_named && (a isa AbstractDict || a isa NamedTuple)\n" in runtime


LAYERS = {"name": "layers", "doc": "L.", "value": "estimator_list|None", "default": None, "keyword_only": False}
ALPHA = {"name": "alpha", "doc": "A number.", "value": "float", "default": 1.0, "keyword_only": True}


def _listed(varargs=True, sequence=False):
    """Lane w664a: a class whose first parameter is an estimator list (Sequential's layers): with the class-level
    "varargs" (and, `sequence`, "sequence_of" over its method `layers`, of no input), or without it (Pipeline's,
    VotingClassifier's form: the same first list, no "varargs")."""
    methods = [fit(), method("predict")]
    kw = {"varargs": "layers"} if varargs else {}
    if sequence:
        methods.append(method("layers", inputs=(), form="result", op="TRANSFORM",
                              outputs=[{"name": "records", "kind": "data", "dtype": "F64"}]))
        kw["sequence_of"] = "layers"
    return estimator(params=[dict(LAYERS), dict(ALPHA)], methods=methods, **kw)


def test_a_varargs_class_takes_positional_items_and_a_class_without_it_keeps_its_text():
    """Lane w664a (lane w664's varargs_lines): `Est(a, b; alpha = 2.0)` calls the keyword constructor with the items as
    ONE tuple under `layers` (the same C call), refusing `layers =` given too in the one varargs refusal; a class
    without "varargs" gets exactly its old text: those two lines and the docstring's second signature are the
    difference."""
    with_ = estimators_text(manifest([_listed()]))
    note = ("# Est(layers...; keywords...): the items are the positional arguments, sent as the one list `layers = "
            "(...)` sends; they are declarations the core copies at construction (temporaries are fine)")
    form = ('(::Type{Estimator{:Est}})(item_, layers...; kwargs...) = haskey(kwargs, :layers) ? '
            'throw(MojolearnError(:TypeError, "TypeError: Est() got layers twice: as the arguments and by name; give '
            'them once")) : Est(; kwargs..., layers = (item_, layers...))')
    lines = with_.splitlines()
    assert note in lines and form in lines
    without = estimators_text(manifest([_listed(varargs=False)]))
    assert "layers..." not in without
    rest = with_.replace("\n" + note, "").replace("\n" + form, "")
    signature = "    Est(layers...; alpha)"
    assert signature in rest or jt.jl_string(signature)[1:-1] in rest
    assert rest.replace("\n" + signature, "").replace("\\n" + signature, "") == without


def test_sequence_of_gives_base_length_and_getindex_over_the_methods_answer():
    """Lane w664a (lane w664's varargs_lines): the manifest's "sequence_of" (Sequential.layers) gives Python's
    len(model) and model[i] as Base.length / Base.getindex over the method's answer (Julia's Vector, from 1); no
    "sequence_of": no such method."""
    lines = estimators_text(manifest([_listed(varargs=False, sequence=True)])).splitlines()
    assert "Base.length(model::Est) = length(layers(model))" in lines
    assert "Base.getindex(model::Est, i::Integer) = layers(model)[i]" in lines
    plain = estimators_text(manifest([dict(_listed(varargs=False, sequence=True), sequence_of=None)]))
    assert "Base.length(model::Est)" not in plain
