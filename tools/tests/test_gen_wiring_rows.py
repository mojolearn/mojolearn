# SPDX-License-Identifier: Apache-2.0
"""Lane wiring-rows (2026-12-08): the forms this lane taught the generators and the core, checked in what the
generators and templates write and in the schema files (no library needed). One test per closed parity row, named
by its row (its verify key: `test_<group>_<row>_...`).

    python3 -m pytest -q tools/tests/test_gen_wiring_rows.py
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

_spec = importlib.util.spec_from_file_location("gen_member_schema", OPS / "gen_member_schema.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

NONE5 = ["", "", "", "", ""]


def _schema(name):
    return json.loads((ROOT / "src" / "core" / "schema" / name).read_text())


def _estimator(doc, name):
    for e in doc["estimators"]:
        if e["name"] == name:
            return e
    raise KeyError(name)


def _param(e, name):
    for p in e["params"]:
        if p["name"] == name:
            return p
    raise KeyError(name)


def _problems_of(e, p, j=0):
    del gen._PROBLEMS[:]
    gen.check_param(e, p, j, "T " + p["name"], {"method": None, "params": e["params"], "pending": False})
    return list(gen._PROBLEMS)


def _emitted(e, j=0):
    lines = []
    gen.mojo_param(lines, e["params"][j], "p%d" % j, e, j, gen.Texts(), "e.params", [])
    return "\n".join(lines)


def _int_list(**kw):
    p = {"name": "order", "type": "int_list", "default": [1, 0, 0], "length": 3, "length_text": "ValueError: len",
         "element_text": "ValueError: whole", "pack": {"words": 1}, "stage": "construct", "value": "tuple",
         "doc": "A.", "kind_texts": NONE5 + [""]}
    p.update(kw)
    return p


def _est(params):
    return {"name": "T", "kind": 0, "role": "transformer", "words": 8, "doc": "T.",
            "signature": [p["name"] for p in params], "params": params, "methods": [], "attributes": [], "_conds": []}


# ---- G02 W2: a list element that is no number


def test_g02_w2_element_type_text_is_emitted_and_checked():
    p = _int_list(element_type_text="TypeError: ARIMA orders require native numeric scalars")
    e = _est([p])
    assert not _problems_of(e, p)
    assert ".element_type_text = " in _emitted(e)
    bad = _int_list(type="number", element_type_text="TypeError: x")
    assert any("element_type_text goes with" in t for t in _problems_of(_est([bad]), bad))


def test_g02_w2_arima_orders_carry_the_old_type_text():
    arima = _estimator(_schema("forecast.json"), "ARIMA")
    for name in ("order", "seasonal_order"):
        assert _param(arima, name)["element_type_text"] == "TypeError: ARIMA orders require native numeric scalars"
    reader = (ROOT / "src" / "core" / "member_schema.mojo").read_text()
    assert "def _tree_elements(" in reader and "p.element_type_text.byte_length() > 0" in reader


# ---- G05 W5: a dtype_from_block U8 block is numbers; text is marked TEXT by its member


def test_g05_w5_u8_block_is_text_only_when_marked():
    run = (ROOT / "src" / "core" / "member_schema_run.mojo").read_text()
    # a block the member marks TEXT is text whatever the schema's dtype (b90fd7b3e6: a TEXT fit's CoxPHFitter.strata_,
    # was dtype_from_block only); a U8 block is text only where the schema says TEXT
    assert ("if a.source == SCHEMA_ATTR_BLOCK and ((view.dtype == MEMBER_U8 and a.dtype == SCHEMA_DTYPE_TEXT)\n"
            "                                          or view.dtype == SCHEMA_DTYPE_TEXT):") in run
    assert "view.dtype == MEMBER_U8 and a.source == SCHEMA_ATTR_BLOCK and (a.dtype == SCHEMA_DTYPE_TEXT or a.dtype_from_block)" not in run
    mm = (ROOT / "src" / "mixedmodels" / "mixedmodels_member.mojo").read_text()
    assert "return _Groups(codes^, k, block^, _MM_DTYPE_TEXT, len(text))" in mm


# ---- G06 W-G06-1: TotalCountNormalizer columns, a boolean mask or integer indices


def test_g06_w1_columns_is_a_bools_mask_hook():
    tcn = _estimator(_schema("prep.json"), "TotalCountNormalizer")
    cols = _param(tcn, "columns")
    assert cols["type"] == "hook" and cols["bools_mask"] is True
    assert cols["hook"] == "x_prep/prep_schema_hooks.mojo rowtotal_columns_hook"
    entry = gen.manifest_param(cols, True)
    assert entry.get("bools_mask") is True
    from adapter_templates import plan, python_template, matlab_template
    p = plan.param_plan(entry)
    assert p["bools_mask"] is True
    assert "bools_mask" in python_template.special_types([entry])["columns"]
    assert matlab_template.value_type(p) == "array|None|integers|positions"  # (MATLAB is 1-based since leftovers-b: the value is marked a position)
    header = (ROOT / "src" / "capi" / "mojolearn_core.h").read_text()
    assert "#define MOJOLEARN_VALUE_BOOLS 128" in header
    hooks = (ROOT / "src" / "x_prep" / "prep_schema_hooks.mojo").read_text()
    assert "def rowtotal_columns_hook(" in hooks
    member = (ROOT / "src" / "x_prep" / "prep_member.mojo").read_text()
    assert "column_mask_excl_words(src, d" in member and "column_indices_narrow_words(src, m, d" in member


# ---- G08 W8: float16 / int16 / uint16 / uint64 cast sources


def test_g08_w8_every_typed_kind_dtype_is_a_cast_source():
    spec = importlib.util.spec_from_file_location("gen_function_schema", OPS / "gen_function_schema.py")
    fgen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fgen)
    for name in ("F16", "I16", "U16", "U64", "I8", "U32"):
        assert name in fgen.CAST_SOURCES and name in fgen.ARRAY_DTYPE_NAMES
    assert fgen.ARRAY_DTYPE_MASK["I16"] == 16384 and fgen.ARRAY_DTYPE_MASK["U64"] == 65536
    call = (ROOT / "src" / "core" / "function_call.mojo").read_text()
    for word in ("comptime FUNCTION_DTYPE_I16 = 16384", "comptime FUNCTION_DTYPE_U16 = 32768",
                 "comptime FUNCTION_DTYPE_U64 = 65536", "def _cast_item_bytes("):
        assert word in call
    astro = (ROOT / "src" / "core" / "schema" / "functions" / "astro.json").read_text()
    assert '"cast_from": ["F64", "I32", "I64", "U8", "I8", "U32"]' not in astro


def test_w649_bool_is_a_cast_source_read_as_its_truth():
    # lane w649 (item 0): BOOL is a cast source (ndimage's binary images); the door reads each byte as its truth
    spec = importlib.util.spec_from_file_location("gen_function_schema", OPS / "gen_function_schema.py")
    fgen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fgen)
    assert "BOOL" in fgen.CAST_SOURCES and fgen.ARRAY_DTYPE_MASK["BOOL"] == 131072
    call = (ROOT / "src" / "core" / "function_call.mojo").read_text()
    assert "CAST_KIND_BOOL if base == _FUNCTION_DTYPE_BOOL_CODE" in call


# ---- G08 W4: the schedules' config() dict, and from_config of it


def test_g08_w4_config_answers_the_ordered_dict():
    # lane thin4-core (D1 f): the core answers config()'s every field, "kind" (the class's text) and "device" (the
    # construction's) included ("given" outputs), in ITS order: the outputs' order in the schema. No adapter orders or
    # adds a key (Python's `_ordered_answer` and the plan's "order" are gone); each language's generated method reads
    # the core's fields in that order (thin5-g2: Julia, R, MATLAB).
    sched = _schema("nn_schedule.json")
    e = _estimator(sched, "WarmupLinearLR")
    m = [x for x in e["methods"] if x["name"] == "config"][0]
    pa = m["python_answer"]
    assert pa == {"form": "dict_of"}
    order = [o["name"] for o in m["outputs"]]
    assert order == ["kind", "peak_lr", "warmup_steps", "total_steps", "min_lr", "device"]
    given = {o["name"]: o.get("given") for o in m["outputs"]}
    assert given["kind"] == {"text": "linear"} and given["device"] == {"param": "device"}
    assert not [n for n in order if n not in ("kind", "device") and given[n]]
    # lane runtime-decisions: None for total_steps -1 is the core's (the output's "none_negative"), every output rank 0
    total = [o for o in m["outputs"] if o["name"] == "total_steps"][0]
    assert total["none_negative"] is True and total["rank"] == 0
    del gen._PROBLEMS[:]
    gen.check_estimator(dict(e, _conds=[], _file="nn_schedule.json"), {"devices": ["cpu"]})
    assert not [t for t in gen._PROBLEMS if "python_answer" in t or "none_negative" in t or "rank" in t]
    template = (OPS / "adapter_templates" / "python_template.py").read_text()
    runtime = (ROOT / "python_capi" / "mojolearn_capi" / "_runtime.py").read_text()
    assert "_ordered_answer(" not in template and "def _ordered_answer(" not in runtime
    # the generated reads, field by field in the core's order
    julia = (ROOT / "julia" / "Mojolearn.jl" / "src" / "estimators_generated.jl").read_text()
    # (lane thin8-g2: no `outputs` order in Julia: the core keeps a RESULT's fields in the output order)
    assert ('const _M_WarmupLinearLR_config = _Method("WarmupLinearLR", "config", :none; call = :result)'
            in julia)
    r = (ROOT / "r" / "mojolearn" / "R" / "estimators_generated.R").read_text()
    r_block = r[r.index("  WarmupLinearLR = list("):r.index("  WarmupLinearLR.from_config = list(")]
    # (lane thin8-g2: no `outputs` order in R either)
    assert 'config = list(output = "result", shape = NULL, query = 4L, call = "result")' in r_block
    matlab = (ROOT / "matlab" / "mojolearn" / "+mojolearn" / "+internal" / "ml_schema_data.m").read_text()
    start = matlab.index("s.name = 'WarmupLinearLR';")
    m_block = matlab[start:matlab.index("s.name = ", start + 1)]
    assert "struct('call', 'result', 'outputs', {{%s}}" % ", ".join("'%s'" % n for n in order) in m_block
    hook = (ROOT / "src" / "training" / "schedule_schema.mojo").read_text()
    assert "def _tree_config(" in hook


# ---- G11 W3: StandardScaler n_samples_seen_ by its seen kind


def test_g11_w3_n_samples_seen_follows_the_seen_kind():
    ss = _estimator(_schema("scaler.json"), "StandardScaler")
    a = [x for x in ss["attributes"] if x["name"] == "n_samples_seen_"][0]
    assert a["block"] == "FAMILY+6" and a["shape_block"] == "FAMILY+7" and a["dtype_from_block"] is True
    assert "refuse_unless_zero" not in a
    member = (ROOT / "src" / "preprocessing" / "scaler_member.mojo").read_text()
    assert "comptime SCALER_BLOCK_SEEN_ANSWER = MEMBER_BLOCK_FAMILY + 6" in member
    assert "comptime SCALER_BLOCK_SEEN_SHAPE = MEMBER_BLOCK_FAMILY + 7" in member
    run = (ROOT / "src" / "core" / "member_schema_run.mojo").read_text()
    assert "if n == 1 and words[0] < 0.0:" in run


# ---- G11 W7: the Mamba / Transformer state arrays in their old shapes


def test_g11_w7_state_arrays_carry_their_shape_blocks():
    blocks = _schema("nn_blocks.json")
    for name, count in (("Mamba1State", 2), ("Mamba2State", 4), ("Mamba3State", 10), ("TransformerState", 2)):
        e = _estimator(blocks, name)
        shaped = [a for a in e["attributes"] if a.get("shape_block")]
        assert len(shaped) == count, name
        for a in shaped:
            k = 0 if a["block"] == "FAMILY" else int(a["block"].split("+")[1])
            assert a["shape_block"] == "FAMILY+%d" % (96 + k)
    member = (ROOT / "src" / "mamba" / "nn_block_member.mojo").read_text()
    assert "comptime NNB_BLOCK_STATE_SHAPE = 96" in member and "def _state_piece_shape(" in member


# ---- G12 W5: BayesianGaussianMixture attributes in their covariance_type / prior type's rank


def test_g12_w5_bgm_ranks_follow_the_types():
    bgm = _estimator(_schema("xcluster.json"), "BayesianGaussianMixture")
    attrs = {a["name"]: a for a in bgm["attributes"]}
    assert attrs["covariances_"]["shape_by_word"] == {"at": 2, "shapes": ["[k,d,d]", "[d,d]", "[k,d]", "[k]"]}
    assert attrs["degrees_of_freedom_"]["shape_by_word"]["shapes"][1] == "scalar"
    assert attrs["covariance_prior_"]["shape_by_word"]["shapes"][3] == "scalar"
    assert attrs["weight_concentration_"]["shape_by_word"] == {"at": 4, "shapes": ["[k]", "[2,k]"]}
    assert attrs["weight_concentration_"]["container"] == "rows_tuple"
    assert "rows_tuple" in gen.CONTAINERS
    from adapter_templates import plan
    # lane thin4-core (D1 e): the core writes the tuple of rows itself (core/member_container_result.mojo
    # `_python_forms`), for every language: a core container, not Python's own presentation
    # (lane core-asks item 3: plan.PYTHON_CONTAINERS / python_container deleted, no presentation is Python's own)
    assert "rows_tuple" in plan.CORE_CONTAINERS
    assert plan.core_nested(attrs["weight_concentration_"])
    for name in ("covariances_", "precisions_cholesky_", "degrees_of_freedom_", "covariance_prior_",
                 "weight_concentration_"):
        del gen._PROBLEMS[:]
        gen.check_attribute(bgm, attrs[name], "T " + name) if hasattr(gen, "check_attribute") else None
        assert not gen._PROBLEMS, (name, gen._PROBLEMS)


# ---- G12 W8: WaveletPacket node objects


def test_g12_w8_wavelet_packet_nodes():
    wp = _estimator(_schema("signal.json"), "WaveletPacket")
    ms = {m["name"]: m for m in wp["methods"]}
    assert ms["get_level"]["python_answer"] == {"form": "nodes", "values": "data"}
    assert ms["__getitem__"]["python_answer"] == {"form": "node", "values": "data"}
    for name in ("get_level", "__getitem__"):
        assert "path" in [o["name"] for o in ms[name]["outputs"]]
    assert "node" in gen.PYTHON_ANSWERS and "nodes" in gen.PYTHON_ANSWERS
    member = (ROOT / "src" / "signal" / "signal_member.mojo").read_text()
    assert "WP_BLOCK_LEVEL_PATHS = MEMBER_BLOCK_FAMILY + 6" in member and "WP_BLOCK_NODE_PATH = MEMBER_BLOCK_FAMILY + 7" in member
    runtime = (ROOT / "python_capi" / "mojolearn_capi" / "_runtime.py").read_text()
    assert "def _wp_node(path, data):" in runtime and "class _Node:" in runtime


# ---- G14 W10: make_scorer keeps an unknown keyword; the search refuses it


def test_g14_w10_make_scorer_keeps_unknown_keywords():
    ms = _estimator(_schema("scorer.json"), "make_scorer")
    assert ms["unknown_kept"] is True
    assert "unknown_kept" in gen.ESTIMATOR_KEYS
    reader = (ROOT / "src" / "core" / "member_schema.mojo").read_text()
    assert "if at < 0 and e.unknown_kept:" in reader
    spec = (ROOT / "src" / "model_selection" / "msel_scorer_spec.mojo").read_text()
    assert "if spec.unknown:" in spec and "native metric received an unexpected keyword argument" in spec


# ---- G17 W5: a dict scoring of names and specifications


def test_g17_w5_dict_scoring_is_one_nested_value():
    reader = (ROOT / "src" / "core" / "member_schema.mojo").read_text()
    assert "if value.kind == _VALUE_TREE and p.scorer_multi:" in reader
    admit = (ROOT / "src" / "model_selection" / "meta_admit_search.mojo").read_text()
    assert "if scoring.kind == _SCORING_TREE:" in admit and "elif scoring.kind == _SCORING_TREE:" in admit


# ---- edge G08 W2: conf_int at another alpha is one call of the fit's own interval body


def test_g08_w2_edge_conf_int_at_another_alpha():
    doc = _schema("functions/scorecard.json")
    fns = {f["name"]: f for f in doc["functions"]}
    ci = fns["logistic_conf_int"]
    assert ci["entry"]["operation"] == 10 and ci["outputs"][0]["name"] == "conf_int"
    assert ci["conformance"]["verify"]["arrays"][0]["key"] == "params"
    method = fns["logistic_inference"]["result_class"]["methods"]["conf_int"]
    assert method["function"] == "logistic_conf_int" and method["arrays"] == ["params", "bse"]
    entry = (ROOT / "src" / "survival" / "scorecard_fn_entry.mojo").read_text()
    assert "comptime SC_FN_LOGISTIC_CONF_INT = 10" in entry and "sc_logit_conf_int(k, Float32(alpha)" in entry
    assert ";10 logistic_conf_int -" in entry


# ---- edge G20: prediction_data=True then False keeps predict on the fitted state


def test_g20_edge_predict_kept_after_set_params():
    agg = _estimator(_schema("hierarchy.json"), "AgglomerativeClustering")
    predict = [m for m in agg["methods"] if m["name"] == "predict"][0]
    assert predict["available_kept"] is True and "available_when" in predict
    params = (ROOT / "src" / "core" / "member_host_params.mojo").read_text()
    assert "_keep_available(made.record, record)" in params and "def _keep_available(" in params
    gtext = (OPS / "gen_member_schema.py").read_text()
    assert 'out.append("    m%d.available_kept = True" % k)' in gtext


# ---- G17 W2: CNNClassifier weights() items in their shapes


def test_g17_w2_cnn_weights_shapes():
    cnn = _estimator(_schema("cnn.json"), "CNNClassifier")
    attrs = {a["name"]: a for a in cnn["attributes"]}
    assert attrs["weights"]["item_shapes_from"] == "weight_shapes_"
    assert attrs["weight_shapes_"]["block"] == "FAMILY+8192" and attrs["weight_shapes_"]["dtype"] == "I64"
    assert "item_shapes_from" in gen.ATTRIBUTE_KEYS
    member = (ROOT / "src" / "x_cnn" / "cnn_member.mojo").read_text()
    assert "comptime _BLOCK_SHAPES = MEMBER_BLOCK_FAMILY + 8192" in member
    # (thin7-core, fixed at the merge: the core lays each item out in its shape; the Python reshape is gone)
    template = (OPS / "adapter_templates" / "python_template.py").read_text()
    assert "shapes_from=%r" not in template


# ---- verify-forms hand-over: Julia / R conformance expects positions outputs 1-based


def test_positions_outputs_expected_with_the_index_base():
    from adapter_templates import plan, julia_template
    plans = {"functions": [{"name": "f", "position_outputs": ["members"]}]}
    marks = plan.position_outputs_by_function(plans)
    assert plan.expected_values([0, 2, 5], "members", marks["f"], 1) == [1, 3, 6]
    assert plan.expected_values([0, 2], "other", marks["f"], 1) == [0, 2]
    assert plan.expected_values([0, 2], "members", marks["f"], 0) == [0, 2]
    # (thin-g2: the cases come from the one shared case file now, src/capi/tests/conformance.cases, with the core's
    # 0-based values; Julia's runner adds the base to an output its function slot marks positions. The slot carries
    # the marks the plan gives, and the runner reads them from the slot and adds 1 to those outputs only.)
    f = {"path": "f", "structured_params": [], "list_arrays": [], "named_list_arrays": [],
         "position_outputs": sorted(marks["f"]), "position_params": [], "dst_pairs": [],
         "outputs": [{"name": "members", "nested": False}], "sizes_outputs": [],
         "bool_outputs": [], "state_rows_outputs": [], "text_outputs": []}
    assert 'positions = String["members"]' in julia_template.function_slot(f)
    # (the Julia runner's reading of the marks, test/testsets.jl, went 2026-12-14 with the Julia end-to-end suite)


# ---- G12 W7: UserModel param_names name the samples


def test_g12_w7_user_model_param_names():
    bayes = _schema("bayes.json")
    mcmc = _estimator(bayes, "MCMC")
    ms = {m["name"]: m for m in mcmc["methods"]}
    assert ms["get_samples"]["rename_block"] == "FAMILY+200" and ms["summary"]["rename_block"] == "FAMILY+200"
    assert "rename_block" in gen.METHOD_KEYS if hasattr(gen, "METHOD_KEYS") else True
    hook = (ROOT / "src" / "bayes" / "bayes_schema.mojo").read_text()
    assert "param_names is not served" not in hook and "TypeError: UserModel: param_names must hold str names" in hook
    member = (ROOT / "src" / "bayes" / "bayes_member.mojo").read_text()
    assert "comptime BAYES_B_RENAMES = 200" in member and "def _check_user_names(" in member
    door = (ROOT / "src" / "core" / "member_host_door.mojo").read_text()
    assert "if method.rename_block >= 0:" in door
