# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE CROSS-LANGUAGE IDENTITY TEST (the same cases from all ten languages on every device: identical digests).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-language-identity.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-23.)
# ============================================================================================================
"""The state cases of the cross-language identity test in every runner (lane w651): `state_h5ad_round_trip` and
`state_import_model`, normalized ONCE by tools/ops/adapter_templates/cross_language.py `state_cases`, and each of the
ten runners' emitter writing them from that one description (no copy of a case in a template). Pure functions of a
planted manifest plan: no build, no library, no network. The runners themselves run only in the one-time test."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import cross_language as cl  # noqa: E402

#: the manifest plan's parts the state cases read (the two functions' outputs, the classes' methods)
PLANS = {
    "functions": [
        {"path": "adapters.h5ad.write_h5ad", "module": "adapters.h5ad", "name": "write_h5ad", "outputs": []},
        {"path": "adapters.h5ad.read_h5ad", "module": "adapters.h5ad", "name": "read_h5ad",
         "outputs": [{"name": "adata", "kind": "state", "kind_name": "SingleCellData"}]},
        {"path": "import_model", "module": "", "name": "import_model",
         "outputs": [{"name": "program", "kind": "state", "kind_name": "ImportedProgram"}]},
        # (lane w657a) the h5ad case's workflow step
        {"path": "adapters.single_cell.run", "module": "adapters.single_cell", "name": "run",
         "outputs": [{"name": "slots", "kind": "data"}, {"name": "keys", "kind": "data"},
                     {"name": "forms", "kind": "data"}]}],
    "estimators": [
        {"name": "SingleCellData", "methods": [
            {"name": "set", "public": "set", "op": "PREDICT", "query": 0, "hidden": False,
             "arrays": [{"name": "data"}, {"name": "indices", "optional": True}],
             "params": [{"name": "slot", "required": True}, {"name": "key", "required": True}],
             "outputs": [{"name": "none", "kind": "none"}]},
            {"name": "get", "public": "get", "op": "PREDICT", "query": 1, "hidden": False, "arrays": [],
             "params": [{"name": "slot", "required": True}, {"name": "key"}],
             "outputs": [{"name": "kind"}, {"name": "data"}]}]},
        {"name": "ImportedProgram", "methods": [
            {"name": "run", "public": "run", "op": "PREDICT", "query": 2000, "hidden": False, "arrays": [],
             "params": [], "outputs": [{"name": "outputs", "kind": "data", "per_output": True}]}]}],
}


@pytest.fixture
def states(monkeypatch):
    del cl.GAPS[:]
    made = cl.state_cases(PLANS)
    monkeypatch.setattr(cl, "state_cases", lambda _plans: made)
    yield made
    assert not cl.GAPS, cl.GAPS  # every emitter states both cases: no CROSS_LANGUAGE GAP


def test_the_state_cases_are_normalized_once(states):
    h5ad, imported, mobilenet, bert = states
    assert [p for *_e, p in h5ad["elements"]] == ["X", "obsm.X_pca", "layers.counts", "var.gene_name",
                                                  "obs.label"] == h5ad["parts"]
    assert [e[2] for e in h5ad["elements"]] == ["F32", "F64", "F32", "TEXT", "TEXT"] and h5ad["get_position"] == 1
    # (lane w669) the text element: var's column of n_vars (6) str, an empty one among them, rows x cols 6 x 1
    assert h5ad["elements"][3][:6] == ("var", "gene_name", "TEXT", 6, 1, ["a", "bb", "", "ccc", "dddd", "eeeee"])
    # (lane w675) the text element of ONE value: obs's column of n_obs (1) str, rows x cols 1 x 1 (a list of one in
    # every language, R's included)
    assert h5ad["elements"][4][:6] == ("obs", "label", "TEXT", 1, 1, ["only"])
    assert cl.text_packed(["a", "", "bb"]) == "a\0\0bb\0"
    # the import's input by the catalog's name, its answer the item of the run's per-output list
    assert imported["inputs"] == [("Input3", "F32", [1, 1, 28, 28], None)] and imported["list"] == "outputs"
    assert imported["index"] == 0 and imported["parts"] == ["Plus214_Output_0"]
    # (lane w705b) MobileNet V3 Small's rank-4 input; BERT-Tiny's LIST of two integer inputs and its second output
    assert mobilenet["inputs"] == [("x", "F32", [1, 3, 224, 224], None)] and mobilenet["parts"] == ["addmm_1"]
    assert cl.input_count([1, 3, 224, 224]) == 150528
    assert [(k, d, s, sum(v)) for k, d, s, v in bert["inputs"]] == [
        ("input_ids", "I64", [1, 16], 26843), ("attention_mask", "I64", [1, 16], 12)]
    assert bert["source"] == "bert_tiny.onnx" and bert["index"] == 1 and bert["parts"] == ["pooler_output"]
    assert {c["form"] for c in (imported, mobilenet, bert)} == {"import"}
    assert cl.state_part("obsm", "X_pca") == "obsm.X_pca" and cl.state_part("X", "") == "X"
    # (lane w657a) one workflow step between the sets and the write: pp.normalize_total on layers['counts']
    assert h5ad["step"] == {"function": "pp.normalize_total", "arguments": '{"target_sum": 12.0, "layer": "counts"}'}


#: (lane w657a) the step's two texts as each runner writes them (JSON's quotes escaped, as C, Rust, Go, Julia, R,
#: Mojo and Lean escape a double quote)
STEP = '"pp.normalize_total"'
STEP_ARGUMENTS = '"{\\"target_sum\\": 12.0, \\"layer\\": \\"counts\\"}"'


def test_the_verdict_lists_the_state_cases():
    import cross_language_verdict as xv
    names = xv.case_names()
    assert "state_h5ad_round_trip" in names and "state_import_model" in names
    assert "state_import_mobilenet" in names and "state_import_bert" in names


def test_c(states):
    text = cl.render_c([], states)
    # (audit w651a: the file's name from the case, STATE_FILE, never typed in the C runner)
    assert ("state_h5ad_case(\"state_h5ad_round_trip\", made, \"xlang_round_trip.h5ad\", %d, ss0, sk0, sp0, sd0, st0, "
            "sr0, sc0, %s, %s);" % (len(cl.STATE_ELEMENTS), STEP, STEP_ARGUMENTS)) in text
    # (lane w669) the text element: its values NUL-ended in one literal, set as a TEXT array 6 x 1, its get digested
    # as that TEXT array (digest_field's TEXT branch) and its line's dtype word TEXT
    assert 'static const char sv0_3[] = "a\\000bb\\000\\000ccc\\000dddd\\000eeeee\\000";' in text
    assert ("static const int64_t st0[] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F64, MOJOLEARN_DTYPE_F32, "
            "MOJOLEARN_DTYPE_TEXT, MOJOLEARN_DTYPE_TEXT};") in text
    assert ("static const int64_t sr0[] = {1, 1, 1, 6, 1};" in text
            and "static const int64_t sc0[] = {6, 2, 6, 1, 1};" in text)
    # (lane w675) the one-value text element: one NUL-ended value, set as a TEXT array 1 x 1
    assert 'static const char sv0_4[] = "only\\000";' in text
    assert "print_digest(name, part, bytes, 1, text_form, MOJOLEARN_DTYPE_TEXT);" in text
    assert 'case MOJOLEARN_DTYPE_TEXT: return "TEXT";' in text
    # (lane w657a) the workflow step between the sets and the write
    assert 'call_function("adapters.single_cell.run", 3, step_keys, step_kinds, step_integers, step_texts' in text
    assert text.index('"adapters.single_cell.run"') < text.index('"adapters.h5ad.write_h5ad"')
    assert 'snprintf(path, sizeof path, "%s/%s", dir, file);' in text
    assert ('static const char *const sp0[] = {"X", "obsm.X_pca", "layers.counts", "var.gene_name", "obs.label"};'
            in text)
    assert ('state_import_case("state_import_model", "mnist-12-opset13.onnx", 1, sg1, sr1, sh1, st1, (float)0.5, '
            '"outputs", 0, "Plus214_Output_0");') in text
    assert 'snprintf(field, sizeof field, "%s.%lld", list, (long long)index);' in text
    assert "if (made != NULL) remove(made);" in text
    # (lane w705b) two literal integer inputs, and the filled rank-4 one
    assert "static const int64_t si3_1[] = {INT64_C(1), " in text and "const void *const sg3[] = {si3_0, si3_1};" in text
    assert "static const int64_t st3[] = {MOJOLEARN_DTYPE_I64, MOJOLEARN_DTYPE_I64};" in text
    assert "const void *const sg2[] = {NULL};" in text and "static const int64_t sr2[] = {4};" in text
    assert 'st3, (float)0.5, "outputs", 1, "pooler_output");' in text


def test_python(states):
    from adapter_templates import python_template as pt
    text = "\n".join(pt._xl_state_tables_py(PLANS) + pt.XL_STATE_PY)
    assert "('X', '', 'F32', (1, 6), [1.0, 2.5, -3.0, 4.0, 0.0, 6.25], 'X')" in text
    # (lane w669) the text element: Python's list of str set as it is, its get digested as a list (text_line)
    assert "data.set(slot, key, values if dtype == 'TEXT' else np.array(values, dtype=DTYPES[dtype]).reshape(shape))" in text
    assert "('var', 'gene_name', 'TEXT', (6, 1), ['a', 'bb', '', 'ccc', 'dddd', 'eeeee'], 'var.gene_name')" in text
    assert "(text_line if dtype == 'TEXT' else answer_line)(case, part, back.get(slot, key)[field])" in text
    assert "program.run({key: np.full(shape, fill, dtype=DTYPES[dtype]) if values is None" in text
    assert "('state_import_model', 'mnist-12-opset13.onnx', [('Input3', 'F32', (1, 1, 28, 28), None)], 0.5, 0, " in text
    assert "('state_import_bert', 'bert_tiny.onnx', [('input_ids', 'I64', (1, 16), [101, " in text
    assert "answer[index] if isinstance(answer, (tuple, list)) else answer" in text
    assert "'import_model': ('', 'import_model')" in text
    # (lane w657a) the workflow step: its function by (module, name) and its call on the container
    assert "'adapters.single_cell.run': ('adapters.single_cell', 'run')" in text
    assert "'pp.normalize_total', '{\"target_sum\": 12.0, \"layer\": \"counts\"}')," in text
    assert "FUNCTIONS[module][name](step, step_arguments, data)" in text


def test_cpp(states, monkeypatch):
    from adapter_templates import cpp_template as cpp
    scopes = {"adapters.h5ad.write_h5ad": "::adapters::h5ad", "adapters.h5ad.read_h5ad": "::adapters::h5ad",
              "import_model": "", "adapters.single_cell.run": "::adapters::single_cell"}
    fns = {p: {"scope": "mojolearn" + scope, "name": p.split(".")[-1], "struct": p.split(".")[-1] + "_params"}
           for p, scope in scopes.items()}
    monkeypatch.setitem(cpp.TYPED_FORMS, "functions", fns)
    monkeypatch.setitem(cpp.TYPED_FORMS, "estimators", {"SingleCellData": {"cls": "SingleCellData"}})
    text = "\n".join(cpp._xl_states_cpp(PLANS))
    assert 'data.set(mojolearn::Input(e1, {1, 2}), mojolearn::Input(), mojolearn::Keywords{{"slot", ' in text
    # (lane w669) the text element: a std::vector<std::string> as the Input, its get's Outputs::texts digested
    assert 'static const std::vector<std::string> e3 = {"a", "bb", "", "ccc", "dddd", "eeeee"};' in text
    assert 'data.set(mojolearn::Input(e3), mojolearn::Input(), mojolearn::Keywords{{"slot", ' in text
    assert 'line("state_h5ad_round_trip", "var.gene_name", digest_texts(got.texts("data")));' in text
    assert "std::string digest_texts(const std::vector<std::string> &values) {" in cpp.CROSS_LANGUAGE_CPP
    assert "auto back = mojolearn::adapters::h5ad::read_h5ad(mojolearn::adapters::h5ad::read_h5ad_params()" in text
    assert 'answer.nested("outputs")[0].array()' in text and 'program.run({{"Input3", ' in text
    # (lane w705b) the list of inputs, and the output by its place
    assert "const std::vector<float> x0(150528, 0.5f);" in text
    assert "const std::vector<std::int64_t> x0 = {101, " in text
    assert ('program.run({{"input_ids", mojolearn::Input(x0.data(), {1, 16})}, '
            '{"attention_mask", mojolearn::Input(x1.data(), {1, 16})}});') in text
    assert 'line("state_import_bert", "pooler_output", digest_any(answer.nested("outputs")[1].array()));' in text
    assert ('mojolearn::adapters::single_cell::run(mojolearn::adapters::single_cell::run_params(), mojolearn::Keywords{'
            '{"function", Value(std::string(%s))}, {"arguments", Value(std::string(%s))}, {"container", Value(data)}})'
            % (STEP, STEP_ARGUMENTS)) in text


def test_rust(states, monkeypatch):
    from adapter_templates import rust_template as rs
    fns = {"adapters.h5ad.write_h5ad": {"ident": "write_h5ad", "module": "adapters.h5ad",
                                        "required": [("filepath", "&str", "filepath"),
                                                     ("adata", "impl Into<Value>", "adata")]},
           "adapters.h5ad.read_h5ad": {"ident": "read_h5ad", "module": "adapters.h5ad",
                                       "required": [("path", "&str", "path")]},
           "import_model": {"ident": "import_model", "module": "", "required": [("source", "impl Into<Value>", "source")]},
           "adapters.single_cell.run": {"ident": "run", "module": "adapters.single_cell",
                                        "required": [("function", "&str", "function"), ("arguments", "&str", "arguments"),
                                                     ("container", "impl Into<Value>", "container")]}}
    monkeypatch.setitem(rs.FORMS, "functions", fns)
    # (lane w658: the classes are the structs estimators_text wrote and their methods the ones estimator_rs wrote; the
    # forms test's setter table holds no SingleCellData, which has no parameter: the real shape)
    monkeypatch.setitem(rs.FORMS, "estimators", {})
    monkeypatch.setattr(rs, "STATE_TYPES", {"SingleCellData": "SingleCellData", "ImportedProgram": "ImportedProgram"})
    monkeypatch.setattr(rs, "METHODS_WRITTEN", {"SingleCellData": {"set", "get", "keys", "describe"},
                                                "ImportedProgram": {"run"}})
    text = "\n".join(rs._xl_states_rs(PLANS))
    assert "let data = mojolearn::SingleCellData::builder().build()?;" in text
    assert "mojolearn::functions::adapters::h5ad::read_h5ad(&path).call()" in text
    assert "mojolearn::functions::adapters::h5ad::write_h5ad(&path, &data).call()?;" in text
    assert 'program.run(&[("Input3", ArrayRef::new(&x0, &[1, 1, 28, 28])?)], &Options::new())' in text
    assert 'o.list("outputs").and_then(|items| items.get(0))' in text
    # (lane w705b) the list of inputs, and the output by its place
    assert "let x0: [i64; 16] = [101, " in text and 'items.get(1))' in text
    assert ('program.run(&[("input_ids", ArrayRef::new(&x0, &[1, 16])?), ("attention_mask", ArrayRef::new(&x1, '
            '&[1, 16])?)], &Options::new())') in text
    assert ("mojolearn::functions::adapters::single_cell::run(%s, %s, &data).call()?;" % (STEP, STEP_ARGUMENTS)) in text
    # (lane w669) the text element: Rust's list of str packed once (PackedText) as the ArrayRef, its get's
    # Outputs::texts digested as that list
    assert 'let e3: [&str; 6] = ["a", "bb", "", "ccc", "dddd", "eeeee"];' in text
    assert ('data.set(ArrayRef::from(&PackedText::new(&e3)?), None, &Options::new().keyword("slot", "var")'
            '.keyword("key", "gene_name"))?;') in text
    assert 'Ok(o) => match o.texts("data") {' in text
    assert 'Some(t) => digest_texts("state_h5ad_round_trip", "var.gene_name", t),' in text
    assert "fn digest_texts(name: &str, part: &str, values: &[String]) {" in rs.CROSS_LANGUAGE_RS
    assert "PackedText, Params" in rs.CROSS_LANGUAGE_RS


def test_go(states, monkeypatch):
    from adapter_templates import go_template as go
    fns = {"adapters.h5ad.write_h5ad": {"go": "AdaptersH5adWriteH5ad", "options": {
               "filepath": "AdaptersH5adWriteH5adFilepath", "adata": "AdaptersH5adWriteH5adAdata"},
               "params": {"filepath": {"value": "str"}, "adata": {"value": "estimator"}}},
           "adapters.h5ad.read_h5ad": {"go": "AdaptersH5adReadH5ad", "options": {"path": "AdaptersH5adReadH5adPath"},
                                       "params": {"path": {"value": "str"}}},
           "import_model": {"go": "ImportModel", "options": {"source": "ImportModelSource"},
                            "params": {"source": {"value": "str|dict"}}},  # (a union: the option takes a Value)
           "adapters.single_cell.run": {"go": "AdaptersSingleCellRun", "options": {
               "function": "AdaptersSingleCellRunFunction", "arguments": "AdaptersSingleCellRunArguments",
               "container": "AdaptersSingleCellRunContainer"},
               "params": {"function": {"value": "str"}, "arguments": {"value": "str"},
                          "container": {"value": "estimator"}}}}
    monkeypatch.setitem(go.FORMS, "functions", fns)
    monkeypatch.setitem(go.FORMS, "estimators", {"SingleCellData": {"new": "NewSingleCellData"}})
    text = "\n".join(go._xl_states_go(PLANS))
    assert 'd.Set(mat(1, 6, []float32{1.0, 2.5, -3.0, 4.0, 0.0, 6.25}), nil, "X", "")' in text
    assert "return mojolearn.AdaptersH5adReadH5ad(mojolearn.AdaptersH5adReadH5adPath(path))" in text
    assert 'back.Get("X", mojolearn.Keyword("key", mojolearn.Str("")))' in text
    assert 'mojolearn.ImportModel(mojolearn.ImportModelSource(mojolearn.Str("mnist-12-opset13.onnx")))' in text
    assert "digest(\"state_import_model\", \"Plus214_Output_0\", o.Items[0].Array)" in text
    # (lane w705b) the list of inputs, and the output by its place
    assert "x0 := []int64{101, " in text and "x0 := make([]float32, 150528)" in text
    assert ('{"input_ids": &mojolearn.Tensor[int64]{Extents: []int{1, 16}, Data: x0}, '
            '"attention_mask": &mojolearn.Tensor[int64]{Extents: []int{1, 16}, Data: x1}})') in text
    assert "digest(\"state_import_bert\", \"pooler_output\", o.Items[1].Array)" in text
    assert ("mojolearn.AdaptersSingleCellRun(mojolearn.AdaptersSingleCellRunFunction(%s), "
            "mojolearn.AdaptersSingleCellRunArguments(%s), mojolearn.AdaptersSingleCellRunContainer(d))"
            % (STEP, STEP_ARGUMENTS)) in text
    # (lane w669) the text element: Go's Labels set, its get (a TEXT field reads as Labels) digested as the list
    assert 'd.Set(mojolearn.Labels{"a", "bb", "", "ccc", "dddd", "eeeee"}, nil, "var", "gene_name")' in text
    assert "} else if l, ok := o.Array.(mojolearn.Labels); !ok {" in text
    assert 'digestTexts("state_h5ad_round_trip", "var.gene_name", []string(l))' in text


def test_julia(states):
    from adapter_templates import julia_template as jl
    offered = {"SingleCellData": {"julia_name": "SingleCellData"}}
    by_path = {p: {"julia_module": p.rsplit(".", 1)[0] if "." in p else "", "julia_name": p.split(".")[-1]}
               for p in ("adapters.h5ad.write_h5ad", "adapters.h5ad.read_h5ad", "import_model",
                         "adapters.single_cell.run")}
    methods = {e["name"]: {m["name"]: m for m in e["methods"]} for e in PLANS["estimators"]}
    text = "\n".join(jl._xl_states_jl(PLANS, offered, by_path, methods))
    assert 'ML.set(data, permutedims(reshape(Float64[0.5, -1.5], 2, 1)); slot = "obsm", key = "X_pca")' in text
    # (lane w657a) the workflow step, `function` the generated var"function" keyword
    assert ('ML.adapters.single_cell.run(; var"function" = %s, arguments = %s, container = data)'
            % (STEP, STEP_ARGUMENTS)) in text
    assert "back = ML.adapters.h5ad.read_h5ad(; path = path)" in text
    # (audit w651a: the inputs by name are the `arrays` keyword: runtime.jl _call_rich's named block; a Dict given by
    # position went as one array item)
    assert 'ML.run(program; arrays = Dict("Input3" => x0))' in text and "x0 = fill(Float32(0.5), 1, 1, 28, 28)" in text
    # (lane w705b) the list of inputs, and the output by its place
    assert 'ML.run(program; arrays = Dict("input_ids" => x0, "attention_mask" => x1))' in text
    assert "x0 = permutedims(reshape(Int64[101, " in text and " answer[2] : answer)" in text
    # (lane w669) the text element: a Vector{String} set, its get digested as the list (text_line)
    assert 'ML.set(data, String["a", "bb", "", "ccc", "dddd", "eeeee"]; slot = "var", key = "gene_name")' in text
    assert 'text_line("state_h5ad_round_trip", "var.gene_name", getproperty(ML.' in text


def test_r(states):
    from adapter_templates import r_template as rt
    by_path = {p: {"name": p.split(".")[-1], "module": p.rsplit(".", 1)[0] if "." in p else ""}
               for p in ("adapters.h5ad.write_h5ad", "adapters.h5ad.read_h5ad", "import_model",
                         "adapters.single_cell.run")}
    methods = {e["name"]: {m["name"]: m for m in e["methods"]} for e in PLANS["estimators"]}
    text = "\n".join(rt._xl_states_r(PLANS, {"SingleCellData"}, by_path, methods))
    assert 'slot = "X", key = "", data = as_float32(matrix(' in text
    # (lane w657a) the workflow step, positional (`function` is a reserved word in R)
    assert "(%s, %s, d)" % (STEP, STEP_ARGUMENTS) in text
    assert "arrays = list(Input3 = x0)" in text and "as_float32(array(0.5, dim = c(1, 1, 28, 28)))" in text
    # (lane w705b) the list of inputs (R's own integers), and the output by its place
    assert "arrays = list(input_ids = x0, attention_mask = x1)" in text and "x0 <- matrix(c(101L, " in text
    assert "if (is.list(answer)) answer[[2L]] else answer" in text
    # (lane w669) the text element: a character vector set, its get digested as that vector (text_line)
    assert 'slot = "var", key = "gene_name", data = c("a", "bb", "", "ccc", "dddd", "eeeee"))' in text
    assert 'tryCatch(text_line("state_h5ad_round_trip", "var.gene_name", ' in text
    # (lane w675) the one-value text element: R's length-one character set, its get digested by text_line (which
    # hands digest as.array(v): a list of one, R's rule for a length-one vector)
    assert 'slot = "obs", key = "label", data = c("only"))' in text
    assert 'tryCatch(text_line("state_h5ad_round_trip", "obs.label", ' in text


def test_matlab(states):
    from adapter_templates import matlab_template as mt
    scd = {"name": "SingleCellData", "matlab_methods": [("set_", {"name": "set"}), ("get_", {"name": "get"})]}
    prog = {"name": "ImportedProgram", "matlab_methods": [("run", {"name": "run"})]}
    by_path = {p: {"matlab_parts": p.split(".")[:-1], "matlab_name": p.split(".")[-1]}
               for p in ("adapters.h5ad.write_h5ad", "adapters.h5ad.read_h5ad", "import_model",
                         "adapters.single_cell.run")}
    text = "\n".join(mt._xl_states_m(PLANS, [scd, prog], by_path, lambda case, expr: ["        A = %s;" % expr]))
    assert "d.set_('slot', 'obsm', 'key', 'X_pca', 'data', " in text
    # (lane w657a) the workflow step on the container
    assert ("mojolearn.adapters.single_cell.run('function', 'pp.normalize_total', 'arguments', "
            "'{\"target_sum\": 12.0, \"layer\": \"counts\"}', 'container', d);") in text
    assert "back = mojolearn.adapters.h5ad.read_h5ad('path', path);" in text
    assert "[outs{:}] = back.get_('slot', 'X', 'key', '');" in text and "outs = cell(1, 2);" in text
    assert "Y = p.run('arrays', X1);" in text and "ones(1, 1, 28, 28, 'single')" in text
    # (lane w705b) the list of inputs in input order, and the output by its place
    assert "Y = p.run('arrays', {X1, X2});" in text and "Y = Y{2};" in text
    assert "X1 = reshape(int64([101 1996 " in text
    # (lane w669) the text element: a cell array of char set, its get digested as that list (TEXT, count x 1)
    assert "d.set_('slot', 'var', 'key', 'gene_name', 'data', {'a', 'bb', '', 'ccc', 'dddd', 'eeeee'});" in text
    assert "t = mojolearn.Model.call_function('digest', dspec, 'value', A);" in text
    assert ("fprintf('XLANG\\t%s\\t%s\\t%s\\tTEXT\\t%dx1\\n', 'state_h5ad_round_trip', part, reshape(char(t), 1, []), "
            "numel(A));") in text


def test_lean(states, monkeypatch):
    from adapter_templates import lean_template as ln
    monkeypatch.setattr(ln, "lean_offered", lambda _p: ([
        {"name": "SingleCellData", "offered_methods": [{"name": "set", "lean_name": "set"},
                                                       {"name": "get", "lean_name": "get"}]},
        {"name": "ImportedProgram", "offered_methods": [{"name": "run", "lean_name": "run"}]}], []))
    monkeypatch.setattr(ln, "module_namespaces", lambda _p, _c: {})
    monkeypatch.setattr(ln, "lean_functions", lambda _p, _n, _c: ([
        {"path": "adapters.h5ad.write_h5ad", "lean_namespace": "Adapters.H5ad", "lean_name": "writeH5ad"},
        {"path": "adapters.h5ad.read_h5ad", "lean_namespace": "Adapters.H5ad", "lean_name": "readH5ad"},
        {"path": "import_model", "lean_namespace": "", "lean_name": "importModel"},
        {"path": "adapters.single_cell.run", "lean_namespace": "Adapters.SingleCell", "lean_name": "run"}], []))
    defs, calls = ln._xl_states_lean(PLANS)
    text = "\n".join(defs)
    assert "let back ← Mojolearn.Adapters.H5ad.readH5ad (path := Arg.given (.text path))" in text
    # (lane w657a) the workflow step on the container
    assert ("let _ ← Mojolearn.Adapters.SingleCell.run (function := Arg.given (.text %s)) (arguments := Arg.given "
            "(.text %s)) (container := Arg.given (.estimator d.model))" % (STEP, STEP_ARGUMENTS)) in text
    assert "(adata := Arg.given (.estimator d.model))" in text
    # (audit w651a: the answers read with the runtime's Value.field? / Value.items?; no fieldOf / firstItem copy)
    assert 'digestOf "state_h5ad_round_trip" "obsm.X_pca" ((Value.field? got "data").getD Value.none)' in text
    assert 'let answer ← Mojolearn.ImportedProgram.run p #[("Input3", x0)]' in text
    # (lane w705b) the list of inputs, and the output by its place
    assert 'let answer ← Mojolearn.ImportedProgram.run p #[("input_ids", x0), ("attention_mask", x1)]' in text
    assert "(((Value.items? answer).bind (fun xs => xs[1]?)).getD answer)" in text
    assert "(((Value.items? answer).bind (fun xs => xs[0]?)).getD answer)" in text
    assert "def fieldOf" not in text and "def firstItem" not in text
    assert calls == ["  stateCase%d ran" % k for k in range(4)]
    # (lane w669) the text element: NDArray.ofStrings set, its get (Value.texts) digested as that list (digestTexts)
    assert ('let _ ← Mojolearn.SingleCellData.set d (← IO.ofExcept (NDArray.ofStrings #["a", "bb", "", "ccc", "dddd", '
            '"eeeee"])) (slot := (Arg.given (.text "var"))) (key := (Arg.given (.text "gene_name")))') in text
    assert 'digestTexts "state_h5ad_round_trip" "var.gene_name" ((Value.field? got "data").getD Value.none)' in text
    assert "def digestTexts (name part : String) (v : Value) : IO Unit := do" in ln.CROSS_LANGUAGE_LEAN


def test_mojo(states):
    from adapter_templates import mojo_template as mj
    # (lane w658: the real tables: every one of these methods is "call": "admit" in the manifest, so the struct writes
    # it from `admit_methods` (admit_method_text) and none is in `offered_methods`, the X-typed forms)
    offered = {e["name"]: dict(e, offered_methods=[], named_methods=[], admit_methods=e["methods"])
               for e in PLANS["estimators"]}
    defs, calls, structs, imports = mj._xl_states_mojo(PLANS, offered)
    text = "\n".join(defs)
    assert "MemberMatrix(Int(e1.unsafe_ptr()), 1, 2, MEMBER_F64), MemberMatrix(), slot=String(\"obsm\")" in text
    assert "var data = SingleCellData()" in text and "var back = SingleCellData(wrapped=answered.member())" in text
    # (AGENTS.md part 6: no local named `read`)
    assert "var read_answer = function_call(" in text and "var read = " not in text
    # (lane w657a) the workflow step on the container, before the write
    assert ("step_values.append(named_text(String(%s)))" % STEP_ARGUMENTS) in text
    assert text.index('function_id("adapters.single_cell.run")') < text.index('function_id("adapters.h5ad.write_h5ad")')
    # (audit w651a: the generated run, its rank-4 input in its stated extents: MemberMatrix.with_shape; no hand-made
    # Member.call_admit_arrays)
    assert "arrays.append(MemberMatrix(Int(x0.unsafe_ptr()), 784, 0, MEMBER_F32).with_shape(extents0))" in text
    # (lane w705b) the list of inputs, and the output by its place
    assert "arrays.append(MemberMatrix(Int(x1.unsafe_ptr()), 1, 16, MEMBER_I64))" in text
    assert 'var array_keys: List[String] = ["input_ids", "attention_mask"]' in text
    assert "_ = len(x0) + len(x1)" in text and "_ = len(x0) + len(extents0)" in text
    assert 'field_array(answer, String("outputs.1"), "F32")' in text
    assert "var answer = program.run(array_keys, arrays)" in text and "call_admit_arrays" not in text
    assert 'field_array(answer, String("outputs.0"), "F32")' in text
    assert [c[0] for c in calls] == ["state_case_%d" % k for k in range(4)] and "ImportedProgram" in structs
    assert "from std.os import mkdir, remove, rmdir" in imports and not any("MEMBER_OP_" in i for i in imports)
    # (lane w669) the text element: a List[String] packed once (text_labels) and viewed (text_matrix) at its set, both
    # named again after the last call; its get's NamedOutputs.texts digested as that list (digest_texts)
    assert 'var e3: List[String] = ["a", "bb", "", "ccc", "dddd", "eeeee"]' in text and "var t3 = text_labels(e3)" in text
    assert '_ = data.set(text_matrix(t3, 6), MemberMatrix(), slot=String("var"), key=String("gene_name"))' in text
    assert "_ = len(e0) + len(e1) + len(e2) + len(e3) + len(t3.block)" in text
    assert 'digest_texts("state_h5ad_round_trip", "var.gene_name", got.texts(String("data")))' in text
    assert "from mojo_api.member import text_labels, text_matrix" in imports
    assert "def digest_texts(name: String, part: String, values: List[String]) raises:" in mj.CROSS_LANGUAGE_MOJO_HELPERS


#: (lane w658) the manifest's own rows (src/capi/mojolearn_api.json, docs left out): SingleCellData.set's SEVEN arrays,
#: every method "call": "admit", ImportedProgram.run one variadic named block; SingleCellData takes no parameter
REAL = {
    "functions": PLANS["functions"],
    "estimators": [
        {"name": "SingleCellData", "params": [], "methods": [
            {"name": "set", "public": "set", "op": "PREDICT", "query": 0, "hidden": False, "call": "admit", "inputs": [],
             "arrays": [{"name": "data", "optional": False, "variadic": False}]
             + [{"name": n, "optional": True, "variadic": False}
                for n in ("indices", "indptr", "offsets", "categories", "category_offsets", "mask")],
             "params": [{"name": "slot", "required": True}, {"name": "key"}],
             "outputs": [{"name": "none", "kind": "none"}]},
            {"name": "get", "public": "get", "op": "PREDICT", "query": 1, "hidden": False, "call": "admit", "inputs": [],
             "arrays": [], "params": [{"name": "slot", "required": True}, {"name": "key"}, {"name": "take"}],
             "outputs": [{"name": n} for n in ("kind", "data", "indices", "indptr", "categories", "mask", "shape",
                                               "ordered")]}]},
        {"name": "ImportedProgram", "params": [], "methods": [
            {"name": "run", "public": "run", "op": "PREDICT", "query": 2000, "hidden": False, "call": "admit",
             "inputs": [], "arrays_named": True,
             "arrays": [{"name": "arrays", "optional": False, "variadic": True}], "params": [],
             "outputs": [{"name": "outputs", "kind": "data", "dtype": "F32", "per_output": True}]}]}],
}


def _real_states(monkeypatch):
    del cl.GAPS[:]
    made = cl.state_cases(REAL)
    monkeypatch.setattr(cl, "state_cases", lambda _plans: made)
    return made


def test_mojo_reads_the_structs_admit_methods(monkeypatch):
    # lane w658 (the orchestrator's generator run printed "CROSS_LANGUAGE GAP state_h5ad_round_trip: the Mojo adapter
    # offers no SingleCellData set / get, write_h5ad or read_h5ad" and "... state_import_model: the Mojo adapter offers
    # no import_model or ImportedProgram run"): the methods are the struct's ADMIT methods (estimators_text writes
    # `admit_methods` with admit_method_text), never in `offered_methods`; the runner calls them in that form
    from adapter_templates import mojo_template as mj
    _real_states(monkeypatch)
    offered = {e["name"]: dict(e, offered_methods=[], named_methods=[], admit_methods=e["methods"])
               for e in REAL["estimators"]}
    defs, calls, _structs, _imports = mj._xl_states_mojo(REAL, offered)
    text = "\n".join(defs)
    assert not cl.GAPS, cl.GAPS
    # set: its seven arrays by position (the element, six absent MemberMatrix()), then slot= / key=
    assert ("        _ = data.set(MemberMatrix(Int(e1.unsafe_ptr()), 1, 2, MEMBER_F64), " + "MemberMatrix(), " * 6
            + 'slot=String("obsm"), key=String("X_pca"))') in text
    assert '            var got = back.get(slot=String("obsm"), key=String("X_pca"))' in text
    assert "    var answer = program.run(array_keys, arrays)" in text
    assert [c[0] for c in calls] == ["state_case_%d" % k for k in range(4)]
    # a struct that writes none of them (no admit and no named form) is still the gap, named
    bare = {e["name"]: dict(e, offered_methods=e["methods"], named_methods=[], admit_methods=[])
            for e in REAL["estimators"]}
    mj._xl_states_mojo(REAL, bare)
    assert sorted(cl.GAPS) == [
        ("state_h5ad_round_trip", "the Mojo adapter offers no SingleCellData set / get, write_h5ad, read_h5ad or "
                                  "adapters.single_cell.run")] + [
        (name, "the Mojo adapter offers no import_model or ImportedProgram run")
        for name in ("state_import_bert", "state_import_mobilenet", "state_import_model")]
    del cl.GAPS[:]


def test_rust_reads_the_structs_it_wrote(monkeypatch):
    # lane w658 (the run printed "CROSS_LANGUAGE GAP state_h5ad_round_trip: the Rust adapter writes no write_h5ad,
    # read_h5ad or SingleCellData"): SingleCellData has no parameter, so it never enters FORMS["estimators"] (filled per
    # setter); the crate's struct is STATE_TYPES' and its methods METHODS_WRITTEN's
    from adapter_templates import rust_template as rs
    _real_states(monkeypatch)
    fns = {"adapters.h5ad.write_h5ad": {"ident": "write_h5ad", "module": "adapters.h5ad",
                                        "required": [("filepath", "&str", "filepath"),
                                                     ("adata", "impl Into<Value>", "adata")]},
           "adapters.h5ad.read_h5ad": {"ident": "read_h5ad", "module": "adapters.h5ad",
                                       "required": [("path", "&str", "path")]},
           "import_model": {"ident": "import_model", "module": "", "required": [("source", "impl Into<Value>", "source")]},
           # (lane w657: the h5ad case runs one workflow step)
           "adapters.single_cell.run": {"ident": "run", "module": "adapters.single_cell",
                                        "required": [("function", "&str", "function"), ("arguments", "&str", "arguments"),
                                                     ("container", "impl Into<Value>", "container")]}}
    monkeypatch.setitem(rs.FORMS, "functions", fns)
    monkeypatch.setitem(rs.FORMS, "estimators", {})
    monkeypatch.setattr(rs, "STATE_TYPES", {"SingleCellData": "SingleCellData", "ImportedProgram": "ImportedProgram"})
    monkeypatch.setattr(rs, "METHODS_WRITTEN", {"SingleCellData": {"set", "get", "keys", "describe"},
                                                "ImportedProgram": {"run", "run_torch", "save"}})
    text = "\n".join(rs._xl_states_rs(REAL))
    assert not cl.GAPS, cl.GAPS
    assert "            let data = mojolearn::SingleCellData::builder().build()?;" in text
    assert ('            data.set(ArrayRef::new(&e1, &[1, 2])?, ' + "None, " * 6
            + '&Options::new().keyword("slot", "obsm").keyword("key", "X_pca"))?;') in text
    assert "mojolearn::functions::adapters::h5ad::read_h5ad(&path).call()" in text
    # a class the crate did not write as a struct (or whose set it LEFT) is still the gap, named
    monkeypatch.setattr(rs, "METHODS_WRITTEN", {"SingleCellData": {"get"}, "ImportedProgram": {"run"}})
    rs._xl_states_rs(REAL)
    assert cl.GAPS == [("state_h5ad_round_trip", "the Rust adapter writes no write_h5ad, read_h5ad, adapters.single_cell.run or SingleCellData")]
    del cl.GAPS[:]
    monkeypatch.setattr(rs, "STATE_TYPES", {"SingleCellData": "SingleCellData"})
    monkeypatch.setattr(rs, "METHODS_WRITTEN", {"SingleCellData": {"set", "get"}})
    rs._xl_states_rs(REAL)
    assert cl.GAPS == [(name, "the Rust adapter writes no import_model or ImportedProgram run")
                       for name in ("state_import_model", "state_import_mobilenet", "state_import_bert")]
    del cl.GAPS[:]
