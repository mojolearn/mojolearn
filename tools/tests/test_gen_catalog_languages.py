# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""tools/ops/gen_catalog_languages.py over a manifest of one estimator and two functions (cluster.KMeans, metrics.r2_score, and
integrate.solve_ivp, one of whose values Python requires though the core has a default for it), as src/capi/mojolearn_api.json
states them: each language's views and words, the files, the portability records, the pages.

    python3 -m pytest -q tools/tests/test_gen_catalog_languages.py

That the generated bindings are what they were is not repeated here: `python3 tools/ops/gen_adapters.py --check` and
`python3 tools/ops/gen_core_header.py --check` (merge_checks.sh, `schema`) compare every generated file with the committed one.
The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_catalog_languages as gcl  # noqa: E402
import manifest_facts  # noqa: E402
from adapter_templates import views  # noqa: E402

NAMES = [row[0] for row in gcl.LANGUAGES]
WORDS = {row[0]: gcl.writer(row).VIEW for row in gcl.LANGUAGES}
KMEANS, R2 = gcl.SHOWN
SOLVE = "integrate.solve_ivp"
INDEX = [(KMEANS, "cluster"), (SOLVE, "integrate"), (R2, "metrics")]
#: {language: (KMeans made, its fit, solve_ivp's statement before its call, the end of its call)}, as the binding in the tree
#: declares them: fun is an argument in Python, R, MATLAB and Lean, a keyword in Julia, a setter in Rust, an option in Go, a field
#: in C++ and a named value in C and Mojo
SPELLED = {
    "python": ("model = mojolearn.cluster.KMeans()", "model.fit(X)", "", "mojolearn.integrate.solve_ivp(fun, t_span, y0)"),
    "c": ("&family, &model)) fail();", "MOJOLEARN_OP_FIT, X, rows, cols, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, ",
          'const char *keys[] = {"fun"};\nconst char *array_keys[] = {"t_span", "y0"};', ", NULL, 0, &result)"),
    "cpp": ("mojolearn::KMeans::Params settings;\nmojolearn::KMeans model(settings);", "model.fit(X)",
            "mojolearn::integrate::solve_ivp_params settings;\nsettings.fun = fun;",
            "mojolearn::integrate::solve_ivp(t_span, y0, " + "mojolearn::Input(), " * 4 + "settings)"),
    "rust": ("let mut model = KMeans::builder().build()?;", "model.fit(x)?", "",
             "mojolearn::functions::integrate::solve_ivp(t_span, y0).fun(fun).call()?"),
    "go": ("model, err := mojolearn.NewKMeans(mojolearn.KMeansParams{})", "model.Fit(x)", "",
           "mojolearn.IntegrateSolveIvp(tSpan, y0, nil, nil, nil, nil, mojolearn.IntegrateSolveIvpFun(fun))"),
    "julia": ("model = KMeans()", "fit!(model, X)", "", "Mojolearn.Integrate.solve_ivp(t_span, y0, fun = fun)"),
    "r": ("model <- k_means()", "fit(model, X)", "", "$solve_ivp(fun, t_span, y0)"),
    "matlab": ("model = mojolearn.KMeans();", "model.fit(X)", "", "mojolearn.integrate.solve_ivp(fun, t_span, y0)"),
    "lean": ("let model ← KMeans.new {}", "model.fit X", "", "Mojolearn.Integrate.solveIvp «fun» tSpan y0"),
    "mojo": ("var model = KMeans()", "model.fit(x, rows, cols)", "",
             'function_call(function_id("integrate.solve_ivp"), keys, values, array_keys, arrays)'),
}
#: where a language reads a refusal's stable code: (its runtime's file, the definition its words name)
CODE_OF = {
    "python": ("python_capi/mojolearn_capi/_runtime.py", "e.code = "),
    "c": ("src/capi/mojolearn_core.h", "mojolearn_core_last_error_result(int64_t *result)"),
    "cpp": ("cpp/include/mojolearn/mojolearn.hpp", "std::string identifier() const"),
    "rust": ("rust/mojolearn/src/runtime.rs", "pub fn code(&self) -> &str"),
    "go": ("go/mojolearn/runtime.go", "func (e *Error) Code() string"),
    "julia": ("julia/Mojolearn.jl/src/runtime.jl", "s === :code"),
    "r": ("r/mojolearn/R/frames.R", "code = .ml_code("),
    "matlab": ("matlab/mojolearn/+mojolearn/Error.m", "get.Code(obj)"),
    "lean": ("lean/Mojolearn/Runtime.lean", "def errorCode : IO String"),
    "mojo": ("src/mojo_api/capi_pack.mojo", "def error_details() raises"),
}


@pytest.fixture(scope="module")
def manifest():
    # (the facts from the tests' one source of them: a checkout's manifest may be from before the youngest, until it is regenerated)
    held = manifest_facts.with_facts(gcl.read_manifest())
    held["estimators"] = [e for e in held["estimators"] if e["name"] == "KMeans"]
    held["functions"] = [f for f in held["functions"] if f["path"] in (R2, SOLVE)]
    assert len(held["estimators"]) == 1 and len(held["functions"]) == 2
    return held


@pytest.fixture(scope="module")
def made(manifest):
    return gcl.language_views(manifest, workers=1)


@pytest.mark.parametrize("name", NAMES)
def test_a_language_has_every_view_with_every_field(made, name):
    assert sorted(made[name]) == [KMEANS, SOLVE, R2]
    assert made[name][SOLVE].view is None  # (a whole view comes back for the page's operations alone)
    for path in gcl.SHOWN:
        view = made[name][path].view
        assert set(view) == set(views.VIEW_FIELDS) and views.problems(view) == [] and view["path"] == path
    model, function = made[name][KMEANS].view, made[name][R2].view
    assert (model["kind"], function["kind"]) == ("estimator", "function")
    assert (model["run"], model["keep"], function["run"], function["keep"]) == ("fit", "predict", "", "call")
    assert list(function["calls"]) == ["call"]


@pytest.mark.parametrize("name", NAMES)
def test_a_view_spells_what_the_binding_declares(made, name):
    construct, fit, before, call = SPELLED[name]
    model, solve = json.loads(made[name][KMEANS].line), json.loads(made[name][SOLVE].line)
    assert model["construct"].endswith(construct)
    assert fit in model["calls"]["fit"] if name == "c" else fit == model["calls"]["fit"]
    assert solve["calls"]["call"].endswith(call) and solve.get("construct", "").endswith(before)
    assert bool(solve.get("construct")) == bool(before)


def test_a_fit_in_c_names_the_operation_it_also_writes(made):
    """The flags' query field of fit_predict is the operation itself (mojolearn_core.h: "the flags' query field is the method's
    *fit_output"), not a query word + 1."""
    call = json.loads(made["c"][KMEANS].line)["calls"]["fit_predict"]
    assert "(family, model, MOJOLEARN_OP_FIT, X, " in call and call.endswith("MOJOLEARN_OP_PREDICT, NULL, &result)")


@pytest.mark.parametrize("name", NAMES)
def test_a_line_repeats_nothing_and_its_example_is_whole(made, name):
    words = WORDS[name]
    for path in (KMEANS, SOLVE, R2):
        line = json.loads(made[name][path].line)
        assert set(line) <= set(views.LINE_FIELDS) and all(line.values()) and line.get("import") != words["import"]
        text = views.program(words, line)
        assert line["calls"][line.get("keep", "call")] in text and "%s" not in text
        assert line.get("import", words["import"]) in text
    assert made[name][KMEANS].view["calls"]["fit"] in views.program(words, json.loads(made[name][KMEANS].line))


def test_the_program_of_a_line():
    words = {"import": "use it", "make": "%s!", "run": "do %s", "keep": "a = %s"}
    assert views.program(words, {"construct": "m", "calls": {"fit": "f", "predict": "p"}, "run": "fit", "keep": "predict"}) == (
        "use it\nm!\ndo f\na = p")
    assert views.program(words, {"import": "use that", "calls": {"call": "c"}}) == "use that\na = c"
    assert views.program(dict(words, **{"import": ""}), {"construct": "m"}) == "m!"
    assert views.program(words, {"limitations": ["call: no form"]}) == ""


def test_the_shortest_call_of_a_declaration():
    """Python's items are given and what follows them goes by name; R's dots and a **kwargs are no argument."""
    assert views.required_call("*arrays, size, seed=None, **kw", "bare", "%s=%s") == "*arrays, size=size"
    assert views.required_call("x, ..., k = 3, by", "bare") == "x, by = by"
    assert views.required_call("t, y0; fun, method = nothing, kwargs...", "bare") == "t, y0, fun = fun"


@pytest.mark.parametrize("name", NAMES)
def test_the_words_name_what_the_runtime_defines(name):
    """How a language's words say its stable code is read is what its runtime has."""
    file, defined = CODE_OF[name]
    assert defined in (ROOT / file).read_text(encoding="utf-8")
    assert "NOT_FITTED" in WORDS[name]["errors"] and set(WORDS[name]["arrays"]) == set(views.ARRAY_KINDS)


def test_the_views_do_not_depend_on_the_workers(manifest, made):
    assert gcl.language_views(manifest, workers=2 * len(NAMES) + 1) == made


def test_a_language_without_a_renderer_is_refused():
    planted = ("cobol", "COBOL", "adapter_templates.views", "mojolearn", "none", ".cob")
    with pytest.raises(gcl.CatalogError) as why:
        gcl.language_views(None, gcl.LANGUAGES + (planted,), workers=1)
    assert "cobol" in str(why.value) and "describe_view" in str(why.value)


def test_a_manifest_from_before_a_fact_is_refused_in_words(manifest):
    old = {key: value for key, value in manifest.items() if key != "error_identifiers"}
    with pytest.raises(gcl.CatalogError) as why:
        gcl.language_views(old, workers=1)
    assert "error_identifiers" in str(why.value) and "gen_member_schema.py" in str(why.value)


def test_a_wrong_view_and_wrong_words_are_refused(made):
    row, view = gcl.LANGUAGES[0], dict(made["python"][R2].view)
    del view["calls"]
    with pytest.raises(gcl.CatalogError, match="no field calls"):
        gcl.checked_line(row, WORDS["python"], view)
    words = dict(WORDS["python"], keep="answer", arrays={"complex": "x"}, errors="")
    assert views.words_problems(words) == ["keep holds no %s", "arrays has a kind complex", "errors is empty"]
    assert views.words_problems({k: v for k, v in words.items() if k != "make"}) == ["no field make"]


def test_a_language_whose_lines_are_too_long_is_refused():
    gcl.over_budget({"go": gcl.BUDGET, "c": 12.5})
    with pytest.raises(gcl.CatalogError, match="rust %d" % (gcl.BUDGET + 1)):
        gcl.over_budget({"go": gcl.BUDGET, "rust": gcl.BUDGET + 1})


def test_the_files_are_found_by_the_index_and_checked(made, tmp_path):
    files, notes, averages = gcl.view_files(made, INDEX, "9.8.7")
    for row in gcl.LANGUAGES:
        name, said = row[0], json.loads(files["languages/%s/language.json" % row[0]])
        assert (said["language"], said["title"], said["package"], said["version"]) == (name, row[1], row[3], "9.8.7")
        assert {k: said[k] for k in views.WORDS} == WORDS[name] and "<version>" not in said["install"]
        lines = files["languages/%s/index.tsv" % name].decode().splitlines()
        assert [line.split("\t")[0] for line in lines] == [path for path, _domain in INDEX]
        for line, (path, domain) in zip(lines, INDEX):
            _path, offset, length = line.split("\t")
            held = files["languages/%s/%s.jsonl" % (name, domain)][int(offset):int(offset) + int(length)]
            assert held == made[name][path].line
        assert averages[name] == pytest.approx(sum(len(made[name][path].line) + 1 for path, _domain in INDEX) / 3)
    assert not any("does not list" in note for note in notes)
    gcl.write(files, tmp_path, gcl.on_disk(tmp_path))
    assert gcl.differences(files, gcl.on_disk(tmp_path)) == []
    (tmp_path / "languages" / "julia" / "gone.jsonl").write_text("{}\n")
    (tmp_path / "languages" / "go" / "cluster.jsonl").write_text("{}\n")
    (tmp_path / "languages" / "c" / "index.tsv").unlink()
    (tmp_path / "facets.tsv").write_text("another generator's\n")
    assert gcl.differences(files, gcl.on_disk(tmp_path)) == [
        "languages/c/index.tsv is missing", "languages/julia/gone.jsonl is no longer written",
        "languages/go/cluster.jsonl differs"]
    gcl.write(files, tmp_path, gcl.on_disk(tmp_path))
    assert gcl.differences(files, gcl.on_disk(tmp_path)) == [] and (tmp_path / "facets.tsv").is_file()


def test_a_name_the_catalog_does_not_list_is_not_written(made):
    files, notes, _averages = gcl.view_files(made, INDEX[:1], "9.8.7")
    assert not any(name.endswith("metrics.jsonl") for name in files)
    assert sum("does not list" in note for note in notes) == len(NAMES)


def test_a_languages_own_package_has_its_views_alone(manifest):
    one = tuple(row for row in gcl.LANGUAGES if row[0] == "julia")
    made = gcl.language_views(manifest, one, workers=1)
    files, _notes, _averages = gcl.view_files(made, INDEX, "9.8.7", one)
    assert sorted(files) == ["languages/julia/%s" % n for n in (
        "cluster.jsonl", "index.tsv", "integrate.jsonl", "language.json", "metrics.jsonl")]


def test_no_catalog_is_refused(tmp_path):
    with pytest.raises(gcl.CatalogError, match="gen_catalog.py"):
        gcl.read_index(tmp_path)


def test_a_catalog_of_another_build_is_refused(tmp_path):
    here = {"package_version": "9.8.7", "schema_hash": 7}
    gcl.same_build(tmp_path, here)  # (one that says nothing of its build is taken as it is)
    (tmp_path / "installed.json").write_text('{"package_version": "9.8.7", "schema_hash": 7}')
    gcl.same_build(tmp_path, here)
    with pytest.raises(gcl.CatalogError, match="schema_hash 7, not 8"):
        gcl.same_build(tmp_path, dict(here, schema_hash=8))


def test_the_languages_file():
    head, *lines = gcl.languages_file("9.8.7").decode().splitlines()
    assert head.split("\t")[0] == "name" and [line.split("\t")[0] for line in lines] == NAMES
    assert all(len(line.split("\t")) == len(head.split("\t")) for line in lines) and "<version>" not in "".join(lines)


# ---- portability


def rows(data):
    head, *lines = data.decode().splitlines()
    assert head.split("\t") == list(gcl.COLUMNS)
    out = [dict(zip(gcl.COLUMNS, line.split("\t"))) for line in lines]
    assert all(all(r.values()) and len(r) == len(gcl.COLUMNS) for r in out)
    return out


@pytest.fixture
def tree(tmp_path):
    """The sources the portability records are read from, in a directory a test may change; no record in it."""
    named = {"src/core/verify_coverage.tsv", "src/core/verify_run.mojo"}
    for _what, where, _check, constants, _rule, words in gcl.REFUSALS:
        named |= {where} | {c[0] for c in constants} | ({words[0]} if words else set())
    named |= {"docs/verification/" + procedure for _what, _record, procedure in gcl.RECORDS}
    for name in named:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    return tmp_path


def test_portability_says_only_what_a_source_says(tree):
    held = rows(gcl.portability_file(tree))
    assert {r["supported"] for r in held} == {"yes", "no", "unknown"}
    version = gcl._constant(tree, gcl._META, "META_ARCHIVE_VERSION")
    assert any(r["what"] == "model file" and r["supported"] == "no" and version in r["version_rule"] for r in held)
    for r in held:
        if r["supported"] == "yes":  # (no record in this tree: the verify's own tests only, on one device)
            assert "mojolearn verify" in r["evidence"] and r["from_vendor"] == r["to_vendor"]
        elif r["supported"] == "no":
            assert "refuses it: \"" in r["evidence"] and "\"\"" not in r["evidence"]
    assert sum(r["supported"] == "unknown" for r in held) == len(gcl.RECORDS)


def test_a_passing_record_is_a_yes_and_a_failing_one_is_refused(tree):
    path = tree / "docs" / "verification" / "model-portability.json"
    record = {"status": "PASS", "date": "2026-12-31", "source": "nvidia", "target": "apple", "models": [{"model": "a_model"}]}
    path.write_text(json.dumps(record))
    got = [r for r in rows(gcl.portability_file(tree)) if r["what"] == "model file" and r["from_vendor"] != r["to_vendor"]]
    assert [(r["from_vendor"], r["to_vendor"], r["supported"]) for r in got] == [("nvidia", "apple", "yes")]
    assert "model-portability.json" in got[0]["evidence"] and "a_model" in got[0]["evidence"]
    path.write_text(json.dumps(dict(record, status="FAIL")))
    with pytest.raises(gcl.CatalogError, match="only a passing record"):
        gcl.portability_file(tree)


def test_the_records_of_languages_and_of_vendors(tree):
    folder = tree / "docs" / "verification"
    every = {name: [name] for name in NAMES}
    (folder / "cross-language-identity.json").write_text(json.dumps(
        {"status": "PASS", "date": "2026-12-31", "columns_claimed": ["cpu", "nvidia"], "ran_as": every}))
    (folder / "cross-vendor-training.json").write_text(json.dumps(
        {"status": "PASS", "date": "2026-12-31", "cases": [{"workers": [{"vendor": "cuda"}, {"vendor": "hip"}]}]}))
    held = rows(gcl.portability_file(tree))
    pairs = {what: [(r["from_vendor"], r["to_vendor"]) for r in held if r["what"] == what and r["supported"] == "yes"]
             for what in ("answer of a call", "training run")}
    assert pairs["answer of a call"] == [("cpu", "cpu"), ("cpu", "nvidia"), ("nvidia", "cpu"), ("nvidia", "nvidia")]
    assert pairs["training run"] == [("amd", "nvidia"), ("nvidia", "amd")]
    del every["lean"]
    (folder / "cross-language-identity.json").write_text(json.dumps(
        {"status": "PASS", "date": "2026-12-31", "columns_claimed": ["cpu"], "ran_as": every}))
    with pytest.raises(gcl.CatalogError, match="no run of lean"):
        gcl.portability_file(tree)


def test_a_check_that_is_gone_stops_the_run(tree):
    path = tree / gcl._META
    path.write_text(path.read_text().replace("if version != STATE_BLOB_VERSION:", "if False:"))
    with pytest.raises(gcl.CatalogError, match="has no check"):
        gcl.portability_file(tree)


def test_refusal_words_are_the_message_with_its_values_left_out():
    text = 'if a != B:\n    raise Error("ValueError: got (" + String(a)\n        + "); reads \\"" + "two" + "\\"")\n'
    assert gcl.refusal_words(text, 0, "x") == 'ValueError: got (...); reads "two"'


# ---- the pages


def test_a_page_is_made_of_the_views(made):
    pages = gcl.page_files(made, set())
    assert sorted(pages) == sorted("%s.md" % name for name in NAMES)
    for name in NAMES:
        text = pages["%s.md" % name].decode()
        for path in gcl.SHOWN:
            assert views.program(WORDS[name], json.loads(made[name][path].line)) in text and "`%s`" % path in text
        for kind, words in WORDS[name]["arrays"].items():
            assert ": %s.\n" % words in text, kind
        for heading in ("## Install", "## Conventions", "## An estimator", "## A function", "## Limitations"):
            assert text.count("\n%s\n" % heading) == 1
        assert "Every operation another language has is here." in text


def test_a_page_names_what_another_language_has_and_never_an_excluded_name(made):
    more = dict(made, julia=dict(made["julia"], **{"stats.shown": made["julia"][R2], "stats.hidden": made["julia"][R2]}))
    text = gcl.page_files(more, {"stats.hidden"})["go.md"].decode()
    assert "`stats.shown`" in text and "hidden" not in text
    lost = dict(made, go={R2: made["go"][R2]})
    with pytest.raises(gcl.CatalogError, match="the page of go"):
        gcl.page_files(lost, set())
