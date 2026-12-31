# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""tools/ops/gen_catalog_languages.py over a manifest of one estimator and one function (cluster.KMeans and metrics.r2_score,
as src/capi/mojolearn_api.json states them): each language's views, the files, the portability records, the pages.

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

import gen_catalog_languages as gcl  # noqa: E402
from adapter_templates import views  # noqa: E402

NAMES = [row[0] for row in gcl.LANGUAGES]
KMEANS, R2 = gcl.SHOWN
INDEX = [(KMEANS, "cluster"), (R2, "metrics")]


@pytest.fixture(scope="module")
def sources():
    manifest = json.loads(gcl.MANIFEST.read_text())
    manifest["estimators"] = [e for e in manifest["estimators"] if e["name"] == "KMeans"]
    manifest["functions"] = [f for f in manifest["functions"] if f["path"] == R2]
    assert len(manifest["estimators"]) == 1 and len(manifest["functions"]) == 1
    return manifest, None, None


@pytest.fixture(scope="module")
def made(sources):
    return gcl.language_views(sources, workers=1)


@pytest.mark.parametrize("name", NAMES)
def test_a_language_has_both_views_with_every_field(made, name):
    assert sorted(made[name]) == [KMEANS, R2]
    for path, view in made[name].items():
        assert list(view) == list(views.VIEW_FIELDS) and views.problems(view) == []
        assert (view["path"], view["language"]) == (path, name)
        for field in ("install", "import", "inputs", "errors", "lifetime", "example"):
            assert view[field].strip(), field
    model, function = made[name][KMEANS], made[name][R2]
    assert (model["kind"], function["kind"]) == ("estimator", "function")
    assert model["construct"] and "fit" in model["calls"] and "predict" in model["calls"]
    assert not function["construct"] and list(function["calls"]) == ["call"]
    assert "<version>" not in model["install"]
    # the example is made of the view's own call
    assert model["calls"]["fit"] in model["example"] and function["calls"]["call"] in function["example"]


def test_the_languages_own_spelling(made):
    assert made["julia"][KMEANS]["calls"]["fit"] == "fit!(model, X)"
    assert "mojolearn::KMeans::Params" in made["cpp"][KMEANS]["construct"]
    assert "NewKMeans(" in made["go"][KMEANS]["construct"] and ".Fit(" in made["go"][KMEANS]["calls"]["fit"]
    assert "KMeans::builder()" in made["rust"][KMEANS]["construct"]
    assert "mojolearn_member_call_named(" in made["c"][KMEANS]["calls"]["predict"]


def test_the_views_do_not_depend_on_the_workers(sources, made):
    assert gcl.language_views(sources, workers=2 * len(NAMES) + 1) == made


def test_a_language_without_a_renderer_is_refused():
    planted = ("cobol", "COBOL", "adapter_templates.views", "mojolearn", "none", ".cob")
    with pytest.raises(gcl.CatalogError) as why:
        gcl.language_views((None, None, None), gcl.LANGUAGES + (planted,), workers=1)
    assert "cobol" in str(why.value) and "describe_view" in str(why.value)


def test_a_wrong_view_is_refused(made):
    row, view = gcl.LANGUAGES[0], dict(made["python"][R2])
    del view["errors"]
    with pytest.raises(gcl.CatalogError, match="no field errors"):
        gcl.whole_view(row, view, "1.0")


def test_the_files_are_found_by_the_index_and_checked(made, tmp_path):
    files, notes = gcl.view_files(made, INDEX)
    for name in NAMES:
        lines = files["languages/%s/index.tsv" % name].decode().splitlines()
        assert [line.split("\t")[0] for line in lines] == [KMEANS, R2]
        for line, (path, domain) in zip(lines, INDEX):
            _path, offset, length = line.split("\t")
            held = files["languages/%s/%s.jsonl" % (name, domain)][int(offset):int(offset) + int(length)]
            assert json.loads(held) == made[name][path]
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
    files, notes = gcl.view_files(made, INDEX[:1])
    assert not any(name.endswith("metrics.jsonl") for name in files)
    assert sum("does not list" in note for note in notes) == len(NAMES)


def test_no_catalog_is_refused(tmp_path):
    with pytest.raises(gcl.CatalogError, match="gen_catalog.py"):
        gcl.read_index(tmp_path)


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
            assert made[name][path]["example"] in text and "`%s`" % path in text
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
