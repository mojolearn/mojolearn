# SPDX-License-Identifier: Apache-2.0
"""Self-tests of THE NAME RULE (tools/ops/adapter_templates/names.py) and the generator's name check
(tools/ops/check_adapter_names.py), lane adapter-names 2026-12-09. No language toolchain, no core, no generated file.

    python3 -m pytest -q tools/tests/test_adapter_names.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed; the parametrized cases run one
per language and kind.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import names  # noqa: E402
import check_adapter_names as chk  # noqa: E402

#: names no language may write bare: every reserved word of every language, and the non-identifier forms
ALL_WORDS = sorted(set().union(*names.RESERVED.values()) | names.GO_PREDECLARED | names.CPP_MACROS)
ODD = ["Class.method", "models.config", "a-b", "3d", "_x", "__x__", "x__y", "_Foo", "é", "naïve", "a b", "", ".",
       "x" * 80, "LanguageModelTrainer.parameter_registry"]


@pytest.mark.parametrize("lang", names.LANGS)
@pytest.mark.parametrize("kind", names.KINDS)
def test_every_word_gives_a_legal_name(lang, kind):
    """The one function of each language turns every reserved word of EVERY language and every odd name into a name
    legal in that language, for every kind."""
    bad = []
    for word in ALL_WORDS + ODD:
        emitted = names.ident(lang, word, kind)
        reason = names.legal(lang, emitted, kind)
        if reason:
            bad.append((word, emitted, reason))
    assert not bad, bad[:10]


@pytest.mark.parametrize("lang", names.LANGS)
def test_rule_is_deterministic_and_keeps_ordinary_names(lang):
    for word in ALL_WORDS + ODD:
        for kind in names.KINDS:
            assert names.ident(lang, word, kind) == names.ident(lang, word, kind)
    for ordinary in ("fit", "n_components", "KMeans", "alpha"):
        assert names.ident(lang, ordinary, "param") == ordinary
        assert not names.renamed(lang, ordinary, "function")


def test_the_two_seeds():
    # Julia: a class-scoped function is Class_method (never exported as written: `export A.b` does not parse)
    assert names.ident("julia", "LanguageModelTrainer.parameter_registry", "function") == \
        "LanguageModelTrainer_parameter_registry"
    assert names.legal("julia", "LanguageModelTrainer.parameter_registry", "function")
    # R: the Python method `repeat` is the generic repeat_model (the template's `_model` convention); a list key or a
    # formal keeps the core name, escaped
    assert names.ident("r", "repeat", "method") == "repeat_model"
    assert names.ident("r", "repeat", "key") == "`repeat`"
    assert names.legal("r", '"repeat"', "key") is None
    assert names.legal("r", "repeat", "key")
    assert names.legal("r", "`repeat`", "method")  # a definition is never back-quoted


def test_escapes_and_renames_per_language():
    assert names.ident("julia", "end", "keyword") == 'var"end"'
    assert names.ident("julia", "end", "function") == "end_"
    assert names.ident("lean", "attribute", "case_field") == "«attribute»"
    assert names.ident("lean", "attribute", "function") == "attribute_"
    assert names.ident("python", "lambda", "param") == "lambda_"
    assert names.ident("python", "Class.method", "function") == "Class__method"
    assert names.ident("rust", "type", "param") == "type_"
    assert names.ident("rust", "self", "param") == "self_"
    assert names.ident("cpp", "class", "param") == "class_"
    assert names.ident("cpp", "NULL", "constant") == "NULL_"
    assert names.ident("cpp", "a__b", "function") == "a_b"
    assert names.ident("cpp", "_Foo", "field") == "n_Foo"
    assert names.ident("go", "type", "param") == "typeArg"
    assert names.ident("go", "len", "param") == "lenArg"
    assert names.ident("mojo", "out", "param") == "out_value"
    assert names.ident("mojo", "match", "method") == "match_value"
    assert names.ident("matlab", "end", "method") == "end_"
    assert names.ident("r", "3d", "function") == "n3d"
    long = names.ident("matlab", "x" * 80, "function")
    assert len(long) == names.MATLAB_NAME_MAX and long == names.ident("matlab", "x" * 80, "function")
    assert names.renamed_doc("Class.method") == "Its core name is `Class.method`."


def test_check_fails_on_an_illegal_identifier_with_its_place():
    failures = chk.check_identifiers("r", [("package", "method", "repeat", "repeat")])
    assert len(failures) == 1
    assert "r:" in failures[0] and "package" in failures[0] and "repeat" in failures[0]
    failures = chk.check_identifiers("julia", [("package", "function", "A.b", "A.b")])
    assert failures and "julia" in failures[0]


def test_check_fails_on_a_collision():
    rows = [("package", "function", "fit_predict", "FitPredict"), ("package", "function", "fitPredict", "FitPredict")]
    failures = chk.check_identifiers("go", rows)
    assert len(failures) == 1 and "collides" in failures[0]
    # the same core name twice in one scope is no collision; two scopes never meet
    assert not chk.check_identifiers("go", rows[:1] * 2)
    assert not chk.check_identifiers("go", [rows[0], ("type:KMeans", "method", "fitPredict", "FitPredict")])


def test_python_one_name_over_an_array_form_and_a_tensor_form():
    """Python writes forward and forward_tensor as two private defs under one method: three names, no collision; two array
    forms of one name are no such pair."""
    template = chk.template_of("python")
    array = {"name": "forward", "public": "forward", "op": "TRANSFORM", "inputs": [{"name": "X"}], "params": []}
    tensor = {"name": "forward_tensor", "public": "forward", "admit": True, "arrays": [], "inputs": [],
              "params": [{"name": "x", "reading": "tensor", "required": True}]}
    first, place = template.tensor_first, template.tensor_place
    try:
        template.tensor_first = lambda m: "x" if m is tensor else None
        template.tensor_place = lambda m: (0, "x")
        renamed, one_names = template.one_name_forms([array, tensor])
        assert template.one_name_forms([array, dict(array)]) == ({}, [])
    finally:
        template.tensor_first, template.tensor_place = first, place
    assert renamed == {id(array): "_forward_array", id(tensor): "_forward_tensor"} and one_names == [("forward", (0, "x"))]
    rows = [("class:Conv2d", "method", "forward", "forward"), ("class:Conv2d", "method", "forward", renamed[id(array)]),
            ("class:Conv2d", "method", "forward_tensor", renamed[id(tensor)])]
    assert not chk.check_identifiers("python", rows)


def test_check_folds_case_in_a_file_scope():
    rows = [("file:+mojolearn", "function", "Fft", "Fft"), ("file:+mojolearn", "function", "fft", "fft")]
    assert chk.check_identifiers("matlab", rows)
    assert not chk.check_identifiers("matlab", [(s.replace("file:", "class:"), k, c, e) for s, k, c, e in rows])


def test_check_compares_escaped_names_bare():
    rows = [("call:f", "keyword", "end", 'var"end"'), ("call:f", "keyword", "end2", "end")]
    # var"end" and end are one Julia name: a collision (and the bare `end` is illegal besides)
    failures = chk.check_identifiers("julia", rows)
    assert any("not legal" in f for f in failures)


def test_check_refuses_a_malformed_row_and_an_unknown_kind():
    assert chk.check_identifiers("python", [("module:x", "fn")])
    assert chk.check_identifiers("python", [("module:x", "procedure", "a", "a")])


@pytest.mark.parametrize("lang", names.LANGS)
def test_every_template_answers_its_identifiers(lang):
    """Each template defines identifiers(plans), the check's view of what it emits."""
    assert callable(getattr(chk.template_of(lang), "identifiers", None))
