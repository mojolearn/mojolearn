# SPDX-License-Identifier: Apache-2.0
"""Self-tests of one name used twice by a function (lane w778): the `fit` of a stats law takes its shape names, `loc`
and `scale` as starting guesses and answers estimates of the same names. Every language's emitter must offer the
function, send each guess under its core name and answer each estimate under the same name. The generated text is
checked; no language toolchain, no core.

    python3 -m pytest -q tools/tests/test_gen_template_shared_names.py

Independent cases, one per language: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import cpp_template, go_template, julia_template, lean_template  # noqa: E402
from adapter_templates import matlab_template, mojo_template, plan, python_template  # noqa: E402
from adapter_templates import r_template, rust_template  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_facts  # noqa: E402

#: the names that are both a parameter and an output
SHARED = ("a", "loc", "scale")


def plans_of(function):
    return plan.build_plans(manifest_facts.with_facts({
        "schema_hash": 7, "abi_version": 11, "package_version": "0.9.2",
        "inputs": {"X": 1, "y": 2, "y_codes": 4, "sample_weight": 8, "no_x": 256},
        "outputs": {"self": 0, "rows": 1, "scalar": 2, "result": 3},
        "roles": {"values": 0, "class_codes": 1, "cluster_labels": 2},
        "estimator_list_words": {"drop": -1, "passthrough": -2}, "classes_labels": -1,
        "estimators": [], "functions": [function], "constants": []}))


def plans():
    fit = {"path": "stats.cauchy.fit", "module": "stats.cauchy", "name": "fit", "doc": "Estimates.", "c_pending": None,
           "devices": ["cpu", "gpu"], "modes": ["identical", "fast"],
           "signature": [{"name": "data", "array": True, "keyword_only": False}] + [
               {"name": n, "array": False, "keyword_only": n != "a"} for n in SHARED],
           "arrays": [{"name": "data", "dtypes": ["F32"], "rank": "any", "optional": False}],
           "params": [{"name": n, "value": "float|None", "default": None, "keyword_only": n != "a",
                       "stage": "construct", "doc": "Where a search starts from."} for n in SHARED],
           "outputs": [{"name": n, "kind": "data", "dtype": "F64", "shape": "[...]"} for n in SHARED]}
    return plans_of(fit)


def cpp_text(p):
    top = {n: "runtime" for n in cpp_template.SCOPE_RESERVED}
    return cpp_template.functions_hpp(p, top, {"mojolearn": top})


def lean_text(p):
    functions, left = lean_template.lean_functions(p, lean_template.module_namespaces(p, []), [])
    assert not left
    return "\n".join(lean_template.function_text(functions[0], 0))


def matlab_text(p):
    functions = matlab_template.offer_all(p)[1]
    return matlab_template.function_file(functions[0]) + matlab_template.function_spec_file(functions)


#: {language: (its emitter, the texts it must write)}: the guesses sent by name, then the estimates answered by name
CASES = {
    "cpp": (cpp_text, [
        '{{"a", &fit_params::a}, {"loc", &fit_params::loc}, {"scale", &fit_params::scale}}',
        "inline Outputs fit(const Input &data, const fit_params &params = fit_params(), ",
        "a (data), loc (data), scale (data)"]),
    "go": (lambda p: go_template.functions_go(p, go_template.Names())[0], [
        'func StatsCauchyFitA(v float64) Option { return With("a", Float(v)) }',
        'func StatsCauchyFitLoc(v float64) Option { return With("loc", Float(v)) }',
        'func StatsCauchyFitScale(v float64) Option { return With("scale", Float(v)) }',
        "func StatsCauchyFit(data Array, opts ...Option) (Outputs, error) {",
        "a (data), loc (data), scale (data)"]),
    "julia": (julia_template.functions_jl, [
        "(data = data,), (a = a, loc = loc, scale = scale), kwargs)", "by name (a, loc, scale)."]),
    "lean": (lean_text, [
        "(loc : Arg := .unset) (scale : Arg := .unset) (kwargs : Kwargs := #[]) : IO Value :=",
        '(Runtime.given #[("a", a), ("loc", loc), ("scale", scale)] kwargs)']),
    "matlab": (matlab_text, [
        "'param_names', {{'a', 'loc', 'scale'}}", "'output_names', {{'a', 'loc', 'scale'}}",
        "[a, loc, scale] = mojolearn.stats.cauchy.fit(data, a, Name, Value, ...)"]),
    "mojo": (mojo_template.functions_text, ['comptime FN_STATS_CAUCHY_FIT = "stats.cauchy.fit"']),
    "python": (python_template.functions_py, [
        "('a', a, _FD_F_stats_cauchy_fit[0]), ('loc', loc, _FD_F_stats_cauchy_fit[1]), "
        "('scale', scale, _FD_F_stats_cauchy_fit[2])", "'stats.cauchy': {'fit': fit}"]),
    "r": (lambda p: "\n".join(r_template.functions_r(p)), [
        "list(a = a, loc = loc, scale = scale)[c(!missing(a), !missing(loc), !missing(scale))]",
        'outputs = c(a = "data", loc = "data", scale = "data")']),
    "rust": (rust_template.functions_text, [
        '        a: Option<f64> = value(c"a", ', '        loc: Option<f64> = value(c"loc", ',
        '        scale: Option<f64> = value(c"scale", match scale {',
        "Its outputs: `a` (data), `loc` (data), `scale` (data)."]),
}


@pytest.mark.parametrize("language", sorted(CASES))
def test_a_name_that_is_a_parameter_and_an_output(language):
    emit, wanted = CASES[language]
    text = emit(plans())
    # neither form of a function that is not offered (the file header's list, plan.header_lines; the line in its place)
    assert "   stats.cauchy.fit: " not in text and "LEFT: stats.cauchy.fit" not in text
    missing = [w for w in wanted if w not in text]
    assert not missing, "%s does not write %s" % (language, missing)


#: {language: what it writes for a value the schema marks "adapter_language" (catalog.describe's `language`)}: its own name, shown
#: as the default and sent when the caller gives none. (C and Mojo have no wrapper of a function: their callers say it.)
OWN = {
    "cpp": ['std::optional<Value> language = Value("cpp");'],
    "go": ['withOption(opts, With("language", Str("go")))'],
    "julia": ['language = "julia"', "language = language"],
    "lean": ['(language : Arg := .given (.text "lean"))', '("language", language)'],
    "matlab": ["varargin = [varargin, {'language', 'matlab'}];"],
    "python": ["language='python'", "('language', language, _REQUIRED)"],
    "r": ['language = "r"', "[c(!missing(path))], list(language = language))"],
    "rust": ['keyword("language", Value::from("rust"))'],
}


@pytest.mark.parametrize("language", sorted(OWN))
def test_the_default_that_is_the_caller_s_own_language(language):
    ask = {"path": "catalog.ask", "module": "catalog", "name": "ask", "doc": "Asks.", "c_pending": None,
           "devices": ["cpu"], "modes": ["identical"], "arrays": [],
           "signature": [{"name": "path", "array": False, "keyword_only": False},
                         {"name": "language", "array": False, "keyword_only": True}],
           "params": [{"name": "path", "value": "str", "default": None, "required": True, "keyword_only": False,
                       "stage": "construct", "doc": "What."},
                      {"name": "language", "value": "str|None", "default": None, "keyword_only": True, "adapter_language": True,
                       "stage": "construct", "doc": "A language."}],
           "outputs": [{"name": "text", "kind": "data", "dtype": "U8", "text": "utf8", "shape": "[...]"}]}
    text = CASES[language][0](plans_of(ask))
    missing = [w for w in OWN[language] if w not in text]
    assert not missing, "%s does not write %s" % (language, missing)
