# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""An array argument that also takes ONE NUMBER (the schema's "or_number": an orbit's mu, tools/ops/adapter_templates/plan.py
`numbers_stated`, `numbers_named`) in every language: a typed one offers the named number at its place, with its default, and the
array beside it; every other one takes both under the one name. One small function by hand; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_numbers_named.py
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter_templates import (cpp_template, go_template, lean_template, mojo_template, plan, r_template,  # noqa: E402
                               rust_template)
import manifest_facts  # noqa: E402

GM = 398600441800000.0


def orbit(**kw):
    """astro.orbit(r, mu=GM_EARTH, steps=2): `mu` an array that also takes a number, between an array and a value."""
    # (the rank is stated by every array of the manifest, "[...]" as "any": Go writes it)
    mu = {"name": "mu", "dtypes": ["F32"], "shape": "[...]", "rank": "any", "optional": True, "or_number": True, "default_python": "GM_EARTH",
          "doc": "The parameter."}
    f = {"path": "astro.orbit", "module": "astro", "name": "orbit", "doc": "An orbit.", "c_pending": None,
         "signature": [{"name": "r", "array": True, "keyword_only": False}, {"name": "mu", "array": True, "keyword_only": False},
                       {"name": "steps", "array": False, "keyword_only": False}],
         "arrays": [{"name": "r", "dtypes": ["F32"], "shape": "[...]", "rank": "any", "optional": False}, dict(mu, **kw)],
         "params": [{"name": "steps", "value": "int", "default": 2, "doc": "S.", "keyword_only": False}],
         "outputs": [{"name": "x", "kind": "data", "dtype": "F32", "shape": "[...]"}]}
    return manifest_facts.with_facts({"schema_hash": 7, "abi_version": 17, "package_version": "0", "estimators": [],
                                      "functions": [f], "constants": [{"module": "astro", "name": "GM_EARTH", "value": GM}]})


def test_the_plan_of_a_typed_language_and_of_any_other():
    f = plan.language_plans("rust", orbit())["functions"][0]
    assert f["numbers"] == ["mu"] and [a["name"] for a in f["arrays"]] == ["r"]
    assert [(p["name"], p["default"]) for p in f["params"]] == [("mu", GM), ("steps", 2)]  # (its place: before steps)
    assert f["params"][0]["array_form"]["dtypes"] == ["F32"] and f["params"][0]["value"] == "float"
    assert f["signature_takes"] == [("r", "array", False), ("mu", "value", False), ("steps", "value", False)]
    f = plan.language_plans("julia", orbit())["functions"][0]
    assert f["numbers"] == [] and [a["name"] for a in f["arrays"]] == ["r", "mu"] and f["arrays"][1]["number"] == GM
    assert plan.array_absent(f["arrays"][1]) == ", or one number; default 398600441800000.0"
    assert plan.array_absent({"optional": True}) == ", optional" and plan.array_absent({"optional": False}) == ""
    # a literal is its own number; a function with no such array is not copied
    assert plan.language_plans("go", orbit(default_python="0.5"))["functions"][0]["params"][0]["default"] == 0.5
    plain = {"name": "f", "arrays": [{"name": "a", "optional": True}]}
    assert plan.numbers_named(plan.numbers_stated(plain, {})) is plain


def test_cpp_takes_the_number_or_the_array_in_the_params_field():
    top = {n: "runtime" for n in cpp_template.SCOPE_RESERVED}
    text = cpp_template.functions_hpp(plan.language_plans("cpp", orbit()), top, {"mojolearn": top})
    assert ("inline AnyArray orbit(const Input &r, const orbit_params &params = orbit_params(), "
            "const Keywords &keywords = Keywords()) {") in text
    assert ('table.run_numbers({"mu"}, detail::ArrayList().one("r", r), params.pack<Keywords>(), keywords).take(0); }') in text
    assert ("std::optional<Value> mu;  ///< float, default 398600441800000.0: The parameter. Or an array: "
            "Value::array_item(values), viewed") in text
    runtime = (ROOT / "cpp" / "include" / "mojolearn" / "mojolearn.hpp").read_text(encoding="utf-8")
    assert "Outputs run_numbers(" in runtime and "Input as_array() const {" in runtime


def test_go_has_an_option_for_each_form():
    text = go_template.render(orbit(), {"schema_hash": 7, "fixture": {"rows": 2, "cols": 1, "x": [0.0, 1.0]},
                                        "estimators": []})["go/mojolearn/functions_generated.go"]
    assert "func AstroOrbit(r Array, opts ...Option) (Outputs, error) {" in text
    assert 'fnAstroOrbit.callNumbers([]fnArray{{"r", r, ' in text and 'numbers: []string{"mu"}' in text
    assert 'func AstroOrbitMu(v float64) Option { return With("mu", Float(v)) }' in text
    assert 'func AstroOrbitMuArray(a Array) Option { return withArray("mu", a) }' in text


def test_an_array_by_its_name_alone_takes_no_place_among_the_positional_ones():
    # (pde.heat's coefficient: a call written before the function had it, heat(u0, params), PdeHeat(u0, opts...), stays)
    held = orbit(or_number=None, by_name=True, default_python=None)
    for language, arrays in (("cpp", ["r"]), ("go", ["r"]), ("rust", ["r", "mu"]), ("julia", ["r", "mu"])):
        assert [a["name"] for a in plan.language_plans(language, held)["functions"][0]["arrays"]] == arrays
    top = {n: "runtime" for n in cpp_template.SCOPE_RESERVED}
    text = cpp_template.functions_hpp(plan.language_plans("cpp", held), top, {"mojolearn": top})
    assert "inline AnyArray orbit(const Input &r, const orbit_params &params" in text and 'table.run_numbers({"mu"}, ' in text
    assert "std::optional<Value> mu;  ///< array, default None: The parameter. Give Value::array_item(values), viewed" in text
    text = go_template.render(held, {"schema_hash": 7, "fixture": {"rows": 2, "cols": 1, "x": [0.0, 1.0]},
                                     "estimators": []})["go/mojolearn/functions_generated.go"]
    assert "func AstroOrbit(r Array, opts ...Option) (Outputs, error) {" in text and "MuArray" not in text
    assert 'func AstroOrbitMu(a Array) Option { return withArray("mu", a) }' in text
    text = rust_template.functions_text(plan.language_plans("rust", held))
    assert "mu: impl Into<ArrayRef<'a>> = array(c\"mu\", mu.into());" in text and "numbered(" not in text


def test_rust_has_a_setter_for_each_form():
    text = rust_template.functions_text(plan.language_plans("rust", orbit()))
    assert "pub fn orbit<'a>(r: impl Into<ArrayRef<'a>>) -> Orbit<'a>" in text
    assert 'mu: f64 = value(c"mu", Value::Float(mu));' in text
    assert "mu_array: impl Into<ArrayRef<'a>> = array(c\"mu\", mu_array.into());" in text
    assert 'FunctionCell::numbered(c"astro.orbit", &[], &[c"mu"])' in text and '    (c"astro.orbit", &[c"mu"]),' in text


def test_lean_takes_both_in_one_argument():
    plans = plan.language_plans("lean", orbit())
    functions, left = lean_template.lean_functions(plans, lean_template.module_namespaces(plans, []), [])
    text = "\n".join(lean_template.function_text(functions[0], 0))
    assert left == [] and "(r : NDArray) (mu : Arg := .unset) (steps : Arg := .unset)" in text
    assert 'Runtime.functionNumbers 0 "astro.orbit" (#[("r", (Option.some r))]) #["mu"] (Runtime.given #[("mu", mu), ' in text


def test_mojo_says_which_named_values_are_arrays():
    text = mojo_template.functions_text(plan.language_plans("mojo", orbit()))
    assert ('    if path == "astro.orbit":\n        var names: List[String] = ["mu"]\n        return names^\n'
            "    return List[String]()\n") in text


def test_r_shows_the_number_and_does_not_send_it():
    text = "\n".join(r_template.functions_r(plan.language_plans("r", orbit())))
    assert "function(r, mu = 398600441800000.0, steps = " in text
    assert "list(r = r, mu = if (missing(mu)) NULL else mu)" in text


@pytest.mark.parametrize("language", plan.TYPED)
def test_a_typed_languages_plan_is_the_one_its_catalog_view_and_name_check_read(language):
    # (tools/ops/gen_catalog_languages.py and check_adapter_names.py build a language's plans by the same function)
    for tool in ("gen_catalog_languages.py", "check_adapter_names.py"):
        assert "plan.language_plans(" in (ROOT / "tools" / "ops" / tool).read_text(encoding="utf-8")
    template = (ROOT / "tools" / "ops" / "adapter_templates" / (language + "_template.py")).read_text(encoding="utf-8")
    assert "plan.language_plans(LANG, manifest" in template and "plan.build_plans(manifest" not in template
