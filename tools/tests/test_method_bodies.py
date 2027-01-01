# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE PUBLIC NAME FOR ONE THING (lane w1105; tools/ops/method_bodies.py): a function that is the body of a class's method
is exported by no language, the class still calls it, and a function the reference has under its own name stays public. Read
from the committed manifest; the generated text is checked, with no language toolchain and no core.

    python3 -m pytest -q tools/tests/test_method_bodies.py

The cases are independent, one per language: pytest-xdist splits them (`-n auto`) when it is installed."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import check_adapter_names  # noqa: E402
import method_bodies as mb  # noqa: E402
from adapter_templates import cpp_template, go_template, julia_template, lean_template  # noqa: E402
from adapter_templates import matlab_template, mojo_template, plan, python_template  # noqa: E402
from adapter_templates import r_template, rust_template  # noqa: E402


@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text(encoding="utf-8"))


def row(name, module="m", **more):
    return dict({"path": "%s.%s" % (module, name), "module": module, "name": name}, **more)


def curve(**more):
    return dict({"module": "m", "name": "Curve", "makes": "Curve", "fit": "m.fit",
                 "methods": [{"name": "__call__", "function": "m.at"}, {"name": "slope", "function": "m.slope"}],
                 "statics": [{"name": "from_pair", "function": "m.pair"}]}, **more)


def test_the_mark():
    functions = [row("fit"), row("at", objects=[curve()]), row("slope"), row("pair"), row("plain")]
    assert mb.method_bodies(functions) == {"m.fit": "m.Curve", "m.at": "m.Curve", "m.slope": "m.Curve.slope"}
    # (a class's own function is a public spelling in Python alone)
    assert mb.method_bodies(functions, class_forms=True)["m.pair"] == "m.Curve.from_pair"
    # a language that lacks one of the class's functions has not the class, and nothing is hidden
    assert mb.method_bodies([f for f in functions if f["name"] != "slope"]) == {}
    # a function that answers its object under its own name (make_interp_spline) is a public function
    made = dict(curve(), name="pair", fit="m.pair", methods=[], statics=[])
    functions[1]["objects"].append(made)
    assert "m.pair" not in mb.method_bodies(functions)


def test_a_function_that_answers_more_than_its_method_stays_where_the_method_cannot():
    """Rotation.reduce's return_indices ("python_beside"): Python's method answers the further outputs, so only there is the
    function hidden."""
    functions = [row("fit"), row("at", objects=[curve()]), row("slope"), row("pair")]
    functions[1]["objects"][0]["methods"][1]["python_beside"] = {"param": "which", "outputs": {"best": "left"}}
    assert mb.method_bodies(functions) == {"m.fit": "m.Curve", "m.at": "m.Curve"}
    assert mb.method_bodies(functions, class_forms=True)["m.slope"] == "m.Curve.slope"


def test_a_result_object_s_method_is_a_public_spelling_in_python_alone():
    functions = [row("ttest", python_bunch={"name": "TtestResult", "methods": {"interval": {"function": "ttest_ci"}}}),
                 row("ttest_ci")]
    assert mb.method_bodies(functions) == {}
    assert mb.method_bodies(functions, class_forms=True) == {"m.ttest_ci": "TtestResult.interval"}
    # (lane w1362) the reference has the function too, tensorly.cp_to_tensor beside CPTensor.to_tensor: public in Python as well
    made = {"name": "CPTensor", "methods": {"to_tensor": {"function": "cp_to_tensor"}}}
    functions = [row("parafac", "tensor", python_bunch=made), row("cp_to_tensor", "tensor")]
    assert mb.method_bodies(functions, class_forms=True) == {}


def test_the_two_tables_name_what_the_manifest_has(manifest):
    """An entry of REFERENCE_NAMES that is no method's body (any more) says nothing and is deleted; every body is a
    function of the manifest, and is never also a reference's own name."""
    functions = manifest["functions"]
    known = {f["path"] for f in functions}
    methods = {m["function"] for f in functions for o in f.get("objects") or [] for m in o.get("methods") or []}
    fits = {o["fit"] for f in functions for o in f.get("objects") or [] if o.get("fit")}
    results = {"%s.%s" % (f["module"], name) for f in functions for _, _, name in mb._result_methods(f)}  # (Python's alone)
    assert set(mb.REFERENCE_NAMES) <= methods | fits | results
    assert set(mb.PYTHON_CLASS_BODIES) <= known
    plain, python = mb.method_bodies(functions), mb.method_bodies(functions, class_forms=True)
    assert plain and set(plain) < set(python) <= known
    assert not set(python) & set(mb.REFERENCE_NAMES)
    # every method's function is a body, the reference's name, or (outside Python) also a class's own function
    statics = {s["function"] for f in functions for o in f.get("objects") or [] for s in o.get("statics") or []
               if s.get("function")}
    assert methods <= set(python) | set(mb.REFERENCE_NAMES)
    beside = {m["function"] for f in functions for o in f.get("objects") or [] for m in o.get("methods") or []
              if m.get("python_beside")}
    assert methods <= set(plain) | set(mb.REFERENCE_NAMES) | statics | beside
    # a function that answers its object under its own name is written with the object: no language hides it by the mark alone
    answers = {o["fit"] for f in functions for o in f.get("objects") or [] if o.get("fit") == "%s.%s" % (o["module"], o["name"])}
    assert answers and not answers & set(plain)


def unreached(functions):
    """{a hidden function: its arguments that no method, no constructor and no function of its class gives}."""
    given = {}
    for o in [o for f in functions for o in f.get("objects") or []]:
        if o.get("fit"):
            given.setdefault(o["fit"], set()).update(o["fit_takes"])
        for m in o.get("methods") or []:
            given.setdefault(m["function"], set()).update(m["held"], [a["argument"] for a in m["own"]])
    hidden = mb.method_bodies(functions)
    missing = {f["path"]: {s["name"] for s in f["signature"]} - given[f["path"]] - {"device"}
               for f in functions if f["path"] in hidden}
    return {path: names for path, names in missing.items() if names}


def test_a_hidden_function_has_no_argument_that_its_class_does_not_take(manifest):
    """Hiding a function takes nothing away: what it does, its class does (RBFInterpolator's gradient)."""
    assert unreached(manifest["functions"]) == {}
    methods = [m for f in manifest["functions"] for o in f.get("objects") or [] for m in o.get("methods") or []
               if m["function"] == "interpolate.rbf_interpolator"]
    assert methods
    less = [dict(f, objects=[dict(o, methods=[dict(m, own=[a for a in m["own"] if a["name"] != "gradient"])
                                              for m in o["methods"]]) if o.get("methods") else o for o in f["objects"]])
            if f.get("objects") else f for f in manifest["functions"]]
    assert unreached(less) == {"interpolate.rbf_interpolator": {"gradient"},
                               "interpolate.clough_tocher_2d_interpolator": {"gradient"}}


@pytest.fixture()
def plans(manifest):
    """scipy.interpolate alone: its classes, their bodies and its functions."""
    return plan.build_plans(dict(manifest, estimators=[], constants=[], verify_report=None,
                                 functions=[f for f in manifest["functions"] if f["module"] == "interpolate"]))


def cpp_text(p):
    top = {n: "runtime" for n in cpp_template.SCOPE_RESERVED}
    return cpp_template.functions_hpp(p, top, {"mojolearn": top})


def lean_text(p):
    functions, _ = lean_template.lean_functions(p, lean_template.module_namespaces(p, []), [])
    parts = lean_template.function_parts(functions)
    return "".join(parts.values()) + lean_template.objects_text(functions, sorted(parts))


def matlab_text(p):
    names = "\n".join("file %s.m" % emitted for _, kind, _, emitted in matlab_template.identifiers(p) if kind == "function")
    functions = matlab_template.offer_all(p)[1]
    return "\n".join([names, matlab_template.function_spec_file(functions),
                      matlab_template.object_data_file(matlab_template.object_names(functions))])


#: {language: (its emitter, the public declaration of a name, the forms of the names splev, bspline_design_matrix and
#: interp1d_values in it, (the body's private data, the class's call of it))}
CASES = {
    "cpp": (cpp_text, " %s(const Input &", ("splev", "bspline_design_matrix", "interp1d_values"),
            ('detail::FunctionTable table("interpolate.interp1d_values")',)),
    "go": (lambda p: go_template.functions_go(p, go_template.Names())[0], "\nfunc Interpolate%s(",
           ("Splev", "BsplineDesignMatrix", "Interp1dValues"),
           ('var fnInterpolateInterp1dValues = &function{path: "interpolate.interp1d_values"',
            "fn: fnInterpolateInterp1dValues,")),
    "julia": (julia_template.functions_jl, "\n%s(", ("splev", "bspline_design_matrix", "interp1d_values"),
              ('const _F_interpolate_interp1d_values = _Function("interpolate.interp1d_values"',
               "_ObjectMethod(_F_interpolate_interp1d_values, ")),
    "lean": (lean_text, "\ndef %s ", ("splev", "bsplineDesignMatrix", "interp1dValues"),
             ("\nprivate def interp1dValues ", "_root_.Mojolearn.Interpolate.interp1dValues (")),
    "matlab": (matlab_text, "file %s.m\n", ("splev", "bspline_design_matrix", "interp1d_values"),
               ("    case 'interpolate.interp1d_values', out = ", "'path', 'interpolate.interp1d_values', ")),
    "mojo": (lambda p: mojo_template.functions_text(p) + mojo_template.objects_text(p), "\ncomptime FN_INTERPOLATE_%s = ",
             ("SPLEV", "BSPLINE_DESIGN_MATRIX", "INTERP1D_VALUES"),
             ('\ncomptime _FN_INTERPOLATE_INTERP1D_VALUES = "interpolate.interp1d_values"',
              "function_id(_FN_INTERPOLATE_INTERP1D_VALUES)")),
    "r": (lambda p: "\n".join(r_template.functions_r(p)), "\ninterpolate$%s <- function(",
          ("splev", "bspline_design_matrix", "interp1d_values"),
          ('  "interpolate.interp1d_values" = list(', 'list(path = "interpolate.interp1d_values", ')),
    "rust": (rust_template.functions_text, "pub fn %s<", ("splev", "bspline_design_matrix", "interp1d_values"),
             ("static F_INTERP1D_VALUES: FunctionCell", "cell: &super::F_INTERP1D_VALUES,")),
}


@pytest.mark.parametrize("language", sorted(CASES))
def test_a_body_is_not_exported_and_its_class_calls_it(language, plans):
    emit, declared, (reference, static, body), called = CASES[language]
    text = emit(plans)
    assert declared % reference in text, "%s has no %s, a function of SciPy's" % (language, reference)
    assert declared % static in text, "%s has no %s, the one name BSpline.design_matrix has there" % (language, static)
    assert declared % body not in text, "%s exports %s beside interp1d" % (language, body)
    for part in called:
        assert part in text, "%s's interp1d has lost its function (%s)" % (language, part)


@pytest.mark.parametrize("language", sorted(CASES))
def test_a_function_no_class_has_is_exported(language, plans):
    """The other direction, and the check above seen to fail: without the classes the same body is a function like any."""
    emit, declared, (_reference, _static, body), _called = CASES[language]
    alone = dict(plans, functions=[dict(f, objects=[]) for f in plans["functions"]])
    assert declared % body in emit(alone), "%s hides %s, which nothing else spells" % (language, body)


def test_a_body_in_python(plans):
    text = python_template.functions_py(plans)
    public = text[text.index("\nFUNCTIONS = {"):text.index("\nMETHOD_BODIES = {")]
    bodies = text[text.index("\nMETHOD_BODIES = {"):]
    bodies = bodies[:bodies.index("\n}")]
    assert "'splev': splev" in public and "'make_interp_spline': make_interp_spline" in public
    for name in ("interp1d_values", "bspline_design_matrix", "cubic_spline"):
        assert "%r: " % name not in public and "%r: _%s" % (name, name) in bodies
        assert "\ndef _%s(" % name in text and "\ndef %s(" % name not in text
    made = text[text.index("class interpolate_interp1d(_FittedObject):"):]
    assert "_interp1d_values(" in made[:made.index("\nclass ")]


def test_a_body_gives_way_to_a_type_of_its_lean_name(manifest):
    """BoTorch's qExpectedImprovement over q_expected_improvement: both are qExpectedImprovement in Lean, whose definitions and
    types share one space of names. The class keeps the name, its private body has the one escape, and the class calls it."""
    functions = [f for f in manifest["functions"] if f["module"] == "bayesopt"]
    hidden = mb.method_bodies(functions)
    assert hidden["bayesopt.q_expected_improvement"] == "bayesopt.qExpectedImprovement"
    assert hidden["bayesopt.expected_improvement"] == "bayesopt.ExpectedImprovement"
    p = plan.build_plans(dict(manifest, estimators=[], constants=[], verify_report=None, functions=functions))
    assert check_adapter_names.check_plans("lean", p) == []
    text = lean_text(p)
    assert "\nstructure qExpectedImprovement where" in text and "\ndef qExpectedImprovement.new " in text
    assert "\nprivate def qExpectedImprovement_ " in text and "\nprivate def qExpectedImprovement " not in text
    assert "_root_.Mojolearn.Bayesopt.qExpectedImprovement_ (" in text
    assert "\nprivate def expectedImprovement " in text  # (no type has its name: it keeps it)


def test_a_method_s_doc_is_its_function_s_without_the_example():
    assert mb.body_doc("The slope. Example: slope(c, 1) is 2.") == "The slope."
    assert mb.body_doc("The slope.") == "The slope." and mb.body_doc(None) == ""
