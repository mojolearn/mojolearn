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


def test_a_result_object_s_method_is_a_public_spelling_in_python_alone():
    functions = [row("ttest", python_bunch={"name": "TtestResult", "methods": {"interval": {"function": "ttest_ci"}}}),
                 row("ttest_ci")]
    assert mb.method_bodies(functions) == {}
    assert mb.method_bodies(functions, class_forms=True) == {"m.ttest_ci": "TtestResult.interval"}


def test_the_two_tables_name_what_the_manifest_has(manifest):
    """An entry of REFERENCE_NAMES that is no method's body (any more) says nothing and is deleted; every body is a
    function of the manifest, and is never also a reference's own name."""
    functions = manifest["functions"]
    known = {f["path"] for f in functions}
    methods = {m["function"] for f in functions for o in f.get("objects") or [] for m in o.get("methods") or []}
    fits = {o["fit"] for f in functions for o in f.get("objects") or [] if o.get("fit")}
    assert set(mb.REFERENCE_NAMES) <= methods | fits
    assert set(mb.PYTHON_CLASS_BODIES) <= known
    plain, python = mb.method_bodies(functions), mb.method_bodies(functions, class_forms=True)
    assert plain and set(plain) < set(python) <= known
    assert not set(python) & set(mb.REFERENCE_NAMES)
    # every method's function is a body, the reference's name, or (outside Python) also a class's own function
    statics = {s["function"] for f in functions for o in f.get("objects") or [] for s in o.get("statics") or []
               if s.get("function")}
    assert methods <= set(python) | set(mb.REFERENCE_NAMES)
    assert methods <= set(plain) | set(mb.REFERENCE_NAMES) | statics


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
    return names + "\n" + matlab_template.function_spec_file(matlab_template.offer_all(p)[1])


#: {language: (its emitter, the public declaration of a name, the forms of the names splev, bspline_design_matrix and
#: interp1d_values in it, what the class calls)}
CASES = {
    "cpp": (cpp_text, " %s(const Input &", ("splev", "bspline_design_matrix", "interp1d_values"),
            '"interpolate.interp1d_values"'),
    "go": (lambda p: go_template.functions_go(p, go_template.Names())[0], "\nfunc Interpolate%s(",
           ("Splev", "BsplineDesignMatrix", "Interp1dValues"),
           'var fnInterpolateInterp1dValues = &function{path: "interpolate.interp1d_values"'),
    "julia": (julia_template.functions_jl, "\n%s(", ("splev", "bspline_design_matrix", "interp1d_values"),
              'const _F_interpolate_interp1d_values = _Function("interpolate.interp1d_values"'),
    "lean": (lean_text, "\ndef %s ", ("splev", "bsplineDesignMatrix", "interp1dValues"), "\nprivate def interp1dValues "),
    "matlab": (matlab_text, "file %s.m\n", ("splev", "bspline_design_matrix", "interp1d_values"),
               "'interpolate.interp1d_values'"),
    "mojo": (lambda p: mojo_template.functions_text(p) + mojo_template.objects_text(p), "\ncomptime FN_INTERPOLATE_%s = ",
             ("SPLEV", "BSPLINE_DESIGN_MATRIX", "INTERP1D_VALUES"),
             '\ncomptime _FN_INTERPOLATE_INTERP1D_VALUES = "interpolate.interp1d_values"'),
    "r": (lambda p: "\n".join(r_template.functions_r(p)), "\ninterpolate$%s <- function(",
          ("splev", "bspline_design_matrix", "interp1d_values"), '"interpolate.interp1d_values"'),
    "rust": (rust_template.functions_text, "pub fn %s<", ("splev", "bspline_design_matrix", "interp1d_values"),
             "static F_INTERP1D_VALUES: FunctionCell"),
}


@pytest.mark.parametrize("language", sorted(CASES))
def test_a_body_is_not_exported_and_its_class_calls_it(language, plans):
    emit, declared, (reference, static, body), called = CASES[language]
    text = emit(plans)
    assert declared % reference in text, "%s has no %s, a function of SciPy's" % (language, reference)
    assert declared % static in text, "%s has no %s, the one name BSpline.design_matrix has there" % (language, static)
    assert declared % body not in text, "%s exports %s beside interp1d" % (language, body)
    assert called in text, "%s's interp1d has lost its function" % language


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


def test_a_method_s_doc_is_its_function_s_without_the_example():
    assert mb.body_doc("The slope. Example: slope(c, 1) is 2.") == "The slope."
    assert mb.body_doc("The slope.") == "The slope." and mb.body_doc(None) == ""
