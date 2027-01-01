# SPDX-License-Identifier: Apache-2.0
"""ONE PUBLIC NAME FOR ONE THING: the schema's functions that are the bodies of a class's methods.

A function row is a METHOD BODY when an object of the manifest (gen_function_schema.py `attach_objects`: SciPy's classes)
names it as the function of one of its methods, or as the function its constructor calls: Rotation.as_matrix is
spatial.transform.rotation_as_matrix, CubicSpline(x, y) calls interpolate.cubic_spline. The class is the one public
spelling. The row keeps its entry, its operation, its verify tests and its C dispatch, and a Session still reads its path
(there it is the only spelling); no language's adapter exports it as a function of its own.

The mark is derived here, once, from the manifest's own records; no schema key states it. Two tables below are data,
because no record says them: REFERENCE_NAMES and PYTHON_CLASS_BODIES.

Python has two forms the other languages have not: a class's own functions (Rotation.from_matrix) and the methods of a
result object (TtestResult.confidence_interval). A language without them keeps those functions public, under the one name
they have there: `method_bodies(functions, class_forms=False)`. So does the function of a method that answers its further
outputs in Python alone (the method's "python_beside": Rotation.reduce's return_indices): nothing else has them there.

This module imports nothing: the adapter templates (adapter_templates/plan.py), the expected calls of the forms tests
(gen_expected_calls.py, which must import nothing of the templates) and the counting tools read the same answer.
"""

#: The method bodies that are ALSO a function the reference exports from that module under that name, {path: the reference's
#: name}: they stay public in every language. (SciPy's splev beside UnivariateSpline.__call__, scikit-learn's
#: pairwise_distances beside DistanceMetric.pairwise, SciPy's abcd_normalize beside StateSpace's constructor.) PyAMG's
#: solve(A, b) solves from the matrix alone: MultilevelSolver.solve, which has its hierarchy, takes neither A nor method.
REFERENCE_NAMES = {
    "interpolate.barycentric_interpolate": "scipy.interpolate.barycentric_interpolate",
    "interpolate.insert": "scipy.interpolate.insert",
    "interpolate.interpn": "scipy.interpolate.interpn",
    "interpolate.krogh_interpolate": "scipy.interpolate.krogh_interpolate",
    "interpolate.spalde": "scipy.interpolate.spalde",
    "interpolate.splantider": "scipy.interpolate.splantider",
    "interpolate.splder": "scipy.interpolate.splder",
    "interpolate.splev": "scipy.interpolate.splev",
    "interpolate.splint": "scipy.interpolate.splint",
    "interpolate.sproot": "scipy.interpolate.sproot",
    "metrics.pairwise_distances": "sklearn.metrics.pairwise_distances",
    "signal.abcd_normalize": "scipy.signal.abcd_normalize",
    "sparse.linalg.multigrid_solve": "pyamg.solve",
    "stats.abs": "scipy.stats.abs",
    "stats.exp": "scipy.stats.exp",
    "stats.log": "scipy.stats.log",
    "stats.order_statistic": "scipy.stats.order_statistic",
    "tensor.cp_to_tensor": "tensorly.cp_to_tensor",
    "tensor.tr_to_tensor": "tensorly.tr_to_tensor",
    "tensor.tt_matrix_to_tensor": "tensorly.tt_matrix_to_tensor",
    "tensor.tt_to_tensor": "tensorly.tt_to_tensor",
    "tensor.tucker_to_tensor": "tensorly.tucker_to_tensor",
}

#: The bodies of classes that only the Python runtime writes by hand (python_capi/mojolearn_capi/_runtime.py), {path: the
#: Python spelling}. The other languages have no such class, or a block of their own over the same two calls, and keep the
#: function.
PYTHON_CLASS_BODIES = {
    "array_astype": "Array.astype",
    "array_reduce": "Array.min, Array.max, Array.sum and Array.argmax",
    "resident_close": "resident",
    "resident_open": "resident",
}


def _result_methods(f):
    """[(the class, its method, the function's name)] of the methods of the result object function `f` answers in Python
    (the manifest's "python_bunch" and "result_class")."""
    out = []
    for key in ("python_bunch", "result_class"):
        made = f.get(key)
        methods = made.get("methods") if isinstance(made, dict) else None
        for name, spec in (methods or {}).items():
            if isinstance(spec, dict) and spec.get("function"):
                out.append((made.get("name") or "", name, spec["function"]))
    return out


def method_bodies(functions, class_forms=False):
    """{a function's path: the class's spelling of it} of the functions (the manifest's entries or their plans) a language
    does not export. `functions` are the ones the language offers: a class it cannot offer hides nothing. `class_forms`:
    the language has a class's own functions and the methods of result objects (Python)."""
    functions = list(functions)
    known = {f["path"] for f in functions}
    rows = [o for f in functions for o in f.get("objects") or []]
    kinds = {(o["module"], o["name"]): o for o in rows
             if o.get("methods") and all(m["function"] in known for m in o["methods"])}
    methods, constructors, statics = {}, {}, {}
    fuller = set()  # (the functions that answer more than their method does in a language without the Python form)
    for o in rows:
        kind = kinds.get((o["module"], o["makes"]))
        if kind is None or (o.get("fit") and o["fit"] not in known):
            continue  # (as plan.py `objects`: the language has not this class)
        where = "%s.%s" % (o["module"], o["name"])
        made = "%s.%s" % (o["module"], kind["name"])
        for m in kind["methods"]:
            methods.setdefault(m["function"], made if m["name"] == "__call__" else "%s.%s" % (made, m["name"]))
            if m.get("python_beside"):
                fuller.add(m["function"])
        if o.get("fit") and o["fit"] != where:  # (make_interp_spline answers its object under its own, public name)
            constructors.setdefault(o["fit"], where)
        for s in kind.get("statics") or []:
            if s.get("function") in known:
                statics.setdefault(s["function"], "%s.%s" % (made, s["name"]))
    out = dict(constructors, **methods)
    if class_forms:
        out.update(statics)
        for f in functions:
            for cls, name, function in _result_methods(f):
                path = "%s.%s" % (f["module"], function) if f.get("module") else function
                if path in known:
                    out.setdefault(path, "%s.%s" % (cls, name))
        out.update((path, spelled) for path, spelled in PYTHON_CLASS_BODIES.items() if path in known)
    else:
        for path in [*statics, *fuller]:  # (rotation_from_matrix: the one name in a language without Rotation.from_matrix)
            out.pop(path, None)
    return {path: spelled for path, spelled in out.items() if path not in REFERENCE_NAMES}


def body_doc(doc):
    """A body's doc as the class's method says it: without its example, which calls the function by its own name."""
    return (doc or "").split(" Example:", 1)[0].strip()
