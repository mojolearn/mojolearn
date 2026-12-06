"""Tooling tests for tools/class_value_read_audit.py (CLASSREAD): TFIX-B's `_mojolearn_member` read through the
instance attribute door fails, the class read that fixed it (9baa330776) passes. Pure Python."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import class_value_read_audit as cv  # noqa: E402


class ClassValueReadTest(unittest.TestCase):

    def test_member_mark_through_the_instance_door_fails(self):
        text = 'def plan(model: PythonObject, context: PythonObject) raises:\n' \
               '    var mark = classical_getattribute(model, PythonObject("_mojolearn_member"), context)\n'
        self.assertEqual([h[2] for h in cv.scan([("bindings/d.mojo", text)])], ["_mojolearn_member"])

    def test_the_class_read_and_instance_fields_pass(self):
        text = 'def plan(model: PythonObject, context: PythonObject) raises:\n' \
               '    var mark = _class_attr(model, "_mojolearn_member")\n' \
               '    var tol = classical_getattribute(model, PythonObject("tol"), context)\n' \
               '    # classical_getattribute(model, "_KIND", context) in a comment\n'
        self.assertEqual(cv.scan([("bindings/d.mojo", text)]), [])

    def test_a_call_split_over_lines_fails(self):
        # AUDIT-PYE: the first version read line by line; the same read with its name on the next line passed
        text = 'def plan(model: PythonObject, context: PythonObject) raises:\n' \
               '    var mark = classical_getattribute(\n' \
               '        model, PythonObject("_mojolearn_member"), context)\n'
        self.assertEqual([(h[1], h[2]) for h in cv.scan([("bindings/d.mojo", text)])], [(2, "_mojolearn_member")])

    def test_a_class_value_through_one_wrapper_fails(self):
        # bindings/logistic_native_door.mojo `_class_constant(model, fields, name, context)`: the literal is at the
        # caller, the door read is the wrapper's; a class-only constant of the package (EXTRA) counts too
        text = 'def _cc(model: PythonObject, fields: PythonObject, name: String, context: PythonObject) raises:\n' \
               '    return classical_getattribute(model, PythonObject(name), context)\n' \
               '\n' \
               'def fit(model: PythonObject, fields: PythonObject, context: PythonObject) raises:\n' \
               '    var a = _cc(model, fields, "lbfgs_memory", context)\n' \
               '    var b = _cc(model, fields, "tol", context)\n'
        self.assertEqual([(h[1], h[2]) for h in cv.scan([("bindings/d.mojo", text)], {"lbfgs_memory"})],
                         [(5, "lbfgs_memory")])

    def test_class_only_constants_exclude_instance_names(self):
        py = [("bindings/mojolearn/m.py", "class A:\n    lbfgs_memory = 5\n    tol = 1.0\n    _KIND = 2\n"
               "    def __init__(self, tol=1e-4):\n        self.tol = tol\n")]
        mojo = [("bindings/x.mojo", 'py_setattr(model, "_KIND", PythonObject(3))\n')]
        self.assertEqual(cv.class_only_constants(py, mojo), {"lbfgs_memory"})


if __name__ == "__main__":
    unittest.main()
