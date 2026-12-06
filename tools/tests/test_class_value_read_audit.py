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


if __name__ == "__main__":
    unittest.main()
