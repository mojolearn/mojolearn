"""Tooling tests for tools/admitted_addr_audit.py (ADDRLAST): the 2026-12-05 RandomSurvivalForest fit (an admitted
output buffer whose `.addr` was its last use, inside the copy that read it) fails, its fix (84d0a8e6cd) passes; a
buffer whose maker hands its array to a holder passes. Pure Python; nothing is compiled."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import admitted_addr_audit as aa  # noqa: E402

BUF = '''
struct AdmittedBuf(Movable):
    var keep: PythonObject
    var owner: PythonObject
    var addr: Int

def admitted_unfilled(n: Int) raises -> AdmittedBuf:
    return AdmittedBuf(PythonObject(None), PythonObject(None), 0)

def kept(n: Int, mut job: Job) raises -> AdmittedBuf:
    var buf = admitted_unfilled(n)
    _ = py_call(job.keep, buf.keep)
    return buf^
'''
FIT = '''
from fam.buf import admitted_unfilled, kept

def fit(model: PythonObject) raises:
    var colid = admitted_unfilled(4)
    run(colid.addr)
    py_setattr(model, "colid", _copy_out(colid.addr, 4))
'''


def found(text):
    return [(h[2], h[3]) for h in aa.audit_files([("fam/buf.mojo", BUF), ("fam/door.mojo", text)], workers=1)]


class AdmittedAddrTest(unittest.TestCase):

    def test_last_use_inside_the_copy_fails(self):
        self.assertEqual(found(FIT), [("fit", "colid.addr")])

    def test_naming_the_buffer_after_the_copy_passes(self):
        self.assertEqual(found(FIT + "    _ = colid^\n"), [])

    def test_a_maker_that_hands_its_array_to_a_holder_passes(self):
        self.assertEqual(found(FIT.replace("admitted_unfilled(4)", "kept(4, job)")), [])

    def test_an_address_outside_a_call_is_not_a_read(self):
        self.assertEqual(found(FIT.replace('py_setattr(model, "colid", _copy_out(colid.addr, 4))',
                                           "var at = colid.addr")), [])

    def test_an_address_kept_in_a_local_and_read_after_the_last_use_fails(self):
        # AUDIT-PYE: the address copied into a local and handed to the copy after the buffer's last named use reads
        # the same freed array as the in-call form above
        text = FIT.replace('py_setattr(model, "colid", _copy_out(colid.addr, 4))',
                           'var at = colid.addr\n    py_setattr(model, "colid", _copy_out(at, 4))')
        self.assertEqual(found(text), [("fit", "colid.addr via at")])
        self.assertEqual(found(text + "    _ = colid^\n"), [])

    # lane tfix2-misc (2026-12-05): a buffer named only in ANOTHER branch is not alive in this one. The mcrisk door
    # answered an all-scalar call with `return PythonObject(Ptr(dst.addr)[0])` beside `return dst.keep`, and the
    # float was a freed word (test_mcrisk_bs: 1.1e26 for 10.45).
    BRANCH = '''
from fam.buf import admitted_unfilled

def price(scalar: Bool) raises -> PythonObject:
    var dst = admitted_unfilled(1)
    run(dst.addr)
    if scalar:
        return PythonObject(Float64(F32P(unsafe_from_address=dst.addr)[0]))
    return dst.keep
'''

    def test_a_last_use_in_a_returning_branch_fails(self):
        self.assertEqual(found(self.BRANCH), [("price", "dst.addr")])

    def test_naming_the_buffer_inside_the_branch_passes(self):
        fixed = self.BRANCH.replace(
            "        return PythonObject(Float64(F32P(unsafe_from_address=dst.addr)[0]))\n",
            "        var word = Float64(F32P(unsafe_from_address=dst.addr)[0])\n        _ = dst^\n"
            "        return PythonObject(word)\n")
        self.assertEqual(found(fixed), [])

    def test_a_pointer_local_read_in_a_returning_branch_fails(self):
        text = self.BRANCH.replace(
            "        return PythonObject(Float64(F32P(unsafe_from_address=dst.addr)[0]))\n",
            "        var w = F32P(unsafe_from_address=dst.addr)\n        return PythonObject(w[0])\n")
        # the pointer built inside a call is the buffer's last use on that path, and its read follows it
        self.assertEqual(found(text), [("price", "dst.addr"), ("price", "dst.addr via w")])

    def test_an_else_branch_does_not_keep_the_if_branch_alive(self):
        text = '''
from fam.buf import admitted_unfilled

def pack(flag: Bool) raises -> PythonObject:
    var dst = admitted_unfilled(1)
    if flag:
        var v = read(dst.addr)
    else:
        keep(dst.keep)
    return None
'''
        self.assertEqual(found(text), [("pack", "dst.addr")])


if __name__ == "__main__":
    unittest.main()
