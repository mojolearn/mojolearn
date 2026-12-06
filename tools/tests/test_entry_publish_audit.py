"""Tooling tests for tools/entry_publish_audit.py (PUBLISH): the 2026-12-05 mixture member table published by two host
images fails, its fix (27e59a3845) passes; tables keyed apart by a compile-time argument, a run-time constant or a
local key are told apart. Pure Python; nothing is compiled."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import entry_publish_audit as pa  # noqa: E402

ENTRY = '''
def entry_table_publish[name: StaticString](mode: Int, vendor: Int, publisher: Int) raises:
    pass
'''
MEMBER = '''
from core.entry_table import entry_table_publish

def _slot[name: StaticString, publish: Int](mode: Int, vendor: Int, publisher: Int) raises:
    entry_table_publish[name](mode, vendor, publisher)

def member_publish[family: Int](mode: Int, vendor: Int, publisher: Int) raises:
    _slot["A", 1](mode, vendor, publisher)

def table_publish(which: Int, publisher: Int) raises:
    if which == 0:
        entry_table_publish["T0"](1, 0, publisher)
    else:
        entry_table_publish["T1"](1, 0, publisher)
'''
FIT_HOST = '''
from core.member import member_publish, MEMBER_FAMILY_MIXTURE

def build__mojolearn_mixture_host() -> PythonObject:
    member_publish[MEMBER_FAMILY_MIXTURE](1, 0, Int(FIT_API.get_or_create_ptr()))
'''
INFER_HOST = '''
from core.member import member_publish, MEMBER_FAMILY_MIXTURE

def build__mojolearn_mixture_infer_host() -> PythonObject:
    member_publish[MEMBER_FAMILY_MIXTURE](1, 0, Int(INFER_API.get_or_create_ptr()))
'''


def failing(images):
    files = [("core/entry_table.mojo", ENTRY), ("core/member.mojo", MEMBER)] + images
    return [(column, table, sorted(images)) for column, table, images in pa.conflicts(pa.tables(files, 1), {})]


class PublishTest(unittest.TestCase):

    def test_two_host_images_publish_one_member_table(self):
        found = failing([("bindings/_mojolearn_mixture_host.mojo", FIT_HOST),
                         ("bindings/_mojolearn_mixture_infer_host.mojo", INFER_HOST)])
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0][0], "host")
        self.assertIn("member_publish[MEMBER_FAMILY_MIXTURE]", found[0][1])
        self.assertEqual(found[0][2], ["_mojolearn_mixture_host", "_mojolearn_mixture_infer_host"])

    def test_the_fix_publishes_from_one_image(self):
        infer = INFER_HOST.replace("    member_publish[MEMBER_FAMILY_MIXTURE](1, 0, Int(INFER_API.get_or_create_ptr()))",
                                   "    pass")
        self.assertEqual(failing([("bindings/_mojolearn_mixture_host.mojo", FIT_HOST),
                                  ("bindings/_mojolearn_mixture_infer_host.mojo", infer)]), [])

    def test_a_host_and_a_device_image_are_two_columns(self):
        device = FIT_HOST.replace("_mojolearn_mixture_host", "_mojolearn_mixture")
        self.assertEqual(failing([("bindings/_mojolearn_mixture_host.mojo", FIT_HOST),
                                  ("bindings/_mojolearn_mixture.mojo", device)]), [])

    def test_a_run_time_constant_or_a_local_key_keeps_tables_apart(self):
        # parallel_table_publish(PARALLEL_TABLE_BASE, ...) / IvfEntryKey(mode, 0, IVF_IMAGE_FULL)
        a = '''
from core.member import table_publish

def build__mojolearn_a_host() -> PythonObject:
    table_publish(TABLE_BASE, 1)
'''
        b = '''
from core.member import table_publish

def build__mojolearn_b_host() -> PythonObject:
    var key = Key(1, 0, TABLE_IVF)
    table_publish(key, 2)
'''
        self.assertEqual(failing([("bindings/_mojolearn_a_host.mojo", a), ("bindings/_mojolearn_b_host.mojo", b)]), [])
        same = b.replace("TABLE_IVF", "TABLE_BASE")
        self.assertEqual(len(failing([("bindings/_mojolearn_a_host.mojo", a),
                                      ("bindings/_mojolearn_b_host.mojo", same)])), 1)

    def test_allow_lines_need_a_reason(self):
        allow, errors = pa.load_allow("host t (core/x.mojo)  # why\nhost u (core/y.mojo)\n")
        self.assertEqual(list(allow), ["host t (core/x.mojo)"])
        self.assertEqual(len(errors), 1)


if __name__ == "__main__":
    unittest.main()
