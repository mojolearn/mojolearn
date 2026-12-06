# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_hand_numbers.py: a text-listed function table (`<STEM>_OPERATIONS = "0 name -;..."`) checks the
reader names the list derives (lane GENFIX3, GENFIX2's doubt): `<STEM>_<NAME>` must carry its entry's code."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import check_hand_numbers as hn  # noqa: E402


def problems_of(tmp_path, text):
    path = tmp_path / "x_fn_entry.mojo"
    path.write_text(text)
    scans = [hn.scan_file(str(path))]
    hn.resolve_values(scans)
    tables = hn.find_tables(str(tmp_path), scans, {})
    found = []
    hn.check_tables(str(tmp_path), tables, found)
    return found


LIST = ('comptime XFAM_FN_ADDRESSES = 4\n'
        'comptime XFAM_FN_INTS = 8\n'
        'comptime XFAM_FN_OPERATION_COUNT = 3\n'
        'comptime XFAM_FN_OPERATIONS = "0 alpha -;1 beta -;2 gamma_rate -"\n')


def test_derived_names_agreeing_with_the_list_pass(tmp_path):
    # (the word counts beside the count are not codes, and a reader name the list does not derive is not read)
    found = problems_of(tmp_path, LIST + 'comptime XFAM_FN_ALPHA = 0\ncomptime XFAM_FN_BETA = 1\n'
                                         'comptime XFAM_FN_GAMMA_RATE = 2\ncomptime XFAM_FN_GAMMA_OP = 0\n')
    assert found == [], found


def test_a_derived_name_on_another_code_is_a_problem(tmp_path):
    found = problems_of(tmp_path, LIST + 'comptime XFAM_FN_ALPHA = 0\ncomptime XFAM_FN_BETA = 0\n')
    assert any("XFAM_FN_BETA" in x and "= 0, but the list's entry XFAM_FN_OPERATIONS[beta] is code 1" in x
               for x in found), found
    assert not any("XFAM_FN_ALPHA" in x for x in found), found
