# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NESTING FIELDS OF A DOTTED RESULT (lane core-state, 2026-12-07; split out of core_state_check.mojo by lane
w40-heavy-import, 2026-12-12): core/result_store.mojo ResultNesting lists each path once with its form and count, and
carries no field when every form is the default. It reads result_store only, so it compiles in seconds; in
core_state_check.mojo it shared a program that compiles the whole member route (the state blob and clone cases make
states by name: 2,596 s and 21.5 GB alone, cpc1-0090). Same case, same assertions."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.result_store import ResultNesting, RESULT_NESTING, RESULT_NESTING_FORMS, RESULT_NESTING_COUNTS
from core.result_store import RESULT_FORM_LIST, RESULT_FORM_TUPLE

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def test_nesting_fields_list_each_path_once() raises:
    var none = ResultNesting()
    require(len(none.fields()) == 0, "a RESULT with every form the default carries no nesting field")
    var nesting = ResultNesting()
    nesting.as_list(String(""), 5)
    nesting.as_list(String("param_groups"), 3)
    nesting.as_tuple(String("param_groups.0.betas"), 2)
    nesting.as_list(String("other"), 4)
    var fields = nesting.fields()
    require(len(fields) == 3, "the nesting is three fields")
    require(fields[0].name == RESULT_NESTING and fields[0].rows == 4, "the paths field")
    # lane w712: the deepest path first, paths of one depth as gathered, the root last
    var want = String("param_groups.0.betas|param_groups|other||")
    var got = String("")
    for k in range(len(fields[0].data)):  # small-loop(the paths' bytes)
        got += "|" if fields[0].data[k] == 0 else chr(Int(fields[0].data[k]))
    require(got == want, "the paths are not deepest first: " + got)
    require(fields[1].name == RESULT_NESTING_FORMS and fields[2].name == RESULT_NESTING_COUNTS, "the field names")
    var forms = _I64P(unsafe_from_address=Int(fields[1].data.unsafe_ptr()))
    var counts = _I64P(unsafe_from_address=Int(fields[2].data.unsafe_ptr()))
    require(forms[0] == Int64(RESULT_FORM_TUPLE) and forms[1] == Int64(RESULT_FORM_LIST), "the forms")
    require(counts[0] == 2 and counts[1] == 3 and counts[2] == 4 and counts[3] == 5, "the counts")
    # lane fix-trees-meta (native checks 193a89cbe1: "the forms"): `forms` / `counts` read the fields' words through
    # addresses; the fields are named again here (freed at their last named use before: AGENTS.md part 6)
    _ = len(fields)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
