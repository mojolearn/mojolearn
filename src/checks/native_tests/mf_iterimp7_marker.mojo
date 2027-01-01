# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Lane mf-iterimp7: the unlabeled-marker code an IterativeImputer classifier step writes for LabelPropagation /
LabelSpreading (x_prep/iterimp_run.mojo `iterimp_marker_code`), and the member's default (no marker word), with
no Python. Oracle from scikit-learn's own reading of the step's target (sklearn/semi_supervised/_label_propagation.py
`fit`: `unlabeled = y == -1`, `classes = np.unique(y)`, `classes = classes[classes != -1]`), written from that
source, not from the module under test: the marker's code is the position of -1 among the step's ascending classes
(`iterimp_class_values` makes them ascending, np.unique's order).

 1. Classes [-1, 0, 2]: code 0; [-3, -1, 4]: code 1; [-2, -1]: code 1 (the marker is the last class).
 2. No -1: [0, 1, 2] and [-2, 3]: -1 (the step writes nothing; the plan keeps its -1.0 "no marker" word); an empty
    class list: -1.
 3. Only -1 itself counts: [-0.99999994 (the float32 next to -1), 0]: -1; and IterImpMember's default is not
    unlabeled (a kind without C43 codes is fitted on its codes as read).
 4. The C43 codes a LabelPropagation step fits on (wave34, `iterimp_unlabeled_codes`): classes [-3, -1, 4] (marker
    code 1), codes [0, 1, 2, 1, 0, 2] become [0, -1, 1, -1, 0, 1] by hand (the -1 rows -1, the class 4 moves down to
    code 1, the class -3 keeps code 0); marker -1 (no -1 class): the codes unchanged; 70 rows alternating codes 1 / 0
    with marker 0 (more rows than one task): [0, -1, 0, -1, ...].

FAIL-PROOF EDITS (each must make the named case fail): in `iterimp_marker_code` compare `classes[c] == Float32(1.0)`
(case 1); return 0 instead of -1 after the loop (case 2); compare `classes[c] <= Float32(-1.0)` (case 1, [-3, -1, 4]
gives 0); initialise `self.unlabeled = True` in IterImpMember (case 3); in `iterimp_unlabeled_codes` write
`code - 1` for `code >= marker` (case 4: the -1 rows become 0).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.abi.abi_core import MemberPlan
from x_prep.iterimp_run import iterimp_marker_code, iterimp_unlabeled_codes, IterImpMember

comptime CASES = 4


def _code(values: List[Float32], want: Int, label: String) raises:
    var got = iterimp_marker_code(values)
    require(got == want, label + ": got " + String(got) + " want " + String(want))


def check_marker_found() raises:
    var a: List[Float32] = [-1.0, 0.0, 2.0]
    _code(a, 0, "[-1, 0, 2]")
    var b: List[Float32] = [-3.0, -1.0, 4.0]
    _code(b, 1, "[-3, -1, 4]")
    var c: List[Float32] = [-2.0, -1.0]
    _code(c, 1, "[-2, -1]")


def check_no_marker() raises:
    var a: List[Float32] = [0.0, 1.0, 2.0]
    _code(a, -1, "[0, 1, 2]")
    var b: List[Float32] = [-2.0, 3.0]
    _code(b, -1, "[-2, 3]")
    _code(List[Float32](), -1, "[]")


def check_near_and_default() raises:
    var a: List[Float32] = [-0.99999994, 0.0]
    _code(a, -1, "[-0.99999994, 0]")
    var member = IterImpMember(MemberPlan(), False, False)
    require(not member.unlabeled, "IterImpMember default: unlabeled is set")


def _codes_equal(got: List[Int32], want: List[Int32], label: String) raises:
    require(len(got) == len(want), label + ": length " + String(len(got)))
    for i in range(len(want)):  # small-loop(fixture codes)
        require(got[i] == want[i], label + ": row " + String(i) + " got " + String(got[i]) + " want " + String(want[i]))


def check_unlabeled_codes() raises:
    var codes: List[Int32] = [0, 1, 2, 1, 0, 2]
    iterimp_unlabeled_codes(codes, 6, 1)
    var want: List[Int32] = [0, -1, 1, -1, 0, 1]
    _codes_equal(codes, want, "classes [-3, -1, 4]")
    var kept: List[Int32] = [0, 1, 2]
    iterimp_unlabeled_codes(kept, 3, -1)
    var same: List[Int32] = [0, 1, 2]
    _codes_equal(kept, same, "no marker")
    # even rows code 1 (-> 0), odd rows the marker's code 0 (-> -1)
    var many = List[Int32](length=70, fill=Int32(0))
    var many_want = List[Int32](length=70, fill=Int32(-1))
    for i in range(0, 70, 2):  # small-loop(fixture rows)
        many[i] = Int32(1)
        many_want[i] = Int32(0)
    iterimp_unlabeled_codes(many, 70, 0)
    _codes_equal(many, many_want, "70 rows, marker 0")


def test_mf_iterimp7_marker() raises:
    def run_case(which: Int) raises:
        if which == 0:
            check_marker_found()
        elif which == 1:
            check_no_marker()
        elif which == 2:
            check_near_and_default()
        else:
            check_unlabeled_codes()

    check_cases("mf_iterimp7_marker", CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
