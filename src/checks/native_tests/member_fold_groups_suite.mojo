# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH MEMBERS OF A REQUEST READ ONE FOLD (core/abi/abi_members.mojo): the decision by which Ridge (glm/linear_member.mojo
`_members_alike_w`) and the generalized linear regressors (x_linear/xlinear_member.mojo `_glm_members_alike`) fit or score
several members on rows made ready once. Two members whose views name two parts of ONE array are of two groups: taken for one,
the second would be answered from the first one's rows. Every caller of today hands dense views, so no public call shows
this; the decision is asked directly.

BY HAND, over the array 0, 1, .. 11 (a view's row i begins at (offset + i) * stride): X of 2 x 2 at stride 2 is the rows
(0, 1), (2, 3); from row 2 on, (4, 5), (6, 7); at stride 4, (0, 1), (4, 5). A column of 2 at stride 1 is 0, 1; from row 2 on,
2, 3; at stride 2, 0, 2. Address, rows, columns, type and home are the same for the three each time.

The wrapper is member_fold_groups_check.mojo."""
from std.testing import assert_false, assert_true
from core.abi.abi_core import MemberCall, MemberMatrix
from core.device_route import DEVICE_CPU, DeviceRoute
from core.member_dtypes import MEMBER_I64
from glm.linear_member import _members_alike_w
from x_linear.xlinear_member import _glm_members_alike

comptime _CallAt = MutPointer[MemberCall, MutUntrackedOrigin]


def _member(floats: Int, rows: Int) -> MemberCall:
    """A fit's call over 2 rows: X, y and the weights in the float32 array at `floats`, the row index in the int64 one at
    `rows`."""
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    call.x = MemberMatrix(floats, 2, 2)
    call.y = MemberMatrix(floats, 2, 1)
    call.weights = MemberMatrix(floats, 2, 1)
    call.row_index = MemberMatrix(rows, 2, 1, MEMBER_I64)
    return call^


def _other_part(view: MemberMatrix, strided: Bool) -> MemberMatrix:
    """Another part of the array `view` names, the address the same: twice the stride, or two rows further on."""
    var part = view
    if strided:
        part.stride = 2 * view.stride
    else:
        part.offset = view.offset + 2
    return part


@no_inline
def _alike[GLM: Bool](mut a: MemberCall, mut b: MemberCall) -> Bool:
    """The family's decision. Out of line, so that both calls are real memory where it reads them."""
    var first = _CallAt(unsafe_from_address=Int(MutPointer(to=a)))
    var second = _CallAt(unsafe_from_address=Int(MutPointer(to=b)))
    comptime if GLM:
        return _glm_members_alike(first, second)
    else:
        return _members_alike_w(first, second)


def _check_family[GLM: Bool](family: String) raises:
    var floats = List[Float32](length=12, fill=0.0)
    var numbers = List[Int64](length=12, fill=Int64(0))
    for i in range(12):  # small-loop(the array's words)
        floats[i] = Float32(i)
        numbers[i] = Int64(i)
    var at = Int(floats.unsafe_ptr())
    var rows = Int(numbers.unsafe_ptr())
    var names: List[String] = ["X", "the row index", "y", "the weights"]
    var a = _member(at, rows)
    var same = _member(at, rows)
    assert_true(_alike[GLM](a, same), family + ": two candidates of one fold are not one group")
    for v in range(4):  # small-loop(the views)
        for s in range(2):  # small-loop(the offset, then the stride)
            var b = _member(at, rows)
            if v == 0:
                b.x = _other_part(b.x, s == 1)
            elif v == 1:
                b.row_index = _other_part(b.row_index, s == 1)
            elif v == 2:
                b.y = _other_part(b.y, s == 1)
            else:
                b.weights = _other_part(b.weights, s == 1)
            var said = family + ": two members are one group though " + names[v] + " of the second has another "
            said += String("stride") if s == 1 else String("offset")
            assert_false(_alike[GLM](a, b), said)
            assert_false(_alike[GLM](b, a), said)
    _ = len(floats)  # named by address in the views above
    _ = len(numbers)


def run_checks() raises:
    _check_family[False]("Ridge")
    _check_family[True]("the generalized linear regressors")
