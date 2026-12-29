# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SUPERVISED FIT'S y IN A HAND-OFF SLOT, AT THE HOST DOOR (lane w1090; core/member_abi.mojo MEMBER_DEVICE_Y_FIT): what
core/member_host_door.mojo `_fit_steps` does to a host y before the member's FIT, done where y's words lie. A
classifier's labels become its class codes in a second slot, by the library's one encoder run on the device, and only the
classes come home, which classes_ is; a regressor's targets are tested finite there, whole numbers rounded once to float32
there. A y that is refused comes home for the refusal alone: the host's own encoder then says it, in its words and its
order. The slots made here are the fit's (`held`), freed when its frame ends.

COST: once a fit given a y in a slot; nothing for any other fit. No state."""
from core.device_route import DeviceRoute
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_admit_words import member_value_error_finite
from core.member_device_io import (
    member_handoff_finite, member_handoff_home, member_handoff_label_codes, member_words_view, member_y_floats,
)
from core.member_labels import member_labels_encode
from core.member_labels_types import MemberLabels
from core.member_predict_dst import MemberLeft


def handed_labels(route: DeviceRoute, mut y: MemberMatrix, est: String, mut held: List[MemberLeft]) raises -> MemberLabels:
    """The classes of the labels of the hand-off view `y` (float32 or int32, one column), which becomes the view of their
    int32 codes (core/member_labels.mojo `member_labels_encode`, MEMBER_LABELS_CLASSES)."""
    var words = List[UInt64]()
    var codes = member_handoff_label_codes(route, y, words)
    if not codes.given():
        var home = member_handoff_home(route, y)
        var view = MemberMatrix(member_words_view(home, y.rows, y.cols).data, y.rows, y.cols, y.dtype)
        var none = List[Int32]()
        var said = member_labels_encode(view, est, none)  # (raises: it holds a NaN, an infinity or a fraction)
        _ = len(home)  # read through its address above
        raise Error("RuntimeError: mojolearn core: the device refused labels the host encodes as " + String(said.count())
                    + " classes")
    var view = codes.view()
    view.dtype = MEMBER_I32
    held.append(MemberLeft(codes^))
    var dtype = MEMBER_I64 if y.dtype == MEMBER_I32 else MEMBER_F64
    y = view
    return MemberLabels(dtype, words^)


def handed_targets(route: DeviceRoute, x: MemberMatrix, mut y: MemberMatrix, est: String,
                   mut held: List[MemberLeft]) raises:
    """The targets of the hand-off view `y` (one column) as a regressor reads them: float32, finite. A y that is not is
    refused in scikit-learn's words, X first when it is not finite either, as the host door refuses them."""
    if y.dtype == MEMBER_I32:
        var floats = member_y_floats(route, y)
        y = floats.view()
        held.append(MemberLeft(floats^))
        return  # (an int32 is finite)
    if not member_handoff_finite(route, y):
        if not member_handoff_finite(route, x):
            raise Error(member_value_error_finite(est, "X"))
        raise Error(member_value_error_finite(est, "y"))
    y.dtype = MEMBER_F32
