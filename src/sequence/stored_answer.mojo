# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ANSWER A STATE OF THIS FAMILY KEEPS UNTIL ITS NEXT CALL (a forecaster's forecast; a recurrent network's
hidden_sequence and step): float32 rows in host words, or in a slot of the hand-off store the operation writes in their
place. A leaf: layouts and the slot's own calls, no fit. No state of its own."""
from std.memory import ArcPointer
from core.device_route import DeviceRoute
from core.member_abi import MemberMatrix
from core.member_device_io import member_handoff_new, member_handoff_read, member_x_word
from core.member_predict_dst import MemberLeft


struct StoredAnswer(Copyable, Movable):
    """rows x cols float32, where the call that made them had its rows: host words, or a slot."""
    var words: List[Float32]
    var there: List[ArcPointer[MemberLeft]]

    def __init__(out self):
        self.words = List[Float32]()
        self.there = List[ArcPointer[MemberLeft]]()

    def __init__(out self, route: DeviceRoute, there: Bool, rows: Int, cols: Int) raises:
        self.words = List[Float32](length=0 if there else rows * cols, fill=0.0)
        self.there = List[ArcPointer[MemberLeft]]()
        if there and rows * cols > 0:
            self.there.append(ArcPointer(MemberLeft(member_handoff_new(route, rows, cols))))

    def address(self) -> Int:
        """What an operation writes or reads the answer by: a host address, or the slot's address word (below 0)."""
        return member_x_word(self.there[0][].slot.view()) if len(self.there) > 0 else Int(self.words.unsafe_ptr())

    def given(self) -> Bool:
        return len(self.there) > 0 or len(self.words) > 0

    def host(mut self) raises -> Int:
        """Its host words, those of a slot brought home once, counted, for the readers that are on the host (a saved model)."""
        if len(self.there) > 0:
            ref h = self.there[0][].slot
            var home = List[Float32](length=h.rows * h.cols, fill=0.0)
            member_handoff_read(h, Int(home.unsafe_ptr()))
            self.words = home^
            self.there = List[ArcPointer[MemberLeft]]()
        return Int(self.words.unsafe_ptr())

    def view(mut self, stays: Bool, rows: Int) raises -> MemberMatrix:
        """The answer of `rows` rows as an export: the slot's own view to a caller that keeps answers on the device
        (`stays`), else host words (`host`)."""
        if stays and len(self.there) > 0:
            return self.there[0][].slot.view()
        var at = self.host()
        return MemberMatrix(at, rows, len(self.words) // max(rows, 1))
