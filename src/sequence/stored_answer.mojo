# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ANSWER A STATE OF THIS FAMILY KEEPS UNTIL ITS NEXT CALL (a forecaster's forecast; a recurrent network's
hidden_sequence and step): float32 rows in host words, or in a slot of the hand-off store the operation writes in their
place. A leaf: layouts and the slot's own calls, no fit. No state of its own."""
from std.memory import ArcPointer, unsafe_memcpy
from core.device_route import DeviceRoute
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.abi.abi_core import MemberMatrix
from core.io.io_columns import member_handoff_columns, member_identity_columns
from core.io.io_core import (
    member_handoff_home, member_handoff_new, member_handoff_read, member_handoff_write_list, member_word_view,
    member_x_word,
)
from core.member_predict_dst import MemberLeft

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def answer_copy_rows(src: Int, dst: Int, rows: Int, cols: Int, src_cols: Int):
    """`dst` (rows x cols float32, dense) = the first `cols` words of each `src` row (rows x src_cols, dense), split
    over the rows across the host workers: one copy per task where the two widths are equal, else one per row."""
    if rows <= 1 or cols == 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=_F32P(unsafe_from_address=src), count=rows * cols)
        return
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)

    def task(unit: Int) {imm src, imm dst, imm chunk, imm rows, imm cols, imm src_cols}:
        var first = unit * chunk
        var last = min((unit + 1) * chunk, rows)
        if last <= first:
            return
        if src_cols == cols:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=dst + first * cols * 4),
                src=_F32P(unsafe_from_address=src + first * cols * 4), count=(last - first) * cols)
            return
        for r in range(first, last):  # one task's rows
            unsafe_memcpy(dest=_F32P(unsafe_from_address=dst + r * cols * 4),
                src=_F32P(unsafe_from_address=src + r * src_cols * 4), count=cols)

    host_parallelize(task, tasks)


def answer_first_steps(route: DeviceRoute, src: Int, dst: Int, batch: Int, h: Int, stored_h: Int) raises:
    """The first h of each series' `stored_h` steps at `src` into `dst` (batch x h), each a host address or a slot's address
    word: host to host as `answer_copy_rows`; slot to slot on the device; a slot read into host words is brought home once,
    counted; host words into a slot (a state fitted on them, asked by a caller that keeps answers on the device) go up
    once."""
    if batch * h < 1:
        return
    if src >= 0 and dst >= 0:
        answer_copy_rows(src, dst, batch, h, stored_h)
        return
    if src < 0 and dst < 0:
        member_handoff_columns(route, member_word_view(src, batch, stored_h), member_identity_columns(h),
                               member_word_view(dst, batch, h), 0, 1.0)
        return
    if src < 0:
        var home = member_handoff_home(route, member_word_view(src, batch, stored_h))
        answer_copy_rows(Int(home.unsafe_ptr()), dst, batch, h, stored_h)
        _ = len(home)  # read through its address above
        return
    var rows = List[Float32](length=batch * h, fill=0.0)
    answer_copy_rows(src, Int(rows.unsafe_ptr()), batch, h, stored_h)
    member_handoff_write_list(route, member_word_view(dst, batch, h), rows)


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
