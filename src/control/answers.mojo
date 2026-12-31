# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ANSWERS OF A CONTROL CALL (lane w1296): `ControlAnswers`, the arrays of a call as fields of its RESULT, or, of a call that was lent an
array, as device words of its own (core/device_lent.mojo). Once an answer; no state."""
from core.device_lent import LentAnswers
from core.fn_f5_shared import f5_addr, f5_count, f5_field, f5_fill, f5_mint
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.result_store import ResultArray


struct ControlAnswers(Movable):
    var there: Bool
    var made: LentAnswers
    var fields: List[ResultArray]

    def __init__(out self, there: Bool):
        self.there = there
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()

    def add(mut self, name: String, shape: List[Int], dtype: Int = MEMBER_F32, item: Int = 4) raises -> Int:
        """One more array of `item` bytes a number: the address it is written at (0: it holds no number)."""
        var count = f5_count(shape)
        if self.there and count > 0:
            return self.made.make(name.copy(), dtype, shape, item * count, len(self.fields))
        self.fields.append(f5_field(name.copy(), dtype, shape, False))
        return f5_addr(self.fields[len(self.fields) - 1]) if count > 0 else 0

    def counts(mut self, name: String, values: List[Int32], batch: Bool) raises:
        """One whole number a problem, on the host: (problems,), or a number for one."""
        var shape = List[Int]()
        if batch:
            shape.append(len(values))
        var field = f5_field(name.copy(), MEMBER_I32, shape, False)
        f5_fill(field, values)
        self.fields.append(field^)

    def mint(mut self, notices: List[String], result: Int) raises:
        """The RESULT, with what the caller is told."""
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        if len(notices) > 0:
            result_notices_append(own, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
        f5_mint(own^, result)
