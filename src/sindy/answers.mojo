# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF mojolearn.sindy ANSWERS: its float32 numbers, where the call's arrays lie (a program it answers: usermodel/record_save.mojo). Host,
once a call; no state."""
from core.device_lent import LentAnswers
from core.fn_f5_shared import f5_addr, f5_count, f5_field, f5_fill, f5_mint
from core.member_dtypes import MEMBER_F32
from core.result_store import ResultArray


struct SindyAnswers(Movable):
    """The float32 answers of a call: a field of the RESULT each, or device words of the call's where an array was lent there."""

    var made: LentAnswers
    var fields: List[ResultArray]
    var at: List[Int]

    def __init__(out self, there: Bool):
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()
        self.at = List[Int]()

    def add(mut self, name: String, shape: List[Int]) raises:
        if self.made.there:
            self.at.append(self.made.make(name.copy(), MEMBER_F32, shape, 4 * f5_count(shape), len(self.fields)))
            return
        var field = f5_field(name, MEMBER_F32, shape, False)
        self.at.append(f5_addr(field))
        self.fields.append(field^)

    def skip(mut self):
        """An answer this call has not: nothing is given to address 0."""
        self.at.append(0)

    def mint(mut self, var more: List[ResultArray], result: Int) raises:
        """The RESULT: these, then `more`."""
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        for k in range(len(more)):  # small-loop(the call's few counts)
            own.append(more[k].copy())
        f5_mint(own^, result)


def numbers_field(name: String, values: List[Float32], shape: List[Int]) raises -> ResultArray:
    """A host field of those numbers."""
    var field = f5_field(name, MEMBER_F32, shape, False)
    f5_fill(field, values)
    return field^
