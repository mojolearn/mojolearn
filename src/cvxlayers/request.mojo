# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF THE CONVEX LAYERS HANDS A COLUMN: the arrays it reads and answers, each where it lies, and the plan
(cvxlayers/words.mojo). Built once a call; no state."""
from core.device_lent import LentAnswers
from core.fn_f5_shared import f5_addr, f5_count, f5_field
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.result_store import ResultArray
from cvxlayers.words import CvShape, PW_CONES

# the places among `CvRequest.given`: the program's, then the backward's
comptime G_P = 0
comptime G_C = 1
comptime G_A = 2
comptime G_B = 3
comptime G_G = 4
comptime G_H = 5
comptime G_X = 6
comptime G_Y = 7
comptime G_S = 8
comptime G_GX = 9
comptime G_GY = 10
comptime G_GS = 11
comptime G_COUNT = 12


@fieldwise_init
struct CvArray(ImplicitlyCopyable, Movable):
    """`count` 32-bit numbers at `address` (0: not given), on the device where `there`."""
    var address: Int
    var count: Int
    var there: Bool


struct CvRequest(Movable):
    var g: CvShape
    var batch: Int
    var iterations: Int
    var plan: List[Int32]
    var weight: Float64
    var eps: Float64
    var given: List[CvArray]
    var answers: List[CvArray]

    def __init__(out self, g: CvShape, cones: List[Int], batch: Int):
        """`cones`: the rows of each second-order cone."""
        self.g = g
        self.batch = batch
        self.iterations = 0
        self.weight = 0.0
        self.eps = 0.0
        self.plan = List[Int32](length=PW_CONES + g.k + 1 + g.m, fill=Int32(0))
        self.given = List[CvArray](length=G_COUNT, fill=CvArray(0, 0, False))
        self.answers = List[CvArray]()
        var row = g.z + g.l
        for i in range(g.z):  # small-loop(the plan's words: once a call)
            self.plan[PW_CONES + g.k + 1 + i] = Int32(-1)
        for i in range(g.l):  # small-loop(as above)
            self.plan[PW_CONES + g.k + 1 + g.z + i] = Int32(i)
        for q in range(g.k):  # small-loop(the cones)
            self.plan[PW_CONES + q] = Int32(row)
            for _ in range(cones[q]):  # small-loop(a cone's rows)
                self.plan[PW_CONES + g.k + 1 + row] = Int32(g.l + q)
                row += 1
        self.plan[PW_CONES + g.k] = Int32(row)

    def says(mut self, word: Int, value: Int):
        self.plan[word] = Int32(value)

    def there(self) -> Bool:
        """An array of the call lies on the device: its answers stay there."""
        for k in range(len(self.given)):  # small-loop(the call's arrays)
            if self.given[k].there:
                return True
        return False


struct CvFields(Movable):
    """The answers of one call: fields of the RESULT on the host, or device words that become its fields."""
    var made: LentAnswers
    var fields: List[ResultArray]

    def __init__(out self, there: Bool):
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()

    def add(mut self, name: String, shape: List[Int], whole: Bool = False) raises -> CvArray:
        """One more: float32 numbers, or (`whole`) int32 ones."""
        var count = f5_count(shape)
        var dtype = MEMBER_I32 if whole else MEMBER_F32
        if self.made.there and count > 0:
            return CvArray(self.made.make(name.copy(), dtype, shape, 4 * count, len(self.fields)), count, True)
        var field = f5_field(name.copy(), dtype, shape, False)
        var address = f5_addr(field)
        self.fields.append(field^)
        return CvArray(address, count, False)

    def hand(mut self) -> List[ResultArray]:
        """All of them, moved."""
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        return own^
