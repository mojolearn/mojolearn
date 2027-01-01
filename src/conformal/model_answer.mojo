# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CONFORMAL ESTIMATOR IS TOLD BY THE MODEL IT HOLDS, on the host or on the device (lane w1184): `ModelAnswer`, one
answer of a held model, and `ConfNumbers`, the float64 words a conformal request reads of it or of the caller's targets
(conformal/request.mojo `lent`). An answer of a model that left it on the device is a device field: the request reads its
words there, and the RESULT takes the field itself.

CARE: once per model call, or per target array; a host array pays one compare. State: none. A CPU library is lent nothing on
a device and compiles none of the launches."""
from max.gpu.host import DeviceBuffer
from core.device_lent import lent_address
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_word
from core.lent_operand import LENT_RECAST, words_up
from core.io.io_lent import MemberLent
from core.io.io_words import member_y_floats
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_predict_dst import MemberLeft
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray, _device_free_of
from core.session_context import sequence_ctx
from conformal.request import LENT_IN0


struct ModelAnswer(Movable):
    """One answer of a held model. The device words of one that stays there are this value's, freed at its end, until `field`
    hands the answer over."""
    var said: List[ResultArray]  # the answer; none once it is handed over

    def __init__(out self, var answer: ResultArray):
        self.said = List[ResultArray]()
        self.said.append(answer^)

    def there(self) -> Bool:
        """Whether the answer lies on the device."""
        return len(self.said) > 0 and self.said[0].on_device()

    def field(mut self, var name: String) -> ResultArray:
        """The answer under `name`, moved out: the RESULT's from here on."""
        var answer = self.said.pop(0)
        answer.name = name^
        return answer^

    def __deinit__(deinit self):
        if len(self.said) > 0 and self.said[0].on_device():
            var owner = self.said[0].device_word(3)
            var code = self.said[0].device_word(4)
            if owner != 0 and code != 0:
                _device_free_of(code)(owner)


struct ConfNumbers(Movable):
    """n rows of `cols` float64 numbers: a host copy (`words`), or (`at` not 0) words at a device address, which another owner
    keeps or this value holds (`made`, `slots`: float32 or int32 numbers widened there)."""
    var words: List[Float64]
    var n: Int
    var cols: Int
    var at: Int
    var made: List[DeviceBuffer[DType.uint64]]
    var slots: List[MemberLeft]

    def __init__(out self):
        self.words = List[Float64]()
        self.n = 0
        self.cols = 1
        self.at = 0
        self.made = List[DeviceBuffer[DType.uint64]]()
        self.slots = List[MemberLeft]()

    def address(self) -> Int:
        """The words' address, as a request takes it beside `lent`."""
        return self.at if self.at != 0 else Int(self.words.unsafe_ptr())

    def lent(self, which: Int) -> Int:
        """`ConfReq.lent`'s bit of these numbers read as in<which>: 0 for a host copy."""
        return LENT_IN0 << which if self.at != 0 else 0

    def lie_at(mut self, route: DeviceRoute, address: Int, count: Int, dtype: Int) raises -> Bool:
        """The `count` numbers of `dtype` at device `address` as these: float64 ones where they lie, float32 or int32 ones
        widened exactly on the device (one launch). False for any other dtype. Their owner outlives this value."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            if dtype == MEMBER_F64:
                self.at = address
            elif dtype == MEMBER_F32:
                var wide = words_up[DType.uint64](sequence_ctx(), address, count, 1 | (1 << LENT_RECAST), 0)
                self.at = Int(wide.unsafe_ptr())
                self.made.append(wide^)
            elif dtype == MEMBER_I32:
                var lent = MemberLent(route, address, count, 1, MEMBER_I32)
                var wide = MemberLeft(member_y_floats(route, lent.slot.view(), True))
                self.at = lent_address(fold_x_word(wide.slot.slot), 2 * count)
                self.slots.append(wide^)
                _ = lent.slot.given()  # read by the launch above
            else:
                return False
            return True
