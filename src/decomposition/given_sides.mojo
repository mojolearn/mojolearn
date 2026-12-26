# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DENSE RIGHT SIDES OF A sparse.linalg DIRECT CALL WHERE ITS CALLER HAS THEM (lane w924, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): a float32 or float64 array on the host or lent on the device
(core/device_lent.mojo), as the float64 words the runs of this directory take (decomposition/structured_run.mojo
`StWords`), whose context is the session's queue (core/structured_context.mojo).

  finite     SciPy's asarray_chkfinite, asked where the array lies
  send       its numbers as float64 words to the run's words: the host's widening and one upload, or one launch (float32) or
             one device copy (float64) from where they lie
  sent       the same into new words
  home       float64 numbers on the host, for a run that takes its right sides in blocks

ONE ARITHMETIC. A float32 is widened exactly on either way; every number after it is the run's own.

CARE: once per array of a call; a host array pays one Bool test a step. No state."""
from core.device_lent import LENT_INFINITE, LENT_NAN, device_view, lent_home, lent_marks
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FN_F32, FN_F64, fn_lent
from core.lent_operand import _launch_recast
from core.neural_context import process_ctx
from core.structured_context import STRUCTURED_CTX_SLOT
from decomposition.sparse_matrix64 import sp_given, sp_send64
from decomposition.structured_fn_entry import SfArray, _finite, _wide
from decomposition.structured_run import StWords

comptime _LENT_IN_CPU = "RuntimeError: mojolearn core: a CPU library was lent an array on a device"


def sides_there(mut x: SfArray) -> Bool:
    """Whether the dense array x lies on the device; its dtype is the plain one from here on. (A sparse array's descriptor
    is host memory: `sparse_values_home`.)"""
    if not on_device(x.dtype):
        return False
    x.dtype = x.dtype & ~DEVICE_ARRAY_BIT
    return x.address != 0


def sparse_values_home[DEVICE: Bool](mut x: SfArray, mut words: List[Int64], mut values: List[Float32]) raises:
    """The sparse array x whose stored values a session lent on the device, with them on the host: its structure is read
    there, and the solver takes a sparse right side by its columns. `words` and `values` hold the descriptor and the values
    past the call's last read of x. Nothing for an array whose values are the host's own (one bit test)."""
    if not sp_given(x) or x.address == 0:
        return
    var given = fn_lent[DType.int64](x.address, 12)
    if not on_device(Int(given[5])):
        return
    comptime if DEVICE:
        var dtype = Int(given[5]) & ~DEVICE_ARRAY_BIT
        words = List[Int64](capacity=12)
        for k in range(12):  # small-loop(the descriptor's words)
            words.append(given[k])
        # (copied as 4-byte words, whatever they hold)
        values = lent_home(Int(given[4]), Int(given[3]) * (2 if dtype == FN_F64 else 1))
        words[4] = Int64(Int(values.unsafe_ptr()))
        words[5] = Int64(dtype)
        x.address = Int(words.unsafe_ptr())
    else:
        raise Error(_LENT_IN_CPU)


struct GivenSides[DEVICE: Bool](Movable):
    """`count` numbers of the call, on the device when `there`; `wide` holds a host array's widened ones until the run's
    wait."""
    var x: SfArray
    var count: Int
    var there: Bool
    var wide: List[Float64]

    def __init__(out self, x: SfArray, there: Bool):
        self.x = x.copy()
        self.count = x.count()
        self.there = there and self.count > 0
        self.wide = List[Float64]()

    def finite(self) raises:
        """The host's own refusal of an infinity or a NaN."""
        if not self.there:
            _finite(self.x)
            return
        comptime if Self.DEVICE:
            var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
            var found = (lent_marks[DType.uint64](ctx, self.x.address, self.count) if self.x.dtype == FN_F64
                         else lent_marks(ctx, self.x.address, self.count))
            if (found & (LENT_NAN | LENT_INFINITE)) != 0:
                raise Error("ValueError: array must not contain infs or NaNs")
        else:
            raise Error(_LENT_IN_CPU)

    def send(mut self, mut dst: StWords[DType.uint64, Self.DEVICE]) raises:
        """The numbers into the first `count` words of `dst`, enqueued."""
        if not self.there:
            self.wide = _wide(self.x)
            sp_send64(dst, self.wide, self.count)
            return
        comptime if Self.DEVICE:
            var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
            if self.x.dtype == FN_F32:
                _launch_recast[True](ctx, self.x.address, dst.at(), self.count)
                return
            var theirs = device_view[DType.uint64](ctx, self.x.address, self.count)
            var own = device_view[DType.uint64](ctx, Int(dst.at()), self.count)
            ctx.enqueue_copy(dst_buf=own, src_buf=theirs)
            _ = theirs^  # views: the caller owns the one, the run the other
            _ = own^
        else:
            raise Error(_LENT_IN_CPU)

    def sent(mut self) raises -> StWords[DType.uint64, Self.DEVICE]:
        """The numbers as words of the run's column, enqueued."""
        var made = StWords[DType.uint64, Self.DEVICE](self.count, 0, False)
        self.send(made)
        return made^

    def home(self) raises -> List[Float64]:
        """The numbers on the host, widened."""
        if not self.there:
            return _wide(self.x)
        comptime if Self.DEVICE:
            var words = lent_home(self.x.address, self.count * (2 if self.x.dtype == FN_F64 else 1))
            var numbers = _wide(SfArray(Int(words.unsafe_ptr()), self.x.dtype, self.x.dims.copy()))
            _ = len(words)  # read through its address above
            return numbers^
        else:
            raise Error(_LENT_IN_CPU)

    def keep(self):
        """Named after the run's wait: a host array's words were read by the upload."""
        pass
