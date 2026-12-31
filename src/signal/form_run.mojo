# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN OF A FILTER'S FORM ON A COLUMN (lane w1281, 2026-12-31): `FormRun[DEVICE]` is signal/design_run.mojo's `DesignRun` with
the laying of a call's arrays and the leaving of its answers, for the steps of signal/form_cells.mojo.

WHICH COLUMN. A call that was lent an array on the device (core/device_write.mojo) runs its steps there: every array is read where
it lies, a host array beside it goes up once, and every answer stays. Any other call runs them on the host's cores whatever
device is given: a filter's own few numbers. The steps are the same ones, so the words are.

WHAT COMES HOME of a call on the device is `head`: a status and the counts, which say what is refused and what shape an answer has
(signal/form_cells.mojo FH_*). No coefficient does.

CARE: once per array and per answer of a call. LIFETIMES: `head` and `answer` wait; a caller that ends with neither names the run
again. No state."""
from core.d64_words import dw
from core.device_lent import LentAnswers
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FN_C128, FN_F64, FnArray, FnResult, fn_lent
from signal.design_cells import StepArgs
from signal.design_run import DesignRun
from signal.form_cells import (
    FC_PAIR, FC_REAL, FORM_HEAD, FS_FIRST_ZERO, FS_IMPROPER, FS_NO_DENOMINATOR, FS_NOT_FINITE, FS_OK, FS_SINGULAR,
    FS_ZERO_DENOMINATOR,
)
from signal.samples_run import samples_words

#: what an answer is made of: words as they are, pairs, the real parts of pairs
comptime FORM_WORDS = 0
comptime FORM_PAIRS = 1
comptime FORM_REALS = 2


def form_refused(status: Int) raises:
    """A form's status in SciPy's and numpy's words."""
    if status == FS_OK:
        return
    if status == FS_NO_DENOMINATOR:
        raise Error("ValueError: Denominator must have at least on nonzero element.")
    if status == FS_NOT_FINITE:
        raise Error("LinAlgError: Array must not contain infs or NaNs")
    if status == FS_ZERO_DENOMINATOR:
        raise Error("ValueError: Denominator `a` is zero.")
    if status == FS_FIRST_ZERO:
        raise Error("ValueError: First coefficient of determinant `a` must be non-zero.")
    if status == FS_IMPROPER:
        raise Error("ValueError: Improper transfer function. `num` is longer than `den`.")
    if status == FS_SINGULAR:
        raise Error("LinAlgError: Matrix is singular.")
    raise Error("RuntimeError: mojolearn.signal: a form returned status " + String(status))


struct FormRun[DEVICE: Bool](Movable):
    """The words of one call (module note)."""
    var run: DesignRun[Self.DEVICE]
    #: the answers of a run on the device stay there; a call of host arrays whose steps are worth the device sets this to
    #: `LentAnswers(False)`, and they come home
    var stay: LentAnswers
    #: words past the caller's own, for an array of reals on its way to pairs and pairs on their way to reals
    var side: Int

    def __init__(out self, total: Int, side: Int) raises:
        """`total` words, the head's among them, and `side`: at least the numbers of any array laid as pairs, or answered as reals."""
        self.side = total
        self.stay = LentAnswers(Self.DEVICE)
        comptime if Self.DEVICE:
            self.run = DesignRun[Self.DEVICE](total + max(side, 1))
            self.run.clear(0, FORM_HEAD)  # (a step writes the words of the head that it knows)
        else:
            self.run = DesignRun[Self.DEVICE](List[UInt64](), total + max(side, 1))

    def numbers(mut self, at: Int, x: FnArray) raises:
        """A real array's numbers as the words from `at` on, a complex one's as pairs."""
        var plain = FnArray(x.address, x.dtype & ~DEVICE_ARRAY_BIT, x.dims.copy())
        var count = plain.count() if plain.address != 0 else 0
        if count == 0:
            return
        if on_device(x.dtype):
            if plain.dtype == FN_C128:
                self.run.lend(at, plain.address, 2 * count, FN_F64)
            else:
                self.run.lend(at, plain.address, count, plain.dtype)
            return
        # (a host array is float64 or complex128: the call's cast)
        self.run.put(at, samples_words[DType.float64](plain.address, 2 * count if plain.dtype == FN_C128 else count))

    def pairs(mut self, at: Int, x: FnArray) raises:
        """An array's numbers, real or complex, as pairs from `at` on."""
        if (x.dtype & ~DEVICE_ARRAY_BIT) == FN_C128:
            self.numbers(at, x)
            return
        var count = x.count() if x.address != 0 else 0
        self.numbers(self.side, x)
        self.run.run[FC_PAIR](count, 2 * count, StepArgs(self.side, at))

    def number(mut self, at: Int, value: Float64) raises:
        """One number of the request as the word at `at`."""
        self.run.put(at, [dw(value)])

    def head(mut self) raises -> List[UInt64]:
        """The head's words; waits."""
        return self.run.take(0, FORM_HEAD)

    def answer(mut self, mut r: FnResult, which: Int, at: Int, shape: List[Int], what: Int) raises:
        """The words from `at` on (FORM_*) as the field `which`, left on the device or on the host; waits."""
        var count = 1
        for d in range(len(shape)):  # small-loop(the answer's axes)
            count *= shape[d]
        var dst = self.stay.alloc(r, which, shape)
        if count == 0:
            return
        var words = 2 * count if what == FORM_PAIRS else count
        var src = at
        if what == FORM_REALS:
            src = self.side
            self.run.run[FC_REAL](count, count, StepArgs(at, src))
        if self.stay.there:
            self.run.land(src, words, dst, FN_F64)
            return
        var made = self.run.take(src, words)
        var to = fn_lent[DType.uint64](dst, words)
        for k in range(words):  # small-loop(a filter's numbers)
            to[k] = made[k]

    def give(mut self, mut r: FnResult):
        """The answers handed over: once, at the end."""
        self.stay.give(r)
