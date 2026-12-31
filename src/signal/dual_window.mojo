# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A short-time Fourier transform's window and the windows that undo it (lane w804, 2026-12-23; scipy.signal 1.18.1,
_short_time_fft.py): the canonical dual window of a window and a step, and the dual window closest to a wished one
(closest_STFT_dual_window).

WHERE A WINDOW LIES (lane w1281). `ShortWindow[THERE]` holds a window's samples as pairs of float64 words, on the device where the
call lent it there, else on the host. What comes home is what the slices' places and the scalings are decided by (`look`): whether
the samples are finite, the first and the last that is not 0, three sums and the largest size. No sample does.

The dual windows are made on the call's column (lane w830) by signal/window_cells.mojo's steps, one body of both columns: the
samples a whole number of steps apart are added once, ascending, for the `hop` places they share (one element each), and every
sample of an answer is an element of its own; the sums of the scaling factor go by runs of WINDOW_RUN samples, the runs added in
order. LIFETIMES: `_kept` and `closest_dual` wait before the run they read ends. No state."""
from core.d64_words import dcanon, dto_f32, dv, dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_C128, FN_F32, FN_F64, FnArray, FnIntPtr, FnResult, fn_shape_text
from core.device_write import DEVICE_ARRAY_BIT
from signal.design_cells import StepArgs
from signal.form_cells import FORM_HEAD
from signal.form_run import FORM_PAIRS, FORM_REALS, FormRun
from signal.more_request import mo_array, mo_lent, mo_word
from signal.sig_math import m64, sqrt64
from signal.system_cells import SC_SCALED
from signal.window_cells import (
    WC_ABOVE, WC_BELOW, WC_CLOSEST, WC_COMBS, WC_CROSS, WC_DUAL, WC_FACTOR, WC_LOOK, WC_LOOKED, WC_ONES, WC_POWER, WC_ROOT,
    WF_FINITE, WF_FIRST, WF_IM, WF_LAST, WF_MOST, WF_POWER, WF_RE, WF_WORDS, WINDOW_RUN,
)

#: numpy.finfo(float64).resolution
comptime _RESOLUTION = 1e-15


@always_inline
def _runs(count: Int) -> Int:
    return (count + WINDOW_RUN - 1) // WINDOW_RUN


def complex_given(x: FnArray) -> Bool:
    """Whether an array, wherever it lies, holds complex128 numbers."""
    return (x.dtype & ~DEVICE_ARRAY_BIT) == FN_C128


def window_looked[COLUMN: Bool](mut t: FormRun[COLUMN], at: Int, count: Int, room: Int) raises:
    """WC_LOOKED's words of the `count` pairs at `at`, at `room`, with the runs' behind them (`_runs(count) + 1` times WF_WORDS)."""
    t.run.run[WC_LOOK](_runs(count), 8 * count, StepArgs(at, count, room + WF_WORDS))
    t.run.run[WC_LOOKED](1, WF_WORDS * _runs(count), StepArgs(room + WF_WORDS, _runs(count), room))


struct ShortWindow[THERE: Bool](Movable, Sized):
    """A window (module note): its pairs behind the head of a run, and what is known of them on the host."""
    var t: FormRun[Self.THERE]
    var count: Int
    var is_complex: Bool
    var finite: Bool
    #: the first sample that is not 0, and the one after the last
    var first: Int
    var last: Int
    var re: Float64
    var im: Float64
    var power: Float64
    #: the largest size
    var most: Float64

    def __init__(out self, count: Int, is_complex: Bool) raises:
        """`count` samples that are laid behind this, then looked at."""
        self.t = FormRun[Self.THERE](FORM_HEAD + 2 * count + WF_WORDS * (_runs(count) + 1), count)
        self.count = count
        self.is_complex = is_complex
        self.finite = True
        self.first = 0
        self.last = count
        self.re = 0.0
        self.im = 0.0
        self.power = 0.0
        self.most = 0.0

    def __init__(out self, x: FnArray, what: String) raises:
        """The window a call gives, refused unless it is 1-D and finite."""
        if x.rank() != 1 or x.count() < 1:
            raise Error("ValueError: Parameter " + what + " must be 1d, but " + what + ".shape=" + fn_shape_text(x.dims) + "!")
        self = Self(x.count(), complex_given(x))
        self.t.pairs(FORM_HEAD, x)
        self.look()
        if not self.finite:
            raise Error("ValueError: Parameter " + what + " must have finite entries!")

    def __len__(self) -> Int:
        return self.count

    def look(mut self) raises:
        """The host's numbers of the samples as they are now; waits."""
        var room = FORM_HEAD + 2 * self.count
        window_looked(self.t, FORM_HEAD, self.count, room)
        var words = self.t.run.take(room, WF_WORDS)
        self.finite = words[WF_FINITE] != 0
        self.first = Int(words[WF_FIRST])
        self.last = Int(words[WF_LAST])
        self.re = dv(words[WF_RE])
        self.im = dv(words[WF_IM])
        self.power = dv(words[WF_POWER])
        self.most = sqrt64(dv(words[WF_MOST]))

    def scale(mut self, by: Float64) raises:
        """Every sample times `by`; the host's numbers are the old ones until the next `look`."""
        self.t.run.run[SC_SCALED](2 * self.count, 2 * self.count, StepArgs(FORM_HEAD, FORM_HEAD, d0=dw(by)))

    def floats(mut self) raises -> List[Float32]:
        """The samples as float32 pairs on the host."""
        var words = self.t.run.take(FORM_HEAD, 2 * self.count)
        var made = List[Float32](capacity=len(words))
        for i in range(len(words)):  # small-loop(a window's samples)
            made.append(dto_f32(dcanon(words[i])))
        return made^

    def floats(mut self, address: Int) raises:
        """The samples as float32 pairs at device `address`; waits."""
        self.t.run.land(FORM_HEAD, 2 * self.count, address, FN_F32)

    def put(mut self, mut r: FnResult, which: Int, is_complex: Bool) raises:
        """The samples as the field `which`."""
        if is_complex:
            r.dtypes[which] = FN_C128
        self.t.answer(r, which, FORM_HEAD, [self.count], FORM_PAIRS if is_complex else FORM_REALS)


def _laid[DEVICE: Bool, THERE: Bool](mut t: FormRun[DEVICE], at: Int, mut win: ShortWindow[THERE]) raises:
    """A window's pairs as the words of a run on the call's column from `at` on."""
    comptime if THERE:
        t.run.lend(at, win.t.run.address(FORM_HEAD), 2 * len(win), FN_F64)
    else:
        t.run.put(at, win.t.run.take(FORM_HEAD, 2 * len(win)))


def _kept[DEVICE: Bool, THERE: Bool](mut t: FormRun[DEVICE], at: Int, count: Int, is_complex: Bool) raises -> ShortWindow[THERE]:
    """The `count` pairs at `at` as a window of its own, looked at; waits."""
    var made = ShortWindow[THERE](count, is_complex)
    comptime if THERE:
        made.t.run.lend(FORM_HEAD, t.run.address(at), 2 * count, FN_F64)
    else:
        made.t.run.put(FORM_HEAD, t.run.take(at, 2 * count))
    made.look()
    return made^


def twin[THERE: Bool](mut win: ShortWindow[THERE]) raises -> ShortWindow[THERE]:
    """The same window once more."""
    return _kept[THERE, THERE](win.t, FORM_HEAD, len(win), win.is_complex)


def _dual_made[DEVICE: Bool, THERE: Bool](mut win: ShortWindow[THERE], hop: Int, root: Bool) raises -> ShortWindow[THERE]:
    """The window over the sum of its squared sizes at every step of `hop`, or (`root`) over that sum's root."""
    var m = len(win)
    var powers = FORM_HEAD + 2 * m
    var enough = powers + hop
    var made = enough + 1
    var t = FormRun[DEVICE](made + 2 * m, 1)
    _laid(t, FORM_HEAD, win)
    var args = StepArgs(FORM_HEAD, m, hop, 0, powers, 0, made)
    t.run.run[WC_POWER](hop, 8 * (m + hop), args)
    t.run.run[WC_COMBS](1, 4 * hop, StepArgs(powers, hop, enough, 1 if root else 0, d0=dw(_RESOLUTION),
                                             d1=dw(m64(_RESOLUTION, win.most))))
    if t.run.take(enough, 1)[0] == 0:
        if root:
            raise Error("ValueError: Parameter desired_win does not have valid STFT dual window for hop=" + String(hop) + "!")
        raise Error("ValueError: Short-time Fourier Transform not invertible!")
    if root:
        t.run.run[WC_ROOT](hop, 8 * hop, StepArgs(powers, powers))
    t.run.run[WC_DUAL](m, 8 * m, args)
    var kept = _kept[DEVICE, THERE](t, made, m, win.is_complex)
    _ = t^  # its words are read by the copy in `_kept`, which is done
    return kept^


def canonical_dual[DEVICE: Bool, THERE: Bool](mut win: ShortWindow[THERE], hop: Int) raises -> ShortWindow[THERE]:
    """win over the sum of |win|^2 at every step of `hop`; refused where one adds up to nothing (no inverse)."""
    if hop > len(win):
        raise Error("ValueError: hop=" + String(hop) + " is larger than window length of " + String(len(win))
                    + " => STFT not invertible!")
    return _dual_made[DEVICE, THERE](win, hop, False)


def unit_combs[DEVICE: Bool, THERE: Bool](mut win: ShortWindow[THERE], hop: Int) raises -> ShortWindow[THERE]:
    """win over the norm of its samples a whole number of steps apart (ShortTimeFFT.from_win_equals_dual)."""
    return _dual_made[DEVICE, THERE](win, hop, True)


def closest_dual[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """closest_STFT_dual_window: arrays 0 win, 1 desired_dual (not given: ones); words 0 hop, 1 scaled. Of a call lent a window on
    the device both are read there and both answers stay there."""
    var wx = mo_array(a, q, 0)
    var dx = mo_array(a, q, 1)
    if wx.rank() != 1 or (dx.address != 0 and (dx.rank() != 1 or dx.count() != wx.count())):
        raise Error("ValueError: Parameters `win` and `desired_dual` are not 1d arrays of equal length (win.shape="
                    + fn_shape_text(wx.dims) + ", desired_dual.shape=" + fn_shape_text(dx.dims) + ")!")
    var m = wx.count()
    var hop = mo_word(q, 0)
    var runs = _runs(m)
    var win = FORM_HEAD
    var wished = win + 2 * m
    # (the two windows' looks: the numbers the host reads of each, and their runs')
    var looks = wished + 2 * m
    var looks_size = WF_WORDS * (runs + 1)
    var enough = looks + 2 * looks_size
    var factor = enough + 1
    var powers = factor + 2
    var places = max(min(hop, m), 0)
    var cross = powers + places
    var above = cross + 2 * places
    var below = above + 2 * runs
    var made = below + runs
    var t = FormRun[DEVICE](made + 2 * m, m)
    t.stay = LentAnswers(mo_lent(q))
    t.pairs(win, wx)
    if dx.address != 0:
        t.pairs(wished, dx)
    else:
        t.run.run[WC_ONES](m, 2 * m, StepArgs(wished))
    if m > 0:
        window_looked(t, win, m, looks)
        window_looked(t, wished, m, looks + looks_size)
        if t.run.take(looks + WF_FINITE, 1)[0] == 0:
            raise Error("ValueError: Parameter win must have finite entries!")
        if t.run.take(looks + looks_size + WF_FINITE, 1)[0] == 0:
            raise Error("ValueError: Parameter desired_dual must have finite entries!")
    if hop < 1 or hop > m:
        raise Error("ValueError: Parameter hop=" + String(hop) + " is not an integer between 1 and len(win)=" + String(m) + "!")
    t.run.run[WC_POWER](hop, 8 * (m + hop), StepArgs(win, m, hop, 0, powers))
    t.run.run[WC_COMBS](1, 4 * hop, StepArgs(powers, hop, enough, 0, d0=dw(_RESOLUTION)))
    if t.run.take(enough, 1)[0] == 0:
        raise Error("ValueError: Short-time Fourier Transform not invertible!")
    # the wished window's part that is a dual window's is the dual times each comb's sum of conj(win) wished
    t.run.run[WC_CROSS](hop, 8 * (m + hop), StepArgs(win, m, hop, wished, powers, cross))
    if mo_word(q, 1) != 0:
        t.run.run[WC_ABOVE](runs, 24 * m, StepArgs(win, m, hop, wished, powers, cross, above))
        t.run.run[WC_BELOW](runs, 16 * m, StepArgs(win, m, hop, wished, powers, cross, below))
        t.run.run[WC_FACTOR](1, 4 * runs, StepArgs(above, runs, below, factor, enough, d0=dw(_RESOLUTION)))
        if t.run.take(enough, 1)[0] == 0:
            raise Error("ValueError: Unable to calculate scaled closest dual window due to numerically unstable scaling factor! "
                        + "Try setting parameter `scaled` to False.")
    else:
        t.run.run[WC_ONES](1, 1, StepArgs(factor))
    t.run.run[WC_CLOSEST](m, 24 * m, StepArgs(win, m, hop, wished, powers, cross, made, factor))
    var pair = complex_given(wx) or complex_given(dx)
    var names: List[String] = [String("dual_win"), String("alpha")]
    var kinds = List[Int](length=2, fill=FN_C128 if pair else FN_F64)
    var fields = FnResult(names^, kinds^)
    t.answer(fields, 0, made, [m], FORM_PAIRS if pair else FORM_REALS)
    t.answer(fields, 1, factor, List[Int](), FORM_PAIRS if pair else FORM_REALS)
    t.give(fields)
    return fields^
