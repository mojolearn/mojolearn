# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SciPy's ShortTimeFFT, ITS ADMISSION AND ITS NUMBERS (lane w813, 2026-12-24; scipy.signal 1.18.1, _short_time_fft.py):
operations 27 .. 42 of the table "mojolearn.signal.extra.v1" (signal/extra_fn_entry.mojo), over signal/more_request.mojo's
request. The transforms are signal/short_fft_run.mojo's, on the call's column; what is here is an object's settings and
the places of its slices, float64 on the host; the dual windows are signal/dual_window.mojo's, on the column.

WHAT AN OBJECT HOLDS (`_plan_fields`): win and dual_win as they are used (scaled), `settings`, and the properties.
  settings  hop, fs, mfft, the mode (0 twosided, 1 centered, 2 onesided, 3 onesided2X), the scaling (0 None, 1 magnitude,
            2 psd, 3 unitary), whether there is a phase shift, and it
REQUEST (arrays, then `mo_word`s)
  27 short_time_fft       0 win, 1 dual_win; words 0 hop, 1 mode, 2 mfft, 3 given, 4 scale_to, 5 phase_shift, 6 given; float 0 fs
  28 stft_from_dual, 30 stft_from_win_equals_dual   0 the window; the same words
  29 stft_from_window     the window parameter; the same words, 7 nperseg, 8 noverlap, 9 symmetric_win
  31 stft_scaled          0 win, 1 dual_win, 2 settings; word 4
  32 short_time_stft, 33 short_time_spectrogram   0 x, 1 win, 2 settings, 3 y; words 0 detr, 1 p0, 2 given, 3 p1, 4 given,
                          5 k_offset, 6 padding, 7 axis
  34 short_time_istft     0 S, 1 win, 2 settings, 3 dual_win; words 0 k0, 1 k1, 2 given, 3 f_axis, 4 t_axis
  35 stft_p_max, 36 stft_k_max, 37 stft_p_num, 38 stft_upper_border_begin   1 win, 2 settings; word 0 n
  39 stft_p_range, 40 stft_t   likewise; words 1 .. 5 as 32's
  41 stft_nearest_k_p     2 settings; words 0 k, 1 left
  42 stft_extent          1 win, 2 settings; words 0 n, 1 axes_seq (0 'tf', 1 'ft'), 2 center_bins

CARE: once per call. No state."""
from core.device_lent import LentAnswers, on_device_array  # lane w890: an array lent on the device
from core.fn_entry_kit import (
    FN_C128, FN_C64, FN_F32, FN_F64, FN_I64, FnArray, FnF32, FnF64Ptr, FnIntPtr, FnResult, fn_as_f32, fn_shape_text,
)
from signal.dual_window import canonical_dual, unit_combs
from signal.more_request import mo_array, mo_axis, mo_complex, mo_is_complex, mo_numbers, mo_one, mo_window, mo_window_form, mo_word
from signal.result_put import put_complex, put_f64, put_i64, put_int, put_number, put_vector
from signal.short_fft_run import (
    SHORT_CENTERED, SHORT_ONESIDED, SHORT_ONESIDED_2X, SHORT_TWOSIDED, SHORT_WORDS, SHORT_ZEROS, SU_OUT, SU_OUT_CROSS,
    SU_OUT_POWER, ShortRun, short_signal, short_spectra,
)
from signal.sig_math import C64, c64_abs2, m64, sqrt64

comptime SF_FIRST = 27
comptime SF_FROM_DUAL = 28
comptime SF_FROM_WINDOW = 29
comptime SF_FROM_EQUAL = 30
comptime SF_SCALED = 31
comptime SF_STFT = 32
comptime SF_SPECTROGRAM = 33
comptime SF_ISTFT = 34
comptime SF_P_MAX = 35
comptime SF_K_MAX = 36
comptime SF_P_NUM = 37
comptime SF_UPPER = 38
comptime SF_P_RANGE = 39
comptime SF_T = 40
comptime SF_NEAREST = 41
comptime SF_EXTENT = 42
comptime SF_LAST = 42

comptime _SETTINGS = 7
comptime _SCALE_NONE = 0
comptime _SCALE_MAGNITUDE = 1
comptime _SCALE_PSD = 2
comptime _SCALE_UNITARY = 3
comptime _RESOLUTION = 1e-15  # numpy.finfo(float64).resolution


def _mode_name(mode: Int) -> String:
    var names: List[String] = ["twosided", "centered", "onesided", "onesided2X"]
    return names[mode].copy()


@fieldwise_init
struct ShortPlan(Movable):
    """A window with its step, its transform's length and mode: ShortTimeFFT's state."""

    var win: List[C64]
    var complex_win: Bool
    var hop: Int
    var fs: Float64
    var mfft: Int
    var mode: Int
    var scaling: Int
    var has_phase: Bool
    var phase: Int

    def mid(self) -> Int:
        return len(self.win) // 2

    def half(self) -> Int:
        """The fewest samples of a signal: ceil(m_num / 2)."""
        return len(self.win) - self.mid()

    def one_sided(self) -> Bool:
        return self.mode >= SHORT_ONESIDED

    def bins(self) -> Int:
        return self.mfft // 2 + 1 if self.one_sided() else self.mfft

    def roll(self) -> Int:
        """How far a slice's samples are rolled before the transform: Python's modulo, never negative."""
        return (self.phase + self.mid()) % len(self.win) if self.has_phase else 0

    def pair_factor(self) -> Float32:
        """What 'onesided2X' multiplies a paired bin by."""
        return Float32(sqrt64(2.0)) if self.scaling == _SCALE_PSD else Float32(2)

    def _nothing(self, first: Int, last: Int) -> Bool:
        """Whether the window is zero over its samples [first, last)."""
        for i in range(max(first, 0), min(last, len(self.win))):  # small-loop(a window's samples)
            if self.win[i].re != 0.0 or self.win[i].im != 0.0:
                return False
        return True

    def before(self) -> Tuple[Int, Int]:
        """(k_min, p_min): the first slice that the signal's start touches."""
        var m = len(self.win)
        var k = -self.mid()
        var p = 0
        while True:  # small-loop(the slices over the start: at most m / hop)
            var after = k - self.hop
            if after + m <= 0 or self._nothing(m + after, m):
                return (k, -p)
            k = after
            p += 1

    def past(self, n: Int) raises -> Tuple[Int, Int]:
        """(k_max, p_max) of a signal of n samples."""
        self._long_enough(n)
        return self._behind(n)

    def _behind(self, n: Int) -> Tuple[Int, Int]:
        """The end of the slices that touch a sample before n, and the index after the last of them."""
        var q = n // self.hop
        var k = q * self.hop - self.mid()
        while True:  # small-loop(the slices over the end: at most m / hop)
            var after = k + self.hop
            if after >= n or self._nothing(0, n - after):
                return (k + len(self.win), q + 1)
            k = after
            q += 1

    def lower_end(self) -> Tuple[Int, Int]:
        var m = len(self.win)
        var first = 0
        while first < m and self._nothing(first, first + 1):  # small-loop(a window's leading zeros)
            first += 1
        var k = first - self.mid()
        var q = 0
        while first < m and k <= self.hop:  # small-loop(the slices over the start)
            if k + self.hop >= 0:
                return (k + m, q + 1)
            k += self.hop
            q += 1
        return (0, 0)

    def upper_begin(self, n: Int) raises -> Tuple[Int, Int]:
        self._long_enough(n)
        var m = len(self.win)
        var q = n // self.hop + 1
        var least = max((n - m) // self.hop - 1, -1)
        while q > least:  # small-loop(the slices over the end)
            var k = q * self.hop + self.half()
            if k <= n or self._nothing(m + n - k, m):
                break
            q -= 1
        return ((q + 1) * self.hop - self.mid(), q + 1)

    def _long_enough(self, n: Int) raises:
        if n < self.half():
            raise Error("ValueError: Parameter n must be >= ceil(m_num/2) = " + String(self.half()) + "!")

    def slices(self, n: Int, q: FnIntPtr) raises -> Tuple[Int, Int]:
        """`p_range(n, p0, p1)`: words 1 .. 4."""
        var least = self.before()[1]
        var most = self.past(n)[1]
        var p0 = mo_word(q, 1) if mo_word(q, 2) != 0 else least
        var p1 = mo_word(q, 3) if mo_word(q, 4) != 0 else most
        if not (least <= p0 and p0 < p1 and p1 <= most):
            raise Error("ValueError: Invalid Parameter p0=" + (String(p0) if mo_word(q, 2) != 0 else String("None"))
                        + ", p1=" + (String(p1) if mo_word(q, 4) != 0 else String("None")) + ", i.e., self.p_min="
                        + String(least) + " <= p0 < p1 <= p_max=" + String(most) + " does not hold for signal length n="
                        + String(n) + "!")
        return (p0, p1)

    def factor(self, scaling: Int) -> Float64:
        """fac_magnitude or fac_psd."""
        if scaling == self.scaling:
            return 1.0
        var re = Float64(0)
        var im = Float64(0)
        var power = Float64(0)
        for i in range(len(self.win)):  # small-loop(a window's samples)
            re += self.win[i].re
            im += self.win[i].im
            power += c64_abs2(self.win[i])
        if scaling == _SCALE_PSD:
            return 1.0 / sqrt64(m64(power, self.fs))
        return 1.0 / sqrt64(m64(re, re) + m64(im, im))


# ---------------------------------------------------------------- the request


def _window_of(x: FnArray, what: String) raises -> List[C64]:
    if x.rank() != 1 or x.count() < 1:
        raise Error("ValueError: Parameter " + what + " must be 1d, but " + what + ".shape=" + fn_shape_text(x.dims) + "!")
    var values = mo_complex(x, what)
    for i in range(len(values)):  # admission: a window's samples
        if values[i].re - values[i].re != 0.0 or values[i].im - values[i].im != 0.0:
            raise Error("ValueError: Parameter " + what + " must have finite entries!")
    return values^


def _scaled(values: List[C64], by: Float64) -> List[C64]:
    var made = List[C64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a window's samples)
        made.append(C64(m64(values[i].re, by), m64(values[i].im, by)))
    return made^


def _checked(plan: ShortPlan) raises:
    """The constructor's refusals, in its order."""
    var m = len(plan.win)
    if plan.hop < 1:
        raise Error("ValueError: Parameter hop=" + String(plan.hop) + " is not an integer >= 1!")
    if not (plan.fs > 0.0):
        raise Error("ValueError: Sampling frequency fs=" + String(plan.fs) + " must be positive!")
    if plan.mfft < m:
        raise Error("ValueError: Attribute mfft=" + String(plan.mfft) + " needs to be at least the window length m_num="
                    + String(m) + "!")
    if plan.one_sided() and plan.complex_win:
        raise Error("ValueError: One-sided spectra, i.e., fft_mode='" + _mode_name(plan.mode)
                    + "', are not allowed for complex-valued windows!")
    if plan.mode == SHORT_ONESIDED_2X and plan.scaling == _SCALE_NONE:
        raise Error("ValueError: For scaling is None, fft_mode='onesided2X' is invalid!Do scale_to('psd') or "
                    + "scale_to('magnitude')!")
    if plan.has_phase and not (-plan.mfft < plan.phase and plan.phase < plan.mfft):
        raise Error("ValueError: -mfft < phase_shift < mfft does not hold for mfft=" + String(plan.mfft) + ", phase_shift="
                    + String(plan.phase) + "!")


def _asked(var win: List[C64], complex_win: Bool, hop: Int, q: FnIntPtr, f: FnF64Ptr) -> ShortPlan:
    """The constructor's words with this window; not scaled yet."""
    var m = len(win)
    return ShortPlan(win^, complex_win, hop, f[unsafe_offset=0], mo_word(q, 2) if mo_word(q, 3) != 0 else m, mo_word(q, 1), _SCALE_NONE,
                     mo_word(q, 6) != 0, mo_word(q, 5))


def _held(a: FnIntPtr, q: FnIntPtr, with_window: Bool) raises -> ShortPlan:
    """The state from an object's arrays: 1 win, 2 settings."""
    var s = mo_numbers(mo_array(a, q, 2), String("settings"))
    if len(s) != _SETTINGS or not (s[3] >= 0.0 and s[3] <= 3.0 and s[4] >= 0.0 and s[4] <= 3.0):
        raise Error("ValueError: mojolearn.signal.ShortTimeFFT: settings must be the numbers short_time_fft answered")
    var win = List[C64](length=1, fill=C64(1.0, 0.0))
    var complex_win = False
    if with_window:
        var wx = mo_array(a, q, 1)
        win = _window_of(wx, String("win"))
        complex_win = mo_is_complex(wx)
    var plan = ShortPlan(win^, complex_win, Int(s[0]), s[1], Int(s[2]), Int(s[3]), Int(s[4]), s[5] != 0.0, Int(s[6]))
    _checked(plan)
    return plan^


# ---------------------------------------------------------------- the constructors


def _scale_to(mut plan: ShortPlan, mut dual: List[C64], scaling: Int):
    if scaling == _SCALE_NONE or scaling == plan.scaling:
        return
    var by = plan.factor(scaling)
    plan.win = _scaled(plan.win, by)
    dual = _scaled(dual, 1.0 / by)
    plan.scaling = scaling


def _put_window(mut r: FnResult, which: Int, values: List[C64], is_complex: Bool) raises:
    if is_complex:
        r.dtypes[which] = FN_C128
        put_complex(r, which, values, [len(values)])
        return
    var re = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a window's samples)
        re.append(values[i].re)
    put_vector(r, which, re)


def _plan_fields[DEVICE: Bool](plan: ShortPlan, var dual: List[C64], complex_dual: Bool) raises -> FnResult:
    """An object's fields; an empty `dual` is the canonical one, and stays empty where the transform has no inverse."""
    var is_complex = complex_dual
    if len(dual) == 0:
        is_complex = plan.complex_win
        try:
            dual = canonical_dual[DEVICE](plan.win, plan.hop)
        except:
            pass  # (not invertible: `invertible` says so, and istft refuses in SciPy's words)
    var names: List[String] = ["win", "dual_win", "settings", "hop", "fs", "mfft", "T", "delta_t", "delta_f", "f", "f_pts",
                               "m_num", "m_num_mid", "k_min", "p_min", "lower_border_end", "fac_magnitude", "fac_psd",
                               "onesided_fft", "invertible"]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64, FN_I64, FN_F64, FN_I64, FN_F64, FN_F64, FN_F64, FN_F64, FN_I64, FN_I64,
                             FN_I64, FN_I64, FN_I64, FN_I64, FN_F64, FN_F64, FN_I64, FN_I64]
    var r = FnResult(names^, dtypes^)
    _put_window(r, 0, plan.win, plan.complex_win)
    _put_window(r, 1, dual, is_complex)
    put_vector(r, 2, [Float64(plan.hop), plan.fs, Float64(plan.mfft), Float64(plan.mode), Float64(plan.scaling),
                      Float64(1) if plan.has_phase else Float64(0), Float64(plan.phase) if plan.has_phase else Float64(0)])
    var period = 1.0 / plan.fs
    var step = 1.0 / m64(Float64(plan.mfft), period)
    put_int(r, 3, plan.hop)
    put_number(r, 4, plan.fs)
    put_int(r, 5, plan.mfft)
    put_number(r, 6, period)
    put_number(r, 7, m64(Float64(plan.hop), period))
    put_number(r, 8, step)
    var bins = plan.bins()
    var frequencies = List[Float64](capacity=bins)
    for k in range(bins):  # small-loop(a transform's frequencies)
        var at = k
        if plan.mode == SHORT_CENTERED:
            at = k - plan.mfft // 2
        elif plan.mode == SHORT_TWOSIDED and k > (plan.mfft - 1) // 2:
            at = k - plan.mfft
        frequencies.append(m64(Float64(at), step))
    put_vector(r, 9, frequencies)
    put_int(r, 10, bins)
    put_int(r, 11, len(plan.win))
    put_int(r, 12, plan.mid())
    var first = plan.before()
    put_int(r, 13, first[0])
    put_int(r, 14, first[1])
    var lower = plan.lower_end()
    put_i64(r, 15, [lower[0], lower[1]], [2])
    put_number(r, 16, plan.factor(_SCALE_MAGNITUDE))
    put_number(r, 17, plan.factor(_SCALE_PSD))
    put_int(r, 18, 1 if plan.one_sided() else 0)
    put_int(r, 19, 1 if len(dual) > 0 else 0)
    return r^


def _equal_windows[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """from_win_equals_dual: the wished window over the norm of its samples a whole number of steps apart."""
    var wx = mo_array(a, q, 0)
    var win = _window_of(wx, String("desired_win"))
    var m = len(win)
    var hop = mo_word(q, 0)
    if hop < 1 or hop > m:
        raise Error("ValueError: Parameter hop=" + String(hop) + " is not an integer between 1 and len(desired_win)="
                    + String(m) + "!")
    win = unit_combs[DEVICE](win, hop)
    var scaling = mo_word(q, 4)
    var plan = _asked(win.copy(), mo_is_complex(wx), hop, q, f)
    var dual = win^
    if scaling == _SCALE_UNITARY:
        _checked(plan)  # (before the scaling has its name, as SciPy: 'onesided2X' doubles bins, which is not unitary)
        var root = sqrt64(Float64(plan.mfft))
        plan.win = _scaled(dual, 1.0 / root)
        dual = _scaled(dual, root)
        plan.scaling = _SCALE_UNITARY
    else:
        _scale_to(plan, dual, scaling)
        _checked(plan)
    return _plan_fields[DEVICE](plan, dual^, plan.complex_win)


def _made[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """27 .. 29: a window, its dual where one is given."""
    var hop = mo_word(q, 0)
    var win: List[C64]
    var dual = List[C64]()
    var complex_win = False
    var complex_dual = False
    if operation == SF_FROM_WINDOW:
        var length = mo_word(q, 7)
        if length < 1:
            raise Error("ValueError: mojolearn.signal.ShortTimeFFT.from_window: nperseg must be positive, got " + String(length))
        if mo_window_form(q) == 0:
            raise Error("ValueError: The window None is no name, number or tuple of them")
        var values = mo_window[DEVICE](a, q, f, length, mo_word(q, 9) != 0, String("ShortTimeFFT"))
        win = List[C64](capacity=len(values))
        for i in range(len(values)):  # small-loop(a window's samples)
            win.append(C64(values[i], 0.0))
        hop = length - mo_word(q, 8)
    else:
        var wx = mo_array(a, q, 0)
        complex_win = mo_is_complex(wx)
        win = _window_of(wx, String("win") if operation == SF_FIRST else String("dual_win"))
        if hop < 1:
            raise Error("ValueError: Parameter hop=" + String(hop) + " is not an integer >= 1!")
        if operation == SF_FROM_DUAL:
            complex_dual = complex_win
            var other = canonical_dual[DEVICE](win, hop)
            swap(win, other)
            dual = other^
        else:
            var dx = mo_array(a, q, 1)
            if dx.address != 0:
                if dx.rank() != 1 or dx.count() != len(win):
                    raise Error("ValueError: dual_win.shape=" + fn_shape_text(dx.dims) + " must equal win.shape="
                                + fn_shape_text(wx.dims) + "!")
                dual = _window_of(dx, String("dual_win"))
                complex_dual = mo_is_complex(dx)
    var plan = _asked(win^, complex_win, hop, q, f)
    _scale_to(plan, dual, mo_word(q, 4))
    _checked(plan)
    return _plan_fields[DEVICE](plan, dual^, complex_dual)


# ---------------------------------------------------------------- the transforms


def _window_words(values: List[C64]) -> List[Float32]:
    var words = List[Float32](capacity=2 * len(values))
    for i in range(len(values)):  # small-loop(a window's samples)
        words.append(Float32(values[i].re))
        words.append(Float32(values[i].im))
    return words^


def _product(dims: List[Int], first: Int, last: Int) -> Int:
    var n = 1
    for i in range(first, last):  # small-loop(an array's axes)
        n *= dims[i]
    return n


def _slice_words(plan: ShortPlan, x: FnArray, axis: Int, q: FnIntPtr) raises -> List[Int64]:
    """A forward transform's table (signal/short_fft_run.mojo) for the signal x."""
    var n = x.dims[axis]
    if plan.one_sided() and mo_is_complex(x):
        raise Error("ValueError: Complex-valued `x` not allowed for self.fft_mode='" + _mode_name(plan.mode)
                    + "''! Set property `fft_mode` to 'twosided' or 'centered'.")
    if n < plan.half():
        raise Error("ValueError: " + ("len(x)=" + String(n) if x.rank() == 1 else "of axis=" + String(mo_word(q, 7)) + " of "
                                      + fn_shape_text(x.dims)) + " must be >= ceil(m_num/2) = " + String(plan.half()) + "!")
    var p = plan.slices(n, q)
    var start = p[0] * plan.hop - plan.mid() + mo_word(q, 5)
    var low = max(start, 0)
    var high = min(start + (p[1] - p[0]) * plan.hop + len(plan.win), n)
    var padding = mo_word(q, 6)
    if high <= low and padding != SHORT_ZEROS:
        raise Error("ValueError: mojolearn.signal.ShortTimeFFT: with k_offset=" + String(mo_word(q, 5))
                    + " no slice touches the signal, so there is nothing to pad with")
    var words = List[Int64](length=SHORT_WORDS, fill=Int64(0))
    var given: List[Int] = [n, _product(x.dims, axis + 1, x.rank()), len(plan.win), plan.mfft, plan.hop, start, p[1] - p[0],
                            plan.roll(), low, high, padding, mo_word(q, 0), 2 if mo_is_complex(x) else 1, plan.bins(),
                            plan.mode, plan.mid()]
    for i in range(len(given)):  # small-loop(a transform's numbers)
        words[i] = Int64(given[i])
    return words^


def _samples(x: FnArray) raises -> FnF32:
    """The numbers as float32 words, a complex one two: the caller's own, or float64 ones cast once."""
    if x.dtype == FN_C64:
        return FnF32(x.address, List[Float32]())
    if x.dtype == FN_C128:
        return fn_as_f32(FnArray(x.address, FN_F64, List[Int](length=1, fill=2 * x.count())))
    return fn_as_f32(x)


def _forward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, power: Bool) raises -> FnResult:
    """stft, stft_detrend and spectrogram."""
    var plan = _held(a, q, True)
    var x = mo_array(a, q, 0)
    var x_there = on_device_array(x)
    if x.rank() < 1:
        raise Error("ValueError: mojolearn.signal.ShortTimeFFT: x must have at least one axis")
    var axis = mo_axis(mo_word(q, 7), x.rank())
    var y = mo_array(a, q, 3)
    var y_there = on_device_array(y)
    var cross = power and y.address != 0
    if cross and (y.rank() != x.rank() or fn_shape_text(y.dims) != fn_shape_text(x.dims)):
        raise Error("ValueError: mojolearn.signal.ShortTimeFFT.spectrogram: y must have x's shape " + fn_shape_text(x.dims)
                    + ", got " + fn_shape_text(y.dims))
    var words = _slice_words(plan, x, axis, q)
    var slices = Int(words[6])
    var shape = x.dims.copy()
    shape[axis] = plan.bins()
    shape.append(slices)
    var r = mo_one(String("S"), FN_F32 if power and not cross else FN_C64)
    # a float64 input's answer is widened on the host after the run, so it is not left on the device
    var wide = x.dtype == FN_F64 or x.dtype == FN_C128 or (cross and (y.dtype == FN_F64 or y.dtype == FN_C128))
    var stay = LentAnswers((x_there or y_there) and not wide)
    var dst = stay.alloc(r, 0, shape)
    var total = _product(shape, 0, len(shape))
    if total == 0:
        return r^
    var lines = _product(x.dims, 0, axis) * _product(x.dims, axis + 1, x.rank())
    var out_words = total if power and not cross else 2 * total
    var run = ShortRun[DEVICE](stay.there)
    var g = run.table(words.copy())
    var win = run.numbers(_window_words(plan.win))
    var xs = _samples(x)
    var ys = _samples(y) if cross else FnF32(0, List[Float32]())
    var spec = short_spectra(run, words, xs.address, lines, win, plan.complex_win, g, x_there)
    var other = spec
    if cross:
        var more = _slice_words(plan, y, axis, q)
        var gy = run.table(more.copy())
        other = short_spectra(run, more, ys.address, lines, win, plan.complex_win, gy, y_there)
    var y_out = run.answer(dst, out_words)
    if cross:
        run.each[SU_OUT_CROSS](total, 8 * total, g, spec, other, other, y_out, plan.pair_factor())
    elif power:
        run.each[SU_OUT_POWER](total, 4 * total, g, spec, other, other, y_out, plan.pair_factor())
    else:
        run.each[SU_OUT](total, 4 * total, g, spec, other, other, y_out, plan.pair_factor())
    run.take(dst, out_words)
    _ = run^  # (its buffers are read by the launches: named past the wait)
    _ = len(xs.held) + len(ys.held)  # (read by the run)
    stay.give(r)
    if wide:
        r.widen(0)
    return r^


def _inverse[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """istft."""
    var plan = _held(a, q, True)
    var s = mo_array(a, q, 0)
    var there = on_device_array(s)
    var rank = s.rank()
    if rank < 2:
        raise Error("ValueError: mojolearn.signal.ShortTimeFFT.istft: S must have a frequency and a time axis, got shape "
                    + fn_shape_text(s.dims))
    var f_axis = mo_axis(mo_word(q, 3), rank)
    var t_axis = mo_axis(mo_word(q, 4), rank)
    if f_axis == t_axis:
        raise Error("ValueError: f_axis=" + String(mo_word(q, 3)) + " may not be equal to t_axis=" + String(mo_word(q, 4)) + "!")
    if s.dims[f_axis] != plan.bins():
        raise Error("ValueError: S.shape[f_axis]=" + String(s.dims[f_axis]) + " must be equal to self.f_pts="
                    + String(plan.bins()) + " (S.shape=" + fn_shape_text(s.dims) + ")!")
    var n_min = plan.half()
    var least = plan.before()
    var needed = plan.past(n_min)[1] - least[1]
    var slices = s.dims[t_axis]
    if slices < needed:
        raise Error("ValueError: S.shape[t_axis]=" + String(slices) + " needs to have at least " + String(needed)
                    + " slices (S.shape=" + fn_shape_text(s.dims) + ")!")
    var q_max = slices + least[1]
    var k_max = (q_max - 1) * plan.hop + n_min
    var k0 = mo_word(q, 0)
    var k1 = mo_word(q, 1) if mo_word(q, 2) != 0 else k_max
    if not (least[0] <= k0 and k0 < k1 and k1 <= k_max):
        raise Error("ValueError: (self.k_min=" + String(least[0]) + ") <= (k0=" + String(k0) + ") < (k1=" + String(k1)
                    + ") <= (k_max=" + String(k_max) + ") is false!")
    if k1 - k0 < n_min:
        raise Error("ValueError: (k1=" + String(k1) + ") - (k0=" + String(k0) + ") = " + String(k1 - k0)
                    + " has to be at least the half the window length " + String(n_min) + "!")
    var dx = mo_array(a, q, 3)
    var dual: List[C64]
    if dx.address == 0 or dx.count() == 0:
        dual = canonical_dual[DEVICE](plan.win, plan.hop)  # (not invertible: refused here, in SciPy's words)
    else:
        dual = _window_of(dx, String("dual_win"))
        if len(dual) != len(plan.win):
            raise Error("ValueError: dual_win.shape=" + fn_shape_text(dx.dims) + " must equal win.shape=("
                        + String(len(plan.win)) + ",)!")
        if plan.one_sided() and mo_is_complex(dx):
            raise Error("ValueError: mojolearn.signal.ShortTimeFFT.istft: the inverse of a one-sided spectrum is real, "
                        + "and dual_win is complex")
    # every slice over the sample k0 and those behind it. SciPy's istft starts at the slice k0 // hop for a negative k0, which
    # leaves out slices that touch the samples (its sample 0 then depends on k0), and where that slice lies before p_min its
    # index into S is negative, so that NumPy counts from the end and S's last slices are added: a defect, not followed
    var q0 = max(k0, 0) // plan.hop + least[1]
    var q1 = min(plan._behind(k1)[1], q_max)  # (a k1 below half the window is no short signal where k0 is negative)
    var low = min(f_axis, t_axis)
    var high = max(f_axis, t_axis)
    var lead = List[Int]()
    for i in range(rank):  # small-loop(an array's axes)
        if i != f_axis and i != t_axis:
            lead.append(s.dims[i])
    var place = f_axis if f_axis < rank - 1 else t_axis
    var shape = List[Int]()
    for i in range(place):  # small-loop(likewise)
        shape.append(lead[i])
    shape.append(k1 - k0)
    for i in range(place, len(lead)):  # small-loop(likewise)
        shape.append(lead[i])
    var r = mo_one(String("x"), FN_F32 if plan.one_sided() else FN_C64)
    var stay = LentAnswers(there)
    var y = stay.alloc(r, 0, shape)
    var lines = _product(lead, 0, len(lead))
    if lines == 0:
        return r^
    var given: List[Int] = [0, _product(s.dims, high + 1, rank), len(plan.win), plan.mfft, plan.hop, 0, q1 - q0, plan.roll(), 0,
                            0, 0, 0, 2, plan.bins(), plan.mode, plan.mid(), _product(s.dims, low + 1, high),
                            1 if f_axis < t_axis else 0, slices, q0 - least[1], q0, q1, k0, k1 - k0,
                            _product(lead, place, len(lead))]
    var words = List[Int64](capacity=SHORT_WORDS)
    for i in range(len(given)):  # small-loop(a transform's numbers)
        words.append(Int64(given[i]))
    var bins = _samples(s)
    short_signal[DEVICE](words, bins.address, lines, _window_words(dual), Float32(1.0 / Float64(plan.pair_factor())), y,
                         there, there)
    _ = len(bins.held)  # (read by the run)
    stay.give(r)
    if s.dtype == FN_C128:
        r.widen(0)
    return r^


# ---------------------------------------------------------------- the slices' places


def _places(operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """35 .. 42: whole numbers and times."""
    var n = mo_word(q, 0)
    if operation == SF_NEAREST:
        var held = _held(a, q, False)
        var made = mo_one(String("k_p"), FN_I64)
        var below = n // held.hop * held.hop
        put_int(made, 0, below if below == n or mo_word(q, 1) != 0 else below + held.hop)
        return made^
    var plan = _held(a, q, True)
    if operation == SF_T:
        if n < 1:
            raise Error("ValueError: Parameter n=" + String(n) + " is not a positive integer!")
        var p = plan.slices(n, q)
        var period = 1.0 / plan.fs
        var step = m64(Float64(plan.hop), period)
        var times = List[Float64](capacity=p[1] - p[0])
        for i in range(p[0], p[1]):  # small-loop(a transform's slices)
            times.append(m64(Float64(i), step) + m64(Float64(mo_word(q, 5)), period))
        var made = mo_one(String("t"), FN_F64)
        put_vector(made, 0, times)
        return made^
    if operation == SF_P_RANGE:
        var p = plan.slices(n, q)
        var made = mo_one(String("p"), FN_I64)
        put_i64(made, 0, [p[0], p[1]], [2])
        return made^
    if operation == SF_UPPER:
        var end = plan.upper_begin(n)
        var made = mo_one(String("upper"), FN_I64)
        put_i64(made, 0, [end[0], end[1]], [2])
        return made^
    var least = plan.before()[1]
    var most = plan.past(n)
    if operation == SF_EXTENT:
        if plan.mode == SHORT_TWOSIDED:
            raise Error("ValueError: Attribute fft_mode=twosided must be in ['centered', 'onesided', 'onesided2X']")
        var b0 = 0
        var b1 = plan.bins()
        if plan.mode == SHORT_CENTERED:
            b0 = -(plan.mfft // 2)
            b1 = (plan.mfft + 1) // 2
        var back = 0.5 if mo_word(q, 2) != 0 else 0.0
        var period = 1.0 / plan.fs
        var dt = m64(Float64(plan.hop), period)
        var df = 1.0 / m64(Float64(plan.mfft), period)
        var t0 = m64(dt, Float64(least) - back)
        var t1 = m64(dt, Float64(most[1]) - back)
        var f0 = m64(df, Float64(b0) - back)
        var f1 = m64(df, Float64(b1) - back)
        var made = mo_one(String("extent"), FN_F64)
        if mo_word(q, 1) != 0:
            swap(t0, f0)
            swap(t1, f1)
        put_vector(made, 0, [t0, t1, f0, f1])
        return made^
    var names: List[String] = ["p_max", "k_max", "p_num"]
    var values: List[Int] = [most[1], most[0], most[1] - least]
    var made = mo_one(names[operation - SF_P_MAX].copy(), FN_I64)
    put_int(made, 0, values[operation - SF_P_MAX])
    return made^


def short_time[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """Operations SF_FIRST .. SF_LAST (module note)."""
    if operation <= SF_FROM_WINDOW:
        return _made[DEVICE](operation, a, q, f)
    if operation == SF_FROM_EQUAL:
        return _equal_windows[DEVICE](a, q, f)
    if operation == SF_SCALED:
        var dx = mo_array(a, q, 1)
        var wx = mo_array(a, q, 0)
        var s = mo_numbers(mo_array(a, q, 2), String("settings"))
        if len(s) != _SETTINGS:
            raise Error("ValueError: mojolearn.signal.ShortTimeFFT: settings must be the numbers short_time_fft answered")
        var plan = ShortPlan(_window_of(wx, String("win")), mo_is_complex(wx), Int(s[0]), s[1], Int(s[2]), Int(s[3]), Int(s[4]),
                             s[5] != 0.0, Int(s[6]))
        var dual = _window_of(dx, String("dual_win")) if dx.address != 0 and dx.count() > 0 else List[C64]()
        _scale_to(plan, dual, mo_word(q, 4))
        _checked(plan)
        return _plan_fields[DEVICE](plan, dual^, mo_is_complex(dx))
    if operation == SF_ISTFT:
        return _inverse[DEVICE](a, q)
    if operation <= SF_SPECTROGRAM:
        return _forward[DEVICE](a, q, operation == SF_SPECTROGRAM)
    return _places(operation, a, q)
