# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal family's programs (lane nf-signal, 2026-12-01): the typed request the door (bindings/signal_door.mojo)
hands to RUN, as Int64 words at one address (so an explicit device="cpu" beside a GPU set, or the other numeric
mode, can run it in another image through that image's typed table `signal_native_api_v1`, signal/native_entry.mojo).
Host code only; both bindings compile it.

THE WORDS (SIG_WORDS of them; an address word is 0 when the operand is absent):
   0 op           SIG_OP_*
   1 x            the input, float32, C order, `outer` x n x `inner`
   2 y            the output, float32, `outer` x n_out x `inner`
   3 b            coefficients: b (nc words, a0 = 1) | sos (nc sections x 6) | h (nc taps)
   4 a            a (nc words, a0 = 1), the ba forms only
   5 zi           initial states (lfilter: `outer` x (nc - 1) x `inner`; sosfilt: nc x `outer` x 2 x `inner`)
   6 zf           final states, the same shape as zi
   7 outer, 8 inner, 9 n, 10 n_out, 11 nc
  12 p0           filtfilt: edge (the pad length); upfirdn: up
  13 p1           filtfilt: padtype (PAD_*); upfirdn: down
  14 p2           upfirdn: r (outputs skipped); filtfilt (lane w671): 1 for method='gust'
  15 p3           upfirdn: pre (leading zero taps)
  16 c            filtfilt: lfilter_zi (nc - 1 words) | sosfilt_zi (nc x 2 words), float32; 'gust': 0, with
                  w22 = the address of b then a as float64 (nc words each; RUN makes the tables P and W from
                  them on its column, signal/gust.mojo) and w21 = m (their rows: n when m == n, else 2 m), edge 0
  17 onesided     welch: 1 for the one-sided spectrum of a real signal, 0 for the two-sided one
  18 scale        welch: the float32 bits of the spectrum's scale (1 / (fs sum w^2) or 1 / (sum w)^2)
  19..23 w19..w23  operation words (below), Int64 or the bits of a float
SOS, SOSFILTFILT: w23 (lane w778) = keep every w23-th sample of the filtered line (decimate; 0 or 1: all of them), n_out
  their count.
WELCH (welch, periodogram) reuses: b = the window (p0 words), p0 = nperseg, p1 = step (nperseg - noverlap),
p2 = nfft, p3 = detrend (SIG_DETREND_*), nc = the number of segments, n_out = the frequencies kept; (lane w678)
w19 = the average (SIG_AVG_MEAN, SIG_AVG_MEDIAN), w20 = the float32 bits of the median's bias (SIG_AVG_MEDIAN only;
signal/sig_body.mojo "average='median'").
  THE WINDOW REQUEST (lane w778; WELCH, STFT, CSD): c = the address of the request (signal/window_units.mojo WindowAsk):
  RUN makes the window, its sums, the scale and the answer's f and t (lane w783) on its column; b and word 18 are not
  read. c = 0: b is the float32 window and word 18 the scale, as given.
  THE KEPT SPECTRA (lane w992; WELCH, STFT, CSD): zf = where the transforms of the windowed segments are written, before
  any scale: (re, im) float32 pairs, a row of n_out for each segment of each line (x's rows, then for CSD y's); 0: they
  are a workspace of RUN. Not with SIG_AVG_MEDIAN, which writes over them.
STFT (stft, spectrogram): as WELCH, plus w19 = mode (SIG_STFT_COMPLEX: scaled complex X; SIG_STFT_PSD: the
  spectrogram's |X|^2 scale, doubled one-sided), w20 = edge (boundary extension per side), w21 = its PAD_* type,
  w22 = n_tot (the extended and padded length the segments read; zeros past n + 2 edge). Output (lines, keep, nseg).
CSD: as WELCH (w19, w20 included) with a second input at w22; complex output. (lane w678) w21 = 1 for x and y of
  different shapes: a = the address of THE GEOMETRY TABLE (Int64 words, signal/sig_body.mojo "csd of x and y of
  different shapes"); outer / inner are then the output's (the broadcast), n the longer length; 0 one shape (a = 0).
ISTFT: x = Zxx pairs (lines x nfreq x nseg), n = nfreq, b = window x scale (p0 words), c = the overlap-add norm
  (n_out words), p0 = nperseg, p1 = step, p2 = nfft, nc = nseg, w20 = the crop at the start, n_out = the length;
  w21 (lane w671) = 1 for a two-sided input (input_onesided=False): the complex inverse and a complex64 output
  (lines x n_out pairs), 0 the one-sided irfft and a float32 output. w22 (lane w778) = the address of a window request:
  RUN makes the factors and the norm (b and c not read) and writes the NOLA flag; 0: b and c.
DWT: y = cA, zf = cD, b = dec_lo, a = dec_hi, nc = filter length, p0 = mode (SIG_EXT_*).
IDWT: x = cA (p1 = its length), zi = cD (n words), b = rec_lo, a = rec_hi, nc = filter length, n_out kept outputs,
  p0 = SIG_EXT_PERIODIZATION for that mode, else 0 (no other mode changes a reconstruction).
CWT: one scale: b = the integrated wavelet reversed (nc words), p0 = the crop, scale = -sqrt(scale) bits.
CUSUM: y = S+, zf = S-, scale = target bits, w19 = slack k bits.
PELT (host only): x = float64 samples (n x nc dims, C order), y = Int64 [count, breakpoints...] (n + 1 words),
  p0 = min_size, p1 = jump, w19 = penalty float64 bits.
BOCPD (host only): x = float64 samples (n), y = float64 R ((n + 1) x (n + 1)), zf = Int64 maxes (n + 1),
  w19..w23 = lam, alpha, beta, kappa, mu as float64 bits.
DESIGN (get_window, firwin, butter / cheby1 / cheby2, lfilter_zi, sosfilt_zi; lane gpu-owed-2): x = the float64
  input words (n of them: firwin's band edges, the critical frequencies, b then a, the sos table; 0 for a window),
  y = the float64 output words (n_out), zf = one Int64 status word (signal/design_words.mojo DS_*), nc = the kind
  (DS_*). DS_WINDOW and DS_FIRWIN: p0 = the window code, p1 = its parameter count, p2 = exponential's center given
  as None, w19 / w20 = the two parameters' float64 bits; DS_WINDOW p3 = sym; DS_FIRWIN p3 = scale, w21 = 1 for the
  periodic window of a '_periodic' name (lane w671; 0, every other program, the symmetric one); DS_FIRWIN with the code
  WIN_GIVEN (lane w783): the window's n_out points follow the n band edges at x. DS_IIR: p0 = the
  order, p1 = btype, p2 = ftype, p3 = analog, w19 / w20 = rp / rs bits, w21 = the output form (IIR_*).
  DS_LFILTER_ZI: p0 = len(b), p1 = len(a). DS_SOSFILT_ZI: p0 = the sections.
  (lane w530-t15) DS_ZPK2TF: x = z (p0 rows x p1 complex), p (p2 complex), k (p3 words); y = the flags, b, a
  (signal/design_words.mojo zpk2tf_unit). DS_ZPK2SOS: x = z (p0 complex), p (p1 complex), k; p2 = the pairing
  (ZP_*), p3 = analog; y = [n_sections, sos...]. DS_SOS2TF: x = sos (p0 sections); y = [len(b), len(a), b, a].
DETREND (lane w530-t15; signal/sig_body.mojo detrend_*): x, y float32, n_out = n, nc = the pieces P, p0 = the type
  (SIG_DETREND_CONSTANT / _LINEAR), p1 = T, the runs of a line; b = the pieces' centre and S (2 P float32 words);
  a = the Int32 tables starts (P + 1 words) then runs (P + 1 words).
CONV (convolve / correlate, method 'direct'): x = in1, w22 = in2 (float32), y = the output (n_out words), b = THE
  GEOMETRY (Int64 words, sig_body.mojo's convolve note), nc = the rank (0 .. 8), n = in1's words, p1 = in2's words,
  p0 = 1 for correlate (the kernel reversed). outer = inner = 1. p3 (lane w671) = the output's dtype
  (sig_body.mojo CONV_OUT_*): 0 float32 (x, w22 float32 words); 1 int64, 2 int32, 3 bool (x, w22 int64 words, the
  exact integer sum stored in that dtype: two integer or bool inputs, whatever the method). p2 (lane w705b, p3 not 0
  only) = 1: the same integers by the exact transform (signal/ntt_body.mojo), 0 the direct sum.
FFTCONV (method 'fft', float inputs only): as CONV (p0 1, correlate: in2 reversed on every axis, which in C order is
  its words reversed, before its transform); the FFT passes pad each axis to f.
INTEGRATE (scipy.integrate; signal/integ_body.mojo): x = y's float64 words, y = the output (float64), outer / inner /
  n the line geometry (n >= 0), nc = the kind (INTEG_*), p0 = 1 cumulative, p1 = 1 initial=0 (cumulative), p2 = 1 when
  x is given (w22 = its float64 words), b = THE X GEOMETRY (Int64 words), w19 = dx's float64 bits, w20 = the words a
  rule adds to the geometry (lane w751: romb, cumulative_simpson), n_out the output words.
ARRAYS ON THE DEVICE (lane w890, 2026-12-25; a GPU column only): the bits of word 0 above the operation say which of the
  program's addresses are device memory: SIG_ON_X (x), SIG_ON_STATE (zi: a filter's initial states, idwt's cD),
  SIG_ON_SECOND (w22: csd's y, the convolutions' in2), SIG_ON_TABLES (lane w1281: a filter's b, a and c, and 'gust''s w22,
  all of them: signal/device/coef_device.mojo makes them there) and SIG_ON_ANSWER (y and zf). An operand so marked is read where it
  lies, never written; an answer so marked is written by the program's last launch and published there. Every other
  address is host memory, as before.
A job may hold several programs back to back (wavedec, waverec, wavelet packets, cwt over scales): RUN executes them
in order (`sig_run_host_words` / `sig_run_device_words`), a driver loop over the transform's levels or scales.
"""
from std.memory import bitcast
from checks.numerics import identical_mul64
from signal.sig_body import SIG_DETREND_NONE, SIG_DETREND_LINEAR
from core.signal_lengths import PAD_NONE, PAD_CONSTANT
from signal.window_units import WindowPtr

comptime SIG_OP_FIR = 1
comptime SIG_OP_IIR = 2
comptime SIG_OP_SOS = 3
comptime SIG_OP_FILTFILT = 4
comptime SIG_OP_SOSFILTFILT = 5
comptime SIG_OP_UPFIRDN = 6
comptime SIG_OP_WELCH = 7
comptime SIG_OP_STFT = 8
comptime SIG_OP_CSD = 9
comptime SIG_OP_ISTFT = 10
comptime SIG_OP_DWT = 11
comptime SIG_OP_IDWT = 12
comptime SIG_OP_CWT = 13
comptime SIG_OP_CUSUM = 14
comptime SIG_OP_PELT = 15
comptime SIG_OP_BOCPD = 16
#: a filter design (lane gpu-owed-2, 2026-12-02): signal/design_words.mojo's units on the call's column
comptime SIG_OP_DESIGN = 17
#: lane w530-t15: scipy.signal.detrend, convolve / correlate ('direct', 'fft'), scipy.integrate (module note)
comptime SIG_OP_DETREND = 18
comptime SIG_OP_CONV = 19
comptime SIG_OP_FFTCONV = 20
comptime SIG_OP_INTEGRATE = 21

#: word 0's bits above the operation (module note, ARRAYS ON THE DEVICE)
comptime SIG_OP_BITS = 8
comptime SIG_ON_X = 1 << 8
comptime SIG_ON_STATE = 1 << 9
comptime SIG_ON_SECOND = 1 << 10
comptime SIG_ON_ANSWER = 1 << 11
comptime SIG_ON_TABLES = 1 << 12

#: SIG_OP_DESIGN's kinds (word 11, `nc`)
comptime DS_WINDOW = 1
comptime DS_FIRWIN = 2
comptime DS_IIR = 3
comptime DS_LFILTER_ZI = 4
comptime DS_SOSFILT_ZI = 5
#: lane w530-t15: the public conversions
comptime DS_ZPK2TF = 6
comptime DS_ZPK2SOS = 7
comptime DS_SOS2TF = 8

comptime SIG_STFT_COMPLEX = 0
comptime SIG_STFT_PSD = 1

#: lane w678: WELCH / CSD word 19, the average over the segments (scipy's `average`)
comptime SIG_AVG_MEAN = 0
comptime SIG_AVG_MEDIAN = 1

comptime SIG_WORDS = 24
#: The largest word count of any buffer RUN indexes (the kernels take 32-bit counts).
comptime SIG_MAX_WORDS = 2147483647


struct SigProgram(Movable):
    """The typed request RUN executes: no Python object."""

    var op: Int
    #: SIG_ON_*: which addresses are device memory (0: none)
    var places: Int
    var x: Int
    var y: Int
    var b: Int
    var a: Int
    var zi: Int
    var zf: Int
    var outer: Int
    var inner: Int
    var n: Int
    var n_out: Int
    var nc: Int
    var p0: Int
    var p1: Int
    var p2: Int
    var p3: Int
    var c: Int
    var onesided: Bool
    var scale: Float32
    var w19: Int
    var w20: Int
    var w21: Int
    var w22: Int
    var w23: Int
    #: the spectral forms' window request (word 16, istft's word 22); None: the program brings its window and scale
    var window: Optional[WindowPtr]

    def __init__(out self):
        self.window = None
        self.op = 0
        self.places = 0
        self.x = 0
        self.y = 0
        self.b = 0
        self.a = 0
        self.zi = 0
        self.zf = 0
        self.outer = 1
        self.inner = 1
        self.n = 0
        self.n_out = 0
        self.nc = 0
        self.p0 = 0
        self.p1 = 0
        self.p2 = 0
        self.p3 = 0
        self.c = 0
        self.onesided = True
        self.scale = Float32(1)
        self.w19 = 0
        self.w20 = 0
        self.w21 = 0
        self.w22 = 0
        self.w23 = 0

    @always_inline
    def there(self, place: Int) -> Bool:
        """Whether the address SIG_ON_* `place` names is device memory."""
        return (self.places & place) != 0

    def lines(self) -> Int:
        return self.outer * self.inner

    def every(self) -> Int:
        """The sos forms: which samples of the filtered line are answered, every `every()`-th (word 23; 1: all)."""
        if self.op == SIG_OP_SOS or self.op == SIG_OP_SOSFILTFILT:
            return max(self.w23, 1)
        return 1

    def states(self) -> Int:
        """State words per line (the ba forms: nc - 1; the sos forms: nc sections x 2)."""
        if self.op == SIG_OP_SOS or self.op == SIG_OP_SOSFILTFILT:
            return 2 * self.nc
        if self.op != SIG_OP_FIR and self.op != SIG_OP_IIR and self.op != SIG_OP_FILTFILT:
            return 0
        return self.nc - 1

    def coef_words(self) -> Int:
        """Words of the `b` table."""
        if self.op == SIG_OP_SOS or self.op == SIG_OP_SOSFILTFILT:
            return 6 * self.nc
        if self.op == SIG_OP_WELCH or self.op == SIG_OP_STFT or self.op == SIG_OP_CSD or self.op == SIG_OP_ISTFT:
            return self.p0
        return self.nc

    def ext_len(self) -> Int:
        """The work words per line of the filtfilt forms: the padded line, or (lane w671, filtfilt's Gustafsson form,
        p2 = 1) y_f / y_b, y_fb and the correction's 2 (nc - 1) words."""
        if self.op == SIG_OP_FILTFILT and self.p2 != 0:
            return 2 * self.n + 2 * (self.nc - 1)
        return self.n + 2 * self.p0


def _word(addr: Int, i: Int) -> Int:
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_load(i))


def sig_program_read(addr: Int, length: Int) raises -> SigProgram:
    """The program at `addr` (`length` Int64 words, the door's), checked for the shapes RUN relies on."""
    if addr == 0 or length != SIG_WORDS:
        raise Error("RuntimeError: x_signal: program length")
    var p = SigProgram()
    p.places = _word(addr, 0)
    p.op = p.places & ((1 << SIG_OP_BITS) - 1)
    p.x = _word(addr, 1)
    p.y = _word(addr, 2)
    p.b = _word(addr, 3)
    p.a = _word(addr, 4)
    p.zi = _word(addr, 5)
    p.zf = _word(addr, 6)
    p.outer = _word(addr, 7)
    p.inner = _word(addr, 8)
    p.n = _word(addr, 9)
    p.n_out = _word(addr, 10)
    p.nc = _word(addr, 11)
    p.p0 = _word(addr, 12)
    p.p1 = _word(addr, 13)
    p.p2 = _word(addr, 14)
    p.p3 = _word(addr, 15)
    p.c = _word(addr, 16)
    p.onesided = _word(addr, 17) != 0
    p.scale = bitcast[DType.float32](UInt32(_word(addr, 18)))
    p.w19 = _word(addr, 19)
    p.w20 = _word(addr, 20)
    p.w21 = _word(addr, 21)
    p.w22 = _word(addr, 22)
    p.w23 = _word(addr, 23)
    if p.op < SIG_OP_FIR or p.op > SIG_OP_INTEGRATE:
        raise Error("RuntimeError: x_signal: unknown program")
    if p.op == SIG_OP_DESIGN:
        if (p.y == 0 or p.zf == 0 or p.n_out < 1 or p.n < 0 or (p.n > 0 and p.x == 0) or p.nc < DS_WINDOW
                or p.nc > DS_SOS2TF or p.n_out > SIG_MAX_WORDS):
            raise Error("RuntimeError: x_signal: design program outside its shapes")
        return p^
    # lane w530-t15: the convolutions and the integrals have their own shapes (rank 0 .. 8; an integral's axis may be
    # empty), checked once here
    if p.op == SIG_OP_CONV or p.op == SIG_OP_FFTCONV:
        if (p.x == 0 or p.w22 == 0 or p.y == 0 or p.b == 0 or p.nc < 0 or p.nc > 8 or p.n < 1 or p.p1 < 1
                or p.n_out < 1 or max(p.n, max(p.p1, p.n_out)) > SIG_MAX_WORDS):
            raise Error("RuntimeError: x_signal: convolution program outside its shapes")
        return p^
    if p.op == SIG_OP_INTEGRATE:
        if (p.y == 0 or p.b == 0 or p.outer < 1 or p.inner < 1 or p.n < 0 or (p.n > 0 and p.x == 0) or p.n_out < 1
                or (p.p2 != 0 and p.w22 == 0) or p.nc < 0 or p.nc > 3 or p.w20 < 0 or p.w20 > 64
                or p.lines() * max(p.n, 1) > SIG_MAX_WORDS or p.n_out > SIG_MAX_WORDS):
            raise Error("RuntimeError: x_signal: integral program outside its shapes")
        return p^
    if p.op == SIG_OP_DETREND and (p.a == 0 or p.nc < 1 or p.p1 < p.nc or p.n_out != p.n):
        raise Error("RuntimeError: x_signal: detrend program outside its shapes")
    var needs_b = p.op != SIG_OP_CUSUM and p.op != SIG_OP_PELT and p.op != SIG_OP_BOCPD
    # lane w778: a window request makes the window
    var request = 0
    if p.op == SIG_OP_WELCH or p.op == SIG_OP_STFT or p.op == SIG_OP_CSD:
        request = p.c
    elif p.op == SIG_OP_ISTFT:
        request = p.w22
    if request != 0:
        p.window = WindowPtr(unsafe_from_address=request)
        needs_b = False
    if (p.x == 0 or p.y == 0 or (needs_b and p.b == 0) or p.outer < 1 or p.inner < 1 or p.n < 1 or p.n_out < 1
            or p.nc < 1):
        raise Error("RuntimeError: x_signal: program outside its shapes")
    if (p.op == SIG_OP_DWT or p.op == SIG_OP_IDWT or p.op == SIG_OP_CUSUM) and p.zf == 0 and p.zi == 0:
        raise Error("RuntimeError: x_signal: program without its second array")
    if (p.op == SIG_OP_WELCH or p.op == SIG_OP_CSD) and p.zf != 0 and p.w19 == SIG_AVG_MEDIAN:
        raise Error("RuntimeError: x_signal: a median writes over the spectra: they cannot be kept")
    if p.op == SIG_OP_CSD and p.w22 == 0:
        raise Error("RuntimeError: x_signal: csd program without its second input")
    if p.op == SIG_OP_ISTFT and ((p.c == 0 and p.w22 == 0) or p.p0 < 1 or p.p1 < 1 or p.p2 < p.p0 or p.w20 < 0):
        raise Error("RuntimeError: x_signal: istft program outside its shapes")
    if p.op == SIG_OP_STFT and (p.w22 < p.p0 or p.w20 < 0 or (p.nc - 1) * p.p1 + p.p0 > p.w22):
        raise Error("RuntimeError: x_signal: stft program outside its shapes")
    if (p.op == SIG_OP_IIR or p.op == SIG_OP_FILTFILT) and p.a == 0:
        raise Error("RuntimeError: x_signal: a transfer-function program without its denominator")
    if (p.op == SIG_OP_FILTFILT or p.op == SIG_OP_SOSFILTFILT) and (
            (p.c == 0 and (p.op == SIG_OP_SOSFILTFILT or p.p2 == 0)) or p.p0 < 0 or p.p1 < PAD_NONE
            or p.p1 > PAD_CONSTANT or (p.op == SIG_OP_FILTFILT and p.n_out != p.n)):
        raise Error("RuntimeError: x_signal: filtfilt program outside its shapes")
    if (p.op == SIG_OP_SOS or p.op == SIG_OP_SOSFILTFILT) and p.n_out != (p.n + p.every() - 1) // p.every():
        raise Error("RuntimeError: x_signal: sections program outside its shapes")
    if p.op == SIG_OP_FILTFILT and p.p2 != 0:
        if p.w22 == 0 or p.w21 < 1 or p.w21 > p.n:
            raise Error("RuntimeError: x_signal: filtfilt (gust) program outside its shapes")
        # the tables hold 2 order words a row (signal/gust.mojo)
        if 2 * (p.nc - 1) * (p.n if p.w21 == p.n else 2 * p.w21) > SIG_MAX_WORDS:
            raise Error("ValueError: mojolearn.signal: the call needs more than 2**31 - 1 words of storage (filtfilt's "
                        + "irlen makes method='gust' keep fewer)")
    if p.op == SIG_OP_UPFIRDN and (p.p0 < 1 or p.p1 < 1 or p.p2 < 0 or p.p3 < 0):
        raise Error("RuntimeError: x_signal: upfirdn program outside its shapes")
    if p.op == SIG_OP_WELCH or p.op == SIG_OP_CSD:
        var keep = p.p2 // 2 + 1 if p.onesided else p.p2
        if (p.p0 < 1 or p.p1 < 1 or p.p2 < p.p0 or p.p3 < SIG_DETREND_NONE or p.p3 > SIG_DETREND_LINEAR
                or p.n_out != keep or (p.nc - 1) * p.p1 + p.p0 > p.n):
            raise Error("RuntimeError: x_signal: welch program outside its shapes")
        # lane w678: the average, and csd's different-shape form (its geometry table)
        if (p.w19 != SIG_AVG_MEAN and p.w19 != SIG_AVG_MEDIAN) or (p.op == SIG_OP_CSD and (
                (p.w21 != 0 and p.w21 != 1) or (p.w21 == 1 and p.a == 0))):
            raise Error("RuntimeError: x_signal: welch program outside its shapes")
        if 2 * p.lines() * p.nc * max(p.p2, p.p0) > SIG_MAX_WORDS:
            raise Error("ValueError: mojolearn.signal: the call needs more than 2**31 - 1 words of storage")
    var lines = p.lines()
    if (lines * max(p.n, p.n_out) > SIG_MAX_WORDS or lines * max(p.states(), 1) > SIG_MAX_WORDS
            or lines * (p.n + 2 * max(p.p0, 0)) > SIG_MAX_WORDS):
        raise Error("ValueError: mojolearn.signal: the call needs more than 2**31 - 1 words of storage")
    return p^


def welch_centre(nperseg: Int) -> Float32:
    """(nperseg - 1) / 2, exact in float32 (nperseg < 2^24)."""
    return Float32(Float64(nperseg - 1) * 0.5)


def welch_sxx(nperseg: Int) -> Float32:
    """sum_i (i - (nperseg - 1) / 2)^2 = nperseg (nperseg^2 - 1) / 12, formed in float64 (IEEE operations only, the
    same word on every host) and rounded once: the linear detrend's denominator, made on the host for both columns."""
    var m = Float64(nperseg)
    # w95-census-c (2026-12-14): m m pinned (the default build fused it into the - 1 on its own; exact only while
    # nperseg < 2^26, so the pin, not a bound, makes it the same word on every column: census sites mt_run_host,
    # mt_run_device_kept, sig_run_device 1/0)
    return Float32(m * (identical_mul64(m, m) - 1.0) / 12.0)


def sig_program_count(length: Int) raises -> Int:
    """The number of programs in `length` words (a multiple of SIG_WORDS, at least one)."""
    if length < SIG_WORDS or length % SIG_WORDS != 0:
        raise Error("RuntimeError: x_signal: program length")
    return length // SIG_WORDS
