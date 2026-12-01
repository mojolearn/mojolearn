# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal family's programs (lane nf-signal, 2026-12-01): the typed request the door (bindings/signal_door.mojo)
hands to RUN, as Int64 words at one address (so an explicit device="cpu" beside a GPU set, or the other numeric
mode, can run it in another image through `x_signal_run(words, count)`). Host code only; both bindings compile it.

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
  14 p2           upfirdn: r (outputs skipped)
  15 p3           upfirdn: pre (leading zero taps)
  16 c            filtfilt: lfilter_zi (nc - 1 words) | sosfilt_zi (nc x 2 words), float32
  17 onesided     welch: 1 for the one-sided spectrum of a real signal, 0 for the two-sided one
  18 scale        welch: the float32 bits of the spectrum's scale (1 / (fs sum w^2) or 1 / (sum w)^2)
  19 (reserved, 0)
WELCH (welch, periodogram) reuses: b = the window (p0 words), p0 = nperseg, p1 = step (nperseg - noverlap),
p2 = nfft, p3 = detrend (SIG_DETREND_*), nc = the number of segments, n_out = the frequencies kept.
"""
from std.memory import bitcast
from signal.sig_body import PAD_NONE, PAD_CONSTANT, SIG_DETREND_NONE, SIG_DETREND_LINEAR

comptime SIG_OP_FIR = 1
comptime SIG_OP_IIR = 2
comptime SIG_OP_SOS = 3
comptime SIG_OP_FILTFILT = 4
comptime SIG_OP_SOSFILTFILT = 5
comptime SIG_OP_UPFIRDN = 6
comptime SIG_OP_WELCH = 7

comptime SIG_WORDS = 20
#: The largest word count of any buffer RUN indexes (the kernels take 32-bit counts).
comptime SIG_MAX_WORDS = 2147483647


struct SigProgram(Movable):
    """The typed request RUN executes: no Python object."""

    var op: Int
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

    def __init__(out self):
        self.op = 0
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

    def lines(self) -> Int:
        return self.outer * self.inner

    def states(self) -> Int:
        """State words per line (the ba forms: nc - 1; the sos forms: nc sections x 2)."""
        if self.op == SIG_OP_SOS or self.op == SIG_OP_SOSFILTFILT:
            return 2 * self.nc
        if self.op == SIG_OP_UPFIRDN or self.op == SIG_OP_WELCH:
            return 0
        return self.nc - 1

    def coef_words(self) -> Int:
        """Words of the `b` table."""
        if self.op == SIG_OP_SOS or self.op == SIG_OP_SOSFILTFILT:
            return 6 * self.nc
        if self.op == SIG_OP_WELCH:
            return self.p0
        return self.nc

    def ext_len(self) -> Int:
        """The padded line length of the filtfilt forms."""
        return self.n + 2 * self.p0


def _word(addr: Int, i: Int) -> Int:
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_load(i))


def sig_program_read(addr: Int, length: Int) raises -> SigProgram:
    """The program at `addr` (`length` Int64 words, the door's), checked for the shapes RUN relies on."""
    if addr == 0 or length != SIG_WORDS:
        raise Error("RuntimeError: x_signal: program length")
    var p = SigProgram()
    p.op = _word(addr, 0)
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
    if p.op < SIG_OP_FIR or p.op > SIG_OP_WELCH:
        raise Error("RuntimeError: x_signal: unknown program")
    if p.x == 0 or p.y == 0 or p.b == 0 or p.outer < 1 or p.inner < 1 or p.n < 1 or p.n_out < 1 or p.nc < 1:
        raise Error("RuntimeError: x_signal: program outside its shapes")
    if (p.op == SIG_OP_IIR or p.op == SIG_OP_FILTFILT) and p.a == 0:
        raise Error("RuntimeError: x_signal: a transfer-function program without its denominator")
    if (p.op == SIG_OP_FILTFILT or p.op == SIG_OP_SOSFILTFILT) and (
            p.c == 0 or p.p0 < 0 or p.p1 < PAD_NONE or p.p1 > PAD_CONSTANT or p.n_out != p.n):
        raise Error("RuntimeError: x_signal: filtfilt program outside its shapes")
    if p.op == SIG_OP_UPFIRDN and (p.p0 < 1 or p.p1 < 1 or p.p2 < 0 or p.p3 < 0):
        raise Error("RuntimeError: x_signal: upfirdn program outside its shapes")
    if p.op == SIG_OP_WELCH:
        var keep = p.p2 // 2 + 1 if p.onesided else p.p2
        if (p.p0 < 1 or p.p1 < 1 or p.p2 < p.p0 or p.p3 < SIG_DETREND_NONE or p.p3 > SIG_DETREND_LINEAR
                or p.n_out != keep or (p.nc - 1) * p.p1 + p.p0 > p.n):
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
    return Float32(m * (m * m - 1.0) / 12.0)
