# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The signal family against its pinned reference fixtures (lane oracle-G4, 2026-12-04).

Each public function of `mojolearn.signal` has one file under checks/oracle_fixtures/signal/ (written once, offline,
by tools/oracle/gen_signal.py from scipy.signal and PyWavelets, or a named float64 transcription; each file names
its reference and version). A case gives the signal's float32 words and geometry, the float64 coefficients, and the
call's options as this family's words (gen_signal.py's docstring). This check makes the door's decisions through the
same typed functions the door calls (signal/sig_decide.mojo; signal/design.mojo; signal/wavelets.mojo), writes the
same program words the door writes (bindings/signal_door.mojo, signal/sig_plan.mojo's layout), runs them on the host
column (signal/host/sig_host.mojo `sig_run_host_words`, the RUN the door hands the words to) and compares every
output with the case's tolerance and reason. The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_signal.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from core.d64_words import dv
from signal.sig_plan import (
    SIG_WORDS, SIG_OP_FIR, SIG_OP_IIR, SIG_OP_SOS, SIG_OP_FILTFILT, SIG_OP_SOSFILTFILT, SIG_OP_UPFIRDN, SIG_OP_WELCH,
    SIG_OP_STFT, SIG_OP_CSD, SIG_OP_ISTFT, SIG_OP_DWT, SIG_OP_IDWT, SIG_OP_CWT, SIG_OP_CUSUM, SIG_OP_PELT, SIG_OP_BOCPD,
    SIG_STFT_COMPLEX, SIG_STFT_PSD, SIG_OP_DESIGN, DS_WINDOW, DS_FIRWIN, DS_IIR, DS_LFILTER_ZI, DS_SOSFILT_ZI,
)
from signal.sig_body import SIG_DETREND_NONE, SIG_DETREND_CONSTANT, SIG_DETREND_LINEAR
from core.signal_lengths import (
    PAD_NONE, PAD_ODD, PAD_EVEN, PAD_CONSTANT, PAD_ZEROS,
    SIG_EXT_ZERO, SIG_EXT_CONSTANT, SIG_EXT_SYMMETRIC, SIG_EXT_REFLECT, SIG_EXT_PERIODIC, SIG_EXT_ANTISYMMETRIC,
    sig_gcd, sig_output_len, sig_pad_edge, sig_resample_identity, sig_seg_nperseg, sig_seg_finish,
    sig_stft_geometry, sig_istft_lengths,
)
from signal.host.sig_host import sig_run_host_words
from signal.windows import WinSpec, WIN_KAISER
from signal.design import (
    firwin_design, window_values, window_check, firwin_edges, kaiser_atten, kaiser_beta, iir_check, normalize_ba, lfilter_zi_design,
    lfilter_zi_states, sosfilt_zi_design, design_error, FT_BUTTER, FT_CHEBY1, FT_CHEBY2, BT_LOWPASS, BT_HIGHPASS,
    BT_BANDPASS, BT_BANDSTOP,
)
from signal.design_words import IIR_ZPK, IIR_BA, IIR_SOS, iir_out_words
from signal.dft64 import wavelet_central
from signal.wavelets import WaveletFilters, dwt_max_level, CwtTables, cwt_taps, CWT_PRECISION
from signal.sig_math import sqrt64
from signal.sig_decide import sig_sos_ntaps, sig_resample_plan, sig_istft_n_out
from signal.window_units import (
    WS_DENSITY, WS_ISTFT_PSD, WS_ISTFT_SPECTRUM, WS_SPECTRUM, WS_STFT_PSD, WS_STFT_SPECTRUM, WindowAsk,
)

#: One file per public function of the family (cheby1 and cheby2 and butter each have one; WaveletPacket one).
comptime SIGNAL_ORACLE_FILES = 29


# ---------------------------------------------------------------- the job: program words and the storage they name


struct _Job(Movable):
    """The program words of one public call and every buffer they name (kept alive across RUN; a buffer's storage
    does not move when the list of buffers grows)."""

    var words: List[Int64]
    var f32: List[List[Float32]]
    var f64: List[List[Float64]]
    var i64: List[List[Int64]]
    var asks: List[List[WindowAsk]]

    def __init__(out self):
        self.asks = List[List[WindowAsk]]()
        self.words = List[Int64]()
        self.f32 = List[List[Float32]]()
        self.f64 = List[List[Float64]]()
        self.i64 = List[List[Int64]]()

    def own32(mut self, var values: List[Float32]) -> Int:
        """The buffer's index; its address is `addr32(index)`."""
        if len(values) == 0:
            values.append(Float32(0))  # the door's tables hold at least one word
        self.f32.append(values^)
        return len(self.f32) - 1

    def addr32(self, k: Int) -> Int:
        return Int(self.f32[k].unsafe_ptr())

    def zeros32(mut self, count: Int) -> Int:
        return self.own32(List[Float32](length=max(count, 1), fill=Float32(0)))

    def own64(mut self, var values: List[Float64]) -> Int:
        if len(values) == 0:
            values.append(Float64(0))
        self.f64.append(values^)
        return len(self.f64) - 1

    def addr64(self, k: Int) -> Int:
        return Int(self.f64[k].unsafe_ptr())

    def zeros_i64(mut self, count: Int) -> Int:
        self.i64.append(List[Int64](length=max(count, 1), fill=Int64(0)))
        return len(self.i64) - 1

    def addr_i64(self, k: Int) -> Int:
        return Int(self.i64[k].unsafe_ptr())

    def program(mut self, op: Int, x: Int, y: Int, outer: Int, inner: Int, n: Int, n_out: Int, nc: Int) -> Int:
        """Append one program's words (signal/sig_plan.mojo's layout); returns its first word's index."""
        var at = len(self.words)
        for _ in range(SIG_WORDS):  # small-loop(one program's words)
            self.words.append(Int64(0))
        self.words[at] = Int64(op)
        self.words[at + 1] = Int64(x)
        self.words[at + 2] = Int64(y)
        self.words[at + 7] = Int64(outer)
        self.words[at + 8] = Int64(inner)
        self.words[at + 9] = Int64(n)
        self.words[at + 10] = Int64(n_out)
        self.words[at + 11] = Int64(nc)
        return at

    def set(mut self, at: Int, word: Int, value: Int):
        self.words[at + word] = Int64(value)

    def set_f32(mut self, at: Int, word: Int, value: Float64):
        """A float32 word (the value rounded once), as the door writes the scales."""
        self.words[at + word] = Int64(Int(bitcast[DType.uint32](Float32(value))))

    def set_f64(mut self, at: Int, word: Int, value: Float64):
        self.words[at + word] = Int64(Int(bitcast[DType.uint64](value)))

    def window(mut self, at: Int, word: Int, win: List[Float64], scale: Int, fs: Float64):
        """The window as the entry hands it over (signal/window_units.mojo THE REQUEST): its values, the scale's form."""
        var given = win.copy()
        var ask = List[WindowAsk]()
        ask.append(WindowAsk(given, 0, scale, bitcast[DType.uint64](fs)))
        self.set(at, word, Int(ask.unsafe_ptr()))
        self.f64.append(given^)
        self.asks.append(ask^)

    def run(mut self) raises:
        """RUN on the host column: every program in order (the door's `sig_run_host_words`); a job with no program
        (wavedec at level 0: the data itself) runs nothing, as the door (bindings/_mojolearn_x_signal_host.mojo
        x_signal_c runs only when there are words)."""
        if len(self.words) > 0:
            sig_run_host_words(Int(self.words.unsafe_ptr()), len(self.words))

    def out32(self, k: Int, count: Int) -> List[Float64]:
        var v = List[Float64](length=count, fill=0.0)
        for i in range(count):  # driver-loop: over one output slot's words (a widening copy)
            v[i] = Float64(self.f32[k][i])
        return v^

    def out64(self, k: Int, count: Int) -> List[Float64]:
        var v = List[Float64](length=count, fill=0.0)
        for i in range(count):  # driver-loop: over one output slot's words
            v[i] = self.f64[k][i]
        return v^


def _f32(values: List[Float64]) -> List[Float32]:
    """float64 words rounded once to float32 (the door's `_f32`)."""
    var out = List[Float32](capacity=len(values))
    for i in range(len(values)):  # driver-loop: over the table's words
        out.append(Float32(values[i]))
    return out^


def _f32_words(c: OracleCase, slot: Int) -> List[Float32]:
    return c.ins[slot].words.copy()


def _wide(c: OracleCase, slot: Int) -> List[Float64]:
    return c.ins[slot].wide.copy()


struct _Geo(ImplicitlyCopyable, Movable):
    var outer: Int
    var n: Int
    var inner: Int

    def __init__(out self, c: OracleCase):
        self.outer = c.word("OUTER", 1)
        self.n = c.word("N", 1)
        self.inner = c.word("INNER", 1)

    def total(self, length: Int) -> Int:
        return self.outer * length * self.inner


# ---------------------------------------------------------------- the family's words


def _pad(w: Int) raises -> Int:
    if w == 0:
        return PAD_NONE
    if w == 1:
        return PAD_ODD
    if w == 2:
        return PAD_EVEN
    if w == 3:
        return PAD_CONSTANT
    if w == 4:
        return PAD_ZEROS
    raise Error("unknown PADTYPE / BOUNDARY word " + String(w))


def _detrend(w: Int) raises -> Int:
    if w == 0:
        return SIG_DETREND_NONE
    if w == 1:
        return SIG_DETREND_CONSTANT
    if w == 2:
        return SIG_DETREND_LINEAR
    raise Error("unknown DETREND word " + String(w))


def _mode(w: Int) raises -> Int:
    if w == 0:
        return SIG_EXT_ZERO
    if w == 1:
        return SIG_EXT_CONSTANT
    if w == 2:
        return SIG_EXT_SYMMETRIC
    if w == 3:
        return SIG_EXT_REFLECT
    if w == 4:
        return SIG_EXT_PERIODIC
    if w == 5:
        return SIG_EXT_ANTISYMMETRIC
    raise Error("unknown MODE word " + String(w))


def _ftype(w: Int) raises -> Int:
    if w == 0:
        return FT_BUTTER
    if w == 1:
        return FT_CHEBY1
    if w == 2:
        return FT_CHEBY2
    raise Error("unknown FTYPE word " + String(w))


def _btype(w: Int) raises -> Int:
    if w == 0:
        return BT_LOWPASS
    if w == 1:
        return BT_HIGHPASS
    if w == 2:
        return BT_BANDPASS
    if w == 3:
        return BT_BANDSTOP
    raise Error("unknown BTYPE word " + String(w))


def _form(w: Int) raises -> Int:
    if w == 0:
        return IIR_ZPK
    if w == 1:
        return IIR_BA
    if w == 2:
        return IIR_SOS
    raise Error("unknown FORM word " + String(w))


def _spec(c: OracleCase) -> WinSpec:
    return WinSpec(c.word("WIN", 1), c.real("P0", 0.0), c.real("P1", 0.0), c.word("WCOUNT", 0),
                   c.word("CENTER_NONE", 0) == 1)


# ---------------------------------------------------------------- filters


def _lfilter(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var b_in = _wide(c, 1)
    var a_in = _wide(c, 2)
    if len(b_in) == 0 or len(a_in) == 0:
        raise Error("ValueError: mojolearn.signal.lfilter: b and a must not be empty")
    if a_in[0] == Float64(0):
        raise Error("ValueError: BUG: filter coefficient a[0] == 0 not supported yet")
    var b = List[Float64]()
    var a = List[Float64]()
    normalize_ba(b_in, a_in, b, a)
    var fir = len(a_in) == 1
    var nc = len(b_in) if fir else len(a)
    var states = nc - 1
    var tb = List[Float32]()
    var ta = List[Float32]()
    for i in range(nc):  # driver-loop: over the coefficients
        tb.append(Float32(b[i]))
        if not fir:
            ta.append(Float32(a[i]))
    var job = _Job()
    var xk = job.own32(_f32_words(c, 0))
    var yk = job.zeros32(g.total(g.n))
    var bk = job.own32(tb^)
    var at = job.program(SIG_OP_FIR if fir else SIG_OP_IIR, job.addr32(xk), job.addr32(yk), g.outer, g.inner, g.n,
                         g.n, nc)
    job.set(at, 3, job.addr32(bk))
    if not fir:
        var ak = job.own32(ta^)
        job.set(at, 4, job.addr32(ak))
    var has_zi = c.word("HAS_ZI", 0) == 1
    var zfk = -1
    if has_zi:
        var zik = job.own32(_f32_words(c, 3))
        zfk = job.zeros32(g.total(states))
        job.set(at, 5, job.addr32(zik))
        job.set(at, 6, job.addr32(zfk))
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(yk, g.total(g.n)))
    if has_zi:
        out.append(job.out32(zfk, g.total(states)))
    return out^


def _sosfilt(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var sos = _wide(c, 1)
    var nsec = c.word("NSEC", 1)
    var job = _Job()
    var xk = job.own32(_f32_words(c, 0))
    var yk = job.zeros32(g.total(g.n))
    var sk = job.own32(_f32(sos))
    var at = job.program(SIG_OP_SOS, job.addr32(xk), job.addr32(yk), g.outer, g.inner, g.n, g.n, nsec)
    job.set(at, 3, job.addr32(sk))
    var has_zi = c.word("HAS_ZI", 0) == 1
    var zfk = -1
    var zwords = nsec * g.total(2)
    if has_zi:
        var zik = job.own32(_f32_words(c, 2))
        zfk = job.zeros32(zwords)
        job.set(at, 5, job.addr32(zik))
        job.set(at, 6, job.addr32(zfk))
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(yk, g.total(g.n)))
    if has_zi:
        out.append(job.out32(zfk, zwords))
    return out^


def _filtfilt(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var b_in = _wide(c, 1)
    var a_in = _wide(c, 2)
    var b = List[Float64]()
    var a = List[Float64]()
    normalize_ba(b_in, a_in, b, a)
    var padtype = _pad(c.word("PADTYPE", 1))
    var padlen = c.word("PADLEN", -1)
    var edge = sig_pad_edge(padtype, padtype != PAD_NONE and padlen >= 0, padlen, max(len(a_in), len(b_in)), g.n,
                            "filtfilt")
    var zi = lfilter_zi_design(b, a)
    var job = _Job()
    var xk = job.own32(_f32_words(c, 0))
    var yk = job.zeros32(g.total(g.n))
    var bk = job.own32(_f32(b))
    var ak = job.own32(_f32(a))
    var ck = job.own32(_f32(zi))
    var at = job.program(SIG_OP_FILTFILT, job.addr32(xk), job.addr32(yk), g.outer, g.inner, g.n, g.n, len(a))
    job.set(at, 3, job.addr32(bk))
    job.set(at, 4, job.addr32(ak))
    job.set(at, 16, job.addr32(ck))
    job.set(at, 12, edge)
    job.set(at, 13, padtype)
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(yk, g.total(g.n)))
    return out^


def _sosfiltfilt(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var sos = _wide(c, 1)
    var nsec = c.word("NSEC", 1)
    var padtype = _pad(c.word("PADTYPE", 1))
    var padlen = c.word("PADLEN", -1)
    var edge = sig_pad_edge(padtype, padtype != PAD_NONE and padlen >= 0, padlen, sig_sos_ntaps(sos, nsec), g.n,
                            "sosfiltfilt")
    var zi = sosfilt_zi_design(sos, nsec)
    var job = _Job()
    var xk = job.own32(_f32_words(c, 0))
    var yk = job.zeros32(g.total(g.n))
    var sk = job.own32(_f32(sos))
    var ck = job.own32(_f32(zi))
    var at = job.program(SIG_OP_SOSFILTFILT, job.addr32(xk), job.addr32(yk), g.outer, g.inner, g.n, g.n, nsec)
    job.set(at, 3, job.addr32(sk))
    job.set(at, 16, job.addr32(ck))
    job.set(at, 12, edge)
    job.set(at, 13, padtype)
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(yk, g.total(g.n)))
    return out^


def _upfirdn_job(c: OracleCase, h: List[Float64], up: Int, down: Int, n_out: Int, r: Int,
                 pre: Int) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var job = _Job()
    var xk = job.own32(_f32_words(c, 0))
    var yk = job.zeros32(g.total(n_out))
    var hk = job.own32(_f32(h))
    var at = job.program(SIG_OP_UPFIRDN, job.addr32(xk), job.addr32(yk), g.outer, g.inner, g.n, n_out, len(h))
    job.set(at, 3, job.addr32(hk))
    job.set(at, 12, up)
    job.set(at, 13, down)
    job.set(at, 14, r)
    job.set(at, 15, pre)
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(yk, g.total(n_out)))
    return out^


def _upfirdn(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var h = _wide(c, 1)
    var up = c.word("UP", 1)
    var down = c.word("DOWN", 1)
    return _upfirdn_job(c, h, up, down, sig_output_len(len(h), g.n, up, down), 0, 0)


def _resample_poly(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var up = c.word("UP", 1)
    var down = c.word("DOWN", 1)
    var fir = List[Float64]()
    if c.word("GIVEN_FIR", 0) == 1:
        fir = _wide(c, 1)
    elif not sig_resample_identity(up, down):
        var rate = max(up, down) // sig_gcd(up, down)
        fir = firwin_design(20 * rate + 1, [1.0 / Float64(rate)], _spec(c), True, True)
    var plan = sig_resample_plan(up, down, g.n, fir, "resample_poly")
    return _upfirdn_job(c, plan.h, plan.up, plan.down, plan.n_out, plan.r, plan.pre)


# ---------------------------------------------------------------- designs (SIG_OP_DESIGN programs)


def _design(mut job: _Job, kind: Int, n_out: Int, y_addr: Int, status_k: Int) -> Int:
    """The door's `_design_program`: the status word, the kind, the output words."""
    var at = job.program(SIG_OP_DESIGN, 0, y_addr, 1, 1, 0, n_out, kind)
    job.set(at, 6, job.addr_i64(status_k))
    return at


def _window_words(mut job: _Job, at: Int, spec: WinSpec):
    job.set(at, 12, spec.code)
    job.set(at, 13, spec.count)
    job.set(at, 14, 1 if spec.center_none else 0)
    job.set_f64(at, 19, spec.p0)
    job.set_f64(at, 20, spec.p1)


def _design_input(mut job: _Job, at: Int, var values: List[Float64]):
    var count = len(values)
    var k = job.own64(values^)
    job.set(at, 1, job.addr64(k))
    job.set(at, 9, count)


def _get_window(c: OracleCase) raises -> List[List[Float64]]:
    var spec = _spec(c)
    var nx = c.word("NX", 1)
    var sym = c.word("SYM", 0) == 1
    window_check(spec, nx, sym)
    var job = _Job()
    var sk = job.zeros_i64(1)
    var yk = job.own64(List[Float64](length=nx, fill=0.0))
    var at = _design(job, DS_WINDOW, nx, job.addr64(yk), sk)
    _window_words(job, at, spec)
    job.set(at, 15, 1 if sym else 0)
    job.run()
    design_error(Int(job.i64[sk][0]))
    var out = List[List[Float64]]()
    out.append(job.out64(yk, nx))
    return out^


def _firwin(c: OracleCase) raises -> List[List[Float64]]:
    var numtaps = c.word("NUMTAPS", 1)
    var cutoff = _wide(c, 0)
    var fs = c.real("FS", 2.0) if c.word("HAS_FS", 0) == 1 else Float64(2)
    var nyq = Float64(0.5) * fs
    var cut = List[Float64]()
    for i in range(len(cutoff)):  # driver-loop: over the cutoffs
        cut.append(cutoff[i] / nyq)
    var spec = _spec(c)
    if c.word("HAS_WIDTH", 0) == 1:
        var atten = kaiser_atten(numtaps, c.real("WIDTH", 0.0) / nyq)
        spec = WinSpec(WIN_KAISER, kaiser_beta(atten), Float64(0), 1, False)
    var edges = firwin_edges(numtaps, cut, c.word("PASS_ZERO", 1) == 1)
    window_check(spec, numtaps, True)
    var job = _Job()
    var sk = job.zeros_i64(1)
    var yk = job.own64(List[Float64](length=numtaps, fill=0.0))
    var at = _design(job, DS_FIRWIN, numtaps, job.addr64(yk), sk)
    _window_words(job, at, spec)
    job.set(at, 15, c.word("SCALE", 1))
    _design_input(job, at, edges^)
    job.run()
    design_error(Int(job.i64[sk][0]))
    var out = List[List[Float64]]()
    out.append(job.out64(yk, numtaps))
    return out^


def _iir(c: OracleCase) raises -> List[List[Float64]]:
    var order = c.word("ORDER", 1)
    var btype = _btype(c.word("BTYPE", 0))
    var ftype = _ftype(c.word("FTYPE", 0))
    var analog = c.word("ANALOG", 0) == 1
    var form = _form(c.word("FORM", 1))
    var rp = c.real("RP", 0.0)
    var rs = c.real("RS", 0.0)
    var has_fs = c.word("HAS_FS", 0) == 1
    var wn = iir_check(order, _wide(c, 0), rp, rs, btype, analog, ftype, c.real("FS", 0.0), has_fs)
    var words = iir_out_words(order, form)
    var job = _Job()
    var sk = job.zeros_i64(1)
    var dout = List[UInt64](length=words, fill=0)
    var at = _design(job, DS_IIR, words, Int(dout.unsafe_ptr()), sk)
    job.set(at, 12, order)
    job.set(at, 13, btype)
    job.set(at, 14, ftype)
    job.set(at, 15, 1 if analog else 0)
    job.set_f64(at, 19, rp)
    job.set_f64(at, 20, rs)
    job.set(at, 21, form)
    _design_input(job, at, wn^)
    job.run()
    design_error(Int(job.i64[sk][0]))
    # PACK's reading of the output words (the door's `_iir_pack`)
    var out = List[List[Float64]]()
    if form == IIR_BA:
        var lb = Int(dout[1])
        var la = Int(dout[2])
        var bb = List[Float64]()
        for i in range(lb):  # driver-loop: over b
            bb.append(dv(dout[3 + i]))
        var aa = List[Float64]()
        for i in range(la):  # driver-loop: over a
            aa.append(dv(dout[3 + lb + i]))
        out.append(bb^)
        out.append(aa^)
    elif form == IIR_SOS:
        var nsec = Int(dout[1])
        var sos = List[Float64]()
        for i in range(6 * nsec):  # driver-loop: over the sections' words
            sos.append(dv(dout[2 + i]))
        out.append(sos^)
    else:
        raise Error("the zpk form is not compared (root order is the implementation's)")
    _ = len(dout)
    return out^


def _lfilter_zi(c: OracleCase) raises -> List[List[Float64]]:
    var b = _wide(c, 0)
    var a = _wide(c, 1)
    var big_l = lfilter_zi_states(b, a)
    var x = List[Float64]()
    for i in range(len(b)):  # driver-loop: over b
        x.append(b[i])
    for i in range(len(a)):  # driver-loop: over a
        x.append(a[i])
    var job = _Job()
    var sk = job.zeros_i64(1)
    var yk = job.own64(List[Float64](length=max(big_l, 1), fill=0.0))
    var at = _design(job, DS_LFILTER_ZI, big_l, job.addr64(yk), sk)
    job.set(at, 12, len(b))
    job.set(at, 13, len(a))
    _design_input(job, at, x^)
    job.run()
    design_error(Int(job.i64[sk][0]))
    var out = List[List[Float64]]()
    out.append(job.out64(yk, big_l))
    return out^


def _sosfilt_zi(c: OracleCase) raises -> List[List[Float64]]:
    var sos = _wide(c, 0)
    var nsec = c.word("NSEC", 1)
    var job = _Job()
    var sk = job.zeros_i64(1)
    var yk = job.own64(List[Float64](length=2 * nsec, fill=0.0))
    var at = _design(job, DS_SOSFILT_ZI, 2 * nsec, job.addr64(yk), sk)
    job.set(at, 12, nsec)
    _design_input(job, at, sos^)
    job.run()
    design_error(Int(job.i64[sk][0]))
    var out = List[List[Float64]]()
    out.append(job.out64(yk, 2 * nsec))
    return out^


# ---------------------------------------------------------------- spectral densities


struct _Win(Movable):
    var win: List[Float64]
    var nperseg: Int
    var noverlap: Int
    var nfft: Int

    def __init__(out self):
        self.win = List[Float64]()
        self.nperseg = 0
        self.noverlap = 0
        self.nfft = 0


def _seg(c: OracleCase, n: Int, values_slot: Int, overlap_div: Int, fname: String) raises -> _Win:
    """The door's `_seg_params` over the case's words: the given window values or the named window of nperseg."""
    var out = _Win()
    var np_word = c.word("NPERSEG", -1)
    if c.word("WIN_VALUES", 0) == 1:
        out.win = _wide(c, values_slot)
        if np_word >= 0 and np_word != len(out.win):
            raise Error("ValueError: value specified for nperseg is different from length of window")
        if n < len(out.win):
            raise Error("ValueError: window is longer than input signal")
        out.nperseg = len(out.win)
    else:
        out.nperseg = sig_seg_nperseg(np_word >= 0, np_word, n)
        out.win = window_values(_spec(c), out.nperseg, False)
    var ov = c.word("NOVERLAP", -1)
    var nf = c.word("NFFT", -1)
    var seg = sig_seg_finish(out.nperseg, ov >= 0, ov, nf >= 0, nf, overlap_div, fname)
    out.noverlap = seg.noverlap
    out.nfft = seg.nfft
    return out^


def _density(c: OracleCase) raises -> Int:
    return WS_DENSITY if c.word("DENSITY", 1) == 1 else WS_SPECTRUM


def _welch_run(c: OracleCase, win: List[Float64], nseg: Int, step: Int, nfft: Int) raises -> List[List[Float64]]:
    """The door's `_welch_job`: one-sided keep, the density / spectrum scale rounded once."""
    var g = _Geo(c)
    var onesided = c.word("ONESIDED", 1) == 1
    var keep = nfft // 2 + 1 if onesided else nfft
    var job = _Job()
    var xk = job.own32(_f32_words(c, 0))
    var yk = job.zeros32(g.total(keep))
    var at = job.program(SIG_OP_WELCH, job.addr32(xk), job.addr32(yk), g.outer, g.inner, g.n, keep, nseg)
    job.window(at, 16, win, _density(c), c.real("FS", 1.0))
    job.set(at, 12, len(win))
    job.set(at, 13, step)
    job.set(at, 14, nfft)
    job.set(at, 15, _detrend(c.word("DETREND", 1)))
    job.set(at, 17, 1 if onesided else 0)
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(yk, g.total(keep)))
    return out^


def _welch(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var sp = _seg(c, g.n, 1, 2, "welch")
    var step = sp.nperseg - sp.noverlap
    return _welch_run(c, sp.win, (g.n - sp.noverlap) // step, step, sp.nfft)


def _periodogram(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var nperseg = g.n
    var nfft = g.n
    var given = c.word("NFFT", -1)
    if given >= 0:
        if given < 1:
            raise Error("ValueError: mojolearn.signal.periodogram: nfft must be a positive integer")
        nfft = given
        if given < g.n:
            nperseg = given
    var win: List[Float64]
    if c.word("WIN_VALUES", 0) == 1:
        win = _wide(c, 1)
    else:
        win = window_values(_spec(c), nperseg, False)
    return _welch_run(c, win, 1, nperseg, nfft)


def _segments_run(c: OracleCase, op: Int, sp: _Win, nseg: Int, scale: Int, mode: Int, edge: Int, padtype: Int,
                  n_tot: Int, second: Int, complex: Bool) raises -> List[List[Float64]]:
    """The door's `_segments_out` (stft, spectrogram) and csd's program: the kept frequencies, the segments last."""
    var g = _Geo(c)
    var onesided = c.word("ONESIDED", 1) == 1
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    var count = g.total(keep) * (nseg if op != SIG_OP_CSD else 1) * (2 if complex else 1)
    var job = _Job()
    var xk = job.own32(_f32_words(c, 0))
    var yk = job.zeros32(count)
    var at = job.program(op, job.addr32(xk), job.addr32(yk), g.outer, g.inner, g.n, keep, nseg)
    job.window(at, 16, sp.win, scale, c.real("FS", 1.0))
    job.set(at, 12, sp.nperseg)
    job.set(at, 13, sp.nperseg - sp.noverlap)
    job.set(at, 14, sp.nfft)
    job.set(at, 15, _detrend(c.word("DETREND", 0)))
    job.set(at, 17, 1 if onesided else 0)
    if op == SIG_OP_CSD:
        var yk2 = job.own32(_f32_words(c, second))
        job.set(at, 22, job.addr32(yk2))
    else:
        job.set(at, 19, mode)
        job.set(at, 20, edge)
        job.set(at, 21, padtype)
        job.set(at, 22, n_tot)
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(yk, count))
    return out^


def _stft(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var padtype = _pad(c.word("BOUNDARY", 4))
    var sp = _seg(c, g.n, 1, 2, "stft")
    if _detrend(c.word("DETREND", 0)) != SIG_DETREND_NONE and padtype != PAD_NONE:
        raise Error("ValueError: mojolearn.signal.stft: detrend is available with boundary=None only")
    var geo = sig_stft_geometry(g.n, sp.nperseg, sp.noverlap, padtype, c.word("PADDED", 1) == 1)
    var scale = WS_STFT_PSD if c.word("DENSITY", 0) == 1 else WS_STFT_SPECTRUM
    return _segments_run(c, SIG_OP_STFT, sp, geo.nseg, scale, SIG_STFT_COMPLEX, geo.edge, padtype, geo.n_tot, 0,
                         True)


def _spectrogram(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var sp = _seg(c, g.n, 1, 8, "spectrogram")
    var nseg = (g.n - sp.noverlap) // (sp.nperseg - sp.noverlap)
    var scale = _density(c)
    return _segments_run(c, SIG_OP_STFT, sp, nseg, scale, SIG_STFT_PSD, 0, PAD_NONE, g.n, 0, False)


def _csd(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var sp = _seg(c, g.n, 2, 2, "csd")
    var nseg = (g.n - sp.noverlap) // (sp.nperseg - sp.noverlap)
    var scale = _density(c)
    return _segments_run(c, SIG_OP_CSD, sp, nseg, scale, 0, 0, PAD_NONE, g.n, 1, True)


def _istft(c: OracleCase) raises -> List[List[Float64]]:
    var lines = c.word("OUTER", 1)
    var nfreq = c.word("NFREQ", 1)
    var nseg = c.word("NSEG", 1)
    var np_w = c.word("NPERSEG", -1)
    var nf_w = c.word("NFFT", -1)
    var ov_w = c.word("NOVERLAP", -1)
    var lens = sig_istft_lengths(nfreq, np_w >= 0, np_w, nf_w >= 0, nf_w, ov_w >= 0, ov_w)
    var win: List[Float64]
    if c.word("WIN_VALUES", 0) == 1:
        win = _wide(c, 1)
        if len(win) != lens.nperseg:
            raise Error("ValueError: window must have length of nperseg")
    else:
        win = window_values(_spec(c), lens.nperseg, False)
    var step = lens.nperseg - lens.noverlap
    var crop = lens.nperseg // 2 if c.word("BOUNDARY", 1) == 1 else 0
    var n_out = sig_istft_n_out(lens.nperseg, nseg, step, crop)
    var job = _Job()
    var zk = job.own32(_f32_words(c, 0))
    var yk = job.zeros32(lines * n_out)
    var at = job.program(SIG_OP_ISTFT, job.addr32(zk), job.addr32(yk), lines, 1, nfreq, n_out, nseg)
    job.window(at, 22, win, WS_ISTFT_PSD if c.word("DENSITY", 0) == 1 else WS_ISTFT_SPECTRUM, c.real("FS", 1.0))
    job.set(at, 12, lens.nperseg)
    job.set(at, 13, step)
    job.set(at, 14, lens.nfft)
    job.set(at, 20, crop)
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(yk, lines * n_out))
    return out^


# ---------------------------------------------------------------- wavelets


def _wave_tables(mut job: _Job, f: WaveletFilters, dec: Bool) -> Int:
    """The filters as float32 tables (lo at the returned index, hi the next one)."""
    var lo: Int
    if dec:
        lo = job.own32(_f32(f.dec_lo))
        _ = job.own32(_f32(f.dec_hi))
    else:
        lo = job.own32(_f32(f.rec_lo))
        _ = job.own32(_f32(f.rec_hi))
    return lo


def _dwt_program(mut job: _Job, tab: Int, x: Int, n: Int, g: _Geo, flen: Int, mode: Int, mut ca: Int, mut cd: Int) -> Int:
    """The door's `_dwt_level`: one dwt program from the array at `x`; cA and cD new buffers; returns n_out."""
    var n_out = (n + flen - 1) // 2
    ca = job.zeros32(g.total(n_out))
    cd = job.zeros32(g.total(n_out))
    var at = job.program(SIG_OP_DWT, x, job.addr32(ca), g.outer, g.inner, n, n_out, flen)
    job.set(at, 3, job.addr32(tab))
    job.set(at, 4, job.addr32(tab + 1))
    job.set(at, 6, job.addr32(cd))
    job.set(at, 12, mode)
    return n_out


def _idwt_program(mut job: _Job, tab: Int, a: Int, na: Int, d: Int, n: Int, g: _Geo, flen: Int, keep: Int) -> Int:
    """The door's `_idwt_level`: cA at `a` (na words on the axis), cD at `d` (n); the first `keep` outputs."""
    var y = job.zeros32(g.total(keep))
    var at = job.program(SIG_OP_IDWT, a, job.addr32(y), g.outer, g.inner, n, keep, flen)
    job.set(at, 3, job.addr32(tab))
    job.set(at, 4, job.addr32(tab + 1))
    job.set(at, 5, d)
    job.set(at, 13, na)
    return y


def _wavelet_filters(c: OracleCase) raises -> List[List[Float64]]:
    var f = WaveletFilters(c.word("WAVELET", 1))
    var out = List[List[Float64]]()
    out.append(f.dec_lo.copy())
    out.append(f.dec_hi.copy())
    out.append(f.rec_lo.copy())
    out.append(f.rec_hi.copy())
    return out^


def _dwt(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var f = WaveletFilters(c.word("WAVELET", 1))
    var job = _Job()
    var tab = _wave_tables(job, f, True)
    var xk = job.own32(_f32_words(c, 0))
    var ca = 0
    var cd = 0
    var n_out = _dwt_program(job, tab, job.addr32(xk), g.n, g, len(f.dec_lo), _mode(c.word("MODE", 2)), ca, cd)
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(ca, g.total(n_out)))
    out.append(job.out32(cd, g.total(n_out)))
    return out^


def _idwt(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var f = WaveletFilters(c.word("WAVELET", 1))
    var flen = len(f.rec_lo)
    var has_a = c.word("HAS_A", 1) == 1
    var has_d = c.word("HAS_D", 1) == 1
    var job = _Job()
    var tab = _wave_tables(job, f, False)
    var ak: Int
    var dk: Int
    if has_a:
        ak = job.own32(_f32_words(c, 0))
    else:
        ak = job.zeros32(g.total(g.n))
    if has_d:
        dk = job.own32(_f32_words(c, 1 if has_a else 0))
    else:
        dk = job.zeros32(g.total(g.n))
    var full = 2 * g.n - flen + 2
    if full < 1:
        raise Error("ValueError: mojolearn.signal.idwt: the coefficients are shorter than the filter")
    var y = _idwt_program(job, tab, job.addr32(ak), g.n, job.addr32(dk), g.n, g, flen, full)
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(y, g.total(full)))
    return out^


def _wavedec(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var f = WaveletFilters(c.word("WAVELET", 1))
    var flen = len(f.dec_lo)
    var mode = _mode(c.word("MODE", 2))
    var level = dwt_max_level(g.n, flen)
    if c.word("LEVEL", -1) >= 0:
        level = c.word("LEVEL", -1)
    var job = _Job()
    var tab = _wave_tables(job, f, True)
    var approx = job.own32(_f32_words(c, 0))
    var n = g.n
    var details = List[Int]()
    var lengths = List[Int]()
    for _ in range(level):  # driver-loop: over the levels
        var ca = 0
        var cd = 0
        n = _dwt_program(job, tab, job.addr32(approx), n, g, flen, mode, ca, cd)
        details.append(cd)
        lengths.append(n)
        approx = ca
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(approx, g.total(n)))
    for i in range(len(details) - 1, -1, -1):  # driver-loop: the details, coarsest first
        out.append(job.out32(details[i], g.total(lengths[i])))
    return out^


def _waverec(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var f = WaveletFilters(c.word("WAVELET", 1))
    var flen = len(f.rec_lo)
    var count = c.word("COEFS", 1)
    var job = _Job()
    var tab = _wave_tables(job, f, False)
    var a = job.own32(_f32_words(c, 0))
    var a_len = len(c.ins[0].words) // (g.outer * g.inner)
    var full = a_len
    for i in range(1, count):  # driver-loop: over the levels, coarsest first
        var d = job.own32(_f32_words(c, i))
        var d_len = len(c.ins[i].words) // (g.outer * g.inner)
        if a_len != d_len and a_len != d_len + 1:
            raise Error("ValueError: coefficient shape mismatch")
        full = 2 * d_len - flen + 2
        a = _idwt_program(job, tab, job.addr32(a), a_len, job.addr32(d), d_len, g, flen, full)
        a_len = full
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(a, g.total(full)))
    return out^


def _wavelet_packet(c: OracleCase) raises -> List[List[Float64]]:
    """The door's `_wp_decompose` (every node to maxlevel, natural order), then `_wp_reconstruct` (sibling pairs
    bottom up, each parent cropped to its level's length)."""
    var g = _Geo(c)
    var f = WaveletFilters(c.word("WAVELET", 1))
    var flen = len(f.dec_lo)
    var mode = _mode(c.word("MODE", 2))
    var maxlevel = dwt_max_level(g.n, flen)
    if c.word("MAXLEVEL", -1) >= 0:
        maxlevel = c.word("MAXLEVEL", -1)
    var job = _Job()
    var dec = _wave_tables(job, f, True)
    var rec = _wave_tables(job, f, False)
    var nodes = List[Int]()
    nodes.append(job.own32(_f32_words(c, 0)))
    var lengths = List[Int]()
    lengths.append(g.n)
    var n = g.n
    for _ in range(maxlevel):  # driver-loop: over the levels
        var nxt = List[Int]()
        var n_out = n
        for i in range(len(nodes)):  # driver-loop: over the level's nodes, natural order
            var ca = 0
            var cd = 0
            n_out = _dwt_program(job, dec, job.addr32(nodes[i]), n, g, flen, mode, ca, cd)
            nxt.append(ca)
            nxt.append(cd)
        nodes = nxt^
        n = n_out
        lengths.append(n)
    var leaves = nodes.copy()
    var dims = n
    for lv in range(maxlevel, 0, -1):  # driver-loop: over the levels, bottom up
        var parent_len = lengths[lv - 1]
        var ups = List[Int]()
        var keep = min(parent_len, 2 * dims - flen + 2)
        for i in range(len(nodes) // 2):  # driver-loop: over the level's sibling pairs
            ups.append(_idwt_program(job, rec, job.addr32(nodes[2 * i]), dims, job.addr32(nodes[2 * i + 1]), dims, g,
                                     flen, keep))
        dims = keep
        nodes = ups^
    job.run()
    var out = List[List[Float64]]()
    for i in range(len(leaves)):  # driver-loop: over the leaves
        out.append(job.out32(leaves[i], g.total(n)))
    out.append(job.out32(nodes[0], g.total(dims)))
    return out^


def _cwt(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var scales = _wide(c, 1)
    var period = c.real("PERIOD", 1.0)
    var tables = CwtTables(c.word("KIND", 1), c.word("PRECISION", CWT_PRECISION))  # pywt.cwt's default 12
    var central = wavelet_central(tables.psi)
    var per = g.total(g.n)
    var job = _Job()
    var xk = job.own32(_f32_words(c, 0))
    var yk = job.zeros32(per * len(scales))
    var taps = List[Int]()
    for si in range(len(scales)):  # driver-loop: over the scales
        var t = cwt_taps(tables, scales[si])
        if len(t) < 2:
            raise Error("ValueError: Selected scale of " + String(scales[si]) + " too small.")
        taps.append(job.own32(_f32(t)))
    var freqs = List[Float64]()
    for si in range(len(scales)):  # driver-loop: over the scales
        var m = len(job.f32[taps[si]])
        var at = job.program(SIG_OP_CWT, job.addr32(xk), job.addr32(yk) + 4 * per * si, g.outer, g.inner, g.n, g.n, m)
        job.set(at, 3, job.addr32(taps[si]))
        job.set(at, 12, (m - 2) // 2)
        job.set_f32(at, 18, -sqrt64(scales[si]))
        freqs.append(central / scales[si] / period)
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(yk, per * len(scales)))
    out.append(freqs^)
    return out^


# ---------------------------------------------------------------- change points


def _cusum(c: OracleCase) raises -> List[List[Float64]]:
    var g = _Geo(c)
    var job = _Job()
    var xk = job.own32(_f32_words(c, 0))
    var pk = job.zeros32(g.total(g.n))
    var nk = job.zeros32(g.total(g.n))
    var at = job.program(SIG_OP_CUSUM, job.addr32(xk), job.addr32(pk), g.outer, g.inner, g.n, g.n, 1)
    job.set(at, 6, job.addr32(nk))
    job.words[at + 18] = Int64(Int(bitcast[DType.uint32](Float32(c.real("TARGET", 0.0)))))
    job.words[at + 19] = Int64(Int(bitcast[DType.uint32](Float32(c.real("K", 0.0)))))
    job.run()
    var out = List[List[Float64]]()
    out.append(job.out32(pk, g.total(g.n)))
    out.append(job.out32(nk, g.total(g.n)))
    return out^


def _pelt(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var d = c.word("D", 1)
    var min_size = c.word("MIN_SIZE", 2)
    var jump = c.word("JUMP", 5)
    var pen = c.real("PEN", 0.0)
    if min_size < 1 or jump < 1:
        raise Error("ValueError: mojolearn.signal.Pelt: min_size and jump must be positive integers")
    if not (pen >= Float64(0)):
        raise Error("ValueError: mojolearn.signal.Pelt.predict: pen must be a non-negative number")
    if n < min_size:
        raise Error("ValueError: mojolearn.signal.Pelt: the signal has fewer samples than min_size")
    var job = _Job()
    var xk = job.own64(_wide(c, 0))
    var ok = job.zeros_i64(n + 1)
    var at = job.program(SIG_OP_PELT, job.addr64(xk), job.addr_i64(ok), 1, 1, n, n, d)
    job.set(at, 12, min_size)
    job.set(at, 13, jump)
    job.set_f64(at, 19, pen)
    job.run()
    var count = Int(job.i64[ok][0])
    var v = List[Float64]()
    v.append(Float64(count))
    for i in range(count):  # driver-loop: over the breakpoints
        v.append(Float64(Int(job.i64[ok][1 + i])))
    var out = List[List[Float64]]()
    out.append(v^)
    return out^


def _bocpd(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var lam = c.real("LAM", 250.0)
    var alpha = c.real("ALPHA", 0.1)
    var beta = c.real("BETA", 0.01)
    var kappa = c.real("KAPPA", 1.0)
    if not (lam >= Float64(1)) or not (alpha > Float64(0)) or not (beta > Float64(0)) or not (kappa > Float64(0)):
        raise Error("ValueError: mojolearn.signal.online_changepoint_detection: lam must be at least 1 and alpha, "
                    + "beta, kappa positive")
    var job = _Job()
    var xk = job.own64(_wide(c, 0))
    var rk = job.own64(List[Float64](length=(n + 1) * (n + 1), fill=0.0))
    var mk = job.zeros_i64(n + 1)
    var at = job.program(SIG_OP_BOCPD, job.addr64(xk), job.addr64(rk), 1, 1, n, n, 1)
    job.set(at, 6, job.addr_i64(mk))
    job.set_f64(at, 19, lam)
    job.set_f64(at, 20, alpha)
    job.set_f64(at, 21, beta)
    job.set_f64(at, 22, kappa)
    job.set_f64(at, 23, c.real("MU", 0.0))
    job.run()
    var maxes = List[Float64]()
    for i in range(n + 1):  # driver-loop: over the MAP run lengths
        maxes.append(Float64(Int(job.i64[mk][i])))
    var out = List[List[Float64]]()
    out.append(job.out64(rk, (n + 1) * (n + 1)))
    out.append(maxes^)
    return out^


# ---------------------------------------------------------------- the files


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "SIG_LFILTER":
        return _lfilter(c)
    if c.op == "SIG_SOSFILT":
        return _sosfilt(c)
    if c.op == "SIG_FILTFILT":
        return _filtfilt(c)
    if c.op == "SIG_SOSFILTFILT":
        return _sosfiltfilt(c)
    if c.op == "SIG_UPFIRDN":
        return _upfirdn(c)
    if c.op == "SIG_RESAMPLE_POLY":
        return _resample_poly(c)
    if c.op == "SIG_GET_WINDOW":
        return _get_window(c)
    if c.op == "SIG_FIRWIN":
        return _firwin(c)
    if c.op == "SIG_IIR":
        return _iir(c)
    if c.op == "SIG_LFILTER_ZI":
        return _lfilter_zi(c)
    if c.op == "SIG_SOSFILT_ZI":
        return _sosfilt_zi(c)
    if c.op == "SIG_WELCH":
        return _welch(c)
    if c.op == "SIG_PERIODOGRAM":
        return _periodogram(c)
    if c.op == "SIG_STFT":
        return _stft(c)
    if c.op == "SIG_SPECTROGRAM":
        return _spectrogram(c)
    if c.op == "SIG_CSD":
        return _csd(c)
    if c.op == "SIG_ISTFT":
        return _istft(c)
    if c.op == "SIG_WAVELET_FILTERS":
        return _wavelet_filters(c)
    if c.op == "SIG_DWT":
        return _dwt(c)
    if c.op == "SIG_IDWT":
        return _idwt(c)
    if c.op == "SIG_WAVEDEC":
        return _wavedec(c)
    if c.op == "SIG_WAVEREC":
        return _waverec(c)
    if c.op == "SIG_WAVELET_PACKET":
        return _wavelet_packet(c)
    if c.op == "SIG_CWT":
        return _cwt(c)
    if c.op == "SIG_CUSUM":
        return _cusum(c)
    if c.op == "SIG_PELT":
        return _pelt(c)
    if c.op == "SIG_BOCPD":
        return _bocpd(c)
    raise Error("unknown signal operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) != len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _signal_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("signal")
    var fx = oracle_read(paths[unit], "signal")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a program over its lines)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_signal_oracle() raises:
    var n = len(oracle_index("signal"))
    require(n == SIGNAL_ORACLE_FILES, "src/checks/oracle_fixtures/signal/INDEX lists " + String(n) + " files, expected "
            + String(SIGNAL_ORACLE_FILES) + " (one per public function, and the wavelets' filters)")
    check_cases("signal oracle", n, _signal_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
