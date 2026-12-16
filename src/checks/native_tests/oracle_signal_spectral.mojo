# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The spectral estimators against their pinned reference fixtures (lane new-signal, 2026-12-06; audit-new-signal):
dpss (SciPy), psd_array_multitaper (MNE), multitaper_ftest (Thomson's statistic in numpy over SciPy's tapers),
lombscargle (SciPy), lombscargle_model and lombscargle_false_alarm_probability (astropy).

The files are checks/oracle_fixtures/signal_spectral/*.oracle, written once, offline, by
tools/oracle/gen_signal_spectral.py (RUN OWED: the orchestrator runs it once with --write and commits the files; its
docstring gives the words). Each case is decoded by the entry's own functions (signal/spectral_entry.mojo
`spectral_*_decode`: the C path's refusals and layout) from request spans built here, run by the host column's
runners (the CPU column of the C library), and every output compared with the case's tolerance and reason. The
files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_signal_spectral.mojo
"""
from std.memory import bitcast
from std.math import inf, nan
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from signal.design_words import DW
from signal.spectral_entry import (
    SpectralWords, spectral_dpss_decode, spectral_mt_decode, spectral_mt_finish, spectral_ls_decode,
    SPECTRAL_OP_MULTITAPER, SPECTRAL_OP_FTEST, SPECTRAL_OP_LOMBSCARGLE, SPECTRAL_OP_LS_MODEL, SPECTRAL_OP_LS_FAP,
    SIGNAL_SPECTRAL_ADDRESSES, SIGNAL_SPECTRAL_INTS, SIGNAL_SPECTRAL_FLOATS, DPSS_WORD_NONE,
)
from signal.host.dpss_host import dpss_host
from signal.host.mt_host import mt_run_host
from signal.host.ls_host import ls_run_host
from signal.multitaper import MT_OUTPUT_COMPLEX

#: one file per public function (the F-test's reference is Thomson's statistic written out in numpy:
#: tools/oracle/gen_signal_spectral.py `thomson_ftest`)
comptime SPECTRAL_ORACLE_FILES = 6


struct _Req(Movable):
    """The request spans of one call."""
    var a: List[Int]
    var q: List[Int]
    var f: List[Float64]

    def __init__(out self):
        self.a = List[Int](length=SIGNAL_SPECTRAL_ADDRESSES, fill=0)
        self.q = List[Int](length=SIGNAL_SPECTRAL_INTS, fill=0)
        self.f = List[Float64](length=SIGNAL_SPECTRAL_FLOATS, fill=0.0)

    def words(self) -> SpectralWords:
        return SpectralWords(Int(self.a.unsafe_ptr()), Int(self.q.unsafe_ptr()), Int(self.f.unsafe_ptr()))


def _addr(values: List[Float64]) -> Int:
    return Int(values.unsafe_ptr())


def _first(values: List[Float64], n: Int) -> List[Float64]:
    var out = List[Float64](length=n, fill=0.0)
    for i in range(n):  # driver-loop: over one output's cells (a copy for the comparison)
        out[i] = values[i]
    return out^


def _dpss(c: OracleCase) raises -> List[List[Float64]]:
    var r = _Req()
    var m = c.word("M", 0)
    var kmax = c.word("KMAX", DPSS_WORD_NONE)
    var k = kmax if kmax > 0 else 1
    var win = List[Float64](length=max(k * max(m, 0), 1), fill=0.0)
    var rat = List[Float64](length=max(k, 1), fill=0.0)
    r.q[0] = m
    r.q[1] = kmax
    r.q[2] = c.word("SYM", 1)
    r.q[3] = c.word("NORM", DPSS_WORD_NONE)
    r.q[4] = c.word("RATIOS", 0)
    r.q[5] = len(win)
    r.q[6] = len(rat)
    r.f[0] = c.real("NW", 0.0)
    r.a[0] = _addr(win)
    r.a[1] = _addr(rat)
    var d = spectral_dpss_decode(r.words())
    dpss_host(d.m, d.nw, d.kmax, d.norm, d.sym, d.ratios, DW(unsafe_from_address=d.dst),
              DW(unsafe_from_address=d.rdst if d.ratios else d.dst))
    # lane native-fix (2026-12-08): the request named after the decode reads its words by address (`r.words()` was
    # its last named use, so the decoders read freed spans: 'alloc failed: returned a null pointer', rc 132 at
    # de88929710); the same in _multitaper and _lomb
    _ = r^
    var out = List[List[Float64]]()
    out.append(_first(win, k * m))
    out.append(_first(rat, k))
    return out^


def _f32_first(values: List[Float32], n: Int) -> List[Float64]:
    var e32 = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # driver-loop: over one output's cells (a copy for the comparison)
        e32[i] = values[i]
    return widen(e32)


def _multitaper(c: OracleCase, op: Int) raises -> List[List[Float64]]:
    """psd_array_multitaper (op MULTITAPER: the estimate, the freqs) or multitaper_ftest (op FTEST: the F
    statistics, the amplitudes' (re, im) pairs, the freqs)."""
    var r = _Req()
    var s = c.word("S", 1)
    var t = c.word("T", 1)
    var x = c.ins[0].words.copy()
    var keep = t // 2 + 1
    var est = List[Float32](length=max(2 * s * t * keep, 1), fill=Float32(0))
    var freqs = List[Float64](length=keep, fill=0.0)
    var weights = List[Float64](length=max(t, 1), fill=0.0)
    var amp = List[Float32](length=max(2 * s * keep, 1), fill=Float32(0))
    var sizes = List[Int64](length=2, fill=0)
    var ftest = op == SPECTRAL_OP_FTEST
    r.q[0] = s
    r.q[1] = t
    r.q[2] = c.word("ADAPTIVE", 0)
    r.q[3] = c.word("LOW_BIAS", 1)
    r.q[4] = c.word("NORMALIZATION", 0)
    r.q[5] = c.word("OUTPUT", 0)
    r.q[6] = c.word("REMOVE_DC", 1)
    r.q[7] = c.word("MAX_ITER", 150 if not ftest else 1)
    r.q[9] = len(est)
    r.q[10] = len(freqs)
    r.q[11] = len(amp) if ftest else len(weights)
    r.f[0] = c.real("SFREQ", 1.0)
    r.f[1] = c.real("FMIN", 0.0)
    r.f[2] = c.real("FMAX", inf[DType.float64]())
    r.f[3] = c.real("BW", nan[DType.float64]())
    # lane AUDIT-W2-CORE: bandwidth's None is its none_flag_word int 8 (signal_spectral.json), as the entry reads it
    r.q[8] = 0 if r.f[3] != r.f[3] else 1
    r.a[0] = Int(x.unsafe_ptr())
    r.a[1] = Int(est.unsafe_ptr())
    r.a[2] = _addr(freqs)
    r.a[3] = Int(amp.unsafe_ptr()) if ftest else _addr(weights)
    r.a[4] = Int(sizes.unsafe_ptr())
    var w = r.words()
    var req = spectral_mt_decode(op, w)
    mt_run_host(req)
    var result = List[Int](length=1, fill=0)
    spectral_mt_finish(req, w, Int(result.unsafe_ptr()))
    _ = len(result)  # lane native-fix: named after the finish writes it by address
    _ = len(r.a) + len(r.q) + len(r.f)  # the request's spans outlive the decode and the finish that read them
    _ = len(amp)
    var nf = Int(sizes[0])
    var kk = Int(sizes[1])
    var out = List[List[Float64]]()
    if ftest:
        out.append(_f32_first(est, s * nf))
        out.append(_f32_first(amp, 2 * s * nf))
    else:
        out.append(_f32_first(est, s * nf * (2 * kk if r.q[5] == MT_OUTPUT_COMPLEX else 1)))
    out.append(_first(freqs, nf))
    _ = x^
    _ = weights^
    return out^


def _lomb(c: OracleCase, op: Int) raises -> List[List[Float64]]:
    var r = _Req()
    var n = c.word("N", 0)
    var x = c.ins[0].wide.copy()
    var has_w = c.word("HAS_W", c.word("HAS_DY", 0)) != 0
    var out_n: Int
    var y = List[Float64]()
    var third = List[Float64]()
    var weights = List[Float64]()
    r.q[0] = n
    r.q[5] = c.word("UNIT", 0)
    if op == SPECTRAL_OP_LS_FAP:
        third = c.ins[1].wide.copy()
        weights = c.ins[2].wide.copy()
        out_n = c.word("P", 0)
        r.q[1] = out_n
        r.q[7] = c.word("METHOD", 0)
        r.f[0] = c.real("FMAX", 1.0)
    else:
        y = c.ins[1].wide.copy()
        third = c.ins[2].wide.copy()
        weights = c.ins[3].wide.copy()
        r.q[2] = c.word("PRECENTER", 0)
        r.q[4] = c.word("FLOATING", 0)
        if op == SPECTRAL_OP_LOMBSCARGLE:
            r.q[1] = c.word("F", 0)
            r.q[3] = c.word("NORMALIZE", 0)
            out_n = r.q[1] * (2 if r.q[3] == 2 else 1)
        else:
            r.q[1] = c.word("M", 0)
            r.f[0] = c.real("FREQ", 0.0)
            out_n = r.q[1]
    var dst = List[Float64](length=max(out_n, 1), fill=0.0)
    r.q[6] = out_n
    r.a[0] = _addr(x)
    r.a[1] = _addr(y) if len(y) > 0 else 0
    r.a[2] = _addr(third)
    r.a[3] = _addr(weights) if has_w else 0
    r.a[4] = _addr(dst)
    ls_run_host(spectral_ls_decode(op, r.words()))
    _ = r^  # lane native-fix: the request's spans outlive the decode that reads them
    var out = List[List[Float64]]()
    out.append(_first(dst, out_n))
    _ = x^
    _ = y^
    _ = third^
    _ = weights^
    return out^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        if c.op == "DPSS":
            results = _dpss(c)
        elif c.op == "MULTITAPER":
            results = _multitaper(c, SPECTRAL_OP_MULTITAPER)
        elif c.op == "FTEST":
            results = _multitaper(c, SPECTRAL_OP_FTEST)
        elif c.op == "LOMBSCARGLE":
            results = _lomb(c, SPECTRAL_OP_LOMBSCARGLE)
        elif c.op == "MODEL":
            results = _lomb(c, SPECTRAL_OP_LS_MODEL)
        elif c.op == "FAP":
            results = _lomb(c, SPECTRAL_OP_LS_FAP)
        else:
            raise Error(c.label() + ": unknown op " + c.op)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    # a dpss case without return_ratios keeps one slot (the windows)
    var slots = min(len(c.outs), len(results))
    for o in range(slots):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _spectral_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("signal_spectral")
    var fx = oracle_read(paths[unit], "signal_spectral")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_signal_spectral_oracle() raises:
    var n = len(oracle_index("signal_spectral"))
    require(n == SPECTRAL_ORACLE_FILES, "src/checks/oracle_fixtures/signal_spectral/INDEX lists " + String(n)
            + " files, expected " + String(SPECTRAL_ORACLE_FILES))
    check_cases("signal spectral oracle", n, _spectral_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
