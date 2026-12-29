# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LENGTHS AND NAMES A SIGNAL FUNCTION DECIDES BEFORE IT READS A SAMPLE, WITH NO IMPORT BUT core/gcd.mojo (w917a: moved
here whole, the statements unchanged, from signal/sig_decide.mojo (the lengths of the filters, the resampling and the
segments), signal/sig_body.mojo (the extension codes, the lengths of a wavelet transform), signal/wavelets.mojo (the
wavelets' names, the levels) and signal/signal_schema.mojo (the names of the wavelet modes)). Those modules import the names
back, so their importers find them where they were.

WHO READS IT: signal's entry (signal/fn_entry.mojo, through those modules) and the derivative rules of the signal functions
(autograd/function_rules_signal2.mojo), whose programs hold the extents of the forward they differentiate and must take them
from the forward's own decision. The rules are compiled in another library than signal's bodies: this leaf is what the two
share, so that library compiles no filter, transform or wavelet table, and a change of one does not rebuild it.

TWO COPIES in one process are safe: whole numbers and texts in, whole numbers out. State: none. No sample and no
floating-point number is read here. Once per call or per bound rule. Unsafe memory operations: none.

    sig_output_len       scipy.signal._upfirdn._output_len
    sig_pad_edge         scipy's _validate_pad (filtfilt / sosfiltfilt): the extension length, its refusals
    sig_resample_cut     resample_poly's reduced rates, leading zeros and dropped outputs, from the number of taps
    sig_seg_nperseg      welch / csd / stft / spectrogram's nperseg for a window given by name
    sig_seg_finish       their noverlap and nfft defaults and refusals
    sig_stft_geometry    stft's boundary extension, padded length and segment count
    sig_istft_lengths    istft's nperseg / nfft / noverlap defaults and refusals
    wavelet_order        the vanishing moments of a discrete wavelet's name
    wave_mode_code       the extension a wavelet mode's name asks for
    dwt_length, idwt_length, dwt_max_level   the lengths and levels of a wavelet transform"""

# ---------------------------------------------------------------- the extension of a filtered signal (scipy's padtype)

comptime PAD_NONE = 0
comptime PAD_ODD = 1
comptime PAD_EVEN = 2
comptime PAD_CONSTANT = 3
#: stft's boundary='zeros': zeros on both sides (not a filtfilt padtype)
comptime PAD_ZEROS = 4


def sig_output_len(len_h: Int, in_len: Int, up: Int, down: Int) -> Int:
    """scipy.signal._upfirdn._output_len: ceil(((in_len - 1) up + len_h) / down) in integers. Lane oracle-3,
    2026-12-05: was the length of the filter padded to a multiple of `up` (SciPy before 1.4), one or more outputs
    too many when len_h is not a multiple of up (upfirdn([1], x, 3) gave 3 len(x) words, SciPy 3 len(x) - 2)."""
    return ((in_len - 1) * up + len_h - 1) // down + 1


def sig_pad_edge(padtype: Int, has_padlen: Bool, padlen: Int, ntaps: Int, n: Int, fname: String) raises -> Int:
    """scipy's _validate_pad: no padding for padtype None, else padlen (default 3 ntaps), below the length."""
    if padtype == PAD_NONE:
        return 0
    var edge = 3 * ntaps
    if has_padlen:
        edge = padlen
        if edge < 0:
            raise Error("ValueError: mojolearn.signal." + fname + ": padlen must be non-negative, got " + String(edge))
    if n <= edge:
        raise Error("ValueError: The length of the input vector x must be greater than padlen, which is "
                    + String(edge) + ".")
    return edge


# ---------------------------------------------------------------- resampling

from core.gcd import gcd_int as sig_gcd  # the one import: itself a leaf without imports


def sig_resample_identity(up: Int, down: Int) -> Bool:
    """True when up / down reduce to 1 / 1 (scipy returns a copy before reading the window)."""
    var g = sig_gcd(up, down)
    return up // g == 1 and down // g == 1


@fieldwise_init
struct SigCut(ImplicitlyCopyable, Movable):
    """Where resample_poly's filter stands: the reduced rates, the output length, the leading zero taps, the outputs
    dropped."""

    var up: Int
    var down: Int
    var n_out: Int
    var pre: Int
    var r: Int


def sig_resample_cut(up_in: Int, down_in: Int, n_in: Int, taps: Int) -> SigCut:
    """scipy's sequence for a filter of `taps` values: up and down (each at least 1) reduced by their gcd; half_len = (taps
    - 1) // 2; n_pre_pad = down - half_len mod down leading zero taps; the first (half_len + n_pre_pad) // down outputs
    dropped; ceil(n up / down) outputs kept. Rates that reduce to 1 / 1 read no filter: nothing before, nothing dropped."""
    var g = sig_gcd(up_in, down_in)
    var up = up_in // g
    var down = down_in // g
    var n_out = n_in * up
    n_out = n_out // down + (1 if n_out % down != 0 else 0)
    if up == 1 and down == 1:
        return SigCut(up, down, n_out, 0, 0)
    var half_len = (taps - 1) // 2
    var pre = down - half_len % down
    return SigCut(up, down, n_out, pre, (half_len + pre) // down)


# ---------------------------------------------------------------- the segments of the spectral functions

@fieldwise_init
struct SigSeg(ImplicitlyCopyable, Movable):
    """welch / csd / stft / spectrogram / istft segment lengths."""

    var nperseg: Int
    var noverlap: Int
    var nfft: Int


def sig_seg_nperseg(has_nperseg: Bool, nperseg: Int, n: Int) raises -> Int:
    """nperseg for a window given by name: the given one (default 256), at most the signal's length."""
    var out = 256 if not has_nperseg else nperseg
    if out < 1:
        raise Error("ValueError: nperseg must be a positive integer")
    if out > n:
        out = n
    return out


def sig_seg_finish(nperseg: Int, has_noverlap: Bool, noverlap: Int, has_nfft: Bool, nfft: Int, overlap_div: Int,
                   fname: String) raises -> SigSeg:
    """noverlap (default nperseg // overlap_div: 2 for welch, csd and stft, 8 for spectrogram) and nfft (default
    nperseg), with scipy's refusals."""
    var ov = nperseg // overlap_div if not has_noverlap else noverlap
    if ov >= nperseg:
        raise Error("ValueError: noverlap must be less than nperseg.")
    if ov < 0:
        raise Error("ValueError: mojolearn.signal." + fname + ": noverlap must be non-negative")
    var nf = nperseg if not has_nfft else nfft
    if nf < nperseg:
        raise Error("ValueError: nfft must be greater than or equal to nperseg.")
    return SigSeg(nperseg, ov, nf)


@fieldwise_init
struct SigStft(ImplicitlyCopyable, Movable):
    """stft's geometry: the extension per side, the extended and padded length, the segment count."""

    var edge: Int
    var n_tot: Int
    var nseg: Int


def sig_stft_geometry(n: Int, nperseg: Int, noverlap: Int, padtype: Int, padded: Bool) -> SigStft:
    """scipy's stft: nperseg // 2 samples of extension per side unless boundary is None, then zeros up to a whole
    number of steps when padded."""
    var step = nperseg - noverlap
    var edge = nperseg // 2 if padtype != PAD_NONE else 0
    var n_tot = n + 2 * edge
    if padded:
        var r = (nperseg - n_tot) % step
        if r < 0:
            r += step
        n_tot += r % nperseg
    return SigStft(edge, n_tot, (n_tot - noverlap) // step)


def sig_istft_lengths(nfreq: Int, has_nperseg: Bool, nperseg: Int, has_nfft: Bool, nfft: Int, has_noverlap: Bool,
                      noverlap: Int, onesided: Bool = True) raises -> SigSeg:
    """istft's nperseg (default n_default = 2 (nfreq - 1), or nfreq for a two-sided input: lane w671, SciPy's
    `input_onesided=False`), nfft and noverlap (default nperseg // 2), with scipy's refusals, in the door's order.
    nfft's default is scipy's: for a one-sided input nperseg when nperseg is n_default + 1 (an odd segment, no FFT
    padding), else n_default, the FFT length the STFT was made with (scipy/signal/_spectral_py.py istft :1816-1839).
    BUG FIXED (lane oracle-G4, 2026-12-04, found reading scipy.signal.istft against the door): the default was
    nperseg, so an STFT made with nfft > nperseg (zero-padded segments) was inverted with the wrong irfft length
    unless nfft was passed again; checks/oracle_fixtures/signal/istft.oracle case `nfft_default_from_bins`."""
    var n_default = 2 * (nfreq - 1) if onesided else nfreq
    var np = n_default if not has_nperseg else nperseg
    if np < 1:
        raise Error("ValueError: nperseg must be a positive integer")
    var nf = (np if (onesided and np == n_default + 1) else n_default) if not has_nfft else nfft
    if nf < np:
        raise Error("ValueError: nfft must be greater than or equal to nperseg.")
    var ov = np // 2 if not has_noverlap else noverlap
    if ov >= np or ov < 0:
        raise Error("ValueError: noverlap must be less than nperseg.")
    return SigSeg(np, ov, nf)


# ---------------------------------------------------------------- the discrete wavelet transforms (pywt's names)

comptime SIG_EXT_ZERO = 0
comptime SIG_EXT_CONSTANT = 1
comptime SIG_EXT_SYMMETRIC = 2
comptime SIG_EXT_REFLECT = 3
comptime SIG_EXT_PERIODIC = 4
comptime SIG_EXT_ANTISYMMETRIC = 5
#: the modes of the second body (lane w768a; signal/sig_body.mojo `wave_more`): pywt's smooth (sp1), antireflect and
#: periodization (per)
comptime SIG_EXT_SMOOTH = 6
comptime SIG_EXT_ANTIREFLECT = 7
comptime SIG_EXT_PERIODIZATION = 8


def wave_mode_code(name: String) -> Int:
    """The SIG_EXT_* code of pywt's mode name or short name (lower case); -1 for an unknown one."""
    if name == "zero" or name == "zpd":
        return SIG_EXT_ZERO
    if name == "constant" or name == "cpd":
        return SIG_EXT_CONSTANT
    if name == "symmetric" or name == "sym":
        return SIG_EXT_SYMMETRIC
    if name == "reflect":
        return SIG_EXT_REFLECT
    if name == "periodic" or name == "ppd":
        return SIG_EXT_PERIODIC
    if name == "antisymmetric":
        return SIG_EXT_ANTISYMMETRIC
    if name == "smooth" or name == "sp1":
        return SIG_EXT_SMOOTH
    if name == "antireflect":
        return SIG_EXT_ANTIREFLECT
    if name == "periodization" or name == "per":
        return SIG_EXT_PERIODIZATION
    return -1


@always_inline
def dwt_length(n: Int, flen: Int, mode: Int) -> Int:
    """The outputs of one dwt of n samples (pywt.dwt_coeff_len)."""
    if mode == SIG_EXT_PERIODIZATION:
        return (n + 1) // 2
    return (n + flen - 1) // 2


@always_inline
def idwt_length(n: Int, flen: Int, mode: Int) -> Int:
    """The samples of one idwt of n coefficients (pywt.idwt)."""
    if mode == SIG_EXT_PERIODIZATION:
        return 2 * n
    return 2 * n - flen + 2


def dwt_max_level(data_len: Int, filter_len: Int) -> Int:
    """pywt.dwt_max_level: the largest L with (filter_len - 1) 2^L <= data_len (0 when none)."""
    if filter_len <= 1 or data_len < filter_len - 1:
        return 0
    var level = 0
    while (filter_len - 1) * (1 << (level + 1)) <= data_len:  # driver-loop: over the levels
        level += 1
    return level


#: the codes of the families after the Daubechies one (a dbN's code is N): the family's start plus the wavelet's number,
#: a biorthogonal one's the place of its pair in `bior_moments`
comptime WAVE_SYM = 100
comptime WAVE_COIF = 200
comptime WAVE_BIOR = 300
comptime WAVE_RBIO = 400
comptime WAVE_DMEY = 500
comptime _BIOR_PAIRS = 15


def bior_moments(which: Int) -> Tuple[Int, Int]:
    """The vanishing moments (reconstruction, decomposition) of pywt's biorthogonal pair number `which`: 1.1, 1.3, 1.5,
    2.2, 2.4, 2.6, 2.8, 3.1, 3.3, 3.5, 3.7, 3.9, 4.4, 5.5, 6.8."""
    if which < 3:
        return (1, 2 * which + 1)
    if which < 7:
        return (2, 2 * which - 4)
    if which < 12:
        return (3, 2 * which - 13)
    if which < 14:
        return (which - 8, which - 8)
    return (6, 8)


def wavelet_order(name: String) -> Int:
    """The code of a discrete wavelet's name (pywt.wavelist(kind='discrete')): haar and db1 .. db38 the vanishing moments,
    sym2 and sym3 db2's and db3's (the same filters), sym4 .. sym20, coif1 .. coif17, bior and rbio the family's start and
    their number; 0 for "dmey", which is refused by name; -1 for an unknown name."""
    if name == "haar":
        return 1
    var number = _numbered(name, "db", 38)
    if number > 0:
        return number
    number = _numbered(name, "sym", 20)
    if number > 1:
        return number if number < 4 else WAVE_SYM + number
    number = _numbered(name, "coif", 17)
    if number > 0:
        return WAVE_COIF + number
    if name == "dmey":
        return 0
    if name.startswith("bior") or name.startswith("rbio"):
        for i in range(_BIOR_PAIRS):  # small-loop(pywt's fifteen biorthogonal pairs)
            var moments = bior_moments(i)
            var pair = String(moments[0]) + "." + String(moments[1])
            if name == "bior" + pair:
                return WAVE_BIOR + i
            if name == "rbio" + pair:
                return WAVE_RBIO + i
    return -1


def wavelet_taps(code: Int) -> Int:
    """The length of the filters of the wavelet with the code `code` (pywt's dec_len); 0 for a code of no wavelet."""
    if code <= 0 or code >= WAVE_DMEY:
        return 0
    if code < WAVE_SYM:
        return 2 * code
    if code < WAVE_COIF:
        return 2 * (code - WAVE_SYM)
    if code < WAVE_BIOR:
        return 6 * (code - WAVE_COIF)
    var moments = bior_moments((code - WAVE_BIOR) % (WAVE_RBIO - WAVE_BIOR))
    if moments[0] < 4:
        return (moments[0] + 2 * moments[1]) // 2 * 2
    return 10 if moments[0] == 4 else (12 if moments[0] == 5 else 18)


def wavelet_adjoint(name: String) -> String:
    """The wavelet whose reconstruction is the transpose of this one's decomposition, and whose decomposition is the
    transpose of its reconstruction: itself for an orthogonal wavelet, rbioR.D for biorR.D and the other way round."""
    if name.startswith("bior"):
        return "rbio" + String(name.removeprefix("bior"))
    if name.startswith("rbio"):
        return "bior" + String(name.removeprefix("rbio"))
    return name.copy()


def _numbered(name: String, prefix: String, hi: Int) -> Int:
    """N when `name` is `prefix` followed by the decimal number N in [1, hi] without a leading zero (pywt's family names),
    else 0."""
    if not name.startswith(prefix):
        return 0
    var digits = name.as_bytes()[prefix.byte_length():]
    if len(digits) == 0 or len(digits) > 2 or digits[0] == UInt8(ord("0")):
        return 0
    var value = 0
    for i in range(len(digits)):  # small-loop(at most two digits)
        var c = Int(digits[i])
        if c < ord("0") or c > ord("9"):
            return 0
        value = value * 10 + (c - ord("0"))
    return value if value <= hi else 0
