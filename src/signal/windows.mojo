# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The window functions of `mojolearn.signal` (lane nf-signal, 2026-12-01), with scipy.signal.windows' names,
parameters and definitions: the codes and the admitted specification. The values are signal/design_words.mojo
`win_value_unit` over float64 words (lane gpu-owed-2, 2026-12-02: one body for the host cores and the device; was
`_point` here, host float64 only), run by signal/host/design_host.mojo or signal/device/design_device.mojo.

ANGLES. Where a window's angle is a rational multiple of 2 pi (the cosine sums, Bohman, Bartlett-Hann, cosine,
Lanczos) the value is the FFT family's twiddle rule `fft_cos_sin64(t, n)` (x_fft/fft_plan.mojo: integer arithmetic
places the angle, no reduction error); the Tukey taper's angle depends on a real `alpha` and uses `cospi64`.

SYMMETRY. scipy's `sym=False` (get_window's default `fftbins=True`) computes the symmetric window of M + 1 points
and drops the last (`_extend` / `_truncate`); the same here.
"""

comptime WIN_BOXCAR = 1
comptime WIN_TRIANG = 2
comptime WIN_PARZEN = 3
comptime WIN_BOHMAN = 4
comptime WIN_BLACKMAN = 5
comptime WIN_NUTTALL = 6
comptime WIN_BLACKMANHARRIS = 7
comptime WIN_FLATTOP = 8
comptime WIN_BARTLETT = 9
comptime WIN_HANN = 10
comptime WIN_BARTHANN = 11
comptime WIN_HAMMING = 12
comptime WIN_COSINE = 13
comptime WIN_KAISER = 14
comptime WIN_GAUSSIAN = 15
comptime WIN_GENERAL_GAUSSIAN = 16
comptime WIN_TUKEY = 17
comptime WIN_EXPONENTIAL = 18
comptime WIN_LANCZOS = 19
comptime WIN_GENERAL_HAMMING = 20
#: the first Slepian taper, scipy.signal.windows.dpss(M, NW, sym=sym) with Kmax=None (norm 'approximate'): lane
#: new-signal, 2026-12-06. NOT a point formula: the design runners compute it whole (signal/dpss.mojo through
#: signal/host/dpss_host.mojo / signal/device/dpss_device.mojo), get_window and firwin alike.
comptime WIN_DPSS = 21
#: scipy.signal.windows names that exist and are not implemented here (refused in words, never computed otherwise).
comptime WIN_NOT_BUILT = -2

#: SciPy 1.18's window-name suffixes (lane w671, task T6 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md;
#: scipy/signal/windows/_windows.py get_window :2556-2561): a name ending '_symmetric' is the symmetric window
#: (sym=True) and one ending '_periodic' the periodic window (sym=False), whatever fftbins (get_window) or the
#: function's own choice (the spectral functions' periodic window, firwin's symmetric one) says. SciPy 1.18 spells
#: its spectral defaults this way ('hann_periodic', ('tukey_periodic', .25)). Read once per call at admission.
comptime WIN_SYM_FROM_CALL = -1
comptime WIN_SYM_PERIODIC = 0
comptime WIN_SYM_SYMMETRIC = 1


def window_suffix(name: String) -> Int:
    """The suffix's symmetry (WIN_SYM_SYMMETRIC, WIN_SYM_PERIODIC) or WIN_SYM_FROM_CALL; '_symmetric' is tested
    first, as SciPy tests it."""
    if name.endswith("_symmetric"):
        return WIN_SYM_SYMMETRIC
    if name.endswith("_periodic"):
        return WIN_SYM_PERIODIC
    return WIN_SYM_FROM_CALL


def window_base_name(name: String, suffix: Int) -> String:
    """The name without its suffix (SciPy's `win_name[:-10]` / `win_name[:-9]`)."""
    var cut = 10 if suffix == WIN_SYM_SYMMETRIC else (9 if suffix == WIN_SYM_PERIODIC else 0)
    return String(name[byte=0:name.byte_length() - cut])


def window_code(name: String) -> Int:
    """scipy.signal.get_window's names and aliases (`_win_equiv`) -> a code; -1 unknown, WIN_NOT_BUILT for a scipy
    window this family does not compute."""
    if name == "boxcar" or name == "box" or name == "ones" or name == "rect" or name == "rectangular":
        return WIN_BOXCAR
    if name == "triang" or name == "triangle" or name == "tri":
        return WIN_TRIANG
    if name == "parzen" or name == "parz" or name == "par":
        return WIN_PARZEN
    if name == "bohman" or name == "bman" or name == "bmn":
        return WIN_BOHMAN
    if name == "blackman" or name == "black" or name == "blk":
        return WIN_BLACKMAN
    if name == "nuttall" or name == "nutl" or name == "nut":
        return WIN_NUTTALL
    if name == "blackmanharris" or name == "blackharr" or name == "bkh":
        return WIN_BLACKMANHARRIS
    if name == "flattop" or name == "flat" or name == "flt":
        return WIN_FLATTOP
    if name == "bartlett" or name == "bart" or name == "brt":
        return WIN_BARTLETT
    if name == "hann" or name == "han":
        return WIN_HANN
    if name == "barthann" or name == "brthan" or name == "bth":
        return WIN_BARTHANN
    if name == "hamming" or name == "hamm" or name == "ham":
        return WIN_HAMMING
    if name == "cosine" or name == "halfcosine":
        return WIN_COSINE
    if name == "kaiser" or name == "ksr":
        return WIN_KAISER
    if name == "gaussian" or name == "gauss" or name == "gss":
        return WIN_GAUSSIAN
    if (name == "general_gaussian" or name == "general gaussian" or name == "general gauss"
            or name == "general_gauss" or name == "ggs"):
        return WIN_GENERAL_GAUSSIAN
    if name == "tukey" or name == "tuk":
        return WIN_TUKEY
    if name == "exponential" or name == "poisson":
        return WIN_EXPONENTIAL
    if name == "lanczos" or name == "sinc":
        return WIN_LANCZOS
    if name == "general_hamming":
        return WIN_GENERAL_HAMMING
    if name == "dpss":
        return WIN_DPSS
    if (name == "taylor" or name == "taylorwin" or name == "chebwin" or name == "cheb"
            or name == "general_cosine" or name == "kaiser_bessel_derived" or name == "kbd"):
        return WIN_NOT_BUILT
    return -1


def window_params_required(code: Int) -> Int:
    """How many parameters a window needs (scipy's `_needs_param` windows need them passed in a tuple)."""
    if code == WIN_KAISER or code == WIN_GAUSSIAN or code == WIN_GENERAL_HAMMING or code == WIN_DPSS:
        return 1
    if code == WIN_GENERAL_GAUSSIAN:
        return 2
    return 0


def window_params_allowed(code: Int) -> Int:
    """The most parameters a window takes (tukey: alpha; exponential: center, tau)."""
    if code == WIN_TUKEY:
        return 1
    if code == WIN_EXPONENTIAL:
        return 2
    return window_params_required(code)


struct WinSpec(ImplicitlyCopyable, Movable):
    """A window by code with up to two float64 parameters (`count` given; the rest take scipy's defaults), and the
    symmetry a name's suffix fixes (`sym_force`: WIN_SYM_FROM_CALL, or WIN_SYM_PERIODIC / WIN_SYM_SYMMETRIC)."""

    var code: Int
    var p0: Float64
    var p1: Float64
    var count: Int
    #: exponential's `center` given as None (its default) while `tau` is given
    var center_none: Bool
    #: lane w671: the symmetry of a '_periodic' / '_symmetric' name (WIN_SYM_FROM_CALL: the caller's)
    var sym_force: Int

    def __init__(out self, code: Int, p0: Float64, p1: Float64, count: Int, center_none: Bool):
        self.code = code
        self.p0 = p0
        self.p1 = p1
        self.count = count
        self.center_none = center_none
        self.sym_force = WIN_SYM_FROM_CALL

    def __init__(out self, code: Int, p0: Float64, p1: Float64, count: Int, center_none: Bool, sym_force: Int):
        self.code = code
        self.p0 = p0
        self.p1 = p1
        self.count = count
        self.center_none = center_none
        self.sym_force = sym_force

    def sym_for(self, call_sym: Bool) -> Bool:
        """The symmetry the window is computed with: the suffix's, else the caller's `call_sym`."""
        if self.sym_force == WIN_SYM_FROM_CALL:
            return call_sym
        return self.sym_force == WIN_SYM_SYMMETRIC
