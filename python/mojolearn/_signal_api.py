# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Digital filters, filter design, windows and polyphase resampling with the names and parameters of
`scipy.signal`.

Filtering: `lfilter`, `sosfilt`, `filtfilt`, `sosfiltfilt`, `upfirdn` and `resample_poly` filter along one axis of
an array of any shape. Spectral density: `welch` and `periodogram`. Design: `firwin` (FIR by the window method), `butter`, `cheby1` and `cheby2` (IIR, as
transfer-function ``ba``, zeros-poles-gain ``zpk`` or second-order sections ``sos``), `get_window`, `lfilter_zi`
and `sosfilt_zi`.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Filtering is float32: a signal of another dtype is converted once, and the result is float32 where scipy would
return float64. Filter coefficients are read in float64, normalized there, and rounded once to float32 for the
filter. Designs are computed in float64 and returned as float64 arrays (the ``zpk`` form's zeros and poles as lists
of Python complex numbers). Results agree with `scipy.signal` to float32 rounding, not bit for bit.

Every function takes ``device=None | "gpu" | "cpu"``: None runs on this installation's device, "cpu" on the CPU,
"gpu" requires a GPU installation. All lines of a filtered array run at once; FIR filtering and resampling compute
every output sample independently, and the recursive filters run each line's recursion in sample order. Filter
designs are small tables computed on the CPU for every value of `device`.

Examples
--------
>>> import numpy as np
>>> from mojolearn import signal
>>> sos = signal.butter(4, 0.2, output="sos")
>>> x = np.random.default_rng(0).standard_normal((3, 1000)).astype(np.float32)
>>> y = np.asarray(signal.sosfiltfilt(sos, x))
"""
import sys as _sys

from . import _backend as _signal_backend
from ._mode import CheckMixin as _CheckMixin
from . import _digest_fields
from . import _digest_rows_signal  # noqa: F401 - the family's digest rows, before any class (lane cov-nf-a)
from . import _native_family_bridge as _signal_bridge

# THE FILE NAME (lane nf-signal, 2026-12-01). The public module is `mojolearn.signal`, scipy.signal's name; the file is
# `_signal_api.py` so that no `signal.py` sits in the package directory, where it would shadow the standard library's
# `signal` for any interpreter whose sys.path[0] is that directory (a script or a REPL started there). The package's
# lazy name "signal" binds this module (python/mojolearn/__init__.py `_LAZY_NAMES`: "signal": "._signal_api", which
# reads the attribute `signal` below), and the alias in sys.modules makes `import mojolearn.signal` resolve to it
# once it is loaded.

__all__ = ["lfilter", "sosfilt", "filtfilt", "sosfiltfilt", "upfirdn", "resample_poly", "get_window", "firwin",
           "butter", "cheby1", "cheby2", "lfilter_zi", "sosfilt_zi", "welch", "periodogram",
           "stft", "istft", "spectrogram", "csd",
           "dwt", "idwt", "wavedec", "waverec", "WaveletPacket", "cwt", "cusum", "Pelt",
           "online_changepoint_detection"]

# The signal bindings (the GPU image and its CPU identical image), connected once, at this module's import, never on
# a call. Every public function below is ONE native call of the door, `x_signal_call(op, args, context)`
# (bindings/signal_door.mojo): it reads the arguments, admits the buffers and the device, and runs the work.
_signal_bridge.connect_bindings("_mojolearn_x_signal")
_CONTEXT = _signal_bridge.shared_context()


def _connect():
    # glue: the door of the selected tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_signal"][_signal_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.signal needs the compiled _mojolearn_x_signal binding: " + reason)
        return unavailable
    return record[0].x_signal_call


_DOOR = _connect()


def lfilter(b, a, x, axis=-1, zi=None, *, device=None):
    """Filter data along one axis with an IIR or FIR filter, as `scipy.signal.lfilter`.

    The filter is the direct form II transposed structure of ``a[0] y[n] = b[0] x[n] + ... + b[M] x[n-M]
    - a[1] y[n-1] - ... - a[N] y[n-N]``. With ``a`` of one coefficient the filter is FIR and every output sample
    is computed independently.

    Parameters
    ----------
    b : array_like
        Numerator coefficients, one-dimensional.
    a : array_like
        Denominator coefficients, one-dimensional; ``a[0]`` must not be zero. Both are divided by ``a[0]``.
    x : array_like
        Input signal, any shape.
    axis : int, default -1
        Axis along which to filter.
    zi : array_like, optional
        Initial filter states, of ``x``'s shape with `axis` of length ``max(len(a), len(b)) - 1``.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    y : mojolearn.Array
        The float32 output, of ``x``'s shape.
    zf : mojolearn.Array
        The final filter states, returned only when `zi` is given.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> impulse = np.zeros(8, dtype=np.float32)
    >>> impulse[0] = 1.0
    >>> h = np.asarray(signal.lfilter([1.0], [1.0, -0.5], impulse))
    """
    return _DOOR(1, (b, a, x, axis, zi, device), _CONTEXT)


def sosfilt(sos, x, axis=-1, zi=None, *, device=None):
    """Filter data along one axis with cascaded second-order sections, as `scipy.signal.sosfilt`.

    Parameters
    ----------
    sos : array_like
        Second-order sections, shape ``(n_sections, 6)``: each row is ``b0, b1, b2, a0, a1, a2`` with ``a0 == 1``.
    x : array_like
        Input signal, any shape.
    axis : int, default -1
        Axis along which to filter.
    zi : array_like, optional
        Initial states, shape ``(n_sections, ..., 2, ...)``: ``x``'s shape with `axis` of length 2, after a leading
        axis of the sections.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    y : mojolearn.Array
        The float32 output, of ``x``'s shape.
    zf : mojolearn.Array
        The final states, returned only when `zi` is given.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> sos = signal.butter(4, 0.25, output="sos")
    >>> y = np.asarray(signal.sosfilt(sos, np.ones(32, dtype=np.float32)))
    """
    return _DOOR(2, (sos, x, axis, zi, device), _CONTEXT)


def filtfilt(b, a, x, axis=-1, padtype="odd", padlen=None, method="pad", irlen=None, *, device=None):
    """Apply a filter forward and backward (zero phase), as `scipy.signal.filtfilt`.

    The signal is extended at both ends (`padtype`, `padlen`), filtered forward from the steady state of its first
    sample, filtered backward from the steady state of the last output, and cropped.

    Parameters
    ----------
    b, a : array_like
        Numerator and denominator coefficients; ``a[0]`` must not be zero.
    x : array_like
        Input signal, any shape.
    axis : int, default -1
        Axis along which to filter.
    padtype : {"odd", "even", "constant", None}, default "odd"
        The extension at both ends; None for none.
    padlen : int, optional
        Samples of extension at each end; default ``3 * max(len(a), len(b))``. It must be less than the length of
        `axis`.
    method : {"pad"}, default "pad"
        The edge method. ``"gust"`` is refused.
    irlen : int, optional
        Used by scipy only with ``method="gust"``.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The float32 output, of ``x``'s shape.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> b, a = signal.butter(3, 0.1)
    >>> x = np.sin(np.linspace(0, 20, 400)).astype(np.float32)
    >>> y = np.asarray(signal.filtfilt(b, a, x))
    """
    return _DOOR(3, (b, a, x, axis, padtype, padlen, method, irlen, device), _CONTEXT)


def sosfiltfilt(sos, x, axis=-1, padtype="odd", padlen=None, *, device=None):
    """Apply second-order sections forward and backward (zero phase), as `scipy.signal.sosfiltfilt`.

    Parameters
    ----------
    sos : array_like
        Second-order sections, shape ``(n_sections, 6)`` with ``sos[:, 3] == 1``.
    x : array_like
        Input signal, any shape.
    axis : int, default -1
        Axis along which to filter.
    padtype : {"odd", "even", "constant", None}, default "odd"
        The extension at both ends; None for none.
    padlen : int, optional
        Samples of extension at each end; default scipy's ``3 * (2 * n_sections + 1 - min(...))``.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The float32 output, of ``x``'s shape.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> sos = signal.cheby1(4, 1.0, [0.1, 0.3], btype="bandpass", output="sos")
    >>> y = np.asarray(signal.sosfiltfilt(sos, np.ones((2, 100), dtype=np.float32)))
    """
    return _DOOR(4, (sos, x, axis, padtype, padlen, device), _CONTEXT)


def upfirdn(h, x, up=1, down=1, axis=-1, mode="constant", cval=0, *, device=None):
    """Upsample, FIR filter and downsample, as `scipy.signal.upfirdn`.

    Parameters
    ----------
    h : array_like
        FIR coefficients, one-dimensional and not empty.
    x : array_like
        Input signal, any shape.
    up, down : int, default 1
        Upsampling and downsampling factors, at least 1.
    axis : int, default -1
        Axis along which to resample.
    mode : {"constant"}, default "constant"
        The signal extension; only zeros (``"constant"`` with ``cval=0``) are available.
    cval : float, default 0
        Must be 0.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The float32 output; `axis` has scipy's output length.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> y = np.asarray(signal.upfirdn([1.0, 1.0], np.arange(4, dtype=np.float32), up=2))
    """
    return _DOOR(5, (h, x, up, down, axis, mode, cval, device), _CONTEXT)


def resample_poly(x, up, down, axis=0, window=("kaiser", 5.0), padtype="constant", cval=None, *, device=None):
    """Resample by the rational factor ``up / down`` with a polyphase FIR filter, as
    `scipy.signal.resample_poly`.

    Parameters
    ----------
    x : array_like
        Input signal, any shape.
    up, down : int
        The upsampling and downsampling factors, at least 1 (reduced by their greatest common divisor).
    axis : int, default 0
        Axis along which to resample.
    window : str, tuple, float or array_like, default ("kaiser", 5.0)
        The window of the anti-aliasing FIR (designed by `firwin` with cutoff ``1 / max(up, down)``), or the FIR
        coefficients themselves.
    padtype : {"constant"}, default "constant"
        The signal extension; only zeros are available.
    cval : float, optional
        None or 0.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The float32 output; `axis` has ``ceil(n * up / down)`` samples.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> x = np.sin(np.linspace(0, 10, 100)).astype(np.float32)
    >>> y = np.asarray(signal.resample_poly(x, 3, 2))
    """
    return _DOOR(6, (x, up, down, axis, window, padtype, cval, device), _CONTEXT)


def get_window(window, Nx, fftbins=True, *, device=None):
    """Return a window of a given length and type, as `scipy.signal.get_window`.

    Parameters
    ----------
    window : str, tuple or float
        The window: a name (``"hann"``, ``"hamming"``, ``"blackman"``, ``"blackmanharris"``, ``"nuttall"``,
        ``"flattop"``, ``"bartlett"``, ``"triang"``, ``"parzen"``, ``"bohman"``, ``"barthann"``, ``"cosine"``,
        ``"boxcar"``, ``"tukey"``, ``"exponential"``, ``"lanczos"``), a tuple of a name and its parameters
        (``("kaiser", beta)``, ``("gaussian", std)``, ``("general_gaussian", p, sig)``,
        ``("general_hamming", alpha)``, ``("tukey", alpha)``, ``("exponential", center, tau)``), or a number, which
        is Kaiser's beta.
    Nx : int
        The number of samples, at least 1.
    fftbins : bool, default True
        True for the periodic window (for spectral analysis), False for the symmetric one (for filter design).
    device : {None, "gpu", "cpu"}, default None
        Accepted for every function of the module; the window is computed on the CPU.

    Returns
    -------
    mojolearn.Array
        The float64 window, shape ``(Nx,)``.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> w = np.asarray(signal.get_window(("kaiser", 8.0), 64))
    """
    return _DOOR(7, (window, Nx, fftbins, device), _CONTEXT)


def firwin(numtaps, cutoff, *, width=None, window="hamming", pass_zero=True, scale=True, fs=None, device=None):
    """Design an FIR filter by the window method, as `scipy.signal.firwin`.

    Parameters
    ----------
    numtaps : int
        Length of the filter (the number of coefficients).
    cutoff : float or array_like
        Cutoff frequencies, in the units of `fs` (by default normalized so that the Nyquist frequency is 1),
        strictly increasing, between 0 and the Nyquist frequency.
    width : float, optional
        Transition width; when given, the window is the Kaiser window of the matching attenuation.
    window : str, tuple or float, default "hamming"
        The window, as in `get_window`.
    pass_zero : {True, False, "bandpass", "lowpass", "highpass", "bandstop"}, default True
        Whether the gain at frequency 0 is 1.
    scale : bool, default True
        Scale the coefficients for unit gain at the center of the first passband.
    fs : float, optional
        Sampling frequency.
    device : {None, "gpu", "cpu"}, default None
        Accepted for every function of the module; the design is computed on the CPU.

    Returns
    -------
    mojolearn.Array
        The float64 coefficients, shape ``(numtaps,)``.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> h = np.asarray(signal.firwin(31, 0.3))
    """
    return _DOOR(8, (numtaps, cutoff, width, window, pass_zero, scale, fs, device), _CONTEXT)


def butter(N, Wn, btype="low", analog=False, output="ba", fs=None, *, device=None):
    """Butterworth digital or analog filter design, as `scipy.signal.butter`.

    Parameters
    ----------
    N : int
        The order of the filter, at least 1.
    Wn : float or array_like
        The critical frequency (lowpass, highpass) or the pair of frequencies (bandpass, bandstop), in the units of
        `fs` (by default normalized so that the Nyquist frequency is 1).
    btype : {"lowpass", "highpass", "bandpass", "bandstop"}, default "low"
        The type of filter (scipy's abbreviations are accepted).
    analog : bool, default False
        Design an analog filter.
    output : {"ba", "zpk", "sos"}, default "ba"
        The form of the result; ``"sos"`` is for digital filters.
    fs : float, optional
        Sampling frequency of a digital filter.
    device : {None, "gpu", "cpu"}, default None
        Accepted for every function of the module; the design is computed on the CPU.

    Returns
    -------
    (b, a) of float64 arrays, (z, p, k) with z and p lists of complex numbers and k a float, or sos, a float64
    array of shape ``(n_sections, 6)``.

    Examples
    --------
    >>> from mojolearn import signal
    >>> b, a = signal.butter(2, 0.5)
    """
    return _DOOR(9, (0, N, Wn, None, None, btype, analog, output, fs, device), _CONTEXT)


def cheby1(N, rp, Wn, btype="low", analog=False, output="ba", fs=None, *, device=None):
    """Chebyshev type I digital or analog filter design, as `scipy.signal.cheby1`.

    Parameters
    ----------
    N : int
        The order of the filter, at least 1.
    rp : float
        The maximum ripple in the passband, in decibels.
    Wn, btype, analog, output, fs, device
        As in `butter`.

    Returns
    -------
    The design in the form `output` asks for, as in `butter`.

    Examples
    --------
    >>> from mojolearn import signal
    >>> sos = signal.cheby1(4, 0.5, 0.3, output="sos")
    """
    return _DOOR(9, (1, N, Wn, rp, None, btype, analog, output, fs, device), _CONTEXT)


def cheby2(N, rs, Wn, btype="low", analog=False, output="ba", fs=None, *, device=None):
    """Chebyshev type II digital or analog filter design, as `scipy.signal.cheby2`.

    Parameters
    ----------
    N : int
        The order of the filter, at least 1.
    rs : float
        The minimum attenuation in the stopband, in decibels.
    Wn, btype, analog, output, fs, device
        As in `butter`; for this filter `Wn` is the start of the stopband.

    Returns
    -------
    The design in the form `output` asks for, as in `butter`.

    Examples
    --------
    >>> from mojolearn import signal
    >>> sos = signal.cheby2(4, 40.0, 0.3, output="sos")
    """
    return _DOOR(9, (2, N, Wn, None, rs, btype, analog, output, fs, device), _CONTEXT)


def lfilter_zi(b, a, *, device=None):
    """The initial states of `lfilter` for the steady state of a unit step, as `scipy.signal.lfilter_zi`.

    Parameters
    ----------
    b, a : array_like
        Numerator and denominator coefficients (at least two between them).
    device : {None, "gpu", "cpu"}, default None
        Accepted for every function of the module; the states are computed on the CPU.

    Returns
    -------
    mojolearn.Array
        The float64 states, shape ``(max(len(a), len(b)) - 1,)``.

    Examples
    --------
    >>> from mojolearn import signal
    >>> b, a = signal.butter(2, 0.3)
    >>> zi = signal.lfilter_zi(b, a)
    """
    return _DOOR(10, (b, a, device), _CONTEXT)


def sosfilt_zi(sos, *, device=None):
    """The initial states of `sosfilt` for the steady state of a unit step, as `scipy.signal.sosfilt_zi`.

    Parameters
    ----------
    sos : array_like
        Second-order sections, shape ``(n_sections, 6)``.
    device : {None, "gpu", "cpu"}, default None
        Accepted for every function of the module; the states are computed on the CPU.

    Returns
    -------
    mojolearn.Array
        The float64 states, shape ``(n_sections, 2)``.

    Examples
    --------
    >>> from mojolearn import signal
    >>> zi = signal.sosfilt_zi(signal.butter(4, 0.2, output="sos"))
    """
    return _DOOR(11, (sos, device), _CONTEXT)


def welch(x, fs=1.0, window="hann", nperseg=None, noverlap=None, nfft=None, detrend="constant", return_onesided=True,
          scaling="density", axis=-1, average="mean", *, device=None):
    """Power spectral density by Welch's method, as `scipy.signal.welch`.

    The signal is cut into overlapping segments; each is detrended, windowed and transformed, and the squared
    magnitudes are averaged.

    Parameters
    ----------
    x : array_like
        Real input signal, any shape.
    fs : float, default 1.0
        Sampling frequency.
    window : str, tuple, float or array_like, default "hann"
        The window, as in `get_window` (periodic), or its values.
    nperseg : int, optional
        Segment length; default 256, or the window's length, at most the signal's length.
    noverlap : int, optional
        Samples shared by neighbouring segments; default ``nperseg // 2``.
    nfft : int, optional
        Transform length (zero padding); default `nperseg`.
    detrend : {"constant", "linear", False}, default "constant"
        Removed from each segment: its mean, its least-squares line, or nothing.
    return_onesided : bool, default True
        The one-sided spectrum (frequencies up to fs / 2, doubled), else the two-sided one.
    scaling : {"density", "spectrum"}, default "density"
        Power spectral density (V**2/Hz) or power spectrum (V**2).
    axis : int, default -1
        Axis of the signal.
    average : {"mean"}, default "mean"
        The average over the segments; ``"median"`` is refused.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    f : mojolearn.Array
        The float64 sample frequencies.
    Pxx : mojolearn.Array
        The float32 spectrum, of ``x``'s shape with `axis` of ``len(f)``.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> x = np.random.default_rng(0).standard_normal((2, 4096)).astype(np.float32)
    >>> f, pxx = signal.welch(x, fs=100.0, nperseg=512)
    """
    return _DOOR(12, (x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, average,
                      device), _CONTEXT)


def periodogram(x, fs=1.0, window="boxcar", nfft=None, detrend="constant", return_onesided=True, scaling="density",
                axis=-1, *, device=None):
    """Power spectral density by the periodogram, as `scipy.signal.periodogram`.

    Parameters
    ----------
    x : array_like
        Real input signal, any shape.
    fs : float, default 1.0
        Sampling frequency.
    window : str, tuple, float or array_like, default "boxcar"
        The window, as in `get_window` (periodic), or its values (as many as the samples used).
    nfft : int, optional
        Transform length: longer than the signal zero-pads, shorter uses the first `nfft` samples.
    detrend, return_onesided, scaling, axis, device
        As in `welch`.

    Returns
    -------
    f : mojolearn.Array
        The float64 sample frequencies.
    Pxx : mojolearn.Array
        The float32 spectrum.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> f, pxx = signal.periodogram(np.sin(np.arange(256) * 0.3).astype(np.float32))
    """
    return _DOOR(13, (x, fs, window, nfft, detrend, return_onesided, scaling, axis, device), _CONTEXT)


def stft(x, fs=1.0, window="hann", nperseg=256, noverlap=None, nfft=None, detrend=False, return_onesided=True,
         boundary="zeros", padded=True, axis=-1, scaling="spectrum", *, device=None):
    """Short-time Fourier transform, as `scipy.signal.stft`.

    Parameters
    ----------
    x : array_like
        Real input signal, any shape.
    fs : float, default 1.0
        Sampling frequency.
    window : str, tuple, float or array_like, default "hann"
        The window, as in `get_window` (periodic), or its values.
    nperseg : int, default 256
        Segment length (at most the signal's length).
    noverlap : int, optional
        Samples shared by neighbouring segments; default ``nperseg // 2``.
    nfft : int, optional
        Transform length; default `nperseg`.
    detrend : {False, "constant", "linear"}, default False
        Removed from each segment; available with ``boundary=None``.
    return_onesided : bool, default True
        The one-sided transform, else the two-sided one.
    boundary : {"zeros", "even", "odd", "constant", None}, default "zeros"
        Extension of ``nperseg // 2`` samples at both ends.
    padded : bool, default True
        Zero-pad the end so that the last segment is whole.
    axis : int, default -1
        Axis of the signal.
    scaling : {"spectrum", "psd"}, default "spectrum"
        Divide by the window's sum, or by ``sqrt(fs * sum(window**2))``.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    f : mojolearn.Array
        The float64 frequencies.
    t : mojolearn.Array
        The float64 segment times.
    Zxx : mojolearn.Array
        The complex64 transform: the frequencies where `axis` was, the segments last.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> f, t, z = signal.stft(np.sin(np.arange(1024) * 0.2).astype(np.float32), nperseg=128)
    """
    return _DOOR(14, (x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, boundary, padded, axis,
                      scaling, device), _CONTEXT)


def istft(Zxx, fs=1.0, window="hann", nperseg=None, noverlap=None, nfft=None, input_onesided=True, boundary=True,
          time_axis=-1, freq_axis=-2, scaling="spectrum", *, device=None):
    """Inverse short-time Fourier transform, as `scipy.signal.istft`.

    Parameters
    ----------
    Zxx : array_like
        Complex one-sided STFT, the frequencies on axis -2 and the segments on axis -1.
    fs, window, nperseg, noverlap, nfft, scaling
        As in `stft`; `nperseg` defaults to ``2 * (Zxx.shape[-2] - 1)``.
    input_onesided : {True}, default True
        The input is the one-sided transform of a real signal (two-sided input is refused).
    boundary : bool, default True
        Remove the ``nperseg // 2`` samples of extension `stft` added at each end.
    time_axis, freq_axis : int, default -1 and -2
        Must name the last two axes.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    t : mojolearn.Array
        The float64 times.
    x : mojolearn.Array
        The float32 signal.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> x = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    >>> f, t, z = signal.stft(x, nperseg=100)
    >>> t2, back = signal.istft(z, nperseg=100)
    """
    return _DOOR(15, (Zxx, fs, window, nperseg, noverlap, nfft, input_onesided, boundary, time_axis, freq_axis,
                      scaling, device), _CONTEXT)


def spectrogram(x, fs=1.0, window=("tukey", 0.25), nperseg=None, noverlap=None, nfft=None, detrend="constant",
                return_onesided=True, scaling="density", axis=-1, mode="psd", *, device=None):
    """Spectrogram with consecutive Fourier transforms, as `scipy.signal.spectrogram`.

    Parameters
    ----------
    x : array_like
        Real input signal, any shape.
    fs, window, nperseg, nfft, detrend, return_onesided, scaling, axis
        As in `welch`; the default window is ``("tukey", 0.25)``.
    noverlap : int, optional
        Default ``nperseg // 8``.
    mode : {"psd"}, default "psd"
        The power spectral density of each segment.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    f, t : mojolearn.Array
        The float64 frequencies and segment times.
    Sxx : mojolearn.Array
        The float32 spectrogram: the frequencies where `axis` was, the segments last.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> f, t, sxx = signal.spectrogram(np.random.default_rng(0).standard_normal(2048).astype(np.float32), fs=8.0)
    """
    return _DOOR(16, (x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, mode, device),
                 _CONTEXT)


def csd(x, y, fs=1.0, window="hann", nperseg=None, noverlap=None, nfft=None, detrend="constant", return_onesided=True,
        scaling="density", axis=-1, average="mean", *, device=None):
    """Cross power spectral density by Welch's method, as `scipy.signal.csd`.

    Parameters
    ----------
    x, y : array_like
        Real input signals of one shape.
    fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, average
        As in `welch`.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    f : mojolearn.Array
        The float64 frequencies.
    Pxy : mojolearn.Array
        The complex64 cross spectral density, the average of ``conj(X) * Y``.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> rng = np.random.default_rng(0)
    >>> a = rng.standard_normal(4096).astype(np.float32)
    >>> f, pxy = signal.csd(a, a + 0.1 * rng.standard_normal(4096).astype(np.float32), nperseg=256)
    """
    return _DOOR(17, (x, y, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, average,
                      device), _CONTEXT)



def dwt(data, wavelet, mode="symmetric", axis=-1, *, device=None):
    """Single-level discrete wavelet transform, as `pywt.dwt`.

    Parameters
    ----------
    data : array_like
        Input signal, any shape.
    wavelet : str
        ``"haar"``, ``"db1"`` .. ``"db8"``, ``"sym2"`` or ``"sym3"``.
    mode : str, default "symmetric"
        Signal extension: ``"zero"``, ``"constant"``, ``"symmetric"``, ``"reflect"``, ``"periodic"`` or
        ``"antisymmetric"``.
    axis : int, default -1
        Axis of the transform.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    (cA, cD) : tuple of mojolearn.Array
        The float32 approximation and detail coefficients, ``(n + len(filter) - 1) // 2`` along `axis`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> ca, cd = signal.dwt(np.arange(8, dtype=np.float32), "db2")
    """
    return _DOOR(18, (data, wavelet, mode, axis, device), _CONTEXT)


def idwt(cA, cD, wavelet, mode="symmetric", axis=-1, *, device=None):
    """Single-level inverse discrete wavelet transform, as `pywt.idwt`.

    Parameters
    ----------
    cA, cD : array_like or None
        Approximation and detail coefficients of one shape; one of them may be None (zeros).
    wavelet, mode, axis, device
        As in `dwt`.

    Returns
    -------
    mojolearn.Array
        The float32 reconstruction, ``2 * len(cA) - len(filter) + 2`` along `axis`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> ca, cd = signal.dwt(np.arange(8, dtype=np.float32), "haar")
    >>> x = np.asarray(signal.idwt(ca, cd, "haar"))
    """
    return _DOOR(19, (cA, cD, wavelet, mode, axis, device), _CONTEXT)


def wavedec(data, wavelet, mode="symmetric", level=None, axis=-1, *, device=None):
    """Multilevel discrete wavelet decomposition, as `pywt.wavedec`.

    Parameters
    ----------
    data, wavelet, mode, axis, device
        As in `dwt`.
    level : int, optional
        Decomposition level; default the largest useful one (`pywt.dwt_max_level`).

    Returns
    -------
    list of mojolearn.Array
        ``[cA_n, cD_n, ..., cD_1]``.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> coeffs = signal.wavedec(np.random.default_rng(0).standard_normal(256).astype(np.float32), "db4", level=3)
    """
    return _DOOR(20, (data, wavelet, mode, level, axis, device), _CONTEXT)


def waverec(coeffs, wavelet, mode="symmetric", axis=-1, *, device=None):
    """Multilevel discrete wavelet reconstruction, as `pywt.waverec`.

    Parameters
    ----------
    coeffs : list of array_like
        ``[cA_n, cD_n, ..., cD_1]`` as `wavedec` returns.
    wavelet, mode, axis, device
        As in `dwt`.

    Returns
    -------
    mojolearn.Array
        The float32 reconstruction.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> x = np.random.default_rng(0).standard_normal(64).astype(np.float32)
    >>> back = np.asarray(signal.waverec(signal.wavedec(x, "db2"), "db2"))
    """
    return _DOOR(21, (coeffs, wavelet, mode, axis, device), _CONTEXT)


class _Node:
    """A node of a `WaveletPacket`: its path (``"a"``, ``"ad"``, ...), level and coefficients."""

    def __init__(self, path, data):
        self.path = path
        self.node_name = path[-1:] if path else ""
        self.level = len(path)
        self.data = data

    def __repr__(self):
        return f"{self.path}: {getattr(self.data, 'shape', None)}"


class WaveletPacket:
    """Wavelet packet decomposition tree, as `pywt.WaveletPacket`.

    Every node to `maxlevel` is computed at construction (each node's transform is a `dwt` of its parent).

    Parameters
    ----------
    data : array_like
        Input signal, any shape.
    wavelet, mode, axis
        As in `dwt`.
    maxlevel : int, optional
        Depth of the tree; default the largest useful one.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> wp = signal.WaveletPacket(np.arange(64, dtype=np.float32), "db2", maxlevel=3)
    >>> leaves = wp.get_level(3, order="freq")
    >>> back = np.asarray(wp.reconstruct())
    """

    # `digest_` and `training_digest_` (lane cov-nf-a, 2026-12-01): the shared properties of _mode.CheckMixin (one
    # native call each), without CheckMixin's `check`, which answers rows by predict or transform, which this object
    # does not have. The tree's digest: every node's coefficients as the native call returned them (`_node_data`, the
    # same dictionary, no copy), the node lengths and the settings the tree was built with
    # (python/mojolearn/_digest_rows_signal.py); `reconstruct` does not change the tree. Nothing per call.
    digest_ = vars(_CheckMixin)["digest_"]
    training_digest_ = vars(_CheckMixin)["training_digest_"]

    def __init__(self, data, wavelet, mode="symmetric", maxlevel=None, axis=-1, *, device=None):
        self.wavelet = wavelet
        self.mode = mode
        self.axis = axis
        self.device = device
        self.data = data
        self.maxlevel, nodes, self._lengths = _DOOR(22, (data, wavelet, mode, maxlevel, axis, device), _CONTEXT)
        # glue (lane cov-nf-a): the native result kept by reference for `digest_`, and the fitted flag of the shared
        # `is_fitted` rule (the tree is built here; no public field ends in "_")
        self._node_data = nodes
        self._mojolearn_fitted = True
        # glue: one holder object per path the native call returned
        self._nodes = {path: _Node(path, value) for path, value in nodes.items()}

    def __getitem__(self, path):
        if path == "":
            return _Node("", self.data)
        try:
            return self._nodes[path]
        except KeyError:
            raise IndexError(f"Path {path!r} is not a node of this tree (maxlevel {self.maxlevel})") from None

    def get_level(self, level, order="natural", decompose=True):
        """The nodes of `level`: ``order="natural"`` (``"aa", "ad", "da", "dd"``) or ``"freq"`` (frequency
        order, pywt's Gray-code order)."""
        if order not in ("natural", "freq"):
            raise ValueError(f"Invalid order: {order}")
        if not 0 < level <= self.maxlevel:
            raise ValueError(f"The level must be between 1 and maxlevel={self.maxlevel}, got {level}")
        paths = ["a", "d"]
        for _ in range(level - 1):  # glue: path names (metadata), pywt's natural / Gray-code orders
            if order == "natural":
                paths = [p + c for p in paths for c in "ad"]
            else:
                paths = ["a" + p for p in paths] + ["d" + p for p in reversed(paths)]
        return [self._nodes[p] for p in paths]

    def reconstruct(self, update=True):
        """The signal rebuilt from the leaves at `maxlevel` (inverse transforms bottom up). With `update`, the
        root's data is replaced by it."""
        if self.maxlevel == 0:
            return self.data
        leaves = [node.data for node in self.get_level(self.maxlevel, "natural")]
        rec = _DOOR(23, (leaves, self._lengths, self.wavelet, self.mode, self.axis, self.device), _CONTEXT)
        if update:
            self.data = rec
        return rec


def cwt(data, scales, wavelet, sampling_period=1.0, method="conv", axis=-1, *, device=None):
    """Continuous wavelet transform, as `pywt.cwt`.

    Parameters
    ----------
    data : array_like
        Input signal, any shape.
    scales : float or array_like
        Positive wavelet scales.
    wavelet : {"morl", "mexh"}
        The Morlet or the Mexican-hat wavelet.
    sampling_period : float, default 1.0
        Sampling period of the signal (for the frequencies).
    method : {"conv"}, default "conv"
        Direct convolution.
    axis : int, default -1
        Axis of the signal.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    coefs : mojolearn.Array
        The float32 coefficients, shape ``(len(scales),) + data.shape``.
    frequencies : mojolearn.Array
        The float64 frequency of each scale.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> coefs, freqs = signal.cwt(np.sin(np.arange(512) * 0.1).astype(np.float32), np.arange(1, 32), "morl")
    """
    return _DOOR(24, (data, scales, wavelet, sampling_period, method, axis, device), _CONTEXT)


def cusum(x, target=0.0, k=0.0, axis=-1, *, device=None):
    """Two-sided tabular CUSUM (Page's cumulative sums) along one axis.

    ``s_pos[t] = max(0, s_pos[t-1] + (x[t] - target) - k)`` and ``s_neg[t] = max(0, s_neg[t-1] + (target - x[t]) -
    k)``, both from 0; a change is signalled where either exceeds a threshold of your choice.

    Parameters
    ----------
    x : array_like
        Input signal, any shape.
    target : float, default 0.0
        The in-control mean.
    k : float, default 0.0
        The slack (allowance) subtracted at every step.
    axis : int, default -1
        Axis of the signal.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    (s_pos, s_neg) : tuple of mojolearn.Array
        The float32 upper and lower sums, of ``x``'s shape.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> x = np.r_[np.zeros(50), np.ones(50)].astype(np.float32)
    >>> s_pos, s_neg = signal.cusum(x, target=0.0, k=0.25)
    """
    return _DOOR(25, (x, target, k, axis, device), _CONTEXT)


class Pelt:
    """Change-point detection by PELT (Killick et al. 2012), as `ruptures.Pelt`.

    Parameters
    ----------
    model : {"l2"}, default "l2"
        The segment cost: the sum of squared deviations from the segment's mean.
    custom_cost : None
        Must be None.
    min_size : int, default 2
        Minimum segment length.
    jump : int, default 5
        Change points are searched among the multiples of `jump`.
    params : None
        Must be None.
    device : {None, "cpu"}, default None
        Where the computation runs; PELT runs on the CPU.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> x = np.r_[np.zeros(100), 3 * np.ones(100)] + np.random.default_rng(0).standard_normal(200) * 0.1
    >>> bkps = signal.Pelt(model="l2", min_size=2, jump=5).fit(x).predict(pen=10.0)
    """

    # `digest_` and `training_digest_` (lane cov-nf-a, 2026-12-01): the shared properties of _mode.CheckMixin (one
    # native call each), without CheckMixin's `check`, which answers rows by predict or transform, which this object
    # does not have. A fitted Pelt's digest: the admitted signal `predict` segments and the two settings it reads
    # (python/mojolearn/_digest_rows_signal.py); `predict` does not change it. (`predict` takes a penalty, not
    # rows.) Nothing per call.
    digest_ = vars(_CheckMixin)["digest_"]
    training_digest_ = vars(_CheckMixin)["training_digest_"]

    def __init__(self, model="l2", custom_cost=None, min_size=2, jump=5, params=None, *, device=None):
        self.model = model
        self.custom_cost = custom_cost
        self.min_size = min_size
        self.jump = jump
        self.params = params
        self.device = device
        self._signal = None

    def fit(self, signal):
        """Store the signal, shape (n_samples,) or (n_samples, n_features). Returns self."""
        self._signal = _DOOR(26, (signal, self.model, self.custom_cost, self.params, self.min_size, self.jump,
                                  self.device), _CONTEXT)
        # glue (lane cov-nf-a): the fitted flag of the shared `is_fitted` rule, for `digest_`
        self._mojolearn_fitted = True
        return self

    def predict(self, pen):
        """The optimal segmentation for the penalty `pen`: the sorted list of segment ends, the last being
        n_samples."""
        if self._signal is None:
            raise ValueError("Pelt.predict: call fit(signal) first")
        return _DOOR(27, (self._signal, self.min_size, self.jump, pen, self.device), _CONTEXT)

    def fit_predict(self, signal, pen):
        """`fit(signal)` then `predict(pen)`."""
        return self.fit(signal).predict(pen)


# glue: once per class, its rows of the digest tables (CheckMixin declares its own subclasses)
_digest_fields.declare(WaveletPacket)
_digest_fields.declare(Pelt)


def online_changepoint_detection(data, lam=250.0, alpha=0.1, beta=0.01, kappa=1.0, mu=0.0, *, device=None):
    """Bayesian online change-point detection (Adams and MacKay 2007) with a constant hazard ``1 / lam`` and a
    Normal-Gamma prior (Student-t predictive), as the `bayesian_changepoint_detection` package's
    ``online_changepoint_detection(data, partial(constant_hazard, lam), StudentT(alpha, beta, kappa, mu))``.

    Parameters
    ----------
    data : array_like
        One-dimensional signal.
    lam : float, default 250.0
        Expected run length (the hazard is ``1 / lam``).
    alpha, beta, kappa, mu : float
        The Normal-Gamma prior.
    device : {None, "cpu"}, default None
        Where the computation runs; the recursion runs on the CPU.

    Returns
    -------
    R : mojolearn.Array
        The float64 run-length posterior, shape ``(n + 1, n + 1)``: ``R[r, t]``.
    maxes : mojolearn.Array
        The int64 most probable run length of each column ``t < n`` (the last entry is 0).

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import signal
    >>> x = np.r_[np.zeros(60), 4 * np.ones(60)] + np.random.default_rng(0).standard_normal(120) * 0.2
    >>> R, maxes = signal.online_changepoint_detection(x, lam=100.0)
    """
    return _DOOR(28, (data, lam, alpha, beta, kappa, mu, device), _CONTEXT)


#: The lazy name's attribute (`getattr(_signal_api, "signal")`) and the `import mojolearn.signal` alias.
signal = _sys.modules[__name__]
_sys.modules.setdefault("mojolearn.signal", signal)
