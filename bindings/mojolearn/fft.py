# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Discrete Fourier transforms with the names and parameters of `numpy.fft`.

`fft`, `ifft`, `rfft`, `irfft`, `hfft` and `ihfft` transform along one axis; `fft2`, `ifft2`, `rfft2`, `irfft2`,
`fftn`, `ifftn`, `rfftn` and `irfftn` along several. Every transform takes `n` (or `s`) to crop or zero-pad the
input, `axis` (or `axes`), and `norm` (``"backward"``, ``"ortho"`` or ``"forward"``) with numpy's meanings.
`fftfreq`, `rfftfreq`, `fftshift` and `ifftshift` are the helpers. `RealSHT` and `InverseRealSHT` are the scalar
spherical harmonic transforms (torch-harmonics' names and parameters) on equiangular, Gauss-Legendre and
Gauss-Lobatto grids; `RealVectorSHT` and `InverseRealVectorSHT` the vector ones (spheroidal and toroidal
coefficients of tangent fields).

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Inputs and results are what `numpy.fft` takes and returns. The complex transforms take complex or real arrays (a
real array is complex with zero imaginary parts); the real-input transforms (`rfft`, `rfftn`, `rfft2`, `ihfft`) take
real arrays and refuse complex ones, as numpy does. Complex results are complex64 and real results float32:
the computation is float32, so a complex128 or float64 input (or an integer one) is converted once to float32
and its result is complex64 or float32 where numpy would return double precision. A complex64 input is read
without a copy; a complex result is a `mojolearn.Array` of dtype ``"<c8"`` that ``numpy.asarray`` views as
complex64 without a copy. With ``pairs=True`` a transform takes and returns the float32 form instead: a real
array whose last axis of length 2 holds the real and imaginary parts.

Any length is supported: lengths whose prime factors are 2, 3 and 5 run as a sequence of radix-2, 3, 4 and 5
steps, and every other length through Bluestein's algorithm. An even-length transform of real input, or with
real output, runs one complex transform of half the length. All rows and all other axes of a transform run at
once. Results agree with `numpy.fft` to float32 rounding, not bit for bit.

Every function takes ``device=None | "gpu" | "cpu"``: None runs on this installation's device, "cpu" on the CPU,
"gpu" requires a GPU installation.

Examples
--------
>>> import numpy as np
>>> from mojolearn import fft
>>> x = np.random.default_rng(0).standard_normal(12).astype(np.float32)
>>> spectrum = np.asarray(fft.rfft(x))
>>> back = np.asarray(fft.irfft(spectrum, n=12))
"""
from . import _backend as _fft_backend
from . import _native_family_bridge as _fft_bridge

__all__ = ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft", "fft2", "ifft2", "rfft2", "irfft2", "fftn", "ifftn",
           "rfftn", "irfftn", "fftfreq", "rfftfreq", "fftshift", "ifftshift", "RealSHT", "InverseRealSHT",
           "RealVectorSHT", "InverseRealVectorSHT"]

# The FFT bindings (the GPU image and its CPU identical image), connected once, at this module's import, never on
# a call. Every public function below is ONE native call of the door, `x_fft_call(op, args, context)`
# (bindings/x_fft_door.mojo): it reads the arguments, admits the buffers and the device, and runs the transform.
_fft_bridge.connect_bindings("_mojolearn_x_fft")
_CONTEXT = _fft_bridge.shared_context()


def _connect():
    # glue: the door of the selected tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_fft"][_fft_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.fft needs the compiled _mojolearn_x_fft binding: " + reason)
        return unavailable
    return record[0].x_fft_call


_DOOR = _connect()


def fft(a, n=None, axis=-1, norm=None, out=None, *, device=None, pairs=False):
    """One-dimensional discrete Fourier transform, as `numpy.fft.fft`.

    Parameters
    ----------
    a : array
        Complex or real input.
    n : int, optional
        Length of the transform. The input is cropped or zero-padded along `axis` to `n`; by default its length.
    axis : int, default -1
        Axis to transform.
    norm : {"backward", "ortho", "forward"}, optional
        Scaling: "backward" (the default) does not scale the forward transform, "ortho" scales it by
        ``1/sqrt(n)``, "forward" by ``1/n``.
    out : complex64 array, optional
        Writable C-contiguous destination of the result's shape.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.
    pairs : bool, default False
        Take and return complex values as float32 arrays whose last axis of 2 holds the real and imaginary
        parts (that axis is not counted by `axis`).

    Returns
    -------
    mojolearn.Array
        The complex64 result, of shape ``a.shape`` with `axis` of length `n`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> z = np.zeros(8, dtype=np.complex64)
    >>> z[1] = 1.0
    >>> spectrum = np.asarray(fft.fft(z))
    """
    return _DOOR(1, (a, n, axis, norm, out, device, pairs), _CONTEXT)


def ifft(a, n=None, axis=-1, norm=None, out=None, *, device=None, pairs=False):
    """One-dimensional inverse discrete Fourier transform, as `numpy.fft.ifft`.

    Takes the parameters of `fft`. With the default ``norm="backward"`` the result is scaled by ``1/n``, so
    ``ifft(fft(a))`` returns `a` to float32 rounding.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> z = np.random.default_rng(0).standard_normal(6).astype(np.float32)
    >>> back = np.asarray(fft.ifft(fft.fft(z)))
    """
    return _DOOR(2, (a, n, axis, norm, out, device, pairs), _CONTEXT)


def rfft(a, n=None, axis=-1, norm=None, out=None, *, device=None, pairs=False):
    """Discrete Fourier transform of real input, as `numpy.fft.rfft`.

    Parameters
    ----------
    a : array
        Real input (a complex input is refused, as numpy refuses it).
    n, axis, norm, out, device, pairs
        As for `fft`; `n` is the number of real points transformed.

    Returns
    -------
    mojolearn.Array
        The ``n // 2 + 1`` non-negative frequency terms along `axis`, complex64.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> x = np.cos(np.arange(16, dtype=np.float32))
    >>> half = np.asarray(fft.rfft(x))
    """
    return _DOOR(3, (a, n, axis, norm, out, device, pairs), _CONTEXT)


def irfft(a, n=None, axis=-1, norm=None, out=None, *, device=None, pairs=False):
    """Inverse of `rfft`, as `numpy.fft.irfft`.

    Parameters
    ----------
    a : array
        The non-negative frequency terms of a Hermitian-symmetric spectrum (complex, or real).
    n : int, optional
        Length of the real output; by default ``2 * (m - 1)`` for `m` input terms. The input is cropped or
        zero-padded to ``n // 2 + 1`` terms. The imaginary parts of the zero-frequency term and, for even `n`, of the
        Nyquist term are ignored.
    axis, norm, out, device, pairs
        As for `fft`; "backward" scales by ``1/n``; `out` is float32.

    Returns
    -------
    mojolearn.Array
        The real float32 result, with `axis` of length `n`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> x = np.random.default_rng(1).standard_normal(10).astype(np.float32)
    >>> back = np.asarray(fft.irfft(fft.rfft(x), n=10))
    """
    return _DOOR(4, (a, n, axis, norm, out, device, pairs), _CONTEXT)


def hfft(a, n=None, axis=-1, norm=None, out=None, *, device=None, pairs=False):
    """Transform of a Hermitian-symmetric signal given by its first half, as `numpy.fft.hfft`.

    Equal to ``irfft(conj(a), n)`` with the direction of `norm` swapped: the default "backward" does not scale.
    Takes the parameters of `irfft` and returns a real float32 array.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> half = np.zeros(5, dtype=np.complex64)
    >>> half[0] = 1.0
    >>> signal = np.asarray(fft.hfft(half))
    """
    return _DOOR(5, (a, n, axis, norm, out, device, pairs), _CONTEXT)


def ihfft(a, n=None, axis=-1, norm=None, out=None, *, device=None, pairs=False):
    """Inverse of `hfft`, as `numpy.fft.ihfft`.

    Equal to ``conj(rfft(a, n))`` with the direction of `norm` swapped: the default "backward" scales by ``1/n``.
    Takes real input and returns the ``n // 2 + 1`` complex64 terms.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> x = np.arange(8, dtype=np.float32)
    >>> half = np.asarray(fft.ihfft(x))
    """
    return _DOOR(6, (a, n, axis, norm, out, device, pairs), _CONTEXT)


def fftn(a, s=None, axes=None, norm=None, out=None, *, device=None, pairs=False):
    """N-dimensional discrete Fourier transform, as `numpy.fft.fftn`.

    Parameters
    ----------
    a : array
        Complex or real input.
    s : sequence of ints, optional
        Lengths of the transform along `axes`; each axis is cropped or zero-padded to its length. ``-1`` keeps the
        input's length. By default the input's lengths.
    axes : sequence of ints, optional
        Axes to transform; by default the last ``len(s)`` axes, or all axes when `s`
        is not given. An axis named twice is transformed twice.
    norm, out, device, pairs
        As for `fft`; the scale uses the product of the transformed lengths.

    Returns
    -------
    mojolearn.Array
        The complex64 result.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> z = np.random.default_rng(2).standard_normal((4, 6)).astype(np.complex64)
    >>> spectrum = np.asarray(fft.fftn(z))
    """
    return _DOOR(7, (a, s, axes, norm, out, device, pairs), _CONTEXT)


def ifftn(a, s=None, axes=None, norm=None, out=None, *, device=None, pairs=False):
    """N-dimensional inverse discrete Fourier transform, as `numpy.fft.ifftn`. Takes the parameters of `fftn`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> z = np.random.default_rng(3).standard_normal((4, 5)).astype(np.complex64)
    >>> back = np.asarray(fft.ifftn(fft.fftn(z)))
    """
    return _DOOR(8, (a, s, axes, norm, out, device, pairs), _CONTEXT)


def rfftn(a, s=None, axes=None, norm=None, out=None, *, device=None, pairs=False):
    """N-dimensional discrete Fourier transform of real input, as `numpy.fft.rfftn`.

    The last of `axes` is transformed as by `rfft` (it keeps ``s[-1] // 2 + 1`` terms), the others as by `fft`.
    Takes real input and the parameters of `fftn`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> image = np.random.default_rng(4).standard_normal((8, 8)).astype(np.float32)
    >>> spectrum = np.asarray(fft.rfftn(image))
    """
    return _DOOR(9, (a, s, axes, norm, out, device, pairs), _CONTEXT)


def irfftn(a, s=None, axes=None, norm=None, out=None, *, device=None, pairs=False):
    """Inverse of `rfftn`, as `numpy.fft.irfftn`.

    `s` gives the lengths of the real output along `axes`; by default the input's lengths, except the last, which
    is ``2 * (m - 1)``. Takes complex (or real) input and returns a real float32 array.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> image = np.random.default_rng(5).standard_normal((6, 8)).astype(np.float32)
    >>> back = np.asarray(fft.irfftn(fft.rfftn(image), s=image.shape))
    """
    return _DOOR(10, (a, s, axes, norm, out, device, pairs), _CONTEXT)


def fft2(a, s=None, axes=(-2, -1), norm=None, out=None, *, device=None, pairs=False):
    """Two-dimensional discrete Fourier transform, as `numpy.fft.fft2`: `fftn` over the last two axes by default.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> z = np.random.default_rng(6).standard_normal((4, 4)).astype(np.complex64)
    >>> spectrum = np.asarray(fft.fft2(z))
    """
    return _DOOR(11, (a, s, axes, norm, out, device, pairs), _CONTEXT)


def ifft2(a, s=None, axes=(-2, -1), norm=None, out=None, *, device=None, pairs=False):
    """Two-dimensional inverse discrete Fourier transform, as `numpy.fft.ifft2`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> z = np.random.default_rng(7).standard_normal((3, 5)).astype(np.complex64)
    >>> back = np.asarray(fft.ifft2(fft.fft2(z)))
    """
    return _DOOR(12, (a, s, axes, norm, out, device, pairs), _CONTEXT)


def rfft2(a, s=None, axes=(-2, -1), norm=None, out=None, *, device=None, pairs=False):
    """Two-dimensional discrete Fourier transform of real input, as `numpy.fft.rfft2`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> image = np.ones((4, 6), dtype=np.float32)
    >>> spectrum = np.asarray(fft.rfft2(image))
    """
    return _DOOR(13, (a, s, axes, norm, out, device, pairs), _CONTEXT)


def irfft2(a, s=None, axes=(-2, -1), norm=None, out=None, *, device=None, pairs=False):
    """Inverse of `rfft2`, as `numpy.fft.irfft2`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> image = np.random.default_rng(8).standard_normal((4, 6)).astype(np.float32)
    >>> back = np.asarray(fft.irfft2(fft.rfft2(image), s=(4, 6)))
    """
    return _DOOR(14, (a, s, axes, norm, out, device, pairs), _CONTEXT)


def fftfreq(n, d=1.0, *, device=None):
    """Sample frequencies of `fft`, as `numpy.fft.fftfreq`: ``[0, 1, ..., (n - 1) // 2, -(n // 2), ..., -1] / (d n)``.

    Parameters
    ----------
    n : int
        Window length.
    d : float, default 1.0
        Sample spacing.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32 of length `n`.

    Examples
    --------
    >>> from mojolearn import fft
    >>> freqs = fft.fftfreq(8, d=0.1)
    """
    return _DOOR(15, (n, d, device), _CONTEXT)


def rfftfreq(n, d=1.0, *, device=None):
    """Sample frequencies of `rfft`, as `numpy.fft.rfftfreq`: ``[0, 1, ..., n // 2] / (d n)``.

    Takes the parameters of `fftfreq` and returns float32 of length ``n // 2 + 1``.

    Examples
    --------
    >>> from mojolearn import fft
    >>> freqs = fft.rfftfreq(8)
    """
    return _DOOR(16, (n, d, device), _CONTEXT)


def fftshift(x, axes=None, *, device=None):
    """Shift the zero-frequency term to the centre, as `numpy.fft.fftshift`.

    Parameters
    ----------
    x : array
        Input: a complex array is shifted as complex values (complex64 result), a real one returns float32.
    axes : int or sequence of ints, optional
        Axes to shift, by ``len // 2`` each; by default all axes.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The shifted array, of the shape of `x`.

    Examples
    --------
    >>> from mojolearn import fft
    >>> centred = fft.fftshift(fft.fftfreq(6))
    """
    return _DOOR(17, (x, axes, device), _CONTEXT)


def ifftshift(x, axes=None, *, device=None):
    """Inverse of `fftshift`, as `numpy.fft.ifftshift`. Takes the parameters of `fftshift`.

    Examples
    --------
    >>> from mojolearn import fft
    >>> freqs = fft.ifftshift(fft.fftshift(fft.fftfreq(7)))
    """
    return _DOOR(18, (x, axes, device), _CONTEXT)


class RealSHT:
    """Forward scalar spherical harmonic transform of real fields, as torch-harmonics' `RealSHT`.

    A field sampled on `nlat` latitudes (from the north pole down) and `nlon` equally spaced longitudes becomes its
    coefficients ``a[l, m]`` for degrees ``l < lmax`` and orders ``m < mmax``. The longitude part is `rfft`; the
    associated Legendre functions are computed once, when the object is made, by a stable recurrence.

    Parameters
    ----------
    nlat, nlon : int
        Grid size: latitudes and longitudes.
    lmax : int, optional
        Number of degrees; by default `nlat` (``nlat - 1`` on the "lobatto" grid, as torch-harmonics). 0 takes
        the default.
    mmax : int, optional
        Number of orders, at most ``nlon // 2 + 1`` (the default; 0 takes it).
    grid : {"equiangular", "legendre-gauss", "lobatto"}, default "equiangular"
        Latitudes: equally spaced with the poles (Clenshaw-Curtis weights), the Gauss-Legendre nodes, or the
        Gauss-Lobatto-Legendre nodes (the poles included).
    norm : {"ortho", "four-pi", "schmidt"}, default "ortho"
        Normalization of the spherical harmonics.
    csphase : bool, default True
        Include the Condon-Shortley phase ``(-1)**m``.
    device : {None, "gpu", "cpu"}, default None
        Where the transforms of this object run.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> sht = fft.RealSHT(16, 32, grid="legendre-gauss")
    >>> field = np.random.default_rng(0).standard_normal((16, 32)).astype(np.float32)
    >>> coeffs = np.asarray(sht(field))
    """

    def __init__(self, nlat, nlon, lmax=None, mmax=None, grid="equiangular", norm="ortho", csphase=True, *,
                 device=None):
        _DOOR(19, (self, nlat, nlon, lmax, mmax, grid, norm, csphase, False, device), _CONTEXT)

    def __call__(self, x, *, pairs=False):
        """The coefficients of `x`.

        Parameters
        ----------
        x : array, shape (..., nlat, nlon)
            Real fields; leading axes are a batch.
        pairs : bool, default False
            Return the coefficients as float32 with a last axis of 2 holding the real and imaginary parts.

        Returns
        -------
        mojolearn.Array
            Complex64 coefficients of shape ``(..., lmax, mmax)``, for float64 input too (torch-harmonics
            follows the input's precision).
        """
        return _DOOR(20, (self, x, pairs), _CONTEXT)


class InverseRealSHT:
    """Inverse scalar spherical harmonic transform to real fields, as torch-harmonics' `InverseRealSHT`.

    Takes the parameters of `RealSHT`; ``InverseRealSHT(...)(RealSHT(...)(x))`` returns a band-limited `x` to float32
    rounding on the Gauss-Legendre grid.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> isht = fft.InverseRealSHT(16, 32, grid="legendre-gauss")
    >>> coeffs = np.zeros((16, 17), dtype=np.complex64)
    >>> coeffs[0, 0] = 1.0
    >>> field = np.asarray(isht(coeffs))
    """

    def __init__(self, nlat, nlon, lmax=None, mmax=None, grid="equiangular", norm="ortho", csphase=True, *,
                 device=None):
        _DOOR(19, (self, nlat, nlon, lmax, mmax, grid, norm, csphase, True, device), _CONTEXT)

    def __call__(self, x, *, pairs=False):
        """The fields of the coefficients `x`.

        Parameters
        ----------
        x : complex array, shape (..., lmax, mmax)
            Complex coefficients; leading axes are a batch.
        pairs : bool, default False
            Take the coefficients as float32 of shape ``(..., lmax, mmax, 2)`` holding the real and imaginary
            parts.

        Returns
        -------
        mojolearn.Array
            Real fields, float32 of shape ``(..., nlat, nlon)``.
        """
        return _DOOR(20, (self, x, pairs), _CONTEXT)


class RealVectorSHT:
    """Forward vector spherical harmonic transform of real tangent fields, as torch-harmonics' `RealVectorSHT`.

    A tangent vector field given by its two components (``theta``, pointing south, and ``phi``, pointing east) on
    `nlat` latitudes and `nlon` longitudes becomes its spheroidal and toroidal coefficients for degrees
    ``l < lmax`` and orders ``m < mmax``. The longitude part is `rfft`; the derivative of the associated Legendre
    functions and their quotient by ``sin(theta)`` are computed once, when the object is made, and folded with the
    quadrature weights and ``1 / (l (l + 1))``.

    Parameters
    ----------
    nlat, nlon : int
        Grid size: latitudes and longitudes.
    lmax : int, optional
        Number of degrees; by default `nlat` (``nlat - 1`` on the "lobatto" grid, as torch-harmonics). 0 takes
        the default.
    mmax : int, optional
        Number of orders, at most ``nlon // 2 + 1`` (the default).
    grid : {"equiangular", "legendre-gauss", "lobatto"}, default "equiangular"
        Latitudes, as in `RealSHT`.
    norm : {"ortho", "four-pi", "schmidt"}, default "ortho"
        Normalization of the spherical harmonics.
    csphase : bool, default True
        Include the Condon-Shortley phase ``(-1)**m``.
    device : {None, "gpu", "cpu"}, default None
        Where the transforms of this object run.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> vsht = fft.RealVectorSHT(16, 32, grid="legendre-gauss")
    >>> wind = np.random.default_rng(0).standard_normal((2, 16, 32)).astype(np.float32)
    >>> coeffs = np.asarray(vsht(wind))
    >>> coeffs.shape
    (2, 16, 17)
    """

    def __init__(self, nlat, nlon, lmax=None, mmax=None, grid="equiangular", norm="ortho", csphase=True, *,
                 device=None):
        _DOOR(21, (self, nlat, nlon, lmax, mmax, grid, norm, csphase, False, device), _CONTEXT)

    def __call__(self, x, *, pairs=False):
        """The spheroidal and toroidal coefficients of `x`.

        Parameters
        ----------
        x : array, shape (..., 2, nlat, nlon)
            Real vector fields: the theta and phi components on the axis before the last two; leading axes are a
            batch.
        pairs : bool, default False
            Return the coefficients as float32 with a last axis of 2 holding the real and imaginary parts.

        Returns
        -------
        mojolearn.Array
            Complex64 coefficients of shape ``(..., 2, lmax, mmax)``: spheroidal, then toroidal.
        """
        return _DOOR(22, (self, x, pairs), _CONTEXT)


class InverseRealVectorSHT:
    """Inverse vector spherical harmonic transform to real tangent fields, as torch-harmonics'
    `InverseRealVectorSHT`.

    Takes the parameters of `RealVectorSHT`; ``InverseRealVectorSHT(...)(RealVectorSHT(...)(v))`` returns a
    band-limited tangent field `v` to float32 rounding on the Gauss-Legendre grid.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import fft
    >>> ivsht = fft.InverseRealVectorSHT(16, 32, grid="legendre-gauss")
    >>> coeffs = np.zeros((2, 16, 17), dtype=np.complex64)
    >>> coeffs[0, 1, 0] = 1.0
    >>> wind = np.asarray(ivsht(coeffs))
    >>> wind.shape
    (2, 16, 32)
    """

    def __init__(self, nlat, nlon, lmax=None, mmax=None, grid="equiangular", norm="ortho", csphase=True, *,
                 device=None):
        _DOOR(21, (self, nlat, nlon, lmax, mmax, grid, norm, csphase, True, device), _CONTEXT)

    def __call__(self, x, *, pairs=False):
        """The tangent fields of the coefficients `x`.

        Parameters
        ----------
        x : complex array, shape (..., 2, lmax, mmax)
            Spheroidal and toroidal coefficients on the axis before the last two; leading axes are a batch.
        pairs : bool, default False
            Take the coefficients as float32 of shape ``(..., 2, lmax, mmax, 2)`` holding the real and imaginary
            parts.

        Returns
        -------
        mojolearn.Array
            Real fields, float32 of shape ``(..., 2, nlat, nlon)``: the theta and phi components.
        """
        return _DOOR(22, (self, x, pairs), _CONTEXT)
