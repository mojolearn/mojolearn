# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE FFT LANES (mojolearn.fft, lane fft-1, 2026-11-29). Loaded after functions.py (id order), whose
# `_functions_*` helpers they call at run time. Each lane calls the public functions through `ml` with no device=
# (the harness's device-bound view passes it) and hands its digests to `_functions_resident` with the "scalar"
# form: the FFT functions take host buffers only, so the host-input call is the whole answer on both sides.
#
# LIGHT, DEDICATED FIXTURES (AGENTS.md "Verification has light fixtures"): a few rows of at most 30 points, each
# code path reached once: every radix (8 = 4 x 2, 12 = 4 x 3, 15 = 3 x 5, 30 = 2 x 3 x 5), Bluestein (7, 11),
# crop and zero-pad, an inner axis, the three norms; the real, Hermitian and n-dimensional forms; the helpers on
# odd shapes (a roll by d // 2 differs from one by -(d // 2) only for odd d). Values are bounded fixture columns
# (tanh) plus a hashed stream, so no fixture makes them constant.


def _fft_pairs(X, rows, n, seed):
    """A complex (rows, n) array as float32 (rows, n, 2) pairs (the `pairs=True` form)."""
    return np.ascontiguousarray(_functions_mat(X, rows, 2 * n, seed).reshape(rows, n, 2))


def _fft_c(X, rows, n, seed):
    """A complex64 (rows, n) array, numpy's own input form (lane fft-2): the same words as `_fft_pairs`."""
    return np.ascontiguousarray(_fft_pairs(X, rows, n, seed)).view(np.complex64)[..., 0]


@lane("fn-fft-c2c")
def _(ml, X, yc, yr, Xh=None):
    """fft and ifft: lengths 8, 12, 15, 30 (radix 4+2, 4+3, 3+5, 2+3+5) and 7 (Bluestein), n cropping 8 to 6 and
    padding to 10, axis 0 (an inner axis), norm ortho and forward."""
    z8 = _fft_c(X, 3, 8, "fn-fft:z8")
    z12 = _fft_c(X, 2, 12, "fn-fft:z12")
    z15 = _fft_c(X, 2, 15, "fn-fft:z15")
    z30 = _fft_c(X, 1, 30, "fn-fft:z30")
    z7 = _fft_c(X, 2, 7, "fn-fft:z7")
    return _functions_resident(ml, "fft.fft", lambda p: dict(
        r8=_functions_d(ml.fft.fft(p(z8))),
        r12=_functions_d(ml.fft.fft(p(z12))),
        r15=_functions_d(ml.fft.fft(p(z15))),
        r30=_functions_d(ml.fft.fft(p(z30))),
        blue=_functions_d(ml.fft.fft(p(z7))),
        crop=_functions_d(ml.fft.fft(p(z8), n=6)),
        pad=_functions_d(ml.fft.fft(p(z8), n=10)),
        axis0=_functions_d(ml.fft.fft(p(z8), axis=0)),
        ortho=_functions_d(ml.fft.fft(p(z12), norm="ortho")),
        forward=_functions_d(ml.fft.fft(p(z15), norm="forward")),
        inv=_functions_d(ml.fft.ifft(p(z12))),
        inv_blue=_functions_d(ml.fft.ifft(p(z7), norm="ortho")),
        # lane fft-2: a real input promoted (even: the half-size pass, odd: the full one), complex128 converted
        # once, and the pairs=True form
        real_even=_functions_d(ml.fft.fft(p(_functions_mat(X, 2, 12, "fn-fft:r12")))),
        real_odd_inv=_functions_d(ml.fft.ifft(p(_functions_mat(X, 2, 15, "fn-fft:r15")))),
        wide=_functions_d(ml.fft.fft(p(z12.astype(np.complex128)))),
        pairs=_functions_d(ml.fft.fft(p(_fft_pairs(X, 2, 12, "fn-fft:z12")), pairs=True)),
        # lane verify-endpoints-1: Array.real / Array.imag (bindings/array_native_door.mojo `_real`, `_imag`) on a
        # complex64 result, and on a real Array (a view of itself; zeros), which no part read
        parts=_fft_parts(ml.fft.fft(p(z8))),
        real_parts=_fft_parts(ml.fft.fftfreq(8))), form="scalar")


def _fft_parts(r):
    """The digest of a mojolearn.Array's `real` and `imag` parts."""
    return _functions_d(r.real, r.imag)


@lane("fn-fft-real")
def _(ml, X, yc, yr, Xh=None):
    """rfft (12 at half size, 14 at half size through Bluestein, 11 through Bluestein at full size), irfft to an
    even, an odd and a Bluestein half-size length, hfft, ihfft (lane fft-2: the half-size real passes)."""
    x12 = _functions_mat(X, 2, 12, "fn-fft:x12")
    x11 = _functions_mat(X, 2, 11, "fn-fft:x11")
    h7 = _fft_c(X, 2, 7, "fn-fft:h7")
    return _functions_resident(ml, "fft.rfft", lambda p: dict(
        rfft=_functions_d(ml.fft.rfft(p(x12))),
        rfft_blue=_functions_d(ml.fft.rfft(p(x11))),
        rfft_half_blue=_functions_d(ml.fft.rfft(p(_functions_mat(X, 2, 14, "fn-fft:x14")))),
        irfft_half_blue=_functions_d(ml.fft.irfft(p(h7), n=14)),
        irfft_even=_functions_d(ml.fft.irfft(p(h7))),
        irfft_odd=_functions_d(ml.fft.irfft(p(h7), n=13)),
        hfft=_functions_d(ml.fft.hfft(p(h7), n=12)),
        ihfft=_functions_d(ml.fft.ihfft(p(x11)))), form="scalar")


@lane("fn-fft-nd")
def _(ml, X, yc, yr, Xh=None):
    """fft2, ifft2, rfft2, irfft2, fftn over two of three axes, ifftn with s, rfftn and irfftn with s."""
    a = np.ascontiguousarray(_functions_mat(X, 4, 12, "fn-fft:a").reshape(4, 6, 2)).view(np.complex64)[..., 0]
    b = np.ascontiguousarray(_functions_mat(X, 3, 20, "fn-fft:b").reshape(3, 2, 5, 2)).view(np.complex64)[..., 0]
    img = _functions_mat(X, 6, 8, "fn-fft:img")
    return _functions_resident(ml, "fft.fftn", lambda p: dict(
        fft2=_functions_d(ml.fft.fft2(p(a))),
        ifft2=_functions_d(ml.fft.ifft2(p(a), s=(3, 8))),
        fftn=_functions_d(ml.fft.fftn(p(b), axes=(0, 2))),
        ifftn=_functions_d(ml.fft.ifftn(p(b), s=(4, 5), axes=(0, 2))),
        rfft2=_functions_d(ml.fft.rfft2(p(img))),
        irfft2=_functions_d(ml.fft.irfft2(ml.fft.rfft2(p(img)), s=(6, 8))),
        rfftn=_functions_d(ml.fft.rfftn(p(img), s=(5, 7))),
        irfftn=_functions_d(ml.fft.irfftn(p(a), s=(4, 9)))), form="scalar")


@lane("fn-fft-helpers")
def _(ml, X, yc, yr, Xh=None):
    """fftfreq, rfftfreq, and fftshift / ifftshift on an odd (5, 7) array, all axes and one axis, and on a complex
    (3, 5) array (whole pairs moved; lane fft-2)."""
    g = _functions_mat(X, 5, 7, "fn-fft:g")
    return _functions_resident(ml, "fft.fftshift", lambda p: dict(
        fftfreq=_functions_d(ml.fft.fftfreq(9, d=0.25)),
        rfftfreq=_functions_d(ml.fft.rfftfreq(10)),
        shift=_functions_d(ml.fft.fftshift(p(g))),
        ishift=_functions_d(ml.fft.ifftshift(p(g), axes=1)),
        cshift=_functions_d(ml.fft.fftshift(p(_fft_c(X, 3, 5, "fn-fft:cs"))))), form="scalar")



@lane("fn-fft-sht")
def _(ml, X, yc, yr, Xh=None):
    """RealSHT and InverseRealSHT: a (2, 6, 12) batch of fields on the Gauss-Legendre grid (ortho), on the
    equiangular grid (schmidt, no Condon-Shortley phase, lmax 5, mmax 4), and the inverse of a (5, 7) coefficient
    block (four-pi). The tables are made once per object; each call is one transform. Parts vector and
    vector_inverse (lane ref-gaps-2): RealVectorSHT / InverseRealVectorSHT on the same grids; arm
    coverage-fft-vsht-term (the toroidal term's sign) moves only them."""
    fields = np.ascontiguousarray(_functions_mat(X, 12, 12, "fn-fft:sht").reshape(2, 6, 12))
    coeffs = _fft_c(X, 5, 7, "fn-fft:sht-c")
    gl = ml.fft.RealSHT(6, 12, grid="legendre-gauss")
    eq = ml.fft.RealSHT(6, 12, lmax=5, mmax=4, grid="equiangular", norm="schmidt", csphase=False)
    inv = ml.fft.InverseRealSHT(6, 12, lmax=5, mmax=7, grid="legendre-gauss", norm="four-pi")
    lob = ml.fft.RealSHT(6, 12, grid="lobatto")  # lane fft-2: the Gauss-Lobatto grid
    # lane ref-gaps-2: the vector transforms, the (2, 6, 12) fields read as one (theta, phi) vector field, and the
    # inverse of a (2, 5, 7) spheroidal / toroidal block (the coefficient block twice, the second conjugated)
    vgl = ml.fft.RealVectorSHT(6, 12, grid="legendre-gauss")
    veq = ml.fft.RealVectorSHT(6, 12, lmax=5, mmax=4, grid="equiangular", norm="schmidt", csphase=False)
    vinv = ml.fft.InverseRealVectorSHT(6, 12, lmax=5, mmax=7, grid="legendre-gauss", norm="four-pi")
    vcoeffs = np.ascontiguousarray(np.stack([coeffs, np.conj(coeffs)]))
    return _functions_resident(ml, "fft.RealSHT", lambda p: dict(
        gauss=_functions_d(gl(p(fields))),
        equi=_functions_d(eq(p(fields))),
        inverse=_functions_d(inv(p(coeffs))),
        lobatto=_functions_d(lob(p(fields))),
        # lane audit-verify (2026-11-29): the float32 (real, imaginary) pairs output, which no part reached
        pairs=_functions_d(gl(p(fields), pairs=True)),
        vector=_functions_d(vgl(p(fields)), veq(p(fields))),
        vector_inverse=_functions_d(vinv(p(vcoeffs)))), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-fft-c2c", "fn-fft-real", "fn-fft-nd", "fn-fft-helpers", "fn-fft-sht")
