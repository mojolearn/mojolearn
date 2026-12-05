# SPDX-License-Identifier: Apache-2.0
"""mojolearn.fft at the Python API boundary (lane fft-1, 2026-11-29; numpy's call shape, lane fft-2): what each
function admits, refuses and returns, with numpy.fft as the independent oracle for the values (float32 tolerances)
and for the call shape (complex64 and real inputs, complex64 and float32 results). The kernels' numerical checks are
native (checks/native_tests/x_fft_check.mojo)."""
import numpy as np
import pytest

from mojolearn import fft


def _pairs(z):
    """A complex array as float32 (..., 2) pairs (the pairs=True form)."""
    z = np.asarray(z, dtype=np.complex64)
    return np.ascontiguousarray(z.view(np.float32).reshape(z.shape + (2,)))


def _c(r):
    """A complex result as numpy reads it: complex64, without a copy."""
    a = np.asarray(r, copy=False)
    assert a.dtype == np.complex64, a.dtype
    return a


def _close(got, want, tol=2e-5):
    want = np.asarray(want)
    scale = max(1.0, float(np.max(np.abs(want)))) if want.size else 1.0
    np.testing.assert_allclose(got, want, rtol=0, atol=tol * scale)


_RNG = np.random.default_rng(20261129)


def _z(*shape):
    return (_RNG.standard_normal(shape) + 1j * _RNG.standard_normal(shape)).astype(np.complex64)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 11, 12, 14, 15, 16, 30, 64, 97, 100])
def test_fft_ifft_match_numpy(n):
    z = _z(3, n)
    _close(_c(fft.fft(z)), np.fft.fft(z))
    _close(_c(fft.ifft(z)), np.fft.ifft(z))


@pytest.mark.parametrize("n", [1, 2, 6, 7, 12, 14, 15])
def test_real_input_is_promoted(n):
    """numpy.fft.fft of a real array: complex with zero imaginary parts (even lengths run at half size)."""
    x = _RNG.standard_normal((2, n)).astype(np.float32)
    _close(_c(fft.fft(x)), np.fft.fft(x))
    _close(_c(fft.ifft(x)), np.fft.ifft(x))
    _close(_c(fft.fftn(x)), np.fft.fftn(x))


def test_other_dtypes_are_converted_once():
    z = _z(2, 12)
    _close(_c(fft.fft(z.astype(np.complex128))), np.fft.fft(z))
    x = _RNG.standard_normal((2, 10))
    _close(_c(fft.rfft(x)), np.fft.rfft(x.astype(np.float32)))
    _close(_c(fft.fft(np.arange(8))), np.fft.fft(np.arange(8)))
    _close(_c(fft.fft([1.0, 2.0, 3.0])), np.fft.fft([1.0, 2.0, 3.0]))


def test_strided_complex64_input():
    z = _z(4, 16)[:, ::2]
    _close(_c(fft.fft(z)), np.fft.fft(z))


def test_pairs_form():
    z = _z(3, 12)
    got = np.asarray(fft.fft(_pairs(z), pairs=True))
    assert got.dtype == np.float32 and got.shape == (3, 12, 2)
    _close(got[..., 0] + 1j * got[..., 1], np.fft.fft(z))
    back = np.asarray(fft.irfft(_pairs(np.fft.rfft(z.real)), pairs=True))
    assert back.dtype == np.float32
    _close(back, z.real)
    with pytest.raises(ValueError, match="last axis"):
        fft.fft(np.zeros((4, 3), dtype=np.float32), pairs=True)
    with pytest.raises(TypeError, match="pairs"):
        fft.fft(z, pairs=1)


@pytest.mark.parametrize("norm", [None, "backward", "ortho", "forward"])
def test_norms(norm):
    z = _z(2, 12)
    x = z.real.copy()
    _close(_c(fft.fft(z, norm=norm)), np.fft.fft(z, norm=norm))
    _close(_c(fft.ifft(z, norm=norm)), np.fft.ifft(z, norm=norm))
    _close(_c(fft.rfft(x, norm=norm)), np.fft.rfft(x, norm=norm))
    _close(np.asarray(fft.irfft(np.fft.rfft(x), norm=norm)), np.fft.irfft(np.fft.rfft(x), norm=norm))


def test_n_crop_pad_and_axis():
    z = _z(5, 8)
    _close(_c(fft.fft(z, n=6)), np.fft.fft(z, n=6))
    _close(_c(fft.fft(z, n=13)), np.fft.fft(z, n=13))
    _close(_c(fft.fft(z, axis=0)), np.fft.fft(z, axis=0))
    _close(_c(fft.fft(z, axis=-2)), np.fft.fft(z, axis=-2))


@pytest.mark.parametrize("n", [1, 2, 7, 10, 11, 14, 16])
def test_real_transforms(n):
    x = _RNG.standard_normal((2, n)).astype(np.float32)
    _close(_c(fft.rfft(x)), np.fft.rfft(x))
    _close(_c(fft.rfft(x, n=n + 3)), np.fft.rfft(x, n=n + 3))
    _close(_c(fft.ihfft(x)), np.fft.ihfft(x))
    _close(_c(fft.rfft(x.T.copy(), axis=0)), np.fft.rfft(x.T, axis=0))
    h = np.fft.rfft(x).astype(np.complex64)
    for m in (n, n + 1, 2 * n, None):
        if m is None and h.shape[-1] == 1:
            continue
        got = np.asarray(fft.irfft(h, n=m))
        assert got.dtype == np.float32
        _close(got, np.fft.irfft(h, n=m))
        _close(np.asarray(fft.hfft(h, n=m)), np.fft.hfft(h, n=m))


def test_n_dimensional():
    z = _z(3, 4, 5)
    x = _RNG.standard_normal((6, 8)).astype(np.float32)
    _close(_c(fft.fftn(z)), np.fft.fftn(z))
    _close(_c(fft.ifftn(z, axes=(0, 2))), np.fft.ifftn(z, axes=(0, 2)))
    _close(_c(fft.fftn(z, s=(4, 6), axes=(1, 2))), np.fft.fftn(z, s=(4, 6), axes=(1, 2)))
    _close(_c(fft.fft2(z)), np.fft.fft2(z))
    _close(_c(fft.ifft2(z, s=(3, 7))), np.fft.ifft2(z, s=(3, 7)))
    _close(_c(fft.rfft2(x)), np.fft.rfft2(x))
    _close(_c(fft.rfftn(x, s=(5, 7))), np.fft.rfftn(x, s=(5, 7)))
    h = np.fft.rfft2(x).astype(np.complex64)
    _close(np.asarray(fft.irfft2(h, s=x.shape)), np.fft.irfft2(h, s=x.shape))
    _close(np.asarray(fft.irfftn(h)), np.fft.irfftn(h))
    _close(_c(fft.fftn(z, axes=())), z)


def test_helpers():
    np.testing.assert_allclose(np.asarray(fft.fftfreq(9, d=0.25)), np.fft.fftfreq(9, d=0.25), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(fft.rfftfreq(10)), np.fft.rfftfreq(10), rtol=1e-6)
    g = np.arange(35, dtype=np.float32).reshape(5, 7)
    np.testing.assert_array_equal(np.asarray(fft.fftshift(g)), np.fft.fftshift(g))
    np.testing.assert_array_equal(np.asarray(fft.ifftshift(g, axes=1)), np.fft.ifftshift(g, axes=1))
    np.testing.assert_array_equal(np.asarray(fft.fftshift(g, axes=(0, 0))), np.fft.fftshift(g, axes=(0, 0)))
    z = _z(3, 5)
    np.testing.assert_array_equal(_c(fft.fftshift(z)), np.fft.fftshift(z))
    np.testing.assert_array_equal(_c(fft.ifftshift(z, axes=0)), np.fft.ifftshift(z, axes=0))


def test_out_is_written_and_returned():
    z = _z(2, 8)
    out = np.empty((2, 8), dtype=np.complex64)
    got = fft.fft(z, out=out)
    assert got is out
    _close(out, np.fft.fft(z))
    real_out = np.empty((2, 8), dtype=np.float32)
    assert fft.irfft(np.fft.rfft(z.real).astype(np.complex64), out=real_out) is real_out
    _close(real_out, z.real)
    with pytest.raises(ValueError, match="out has shape"):
        fft.fft(z, out=np.empty((2, 9), dtype=np.complex64))
    with pytest.raises(TypeError, match="complex64"):
        fft.fft(z, out=np.empty((2, 8), dtype=np.complex128))
    with pytest.raises(TypeError, match="float32"):
        fft.irfft(z, out=np.empty((2, 14), dtype=np.float64))


def test_devices_agree_bit_for_bit():
    z = _z(4, 21)
    x = _RNG.standard_normal((3, 22)).astype(np.float32)
    try:
        gpu = np.asarray(fft.fft(z, device="gpu"))
    except (ValueError, ImportError):
        pytest.skip("no GPU set in this installation")
    assert gpu.tobytes() == np.asarray(fft.fft(z, device="cpu")).tobytes()
    assert np.asarray(fft.rfft(x, device="gpu")).tobytes() == np.asarray(fft.rfft(x, device="cpu")).tobytes()
    h = np.asarray(fft.rfft(x, device="cpu"))
    assert np.asarray(fft.irfft(h, device="gpu")).tobytes() == np.asarray(fft.irfft(h, device="cpu")).tobytes()


def test_refusals():
    z = _z(2, 8)
    with pytest.raises(TypeError, match="real input"):
        fft.rfft(z)
    with pytest.raises(TypeError, match="real input"):
        fft.rfftn(z)
    with pytest.raises(ValueError, match="Invalid number of FFT data points"):
        fft.fft(z, n=0)
    with pytest.raises(ValueError, match="Invalid number of FFT data points"):
        fft.irfft(np.ones((2, 1), np.complex64))
    with pytest.raises(ValueError, match="Invalid norm value"):
        fft.fft(z, norm="unitary")
    with pytest.raises(ValueError, match="out of bounds"):
        fft.fft(z, axis=2)
    with pytest.raises(TypeError, match="integer"):
        fft.fft(z, n=4.0)
    with pytest.raises(ValueError, match="Shape and axes have different lengths"):
        fft.fftn(z, s=(8,), axes=(0, 1))
    with pytest.raises(ValueError, match="device"):
        fft.fft(z, device="tpu")
    with pytest.raises(ValueError, match="n must be a positive integer"):
        fft.fftfreq(0)


@pytest.mark.parametrize("grid", ["legendre-gauss", "equiangular", "lobatto"])
def test_sht_constant_field(grid):
    sht = fft.RealSHT(8, 16, grid=grid)
    lmax = 7 if grid == "lobatto" else 8  # torch_harmonics/sht.py:97: lmax or nlat - 1 on the Lobatto grid
    assert (sht.nlat, sht.nlon, sht.lmax, sht.mmax, sht.grid, sht.norm, sht.csphase) == (8, 16, lmax, 9, grid,
                                                                                         "ortho", True)
    assert fft.RealSHT(8, 16, lmax=0, mmax=0, grid=grid).lmax == lmax  # 0 takes the default, as `or` does
    field = np.full((2, 8, 16), 3.0, dtype=np.float32)
    a = _c(sht(field))
    assert a.shape == (2, lmax, 9)
    want = np.zeros_like(a)
    want[:, 0, 0] = 3.0 * np.sqrt(4 * np.pi)
    _close(a, want, tol=1e-5)
    # the object's table stays resident: a second call gives the same words
    assert _c(sht(field)).tobytes() == a.tobytes()
    p = np.asarray(sht(field, pairs=True))
    assert p.dtype == np.float32 and p.shape == (2, lmax, 9, 2)  # lmax: 2fa537c83d


@pytest.mark.parametrize("norm", ["ortho", "four-pi", "schmidt"])
def test_sht_roundtrip_band_limited(norm):
    nlat, nlon = 10, 20
    rng = np.random.default_rng(3)
    c = rng.standard_normal((nlat, nlat)) + 1j * rng.standard_normal((nlat, nlat))
    c[np.triu_indices(nlat, 1)] = 0  # orders above the degree
    c[:, 0] = c[:, 0].real
    c = c.astype(np.complex64)
    isht = fft.InverseRealSHT(nlat, nlon, mmax=nlat, grid="legendre-gauss", norm=norm)
    sht = fft.RealSHT(nlat, nlon, mmax=nlat, grid="legendre-gauss", norm=norm)
    field = np.asarray(isht(c))
    assert field.shape == (nlat, nlon) and field.dtype == np.float32
    _close(_c(sht(field)), c, tol=1e-4)
    assert np.asarray(isht(_pairs(c), pairs=True)).tobytes() == field.tobytes()


def test_sht_refusals():
    with pytest.raises(ValueError, match="grid"):
        fft.RealSHT(8, 16, grid="healpix")
    with pytest.raises(ValueError, match="norm"):
        fft.RealSHT(8, 16, norm="unit")
    with pytest.raises(ValueError, match="mmax"):
        fft.RealSHT(8, 16, mmax=10)
    with pytest.raises(TypeError, match="csphase"):
        fft.RealSHT(8, 16, csphase=1)
    with pytest.raises(ValueError, match="last axes"):
        fft.RealSHT(8, 16)(np.zeros((8, 15), dtype=np.float32))
    with pytest.raises(TypeError, match="real input"):
        fft.RealSHT(8, 16)(np.zeros((8, 16), dtype=np.complex64))
    with pytest.raises(TypeError, match="complex coefficients"):
        fft.InverseRealSHT(8, 16)(np.zeros((8, 9), dtype=np.float32))
    with pytest.raises(ValueError, match="device"):
        fft.RealSHT(8, 16, device="tpu")


def test_sht_lobatto_roundtrip():
    """The Gauss-Lobatto grid (lane fft-2) is exact for degrees up to 2 nlat - 3: a field band-limited to lmax =
    nlat - 1 comes back."""
    nlat, nlon = 9, 16
    rng = np.random.default_rng(5)
    lmax = nlat - 1
    c = rng.standard_normal((lmax, lmax)) + 1j * rng.standard_normal((lmax, lmax))
    c[np.triu_indices(lmax, 1)] = 0
    c[:, 0] = c[:, 0].real
    c = c.astype(np.complex64)
    isht = fft.InverseRealSHT(nlat, nlon, lmax=lmax, mmax=lmax, grid="lobatto")
    sht = fft.RealSHT(nlat, nlon, lmax=lmax, mmax=lmax, grid="lobatto")
    _close(_c(sht(np.asarray(isht(c)))), c, tol=1e-4)


def test_vector_sht_roundtrip_and_shapes():
    """RealVectorSHT / InverseRealVectorSHT (lane ref-gaps-2, torch-harmonics' names): (..., 2, nlat, nlon) real
    fields to (..., 2, lmax, mmax) complex coefficients and back, band-limited spheroidal and toroidal parts."""
    nlat, nlon, lmax = 10, 20, 8
    rng = np.random.default_rng(7)
    c = rng.standard_normal((3, 2, lmax, lmax)) + 1j * rng.standard_normal((3, 2, lmax, lmax))
    c[..., np.triu_indices(lmax, 1)[0], np.triu_indices(lmax, 1)[1]] = 0  # orders above the degree
    c[..., 0, :] = 0  # degree 0 has no vector harmonic
    c[..., 0] = c[..., 0].real
    c = c.astype(np.complex64)
    ivsht = fft.InverseRealVectorSHT(nlat, nlon, lmax=lmax, mmax=lmax, grid="legendre-gauss")
    vsht = fft.RealVectorSHT(nlat, nlon, lmax=lmax, mmax=lmax, grid="legendre-gauss")
    assert (vsht.nlat, vsht.nlon, vsht.lmax, vsht.mmax) == (nlat, nlon, lmax, lmax)
    field = np.asarray(ivsht(c))
    assert field.shape == (3, 2, nlat, nlon) and field.dtype == np.float32
    a = _c(vsht(field))
    assert a.shape == (3, 2, lmax, lmax)
    _close(a, c, tol=1e-4)
    # a pure toroidal (rotation) field has no spheroidal part, and the reverse
    t = np.zeros((2, lmax, lmax), np.complex64)
    t[1, 1, 0] = 1.0
    st = _c(vsht(np.asarray(ivsht(t))))
    _close(st[0], np.zeros_like(st[0]), tol=1e-5)
    # defaults follow torch-harmonics: lmax = nlat, mmax = nlon // 2 + 1
    d = fft.RealVectorSHT(6, 12)
    assert (d.lmax, d.mmax) == (6, 7)
    assert _c(d(np.zeros((2, 6, 12), np.float32))).shape == (2, 6, 7)


def test_vector_sht_refusals():
    with pytest.raises(ValueError, match="last axes"):
        fft.RealVectorSHT(8, 16)(np.zeros((8, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="last axes"):
        fft.RealVectorSHT(8, 16)(np.zeros((3, 8, 16), dtype=np.float32))
    with pytest.raises(TypeError, match="complex coefficients"):
        fft.InverseRealVectorSHT(8, 16)(np.zeros((2, 8, 9), dtype=np.float32))
    with pytest.raises(ValueError, match="grid"):
        fft.RealVectorSHT(8, 16, grid="healpix")


def test_complex_result_array_behaves_like_numpy():
    """A complex result is a mojolearn Array of dtype '<c8' (lane fft-3): every method a user of it reaches for
    gives numpy's answer for the same words, or refuses in words naming the alternative."""
    import copy
    import pickle
    import sys

    from mojolearn import Array

    z = _z(3, 4)
    r = fft.fft(z)
    want = np.asarray(r)  # numpy's view of the same words
    assert (r.dtype, r.shape, r.ndim, r.size, r.itemsize, r.nbytes) == ("<c8", (3, 4), 2, 12, 8, 96)
    assert repr(r) == "Array(shape=(3, 4), dtype='<c8')"
    assert len(r) == 3
    assert r.tolist() == want.tolist()
    assert isinstance(r[1, 2], complex) and r[1, 2] == want[1, 2]
    assert r[-1, -1] == want[-1, -1]
    np.testing.assert_array_equal(np.asarray(r[1]), want[1])
    np.testing.assert_array_equal(np.asarray(r[:, 1:3]), want[:, 1:3])
    np.testing.assert_array_equal(np.asarray(r[::-1, ::2]), want[::-1, ::2])
    assert [list(row) for row in r] == want.tolist()
    for clone in (r.copy(), copy.copy(r), copy.deepcopy(r), pickle.loads(pickle.dumps(r))):
        assert clone.dtype == "<c8"
        np.testing.assert_array_equal(np.asarray(clone), want)
    np.testing.assert_array_equal(np.asarray(r.reshape(-1)), want.reshape(-1))
    np.testing.assert_array_equal(np.asarray(r.ravel()), want.ravel())
    assert r.tobytes() == want.tobytes()
    assert r.real.dtype == "<f4" and r.imag.dtype == "<f4"
    np.testing.assert_array_equal(np.asarray(r.real), want.real)
    np.testing.assert_array_equal(np.asarray(r.imag), want.imag)
    assert r.sum() == pytest.approx(complex(want.astype(np.complex128).sum()), rel=1e-6, abs=1e-6)
    assert np.asarray(r == r.copy()).all() and not np.asarray(r != r.copy()).any()
    assert np.asarray(r == complex(want[0, 0])).tolist() == (want == want[0, 0]).tolist()
    assert bool(fft.fft(np.ones(1, np.complex64))) is True
    assert r.astype("complex64").dtype == "<c8"
    with pytest.raises(TypeError, match="imaginary"):
        r.astype("<f4")
    for name in ("min", "max", "argmax"):
        with pytest.raises(TypeError, match="complex64"):
            getattr(r, name)()
    if sys.version_info >= (3, 12):
        with pytest.raises(BufferError, match="complex64"):
            memoryview(r)
    # real and imag on a real Array, as numpy answers them
    a = Array.from_list([1.0, -2.0], "<f4")
    assert a.real.tolist() == [1.0, -2.0] and a.imag.tolist() == [0.0, 0.0] and a.imag.dtype == "<f4"
