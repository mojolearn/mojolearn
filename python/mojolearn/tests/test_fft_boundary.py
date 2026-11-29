# SPDX-License-Identifier: Apache-2.0
"""mojolearn.fft at the Python API boundary (lane fft-1, 2026-11-29): what each function admits, refuses and
returns, with numpy.fft as the independent oracle (float32 tolerances). The kernels' numerical checks are native
(checks/native_tests/x_fft_check.mojo)."""
import numpy as np
import pytest

from mojolearn import fft


def _pairs(z):
    """A complex array as float32 (..., 2) pairs."""
    z = np.asarray(z, dtype=np.complex64)
    return np.ascontiguousarray(z.view(np.float32).reshape(z.shape + (2,)))


def _complex(r):
    """A float32 (..., 2) result as complex."""
    a = np.asarray(r)
    assert a.dtype == np.float32 and a.shape[-1] == 2
    return a[..., 0].astype(np.complex128) + 1j * a[..., 1]


def _close(got, want, tol=2e-5):
    want = np.asarray(want)
    scale = max(1.0, float(np.max(np.abs(want)))) if want.size else 1.0
    np.testing.assert_allclose(got, want, rtol=0, atol=tol * scale)


_RNG = np.random.default_rng(20261129)


def _z(*shape):
    return (_RNG.standard_normal(shape) + 1j * _RNG.standard_normal(shape)).astype(np.complex64)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 11, 12, 15, 16, 30, 64, 97, 100])
def test_fft_ifft_match_numpy(n):
    z = _z(3, n)
    _close(_complex(fft.fft(_pairs(z))), np.fft.fft(z))
    _close(_complex(fft.ifft(_pairs(z))), np.fft.ifft(z))


@pytest.mark.parametrize("norm", [None, "backward", "ortho", "forward"])
def test_norms(norm):
    z = _z(2, 12)
    _close(_complex(fft.fft(_pairs(z), norm=norm)), np.fft.fft(z, norm=norm))
    _close(_complex(fft.ifft(_pairs(z), norm=norm)), np.fft.ifft(z, norm=norm))


def test_n_crop_pad_and_axis():
    z = _z(5, 8)
    _close(_complex(fft.fft(_pairs(z), n=6)), np.fft.fft(z, n=6))
    _close(_complex(fft.fft(_pairs(z), n=13)), np.fft.fft(z, n=13))
    _close(_complex(fft.fft(_pairs(z), axis=0)), np.fft.fft(z, axis=0))
    _close(_complex(fft.fft(_pairs(z), axis=-2)), np.fft.fft(z, axis=-2))


@pytest.mark.parametrize("n", [1, 2, 7, 10, 11, 16])
def test_real_transforms(n):
    x = _RNG.standard_normal((2, n)).astype(np.float32)
    _close(_complex(fft.rfft(x)), np.fft.rfft(x))
    _close(_complex(fft.ihfft(x)), np.fft.ihfft(x))
    h = np.fft.rfft(x)
    for m in (n, n + 1, None):
        if m is None and h.shape[-1] == 1:
            continue
        got = np.asarray(fft.irfft(_pairs(h), n=m))
        assert got.dtype == np.float32
        _close(got, np.fft.irfft(h, n=m))
        _close(np.asarray(fft.hfft(_pairs(h), n=m)), np.fft.hfft(h, n=m))


def test_n_dimensional():
    z = _z(3, 4, 5)
    x = _RNG.standard_normal((6, 8)).astype(np.float32)
    _close(_complex(fft.fftn(_pairs(z))), np.fft.fftn(z))
    _close(_complex(fft.ifftn(_pairs(z), axes=(0, 2))), np.fft.ifftn(z, axes=(0, 2)))
    _close(_complex(fft.fftn(_pairs(z), s=(4, 6), axes=(1, 2))), np.fft.fftn(z, s=(4, 6), axes=(1, 2)))
    _close(_complex(fft.fft2(_pairs(z))), np.fft.fft2(z))
    _close(_complex(fft.ifft2(_pairs(z), s=(3, 7))), np.fft.ifft2(z, s=(3, 7)))
    _close(_complex(fft.rfft2(x)), np.fft.rfft2(x))
    _close(_complex(fft.rfftn(x, s=(5, 7))), np.fft.rfftn(x, s=(5, 7)))
    h = np.fft.rfft2(x)
    _close(np.asarray(fft.irfft2(_pairs(h), s=x.shape)), np.fft.irfft2(h, s=x.shape))
    _close(np.asarray(fft.irfftn(_pairs(h))), np.fft.irfftn(h))


def test_helpers():
    np.testing.assert_allclose(np.asarray(fft.fftfreq(9, d=0.25)), np.fft.fftfreq(9, d=0.25), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(fft.rfftfreq(10)), np.fft.rfftfreq(10), rtol=1e-6)
    g = np.arange(35, dtype=np.float32).reshape(5, 7)
    np.testing.assert_array_equal(np.asarray(fft.fftshift(g)), np.fft.fftshift(g))
    np.testing.assert_array_equal(np.asarray(fft.ifftshift(g, axes=1)), np.fft.ifftshift(g, axes=1))
    np.testing.assert_array_equal(np.asarray(fft.fftshift(g, axes=(0, 0))), np.fft.fftshift(g, axes=(0, 0)))


def test_out_is_written_and_returned():
    z = _z(2, 8)
    out = np.empty((2, 8, 2), dtype=np.float32)
    got = fft.fft(_pairs(z), out=out)
    assert got is out
    _close(_complex(out), np.fft.fft(z))
    with pytest.raises(ValueError, match="out has shape"):
        fft.fft(_pairs(z), out=np.empty((2, 9, 2), dtype=np.float32))
    with pytest.raises(TypeError, match="float32"):
        fft.fft(_pairs(z), out=np.empty((2, 8, 2), dtype=np.float64))


def test_devices_agree_bit_for_bit():
    z = _pairs(_z(4, 21))
    try:
        gpu = np.asarray(fft.fft(z, device="gpu"))
    except (ValueError, ImportError):
        pytest.skip("no GPU set in this installation")
    cpu = np.asarray(fft.fft(z, device="cpu"))
    assert gpu.tobytes() == cpu.tobytes()


def test_refusals():
    z = _pairs(_z(2, 8))
    with pytest.raises(TypeError, match="float32"):
        fft.fft(z.astype(np.float64))
    with pytest.raises(TypeError, match="float32"):
        fft.rfft(np.arange(8))
    with pytest.raises(ValueError, match="last axis"):
        fft.fft(np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="Invalid number of FFT data points"):
        fft.fft(z, n=0)
    with pytest.raises(ValueError, match="Invalid number of FFT data points"):
        fft.irfft(_pairs(np.ones((2, 1), np.complex64)))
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


@pytest.mark.parametrize("grid", ["legendre-gauss", "equiangular"])
def test_sht_constant_field(grid):
    sht = fft.RealSHT(8, 16, grid=grid)
    assert (sht.nlat, sht.nlon, sht.lmax, sht.mmax, sht.grid, sht.norm, sht.csphase) == (8, 16, 8, 9, grid, "ortho",
                                                                                         True)
    a = _complex(sht(np.full((2, 8, 16), 3.0, dtype=np.float32)))
    assert a.shape == (2, 8, 9)
    want = np.zeros_like(a)
    want[:, 0, 0] = 3.0 * np.sqrt(4 * np.pi)
    _close(a, want, tol=1e-5)


@pytest.mark.parametrize("norm", ["ortho", "four-pi", "schmidt"])
def test_sht_roundtrip_band_limited(norm):
    nlat, nlon = 10, 20
    rng = np.random.default_rng(3)
    c = rng.standard_normal((nlat, nlat)) + 1j * rng.standard_normal((nlat, nlat))
    c[np.triu_indices(nlat, 1)] = 0  # orders above the degree
    c[:, 0] = c[:, 0].real
    isht = fft.InverseRealSHT(nlat, nlon, mmax=nlat, grid="legendre-gauss", norm=norm)
    sht = fft.RealSHT(nlat, nlon, mmax=nlat, grid="legendre-gauss", norm=norm)
    field = np.asarray(isht(_pairs(c)))
    assert field.shape == (nlat, nlon) and field.dtype == np.float32
    _close(_complex(sht(field)), c, tol=1e-4)


def test_sht_refusals():
    with pytest.raises(NotImplementedError, match="lobatto"):
        fft.RealSHT(8, 16, grid="lobatto")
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
    with pytest.raises(ValueError, match="device"):
        fft.RealSHT(8, 16, device="tpu")
