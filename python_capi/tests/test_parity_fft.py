# SPDX-License-Identifier: Apache-2.0
"""`mojolearn.fft` at the Python boundary (audit parity-tests E, chunk 5, 2026-12-09): what the old package's
bindings/mojolearn/tests/test_fft_boundary.py (at e8b04101e1^) held that no current file does.

The transforms' numbers are the pinned numpy.fft fixtures (src/checks/native_tests/oracle_fft.mojo over
src/checks/oracle_fixtures/fft/, written by tools/oracle/gen_fft.py) and the torch-harmonics fixtures of the four
spherical transforms (src/checks/native_tests/oracle_sht.mojo); the parameter refusals of one kind each are the
conformance replay (src/core/schema/functions/fft.json). Here: input conversion (complex128, float64, int, list,
strided views), the pairs=True form, `out=`, the refusals the fixtures do not hold, the spherical transforms'
attributes, shapes and repeated calls, and the returned complex object.

No expected value is computed with NumPy: every expectation is a shape, a dtype, a class, a refusal text, a literal,
or the equality of two routes through the library (the same words two ways).

Every name called exists in python_capi/mojolearn_capi/_generated_functions.py (FUNCTIONS 'fft': fft, ifft, rfft,
irfft, rfftn, fftn, fftshift, fftfreq) and _generated_estimators.py (MODULES 'fft': RealSHT, InverseRealSHT,
RealVectorSHT, InverseRealVectorSHT).

PARALLEL PLAN: every test is independent (no shared state, no file written): `pytest -n <cores>` splits them.
"""
import copy
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml

fft = ml.fft


def _z(seed, *shape):
    r = np.random.default_rng(seed)
    return (r.standard_normal(shape) + 1j * r.standard_normal(shape)).astype(np.complex64)


def _words(a):
    return np.ascontiguousarray(np.asarray(a)).tobytes()


# ---------------------------------------------------------------- input conversion (old test_other_dtypes...)


def test_other_dtypes_are_converted_once_to_the_float32_forms():
    z = _z(1, 2, 12)
    # complex128 is converted to complex64 once: the same words as the complex64 input
    assert _words(fft.fft(z.astype(np.complex128))) == _words(fft.fft(z))
    x = np.random.default_rng(2).standard_normal((2, 10))
    assert _words(fft.rfft(x)) == _words(fft.rfft(x.astype(np.float32)))
    ints = np.arange(8)
    assert _words(fft.fft(ints)) == _words(fft.fft(ints.astype(np.float32)))
    assert _words(fft.fft([1.0, 2.0, 3.0])) == _words(fft.fft(np.array([1.0, 2.0, 3.0], np.float32)))
    out = np.asarray(fft.fft(z.astype(np.complex128)))
    assert out.dtype == np.complex64 and out.shape == (2, 12)


def test_strided_complex64_input_reads_the_view():
    z = _z(3, 4, 16)[:, ::2]
    assert _words(fft.fft(z)) == _words(fft.fft(np.ascontiguousarray(z)))


# ---------------------------------------------------------------- pairs=True


def test_pairs_form_is_the_complex_result_as_float32_pairs():
    z = _z(4, 3, 12)
    pairs_in = np.ascontiguousarray(z.view(np.float32).reshape(3, 12, 2))
    got = np.asarray(fft.fft(pairs_in, pairs=True))
    assert got.dtype == np.float32 and got.shape == (3, 12, 2)
    # the pairs result holds the complex result's words
    assert got.tobytes() == _words(fft.fft(z))
    h = np.asarray(fft.rfft(np.ascontiguousarray(z.real)))
    back = np.asarray(fft.irfft(np.ascontiguousarray(h.view(np.float32).reshape(h.shape + (2,))), pairs=True))
    assert back.dtype == np.float32 and back.shape == (3, 12)
    assert back.tobytes() == _words(fft.irfft(h))
    with pytest.raises(ValueError, match="last axis"):
        fft.fft(np.zeros((4, 3), dtype=np.float32), pairs=True)


# ---------------------------------------------------------------- out=


def test_out_is_written_and_returned():
    z = _z(5, 2, 8)
    out = np.empty((2, 8), dtype=np.complex64)
    got = fft.fft(z, out=out)
    assert got is out
    assert out.tobytes() == _words(fft.fft(z))
    h = np.asarray(fft.rfft(np.ascontiguousarray(z.real)))
    real_out = np.empty((2, 8), dtype=np.float32)
    assert fft.irfft(h, out=real_out) is real_out
    assert real_out.tobytes() == _words(fft.irfft(h))
    with pytest.raises(ValueError, match="out has shape"):
        fft.fft(z, out=np.empty((2, 9), dtype=np.complex64))
    with pytest.raises(TypeError, match="complex64"):
        fft.fft(z, out=np.empty((2, 8), dtype=np.complex128))
    with pytest.raises(TypeError, match="float32"):
        fft.irfft(z, out=np.empty((2, 14), dtype=np.float64))


# ---------------------------------------------------------------- what the fixtures do not hold


def test_fftn_over_no_axes_returns_the_input():
    z = _z(6, 3, 4, 5)
    got = np.asarray(fft.fftn(z, axes=()))
    assert got.dtype == np.complex64 and got.tobytes() == z.tobytes()


def test_fftshift_over_a_repeated_axis_shifts_twice():
    g = np.arange(35, dtype=np.float32).reshape(5, 7)
    # numpy.fft.fftshift(g, axes=(0, 0)) rolls axis 0 by 2 twice: rows 1, 2, 3, 4, 0
    want = np.ascontiguousarray(g[[1, 2, 3, 4, 0]])
    assert _words(fft.fftshift(g, axes=(0, 0))) == want.tobytes()


def test_refusals_the_fixtures_and_conformance_do_not_hold():
    z = _z(7, 2, 8)
    with pytest.raises(TypeError, match="real input"):
        fft.rfft(z)
    with pytest.raises(TypeError, match="real input"):
        fft.rfftn(z)
    with pytest.raises(TypeError, match="integer"):
        fft.fft(z, n=4.0)
    with pytest.raises(ValueError, match="device"):
        fft.fft(z, device="tpu")
    with pytest.raises(ValueError, match="Invalid number of FFT data points"):
        fft.irfft(np.ones((2, 1), np.complex64))
    with pytest.raises(ValueError, match="n must be a positive integer"):
        fft.fftfreq(0)


# ---------------------------------------------------------------- spherical transforms


@pytest.mark.parametrize("grid", ["legendre-gauss", "equiangular", "lobatto"])
def test_sht_attributes_shapes_and_repeated_calls(grid):
    sht = fft.RealSHT(8, 16, grid=grid)
    lmax = 7 if grid == "lobatto" else 8  # torch-harmonics: lmax or nlat - 1 on the Lobatto grid
    assert (sht.nlat, sht.nlon, sht.lmax, sht.mmax, sht.grid, sht.norm, bool(sht.csphase)) == (
        8, 16, lmax, 9, grid, "ortho", True)
    assert fft.RealSHT(8, 16, lmax=0, mmax=0, grid=grid).lmax == lmax  # 0 takes the default, as `or` does
    field = np.full((2, 8, 16), 3.0, dtype=np.float32)
    a = np.asarray(sht(field))
    assert a.dtype == np.complex64 and a.shape == (2, lmax, 9)
    # the object's table stays resident: a second call gives the same words
    assert _words(sht(field)) == a.tobytes()
    p = np.asarray(sht(field, pairs=True))
    assert p.dtype == np.float32 and p.shape == (2, lmax, 9, 2)
    assert p.tobytes() == a.tobytes()


@pytest.mark.parametrize("norm", ["ortho", "four-pi", "schmidt"])
def test_inverse_sht_pairs_form_gives_the_complex_forms_words(norm):
    nlat, nlon = 10, 20
    c = _z(3, nlat, nlat)
    c[np.triu_indices(nlat, 1)] = 0
    c[:, 0] = c[:, 0].real
    isht = fft.InverseRealSHT(nlat, nlon, mmax=nlat, grid="legendre-gauss", norm=norm)
    field = np.asarray(isht(c))
    assert field.shape == (nlat, nlon) and field.dtype == np.float32
    pairs = np.ascontiguousarray(c.view(np.float32).reshape(c.shape + (2,)))
    assert _words(isht(pairs, pairs=True)) == field.tobytes()


def test_sht_refusals():
    with pytest.raises(ValueError, match="grid"):
        fft.RealSHT(8, 16, grid="healpix")
    with pytest.raises(ValueError, match="norm"):
        fft.RealSHT(8, 16, norm="unit")
    with pytest.raises(ValueError, match="mmax"):
        fft.RealSHT(8, 16, mmax=10)
    with pytest.raises(ValueError, match="device"):
        fft.RealSHT(8, 16, device="tpu")
    # a field whose last axes are not (nlat, nlon)
    with pytest.raises(ValueError, match="one field of"):
        fft.RealSHT(8, 16)(np.zeros((8, 15), dtype=np.float32))
    with pytest.raises(TypeError, match="real input"):
        fft.RealSHT(8, 16)(np.zeros((8, 16), dtype=np.complex64))
    with pytest.raises(TypeError, match="takes complex"):
        fft.InverseRealSHT(8, 16)(np.zeros((8, 9), dtype=np.float32))


def test_vector_sht_shapes_and_defaults():
    nlat, nlon, lmax = 10, 20, 8
    vsht = fft.RealVectorSHT(nlat, nlon, lmax=lmax, mmax=lmax, grid="legendre-gauss")
    ivsht = fft.InverseRealVectorSHT(nlat, nlon, lmax=lmax, mmax=lmax, grid="legendre-gauss")
    assert (vsht.nlat, vsht.nlon, vsht.lmax, vsht.mmax) == (nlat, nlon, lmax, lmax)
    c = np.zeros((3, 2, lmax, lmax), np.complex64)
    c[:, :, 1, 0] = 1.0
    field = np.asarray(ivsht(c))
    assert field.shape == (3, 2, nlat, nlon) and field.dtype == np.float32
    a = np.asarray(vsht(field))
    assert a.shape == (3, 2, lmax, lmax) and a.dtype == np.complex64
    # defaults follow torch-harmonics: lmax = nlat, mmax = nlon // 2 + 1
    d = fft.RealVectorSHT(6, 12)
    assert (d.lmax, d.mmax) == (6, 7)
    assert np.asarray(d(np.zeros((2, 6, 12), np.float32))).shape == (2, 6, 7)


def test_vector_sht_refusals():
    with pytest.raises(ValueError, match="one field of"):
        fft.RealVectorSHT(8, 16)(np.zeros((8, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="one field of"):
        fft.RealVectorSHT(8, 16)(np.zeros((3, 8, 16), dtype=np.float32))
    with pytest.raises(TypeError, match="takes complex"):
        fft.InverseRealVectorSHT(8, 16)(np.zeros((2, 8, 9), dtype=np.float32))
    with pytest.raises(ValueError, match="grid"):
        fft.RealVectorSHT(8, 16, grid="healpix")


# ---------------------------------------------------------------- the returned complex object


def test_complex_result_is_a_complex64_array_that_copies_and_pickles():
    z = _z(9, 3, 4)
    r = fft.fft(z)
    a = np.asarray(r)
    assert a.dtype == np.complex64 and a.shape == (3, 4) and a.nbytes == 96
    for clone in (copy.copy(r), copy.deepcopy(r), pickle.loads(pickle.dumps(r))):
        assert np.asarray(clone).dtype == np.complex64
        assert _words(clone) == a.tobytes()
    assert np.asarray(r.real).dtype == np.float32 and np.asarray(r.imag).dtype == np.float32
    # real and imag of a real mojolearn Array, as numpy answers them
    f = ml.Array.from_list([1.0, -2.0], "<f4")
    assert f.real.tolist() == [1.0, -2.0] and f.imag.tolist() == [0.0, 0.0] and f.imag.dtype == "<f4"
