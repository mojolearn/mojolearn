# SPDX-License-Identifier: Apache-2.0
"""The Python boundary of ops.Session's spectral family (lane fft-2, 2026-11-29): fft, ifft, rfft, irfft and their
two- and n-axis forms (torch.fft's names and parameters) and afno2d (FourCastNet's AFNO2D): signatures, the
values against numpy.fft, the gradients against numpy's adjoints, the returned shapes and the refusals. Accuracy and
gradients are checked natively (checks/native_tests/spectral_tape.mojo) and by lane ops-spectral
(tools/identity_lanes/spectral_ops.py)."""
import inspect

import numpy as np
import pytest

from mojolearn import ops


def _c(a):
    a = np.asarray(a)
    return a[..., 0].astype(np.complex128) + 1j * a[..., 1]


def _pairs(z):
    z = np.asarray(z, np.complex64)
    return np.ascontiguousarray(z.view(np.float32).reshape(z.shape + (2,)))


def _close(got, want, tol=2e-5):
    want = np.asarray(want)
    scale = max(1.0, float(np.max(np.abs(want))))
    np.testing.assert_allclose(got, want, rtol=0, atol=tol * scale)


_RNG = np.random.default_rng(29)


@pytest.mark.parametrize("name, params", [
    ("fft", ["self", "input", "n", "dim", "norm"]),
    ("ifft", ["self", "input", "n", "dim", "norm"]),
    ("rfft", ["self", "input", "n", "dim", "norm"]),
    ("irfft", ["self", "input", "n", "dim", "norm"]),
    ("fftn", ["self", "input", "s", "dim", "norm"]),
    ("rfft2", ["self", "input", "s", "dim", "norm"]),
    ("afno2d", ["self", "x", "w1", "b1", "w2", "b2", "num_blocks", "sparsity_threshold",
                "hard_thresholding_fraction"]),
])
def test_signatures(name, params):
    assert list(inspect.signature(getattr(ops.Session, name)).parameters) == params


def test_values_match_numpy():
    z = (_RNG.standard_normal((3, 12)) + 1j * _RNG.standard_normal((3, 12))).astype(np.complex64)
    x = _RNG.standard_normal((3, 11)).astype(np.float32)
    img = _RNG.standard_normal((2, 4, 6)).astype(np.float32)
    with ops.Session() as s:
        _close(_c(s.numpy(s.fft(s.tensor(_pairs(z))))), np.fft.fft(z))
        _close(_c(s.numpy(s.fft(s.tensor(_pairs(z)), n=7, norm="ortho"))), np.fft.fft(z, n=7, norm="ortho"))
        _close(_c(s.numpy(s.ifft(s.tensor(_pairs(z)), dim=0))), np.fft.ifft(z, axis=0))
        _close(_c(s.numpy(s.rfft(s.tensor(x)))), np.fft.rfft(x))
        h = np.fft.rfft(x)
        _close(np.asarray(s.numpy(s.irfft(s.tensor(_pairs(h)), n=11))), np.fft.irfft(h, n=11))
        _close(_c(s.numpy(s.rfft2(s.tensor(img)))), np.fft.rfft2(img))
        h2 = np.fft.rfft2(img)
        _close(np.asarray(s.numpy(s.irfft2(s.tensor(_pairs(h2)), s=(4, 6)))), np.fft.irfft2(h2, s=(4, 6)))
        _close(_c(s.numpy(s.fftn(s.tensor(_pairs(z))))), np.fft.fftn(z))
        assert s.shape(s.rfft(s.tensor(x))) == (3, 6, 2)


def test_gradients_are_the_adjoints():
    z = (_RNG.standard_normal((2, 10)) + 1j * _RNG.standard_normal((2, 10))).astype(np.complex64)
    v = (_RNG.standard_normal((2, 10)) + 1j * _RNG.standard_normal((2, 10))).astype(np.complex64)
    x = _RNG.standard_normal((2, 10)).astype(np.float32)
    vr = (_RNG.standard_normal((2, 6)) + 1j * _RNG.standard_normal((2, 6))).astype(np.complex64)
    with ops.Session(record=True) as s:
        a = s.tensor(_pairs(z), requires_grad=True)
        s.backward(s.sum(s.mul(s.fft(a), s.tensor(_pairs(v)))))
        _close(_c(s.grad(a)), np.fft.ifft(v) * 10)  # conj(F)^T v
    with ops.Session(record=True) as s:
        b = s.tensor(x, requires_grad=True)
        s.backward(s.sum(s.mul(s.rfft(b), s.tensor(_pairs(vr)))))
        full = np.zeros((2, 10), np.complex128)
        full[:, :6] = vr
        _close(np.asarray(s.grad(b)), (np.fft.ifft(full) * 10).real)


def test_afno2d_block():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 4, 6, 4)).astype(np.float32)
    w1, w2 = (0.02 * rng.standard_normal((2, 2, 2, 2)).astype(np.float32) for _ in range(2))
    b1, b2 = (0.02 * rng.standard_normal((2, 2, 2)).astype(np.float32) for _ in range(2))
    with ops.Session(record=True) as s:
        xt = s.tensor(x, requires_grad=True)
        ps = [s.tensor(p, requires_grad=True) for p in (w1, b1, w2, b2)]
        y = s.afno2d(xt, *ps, num_blocks=2)
        assert s.shape(y) == (1, 4, 6, 4)
        s.backward(s.sum(y))
        assert np.asarray(s.grad(xt)).shape == x.shape
        assert np.asarray(s.grad(ps[0])).shape == w1.shape
        with pytest.raises(ValueError, match="divisible by num_blocks"):
            s.afno2d(xt, *ps, num_blocks=3)
        with pytest.raises(ValueError, match="w1"):
            s.afno2d(xt, ps[1], *ps[1:], num_blocks=2)
        with pytest.raises(ValueError, match="hard_thresholding_fraction"):
            s.afno2d(xt, *ps, num_blocks=2, hard_thresholding_fraction=1.5)


def test_refusals():
    with ops.Session() as s:
        r = s.tensor(np.ones((2, 5), np.float32))
        c = s.tensor(np.ones((2, 5, 2), np.float32))
        with pytest.raises(ValueError, match="complex"):
            s.fft(r)
        with pytest.raises(ValueError, match="Invalid normalization mode"):
            s.fft(c, norm="unitary")
        with pytest.raises(ValueError, match="Invalid number of FFT data points"):
            s.irfft(s.tensor(np.ones((2, 1, 2), np.float32)))
        with pytest.raises(ValueError, match="out of range"):
            s.fft(c, dim=3)
        with pytest.raises(ValueError, match="at most 3 axes"):
            s.fftn(s.tensor(np.ones((2, 2, 2, 2, 2), np.float32)))
