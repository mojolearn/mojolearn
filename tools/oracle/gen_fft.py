#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the FFT family (`mojolearn.fft`: fft, ifft, rfft, irfft, hfft, ihfft, fftn, ifftn, rfftn, irfftn,
fft2, ifft2, rfft2, irfft2, fftfreq, rfftfreq, fftshift, ifftshift; lane oracle-G3, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_fft.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/fft/ differ from what it would write (exit 1
when any does); with --write it rewrites them. numpy.fft (the version on each file's `reference` line) is called
here, offline, ONCE per regeneration, in float64 on the float32-rounded inputs; nothing here is imported by a test
or by the product.

The fixture's words are the door's (bindings/x_fft_door.mojo, whose typed decisions are x_fft/fft_door_plan.mojo):
`op` the door's operation (FFT_DOOR_IFFT ...); REAL 1 when the input is real (a complex transform of a real array
runs as a real pass, numpy's promotion), 0 when it is (re, im) pairs; RANK and DIM0 .. the input's logical shape;
AXIS, HAS_N, N for the one-axis transforms; HAS_S, S_COUNT, S0 .., HAS_AXES, AXES_COUNT, AX0 .. for the n-axis ones
and the shifts (the public 2-D forms pass axes (-2, -1), as bindings/mojolearn/fft.py does); NORM 0 backward,
1 ortho, 2 forward; N and the float D for fftfreq / rfftfreq. `items` is the input's logical element count. The one
input slot holds the float32 words (complex: interleaved pairs), the one output slot numpy's result (complex:
interleaved float64 pairs).

Tolerances. The transforms run in float32: each output's error is about eps32 * log2(N) times the result's root
mean square (N the transform's points), so atol is 32 * eps32 * (log2 N + 2) * rms(result), doubled for a Bluestein
length (not 2-3-5 smooth: two transforms of the padded length and a chirp product), and rtol 1e-6. The helpers
(freq: one float32 multiply of a float32 word, so rtol 2 eps32; the shifts: a permutation, exact) have their own.
"""
import math
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "fft"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_fft.py --write"
NUMPY = f"numpy {np.__version__}"
EPS32 = float(np.finfo(np.float32).eps)
NORM = {None: 0, "backward": 0, "ortho": 1, "forward": 2}
OPS = {"fft": 1, "ifft": 2, "rfft": 3, "irfft": 4, "hfft": 5, "ihfft": 6, "fftn": 7, "ifftn": 8, "rfftn": 9,
       "irfftn": 10, "fft2": 11, "ifft2": 12, "rfft2": 13, "irfft2": 14, "fftfreq": 15, "rfftfreq": 16,
       "fftshift": 17, "ifftshift": 18}
REAL_IN = {"rfft", "ihfft", "rfftn", "rfft2"}
COMPLEX_OUT_REAL = {"irfft", "hfft", "irfftn", "irfft2"}


def op_word(name):
    return "FFT_DOOR_" + name.upper()


def fx(name):
    return Fixture(FAMILY, "mojolearn.fft." + name, f"{NUMPY} numpy.fft.{name} (float64 on the float32 inputs)",
                   f"mojolearn.fft.{name}", REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def smooth(n):
    for p in (2, 3, 5):
        while n % p == 0 and n > 1:
            n //= p
    return n == 1


def cplx(r, shape, scale=1.0):
    z = (r.standard_normal(shape) + 1j * r.standard_normal(shape)) * scale
    return (f32(z.real) + 1j * f32(z.imag))


def realx(r, shape, scale=1.0):
    return f32(r.standard_normal(shape) * scale)


def words_of(x):
    """The float32 words the native entry receives: a real array as it is, a complex one as (re, im) pairs."""
    if np.iscomplexobj(x):
        return np.stack([x.real, x.imag], axis=-1).ravel()
    return np.asarray(x).ravel()


def out_of(y):
    if np.iscomplexobj(y):
        return np.stack([y.real, y.imag], axis=-1).ravel()
    return np.asarray(y, dtype=np.float64).ravel()


def tol(y, points, bluestein):
    """Each output of a float32 transform of N points is off by about eps32 log2 N times the result's root mean
    square (Parseval: the error of the unnormalised sum is eps log N ||x||, and rms(y) = ||x|| times the norm's
    scale, so the bound scales with the result whatever the norm): atol = 32 eps32 (log2 N + 2) rms(y) (a factor 4
    for rows of unequal energy), doubled for a Bluestein length; rtol 1e-6."""
    rms = float(np.sqrt(np.mean(np.abs(np.asarray(y, dtype=np.complex128)) ** 2))) if np.size(y) else 0.0
    atol = 32 * EPS32 * (math.log2(max(points, 2)) + 2) * max(rms, 1e-300)
    if bluestein:
        atol *= 2
    return 1e-6, atol


def head(c, name, x, real):
    c.op(op_word(name)).items(max(1, int(np.asarray(x).size)))
    c.word("REAL", 1 if real else 0).word("RANK", np.ndim(x))
    for i, d in enumerate(np.shape(x)):
        c.word(f"DIM{i}", d)


def one_axis_case(f, cname, name, x, n=None, axis=-1, norm=None, why_extra="", refuse=None):
    real = not np.iscomplexobj(x)
    c = f.case(cname)
    head(c, name, x, real)
    c.word("AXIS", axis).word("HAS_N", 0 if n is None else 1).word("N", 0 if n is None else n)
    c.word("NORM", NORM[norm])
    c.input(words_of(x), 1)
    if refuse is not None:
        c.outslot(1, 1).refuse(refuse)
        return
    y = getattr(np.fft, name)(np.asarray(x, dtype=np.complex128 if not real else np.float64), n=n, axis=axis,
                              norm=norm)
    ax = axis % np.ndim(x)
    points = n if n is not None else (2 * (np.shape(x)[ax] - 1) if name in COMPLEX_OUT_REAL else np.shape(x)[ax])
    rtol, atol = tol(y, points, not smooth(points))
    c.output(out_of(y), 1, rtol, atol)
    c.why(f"float32 transform of {points} points: 32 eps32 (log2 N + 2) rms(result)"
          + (", doubled for Bluestein" if not smooth(points) else "") + ". " + why_extra)


def many_axes_case(f, cname, name, x, s=None, axes=None, norm=None, why_extra="", refuse=None, public_axes=None):
    """`axes` is what the public call passes to the door (the 2-D forms pass (-2, -1) by default)."""
    real = not np.iscomplexobj(x)
    c = f.case(cname)
    head(c, name, x, real)
    c.word("HAS_S", 0 if s is None else 1).word("S_COUNT", 0 if s is None else len(s))
    for i, v in enumerate(s or ()):
        c.word(f"S{i}", v)
    c.word("HAS_AXES", 0 if axes is None else 1).word("AXES_COUNT", 0 if axes is None else len(axes))
    for i, v in enumerate(axes or ()):
        c.word(f"AX{i}", v)
    c.word("NORM", NORM[norm])
    c.input(words_of(x), 1)
    if refuse is not None:
        c.outslot(1, 1).refuse(refuse)
        return
    kw = {"norm": norm}
    if s is not None:
        kw["s"] = s
    if axes is not None:
        kw["axes"] = axes
    y = getattr(np.fft, name)(np.asarray(x, dtype=np.complex128 if not real else np.float64), **kw)
    # the points of the transform: the product of the transformed lengths (s, or the shapes the result implies)
    if name in COMPLEX_OUT_REAL:
        ax = axes if axes is not None else (list(range(-len(s), 0)) if s is not None else list(range(np.ndim(x))))
        points = int(np.prod([y.shape[a] for a in ax]))
        blue = any(not smooth(y.shape[a]) for a in ax)
    else:
        ax = axes if axes is not None else (list(range(-len(s), 0)) if s is not None else list(range(np.ndim(x))))
        lens = list(s) if s is not None else [np.shape(x)[a] for a in ax]
        lens = [np.shape(x)[a] if v == -1 else v for v, a in zip(lens, ax)]
        points = int(np.prod(lens))
        blue = any(not smooth(v) for v in lens)
    rtol, atol = tol(y, points, blue)
    c.output(out_of(y), 1, rtol, atol)
    c.why(f"float32 transform of {points} points over the axes: 32 eps32 (log2 N + 2) rms(result)"
          + (", doubled for Bluestein" if blue else "") + ". " + why_extra)


# ---------------------------------------------------------------- one-axis transforms


def gen_fft():
    """`fft.fft` itself (the snapshot lists the module `fft` under that name; the function is checked here)."""
    f = fx("fft")
    r = rng("fft")
    for n in (1, 2, 3, 4, 5, 6, 8, 12, 15, 16, 30, 60, 7, 11, 13, 97, 128):
        one_axis_case(f, f"len{n}", "fft", cplx(r, n))
    one_axis_case(f, "crop", "fft", cplx(r, 16), n=10, why_extra="cropped to n.")
    one_axis_case(f, "pad_bluestein", "fft", cplx(r, 10), n=17, why_extra="zero-padded to a prime n.")
    one_axis_case(f, "ortho", "fft", cplx(r, 24), norm="ortho")
    one_axis_case(f, "forward", "fft", cplx(r, 24), norm="forward")
    one_axis_case(f, "backward_named", "fft", cplx(r, 24), norm="backward")
    one_axis_case(f, "axis0", "fft", cplx(r, (6, 4)), axis=0, why_extra="along axis 0 of a (6, 4) array.")
    one_axis_case(f, "axis_mid_3d", "fft", cplx(r, (2, 5, 3)), axis=1, why_extra="the middle axis of a 3-D array.")
    one_axis_case(f, "real_input_even", "fft", realx(r, 16), why_extra="a real input runs as a real pass.")
    one_axis_case(f, "real_input_odd", "fft", realx(r, 15), why_extra="a real input runs as a real pass.")
    one_axis_case(f, "large_scale", "fft", cplx(r, 20, 1e15))
    one_axis_case(f, "small_scale", "fft", cplx(r, 20, 1e-15))
    one_axis_case(f, "n_zero", "fft", cplx(r, 4), n=0, refuse="Invalid number of FFT data points (0)")
    one_axis_case(f, "axis_neg_out", "fft", cplx(r, 4), axis=-2, refuse="axis -2 is out of bounds")
    return f


def gen_ifft():
    f = fx("ifft")
    r = rng("ifft")
    for n in (1, 2, 8, 12, 15, 30, 7, 97):
        one_axis_case(f, f"len{n}", "ifft", cplx(r, n))
    one_axis_case(f, "crop", "ifft", cplx(r, 16), n=10, why_extra="cropped to n.")
    one_axis_case(f, "pad", "ifft", cplx(r, 10), n=16, why_extra="zero-padded to n.")
    one_axis_case(f, "ortho", "ifft", cplx(r, 24), norm="ortho")
    one_axis_case(f, "forward", "ifft", cplx(r, 24), norm="forward")
    one_axis_case(f, "axis0", "ifft", cplx(r, (6, 4)), axis=0, why_extra="along axis 0 of a (6, 4) array.")
    one_axis_case(f, "real_input", "ifft", realx(r, 9), why_extra="a real input is complex with zero imaginary parts.")
    one_axis_case(f, "large_scale", "ifft", cplx(r, 20, 1e15))
    one_axis_case(f, "small_scale", "ifft", cplx(r, 20, 1e-15))
    one_axis_case(f, "n_zero", "ifft", cplx(r, 4), n=0, refuse="Invalid number of FFT data points (0)")
    one_axis_case(f, "axis_out", "ifft", cplx(r, 4), axis=1, refuse="axis 1 is out of bounds")
    return f


def gen_rfft():
    f = fx("rfft")
    r = rng("rfft")
    for n in (1, 2, 3, 8, 9, 14, 16, 30, 11, 50):
        one_axis_case(f, f"len{n}", "rfft", realx(r, n))
    one_axis_case(f, "crop_odd", "rfft", realx(r, 16), n=11)
    one_axis_case(f, "pad_even", "rfft", realx(r, 9), n=12)
    one_axis_case(f, "ortho", "rfft", realx(r, 32), norm="ortho")
    one_axis_case(f, "forward", "rfft", realx(r, 32), norm="forward")
    one_axis_case(f, "axis0", "rfft", realx(r, (10, 3)), axis=0)
    one_axis_case(f, "rows", "rfft", realx(r, (4, 18)), why_extra="four rows at once.")
    one_axis_case(f, "n_negative", "rfft", realx(r, 4), n=-2, refuse="Invalid number of FFT data points (-2)")
    return f


def hermitian_input(r, m, dc_imag=True):
    """A half spectrum with nonzero imaginary parts at DC (and at the end): numpy's irfft / hfft drop them."""
    z = cplx(r, m)
    if not dc_imag:
        z = z.real + 0j
    return z


def gen_irfft():
    f = fx("irfft")
    r = rng("irfft")
    for m in (2, 5, 9, 16):
        one_axis_case(f, f"half{m}_default_n", "irfft", hermitian_input(r, m),
                      why_extra="default n = 2 (m - 1); the DC and Nyquist imaginary parts are ignored, as numpy does.")
    one_axis_case(f, "odd_n", "irfft", hermitian_input(r, 6), n=11, why_extra="odd n: no Nyquist term.")
    one_axis_case(f, "crop", "irfft", hermitian_input(r, 12), n=10, why_extra="input longer than n // 2 + 1: cropped.")
    one_axis_case(f, "pad", "irfft", hermitian_input(r, 4), n=16,
                  why_extra="input shorter than n // 2 + 1: zero-padded.")
    one_axis_case(f, "n1", "irfft", hermitian_input(r, 3), n=1)
    one_axis_case(f, "bluestein", "irfft", hermitian_input(r, 8), n=14)
    one_axis_case(f, "ortho", "irfft", hermitian_input(r, 9), norm="ortho")
    one_axis_case(f, "forward", "irfft", hermitian_input(r, 9), norm="forward")
    one_axis_case(f, "axis0", "irfft", hermitian_input(r, (5, 3)), axis=0)
    one_axis_case(f, "real_input", "irfft", realx(r, 7), why_extra="a real half spectrum.")
    one_axis_case(f, "one_point_default", "irfft", hermitian_input(r, 1),
                  refuse="Invalid number of FFT data points (0)")
    return f


def gen_hfft():
    f = fx("hfft")
    r = rng("hfft")
    for m in (2, 5, 9):
        one_axis_case(f, f"half{m}", "hfft", hermitian_input(r, m))
    one_axis_case(f, "odd_n", "hfft", hermitian_input(r, 6), n=11)
    one_axis_case(f, "ortho", "hfft", hermitian_input(r, 9), norm="ortho")
    one_axis_case(f, "forward", "hfft", hermitian_input(r, 9), norm="forward")
    one_axis_case(f, "rows", "hfft", hermitian_input(r, (3, 7)))
    return f


def gen_ihfft():
    f = fx("ihfft")
    r = rng("ihfft")
    for n in (1, 4, 7, 16, 30):
        one_axis_case(f, f"len{n}", "ihfft", realx(r, n))
    one_axis_case(f, "pad", "ihfft", realx(r, 5), n=8)
    one_axis_case(f, "ortho", "ihfft", realx(r, 12), norm="ortho")
    one_axis_case(f, "forward", "ihfft", realx(r, 12), norm="forward")
    one_axis_case(f, "axis0", "ihfft", realx(r, (6, 2)), axis=0)
    return f


# ---------------------------------------------------------------- n-axis transforms


def gen_fftn():
    f = fx("fftn")
    r = rng("fftn")
    many_axes_case(f, "all_axes_3d", "fftn", cplx(r, (3, 4, 5)))
    many_axes_case(f, "s_pad_crop", "fftn", cplx(r, (4, 6)), s=(6, 4), why_extra="s pads axis 0 and crops axis 1.")
    many_axes_case(f, "axes_subset", "fftn", cplx(r, (3, 4, 5)), axes=(0, 2))
    many_axes_case(f, "axes_reversed", "fftn", cplx(r, (4, 6)), axes=(1, 0))
    many_axes_case(f, "s_minus_one", "fftn", cplx(r, (4, 6)), s=(-1, 8), axes=(0, 1),
                   why_extra="-1 in s keeps the axis length.")
    many_axes_case(f, "s_only_last", "fftn", cplx(r, (3, 4, 5)), s=(7,), why_extra="s alone names the last axes.")
    many_axes_case(f, "real_input", "fftn", realx(r, (5, 6)))
    many_axes_case(f, "ortho", "fftn", cplx(r, (6, 10)), norm="ortho")
    many_axes_case(f, "forward", "fftn", cplx(r, (6, 10)), norm="forward")
    many_axes_case(f, "bluestein", "fftn", cplx(r, (7, 11)))
    many_axes_case(f, "s_too_long", "fftn", cplx(r, (4, 4)), s=(4, 4, 4), refuse="s has 3 entries")
    many_axes_case(f, "s_axes_mismatch", "fftn", cplx(r, (4, 4)), s=(4,), axes=(0, 1),
                   refuse="Shape and axes have different lengths")
    return f


def gen_ifftn():
    f = fx("ifftn")
    r = rng("ifftn")
    many_axes_case(f, "all_axes_3d", "ifftn", cplx(r, (3, 4, 5)))
    many_axes_case(f, "s_pad", "ifftn", cplx(r, (4, 6)), s=(8, 6))
    many_axes_case(f, "axes_subset", "ifftn", cplx(r, (3, 4, 5)), axes=(1,))
    many_axes_case(f, "ortho", "ifftn", cplx(r, (6, 10)), norm="ortho")
    many_axes_case(f, "forward", "ifftn", cplx(r, (6, 10)), norm="forward")
    return f


def gen_rfftn():
    f = fx("rfftn")
    r = rng("rfftn")
    many_axes_case(f, "all_axes_3d", "rfftn", realx(r, (3, 4, 6)))
    many_axes_case(f, "odd_last", "rfftn", realx(r, (4, 7)))
    many_axes_case(f, "s_pad_crop", "rfftn", realx(r, (4, 6)), s=(5, 8))
    many_axes_case(f, "axes_reversed", "rfftn", realx(r, (4, 6)), axes=(1, 0),
                   why_extra="the half axis is the LAST named axis (axis 0 here).")
    many_axes_case(f, "ortho", "rfftn", realx(r, (6, 10)), norm="ortho")
    many_axes_case(f, "forward", "rfftn", realx(r, (6, 10)), norm="forward")
    many_axes_case(f, "no_axes", "rfftn", realx(r, (4, 4)), axes=(), refuse="axes must name at least one axis")
    return f


def gen_irfftn():
    f = fx("irfftn")
    r = rng("irfftn")
    many_axes_case(f, "default_s", "irfftn", cplx(r, (4, 5)), why_extra="last axis 2 (m - 1); DC / Nyquist imaginary "
                   "parts ignored as numpy does.")
    many_axes_case(f, "odd_s", "irfftn", cplx(r, (4, 5)), s=(4, 9))
    many_axes_case(f, "axes_given", "irfftn", cplx(r, (3, 4, 5)), axes=(0, 2))
    many_axes_case(f, "ortho", "irfftn", cplx(r, (6, 6)), norm="ortho")
    many_axes_case(f, "forward", "irfftn", cplx(r, (6, 6)), norm="forward")
    return f


def two_d(name):
    f = fx(name)
    r = rng(name)
    real_in = name in REAL_IN
    gen = (lambda shape: realx(r, shape)) if real_in else (lambda shape: cplx(r, shape))
    many_axes_case(f, "square", name, gen((6, 6)), axes=(-2, -1))
    many_axes_case(f, "batch_3d", name, gen((2, 5, 4)), axes=(-2, -1),
                   why_extra="the default axes (-2, -1) of a 3-D input.")
    many_axes_case(f, "s_given", name, gen((4, 6)), s=(5, 8), axes=(-2, -1))
    many_axes_case(f, "axes_01", name, gen((4, 3, 2)), axes=(0, 1))
    many_axes_case(f, "ortho", name, gen((6, 10)), axes=(-2, -1), norm="ortho")
    many_axes_case(f, "forward", name, gen((6, 10)), axes=(-2, -1), norm="forward")
    many_axes_case(f, "one_dim", name, gen((8,)), axes=(-2, -1), refuse="axis -2 is out of bounds")
    return f


def gen_fft2():
    return two_d("fft2")


def gen_ifft2():
    return two_d("ifft2")


def gen_rfft2():
    return two_d("rfft2")


def gen_irfft2():
    return two_d("irfft2")


# ---------------------------------------------------------------- helpers


def freq_fixture(name):
    f = fx(name)
    for n, d in ((1, 1.0), (2, 1.0), (8, 0.25), (9, 1.0), (10, 0.1), (17, 3.0), (64, 1e-3), (5, -2.0)):
        c = f.case(f"n{n}_d{d}".replace(".", "p").replace("-", "m"))
        c.op(op_word(name)).items(n).word("N", n).float("D", d)
        c.input([0.0], 0)
        want = getattr(np.fft, name)(n, d)
        c.output(want, 1, 2 * EPS32, 0.0)
        c.why("one float32 multiply of the float32 word 1 / (n d): within 2 eps32 relative of numpy's float64 value.")
    for n, d, text in ((0, 1.0, "n must be a positive integer"), (4, 0.0, "d must not be zero")):
        c = f.case(f"refuse_n{n}_d{d}".replace(".", "p"))
        c.op(op_word(name)).items(1).word("N", n).float("D", d)
        c.input([0.0], 0)
        c.outslot(1, 1).refuse(text)
    return f


def gen_fftfreq():
    return freq_fixture("fftfreq")


def gen_rfftfreq():
    return freq_fixture("rfftfreq")


def shift_case(f, cname, name, x, axes=None, axes_scalar=False):
    real = not np.iscomplexobj(x)
    c = f.case(cname)
    head(c, name, x, real)
    ax = None if axes is None else ((axes,) if axes_scalar else tuple(axes))
    c.word("HAS_AXES", 0 if ax is None else 1).word("AXES_COUNT", 0 if ax is None else len(ax))
    for i, v in enumerate(ax or ()):
        c.word(f"AX{i}", v)
    c.input(words_of(x), 1)
    y = getattr(np.fft, name)(x, axes=axes)
    c.output(out_of(y), 1, 0.0, 0.0)
    c.why("a permutation of the input words: exact.")


def shift_fixture(name):
    f = fx(name)
    r = rng(name)
    shift_case(f, "odd_1d", name, realx(r, 7))
    shift_case(f, "even_1d", name, realx(r, 8))
    shift_case(f, "odd_2d_all", name, realx(r, (3, 5)))
    shift_case(f, "axis1_scalar", name, realx(r, (4, 5)), axes=1, axes_scalar=True)
    shift_case(f, "axes_neg", name, realx(r, (2, 3, 4)), axes=(-1, 0))
    shift_case(f, "complex_2d", name, cplx(r, (3, 4)))
    shift_case(f, "one_element", name, realx(r, 1))
    return f


def gen_fftshift():
    return shift_fixture("fftshift")


def gen_ifftshift():
    return shift_fixture("ifftshift")


BUILDERS = [gen_fft, gen_ifft, gen_rfft, gen_irfft, gen_hfft, gen_ihfft, gen_fftn, gen_ifftn, gen_rfftn, gen_irfftn,
            gen_fft2, gen_ifft2, gen_rfft2, gen_irfft2, gen_fftfreq, gen_rfftfreq, gen_fftshift, gen_ifftshift]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
