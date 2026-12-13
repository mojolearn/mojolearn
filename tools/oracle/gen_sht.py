#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the spherical harmonic transforms (lane oracle-G3b, 2026-12-04): `fft.RealSHT`,
`fft.InverseRealSHT`, `fft.RealVectorSHT`, `fft.InverseRealVectorSHT` against torch-harmonics (the library they
follow by name and defaults).

    KMP_DUPLICATE_LIB_OK=TRUE ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_sht.py [--write]

Without --write it reports which files under checks/oracle_fixtures/sht/ differ (exit 1 when any does); with --write
it rewrites them. torch-harmonics is called here, offline, ONCE per regeneration, in float64 (its Legendre weights
are float64 buffers) on the float32-rounded inputs; nothing here is imported by a test or the product. The check is
checks/native_tests/oracle_sht.mojo (host column).

Words: NLAT, NLON, LMAX, MMAX (resolved as the door resolves the defaults: torch-harmonics' `lmax or nlat`,
`nlat - 1` on the Lobatto grid, `mmax or nlon // 2 + 1`), GRID (0 equiangular, 1 legendre-gauss, 2 lobatto), NORM
(0 ortho, 1 four-pi, 2 schmidt), CSPHASE, BATCH. Complex values are interleaved (re, im) float32 words, as the
door's `pairs=True` layout. Tolerance: 16 times the error of the same torch-harmonics transform evaluated in float32
(input and weights rounded), floored at 64 eps32 max(1, max |want|): a float32 evaluation of the same sums.
"""
import sys
import pathlib

import numpy as np
import torch
import torch_harmonics as th

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "sht"
REGEN = "KMP_DUPLICATE_LIB_OK=TRUE ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_sht.py --write"
EPS32 = float(np.finfo(np.float32).eps)
GRIDS = {"equiangular": 0, "legendre-gauss": 1, "lobatto": 2}
NORMS = {"ortho": 0, "four-pi": 1, "schmidt": 2}
REF = f"torch-harmonics {th.__version__} (torch {torch.__version__.split('+')[0]}, float64)"

#: (name, nlat, nlon, lmax, mmax, grid, norm, csphase, batch)
CASES = [
    ("lg_ortho_6x12", 6, 12, None, None, "legendre-gauss", "ortho", True, 1),
    ("eq_ortho_9x16", 9, 16, None, None, "equiangular", "ortho", True, 1),
    ("lob_ortho_7x14", 7, 14, None, None, "lobatto", "ortho", True, 1),
    ("lg_fourpi_8x16", 8, 16, None, None, "legendre-gauss", "four-pi", True, 1),
    ("eq_schmidt_10x20_nocs", 10, 20, None, None, "equiangular", "schmidt", False, 1),
    ("lg_trunc_12x24_l6m5", 12, 24, 6, 5, "legendre-gauss", "ortho", True, 1),
    ("lg_batch2_5x9", 5, 9, None, None, "legendre-gauss", "ortho", True, 2),
]


def _rng(seed):
    return np.random.default_rng(seed)


def _pairs(z):
    z = np.asarray(z)
    return np.stack([z.real, z.imag], axis=-1)


def _call(cls, args, x, dtype):
    t = cls(*args)
    if dtype == torch.float32:
        for name, buf in list(t.named_buffers()):
            setattr(t, name, buf.to(torch.float32))
    return t(torch.from_numpy(x).to(dtype if not np.iscomplexobj(x) else
                                      (torch.complex64 if dtype == torch.float32 else torch.complex128))).numpy()


def _tol(cls, args, x, want):
    try:
        lo = _call(cls, args, x, torch.float32)
        err = float(np.abs(lo.astype(np.complex128 if np.iscomplexobj(lo) else np.float64) - want).max())
    except Exception:  # noqa: BLE001 - a float32 evaluation torch-harmonics refuses: the floor alone
        err = 0.0
    return max(16.0 * err, 64.0 * EPS32 * max(1.0, float(np.abs(want).max())))


def _resolve(nlat, nlon, lmax, mmax, grid):
    lmax = lmax or (nlat - 1 if grid == "lobatto" else nlat)
    mmax = mmax or nlon // 2 + 1
    return lmax, mmax


def gen(cls_name, vector, inverse):
    cls = getattr(th, cls_name)
    op = ("VSHT_" if vector else "SHT_") + ("INVERSE" if inverse else "FORWARD")
    f = Fixture(FAMILY, f"mojolearn.fft.{cls_name}", f"{REF} torch_harmonics.{cls_name}",
                f"mojolearn.fft.{cls_name}(nlat, nlon, lmax, mmax, grid, norm, csphase)(x, pairs=True)", REGEN)
    for k, (name, nlat, nlon, lmax, mmax, grid, norm, cs, batch) in enumerate(CASES):
        lm, mm = _resolve(nlat, nlon, lmax, mmax, grid)
        args = (nlat, nlon, lmax, mmax, grid, norm, cs)
        planes = (2,) if vector else ()
        rng = _rng(300 + k + (50 if vector else 0) + (25 if inverse else 0))
        if inverse:
            shape = (batch,) + planes + (lm, mm)
            z = f32(rng.standard_normal(shape)) + 1j * f32(rng.standard_normal(shape))
            # band-limited coefficients: l >= m (and l >= 1 for the vector transforms); every other entry zero
            l_idx, m_idx = np.meshgrid(np.arange(lm), np.arange(mm), indexing="ij")
            keep = (l_idx >= m_idx) & ((l_idx >= 1) if vector else True)
            z = z * keep
            z[..., :, 0] = z[..., :, 0].real
            if nlon % 2 == 0 and mm == nlon // 2 + 1:
                z[..., :, mm - 1] = z[..., :, mm - 1].real
            x = z
            words_in = _pairs(z)
        else:
            x = f32(rng.standard_normal((batch,) + planes + (nlat, nlon)))
            words_in = x
        want = _call(cls, args, x, torch.float64)
        tol = _tol(cls, args, x, want)
        out = want if not np.iscomplexobj(want) else _pairs(want)
        c = f.case(name).op(op).items(1).word("NLAT", nlat).word("NLON", nlon).word("LMAX", lm).word("MMAX", mm)
        c.word("GRID", GRIDS[grid]).word("NORM", NORMS[norm]).word("CSPHASE", 1 if cs else 0).word("BATCH", batch)
        c.input(words_in, 0)
        c.output(out, out.size, 0.0, tol)
        c.why("float32 Legendre sums and rfft of the same quadrature: 16 x a float32 torch-harmonics evaluation's "
              "error, at least 64 eps32 max(1, max |want|)."
              + (" Band-limited coefficients (l >= m, real m = 0 and Nyquist), which every implementation reads the "
                 "same way." if inverse else ""))
    return f


def main():
    write = main_args(sys.argv[1:])
    torch.set_num_threads(1)
    fixtures = [gen("RealSHT", False, False), gen("InverseRealSHT", False, True),
                gen("RealVectorSHT", True, False), gen("InverseRealVectorSHT", True, True)]
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
