#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of `mojolearn.lowbit` (lane oracle-G2, 2026-12-04): `pack_one` (bfloat16 and int8),
`widen_bf16` and `materialize_one` (int8).

    python3 -I tools/oracle/gen_lowbit.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/lowbit/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Nothing here is imported by a test or by the product.

References. bfloat16: torch (the version on the `reference` line) `x.to(torch.bfloat16)` (round to nearest even)
and `bits.view(torch.bfloat16).float()` (the widening), compared as bit patterns; the one documented difference is
the flush of a float32 subnormal input to zero before the narrowing (gemm/IDENTICAL_LOWBIT_CONTRACT.md L-2), which
torch does not do. int8 has no library of the same scheme: the expectation is the contract's closed form (L-3, L-4,
L-6) in numpy: the row exponent e = floor(log2 absmax) - 6 (0 for an all-zero row), the code
clip(rint(x 2^-e), -127, 127) with ties to even, and the dequantization code 2^e.

The fixture's words (checks/native_tests/oracle_lowbit.mojo): op LOW_TO_BF16 (`items` values; output the bf16 bits
as integers), LOW_FROM_BF16 (input the bits as integers stored as float32 words, exact below 2^24; output the
floats), LOW_QUANT_INT8 (ROWS, COLS; outputs the codes and the row exponents), LOW_DEQUANT_INT8 (ROWS, COLS; inputs
the codes and exponents as float32 integers; output the floats).
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "lowbit"
SEED = 20261204
REGEN = "python3 -I tools/oracle/gen_lowbit.py --write"
TORCH = f"torch {torch.__version__.split('+')[0]}"
TINY = float(np.finfo(np.float32).tiny)


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn.lowbit." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def bf16_bits(x):
    x = np.asarray(x, dtype=np.float32).copy()
    # the documented flush (L-2), sign kept: copysign, since 0.0 * np.sign(-0.0) is +0.0 (np.sign(-0.0) == 0.0), which
    # turned a -0.0 input into +0.0 before torch's narrowing (torch gives -0.0 its 0x8000)
    tiny = np.abs(x) < TINY
    x[tiny] = np.copysign(np.float32(0.0), x[tiny])
    t = torch.from_numpy(x).to(torch.bfloat16)
    return t.view(torch.int16).numpy().astype(np.int64) & 0xFFFF


def quant_int8(x):
    rows, cols = x.shape
    codes = np.zeros_like(x, dtype=np.float64)
    exps = np.zeros(rows)
    for r in range(rows):
        row = np.where(np.abs(x[r]) < TINY, 0.0, x[r].astype(np.float64))
        amax = np.max(np.abs(row))
        e = 0 if amax == 0 else int(np.frexp(amax)[1]) - 1 - 6
        exps[r] = e
        codes[r] = np.clip(np.rint(row * 2.0 ** -e), -127, 127)
    return codes, exps


def gen_pack_one():
    fix = fx("pack_one", f"bfloat16: {TORCH} x.to(torch.bfloat16) bits (round to nearest even; float32 subnormals"
             " flushed first, documented); int8: gemm/IDENTICAL_LOWBIT_CONTRACT.md L-3 / L-4 closed form in numpy",
             "mojolearn.lowbit.pack_one(x, 'bfloat16' | 'int8')")
    r = rng("pack")
    special = np.array([0.0, -0.0, 1.0, -1.0, 1.00390625, 1.005859375, 3.4028235e38, -3.39e38, np.inf, -np.inf,
                        1e-40, -1e-40, TINY, 65504.0, 1e-30], dtype=np.float32)
    for name, x in [("random", f32(r.normal(0, 1, 200))), ("wide_range", f32(r.normal(0, 1, 64) * 10.0 **
                                                                                  r.integers(-30, 30, 64))),
                    ("ties_and_specials", special)]:
        c = fix.case("bf16_" + name).op("LOW_TO_BF16").items(x.size).input(x, 0)
        c.output(bf16_bits(x), 1, 0.0, 0.0)
        c.why("exact: the bit pattern")
    for name, rows, cols, scale in [("matrix", 6, 9, 1.0), ("one", 1, 1, 1.0), ("wide_rows", 3, 70, 1e3),
                                    ("tiny_values", 4, 5, 1e-20), ("zero_row", 3, 4, 1.0)]:
        x = f32(r.normal(0, scale, (rows, cols)))
        if name == "zero_row":
            x[1] = 0.0
        codes, exps = quant_int8(x)
        c = fix.case("int8_" + name).op("LOW_QUANT_INT8").word("ROWS", rows).word("COLS", cols).items(rows)
        c.input(x, 0).output(codes, 1, 0.0, 0.0).output(exps, 1, 0.0, 0.0)
        c.why("exact: integer codes and exponents of the closed form")
    return fix


def gen_widen_bf16():
    fix = fx("widen_bf16", f"{TORCH} bits.view(torch.bfloat16).float() (exact widening)",
             "mojolearn.lowbit.widen_bf16(bits)")
    r = rng("widen")
    bits = np.concatenate([r.integers(0, 65536, 120), [0x0000, 0x8000, 0x7F80, 0xFF80, 0x3F80, 0x0001, 0x007F,
                                                       0x0080, 0x7F7F]])
    nonnan = np.array([b for b in bits if not (((b >> 7) & 0xFF) == 0xFF and (b & 0x7F) != 0)])
    want = torch.from_numpy(nonnan.astype(np.int16)).view(torch.bfloat16).float().numpy()
    c = fix.case("bits").op("LOW_FROM_BF16").items(nonnan.size).input(nonnan.astype(np.float32), 0)
    c.output(want, 1, 0.0, 0.0).why("exact: the widening appends sixteen zero bits (bf16 subnormals included)")
    return fix


def gen_materialize_one():
    fix = fx("materialize_one", "gemm/IDENTICAL_LOWBIT_CONTRACT.md L-6: code 2^e, exact (numpy), on the codes of"
             " L-3 / L-4; the round trip within one step of x (half a step below the clamp)",
             "mojolearn.lowbit.materialize_one(Int8Weight(codes, exponents))")
    r = rng("mat")
    for name, rows, cols, scale in [("matrix", 5, 8, 1.0), ("large", 2, 6, 1e30), ("small", 2, 6, 1e-30)]:
        x = f32(r.normal(0, scale, (rows, cols)))
        codes, exps = quant_int8(x)
        want = codes * 2.0 ** exps[:, None]
        assert np.all(np.abs(want - x) <= 2.0 ** exps[:, None] + 1e-300)  # half a step, or one at the clamp to 127
        c = fix.case(name).op("LOW_DEQUANT_INT8").word("ROWS", rows).word("COLS", cols).items(rows)
        c.input(codes, 0).input(exps, 0).output(want, 1, 0.0, 0.0)
        c.why("exact: an integer times a power of two")
    return fix


BUILDERS = [gen_pack_one, gen_widen_bf16, gen_materialize_one]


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
