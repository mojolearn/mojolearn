#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the random streams (lane oracle-G2, 2026-12-04): `Sobol`, `Halton` and `RandomStream`.

    python3 -I tools/oracle/gen_randstreams.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/randstreams/ differ from what it would write
(exit 1 when any does); with --write it rewrites them. Run it with an environment holding SciPy 1.18: SciPy is called
here, offline, ONCE per regeneration; nothing here is imported by a test or by the product.

References.
- Unscrambled Sobol: scipy.stats.qmc.Sobol(d, scramble=False) (Joe-Kuo direction numbers, Gray-code order). The
  docstring says a point is float32 from 24 bits of its 32-bit word, so the expectation is SciPy's point truncated to
  24 bits, exactly (scipy's 30-bit words share those top bits).
- Unscrambled Halton: scipy.stats.qmc.Halton(d, scramble=False), cross-checked against the exact radical inverse
  (fractions.Fraction); the docstring's float32 is floor(x 2^24) 2^-24 of the exact value, exactly.
- Scrambled Sobol and Halton use Mojolearn's own random matrices and digit maps (scipy draws its own), so their bits
  are not SciPy's: the deliberate difference is recorded, and the invariant checked instead is the one both
  scramblings keep: for Sobol, every dimension of the first 2^m points has one point in each interval of length 2^-m,
  and the first two dimensions form a (0, m, 2)-net (one point in every elementary box of area 2^-m); for Halton,
  dimension j of the first b_j^k points has one point in each interval of length b_j^-k.
- RandomStream: the Random123 Philox4x32-10 known-answer vectors (Salmon et al. 2011, kat_vectors) through the
  stream's block (key = the seed's two words, counter = the block's two words then the stream's), and `random()`'s
  draw i as the docstring's map (word i mod 4 of block i // 4, (w >> 8) 2^-24) of a Philox4x32-10 written here from
  the Random123 specification and checked against those vectors.

The fixture's words are this family's (checks/native_tests/oracle_randstreams.mojo):
- op QMC_POINTS: KIND 1 Sobol, 2 Halton (randstreams/qmc.mojo QMC_*), D, SCRAMBLE, SEED, FIRST, `items` the points;
  output the (items, D) points.
- op QMC_STRATA: KIND, D, SCRAMBLE, SEED, N (points from 0), DIM (-1: every dimension) and NET (1: the 2-D boxes of
  dimensions 0 and 1); output the point count of every interval (or box), each expected to be 1.
- op RS_BLOCK: SEED, STREAM, BLOCK; output the block's four 32-bit words.
- op RS_UNIFORM: SEED, STREAM, FIRST, `items` the draws; output the draws.
"""
import fractions
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.stats import qmc

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "randstreams"
REGEN = "python3 -I tools/oracle/gen_randstreams.py --write"
SCIPY = f"scipy {scipy.__version__}"
SOBOL, HALTON = 1, 2
M32 = 0xFFFFFFFF


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def trunc24(x):
    return np.floor(np.asarray(x, dtype=np.float64) * 2.0 ** 24) / 2.0 ** 24


def points_case(fix, name, kind, d, first, n, want, scramble=0, seed=0):
    c = fix.case(name).op("QMC_POINTS").word("KIND", kind).word("D", d).word("SCRAMBLE", scramble)
    c.word("SEED", seed).word("FIRST", first).items(n)
    c.output(want, 1, 0.0, 0.0)
    c.why("exact: the float32 point is the reference truncated to 24 bits (the docstring's contract)")


def strata_case(fix, name, kind, d, n, scramble, seed, dim=-1, net=0):
    c = fix.case(name).op("QMC_STRATA").word("KIND", kind).word("D", d).word("SCRAMBLE", scramble)
    c.word("SEED", seed).word("N", n).word("DIM", dim).word("NET", net).items(n)
    if net:
        m = n.bit_length() - 1
        cells = (m + 1) * n
    else:
        cells = n * (d if dim < 0 else 1)
    c.output(np.ones(cells), 1, 0.0, 0.0)
    c.why("invariant, exact: a scrambled net keeps one point in every stratum (counts are integers)")


def gen_sobol():
    fix = fx("Sobol", f"{SCIPY} scipy.stats.qmc.Sobol(d, scramble=False).random(n) after fast_forward(first),"
             " truncated to 24 bits; scrambled: the (0, m, s)-net stratification invariant (Mojolearn's scrambling"
             " draws its own matrices: a deliberate difference from SciPy's bits)",
             "mojolearn.Sobol(d, scramble, seed).fast_forward(first).random(n)")
    for name, d, first, n in [("d1", 1, 0, 64), ("d2", 2, 0, 64), ("d5", 5, 0, 32), ("d37", 37, 0, 16),
                              ("window", 6, 1000, 16), ("far", 3, 2 ** 20 + 7, 8)]:
        s = qmc.Sobol(d, scramble=False)
        if first:
            s.fast_forward(first)
        points_case(fix, name, SOBOL, d, first, n, trunc24(s.random(n)))
    for name, d, m, seed in [("scrambled_strata", 5, 6, 7), ("scrambled_strata_d37", 37, 4, 12345),
                             ("unscrambled_strata", 4, 7, 0)]:
        strata_case(fix, name, SOBOL, d, 2 ** m, int(name != "unscrambled_strata"), seed)
    strata_case(fix, "scrambled_net_2d", SOBOL, 2, 2 ** 6, 1, 99, net=1)
    strata_case(fix, "scrambled_net_2d_seed0", SOBOL, 3, 2 ** 5, 1, 0, net=1)
    c = fix.case("d_zero").op("QMC_POINTS").word("KIND", SOBOL).word("D", 0).word("SCRAMBLE", 0).word("SEED", 0)
    c.word("FIRST", 0).items(1).outslot(1, 1).refuse("Sobol needs 1 <= d <= 21201")
    c = fix.case("d_21202").op("QMC_POINTS").word("KIND", SOBOL).word("D", 21202).word("SCRAMBLE", 0).word("SEED", 0)
    c.word("FIRST", 0).items(1).outslot(1, 1).refuse("Maximum supported dimensionality is 21201.")
    c = fix.case("past_the_end").op("QMC_POINTS").word("KIND", SOBOL).word("D", 1).word("SCRAMBLE", 0)
    c.word("SEED", 0).word("FIRST", 2 ** 32 - 1).items(2).outslot(2, 1).refuse("the sequence has")
    return fix


def radical_inverse(i, b):
    x, f = fractions.Fraction(0), fractions.Fraction(1, b)
    while i:
        i, digit = divmod(i, b)
        x += digit * f
        f /= b
    return x


def halton_exact(d, first, n):
    primes = []
    c = 2
    while len(primes) < d:
        if all(c % p for p in primes if p * p <= c):
            primes.append(c)
        c += 1
    out = np.zeros((n, d))
    for r in range(n):
        for j, b in enumerate(primes):
            out[r, j] = float(fractions.Fraction((radical_inverse(first + r, b) * 2 ** 24).__floor__(), 2 ** 24))
    return out, primes


def gen_halton():
    fix = fx("Halton", f"{SCIPY} scipy.stats.qmc.Halton(d, scramble=False).random(n) after fast_forward(first),"
             " checked against the exact radical inverse and truncated to 24 bits; scrambled: the per-dimension"
             " stratification invariant (Mojolearn's digit maps are its own: a deliberate difference from SciPy's"
             " bits)", "mojolearn.Halton(d, scramble, seed).fast_forward(first).random(n)")
    for name, d, first, n in [("d1", 1, 0, 40), ("d3", 3, 0, 40), ("d10", 10, 0, 20), ("d60", 60, 0, 6),
                              ("window", 4, 12345, 10), ("far", 2, 2 ** 21 + 3, 6)]:
        h = qmc.Halton(d, scramble=False)
        if first:
            h.fast_forward(first)
        ref = h.random(n)
        want, _ = halton_exact(d, first, n)
        assert np.all(np.abs(ref - want) < 2.0 ** -24 + 1e-12), name
        points_case(fix, name, HALTON, d, first, n, want)
    for name, d, dim, n, seed in [("scrambled_strata_base2", 3, 0, 2 ** 7, 5), ("scrambled_strata_base3", 3, 1,
                                                                                  3 ** 4, 5),
                                  ("scrambled_strata_base5", 3, 2, 5 ** 3, 77),
                                  ("scrambled_strata_base29", 10, 9, 29 ** 2, 1)]:
        strata_case(fix, name, HALTON, d, n, 1, seed, dim=dim)
    c = fix.case("d_zero").op("QMC_POINTS").word("KIND", HALTON).word("D", 0).word("SCRAMBLE", 0).word("SEED", 0)
    c.word("FIRST", 0).items(1).outslot(1, 1).refuse("Halton needs 1 <= d <= 10000")
    return fix


# ------------------------------------------------------------------------------------------------- Philox

PH_M0, PH_M1, PH_W0, PH_W1 = 0xD2511F53, 0xCD9E8D57, 0x9E3779B9, 0xBB67AE85
KAT = [((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
       ((M32, M32, M32, M32), (M32, M32), (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
       ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1))]


def philox(ctr, key):
    c, k = list(ctr), list(key)
    for r in range(10):
        if r:
            k = [(k[0] + PH_W0) & M32, (k[1] + PH_W1) & M32]
        p0, p1 = PH_M0 * c[0], PH_M1 * c[2]
        c = [((p1 >> 32) ^ c[1] ^ k[0]) & M32, p1 & M32, ((p0 >> 32) ^ c[3] ^ k[1]) & M32, p0 & M32]
    return tuple(c)


def signed64(v):
    """A 64-bit word as the signed integer of the same bits (fixture words are int64; the check casts back)."""
    return v - (1 << 64) if v >= (1 << 63) else v


def gen_randomstream():
    for ctr, key, want in KAT:
        assert philox(ctr, key) == want
    fix = fx("RandomStream", "Random123 Philox4x32-10 known-answer vectors (Salmon, Moraes, Dror, Shaw 2011,"
             " kat_vectors) and a Philox4x32-10 written from that specification and checked against them",
             "mojolearn.RandomStream(seed, stream).random(n) (draw i: word i mod 4 of block i // 4, (w >> 8) 2^-24)")
    for k, (ctr, key, want) in enumerate(KAT):
        seed = key[0] | (key[1] << 32)
        stream = ctr[2] | (ctr[3] << 32)
        block = ctr[0] | (ctr[1] << 32)
        c = fix.case(f"kat_{k}").op("RS_BLOCK").word("SEED", signed64(seed)).word("STREAM", signed64(stream))
        c.word("BLOCK", signed64(block))
        c.items(1).output(want, 1, 0.0, 0.0).why("exact: the published known-answer words")
    for name, seed, stream, first, n in [("seed0", 0, 0, 0, 37), ("seeded", 20261204, 3, 0, 64),
                                         ("offset_window", 7, 1, 1001, 23), ("high_words", 2 ** 40 + 5, 2 ** 33 + 9,
                                                                             2 ** 34 + 2, 9)]:
        want = []
        for i in range(first, first + n):
            w = philox(((i // 4) & M32, (i // 4) >> 32, stream & M32, stream >> 32), (seed & M32, seed >> 32))[i % 4]
            want.append((w >> 8) * 2.0 ** -24)
        c = fix.case(name).op("RS_UNIFORM").word("SEED", seed).word("STREAM", stream).word("FIRST", first).items(n)
        c.output(want, 1, 0.0, 0.0).why("exact: 24 bits of a Philox word scaled by 2^-24")
    return fix


BUILDERS = [gen_sobol, gen_halton, gen_randomstream]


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
