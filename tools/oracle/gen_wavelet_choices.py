#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes src/signal/wavelet_choices.mojo: what the definitions of the symlets and the coiflets leave open.

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_wavelet_choices.py [--write] [--jobs N]

Without --write it says whether the file differs from what it would write (exit 1 when it does).

SYMLETS sym4 .. sym20. A symlet of N vanishing moments has the squared response of the Daubechies filter dbN; the two
differ in which zeros stand outside the unit circle. The zeros come in groups (a real one, or a conjugate pair), one for
each root y with Im y >= 0 of Q(y) = sum_{k < N} C(N - 1 + k, k) y^k, sorted by Re y, the largest first (the order of
signal/wavelets.mojo `_half_band_roots`). A choice is one bit a group. All the choices are built here from the roots at 60
digits, and the one PyWavelets names symN is found by its distance; the file keeps the bits, no coefficient.

COIFLETS coif1 .. coif17. With w = z^-1, y = (2 - w - 1/w) / 4 and P(y) = sum_{k < K} C(K - 1 + k, k) y^k, every filter of
6 K taps with 2 K vanishing moments of the wavelet and 2 K - 1 of the scaling function about tap 2 K is
    h(w) = sqrt(2) w^(2K) (1 - y)^K [P(y) + y^K F(w)],   F(w) = sum_{n < 2K} f_n w^n
(Daubechies, "Orthonormal bases of compactly supported wavelets II"), and the f_n solve sum_k h_k h_(k + 2m) = [m = 0].
These equations have several solutions for a K; PyWavelets' coifK says which one is meant and is where Newton's method
starts. The 3 K equations are 2 K independent ones: with M(y) = |h|^2 / 2 they say M(y) + M(1 - y) = 1, and the form of h
makes the left side less 1 a multiple of (y (1 - y))^K, whose other factor has 2 K coefficients. The K dependent ones hold
wherever the 2 K do, so the residual always lies in the span of the 2 K columns and the least-squares step is Newton's.

That factor makes the columns nearly dependent, about 16^-K of their size apart from what the equations add, and
mpmath's qr_solve calls a matrix singular where a column's remainder has a SQUARED norm below 10^-digits: at 60 digits a
remainder of 1e-30. So the coiflets are solved at 240 digits, where only a truly singular system is stopped, until the
equations hold to 1e-100; each step is halved until the residual falls.

A wavelet neither search can settle, or whose filter is farther than 1e-7 from PyWavelets', is REFUSED: its reason is
printed, the file raises for it in words and names it in its REFUSED line (tools/oracle/gen_signal.py leaves it out of the
filters' oracle), and every other wavelet is written. PyWavelets (MIT) is called here, offline, and nowhere in the product."""
import math
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import mpmath as mp
import numpy as np
import pywt

OUT = pathlib.Path(__file__).resolve().parents[2] / "src" / "signal" / "wavelet_choices.mojo"
NEAR = 1e-7
COIFLET_DIGITS = 240
STEPS = 300
mp.mp.dps = 60


class Refused(Exception):
    """A search that did not settle on PyWavelets' wavelet."""


def convolve(a, b):
    c = [mp.mpf(0)] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            c[i + j] += u * v
    return c


def symlet(order):
    """(the bits, the distance, the next choice's distance)"""
    q = [mp.mpf(math.comb(order - 1 + k, k)) for k in range(order)]
    roots = mp.polyroots(q[::-1], maxsteps=2000, extraprec=2000)
    tiny = mp.mpf(10) ** -30
    ys = sorted((y for y in roots if mp.im(y) > -tiny), key=lambda y: -mp.re(y))
    groups = []
    for y in ys:
        c = 1 - 2 * y
        r = mp.sqrt(c * c - 1)
        z = min((c + r, c - r), key=abs)
        g = [mp.mpf(1), -mp.re(z)] if abs(mp.im(y)) < tiny else [mp.mpf(1), -2 * mp.re(z), abs(z) ** 2]
        s = sum(g)
        groups.append(np.array([float(v / s) for v in g]))
    assert sum(len(g) - 1 for g in groups) == order - 1
    want = np.array(pywt.Wavelet(f"sym{order}").rec_lo)
    # the partial products of every choice, a group and as many factors (1 + w) / 2 at a time
    rows = np.array([[math.sqrt(0.5), math.sqrt(0.5)]])
    for g in groups:
        half = np.array([1.0])
        for _ in range(len(g) - 1):
            half = np.convolve(half, [0.5, 0.5])
        pair = [np.convolve(g, half), np.convolve(g[::-1], half)]
        rows = np.array([np.convolve(row, f) for f in pair for row in rows])  # the group's bit is the highest so far
    gaps = np.max(np.abs(rows - want), axis=1)
    order_of = np.argsort(gaps)
    best, second = int(order_of[0]), int(order_of[1])
    if not (gaps[best] < NEAR and gaps[second] > 100 * NEAR):
        raise Refused(f"no one choice of the roots is PyWavelets' (distances {gaps[best]}, {gaps[second]})")
    return best, float(gaps[best]), float(gaps[second])


def coiflet(order):
    """(the taps, the distance)"""
    k2 = 2 * order
    y = [mp.mpf(-1) / 4, mp.mpf(1) / 2, mp.mpf(-1) / 4]  # centred
    one_y = [mp.mpf(1) / 4, mp.mpf(1) / 2, mp.mpf(1) / 4]
    low = [mp.mpf(1)]
    for _ in range(order):
        low = convolve(low, one_y)
    p = [mp.mpf(math.comb(2 * order - 2, order - 1))]
    for k in range(order - 2, -1, -1):
        p = convolve(p, y)
        p[len(p) // 2] += math.comb(order - 1 + k, k)
    root2 = mp.sqrt(2)
    taps = 6 * order
    fixed = [mp.mpf(0)] * taps
    a = convolve(low, p)
    for i, v in enumerate(a):
        fixed[k2 - len(a) // 2 + i] += root2 * v
    both = low
    for _ in range(order):
        both = convolve(both, y)
    assert len(both) == 4 * order + 1
    free = mp.zeros(taps, k2)
    for n in range(k2):
        for i, v in enumerate(both):
            free[i + n, n] = root2 * v
    want = pywt.Wavelet(f"coif{order}").rec_lo
    f, _ = mp.qr_solve(free, mp.matrix([mp.mpf(want[i]) - fixed[i] for i in range(taps)]))
    shifts = taps // 2

    def at(f):
        """(the taps, the equations' residual, its size)"""
        h = free * f
        h = [h[i] + fixed[i] for i in range(taps)]
        rest = [mp.fsum(h[i] * h[i + 2 * m] for i in range(taps - 2 * m)) - (1 if m == 0 else 0) for m in range(shifts)]
        return h, rest, mp.sqrt(mp.fsum(v * v for v in rest))

    h, rest, size = at(f)
    done = mp.mpf(10) ** -100
    for count in range(STEPS):
        if size < done:
            break
        slope = mp.matrix(shifts, k2)
        for m in range(shifts):
            # each tap's two partners in equation m; column n of `free` is column 0 moved by n taps
            pair = [(h[i + 2 * m] if i + 2 * m < taps else 0) + (h[i - 2 * m] if i >= 2 * m else 0) for i in range(taps)]
            for n in range(k2):
                slope[m, n] = mp.fsum(free[i + n, n] * pair[i + n] for i in range(len(both)))
        try:
            step, _ = mp.qr_solve(slope, mp.matrix([-v for v in rest]))
        except (ValueError, ZeroDivisionError) as error:
            raise Refused(f"the equations' matrix at step {count} is singular at {COIFLET_DIGITS} digits, the residual "
                          f"{mp.nstr(size, 3)} ({error})") from None
        part = mp.mpf(1)
        for _ in range(100):
            to = f + step * part
            h_to, rest_to, size_to = at(to)
            if size_to < size:
                break
            part /= 2
        else:
            raise Refused(f"no part of Newton's step {count} lowers the residual {mp.nstr(size, 3)}")
        f, h, rest, size = to, h_to, rest_to, size_to
    if not size < done:
        raise Refused(f"the residual is {mp.nstr(size, 3)} after {STEPS} steps of Newton's method")
    gap = max(abs(float(h[i]) - want[i]) for i in range(taps))
    if not gap < NEAR:
        raise Refused(f"the solution found is {gap} from PyWavelets'")
    return [float(v) for v in h], gap


def job(what):
    """(what, its answer or None, why it is refused or '')"""
    family, order = what
    try:
        if family == "sym":
            return what, symlet(order), ""
        with mp.workdps(COIFLET_DIGITS):
            return what, coiflet(order), ""
    except (Refused, mp.libmp.NoConvergence) as error:
        return what, None, str(error)
    except Exception as error:  # a defect of this program: say in which wavelet, and stop
        raise RuntimeError(f"{family}{order}: {type(error).__name__}: {error}") from error


def refusal(name):
    return (f'        raise Error("ValueError: mojolearn.signal: the wavelet {name} is not available: '
            f'its filter could not be derived from its definition")')


def text(found):
    refused = [family + str(order) for family, order in sorted(found) if found[(family, order)] is None]
    out = ["# SPDX-License-Identifier: Apache-2.0", "# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors",
           "# GENERATED by tools/oracle/gen_wavelet_choices.py; do not edit",
           "# REFUSED: " + (" ".join(refused) or "none"),
           '"""What the definitions of the symlets and the coiflets leave open (signal/wavelets.mojo reads both; the tool says how each',
           'is found). No import, no state."""', "", "",
           "def symlet_flips(order: Int) raises -> Int:",
           '    """The root groups (bit g: group g of signal/wavelets.mojo `_half_band_roots`) a symlet takes outside the unit circle."""']
    for order in range(4, 21):
        one = found[("sym", order)]
        out += [f"    if order == {order}:", refusal(f"sym{order}") if one is None else f"        return {one[0]}"]
    out += ['    raise Error("ValueError: a symlet has 4 to 20 vanishing moments here, got " + String(order))', "", "",
            "def coiflet_rec_lo(order: Int) raises -> List[Float64]:",
            '    """The low-pass reconstruction filter of a coiflet: 6 order taps, the solution of its equations to float64."""']
    for order in range(1, 18):
        out += [f"    if order == {order}:"]
        if found[("coif", order)] is None:
            out += [refusal(f"coif{order}")]
            continue
        taps = [repr(v) for v in found[("coif", order)][0]]
        out += ["        var h: List[Float64] = ["]
        out += ["            " + ", ".join(taps[i:i + 4]) + ("," if i + 4 < len(taps) else "") for i in range(0, len(taps), 4)]
        out += ["        ]", "        return h^"]
    out += ['    raise Error("ValueError: a coiflet has the order 1 to 17, got " + String(order))', ""]
    return "\n".join(out)


def main():
    args = sys.argv[1:]
    jobs = int(args[args.index("--jobs") + 1]) if "--jobs" in args else (os.cpu_count() or 1)
    # the largest first: a coiflet's equations grow with the cube of its order
    work = [("coif", k) for k in range(17, 0, -1)] + [("sym", n) for n in range(20, 3, -1)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        answers = sorted(pool.map(job, work), key=lambda answer: answer[0])
    found = {what: one for what, one, _ in answers}
    for what, one, why in answers:
        print(what[0] + str(what[1]), *(("REFUSED:", why) if one is None else ("distance", *one[1:])))
    made = text(found)
    same = OUT.exists() and OUT.read_text() == made
    if "--write" in args:
        OUT.write_text(made)
        print("wrote", OUT)
        return 0
    print("same" if same else "DIFFERS", OUT)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
