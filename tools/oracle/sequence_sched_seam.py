# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SEAM 5540: the oracle of the LR schedulers' ONE rounding (sequence/lr_exact.mojo).

    python3 -I tools/oracle/sequence_sched_seam.py [--write]

StepLR, ExponentialLR and OneCycleLR (linear and cos) are closed forms of the
step, evaluated exactly and rounded ONCE to float32 (ties to even), so their
bits are the same on every host. This oracle restates each schedule from
torch.optim.lr_scheduler's formulas with its OWN arithmetic (Decimal at 70
digits, pi by Machin, cos by its Taylor series; the float32 neighbour picked
by distance, not by the module's rounding helper) and pins, per step, the
exactly rounded word and the ALTERNATIVE word (the float64 closed form rounded
to float32, what torch computes and what a float schedule would carry) in
src/sequence/checks/sched_seam_5540.tsv. Without --write it reports whether the
committed file differs from what it would write (exit 1 when it does).

The check is native: src/checks/native_tests/lr_seam_5540.mojo builds each schedule through the public constructors'
admission (training/optimizer_schedule_plan.mojo) and requires
  1. the fixture SEPARATES the pinned spelling from the alternative, else VACUOUS;
  2. every lr_at bit pattern == the exactly rounded word.
The sabotage arm (sequence/checks/sabotage/seam_5540_sched_exact_round.patch)
evaluates StepLR and ExponentialLR in float64 first; the native check must FAIL.
The CPU and device columns share these host-side values (the optimizers take
lr as a host scalar), so there is one column.

(Moved from src/sequence/checks/sched_check.py by lane src-no-python, 2026-12-09: no Python under src/. The
behaviour check it used to run through the Python adapter is now the native check above; this script is its oracle
and imports no Mojolearn code. The orchestrator runs it once with --write to create the fixture.)

Serial by nature: about 750 exact evaluations, each a fraction of a millisecond, written in one pass; the native
check splits the rows across the host cores."""
import struct
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "src" / "sequence" / "checks" / "sched_seam_5540.tsv"
# LrSpec kinds (src/sequence/lr_table.mojo): 20 StepLR / ExponentialLR (a = step_size), 10 OneCycleLR (a = linear).
KIND_POW, KIND_ONECYCLE = 20, 10

getcontext().prec = 70


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_of_bits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def nearest_f32(d):
    """The float32 nearest to the Decimal (or Fraction) d, ties to even,
    found by comparing the distances of the neighbours of a first guess.
    Raises when d is within 1e-50 (relative) of a midpoint, where a 70-digit
    value could not decide."""
    q = Fraction(d) if not isinstance(d, Fraction) else d
    if q == 0:
        return 0.0
    guess = struct.unpack("<f", struct.pack("<f", float(q)))[0]
    b = f32_bits(guess)
    cands = [f32_of_bits(x) for x in (b - 1, b, b + 1) if 0 <= x < 0xFFFFFFFF]
    cands.sort(key=lambda c: (abs(Fraction(c) - q), f32_bits(c) & 1))
    best, second = cands[0], cands[1]
    gap = abs(abs(Fraction(best) - q) - abs(Fraction(second) - q))
    if gap < abs(q) * Fraction(1, 10 ** 50):
        raise SystemExit(f"UNDECIDABLE fixture: {float(q)!r} sits on a float32 midpoint")
    return best


def dec(q):
    return Decimal(q.numerator) / Decimal(q.denominator)


def pi_dec():
    def atan_inv(n):
        x = Decimal(1) / n
        x2 = x * x
        s, term, k = Decimal(0), x, 0
        while term != 0:
            s += term / (2 * k + 1) if k % 2 == 0 else -term / (2 * k + 1)
            term *= x2
            k += 1
            if k > 400:
                break
        return s
    return 16 * atan_inv(5) - 4 * atan_inv(239)


PI = pi_dec()


def cos_dec(x):
    s, term, k = Decimal(1), Decimal(1), 0
    x2 = x * x
    while True:
        term = -term * x2 / ((2 * k + 1) * (2 * k + 2))
        k += 1
        if abs(term) < Decimal(10) ** -68:
            break
        s += term
    return s


# ---------------------------------------------------------------- oracles
def o_step(base, step_size, gamma, t, alt):
    e = t - 1
    if alt:
        return struct.unpack("<f", struct.pack("<f", base * gamma ** (e // step_size)))[0]
    return nearest_f32(Fraction(base) * Fraction(gamma) ** (e // step_size))


def o_exp(base, gamma, t, alt):
    if alt:
        return struct.unpack("<f", struct.pack("<f", base * gamma ** (t - 1)))[0]
    return nearest_f32(Fraction(base) * Fraction(gamma) ** (t - 1))


def o_onecycle(max_lr, total, pct_start, strat, div, fdiv, t, alt):
    """torch OneCycleLR (two phases): the phase ends float(pct_start *
    total) - 1 and total - 1; annealing from start to end over pct."""
    step = t - 1
    mx = Fraction(max_lr)
    init = mx / Fraction(div)
    low = init / Fraction(fdiv)
    phases = [(Fraction(float(pct_start * total) - 1), init, mx), (Fraction(total - 1), mx, low)]
    start = Fraction(0)
    for i, (end, a, b) in enumerate(phases):
        if step <= end or i == len(phases) - 1:
            pct = (Fraction(step) - start) / (end - start)
            if alt:
                pf, af, bf = float(pct), float(a), float(b)
                if strat == "linear":
                    v = (bf - af) * pf + af
                else:
                    import math
                    v = bf + (af - bf) / 2.0 * (math.cos(math.pi * pf) + 1)
                return struct.unpack("<f", struct.pack("<f", v))[0]
            if strat == "linear":
                return nearest_f32((b - a) * pct + a)
            if pct > 1:
                pct = 2 - pct
            c = cos_dec(PI * dec(pct))
            return nearest_f32(dec(b) + dec(a - b) / 2 * (c + 1))
        start = end
    raise AssertionError


def f64_bits(x):
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def build_cases():
    """(name, (kind, a, c, f0, f1, f2, f3), oracle(t, alt), steps): the spec words are what the public constructors
    store (training/optimizer_schedule_plan.mojo `optimizer_decay_schedule`, `optimizer_cycle_schedule`)."""
    cases = []
    for base, ss, g in ((0.1, 3, 0.1), (0.037, 2, 0.93), (1e-3, 5, 0.77)):
        cases.append((f"StepLR({base}, {ss}, {g})", (KIND_POW, ss, 0, base, g, 0.0, 0.0),
                      lambda t, alt, base=base, ss=ss, g=g: o_step(base, ss, g, t, alt), 60))
    for base, g in ((0.1, 0.9), (0.01, 0.97), (3e-4, 0.999)):
        cases.append((f"ExponentialLR({base}, {g})", (KIND_POW, 1, 0, base, g, 0.0, 0.0),
                      lambda t, alt, base=base, g=g: o_exp(base, g, t, alt), 80))
    # Near-midpoint cases, built so the float64 closed form rounds ONTO a
    # float32 midpoint (then to even) while the exact value lies above it:
    # base = (1 + 2^-24 + 2^-52) 2^-k, gamma = 1 - 2^-53; at one decay step
    # the exact product is 2^-k (1 + 2^-24 + 2^-53 - ...), float64 rounds it
    # to the midpoint 2^-k (1 + 2^-24).
    mid_base = 1.0 + 2.0 ** -24 + 2.0 ** -52
    mid_gamma = 1.0 - 2.0 ** -53
    for k in (0, 7, 13):
        b = mid_base * 2.0 ** -k
        cases.append((f"ExponentialLR((1+2^-24+2^-52) 2^-{k}, 1-2^-53)", (KIND_POW, 1, 0, b, mid_gamma, 0.0, 0.0),
                      lambda t, alt, b=b: o_exp(b, mid_gamma, t, alt), 6))
        cases.append((f"StepLR((1+2^-24+2^-52) 2^-{k}, 2, 1-2^-53)", (KIND_POW, 2, 0, b, mid_gamma, 0.0, 0.0),
                      lambda t, alt, b=b: o_step(b, 2, mid_gamma, t, alt), 6))
    for strat in ("linear", "cos"):
        for mx, total, pct in ((0.1, 97, 0.3), (0.003, 50, 0.25)):
            # OneCycleLR(mx, total, pct_start=pct, anneal_strategy=strat): div_factor 25, final_div_factor 1e4
            cases.append((f"OneCycleLR({mx}, {total}, {pct}, {strat})",
                          (KIND_ONECYCLE, 1 if strat == "linear" else 0, total, mx, 25.0, 1e4, pct),
                          lambda t, alt, mx=mx, total=total, pct=pct, strat=strat:
                          o_onecycle(mx, total, pct, strat, 25.0, 1e4, t, alt), total))
    return cases


def render():
    """The fixture text and the number of separating steps."""
    lines = ["# GENERATED by tools/oracle/sequence_sched_seam.py --write; do not edit.",
             "# Seam 5540: the LR schedules' one rounding. One row per step: kind a c (src/sequence/lr_table.mojo",
             "# LrSpec words), f0 f1 f2 f3 as float64 bit patterns (decimal), the one-based step t, the exactly",
             "# rounded float32 word and the alternative word (float64 closed form rounded to float32), both",
             "# decimal; the case name last.",
             "# kind\ta\tc\tf0\tf1\tf2\tf3\tt\twant\talt\tname"]
    separated = 0
    for name, (kind, a, c, f0, f1, f2, f3), oracle, steps in build_cases():
        for t in range(1, steps + 1):
            want = f32_bits(oracle(t, False))
            alt = f32_bits(oracle(t, True))
            separated += want != alt
            lines.append("\t".join(str(v) for v in (kind, a, c, f64_bits(f0), f64_bits(f1), f64_bits(f2), f64_bits(f3),
                                                    t, want, alt, name)))
    return "\n".join(lines) + "\n", separated


def main(argv):
    write = "--write" in argv
    unknown = [a for a in argv if a != "--write"]
    if unknown:
        sys.exit(f"usage: {sys.argv[0]} [--write]   (unknown {unknown})")
    text, separated = render()
    if separated == 0:
        print("VACUOUS 5540_sched_exact_round: the fixture does not separate the pinned spelling from the alternative")
        return 1
    if write:
        FIXTURE.write_text(text)
        print(f"wrote {FIXTURE.relative_to(ROOT)} ({separated} separating steps)")
        return 0
    if not FIXTURE.is_file() or FIXTURE.read_text() != text:
        print(f"DIFFERS {FIXTURE.relative_to(ROOT)}: rerun with --write")
        return 1
    print(f"SAME {FIXTURE.relative_to(ROOT)} ({separated} separating steps)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
