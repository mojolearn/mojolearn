# SPDX-License-Identifier: Apache-2.0
"""The inputs of the cross-language identity cases (tests/xlang_identity/cases/*.f32, *.i32), from INTEGER arithmetic
only: a 32-bit linear congruential sequence gives whole numbers; a feature is a whole number k with |k| < 2**12 over
256 (exact in float32: a power-of-two scale of an integer below 2**24), a regression target a whole number below 2**17
over 256, a class a whole number. No language's random generator and no float formatting is involved, so the bytes are
the same wherever this runs.

    python3 tests/xlang_identity/gen_cases.py            writes the four files beside cases/cases.json
    python3 tests/xlang_identity/gen_cases.py --check    rc 1 when a file is missing or differs from what this gives

The arrays (their names, files, dtypes and shapes) are the ones cases/cases.json lists; a disagreement is refused.
One small serial pass by nature (a few thousand numbers from one sequence: each value depends on the one before).
"""
import argparse
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases"

N_TRAIN, N_TEST, N_FEATURES, N_CLASSES = 256, 64, 12, 3
SCALE = 256  # every float is an integer over 256: exact in float32


class Sequence:
    """Numerical Recipes' 32-bit LCG; `next_int(lo, hi)` a whole number in [lo, hi]."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next_int(self, lo, hi):
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return lo + (self.state >> 8) % (hi - lo + 1)


def center(c, j):
    """The integer centre of class c on feature j (three groups apart on most features)."""
    return (((c * 7 + j * 3) % 5) - 2) * 512


WEIGHTS = [(j % 5) - 2 for j in range(N_FEATURES)]


def rows(seq, n):
    """n rows: (integer features, integer regression target, class)."""
    out = []
    for i in range(n):
        c = i % N_CLASSES
        x = [center(c, j) + seq.next_int(-512, 512) for j in range(N_FEATURES)]
        y = sum(w * v for w, v in zip(WEIGHTS, x)) + seq.next_int(-128, 128)
        out.append((x, y, c))
    return out


def arrays():
    """{name: bytes} of the four inputs."""
    seq = Sequence(20261206)
    train = rows(seq, N_TRAIN)
    test = rows(seq, N_TEST)
    for x, y, _ in train + test:
        assert all(abs(v) < 2 ** 12 for v in x) and abs(y) < 2 ** 24

    def f32(values):
        return struct.pack("<%df" % len(values), *[v / SCALE for v in values])

    return {
        "X_train": f32([v for x, _, _ in train for v in x]),
        "X_test": f32([v for x, _, _ in test for v in x]),
        "y_reg": f32([y for _, y, _ in train]),
        "y_cls": struct.pack("<%di" % N_TRAIN, *[c for _, _, c in train]),
    }


ITEM = {"F32": 4, "I32": 4, "F64": 8, "I64": 8}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    args = ap.parse_args()
    spec = json.loads((CASES / "cases.json").read_text())["arrays"]
    made = arrays()
    if set(spec) != set(made):
        print("gen_cases: cases.json lists %s, the generator makes %s" % (sorted(spec), sorted(made)))
        return 1
    bad = 0
    for name, data in made.items():
        s = spec[name]
        n = 1
        for e in s["shape"]:
            n *= e
        if n * ITEM[s["dtype"]] != len(data):
            print("gen_cases: %s is %d bytes, cases.json says %s %s" % (name, len(data), s["dtype"], s["shape"]))
            return 1
        path = CASES / s["file"]
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                print("gen_cases: %s is missing or differs (run tests/xlang_identity/gen_cases.py)" % path)
                bad = 1
        else:
            path.write_bytes(data)
            print("gen_cases: wrote %s (%d bytes)" % (path, len(data)))
    return bad


if __name__ == "__main__":
    sys.exit(main())
