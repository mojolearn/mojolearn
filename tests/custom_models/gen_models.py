# SPDX-License-Identifier: Apache-2.0
"""The committed inputs of the custom-model cases (tests/custom_models/cases.json "arrays"), from INTEGER arithmetic
only: a 32-bit linear congruential sequence (`Sequence` below) gives whole numbers, and every float is a whole number
over a power of two, exact in float32. No language's random generator and no float formatting is involved, so the
bytes are the same wherever this runs.

    python3 tests/custom_models/gen_models.py            writes inputs/*.f32 and *.i32 beside this file
    python3 tests/custom_models/gen_models.py --check    rc 1 when a file is missing or differs from what this gives

THE PRETRAINED NETWORK (MNIST-12, 26 KB; transformer/model_catalog.json): never committed here, fetched from its
published source by the pinned URL and SHA-256 of cases.json, prepared by tests/custom_models/export_pretrained.py, kept
in the dataset store, and fed the input written here (image_mnist.f32) by the release check
tests/native/release_pretrained.mojo. (Lane w507, 2026-12-19: the release check reads one small real network; the inputs
of the others, image_imagenet.f32 and token_ids_32.i64, went with them. Recoverable in git history before that commit.)

One small serial pass by nature (a few thousand numbers from one sequence: each value depends on the one before).
"""
import argparse
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"


class Sequence:
    """Numerical Recipes' 32-bit LCG; `next_int(lo, hi)` a whole number in [lo, hi]. (Was imported from
    tests/xlang_identity/gen_cases.py, deleted 2026-12-14 with the cross-language identity test: this file is its one
    user now.)"""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next_int(self, lo, hi):
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return lo + (self.state >> 8) % (hi - lo + 1)


SEED = 20261207


def ints(seq, n, lo, hi):
    return [seq.next_int(lo, hi) for _ in range(n)]


def scaled(seq, n, lo, hi, bits):
    """n floats k / 2**bits, k whole in [lo, hi] (exact in float32 while |k| < 2**24)."""
    return [k / float(1 << bits) for k in ints(seq, n, lo, hi)]


def f32(values):
    return struct.pack("<%df" % len(values), *values)


# ---- the inputs (cases.json "arrays")


def inputs():
    """{file name: bytes} of the committed inputs. The draws keep their order, so every file keeps its bytes (the
    deleted image_rgb and token_ids were drawn after image_mnist)."""
    seq = Sequence(SEED)
    return {
        "program_w.f32": f32(scaled(seq, 12 * 3, -256, 256, 8)),
        "program_b.f32": f32(scaled(seq, 3, -256, 256, 8)),
        "session_w0.f32": f32([0.0] * 12),
        "image_mnist.f32": f32(scaled(seq, 28 * 28, 0, 256, 8)),
        **tabular_inputs(),
    }


# the tabular inputs of the trained custom models (X_train, X_test, y_reg, y_cls: cases.json "arrays"), the bytes the
# deleted tests/xlang_identity/gen_cases.py wrote (its own seed and rules, kept so the files do not change): a feature
# a whole number k with |k| < 2**12 over 256, a regression target a whole number below 2**17 over 256, a class a whole
# number
N_TRAIN, N_TEST, N_FEATURES, N_CLASSES = 256, 64, 12, 3
TABULAR_SCALE = 256
TABULAR_WEIGHTS = [(j % 5) - 2 for j in range(N_FEATURES)]


def _tabular_rows(seq, n):
    """n rows: (integer features, integer regression target, class)."""
    out = []
    for i in range(n):
        c = i % N_CLASSES
        x = [(((c * 7 + j * 3) % 5) - 2) * 512 + seq.next_int(-512, 512) for j in range(N_FEATURES)]
        y = sum(w * v for w, v in zip(TABULAR_WEIGHTS, x)) + seq.next_int(-128, 128)
        out.append((x, y, c))
    return out


def tabular_inputs():
    """{file name: bytes} of the four tabular inputs."""
    seq = Sequence(20261206)
    train = _tabular_rows(seq, N_TRAIN)
    test = _tabular_rows(seq, N_TEST)
    for x, y, _ in train + test:
        assert all(abs(v) < 2 ** 12 for v in x) and abs(y) < 2 ** 24

    def scaled_f32(values):
        return struct.pack("<%df" % len(values), *[v / TABULAR_SCALE for v in values])

    return {
        "X_train.f32": scaled_f32([v for x, _, _ in train for v in x]),
        "X_test.f32": scaled_f32([v for x, _, _ in test for v in x]),
        "y_reg.f32": scaled_f32([y for _, y, _ in train]),
        "y_cls.i32": struct.pack("<%di" % N_TRAIN, *[c for _, _, c in train]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    args = ap.parse_args()
    bad = 0
    for name, data in inputs().items():
        path = INPUTS / name
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                print("gen_models: %s is missing or differs (run tests/custom_models/gen_models.py)" % path)
                bad = 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            print("gen_models: wrote %s (%d bytes)" % (path, len(data)))
    return bad


if __name__ == "__main__":
    sys.exit(main())
