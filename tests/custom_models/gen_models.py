# SPDX-License-Identifier: Apache-2.0
"""The committed inputs of the custom-model cases (tests/custom_models/cases.json "arrays"), from INTEGER arithmetic
only: a 32-bit linear congruential sequence (`Sequence` below) gives whole numbers, and every float is a whole number
over a power of two, exact in float32. No language's random generator and no float formatting is involved, so the
bytes are the same wherever this runs.

    python3 tests/custom_models/gen_models.py            writes inputs/*.f32, *.i32 and *.i64 beside this file
    python3 tests/custom_models/gen_models.py --check    rc 1 when a file is missing or differs from what this gives

THE SIX PRETRAINED NETWORKS (MNIST-12, MobileNet V3 Small, ResNet-18, ResNet-50, SmolLM2-135M, SqueezeNet 1.1;
transformer/model_catalog.json) are files of 26 KB to 540 MB: never committed, fetched from their published sources by
the pinned URL and SHA-256 of cases.json, prepared by tests/custom_models/export_pretrained.py, kept in the dataset
store, and fed the inputs written here (image_mnist.f32; image_imagenet.f32, 600 KB, and token_ids_32.i64 from
`pretrained_inputs`) by the release check tests/native/release_pretrained.mojo. (The five tiny stand-ins of those
networks this file also wrote, models/*_tiny.onnx with their inputs image_rgb.f32 and token_ids.i64, and the ONNX
encoder they needed, _onnx_fixture.py, went 2026-12-15 with the custom-model evidence tool, their only runner: the
release check runs the six real networks. Recoverable in git history before that commit.)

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


def i64(values):
    return struct.pack("<%dq" % len(values), *values)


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
        **pretrained_inputs(),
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


#: SmolLM2-135M's vocabulary (its config.json vocab_size): the pretrained token ids are drawn below it
SMOLLM2_VOCAB = 49152


def pretrained_inputs():
    """The fixed inputs of the tier "pretrained" cases, at the shapes Appendix C.4 states (batch one: 1 x 3 x 224 x 224
    for the four ImageNet-shaped networks, 32 token ids for SmolLM2; MNIST-12 reads image_mnist.f32 above). Their own
    sequence (SEED + 1), so the inputs above keep their bytes: image values k / 2**8 with k in [-256, 256]
    (within [-1, 1]), token ids whole numbers in [0, SMOLLM2_VOCAB)."""
    seq = Sequence(SEED + 1)
    return {
        "image_imagenet.f32": f32(scaled(seq, 3 * 224 * 224, -256, 256, 8)),
        "token_ids_32.i64": i64(ints(seq, 32, 0, SMOLLM2_VOCAB - 1)),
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
