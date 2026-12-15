# SPDX-License-Identifier: Apache-2.0
"""The committed inputs and the five tiny ONNX models of the custom-model evidence (tests/custom_models/cases.json;
the record: verification/records/custom_models/latest/README.md), from INTEGER arithmetic only: a 32-bit linear
congruential sequence (`Sequence` below) gives whole numbers, and every float is a whole number over a power of two,
exact in float32. No language's random
generator, no float formatting and no `onnx` or `torch` package is involved: the ONNX files are written by the import
tests' protobuf encoder (tests/custom_models/_onnx_fixture.py, imported), so the bytes are the same wherever this
runs.

    python3 tests/custom_models/gen_models.py            writes inputs/*.f32, *.i64 and models/*.onnx beside this file
    python3 tests/custom_models/gen_models.py --check    rc 1 when a file is missing or differs from what this gives

THE SIX IMPORTED MODELS. The paper's six (MNIST-12, MobileNet V3 Small, ResNet-18, ResNet-50, SmolLM2-135M,
SqueezeNet 1.1; transformer/model_catalog.json) are pretrained files of 26 KB to 540 MB. MNIST-12 is already
committed (python_capi/mojolearn_capi/models/mnist-12-opset13.onnx, the original weights): the evidence imports that file. The
other five are not in the repository and are not light fixtures, so this writes each as a TINY model with the same
operators and block structure (one or two blocks, 8 to 16 channels, 32 x 32 images, 16 tokens), its weights whole
numbers over 2**10. Their digests show the imported operators agreeing across devices; they are not the pretrained
networks. The pretrained networks themselves are the tier "pretrained" cases (lane custom-evidence2): never committed,
fetched from their published sources by the pinned URL and SHA-256 of cases.json, prepared by
tests/custom_models/export_pretrained.py, kept in the dataset store, and fed the inputs `pretrained_inputs` writes here
(image_imagenet.f32, 600 KB, and token_ids_32.i64) by the release check tests/native/release_pretrained.mojo (since
2026-12-15; the evidence tool tools/ops/custom_model_evidence.py and its runner went then).

One small serial pass by nature (a few thousand numbers from one sequence: each value depends on the one before).
"""
import argparse
import importlib.util
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUTS = HERE / "inputs"
MODELS = HERE / "models"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # a dataclass in the loaded file looks its module up by name
    spec.loader.exec_module(module)
    return module


class Sequence:
    """Numerical Recipes' 32-bit LCG; `next_int(lo, hi)` a whole number in [lo, hi]. (Was imported from
    tests/xlang_identity/gen_cases.py, deleted 2026-12-14 with the cross-language identity test: this file is its one
    user now.)"""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next_int(self, lo, hi):
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return lo + (self.state >> 8) % (hi - lo + 1)


# The ONNX encoder is stdlib-only test tooling, beside this file (a byte copy of the old package's test tree's
# bindings/mojolearn/tests/_onnx_fixture.py, made by lane old-python-tools; the model bytes do not change).
_onnx = _load("onnx_fixture", HERE / "_onnx_fixture.py")
node, tensor, make_model = _onnx.node, _onnx.tensor, _onnx.make_model

SEED = 20261207
WEIGHT_BITS = 10  # a weight is k / 2**10 with |k| <= 256: within [-0.25, 0.25], exact in float32
OPSET = 17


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
    """{file name: bytes} of the committed inputs."""
    seq = Sequence(SEED)
    return {
        "program_w.f32": f32(scaled(seq, 12 * 3, -256, 256, 8)),
        "program_b.f32": f32(scaled(seq, 3, -256, 256, 8)),
        "session_w0.f32": f32([0.0] * 12),
        "image_mnist.f32": f32(scaled(seq, 28 * 28, 0, 256, 8)),
        "image_rgb.f32": f32(scaled(seq, 3 * 32 * 32, -256, 256, 8)),
        "token_ids.i64": i64(ints(seq, 16, 0, 31)),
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
    sequence (SEED + 1), so the smoke inputs above keep their bytes: image values k / 2**8 with k in [-256, 256]
    (within [-1, 1]), token ids whole numbers in [0, SMOLLM2_VOCAB)."""
    seq = Sequence(SEED + 1)
    return {
        "image_imagenet.f32": f32(scaled(seq, 3 * 224 * 224, -256, 256, 8)),
        "token_ids_32.i64": i64(ints(seq, 32, 0, SMOLLM2_VOCAB - 1)),
    }


# ---- the models


class Builder:
    """Nodes and initializers of one graph; weights drawn from one sequence in the order they are made."""

    def __init__(self, seed):
        self.seq = Sequence(seed)
        self.nodes, self.inits, self.count = [], [], 0

    def name(self, stem):
        self.count += 1
        return "%s_%d" % (stem, self.count)

    def weight(self, stem, shape, lo=-256, hi=256, bits=WEIGHT_BITS):
        n = 1
        for d in shape:
            n *= d
        t = tensor(self.name(stem), "f32", shape, scaled(self.seq, n, lo, hi, bits))
        self.inits.append(t)
        return t.name

    def const(self, stem, dtype, shape, values):
        t = tensor(self.name(stem), dtype, shape, values)
        self.inits.append(t)
        return t.name

    def op(self, op, inputs, **attrs):
        out = self.name(op.lower())
        self.nodes.append(node(op, inputs, [out], **attrs))
        return out

    def conv(self, x, cin, cout, k, stride=1, group=1, bias=True):
        w = self.weight("w", (cout, cin // group, k, k))
        args = [x, w] + ([self.weight("b", (cout,))] if bias else [])
        return self.op("Conv", args, kernel_shape=(k, k), strides=(stride, stride), pads=(k // 2,) * 4, group=group)

    def bn(self, x, c):
        scale = self.weight("gamma", (c,), 768, 1280)   # 0.75 .. 1.25
        shift = self.weight("beta", (c,))
        mean = self.weight("mean", (c,))
        var = self.weight("var", (c,), 512, 1536)        # 0.5 .. 1.5
        return self.op("BatchNormalization", [x, scale, shift, mean, var], epsilon=1e-5)

    def gemm(self, x, nin, nout):
        return self.op("Gemm", [x, self.weight("fc", (nout, nin)), self.weight("fcb", (nout,))], transB=1)

    def write(self, path, inputs, out, out_shape):
        last = self.nodes[-1]
        last.outputs = ["y"]
        for n in self.nodes:  # the graph's output keeps its name "y"
            n.inputs = ["y" if i == out else i for i in n.inputs]
        return make_model(str(path), self.nodes, inputs, [("y", "f32", out_shape)], self.inits, opset=OPSET)


IMAGE = ("x", "f32", (1, 3, 32, 32))


def mobilenet_v3_small(path):
    b = Builder(SEED + 1)
    h1 = b.op("HardSwish", [b.conv("x", 3, 8, 3, stride=2)])                      # [1, 8, 16, 16]
    d = b.op("HardSwish", [b.conv(h1, 8, 8, 3, group=8)])                         # depthwise
    s = b.op("GlobalAveragePool", [d])
    s = b.op("Relu", [b.conv(s, 8, 4, 1)])
    g = b.op("HardSigmoid", [b.conv(s, 4, 8, 1)], alpha=1.0 / 6.0)                # squeeze-and-excitation gate
    e = b.op("Mul", [d, g])
    r = b.op("Add", [b.conv(e, 8, 8, 1), h1])                                     # projection + residual
    f = b.op("Flatten", [b.op("GlobalAveragePool", [r])])
    y = b.gemm(b.op("HardSwish", [b.gemm(f, 8, 16)]), 16, 10)
    return b.write(path, [IMAGE], y, (1, 10))


def _basic_block(b, x, cin, cout, stride):
    h = b.op("Relu", [b.bn(b.conv(x, cin, cout, 3, stride=stride, bias=False), cout)])
    h = b.bn(b.conv(h, cout, cout, 3, bias=False), cout)
    short = x if (stride == 1 and cin == cout) else b.bn(b.conv(x, cin, cout, 1, stride=stride, bias=False), cout)
    return b.op("Relu", [b.op("Add", [h, short])])


def _stem(b):
    h = b.op("Relu", [b.bn(b.conv("x", 3, 8, 3, bias=False), 8)])
    return b.op("MaxPool", [h], kernel_shape=(2, 2), strides=(2, 2))             # [1, 8, 16, 16]


def resnet18(path):
    b = Builder(SEED + 2)
    h = _basic_block(b, _stem(b), 8, 8, 1)
    h = _basic_block(b, h, 8, 16, 2)                                              # [1, 16, 8, 8]
    y = b.gemm(b.op("Flatten", [b.op("GlobalAveragePool", [h])]), 16, 10)
    return b.write(path, [IMAGE], y, (1, 10))


def resnet50(path):
    b = Builder(SEED + 3)
    x = _stem(b)
    h = b.op("Relu", [b.bn(b.conv(x, 8, 4, 1, bias=False), 4)])
    h = b.op("Relu", [b.bn(b.conv(h, 4, 4, 3, bias=False), 4)])
    h = b.bn(b.conv(h, 4, 16, 1, bias=False), 16)
    short = b.bn(b.conv(x, 8, 16, 1, bias=False), 16)
    h = b.op("Relu", [b.op("Add", [h, short])])
    y = b.gemm(b.op("Flatten", [b.op("GlobalAveragePool", [h])]), 16, 10)
    return b.write(path, [IMAGE], y, (1, 10))


def squeezenet1_1(path):
    b = Builder(SEED + 4)
    h = b.op("Relu", [b.conv("x", 3, 8, 3, stride=2)])                           # [1, 8, 16, 16]
    h = b.op("MaxPool", [h], kernel_shape=(3, 3), strides=(2, 2))                 # [1, 8, 7, 7]
    sq = b.op("Relu", [b.conv(h, 8, 4, 1)])
    h = b.op("Concat", [b.op("Relu", [b.conv(sq, 4, 8, 1)]), b.op("Relu", [b.conv(sq, 4, 8, 3)])], axis=1)
    h = b.op("Relu", [b.conv(h, 16, 10, 1)])
    y = b.op("Flatten", [b.op("GlobalAveragePool", [h])])
    return b.write(path, [IMAGE], y, (1, 10))


T, VOCAB, D, HEADS, FF = 16, 32, 8, 2, 16


def _rms(b, x, two, eps):
    m = b.op("ReduceMean", [b.op("Pow", [x, two])], axes=(-1,), keepdims=1)
    n = b.op("Div", [x, b.op("Sqrt", [b.op("Add", [m, eps])])])
    return b.op("Mul", [n, b.weight("rms", (D,), 768, 1280)])


def smollm2(path):
    """A Llama decoder of one layer (SmolLM2's operators; the rotary position tables are left out)."""
    b = Builder(SEED + 5)
    two = b.const("two", "f32", (), [2.0])
    eps = b.const("eps", "f32", (), [1.0 / (1 << 16)])
    table = b.weight("embed", (VOCAB, D))
    h = b.op("Gather", [table, "ids"], axis=0)                                    # [1, T, D]
    n = _rms(b, h, two, eps)
    heads = b.const("heads", "i64", (4,), [1, T, HEADS, D // HEADS])
    flat = b.const("flat", "i64", (3,), [1, T, D])

    def split(z):
        return b.op("Transpose", [b.op("Reshape", [z, heads])], perm=(0, 2, 1, 3))  # [1, H, T, hd]

    q = split(b.op("MatMul", [n, b.weight("wq", (D, D))]))
    k = split(b.op("MatMul", [n, b.weight("wk", (D, D))]))
    v = split(b.op("MatMul", [n, b.weight("wv", (D, D))]))
    scores = b.op("Mul", [b.op("MatMul", [q, b.op("Transpose", [k], perm=(0, 1, 3, 2))]),
                          b.const("scale", "f32", (), [0.5])])                    # 1 / sqrt(hd)
    lower = b.op("Trilu", [b.const("ones", "f32", (T, T), [1.0] * (T * T))], upper=0)
    mask = b.op("Mul", [b.op("Sub", [lower, b.const("one", "f32", (), [1.0])]),
                        b.const("big", "f32", (), [16384.0])])                    # 0 on and below, -16384 above
    p = b.op("Softmax", [b.op("Add", [scores, mask])], axis=-1)
    a = b.op("Reshape", [b.op("Transpose", [b.op("MatMul", [p, v])], perm=(0, 2, 1, 3)), flat])
    h2 = b.op("Add", [h, b.op("MatMul", [a, b.weight("wo", (D, D))])])
    n2 = _rms(b, h2, two, eps)
    g = b.op("MatMul", [n2, b.weight("wg", (D, FF))])
    silu = b.op("Mul", [g, b.op("Sigmoid", [g])])
    u = b.op("MatMul", [n2, b.weight("wu", (D, FF))])
    h3 = b.op("Add", [h2, b.op("MatMul", [b.op("Mul", [silu, u]), b.weight("wd", (FF, D))])])
    n3 = _rms(b, h3, two, eps)
    y = b.op("MatMul", [n3, b.op("Transpose", [table], perm=(1, 0))])           # the tied head
    return b.write(path, [("ids", "i64", (1, T))], y, (1, T, VOCAB))


MODEL_WRITERS = {
    "mobilenet_v3_small_tiny.onnx": mobilenet_v3_small,
    "resnet18_tiny.onnx": resnet18,
    "resnet50_tiny.onnx": resnet50,
    "squeezenet1_1_tiny.onnx": squeezenet1_1,
    "smollm2_tiny.onnx": smollm2,
}


def models(directory):
    """{file name: bytes} of the five models, written into `directory` first (the encoder writes files)."""
    out = {}
    for name, writer in MODEL_WRITERS.items():
        path = Path(directory) / name
        writer(path)
        out[name] = path.read_bytes()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    args = ap.parse_args()
    bad = 0
    with tempfile.TemporaryDirectory() as scratch:
        made = [(INPUTS / name, data) for name, data in inputs().items()]
        made += [(MODELS / name, data) for name, data in models(scratch).items()]
    for path, data in made:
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
