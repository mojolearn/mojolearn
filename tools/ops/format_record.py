#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE RECORD OF THE NUMERICAL FORMATS: what accuracy each format gives up, what a model trained or held in it scores, and what
memory it takes. Everything is asked of the library through its public Python functions, as a user asks it.

    python3 tools/ops/format_record.py                       run, and write docs/tests/latest/format_record.md and .tsv, whole
    python3 tools/ops/format_record.py --out DIR             the same two files in DIR (a second device's record)
    python3 tools/ops/format_record.py --check               run, write nothing, compare with the committed .tsv of the same column:
                                                             rc 1 with a line "FORMATREC <what> ..." per difference
    python3 tools/ops/format_record.py --compare A.tsv B.tsv two records, of any two columns; no library is loaded

THE LIBRARY is this checkout's adapter over MOJOLEARN_LIB_DIR (with MOJOLEARN_LIB_NAME and MOJOLEARN_RUNTIME_LIB_DIR, as every tool
here), or with --package installed the installed `mojolearn`. The column is the loaded library's own: a CPU library's record is
`cpu`, a GPU library's `nvidia`, `amd` or `apple`; --device says which is expected, and another one is refused. A library in `fast`
mode is refused: the record is of `identical`.

WHY THE RECORD DOES NOT DEPEND ON THE MACHINE. In `identical` mode the library's answers have the same bits on every device. The
rest is written so that it adds no difference: the inputs come from an integer stream (`words`), every sum of the statistics is
math.fsum (the exact sum, rounded once, so no order of adding shows), and what is left is single IEEE 754 operations. So each
row's hash, and each number, is the same on the CPU, NVIDIA, AMD and Apple columns, and the release's one verification compares them
with --compare. There is no time in the record.

THE INPUTS are generated here from names, by a stream of this file's own and not the library's, so that a fault of the library cannot
move what it is asked. They are of no data set.

WHAT IS CHECKED WHILE IT RUNS, each a failure of the run: the bytes of every packed array are what the format's layout says
(`packed_bytes`), no value comes back further from where it was than the format allows (`error_bound`), a fit ran every epoch,
and it ran on the column's device in `identical` mode.

PARALLEL: a unit is one format's accuracy, or one fit; each runs in a process of the pool, as many as the allocation's cores and memory
hold (tools/ops/allocation.py), and the library's own threads share out the cores that are left. On a GPU the processes share the one
device, and a call hands it whole matrices. The run prints its busy cores and the largest process, from which HOST_GIB is corrected.
"""
import argparse
import collections
import hashlib
import math
import multiprocessing
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "ops"))
import allocation  # noqa: E402

REPORT = "docs/tests/latest/format_record"
#: the library's vendor word -> the record's column
COLUMNS = {"cpu": "cpu", "cuda": "nvidia", "hip": "amd", "metal": "apple"}
#: what a process is planned at: host memory, and a GPU's. Planning figures, not measured ones: the run prints the peak
HOST_GIB, GPU_MB = 2, 1024

# ---- the formats

#: One format. `word`: the `operand_format` a perceptron trains in ("" where only its partner names one). `bits`: of a code.
#: `scale`: what shares a scale ("", "array", "row", "block"). The rest says which numbers a scale of 1 can hold: `digits` fraction
#: bits, `top` the exponent of the largest power of two, `largest` the largest number, `least` the exponent under which the
#: spacing no longer shrinks, `floor` the least exponent of a scale. `digits` None: a float32 is held as it is.
Format = collections.namedtuple("Format", "name word bits scale digits top largest least floor")
FORMATS = (
    Format("FP64", "float64", 64, "", None, 0, 0.0, 0, 0),
    Format("FP32", "float32", 32, "", None, 0, 0.0, 0, 0),
    Format("BF16", "bfloat16", 16, "", 7, 127, (2 - 2.0 ** -7) * 2.0 ** 127, -126, 0),
    Format("FP16", "float16", 16, "array", 10, 15, 65504.0, -14, -125),
    Format("FP8 E4M3", "fp8", 8, "array", 3, 8, 448.0, -6, -127),
    Format("FP8 E5M2", "", 8, "array", 2, 15, 57344.0, -14, -127),
    Format("FP4 E2M1", "fp4", 4, "array", 1, 2, 6.0, 0, -127),
    Format("MXFP8 E4M3", "mxfp8", 8, "block", 3, 8, 448.0, -6, -127),
    Format("MXFP8 E5M2", "", 8, "block", 2, 15, 57344.0, -14, -127),
    Format("MXFP4 E2M1", "mxfp4", 4, "block", 1, 2, 6.0, 0, -127),
    # (an integer's spacing is 1 everywhere: `least` is `top`, and `digits` too)
    Format("INT15", "int15", 16, "row", 13, 13, 16383.0, 13, -10000),
    Format("INT8", "int8", 8, "row", 6, 6, 127.0, 6, -10000),
    Format("INT4", "int4", 4, "row", 2, 2, 7.0, 2, -10000),
)
BY_NAME = {f.name: f for f in FORMATS}
TRAINED = tuple(f for f in FORMATS if f.word)
#: how the training tables name the two formats whose gradient has an element of its own
TRAINED_AS = {"FP8 E4M3": "FP8 (E4M3, gradient E5M2)", "MXFP8 E4M3": "MXFP8 (E4M3, gradient E5M2)"}
BLOCK = 32
#: the bytes of a scale, by what shares it: a scale byte, an int32 exponent
SCALE_TEXT = {"": "none", "array": "1 byte an array", "row": "4 bytes a row", "block": "1 byte for every 32 of a row"}
_LEAST_NORMAL = 2.0 ** -126


def is_integer(fmt):
    return fmt.name.startswith("INT")


def blocks_of(cols):
    return (cols + BLOCK - 1) // BLOCK


def packed_bytes(fmt, rows, cols):
    """The bytes of a rows x cols matrix packed in the format: its codes, each row from a byte on, and its scales."""
    scales = {"": 0, "array": 1, "row": 4 * rows, "block": rows * blocks_of(cols)}[fmt.scale]
    return rows * ((cols * fmt.bits + 7) // 8) + scales


def bytes_text(fmt):
    """`packed_bytes` in words, for r rows of c numbers."""
    codes = {4: "r ceil(c / 2)", 8: "r c"}.get(fmt.bits, "%d r c" % (fmt.bits // 8))
    return codes + {"": "", "array": " + 1", "row": " + 4 r", "block": " + r ceil(c / 32)"}[fmt.scale]


def _sharing(fmt, x):
    """The largest magnitude among the numbers that share a scale with each number of x."""
    a = np.abs(x.astype(np.float64))
    if fmt.scale == "array":
        return np.full(a.shape, a.max())
    if fmt.scale == "row":
        return np.repeat(a.max(axis=1, keepdims=True), a.shape[1], axis=1)
    across = np.empty_like(a)
    for start in range(0, a.shape[1], BLOCK):
        part = slice(start, start + BLOCK)
        across[:, part] = a[:, part].max(axis=1, keepdims=True)
    return across


def scale_exponents(fmt, x):
    """The exponent of the scale of each number of x, by the rule the functions state: the largest power of two not above the
    largest magnitude, over the format's largest power of two."""
    if not fmt.scale:
        return np.zeros(x.shape, dtype=np.int64)
    return np.maximum(np.frexp(_sharing(fmt, x))[1].astype(np.int64) - 1 - fmt.top, fmt.floor)


def error_bound(fmt, x):
    """How far a number of x may be from what comes back: half the spacing of the format's numbers around it, at its scale; past the
    format's largest number, the distance to that number. The integer formats take a number below float32's least normal one
    for 0, and INT15 a whole row whose exponent is below -126, for its profile has no such scale (src/checks/numerics_int15.mojo
    `dequant_int15_pinned`; INT8 and INT4 have)."""
    if fmt.digits is None:
        return np.zeros(x.shape)
    e = scale_exponents(fmt, x)
    v = np.ldexp(np.abs(x.astype(np.float64)), -e)
    half = np.ldexp(1.0, np.maximum(np.frexp(v)[1].astype(np.int64) - 1, fmt.least) - fmt.digits - 1)
    bound = np.ldexp(np.maximum(half, v - fmt.largest), e)
    if fmt.name == "INT15":
        bound = np.where(e < -126, np.abs(x.astype(np.float64)), bound)
    return bound + _LEAST_NORMAL if is_integer(fmt) else bound


# ---- the inputs

def words(name, count):
    """`count` 64-bit words of the stream `name`: SplitMix64 (Steele, Lea and Flood 2014) counted from the name's SHA-256.
    Integer arithmetic, so the same on every machine."""
    start = np.frombuffer(hashlib.sha256(name.encode()).digest()[:8], dtype="<u8").astype(np.uint64)
    z = start + np.arange(1, count + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def normal(name, shape):
    """Nearly normal numbers, mean 0 and variance 1: twelve uniform multiples of 2^-24 added (exactly), less 6."""
    count = int(np.prod(shape))
    parts = (words(name, 12 * count) >> np.uint64(40)).astype(np.int64).reshape(count, 12)
    return ((parts.sum(axis=1) - (6 << 24)) / float(1 << 24)).reshape(shape)


def magnitudes(name, shape, low, high, least=0.0):
    """float32 numbers m 2^e of either sign: e even over low .. high, m even over [1 + least, 2)."""
    w = words(name, int(np.prod(shape)))
    m = 1.0 + least + (1.0 - least) * ((w >> np.uint64(41)).astype(np.float64) * 2.0 ** -23)
    e = low + ((w >> np.uint64(8)) % np.uint64(high - low + 1)).astype(np.int64)
    sign = 1.0 - 2.0 * (w & np.uint64(1)).astype(np.float64)
    return np.ldexp(sign * m, e).astype(np.float32).reshape(shape)


#: rows of two whole blocks of 32 and a half one
ROUND_TRIP_SHAPE = (32, 80)
#: a range -> what is said of it
RANGES = collections.OrderedDict((
    ("near", "all magnitudes in [1/4, 2)"),
    ("top", "all in [1.5, 2), where the largest number of a format can lie below the one asked for"),
    ("spread", "over 24 powers of two, 2^-23 to 2"),
    ("tiny", "2^-140 to 2^-119, about float32's least normal number, 2^-126"),
    ("outlier", "[1/4, 2), and one number of the first row 4096 times as large"),
))


def round_trip_input(case):
    name = "round trip " + case
    if case == "top":
        return magnitudes(name, ROUND_TRIP_SHAPE, 0, 0, 0.5)
    if case == "spread":
        return magnitudes(name, ROUND_TRIP_SHAPE, -23, 0)
    if case == "tiny":
        return magnitudes(name, ROUND_TRIP_SHAPE, -140, -120)
    x = magnitudes(name, ROUND_TRIP_SHAPE, -2, 0)
    if case == "outlier":
        x[0, 5] *= np.float32(4096.0)
    return x


PRODUCTS = collections.OrderedDict((
    ("plain", "48 x 64 by 48 x 64, normal numbers"),
    ("long sums", "16 x 2048 by 16 x 2048, normal numbers"),
    ("rows apart", "48 x 64 by 48 x 64, every fourth row of both half as large as the one before"),
    ("columns apart", "48 x 64 by 48 x 64, every eighth column of both half as large as the one before"),
    ("cancelling", "48 x 128 by 48 x 128, the second half of each sum nearly the negative of the first"),
))


def product_input(case):
    """(a, b), float32, both by rows: the product asked for is a @ b.T."""
    def draw(what, shape):
        return normal("product %s %s" % (case, what), shape)
    if case == "long sums":
        a, b = draw("a", (16, 2048)), draw("b", (16, 2048))
    elif case == "cancelling":
        u, v = draw("u", (48, 64)), draw("v", (48, 64))
        a, b = np.hstack((u, u + draw("w", (48, 64)) / 64.0)), np.hstack((v, -v))
    else:
        a, b = draw("a", (48, 64)), draw("b", (48, 64))
        if case == "rows apart":
            by = np.ldexp(1.0, -(np.arange(48) // 4))[:, None]
            a, b = a * by, b * by
        elif case == "columns apart":
            by = np.ldexp(1.0, -(np.arange(64) // 8))[None, :]
            a, b = a * by, b * by
    return a.astype(np.float32), b.astype(np.float32)


#: the one network of each task, every parameter that changes the work stated. `tol` 0 and a patience past the last epoch: every
#: format takes the same steps
FEATURES, HIDDEN, BATCH, EPOCHS = 40, 64, 64, 30
TRAIN_ROWS, TEST_ROWS = 1024, 512
NETWORK = dict(hidden_layer_sizes=(HIDDEN,), activation="relu", solver="adam", alpha=1e-4, batch_size=BATCH,
               learning_rate_init=0.005, max_iter=EPOCHS, shuffle=True, random_state=0, tol=0.0, n_iter_no_change=EPOCHS + 1,
               early_stopping=False, beta_1=0.9, beta_2=0.999, epsilon=1e-8)
#: a task -> its estimator, its outputs, its score, what is said of it
Task = collections.namedtuple("Task", "estimator outputs score text")
TASKS = collections.OrderedDict((
    ("regression", Task("MLPRegressor", 1, "R^2", "y = |z0| + |z17| - |z33| + z5 / 2, and noise of standard deviation 1/8")),
    ("classification", Task("MLPClassifier", 4, "accuracy", "four classes: whether z0 + z17 > 0, and whether |z33| > |z5|")),
))


def task_data(task):
    """((X, y) to train, (X, y) held out). The columns of X are normal numbers z, columns 16 to 31 at half their size and 32 to
    39 at a quarter."""
    rows = TRAIN_ROWS + TEST_ROWS
    z = normal("task %s z" % task, (rows, FEATURES))
    X = (z * np.ldexp(1.0, -(np.arange(FEATURES) // 16))[None, :]).astype(np.float32)
    if task == "regression":
        y = np.abs(z[:, 0]) + np.abs(z[:, 17]) - np.abs(z[:, 33]) + z[:, 5] / 2 + normal("task noise", (rows,)) / 8
        y = y.astype(np.float32)
    else:
        y = (z[:, 0] + z[:, 17] > 0).astype(np.int64) + 2 * (np.abs(z[:, 33]) > np.abs(z[:, 5])).astype(np.int64)
    return (X[:TRAIN_ROWS], y[:TRAIN_ROWS]), (X[TRAIN_ROWS:], y[TRAIN_ROWS:])


# ---- the statistics: exact sums, rounded once

def fsum(a):
    return math.fsum(np.asarray(a, dtype=np.float64).ravel().tolist())


def relative_errors(x, y):
    """(largest, root mean square) of |y - x| / |x|; x has no zero."""
    true = x.astype(np.float64)
    r = np.abs(np.asarray(y, dtype=np.float64) - true) / np.abs(true)
    return float(r.max()), math.sqrt(fsum(r * r) / r.size)


def exact_product(a, b):
    """a @ b.T, each cell the exact sum rounded once to float64 (a product of two float32 numbers is a float64 number)."""
    left, right = a.astype(np.float64), b.astype(np.float64)
    return np.array([[math.fsum(cell) for cell in (row * right).tolist()] for row in left])


def frobenius(a):
    return math.sqrt(fsum(a * a))


def score_of(task, y, found):
    if task == "classification":
        return int(np.count_nonzero(np.asarray(found) == y)) / y.size
    y, found = y.astype(np.float64), np.asarray(found, dtype=np.float64).reshape(y.shape)
    mean = fsum(y) / y.size
    return 1.0 - fsum((y - found) ** 2) / fsum((y - mean) ** 2)


def digest(*arrays):
    """The SHA-256 of the arrays: each one's dtype, shape and little-endian bytes."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"))).reshape(a.shape)
        h.update(("%s %s;" % (a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


# ---- the library

class Library:
    """The public functions of each format, one form for all: `pack` and `product`."""

    def __init__(self, ml, device, vendor):
        self.ml, self.linalg, self.device, self.vendor = ml, ml.linalg, device, vendor

    def pack(self, fmt, x):
        """(the arrays that are stored, the numbers they give back) of a float32 matrix; their bytes are the layout's."""
        stored, values = self._pack(fmt, x)
        stored = [np.asarray(s) for s in stored]
        held, stated = sum(s.nbytes for s in stored), packed_bytes(fmt, *x.shape)
        if held != stated:
            raise RuntimeError("%s of %s takes %d bytes, its layout says %d" % (fmt.name, x.shape, held, stated))
        values = np.asarray(values)
        if values.shape != x.shape:
            raise RuntimeError("%s of %s comes back as %s" % (fmt.name, x.shape, values.shape))
        return stored, values

    def _pack(self, fmt, x):
        f, on, name = self.linalg, {"device": self.device}, fmt.name
        if name == "FP64":
            wide = x.astype(np.float64)
            return [wide], wide
        if name == "FP32":
            return [x], x
        if name == "BF16":
            bits = f.to_bf16(x, **on)
            return [bits], f.from_bf16(bits, **on)
        if name == "INT15":
            hi, lo, exponents = f.quantize_int15(x, **on)
            return [hi, lo, exponents], f.dequantize_int15(hi, lo, exponents, **on)
        if name == "INT8":
            codes, exponents = f.quantize_int8(x, **on)
            return [codes, exponents], f.dequantize_int8(codes, exponents, **on)
        if name == "INT4":
            codes, exponents = f.quantize_int4(x, **on)
            return [codes, exponents], f.dequantize_int4(codes, exponents, count=x.shape[1], **on)
        element = name.split()[-1].lower()
        if fmt.scale == "block":
            if element == "e2m1":
                codes, scales = f.to_mxfp4(x, **on)
                return [codes, scales], f.from_mxfp4(codes, scales, count=x.shape[1], **on)
            codes, scales = f.to_mxfp8(x, element, **on)
            return [codes, scales], f.from_mxfp8(codes, scales, element, **on)
        if name == "FP16":
            codes, scale = f.to_fp16(x, **on)
            values = f.from_fp16(codes, int(scale), **on)
        elif element == "e2m1":
            codes, scale = f.to_fp4(x, **on)
            values = f.from_fp4(codes, int(scale), count=x.shape[1], **on)
        else:
            codes, scale = f.to_fp8(x, element, **on)
            values = f.from_fp8(codes, int(scale), element, **on)
        return [codes, np.array([int(scale)], dtype=np.uint8)], values  # (one scale byte, which the functions give as an int)

    def product(self, fmt, a, b):
        """a @ b.T of two float32 matrices, both held in the format."""
        f, on, name = self.linalg, {"device": self.device}, fmt.name
        if name == "FP64":
            return f.matmul_fp64(a.astype(np.float64), b.astype(np.float64), transpose_b=True, **on)
        if name == "FP32":
            return f.matmul(a, b, transpose_b=True, **on)
        if name == "BF16":
            return f.matmul_bf16(f.to_bf16(a, **on), f.to_bf16(b, **on), transpose_b=True, **on)
        if name == "FP16":
            return f.matmul_fp16(a, b, transpose_b=True, **on)
        if name == "FP4 E2M1":
            return f.matmul_fp4(a, b, transpose_b=True, **on)
        if name == "MXFP4 E2M1":
            return f.matmul_mxfp4(a, b, **on)
        if is_integer(fmt):
            return {"INT15": f.matmul_int15, "INT8": f.matmul_int8, "INT4": f.matmul_int4}[name](a, b, **on)
        element = name.split()[-1].lower()
        if fmt.scale == "block":
            return f.matmul_mxfp8(a, b, element_a=element, element_b=element, **on)
        (left, s), (right, t) = f.to_fp8(a, element, **on), f.to_fp8(b, element, **on)
        return f.matmul_fp8(left, right, scale_a=int(s), scale_b=int(t), element_a=element, element_b=element, transpose_b=True,
                            **on)

    def fit(self, task, fmt, X, y):
        model = getattr(self.ml, TASKS[task].estimator)(operand_format=fmt.word, device=self.device, **NETWORK).fit(X, y)
        ran = model.vendor_used(), model.numeric_mode_used()
        if ran != (self.vendor, "identical"):
            raise RuntimeError("the %s fit in %s ran on %s in %s mode, not on %s in identical mode" % ((task, fmt.name) + ran
                                                                                                    + (self.vendor,)))
        if int(model.n_iter_) != EPOCHS:
            raise RuntimeError("the %s fit in %s ran %d epochs of %d" % (task, fmt.name, model.n_iter_, EPOCHS))
        return model

    def answer(self, task, fmt, weights, intercepts, X):
        """What a fitted float32 network answers when its weights are held in the format and read back for the product: the
        intercepts, the activations and the products are float32 (FP64: all float64). Each layer's weights are packed by the
        weights of one unit, the way its sums run."""
        wide = fmt.name == "FP64"
        h = X.astype(np.float64) if wide else X
        for layer, (w, b) in enumerate(zip(weights, intercepts)):  # driver-loop: over layers
            _, held = self.pack(fmt, np.ascontiguousarray(np.asarray(w).T))
            matmul = self.linalg.matmul_fp64 if wide else self.linalg.matmul
            h = np.asarray(matmul(h, held, transpose_b=True, device=self.device)) + np.asarray(b).reshape(1, -1).astype(h.dtype)
            if layer + 1 < len(weights):
                h = np.where(h > 0, h, h.dtype.type(0))  # (not maximum: which zero it answers for -0 is the processor's)
        return h[:, 0] if task == "regression" else np.argmax(h, axis=1)


# ---- the units, and the rows they give

#: One number of the record. `digest`: of the library's answers it was read from ("-": it is a count, of no answer).
Row = collections.namedtuple("Row", "table format case quantity value digest")


def accuracy_rows(library, fmt):
    """The round trips and the products of one format."""
    rows = []
    for case in RANGES:
        x = round_trip_input(case)
        stored, values = library.pack(fmt, x)
        far = np.abs(values.astype(np.float64) - x.astype(np.float64)) > error_bound(fmt, x)
        if far.any():
            at = tuple(int(i) for i in np.argwhere(far)[0])
            raise RuntimeError("%s, %s: %r comes back as %r, further than the format's half unit" % (
                fmt.name, case, float(x[at]), float(values[at])))
        largest, rms = relative_errors(x, values)
        said = digest(*stored, values)
        rows += [Row("round trip", fmt.name, case, "largest", largest, said), Row("round trip", fmt.name, case, "rms", rms, said)]
    for case in PRODUCTS:
        a, b = product_input(case)
        true, found = exact_product(a, b), np.asarray(library.product(fmt, a, b))
        rows.append(Row("product", fmt.name, case, "error", frobenius(found.astype(np.float64) - true) / frobenius(true),
                        digest(found)))
    return rows


def model_rows(library, fmt, task):
    """One fit; the float32 fit is also the model whose weights every format holds in turn."""
    (X, y), (X_test, y_test) = task_data(task)
    model = library.fit(task, fmt, X, y)
    weights, intercepts = [np.asarray(w) for w in model.coefs_], [np.asarray(b) for b in model.intercepts_]
    found = np.asarray(model.predict(X_test))
    curve = np.asarray(model.loss_curve_, dtype=np.float64)
    said = digest(*weights, *intercepts, curve, found)
    rows = [Row("training", fmt.name, task, "loss", float(curve[-1]), said),
            Row("training", fmt.name, task, "score", score_of(task, y_test, found), said)]
    if fmt.name == "FP32":
        for held in FORMATS:
            found = library.answer(task, held, weights, intercepts, X_test)
            rows.append(Row("inference", held.name, task, "score", score_of(task, y_test, found), digest(found)))
    return rows


def sizes_of(task):
    return (FEATURES, HIDDEN, TASKS[task].outputs)


def weight_bytes(fmt, task):
    """The weights of the task's network packed, a unit's weights a row (what `Library.answer` packs and `pack` measures)."""
    sizes = sizes_of(task)
    return sum(packed_bytes(fmt, outs, ins) for ins, outs in zip(sizes, sizes[1:]))


def _whole_words(count):
    return 4 * ((count + 3) // 4)


def rounded_array_bytes(fmt, rows, cols):
    """The buffer in which a training step holds a rounded rows x cols array (src/sequence/operand_mlp_step.mojo `_held_words`): of
    the block formats, by rows or by columns, whichever is larger."""
    if fmt.scale == "block":
        return max(_whole_words(r * ((c * fmt.bits + 7) // 8)) + _whole_words(r * blocks_of(c))
                   for r, c in ((rows, cols), (cols, rows)))
    return _whole_words((rows * cols * fmt.bits + 7) // 8)


def step_bytes(fmt, task):
    """What a fit with Adam keeps from step to step, from the buffers src/sequence/mlp_fit.mojo and operand_mlp_step.mojo take:
    {weights: and intercepts, optimizer: their gradient and the optimizer's three arrays, rounded: the arrays of one batch in the
    format with their scale words, transposes: the block formats' float32 work space}."""
    sizes = sizes_of(task)
    layers = list(zip(sizes, sizes[1:]))
    weights = sum(ins * outs + outs for ins, outs in layers) * (8 if fmt.name == "FP64" else 4)
    rounded = transposes = 0
    if fmt.name not in ("FP64", "FP32"):
        rounded = sum(rounded_array_bytes(fmt, BATCH, ins) + rounded_array_bytes(fmt, ins, outs)
                      + rounded_array_bytes(fmt, BATCH, outs) for ins, outs in layers)
        if fmt.scale == "block":
            transposes = 4 * (max(ins * outs for ins, outs in layers) + BATCH * max(sizes))
        else:
            rounded += 3 * 4 * len(layers)
    return collections.OrderedDict((("weights", weights), ("optimizer", 4 * weights), ("rounded", rounded),
                                    ("transposes", transposes)))


def counted_rows():
    """The rows that ask nothing of the library: the products' conditioning, and the bytes."""
    rows = []
    for case in PRODUCTS:
        a, b = product_input(case)
        spread = frobenius(exact_product(np.abs(a), np.abs(b))) / frobenius(exact_product(a, b))
        rows.append(Row("product", "-", case, "conditioning", spread, "-"))
    for task in TASKS:
        rows += [Row("weights", f.name, task, "bytes", weight_bytes(f, task), "-") for f in FORMATS]
        rows += [Row("step", f.name, task, what, count, "-") for f in TRAINED for what, count in step_bytes(f, task).items()]
    return rows


def units():
    """The fits first: they are the longest."""
    return [("fit", f.name, task) for task in TASKS for f in TRAINED] + [("accuracy", f.name, "") for f in FORMATS]


def unit_rows(library, unit):
    what, name, task = unit
    return accuracy_rows(library, BY_NAME[name]) if what == "accuracy" else model_rows(library, BY_NAME[name], task)


# ---- the processes

def load_library(package, device):
    """(Library, the runtime's own report). Refused unless it is the device asked for, in `identical` mode."""
    if package == "checkout":
        sys.path.insert(0, str(REPO / "python_capi"))
        import mojolearn_capi as ml
    else:
        import mojolearn as ml
    report = ml.runtime_report()
    vendor, mode = report["vendor"], report["numeric_mode"]
    on = "cpu" if vendor == "cpu" else "gpu"
    if mode != "identical" or vendor not in COLUMNS or (device and device != on):
        raise RuntimeError("the library is %s in %s mode; the record wants %s in identical mode" % (vendor, mode, device or "a device"))
    return Library(ml, on, vendor), report


_LIBRARY = None  # (a worker process's own)


def _open(package, device):
    global _LIBRARY
    _LIBRARY = load_library(package, device)


def _run(unit):
    import resource
    library, report = _LIBRARY
    rows = [] if unit is None else unit_rows(library, unit)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return rows, peak, {k: report.get(k) for k in ("vendor", "version", "gpu_arch", "library")}


def _pool(workers, package, device):
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_open,
                               initargs=(package, device))


def run(package, device, requested):
    """(rows, the library's report, [failure]) of every unit."""
    with _pool(1, package, device) as probe:  # (which library it is decides how many processes there are)
        try:
            report = probe.submit(_run, None).result()[2]
        except Exception as why:  # noqa: BLE001 (a process that could not load the library: its words are above)
            return [], {}, ["the library: %s" % why]
    todo = units()
    workers, why = allocation.workers(requested, HOST_GIB, None if report["vendor"] == "cpu" else GPU_MB,
                                      allocation.interpreter_threads(), units=len(todo))
    cores = allocation.cores()[0]
    os.environ.setdefault("MOJOLEARN_CPU_THREADS", str(max(1, cores // workers)))
    print("format_record: %d units, %d processes (%s), %s library threads each" % (
        len(todo), workers, why, os.environ["MOJOLEARN_CPU_THREADS"]), flush=True)
    before, rows, failures, peak = allocation.usage_sample(), [], [], 0
    with _pool(workers, package, device) as pool:
        waiting = {pool.submit(_run, unit): unit for unit in todo}
        counted = counted_rows()
        for done in as_completed(waiting):
            try:
                found, held, _ = done.result()
            except Exception as why:  # noqa: BLE001 (every unit's failure is reported, not the first alone)
                failures.append("%s: %s: %s" % (" ".join(filter(None, waiting[done])), type(why).__name__, why))
                continue
            rows, peak = rows + found, max(peak, held)
    print("format_record: busy cores %s of %d, the largest process %.2f GiB" % (
        allocation.busy_cores(before, allocation.usage_sample()), cores, peak / 2 ** 30), flush=True)
    return in_order(rows + counted), report, failures


def in_order(rows):
    """The rows in the order of the tables, whatever order the units ended in."""
    tables = ("round trip", "product", "training", "inference", "weights", "step")
    names = ["-"] + [f.name for f in FORMATS]
    cases = list(RANGES) + list(PRODUCTS) + list(TASKS)
    place = {id(r): (tables.index(r.table), names.index(r.format), cases.index(r.case)) for r in rows}
    return sorted(rows, key=lambda r: place[id(r)])  # (stable: a unit's own order of quantities stays)


# ---- the files

def tsv(rows, facts):
    lines = ["# %s\t%s" % item for item in facts.items()] + ["\t".join(Row._fields)]
    lines += ["\t".join((r.table, r.format, r.case, r.quantity, repr(r.value), r.digest)) for r in rows]
    return "\n".join(lines) + "\n"


def read_tsv(path):
    """(the facts, {(table, format, case, quantity): (value, digest)}) of a record."""
    facts, found = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            key, _, value = line[2:].partition("\t")
            facts[key] = value
            continue
        cells = line.split("\t")
        if len(cells) != len(Row._fields):
            raise ValueError("%s: a line of %d cells, not %d" % (path, len(cells), len(Row._fields)))
        if cells != list(Row._fields):
            found[tuple(cells[:4])] = tuple(cells[4:])
    return facts, found


def differences(old, new):
    """["<what> <row>: ..."] between two records' rows."""
    out = []
    for key in list(old) + [k for k in new if k not in old]:
        said = " / ".join(key)
        if key not in new:
            out.append("GONE %s" % said)
        elif key not in old:
            out.append("NEW %s" % said)
        elif old[key][1] != new[key][1]:
            out.append("HASH %s: %s, now %s" % (said, old[key][1][:16], new[key][1][:16]))
        elif old[key][0] != new[key][0]:
            out.append("VALUE %s: %s, now %s" % (said, old[key][0], new[key][0]))
    return out


def _small(v):
    return "0" if v == 0 else "%.1e" % v


def _table(head, body):
    return ["| %s |" % " | ".join(head), "| --- |" + " ---: |" * (len(head) - 1)] + ["| %s |" % " | ".join(row) for row in body]


def markdown(rows, facts):
    """The report: one table a quantity, the formats its rows, a sentence under each."""
    at = {r[:4]: r for r in rows}

    def value(*key):
        return at[key].value

    def trained(f):
        return TRAINED_AS.get(f.name, f.name)

    out = ["# The numerical formats: accuracy, model quality and memory", "",
           "Written whole by `python3 tools/ops/format_record.py`; every number, unrounded, is a line of `format_record.tsv` with the SHA-256 of "
           "the answers it was read from.", "",
           "Run on the column `%s` at commit `%s`, in `identical` mode. There the library's answers have the same bits on every device, "
           "so these numbers do not depend on the machine. They say nothing of speed." % (facts["column"], facts["commit"]), "",
           "Bitwise identity shows that a result can be reproduced. These tables show how much accuracy a format gives up, and how much memory "
           "it takes in return.", ""]
    ranges = "; ".join("%s: %s" % item for item in RANGES.items())
    for title, quantity, what in (("Packing and unpacking: the largest relative error", "largest", "The largest |y - x| / |x|"),
                                  ("Packing and unpacking: the root mean square relative error", "rms",
                                   "The root of the mean of ((y - x) / x)^2")):
        out += ["## " + title, ""]
        out += _table(["Format"] + list(RANGES), [[f.name] + [_small(value("round trip", f.name, case, quantity)) for case in RANGES]
                                                  for f in FORMATS])
        out += ["", "%s over a %d x %d matrix x of float32 numbers and the y that comes back (%s); 1 is a number that came back as 0." % (
            (what,) + ROUND_TRIP_SHAPE + (ranges,)), ""]
    out += ["## Matrix product: the relative error", ""]
    out += _table(["Format"] + list(PRODUCTS), [[f.name] + [_small(value("product", f.name, case, "error")) for case in PRODUCTS]
                                                for f in FORMATS])
    out += ["", "The Frobenius norm of the error of a @ b.T, both held in the format, over the norm of the product, each cell of which is the exact sum "
            "rounded once to float64 (%s)." % "; ".join(
                "%s: %s, conditioning %.3g" % (case, text, value("product", "-", case, "conditioning")) for case, text in PRODUCTS.items())
            + " The conditioning is the norm of |a| @ |b|.T over the norm of a @ b.T.", ""]
    network = "%d inputs, %d ReLU units, Adam with learning rate %g, %d epochs of batches of %d over %d rows, one seed" % (
        FEATURES, HIDDEN, NETWORK["learning_rate_init"], EPOCHS, BATCH, TRAIN_ROWS)
    tasks = "; ".join("%s: %s" % (name, task.text) for name, task in TASKS.items())
    out += ["## A model trained in the format", ""]
    out += _table(["Format"] + ["%s: %s" % (t, q) for t, task in TASKS.items() for q in ("final loss", task.score)],
                  [[trained(f)] + [text % value("training", f.name, t, q) for t in TASKS for q, text in (("loss", "%.4g"), ("score", "%.4f"))]
                   for f in TRAINED])
    out += ["", "The loss of the last epoch, and the score on %d held-out rows, of one network a task (%s) on generated data (%s); only "
            "`operand_format` differs between the rows." % (TEST_ROWS, network, tasks), ""]
    out += ["## A model trained in FP32, its weights held in the format", ""]
    out += _table(["Format"] + ["%s: %s" % (t, task.score) for t, task in TASKS.items()],
                  [[f.name] + ["%.4f" % value("inference", f.name, t, "score") for t in TASKS] for f in FORMATS])
    out += ["", "The score on the same held-out rows of the FP32 networks above when their weights are packed in the format and read back; the "
            "inputs, the intercepts and the arithmetic stay float32 (FP64: float64).", ""]
    out += ["## Memory: the weights", ""]
    body = []
    count = {t: sum(ins * outs for ins, outs in zip(sizes_of(t), sizes_of(t)[1:])) for t in TASKS}
    for f in FORMATS:
        held = [value("weights", f.name, t, "bytes") for t in TASKS]
        body.append([f.name, "%d" % f.bits, SCALE_TEXT[f.scale], bytes_text(f)] + ["%d" % h for h in held]
                    + ["%.2f" % (8.0 * sum(held) / sum(count.values()))])
    out += _table(["Format", "bits a code", "scale", "bytes of r rows of c"] + ["%s: bytes" % t for t in TASKS] + ["bits a weight"], body)
    out += ["", "The bytes of the packed weights of the two networks above (%s), a unit's weights a row, codes and scales together; at whole blocks "
            "MXFP8 takes 8.25 bits a number and MXFP4 4.25." % ", ".join("%s: %d" % item for item in count.items()), ""]
    out += ["## Memory: a training step", ""]
    out += _table(["Format"] + ["%s: %s" % (t, w) for t in TASKS for w in ("weights", "gradient and optimizer", "rounded arrays", "transposes")],
                  [[trained(f)] + ["%d" % value("step", f.name, t, w) for t in TASKS for w in step_bytes(f, t)] for f in TRAINED])
    out += ["", "Bytes, counted from the arrays a fit holds beside the batch and its activations. A reduced format does not make training take "
            "less memory: the weights that the optimizer updates, their gradient and the optimizer's state stay float32 (FP64: float64), and "
            "the rounded arrays are held beside them. What takes less memory is a model that is stored or used in the format.", ""]
    out += ["## The answers' hashes", ""]
    groups = [("round trips", "round trip", list(RANGES)), ("products", "product", list(PRODUCTS))]
    groups += [("%s: trained" % t, "training", [t]) for t in TASKS] + [("%s: weights held" % t, "inference", [t]) for t in TASKS]
    first = {}
    for r in rows:
        first.setdefault(r[:3], r.digest)
    body = []
    for f in FORMATS:
        cells = []
        for _, table, cases in groups:
            said = [first[(table, f.name, case)] for case in cases if (table, f.name, case) in first]
            cells.append("`%s`" % hashlib.sha256("".join(said).encode()).hexdigest()[:16] if said else "")
        body.append([f.name] + cells)
    out += _table(["Format"] + [g[0] for g in groups], body)
    out += ["", "The first 16 digits of the SHA-256 of the hashes of a table's row in `format_record.tsv`; a record of another device has the same "
            "ones.", ""]
    return "\n".join(out)


def commit_of(stated):
    """The commit the record names: --commit, or git's, marked where tracked files differ from it."""
    if stated:
        return stated
    def git(*args):
        r = subprocess.run(("git", "-C", str(REPO)) + args, capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else ""
    head = git("rev-parse", "HEAD").strip()
    changed = [x for x in git("status", "--porcelain", "--untracked-files=no").splitlines() if REPORT not in x]
    return head + (" with uncommitted changes" if head and changed else "")


def said_differences(old, new):
    found = differences(old, new)
    for line in found:
        print("FORMATREC " + line)
    print("format_record: %d rows compared, %d differences" % (len(new), len(found)))
    return 1 if found else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="The accuracy, model quality and memory of every numerical format.")
    ap.add_argument("--device", choices=("cpu", "gpu"), help="refuse a library of the other one (default: the library's own)")
    ap.add_argument("--package", choices=("checkout", "installed"), default="checkout")
    ap.add_argument("--out", help="the directory of the two files (default: %s)" % os.path.dirname(REPORT))
    ap.add_argument("--commit", help="the commit of the library, where the tree is no git checkout")
    ap.add_argument("--workers", type=int, help="processes (default: from the allocation's cores and memory)")
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--check", action="store_true", help="compare with the committed record; write nothing")
    what.add_argument("--compare", nargs=2, metavar="TSV", help="compare two records; run nothing")
    args = ap.parse_args(argv)
    if args.compare:
        (one, old), (two, new) = (read_tsv(path) for path in args.compare)
        print("format_record: %s against %s" % (one.get("column"), two.get("column")))
        return said_differences(old, new)
    committed = REPO / (REPORT + ".tsv")
    if args.check and not committed.is_file():
        print("FORMATREC NONE there is no %s.tsv" % REPORT)
        return 1
    commit = commit_of(args.commit)
    if not re.match("[0-9a-f]{7,40}", commit):
        print("FORMATREC COMMIT this tree is no git checkout: say the library's commit with --commit")
        return 1
    rows, report, failures = run(args.package, args.device, args.workers)
    for line in failures:
        print("FORMATREC FAILED %s" % line)
    if failures:
        print("format_record: %d failures, nothing written" % len(failures))
        return 1
    facts = collections.OrderedDict((
        ("column", COLUMNS[report["vendor"]]), ("commit", commit), ("numeric mode", "identical"),
        ("round trip", "%d x %d" % ROUND_TRIP_SHAPE), ("rows", "%d to train, %d held out" % (TRAIN_ROWS, TEST_ROWS)),
        ("network", " ".join("%s=%s" % item for item in NETWORK.items()))))
    text = tsv(rows, facts)
    if args.check:
        old_facts, old = read_tsv(committed)
        if old_facts.get("column") != facts["column"]:
            print("FORMATREC COLUMN the committed record is of %s, this run of %s: write this one with --out and use --compare" % (
                old_facts.get("column"), facts["column"]))
            return 1
        new = {r[:4]: (repr(r.value), r.digest) for r in rows}
        return said_differences(old, new)
    out = Path(args.out) if args.out else (REPO / REPORT).parent
    out.mkdir(parents=True, exist_ok=True)
    name = os.path.basename(REPORT)
    (out / (name + ".tsv")).write_text(text, encoding="utf-8")
    (out / (name + ".md")).write_text(markdown(rows, facts), encoding="utf-8")
    print("format_record: %d rows of the column %s, %s/%s.md and .tsv" % (len(rows), facts["column"], out, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
