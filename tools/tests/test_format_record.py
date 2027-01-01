# SPDX-License-Identifier: Apache-2.0
"""tools/ops/format_record.py without the library: a stand-in whose formats are written here a second way (every number a format
holds is listed, and the nearest is looked up), so that the tool's layouts and error bounds are held against something that is not
the tool; the inputs, the statistics, the two files, the comparison of two records; and the lists the tool keeps beside the product's.

    python3 -m pytest -q tools/tests/test_format_record.py
"""
import collections
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import format_record as R  # noqa: E402
import verdict_table as VT  # noqa: E402

FACTS = collections.OrderedDict((("column", "cpu"), ("commit", "0123456789ab")))


# ---- the stand-in

def listed(exponent_bits, fraction_bits, bias, count):
    """The first `count` numbers of a small floating format, the value of each code."""
    out = []
    for code in range(count):
        field, fraction = code >> fraction_bits, code & ((1 << fraction_bits) - 1)
        lead = 1 if field else 0
        out.append((lead + fraction / 2.0 ** fraction_bits) * 2.0 ** (max(field, 1) - bias))
    assert field < 1 << exponent_bits
    return np.array(out)


ELEMENTS = {"e4m3": (listed(4, 3, 7, 0x7F), 8, 0x80), "e5m2": (listed(5, 2, 15, 0x7C), 15, 0x80),
            "e2m1": (listed(2, 1, 1, 8), 2, 8), "f16": (listed(5, 10, 15, 0x7C00), 15, 0x8000)}


def nearest(values, v):
    """The code of the listed number nearest to each v >= 0; between two, the even code; past the last, the last."""
    high = np.clip(np.searchsorted(values, v), 1, len(values) - 1)
    low = high - 1
    up = (values[high] - v < v - values[low]) | ((values[high] - v == v - values[low]) & (high % 2 == 0))
    return np.where(up, high, low)


def exponent_of(largest):
    return math.floor(math.log2(largest)) if largest else -10 ** 6


def halves(codes):
    codes = np.pad(codes, ((0, 0), (0, codes.shape[1] % 2)))
    return (codes[:, 0::2] | codes[:, 1::2] << 4).astype(np.uint8)


def whole(packed, count):
    out = np.empty((packed.shape[0], 2 * packed.shape[1]), dtype=np.int64)
    out[:, 0::2], out[:, 1::2] = packed & 15, packed >> 4
    return out[:, :count]


class Linalg:
    """The functions the tool calls, on the host, in float64 and rounded once."""

    def __init__(self):
        self.calls = collections.Counter()

    # floating elements with a scale
    def _codes(self, x, element, least=-127):
        values, top, sign = ELEMENTS[element]
        s = max(exponent_of(float(np.abs(x).max())) - top, least)
        return nearest(values, np.abs(x.astype(np.float64)) / 2.0 ** s) | np.where(np.signbit(x), sign, 0), s + 127

    def _values(self, codes, s, element):
        values, _, sign = ELEMENTS[element]
        codes = codes.astype(np.int64)
        return (np.where(codes & sign, -1.0, 1.0) * values[codes & (sign - 1)] * 2.0 ** (int(s) - 127)).astype(np.float32)

    def to_fp8(self, x, element="e4m3", device=None):
        codes, s = self._codes(x, element)
        return codes.astype(np.uint8), s

    def from_fp8(self, codes, scale, element="e4m3", device=None):
        return self._values(codes, scale, element)

    def to_fp16(self, x, device=None):
        codes, s = self._codes(x, "f16", -125)
        return codes.astype(np.uint16).view(np.float16), s

    def from_fp16(self, codes, scale, device=None):
        return self._values(codes.view(np.uint16), scale, "f16")

    def to_fp4(self, x, device=None):
        codes, s = self._codes(x, "e2m1")
        return halves(codes), s

    def from_fp4(self, codes, scale, count=None, device=None):
        return self._values(whole(codes, count), scale, "e2m1")

    def _blocks(self, x, element):
        parts = [[self._codes(row[k:k + 32], element) for k in range(0, len(row), 32)] for row in x]
        return (np.array([np.concatenate([c for c, _ in row]) for row in parts]),
                np.array([[s for _, s in row] for row in parts], dtype=np.uint8))

    def _unblocked(self, codes, scales, element):
        return np.hstack([self._values(codes[:, 32 * k:32 * k + 32], 127, element) * 2.0 ** (scales[:, k:k + 1].astype(float) - 127)
                          for k in range(scales.shape[1])]).astype(np.float32)

    def to_mxfp8(self, x, element="e4m3", device=None):
        codes, scales = self._blocks(x, element)
        return codes.astype(np.uint8), scales

    def from_mxfp8(self, codes, scales, element="e4m3", device=None):
        return self._unblocked(codes, scales, element)

    def to_mxfp4(self, x, device=None):
        codes, scales = self._blocks(x, "e2m1")
        return halves(codes), scales

    def from_mxfp4(self, codes, scales, count=None, device=None):
        return self._unblocked(whole(codes, count), scales, "e2m1")

    # bfloat16
    def to_bf16(self, x, device=None):
        word = x.view(np.uint32).astype(np.int64)
        kept, rest = word >> 16, word & 0xFFFF
        return (kept + ((rest > 0x8000) | ((rest == 0x8000) & (kept & 1 == 1)))).astype(np.uint16)

    def from_bf16(self, bits, device=None):
        return (bits.astype(np.uint32) << 16).view(np.float32)

    # integers, an exponent a row
    def _integers(self, x, top, limit):
        x = np.where(np.abs(x) < 2.0 ** -126, 0, x).astype(np.float64)
        e = np.array([exponent_of(float(np.abs(row).max())) - top for row in x])
        return np.clip(np.rint(x / 2.0 ** e[:, None]), -limit, limit).astype(np.int64), e.astype(np.int32)

    @staticmethod
    def _numbers(q, e):
        y = q * 2.0 ** e[:, None].astype(float)
        return np.where(np.abs(y) < 2.0 ** -126, 0.0, y).astype(np.float32)

    def quantize_int8(self, x, device=None):
        q, e = self._integers(x, 6, 127)
        return q.astype(np.int8), e

    def dequantize_int8(self, codes, exponents, device=None):
        return self._numbers(codes, exponents)

    def quantize_int4(self, x, device=None):
        q, e = self._integers(x, 2, 7)
        return halves(q & 15), e

    def dequantize_int4(self, codes, exponents, count=None, device=None):
        q = whole(codes, count)
        return self._numbers(np.where(q > 7, q - 16, q), exponents)

    def quantize_int15(self, x, device=None):
        q, e = self._integers(x, 13, 16383)
        return (q >> 7).astype(np.int8), (q & 127).astype(np.int8), e

    def dequantize_int15(self, hi, lo, exponents, device=None):
        return self._numbers(hi.astype(np.int64) * 128 + lo, exponents)

    # the products
    def matmul_fp64(self, a, b, transpose_b, device):
        assert a.dtype == b.dtype == np.float64 and transpose_b
        return a @ b.T

    def matmul(self, a, b, transpose_b, device):
        assert a.dtype == b.dtype == np.float32 and transpose_b
        return (a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.float32)

    def _through(self, fmt, a, b):
        self.calls[fmt] += 1
        library = R.Library(collections.namedtuple("ml", "linalg")(self), "cpu", "cpu")
        return self.matmul(library.pack(R.BY_NAME[fmt], a)[1], library.pack(R.BY_NAME[fmt], b)[1], True, "cpu")

    def matmul_bf16(self, a, b, transpose_b, device):
        assert a.dtype == b.dtype == np.uint16 and transpose_b
        self.calls["BF16"] += 1
        return self.matmul(self.from_bf16(a), self.from_bf16(b), True, device)

    def matmul_fp8(self, a, b, scale_a, scale_b, element_a, element_b, transpose_b, device):
        assert a.dtype == b.dtype == np.uint8 and transpose_b
        self.calls["FP8 " + element_a.upper()] += 1
        return self.matmul(self.from_fp8(a, scale_a, element_a), self.from_fp8(b, scale_b, element_b), True, device)

    def matmul_fp16(self, a, b, transpose_b, device):
        return self._through("FP16", a, b)

    def matmul_fp4(self, a, b, transpose_b, device):
        return self._through("FP4 E2M1", a, b)

    def matmul_mxfp8(self, a, b, element_a, element_b, device):
        assert element_a == element_b
        return self._through("MXFP8 " + element_a.upper(), a, b)

    def matmul_mxfp4(self, a, b, device):
        return self._through("MXFP4 E2M1", a, b)

    def matmul_int15(self, a, b, device):
        return self._through("INT15", a, b)

    def matmul_int8(self, a, b, device):
        return self._through("INT8", a, b)

    def matmul_int4(self, a, b, device):
        return self._through("INT4", a, b)


class Network:
    """A perceptron that learns nothing: fixed weights, the shape of what a fit answers."""
    outputs, epochs, vendor = 1, R.EPOCHS, "cpu"

    def __init__(self, operand_format, device, **network):
        assert network == R.NETWORK and device == "cpu"
        self.format = operand_format

    def fit(self, X, y):
        dtype = np.float64 if self.format == "float64" else np.float32
        sizes = (X.shape[1], R.HIDDEN, self.outputs)
        self.coefs_ = [R.normal("weights %d" % k, (a, b)).astype(dtype) for k, (a, b) in enumerate(zip(sizes, sizes[1:]))]
        self.intercepts_ = [R.normal("intercepts %d" % b, (b,)).astype(dtype) for b in sizes[1:]]
        self.loss_curve_ = [1.0 / (k + 1) for k in range(self.epochs)]
        self.n_iter_ = self.epochs
        return self

    def predict(self, X):
        h = np.maximum(X.astype(np.float64) @ self.coefs_[0] + self.intercepts_[0], 0) @ self.coefs_[1] + self.intercepts_[1]
        return h[:, 0].astype(np.float32) if self.outputs == 1 else np.argmax(h, axis=1)

    def vendor_used(self):
        return self.vendor

    def numeric_mode_used(self):
        return "identical"


class Classes(Network):
    outputs = 4


@pytest.fixture
def library():
    ml = collections.namedtuple("ml", "linalg MLPRegressor MLPClassifier")(Linalg(), Network, Classes)
    return R.Library(ml, "cpu", "cpu")


@pytest.fixture(scope="module")
def record():
    """The rows of every unit over the stand-in."""
    ml = collections.namedtuple("ml", "linalg MLPRegressor MLPClassifier")(Linalg(), Network, Classes)
    found = [row for unit in R.units() for row in R.unit_rows(R.Library(ml, "cpu", "cpu"), unit)]
    return R.in_order(found + R.counted_rows())


# ---- the formats

def test_the_listed_numbers_are_the_formats():
    assert ELEMENTS["e2m1"][0].tolist() == [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    for name in ("FP16", "FP8 E4M3", "FP8 E5M2", "FP4 E2M1"):
        fmt = R.BY_NAME[name]
        values, top, _ = ELEMENTS["f16" if name == "FP16" else name.split()[-1].lower()]
        assert (values[-1], top) == (fmt.largest, fmt.top)
        assert values[1] == 2.0 ** (fmt.least - fmt.digits)


@pytest.mark.parametrize("name", list(R.BY_NAME))
@pytest.mark.parametrize("case", list(R.RANGES))
def test_nothing_comes_back_further_than_the_bound(library, name, case):
    fmt, x = R.BY_NAME[name], R.round_trip_input(case)
    _, y = library.pack(fmt, x)
    far = np.abs(y.astype(np.float64) - x)
    assert (far <= R.error_bound(fmt, x)).all()
    if fmt.digits is None:
        assert not far.any()


@pytest.mark.parametrize("name, tie, back", [("BF16", 4.046875, 4.0625), ("FP16", 4.005859375, 4.0078125), ("FP8 E4M3", 4.75, 5.0),
                                             ("FP8 E5M2", 5.5, 6.0), ("FP4 E2M1", 5.0, 4.0), ("INT15", 4.000732421875, 4.0009765625),
                                             ("INT8", 4.09375, 4.125), ("INT4", 5.5, 6.0)])
def test_the_bound_is_reached_and_no_wider(library, name, tie, back):
    """A number midway between two of the format, by hand: it is half a unit away, which is the bound."""
    fmt, x = R.BY_NAME[name], np.array([[4.0, tie]], dtype=np.float32)
    assert library.pack(fmt, x)[1][0, 1] == back
    assert R.error_bound(fmt, x)[0, 1] == pytest.approx(abs(back - tie), abs=0, rel=1e-15)


@pytest.mark.parametrize("name, x, bound", [("FP8 E4M3", 1.984375, 0.234375), ("FP4 E2M1", 7.75, 1.75), ("INT4", 7.75, 0.75)])
def test_past_the_largest_number_the_bound_is_the_distance_to_it(name, x, bound):
    # 1.984375 is 508 at the scale 2^-8, 60 past 448: 60 / 256; 7.75 is 1.75 past 6 and 0.75 past 7
    assert R.error_bound(R.BY_NAME[name], np.array([[x]], dtype=np.float32))[0, 0] == pytest.approx(bound, rel=1e-15)


def test_a_tiny_row_of_integers_has_the_bound_of_every_row():
    """A row at 2^-120 is held as one at 1 is: half a unit, 2^(-120 - 14) in int15, and not the whole number."""
    x = np.array([[2.0 ** -120, 1.5 * 2.0 ** -120]], dtype=np.float32)
    assert R.error_bound(R.BY_NAME["INT15"], x)[0, 0] == 2.0 ** -134 + 2.0 ** -126


def test_the_bytes_by_hand():
    want = {"FP64": 1040, "FP32": 520, "BF16": 260, "FP16": 261, "FP8 E4M3": 131, "FP8 E5M2": 131, "FP4 E2M1": 67, "MXFP8 E4M3": 136,
            "MXFP8 E5M2": 136, "MXFP4 E2M1": 72, "INT15": 268, "INT8": 138, "INT4": 74}  # (2 rows of 65: 33 bytes of halves, 3 blocks)
    assert {f.name: R.packed_bytes(f, 2, 65) for f in R.FORMATS} == want
    whole_blocks = {f.name: 8 * R.packed_bytes(f, 1, 64) / 64 for f in R.FORMATS}
    assert (whole_blocks["MXFP8 E4M3"], whole_blocks["MXFP4 E2M1"]) == (8.25, 4.25)


def test_a_wrong_size_or_a_far_number_fails_the_run(library):
    fmt = R.BY_NAME["MXFP8 E4M3"]
    right = library.linalg.to_mxfp8
    library.linalg.to_mxfp8 = lambda *a, **k: (lambda c, s: (c, np.hstack((s, s[:, :1]))))(*right(*a, **k))
    with pytest.raises(RuntimeError, match="its layout says"):
        library.pack(fmt, R.round_trip_input("near"))
    library.linalg.to_mxfp8 = right
    back = library.linalg.from_mxfp8
    library.linalg.from_mxfp8 = lambda *a, **k: back(*a, **k) * np.float32(1.25)
    with pytest.raises(RuntimeError, match="further than"):
        R.accuracy_rows(library, fmt)


def test_the_block_and_row_scales_hold_an_outlier_where_it_is(record):
    """One number 4096 times as large: with one scale an array it costs FP4 every other number, with a scale a block one block."""
    at = {r[:4]: r.value for r in record}
    whole_array = at[("round trip", "FP4 E2M1", "outlier", "rms")]
    assert whole_array > 0.99
    assert at[("round trip", "MXFP4 E2M1", "outlier", "rms")] < at[("round trip", "INT4", "outlier", "rms")] < whole_array


# ---- the inputs and the statistics

def test_the_stream_is_fixed_and_the_inputs_are_what_is_said():
    assert R.words("a", 3).tolist() == R.words("a", 5).tolist()[:3] and R.words("a", 3).tolist() != R.words("b", 3).tolist()
    z = R.normal("z", (4000,))
    assert abs(z.mean()) < 0.08 and abs(z.std() - 1) < 0.05
    low = {"near": 0.25, "top": 1.5, "spread": 2.0 ** -23, "tiny": 2.0 ** -140, "outlier": 0.25}
    for case in R.RANGES:
        x = R.round_trip_input(case)
        assert x.dtype == np.float32 and x.shape == R.ROUND_TRIP_SHAPE
        assert np.abs(x).min() >= low[case] and (x < 0).any() and (x > 0).any()
    assert np.count_nonzero(np.abs(R.round_trip_input("outlier")) > 2) == 1


def test_the_stream_is_splitmix_in_whole_numbers():
    """The same steps in Python's integers, reduced modulo 2^64 by hand."""
    state = int.from_bytes(R.hashlib.sha256(b"x").digest()[:8], "little")
    for word in R.words("x", 3).tolist():
        state = (state + 0x9E3779B97F4A7C15) % 2 ** 64
        mixed = ((state ^ state >> 30) * 0xBF58476D1CE4E5B9) % 2 ** 64
        mixed = ((mixed ^ mixed >> 27) * 0x94D049BB133111EB) % 2 ** 64
        assert word == mixed ^ mixed >> 31


def test_the_exact_product_is_exact():
    a = np.array([[1.0, 2.0 ** 60, -(2.0 ** 60)]], dtype=np.float32)
    assert R.exact_product(a, np.ones((1, 3), dtype=np.float32)).tolist() == [[1.0]]
    a, b = R.product_input("cancelling")
    assert np.allclose(R.exact_product(a, b), a.astype(float) @ b.astype(float).T, rtol=1e-9, atol=1e-12)


def test_scores_by_hand():
    assert R.score_of("classification", np.array([0, 1, 2, 3]), np.array([0, 1, 2, 0])) == 0.75
    assert R.score_of("regression", np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0])) == 0.5
    assert R.relative_errors(np.array([1.0, -2.0]), np.array([1.0, -3.0])) == (0.5, math.sqrt(0.125))


# ---- the units

def test_every_format_is_asked_through_its_own_product(library):
    for fmt in R.FORMATS:
        library.product(fmt, *R.product_input("plain"))
    assert set(library.linalg.calls) == set(R.BY_NAME) - {"FP64", "FP32"}


def test_a_fit_elsewhere_or_cut_short_is_refused(library, monkeypatch):
    X, y = R.task_data("regression")[0]
    monkeypatch.setattr(Network, "vendor", "cuda")
    with pytest.raises(RuntimeError, match="ran on cuda"):
        library.fit("regression", R.BY_NAME["INT8"], X, y)
    monkeypatch.setattr(Network, "vendor", "cpu")
    monkeypatch.setattr(Network, "epochs", 3)
    with pytest.raises(RuntimeError, match="ran 3 epochs of %d" % R.EPOCHS):
        library.fit("regression", R.BY_NAME["INT8"], X, y)


def test_the_weights_held_in_fp64_and_fp32_give_the_models_own_answer(library):
    for task in R.TASKS:
        (X, y), (held_out, _) = R.task_data(task)
        model = library.fit(task, R.BY_NAME["FP32"], X, y)
        for name in ("FP64", "FP32"):
            found = library.answer(task, R.BY_NAME[name], model.coefs_, model.intercepts_, held_out)
            assert np.allclose(found, model.predict(held_out), atol=1e-4)


def test_the_steps_bytes_by_hand():
    # FP4, 40 -> 64 -> 1, batches of 64: W 1280 + 32, A 1280 + 2048, G 2048 + 32 bytes, and six scale words
    step = R.step_bytes(R.BY_NAME["FP4 E2M1"], "regression")
    weights = 4 * (40 * 64 + 64 + 64 + 1)
    assert dict(step) == {"weights": weights, "optimizer": 4 * weights, "rounded": 1280 + 32 + 1280 + 2048 + 2048 + 32 + 24}
    # MXFP4's arrays the larger way round, codes and scale bytes in whole words
    fmt = R.BY_NAME["MXFP4 E2M1"]
    assert R.rounded_array_bytes(fmt, 64, 1) == max(64 + 64, 32 + 4) and R.rounded_array_bytes(fmt, 64, 40) == 64 * 20 + 128
    # A 64 x 40 by rows 1280 + 128, by columns 40 * 32 + 80; W 40 x 64 the same two; G 64 x 64; then 64 x 64, 64 x 1, 64 x 1
    assert R.step_bytes(fmt, "regression")["rounded"] == 2 * 1408 + 2 * (2048 + 128) + 2 * 128
    assert R.step_bytes(R.BY_NAME["FP32"], "regression")["rounded"] == 0
    assert R.step_bytes(R.BY_NAME["FP64"], "regression")["weights"] == 2 * weights


# ---- the files

def test_the_report_has_every_format_in_order_and_no_untrained_row(record):
    text = R.markdown(record, FACTS)
    tables = {part.split("\n", 1)[0]: part for part in text.split("\n## ")[1:]}
    assert len(tables) == 8
    for title, part in tables.items():
        names = re.findall(r"^\| ([^|]+?) \|", part, re.M)[2:]
        trained = title.startswith(("A model trained in the format", "Memory: a training step"))
        assert names == [R.TRAINED_AS.get(f.name, f.name) if trained else f.name for f in (R.TRAINED if trained else R.FORMATS)], title
    for word in ("second", "faster", "slower", "nan", "None"):
        assert word not in re.sub("the second half of each sum", "", text), word


def test_the_order_of_the_units_does_not_show(record):
    assert R.in_order(record[::-1])[0].table == "round trip"
    shuffled = sorted(record, key=lambda r: (r.format, r.table, r.case))
    assert {r[:4] for r in R.in_order(shuffled)} == {r[:4] for r in record} and len({r[:4] for r in record}) == len(record)


def test_a_record_reads_back_and_a_difference_is_named(record, tmp_path, capsys):
    one, two = tmp_path / "one.tsv", tmp_path / "two.tsv"
    one.write_text(R.tsv(record, FACTS))
    two.write_text(R.tsv(record, dict(FACTS, column="nvidia")))
    assert R.read_tsv(one)[0] == dict(FACTS)
    assert R.main(["--compare", str(one), str(two)]) == 0
    moved = [record[0]._replace(digest="0" * 64)] + record[1:-1] + [record[-1]._replace(value=record[-1].value + 1)]
    two.write_text(R.tsv(moved[:5] + moved[6:], FACTS))
    capsys.readouterr()
    assert R.main(["--compare", str(one), str(two)]) == 1
    said = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FORMATREC ")]
    assert [line.split()[1] for line in said] == ["HASH", "GONE", "VALUE"]


def test_a_run_writes_both_files_whole_checks_them_and_refuses_another_column(record, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(R, "REPO", tmp_path)
    monkeypatch.setattr(R, "run", lambda *a: (record, {"vendor": "cpu"}, []))
    say = ["--commit", "0123456789ab"]
    assert R.main(say + ["--check"]) == 1  # (no record yet)
    assert R.main(say) == 0 and R.main(say + ["--check"]) == 0
    for suffix in (".md", ".tsv"):
        assert (tmp_path / (R.REPORT + suffix)).is_file()
    monkeypatch.setattr(R, "run", lambda *a: (record, {"vendor": "cuda"}, []))
    capsys.readouterr()
    assert R.main(say + ["--check"]) == 1 and "FORMATREC COLUMN" in capsys.readouterr().out
    monkeypatch.setattr(R, "run", lambda *a: ([], {}, ["fit INT4 regression: RuntimeError: x"]))
    before = (tmp_path / (R.REPORT + ".tsv")).read_text()
    assert R.main(say) == 1 and (tmp_path / (R.REPORT + ".tsv")).read_text() == before


def test_the_evidence_tables_write_keeps_the_record(tmp_path):
    for name in ("format_record.md", "format_record.tsv", "left_over.tsv"):
        (tmp_path / name).write_text("x\n")
    VT.clear_cpu(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["format_record.md", "format_record.tsv"]


# ---- the lists the product has too

def test_the_trained_formats_are_the_products_table():
    rows = re.findall(r'return OperandFormat\("(\w+)", (\d+),', (ROOT / "src/core/operand_formats.mojo").read_text())
    assert {spelling for spelling, _ in rows} == {f.word for f in R.TRAINED} and len(rows) == len(R.TRAINED)


def test_the_block_is_the_products():
    assert "comptime MX_BLOCK = %d\n" % R.BLOCK in (ROOT / "src/gemm/mx_words.mojo").read_text()
