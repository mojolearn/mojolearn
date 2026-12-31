#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the linalg products and low-bit conversions (`linalg.matmul`,
`linalg.matmul_bf16`, `linalg.to_bf16`, `linalg.from_bf16`, `linalg.quantize_int8`, `linalg.dequantize_int8`,
`linalg.matmul_int8`, `linalg.quantize_int15`, `linalg.dequantize_int15`, `linalg.matmul_int15`; lane oracle-G3,
2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_linalg.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/linalg/ differ from what it would write (exit 1
when any does); with --write it rewrites them. numpy (float64 products, exact integer sums) and torch (the bfloat16
conversions) are called here, offline, ONCE per regeneration; nothing here is imported by a test or the product.

References. matmul and matmul_bf16: numpy's float64 product of the float32 operands (bf16 operands widened exactly);
the profile folds each cell's k products in its own fixed order in float32, so the tolerance is the float32 dot
product's forward error bound, atol = 2 k eps32 max_cell(sum |a| |b|). to_bf16 / from_bf16: torch's
`Tensor.to(torch.bfloat16)` / `.to(torch.float32)` (round to nearest even, exact widening); subnormals and NaNs by the
rule PyTorch states for them (c10/util/BFloat16.h round_to_nearest_even: subnormals rounded like any value, every NaN
0x7FC0), worked on the bits here, since the vector instruction torch may use for a tensor flushes subnormals on some
processors. No difference is left (contract L-2 flushed first and kept a NaN's sign until 2026-12-23). The int8 and int15
profiles have no library reference (torch.quantize_per_tensor uses one affine scale per tensor, these one power of
two per row); their reference is the contract's formulas (gemm/IDENTICAL_LOWBIT_CONTRACT.md L-3 .. L-7, W-1 .. W-7)
evaluated here in float64 and exact integers: exact, so the tolerance is zero.

The words are the native entries' params (gemm/host/linalg_native.mojo, the RUN the door's `lin_call` reaches on the
CPU): M, N, K, OP (0 NN, 1 NT, 2 TN, the door's map of transpose_a / transpose_b), A_BF16; COUNT; ROWS, COLS;
A_FLOAT / B_FLOAT (1: the operand is a float32 matrix the door quantizes first, `_lin_int8_operand`). Integer arrays
(bf16 bits, int8 codes and planes, int32 exponents) are carried as float32 words of their exact integer values.
"""
import math
import os
import pathlib
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "linalg"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_linalg.py --write"
NUMPY = f"numpy {np.__version__}"
EPS32 = float(np.finfo(np.float32).eps)
TINY = 2.0 ** -126
OPS = {"NN": 0, "NT": 1, "TN": 2}
CONTRACT = "gemm/IDENTICAL_LOWBIT_CONTRACT.md"


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def u32(v):
    return struct.unpack("<I", struct.pack("<f", float(np.float32(v))))[0]


def from_u32(u):
    return struct.unpack("<f", struct.pack("<I", u))[0]


def ftz(v):
    """The profile's flush: a float32 subnormal (or a float64 value below 2^-126) to a signed zero."""
    v = float(v)
    if v != 0.0 and abs(v) < TINY and math.isfinite(v):
        return math.copysign(0.0, v)
    return v


def operands(a, b, op):
    """op(a) (m, k) and op(b) (k, n) of the stored a and b."""
    A = a.T if op == "TN" else a
    B = b.T if op == "NT" else b
    return A, B


def gemm_ref(c, a, b, op, why_extra=""):
    A, B = operands(np.asarray(a, np.float64), np.asarray(b, np.float64), op)
    with np.errstate(all="ignore"):
        want = A @ B
        bound = np.abs(A) @ np.abs(B)
    k = A.shape[1]
    finite = bound[np.isfinite(bound)]
    atol = 2 * k * EPS32 * (float(finite.max()) if finite.size else 0.0) + 1e-37
    c.output(want, 1, 0.0, atol)
    c.why(f"float32 dot products of k = {k} terms in the profile's fixed order: the forward error bound "
          f"2 k eps32 max(|A| |B|). {why_extra}")


# ---------------------------------------------------------------- matmul


def gen_matmul():
    f = fx("linalg.matmul", f"{NUMPY} numpy.matmul (float64 on the float32 operands)", "mojolearn.linalg.matmul")
    r = rng("matmul")
    shapes = [(1, 1, 1), (3, 5, 7), (16, 9, 33), (5, 4, 300), (2, 3, 1000)]
    for (m, n, k) in shapes:
        for op in ("NN", "NT", "TN"):
            a = f32(r.standard_normal((k, m) if op == "TN" else (m, k)))
            b = f32(r.standard_normal((n, k) if op == "NT" else (k, n)))
            c = f.case(f"{op}_{m}x{n}x{k}").op("LIN_GEMM").items(m * n)
            c.word("M", m).word("N", n).word("K", k).word("OP", OPS[op])
            c.input(a, 1).input(b, 1)
            gemm_ref(c, a, b, op)
    a = f32(r.standard_normal((4, 6)) * 1e15)
    b = f32(r.standard_normal((6, 3)) * 1e-15)
    c = f.case("mixed_scales").op("LIN_GEMM").items(12).word("M", 4).word("N", 3).word("K", 6).word("OP", 0)
    c.input(a, 1).input(b, 1)
    gemm_ref(c, a, b, "NN", "Operands at 1e15 and 1e-15.")
    a = f32(r.standard_normal((3, 4)))
    a[1, 2] = np.nan
    b = f32(r.standard_normal((4, 2)))
    c = f.case("nan_row").op("LIN_GEMM").items(6).word("M", 3).word("N", 2).word("K", 4).word("OP", 0)
    c.input(a, 1).input(b, 1)
    gemm_ref(c, a, b, "NN", "A NaN in row 1 of a makes row 1 of the product NaN, the other rows finite.")
    c = f.case("refuse_op").op("LIN_GEMM").items(1).word("M", 1).word("N", 1).word("K", 1).word("OP", 3)
    c.input([1.0], 1).input([1.0], 1).outslot(1, 1).refuse("op must be 0 (OP_NN), 1 (OP_NT) or 2")
    c = f.case("refuse_zero_k").op("LIN_GEMM").items(1).word("M", 1).word("N", 1).word("K", 0).word("OP", 0)
    c.input([1.0], 1).input([1.0], 1).outslot(1, 1).refuse("must all be positive")
    return f


# ---------------------------------------------------------------- bfloat16


def bf16_bits_torch(x):
    import torch
    t = torch.tensor(np.asarray(x, dtype=np.float32)).to(torch.bfloat16)
    return t.view(torch.int16).numpy().astype(np.int64) & 0xFFFF


def bf16_widen(bits):
    return np.array([from_u32(int(b) << 16) for b in np.ravel(bits)], dtype=np.float64)


def bf16_contract(u):
    """Contract L-2 on one float32 word, c10::BFloat16's round_to_nearest_even: every NaN is 0x7FC0, every other word
    (subnormals too) rounds to nearest even on its low 16 bits."""
    if (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF) != 0:
        return 0x7FC0
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def gen_to_bf16():
    import torch
    f = fx("linalg.to_bf16", f"torch {torch.__version__} Tensor.to(torch.bfloat16) (round to nearest even)",
           "mojolearn.linalg.to_bf16")
    r = rng("to_bf16")
    x = f32(r.standard_normal(64) * np.exp(r.uniform(-20, 20, 64)))
    words = [u32(v) for v in x]
    ties = [0x3F808000, 0x3F818000, 0xBF808000, 0x3F80C000, 0x3F807FFF, 0x7F7FFFFF, 0x7F7F8000, 0x00800000,
            0x80800000, 0x7F800000, 0xFF800000, 0x00000000, 0x80000000]
    for name, ws in (("random", words), ("ties_and_edges", ties)):
        c = f.case(name).op("LIN_TO_BF16").items(len(ws)).word("COUNT", len(ws))
        c.input([from_u32(w) for w in ws], 1)
        want = bf16_bits_torch([from_u32(w) for w in ws])
        assert all(int(want[i]) == bf16_contract(w) for i, w in enumerate(ws)), name
        c.output(want, 1, 0.0, 0.0)
        c.why("an exact bit construction: torch's round to nearest even, ties to even, overflow to the infinity.")
    # subnormals and NaNs by c10's stated rule (module note); by hand: 0, 0x0040, 0x8080 (a carry into the least normal),
    # 0x8040, 0 (a tie to even)
    subs = [0x00000001, 0x00400000, 0x807FFFFF, 0x80400000, 0x00008000]
    c = f.case("subnormals_kept").op("LIN_TO_BF16").items(len(subs)).word("COUNT", len(subs))
    c.input([from_u32(w) for w in subs], 1)
    want = [bf16_contract(w) for w in subs]
    assert want == [0x0000, 0x0040, 0x8080, 0x8040, 0x0000]
    c.output(want, 1, 0.0, 0.0)
    c.why("an exact bit construction: a float32 subnormal rounds to its nearest bf16, kept where bf16 holds it "
          "(0x00400000 -> 0x0040, 0x80400000 -> 0x8040), as c10::BFloat16's round_to_nearest_even.")
    nans = [0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF812345, 0x7FFFFFFF]
    c = f.case("nan_payloads").op("LIN_TO_BF16").items(len(nans)).word("COUNT", len(nans))
    c.input([from_u32(w) for w in nans], 1)
    c.output([bf16_contract(w) for w in nans], 1, 0.0, 0.0)
    c.why("every NaN is the one quiet word 0x7FC0, c10::BFloat16's, so none narrows to an infinity.")
    return f


def gen_from_bf16():
    import torch
    f = fx("linalg.from_bf16", f"torch {torch.__version__} Tensor.to(torch.float32) of a bfloat16 tensor",
           "mojolearn.linalg.from_bf16")
    r = rng("from_bf16")
    bits = list(r.integers(0, 65536, 64)) + [0x0000, 0x8000, 0x7F80, 0xFF80, 0x0001, 0x807F, 0x7FC0, 0x3F80]
    c = f.case("bits").op("LIN_FROM_BF16").items(len(bits)).word("COUNT", len(bits))
    c.input(np.asarray(bits, dtype=np.float64), 1)
    t = torch.tensor(np.asarray(bits, dtype=np.int64).astype(np.int16)).view(torch.bfloat16).to(torch.float32)
    want = t.numpy().astype(np.float64)
    c.output(want, 1, 0.0, 0.0)
    c.why("the exact widening (bits shifted up 16): every value, subnormals, infinities and NaNs as torch gives them.")
    return f


def gen_matmul_bf16():
    import torch
    f = fx("linalg.matmul_bf16", f"{NUMPY} numpy.matmul (float64) of the exactly widened bf16 operands",
           "mojolearn.linalg.matmul_bf16")
    r = rng("matmul_bf16")
    for (m, n, k) in ((1, 1, 1), (4, 6, 9), (8, 5, 130)):
        for op in ("NN", "NT", "TN"):
            for a_bf in (0, 1):
                a = f32(r.standard_normal((k, m) if op == "TN" else (m, k)))
                b = f32(r.standard_normal((n, k) if op == "NT" else (k, n)))
                bb = bf16_bits_torch(b.ravel()).reshape(b.shape)
                c = f.case(f"{op}_{m}x{n}x{k}_a{'bits' if a_bf else 'f32'}").op("LIN_GEMM_BF16").items(m * n)
                c.word("M", m).word("N", n).word("K", k).word("OP", OPS[op]).word("A_BF16", a_bf)
                if a_bf:
                    ab = bf16_bits_torch(a.ravel()).reshape(a.shape)
                    c.input(ab.astype(np.float64), 1)
                    aw = bf16_widen(ab).reshape(a.shape)
                else:
                    c.input(a, 1)
                    aw = a
                c.input(bb.astype(np.float64), 1)
                gemm_ref(c, aw, bf16_widen(bb).reshape(b.shape), op, "The bf16 operands widen exactly.")
    return f


# ---------------------------------------------------------------- int8 (contract L-3 .. L-7)


def f32_exponent(v):
    u = u32(v) & 0x7FFFFFFF
    return (u >> 23) - 127


#: contract L-3, W-1: the exponent of a row that holds a NaN, whose codes are 0
ROW_NAN = 2147483647


def row_exp(row, target):
    if any(v != v for v in row):
        return ROW_NAN
    a = max((abs(ftz(v)) for v in row), default=0.0)
    if a == 0.0:
        return 0
    return f32_exponent(a) - target


def rne(v):
    return float(np.round(v))  # numpy rounds half to even


def q8(x, e):
    """Contract L-4: clamp(rne(ftz(x) * 2^-e), -127, 127), the product exact (the fixed form for e < -127)."""
    if e == ROW_NAN:
        return 0
    s = ftz(ftz(x) * 2.0 ** (-e))
    return int(max(-127.0, min(127.0, rne(s))))


def quantize8(x):
    x = np.asarray(x, dtype=np.float64)
    e = np.array([row_exp(row, 6) for row in x], dtype=np.int64)
    q = np.array([[q8(v, e[i]) for v in row] for i, row in enumerate(x)], dtype=np.int64)
    return q, e


def f32_of_int(v):
    """An exact integer below 2^53 rounded once to float32 (round to nearest even)."""
    return float(np.float32(float(int(v))))


def scale_out(f, e_sum):
    """Contract L-6 (with the out-of-range form of lane oracle-G3): ftz(f 2^e_sum) as float32."""
    if f == 0.0:
        return 0.0
    v = f * 2.0 ** e_sum
    if abs(v) >= 2.0 ** 128:
        return math.copysign(math.inf, f)
    return ftz(float(np.float32(v)))


def tiny_rows(r, rows, cols, scale):
    x = r.standard_normal((rows, cols)) * scale
    x[0, 0] = 0.0
    return f32(x)


def gen_quantize_int8():
    f = fx("linalg.quantize_int8", f"the contract's formulas ({CONTRACT} L-3, L-4) in float64",
           "mojolearn.linalg.quantize_int8")
    r = rng("quantize_int8")
    cases = [("random", f32(r.standard_normal((6, 9)) * np.exp(r.uniform(-8, 8, (6, 1))))),
             ("one_value", f32([[3.25]])),
             ("ties", f32([[64.0, 0.5, 1.5, 2.5, -2.5, 127.5, -0.5]])),
             ("zero_row_and_nan", f32([[0.0, 0.0, 0.0], [1.0, np.nan, -2.0], [np.inf, 1.0, -1.0]])),
             ("subnormal_values", f32([[1.0, 1e-39, -1e-40], [1e-39, 2e-39, 0.0]])),
             ("tiny_rows", tiny_rows(r, 3, 5, 2.0 ** -123)),
             ("huge_rows", f32(r.standard_normal((2, 4)) * 2.0 ** 120))]
    for name, x in cases:
        q, e = quantize8(x)
        c = f.case(name).op("LIN_QUANTIZE_INT8").items(x.size).word("ROWS", x.shape[0]).word("COLS", x.shape[1])
        c.input(x, 1)
        c.output(q, 1, 0.0, 0.0).output(e, 1, 0.0, 0.0)
        why = "exact integer codes and exponents."
        if name == "tiny_rows":
            why += (" Rows of absmax near 2^-123: e = -129, 2^-e is not a float32; the codes are the exact"
                    " rne(x 2^-e) (before lane oracle-G3 they clamped to +-127 and a zero was 0 * inf).")
        c.why(why)
    return f


def gen_dequantize_int8():
    f = fx("linalg.dequantize_int8", f"the contract's formulas ({CONTRACT} L-6) in float64",
           "mojolearn.linalg.dequantize_int8")
    r = rng("dequantize_int8")
    for name, x in (("random", f32(r.standard_normal((5, 7)))), ("tiny_rows", tiny_rows(r, 3, 5, 2.0 ** -123)),
                    ("huge_rows", f32(r.standard_normal((2, 4)) * 2.0 ** 120))):
        q, e = quantize8(x)
        want = np.array([[scale_out(float(q[i, j]), int(e[i])) for j in range(q.shape[1])]
                         for i in range(q.shape[0])])
        c = f.case(name).op("LIN_DEQUANTIZE_INT8").items(q.size).word("ROWS", q.shape[0]).word("COLS", q.shape[1])
        c.input(q.astype(np.float64), 1).input(e.astype(np.float64), 1)
        c.output(want, 1, 0.0, 0.0)
        c.why("code 2^e, exact" + (" (e below -126: the exact normal value, before lane oracle-G3 a zero)."
                                   if name == "tiny_rows" else "."))
    return f


def int8_product(qa, ea, qb, eb):
    m, n = qa.shape[0], qb.shape[0]
    out = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            acc = int(np.dot(qa[i].astype(object), qb[j].astype(object)))
            out[i, j] = scale_out(f32_of_int(acc), int(ea[i]) + int(eb[j]))
    return out


def gen_matmul_int8():
    f = fx("linalg.matmul_int8", f"the contract's formulas ({CONTRACT} L-3 .. L-7), exact integer sums",
           "mojolearn.linalg.matmul_int8")
    r = rng("matmul_int8")
    cases = [("floats", f32(r.standard_normal((4, 9))), f32(r.standard_normal((3, 9))), 1, 1),
             ("codes", f32(r.standard_normal((5, 40))), f32(r.standard_normal((2, 40))), 0, 0),
             ("mixed", f32(r.standard_normal((3, 16))), f32(r.standard_normal((4, 16))), 1, 0),
             ("long_k", f32(r.standard_normal((2, 3000))), f32(r.standard_normal((3, 3000))), 1, 1),
             ("tiny_times_tiny", f32(r.standard_normal((2, 8)) * 2.0 ** -60),
              f32(r.standard_normal((3, 8)) * 2.0 ** -60), 1, 1),
             ("huge_zero_dot", f32([[2.0 ** 100, 0.0], [0.0, 2.0 ** 100]]), f32([[0.0, 2.0 ** 100]]), 1, 1)]
    for name, a, b, af, bf in cases:
        qa, ea = quantize8(a)
        qb, eb = quantize8(b)
        m, k, n = a.shape[0], a.shape[1], b.shape[0]
        c = f.case(name).op("LIN_GEMM_INT8").items(m * n).word("M", m).word("N", n).word("K", k)
        c.word("A_FLOAT", af).word("B_FLOAT", bf)
        c.input(a if af else qa.astype(np.float64), 1).input([0.0] if af else ea.astype(np.float64), 1)
        c.input(b if bf else qb.astype(np.float64), 1).input([0.0] if bf else eb.astype(np.float64), 1)
        c.output(int8_product(qa, ea, qb, eb), 1, 0.0, 0.0)
        why = "the exact Int32 sum of code products rounded once to float32, times 2^(ea + eb): exact."
        if name == "tiny_times_tiny":
            why += " ea + eb near -132: the normal product (before lane oracle-G3 every cell was +0.0)."
        if name == "huge_zero_dot":
            why += " ea + eb above 127 with a zero sum: zero (before lane oracle-G3, 0 * inf = NaN)."
        c.why(why)
    c = f.case("refuse_k").op("LIN_GEMM_INT8").items(1).word("M", 1).word("N", 1).word("K", 131073)
    c.word("A_FLOAT", 0).word("B_FLOAT", 0).input([0.0], 1).input([0.0], 1).input([0.0], 1).input([0.0], 1)
    c.outslot(1, 1).refuse("k must be at most 131072")
    return f


# ---------------------------------------------------------------- int15 (contract W-1 .. W-7)


def q15(x, e):
    """W-2: clamp(rne(ftz(ftz(x) * 2^-e)), -16383, 16383); 2^-e is the float32 power (the infinity above 2^127),
    NaN (0 * inf) codes to 0."""
    if e == ROW_NAN:
        return 0
    p = 2.0 ** (-e)
    p = math.inf if p >= 2.0 ** 128 else p
    with np.errstate(all="ignore"):
        s = ftz(np.float64(ftz(x)) * p)
    if s != s:
        return 0
    if math.isinf(s):
        return 16383 if s > 0 else -16383
    return int(max(-16383.0, min(16383.0, rne(s))))


def quantize15(x):
    x = np.asarray(x, dtype=np.float64)
    e = np.array([row_exp(row, 13) for row in x], dtype=np.int64)
    c = np.array([[q15(v, e[i]) for v in row] for i, row in enumerate(x)], dtype=np.int64)
    return c >> 7, c & 127, e, c


def scale15(f, e_sum):
    """W-7: ftz(f 2^e_sum) with pow2_f32's range (above 127 the infinity, below -126 +0.0)."""
    if e_sum > 127:
        return math.copysign(math.inf, f) if f != 0 else math.nan
    if e_sum < -126:
        return 0.0 * f
    v = f * 2.0 ** e_sum
    if abs(v) >= 2.0 ** 128:
        return math.copysign(math.inf, f)
    return ftz(float(np.float32(v)))


def gen_quantize_int15():
    f = fx("linalg.quantize_int15", f"the contract's formulas ({CONTRACT} W-1 .. W-3) in float64",
           "mojolearn.linalg.quantize_int15")
    r = rng("quantize_int15")
    for name, x in (("random", f32(r.standard_normal((5, 8)) * np.exp(r.uniform(-8, 8, (5, 1))))),
                    ("ties", f32([[8192.0, 0.5, 1.5, -2.5, 16383.5, -0.5]])),
                    ("zero_row_and_nan", f32([[0.0, 0.0], [1.0, np.nan], [np.inf, -1.0]])),
                    ("negative_pieces", f32([[-16383.0, -16257.0, -128.0, -1.0, 127.0, 16383.0]])),
                    ("tiny_row_contract", f32([[2.0 ** -120, 0.0, -2.0 ** -121]]))):
        hi, lo, e, _ = quantize15(x)
        c = f.case(name).op("LIN_QUANTIZE_INT15").items(x.size).word("ROWS", x.shape[0]).word("COLS", x.shape[1])
        c.input(x, 1)
        c.output(hi, 1, 0.0, 0.0).output(lo, 1, 0.0, 0.0).output(e, 1, 0.0, 0.0)
        why = "exact pieces hi = code >> 7, lo = code & 127 and exponents."
        if name == "tiny_row_contract":
            why += (" DOCUMENTED (contract W-2): a row whose scale 2^-e is the float32 infinity codes its nonzero"
                    " values to +-16383 and its zeros to 0, as the simulation the profile was cross-checked with.")
        c.why(why)
    return f


def gen_dequantize_int15():
    f = fx("linalg.dequantize_int15", f"the contract's formulas ({CONTRACT} W-3, W-7) in float64",
           "mojolearn.linalg.dequantize_int15")
    r = rng("dequantize_int15")
    x = f32(r.standard_normal((4, 6)) * np.exp(r.uniform(-8, 8, (4, 1))))
    hi, lo, e, code = quantize15(x)
    want = np.array([[scale15(f32_of_int(code[i, j]), int(e[i])) for j in range(code.shape[1])]
                     for i in range(code.shape[0])])
    c = f.case("random").op("LIN_DEQUANTIZE_INT15").items(x.size).word("ROWS", 4).word("COLS", 6)
    c.input(hi.astype(np.float64), 1).input(lo.astype(np.float64), 1).input(e.astype(np.float64), 1)
    c.output(want, 1, 0.0, 0.0).why("(hi 128 + lo) 2^e, exact.")
    return f


def gen_matmul_int15():
    f = fx("linalg.matmul_int15", f"the contract's formulas ({CONTRACT} W-1 .. W-7), exact integer sums",
           "mojolearn.linalg.matmul_int15")
    r = rng("matmul_int15")
    for name, a, b, af, bf in (("floats", f32(r.standard_normal((3, 11))), f32(r.standard_normal((4, 11))), 1, 1),
                               ("planes", f32(r.standard_normal((2, 50))), f32(r.standard_normal((3, 50))), 0, 0),
                               ("long_k", f32(r.standard_normal((2, 2000))), f32(r.standard_normal((2, 2000))), 1, 0)):
        ah, al, ea, ca = quantize15(a)
        bh, bl, eb, cb = quantize15(b)
        m, k, n = a.shape[0], a.shape[1], b.shape[0]
        want = np.zeros((m, n))
        for i in range(m):
            for j in range(n):
                acc = int(np.dot(ca[i].astype(object), cb[j].astype(object)))
                want[i, j] = scale15(f32_of_int(acc), int(ea[i]) + int(eb[j]))
        c = f.case(name).op("LIN_GEMM_INT15").items(m * n).word("M", m).word("N", n).word("K", k)
        c.word("A_FLOAT", af).word("B_FLOAT", bf)
        if af:
            c.input(a, 1).input([0.0], 1).input([0.0], 1)
        else:
            c.input(ah.astype(np.float64), 1).input(al.astype(np.float64), 1).input(ea.astype(np.float64), 1)
        if bf:
            c.input(b, 1).input([0.0], 1).input([0.0], 1)
        else:
            c.input(bh.astype(np.float64), 1).input(bl.astype(np.float64), 1).input(eb.astype(np.float64), 1)
        c.output(want, 1, 0.0, 0.0)
        c.why("the exact integer sum of code products rounded once to float32, times 2^(ea + eb): exact.")
    c = f.case("refuse_k").op("LIN_GEMM_INT15").items(1).word("M", 1).word("N", 1).word("K", 65537)
    c.word("A_FLOAT", 0).word("B_FLOAT", 0)
    for _ in range(6):
        c.input([0.0], 1)
    c.outslot(1, 1).refuse("65536")
    return f


BUILDERS = [gen_matmul, gen_to_bf16, gen_from_bf16, gen_matmul_bf16, gen_quantize_int8, gen_dequantize_int8,
            gen_matmul_int8, gen_quantize_int15, gen_dequantize_int15, gen_matmul_int15]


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
