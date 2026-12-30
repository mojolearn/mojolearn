# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CAPTURED PROGRAM'S PRODUCT ON bfloat16 OPERANDS (lane w1195, 2026-12-30): what a node the precision pass marked runs.

The pass (autograd/program_optimize_fast.mojo `fast_half_products`, -D MOJOLEARN_GRAPH_FAST_PRECISION=1, an experiment
DEFAULT OFF until its A/B) says which products MAY read their operands in half precision; this file runs one, where
running it so is cheaper, and answers nothing everywhere else: the session then runs the recorded operation as recorded.
Compiled into a `fast` build alone, and only with the define (autograd/ops_api.mojo `_op_run_tensors`).

WHAT RUNS. The two operands are rounded to bfloat16 (to nearest even; float32's exponent range, so nothing overflows
that did not already round to infinity at the top of it), one launch each, and multiplied on the matrix unit's
half-precision instruction with float32 accumulation and a float32 answer (autograd/amp_half_fast.mojo
`_amp_half_product_t`, the product autocast's Linear runs). The bias and the activation of a linear node follow in
float32, on the launch the float32 matrix-unit route follows its product with (OP_GEMM_EPI_TAIL). The answer is not
rounded: only the operands are.

WHAT IT DOES TO THE ANSWER. A `fast` build on NVIDIA already rounds a product's operands to TF32 (11 significant bits);
here they keep 8, rounded to nearest: an operand moves by at most 2^-8 of itself (half a unit of its last kept bit: 257
becomes 256, 1 / 257 of it). For one cell c = sum_k a_k b_k, with s = sum_k |a_k b_k|:
    |c_half - c_exact| <= (2 x 2^-8 + 2^-16) s + the float32 accumulation's K 2^-24 s
(7.8e-3 s, four times the bound of TF32's truncation, (2 x 2^-10 + 2^-20) s = 2.0e-3 s: gemm/fast_matrix_units.mojo).
The pass marks only products whose answer goes to a map that does not enlarge an error, or into another product; whether
a model's metric holds under it is what the A/B's quality column decides, never this bound.

WHERE. NVIDIA (AMP_HALF_BF16: the bfloat16 product does not build on the AMD column; Apple and the host have no such
unit here): elsewhere this file answers nothing and compiles no kernel. Never for an operand a gradient flows through.

THE SIZE RULE (`half_product_takes`), from the cost of the two extra launches. An earlier experiment rounded both
operands of EVERY large product and lost to TF32 (MOJOLEARN_GEMM_FAST_BF16_UNITS, docs/TOMBSTONES.md): a small product
does not repay them. What the half instruction saves is half of the product's TF32 time; what it costs is reading four
bytes and writing two for each of the m k + k n operand words, and two launches.
  - The words: with f multiply-adds a second in TF32 and w bytes a second of device memory, the saving m n k / (2 f)
    is above 6 k (m + n) / w when m n / (m + n) > 12 f / w. From the published peaks (L40S: f = 91.5e12, w = 864e9)
    that is 1271; HALF_MIN_EDGE = 1536 leaves a fifth to spare. A100 (78e12, 2.0e12) and H100 (247e12, 3.35e12) are
    below it (468, 885), so the rule is safe on them and leaves some gain.
  - The launches: about five microseconds each, so m n k / (2 f) must be above 1e-5 s: 1.8e9 multiply-adds;
    HALF_MIN_WORK = 2^31.
The two are estimates from peaks: the A/B times both sides of them.

COST. A marked product that is not taken pays the tests below once a node of a run, no launch and no storage. One that is
taken holds (m k + n k) / 2 words of scratch until the executor's next sync. No image of a weight is kept between runs:
keeping one needs a word that says when a weight was written, which the session does not have. State: none."""
from sequence.exec_trait import Exec
from sequence.exec_device import DeviceExec
from sequence.ops import FP, Args, OP_ACT, OP_GEMM_EPI_TAIL
from sequence.mlp import ACT_IDENTITY, ACT_LOGISTIC, ACT_TANH, ACT_RELU, EPI_BIAS_ACT
from autograd.tape import Tape, Tensor
from autograd.amp_ops import AMP_BFLOAT16
from autograd.amp_half_words import AMP_HALF_BF16, amp_halves_words
from autograd.op_declared import OPC_LINEAR
from autograd.program_optimize_fast import GRAPH_FAST_PRECISION, HALF_WORD, half_marked
from gemm.fast_matrix_units import GEMM_FAST_MATRIX_UNITS

#: This build runs marked products in half precision (read with `E.IS_DEVICE`).
comptime HALF_PRODUCTS = GRAPH_FAST_PRECISION and GEMM_FAST_MATRIX_UNITS and AMP_HALF_BF16

#: the size rule (module note)
comptime HALF_MIN_EDGE = 1536
comptime HALF_MIN_WORK = 2147483648


@always_inline
def half_product_takes(m: Int, n: Int, k: Int) -> Bool:
    """Whether an m x n product over k terms repays rounding its operands (THE SIZE RULE)."""
    return m > 0 and n > 0 and k > 0 and m * n >= HALF_MIN_EDGE * (m + n) and m * n * k >= HALF_MIN_WORK


def _half_launches(mut ex: DeviceExec, dst: FP, a: FP, b: FP, m: Int, n: Int, k: Int, b_transposed: Bool) raises:
    """dst (m x n, float32) = bf16(a) (m x k) . bf16(b) (k x n, or n x k when `b_transposed`): two rounding launches and
    the product, all queued. The scratch goes back at once; the executor keeps it until what was queued has run."""
    comptime if HALF_PRODUCTS:
        from autograd.amp_half_fast import _amp_half_product_t, _amp_narrow
        var a16 = ex.alloc_unfilled(amp_halves_words(m * k))
        var b16 = ex.alloc_unfilled(amp_halves_words(n * k))
        _amp_narrow(ex, a16, a, m * k, AMP_BFLOAT16)
        ex.execution_profile.kernel()
        _amp_narrow(ex, b16, b, n * k, AMP_BFLOAT16)
        ex.execution_profile.kernel()
        _amp_half_product_t[DType.bfloat16](ex, dst, a16, b16, m, n, k, b_transposed)
        ex.execution_profile.kernel()
        ex.free(a16)
        ex.free(b16)


def half_product[E: Exec](
    mut tape: Tape, mut ex: E, x: List[Tensor], code: Int, ints: List[Int],
) raises -> Optional[Tensor]:
    """The answer of a marked matmul or linear node (x: input, weight, a linear's bias) as a tensor without a gradient;
    None where this run does not take it (the module note): then nothing was launched or recorded, and the caller runs
    the recorded operation, whose refusals are the ones a wrong shape gets."""
    comptime if E.IS_DEVICE and HALF_PRODUCTS:
        var operands = len(x)
        if operands < 2 or operands > 3 or not half_marked(code, ints):
            return None
        if tape.is_recording():
            for j in range(operands):  # small-loop(a product's operands: at most three)
                if tape.requires_grad(x[j]):
                    return None
        var lead = tape.shape_of(x[0])
        var weight = tape.shape_of(x[1])
        if lead.ndim < 2 or weight.ndim != 2:
            return None
        var linear = code == OPC_LINEAR
        # a linear's weight may stand as (outputs, inputs): its second word
        var out_in = linear and ints[1] == 1
        var m = tape.rows(x[0])
        var k = tape.cols(x[0])
        var n = weight.d[0] if out_in else weight.d[1]
        if (weight.d[1] if out_in else weight.d[0]) != k or not half_product_takes(m, n, k):
            return None
        if operands == 3 and (not linear or tape.rows(x[2]) != 1 or tape.cols(x[2]) != n):
            return None
        var act = ACT_IDENTITY
        if linear:
            # the recorded activation words (autograd/ops_api.mojo `_activation`): 1 relu, 2 sigmoid, 3 tanh
            if ints[0] == 1:
                act = ACT_RELU
            elif ints[0] == 2:
                act = ACT_LOGISTIC
            elif ints[0] == 3:
                act = ACT_TANH
            elif ints[0] != 0:
                return None
        var a = tape.value_of(ex, x[0])
        var b = tape.value_of(ex, x[1])
        var bias = tape.value_of(ex, x[2]) if operands == 3 else b
        var output = tape.reserve(ex, m * n)
        _half_launches(rebind[DeviceExec](ex), output, a, b, m, n, k, out_in)
        if operands == 3:
            var tail = Args()
            tail.p2 = output
            tail.p3 = bias
            tail.i0 = m
            tail.i1 = n
            tail.i2 = k
            tail.i8 = n
            tail.i9 = EPI_BIAS_ACT
            tail.i10 = act
            ex.launch[OP_GEMM_EPI_TAIL](tail, m * n)
        elif act != ACT_IDENTITY:
            var follow = Args()
            follow.p0 = output
            follow.i0 = act
            ex.launch[OP_ACT](follow, m * n)
        return Optional[Tensor](tape.variable_nd(ex, output, lead.with_last(n), False))
    else:
        return None
