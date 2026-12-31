# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""REDUCED OPERAND FORMATS IN THE MULTI-LAYER PERCEPTRON'S LAYER PRODUCTS (lane w951, 2026-12-26, FP8; lane w970,
2026-12-27, every format; docs/plans/OPEN_WORK_0.9.2.md section E1c, phase 2): the form `MLPStepOperands[FORMAT]` of
sequence/mlp_fit.mojo `MLPStep`, which MLPRegressor and MLPClassifier take with `operand_format` other than 'float32'.
ONE step body: the format is a compile-time parameter, and what differs between formats is the kind of the packed codes
(their load in the product, their rounding in the pack) and the accumulation of the product, both chosen at compile time
below (`operand_format_forward`, `operand_format_gradient`). The family, its loop, its loss, its optimizer and its
stopping rules are sequence/mlp_fit.mojo's, unchanged; this file is the three products of a layer and nothing else. The
definition of every operand kind, its decode and the products' accumulations are gemm/operand_cells.mojo's; nothing of them
is restated here.

THE FORMATS (the member's operand word, core/schema/mlp.json `operand_format`; gemm/operand_cells.mojo has each kind's rule).
The list itself is core/operand_formats.mojo's rows (lane w972: ONE table, read here at compile time; this file names no
format and a new one adds no line to it); what its reduced rows say today, for the reader:

  word  operand_format  activations and weights   gradients   scale of a tensor            accumulation of a product
   1    'fp8'           E4M3, 8 bits              E5M2        one power of two             float32, linalg.matmul's order
   2    'bfloat16'      bfloat16, 16 bits         the same    none (float32's range)       the same
   3    'float16'       IEEE binary16, 16 bits    the same    one power of two             the same
   4    'fp4'           E2M1, 4 bits              the same    one power of two             the same
   5    'int8'          int8, -127 .. 127         the same    one power of two (exponent)  exact Int32, float32 at the rescale
   6    'int15'         int16, -16383 .. 16383    the same    one power of two (exponent)  exact Int64, float32 at the rescale
   8    'int4'          4 bits, -7 .. 7           the same    one power of two (exponent)  exact Int32, float32 at the rescale
   9    'mxfp8'         E4M3, 8 bits              E5M2        one every 32 of a row        float32, linalg.matmul's order
  10    'mxfp4'         E2M1, 4 bits              the same    one every 32 of a row        the same

Float32 in every format: the master weights, the intercepts, the optimizer's state and step, the loss, the activations,
the softmax and the products' answers. No vendor's reduced-precision matrix hardware and no hardware conversion is used
by any format: every code is our rounding in integer steps, every decode is exact, and the accumulation is one stated
order (or an exact integer sum, which has none).

THE SCALING RULE, stated once, ONE rule for every scaled format ('mxfp8' and 'mxfp4' apply it to each 32 elements of a row
in place of the tensor: ONE SCALE A BLOCK below).
  * WHAT IS PACKED. Three kinds of tensor, each whole, each with ONE power-of-two scale:
      a layer's input activations A (batch rows x inputs; the batch itself for the first layer)   the forward kind
      a layer's weights W (inputs x outputs), from the float32 master weights                      the forward kind
      the gradient G at a layer's pre-activation (batch rows x outputs)                            the gradient kind
    A is packed once a forward, G once a backward, W once for the parameters' values (at the first forward after an
    optimizer step; the later chunks of a predict or of a held-out score read the same codes); the same codes and the
    same scale word are then read by every product that takes the tensor, a transposed read being the same codes with
    other strides.
  * THE SCALE OF A TENSOR is `gemm/operand_cells.mojo` `operand_scale` of its largest magnitude (`operand_largest`): for a
    floating format the largest power of two not above that magnitude, divided by the element format's largest power of
    two (2^8 for E4M3, 2^15 for E5M2 and binary16, 2^2 for E2M1), never below 2^-127 (2^-125 for binary16); a tensor of
    zeros has the scale byte 0. An infinity counts as float32's largest finite value, a NaN as nothing (E2M1 has no NaN
    code: a NaN in the tensor makes its scale, and so every element, NaN). For an integer format the scale is the
    exponent e of its low-bit profile's row rule with the tensor as the one row (floor(log2) of the largest magnitude,
    less 6 for int8, 13 for int15 and 2 for int4, so the largest code lies in [64, 128), [8192, 16384) or [4, 8)); a NaN
    in the tensor makes every element NaN, for an integer has no NaN code. bfloat16 has float32's
    exponent range and no scale. This is the loss-scaling of mixed-precision training made per tensor and exact: a
    power of two chosen by integer steps on the bits of float32 words, so it rounds nothing itself; a maximum has no
    order, so the scale is the same word on every vendor's GPU and on the CPU however the tensor is cut into runs.
  * AN ELEMENT is the number divided by that scale, rounded to nearest, ties to even: for a floating format with
    subnormal elements kept and, past the largest finite element, that element (saturation: `operand_element_code`); for an
    integer format clamped to the symmetric range (`quantize_int8_value`, int4's with its own clamp,
    `quantize_int15_value`); for bfloat16 the
    float32 itself rounded on its low 16 bits (`f32_to_bf16_bits_rne`). So a tensor's largest element keeps four
    significant bits in E4M3, three in E5M2, two in E2M1 (the elements 4 and 6; 7 and above is 6), eleven in binary16,
    seven in int8, fourteen in int15 and three in int4.
  * ON A GPU THE PACK AND ITS SCALE STAY ON THE DEVICE: `operand_pack_enqueue` writes the codes and the scale word into
    the executor's own memory and the product's launch reads them there, enqueued one after the other on the executor's
    queue with no wait and no word brought to the host. The CPU column runs the same cells (gemm/host/operand_host.mojo).

ONE SCALE A BLOCK ('mxfp8', 'mxfp4'; the row's `blocks`, core/operand_formats.mojo). The elements are those of 'fp8' and
'fp4'; the scale is a byte for every 32 elements along a row (gemm/mx_cells.mojo THE LAYOUT, THE SCALE), the codes
linalg.to_mxfp8 and to_mxfp4 give. A small number beside 31 others is rounded against the largest of its 32, not of the whole
tensor.
  * BOTH ORIENTATIONS. A block lies along the sum of its product, so a tensor read by two products in two orientations is
    packed for each: C = A . B^T is always rows by rows (gemm/operand_cells.mojo ROWS OF BLOCKS). A layer's products read
      forward           A by its rows     W by its columns (the rows of W^T)     along the layer's inputs
      weight gradient   A by its columns  G by its columns                       along the batch's rows
      input gradient    G by its rows     W by its rows                          along the layer's outputs
    The two packings of a tensor are two roundings of the SAME float32 numbers (the master weights, the activations, the
    gradient), each rounded once from them and never one from the other. They differ where the largest elements of a row's 32
    and of a column's 32 differ: the W of the input gradient is then not the W the forward multiplied by, but the format's
    other rounding of the one master. That is what the format gives a transposed operand, and it is the backward's rule here.
  * HOW THE STEP HOLDS THEM: one after the other, in one buffer a tensor sized for either (codes, then the scale bytes). The
    forward's packing of a layer is used up when its product is enqueued, so the backward writes its own over it; a tensor read
    by its columns is transposed first (`OP_AG_TRANSPOSE`, the words as they are), and packed by the one pack. A predict
    packs W once, by its columns, and never the other way.
  * A row of A is rounded by itself, so a row's prediction does not depend on the other rows of the call, as it does with one
    scale a tensor. An MXFP4 row of an odd count is multiplied with the 0 that ends its last byte.
  * A NaN. E4M3 and E5M2 have a NaN: only that element is one. E2M1 has none: a NaN makes the scale of ITS BLOCK NaN, so its 32
    elements are NaN and no other block of the tensor is. By rows of A that is one row's outputs; by columns, the gradients of one
    input's weights.

THE THREE PRODUCTS OF A LAYER (float32 answers; each is ONE launch of the format's product, then the family's own float32
follower, `OP_GEMM_EPI_TAIL`, the launch pair the float32 path runs on a host and on its packed routes):
  forward          Z  = A . W                   then  act(Z + b)                      (EPI_BIAS_ACT; softmax and the Poisson loss's exp their own launch)
  weight gradient  dW = A^T . G                 then  (dW + alpha W) / rows           (EPI_L2GRAD: W the float32 master)
  input gradient   dA = G . W^T                 then  dA act'(A)                      (EPI_ACT_BWD: A the float32 activation)
  intercept gradient: the column mean of G, float32 on the gradient itself (`OP_COLSUM_DIV`): no product, nothing packed.
THE ORIENTATION OF AN INTEGER FORMAT'S QUANTIZATION: none. Each tensor has one exponent, so A, A^T, W and W^T are the
same codes and the same exponent, and every product of the forward and of the backward is one exact integer sum
rescaled by 2^(e_left + e_right) (gemm/operand_cells.mojo, WHY ONE EXPONENT A TENSOR). The sums run over a layer's inputs
(forward), a batch's rows (weight gradient) and its outputs (input gradient): each must be within the format's bound
(131072 for int8: 127 * 127 * 131072 < 2^31; 65536 for int15, its profile's; 33554430 for int4), and a wider layer or a larger batch is
refused in words before any launch.

THE STRAIGHT-THROUGH FORM. The backward is the float32 layer's derivative rule evaluated with packed operands: packing
is treated as the identity (d pack(x) / dx = 1) and nothing is differentiated through a rounding. In each gradient
product BOTH operands are packed (the forward's own codes of A or W, and G's; with blocks A and W are packed again, above);
float32 are the products' answers, the
L2 term's weights, the activation derivative's activations, the intercept gradient, the loss and its gradient at the
output, the optimizer's state and step, and the master weights the next step packs again. The same on every column.

SATURATION, AND WHY NO GRADIENT IS CLIPPED. The exponent of an integer tensor is taken from its own largest magnitude each
time it is packed, so no element lies outside the binade of the largest code: only one that rounds up to the next power of
two saturates (from 7.5 on to int4's 7, from 127.5 on to int8's 127), and it is wrong by less than one unit of the code. The
straight-through rule therefore passes the gradient of every element, a saturated one included, as it is, in every
format: a rule that sets it to zero outside a fixed range would stop the largest weight of a tensor from ever moving, and
no range is fixed here. In int4 one unit is up to a quarter of the largest element, saturation is common (every magnitude in
the top eighth of the largest one's binade), and an element of at most an eighth of that binade's power of two is the code 0:
it adds nothing to the products of that step, while its float32 master still takes every step and is packed again.

THE CONTRACT, per format. (1) Layer by layer: forward_F(x) == the product of the widened operands, bit for bit: for a
floating format `linalg.matmul` (the float32 profile's product, mojolearn.identical.gemm.fp32.v1) of decode(pack(x))
and decode(pack(W)) (with blocks linalg.matmul_mxfp8(x, W^T), or matmul_mxfp4: the same product), for bfloat16 therefore the profile mojolearn.identical.gemm.bf16f32.v1 on both operands; for an
integer format the exact integer sum of the codes times 2^(e_x + e_W), rounded to float32 once
(mojolearn.identical.gemm.int8i32.v1's and int15i64.v1's rescale); then this family's intercept and activation bodies,
the float32 path's own launches. (2) A fit's whole trajectory (every step's weights) is the same bits on Apple, NVIDIA,
AMD and the CPU: the packs are integer arithmetic, the decodes exact, the accumulation shared.
checks/native_tests/fp8_mlp_check.mojo asserts (1) on the host executor and, built for a GPU column, the device
executor's forward, gradients and two short fits against the host executor's words, for every format.
THE FOLD OF A FLOATING FORMAT IS THE float32 PROFILE'S (leaves of `contract_partition(k)`, the balanced tree), NOT this
family's float32 GEMM (sequence/ops.mojo `gemm_dot`, one chain, or its split-K rule): a reduced-format fit is therefore
not the float32 fit of the decoded tensors once an inner extent passes one leaf, and no test says it is.

`fast`: nothing here reads the numeric mode and there is no fast-only branch, route or kernel; a `fast` library runs
this same computation (AGENTS.md "Separate `fast` at the first divergence": there is no divergence), with the float32
profile's seams relaxing as they do for every identical body.

UNTANGLED. sequence/mlp_fit.mojo does not import this file: the reduced-format model table
(sequence/operand_model_entries.mojo: one C entry, generic over the format's word) instantiates the family's one loop with
`MLPStepOperands[FORMAT]` in a library unit of its own (capi/split/unit_operandsnn.mojo), which the member reaches through
sequence/seam_operand_model.mojo. An edit of this file or of a cell file rebuilds unit operandsnn (and, for a cell file,
unit operands); it rebuilds no float32 unit. ONE unit for all the formats, not one a format: they share this body and the one
cell file, so an edit of either rebuilds every format whichever way the units are cut, and a format's own lines are a
row of core/operand_formats.mojo and, for a new element, its cell.

CARE: paid only by a model built with a reduced operand format; the format is chosen once, at construction, by the entry
the member calls (training/mlp_member.mojo `_model_entry_of`), and nothing below branches on it at run time. A training
batch of an L-layer net: 2 L packs of the forward (A and W a layer), L of the backward (G a layer), 3 L - 1 products,
their followers and L column means; no wait (but between the slices of a product of more than 2^27 steps on the Apple
column, 2^30 for an integer format: gemm/launch_slices.mojo), no host read, no executor buffer after the first batch (the code and scale
words are taken once a fit at the batch size and again only if a held-out chunk is larger; a launch names them through
views, which own nothing). An inference chunk: L packs of its activations and L products, and L packs of the weights
for the first chunk only. A predict takes no gradient buffer. With blocks a pack is one launch, not five; a batch has 2 L of
the forward, 4 L - 2 of the backward and at most 3 L transposes before them (none for a tensor of one row or column). The
other formats pay nothing for it: the choice is `BLOCKS`, at compile time.

STATE: the executor buffers below, owned by the executor the fit or the predict runs on and freed with it. Serial by
nature: the per-layer driver loops; every launch is one thread a cell, a run or an element."""
# PROVENANCE: ~/mojolearn-evidence/w951/PROVENANCE.md and ~/mojolearn-evidence/w970/PROVENANCE.md. The 8-bit and 4-bit
# element formats, the scale type and the conversion's rounding are those of the "OCP Microscaling Formats (MX)
# Specification", Version 1.0, as gemm/mx_cells.mojo (lane w946) took them and gemm/operand_cells.mojo (lane w950) applies
# them to a whole tensor; binary16 is IEEE Std 754-2019's; bfloat16, int8 and int15 are this repository's own low-bit
# profiles (gemm/IDENTICAL_LOWBIT_CONTRACT.md); this file calls those functions and restates none. The straight-through
# estimator (the backward of a rounding taken as the identity): Y. Bengio, N. Leonard, A. Courville, "Estimating or
# Propagating Gradients Through Stochastic Neurons for Conditional Computation", arXiv:1308.3432 (2013), by name and for
# that one statement. Scaling a gradient by a power of two so that a narrow format holds it (here one exact scale a
# tensor): P. Micikevicius et al., "Mixed Precision Training", arXiv:1710.03740 (2017), section 3.2 (loss scaling), and
# S. Gupta et al., "Deep Learning with Limited Numerical Precision", arXiv:1502.02551 (2015), for the idea only. The
# layer's derivative rule is this repository's own (sequence/mlp.mojo, after scikit-learn's _multilayer_perceptron.py
# as that file cites it). No MAX source, MAX documentation, MAX quantization, mixed-precision, FP8 or training code, or
# other MAX-licensed material was read.
from autograd.tape import Tape, Tensor, _transpose
from core.device_lent import device_view
from core.hostptr import u32_ptr
# THE FORMATS ARE ONE TABLE (lane w972, 2026-12-27): core/operand_formats.mojo has a row a format (its spelling, its
# word, its unit, its forward and gradient kind) and core/operand_kinds.mojo a row a kind (the width of a code, integer
# or not, the accumulation, the scale word, the exact bound). This file names no format: FORMAT is a word of that table,
# and a new format is a row there (the constants OPERAND_FORMAT_* and the three functions that stood here are gone; the
# checks name the words they test).
from core.operand_formats import (
    operand_format_blocks, operand_format_forward, operand_format_gradient, operand_format_name,
)
from core.operand_kinds import operand_kind_bits, operand_kind_integer
from gemm.operand_cells import (
    operand_bytes, operand_code_count, operand_is_integer, operand_max_k, operand_row_elements,
)
from gemm.operand_device import (
    operand_first_count, operand_gemm_enqueue, operand_int_gemm_enqueue, operand_pack_enqueue, operand_second_count,
)
from gemm.host.mx_host import mx_pack_host_run
from gemm.host.operand_host import (
    operand_gemm_host_strides, operand_gemm_host_words, operand_int_gemm_host_strides, operand_pack_host_run,
)
from gemm.mx_cells import MX_MAX_COUNT, mx_blocks, mx_code_bytes
from gemm.mx_device import mx_pack_enqueue
from sequence.act_values import ACT_IDENTITY, ACT_SOFTMAX
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.mlp import EPI_ACT_BWD, EPI_BIAS_ACT, EPI_L2GRAD
from sequence.mlp_fit import MLPNet, MLPStep, _act_launch
from sequence.ops import FP, Args, OP_COLSUM_DIV, OP_GEMM_EPI_TAIL, dummy_ptr


#: the words of a layer in `MLPStepOperands.scales`: its activations', its weights' and its gradient's scale word
comptime _SCALES = 3
comptime _SCALE_A = 0
comptime _SCALE_W = 1
comptime _SCALE_G = 2


@always_inline
def _code_words(count: Int) -> Int:
    """The float32 words of the executor that hold `count` code bytes."""
    return (count + 3) // 4


def _pack_device[ELEMENT: Int, T: DType](
    ex: DeviceExec, codes: FP, scale: FP, x: FP, count: Int, first: FP, second: FP, top: FP
) raises:
    """THE pack's launches (gemm/operand_device.mojo `operand_pack_enqueue`), enqueued on the executor's queue: the `count`
    float32 words at `x` into the codes at `codes` (storage type T), the tensor's scale word into the word at `scale`.
    Every word is the executor's own memory, viewed where it lies (core/device_lent.mojo `device_view`); nothing waits
    and nothing comes to the host."""
    var codes_view = device_view[T](ex.ctx, Int(codes), operand_code_count(ELEMENT, count))
    var x_view = device_view[DType.uint32](ex.ctx, Int(x), count)
    var scale_view = device_view[DType.uint32](ex.ctx, Int(scale), 1)
    var first_view = device_view[DType.uint32](ex.ctx, Int(first), operand_first_count(count))
    var second_view = device_view[DType.uint32](ex.ctx, Int(second), operand_second_count(count))
    var top_view = device_view[DType.uint32](ex.ctx, Int(top), 1)
    operand_pack_enqueue[ELEMENT, T](ex.ctx, codes_view, x_view, scale_view, first_view, second_view, top_view, count, True)


def _product_device[KA: Int, KB: Int, T: DType](
    ex: DeviceExec, c: FP, a: FP, b: FP, a_scale: FP, b_scale: FP, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int,
    b_sp: Int, b_sj: Int,
) raises:
    """THE product's one launch (gemm/operand_device.mojo `operand_gemm_enqueue`; for an integer kind
    `operand_int_gemm_enqueue`), enqueued on the executor's queue behind the packs that write its operands: C[m x n]
    float32 words at `c` from the codes at `a` and `b` (storage type T), read through the four strides, each scale word
    from the device word a pack left."""
    var product = device_view[DType.uint32](ex.ctx, Int(c), m * n)
    var left = device_view[T](ex.ctx, Int(a), operand_code_count(KA, m * k))
    var right = device_view[T](ex.ctx, Int(b), operand_code_count(KB, k * n))
    var left_scale = device_view[DType.uint32](ex.ctx, Int(a_scale), 1)
    var right_scale = device_view[DType.uint32](ex.ctx, Int(b_scale), 1)
    comptime if operand_is_integer(KA):
        operand_int_gemm_enqueue[KA, T](
            ex.ctx, product, left, right, left_scale, right_scale, m, n, k, a_si, a_sp, b_sp, b_sj
        )
    else:
        operand_gemm_enqueue[KA, KB, T, T](
            ex.ctx, product, left, right, left_scale, right_scale, m, n, k, a_si, a_sp, b_sp, b_sj
        )


def _pack_as[E: Exec, //, ELEMENT: Int, T: DType](
    mut ex: E, codes: FP, scale: FP, x: FP, count: Int, first: FP, second: FP, top: FP
) raises:
    """`_pack` with the codes' storage type T."""
    comptime if E.IS_DEVICE:
        _pack_device[ELEMENT, T](rebind[DeviceExec](ex), codes, scale, x, count, first, second, top)
    else:
        operand_pack_host_run[ELEMENT, T](Int(codes), Int(scale), Int(x), count, True)


def _pack[E: Exec, //, ELEMENT: Int](
    mut ex: E, codes: FP, scale: FP, x: FP, count: Int, first: FP, second: FP, top: FP
) raises:
    """One tensor packed on this executor's column (THE SCALING RULE): its codes and its one scale word. `first`,
    `second`, `top`: the device pack's level words (not read on the host column). The codes' storage type follows the
    kind, at compile time."""
    # (the kind's row, core/operand_kinds.mojo: 16-bit codes are uint16, or int16 for an integer kind; integer 8-bit
    # codes int8; every other kind bytes, two 4-bit codes each: the same four types the named kinds took before lane w972)
    comptime if operand_kind_bits(ELEMENT) == 16 and not operand_kind_integer(ELEMENT):
        _pack_as[ELEMENT, DType.uint16](ex, codes, scale, x, count, first, second, top)
    elif operand_kind_bits(ELEMENT) == 8 and operand_kind_integer(ELEMENT):
        _pack_as[ELEMENT, DType.int8](ex, codes, scale, x, count, first, second, top)
    elif operand_kind_bits(ELEMENT) == 16:
        _pack_as[ELEMENT, DType.int16](ex, codes, scale, x, count, first, second, top)
    else:
        _pack_as[ELEMENT, DType.uint8](ex, codes, scale, x, count, first, second, top)


def _product_as[E: Exec, //, KA: Int, KB: Int, T: DType](
    mut ex: E, c: FP, a: FP, b: FP, a_scale: FP, b_scale: FP, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int, b_sp: Int,
    b_sj: Int,
) raises:
    """`_product` with the codes' storage type T. The host column holds its scale words itself (the host executor runs
    every launch before it returns, so the pack's word is final)."""
    comptime if E.IS_DEVICE:
        _product_device[KA, KB, T](rebind[DeviceExec](ex), c, a, b, a_scale, b_scale, m, n, k, a_si, a_sp, b_sp, b_sj)
    else:
        comptime if operand_is_integer(KA):
            operand_int_gemm_host_strides[KA, T](
                Int(c), Int(a), Int(b), m, n, k, a_si, a_sp, b_sp, b_sj,
                Int(u32_ptr(Int(a_scale)).unsafe_load(0)), Int(u32_ptr(Int(b_scale)).unsafe_load(0)),
            )
        else:
            operand_gemm_host_strides[KA, KB, T, T](
                Int(c), Int(a), Int(b), m, n, k, a_si, a_sp, b_sp, b_sj,
                Int(u32_ptr(Int(a_scale)).unsafe_load(0)), Int(u32_ptr(Int(b_scale)).unsafe_load(0)),
            )


def _product[E: Exec, //, KA: Int, KB: Int](
    mut ex: E, c: FP, a: FP, b: FP, a_scale: FP, b_scale: FP, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int, b_sp: Int,
    b_sj: Int,
) raises:
    """One product of packed operands on this executor's column: C[i, j] = sum over p of A[i * a_si + p * a_sp] *
    B[p * b_sp + j * b_sj], the strides the float32 launch of the same product passes. Both operands of a format have
    one storage type, which follows the left kind at compile time."""
    comptime if operand_kind_bits(KA) == 16 and not operand_kind_integer(KA):
        _product_as[KA, KB, DType.uint16](ex, c, a, b, a_scale, b_scale, m, n, k, a_si, a_sp, b_sp, b_sj)
    elif operand_kind_bits(KA) == 8 and operand_kind_integer(KA):
        _product_as[KA, KB, DType.int8](ex, c, a, b, a_scale, b_scale, m, n, k, a_si, a_sp, b_sp, b_sj)
    elif operand_kind_bits(KA) == 16:
        _product_as[KA, KB, DType.int16](ex, c, a, b, a_scale, b_scale, m, n, k, a_si, a_sp, b_sp, b_sj)
    else:
        _product_as[KA, KB, DType.uint8](ex, c, a, b, a_scale, b_scale, m, n, k, a_si, a_sp, b_sp, b_sj)


# ---- the formats with a scale a block (module note, ONE SCALE A BLOCK): a tensor's codes, then its scale bytes from the next
# word on, in one buffer

@always_inline
def _scales_at(kind: Int, rows: Int, cols: Int) -> Int:
    """The words of the codes of `rows` rows of `cols` elements, each row from a byte on: where the scale bytes begin."""
    return _code_words(rows * mx_code_bytes(kind, cols))


@always_inline
def _rows_words(kind: Int, rows: Int, cols: Int) -> Int:
    """The words of a block-scaled tensor: its codes and its scale bytes."""
    return _scales_at(kind, rows, cols) + _code_words(rows * mx_blocks(cols))


def _held_words(blocks: Bool, kind: Int, rows: Int, cols: Int) -> Int:
    """The words of the buffer of a rows x cols tensor's codes. With `blocks` it holds the tensor packed by its rows or by
    its columns, one at a time."""
    if blocks:
        return max(_rows_words(kind, rows, cols), _rows_words(kind, cols, rows))
    return _code_words(operand_bytes(kind, rows * cols))


def _pack_rows_device[KIND: Int](ex: DeviceExec, codes: FP, scales: FP, x: FP, rows: Int, cols: Int) raises:
    """THE block pack's one launch (gemm/mx_device.mojo `mx_pack_enqueue`), enqueued on the executor's queue."""
    var codes_view = device_view[DType.uint8](ex.ctx, Int(codes), rows * mx_code_bytes(KIND, cols))
    var scales_view = device_view[DType.uint8](ex.ctx, Int(scales), rows * mx_blocks(cols))
    var x_view = device_view[DType.uint32](ex.ctx, Int(x), rows * cols)
    mx_pack_enqueue[KIND](ex.ctx, codes_view, scales_view, x_view, rows, cols, True)


def _pack_rows[E: Exec, //, KIND: Int](mut ex: E, codes: FP, x: FP, rows: Int, cols: Int) raises:
    """The rows x cols float32 words at `x` packed by rows, a scale every 32 elements of a row."""
    var scales = codes.unsafe_offset(_scales_at(KIND, rows, cols))
    comptime if E.IS_DEVICE:
        _pack_rows_device[KIND](rebind[DeviceExec](ex), codes, scales, x, rows, cols)
    else:
        mx_pack_host_run[KIND](Int(codes), Int(scales), Int(x), rows, cols, True)


def _product_rows_device[KA: Int, KB: Int](ex: DeviceExec, c: FP, a: FP, b: FP, m: Int, n: Int, k: Int) raises:
    """THE product's one launch over two tensors packed by rows (gemm/operand_device.mojo `operand_gemm_enqueue` with the
    blocks' scale bytes): what linalg.matmul_mxfp8 and matmul_mxfp4 enqueue."""
    var bytes = mx_code_bytes(KA, k)
    var steps = operand_row_elements(KA, bytes)
    var product = device_view[DType.uint32](ex.ctx, Int(c), m * n)
    var left = device_view[DType.uint8](ex.ctx, Int(a), m * bytes)
    var right = device_view[DType.uint8](ex.ctx, Int(b), n * bytes)
    var left_scales = device_view[DType.uint8](ex.ctx, Int(a.unsafe_offset(_scales_at(KA, m, k))), m * mx_blocks(k))
    var right_scales = device_view[DType.uint8](ex.ctx, Int(b.unsafe_offset(_scales_at(KB, n, k))), n * mx_blocks(k))
    operand_gemm_enqueue[KA, KB, DType.uint8, DType.uint8, DType.uint8](
        ex.ctx, product, left, right, left_scales, right_scales, m, n, steps, steps, 1, 1, steps
    )


def _product_rows[E: Exec, //, KA: Int, KB: Int](mut ex: E, c: FP, a: FP, b: FP, m: Int, n: Int, k: Int) raises:
    """C[m x n] = A . B^T into the float32 words at `c`: A, m rows of k elements, and B, n rows of k, each as `_pack_rows`
    left it. The elements of the two sides have one width, so a row's count of steps is the same."""
    comptime if E.IS_DEVICE:
        _product_rows_device[KA, KB](rebind[DeviceExec](ex), c, a, b, m, n, k)
    else:
        var steps = operand_row_elements(KA, mx_code_bytes(KA, k))
        operand_gemm_host_words[KA, KB, DType.uint8, DType.uint8, DType.uint8](
            Int(c), Int(a), Int(b), m, n, steps, steps, 1, 1, steps, Int(a.unsafe_offset(_scales_at(KA, m, k))),
            Int(b.unsafe_offset(_scales_at(KB, n, k))),
        )


struct MLPStepOperands[FORMAT: Int](MLPStep, Movable, Defaultable):
    """The reduced operand form of a multi-layer perceptron's step (module note), FORMAT the word of a format of
    core/operand_formats.mojo whose unit is the reduced formats' (never 'float32', whose form is sequence/mlp_fit.mojo
    `MLPStepF32`, nor 'float64', whose form is sequence/mlp_f64_step.mojo). One value a fit or a predict; its buffers
    are the executor's."""
    #: a reduced format's fit is float32 words and float32 launches beside the layer products (trait MLPStep)
    comptime WIDE: Bool = False
    comptime WORDS: Int = 1
    #: whether a tensor has a scale for every 32 elements of a row, and so is packed in the orientation each product reads
    #: (module note, ONE SCALE A BLOCK)
    comptime BLOCKS: Bool = operand_format_blocks(Self.FORMAT)
    #: the batch rows the activations' buffers and the pack's level words hold (0: none taken yet)
    var rows: Int
    #: the batch rows the gradients' buffers hold (0: none taken yet, as in every predict)
    var gradient_rows: Int
    #: whether `w_codes` are the codes of the parameters as they are now, as a forward reads them: set by the forward that
    #: packs them, cleared by a backward (the optimizer's step follows it) and by a new buffer
    var weights_packed: Bool
    #: layer j: the forward kind's codes of its input activations (rows x sizes[j] elements), of its weights (sizes[j] x
    #: sizes[j + 1] elements), and the gradient kind's codes of the gradient at its pre-activation (gradient_rows x
    #: sizes[j + 1] elements). BLOCKS: each with its scale bytes behind its codes, in the orientation packed last
    var a_codes: List[FP]
    var w_codes: List[FP]
    var g_codes: List[FP]
    #: layer j below the output layer: the float32 gradient at its pre-activation, gradient_rows x sizes[j + 1]
    var dz: List[FP]
    #: `_SCALES` words a layer: the scale words of its three packed tensors (BLOCKS: none)
    var scales: FP
    #: the device pack's level words, sized for the largest packed tensor (a host executor takes none, nor does BLOCKS)
    var first: FP
    var second: FP
    var top: FP
    #: BLOCKS: the float32 words of a layer's weights with rows and columns exchanged, and of a batch's activations or
    #: gradient (written before each is packed)
    var turned: FP
    var turned_rows: FP

    def __init__(out self):
        self.rows = 0
        self.gradient_rows = 0
        self.weights_packed = False
        self.a_codes = List[FP]()
        self.w_codes = List[FP]()
        self.g_codes = List[FP]()
        self.dz = List[FP]()
        self.scales = dummy_ptr()
        self.first = dummy_ptr()
        self.second = dummy_ptr()
        self.top = dummy_ptr()
        self.turned = dummy_ptr()
        self.turned_rows = dummy_ptr()

    def _hold[E: Exec, //, KIND: Int, TURNED: Bool](
        self, mut ex: E, codes: FP, scale: FP, x: FP, rows: Int, cols: Int, turned: FP
    ) raises:
        """The rows x cols float32 tensor at `x` packed into `codes`. One scale a tensor: its scale word at `scale`, and every
        product reads the same codes by its strides. BLOCKS: packed by its rows, or with TURNED by its columns (the
        tensor transposed into the words at `turned`, then packed by rows): the orientation of the product that follows."""
        comptime if Self.BLOCKS:
            comptime if TURNED:
                var source = x
                if rows > 1 and cols > 1:  # (a single row or column is the same words either way)
                    _transpose(ex, turned, x, rows, cols, True)
                    source = turned
                _pack_rows[KIND](ex, codes, source, cols, rows)
            else:
                _pack_rows[KIND](ex, codes, x, rows, cols)
        else:
            _pack[KIND](ex, codes, scale, x, rows * cols, self.first, self.second, self.top)

    def _times[E: Exec, //, KA: Int, KB: Int](
        self, mut ex: E, c: FP, a: FP, b: FP, a_scale: FP, b_scale: FP, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int,
        b_sp: Int, b_sj: Int,
    ) raises:
        """One layer product of two tensors that `_hold` packed. BLOCKS: both lie by the rows of this product, along the
        k steps, and the strides are not read."""
        comptime if Self.BLOCKS:
            _product_rows[KA, KB](ex, c, a, b, m, n, k)
        else:
            _product[KA, KB](ex, c, a, b, a_scale, b_scale, m, n, k, a_si, a_sp, b_sp, b_sj)

    def launch_wide[E: Exec, //, OP: Int](mut self, mut ex: E, a: Args, n: Int) raises:
        """Never reached (WIDE is False: the loop's launches are the executor's float32 ones)."""
        raise Error("RuntimeError: mojolearn core: a reduced operand format of the multi-layer perceptron has no "
            + "launch of its own beside its layer products")

    def weights_unchanged(mut self):
        """The next row block of one full-batch evaluation reads the parameters the last block read: their codes stand
        (they are packed once an evaluation, not once a block). BLOCKS: a backward left them by the rows of W, which no
        forward reads, so the next one packs them again."""
        self.weights_packed = not Self.BLOCKS

    def _take[E: Exec](mut self, mut ex: E, net: MLPNet, B: Int) raises:
        """The forward's buffers for batches of up to B rows: once a fit at its batch size, again only for a larger
        held-out chunk; once a predict. A tensor past the pack's bound (a batch's gradients included: the backward's rows
        are never more than its forward's), and for an integer format a sum longer than its exact bound, is refused
        here, before any launch."""
        if B <= self.rows:
            return
        comptime FWD = operand_format_forward(Self.FORMAT)
        var L = net.n_layers()
        var largest = 1
        var widest = 1
        for j in range(L):  # driver-loop: over layers
            var fi = net.sizes[j]
            var fo = net.sizes[j + 1]
            if B > MX_MAX_COUNT // fi or B > MX_MAX_COUNT // fo or fi > MX_MAX_COUNT // fo:
                raise Error("ValueError: mojolearn: operand_format='" + operand_format_name(Self.FORMAT)
                    + "' packs a layer's weights, a batch's "
                    + "activations and a batch's gradients as whole arrays of at most 2^30 elements each; layer "
                    + String(j) + " has " + String(fi) + " inputs and " + String(fo) + " outputs at " + String(B)
                    + " rows a batch. Use a smaller batch_size, or operand_format='float32'")
            comptime if operand_is_integer(FWD):
                var bound = operand_max_k(FWD)
                if fi > bound or fo > bound or B > bound:
                    raise Error("ValueError: mojolearn: operand_format='" + operand_format_name(Self.FORMAT)
                        + "' adds a layer's integer products exactly, over its inputs, over its outputs and over a "
                        + "batch's rows, and such a sum is exact for at most " + String(bound) + " products; layer "
                        + String(j) + " has " + String(fi) + " inputs and " + String(fo) + " outputs at " + String(B)
                        + " rows a batch. Use a narrower layer or a smaller batch_size, or operand_format='float32'")
            largest = max(largest, max(B * fi, max(B * fo, fi * fo)))
            widest = max(widest, fi * fo)
        if self.rows > 0:
            # a larger chunk than the buffers hold: give the old ones back (queued launches that read them still run
            # first: sequence/exec_trait.mojo `free`)
            for j in range(len(self.a_codes)):  # driver-loop: over layers
                ex.free(self.a_codes[j])
                ex.free(self.w_codes[j])
            comptime if Self.BLOCKS:
                ex.free(self.turned)
            else:
                ex.free(self.scales)
                comptime if E.IS_DEVICE:
                    ex.free(self.first)
                    ex.free(self.second)
                    ex.free(self.top)
            self.a_codes.clear()
            self.w_codes.clear()
        for j in range(L):  # driver-loop: over layers
            var fi = net.sizes[j]
            var fo = net.sizes[j + 1]
            self.a_codes.append(ex.alloc(_held_words(Self.BLOCKS, FWD, B, fi)))
            self.w_codes.append(ex.alloc(_held_words(Self.BLOCKS, FWD, fi, fo)))
        self.weights_packed = False
        comptime if Self.BLOCKS:
            self.turned = ex.alloc_unfilled(widest)
        else:
            self.scales = ex.alloc(_SCALES * L)
            comptime if E.IS_DEVICE:
                self.first = ex.alloc(operand_first_count(largest))
                self.second = ex.alloc(operand_second_count(largest))
                self.top = ex.alloc(1)
        self.rows = B

    def _take_gradients[E: Exec](mut self, mut ex: E, net: MLPNet, B: Int) raises:
        """The backward's buffers for batches of up to B rows: once a fit, at its first batch (every later one has as
        many rows or fewer). `_take` of the same batch refused what is too large."""
        if B <= self.gradient_rows:
            return
        comptime GRAD = operand_format_gradient(Self.FORMAT)
        for j in range(len(self.g_codes)):  # driver-loop: over layers
            ex.free(self.g_codes[j])
        for j in range(len(self.dz)):  # driver-loop: over layers below the output layer
            ex.free(self.dz[j])
        self.g_codes.clear()
        self.dz.clear()
        var L = net.n_layers()
        comptime if Self.BLOCKS:
            var widest = 1
            for j in range(L + 1):  # driver-loop: over the layers' widths
                widest = max(widest, net.sizes[j])
            if self.gradient_rows > 0:
                ex.free(self.turned_rows)
            self.turned_rows = ex.alloc_unfilled(B * widest)
        for j in range(L):  # driver-loop: over layers
            self.g_codes.append(ex.alloc(_held_words(Self.BLOCKS, GRAD, B, net.sizes[j + 1])))
            if j + 1 < L:
                self.dz.append(ex.alloc(B * net.sizes[j + 1]))
        self.gradient_rows = B

    def forward[E: Exec](mut self, mut ex: E, net: MLPNet, P: FP, acts: List[FP], B: Int) raises:
        """acts[0] holds the rows [B, D]; acts[j + 1] <- act(A_j . W_j + b_j) with A_j and W_j packed (module note, the
        forward). The weights are packed from the float32 parameters P when they have changed since they were last
        packed (MLPStep: P is one block a step value, and only the optimizer's step after a `train_backward` writes
        it)."""
        comptime FWD = operand_format_forward(Self.FORMAT)
        self._take(ex, net, B)
        var pack_weights = not self.weights_packed
        self.weights_packed = True
        var L = net.n_layers()
        for j in range(L):  # driver-loop: over layers
            var fi = net.sizes[j]
            var fo = net.sizes[j + 1]
            var act = net.out_act if j == L - 1 else net.act
            var scale_at = self.scales.unsafe_offset(_SCALES * j)
            var weights = P.unsafe_offset(net.w_off(j))
            if pack_weights:
                self._hold[FWD, True](
                    ex, self.w_codes[j], scale_at.unsafe_offset(_SCALE_W), weights, fi, fo, self.turned
                )
            self._hold[FWD, False](
                ex, self.a_codes[j], scale_at.unsafe_offset(_SCALE_A), acts[j], B, fi, self.turned
            )
            # the float32 launch's arguments (sequence/mlp_fit.mojo `mlp_forward`: gemm_epi EPI_BIAS_ACT), its product
            # taken from the codes: Z into acts[j + 1], then the follower on the stored words
            var a = Args()
            a.p0 = acts[j]
            a.p1 = weights
            a.p2 = acts[j + 1]
            a.p3 = P.unsafe_offset(net.b_off(j))
            a.i0 = B
            a.i1 = fo
            a.i2 = fi
            a.i3 = fi
            a.i4 = 1
            a.i5 = fo
            a.i6 = 1
            a.i8 = fo
            a.i9 = EPI_BIAS_ACT
            a.i10 = 0 if act >= ACT_SOFTMAX else act
            self._times[FWD, FWD](
                ex, acts[j + 1], self.a_codes[j], self.w_codes[j], scale_at.unsafe_offset(_SCALE_A), scale_at.unsafe_offset(_SCALE_W),
                B, fo, fi, fi, 1, fo, 1,
            )
            ex.launch[OP_GEMM_EPI_TAIL](a, B * fo)
            if act >= ACT_SOFTMAX:
                # in place, the float32 forward's own launch of a softmax or (loss='poisson') an exponential output
                _act_launch(ex, acts[j + 1], B, fo, act)

    def train_forward[E: Exec](
        mut self, mut tape: Tape, mut ex: E, net: MLPNet, P: FP, Gr: FP, acts: List[FP], B: Int, alpha: Float32,
    ) raises -> Tensor:
        """A training batch's forward: `forward`. Nothing is recorded on the tape (the backward below is the hand
        chain of the same launches); the answer names no node."""
        self.forward(ex, net, P, acts, B)
        return Tensor(0, 0, -1)

    def train_backward[E: Exec](
        mut self, mut tape: Tape, mut ex: E, net: MLPNet, logits: Tensor, delta: FP, P: FP, Gr: FP, acts: List[FP],
        B: Int, alpha: Float32,
    ) raises:
        """A training batch's backward from `delta` [B, O], the loss's gradient at the output layer's
        pre-activation, the output layer first (module note, the two gradient products and THE STRAIGHT-THROUGH FORM).
        It reads the codes and scale words `train_forward` packed for this batch: the activations' and the weights'
        have not changed since (the optimizer's step comes after this). BLOCKS: it packs the same float32 numbers again, in
        the orientation its own products read."""
        comptime FWD = operand_format_forward(Self.FORMAT)
        comptime GRAD = operand_format_gradient(Self.FORMAT)
        self._take_gradients(ex, net, B)
        self.weights_packed = False  # the optimizer's step follows
        var L = net.n_layers()
        var j = L - 1
        while j >= 0:  # driver-loop: over layers, the output layer first
            var fi = net.sizes[j]
            var fo = net.sizes[j + 1]
            var scale_at = self.scales.unsafe_offset(_SCALES * j)
            var weights = P.unsafe_offset(net.w_off(j))
            var g = delta
            if j < L - 1:  # an if, never a pointer ternary
                g = self.dz[j]
            self._hold[GRAD, True](
                ex, self.g_codes[j], scale_at.unsafe_offset(_SCALE_G), g, B, fo, self.turned_rows
            )
            comptime if Self.BLOCKS:
                # A by its columns (the forward read it by rows: its product of this layer is done with the buffer)
                self._hold[FWD, True](
                    ex, self.a_codes[j], scale_at.unsafe_offset(_SCALE_A), acts[j], B, fi, self.turned_rows
                )
            # dW = (A^T . G + alpha W) / B: the float32 launch's arguments (autograd/tape.mojo `_linear_vjp` edge 1:
            # gemm_epi EPI_L2GRAD), the activations read transposed through their strides
            var w = Args()
            w.p0 = acts[j]
            w.p1 = g
            w.p2 = Gr.unsafe_offset(net.w_off(j))
            w.p3 = weights
            w.i0 = fi
            w.i1 = fo
            w.i2 = B
            w.i3 = 1
            w.i4 = fi
            w.i5 = fo
            w.i6 = 1
            w.i8 = fo
            w.i9 = EPI_L2GRAD
            w.f0 = alpha
            w.f1 = Float32(B)
            self._times[FWD, GRAD](
                ex, w.p2, self.a_codes[j], self.g_codes[j], scale_at.unsafe_offset(_SCALE_A), scale_at.unsafe_offset(_SCALE_G),
                fi, fo, B, 1, fi, fo, 1,
            )
            ex.launch[OP_GEMM_EPI_TAIL](w, fi * fo)
            # db = the column sums of G over the rows / B, float32 on the gradient itself (the hand path's
            # OP_COLSUM_DIV words)
            var c = Args()
            c.p0 = g
            c.p1 = Gr.unsafe_offset(net.b_off(j))
            c.i0 = B
            c.i2 = fo
            c.f0 = Float32(B)
            ex.launch[OP_COLSUM_DIV](c, fo)
            if j > 0:
                # the gradient at the layer below's pre-activation: (G . W^T) act'(A_j): the float32 launch's
                # arguments (`_linear_vjp` edge 0: gemm_epi EPI_ACT_BWD), the weights read transposed
                var x = Args()
                x.p0 = g
                x.p1 = weights
                x.p2 = self.dz[j - 1]
                x.p3 = acts[j]
                x.i0 = B
                x.i1 = fi
                x.i2 = fo
                x.i3 = fo
                x.i4 = 1
                x.i5 = 1
                x.i6 = fo
                x.i8 = fi
                x.i9 = EPI_ACT_BWD
                x.i10 = net.act
                comptime if Self.BLOCKS:
                    # G and W by their rows, over the codes the two products before this one read
                    self._hold[GRAD, False](
                        ex, self.g_codes[j], scale_at.unsafe_offset(_SCALE_G), g, B, fo, self.turned_rows
                    )
                    self._hold[FWD, False](
                        ex, self.w_codes[j], scale_at.unsafe_offset(_SCALE_W), weights, fi, fo, self.turned
                    )
                self._times[GRAD, FWD](
                    ex, x.p2, self.g_codes[j], self.w_codes[j], scale_at.unsafe_offset(_SCALE_G), scale_at.unsafe_offset(_SCALE_W),
                    B, fi, fo, fo, 1, 1, fo,
                )
                if net.act != ACT_IDENTITY:
                    # (an identity activation's follower stores the flushed word it loads: no launch)
                    ex.launch[OP_GEMM_EPI_TAIL](x, B * fi)
            j -= 1
