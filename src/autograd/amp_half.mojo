# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MIXED PRECISION ON THE HALF-PRECISION KERNELS (lane mixed-precision2, 2026-12-07): the speed and the memory of
`Sequential.compile(autocast='bfloat16' | 'float16')` on a GPU of a `fast` build (NVIDIA and AMD: the matrix-units
column, gemm/fast_matrix_units.mojo GEMM_FAST_MATRIX_UNITS).

THE FIRST LANE (autograd/amp.mojo) gave autocast's NUMBERS: values rounded to the dtype, held in float32 words, on the
float32 kernels; no speed or memory gain. This module puts a Linear inside the autocast region on the half-precision
product (`linalg.matmul` over bfloat16 / float16 operands, float32 accumulation: the matrix unit's half instruction,
the kernel gemm/fast_bf16_resident.mojo calls) with its operands STORED in 16 bits on the device:

  - WEIGHTS: the float32 master weights (the parameter block P) stay as they are; every half Linear reads a 16-bit
    image of its weight, made ONCE per optimizer step (`amp_half_refresh`: one narrow launch a half Linear, after the
    step and at the fit's start), never per layer call: a forward, a validation forward and a gradient-accumulation
    micro-batch all read the step's image.
  - ACTIVATIONS: a Linear (with the ReLU after it fused in, exact on half values) whose output feeds the next half
    Linear and nothing else stores that output as a 16-bit image (`out_half`): HALF the words of the float32 tensor,
    kept on the tape for the backward. Its consumer reads the image as its product operand directly. A Linear whose
    output feeds anything else writes float32 words holding the rounded values (`out_half` False: what autocast's
    other ops read, as the first lane's plan has them). A Linear whose input is float32 (the batch, a float32
    layer's output) narrows it once into a 16-bit image (autocast's cast of the input), which its backward reads.
  - GRADIENTS: float32 (the tape's gradient buffers, the float32 master gradient Gr). The backward's products read
    16-bit operands: dZ (the upstream gradient, the ReLU mask applied, rounded to the dtype: autograd keeps a half
    tensor's gradient in its dtype) in a per-fit scratch, the input image and the weight image. dW = X^T dZ and
    dX = dZ W^T accumulate in float32 on the matrix unit and are rounded to the dtype (the half tensors' gradients),
    then the tape accumulates them in float32; db is the float32 column sum of dZ, rounded.

THE ROUNDINGS (the reference's): a Linear's output is half(x_h . w_h + b_h) with float32 accumulation, rounded once
(torch's addmm on a half tensor: the bias is the product's beta term inside the one rounding). The dtype conversions
are autograd/amp_ops.mojo's (`amp_round_bits`): round to nearest even; bfloat16 keeps float32's exponent range;
float16 overflows to infinity (a GradScaler sees it). The product's float32 accumulation order is the vendor
kernel's: `fast` promises no bits.

WHERE IT RUNS. `AMP_HALF_KERNELS`: a GPU executor of a build with the matrix-units route, unless the A/B arm
`-D MOJOLEARN_NN_FAST_AMP_HALF_OFF` asks for the first lane's float32-word path (the B arm of the owed A/B: epoch time
and peak memory; docs/apple-fast/EXPERIMENTS.md row owed). Elsewhere (the host column, Apple, an identical build:
which refuses autocast anyway) the first lane's path runs, unchanged. Nothing here is compiled into a float32 fit:
the forward reaches it only under `comptime if T.AMP` (autograd/model.mojo).

THE PLAN (`AmpHalfPlan`, built once a fit by autograd/model.mojo `_amp_half_plan_build` from the description: no
data): which Linears run here, which fuse the ReLU after them, which store a half output and read a half input, the
weight images' offsets, and three per-fit scratch buffers: the float32 product of a half-stored output (the epilogue
reads it and writes the image; one buffer for every layer: the launches are ordered on the executor's one queue), the
dZ image and the transposed input image of the backward (the same: one each, reused layer after layer).

COST PER HALF LINEAR. Forward: 0 or 1 narrow (a float32 input), the product, the epilogue (bias, ReLU, rounding,
store): 2 or 3 launches, against the first lane's 5 to 6 (three casts, the product, a rounding). Backward: dZ, db
(with a bias), the input transpose (`linalg.matmul` has no transpose_a), dW, its rounding, dX and (a float32 input) its
rounding: 5 to 7 launches over 16-bit operands. Per optimizer step: one narrow a half Linear. No allocation after a
fit's setup except the tape's own slots (reused step after step), no read back, no lookup: the plan is read through
one pointer.
"""
from std.sys.compile import is_defined
from std.memory import bitcast
from layout import TileTensor
from layout.tile_layout import row_major
from linalg.matmul import matmul
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer  # amp-fix: a training session's resident AMP buffers (AmpSession)

from sequence.exec_trait import Exec
from sequence.exec_device import DeviceExec
from sequence.ops import FP, Args, dummy_ptr
from autograd.tape import Tape, Tensor
from autograd.amp_ops import AMP_OFF, AMP_FLOAT16, AMP_BFLOAT16, OP_AMP_ROUND, amp_round_bits
from gemm.fast_matrix_units import GEMM_FAST_MATRIX_UNITS
from checks.kernel_matrix import COLUMN_AMD, TARGET_COLUMN

comptime _AMP_HALF_OFF_DEFINED = is_defined["MOJOLEARN_NN_FAST_AMP_HALF_OFF"]()

#: The half-precision kernels inside autocast: a GPU executor of a build with the matrix-units route (NVIDIA, AMD,
#: `fast`), unless the B arm asks for the first lane's float32-word path. Read with `E.IS_DEVICE`.
comptime AMP_HALF_KERNELS = GEMM_FAST_MATRIX_UNITS and not _AMP_HALF_OFF_DEFINED

#: The bfloat16 half product is not built on the AMD column: MAX 26.7's `linalg.matmul` over bfloat16 operands
#: instantiates a gemv whose dot (`llvm.amdgcn.fdot2.f32.bf16`) the gfx942 back end cannot select (the compiler
#: aborts: "Cannot select: intrinsic %llvm.amdgcn.fdot2.f32.bf16", release build cpc1-0019, 2026-12-16). Until
#: Modular's kernel builds there, autocast='bfloat16' on AMD takes the first lane's path (autograd/amp.mojo: the
#: same rounded values in float32 words on the float32 kernels); float16 keeps the half kernels.
comptime AMP_HALF_BF16 = TARGET_COLUMN != COLUMN_AMD


@always_inline
def amp_half_kind_here(kind: Int) -> Bool:
    """True when autocast dtype `kind` runs on the half kernels of this build (AMP_HALF_BF16)."""
    comptime if AMP_HALF_BF16:
        return kind != AMP_OFF
    else:
        return kind != AMP_OFF and kind != AMP_BFLOAT16

#: the custom tape tag of a half Linear (beside autograd/amp.mojo AMP_ROUND_TAG 0x414D50)
comptime AMP_HALF_TAG = 0x414D51

#: saved.i4's bits (the node's form)
comptime AMP_HALF_BIAS = 1
comptime AMP_HALF_RELU = 2
comptime AMP_HALF_OUT = 4      # the output is a 16-bit image
comptime AMP_HALF_IN = 8       # the input is a 16-bit image (a half producer's output)
comptime AMP_HALF_XGRAD = 16   # the input wants a gradient

#: a weight image starts on a 256-byte boundary (128 halves): the matrix unit's operand loads are aligned
comptime AMP_HALF_ALIGN = 128

comptime _TPB = 256
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _U16P = MutPointer[UInt16, MutAnyOrigin]


@always_inline
def amp_half_bits(v: Float32, kind: Int) -> UInt16:
    """The 16-bit encoding of v rounded to autocast's dtype `kind` (amp_round_bits' rounding)."""
    var r = amp_round_bits(bitcast[DType.uint32](v), kind)
    if kind == AMP_BFLOAT16:
        return UInt16(r >> UInt32(16))
    # r holds a binary16 value exactly: its conversion is exact
    return bitcast[DType.uint16](bitcast[DType.float32](r).cast[DType.float16]())


@always_inline
def amp_half_value(b: UInt16, kind: Int) -> Float32:
    """The float32 value of 16-bit encoding b of dtype `kind` (exact)."""
    if kind == AMP_BFLOAT16:
        return bitcast[DType.float32](UInt32(b) << UInt32(16))
    return bitcast[DType.float16](b).cast[DType.float32]()


@always_inline
def amp_halves_words(halves: Int) -> Int:
    """float32 words holding `halves` 16-bit values (at least one)."""
    return max((halves + 1) // 2, 1)


# ---------------------------------------------------------------- the kernels (one element a thread)
def _amp_narrow_kernel(dst: _U16P, src: _F32P, count: Int64, kind: Int64):
    """dst[i] = the 16-bit encoding of src[i] rounded to the dtype."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    dst.unsafe_store(i, amp_half_bits(src.unsafe_load(i), Int(kind)))


def _amp_epilogue_kernel(dst16: _U16P, dst32: _F32P, c: _F32P, bias: _F32P, n: Int64, count: Int64, kind: Int64,
                         flags: Int64):
    """The product's follower: v = c[i] (+ the bias rounded to the dtype), ReLU, rounded once to the dtype, stored as
    a 16-bit image (AMP_HALF_OUT) or as its float32 value. c may be dst32 (read before the store)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    var k = Int(kind)
    var f = Int(flags)
    var v = c.unsafe_load(i)
    if (f & AMP_HALF_BIAS) != 0:
        v = v + amp_half_value(amp_half_bits(bias.unsafe_load(i % Int(n)), k), k)
    if (f & AMP_HALF_RELU) != 0 and v < Float32(0.0):
        v = Float32(0.0)
    var b = amp_half_bits(v, k)
    if (f & AMP_HALF_OUT) != 0:
        dst16.unsafe_store(i, b)
    else:
        dst32.unsafe_store(i, amp_half_value(b, k))


def _amp_dz_kernel(dz: _U16P, up: _F32P, y16: _U16P, y32: _F32P, count: Int64, kind: Int64, flags: Int64):
    """dz[i] = the upstream gradient, zero where the fused ReLU's output is not positive (torch's threshold_backward),
    rounded to the dtype (a half tensor's gradient), as a 16-bit image."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    var k = Int(kind)
    var f = Int(flags)
    var g = up.unsafe_load(i)
    if (f & AMP_HALF_RELU) != 0:
        var y = amp_half_value(y16.unsafe_load(i), k) if (f & AMP_HALF_OUT) != 0 else y32.unsafe_load(i)
        if not (y > Float32(0.0)):
            g = Float32(0.0)
    dz.unsafe_store(i, amp_half_bits(g, k))


def _amp_colsum_kernel(db: _F32P, dz: _U16P, rows: Int64, n: Int64, kind: Int64):
    """db[j] = the float32 sum of dZ's column j (rows ascending), rounded to the dtype: the bias gradient. One thread
    a column (adjacent threads read adjacent words)."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j >= Int(n):
        return
    var k = Int(kind)
    var s = Float32(0.0)
    for r in range(Int(rows)):  # the column's fold, one thread a column
        s = s + amp_half_value(dz.unsafe_load(r * Int(n) + j), k)
    db.unsafe_store(j, amp_half_value(amp_half_bits(s, k), k))


def _amp_transpose_kernel(dst: _U16P, src: _U16P, rows: Int64, cols: Int64):
    """dst (cols x rows) = src (rows x cols) transposed, 16-bit words, one destination word a thread (data movement:
    `linalg.matmul` has no transpose_a)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var r_n = Int(rows)
    if t >= r_n * Int(cols):
        return
    var c = t // r_n
    var r = t - c * r_n
    dst.unsafe_store(t, src.unsafe_load(r * Int(cols) + c))


# ---------------------------------------------------------------- the launches (a GPU executor only)
@always_inline
def _u16(p: FP) -> _U16P:
    return _U16P(unsafe_from_address=Int(p))


@always_inline
def _f32(p: FP) -> _F32P:
    return _F32P(unsafe_from_address=Int(p))


@always_inline
def _blocks(count: Int) -> Int:
    return max((count + _TPB - 1) // _TPB, 1)


def _amp_narrow(ex: DeviceExec, dst: FP, src: FP, count: Int, kind: Int) raises:
    ex.ctx.enqueue_function[_amp_narrow_kernel](
        _u16(dst), _f32(src), Int64(count), Int64(kind),
        grid_dim=(_blocks(count), 1, 1), block_dim=(_TPB, 1, 1),
    )


def _amp_half_product_t[D: DType](ex: DeviceExec, c: FP, a: FP, b: FP, m: Int, n: Int, k: Int,
                                  b_transposed: Bool) raises:
    """C (m x n, float32, dense, overwritten) = A (m x k, 16-bit row-major) . B (k x n row-major, or n x k when
    `b_transposed`), float32 accumulation on the matrix unit: one asynchronous launch (fast_bf16_resident's call)."""
    var pc = _f32(c)
    var pa = _u16(a).bitcast[Scalar[D]]()
    var pb = _u16(b).bitcast[Scalar[D]]()
    var tc = TileTensor(ptr=pc, layout=row_major(m, n))
    var ta = TileTensor(ptr=pa, layout=row_major(m, k))
    if b_transposed:
        var tbt = TileTensor(ptr=pb, layout=row_major(n, k))
        matmul[transpose_b=True, target="gpu"](tc, ta, tbt, ex.ctx)
    else:
        var tb = TileTensor(ptr=pb, layout=row_major(k, n))
        matmul[transpose_b=False, target="gpu"](tc, ta, tb, ex.ctx)


def _amp_half_product(ex: DeviceExec, kind: Int, c: FP, a: FP, b: FP, m: Int, n: Int, k: Int,
                      b_transposed: Bool) raises:
    comptime if AMP_HALF_BF16:
        if kind == AMP_BFLOAT16:
            _amp_half_product_t[DType.bfloat16](ex, c, a, b, m, n, k, b_transposed)
            return
    else:
        if kind == AMP_BFLOAT16:
            raise Error("autocast='bfloat16' has no half-precision product on this GPU column")
    _amp_half_product_t[DType.float16](ex, c, a, b, m, n, k, b_transposed)


# ---------------------------------------------------------------- the plan
struct AmpHalfPlan(Movable):
    """One fit's half-precision plan (module note): per layer of the description, whether it is a half Linear
    (`use`), fuses the ReLU after it, stores a 16-bit output, reads a 16-bit input; its weight image's offset (in
    halves) and its parameter offset and widths; the weight images and the three scratch buffers. `on` False: no
    layer runs here (the first lane's path runs every Linear)."""

    var on: Bool
    var kind: Int
    var use: List[Bool]
    var relu: List[Bool]
    var out_half: List[Bool]
    var in_half: List[Bool]
    var img_off: List[Int]
    var param_off: List[Int]
    var fi: List[Int]
    var fo: List[Int]
    var images: FP
    var c32: FP
    var c32_n: Int
    var dz: FP
    var dz_n: Int
    var xt: FP
    var xt_n: Int
    # amp-fix: the buffers are a device training session's (AmpSession), kept by the session: close frees nothing
    var borrowed: Bool
    # care-neural (2026-12-08): the AmpSession whose kept per-layer lists this plan holds (0: none; lent by swap,
    # given back by amp_half_close) and the weight images' halves (the first buffer's need)
    var session: Int
    var img_n: Int

    def __init__(out self):
        self.on = False
        self.kind = AMP_OFF
        self.use = List[Bool]()
        self.relu = List[Bool]()
        self.out_half = List[Bool]()
        self.in_half = List[Bool]()
        self.img_off = List[Int]()
        self.param_off = List[Int]()
        self.fi = List[Int]()
        self.fo = List[Int]()
        self.images = dummy_ptr()
        self.c32 = dummy_ptr()
        self.c32_n = 0
        self.dz = dummy_ptr()
        self.dz_n = 0
        self.xt = dummy_ptr()
        self.xt_n = 0
        self.borrowed = False
        self.session = 0
        self.img_n = 0

    def address(mut self) -> Int:
        """The plan's address for the topology and the tape node (0 when off). The plan is a local of the fit's
        frame that never moves while the fit runs."""
        if not self.on:
            return 0
        return Int(MutPointer(to=self))


comptime _PlanRef = MutPointer[AmpHalfPlan, MutUntrackedOrigin]


struct AmpSession(Movable):
    """amp-fix (2026-12-08): THE AMP PART OF A DEVICE TRAINING SESSION. Sequential's train_step (loss_and_grads,
    apply_gradients, evaluate) on a GPU keeps the parameters and the optimizer buffers on the device between calls
    (sequence/model_train_session_device.mojo); before amp-fix every such call of a model compiled with autocast or
    the scaler also uploaded the scaler's cell (11 words), allocated the half plan's weight images and three scratch
    buffers, narrowed the images, then read the cell back and freed it all: once a STEP. Now the session keeps them:
    the fifth session word (autograd/model.mojo SESSION_A) is the address of one of these, made EMPTY when the store
    opens the session (no device memory: a session of a model without autocast or the scaler places nothing and its
    steps never read it), its buffers placed by the first step that needs them (the form the other four session
    buffers have: placed once, kept, freed with the session after the store's synchronize), the cell filled once from
    the training state (`live`) and read back lazily, when the session settles (the store's STEP_PART_SETTLE writes
    the scaler's words into the training state). `fresh`: the weight images are the session's parameters narrowed (no
    optimizer step since the last narrow), so a step after evaluate or loss_and_grads narrows nothing. A step that
    needs a bigger buffer (a larger batch than every step before) replaces that buffer, once. Steps of one session run
    one at a time (the store pins the session), so nothing here locks."""

    var cell: List[DeviceBuffer[DType.float32]]
    var cell_n: Int
    var live: Bool
    var bufs: List[DeviceBuffer[DType.float32]]
    var sizes: List[Int]
    var fresh: Bool
    # lane core-asks (item 4): the float32 words the session's device buffers hold now (cell + the four plan buffers),
    # kept where they are placed or grown, so the store counts them against its byte cap (sequence/
    # model_train_session_device.mojo `model_train_session_unpin`: one Int read a step)
    var words: Int
    # care-neural (2026-12-08): the half plan's per-layer host lists, built by the session's first AMP step and kept
    # (lent to each step's AmpHalfPlan by swap, given back by amp_half_close), with the key they were built for:
    # the autocast kind, the description's layer stop and the batch rows. The description itself does not change
    # within a session (compile settles the session first). `plan_ok` False: none kept, or out with a step that
    # raised before giving it back (the next step builds it again).
    var plan_ok: Bool
    var plan_kind: Int
    var plan_stop: Int
    var plan_rows: Int
    var k_use: List[Bool]
    var k_relu: List[Bool]
    var k_out_half: List[Bool]
    var k_in_half: List[Bool]
    var k_img_off: List[Int]
    var k_param_off: List[Int]
    var k_fi: List[Int]
    var k_fo: List[Int]
    var k_img_n: Int
    var k_c32_n: Int
    var k_dz_n: Int
    var k_xt_n: Int

    def __init__(out self):
        self.cell = List[DeviceBuffer[DType.float32]]()
        self.cell_n = 0
        self.live = False
        self.bufs = List[DeviceBuffer[DType.float32]]()
        self.sizes = List[Int]()
        self.fresh = False
        self.words = 0
        self.plan_ok = False
        self.plan_kind = AMP_OFF
        self.plan_stop = -1
        self.plan_rows = -1
        self.k_use = List[Bool]()
        self.k_relu = List[Bool]()
        self.k_out_half = List[Bool]()
        self.k_in_half = List[Bool]()
        self.k_img_off = List[Int]()
        self.k_param_off = List[Int]()
        self.k_fi = List[Int]()
        self.k_fo = List[Int]()
        self.k_img_n = 0
        self.k_c32_n = 0
        self.k_dz_n = 0
        self.k_xt_n = 0


def amp_session_words(session: Int) -> Int:
    """lane core-asks (item 4): the float32 words an AmpSession's device buffers hold (0: no session). Non-raising."""
    if session == 0:
        return 0
    return MutPointer[AmpSession, MutUntrackedOrigin](unsafe_from_address=session)[].words


comptime AmpSessionRef = MutPointer[AmpSession, MutUntrackedOrigin]


def amp_session_cell[E: Exec](mut ex: E, session: Int, words: Int) raises -> FP:
    """The session's resident scaler cell of `words` float32 words (autograd/amp.mojo amp_cell_words), placed by the
    first scaled step (not `live` until the caller fills it). Only a device executor holds a session."""
    comptime if E.IS_DEVICE:
        var s = AmpSessionRef(unsafe_from_address=session)
        if len(s[].cell) == 0 or s[].cell_n < words:
            # never again in one session: compile (another group count) settles the session first
            s[].cell.clear()
            s[].cell.append(rebind[DeviceExec](ex).ctx.enqueue_create_buffer[DType.float32](words))
            s[].words += words - s[].cell_n  # lane core-asks (item 4): the store's byte count
            s[].cell_n = words
            s[].live = False
        return FP(unsafe_from_address=Int(s[].cell[0].unsafe_ptr()))
    else:
        raise Error("model fit: a training session's mixed-precision state lives on a device")


def _amp_session_place[E: Exec](mut ex: E, session: Int, words: List[Int]) raises:
    """The session's four half-plan buffers (images, c32, dz, xt) holding at least `words` float32 words each,
    placed or grown (a grown image buffer is not `fresh`)."""
    comptime if E.IS_DEVICE:
        var s = AmpSessionRef(unsafe_from_address=session)
        if len(s[].bufs) == 0:
            for k in range(4):  # small-loop(the plan's four buffers, once a session)
                s[].bufs.append(rebind[DeviceExec](ex).ctx.enqueue_create_buffer[DType.float32](words[k]))
                s[].sizes.append(words[k])
                s[].words += words[k]  # lane core-asks (item 4)
            s[].fresh = False
            return
        for k in range(4):  # small-loop(the plan's four buffers): a compare each a step
            if s[].sizes[k] < words[k]:
                s[].bufs[k] = rebind[DeviceExec](ex).ctx.enqueue_create_buffer[DType.float32](words[k])
                s[].words += words[k] - s[].sizes[k]  # lane core-asks (item 4)
                s[].sizes[k] = words[k]
                if k == 0:
                    s[].fresh = False


def amp_half_open[E: Exec](
    mut plan: AmpHalfPlan, mut ex: E, kind: Int, var use: List[Bool], var relu: List[Bool],
    var out_half: List[Bool], var in_half: List[Bool], var param_off: List[Int], var fi: List[Int],
    var fo: List[Int], out_cells: Int, half_out_cells: Int, in_cells: Int, session: Int = 0,
) raises:
    """Take the description's plan (autograd/model.mojo `_amp_half_plan_build`) and allocate, once a fit, the weight
    images and the scratch: `out_cells` the largest half Linear output of a batch (dZ), `half_out_cells` the largest
    16-bit-stored one (the float32 product before its epilogue), `in_cells` the largest input (its transpose). A
    no-op (plan off) without the half kernels, without autocast or without a half Linear. amp-fix: `session` (a
    device training session's AmpSession address, 0 for every fit) keeps the four buffers between steps (placed by
    its first step, borrowed after: amp_half_close frees nothing)."""
    comptime if E.IS_DEVICE and AMP_HALF_KERNELS:
        if not amp_half_kind_here(kind):
            return
        var some = False
        for i in range(len(use)):  # driver-loop: over layers (the plan, once a fit)
            some = some or use[i]
        if not some:
            return
        var off = 0
        var img_off = List[Int](length=len(use), fill=-1)
        for i in range(len(use)):  # driver-loop: over layers (the weight images' layout, once a fit)
            if use[i]:
                img_off[i] = off
                off += ((fi[i] * fo[i] + AMP_HALF_ALIGN - 1) // AMP_HALF_ALIGN) * AMP_HALF_ALIGN
        plan.kind = kind
        plan.use = use^
        plan.relu = relu^
        plan.out_half = out_half^
        plan.in_half = in_half^
        plan.img_off = img_off^
        plan.param_off = param_off^
        plan.fi = fi^
        plan.fo = fo^
        plan.c32_n = half_out_cells
        plan.dz_n = out_cells
        plan.xt_n = in_cells
        plan.img_n = off
        if session != 0:
            # care-neural: the lists go back to the session at amp_half_close (kept for the next step)
            plan.session = session
        _amp_half_buffers(plan, ex, session)


def _amp_half_buffers[E: Exec](mut plan: AmpHalfPlan, mut ex: E, session: Int) raises:
    """The plan's weight images and three scratch buffers for its sizes (`img_n`, `c32_n`, `dz_n`, `xt_n`): the
    session's (placed once, grown for a larger step) or the fit's own."""
    comptime if E.IS_DEVICE and AMP_HALF_KERNELS:
        var words: List[Int] = [amp_halves_words(plan.img_n), max(plan.c32_n, 1), amp_halves_words(plan.dz_n),
                                amp_halves_words(plan.xt_n)]
        if session != 0:
            # amp-fix: the session's buffers (AmpSession), placed once and kept between steps
            _amp_session_place(ex, session, words)
            var s = AmpSessionRef(unsafe_from_address=session)
            plan.images = FP(unsafe_from_address=Int(s[].bufs[0].unsafe_ptr()))
            plan.c32 = FP(unsafe_from_address=Int(s[].bufs[1].unsafe_ptr()))
            plan.dz = FP(unsafe_from_address=Int(s[].bufs[2].unsafe_ptr()))
            plan.xt = FP(unsafe_from_address=Int(s[].bufs[3].unsafe_ptr()))
            plan.borrowed = True
        else:
            plan.images = ex.alloc(words[0])
            plan.c32 = ex.alloc(words[1])
            plan.dz = ex.alloc(words[2])
            plan.xt = ex.alloc(words[3])
        plan.on = True


def amp_half_open_kept[E: Exec](mut plan: AmpHalfPlan, mut ex: E, session: Int, kind: Int, stop: Int,
                                rows: Int) raises -> Bool:
    """care-neural (2026-12-08): a device training session's step takes the half plan its session kept (the per-layer
    lists of an earlier step with the same autocast kind, layer stop and batch rows), lent by swap: no list is built
    and no description walk runs (was eight lists and the O(layers^2) reader walk every train_step). False: nothing
    kept for this key, the caller builds the plan (amp_half_open, which keeps it at amp_half_close)."""
    comptime if E.IS_DEVICE and AMP_HALF_KERNELS:
        if session == 0 or not amp_half_kind_here(kind):
            return False
        var s = AmpSessionRef(unsafe_from_address=session)
        if not s[].plan_ok or s[].plan_kind != kind or s[].plan_stop != stop or s[].plan_rows != rows:
            return False
        s[].plan_ok = False  # out with this step until amp_half_close gives it back
        plan.kind = kind
        swap(plan.use, s[].k_use)
        swap(plan.relu, s[].k_relu)
        swap(plan.out_half, s[].k_out_half)
        swap(plan.in_half, s[].k_in_half)
        swap(plan.img_off, s[].k_img_off)
        swap(plan.param_off, s[].k_param_off)
        swap(plan.fi, s[].k_fi)
        swap(plan.fo, s[].k_fo)
        plan.img_n = s[].k_img_n
        plan.c32_n = s[].k_c32_n
        plan.dz_n = s[].k_dz_n
        plan.xt_n = s[].k_xt_n
        plan.session = session
        _amp_half_buffers(plan, ex, session)
        return True
    else:
        return False


def amp_half_plan_key(session: Int, kind: Int, stop: Int, rows: Int):
    """care-neural: the key of the plan a session step just built (kept by amp_half_close for the next step)."""
    if session == 0:
        return
    var s = AmpSessionRef(unsafe_from_address=session)
    # reread (2026-12-08): the lists the session holds are an earlier key's until amp_half_close gives this step's
    # back; a step that raises before its close, or whose plan stayed off (no half Linear: close keeps nothing), must
    # not leave the old lists marked kept under the new key
    s[].plan_ok = False
    s[].plan_kind = kind
    s[].plan_stop = stop
    s[].plan_rows = rows


def amp_half_close[E: Exec](mut plan: AmpHalfPlan, mut ex: E) raises:
    """Return the plan's buffers (after the fit's last sync); a session's stay with the session (amp-fix), and its
    per-layer lists go back to the session for the next step (care-neural)."""
    if not plan.on:
        return
    if plan.session != 0:
        var s = AmpSessionRef(unsafe_from_address=plan.session)
        swap(plan.use, s[].k_use)
        swap(plan.relu, s[].k_relu)
        swap(plan.out_half, s[].k_out_half)
        swap(plan.in_half, s[].k_in_half)
        swap(plan.img_off, s[].k_img_off)
        swap(plan.param_off, s[].k_param_off)
        swap(plan.fi, s[].k_fi)
        swap(plan.fo, s[].k_fo)
        s[].k_img_n = plan.img_n
        s[].k_c32_n = plan.c32_n
        s[].k_dz_n = plan.dz_n
        s[].k_xt_n = plan.xt_n
        s[].plan_ok = True
        plan.session = 0
    if not plan.borrowed:
        ex.free(plan.images)
        ex.free(plan.c32)
        ex.free(plan.dz)
        ex.free(plan.xt)
    plan.on = False


def amp_half_refresh[E: Exec](plan: AmpHalfPlan, mut ex: E, P: FP) raises:
    """The weight images from the float32 master weights P: one narrow launch a half Linear. Called at the fit's
    start and after each optimizer step, never per layer call."""
    comptime if E.IS_DEVICE and AMP_HALF_KERNELS:
        if not plan.on:
            return
        for i in range(len(plan.use)):  # driver-loop: over layers (once an optimizer step)
            if plan.use[i]:
                _amp_narrow(rebind[DeviceExec](ex), plan.images + plan.img_off[i] // 2, P + plan.param_off[i],
                            plan.fi[i] * plan.fo[i], plan.kind)


@always_inline
def amp_half_takes(plan_addr: Int, i: Int) -> Bool:
    """Layer i runs as a half Linear (0: no plan)."""
    if plan_addr == 0:
        return False
    return _PlanRef(unsafe_from_address=plan_addr)[].use[i]


@always_inline
def amp_half_fuses(plan_addr: Int, i: Int) -> Bool:
    """Half Linear i took the ReLU layer i + 1 into its node."""
    return _PlanRef(unsafe_from_address=plan_addr)[].relu[i]


# ---------------------------------------------------------------- the node
def amp_half_linear[E: Exec](
    mut tape: Tape, mut ex: E, plan_addr: Int, i: Int, x: Tensor, w: Tensor, bias: Optional[Tensor],
) raises -> Tensor:
    """Half Linear i of the plan (fused ReLU included) on x: the (rows, fo) output, a 16-bit image or float32 words
    of the rounded values (module note), recorded as one AMP_HALF_TAG node over [x, w(, b)]."""
    comptime if E.IS_DEVICE and AMP_HALF_KERNELS:
        var plan = _PlanRef(unsafe_from_address=plan_addr)
        var kind = plan[].kind
        var fi = plan[].fi[i]
        var fo = plan[].fo[i]
        var rows = tape.rows(x)
        if tape.cols(x) != fi:
            raise Error("model fit: autocast: Linear layer " + String(i) + " reads " + String(tape.cols(x))
                        + " features, its weight takes " + String(fi))
        if rows * fo > plan[].dz_n or rows * fi > plan[].xt_n:
            raise Error("model fit: autocast: a batch of " + String(rows) + " rows exceeds the fit's half scratch")
        var flags = 0
        var xv = tape.value_of(ex, x)
        var ximg = xv
        if plan[].in_half[i]:
            flags |= AMP_HALF_IN
        else:
            # autocast's cast of a float32 input, kept for the backward's dW
            ximg = tape.reserve(ex, amp_halves_words(rows * fi))
            _amp_narrow(rebind[DeviceExec](ex), ximg, xv, rows * fi, kind)
        if tape.requires_grad(x):
            flags |= AMP_HALF_XGRAD
        if plan[].relu[i]:
            flags |= AMP_HALF_RELU
        var cells = rows * fo
        var y = dummy_ptr()
        var c = dummy_ptr()
        if plan[].out_half[i]:
            if cells > plan[].c32_n:
                raise Error("model fit: autocast: a batch of " + String(rows) + " rows exceeds the fit's half scratch")
            flags |= AMP_HALF_OUT
            y = tape.reserve(ex, amp_halves_words(cells))
            c = plan[].c32
        else:
            y = tape.reserve(ex, cells)
            c = y
        var wimg = plan[].images + plan[].img_off[i] // 2
        _amp_half_product(rebind[DeviceExec](ex), kind, c, ximg, wimg, rows, fo, fi, False)
        var bp = dummy_ptr()
        var inputs: List[Tensor] = [x, w]
        if bias:
            var b = bias.value()
            bp = tape.value_of(ex, b)
            flags |= AMP_HALF_BIAS
            inputs.append(b)
        rebind[DeviceExec](ex).ctx.enqueue_function[_amp_epilogue_kernel](
            _u16(y), _f32(y), _f32(c), _f32(bp), Int64(fo), Int64(cells), Int64(kind), Int64(flags),
            grid_dim=(_blocks(cells), 1, 1), block_dim=(_TPB, 1, 1),
        )
        var saved = Args()
        saved.p0 = ximg
        saved.p1 = wimg
        saved.p2 = plan[].dz
        saved.p3 = plan[].xt
        saved.i0 = rows
        saved.i1 = fi
        saved.i2 = fo
        saved.i3 = kind
        saved.i4 = flags
        return tape.custom(ex, inputs, y, rows, fo, AMP_HALF_TAG, saved)
    else:
        raise Error("model fit: autocast: the half-precision kernels are not in this build")


def _amp_round_in_place[E: Exec](mut ex: E, p: FP, n: Int, kind: Int) raises:
    var a = Args()
    a.p0 = p
    a.p1 = p
    a.i0 = kind
    ex.launch[OP_AMP_ROUND](a, n)


def amp_half_backward[E: Exec](
    mut ex: E, saved: Args, output: FP, upstream: FP, gradients: List[FP],
) raises:
    """The VJP of a half Linear node (module note): every destination overwritten (dX only when x wants it)."""
    comptime if E.IS_DEVICE and AMP_HALF_KERNELS:
        var rows = saved.i0
        var fi = saved.i1
        var fo = saved.i2
        var kind = saved.i3
        var flags = saved.i4
        var dz = saved.p2
        var cells = rows * fo
        rebind[DeviceExec](ex).ctx.enqueue_function[_amp_dz_kernel](
            _u16(dz), _f32(upstream), _u16(output), _f32(output), Int64(cells), Int64(kind), Int64(flags),
            grid_dim=(_blocks(cells), 1, 1), block_dim=(_TPB, 1, 1),
        )
        if (flags & AMP_HALF_BIAS) != 0:
            rebind[DeviceExec](ex).ctx.enqueue_function[_amp_colsum_kernel](
                _f32(gradients[2]), _u16(dz), Int64(rows), Int64(fo), Int64(kind),
                grid_dim=(_blocks(fo), 1, 1), block_dim=(_TPB, 1, 1),
            )
        # dW (fi x fo) = X^T dZ: the input image transposed into the scratch, then one product
        rebind[DeviceExec](ex).ctx.enqueue_function[_amp_transpose_kernel](
            _u16(saved.p3), _u16(saved.p0), Int64(rows), Int64(fi),
            grid_dim=(_blocks(rows * fi), 1, 1), block_dim=(_TPB, 1, 1),
        )
        _amp_half_product(rebind[DeviceExec](ex), kind, gradients[1], saved.p3, dz, fi, fo, rows, False)
        _amp_round_in_place(ex, gradients[1], fi * fo, kind)
        if (flags & AMP_HALF_XGRAD) != 0:
            # dX (rows x fi) = dZ W^T: the weight image is (fi x fo), read transposed
            _amp_half_product(rebind[DeviceExec](ex), kind, gradients[0], dz, saved.p1, rows, fi, fo, True)
            if (flags & AMP_HALF_IN) == 0:
                # a float32 input's cast: its gradient is the half gradient (a half producer rounds its own)
                _amp_round_in_place(ex, gradients[0], rows * fi, kind)
    else:
        raise Error("model fit: autocast: the half-precision kernels are not in this build")
