# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FP8 OPERANDS IN THE MULTI-LAYER PERCEPTRON'S LAYER PRODUCTS (lane w951, 2026-12-26; docs/plans/OPEN_WORK_0.9.2.md
section E1c, phase 2): the form `MLPStepFP8` of sequence/mlp_fit.mojo `MLPStep`, which MLPRegressor and MLPClassifier
take with `operand_format='fp8'`. The family, its loop, its loss, its optimizer and its stopping rules are
sequence/mlp_fit.mojo's, unchanged; this file is the three products of a layer and nothing else. The definition of an
FP8 operand, its decode and the product's accumulation are gemm/fp8_cells.mojo's (phase 1); nothing of them is
restated here.

THE SCALING RULE, stated once.
  * WHAT IS PACKED. Three kinds of tensor, each whole, each with ONE power-of-two scale:
      a layer's input activations A (batch rows x inputs; the batch itself for the first layer)   E4M3
      a layer's weights W (inputs x outputs), from the float32 master weights                      E4M3
      the gradient G at a layer's pre-activation (batch rows x outputs)                            E5M2
    A is packed once a forward, G once a backward, W once for the parameters' values (at the first forward after an
    optimizer step; the later chunks of a predict or of a held-out score read the same codes); the same codes and the
    same scale word are then read by every product that takes the tensor, a transposed read being the same codes with
    other strides.
  * THE SCALE OF A TENSOR is `gemm/fp8_cells.mojo` `fp8_scale` of its largest finite magnitude (`fp8_largest`): the
    largest power of two not above that magnitude, divided by the element format's largest power of two (2^8 for
    E4M3, 2^15 for E5M2), never below 2^-127; a tensor of zeros has the scale byte 0. An infinity counts as float32's
    largest finite value, a NaN as nothing. Integer steps on the bits of float32 words; a maximum has no order, so the
    scale is the same word on every vendor's GPU and on the CPU however the tensor is cut into runs.
  * AN ELEMENT is the number divided by that scale, rounded to nearest, ties to even, subnormal elements kept, and
    past the largest finite element that element (saturation): `fp8_pack_word`. So a tensor's largest element keeps
    four significant bits in E4M3 (the mantissas 1, 1.125 .. 1.75; 1.8125 and above is 1.75) and three in E5M2
    (1, 1.25, 1.5, 1.75; 1.875 and above is 1.75); an element 2^-k of the largest still has them until it is
    subnormal (below 2^-14 of the largest's power of two in E4M3, 2^-29 in E5M2).
  * ON A GPU THE PACK AND ITS SCALE STAY ON THE DEVICE: `fp8_pack_enqueue` writes the codes and the scale word into
    the executor's own memory and `fp8_gemm_enqueue` reads them there, enqueued one after the other on the executor's
    queue with no wait and no word brought to the host. The CPU column runs the same cells (gemm/host/fp8_host.mojo).

THE THREE PRODUCTS OF A LAYER (float32 answers; each is ONE launch of phase 1's product, then the family's own float32
follower, `OP_GEMM_EPI_TAIL`, the launch pair the float32 path runs on a host and on its packed routes):
  forward          Z  = A8 . W8                 then  act(Z + b)                      (EPI_BIAS_ACT; softmax its own launch)
  weight gradient  dW = A8^T . G8               then  (dW + alpha W) / rows           (EPI_L2GRAD: W the float32 master)
  input gradient   dA = G8 . W8^T               then  dA act'(A)                      (EPI_ACT_BWD: A the float32 activation)
  intercept gradient: the column mean of G, float32 on the gradient itself (`OP_COLSUM_DIV`): no product, nothing packed.

THE STRAIGHT-THROUGH FORM. The backward is the float32 layer's derivative rule evaluated with packed operands: packing
is treated as the identity (d pack(x) / dx = 1) and nothing is differentiated through a rounding. In each gradient
product BOTH operands are FP8 (the forward's own A8 or W8, and G8); float32 are the products' answers, the L2 term's
weights, the activation derivative's activations, the intercept gradient, the loss and its gradient at the output, the
optimizer's state and step, and the master weights the next step packs again. The same on every column.

THE CONTRACT. (1) Layer by layer: forward_fp8(x) == forward_f32(decode(pack(W)), decode(pack(x))) bit for bit, where
forward_f32 is `linalg.matmul` (the float32 profile's product, mojolearn.identical.gemm.fp32.v1) followed by this
family's intercept and activation bodies; phase 1 proves the product's half (gemm_fp8 == gemm_f32 of the decoded
operands), the followers are the float32 path's own launches. (2) A fit's whole trajectory (every step's weights) is
the same bits on Apple, NVIDIA, AMD and the CPU: the packs are integer arithmetic, the decodes exact, the fold shared.
checks/native_tests/fp8_mlp_check.mojo asserts (1) on the host executor and, built for a GPU column, the device
executor's forward, gradients and two short fits against the host executor's words.
THE FOLD IS THE float32 PROFILE'S (leaves of `contract_partition(k)`, the balanced tree), NOT this family's float32
GEMM (sequence/ops.mojo `gemm_dot`, one chain, or its split-K rule): an FP8 fit is therefore not the float32 fit of
the decoded tensors once an inner extent passes one leaf, and no test says it is.

`fast`: nothing here reads the numeric mode and there is no fast-only branch, route or kernel; a `fast` library runs
this same computation (AGENTS.md "Separate `fast` at the first divergence": there is no divergence), with phase 1's
seams relaxing as they do for every identical body.

UNTANGLED. sequence/mlp_fit.mojo does not import this file: the FP8 model table (sequence/fp8_model_host_dispatch.mojo,
fp8_model_device_dispatch.mojo) instantiates the family's one loop with `MLPStepFP8` in a library unit of its own
(capi/split/unit_fpeightnn.mojo), which the member reaches through sequence/seam_fp8_model.mojo. An edit of this file
or of a phase 1 file rebuilds unit fpeightnn (and, for a phase 1 file, unit fpeight); it rebuilds no float32 unit.

CARE: paid only by a model built with operand_format='fp8'. A training batch of an L-layer net: 2 L packs of the
forward (A and W a layer), L of the backward (G a layer), 3 L - 1 products, their followers and L column means; no
wait, no host read, no executor buffer after the first batch (the code and scale words are taken once a fit at the
batch size and again only if a held-out chunk is larger; a launch names them through views, which own nothing). An
inference chunk: L packs of its activations and L products, and L packs of the weights for the first chunk only. A
predict takes no gradient buffer.

STATE: the executor buffers below, owned by the executor the fit or the predict runs on and freed with it. Serial by
nature: the per-layer driver loops; every launch is one thread a cell, a run or an element."""
# PROVENANCE: ~/mojolearn-evidence/w951/PROVENANCE.md. The element formats, the scale type and the conversion's rounding
# are those of the "OCP Microscaling Formats (MX) Specification", Version 1.0, as gemm/mx_cells.mojo (lane w946) took
# them and gemm/fp8_cells.mojo (lane w950) applies them to a whole tensor; this file calls those functions and restates
# none. The straight-through estimator (the backward of a rounding taken as the identity): Y. Bengio, N. Leonard,
# A. Courville, "Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation",
# arXiv:1308.3432 (2013), by name and for that one statement. The layer's derivative rule is this repository's own
# (sequence/mlp.mojo, after scikit-learn's _multilayer_perceptron.py as that file cites it). No MAX source, MAX
# documentation, MAX quantization, FP8 or training code, or other MAX-licensed material was read.
from autograd.tape import Tape, Tensor
from core.device_lent import device_view
from core.hostptr import u32_ptr
from gemm.fp8_device import fp8_first_count, fp8_gemm_enqueue, fp8_pack_enqueue, fp8_second_count
from gemm.host.fp8_host import fp8_gemm_host_strides, fp8_pack_host_run
from gemm.mx_cells import MX_E4M3, MX_E5M2, MX_MAX_COUNT
from sequence.act_values import ACT_IDENTITY, ACT_SOFTMAX
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.mlp import EPI_ACT_BWD, EPI_BIAS_ACT, EPI_L2GRAD
from sequence.mlp_fit import MLPNet, MLPStep
from sequence.ops import FP, Args, OP_COLSUM_DIV, OP_GEMM_EPI_TAIL, OP_SOFTMAX, dummy_ptr

#: THE ELEMENT FORMATS (module note): the forward's operands (activations, weights) and the backward's gradient operand.
comptime FP8_MLP_FORWARD = MX_E4M3
comptime FP8_MLP_GRADIENT = MX_E5M2

#: the words of a layer in `MLPStepFP8.scales`: its activations', its weights' and its gradient's scale byte
comptime _SCALES = 3
comptime _SCALE_A = 0
comptime _SCALE_W = 1
comptime _SCALE_G = 2


@always_inline
def _code_words(count: Int) -> Int:
    """The float32 words of the executor that hold `count` code bytes."""
    return (count + 3) // 4


def _pack_device[ELEMENT: Int](
    ex: DeviceExec, codes: FP, scale: FP, x: FP, count: Int, first: FP, second: FP, top: FP
) raises:
    """THE pack's launches (gemm/fp8_device.mojo `fp8_pack_enqueue`), enqueued on the executor's queue: the `count`
    float32 words at `x` into the code bytes at `codes`, the tensor's scale byte into the word at `scale`. Every word
    is the executor's own memory, viewed where it lies (core/device_lent.mojo `device_view`); nothing waits and
    nothing comes to the host."""
    var ctx = ex.ctx.copy()
    var codes_view = device_view[DType.uint8](ctx, Int(codes), count)
    var x_view = device_view[DType.uint32](ctx, Int(x), count)
    var scale_view = device_view[DType.uint32](ctx, Int(scale), 1)
    var first_view = device_view[DType.uint32](ctx, Int(first), fp8_first_count(count))
    var second_view = device_view[DType.uint32](ctx, Int(second), fp8_second_count(count))
    var top_view = device_view[DType.uint32](ctx, Int(top), 1)
    fp8_pack_enqueue[ELEMENT](ctx, codes_view, x_view, scale_view, first_view, second_view, top_view, count, True)


def _product_device[KA: Int, KB: Int](
    ex: DeviceExec, c: FP, a: FP, b: FP, a_scale: FP, b_scale: FP, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int,
    b_sp: Int, b_sj: Int,
) raises:
    """THE product's one launch (gemm/fp8_device.mojo `fp8_gemm_enqueue`), enqueued on the executor's queue behind the
    packs that write its operands: C[m x n] float32 words at `c` from the code bytes at `a` and `b`, read through the
    four strides, each scale byte from the device word a pack left."""
    var ctx = ex.ctx.copy()
    var product = device_view[DType.uint32](ctx, Int(c), m * n)
    var left = device_view[DType.uint8](ctx, Int(a), m * k)
    var right = device_view[DType.uint8](ctx, Int(b), k * n)
    var left_scale = device_view[DType.uint32](ctx, Int(a_scale), 1)
    var right_scale = device_view[DType.uint32](ctx, Int(b_scale), 1)
    fp8_gemm_enqueue[KA, KB, DType.uint8, DType.uint8](
        ctx, product, left, right, left_scale, right_scale, m, n, k, a_si, a_sp, b_sp, b_sj
    )


def _pack[E: Exec, //, ELEMENT: Int](
    mut ex: E, codes: FP, scale: FP, x: FP, count: Int, first: FP, second: FP, top: FP
) raises:
    """One tensor packed on this executor's column (THE SCALING RULE): its codes and its one scale word. `first`,
    `second`, `top`: the device pack's level words (not read on the host column)."""
    comptime if E.IS_DEVICE:
        _pack_device[ELEMENT](rebind[DeviceExec](ex), codes, scale, x, count, first, second, top)
    else:
        fp8_pack_host_run[ELEMENT](Int(codes), Int(scale), Int(x), count, True)


def _product[E: Exec, //, KA: Int, KB: Int](
    mut ex: E, c: FP, a: FP, b: FP, a_scale: FP, b_scale: FP, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int, b_sp: Int,
    b_sj: Int,
) raises:
    """One product of packed operands on this executor's column: C[i, j] = sum over p of A[i * a_si + p * a_sp] *
    B[p * b_sp + j * b_sj], the strides the float32 launch of the same product passes. The host column holds its
    scale words itself (the host executor runs every launch before it returns, so the pack's word is final)."""
    comptime if E.IS_DEVICE:
        _product_device[KA, KB](rebind[DeviceExec](ex), c, a, b, a_scale, b_scale, m, n, k, a_si, a_sp, b_sp, b_sj)
    else:
        fp8_gemm_host_strides[KA, KB, DType.uint8, DType.uint8](
            Int(c), Int(a), Int(b), m, n, k, a_si, a_sp, b_sp, b_sj,
            Int(u32_ptr(Int(a_scale)).unsafe_load(0)), Int(u32_ptr(Int(b_scale)).unsafe_load(0)),
        )


struct MLPStepFP8(MLPStep, Movable):
    """The FP8 operand form of a multi-layer perceptron's step (module note). One value a fit or a predict; its
    buffers are the executor's."""
    #: the batch rows the activations' buffers and the pack's level words hold (0: none taken yet)
    var rows: Int
    #: the batch rows the gradients' buffers hold (0: none taken yet, as in every predict)
    var gradient_rows: Int
    #: whether `w_codes` are the codes of the parameters as they are now: set by the forward that packs them, cleared by
    #: a backward (the optimizer's step follows it) and by a new buffer
    var weights_packed: Bool
    #: layer j: the E4M3 codes of its input activations (rows x sizes[j] bytes), of its weights (sizes[j] x
    #: sizes[j + 1] bytes), and the E5M2 codes of the gradient at its pre-activation (gradient_rows x sizes[j + 1] bytes)
    var a_codes: List[FP]
    var w_codes: List[FP]
    var g_codes: List[FP]
    #: layer j below the output layer: the float32 gradient at its pre-activation, gradient_rows x sizes[j + 1]
    var dz: List[FP]
    #: `_SCALES` words a layer: the scale bytes of its three packed tensors
    var scales: FP
    #: the device pack's level words, sized for the largest packed tensor (a host executor takes none)
    var first: FP
    var second: FP
    var top: FP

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

    def _take[E: Exec](mut self, mut ex: E, net: MLPNet, B: Int) raises:
        """The forward's buffers for batches of up to B rows: once a fit at its batch size, again only for a larger
        held-out chunk; once a predict. A tensor past phase 1's bound (a batch's gradients included: the backward's rows
        are never more than its forward's) is refused here, before any launch."""
        if B <= self.rows:
            return
        var L = net.n_layers()
        var largest = 1
        for j in range(L):  # driver-loop: over layers
            var fi = net.sizes[j]
            var fo = net.sizes[j + 1]
            if B > MX_MAX_COUNT // fi or B > MX_MAX_COUNT // fo or fi > MX_MAX_COUNT // fo:
                raise Error("ValueError: mojolearn: operand_format='fp8' packs a layer's weights, a batch's "
                    + "activations and a batch's gradients as whole arrays of at most 2^30 elements each; layer "
                    + String(j) + " has " + String(fi) + " inputs and " + String(fo) + " outputs at " + String(B)
                    + " rows a batch. Use a smaller batch_size, or operand_format='float32'")
            largest = max(largest, max(B * fi, max(B * fo, fi * fo)))
        if self.rows > 0:
            # a larger chunk than the buffers hold: give the old ones back (queued launches that read them still run
            # first: sequence/exec_trait.mojo `free`)
            for j in range(len(self.a_codes)):  # driver-loop: over layers
                ex.free(self.a_codes[j])
                ex.free(self.w_codes[j])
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
            self.a_codes.append(ex.alloc(_code_words(B * fi)))
            self.w_codes.append(ex.alloc(_code_words(fi * fo)))
        self.weights_packed = False
        self.scales = ex.alloc(_SCALES * L)
        comptime if E.IS_DEVICE:
            self.first = ex.alloc(fp8_first_count(largest))
            self.second = ex.alloc(fp8_second_count(largest))
            self.top = ex.alloc(1)
        self.rows = B

    def _take_gradients[E: Exec](mut self, mut ex: E, net: MLPNet, B: Int) raises:
        """The backward's buffers for batches of up to B rows: once a fit, at its first batch (every later one has as
        many rows or fewer). `_take` of the same batch refused what is too large."""
        if B <= self.gradient_rows:
            return
        for j in range(len(self.g_codes)):  # driver-loop: over layers
            ex.free(self.g_codes[j])
        for j in range(len(self.dz)):  # driver-loop: over layers below the output layer
            ex.free(self.dz[j])
        self.g_codes.clear()
        self.dz.clear()
        var L = net.n_layers()
        for j in range(L):  # driver-loop: over layers
            self.g_codes.append(ex.alloc(_code_words(B * net.sizes[j + 1])))
            if j + 1 < L:
                self.dz.append(ex.alloc(B * net.sizes[j + 1]))
        self.gradient_rows = B

    def forward[E: Exec](mut self, mut ex: E, net: MLPNet, P: FP, acts: List[FP], B: Int) raises:
        """acts[0] holds the rows [B, D]; acts[j + 1] <- act(A8_j . W8_j + b_j) (module note, the forward). The
        weights are packed from the float32 parameters P when they have changed since they were last packed (MLPStep:
        P is one block a step value, and only the optimizer's step after a `train_backward` writes it)."""
        self._take(ex, net, B)
        var pack_weights = not self.weights_packed
        self.weights_packed = True
        var L = net.n_layers()
        for j in range(L):  # driver-loop: over layers
            var fi = net.sizes[j]
            var fo = net.sizes[j + 1]
            var act = net.out_act if j == L - 1 else net.act
            var scale_at = self.scales + _SCALES * j
            var weights = P + net.w_off(j)
            if pack_weights:
                _pack[FP8_MLP_FORWARD](
                    ex, self.w_codes[j], scale_at + _SCALE_W, weights, fi * fo, self.first, self.second, self.top
                )
            _pack[FP8_MLP_FORWARD](
                ex, self.a_codes[j], scale_at + _SCALE_A, acts[j], B * fi, self.first, self.second, self.top
            )
            # the float32 launch's arguments (sequence/mlp_fit.mojo `mlp_forward`: gemm_epi EPI_BIAS_ACT), its product
            # taken from the codes: Z into acts[j + 1], then the follower on the stored words
            var a = Args()
            a.p0 = acts[j]
            a.p1 = weights
            a.p2 = acts[j + 1]
            a.p3 = P + net.b_off(j)
            a.i0 = B
            a.i1 = fo
            a.i2 = fi
            a.i3 = fi
            a.i4 = 1
            a.i5 = fo
            a.i6 = 1
            a.i8 = fo
            a.i9 = EPI_BIAS_ACT
            a.i10 = 0 if act == ACT_SOFTMAX else act
            _product[FP8_MLP_FORWARD, FP8_MLP_FORWARD](
                ex, acts[j + 1], self.a_codes[j], self.w_codes[j], scale_at + _SCALE_A, scale_at + _SCALE_W,
                B, fo, fi, fi, 1, fo, 1,
            )
            ex.launch[OP_GEMM_EPI_TAIL](a, B * fo)
            if act == ACT_SOFTMAX:
                # in place, as the float32 forward's softmax launch
                var s = Args()
                s.p0 = acts[j + 1]
                s.p1 = acts[j + 1]
                s.i0 = act
                s.i1 = fo
                ex.launch[OP_SOFTMAX](s, B)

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
        have not changed since (the optimizer's step comes after this)."""
        self._take_gradients(ex, net, B)
        self.weights_packed = False  # the optimizer's step follows
        var L = net.n_layers()
        var j = L - 1
        while j >= 0:  # driver-loop: over layers, the output layer first
            var fi = net.sizes[j]
            var fo = net.sizes[j + 1]
            var scale_at = self.scales + _SCALES * j
            var weights = P + net.w_off(j)
            var g = delta
            if j < L - 1:  # an if, never a pointer ternary
                g = self.dz[j]
            _pack[FP8_MLP_GRADIENT](
                ex, self.g_codes[j], scale_at + _SCALE_G, g, B * fo, self.first, self.second, self.top
            )
            # dW = (A8^T . G8 + alpha W) / B: the float32 launch's arguments (autograd/tape.mojo `_linear_vjp` edge 1:
            # gemm_epi EPI_L2GRAD), the activations read transposed through their strides
            var w = Args()
            w.p0 = acts[j]
            w.p1 = g
            w.p2 = Gr + net.w_off(j)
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
            _product[FP8_MLP_FORWARD, FP8_MLP_GRADIENT](
                ex, w.p2, self.a_codes[j], self.g_codes[j], scale_at + _SCALE_A, scale_at + _SCALE_G,
                fi, fo, B, 1, fi, fo, 1,
            )
            ex.launch[OP_GEMM_EPI_TAIL](w, fi * fo)
            # db = the column sums of G over the rows / B, float32 on the gradient itself (the hand path's
            # OP_COLSUM_DIV words)
            var c = Args()
            c.p0 = g
            c.p1 = Gr + net.b_off(j)
            c.i0 = B
            c.i2 = fo
            c.f0 = Float32(B)
            ex.launch[OP_COLSUM_DIV](c, fo)
            if j > 0:
                # the gradient at the layer below's pre-activation: (G8 . W8^T) act'(A_j): the float32 launch's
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
                _product[FP8_MLP_GRADIENT, FP8_MLP_FORWARD](
                    ex, x.p2, self.g_codes[j], self.w_codes[j], scale_at + _SCALE_G, scale_at + _SCALE_W,
                    B, fi, fo, fo, 1, 1, fo,
                )
                if net.act != ACT_IDENTITY:
                    # (an identity activation's follower stores the flushed word it loads: no launch)
                    ex.launch[OP_GEMM_EPI_TAIL](x, B * fi)
            j -= 1
