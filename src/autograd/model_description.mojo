# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SEQUENTIAL'S DESCRIPTION: its words (the layer, loss, target and output codes), the parsed `ModelSpec` and the two
parsers that validate one (lane w1421: out of autograd/model.mojo, which trains and runs what they describe and hands every name
of this file on). A checkpoint, a weight file or an ONNX writer reads a description without compiling the training loop.

Host work over layers, never over data; no launch. No state."""
# Description version 2 (lane ag-rankn-python, plan AUTOGRAD_RANKN (git history)
# section 5): per-sample input shapes of any rank and the shape layers.
from checks.numerics import ftz, identical_div, identical_sqrt
from autograd.rankn import RN_MAX_RANK, ShapeN
from autograd.rankn_api import rn_dims, rn_resolve, rn_shape
from autograd.model_blocks import (
    LAYER_EMBEDDING, LAYER_LM_HEAD, LAYER_MULTIPLY, block_param_sizes, block_shape, is_block,
)
from autograd.nn_block_kinds import lm_head_tie, nbk_check_tie
from autograd.nn_attention import nn_attention_check_source, nn_attention_is, nn_attention_source
from autograd.nn_conv3d_layers import LAYER_CONV3D  # lane nn-layers-3d: a 3-D segmentation network's output
from autograd.nn_log_softmax import is_nn_log_softmax

# ---------------------------------------------------------------- description
comptime SPEC_VERSION = 1
comptime SPEC_HEADER = 3     # version, input features, layer count
comptime SPEC_RECORD = 4     # ints per layer: code, arg0, arg1, reserved

comptime LAYER_LINEAR = 1        # arg0 output units, arg1 bias (0/1)
comptime LAYER_RELU = 2
comptime LAYER_SIGMOID = 3
comptime LAYER_TANH = 4
comptime LAYER_SOFTMAX = 5
comptime LAYER_LAYER_NORM = 6    # float: epsilon
comptime LAYER_DROPOUT = 7       # float: drop probability
comptime LAYER_RESIDUAL = 8      # arg0: -1 the model input, else an earlier layer's index
# Version 2 only (shape layers; per-sample shapes exclude the batch axis):
comptime LAYER_RESHAPE = 9       # args: the new per-sample dims (one may be -1), 0 pads
comptime LAYER_PERMUTE = 10      # args: a permutation of the per-sample axes, -1 pads
comptime LAYER_FLATTEN = 11      # the per-sample shape becomes one axis
comptime LAYER_CONV2D = 12       # (out_channels, kernel, stride, padding, bias 0/1, groups; 0 = 1); input (C, H, W)
comptime LAYER_MAXPOOL2D = 13    # (kernel, stride); input (C, H, W)
comptime LAYER_AVGPOOL2D = 14    # (kernel, stride); input (C, H, W)
# The 1-D sequence blocks (lane seq-blocks, 2026-11-22): input (C, L).
comptime LAYER_CONV1D = 15       # (out_channels, kernel, stride, padding, bias 0/1, groups; 0 = 1)
comptime LAYER_MAXPOOL1D = 16    # (kernel, stride, padding)
comptime LAYER_AVGPOOL1D = 17    # (kernel, stride, padding)
comptime LAYER_ADAPTIVE_AVGPOOL1D = 18  # (output_size): (C, L) -> (C, output_size), any output_size >= 1
# Branches (the containers' flat form): a layer reads an earlier output, not only the previous one.
comptime LAYER_BRANCH = 19       # (source): the output is source's output (-1 the model input)
comptime LAYER_CONCAT = 20       # (sources..., -2 pads): earlier outputs joined on the sample's first axis
comptime CONCAT_UNUSED = -2

# Version 2: [2, ndim, d0 .. d7 (unused 1), layer count, then per layer
# (code, arg0 .. arg5, 0)]; one float per layer as in version 1.
comptime SPEC2_VERSION = 2
comptime SPEC2_HEADER = 2 + RN_MAX_RANK + 1
comptime SPEC2_RECORD = 8
comptime SPEC2_ARGS = 6
# decisions-fix-1 (2026-11-28): the final record's last word (the description's last word, 0 otherwise) is
# SPEC2_SEG_OUTPUT when the Sequential admits a model ending in a convolution, its (C, *spatial) logits the output:
# compiled with dice or dice_ce, or a UNet builder's model not compiled yet (bindings/sequential_description_pack.mojo
# sequential_native_description writes it). parse_model_v2 reads it only where it refused such a model before.
comptime SPEC2_SEG_OUTPUT = 1

comptime LOSS_MSE = 0
comptime LOSS_CROSS_ENTROPY = 1
comptime LOSS_BCE_WITH_LOGITS = 2
comptime LOSS_HUBER = 3
# lm_head (lane neural-blocks-3-lm): the mean next-token cross-entropy of a model ending in lm_head(vocab);
# y is the (N, tokens) int32 token ids (target code 0: the ids are the classes, no labels sort); the fit
# stops before the head and runs the fused head and loss (autograd/lm_head_v2_graph.mojo), no logits
comptime LOSS_TOKEN_CROSS_ENTROPY = 4
# nn-losses begin: elementwise losses of autograd/nn_losses.mojo and autograd/loss_ops.mojo, one
# Tape.loss_reduced node each. The loss word of the fit's integer words is code + 256 * reduction
# (REDUCTION_MEAN 0, REDUCTION_SUM 1, REDUCTION_BATCHMEAN 2); FitConfig decodes it once per fit.
comptime LOSS_L1 = 5             # torch.nn.L1Loss
comptime LOSS_SMOOTH_L1 = 6      # torch.nn.SmoothL1Loss(beta): the loss scalar is beta
comptime LOSS_NLL = 7            # torch.nn.NLLLoss on log-probabilities, class-code targets (one-hot on the executor)
comptime LOSS_KL_DIV = 8         # torch.nn.KLDivLoss on log-probabilities, dense targets
#: LOSS_KL_DIV's scalar word when the target holds log-probabilities too, log_target=True (lane w1369; 1 otherwise).
#: LOSS_CROSS_ENTROPY's is 1, or -label_smoothing
comptime KL_LOG_TARGET = Float32(2)
comptime LOSS_WORD_REDUCTION = 256
# nn-losses end
# nn-losses-2 begin: torch.nn.CTCLoss on (T, C) log-probabilities per sample (autograd/nn_ctc.mojo); the loss scalar
# word is the blank index, or -1 - blank with zero_infinity (nn_ctc.ctc_blank_word); targets (N, S) labels plus the
# fit's target lengths, packed once per fit into (N, 2 + S) rows [input length, target length, labels]
comptime LOSS_CTC = 9
# nn-losses-2 end
# nn-unet-2 begin: the segmentation losses of autograd/nn_seg_losses.mojo (MONAI's DiceLoss and DiceCELoss) on the
# (C, *spatial) logits of a model ending in a convolution (model_seg_output), dense mask targets of the output's
# shape (TARGET_DENSE). Codes above LOSS_CTC: check_fit admits them inside its range test, and the batch loss
# reaches them at the end of model_loss's code chain, so no older loss makes a new compare per batch.
comptime LOSS_DICE = 10
comptime LOSS_DICE_CE = 11
# nn-unet-2 end
# lane p090n-optim begin: torch.nn.BCELoss, PoissonNLLLoss, SoftMarginLoss, MultiLabelSoftMarginLoss and
# HingeEmbeddingLoss, elementwise kinds of autograd/nn_losses2.mojo on dense targets of the output's shape. They are
# reached at the end of model_loss's code chain, past dice and dice_ce. The loss scalar word: PoissonNLLLoss's
# variant (0: log_input, 1: not, 2: log_input and full, 3: full), HingeEmbeddingLoss's margin, 1 for the others.
comptime LOSS_BCE = 12
comptime LOSS_POISSON_NLL = 13
comptime LOSS_SOFT_MARGIN = 14
comptime LOSS_MULTILABEL_SOFT_MARGIN = 15
comptime LOSS_HINGE_EMBEDDING = 16
comptime LOSS_LAST = LOSS_HINGE_EMBEDDING
# lane p090n-optim end
# lane p090n-loss2: torch.nn.MultiMarginLoss is LOSS_MULTI_MARGIN (17, autograd/nn_losses3.mojo), past LOSS_LAST (the
# last ELEMENTWISE code); check_fit and model_loss reach it inside their out-of-range branches, so no older loss makes
# a new compare. The masked cross_entropy / nll (LOSS_CE_IGNORE, LOSS_NLL_IGNORE) are internal codes a fit sets
# once, after check_fit, when its labels held compile's ignore_index.

comptime TARGET_DENSE = 0        # Y is (N, out) float32
comptime TARGET_CODES = 1        # Y is N int32 class codes; one-hot built on the executor
comptime TARGET_CODE_VALUES = 2  # Y is N int32 codes; the (N, 1) target is the codes as floats

comptime OUT_RAW = 0
comptime OUT_SOFTMAX = 1
comptime OUT_SIGMOID = 2
comptime OUT_PROBA2 = 3          # one output: sigmoid p, written as the (N, 2) [1 - p, p]
comptime OUT_ARGMAX = 4          # the row argmax of the raw outputs, N float32 class codes
comptime OUT_THRESHOLD = 5       # one output: sigmoid p > 0.5, N float32 class codes (0/1)
# lane small-fixes-1 (2026-11-28): a model ending in a convolution over (C, *spatial) samples: the channel of the
# largest logit at each of the S pixels, N * S int32 labels (medimage.predict_labels)
comptime OUT_SEG_ARGMAX = 6
# lane p090n-bytelm (2026-12-01): a model ending in lm_head over (length, features) samples: the greedy next token of
# each row, the vocabulary id of the largest logit at the row's last position (or at its given length), N int32 ids
# (Sequential.next_tokens)
comptime OUT_NEXT_TOKEN = 7
# lane fp16-infer-1 (2026-11-29): added to any transform above, the same transform under fp16 autocast
# (Sequential.predict(X, dtype="float16") and its siblings, lane fp16-infer-2); model_predict tests it on its refusal
# path only
comptime OUT_AUTOCAST_F16 = 256

# Row indices travel as float32 words (the shuffle and the gather), exact
# below 2^24; the parameter counter of the initialisation is an Int32 slot.
comptime MODEL_MAX_ROWS = 16777216
comptime MODEL_MAX_PARAMS = 2147483647


struct ModelSpec(Copyable, Movable):
    """A parsed model description: per layer its code, integer arguments,
    float argument, input and output widths and parameter offset (-1 when it
    has none). Parameters are one flat float32 vector: a Linear layer's
    weight (in, out) row-major, then its bias (out); a LayerNorm's weight
    (width), then its bias (width); layers in order."""
    var n_inputs: Int
    var kinds: List[Int]
    var arg0: List[Int]
    var arg1: List[Int]
    var farg: List[Float32]
    var in_width: List[Int]
    var out_width: List[Int]
    var param_off: List[Int]
    var n_params: Int
    #: 1 or 2 (SPEC2_VERSION: the per-sample shapes below are set)
    var version: Int
    #: version 2: the per-sample input shape, each layer's per-sample input
    #: and output shapes, and SPEC2_ARGS integer arguments per layer
    var sample: ShapeN
    var in_shape: List[ShapeN]
    var out_shape: List[ShapeN]
    var xargs: List[Int]
    #: how many layers may draw random numbers (Dropout, whatever its p, and the attention layers): the streams one
    #: training step takes, counted once, at the parse. THE STREAM of such a layer at step s is s times this count plus
    #: the layer's ORDER among them, never its place among all the layers (lane w1131; lane w1133's rule for a captured
    #: program, autograd/program_replay_metadata.mojo): a layer that draws nothing, added, removed or fused, moves no mask
    var draws: Int

    def __init__(out self):
        self.draws = 0
        self.n_inputs = 0
        self.kinds = List[Int]()
        self.arg0 = List[Int]()
        self.arg1 = List[Int]()
        self.farg = List[Float32]()
        self.in_width = List[Int]()
        self.out_width = List[Int]()
        self.param_off = List[Int]()
        self.n_params = 0
        self.version = SPEC_VERSION
        self.sample = ShapeN.matrix(1, 1)
        self.in_shape = List[ShapeN]()
        self.out_shape = List[ShapeN]()
        self.xargs = List[Int]()

    def n_layers(self) -> Int:
        return len(self.kinds)

    def out_features(self) -> Int:
        return self.out_width[len(self.out_width) - 1]

    def has_dropout(self) -> Bool:
        for i in range(len(self.kinds)):  # driver-loop: over layers
            if self.kinds[i] == LAYER_DROPOUT and self.farg[i] > Float32(0):
                return True
        return False

    def draw_order(self, i: Int) -> Int:
        """How many layers before layer `i` may draw random numbers: layer i's order among them (`draws`; i the layer
        count: their number). Asked when a description is parsed or a plan is made, never in a step."""
        var count = 0
        for j in range(i):  # driver-loop: over layers (description metadata)
            if self.kinds[j] == LAYER_DROPOUT or nn_attention_is(self.kinds[j]):
                count += 1
        return count


def _layer_name(i: Int) -> String:
    return "model: layer " + String(i)


#: the refusal of a description none of whose layers holds a parameter (both description versions), wherever parameters
#: are trained, saved or loaded; Sequential.configure says it too (sequence/sequential_member.mojo)
comptime MODEL_NO_PARAMETERS = (
    "model: add at least one Linear layer, or another layer with trained parameters: this model holds none, so there "
    + "is nothing to fit (forward(X) answers its output)"
)


def parse_model(prog: List[Int], ptab: List[Float32], bare: Bool = False) raises -> ModelSpec:
    """Validate a description and compute its widths and parameter offsets. `bare` (lane w716a): the caller only runs
    the model forward, so one without any parameter is admitted (n_params 0), as torch's nn.Sequential(nn.ReLU())
    runs; every other caller refuses it (MODEL_NO_PARAMETERS).

    prog = [version, input features, layer count, then per layer
    (code, arg0, arg1, 0)]; ptab = one float per layer (LayerNorm epsilon,
    Dropout probability, 0 otherwise). Raises with a message naming the
    first offending layer.
    """
    var s = ModelSpec()
    if len(prog) < SPEC_HEADER:
        raise Error("model: the description is empty")
    if prog[0] == SPEC2_VERSION:
        return parse_model_v2(prog, ptab, bare)
    if prog[0] != SPEC_VERSION:
        raise Error("model: unknown description version " + String(prog[0]))
    var d = prog[1]
    var n = prog[2]
    if d < 1:
        raise Error("model: the input needs at least one feature")
    if n < 1:
        raise Error("model: add at least one layer")
    if len(prog) != SPEC_HEADER + SPEC_RECORD * n:
        raise Error("model: the description holds " + String(len(prog)) + " integers, "
                    + String(SPEC_HEADER + SPEC_RECORD * n) + " expected for " + String(n) + " layers")
    if len(ptab) != n:
        raise Error("model: the float table holds " + String(len(ptab)) + " values, one per layer ("
                    + String(n) + ") expected")
    s.n_inputs = d
    var width = d
    var off = 0
    for i in range(n):  # driver-loop: over layers
        var base = SPEC_HEADER + SPEC_RECORD * i
        var k = prog[base]
        var a0 = prog[base + 1]
        var a1 = prog[base + 2]
        var f = ptab[i]
        var p_off = -1
        s.in_width.append(width)
        if k == LAYER_LINEAR:
            if a0 < 1 or a0 >= MODEL_MAX_ROWS:
                raise Error(_layer_name(i) + " (Linear): output units must be between 1 and 2^24 - 1")
            if a1 != 0 and a1 != 1:
                raise Error(_layer_name(i) + " (Linear): bias must be 0 or 1")
            p_off = off
            off += width * a0 + (a0 if a1 == 1 else 0)
            width = a0
        elif k == LAYER_RELU or k == LAYER_SIGMOID or k == LAYER_TANH or k == LAYER_SOFTMAX:
            pass
        elif k == LAYER_LAYER_NORM:
            if not (f > Float32(0)):
                raise Error(_layer_name(i) + " (LayerNorm): epsilon must be positive")
            p_off = off
            off += 2 * width
        elif k == LAYER_DROPOUT:
            if not (f >= Float32(0) and f < Float32(1)):
                raise Error(_layer_name(i) + " (Dropout): the drop probability must be in [0, 1)")
        elif k == LAYER_RESIDUAL:
            if a0 < -1 or a0 >= i:
                raise Error(_layer_name(i) + " (Residual): the source must be -1 (the model input) "
                            + "or the index of an earlier layer")
            var w_from = d if a0 == -1 else s.out_width[a0]
            if w_from != width:
                raise Error(_layer_name(i) + " (Residual): adds a width-" + String(w_from)
                            + " tensor to a width-" + String(width) + " tensor")
        else:
            raise Error(_layer_name(i) + ": unknown layer code " + String(k))
        if off > MODEL_MAX_PARAMS:
            raise Error("model: more than 2^31 - 1 parameters")
        s.kinds.append(k)
        s.arg0.append(a0)
        s.arg1.append(a1)
        s.farg.append(f)
        s.out_width.append(width)
        s.param_off.append(p_off)
    # a model is admitted when some layer of it holds parameters (as torch's nn.Sequential(nn.LayerNorm(d)) trains):
    # the refusal is for a model of activations alone (lane w716: the parameter count says it; a flag set by the
    # layer kinds someone had listed refused every other kind that holds parameters)
    if off == 0 and not bare:
        raise Error(MODEL_NO_PARAMETERS)
    s.n_params = off
    s.draws = s.draw_order(n)
    return s^


def _arg(prog: List[Int], base: Int, k: Int) -> Int:
    return prog[base + 1 + k]


def ln_bare(spec: ModelSpec, i: Int) -> Bool:
    """Whether layer norm record i holds no bias (lane w1369: a transformer layer with bias=False)."""
    return spec.version == SPEC2_VERSION and spec.arg0[i] == 1


# lane w640 (S3, PyTorch's dilation on Sequential.conv1d / conv2d): the sixth argument of a conv1d / conv2d record
# is groups | (dilation - 1) << CONV_DILATION_SHIFT (the transposed 3-D convolution's own packing,
# autograd/sequential_admit.mojo, puts groups above dilation); a record written before dilation (dilation 1) has
# nothing above the groups, so its words, and the model's bits, are unchanged. Read once per layer at parse and at
# each layer's launch (never per element).
comptime CONV_DILATION_SHIFT = 21
comptime CONV_GROUPS_MASK = (1 << CONV_DILATION_SHIFT) - 1


def conv_word_groups(word: Int) -> Int:
    """The channel groups of a conv1d / conv2d record's sixth argument (0, the encoding before groups, read as 1)."""
    return max(1, word & CONV_GROUPS_MASK)


def conv_word_dilation(word: Int) -> Int:
    """The tap spacing of a conv1d / conv2d record's sixth argument (1 when nothing is above the groups)."""
    return 1 + (word >> CONV_DILATION_SHIFT)


def conv_groups(spec: ModelSpec, i: Int) -> Int:
    """Layer i's (a Conv2d) channel groups: its sixth argument, 0 (the
    encoding before groups) read as 1."""
    return conv_word_groups(spec.xargs[SPEC2_ARGS * i + 5])


def conv_dilation(spec: ModelSpec, i: Int) -> Int:
    """Layer i's (a Conv1d / Conv2d) spacing between kernel taps (PyTorch's dilation)."""
    return conv_word_dilation(spec.xargs[SPEC2_ARGS * i + 5])


def conv_in_per_group(spec: ModelSpec, i: Int) -> Int:
    """Layer i's (a Conv2d) input channels per group: the weight's
    second dimension."""
    return spec.in_shape[i].d[0] // conv_groups(spec, i)


@always_inline
def model_fan_in_bound(fan_in: Int) -> Float32:
    """PyTorch's default bound of nn.Linear's and the convolutions' weight AND bias, 1 / sqrt(fan_in)
    (reset_parameters: kaiming_uniform_(weight, a=sqrt(5)) is U(+-sqrt(6 / ((1 + 5) fan_in))) = U(+-1 / sqrt(fan_in)),
    the bias U(+-1 / sqrt(fan_in)); torch/nn/modules/linear.py:117-128, conv.py:182-195), pinned float32 operations.
    Lane w640 (S5): was Glorot's sqrt(6 / (fan_in + fan_out)). Once per layer at initialisation."""
    return ftz(identical_div(Float32(1), ftz(identical_sqrt(Float32(fan_in)))))


def model_class_count(k: Int, outputs: Int, target: Int) raises -> Int:
    """The refusals of a fit's class count `k` (-2: a NaN label) against the model's outputs; the count. Once per fit."""
    if k == -2:
        raise Error("mojolearn: y contains a NaN label; NaN is not a class")
    if target == 1 and k != outputs:
        raise Error("the labels have " + String(k) + " classes but the model has " + String(outputs) + " outputs")
    if target == 2 and (k != 2 or outputs != 1):
        raise Error("bce_with_logits needs two classes and a model with one output")
    return k


def model_seg_output(kind: Int, shape: ShapeN) -> Bool:
    """True for a model output that is a convolution's (C, *spatial) logits: the final layer is a conv1d or conv2d
    (a segmentation network's 1 x 1 output convolution) and its sample has a channel axis and spatial axes."""
    # nn-layers-3d: conv3d last, so a conv2d or conv1d output does the same two compares as before
    return (kind == LAYER_CONV2D or kind == LAYER_CONV1D or kind == LAYER_CONV3D) and shape.ndim >= 2


def _seg_output_admitted(prog: List[Int], kind: Int, shape: ShapeN) -> Bool:
    """parse_model_v2's refusal paths only (decisions-fix-1): True for a final convolution's (C, *spatial) output
    whose description admits it (its last word SPEC2_SEG_OUTPUT)."""
    return model_seg_output(kind, shape) and prog[len(prog) - 1] == SPEC2_SEG_OUTPUT


def parse_model_v2(prog: List[Int], ptab: List[Float32], bare: Bool = False) raises -> ModelSpec:
    """Validate a version-2 description (SPEC2_*): the per-sample input
    shape, then the layers with their per-sample shapes, widths (the last
    axis) and parameter offsets. A Linear layer acts on the last axis; the
    model's output must be one vector per sample. `bare` as `parse_model`'s."""
    var s = ModelSpec()
    s.version = SPEC2_VERSION
    if len(prog) < SPEC2_HEADER:
        raise Error("model: the description is empty")
    var nd = prog[1]
    if nd < 1 or nd > RN_MAX_RANK - 1:
        raise Error("model: the input shape takes 1 to " + String(RN_MAX_RANK - 1) + " dimensions")
    var idims = List[Int](capacity=nd)
    for k in range(nd):  # small-loop(nd: the input rank, at most 7): description parsing, no data
        idims.append(prog[2 + k])
    var cur = rn_shape(idims, "model: input shape")
    var n = prog[SPEC2_HEADER - 1]
    if n < 1:
        raise Error("model: add at least one layer")
    if len(prog) != SPEC2_HEADER + SPEC2_RECORD * n:
        raise Error("model: the description holds " + String(len(prog)) + " integers, "
                    + String(SPEC2_HEADER + SPEC2_RECORD * n) + " expected for " + String(n) + " layers")
    if len(ptab) != n:
        raise Error("model: the float table holds " + String(len(ptab)) + " values, one per layer ("
                    + String(n) + ") expected")
    s.sample = cur
    s.n_inputs = cur.count()
    if s.n_inputs >= MODEL_MAX_ROWS:
        raise Error("model: the input holds more than 2^24 - 1 values per sample")
    var off = 0
    for i in range(n):  # driver-loop: over layers
        var base = SPEC2_HEADER + SPEC2_RECORD * i
        var k = prog[base]
        var a0 = _arg(prog, base, 0)
        var a1 = _arg(prog, base, 1)
        var f = ptab[i]
        var p_off = -1
        var width = cur.cols()
        s.in_width.append(width)
        s.in_shape.append(cur)
        var nxt = cur
        if k == LAYER_LINEAR:
            if a0 < 1 or a0 >= MODEL_MAX_ROWS:
                raise Error(_layer_name(i) + " (Linear): output units must be between 1 and 2^24 - 1")
            if a1 != 0 and a1 != 1:
                raise Error(_layer_name(i) + " (Linear): bias must be 0 or 1")
            p_off = off
            off += width * a0 + (a0 if a1 == 1 else 0)
            var ld = rn_dims(cur)
            ld[cur.ndim - 1] = a0
            nxt = rn_shape(ld, _layer_name(i) + " (Linear)")
        elif k == LAYER_RELU or k == LAYER_SIGMOID or k == LAYER_TANH or k == LAYER_SOFTMAX:
            pass
        elif k == LAYER_LAYER_NORM:
            if not (f > Float32(0)):
                raise Error(_layer_name(i) + " (LayerNorm): epsilon must be positive")
            if a0 != 0 and a0 != 1:
                raise Error(_layer_name(i) + " (LayerNorm): the bias flag must be 0 or 1")
            p_off = off
            off += width if a0 == 1 else 2 * width  # lane w1369: a0 1 is bias=False (a transformer layer's)
        elif k == LAYER_DROPOUT:
            if not (f >= Float32(0) and f < Float32(1)):
                raise Error(_layer_name(i) + " (Dropout): the drop probability must be in [0, 1)")
        elif k == LAYER_RESIDUAL:
            if a0 < -1 or a0 >= i:
                raise Error(_layer_name(i) + " (Residual): the source must be -1 (the model input) "
                            + "or the index of an earlier layer")
            var from_shape = s.sample if a0 == -1 else s.out_shape[a0]
            if not from_shape.same(cur):
                raise Error(_layer_name(i) + " (Residual): adds tensors of different shapes")
        elif k == LAYER_RESHAPE:
            var rd = List[Int]()
            for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): description parsing, no data
                var v = _arg(prog, base, j)
                if v == 0:
                    break
                rd.append(v)
            if len(rd) < 1:
                raise Error(_layer_name(i) + " (Reshape): give the new shape")
            nxt = rn_resolve(cur, rd, _layer_name(i) + " (Reshape)")
        elif k == LAYER_PERMUTE:
            var seen = List[Bool](length=cur.ndim, fill=False)
            var pd = List[Int](capacity=cur.ndim)
            for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): description parsing, no data
                var v = _arg(prog, base, j)
                if j < cur.ndim:
                    if v < 0 or v >= cur.ndim or seen[v]:
                        raise Error(_layer_name(i) + " (Permute): the axes must list each of the "
                                    + String(cur.ndim) + " sample axes once")
                    seen[v] = True
                    pd.append(cur.d[v])
                elif v != -1:
                    raise Error(_layer_name(i) + " (Permute): the axes must list each of the "
                                + String(cur.ndim) + " sample axes once")
            nxt = rn_shape(pd, _layer_name(i) + " (Permute)")
        elif k == LAYER_FLATTEN:
            var fd = List[Int]()
            fd.append(cur.count())
            nxt = rn_shape(fd, _layer_name(i) + " (Flatten)")
        elif k == LAYER_CONV2D or k == LAYER_MAXPOOL2D or k == LAYER_AVGPOOL2D:
            if cur.ndim != 3:
                raise Error(_layer_name(i) + ": convolution and pooling take a (channels, height, width) input")
            var c = cur.d[0]
            var h = cur.d[1]
            var w = cur.d[2]
            var ch: Int
            var ks: Int
            var st: Int
            var pad: Int
            # the window's extent: dilation (kernel_size - 1) + 1 (PyTorch's Conv2d output size); a pool's is its
            # kernel_size
            var span: Int
            if k == LAYER_CONV2D:
                ch = a0
                ks = a1
                st = _arg(prog, base, 2)
                pad = _arg(prog, base, 3)
                var bias = _arg(prog, base, 4)
                var groups = conv_word_groups(_arg(prog, base, 5))
                var dil = conv_word_dilation(_arg(prog, base, 5))
                if ch < 1 or ks < 1 or st < 1 or pad < 0 or (bias != 0 and bias != 1) or _arg(prog, base, 5) < 0:
                    raise Error(_layer_name(i) + " (Conv2d): out_channels, kernel_size, stride and dilation must "
                                + "be positive, padding >= 0 and bias 0 or 1")
                if c % groups != 0 or ch % groups != 0:
                    raise Error(_layer_name(i) + " (Conv2d): groups must divide the input channels and "
                                + "out_channels")
                p_off = off
                off += ch * (c // groups) * ks * ks + (ch if bias == 1 else 0)
                span = dil * (ks - 1) + 1
            else:
                ch = c
                ks = a0
                st = a1
                pad = 0
                if ks < 1 or st < 1:
                    raise Error(_layer_name(i) + " (pooling): kernel_size and stride must be positive")
                span = ks
            var oh = (h + 2 * pad - span) // st + 1
            var ow = (w + 2 * pad - span) // st + 1
            if h + 2 * pad < span or w + 2 * pad < span or oh < 1 or ow < 1:
                raise Error(_layer_name(i) + ": the kernel is larger than the (padded) input")
            var cd = List[Int]()
            cd.append(ch)
            cd.append(oh)
            cd.append(ow)
            nxt = rn_shape(cd, _layer_name(i))
        elif k == LAYER_CONV1D or k == LAYER_MAXPOOL1D or k == LAYER_AVGPOOL1D or k == LAYER_ADAPTIVE_AVGPOOL1D:
            if cur.ndim != 2:
                raise Error(_layer_name(i) + ": 1-D convolution and pooling take a (channels, length) input")
            var c = cur.d[0]
            var length = cur.d[1]
            var ch = c
            var ol: Int
            if k == LAYER_ADAPTIVE_AVGPOOL1D:
                if a0 < 1:
                    raise Error(_layer_name(i) + " (AdaptiveAvgPool1d): output_size must be positive")
                ol = a0
            else:
                var ks: Int
                var st: Int
                var pad = _arg(prog, base, 2)
                # the window's extent (conv2d's note above)
                var span: Int
                if k == LAYER_CONV1D:
                    ch = a0
                    ks = a1
                    st = pad
                    pad = _arg(prog, base, 3)
                    var bias = _arg(prog, base, 4)
                    var groups = conv_word_groups(_arg(prog, base, 5))
                    var dil = conv_word_dilation(_arg(prog, base, 5))
                    if (ch < 1 or ks < 1 or st < 1 or pad < 0 or (bias != 0 and bias != 1)
                            or _arg(prog, base, 5) < 0):
                        raise Error(_layer_name(i) + " (Conv1d): out_channels, kernel_size, stride and dilation "
                                    + "must be positive, padding >= 0 and bias 0 or 1")
                    if c % groups != 0 or ch % groups != 0:
                        raise Error(_layer_name(i) + " (Conv1d): groups must divide the input channels and "
                                    + "out_channels")
                    p_off = off
                    off += ch * (c // groups) * ks + (ch if bias == 1 else 0)
                    span = dil * (ks - 1) + 1
                else:
                    ks = a0
                    st = a1
                    if ks < 1 or st < 1 or pad < 0 or 2 * pad > ks:
                        raise Error(_layer_name(i) + " (pooling): kernel_size and stride must be positive and "
                                    + "padding between 0 and kernel_size / 2")
                    span = ks
                if length + 2 * pad < span:
                    raise Error(_layer_name(i) + ": the kernel is longer than the (padded) input")
                ol = (length + 2 * pad - span) // st + 1
            var cd = List[Int]()
            cd.append(ch)
            cd.append(ol)
            nxt = rn_shape(cd, _layer_name(i))
        elif k == LAYER_BRANCH:
            if a0 < -1 or a0 >= i:
                raise Error(_layer_name(i) + " (Branch): the source must be -1 (the model input) "
                            + "or the index of an earlier layer")
            nxt = s.sample if a0 == -1 else s.out_shape[a0]
        elif k == LAYER_CONCAT:
            # lane neural-blocks-2: the float argument is the sample axis to join on (0, the channels, by
            # default; the last axis joins the features of (length, features) samples, e.g. Mamba's
            # [u | delta | B | C])
            var cax = Int(f)
            var count = 0
            var total = 0
            var first = cur
            for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): description parsing, no data
                var v = _arg(prog, base, j)
                if v == CONCAT_UNUSED:
                    continue
                if v < -1 or v >= i:
                    raise Error(_layer_name(i) + " (Concat): each source must be -1 (the model input) "
                                + "or the index of an earlier layer")
                var sj = s.sample if v == -1 else s.out_shape[v]
                if count == 0:
                    first = sj
                elif sj.ndim != first.ndim:
                    raise Error(_layer_name(i) + " (Concat): the sources have different ranks")
                else:
                    for q in range(sj.ndim):  # small-loop(ndim: the sample rank, at most 7): shape metadata, no data
                        if q != cax and sj.d[q] != first.d[q]:
                            raise Error(_layer_name(i) + " (Concat): the sources differ outside the joined axis")
                if cax < 0 or cax >= sj.ndim:
                    raise Error(_layer_name(i) + " (Concat): axis must be a sample axis")
                total += sj.d[cax]
                count += 1
            if count < 1:
                raise Error(_layer_name(i) + " (Concat): give at least one source")
            var jd = rn_dims(first)
            jd[cax] = total
            nxt = rn_shape(jd, _layer_name(i) + " (Concat)")
        elif is_block(k):
            # lane neural-blocks: autograd/model_blocks.mojo validates the block and sizes its parameters
            var la = List[Int](capacity=SPEC2_ARGS)
            for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): description parsing, no data
                la.append(_arg(prog, base, j))
            if k == LAYER_MULTIPLY:
                if a0 < -1 or a0 >= i:
                    raise Error(_layer_name(i) + " (Multiply): the source must be -1 (the model input) "
                                + "or the index of an earlier layer")
                var src_shape = s.sample if a0 == -1 else s.out_shape[a0]
                if not src_shape.same(cur):
                    raise Error(_layer_name(i) + " (Multiply): multiplies tensors of different shapes")
            # nn-attention begin
            if nn_attention_is(k):
                var nsrc = nn_attention_source(k, la, 0)
                var nshape = cur
                if nsrc == -1:
                    nshape = s.sample
                elif nsrc >= 0 and nsrc < i:
                    nshape = s.out_shape[nsrc]
                nn_attention_check_source(k, la, 0, i, cur, s.sample, nshape, _layer_name(i))
            # nn-attention end
            nxt = block_shape(k, la, 0, f, cur, _layer_name(i))
            # p090n-blocks: a tied head names an earlier embedding of (vocab, features) (tested on lm_head only)
            if k == LAYER_LM_HEAD and lm_head_tie(la, 0) >= 0:
                nbk_check_tie(s.kinds, s.xargs, lm_head_tie(la, 0), i, la[0], cur.cols(), LAYER_EMBEDDING,
                              _layer_name(i))
            var sizes = block_param_sizes(k, la, 0, cur)
            if len(sizes) > 0:
                p_off = off
                for j in range(len(sizes)):  # small-loop(at most four parameter tensors): description parsing
                    off += sizes[j]
        else:
            raise Error(_layer_name(i) + ": unknown layer code " + String(k))
        if nxt.ndim > RN_MAX_RANK - 1:
            raise Error(_layer_name(i) + ": a sample has at most " + String(RN_MAX_RANK - 1) + " dimensions")
        if off > MODEL_MAX_PARAMS:
            raise Error("model: more than 2^31 - 1 parameters")
        s.kinds.append(k)
        s.arg0.append(a0)
        s.arg1.append(a1)
        for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): description parsing, no data
            s.xargs.append(_arg(prog, base, j))
        s.farg.append(f)
        s.out_shape.append(nxt)
        s.out_width.append(nxt.cols())
        s.param_off.append(p_off)
        cur = nxt
    # lane w716: a model is admitted when some layer of it holds parameters, whichever kind it is (`parse_model`). A
    # flag named Linear, LayerNorm, lm_head and the transposed convolutions only, so torch's
    # nn.Sequential(nn.Conv3d(1, 1, 2), nn.Flatten()), a GRU, an attention or a normalization alone was refused here.
    # A convolution's (C, *spatial) output without flatten is refused below, in the output's words
    if off == 0 and not bare:
        raise Error(MODEL_NO_PARAMETERS)
    # lm_head (lane neural-blocks-3-lm): a final lm_head gives every position's logits, (length, vocab) per
    # sample; the outputs are that sample flat (n_samples, length * vocab), in the layer's row-major order
    var head_last = s.kinds[len(s.kinds) - 1] == LAYER_LM_HEAD
    # nn-losses-2 begin: a final log_softmax may give a sequence of log-probabilities per sample, (length, classes)
    # for the ctc loss, flat like lm_head's; check_fit refuses every other loss on such an output
    if is_nn_log_softmax(s.kinds[len(s.kinds) - 1]):
        head_last = True
    # nn-losses-2 end
    if head_last:
        s.out_width[len(s.out_width) - 1] = cur.count()
    elif cur.ndim != 1:
        # nn-unet-2: a final convolution's (C, *spatial) logits are the output, that sample flat (n_samples,
        # C * S) in the layer's row-major order, like lm_head's: the dice losses' input (model_seg_dims). Tested
        # only on this refusal's path, so a model with a vector output does the same work as before.
        # decisions-fix-1: admitted only where the description says so (SPEC2_SEG_OUTPUT: compiled with dice or
        # dice_ce, or a UNet builder's model not compiled yet); every other model is refused here, at every call
        # that parses it, as before UNet.
        if not _seg_output_admitted(prog, s.kinds[len(s.kinds) - 1], cur):
            raise Error("model: the output must be one vector per sample; add flatten() before the last "
                        + "linear layer")
        s.out_width[len(s.out_width) - 1] = cur.count()
    s.n_params = off
    s.draws = s.draw_order(s.n_layers())
    return s^
