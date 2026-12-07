# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CNN LAYERS' STATE AND THEIR FORWARD / BACKWARD, IN CORE (lane nn-cnn, 2026-12-07; C_LIBRARY_NN_SURFACE.md 2.2,
family 64 kinds 0-11). The work the Python doors do over Python fields, moved into typed Mojo values: the layer's
configuration, its learned arrays, the saved input of the last forward, the gradients of the last backward, the
winners / mask / running statistics, and the calls of the x_cnn image's entries in the door's order with the door's
words. x_cnn/nn_cnn_layer_member.mojo is the C library's member over these (one state per layer); the native check
checks/native_tests/nn_cnn_member_check.mojo runs them against the torch oracle fixtures.

ONE BODY. Every computation is the x_cnn image's own entry through the typed RUN halves the doors call
(x_cnn/conv_layer_run.mojo, conv_run.mojo, pool_run.mojo, bn_run.mojo), with the words the doors build:

  Conv2d / Conv1d     bindings/xcnn_conv_native_door.mojo `xcnn_conv2d_forward_fields` :893 (host route),
                      `_conv_backward_host` :312, `_conv_init` :180 (the seeded uniform draws), `_conv_set_weights` :236
  pools               bindings/xcnn_pool_native_door.mojo `xcnn_maxpool_forward` :150 / `xcnn_avgpool_forward` :290 (host
                      routes), `_pool_backward2d` :496, `xcnn_pool_forward` / `xcnn_pool_backward` (the 1-D forms)
  BatchNorm           bindings/xcnn_bn_native_door.mojo `_bn_forward_admitted` :336 (host route), `_prep` :201,
                      `_finish` :241, `_bn_backward_admitted` :509, `_backward_execute` :446
  Dropout2d           bindings/xcnn_pool_native_door.mojo `xcnn_dropout_forward` :667 (host route), `xcnn_dropout_backward`
  adaptive pools      bindings/xcnn_pool_native_door.mojo `xcnn_adaptive_forward` :845, `xcnn_adaptive_backward` :1202
  BasicBlock          bindings/xcnn_conv_native_door.mojo `xcnn_block_forward` :1600 (the host composition),
                      `_block_backward` :1352, `_relu_backward` :1163, `_add` :1034

THE ROUTE. The member hands every call the x_cnn entry of its library's column (core/member_route_rows_nncnn.mojo:
the host image's `x_cnn_host_entry_v1` on the CPU column, the device image's `x_cnn_entry_v1` on a GPU column). The
operations used are the HOST-ADDRESS forms (XC_CONV2D_FORWARD, XC_MAXPOOL2D_FORWARD, XC_BATCHNORM_FORWARD, ...), which
both images serve: the Python door's route for a NumPy input on the host image, and the same element functions on
the same words on the device image (x_cnn/device.mojo :2250-2260: the `_m` forms the Python GPU route takes are "the
same launches of the same element functions on the same words ... no bit moves"). So a C forward and a Python forward
of the same layer give the same bits on one column. The Python GPU route's resident forms (winners, mask, BatchNorm's
running block and BasicBlock's chain kept on the device between calls) are NOT taken here: Care row in the lane's
RESULT (the GPU column moves those words over the bus per call where the Python GPU route keeps them resident).

BUFFERS. A forward's input is the C caller's buffer, borrowed for the call: a layer whose backward reads it KEEPS A
COPY (Python keeps the array object; the one O(n) copy per forward the C form adds, as sequence/nn_layer_member.mojo's
LayerNorm). Inside BasicBlock every intermediate is the block's own buffer and is MOVED into the sublayer that keeps
it (no copy). The output is written into the caller's buffer (no array allocated by the library when a dst is given).

Python-free. SERIAL BY NATURE: the per-layer driver code and the per-group loop of a grouped convolution (model
structure, `# driver-loop:`); the numerical work is the image's own parallel kernels.
"""
from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.math import sqrt
from core.entry_table import EntryRef
from core.hotpath_impl_rows import uniform_init_f32
from x_cnn.door_run import xcnn_size
from x_cnn.conv_run import (
    ConvGeom, conv_run_explicit, conv_run_conv_pad, conv_run_words, conv_run_padded, conv_run_out, conv_run_pad_params,
    conv_run_check_rank, conv_run_check_channels, conv_run_check_grad, conv_run_fan, conv_run_bound,
    conv_run_check_ncl, conv_run_check_ncl_grad, conv_run_relu_forward, conv_run_relu_backward, conv_run_add,
    conv_run_check_relu,
)
from x_cnn.conv_layer_run import conv_layer_forward_host_run, conv_layer_backward_host_run
from x_cnn.pool_run import (
    PoolSettings, pool_run_words, pool_run_out_words, pool_run_check_nchw, pool_run_check_ncl,
    pool_run_check_backward_ncl, pool_run_check_saved, pool_run_check_adaptive_saved, pool_run_check_shape,
    pool_run_check_count, pool_run_check_output, pool_run_dropout_shape, pool_run_dropout_words,
    pool_run_adaptive_divides, pool_run_adaptive_kernel, pool_run_adaptive_words, pool_run_max_forward,
    pool_run_max_backward, pool_run_avg_forward, pool_run_avg_backward, pool_run_dropout, pool_run_mul,
    pool_run_adaptive,
)
from x_cnn.bn_run import (
    BnSettings, bn_run_prep, bn_run_aux_head, bn_run_aux_count, bn_run_untracked_running, bn_run_host_dims,
    bn_run_check_saved, bn_run_forward, bn_run_backward, bn_run_dx_shape_check,
)
from x_cnn.nn_cnn_admit import (
    NN_CNN_CONV1D, NN_CNN_MAXPOOL2D, NN_CNN_AVGPOOL2D, NN_CNN_MAXPOOL1D, NN_CNN_AVGPOOL1D, NN_CNN_BATCHNORM1D,
    NN_CNN_ADAPTIVE_MAX, nn_cnn_py_error,
)

comptime NnF32P = MutPointer[Float32, MutUntrackedOrigin]
comptime NnI32P = MutPointer[Int32, MutUntrackedOrigin]


def nn_zero(address: Int, count: Int):
    """`count` float32 zeros at `address` (the door's freshly zeroed output, `xcnn_host_f32`)."""
    if count > 0:
        unsafe_memset_zero(NnF32P(unsafe_from_address=address), count)


def nn_copy_in(address: Int, count: Int) -> List[Float32]:
    """A copy of the caller's `count` float32 words (a borrowed input a later backward reads)."""
    var kept = List[Float32](length=count, fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=kept.unsafe_ptr(), src=NnF32P(unsafe_from_address=address), count=count)
    return kept^


def nn_copy_out(address: Int, values: List[Float32]):
    """`values` into the caller's buffer at `address`."""
    if len(values) > 0:
        unsafe_memcpy(dest=NnF32P(unsafe_from_address=address), src=values.unsafe_ptr(), count=len(values))


def nn_addr(values: List[Float32]) -> Int:
    return Int(values.unsafe_ptr())


def nn_addr_i32(values: List[Int32]) -> Int:
    return Int(values.unsafe_ptr())


def nn_mode_name(code: Int) -> String:
    """The padding mode word's name (x_cnn/conv_run.mojo `conv_run_pad_code` reversed)."""
    if code == 1:
        return String("reflect")
    if code == 2:
        return String("replicate")
    if code == 3:
        return String("circular")
    return String("zeros")


# ---------------------------------------------------------------------------------------------------------------
# Conv2d / Conv1d


struct NnCnnConv(Copyable, Movable, Defaultable):
    """A Conv2d (or Conv1d: `one`, run as Conv2d over (N, C, 1, L)) layer's fields (`_conv_init`)."""
    var one: Bool
    var inc: Int
    var outc: Int
    var kh: Int
    var kw: Int
    var sh: Int
    var sw: Int
    var pads: List[Int]          # (top, bottom, left, right)
    var dh: Int
    var dw: Int
    var groups: Int
    var bias: Bool
    var mode: Int                # the padding mode word
    var form: Int                # the padding argument's form (x_cnn/nn_cnn_admit.mojo NN_CNN_PAD_*)
    var explicit: Bool           # `_explicit`, resolved once at construction
    var input_shape: List[Int]
    var weight: List[Float32]    # (outc, inc // groups, kh, kw)
    var bias_: List[Float32]     # outc words (zeros without a bias, as the door's `bias_`)
    var grad_weight: List[Float32]
    var grad_bias: List[Float32]
    var has_grad: Bool
    var x: List[Float32]         # the last forward's (or explicit backward's) input, (N, C, H, W)
    var x_shape: List[Int]
    var has_x: Bool
    var n_features_in: Int       # -1: not fitted by `fit`

    def __init__(out self):
        self.one = False
        self.inc = 0
        self.outc = 0
        self.kh = 0
        self.kw = 0
        self.sh = 1
        self.sw = 1
        self.pads = List[Int](length=4, fill=0)
        self.dh = 1
        self.dw = 1
        self.groups = 1
        self.bias = True
        self.mode = 0
        self.form = 0
        self.explicit = False
        self.input_shape = List[Int]()
        self.weight = List[Float32]()
        self.bias_ = List[Float32]()
        self.grad_weight = List[Float32]()
        self.grad_bias = List[Float32]()
        self.has_grad = False
        self.x = List[Float32]()
        self.x_shape = List[Int]()
        self.has_x = False
        self.n_features_in = -1

    def per_group(self) -> Int:
        """Weight words per output channel: (inc // groups) * kh * kw."""
        return (self.inc // self.groups) * self.kh * self.kw

    def weight_shape(self) -> List[Int]:
        return [self.outc, self.inc // self.groups, self.kh, self.kw]

    def geom(self) -> ConvGeom:
        var cp = conv_run_conv_pad(self.explicit, self.pads)
        return ConvGeom(self.groups, self.kh, self.kw, self.sh, self.sw, cp[0], cp[1], self.dh, self.dw, self.outc,
                        self.bias)

    def init_weights(mut self, seed: UInt64) raises:
        """`_conv_init`'s draws: weight U(-b, b), b = 1 / sqrt(fan_in), from counter 0 of the seed's stream, then the
        bias from where the weight stopped (`XseqStream.fill_uniform`; core/hotpath_impl_rows.mojo
        `uniform_init_f32`, the base binding's draw: the same words on every column)."""
        var kernel: List[Int] = [self.kh, self.kw]
        var fan = conv_run_fan(self.inc, self.groups, kernel)
        var bound = conv_run_bound(fan)
        var count = self.outc * fan
        self.weight = List[Float32](length=count, fill=Float32(0))
        self.bias_ = List[Float32](length=self.outc, fill=Float32(0))
        _ = uniform_init_f32(nn_addr(self.weight), count, -bound, bound, seed, UInt64(0))
        if self.bias:
            _ = uniform_init_f32(nn_addr(self.bias_), self.outc, -bound, bound, seed, UInt64(count))

    def four(self, shape: List[Int]) raises -> List[Int]:
        """The (N, C, H, W) the layer runs on: Conv2d's own (rank checked), Conv1d's (N, C, L) as (N, C, 1, L)."""
        if self.one:
            try:
                conv_run_check_ncl(shape)
            except error:
                raise nn_cnn_py_error(error)
            return [shape[0], shape[1], 1, shape[2]]
        try:
            conv_run_check_rank(shape)
        except error:
            raise nn_cnn_py_error(error)
        return shape.copy()

    def out_shape(self, xs: List[Int]) raises -> List[Int]:
        """`_conv_out` of an (N, C, H, W) input, after `_check_x` (rank and channels)."""
        try:
            conv_run_check_rank(xs)
            conv_run_check_channels(xs[1], self.inc)
            return conv_run_out(self.geom(), conv_run_padded(self.explicit, self.pads, xs), xs)
        except error:
            raise nn_cnn_py_error(error)

    def keep_copy(mut self, x: Int, xs: List[Int]):
        self.x = nn_copy_in(x, xcnn_size(xs))
        self.x_shape = xs.copy()
        self.has_x = True

    def keep_owned(mut self, var x: List[Float32], xs: List[Int]):
        self.x = x^
        self.x_shape = xs.copy()
        self.has_x = True

    def forward(mut self, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
        """The host forward (`xcnn_conv2d_forward_fields` :893-961) of x (N, C, H, W) into y (the shape `out_shape`
        answered): the explicit pad into the layer's padded copy, then every group over whole buffers
        (x_cnn/conv_layer_run.mojo `conv_layer_forward_host_run`). The caller keeps x (`keep_copy` / `keep_owned`)."""
        var oshape = self.out_shape(xs)
        var ps = conv_run_padded(self.explicit, self.pads, xs)
        var xp = List[Float32](length=xcnn_size(ps) if self.explicit else 0, fill=Float32(0))
        var pad_words = List[Int]()
        if self.explicit:
            pad_words = conv_run_pad_params(xs, self.pads, self.mode, -1)
        var prm = conv_run_words(self.geom(), ps)
        var cg = self.inc // self.groups
        var og = self.outc // self.groups
        nn_zero(y, xcnn_size(oshape))
        var xp_addr = nn_addr(xp) if self.explicit else x
        try:
            conv_layer_forward_host_run(entry, x, xp_addr, self.explicit, pad_words, nn_addr(self.weight),
                                        nn_addr(self.bias_), y, ps, oshape, self.groups, cg, og, self.per_group(), prm,
                                        False)
        except error:
            raise nn_cnn_py_error(error)
        _ = xp^
        _ = self.weight.unsafe_ptr()
        _ = self.bias_.unsafe_ptr()

    def backward(mut self, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
        """The host backward (`_conv_backward_host` :312-400) of the kept input: dx (the input's shape) into the
        caller's buffer, the weight and bias gradients kept (`_save_gradients`: zeros for the bias without one)."""
        if not self.has_x:
            raise Error("RuntimeError: convolution backward needs a prior forward or an explicit x")
        var xs = self.x_shape.copy()
        var expected = self.out_shape(xs)
        try:
            conv_run_check_grad(gs, expected)
        except error:
            raise nn_cnn_py_error(error)
        var ps = conv_run_padded(self.explicit, self.pads, xs)
        var pad_words = List[Int]()
        if self.explicit:
            pad_words = conv_run_pad_params(xs, self.pads, self.mode, -1)
        var prm = conv_run_words(self.geom(), ps)
        var cg = self.inc // self.groups
        var og = self.outc // self.groups
        var xp = List[Float32](length=xcnn_size(ps) if self.explicit else 0, fill=Float32(0))
        var dxp = List[Float32](length=xcnn_size(ps) if self.explicit else 0, fill=Float32(0))
        var dw = List[Float32](length=len(self.weight), fill=Float32(0))
        var db = List[Float32](length=self.outc, fill=Float32(0))
        nn_zero(dx, xcnn_size(xs))
        var x_addr = nn_addr(self.x)
        var xp_addr = nn_addr(xp) if self.explicit else x_addr
        var dxp_addr = nn_addr(dxp) if self.explicit else dx
        try:
            conv_layer_backward_host_run(entry, x_addr, xp_addr, self.explicit, pad_words, nn_addr(self.weight), g,
                                         dxp_addr, nn_addr(dw), nn_addr(db), dx, ps, gs, self.groups, cg, og,
                                         len(self.weight) // self.groups, prm, False, False)
        except error:
            raise nn_cnn_py_error(error)
        _ = xp^
        _ = dxp^
        _ = self.x.unsafe_ptr()
        _ = self.weight.unsafe_ptr()
        self.grad_weight = dw^
        if self.bias:
            self.grad_bias = db^
        else:
            self.grad_bias = List[Float32](length=self.outc, fill=Float32(0))
        self.has_grad = True

    def set_weights(mut self, w: Int, w_shape: List[Int], b: Int, b_count: Int, has_b: Bool) raises:
        """`_conv_set_weights` (:236-265): Conv1d's (out, in // groups, k) weight read as (out, in // groups, 1, k)
        (the reshape keeps the element count or is refused); the shape must be the configured one; a given bias must
        hold out_channels values; no bias keeps the current one (zeros for a layer without a bias). Copies."""
        var expected = self.weight_shape()
        var shape = w_shape.copy()
        if self.one:
            if xcnn_size(shape) != xcnn_size(expected):
                raise Error("ValueError: CNN reshape changes the number of elements")
            shape = expected.copy()
        if len(shape) != 4 or shape[0] != expected[0] or shape[1] != expected[1] or shape[2] != expected[2] \
                or shape[3] != expected[3]:
            raise Error("ValueError: mojolearn: weight shape differs from the configured convolution shape")
        var new_b = self.bias_.copy()
        if has_b:
            if b_count != self.outc:
                raise Error("ValueError: mojolearn: bias must contain out_channels values")
            new_b = nn_copy_in(b, self.outc)
        elif not self.bias:
            new_b = List[Float32](length=self.outc, fill=Float32(0))
        self.weight = nn_copy_in(w, xcnn_size(expected))
        self.bias_ = new_b^


def nn_cnn_conv_new(kind: Int, words: List[Float64], at: Int, seed: UInt64) raises -> NnCnnConv:
    """A convolution from its NEW words (x_cnn/nn_cnn_admit.mojo, from word `at` = 1) and its resolved seed."""
    var c = NnCnnConv()
    c.one = kind == NN_CNN_CONV1D
    c.inc = Int(words[at])
    c.outc = Int(words[at + 1])
    c.kh = Int(words[at + 2])
    c.kw = Int(words[at + 3])
    c.sh = Int(words[at + 4])
    c.sw = Int(words[at + 5])
    c.pads = [Int(words[at + 6]), Int(words[at + 7]), Int(words[at + 8]), Int(words[at + 9])]
    c.dh = Int(words[at + 10])
    c.dw = Int(words[at + 11])
    c.groups = Int(words[at + 12])
    c.bias = words[at + 13] != 0.0
    c.mode = Int(words[at + 14])
    c.form = Int(words[at + 18])
    c.explicit = conv_run_explicit(nn_mode_name(c.mode), c.pads)
    var rank = Int(words[at + 19])
    for k in range(rank):  # small-loop(the input shape's dimensions)
        c.input_shape.append(Int(words[at + 20 + k]))
    c.init_weights(seed)
    return c^


def nn_cnn_conv_plain(inc: Int, outc: Int, kernel: Int, stride: Int, padding: Int, seed: UInt64) raises -> NnCnnConv:
    """BasicBlock's convolutions (`_block_conv` :1065): kernel square, padding symmetric, dilation 1, groups 1, no
    bias, zeros padding."""
    var c = NnCnnConv()
    c.inc = inc
    c.outc = outc
    c.kh = kernel
    c.kw = kernel
    c.sh = stride
    c.sw = stride
    c.pads = [padding, padding, padding, padding]
    c.bias = False
    c.explicit = False
    c.init_weights(seed)
    return c^


# ---------------------------------------------------------------------------------------------------------------
# the pools


struct NnCnnPool(Copyable, Movable, Defaultable):
    """A MaxPool2d / AvgPool2d (or the 1-D forms over (N, C, 1, L)) layer's fields (`xcnn_pool_init`)."""
    var kind: Int
    var one: Bool
    var maxed: Bool
    var settings: PoolSettings
    var input_shape: List[Int]
    var x_shape: List[Int]       # `_xshape` (N, C, H, W) of the last forward
    var has_x: Bool
    var idx: List[Int32]         # `_idx_host`: the winners of the last max forward
    var idx_shape: List[Int]
    var has_idx: Bool

    def __init__(out self):
        self.kind = NN_CNN_MAXPOOL2D
        self.one = False
        self.maxed = True
        self.settings = PoolSettings(1, 1, 1, 1, 0, 0, 1, 1, True, False, 0)
        self.input_shape = List[Int]()
        self.x_shape = List[Int]()
        self.has_x = False
        self.idx = List[Int32]()
        self.idx_shape = List[Int]()
        self.has_idx = False

    def name(self) -> String:
        if self.kind == NN_CNN_MAXPOOL1D:
            return String("MaxPool1d")
        if self.kind == NN_CNN_AVGPOOL1D:
            return String("AvgPool1d")
        if self.kind == NN_CNN_AVGPOOL2D:
            return String("AvgPool2d")
        return String("MaxPool2d")

    def four(self, shape: List[Int]) raises -> List[Int]:
        """The (N, C, H, W) the pool runs on, with the class's rank refusal."""
        try:
            if self.one:
                if len(shape) != 3:
                    pool_run_check_ncl(shape, self.name())
                return [shape[0], shape[1], 1, shape[2]]
            pool_run_check_nchw(shape, self.name())
        except error:
            raise nn_cnn_py_error(error)
        return shape.copy()

    def words(self, xs: List[Int]) -> List[Int]:
        return pool_run_words(self.settings, xs)

    def out_shape(self, xs: List[Int]) raises -> List[Int]:
        try:
            return pool_run_out_words(self.words(xs), xs)
        except error:
            raise nn_cnn_py_error(error)

    def forward(mut self, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
        """`xcnn_maxpool_forward` / `xcnn_avgpool_forward` (host routes) of x (N, C, H, W) into y; the max pool keeps
        its winners (`_idx_host`)."""
        var prm = self.words(xs)
        var oshape = self.out_shape(xs)
        nn_zero(y, xcnn_size(oshape))
        try:
            if self.maxed:
                var idx = List[Int32](length=xcnn_size(oshape), fill=Int32(0))
                pool_run_max_forward(entry, x, y, nn_addr_i32(idx), prm)
                self.idx = idx^
                self.idx_shape = oshape.copy()
                self.has_idx = True
            else:
                pool_run_avg_forward(entry, x, y, prm)
        except error:
            raise nn_cnn_py_error(error)
        self.x_shape = xs.copy()
        self.has_x = True

    def backward(mut self, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
        """`_pool_backward2d` (:496-602, host routes): the gradient (the pool's output shape) into dx (the saved
        input's shape)."""
        if not self.has_x:
            raise Error("RuntimeError: pool backward requires forward first")
        var shape = self.x_shape.copy()
        try:
            pool_run_check_saved(shape)
            var prm = self.words(shape)
            var expected = pool_run_out_words(prm, shape)
            pool_run_check_shape(gs, expected)
            nn_zero(dx, xcnn_size(shape))
            if not self.maxed:
                pool_run_avg_backward(entry, g, dx, prm)
                return
            if not self.has_idx:
                raise Error("RuntimeError: max pool backward requires saved indices")
            pool_run_check_shape(self.idx_shape, expected)
            pool_run_max_backward(entry, g, nn_addr_i32(self.idx), dx, prm)
            _ = self.idx.unsafe_ptr()
        except error:
            raise nn_cnn_py_error(error)


def nn_cnn_pool_new(kind: Int, words: List[Float64]) -> NnCnnPool:
    """A pool from its NEW words (x_cnn/nn_cnn_admit.mojo)."""
    var p = NnCnnPool()
    p.kind = kind
    p.one = kind == NN_CNN_MAXPOOL1D or kind == NN_CNN_AVGPOOL1D
    p.maxed = kind == NN_CNN_MAXPOOL2D or kind == NN_CNN_MAXPOOL1D
    p.settings = PoolSettings(Int(words[1]), Int(words[2]), Int(words[3]), Int(words[4]), Int(words[5]),
                              Int(words[6]), Int(words[7]), Int(words[8]), words[10] != 0.0, words[9] != 0.0,
                              Int(words[11]))
    var rank = Int(words[12])
    for k in range(rank):  # small-loop(the input shape's dimensions)
        p.input_shape.append(Int(words[13 + k]))
    return p^


# ---------------------------------------------------------------------------------------------------------------
# BatchNorm2d / BatchNorm1d


struct NnCnnBn(Copyable, Movable, Defaultable):
    """A BatchNorm2d / BatchNorm1d layer's fields (`_bn_init`)."""
    var kind: Int
    var features: Int
    var eps: Float64
    var momentum: Float64
    var momentum_none: Bool
    var affine: Bool
    var track: Bool
    var input_shape: List[Int]
    var weight: List[Float32]         # gamma, ones
    var bias_: List[Float32]          # beta, zeros
    var running_mean: List[Float32]   # empty without track_running_stats (Python's None)
    var running_var: List[Float32]
    var tracked: Int                  # num_batches_tracked_
    var training: Bool
    # the last forward (`_x` (N, C, HW), `_aux`, `_shape`, `_mode`, `_x3shape`)
    var x: List[Float32]
    var x3: List[Int]
    var shape: List[Int]
    var aux: List[Float32]
    var stats: Bool
    var has_x: Bool
    var grad_weight: List[Float32]
    var grad_bias: List[Float32]
    var has_grad: Bool

    def __init__(out self):
        self.kind = 6
        self.features = 0
        self.eps = 1e-5
        self.momentum = 0.1
        self.momentum_none = False
        self.affine = True
        self.track = True
        self.input_shape = List[Int]()
        self.weight = List[Float32]()
        self.bias_ = List[Float32]()
        self.running_mean = List[Float32]()
        self.running_var = List[Float32]()
        self.tracked = 0
        self.training = True
        self.x = List[Float32]()
        self.x3 = List[Int]()
        self.shape = List[Int]()
        self.aux = List[Float32]()
        self.stats = True
        self.has_x = False
        self.grad_weight = List[Float32]()
        self.grad_bias = List[Float32]()
        self.has_grad = False

    def init_arrays(mut self):
        """`_bn_init`'s arrays: weight ones, bias zeros, running mean zeros and variance ones (tracked only)."""
        var c = self.features
        self.weight = List[Float32](length=c, fill=Float32(1))
        self.bias_ = List[Float32](length=c, fill=Float32(0))
        if self.track:
            self.running_mean = List[Float32](length=c, fill=Float32(0))
            self.running_var = List[Float32](length=c, fill=Float32(1))

    def dims(self, shape: List[Int]) raises -> List[Int]:
        """`_nchw(x)`: (N, C, HW) with the layer's refusals."""
        try:
            return bn_run_host_dims(shape, self.features)
        except error:
            raise nn_cnn_py_error(error)

    def forward(mut self, entry: EntryRef, x: Int, shape: List[Int], y: Int) raises:
        """`_bn_forward_admitted`'s host route (:357-409): `_prep` (the counter, the aux block with gamma and beta
        copied, the running block), the forward entry, `_finish` (the running statistics of a tracked training
        forward). The caller keeps x (`keep_copy` / `keep_owned`). y has x's shape."""
        var dims = self.dims(shape)
        var n = dims[0]
        var c = dims[1]
        var hw = dims[2]
        var prep = bn_run_prep(BnSettings(c, self.eps, self.training, self.track,
                                          self.tracked if self.training and self.track else 0,
                                          not self.momentum_none, self.momentum))
        if prep.counted:
            self.tracked = prep.tracked
        var aux = List[Float32](length=bn_run_aux_count(c), fill=Float32(0))
        bn_run_aux_head(nn_addr(aux), self.eps, prep.factor)
        for k in range(c):  # small-loop(gamma and beta words: one per channel, the door's `xcnn_put_f32`)
            aux[2 + 5 * c + k] = self.weight[k]
            aux[2 + 6 * c + k] = self.bias_[k]
        var running = List[Float32](length=2 * c, fill=Float32(0))
        if self.track:
            for k in range(c):  # small-loop(the running block: one word per channel, `_running`'s concatenation)
                running[k] = self.running_mean[k]
                running[c + k] = self.running_var[k]
        else:
            bn_run_untracked_running(nn_addr(running), c)
        try:
            bn_run_forward(entry, x, y, nn_addr(running), nn_addr(aux), n, c, hw, prep.batch_stats)
        except error:
            raise nn_cnn_py_error(error)
        if self.training and self.track:
            for k in range(c):  # small-loop(the running statistics: one word per channel, `_set_running`)
                self.running_mean[k] = running[k]
                self.running_var[k] = running[c + k]
        self.aux = aux^
        self.stats = prep.batch_stats
        self.x3 = [n, c, hw]
        self.shape = shape.copy()
        _ = running^

    def keep_copy(mut self, x: Int):
        self.x = nn_copy_in(x, xcnn_size(self.x3))
        self.has_x = True

    def keep_owned(mut self, var x: List[Float32]):
        self.x = x^
        self.has_x = True

    def backward(mut self, entry: EntryRef, g: Int, g_count: Int, dx: Int) raises:
        """`_bn_backward_admitted` (:509-539) and `_backward_execute`'s host route (:476-492): the gradient (the
        saved activation's size) into dx (the forward input's shape), with a copy of the saved aux block the entry
        writes the parameter gradients into (`_backward_grads`: zeros without affine)."""
        if not self.has_x:
            raise Error("RuntimeError: call forward before backward")
        try:
            bn_run_dx_shape_check(g_count, xcnn_size(self.x3))
            bn_run_check_saved(self.x3, self.features)
        except error:
            raise nn_cnn_py_error(error)
        var c = self.features
        var aux = self.aux.copy()
        nn_zero(dx, xcnn_size(self.x3))
        try:
            bn_run_backward(entry, nn_addr(self.x), g, dx, nn_addr(aux), 0, False, self.x3, c, 1 if self.stats else 0)
        except error:
            raise nn_cnn_py_error(error)
        _ = self.x.unsafe_ptr()
        var gb = List[Float32](length=c, fill=Float32(0))
        var gw = List[Float32](length=c, fill=Float32(0))
        if self.affine:
            for k in range(c):  # small-loop(the parameter gradients: one word per channel, the door's slices)
                gb[k] = aux[2 + 3 * c + k]
                gw[k] = aux[2 + 4 * c + k]
        self.grad_bias = gb^
        self.grad_weight = gw^
        self.has_grad = True


def nn_cnn_bn_new(kind: Int, words: List[Float64]) -> NnCnnBn:
    var b = NnCnnBn()
    b.kind = kind
    b.features = Int(words[1])
    b.eps = words[2]
    b.momentum = words[3]
    b.momentum_none = words[4] != 0.0
    b.affine = words[5] != 0.0
    b.track = words[6] != 0.0
    var rank = Int(words[7])
    for k in range(rank):  # small-loop(the input shape's dimensions)
        b.input_shape.append(Int(words[8 + k]))
    b.init_arrays()
    return b^


def nn_cnn_bn_plain(features: Int) -> NnCnnBn:
    """BasicBlock's batch norms (`_block_bn` :1074): eps 1e-5, momentum 0.1, affine, tracked."""
    var b = NnCnnBn()
    b.kind = 6
    b.features = features
    b.init_arrays()
    return b^


# ---------------------------------------------------------------------------------------------------------------
# Dropout2d


struct NnCnnDropout(Copyable, Movable, Defaultable):
    """A Dropout2d layer's fields (`xcnn_dropout_init`)."""
    var p: Float64
    var seed: UInt64
    var calls: Int                # `calls_`
    var training: Bool
    var input_shape: List[Int]
    var mask: List[Float32]       # `_mask_host`: the scale of every element of the last training forward
    var mask_shape: List[Int]
    var has_mask: Bool

    def __init__(out self):
        self.p = 0.5
        self.seed = 0
        self.calls = 0
        self.training = True
        self.input_shape = List[Int]()
        self.mask = List[Float32]()
        self.mask_shape = List[Int]()
        self.has_mask = False

    def forward(mut self, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
        """`xcnn_dropout_forward`'s host route (:715-764): eval mode copies x (and drops the mask); a training
        forward draws the mask of (random_state, the call count), advances the count and keeps the mask."""
        var count = xcnn_size(xs)
        if not self.training:
            self.has_mask = False
            self.mask = List[Float32]()
            if count > 0:
                unsafe_memcpy(dest=NnF32P(unsafe_from_address=y), src=NnF32P(unsafe_from_address=x), count=count)
            return
        var s4 = List[Int]()
        try:
            s4 = pool_run_dropout_shape(xs)
        except error:
            raise nn_cnn_py_error(error)
        var prm = pool_run_dropout_words(self.p, self.seed, self.calls, s4[0], s4[1], s4[2] * s4[3])
        self.calls += 1
        var mask = List[Float32](length=count, fill=Float32(0))
        nn_zero(y, count)
        try:
            pool_run_dropout(entry, x, y, nn_addr(mask), prm, self.p)
        except error:
            raise nn_cnn_py_error(error)
        self.mask = mask^
        self.mask_shape = xs.copy()
        self.has_mask = True

    def backward(mut self, entry: EntryRef, g: Int, count: Int, dx: Int) raises:
        """`xcnn_dropout_backward`'s host route (:1069-1108): without a mask the gradient is copied; else the mask's
        size must be the gradient's and dx = g * mask."""
        if not self.has_mask:
            if count > 0:
                unsafe_memcpy(dest=NnF32P(unsafe_from_address=dx), src=NnF32P(unsafe_from_address=g), count=count)
            return
        try:
            pool_run_check_count(len(self.mask), count)
            pool_run_mul(entry, g, nn_addr(self.mask), dx, count)
        except error:
            raise nn_cnn_py_error(error)
        _ = self.mask.unsafe_ptr()


def nn_cnn_dropout_new(words: List[Float64]) -> NnCnnDropout:
    var d = NnCnnDropout()
    d.p = words[1]
    d.seed = UInt64(Int(words[2])) | (UInt64(Int(words[3])) << 32)
    var rank = Int(words[4])
    for k in range(rank):  # small-loop(the input shape's dimensions)
        d.input_shape.append(Int(words[5 + k]))
    return d^


# ---------------------------------------------------------------------------------------------------------------
# the adaptive pools


struct NnCnnAdaptive(Copyable, Movable, Defaultable):
    """An AdaptiveAvgPool2d / AdaptiveMaxPool2d layer's fields (`xcnn_adaptive_init`); a dividing output size runs
    the plain pool of kernel = stride = input / output (`_pool_for`, the door's inner layer), any other the adaptive
    entry."""
    var maxed: Bool
    var oh: Int
    var ow: Int
    var input_shape: List[Int]
    var x_shape: List[Int]       # `_xshape`
    var has_x: Bool
    var inner: NnCnnPool         # the dividing route's pool of the last forward (`_layer`)
    var has_inner: Bool
    var idx: List[Int32]         # the adaptive entry's winners (max; `_idx_host`)
    var idx_shape: List[Int]
    var has_idx: Bool

    def __init__(out self):
        self.maxed = False
        self.oh = 1
        self.ow = 1
        self.input_shape = List[Int]()
        self.x_shape = List[Int]()
        self.has_x = False
        self.inner = NnCnnPool()
        self.has_inner = False
        self.idx = List[Int32]()
        self.idx_shape = List[Int]()
        self.has_idx = False

    def name(self) -> String:
        return String("AdaptiveMaxPool2d") if self.maxed else String("AdaptiveAvgPool2d")

    def out_shape(self, xs: List[Int]) raises -> List[Int]:
        try:
            if len(xs) != 4:
                pool_run_check_nchw(xs, self.name())
            pool_run_check_output(self.oh, self.ow)
        except error:
            raise nn_cnn_py_error(error)
        return [xs[0], xs[1], self.oh, self.ow]

    def forward(mut self, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
        """`xcnn_adaptive_forward`'s host route (:845-963)."""
        var oshape = self.out_shape(xs)
        self.x_shape = xs.copy()
        self.has_x = True
        self.has_idx = False
        var o: List[Int] = [self.oh, self.ow]
        if pool_run_adaptive_divides(xs, o):
            var k = pool_run_adaptive_kernel(xs, o)
            var inner = NnCnnPool()
            inner.kind = NN_CNN_MAXPOOL2D if self.maxed else NN_CNN_AVGPOOL2D
            inner.maxed = self.maxed
            inner.settings = PoolSettings(k[0], k[1], k[0], k[1], 0, 0, 1, 1, True, False, 0)
            inner.forward(entry, x, xs, y)
            if self.maxed:
                self.idx = inner.idx.copy()
                self.idx_shape = inner.idx_shape.copy()
                self.has_idx = True
            self.inner = inner^
            self.has_inner = True
            return
        self.has_inner = False
        var prm = pool_run_adaptive_words(xs, o, self.maxed, False)
        var idx = List[Int32](length=xcnn_size(oshape), fill=Int32(0))
        nn_zero(y, xcnn_size(oshape))
        try:
            pool_run_adaptive(entry, x, y, nn_addr_i32(idx), prm)
        except error:
            raise nn_cnn_py_error(error)
        if self.maxed:
            self.idx = idx^
            self.idx_shape = oshape.copy()
            self.has_idx = True

    def backward(mut self, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
        """`xcnn_adaptive_backward`'s host route (:1202-1264): the dividing route is the inner pool's backward;
        otherwise the adaptive entry's backward words over the kept winners (max) or a scratch index block (avg)."""
        if not self.has_x:
            raise Error("RuntimeError: adaptive pool backward requires forward first")
        if self.has_inner:
            self.inner.backward(entry, g, gs, dx)
            return
        var shape = self.x_shape.copy()
        try:
            pool_run_check_adaptive_saved(shape)
            pool_run_check_output(self.oh, self.ow)
            var expected: List[Int] = [shape[0], shape[1], self.oh, self.ow]
            pool_run_check_shape(gs, expected)
            var o: List[Int] = [self.oh, self.ow]
            var prm = pool_run_adaptive_words(shape, o, self.maxed, True)
            nn_zero(dx, xcnn_size(shape))
            if self.maxed:
                if not self.has_idx:
                    raise Error("RuntimeError: max pool backward requires saved indices")
                pool_run_check_shape(self.idx_shape, expected)
                pool_run_adaptive(entry, g, dx, nn_addr_i32(self.idx), prm)
                _ = self.idx.unsafe_ptr()
            else:
                var scratch = List[Int32](length=xcnn_size(expected), fill=Int32(0))
                pool_run_adaptive(entry, g, dx, nn_addr_i32(scratch), prm)
                _ = scratch^
        except error:
            raise nn_cnn_py_error(error)


def nn_cnn_adaptive_new(kind: Int, words: List[Float64]) -> NnCnnAdaptive:
    var a = NnCnnAdaptive()
    a.maxed = kind == NN_CNN_ADAPTIVE_MAX
    a.oh = Int(words[1])
    a.ow = Int(words[2])
    var rank = Int(words[3])
    for k in range(rank):  # small-loop(the input shape's dimensions)
        a.input_shape.append(Int(words[4 + k]))
    return a^


# ---------------------------------------------------------------------------------------------------------------
# BasicBlock


struct NnCnnBlock(Copyable, Movable, Defaultable):
    """A BasicBlock's sublayers (`_block_init`) and the two ReLU inputs of its last forward."""
    var inc: Int
    var outc: Int
    var stride: Int
    var has_ds: Bool
    var input_shape: List[Int]
    var training: Bool
    var conv1: NnCnnConv
    var bn1: NnCnnBn
    var conv2: NnCnnConv
    var bn2: NnCnnBn
    var ds_conv: NnCnnConv
    var ds_bn: NnCnnBn
    var r1: List[Float32]        # relu1's input (bn1's output)
    var r2: List[Float32]        # relu2's input (the residual sum)
    var r1_shape: List[Int]
    var r2_shape: List[Int]
    var x_shape: List[Int]
    var has_fwd: Bool

    def __init__(out self):
        self.inc = 0
        self.outc = 0
        self.stride = 1
        self.has_ds = False
        self.input_shape = List[Int]()
        self.training = True
        self.conv1 = NnCnnConv()
        self.bn1 = NnCnnBn()
        self.conv2 = NnCnnConv()
        self.bn2 = NnCnnBn()
        self.ds_conv = NnCnnConv()
        self.ds_bn = NnCnnBn()
        self.r1 = List[Float32]()
        self.r2 = List[Float32]()
        self.r1_shape = List[Int]()
        self.r2_shape = List[Int]()
        self.x_shape = List[Int]()
        self.has_fwd = False

    def set_training(mut self, mode: Bool):
        """`_block_train`: the block's and its batch norms' mode."""
        self.training = mode
        self.bn1.training = mode
        self.bn2.training = mode
        if self.has_ds:
            self.ds_bn.training = mode

    def out_shape(self, xs: List[Int]) raises -> List[Int]:
        var s1 = self.conv1.out_shape(xs)
        return self.conv2.out_shape(s1)

    def forward(mut self, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
        """`xcnn_block_forward`'s host composition (:1614-1623): relu(bn1(conv1(x))), bn2(conv2(.)), the shortcut
        (x, or bn(conv1x1(x))), their sum, relu. Each sublayer keeps its input as its own forward does: x is copied
        once for conv1 (and once more for the shortcut's conv, as Python's two views); every intermediate is the
        block's own buffer, MOVED into the sublayer that keeps it."""
        var s1 = self.conv1.out_shape(xs)
        var c1 = List[Float32](length=xcnn_size(s1), fill=Float32(0))
        self.conv1.forward(entry, x, xs, nn_addr(c1))
        self.conv1.keep_copy(x, xs)
        var b1 = List[Float32](length=len(c1), fill=Float32(0))
        self.bn1.forward(entry, nn_addr(c1), s1, nn_addr(b1))
        self.bn1.keep_owned(c1^)
        var a1 = List[Float32](length=len(b1), fill=Float32(0))
        try:
            conv_run_relu_forward(entry, nn_addr(b1), nn_addr(a1), len(b1))
        except error:
            raise nn_cnn_py_error(error)
        self.r1 = b1^
        self.r1_shape = s1.copy()
        var s2 = self.conv2.out_shape(s1)
        var c2 = List[Float32](length=xcnn_size(s2), fill=Float32(0))
        self.conv2.forward(entry, nn_addr(a1), s1, nn_addr(c2))
        self.conv2.keep_owned(a1^, s1)
        var b2 = List[Float32](length=len(c2), fill=Float32(0))
        self.bn2.forward(entry, nn_addr(c2), s2, nn_addr(b2))
        self.bn2.keep_owned(c2^)
        var total = xcnn_size(s2)
        var acc = List[Float32](length=total, fill=Float32(0))
        if self.has_ds:
            var sd = self.ds_conv.out_shape(xs)
            var d1 = List[Float32](length=xcnn_size(sd), fill=Float32(0))
            self.ds_conv.forward(entry, x, xs, nn_addr(d1))
            self.ds_conv.keep_copy(x, xs)
            var d2 = List[Float32](length=len(d1), fill=Float32(0))
            self.ds_bn.forward(entry, nn_addr(d1), sd, nn_addr(d2))
            self.ds_bn.keep_owned(d1^)
            if len(d2) != total:
                raise Error("ValueError: mojolearn: the identity's shape is not the block's output shape")
            try:
                conv_run_add(entry, nn_addr(b2), nn_addr(d2), nn_addr(acc), total)
            except error:
                raise nn_cnn_py_error(error)
            _ = d2^
        else:
            if xcnn_size(xs) != total:
                raise Error("ValueError: mojolearn: the identity's shape is not the block's output shape")
            try:
                conv_run_add(entry, nn_addr(b2), x, nn_addr(acc), total)
            except error:
                raise nn_cnn_py_error(error)
        _ = b2^
        nn_zero(y, total)
        try:
            conv_run_relu_forward(entry, nn_addr(acc), y, total)
        except error:
            raise nn_cnn_py_error(error)
        self.r2 = acc^
        self.r2_shape = s2.copy()
        self.x_shape = xs.copy()
        self.has_fwd = True

    def backward(mut self, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
        """`_block_backward`'s host composition (:1366-1375): relu2's backward, then bn2, conv2, relu1, bn1, conv1;
        the shortcut's gradient (the same, or through the 1 x 1 convolution and its batch norm); their sum."""
        if not self.has_fwd:
            raise Error("RuntimeError: ReLU backward requires a prior forward")
        try:
            conv_run_check_relu(self.r2_shape, gs)
        except error:
            raise nn_cnn_py_error(error)
        var total = len(self.r2)
        var h = List[Float32](length=total, fill=Float32(0))
        try:
            conv_run_relu_backward(entry, nn_addr(self.r2), g, nn_addr(h), total)
        except error:
            raise nn_cnn_py_error(error)
        var s1 = self.r1_shape.copy()
        var s2 = self.r2_shape.copy()
        var t2 = List[Float32](length=total, fill=Float32(0))
        self.bn2.backward(entry, nn_addr(h), total, nn_addr(t2))
        var t1 = List[Float32](length=xcnn_size(s1), fill=Float32(0))
        self.conv2.backward(entry, nn_addr(t2), s2, nn_addr(t1))
        _ = t2^
        var u1 = List[Float32](length=len(t1), fill=Float32(0))
        try:
            conv_run_relu_backward(entry, nn_addr(self.r1), nn_addr(t1), nn_addr(u1), len(t1))
        except error:
            raise nn_cnn_py_error(error)
        _ = t1^
        var v1 = List[Float32](length=len(u1), fill=Float32(0))
        self.bn1.backward(entry, nn_addr(u1), len(u1), nn_addr(v1))
        _ = u1^
        var xs = self.x_shape.copy()
        var gm = List[Float32](length=xcnn_size(xs), fill=Float32(0))
        self.conv1.backward(entry, nn_addr(v1), s1, nn_addr(gm))
        _ = v1^
        nn_zero(dx, len(gm))
        if self.has_ds:
            var sd = self.ds_conv.out_shape(xs)
            var e1 = List[Float32](length=xcnn_size(sd), fill=Float32(0))
            self.ds_bn.backward(entry, nn_addr(h), total, nn_addr(e1))
            var gi = List[Float32](length=len(gm), fill=Float32(0))
            self.ds_conv.backward(entry, nn_addr(e1), sd, nn_addr(gi))
            _ = e1^
            try:
                conv_run_add(entry, nn_addr(gm), nn_addr(gi), dx, len(gm))
            except error:
                raise nn_cnn_py_error(error)
            _ = gi^
        else:
            try:
                conv_run_add(entry, nn_addr(gm), nn_addr(h), dx, len(gm))
            except error:
                raise nn_cnn_py_error(error)
        _ = gm^
        _ = h^
        _ = self.r1.unsafe_ptr()
        _ = self.r2.unsafe_ptr()


def nn_cnn_block_new(words: List[Float64]) raises -> NnCnnBlock:
    """A BasicBlock from its NEW words: conv1 (3 x 3, the stride, padding 1, the seed), bn1, conv2 (3 x 3, stride 1,
    padding 1, the seed + 1), bn2 and, with the shortcut, a 1 x 1 convolution (the stride, the seed + 2) and its batch
    norm (`_block_init` :1101-1117; the seed arithmetic is Python's int, masked to 64 bits by the stream)."""
    var b = NnCnnBlock()
    b.inc = Int(words[1])
    b.outc = Int(words[2])
    b.stride = Int(words[3])
    b.has_ds = words[4] != 0.0
    var seed = UInt64(Int(words[5])) | (UInt64(Int(words[6])) << 32)
    var rank = Int(words[7])
    for k in range(rank):  # small-loop(the input shape's dimensions)
        b.input_shape.append(Int(words[8 + k]))
    b.conv1 = nn_cnn_conv_plain(b.inc, b.outc, 3, b.stride, 1, seed)
    b.bn1 = nn_cnn_bn_plain(b.outc)
    b.conv2 = nn_cnn_conv_plain(b.outc, b.outc, 3, 1, 1, seed + UInt64(1))
    b.bn2 = nn_cnn_bn_plain(b.outc)
    if b.has_ds:
        b.ds_conv = nn_cnn_conv_plain(b.inc, b.outc, 1, b.stride, 0, seed + UInt64(2))
        b.ds_bn = nn_cnn_bn_plain(b.outc)
    return b^
