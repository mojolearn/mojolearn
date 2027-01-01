# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CNN LAYERS' STATE AND THEIR FORWARD / BACKWARD, IN CORE (lane nn-cnn, 2026-12-07; C_LIBRARY_NN_SURFACE.md 2.2,
family 64 kinds 0-11). The work the Python doors do over Python fields, moved into typed Mojo values: the layer's
configuration, its learned arrays, the kept input of the last forward, the gradients of the last backward, the
winners / mask / running statistics, and the calls of the x_cnn image's entries in the door's order with the door's
words. x_cnn/nn_cnn_layer_member.mojo is the C library's member over these (one state per layer); the native check
checks/native_tests/nn_cnn_member_check.mojo runs them against the torch oracle fixtures.

ONE BODY. Every computation is the x_cnn image's own entry through the typed RUN halves the doors call
(x_cnn/conv_layer_run.mojo, conv_run.mojo, pool_run.mojo, bn_run.mojo), with the words the doors build:

  Conv2d / Conv1d     bindings/xcnn_conv_native_door.mojo `xcnn_conv2d_forward_fields` :893 (host route),
                      `_conv_forward_t` :774 / `_conv_backward_tensor` :403 (resident route), `_conv_backward_host`
                      :312, `_conv_init` :180 (the seeded uniform draws), `_conv_set_weights` :236, `_pin_values` :655
  pools               bindings/xcnn_pool_native_door.mojo `xcnn_maxpool_forward` :150 / `xcnn_avgpool_forward` :290,
                      `_pool_backward2d` :496, `xcnn_pool_forward` / `xcnn_pool_backward` (the 1-D forms)
  BatchNorm           bindings/xcnn_bn_native_door.mojo `_bn_forward_admitted` :336, `_forward_res` :250, `_prep` :201,
                      `_finish` :241, `_bn_backward_admitted` :509, `_backward_execute` :446, `_grads_host` :169,
                      `_sync_running` :125
  Dropout2d           bindings/xcnn_pool_native_door.mojo `xcnn_dropout_forward` :667, `xcnn_dropout_backward` :1034
  adaptive pools      bindings/xcnn_pool_native_door.mojo `xcnn_adaptive_forward` :845, `xcnn_adaptive_backward` :1202
  BasicBlock          bindings/xcnn_conv_native_door.mojo `xcnn_block_forward` :1600 (`_forward_chain` :1500 on a GPU
                      column, the host composition :1614 on the CPU one), `_block_backward` :1352
                      (`_block_backward_chain` :1269), `_relu_backward` :1163, `_add` :1034

THE TWO COLUMNS (`NN_CNN_DEVICE`, comptime: the library's column, core/member_route_rule.mojo). The member hands every
call the x_cnn entry of its library's column (core/member_route_rows_nncnn.mojo).
  CPU column  the host image's host-address operations (XC_CONV2D_FORWARD, XC_MAXPOOL2D_FORWARD, ...): the Python
              door's route for a NumPy input on the host image.
  GPU column  the device image's resident (`_m`) operations with the door's residency words, the layer's own resident
              arrays held in its state (`NnDev`: the door's `xcnn_res_get` slots of the layer's native owner) and kept
              between calls, exactly as the Python GPU route keeps them: Conv2d's weights PINNED (uploaded once, again
              only after set_weights / load_state_dict / an import: `_auto_pin`), its kept input and its weight
              gradients resident (G3 `gw` / `gb`, read back when read), the max pools' winners, Dropout2d's mask,
              BatchNorm's running statistics and aux blocks (`running`, `aux0` / `aux1`, G3) and BasicBlock's whole
              chain (`_forward_chain`, `_block_backward_chain`: every intermediate resident). A forward or a backward
              then moves over the bus what the Python resident route moves: the caller's input up and the answer down
              (plus BatchNorm's O(C) aux words of `_prep`, which Python sends per forward too, and a grouped
              convolution's weight rows and weight gradients, one group at a time, as Python's grouped route). The same
              element functions on the same words as the host-address forms (x_cnn/device.mojo :2250-2260), so the
              bits are the Python GPU route's.

BUFFERS. A forward's input is the C caller's buffer, BORROWED as the Python layer holds the array object: a layer
whose backward reads it on the CPU column keeps its address, and the caller keeps it alive and unchanged until the
next backward (core/schema/nn_cnn_layers.json says so on each such method). A column-major input the member made
row-major is that copy, kept (the door keeps its own copy likewise). On a GPU column the kept input is the layer's
resident copy (the one upload of the input). Inside BasicBlock on the CPU column every intermediate is the block's
own buffer and is MOVED into the sublayer that keeps it (no copy). The output is written into the caller's buffer.

Python-free. SERIAL BY NATURE: the per-layer driver code and the per-group loop of a grouped convolution (model
structure, `# driver-loop:`); the numerical work is the image's own parallel kernels.
"""
from std.memory import unsafe_memcpy, unsafe_memset_zero
from core.entry_table import EntryRef
from core.hotpath_impl_rows import uniform_init_f32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from x_cnn.xcnn_entry_table import XC_RES_ALLOC, XC_RES_FREE
from x_cnn.door_run import xcnn_size, xcnn_run_call, xcnn_run_upload
from x_cnn.conv_run import (
    ConvGeom, conv_run_explicit, conv_run_conv_pad, conv_run_words, conv_run_padded, conv_run_out, conv_run_pad_params,
    conv_run_check_rank, conv_run_check_channels, conv_run_check_grad, conv_run_fan, conv_run_bound,
    conv_run_check_ncl, conv_run_relu_forward, conv_run_relu_backward, conv_run_add,
    conv_run_check_relu, conv_run_pad_m, conv_run_backward_m, conv_run_map2_m, conv_run_check_block_grad,
    conv_run_check_identity, conv_run_spatial,
)
from x_cnn.conv_layer_run import (
    conv_layer_forward_host_run, conv_layer_backward_host_run, conv_layer_forward_dev_run,
    conv_layer_groups_forward_dev_run, conv_layer_groups_backward_dev_run, conv_layer_block_conv_run,
    conv_layer_sum_relu_run, conv_layer_block_relu_grad_run,
)
from x_cnn.pool_run import (
    PoolSettings, pool_run_words, pool_run_out_words, pool_run_check_nchw, pool_run_check_ncl,
    pool_run_check_saved, pool_run_check_adaptive_saved, pool_run_check_shape,
    pool_run_check_count, pool_run_check_output, pool_run_dropout_shape, pool_run_dropout_words,
    pool_run_adaptive_divides, pool_run_adaptive_kernel, pool_run_adaptive_words, pool_run_max_forward,
    pool_run_max_backward, pool_run_avg_forward, pool_run_avg_backward, pool_run_dropout, pool_run_mul,
    pool_run_adaptive, pool_run_max_forward_m, pool_run_max_backward_m, pool_run_dropout_m, pool_run_mask_m,
    pool_run_adaptive_m, pool_run_download, pool_run_avg_forward_m, pool_run_avg_backward_m,
)
from x_cnn.bn_run import (
    BnSettings, bn_run_prep, bn_run_aux_head, bn_run_aux_count, bn_run_untracked_running, bn_run_host_dims,
    bn_run_check_saved, bn_run_forward, bn_run_backward, bn_run_dx_shape_check, bn_run_forward_m,
    bn_run_backward_routed,
)
from x_cnn.nn_cnn_admit import (
    NN_CNN_CONV1D, NN_CNN_MAXPOOL2D, NN_CNN_AVGPOOL2D, NN_CNN_MAXPOOL1D, NN_CNN_AVGPOOL1D, NN_CNN_BATCHNORM1D,
    NN_CNN_ADAPTIVE_MAX, nn_cnn_py_error,
)

comptime NnF32P = MutPointer[Float32, MutUntrackedOrigin]

#: The library's column is a GPU one: the resident forms (module note THE TWO COLUMNS). Every resident call below sits
#: under `comptime if NN_CNN_DEVICE`, so the CPU library compiles none of them.
comptime NN_CNN_DEVICE = not MEMBER_ROUTE_COLUMN_HOST


def nn_zero(address: Int, count: Int):
    """`count` float32 zeros at `address` (the door's freshly zeroed output, `xcnn_host_f32`)."""
    if count > 0:
        unsafe_memset_zero(NnF32P(unsafe_from_address=address), count)


def nn_copy_in(address: Int, count: Int) -> List[Float32]:
    """A copy of the caller's `count` float32 words (set_weights, an import: Python copies those too)."""
    var kept = List[Float32](length=count, fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=kept.unsafe_ptr(), src=NnF32P(unsafe_from_address=address), count=count)
    return kept^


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
# one resident array of a layer (GPU column)


struct NnDev(Copyable, Movable, Defaultable):
    """One resident array a layer owns on a GPU column: the door's `xcnn_res_get(fields, entries, name, count)` slot
    of the layer's native owner (bindings/xcnn_common_door.mojo :1539): allocated on first use, REUSED while its size
    holds (a hit is two compares: no allocation, no lookup), reallocated only when the size changes, freed at the
    state's FREE. `handle` 0: none. Never touched on the CPU column."""
    var handle: Int
    var words: Int

    def __init__(out self):
        self.handle = 0
        self.words = 0

    def get(mut self, entry: EntryRef, count: Int) raises -> Int:
        """The array of `count` words (at least one), the old one freed first when its size differs."""
        var n = max(count, 1)
        if self.handle != 0 and self.words == n:
            return self.handle
        self.free(entry)
        var sizes: List[Int] = [n]
        self.handle = xcnn_run_call(entry, XC_RES_ALLOC, List[Int](), sizes)
        self.words = n
        return self.handle

    def put(mut self, entry: EntryRef, src: Int, count: Int) raises -> Int:
        """`xcnn_res_upload`: the array of `count` words holding the host words at `src` (one upload)."""
        var h = self.get(entry, count)
        if count > 0:
            xcnn_run_upload(entry, h, src, count)
        return h

    def fetch(self, entry: EntryRef, dst: Int, count: Int) raises:
        """`xcnn_res_download`: `count` words of the array read back into the host buffer at `dst`."""
        if count > 0 and self.handle != 0:
            pool_run_download(entry, self.handle, dst, count)

    def free(mut self, entry: EntryRef) raises:
        if self.handle != 0:
            var handles: List[Int] = [self.handle]
            self.handle = 0
            self.words = 0
            _ = xcnn_run_call(entry, XC_RES_FREE, handles, List[Int]())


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
    var input_shape_error: String  # the refusal `_rows` raises when a row input reads input_shape (Python reads it there)
    var weight: List[Float32]    # (outc, inc // groups, kh, kw)
    var bias_: List[Float32]     # outc words (zeros without a bias, as the door's `bias_`)
    var grad_weight: List[Float32]
    var grad_bias: List[Float32]
    var has_grad: Bool
    # the kept input (module note BUFFERS): the caller's buffer at `x_at` (borrowed until the next backward), or `x`
    # (a row-major copy the member made, or a BasicBlock intermediate moved in) when `x_mine`
    var x: List[Float32]
    var x_at: Int
    var x_mine: Bool
    var x_shape: List[Int]
    var has_x: Bool
    var n_features_in: Int       # -1: not fitted by `fit`
    # GPU column (module note THE TWO COLUMNS): the pinned weights, the resident kept input, the explicit pad's and
    # the grouped route's scratch, the resident weight gradients
    var w_dev: NnDev
    var b_dev: NnDev
    var pinned: Bool             # w_dev / b_dev hold the current weight / bias_ (`_pin_src` is the arrays)
    var x_dev: NnDev
    var x_dev_live: Bool
    var xp_dev: NnDev
    var dxp_dev: NnDev
    var xg_dev: NnDev
    var yg_dev: NnDev
    var dxg_dev: NnDev           # a grouped backward's one group of the (padded) input gradient
    var dx_dev: NnDev            # its whole input gradient, when the caller's is a host buffer
    var o_dev: NnDev
    var gw_dev: NnDev
    var gb_dev: NnDev
    var grads_dev: Bool          # the last backward's gradients are in gw_dev / gb_dev (G3 `_gw_dev` / `_gb_dev`)
    # lane nn-graph2: the kept input when the forward took a DEVICE TENSOR (a session tensor's device words,
    # autograd/session_tensor_io.mojo): read in place by the backward, as Python's layer keeps the DeviceTensor; the
    # caller keeps the tensor alive until the next backward. 0: the kept input is `x` / `x_at` / `x_dev`. Never freed
    # here (the session owns it). GPU column only (on the CPU column a session tensor is host words: `x_at`).
    var x_ext: Int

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
        self.input_shape_error = String("")
        self.weight = List[Float32]()
        self.bias_ = List[Float32]()
        self.grad_weight = List[Float32]()
        self.grad_bias = List[Float32]()
        self.has_grad = False
        self.x = List[Float32]()
        self.x_at = 0
        self.x_mine = False
        self.x_shape = List[Int]()
        self.has_x = False
        self.n_features_in = -1
        self.w_dev = NnDev()
        self.b_dev = NnDev()
        self.pinned = False
        self.x_dev = NnDev()
        self.x_dev_live = False
        self.xp_dev = NnDev()
        self.dxp_dev = NnDev()
        self.xg_dev = NnDev()
        self.yg_dev = NnDev()
        self.dxg_dev = NnDev()
        self.dx_dev = NnDev()
        self.o_dev = NnDev()
        self.gw_dev = NnDev()
        self.gb_dev = NnDev()
        self.grads_dev = False
        self.x_ext = 0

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
        self.pinned = False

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

    def x_read(self) -> Int:
        """The kept input's host address (module note BUFFERS)."""
        return nn_addr(self.x) if self.x_mine else self.x_at

    def keep_view(mut self, x: Int, xs: List[Int]):
        """The caller's input held for the backward as Python holds the array (`_set(fields, "_x", a)`): its address,
        no copy; the caller keeps it alive and unchanged until the next backward."""
        self.x = List[Float32]()
        self.x_mine = False
        self.x_at = x
        self.x_shape = xs.copy()
        self.has_x = True
        self.x_ext = 0

    def keep_owned(mut self, var x: List[Float32], xs: List[Int]):
        """A buffer of the layer's own held for the backward (a row-major copy of a column-major input, a BasicBlock
        intermediate): moved in, no copy."""
        self.x = x^
        self.x_mine = True
        self.x_at = 0
        self.x_shape = xs.copy()
        self.has_x = True
        self.x_ext = 0

    def keep(mut self, x: Int, xs: List[Int], var owned: List[Float32]):
        """`keep_owned` when the member made the input (`owned` holds it), else `keep_view`."""
        if len(owned) > 0:
            self.keep_owned(owned^, xs)
        else:
            self.keep_view(x, xs)

    def take_input(mut self, entry: EntryRef, x: Int, xs: List[Int], var owned: List[Float32]) raises:
        """`backward(grad_out, x)`'s explicit input (`_conv_backward_fields` :556-563): it replaces the kept one; on a
        GPU column it is the resident kept input (one upload, the caller's input)."""
        self.keep(x, xs, owned^)
        comptime if NN_CNN_DEVICE:
            try:
                _ = self.x_dev.put(entry, x, xcnn_size(xs))
            except error:
                raise nn_cnn_py_error(error)
            self.x_dev_live = True

    def weights_changed(mut self):
        """weight / bias_ were replaced (set_weights, load_state_dict, an import): the pinned copy is stale and is
        uploaded again at the next resident call (the door's `_pin_src` identity test)."""
        self.pinned = False

    def pin(mut self, entry: EntryRef) raises:
        """`pin_weights` / `_auto_pin` (conv door :655-716): the weights resident, uploaded once and again only after
        they change. A grouped convolution's weights are read from the host per group (`_res_w_values`: groups == 1
        only), on this route as on Python's. Nothing on the CPU column (the host image pins nothing)."""
        comptime if NN_CNN_DEVICE:
            if self.groups == 1 and not self.pinned:
                _ = self.w_dev.put(entry, nn_addr(self.weight), len(self.weight))
                _ = self.b_dev.put(entry, nn_addr(self.bias_), len(self.bias_))
                self.pinned = True

    def unpin(mut self):
        """`unpin_weights` (conv door :1688): the pin dropped; the next resident call pins again (`_auto_pin`)."""
        self.pinned = False

    def forward(mut self, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
        """The forward of x (N, C, H, W) into y (the shape `out_shape` answers). The caller keeps x (`keep`)."""
        var oshape = self.out_shape(xs)
        comptime if NN_CNN_DEVICE:
            self._forward_dev(entry, x, xs, oshape, y)
        else:
            self._forward_host(entry, x, xs, oshape, y)

    def _forward_host(mut self, entry: EntryRef, x: Int, xs: List[Int], oshape: List[Int], y: Int) raises:
        """The host forward (`xcnn_conv2d_forward_fields` :893-961): the explicit pad into the layer's padded copy,
        then every group over whole buffers (x_cnn/conv_layer_run.mojo `conv_layer_forward_host_run`)."""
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
                                        nn_addr(self.bias_), y, ps, oshape, self.groups, cg, og, self.per_group(), prm)
        except error:
            raise nn_cnn_py_error(error)
        _ = xp^
        _ = self.weight.unsafe_ptr()
        _ = self.bias_.unsafe_ptr()

    def _forward_dev(mut self, entry: EntryRef, x: Int, xs: List[Int], oshape: List[Int], y: Int) raises:
        """The resident forward (`_conv_forward_t` :774-874 on the input's one upload): x uploaded into the layer's
        resident input (kept for the backward), the explicit pad on the device (residency 3), then groups == 1: the
        convolution with the PINNED weights into the host y (residency 7: x, w, b resident); groups > 1: every group
        through the layer's xg / yg slots into the resident output (weight rows from the host, residency 9 inside
        `conv_groups_forward_dev`), read back into y (`xcnn_host_of`)."""
        var ps = conv_run_padded(self.explicit, self.pads, xs)
        var prm = conv_run_words(self.geom(), ps)
        var pad_words = List[Int]()
        if self.explicit:
            pad_words = conv_run_pad_params(xs, self.pads, self.mode, 0)
        try:
            var xh = self.x_dev.put(entry, x, xcnn_size(xs))
            self.x_dev_live = True
            var xph = xh
            if self.explicit:
                xph = self.xp_dev.get(entry, xcnn_size(ps))
            if self.groups == 1:
                self.pin(entry)
                conv_layer_forward_dev_run(entry, xh, xph, self.explicit, pad_words, self.w_dev.handle,
                                           self.b_dev.handle, y, 7, prm)
            else:
                var og = self.outc // self.groups
                var xg = self.xg_dev.get(entry, xcnn_size(ps) // self.groups)
                var yg = self.yg_dev.get(entry, xcnn_size(oshape) // self.groups)
                var o = self.o_dev.get(entry, xcnn_size(oshape))
                conv_layer_groups_forward_dev_run(entry, xh, xph, self.explicit, pad_words, xg, yg, o,
                                                  nn_addr(self.weight), nn_addr(self.bias_), ps, oshape, self.inc,
                                                  self.outc, self.groups, og, self.per_group(), prm)
                pool_run_download(entry, o, y, xcnn_size(oshape))
        except error:
            raise nn_cnn_py_error(error)
        _ = self.weight.unsafe_ptr()
        _ = self.bias_.unsafe_ptr()

    def forward_block(mut self, entry: EntryRef, x_src: Int, x_count: Int, xh: Int, xs: List[Int], yh: Int) raises:
        """`BasicBlock._conv_dev` (:1427-1469, GPU column): a host block input (`x_src`; 0: `xh` holds it) uploaded
        into the block's resident `xh`, then the convolution with the pinned weights into the block's resident `yh`
        (residency 15)."""
        self.pin(entry)
        conv_layer_block_conv_run(entry, x_src, x_count, xh, self.w_dev.handle, self.b_dev.handle, yh, 15,
                                  conv_run_words(self.geom(), xs))

    def backward(mut self, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
        """The backward of the kept input: dx (the input's shape) into the caller's buffer, the weight and bias
        gradients kept (`_save_gradients`: zeros for the bias without one)."""
        if not self.has_x:
            raise Error("RuntimeError: convolution backward needs a prior forward or an explicit x")
        var xs = self.x_shape.copy()
        var expected = self.out_shape(xs)
        try:
            conv_run_check_grad(gs, expected)
        except error:
            raise nn_cnn_py_error(error)
        comptime if NN_CNN_DEVICE:
            if self.groups == 1:
                self._backward_dev(entry, g, xs, dx)
                return
            # grouped: the host gradient up once, every group on the device, dx down once
            try:
                var gh = self.o_dev.put(entry, g, xcnn_size(gs))
                var dxh = self.dx_dev.get(entry, xcnn_size(xs))
                self._backward_groups_dev(entry, gh, gs, xs, dxh)
                pool_run_download(entry, dxh, dx, xcnn_size(xs))
            except error:
                raise nn_cnn_py_error(error)
        else:
            self._backward_host(entry, g, gs, xs, dx)

    def _backward_host(mut self, entry: EntryRef, g: Int, gs: List[Int], xs: List[Int], dx: Int) raises:
        """The host backward (`_conv_backward_host` :312-400, CPU column): the explicit pad of the kept input, every
        group, the pad's backward; the gradients into fresh zeroed blocks."""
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
        var x_addr = self.x_read()
        var xp_addr = nn_addr(xp) if self.explicit else x_addr
        var dxp_addr = nn_addr(dxp) if self.explicit else dx
        try:
            conv_layer_backward_host_run(entry, x_addr, xp_addr, self.explicit, pad_words, nn_addr(self.weight), g,
                                         dxp_addr, nn_addr(dw), nn_addr(db), dx, ps, gs, self.groups, cg, og,
                                         len(self.weight) // self.groups, prm)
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
        self.grads_dev = False
        self.has_grad = True

    def kept_dev(mut self, entry: EntryRef, xs: List[Int]) raises -> Int:
        """The kept input's resident words (GPU column): the device tensor it came as (lane nn-graph2: read in
        place), else the layer's resident copy, uploaded here only when the forward did not leave it there."""
        if self.x_ext != 0:
            return self.x_ext
        if not self.x_dev_live:
            _ = self.x_dev.put(entry, self.x_read(), xcnn_size(xs))
            self.x_dev_live = True
        return self.x_dev.handle

    def _backward_groups_dev(mut self, entry: EntryRef, gh: Int, gs: List[Int], xs: List[Int], dxh: Int) raises:
        """The resident backward of a grouped convolution (`_conv_backward_tensor`, groups > 1): the explicit pad of
        the resident kept input, every group through the layer's xg / yg / dxg slots (its weight rows and its weight
        and bias gradients on the host, as the grouped forward's weight rows are), the pad's backward into the
        resident `dxh`. `gh`: the resident output gradient (extents `gs`)."""
        var ps = conv_run_padded(self.explicit, self.pads, xs)
        var prm = conv_run_words(self.geom(), ps)
        var dw = List[Float32](length=len(self.weight), fill=Float32(0))
        var db = List[Float32](length=self.outc, fill=Float32(0))
        var xh = self.kept_dev(entry, xs)
        var xg = self.xg_dev.get(entry, xcnn_size(ps) // self.groups)
        var gg = self.yg_dev.get(entry, xcnn_size(gs) // self.groups)
        var dxg = self.dxg_dev.get(entry, xcnn_size(ps) // self.groups)
        var xph = xh
        var dxph = dxh
        var pad_words = List[Int]()
        var pad_back = List[Int]()
        if self.explicit:
            xph = self.xp_dev.get(entry, xcnn_size(ps))
            dxph = self.dxp_dev.get(entry, xcnn_size(ps))
            pad_words = conv_run_pad_params(xs, self.pads, self.mode, 0)
            pad_back = conv_run_pad_params(xs, self.pads, self.mode, 1)
        conv_layer_groups_backward_dev_run(entry, xh, xph, self.explicit, pad_words, xg, gh, gg, dxg, dxph,
                                           nn_addr(self.weight), nn_addr(dw), nn_addr(db), ps, gs, self.inc,
                                           self.outc, self.groups, self.outc // self.groups,
                                           len(self.weight) // self.groups, prm, dxh, pad_back)
        _ = self.weight.unsafe_ptr()
        self.grad_weight = dw^
        if self.bias:
            self.grad_bias = db^
        else:
            self.grad_bias = List[Float32](length=self.outc, fill=Float32(0))
        self.grads_dev = False
        self.has_grad = True

    def _backward_dev(mut self, entry: EntryRef, g: Int, xs: List[Int], dx: Int) raises:
        """The resident backward (`_conv_backward_tensor` :444-472, groups == 1, G3): the explicit pad of the resident
        kept input (residency 3), the backward with the pinned weights, the host gradient in and the host dx out, the
        weight gradients into the layer's resident `gw` / `gb` (residency 51; 59 with the padded dxp resident), then
        the pad's backward into the host dx (residency 1). The gradients stay resident until read (`sync`)."""
        var ps = conv_run_padded(self.explicit, self.pads, xs)
        var prm = conv_run_words(self.geom(), ps)
        try:
            var xh = self.kept_dev(entry, xs)
            self.pin(entry)
            var gw = self.gw_dev.get(entry, len(self.weight))
            var gb = self.gb_dev.get(entry, self.outc)
            if self.explicit:
                var xph = self.xp_dev.get(entry, xcnn_size(ps))
                var dxph = self.dxp_dev.get(entry, xcnn_size(ps))
                conv_run_pad_m(entry, xh, xph, 3, conv_run_pad_params(xs, self.pads, self.mode, 0))
                conv_run_backward_m(entry, xph, self.w_dev.handle, g, dxph, gw, gb, 59, prm)
                conv_run_pad_m(entry, dxph, dx, 1, conv_run_pad_params(xs, self.pads, self.mode, 1))
            else:
                conv_run_backward_m(entry, xh, self.w_dev.handle, g, dx, gw, gb, 51, prm)
        except error:
            raise nn_cnn_py_error(error)
        self.grads_dev = True
        self.has_grad = True

    def backward_block(mut self, entry: EntryRef, xh: Int, xs: List[Int], gh: Int, dxh: Int) raises:
        """`_block_conv_backward` (:1211-1266, GPU column, G3): the backward of the block's resident input `xh` with
        the pinned weights, the block's resident gradient `gh` in and `dxh` out, the weight gradients resident
        (residency 63)."""
        self.pin(entry)
        var gw = self.gw_dev.get(entry, len(self.weight))
        var gb = self.gb_dev.get(entry, self.outc)
        conv_run_backward_m(entry, xh, self.w_dev.handle, gh, dxh, gw, gb, 63, conv_run_words(self.geom(), xs))
        self.grads_dev = True
        self.has_grad = True

    def forward_ext(mut self, entry: EntryRef, xh: Int, xs: List[Int], yh: Int) raises:
        """lane nn-graph2: the forward of a DEVICE TENSOR x (`xh`: a session tensor's words, extents `xs` as
        (N, C, H, W)) into the device tensor `yh` (`out_shape(xs)`): Python's `_conv_forward_t` of a DeviceTensor
        (bindings/mojolearn/_cnn_common.py "DEVICE-RESIDENT TENSORS IN AND OUT": the `_m` entries with the
        residency bits of input and output set). groups == 1: the pinned weights, residency 15 (x, w, b, y
        resident; explicit pad on the device, residency 3); groups > 1: every group through the layer's xg / yg
        slots straight into `yh`. x is kept (`x_ext`) for the backward: nothing is uploaded or downloaded. On the
        CPU column a session tensor is host words: the host forward runs on them in place and keeps x's address."""
        var oshape = self.out_shape(xs)
        comptime if NN_CNN_DEVICE:
            var ps = conv_run_padded(self.explicit, self.pads, xs)
            var prm = conv_run_words(self.geom(), ps)
            var pad_words = List[Int]()
            if self.explicit:
                pad_words = conv_run_pad_params(xs, self.pads, self.mode, 0)
            try:
                var xph = xh
                if self.explicit:
                    xph = self.xp_dev.get(entry, xcnn_size(ps))
                if self.groups == 1:
                    self.pin(entry)
                    conv_layer_forward_dev_run(entry, xh, xph, self.explicit, pad_words, self.w_dev.handle,
                                               self.b_dev.handle, yh, 15, prm)
                else:
                    var og = self.outc // self.groups
                    var xg = self.xg_dev.get(entry, xcnn_size(ps) // self.groups)
                    var yg = self.yg_dev.get(entry, xcnn_size(oshape) // self.groups)
                    conv_layer_groups_forward_dev_run(entry, xh, xph, self.explicit, pad_words, xg, yg, yh,
                                                      nn_addr(self.weight), nn_addr(self.bias_), ps, oshape,
                                                      self.inc, self.outc, self.groups, og, self.per_group(), prm)
            except error:
                raise nn_cnn_py_error(error)
            self.keep_ext(xh, xs)
            _ = self.weight.unsafe_ptr()
            _ = self.bias_.unsafe_ptr()
        else:
            self._forward_host(entry, xh, xs, oshape, yh)
            self.keep_ext(xh, xs)

    def keep_ext(mut self, xh: Int, xs: List[Int]):
        """A device tensor's words (extents `xs` as (N, C, H, W)) kept as the backward's input, no copy: the last
        `forward_ext`'s, or the `x` that `backward_tensor(grad_out, x)` names. CPU column: host words, a view."""
        comptime if NN_CNN_DEVICE:
            self.x = List[Float32]()
            self.x_mine = False
            self.x_at = 0
            self.x_shape = xs.copy()
            self.has_x = True
            self.x_ext = xh
            self.x_dev_live = False
        else:
            self.keep_view(xh, xs)

    def backward_ext(mut self, entry: EntryRef, gh: Int, gs: List[Int], dxh: Int) raises:
        """lane nn-graph2: the backward of a DEVICE TENSOR grad_out (`gh`, extents `gs` as (N, C, H, W)) into the
        device tensor `dxh` (the kept input's shape): Python's `_conv_backward_tensor` of a DeviceTensor. groups == 1:
        the kept input (a device tensor `x_ext`, else the layer's resident copy), the pinned weights, residency 63 (x,
        w, g, dx and the weight gradients resident; with an explicit pad: the padded input and dx resident, the pad's
        backward resident, residency 3), the weight gradients resident until read (`sync`); groups > 1:
        `_backward_groups_dev`. CPU column: the host backward in place."""
        if not self.has_x:
            raise Error("RuntimeError: convolution backward needs a prior forward or an explicit x")
        var xs = self.x_shape.copy()
        var expected = self.out_shape(xs)
        try:
            conv_run_check_grad(gs, expected)
        except error:
            raise nn_cnn_py_error(error)
        comptime if NN_CNN_DEVICE:
            try:
                if self.groups > 1:
                    self._backward_groups_dev(entry, gh, gs, xs, dxh)
                    return
                var ps = conv_run_padded(self.explicit, self.pads, xs)
                var prm = conv_run_words(self.geom(), ps)
                var xh = self.kept_dev(entry, xs)
                self.pin(entry)
                var gw = self.gw_dev.get(entry, len(self.weight))
                var gb = self.gb_dev.get(entry, self.outc)
                if self.explicit:
                    var xph = self.xp_dev.get(entry, xcnn_size(ps))
                    var dxph = self.dxp_dev.get(entry, xcnn_size(ps))
                    conv_run_pad_m(entry, xh, xph, 3, conv_run_pad_params(xs, self.pads, self.mode, 0))
                    conv_run_backward_m(entry, xph, self.w_dev.handle, gh, dxph, gw, gb, 63, prm)
                    conv_run_pad_m(entry, dxph, dxh, 3, conv_run_pad_params(xs, self.pads, self.mode, 1))
                else:
                    conv_run_backward_m(entry, xh, self.w_dev.handle, gh, dxh, gw, gb, 63, prm)
            except error:
                raise nn_cnn_py_error(error)
            self.grads_dev = True
            self.has_grad = True
        else:
            self._backward_host(entry, gh, gs, xs, dxh)

    def sync(mut self, entry: EntryRef) raises:
        """`_conv_gradient` (:279-297): resident weight gradients read back once, when a reader needs them (an
        export, state_dict, a digest); zeros for the bias of a layer without one."""
        comptime if NN_CNN_DEVICE:
            if self.grads_dev:
                var dw = List[Float32](length=len(self.weight), fill=Float32(0))
                var db = List[Float32](length=self.outc, fill=Float32(0))
                self.gw_dev.fetch(entry, nn_addr(dw), len(dw))
                if self.bias:
                    self.gb_dev.fetch(entry, nn_addr(db), self.outc)
                self.grad_weight = dw^
                self.grad_bias = db^
                self.grads_dev = False

    def release(mut self, entry: EntryRef) raises:
        """Every resident array of the layer freed (the state's FREE; the owner's finalizer in Python)."""
        comptime if NN_CNN_DEVICE:
            self.w_dev.free(entry)
            self.b_dev.free(entry)
            self.x_dev.free(entry)
            self.xp_dev.free(entry)
            self.dxp_dev.free(entry)
            self.xg_dev.free(entry)
            self.yg_dev.free(entry)
            self.dxg_dev.free(entry)
            self.dx_dev.free(entry)
            self.o_dev.free(entry)
            self.gw_dev.free(entry)
            self.gb_dev.free(entry)
            self.pinned = False
            self.x_dev_live = False
            self.grads_dev = False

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
        self.weights_changed()


def nn_cnn_shape_words(words: List[Float64], at: Int) -> Tuple[List[Int], String]:
    """The input_shape packed at word `at` (x_cnn/nn_cnn_admit.mojo `_put_shape`): rank r >= 0 and its dimensions, or
    -(n + 1) and the n bytes of the refusal a row input's read raises (the door reads input_shape there)."""
    var r = Int(words[at])
    var dims = List[Int]()
    if r >= 0:
        for k in range(r):  # small-loop(the input shape's dimensions)
            dims.append(Int(words[at + 1 + k]))
        return (dims^, String(""))
    var n = -r - 1
    var bytes = List[UInt8](capacity=n)
    for k in range(n):  # small-loop(one refusal text's bytes, once per construction)
        bytes.append(UInt8(Int(words[at + 1 + k])))
    return (dims^, String(unsafe_from_utf8=bytes^))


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
    var shape = nn_cnn_shape_words(words, at + 19)
    c.input_shape = shape[0].copy()
    c.input_shape_error = shape[1].copy()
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
    var idx: List[Int32]         # `_idx_host`: the winners of the last max forward (a GPU column: their read-back)
    var idx_shape: List[Int]
    var has_idx: Bool
    var idx_ready: Bool          # `idx` holds the current winners
    var idx_dev: NnDev           # GPU column: the resident winners (`_idx_dev`, the owner's "idx" slot)
    var idx_on_dev: Bool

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
        self.idx_ready = False
        self.idx_dev = NnDev()
        self.idx_on_dev = False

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
        """`xcnn_maxpool_forward` / `xcnn_avgpool_forward` of x (N, C, H, W) into y; the max pool keeps its winners:
        on the host (`_idx_host`, CPU column) or in its resident "idx" array (the door's mixed route, residency 4:
        x and y host, the winners resident; GPU column)."""
        var prm = self.words(xs)
        var oshape = self.out_shape(xs)
        nn_zero(y, xcnn_size(oshape))
        try:
            if self.maxed:
                comptime if NN_CNN_DEVICE:
                    var h = self.idx_dev.get(entry, xcnn_size(oshape))
                    pool_run_max_forward_m(entry, 4, x, y, h, prm)
                    self.idx_on_dev = True
                    self.idx_ready = False
                else:
                    var idx = List[Int32](length=xcnn_size(oshape), fill=Int32(0))
                    pool_run_max_forward(entry, x, y, nn_addr_i32(idx), prm)
                    self.idx = idx^
                    self.idx_ready = True
                self.idx_shape = oshape.copy()
                self.has_idx = True
            else:
                pool_run_avg_forward(entry, x, y, prm)
        except error:
            raise nn_cnn_py_error(error)
        self.x_shape = xs.copy()
        self.has_x = True

    def backward(mut self, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
        """`_pool_backward2d` (:496-602): the gradient (the pool's output shape) into dx (the saved input's shape);
        the max pool against its resident winners (residency 2, GPU column) or its host ones."""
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
            comptime if NN_CNN_DEVICE:
                if self.idx_on_dev:
                    pool_run_max_backward_m(entry, 2, g, self.idx_dev.handle, dx, prm)
                    return
            pool_run_max_backward(entry, g, nn_addr_i32(self.idx), dx, prm)
            _ = self.idx.unsafe_ptr()
        except error:
            raise nn_cnn_py_error(error)

    def forward_ext(mut self, entry: EntryRef, xh: Int, xs: List[Int], yh: Int) raises:
        """leftovers3: the forward of a DEVICE TENSOR x (`xh`: a session tensor's words, extents `xs` as (N, C, H, W))
        into the device tensor `yh`: Python's pool given a DeviceTensor (the door's `_max_forward_res` /
        `_avg_forward_res`: x, y and the max pool's winners resident, residency 7; the average pool's 3). Nothing is
        uploaded or downloaded. CPU column: a session tensor is host words, the host forward runs on them."""
        comptime if NN_CNN_DEVICE:
            var prm = self.words(xs)
            var oshape = self.out_shape(xs)
            try:
                if self.maxed:
                    var h = self.idx_dev.get(entry, xcnn_size(oshape))
                    pool_run_max_forward_m(entry, 7, xh, yh, h, prm)
                    self.idx_on_dev = True
                    self.idx_ready = False
                    self.idx_shape = oshape.copy()
                    self.has_idx = True
                else:
                    pool_run_avg_forward_m(entry, 3, xh, yh, prm)
            except error:
                raise nn_cnn_py_error(error)
            self.x_shape = xs.copy()
            self.has_x = True
        else:
            self.forward(entry, xh, xs, yh)

    def backward_ext(mut self, entry: EntryRef, gh: Int, gs: List[Int], dxh: Int) raises:
        """leftovers3: the backward of a DEVICE TENSOR gradient (`gh`, extents `gs` as (N, C, H, W)) into the device
        tensor `dxh` (the saved input's shape): the door's resident branch of `_pool_backward2d` (max against the
        resident winners, residency 7; host winners after an `indices_` set, 5; average 3). CPU column: the host
        backward in place."""
        comptime if NN_CNN_DEVICE:
            if not self.has_x:
                raise Error("RuntimeError: pool backward requires forward first")
            var shape = self.x_shape.copy()
            try:
                pool_run_check_saved(shape)
                var prm = self.words(shape)
                var expected = pool_run_out_words(prm, shape)
                pool_run_check_shape(gs, expected)
                if not self.maxed:
                    pool_run_avg_backward_m(entry, 3, gh, dxh, prm)
                    return
                if not self.has_idx:
                    raise Error("RuntimeError: max pool backward requires saved indices")
                pool_run_check_shape(self.idx_shape, expected)
                if self.idx_on_dev:
                    pool_run_max_backward_m(entry, 7, gh, self.idx_dev.handle, dxh, prm)
                else:
                    pool_run_max_backward_m(entry, 5, gh, nn_addr_i32(self.idx), dxh, prm)
                    _ = self.idx.unsafe_ptr()
            except error:
                raise nn_cnn_py_error(error)
        else:
            self.backward(entry, gh, gs, dxh)

    def sync(mut self, entry: EntryRef) raises:
        """`indices_`'s read (`_layer_indices`): the resident winners read back once, when a reader needs them."""
        comptime if NN_CNN_DEVICE:
            if self.has_idx and self.idx_on_dev and not self.idx_ready:
                var n = xcnn_size(self.idx_shape)
                var words = List[Int32](length=n, fill=Int32(0))
                self.idx_dev.fetch(entry, nn_addr_i32(words), n)
                self.idx = words^
                self.idx_ready = True

    def set_indices(mut self, var words: List[Int32]):
        """The `indices_` setter: the host winners, no resident copy (`_idx_dev = None`)."""
        self.idx = words^
        self.idx_ready = True
        self.idx_on_dev = False

    def release(mut self, entry: EntryRef) raises:
        comptime if NN_CNN_DEVICE:
            self.idx_dev.free(entry)
            self.idx_on_dev = False


def nn_cnn_pool_new(kind: Int, words: List[Float64]) -> NnCnnPool:
    """A pool from its NEW words (x_cnn/nn_cnn_admit.mojo)."""
    var p = NnCnnPool()
    p.kind = kind
    p.one = kind == NN_CNN_MAXPOOL1D or kind == NN_CNN_AVGPOOL1D
    p.maxed = kind == NN_CNN_MAXPOOL2D or kind == NN_CNN_MAXPOOL1D
    p.settings = PoolSettings(Int(words[1]), Int(words[2]), Int(words[3]), Int(words[4]), Int(words[5]),
                              Int(words[6]), Int(words[7]), Int(words[8]), words[10] != 0.0, words[9] != 0.0,
                              Int(words[11]))
    p.input_shape = nn_cnn_shape_words(words, 12)[0].copy()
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
    var input_shape_error: String
    var weight: List[Float32]         # gamma, ones
    var bias_: List[Float32]          # beta, zeros
    var running_mean: List[Float32]   # empty without track_running_stats (Python's None)
    var running_var: List[Float32]
    var tracked: Int                  # num_batches_tracked_
    var training: Bool
    # the last forward (`_x` (N, C, HW) or `_xdev`, `_aux`, `_shape`, `_mode`, `_x3shape`): the kept input as the
    # convolution's (x_read: CPU column), or the resident one (`xh`: GPU column)
    var x: List[Float32]
    var x_at: Int
    var x_mine: Bool
    var x3: List[Int]
    var shape: List[Int]
    var aux: List[Float32]
    var stats: Bool
    var has_x: Bool
    var grad_weight: List[Float32]
    var grad_bias: List[Float32]
    var has_grad: Bool
    # GPU column (G3 `_forward_res`): the resident input, the running block and the two aux blocks of the layer's owner
    var x_dev: NnDev
    var xh: Int                       # the resident input of the last forward (x_dev's, or a BasicBlock slot's)
    var run_dev: NnDev
    var run_live: Bool                # run_dev holds the running statistics (`_run_dev`)
    var run_stale: Bool               # the host running statistics are older than run_dev's (`_run_stale`)
    var aux_dev0: NnDev
    var aux_dev1: NnDev
    var aux_k: Int                    # `_aux_k`: the aux slot of the last forward
    var aux_live: Bool                # `_aux_dev`
    var grad_slot: Int                # `_g_dev`: the aux slot holding the last backward's gradients, -1 none

    def __init__(out self):
        self.kind = 6
        self.features = 0
        self.eps = 1e-5
        self.momentum = 0.1
        self.momentum_none = False
        self.affine = True
        self.track = True
        self.input_shape = List[Int]()
        self.input_shape_error = String("")
        self.weight = List[Float32]()
        self.bias_ = List[Float32]()
        self.running_mean = List[Float32]()
        self.running_var = List[Float32]()
        self.tracked = 0
        self.training = True
        self.x = List[Float32]()
        self.x_at = 0
        self.x_mine = False
        self.x3 = List[Int]()
        self.shape = List[Int]()
        self.aux = List[Float32]()
        self.stats = True
        self.has_x = False
        self.grad_weight = List[Float32]()
        self.grad_bias = List[Float32]()
        self.has_grad = False
        self.x_dev = NnDev()
        self.xh = 0
        self.run_dev = NnDev()
        self.run_live = False
        self.run_stale = False
        self.aux_dev0 = NnDev()
        self.aux_dev1 = NnDev()
        self.aux_k = 1
        self.aux_live = False
        self.grad_slot = -1

    def init_arrays(mut self):
        """`_bn_init`'s arrays: weight ones, bias zeros, running mean zeros and variance ones (tracked only)."""
        var c = self.features
        self.weight = List[Float32](length=c, fill=Float32(1))
        self.bias_ = List[Float32](length=c, fill=Float32(0))
        if self.track:
            self.init_running()

    def init_running(mut self):
        """The running mean zeros and the running variance ones (a layer that tracks them: the caller asks)."""
        self.running_mean = List[Float32](length=self.features, fill=Float32(0))
        self.running_var = List[Float32](length=self.features, fill=Float32(1))

    def dims(self, shape: List[Int]) raises -> List[Int]:
        """`_nchw(x)`: (N, C, HW) with the layer's refusals."""
        try:
            return bn_run_host_dims(shape, self.features)
        except error:
            raise nn_cnn_py_error(error)

    def _prep_aux(mut self, c: Int, mut aux: List[Float32]) -> Bool:
        """`_prep`'s scalar part and its aux block written into `aux` (bn_run_aux_count(c) words; the counter moves
        here; gamma and beta copied in); answers whether the batch statistics normalize."""
        var prep = bn_run_prep(BnSettings(c, self.eps, self.training, self.track,
                                          self.tracked if self.training and self.track else 0,
                                          not self.momentum_none, self.momentum))
        if prep.counted:
            self.tracked = prep.tracked
        bn_run_aux_head(nn_addr(aux), self.eps, prep.factor)
        for k in range(c):  # small-loop(gamma and beta words: one per channel, the door's `xcnn_put_f32`)
            aux[2 + 5 * c + k] = self.weight[k]
            aux[2 + 6 * c + k] = self.bias_[k]
        return prep.batch_stats

    def forward(mut self, entry: EntryRef, x: Int, shape: List[Int], y: Int) raises:
        """`_bn_forward_admitted` (:336-409). CPU column: the host route (`_prep`, the forward entry, `_finish`: the
        running statistics of a tracked training forward); the caller keeps x (`keep`). GPU column: x uploaded into
        the layer's resident input first (before the counter moves, as the door's mixed route), then
        `forward_res` into the host y. y has x's shape."""
        var dims = self.dims(shape)
        var n = dims[0]
        var c = dims[1]
        var hw = dims[2]
        comptime if NN_CNN_DEVICE:
            var xh = 0
            try:
                xh = self.x_dev.put(entry, x, n * c * hw)
            except error:
                raise nn_cnn_py_error(error)
            self.forward_res(entry, xh, y, n, c, hw, False)
            self.shape = shape.copy()
            self.has_x = True
            return
        var aux = List[Float32](length=bn_run_aux_count(c), fill=Float32(0))
        var batch_stats = self._prep_aux(c, aux)
        var running = List[Float32](length=2 * c, fill=Float32(0))
        if self.track:
            for k in range(c):  # small-loop(the running block: one word per channel, `_running`'s concatenation)
                running[k] = self.running_mean[k]
                running[c + k] = self.running_var[k]
        else:
            bn_run_untracked_running(nn_addr(running), c)
        try:
            bn_run_forward(entry, x, y, nn_addr(running), nn_addr(aux), n, c, hw, batch_stats)
        except error:
            raise nn_cnn_py_error(error)
        if self.training and self.track:
            for k in range(c):  # small-loop(the running statistics: one word per channel, `_set_running`)
                self.running_mean[k] = running[k]
                self.running_var[k] = running[c + k]
        self.aux = aux^
        self.stats = batch_stats
        self.x3 = [n, c, hw]
        self.shape = shape.copy()
        _ = running^

    def forward_res(mut self, entry: EntryRef, xh: Int, y: Int, n: Int, c: Int, hw: Int, dev_y: Bool) raises:
        """`xcnn_bn_forward_dev` (:303-325) on the resident input `xh` into `y` (resident when `dev_y`). Tracked:
        `_forward_res` (:250-300, G3): the aux slot alternates (`_aux_k`), unread gradients in the slot this forward
        reuses are read back first (`_grads_host`), the running block uploaded only when it is not resident
        (`_run_dev`), the forward entry copying the host aux block into the resident one (residency 13 / 15), the
        running statistics left resident and stale on the host after a training forward (`_run_stale`).
        Untracked: the host running and aux blocks (residency 1 / 3)."""
        var aux = List[Float32](length=bn_run_aux_count(c), fill=Float32(0))
        var batch_stats = self._prep_aux(c, aux)
        try:
            if self.track:
                var k = 1 - self.aux_k
                if self.grad_slot == k:
                    self.grads_host(entry)
                var ah = self.aux_dev0.get(entry, len(aux)) if k == 0 else self.aux_dev1.get(entry, len(aux))
                if not self.run_live:
                    var running = List[Float32](length=2 * c, fill=Float32(0))
                    for i in range(c):  # small-loop(the running block: one word per channel, `_running`)
                        running[i] = self.running_mean[i]
                        running[c + i] = self.running_var[i]
                    _ = self.run_dev.put(entry, nn_addr(running), 2 * c)
                    _ = running^
                    self.run_live = True
                bn_run_forward_m(entry, xh, y, self.run_dev.handle, ah, 15 if dev_y else 13, n, c, hw, batch_stats,
                                 nn_addr(aux))
                if self.training:
                    self.run_stale = True
                self.aux_k = k
                self.aux_live = True
            else:
                self.aux_live = False
                var running = List[Float32](length=2 * c, fill=Float32(0))
                bn_run_untracked_running(nn_addr(running), c)
                bn_run_forward_m(entry, xh, y, nn_addr(running), nn_addr(aux), 3 if dev_y else 1, n, c, hw,
                                 batch_stats, 0)
                _ = running^
        except error:
            raise nn_cnn_py_error(error)
        self.aux = aux^
        self.stats = batch_stats
        self.x3 = [n, c, hw]
        self.xh = xh

    def forward_ext(mut self, entry: EntryRef, xh: Int, xs: List[Int], yh: Int) raises:
        """leftovers3: the forward of a DEVICE TENSOR x (`xh`, a session tensor's words) into the device tensor `yh`:
        Python's BatchNorm given a DeviceTensor (`_device_io`: `_forward_dev` with input and output resident, the
        door's `forward_res` with a resident y). x is kept as the resident input of the backward (borrowed until the
        next backward). CPU column: the host forward on the session's host words, x kept as a view."""
        comptime if NN_CNN_DEVICE:
            var dims = self.dims(xs)
            self.forward_res(entry, xh, yh, dims[0], dims[1], dims[2], True)
            self.shape = xs.copy()
            self.has_x = True
        else:
            self.forward(entry, xh, xs, yh)
            self.keep(xh, List[Float32]())

    def backward_ext(mut self, entry: EntryRef, gh: Int, g_count: Int, dxh: Int) raises:
        """leftovers3: the backward of a DEVICE TENSOR gradient (`gh`) into the device tensor `dxh` (`_backward_dev`:
        `backward_res` with g and dx resident). CPU column: the host backward in place."""
        comptime if NN_CNN_DEVICE:
            if not self.has_x:
                raise Error("RuntimeError: call forward before backward")
            try:
                bn_run_dx_shape_check(g_count, xcnn_size(self.x3))
                bn_run_check_saved(self.x3, self.features)
            except error:
                raise nn_cnn_py_error(error)
            self.backward_res(entry, gh, dxh, True, True)
        else:
            self.backward(entry, gh, g_count, dxh)

    def forward_block(mut self, entry: EntryRef, xh: Int, yh: Int, shape: List[Int]) raises:
        """`BasicBlock._bn_dev` (:1472-1489, GPU column): the block's resident `xh` into its resident `yh`."""
        var n = shape[0]
        var c = shape[1]
        var hw = conv_run_spatial(shape)
        conv_run_check_channels(c, self.features)
        self.forward_res(entry, xh, yh, n, c, hw, True)
        self.shape = shape.copy()
        self.has_x = True

    def x_read(self) -> Int:
        return nn_addr(self.x) if self.x_mine else self.x_at

    def keep(mut self, x: Int, var owned: List[Float32]):
        """The forward's input held for the backward (module note BUFFERS): the caller's buffer (borrowed until the
        next backward), or the member's own copy / a BasicBlock intermediate (`owned`, moved in)."""
        if len(owned) > 0:
            self.x = owned^
            self.x_mine = True
            self.x_at = 0
        else:
            self.x = List[Float32]()
            self.x_mine = False
            self.x_at = x
        self.has_x = True

    def backward(mut self, entry: EntryRef, g: Int, g_count: Int, dx: Int) raises:
        """`_bn_backward_admitted` (:509-539): the gradient (the saved activation's size) into dx (the forward input's
        shape). CPU column: `_backward_execute`'s host route over the kept input and a copy of the saved aux block
        (`_backward_grads`: zeros without affine). GPU column: `backward_res` against the resident input (a host
        gradient and a host dx)."""
        if not self.has_x:
            raise Error("RuntimeError: call forward before backward")
        try:
            bn_run_dx_shape_check(g_count, xcnn_size(self.x3))
            bn_run_check_saved(self.x3, self.features)
        except error:
            raise nn_cnn_py_error(error)
        comptime if NN_CNN_DEVICE:
            self.backward_res(entry, g, dx, False, False)
            return
        var c = self.features
        var aux = self.aux.copy()
        nn_zero(dx, xcnn_size(self.x3))
        try:
            bn_run_backward(entry, self.x_read(), g, dx, nn_addr(aux), 0, False, self.x3, c, 1 if self.stats else 0)
        except error:
            raise nn_cnn_py_error(error)
        _ = self.x.unsafe_ptr()
        self._grads_from(aux)

    def _grads_from(mut self, aux: List[Float32]):
        """`_backward_grads`: dgamma, dbeta from an aux block (zeros without affine)."""
        var c = self.features
        var gb = List[Float32](length=c, fill=Float32(0))
        var gw = List[Float32](length=c, fill=Float32(0))
        if self.affine:
            for k in range(c):  # small-loop(the parameter gradients: one word per channel, the door's slices)
                gb[k] = aux[2 + 3 * c + k]
                gw[k] = aux[2 + 4 * c + k]
        self.grad_bias = gb^
        self.grad_weight = gw^
        self.grad_slot = -1
        self.has_grad = True

    def backward_res(mut self, entry: EntryRef, g: Int, dx: Int, dev_g: Bool, dev_dx: Bool) raises:
        """`_backward_execute` (:446-506) on the resident input: tracked with a resident aux (G3), the `_m` backward
        against that aux slot (residency 8 | x | g | dx), the gradients left in the slot until read (`_g_dev`);
        otherwise against a host copy of the saved aux block, the gradients read from it."""
        var c = self.features
        try:
            bn_run_check_saved(self.x3, c)
            if self.aux_live and self.track:
                var k = self.aux_k
                self.grad_slot = -1
                var ah = self.aux_dev0.handle if k == 0 else self.aux_dev1.handle
                bn_run_backward_routed(entry, self.xh, g, dx, ah, True, True, dev_g, dev_dx, self.x3, c,
                                       1 if self.stats else 0)
                self.grad_slot = k
                self.has_grad = True
                return
            var aux = self.aux.copy()
            bn_run_backward_routed(entry, self.xh, g, dx, nn_addr(aux), False, True, dev_g, dev_dx, self.x3, c,
                                   1 if self.stats else 0)
            self._grads_from(aux)
        except error:
            raise nn_cnn_py_error(error)

    def grads_host(mut self, entry: EntryRef) raises:
        """`_grads_host` (:169-186): the pending resident dgamma / dbeta read back (one aux block), the pending mark
        dropped first."""
        comptime if NN_CNN_DEVICE:
            if self.grad_slot < 0:
                return
            var slot = self.grad_slot
            self.grad_slot = -1
            var n = bn_run_aux_count(self.features)
            var aux = List[Float32](length=n, fill=Float32(0))
            if slot == 0:
                self.aux_dev0.fetch(entry, nn_addr(aux), n)
            else:
                self.aux_dev1.fetch(entry, nn_addr(aux), n)
            self._grads_from(aux)

    def sync(mut self, entry: EntryRef) raises:
        """`_sync_running` (:125-141) and `_grads_host`: the resident running statistics and pending gradients read
        back once, when a reader needs them (an export, state_dict, a digest, an import that writes part of them)."""
        comptime if NN_CNN_DEVICE:
            if self.run_stale and self.run_live and self.track:
                var c = self.features
                var r = List[Float32](length=2 * c, fill=Float32(0))
                self.run_dev.fetch(entry, nn_addr(r), 2 * c)
                for k in range(c):  # small-loop(the running statistics: one word per channel, the door's slices)
                    self.running_mean[k] = r[k]
                    self.running_var[k] = r[c + k]
            self.run_stale = False
            self.grads_host(entry)

    def running_changed(mut self):
        """The host running statistics were replaced (an import, load_state_dict; after `sync`): the resident block
        is uploaded again at the next forward (`_run_dev = None`)."""
        self.run_live = False
        self.run_stale = False

    def release(mut self, entry: EntryRef) raises:
        comptime if NN_CNN_DEVICE:
            self.x_dev.free(entry)
            self.run_dev.free(entry)
            self.aux_dev0.free(entry)
            self.aux_dev1.free(entry)
            self.run_live = False
            self.aux_live = False
            self.grad_slot = -1


def nn_cnn_bn_new(kind: Int, words: List[Float64]) -> NnCnnBn:
    var b = NnCnnBn()
    b.kind = kind
    b.features = Int(words[1])
    b.eps = words[2]
    b.momentum = words[3]
    b.momentum_none = words[4] != 0.0
    b.affine = words[5] != 0.0
    b.track = words[6] != 0.0
    var shape = nn_cnn_shape_words(words, 7)
    b.input_shape = shape[0].copy()
    b.input_shape_error = shape[1].copy()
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
    var mask_ready: Bool          # `mask` holds the current mask
    var mask_dev: NnDev           # GPU column: the resident mask (`_mask_dev`, the owner's "mask" slot)
    var mask_on_dev: Bool

    def __init__(out self):
        self.p = 0.5
        self.seed = 0
        self.calls = 0
        self.training = True
        self.input_shape = List[Int]()
        self.mask = List[Float32]()
        self.mask_shape = List[Int]()
        self.has_mask = False
        self.mask_ready = False
        self.mask_dev = NnDev()
        self.mask_on_dev = False

    def forward(mut self, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
        """`xcnn_dropout_forward` (:715-764): eval mode copies x (and drops the mask); a training forward draws the
        mask of (random_state, the call count), advances the count and keeps the mask: on the host (CPU column) or in
        its resident "mask" array (the door's mixed route, residency 4; GPU column)."""
        var count = xcnn_size(xs)
        if not self.training:
            self.has_mask = False
            self.mask_on_dev = False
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
        nn_zero(y, count)
        try:
            comptime if NN_CNN_DEVICE:
                var h = self.mask_dev.get(entry, count)
                pool_run_dropout_m(entry, 4, x, y, h, prm, self.p)
                self.mask_on_dev = True
                self.mask_ready = False
            else:
                var mask = List[Float32](length=count, fill=Float32(0))
                pool_run_dropout(entry, x, y, nn_addr(mask), prm, self.p)
                self.mask = mask^
                self.mask_ready = True
        except error:
            raise nn_cnn_py_error(error)
        self.mask_shape = xs.copy()
        self.has_mask = True

    def backward(mut self, entry: EntryRef, g: Int, count: Int, dx: Int) raises:
        """`xcnn_dropout_backward` (:1034-1104): without a mask the gradient is copied; else the mask's size must be
        the gradient's and dx = g * mask (against the resident mask, residency 2, or the host one)."""
        if not self.has_mask:
            if count > 0:
                unsafe_memcpy(dest=NnF32P(unsafe_from_address=dx), src=NnF32P(unsafe_from_address=g), count=count)
            return
        try:
            comptime if NN_CNN_DEVICE:
                if self.mask_on_dev:
                    pool_run_check_count(count, xcnn_size(self.mask_shape))
                    pool_run_mask_m(entry, 2, g, self.mask_dev.handle, dx, count)
                    return
            pool_run_check_count(len(self.mask), count)
            pool_run_mul(entry, g, nn_addr(self.mask), dx, count)
        except error:
            raise nn_cnn_py_error(error)
        _ = self.mask.unsafe_ptr()

    def forward_ext(mut self, entry: EntryRef, xh: Int, xs: List[Int], yh: Int) raises:
        """leftovers3: a TRAINING forward of a DEVICE TENSOR x into the device tensor `yh` (the door's resident branch:
        x, y and the mask resident, residency 7; every y and mask word stored). Eval mode answers x itself (the
        member: no new tensor, as Python returns x reshaped). CPU column: the host forward on the session's words."""
        comptime if NN_CNN_DEVICE:
            var count = xcnn_size(xs)
            var s4 = List[Int]()
            try:
                s4 = pool_run_dropout_shape(xs)
            except error:
                raise nn_cnn_py_error(error)
            var prm = pool_run_dropout_words(self.p, self.seed, self.calls, s4[0], s4[1], s4[2] * s4[3])
            self.calls += 1
            try:
                var h = self.mask_dev.get(entry, count)
                pool_run_dropout_m(entry, 7, xh, yh, h, prm, self.p)
                self.mask_on_dev = True
                self.mask_ready = False
            except error:
                raise nn_cnn_py_error(error)
            self.mask_shape = xs.copy()
            self.has_mask = True
        else:
            self.forward(entry, xh, xs, yh)

    def backward_ext(mut self, entry: EntryRef, gh: Int, count: Int, dxh: Int) raises:
        """leftovers3: the backward of a DEVICE TENSOR gradient against the mask (resident: residency 7; a host mask
        after a `mask_` set: 5) into the device tensor `dxh`. Without a mask the member answers g itself. CPU column:
        the host backward in place."""
        comptime if NN_CNN_DEVICE:
            try:
                if self.mask_on_dev:
                    pool_run_check_count(count, xcnn_size(self.mask_shape))
                    pool_run_mask_m(entry, 7, gh, self.mask_dev.handle, dxh, count)
                else:
                    pool_run_check_count(len(self.mask), count)
                    pool_run_mask_m(entry, 5, gh, nn_addr(self.mask), dxh, count)
                    _ = self.mask.unsafe_ptr()
            except error:
                raise nn_cnn_py_error(error)
        else:
            self.backward(entry, gh, count, dxh)

    def sync(mut self, entry: EntryRef) raises:
        """`mask_`'s read (`xcnn_dropout_mask`): the resident mask read back once, when a reader needs it."""
        comptime if NN_CNN_DEVICE:
            if self.has_mask and self.mask_on_dev and not self.mask_ready:
                var n = xcnn_size(self.mask_shape)
                var words = List[Float32](length=n, fill=Float32(0))
                self.mask_dev.fetch(entry, nn_addr(words), n)
                self.mask = words^
                self.mask_ready = True

    def set_mask(mut self, var words: List[Float32]):
        """The `mask_` setter: the host mask, no resident copy (`_mask_dev = None`)."""
        self.mask = words^
        self.mask_ready = True
        self.mask_on_dev = False

    def release(mut self, entry: EntryRef) raises:
        comptime if NN_CNN_DEVICE:
            self.mask_dev.free(entry)
            self.mask_on_dev = False


def nn_cnn_dropout_new(words: List[Float64], seed: UInt64) -> NnCnnDropout:
    """A Dropout2d from its NEW words and its resolved seed (the masks' key; the call count is their counter)."""
    var d = NnCnnDropout()
    d.p = words[1]
    d.seed = seed
    d.input_shape = nn_cnn_shape_words(words, 5)[0].copy()
    return d^


# ---------------------------------------------------------------------------------------------------------------
# the adaptive pools


struct NnCnnAdaptive(Copyable, Movable, Defaultable):
    """An AdaptiveAvgPool2d / AdaptiveMaxPool2d layer's fields (`xcnn_adaptive_init`); a dividing output size runs
    the plain pool of kernel = stride = input / output (`_pool_for`, the door's inner layer, KEPT across calls while
    its kernel holds), any other the adaptive entry."""
    var maxed: Bool
    var oh: Int
    var ow: Int
    var input_shape: List[Int]
    var x_shape: List[Int]       # `_xshape`
    var has_x: Bool
    var inner: NnCnnPool         # the dividing route's pool (`_layer`)
    var has_inner: Bool
    var idx: List[Int32]         # the winners of the last max forward (`_idx_host`; the inner pool's when dividing)
    var idx_shape: List[Int]
    var has_idx: Bool
    var idx_ready: Bool          # `idx` holds the current winners
    var idx_dev: NnDev           # GPU column: the adaptive entry's resident winners (the owner's "idx" slot)
    var idx_on_dev: Bool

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
        self.idx_ready = False
        self.idx_dev = NnDev()
        self.idx_on_dev = False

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
        """`xcnn_adaptive_forward` (:845-963): the dividing route through the kept inner pool (made again only when
        its kernel changes), else the adaptive entry (GPU column: `pool_run_adaptive_m`, the winners resident for the
        max kind, residency 4; CPU column: the host entry)."""
        var oshape = self.out_shape(xs)
        self.x_shape = xs.copy()
        self.has_x = True
        self.has_idx = False
        self.idx_ready = False
        self.idx_on_dev = False
        var o: List[Int] = [self.oh, self.ow]
        if pool_run_adaptive_divides(xs, o):
            var k = pool_run_adaptive_kernel(xs, o)
            if not (self.has_inner and self.inner.settings.kh == k[0] and self.inner.settings.kw == k[1]):
                self.inner.release(entry)
                var inner = NnCnnPool()
                inner.kind = NN_CNN_MAXPOOL2D if self.maxed else NN_CNN_AVGPOOL2D
                inner.maxed = self.maxed
                inner.settings = PoolSettings(k[0], k[1], k[0], k[1], 0, 0, 1, 1, True, False, 0)
                self.inner = inner^
            self.has_inner = True
            self.inner.forward(entry, x, xs, y)
            if self.maxed:
                self.idx_shape = self.inner.idx_shape.copy()
                self.has_idx = True
            return
        if self.has_inner:
            self.inner.release(entry)
            self.has_inner = False
        var prm = pool_run_adaptive_words(xs, o, self.maxed, False)
        nn_zero(y, xcnn_size(oshape))
        try:
            comptime if NN_CNN_DEVICE:
                var h = 0
                if self.maxed:
                    h = self.idx_dev.get(entry, xcnn_size(oshape))
                pool_run_adaptive_m(entry, 4 if self.maxed else 0, x, y, h, prm)
                self.idx_on_dev = self.maxed
            else:
                var idx = List[Int32](length=xcnn_size(oshape), fill=Int32(0))
                pool_run_adaptive(entry, x, y, nn_addr_i32(idx), prm)
                if self.maxed:
                    self.idx = idx^
                    self.idx_ready = True
        except error:
            raise nn_cnn_py_error(error)
        if self.maxed:
            self.idx_shape = oshape.copy()
            self.has_idx = True

    def backward(mut self, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
        """`xcnn_adaptive_backward` (:1202-1264): the dividing route is the inner pool's backward; otherwise the
        adaptive entry's backward words over the kept winners (resident: bit 4; host) for the max kind, a scratch
        index block (host entry) or none (`_m` entry) for the average one."""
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
                comptime if NN_CNN_DEVICE:
                    if self.idx_on_dev:
                        pool_run_adaptive_m(entry, 4, g, dx, self.idx_dev.handle, prm)
                    else:
                        pool_run_adaptive_m(entry, 0, g, dx, nn_addr_i32(self.idx), prm)
                else:
                    pool_run_adaptive(entry, g, dx, nn_addr_i32(self.idx), prm)
                _ = self.idx.unsafe_ptr()
            else:
                comptime if NN_CNN_DEVICE:
                    pool_run_adaptive_m(entry, 0, g, dx, 0, prm)
                else:
                    var scratch = List[Int32](length=xcnn_size(expected), fill=Int32(0))
                    pool_run_adaptive(entry, g, dx, nn_addr_i32(scratch), prm)
                    _ = scratch^
        except error:
            raise nn_cnn_py_error(error)

    def forward_ext(mut self, entry: EntryRef, xh: Int, xs: List[Int], yh: Int) raises:
        """leftovers3: the forward of a DEVICE TENSOR x into the device tensor `yh` (the door's `xcnn_adaptive_forward`
        of a DeviceTensor): the dividing route through the kept inner pool's resident forward, else the adaptive entry
        with x and y resident (residency 3, | 4 the max kind's resident winners). CPU column: the host forward."""
        comptime if NN_CNN_DEVICE:
            var oshape = self.out_shape(xs)
            self.x_shape = xs.copy()
            self.has_x = True
            self.has_idx = False
            self.idx_ready = False
            self.idx_on_dev = False
            var o: List[Int] = [self.oh, self.ow]
            if pool_run_adaptive_divides(xs, o):
                var k = pool_run_adaptive_kernel(xs, o)
                if not (self.has_inner and self.inner.settings.kh == k[0] and self.inner.settings.kw == k[1]):
                    self.inner.release(entry)
                    var inner = NnCnnPool()
                    inner.kind = NN_CNN_MAXPOOL2D if self.maxed else NN_CNN_AVGPOOL2D
                    inner.maxed = self.maxed
                    inner.settings = PoolSettings(k[0], k[1], k[0], k[1], 0, 0, 1, 1, True, False, 0)
                    self.inner = inner^
                self.has_inner = True
                self.inner.forward_ext(entry, xh, xs, yh)
                if self.maxed:
                    self.idx_shape = self.inner.idx_shape.copy()
                    self.has_idx = True
                return
            if self.has_inner:
                self.inner.release(entry)
                self.has_inner = False
            var prm = pool_run_adaptive_words(xs, o, self.maxed, False)
            try:
                var h = 0
                if self.maxed:
                    h = self.idx_dev.get(entry, xcnn_size(oshape))
                pool_run_adaptive_m(entry, 7 if self.maxed else 3, xh, yh, h, prm)
                self.idx_on_dev = self.maxed
            except error:
                raise nn_cnn_py_error(error)
            if self.maxed:
                self.idx_shape = oshape.copy()
                self.has_idx = True
        else:
            self.forward(entry, xh, xs, yh)

    def backward_ext(mut self, entry: EntryRef, gh: Int, gs: List[Int], dxh: Int) raises:
        """leftovers3: the backward of a DEVICE TENSOR gradient into the device tensor `dxh`: the inner pool's resident
        backward on the dividing route, else the adaptive entry's backward words with g and dx resident (residency 3,
        | 4 resident winners: the door's `(3 if tensor else 0) | hbit`). CPU column: the host backward."""
        comptime if NN_CNN_DEVICE:
            if not self.has_x:
                raise Error("RuntimeError: adaptive pool backward requires forward first")
            if self.has_inner:
                self.inner.backward_ext(entry, gh, gs, dxh)
                return
            var shape = self.x_shape.copy()
            try:
                pool_run_check_adaptive_saved(shape)
                pool_run_check_output(self.oh, self.ow)
                var expected: List[Int] = [shape[0], shape[1], self.oh, self.ow]
                pool_run_check_shape(gs, expected)
                var o: List[Int] = [self.oh, self.ow]
                var prm = pool_run_adaptive_words(shape, o, self.maxed, True)
                if self.maxed:
                    if not self.has_idx:
                        raise Error("RuntimeError: max pool backward requires saved indices")
                    pool_run_check_shape(self.idx_shape, expected)
                    if self.idx_on_dev:
                        pool_run_adaptive_m(entry, 7, gh, dxh, self.idx_dev.handle, prm)
                    else:
                        pool_run_adaptive_m(entry, 3, gh, dxh, nn_addr_i32(self.idx), prm)
                        _ = self.idx.unsafe_ptr()
                else:
                    pool_run_adaptive_m(entry, 3, gh, dxh, 0, prm)
            except error:
                raise nn_cnn_py_error(error)
        else:
            self.backward(entry, gh, gs, dxh)

    def sync(mut self, entry: EntryRef) raises:
        """`indices_`'s read: the dividing route's inner winners (`_layer_indices`), or the adaptive entry's resident
        ones, made the host `idx` once, when a reader needs them (no copy per forward)."""
        if not self.has_idx or self.idx_ready:
            return
        if self.has_inner:
            self.inner.sync(entry)
            self.idx = self.inner.idx.copy()
            self.idx_ready = True
            return
        comptime if NN_CNN_DEVICE:
            if self.idx_on_dev:
                var n = xcnn_size(self.idx_shape)
                var words = List[Int32](length=n, fill=Int32(0))
                self.idx_dev.fetch(entry, nn_addr_i32(words), n)
                self.idx = words^
                self.idx_ready = True

    def set_indices(mut self, var words: List[Int32]):
        """The `indices_` setter: the host winners, no resident copy."""
        self.idx = words^
        self.idx_ready = True
        self.idx_on_dev = False

    def release(mut self, entry: EntryRef) raises:
        comptime if NN_CNN_DEVICE:
            self.idx_dev.free(entry)
            self.idx_on_dev = False
            self.inner.release(entry)


def nn_cnn_adaptive_new(kind: Int, words: List[Float64]) -> NnCnnAdaptive:
    var a = NnCnnAdaptive()
    a.maxed = kind == NN_CNN_ADAPTIVE_MAX
    a.oh = Int(words[1])
    a.ow = Int(words[2])
    a.input_shape = nn_cnn_shape_words(words, 3)[0].copy()
    return a^


# ---------------------------------------------------------------------------------------------------------------
# BasicBlock


struct NnCnnBlock(Copyable, Movable, Defaultable):
    """A BasicBlock's sublayers (`_block_init`), the two ReLU inputs of its last host forward (CPU column) and its
    resident chain (`_chain`, the block owner's slots; GPU column)."""
    var inc: Int
    var outc: Int
    var stride: Int
    var has_ds: Bool
    var input_shape: List[Int]
    var input_shape_error: String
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
    var x_owned: List[Float32]   # the member's row-major copy of a column-major input conv1 / the shortcut hold
    var x_ext: Int               # leftovers3: a DEVICE TENSOR input's words (forward_ext; 0: the resident "x" copy)
    # GPU column: the chain's resident arrays (`_forward_chain` / `_block_backward_chain` slot names)
    var x_dev: NnDev
    var c1_dev: NnDev
    var b1_dev: NnDev
    var r1_dev: NnDev
    var c2_dev: NnDev
    var b2_dev: NnDev
    var d1_dev: NnDev
    var d2_dev: NnDev
    var s_dev: NnDev
    var g_dev: NnDev
    var gs_dev: NnDev
    var gb2_dev: NnDev
    var gr1_dev: NnDev
    var gc1_dev: NnDev
    var gb1_dev: NnDev
    var gd_dev: NnDev
    var gdx_dev: NnDev
    var gx1_dev: NnDev

    def __init__(out self):
        self.inc = 0
        self.outc = 0
        self.stride = 1
        self.has_ds = False
        self.input_shape = List[Int]()
        self.input_shape_error = String("")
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
        self.x_owned = List[Float32]()
        self.x_ext = 0
        self.x_dev = NnDev()
        self.c1_dev = NnDev()
        self.b1_dev = NnDev()
        self.r1_dev = NnDev()
        self.c2_dev = NnDev()
        self.b2_dev = NnDev()
        self.d1_dev = NnDev()
        self.d2_dev = NnDev()
        self.s_dev = NnDev()
        self.g_dev = NnDev()
        self.gs_dev = NnDev()
        self.gb2_dev = NnDev()
        self.gr1_dev = NnDev()
        self.gc1_dev = NnDev()
        self.gb1_dev = NnDev()
        self.gd_dev = NnDev()
        self.gdx_dev = NnDev()
        self.gx1_dev = NnDev()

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

    def hold(mut self, var owned: List[Float32]):
        """The member's row-major copy of the last forward's input (empty: the caller's buffer, borrowed): the buffer
        conv1's and the shortcut's kept views read at the backward (CPU column), held as the door holds its copy."""
        self.x_owned = owned^

    def weights_changed(mut self):
        """An import or load_state_dict replaced sublayer arrays: the pinned weights and the resident running
        statistics are uploaded again at the next forward."""
        self.conv1.weights_changed()
        self.conv2.weights_changed()
        self.ds_conv.weights_changed()
        self.bn1.running_changed()
        self.bn2.running_changed()
        self.ds_bn.running_changed()

    def forward(mut self, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
        """`xcnn_block_forward` (:1600-1621): the resident chain on a GPU column (`_forward_chain`), the host
        composition on the CPU column."""
        comptime if NN_CNN_DEVICE:
            self._forward_dev(entry, x, xs, y)
        else:
            self._forward_host(entry, x, xs, y)

    def _forward_host(mut self, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
        """The host composition (:1614-1621): relu(bn1(conv1(x))), bn2(conv2(.)), the shortcut (x, or
        bn(conv1x1(x))), their sum, relu. Each sublayer keeps its input as its own forward does: x itself (borrowed,
        as Python's two views of it) for conv1 and the shortcut's conv; every intermediate is the block's own buffer,
        MOVED into the sublayer that keeps it."""
        var s1 = self.conv1.out_shape(xs)
        var c1 = List[Float32](length=xcnn_size(s1), fill=Float32(0))
        self.conv1.forward(entry, x, xs, nn_addr(c1))
        self.conv1.keep_view(x, xs)
        var b1 = List[Float32](length=len(c1), fill=Float32(0))
        self.bn1.forward(entry, nn_addr(c1), s1, nn_addr(b1))
        var c1_at = nn_addr(c1)
        self.bn1.keep(c1_at, c1^)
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
        var c2_at = nn_addr(c2)
        self.bn2.keep(c2_at, c2^)
        var total = xcnn_size(s2)
        var acc = List[Float32](length=total, fill=Float32(0))
        if self.has_ds:
            var sd = self.ds_conv.out_shape(xs)
            var d1 = List[Float32](length=xcnn_size(sd), fill=Float32(0))
            self.ds_conv.forward(entry, x, xs, nn_addr(d1))
            self.ds_conv.keep_view(x, xs)
            var d2 = List[Float32](length=len(d1), fill=Float32(0))
            self.ds_bn.forward(entry, nn_addr(d1), sd, nn_addr(d2))
            var d1_at = nn_addr(d1)
            self.ds_bn.keep(d1_at, d1^)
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

    def _forward_dev(mut self, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
        """`_forward_chain` (:1500-1597): the whole block on the block's resident arrays. The host input is uploaded
        into "x" as conv1's first step (its only crossing in), conv1 into "c1", bn1 into "b1", relu into "r1",
        conv2 into "c2", bn2 into "b2", the shortcut (x, or the 1 x 1 convolution into "d1" and its batch norm into
        "d2"), the residual sum into "s" and its ReLU into the host y (its only crossing out). Every convolution reads
        its pinned weights; every batch norm its resident running statistics and aux blocks (`forward_block`)."""
        self._forward_chain(entry, x, 0, xs, y, 3)

    def forward_ext(mut self, entry: EntryRef, xh: Int, xs: List[Int], yh: Int) raises:
        """leftovers3: the forward of a DEVICE TENSOR x (`xh`, a session tensor's words) into the device tensor `yh`:
        Python's BasicBlock given a DeviceTensor (`_device_io`): the resident chain reading x where it is (no upload,
        kept as the backward's input until the next backward) and its final ReLU into `yh` (residency 7: no
        download). CPU column: the host composition on the session's host words."""
        comptime if NN_CNN_DEVICE:
            self._forward_chain(entry, 0, xh, xs, yh, 7)
        else:
            self._forward_host(entry, xh, xs, yh)

    def _forward_chain(mut self, entry: EntryRef, x: Int, x_res: Int, xs: List[Int], y: Int, y_dev: Int) raises:
        """The resident chain (`_forward_dev`'s body): a host x (`x`, uploaded into "x") or a resident one (`x_res`,
        read in place); the final ReLU into `y` with residency `y_dev` (3 a host y, 7 a resident one)."""
        try:
            conv_run_check_rank(xs)
        except error:
            raise nn_cnn_py_error(error)
        var s1 = self.conv1.out_shape(xs)
        var s2 = self.conv2.out_shape(s1)
        var nx = xcnn_size(xs)
        var n1 = xcnn_size(s1)
        var n2 = xcnn_size(s2)
        try:
            var xh = x_res if x_res != 0 else self.x_dev.get(entry, nx)
            self.x_ext = x_res
            var c1 = self.c1_dev.get(entry, n1)
            self.conv1.forward_block(entry, x if x_res == 0 else 0, nx if x_res == 0 else 0, xh, xs, c1)
            var b1 = self.b1_dev.get(entry, n1)
            self.bn1.forward_block(entry, c1, b1, s1)
            var r1 = self.r1_dev.get(entry, n1)
            conv_run_map2_m(entry, b1, b1, r1, 7, 0, n1)
            var c2 = self.c2_dev.get(entry, n2)
            self.conv2.forward_block(entry, 0, 0, r1, s1, c2)
            var b2 = self.b2_dev.get(entry, n2)
            self.bn2.forward_block(entry, c2, b2, s2)
            var idh = xh
            if self.has_ds:
                var sd = self.ds_conv.out_shape(xs)
                var d1 = self.d1_dev.get(entry, xcnn_size(sd))
                self.ds_conv.forward_block(entry, 0, 0, xh, xs, d1)
                var d2 = self.d2_dev.get(entry, xcnn_size(sd))
                self.ds_bn.forward_block(entry, d1, d2, sd)
                idh = d2
            else:
                conv_run_check_identity(nx, n2)
            var sh = self.s_dev.get(entry, n2)
            conv_layer_sum_relu_run(entry, b2, idh, sh, y, y_dev, n2)
        except error:
            raise nn_cnn_py_error(error)
        self.r1_shape = s1.copy()
        self.r2_shape = s2.copy()
        self.x_shape = xs.copy()
        self.has_fwd = True

    def backward(mut self, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
        """`_block_backward` (:1352-1375): the resident chain's backward on a GPU column, the host composition on the
        CPU column."""
        if not self.has_fwd:
            raise Error("RuntimeError: ReLU backward requires a prior forward")
        comptime if NN_CNN_DEVICE:
            self._backward_dev(entry, g, gs, dx)
        else:
            self._backward_host(entry, g, gs, dx)

    def _backward_host(mut self, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
        """The host composition (:1365-1375): relu2's backward, then bn2, conv2, relu1, bn1, conv1; the shortcut's
        gradient (the same, or through the 1 x 1 convolution and its batch norm); their sum."""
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

    def _backward_dev(mut self, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
        """`_block_backward_chain` (:1269-1349): the host gradient uploaded into "g" as the first step of the final
        ReLU's gradient into "gs" (its only crossing in), bn2's backward into "gb2", conv2's into "gr1", relu1's
        gradient into "gb1", bn1's into "gc1", conv1's into "gx1", the shortcut's gradient ("gs", or through the
        shortcut's batch norm into "gd" and its convolution into "gdx"), their sum into the host dx (its only
        crossing out). The weight gradients and the batch norms' stay resident until read."""
        self._backward_chain(entry, g, 0, gs, dx, 3)

    def backward_ext(mut self, entry: EntryRef, gh: Int, gs: List[Int], dxh: Int) raises:
        """leftovers3: the backward of a DEVICE TENSOR gradient (`gh`) into the device tensor `dxh`: the resident
        chain's backward reading g where it is and summing into `dxh` (residency 7: nothing crosses the bus); the
        forward's input is the device tensor it kept (`x_ext`). CPU column: the host composition in place."""
        if not self.has_fwd:
            raise Error("RuntimeError: ReLU backward requires a prior forward")
        comptime if NN_CNN_DEVICE:
            self._backward_chain(entry, 0, gh, gs, dxh, 7)
        else:
            self._backward_host(entry, gh, gs, dxh)

    def _backward_chain(mut self, entry: EntryRef, g: Int, g_res: Int, gs: List[Int], dx: Int, dx_dev: Int) raises:
        """The resident chain's backward (`_backward_dev`'s body): a host g (`g`, uploaded into "g") or a resident one
        (`g_res`, read in place); the forward's input the resident "x" or the device tensor kept (`x_ext`); the sum into
        `dx` with residency `dx_dev` (3 a host dx, 7 a resident one)."""
        var s1 = self.r1_shape.copy()
        var s2 = self.r2_shape.copy()
        var xs = self.x_shape.copy()
        var nx = xcnn_size(xs)
        var n1 = xcnn_size(s1)
        var n2 = xcnn_size(s2)
        try:
            conv_run_check_block_grad(gs, s2)
            var gh = g_res if g_res != 0 else self.g_dev.get(entry, n2)
            var gsh = self.gs_dev.get(entry, n2)
            conv_layer_block_relu_grad_run(entry, g if g_res == 0 else 0, n2, self.s_dev.handle, gh, gsh, n2)
            var xin = self.x_ext if self.x_ext != 0 else self.x_dev.handle
            var gb2 = self.gb2_dev.get(entry, n2)
            self.bn2.backward_res(entry, gsh, gb2, True, True)
            var gr1 = self.gr1_dev.get(entry, n1)
            self.conv2.backward_block(entry, self.r1_dev.handle, s1, gb2, gr1)
            var gc1 = self.gc1_dev.get(entry, n1)
            var gb1 = self.gb1_dev.get(entry, n1)
            conv_run_map2_m(entry, self.b1_dev.handle, gr1, gb1, 7, 1, n1)
            self.bn1.backward_res(entry, gb1, gc1, True, True)
            var gx1 = self.gx1_dev.get(entry, nx)
            self.conv1.backward_block(entry, xin, xs, gc1, gx1)
            var gi = gsh
            if self.has_ds:
                var gd = self.gd_dev.get(entry, n2)
                self.ds_bn.backward_res(entry, gsh, gd, True, True)
                var gdx = self.gdx_dev.get(entry, nx)
                self.ds_conv.backward_block(entry, xin, xs, gd, gdx)
                gi = gdx
            conv_run_map2_m(entry, gx1, gi, dx, dx_dev, 2, nx)
        except error:
            raise nn_cnn_py_error(error)

    def sync(mut self, entry: EntryRef) raises:
        """Every sublayer's resident gradients and running statistics read back once, when a reader needs them."""
        self.conv1.sync(entry)
        self.conv2.sync(entry)
        self.bn1.sync(entry)
        self.bn2.sync(entry)
        if self.has_ds:
            self.ds_conv.sync(entry)
            self.ds_bn.sync(entry)

    def release(mut self, entry: EntryRef) raises:
        comptime if NN_CNN_DEVICE:
            self.conv1.release(entry)
            self.conv2.release(entry)
            self.ds_conv.release(entry)
            self.bn1.release(entry)
            self.bn2.release(entry)
            self.ds_bn.release(entry)
            self.x_dev.free(entry)
            self.c1_dev.free(entry)
            self.b1_dev.free(entry)
            self.r1_dev.free(entry)
            self.c2_dev.free(entry)
            self.b2_dev.free(entry)
            self.d1_dev.free(entry)
            self.d2_dev.free(entry)
            self.s_dev.free(entry)
            self.g_dev.free(entry)
            self.gs_dev.free(entry)
            self.gb2_dev.free(entry)
            self.gr1_dev.free(entry)
            self.gc1_dev.free(entry)
            self.gb1_dev.free(entry)
            self.gd_dev.free(entry)
            self.gdx_dev.free(entry)
            self.gx1_dev.free(entry)


def nn_cnn_block_new(words: List[Float64], seed: UInt64) raises -> NnCnnBlock:
    """A BasicBlock from its NEW words and its resolved seed: conv1 (3 x 3, the stride, padding 1, the seed), bn1,
    conv2 (3 x 3, stride 1, padding 1, the seed + 1), bn2 and, with the shortcut, a 1 x 1 convolution (the stride, the
    seed + 2) and its batch norm (`_block_init` :1101-1117; the seed arithmetic is Python's int, masked to 64 bits by
    the stream)."""
    var b = NnCnnBlock()
    b.inc = Int(words[1])
    b.outc = Int(words[2])
    b.stride = Int(words[3])
    b.has_ds = words[4] != 0.0
    var shape = nn_cnn_shape_words(words, 8)
    b.input_shape = shape[0].copy()
    b.input_shape_error = shape[1].copy()
    b.conv1 = nn_cnn_conv_plain(b.inc, b.outc, 3, b.stride, 1, seed)
    b.bn1 = nn_cnn_bn_plain(b.outc)
    b.conv2 = nn_cnn_conv_plain(b.outc, b.outc, 3, 1, 1, seed + UInt64(1))
    b.bn2 = nn_cnn_bn_plain(b.outc)
    if b.has_ds:
        b.ds_conv = nn_cnn_conv_plain(b.inc, b.outc, 1, b.stride, 0, seed + UInt64(2))
        b.ds_bn = nn_cnn_bn_plain(b.outc)
    return b^
