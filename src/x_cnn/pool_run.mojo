# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN half of the CNN pooling and channel-dropout layers: MaxPool2d,
AvgPool2d, the 1-D pools, AdaptiveAvgPool2d, AdaptiveMaxPool2d and
Dropout2d (`bindings/xcnn_pool_native.mojo` is the UNPACK/PACK boundary;
lane doorsplit-cnn-xseq, 2026-11-11).

Typed values only: the pool settings as words (`PoolSettings`), the launch
words of each operation, the shape checks with the layers' refusal texts,
the dropout mask words, the adaptive pool words, the index cast of a
caller's adaptive indices, and the host or `_m` native entries with the
residency words the door used. The boundary reads the layer's fields,
admits and allocates every buffer (addresses and handles arrive as words),
releases the GIL around the entry calls here, and writes the fields back.
"""
from core.hotpath_impl import _cast_from, HP_I32
from core.entry_table import EntryRef
from x_cnn.xcnn_entry_table import (
    XC_MAXPOOL2D_FORWARD, XC_MAXPOOL2D_FORWARD_M, XC_AVGPOOL2D_FORWARD, XC_AVGPOOL2D_FORWARD_M,
    XC_MAXPOOL2D_BACKWARD, XC_MAXPOOL2D_BACKWARD_M, XC_AVGPOOL2D_BACKWARD, XC_AVGPOOL2D_BACKWARD_M, XC_DROPOUT2D,
    XC_DROPOUT2D_M, XC_RES_DOWNLOAD, XC_ADAPTIVE_POOL, XC_ADAPTIVE_POOL_M, XC_MAP2_M, XC_MUL, XC_RES_ALLOC,
    XC_RES_ALLOC_NOFILL, XC_RES_FREE,
)
from x_cnn.door_run import xcnn_run_call_f, xcnn_run_fixed, xcnn_run_fixed2, xcnn_run_call
from x_cnn.shape_words import pool_params, PP_OH, PP_OW


@fieldwise_init
struct PoolSettings(Copyable, Movable):
    """A 2-D pool's admitted settings (UNPACK): kernel, stride, padding and
    dilation pairs, the two flags and the divisor override (0: none)."""
    var kh: Int
    var kw: Int
    var sh: Int
    var sw: Int
    var ph: Int
    var pw: Int
    var dh: Int
    var dw: Int
    var include_pad: Bool
    var ceil_mode: Bool
    var divisor: Int


# ---------------------------------------------------------------- launch words

def pool_run_words(settings: PoolSettings, shape: List[Int]) -> List[Int]:
    """`_Pool2d._params(shape)` as native words (before `pool_params` fills
    OH, OW)."""
    return [shape[0], shape[1], shape[2], shape[3], settings.kh, settings.kw, settings.sh, settings.sw,
            settings.ph, settings.pw, settings.dh, settings.dw, 0, 0, 1 if settings.include_pad else 0, 0,
            1 if settings.ceil_mode else 0, settings.divisor]


def pool_run_m(dev: Int, words: List[Int]) -> List[Int]:
    """A `_m` operation's integers: the residency word, then the launch words
    (core/xcnn_entry_table.mojo)."""
    var result: List[Int] = [dev]
    for i in range(len(words)):  # small-loop(the launch parameter words)
        result.append(words[i])
    return result^


def pool_run_out_words(words: List[Int], shape: List[Int]) raises -> List[Int]:
    """`_Pool2d._out_shape(shape)` from the launch words the caller already
    built (the same words then serve the launch). N149 (ne3-c-cnn,
    2026-11-07): the binding's `x_cnn_pool_shape` rule (`pool_params`,
    x_cnn/shape_words.mojo, with the same refusals) imported natively: no
    binding crossing per call."""
    var prm = pool_params(words)
    return [shape[0], shape[1], Int(prm[PP_OH]), Int(prm[PP_OW])]


def pool_run_flat_rest(shape: List[Int]) -> Int:
    """The words of one sample: the product of every dimension after the
    first (`out.reshape(out.shape[0], -1)`, `Conv2d.fit`'s record)."""
    var rest = 1
    for i in range(1, len(shape)):  # driver-loop: over shape words
        rest *= shape[i]
    return rest


def pool_run_row_dims(rows: Int, sample: List[Int]) -> List[Int]:
    """A row input's shape: the row count, then the layer's `input_shape`."""
    var dims: List[Int] = [rows]
    for i in range(len(sample)):  # driver-loop: over the admitted sample shape words
        dims.append(sample[i])
    return dims^


# ---------------------------------------------------------------- checks (refusal texts unchanged)

def pool_run_check_nchw(shape: List[Int], name: String) raises:
    if len(shape) != 4:
        raise Error("mojolearn: " + name + ".forward takes (N, C, H, W)")


def pool_run_check_ncl(shape: List[Int], name: String) raises:
    if len(shape) != 3:
        raise Error("mojolearn: " + name + ".forward takes (N, C, L)")


def pool_run_check_backward_ncl(shape: List[Int]) raises:
    if len(shape) != 3:
        raise Error("mojolearn: one-dimensional pool backward takes (N, C, L)")


def pool_run_check_saved(shape: List[Int]) raises:
    if len(shape) != 4:
        raise Error("mojolearn: saved pool input must have four dimensions")


def pool_run_check_adaptive_saved(shape: List[Int]) raises:
    if len(shape) != 4:
        raise Error("mojolearn: saved adaptive pool input must have four dimensions")


def pool_run_check_shape(actual: List[Int], expected: List[Int]) raises:
    if len(actual) != len(expected):
        raise Error("mojolearn: grad_out rank differs from the pool output")
    for i in range(len(expected)):  # driver-loop: compare gradient dimensions before kernel access
        if actual[i] != expected[i]:
            raise Error("mojolearn: grad_out shape differs from the pool output")


def pool_run_check_dim(word: Int) raises:
    if word < 0:
        raise Error("mojolearn: negative pool shape")


def pool_run_check_divisor(divisor: Int) raises:
    if divisor <= 0:
        raise Error("mojolearn: divisor must be not zero")


def pool_run_check_probability(p: Float64) raises:
    if not (p >= 0.0 and p <= 1.0):
        raise Error("mojolearn: dropout probability has to be between 0 and 1")


def pool_run_check_count(count: Int, expected: Int) raises:
    """The dropout backward's gradient against the forward's mask size."""
    if count != expected:
        raise Error("mojolearn: grad_out does not match the forward's input")


def pool_run_check_output(h: Int, w: Int) raises:
    if h <= 0 or w <= 0:
        raise Error("mojolearn: adaptive output_size must be positive")


def pool_run_cache_matches(cached: List[Int], k: List[Int]) raises -> Bool:
    """Whether the adaptive pool's cached inner pool has kernel `k`."""
    if len(cached) != 2:
        raise Error("TypeError: adaptive pool cache must contain two dimensions")
    return cached[0] == k[0] and cached[1] == k[1]


# ---------------------------------------------------------------- Dropout2d words

def pool_run_dropout_shape(shape: List[Int]) raises -> List[Int]:
    """The (N, C, H, W) of a Dropout2d input: a (C, H, W) input is one
    sample."""
    if len(shape) != 3 and len(shape) != 4:
        raise Error("mojolearn: Dropout2d.forward takes (N, C, H, W) or (C, H, W)")
    var s4 = List[Int]()
    if len(shape) == 3:
        s4.append(1)
    for i in range(len(shape)):  # driver-loop: over shape words
        s4.append(shape[i])
    return s4^


def pool_run_dropout_threshold(p: Float64) -> Int:
    """`round(p * 2**32)` with round-to-even."""
    var scaled = p * 4294967296.0
    var threshold = Int(scaled)
    var fraction = scaled - Float64(threshold)
    if fraction > 0.5 or (fraction == 0.5 and (threshold & 1) != 0):
        threshold += 1
    return threshold


def pool_run_dropout_words(p: Float64, seed: UInt64, calls: Int, n: Int, c: Int, hw: Int) -> List[Int]:
    """The mask words of one call: [N, C, HW, key_lo, key_hi, thresh_hi, thresh_lo, call_lo, call_hi]. The Philox
    key is random_state's 64 bits (the layer), the counter (n*C + c, call_lo, call_hi, 0) the channel and the call:
    no two (layer seed, call, channel) share a draw. Lane seeds round 2: the call count was folded into the key's
    high word ((seed >> 31) * 1000003 + calls, 31 bits), so seed s at call c + 1000003 and seed s + 2^31 at call c
    drew the same mask. Bits change on every column together."""
    var threshold = pool_run_dropout_threshold(p)
    var key_lo = Int(seed & UInt64(0xFFFFFFFF))
    var key_hi = Int((seed >> 32) & UInt64(0xFFFFFFFF))
    var call_lo = calls & 0xFFFFFFFF
    var call_hi = (calls >> 32) & 0xFFFFFFFF
    return [n, c, hw, key_lo, key_hi, threshold >> 16, threshold & 0xFFFF, call_lo, call_hi]


# ---------------------------------------------------------------- adaptive pool words

def pool_run_adaptive_divides(shape: List[Int], o: List[Int]) -> Bool:
    """The output size divides the input: the adaptive pool runs a plain
    pool of kernel = stride = `pool_run_adaptive_kernel`."""
    return shape[2] % o[0] == 0 and shape[3] % o[1] == 0


def pool_run_adaptive_kernel(shape: List[Int], o: List[Int]) -> List[Int]:
    return [shape[2] // o[0], shape[3] // o[1]]


def pool_run_adaptive_words(shape: List[Int], o: List[Int], maxed: Bool, backward: Bool) -> List[Int]:
    """The adaptive pool's launch words: the mode word is 0 / 2 (avg / max)
    forward and 1 / 3 backward."""
    var mode = (2 if maxed else 0) | (1 if backward else 0)
    return [shape[0], shape[1], shape[2], shape[3], o[0], o[1], mode]


def pool_run_cast_indices(code: Int, item: Int, src: Int, dst: Int, count: Int) raises:
    """A caller's adaptive pool indices (numeric dtype `code`, item size
    `item`, C order) as int32 words, with the layer's refusals."""
    var refused = 0
    if code == 0 or code == 2:
        refused = _cast_from[DType.uint8](src, HP_I32, dst, count)
    elif code == 1:
        refused = _cast_from[DType.int8](src, HP_I32, dst, count)
    elif code == 3:
        refused = _cast_from[DType.int16](src, HP_I32, dst, count)
    elif code == 4:
        refused = _cast_from[DType.uint16](src, HP_I32, dst, count)
    elif code == 5 or (code == 7 and item == 4):
        refused = _cast_from[DType.int32](src, HP_I32, dst, count)
    elif code == 6 or (code == 8 and item == 4):
        refused = _cast_from[DType.uint32](src, HP_I32, dst, count)
    elif code == 7 or code == 9:
        refused = _cast_from[DType.int64](src, HP_I32, dst, count)
    elif code == 8 or code == 10:
        refused = _cast_from[DType.uint64](src, HP_I32, dst, count)
    elif code == 11:
        refused = _cast_from[DType.float32](src, HP_I32, dst, count)
    elif code == 12:
        refused = _cast_from[DType.float64](src, HP_I32, dst, count)
    elif code == 23:
        refused = _cast_from[DType.float16](src, HP_I32, dst, count)
    else:
        raise Error("TypeError: adaptive pool indices require a native numeric dtype")
    if refused != 0:
        raise Error("TypeError: adaptive pool indices do not fit int32")


# ---------------------------------------------------------------- native entries
# The caller keeps every addressed buffer alive and has released the GIL.
# `dev` is the `_m` residency word the door used.

def pool_run_max_forward(entry: EntryRef, x: Int, y: Int, idx: Int, words: List[Int]) raises:
    var req_addrs: Array[Int, 3] = [x, y, idx]
    _ = xcnn_run_fixed(entry, XC_MAXPOOL2D_FORWARD, req_addrs, words)


def pool_run_max_forward_m(entry: EntryRef, dev: Int, x: Int, y: Int, h: Int, words: List[Int]) raises:
    var req_addrs: Array[Int, 3] = [x, y, h]
    _ = xcnn_run_fixed(entry, XC_MAXPOOL2D_FORWARD_M, req_addrs, pool_run_m(dev, words))


def pool_run_avg_forward(entry: EntryRef, x: Int, y: Int, words: List[Int]) raises:
    var req_addrs: Array[Int, 2] = [x, y]
    _ = xcnn_run_fixed(entry, XC_AVGPOOL2D_FORWARD, req_addrs, words)


def pool_run_avg_forward_m(entry: EntryRef, dev: Int, x: Int, y: Int, words: List[Int]) raises:
    var req_addrs: Array[Int, 2] = [x, y]
    _ = xcnn_run_fixed(entry, XC_AVGPOOL2D_FORWARD_M, req_addrs, pool_run_m(dev, words))


def pool_run_max_backward(entry: EntryRef, g: Int, idx: Int, dx: Int, words: List[Int]) raises:
    var req_addrs: Array[Int, 3] = [g, idx, dx]
    _ = xcnn_run_fixed(entry, XC_MAXPOOL2D_BACKWARD, req_addrs, words)


def pool_run_max_backward_m(entry: EntryRef, dev: Int, g: Int, h: Int, dx: Int, words: List[Int]) raises:
    var req_addrs: Array[Int, 3] = [g, h, dx]
    _ = xcnn_run_fixed(entry, XC_MAXPOOL2D_BACKWARD_M, req_addrs, pool_run_m(dev, words))


def pool_run_avg_backward(entry: EntryRef, g: Int, dx: Int, words: List[Int]) raises:
    var req_addrs: Array[Int, 2] = [g, dx]
    _ = xcnn_run_fixed(entry, XC_AVGPOOL2D_BACKWARD, req_addrs, words)


def pool_run_avg_backward_m(entry: EntryRef, dev: Int, g: Int, dx: Int, words: List[Int]) raises:
    var req_addrs: Array[Int, 2] = [g, dx]
    _ = xcnn_run_fixed(entry, XC_AVGPOOL2D_BACKWARD_M, req_addrs, pool_run_m(dev, words))


# ---------------------------------------------------------------- resident output made in the entry's window
# Lane FW-CNN (wave 6): bindings/xcnn_pool_native_door.mojo `_max_forward_res`, `_avg_forward_res` and the resident
# branch of `_pool_backward2d` composed three typed steps in the door's GIL window (the output's allocation, the
# entry, the free when the entry raised: fx-cnn-layers 2026-11-18, audit N1). MOVED here unchanged: the same
# allocation operation (`nofill`: the unfilled one under the resident glue, as `xcnn_alloc_op` chose), the same
# count word, entry, residency word and free. The caller adopts the returned handle into its tensor object.

def _pool_run_new(entry: EntryRef, nofill: Bool, count: Int) raises -> Int:
    var words: List[Int] = [count]
    return xcnn_run_call(entry, XC_RES_ALLOC_NOFILL if nofill else XC_RES_ALLOC, List[Int](), words)


def _pool_run_free(entry: EntryRef, h: Int) raises:
    var addrs: List[Int] = [h]
    _ = xcnn_run_call(entry, XC_RES_FREE, addrs, List[Int]())


def pool_run_max_forward_new(entry: EntryRef, nofill: Bool, count: Int, x: Int, h: Int, words: List[Int]) raises -> Int:
    """MaxPool2d's resident forward into a new resident output of `count` words (every word the pool stores):
    x, the output and the winners `h` resident (residency 7). Returns the output's handle."""
    var y = _pool_run_new(entry, nofill, count)
    try:
        pool_run_max_forward_m(entry, 7, x, y, h, words)
    except error:
        _pool_run_free(entry, y)
        raise error
    return y


def pool_run_avg_forward_new(entry: EntryRef, nofill: Bool, count: Int, x: Int, words: List[Int]) raises -> Int:
    """AvgPool2d's resident forward into a new resident output (residency 3)."""
    var y = _pool_run_new(entry, nofill, count)
    try:
        pool_run_avg_forward_m(entry, 3, x, y, words)
    except error:
        _pool_run_free(entry, y)
        raise error
    return y


def pool_run_backward_new(entry: EntryRef, nofill: Bool, count: Int, maxed: Bool, g: Int, h: Int,
                          words: List[Int]) raises -> Int:
    """A 2-D pool's resident backward into a new resident input gradient (every word the gather stores): max
    against the resident winners `h` (residency 7), average with residency 3."""
    var dx = _pool_run_new(entry, nofill, count)
    try:
        if maxed:
            pool_run_max_backward_m(entry, 7, g, h, dx, words)
        else:
            pool_run_avg_backward_m(entry, 3, g, dx, words)
    except error:
        _pool_run_free(entry, dx)
        raise error
    return dx


def pool_run_dropout(entry: EntryRef, x: Int, y: Int, mask: Int, words: List[Int], p: Float64) raises:
    var floats: List[Float64] = [p]
    _ = xcnn_run_call_f(entry, XC_DROPOUT2D, [x, y, mask], words, floats)


def pool_run_dropout_m(entry: EntryRef, dev: Int, x: Int, y: Int, h: Int, words: List[Int], p: Float64) raises:
    var floats: List[Float64] = [p]
    _ = xcnn_run_call_f(entry, XC_DROPOUT2D_M, [x, y, h], pool_run_m(dev, words), floats)


def pool_run_adaptive(entry: EntryRef, x: Int, y: Int, idx: Int, words: List[Int]) raises:
    var req_addrs: Array[Int, 3] = [x, y, idx]
    _ = xcnn_run_fixed(entry, XC_ADAPTIVE_POOL, req_addrs, words)


def pool_run_adaptive_m(entry: EntryRef, dev: Int, x: Int, y: Int, h: Int, words: List[Int]) raises:
    var req_addrs: Array[Int, 3] = [x, y, h]
    _ = xcnn_run_fixed(entry, XC_ADAPTIVE_POOL_M, req_addrs, pool_run_m(dev, words))


def pool_run_download(entry: EntryRef, handle: Int, dst: Int, count: Int) raises:
    """A resident array's `count` words read back into the host buffer."""
    var req_addrs: Array[Int, 2] = [handle, dst]
    var req_words: Array[Int, 1] = [count]
    _ = xcnn_run_fixed2(entry, XC_RES_DOWNLOAD, req_addrs, req_words)


def pool_run_mask_m(entry: EntryRef, dev: Int, g: Int, handle: Int, dx: Int, count: Int) raises:
    """The dropout backward against the resident mask (map2 op 3: multiply)."""
    var req_addrs: Array[Int, 3] = [g, handle, dx]
    var req_words: Array[Int, 3] = [dev, 3, count]
    _ = xcnn_run_fixed2(entry, XC_MAP2_M, req_addrs, req_words)


def pool_run_mul(entry: EntryRef, g: Int, mask: Int, dx: Int, count: Int) raises:
    """The dropout backward against the host mask."""
    var req_addrs: Array[Int, 3] = [g, mask, dx]
    var req_words: Array[Int, 1] = [count]
    _ = xcnn_run_fixed2(entry, XC_MUL, req_addrs, req_words)
