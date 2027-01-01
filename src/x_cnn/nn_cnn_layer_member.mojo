# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CNN LAYERS AS A MEMBER OF THE C LIBRARY (family 64 NN_LAYER kinds 0-11; lane nn-cnn, 2026-12-07;
docs/plans/C_LIBRARY_NN_SURFACE.md 2.2, 4.3, 8, 12). One entry for the whole family, `nn_layer_family_member_v2`:
kinds 0 .. 11 are this module's (Conv2d, Conv1d, MaxPool2d, AvgPool2d, MaxPool1d, AvgPool1d, BatchNorm2d, BatchNorm1d,
Dropout2d, AdaptiveAvgPool2d, AdaptiveMaxPool2d, BasicBlock, bindings/mojolearn/_cnn_layers.py); every other kind
(LayerNorm 14 and the layer specifications 17-21) is handed to lane NN2a's sequence/nn_layer_member.mojo
`nn_layer_member_v2` unchanged. A state handle of this module carries the bit `NN_CNN_HANDLE_TAG` (2**52; NN2a's handles
are generation * 2**24 + index + 1, far below it), so FREE and every method go to the store that made the state
without a lookup.

ONE BODY. The layers' state and computation are x_cnn/nn_cnn_layers.mojo (the doors' host routes over the x_cnn
image's entries); the construction words are x_cnn/nn_cnn_admit.mojo's (`nn_cnn_layer_hook`). The x_cnn entry of
this library's column is the route's `second` slot (core/member_route_rows_nncnn.mojo).

METHODS. Every method is an ADMIT method (C59, core/schema/nn_cnn_layers.json "admit"): op PREDICT with
MEMBER_FAMILY_QUERY, `call.block` the query, `call.values` the reader's finals (the method's params in schema order),
the array block (C54: `call.arrays`, `array_count`, `array_ranks`, `array_shapes`, `array_dtypes`, `array_keys`) and
the dst block (`call.dsts`, `dst_count`, `dst_ranks`, `dst_shapes`, `dst_dtypes`); an output whose dst is not given
is a RESULT field of `call.result_sink` (core/result_store.mojo ResultArray). Those MemberCall words are lane
wire-core's (docs/plans/WIRE_WAVE1_CONTRACT.md A2, A3): this module reads them by that contract's names.

  query 0  forward(x)                     every kind      y (float32, the layer's output shape)
  query 1  backward(grad_out[, x])        every kind      dx (the input's shape); x: Conv2d / Conv1d only
  query 2  transform(X)                   every kind      rows x features (the row form: X (n, C*H*W) with
                                                          input_shape, or the image tensor)
  query 3  fit(X[, y])                    every kind      self
  query 4  set_weights(weight[, bias])    Conv2d, Conv1d  self
  query 5  state_dict()                   Conv*, BatchNorm*, BasicBlock   RESULT fields by PyTorch's names
  query 6  parameters()                   as state_dict   RESULT fields: the trainable arrays in order
  query 7  named_parameters()             as state_dict   the same fields (their names are the pairs' names)
  query 8  load_state_dict(arrays by name)  as state_dict self
  query 9  pin_weights()                  Conv2d, Conv1d  self (the weights resident now; a GPU column's state keeps
                                                          them resident anyway: x_cnn/nn_cnn_layers.mojo `pin`)
  query 10 unpin_weights()                Conv2d, Conv1d  self (the pin dropped; the next call pins again)
  query 11 train(mode=True)               BatchNorm*, Dropout2d, BasicBlock   self
  query 12 eval()                         as train        self
A Python method of a class that does not have it is refused in Python's AttributeError words.

INPUTS. An array is float32 (refused in the door's words otherwise: `xcnn_f32`), row-major, or column-major (copied
to row-major once, as the door copies a non-contiguous array). A layer whose backward reads its forward input HOLDS it
as the Python layer holds the array object (lane nn-cnn2: no copy): the caller's buffer, BORROWED until the next
backward (the caller keeps it alive and unchanged until then; the schema says so on forward / transform / fit), or the
member's row-major copy of a column-major input, kept (x_cnn/nn_cnn_layers.mojo BUFFERS). On a GPU column the kept
input is the layer's resident copy.

FITTED-STATE BLOCKS (EXPORT; IMPORT replaces one block, so a save walk and a load walk restore the layer, and an
attribute assignment of Python is the import of that block):
  Conv2d / Conv1d  SCALARS f64 [in_channels, out_channels, kh, kw, sh, sw, pad top, bottom, left, right, dh, dw,
                   groups, bias, padding_mode code, n_features_in_ (-1: None)]; FAMILY weight_ (out x in/groups*kh*kw);
                   +1 bias_ (1 x out); +2 grad_weight_; +3 grad_bias_ (None before a backward)
  pools            SCALARS [kh, kw, sh, sw, ph, pw, dh, dw, ceil_mode, count_include_pad, divisor (0 None)];
                   FAMILY indices_ (int32 N x the rest; None for an average pool or before a forward)
  BatchNorm*       SCALARS [num_features, eps, momentum (NaN: None), affine, track_running_stats,
                   num_batches_tracked_, training]; FAMILY weight_; +1 bias_; +2 running_mean_; +3 running_var_
                   (None untracked); +4 grad_weight_; +5 grad_bias_ (None before a backward)
  Dropout2d        SCALARS [p, calls_, training]; FAMILY mask_ (None without a training forward)
  adaptive pools   SCALARS [output height, output width]; FAMILY indices_ (max; None otherwise)
  BasicBlock       SCALARS [inplanes, planes, stride, downsample, training, bn1, bn2, shortcut bn
                   num_batches_tracked]; FAMILY + j: the state_dict arrays in order (conv1.weight, bn1.weight,
                   bn1.bias, bn1.running_mean, bn1.running_var, conv2.weight, bn2.* , then downsample.0.weight,
                   downsample.1.* with the shortcut)

THE STORE: `MojolearnNnCnnLayerMemberStoreV4` (fixed chunks; the lock covers mint, free and lookup only). SECOND
BINARY: compiled into the C library only; no Python image publishes or reads it. SERIAL BY NATURE: the store's
bookkeeping and the method dispatch (once per call); the numerical work is the image's own parallel kernels.
"""
from std.memory import unsafe_memcpy
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from std.math import isnan
from core.entry_table import EntryRef
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_PREDICT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_STEPS, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_NONE, MEMBER_DTYPE_MASK
from core.abi.abi_core import MEMBER_GIL_FREE, MEMBER_STATE_LOCKED  # lane core11 (item 6): the traced kinds' bits
from core.abi.abi_archive import MEMBER_NEW_LOADED
from core.abi.abi_core import MEMBER_IMPORT_DONE  # lane w776: a layer handed whole to a save and taken back from it
from core.member_walk import walk_take_i64
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, saved_part, saved_row_i64, saved_damaged,
    saved_part_refused,
)
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.result_array import ResultArray
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from sequence.nn_layer_member import nn_layer_member_v2
from x_cnn.door_run import xcnn_size
from x_cnn.nn_cnn_admit import (
    NN_CNN_CONV2D, NN_CNN_CONV1D, NN_CNN_MAXPOOL2D, NN_CNN_MAXPOOL1D, NN_CNN_AVGPOOL1D, NN_CNN_BATCHNORM2D,
    NN_CNN_BATCHNORM1D,
    NN_CNN_DROPOUT2D, NN_CNN_ADAPTIVE_AVG, NN_CNN_ADAPTIVE_MAX, NN_CNN_BASIC_BLOCK, NN_CNN_LAST_KIND, NN_CNN_CONV_FIXED,
    NN_CNN_POOL_FIXED, NN_CNN_BN_FIXED, NN_CNN_DROPOUT_FIXED, NN_CNN_ADAPTIVE_FIXED, NN_CNN_BLOCK_FIXED, nn_cnn_seed_of,
    nn_cnn_py_error, nn_cnn_tail_count,
)
from core.default_stream import default_stream_layer_seed
from x_cnn.nn_cnn_layers import (
    NnCnnConv, NnCnnPool, NnCnnBn, NnCnnDropout, NnCnnAdaptive, NnCnnBlock, nn_cnn_conv_new, nn_cnn_pool_new,
    nn_cnn_bn_new, nn_cnn_dropout_new, nn_cnn_adaptive_new, nn_cnn_block_new, nn_copy_in, nn_addr, NnF32P,
    NN_CNN_DEVICE,
)
# lane nn-graph2: device tensors through C are session tensor ids
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from autograd.session_tensor_io import (
    session_address_of, session_at, session_tensor_dims, session_tensor_words, session_tensor_new,
)

#: The bit every state handle of this module carries (module note).
comptime NN_CNN_HANDLE_TAG = 4503599627370496

comptime NN_CNN_Q_FORWARD = 0
comptime NN_CNN_Q_BACKWARD = 1
comptime NN_CNN_Q_TRANSFORM = 2
comptime NN_CNN_Q_FIT = 3
comptime NN_CNN_Q_SET_WEIGHTS = 4
comptime NN_CNN_Q_STATE_DICT = 5
comptime NN_CNN_Q_PARAMETERS = 6
comptime NN_CNN_Q_NAMED_PARAMETERS = 7
comptime NN_CNN_Q_LOAD_STATE_DICT = 8
comptime NN_CNN_Q_PIN_WEIGHTS = 9
comptime NN_CNN_Q_UNPIN_WEIGHTS = 10
comptime NN_CNN_Q_TRAIN = 11
comptime NN_CNN_Q_EVAL = 12
# lane nn-graph2: Conv2d / Conv1d given a DEVICE TENSOR (a session tensor id; autograd/session_tensor_io.mojo)
comptime NN_CNN_Q_FORWARD_TENSOR = 13
comptime NN_CNN_Q_BACKWARD_TENSOR = 14
# lane fault-arms (2026-12-09; the old `MaxPool2d.indices_` setter, bindings/mojolearn/_cnn_layers.py :265 at
# e8b04101e1^, op pool_indices_set): `set_indices(value)` of the max pools, the same body as an IMPORT of the
# indices_ block (`_set_pool_indices`); a schema method so every adapter's `indices_ = v` reaches it
comptime NN_CNN_Q_SET_INDICES = 15
# lane w1107: `reset_parameters()` of the convolutions and the batch norms, `reset_running_stats()` of the batch norms
comptime NN_CNN_Q_RESET_PARAMETERS = 16
comptime NN_CNN_Q_RESET_RUNNING_STATS = 17

comptime _LAYOUT_COLUMN_MAJOR = 256
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _RESULTS = MutPointer[List[ResultArray], MutUntrackedOrigin]


struct NnCnnSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var conv: NnCnnConv
    var pool: NnCnnPool
    var bn: NnCnnBn
    var drop: NnCnnDropout
    var adaptive: NnCnnAdaptive
    var block: NnCnnBlock
    var scalars: List[Float64]       # the SCALARS block of the last export (kept for the view's life)
    var saved: List[Int64]           # lane w776: the words of one save, or of a load until its last block has come

    def __init__(out self):
        self.saved = List[Int64]()
        self.kind = -1
        self.conv = NnCnnConv()
        self.pool = NnCnnPool()
        self.bn = NnCnnBn()
        self.drop = NnCnnDropout()
        self.adaptive = NnCnnAdaptive()
        self.block = NnCnnBlock()
        self.scalars = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as NnCnnStore /
# _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's state is
# freed after the unlock). A state handle is NN_CNN_HANDLE_TAG + the store's handle: every call site passes the
# store the untagged word (`call[].state - NN_CNN_HANDLE_TAG`); a handle at or below the tag is an untagged word <= 0,
# which the store refuses as the old `_lookup` did. V2: the store became MemberStoreTable[NnCnnSlot] (generation /
# live moved from the slot to the store's cell); name and version moved together.
# V3 (lane w776): the slot gained `saved`. V4 (lane w1134): NnCnnConv gained `dxg_dev` and `dx_dev` (the grouped backward on the GPU).
comptime _STORE = MemberStore[NnCnnSlot, "MojolearnNnCnnLayerMemberStoreV4", 4, "CNN layer", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[NnCnnSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var slot_value: NnCnnSlot) raises -> Int:
    """A new handle (tagged NN_CNN_HANDLE_TAG) holding the state the caller built (outside the store's lock)."""
    return NN_CNN_HANDLE_TAG + _STORE.mint(slot_value^)


# ---------------------------------------------------------------------------------------------------------------
# construction


def _words_of(call: _CallP) raises -> List[Float64]:
    var w = _F64P(unsafe_from_address=call[].params)
    var words = List[Float64](capacity=call[].param_count)
    for k in range(call[].param_count):  # small-loop(the NEW words, once per construction)
        words.append(w[unsafe_offset=k])
    return words^


def _fixed(kind: Int) -> Int:
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        return NN_CNN_CONV_FIXED
    if kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        return NN_CNN_POOL_FIXED
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        return NN_CNN_BN_FIXED
    if kind == NN_CNN_DROPOUT2D:
        return NN_CNN_DROPOUT_FIXED
    if kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        return NN_CNN_ADAPTIVE_FIXED
    return NN_CNN_BLOCK_FIXED


def _layer_seed(words: List[Float64], low: Int, loaded: Bool) raises -> UInt64:
    """The seed of a layer that draws: random_state's two halves (words low, low + 1), or, when the None flag (word
    low + 2) is set, the next of the process's default sequence (core/default_stream.mojo), so two layers of one shape
    differ and every run makes the same ones; a layer a model file fills (`loaded`) takes none of it (seed 0, its
    draws replaced by the file's blocks). Once per construction."""
    if words[low + 2] != 0.0 and not loaded:
        return default_stream_layer_seed()
    return nn_cnn_seed_of(words[low], words[low + 1])


def nn_cnn_slot_new(words: List[Float64], loaded: Bool = False) raises -> NnCnnSlot:
    """A layer from its NEW words (x_cnn/nn_cnn_admit.mojo): the word count is checked (fixed + the input_shape's
    rank), the arrays drawn or set as the door's constructor makes them. `loaded`: MEMBER_NEW_LOADED."""
    if len(words) < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CNN layer member takes its kind word")
    var kind = Int(words[0])
    if kind < 0 or kind > NN_CNN_LAST_KIND:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown CNN layer kind " + String(kind))
    var fixed = _fixed(kind)
    if len(words) < fixed or len(words) != fixed + nn_cnn_tail_count(words[fixed - 1]):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CNN layer of kind " + String(kind) + " takes " + String(fixed)
            + " + (input_shape rank, or its deferred refusal's bytes) parameters")
    var slot = NnCnnSlot()
    slot.kind = kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        slot.conv = nn_cnn_conv_new(kind, words, 1, _layer_seed(words, 16, loaded))
    elif kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        slot.pool = nn_cnn_pool_new(kind, words)
    elif kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        slot.bn = nn_cnn_bn_new(kind, words)
    elif kind == NN_CNN_DROPOUT2D:
        slot.drop = nn_cnn_dropout_new(words, _layer_seed(words, 2, loaded))
    elif kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        slot.adaptive = nn_cnn_adaptive_new(kind, words)
    else:
        slot.block = nn_cnn_block_new(words, _layer_seed(words, 5, loaded))
    return slot^


def nn_cnn_class_name(kind: Int) -> String:
    if kind == NN_CNN_CONV2D:
        return String("Conv2d")
    if kind == NN_CNN_CONV1D:
        return String("Conv1d")
    if kind == NN_CNN_MAXPOOL2D:
        return String("MaxPool2d")
    if kind == 3:
        return String("AvgPool2d")
    if kind == 4:
        return String("MaxPool1d")
    if kind == NN_CNN_AVGPOOL1D:
        return String("AvgPool1d")
    if kind == NN_CNN_BATCHNORM2D:
        return String("BatchNorm2d")
    if kind == NN_CNN_BATCHNORM1D:
        return String("BatchNorm1d")
    if kind == NN_CNN_DROPOUT2D:
        return String("Dropout2d")
    if kind == NN_CNN_ADAPTIVE_AVG:
        return String("AdaptiveAvgPool2d")
    if kind == NN_CNN_ADAPTIVE_MAX:
        return String("AdaptiveMaxPool2d")
    return String("BasicBlock")


# ---------------------------------------------------------------------------------------------------------------
# the call's arrays, values and outputs


struct NnIn(Movable):
    """An input array of the call: its address (the caller's, or `owned`'s when a column-major array was made
    row-major) and its extents."""
    var address: Int
    var shape: List[Int]
    var owned: List[Float32]

    def __init__(out self, address: Int, var shape: List[Int], var owned: List[Float32]):
        self.address = address
        self.shape = shape^
        self.owned = owned^

    def count(self) -> Int:
        return xcnn_size(self.shape)


def _given(call: _CallP, i: Int) -> Bool:
    return i < call[].array_count and call[].arrays != 0 and _IP(unsafe_from_address=call[].arrays)[unsafe_offset=i] != 0


def _extents(call: _CallP, i: Int) raises -> List[Int]:
    var rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=i]) if call[].array_ranks != 0 else 0
    if rank < 0 or rank > 8:
        raise Error("ValueError: mojolearn core: an array's rank is 0 to 8, got " + String(rank))
    var shape = List[Int](capacity=rank)
    if rank > 0:
        if call[].array_shapes == 0 or _IP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i] == 0:
            raise Error("ValueError: mojolearn core: an array of rank " + String(rank) + " needs its shape")
        var e = _I64P(unsafe_from_address=_IP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i])
        for a in range(rank):  # small-loop(rank: at most eight axes): shape metadata
            if e[unsafe_offset=a] < 0:
                raise Error("ValueError: mojolearn core: negative array extent")
            shape.append(Int(e[unsafe_offset=a]))
    return shape^


def _row_major(src: Int, shape: List[Int]) -> List[Float32]:
    """A column-major (Fortran-order) float32 array of `shape` as a row-major copy (the door's copy of a
    non-contiguous array, `layout.copy_to`). Once per call, never per element of a later loop."""
    var n = xcnn_size(shape)
    var out = List[Float32](length=n, fill=Float32(0))
    var rank = len(shape)
    var s = NnF32P(unsafe_from_address=src)
    var index = List[Int](length=rank, fill=0)
    for flat in range(n):  # parallel-exempt: one strided copy of a caller's input, once per call (the door's copy)
        var f = 0
        var stride = 1
        for a in range(rank):  # small-loop(rank: at most eight axes)
            f += index[a] * stride
            stride *= shape[a]
        out[flat] = s[unsafe_offset=f]
        var a = rank - 1
        while a >= 0:  # small-loop(rank: the row-major odometer)
            index[a] += 1
            if index[a] < shape[a]:
                break
            index[a] = 0
            a -= 1
    return out^


def nn_cnn_array(call: _CallP, i: Int, what: String, method: String, cls: String) raises -> NnIn:
    """Array i of the call as the door's `xcnn_f32(value, what)` admits it: float32 only (refused by name, never
    converted), row-major (a column-major array copied once)."""
    if not _given(call, i):
        raise Error("TypeError: " + cls + "." + method + "() missing 1 required positional argument: '" + what + "'")
    var word = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=i]) if call[].array_dtypes != 0 else MEMBER_F32
    if (word & MEMBER_DTYPE_MASK) != MEMBER_F32:
        raise Error("TypeError: mojolearn: " + what
            + " must be native float32; convert it yourself so the bits that ran are bits you made")
    var shape = _extents(call, i)
    var address = _IP(unsafe_from_address=call[].arrays)[unsafe_offset=i]
    if (word & _LAYOUT_COLUMN_MAJOR) != 0 and len(shape) > 1:
        var owned = _row_major(address, shape)
        var at = nn_addr(owned)
        return NnIn(at, shape^, owned^)
    return NnIn(address, shape^, List[Float32]())


def _array_key(call: _CallP, i: Int) raises -> String:
    """The caller's name of array i (a named array block: load_state_dict)."""
    if call[].array_keys == 0:
        raise Error("TypeError: load_state_dict requires a dict of name to array")
    var at = _IP(unsafe_from_address=call[].array_keys)[unsafe_offset=i]
    if at == 0:
        raise Error("TypeError: load_state_dict: names must be strings")
    var p = _U8P(unsafe_from_address=at)
    var n = 0
    while p[unsafe_offset=n] != 0:  # small-loop(one name's bytes)
        n += 1
    var bytes = List[UInt8](capacity=n)
    for k in range(n):  # small-loop(one name's bytes)
        bytes.append(p[unsafe_offset=k])
    return String(unsafe_from_utf8=bytes^)


def _value_truthy(call: _CallP, k: Int, default: Bool) -> Bool:
    """Python's bool() of the method's value k (the reader's finals; past the given count: the default)."""
    if call[].values == 0 or k >= call[].value_count:
        return default
    ref v = MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=call[].values)[unsafe_offset=k]
    if v.kind == SCHEMA_VALUE_INT:
        return v.integer != 0
    if v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number != 0.0
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        return len(v.numbers) > 0 or len(v.exact) > 0
    return True


struct NnOut(Movable):
    """One float32 output: the caller's dst k when given (its rank and extents checked), else a buffer of this call
    that becomes the RESULT field `name` (`finish`)."""
    var name: String
    var shape: List[Int]
    var data: List[UInt8]
    var address: Int
    var to_result: Bool

    def __init__(out self, var name: String, var shape: List[Int], var data: List[UInt8], address: Int,
                 to_result: Bool):
        self.name = name^
        self.shape = shape^
        self.data = data^
        self.address = address
        self.to_result = to_result


def _shape_text(shape: List[Int]) -> String:
    var text = String("(")
    for a in range(len(shape)):  # small-loop(rank)
        if a > 0:
            text += ", "
        text += String(shape[a])
    if len(shape) == 1:
        text += ","
    return text + ")"


def nn_cnn_out(call: _CallP, k: Int, name: String, shape: List[Int]) raises -> NnOut:
    """Output k: the caller's float32 dst of exactly `shape` (a dst of another rank or extent, or dtype, is refused
    in words), or this call's RESULT field (allocated once, written in place by the layer)."""
    var count = xcnn_size(shape)
    var dst = 0
    if k < call[].dst_count and call[].dsts != 0:
        dst = _IP(unsafe_from_address=call[].dsts)[unsafe_offset=k]
    if dst != 0:
        var dtype = Int(_I64P(unsafe_from_address=call[].dst_dtypes)[unsafe_offset=k]) if call[].dst_dtypes != 0 else MEMBER_F32
        if (dtype & MEMBER_DTYPE_MASK) != MEMBER_F32 or (dtype & _LAYOUT_COLUMN_MAJOR) != 0:
            raise Error("TypeError: mojolearn core: the output " + name + " is float32 row-major (MOJOLEARN_DTYPE_F32)")
        var rank = Int(_I64P(unsafe_from_address=call[].dst_ranks)[unsafe_offset=k]) if call[].dst_ranks != 0 else 0
        var same = rank == len(shape)
        if same and rank > 0:
            if call[].dst_shapes == 0 or _IP(unsafe_from_address=call[].dst_shapes)[unsafe_offset=k] == 0:
                same = False
            else:
                var e = _I64P(unsafe_from_address=_IP(unsafe_from_address=call[].dst_shapes)[unsafe_offset=k])
                for a in range(rank):  # small-loop(rank: at most eight axes)
                    same = same and Int(e[unsafe_offset=a]) == shape[a]
        if not same:
            raise Error("ValueError: mojolearn core: the output " + name + " has shape " + _shape_text(shape)
                + "; its dst does not")
        return NnOut(name.copy(), shape.copy(), List[UInt8](), dst, False)
    if call[].result_sink == 0:
        raise Error("ValueError: mojolearn core: the output " + name + " needs a dst or a RESULT")
    var data = List[UInt8](length=4 * max(count, 1), fill=0)
    var address = Int(data.unsafe_ptr())
    return NnOut(name.copy(), shape.copy(), data^, address, True)


def nn_cnn_field(var name: String, dtype: Int, shape: List[Int], var data: List[UInt8]) -> ResultArray:
    """A RESULT field of `shape` (rank 0: one value; rank above 2 keeps every extent)."""
    var rank = len(shape)
    var rows = shape[0] if rank > 0 else 1
    var cols = 0
    if rank == 2:
        cols = shape[1]
    elif rank > 2:
        cols = xcnn_size(shape) // rows if rows > 0 else 0
    var field = ResultArray(name^, dtype, rank, rows, cols, data^)
    if rank > 2:
        for a in range(rank):  # small-loop(rank: at most eight axes)
            field.shape.append(shape[a])
    return field^


def nn_cnn_finish(call: _CallP, var out: NnOut) raises:
    """The output's RESULT field, when it had no dst."""
    if not out.to_result:
        return
    var name = String("")
    var data = List[UInt8]()
    swap(name, out.name)  # swap, not a field move: the aggregate stays whole (AGENTS.md part 6)
    swap(data, out.data)
    var field = nn_cnn_field(name^, MEMBER_F32, out.shape, data^)
    _RESULTS(unsafe_from_address=call[].result_sink)[].append(field^)


def _f32_bytes(values: List[Float32]) -> List[UInt8]:
    var data = List[UInt8](length=4 * len(values), fill=0)
    if len(values) > 0:
        unsafe_memcpy(dest=NnF32P(unsafe_from_address=Int(data.unsafe_ptr())), src=values.unsafe_ptr(),
                      count=len(values))
    return data^


def _put_array(call: _CallP, var name: String, values: List[Float32], shape: List[Int]) raises:
    """A state_dict / parameters entry: a COPY of the layer's array (Python returns copies) as a RESULT field."""
    if call[].result_sink == 0:
        raise Error("ValueError: mojolearn core: state_dict answers in a RESULT")
    var field = nn_cnn_field(name^, MEMBER_F32, shape, _f32_bytes(values))
    _RESULTS(unsafe_from_address=call[].result_sink)[].append(field^)


def _put_int(call: _CallP, var name: String, value: Int) raises:
    if call[].result_sink == 0:
        raise Error("ValueError: mojolearn core: state_dict answers in a RESULT")
    var data = List[UInt8](length=8, fill=0)
    _I64P(unsafe_from_address=Int(data.unsafe_ptr()))[unsafe_offset=0] = Int64(value)
    var shape = List[Int]()
    var field = nn_cnn_field(name^, MEMBER_I64, shape, data^)
    _RESULTS(unsafe_from_address=call[].result_sink)[].append(field^)


# ---------------------------------------------------------------------------------------------------------------
# the methods


def _entry(call: _CallP) -> EntryRef:
    """The x_cnn entry of this library's column (the route's `second` slot, which x_cnn/member_route_rows_nncnn.mojo
    fills on both columns)."""
    return call[].route.second


def _three(shape: List[Int]) -> List[Int]:
    """(N, C, 1, L) as (N, C, L)."""
    return [shape[0], shape[1], shape[3]]


def _rows_input(slot: _SlotP, var x: NnIn, required: Bool) raises -> NnIn:
    """`_rows(X)` / `xcnn_rows(X, required)` / `_bn_rows(X)`: a 2-D X with the layer's input_shape is reshaped to
    (n, *input_shape) (the same words: the extents only); without one a 2-D X is refused when `required`, else taken
    as it is; any other X as it is."""
    if len(x.shape) != 2:
        return x^
    var refusal = _input_shape_error(slot)
    if refusal.byte_length() > 0:
        # the door reads input_shape HERE (`_rows` :1634, `_bn_rows` :412): a value it cannot read is refused at this
        # read, never at construction (x_cnn/nn_cnn_admit.mojo `_deferred_shape`)
        raise Error(refusal)
    var shape = _input_shape(slot)
    if len(shape) == 0:
        if required:
            raise Error("ValueError: mojolearn: row input needs input_shape=(C, H, W)")
        return x^
    var dims: List[Int] = [x.shape[0]]
    for k in range(len(shape)):  # small-loop(the input shape's dimensions)
        dims.append(shape[k])
    if xcnn_size(dims) != x.count():
        raise Error("ValueError: cannot reshape array of size " + String(x.count()) + " into shape "
            + _shape_text(dims))
    x.shape = dims^
    return x^


def _input_shape(slot: _SlotP) -> List[Int]:
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        return slot[].conv.input_shape.copy()
    if kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        return slot[].pool.input_shape.copy()
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        return slot[].bn.input_shape.copy()
    if kind == NN_CNN_DROPOUT2D:
        return slot[].drop.input_shape.copy()
    if kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        return slot[].adaptive.input_shape.copy()
    return slot[].block.input_shape.copy()


def _input_shape_error(slot: _SlotP) -> String:
    """The refusal a row input's read of input_shape raises (Conv*, BatchNorm*, BasicBlock; "" none)."""
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        return slot[].conv.input_shape_error.copy()
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        return slot[].bn.input_shape_error.copy()
    if kind == NN_CNN_BASIC_BLOCK:
        return slot[].block.input_shape_error.copy()
    return String("")


def _forward_shape(slot: _SlotP, xs: List[Int]) raises -> List[Int]:
    """The output shape of a forward of an input of extents `xs` (the shape the caller's dst must have)."""
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        var oshape = slot[].conv.out_shape(slot[].conv.four(xs))
        return _three(oshape) if slot[].conv.one else oshape^
    if kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        var oshape = slot[].pool.out_shape(slot[].pool.four(xs))
        return _three(oshape) if slot[].pool.one else oshape^
    if kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        return slot[].adaptive.out_shape(xs)
    if kind == NN_CNN_BASIC_BLOCK:
        return slot[].block.out_shape(xs)
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        _ = slot[].bn.dims(xs)
    return xs.copy()


def nn_cnn_forward_into(slot: _SlotP, entry: EntryRef, x: Int, xs: List[Int], y: Int) raises:
    """One forward of the layer: x (the caller's extents `xs`) into y (`_forward_shape(xs)`), the caller's x held
    where the backward reads it (borrowed until the next backward: x_cnn/nn_cnn_layers.mojo BUFFERS). The one body the
    C member and the native check call."""
    nn_cnn_forward_kept(slot, entry, x, xs, y, List[Float32]())


def nn_cnn_forward_kept(slot: _SlotP, entry: EntryRef, x: Int, xs: List[Int], y: Int, var owned: List[Float32]) raises:
    """`nn_cnn_forward_into` with `owned`: the row-major copy the member made of a column-major x (x is its address),
    kept by a layer whose backward reads its input (no copy), else dropped after the call."""
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        var x4 = slot[].conv.four(xs)
        slot[].conv.forward(entry, x, x4, y)
        slot[].conv.keep(x, x4, owned^)
    elif kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        slot[].pool.forward(entry, x, slot[].pool.four(xs), y)
    elif kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        slot[].bn.forward(entry, x, xs, y)
        slot[].bn.keep(x, owned^)
    elif kind == NN_CNN_DROPOUT2D:
        slot[].drop.forward(entry, x, xs, y)
    elif kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        slot[].adaptive.forward(entry, x, xs, y)
    else:
        slot[].block.forward(entry, x, xs, y)
        slot[].block.hold(owned^)


def _backward_shape(slot: _SlotP, gs: List[Int]) raises -> List[Int]:
    """The input gradient's shape (the saved forward input's; Dropout2d: the gradient's own)."""
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        if not slot[].conv.has_x:
            raise Error("RuntimeError: convolution backward needs a prior forward or an explicit x")
        return _three(slot[].conv.x_shape) if slot[].conv.one else slot[].conv.x_shape.copy()
    if kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        if not slot[].pool.has_x:
            raise Error("RuntimeError: pool backward requires forward first")
        return _three(slot[].pool.x_shape) if slot[].pool.one else slot[].pool.x_shape.copy()
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        if not slot[].bn.has_x:
            raise Error("RuntimeError: call forward before backward")
        return slot[].bn.shape.copy()
    if kind == NN_CNN_DROPOUT2D:
        return gs.copy()
    if kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        if not slot[].adaptive.has_x:
            raise Error("RuntimeError: adaptive pool backward requires forward first")
        return slot[].adaptive.x_shape.copy()
    if not slot[].block.has_fwd:
        raise Error("RuntimeError: ReLU backward requires a prior forward")
    return slot[].block.x_shape.copy()


def nn_cnn_backward_into(slot: _SlotP, entry: EntryRef, g: Int, gs: List[Int], dx: Int) raises:
    """One backward of the layer: the output gradient (extents `gs`) into dx (`_backward_shape`)."""
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        var g4 = gs.copy()
        if slot[].conv.one:
            if len(gs) != 3:
                raise Error("ValueError: mojolearn: expected (N, C, L)")
            g4 = [gs[0], gs[1], 1, gs[2]]
        slot[].conv.backward(entry, g, g4, dx)
    elif kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        var g4 = gs.copy()
        if slot[].pool.one:
            if len(gs) != 3:
                raise Error("ValueError: mojolearn: one-dimensional pool backward takes (N, C, L)")
            g4 = [gs[0], gs[1], 1, gs[2]]
        slot[].pool.backward(entry, g, g4, dx)
    elif kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        slot[].bn.backward(entry, g, xcnn_size(gs), dx)
    elif kind == NN_CNN_DROPOUT2D:
        slot[].drop.backward(entry, g, xcnn_size(gs), dx)
    elif kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        slot[].adaptive.backward(entry, g, gs, dx)
    else:
        slot[].block.backward(entry, g, gs, dx)


def _owned_of(mut x: NnIn) -> List[Float32]:
    """The member's row-major copy inside `x` (empty: x is the caller's buffer), taken out by swap (the aggregate stays
    whole; its address stays the copy's: the heap buffer does not move)."""
    var owned = List[Float32]()
    swap(owned, x.owned)
    return owned^


def _forward(slot: _SlotP, call: _CallP, var x: NnIn, name: String) raises:
    var oshape = _forward_shape(slot, x.shape)
    var out = nn_cnn_out(call, 0, name, oshape)
    var owned = _owned_of(x)
    nn_cnn_forward_kept(slot, _entry(call), x.address, x.shape, out.address, owned^)
    nn_cnn_finish(call, out^)


def _backward(slot: _SlotP, call: _CallP, cls: String) raises:
    var g = nn_cnn_array(call, 0, "grad_out", "backward", cls)
    var kind = slot[].kind
    if (kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D) and _given(call, 1):
        # `backward(grad_out, x)`: the explicit input replaces the kept one (`_conv_backward_fields` :556-563), held as
        # the forward's is (borrowed until the next backward; on a GPU column its one upload)
        var x = nn_cnn_array(call, 1, "x", "backward", cls)
        var x4 = slot[].conv.four(x.shape)
        var owned = _owned_of(x)
        slot[].conv.take_input(_entry(call), x.address, x4, owned^)
    elif _given(call, 1):
        raise Error("TypeError: " + cls + ".backward() takes 2 positional arguments but 3 were given")
    var dshape = _backward_shape(slot, g.shape)
    if len(g.shape) == 2:
        # lane w1106i: the gradient of what `transform` answers, rows x features (`_flat_rows`): the last forward's own
        # output, one sample a row in C order, so its extents are that output's (`_forward_shape` of the kept input). Any
        # other matrix goes on as it is and is refused in the layer's words. A gradient of three or four axes: one compare
        var oshape = _forward_shape(slot, dshape)
        if len(oshape) > 2 and oshape[0] == g.shape[0] and xcnn_size(oshape) == g.count():
            g.shape = oshape^
    var out = nn_cnn_out(call, 0, "dx", dshape)
    nn_cnn_backward_into(slot, _entry(call), g.address, g.shape, out.address)
    nn_cnn_finish(call, out^)


# ---- device tensors (lane nn-graph2, 2026-12-07) ------------------------------------------------------------------
# Python's Conv2d / Conv1d given a `DeviceTensor` (bindings/mojolearn/_cnn_common.py "DEVICE-RESIDENT TENSORS IN AND
# OUT") run the same `_m` entries with the input's and the output's residency bits set and answer a DeviceTensor.
# Through C a device tensor is a tensor id of an ops.Session state (the one mechanism, autograd/session_tensor_io.mojo):
# `forward_tensor(x, session=)` / `backward_tensor(grad_out, session=)` read the session tensor's words in place and
# answer a new tensor id of the same session. ORDER (GPU column): the layer's kernels run on the session's own queue
# (x_cnn `cnn_ctx` is the image's one sequence context, core/session_context.mojo): nothing is drained per call, as
# Python's DeviceTensor path (leftovers 2026-12-07; was a session sync before and a one-word read-back after).


comptime _VP = MutPointer[SchemaValue, MutUntrackedOrigin]


def _tensor_value(call: _CallP, k: Int) -> Int:
    """Final value k's integer (a tensor id, or a Session's handle), 0 when None or absent."""
    if call[].values == 0 or k >= call[].value_count:
        return 0
    ref v = _VP(unsafe_from_address=call[].values)[unsafe_offset=k]
    if v.kind == SCHEMA_VALUE_NONE:
        return 0
    return Int(v.integer)


def _put_id(call: _CallP, var name: String, id: Int) raises:
    """A tensor id output: dst 0 (int64 / float64) when given, else a rank-0 int64 RESULT field."""
    if call[].dsts != 0 and call[].dst_count > 0:
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].dsts)[unsafe_offset=0]
        if at != 0:
            var dtype = (Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].dst_dtypes)[unsafe_offset=0])
                         & MEMBER_DTYPE_MASK if call[].dst_dtypes != 0 else MEMBER_I64)
            if dtype == MEMBER_F64:
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0] = Float64(id)
            else:
                MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0] = Int64(id)
            return
    _put_int(call, name^, id)


def _conv_tensor_on[E: Exec & Movable & Deinitable](slot: _SlotP, call: _CallP, sess: Int, h: Int,
                                                  backward: Bool) raises -> Int:
    var s = session_at[E](sess)
    var dims = session_tensor_dims[E](s, h)
    var n = 1
    for k in range(len(dims)):  # small-loop(rank)
        n *= dims[k]
    var src = session_tensor_words[E](s, h, n, String("grad_out") if backward else String("x"))
    var entry = _entry(call)
    var kind = slot[].kind
    var is_conv = kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D
    var is_pool = kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D
    var one = (is_conv and slot[].conv.one) or (is_pool and slot[].pool.one)
    var shape: List[Int]
    var four: List[Int]
    if backward:
        # a convolution's backward_tensor(grad_out, x): the named input replaces the last forward's, as `_backward` does
        var x_id = _tensor_value(call, 1) if is_conv else 0
        if x_id != 0:
            var xd = session_tensor_dims[E](s, x_id)
            var xn = 1
            for k in range(len(xd)):  # small-loop(rank)
                xn *= xd[k]
            slot[].conv.keep_ext(session_tensor_words[E](s, x_id, xn, "x"), slot[].conv.four(xd))
        shape = _backward_shape(slot, dims)
        four = dims.copy()
        if one:
            if len(dims) != 3:
                raise Error("ValueError: mojolearn: expected (N, C, L)")
            four = [dims[0], dims[1], 1, dims[2]]
    else:
        # the (N, C, H, W) a convolution or a pool runs on (its class's rank refusal); every other layer its extents
        four = slot[].conv.four(dims) if is_conv else (slot[].pool.four(dims) if is_pool else dims.copy())
        shape = _forward_shape(slot, dims)
    var made = session_tensor_new[E](s, shape)
    try:
        # leftovers3: every layer Python runs on a DeviceTensor (Conv2d / Conv1d, the Max / Avg pools, BatchNorm2d /
        # 1d, the adaptive pools, BasicBlock), each through its resident ext form
        if is_conv:
            if backward:
                slot[].conv.backward_ext(entry, src, four, made[1])
            else:
                slot[].conv.forward_ext(entry, src, four, made[1])
        elif is_pool:
            if backward:
                slot[].pool.backward_ext(entry, src, four, made[1])
            else:
                slot[].pool.forward_ext(entry, src, four, made[1])
        elif kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
            if backward:
                slot[].bn.backward_ext(entry, src, n, made[1])
            else:
                slot[].bn.forward_ext(entry, src, four, made[1])
        elif kind == NN_CNN_DROPOUT2D:
            if backward:
                slot[].drop.backward_ext(entry, src, n, made[1])
            else:
                slot[].drop.forward_ext(entry, src, four, made[1])
        elif kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
            if backward:
                slot[].adaptive.backward_ext(entry, src, four, made[1])
            else:
                slot[].adaptive.forward_ext(entry, src, four, made[1])
        else:
            if backward:
                slot[].block.backward_ext(entry, src, four, made[1])
            else:
                slot[].block.forward_ext(entry, src, four, made[1])
    except error:
        s[].free(made[0])
        raise error^
    return made[0]


def _conv_tensor(slot: _SlotP, call: _CallP, cls: String, backward: Bool) raises:
    """forward_tensor(x, session=) / backward_tensor(grad_out, session=) of a layer Python runs on a DeviceTensor
    (Conv2d / Conv1d, the pools, BatchNorm, Dropout2d, the adaptive pools, BasicBlock; leftovers3: was Conv only): the
    output is a new tensor of the session (output 0); Dropout2d's eval forward and its backward without a mask answer
    the given tensor itself, as Python returns it."""
    var kind = slot[].kind
    var h = _tensor_value(call, 0)
    if h == 0:
        raise Error("TypeError: " + cls + (".backward() missing required argument: 'grad_out'" if backward
                                           else ".forward() missing required argument: 'x'"))
    var handle = 0
    if call[].values != 0 and call[].value_count > 1:
        # lane leftovers-a (smoke p3nngraph2 :457): the session is the method's LAST value in every form (Conv
        # backward_tensor: (grad_out, x, session); the pools and forward: (tensor, session)); was always value 1
        ref v = _VP(unsafe_from_address=call[].values)[unsafe_offset=call[].value_count - 1]
        if v.kind == SCHEMA_VALUE_ESTIMATOR:
            handle = Int(v.integer)
    # care-neural: the refusal's name is built only on a refusal (was a String build every device-tensor call)
    var sess: Int
    if backward:
        sess = session_address_of(handle, cls, ".backward of a device tensor")
    else:
        sess = session_address_of(handle, cls, ".forward of a device tensor")
    if kind == NN_CNN_DROPOUT2D and ((not backward and not slot[].drop.training)
                                     or (backward and not slot[].drop.has_mask)):
        # Python's Dropout2d returns the given tensor itself here (eval forward: the mask dropped; backward without
        # a mask): the same tensor id, nothing made or run
        if not backward:
            slot[].drop.has_mask = False
            slot[].drop.mask_on_dev = False
            slot[].drop.mask = List[Float32]()
        _put_id(call, String("dx") if backward else String("y"), h)
        return
    var id: Int
    comptime if NN_CNN_DEVICE:
        id = _conv_tensor_on[DeviceExec](slot, call, sess, h, backward)
    else:
        id = _conv_tensor_on[HostExec](slot, call, sess, h, backward)
    _put_id(call, String("dx") if backward else String("y"), id)


def _transform(slot: _SlotP, call: _CallP, cls: String) raises:
    """`transform(X)`: the row form (`_rows`), the forward, the output as rows (`_flat_rows`)."""
    var kind = slot[].kind
    var required = kind <= NN_CNN_AVGPOOL1D
    var x = _rows_input(slot, nn_cnn_array(call, 0, "X", "transform", cls), required)
    var oshape = _forward_shape(slot, x.shape)
    var rows = oshape[0]
    var flat: List[Int] = [rows, xcnn_size(oshape) // rows if rows > 0 else 0]
    var out = nn_cnn_out(call, 0, "result", flat)
    var owned = _owned_of(x)
    nn_cnn_forward_kept(slot, _entry(call), x.address, x.shape, out.address, owned^)
    nn_cnn_finish(call, out^)


def _fit(slot: _SlotP, call: _CallP, cls: String) raises:
    """`fit(X, y=None)`: Conv2d / Conv1d record n_features_in_ of the row form; BatchNorm runs one training-mode pass
    (its mode restored after); the pools, Dropout2d, the adaptive pools and BasicBlock return the layer unchanged
    (`pool_fit`, `block_fit`)."""
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        var x = _rows_input(slot, nn_cnn_array(call, 0, "X", "fit", cls), True)
        var tail = 1
        for a in range(1, len(x.shape)):  # small-loop(rank)
            tail *= x.shape[a]
        slot[].conv.n_features_in = tail
    elif kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        var x = _rows_input(slot, nn_cnn_array(call, 0, "X", "fit", cls), False)
        var was = slot[].bn.training
        slot[].bn.training = True
        try:
            var y = List[Float32](length=x.count(), fill=Float32(0))
            slot[].bn.forward(_entry(call), x.address, x.shape, nn_addr(y))
            var owned = _owned_of(x)
            slot[].bn.keep(x.address, owned^)
            _ = y^
        finally:
            slot[].bn.training = was


def nn_cnn_sync(slot: _SlotP, entry: EntryRef) raises:
    """Every value a reader needs made current on the host (an export, state_dict, a digest, an import that writes part
    of a block): on a GPU column the resident gradients, running statistics, winners and mask read back once (the
    doors' `_conv_gradient`, `_sync_running`, `_grads_host`, `_layer_indices`, `xcnn_dropout_mask`); the adaptive
    pools' dividing-route winners taken from the inner pool. A few compares when nothing is pending; never inside a
    forward or a backward."""
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        slot[].conv.sync(entry)
    elif kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        slot[].pool.sync(entry)
    elif kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        slot[].bn.sync(entry)
    elif kind == NN_CNN_DROPOUT2D:
        slot[].drop.sync(entry)
    elif kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        slot[].adaptive.sync(entry)
    else:
        slot[].block.sync(entry)


def nn_cnn_release(slot: _SlotP, entry: EntryRef) raises:
    """Every resident array of the state freed (its FREE; GPU column only)."""
    comptime if NN_CNN_DEVICE:
        var kind = slot[].kind
        if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
            slot[].conv.release(entry)
        elif kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
            slot[].pool.release(entry)
        elif kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
            slot[].bn.release(entry)
        elif kind == NN_CNN_DROPOUT2D:
            slot[].drop.release(entry)
        elif kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
            slot[].adaptive.release(entry)
        else:
            slot[].block.release(entry)


def _no_method(cls: String, method: String) raises:
    raise Error("AttributeError: '" + cls + "' object has no attribute '" + method + "'")


def _has_state_dict(kind: Int) -> Bool:
    return kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D or kind == NN_CNN_BATCHNORM2D \
        or kind == NN_CNN_BATCHNORM1D or kind == NN_CNN_BASIC_BLOCK


def _conv_entries(conv: NnCnnConv, prefix: String, trainable_only: Bool, mut names: List[String],
                  mut arrays: List[List[Float32]], mut shapes: List[List[Int]]):
    """`xcnn_conv_state`'s entries: weight (Conv1d's as (out, in // groups, k)), bias with one."""
    names.append(prefix + "weight")
    arrays.append(conv.weight.copy())
    var ws = conv.weight_shape()
    shapes.append([ws[0], ws[1], ws[3]] if conv.one else ws^)
    if conv.bias:
        names.append(prefix + "bias")
        arrays.append(conv.bias_.copy())
        shapes.append([conv.outc])


def _bn_entries(bn: NnCnnBn, prefix: String, trainable_only: Bool, mut names: List[String],
                mut arrays: List[List[Float32]], mut shapes: List[List[Int]]):
    """`xcnn_bn_state`'s arrays: weight, bias (affine), running_mean, running_var (tracked; buffers, not
    parameters)."""
    if bn.affine:
        names.append(prefix + "weight")
        arrays.append(bn.weight.copy())
        shapes.append([bn.features])
        names.append(prefix + "bias")
        arrays.append(bn.bias_.copy())
        shapes.append([bn.features])
    if bn.track and not trainable_only:
        names.append(prefix + "running_mean")
        arrays.append(bn.running_mean.copy())
        shapes.append([bn.features])
        names.append(prefix + "running_var")
        arrays.append(bn.running_var.copy())
        shapes.append([bn.features])


def _state_dict(slot: _SlotP, call: _CallP, trainable_only: Bool) raises:
    """`state_dict()` (every array and BatchNorm's num_batches_tracked, in PyTorch's order and names) or
    `parameters()` / `named_parameters()` (the trainable arrays: names ending in weight or bias), as copies in RESULT
    fields (`xcnn_layer_state`, `xcnn_layer_parameters`)."""
    nn_cnn_sync(slot, _entry(call))
    var names = List[String]()
    var arrays = List[List[Float32]]()
    var shapes = List[List[Int]]()
    var counters = List[String]()
    var counts = List[Int]()
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        _conv_entries(slot[].conv, String(""), trainable_only, names, arrays, shapes)
    elif kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        _bn_entries(slot[].bn, String(""), trainable_only, names, arrays, shapes)
        if slot[].bn.track and not trainable_only:
            counters.append(String("num_batches_tracked"))
            counts.append(slot[].bn.tracked)
    else:
        ref b = slot[].block
        _conv_entries(b.conv1, String("conv1."), trainable_only, names, arrays, shapes)
        _bn_entries(b.bn1, String("bn1."), trainable_only, names, arrays, shapes)
        _conv_entries(b.conv2, String("conv2."), trainable_only, names, arrays, shapes)
        _bn_entries(b.bn2, String("bn2."), trainable_only, names, arrays, shapes)
        if b.has_ds:
            _conv_entries(b.ds_conv, String("downsample.0."), trainable_only, names, arrays, shapes)
            _bn_entries(b.ds_bn, String("downsample.1."), trainable_only, names, arrays, shapes)
    for k in range(len(names)):  # small-loop(the layer's named arrays: at most a dozen)
        _put_array(call, names[k].copy(), arrays[k], shapes[k])
    # PyTorch's order: a batch norm's num_batches_tracked follows its arrays (a BasicBlock's are in each sublayer's
    # place; the C RESULT is keyed by name, so they are appended last here with their full names)
    for k in range(len(counters)):  # small-loop(at most one counter)
        _put_int(call, counters[k].copy(), counts[k])
    if kind == NN_CNN_BASIC_BLOCK and not trainable_only:
        ref b = slot[].block
        _put_int(call, String("bn1.num_batches_tracked"), b.bn1.tracked)
        _put_int(call, String("bn2.num_batches_tracked"), b.bn2.tracked)
        if b.has_ds:
            _put_int(call, String("downsample.1.num_batches_tracked"), b.ds_bn.tracked)


struct NnNamed(Movable):
    """The named array block of load_state_dict: name -> array index."""
    var names: List[String]
    var used: List[Bool]

    def __init__(out self, var names: List[String]):
        self.used = List[Bool](length=len(names), fill=False)
        self.names = names^

    def find(self, name: String) -> Int:
        for k in range(len(self.names)):  # small-loop(the given names: at most a dozen)
            if self.names[k] == name:
                return k
        return -1


def _names_repr(names: List[String]) -> String:
    var text = String("[")
    for k in range(len(names)):  # small-loop(the given names)
        if k > 0:
            text += ", "
        text += "'" + names[k] + "'"
    return text + "]"


def _check_names(given: NnNamed, wanted: List[String], what: String) raises:
    """`xcnn_state_mapping` (:1647): every name the layer has must be given and no other (torch's strict=True)."""
    for k in range(len(wanted)):  # small-loop(the layer's names)
        if given.find(wanted[k]) < 0:
            raise Error("ValueError: " + what + ".load_state_dict: no entry '" + wanted[k] + "'")
    if len(given.names) != len(wanted):
        raise Error("ValueError: " + what + ".load_state_dict: unexpected keys in " + _names_repr(given.names)
            + "; the layer takes " + String(len(wanted)) + " entries")


def _array_f32_count(call: _CallP, i: Int, name: String, count: Int, what: String) raises -> List[Float32]:
    """A load_state_dict array of a batch norm: float32, `count` values (copied)."""
    var a = nn_cnn_array(call, i, name, "load_state_dict", what)
    if a.count() != count:
        raise Error("ValueError: BatchNorm.load_state_dict: '" + name + "' must hold num_features (" + String(count)
            + ") values")
    return nn_copy_in(a.address, count)


def _array_int(call: _CallP, i: Int) raises -> Int:
    """num_batches_tracked: Python's int() of the value (an integer array of one value)."""
    var word = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=i]) if call[].array_dtypes != 0 else MEMBER_F32
    var code = word & MEMBER_DTYPE_MASK
    var shape = _extents(call, i)
    if xcnn_size(shape) != 1:
        raise Error("TypeError: only length-1 arrays can be converted to Python scalars")
    var address = _IP(unsafe_from_address=call[].arrays)[unsafe_offset=i]
    if code == MEMBER_I64:
        return Int(_I64P(unsafe_from_address=address)[unsafe_offset=0])
    if code == MEMBER_I32:
        return Int(_I32P(unsafe_from_address=address)[unsafe_offset=0])
    raise Error("TypeError: 'float' object cannot be interpreted as an integer")


struct NnConvLoad(Movable):
    var weight: List[Float32]
    var bias: List[Float32]

    def __init__(out self, var weight: List[Float32], var bias: List[Float32]):
        self.weight = weight^
        self.bias = bias^


def _conv_load_prepare(conv: NnCnnConv, given: NnNamed, call: _CallP, prefix: String) raises -> NnConvLoad:
    """`_xcnn_conv_load_prepare`: the names, then `_conv_set_weights`'s admission on a scratch copy (nothing
    written)."""
    var wanted: List[String] = [prefix + "weight"]
    if conv.bias:
        wanted.append(prefix + "bias")
    var w = nn_cnn_array(call, given.find(prefix + "weight"), "weight", "load_state_dict", "Conv")
    var scratch = conv.copy()
    var b_addr = 0
    var b_count = 0
    if conv.bias:
        var b = nn_cnn_array(call, given.find(prefix + "bias"), "bias", "load_state_dict", "Conv")
        b_addr = b.address
        b_count = b.count()
        scratch.set_weights(w.address, w.shape, b_addr, b_count, True)
    else:
        scratch.set_weights(w.address, w.shape, 0, 0, False)
    var weight = List[Float32]()
    var bias = List[Float32]()
    swap(weight, scratch.weight)  # swap, not a field move: the aggregate stays whole (AGENTS.md part 6)
    swap(bias, scratch.bias_)
    return NnConvLoad(weight^, bias^)


struct NnBnLoad(Movable):
    var arrays: List[List[Float32]]
    var tracked: Int

    def __init__(out self, var arrays: List[List[Float32]], tracked: Int):
        self.arrays = arrays^
        self.tracked = tracked


def _bn_names(bn: NnCnnBn, prefix: String) -> List[String]:
    var names = List[String]()
    if bn.affine:
        names.append(prefix + "weight")
        names.append(prefix + "bias")
    if bn.track:
        names.append(prefix + "running_mean")
        names.append(prefix + "running_var")
        names.append(prefix + "num_batches_tracked")
    return names^


def _bn_load_prepare(bn: NnCnnBn, given: NnNamed, call: _CallP, prefix: String) raises -> NnBnLoad:
    """`xcnn_bn_load_prepare` (:629-663): every array of num_features values, the counter an int."""
    var arrays = List[List[Float32]]()
    var c = bn.features
    if bn.affine:
        arrays.append(_array_f32_count(call, given.find(prefix + "weight"), "weight", c, "BatchNorm"))
        arrays.append(_array_f32_count(call, given.find(prefix + "bias"), "bias", c, "BatchNorm"))
    var tracked = bn.tracked
    if bn.track:
        arrays.append(_array_f32_count(call, given.find(prefix + "running_mean"), "running_mean", c, "BatchNorm"))
        arrays.append(_array_f32_count(call, given.find(prefix + "running_var"), "running_var", c, "BatchNorm"))
        tracked = _array_int(call, given.find(prefix + "num_batches_tracked"))
    return NnBnLoad(arrays^, tracked)


def _bn_load_commit(mut bn: NnCnnBn, var load: NnBnLoad):
    var k = 0
    if bn.affine:
        bn.weight = load.arrays[0].copy()
        bn.bias_ = load.arrays[1].copy()
        k = 2
    if bn.track:
        bn.running_mean = load.arrays[k].copy()
        bn.running_var = load.arrays[k + 1].copy()
        bn.tracked = load.tracked
        bn.running_changed()


def _load_state_dict(slot: _SlotP, call: _CallP) raises:
    """`load_state_dict(sd)`: the names (strict), every array admitted and built first, then written (BasicBlock all
    or nothing: `xcnn_block_state` :1798-1823). Pending resident values are read back first (an untouched one keeps
    its value); the replaced weights are pinned again and the running statistics uploaded again at the next forward."""
    nn_cnn_sync(slot, _entry(call))
    var names = List[String]()
    for i in range(call[].array_count):  # small-loop(the given names: at most a dozen)
        names.append(_array_key(call, i))
    var given = NnNamed(names^)
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        var wanted: List[String] = ["weight"]
        if slot[].conv.bias:
            wanted.append("bias")
        _check_names(given, wanted, "Conv")
        var load = _conv_load_prepare(slot[].conv, given, call, String(""))
        swap(slot[].conv.weight, load.weight)  # swap, not a field move: the aggregate stays whole (AGENTS.md part 6)
        swap(slot[].conv.bias_, load.bias)
        slot[].conv.weights_changed()
        return
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        _check_names(given, _bn_names(slot[].bn, String("")), "BatchNorm")
        var load = _bn_load_prepare(slot[].bn, given, call, String(""))
        _bn_load_commit(slot[].bn, load^)
        return
    # BasicBlock: every given name routed to one sublayer by its prefix, then each sublayer's strict check
    ref b = slot[].block
    var prefixes: List[String] = ["conv1.", "bn1.", "conv2.", "bn2."]
    if b.has_ds:
        prefixes.append("downsample.0.")
        prefixes.append("downsample.1.")
    for k in range(len(given.names)):  # small-loop(the given names)
        var matched = False
        for i in range(len(prefixes)):  # small-loop(at most 6 sublayers): name routing, no data
            if given.names[k].startswith(prefixes[i]):
                matched = True
                break
        if not matched:
            raise Error("ValueError: BasicBlock.load_state_dict: unexpected key '" + given.names[k] + "'")
    for i in range(len(prefixes)):  # small-loop(at most 6 sublayers): each sublayer's strict name check
        var part = List[String]()
        for k in range(len(given.names)):  # small-loop(the given names)
            if given.names[k].startswith(prefixes[i]):
                part.append(String(given.names[k].removeprefix(prefixes[i])))
        var sub = NnNamed(part^)
        if i % 2 == 0:
            # the sublayer's flag read in place (a conditional expression of the layers would copy them)
            var has_bias = b.conv1.bias if i == 0 else (b.conv2.bias if i == 2 else b.ds_conv.bias)
            var wanted: List[String] = ["weight"]
            if has_bias:
                wanted.append("bias")
            _check_names(sub, wanted, "Conv")
        else:
            var affine = b.bn1.affine if i == 1 else (b.bn2.affine if i == 3 else b.ds_bn.affine)
            var track = b.bn1.track if i == 1 else (b.bn2.track if i == 3 else b.ds_bn.track)
            var wanted = List[String]()
            if affine:
                wanted.append("weight")
                wanted.append("bias")
            if track:
                wanted.append("running_mean")
                wanted.append("running_var")
                wanted.append("num_batches_tracked")
            _check_names(sub, wanted, "BatchNorm")
    var c1 = _conv_load_prepare(b.conv1, given, call, String("conv1."))
    var n1 = _bn_load_prepare(b.bn1, given, call, String("bn1."))
    var c2 = _conv_load_prepare(b.conv2, given, call, String("conv2."))
    var n2 = _bn_load_prepare(b.bn2, given, call, String("bn2."))
    if b.has_ds:
        var c3 = _conv_load_prepare(b.ds_conv, given, call, String("downsample.0."))
        var n3 = _bn_load_prepare(b.ds_bn, given, call, String("downsample.1."))
        swap(b.ds_conv.weight, c3.weight)
        swap(b.ds_conv.bias_, c3.bias)
        _bn_load_commit(b.ds_bn, n3^)
    swap(b.conv1.weight, c1.weight)
    swap(b.conv1.bias_, c1.bias)
    _bn_load_commit(b.bn1, n1^)
    swap(b.conv2.weight, c2.weight)
    swap(b.conv2.bias_, c2.bias)
    _bn_load_commit(b.bn2, n2^)
    b.weights_changed()


def _set_weights(slot: _SlotP, call: _CallP, cls: String) raises:
    """`set_weights(weight, bias=None)` (`_conv_set_weights`)."""
    var w = nn_cnn_array(call, 0, "weight", "set_weights", cls)
    if _given(call, 1):
        var b = nn_cnn_array(call, 1, "bias", "set_weights", cls)
        slot[].conv.set_weights(w.address, w.shape, b.address, b.count(), True)
    else:
        slot[].conv.set_weights(w.address, w.shape, 0, 0, False)


def _train(slot: _SlotP, mode: Bool):
    var kind = slot[].kind
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        slot[].bn.training = mode
    elif kind == NN_CNN_DROPOUT2D:
        slot[].drop.training = mode
    else:
        slot[].block.set_training(mode)


def _reset(slot: _SlotP, cls: String, parameters: Bool) raises:
    """`reset_parameters()` (`parameters`) and `reset_running_stats()` as torch's, by the constructor's own bodies: a
    convolution's weight and bias drawn again from the next seed of the process's default sequence
    (`default_stream_layer_seed`, as a layer made with random_state=None); a batch norm's ones and zeros, its running mean
    0 and variance 1 with the count of batches 0. The resident copies are uploaded again at the next call. The gradients
    of the last backward stay, as torch's do. Once per call."""
    var kind = slot[].kind
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        if parameters:
            slot[].bn.init_arrays()
        elif slot[].bn.track:
            slot[].bn.init_running()
        slot[].bn.tracked = 0
        slot[].bn.running_changed()
        return
    if not parameters or (kind != NN_CNN_CONV2D and kind != NN_CNN_CONV1D):
        _no_method(cls, "reset_parameters" if parameters else "reset_running_stats")
    slot[].conv.init_weights(default_stream_layer_seed())


def _method(slot: _SlotP, call: _CallP) raises:
    var kind = slot[].kind
    var cls = nn_cnn_class_name(kind)
    var query = call[].block
    if query == NN_CNN_Q_FORWARD:
        _forward(slot, call, nn_cnn_array(call, 0, "x", "forward", cls), String("y"))
    elif query == NN_CNN_Q_BACKWARD:
        _backward(slot, call, cls)
    elif query == NN_CNN_Q_TRANSFORM:
        _transform(slot, call, cls)
    elif query == NN_CNN_Q_FIT:
        _fit(slot, call, cls)
    elif query == NN_CNN_Q_SET_WEIGHTS:
        if kind != NN_CNN_CONV2D and kind != NN_CNN_CONV1D:
            _no_method(cls, "set_weights")
        _set_weights(slot, call, cls)
    elif query == NN_CNN_Q_STATE_DICT or query == NN_CNN_Q_PARAMETERS or query == NN_CNN_Q_NAMED_PARAMETERS:
        if not _has_state_dict(kind):
            _no_method(cls, "state_dict" if query == NN_CNN_Q_STATE_DICT else (
                "parameters" if query == NN_CNN_Q_PARAMETERS else "named_parameters"))
        _state_dict(slot, call, query != NN_CNN_Q_STATE_DICT)
    elif query == NN_CNN_Q_LOAD_STATE_DICT:
        if not _has_state_dict(kind):
            _no_method(cls, "load_state_dict")
        _load_state_dict(slot, call)
    elif query == NN_CNN_Q_PIN_WEIGHTS or query == NN_CNN_Q_UNPIN_WEIGHTS:
        # `pin_weights` / `unpin_weights` (conv door :1684-1697): weights resident on the device across calls. A C
        # layer state on a GPU column keeps them resident already (pinned at its first resident call, again after
        # they change: `NnCnnConv.pin`); pin_weights pins now, unpin_weights drops the pin (the next call pins
        # again, as Python's `_auto_pin`). The CPU column's host image pins nothing (`_pin_values`' flag test).
        if kind != NN_CNN_CONV2D and kind != NN_CNN_CONV1D:
            _no_method(cls, "pin_weights" if query == NN_CNN_Q_PIN_WEIGHTS else "unpin_weights")
        if query == NN_CNN_Q_PIN_WEIGHTS:
            slot[].conv.pin(_entry(call))
        else:
            slot[].conv.unpin()
    elif query == NN_CNN_Q_TRAIN or query == NN_CNN_Q_EVAL:
        if kind != NN_CNN_BATCHNORM2D and kind != NN_CNN_BATCHNORM1D and kind != NN_CNN_DROPOUT2D \
                and kind != NN_CNN_BASIC_BLOCK:
            _no_method(cls, "train" if query == NN_CNN_Q_TRAIN else "eval")
        _train(slot, _value_truthy(call, 0, True) if query == NN_CNN_Q_TRAIN else False)
    elif query == NN_CNN_Q_FORWARD_TENSOR or query == NN_CNN_Q_BACKWARD_TENSOR:
        _conv_tensor(slot, call, cls, query == NN_CNN_Q_BACKWARD_TENSOR)  # lane nn-graph2
    elif query == NN_CNN_Q_SET_INDICES:
        # lane fault-arms: `indices_ = v` of a max pool (one call, no loop of the layer's own)
        if kind != NN_CNN_MAXPOOL2D and kind != NN_CNN_MAXPOOL1D and kind != NN_CNN_ADAPTIVE_MAX:
            _no_method(cls, "set_indices")
        if not _given(call, 0):
            raise Error("TypeError: " + cls + ".set_indices() missing 1 required positional argument: 'value'")
        var word = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=0]) if call[].array_dtypes != 0 else MEMBER_F32
        var shape = _extents(call, 0)
        if (word & _LAYOUT_COLUMN_MAJOR) != 0 and len(shape) > 1:
            raise Error("TypeError: pool indices must be contiguous native int32")
        _set_pool_indices(slot, _IP(unsafe_from_address=call[].arrays)[unsafe_offset=0], xcnn_size(shape),
                          word & MEMBER_DTYPE_MASK)
    elif query == NN_CNN_Q_RESET_PARAMETERS or query == NN_CNN_Q_RESET_RUNNING_STATS:
        _reset(slot, cls, query == NN_CNN_Q_RESET_PARAMETERS)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + cls + " has no method query " + String(query))


# ---------------------------------------------------------------------------------------------------------------
# fitted-state blocks


def _block_count(slot: _SlotP) -> Int:
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        return 5
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        return 7
    if kind == NN_CNN_BASIC_BLOCK:
        return 11 + (5 if slot[].block.has_ds else 0)
    return 2


def _scalars(slot: _SlotP) -> List[Float64]:
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        ref c = slot[].conv
        return [Float64(c.inc), Float64(c.outc), Float64(c.kh), Float64(c.kw), Float64(c.sh), Float64(c.sw),
                Float64(c.pads[0]), Float64(c.pads[1]), Float64(c.pads[2]), Float64(c.pads[3]), Float64(c.dh),
                Float64(c.dw), Float64(c.groups), 1.0 if c.bias else 0.0, Float64(c.mode), Float64(c.n_features_in)]
    if kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        ref s = slot[].pool.settings
        return [Float64(s.kh), Float64(s.kw), Float64(s.sh), Float64(s.sw), Float64(s.ph), Float64(s.pw),
                Float64(s.dh), Float64(s.dw), 1.0 if s.ceil_mode else 0.0, 1.0 if s.include_pad else 0.0,
                Float64(s.divisor)]
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        ref b = slot[].bn
        var nan = nan_f64()  # the one float64 NaN word, a constant
        return [Float64(b.features), b.eps, nan if b.momentum_none else b.momentum, 1.0 if b.affine else 0.0,
                1.0 if b.track else 0.0, Float64(b.tracked), 1.0 if b.training else 0.0]
    if kind == NN_CNN_DROPOUT2D:
        ref d = slot[].drop
        return [d.p, Float64(d.calls), 1.0 if d.training else 0.0]
    if kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        return [Float64(slot[].adaptive.oh), Float64(slot[].adaptive.ow)]
    ref k = slot[].block
    return [Float64(k.inc), Float64(k.outc), Float64(k.stride), 1.0 if k.has_ds else 0.0, 1.0 if k.training else 0.0,
            Float64(k.bn1.tracked), Float64(k.bn2.tracked), Float64(k.ds_bn.tracked)]


def _block_arrays(slot: _SlotP) -> List[Int]:
    """BasicBlock's array blocks as (sublayer, array) codes in state_dict order: sublayer 0 conv1, 1 bn1, 2 conv2,
    3 bn2, 4 shortcut conv, 5 shortcut bn; array 0 weight, 1 bias, 2 running_mean, 3 running_var."""
    var codes: List[Int] = [0, 10, 11, 12, 13, 20, 30, 31, 32, 33]
    if slot[].block.has_ds:
        codes.append(40)
        codes.append(50)
        codes.append(51)
        codes.append(52)
        codes.append(53)
    return codes^


def _block_ref(slot: _SlotP, code: Int) -> MutPointer[List[Float32], MutUntrackedOrigin]:
    """The block's array `code` (`_block_arrays`)."""
    var sub = code // 10
    var which = code % 10
    if sub == 0 or sub == 2 or sub == 4:
        var c = MutPointer[NnCnnConv, MutUntrackedOrigin](
            unsafe_from_address=Int(Pointer(to=slot[].block.conv1)) if sub == 0 else (
                Int(Pointer(to=slot[].block.conv2)) if sub == 2 else Int(Pointer(to=slot[].block.ds_conv))))
        return MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=c[].weight)))
    var b = MutPointer[NnCnnBn, MutUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=slot[].block.bn1)) if sub == 1 else (
            Int(Pointer(to=slot[].block.bn2)) if sub == 3 else Int(Pointer(to=slot[].block.ds_bn))))
    if which == 0:
        return MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=b[].weight)))
    if which == 1:
        return MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=b[].bias_)))
    if which == 2:
        return MutPointer[List[Float32], MutUntrackedOrigin](
            unsafe_from_address=Int(Pointer(to=b[].running_mean)))
    return MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=b[].running_var)))


def _view(values: List[Float32], rows: Int, given: Bool) -> MemberMatrix:
    if not given:
        return MemberMatrix(0, 0, 0, MEMBER_NONE)
    var cols = len(values) // rows if rows > 0 else 0
    return MemberMatrix(Int(values.unsafe_ptr()), rows, cols, MEMBER_F32)


def _array_view(slot: _SlotP, index: Int) raises -> MemberMatrix:
    """Array block `index` (0-based after SCALARS) as a view of the state's own words (module note)."""
    var kind = slot[].kind
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        ref c = slot[].conv
        if index == 0:
            return _view(c.weight, c.outc, True)
        if index == 1:
            return _view(c.bias_, 1, True)
        if index == 2:
            return _view(c.grad_weight, c.outc, c.has_grad)
        return _view(c.grad_bias, 1, c.has_grad)
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        ref b = slot[].bn
        if index == 0:
            return _view(b.weight, 1, True)
        if index == 1:
            return _view(b.bias_, 1, True)
        if index == 2:
            return _view(b.running_mean, 1, b.track)
        if index == 3:
            return _view(b.running_var, 1, b.track)
        if index == 4:
            return _view(b.grad_weight, 1, b.has_grad)
        return _view(b.grad_bias, 1, b.has_grad)
    if kind == NN_CNN_DROPOUT2D:
        ref d = slot[].drop
        var rows = d.mask_shape[0] if d.has_mask and len(d.mask_shape) > 0 else 1
        return _view(d.mask, rows, d.has_mask)
    if kind == NN_CNN_BASIC_BLOCK:
        var codes = _block_arrays(slot)
        var p = _block_ref(slot, codes[index])
        var rows = 1
        if codes[index] // 10 == 0 or codes[index] // 10 == 2 or codes[index] // 10 == 4:
            rows = slot[].block.outc
        return _view(p[], rows, True)
    # the pools and the adaptive pools: the winners (int32)
    var has = slot[].pool.has_idx if kind <= NN_CNN_AVGPOOL1D else slot[].adaptive.has_idx
    if not has:
        return MemberMatrix(0, 0, 0, MEMBER_NONE)
    var idx_address = Int(slot[].pool.idx.unsafe_ptr()) if kind <= NN_CNN_AVGPOOL1D else Int(
        slot[].adaptive.idx.unsafe_ptr())
    var shape = slot[].pool.idx_shape.copy() if kind <= NN_CNN_AVGPOOL1D else slot[].adaptive.idx_shape.copy()
    var rows = shape[0]
    return MemberMatrix(idx_address, rows, xcnn_size(shape) // rows if rows > 0 else 0, MEMBER_I32)


#: leftovers3 (nn-cnn2): Conv2d / Conv1d's n_features_in_, read BY NAME only (outside the walk): Python sets it at the
#: layer's first forward / fit, so before it the attribute does not exist (AttributeError), never -1
comptime NN_CNN_B_N_FEATURES_IN = 40
#: lane parity-large-c (G18, Andrew 2026-12-08: restore origin/main's normalized config attributes): Conv2d / Conv1d
#: and the four pools' kernel_size, stride, dilation and padding as the PAIRS the old doors set at construction
#: (origin/main bindings/xcnn_conv_native_door.mojo:191-203 `_size_pair`: an int n is (n, n), a 1-D layer's (1, n);
#: padding (pads top, left) unless given as text; bindings/xcnn_pool_native_door.mojo:457-484 `_pool_pair`: a 1-D
#: pool's (1, n), its padding (0, n)), read BY NAME only (outside the save walk). The core normalized them once at
#: construction (x_cnn/nn_cnn_admit.mojo); each read answers two float64 words of the state, no other work.
comptime NN_CNN_B_KERNEL_SIZE = 41
comptime NN_CNN_B_STRIDE = 42
comptime NN_CNN_B_DILATION = 43
comptime NN_CNN_B_PADDING = 44


def _config_pair(slot: _SlotP, which: Int) raises -> MemberMatrix:
    """Config pair `which` (0 kernel_size, 1 stride, 2 dilation, 3 padding) of a convolution or a pool as a 1 x 2
    float64 view of `slot[].scalars` (refreshed here; kept for the view's life, as an export of SCALARS keeps it). Once
    per attribute read."""
    var kind = slot[].kind
    var names: List[String] = ["kernel_size", "stride", "dilation", "padding"]
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        if which == 3:
            var top = Float64(slot[].conv.pads[0])
            var left = Float64(slot[].conv.pads[2])
            slot[].scalars = [top, left]  # (top, left): the old door's tuple
            return MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
        slot[].scalars = _scalars(slot)
        var at = 2 if which == 0 else (4 if which == 1 else 10)  # kh kw | sh sw | dh dw (module note)
        return MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + at * 8, 1, 2, MEMBER_F64)
    if kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        slot[].scalars = _scalars(slot)
        var at = 0 if which == 0 else (2 if which == 1 else (6 if which == 2 else 4))  # kh kw | sh sw | dh dw | ph pw
        return MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + at * 8, 1, 2, MEMBER_F64)
    raise Error("AttributeError: '" + nn_cnn_class_name(kind) + "' object has no attribute '" + names[which] + "'")


#: lane parity-large-c (G18, the rank-4 attributes): the FULL shape of array block i (FAMILY + i) at FAMILY + 50 + i,
#: and Conv1d's weight1d_ (out, in / groups, k) at FAMILY + 49, as float64 extents, read BY NAME only (the schema's
#: "shape_block": core/member_schema_run.mojo `_shape_of_block`), as origin/main's doors shaped the arrays
#: (bindings/xcnn_conv_native_door.mojo:207-215: weights (out, in / groups, kh, kw), Conv1d weight1d_ rank 3;
#: xcnn_pool_native_door.mojo:736: indices_ / mask_ in the forward's shape). The array blocks stay 2-D (same words).
comptime NN_CNN_B_WEIGHT1D_SHAPE = 49
comptime NN_CNN_B_SHAPE_OF = 50


def _shape_of(slot: _SlotP, index: Int) raises -> MemberMatrix:
    """The extents of array block `index` (or -1: Conv1d's weight1d_) as a 1 x r float64 view of `slot[].scalars`
    (refreshed here). Once per shape read."""
    var kind = slot[].kind
    var dims = List[Int]()
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        var outc = slot[].conv.outc
        var per_group = slot[].conv.inc // slot[].conv.groups
        if index == -1:
            dims = [outc, per_group, slot[].conv.kw]
        elif index == 0 or index == 2:
            dims = [outc, per_group, slot[].conv.kh, slot[].conv.kw]
        else:
            dims = [outc]
    elif kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        dims = slot[].pool.idx_shape.copy()
    elif kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        dims = slot[].adaptive.idx_shape.copy()
    elif kind == NN_CNN_DROPOUT2D:
        dims = slot[].drop.mask_shape.copy()
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + nn_cnn_class_name(kind) + " member has no shape block for array " + String(index))
    if len(dims) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + nn_cnn_class_name(kind) + " array " + String(index) + " has no shape yet")
    var words = List[Float64](capacity=len(dims))
    for k in range(len(dims)):  # small-loop(the extents: at most four)
        words.append(Float64(dims[k]))
    slot[].scalars = words^
    return MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)


def _export(slot: _SlotP, call: _CallP) raises:
    var block = call[].block
    var count = _block_count(slot)
    if (block >= MEMBER_BLOCK_FAMILY + NN_CNN_B_WEIGHT1D_SHAPE and block < MEMBER_BLOCK_FAMILY + NN_CNN_B_SHAPE_OF + 8
            and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0):
        var at = block - MEMBER_BLOCK_FAMILY
        call[].dst = _shape_of(slot, -1 if at == NN_CNN_B_WEIGHT1D_SHAPE else at - NN_CNN_B_SHAPE_OF)
        call[].block = block
        call[].out_cols = count
        return
    if (block >= MEMBER_BLOCK_FAMILY + NN_CNN_B_KERNEL_SIZE and block <= MEMBER_BLOCK_FAMILY + NN_CNN_B_PADDING
            and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0):
        call[].dst = _config_pair(slot, block - MEMBER_BLOCK_FAMILY - NN_CNN_B_KERNEL_SIZE)
        call[].block = block
        call[].out_cols = count
        return
    if block == MEMBER_BLOCK_FAMILY + NN_CNN_B_N_FEATURES_IN and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        var kind = slot[].kind
        if (kind != NN_CNN_CONV2D and kind != NN_CNN_CONV1D) or slot[].conv.n_features_in < 0:
            raise Error("AttributeError: '" + nn_cnn_class_name(kind) + "' object has no attribute 'n_features_in_'")
        slot[].scalars = _scalars(slot)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 15 * 8, 1, 1, MEMBER_F64)  # word 15
        call[].block = block
        call[].out_cols = count
        return
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + nn_cnn_class_name(slot[].kind) + " member has " + String(count) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        slot[].scalars = _scalars(slot)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block >= MEMBER_BLOCK_FAMILY and block < MEMBER_BLOCK_FAMILY + count - 1:
        # an array block reads the host words: pending resident values read back first (`nn_cnn_sync`; nothing when
        # none is pending)
        nn_cnn_sync(slot, _entry(call))
        call[].dst = _array_view(slot, block - MEMBER_BLOCK_FAMILY)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + nn_cnn_class_name(slot[].kind) + " member has no block " + String(block))
    call[].block = block
    call[].out_cols = count


def _replace(mut target: List[Float32], src: MemberMatrix, count: Int, name: String) raises:
    """An IMPORT of one float32 block: `count` words (the attribute's size), copied."""
    if src.dtype != MEMBER_F32 or src.rows * src.cols != count:
        raise Error("ValueError: mojolearn core: " + name + " takes " + String(count) + " float32 values")
    target = nn_copy_in(src.data, count)


def _import(slot: _SlotP, call: _CallP) raises:
    """IMPORT of one block (a load walk, or an attribute assignment): the SCALARS block restores the counters and the
    mode words; an array block replaces that array (its size kept; a None block clears an optional one)."""
    var block = call[].block
    var count = _block_count(slot)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    ref src = call[].x
    var kind = slot[].kind
    if block == MEMBER_BLOCK_SCALARS:
        if src.dtype != MEMBER_F64 or src.rows * src.cols != len(_scalars(slot)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the SCALARS block of " + nn_cnn_class_name(kind) + " takes "
                + String(len(_scalars(slot))) + " float64 words")
        var w = _F64P(unsafe_from_address=src.data)
        if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
            slot[].conv.n_features_in = Int(w[unsafe_offset=15])
        elif kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
            slot[].bn.tracked = Int(w[unsafe_offset=5])
            slot[].bn.training = w[unsafe_offset=6] != 0.0
        elif kind == NN_CNN_DROPOUT2D:
            slot[].drop.calls = Int(w[unsafe_offset=1])
            slot[].drop.training = w[unsafe_offset=2] != 0.0
        elif kind == NN_CNN_BASIC_BLOCK:
            slot[].block.set_training(w[unsafe_offset=4] != 0.0)
            slot[].block.bn1.tracked = Int(w[unsafe_offset=5])
            slot[].block.bn2.tracked = Int(w[unsafe_offset=6])
            slot[].block.ds_bn.tracked = Int(w[unsafe_offset=7])
        return
    if block < MEMBER_BLOCK_FAMILY or block >= MEMBER_BLOCK_FAMILY + count - 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + nn_cnn_class_name(kind) + " member has no block " + String(block))
    # pending resident values read back first, so the blocks this import does not replace keep their values (the
    # doors' setters read back likewise: `_set_running`'s `_sync_running`)
    nn_cnn_sync(slot, _entry(call))
    var index = block - MEMBER_BLOCK_FAMILY
    var none = src.rows == 0 or src.dtype == MEMBER_NONE
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        var n = len(slot[].conv.weight) if index == 0 or index == 2 else slot[].conv.outc
        if index == 0:
            _replace(slot[].conv.weight, src, n, "weight_")
            slot[].conv.weights_changed()
        elif index == 1:
            _replace(slot[].conv.bias_, src, n, "bias_")
            slot[].conv.weights_changed()
        elif none:
            slot[].conv.has_grad = False
        elif index == 2:
            _replace(slot[].conv.grad_weight, src, n, "grad_weight_")
            if len(slot[].conv.grad_bias) != slot[].conv.outc:
                slot[].conv.grad_bias = List[Float32](length=slot[].conv.outc, fill=Float32(0))
            slot[].conv.has_grad = True
        else:
            _replace(slot[].conv.grad_bias, src, n, "grad_bias_")
            if len(slot[].conv.grad_weight) != len(slot[].conv.weight):
                slot[].conv.grad_weight = List[Float32](length=len(slot[].conv.weight), fill=Float32(0))
            slot[].conv.has_grad = True
        return
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        var c = slot[].bn.features
        if index == 0:
            _replace(slot[].bn.weight, src, c, "weight_")
        elif index == 1:
            _replace(slot[].bn.bias_, src, c, "bias_")
        elif index == 2 or index == 3:
            if none or not slot[].bn.track:
                raise Error("ValueError: mojolearn core: the running statistics of an untracked BatchNorm are None")
            if index == 2:
                _replace(slot[].bn.running_mean, src, c, "running_mean_")
            else:
                _replace(slot[].bn.running_var, src, c, "running_var_")
            slot[].bn.running_changed()
        elif none:
            slot[].bn.has_grad = False
        elif index == 4:
            _replace(slot[].bn.grad_weight, src, c, "grad_weight_")
            if len(slot[].bn.grad_bias) != c:
                slot[].bn.grad_bias = List[Float32](length=c, fill=Float32(0))
            slot[].bn.has_grad = True
        else:
            _replace(slot[].bn.grad_bias, src, c, "grad_bias_")
            if len(slot[].bn.grad_weight) != c:
                slot[].bn.grad_weight = List[Float32](length=c, fill=Float32(0))
            slot[].bn.has_grad = True
        return
    if kind == NN_CNN_DROPOUT2D:
        if none:
            slot[].drop.has_mask = False
            slot[].drop.mask_on_dev = False
            slot[].drop.mask = List[Float32]()
            return
        # mask_ = v (the `mask_` setter): the words replace the last forward's mask, whose shape they keep; the host
        # mask from now on (`_mask_dev = None`)
        if not slot[].drop.has_mask:
            raise Error("ValueError: mojolearn core: mask_ takes the shape of a training forward's input; none ran")
        var words = List[Float32]()
        _replace(words, src, xcnn_size(slot[].drop.mask_shape), "mask_")
        slot[].drop.set_mask(words^)
        return
    if kind == NN_CNN_BASIC_BLOCK:
        var codes = _block_arrays(slot)
        var p = _block_ref(slot, codes[index])
        _replace(p[], src, len(p[]), "a BasicBlock array")
        slot[].block.weights_changed()
        return
    # indices_ = v (the pools' setter): int32 winners of the last forward's output shape
    var is_pool = kind <= NN_CNN_AVGPOOL1D
    if none:
        if is_pool:
            slot[].pool.has_idx = False
        else:
            slot[].adaptive.has_idx = False
        return
    _set_pool_indices(slot, src.data, src.rows * src.cols, src.dtype)


# ---- the saved parts (lane w776; core/saved_parts.mojo)
#
# part 0 int64 [kind, a Dropout2d's seed (its 64 bits; it may be one the process's default sequence gave), then the walk
# index of each block that follows]; then those blocks of the walk, taken by `_import` as a model file's are: the counters
# and the mode, the weights, the running statistics, the gradients of the last backward. What a forward leaves for its
# backward alone (its input, a pool's winners, a dropout's mask) is not state: a loaded layer asks for a forward first, in
# words, so a pool holds nothing beside its settings.


def _export_saved(slot: _SlotP, call: _CallP) raises:
    var kind = slot[].kind
    var stateful = (kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D or kind == NN_CNN_BATCHNORM2D
                    or kind == NN_CNN_BATCHNORM1D or kind == NN_CNN_DROPOUT2D or kind == NN_CNN_BASIC_BLOCK)
    if (call[].flags & MEMBER_SAVED_ASK) != 0:
        call[].out_cols = 1 if stateful else 0
        return
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        slot[].saved = List[Int64]()
        return
    var asked = call[].block
    var part = saved_part(call[])
    if part == 0:
        nn_cnn_sync(slot, _entry(call))  # the resident values come down once, here
        var words: List[Int64] = [Int64(kind), bitcast[DType.int64](slot[].drop.seed), Int64(0)]
        for i in range(1, _block_count(slot) if kind != NN_CNN_DROPOUT2D else 1):  # small-loop(the layer's array blocks)
            if _array_view(slot, i - 1).rows > 0:
                words.append(Int64(i))
        swap(slot[].saved, words)
        call[].dst = saved_row_i64(slot[].saved)
    else:
        if part >= len(slot[].saved) - 1:
            raise saved_part_refused(nn_cnn_class_name(kind), part, max(len(slot[].saved) - 1, 0))
        call[].block = Int(slot[].saved[1 + part])
        call[].flags = MEMBER_BLOCK_BY_INDEX
        _export(slot, call)
        call[].flags = 0
        call[].block = asked
    call[].out_cols = len(slot[].saved) - 1


def _import_saved(slot: _SlotP, call: _CallP) raises:
    var owner = nn_cnn_class_name(slot[].kind)
    var asked = call[].block
    var part = saved_part(call[])
    var last = (call[].flags & MEMBER_IMPORT_DONE) != 0
    if part == 0:
        slot[].saved = walk_take_i64(call[].x, owner, "words")
        if len(slot[].saved) < 3 or slot[].saved[0] != Int64(slot[].kind):
            raise saved_damaged(owner, "its words are not a " + owner + "'s")
        slot[].drop.seed = bitcast[DType.uint64](slot[].saved[1])
    if last != (part == len(slot[].saved) - 2) or part > len(slot[].saved) - 2:
        raise saved_damaged(owner, "it has not its blocks")
    if part > 0:
        call[].block = Int(slot[].saved[1 + part])
        call[].flags = MEMBER_BLOCK_BY_INDEX
        _import(slot, call)
        call[].block = asked
    if last:
        slot[].saved = List[Int64]()


def _set_pool_indices(slot: _SlotP, data: Int, count: Int, dtype: Int) raises:
    """`indices_ = v` of a pool (lane fault-arms: the one body of the block IMPORT and of the set_indices query):
    int32 winners of the last max forward's output shape, copied once; the host winners from now on (the old
    setter's `_idx_dev = None`)."""
    var is_pool = slot[].kind <= NN_CNN_AVGPOOL1D
    var has = slot[].pool.has_idx if is_pool else slot[].adaptive.has_idx
    if not has:
        raise Error("ValueError: mojolearn core: indices_ takes the shape of a max forward's output; none ran")
    var n = xcnn_size(slot[].pool.idx_shape) if is_pool else xcnn_size(slot[].adaptive.idx_shape)
    if dtype != MEMBER_I32 or count != n:
        raise Error("TypeError: pool indices must be contiguous native int32")
    var words = List[Int32](length=n, fill=Int32(0))
    unsafe_memcpy(dest=words.unsafe_ptr(), src=_I32P(unsafe_from_address=data), count=n)
    # audit fault-arms (2026-12-09): a winner is a position in its input plane (h * W + w of the last forward's
    # (N, C, H, W), the 1-D forms H = 1); one outside [0, H * W) is refused, never kept for backward. Once per set.
    var xs = slot[].pool.x_shape.copy() if is_pool else slot[].adaptive.x_shape.copy()
    var plane = 1
    for a in range(2, len(xs)):  # small-loop(the input's spatial dims: one or two)
        plane *= xs[a]
    for i in range(n):  # small-loop(one assignment's winners, read once)
        if Int(words[i]) < 0 or Int(words[i]) >= plane:
            raise Error("ValueError: pool indices must lie in [0, " + String(plane) + "): index " + String(i)
                + " is " + String(words[i]))
    if is_pool:
        slot[].pool.set_indices(words^)
    else:
        slot[].adaptive.set_indices(words^)


# ---------------------------------------------------------------------------------------------------------------
# the entries


def _nn_cnn_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        var can = MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        if call[].state != 0:
            # lane core11 (wave 6 item 6, TWO-STATE CALLS; core/process_lock.mojo), kind-exact. The pools, Dropout2d
            # and the adaptive pools keep no other state's words: their device-tensor forms (`_conv_tensor`) read and
            # make tensors of the Session NAMED at the call (its last ESTIMATOR value: capi `_call_locks` then takes the
            # process lock, which the Session's own calls take), and their kept arrays are their own (winners, mask);
            # their store is locked and its slots never move (`_mint` / `_STORE.lookup`); the x_cnn entry and device context
            # are the ones the cnn family already runs GIL_FREE (lock-device-TABLE.md row 46). They run under their own
            # state lock. Conv2d / Conv1d (x_cnn/nn_cnn_layers.mojo NnCnnConv.x_ext :240, set by forward_ext :612, and
            # x_at :216 via `keep` on the CPU column), BatchNorm2d / 1d (NnCnnBn.x_at :1021, `keep` :1238 from
            # forward_ext :1207) and BasicBlock (NnCnnBlock.x_ext :1831, set :2024) KEEP a Session tensor's words after
            # a device-tensor forward and read them in a later host backward that names no Session (:507-511, :542,
            # :2154): a state reached indirectly, so they stay on the process lock (the design's rule)
            var kind = _SlotP(unsafe_from_address=_STORE.lookup(call[].state - NN_CNN_HANDLE_TAG))[].kind
            if (kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D) or kind == NN_CNN_DROPOUT2D or (
                    kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX):
                can |= MEMBER_GIL_FREE | MEMBER_STATE_LOCKED
        return can
    if operation == MEMBER_OP_NEW:
        if call[].param_count < 1 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CNN layer member takes its kind word")
        call[].state = _mint(nn_cnn_slot_new(_words_of(call), (call[].flags & MEMBER_NEW_LOADED) != 0))
        return 0
    if operation == MEMBER_OP_FREE:
        comptime if NN_CNN_DEVICE:
            # the state's resident arrays go with it (the owner's finalizer in Python); a refused free of one does not
            # keep the state (its handle is released below either way)
            var live = _SlotP(unsafe_from_address=_STORE.lookup(call[].state - NN_CNN_HANDLE_TAG))
            try:
                nn_cnn_release(live, _entry(call))
            except:
                pass
        _ = _STORE.release(call[].state - NN_CNN_HANDLE_TAG)  # the state is freed here, after the store's unlock
        call[].state = 0
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state - NN_CNN_HANDLE_TAG))
    var cls = nn_cnn_class_name(slot[].kind)
    if operation == MEMBER_OP_PREDICT:
        if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
            member_unsupported(cls, operation)
        _method(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        if call[].block >= MEMBER_BLOCK_SAVED:
            _export_saved(slot, call)
        else:
            _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        if call[].block >= MEMBER_BLOCK_SAVED:
            _import_saved(slot, call)
        else:
            _import(slot, call)
    elif operation == MEMBER_OP_OUTPUTS:
        call[].out_cols = 0
        call[].out_dtype = MEMBER_F32
    else:
        member_unsupported(cls, operation)
    return 0


def nn_cnn_layer_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the CNN layers (family 64 kinds 0-11) alone."""
    try:
        var word = _nn_cnn_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def _ours(operation: Int, aa: Int, na: Int, np: Int, nf: Int) raises -> Bool:
    """Whether this call belongs to the CNN layers: NEW of kind 0 .. 11, or a state handle with the tag."""
    var call = _CallP(unsafe_from_address=member_call_from_spans(operation, aa, na, np, nf))
    if operation == MEMBER_OP_NEW:
        if call[].param_count < 1 or not call[].params:
            return False
        var kind = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
        return kind >= 0 and kind <= NN_CNN_LAST_KIND
    if operation == MEMBER_OP_CAPABILITIES and call[].state == 0:
        return False
    return call[].state >= NN_CNN_HANDLE_TAG


def nn_layer_family_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the whole NN_LAYER family (64): the CNN layers here, every other kind (LayerNorm, the layer
    specifications) lane NN2a's `nn_layer_member_v2`. CAPABILITIES of no state answers both members' union."""
    var ours = False
    try:
        ours = _ours(operation, aa, na, np, nf)
        if operation == MEMBER_OP_CAPABILITIES:
            var call = _CallP(unsafe_from_address=member_call_from_spans(operation, aa, na, np, nf))
            if call[].state == 0:
                var other = 0
                var status = nn_layer_member_v2(operation, aa, na, pp, np, ff, nf, Int(Pointer(to=other)),
                                                context, sink)
                if status != 0:
                    return status
                if result:
                    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = (
                        other | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT)
                return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
    if ours:
        return nn_cnn_layer_member_v2(operation, aa, na, pp, np, ff, nf, result, context, sink)
    return nn_layer_member_v2(operation, aa, na, pp, np, ff, nf, result, context, sink)
