# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRAINING FUNCTIONS' TYPED ENTRY (lane NN2b OPTIM-FN, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.3, 14):
the work the Python doors do around the training image's two typed tables, moved into core, Python-free, for the
public training functions of `mojolearn` and `mojolearn.training`:

  0 linear_forward  1 linear_backward  2 rms_norm_forward  3 rms_norm_backward  4 embedding_forward
  5 embedding_backward  6 cross_entropy  7 accumulation_is_aligned  8 accumulate_grads  9 clip_grad_norm_
  10 chunked_lm_head_loss  11 mlp_inference_sessions  12 residual_dropout  13 residual_dropout_backward
  16 layer_norm_forward  17 layer_norm_backward  18 supported_ops (importers)
  19 .. 33 mojolearn.nn.init (lane w682: uniform_ normal_ trunc_normal_ constant_ ones_ zeros_ eye_ dirac_
     xavier_uniform_ xavier_normal_ kaiming_uniform_ kaiming_normal_ orthogonal_ sparse_ calculate_gain; their bodies
     and request words: training/nn_init_run.mojo, on the primitive table at address 4)

ONE BODY. Every operation runs the SAME table operation its Python door runs, on the same column, with the same words:
  the neural primitive table (core/native_descriptor_abi.mojo PRIMITIVE_ABI_NAME; training/host/
    native_primitive_dispatch.mojo `host_primitive_v1` on the CPU column, training/native_primitive_dispatch.mojo
    `native_primitive_v1` on a GPU column): linear 4 / 5, rms_norm 2 / 3, embedding 0 / 1, cross_entropy 8
    (bindings/training_linear_native_unpack.mojo, training_rms_native_unpack.mojo, training_embedding_native_door.mojo,
    training_cross_entropy_native_door.mojo: their host routes);
  the optimizer native table (training/optimizer_native_api.mojo OPTIMIZER_NATIVE_ABI; training/host/
    optimizer_native.mojo `optimizer_host_v1`, training/optimizer_native_gpu.mojo `optimizer_gpu_v1`): clip
    OPT_NATIVE_CLIP, accumulate OPT_NATIVE_ACCUMULATE (bindings/optimizer_public_door.mojo `door_clip`,
    `door_accumulate`), residual dropout 16 / 17, the chunked head 20 / 21, MLP sessions 22
    (bindings/training_extra_native_door.mojo);
  the sequence table (sequence/layer_ops_host_dispatch.mojo / layer_ops_device_dispatch.mojo `layer_ops_native_v1`,
    SEQ_LAYER_NORM 30; bindings/sequence_layers_native_door.mojo `_run`'s host route): layer_norm.
  accumulation_is_aligned is training/checks/optimizer_contract.mojo `microbatch_split_is_identical` (the router's
  own call). (14 numeric_mode_used and 15 vendor_used were deleted: the library's numeric_mode() and vendor() answer
  them; a C library is one column and one mode.)
The route row (core/function_rows_nn2b.mojo) lends the three tables of THIS library's column by address.

THE REQUEST (descriptor; borrowed until return):
  addresses (NN2B_FN_ADDRESSES 10): 0 .. 3 the operation's arrays in its signature order (A B C D), 4 the primitive
    table, 5 the optimizer table, 6 the sequence table (route companions), 7 the entry's own FnResult (written into the
    entry's own copy of the address words; the call lends 0), 8 the ARRAY LIST's table (accumulate_grads'
    microbatch_grads: NAMED, items "a" or "a.j"; clip_grad_norm_'s grads, mlp_inference_sessions' inputs: UNNAMED),
    9 normalized_shape's numbers (layer_norm, its array form)
  ints (NN2B_FN_INTS 56): 52 + s the dtype word of the array at address s (0 where the array takes no device memory):
    with the device bit (core/device_write.mojo DEVICE_ARRAY_BIT) the array is read where it lies and every array the
    call answers stays on the device (lane w923; core/lent_call.mojo); 9 s / 9 s + 1 .. 9 s + 8 the rank and extents of the array at address s (s = 0 .. 3);
    36 ignore_index, 37 reduction (0 none, 1 sum, 2 mean), 38 num_items, 39 num_items given, 40 return_grad,
    41 vocab, 42 tokens, 43 tokens given, 44 accumulation_steps, 45 seed, 46 stream, 47 offset,
    48 normalized_shape's form (0 None, 1 int, 2 sequence), 49 its sequence's count, 50 its int, 51 error_if_nonfinite
  floats (NN2B_FN_FLOATS 5): 0 eps, 1 label_smoothing, 2 max_norm, 3 norm_type, 4 p
THE RESULT WORD: the RESULT this entry mints (core/fn_entry_kit.mojo FnResult), its fields Python's return values:
  arrays float32 in Python's shapes, Python's float a float64 field of rank 0, Python's bool a uint8 field of rank 0,
  Python's str a TEXT field of one value.

IN PLACE: clip_grad_norm_ scales the caller's float32 gradients IN PLACE, as Python does (the torch contract the
trailing underscore names); its items are the caller's own buffers, never cast (a non-float32 item is refused in the
door's words), so the table writes them where they are. SHARED NEED (RESULT WIRING): the function generator's rule "a
list's items are not written in place" gains the exception `"inplace": true` on a list whose items are never cast.

CARE: per call, as the door: no cast of a float32 array (borrowed); each output allocated once and moved into the
RESULT; one table call; the list tables read once (the item count words). The door copied a strided input once; C
arrays are C order already. Every loop here is over the call's arrays, items or axes, never over elements. State:
none.
"""
from std.math import isfinite
from std.memory import bitcast
from core.device_write import on_device, DEVICE_ARRAY_BIT
from core.host_ran import HOST_RAN_REPORTS
from core.lent_call import LentCall
from core.result_array import result_ran_on_cpu
from core.member_dtypes import member_dtype_name
from core.nan_canon import nan_canon_words
from core.native_descriptor_abi import NativeDescriptorError
from core.seed_u64 import seed_u64_parse, SEED_TEXT_OK, SEED_TEXT_NOT_A_NUMBER
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import (
    FnArray, FnResult, fn_array, fn_table_call, fn_shape_text, fn_text, fn_own_addresses, fn_numbers,
    FnIntPtr, FnF64Ptr, FN_F32, FN_F64, FN_U8, field_text, field_i64, fields_mint, FnF32, fn_as_f32,
)
from core.fn_words import fn_given, fn_word_int
from core.result_store import ResultArray
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_COLUMN_HOST
from training.optimizer_config import optimizer_keyword_refusal
from core.member_schema_text import schema_float_repr
from training.samba_entry_table import (
    SAMBA_PRIM_EMBEDDING_FORWARD, SAMBA_PRIM_EMBEDDING_BACKWARD, SAMBA_PRIM_RMS_NORM_FORWARD,
    SAMBA_PRIM_RMS_NORM_BACKWARD, SAMBA_PRIM_LINEAR_FORWARD, SAMBA_PRIM_LINEAR_BACKWARD,
)
from training.optimizer_native_api import (
    OPT_NATIVE_CLIP, OPT_NATIVE_ACCUMULATE, OPT_NATIVE_RESIDUAL_DROPOUT, OPT_NATIVE_RESIDUAL_DROPOUT_BACKWARD,
    OPT_NATIVE_LM_HEAD_LOSS, OPT_NATIVE_LM_HEAD_TRAIN, OPT_NATIVE_MLP_SESSIONS, OptimizerClipCall,
    OptimizerAccumulateCall,
)
from training.training_linear_run import linear_dimensions
from training.checks.optimizer_contract import microbatch_split_is_identical
from sequence.neural_model_ops import SEQ_LAYER_NORM, SEQ_CROSS_ENTROPY, SEQ_CLIP_NORM  # the leaf (split-stack-nn)
from core.import_formats_table import IMPORT_ONNX_ROWS, import_onnx_op, import_onnx_subset, import_onnx_listed
from training.nn_init_run import nn_init_call  # lane w682: mojolearn.nn.init, operations 19 .. 33

# the table's words: moved unchanged to the leaf training/fn_entry_nn2b_words.mojo (sub-lane split-stack-nn: the route
# row names them without compiling this entry)
from training.fn_entry_nn2b_words import (
    NN2B_FN_ABI, NN2B_FN_OPERATION_COUNT, NN2B_FN_OPERATIONS, NN2B_FN_ADDRESSES, NN2B_FN_INTS, NN2B_FN_FLOATS,
)

comptime _OP_LINEAR = 0
comptime _OP_LINEAR_BACKWARD = 1
comptime _OP_RMS = 2
comptime _OP_RMS_BACKWARD = 3
comptime _OP_EMBED = 4
comptime _OP_EMBED_BACKWARD = 5
comptime _OP_CE = 6
comptime _OP_ALIGNED = 7
comptime _OP_ACCUMULATE = 8
comptime _OP_CLIP = 9
comptime _OP_LM_HEAD = 10
comptime _OP_MLP_SESSIONS = 11
comptime _OP_RESIDUAL = 12
comptime _OP_RESIDUAL_BACKWARD = 13
# (14 numeric_mode_used and 15 vendor_used were deleted by lane w520-d1, plan NO_DUPLICATES T7: numeric_mode()
# and vendor() of the library answer them)
# TOMBSTONE: W520_D1_WAVE1_SECOND_PATHS (removed API) deleted 2026-12-20 by lane w520-d1; code recoverable at
# 064887f131: training.numeric_mode_used and training.vendor_used, ops 14 and 15.
# Restore: ~/mojolearn-evidence/experiments-removed/W520_D1_WAVE1_SECOND_PATHS.patch (docs/TOMBSTONES.md).
comptime _OP_LAYER_NORM = 16
comptime _OP_LAYER_NORM_BACKWARD = 17
comptime _OP_SUPPORTED_OPS = 18
# lane w682 (task I): mojolearn.nn.init, operations 19 .. 33 in training/nn_init_run.mojo's order (NN_INIT_*: the
# operation minus _OP_INIT_FIRST); calculate_gain the last
comptime _OP_INIT_FIRST = 19
comptime _OP_INIT_CALCULATE_GAIN = 33

comptime _A0 = 0
comptime _A1 = 1
comptime _A2 = 2
comptime _A3 = 3
comptime _A_PRIM = 4
comptime _A_OPT = 5
comptime _A_SEQ = 6
comptime _A_ALLOC = 7
comptime _A_LIST = 8
comptime _A_NORM_SHAPE = 9
comptime _Q_GRADS_UNCHANGED = 0  # clip_grad_norm_ writes 1 here when it scaled nothing (schema "unchanged_pack")
comptime _Q_IGNORE = 36
comptime _Q_REDUCTION = 37
comptime _Q_NUM_ITEMS = 38
comptime _Q_NUM_ITEMS_GIVEN = 39
comptime _Q_RETURN_GRAD = 40
comptime _Q_VOCAB = 41
comptime _Q_TOKENS = 42
comptime _Q_TOKENS_GIVEN = 43
comptime _Q_STEPS = 44
comptime _Q_SEED = 45
comptime _Q_STREAM = 46
comptime _Q_OFFSET = 47
comptime _Q_NORM_FORM = 48
comptime _Q_NORM_COUNT = 49
comptime _Q_NORM_INT = 50
comptime _Q_NONFINITE = 51
comptime _Q_DTYPE = 52  # .. 55: the dtype words of the arrays at addresses 0 .. 3
comptime _F_EPS = 0
comptime _F_SMOOTHING = 1
comptime _F_MAX_NORM = 2
comptime _F_NORM_TYPE = 3
comptime _F_P = 4

#: The words of one ARRAY LIST item (core/function_call.mojo's table: address, cols, dtype, [name address, name
#: bytes], shape block), as neuralops/fn_entry.mojo reads them.
comptime _LIST_WORDS_UNNAMED = 4
comptime _LIST_WORDS_NAMED = 6
comptime _RANK_MAX = 8
comptime _INT32_MAX = 2147483647
comptime _INT64_MAX = 9223372036854775807
comptime _UINT32_RANGE = 4294967296

comptime _MIXED_PRECISION = "float16 and bfloat16 arrays are not supported here. Convert the array to float32."
# TOMBSTONE: _NONFINITE_REFUSAL (clip_grad_norm_'s refusal of error_if_nonfinite=False) deleted 2026-12-21 by lane
# w642: the value is served (torch's default); the words are in git at this lane's base.


struct _Item(Copyable, Movable):
    """One ARRAY LIST item as the call lends it."""
    var address: Int
    var dtype: Int
    var name: String
    var dims: List[Int]

    def __init__(out self, address: Int, dtype: Int, var name: String, var dims: List[Int]):
        self.address = address
        self.dtype = dtype
        self.name = name^
        self.dims = dims^

    def count(self) -> Int:
        var n = 1
        for k in range(len(self.dims)):  # small-loop(the item's axes: at most 8)
            n *= self.dims[k]
        return n


def _lend_arrays(mut own: List[Int], q: FnIntPtr, mut lent: LentCall) raises:
    """The address word of each array lent on the device replaced by its hand-off word, in the entry's own copy of the
    address words: the operations read their arrays by address as before."""
    for s in range(4):  # small-loop(the request's four array slots: one bit test each)
        if on_device(q[unsafe_offset=_Q_DTYPE + s]):
            var count = 1
            for k in range(q[unsafe_offset=9 * s]):  # small-loop(the array's axes: at most 8)
                count *= q[unsafe_offset=9 * s + 1 + k]
            own[s] = lent.word(own[s], count)


def _lend_items(mut items: List[_Item], mut lent: LentCall) raises:
    """`_lend_arrays` for the items of an array list, whose table carries their dtype words."""
    for i in range(len(items)):  # driver-loop: over the list's items (one bit test each)
        if on_device(items[i].dtype):
            items[i].dtype &= ~DEVICE_ARRAY_BIT
            items[i].address = lent.word(items[i].address, items[i].count())


def _list(a: FnIntPtr, named: Bool) raises -> List[_Item]:
    """The ARRAY LIST whose table the call lends at address 8, in the caller's order (neuralops/fn_entry.mojo `_list`'s
    reading of the one table form). Not given: no items."""
    var items = List[_Item]()
    var at = a[unsafe_offset=_A_LIST]
    if at == 0:
        return items^
    var t = FnIntPtr(unsafe_from_address=at)
    var count = t[unsafe_offset=0]
    var words = _LIST_WORDS_NAMED if named else _LIST_WORDS_UNNAMED
    for i in range(count):  # driver-loop: over the list's items (once per call)
        var w = 1 + i * words
        var name = String("")
        var shape_at = t[unsafe_offset=w + 3]
        if named:
            name = fn_text(t[unsafe_offset=w + 3], t[unsafe_offset=w + 4])
            shape_at = t[unsafe_offset=w + 5]
        var dims = List[Int]()
        if shape_at != 0:
            var sb = FnIntPtr(unsafe_from_address=shape_at)
            var rank = sb[unsafe_offset=0]
            if rank < 0 or rank > _RANK_MAX:
                raise Error("RuntimeError: mojolearn core: a function entry's list item has rank " + String(rank))
            for k in range(rank):  # small-loop(the item's axes: at most 8)
                dims.append(sb[unsafe_offset=1 + k])
        items.append(_Item(t[unsafe_offset=w], t[unsafe_offset=w + 2], name^, dims^))
    return items^


def _same_dims(x: List[Int], y: List[Int]) -> Bool:
    if len(x) != len(y):
        return False
    for k in range(len(x)):  # small-loop(the arrays' axes: at most 8)
        if x[k] != y[k]:
            return False
    return True


def _count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(the array's axes: at most 8)
        n *= dims[k]
    return n


def _arr(a: FnIntPtr, q: FnIntPtr, slot: Int) raises -> FnArray:
    """The array at address `slot` (rank_pack at int 9 slot, extents after it); its dtype is the schema's (float32 or
    the int32 the call cast to)."""
    return fn_array(a, q, slot, 9 * slot, -1)


def _promote(mut x: FnArray):
    """A rank-0 array is one element of shape (1,): the doors' `_materialize` promotion of a scalar buffer."""
    if x.address != 0 and len(x.dims) == 0:
        x.dims.append(1)


def _host_f32(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String, where: String) raises -> FnArray:
    """`linear_host_view` / `rms_host_view`: a nonempty float32 array (the schema refuses another dtype in the door's
    words); a rank-0 array promoted to (1,)."""
    var x = _arr(a, q, slot)
    _promote(x)
    if x.count() == 0:
        raise Error("ValueError: mojolearn." + where + ": " + name + " must be nonempty")
    return x^


def _empty_refusal(name: String, dims: List[Int]) raises:
    """`_training_impl._c32`'s refusal of an empty array (bindings/training_extra_native_door.mojo `_c32`)."""
    var what = String("feature(s)") if len(dims) == 2 and dims[0] != 0 else String("sample(s)")
    var text = fn_shape_text(dims)
    raise Error("ValueError: mojolearn: " + name + " is empty, shape " + text + ": Found array with 0 " + what
                + " (shape=" + text + ") while a minimum of 1 is required.")


def _c32(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String) raises -> FnArray:
    """`_c32`: a float32 array (dtype refused by the schema), a rank-0 array promoted, an empty one refused."""
    var x = _arr(a, q, slot)
    _promote(x)
    if x.count() == 0:
        _empty_refusal(name, x.dims)
    return x^


def _item_c32(it: _Item, name: String, site: String) raises:
    """`_c32` of a list item (the item is never cast: a float32 C-order item is read where it is)."""
    if it.dtype != FN_F32:
        raise Error("TypeError: mojolearn." + site + ": " + name + " must be float32")
    if it.count() == 0:
        _empty_refusal(name, it.dims)


def _check_tensor(it: _Item, i: Int, name: String, where: String, inplace: Bool) raises:
    """training/optimizer_input_plan.mojo `_check_view`'s refusals of one list item, in its words (a C item is
    C-order; its writability is the caller's)."""
    if it.dtype != FN_F32:
        raise Error(
            "TypeError: mojolearn." + where + ": " + name + "[" + String(i) + "] has dtype " + member_dtype_name(it.dtype)
            + "; pass float32 arrays, or float64 ones, which are converted to float32"
        )
    if it.count() < 1:
        raise Error(
            "ValueError: mojolearn." + where + ": " + name + "[" + String(i) + "] is empty, shape "
            + fn_shape_text(it.dims) + "; an empty tensor is REFUSED and not skipped -- the clip would "
            + "fold a zero-length GEMM. Leave empty tensors out of the list"
        )
    _ = inplace


# ---------------------------------------------------------------- the layers of the primitive table


def _linear(a: FnIntPtr, q: FnIntPtr, mut r: FnResult, mut lent: LentCall, back: Bool) raises:
    """bindings/training_linear_native_unpack.mojo `training_linear_operation`'s host route: forward y (0);
    backward da (0), dweight (1)."""
    var where = String("linear_backward") if back else String("linear_forward")
    var aa = _host_f32(a, q, _A1 if back else _A0, "a", where)
    var w = _host_f32(a, q, _A2 if back else _A1, "weight", where)
    var g = FnArray(0, FN_F32, List[Int]())
    if back:
        g = _host_f32(a, q, _A0, "dc", where)
    var kernel_weight_shape = w.dims.copy()
    if back:
        # The old host backward read N from weight.shape[0] and consumed its first N*K values (the door's comment).
        kernel_weight_shape = [w.dims[0], aa.dims[len(aa.dims) - 1]]
        if w.count() < _count(kernel_weight_shape):
            raise Error("ValueError: linear backward weight buffer is shorter than N*K")
    var dims = linear_dimensions(aa.dims, kernel_weight_shape, g.dims, back)
    if not back:
        var shape = aa.dims.copy()
        shape[len(shape) - 1] = dims[1]
        var y = lent.out(r, 0, shape)
        _ = fn_table_call(a[unsafe_offset=_A_PRIM], SAMBA_PRIM_LINEAR_FORWARD, [y, aa.address, w.address], dims, List[Float64]())
        return
    var da = lent.out(r, 0, aa.dims)
    var dw = lent.out(r, 1, kernel_weight_shape)
    _ = fn_table_call(a[unsafe_offset=_A_PRIM], SAMBA_PRIM_LINEAR_BACKWARD, [da, dw, g.address, aa.address, w.address], dims,
                      List[Float64]())


def _rms(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut r: FnResult, mut lent: LentCall, back: Bool) raises:
    """bindings/training_rms_native_unpack.mojo `training_rms_operation`'s host route: forward y (0); backward dx (0),
    dweight (1)."""
    var where = String("rms_norm_backward") if back else String("rms_norm_forward")
    var x = _host_f32(a, q, _A1 if back else _A0, "x", where)
    var g = FnArray(0, FN_F32, List[Int]())
    if back:
        g = _host_f32(a, q, _A0, "dy", where)
    var w = _host_f32(a, q, _A2 if back else _A1, "weight", where)
    if back:
        var same = len(x.dims) == len(g.dims)
        if same:
            for i in range(len(x.dims)):  # small-loop(the array's axes: at most 8)
                same = same and x.dims[i] == g.dims[i]
        if not same:
            raise Error("ValueError: mojolearn.rms_norm_backward: dy and input shapes differ")
    var width = x.dims[len(x.dims) - 1]
    var rows = x.count() // width
    if not back and (len(w.dims) != 1 or w.dims[0] != width):
        raise Error("ValueError: mojolearn.rms_norm_forward: weight must be (D,)")
    if back and w.count() < width:
        raise Error("ValueError: RMS backward weight buffer is shorter than D")
    var dims: List[Int] = [rows, width]
    var eps: List[Float64] = [f[unsafe_offset=_F_EPS]]
    if not back:
        var y = lent.out(r, 0, x.dims)
        _ = fn_table_call(a[unsafe_offset=_A_PRIM], SAMBA_PRIM_RMS_NORM_FORWARD, [y, x.address, w.address], dims, eps)
        return
    var dx = lent.out(r, 0, x.dims)
    var dw = lent.out(r, 1, [width])
    _ = fn_table_call(a[unsafe_offset=_A_PRIM], SAMBA_PRIM_RMS_NORM_BACKWARD, [dx, dw, g.address, x.address, w.address], dims, eps)


def _embedding(a: FnIntPtr, q: FnIntPtr, mut r: FnResult, mut lent: LentCall, back: Bool) raises:
    """bindings/training_embedding_native_door.mojo `training_embedding_operation`'s host route: forward y (0),
    backward dweight (0). The ids are int32 (the call casts int64 once, as the door's index cast)."""
    var where = String("embedding_backward") if back else String("embedding_forward")
    var input = _host_f32(a, q, _A0, String("dy") if back else String("weight"), where)
    if len(input.dims) != 2:
        raise Error("ValueError: mojolearn." + where + ": "
                    + (String("dy must be (N, D)") if back else String("weight must be (V, D)")))
    var ids = _arr(a, q, _A1)
    var count = 1 if len(ids.dims) == 0 else ids.count()
    if count == 0:
        raise Error("ValueError: embedding indices must be nonempty")
    if back and count != input.dims[0]:
        raise Error("ValueError: mojolearn.embedding_backward: ids and dy row counts differ")
    var vocab = input.dims[0]
    if back:
        vocab = q[unsafe_offset=_Q_VOCAB]
        if vocab < 0:
            raise Error("ValueError: negative embedding vocabulary size")
    var width = input.dims[1]
    var dst = lent.out(r, 0, [vocab if back else count, width])
    var ints: List[Int] = [count, vocab, width]
    _ = fn_table_call(a[unsafe_offset=_A_PRIM], SAMBA_PRIM_EMBEDDING_BACKWARD if back else SAMBA_PRIM_EMBEDDING_FORWARD,
                      [dst, input.address, ids.address], ints, List[Float64]())


def _cross_entropy(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut r: FnResult, mut lent: LentCall) raises:
    """bindings/training_cross_entropy_native_door.mojo `training_cross_entropy`'s host route: loss (0: Python's
    float under 'mean' / 'sum', the (N,) float32 rows under 'none'), dlogits (1, with return_grad)."""
    var reduction = q[unsafe_offset=_Q_REDUCTION]
    var want_grad = q[unsafe_offset=_Q_RETURN_GRAD] != 0
    var logits = _arr(a, q, _A0)
    if len(logits.dims) != 2:
        raise Error("ValueError: cross_entropy logits must be 2-D (N,V)")
    if logits.count() == 0:
        raise Error("ValueError: cross_entropy logits must be nonempty")
    var rows = logits.dims[0]
    var vocab = logits.dims[1]
    var targets = _arr(a, q, _A1)
    # a floating target is torch's class probabilities, of the logits' shape; an integer one the class indices. Read
    # once per call (one compare of the dtype word for class indices)
    var target_dtype = q[unsafe_offset=_Q_DTYPE + 1] & ~DEVICE_ARRAY_BIT
    var soft = target_dtype == FN_F32 or target_dtype == FN_F64
    var words = FnF32(targets.address, List[Float32]())
    if soft:
        if not _same_dims(targets.dims, logits.dims):
            raise Error("ValueError: cross_entropy: floating targets are class probabilities and have the logits' shape "
                        + fn_shape_text(logits.dims) + ", got " + fn_shape_text(targets.dims)
                        + "; class indices are integers")
        if q[unsafe_offset=_Q_IGNORE] >= 0:
            raise Error("ValueError: cross_entropy: ignore_index is not supported for floating point target")
        words = fn_as_f32(FnArray(targets.address, target_dtype, targets.dims.copy()))
    elif len(targets.dims) != 1:
        raise Error("ValueError: cross_entropy targets must be 1-D class indices")
    if targets.dims[0] != rows:
        raise Error("ValueError: cross_entropy logits and targets row counts differ")
    # fast-kernels2 (2026-12-07): weight= (C,) per-class weights. A fast GPU library computes torch's weighted loss
    # (training/ce_weighted_fast.mojo); an identical library and the CPU column refuse it in the words the Python
    # door refused it with (training/optimizer_config.mojo). One address test per call; the unweighted path below
    # is unchanged.
    var weight = _arr(a, q, _A2)
    # The fast body is in a fast-only module, imported directly under this branch (an import cannot sit inside the
    # `if`); the address test is the same one test per call in either branch.
    comptime if MEMBER_ROUTE_MODE == 0 and not MEMBER_ROUTE_COLUMN_HOST:
        from training.ce_weighted_fast import ce_weighted_fast
        if weight.address != 0 and not soft:
            if len(weight.dims) != 1 or weight.dims[0] != vocab:
                raise Error("ValueError: cross_entropy weight must be a 1-D float32 array of " + String(vocab)
                            + " class weights, got shape " + fn_shape_text(weight.dims))
            var w_rows_address = 0
            if reduction == 0:
                r.dtypes[0] = FN_F32
                w_rows_address = lent.out(r, 0, [rows])
            var w_gradient = 0
            if want_grad:
                w_gradient = lent.out(r, 1, [rows, vocab])
            var w_divisor = q[unsafe_offset=_Q_NUM_ITEMS] if fn_given(q, _Q_NUM_ITEMS_GIVEN) else 0
            var w_loss = ce_weighted_fast(
                logits.address, targets.address, weight.address, rows, vocab, q[unsafe_offset=_Q_IGNORE], reduction, w_divisor,
                f[unsafe_offset=_F_SMOOTHING], want_grad, w_rows_address, w_gradient,
            )
            if reduction != 0:
                var w_at = r.alloc(0, List[Int]())
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=w_at)[] = Float64(w_loss)
            return
    # lane w601a (PyTorch alignment N2, ONE BODY): every other call runs Session.cross_entropy's body on this
    # library's executor (autograd/ce_classes_call.mojo: Tape.cross_entropy_classes, the fused class-code loss, or
    # the general class loss for label smoothing), torch's per-class weight= included on every column. Was the
    # primitive table's host oracle (SAMBA_PRIM_CE_LOSS) and a refusal of weight= in identical libraries. Bits
    # change for mojolearn.cross_entropy on every column together. Every row ignored under 'mean' is NaN, as
    # torch (the oracle refused it).
    if weight.address != 0 and (len(weight.dims) != 1 or weight.dims[0] != vocab):
        raise Error("ValueError: cross_entropy weight must be a 1-D float32 array of " + String(vocab)
                    + " class weights, got shape " + fn_shape_text(weight.dims))
    var num_items = q[unsafe_offset=_Q_NUM_ITEMS] if fn_given(q, _Q_NUM_ITEMS_GIVEN) else 0
    if num_items < 0:
        raise Error("ValueError: cross_entropy num_items must be positive, got " + String(num_items))
    if num_items > 16777216:
        raise Error("ValueError: cross_entropy num_items " + String(num_items)
                    + " exceeds 2**24, above which float32 does not hold it exactly")
    var loss = List[Float32](length=1, fill=Float32(0))
    var rows_address = 0
    if reduction == 0:
        r.dtypes[0] = FN_F32
        rows_address = lent.out(r, 0, [rows])
    var gradient = 0
    if want_grad:
        gradient = lent.out(r, 1, [rows, vocab])
    # this entry's words: reduction 0 none, 1 sum, 2 mean; the body's: losses.REDUCTION_NONE 3, _SUM 1, _MEAN 0
    var body_reduction = 3 if reduction == 0 else (1 if reduction == 1 else 0)
    # the body is the Session's, compiled in the unit of the sequence table this entry is lent (address 6, as
    # layer_norm's): one call of that table per cross_entropy call, the arrays by address (no copy), so this unit
    # compiles no tape (autograd/ce_classes_call.mojo ce_classes_descriptor)
    var ce_ints: List[Int] = [rows, vocab, q[unsafe_offset=_Q_IGNORE], body_reduction, num_items, 1 if want_grad else 0,
                              1 if soft else 0]
    var ce_floats: List[Float64] = [f[unsafe_offset=_F_SMOOTHING]]
    _ = fn_table_call(a[unsafe_offset=_A_SEQ], SEQ_CROSS_ENTROPY,
                      [logits.address, words.address, weight.address, Int(loss.unsafe_ptr()), rows_address,
                       gradient], ce_ints, ce_floats)
    _ = len(words.held)  # read through its address above
    if reduction != 0:
        var at = r.alloc(0, List[Int]())
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[] = Float64(loss[0])
    _ = len(loss)  # read through its address above


# ---------------------------------------------------------------- the optimizer table's training operations


def _aligned(q: FnIntPtr, mut r: FnResult) raises:
    """The router's `microbatch_split_is_identical(tokens, accumulation_steps)` (Python's bool, a uint8 field)."""
    var answer = microbatch_split_is_identical(q[unsafe_offset=_Q_TOKENS], q[unsafe_offset=_Q_STEPS])
    var at = r.alloc(0, List[Int]())
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)[] = UInt8(1) if answer else UInt8(0)
    comptime if HOST_RAN_REPORTS:
        result_ran_on_cpu(r.fields, "the answer is one word of two integers")


def _parse_index(text: String, start: Int, end: Int) raises -> Int:
    """A decimal index of a list item's name (characters start .. end - 1); -1 when it is not one."""
    var bytes = text.as_bytes()
    if end <= start:
        return -1
    var value = 0
    for k in range(start, end):  # small-loop(the digits of one item name)
        var c = Int(bytes[k])
        if c < 48 or c > 57:
            return -1
        value = value * 10 + (c - 48)
        if value > _INT32_MAX:
            return -1
    return value


def _accumulate(a: FnIntPtr, q: FnIntPtr, mut r: FnResult, mut lent: LentCall) raises:
    """bindings/optimizer_public_door.mojo `door_accumulate`: the microbatches checked (the door's words), combined by
    the clause 9.2 tree into one field per parameter tensor ("combined" when each microbatch is one array, else
    "combined_<j>": Python's list in parameter order).

    THE C FORM of Python's list of microbatch entries (an array, or a list of arrays): a NAMED list whose item "a"
    is microbatch a's array, or whose items "a.j" are its j-th array."""
    var items = _list(a, True)
    _lend_items(items, lent)
    if len(items) == 0:
        raise Error("ValueError: mojolearn.accumulate_grads: no microbatches")
    var single = True
    var microbatches = 0
    var tensors = 0
    var where_a = List[Int](capacity=len(items))
    var where_j = List[Int](capacity=len(items))
    for i in range(len(items)):  # driver-loop: over the list's items (names read once per call)
        ref name = items[i].name  # audit-nn: read in place (was a copy per item per call)
        var bytes = name.as_bytes()
        var dot = -1
        for k in range(len(bytes)):  # small-loop(the characters of one item name)
            if Int(bytes[k]) == 46:
                dot = k
                break
        var mb = _parse_index(name, 0, len(bytes) if dot < 0 else dot)
        var j = 0 if dot < 0 else _parse_index(name, dot + 1, len(bytes))
        if mb < 0 or j < 0:
            raise Error("ValueError: mojolearn.accumulate_grads: microbatch_grads item '" + name + "' is not named "
                        + "'<microbatch>' or '<microbatch>.<tensor>'")
        if dot >= 0:
            single = False
        microbatches = max(microbatches, mb + 1)
        tensors = max(tensors, j + 1)
        where_a.append(mb)
        where_j.append(j)
    # the grid: grid[mb * tensors + j] = the item's index, -1 when no item gives it
    var grid = List[Int](length=microbatches * tensors, fill=-1)
    for i in range(len(items)):  # driver-loop: over the list's items
        var cell = where_a[i] * tensors + where_j[i]
        if grid[cell] >= 0 or (single and where_j[i] != 0):
            raise Error("ValueError: mojolearn.accumulate_grads: microbatch_grads item '" + items[i].name
                        + "' is given twice")
        grid[cell] = i
    var counts = List[Int](length=microbatches, fill=0)
    for mb in range(microbatches):  # driver-loop: over microbatch arguments
        var n = 0
        for j in range(tensors):  # driver-loop: over parameter buffers
            if grid[mb * tensors + j] >= 0:
                n = j + 1
        counts[mb] = n
    if not single:
        for mb in range(microbatches):  # driver-loop: over microbatch arguments
            for j in range(counts[mb]):  # driver-loop: over parameter buffers
                if grid[mb * tensors + j] < 0:
                    raise Error("ValueError: mojolearn.accumulate_grads: microbatch " + String(mb) + " tensor "
                                + String(j) + " is missing (items are named '<microbatch>.<tensor>')")
    for mb in range(microbatches):  # driver-loop: over microbatch arguments
        for j in range(counts[mb]):  # driver-loop: over parameter buffers
            # audit-nn: the microbatch label is built only for a refusal (was one string build per tensor per call)
            ref it = items[grid[mb * tensors + j]]
            if it.dtype != FN_F32 or it.count() < 1:
                _check_tensor(it, j, "microbatch_grads[" + String(mb) + "]", "accumulate_grads", False)
    # training/optimizer_input_plan.mojo `optimizer_accumulation_shapes`, in its words
    var j0 = counts[0]
    for mb in range(microbatches):  # driver-loop: microbatch tensor layouts
        if counts[mb] != j0:
            raise Error("ValueError: mojolearn.accumulate_grads: microbatch " + String(mb) + " has "
                        + String(counts[mb]) + " tensors, microbatch 0 has " + String(j0))
        for j in range(j0):  # driver-loop: parameter buffer shapes
            var here = grid[mb * tensors + j]
            var first = grid[j]
            if not _same_dims(items[here].dims, items[first].dims):
                raise Error("ValueError: mojolearn.accumulate_grads: microbatch " + String(mb) + " tensor "
                            + String(j) + " has shape " + fn_shape_text(items[here].dims) + ", microbatch 0 has "
                            + fn_shape_text(items[first].dims))
    var tokens = -1
    if fn_given(q, _Q_TOKENS_GIVEN):
        tokens = q[unsafe_offset=_Q_TOKENS]
        if tokens < 1:
            raise Error("ValueError: mojolearn.accumulate_grads: tokens must be >= 1")
    var in_addrs = List[Int](capacity=microbatches * j0)
    for mb in range(microbatches):  # driver-loop: admitted native microbatch plans
        for j in range(j0):  # driver-loop: parameter buffers
            in_addrs.append(items[grid[mb * tensors + j]].address)
    var nbytes = List[Int](capacity=j0)
    var out_addrs = List[Int](capacity=j0)
    for j in range(j0):  # driver-loop: over parameter buffers: one result field each
        var which = 0
        if not single:
            which = r.named("combined_" + String(j), FN_F32) if j > 0 else 0
            if j == 0:
                r.names[0] = String("combined_0")
        out_addrs.append(lent.out(r, which, items[grid[j]].dims))
        nbytes.append(items[grid[j]].count() * 4)
    var call = OptimizerAccumulateCall(in_addrs^, nbytes^, out_addrs^, microbatches, tokens)
    _ = fn_table_call(a[unsafe_offset=_A_OPT], OPT_NATIVE_ACCUMULATE, [Int(MutPointer(to=call))], List[Int](), List[Float64]())
    _ = call.count  # read through its address above


def _clip(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut r: FnResult, mut lent: LentCall) raises:
    """bindings/optimizer_public_door.mojo `door_clip`: the option refusals, the tensors checked, max_norm, the clip
    (the caller's float32 gradients scaled IN PLACE); total_norm (0), Python's float. norm_type 2 runs the optimizer
    table's clip, every other one the sequence table's (lane w1047; autograd/clip_norm_call.mojo)."""
    var norm_type = f[unsafe_offset=_F_NORM_TYPE]
    if norm_type != norm_type:
        raise Error("ValueError: mojolearn.clip_grad_norm_: norm_type must be a number, got nan")
    # lane w642 (PyTorch alignment N4): error_if_nonfinite=False (torch's default) is served: the coefficient of a
    # non-finite norm scales the gradients (0 for an infinite norm, NaN for NaN) and the norm is returned; True
    # refuses it. One word read per call, handed to the clip
    var refuse_nonfinite = q[unsafe_offset=_Q_NONFINITE] != 0
    var items = _list(a, False)
    # lane w701b: gradients in device memory (a CUDA / ROCm tensor each: the item's dtype word carries the device bit,
    # core/device_write.mojo) are clipped where they lie; one call's gradients are all on the device or all on the host
    var devices = 0
    for i in range(len(items)):  # driver-loop: over parameter buffers
        if on_device(items[i].dtype):
            devices += 1
            items[i].dtype &= ~DEVICE_ARRAY_BIT
        _check_tensor(items[i], i, "grads", "clip_grad_norm_", True)
    if devices != 0 and devices != len(items):
        raise Error("TypeError: mojolearn.clip_grad_norm_: " + String(devices) + " of the " + String(len(items))
                    + " gradients are device tensors and the others host arrays; one norm is taken over all of them: "
                    + "give them all on the device or all on the host")
    var mn = f[unsafe_offset=_F_MAX_NORM]
    if not (mn > 0.0):
        raise Error(
            "ValueError: mojolearn.clip_grad_norm_: max_norm must be > 0, got " + schema_float_repr(mn)
            + "; reaching this function IS the clip running, and 'no clipping' is spelled by not calling "
            + "it"
        )
    var addrs = List[Int](capacity=len(items))
    var nbytes = List[Int](capacity=len(items))
    for i in range(len(items)):  # driver-loop: over parameter buffers
        addrs.append(items[i].address)
        nbytes.append(items[i].count() * 4)
    var call = OptimizerClipCall(addrs^, nbytes^, Float32(mn), refuse_nonfinite, devices != 0)
    if norm_type != 2.0:
        var words = List[Int](capacity=len(items) + 1)
        var counts = List[Int](capacity=len(items))
        for i in range(len(items)):  # driver-loop: over parameter buffers (one lent by its hand-off word)
            var n = items[i].count()
            words.append(lent.word(items[i].address, n) if devices != 0 and n > 0 else items[i].address)
            counts.append(n)
        var answer = List[Float32](length=2, fill=Float32(0))
        words.append(Int(answer.unsafe_ptr()))
        var options: List[Float64] = [norm_type, mn, 1.0 if refuse_nonfinite else 0.0]
        _ = fn_table_call(a[unsafe_offset=_A_SEQ], SEQ_CLIP_NORM, words, counts, options)
        call.norm = answer[0]
        call.coefficient = answer[1]
    else:
        _ = fn_table_call(a[unsafe_offset=_A_OPT], OPT_NATIVE_CLIP, [Int(MutPointer(to=call))], List[Int](), List[Float64]())
    # lane w701b: THE PUBLISHING PASS of the scaled host gradients (core/nan_canon.mojo's one NaN word on every vendor):
    # only a non-finite norm (error_if_nonfinite=False) can leave a NaN in one, so a finite clip reads nothing; device
    # gradients were published on the device (training/estimator.mojo `identical_clip_grad_norm_device`)
    if devices == 0 and not isfinite(call.norm):
        for i in range(len(items)):  # driver-loop: over parameter buffers (each pass split over the host's cores)
            _ = nan_canon_words(items[i].address, FN_F32, items[i].count())
    # lane w3-audit: the coefficient is exactly 1 when the total norm is under max_norm (clip_coefficient's one
    # compare-select): the gradients were left as they were, so the core writes no cast copy back into float64 grads
    # (schema "unchanged_pack" int 0; torch leaves them bit-for-bit). One compare, no pass over the data
    if call.coefficient == Float32(1.0):
        q[unsafe_offset=_Q_GRADS_UNCHANGED] = 1
    var at = r.alloc(0, List[Int]())
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[] = Float64(call.norm)


def _lm_head(a: FnIntPtr, q: FnIntPtr, mut r: FnResult, mut lent: LentCall) raises:
    """bindings/training_extra_native_door.mojo `training_chunked_lm_head`'s host route: loss (0, Python's float),
    d_hidden (1), d_weight (2) with return_grad."""
    var site = String("training.chunked_lm_head_loss")
    var h = _c32(a, q, _A0, "hidden")
    var w = _c32(a, q, _A1, "weight")
    if len(h.dims) != 2 or len(w.dims) != 2:
        raise Error("ValueError: mojolearn." + site + ": hidden must be (rows, width) and weight (vocab, width)")
    var rows = h.dims[0]
    var width = h.dims[1]
    var vocab = w.dims[0]
    if width != w.dims[1]:
        raise Error("ValueError: mojolearn." + site + ": hidden has width " + String(width) + ", weight has width "
                    + String(w.dims[1]))
    if vocab < 2:
        raise Error("ValueError: mojolearn." + site + ": vocab must be at least 2, got " + String(vocab))
    var targets = _arr(a, q, _A2)
    var count = 1 if len(targets.dims) == 0 else targets.count()
    if count == 0:
        raise Error("ValueError: embedding indices must be nonempty")
    if count != rows:
        raise Error("ValueError: mojolearn." + site + ": " + String(count) + " targets for " + String(rows) + " rows")
    var loss = List[Float32](length=1, fill=Float32(0))
    var row_max = List[Float32](length=max(rows, 1), fill=Float32(0))
    var row_denom = List[Float32](length=max(rows, 1), fill=Float32(0))
    var dims: List[Int] = [rows, vocab, width]
    var la = Int(loss.unsafe_ptr())
    if q[unsafe_offset=_Q_RETURN_GRAD] == 0:
        _ = fn_table_call(a[unsafe_offset=_A_OPT], OPT_NATIVE_LM_HEAD_LOSS,
                          [la, Int(row_max.unsafe_ptr()), Int(row_denom.unsafe_ptr()), h.address, w.address,
                           targets.address], dims, List[Float64]())
    else:
        var dh = lent.out(r, 1, [rows, width])
        var dw = lent.out(r, 2, [vocab, width])
        _ = fn_table_call(a[unsafe_offset=_A_OPT], OPT_NATIVE_LM_HEAD_TRAIN,
                          [la, Int(row_max.unsafe_ptr()), Int(row_denom.unsafe_ptr()), dh, dw, h.address, w.address,
                           targets.address], dims, List[Float64]())
    var at = r.alloc(0, List[Int]())
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[] = Float64(loss[0])
    _ = len(row_max)  # read through its address above
    _ = len(row_denom)  # read through its address above


def _mlp_sessions(a: FnIntPtr, q: FnIntPtr, mut r: FnResult, mut lent: LentCall) raises:
    """bindings/training_extra_native_door.mojo `training_mlp_sessions`: one forward per session through the table's
    MLP sessions operation; logits (0), (sum of rows_i, out_width)."""
    var site = String("mlp_inference_sessions")
    var w1 = _c32(a, q, _A0, "weight1")
    var b1 = _c32(a, q, _A1, "bias1")
    var w2 = _c32(a, q, _A2, "weight2")
    var b2 = _c32(a, q, _A3, "bias2")
    if len(w1.dims) != 2 or len(w2.dims) != 2:
        raise Error("ValueError: MLP session weights must be matrices")
    var hidden = w1.dims[0]
    var width = w1.dims[1]
    var out_width = w2.dims[0]
    if (w2.dims[1] != hidden or len(b1.dims) != 1 or b1.dims[0] != hidden
            or len(b2.dims) != 1 or b2.dims[0] != out_width):
        raise Error("ValueError: MLP session weight/bias shapes do not agree")
    var items = _list(a, False)
    _lend_items(items, lent)
    var addresses = List[Int](capacity=5 + len(items))
    addresses.append(0)
    addresses.append(w1.address)
    addresses.append(b1.address)
    addresses.append(w2.address)
    addresses.append(b2.address)
    var ints = List[Int](capacity=3 + len(items))
    ints.append(width)
    ints.append(hidden)
    ints.append(out_width)
    for i in range(len(items)):  # driver-loop: over the caller's session arrays
        _item_c32(items[i], "session input", site)
        addresses.append(items[i].address)
    if len(items) == 0:
        raise Error("ValueError: MLP sessions require at least one (rows, width) input")
    var total_rows = 0
    for i in range(len(items)):  # driver-loop: over the caller's session arrays (shape words, not data)
        if len(items[i].dims) != 2 or items[i].dims[1] != width or items[i].dims[0] < 0:
            raise Error("ValueError: MLP sessions require at least one (rows, width) input")
        total_rows += items[i].dims[0]
        ints.append(items[i].dims[0])
    addresses[0] = lent.out(r, 0, [total_rows, out_width])
    var wrote = fn_table_call(a[unsafe_offset=_A_OPT], OPT_NATIVE_MLP_SESSIONS, addresses, ints, List[Float64]())
    if wrote != total_rows * out_width:
        raise Error("RuntimeError: MLP sessions returned an invalid output count")


#: lane nn2b2: residual_dropout's seed as decimal text (a seed in [2**63, 2**64)): the D array's address slot and the
#: normalized_shape form's int slot, both unused by the residual operations
comptime _A_SEED_TEXT = 3
comptime _Q_SEED_TEXT = 48


def _u64_decimal(text: String) raises -> Tuple[Int, Int]:
    """An unsigned 64-bit seed from its decimal text (Python's int(); an optional '+' and surrounding blanks): its
    low and high 32-bit words. Out of [0, 2**64) or not a whole number: refused in `_rd_params`' words. The one parse
    of the decimal-text seed form (core/seed_u64.mojo, leftovers 2026-12-07)."""
    var code = SEED_TEXT_OK
    var value = seed_u64_parse(text, code)
    if code == SEED_TEXT_NOT_A_NUMBER:
        raise Error("TypeError: seed must be an unsigned integer")
    if code != SEED_TEXT_OK:
        raise Error("ValueError: seed is outside its unsigned integer range")
    return (Int(value & UInt64(4294967295)), Int(value >> UInt64(32)))


def _residual(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut r: FnResult, mut lent: LentCall, back: Bool) raises:
    """bindings/training_extra_native_door.mojo `training_residual_dropout`'s host route: forward y (0); backward
    d_values (0), d_residual (1). The table admits p, the seed words and the stream (training/
    residual_dropout_contract.mojo `residual_dropout_admit`) as the door's table call does."""
    var first = _arr(a, q, _A0)
    var count = first.count()
    var name = String("gradient") if back else String("values")
    if count > _INT32_MAX:
        raise Error("ValueError: " + name + " exceeds the native element index range")
    var second = FnArray(0, FN_F32, List[Int]())
    if not back:
        second = _arr(a, q, _A1)
        if second.count() > _INT32_MAX:
            raise Error("ValueError: residual exceeds the native element index range")
        var same = len(second.dims) == len(first.dims) and second.count() == count
        if same:
            for i in range(len(first.dims)):  # small-loop(the operands' axes: at most 8)
                same = same and first.dims[i] == second.dims[i]
        if not same:
            raise Error("ValueError: values and residual must have identical shapes")
    # `_rd_params`: the unsigned words (Python's operator.index reading). Lane nn2b2: a seed of 2**63 or more has no
    # C int64 spelling: it is lent as its decimal text (address 3, int 48 its bytes; the Generator's form), which wins
    # over the int word when given
    var seed = q[unsafe_offset=_Q_SEED]
    var seed_lo = 0
    var seed_hi = 0
    if a[unsafe_offset=_A_SEED_TEXT] != 0 and q[unsafe_offset=_Q_SEED_TEXT] > 0:
        var words = _u64_decimal(fn_text(a[unsafe_offset=_A_SEED_TEXT], q[unsafe_offset=_Q_SEED_TEXT]))
        seed_lo = words[0]
        seed_hi = words[1]
    else:
        if seed < 0:
            raise Error("ValueError: seed is outside its unsigned integer range")
        seed_lo = seed & 4294967295
        seed_hi = seed >> 32
    var stream = q[unsafe_offset=_Q_STREAM]
    var offset = q[unsafe_offset=_Q_OFFSET]
    if stream < 0 or stream >= _UINT32_RANGE:
        raise Error("ValueError: stream is outside its unsigned integer range")
    if offset < 0:
        raise Error("ValueError: offset is outside its unsigned integer range")
    if offset > _INT64_MAX - count:
        raise Error("ValueError: offset plus element count exceeds the native Philox range")
    var ints: List[Int] = [count, offset, seed_lo, seed_hi, stream]
    var floats: List[Float64] = [f[unsafe_offset=_F_P]]
    var written = 0
    if not back:
        var y = lent.out(r, 0, first.dims)
        written = fn_table_call(a[unsafe_offset=_A_OPT], OPT_NATIVE_RESIDUAL_DROPOUT,
                                [first.address if count else 0, second.address if count else 0, y if count else 0],
                                ints, floats)
        if written != count:
            raise Error("RuntimeError: residual_dropout returned an incomplete output")
        return
    var dv = lent.out(r, 0, first.dims)
    var dr = lent.out(r, 1, first.dims)
    written = fn_table_call(a[unsafe_offset=_A_OPT], OPT_NATIVE_RESIDUAL_DROPOUT_BACKWARD,
                            [first.address if count else 0, dv if count else 0, dr if count else 0], ints, floats)
    if written != count:
        raise Error("RuntimeError: residual_dropout_backward returned incomplete gradients")


# ---------------------------------------------------------------- layer_norm (the sequence table)


def _layer_norm(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut r: FnResult, mut lent: LentCall, back: Bool) raises:
    """bindings/sequence_layers_native_door.mojo `sequence_layer_norm` / `_run`'s host route: forward y (0);
    backward dx (0), dweight (1, only with a weight), dbias (2, only with a bias)."""
    var x = _arr(a, q, _A1 if back else _A0)
    if len(x.dims) == 0:
        raise Error("ValueError: layer_norm input requires at least one dimension")
    # `_width`: normalized_shape None is x's last axis, else the product of its positive values
    var d = x.dims[len(x.dims) - 1]
    var form = q[unsafe_offset=_Q_NORM_FORM]
    if form == 1:
        d = fn_word_int(q, _Q_NORM_INT)
        if d < 1:
            raise Error("ValueError: normalized_shape must be positive")
    elif form == 2:
        var values = fn_numbers(a[unsafe_offset=_A_NORM_SHAPE], q[unsafe_offset=_Q_NORM_COUNT])
        if len(values) == 0:
            raise Error("ValueError: normalized_shape must be positive")
        d = 1
        for k in range(len(values)):  # small-loop(normalized shape words)
            var v = Int(values[k])
            if v < 1:
                raise Error("ValueError: normalized_shape must be positive")
            d *= v
    var count = x.count()
    # RETIRED on purpose (old-python-core r2 F13, 2026-12-08): the old buffer's "ValueError: sequence layer input
    # exceeds signed 32-bit indexing" on x / dy (bindings/sequence_layer_buffer_pyapi_unpack.mojo:88). SEQ_LAYER_NORM
    # (sequence/ops_impl.mojo layer_norm_impl) takes M and D as Int words and its kernels index with 64-bit Int
    # (sequence/layernorm.mojo `row * D`), so an input above 2**31 - 1 elements is served (sequence/nn_layer_member.mojo
    # `_ln_trailing` says the same for LayerNorm).
    if d < 1 or d > _INT32_MAX or x.dims[len(x.dims) - 1] == 0 or count % d != 0:
        raise Error("ValueError: layer_norm: trailing dimensions must match normalized_shape")
    var w = _arr(a, q, _A2 if back else _A1)
    var b = _arr(a, q, _A3 if back else _A2)
    if w.given() and w.count() != d:
        raise Error("ValueError: layer_norm: weight must hold " + String(d) + " host values")
    if b.given() and b.count() != d:
        raise Error("ValueError: layer_norm: bias must hold " + String(d) + " host values")
    var g = FnArray(0, FN_F32, List[Int]())
    if back:
        g = _arr(a, q, _A0)
        var same = len(g.dims) == len(x.dims)
        if same:
            for i in range(len(x.dims)):  # small-loop(the array's axes: at most 8)
                same = same and g.dims[i] == x.dims[i]
        if not same:
            raise Error("ValueError: layer_norm_backward: dy must have input's shape")
    var m = count // d
    var flags: List[Int] = [m, d, 1 if w.given() else 0, 1 if b.given() else 0, 1 if back else 0]
    var floats: List[Float64] = [f[unsafe_offset=_F_EPS]]
    if not back:
        var y = lent.out(r, 0, x.dims)
        _ = fn_table_call(a[unsafe_offset=_A_SEQ], SEQ_LAYER_NORM, [x.address, w.address, b.address, y, 0, 0, 0, 0], flags, floats)
        return
    var dx = lent.out(r, 0, x.dims)
    var dw = lent.out(r, 1, [d]) if w.given() else 0
    var db = lent.out(r, 2, [d]) if b.given() else 0
    _ = fn_table_call(a[unsafe_offset=_A_SEQ], SEQ_LAYER_NORM, [x.address, w.address, b.address, 0, g.address, dx, dw, db], flags,
                      floats)


# ---------------------------------------------------------------- the entry


def _fields(op: Int) -> FnResult:
    """The RESULT fields of operation `op` (the schema's `"entry": true` outputs, in its order; Python's return
    names). accumulate_grads names one field per tensor once the count is known."""
    var names = List[String]()
    var dtypes = List[Int]()
    if op == _OP_LINEAR_BACKWARD:
        names = [String("da"), String("dweight")]
    elif op == _OP_RMS_BACKWARD:
        names = [String("dx"), String("dweight")]
    elif op == _OP_EMBED_BACKWARD:
        names = [String("dweight")]
    elif op == _OP_CE:
        names = [String("loss"), String("dlogits")]
    elif op == _OP_ALIGNED:
        names = [String("aligned")]
    elif op == _OP_ACCUMULATE:
        names = [String("combined")]
    elif op == _OP_CLIP:
        names = [String("total_norm")]
    elif op == _OP_LM_HEAD:
        names = [String("loss"), String("d_hidden"), String("d_weight")]
    elif op == _OP_MLP_SESSIONS:
        names = [String("logits")]
    elif op == _OP_RESIDUAL_BACKWARD:
        names = [String("d_values"), String("d_residual")]
    elif op == _OP_LAYER_NORM_BACKWARD:
        names = [String("dx"), String("dweight"), String("dbias")]
    elif op == _OP_INIT_CALCULATE_GAIN:
        names = [String("gain")]
    elif op >= _OP_INIT_FIRST and op < _OP_INIT_CALCULATE_GAIN:
        names = [String("result")]  # lane w682: the nn.init tensor's values (torch returns the tensor)
    else:
        names = [String("y")]
    for i in range(len(names)):  # small-loop(the operation's outputs: at most 3)
        dtypes.append(FN_F32)
    if op == _OP_CE or op == _OP_CLIP or op == _OP_LM_HEAD or op == _OP_INIT_CALCULATE_GAIN:
        dtypes[0] = FN_F64
    elif op == _OP_ALIGNED:
        dtypes[0] = FN_U8
    return FnResult(names^, dtypes^)


def nn2b_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The training functions' typed entry (module note)."""
    try:
        if (na != NN2B_FN_ADDRESSES or np != NN2B_FN_INTS or nf != NN2B_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: training function entry: the request layout differs")
        if operation == _OP_SUPPORTED_OPS:
            # importers.supported_ops(): the (op, subset) pairs of the generated import table (core/
            # import_formats_table.mojo, the table bindings/mojolearn/importers/_table.py reads), as two TEXT fields
            # paired by index, and their count
            var ops = List[String](capacity=IMPORT_ONNX_ROWS)
            var subsets = List[String](capacity=IMPORT_ONNX_ROWS)
            for row in range(IMPORT_ONNX_ROWS):  # driver-loop: over the import table's rows (once per call)
                if import_onnx_listed(row):
                    ops.append(import_onnx_op(row))
                    subsets.append(import_onnx_subset(row))
            var pair_fields = List[ResultArray]()
            pair_fields.append(field_text("op", ops))
            pair_fields.append(field_text("subset", subsets))
            pair_fields.append(field_i64("count", len(ops)))
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields_mint(pair_fields^)
            return 0
        var fields = _fields(operation)
        var own = fn_own_addresses(aa, na, _A_ALLOC, Int(MutPointer(to=fields)))
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        var lent = LentCall()  # core/lent_call.mojo: the arrays lent on the device and the answers that stay there
        _lend_arrays(own, q, lent)
        var a = FnIntPtr(unsafe_from_address=Int(own.unsafe_ptr()))
        if operation == _OP_LINEAR or operation == _OP_LINEAR_BACKWARD:
            _linear(a, q, fields, lent, operation == _OP_LINEAR_BACKWARD)
        elif operation == _OP_RMS or operation == _OP_RMS_BACKWARD:
            _rms(a, q, f, fields, lent, operation == _OP_RMS_BACKWARD)
        elif operation == _OP_EMBED or operation == _OP_EMBED_BACKWARD:
            _embedding(a, q, fields, lent, operation == _OP_EMBED_BACKWARD)
        elif operation == _OP_CE:
            _cross_entropy(a, q, f, fields, lent)
        elif operation == _OP_ALIGNED:
            _aligned(q, fields)
        elif operation == _OP_ACCUMULATE:
            _accumulate(a, q, fields, lent)
        elif operation == _OP_CLIP:
            _clip(a, q, f, fields, lent)
        elif operation == _OP_LM_HEAD:
            _lm_head(a, q, fields, lent)
        elif operation == _OP_MLP_SESSIONS:
            _mlp_sessions(a, q, fields, lent)
        elif operation == _OP_RESIDUAL or operation == _OP_RESIDUAL_BACKWARD:
            _residual(a, q, f, fields, lent, operation == _OP_RESIDUAL_BACKWARD)
        elif operation == _OP_LAYER_NORM or operation == _OP_LAYER_NORM_BACKWARD:
            _layer_norm(a, q, f, fields, lent, operation == _OP_LAYER_NORM_BACKWARD)
        elif operation >= _OP_INIT_FIRST and operation <= _OP_INIT_CALCULATE_GAIN:
            # lane w682: mojolearn.nn.init (one range compare per call; the bodies' own dispatch is one compare chain)
            nn_init_call(operation - _OP_INIT_FIRST, a, q, f, fields)
        else:
            raise Error("RuntimeError: unknown training function " + String(operation))
        lent.end(fields.fields)
        lent.keep()  # the slots the tables read and wrote go here, after their waits
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        _ = len(own)  # read through `a` above
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
