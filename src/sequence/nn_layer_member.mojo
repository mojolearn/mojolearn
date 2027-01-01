# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STANDALONE LAYERS AND THE LAYER SPECIFICATIONS AS A MEMBER OF THE C LIBRARY (family 64 NN_LAYER; lane NN2a,
2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2, 8). One entry, `nn_layer_member_v2`, for:

  kind 14 LayerNorm (bindings/mojolearn/_x_sequence_norm.py LayerNorm :141; its door
    bindings/sequence_layers_native_door.mojo `sequence_layer_norm` :407-552 and `_run`'s host form :374-404)
  kinds 17 .. 21 the layer specifications Conv3d, ConvTranspose2d, ConvTranspose3d, Upsample, AFNO2D (their words are
    the core record's, written by autograd/sequential_admit.mojo `sequential_spec_hook`; Sequential.add reads them
    through the handle; the state holds nothing else)
  kinds 128 .. 1023 the layer declarations (mojolearn.nn's Linear, ReLU, LazyConv2d, ...; lane w640), held as the
    specifications are (autograd/sequential_admit.mojo `sequential_decl_hook`)

ONE BODY. LayerNorm's forward and backward are the model entry's SEQ_LAYER_NORM operation (sequence/
sequence_ops_dispatch.mojo: aa [x, weight or 0, bias or 0, y out, dy or 0, dx out, dweight out, dbias out], pp [M, D,
has weight, has bias, backward], ff [eps]; sequence/layer_ops_impl.mojo layer_norm_impl), the same call the door makes on its
host path, through the column's layer entry (sequence/layer_ops_host_dispatch.mojo, layer_ops_device_dispatch.mojo
`layer_ops_native_v1`; every x_sequence image serves SEQ_LAYER_NORM on its own executor). So C and Python give the same bits.

NEW WORDS (core/schema/nn_layers.json LayerNorm): [0] 14; [1] eps; [2] elementwise_affine; [3] bias; [4] the
normalized shape's rank r (autograd/sequential_admit.mojo `layer_norm_shape_hook`); [5 .. 5 + r) its dimensions. The
weight is ones and the bias zeros over the normalized shape (the door's construction), the bias only with
elementwise_affine.

METHODS (TRANSFORM with the query in `call.block` and MEMBER_FAMILY_QUERY):
  query 0 forward(x): X float32 rows x cols (x.steps > 1: rows x steps x (cols / steps)), its trailing shape the
    normalized shape (a C matrix whose whole row is the normalized shape is taken as that shape); dst float32 rows x
    cols. The input's VIEW is held for backward, as the Python layer holds the array object (lane nn-graph: no
    copy); the caller keeps x alive and unchanged until the next backward (the adapter holds the object).
  query 1 backward(dy): dy rows x cols of the kept input's shape; dst dx; the parameter gradients kept as
    weight_grad / bias_grad.
  PREDICT queries 2 .. 4 (lane parity-nn2): to_device(a, session=), forward_tensor(x, session=) and
    backward_tensor(dy | dy_tensor, session=): device tensors as tensor ids of an ops.Session (section "LayerNorm on
    DEVICE TENSORS" below).

EXPORT BLOCKS: SCALARS float64 [D, eps]; FAMILY weight (1 x D float32; None without elementwise_affine); FAMILY+1 bias;
FAMILY+2 weight_grad; FAMILY+3 bias_grad (None before a backward; Python's None is MEMBER_NONE, rows 0).

THE STORE: `MojolearnNnLayerMemberStoreV3` (fixed chunks; the lock covers mint, free and lookup only). SECOND BINARY:
compiled into the C library only. SERIAL BY NATURE: the store's bookkeeping; the normalization is the entry's kernel.
"""
from std.memory import unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_STEPS,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_HOME_HOST,
    member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_NONE
from core.abi.abi_core import MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE  # lane w776: a layer handed whole to a save and back
from core.member_walk import walk_row_f32, walk_take_f32, walk_take_i64
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, saved_part, saved_row_i64, saved_damaged,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from sequence.neural_model_ops import SEQ_LAYER_NORM  # the leaf (split-stack-nn)
from sequence.xseq_neural_run import XseqNeuralEntry, xseq_neural_run_call
from autograd.sequential_admit import SEQ_SPEC_CONV3D, SEQ_SPEC_AFNO2D, SEQ_SPEC_WORDS, seq_is_decl_kind
# lane w650 (S6): the loss objects of mojolearn.nn (kinds SEQ_LOSS_KIND_FIRST ..), specifications read by configure
from autograd.sequential_loss_spec import SEQ_LOSS_WORDS, seq_is_loss_kind
# lane parity-nn2: LayerNorm's device tensors, the one mechanism of lane nn-graph2 (a device tensor through C is a
# tensor id of an ops.Session: autograd/session_tensor_io.mojo; the call readers of the NN_LAYER family's graph member)
from core.abi.abi_core import MEMBER_OP_PREDICT, MEMBER_CAN_PREDICT
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from sequence.layernorm_core import layer_norm_fwd_core, layer_norm_bwd_core
from std.memory import Pointer
from autograd.ops_api import OpsSession
from autograd.session_tensor_io import (
    session_address_of, session_at, session_tensor_dims, session_tensor_words, session_tensor_new,
    session_tensor_upload,
)
from sequence.nn_graph_layer_member import nn_array, nn_real_to_f32, nn_put_id, _value_handle, _value_id
from sequence.nn_graph_layer_member import nn_kept_f32  # lane w27-core (THE LIFETIME RULE)

comptime NN_LAYER_KIND_LAYER_NORM = 14
comptime _LN_Q_FORWARD = 0
comptime _LN_Q_BACKWARD = 1
comptime _LN_Q_TO_DEVICE = 2         # lane parity-nn2: to_device(a, session=) -> a tensor id
comptime _LN_Q_FORWARD_TENSOR = 3    # forward(x) of a device x -> y's tensor id
comptime _LN_Q_BACKWARD_TENSOR = 4   # backward(dy) after a device forward -> dx's tensor id
comptime _LN_Q_RESET_PARAMETERS = 5  # lane w1107: reset_parameters()
comptime _LN_FIXED = 5
comptime _BLOCK_WEIGHT = MEMBER_BLOCK_FAMILY
comptime _BLOCK_BIAS = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_WEIGHT_GRAD = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCK_BIAS_GRAD = MEMBER_BLOCK_FAMILY + 3
comptime _BLOCKS = 5
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct NnLayerSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    # LayerNorm
    var shape: List[Int]
    var d: Int
    var eps: Float64
    var weight: List[Float32]
    var bias: List[Float32]
    var has_weight: Bool
    var has_bias: Bool
    var x_data: Int
    var x_kept: List[Float32]  # lane w27-core: x owned when the core copied it for the forward (`nn_kept_f32`)
    var x_rows: Int
    var x_cols: Int
    var has_x: Bool
    var weight_grad: List[Float32]
    var bias_grad: List[Float32]
    var has_grad: Bool
    var scalars: List[Float64]
    # lane parity-nn2: device tensors (session tensor ids; autograd/session_tensor_io.mojo)
    var f32_scratch: List[Float32]  # to_device's / a host dy's float32 cast (capacity kept)
    var t_on: Bool                  # the last forward took a device tensor
    var t_session: Int              # its session (the C handle)
    var t_x: Int                    # x's tensor id (borrowed: the caller keeps it until the next backward)
    # the kept statistics: the addresses of two buffers the layer allocated on the session's executor (its own, not
    # tensors of the session: `_ln_tensor_drop`), returned to it at the next forward / FREE
    var t_mean: Int
    var t_rstd: Int
    var t_dims: List[Int]
    # care-neural (2026-12-08): the weight and bias kept on the device as two tensors of the session the device
    # calls run on (GPU column only), uploaded only when `wb_stale` (every writer of `weight` / `bias` calls
    # `_ln_weights_written`); 0 ids: none placed. `wb_session` / `wb_addr`: the C handle and OpsSession address that
    # hold them (another session, a closed one or a freed id: placed again).
    var wb_session: Int
    var wb_addr: Int
    var wb_w_id: Int
    var wb_b_id: Int
    var wb_stale: Bool
    # lane leftovers-a (care-neural item 14): the device backward's dweight / dbias scratch, two more tensors of the
    # same session kept beside the weight and bias (placed, released and moved with them); was two executor
    # allocations and frees per backward. 0: none placed.
    var wb_gw_id: Int
    var wb_gb_id: Int
    var saved: List[Int64]  # lane w776: the words of one save

    def __init__(out self):
        self.saved = List[Int64]()
        self.kind = -1
        self.shape = List[Int]()
        self.d = 0
        self.eps = 0.0
        self.weight = List[Float32]()
        self.bias = List[Float32]()
        self.has_weight = False
        self.has_bias = False
        self.x_data = 0
        self.x_kept = List[Float32]()
        self.x_rows = 0
        self.x_cols = 0
        self.has_x = False
        self.weight_grad = List[Float32]()
        self.bias_grad = List[Float32]()
        self.has_grad = False
        self.scalars = List[Float64]()
        self.f32_scratch = List[Float32]()
        self.t_on = False
        self.t_session = 0
        self.t_x = 0
        self.t_mean = 0
        self.t_rstd = 0
        self.t_dims = List[Int]()
        self.wb_session = 0
        self.wb_addr = 0
        self.wb_w_id = 0
        self.wb_b_id = 0
        self.wb_stale = True
        self.wb_gw_id = 0
        self.wb_gb_id = 0


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as NnLayerStore /
# _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's state is
# freed after the unlock). V4 / 4: the store became MemberStoreTable[NnLayerSlot] (generation / live moved from the
# slot to the store's cell); name and version moved together.
# V2 / 2 (care-neural, 2026-12-08): the slot grew (the resident weight and bias words); V3 / 3 (lane leftovers-a):
# the kept gradient scratch ids
# V6 / 6 (lane w776): the slot gained `saved`
comptime _STORE = MemberStore[NnLayerSlot, "MojolearnNnLayerMemberStoreV6", 6, "layer", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[NnLayerSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var slot_value: NnLayerSlot) raises -> Int:
    """A new handle holding the state the caller built (outside the store's lock)."""
    return _STORE.mint(slot_value^)


# ---------------------------------------------------------------------------------------------------------------
# LayerNorm


def nn_layer_norm_new(w: _F64P, count: Int) raises -> NnLayerSlot:
    if count < _LN_FIXED:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LayerNorm member takes at least five parameters")
    var rank = Int(w[unsafe_offset=4])
    if rank < 1 or count != _LN_FIXED + rank:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LayerNorm member takes 5 + (normalized_shape rank) parameters")
    var slot = NnLayerSlot()
    slot.kind = NN_LAYER_KIND_LAYER_NORM
    var d = 1
    for k in range(rank):  # small-loop(the normalized shape's dimensions)
        var v = Int(w[unsafe_offset=_LN_FIXED + k])
        slot.shape.append(v)
        d *= v
    if d > 2147483647:
        raise Error("ValueError: normalized_shape exceeds native indexing")
    slot.d = d
    slot.eps = w[unsafe_offset=1]
    slot.has_weight = w[unsafe_offset=2] != 0.0
    slot.has_bias = slot.has_weight and w[unsafe_offset=3] != 0.0
    if slot.has_weight:
        slot.weight = List[Float32](length=d, fill=Float32(1))
    if slot.has_bias:
        slot.bias = List[Float32](length=d, fill=Float32(0))
    slot.scalars = [Float64(d), slot.eps]
    return slot^


def _ln_weights_written(slot: _SlotP):
    """EVERY writer of a LayerNorm's `weight` or `bias` calls this (care-neural, 2026-12-08): the device copy the
    device-tensor calls keep is then uploaded again before its next read. Writers: `_ln_reset` and the
    constructor (`nn_layer_norm_new`: a new slot starts with the flag set, NnLayerSlot.__init__); the member has no import, set_params,
    load_state_dict or optimizer write-back. EXPORT of the weight or bias block hands out a view of the slot's own words
    (the Mojo API's `Member.export` passes it on uncopied), so `_ln_export` calls this too (reread, 2026-12-08)."""
    slot[].wb_stale = True


def _ln_reset(slot: _SlotP):
    """`reset_parameters()` as torch's: the weight ones and the bias zeros, as the constructor makes them; without them
    nothing. The device copy goes up again before its next read. Once per call."""
    if slot[].has_weight:
        slot[].weight = List[Float32](length=slot[].d, fill=Float32(1))
    if slot[].has_bias:
        slot[].bias = List[Float32](length=slot[].d, fill=Float32(0))
    _ln_weights_written(slot)


def _dense_f32(view: MemberMatrix, what: String) raises:
    if not view.dense_host(MEMBER_F32):
        raise Error("TypeError: a LayerNorm member reads " + what + " as a dense host float32 array")


def _ln_trailing(slot: _SlotP, view: MemberMatrix) raises:
    """The door's checks of a forward input (`_width_known`, then the trailing shape :524-532)."""
    # RETIRED on purpose (old-python-core r2 F13, 2026-12-08): the old buffer's "ValueError: sequence layer input
    # exceeds signed 32-bit indexing" (bindings/sequence_layer_buffer_pyapi_unpack.mojo:88, count > 2147483647). The
    # LayerNorm kernels now index with 64-bit Int words (sequence/ops.mojo Args i0..i11: Int; sequence/layernorm.mojo
    # `row * D`; the device thread index Int(block_idx.x) * Int(block_dim.x), sequence/exec_device.mojo), so a larger
    # input is served, not refused. MoEBlock keeps the bound (its kernels take Int32 counts: `_moe_tokens`).
    var count = view.rows * view.cols
    var d = slot[].d
    if view.cols == 0 or count % d != 0:
        raise Error("ValueError: layer_norm: trailing dimensions must match normalized_shape")
    var trailing = List[Int]()
    if view.steps > 1:
        trailing.append(view.steps)
        trailing.append(view.cols // view.steps)
    else:
        trailing.append(view.cols)
    ref shape = slot[].shape
    var k = len(shape)
    var same = len(trailing) >= k
    if same:
        for i in range(k):  # small-loop(the normalized shape's dimensions)
            same = same and trailing[len(trailing) - k + i] == shape[i]
    if not same and view.cols != d:
        raise Error("ValueError: LayerNorm input trailing shape differs from normalized_shape")


def _ln_call(slot: _SlotP, call: _CallP, x: Int, dy: Int, y_out: Int, backward: Bool, m: Int, dw: Int, db: Int) raises:
    """One SEQ_LAYER_NORM on the column's model entry (module note)."""
    # audit-nn: a forward passes 0 for dx / dweight / dbias (sequence/ops_impl.mojo `layer_norm_impl` reads them only
    # with backward; training/fn_entry_nn2b.mojo `_layer_norm` passes 0 too): no scratch and no gradient lists per
    # forward (was three allocations per forward call)
    var w_address = Int(slot[].weight.unsafe_ptr()) if slot[].has_weight else 0
    var b_address = Int(slot[].bias.unsafe_ptr()) if slot[].has_bias else 0
    var addresses: List[Int] = [x, w_address, b_address, 0 if backward else y_out, dy,
                                y_out if backward else 0, dw, db]
    var flags: List[Int] = [m, slot[].d, 1 if slot[].has_weight else 0, 1 if slot[].has_bias else 0,
                            1 if backward else 0]
    var floats: List[Float64] = [slot[].eps]
    var entry = XseqNeuralEntry(call[].route.entry.call, call[].route.entry.word)
    _ = xseq_neural_run_call(entry, SEQ_LAYER_NORM, addresses, flags, floats)
    _ = slot[].weight.unsafe_ptr()
    _ = slot[].bias.unsafe_ptr()


def _ln_forward(slot: _SlotP, call: _CallP) raises:
    ref x = call[].x
    _dense_f32(x, "x")
    _ln_trailing(slot, x)
    ref dst = call[].dst
    _dense_f32(dst, "the output")
    if dst.rows != x.rows or dst.cols != x.cols:
        raise Error("ValueError: the LayerNorm output holds x's shape")
    var count = x.rows * x.cols
    var m = count // slot[].d
    # the forward writes no gradient: their addresses are 0 (audit-nn)
    _ln_call(slot, call, x.data, 0, dst.data, False, m, 0, 0)
    # a host forward replaces a device forward's kept input and statistics (the door's `_x` / `_stats`)
    _ln_tensor_drop(slot)
    # the input's view held for backward (module note; lane nn-graph removed the O(n) copy the door never made)
    # (lane w27-core, THE LIFETIME RULE: an X the core copied for this call is owned, `nn_kept_f32`)
    slot[].x_data = nn_kept_f32(x.data, count, call[].x_copied, slot[].x_kept)
    slot[].x_rows = x.rows
    slot[].x_cols = x.cols
    slot[].has_x = True


def _ln_backward(slot: _SlotP, call: _CallP) raises:
    if slot[].t_on:
        # Python's backward after a device forward answers a device dx: through C that is backward_tensor (the
        # adapter calls it for Python's backward when the last forward took a device tensor)
        raise Error("TypeError: LayerNorm.backward: the last forward took a device tensor; its backward answers a "
            + "tensor of that session (backward_tensor)")
    if not slot[].has_x:
        raise Error("RuntimeError: LayerNorm.backward: call forward first")
    ref dy = call[].x
    _dense_f32(dy, "dy")
    if dy.rows != slot[].x_rows or dy.cols != slot[].x_cols:
        raise Error("ValueError: layer_norm_backward: dy must have x's shape")
    ref dst = call[].dst
    _dense_f32(dst, "dx")
    if dst.rows != dy.rows or dst.cols != dy.cols:
        raise Error("ValueError: the LayerNorm dx holds x's shape")
    var m = (dy.rows * dy.cols) // slot[].d
    # care-neural: the slot's gradient lists reused (was two new zero-filled lists a backward; layer_norm_impl
    # writes every word of a gradient it downloads, and only a present weight's / bias's is exported)
    _grad_storage(slot[].weight_grad, slot[].d)
    _grad_storage(slot[].bias_grad, slot[].d)
    _ln_call(slot, call, slot[].x_data, dy.data, dst.data, True, m, Int(slot[].weight_grad.unsafe_ptr()),
             Int(slot[].bias_grad.unsafe_ptr()))
    slot[].has_grad = True


def _ln_export(slot: _SlotP, call: _CallP) raises:
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LayerNorm member has " + String(_BLOCKS) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    var none = MemberMatrix(0, 0, 0, MEMBER_NONE)
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_WEIGHT:
        call[].dst = MemberMatrix(Int(slot[].weight.unsafe_ptr()), 1, slot[].d) if slot[].has_weight else none
        # reread (2026-12-08): the block is a view of the slot's own words (the Mojo API's `Member.export` hands it
        # out as is), so a holder may write through it: the device copy is uploaded again before its next read.
        # Free on a training step (forward / backward export nothing of these); after a weight export, 2 x d floats
        # go up once at the next device-tensor call.
        _ln_weights_written(slot)
    elif block == _BLOCK_BIAS:
        call[].dst = MemberMatrix(Int(slot[].bias.unsafe_ptr()), 1, slot[].d) if slot[].has_bias else none
        _ln_weights_written(slot)  # (the weight's rule above)
    elif block == _BLOCK_WEIGHT_GRAD:
        var given = slot[].has_grad and slot[].has_weight
        call[].dst = MemberMatrix(Int(slot[].weight_grad.unsafe_ptr()), 1, slot[].d) if given else none
    elif block == _BLOCK_BIAS_GRAD:
        var given = slot[].has_grad and slot[].has_bias
        call[].dst = MemberMatrix(Int(slot[].bias_grad.unsafe_ptr()), 1, slot[].d) if given else none
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LayerNorm member has no block " + String(block))
    call[].block = block
    call[].out_cols = _BLOCKS


# ---------------------------------------------------------------------------------------------------------------
# LayerNorm on DEVICE TENSORS (lane parity-nn2, 2026-12-07): the door's resident route (bindings/
# sequence_layers_native_door.mojo `sequence_layer_norm` SEQLN_TO_DEVICE / SEQLN_LAYER / SEQLN_LAYER_BACKWARD with a
# resident x; `_run`'s device arm) in the one C form of lane nn-graph2:
# a device tensor is a tensor id of an ops.Session (autograd/session_tensor_io.mojo). The launches are
# `layer_norm_fwd_core` / `layer_norm_bwd_core`, the door's own, on the SESSION's executor (the sequence
# context the door's resident tensors live on): one queue with the tensors it made, no drain. Less moves than in the
# door: the D-float weight and bias stay on the device as two tensors of the session and go up only after a write
# (care-neural, 2026-12-08: the door uploaded them per call); the D-float dweight and dbias come down at a backward
# into the slot's reused lists (the door's host weight_grad / bias_grad, one wait, as the door's).
# The forward keeps the row mean and rstd in two buffers of its own on the session's executor (the door's kept
# `_stats`), read by the next backward, returned to the executor at the next forward or at FREE (`_ln_tensor_drop`).
# On the CPU library a session's tensors are host words and the same generic bodies run on HostExec (Python's CPU
# build returns the array itself from to_device: the host words of a host session are its C form), as lane nn-graph2
# serves MoEBlock / Embedding.


def _ln_tensor_drop(slot: _SlotP):
    """The kept statistics of a forward of a session tensor returned to their session's executor; the borrowed x
    forgotten.

    THEY ARE EXECUTOR BUFFERS, NOT SESSION TENSORS. A tensor of a session is a leaf on the session's tape, and
    `OpsSession.free` only retires its storage until `Session.reset()` or `close()` (autograd/ops_api.mojo
    `_retire`): the tape's node names the storage until the tape resets (a recorded graph may read it, and
    autograd/tape.mojo `_refuse_overlap` compares every later destination with it). The statistics were two such
    tensors a forward, so a loop of forwards in one session kept two more buffers every call until the caller reset
    it. Nothing outside this layer names them (no id is answered, no operation of the session reads them), so they
    are allocated on the session's executor directly (`_ln_forward_tensor_on`) and freed here with the executor's own
    `free`: at once on the CPU library, and on a GPU column at the executor's next wait, after every queued kernel
    (sequence/exec_device.mojo `free`, `sync`): no wait is added to any call.

    NO OTHER SESSION'S STORAGE CAN BE FREED. `t_session` is the session's C handle, resolved again here: a state
    handle carries its slot's generation, which every mint of the slot raises (core/member_state_table.mojo), so the
    handle of a released session never names a later one, and a closed session stays closed for its handle's life
    (autograd/session_member.mojo): both are refused here and nothing is freed (the executor's end returned its
    buffers). While the session is open its executor holds these two buffers and only this function frees them."""
    if not slot[].t_on:
        return
    slot[].t_on = False
    try:
        var sess = session_address_of(slot[].t_session, "LayerNorm")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var s = session_at[HostExec](sess)
            try:
                s[].ex.free(FP(unsafe_from_address=slot[].t_mean))
            except:
                pass
            try:
                s[].ex.free(FP(unsafe_from_address=slot[].t_rstd))
            except:
                pass
        else:
            var s = session_at[DeviceExec](sess)
            try:
                s[].ex.free(FP(unsafe_from_address=slot[].t_mean))
            except:
                pass
            try:
                s[].ex.free(FP(unsafe_from_address=slot[].t_rstd))
            except:
                pass
    except:
        pass
    slot[].t_session = 0
    slot[].t_x = 0
    slot[].t_mean = 0
    slot[].t_rstd = 0
    slot[].t_dims = List[Int]()


def _ln_tensor_checks(slot: _SlotP, dims: List[Int]) raises -> Int:
    """The door's checks of a resident forward input (`_width_known`, then the trailing shape): returns M."""
    if len(dims) == 0:
        raise Error("ValueError: layer_norm input requires at least one dimension")
    var count = 1
    for k in range(len(dims)):  # small-loop(rank)
        count *= dims[k]
    var d = slot[].d
    if dims[len(dims) - 1] == 0 or count % d != 0:
        raise Error("ValueError: layer_norm: trailing dimensions must match normalized_shape")
    ref shape = slot[].shape
    var k = len(shape)
    var same = len(dims) >= k
    if same:
        for i in range(k):  # small-loop(the normalized shape's dimensions)
            same = same and dims[len(dims) - k + i] == shape[i]
    if not same:
        raise Error("ValueError: LayerNorm input trailing shape differs from normalized_shape")
    return count // d


def _ln_params_release(slot: _SlotP):
    """The resident weight and bias tensors freed in their session (best effort: a closed session freed them
    already; another session now at that handle is left alone); the slot forgets them."""
    if slot[].wb_w_id == 0:
        return
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        try:
            var sess = session_address_of(slot[].wb_session, "LayerNorm")
            if sess == slot[].wb_addr:
                var s = session_at[DeviceExec](sess)
                try:
                    s[].free(slot[].wb_w_id)
                except:
                    pass
                try:
                    s[].free(slot[].wb_b_id)
                except:
                    pass
                if slot[].wb_gw_id != 0:
                    try:
                        s[].free(slot[].wb_gw_id)
                    except:
                        pass
                    try:
                        s[].free(slot[].wb_gb_id)
                    except:
                        pass
        except:
            pass
    slot[].wb_session = 0
    slot[].wb_addr = 0
    slot[].wb_w_id = 0
    slot[].wb_b_id = 0
    slot[].wb_gw_id = 0
    slot[].wb_gb_id = 0
    slot[].wb_stale = True


def _ln_grad_scratch_on[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], slot: _SlotP,
) raises -> Tuple[FP, FP]:
    """GPU column: the backward's dweight / dbias scratch, two d-float tensors of the session that holds the resident
    weight and bias (`_ln_params_on` ran first in the same call, so that session is `s`), placed at the first
    backward and kept with them (`_ln_params_release` frees all four). The kernel writes every word it is handed, so
    no fill on reuse."""
    var d = slot[].d
    if slot[].wb_gw_id != 0:
        try:
            var gw = session_tensor_words[E](s, slot[].wb_gw_id, d, "LayerNorm weight gradient")
            var gb = session_tensor_words[E](s, slot[].wb_gb_id, d, "LayerNorm bias gradient")
            return (FP(unsafe_from_address=gw), FP(unsafe_from_address=gb))
        except:
            slot[].wb_gw_id = 0  # freed by the session's owner: placed again below
            slot[].wb_gb_id = 0
    var gwt = session_tensor_new[E](s, [d])
    var gbt = (0, 0)
    try:
        gbt = session_tensor_new[E](s, [d])
    except error:
        s[].free(gwt[0])
        raise error^
    slot[].wb_gw_id = gwt[0]
    slot[].wb_gb_id = gbt[0]
    return (FP(unsafe_from_address=gwt[1]), FP(unsafe_from_address=gbt[1]))


def _ln_params_on[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], slot: _SlotP, handle: Int, sess: Int,
) raises -> Tuple[FP, FP]:
    """The weight and bias as executor words. GPU column (care-neural, 2026-12-08): two tensors of the session kept
    between calls, uploaded only when the slot's words were written since (`wb_stale`; an absent weight or bias is
    zeros, uploaded with them), placed again for another session or when the session dropped them; was a bind
    (allocation + upload) of both on every forward and backward, as the old door did. On the host `bind`
    answers the slot's own words (no copy) and an absent one is a zeroed executor buffer."""
    var d = slot[].d
    comptime if E.IS_DEVICE:
        var w = 0
        var b = 0
        var live = slot[].wb_w_id != 0 and slot[].wb_session == handle and slot[].wb_addr == sess
        if live:
            try:
                w = session_tensor_words[E](s, slot[].wb_w_id, d, "LayerNorm weight")
                b = session_tensor_words[E](s, slot[].wb_b_id, d, "LayerNorm bias")
            except:
                live = False  # freed by the session's owner: placed again below
        if not live:
            _ln_params_release(slot)
            var wt = session_tensor_new[E](s, [d])
            var bt = (0, 0)
            try:
                bt = session_tensor_new[E](s, [d])
            except error:
                s[].free(wt[0])
                raise error^
            slot[].wb_session = handle
            slot[].wb_addr = sess
            slot[].wb_w_id = wt[0]
            slot[].wb_b_id = bt[0]
            slot[].wb_stale = True
            w = wt[1]
            b = bt[1]
        if slot[].wb_stale:
            # the upload stages the host words at once (DeviceExec.upload), so no wait here
            var zeros = List[Float32]()
            if not slot[].has_weight or not slot[].has_bias:
                zeros = List[Float32](length=d, fill=Float32(0))
            var w_src = Int(slot[].weight.unsafe_ptr()) if slot[].has_weight else Int(zeros.unsafe_ptr())
            var b_src = Int(slot[].bias.unsafe_ptr()) if slot[].has_bias else Int(zeros.unsafe_ptr())
            s[].ex.upload(FP(unsafe_from_address=w), FP(unsafe_from_address=w_src), d)
            s[].ex.upload(FP(unsafe_from_address=b), FP(unsafe_from_address=b_src), d)
            _ = zeros.unsafe_ptr()
            _ = slot[].weight.unsafe_ptr()
            _ = slot[].bias.unsafe_ptr()
            slot[].wb_stale = False
        return (FP(unsafe_from_address=w), FP(unsafe_from_address=b))
    else:
        var w: FP
        var b: FP
        if slot[].has_weight:
            w = s[].ex.bind(FP(unsafe_from_address=Int(slot[].weight.unsafe_ptr())), d)
        else:
            w = s[].ex.alloc(d)
        if slot[].has_bias:
            b = s[].ex.bind(FP(unsafe_from_address=Int(slot[].bias.unsafe_ptr())), d)
        else:
            b = s[].ex.alloc(d)
        _ = slot[].weight.unsafe_ptr()
        _ = slot[].bias.unsafe_ptr()
        return (w, b)


def _ln_params_free[E: Exec & Movable & Deinitable](mut ex: E, slot: _SlotP, w: FP, b: FP):
    """The call's own weight and bias buffers released: on the host the zeroed stand-ins of an absent one (a host
    `bind` is the slot's own words); on a device nothing (the resident tensors stay with the slot, freed at FREE or
    with their session)."""
    comptime if not E.IS_DEVICE:
        try:
            if not slot[].has_weight:
                ex.free(w)
        except:
            pass
        try:
            if not slot[].has_bias:
                ex.free(b)
        except:
            pass


def _grad_storage(mut words: List[Float32], d: Int):
    """A gradient list of `d` words reused across backward calls (care-neural: was a new zero-filled list a call).
    The backward writes every word of a gradient it exports (layer_norm_bwd_core's dweight / dbias downloads, only
    for a present weight / bias, and only those are exported), so no fill on reuse."""
    if len(words) != d:
        words = List[Float32](length=d, fill=Float32(0))


def _ln_forward_tensor_on[E: Exec & Movable & Deinitable](slot: _SlotP, sess: Int, handle: Int, x_id: Int) raises -> Int:
    var s = session_at[E](sess)
    var dims = session_tensor_dims[E](s, x_id)
    var m = _ln_tensor_checks(slot, dims)
    var d = slot[].d
    var x = session_tensor_words[E](s, x_id, m * d, "x")
    _ln_tensor_drop(slot)
    var y_id = 0
    # the kept statistics: the layer's own buffers on the session's executor (zero-filled by `alloc`, as a new
    # tensor's storage is), not tensors of the session (`_ln_tensor_drop`)
    var mean_at = 0
    var rstd_at = 0
    var params = _ln_params_on[E](s, slot, handle, sess)
    try:
        var y = session_tensor_new[E](s, dims)
        y_id = y[0]
        var mean = s[].ex.alloc(m)
        mean_at = Int(mean)
        var rstd = s[].ex.alloc(m)
        rstd_at = Int(rstd)
        # the session's own executor: one queue with the tensors it made, no drain (session_tensor_io ORDER)
        layer_norm_fwd_core(s[].ex, FP(unsafe_from_address=x), params[0], params[1], FP(unsafe_from_address=y[1]),
                            mean, rstd, m, d, slot[].has_weight, slot[].has_bias, Float32(slot[].eps))
    except error:
        _ln_params_free[E](s[].ex, slot, params[0], params[1])
        if rstd_at != 0:
            try:
                s[].ex.free(FP(unsafe_from_address=rstd_at))
            except:
                pass
        if mean_at != 0:
            try:
                s[].ex.free(FP(unsafe_from_address=mean_at))
            except:
                pass
        if y_id != 0:
            try:
                s[].free(y_id)
            except:
                pass
        raise error^
    _ln_params_free[E](s[].ex, slot, params[0], params[1])
    slot[].t_on = True
    slot[].t_session = handle
    slot[].t_x = x_id
    slot[].t_mean = mean_at
    slot[].t_rstd = rstd_at
    slot[].t_dims = dims^
    slot[].has_x = False
    return y_id


def _ln_forward_tensor(slot: _SlotP, call: _CallP) raises:
    """forward(x) of a device x (the door's SEQLN_LAYER with a resident x: SEQ_LAYER_NORM_DEV_ALLOC with kept
    statistics): y a new tensor of the session (output 0); x is kept (borrowed) for the next backward. Finals:
    [0] x (a tensor id), [1] session."""
    var x_id = _value_id(call, 0)
    if x_id == 0:
        raise Error("TypeError: forward() missing required argument: 'x'")
    var handle = _value_handle(call, 1)
    var sess = session_address_of(handle, "LayerNorm.forward of a device x")
    var y: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        y = _ln_forward_tensor_on[HostExec](slot, sess, handle, x_id)
    else:
        y = _ln_forward_tensor_on[DeviceExec](slot, sess, handle, x_id)
    nn_put_id(call, 0, "y", y)


def _ln_backward_tensor_on[E: Exec & Movable & Deinitable](slot: _SlotP, call: _CallP, sess: Int, dy_id: Int) raises -> Int:
    var s = session_at[E](sess)
    var dims = slot[].t_dims.copy()
    var d = slot[].d
    var count = 1
    for k in range(len(dims)):  # small-loop(rank)
        count *= dims[k]
    var m = count // d
    var x = session_tensor_words[E](s, slot[].t_x, count, "x")
    # the kept statistics: the layer's two buffers on this session's executor (`_ln_tensor_drop`: held while `t_on`)
    var mean = slot[].t_mean
    var rstd = slot[].t_rstd
    var dy = 0
    var temp = 0
    if dy_id != 0:
        var given = session_tensor_dims[E](s, dy_id)
        var same = len(given) == len(dims)
        if same:
            for k in range(len(dims)):  # small-loop(rank)
                same = same and given[k] == dims[k]
        if not same:
            raise Error("ValueError: layer_norm_backward: dy must have x's shape")
        dy = session_tensor_words[E](s, dy_id, count, "dy")
    else:
        # a host dy beside a device x: uploaded once into a tensor of the session (the door's `_upload`)
        var da = nn_array(call, 0)
        if not da.given():
            raise Error("TypeError: backward() missing required argument: 'dy'")
        var same = len(da.dims) == len(dims)
        if same:
            for k in range(len(dims)):  # small-loop(rank)
                same = same and da.dims[k] == dims[k]
        if not same:
            raise Error("ValueError: layer_norm_backward: dy must have x's shape")
        var addr = nn_real_to_f32(da, slot[].f32_scratch, "sequence layer input", True)
        temp = session_tensor_upload[E](s, addr, dims)
        dy = session_tensor_words[E](s, temp, count, "dy")
    # care-neural: the slot's gradient lists reused (was two new zero-filled lists a backward)
    _grad_storage(slot[].weight_grad, d)
    _grad_storage(slot[].bias_grad, d)
    var params = _ln_params_on[E](s, slot, slot[].t_session, sess)
    var dx = session_tensor_new[E](s, dims)
    try:
        var g_w: FP
        var g_b: FP
        comptime if E.IS_DEVICE:
            # lane leftovers-a: kept scratch tensors of the session (was alloc + free of both per backward)
            var kept = _ln_grad_scratch_on[E](s, slot)
            g_w = kept[0]
            g_b = kept[1]
        else:
            g_w = s[].ex.alloc(d)
            g_b = s[].ex.alloc(d)
        layer_norm_bwd_core(s[].ex, FP(unsafe_from_address=x), params[0], FP(unsafe_from_address=dy),
                            FP(unsafe_from_address=dx[1]), g_w, g_b, FP(unsafe_from_address=mean),
                            FP(unsafe_from_address=rstd), m, d, slot[].has_weight)
        if slot[].has_weight:
            s[].ex.download_async(FP(unsafe_from_address=Int(slot[].weight_grad.unsafe_ptr())), g_w, d)
        if slot[].has_bias:
            s[].ex.download_async(FP(unsafe_from_address=Int(slot[].bias_grad.unsafe_ptr())), g_b, d)
        # the pending dweight / dbias downloads are copied out by `sync()` (one wait)
        s[].ex.sync()
        comptime if not E.IS_DEVICE:
            s[].ex.free(g_w)
            s[].ex.free(g_b)
    except error:
        # a gradient's download already queued is copied into the slot's list at the executor's next wait, and the
        # session's executor outlives this call: that wait is made here, while the lists stand
        try:
            s[].ex.sync()
        except:
            pass
        _ln_params_free[E](s[].ex, slot, params[0], params[1])
        try:
            s[].free(dx[0])
        except:
            pass
        if temp != 0:
            try:
                s[].free(temp)
            except:
                pass
        raise error^
    _ln_params_free[E](s[].ex, slot, params[0], params[1])
    if temp != 0:
        s[].free(temp)
    slot[].has_grad = True
    return dx[0]


def _ln_backward_tensor(slot: _SlotP, call: _CallP) raises:
    """backward(dy) after a device forward (the door's SEQLN_LAYER_BACKWARD with a resident `_x`): dy a tensor id of
    the forward's session (`dy_tensor`) or a host array (uploaded once, as the door does); dx a new tensor of the
    session (output 0); weight_grad / bias_grad host arrays, as the door's. Finals: [0] dy_tensor, [1] session
    (None: the forward's)."""
    if not slot[].t_on:
        if slot[].has_x:
            raise Error("TypeError: LayerNorm.backward: the last forward took a host array; its backward answers a "
                + "host dx (backward)")
        raise Error("RuntimeError: LayerNorm.backward: call forward first")
    var dy_id = _value_id(call, 0)
    var handle = _value_handle(call, 1)
    if handle != 0 and handle != slot[].t_session:
        raise Error("ValueError: layer_norm_backward: dy must use x's native binding")
    var sess = session_address_of(slot[].t_session, "LayerNorm.backward of a device x")
    var dx: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        dx = _ln_backward_tensor_on[HostExec](slot, call, sess, dy_id)
    else:
        dx = _ln_backward_tensor_on[DeviceExec](slot, call, sess, dy_id)
    nn_put_id(call, 0, "dx", dx)


def _ln_to_device(slot: _SlotP, call: _CallP) raises:
    """to_device(a, session=): array `a` as float32 (the sequence layers' rule: float64 refused) uploaded once into a
    new tensor of `session` (the door's SEQLN_TO_DEVICE `_upload`); its id is output 0."""
    var a = nn_array(call, 0)
    if not a.given():
        raise Error("TypeError: layer_norm input requires a native array")
    var addr = nn_real_to_f32(a, slot[].f32_scratch, "sequence layer input", True)
    var dims = a.dims.copy()
    if len(dims) == 0:
        dims.append(1)
    var sess = session_address_of(_value_handle(call, 0), "LayerNorm.to_device")
    var id: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        id = session_tensor_upload[HostExec](session_at[HostExec](sess), addr, dims)
    else:
        id = session_tensor_upload[DeviceExec](session_at[DeviceExec](sess), addr, dims)
    nn_put_id(call, 0, "tensor", id)


def _ln_outputs(slot: _SlotP, call: _CallP) raises:
    """OUTPUTS: forward / backward write x's width (float32)."""
    call[].out_cols = call[].x.cols if call[].x.cols > 0 else slot[].d
    call[].out_dtype = MEMBER_F32
    # lane rt4-neural (smoke 3347bc5613: "LayerNorm.forward's output is not sized by the core"): the core sizes a query
    # only when its member answers the rows (core/member_host_door.mojo `member_host_call_result`); forward / backward
    # write x's shape, so x's rows. One compare per OUTPUTS call
    if call[].x.rows > 0:
        call[].dst.rows = call[].x.rows


# ---------------------------------------------------------------------------------------------------------------
# the entry


def _export_saved(slot: _SlotP, call: _CallP) raises:
    """The saved parts (lane w776; core/saved_parts.mojo) of a LayerNorm: part 0 int64 [d, whether a backward left
    gradients], then weight, bias and their gradients (an absent one empty). A layer declaration or a loss object is its
    settings."""
    if (call[].flags & MEMBER_SAVED_ASK) != 0:
        call[].out_cols = 1 if slot[].kind == NN_LAYER_KIND_LAYER_NORM else 0
        return
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        slot[].saved = List[Int64]()
        return
    var part = saved_part(call[])
    if part == 0:
        slot[].saved = [Int64(slot[].d), Int64(1 if slot[].has_grad else 0)]
        call[].dst = saved_row_i64(slot[].saved)
    elif part == 1:
        call[].dst = walk_row_f32(slot[].weight)
    elif part == 2:
        call[].dst = walk_row_f32(slot[].bias)
    elif part == 3:
        call[].dst = walk_row_f32(slot[].weight_grad)
    else:
        call[].dst = walk_row_f32(slot[].bias_grad)
    call[].out_cols = 5


def _import_saved(slot: _SlotP, call: _CallP) raises:
    """`_export_saved`'s parts into the LayerNorm the load made from its settings."""
    var owner = String("LayerNorm")
    var part = saved_part(call[])
    if slot[].kind != NN_LAYER_KIND_LAYER_NORM or part > 4 or ((call[].flags & MEMBER_IMPORT_DONE) != 0) != (part == 4):
        raise saved_damaged(owner, "it has not its parts")
    if part == 0:
        var words = walk_take_i64(call[].x, owner, "words")
        if len(words) != 2 or words[0] != Int64(slot[].d):
            raise saved_damaged(owner, "it is not of its normalized_shape")
        slot[].has_grad = words[1] != 0
        return
    var values = walk_take_f32(call[].x, owner, "arrays")
    var given = slot[].has_weight if part % 2 == 1 else slot[].has_bias
    if given and len(values) != slot[].d and (part < 3 or slot[].has_grad):
        raise saved_damaged(owner, "array " + String(part) + " is not of its normalized_shape")
    if part == 1:
        swap(slot[].weight, values)
    elif part == 2:
        swap(slot[].bias, values)
    elif part == 3:
        swap(slot[].weight_grad, values)
    else:
        swap(slot[].bias_grad, values)
    _ln_weights_written(slot)


def _nn_layer_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state != 0:
            var probe = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
            if probe[].kind != NN_LAYER_KIND_LAYER_NORM:
                return 0  # a specification is read only through its handle
        return MEMBER_CAN_TRANSFORM | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_STEPS
    if operation == MEMBER_OP_NEW:
        if call[].param_count < 1 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a layer member takes its kind word")
        var w = _F64P(unsafe_from_address=call[].params)
        var kind = Int(w[unsafe_offset=0])
        # lane w640 (S4): the layer declarations (kinds SEQ_DECL_FIRST ..; autograd/sequential_admit.mojo) hold their
        # words as a specification does
        if (kind >= SEQ_SPEC_CONV3D and kind <= SEQ_SPEC_AFNO2D) or seq_is_decl_kind(kind):
            if call[].param_count != SEQ_SPEC_WORDS:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a layer specification takes " + String(SEQ_SPEC_WORDS) + " parameters")
            var spec = NnLayerSlot()
            spec.kind = kind
            call[].state = _mint(spec^)
            return 0
        if seq_is_loss_kind(kind):
            # lane w650 (S6): a loss object (autograd/sequential_loss_spec.mojo) holds its words as a specification
            # does (SEQ_LOSS_WORDS, then its per-class weights); Sequential.configure reads them through its handle
            if call[].param_count < SEQ_LOSS_WORDS:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loss object takes at least " + String(SEQ_LOSS_WORDS) + " parameters")
            var loss = NnLayerSlot()
            loss.kind = kind
            call[].state = _mint(loss^)
            return 0
        if kind == NN_LAYER_KIND_LAYER_NORM:
            call[].state = _mint(nn_layer_norm_new(w, call[].param_count))
            return 0
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown layer member kind " + String(kind))
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FREE:
        _ln_tensor_drop(slot)  # lane parity-nn2: a device forward's kept statistics, freed in their session
        _ln_params_release(slot)  # care-neural: the resident weight and bias, freed in their session
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if call[].block >= MEMBER_BLOCK_SAVED and operation == MEMBER_OP_EXPORT:
        _export_saved(slot, call)  # (any kind: a declaration answers that it is its settings)
        return 0
    if call[].block >= MEMBER_BLOCK_SAVED and operation == MEMBER_OP_IMPORT:
        _import_saved(slot, call)
        return 0
    if slot[].kind != NN_LAYER_KIND_LAYER_NORM:
        if seq_is_loss_kind(slot[].kind):
            raise Error("AttributeError: a loss object has no methods (give it to Sequential.configure)")
        raise Error("AttributeError: a layer specification has no methods (add it to a Sequential)")
    if operation == MEMBER_OP_TRANSFORM:
        if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
            member_unsupported("LayerNorm", operation)
        if call[].block == _LN_Q_FORWARD:
            _ln_forward(slot, call)
        elif call[].block == _LN_Q_BACKWARD:
            _ln_backward(slot, call)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: LayerNorm has no method query " + String(call[].block))
    elif operation == MEMBER_OP_PREDICT:
        # lane parity-nn2: the device-tensor methods (session tensor ids)
        if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
            member_unsupported("LayerNorm", operation)
        if call[].block == _LN_Q_TO_DEVICE:
            _ln_to_device(slot, call)
        elif call[].block == _LN_Q_FORWARD_TENSOR:
            _ln_forward_tensor(slot, call)
        elif call[].block == _LN_Q_BACKWARD_TENSOR:
            _ln_backward_tensor(slot, call)
        elif call[].block == _LN_Q_RESET_PARAMETERS:
            _ln_reset(slot)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: LayerNorm has no method query " + String(call[].block))
    elif operation == MEMBER_OP_EXPORT:
        _ln_export(slot, call)
    elif operation == MEMBER_OP_OUTPUTS:
        _ln_outputs(slot, call)
    else:
        member_unsupported("LayerNorm", operation)
    return 0


def nn_layer_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the NN_LAYER family (64): LayerNorm and the layer specifications."""
    try:
        var word = _nn_layer_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
