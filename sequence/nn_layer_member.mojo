# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STANDALONE LAYERS AND THE LAYER SPECIFICATIONS AS A MEMBER OF THE C LIBRARY (family 64 NN_LAYER; lane NN2a,
2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2, 8). One entry, `nn_layer_member_v2`, for:

  kind 14 LayerNorm (bindings/mojolearn/_x_sequence_norm.py LayerNorm :141; its door
    bindings/sequence_layers_native_door.mojo `sequence_layer_norm` :407-552 and `_run`'s host form :374-404)
  kinds 17 .. 21 the layer specifications Conv3d, ConvTranspose2d, ConvTranspose3d, Upsample, AFNO2D (their words are
    the core record's, written by autograd/sequential_admit.mojo `sequential_spec_hook`; Sequential.add reads them
    through the handle; the state holds nothing else)

ONE BODY. LayerNorm's forward and backward are the model entry's SEQ_LAYER_NORM operation (sequence/
sequence_ops_dispatch.mojo: aa [x, weight or 0, bias or 0, y out, dy or 0, dx out, dweight out, dbias out], pp [M, D,
has weight, has bias, backward], ff [eps]; sequence/ops_impl.mojo layer_norm_impl), the same call the door makes on its
host path, through the column's model entry (core/member_route_rows_nn2a.mojo: model_native_v1 of the CPU or the GPU
column; every x_sequence image serves SEQ_LAYER_NORM on its own executor). So C and Python give the same bits.

NEW WORDS (core/schema/nn_layers.json LayerNorm): [0] 14; [1] eps; [2] elementwise_affine; [3] bias; [4] the
normalized shape's rank r (autograd/sequential_admit.mojo `layer_norm_shape_hook`); [5 .. 5 + r) its dimensions. The
weight is ones and the bias zeros over the normalized shape (the door's construction), the bias only with
elementwise_affine.

METHODS (TRANSFORM with the query in `call.block` and MEMBER_FAMILY_QUERY):
  query 0 forward(x): X float32 rows x cols (x.steps > 1: rows x steps x (cols / steps)), its trailing shape the
    normalized shape (a C matrix whose whole row is the normalized shape is taken as that shape); dst float32 rows x
    cols. The input is KEPT for backward (a copy: the C caller's buffer is borrowed for the call only, where Python
    keeps the array object; the one cost the C form adds, once a forward, Care row in the lane's RESULT).
  query 1 backward(dy): dy rows x cols of the kept input's shape; dst dx; the parameter gradients kept as
    weight_grad / bias_grad.

EXPORT BLOCKS: SCALARS float64 [D, eps]; FAMILY weight (1 x D float32; None without elementwise_affine); FAMILY+1 bias;
FAMILY+2 weight_grad; FAMILY+3 bias_grad (None before a backward; Python's None is MEMBER_NONE, rows 0).

THE STORE: `MojolearnNnLayerMemberStoreV1` (fixed chunks; the lock covers mint, free and lookup only). SECOND BINARY:
compiled into the C library only. SERIAL BY NATURE: the store's bookkeeping; the normalization is the entry's kernel.
"""
from std.sys.info import size_of
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_NONE,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_STEPS, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_HOME_HOST, member_call_from_spans, member_unsupported,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from sequence.neural_model_dispatch import SEQ_LAYER_NORM
from sequence.xseq_neural_run import XseqNeuralEntry, xseq_neural_run_call
from autograd.sequential_admit import SEQ_SPEC_CONV3D, SEQ_SPEC_AFNO2D, SEQ_SPEC_WORDS

comptime NN_LAYER_KIND_LAYER_NORM = 14
comptime _LN_Q_FORWARD = 0
comptime _LN_Q_BACKWARD = 1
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
    var generation: Int
    var live: Bool
    var kind: Int
    # LayerNorm
    var shape: List[Int]
    var d: Int
    var eps: Float64
    var weight: List[Float32]
    var bias: List[Float32]
    var has_weight: Bool
    var has_bias: Bool
    var x: List[Float32]
    var x_rows: Int
    var x_cols: Int
    var has_x: Bool
    var weight_grad: List[Float32]
    var bias_grad: List[Float32]
    var has_grad: Bool
    var scalars: List[Float64]

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.kind = -1
        self.shape = List[Int]()
        self.d = 0
        self.eps = 0.0
        self.weight = List[Float32]()
        self.bias = List[Float32]()
        self.has_weight = False
        self.has_bias = False
        self.x = List[Float32]()
        self.x_rows = 0
        self.x_cols = 0
        self.has_x = False
        self.weight_grad = List[Float32]()
        self.bias_grad = List[Float32]()
        self.has_grad = False
        self.scalars = List[Float64]()


struct NnLayerStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[NnLayerSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[NnLayerSlot]]()
        self.free = List[Int]()
        self.count = 0


comptime _STORE = SharedSlot[NnLayerStore, "MojolearnNnLayerMemberStoreV1", 1]
comptime _SlotP = MutPointer[NnLayerSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[NnLayerSlot]()


def _mint(var slot_value: NnLayerSlot) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live layer member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[NnLayerSlot](length=_CHUNK, fill=NnLayerSlot()))
            index = store[].count
            store[].count += 1
        var slot = _SlotP(unsafe_from_address=_slot_address(index))
        var generation = slot[].generation + 1
        slot[] = slot_value^
        slot[].generation = generation
        slot[].live = True
        return generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def _lookup(handle: Int, release: Bool) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("NotFittedError: this member state was released or never created")
        var address = _slot_address(index)
        var slot = _SlotP(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        if release:
            var generation = slot[].generation
            slot[] = NnLayerSlot()
            slot[].generation = generation
            store[].free.append(index)
        return address
    finally:
        shared_slot_unlock(lock)


# ---------------------------------------------------------------------------------------------------------------
# LayerNorm


def nn_layer_norm_new(w: _F64P, count: Int) raises -> NnLayerSlot:
    if count < _LN_FIXED:
        raise Error("member ABI: a LayerNorm member takes at least five parameters")
    var rank = Int(w[4])
    if rank < 1 or count != _LN_FIXED + rank:
        raise Error("member ABI: a LayerNorm member takes 5 + (normalized_shape rank) parameters")
    var slot = NnLayerSlot()
    slot.kind = NN_LAYER_KIND_LAYER_NORM
    var d = 1
    for k in range(rank):  # small-loop(the normalized shape's dimensions)
        var v = Int(w[_LN_FIXED + k])
        slot.shape.append(v)
        d *= v
    if d > 2147483647:
        raise Error("ValueError: normalized_shape exceeds native indexing")
    slot.d = d
    slot.eps = w[1]
    slot.has_weight = w[2] != 0.0
    slot.has_bias = slot.has_weight and w[3] != 0.0
    if slot.has_weight:
        slot.weight = List[Float32](length=d, fill=Float32(1))
    if slot.has_bias:
        slot.bias = List[Float32](length=d, fill=Float32(0))
    slot.scalars = [Float64(d), slot.eps]
    return slot^


def _dense_f32(view: MemberMatrix, what: String) raises:
    if not view.dense_host(MEMBER_F32):
        raise Error("TypeError: a LayerNorm member reads " + what + " as a dense host float32 array")


def _ln_trailing(slot: _SlotP, view: MemberMatrix) raises:
    """The door's checks of a forward input (`_width_known`, then the trailing shape :524-532)."""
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
    var scratch = List[Float32](length=1, fill=Float32(0))
    var w_address = Int(slot[].weight.unsafe_ptr()) if slot[].has_weight else 0
    var b_address = Int(slot[].bias.unsafe_ptr()) if slot[].has_bias else 0
    var addresses: List[Int] = [x, w_address, b_address, 0 if backward else y_out, dy,
                                y_out if backward else Int(scratch.unsafe_ptr()), dw, db]
    var flags: List[Int] = [m, slot[].d, 1 if slot[].has_weight else 0, 1 if slot[].has_bias else 0,
                            1 if backward else 0]
    var floats: List[Float64] = [slot[].eps]
    var entry = XseqNeuralEntry(call[].route.entry.call, call[].route.entry.word)
    _ = xseq_neural_run_call(entry, SEQ_LAYER_NORM, addresses, flags, floats)
    _ = scratch.unsafe_ptr()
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
    # the gradients' scratch (the forward writes none; the entry reads their addresses)
    var dw = List[Float32](length=slot[].d, fill=Float32(0))
    var db = List[Float32](length=slot[].d, fill=Float32(0))
    _ln_call(slot, call, x.data, 0, dst.data, False, m, Int(dw.unsafe_ptr()), Int(db.unsafe_ptr()))
    _ = dw.unsafe_ptr()
    _ = db.unsafe_ptr()
    # the input kept for backward (module note: the one copy of the C form)
    var kept = List[Float32](length=count, fill=Float32(0))
    unsafe_memcpy(dest=kept.unsafe_ptr(), src=_F32P(unsafe_from_address=x.data), count=count)
    slot[].x = kept^
    slot[].x_rows = x.rows
    slot[].x_cols = x.cols
    slot[].has_x = True


def _ln_backward(slot: _SlotP, call: _CallP) raises:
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
    var dw = List[Float32](length=slot[].d, fill=Float32(0))
    var db = List[Float32](length=slot[].d, fill=Float32(0))
    _ln_call(slot, call, Int(slot[].x.unsafe_ptr()), dy.data, dst.data, True, m, Int(dw.unsafe_ptr()),
             Int(db.unsafe_ptr()))
    _ = slot[].x.unsafe_ptr()
    slot[].weight_grad = dw^
    slot[].bias_grad = db^
    slot[].has_grad = True


def _ln_export(slot: _SlotP, call: _CallP) raises:
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("member ABI: a LayerNorm member has " + String(_BLOCKS) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    var none = MemberMatrix(0, 0, 0, MEMBER_NONE)
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_WEIGHT:
        call[].dst = MemberMatrix(Int(slot[].weight.unsafe_ptr()), 1, slot[].d) if slot[].has_weight else none
    elif block == _BLOCK_BIAS:
        call[].dst = MemberMatrix(Int(slot[].bias.unsafe_ptr()), 1, slot[].d) if slot[].has_bias else none
    elif block == _BLOCK_WEIGHT_GRAD:
        var given = slot[].has_grad and slot[].has_weight
        call[].dst = MemberMatrix(Int(slot[].weight_grad.unsafe_ptr()), 1, slot[].d) if given else none
    elif block == _BLOCK_BIAS_GRAD:
        var given = slot[].has_grad and slot[].has_bias
        call[].dst = MemberMatrix(Int(slot[].bias_grad.unsafe_ptr()), 1, slot[].d) if given else none
    else:
        raise Error("member ABI: a LayerNorm member has no block " + String(block))
    call[].block = block
    call[].out_cols = _BLOCKS


def _ln_outputs(slot: _SlotP, call: _CallP) raises:
    """OUTPUTS: forward / backward write x's width (float32)."""
    call[].out_cols = call[].x.cols if call[].x.cols > 0 else slot[].d
    call[].out_dtype = MEMBER_F32


# ---------------------------------------------------------------------------------------------------------------
# the entry


def _nn_layer_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state != 0:
            var probe = _SlotP(unsafe_from_address=_lookup(call[].state, False))
            if probe[].kind != NN_LAYER_KIND_LAYER_NORM:
                return 0  # a specification is read only through its handle
        return MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_STEPS
    if operation == MEMBER_OP_NEW:
        if call[].param_count < 1 or not call[].params:
            raise Error("member ABI: a layer member takes its kind word")
        var w = _F64P(unsafe_from_address=call[].params)
        var kind = Int(w[0])
        if kind >= SEQ_SPEC_CONV3D and kind <= SEQ_SPEC_AFNO2D:
            if call[].param_count != SEQ_SPEC_WORDS:
                raise Error("member ABI: a layer specification takes " + String(SEQ_SPEC_WORDS) + " parameters")
            var spec = NnLayerSlot()
            spec.kind = kind
            call[].state = _mint(spec^)
            return 0
        if kind == NN_LAYER_KIND_LAYER_NORM:
            call[].state = _mint(nn_layer_norm_new(w, call[].param_count))
            return 0
        raise Error("member ABI: unknown layer member kind " + String(kind))
    var slot = _SlotP(unsafe_from_address=_lookup(call[].state, False))
    if operation == MEMBER_OP_FREE:
        _ = _lookup(call[].state, True)
        call[].state = 0
        return 0
    if slot[].kind != NN_LAYER_KIND_LAYER_NORM:
        raise Error("AttributeError: a layer specification has no methods (add it to a Sequential)")
    if operation == MEMBER_OP_TRANSFORM:
        if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
            member_unsupported("LayerNorm", operation)
        if call[].block == _LN_Q_FORWARD:
            _ln_forward(slot, call)
        elif call[].block == _LN_Q_BACKWARD:
            _ln_backward(slot, call)
        else:
            raise Error("member ABI: LayerNorm has no method query " + String(call[].block))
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
