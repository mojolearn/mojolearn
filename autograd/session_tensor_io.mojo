# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A DEVICE TENSOR THROUGH THE C LIBRARY IS A SESSION TENSOR ID (lane nn-graph2, 2026-12-07; the one mechanism of
lane NN1: docs/plans/C_LIBRARY_NN_SURFACE.md 3, autograd/session_member.mojo).

The Python layers hand device tensors around as objects of their image (`SequenceDeviceTensor`,
bindings/mojolearn/_x_sequence_device.py; `DeviceTensor`, bindings/mojolearn/_cnn_common.py). The C library has one
form for a tensor that lives on the column's device: a tensor id of an `ops.Session` state (family 62). A layer
method that takes or returns a device tensor takes the SESSION (an ESTIMATOR value of family NN_SESSION, kind
Session) and tensor ids of that session (C52 "type": "tensor"), and answers a tensor id of the same session
(C55 output kind "tensor"). Nothing is downloaded: the layer reads and writes the session tensor's own storage.

THE CHECKS are the session's own: a session handle is resolved through the C state table and the session member's
store (`_lookup`: a released, foreign or made-up handle is refused in its words), a closed session refused as the
door refuses it ("this session is closed"), a tensor id through `OpsSession._slot` ("handle h is not a live tensor of
this session"); a tensor's element count is checked against the call's need in the layer's words.

THE COLUMN. The CPU library's sessions run on `HostExec` (their tensors are host words: the layer runs its host
form on them, in place), a GPU library's on `DeviceExec` (device words). Only the column's executor is instantiated
by the callers (`comptime if MEMBER_ROUTE_COLUMN_HOST`).

ORDER ACROSS CONTEXTS (GPU column). A session queues its work on the sequence context
(sequence/exec_device.mojo `sequence_ctx`). A layer whose kernels run on another context (the x_cnn context, the
embedding context) first drains the session's queue (`session_tensor_ready`) so the input it reads is written, and
drains its own before it returns a tensor the session will read (the layer's own run does it). A layer whose kernels
take an executor runs them on the SESSION's executor (MoEBlock: `moe_forward_core(s.ex, ...)`): one queue, no drain.

SECOND BINARY: no state of its own; a session of the C library is reached only through the C library's member store.
SERIAL BY NATURE: one handle resolution and one tensor registration per call; the numbers are the layers' kernels.
"""
from std.memory import UnsafePointer
from core.member_state_table import member_state_find
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.rankn import ShapeN
from autograd.tape import Tensor
from autograd.ops_api import OpsSession
from autograd.session_member import _lookup, _SlotPtr, SESSION_FAMILY, SESSION_KIND_SESSION


def session_address_of(handle: Int, what: String) raises -> Int:
    """The `OpsSession` address of a C Session state (an ESTIMATOR value's handle): resolved through the C state
    table and the session member's store once per call (as every Session method resolves its own handle). Another
    family or kind, a released handle or a closed session is refused in words."""
    if handle == 0:
        raise Error("TypeError: " + what + " requires session=, a mojolearn.ops.Session (a device tensor is a "
            + "tensor id of a session)")
    var entry = member_state_find(handle)
    if entry[].family != SESSION_FAMILY:
        raise Error("TypeError: " + what + ": session must be a mojolearn.ops.Session")
    var slot = _SlotPtr(unsafe_from_address=_lookup(entry[].state, False))
    if slot[].kind != SESSION_KIND_SESSION:
        raise Error("TypeError: " + what + ": session must be a mojolearn.ops.Session")
    if slot[].addr == 0:
        raise Error("ValueError: this session is closed")
    return slot[].addr


@always_inline
def session_at[E: Exec & Movable & Deinitable](address: Int) -> UnsafePointer[OpsSession[E], MutUntrackedOrigin]:
    return UnsafePointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=address)


def session_tensor_dims[E: Exec & Movable & Deinitable](
    s: UnsafePointer[OpsSession[E], MutUntrackedOrigin], h: Int,
) raises -> List[Int]:
    """The extents of live tensor `h` (the session's own check of the id)."""
    return s[].shape_nd(h).dims()


def session_tensor_words[E: Exec & Movable & Deinitable](
    s: UnsafePointer[OpsSession[E], MutUntrackedOrigin], h: Int, count: Int, what: String,
) raises -> Int:
    """The address of live tensor `h`'s float32 words (device words on a GPU column, host words on the CPU
    column), its element count checked against `count`. No copy, no download."""
    var sh = s[].shape_nd(h)
    if sh.count() != count:
        raise Error("ValueError: " + what + " holds " + String(sh.count()) + " values; the call needs "
            + String(count))
    var t = s[].tensor(h)
    return Int(s[].tape.value_of(s[].ex, t))


def session_tensor_new[E: Exec & Movable & Deinitable](
    s: UnsafePointer[OpsSession[E], MutUntrackedOrigin], dims: List[Int],
) raises -> Tuple[Int, Int]:
    """A new tensor of the session of extents `dims` (unwritten: the caller's kernel stores every word), as the
    session's own uploads register theirs (`OpsSession.upload_nd`: executor storage, a tape variable without a
    gradient, a session slot). Returns (tensor id, address of its words)."""
    var sh = ShapeN.of(dims)
    var n = sh.count()
    if n <= 0:
        raise Error("ValueError: a device tensor needs at least one value")
    var buf = s[].ex.alloc(n)
    var t: Tensor
    if sh.ndim == 2:
        t = s[].tape.variable(s[].ex, buf, sh.d[0], sh.d[1], False)
    else:
        t = s[].tape.variable_nd(s[].ex, buf, sh, False)
    # `_add` is the session's one registration (owned storage: freed with the tensor, as an upload's)
    var h = s[]._add(t, Int(buf), False, 0)
    return (h, Int(buf))


def session_tensor_upload[E: Exec & Movable & Deinitable](
    s: UnsafePointer[OpsSession[E], MutUntrackedOrigin], src: Int, dims: List[Int],
) raises -> Int:
    """`to_device(a)`: a new tensor of the session holding the host float32 words at `src` (C order, extents `dims`),
    uploaded once. Returns its id."""
    var made = session_tensor_new[E](s, dims)
    var n = 1
    for k in range(len(dims)):  # small-loop(rank)
        n *= dims[k]
    s[].ex.upload(FP(unsafe_from_address=made[1]), FP(unsafe_from_address=src), n)
    return made[0]


def session_tensor_ready[E: Exec & Movable & Deinitable](s: UnsafePointer[OpsSession[E], MutUntrackedOrigin]) raises:
    """Drain the session's queue before a layer whose kernels run on another context reads its tensors (module note
    ORDER ACROSS CONTEXTS). A host session's work is already done (HostExec runs in order on the caller's thread)."""
    comptime if E.IS_DEVICE:
        s[].ex.sync()
