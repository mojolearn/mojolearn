# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
store (`_STORE.lookup`: a released, foreign or made-up handle is refused in its words), a closed session refused as the
door refuses it ("this session is closed"), a tensor id through `OpsSession._slot` ("handle h is not a live tensor of
this session"); a tensor's element count is checked against the call's need in the layer's words.

THE COLUMN. The CPU library's sessions run on `HostExec` (their tensors are host words: the layer runs its host
form on them, in place), a GPU library's on `DeviceExec` (device words). Only the column's executor is instantiated
by the callers (`comptime if MEMBER_ROUTE_COLUMN_HOST`).

ORDER ON ONE QUEUE (GPU column; leftovers 2026-12-07). A session queues its work on the sequence context
(core/session_context.mojo `sequence_ctx`). Every layer that reads or writes session tensors runs on that same
in-order queue, so nothing is drained between them per call (Python's DeviceTensor path pays no drain either):
MoEBlock through the session's executor (`moe_forward_core(s.ex, ...)`), Embedding's device bodies on the
executor's context (`s.ex.ctx`), Conv2d / Conv1d because x_cnn's context IS the sequence context (`cnn_ctx`).

SECOND BINARY: no state of its own; a session of the C library is reached only through the C library's member store.
SERIAL BY NATURE: one handle resolution and one tensor registration per call; the numbers are the layers' kernels.
"""
from std.memory import Pointer
from core.member_state_entry import member_state_find
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.rankn import ShapeN
from autograd.tape import Tensor
from autograd.ops_api import OpsSession
# the session store and words from their leaves (sub-lane split-stack-nn: a layer resolves the session handle without
# compiling the session member; the same store, a named shared slot)
from autograd.session_store import _STORE as _SESSION_STORE, _SlotPtr
from autograd.session_words import SESSION_FAMILY, SESSION_KIND_SESSION


def _session_address_try(handle: Int) raises -> Tuple[Int, Int]:
    """(the session's address, 0) or (0, the refusal's code: 1 no handle, 2 not a Session, 3 closed). No text is
    built here: the callers build their refusal's words only when it fails."""
    if handle == 0:
        return (0, 1)
    var entry = member_state_find(handle)
    if entry[].family != SESSION_FAMILY:
        return (0, 2)
    var slot = _SlotPtr(unsafe_from_address=_SESSION_STORE.lookup(entry[].state))
    if slot[].kind != SESSION_KIND_SESSION:
        return (0, 2)
    if slot[].addr == 0:
        return (0, 3)
    return (slot[].addr, 0)


def _session_address_refuse(code: Int, what: String) raises:
    if code == 1:
        raise Error("TypeError: " + what + " requires session=, a mojolearn.ops.Session (a device tensor is a "
            + "tensor id of a session)")
    if code == 2:
        raise Error("TypeError: " + what + ": session must be a mojolearn.ops.Session")
    raise Error("ValueError: this session is closed")


def session_address_of(handle: Int, what: String) raises -> Int:
    """The `OpsSession` address of a C Session state (an ESTIMATOR value's handle): resolved through the C state
    table and the session member's store once per call (as every Session method resolves its own handle). Another
    family or kind, a released handle or a closed session is refused in words."""
    var r = _session_address_try(handle)
    if r[1] != 0:
        _session_address_refuse(r[1], what)
    return r[0]


def session_address_of(handle: Int, cls: String, suffix: StaticString) raises -> Int:
    """`session_address_of` whose refusal names `cls + suffix`: the name is built only when the call is refused
    (care-neural, 2026-12-08: the per-call callers built it before every successful resolution)."""
    var r = _session_address_try(handle)
    if r[1] != 0:
        _session_address_refuse(r[1], cls + String(suffix))
    return r[0]


@always_inline
def session_at[E: Exec & Movable & Deinitable](address: Int) -> Pointer[OpsSession[E], MutUntrackedOrigin]:
    return Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=address)


def session_tensor_dims[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int,
) raises -> List[Int]:
    """The extents of live tensor `h` (the session's own check of the id)."""
    return s[].shape_nd(h).dims()


def session_tensor_words[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, count: Int, what: String,
) raises -> Int:
    """The address of live tensor `h`'s float32 words (device words on a GPU column, host words on the CPU
    column), its element count checked against `count`. No copy, no download."""
    var sh = s[].shape_nd(h)
    if sh.count() != count:
        raise Error("ValueError: " + what + " holds " + String(sh.count()) + " values; the call needs "
            + String(count))
    s[]._settle_steps()  # (one length test: a parameter's view reads the words of a step since the graph's last use)
    var t = s[].tensor(h)
    return Int(s[].tape.value_of(s[].ex, t))


def session_tensor_new[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], dims: List[Int],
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
    s: Pointer[OpsSession[E], MutUntrackedOrigin], src: Int, dims: List[Int],
) raises -> Int:
    """`to_device(a)`: a new tensor of the session holding the host float32 words at `src` (C order, extents `dims`),
    uploaded once. Returns its id."""
    var made = session_tensor_new[E](s, dims)
    var n = 1
    for k in range(len(dims)):  # small-loop(rank)
        n *= dims[k]
    s[].ex.upload(FP(unsafe_from_address=made[1]), FP(unsafe_from_address=src), n)
    return made[0]


# `session_tensor_ready` (a drain of the session's queue before a layer on another context read its tensors) was
# removed 2026-12-07 (leftovers): every layer that reads session tensors now runs on the session's queue (module note
# ORDER ON ONE QUEUE).
