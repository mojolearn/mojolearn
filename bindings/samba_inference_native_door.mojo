# SPDX-License-Identifier: Apache-2.0
"""The Mamba-3 carried-state call of the public Mamba door
(bindings/mamba_public_native_door.mojo): UNPACK of the block's weights and
the state's continuation buffers, one table call of the block's carried-state
image with the GIL released, PACK of the output and the four reports.

It was one piece of the Samba inference door; the rest of that door (the
`SambaStack` / `SambaInference` forward, step, allocation and loss) was
removed with Samba (Andrew, 2026-12-01). The file keeps its name so the Mamba
door's import is unchanged.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.generation_buffers_door import generation_address, generation_weight_address
from core.entry_table import entry_ref_call
from core.mamba_state_entry_table import Mamba3StateRoute, MAMBA3_STATE_FORWARD, MAMBA3_STATE_DECODE
from std.python._cpython import GILReleased
from bindings.neural_prefill_native_door import _m3_output_array
from bindings.causal_lm_public_door import _mutable, _writeback
from bindings.py_balanced import py_call, py_get, py_setitem
# RUN: typed pieces, no Python import.
from training.samba_inference_run import _m3_shapes, _m3_names


def _m3_fields(value: PythonObject) raises -> PythonObject:
    """The record's own instance dictionary (no Python attribute hook runs)."""
    return py_call(native_loaded_module("builtins").object.__getattribute__, value, "__dict__")


def _m3_state_call(block: PythonObject, x: PythonObject, state: PythonObject, step: Bool, entries: PythonObject,
                   captured_fields: PythonObject, captured_slots: PythonObject, route: Mamba3StateRoute) raises -> PythonObject:
    """One carried-state call: `(y, h_last, k_last, v_last, theta_last)`. The
    state's pieces, `buffered_tokens` and `pending` are updated; the caller
    assigns the four reports."""
    # Standalone Mamba operations supply one retained metadata snapshot. Other
    # native owners preserve their established admission and call contract.
    var fields = _m3_fields(block) if captured_fields is None else captured_fields
    var slots = _m3_fields(state) if captured_slots is None else captured_slots
    if py_get(slots, "_resident_session") is not None:
        raise Error("Mamba3: state belongs to an open resident decode session; synchronize or close it first")
    var b = Int(py=x.shape[0])
    var l = Int(py=x.shape[1])
    var d = Int(py=fields["d_model"])
    var h = Int(py=fields["nheads"])
    var shapes = _m3_shapes(b, h)
    var names = _m3_names()
    var keep = List[PythonObject]()
    var copies = List[PythonObject]()
    var addresses: List[Int] = [generation_address(x, keep)]
    # TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: the owned carried-state call, op 16 on the block's session) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.
    var weights = fields["_w"]
    for i in range(len(weights)):  # driver-loop: over existing Mamba3 parameter ABI slots
        addresses.append(generation_weight_address(weights[i], keep))
    for i in range(len(names)):  # driver-loop: over mutable continuation buffers
        addresses.append(_mutable(slots[names[i]], shapes[i], keep, copies, names[i]))
    # y and the four reports are written whole by every route below (the
    # GPU `mamba_block_call`, the host shells' `_write`): unfilled
    # (bindings/neural_prefill_native_door.mojo `_m3_output_array`).
    var output = _m3_output_array([b, l, d])
    var reports = Python.list(_m3_output_array([b, h, 64, 128]), _m3_output_array([b, h, 128]),
                              _m3_output_array([b, h, 64]), _m3_output_array([b, h, 32]))
    addresses.append(generation_address(output, keep))
    _ = output  # keep the Python object alive through the native call above
    for i in range(4):  # driver-loop: over the four reporting buffers
        addresses.append(generation_address(reports[i], keep))
        _ = output  # keep the Python object alive through the native call above
    var q = Int(py=slots["buffered_tokens"])
    var pending = 1 if Bool(py=slots["pending"]) else 0
    # The image that serves this block's carried state, by the block's key
    # (core/mamba_state_entry_table.mojo; lane transformer-session-native):
    # one table call, the GIL released around it. The former state
    # provider capsule and the Python entries `mamba3_forward` /
    # `mamba3_decode_step` of the block's binding module ran these ops
    # with these words.
    var ints: List[Int] = [b, d, q, pending] if step else [b, l, d, q, pending]
    var entry = route.state_ref()
    var buffered = 0
    try:
        with GILReleased(Python()):
            buffered = entry_ref_call(entry, MAMBA3_STATE_DECODE if step else MAMBA3_STATE_FORWARD,
                addresses, ints, List[Float64]())
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = reports
        _ = output
        raise released_error^
    var updated = PythonObject(buffered)
    _ = output  # keep the Python object alive through the native call above
    _writeback(copies)
    py_setitem(slots, "buffered_tokens", updated)
    py_setitem(slots, "pending", False)
    _ = keep^
    return Python.tuple(output, reports[0], reports[1], reports[2], reports[3])
