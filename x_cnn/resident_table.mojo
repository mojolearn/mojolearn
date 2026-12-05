# SPDX-License-Identifier: Apache-2.0
"""The CNN layers' resident table: one record per layer object and binding (lane XCS, wave 7).

Each CNN layer keeps the device arrays its resident forward and backward reuse between calls (named arrays,
reallocated only when their size changes) and the device-state words that say what those arrays hold (a pool's
winners or a dropout mask are resident, BatchNorm's running block was uploaded here, a pending weight gradient or a
pinned weight lives in a slot). Before, this lived in a Python `_Dev` object (python/mojolearn/_cnn_common.py, a dict
of name -> (handle, words)) and in Python fields of the layer. The record is Python-free: the adapter
(bindings/xcnn_resident_owner_pack.mojo `XcnnResidentOwner`) holds it in the layer's `_dev` field and frees its
handles when the layer is collected.

The table keeps the dict's semantics exactly: lookup by name; a size change removes the entry (its handle freed by
the caller first) and appends the new one at the end, as `dict.pop` + `dict[key] = ...` did, so the handles are
released in the order the dict iteration released them. The handles are words of the binding `entry` resolves to;
`module_word` is the address of that binding's module object (the identity `_Dev.b is entries["module"]` compared;
the connected modules are pinned for the process by the bridge context, so the address is never reused while a
record exists). SERIAL BY NATURE: a handful of entries per layer, scanned on the calling thread.
"""
from core.entry_table import EntryRef

# The device-state bits of a record (one per Python field they replace; a new owner starts with none, as a new
# `_Dev` was named by none of those fields).
# pools: the winners ("idx") of the last resident max forward are in their slot (was `_idx_dev`, a handle or None)
comptime XR_IDX_LIVE = 1
# Dropout2d: the mask ("mask") of the last resident training forward is in its slot (was `_mask_dev`)
comptime XR_MASK_LIVE = 2
# BatchNorm: the running block ("running") was uploaded to this owner and is the authority while `_run_stale`
# (was `_run_dev is dev`, the identity of the `_Dev` it was uploaded to)
comptime XR_RUNNING_LIVE = 4
# BatchNorm: the last resident forward's aux block is in slot "aux<_aux_k>" of this owner (was `_aux_dev`, a
# (dev, handle) pair)
comptime XR_AUX_LIVE = 8
# BatchNorm: dgamma / dbeta of the last resident backward are pending in slot "aux0" / "aux1" (was `_g_dev`, a
# (dev, handle) pair naming that slot)
comptime XR_GRAD_AUX0 = 16
comptime XR_GRAD_AUX1 = 32
# Conv2d / Conv1d: the resident backward's dW / db are pending in slot "gw" / "gb" (was `_gw_dev` / `_gb_dev`, a
# (dev, handle) pair; read back once on the first `grad_weight_` / `grad_bias_` read)
comptime XR_GW_PENDING = 64
comptime XR_GB_PENDING = 128
# Conv2d / Conv1d (G3 pins): `weight_` / `bias_` are pinned in slots "pin_weight_" / "pin_bias_" of THIS owner (was
# `_pins[0] is entries["module"]`, `_pins` = (module, {name: (handle, size)}))
comptime XR_PIN_LIVE = 256
# ... and the layer asked for pins and has not unpinned (was `_pins is not None`; a layer-level fact the old field kept
# across a binding change, so a new owner made at a binding change inherits it: `XR_CARRIED`)
comptime XR_PIN_SET = 512
comptime XR_CARRIED = XR_PIN_SET


struct XcnnResidentTable(Movable):
    """One layer's resident arrays on one binding, and the device-state words of the layer types that moved
    them here (each written exactly where its Python field was written)."""

    var entry: EntryRef
    var module_word: Int
    var names: List[String]
    var handles: List[Int]
    var words: List[Int]
    # the device-state bits (`XR_*` below), each the Python field it replaces
    var flags: Int

    def __init__(out self, entry: EntryRef, module_word: Int):
        self.entry = entry
        self.module_word = module_word
        self.names = List[String]()
        self.handles = List[Int]()
        self.words = List[Int]()
        self.flags = 0

    def has(self, bit: Int) -> Bool:
        return (self.flags & bit) != 0

    def mark(mut self, bit: Int, on: Bool):
        if on:
            self.flags |= bit
        else:
            self.flags &= ~bit

    def find(self, name: String) -> Int:
        """The entry index of `name`, or -1."""
        for i in range(len(self.names)):  # driver-loop: over the layer's few named resident arrays
            if self.names[i] == name:
                return i
        return -1

    def handle(self, name: String) -> Int:
        """`h[name][0]`, or 0 when the table has no such array (a live handle is >= 1)."""
        var at = self.find(name)
        if at < 0:
            return 0
        return self.handles[at]

    def remove(mut self, at: Int):
        """`h.pop(name)` of entry `at` (the caller freed its handle)."""
        _ = self.names.pop(at)
        _ = self.handles.pop(at)
        _ = self.words.pop(at)

    def add(mut self, name: String, handle: Int, count: Int):
        """`h[name] = (handle, count)` for a name the table does not hold (appended last, as a new dict key)."""
        self.names.append(name)
        self.handles.append(handle)
        self.words.append(count)

    def take_all(mut self) -> List[Int]:
        """Every handle in table order; the table emptied (`_Dev.free`: `h, self.h = self.h, {}`)."""
        var out = List[Int]()
        swap(out, self.handles)   # the field swapped with an empty list, never moved out of the record
        self.names = List[String]()
        self.words = List[Int]()
        return out^
