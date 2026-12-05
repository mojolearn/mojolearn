# SPDX-License-Identifier: Apache-2.0
"""PACK of a CausalLM decode state's layer buffers (lane LMS, wave 6, part 1
of the state design of ~/mojolearn-evidence/briefs-20261204/w6-audit-LM1-RESULT.md
"Item 3"): each buffer's words are allocated natively, zero-filled, ONE
allocation per buffer, and published as the public `k_cache` / `v_cache` /
`conv_window` / `h` / ... Array: a read-write VIEW of those words pinned by
their native owner (`CausalStateBuffer`).

Before: `generation_array(dims)`, an Array over a zero-filled array.array
store (one PyMem_Malloc block per buffer). Now: one PyMem_Malloc block per
buffer held by a `CausalStateBuffer`, zero-filled, and the Array is the view
form every member view publisher writes (`_store` None, a raw `_mv`, `_pin`
the owner; bindings/generation_buffers_door.mojo `generation_array_view`).
Same sizes, same zero bytes, same shape, strides, dtype, order and
writability; the same allocator (the interpreter's PyMem, which the
array.array store used), so the same block alignment.

WHY A PER-BUFFER OWNER, NOT `CausalStateOwner` ITSELF (bindings/
member_held_view_door.mojo THE CYCLE RULE): a public view pins its owner and
a native owner has no GC traversal. `CausalStateOwner` holds the public layer
state objects (its generation check, `originals`) and the captured buffer
Arrays (`pins`), and the state's prepared capture records hold the public
buffers too; every one of those holds a view. Views pinning
`CausalStateOwner` would make a cycle that is never collected. A
`CausalStateBuffer` holds no Python object at all, so nothing it pins can
lead back to it. One owner PER BUFFER keeps each buffer's lifetime exactly
the old array.array store's: a user who keeps one buffer of a dropped or
reset state keeps that buffer only, as before.

Lifetime: CPython reference counts, as before. The owner lives while any
Array over its words lives (the public buffer, a capture snapshot whose
`_pin` is copied, a `keys()` view, an ndarray carrier); `__del__` frees the
block once (GIL held, tp_dealloc). `reset_state`, a collected stream and a
dropped state free what they freed before (the buffers die with their layer
state objects), once.

Registration: the type is registered ONCE, by the image that registers
`CausalStateOwner` (bindings/_mojolearn_tokenizer_host.mojo), and entered in
the native owner registry with no pins (`native_owner_no_pins`: it holds
native words only), which is what the shared view readers require of a view
publisher: bindings/native_array_snapshot_door.mojo (every capture of a
state buffer), bindings/native_array_view_pack.mojo (a NumPy read of it),
bindings/native_owner_lifetime_door.mojo (the release walk). The block is
taken and given back through the interpreter's own PyMem functions
(bindings/py_cpython_table.mojo), so it does not matter which image runs the
allocation (the runtime neural host) and which runs `__del__` (the
registering image).

SERIAL BY NATURE: one allocation per state buffer, once per state allocation.
"""
from std.python import PythonObject
from std.memory import unsafe_memset_zero
from bindings.py_cpython_table import cpython_table
from bindings.admitted_input_unpack import admitted_raw_view
from bindings.generation_buffers_door import generation_array_view
from core.generation_buffers_impl import generation_array_layout
from core.hostptr import f32_ptr


struct CausalStateBuffer(Movable, Writable):
    """The words of one CausalLM state buffer: one PyMem block of `nbytes`
    bytes at `address` (0: nothing held). Holds no Python object."""

    var address: Int
    var nbytes: Int

    def __init__(out self, address: Int, nbytes: Int):
        self.address = address
        self.nbytes = nbytes

    def __del__(deinit self):
        # tp_dealloc holds the GIL; PyMem_Free requires it. Never raises (the
        # table was filled by the allocation that made this owner).
        if self.address != 0:
            try:
                cpython_table()[].PyMem_Free(self.address)
            except:
                pass

    def write_to(self, mut writer: Some[Writer]):
        writer.write("CausalStateBuffer(nbytes=", self.nbytes, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


def causal_state_buffer(dims: List[Int]) raises -> PythonObject:
    """A new ZERO-FILLED float32 C-order state buffer of `dims`: the public
    Array is a view of one native block its `CausalStateBuffer` owns (the
    replacement of `generation_array(dims)` for a CausalLM layer state
    buffer). GIL held (state allocation)."""
    var strides = List[Int]()
    var count = generation_array_layout(dims, 4, strides)
    var nbytes = count * 4
    # At least one byte, so an empty buffer still has a block of its own (the
    # view of it reads nothing).
    var address = cpython_table()[].PyMem_Malloc(nbytes if nbytes > 0 else 1)
    if address == 0:
        raise Error("MemoryError: native array of " + String(count) + " items could not be allocated")
    # The owner takes the block before anything else can raise: from here on
    # its `__del__` frees it, kept or not.
    var owner = PythonObject(alloc=CausalStateBuffer(address, nbytes))
    if nbytes > 0:
        unsafe_memset_zero(f32_ptr(address), count)
    var view = admitted_raw_view(address, nbytes, False, "<f4")
    return generation_array_view(dims, address, view, owner)
