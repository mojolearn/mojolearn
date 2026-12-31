# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RESULT FIELD THE LIBRARY ALLOCATES IN DEVICE MEMORY (core/result_array.mojo RESULT_LAYOUT_DEVICE): the one owner,
its free and its field, for a Program's run on device arrays (autograd/program_device_execution.mojo, where lane w683
wrote the first three; moved here unchanged by lane w880) and for a function whose entry answers where its lent input
lies (the schema's "device_read"; x_fft/fn_entry.mojo).

THE OWNER is one heap block holding an OWNING DeviceBuffer on the caller's context. `device_result_field` hands it to
the RESULT with `device_result_free` as its callback; the RESULT's last holder calls it once (core/result_store.mojo
`result_drop`: mojolearn_result_free, or the last DLPack export's deleter, on any thread). A run that raises before a
RESULT took the owner frees it itself; a function's entry holds it as a `DeviceAnswer`, which does.

CARE: once per output of a call that answers on the device; nothing for any other call. The one state is the process's count
of the answers alive (core/resident_upload_count.mojo RUC_DEVICE_ANSWERS), one for every binary; the free callback a field
carries is this binary's own copy, so a second binary compiling this file frees what it allocated."""
from std.memory.alloc import unsafe_alloc
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_route import VENDOR_HIP, VENDOR_METAL
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.member_route_rule import MEMBER_ROUTE_VENDOR
from core.resident_upload_count import device_answers_note
from core.result_array import ResultArray, result_device_field

comptime _OwnedBytes = DeviceBuffer[DType.uint8]
comptime _OwnedPtr = MutPointer[_OwnedBytes, MutUntrackedOrigin]
#: DLPack's device type of this library's memory: kDLCUDA 2, kDLROCM 10, kDLMetal 8 (a Metal field stays in the library:
#: no caller can give a Metal array, so only a Session's function node makes one, and it exports none)
comptime _DL_DEVICE = 10 if MEMBER_ROUTE_VENDOR == VENDOR_HIP else (8 if MEMBER_ROUTE_VENDOR == VENDOR_METAL else 2)


def device_result_free(owner: Int) abi("C") -> NoneType:
    """The owning DeviceBuffer in the heap block at `owner` destroyed (its device words freed) and the block freed, once,
    under the device-work lock (a deleter may run on any thread). Never raises; 0 does nothing."""
    if owner == 0:
        return None
    var hold = DeviceWorkHold(device_work_entry_root0())
    var p = _OwnedPtr(unsafe_from_address=owner)
    p.unsafe_deinit_pointee()
    p.unsafe_free()
    device_answers_note(-1)
    hold.give()
    return None


def _free_word() -> Int:
    """The address of `device_result_free` as the word a device field's header keeps."""
    var callback: def(Int) thin abi("C") -> NoneType = device_result_free
    var code = Pointer(to=callback).unsafe_bitcast[Int]()[]
    _ = callback
    return code


def device_result_owner(ctx: DeviceContext, nbytes: Int, mut address: Int) raises -> Int:
    """`nbytes` owning device bytes on `ctx` (at least one), held in a new heap block: the block's address (the owner
    `device_result_free` takes); `address`: the device address. The one body of the allocation."""
    var buf = ctx.enqueue_create_buffer[DType.uint8](max(nbytes, 1))
    address = Int(buf.unsafe_ptr())
    var block = unsafe_alloc[_OwnedBytes](1)
    block.unsafe_write(buf^)
    device_answers_note(1)
    return Int(block)


def device_result_alloc(ctx: DeviceContext, nbytes: Int, mut owners: List[Int]) raises -> Int:
    """`device_result_owner` with the owner appended to `owners`; answers the device address."""
    var address = 0
    owners.append(device_result_owner(ctx, nbytes, address))
    return address


struct DeviceAnswer(Movable):
    """The device words of one answer while a function's entry fills them (lane w880): made on the entry's context,
    written by its last launch at `address`, handed to the RESULT by `field`. An entry that raises before that frees
    them by dropping this value, after the queue that may still write them drained."""
    var ctx: DeviceContext
    var address: Int
    var _owner: Int

    def __init__(out self, ctx: DeviceContext, nbytes: Int) raises:
        # (lane w898: the owner straight from the allocation; a list of one was made and dropped here per answer)
        var address = 0
        var owner = device_result_owner(ctx, nbytes, address)
        self.address = address
        self.ctx = ctx.copy()
        self._owner = owner

    def field(mut self, var name: String, dtype: Int, shape: List[Int]) -> ResultArray:
        """The RESULT field over the words, which it owns from here on. The entry's queue has drained and the float
        words are published (core/device_nan_words.mojo)."""
        var owner = self._owner
        self._owner = 0
        return device_result_field(name^, dtype, shape, self.address, owner)

    def release(mut self):
        """The words freed now, with no wait, for a run that only passed them on and whose queue has drained (lane w898:
        core/device_lent.mojo `LentAnswers.release`, which lane w889's `DeviceAnswers.release` was)."""
        var owner = self._owner
        self._owner = 0
        device_result_free(owner)

    def __deinit__(deinit self):
        if self._owner != 0:
            try:
                self.ctx.synchronize()
            except:
                pass
            device_result_free(self._owner)


def device_result_field(var name: String, dtype: Int, shape: List[Int], address: Int, owner: Int) -> ResultArray:
    """The RESULT field `name` over the device words at `address` that `owner` holds (`device_result_alloc`), on this
    library's device 0, freed with the RESULT's last holder. The words are complete and published when it is made."""
    return result_device_field(name^, dtype, shape, address, _DL_DEVICE, 0, owner, _free_word())
