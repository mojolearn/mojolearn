# SPDX-License-Identifier: Apache-2.0
"""training/seam_byte_host.mojo IN A SPLIT BUILD (lane w57-trainer, 2026-12-13; staged over it by
tools/ops/capi_split.py, overlay "training/seam_byte_host.mojo", for the front and every unit): the same name, one call
of the neural stack unit (capi/split/unit_nnrt.mojo answers SEAM_NNRT_ENTRY with the code address of its own
`byte_host_lists_v1`, as it answers every route entry). Once per LanguageModelInference construction (the single
form's note): the state keeps the entry, so no inference call asks again. Imports no family or stack module; the entry
points into the stack unit's code, which is never closed."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_NNRT
from core.seam_ids_nnrt import SEAM_NNRT_ENTRY, NNRT_ENTRY_BYTE_LM_HOST_LISTS


def byte_host_lists_entry() raises -> NativeDescriptorCall:
    var word = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=word))]
    var ints: List[Int] = [NNRT_ENTRY_BYTE_LM_HOST_LISTS]
    _ = split_unit_seam(SPLIT_UNIT_NNRT, SEAM_NNRT_ENTRY, addresses, ints^)
    if word == 0:
        raise Error("RuntimeError: mojolearn core: the neural stack unit has no host byte-LM entry")
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry
