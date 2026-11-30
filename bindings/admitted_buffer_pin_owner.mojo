# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native owner inspection of `_AdmittedBufferPin` (smoke2-trees-neighbors,
2026-11-30), registered after finalize by every binding that registers the
pin type (bindings/admitted_input_unpack.mojo `register_admitted_buffer_pin`).

A fitted model keeps a zero-copy Array over a foreign exporter's memory
(`_typed_borrow_array`: NearestNeighbors(metric='tanimoto').fit(packed) keeps
the packed bytes); the Array's `_pin` slot holds this pin. set_params and every
other reset admit what they drop (bindings/native_owner_lifetime_door.mojo
`native_release_admit`), and refused the pin as Python-owned metadata (L40S
smoke of 79542eaaa0, test_fingerprint.py). Dropping the pin runs
PyBuffer_Release on the one exporter its Py_buffer holds (`exported[1]`), so
the inspector reports that exporter, and the reset admits it as it admits the
Array's `_store` (the same object). Kept out of the shared admission module so
only the registering bindings rebuild."""
from bindings.admitted_input_unpack import AdmittedBufferPin
from bindings.native_owner_registry_pack import borrowed_native_owner


def admitted_buffer_pin_pins(value: Int, index: Int) abi("C") -> Int:
    # Request -1: one retained owner (the exporter) while the Py_buffer is held,
    # none for an empty or released pin. Request 0: the exporter's address.
    if value == 0 or index < -1 or index >= 1:
        return -1
    try:
        var owner = borrowed_native_owner(value)
        var native = owner.downcast_value_ptr[AdmittedBufferPin[]]()
        var exporter = 0
        if native[].pin and native[].pin.value().acquired:
            exporter = native[].pin.value().exported[1]
        _ = owner
        if index == -1:
            return 1 if exporter != 0 else 0
        return exporter if exporter != 0 else -1
    except:
        return -1
