# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two Python-side ends of an image's identity record (core/image_identity.mojo; lane IDR, wave 6).

PUBLISH: `image_identity_register`, the one line at the end of each asked image's module body (its entry binding,
bindings/_mojolearn_*.mojo): `return image_identity_register(<builder>.finalize(), <record>)`. It pins the finished
module object for the process and publishes the record under its address.

READ: `image_identity_of`, in a door's UNPACK: the record of the module object the door holds, found by that
object's address, with no attribute read and no call into the module."""
from std.python import PythonObject
from core.image_identity import ImageIdentity, image_identity_publish, image_identity_read, image_identity_words, image_identity_mode


def image_identity_register(module: PythonObject, var record: ImageIdentity) raises -> PythonObject:
    """Publish `record` for the finished `module` and return `module` (module init, once). The registry keeps one
    strong reference to the module for the process (never released: a loaded extension module is never unloaded),
    so its address cannot be reused while the record exists."""
    # One more reference, never released: `PythonObject(copy=...)` then `steal_data()` is the tree's compiled form
    # (bindings/apple_fast_bf16_public_door.mojo `_normalized_keywords`); lane AIDR replaced an implicit copy of a
    # borrowed argument followed by a move-out (`var pin = module`, `pin^.steal_data()`) that nothing compiled.
    var pin = PythonObject(copy=module)
    record.module = Int(module._obj_ptr)
    _ = pin.steal_data()
    image_identity_publish(record^)
    return module


def image_identity_words_of(module: PythonObject, stem: String, mut vendor: String, mut mode: Int) -> Bool:
    """What `module`'s `<stem>_vendor` / `<stem>_numeric_mode` answer, from its record (no record copy); False
    when it published none or its record does not answer `stem`: the caller then asks by name, as before."""
    return image_identity_words(Int(module._obj_ptr), stem, vendor, mode)


def image_identity_mode_of(module: PythonObject, stem: String) -> Int:
    """What `module`'s `<stem>_numeric_mode` answers, from its record with no allocation; -1 when it published
    none or its record does not answer `stem` (the caller then asks by name, as before)."""
    return image_identity_mode(Int(module._obj_ptr), stem)


def image_identity_of(module: PythonObject, mut record: ImageIdentity) -> Bool:
    """Copy the record `module` published into `record`; False when it published none (a namespace, a module
    object that did not register, an image built before the record): the caller then takes its old path."""
    return image_identity_read(Int(module._obj_ptr), record)
