# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two Python-side ends of an image's identity record (core/image_identity.mojo; lane IDR, wave 6).

PUBLISH: `image_identity_register`, the one line at the end of each asked image's module body (its entry binding,
bindings/_mojolearn_*.mojo): `return image_identity_register(<builder>.finalize(), <record>)`. It pins the finished
module object for the process and publishes the record under its address.

READ: `image_identity_of`, in a door's UNPACK: the record of the module object the door holds, found by that
object's address, with no attribute read and no call into the module."""
from std.python import PythonObject
from core.image_identity import ImageIdentity, image_identity_publish, image_identity_read


def image_identity_register(module: PythonObject, var record: ImageIdentity) raises -> PythonObject:
    """Publish `record` for the finished `module` and return `module` (module init, once). The registry keeps one
    strong reference to the module for the process (never released: a loaded extension module is never unloaded),
    so its address cannot be reused while the record exists."""
    var pin = module  # one more reference, given up below and never released
    record.module = Int(module._obj_ptr)
    _ = pin^.steal_data()
    image_identity_publish(record^)
    return module


def image_identity_of(module: PythonObject, mut record: ImageIdentity) -> Bool:
    """Copy the record `module` published into `record`; False when it published none (a namespace, a module
    object that did not register, an image built before the record): the caller then takes its old path."""
    return image_identity_read(Int(module._obj_ptr), record)
