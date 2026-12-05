# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""An image's identity record found from one of its compiled entries (lane AIDR, wave 6; core/image_identity.mojo).

Some doors hold no module object, only an entry table their Python connection built at import (a dict of the
image's compiled functions, e.g. python/mojolearn/_native_trees_bridge.py `_entries`). Every compiled function
of an image carries that image's module as its `self` (PyCFunction_GetSelf, borrowed), and the module is the
object the image registered, so the record is found by that address. Anything that is not a compiled function
(a Python callable put in the table) has no owner here: the reader then misses and the door asks by name, as
before. Kept apart from bindings/image_identity_pack.mojo so the 34 registering entry bindings do not take the
CPython table into their import closure."""
from std.python import PythonObject
from bindings.py_cpython_table import cpython_table
from core.image_identity import image_identity_mode, image_identity_words


def image_identity_entry_owner(entry: PythonObject) -> Int:
    """The address of the module that owns compiled function `entry`, or 0 (anything else; the CPython error a
    non-function raises is cleared). One C call, no allocation."""
    try:
        var table = cpython_table()
        var owner = table[].PyCFunction_GetSelf(entry._obj_ptr)
        if not owner:
            if table[].PyErr_Occurred():
                table[].PyErr_Clear()
            return 0
        return Int(owner)
    except:
        return 0


def image_identity_entry_mode(entry: PythonObject, stem: String) -> Int:
    """What `<stem>_numeric_mode` of the image owning compiled function `entry` answers, from its record, with no
    allocation; -1 when `entry` has no registered owner or the record does not answer `stem`."""
    return image_identity_mode(image_identity_entry_owner(entry), stem)


def image_identity_entry_words(entry: PythonObject, stem: String, mut vendor: String, mut mode: Int) -> Bool:
    """What `<stem>_vendor` / `<stem>_numeric_mode` of the image owning compiled function `entry` answer, from
    its record; False (both left as they were) when it has no registered owner or the record does not answer."""
    return image_identity_words(image_identity_entry_owner(entry), stem, vendor, mode)
