# SPDX-License-Identifier: Apache-2.0
"""KMeans' pickle state (`__getstate__` / `__setstate__`): the model's
fields without `_resident_holder`, restored with it None.
TOMBSTONE: `KMeansResidentOwner` (the old door's resident-center owner keyed by
the frozen centers' identity) and its prepare / match / handle / pins functions
deleted 2026-12-04 by lane typed-core-L4: the public adapter's member state
keeps the resident centers (core/kmeans_member.mojo); code recoverable at
f2ed0dbf1e."""
from std.python import Python, PythonObject
from std.python._cpython import ExternalFunction, PyObjectPtr
from core.shared_slot import SharedSlot
from bindings.py_cpython_table import cpython_table
from bindings.py_balanced import py_fields, py_contains, py_setitem, py_type
from bindings.native_loaded_module_door import native_loaded_module
from bindings.optimizer_public_words_unpack import stash_python_error
from bindings.cluster_keys_unpack import cluster_keys

comptime _KMeansDictDel = ExternalFunction[
    "PyDict_DelItem", def(PyObjectPtr, PyObjectPtr) thin abi("C") -> Int32]
comptime _KMeansDictUpdate = ExternalFunction[
    "PyDict_Update", def(PyObjectPtr, PyObjectPtr) thin abi("C") -> Int32]


struct KMeansStateApi(Defaultable, Movable):
    var delete: _KMeansDictDel.type
    var update: _KMeansDictUpdate.type

    def __init__(out self):
        ref cpy = Python().cpython()
        self.delete = _KMeansDictDel.load(cpy.lib.borrow())
        self.update = _KMeansDictUpdate.load(cpy.lib.borrow())


comptime KMEANS_STATE_API = SharedSlot[KMeansStateApi, "MojolearnKMeansStateApiV1"]


def kmeans_owner_getstate(model: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var raw = cpython_table()[].PyDict_Copy(fields._obj_ptr)
    if not raw:
        var failure = stash_python_error()
        raise failure^
    var state = PythonObject(from_owned=raw)
    var key = PythonObject("_resident_holder")
    if py_contains(state, key):
        if KMEANS_STATE_API.get_or_create_ptr()[].delete(state._obj_ptr, key._obj_ptr) != 0:
            var failure = stash_python_error()
            raise failure^
    return state


def kmeans_owner_setstate(model: PythonObject, state: PythonObject) raises:
    var builtins = native_loaded_module("builtins")
    if py_type(state) is not builtins.dict:
        raise Error("TypeError: KMeans serialized state requires a native dictionary")
    var position = List[Int](length=1, fill=0)
    var pair = List[PyObjectPtr](length=2, fill=PyObjectPtr())
    while cpython_table()[].PyDict_Next(state._obj_ptr, Int(position.unsafe_ptr()),
            Int(pair.unsafe_ptr()), Int(pair.unsafe_ptr() + 1)):  # driver-loop: serialized model fields
        var key = PythonObject(from_borrowed=pair[0])
        if py_type(key) is not builtins.str:
            raise Error("TypeError: KMeans serialized state requires exact string field names")
    _ = position
    _ = pair
    var fields = py_fields(model)
    if KMEANS_STATE_API.get_or_create_ptr()[].update(fields._obj_ptr, state._obj_ptr) != 0:
        var failure = stash_python_error()
        raise failure^
    var nk = cluster_keys()
    py_setitem(fields, nk[].k__resident_holder, PythonObject(None))
