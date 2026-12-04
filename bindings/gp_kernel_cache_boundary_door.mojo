# SPDX-License-Identifier: Apache-2.0
"""Prepared GP kernel cache: native metadata and public identity/lifetime pins."""
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_type
from bindings.gp_mapping_boundary_unpack import gp_mapping_snapshot

@fieldwise_init
struct GPKernelKeyItem(Movable):
    # Counts were boxed key entries. Stored objects remain pins because their
    # identity is part of the supported mutable Python kernel interface.
    var is_count: Bool
    var count: Int
    var pin: PythonObject


struct GPKernelKey(Movable):
    var items: List[GPKernelKeyItem]

    def __init__(out self):
        self.items = List[GPKernelKeyItem]()

    def pin(mut self, value: PythonObject):
        self.items.append(GPKernelKeyItem(False, 0, value))

    def count(mut self, value: Int):
        self.items.append(GPKernelKeyItem(True, value, PythonObject(None)))

    def same(self, other: Self) raises -> Bool:
        if len(self.items) != len(other.items):
            return False
        var integer = builtin_types()[].t_int
        for i in range(len(self.items)):  # driver-loop: native key metadata, never numeric tensor contents
            if self.items[i].is_count != other.items[i].is_count:
                return False
            if self.items[i].is_count:
                if self.items[i].count != other.items[i].count:
                    return False
            else:
                var left = self.items[i].pin
                var right = other.items[i].pin
                if left is right:
                    continue
                # Preserve the old key's exact builtin integer value rule,
                # including arbitrary-size ints. Neither operand has hooks.
                if py_type(left) is integer and py_type(right) is integer and Bool(py=(left == right)):
                    continue
                return False
        return True


def _gp_key_value(mut key: GPKernelKey, value: PythonObject, depth: Int) raises:
    key.pin(value)
    if depth >= 4 or value is None:
        return
    var b = builtin_types()
    var cls = py_type(value)
    if cls is b[].t_list or cls is b[].t_tuple:
        key.count(len(value))
        for i in range(len(value)):  # driver-loop: admitted public kernel container identities
            _gp_key_value(key, value[i], depth + 1)
    elif cls is b[].t_dict:
        var items = gp_mapping_snapshot(value)
        key.count(len(items.keys))
        for i in range(len(items.keys)):  # driver-loop: public mapping identities in original insertion order
            key.pin(items.keys[i])
            _gp_key_value(key, items.values[i], depth + 1)
    elif not (cls is b[].t_bool or cls is b[].t_int or cls is b[].t_float or cls is b[].t_str or cls is b[].t_bytes):
        key.pin(cls)


def gp_key_fields(mut key: GPKernelKey, fields: PythonObject, skip: List[String]) raises:
    # Shared admitted field capture for packed kernels and fitted GP state.
    # Preserve insertion order, the depth-four value walk and skipped-name rule.
    var bt = builtin_types()
    var items = gp_mapping_snapshot(fields)
    var count = 0
    for i in range(len(items.keys)):  # driver-loop: captured public field metadata
        var name = items.keys[i]
        if py_type(name) is bt[].t_str:
            var text = String(name)
            var skipped = False
            for j in range(len(skip)):  # small-loop(call-written field names)
                if skip[j] == text:
                    skipped = True
                    break
            if skipped:
                continue
        key.pin(name)
        _gp_key_value(key, items.values[i], 0)
        count += 1
    key.count(count)


# The prepared-kernel cache of the GP doors (`_gp_key`, `_gp_content`, `GPPreparedKernel`,
# `gp_packed_kernel_reused`, GP_KERNEL_PACK_SLOT, GP_KERNEL_CLASS_SLOT) deleted (lane typed-core-L2, wave 5): its
# only caller, `gp_kernel_arrays_reused` of the GaussianProcessClassifier door's queries, went with the GP member
# conversion of wave 4f (the member packs the fitted kernel once per state); recoverable at the parent of the
# commit that removed it. `GPKernelKey` / `gp_key_fields` stay (bindings/gp_svm_gp_state_door.mojo).
