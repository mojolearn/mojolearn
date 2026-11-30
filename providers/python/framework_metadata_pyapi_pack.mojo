# SPDX-License-Identifier: Apache-2.0
# The native refusal of the retired implicit Torch graph capture
# (python/mojolearn/adapters/_torch_compile.py). The three-word operation form of
# ops_import_model routes here.
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1: `_framework_series`
# and the "series" operation read the Torch minor series for the C++ registration's ABI check, the only caller;
# code recoverable at 1c4c1c3b4b.
# Restore: ~/mojolearn-evidence/experiments-removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md).
# TOMBSTONE: mojolearn_train (removed API: the MAX operations mojolearn_train / mojolearn_train_resume) deleted
# 2026-11-30 by lane torch-op-retire-1: the shipped-adapter metadata operations directory, path, manifest,
# parameters and custom_extensions (and FRAMEWORK_MANIFEST_LIMIT) served only python/mojolearn/adapters/_shipped.py
# for the MAX adapter; code recoverable at 6a373929e3.
# Restore: ~/mojolearn-evidence/experiments-removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).
from std.python import PythonObject
from bindings.py_balanced import py_type
from bindings.native_loaded_module_door import native_loaded_module
from bindings.byte_checkpoint_io_unpack import ByteCheckpointIOError


def framework_metadata_operation(operation: PythonObject, args: PythonObject,
        context: PythonObject, mut io_error: ByteCheckpointIOError) raises -> PythonObject:
    var bi = native_loaded_module("builtins")
    if py_type(operation) is not bi.str or py_type(args) is not bi.tuple or py_type(context) is not bi.dict:
        raise Error("TypeError: framework metadata requires native descriptors")
    var op = String(py=operation)
    if op == "torch_capture":
        raise Error("TypeError: implicit Torch capture was removed; export the model first, then use mojolearn.import_model(path).run_torch(*inputs)")
    raise Error("ValueError: unknown framework metadata operation " + op)
