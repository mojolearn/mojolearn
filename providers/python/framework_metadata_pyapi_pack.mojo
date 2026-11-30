# SPDX-License-Identifier: Apache-2.0
# Filesystem and returned-parameter metadata for whole-model framework adapters.
# Framework package loading remains import-time setup. Public helpers enter this
# common native boundary without Python path/configuration callbacks.
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr, GILReleased
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_contains
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_json_door import native_path_exists, native_json_parse
from bindings.byte_checkpoint_io_unpack import ByteCheckpointIOError, byte_io_file_error
from bindings.byte_checkpoint_native_run import ByteCheckpointWriteFailure, byte_file_read
from bindings.py_cpython_table import cpython_table
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.optimizer_public_words_unpack import stash_python_error


#: The bound of the adapter manifest read (adapters.json is a few kilobytes).
comptime FRAMEWORK_MANIFEST_LIMIT = 1048576


# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1: `_framework_series`
# and the "series" operation read the Torch minor series for the C++ registration's ABI check, the only caller;
# code recoverable at 1c4c1c3b4b.
# Restore: ~/mojolearn-evidence/experiments-removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md).


def _directory(context: PythonObject) raises -> PythonObject:
    var bi = native_loaded_module("builtins")
    var state = context["cache"]
    if py_contains(state, "directory"):
        var saved = state["directory"]
        if py_type(saved) is not bi.str:
            raise Error("TypeError: adapter directory requires native string metadata")
        return saved
    if context["layout_error"] is not None:
        raise Error("ImportError: mojolearn: the framework adapters run on a GPU, and this install selected no GPU set ("
            + String(py=context["layout_error"]) + ")")
    var path = context["directory"]
    if not native_path_exists(path + PythonObject("/adapters.json")):
        raise Error("ImportError: mojolearn: this install carries no framework adapters for its GPU set (no adapters.json in "
            + String(py=path) + "). They ship in the mojolearn GPU wheels: reinstall mojolearn (on Linux: mojolearn-nvidia or mojolearn-amd).")
    py_setitem(state, "directory", path)
    return path


def _path(role: PythonObject, context: PythonObject) raises -> PythonObject:
    var bi = native_loaded_module("builtins")
    if py_type(role) is not bi.str:
        raise Error("TypeError: adapter role requires a native string")
    var files = context["files"]
    if not py_contains(files, role):
        var exception = py_call(bi.BaseException.__new__, bi.KeyError, role)
        ref cpy = Python().cpython()
        cpy.lib.get_function[NoneType]("PyErr_SetObject")(bi.KeyError._obj_ptr, exception._obj_ptr)
        var failure = stash_python_error()
        raise failure^
    var full = _directory(context) + PythonObject("/") + files[role]
    if not native_path_exists(full):
        raise Error("ImportError: mojolearn: the framework adapter file " + String(py=full) + " is missing; reinstall mojolearn")
    return full


def framework_metadata_operation(operation: PythonObject, args: PythonObject,
        context: PythonObject, mut io_error: ByteCheckpointIOError) raises -> PythonObject:
    var bi = native_loaded_module("builtins")
    if py_type(operation) is not bi.str or py_type(args) is not bi.tuple or py_type(context) is not bi.dict:
        raise Error("TypeError: framework metadata requires native descriptors")
    var op = String(py=operation)
    if op == "torch_capture":
        raise Error("TypeError: implicit Torch capture was removed; export the model first, then use mojolearn.import_model(path).run_torch(*inputs)")
    if op == "directory":
        return _directory(context)
    if op == "path":
        return _path(args[0], context)
    if op == "manifest":
        var cache = context["cache"]
        if py_contains(cache, "manifest"):
            return cache["manifest"]
        var path = _directory(context) + PythonObject("/adapters.json")
        # The typed bounded read (bindings/byte_checkpoint_native_run.mojo
        # `byte_file_read`), the GIL released; once per process (the cache
        # above). REMOVED: the Python `open` / `read` / `close` calls. A
        # manifest is a few kilobytes; the bound keeps the read one range.
        var target = String(py=path)
        var file_failure = ByteCheckpointWriteFailure()
        var data = List[UInt8](length=FRAMEWORK_MANIFEST_LIMIT + 1, fill=UInt8(0))
        var got = 0
        var py = Python()
        try:
            with GILReleased(py):
                got = byte_file_read(target, Int(data.unsafe_ptr()), FRAMEWORK_MANIFEST_LIMIT + 1, file_failure)
        except error:
            if file_failure.number != 0:
                byte_io_file_error(io_error, bi.OSError, file_failure.number, file_failure.operation,
                                   file_failure.path, file_failure.second)
            raise error
        if got > FRAMEWORK_MANIFEST_LIMIT:
            raise Error("ImportError: mojolearn: " + target + " exceeds the adapter manifest bound; reinstall mojolearn")
        var raw_ptr = cpython_table()[].PyBytes_FromStringAndSize(Int(data.unsafe_ptr()), got)
        _ = len(data)  # the bytes read stay alive through the copy above
        if not raw_ptr:
            var problem = stash_python_error()
            raise problem^
        var raw = PythonObject(from_owned=raw_ptr)
        var doc = native_json_parse(raw)
        if (py_type(doc) is not bi.dict or not Bool(py=py_get(doc, "schema") == context["schema"])
                or not Bool(py=py_get(doc, "abi") == context["abi"])):
            raise Error("ImportError: mojolearn: " + String(py=path)
                + " is not a mojolearn.adapters.v1 manifest of adapter ABI 1; reinstall mojolearn")
        py_setitem(cache, "manifest", doc)
        return doc
    if op == "parameters":
        if py_type(args[0]) is not bi.dict:
            raise Error("TypeError: MAX parameters require native keyword dictionary storage")
        var keys = py_call(bi.list, args[0])
        for i in range(len(keys)):  # driver-loop: over native keyword metadata, values remain owned opaque references
            if py_type(keys[i]) is not bi.str:
                raise Error("TypeError: MAX parameter names require native strings")
        var result = py_call(bi.dict, args[0])
        py_setitem(result, "library", _path(PythonObject("native"), context))
        return result
    if op == "custom_extensions":
        var path = _path(PythonObject("max"), context)
        var layout = context["path_layout"]
        var result = native_storage_allocate(layout["class"])
        # pathlib output is passive metadata. The connected native member
        # descriptor writes its raw path storage without Path.__init__ or
        # __fspath__; caller-side graph construction consumes the completed path.
        if Bool(py=layout["raw_paths"]):
            _ = py_call(layout["set_raw"], result, Python.list(path))
        else:
            # Python 3.11 PosixPath stores parsed absolute components; the
            # installed adapter directory is an absolute path selected at setup.
            var parts = py_call(path.split, "/")
            var normalized = Python.list("/")
            for i in range(len(parts)):  # driver-loop: over absolute artifact path components
                if len(parts[i]) != 0 and String(py=parts[i]) != ".":
                    _ = py_call(normalized.append, parts[i])
            _ = py_call(layout["set_drive"], result, PythonObject(""))
            _ = py_call(layout["set_root"], result, PythonObject("/"))
            _ = py_call(layout["set_parts"], result, normalized)
        return Python.list(result)
    raise Error("ValueError: unknown framework metadata operation " + op)
