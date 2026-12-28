# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`models.verify_catalog_entry` IN CORE (lane lm3b, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.7, 14 row LM3): the
check of an exported catalog model on its explicit check inputs (bindings/mojolearn/models/_catalog.py :28,
bindings/model_catalog_native_door.mojo `_catalog_verify` :229-318), written against the ONNX import and the imported
program as docs/plans/C_LIBRARY_NN_SURFACE.md 2.1 defines them (lane NN2b's `import_model`, lane NN1's
`ImportedProgram`: the core import autograd/import_lower.mojo `onnx_import_bytes` into an inference session of this
library's column, and the program's replay autograd/program_entries.mojo), with no Python object.

THE ENTRY: table `mojolearn.models.catalog.v1` (core/function_rows_lm3.mojo), one operation:
  addresses  0 the report's output (JSON text; int 0 its capacity), 1 the name's UTF-8 (int 1 its bytes), 2 the source
             path's UTF-8 (int 2 its bytes; address 0: None), 3 the ARRAY LIST of the inputs (core/function_call.mojo's
             table: count, then per item address, cols, dtype, shape block; address 0: None)
  result     the report's byte count
`numeric_mode` is the reader's "mode" parameter (None or this library's own: an identical library answers 'fast' with
its identical kernels, the one mode rule); `device` the reader's "device" parameter (None or this library's column);
`cache` is accepted for call compatibility, as Python's.

THE STEPS, in the door's order and words: the catalog record by name (the catalog's bytes in core,
transformer/model_catalog_data.mojo), its status, the source and the inputs required, every input captured once
(float32, int32 or int64; their bytes hashed in order: the first 16 hex digits are the input digest) and compared with
the record's check input digest, the artifact's SHA-256 compared with the record's (an ONNX entry: the converted
artifact's hash when recorded, else the source's), the model imported (the import's refusals in the door's words), run
once on the inputs (the run's milliseconds), its outputs hashed in declared order (the output digest), the recorded
digest of this version and mode (its first value) compared: match true / false, or null when none is recorded.

A GraphIR source (lane NN1's state 62.3 that importers.onnx.read makes; lane nn2b2): int 3 its C handle; the file it
read is the artifact (its hash), and the import lowers the read graph (`onnx_import` over the reader's buffers).

Cost (AGENTS.md "Care"): once per call: the catalog parsed, the artifact read once (its hash and its import are of the
same bytes; a GraphIR's bytes are the ones it holds, no file read), each input hashed once and handed to the program by
view (no copy for a float32 C-order input), the outputs hashed once. The import and the replay are the session's own
(parallel inside); the steps are serial by nature (one model).
"""
from std.time import perf_counter_ns
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_STRING, JSON_ARRAY, JSON_OBJECT, json_parse, json_member, json_count, json_item,
    json_write, json_add_object, json_add_array, json_add_string, json_add_null, json_add_bool, json_add_float,
    json_add_number, json_push, json_put, json_number_int,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_used import member_used_mode_name, member_used_vendor_name
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.sha256 import Sha256, sha256_hex, sha256_hex_addr
from core.cast_in import CastIn, CAST_KIND_FLOAT, CAST_KIND_SIGNED
from core.fn_entry_kit import fn_text
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from autograd.rankn import ShapeN
from autograd.ops_api import ops_session_open, ops_session_close, OPS_HOST, OPS_DEVICE
from autograd.import_lower import OnnxImport, onnx_import_bytes, onnx_import
from autograd.import_reader import BUF_MODEL, onnx_buffers, onnx_file_bytes, onnx_graph
from autograd.import_refusal import import_refusal
from autograd.session_import_states import session_member_graph_info
from autograd.autograd_program_run import imported_input_shape, imported_ranks
from autograd.program import same_shape, shape_text
from autograd.program_io import ProgramInput
from autograd.program_entries import program_execute_prepare, program_execute_run
from core.package_models import package_model_path  # lane w620c: a packaged catalog model by its name
from transformer.model_catalog_data import MODEL_CATALOG_JSON, MODEL_CATALOG_SCHEMA

# the table's words: moved unchanged to the leaf transformer/hf_catalog_words.mojo (sub-lane split-stack-nn: the route
# row names them without compiling this verifier)
from transformer.hf_catalog_words import (
    HF_CATALOG_ABI, HF_CATALOG_OPERATIONS, HF_CATALOG_OPERATION_COUNT, HF_CATALOG_ADDRESSES, HF_CATALOG_INTS,
    HF_CATALOG_FLOATS,
)
#: The ARRAY LIST's words per item (core/function_call.mojo's table, as training/fn_entry_nn2b.mojo reads it).
comptime _LIST_WORDS = 4
#: The member dtype codes the catalog takes (core/member_abi.mojo MEMBER_F32 / _I32 / _I64).
comptime _F32 = 0
comptime _I32 = 2
comptime _I64 = 3

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


struct CatalogInput(Copyable, Movable):
    """One check input as the call lends it: its address, its dtype code and its dimensions."""
    var address: Int
    var dtype: Int
    var dims: List[Int]

    def __init__(out self, address: Int, dtype: Int, var dims: List[Int]):
        self.address = address
        self.dtype = dtype
        self.dims = dims^

    def count(self) -> Int:
        var n = 1
        for k in range(len(self.dims)):  # small-loop(the input's axes: at most 8)
            n *= self.dims[k]
        return n


def _inputs(at: Int) raises -> List[CatalogInput]:
    """The ARRAY LIST at `at` (0: None), in the caller's order."""
    var out = List[CatalogInput]()
    if at == 0:
        return out^
    var t = _IntP(unsafe_from_address=at)
    var count = t[unsafe_offset=0]
    for i in range(count):  # driver-loop: over the caller's check inputs (once per call)
        var w = 1 + i * _LIST_WORDS
        var dims = List[Int]()
        var shape_at = t[unsafe_offset=w + 3]
        if shape_at != 0:
            var sb = _IntP(unsafe_from_address=shape_at)
            var rank = sb[unsafe_offset=0]
            if rank < 0 or rank > 8:
                raise Error("RuntimeError: mojolearn core: a check input has rank " + String(rank))
            for k in range(rank):  # small-loop(the input's axes: at most 8)
                dims.append(sb[unsafe_offset=1 + k])
        out.append(CatalogInput(t[unsafe_offset=w], t[unsafe_offset=w + 2] & 255, dims^))
    return out^


def _string_bytes(s: String) -> List[UInt8]:
    var view = s.as_bytes()
    var out = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(the bytes of one short text)
        out.append(view[i])
    return out^


def _catalog_entry(name: String, mut doc: JsonDoc) raises -> Int:
    """`_catalog_entry` (:75-88): the record named `name` (the door's KeyError words list the models)."""
    var root = json_parse(doc, _string_bytes(String(MODEL_CATALOG_JSON)))
    var schema = json_member(doc, root, "schema")
    if schema < 0 or doc.text[schema] != MODEL_CATALOG_SCHEMA:
        raise Error("RuntimeError: the model catalog has an unsupported schema")
    var models = json_member(doc, root, "models")
    var names = String()
    var n = json_count(doc, models) if models >= 0 else 0
    for i in range(n):  # driver-loop: over the catalog's records (once per call)
        var entry = json_item(doc, models, i)
        var current = json_member(doc, entry, "name")
        var text = doc.text[current] if current >= 0 and doc.kind[current] == JSON_STRING else String("?")
        if text == name:
            return entry
        if names.byte_length() > 0:
            names += ", "
        names += text
    raise Error("KeyError: no model " + name + " in the catalog (models: " + (names if n > 0 else String("none")) + ")")


def _text_at(doc: JsonDoc, obj: Int, key: String) -> String:
    var node = json_member(doc, obj, key) if obj >= 0 and doc.kind[obj] == JSON_OBJECT else -1
    if node < 0 or doc.kind[node] != JSON_STRING:
        return String()
    return doc.text[node].copy()


def _hex16(full: String) -> String:
    return String(full[byte = 0 : 16])


def _import_shapes(doc: JsonDoc, check: Int, mut names: List[String], mut flat: List[Int]) raises:
    """The record's `import_shapes` (`_shape_words`: {name: dims} or [[name, dims]], or null): the names and the
    flattened (rank, dims ...) words the import takes."""
    var node = json_member(doc, check, "import_shapes")
    if node < 0 or doc.kind[node] == JSON_NULL:
        return
    if doc.kind[node] == JSON_OBJECT:
        for k in range(json_count(doc, node)):  # small-loop(the record's named input shapes)
            names.append(doc.names[node][k].copy())
            var dims = json_item(doc, node, k)
            flat.append(json_count(doc, dims))
            for j in range(json_count(doc, dims)):  # small-loop(one shape's axes)
                flat.append(json_number_int(doc, json_item(doc, dims, j)))
        return
    for k in range(json_count(doc, node)):  # small-loop(the record's [name, dims] pairs)
        var pair = json_item(doc, node, k)
        names.append(doc.text[json_item(doc, pair, 0)].copy())
        var dims = json_item(doc, pair, 1)
        flat.append(json_count(doc, dims))
        for j in range(json_count(doc, dims)):  # small-loop(one shape's axes)
            flat.append(json_number_int(doc, json_item(doc, dims, j)))


def _import_refusal(r: OnnxImport, source: String) raises:
    """The door's `_status` (bindings/autograd_import_metadata_pyapi_door.mojo:250) and `_unsupported` (:203) words:
    the ONE body autograd/import_refusal.mojo `import_refusal` (lane nn2b2 moved it there unchanged, for import_model
    and onnx.read)."""
    import_refusal(r, source)


def _input_shape(x: CatalogInput) raises -> ShapeN:
    """A check input's shape as it was given (rank 0 a (1, 1), as the session reads it); an input the model declares with
    one axis becomes the held (1, n) in `imported_input_shape`."""
    if len(x.dims) == 0:
        return ShapeN.matrix(1, 1)
    return ShapeN.of(x.dims)


def catalog_verify_run[E: Exec & Movable & Deinitable, KIND: Int](
    var ex: E, name: String, source_given: Bool, source: String, inputs: List[CatalogInput], reader: Int = 0,
) raises -> List[UInt8]:
    """The steps of the module note; the report as JSON text (the door's dict, its keys in its order). `reader`
    (lane nn2b2): a GraphIR source's reader handle (0: `source` is the artifact's path); a GraphIR's `source` is the
    file it read, the bytes it holds are the artifact's (their hash), and the import lowers the read graph
    (autograd/import_lower.mojo `onnx_import`, the door's GraphIR form)."""
    var doc = JsonDoc()
    var entry = _catalog_entry(name, doc)
    if _text_at(doc, entry, "status") != "verified":
        raise Error("ValueError: only verified catalog models can be checked")
    # (lane w620c, Andrew's rule "every integration is implemented once in Mojo and accessible through every supported
    # language": a catalog model the package ships, its "package" "file" (MNIST-12, MobileNet V3 Small, BERT-Tiny),
    # needs no source: the packaged file, found where the package keeps it (core/package_models.mojo, the resolver
    # the core verify reads the same files with), so every language checks a packaged model by its catalog name. A
    # source given is read as before; an entry with no packaged file still needs one. Resolved only once the check
    # inputs are given, so a call without them is refused in its words before any file is looked for. Once per call.)
    var source_path = source.copy()
    var have_source = source_given
    if not have_source and len(inputs) > 0:
        var package = json_member(doc, entry, "package")
        if package >= 0 and doc.kind[package] == JSON_OBJECT:
            var file = _text_at(doc, package, "file")
            if file.byte_length() > 0:
                source_path = package_model_path(file)
                have_source = True
    return _catalog_verify_source[E, KIND](ex^, name, have_source, source_path, inputs, reader, doc, entry)


def _catalog_verify_source[E: Exec & Movable & Deinitable, KIND: Int](
    var ex: E, name: String, source_given: Bool, source: String, inputs: List[CatalogInput], reader: Int,
    doc: JsonDoc, entry: Int,
) raises -> List[UInt8]:
    """`catalog_verify_run` after its source is decided (the caller's, or the entry's packaged file)."""
    if not source_given or len(inputs) == 0:
        raise Error("TypeError: verify_catalog_entry requires inputs=the native catalog check arrays, and source=an "
                    + "already exported ONNX artifact or native GraphIR for a model the package does not ship; export "
                    + "and seeded input generation belong in application/test setup")
    # the inputs: captured once, hashed in order (`_catalog_capture` / `_catalog_copy`)
    var input_hash = Sha256()
    for i in range(len(inputs)):  # driver-loop: over the check inputs (once per call)
        ref x = inputs[i]
        if x.dtype != _F32 and x.dtype != _I32 and x.dtype != _I64:
            raise Error("TypeError: catalog tensors require native float32, int32 or int64 buffers")
        var item = 8 if x.dtype == _I64 else 4
        input_hash.update(x.address, x.count() * item)
    var input_digest = _hex16(input_hash.hexdigest())
    var check = json_member(doc, entry, "check")
    if check < 0 or doc.kind[check] != JSON_OBJECT:
        raise Error("TypeError: model metadata requires an exact dictionary")
    if _text_at(doc, check, "input_digest") != input_digest:
        raise Error("ValueError: catalog check input digest differs from the recorded native input")
    # the artifact's bytes, read once (lane w965: were read here for the hash and again by the import), and their hash;
    # a GraphIR's are the ones it holds, which its import lowers
    var body = List[UInt8]()
    var artifact_hash: String
    if reader != 0:
        var graph = onnx_graph(reader)
        artifact_hash = sha256_hex_addr(graph[].model_at, graph[].buf_size[BUF_MODEL])
    else:
        var why = String("")
        var missing = False
        if not onnx_file_bytes(source, body, why, missing):
            raise Error("FileNotFoundError: [Errno 2] No such file or directory: '" + source + "'" if missing
                        else "OSError: " + source + ": " + why)
        artifact_hash = sha256_hex(body)
    var declared = json_member(doc, entry, "source")
    if _text_at(doc, entry, "kind") == "onnx":
        var expected_source = _text_at(doc, declared, "converted_sha256")
        if expected_source.byte_length() == 0:
            expected_source = _text_at(doc, declared, "sha256")
        if artifact_hash != expected_source:
            raise Error("ValueError: supplied ONNX artifact differs from the catalog's recorded artifact hash")
    var mode = member_used_mode_name(MEMBER_ROUTE_MODE)
    var names = List[String]()
    var flat = List[Int]()
    _import_shapes(doc, check, names, flat)
    # the import into an inference session of this column, the one replay, the outputs hashed in declared order
    var sid = ops_session_open[E, KIND](ex^, False)
    var output_hash = Sha256()
    var elapsed = 0.0
    try:
        var imported: OnnxImport
        if reader != 0:
            imported = onnx_import[E, KIND](reader, sid, names, flat, onnx_buffers(reader), source)
        else:
            imported = onnx_import_bytes[E, KIND](Span(body), source, sid, names, flat, source)
        _import_refusal(imported, source)
        var plan = program_execute_prepare[E, KIND](sid, imported.pid, sid, False, False)
        if len(inputs) != plan.program.n_in:
            raise Error("ValueError: the model takes " + String(plan.program.n_in) + " inputs, got "
                        + String(len(inputs)))
        var ranks = imported_ranks(imported.in_dims, imported.out_dims)
        var items = List[ProgramInput](capacity=len(inputs))
        for k in range(len(inputs)):  # driver-loop: over input descriptors, owners retained through the replay
            ref x = inputs[k]
            var sh = imported_input_shape(k, _input_shape(x), plan.program.in_shapes[k], ranks, False, False)
            if not same_shape(sh, plan.program.in_shapes[k]):
                raise Error("ValueError: input " + String(k) + " must keep its captured shape "
                            + shape_text(plan.program.in_shapes[k]) + "; got " + shape_text(sh))
            var item = 8 if x.dtype == _I64 else 4
            var kind = CAST_KIND_FLOAT if x.dtype == _F32 else CAST_KIND_SIGNED
            var src = CastIn(x.address, kind, item, sh.rows(), sh.cols(), sh.cols() * item, item)
            src.check(String("catalog check input"))
            items.append(ProgramInput(src, sh, List[Float64](), List[Int64]()))
        var started = perf_counter_ns()
        var r = program_execute_run[E, KIND](sid, plan, items^, False)
        elapsed = Float64(Int(perf_counter_ns()) - Int(started)) / 1000000.0
        for k in range(len(r.outputs)):  # driver-loop: over the program's outputs (hashing, no data work)
            output_hash.update(Int(r.outputs[k].data.unsafe_ptr()), 4 * len(r.outputs[k].data))
        ops_session_close[E, KIND](sid)
    except error:
        try:
            ops_session_close[E, KIND](sid)
        except:
            pass  # the session closed already
        raise error^
    var digest = _hex16(output_hash.hexdigest())
    # the recorded digest of this version and mode: the first value of its `digests` (or none)
    var expected = String()
    var has_expected = False
    var versions = json_member(doc, entry, "versions")
    var cell_versions = json_member(doc, versions, package_version()) if versions >= 0 and doc.kind[versions] == JSON_OBJECT else -1
    var cell = json_member(doc, cell_versions, mode) if cell_versions >= 0 and doc.kind[cell_versions] == JSON_OBJECT else -1
    var digests = json_member(doc, cell, "digests") if cell >= 0 and doc.kind[cell] == JSON_OBJECT else -1
    if digests >= 0 and doc.kind[digests] == JSON_OBJECT and json_count(doc, digests) > 0:
        var first = json_item(doc, digests, 0)
        if doc.kind[first] == JSON_STRING:
            expected = doc.text[first].copy()
            has_expected = True
    var out = JsonDoc()
    var o = json_add_object(out)
    json_put(out, o, "name", json_add_string(out, name))
    json_put(out, o, "version", json_add_string(out, package_version()))
    json_put(out, o, "numeric_mode", json_add_string(out, mode))
    json_put(out, o, "vendor", json_add_string(out, member_used_vendor_name(MEMBER_ROUTE_VENDOR)))
    json_put(out, o, "digest", json_add_string(out, digest))
    json_put(out, o, "expected", json_add_string(out, expected) if has_expected else json_add_null(out))
    json_put(out, o, "input_digest", json_add_string(out, input_digest))
    json_put(out, o, "run_ms", json_add_float(out, elapsed))
    var src = json_add_object(out)
    json_put(out, src, "artifact", json_add_string(out, source))
    json_put(out, src, "sha256", json_add_string(out, artifact_hash))
    var catalog_source = json_add_null(out)
    if declared >= 0:
        var text = List[UInt8]()
        json_write(doc, declared, text)
        var sub = JsonDoc()
        var sub_root = json_parse(sub, text)
        catalog_source = _copy(sub, sub_root, out)
    json_put(out, src, "catalog", catalog_source)
    json_put(out, o, "source", src)
    json_put(out, o, "match", json_add_bool(out, digest == expected) if has_expected else json_add_null(out))
    var bytes = List[UInt8]()
    json_write(out, o, bytes)
    return bytes^


def _copy(src: JsonDoc, node: Int, mut dst: JsonDoc) raises -> Int:
    """A node of one document rebuilt in another (the record's source, once per call)."""
    var kind = src.kind[node]
    if kind == JSON_OBJECT:
        var o = json_add_object(dst)
        for k in range(json_count(src, node)):  # small-loop(one object's members)
            json_put(dst, o, src.names[node][k], _copy(src, json_item(src, node, k), dst))
        return o
    if kind == JSON_ARRAY:
        var a = json_add_array(dst)
        for k in range(json_count(src, node)):  # small-loop(one array's items)
            json_push(dst, a, _copy(src, json_item(src, node, k), dst))
        return a
    if kind == JSON_STRING:
        return json_add_string(dst, src.text[node])
    if kind == JSON_NULL:
        return json_add_null(dst)
    if kind == 3:  # JSON_NUMBER
        return json_add_number(dst, src.text[node])
    return json_add_bool(dst, kind == 2)


def hf_catalog_verify_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of `mojolearn.models.catalog.v1` on this library's column (module note). The result word: the
    report's byte count."""
    try:
        if operation != 0:
            raise Error("RuntimeError: models catalog entry: unknown operation " + String(operation))
        if na != HF_CATALOG_ADDRESSES or np != HF_CATALOG_INTS or nf != HF_CATALOG_FLOATS or aa == 0 or pp == 0:
            raise Error("RuntimeError: models catalog entry ABI: invalid request spans")
        var a = _IntP(unsafe_from_address=aa)
        var p = _I64P(unsafe_from_address=pp)
        var capacity = Int(p[unsafe_offset=0])
        var name = fn_text(a[unsafe_offset=1], Int(p[unsafe_offset=1]))
        var source_given = a[unsafe_offset=2] != 0
        var source = fn_text(a[unsafe_offset=2], Int(p[unsafe_offset=2]))
        # lane nn2b2: int 3 a GraphIR source's C handle (importers.onnx.read's state; 0: a path or None)
        var reader = 0
        if Int(p[unsafe_offset=3]) != 0:
            var graph = session_member_graph_info(Int(p[unsafe_offset=3]))
            reader = graph[0]
            source = graph[1].copy()
            source_given = True
        var inputs = _inputs(a[unsafe_offset=3])
        var bytes: List[UInt8]
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            bytes = catalog_verify_run[HostExec, OPS_HOST](HostExec(), name, source_given, source, inputs, reader)
        else:
            bytes = catalog_verify_run[DeviceExec, OPS_DEVICE](DeviceExec(), name, source_given, source, inputs, reader)
        var n = len(bytes)
        if n > capacity or (n > 0 and a[unsafe_offset=0] == 0):
            raise Error("ValueError: mojolearn core: the catalog report has " + String(n)
                        + " bytes, more than its output bound " + String(capacity))
        var dst = _U8P(unsafe_from_address=a[unsafe_offset=0])
        for i in range(n):  # small-loop(the report's bytes, once per call)
            dst[unsafe_offset=i] = bytes[i]
        if result:
            _IntP(unsafe_from_address=result)[] = n
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
