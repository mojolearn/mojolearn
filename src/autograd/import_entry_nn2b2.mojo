# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mojolearn.import_model` AND `mojolearn.importers.onnx.read` THROUGH THE C FUNCTION CALL (lane nn2b2, 2026-12-07;
docs/plans/C_LIBRARY_NN_SURFACE.md 2.1: "function; output a state 62.2 ImportedProgram / 62.3 GraphIR"). Each makes a
new state of the NN_SESSION family (62): its importers build it (autograd/session_import_states.mojo
`session_member_import`, `session_member_graph_new`), this entry mints it as a C state of this library (core/
member_state_mint.mojo `member_state_output_mint_plain`, the ONE mint, contract A5) and answers the RESULT field
`program` / `graph` = int64 [family, handle] (contract B6: a function's "state" output). The caller owns the handle.

THE ENTRY: table `mojolearn.nn.import.v1` (core/function_rows_nn2b.mojo), descriptor layout:
  operation 0 import_model(source, *, shapes=None, session=None, numeric_mode=None, device=None)
    addresses  0 the source path's UTF-8, or the model file's bytes (int 4; 0: a GraphIR source),
               1 shapes' values (float64, the dict's numeric leaves),
               2 shapes' keys joined by 0x1F (each "<input name>.<axis>": Python's {name: dims} flattened, the axis
               the text after the LAST dot), 3 reserved (0)
    ints       0 the path's (the file's) byte count, 1 a GraphIR source's C handle (0: a path or bytes), 2 the keys'
               bytes, 3 the values' count, 4 NN2B2_IMPORT_SOURCE_BYTES when address 0 is the file's bytes, else 0,
               5 the C handle of the Session the program is made in (0: a session of its own)
  operation 1 importers.onnx.read(path)
    addresses  0 the path's UTF-8, 1 .. 3 reserved; ints 0 its bytes, 1 .. 5 reserved
  operation 2 exporters.onnx.write(estimator, path) (lane onnx-port): the fitted classical estimator's ONNX-ML model
    (core/onnx_ml_export.mojo) written to path; *result the file's byte count (a plain word, no RESULT)
    addresses  0 the path's UTF-8, 1 .. 3 reserved; ints 0 its bytes, 1 the estimator's C handle, 2 .. 5 reserved
  *result    the RESULT handle (core/fn_entry_kit.mojo fields_mint)
numeric_mode / device are the function's reader params (None or this library's own; the one mode rule).

Cost: once per call: the file read once (a model given as bytes not at all: read in place), the graph lowered once into
the new program's own session (the door's), the metadata as JSON once. Serial by nature (one model).
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import fn_text, field_bytes, fields_mint
from core.result_store import ResultArray
from core.member_dtypes import MEMBER_I64
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR,
)
from core.member_families import MEMBER_FAMILY_NN_SESSION
from core.member_state_mint import member_state_output_mint_plain
from autograd.member_route_rows_nn1 import nn1_route
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from autograd.ops_api import OPS_HOST, OPS_DEVICE
from autograd.session_import_states import (
    session_member_import, session_member_graph_new, session_member_graph_info,
)
from autograd.session_words import SESSION_KIND_IMPORTED, SESSION_KIND_GRAPH

# the table's words: moved unchanged to the leaf autograd/import_entry_nn2b2_words.mojo (sub-lane split-stack-nn: the
# route row names them without compiling this importer)
from autograd.import_entry_nn2b2_words import (
    NN2B2_IMPORT_ABI, NN2B2_IMPORT_OPERATION_COUNT, NN2B2_IMPORT_ADDRESSES, NN2B2_IMPORT_INTS, NN2B2_IMPORT_OP_IMPORT,
    NN2B2_IMPORT_OP_READ, NN2B2_IMPORT_OP_WRITE, NN2B2_IMPORT_SOURCE_BYTES,
)
# lane w965: a model given as bytes: the view the reader takes and what its refusals call it
from core.onnx_proto import pb_view
from autograd.import_reader import ONNX_BYTES_SOURCE
# lane onnx-port: the ONNX writers: the classical models' (the shared floor's) and the Sequential's (this family's),
# both over the one ONNX writer core/onnx_proto_writer.mojo
from core.onnx_ml_export import onnx_state_model_file, onnx_ml_from_model_file
from autograd.onnx_sequential_export import sequential_onnx_bytes
# audit w632a: a bare packaged model's file name resolved as the packaged catalog resolves it
from core.package_models import package_model_or_path


def _is_mlckpt(file: List[UInt8]) -> Bool:
    """A Sequential's model file: the MLCKPT01 magic (core/archive_member_entry.mojo ARCHIVE_SEQUENTIAL_TAG)."""
    var magic: List[Int] = [0x4D, 0x4C, 0x43, 0x4B, 0x50, 0x54, 0x30, 0x31]
    if len(file) < 8:
        return False
    for k in range(8):  # small-loop(8: the magic's bytes)
        if Int(file[k]) != magic[k]:
            return False
    return True


def _write_file(path: String, bytes: List[UInt8]) raises:
    """`bytes` as the file at `path` (created or truncated), refused in OSError's words."""
    try:
        with open(path, "w") as fh:
            fh.write_bytes(Span(bytes))
    except error:
        raise Error("OSError: cannot write " + path + ": " + String(error))
comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _shapes(values: Int, keys: Int, key_bytes: Int, count: Int, mut names: List[String], mut dims: List[Int]) raises:
    """Python's `_shape_words` over the flattened dict: per input (first appearance order) its name, then
    [rank, d0, d1, ...] in `dims`. A dimension must be a whole number (Python's graph_int)."""
    if count == 0:
        return
    var joined = fn_text(keys, key_bytes)
    var parts = joined.split("\x1f")
    if len(parts) != count:
        raise Error("TypeError: shapes requires a native mapping or key/value sequence; Python mapping callbacks are "
                    + "unsupported")
    var order = List[String]()
    var per = List[List[Int]]()
    var v = _F64P(unsafe_from_address=values)
    for i in range(count):  # driver-loop: over the shapes' leaves (once per call)
        var key = String(parts[i])
        var dot = key.rfind(".")
        if dot < 0:
            raise Error("TypeError: dimensions require native sequence storage")
        var name = String(key[byte=0:dot])
        var x = v[unsafe_offset=i]
        if x != x or Float64(Int(x)) != x:
            raise Error("TypeError: dimensions must be integers")
        var at = -1
        for j in range(len(order)):  # small-loop(the shapes' input names)
            if order[j] == name:
                at = j
        if at < 0:
            order.append(name)
            per.append(List[Int]())
            at = len(order) - 1
        per[at].append(Int(x))
    for j in range(len(order)):  # small-loop(the shapes' input names)
        names.append(order[j])
        dims.append(len(per[j]))
        for d in range(len(per[j])):  # small-loop(an input's axes)
            dims.append(per[j][d])


def _state_field(name: String, kind: Int, member: Int, holds: List[Int]) raises -> Int:
    """Mint `member` (a session-family member state of `kind`) as a C state that holds the states `holds`; the RESULT of
    one field `name` = int64 [family, handle]."""
    var plan = nn1_route(MEMBER_FAMILY_NN_SESSION, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR)
    var handle = member_state_output_mint_plain(MEMBER_FAMILY_NN_SESSION, kind, member, -1, plan, holds)
    var data = field_bytes(2, MEMBER_I64)
    var p = _I64P(unsafe_from_address=Int(data.unsafe_ptr()))
    p[unsafe_offset=0] = Int64(MEMBER_FAMILY_NN_SESSION)
    p[unsafe_offset=1] = Int64(handle)
    var fields = List[ResultArray]()
    fields.append(ResultArray(name.copy(), MEMBER_I64, 1, 2, 0, data^))
    return fields_mint(fields^)


def nn2b2_import_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The import functions' entry (module note)."""
    try:
        if na != NN2B2_IMPORT_ADDRESSES or np != NN2B2_IMPORT_INTS or nf != 0 or not aa or not pp or not result:
            raise Error("RuntimeError: import entry: the request layout differs")
        var a = _IP(unsafe_from_address=aa)
        var q = _I64P(unsafe_from_address=pp)
        # lane w965: import_model given the model file's bytes: they are read where the caller holds them, never copied
        # into a text (nor checked as UTF-8, which a model is not)
        var given = operation == NN2B2_IMPORT_OP_IMPORT and Int(q[unsafe_offset=4]) == NN2B2_IMPORT_SOURCE_BYTES
        var path = String("") if given else fn_text(a[unsafe_offset=0], Int(q[unsafe_offset=0]))
        var made: Int
        if operation == NN2B2_IMPORT_OP_READ:
            if path.byte_length() == 0:
                raise Error("ValueError: path must be a non-empty path")
            # audit w632a: a bare packaged model's file name (the catalog's import line) is the packaged file
            # (core/package_models.mojo package_model_or_path); any other path as given. Once per call
            made = _state_field("graph", SESSION_KIND_GRAPH, session_member_graph_new(package_model_or_path(path)),
                                List[Int]())
        elif operation == NN2B2_IMPORT_OP_WRITE:
            # lane onnx-port: exporters.onnx.write(estimator, path): the fitted estimator's ONNX model
            # (core/onnx_ml_export.mojo) written to `path`; the result word is the file's byte count
            if path.byte_length() == 0:
                raise Error("ValueError: path must be a non-empty path")
            var handle = Int(q[unsafe_offset=1])
            if handle == 0:
                raise Error("TypeError: exporters.onnx.write: estimator is a Mojolearn estimator (a state handle of "
                            + "this library), got None")
            var file = onnx_state_model_file(handle)
            var bytes: List[UInt8]
            if _is_mlckpt(file):
                bytes = sequential_onnx_bytes(file^)
            else:
                bytes = onnx_ml_from_model_file(file)
            _write_file(path, bytes)
            made = len(bytes)
        elif operation == NN2B2_IMPORT_OP_IMPORT:
            var reader = 0
            var label = String("")
            if Int(q[unsafe_offset=1]) != 0:
                var graph = session_member_graph_info(Int(q[unsafe_offset=1]))
                reader = graph[0]
                label = graph[1].copy()
            elif given:
                if a[unsafe_offset=0] == 0:  # (several byte strings: the call lends one)
                    raise Error("TypeError: import_model takes one model file's bytes, not a list of byte strings")
                label = String(ONNX_BYTES_SOURCE)
            elif path.byte_length() == 0:
                raise Error("TypeError: import_model requires an ONNX file's path, its bytes or a graph returned by "
                            + "mojolearn.importers.onnx.read")
            else:
                # audit w632a: a bare packaged model's file name (the catalog's own import line,
                # mojolearn.import_model('mnist-12-opset13.onnx')) is the packaged file, in every language and from
                # any working directory (core/package_models.mojo package_model_or_path); any other path as given
                var resolved = package_model_or_path(path)
                path = resolved^
            var names = List[String]()
            var dims = List[Int]()
            _shapes(a[unsafe_offset=1], a[unsafe_offset=2], Int(q[unsafe_offset=2]), Int(q[unsafe_offset=3]), names, dims)
            # the caller's bytes, lent until this call returns; no bytes (at an address that is real) for another source
            var model = pb_view(a[unsafe_offset=0], Int(q[unsafe_offset=0])) if given else pb_view(aa, 0)
            var session = Int(q[unsafe_offset=5])
            var member: Int
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                member = session_member_import[HostExec, OPS_HOST](path, model, given, reader, label, names, dims, session)
            else:
                member = session_member_import[DeviceExec, OPS_DEVICE](path, model, given, reader, label, names, dims,
                                                                       session)
            var holds = List[Int]()
            if session != 0:
                holds.append(session)  # the caller's session lives as long as its program, as a captured Program's
            made = _state_field("program", SESSION_KIND_IMPORTED, member, holds)
        else:
            raise Error("RuntimeError: unknown import operation " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = made
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
