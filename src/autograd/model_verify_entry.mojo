# SPDX-License-Identifier: Apache-2.0
"""VERIFY-MODEL IN CORE (lane custom-evidence, 2026-12-07; Andrew: everything behind the C interface; the paper's
custom-model evidence regenerated from the core): `python -m mojolearn verify-model MODEL` of the old package
(bindings/mojolearn/_verify_model.py `verify`, `compare`, `cmd_verify_model`) as ONE core body every adapter reaches
through the generic C function call (core/function_call.mojo), routed by core/function_rows_custom_evidence.mojo
(table mojolearn.model_verify.v1). Python-free; no call into any language.

WHAT IT DOES: the saved model at `model` (a Program file, a Sequential checkpoint or a Sequential export) is run ONCE
on this library's column and its report is made (core/model_verify_report.mojo `verify_report_text`, the writer
of every sidecar): the install's words, the model file's SHA-256, kind and description hash, every input's and
output's digest. The run is the SAME BODY the save ran to write the sidecar: a program file is loaded into a session
of this column (autograd/model_checkpoint.mojo `ops_load_program`) and replayed by autograd/program_save.mojo
`program_verify_report`; a Sequential file is read into a state of its own and probed by
sequence/sequential_member.mojo `sequential_file_report` (its `_probe_report`). The inputs are the expected report's
seeded ones (its seed, its input rows and id range, its probe graph; seed 0 and the model's own probe without one),
or the arrays of `inputs` (an .npz file, read by the core's archive reader, one array per model input).

The expected report is `expect` (a report's path), else the sidecar `<model>.verify.json` the save wrote beside the
model (unless `no_sidecar`); with one, every output is judged MATCH or DIFFER by THE ONE COMPARISON
(core/model_verify_report.mojo `verify_compare_text`, which Python's verify-model now calls too). The answer is
ONE JSON text: Python's `--json` payload, the report's members and, with an expected report, `comparison` {expected,
verdict, outputs, notes}. Refusals in Python's words, a ValueError where its CLI exits 2 (usage).

A C library is one column and one mode: Python's `--device` and `--numeric-mode` are the library the caller loads
(the CPU column's library checks the CPU against the report a GPU wrote, as `--device cpu` did).

THE REQUEST (MODEL_VERIFY_ADDRESSES 4, MODEL_VERIFY_INTS 6, MODEL_VERIFY_FLOATS 0; every word borrowed until return):
  addresses 0 the output bytes, 1 path (the saved model, a lent TEXT), 2 inputs (a lent TEXT; 0: None), 3 expect (a
            lent TEXT; 0: None)
  ints      0 the output capacity, 1 path's length, 2 inputs' length, 3 expect's length, 4 no_sidecar (the C side's
            addition, Python's --no-sidecar), 5 reserved
  (the keywords are Python's verify(path, *, inputs, expect, numeric_mode, device); numeric_mode and device are checked
  against this library by the function call, as every function's: leftovers 2026-12-07)

CARE: a verification tool, once per call: the model file read once for its hash, once by its loader; one run; the
reports parsed once. Nothing here is in a loop of the product. No state is kept: the session or the Sequential state
the run makes is released before the answer.
"""
from std.memory import unsafe_memcpy
from std.os.path import exists
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_string import unsafe_string_from_utf8_cstr
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.member_families import MEMBER_FAMILY_NN_SEQUENTIAL
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE_DEFAULT
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED, CAST_KIND_BOOL
from core.archive_member_common import archive_members_of
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, JSON_ARRAY, JSON_STRING, JSON_NUMBER, json_parse, json_member, json_kind, json_count,
    json_item, json_string, json_number_int,
)
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from autograd.ops_api import ops_session_open, ops_session_close, OPS_HOST, OPS_DEVICE
from autograd.model_checkpoint import ops_load_program
from autograd.model_verify import verify_file_sha256, verify_model_info, VERIFY_KIND_PROGRAM, VERIFY_GRAPH_RING
from core.model_verify_report import (
    VerifyGiven, VERIFY_REPORT_FORMAT, verify_compare_text, verify_payload_text,
)
from autograd.program_save import program_verify_report
# a Sequential file's report through the unit holding NnSequential (sub-lane split-stack-nn: once per verify_model call;
# the direct call in the single library)
from sequence.seam_nn_sequential import seam_sequential_file_report as sequential_file_report

# the table's words: moved unchanged to the leaf autograd/model_verify_words.mojo (sub-lane split-stack-nn: the route row
# names them without compiling this entry)
from autograd.model_verify_words import (
    MODEL_VERIFY_ABI, MODEL_VERIFY_OP_VERIFY, MODEL_VERIFY_OPERATION_COUNT, MODEL_VERIFY_ADDRESSES, MODEL_VERIFY_INTS,
    MODEL_VERIFY_FLOATS, MODEL_VERIFY_OPERATIONS_TEXT,
)
#: bindings/mojolearn/_verify_model.py SIDECAR_SUFFIX
comptime MODEL_VERIFY_SIDECAR = ".verify.json"
#: the install's execution device word of a report made through C (Python's "default": the library's own column)
comptime MODEL_VERIFY_EXECUTION_DEVICE = "default"
#: the platform word of a report made through C (the sidecar writers' word for the C library)
comptime MODEL_VERIFY_PLATFORM = "mojolearn-core C library"
#: capi/mojolearn_core.h MOJOLEARN_DEVICE_DEFAULT
comptime _DEVICE_DEFAULT = 2

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _text_at(address: Int, length: Int) -> String:
    """A lent TEXT's bytes as a String (copied once; the caller's bytes are not NUL-ended)."""
    var bytes = List[UInt8](length=length + 1, fill=0)
    var src = _U8P(unsafe_from_address=address)
    for i in range(length):  # small-loop(the bytes of one path, once per call)
        bytes[i] = src[unsafe_offset=i]
    var text = unsafe_string_from_utf8_cstr(bytes.unsafe_ptr())
    _ = bytes
    return text^


def _read_text(path: String) raises -> String:
    with open(path, "r") as fh:
        return fh.read()


def _np_name(dtype: String) raises -> Tuple[String, Int, Int]:
    """(NumPy's name of an .npy dtype descriptor such as "<f4", its CAST_KIND_*, its item size); a dtype a model
    input cannot be is refused naming it."""
    var view = dtype.as_bytes()
    if len(view) < 3:
        raise Error("ValueError: an input array has dtype " + dtype + ", which a model input cannot be")
    var letter = Int(view[1])
    var size = 0
    for i in range(2, len(view)):  # small-loop(the digits of one dtype descriptor)
        var c = Int(view[i])
        if c < 48 or c > 57:
            raise Error("ValueError: an input array has dtype " + dtype + ", which a model input cannot be")
        size = size * 10 + (c - 48)
    if letter == 102:  # f
        return (String("float") + String(8 * size), CAST_KIND_FLOAT, size)
    if letter == 105:  # i
        return (String("int") + String(8 * size), CAST_KIND_SIGNED, size)
    if letter == 117:  # u
        return (String("uint") + String(8 * size), CAST_KIND_UNSIGNED, size)
    if letter == 98:  # b
        return (String("bool"), CAST_KIND_BOOL, size)
    raise Error("ValueError: an input array has dtype " + dtype + ", which a model input cannot be")


struct _Inputs(Movable):
    """An inputs file decoded and kept alive across the run (the arrays are views of `raw` or of the members'
    inflated bytes), and the arrays in the model's input order."""

    var raw: List[UInt8]
    var owned: List[List[UInt8]]
    var given: VerifyGiven

    def __init__(out self):
        self.raw = List[UInt8]()
        self.owned = List[List[UInt8]]()
        self.given = VerifyGiven()


def _read_inputs(path: String, want: List[String], mut held: _Inputs) raises:
    """Python's `_load_inputs`: the arrays of the .npz file at `path`, in the expected report's input order when the
    file holds exactly those names, else in the file's order; an array that is not C-contiguous is refused as
    Python's `_digest` refuses it. The file's bytes stay in `held` (the arrays point into them)."""
    with open(path, "r") as fh:
        var body = fh.read_bytes()
        for i in range(len(body)):  # small-loop(the inputs file's bytes, once per call)
            held.raw.append(body[i])
    var members = archive_members_of(Int(held.raw.unsafe_ptr()), len(held.raw))
    var names = List[String]()
    for i in range(len(members)):  # small-loop(the file's arrays: one per model input)
        names.append(members[i].name.copy())
    var order = List[Int]()
    var same = len(want) == len(names)
    if same:
        for i in range(len(want)):  # small-loop(the model's inputs)
            var at = -1
            for j in range(len(names)):  # small-loop(the file's arrays)
                if names[j] == want[i]:
                    at = j
            if at < 0:
                same = False
                break
            order.append(at)
    if not same:
        order = List[Int]()
        for i in range(len(names)):  # small-loop(the file's arrays)
            order.append(i)
    held.given.path = path.copy()
    for k in range(len(order)):  # small-loop(the model's inputs)
        ref m = members[order[k]]
        if m.layout.kind != 0:
            raise Error("ValueError: input '" + m.name + "' is not a numeric array")
        var shape = m.layout.shape.copy()
        if m.layout.fortran and len(shape) > 1:
            raise Error("ValueError: input '" + m.name + "' must be a C-contiguous array")
        var described = _np_name(m.layout.dtype)
        held.given.names.append(m.name.copy())
        held.given.addresses.append(m.layout.payload.address)
        held.given.kinds.append(described[1])
        held.given.itemsizes.append(described[2])
        held.given.shapes.append(shape^)
        held.given.dtypes.append(described[0])
        held.given.nbytes.append(m.layout.payload.size)
        if len(m.owned) > 0:
            # an inflated member (numpy.savez_compressed) owns its bytes and its payload points into them: the buffer
            # is swapped out into `held` (its heap block, and so the payload address, unchanged), so it outlives
            # `members`
            var inflated = List[UInt8]()
            swap(inflated, m.owned)
            held.owned.append(inflated^)
    _ = members  # the stored payload views read the file's bytes, which `held` keeps


def _seed_of(doc: JsonDoc, expect: Int) raises -> Int:
    """Python's `int(expect.get("seed", 0))`."""
    var node = json_member(doc, expect, "seed")
    if node < 0:
        return 0
    return json_number_int(doc, node)


def _names_of(doc: JsonDoc, entries: Int) -> List[String]:
    """The expected report's input or output names, in order (Python's `[e.get("name") ...]`)."""
    var names = List[String]()
    if json_kind(doc, entries) != JSON_ARRAY:
        return names^
    for i in range(json_count(doc, entries)):  # driver-loop: over the model's inputs or outputs (model structure)
        names.append(json_string(doc, json_member(doc, json_item(doc, entries, i), "name")))
    return names^


def _verify(a: _IntP, q: _IntP) raises -> String:
    if not a[unsafe_offset=1] or q[unsafe_offset=1] <= 0:
        raise Error("TypeError: verification.model: model is the path of a saved model (str)")
    var path = _text_at(a[unsafe_offset=1], q[unsafe_offset=1])
    if not exists(path):
        raise Error("ValueError: verify-model: no file " + path)
    var expect_from = String("")
    if a[unsafe_offset=3] and q[unsafe_offset=3] > 0:
        expect_from = _text_at(a[unsafe_offset=3], q[unsafe_offset=3])
    elif q[unsafe_offset=4] == 0 and exists(path + MODEL_VERIFY_SIDECAR):
        expect_from = path + MODEL_VERIFY_SIDECAR
    var expect_text = String("")
    var doc = JsonDoc()
    var expect = -1
    if expect_from.byte_length() > 0:
        try:
            expect_text = _read_text(expect_from)
            var raw = List[UInt8]()
            var view = expect_text.as_bytes()
            for i in range(len(view)):  # small-loop(the expected report's bytes, once per call)
                raw.append(view[i])
            expect = json_parse(doc, raw)
        except problem:
            raise Error("ValueError: verify-model: cannot read the expected report " + expect_from + ": "
                        + String(problem))
        if json_kind(doc, expect) != JSON_OBJECT:
            raise Error("ValueError: the expected report is not a " + String(VERIFY_REPORT_FORMAT) + " report")
    var kind = String("")
    var description = String("")
    try:
        var info = verify_model_info(path)
        kind = info[0]
        description = info[1]
    except problem:
        raise Error("ValueError: " + path + " is not a saved model: " + String(problem))
    var exp_in = json_member(doc, expect, "inputs") if expect >= 0 else -1
    var exp_out = json_member(doc, expect, "outputs") if expect >= 0 else -1
    var names_in = _names_of(doc, exp_in)
    var names_out = _names_of(doc, exp_out)
    var seed = _seed_of(doc, expect) if expect >= 0 else 0
    var held = _Inputs()
    if a[unsafe_offset=2] and q[unsafe_offset=2] > 0:
        _read_inputs(_text_at(a[unsafe_offset=2], q[unsafe_offset=2]), names_in, held)
    elif expect >= 0 and not (json_kind(doc, json_member(doc, expect, "input_source")) == JSON_STRING
                              and json_string(doc, json_member(doc, expect, "input_source")) == "seeded"):
        raise Error("ValueError: the expected report ran on inputs from a file: pass the same file with --inputs")
    var hashed = verify_file_sha256(path)
    var parts = path.split("/")
    var file_name = String(parts[len(parts) - 1])
    var report = String("")
    if kind == VERIFY_KIND_PROGRAM:
        var sid = 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
        else:
            sid = ops_session_open[DeviceExec, OPS_DEVICE](DeviceExec(), False)
        try:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                var pid = ops_load_program[HostExec, OPS_HOST](sid, path)
                report = program_verify_report[HostExec, OPS_HOST](
                    sid, pid, file_name, kind, hashed[0], hashed[1], description, names_in, names_out,
                    package_version(), String(MODEL_VERIFY_PLATFORM),
                    String(MODEL_VERIFY_EXECUTION_DEVICE), seed, held.given)
                ops_session_close[HostExec, OPS_HOST](sid)
            else:
                var pid = ops_load_program[DeviceExec, OPS_DEVICE](sid, path)
                report = program_verify_report[DeviceExec, OPS_DEVICE](
                    sid, pid, file_name, kind, hashed[0], hashed[1], description, names_in, names_out,
                    package_version(), String(MODEL_VERIFY_PLATFORM),
                    String(MODEL_VERIFY_EXECUTION_DEVICE), seed, held.given)
                ops_session_close[DeviceExec, OPS_DEVICE](sid)
        except problem:
            try:
                comptime if MEMBER_ROUTE_COLUMN_HOST:
                    ops_session_close[HostExec, OPS_HOST](sid)
                else:
                    ops_session_close[DeviceExec, OPS_DEVICE](sid)
            except:
                pass
            raise problem^
    else:
        # Sequential (saved with or without its optimizer state): the expected report's probe words (Python's
        # `verify` and `_graph_words`)
        var rows = -1
        var id_range = -1
        if json_count(doc, exp_in) > 0:
            var first = json_item(doc, exp_in, 0)
            var shape = json_member(doc, first, "shape")
            if json_count(doc, shape) > 0:
                rows = json_number_int(doc, json_item(doc, shape, 0))
            var ids = json_member(doc, first, "id_range")
            if ids >= 0:
                id_range = json_number_int(doc, ids)
        var nodes = -1
        var edges = -1
        var graph = json_member(doc, expect, "graph") if expect >= 0 else -1
        if graph >= 0 and json_kind(doc, graph) == JSON_OBJECT:
            var graph_kind = json_string(doc, json_member(doc, graph, "kind"))
            if graph_kind != VERIFY_GRAPH_RING:
                raise Error("ValueError: the expected report's probe graph '" + graph_kind + "' is not '"
                            + String(VERIFY_GRAPH_RING) + "'")
            nodes = json_number_int(doc, json_member(doc, graph, "nodes"))
            edges = json_number_int(doc, json_member(doc, graph, "edges"))
        var plan = member_route(MEMBER_FAMILY_NN_SEQUENTIAL, 0, _DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
        report = sequential_file_report(plan.route, path, hashed[0], hashed[1],
                                        String(MODEL_VERIFY_EXECUTION_DEVICE), seed, rows, id_range, nodes, edges,
                                        held.given)
    _ = held.raw.unsafe_ptr()  # the inputs file's bytes are read through the arrays' views above
    _ = len(held.owned)
    var comparison = String("")
    if expect >= 0:
        comparison = verify_compare_text(report, expect_text, expect_from)
    return verify_payload_text(report, comparison)


def model_verify_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != MODEL_VERIFY_ADDRESSES or np != MODEL_VERIFY_INTS or nf != MODEL_VERIFY_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: verification.model entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        if operation != MODEL_VERIFY_OP_VERIFY:
            raise Error("RuntimeError: unknown verification.model operation " + String(operation))
        var text = _verify(a, q)
        var bytes = text.as_bytes()
        var length = len(bytes)
        if not a[unsafe_offset=0] or q[unsafe_offset=0] < length:
            raise Error("RuntimeError: verification.model entry: the answer has " + String(length)
                + " bytes, the buffer holds " + String(q[unsafe_offset=0]))
        var dst = _U8P(unsafe_from_address=a[unsafe_offset=0])
        var src = _U8P(unsafe_from_address=Int(bytes.unsafe_ptr()))
        unsafe_memcpy(dest=dst, src=src, count=length)
        _ = bytes
        _ = text
        _IntP(unsafe_from_address=result)[] = length
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
