# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""verify_check_model: `python -m mojolearn verify --check MODEL` in core (audit deleted-api-audit P1, 2026-12-09).

The old package's `verify --check MODEL --estimator CLASS --inputs FILE [--method M]` (python/mojolearn/__main__.py
:376-445 at v0.9.0, dropped with the Python verify before e8b04101e1): a model file a user's save wrote, checked on
this machine. Here ONE core body for every adapter, beside verify_model (autograd/model_verify_entry.mojo), routed by
recipe/function_rows_misc_b.mojo (table mojolearn.check_model.v1):

  1. the file at `path` is read (core/host_file_read.mojo) and its bytes hashed (core/sha256.mojo): the report's
     file_sha256. With `sha256` (the digest the file had when it was saved: the saver's model_sha256(), or a
     published hash) a file whose bytes differ is reported TAMPERED and nothing runs (exit 1);
  2. the file is loaded as its class on this library's column (core/member_meta_archive.mojo `meta_model_load`, the
     body of mojolearn_model_load; a damaged file is refused in the load's own words) and minted; with `estimator`
     a file of another class is refused naming both;
  3. the rows of `inputs` (an .npy file, or an .npz file: its array X, else its first) are read in their own dtype
     (float32, float64, int32 or int64; C order) and the loaded model is checked on them by the ONE check body
     (recipe/check_entry.mojo `check_state_text`, mojolearn.check's): `method` answered by this library and by the
     other column's library (`library`, else the CPU library in MOJOLEARN_LIB_DIR, else beside this one), compared
     bit for bit;
  4. the report: format, model {path, class, file_sha256, model_sha256 (core/model_sha256.mojo, the loaded state's)},
     integrity, the check's own JSON under "check", the verdict, the lines the command prints and its exit code
     (0 MATCH; 1 MISMATCH or TAMPERED; 3 a fast library or model, refused as the old check refused it; 4 no second
     column to compare against, not a pass and not a failure; 2 any other check that did not run).

THE REQUEST (CHECK_MODEL_ADDRESSES 7, CHECK_MODEL_INTS 7, CHECK_MODEL_FLOATS 0; every word borrowed until return):
  addresses 0 the output bytes, 1 path, 2 inputs, 3 method, 4 estimator, 5 library, 6 sha256 (each a lent TEXT; 0:
            None)
  ints      0 the output capacity, 1 .. 6 the byte counts of the six texts in the same order

CARE: a verification tool, once per command: one read of the model file and one of the inputs file, one SHA-256 pass
over the model bytes, one load, the check's own one call per side, one free. Nothing in a loop of the product. Serial
by nature (one file, one check).
"""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_string import unsafe_string_from_utf8_cstr
from core.host_file_read import host_file_bytes
from core.sha256 import sha256_hex
from core.member_meta_archive import meta_model_load
from core.member_state_ops import member_state_mint_made, member_state_free
from core.member_state_entry import member_state_find
from core.model_sha256 import model_sha256_hex
from core.device_route import DEVICE_INSTALL
from core.native_archive_span import ArchiveSpan
from core.native_archive_npy import native_npy_layout, NativeNpyLayout
from core.archive_member_common import archive_members_of
from core.numeric_profile_table import np_json_text
from core.native_json_value import JsonDoc, json_parse, json_member, json_string, json_truthy
from recipe.check_entry import check_state_text, CHECK_ADDRESSES, CHECK_INTS, CHECK_NONE, CHECK_NO_GPU

comptime CHECK_MODEL_ABI = "mojolearn.check_model.v1"
comptime CHECK_MODEL_OP_CHECK = 0
comptime CHECK_MODEL_OPERATION_COUNT = 1
comptime CHECK_MODEL_ADDRESSES = 7
comptime CHECK_MODEL_INTS = 7
comptime CHECK_MODEL_FLOATS = 0
comptime CHECK_MODEL_OPERATIONS_TEXT = "0 verification.check_model -"
comptime CHECK_MODEL_FORMAT = "mojolearn.verify-check-model.v1"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _text_at(address: Int, length: Int) -> String:
    """A lent TEXT's UTF-8 bytes as a String ("" when not given), as recipe/check_entry.mojo `_text_at` reads one."""
    if address == 0 or length <= 0:
        return String("")
    var bytes = List[UInt8](length=length + 1, fill=0)
    var src = _U8P(unsafe_from_address=address)
    for i in range(length):  # small-loop(the bytes of one path, name or digest, once per command)
        bytes[i] = src[unsafe_offset=i]
    var text = unsafe_string_from_utf8_cstr(bytes.unsafe_ptr())
    _ = bytes
    return text^


def _lower_hex(text: String) -> String:
    """`text` with its ASCII capitals lowered (a hex digest given in capitals is the same digest)."""
    var out = String("")
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(the 64 digits of one digest, once per command)
        var c = Int(view[i])
        out += chr(c + 32 if c >= 65 and c <= 90 else c)
    return out^


def _dtype_word(layout: NativeNpyLayout, name: String) raises -> Int:
    """The C dtype word (MOJOLEARN_DTYPE_F32 0, F64 1, I32 2, I64 3) of the rows' .npy dtype descriptor; any other
    dtype, a big-endian one or a Fortran-order array is refused naming it."""
    if layout.fortran and len(layout.shape) > 1:
        raise Error("ValueError: verify --check: the inputs array " + name + " must be in C order")
    var d = layout.dtype
    if d == "<f4" or d == "=f4" or d == "f4":
        return 0
    if d == "<f8" or d == "=f8" or d == "f8":
        return 1
    if d == "<i4" or d == "=i4" or d == "i4":
        return 2
    if d == "<i8" or d == "=i8" or d == "i8":
        return 3
    raise Error("TypeError: verify --check: the inputs array " + name + " has dtype " + d
        + ", not float32, float64, int32 or int64 (little-endian)")


struct _Rows(Movable):
    """The inputs file's bytes and the rows' view into them (an .npz member inflated by the reader owns its bytes,
    kept here so the view outlives the reader's members)."""

    var raw: List[UInt8]
    var owned: List[UInt8]
    var address: Int
    var rows: Int
    var cols: Int
    var rank: Int
    var dtype: Int

    def __init__(out self):
        self.raw = List[UInt8]()
        self.owned = List[UInt8]()
        self.address = 0
        self.rows = 0
        self.cols = 0
        self.rank = 0
        self.dtype = 0


def _read_rows(path: String, mut held: _Rows) raises:
    """The rows of the inputs file: an .npz (a zip: its array named X, else its first) or one .npy array, of rank 1
    or 2. The file's bytes stay in `held` (the view points into them)."""
    held.raw = host_file_bytes(path)
    var n = len(held.raw)
    var zipped = n >= 2 and held.raw[0] == UInt8(80) and held.raw[1] == UInt8(75)  # "PK": an .npz archive
    var shape = List[Int]()
    if zipped:
        var members = archive_members_of(Int(held.raw.unsafe_ptr()), n)
        if len(members) == 0:
            raise Error("ValueError: verify --check: the inputs file " + path + " holds no array")
        var at = 0
        for i in range(len(members)):  # small-loop(the file's arrays)
            if members[i].name == "X" or members[i].name == "X.npy":
                at = i
                break
        ref m = members[at]
        if m.layout.kind != 0:
            raise Error("ValueError: verify --check: the inputs array " + m.name + " is not a numeric array")
        held.dtype = _dtype_word(m.layout, m.name)
        shape = m.layout.shape.copy()
        held.address = m.layout.payload.address
        if len(m.owned) > 0:
            swap(held.owned, m.owned)  # its heap block (so the payload address) unchanged, now owned by `held`
        _ = members  # the payload view reads the file's bytes, which `held` keeps
    else:
        var layout = native_npy_layout(ArchiveSpan(Int(held.raw.unsafe_ptr()), n), 12)
        if layout.kind != 0:
            raise Error("ValueError: verify --check: the inputs file " + path + " is not a numeric array")
        held.dtype = _dtype_word(layout, path)
        shape = layout.shape.copy()
        held.address = layout.payload.address
    if len(shape) == 1:
        held.rank = 1
        held.rows = shape[0]
        held.cols = 1
    elif len(shape) == 2:
        held.rank = 2
        held.rows = shape[0]
        held.cols = shape[1]
    else:
        raise Error("ValueError: verify --check: the inputs are 1-D or 2-D rows, got " + String(len(shape)) + "-D")


def _check_lines(path: String, name: String, file_sha: String, model_sha: String, check_text: String,
                 mut verdict: String, mut code: Int) raises -> String:
    """The lines the command prints (a JSON array) and, read from the check's own JSON, the verdict and exit code."""
    var doc = JsonDoc()
    var raw = List[UInt8]()
    var view = check_text.as_bytes()
    for i in range(len(view)):  # small-loop(the check's JSON bytes, once per command)
        raw.append(view[i])
    var root = json_parse(doc, raw)
    var ran = json_truthy(doc, json_member(doc, root, "ran"))
    var reason = String("")
    var reason_node = json_member(doc, root, "reason")
    if reason_node >= 0:
        reason = json_string(doc, reason_node)
    if ran:
        var v = json_member(doc, root, "verdict")
        verdict = json_string(doc, json_member(doc, v, "verdict")) if v >= 0 else String("MISMATCH")
        code = 0 if verdict == "MATCH" else 1
    elif json_member(doc, root, "refused") >= 0:
        verdict = String("NOT COMPARED")
        code = 3
    elif reason == CHECK_NO_GPU:
        verdict = String("NOT COMPARED")
        code = 4
    else:
        verdict = String("NOT COMPARED")
        code = 2
    var lines = String("[") + np_json_text("model " + path + " (" + name + ")")
    lines += ", " + np_json_text("  file SHA-256  " + file_sha)
    lines += ", " + np_json_text("  model_sha256  " + model_sha)
    if not ran:
        lines += ", " + np_json_text("  not compared: " + reason)
    lines += ", " + np_json_text(verdict) + "]"
    return lines^


def check_model_read(path: String, expected_sha: String, mut bytes: List[UInt8], mut file_sha: String) raises -> String:
    """Step 1 (module note): the model file's bytes into `bytes` (one read) and their SHA-256 into `file_sha`; the
    TAMPERED report (one JSON text, exit 1) when `expected_sha` is given and differs, else "". The native check
    tests/native/verify_check_model_check.mojo drives it (through verify_check_model) on an intact and a tampered file."""
    bytes = host_file_bytes(path)
    file_sha = sha256_hex(bytes)
    if expected_sha.byte_length() == 0 or _lower_hex(expected_sha) == file_sha:
        return String("")
    var lines = (String("[") + np_json_text("model " + path) + ", " + np_json_text("  file SHA-256  " + file_sha)
        + ", " + np_json_text("  expected      " + expected_sha) + ", " + np_json_text(
            "TAMPERED: the model file's bytes are not the ones whose SHA-256 was given; nothing was run") + "]")
    return (String("{\"format\": ") + np_json_text(String(CHECK_MODEL_FORMAT)) + ", \"ran\": false, \"model\": "
        + "{\"path\": " + np_json_text(path) + ", \"file_sha256\": " + np_json_text(file_sha) + "}, "
        + "\"expected_sha256\": " + np_json_text(expected_sha) + ", \"integrity\": \"TAMPERED\", \"verdict\": "
        + "\"TAMPERED\", \"lines\": " + lines + ", \"exit\": 1}")


def _check_model(a: _IntP, q: _IntP) raises -> String:
    """The command (module note), its report as one JSON text."""
    var path = _text_at(a[unsafe_offset=1], q[unsafe_offset=1])
    if path.byte_length() == 0:
        raise Error("TypeError: verification.check_model: path is the path of a saved model (str)")
    var inputs = _text_at(a[unsafe_offset=2], q[unsafe_offset=2])
    var expected_class = _text_at(a[unsafe_offset=4], q[unsafe_offset=4])
    var expected_sha = _text_at(a[unsafe_offset=6], q[unsafe_offset=6])
    var head = String("{\"format\": ") + np_json_text(String(CHECK_MODEL_FORMAT))
    # 1. the file's bytes and their digest; a file whose digest is not the expected one is TAMPERED, nothing runs
    var bytes = List[UInt8]()
    var file_sha = String("")
    var tampered = check_model_read(path, expected_sha, bytes, file_sha)
    if tampered.byte_length() > 0:
        return tampered^
    var model_json = (String("{\"path\": ") + np_json_text(path) + ", \"file_sha256\": " + np_json_text(file_sha))
    if inputs.byte_length() == 0:
        raise Error("ValueError: verify --check MODEL needs --inputs FILE: the rows to answer for (an .npy or .npz file)")
    # 2. the load, as its class on this library's column
    var made = meta_model_load(Int(bytes.unsafe_ptr()), len(bytes), DEVICE_INSTALL)
    _ = len(bytes)  # read through its address by the load above
    var handle = member_state_mint_made(made^)
    var family = member_state_find(handle)[].family
    var text = String("")
    try:
        var entry = member_state_find(handle)
        var name = entry[].record.name.copy()
        if expected_class.byte_length() > 0 and expected_class != name:
            raise Error("ValueError: verify --check: " + path + " holds a " + name + ", not a " + expected_class)
        var model_sha = model_sha256_hex(entry[].plan, entry[].record, entry[].state)
        # 3. the rows, then the ONE check body over the loaded state
        var rows = _Rows()
        _read_rows(inputs, rows)
        var words_a = List[Int](length=CHECK_ADDRESSES, fill=0)
        var words_q = List[Int](length=CHECK_INTS, fill=0)
        words_a[1] = rows.address
        words_a[2] = a[unsafe_offset=3]  # method (a lent TEXT, 0: None)
        words_a[3] = a[unsafe_offset=5]  # library
        words_q[1] = rows.rows
        words_q[2] = rows.cols
        words_q[3] = rows.dtype
        words_q[4] = rows.rank
        words_q[5] = q[unsafe_offset=3]
        words_q[6] = q[unsafe_offset=5]
        words_q[7] = handle
        words_q[9] = CHECK_NONE
        var check_text = check_state_text(_IntP(unsafe_from_address=Int(words_a.unsafe_ptr())),
                                          _IntP(unsafe_from_address=Int(words_q.unsafe_ptr())))
        _ = len(words_a)  # read through their addresses by the check above
        _ = len(words_q)
        _ = len(rows.raw)  # the rows' view reads these bytes
        _ = len(rows.owned)
        # 4. the report
        var verdict = String("")
        var code = 0
        var lines = _check_lines(path, name, file_sha, model_sha, check_text, verdict, code)
        model_json += ", \"class\": " + np_json_text(name) + ", \"model_sha256\": " + np_json_text(model_sha) + "}"
        var integrity = String("\"MATCH\"") if expected_sha.byte_length() > 0 else String("null")
        text = (head + ", \"ran\": true, \"model\": " + model_json + ", \"expected_sha256\": "
            + (np_json_text(expected_sha) if expected_sha.byte_length() > 0 else String("null"))
            + ", \"integrity\": " + integrity + ", \"check\": " + check_text + ", \"verdict\": "
            + np_json_text(verdict) + ", \"lines\": " + lines + ", \"exit\": " + String(code) + "}")
    except problem:
        member_state_free(family, handle)
        raise problem^
    member_state_free(family, handle)
    return text^


def check_model_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != CHECK_MODEL_ADDRESSES or np != CHECK_MODEL_INTS or nf != CHECK_MODEL_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: verification.check_model entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        if operation != CHECK_MODEL_OP_CHECK:
            raise Error("RuntimeError: unknown verification.check_model operation " + String(operation))
        var text = _check_model(a, q)
        var bytes = text.as_bytes()
        var length = len(bytes)
        if not a[unsafe_offset=0] or q[unsafe_offset=0] < length:
            raise Error("RuntimeError: verification.check_model entry: the answer has " + String(length)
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
