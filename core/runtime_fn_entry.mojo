# SPDX-License-Identifier: Apache-2.0
"""THE RUNTIME FUNCTIONS' ENTRY (lane P3-F9, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row F9 and 4): one
Python-free `NativeDescriptorCall`, `mojolearn.runtime.v1`, that answers the top-level runtime functions of `mojolearn`
for a caller of the C library (and so every generated adapter): what this library runs (numeric_mode, vendor,
gpu_arch, gpu_arch_how, runtime_report), the numeric profiles (numeric_profile, set_numeric_profile,
numeric_profiles, numeric_profile_measured: core/numeric_profile_table.mojo) and `digest` of an array.

WHAT "THE PROCESS" IS IN C. The Python functions describe the binary set the Python process loaded. A C library is one
column and one mode (capi/mojolearn_core.h DEVICE AND NUMERIC MODE), so each answer is THIS library's: numeric_mode its
mode (there is no process default mode in C: Q8 of the spec; `default_mode` in the report is the same word), vendor its
compiled vendor ('cpu' for the CPU column), gpu_arch its compiled GPU target (None for the CPU column and for Metal, as
Python answers None on the flat macOS layout and on a CPU-only install). The words come from core/member_used.mojo, the
same tables that answer an estimator's numeric_mode_used / vendor_used, so the two never disagree.

EVERY OUTPUT IS ONE TEXT: the UTF-8 bytes of the Python return value as JSON (a str as a JSON string, None as null, a
dict as an object in Python's key order, a tuple as an array), written into the function's DATA output `value` (dtype
U8; its byte count is the result word). One form for all ten, so an adapter decodes them one way (SHARED NEEDS of
~/mojolearn-evidence/briefs-20261206/p3-f9-RESULT.md: the U8 output dtype and the "json" text marker).

THE OPERATION WORD (RUNTIME_OP_*), THE REQUEST (borrowed until return):
  addresses (RUNTIME_ADDRESSES): 0 the output bytes, 1 text a (a lent TEXT param), 2 text b (0: None), 3 digest's array
  ints (RUNTIME_INTS): 0 the output capacity in bytes, 1 text a's length, 2 text b's length, 3 `use` (0 inference,
            1 training: the schema's enum code), 4 the array's rows, 5 its columns, 6 its dtype (MEMBER_*), 7 its rank
            (1 or 2; the SHARED NEED `rank_pack`: (n,) and (n, 1) hash differently in Python)
  floats: none
  RUNTIME_OP_NUMERIC_MODE 0, _VENDOR 1, _GPU_ARCH 2, _GPU_ARCH_HOW 3, _REPORT 4   no input
  RUNTIME_OP_PROFILE 5            int 3 use
  RUNTIME_OP_SET_PROFILE 6        text a name, int 3 use
  RUNTIME_OP_PROFILES 7           no input
  RUNTIME_OP_MEASURED 8           text a profile, text b vendor (address 0: None)
  RUNTIME_OP_DIGEST 9             address 3, ints 4-7: one array (Python's `digest(array)`)
THE RESULT: the result word is the output's byte count. A capacity below it is refused in words (the output's bound
keeps every answer under it; `runtime_report` and `numeric_profiles` are under 4 KB).

The entry is host code with no kernel: the same on every column and mode (its route row has no column split:
core/function_rows_f9.mojo). Cost: per call one JSON text of at most a few KB (digest: the array hashed once, chunks
in parallel: core/fitted_digest.mojo); asked once per process or per model, never in a loop. Serial by nature except the
digest's chunks.
"""
from std.memory import unsafe_memcpy
from std.sys.info import _accelerator_arch
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_string import unsafe_string_from_utf8_cstr
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.device_route import VENDOR_CPU, VENDOR_METAL, VENDOR_CUDA
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from core.member_used import member_used_mode_name, member_used_vendor_name
from core.member_schema_table import SCHEMA_HASH, SCHEMA_PACKAGE_VERSION
from core.fitted_digest import fitted_digest_hex
from core.native_archive_write import NativeArchiveMember
from core.numeric_profile_table import (
    np_json_text, np_default, np_set_default, np_profiles_json, np_measured_json, NP_USE_INFERENCE, NP_USE_TRAINING,
)

comptime RUNTIME_ABI = "mojolearn.runtime.v1"
comptime RUNTIME_OP_NUMERIC_MODE = 0
comptime RUNTIME_OP_VENDOR = 1
comptime RUNTIME_OP_GPU_ARCH = 2
comptime RUNTIME_OP_GPU_ARCH_HOW = 3
comptime RUNTIME_OP_REPORT = 4
comptime RUNTIME_OP_PROFILE = 5
comptime RUNTIME_OP_SET_PROFILE = 6
comptime RUNTIME_OP_PROFILES = 7
comptime RUNTIME_OP_MEASURED = 8
comptime RUNTIME_OP_DIGEST = 9
#: host_model / host_predict / host_predict_proba (bindings/mojolearn/_host_common.py): owed to lane S1's archive load
#: body (core/schema/functions/host.json `c_pending`); the entry refuses them in the same words if ever reached.
comptime RUNTIME_OP_HOST_MODEL = 10
comptime RUNTIME_OP_HOST_PREDICT = 11
comptime RUNTIME_OP_HOST_PREDICT_PROBA = 12
comptime RUNTIME_OPERATION_COUNT = 13
comptime RUNTIME_HOST_PENDING_TEXT = "NotImplementedError: mojolearn core C API: host_model, host_predict and host_predict_proba read a saved model file through the core's archive load (mojolearn_model_load, lane S1), which this library does not serve yet; a C caller loads the file's bytes with mojolearn_model_load(bytes, length, MOJOLEARN_DEVICE_CPU, ...) on the CPU library once it does"
comptime RUNTIME_ADDRESSES = 4
comptime RUNTIME_INTS = 8
comptime RUNTIME_FLOATS = 0

#: The operation list a later tool reads to generate adapters (code, public name, the float word's parameter).
comptime RUNTIME_OPERATIONS_TEXT = "0 numeric_mode -; 1 vendor -; 2 gpu_arch -; 3 gpu_arch_how -; 4 runtime_report -; 5 numeric_profile -; 6 set_numeric_profile -; 7 numeric_profiles -; 8 numeric_profile_measured -; 9 digest -; 10 host_model -; 11 host_predict -; 12 host_predict_proba -"

#: Python's gpu_arch_how of a CPU-only install (bindings/backend_public_native_door.mojo `_gpu_arch`): the CPU column's
#: library is that install's case.
comptime RUNTIME_CPU_ARCH_HOW = "no GPU binary set loaded (CPU-only install, DEVIATION 2615)"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def runtime_gpu_arch() -> String:
    """This library's compiled GPU target as Python names it ('sm_89', 'gfx942'), "" for None (the CPU column and
    Metal: Python answers None on a CPU-only install and on macOS's flat layout). Read from the compiler's accelerator
    target (std.sys.info `_accelerator_arch`, as core/apple_air.mojo reads it): the part after its vendor prefix, with
    NVIDIA's compute capability spelled 'sm_<n>' (DOUBT in the RESULT: the target string's exact form was not run)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST or MEMBER_ROUTE_VENDOR == VENDOR_CPU or MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        return String("")
    else:
        comptime arch = _accelerator_arch()
        var text = String(arch)
        var colon = text.find(":")
        if colon >= 0:
            var tail = String(text[byte=colon + 1:])  # a slice is copied to a temporary before it replaces its source (AGENTS.md part 6)
            text = tail^
        if MEMBER_ROUTE_VENDOR == VENDOR_CUDA and not text.startswith("sm_"):
            text = "sm_" + text
        return text^


def _json_or_null(text: String) -> String:
    if text.byte_length() == 0:
        return String("null")
    return np_json_text(text)


def runtime_gpu_arch_how() -> String:
    """How this library's GPU target was chosen, as a sentence ("" for None: Metal, as Python's flat layout)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST or MEMBER_ROUTE_VENDOR == VENDOR_CPU:
        return String(RUNTIME_CPU_ARCH_HOW)
    elif MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        return String("")
    else:
        var arch = runtime_gpu_arch()
        return ("this core library was built for " + arch + " (tools/ops/capi_build.sh --target " + arch
            + "); the caller chose it by name (libmojolearn_core_" + arch + "_"
            + member_used_mode_name(MEMBER_ROUTE_MODE) + ")")


def _vendor_how() -> String:
    comptime if MEMBER_ROUTE_COLUMN_HOST or MEMBER_ROUTE_VENDOR == VENDOR_CPU:
        return String("no GPU binary set loaded; the CPU column's core library (libmojolearn_core)")
    else:
        return String("read back from this core library's compiled accelerator target (checks/vendor.mojo "
            + "COMPILED_VENDOR)")


def runtime_report_json() raises -> String:
    """`runtime_report()` of this library, in Python's key order (bindings/backend_public_native_door.mojo
    `_runtime_report`). The keys that describe the Python package's FILES (host_dir, host_families_built, host_paths,
    bindings, harness_source, source_commit, checkout_root, package_dir) answer about this library, which has none of
    those files: null, [] or {}; `fallbacks` is the frozen fallback list (empty). Added for a C caller: `library` (the
    column name, as a refusal names it) and `schema_hash` (mojolearn_core_schema_hash)."""
    var mode = member_used_mode_name(MEMBER_ROUTE_MODE)
    var out = String("{\"version\": ") + np_json_text(String(SCHEMA_PACKAGE_VERSION))
    out += ", \"vendor\": " + np_json_text(member_used_vendor_name(MEMBER_ROUTE_VENDOR))
    out += ", \"numeric_mode\": " + np_json_text(mode)
    out += ", \"default_mode\": " + np_json_text(mode)
    out += ", \"code_mode\": " + np_json_text(mode)
    out += ", \"code_kind\": \"native\""
    out += ", \"cpu_only\": " + (String("true") if MEMBER_ROUTE_COLUMN_HOST else String("false"))
    out += ", \"gpu_arch\": " + _json_or_null(runtime_gpu_arch())
    out += ", \"gpu_arch_how\": " + _json_or_null(runtime_gpu_arch_how())
    out += ", \"host_dir\": null, \"host_families_built\": [], \"host_paths\": {}"
    out += ", \"vendor_how\": " + np_json_text(_vendor_how())
    out += ", \"bindings\": {}, \"fallbacks\": []"
    out += ", \"harness_source\": null, \"source_commit\": null, \"checkout_root\": null, \"package_dir\": null"
    out += ", \"library\": " + np_json_text(member_used_vendor_name(MEMBER_ROUTE_VENDOR) + " " + mode)
    out += ", \"schema_hash\": " + String(SCHEMA_HASH) + "}"
    return out^


def _dtype_word(dtype: Int) raises -> String:
    """NumPy's dtype.str of an array of MEMBER dtype `dtype` (the words core/member_digest.mojo hashes)."""
    if dtype == MEMBER_F32:
        return String("<f4")
    if dtype == MEMBER_F64:
        return String("<f8")
    if dtype == MEMBER_I32:
        return String("<i4")
    if dtype == MEMBER_I64:
        return String("<i8")
    raise Error("TypeError: digest(): an array of dtype code " + String(dtype) + " has no digest word")


def runtime_digest_array(data: Int, rows: Int, cols: Int, dtype: Int, rank: Int) raises -> String:
    """`mojolearn.digest(array)` (bindings/fitted_digest_door.mojo `digest_value_text`): the digest of a `Result`
    whose one field `value_` is the array: its dtype word, its shape ((n,) for rank 1, (n, k) for rank 2) and its
    C-order bytes, hashed in place (row-major: the call body copied a column-major array once)."""
    var width = 8 if dtype == MEMBER_F64 or dtype == MEMBER_I64 else 4
    var shape = List[Int]()
    var strides = List[Int]()
    var count = rows
    if rank == 2:
        shape.append(rows)
        shape.append(cols)
        strides.append(cols * width)
        strides.append(width)
        count = rows * cols
    else:
        shape.append(rows)
        strides.append(width)
    var members = List[NativeArchiveMember]()
    members.append(NativeArchiveMember(String("value_"), _dtype_word(dtype), shape^, strides^, data if count > 0 else 0,
                                       count * width, width, List[UInt8]()))
    return fitted_digest_hex(String("Result"), members)


def _text_at(address: Int, length: Int) -> String:
    """A lent TEXT param's bytes as a String (copied once; the caller's bytes are not NUL-ended)."""
    var bytes = List[UInt8](length=length + 1, fill=0)
    var src = _U8P(unsafe_from_address=address)
    for i in range(length):  # small-loop(the bytes of one profile or vendor name, once per call)
        bytes[i] = src[i]
    var text = unsafe_string_from_utf8_cstr(bytes.unsafe_ptr())
    _ = bytes
    return text^


def _use(word: Int) raises -> Int:
    if word != NP_USE_INFERENCE and word != NP_USE_TRAINING:
        raise Error("RuntimeError: runtime entry: use word " + String(word) + " is not 0 or 1")
    return word


def runtime_answer(operation: Int, a: _IntP, q: _IntP) raises -> String:
    """The JSON text of `operation` (module note) over the request's address and int words."""
    if operation == RUNTIME_OP_NUMERIC_MODE:
        return np_json_text(member_used_mode_name(MEMBER_ROUTE_MODE))
    if operation == RUNTIME_OP_VENDOR:
        return np_json_text(member_used_vendor_name(MEMBER_ROUTE_VENDOR))
    if operation == RUNTIME_OP_GPU_ARCH:
        return _json_or_null(runtime_gpu_arch())
    if operation == RUNTIME_OP_GPU_ARCH_HOW:
        return _json_or_null(runtime_gpu_arch_how())
    if operation == RUNTIME_OP_REPORT:
        return runtime_report_json()
    if operation == RUNTIME_OP_PROFILE:
        return np_json_text(np_default(_use(q[3])))
    # set_numeric_profile's name and numeric_profile_measured's profile are REQUIRED (the call body refuses them
    # missing, in Python's words), so a text address of 0 here is an EMPTY str (an empty String may have no storage):
    # it reaches the registry and is refused there as Python refuses '' (audit P3-F9: was refused here as "not lent")
    if operation == RUNTIME_OP_SET_PROFILE:
        return np_json_text(np_set_default(_text_at(a[1], q[1]) if a[1] else String(""), _use(q[3])))
    if operation == RUNTIME_OP_PROFILES:
        return np_profiles_json()
    if operation == RUNTIME_OP_MEASURED:
        var given = a[2] != 0
        return np_measured_json(_text_at(a[1], q[1]) if a[1] else String(""), given,
                                _text_at(a[2], q[2]) if given else String(""))
    if operation == RUNTIME_OP_DIGEST:
        if q[4] > 0 and not a[3]:
            raise Error("RuntimeError: runtime entry: digest's array is not lent")
        return np_json_text(runtime_digest_array(a[3], q[4], q[5], q[6], q[7]))
    if (operation == RUNTIME_OP_HOST_MODEL or operation == RUNTIME_OP_HOST_PREDICT
            or operation == RUNTIME_OP_HOST_PREDICT_PROBA):
        raise Error(String(RUNTIME_HOST_PENDING_TEXT))
    raise Error("RuntimeError: unknown runtime operation " + String(operation))


def runtime_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != RUNTIME_ADDRESSES or np != RUNTIME_INTS or nf != RUNTIME_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: runtime entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var text = runtime_answer(operation, a, q)
        var bytes = text.as_bytes()
        var length = len(bytes)
        if not a[0] or q[0] < length:
            raise Error("RuntimeError: runtime entry: the answer has " + String(length) + " bytes, the buffer holds "
                + String(q[0]))
        # both pointers untracked from their addresses (core/import_formats_entry.mojo's form)
        var dst = _U8P(unsafe_from_address=a[0])
        var src = _U8P(unsafe_from_address=Int(bytes.unsafe_ptr()))
        unsafe_memcpy(dest=dst, src=src, count=length)
        _ = bytes
        _ = text  # the bytes are read through `src` up to here
        _IntP(unsafe_from_address=result)[] = length
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
