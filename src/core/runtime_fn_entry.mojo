# SPDX-License-Identifier: Apache-2.0
"""THE RUNTIME FUNCTIONS' ENTRY (lane P3-F9, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row F9 and 4): one
Python-free `NativeDescriptorCall`, `mojolearn.runtime.v1`, that answers the top-level runtime functions of `mojolearn`
for a caller of the C library (and so every generated adapter): what this library runs (numeric_mode, vendor,
gpu_arch, gpu_arch_how, runtime_report), the numeric profiles (numeric_profile, set_numeric_profile,
numeric_profiles, numeric_profile_measured: core/numeric_profile_table.mojo), `digest` of an array and (lane misc-b) set_numeric_mode.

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
  addresses (RUNTIME_ADDRESSES, 6): 0 the output bytes, 1 text a (a lent TEXT param), 2 text b (0: None), 3 digest's
            array, 4 / 5 check_verdict's gpu / cpu ARRAY LIST tables (0 for every other op)
  ints (RUNTIME_INTS): 0 the output capacity in bytes, 1 text a's length, 2 text b's length, 3 `use` (0 inference,
            1 training: the schema's enum code), 4 the array's rows, 5 its columns, 6 its dtype (MEMBER_*), 7 its rank
            (1 or 2; the SHARED NEED `rank_pack`: (n,) and (n, 1) hash differently in Python)
  floats: none
  RUNTIME_OP_NUMERIC_MODE 0, _VENDOR 1, _GPU_ARCH 2, _GPU_ARCH_HOW 3, _REPORT 4   no input
  RUNTIME_OP_PROFILE 5            int 3 use
  RUNTIME_OP_SET_PROFILE 6        text a name, int 3 use
  RUNTIME_OP_PROFILES 7           no input
  RUNTIME_OP_MEASURED 8           text a profile, text b vendor (address 0: None)
  RUNTIME_OP_DIGEST 9             address 3, ints 4-7: one array (Python's `digest(array)`); or (lane misc-b2) any
                                  other value: its structure text at address 1 (length int 1) and its arrays in the
                                  ARRAY LIST at address 4 (core/runtime_digest_value.mojo)
  RUNTIME_OP_SET_NUMERIC_MODE 16  text a the mode (address 1 0: None), its length int 1
  RUNTIME_OP_MODE_POLICY_MASK 17  no input: the mode policy mask this library was compiled with (a JSON integer)
  RUNTIME_OP_RESIDENT_OPEN 19     int 8 min_words: the calling thread's resident scope (core/resident_scope.mojo)
  RUNTIME_OP_RESIDENT_CLOSE 20    int 8 the scope's handle
  RUNTIME_OP_RESIDENT_STATS 21    int 8 the scope's handle (-1: the calling thread's open scope)
  RUNTIME_OP_ARRAY_REDUCE 22      address 3 the array, int 8 what, int 9 its dtype, ints 10 .. 18 its rank and extents
                                  (core/array_reduce.mojo)
  RUNTIME_OP_ARRAY_ASTYPE 23      address 3 the array, int 8 the target dtype (MEMBER_*), int 9 its dtype, ints 10 ..
                                  18 its rank and extents; the answer is the converted ELEMENTS (raw bytes, no JSON)
                                  at address 0 (lane thin4-core; core/array_reduce.mojo `array_astype_into`)
  (lane doors-device: ints 8 .. 18 added; RUNTIME_INTS 19 for every op)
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
from core.host_ran import function_ran_on_cpu
from core.native_string import unsafe_string_from_utf8_cstr
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, member_dtype_bytes
from core.launch_log import activity_begin, activity_end
from core.citation_text import citation_text
from core.activity_record import ActivityRecord, ACTIVITY_KIND_LAUNCH
from core.sha256 import sha256_hex, sha256_hex_addr
from core.member_schema_text import schema_float_repr, schema_repr_text
from core.device_route import VENDOR_CPU, VENDOR_METAL, VENDOR_CUDA
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_mode_refusal,
)
from core.member_used import member_used_mode_name, member_used_vendor_name
from core.package_version_read import schema_hash  # the library's schema word, read at run time (no generated module)
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.fitted_digest import fitted_digest_hex
from core.runtime_digest_value import runtime_digest_value, runtime_digest_texts

#: MOJOLEARN_DTYPE_TEXT (capi/mojolearn_core.h; core/result_array.mojo RESULT_DTYPE_TEXT): digest's `value` given as a
#: list of str (lane w669)
comptime _DIGEST_DTYPE_TEXT = 5
from core.native_archive_write import NativeArchiveMember
from core.numeric_profile_table import (
    np_json_text, np_default, np_set_default, np_profiles_json, np_measured_json, NP_USE_INFERENCE, NP_USE_TRAINING,
)
from checks.mode_policy import mode_policy_mask
from core.resident_scope import resident_open, resident_close, resident_stats, resident_active  # doors-device P1
from core.member_abi import MEMBER_SCOPE_NONE
from core.member_dtypes import member_dtype_name, member_dtype_npy
from core.array_reduce import array_reduce_json  # lane doors-device (P11)
from core.array_reduce import array_astype_into  # lane thin4-core (D1 h: Array.astype)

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
#: Ops 10-12 (host_model / host_predict / host_predict_proba) are retired; the three functions were deleted 2026-12-17
#: (one name per feature: load_model(path, device=...) and the loaded model's predict / predict_proba).
#: The numbers stay unused (an operation number is never reused).
# ---- the old package's `check()` through C (decision (s); audit-p3-f9 "LEFT: check", its design's two runtime ops; lane
# W2-CORE): the activity record (core/launch_log.mojo, the same switch and record `python -m mojolearn verify` reads) and
# ONE body for the verdict over two sides' outputs (bindings/mojolearn/_check_both.py `compare` / `describe_output`). The
# driver (two libraries, save -> load, the same call on each side) is the adapter template's until a core library can
# load its sibling (spec Q5)
comptime RUNTIME_OP_ACTIVITY_BEGIN = 13
comptime RUNTIME_OP_ACTIVITY_END = 14
comptime RUNTIME_OP_CHECK_VERDICT = 15
#: set_numeric_mode (lane misc-b, 2026-12-07; was AO under spec Q8): Python's contract (validate the name, answer the
#: previous default) over the library's one mode rule (core/member_route_rule.mojo `member_route_mode_refusal`)
comptime RUNTIME_OP_SET_NUMERIC_MODE = 16
#: mode_policy_mask (lane old-python-tools G1, 2026-12-08): the old binding's export `mojolearn_mode_policy_mask`
#: (bindings/_mojolearn.mojo `mojolearn_mode_policy_mask_binding`), now this library's: checks/mode_policy.mojo
#: MODE_POLICY_MASK of the build, bit i = row i relaxed, 0 in every identical build (its comptime assert). Read by
#: tools/mode_policy_bounds.py `wheel_policy_mask` for a fast column. A comptime value: no lookup per call.
comptime RUNTIME_OP_MODE_POLICY_MASK = 17
#: cite (Andrew, 2026-12-08): the citation text of this library as a JSON string (core/citation_text.mojo: the paper's
#: BibTeX entry, then a software entry with this library's version and the software concept DOI); no arguments
comptime RUNTIME_OP_CITE = 18
#: THE CALLER-HELD RESIDENT SCOPE (lane doors-device, P1; core/resident_scope.mojo): resident_open (int 8 min_words:
#: the handle as a JSON integer), resident_close (int 8 the handle: true), resident_stats (int 8 the handle, -1 this
#: thread's open one: {prefix: [uploads, hits]} or null)
comptime RUNTIME_OP_RESIDENT_OPEN = 19
comptime RUNTIME_OP_RESIDENT_CLOSE = 20
comptime RUNTIME_OP_RESIDENT_STATS = 21
#: array_reduce (lane doors-device, P11; core/array_reduce.mojo): the array at address 3, its dtype int 9, its rank
#: int 10 and extents ints 11 .. 18 (one [rank, extents] block), what int 8 (0 min, 1 max, 2 sum, 3 argmax)
comptime RUNTIME_OP_ARRAY_REDUCE = 22
#: array_astype (lane thin4-core, D1 (h): was python_capi Array.astype's element loop): the array at address 3 (dtype
#: int 9, rank int 10, extents ints 11 .. 18, as array_reduce), the target dtype int 8; its answer is the converted
#: elements' bytes written at address 0 (capacity int 0), not a JSON text (`runtime_entry_v1`)
comptime RUNTIME_OP_ARRAY_ASTYPE = 23
#: get_config / set_config (lane w818): scikit-learn's settings as this library holds them, a JSON object of fixed values
#: (RUNTIME_CONFIG below). Nothing here is settable: set_config's schema refuses every setting by name, and a call that
#: names none answers null, as scikit-learn's returns None
comptime RUNTIME_OP_GET_CONFIG = 24
comptime RUNTIME_OP_SET_CONFIG = 25
comptime RUNTIME_OPERATION_COUNT = 26
comptime _I_RESIDENT = 8
comptime _I_REDUCE_WHAT = 8
comptime _I_REDUCE_DTYPE = 9
comptime _I_REDUCE_RANK = 10
comptime _I_REDUCE_EXTENTS = 11
#: check_verdict's two ARRAY LISTs (core/function_call.mojo's table: unnamed, any_rank items of 4 words: address, cols,
#: dtype, shape block) at addresses 4 (the gpu side's outputs) and 5 (the cpu side's). Lane GENFIX3: every op's request
#: has the 6 addresses (RUNTIME_ADDRESSES; the other ops leave 4 and 5 zero), one layout for the table's rows
#: (core/schema/functions/runtime.json, host.json); W2-CORE's second count RUNTIME_ADDRESSES_CHECK is gone
#: The format word of the activity record (bindings/_mojolearn_core_host.mojo `activity_end_binding`, read by
#: _check_both.py ACTIVITY_FORMAT)
comptime RUNTIME_ACTIVITY_FORMAT = "mojolearn-activity-record/1"
#: _check_both.py HEAD_VALUES: the first values a side's output is described by
comptime RUNTIME_HEAD_VALUES = 4
comptime RUNTIME_ADDRESSES = 6
#: lane doors-device: 8 -> 19 (ints 8 .. 18: the resident scope's word, array_reduce's what, dtype, rank and extents);
#: every runtime.json row's "ints" says 19
comptime RUNTIME_INTS = 19
comptime RUNTIME_FLOATS = 0

#: The operation list a later tool reads to generate adapters (code, public name, the float word's parameter).
comptime RUNTIME_OPERATIONS_TEXT = "0 numeric_mode -; 1 vendor -; 2 gpu_arch -; 3 gpu_arch_how -; 4 runtime_report -; 5 numeric_profile -; 6 set_numeric_profile -; 7 numeric_profiles -; 8 numeric_profile_measured -; 9 digest -; 10 host_model -; 11 host_predict -; 12 host_predict_proba -; 13 diagnostics.activity_begin -; 14 diagnostics.activity_end -; 15 check_verdict -; 16 set_numeric_mode -; 17 diagnostics.mode_policy_mask -; 18 cite -; 19 resident_open -; 20 resident_close -; 21 resident_stats -; 22 array_reduce -; 23 array_astype -; 24 get_config -; 25 set_config -"

#: get_config's answer: scikit-learn 1.9.1's keys that say something about this library, with what it does: every input is
#: tested for NaN and infinity where the function refuses them, metrics.pairwise_distances_chunked's working_memory is
#: 1024 MiB unless the call says otherwise (spatial/distance_fn_entry.mojo), a transformer answers arrays, estimators
#: take no routed metadata, and every parameter is checked
comptime RUNTIME_CONFIG = (
    '{"assume_finite": false, "working_memory": 1024, "transform_output": "default", '
    + '"enable_metadata_routing": false, "skip_parameter_validation": false}'
)

#: Python's gpu_arch_how of a CPU-only install (bindings/backend_public_native_door.mojo `_gpu_arch`): the CPU column's
#: library is that install's case.
comptime RUNTIME_CPU_ARCH_HOW = "no GPU binary set loaded (CPU-only install)"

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
        return String("read back from this core library's compiled accelerator target")


def runtime_report_json() raises -> String:
    """`runtime_report()` of this library, in Python's key order (bindings/backend_public_native_door.mojo
    `_runtime_report`). The keys that describe the Python package's FILES (host_dir, host_families_built, host_paths,
    bindings, harness_source, source_commit, checkout_root, package_dir) answer about this library, which has none of
    those files: null, [] or {}; `fallbacks` is the frozen fallback list (empty). Added for a C caller: `library` (the
    column name, as a refusal names it) and `schema_hash` (mojolearn_core_schema_hash)."""
    var mode = member_used_mode_name(MEMBER_ROUTE_MODE)
    var out = String("{\"version\": ") + np_json_text(package_version())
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
    out += ", \"schema_hash\": " + String(schema_hash()) + "}"
    return out^


def _dtype_word(dtype: Int) raises -> String:
    """NumPy's dtype.str of an array of MEMBER dtype `dtype` (the words core/member_digest.mojo hashes: the one table)."""
    if dtype > MEMBER_I64:
        raise Error("TypeError: digest(): an array of dtype code " + String(dtype) + " has no digest word")
    return member_dtype_npy(dtype)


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
        bytes[i] = src[unsafe_offset=i]
    var text = unsafe_string_from_utf8_cstr(bytes.unsafe_ptr())
    _ = bytes
    return text^


def _use(word: Int) raises -> Int:
    if word != NP_USE_INFERENCE and word != NP_USE_TRAINING:
        raise Error("RuntimeError: runtime entry: use word " + String(word) + " is not 0 or 1")
    return word


def runtime_set_numeric_mode(given: Bool, mode: String) raises -> String:
    """`set_numeric_mode(mode)` of this library (bindings/backend_public_native_door.mojo:485-520): the previous
    default as a JSON string. None (`given` False) keeps it; a name is stripped and lower-cased, then checked in the
    door's words; a name this library serves (its own mode; `fast` of an identical library, which its identical
    kernels answer) is accepted, `identical` of a fast library is refused naming the identical one
    (core/member_route_rule.mojo `member_route_mode_refusal`, the rule every numeric_mode= of this library follows).
    A C library has no process default to change: the previous default is this library's mode, before and after.
    Once per call; no loop."""
    var previous = member_used_mode_name(MEMBER_ROUTE_MODE)
    if not given:
        return np_json_text(previous)
    var requested = String(mode.strip()).lower()
    if requested != "identical" and requested != "fast":
        # lane misc-b2: the door's repr of the stripped, lower-cased name (so '' reads numeric_mode='', and a name
        # holding a quote is quoted as Python quotes it); '' given reaches here as an empty text (a lent empty text
        # has a non-zero address: WIRING W-EMPTY-TEXT of misc-b2-RESULT.md), never as None
        raise Error("ValueError: mojolearn: numeric_mode=" + schema_repr_text(requested)
            + "; it must be 'fast', or 'identical' (the default)")
    var refused = member_route_mode_refusal(1 if requested == "identical" else 0)
    if refused.byte_length() > 0:
        raise Error(refused)
    return np_json_text(previous)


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
        return np_json_text(np_default(_use(q[unsafe_offset=3])))
    # set_numeric_profile's name and numeric_profile_measured's profile are REQUIRED (the call body refuses them
    # missing, in Python's words), so a text address of 0 here is an EMPTY str (an empty String may have no storage):
    # it reaches the registry and is refused there as Python refuses '' (audit P3-F9: was refused here as "not lent")
    if operation == RUNTIME_OP_SET_PROFILE:
        return np_json_text(np_set_default(_text_at(a[unsafe_offset=1], q[unsafe_offset=1]) if a[unsafe_offset=1] else String(""), _use(q[unsafe_offset=3])))
    if operation == RUNTIME_OP_PROFILES:
        return np_profiles_json()
    if operation == RUNTIME_OP_MEASURED:
        var given = a[unsafe_offset=2] != 0
        return np_measured_json(_text_at(a[unsafe_offset=1], q[unsafe_offset=1]) if a[unsafe_offset=1] else String(""), given,
                                _text_at(a[unsafe_offset=2], q[unsafe_offset=2]) if given else String(""))
    if operation == RUNTIME_OP_DIGEST:
        if a[unsafe_offset=1] != 0:
            # lane misc-b2: any other value (a scalar, a text, None, a container, a result object, arrays inside it):
            # its structure text at address 1 (length int 1) and its arrays in the ARRAY LIST at address 4
            # (core/runtime_digest_value.mojo, Python's walk); a structure text is never empty
            return np_json_text(runtime_digest_value(a[unsafe_offset=1], q[unsafe_offset=1], a[unsafe_offset=4]))
        if q[unsafe_offset=4] > 0 and not a[unsafe_offset=3]:
            raise Error("RuntimeError: runtime entry: digest's array is not lent")
        if q[unsafe_offset=6] == _DIGEST_DTYPE_TEXT:
            # lane w669 (task L2 (B)): a LIST OF STR given as a TEXT array (every language's list of str where an
            # array goes): THE TEXT DIGEST, Python's digest of the same list (core/runtime_digest_value.mojo
            # `runtime_digest_texts`); its value count is its first extent (a TEXT array is [values], or rank 2
            # [values, bytes] / the labels' [values, 1]: core/function_call.mojo THE LAYOUT; a list has one axis). One
            # compare for every other array. (audit lane w669a: a rank-2 [values, bytes] array's byte count bounds the
            # read, by THE LAYOUT's own rule, cols >= rows; was read unbounded)
            var limit = q[unsafe_offset=5] if q[unsafe_offset=7] == 2 and q[unsafe_offset=5] >= q[unsafe_offset=4] else -1
            return np_json_text(runtime_digest_texts(a[unsafe_offset=3], q[unsafe_offset=4], limit))
        return np_json_text(runtime_digest_array(a[unsafe_offset=3], q[unsafe_offset=4], q[unsafe_offset=5], q[unsafe_offset=6], q[unsafe_offset=7]))
    if operation == RUNTIME_OP_ACTIVITY_BEGIN:
        activity_begin()
        return String("true")
    if operation == RUNTIME_OP_ACTIVITY_END:
        return runtime_activity_json(activity_end())
    if operation == RUNTIME_OP_CHECK_VERDICT:
        return runtime_check_verdict(a[unsafe_offset=4], a[unsafe_offset=5])
    if operation == RUNTIME_OP_SET_NUMERIC_MODE:
        # address 0 is None (keep the default); a given text, '' included, is lent at a non-zero address (lane
        # misc-b2: core/function_call.mojo lends an empty given TEXT at a real address, WIRING W-EMPTY-TEXT), so ''
        # is refused as Python refuses it
        return runtime_set_numeric_mode(a[unsafe_offset=1] != 0, _text_at(a[unsafe_offset=1], q[unsafe_offset=1]) if a[unsafe_offset=1] else String(""))
    if operation == RUNTIME_OP_MODE_POLICY_MASK:
        return String(mode_policy_mask())
    if operation == RUNTIME_OP_CITE:
        return np_json_text(citation_text())
    if operation == RUNTIME_OP_RESIDENT_OPEN:
        return String(resident_open(q[unsafe_offset=_I_RESIDENT]))
    if operation == RUNTIME_OP_RESIDENT_CLOSE:
        resident_close(q[unsafe_offset=_I_RESIDENT])
        return String("true")
    if operation == RUNTIME_OP_RESIDENT_STATS:
        return runtime_resident_stats_json(q[unsafe_offset=_I_RESIDENT])
    if operation == RUNTIME_OP_ARRAY_REDUCE:
        var extents = _IntP(unsafe_from_address=Int(q) + _I_REDUCE_EXTENTS * 8)
        return array_reduce_json(a[unsafe_offset=3], q[unsafe_offset=_I_REDUCE_DTYPE], q[unsafe_offset=_I_REDUCE_RANK], extents, q[unsafe_offset=_I_REDUCE_WHAT])
    if operation == RUNTIME_OP_GET_CONFIG:
        return String(RUNTIME_CONFIG)
    if operation == RUNTIME_OP_SET_CONFIG:
        return String("null")
    raise Error("RuntimeError: unknown runtime operation " + String(operation))


def runtime_resident_stats_json(scope: Int) raises -> String:
    """resident_stats(scope) as JSON: {prefix: [uploads, hits]} per cache of the scope, in creation order (the old
    block's `resident.stats()`, a dict of (uploads, hits) tuples), null when the calling thread has no open scope and
    none is named. Once per call."""
    if scope < 0 and resident_active() == MEMBER_SCOPE_NONE:
        return String("null")
    var counts = resident_stats(scope)
    var out = String("{")
    for i in range(len(counts)):  # small-loop(the scope's caches: one per family and mode)
        out += (", " if i > 0 else "") + np_json_text(counts[i].prefix) + ": [" + String(counts[i].uploads) + ", " + String(
            counts[i].hits) + "]"
    return out + "}"


def runtime_activity_json(r: ActivityRecord) -> String:
    """The activity record as JSON in the keys and order of the Python binding's dict (bindings/_mojolearn_core_host.mojo
    `activity_end_binding`: format, the counts, launch_names / host_names as [{"name", "count"}] rows). Once per read."""
    var out = String("{\"format\": ") + np_json_text(String(RUNTIME_ACTIVITY_FORMAT))
    out += ", \"launches\": " + String(r.launches)
    out += ", \"upload_calls\": " + String(r.upload_calls) + ", \"upload_bytes\": " + String(r.upload_bytes)
    out += ", \"download_calls\": " + String(r.download_calls) + ", \"download_bytes\": " + String(r.download_bytes)
    out += ", \"host_splits\": " + String(r.host_splits) + ", \"host_tasks\": " + String(r.host_tasks)
    out += ", \"host_tasks_widest\": " + String(r.host_tasks_widest) + ", \"host_entries\": " + String(r.host_entries)
    out += ", \"names_dropped\": " + String(r.names_dropped)
    var kernels = String("[")
    var routines = String("[")
    for i in range(len(r.names)):  # small-loop(the record's named rows: at most 64)
        var row = "{\"name\": " + np_json_text(r.names[i]) + ", \"count\": " + String(r.counts[i]) + "}"
        if r.kinds[i] == ACTIVITY_KIND_LAUNCH:
            kernels += (", " if kernels.byte_length() > 1 else "") + row
        else:
            routines += (", " if routines.byte_length() > 1 else "") + row
    out += ", \"launch_names\": " + kernels + "], \"host_names\": " + routines + "]}"
    return out^


struct RuntimeSide(Movable):
    """One side's outputs from its ARRAY LIST table: per output its address, dtype and shape."""
    var address: List[Int]
    var dtype: List[Int]
    var shape: List[List[Int]]

    def __init__(out self):
        self.address = List[Int]()
        self.dtype = List[Int]()
        self.shape = List[List[Int]]()


def _side_of(table: Int) raises -> RuntimeSide:
    """The outputs a side's table lends (core/function_call.mojo's ARRAY LIST, unnamed any_rank items: address, cols,
    MEMBER dtype, the 9-word shape block). Address 0: no output."""
    var side = RuntimeSide()
    if table == 0:
        return side^
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table)
    var n = Int(w[unsafe_offset=0])
    for i in range(n):  # small-loop(one side's outputs)
        var item = 1 + 4 * i
        side.address.append(Int(w[unsafe_offset=item]))
        side.dtype.append(Int(w[unsafe_offset=item + 2]))
        var block = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(w[unsafe_offset=item + 3]))
        var dims = List[Int]()
        for axis in range(Int(block[unsafe_offset=0])):  # small-loop(the output's axes: at most 8)
            dims.append(Int(block[unsafe_offset=1 + axis]))
        side.shape.append(dims^)
    return side^


def _np_dtype(code: Int) raises -> String:
    """numpy's str(dtype) of a MEMBER dtype code (_check_both.py `describe_output`)."""
    if code > MEMBER_U8:
        raise Error("TypeError: check_verdict(): an output of dtype code " + String(code) + " has no numpy name here")
    return member_dtype_name(code)


def _shape_tuple(dims: List[Int]) -> String:
    """Python's str(tuple(shape)): "()", "(n,)", "(n, m)"."""
    if len(dims) == 1:
        return "(" + String(dims[0]) + ",)"
    var text = String("(")
    for k in range(len(dims)):  # small-loop(the output's axes)
        text += (", " if k > 0 else "") + String(dims[k])
    return text + ")"


def _count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(the output's axes)
        n *= dims[k]
    return n


def _value_repr(address: Int, code: Int, i: Int) -> String:
    """Python's repr of element i (numpy's `.item()`: a float64 of a float32 value, an int)."""
    if code == MEMBER_F32:
        return schema_float_repr(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]))
    if code == MEMBER_F64:
        return schema_float_repr(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i])
    if code == MEMBER_I32:
        return String(Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]))
    if code == MEMBER_I64:
        return String(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]))
    return String(Int(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]))


def runtime_describe_output(side: RuntimeSide, k: Int) raises -> String:
    """_check_both.py `describe_output` of output k as JSON: shape, dtype, the SHA-256 of its bytes, its first values."""
    var item = member_dtype_bytes(side.dtype[k])
    var n = _count(side.shape[k])
    var shape = String("[")
    for a in range(len(side.shape[k])):  # small-loop(the output's axes)
        shape += (", " if a > 0 else "") + String(side.shape[k][a])
    var head = String("[")
    for i in range(min(n, RUNTIME_HEAD_VALUES)):  # small-loop(the first values)
        head += (", " if i > 0 else "") + np_json_text(_value_repr(side.address[k], side.dtype[k], i))
    return ("{\"shape\": " + shape + "], \"dtype\": " + np_json_text(_np_dtype(side.dtype[k])) + ", \"sha256\": "
        + np_json_text(sha256_hex_addr(side.address[k], n * item)) + ", \"head\": " + head + "]}")


def runtime_outputs_digest(side: RuntimeSide) raises -> String:
    """_check_both.py `outputs_digest`: SHA-256 over each output's dtype name, its shape tuple and its bytes, in order
    (the bytes copied once into one buffer: once per check)."""
    var data = List[UInt8]()
    for k in range(len(side.address)):  # small-loop(one side's outputs)
        # lane AUDIT-W2-CORE: the texts are held in locals before their bytes are read (a Span of a temporary String
        # outlives it)
        var name_text = _np_dtype(side.dtype[k])
        var name = name_text.as_bytes()
        for b in range(len(name)):  # small-loop(the dtype name's bytes)
            data.append(name[b])
        var tup_text = _shape_tuple(side.shape[k])
        var tup = tup_text.as_bytes()
        for b in range(len(tup)):  # small-loop(the shape's bytes)
            data.append(tup[b])
        var count = _count(side.shape[k]) * member_dtype_bytes(side.dtype[k])
        if count > 0:
            # one side's output bytes, ONE copy per output (lane care-members: was one append call per byte, the list
            # regrown as it went); the same bytes in the same order
            var at = len(data)
            data.resize(at + count, UInt8(0))
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()) + at),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=side.address[k]), count=count)
    return sha256_hex(data)


def runtime_check_verdict(gpu_table: Int, cpu_table: Int) raises -> String:
    """THE VERDICT over two sides' outputs (bindings/mojolearn/_check_both.py `compare`, one body for every adapter):
    MATCH when the two sides' output digests are equal, else MISMATCH with the first difference (the output count, a
    dtype, a shape, or the first element whose BYTES differ: -0.0 against 0.0 and two NaN payloads differ), plus each
    side's outputs described (`describe_output`). JSON: {"verdict", "match", "outputs", "elements", "first", "gpu",
    "cpu"}. Once per check."""
    return runtime_check_verdict_of(_side_of(gpu_table), _side_of(cpu_table))


def runtime_check_verdict_of(gpu: RuntimeSide, cpu: RuntimeSide) raises -> String:
    """The verdict of `runtime_check_verdict` over two sides already read (lane misc-b: core/check_entry.mojo's
    driver hands its two sides' outputs here, so the verdict has ONE body). Once per check."""
    var matched = runtime_outputs_digest(gpu) == runtime_outputs_digest(cpu)
    var elements = 0
    for k in range(len(gpu.address)):  # small-loop(the gpu side's outputs)
        elements += _count(gpu.shape[k])
    var first = String("null")
    if not matched:
        if len(gpu.address) != len(cpu.address):
            first = ("{\"why\": \"count\", \"gpu\": " + String(len(gpu.address)) + ", \"cpu\": " + String(len(cpu.address))
                + "}")
        else:
            for k in range(len(gpu.address)):  # small-loop(the outputs, to the first difference)
                if gpu.dtype[k] != cpu.dtype[k]:
                    first = ("{\"why\": \"dtype\", \"output\": " + String(k) + ", \"gpu\": " + np_json_text(_np_dtype(
                        gpu.dtype[k])) + ", \"cpu\": " + np_json_text(_np_dtype(cpu.dtype[k])) + "}")
                    break
                var same_shape = len(gpu.shape[k]) == len(cpu.shape[k])
                for a in range(len(gpu.shape[k]) if same_shape else 0):  # small-loop(the axes)
                    same_shape = same_shape and gpu.shape[k][a] == cpu.shape[k][a]
                if not same_shape:
                    first = "{\"why\": \"shape\", \"output\": " + String(k) + "}"
                    break
                var item = member_dtype_bytes(gpu.dtype[k])
                var n = _count(gpu.shape[k])
                var g = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=gpu.address[k])
                var c = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=cpu.address[k])
                var at = -1
                for i in range(n):  # the outputs' elements to the first byte difference (a verification tool)
                    for b in range(item):  # small-loop(one element's bytes)
                        if g[unsafe_offset=i * item + b] != c[unsafe_offset=i * item + b]:
                            at = i
                            break
                    if at >= 0:
                        break
                if at >= 0:
                    var index = String("[")
                    var rest = at
                    var strides = List[Int](length=len(gpu.shape[k]), fill=1)
                    for a in range(len(gpu.shape[k]) - 2, -1, -1):  # small-loop(the axes: unravel's strides)
                        strides[a] = strides[a + 1] * gpu.shape[k][a + 1]
                    for a in range(len(gpu.shape[k])):  # small-loop(the axes)
                        index += (", " if a > 0 else "") + String(rest // strides[a])
                        rest = rest % strides[a]
                    first = ("{\"why\": \"value\", \"output\": " + String(k) + ", \"flat\": " + String(at) + ", \"index\": "
                        + index + "], \"gpu\": " + np_json_text(_value_repr(gpu.address[k], gpu.dtype[k], at))
                        + ", \"cpu\": " + np_json_text(_value_repr(cpu.address[k], cpu.dtype[k], at)) + "}")
                    break
    var out = String("{\"verdict\": ") + np_json_text(String("MATCH") if matched else String("MISMATCH"))
    out += ", \"match\": " + (String("true") if matched else String("false"))
    out += ", \"outputs\": " + String(len(gpu.address)) + ", \"elements\": " + String(elements)
    out += ", \"first\": " + first
    var gpu_described = String("[")
    for k in range(len(gpu.address)):  # small-loop(the gpu side's outputs)
        gpu_described += (", " if k > 0 else "") + runtime_describe_output(gpu, k)
    var cpu_described = String("[")
    for k in range(len(cpu.address)):  # small-loop(the cpu side's outputs)
        cpu_described += (", " if k > 0 else "") + runtime_describe_output(cpu, k)
    out += ", \"gpu\": " + gpu_described + "], \"cpu\": " + cpu_described + "]}"
    return out^


@always_inline
def _sets_a_word(operation: Int) -> Bool:
    """Whether `operation` changes the library's state and answers nothing a caller computes with (the setters, the
    activity record's switch, the resident scope's open and close): the other operations answer a value."""
    return (operation == RUNTIME_OP_SET_PROFILE or operation == RUNTIME_OP_ACTIVITY_BEGIN
            or operation == RUNTIME_OP_ACTIVITY_END or operation == RUNTIME_OP_SET_NUMERIC_MODE
            or operation == RUNTIME_OP_MODE_POLICY_MASK or operation == RUNTIME_OP_RESIDENT_OPEN
            or operation == RUNTIME_OP_RESIDENT_CLOSE or operation == RUNTIME_OP_SET_CONFIG)


def runtime_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        # 6 addresses for every op (check_verdict's two side tables at 4 and 5; lane GENFIX3: one request layout)
        if (na != RUNTIME_ADDRESSES or np != RUNTIME_INTS or nf != RUNTIME_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: runtime entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        if operation == RUNTIME_OP_ARRAY_ASTYPE:
            # lane thin4-core: the converted elements straight into the caller's output (no JSON, no copy); one
            # compare for every other op
            var extents = _IntP(unsafe_from_address=Int(q) + _I_REDUCE_EXTENTS * 8)
            _IntP(unsafe_from_address=result)[] = function_ran_on_cpu(array_astype_into(
                a[unsafe_offset=3], q[unsafe_offset=_I_REDUCE_DTYPE], q[unsafe_offset=_I_REDUCE_RANK], extents, q[unsafe_offset=_I_REDUCE_WHAT], a[unsafe_offset=0], q[unsafe_offset=0]))
            return 0
        var text = runtime_answer(operation, a, q)
        var bytes = text.as_bytes()
        var length = len(bytes)
        if not a[unsafe_offset=0] or q[unsafe_offset=0] < length:
            raise Error("RuntimeError: runtime entry: the answer has " + String(length) + " bytes, the buffer holds "
                + String(q[unsafe_offset=0]))
        # both pointers untracked from their addresses (core/import_formats_entry.mojo's form)
        var dst = _U8P(unsafe_from_address=a[unsafe_offset=0])
        var src = _U8P(unsafe_from_address=Int(bytes.unsafe_ptr()))
        unsafe_memcpy(dest=dst, src=src, count=length)
        _ = bytes
        _ = text  # the bytes are read through `src` up to here
        # lane w930 (lane w923a's need 4): an answer read or made from the host's own words says where it ran
        # (core/host_ran.mojo AN ENTRY THAT MINTS NO RESULT); an operation that only sets a word answers as before
        _IntP(unsafe_from_address=result)[] = length if _sets_a_word(operation) else function_ran_on_cpu(length)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
