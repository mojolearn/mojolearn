#!/usr/bin/env python3
"""THE C HEADER MIRRORS THE MOJO CONSTANTS (lane CAPI, 2026-12-05).

Read-only, source text only (imports nothing of the package, runs no compiler). rc 0 clean, rc 1 with one
line per problem, rc 2 when a file it reads is missing. Run from anywhere inside the worktree.

capi/mojolearn_core.h restates, as `#define`s, numbers the core defines in Mojo. This check fails when one
differs or is missing, so the header cannot drift:

    MOJOLEARN_FAMILY_<N>   == MEMBER_FAMILY_<N>   core/member_families.mojo   (complete both ways)
    MOJOLEARN_OP_<N>       == MEMBER_OP_<N>       core/member_abi.mojo        (complete both ways)
    MOJOLEARN_DTYPE_<N>    == MEMBER_<N>          core/member_abi.mojo        (F32 F64 I32 I64 U8)
    MOJOLEARN_BLOCK_<N>    == MEMBER_BLOCK_<N>    core/member_abi.mojo
    MOJOLEARN_CAN_<N>      == MEMBER_CAN_<N>      core/member_abi.mojo
    MOJOLEARN_BORROWS_FIT / _GIL_FREE / _IMPORT_DONE / _STATE_LOCKED == MEMBER_BORROWS_FIT / _GIL_FREE / _IMPORT_DONE
                           / _STATE_LOCKED
    MOJOLEARN_DEVICE_<N>   == DEVICE_<N>          core/device_route.mojo (MOJOLEARN_DEVICE_DEFAULT == DEVICE_INSTALL)
    MOJOLEARN_VENDOR_<N>   == VENDOR_<N>          core/device_route.mojo (ABI 7)
    MOJOLEARN_MODE_FAST / _IDENTICAL == NUMERIC_FAST / NUMERIC_IDENTICAL checks/numerics.mojo; MOJOLEARN_MODE_DEFAULT
                           == MEMBER_ROUTE_MODE_DEFAULT core/member_route_rule.mojo (ABI 7)
    MOJOLEARN_VALUE_<N>    == SCHEMA_VALUE_<N>    core/member_schema_types.mojo (ABI 8: every kind has its define)
    MOJOLEARN_INPUT_<N> / _OUTPUT_<N> / _ROLE_<N> == SCHEMA_INPUT_<N> / ... core/member_schema_types.mojo
    MOJOLEARN_LAYOUT_<N>   == MEMBER_LAYOUT_<N>   core/member_host_door.mojo (the cast's layout flag)
    MOJOLEARN_CLASSES_<N>  == MEMBER_CLASSES_<N>  core/member_labels_types.mojo (numeric labels the core encodes)
    MOJOLEARN_CORE_ABI_VERSION == CAPI_ABI_VERSION capi/capi_abi.mojo
    MOJOLEARN_RESULT_FIELD_WORDS / _READ_WORDS == _RESULT_FIELD_WORDS / _READ_WORDS capi/result_c.mojo;
                           MOJOLEARN_FEATURES_VECTOR == _CAPI_FEATURES_VECTOR capi/mojolearn_core_capi.mojo (2026-12-15)
(Since 2026-12-15 tools/ops/gen_core_header.py WRITES each such define's value from the constant `mirror` names: the
template capi/mojolearn_core.h.in holds `@mojo` in its place, so a constant is typed once, in Mojo; this check still
reads the generated header and compares, and pins the contract numbers below.)
    MOJOLEARN_QUERY_MASK / _X_STEPS_SHIFT == CAPI_QUERY_MASK / CAPI_X_STEPS_SHIFT capi/capi_abi.mojo (ABI 8: the
                           caller's fields of a fit's / call's flags)
    MOJOLEARN_SCHEMA_HASH (capi/mojolearn_estimators.h) == SCHEMA_HASH core/member_schema_hash.mojo
    ABI 9 (lane P3-W1): MOJOLEARN_HANDLE_<N> == SCHEMA_HANDLE_<N>; MOJOLEARN_DTYPE_TEXT == SCHEMA_DTYPE_TEXT
                           core/member_schema_types.mojo; MOJOLEARN_FUNCTION_<N> == FUNCTION_<N> and
                           MOJOLEARN_OUTPUT_KIND_<N> == FUNCTION_OUTPUT_<N> core/function_call.mojo;
                           MOJOLEARN_VALUE_TENSORS, _DTYPE_F16 / _BF16, _ARRAY_INOUT, _FUNCTION_SIZE_WORDS ==
                           CAPI_* capi/capi_abi.mojo (words the core has no constant for yet)

    lane P3-W1B: MOJOLEARN_STAGE_<N> / _SCORE_<N> == SCHEMA_STAGE_<N> / SCHEMA_SCORE_<N>; every SCHEMA_OUTPUT_ /
                           _ROLE_ / _STAGE_ / _SCORE_ word has its define (MOJOLEARN_OUTPUT_RESULT was missing);
                           core/member_labels_types.mojo MEMBER_LABELS_TEXT == MOJOLEARN_DTYPE_TEXT; and EVERY code of the
                           manifest capi/mojolearn_api.json (value_kinds, estimator_list_words, stages, inputs,
                           outputs, roles, scores, device_codes, mode_codes, classes_labels, abi_version) equals the
                           header define of its name, both ways (`manifest_problems`)

    pass 3 wave 1 (lane W1C-GEN): MOJOLEARN_VALUE_INTEGERS / _TEXTS / _SIZE_FIT_OUTPUT == CAPI_* capi/capi_abi.mojo;
                           MOJOLEARN_LAYOUT_SPARSE / MOJOLEARN_SPARSE_<N> == MEMBER_LAYOUT_SPARSE / MEMBER_SPARSE_<N>
                           core/member_csr_input.mojo; REQUIRED_ENTRIES are declared

    ABI 12 (lane CORE-VERIFY): MOJOLEARN_VERIFY_<N> == VERIFY_<N> core/verify_types.mojo; the manifest's verify_kinds /
                           verify_outcomes / verify_flags / verify_all against them; the verify entries are REQUIRED

    ABI 13 (lane wire-gen, wave 1; docs/plans/WIRE_WAVE1_CONTRACT.md A7): WAVE1_DEFINES pins the version 13, the
                           family numbers 54, 56, 62-72, 76, 77 and COUNT 78, MOJOLEARN_VALUE_TENSORS 10 (now taken:
                           the manifest's value_kinds must carry it) and MOJOLEARN_VALUE_BYTES 15 (== SCHEMA_VALUE_BYTES)

    ABI 14 (lane wire5-gen; docs/plans/WIRE_MOVE_CONTRACT.md): MOVE_DEFINES pins the version 14 and the move lanes'
                           numbers; MOJOLEARN_LAYOUT_STRIDED / _STRIDED_* / _DTYPE_BOOL .. _DATETIME == ADMIT_* of
                           core/admission_array.mojo, _LAYOUT_Y_MATRIX == MEMBER_Y_MATRIX and _PRESENT_<N> == PRESENT_<N>
                           core/member_present.mojo, _CALL_FORM_<N> == PRESENT_CALL_<N> core/member_present_entry.mojo,
                           _RESULT_FORM_<N> == RESULT_FORM_<N> core/member_result.mojo, _VALUE_TREE / _TREE_<N> ==
                           SCHEMA_VALUE_TREE / TREE_<N> core/member_param_tree.mojo; the ten new entries are REQUIRED

and the functions: the INTERNAL entries named in INTERNAL_EXPORTS (the evidence tests' entries) are exported by
capi/mojolearn_core_capi.mojo with their count and carried by neither the header nor the manifest, and the header
declares every REQUIRED_ENTRIES function. (Lane w141, 2026-12-14: the header is generated by
tools/ops/gen_core_header.py from the library's @export functions; its --check refuses a declaration the library does
not export, an export the header does not declare and another argument count, so this check no longer compares them.)

Serial by nature: five small files, read once; there are no independent units worth a process pool.

  python3 tools/ops/check_capi_header.py [--root DIR]
"""
import argparse
import os
import re
import subprocess
import sys

HEADER = "capi/mojolearn_core.h"
LIBRARY = "capi/mojolearn_core_capi.mojo"
SOURCES = {
    "families": "core/member_families.mojo",
    "abi": "core/member_abi.mojo",
    # the dtype words and MEMBER_COLS_ZERO_WIDTH, moved unchanged out of core/member_abi.mojo into their leaf
    # (2026-12-14; member_abi imports them back)
    "dtypes": "core/member_dtypes.mojo",
    "device": "core/device_route.mojo",
    "capi": "capi/capi_abi.mojo",
    "schema": "core/member_schema_types.mojo",
    "door": "core/member_host_door.mojo",
    "labels": "core/member_labels_types.mojo",
    "rule": "core/member_route_rule.mojo",
    "numerics": "checks/numerics.mojo",
    "function": "core/function_call.mojo",
    # pass 3 wave 1 (decision (g), wired by W1C-GEN): the sparse input's words (docs/plans/C_LIBRARY_SPARSE_INPUT.md)
    "csr": "core/member_csr_input.mojo",
    # lane LENT (wiring-contracts.md "## LENT" FOR GENFIX; lane GENFIX3): the size from which an ARRAY may be lent
    "lent": "core/member_lent.mojo",
    # lane CORE-VERIFY (ABI 12): the core verify's words (MOJOLEARN_VERIFY_* == VERIFY_*)
    "verify": "core/verify_types.mojo",
    # ABI 14 (lane wire5-gen; docs/plans/WIRE_MOVE_CONTRACT.md): the move lanes' words. core-admission: the strided
    # descriptor and its dtypes; core-labels-out: the y-matrix bit, the presented forms, the call forms, the RESULT
    # forms; core-params: the TREE kind and its node words
    "admission": "core/admission_array.mojo",
    "present": "core/member_present.mojo",
    "present_entry": "core/member_present_entry.mojo",
    "result_form": "core/member_result.mojo",
    "tree": "core/member_param_tree.mojo",
    # core-state: the "@nesting_forms" words (MOJOLEARN_NESTING_LIST / _TUPLE == RESULT_FORM_LIST / _TUPLE)
    "nesting": "core/result_array.mojo",
    # lane old-python-core r2 F8: THE TABLE X's words (MOJOLEARN_X_TABLE, _TABLE_WORDS, _COLUMN_*, _CELL_*, _FIXED_* ==
    # TABLE_* of core/admission_table.mojo)
    "table": "core/admission_table.mojo",
    # audit interchange: the DLPack words (MOJOLEARN_DLPACK_VERSIONED == DLPACK_VERSIONED, _READ_ONLY ==
    # OUT_DLPACK_READ_ONLY); (lane w691: MOJOLEARN_DLPACK_INFO_WORDS deleted with mojolearn_dlpack_describe)
    "dlpack": "core/dlpack_in.mojo",
    "interchange": "core/interchange_out.mojo",
    # 2026-12-15 (the header's values written from Mojo by tools/ops/gen_core_header.py): the RESULT directory's word
    # counts (capi/result_c.mojo) and the rank-1 sizing word (the library root), which no source here held before
    "result_c": "capi/result_c.mojo",
    "root": "capi/mojolearn_core_capi.mojo",
}

#: pass 3 wave 1 (W1C-GEN; ~/mojolearn-evidence/briefs-20261206/wiring-contracts.md): the C entries the generated
#: adapters and their runtimes call beyond ABI 9's. The header must declare each and the library export each (the
#: both-ways rule below catches a stray one; this catches one NOT YET ADDED, which an adapter would fail to load).
REQUIRED_ENTRIES = ("mojolearn_core_version", "mojolearn_core_citation", "mojolearn_member_training_digest", "mojolearn_member_used",
                    "mojolearn_model_save", "mojolearn_model_load", "mojolearn_model_format",
                    "mojolearn_estimator_clone", "mojolearn_estimator_attribute_shape", "mojolearn_estimator_result",
                    "mojolearn_estimator_get_param_items",
                    # W2 (W2-CAPI's ABI 11 entries the templates call): a state's class, a RESULT's notices, a class's
                    # model file format
                    "mojolearn_estimator_class", "mojolearn_result_notice", "mojolearn_estimator_model_format",
                    # ABI 12 (lane CORE-VERIFY): the core verify every generated adapter's verify() calls, and the digest
                    # of a RESULT
                    "mojolearn_verify_count", "mojolearn_verify_name", "mojolearn_verify_find", "mojolearn_verify_run",
                    "mojolearn_verify_coverage", "mojolearn_result_digest",
                    # ABI 14 (lane wire5-gen; the move lanes' entries every generated runtime calls, WIRE_MOVE_CONTRACT.md)
                    "mojolearn_member_output_form", "mojolearn_estimator_attribute_form", "mojolearn_device_word",
                    "mojolearn_state_save", "mojolearn_state_load", "mojolearn_model_load_as",
                    "mojolearn_estimator_new_with_block", "mojolearn_estimator_param_names",
                    "mojolearn_estimator_new_framework", "mojolearn_estimator_method_for",
                    # ABI 15 (wave 3, lane parity-wiring): a DATETIMES parameter in the caller's tick (Julia get_params)
                    "mojolearn_estimator_get_param_times",
                    # ABI 15 (lane adapters-thin): a RESULT's form in one call (every adapter's one nested reader)
                    "mojolearn_result_form",
                    # ABI 15 (audit adopt-py): a RESULT's whole directory in one call (every adapter's one reader)
                    "mojolearn_result_fields",
                    # ABI 15 (lane core-asks, item 1): the form of a call given its keywords (an input as its columns)
                    "mojolearn_member_call_form_named",
                    # ABI 15 (lane fields-form): a whole RESULT (form words, directory, form fields) in one call
                    "mojolearn_result_read", "mojolearn_estimator_present_read", "mojolearn_estimator_get_params_read",
                    # ABI 15 (lane interchange; audit: the Python runtime declares these at import, the Rust / Go /
                    # C++ / Julia runtimes call them): DLPack and the Arrow C data interface
                    # (lane w691: mojolearn_dlpack_describe deleted, ABI 17: the direct form is the one way in)
                    # ABI 17 (lane w711): what the Python runtime computed: fixed-width texts, a nested list's array
                    "mojolearn_text_values", "mojolearn_array_nested",
                    "mojolearn_dlpack_free", "mojolearn_arrow_release",
                    "mojolearn_result_dlpack", "mojolearn_result_arrow", "mojolearn_dlpack_lend",
                    "mojolearn_arrow_lend",
                    # ABI 15 (2026-12-15): THE KEY SEGMENTS decoded once, in the core, for every adapter's reader
                    "mojolearn_result_key",
                    # ABI 17 (lane w712): a sparse answer in the language's own form (Julia, MATLAB)
                    "mojolearn_sparse_write")

#: The library's INTERNAL entries (AGENTS.md "Public verify and evidence tests"), by NAME with their argument count.
#: Each is exported by capi/mojolearn_core_capi.mojo for one internal caller and is NOT public: the header must NOT
#: declare it and the manifest must NOT carry it (an adapter is generated from those two), and the library must export
#: it with exactly this argument count. Every other export still needs its header declaration; adding a name here needs
#: Andrew's word that the entry is internal.
INTERNAL_EXPORTS = {
    # lane mgpu-evidence, lane w507 (2026-12-19): the cross-vendor test's entry (out_path, mode: one role's words); its
    # one caller is the one-time test's program tests/native/cross_vendor_once.mojo (max_devices and parts went with
    # the in-process parts, which the core verify's multi-driver check replaced)
    "mojolearn_verify_multi_gpu": 2,
    # lane reuse-probe (2026-12-11): THE VERSION PROBE's word (tools/ops/core_verify_probe.py; tools/release_changed.py)
    "mojolearn_core_version_probe": 1,
}

#: ABI 14 (lane wire5-gen): the move lanes' words, pinned as their RESULTs state them (the mirror rules tie each to
#: its Mojo constant). MOJOLEARN_LAYOUT_Y_MATRIX is NOT 2048: core-admission's MOJOLEARN_LAYOUT_STRIDED 2048 is or-ed
#: into the same y_dtype word (core-labels-out's 2048 collided with it; the contract moves Y_MATRIX to 4096).
MOVE_ABI_VERSION = 14
#: ABI 15 (2026-12-08, wave 3, lane parity-wiring: mojolearn_estimator_get_param_times): the header's version now; the
#: move lanes' other words are unchanged since 14
WAVE3_ABI_VERSION = 15
#: ABI 16 (2026-12-23, lane w663, task L2: the TEXT COLUMN value kind 19, an offsets + bytes block; ABI 15 shipped with
#: 0.9.1): the header's version now, and the kind's number pinned
TEXT_COLUMN_ABI_VERSION = 16
#: ABI 17 (2026-12-23, lane w683, task L3: a device run's outputs by MOJOLEARN_ARRAY_INOUT, core-allocated RESULT device
#: fields exported as kDLCUDA / kDLROCM; io_layout): the header's version now; MOJOLEARN_ARRAY_INOUT 512 and
#: MOJOLEARN_LAYOUT_DEVICE 16384, the two words the device run's output rule reads, pinned
DEVICE_RUN_ABI_VERSION = 17
MOVE_DEFINES = {"MOJOLEARN_CORE_ABI_VERSION": DEVICE_RUN_ABI_VERSION, "MOJOLEARN_VALUE_TEXT_COLUMN": 19,
                "MOJOLEARN_TEXT_COLUMN_LENGTHS": 1, "MOJOLEARN_TEXT_COLUMN_FIXED": 2,
                "MOJOLEARN_ARRAY_INOUT": 512, "MOJOLEARN_LAYOUT_DEVICE": 16384, "MOJOLEARN_LAYOUT_DLPACK": 32768,
                "MOJOLEARN_CLASSES_GIVEN": -2,
                "MOJOLEARN_LAYOUT_STRIDED": 2048, "MOJOLEARN_LAYOUT_Y_MATRIX": 4096, "MOJOLEARN_STRIDED_WORDS": 22,
                "MOJOLEARN_DTYPE_BOOL": 16, "MOJOLEARN_DTYPE_I16": 17, "MOJOLEARN_DTYPE_U16": 18,
                "MOJOLEARN_DTYPE_U64": 19, "MOJOLEARN_DTYPE_DATETIME": 20, "MOJOLEARN_SPARSE_DENSIFY": 4,
                "MOJOLEARN_VALUE_TREE": 16, "MOJOLEARN_TREE_LIST": 20, "MOJOLEARN_TREE_TUPLE": 21,
                "MOJOLEARN_TREE_DICT": 22, "MOJOLEARN_TREE_ARRAY": 23, "MOJOLEARN_CALL_FORM_DST": 0,
                "MOJOLEARN_CALL_FORM_RESULT": 1}

#: ABI 13 (lane wire-gen, 2026-12-07; docs/plans/WIRE_WAVE1_CONTRACT.md A1, A3.3, A7, wire-core's part): the exact
#: values the wave-1 header declares. The mirror rules above already tie each define to its Mojo constant; these pin
#: the numbers the contract fixed, so a header (and its Mojo side) that lost one of them, or reused a number, fails.
WAVE1_ABI_VERSION = 13
WAVE1_DEFINES = {"MOJOLEARN_FAMILY_COUNT": 85,  # (the version itself is MOVE_DEFINES' 14 now: lane wire5-gen)
                 # (wave w550: 78 lane w550-a17's text features, 79 LINEAR_EXT of lane w550-a4; lane w630: 80 the
                 # native AnnData-compatible container; lane w738: 81 CLUSTER_EXT; lane w742: 82 IMAGE_FEATURES;
                 # lane w743: 83 DUMMY; lane w1393: 84 TSML)
                 "MOJOLEARN_FAMILY_DUMMY": 83, "MOJOLEARN_FAMILY_TSML": 84,
                 "MOJOLEARN_FAMILY_LINEAR_EXT": 79, "MOJOLEARN_FAMILY_SINGLE_CELL_DATA": 80,
                 "MOJOLEARN_FAMILY_CLUSTER_EXT": 81, "MOJOLEARN_FAMILY_IMAGE_FEATURES": 82,
                 "MOJOLEARN_FAMILY_CAUSAL": 54, "MOJOLEARN_FAMILY_EXPLAIN": 56,
                 "MOJOLEARN_FAMILY_NN_SESSION": 62, "MOJOLEARN_FAMILY_NN_SEQUENTIAL": 63, "MOJOLEARN_FAMILY_NN_LAYER": 64,
                 "MOJOLEARN_FAMILY_NN_BLOCK": 65, "MOJOLEARN_FAMILY_NN_OPTIM": 66, "MOJOLEARN_FAMILY_NN_SCHEDULE": 67,
                 "MOJOLEARN_FAMILY_NN_GENERATOR": 68, "MOJOLEARN_FAMILY_NN_SCVI": 69,
                 "MOJOLEARN_FAMILY_LM_TOKENIZER": 70, "MOJOLEARN_FAMILY_LM_BYTE": 71, "MOJOLEARN_FAMILY_LM_CAUSAL": 72,
                 "MOJOLEARN_FAMILY_CROSS_VENDOR": 77,  # (76, PARALLEL, retired by lane w540-p4: never reused)
                 # A3.3: TENSORS is now taken (decoded into NUMBERS); BYTES a list of byte strings that may hold NUL
                 "MOJOLEARN_VALUE_TENSORS": 10, "MOJOLEARN_VALUE_BYTES": 15}

#: genfix3 (2026-12-07): a define may carry a one-line comment after its number (`#define MOJOLEARN_DTYPE_BOOL 16
#: /* one byte, 0 false */`, the strided descriptor's words). Before, such a define was not read at all, so its mirror
#: went unchecked and MOVE_DEFINES saw None. A numeric define this cannot read is a problem (UNREAD_RE), never skipped.
DEFINE_RE = re.compile(r"^#define[ \t]+(MOJOLEARN_\w+)[ \t]+(-?\d+)[ \t]*(?:/\*[^\n]*?\*/[ \t]*|//[^\n]*)?$", re.M)
UNREAD_RE = re.compile(r"^#define[ \t]+(MOJOLEARN_\w+)[ \t]+-?\d+\b[^\n]*$", re.M)
#: A Mojo constant is read only when its whole value is one decimal (then at most a `#` comment). Before 2026-12-15 the
#: number was read up to its first non-digit, so `comptime A = 2 + B` read 2 and `= 1 << 44` read 1; since
#: tools/ops/gen_core_header.py writes the header's values from this reader, such a misread would have been written
#: into the header and then compared equal to itself. A constant in any other spelling (an expression, a hex word, a
#: shift, a typed `comptime A: Int = 3`, `Int64(3)`, another constant's name) is not read: a define that mirrors it is
#: refused by name ("... does not define"), never written as a guess.
COMPTIME_RE = re.compile(r"^comptime[ \t]+(\w+)[ \t]*=[ \t]*(-?\d+)[ \t]*(?:#[^\n]*)?$", re.M)
PROTO_RE = re.compile(r"^int64_t[ \t]+(mojolearn_\w+)[ \t]*\(([^;]*)\)[ \t]*;", re.M)
EXPORT_RE = re.compile(r"^@export[ \t]*\n(?:@\w+[^\n]*\n)*def[ \t]+(mojolearn_\w+)[ \t]*\(([^)]*)\)", re.M)


def comptimes(text):
    """{name: value} of the module-scope `comptime <name> = <decimal>` lines of a Mojo source (COMPTIME_RE)."""
    return {m.group(1): int(m.group(2)) for m in COMPTIME_RE.finditer(text)}


def arg_count(args):
    args = re.sub(r"/\*.*?\*/", "", args, flags=re.S).strip()
    if args in ("", "void"):
        return 0
    return len([a for a in args.split(",") if a.strip()])


def mojo_name(define):
    """The Mojo constant a header define mirrors, and the source key it lives in (None: not a mirror)."""
    # ABI 7 (lane CAPI-DEVICES): the library's column words
    named = {"MOJOLEARN_DEVICE_DEFAULT": ("device", "DEVICE_INSTALL"),
             "MOJOLEARN_MODE_FAST": ("numerics", "NUMERIC_FAST"),
             "MOJOLEARN_MODE_IDENTICAL": ("numerics", "NUMERIC_IDENTICAL"),
             "MOJOLEARN_MODE_DEFAULT": ("rule", "MEMBER_ROUTE_MODE_DEFAULT"),
             # ABI 8 (lane PASS2-WIRE): the caller's fields of a fit's / call's `flags`
             "MOJOLEARN_QUERY_MASK": ("capi", "CAPI_QUERY_MASK"),
             "MOJOLEARN_X_STEPS_SHIFT": ("capi", "CAPI_X_STEPS_SHIFT"),
             # ABI 9 (lane P3-W1): the words the core has no constant for are capi/capi_abi.mojo's (the neural
             # surface's, wave 2; the function outputs' words per output, asserted equal to FUNCTION_SIZE_WORDS in the
             # library); the text dtype is the schema's; an output's kind is the function call's
             "MOJOLEARN_VALUE_TENSORS": ("capi", "CAPI_VALUE_TENSORS"),
             "MOJOLEARN_DTYPE_TEXT": ("schema", "SCHEMA_DTYPE_TEXT"),
             "MOJOLEARN_DTYPE_F16": ("capi", "CAPI_DTYPE_F16"),
             "MOJOLEARN_DTYPE_BF16": ("capi", "CAPI_DTYPE_BF16"),
             "MOJOLEARN_ARRAY_INOUT": ("capi", "CAPI_ARRAY_INOUT"),
             "MOJOLEARN_FUNCTION_SIZE_WORDS": ("capi", "CAPI_FUNCTION_SIZE_WORDS"),
             "MOJOLEARN_OUTPUT_KIND_SCALAR": ("function", "FUNCTION_OUTPUT_SCALAR"),
             "MOJOLEARN_OUTPUT_KIND_ARRAY": ("function", "FUNCTION_OUTPUT_ARRAY"),
             "MOJOLEARN_OUTPUT_KIND_DATA": ("function", "FUNCTION_OUTPUT_DATA"),
             # pass 3 wave 1 (W1C-CAPI's words, wired by W1C-GEN): the integer-array and text-array value kinds
             # (decision (c): wire kinds the core never stores as a kind), the fit-output sizing flag (decision (e)),
             # the sparse input's layout bit (decision (g))
             "MOJOLEARN_VALUE_INTEGERS": ("capi", "CAPI_VALUE_INTEGERS"),
             "MOJOLEARN_VALUE_TEXTS": ("capi", "CAPI_VALUE_TEXTS"),
             # ABI 16 (lane w663, L2): the text column, a wire kind like TEXTS (decoded into TEXT)
             "MOJOLEARN_VALUE_TEXT_COLUMN": ("capi", "CAPI_VALUE_TEXT_COLUMN"),
             "MOJOLEARN_TEXT_COLUMN_LENGTHS": ("capi", "CAPI_TEXT_COLUMN_LENGTHS"),  # lane w711
             "MOJOLEARN_TEXT_COLUMN_FIXED": ("capi", "CAPI_TEXT_COLUMN_FIXED"),
             "MOJOLEARN_SIZE_FIT_OUTPUT": ("capi", "CAPI_SIZE_FIT_OUTPUT"),
             # lane wire6: the per-call notice channel
             "MOJOLEARN_CALL_NOTICES": ("capi", "CAPI_CALL_NOTICES"),
             "MOJOLEARN_STATE_NO_SET_PARAMS": ("capi", "CAPI_STATE_NO_SET_PARAMS"),  # lane fix-py
             "MOJOLEARN_NOTICED": ("capi", "CAPI_NOTICED"),
             "MOJOLEARN_FORM_STALE": ("capi", "CAPI_FORM_STALE"),
             "MOJOLEARN_LAYOUT_SPARSE": ("csr", "MEMBER_LAYOUT_SPARSE"),
             # lane SFIX-CORE (sfix-misc FOR SFIX-CORE 1): get_feature_names_out's operation is the schema's (decision
             # (a)), never sent to a member
             "MOJOLEARN_OP_NAMES": ("schema", "SCHEMA_OP_NAMES"),
             # W2 (W2-CAPI's words, wired by W2-GEN): the LENT flag of decision (q) is a flag or-ed into a kind (the
             # core has no SCHEMA_VALUE_ of it)
             "MOJOLEARN_VALUE_LENT": ("capi", "CAPI_VALUE_LENT"),
             # lane LENT (FOR GENFIX; lane GENFIX3): the element count from which a float64 ARRAY may be lent
             "MOJOLEARN_LENT_MIN_ELEMENTS": ("lent", "LENT_MIN_ELEMENTS"),
             # ABI 14 (lane wire5-gen; the move lanes' own constants: WIRE_MOVE_CONTRACT.md)
             "MOJOLEARN_LAYOUT_STRIDED": ("admission", "ADMIT_LAYOUT_STRIDED"),
             "MOJOLEARN_STRIDED_WORDS": ("admission", "ADMIT_STRIDED_WORDS"),
             "MOJOLEARN_STRIDED_SWAP": ("admission", "ADMIT_STRIDED_SWAP"),
             # lane adapters-cost round 2: the Rata Die epoch flag of a strided date-time
             "MOJOLEARN_STRIDED_EPOCH_RATA_DIE": ("admission", "ADMIT_STRIDED_EPOCH_RATA_DIE"),
             # lane old-python-core r3 NA: int32 elements with R's NA (INT32_MIN read as NaN)
             "MOJOLEARN_STRIDED_INT_NA": ("admission", "ADMIT_STRIDED_INT_NA"),
             # lane core-forms (B7): a complex array given as two planes (MATLAB / Octave's split complex)
             "MOJOLEARN_STRIDED_IMAG_PLANE": ("admission", "ADMIT_STRIDED_IMAG_PLANE"),
             "MOJOLEARN_LAYOUT_Y_MATRIX": ("present", "MEMBER_Y_MATRIX"),
             "MOJOLEARN_CALL_FORM_DST": ("present_entry", "PRESENT_CALL_DST"),
             "MOJOLEARN_CALL_FORM_RESULT": ("present_entry", "PRESENT_CALL_RESULT"),
             # parity-api (2026-12-09, ABI 15 addition): a sizing answer of ZERO columns (an (n, 0) output)
             "MOJOLEARN_COLS_ZERO_WIDTH": ("dtypes", "MEMBER_COLS_ZERO_WIDTH"),
             "MOJOLEARN_VALUE_TREE": ("tree", "SCHEMA_VALUE_TREE"),
             "MOJOLEARN_VALUE_STRIDED": ("capi", "CAPI_VALUE_STRIDED"),
             # (thin-core audit 2026-12-09: MOJOLEARN_VALUE_FOLD_PAIRS deleted; explicit folds are a TREE)
             "MOJOLEARN_VALUE_BASE1": ("capi", "CAPI_VALUE_BASE1"),  # lane wiring-core
             # lane core9 (thin6-g2b R4): the missing TEXT label's one byte
             "MOJOLEARN_TEXT_NA": ("labels", "MEMBER_LABELS_TEXT_NA"),
             # core-owed-a (ABI 15 addition): a non-str value among TEXT labels, then its type name
             "MOJOLEARN_TEXT_MIXED": ("labels", "MEMBER_LABELS_TEXT_MIXED"),
             # lane w14-core item 1: the TEXT labels' form (object labels on a fit's y word; a fixed-width answer)
             "MOJOLEARN_TEXT_OBJECTS": ("labels", "MEMBER_TEXT_OBJECTS"),
             "MOJOLEARN_TEXT_FIXED": ("present", "MEMBER_TEXT_FIXED"),
             # lane w14-core item 3: a U8 RESULT field that is one byte string
             "MOJOLEARN_FIELD_BYTES": ("present", "MEMBER_FIELD_BYTES"),
             "MOJOLEARN_VALUE_BOOLS": ("capi", "CAPI_VALUE_BOOLS"),  # lane wiring-rows (G06 W-G06-1)
             # lane adapters-thin (2026-12-09, ABI 15 additions): R's / MATLAB's untyped double; the list answer form
             "MOJOLEARN_VALUE_UNTYPED": ("capi", "CAPI_VALUE_UNTYPED"),
             "MOJOLEARN_CALL_FORM_LIST": ("present_entry", "PRESENT_CALL_LIST"),
             # audit of lane fix-round2b: a dst without keywords, a RESULT with them (the spherical transforms)
             "MOJOLEARN_CALL_FORM_KEYWORDS": ("present_entry", "PRESENT_CALL_KEYWORDS"),
             # lane behind-c-a (E4): mojolearn_function_call_form's per-output words
             "MOJOLEARN_CALL_FORM_NONE": ("present_entry", "PRESENT_CALL_NONE"),
             "MOJOLEARN_CALL_FORM_SCALAR": ("present_entry", "PRESENT_CALL_SCALAR"),
             # lane thin5-core (D2 a): mojolearn_member_output_form_x's form words (lane thin4-core, ABI 15 addition)
             "MOJOLEARN_X_FORM_WORDS": ("capi", "CAPI_X_FORM_WORDS"),
             "MOJOLEARN_CALL_CHECK_DST": ("capi", "CAPI_CALL_CHECK_DST"),  # lane core12 (last-g1 (c))
             "MOJOLEARN_CALL_KEEP_FORM": ("capi", "CAPI_CALL_KEEP_FORM"),
             "MOJOLEARN_CALL_DST_ORDER": ("capi", "CAPI_CALL_DST_ORDER"),
             "MOJOLEARN_ITEMS_REFUSE": ("capi", "CAPI_ITEMS_REFUSE"),  # lane core-forms (R13)
             "MOJOLEARN_RESULT_FORM_SHARED_TABLE": ("nesting", "RESULT_SHARED_TABLE"),
             "MOJOLEARN_NESTING_LIST": ("nesting", "RESULT_FORM_LIST"),
             "MOJOLEARN_NESTING_TUPLE": ("nesting", "RESULT_FORM_TUPLE"),
             "MOJOLEARN_NESTING_MAPPING": ("nesting", "RESULT_FORM_MAPPING"),  # audit core-forms: an empty mapping
             # audit interchange: the DLPack flags words
             "MOJOLEARN_DLPACK_VERSIONED": ("dlpack", "DLPACK_VERSIONED"),
             # lane w687 (ABI 17): THE DIRECT FORM, a DLPack tensor's address where an array goes
             "MOJOLEARN_LAYOUT_DLPACK": ("dlpack", "DLPACK_LAYOUT_DLPACK"),
             "MOJOLEARN_DLPACK_READ_ONLY": ("interchange", "OUT_DLPACK_READ_ONLY"),
             # 2026-12-15: mojolearn_result_read's word counts and mojolearn_member_output_form's rank-1 word
             "MOJOLEARN_RESULT_FIELD_WORDS": ("result_c", "_RESULT_FIELD_WORDS"),
             "MOJOLEARN_RESULT_READ_WORDS": ("result_c", "_RESULT_READ_WORDS"),
             "MOJOLEARN_FEATURES_VECTOR": ("root", "_CAPI_FEATURES_VECTOR")}
    if define in named:
        return named[define]
    # lane old-python-core r2 F8: the table X's words (core/admission_table.mojo)
    if define in ("MOJOLEARN_X_TABLE", "MOJOLEARN_TABLE_WORDS"):
        return "table", {"MOJOLEARN_X_TABLE": "TABLE_X", "MOJOLEARN_TABLE_WORDS": "TABLE_WORDS"}[define]
    for prefix, target in (("MOJOLEARN_COLUMN_", "TABLE_COLUMN_"), ("MOJOLEARN_CELL_", "TABLE_CELL_"),
                           ("MOJOLEARN_FIXED_", "TABLE_FIXED_")):
        if define.startswith(prefix):
            return "table", target + define[len(prefix):]
    for prefix, key, target in (("MOJOLEARN_PRESENT_", "present", "PRESENT_"),
                                ("MOJOLEARN_RESULT_FORM_", "result_form", "RESULT_FORM_"),
                                ("MOJOLEARN_TREE_", "tree", "TREE_")):
        if define.startswith(prefix):
            return key, target + define[len(prefix):]
    for prefix, key, target in (("MOJOLEARN_VENDOR_", "device", "VENDOR_"),("MOJOLEARN_FAMILY_", "families", "MEMBER_FAMILY_"),
                                ("MOJOLEARN_OP_", "abi", "MEMBER_OP_"),
                                ("MOJOLEARN_DTYPE_", "dtypes", "MEMBER_"),
                                ("MOJOLEARN_BLOCK_", "abi", "MEMBER_BLOCK_"),
                                ("MOJOLEARN_CAN_", "abi", "MEMBER_CAN_"),
                                ("MOJOLEARN_DEVICE_", "device", "DEVICE_"),
                                ("MOJOLEARN_VALUE_", "schema", "SCHEMA_VALUE_"),
                                ("MOJOLEARN_HANDLE_", "schema", "SCHEMA_HANDLE_"),
                                ("MOJOLEARN_FUNCTION_", "function", "FUNCTION_"),
                                ("MOJOLEARN_INPUT_", "schema", "SCHEMA_INPUT_"),
                                ("MOJOLEARN_OUTPUT_", "schema", "SCHEMA_OUTPUT_"),
                                ("MOJOLEARN_ROLE_", "schema", "SCHEMA_ROLE_"),
                                ("MOJOLEARN_STAGE_", "schema", "SCHEMA_STAGE_"),
                                ("MOJOLEARN_SCORE_", "schema", "SCHEMA_SCORE_"),
                                ("MOJOLEARN_LAYOUT_", "door", "MEMBER_LAYOUT_"),
                                ("MOJOLEARN_SPARSE_", "csr", "MEMBER_SPARSE_"),
                                ("MOJOLEARN_CLASSES_", "labels", "MEMBER_CLASSES_")):
        if define.startswith(prefix):
            return key, target + define[len(prefix):]
    if define in ("MOJOLEARN_BORROWS_FIT", "MOJOLEARN_GIL_FREE", "MOJOLEARN_IMPORT_DONE",
                  # W2 (audit-p3-n-prophet, THE ONE GENERAL PAIR): the as-given capability bits
                  "MOJOLEARN_X_AS_GIVEN", "MOJOLEARN_Y_AS_GIVEN",
                  # lane w41-audit: the two-state-calls capability bit (core/member_abi.mojo MEMBER_STATE_LOCKED)
                  "MOJOLEARN_STATE_LOCKED"):
        return "abi", "MEMBER_" + define[len("MOJOLEARN_"):]
    if define == "MOJOLEARN_CORE_ABI_VERSION":
        return "capi", "CAPI_ABI_VERSION"
    if define.startswith("MOJOLEARN_VERIFY_"):
        # ABI 12 (lane CORE-VERIFY): the core verify's lane word, flag, kinds and outcomes
        return "verify", "VERIFY_" + define[len("MOJOLEARN_VERIFY_"):]
    return None


def mirror(define, values):
    """(source key, Mojo constant name) of the constant header define `define` mirrors, read against `values` ({source
    key: {name: value}}, `comptimes` of each SOURCES file), or None when it mirrors none. The one resolution this check
    compares by and tools/ops/gen_core_header.py writes each `@mojo` define's value from. W2 (THE ONE dtype table;
    W2-CAPI): a dtype code the core declares no MEMBER_ word for is capi's CAPI_DTYPE_ (ABI 14, lane wire5-gen: else
    core-admission's ADMIT_DTYPE_: BOOL, I16, U16, U64, DATETIME)."""
    target = mojo_name(define)
    if target is None:
        return None
    key, name = target
    if define.startswith("MOJOLEARN_DTYPE_") and name not in values.get(key, {}):
        word = define[len("MOJOLEARN_DTYPE_"):]
        key, name = ("capi", "CAPI_DTYPE_" + word) if "CAPI_DTYPE_" + word in values.get("capi", {}) else \
            ("admission", "ADMIT_DTYPE_" + word)
    return key, name


MANIFEST = "capi/mojolearn_api.json"
# The manifest's code tables (tools/ops/gen_member_schema.py `manifest_body`) and the header prefix of each; a key
# whose header name is not its upper-cased spelling is in MANIFEST_SPELLINGS. "classes_labels" is one number.
MANIFEST_TABLES = {"value_kinds": "MOJOLEARN_VALUE_", "value_flags": "MOJOLEARN_VALUE_",
                   "estimator_list_words": "MOJOLEARN_HANDLE_",
                   "stages": "MOJOLEARN_STAGE_", "inputs": "MOJOLEARN_INPUT_", "outputs": "MOJOLEARN_OUTPUT_",
                   "roles": "MOJOLEARN_ROLE_", "scores": "MOJOLEARN_SCORE_", "device_codes": "MOJOLEARN_DEVICE_",
                   "mode_codes": "MOJOLEARN_MODE_",
                   # the vendor words and the operation codes the adapters read from the manifest (their own fixed
                   # tables are deleted); "ops_keep_state" is a list of "op_codes" keys, checked below
                   "vendor_codes": "MOJOLEARN_VENDOR_", "op_codes": "MOJOLEARN_OP_",
                   # ABI 12 (lane CORE-VERIFY): the manifest's verify words (tools/ops/gen_member_schema.py
                   # `manifest_verify`), which every generated adapter's verify() reads
                   "verify_kinds": "MOJOLEARN_VERIFY_KIND_", "verify_outcomes": "MOJOLEARN_VERIFY_OUTCOME_",
                   "verify_flags": "MOJOLEARN_VERIFY_FLAG_",
                   # 2026-12-14: a verify test's answer beside its outcome (core/verify_types.mojo VERIFY_ANSWER_*)
                   "verify_answers": "MOJOLEARN_VERIFY_ANSWER_"}
MANIFEST_SPELLINGS = {("value_kinds", "str"): "TEXT", ("value_kinds", "None"): "NONE",
                      ("value_kinds", "tuple"): "NUMBERS", ("value_kinds", "list"): "NUMBERS",
                      ("inputs", "sample_weight"): "WEIGHTS"}
#: header words under a code table's prefix that are layout word counts, not codes of that table (lane forms-c's
#: caller-owned device array: MOJOLEARN_DEVICE_ARRAY_WORDS, which `mojo_name`'s MOJOLEARN_DEVICE_ rule already mirrors
#: to core/device_route.mojo DEVICE_ARRAY_WORDS)
LAYOUT_WORDS_NOT_CODES = frozenset(("MOJOLEARN_DEVICE_ARRAY_WORDS",))
MANIFEST_SCALARS = {"classes_labels": "MOJOLEARN_CLASSES_LABELS", "abi_version": "MOJOLEARN_CORE_ABI_VERSION",
                    "verify_all": "MOJOLEARN_VERIFY_ALL"}


def manifest_problems(root, defines):
    """Each code of the manifest's tables against the header define of its name (one problem per missing or
    different code), and each header define of those prefixes against the manifest (a header code the manifest does
    not carry). A missing manifest is reported once."""
    import json
    try:
        with open(os.path.join(root, MANIFEST), encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError) as e:
        return ["cannot read %s: %s" % (MANIFEST, e)]
    problems = []
    carried = set()
    for table, prefix in sorted(MANIFEST_TABLES.items()):
        codes = manifest.get(table)
        if not isinstance(codes, dict):
            problems.append("%s has no \"%s\" table" % (MANIFEST, table))
            continue
        for key, value in sorted(codes.items()):
            name = prefix + MANIFEST_SPELLINGS.get((table, key), key.upper())
            carried.add(name)
            if name not in defines:
                problems.append("%s: \"%s\".\"%s\" = %s has no header name %s in %s" % (MANIFEST, table, key, value,
                                                                                         name, HEADER))
            elif defines[name] != value:
                problems.append("%s: \"%s\".\"%s\" = %s but %s %s = %d" % (MANIFEST, table, key, value, HEADER, name,
                                                                         defines[name]))
    keep = manifest.get("ops_keep_state")
    ops = manifest.get("op_codes") if isinstance(manifest.get("op_codes"), dict) else {}
    if not isinstance(keep, list) or not keep or any(k not in ops for k in keep):
        problems.append("%s: \"ops_keep_state\" is a list of \"op_codes\" keys, got %r" % (MANIFEST, keep))
    for key, name in sorted(MANIFEST_SCALARS.items()):
        carried.add(name)
        if key in manifest and defines.get(name) != manifest[key]:
            problems.append("%s: \"%s\" = %s but %s %s = %s" % (MANIFEST, key, manifest[key], HEADER, name,
                                                               defines.get(name)))
    # the other way: a header code of these tables the manifest does not carry (MOJOLEARN_OUTPUT_KIND_* are the
    # functions' output kinds, whose manifest form is each function's own "kind"). ABI 13 (lane wire-gen): the
    # exemption of MOJOLEARN_VALUE_TENSORS is gone: the core decodes it (WIRE_WAVE1_CONTRACT.md A3.3), so the manifest's
    # value_kinds carries "tensors" (and "bytes") like every other kind an adapter sends
    for table, prefix in sorted(MANIFEST_TABLES.items()):
        for name in sorted(defines):
            if (name.startswith(prefix) and name not in carried
                    and not name.startswith("MOJOLEARN_OUTPUT_KIND_")
                    # lane verify-in-core round 2 (lane forms-c's word): the caller-owned device array's layout word
                    # count is no device code; mojo_name maps it to its capi/capi_abi.mojo constant
                    and name not in LAYOUT_WORDS_NOT_CODES):
                problems.append("%s: %s is not in %s \"%s\"" % (HEADER, name, MANIFEST, table))
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    root = args.root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    try:
        root = subprocess.run(["git", "-C", root, "rev-parse", "--show-toplevel"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        print("check_capi_header: git failed: %s" % e, file=sys.stderr)
        return 2
    # every file this check reads is a source under the Mojo import root (2026-12-09, the move under src/); the
    # names above and in the messages stay import-root-relative
    root = os.path.join(root, "src")
    texts = {}
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    import abi_files  # lane w1185: the member interface is several files (core/abi/), read through their one reader
    for key, rel in list(SOURCES.items()) + [("header", HEADER), ("library", LIBRARY)]:
        if key in ("abi", "door"):
            # (audit w1185a: and the door's layout words, which its input cast takes with it to core/member_host_cast.mojo)
            try:
                texts[key] = abi_files.abi_text(root) if key == "abi" else abi_files.door_text(root)
            except OSError as e:
                print("check_capi_header: cannot read %s: %s" % (rel, e), file=sys.stderr)
                return 2
            continue
        if key == "library" and not os.path.exists(os.path.join(root, rel)):
            texts[key] = None  # before the library root exists (lane CAPI step 1): the defines only
            continue
        try:
            with open(os.path.join(root, rel), encoding="utf-8") as f:
                texts[key] = f.read()
        except OSError as e:
            print("check_capi_header: cannot read %s: %s" % (rel, e), file=sys.stderr)
            return 2
    # lane w622-untangle-hubs: the families are the record's and its leaves' (core/member_family_<name>.mojo, and
    # core/member_family_count.mojo's MEMBER_FAMILY_COUNT): read as one text, the record first
    # (audit w622a: through the one reader, tools/ops/member_leaves.py, which refuses a number given two names)
    import member_leaves
    family_texts = member_leaves.family_texts(os.path.join(root, SOURCES["families"]))
    try:
        member_leaves.family_numbers_of(family_texts)
    except member_leaves.LeafError as e:
        print("check_capi_header: %s" % e, file=sys.stderr)
        return 1
    texts["families"] = "\n".join(family_texts)
    values = {key: comptimes(texts[key]) for key in SOURCES}
    defines = {m.group(1): int(m.group(2)) for m in DEFINE_RE.finditer(texts["header"])}
    problems = []
    for m in UNREAD_RE.finditer(texts["header"]):
        if m.group(1) not in defines:
            problems.append("%s: #define %s has a number this check cannot read (a decimal, then at most a one-line "
                            "comment): %s" % (HEADER, m.group(1), m.group(0).strip()))
    for define, value in sorted(defines.items()):
        target = mirror(define, values)
        if target is None:
            continue
        key, name = target
        if name not in values[key]:
            problems.append("%s: %s mirrors %s, which %s does not define" % (HEADER, define, name, SOURCES[key]))
        elif values[key][name] != value:
            problems.append("%s: %s = %d but %s %s = %d" % (HEADER, define, value, SOURCES[key], name,
                                                            values[key][name]))
    # the schema hash: the generated header and the generated table carry the same number
    try:
        with open(os.path.join(root, "capi/mojolearn_estimators.h"), encoding="utf-8") as f:
            est_header = f.read()
        with open(os.path.join(root, "core/member_schema_hash.mojo"), encoding="utf-8") as f:
            table = f.read()
        h = re.search(r"^#define MOJOLEARN_SCHEMA_HASH (\d+)LL$", est_header, re.M)
        t = re.search(r"^comptime SCHEMA_HASH = (\d+)$", table, re.M)
        if not h or not t or h.group(1) != t.group(1):
            problems.append("capi/mojolearn_estimators.h MOJOLEARN_SCHEMA_HASH and core/member_schema_hash.mojo "
                            "SCHEMA_HASH differ or are missing: run python3 tools/ops/gen_member_schema.py")
    except OSError as e:
        problems.append("cannot read a generated schema file: %s" % e)
    # completeness: every family and every operation of the core has its define; ABI 8 (lane SCHEMA-READER): every
    # value kind (SCHEMA_VALUE_ARRAY / _DICT included; SCHEMA_VALUE_KINDS is a count, not a kind) and every input bit
    # lane P3-W1B: every output form, role, stage and score of the schema too (MOJOLEARN_OUTPUT_RESULT was missing)
    for key, prefix, mirrored in (("families", "MEMBER_FAMILY_", "MOJOLEARN_FAMILY_"),
                                ("abi", "MEMBER_OP_", "MOJOLEARN_OP_"),
                                ("schema", "SCHEMA_VALUE_", "MOJOLEARN_VALUE_"),
                                ("schema", "SCHEMA_INPUT_", "MOJOLEARN_INPUT_"),
                                ("schema", "SCHEMA_OUTPUT_", "MOJOLEARN_OUTPUT_"),
                                ("schema", "SCHEMA_ROLE_", "MOJOLEARN_ROLE_"),
                                ("schema", "SCHEMA_STAGE_", "MOJOLEARN_STAGE_"),
                                ("schema", "SCHEMA_SCORE_", "MOJOLEARN_SCORE_")):
        for name in sorted(values[key]):
            if name == "SCHEMA_VALUE_KINDS":
                continue
            if name.startswith(prefix) and mirrored + name[len(prefix):] not in defines:
                problems.append("%s: %s (%s) has no %s%s" % (HEADER, name, SOURCES[key], mirrored, name[len(prefix):]))
    # lane P3-W1B: the TEXT labels' dtype word of core/member_labels.mojo is the header's TEXT dtype
    if values["labels"].get("MEMBER_LABELS_TEXT") != defines.get("MOJOLEARN_DTYPE_TEXT"):
        problems.append("%s MEMBER_LABELS_TEXT = %s but %s MOJOLEARN_DTYPE_TEXT = %s" % (
            SOURCES["labels"], values["labels"].get("MEMBER_LABELS_TEXT"), HEADER, defines.get("MOJOLEARN_DTYPE_TEXT")))
    # ABI 13 (lane wire-gen): the wave-1 numbers the contract fixed (WAVE1_DEFINES)
    for name, value in sorted(WAVE1_DEFINES.items()):
        if defines.get(name) != value:
            problems.append("%s: %s = %s; interface version %d fixes %d (docs/plans/WIRE_WAVE1_CONTRACT.md A1 / A7)" % (
                HEADER, name, defines.get(name), WAVE1_ABI_VERSION, value))
    # ABI 14 (lane wire5-gen): the move lanes' numbers (MOVE_DEFINES; docs/plans/WIRE_MOVE_CONTRACT.md)
    for name, value in sorted(MOVE_DEFINES.items()):
        if defines.get(name) != value:
            problems.append("%s: %s = %s; interface version %d fixes %d (docs/plans/WIRE_MOVE_CONTRACT.md)" % (
                HEADER, name, defines.get(name), MOVE_ABI_VERSION, value))
    # lane P3-W1B: EVERY code the manifest carries has its header name with the same value (an adapter generated from
    # the manifest and one written against the header must read the same numbers): walk both lists
    problems.extend(manifest_problems(root, defines))
    # the functions. Lane w141 (2026-12-14): the header's prototypes are GENERATED from the library's @export functions
    # (tools/ops/gen_core_header.py, whose --check refuses an export without a header entry, an entry the library does
    # not export and another argument count or name, in merge_checks.sh `schema`), so the both-ways and argument-count
    # comparison this check made here is gone; what stays is the internal entries' rule and the required entries
    protos = {m.group(1): arg_count(m.group(2)) for m in PROTO_RE.finditer(texts["header"])}
    exports = {m.group(1): arg_count(m.group(2)) for m in EXPORT_RE.finditer(texts["library"] or "")}
    # the named internal entries (INTERNAL_EXPORTS): exported with their count, never public
    manifest_text = ""
    try:
        with open(os.path.join(root, MANIFEST), encoding="utf-8") as f:
            manifest_text = f.read()
    except OSError:
        pass  # manifest_problems reports a missing manifest once
    for name, count in sorted(INTERNAL_EXPORTS.items()):
        if name in protos:
            problems.append("%s declares %s, an INTERNAL entry (INTERNAL_EXPORTS): it must stay out of the header" % (
                HEADER, name))
        if '"%s"' % name in manifest_text:
            problems.append("%s carries %s, an INTERNAL entry (INTERNAL_EXPORTS): it must stay out of the manifest" % (
                MANIFEST, name))
        if texts["library"] is not None and name not in exports:
            problems.append("%s does not @export %s (INTERNAL_EXPORTS names it)" % (LIBRARY, name))
        elif texts["library"] is not None and exports[name] != count:
            problems.append("%s: the internal entry %s takes %d arguments, INTERNAL_EXPORTS says %d" % (
                LIBRARY, name, exports[name], count))
    for name in REQUIRED_ENTRIES:
        if name not in protos:
            problems.append("%s does not declare %s (pass 3 wave 1: the adapters call it)" % (HEADER, name))
    for p in problems:
        print(p)
    print("check_capi_header: %d defines, %d functions, %d problems" % (len(defines), len(protos), len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
