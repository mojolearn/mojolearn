# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LIBRARY ROOT OF THE CORE'S C API (lane CAPI, 2026-12-05): the `@export ... abi("C")` functions of
capi/mojolearn_core.h. No Python import, no module of bindings/ (tools/ops/check_python_only_in_adapter.py
--adapter-imports); built as a shared library by tools/ops/capi_build.sh, ONE LIBRARY PER COLUMN AND MODE (lane
CAPI-DEVICES, ABI 7; core/member_route_rule.mojo):

    tools/ops/capi_build.sh                               build/capi/libmojolearn_core.{dylib,so}  (CPU, identical)
    tools/ops/capi_build.sh --target sm_89 --mode fast    build/capi/libmojolearn_core_sm_89_fast.so
    (targets host, metal, sm_80, sm_89, gfx942; modes identical, fast; the host column is identical only)

Each function takes plain words (pointers arrive as Int addresses, as `mojolearn_resolve<binding>` takes
its words, core/native_resolve.mojo), builds the member's `MemberCall` INSIDE Mojo on its own frame from
them (core/member_abi.mojo), resolves the family's route on this library's column in core
(core/member_route_resolve.mojo `member_route`: the compiled-in kernel tables of the host or of one GPU vendor, no
publication, no image) and calls the family's member entry, exactly as core/tests/core_member_smoke.mojo does. On a
GPU column the member's device kernels upload the caller's host buffers once per call, on the library's
process-lifetime device context, as under the Python door. A refusal (the member's raised words, or this
file's own argument check) is kept as the calling thread's last error (capi/capi_error.mojo) and returns
nonzero; nothing raises across the C boundary.

Lifetime (the header's rules): every caller buffer is read or written during the call only. After a FIT,
a kind with MEMBER_BORROWS_FIT (its state would read the fit buffers later) is sent MEMBER_EXPORT_OWN once,
so it copies them and the caller may free its arrays at once (core/member_abi.mojo THE LIFETIME RULE,
`member_own`).

THE STATE HANDLE AND ITS ROUTE (lane PASS2-WIRE, 2026-12-06): the route of a state is resolved ONCE, when the state
is made (`mojolearn_member_new`: the kind its NEW word 0 names; `mojolearn_estimator_new_named`: its schema
estimator's kind, with the route words), and kept with it in core/member_state_table.mojo; the handle a caller holds is
that table's opaque, generation-checked word. Every later call reads the entry back (`_entry`: no lock, no scan, no
route resolution, no metadata call) and runs the member with the member's own state word (`entry.state`).

THE STATE'S RECORD (lane CAPI-STATE, 2026-12-06): the entry also holds the state's record (core/member_schema_state.mojo:
its mask and class name, schema estimator, the named values it was made from, call words and refusal, pending
methods, fitted shape, fit labels), made once at construction. Every call hands `entry[].record` to the core door by
reference: the one `_entry` read is the only lookup before the member call (was a lock and a scan of every live
state's record per call, a second for the labels, a third for the named values per fit). A fit's changes go back into
the entry (`keep_fit`), an import forgets the fit (`forget_fit`), free releases the entry with its record. Serial by
nature: each export is one member operation; the member's own RUN is parallel inside as the family is.

ABI 9 (lane P3-W1, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md section 9, the "W1 MUST DO" list of lane
RECONCILE): nested estimators as state handles (`_c_named` resolves each handle ONCE into `SchemaValue.nested` before
the reader runs; a handle of another library, a freed or a made-up one resolves to nothing and the reader refuses it
in words), `mojolearn_estimator_new_with_handles` (one body with new_named: `_new_named`; a META estimator from its
kind's admitted plan, `_meta_new_named`), `mojolearn_member_call_named` (core/member_host_door.mojo `member_host_call`;
a call with no keyword, one dst and no RESULT is `mojolearn_member_call`'s body at its cost), list / text
attributes, set_params / get_param / grid / folds, the fitted state's warnings as text, the function surface with
ranks 0 .. 8 and RESULT handles. Every ABI 8 entry keeps its signature, its body and its cost: the only change on
their path is one compare per named value (`_c_named`: its kind is not an estimator) and, at a free, one compare of
the holders and one of the family (a META's plan store entry).

ABI 10 (lane W1C-CAPI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 9.8): the wave-1 lanes' entries (training
digest, what a state runs on, model files, version), clone, attribute shapes, handle-valued attributes as RESULT
handles, a get_param value's elements, the INTEGERS / TEXTS wire value kinds, fit-output sizing on a fitted state,
set_params of a fitted state (its fit carried), a FIT method with RESULT outputs through call_named, a TEXT y for
TRANSFORM, TEXT result fields. What an ABI 9 caller pays: one more compare per named value (`_c_named`), one bit test
per sizing call (`mojolearn_member_outputs`), one compare per call_named (op FIT), one length test per get_param (its
wire kind), two calls per set_params (the spec refusal, the name map; nothing per row); a fitted set_params pays the
carry walk (one export and one import per block) where it was refused before.

ABI 11 (lane W2-CAPI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 9.9): the class of a state, a class's model file
format, a RESULT's warnings; the DATETIMES / CALLABLE kinds and the LENT flag in `_c_named`; call_named's RESULT outputs
(no output buffers: core `member_host_call_result`); a given empty y (`_y_view`); the META kinds' fit-time admission,
RESULT attributes and a search's notices; THE LAYERING (decision (r)): META construction, set_params and get_param's
lookup are the core's (core/member_host_params.mojo), this file decodes the C words and reports. What an ABI 10 caller
pays: one compare per named value (the LENT flag), one per fit (`meta_admit_renews`), one per call_named (the RESULT
outputs test), one per y (`_y_view`), one per estimator_result and per notice read (the META / search tests).
"""
from core.host_door_publish import host_door_publish
from core.abi.abi_reads import (
    MEMBER_READS_FIT_LABELS, MEMBER_READS_FIT_MARKS, MEMBER_READS_INVERSE, MEMBER_READS_PAIR, MEMBER_READS_QUERY_SHIFT,
    MEMBER_READS_SERIES, MEMBER_READS_SQUARE, MEMBER_READS_SQUARE_FIT, MEMBER_READS_STD, MEMBER_READS_TIMES,
    MEMBER_READS_UNFITTED, MEMBER_READS_WIDE, MEMBER_READS_X_ROUNDED, MEMBER_READS_Y_ALONE, MEMBER_READS_Y_WIDE,
)
from std.memory import unsafe_memcpy
from std.memory.alloc import unsafe_alloc  # lane w1382: the values a Session's function node keeps (`_function_call_body`)
from std.collections import Array  # audit predict-cache: `_dst_extents_refuse`'s eight words on the stack
# audit reuse-probe (2026-12-11): mojolearn_core_version_probe's environment word, read once in that internal entry
from std.os import getenv
# THE EXPERIMENT-DEFINE REFUSALS (lane lost-mechanisms, 2026-12-09; AGENTS.md "Deleting an experiment" part 4): every
# guard module's constant, asserted in mojolearn_core_abi_version below, so every build of this root (the single
# library, and the front of a split build) refuses an illegal or removed `-D MOJOLEARN_*` set at compile time. The old
# package's bindings asserted them in their build functions; nothing reached the family modules after they went
# (e8b04101e1). Compile-time only: no run-time cost. Each split unit also asserts its own families'
# (capi/split/unit_*.mojo); tools/experiment_guards.py roots checks both.
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.guards_gathered import FAMILY_GUARDS_OK  # every family's experiment-define refusals (its note says why one constant)
from core.process_setup import process_setup  # lane lost-mechanisms: the AMD memory-manager bound, at the handshake
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_TRANSFORM,
    MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_PREDICT_STD, MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_EXPORT, MEMBER_BORROWS_FIT,
    MEMBER_EXPORT_OWN, MEMBER_BLOCK_BY_INDEX, MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY,
    MEMBER_OP_PARTIAL_FIT, MEMBER_CAN_NOTICES, MEMBER_HOME_HOST,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_COLS_ZERO_WIDTH
from core.abi.abi_archive import MEMBER_BLOCK_FITTED_SHAPE
from core.abi.abi_series import MEMBER_SERIES_MAJOR
from core.member_labels import MEMBER_CLASSES_LABELS
from core.admitted_weights import admitted_fill  # lane doors-meta D6: a 0-d sample_weight broadcast to X's rows
from core.index_base import index_base_add as _add_base  # the body moved unchanged (lane split-coremove, 2026-12-08)
from core.index_base import index_base_given_ok  # (2026-12-16) the one rule of a position a 1-based caller gives
from core.member_host_surface import member_host_defaults, member_host_shape, member_host_shape_from_fit
from core.member_host_door import member_host_outputs_sized, member_host_call, member_host_folds, member_host_no_method
from core.member_host_make import (
    member_host_labels_restore, member_host_named_refusal, MemberNamed, member_host_nested, member_host_grid,
)
from core.member_digest import member_digest_hex, member_training_digest_hex
# lane CORE-VERIFY (ABI 12): the core's mint / fit / free of a table state (moved from this file, unchanged), the digest
# of a RESULT and the core verify
from core.member_state_ops import (
    member_state_mint_made, member_state_fit, member_state_free, member_state_new_named, member_state_nested_of,
    member_state_construction_notices, member_state_complex_notices,
    member_state_fit_result,  # lane thin3-core: the RESULT fit's one body (the Mojo API's Member calls it too)
    member_state_new, member_state_clone,  # lane thin4-core: the raw NEW and the clone, one body with the Mojo API
)
from core.member_digest import result_digest_hex
from core.core_verify import (
    verify_lane_count, verify_lane_name, verify_lane_find, verify_lane_kind, verify_run_report, verify_coverage_report,
)
# ABI 10 (lane W1C-CAPI): what a state runs on (lane F9), the model files (lane S1, as revised by its audit), clone,
# fit-output sizing, attribute shapes, handle-valued attributes, the core's parameter-name map (lanes W1C-CORE / M-GBDT)
from core.member_used import member_used
from core.member_host_door import (
    member_host_clone, member_host_fit_outputs_sized, member_host_attribute_state, member_host_fit_result,
)
from core.member_host_rules import member_host_fit_on_twin
# ABI 11 (lane W2-CAPI; decision (r): the construction, set_params and get_param logic is the core's,
# core/member_host_params.mojo, lane W2-CORE; this file keeps the C decoding and the pointer writes)
from core.member_host_params import (
    member_host_named_state, member_host_set_params, member_host_param_value, member_host_spec_nested_fit,
    member_host_lend_specs, member_host_class, member_host_nested_param,
)
from core.member_host_door import member_host_call_result
from core.member_host_cast import member_host_cast, MEMBER_LAYOUT_COLUMN_MAJOR
from core.member_host_door import member_host_score_reads  # lane w1143: `_member_reads_inside`
from core.member_host_door import member_host_held_csr, member_host_held_dst  # a fit's own output that is a sparse matrix
from core.member_host_door import (  # lane thin2-core (item 3): the list form into the caller's dsts
    member_host_list_dst_sizes, member_host_call_list_dsts, member_host_list_attribute, member_host_list_sizes,
)
from core.member_host_cast import MEMBER_LAYOUT_DEVICE  # lane forms-c: a caller's device array (a Program's run)
from core.member_host_door import member_host_fit_sparse_result  # lane sparse2 W1 (lane integ2)
from core.sparse_admit import sparse_given
from core.archive_member_entry import archive_class_format
from core.member_meta_archive import meta_model_save_into, meta_model_load, meta_model_format, meta_class_format
from core.result_store import result_notice_at
from core.member_lent import LENT_MIN_ELEMENTS, lent_view, lent_len, lent_f64_ptr  # lane LENT (decision (q))
from core.member_lent import lent_view_f32, lent_owned  # lane parity-wiring (PW-4: float32 views)
from core.member_schema_state import MemberSchemaRecord, MemberFitKept
from core.member_schema_text import schema_class_named  # lane w754: the class put into a refusal's `{estimator}`
from core.member_route_resolve import (
    member_route, member_route_refusal, member_route_serves, MEMBER_ROUTE_KIND_ANY,
    member_route_unit,  # lane w1110e: `_function_reads_inside`, "@unit" of a class
)
from core.member_schema_index import schema_family_at  # lane w1110e: the same question
from core.member_state_table import (
    MemberStatePtr, member_state_mint, member_state_at, member_state_find, MEMBER_STATE_LIBRARY,
    member_state_keep_owned,  # lane wiring-core: a construction owns the folds splitter its FOLD_PAIRS value made
    member_state_swap,  # lane dev-cpu-audit: set_params(device=...) moving a state to another library of the process
)
# audit-round3 (2026-12-09): the index base step is ONE body, core/index_base.mojo `index_base_add` (`_add_base` above,
# the body its fault arm capi/sabotage/c_index_base_not_applied.patch breaks); the second copy old-python-core r4 had
# put in core/member_state_table.mojo (`member_state_add_index_base`, which these calls used, so the arm broke nothing
# the library ran) is deleted
# lane wiring-core (parity-wiring's W6 defect): a kept RESULT owns the folds splitters its call made
from core.result_store import result_hold_states, result_release_states
from core.member_route_rule import (
    MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, MEMBER_ROUTE_DEVICE_DEFAULT,
    MEMBER_ROUTE_MODE_DEFAULT, member_route_devices_mask, member_route_modes_mask,
)
# lane dev-cpu (2026-12-09; decided item 8): device='cpu' asked of a GPU library is served by forwarding the C call to
# the CPU column's library beside it, and every later call of the state it made (core/column_forward.mojo; `_fwd`)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_CPU_FORWARD_MARK, member_route_column_name
# lane dev-cpu-audit (B6, MODE forwarding): numeric_mode='identical' asked of a fast GPU library is served the same way,
# by this column's identical library beside it (core/column_forward.mojo target COLUMN_FORWARD_IDENTICAL)
from core.member_route_rule import MEMBER_ROUTE_IDENTICAL_FORWARD_MARK
from core.member_route_rule import MEMBER_ROUTE_F64_OPEN  # lane core-owed-d: a product follows float64 only there
from core.device_route import DEVICE_CPU, DEVICE_GPU
from core.column_forward import (
    COLUMN_FORWARD_CPU_LIBRARY, COLUMN_FORWARD_IDENTICAL_LIBRARY, COLUMN_FORWARD_CPU, COLUMN_FORWARD_IDENTICAL,
    column_forward_target,
    column_forward_identical_available,
    column_forward_owned, column_forward_entry, column_forward_available, column_forward_named_cpu,
    column_forward_named_device,
    column_metal_device_refusal, column_metal_cpu_only,  # audit w704a: a Metal library on a Mac that cannot run it
    COLUMN_FORWARD_FREE_ENTRY, COLUMN_FORWARD_CLONE_ENTRY, COLUMN_FORWARD_ABI_VERSION, COLUMN_FORWARD_OK,
    # lane meta-rest: the core's forwarded saves and loads of a foreign nested META (one number per name)
    COLUMN_FORWARD_MODEL_SAVE_ENTRY, COLUMN_FORWARD_MODEL_LOAD_ENTRY, COLUMN_FORWARD_STATE_SAVE_ENTRY,
    COLUMN_FORWARD_STATE_LOAD_ENTRY,
    column_call2, column_call3, column_call4, column_call5, column_call6, column_call7, column_call8, column_call9,
    column_call10, column_call11, column_call13, column_call16, column_call21, column_call23,
    column_call27,
    column_call36,
)
# THE PROCESS LOCK (wave 6 decision 5; lane lock-core's design, applied by lane dev-cpu-audit): core/process_lock.mojo.
# Each state entry below is an exported wrapper that owns a `ProcessLockHold` and its body (`_<entry>_locked`), which
# takes it right after the state's entry read and the column-forward compare (a forwarded call takes it in the CPU
# column's library only, the one that runs it) and keeps it to the entry's end; the wrapper gives it back. The same
# take point and scope as a `with ProcessLockScope(...)` around the rest of the body, without re-indenting the bodies.
from core.process_lock import ProcessLockHold, ProcessLockScope, process_lock_at, process_lock_if
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_SPLIT, MEMBER_FAMILY_CONFORMAL,
    MEMBER_FAMILY_NN_SCHEDULE,  # lane w800: a loaded schedule's parameters
)  # (lane thin4-core: CAUSAL / PARALLEL / EXPLAIN went with the clone's body to core/member_state_ops.mojo)
# lane untangle-front (2026-12-09): the conformal held models and CausalLM.blocks through core/seam_capi_results.mojo
# (inlined direct calls in the single library; the family's unit in a split build), their words core/seam_front_words
from core.seam_capi_results import seam_conformal_held_result, seam_causal_blocks_result
from core.seam_front_words import conformal_held_names, CAUSAL_BLOCKS_NAME
from core.member_schema import schema_find
from core.member_schema import _tree_dict  # lane core-audit3: a flat dict TREE decoded as the DICT value
# lane w3-core: a dict TREE holding a bool value stays a TREE (the schema reader refuses it for class_weight)
from core.member_schema import tree_dict_value_kind
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SchemaNested, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NUMBERS,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
    SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH, SCHEMA_DTYPE_TEXT, SCHEMA_OUTPUT_SELF,
    SCHEMA_OUTPUT_SCALAR, SCHEMA_ATTR_STATE, SCHEMA_OP_NAMES,
    # ABI 11 (W2-CORE): the datetimes and callable kinds, the None attribute
    SCHEMA_VALUE_DATETIMES, SCHEMA_VALUE_CALLABLE, SCHEMA_ATTR_NONE, SCHEMA_VALUE_BOOL,
)
from core.member_schema_types import SCHEMA_ATTR_LABELS  # lane r8-core: a multi-output classes_ as one RESULT
from core.member_present import member_present_label_list  # lane r8-core
from core.member_schema_run import (
    schema_method_find, schema_attribute_find, schema_attribute_read, schema_attribute_copy, schema_attribute_items,
    schema_attribute_item, schema_attribute_shape,
)
from core.member_schema_run import schema_attribute_read_dtype  # w2-core-b item 1: a uint8 flag read answers BOOL
from core.member_schema_run import schema_attribute_index  # lane capi-root2 (thin6-g3 T11): the one unknown-attribute refusal
from core.member_schema_run import SchemaAttributeRead  # lane core-forms (B6): a read written column-major at any rank
from capi.removed_names import schema_method_index, schema_removed_name  # lane w685: the removed names' words (a leaf of this root alone, audit w685a)
from core.result_store import column_major_nd_copy, result_item_bytes  # lane core-forms (B6)
from core.result_store import result_copy_planes, RESULT_LAYOUT_STRIDED  # lane core-forms (B7): two complex planes
from core.citation_text import citation_text  # mojolearn_core_citation
from core.member_schema_table import (
    schema_estimator, schema_estimator_name,
    SCHEMA_PUBLIC_ESTIMATOR_COUNT, schema_public_index,  # lane w513a: the public enumeration
)
from core.member_schema_hash import SCHEMA_HASH  # the whole schema's one word (mojolearn_core_schema_hash)
# audit changed-only (2026-12-10, D1): THE VERSION'S ONE LITERAL, imported here only (the front of a split build): every
# other reader asks core/package_version_read.mojo `package_version()` at run time, which the handshake publishes
from core.package_version import PACKAGE_VERSION
from core.package_version_read import package_version_publish, package_version_probe
# lane LOOP-SPINE: every entry reads the schema estimator built once per binary (was built whole per call: per
# attribute read, per method / attribute description, per positional call, per get_param / set_params)
from core.member_schema_cache import schema_estimator_ref
# ABI 9 (lane P3-W1): the META admission (lane E0, the kind lanes' dispatch), the notices' text, the functions and
# the one result store
# (lane AUDIT-VERIFY: meta_admit_release, MetaAdmitFit, meta_admit_renews / _renew, member_host_fit / _partial_fit,
# member_state_release / _defer_free left with the fit, mint and free bodies, core/member_state_ops.mojo)
# the META kinds' RESULT attributes (audit-p3-e0b B) and a search's notices (audit-p3-e1c W-5); the construction itself
# is core/member_host_params.mojo `member_host_meta_new_named`
# lane split-build round 3 (seams-a WIRING E): META's RESULT attributes and search notices through core/seam_meta.mojo
# (inlined direct calls in the single library; the meta unit's entry in a split build)
from core.seam_meta import seam_meta_admit_result, seam_meta_search_notices_keep
from core.attribute_made import made_attribute, made_attribute_names  # lane w1107: an estimator made at the read
from core.seam_meta import seam_meta_names_serves, seam_meta_names_out  # lane w28-compose: a composition's names
from core.meta_words import meta_search_renews
from core.held_state_fit import state_fit_reads_y  # lane w1196: `_member_reads_inside`
from core.meta_words import meta_names_at_fit  # lane w28-compose: columns by name read at the fit
from core.meta_make_names import meta_columns_based  # lane w28-compose: a 1-based language's column indices
from core.member_notice_text import member_notices_render_named  # lane doors-meta D4: a notice naming a state value
from core.function_route import (
    function_count, function_name, function_find, function_plan_at, function_run_planned, function_sizes,
    FunctionPlanPtr, function_plan_door_seen, function_plan_door_set,  # lane w1410: `_function_call_decoded`
)
from core.function_call import FunctionView, FUNCTION_SIZE_WORDS, FUNCTION_RANK_MAX, FUNCTION_PROCESS_STATE
from core.function_call import FUNCTION_WRITES_IN_PLACE  # audit w682d: describe's *flags bit
from core.function_call import FUNCTION_REPEATABLE, FUNCTION_ELEMENTWISE  # lane w1260: the function's own declarations
from core.function_call import FUNCTION_BATCHED, FUNCTION_BATCHED_ASK  # lane w1301: a body of many problems
from core.function_call import FUNCTION_UNSEEDED_FIXED  # lane w1453: a seed left out is a fixed number
# lane w1301c: the function's own facts a Session asks on every column (`_function_reads_inside`)
from core.function_call import FUNCTION_TAKES_COMPLEX, FUNCTION_TAKES_TEXT, FUNCTION_WRITES_ANY, FUNCTION_WRITES_NO_GRAD
from core.function_call import function_device_read  # lane w880: `_function_reads_inside`
from core.function_call import FUNCTION_VALUE_THERE  # lane w1452: `_function_callers_home`
from core.function_call import FunctionOutputSpec, FUNCTION_OUTPUT_SCALAR, FUNCTION_OUTPUT_ARRAY  # lane behind-c-a (E4)
from core.result_store import ResultArray, result_mint, result_at, result_field, result_copy, result_release
from core.fn_entry_kit import fn_lent  # lane w818 (`_function_devices_publish`)
from core.result_store import FunctionResultPtr, RESULT_SHARED_TABLE, RESULT_ANSWER_VALUE, RESULT_ANSWER_FIELDS
from capi.capi_abi import (
    CAPI_ABI_VERSION, CAPI_OK, CAPI_REFUSED, CAPI_ARGUMENTS, CAPI_QUERY_MASK, CAPI_X_STEPS_SHIFT, CAPI_X_STEPS_MAX,
    CAPI_VALUE_TENSORS, CAPI_FUNCTION_SIZE_WORDS, CAPI_MEMBER_RANK_MAX, CAPI_VALUE_INTEGERS, CAPI_VALUE_TEXTS,
    CAPI_SIZE_FIT_OUTPUT, CAPI_VALUE_DATETIMES, CAPI_VALUE_CALLABLE, CAPI_VALUE_LENT, CAPI_DTYPE_NONE,
    CAPI_VALUE_BYTES, CAPI_ADMIT_RANK_MAX, CAPI_MEMBER_RANK_OUT0, CAPI_X_FORM_WORDS, CAPI_VALUE_TEXT_COLUMN,
)
# ABI 16 (lane w663, L2): a text column (offsets + bytes) admitted once; read in place or as its items
from core.text_column import text_column_admit, text_column_items, text_column_items_found, text_column_lengths
from core.text_fixed import text_fixed_open, text_fixed_column, text_fixed_values  # lane w711
from core.text_fixed import TEXT_FIXED_KIND, TEXT_FIXED_UCS4, TEXT_FIXED_SWAPPED
from core.admission_table import TABLE_COLUMN_FIXED_TEXT, TABLE_FIXED_UCS4, TABLE_FIXED_SWAPPED
from core.array_nested import array_nested  # lane w711: a nested list as one array
from core.checked_size import checked_mul  # lane w711a: an attribute's extents in column-major order
from capi.capi_abi import CAPI_TEXT_COLUMN_LENGTHS, CAPI_TEXT_COLUMN_FIXED, CAPI_TEXT_COLUMN_WIDE  # lane w711
# interface version 13 (lane wire-core; docs/plans/WIRE_WAVE1_CONTRACT.md A3): the array block, admit methods, state
# outputs, the fit's keyword arrays
from core.member_schema_types import (
    SchemaMethod, SchemaArray, SCHEMA_VALUE_BYTES, SCHEMA_OUT_STATE, SCHEMA_OUT_SELF, SCHEMA_HOLDS_SELF, SCHEMA_ARRAY_INOUT,
    SCHEMA_ARRAY_SPARSE_BIT, SCHEMA_VALUE_FLOAT,
)
from core.member_schema_types import SchemaParam  # lane core11: a method's keyword params (positions from a base)
from core.member_state_ops import member_state_outputs, member_state_hold_callers
from core.member_state_ops import member_state_schedule_loaded  # lane w800
from core.schedule_words import SCHEDULE_Q_LOAD_STATE_DICT
from core.member_state_ops import member_state_publish_loads  # lane w776: before every load
from core.member_state_ops import member_state_mint_words  # lane w773: a handle-valued attribute's state (kernel_)
from core.member_state_ops import member_state_own_written  # lane w773: set_params(name__key) of a shared nested state
from core.member_state_ops import member_state_shared_written  # lane w776: of one several loaded states name
from core.member_state_ops import member_state_write_reaches  # lane w824: of a Gaussian process kernel itself
# a RandomStream given as a seed (core/seed_stream.mojo)
from core.member_state_ops import SeedRun, member_seed_call, member_seed_end, member_seed_function, member_seed_keep
from core.member_state_ops import member_seed_elsewhere
from core.member_state_table import member_state_streams_seen
from core.seed_stream import (
    SeedTaken, seed_given_draw, seed_class_draws, seed_is_stream, seed_param_name, seed_value_of, seed_stream_value,
    seed_marks_copy,
)
from core.member_fit_arrays import member_fit_arrays, FitArraysHeld, member_fit_value_arrays
from core.member_fit_arrays import fit_array_takes_number, FIT_ARRAY_NUMBER
from core.member_fit_keyword import member_hands_keywords
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from capi.capi_error import capi_error_set
from core.last_error import last_error_get  # lane final-core: the slot moved to core (core/column_forward.mojo reads it)
# mojolearn_core_last_error_result's fields (lane behind-c-a, B8): the core's one rule, moved unchanged to
# core/refusal_result.mojo (2026-12-14) so the forms test's stand-in library mints them with the same body
from core.refusal_result import refusal_result_fields, notice_result_fields
# lane w1212: what a refused call was, for the refusal's "operation" and "argument" (`_of_function`, `_of_state`, `_of_class`)
from capi.error_origin import (
    ErrorOrigin, error_origin_set, error_origin_get, ORIGIN_FUNCTION, ORIGIN_CLASS, ORIGIN_METHOD,
)
from core.verify_error import verify_error_publish  # the verify reads a refusal's identity through this library's reader
# the dotted-result nesting the grid candidates, the problems list and the named answers still build here (the import
# went with the refusal body's move; its other uses stayed: agent task w281)
from core.result_store import ResultNesting
# the RESULT readers' bodies (moved unchanged to capi/result_c.mojo, 2026-12-14: the forms test's stand-in library
# exports the same calls)
from capi.result_c import (
    result_c_get, result_c_shape, result_c_count, result_c_name, result_c_form, result_c_fields, result_c_read,
    result_c_notice, result_c_key,
)
from core.result_store import RESULT_NOTICES, RESULT_NOTICE_CATEGORIES  # lane core-forms (B3): a call's notices kept
from core.meta_nested_device import meta_nested_device_check  # lane final-core: the old member device rule
# interface version 14 (lane wire5-core; docs/plans/WIRE_MOVE_CONTRACT.md): the move lanes' core entries
from capi.capi_abi import CAPI_VALUE_TREE, CAPI_VALUE_STRIDED, CAPI_VALUE_BASE1
#: thin-core audit: the kind word of the deleted MOJOLEARN_VALUE_FOLD_PAIRS, kept only to refuse it in words
comptime _RETIRED_FOLD_PAIRS = 17
from capi.capi_abi import CAPI_VALUE_BOOLS  # lane wiring-rows (parity-main G06 W-G06-1)
from capi.capi_abi import CAPI_ITEMS_REFUSE  # lane core-forms (R13)
# lane adapters-thin (rows 7, 8, 25, 26): explicit folds given as a TREE; R's / MATLAB's untyped doubles
from capi.capi_abi import CAPI_VALUE_UNTYPED
from core.member_param_tree import tree_fold_words
from core.member_param_tree import TREE_BYTES  # lane thin3-core: a BYTES leaf with its length, hexed by the core
from core.member_param_tree import TREE_DICT  # lane core9: a DICT get_param answered as a TREE
from core.member_param_tree import TREE_LIST, TREE_TUPLE, TREE_RECORD  # lane fix-py: container nodes (UNTYPED test)
from core.member_param_tree import TREE_OTHER  # a value of no kind the core takes: refused outside digest's TREE
# lane core-forms (B1 / B3 / B4): a named value and a presented attribute written as RESULT fields
from core.answer_fields import (
    answer_value_fields, answer_attribute_fields, answer_join, answer_text, answer_texts, answer_none, answer_i64,
    answer_bool, ANSWER_DTYPE_ESTIMATOR, answer_read_texts, answer_read_text_form, answer_ragged_fields,
    answer_key_texts, answer_key_numbers, answer_grid_candidates,
)
from core.member_schema_types import SCHEMA_ATTR_PENDING  # lane core-forms (B1): a meta-estimator's RESULT attribute
from core.member_schema_types import SCHEMA_INPUT_CHANGES_STATE  # lane w937a
from core.member_schema_types import SCHEMA_INPUT_CHANGES_STATE_WHEN  # lane w1439
from core.member_schema_types import SCHEMA_INPUT_ROWS_INDEPENDENT  # lane core-forms (T1)
from core.member_untyped import UNTYPED_MARK, UNTYPED_WIDE_INT_NUMBER, wide_int_low_word
from core.text_utf8 import text_admitted  # the core's one text rule, where a caller's text enters (`_c_text`)
from core.member_untyped import UNTYPED_BOOLS_MARK  # lane core-forms (B5): an untyped bool array
# lane core-asks (items 2, 4): a function's / a type's name, and a function's untyped values resolved at decode
from core.member_untyped import UNTYPED_BYTEARRAY_MARK, UNTYPED_FUNCTION_MARK, UNTYPED_TYPE_MARK, untyped_resolve_given
from core.member_untyped import named_tuples_given  # lane w783: a window's (name, *parameters) tuple
#: lane core-forms (B5): the element dtype words (capi MOJOLEARN_DTYPE_*; core/member_abi.mojo MEMBER_*) an untyped
#: numeric container is read as INTEGERS from (its exact elements kept), besides MEMBER_I32 / _I64 / _U8 / _BOOL32
comptime CAPI_DTYPE_BOOL_WORD = 16
comptime CAPI_DTYPE_U32_WORD = 9
comptime CAPI_DTYPE_I8_WORD = 10
comptime CAPI_DTYPE_I16_WORD = 17
comptime CAPI_DTYPE_U16_WORD = 18
comptime CAPI_DTYPE_U64_WORD = 19
from core.array_contiguous import array_contiguous  # thin-core audit: a C-order copy of a described array
# lane interchange: DLPack and the Arrow C data interface at the C boundary
from core.dlpack_in import dlpack_free
from core.sparse_write import sparse_write  # lane w712: a sparse answer in the caller's own layout, base and dtypes
# lane w687 (ABI 17): THE DIRECT FORM, a DLPack tensor's address where a member call's array goes, lowered once here;
# lane w691: a function's array too (its call and its sizing call: `dlpack_lower_sizing`)
from core.dlpack_in import DLPackLowered, DLPackOne, dlpack_lower_block, dlpack_lower_one, dlpack_lower_sizing
from core.dlpack_in import own_lend_keeps, own_lend_matrix, own_lend_steps  # lane w927a: a Session's own lent X, admitted where it is read
from core.dlpack_in import own_lend_dtype  # lane w1132c: a float64 array of the session's
from core.dlpack_in import own_lend_rank  # lane w1183: a lent X of any rank, in the method's form or refused
from core.member_keyword_slot import KeywordSlots, member_keyword_slots  # lane w1183: a session's keyword arrays in slots
from core.host_only_fits import host_only_reason  # lane w1132c: `_member_reads_inside`
from core.member_families import MEMBER_FAMILY_SURVIVAL, MEMBER_FAMILY_SURVX  # lane w1132c: `_member_reads_inside`
from core.member_families import MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_FORECAST_SEQ  # lane w1132d: `_member_reads_inside`
from core.member_families import MEMBER_FAMILY_FORECAST_X  # lane w1180: `_member_reads_inside`, `_fit_output_after_fit`
from core.dlpack_in import own_lend_targets # lane w1090: and a fit's y beside it
from core.dlpack_in import own_lend_weights  # lane w1090c: and its sample weights
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT
# the words read inside the library alone, which the C mask does not carry: a chain's (lane w1131), an int32 slot's (w1132)
from core.abi.abi_chain import MEMBER_CHAIN_WORDS
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES
# lane w1452: a caller's own device tensors, lent to the operation as a Session's are, or brought home once, counted
from core.caller_arrays import (
    CallerHomes, caller_check, caller_cols, caller_lend, caller_lendable, caller_ours, caller_rank, caller_rows, caller_there,
)
from core.dlpack_in import dlpack_given
from core.device_array_rule import member_keyword_dtypes, member_keyword_lent
from core.member_array_block import member_array_caller_method
from core.member_families import MEMBER_FAMILY_NN_OPTIM
from core.member_lend_dtypes import member_lend_block_dtypes, member_lend_x_dtypes, member_lend_y_dtypes
from core.dlpack_in import DLPACK_LAYOUT_DLPACK  # (lane w691: verify's restated word, asserted below)
from core.dlpack_in import DLPACK_LAYOUT_DEVICE  # (lane w691a: mojolearn_function_output_dtypes' refusal)
# lane w887: an X a Session lends an estimator node on the device
from core.device_array_rule import DEVICE_ARRAY_OWN  # (whose list of fit_predict's families a Pipeline asks)
from core.abi.abi_residency import MEMBER_DEVICE_X_QUERY
# lane w1090: a fit's y beside its X
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT
from core.io.io_answer import MemberAnswer
from core.io.io_lent import MemberLent
from core.io.io_core import member_device_x, member_handoff_route
from core.io.io_core import member_handoff_home  # lane w1143: `_strided_in`
# lane w1197: an int32 signal there
from core.io.io_core import member_handoff_free
from core.io.io_words import member_y_floats
from core.member_predict_dst import member_lent_floats
from core.member_families import (
    MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_HIERARCHY, MEMBER_FAMILY_SCALER,
    MEMBER_FAMILY_SPECTRAL, MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_GP,
)
from core.member_host_make import member_host_mask
# lane w1144: `_fit_answer_there`, `_member_reads_inside`
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_SLOT
from core.io.io_core import member_device_dst
from core.member_families import MEMBER_FAMILY_GRAPH, MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_TSNE
from core.member_families import MEMBER_FAMILY_XNEIGHBORS
from core.abi.abi_residency import MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_X_TRANSFORM  # lane w1151: `_member_reads_inside`
from core.abi.abi_core import MEMBER_HOME_HANDOFF  # lane w1150: `_fit_output_after_fit`
from core.io.io_core import MemberHandoff, member_handoff_new  # audit w1149: `_fit_output_result`
# audit w1151a: `_fit_output_made`, `_fit_pair_there`, `_fit_answer_there`
from core.abi.abi_fit_output import MEMBER_SLOT_UNMADE
from core.io.io_fit_output import member_handoff_adopt, member_slot_unmade
from core.io.io_core import member_x_word
from core.member_predict_dst import MemberLeft
from core.interchange_out import (
    result_export_dlpack, result_export_arrow, lend_dlpack, lend_arrow, release_arrow_structs,
)
from core.member_schema_types import SCHEMA_INTEGERS_BOOLS
from core.member_schema_types import METHOD_X_VECTOR_ROW  # lane thin2-core (row 23): a rank-1 X's form
# lane thin4-core (D1 a): X of any rank in the method's form, the answer in X's rank
from core.member_schema_types import METHOD_X_VECTOR_COLUMN, METHOD_X_LEAD_ROWS, METHOD_X_ANY_RANK, METHOD_X_IMAGES
# lane fix-convc-audit (THE FIELD FORM): a spherical transform's X by its trailing axes
from core.member_schema_types import METHOD_X_FIELD2, method_x_field_axes
from core.member_schema_types import PRESENT_WORD_FIELD_SHIFT  # lane w14-core item 6: a field method's rank-2 X
from core.member_dtypes import MEMBER_C64, MEMBER_C128
from core.array_contiguous import array_contiguous_bytes
from core.member_schema_types import SCHEMA_ARRAY_FROM_F32, SCHEMA_ARRAY_FROM_F16  # lane leftovers-b
from core.abi.abi_given import MEMBER_X_AS_GIVEN, MEMBER_Y_AS_GIVEN
from core.member_dtypes import MEMBER_DATETIME_NS, MEMBER_I32, MEMBER_U8
from core.abi.abi_given import MEMBER_X_FP_WORDS  # lane doors-data D5
from core.member_dtypes import MEMBER_BOOL32  # lane core12: a described y of R's 4-byte logicals
from core.abi.abi_core import MEMBER_STATE_LOCKED  # lane core10 (item 5): two-state calls off the process lock
from capi.capi_abi import CAPI_ARRAY_INOUT  # audit doors-data F: a writable X of a call (copy=False's write-back)
from core.member_labels import MEMBER_CLASSES_GIVEN
from core.member_families import MEMBER_FAMILY_LM_CAUSAL, MEMBER_FAMILY_NN_BLOCK
from core.member_families import MEMBER_FAMILY_NN_SEQUENTIAL  # lane core8: Sequential.check (nn-gaps)
# lane core8 (core-audit FOR capi-root2 5): the thin7 / capi-root2 sections' imports, moved here from mid-file
from core.member_schema_run import schema_attribute_assign  # lane thin7-core (item 2)
from core.member_schema_run import schema_attribute_given_text  # lane core10 (mechanism 9)
from core.member_schema_run import schema_attribute_item_shape  # lane thin7-core (item 1 (d), shapes_from)
from core.function_route_rows import function_rows_route as _check_route_of
from core.function_route_rows import function_rows_unit as _rule_unit_of  # lane w1110: `_function_reads_inside`, "@unit"
from core.rule_route import RULE_UNIT_OF  # audit w1106j: the same question's name
from core.entry_table import entry_ref_call as _check_entry_call
# lane w520-d2 (NO_DUPLICATES P1-P3): the estimator's `devices`, read once per call; the drivers' entry by its table
from core.member_devices import member_devices_call, MEMBER_DEVICES_TABLE, MEMBER_DEVICES_LATE_KEY
from core.member_late_entry import member_late_publish as _devices_late_publish
from core.member_result import member_result_text_value as _thin7_text_value
from core.member_state_table import member_state_find_held  # lane core8 (mojo-audit FOR capi-root2 3)
from core.member_state_table import member_state_locks_add  # lane core-audit2: a multi-state call's state locks
from core.member_state_table import member_state_held_into  # lane w600a: an optimizer's held model locked
# lane old-python-core r2 F8: THE TABLE X (MOJOLEARN_X_TABLE), admitted once at this boundary; read by the Gbdt member
from core.admission_table import table_reorder, TABLE_X, TABLE_INFO_WORDS, table_call_in
from core.table_matrix import table_matrix  # lane w711a: a table X of numbers is the matrix its columns spell
from core.table_matrix import TABLE_MATRIX_NUMBERS, TABLE_MATRIX_WORDS
from core.admission_table import TABLE_COLUMN_NUMBERS, TABLE_COLUMN_WORDS
# lane caps2-core (caps-behind-c item 1): a y / sample_weight given as a table of Arrow number columns
from core.arrow_table_plan import table_numeric_array, table_label_word
from core.member_families import MEMBER_FAMILY_GBDT
from core.member_families import MEMBER_FAMILY_SEQUENCE  # lane w35-core: a matrix sample_weight (one weight a step)
# lane capi-root2 (item 6): a method's array block, built by the core (was `_ArrayBlock` / `_array_block` / `_block_into`)
from core.member_array_block import MemberArrayBlock, member_array_block, member_array_block_into
from core.device_array_rule import member_array_lent_method  # lane w1143: `_member_reads_inside`
from core.device_array_rule import member_keyword_family  # lane w1183: a method's keyword arrays in slots
from core.member_array_block import member_array_device_method, member_array_block_from_base
from core.member_array_block import member_array_block_write_back  # lane w682c: an INOUT array copied for its layout
from core.member_array_block import member_array_extents_check  # lane w461 (safe input): an admit method's dst block
# lane core-admission (rows 2, 3, 14, 22, 32): the strided descriptor, the tensor form, the device word, feature names
from core.admission_array import (
    admission_array, admission_rank_text, admission_x_ranks, ADMIT_LAYOUT_STRIDED, ADMIT_LAYOUT_COLUMN_MAJOR, ADMIT_ACCEPT_GIVEN,
    ADMIT_ACCEPT_CORE_REALS, admission_dst_described,  # (lane core12 / w461a: a described dst)
    ADMIT_ACCEPT_FLOATS, ADMIT_RANK_1, ADMIT_RANK_1_OR_2,
    admission_ns_per_tick, admission_ns_ticks, admission_epoch_shift_ticks, ADMIT_DTYPE_DATETIME,
    ADMIT_STRIDED_EPOCH_RATA_DIE, ADMIT_DTYPE_F16,
)
from core.admission_array import ADMIT_STRIDED_WORDS  # lane capi-root2: a construction's rank-1 data as one row
from core.admission_words import admission_tensor_sibling, admission_tensor_choice, admission_device_word
from core.admission_feature_names import (
    feature_names_kept, feature_names_order, feature_names_reorder, feature_names_call_notice, FEATURE_NAMES_EXACT,
    FEATURE_NAMES_BY_NAME,
)
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
# lane wire6 (core-verify-commands W-VC1): the verify subcommands' entry, published for its late-bound route row
from core.member_late_entry import member_late_publish
from core.function_rows_verify_commands import VERIFY_COMMANDS_LATE_KEY
from core.verify_commands_entry import verify_commands_fn_entry_v1
from core.nested_covariance import NESTED_COVARIANCE_LATE_KEY  # lane w1037
from core.nested_start import nested_start_copy, nested_start_of  # lane w1072: `init_`
from core.nested_start import causal_held_block, causal_held_copy, causal_held_pairs  # lane w1106g: models_ of the learners
from core.member_families import MEMBER_FAMILY_CAUSAL
from core.member_families import (  # lane w1178: `_member_reads_inside`, `_strided_in`, `_fit_output_result`
    MEMBER_FAMILY_COPULA, MEMBER_FAMILY_FFT, MEMBER_FAMILY_SIGNAL, MEMBER_FAMILY_SIGNAL_SPATIAL,
)
from core.member_families import (  # lane w1145: `_member_reads_inside`, `_strided_in`
    MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_PLS, MEMBER_FAMILY_PREP, MEMBER_FAMILY_STATESPACE,
)
from core.nested_covariance_entry import nested_covariance_v1
# lane w110-verify-c-interface: the verify's lanes call this library's exported entries through the table published by
# `verify_publish_c_entries` (core/verify_c.mojo), and its words restated there are asserted here
from core.verify_c import (
    verify_c_publish, verify_c_published, VerifyC1, VerifyC2, VerifyC3, VerifyC5, VerifyC6, VerifyC8, VerifyC9,
    VerifyC10, VerifyC11, VerifyC7, VerifyC13,
    VerifyC23, VerifyC27, VerifyC36, VERIFY_C_ENTRIES,
    VERIFY_C_KEPT_NONE,  # lane w1382: the word of a function node whose values are decoded at every call
    VERIFY_C_OK, VERIFY_C_NOTICED, VERIFY_C_VALUE_INTEGERS, VERIFY_C_VALUE_TEXTS, VERIFY_C_VALUE_TREE,
    VERIFY_C_VALUE_BYTES, VERIFY_C_VALUE_BOOLS, VERIFY_C_X_STEPS_SHIFT, VERIFY_C_DTYPE_TEXT, VERIFY_C_DEVICE_DEFAULT,
)
from core.verify_c import VERIFY_C_VALUE_STRIDED  # lane w560-array-params: a shaped verify value's descriptor flag
from core.verify_c import VERIFY_C_VALUE_TEXT_COLUMN  # lane w663 (L2): verify sends a list of texts as a column
# lane w691: verify hands a function lane's DLPack array in the direct form (its dtype word asserted below)
from core.verify_c import VERIFY_C_LAYOUT_DLPACK
from core.verify_c import VerifyC4, VERIFY_C_ARRAY_INOUT  # lane w1043: a Program's device outputs
# lane mgpu-evidence (wired by lane evidence-section): the INTERNAL multi-GPU evidence entry (tools/ops/check_capi_header.py
# INTERNAL_EXPORTS; not in mojolearn_core.h, the manifest or any adapter)
# the multi-GPU evidence test through core/seam_verify_evidence.mojo (sub-lane split-verify W2: inlined direct calls in
# the single library; the evidence unit's entry in a split build)
from core.seam_verify_evidence import seam_multi_gpu_evidence_role
from capi.capi_abi import CAPI_CALL_ANSWERS_THERE, CAPI_CALL_NOTICES, CAPI_NOTICED, CAPI_FORM_STALE
from capi.capi_abi import CAPI_STATE_NO_SET_PARAMS, CAPI_VALUE_OBJECT  # lane fix-py
from core.member_schema_types import SCHEMA_VALUE_OBJECT  # lane fix-py: an object that is no value
from core.member_host_make import member_host_set_params_refusal  # lane fix-py: the mask's no-set_params bit
from capi.capi_abi import CAPI_CALL_CHECK_DST, CAPI_CALL_DST_ORDER, CAPI_CALL_KEEP_FORM
from core.member_schema_types import schema_closed_text  # lane core12 (last-g1 (a)): a closed model's words
from core.sparse_strided_parts import sparse_parts_described, sparse_strided_parts  # lane core12 (last-py N2)
from core.member_schema_run import schema_feature_names_read, SCHEMA_FEATURE_NAMES_ATTRIBUTE
from core.model_sha256 import model_sha256_read, MODEL_SHA256_ATTRIBUTE  # audit deleted-api-audit P2
# lane core-labels-out (rows 4-9, 24): the presented forms
from core.member_present import MEMBER_Y_MATRIX, member_present_attribute, PRESENT_TEXTS
from core.member_present import member_present_take_y_matrix  # lane old-python-core r3 MY
from core.member_labels_types import MEMBER_TEXT_OBJECTS  # lane w14-core item 1: the label form
from core.member_present import member_present_text_form
from core.member_present import PRESENT_NONE, PRESENT_RESULT  # lane adapters-thin (rows 3-5)
from core.member_container_result import member_container_result  # lane adapters-thin (rows 3-5)
from core.member_container_result import attribute_sparse_now  # lane w1107: coef_ after `sparsify`
from core.member_state_ops import member_state_coef_form, COEF_SPARSIFY_QUERY, COEF_DENSIFY_QUERY
from core.member_present import member_present_keeps_label_dtype  # lane doors-data D1
from core.member_present_entry import member_present_output, member_present_output_into, PRESENT_CALL_RESULT
from core.member_present_entry import PRESENT_CALL_KEYWORDS  # audit of lane fix-round2b: a keyword-sized field form
from core.member_present_entry import PRESENT_CALL_DST, PRESENT_CALL_NONE, PRESENT_CALL_SCALAR  # lane behind-c-a (E4)
from core.member_present_entry import member_present_width_after_fit  # lane fix-csmoke: `_fit_output_result`
from core.member_host_door import member_host_pending_fit_refuse  # lane fix-csmoke: `_fit_output_result`
from core.member_host_door import member_host_order_f  # order='F' of a transformer's matrix answer
from core.member_host_door import member_host_projects_sparse  # a sparse X's projection as a CSR matrix
from core.member_schema_types import SCHEMA_SPARSE_OUTPUT_DENSE
from core.member_host_door import member_host_pending_refuse  # w2-core-b: the sizing entry's pending refusal
from core.member_host_door import member_host_unfitted_first  # lane w14-core item 4: the fitted check first
from core.member_dtypes import member_dtype_bytes  # lane fix-csmoke: `_fit_output_result`'s held dst
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_HELD  # fix-csmoke audit: `_fit_output_after_fit`, one fit
from core.nan_canon import nan_canon_words, nan_canon_value_f64  # 2026-12-17: the one NaN word of what is published
from core.result_store import result_zero_width  # lane fix-csmoke: a zero-width fit output's field
from core.member_result import member_result_form, member_result_text_labels
from core.member_result import member_result_reshape  # lane thin4-core (D1 a): a RESULT answer in X's terms
from core.member_result import member_result_cut_by  # lane thin4-core (D1 d): a RESULT attribute's split_fields
# lane core-state (rows 15, 19, 21, 28, 29, 31): the state blob, the class-checked load, clone, the one-call
# construction, CausalLM.blocks, the settings a restore carries
from core.member_meta_archive import meta_state_save_into, meta_state_load, meta_model_load_as
from core.member_meta_archive import meta_state_class  # lane core-forms (R15): the class a state blob holds
from core.member_meta_archive import meta_state_bytes  # lane dev-cpu-audit: set_params moving a state's library
from core.member_construct_steps import (
    member_construct_steps, member_construct_fit, member_construct_settings_keys, member_construct_settings_values,
)
# lane core-params (rows 12, 17, 20, 26, 27, 33): param groups, get_params keys, frameworks, the call forms
from core.member_host_params import (
    member_host_lift_groups, member_host_free_minted, member_host_param_names, member_host_framework_state,
)
from core.member_call_forms import member_call_flag_choice, member_call_alias, member_call_block_keywords
from core.member_call_forms import member_call_exog  # lane runtime-decisions (was python_capi `_exog_rows`)
from core.member_call_forms import member_call_columns  # audit runtime-decisions (was `_columns` / `_structured_y`)
from core.member_call_forms import member_column_index  # lane core-asks (item 1): a call form given its columns
from core.member_call_forms import member_call_ragged  # lane thin3-core (row 31; was every adapter's ragged join)
from core.member_call_forms import member_call_ragged_empty  # lane thin5-core (D4): the empty item list
from core.member_call_forms import member_call_ids_x  # lane core10 (item 4): int64 ids given as other numbers
from core.member_call_forms import member_call_label_sets, RAGGED_LABEL_SETS  # lane core8: MultiLabelBinarizer's y

#: the reserved keyword of the caller's column names (lane core-admission W-ADM8, NOT_IN_CORE row 32; no schema param)
comptime _FEATURE_NAMES_KEYWORD = "feature_names_in"
#: the same names under R's convention (lane wire6, audit-move-a W1: core/admission_feature_names.mojo
#: FEATURE_NAMES_BY_NAME, matched by name and reordered); "feature_names_in" is the old Python package's (EXACT)
comptime _FEATURE_NAMES_BY_NAME_KEYWORD = "feature_names_by_name"


# ---- helpers (not exported)


def _entry(family: Int, handle: Int) raises -> MemberStatePtr:
    """The live state `handle` of `family` and the plan it was made on (core/member_state_table.mojo
    `member_state_at`: no lock, no scan, no route resolution; a stale or foreign handle refused in words). Replaces
    lane CAPI's `_plan(family)`, which re-resolved the family's route on every call and could not know the kind."""
    return member_state_at(family, handle)


def _entry_read(e: SchemaEstimator, handle: Int) raises -> MemberStatePtr:
    """The live state `handle` for an ATTRIBUTE READ naming class `e`: a state of `e`'s family, or a state whose record
    is of class `e` (`MemberSchemaRecord.is_class`; its `made_as` went with HostForest, 2026-12-17). The same table read as `_entry`, one family compare; a text compare only
    when the families differ; any other state, and a stale or made-up handle, refused in `_entry`'s words (the find's
    own words name no family: a dead handle's refusal stays the one `_entry` gave)."""
    try:
        var entry = member_state_find(handle)
        if entry[].family == e.family or entry[].record.is_class(e.name):
            return entry
    except:
        pass  # refused just below, in `_entry`'s words
    return member_state_at(e.family, handle)  # refuses, in its words


# ---- lane dev-cpu: THE CPU COLUMN BESIDE A GPU LIBRARY (core/column_forward.mojo). Every forwarded entry has a number
# (its address is resolved once per process, in that slot) and is called with the caller's own words, unchanged: the
# CPU library runs the whole call, its refusal stays in the one process-wide last-error slot (capi/capi_error.mojo),
# which this library's mojolearn_core_last_error reads. Where a GPU library forwards:
#   BY STATE: every entry that reads a state's entry (`_entry`, `member_state_find`), right after that read: one
#     compare of the entry's library word (`column_forward_owned`), nothing in the CPU library.
#   BY DEVICE ARGUMENT: mojolearn_member_new, _member_route_check, _model_load, _state_load, _model_load_as with
#     device MOJOLEARN_DEVICE_CPU (one compare per call).
#   BY THE ROUTE'S WORDS: a construction by name, a load (a saved model's own device), a function call whose route was
#     asked for device='cpu' is refused by core/member_route_rule.mojo in MEMBER_ROUTE_CPU_FORWARD_TEXT, and a function
#     call naming device='cpu' (`column_forward_named_cpu`); on THAT refusal only, the entry forwards the call whole.
#   A METAL LIBRARY ON A MAC THAT CANNOT RUN IT (audit w704a; core/column_forward.mojo): its route answers a request with
#     no device in the same words, so a construction, a load and a function call go to the CPU library the same way.
#   A construction whose nested estimators are all CPU states (made with device='cpu') is forwarded the same way, on
#     its refusal only (`_nested_column`); nested estimators of both columns are refused naming both.
#   NEVER: the library's own facts (version, column, schema descriptions, defaults, device word, model format), the
#     RESULT handles (the one process-wide host store, read by the same code in both libraries; a RESULT's held states
#     are freed through their own plans), verify (each library verifies its own column).
comptime _FW_NEW = 0
comptime _FW_ROUTE_CHECK = 1
comptime _FW_FREE = COLUMN_FORWARD_FREE_ENTRY  # (lane final-core: one number per name, shared with the core's forwards)
comptime _FW_CAPABILITIES = 3
comptime _FW_DIGEST = 4
comptime _FW_TRAINING_DIGEST = 5
comptime _FW_USED = 6
comptime _FW_FIT = 7
# (slot 8, _FW_CALL, deleted by the audit of lane behind-c-a: mojolearn_member_call forwards to the one body, which
# forwards a CPU state through _FW_CALL_NAMED; grep: no other user)
comptime _FW_CALL_NAMED = 9
comptime _FW_OUTPUTS = 10
comptime _FW_OUTPUT_FORM = 11
comptime _FW_OUTPUT_FORM_X = 12
comptime _FW_LIST_COUNTS = 13
comptime _FW_EXPORT = 14
comptime _FW_IMPORT = 15
comptime _FW_LABELS_RESTORE = 16
comptime _FW_MODEL_SAVE = COLUMN_FORWARD_MODEL_SAVE_ENTRY  # (lane meta-rest: as _FW_FREE, 17)
comptime _FW_MODEL_LOAD = COLUMN_FORWARD_MODEL_LOAD_ENTRY  # (18)
comptime _FW_STATE_SAVE = COLUMN_FORWARD_STATE_SAVE_ENTRY  # (19)
comptime _FW_STATE_LOAD = COLUMN_FORWARD_STATE_LOAD_ENTRY  # (20)
comptime _FW_MODEL_LOAD_AS = 21
comptime _FW_SHAPE = 22
comptime _FW_NEW_NAMED = 23
comptime _FW_NEW_WITH_HANDLES = 24
comptime _FW_NEW_WITH_BLOCK = 25
comptime _FW_ATTRIBUTE = 26
comptime _FW_ATTRIBUTE_ITEMS = 27
comptime _FW_ATTRIBUTE_FORM = 28
comptime _FW_ATTRIBUTE_ITEM = 29
comptime _FW_ATTRIBUTE_SHAPE = 30
comptime _FW_ATTRIBUTE_SHAPE_N = 31
comptime _FW_INDEX_BASE = 32
comptime _FW_RESULT = 33
comptime _FW_CLONE = COLUMN_FORWARD_CLONE_ENTRY  # (lane final-core: as _FW_FREE)
comptime _FW_CLASS = 35
comptime _FW_SET_PARAMS = 36
comptime _FW_PARAM_NAMES = 37
comptime _FW_NEW_FRAMEWORK = 38
comptime _FW_METHOD_FOR = 39
comptime _FW_GET_PARAM = 40
comptime _FW_GET_PARAM_ITEMS = 41
comptime _FW_GET_PARAM_TIMES = 42
comptime _FW_GRID = 43
comptime _FW_FOLDS = 44
comptime _FW_NOTICE = 45
comptime _FW_FUNCTION_CALL = 46
comptime _FW_GET_PARAM_SIZES = 47  # lane behind-c-a (E3): mojolearn_estimator_get_param_sizes


def _fwd(which: Int, name: StaticString, library: Int = COLUMN_FORWARD_CPU_LIBRARY) raises -> Int:
    """The entry `name` (forwarded entry `which`) of the library a forwarded call goes to: the one that made a state
    whose word is `library` (core/column_forward.mojo `column_forward_target`: the CPU column's library, or, in a fast
    GPU library, this column's identical one; COLUMN_FORWARD_IDENTICAL_LIBRARY for a call asked for `identical`),
    the CPU column's for every other call. Resolved once per process, then one load; refused in words when the
    library is not beside this one."""
    # lane final-core: core/column_forward.mojo opens the other library with its own copy of the version (core imports
    # nothing from capi/); the two are one number
    comptime assert COLUMN_FORWARD_ABI_VERSION == CAPI_ABI_VERSION, (
        "core/column_forward.mojo COLUMN_FORWARD_ABI_VERSION must equal capi/capi_abi.mojo CAPI_ABI_VERSION")
    comptime assert COLUMN_FORWARD_OK == CAPI_OK, "core/column_forward.mojo COLUMN_FORWARD_OK must equal CAPI_OK"
    return column_forward_entry(which, name, CAPI_ABI_VERSION, column_forward_target(library))


def _cpu_marked(text: String) -> Bool:
    """A refusal of THIS GPU library's route asked for device='cpu' (core/member_route_rule.mojo
    MEMBER_ROUTE_CPU_FORWARD_TEXT, possibly inside another refusal's words): the call is forwarded. Refusal path
    only; False at compile time in the CPU library."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    return text.find(MEMBER_ROUTE_CPU_FORWARD_MARK) >= 0


def _identical_marked(text: String) -> Bool:
    """Lane dev-cpu-audit (MODE forwarding): a refusal of THIS FAST GPU library's route asked for
    numeric_mode='identical' (core/member_route_rule.mojo MEMBER_ROUTE_IDENTICAL_FORWARD_MARK, possibly inside another
    refusal's words): the call is forwarded to this column's identical library. Refusal path only; False at compile
    time in the CPU library and in an identical library."""
    comptime if MEMBER_ROUTE_COLUMN_HOST or MEMBER_ROUTE_MODE != 0:
        return False
    return text.find(MEMBER_ROUTE_IDENTICAL_FORWARD_MARK) >= 0


#: `_nested_column` / `_construction_column` answers: no forwarded state, every one the CPU column's, both columns
#: (refused), every one this column's identical library's (a fast library: forwarded there)
comptime _NESTED_NONE = 0
comptime _NESTED_CPU = 1
comptime _NESTED_BOTH = 2
comptime _NESTED_IDENTICAL = 3


def _nested_column(n: Int, kinds: Int, integers: Int, handles: Int) -> Int:
    """The library of a construction's nested estimator handles (ESTIMATOR / ESTIMATOR_LIST values), read on its
    REFUSAL only in a GPU library: _NESTED_NONE none of a library this one forwards to (or the CPU library: never
    forwards), _NESTED_CPU every one a CPU state, _NESTED_IDENTICAL every one a state of this column's identical
    library (a fast library), _NESTED_BOTH a forwarded state beside another library's (refused naming both). A scan
    of the call's values and their handles (a few), never on the success path."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return 0
    if n <= 0 or kinds == 0 or integers == 0:
        return 0
    var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
    var integer_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=integers)
    var cpu = 0
    var identical = 0
    var other = 0
    for i in range(n):  # small-loop(the construction's values, refusal path only)
        var kind = Int(kind_words[unsafe_offset=i]) & ~CAPI_VALUE_STRIDED  # (a list whose names are described)
        var held = List[Int64]()
        if kind == SCHEMA_VALUE_ESTIMATOR:
            held.append(integer_words[unsafe_offset=i])
        elif kind == SCHEMA_VALUE_ESTIMATOR_LIST and handles != 0:
            var count = Int(integer_words[unsafe_offset=i])
            var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=handles)[unsafe_offset=i]
            if at != 0 and count > 0 and count <= 4096:
                var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)
                for k in range(count):  # small-loop(the handles of one list value)
                    held.append(src[unsafe_offset=k])
        for k in range(len(held)):  # small-loop(the handles of one value)
            var h = held[k]
            if h <= 0 or h == Int64(SCHEMA_HANDLE_DROP) or h == Int64(SCHEMA_HANDLE_PASSTHROUGH):
                continue
            if seed_is_stream(Int(h)):
                continue  # (a RandomStream seeds an estimator of any library: it says nothing of where that one runs)
            try:
                var word = member_state_find(Int(h))[].library
                if not column_forward_owned(word):
                    other += 1
                elif column_forward_target(word) == COLUMN_FORWARD_IDENTICAL:
                    identical += 1
                else:
                    cpu += 1
            except:
                other += 1  # a freed or made-up handle: the reader's own refusal stands
    if cpu == 0 and identical == 0:
        return _NESTED_NONE
    if other != 0 or (cpu != 0 and identical != 0):
        return _NESTED_BOTH
    return _NESTED_CPU if cpu != 0 else _NESTED_IDENTICAL


def _state_library(state: Int) -> Int:
    """The library word of `state` when a GPU library forwards its calls (a CPU state, or in a fast library a state of
    this column's identical library), else -1 (this library's own, a stale handle, or the CPU library): one lookup,
    read only where a call's values were REFUSED before its state was read (a set_params / method_for / grid whose
    nested estimators are forwarded states) and on a deferred splitter free."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return -1
    try:
        var word = member_state_find(state)[].library
        return word if column_forward_owned(word) else -1
    except:
        return -1


def _nested_library(nested: Int) -> Int:
    """The forward word of a `_nested_column` / `_construction_column` answer (_NESTED_CPU or _NESTED_IDENTICAL)."""
    return COLUMN_FORWARD_IDENTICAL_LIBRARY if nested == _NESTED_IDENTICAL else COLUMN_FORWARD_CPU_LIBRARY


def _both_columns(what: String) -> String:
    """The refusal of a construction holding estimators of two libraries (`_nested_column` _NESTED_BOTH)."""
    return ("ValueError: mojolearn core: " + what + " holds estimators made with device='cpu' (the CPU column's "
        + "library) or numeric_mode='identical' (this column's identical library) beside estimators of another "
        + "library (this " + member_route_column_name() + " library's); the estimators one estimator holds run in "
        + "one library: make them all with the same device and numeric_mode")


def _refused(var text: String) -> Int:
    capi_error_set(text^)
    return CAPI_REFUSED


def _arguments(text: String) -> Int:
    capi_error_set("ValueError: mojolearn core C API: " + text)
    return CAPI_ARGUMENTS


def _arguments_as_raised(var text: String) -> Int:
    """An argument refusal (return 2) whose text a helper already wrote whole, class word and prefix included
    (`_copy_name`, `function_name`): kept as raised (lane AUDIT-W2-CAPI: `_arguments` prefixed it a second time,
    "ValueError: mojolearn core C API: ValueError: mojolearn core C API: ...")."""
    capi_error_set(text^)
    return CAPI_ARGUMENTS


# ---- what a refused call was (lane w1212; capi/error_origin.mojo): an entry's return word passed through on its way out.
# A call that succeeds pays one compare; the rest runs on a refusal only


@always_inline
def _of_function(rc: Int, function: Int) -> Int:
    """The return word of a call of `function`."""
    if rc != CAPI_OK:
        _origin_keep(rc, ORIGIN_FUNCTION, function, 0, 0)
    return rc


@always_inline
def _of_state(rc: Int, state: Int, operation: Int, query: Int) -> Int:
    """The return word of a call of the state's method of `operation` and the QUERY field `query` (a fit's fit_output);
    `operation` -1: of its class (set_params)."""
    if rc != CAPI_OK:
        _origin_state(rc, state, operation, query)
    return rc


@always_inline
def _of_class(rc: Int, name: Int) -> Int:
    """The return word of a construction of the class the C text `name` names."""
    if rc != CAPI_OK:
        _origin_class(rc, name)
    return rc


def _origin_keep(rc: Int, form: Int, index: Int, operation: Int, query: Int):
    """Keep what this thread's refusal was of; nothing for a return word that is no refusal (a notice, a stale form)."""
    if rc == CAPI_REFUSED or rc == CAPI_ARGUMENTS:
        error_origin_set(ErrorOrigin(form, index, operation, query))


def _origin_state(rc: Int, state: Int, operation: Int, query: Int):
    """`_of_state`'s refusal: the state's schema row, where it was made by name; a stale handle has none."""
    try:
        var entry = member_state_find(state)
        if not entry[].record.named():
            return
        if operation < 0:
            _origin_keep(rc, ORIGIN_CLASS, entry[].record.index, 0, 0)
        else:
            var kept = query if operation == MEMBER_OP_FIT else query - 1
            _origin_keep(rc, ORIGIN_METHOD, entry[].record.index, operation, kept)
    except:
        pass


def _origin_class(rc: Int, name: Int):
    """`_of_class`'s refusal: the class's schema row; an unknown name has none (its refusal names it)."""
    if name == 0:
        return
    var index = schema_find(_c_text(name))
    if index >= 0:
        _origin_keep(rc, ORIGIN_CLASS, index, 0, 0)


def _origin_words(mut operation: String, mut names: List[String]):
    """The public name of what this thread's last refusal was of, and its arguments' names; both left empty where it is not
    known. Once per refusal read."""
    var origin = error_origin_get()
    try:
        if origin.form == ORIGIN_FUNCTION:
            var plan = function_plan_at(origin.index)
            for i in range(len(plan[].layout.arrays)):  # small-loop(the function's arrays)
                names.append(plan[].layout.arrays[i].name.copy())
            for i in range(len(plan[].params.params)):  # small-loop(the function's parameters)
                names.append(plan[].params.params[i].name.copy())
            operation = plan[].layout.path.copy()
        elif origin.form == ORIGIN_CLASS or origin.form == ORIGIN_METHOD:
            ref e = schema_estimator_ref(origin.index)[]
            operation = e.name.copy()
            if origin.form == ORIGIN_METHOD:
                for i in range(len(e.methods)):  # small-loop(the class's methods)
                    ref m = e.methods[i]
                    if m.op != origin.operation or (
                            m.fit_output if origin.operation == MEMBER_OP_FIT else m.query) != origin.query:
                        continue
                    operation += "." + m.name
                    for a in range(len(m.arrays)):  # small-loop(the method's arrays)
                        names.append(m.arrays[a].name.copy())
                    for p in range(len(m.params)):  # small-loop(the method's keywords)
                        names.append(m.params[p].name.copy())
                    break
                names.append(String("X"))
                names.append(String("y"))
                names.append(String("sample_weight"))
            for p in range(len(e.params)):  # small-loop(the class's parameters)
                names.append(e.params[p].name.copy())
    except:
        pass


def _put(address: Int, value: Int):
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[] = Int64(value)


def _view(data: Int, rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    """A dense row-major host view; not given (rows 0) when the address is 0 or rows is 0."""
    if data == 0 or rows <= 0:
        return MemberMatrix()
    return MemberMatrix(data, rows, cols, dtype)


def _y_view(y: Int, y_rows: Int, y_cols: Int, y_dtype: Int) -> MemberMatrix:
    """A call's y (ABI 11, decision (o); audit-a3-r SHARED NEED 1): as `_view`, except that a y given with a non-NULL
    pointer and 0 rows is GIVEN and EMPTY (Python's y=[]: the core refuses it as an empty y, `MemberMatrix.supplied`),
    not a missing y. One compare per call. Interface version 14: a STRIDED word (the pointer is a `mojolearn_strided`
    descriptor, its rows / cols arguments unread) is kept as a one-element placeholder that `_strided_in` resolves; so
    is a TABLE word (lane caps2-core: a y of Arrow number columns, the pointer a `mojolearn_table`)."""
    if y != 0 and (y_dtype & (ADMIT_LAYOUT_STRIDED | TABLE_X)) != 0:
        return MemberMatrix(y, 1, 1, y_dtype)
    if y == 0 or y_rows > 0:
        return _view(y, y_rows, y_cols, y_dtype)
    return MemberMatrix(y, 0, y_cols, y_dtype)


def _x_rows(call: MemberCall, x_dtype: Int, rows: Int) -> Int:
    """X's rows as the fit's META admission reads them: the caller's `rows`, or a strided X's (its descriptor's), or a
    table X's (lane old-python-core r2 F8: the table's), or a lent X's in the method's form (lane w1183)."""
    return call.x.rows if (x_dtype & (ADMIT_LAYOUT_STRIDED | TABLE_X | DEVICE_ARRAY_OWN)) != 0 else rows


def _x_cols(call: MemberCall, x_dtype: Int, cols: Int) -> Int:
    """X's columns as `_x_rows` reads its rows."""
    return call.x.cols if (x_dtype & (ADMIT_LAYOUT_STRIDED | TABLE_X | DEVICE_ARRAY_OWN)) != 0 else cols


def _w_view(weights: Int, weights_len: Int, weights_dtype: Int) -> MemberMatrix:
    """A call's sample weights: `_view` (a vector), or a STRIDED word's placeholder (`_y_view`'s rule). Lane
    doors-meta D6: a non-NULL pointer with weights_len 0 is GIVEN and EMPTY (`_y_view`'s decision (o) rule): kept
    with its address (given() stays false) so `_strided_in` refuses it in the deleted door's words, as
    `check_sample_weight` did (e8b04101e1^ bindings/admitted_family_door.mojo:412 `_weight_buffer`); it was read as
    "not given" and ignored. One compare per call. A TABLE word (lane caps2-core) is a placeholder as a STRIDED one."""
    if weights != 0 and (weights_dtype & (ADMIT_LAYOUT_STRIDED | TABLE_X)) != 0:
        return MemberMatrix(weights, 1, 1, weights_dtype)
    if weights != 0 and weights_len == 0:
        return MemberMatrix(weights, 0, 1, weights_dtype)
    return _view(weights, weights_len, 1, weights_dtype)


#: the core's words for a fit's sparse y / weights (core/member_host_door.mojo, lane thin7-core), one text for every op
comptime _SPARSE_YW_TEXT = "ValueError: y and sample_weight are dense arrays (a sparse matrix is taken as X)"


def _sparse_yw(y: Int, y_dtype: Int, weights: Int, weights_dtype: Int) -> Bool:
    """Lane core9 (thin6-core (i), thin8-g3 FOR core9 3): a y or sample_weight given in the sparse layout
    (MOJOLEARN_LAYOUT_SPARSE), which only X takes, to a call that is not a fit (a fit's is the core's own refusal):
    refused in the core's words, never read as a dense buffer. Two bit tests per call."""
    return ((y != 0 and (y_dtype & MEMBER_LAYOUT_SPARSE) != 0)
            or (weights != 0 and (weights_dtype & MEMBER_LAYOUT_SPARSE) != 0))


def _weights_word_bad(weights_len: Int, weights_dtype: Int) -> Bool:
    """The weights' dtype word is neither float32, float64, a strided descriptor's nor a table's (lane caps2-core), nor
    the record of weights a Session lends where they lie (lane w1090c: DEVICE_ARRAY_OWN, admitted by `_strided_in`,
    `own_lend_weights`; without it the word was refused here before anything read the record); one compare chain per
    call. (Lane w1452: or a caller's own device tensor's, which `_callers_placed` lends or brings home.)"""
    return (weights_len > 0 and weights_dtype != MEMBER_F32 and weights_dtype != MEMBER_F64
            and (weights_dtype & (ADMIT_LAYOUT_STRIDED | TABLE_X | DEVICE_ARRAY_OWN | MEMBER_LAYOUT_DEVICE)) == 0)


struct _StridedHeld(Movable):
    """The core's converted copies of a call's strided X, y and weights (interface version 14): alive past the member
    call that reads them (the caller names the struct again after it). Empty lists allocate nothing."""
    var x: List[UInt64]
    var y: List[UInt64]
    var weights: List[UInt64]
    var weights_fill: List[Float32]  # lane doors-meta D6: a 0-d sample_weight broadcast to X's rows
    # lane doors-data D1: the caller's own label dtype of a y converted at admission (bool, int8 / int16, uint8 / 16 /
    # 32 / 64, float16 -> int64 / float64 for the encoder), kept by a successful fit as the record's y_dtype so
    # classes_ and predict answer in it (`_keep_label_source`); -1 for every other y
    var y_source: Int
    # lane core12 (last-py N2): a sparse X whose parts are described (MOJOLEARN_SPARSE_STRIDED_PARTS): the plain
    # descriptor and any converted part (core/sparse_strided_parts.mojo); empty for every other X
    var sparse: List[List[UInt64]]
    # lane w887: the slot holding an X a Session lent on the device (`_strided_in`); empty for every other X
    var lent: List[MemberLent]
    var lent_home: List[Float32]  # (lane w1143: a lent float64 X that float32 cannot hold, for its refusal)
    # lane w1132: that Session keeps the call's answer on the device (core/dlpack_in.mojo `own_lend_keeps`)
    var keeps: Bool

    def __init__(out self):
        self.lent = List[MemberLent]()
        self.lent_home = List[Float32]()
        self.keeps = False
        self.x = List[UInt64]()
        self.sparse = List[List[UInt64]]()
        self.y = List[UInt64]()
        self.weights = List[UInt64]()
        self.weights_fill = List[Float32]()
        self.y_source = -1


#: lane doors-data D5: the dtypes a fingerprint X is taken in by pointer (bit 1 << MOJOLEARN_DTYPE_*: U8 4, U32 9, I8 10,
#: BOOL 16, I16 17, U16 18, U64 19)
comptime _ACCEPT_FP_WORDS = (1 << 4) | (1 << 9) | (1 << 10) | (1 << 16) | (1 << 17) | (1 << 18) | (1 << 19)


def _keep_label_source(entry: MemberStatePtr, held: _StridedHeld):
    """lane doors-data D1 (the deleted door gp_labels_native_door.mojo:246; scikit-learn's classes_ = np.unique(y)
    keeps y's dtype): after a successful fit given a y the core converted from a label dtype beyond the four core
    reals, the record's y_dtype names the caller's dtype (core/member_present.mojo `member_present_label_dtype`), so a
    classifier's classes_ and predict are written in it by the one decode. Two compares per fit; nothing else changes
    (the encoder and the member see the int64 / float64 y as before)."""
    if held.y_source >= 0 and entry[].record.y_dtype >= 0:
        entry[].record.y_dtype = held.y_source


def _x_table_refuse(entry: MemberStatePtr, op: Int, method_query: Int, x: Int, x_dtype: Int) raises:
    """Lane core12 (last-g2 FOR core 3; was Julia `_x_arg`, R `.check_x(table =)`, MATLAB Model.m's x_table test): a
    TABLE X (MOJOLEARN_X_TABLE) given to a method that takes none (SchemaMethod.x_table False: an X of a stated element
    type, an admit method) refused in words before the table is read. One bit test for every call without a table X; a
    method scan only for one with it."""
    if x == 0 or (x_dtype & TABLE_X) == 0 or not entry[].record.named():
        return
    var m = -1
    try:
        m = _method_index(entry[].record, op, method_query)
    except:
        return  # a method the schema does not describe: the call's own refusal stands, as before
    if m < 0:
        return
    ref e = schema_estimator_ref(entry[].record.index)[]
    if not e.methods[m].x_table:
        raise Error("TypeError: " + e.name + "." + e.methods[m].name + "() takes X as an array, not a table")


def _x_complex_given(entry: MemberStatePtr, op: Int, method_query: Int, x: Int, x_dtype: Int) -> Bool:
    """W2-core-b (the SHT complex cases; Python, Julia, Rust and Lean refused InverseRealSHT(c) of a complex64 c while C,
    which hands the same values dense, passed): True when the strided X is complex (C64 / C128) and the called method
    has a FIELD FORM (SchemaMethod.x_vector >= METHOD_X_FIELD2, the spherical transforms, of ANY rank of X): its
    admission then takes the complex values as given (by pointer when C-dense, else one C-order copy) and the member
    takes them or refuses them in its own words, as the dense C call hands them on (core/member_host_door.mojo
    `member_host_cast` passes a complex view through). Every other method keeps scikit-learn's "Complex data not
    supported" refusal. One bit test for a call without a strided X; one word read for a real strided X; one method
    lookup only for a complex one."""
    if x == 0 or (x_dtype & ADMIT_LAYOUT_STRIDED) == 0 or (x_dtype & TABLE_X) != 0:
        return False
    var code = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x)[unsafe_offset=1]) & 255  # word 1: X's dtype
    if (code != MEMBER_C64 and code != MEMBER_C128) or not entry[].record.named():
        return False
    try:
        var m = _method_index(entry[].record, op, method_query)
        return m >= 0 and schema_estimator_ref(entry[].record.index)[].methods[m].x_vector >= METHOD_X_FIELD2
    except:
        return False


def _x_vector(entry: MemberStatePtr, op: Int, method_query: Int, x: Int, x_dtype: Int) -> Int:
    """Lane thin2-core (row 23): the form the called method gives a RANK-1 X (SchemaMethod.x_vector: 1 one row, 2 one
    column, 0 none), read only when X is a strided descriptor of rank 1 (word 2 of mojolearn_strided); 0 otherwise.
    One bit test for every call without a strided X, one word read with one. (Lane w1183: or a session's own record, whose
    rank and extents stand at the same words, core/device_array_rule.mojo `device_lend_record`)."""
    if x == 0 or (x_dtype & (ADMIT_LAYOUT_STRIDED | DEVICE_ARRAY_OWN)) == 0 or (x_dtype & TABLE_X) != 0:
        return 0
    # lane thin4-core (D1 a): an X of rank 0, 1 or above 2 reads the method's form (x_vector_row / _column: rank 1, a
    # column also rank 0; x_lead_rows: rank 2 .. 8; x_any_rank: every rank); a rank-2 X pays the one compare it paid
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x)[unsafe_offset=2])
    if not entry[].record.named():
        return 0
    if rank == 2:
        # lane w14-core item 6 (fn42 in Python, Julia, Lean, MATLAB: InverseRealSHT of ONE (10, 10) coefficient set
        # answered (1, 200), not the field (10, 20)): a FIELD-FORM method (the spherical transforms: bit 60 of its
        # presented-form word, resolved at construction) keeps its form for a rank-2 X too, so the X is one field set
        # and the answer is laid out as one field. Every other rank-2 X: one length test, or one scan of the record's
        # handful of presented-form words, and 0 as before
        if len(entry[].record.present_ops) == 0:
            return 0
        var word = entry[].record.present_word(op, method_query)
        if word < 0 or ((word >> PRESENT_WORD_FIELD_SHIFT) & 1) == 0:
            return 0
    try:
        var m = _method_index(entry[].record, op, method_query)
        var form_of = schema_estimator_ref(entry[].record.index)[].methods[m].x_vector if m >= 0 else 0
        if rank == 1:
            return form_of if form_of != METHOD_X_LEAD_ROWS else 0
        if rank == 0:
            return form_of if (form_of == METHOD_X_VECTOR_COLUMN or form_of == METHOD_X_ANY_RANK) else 0
        return form_of if form_of >= METHOD_X_LEAD_ROWS else 0  # rank 3 .. 8 (a rank-3 X of a steps method: 0)
    except:
        return 0


def _x_answer_result(mut kept: List[ResultArray], x: Int, x_vector: Int):
    """Lane thin4-core (D1 a; was python_capi `_scalar_if` / `_in_rank` / `_in_shape` over a RESULT answer, and
    `_shaped`'s X shape for Generator.dropout): the method's answer (its first public field, output 0) laid out in X's
    terms by `_x_answer_extents` (a scalar, X's rank-1 length, X's shape); the bytes are not moved. Once per RESULT
    call of a method with an x form given a strided X of rank other than 2."""
    for f in range(len(kept)):  # small-loop(the fields of one answer: the first public one)
        if kept[f].name.startswith("@") or kept[f].name == "notices" or kept[f].name == "notice_categories":
            continue
        var k = _x_field_axes(x, x_vector)
        if k > 0:
            _x_field_answer(kept[f], x, k)
            return
        var rank = -1
        var extents = List[Int64](length=8, fill=Int64(0))
        _x_answer_extents(x, x_vector, kept[f].count(), rank,
                          MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(extents.unsafe_ptr())))
        if rank >= 0:
            var dims = List[Int](capacity=rank)
            for a in range(rank):  # small-loop(the answer's axes: at most 8)
                dims.append(Int(extents[a]))
            member_result_reshape(kept[f], dims^)
        _ = len(extents)  # written through its address above
        return


def _x_field_answer(mut field: ResultArray, x: Int, k: Int):
    """Lane fix-convc-audit (THE FIELD FORM; was the old package's spherical transforms' batch shape): the answer's rows
    axis (the core's, X's fields: core/member_host_door.mojo `member_host_call_result` lays the rest out as one field's
    extents) given back as X's LEADING axes (none for an X of one field). Untouched when X has fewer axes than one
    field (read whole by the member) or the rows are not X's leading product. Once per RESULT call of a field method."""
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x)
    var xr = Int(w[unsafe_offset=2])
    if xr < k or xr > 8 or field.rank < 1:
        return
    var lead = 1
    for a in range(xr - k):  # small-loop(X's leading axes: at most 6)
        lead *= Int(w[unsafe_offset=6 + a])
    if field.rows != lead or (field.rank > 2 and len(field.shape) != field.rank):
        return
    var dims = List[Int](capacity=xr - k + 7)
    for a in range(xr - k):  # small-loop(X's leading axes: at most 6)
        dims.append(Int(w[unsafe_offset=6 + a]))
    if field.rank == 2:
        dims.append(field.cols)
    elif field.rank > 2:
        for a in range(1, len(field.shape)):  # small-loop(the field's own axes: at most 7)
            dims.append(field.shape[a])
    if len(dims) <= 8:
        member_result_reshape(field, dims^)


def _x_field_form_extents(entry: MemberStatePtr, op: Int, query: Int, x: Int, x_vector: Int,
                          f: MutPointer[Int64, MutUntrackedOrigin]) raises:
    """Audit of lane fix-round2b (THE FIELD FORM's dst; MOJOLEARN_CALL_FORM_KEYWORDS): the answer of a call WITHOUT
    keywords laid out in X's terms as the RESULT call lays it out (`_x_field_answer` after core/member_result.mojo
    `member_result_field_rows`): X's leading axes (none for an X of one field), then one field's extents (the member's
    "field_block"), then 2 when a row holds twice their values. Words 8 .. 16 of the form `f`; untouched when the rows
    are not X's leading product or the row is not one field (the plain rank-2 form stands). Once per sizing call of a
    field-form method: one metadata read of the member's block."""
    var k = _x_field_axes(x, x_vector)
    # (w5-glcm: no `query < 0` test: a method without a query field is query -1 in the schema (core/member_schema_types
    # .mojo SchemaMethod.query), as `_x_vector` looks it up; the spherical transforms' __call__ is such a plain TRANSFORM,
    # so its dst kept the plain rank-2 (2, 72) where the RESULT call answers (2, 8, 9): Lean fn40 / fn42 / fn45)
    if k <= 0:
        return
    var m = _method_index(entry[].record, op, query)
    if m < 0:
        return
    var block = schema_estimator_ref(entry[].record.index)[].methods[m].field_block
    if block < 0:
        return
    var probe = MemberCall(entry[].plan.route, entry[].state)
    probe.block = block
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, probe)
    var ext = probe.dst
    if ext.home != MEMBER_HOME_HOST or ext.data == 0 or (ext.dtype & 255) != MEMBER_I64:
        return
    var n = ext.rows * max(ext.cols, 1)
    var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ext.data)
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x)
    var xr = Int(w[unsafe_offset=2])
    var lead = xr - k if xr >= k else 0
    var per = 1
    for a in range(n):  # small-loop(one field's extents: 2 or 3)
        per *= Int(src[unsafe_offset=a])
    var rows = Int(f[unsafe_offset=0])
    var cols = Int(f[unsafe_offset=1])
    var pairs = per > 0 and cols == 2 * per
    if per <= 0 or (cols != per and not pairs):
        return
    var lead_rows = 1
    for a in range(lead):  # small-loop(X's leading axes: at most 6)
        lead_rows *= Int(w[unsafe_offset=6 + a])
    var rank = lead + n + (1 if pairs else 0)
    if lead_rows != rows or rank < 1 or rank > 8:
        return
    var at = 0
    for a in range(lead):  # small-loop(X's leading axes)
        f[unsafe_offset=9 + at] = w[unsafe_offset=6 + a]
        at += 1
    for a in range(n):  # small-loop(one field's extents)
        f[unsafe_offset=9 + at] = src[unsafe_offset=a]
        at += 1
    if pairs:
        f[unsafe_offset=9 + at] = 2
        at += 1
    while at < 8:  # small-loop(the unused extent words)
        f[unsafe_offset=9 + at] = 0
        at += 1
    f[unsafe_offset=8] = Int64(rank)


@always_inline
def _x_field_axes(x: Int, x_vector: Int) -> Int:
    """Lane fix-convc-audit (THE FIELD FORM, core/member_schema_types.mojo `method_x_field_axes`): the trailing axes one
    field of the strided X at `x` spans (a real X of a complex method: one more, its (re, im) pairs); 0 for every other
    form (two compares, no descriptor read)."""
    if x_vector < METHOD_X_FIELD2:
        return 0
    var code = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x)[unsafe_offset=1]) & 255  # word 1: X's dtype
    return method_x_field_axes(x_vector, code != MEMBER_C64 and code != MEMBER_C128)


def _x_form_rows(x: Int, x_vector: Int, mut rows: Int, mut cols: Int) -> Bool:
    """Lane thin4-core (D1 a): the member's (rows, cols) of the strided X at `x` under the method's form `x_vector`
    (ROW: (1, d); COLUMN: (n, 1), a number (1, 1); LEAD_ROWS: (prod(leading), d); ANY_RANK: (size, 1)). False (rows
    and cols untouched) when the form does not apply to X's rank (a rank-2 X, a plain method): the caller keeps its
    own. Reads X's rank and extents (a few words); once per call that has a strided X."""
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x)
    var rank = Int(w[unsafe_offset=2])
    if x_vector == 0 or rank < 0 or rank > 8:
        return False
    var size = 1
    for a in range(rank):  # small-loop(X's axes: at most 8)
        size *= Int(w[unsafe_offset=6 + a])
    if x_vector == METHOD_X_ANY_RANK:
        rows = size
        cols = 1
        return True
    var k = _x_field_axes(x, x_vector)
    if k > 0:
        # lane fix-convc-audit (THE FIELD FORM): (prod(leading), prod(trailing k)); an X of fewer axes than one field
        # keeps the plain form (the member reads it, `batch_of`)
        if rank < k or rank < 2:
            return False
        var lead_rows = 1
        for a in range(rank - k):  # small-loop(X's leading axes: at most 6)
            lead_rows *= Int(w[unsafe_offset=6 + a])
        var field = 1
        for a in range(rank - k, rank):  # small-loop(the field's axes: 2 .. 4)
            field *= Int(w[unsafe_offset=6 + a])
        rows = lead_rows
        cols = field
        return True
    if x_vector == METHOD_X_LEAD_ROWS:
        if rank < 2:
            return False
        var d = Int(w[unsafe_offset=6 + rank - 1])
        var lead = 1
        for a in range(rank - 1):  # small-loop(X's leading axes)
            lead *= Int(w[unsafe_offset=6 + a])
        rows = lead
        cols = d
        return True
    if rank > 1:
        return False
    var n = Int(w[unsafe_offset=6]) if rank == 1 else 1
    if x_vector == METHOD_X_VECTOR_ROW:
        rows = 1
        cols = n
    else:
        rows = n
        cols = 1
    return True


def _x_answer_extents(x: Int, x_vector: Int, count: Int, mut rank: Int, extents: MutPointer[Int64, MutUntrackedOrigin]):
    """Lane thin4-core (D1 a; was python_capi `_scalar_if`, `_in_rank`, `_in_shape`): the ANSWER's rank and extents in X's
    terms, for an answer of `count` elements (rank / extents as the plain form gave them on entry, kept when no rule
    applies): x_vector_row of a vector X: one value -> rank 0; x_vector_column: a number X and one value -> rank 0, a
    vector X -> rank 1 (count,); x_lead_rows / x_any_rank: count == X's size -> X's rank and extents (a number X: rank 0).
    Once per sizing call or RESULT answer of such a method."""
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x)
    var xr = Int(w[unsafe_offset=2])
    if x_vector == 0 or xr < 0 or xr > 8 or count < 0:
        return
    if x_vector == METHOD_X_LEAD_ROWS or x_vector == METHOD_X_ANY_RANK:
        var size = 1
        for a in range(xr):  # small-loop(X's axes: at most 8)
            size *= Int(w[unsafe_offset=6 + a])
        if size != count:
            return
        rank = xr
        for a in range(8):  # small-loop(the eight extent words)
            extents[unsafe_offset=a] = w[unsafe_offset=6 + a] if a < xr else Int64(0)
        return
    if x_vector == METHOD_X_VECTOR_ROW:
        if xr == 1 and count == 1:
            rank = 0
            for a in range(8):  # small-loop(the eight extent words)
                extents[unsafe_offset=a] = 0
        return
    # METHOD_X_VECTOR_COLUMN
    if xr == 0 and count == 1:
        rank = 0
        for a in range(8):  # small-loop(the eight extent words)
            extents[unsafe_offset=a] = 0
    elif xr == 1:
        rank = 1
        extents[unsafe_offset=0] = Int64(count)
        for a in range(1, 8):  # small-loop(the extent words past the first)
            extents[unsafe_offset=a] = 0


def _x_admit_ranks(x_vector: Int, given: Bool) -> Int:
    """core/admission_array.mojo `admission_x_ranks` (lane core11): one rule for the call and its sizing."""
    return admission_x_ranks(x_vector, given)


def _strided_in(mut call: MemberCall, mask: Int, family: Int, mut held: _StridedHeld, x_vector: Int = 0,
                ids: Bool = False, kind: Int = -1, x_complex: Bool = False) raises:
    """THE STRIDED X, y AND WEIGHTS of a call (interface version 14, lane core-admission W-ADM2, applied by lane
    wire5-core at the C boundary so no core cast changes its signature): each view whose dtype word carries
    MOJOLEARN_LAYOUT_STRIDED is admitted by core/admission_array.mojo `admission_array` in Python's words and replaced by
    the view the core's casts read (by pointer when dense in an accepted dtype, else ONE converted copy kept in `held`):
    X rank 2 (rank 3: n x t x f, its steps the second extent), accepted as the core's reals (as given: the given dtypes)
    and written float32 when converted; y rank 1 or 2 (rank 2: MOJOLEARN_LAYOUT_Y_MATRIX or-ed in, the descriptor says
    its rank), ints kept; weights rank 1, float32 or float64 (rank 0: one weight for every row, filled into
    `held.weights_fill`, which the callers keep alive with `held`: lane doors-meta D6). CARE: three bit tests and one
    compare (a given empty sample_weight) for a call without a strided word.
    THE TABLE X (lane old-python-core r2 F8; MOJOLEARN_X_TABLE): admitted once by core/admission_table.mojo
    `table_admit` into `held.x` (the dense float32 X, the keyed columns' keys and info rows, one block), `call.x` the
    dense X and `call.x_text` / `x_text_info` the keys, which the Gbdt member and the members of MEMBER_X_TEXTS (the
    encoders and the compositions that hold them) read: any other member is refused in words when the table holds a
    column that is not numbers. One more bit test for every other call."""
    if ((call.x.data != 0 and (call.x.dtype & MEMBER_LAYOUT_DEVICE) != 0)
            or (call.y.data != 0 and (call.y.dtype & MEMBER_LAYOUT_DEVICE) != 0)
            or (call.weights.data != 0 and (call.weights.dtype & MEMBER_LAYOUT_DEVICE) != 0)):
        # lane interchange: three bit tests per call. (Lane w1452: a CALLER's own device tensor as X, y or sample_weight
        # does not reach this function: `_callers_placed` made it the record a Session lends, or host words, before; the
        # refusals below are for a record that did)
        # Lane w887: an X a SESSION lends an estimator node (DEVICE_ARRAY_OWN, given only where `_member_reads_inside`
        # answered that the state reads it) becomes a hand-off slot, which `held` frees after the member call
        if call.x.data != 0 and (call.x.dtype & DEVICE_ARRAY_OWN) != 0:
            # lane w927 (reached since core/dlpack_in.mojo `dlpack_lower_one` passes the session's record on): what the
            # hand-off reads is checked where it is read, on this path alone (`own_lend_matrix`). Lane w930a: the weights
            # beside it are a host array (y too, unless it is lent), admitted below as beside a host X (this branch returned
            # before them, so a weighted fit was refused a lent X): the members take them so from a Pipeline's hand-off
            # (lane w1132c: a kind that reads its arrays as given takes float64 words where they lie, given only where
            # `_member_reads_inside` answered bit 16: one AND and one load for a lent X)
            # (lane w1143: int32 and float64 to every other kind too, bit 128: float32 rows are made of them there)
            var x_given = (mask & MEMBER_X_AS_GIVEN) != 0
            # (lane w1183) AN X OF ANY RANK, FOR EVERY FAMILY, BY THE ADMISSION'S OWN RULE FOR A HOST X (below): the ranks the
            # method takes, any other refused in its words with nothing brought home; a vector, or axes past the second, in
            # the method's form (its record holds the rank and the extents where a descriptor does); three axes with their
            # steps. One load and one bit test for a lent matrix. (Before, three families were lent three axes, one a vector,
            # and every other's X, y and weights came home)
            var record = call.x.data
            var x_rank = own_lend_rank(record)
            var x_ranks = _x_admit_ranks(x_vector, x_given)
            if x_rank < 0 or x_rank > 8 or (x_ranks & (1 << x_rank)) == 0:
                raise Error(admission_rank_text(String("X"), x_rank, x_ranks))
            # (lane w1180) the times of a Prophet model, a vector in any of the three: its member widens them on the device
            var times = x_given and family == MEMBER_FAMILY_FORECAST_X and x_rank == 1
            # (lane w1178) a complex64 field, of a spherical transform alone: two words an element
            var at = own_lend_matrix(record, call.x.rows, call.x.cols, True,
                                     not x_given or times or family == MEMBER_FAMILY_SIGNAL, family == MEMBER_FAMILY_FFT)
            var x_dtype = own_lend_dtype(record)
            var lent_steps = own_lend_steps(record) if x_vector < METHOD_X_LEAD_ROWS else 0
            var x_rows = call.x.rows
            var x_cols = max(call.x.cols, 1)  # (a vector taken as given: one column)
            if x_rank != 2:
                _ = _x_form_rows(record, x_vector, x_rows, x_cols)  # (False: its rows as they are)
            elif x_vector == METHOD_X_ANY_RANK:
                x_rows *= x_cols
                x_cols = 1
            held.keeps = own_lend_keeps(record)
            # lane w1090c: sample weights lent beside it (given only where `_member_reads_inside` answered bit 8) are a
            # slot of their own float32 words, which the host door admits where they lie (core/member_handed_y.mojo
            # `handed_weights`); before, weights on a device beside a lent X were refused. One bit test for a lent X
            var w_at = 0
            if call.weights.data != 0 and (call.weights.dtype & MEMBER_LAYOUT_DEVICE) != 0:
                if (call.weights.dtype & DEVICE_ARRAY_OWN) == 0:
                    raise Error("TypeError: sample_weight is a device array (MOJOLEARN_LAYOUT_DEVICE): an estimator reads "
                        + "host arrays; copy it to the host first (PyTorch: .cpu(), CuPy: .get(), JAX: jax.device_get)")
                w_at = own_lend_weights(call.weights.data, call.weights.rows)
            # lane w1090: a fit's y lent beside it (given only where `_member_reads_inside` answered bit 2) is a second slot
            # of its own words, float32 or int32; the host door reads it where it lies (core/member_handed_y.mojo). One bit
            # test for a lent X
            var y_at = 0
            var y_dtype = 0
            var y_rank = 0
            if call.y.data != 0 and (call.y.dtype & MEMBER_LAYOUT_DEVICE) != 0:
                if (call.y.dtype & DEVICE_ARRAY_OWN) == 0:
                    raise Error("TypeError: y is a device array (MOJOLEARN_LAYOUT_DEVICE): an estimator reads host "
                        + "arrays; copy it to the host first (PyTorch: .cpu(), CuPy: .get(), JAX: jax.device_get)")
                y_at = own_lend_targets(call.y.data, call.y.rows, call.y.cols, y_dtype, y_rank,
                                        (mask & MEMBER_Y_AS_GIVEN) != 0 or times)
            held.lent.append(MemberLent(call.route, at, x_rows, x_cols, x_dtype))
            if x_given and x_dtype == MEMBER_I32 and family == MEMBER_FAMILY_SIGNAL:
                # (lane w1197) a signal of whole numbers: float64 there, every int32 exactly, as the host admission widens it
                var signal = member_y_floats(call.route, held.lent[0].slot.view(), True)
                swap(held.lent[0].slot, signal)
                member_handoff_free(signal)
                x_dtype = MEMBER_F64
            var x_floats = (x_given or x_dtype == MEMBER_F32 or x_dtype == MEMBER_C64
                            or member_lent_floats(call.route, held.lent[0]))
            call.x = held.lent[0].slot.view()
            if not x_floats:
                # (a float64 X that float32 cannot hold: home, once and counted, for the host's refusal)
                held.lent_home = member_handoff_home(call.route, call.x)
                call.x = MemberMatrix(Int(held.lent_home.unsafe_ptr()), call.x.rows, call.x.cols, MEMBER_F64)
            if y_at != 0:
                held.lent.append(MemberLent(call.route, y_at, call.y.rows, call.y.cols, y_dtype))
                if times and y_dtype == MEMBER_F64:
                    # (lane w1180) an earlier call's float64 answer as the series beside them: float32 there, as the host casts
                    # it; one that float32 cannot hold comes home, once and counted, for the host's refusal
                    if member_lent_floats(call.route, held.lent[1]):
                        y_dtype = MEMBER_F32
                call.y = held.lent[1].slot.view()
                if times and y_dtype == MEMBER_F64:
                    held.lent_home = member_handoff_home(call.route, call.y)
                    call.y = MemberMatrix(Int(held.lent_home.unsafe_ptr()), call.y.rows, call.y.cols, MEMBER_F64)
                call.y.dtype = y_dtype | (MEMBER_Y_MATRIX if y_rank == 2 else 0)
            if w_at != 0:
                held.lent.append(MemberLent(call.route, w_at, call.weights.rows, 1))
                call.weights = held.lent[len(held.lent) - 1].slot.view()
            call.x.steps = lent_steps
        elif (call.x.data == 0 and call.weights.data == 0 and call.y.data != 0 and (call.y.dtype & DEVICE_ARRAY_OWN) != 0):
            # (lane w1132c) A y WITH NO X: a series, durations, of a fit that has none (given only where
            # `_member_reads_inside` answered bit 32). Reached by such a call alone; before, it was refused below
            held.keeps = own_lend_keeps(call.y.data)  # (lane w1150: such a call has no X to say it)
            var alone_dtype = 0
            var alone_rank = 0
            var alone_at = own_lend_targets(call.y.data, call.y.rows, call.y.cols, alone_dtype, alone_rank,
                                            (mask & MEMBER_Y_AS_GIVEN) != 0)
            held.lent.append(MemberLent(call.route, alone_at, call.y.rows, call.y.cols, alone_dtype))
            call.y = held.lent[0].slot.view()
            call.y.dtype = alone_dtype | (MEMBER_Y_MATRIX if alone_rank == 2 else 0)
        else:
            var which = String("X") if (call.x.data != 0 and (call.x.dtype & MEMBER_LAYOUT_DEVICE) != 0) else (
                String("y") if (call.y.data != 0 and (call.y.dtype & MEMBER_LAYOUT_DEVICE) != 0)
                else String("sample_weight"))
            raise Error("TypeError: " + which + " is a device array (MOJOLEARN_LAYOUT_DEVICE): an estimator reads host "
                + "arrays; copy it to the host first (PyTorch: .cpu(), CuPy: .get(), JAX: jax.device_get)")
    var x_rank3 = False  # w5-python: X admitted as n x t x f (its y may then be of that rank too)
    if (call.x.dtype & MEMBER_LAYOUT_SPARSE) != 0 and sparse_parts_described(call.x.data):
        # lane core12 (last-py N2): a sparse X whose parts are strided descriptors, admitted once into the plain
        # descriptor every sparse reader takes (core/sparse_strided_parts.mojo); one AND for every other call
        call.x.data = sparse_strided_parts(call.x.data, "X", held.sparse)
    elif (call.x.dtype & TABLE_X) != 0 and call.x.data != 0:
        table_call_in(call, family, held.x, kind, mask)  # lane forms-c: the one body the Mojo API's Member calls too
    elif (call.x.dtype & ADMIT_LAYOUT_STRIDED) != 0 and call.x.data != 0:
        var given = (mask & MEMBER_X_AS_GIVEN) != 0
        var accept = ADMIT_ACCEPT_GIVEN if given else ADMIT_ACCEPT_CORE_REALS
        if (mask & MEMBER_X_FP_WORDS) != 0:
            # lane doors-data D5: fingerprint words (uint8 / int8 / bool / int16 / uint16 / uint32 / uint64) by pointer,
            # their bytes read as packed bits by the k-NN member; one AND for every other state
            accept |= _ACCEPT_FP_WORDS
        if x_complex:
            # w2-core-b: a complex X of a field-form method (`_x_complex_given`) taken in its own dtype, as the dense C
            # call hands it on; the member takes or refuses it in its own words. One Bool for every other call
            accept |= (1 << MEMBER_C64) | (1 << MEMBER_C128)
        var x_ranks = _x_admit_ranks(x_vector, given)
        var desc = call.x.data
        # lane core12 (core11 / last-g2 doubt, the ids X): a method whose X is int64 ids (`ids`, SchemaMethod.x_ids)
        # never meets the float32 conversion (a float64 id above 2^24 would round) and its integers go to int64 (an
        # int64 id above 2^53 would round in float64): a dense X (a size-1 axis of any stride is dense: `_c_dense`,
        # MATLAB's 1 x n X(:).') is taken by pointer as before; a non-dense one is copied exactly, then cast to int64
        # once by `member_call_ids_x`. One Bool for every other call
        var a = admission_array(desc, accept, x_ranks, "X", ids, not given and not ids, held.x)
        if (mask & MEMBER_X_FP_WORDS) != 0 and (a.dtype & ADMIT_LAYOUT_COLUMN_MAJOR) != 0:
            # lane w64-r-int-arrays (box job cpc1-0006, py110 / py111 / p3svm_tanimoto_case_width: R's raw matrix, a
            # MATLAB / Julia uint8 matrix): fingerprint words are read as packed ROWS of bytes (cluster/neighbors_member
            # `_fp_dense`, the SVM and GP Tanimoto states), so a Fortran-order matrix taken by pointer is copied ONCE
            # into C order here (core/array_contiguous.mojo: row tasks across the cores, bytes as stored); a C-order X
            # stays by pointer. One AND for every other call; a converted answer is C order already
            var need = array_contiguous_bytes(desc)
            # (audit w64a-admission: unfilled, as admission_array's copies: the copy writes every byte read after it;
            # was a zero fill, a second pass over X)
            held.x = List[UInt64](unsafe_uninit_length=max((need + 7) // 8, 1))
            array_contiguous(desc, Int(held.x.unsafe_ptr()), need)
            a.address = Int(held.x.unsafe_ptr())
            a.dtype = a.dtype & ~ADMIT_LAYOUT_COLUMN_MAJOR
            a.copied = True
        x_rank3 = a.rank == 3
        var steps = 0
        if a.rank == 3 and x_vector < METHOD_X_LEAD_ROWS:
            steps = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)[unsafe_offset=7])  # extents[1]
        var form_rows = a.rows
        var form_cols = a.cols
        if a.rank != 2 and _x_form_rows(desc, x_vector, form_rows, form_cols):
            # the method's form of X's rank (one row, one column, its leading rows, its values in one column): the
            # admitted buffer is C order (by pointer only when C-dense), so the form is a view of the same words
            call.x = MemberMatrix(a.address, form_rows, form_cols, a.dtype)
        elif a.rank == 2 and x_vector == METHOD_X_ANY_RANK and a.rows * a.cols > 0:
            # x_any_rank of a matrix: its values in C order as one column; a Fortran-order matrix taken by pointer is
            # copied once into C order first (lane thin4-core; was numpy's reshape(-1, 1) in the adapter)
            var address = a.address
            if (a.dtype & ADMIT_LAYOUT_COLUMN_MAJOR) != 0:
                var need = array_contiguous_bytes(desc)
                held.x = List[UInt64](length=(need + 7) // 8, fill=UInt64(0))
                array_contiguous(desc, Int(held.x.unsafe_ptr()), need)
                address = Int(held.x.unsafe_ptr())
            call.x = MemberMatrix(address, a.rows * a.cols, 1, a.dtype & ~ADMIT_LAYOUT_COLUMN_MAJOR)
        else:
            call.x = MemberMatrix(a.address, a.rows, a.cols, a.dtype)
        call.x.steps = steps
    if (call.y.dtype & TABLE_X) != 0 and call.y.data != 0:
        # lane caps2-core (caps-behind-c item 1): a y given as a table of Arrow boolean / integer / floating columns
        # (a pyarrow Array / ChunkedArray / Table, a Polars Series / DataFrame: the old door's inputs) is admitted once
        # by core/arrow_table_plan.mojo `table_numeric_array` into `held.y` (one C-order array, row units across the
        # cores); the columns' own dtype is kept as the label dtype as the strided rule keeps it. One bit test for
        # every other call
        var t = table_numeric_array("y", call.y.data, ADMIT_ACCEPT_CORE_REALS, held.y)
        # audit interchange (one label dtype per input dtype, whatever container): a column the strided y takes as it
        # is (int32: ADMIT_ACCEPT_CORE_REALS) keeps its dtype when written too (several chunks), as one clean chunk
        # read by pointer and a NumPy int32 y do (core/arrow_table_plan.mojo `table_label_word`, the same rule)
        if t.source != t.dtype and t.source >= 0 and (member_present_keeps_label_dtype(t.source)
                                                       or (ADMIT_ACCEPT_CORE_REALS & (1 << t.source)) != 0):
            held.y_source = t.source
        call.y = MemberMatrix(t.address, t.rows, t.cols, t.dtype | (MEMBER_Y_MATRIX if t.rank == 2 else 0))
    elif (call.y.dtype & ADMIT_LAYOUT_STRIDED) != 0 and call.y.data != 0:
        var given = (mask & MEMBER_Y_AS_GIVEN) != 0
        # lane core12 (last-g2 FOR core 6): a y taken as given also takes R's 4-byte LOGICAL (MOJOLEARN_DTYPE_BOOL32)
        # as it is (by pointer when dense, laid out once otherwise): the label dtype the dense y path keeps, so no
        # adapter keeps a dense LGLSXP branch beside the described y
        # w5-python: beside an n x t x f X, a y of the same rank 3 (an NN block's backward grad_output, the schema's
        # y:F32[n,t,f]) is admitted too, its rows the first extent and its other extents one row each, as the plain C
        # call lends it; was refused "y must have 1 or 2 dimensions, got 3" before the member read the call. A y of rank
        # 3 beside any other X is still refused in those words. One Bool per call
        var a = admission_array(call.y.data, (ADMIT_ACCEPT_GIVEN | (1 << MEMBER_BOOL32)) if given
                                else ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1_OR_2 | ((1 << 3) if x_rank3 else 0), "y",
                                True, False, held.y)
        if a.copied:  # lane doors-data D1: one Bool for a y read by pointer (audit doors-data A: the load moved in)
            var source = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.y.data)[unsafe_offset=1])  # word 1: dtype
            if source != (a.dtype & 255) and member_present_keeps_label_dtype(source):
                held.y_source = source
        call.y = MemberMatrix(a.address, a.rows, a.cols, a.dtype | (MEMBER_Y_MATRIX if a.rank >= 2 else 0))
        if a.rows == 0:
            call.y.data = a.address if a.address != 0 else 1  # a given empty y stays given (decision (o))
    if (call.weights.dtype & TABLE_X) != 0 and call.weights.data != 0:
        # lane caps2-core (caps-behind-c item 1): a sample_weight given as a one-column table of Arrow numbers, written
        # float32 or float64 (the weights' two dtypes) once into `held.weights`; one bit test for every other call
        var t = table_numeric_array("sample_weight", call.weights.data, ADMIT_ACCEPT_FLOATS, held.weights)
        if t.cols != 1:
            raise Error("ValueError: sample_weight is a table of " + String(t.cols)
                        + " columns; sample_weight is one column (one weight per row)")
        call.weights = MemberMatrix(t.address, t.rows, 1, t.dtype)
    elif (call.weights.dtype & ADMIT_LAYOUT_STRIDED) != 0 and call.weights.data != 0:
        # lane doors-meta D6: rank 0 too (bit 1 << 0), a scalar weight broadcast to X's rows as the deleted door did
        # (e8b04101e1^ bindings/admitted_family_door.mojo:412 `_weight_buffer`, scikit-learn's _check_sample_weight)
        # lane w35-core (orchestrator, wave34-core-causes: a 2-D weight given as a vector of its row count was read as
        # its first n values): rank 2 is admitted too, with its whole shape, for the family whose estimators take one
        # weight a step (MEMBER_FAMILY_SEQUENCE: (n_records, max_length), sequence/sequence_member.mojo reads the
        # columns); every other estimator takes one weight a row and refuses a matrix in words naming its shape
        var a = admission_array(call.weights.data, ADMIT_ACCEPT_FLOATS, ADMIT_RANK_1 | 1 | (1 << 2), "sample_weight",
                                False, True, held.weights)
        if a.rank == 2 and family != MEMBER_FAMILY_SEQUENCE:
            raise Error("ValueError: Sample weights must be 1D array or scalar: sample_weight has shape ("
                        + String(a.rows) + ", " + String(a.cols) + "); give one weight per row of X ("
                        + String(call.x.rows if call.x.data != 0 else a.rows) + ",)")
        if a.rank == 2:
            call.weights = MemberMatrix(a.address, a.rows, a.cols, a.dtype)  # one weight a step, the shape kept
        elif a.rank == 0:
            var value = Float32(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a.address)[]) if (
                (a.dtype & 255) == MEMBER_F64) else MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a.address)[]
            var n = call.x.rows if call.x.data != 0 else 0
            held.weights_fill = List[Float32](unsafe_uninit_length=max(n, 1))
            admitted_fill[DType.float32](MutPointer[Float32, MutUntrackedOrigin](
                unsafe_from_address=Int(held.weights_fill.unsafe_ptr())), n, value)  # row tasks across the cores
            call.weights = MemberMatrix(Int(held.weights_fill.unsafe_ptr()), n, 1, MEMBER_F32)
        else:
            call.weights = MemberMatrix(a.address, a.rows, 1, a.dtype)
            if a.rows == 0:
                call.weights.data = a.address if a.address != 0 else 1  # given and empty (below), as y's rule
    if call.weights.data != 0 and call.weights.rows == 0 and call.x.rows > 0:
        # lane doors-meta D6: a GIVEN EMPTY sample_weight (`_w_view`) is refused in the deleted door's words
        # (check_sample_weight, e8b04101e1^ bindings/admitted_family_door.mojo:412); one compare for every other call
        raise Error("ValueError: sample_weight.shape == (0,), expected (" + String(call.x.rows) + ",)!")


def _x_view(x: Int, rows: Int, cols: Int, x_dtype: Int) -> MemberMatrix:
    """A call's X (lane sfix-geo): as `_y_view`, a non-NULL X of 0 rows keeps its WIDTH (given() stays false, so
    every "no X" test is unchanged), so an empty X is refused in Python's words with its shape: numpy's (0, 3), as
    the doors print it (`admitted_rows_shape`, HDBSCAN's `hdbscan_query_empty`: "points_to_predict is empty, shape
    (0, 3)"); `_view` dropped the width and every such refusal read (0, 0). One compare per call. A TABLE X (lane
    old-python-core r2 F8) is kept as a one-element placeholder that `_strided_in` resolves (its rows / cols unread)."""
    if x != 0 and (x_dtype & TABLE_X) != 0:
        return MemberMatrix(x, 1, 1, x_dtype)
    return _y_view(x, rows, cols, x_dtype)


#: The largest element count of a caller's matrix (2^59 - 1: its byte count, at most 16 bytes an element, fits an int64);
#: the header's COUNTS rule (lane AUDIT-W2-CAPI). The most named values one call takes (the largest array value).
comptime _ELEMENTS_MAX = 576460752303423487
comptime _NAMED_MAX = 16777216


def _dst_described(desc: Int, what: String) raises -> MemberMatrix:
    """Lane core12 (last-g2 FOR core 5; was Julia `_out_dst`'s eltype / size / PermutedDimsArray tests): a dst given as
    a WRITABLE `mojolearn_strided` descriptor (MOJOLEARN_LAYOUT_STRIDED in its dtype word); its rule (rank 0 .. 2, native
    byte order, C- or F-dense, no wrapping size, no NULL with elements) is core/admission_array.mojo
    `admission_dst_described` (lane w461a: moved there so a native check asks it). Once per described dst."""
    var rows = 0
    var cols = 0
    var word = admission_dst_described(desc, what, rows, cols)
    return _view(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)[unsafe_offset=0]), rows, cols, word)


def _bad_matrix(name: String, data: Int, rows: Int, cols: Int) -> String:
    """The argument refusal of a view, "" when it is well formed (NULL with 0 rows is "not given"). A rows x cols past
    _ELEMENTS_MAX is refused before any product is formed (lane AUDIT-W2-CAPI: the core's rows * cols, and its byte
    count, wrapped for a hostile shape). One compare and one division per view, once per call."""
    if rows < 0 or cols < 0:
        return name + ": negative shape (" + String(rows) + ", " + String(cols) + ")"
    if rows > 0 and data == 0:
        return name + " is NULL with " + String(rows) + " rows"
    if cols > 0 and rows > _ELEMENTS_MAX // cols:
        return (name + ": " + String(rows) + " x " + String(cols) + " is more than " + String(_ELEMENTS_MAX)
            + " elements (no buffer of that size exists)")
    return String("")


def _x_checked_cols(cols: Int, x_dtype: Int) -> Int:
    """The width `_bad_matrix` checks X at (lane w52-core, wave51-cross A1; R test-standard_scaler.R:48, job 0105): a
    rank-1 STRIDED X comes with cols = MOJOLEARN_FEATURES_VECTOR (R's glue, r/mojolearn/src/mojolearn_glue.c, sends a
    vector as one rank-1 descriptor); the call reads the descriptor's own shape (`_x_cols`, `_strided_in`), so the
    argument check takes it as rows x 0 and the method's vector rule (core/admission_array.mojo `admission_x_ranks`)
    answers in its words, never "x: negative shape (3, -1)". Any other -1 stays refused. Two compares per call."""
    if cols == _CAPI_FEATURES_VECTOR and x_dtype >= 0 and (x_dtype & ADMIT_LAYOUT_STRIDED) != 0:
        return 0
    return cols


# ---- info


#| /* MOJOLEARN_CORE_ABI_VERSION of the loaded library: compare it with the header's before any call. This first call is
#|  * also where the core does its once-per-process setup before any device context (core/process_setup.mojo): the AMD
#|  * GPU library bounds MAX's device memory manager to 1 GiB per process there (it sets
#|  * MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE unless the caller set it), in a program that links the library and in
#|  * one that opens it at run time alike. Calling it again costs one
#|  * process-wide slot lookup. An adapter calls it at load, before anything else. */
#| int64_t mojolearn_core_abi_version(void);
@export
def mojolearn_core_abi_version() abi("C") -> Int:
    # the experiment-define refusals (imports above): compile-time, every build of this root
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert FAMILY_GUARDS_OK, "invalid integrated experiment configuration (a family's guards)"
    # the handshake every adapter calls first (capi/mojolearn_core.h): the core's once-per-process setup before any
    # device context (core/process_setup.mojo: the AMD memory-manager check; one slot lookup after the first call)
    process_setup()
    # audit changed-only (2026-12-10, D1): the version into the process slot every reader reads
    # (core/package_version_read.mojo): once per process; each later handshake is one slot lookup and one acquire
    # load (the Mojo adapter's handshake runs once per construction and per verify, never per fit / predict call)
    package_version_publish(String(PACKAGE_VERSION))
    # lane w878: this library's own C entries, published where the library is loaded: what runs INSIDE it calls them (a
    # Session's function nodes, the estimators' function forms, the workflow's steps, the verify), and no published
    # entry reaches this one (tools/mojo_name_lint.py address-cycle). A repeat is one slot fetch and one acquire load.
    # Refused only by a slot another build made, and then in words by the first call through it (core/verify_c.mojo)
    try:
        verify_publish_c_entries()
    except:
        pass
    return CAPI_ABI_VERSION


#| /* The hash of the estimator schema the library was built from (tools/ops/gen_member_schema.py writes it from the
#|  * canonical JSON of the files of core/schema/; MOJOLEARN_SCHEMA_HASH in mojolearn_estimators.h and "schema_hash" in
#|  * capi/mojolearn_api.json carry the same number). An adapter generated from other schema data compares it at
#|  * load and refuses with a clear text. */
#| int64_t mojolearn_core_schema_hash(void);
@export
def mojolearn_core_schema_hash() abi("C") -> Int:
    return SCHEMA_HASH


#| /* ABI 10: the package version this library was generated with (core/member_schema_table.mojo SCHEMA_PACKAGE_VERSION,
#|  * the version file of the Python package read by the generator), UTF-8 into buf with a NUL (a short buffer refused,
#|  * nothing written), *length its bytes (written first: buf NULL asks the length). */
#| int64_t mojolearn_core_version(char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_core_version(buf: Int, cap: Int, length: Int) abi("C") -> Int:
    """ABI 10 (a-python SHARED NEED; spec 7.2 W1): the package version this library was generated with
    (core/package_version.mojo PACKAGE_VERSION, read by the generator from the package's version file; the literal is
    compiled into the C root only, audit changed-only D1): NUL-ended into buf (a short buffer refused, nothing
    written), *length its bytes; buf NULL asks the length. core/package_version_read.mojo asks it of the front when
    the handshake did not publish the version (a C user that skipped mojolearn_core_abi_version)."""
    var version = String(PACKAGE_VERSION)
    if length != 0:
        _put(length, version.byte_length())  # first: a refused buffer still answers the length
    try:
        _copy_name(version, buf, cap, "the version")
        return CAPI_OK
    except error:
        return _arguments_as_raised(String(error))


@export
def mojolearn_core_version_probe(word: Int) abi("C") -> Int:
    """INTERNAL (lane reuse-probe, 2026-12-11; not in mojolearn_core.h, the manifest or any adapter:
    tools/ops/check_capi_header.py INTERNAL_EXPORTS): THE VERSION PROBE. The NUL-ended text `word` replaces the package
    version every reader of this process answers (core/package_version_read.mojo `package_version_probe`), so one verify
    run of the SAME bytes with only the version word changed shows which lanes' digests cover the version
    (tools/release_changed.py THE VERSION PROBE). 0 done; 2 refused, words in mojolearn_core_last_error: NULL, empty,
    this library's own version (a probe that changes nothing proves nothing), no matching MOJOLEARN_VERSION_PROBE in
    the environment, or a process that already read its version. Only tools/ops/core_verify_probe.py calls it, once
    per process, after the handshake and before any lane. No product path calls it: no existing caller pays anything.
    A USER CANNOT CALL IT TO ANY EFFECT BY ACCIDENT (audit reuse-probe, 2026-12-11): the shipped bytes are the probed
    bytes, so the entry is present in every library, and it refuses unless (1) the environment word
    MOJOLEARN_VERSION_PROBE, which only the verify tool sets, holds exactly the same word, and (2) nothing in this
    process has read the version yet (core/package_version_read.mojo `package_version_probe`: a one-way latch every
    reader sets, read under the slot's lock; a second probe is refused too)."""
    if word == 0:
        return _arguments("mojolearn_core_version_probe: word must not be NULL")
    var text = _c_text(word)
    if text.byte_length() == 0 or text == String(PACKAGE_VERSION):
        return _arguments("mojolearn_core_version_probe: the probe word must be a text other than this library's "
            + "version " + String(PACKAGE_VERSION) + ", got '" + text + "'")
    if String(getenv("MOJOLEARN_VERSION_PROBE", "")) != text:
        return _arguments("mojolearn_core_version_probe: an internal entry of the verify tool "
            + "(it checks how the library reads its version); refused unless MOJOLEARN_VERSION_PROBE holds the same "
            + "word")
    var refused = package_version_probe(text)
    if refused.byte_length() > 0:
        return _arguments("mojolearn_core_version_probe: " + refused)
    return CAPI_OK


#| /* The citation text of this library (2026-12-08; added under ABI 15, which is not yet released; no signature changes):
#|  * the paper's BibTeX entry, then a software entry carrying this library's version and the software
#|  * concept DOI, which covers every release. UTF-8 into buf with a NUL (a short buffer refused, nothing written), *length its bytes (written
#|  * first: buf NULL asks the length). Every adapter's `cite` prints this text and adds nothing. */
#| int64_t mojolearn_core_citation(char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_core_citation(buf: Int, cap: Int, length: Int) abi("C") -> Int:
    """The citation text of this library (core/citation_text.mojo: the paper's BibTeX entry, then a software entry
    with this library's version and the software concept DOI), with the conventions of mojolearn_core_version:
    NUL-ended into buf (a short buffer refused, nothing written), *length its bytes; buf NULL asks the length. An
    adapter's `cite` prints it and adds nothing. Once per ask."""
    var text = citation_text()
    if length != 0:
        _put(length, text.byte_length())  # first: a refused buffer still answers the length
    try:
        _copy_name(text, buf, cap, "the citation")
        return CAPI_OK
    except error:
        return _arguments_as_raised(String(error))


#| /* The calling thread's last refusal text (UTF-8). Returns its full length in bytes (no terminator),
#|  * 0 when this thread has none. Copies at most cap-1 bytes into buf and terminates it with NUL when
#|  * buf != NULL and cap > 0 (call with buf NULL to size a buffer). */
#| int64_t mojolearn_core_last_error(char *buf, int64_t cap);
@export
def mojolearn_core_last_error(buf: Int, cap: Int) abi("C") -> Int:
    return last_error_get(buf, cap)


#| /* ABI 15 (lane behind-c-a for behind-c-b B8; same bump): THE CALLING THREAD'S LAST REFUSAL AS A RESULT, read with the
#|  * one RESULT reader (no adapter parses the text): "kind" TEXT rank 0 (the class word; "Error" when the text names
#|  * none), "message" TEXT rank 0 (the text before its first "\n@" field line), "text" TEXT rank 0 (the whole text), one
#|  * TEXT rank-0 field per "@<name>: <value>" line but "problem", and "problems" a LIST (in "@nesting") of TUPLE items
#|  * (name, op, why) from the "@problem: <name>\t<op>\t<why>" lines, op MOJOLEARN_DTYPE_NONE for a value. The warnings a
#|  * refused FUNCTION gave before its refusal (cross_val_score's fits; a refused fit's are its state's,
#|  * mojolearn_estimator_notice) are this RESULT's, read with mojolearn_result_notice before it is freed: a caller warns,
#|  * then raises. In the text they are its last lines, "@notice: <category>\t<text>". And what the refusal IS, for a
#|  * program to act on, nine TEXT rank-0 fields on every refusal ("" where it states none): "error" the stable identifier
#|  * (MOJOLEARN_ERROR_*, mojolearn_estimators.h: "INVALID_ARGUMENT", "NO_DEVICE_FORM", ...), "operation" what was called
#|  * ("linalg.solve", "Ridge", "Ridge.fit"), "argument" the argument it names, "reason" the words without the class
#|  * word, "supported" what is taken instead (the allowed values, the arguments that have a derivative rule, the device
#|  * that runs the operation), "see" the command that says more, "given" the value the caller gave (or its type, where that
#|  * is what is wrong), "nearest" the accepted word nearest to it, "instead" the operation to call instead. Returns 0 with
#|  * *result 0 when the thread holds no refusal; the thread's text is unchanged by the read. Free it with
#|  * mojolearn_result_free. Refusal path only. */
#| int64_t mojolearn_core_last_error_result(int64_t *result);
@export
def mojolearn_core_last_error_result(result: Int) abi("C") -> Int:
    """THE CALLING THREAD'S LAST REFUSAL AS A RESULT (lane behind-c-a for behind-c-b B8; was every adapter's parse of the
    "<Class>: <message>\\n@<name>: <value>" text: Rust `Error::from_text` / `split_fields` / `problems`, Go
    `splitFields` / `kindOf`, C++, Julia `_refusal_fields` / `_error_kind`, R `.ml_condition`, MATLAB
    `ml_refusal_fields` / `ml_error_id`, Python): "kind" TEXT rank 0 (the class word: the text before the first ": "
    when it is a capitalised identifier, else "Error"), "message" TEXT rank 0 (the text before its first field line,
    core/refusal_fields.mojo `refusal_message`), "text" TEXT rank 0 (the whole text), one TEXT rank-0 field per "@<name>"
    line but "problem" (its value), and "problems": a LIST in "@nesting" of TUPLE items (name, op, why) from the
    "@problem: <name>\\t<op>\\t<why>" lines, op None (MOJOLEARN_DTYPE_NONE) for a value. rc 0 with *result 0 when the
    thread holds no refusal. Reading it does not change the thread's text. Refusal path only."""
    if result == 0:
        return CAPI_ARGUMENTS  # (no text stored: the thread's refusal stays the one asked about)
    _put(result, 0)
    var length = last_error_get(0, 0)
    if length <= 0:
        return CAPI_OK
    var buf = List[UInt8](length=length + 1, fill=UInt8(0))
    _ = last_error_get(Int(buf.unsafe_ptr()), length + 1)
    var text = _c_text(Int(buf.unsafe_ptr()))  # (NUL-ended by last_error_get)
    _ = len(buf)  # read through its address above (AGENTS.md part 6)
    try:
        # the fields by the core's one rule (core/refusal_result.mojo, moved there unchanged 2026-12-14: the forms
        # test's stand-in library mints its refusals with the same body)
        var operation = String("")
        var names = List[String]()
        _origin_words(operation, names)
        _put(result, result_mint(-1, refusal_result_fields(text, operation, names)))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* WHAT A WARNING IS, FOR A PROGRAM: `text` a warning's words (mojolearn_estimator_notice, mojolearn_result_notice), as a
#|  * RESULT of the nine TEXT rank-0 fields a refusal has (mojolearn_core_last_error_result): "error" the same identifiers
#|  * ("NOT_CONVERGED" of a fit that stopped before it converged; "" for a warning about none of their conditions),
#|  * "operation", "argument", "reason" the words, "supported", "see", and "given", "nearest", "instead", which are "" of a
#|  * warning: it refuses nothing. `operation` is what the caller called ("Lasso"); NULL
#|  * reads it from the words. Asked only by a caller that wants it: nothing is worked out when the warning is left. Free it
#|  * with mojolearn_result_free. Any thread. */
#| int64_t mojolearn_notice_details(const char *text, const char *operation, int64_t *result);
@export
def mojolearn_notice_details(text: Int, operation: Int, result: Int) abi("C") -> Int:
    """The identity of a warning's words (core/refusal_result.mojo `notice_result_fields`). Once per ask."""
    if result != 0:
        _put(result, 0)
    if text == 0 or result == 0:
        return _arguments("mojolearn_notice_details: text and result must not be NULL")
    try:
        _put(result, result_mint(-1, notice_result_fields(
            _c_text(text), _c_text(operation) if operation != 0 else String(""))))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* This library's column (ABI 7): *device MOJOLEARN_DEVICE_CPU or _GPU, *vendor MOJOLEARN_VENDOR_*, *mode
#|  * MOJOLEARN_MODE_IDENTICAL or _FAST (each pointer may be NULL). An adapter compares it with the library it meant
#|  * to load ("DEVICE AND NUMERIC MODE"). */
#| int64_t mojolearn_core_column(int64_t *device, int64_t *vendor, int64_t *mode);
@export
def mojolearn_core_column(device: Int, vendor: Int, mode: Int) abi("C") -> Int:
    """This library's column (ABI 7): its device, vendor word and numeric mode (each pointer may be NULL)."""
    if device != 0:
        _put(device, MEMBER_ROUTE_DEVICE)
    if vendor != 0:
        _put(vendor, MEMBER_ROUTE_VENDOR)
    if mode != 0:
        _put(mode, MEMBER_ROUTE_MODE)
    return CAPI_OK


#| /* 0 when this library routes `family` on `device` in numeric `mode` (MOJOLEARN_DEVICE_DEFAULT / MOJOLEARN_MODE_DEFAULT:
#|  * the library's own; ABI 7 added `mode`); nonzero with the reason in mojolearn_core_last_error otherwise (the same
#|  * words mojolearn_member_new and a fit refuse with). Makes no state. MOJOLEARN_DEVICE_CPU asked of a GPU library is
#|  * answered by the CPU column's library beside it ("DEVICE AND NUMERIC MODE"); *devices of
#|  * mojolearn_member_capabilities then includes the CPU bit for a family that library serves. */
#| int64_t mojolearn_member_route_check(int64_t family, int64_t device, int64_t mode);
@export
def mojolearn_member_route_check(family: Int, device: Int, mode: Int) abi("C") -> Int:
    # ABI 7: the numeric mode too (-1: the library's own), by the library's rule (core/member_route_rule.mojo); the
    # check names no estimator, so a kind-dependent family's kind rule is skipped (MEMBER_ROUTE_KIND_ANY)
    if not MEMBER_ROUTE_COLUMN_HOST and device == DEVICE_CPU:
        # lane dev-cpu: a GPU library answers device='cpu' by the CPU column's library beside it (served there)
        try:
            return column_call3(_fwd(_FW_ROUTE_CHECK, "mojolearn_member_route_check"), family, device, mode)
        except error:
            return _refused(String(error))
    comptime if not MEMBER_ROUTE_COLUMN_HOST and MEMBER_ROUTE_MODE == 0:
        if mode == 1:
            # lane dev-cpu-audit: numeric_mode='identical' asked of a fast GPU library is answered by this column's
            # identical library beside it (served there; one compare)
            try:
                return column_call3(_fwd(_FW_ROUTE_CHECK, "mojolearn_member_route_check",
                                         COLUMN_FORWARD_IDENTICAL_LIBRARY), family, device, mode)
            except error:
                return _refused(String(error))
    var refusal = member_route_refusal(family, MEMBER_ROUTE_KIND_ANY, device, mode, -1)
    if refusal.byte_length() > 0:
        if _cpu_marked(refusal):
            # (audit w704a) a Metal library that cannot run on this Mac: the CPU library beside it serves the family
            try:
                return column_call3(_fwd(_FW_ROUTE_CHECK, "mojolearn_member_route_check"), family, device, mode)
            except error:
                return _refused(String(error))
        return _refused(refusal^)
    return CAPI_OK


# ---- the member surface


#| /* NEW: an unfitted state of `family` from its hyperparameter words params[0 .. n_params) (borrowed for
#|  * the call; the order is the family's, capi/README.md) on `device` (MOJOLEARN_DEVICE_DEFAULT or the library's own
#|  * device; ABI 7). *state receives the handle (> 0). */
#| int64_t mojolearn_member_new(int64_t family, const double *params, int64_t n_params, int64_t device,
#|                              int64_t *state);
@export
def mojolearn_member_new(family: Int, params: Int, n_params: Int, device: Int, state: Int) abi("C") -> Int:
    if state == 0:
        return _arguments("mojolearn_member_new: state is NULL")
    if n_params < 0 or (n_params > 0 and params == 0):
        return _arguments("mojolearn_member_new: params is NULL with " + String(n_params) + " words")
    try:
        if not MEMBER_ROUTE_COLUMN_HOST and device == DEVICE_CPU:
            # lane dev-cpu: device='cpu' on a GPU library: made by the CPU column's library beside it (its handle is a
            # CPU state, which every later call of this library forwards there); one compare per construction
            return column_call5(_fwd(_FW_NEW, "mojolearn_member_new"), family, params, n_params, device, state)
        # the device the caller names (or MOJOLEARN_DEVICE_DEFAULT, the library's) is admitted against this library's
        # column once, here; every later call of the state runs on that column (ABI 7). Lane thin4-core: the body is
        # core/member_state_ops.mojo `member_state_new` (moved; the Mojo API's Member(family, params) calls it too)
        # the process lock (lane lock-core's rule): a META construction runs its nested kinds' member code; any other
        # construction takes nothing (one compare)
        with ProcessLockScope(process_lock_if(family == MEMBER_FAMILY_ENSEMBLE)):
            host_door_publish()  # before the state: its record keeps the entry (a repeat is one lock and a short scan)
            _put(state, member_state_new(family, params, n_params, device))
        return CAPI_OK
    except error:
        var text = String(error)
        var to = _marked_library(text)
        if to != 0:
            # lane dev-cpu-audit: a kind that runs on the CPU column only (none since 2026-12-17; device='cpu': their
            # route / NEW answer the device='cpu' words) asked of this GPU library with device None: the CPU library
            # makes it, as the old package did on the host images beside a GPU set; numeric_mode='identical' in the
            # params of a fast library: this column's identical library (refusal path only)
            try:
                return column_call5(_fwd(_FW_NEW, "mojolearn_member_new", to), family, params, n_params, device,
                                    state)
            except problem:
                return _refused(String(problem))
        return _refused(text^)


#| /* FREE: release the state. A handle that is 0 is nothing to free (returns 0). */
#| int64_t mojolearn_member_free(int64_t family, int64_t state);
@export
def mojolearn_member_free(family: Int, state: Int) abi("C") -> Int:
    if state == 0:
        return CAPI_OK
    try:
        if not MEMBER_ROUTE_COLUMN_HOST:
            # lane dev-cpu: a CPU state (made with device='cpu') is freed by the library that made it. One lookup per
            # free in a GPU library (`member_state_find`; a stale handle falls through to `_free`'s own refusal)
            var owner = -1
            try:
                owner = member_state_find(state)[].library
            except:
                owner = -1
            if column_forward_owned(owner):
                return column_call2(_fwd(_FW_FREE, "mojolearn_member_free", owner), family, state)
        # lane w605a: a bound optimizer's free releases its block in its models' library through their members: those
        # models are locked as every call reaching them is (`_state_hold`: the process lock, then the states in
        # ascending order, before the device-work lock); a state holding none takes nothing, as before (one family
        # compare)
        var lock = ProcessLockHold(0)
        var named = List[Int]()
        try:
            member_state_held_into(member_state_find(state), named)
        except:
            named.clear()  # (a stale handle: `_free` refuses it in its words)
        if len(named) > 0:
            named.append(state)
            lock = ProcessLockHold(process_lock_at(), 0)
            member_state_locks_add(named^, lock)
        try:
            _free(family, state)
        except error:
            lock.give()
            raise error^
        lock.give()
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* HELD: *held = 1 when `state` is live, or freed by its caller while another state still holds it (its free
#|  * deferred until the last holder goes); 0 once it is released (or it never was a state). Takes no state lock; any
#|  * thread. */
#| int64_t mojolearn_member_held(int64_t state, int64_t *held);
@export
def mojolearn_member_held(state: Int, held: Int) abi("C") -> Int:
    """*held = 1 when `state` is a live table state or one whose free was deferred because another state holds it
    (core/member_state_table.mojo `member_state_find_held`), 0 when its last holder's free has run (or it never was a
    state). No lock beyond the table's own; no forward (the state table is the one process-wide table both libraries
    read). Lane core8 (mojo-audit FOR capi-root2 3: the Mojo API's parked-pin sweep read the table itself). Once per
    question; never in a loop of the product."""
    if held == 0:
        return _arguments("mojolearn_member_held: held must not be NULL")
    var live = 1
    try:
        _ = member_state_find_held(state)
    except:
        live = 0
    _put(held, live)
    return CAPI_OK


def _free(family: Int, state: Int) raises:
    """THE ONE FREE of a live handle (mojolearn_member_free; a refusal part-way through mojolearn_estimator_result).
    Lane CORE-VERIFY: the body moved, unchanged, to core/member_state_ops.mojo `member_state_free` (the core verify
    frees its lanes' states by it)."""
    member_state_free(family, state)


#| /* The capability mask (MOJOLEARN_CAN_* bits) of the state's kind; state 0: the family's union. ABI 7: *devices
#|  * (bits 1 << MOJOLEARN_DEVICE_*) and *modes (bits 1 << MOJOLEARN_MODE_*) this library serves the family on (0 and 0
#|  * for a family it does not route; `modes` holds FAST on an identical library too, where its identical kernels
#|  * answer it). Any pointer may be NULL (not all three). ABI 15 (lane old-python-core r2 F9): for a state (state != 0)
#|  * *mask also carries MOJOLEARN_CALL_NOTICES (bit 61, never a capability) while the state holds warnings to read with
#|  * mojolearn_estimator_notice: a construction's (a CausalLM / the retired layer-placed causal LM class whose numeric profile was measured
#|  * slower than fp32_v1 on this library's vendor: MOJOLEARN_NOTICE_CATEGORY_NUMERIC_SPEED 7, once per profile and vendor
#|  * per process), the construction's MOJOLEARN_NOTICED. An adapter that asks the mask once after a construction reads
#|  * the warnings then, and only then. A fit that was refused: *mask carries it when the fit had warned before the
#|  * refusal (a meta-estimator's members), until the next fit: a caller reads them, warns, then raises the refusal
#|  * (its text read first: mojolearn_core_last_error). */
#| int64_t mojolearn_member_capabilities(int64_t family, int64_t state, int64_t *mask, int64_t *devices,
#|                                       int64_t *modes);
@export
def mojolearn_member_capabilities(family: Int, state: Int, mask: Int, devices: Int, modes: Int) abi("C") -> Int:
    # ABI 7: also the devices (1 << MOJOLEARN_DEVICE_*) and numeric modes (1 << MOJOLEARN_MODE_*) this library serves
    # the family on (each pointer may be NULL); a family it does not route answers 0 for both, then is refused for
    # the mask in words
    if mask == 0 and devices == 0 and modes == 0:
        return _arguments("mojolearn_member_capabilities: mask, devices and modes are all NULL")
    var served = member_route_serves(family)
    if state == 0 and column_metal_cpu_only():
        # (audit w704a) a Metal library that cannot run on this Mac: the CPU library beside it answers for the family
        try:
            return column_call5(_fwd(_FW_CAPABILITIES, "mojolearn_member_capabilities"), family, 0, mask, devices,
                                modes)
        except error:
            return _refused(String(error))
    if devices != 0:
        var devices_mask = member_route_devices_mask() if served else 0
        if not MEMBER_ROUTE_COLUMN_HOST and column_forward_available(CAPI_ABI_VERSION):
            # lane dev-cpu: a GPU library with the CPU column's library beside it serves device='cpu' too (forwarded):
            # the CPU library's own answer for the family. Once per capability question
            var cpu_mask = List[Int](length=1, fill=0)
            try:
                if column_call5(_fwd(_FW_CAPABILITIES, "mojolearn_member_capabilities"), family, 0, 0,
                                Int(cpu_mask.unsafe_ptr()), 0) == CAPI_OK:
                    devices_mask |= cpu_mask[0]
            except:
                pass  # (the open succeeded above; a missing entry leaves the mask this library's)
            _ = len(cpu_mask)
        _put(devices, devices_mask)
    if modes != 0:
        var modes_mask = member_route_modes_mask() if served else 0
        comptime if not MEMBER_ROUTE_COLUMN_HOST and MEMBER_ROUTE_MODE == 0:
            if served and column_forward_identical_available(CAPI_ABI_VERSION):
                # lane dev-cpu-audit: a fast GPU library with this column's identical library beside it serves
                # numeric_mode='identical' too (forwarded there). Once per capability question
                modes_mask |= 1 << 1  # MOJOLEARN_MODE_IDENTICAL
        _put(modes, modes_mask)
    if mask == 0:
        return CAPI_OK
    try:
        if state == 0:
            # the family's union mask (no state: any kind's route; once per such question)
            var plan = member_route(family, MEMBER_ROUTE_KIND_ANY, MEMBER_ROUTE_DEVICE_DEFAULT,
                                    MEMBER_ROUTE_MODE_DEFAULT, -1)
            var whole = MemberCall(plan.route, 0)
            _put(mask, member_call(plan.member, MEMBER_OP_CAPABILITIES, whole)
                 & ~(MEMBER_CHAIN_WORDS | MEMBER_DEVICE_DST_CODES))
            return CAPI_OK
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call5(_fwd(_FW_CAPABILITIES, "mojolearn_member_capabilities", entry[].library), family, state,
                                mask, devices,
                                modes)
        var call = MemberCall(entry[].plan.route, entry[].state)
        # (lane w1131: less the words a chain of steps reads inside the library, whose bits are this interface's own here)
        var answered = (member_call(entry[].plan.member, MEMBER_OP_CAPABILITIES, call)
                        & ~(MEMBER_CHAIN_WORDS | MEMBER_DEVICE_DST_CODES))
        # lane old-python-core r2 F9 (ABI 15): a STATE holding warnings to read (its construction's: a CausalLM's
        # NumericProfileSpeedWarning, core/member_state_ops.mojo `member_state_construction_notices`) answers
        # CAPI_CALL_NOTICES in its mask, the construction's MOJOLEARN_NOTICED: an adapter that asks the mask once
        # after a construction reads them only then. One length test
        if len(entry[].record.call_notice_texts) > 0:
            answered |= CAPI_CALL_NOTICES
        # lane fix-py: a state whose class has no set_params (the one rule, `member_host_set_params_refusal`: one role
        # compare for every class that is not a specification) answers CAPI_STATE_NO_SET_PARAMS, so a language whose
        # objects answer whether the method exists reads it once, with the mask it asks after a construction
        if member_host_set_params_refusal(entry[].record).byte_length() > 0:
            answered |= CAPI_STATE_NO_SET_PARAMS
        _put(mask, answered)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* THE FITTED DIGESTS (ABI 7; one rule in core, lane M-DIGEST 2026-12-06: core/member_digest.mojo). digest: 64
#|  * lowercase hex digits over the schema's served fitted attributes that decide the answers (less the training and run
#|  * records) in name order, then the packed settings, hashed under the class name by core/fitted_digest.mojo
#|  * `fitted_digest_hex`. training_digest (ABI 10): the training records (iteration counts, losses, convergence) under
#|  * "<class>#training". They are the core's: not the existing Python package's digest_ until its Python pass. Nothing
#|  * of the device or vendor is hashed: in `identical` mode the same fit gives the same digests on every column.
#|  * Written into buf with a NUL (cap >= 65); *length 64 (each may be NULL: buf NULL answers the length alone). A buffer
#|  * too short is refused, nothing written. Refused in words: a state of a FAST library (fast promises no identical
#|  * bits); a state made by mojolearn_member_new (no schema estimator: "<Estimator> has no digest_ through the C library
#|  * yet: ..."); an unfitted state, in the member's words; a fitted state whose read fails (a failed factorization). */
#| int64_t mojolearn_member_digest(int64_t family, int64_t state, char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_member_digest(family: Int, state: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock (module imports note): taken in the body, given back here
    var rc = _member_digest_locked(family, state, buf, cap, length, lock)
    lock.give()
    return rc


def _member_digest_locked(family: Int, state: Int, buf: Int, cap: Int, length: Int, mut lock: ProcessLockHold) -> Int:
    """THE FITTED DIGEST (ABI 7; the core's rule, lane M-DIGEST): 64 lowercase hex digits of core/fitted_digest.mojo
    `fitted_digest_hex` over the schema's served fitted attributes that decide the answers and the packed settings
    (core/member_digest.mojo `member_digest_hex`: `digest_`), or refused in words, into buf (NUL-terminated;
    cap >= 65), *length 64. buf NULL: the length alone. A buffer too short is refused, nothing written."""
    if state == 0:
        return _arguments("mojolearn_member_digest: state is 0 (a fitted state)")
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call5(_fwd(_FW_DIGEST, "mojolearn_member_digest", entry[].library), family, state, buf, cap, length)
        _state_hold(entry, state, lock)
        var digest = member_digest_hex(entry[].plan, entry[].record, entry[].state)
        # *length first (the text buffer protocol, as every ABI 9+ text entry: lane AUDIT-W2-CAPI), then the copy (a
        # short buffer: refused, nothing written into it)
        if length != 0:
            _put(length, digest.byte_length())
        _copy_name(digest, buf, cap, "the digest")
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_member_training_digest(int64_t family, int64_t state, char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_member_training_digest(family: Int, state: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_training_digest_locked(family, state, buf, cap, length, lock)
    lock.give()
    return rc


def _member_training_digest_locked(family: Int, state: Int, buf: Int, cap: Int, length: Int,
                                   mut lock: ProcessLockHold) -> Int:
    """THE TRAINING DIGEST (ABI 10, lane M-DIGEST): 64 lowercase hex digits over the fitted state's training records
    under "<class>#training" (core/member_digest.mojo `member_training_digest_hex`: `training_digest_`), into buf
    as mojolearn_member_digest writes its digest; refused in the same words."""
    if state == 0:
        return _arguments("mojolearn_member_training_digest: state is 0 (a fitted state)")
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call5(_fwd(_FW_TRAINING_DIGEST, "mojolearn_member_training_digest", entry[].library), family, state, buf,
                                cap, length)
        _state_hold(entry, state, lock)
        var digest = member_training_digest_hex(entry[].plan, entry[].record, entry[].state)
        if length != 0:
            _put(length, digest.byte_length())  # first: the text buffer protocol (lane AUDIT-W2-CAPI)
        _copy_name(digest, buf, cap, "the training digest")  # a short buffer: refused, nothing written into it
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* WHAT THE STATE RUNS ON (ABI 10, lane P3-F9): the column a state of this library runs on, from its route record
#|  * (core/member_used.mojo): *device MOJOLEARN_DEVICE_CPU / _GPU, *vendor MOJOLEARN_VENDOR_*, *mode MOJOLEARN_MODE_IDENTICAL
#|  * / _FAST (each pointer may be NULL, not all three). Python's numeric_mode_used() is 'identical' / 'fast' of *mode;
#|  * vendor_used() is 'cpu' / 'metal' / 'cuda' / 'hip' of *vendor. Needs no fit. */
#| int64_t mojolearn_member_used(int64_t family, int64_t state, int64_t *device, int64_t *vendor, int64_t *mode);
@export
def mojolearn_member_used(family: Int, state: Int, device: Int, vendor: Int, mode: Int) abi("C") -> Int:
    """What the state runs on (ABI 10, lane F9; core/member_used.mojo): its route record's device, vendor and mode
    words (Python's numeric_mode_used() / vendor_used()). Reads the entry only: no lock, no allocation, no call."""
    if state == 0:
        return _arguments("mojolearn_member_used: state is 0 (a state of this library)")
    if device == 0 and vendor == 0 and mode == 0:
        return _arguments("mojolearn_member_used: device, vendor and mode are all NULL")
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call5(_fwd(_FW_USED, "mojolearn_member_used", entry[].library), family, state, device, vendor, mode)
        var used = member_used(entry[].plan.route)
        if device != 0:
            _put(device, used.device)
        if vendor != 0:
            _put(vendor, used.vendor)
        if mode != 0:
            _put(mode, used.mode)
        return CAPI_OK
    except error:
        return _refused(String(error))


def _sized_as_host(mut one: DLPackOne) -> Bool:
    """Lane w1452: a caller's device tensor in a SIZING ask, presented as the strided descriptor its record's words already are
    (the element type, the rank, the extents and the strides stand at the same places; the three between are the device's and
    are cleared), since a sizing ask reads no element. Whether it was one. Two compares for any other array."""
    if not caller_there(one.data, one.word):
        return False
    for k in range(3, 6):  # small-loop(the record's vendor, ordinal and marks)
        one.words[k] = Int64(0)
    one.word = ADMIT_LAYOUT_STRIDED
    return True


struct _CallArrays(Movable):
    """Lane w687 (ABI 17; core/dlpack_in.mojo "THE DIRECT FORM"): a member call's X, y, sample_weight and array block
    as its readers see them, each DLPack tensor (MOJOLEARN_LAYOUT_DLPACK) lowered ONCE by the entry into a description
    this value owns; the caller's own words for every other argument (nothing copied, nothing allocated: empty lists).
    A refusal of a tensor is kept in `refusal` and answered by the entry before its body. The entry names the value
    again after its body (`kept`), so the descriptions outlive every reader, on every path. CARE: once per call, three
    compares plus one per block array for a call with no DLPack tensor.
    Lane w711a: a TABLE X of numbers (MOJOLEARN_X_TABLE whose every column is NUMBERS: an R data frame) is lowered here
    too, into the matrix its columns spell (core/table_matrix.mojo; `x_cells` the one copy of its columns), so every
    reader takes it as the caller's matrix; `sizing`: a question about the coming call, which reads no element and copies
    none. One bit test for any other X."""
    var x: DLPackOne
    var x_cells: List[UInt64]
    var y: DLPackOne
    var w: DLPackOne
    var block: DLPackLowered
    var refusal: String
    #: lane w1452, of a sizing ask alone: the coming call's X, or its y where it has no X, is a caller's device tensor, so its
    #: answer is asked in a RESULT, whose field stays on the device where the operation leaves it there
    var there: Bool

    def __init__(out self, x: Int, x_dtype: Int, y: Int, y_dtype: Int, weights: Int, weights_dtype: Int, n_arrays: Int,
                 array_keys: Int, arrays: Int, ranks: Int, shapes: Int, array_dtypes: Int, sizing: Bool = False):
        # `sizing` (lane w712): the entry only sizes a coming call, so a described TEXT array's bytes are not read here
        # (the call itself holds them to their count: core/dlpack_in.mojo DESCRIBED TEXTS)
        comptime assert (TABLE_MATRIX_NUMBERS == TABLE_COLUMN_NUMBERS
                         and TABLE_MATRIX_WORDS == TABLE_COLUMN_WORDS), "core/table_matrix.mojo restates the table's words"
        self.x = DLPackOne(x, x_dtype)
        self.x_cells = List[UInt64]()
        self.y = DLPackOne(y, y_dtype)
        self.w = DLPackOne(weights, weights_dtype)
        self.block = DLPackLowered(arrays, ranks, shapes, array_dtypes)
        self.refusal = String()
        self.there = False
        try:
            self.x = dlpack_lower_one(x, x_dtype, "X", not sizing)
            if x_dtype >= 0 and (x_dtype & TABLE_X) != 0 and table_matrix(x, sizing, self.x.words, self.x_cells):
                self.x.data = Int(self.x.words.unsafe_ptr())
                self.x.word = ADMIT_LAYOUT_STRIDED  # (never MOJOLEARN_ARRAY_INOUT: a table's columns are not written)
            self.y = dlpack_lower_one(y, y_dtype, "y", not sizing)
            self.w = dlpack_lower_one(weights, weights_dtype, "sample_weight", not sizing)
            self.block = dlpack_lower_block(n_arrays, array_keys, arrays, ranks, shapes, array_dtypes, not sizing)
            if sizing:
                var x_there = _sized_as_host(self.x)
                var y_there = _sized_as_host(self.y)
                self.there = x_there or (x == 0 and y_there)
        except error:
            self.refusal = String(error)

    def kept(self) -> Int:
        """Names every description after the call that read it (Mojo frees a value at its last use)."""
        return (len(self.x.words) + len(self.x_cells) + len(self.y.words) + len(self.w.words)
                + len(self.block.words))


#| /* FIT: x is rows x cols of x_dtype; y is y_rows x y_cols of y_dtype (NULL / 0 rows: none, for a
#|  * transformer or a clusterer); weights is weights_len sample weights of weights_dtype (MOJOLEARN_DTYPE_F32 or
#|  * _F64, cast once by the core; NULL: none; non-NULL with 0: given empty, refused); classes is a classifier's class count (y holds int32 codes
#|  * 0 .. classes-1), MOJOLEARN_CLASSES_LABELS (y holds the caller's numeric labels: the core encodes them, ABI 6), 0
#|  * otherwise; flags (ABI 8: the caller's fields only; the core sets a fit's own flags; any other bit is refused in
#|  * words): 0 for FIT, or MOJOLEARN_OP_PARTIAL_FIT (partial_fit: one more batch over the state, after the same
#|  * admission and weights; fit_output 0; y a classifier's class codes, numeric labels refused), plus
#|  * MOJOLEARN_X_STEPS(t) when X is rank 3 (n x t x f, cols = t * f). fit_output 0, or the
#|  * operation whose output for the training rows the fit also writes into dst (dst_rows x dst_cols of dst_dtype, in
#|  * that dtype and layout: "DTYPES") in the same call: MOJOLEARN_OP_PREDICT (KMeans labels, LinearRegression / Ridge
#|  * predictions) or MOJOLEARN_OP_TRANSFORM (the scalers); a family without the form refuses it (the forests). The
#|  * fit method's KEYWORDS (ABI 6; a state made by mojolearn_estimator_new_named only, n_keywords 0 otherwise):
#|  * keywords[i] a keyword name with its value (kinds[i], numbers[i], integers[i], texts[i], tuples[i]) as in
#|  * mojolearn_estimator_new_named (each array may be NULL when n_keywords is 0; texts / tuples when no value needs
#|  * them); an unknown keyword is refused with Python's words ("<Name>.fit() got an unexpected keyword argument ..."),
#|  * every value at its stage. Every buffer is borrowed for the call only. A refit replaces the state's fitted words.
#|  * ABI 11 (decision (p)): A REFUSED REFIT (a stage, the admission or the member refusing a fit of a fitted state) leaves
#|  * the state's previous fit as it was, as scikit-learn's fit raising before it sets attributes; only where the existing
#|  * Python package clears the fit on that refusal for that estimator (the core keeps that list, beside its refusal) is
#|  * the state then unfitted. */
#| int64_t mojolearn_member_fit(int64_t family, int64_t state,
#|                              const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
#|                              const void *y, int64_t y_rows, int64_t y_cols, int64_t y_dtype,
#|                              const void *weights, int64_t weights_len, int64_t weights_dtype,
#|                              int64_t classes, int64_t flags,
#|                              int64_t fit_output, void *dst, int64_t dst_rows, int64_t dst_cols, int64_t dst_dtype,
#|                              int64_t n_keywords, const char *const *keywords, const int64_t *kinds,
#|                              const double *numbers, const int64_t *integers, const char *const *texts,
#|                              const double *const *tuples);
@export
def mojolearn_member_fit(family: Int, state: Int, x: Int, rows: Int, cols: Int, x_dtype: Int,
                         y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int,
                         weights_dtype: Int, classes: Int, flags: Int, fit_output: Int, dst: Int, dst_rows: Int,
                         dst_cols: Int, dst_dtype: Int, n_keywords: Int, keywords: Int, kinds: Int, numbers: Int,
                         integers: Int, texts: Int, tuples: Int) abi("C") -> Int:
    var given = _CallArrays(x, x_dtype, y, y_dtype, weights, weights_dtype, 0, 0, 0, 0, 0, 0)  # lane w687: DLPack lowered
    if given.refusal.byte_length() > 0:
        return _refused(given.refusal.copy())
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_fit_locked(family, state, given.x.data, rows, cols, given.x.word, given.y.data, y_rows, y_cols,
                                given.y.word, given.w.data, weights_len, given.w.word, classes, flags, fit_output, dst,
                                dst_rows, dst_cols, dst_dtype, n_keywords, keywords, kinds, numbers, integers, texts,
                                tuples, lock)
    lock.give()
    _ = given.kept()
    return _of_state(rc, state, MEMBER_OP_PARTIAL_FIT if (flags & CAPI_QUERY_MASK) == MEMBER_OP_PARTIAL_FIT
                     else MEMBER_OP_FIT, fit_output)


def _member_fit_locked(family: Int, state: Int, var x: Int, rows: Int, cols: Int, var x_dtype: Int,
                       var y: Int, y_rows: Int, y_cols: Int, var y_dtype: Int, var weights: Int, weights_len: Int,
                       var weights_dtype: Int, classes: Int, flags: Int, fit_output: Int, dst: Int, dst_rows: Int,
                       dst_cols: Int, dst_dtype: Int, n_keywords: Int, keywords: Int, kinds: Int, numbers: Int,
                       integers: Int, texts: Int, tuples: Int, mut lock: ProcessLockHold) -> Int:
    if state == 0:
        return _arguments("mojolearn_member_fit: state is 0 (make one with mojolearn_member_new)")
    # interface version 14 (lane core-labels-out W1, applied by lane wire5-core): MOJOLEARN_CLASSES_GIVEN, y as the
    # caller holds it, routed by the core (core/member_state_ops.mojo `member_state_fit`)
    if classes < 0 and classes != MEMBER_CLASSES_LABELS and classes != MEMBER_CLASSES_GIVEN:
        return _arguments("mojolearn_member_fit: classes is a class count, 0, MOJOLEARN_CLASSES_LABELS or "
            + "MOJOLEARN_CLASSES_GIVEN, got " + String(classes))
    var bad = _bad_matrix("x", x, rows, _x_checked_cols(cols, x_dtype))
    if bad.byte_length() == 0:
        bad = _bad_matrix("y", y, y_rows, y_cols)
    if bad.byte_length() == 0:
        bad = _bad_matrix("weights", weights, weights_len, 1)
    if bad.byte_length() == 0 and _weights_word_bad(weights_len, weights_dtype):
        bad = "weights_dtype is MOJOLEARN_DTYPE_F32 or _F64 (or a strided descriptor's), got " + String(weights_dtype)
    if bad.byte_length() == 0:
        bad = _bad_matrix("dst", dst, dst_rows, dst_cols)
    # (lane AUDIT-W1B: the dtype part of the word, 255, as the core reads it, core/member_labels.mojo _LAYOUT_MASK: a
    # TEXT y with a layout bit took the core's TEXT path past this check)
    if bad.byte_length() == 0 and y_rows > 0 and (y_dtype & 255) == SCHEMA_DTYPE_TEXT and (
            (classes != MEMBER_CLASSES_LABELS and classes != MEMBER_CLASSES_GIVEN) or y_cols < 1):
        # TEXT labels (lane P3-W1B): y_rows NUL-ended UTF-8 values packed in one buffer, encoded by the core
        bad = ("a TEXT y (MOJOLEARN_DTYPE_TEXT) is y_rows x y_cols labels with classes = MOJOLEARN_CLASSES_LABELS "
            + "(the core encodes them), got classes " + String(classes) + " and y_cols " + String(y_cols))
    if bad.byte_length() > 0:
        return _arguments("mojolearn_member_fit: " + bad)
    if fit_output != 0 and dst == 0:
        return _arguments("mojolearn_member_fit: fit_output " + String(fit_output) + " needs dst")
    # ABI 8 (lane PASS2-WIRE): the caller's fields of `flags` and nothing else: bits 0-15 the operation (0 FIT,
    # MOJOLEARN_OP_PARTIAL_FIT: one more batch over the fitted state), bits 16-47 X's step count (0: a matrix; t: X
    # of rank 3 as n rows of t * f columns). The core sets MEMBER_X_TESTED, MEMBER_W_TESTED, the fit options and every
    # family-local bit itself; any other caller bit is refused in words, never silently cleared (spec Q18)
    # lane wire6 (the per-call notice channel): CAPI_CALL_NOTICES asks for CAPI_NOTICED when a partial step raised a
    # warning; taken out before the fields are read (one bit test)
    var asks_notices = flags >= 0 and (flags & CAPI_CALL_NOTICES) != 0
    var operation = (flags & ~CAPI_CALL_NOTICES) & CAPI_QUERY_MASK
    var steps = (flags & ~CAPI_CALL_NOTICES) >> CAPI_X_STEPS_SHIFT
    if flags < 0 or steps > CAPI_X_STEPS_MAX or (operation != 0 and operation != MEMBER_OP_PARTIAL_FIT):
        return _arguments("mojolearn_member_fit: flags is 0 or MOJOLEARN_OP_PARTIAL_FIT, plus MOJOLEARN_X_STEPS(t) "
            + "for X of rank 3 (the core sets a fit's own flags), got " + String(flags))
    if operation == MEMBER_OP_PARTIAL_FIT and fit_output != 0:
        return _arguments("mojolearn_member_fit: a partial fit (MOJOLEARN_OP_PARTIAL_FIT) writes no fit_output, got "
            + String(fit_output))
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's fit (one compare)
            var homes = CallerHomes()
            _callers_forwarded(entry[].library, x, x_dtype, y, y_dtype, weights, weights_dtype, 0, 0, 0, 0, 0, homes)
            var forwarded = column_call27(_fwd(_FW_FIT, "mojolearn_member_fit", entry[].library), family, state, x, rows,
                                          cols, x_dtype, y, y_rows, y_cols, y_dtype, weights, weights_len, weights_dtype,
                                          classes, flags, fit_output, dst, dst_rows, dst_cols, dst_dtype, n_keywords,
                                          keywords, kinds, numbers, integers, texts, tuples)
            _ = homes.kept()  # read through their addresses by the call above
            return forwarded
    except error:
        return _refused(String(error))
    # THE ONE BODY (audit of lane behind-c-a: this entry was a SECOND COPY of the fit beside `_call_named_body`'s
    # plain-fit, partial-step and fit-output branches: its own view admission, keywords, feature names, warning order and
    # `member_state_fit` call; every adapter now fits through the named call, so this entry forwards to the same body:
    # one implementation). Its argument checks above stand in its words; `classes` is the fit's y role word (a count, 0,
    # MOJOLEARN_CLASSES_LABELS or _GIVEN, "__classes__" among the keywords still overriding it); a CPU state was forwarded
    # whole above (its `classes` with it). The fit output's dst is ONE output of rank 2 described on the stack (no
    # allocation); no array block, no handles, no RESULT.
    var op = MEMBER_OP_PARTIAL_FIT if operation == MEMBER_OP_PARTIAL_FIT else MEMBER_OP_FIT
    var named_flags = fit_output + (steps << CAPI_X_STEPS_SHIFT)
    if asks_notices:
        named_flags |= CAPI_CALL_NOTICES
    return _call_named_one_dst(family, state, op,
                               x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype, weights, weights_len, weights_dtype,
                               n_keywords, keywords, kinds, numbers, integers, texts, tuples,
                               dst if fit_output != 0 else 0, dst_rows, dst_cols, dst_dtype, named_flags, 0, classes,
                               lock)


def _call_named_one_dst(family: Int, state: Int, op: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, y: Int,
                        y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int, weights_dtype: Int,
                        n_keywords: Int, keywords: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                        tuples: Int, dst: Int, dst_rows: Int, dst_cols: Int, dst_dtype: Int, flags: Int, value: Int,
                        classes_word: Int, mut lock: ProcessLockHold) -> Int:
    """The forward of mojolearn_member_fit and mojolearn_member_call to THE ONE BODY, `_call_named_body` (audit of lane
    behind-c-a): their one dst (NULL: none) as a dst block of one rank-2 output whose four words live on this frame
    (no allocation per call), the keywords as given (no handles, no array block, no RESULT), and what the named call's
    own entry does after the body (the lifted groups and the folds a value made, freed). Once per call."""
    var dst_word = dst
    var dst_rank = Int64(2)
    var dst_shape = SIMD[DType.int64, 2](Int64(dst_rows), Int64(dst_cols))
    var dst_shape_at = Int(MutPointer(to=dst_shape))
    var dst_type = Int64(dst_dtype)
    var minted = List[Int]()  # (none: no heap)
    var folds_made = List[Int]()
    var rc = _call_named_body(family, state, op, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype, weights,
                              weights_len, weights_dtype, n_keywords, keywords, kinds, numbers, integers, texts, tuples,
                              0, 0, 0, 0, 0, 0, 0, 1 if dst != 0 else 0, Int(MutPointer(to=dst_word)),
                              Int(MutPointer(to=dst_rank)), Int(MutPointer(to=dst_shape_at)),
                              Int(MutPointer(to=dst_type)), flags, value, 0, minted, folds_made, lock, classes_word)
    _ = dst_word  # the dst block's words, read through their addresses during the body (AGENTS.md part 6)
    _ = dst_rank
    _ = dst_shape
    _ = dst_shape_at
    _ = dst_type
    if len(minted) > 0:
        member_host_free_minted(minted)
    _made_after_call(folds_made, rc, 0)
    return rc


#| /* One operation over a fitted state: op is MOJOLEARN_OP_PREDICT, _PREDICT_PROBA, _DECISION, _SCORE,
#|  * _TRANSFORM, _INVERSE_TRANSFORM, _PREDICT_STD or _SCORE_SAMPLES (NEW, FREE, FIT, OUTPUTS, EXPORT and
#|  * IMPORT have their own functions and are refused here; PARTIAL_FIT is mojolearn_member_fit's flags
#|  * MOJOLEARN_OP_PARTIAL_FIT). x as for fit; y only for SCORE (else NULL /
#|  * 0; the labels themselves for a classifier fitted on numeric labels: a label the fit did not see is a miss);
#|  * weights (ABI 8) SCORE's sample_weight, weights_len of weights_dtype (MOJOLEARN_DTYPE_F32 or _F64, cast once; NULL:
#|  * none; non-NULL with 0: given empty, refused; refused for every other op);
#|  * dst is dst_rows x dst_cols of dst_dtype (its dtype and layout as the caller wants them: "DTYPES"; a classifier
#|  * fitted on numeric labels predicts the labels), written by the call (NULL / 0 for SCORE); *value receives SCORE's
#|  * value (value may be NULL for every other op). flags (ABI 8): bits 0-15 the method's QUERY field: its *query from
#|  * mojolearn_estimator_method plus 1 (predict_log_proba, kneighbors, sample, ...: the base op with a query word), 0 for
#|  * a method without one; plus MOJOLEARN_X_STEPS(t) when X is rank 3; any other bit is refused in words. A state whose call-stage parameters were refused after
#|  * its fit (the CALL stage) is refused here with that text, as Python's first predict / transform refuses it; a method
#|  * the C path does not serve yet (its manifest "c_pending" words) is refused here in those words. x is never written
#|  * (const): an in-place transform (StandardScaler(copy=False)) is the caller passing its own X buffer as dst, of the
#|  * same dtype, layout and shape (ABI 8). THE ONE EXCEPTION, which the caller asks for (lane doors-data P9): x_dtype
#|  * or-ed with MOJOLEARN_ARRAY_INOUT says X is WRITABLE (here and in mojolearn_member_call_named); a StandardScaler or
#|  * MinMaxScaler transform / inverse_transform whose copy is False (the call's keyword, else the constructor's) then
#|  * also writes its result into X when X is a dense row-major float32 host matrix of the output's shape that the core
#|  * read in place (any other X: a copy, as numpy's copy=False; not written). The bit is taken out of x_dtype before X
#|  * is read; without it X is never written by any operation. */
#| int64_t mojolearn_member_call(int64_t family, int64_t state, int64_t op,
#|                               const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
#|                               const void *y, int64_t y_rows, int64_t y_cols, int64_t y_dtype,
#|                               const void *weights, int64_t weights_len, int64_t weights_dtype,
#|                               void *dst, int64_t dst_rows, int64_t dst_cols, int64_t dst_dtype,
#|                               int64_t flags, double *value);
@export
def mojolearn_member_call(family: Int, state: Int, op: Int, x: Int, rows: Int, cols: Int, x_dtype: Int,
                          y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int,
                          weights_dtype: Int, dst: Int, dst_rows: Int, dst_cols: Int, dst_dtype: Int, flags: Int,
                          value: Int) abi("C") -> Int:
    var given = _CallArrays(x, x_dtype, y, y_dtype, weights, weights_dtype, 0, 0, 0, 0, 0, 0)  # lane w687: DLPack lowered
    if given.refusal.byte_length() > 0:
        return _refused(given.refusal.copy())
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_call_locked(family, state, op, given.x.data, rows, cols, given.x.word, given.y.data, y_rows,
                                 y_cols, given.y.word, given.w.data, weights_len, given.w.word, dst, dst_rows,
                                 dst_cols, dst_dtype, flags, value, lock)
    lock.give()
    _ = given.kept()
    return _of_state(rc, state, op, flags & CAPI_QUERY_MASK)


def _member_call_locked(family: Int, state: Int, op: Int, x: Int, rows: Int, cols: Int, x_dtype: Int,
                        y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int,
                        weights_dtype: Int, dst: Int, dst_rows: Int, dst_cols: Int, dst_dtype: Int, flags: Int,
                        value: Int, mut lock: ProcessLockHold) -> Int:
    if (op != MEMBER_OP_PREDICT and op != MEMBER_OP_PREDICT_PROBA and op != MEMBER_OP_DECISION
            and op != MEMBER_OP_SCORE and op != MEMBER_OP_TRANSFORM and op != MEMBER_OP_INVERSE_TRANSFORM
            and op != MEMBER_OP_PREDICT_STD and op != MEMBER_OP_SCORE_SAMPLES):
        return _arguments("mojolearn_member_call: operation " + String(op)
            + " is not PREDICT, PREDICT_PROBA, DECISION, SCORE, TRANSFORM, INVERSE_TRANSFORM, PREDICT_STD"
            + " or SCORE_SAMPLES (NEW, FREE, FIT, PARTIAL_FIT, OUTPUTS and EXPORT have their own functions:"
            + " PARTIAL_FIT is mojolearn_member_fit's flags MOJOLEARN_OP_PARTIAL_FIT)")
    # THE ONE BODY (audit of lane behind-c-a: this entry was a SECOND COPY of the call beside `_call_named_body`'s, which
    # serves every call of Rust, Go and C++ since lane behind-c-a; it forwards there now: one implementation, every
    # argument check made once, by the body). Its operation set above stands in its words (the body takes more:
    # FIT, PARTIAL_FIT, NAMES); the one check the body has not, a NULL dst given rows, stays here. The dst is ONE output
    # of rank 2 described on the stack (no allocation per call); a CPU state is forwarded by the body (no `classes`).
    if dst == 0 and dst_rows != 0:
        return _arguments("mojolearn_member_call: " + _bad_matrix("dst", dst, dst_rows, dst_cols))
    return _call_named_one_dst(family, state, op, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype, weights,
                               weights_len, weights_dtype, 0, 0, 0, 0, 0, 0, 0, dst, dst_rows, dst_cols, dst_dtype,
                               flags, value, MEMBER_CLASSES_GIVEN, lock)


# The exported flag word reserves bits 49..56 for the presented dtype and 57..58
# for its rank. Destination storage may use a wider type in languages such as R.
comptime _KEPT_DTYPE_SHIFT = 49
comptime _KEPT_RANK_SHIFT = 57
comptime _KEPT_FIELDS = (1023 << _KEPT_DTYPE_SHIFT) | CAPI_CALL_KEEP_FORM


def _plain_kept_op(op: Int) -> Bool:
    return (op == MEMBER_OP_PREDICT or op == MEMBER_OP_PREDICT_PROBA or op == MEMBER_OP_DECISION
            or op == MEMBER_OP_TRANSFORM or op == MEMBER_OP_INVERSE_TRANSFORM or op == MEMBER_OP_PREDICT_STD
            or op == MEMBER_OP_SCORE_SAMPLES)


def _kept_form_word(form: MutPointer[Int64, MutUntrackedOrigin]) -> Int:
    var rank = Int(form[unsafe_offset=3])
    if (form[unsafe_offset=7] != Int64(PRESENT_CALL_DST) or form[unsafe_offset=0] <= 0 or form[unsafe_offset=1] <= 0
            or form[unsafe_offset=2] < 0 or form[unsafe_offset=2] > 255 or (rank != 1 and rank != 2)
            or form[unsafe_offset=4] != form[unsafe_offset=0] or (rank == 1 and form[unsafe_offset=1] != 1)
            or (rank == 2 and form[unsafe_offset=5] != form[unsafe_offset=1])):
        return 0
    return CAPI_CALL_CHECK_DST | CAPI_CALL_KEEP_FORM | (Int(form[unsafe_offset=2]) << _KEPT_DTYPE_SHIFT) | (rank << _KEPT_RANK_SHIFT)


def _dst_extents_refuse(entry: MemberStatePtr, op: Int, query: Int, steps: Int, call: MemberCall,
                        keyworded: Bool = False, kept_word: Int = 0) raises -> Bool:
    """Lane core12 (last-g1 (c); was C++ `call_into`'s mojolearn_member_output_form ask + extent check and Go's out=
    count check): under MOJOLEARN_CALL_CHECK_DST, the answer's extents sized by the core (`member_present_output_into`,
    the form entry's own body: the member's OUTPUTS of this X) and a dst of other rows x cols refused before anything
    is written. Rows are compared only when X is given (a forecast without X writes the dst's rows); a vector and an
    n x 1 matrix are the same extents. A SCORE (a value, no dst) and an answer the core keeps only in a RESULT are not
    sized here (their own refusals stand). Once per call that sets the bit; nothing for any other call."""
    if call.dst.data == 0 or op == MEMBER_OP_SCORE:
        return True
    if kept_word != 0 and ((kept_word >> _KEPT_RANK_SHIFT) & 3) == 0:
        # The raw sizing entry is used by Mojo's typed, flat-buffer helpers. Their
        # physical rank and dtype are fixed by the caller; compare the exact raw
        # sizing answer that supplied the allocation, including its source dtype.
        if member_host_list_attribute(entry[].record, op, -1) >= 0:
            raise Error("ValueError: a list output requires a fresh raw size")
        var sized = member_host_outputs_sized(entry[].plan, entry[].record, entry[].state, op, -1,
                                              call.x.rows, call.x.cols, 1)
        if (sized[0] != call.dst.rows or sized[1] != call.dst.cols
                or sized[2] != ((kept_word >> _KEPT_DTYPE_SHIFT) & 255)):
            return False
        return True
    # audit predict-cache: the eight words on the stack (was a List: one heap allocation per checked call, the hot path
    # of every adapter's kept-form predict). The check still sizes the answer (`member_present_output_into`, the
    # member's OUTPUTS): a kept form saves the adapter's C crossing and its ask, not this sizing
    var form = Array[Int64, 8](fill=Int64(0))
    member_present_output_into(entry[].plan, entry[].record, entry[].state, op, query, False, steps,
                               call.x.rows if call.x.given() else 0, call.x.cols if call.x.given() else 0,
                               call.y.cols if call.y.given() else 0, -1, Int(form.unsafe_ptr()))
    if kept_word != 0 and _kept_form_word(MutPointer[Int64, MutUntrackedOrigin](
            unsafe_from_address=Int(form.unsafe_ptr()))) != kept_word:
        return False
    if form[7] == Int64(PRESENT_CALL_RESULT) and form[1] <= 0:
        # an answer of a width only the call knows (rank 0, cols 0) or a zero-width one: its own refusals stand.
        # (audit predict-cache: a RESULT answer of KNOWN extents, TEXT labels, now falls through to the extent
        # compare: a dst sized from a stale numeric form is written as many rows as the call answers, so its extents
        # are checked like a dst form's; was returned unchecked)
        return True
    if keyworded and form[7] == Int64(PRESENT_CALL_KEYWORDS):
        # lane behind-c-a (E1): a keyword-sized answer (pairs=True) asked WITH keywords is not the keyword-free form's
        # extents: the call's own refusal of a dst its keywords do not fit stands (header MOJOLEARN_CALL_FORM_KEYWORDS)
        return True
    var rows = Int(form[0])
    var cols = max(Int(form[1]), 1)
    var have_cols = max(call.dst.cols, 1)
    if have_cols != cols or (call.x.given() and call.dst.rows != rows):
        if kept_word != 0:
            return False
        raise Error("ValueError: the output buffer has shape (" + String(call.dst.rows) + ", " + String(call.dst.cols)
            + "), the answer has shape (" + String(rows) + ", " + String(Int(form[1])) + ")")
    return True


def _text_y_refusal(family: Int, op: Int, y_rows: Int, y_cols: Int, y_dtype: Int) -> String:
    """The argument refusal of a TEXT y of a call, "" when it is well formed: y_rows labels x 1 column, given to SCORE
    (the y of a fit on TEXT labels) or TRANSFORM (a label transformer's labels, audit-p3-m-prep SHARED NEED 5; a
    splitter's labels, audit-p3-n-split W1-1: one text, both lanes' cases). The dtype part of the word only (255), as
    the core reads it. One compare for a y that is not TEXT."""
    if y_rows <= 0 or (y_dtype & 255) != SCHEMA_DTYPE_TEXT:
        return String("")
    # SCORE's y may be rows x cols TEXT labels (a recurrent classifier's one label a step, row- or column-major: the
    # core reads it by its layout and refuses any other shape in its words, core/member_sequence_steps.mojo), and so
    # may a splitter's (lane w754): StratifiedShuffleSplit makes one class of each distinct row, and the splitters that
    # take one column refuse several in scikit-learn's words (model_selection/split_member.mojo `_split`)
    var matrix = op == MEMBER_OP_SCORE or (op == MEMBER_OP_TRANSFORM and family == MEMBER_FAMILY_SPLIT)
    if y_cols < 1 or (y_cols != 1 and not matrix) or (op != MEMBER_OP_SCORE and op != MEMBER_OP_TRANSFORM):
        return ("a TEXT y (MOJOLEARN_DTYPE_TEXT, y_rows labels x 1 column) is SCORE's y of a fit on TEXT labels, or "
            + "the labels of a TRANSFORM (a label transformer, or a splitter's split, which reads several columns too)")
    return String("")


def _member_dst(k: Int, dsts: Int, dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int) raises -> MemberMatrix:
    """Output k of a member call's dst block (ABI 9): rank 0 (one element), 1 (a vector of shape[0], written as
    shape[0] x 1) or 2 (shape[0] x shape[1]); a NULL dst is "not given". A member method writes at most a matrix: a
    higher rank is the neural surface's (wave 2) and refused in words. Read once per call (at most two outputs)."""
    var data = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dsts)[unsafe_offset=k]
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_ranks)[unsafe_offset=k])
    var dtype = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_dtypes)[unsafe_offset=k])
    if data != 0 and (dtype & ADMIT_LAYOUT_STRIDED) != 0:
        # lane core12 (last-g2 FOR core 5): output k given as a writable strided descriptor (its rank / shape words
        # unread): rank 0 .. 2, C- or F-dense, its dtype the descriptor's (`_dst_described`). One bit test otherwise
        if dtype < 0:
            raise Error("ValueError: mojolearn core C API: output " + String(k) + " requires a concrete dtype")
        return _dst_described(data, "mojolearn_member_call_named: output " + String(k))
    # interface version 13 (lane wire-core; contract A3.2): output 0 may be rank 3 ([n, t, f], written as n rows of t * f:
    # a conformal predict_interval, an explainer's shap_values, a neural block's forward); an admit method's outputs
    # (any rank to 8) never come here
    if rank < 0 or rank > (CAPI_MEMBER_RANK_OUT0 if k == 0 else CAPI_MEMBER_RANK_MAX):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_call_named: output " + String(k) + " has rank "
            + String(rank) + "; a member method writes rank 0, 1 or 2 (output 0 also rank 3; a higher rank is read by "
            + "the neural surface's admit methods only)")
    if data == 0:
        return MemberMatrix()
    var rows = 1
    var cols = 1
    if rank > 0:
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dst_shapes)[unsafe_offset=k] if dst_shapes != 0 else 0
        if at == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_call_named: output " + String(k)
                + " of rank " + String(rank) + " has no shape")
        var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)
        rows = Int(shape[unsafe_offset=0])
        cols = Int(shape[unsafe_offset=1]) if rank >= 2 else 1
        if rank == 3:
            if Int(shape[unsafe_offset=1]) < 0 or Int(shape[unsafe_offset=2]) < 0 or (Int(shape[unsafe_offset=2]) > 0 and Int(shape[unsafe_offset=1]) > _ELEMENTS_MAX // Int(
                    shape[unsafe_offset=2])):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_call_named: output 0's shape is not a "
                    + "buffer's")
            cols = Int(shape[unsafe_offset=1]) * Int(shape[unsafe_offset=2])  # n x t x f: n rows of t * f, row-major
    # (audit of lane behind-c-a: every predict / transform of Rust, Go and C++ now reaches this per call; the name
    # "output <k>" is built only for a refusal, never on the served path: three compares, as `_bad_matrix`'s own)
    if rows < 0 or cols < 0 or (cols > 0 and rows > _ELEMENTS_MAX // cols):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_call_named: "
            + _bad_matrix("output " + String(k), data, rows, cols))
    return _view(data, rows, cols, dtype)


def _method_order(record: MemberSchemaRecord, operation: Int, query: Int) raises -> List[String]:
    """The parameter names of the state's method of (`operation`, `query`) in the schema's order: what POSITIONAL
    values name (docs/plans/C_LIBRARY_NN_SURFACE.md 6.2 D1). Read only by a call given positional values."""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: a method's values are read by the schema: make the state by name")
    ref e = schema_estimator_ref(record.index)[]
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per positional call)
        if e.methods[i].op == operation and e.methods[i].query == query and operation != MEMBER_OP_FIT:
            var names = List[String](capacity=len(e.methods[i].params))
            for j in range(len(e.methods[i].params)):  # small-loop(the method's parameters)
                names.append(e.methods[i].params[j].name.copy())
            return names^
    raise Error(member_host_no_method(record, operation, query))  # the one refusal of a method the class lacks


# ---- interface version 13 (lane wire-core; docs/plans/WIRE_WAVE1_CONTRACT.md A3): the array block of a method, the
# fit's keyword arrays, state outputs. Read only by a call that gives an array block or calls a method that makes a
# state; every other call pays the tests in `mojolearn_member_call_named` (one compare of n_arrays, one length test
# of the record's state methods).


# lane capi-root2 (item 6): the method's ARRAY BLOCK (its struct, `_array_block`, `_block_into`, `_array_check`,
# `_block_through`, `_device_method`, `_what`, `_DTYPE_BOOL`, `_DEVICE_RUN_QUERY`) moved, statement for statement, to
# core/member_array_block.mojo (`MemberArrayBlock`, `member_array_block`, `member_array_block_into`,
# `member_array_device_method`): building the block is a decision, so a native check calls the same body.


#: every SCHEMA_INPUT_* bit that says a method reads y (Y, Y_CODES, Y_LABELS, Y_OPTIONAL, Y_RAW, Y_VECTOR)
comptime _Y_READ_BITS = 2 | 4 | 16 | 2048 | 8192 | 32768


def _result_in_output_order(entry: MemberStatePtr, op: Int, method_query: Int, mut kept: List[ResultArray]) raises:
    """THE RESULT IN THE MANIFEST'S OUTPUT ORDER (lane core8; thin6-g2b J6: Julia `_shape_result`'s sort, MATLAB
    result_value's reorder): a method call's RESULT fields are moved, stably, so each output the schema lists comes in
    the method's outputs order (an output's own field, then its split / dotted fields "<name>.<...>" in their order);
    every other field (form fields, notices, a member's extra field) follows in the order it was kept. Moves only, no
    copy of a field's bytes. A state not made by name or a method not found keeps the order as kept. Once per call that
    keeps a RESULT of two or more fields; a few names over a few fields."""
    if not entry[].record.named():
        return
    var m = -1
    try:
        m = _method_index(entry[].record, op, method_query)
    except:
        return
    if m < 0:
        return
    ref names = schema_estimator_ref(entry[].record.index)[].methods[m].out_names
    var placed = 0
    for i in range(len(names)):  # small-loop(the method's outputs)
        var dotted = names[i] + "."
        for j in range(placed, len(kept)):  # small-loop(the RESULT's fields)
            if kept[j].name == names[i] or kept[j].name.startswith(dotted):
                var k = j
                while k > placed:  # small-loop(one field moved forward past the unplaced ones, their order kept)
                    kept.swap_elements(k - 1, k)
                    k -= 1
                placed += 1


def _y_unread(record: MemberSchemaRecord, operation: Int, query: Int) -> Bool:
    """Lane capi-root2 (thin6-g2b J1): whether the state's method of `operation` / `query` reads NO y (scikit-learn's
    `fit(X, y=None)` of an unsupervised estimator, `transform(X)`): a y given to it is ignored, as Python ignores it, so
    no adapter decides whether to send y. False for a state not made by name or a method not found (the call's own
    refusal stands). One method scan, only for a call given y."""
    if not record.named():
        return False
    try:
        var m = _method_index(record, operation, query)
        return (schema_estimator_ref(record.index)[].methods[m].inputs & _Y_READ_BITS) == 0
    except:
        return False


def _member_writes_sparse(record: MemberSchemaRecord, query: Int) raises -> Bool:
    """The fit output `query` of a sparse X is a sparse matrix its member writes (the schema's "output" same / csr);
    every other one is sized and kept by the core (`_fit_output_result`). Once per such fit."""
    ref e = schema_estimator_ref(record.index)[]
    return e.methods[_method_index(record, MEMBER_OP_FIT, query)].sparse_output != SCHEMA_SPARSE_OUTPUT_DENSE


def _method_index(record: MemberSchemaRecord, operation: Int, query: Int) raises -> Int:
    """The index of the state's schema method of `operation` and `query` (a FIT method by its fit_output); refused in
    words when it has none. One scan of the estimator's methods, once per call that needs it."""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: a method's array block and state outputs are read by the schema: "
            + "make the state by name")
    ref e = schema_estimator_ref(record.index)[]
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per such call)
        ref m = e.methods[i]
        if m.op == operation and (m.fit_output if operation == MEMBER_OP_FIT else m.query) == query:
            return i
    # rt-cnn: another class's method of the family in Python's AttributeError words (core/member_host_door.mojo)
    raise Error(member_host_no_method(record, operation, query))


def _array_word(at: Int, i: Int) -> Int64:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=i] if at != 0 else Int64(0)


def _fit_arrays_views(n: Int, keys: Int, arrays: Int, ranks: Int, shapes: Int, dtypes: Int, steps_take: Bool,
                      mut names: List[String], mut admitted: List[List[UInt64]]) raises -> List[MemberMatrix]:
    """A FIT's keyword arrays by name (contract A3.1 (b); GradientBoosting's eval_set, group_id, pairs, pairs_weight):
    each as a host view (rank 1: n x 1; rank 2: rows x cols; a TEXT vector: n values), in the caller's order. Lane
    core11 (py-thin R3): a DESCRIBED entry (MOJOLEARN_LAYOUT_STRIDED) is admitted first by the one admission (rank 1 or
    2 in its words, the core's reals by pointer, anything else converted once into `admitted`, which the caller keeps
    alive past the fit). A key that takes one number (core/member_fit_arrays.mojo `fit_array_takes_number`) takes rank 0
    too, dense or described: its view's cols FIT_ARRAY_NUMBER. `steps_take` (lane w1087): the state is a Pipeline or a
    search, whose steps' fits take arrays of rank 3 (a recurrent network's h_0, validation_data) and sparse matrices
    (UMAP's graph): rank 3 is rows x (steps * features) with the view's `steps`, and a step that does not take it
    refuses it (core/member_fit_keyword.mojo `_array_given`). Once per fit given arrays."""
    if keys == 0:
        raise Error("TypeError: mojolearn_member_call_named: a fit's keyword arrays are named: array_keys must not be "
            + "NULL")
    var views = List[MemberMatrix](capacity=n)
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    var data_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)
    var shape_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=shapes)
    for i in range(n):  # small-loop(the keyword arrays of one fit)
        names.append(_c_text(key_words[unsafe_offset=i]))
        var rank = Int(_array_word(ranks, i))
        var word = Int(_array_word(dtypes, i))
        var given = data_words[unsafe_offset=i]
        if given != 0 and (word & ADMIT_LAYOUT_STRIDED) != 0:
            var held = List[UInt64]()
            var number = fit_array_takes_number(names[i])
            var a = admission_array(given, ADMIT_ACCEPT_CORE_REALS,
                                    ADMIT_RANK_1_OR_2 | (1 if number else 0) | ((1 << 3) if steps_take else 0), names[i],
                                    True, False, held)
            admitted.append(held^)
            # a vector rows x 1, as below
            views.append(_view(a.address, a.rows, FIT_ARRAY_NUMBER if a.rank == 0 else a.cols, a.dtype))
            if a.rank == 3:
                views[i].steps = Int(_array_word(given, 7))  # extents[1], as X's (`_strided_in`)
            continue
        if steps_take and given != 0 and (word & MEMBER_LAYOUT_SPARSE) != 0 and sparse_parts_described(given):
            # its parts are strided descriptors: admitted once into the plain descriptor, as a sparse X's are
            var plain = sparse_strided_parts(given, names[i], admitted)
            views.append(_view(plain, Int(_array_word(plain, 1)), Int(_array_word(plain, 2)), word))
            continue
        if rank == 0 and given != 0 and fit_array_takes_number(names[i]):
            views.append(_view(given, 1, FIT_ARRAY_NUMBER, word))
            continue
        if rank < 1 or rank > (3 if steps_take else 2):
            raise Error("ValueError: mojolearn_member_call_named: the fit's keyword array '" + names[i] + "' has rank "
                + String(rank) + "; a fit's keyword arrays are vectors or matrices"
                + (String(", or of rank 3 where a step's fit takes one") if steps_take else String("")))
        if rank == 3 and (word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0:
            raise Error("TypeError: mojolearn_member_call_named: the fit's keyword array '" + names[i] + "' of rank 3 is "
                + "row-major, or a mojolearn_strided descriptor of any layout")
        var shape = shape_words[unsafe_offset=i] if shapes != 0 else 0
        var r = Int(_array_word(shape, 0))
        var c = Int(_array_word(shape, 1)) if rank >= 2 else 1
        views.append(_view(given, r, c * Int(_array_word(shape, 2)) if rank == 3 else c, word))
        if rank == 3:
            views[i].steps = c
    return views^


def _call_locks(entry: MemberStatePtr, handle: Int, n: Int, kinds: Int, integers: Int, handles: Int,
                mut lock: ProcessLockHold):
    """THE LOCKS OF A CALL THAT MAY NAME OTHER STATES (lane core10, wave 6 item 5; core/process_lock.mojo "TWO-STATE
    CALLS"). A kind without MEMBER_STATE_LOCKED: the one-state rule (`ProcessLockHold(at, mask, state_lock)`: the
    process lock, or nothing for a GIL_FREE kind), as before. A MEMBER_STATE_LOCKED kind: given no ESTIMATOR /
    ESTIMATOR_LIST / TENSORS / TREE value, its own state lock only; given one, the PROCESS lock first, then the own
    locks of the receiver `handle` and of every named state of a STATE_LOCKED kind, in ascending handle order (a state
    of another kind is guarded by the process lock its own calls take). Once per such call, before any value is
    decoded: one bit test for every other kind; a scan of the few values for a STATE_LOCKED kind."""
    var mask = entry[].record.mask
    var named = List[Int]()
    var cross = _named_states(n, kinds, integers, handles, named)
    # lane w600a: an optimizer's held model (its `module`) is locked as a named state would be (core/member_state_table
    # .mojo `member_state_held_into`), before the member call takes the device-work lock; one family compare per
    # state for every other call
    member_state_held_into(entry, named)
    if (mask & MEMBER_STATE_LOCKED) != 0 and cross:
        named.append(handle)  # the receiver among the named states: one ascending order
    elif not _names_state_locked(named):
        # no state of a STATE_LOCKED kind named (one length test when the call names none): the one-state rule
        lock = ProcessLockHold(entry[].process_lock, mask, entry[].state_lock)
        return
    if (mask & MEMBER_STATE_LOCKED) != 0 and not cross:
        lock = ProcessLockHold(entry[].process_lock, mask, entry[].state_lock)
        return
    if (mask & MEMBER_STATE_LOCKED) == 0:
        named.append(handle)  # (a process-lock receiver naming a STATE_LOCKED state: its own word is 0 below)
    lock = ProcessLockHold(entry[].process_lock, 0)  # the process lock first (mask 0: taken)
    member_state_locks_add(named^, lock)


def _state_hold(entry: MemberStatePtr, state: Int, mut lock: ProcessLockHold):
    """THE ONE-STATE RULE OF EVERY OTHER ENTRY, WITH AN OPTIMIZER'S HELD MODELS (lane w605a, 2026-12-22). The entries
    that take one state's lock (digest, outputs, export, import, save, attributes, get_params, the result and others)
    reach a bound optimizer's member, which since lane w605 calls its models' members (a state_dict's or an export's
    state read from the block in the model's library, the block's release): those models are locked here as
    `_call_locks` locks them, the process lock first, then the receiver and its held models in ascending handle order
    (core/member_state_table.mojo `member_state_held_into`), before the member call takes the device-work lock. One
    family compare for every other state (it holds none): the one-state rule as before."""
    var named = List[Int]()
    member_state_held_into(entry, named)
    if len(named) == 0:
        lock = ProcessLockHold(entry[].process_lock, entry[].record.mask, entry[].state_lock)
        return
    named.append(state)
    lock = ProcessLockHold(entry[].process_lock, 0)  # the process lock first (mask 0: taken)
    member_state_locks_add(named^, lock)


def _named_states(n: Int, kinds: Int, integers: Int, handles: Int, mut named: List[Int]) -> Bool:
    """Lane core10 (item 5): the state handles a call's values name (ESTIMATOR: integers[i]; ESTIMATOR_LIST: the
    handles[i] list of integers[i]) appended to `named`; True when a value names or may hold another state (those, a
    TENSORS value, a TREE). Read from the caller's words before any value is decoded. One kind compare per value."""
    if n <= 0 or kinds == 0:
        return False
    var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
    var integer_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=integers)
    var cross = False
    for i in range(n):  # small-loop(the call's values)
        var kind = Int(kind_words[unsafe_offset=i]) & 63  # the base kind (the LENT / STRIDED / BOOLS / BASE1 / UNTYPED bits off)
        if kind == SCHEMA_VALUE_ESTIMATOR:
            cross = True
            if integers != 0:
                named.append(Int(integer_words[unsafe_offset=i]))
        elif kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            cross = True
            if handles != 0 and integers != 0:
                var count = Int(integer_words[unsafe_offset=i])
                var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=handles)[unsafe_offset=i]
                if at != 0 and count > 0 and count <= 4096:
                    var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)
                    for k in range(count):  # small-loop(the handles of one list value)
                        named.append(Int(src[unsafe_offset=k]))
        elif kind == CAPI_VALUE_TREE:
            cross = True  # (a nested value that may carry handles: the process lock)
            # lane core-audit2: a TREE's ESTIMATOR nodes name states too (a grid of Sequentials, a dict holding a
            # Generator): their handles join `named`, so a STATE_LOCKED state reached through a TREE is locked as one
            # given as an ESTIMATOR value (before, only the process lock was taken and that state's own one-state calls,
            # which take only its own lock, ran beside the reader). One scan of the node words, only for a TREE value
            if handles != 0 and integers != 0:
                var t_n = Int(integer_words[unsafe_offset=i])
                var t_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=handles)[unsafe_offset=i]
                if t_at != 0 and t_n > 0 and t_n <= 16777216:  # (the decode's bound; it refuses the rest in words)
                    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=t_at)
                    for k in range(t_n):  # small-loop(the nodes of one caller's nested value, once per call)
                        if (Int(w[unsafe_offset=2 * k]) & 255) == SCHEMA_VALUE_ESTIMATOR:
                            named.append(Int(w[unsafe_offset=2 * k + 1]))
        elif kind == CAPI_VALUE_TENSORS:
            cross = True  # (a session's tensors: the process lock)
    return cross


def _names_state_locked(named: List[Int]) -> Bool:
    """Lane core10 (item 5): some handle of `named` is a live state of a MEMBER_STATE_LOCKED kind. A lookup per named
    handle (a few), only for a call that names states."""
    for i in range(len(named)):  # small-loop(the named handles)
        if named[i] <= 0:
            continue
        try:
            if (member_state_find(named[i])[].record.mask & MEMBER_STATE_LOCKED) != 0:
                return True
        except:
            pass  # (a stale or made-up handle: the values' decode refuses it in its words)
    return False


# (lane core-audit2: `_add_state_locks` moved unchanged to core/member_state_table.mojo `member_state_locks_add`, so the
# native check core10_lock_check runs the one body; its callers here call that)


def _named_state_locks(n: Int, kinds: Int, integers: Int, handles: Int, mut lock: ProcessLockHold) raises:
    """Lane core10 (item 5): a FUNCTION call or a CONSTRUCTION whose values name a state of a MEMBER_STATE_LOCKED kind
    (cross_val_score(Sequential), a Pipeline given a Generator) holds the process lock (re-entrant: the call's own
    take below is one more level) and those states' own locks, before their records are read; nothing for every other
    call (one kind compare per value)."""
    var named = List[Int]()
    if not _named_states(n, kinds, integers, handles, named) or not _names_state_locked(named):
        return
    lock = ProcessLockHold(process_lock_at())
    member_state_locks_add(named^, lock)


def _array_one_refusal(entry: MemberStatePtr, keys: List[String]) raises:
    """Lane core10 (core-audit mechanism 6; was python_capi `_fit_keyword_arrays`' `array_one` refusal): a plain fit's
    keyword arrays hold ONE tuple under a keyword whose fit param says so (SchemaParam.list_one_text, its tuple of
    `tuple_items` arrays: GradientBoosting's eval_set=[(X, y)] or (X, y)); a list of more than one tuple puts more than
    `tuple_items` entries under the key, refused in the param's words. Once per fit given keyword arrays: a scan of the
    fit method's params, and the keys only for a param that has the words."""
    if not entry[].record.named():
        return
    var m = -1
    try:
        # lane fix-csmoke (round 1: core10.eval_set_two_pairs answered the member's "eval_set must be (X_eval, y_eval) or
        # a one-pair list"): the plain fit is the FIT method of fit_output 0 (`_method_index` matches a FIT by its
        # fit_output); asked with -1 it found none and this refusal never ran
        m = _method_index(entry[].record, MEMBER_OP_FIT, 0)
    except:
        return  # (no fit method in the schema: the block's own refusal stands)
    if m < 0:
        return
    ref params = schema_estimator_ref(entry[].record.index)[].methods[m].params
    for j in range(len(params)):  # small-loop(the fit method's params)
        if params[j].list_one_text.byte_length() == 0 or params[j].tuple_items <= 0:
            continue
        var count = 0
        for k in range(len(keys)):  # small-loop(the fit's keyword arrays)
            if keys[k] == params[j].name:
                count += 1
        if count > params[j].tuple_items:
            raise Error(params[j].list_one_text)


def _state_outputs(entry: MemberStatePtr, handle: Int, operation: Int, query: Int, mut call: MemberCall,
                   keys: List[String], values: List[SchemaValue], n_dst: Int, dsts: Int,
                   mut kept: List[ResultArray]) raises:
    """THE STATE OUTPUTS of a method (C55 kind "state"; contract A3.5): the core's one body
    (core/member_state_ops.mojo `member_state_outputs`, which the core verify runs too). Once per call of a method that
    makes a state."""
    ref e = schema_estimator_ref(entry[].record.index)[]
    ref method = e.methods[_method_index(entry[].record, operation, query)]
    _ = member_state_outputs(entry, handle, method, call, keys, values, n_dst, dsts, kept)


#| /* One operation over a fitted state with the method's KEYWORDS and SEVERAL OUTPUTS (the form of kneighbors,
#|  * predict(return_std=True), sample, a forecaster's predict(h)). op, x, y, weights, flags and value as
#|  * mojolearn_member_call (NEW, FREE, OUTPUTS, EXPORT and IMPORT are refused here; PARTIAL_FIT is one step with its
#|  * keywords, ESTIMATOR / TREE / BYTES values through handles, and its declared arrays; no query, no dst). ABI 10: op
#|  * MOJOLEARN_OP_FIT runs a FIT METHOD WHOSE OUTPUTS ARE A RESULT (RandomTreesEmbedding's fit_transform: its width is
#|  * known only after the fit): the flags' query field is the method's *fit_output (mojolearn_estimator_method), no dst,
#|  * result may NOT be NULL; a plain fit (query 0), with or without KEYWORDS (ESTIMATOR values through handles) or its
#|  * keyword arrays (n_arrays > 0), is taken here with result NULL (lane behind-c-a, E1: ONE CALL ENTRY: every fit, partial
#|  * step and call an adapter makes is this call; mojolearn_member_fit and mojolearn_member_call stay for C callers). A
#|  * fit's TEXT y is its labels (y_rows x 1, or y_rows x k outputs: "THE LABELS RULE"), a whole fit and a fit output
#|  * written into its dsts answer MOJOLEARN_NOTICED as mojolearn_member_fit does, and MOJOLEARN_CALL_CHECK_DST is taken as
#|  * mojolearn_member_call takes it. ANY fit_output (fit_transform, fit_predict) asked here with n_dst 0
#|  * and result not NULL is sized, allocated and kept by the core as the RESULT field named as the method's output (ABI
#|  * 11's rule for a fit); mojolearn_member_output_form answers a fit output whose width only its fit decides
#|  * (OneHotEncoder's categories, a binarizer's classes; a forecaster's forecast(y, h), sized by h and the fitted series)
#|  * as MOJOLEARN_CALL_FORM_RESULT, rank 0, cols 0, dtype -1; the core fits ONCE (the fit holds its own output, or its
#|  * operation runs on the fitted state): ask it
#|  * this way. A TEXT y (MOJOLEARN_DTYPE_TEXT, y_rows x 1; SCORE's y_rows x k for a fit on k outputs) is
#|  * SCORE's or TRANSFORM's (a label transformer, a splitter; StratifiedShuffleSplit's y_rows x k). The keywords:
#|  * n_keywords values (kinds, numbers, integers, texts, tuples, handles as mojolearn_estimator_new_with_handles) named by
#|  * keywords[i], or, with keywords NULL, the method's parameters in their documented order (the first n_keywords of
#|  * them, the rest at their defaults). A method without X (sample, log_marginal_likelihood) takes x NULL. The array
#|  * block (n_arrays, array_keys, arrays, ranks, shapes, array_dtypes) is read by the neural surface's methods: n_arrays
#|  * must be 0 for every other method. The outputs: n_dst 0, 1 or 2 buffers (dsts[0] the method's first output,
#|  * dsts[1] its second, as mojolearn_estimator_method_output describes them), each of dst_ranks[k] 0, 1 or 2 with
#|  * dst_shapes[k] its extents and dst_dtypes[k] its dtype and layout ("DTYPES"). A method whose outputs are known only
#|  * after the call (radius_neighbors) keeps them in a RESULT: *result receives its handle (0 when the method keeps
#|  * none; read it with mojolearn_result_get, free it with mojolearn_result_free).
#|  * ABI 11 (decision (m); audit-a3-rust SHARED NEED 4): with n_dst 0 and result NOT NULL, a method of ROWS outputs (one
#|  * or several, sized by a keyword such as kneighbors' n_neighbors or sample's n_samples, or without X such as a
#|  * forecaster's predict(h), PLS transform with y, get_covariance) keeps EVERY output in the RESULT under its
#|  * mojolearn_estimator_method_output name, sized and allocated by the core during the call (as mojolearn_function_call
#|  * keeps an output whose dst is NULL): no adapter sizes them. A SCORE whose method answers in a RESULT (a splitter's
#|  * get_n_splits) may pass value NULL. get_feature_names_out is op MOJOLEARN_OP_NAMES, n_dst 0, result NOT NULL.
#|  * AN OUTPUT THAT EXISTS FOR SOME CALLS ONLY (the manifest's "when" on a method output: kneighbors' and
#|  * radius_neighbors' distances under return_distance=False; an empty "absent_when_empty" output) is not in the
#|  * RESULT, and the RESULT's uint8 form field "@present" (one byte per output in mojolearn_estimator_method_output's
#|  * order, 1 exists / 0 absent; present only when one is absent) says so, as a function's RESULT says it
#|  * (mojolearn_function_call): every adapter reads the output as absent there. A dst given for such an output
#|  * (mojolearn_member_call's dst, or second) is left UNTOUCHED, not written, as mojolearn_function_call leaves a dst
#|  * for an output absent for its values; a result asked then holds only "@present" with that output's byte 0.
#|  * ABI 14 (the move lanes): the core shapes the call first, so no adapter does: a method's "settings" param (SCVI
#|  * .set_state's init_params) is set on the state before the call; a block keyword's flag / count params are derived from
#|  * the NAMED array block; a TREE of torch's param groups becomes ParamGroup states (freed after the call); keyword "Y"
#|  * (an input alias) is y when y is not given; a call of a method with a `<name>_tensor` sibling, given no X and a
#|  * keyword only the sibling takes, runs the sibling; the reserved TEXTS keyword "feature_names_in" (the caller's column
#|  * names, the old Python package's convention: kept whole, a later call's names must equal them in order, else
#|  * Python's ValueError; the two UserWarnings through MOJOLEARN_CALL_NOTICES) or "feature_names_by_name" (R's: kept when
#|  * distinct, a later call's X matched BY NAME and reordered, R's words; lane wire6) is kept by a fit with its
#|  * convention, saved in the state blob; a FIT's given y is routed as
#|  * MOJOLEARN_CLASSES_GIVEN; a fit output of class codes on TEXT labels (fit_predict) with n_dst 0 and result answers the
#|  * labels themselves; x / y / weights may be strided descriptors (MOJOLEARN_LAYOUT_STRIDED).
#|  * A RAGGED method (its X a list of items: texts / byte strings, id sequences) takes its items as the array block, one
#|  * entry named "X" per item (the core joins them; y their lengths is the core's). An EMPTY item list is sent as no X
#|  * and n_arrays 0: the core takes it as the X of zero items (lane thin5-core) and the method answers or refuses zero
#|  * items in its own words. */
#| int64_t mojolearn_member_call_named(int64_t family, int64_t state, int64_t op,
#|                                     const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
#|                                     const void *y, int64_t y_rows, int64_t y_cols, int64_t y_dtype,
#|                                     const void *weights, int64_t weights_len, int64_t weights_dtype,
#|                                     int64_t n_keywords, const char *const *keywords, const int64_t *kinds,
#|                                     const double *numbers, const int64_t *integers, const char *const *texts,
#|                                     const double *const *tuples, const int64_t *const *handles,
#|                                     int64_t n_arrays, const char *const *array_keys, const void *const *arrays,
#|                                     const int64_t *ranks, const int64_t *const *shapes, const int64_t *array_dtypes,
#|                                     int64_t n_dst, void *const *dsts, const int64_t *dst_ranks,
#|                                     const int64_t *const *dst_shapes, const int64_t *dst_dtypes,
#|                                     int64_t flags, double *value, int64_t *result);
@export
def mojolearn_member_call_named(family: Int, state: Int, op: Int, x: Int, rows: Int, cols: Int, x_dtype: Int,
                                y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int,
                                weights_dtype: Int, n_keywords: Int, keywords: Int, kinds: Int, numbers: Int,
                                integers: Int, texts: Int, tuples: Int, handles: Int, n_arrays: Int, array_keys: Int,
                                arrays: Int, ranks: Int, shapes: Int, array_dtypes: Int, n_dst: Int, dsts: Int,
                                dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int, flags: Int, value: Int,
                                result: Int) abi("C") -> Int:
    """The call of a method by its keywords (body: `_call_named_body`, shared with mojolearn_estimator_new_with_block's
    delivering calls; interface version 14, lane core-state W-CS1)."""
    # lane w687 (ABI 17): every DLPack tensor of the call (X, y, sample_weight, the array block: a Program's run on device
    # tensors) lowered once into descriptions this call owns, before any reader (core/dlpack_in.mojo "THE DIRECT FORM")
    var given = _CallArrays(x, x_dtype, y, y_dtype, weights, weights_dtype, n_arrays, array_keys, arrays, ranks, shapes,
                            array_dtypes)
    if given.refusal.byte_length() > 0:
        if result != 0:
            _put(result, 0)
        return _refused(given.refusal.copy())
    var minted = List[Int]()  # interface version 14: param groups the core lifted for this call (none: no heap)
    var folds_made = List[Int]()  # lane wiring-core: the folds splitters a FOLD_PAIRS keyword made (none: no heap)
    var lock = ProcessLockHold(0)  # the process lock: taken in `_call_named_body`, given back here
    var rc = _call_named_body(family, state, op, given.x.data, rows, cols, given.x.word, given.y.data, y_rows, y_cols,
                              given.y.word, given.w.data, weights_len, given.w.word, n_keywords, keywords, kinds,
                              numbers, integers, texts, tuples, handles, n_arrays, array_keys, given.block.arrays,
                              given.block.ranks, given.block.shapes, given.block.dtypes, n_dst, dsts, dst_ranks,
                              dst_shapes, dst_dtypes, flags, value, result, minted, folds_made, lock)
    _ = given.kept()
    if len(minted) > 0:
        member_host_free_minted(minted)  # after the call that read them, on every path
    # lane wiring-core (parity-wiring's W6 defect: they were never freed on this path): owned by the kept RESULT, or
    # freed now; one length test for a call given no folds
    _made_after_call(folds_made, rc, result)
    lock.give()
    return _of_state(rc, state, op, flags & CAPI_QUERY_MASK)


def _key_names(n: Int, keys: Int) -> List[String]:
    """The caller's keyword names (NULL keys: none). Read only for a method with a session-tensor sibling."""
    var names = List[String]()
    if keys == 0:
        return names^
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    for i in range(n):  # small-loop(the call's keywords)
        names.append(_c_text(key_words[unsafe_offset=i]))
    return names^


def _take_feature_names(mut named: _Named, mut mode: Int) -> List[String]:
    """The reserved keyword "feature_names_in" (interface version 14, lane core-admission W-ADM8: the caller's column
    names, a TEXTS value; `mode` FEATURE_NAMES_EXACT, the old Python package's convention) or "feature_names_by_name"
    (lane wire6, audit-move-a W1: R's, `mode` FEATURE_NAMES_BY_NAME) taken out of the named values (no schema
    parameter); empty when not given (an empty list given: one empty name). One compare or two per keyword."""
    for k in range(len(named.keys)):  # small-loop(the call's keywords)
        var exact = named.keys[k] == _FEATURE_NAMES_KEYWORD
        if exact or named.keys[k] == _FEATURE_NAMES_BY_NAME_KEYWORD:
            mode = FEATURE_NAMES_EXACT if exact else FEATURE_NAMES_BY_NAME
            var v = named.values.pop(k)
            _ = named.keys.pop(k)
            if len(v.texts) == 0 and v.text.byte_length() > 0:
                var one: List[String] = [v.text.copy()]  # a one-name TEXT value
                return one^
            # lane care-spine: the popped value's names taken by swap (AGENTS.md part 6: never `field^`), not copied
            # (every named call of an R / Python caller with column names copied every name)
            var names = List[String]()
            swap(names, v.texts)
            return names^
    return List[String]()


def _feature_names_before_fit(entry: MemberStatePtr, names: List[String], mode: Int):
    """Lane w28-compose: a ColumnTransformer whose columns are given by name (core/meta_words.mojo `meta_columns_renews`)
    reads THIS fit's feature names in its fit-time admission (ensemble/meta_admit_union.mojo `meta_columns_renew`), so
    they are kept before its fit, as after it. One family compare for every other fit. (Lane w1056) A Gbdt state too:
    a monotone constraint given by column name is resolved from THIS fit's names (core/member_host_door.mojo
    `_fit_steps`, core/member_fit_names.mojo), and a last fit's names are forgotten before a fit without any, so a name
    is never read against another table's columns (scikit-learn's `_check_feature_names(reset=True)` sets or deletes
    feature_names_in_ at the start of a fit). Two compares for every other fit."""
    if len(names) > 0 and meta_names_at_fit(entry[].plan):  # (or a composition holding one on its own X)
        entry[].record.feature_names = feature_names_kept(names, mode)
        entry[].record.feature_names_mode = mode
    elif entry[].plan.family == MEMBER_FAMILY_GBDT and (len(names) > 0 or len(entry[].record.feature_names) > 0):
        entry[].record.feature_names = feature_names_kept(names, mode)
        entry[].record.feature_names_mode = mode


def _feature_names_after_fit(entry: MemberStatePtr, names: List[String], mode: Int):
    """A successful fit keeps the names it was given (`feature_names_kept` under the caller's convention `mode`) and
    the convention, or forgets the last fit's (a fit without them). One length test for a state that never had any."""
    if len(names) > 0 or len(entry[].record.feature_names) > 0:
        entry[].record.feature_names = feature_names_kept(names, mode)
        entry[].record.feature_names_mode = mode


def _method_name_of(entry: MemberStatePtr, op: Int, method_query: Int) -> String:
    """The public name of the state's method of `op` / `method_query` ("" unknown). Read only by a call with names."""
    try:
        ref e = schema_estimator_ref(entry[].record.index)[]
        return e.methods[_method_index(entry[].record, op, method_query)].name.copy()
    except:
        return String("")


def _call_notices(entry: MemberStatePtr, x_given: Bool, names: List[String], mode: Int, op: Int, method_query: Int,
                  flags: Int) -> Bool:
    """THE PER-CALL NOTICE CHANNEL (lane wire6): the last call's warnings on the record (cleared first, one length
    test), then the old Python package's two feature-name warnings of this call (core/admission_feature_names.mojo
    `feature_names_call_notice`); True when the call raised one AND the caller asked for the word (CAPI_CALL_NOTICES
    in its flags: the call then answers CAPI_NOTICED, and mojolearn_estimator_notice reads them). A call with no names
    on a state with none pays two length tests; nothing is built."""
    if len(entry[].record.call_notice_texts) > 0:
        entry[].record.clear_call_notices()
    if not x_given or (len(names) == 0 and len(entry[].record.feature_names) == 0):
        return False
    # lane audit-late-a: a call that names its columns on a state that kept names (every named predict), an unfitted
    # state, or a side under R's convention raises none: decided here from words already on the record, so the method
    # name (a schema lookup and a String copy, `_feature_names_x` reads it again) is built only for a real warning
    if len(names) > 0 and len(entry[].record.feature_names) > 0:
        return False
    if not entry[].record.fitted:
        return False
    if len(names) > 0 and mode != FEATURE_NAMES_EXACT:
        return False
    if len(names) == 0 and entry[].record.feature_names_mode != FEATURE_NAMES_EXACT:
        return False
    var text = feature_names_call_notice(entry[].record.feature_names, entry[].record.feature_names_mode, len(names),
                                         mode, entry[].record.fitted, entry[].record.name,
                                         _method_name_of(entry, op, method_query))
    if text.byte_length() == 0:
        return False
    entry[].record.add_call_notice(MEMBER_NOTICE_CATEGORY_USER, text^)
    return (flags & CAPI_CALL_NOTICES) != 0


def _feature_names_x(entry: MemberStatePtr, mut call: MemberCall, names: List[String], op: Int, method_query: Int,
                     mut held: List[UInt64]) raises:
    """A later call's names matched to the fit's (`feature_names_order`, under the convention the fit kept) and, under
    R's, X's columns gathered into the fitted order once (`feature_names_reorder`, X's own dtype and layout) before
    the core's cast. Nothing for a call or a state without names."""
    if (len(names) == 0 or len(entry[].record.feature_names) == 0 or not call.x.given()
            or (call.x.dtype & MEMBER_LAYOUT_SPARSE) != 0):
        return  # (a sparse X is matched by position: R densifies before naming columns)
    if op == MEMBER_OP_INVERSE_TRANSFORM:
        # lane capi-root2 (thin7-core FOR 6, g2 #2): inverse_transform's X is in the OUTPUT space, not the fitted
        # features (scikit-learn validates no feature names there): its names are not matched. One compare
        return
    if op == MEMBER_OP_PARTIAL_FIT:
        # A PARTIAL STEP (called in the caller's loop over batches): its X is always in the fitted feature space and
        # partial_fit is never a positional method, so no method scan and no method name is built per step (the name
        # is read only by `feature_names_positional`); one compare per column, no allocation when the names are in
        # the fitted order (the step's names were taken out of its keywords by swap, `_take_feature_names`)
        var order_p = feature_names_order(entry[].record.feature_names, names, entry[].record.name, String(""),
                                          entry[].record.feature_names_mode)
        if len(order_p) > 0:
            _names_gather(call, order_p, held)  # R's convention only: the step's X gathered into the fitted order
        return
    if entry[].record.named():
        # lane core8 (capi-root2 NOT DONE): a method whose X is not in the fitted feature space (Cholesky's solve: its
        # right-hand sides B; schema "x_not_features") matches no names. One method scan, only for a call given names
        var xm = -1
        try:
            xm = _method_index(entry[].record, op, method_query)
        except:
            xm = -1  # (no such method: the names are matched as before; the call's own refusal stands)
        if xm >= 0 and schema_estimator_ref(entry[].record.index)[].methods[xm].x_not_features:
            return
    var method = _method_name_of(entry, op, method_query)
    var order = feature_names_order(entry[].record.feature_names, names, entry[].record.name, method,
                                    entry[].record.feature_names_mode)
    if len(order) == 0:
        return
    _names_gather(call, order, held)


def _names_gather(mut call: MemberCall, order: List[Int], mut held: List[UInt64]) raises:
    """`_feature_names_x`'s gather: X's columns into the fitted `order` (R's convention), once into `held` (X's own
    dtype and layout), and a table X's keyed columns with them. Once per call whose names are in another order."""
    var dtype = call.x.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var item = 8 if (dtype == MEMBER_F64 or dtype == MEMBER_I64) else (1 if dtype == MEMBER_U8 else 4)
    var column_major = (call.x.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0
    call.x.data = feature_names_reorder(call.x.data, call.x.rows, call.x.cols, item, column_major, order, held)
    if call.x_text.rows > 0:
        # lane old-python-core r2 F8: a table X's keyed columns follow their columns (in place in the boundary's block)
        table_reorder(call.x_text.data, call.x_text_info.data, call.x_text.rows, call.x_text.cols, order)


def _apply_settings(entry: MemberStatePtr, m: SchemaMethod, named: _Named) raises:
    """THE SETTINGS A RESTORE CARRIES (lane core-state W-CS2, row 31: SCVI.set_state's init_params): the method's
    "settings" param's value (a DICT, or None) set on the state by set_params BEFORE the call, as the old set_state
    merged them (core/member_construct_steps.mojo). Once per call of such a method."""
    var sp = m.settings_param
    if sp < 0 or sp >= len(m.params):
        return
    for k in range(len(named.keys)):  # small-loop(the call's keywords)
        if named.keys[k] == m.params[sp].name:
            var ks = member_construct_settings_keys(named.values[k])
            if len(ks) > 0:
                member_host_set_params(entry[].plan, entry[].state, entry[].record, ks,
                                       member_construct_settings_values(named.values[k]))
            return


def _lifts_groups(m: SchemaMethod) -> Bool:
    """A param of the method lifts torch's param groups (SchemaParam.dict_lift). Read only for a method with a call
    form."""
    for j in range(len(m.params)):  # small-loop(the method's parameters)
        if m.params[j].dict_lift.byte_length() > 0:
            return True
    return False


def _fit_makes_slot(entry: MemberStatePtr, dtype: Int = -1) raises -> Bool:
    """Whether the fit of a HELD kind makes a slot of its own output (core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT) that is
    the answer its fit_transform gives: float32 rows by the schema (an NMF or a MiniBatchNMF whose fit decides its width,
    an IterativeImputer, a TargetEncoder), or (lane w1196) by a composition's own sizing before the fit (`dtype`), or, where
    only its fit knows its width, by the schema of every estimator it was made of: a slot holds float32 rows, and one that
    answers float64 numbers is answered by its host result. One capability question and a few compares, once per such fit
    of a session (audit w1151a)."""
    if len(entry[].record.devices) > 0 or not member_handoff_route(entry[].plan.route) or (
            member_host_mask(entry[].plan, entry[].state) & MEMBER_FIT_OUTPUT_SLOT) == 0:
        return False
    if dtype >= 0:
        return dtype == MEMBER_F32
    var at = _method_index(entry[].record, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM)
    if schema_estimator_ref(entry[].record.index)[].methods[at].output_dtype == MEMBER_F32:
        return True
    if entry[].plan.family != MEMBER_FAMILY_ENSEMBLE or entry[].plan.answers_sparse:  # (a sparse answer is its fit's to say)
        return False
    for u in range(len(entry[].record.nested_index)):  # small-loop(the steps or entries it was made of)
        if not _transforms_f32(schema_estimator_ref(entry[].record.nested_index[u])[]):
            return False
    return len(entry[].record.nested_index) > 0


def _transforms_f32(e: SchemaEstimator) -> Bool:
    """Whether the schema says that the estimator's transform (or, of one without, its fit_transform) answers float32 rows."""
    for i in range(len(e.methods)):  # small-loop(the estimator's methods)
        if e.methods[i].op == MEMBER_OP_TRANSFORM and e.methods[i].query < 0:
            return e.methods[i].output_dtype == MEMBER_F32
    for i in range(len(e.methods)):  # small-loop(as above)
        if e.methods[i].op == MEMBER_OP_FIT and e.methods[i].fit_output == MEMBER_OP_TRANSFORM:
            return e.methods[i].output_dtype == MEMBER_F32
    return False


def _fit_output_made(entry: MemberStatePtr, mut call: MemberCall, rows: Int, cols: Int, named: _Named, var name: String,
                     mut kept: List[ResultArray]) raises:
    """`_fit_output_after_fit` of such a fit for a session, whose X lies on the device: the fit makes the slot once it knows
    the width, and its words are copied there into the RESULT's own. Before, the output came to a host result and went up
    again at the next operation that read it. One fit, one copy, one wait."""
    call.fit_output = MEMBER_OP_TRANSFORM
    call.dst = member_slot_unmade(rows)
    member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, named.keys, named.values)
    var made = call.dst
    call.dst = MemberMatrix()
    if made.home != MEMBER_HOME_HANDOFF:
        raise Error("RuntimeError: mojolearn core: " + entry[].record.name + "'s fit left no output on the device")
    if made.data == MEMBER_SLOT_UNMADE:
        kept.append(result_zero_width(name^, MEMBER_F32, rows))
        return
    var left = MemberLeft(member_handoff_adopt(entry[].plan.route, made))  # (this call's from here: freed at its end)
    var answer = MemberAnswer(entry[].plan.route, made.rows, made.cols, MEMBER_F32)
    answer.copied_of(left.slot.view())
    _ = left.slot.given()  # read by the copy above
    var shape: List[Int] = [made.rows, made.cols]
    kept.append(answer.field(name^, shape))


def _fit_output_after_fit(entry: MemberStatePtr, mut call: MemberCall, query: Int, rows: Int, cols: Int,
                          named: _Named, var name: String, mut kept: List[ResultArray], keeps: Bool) raises:
    """A FIT OUTPUT WHOSE WIDTH ONLY THE FIT DECIDES, asked with no dst (`_fit_output_result`), in ONE fit (fix-csmoke
    audit: the lane fitted twice). A kind with MEMBER_FIT_OUTPUT_HELD (its fit output is not its operation over the
    training rows: TargetEncoder's cross-fitted encoding, IterativeImputer's last imputation round, a composition that
    holds such an estimator; or is computed by
    the fit itself: PCA with n_components None / a fraction / 'mle', whose fit projects the rows it factors, lane
    fix-round2b) is fitted once with `query`, no dst and `call.result_sink`, and appends its output as one field, kept
    under `name`. Any other kind (its member's fit_output body is its operation run after its fit: OneHotEncoder,
    SimpleImputer, a one-hot KBinsDiscretizer, VarianceThreshold, HighlyVariableGenes, LabelBinarizer,
    MultiLabelBinarizer, TruncatedSVD, a random projection's 'auto') is fitted once with no output,
    then its operation runs on the fitted state over the views the C root admitted, sized and allocated from that state
    (`member_host_call_result`, the ABI 11 body), its field kept under `name`. Once per such fit."""
    # (lane w1150) forecast(y, h) of a series that lies on the device is its fit, then predict(h) of the fitted state, whose
    # answer the second half of this body leaves there. A few compares for a fit whose output its member holds
    # (lane w1180: a Croston model's too; and with level= and fitted= written out as their defaults, which the fit checks: a
    # level or fitted=True is forecast_interval's, refused there in words)
    var forecast_keys = List[String]()
    var forecast_values = List[SchemaValue]()
    if (keeps and query == MEMBER_OP_PREDICT and call.y.home == MEMBER_HOME_HANDOFF
            and (entry[].plan.family == MEMBER_FAMILY_FORECAST_SEQ or entry[].plan.family == MEMBER_FAMILY_FORECAST_X)):
        for k in range(len(named.keys)):  # small-loop(the call's keywords: at most three)
            if named.keys[k] == "h":
                forecast_keys.append(named.keys[k].copy())
                forecast_values.append(named.values[k].copy())
    var forecast_there = len(forecast_keys) == 1
    # (audit w1151a) and a PCA's fit_transform of rows that lie there, whose fit alone decides how many components it keeps:
    # its fit, then its transform of those rows, the projection its fit makes by the same kernels on the same words
    var projects_there = (keeps and entry[].plan.family == MEMBER_FAMILY_DECOMPOSITION and query == MEMBER_OP_TRANSFORM
                          and call.x.home == MEMBER_HOME_HANDOFF)
    if (entry[].record.mask & MEMBER_FIT_OUTPUT_HELD) != 0 and not forecast_there and not projects_there:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if keeps and query == MEMBER_OP_TRANSFORM and call.x.home == MEMBER_HOME_HANDOFF and _fit_makes_slot(entry):
                _fit_output_made(entry, call, rows, cols, named, name^, kept)
                return
        var held = List[ResultArray]()
        call.fit_output = query
        call.dst = member_host_held_dst(entry[].plan, query)
        call.result_sink = Int(MutPointer(to=held))
        try:
            member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, named.keys, named.values)
        finally:
            call.result_sink = 0  # the list is this frame's: never left named past the fit
        call.dst = MemberMatrix()
        if len(held) != 1 and len(held) != 4:
            raise Error("RuntimeError: mojolearn core: " + entry[].record.name + "'s fit kept no output for its fit "
                + "output " + String(query))
        # a composition whose transform is a sparse matrix (OneHotEncoder beside a TargetEncoder): so is its fit's answer,
        # four fields or the nonzero entries of the rows its fit wrote. One compare for every other such kind
        if member_host_held_csr(entry[].plan, entry[].record, query, entry[].state, held, kept):
            return
        var field = held.pop()
        field.name = name^
        kept.append(field^)
        return
    # the views the C root admitted, read before the fit (the fit door replaces call.x / call.y by its casts, which live
    # in its own frame); y's matrix mark is the fit's word (member_state_fit takes it off its own view)
    var x_view = call.x
    var y_view = call.y
    y_view.dtype = y_view.dtype & ~MEMBER_Y_MATRIX & ~MEMBER_TEXT_OBJECTS  # (lane w14-core: the fit's words, both)
    call.fit_output = 0
    call.keyword_output = query  # (w10-python: the fit's keywords are still the fit output method's, fit_transform's)
    call.dst = MemberMatrix()
    try:
        member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, named.keys, named.values)
    finally:
        call.keyword_output = 0
    # the operation on the state as the fit left it (a waiting set_params may have replaced it: the entry's words)
    var op = MemberCall(entry[].plan.route, entry[].state)
    op.x = x_view
    if y_view.home != MEMBER_HOME_HANDOFF:  # (a y in a slot is the fit's alone: this operation takes none, and reads no slot as one)
        op.y = y_view
    op.x_text = call.x_text  # lane w938: a table X's category keys go with its X (an encoder's columns of texts)
    op.x_text_info = call.x_text_info
    op.scope = call.scope
    op.devices = call.devices
    op.device_count = call.device_count
    var first = len(kept)
    # lane w520-d2a: the operation of a state with `devices` runs over them too, as its fit just did (`member_state_fit`
    # routed it); one length compare otherwise
    if forecast_there:
        member_host_call_result(entry[].plan, entry[].record, query, op, forecast_keys, forecast_values, kept, True,
                                Int(entry) if len(entry[].record.devices) > 0 else 0, keeps)
    else:
        member_host_call_result(entry[].plan, entry[].record, query, op, List[String](), List[SchemaValue](), kept, True,
                                Int(entry) if len(entry[].record.devices) > 0 else 0, keeps)
    if len(kept) > first and not (len(kept) >= first + 4 and kept[first + 1].name == "indices"):
        # the fit method's output name (fit_transform's), not the operation's; a CSR answer's four fields (OneHotEncoder's
        # sparse_output=True) keep their own
        kept[first].name = name^


def _sparse_keyword_rows(call: MemberCall) -> Int:
    """Lane w484a: the rows of the first GIVEN SPARSE array of the method's array block (contract A2: a
    mojolearn_sparse descriptor, its dtype word carrying MEMBER_LAYOUT_SPARSE; UMAP's graph=, the n x n samples a
    graph fit embeds): its caller shape's first extent, else the descriptor's rows word (umap/manifold_member.mojo
    `_graph_keyword_view` reads the same words, which admits and refuses the graph). 0 when none (a negative extent
    is 0 here: the member refuses it in its own words). Only for a fit output asked with no dst, no X and no y; at
    most one or two words per block entry, never a nonzero."""
    if call.arrays == 0 or call.array_dtypes == 0:
        return 0
    var ptrs = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call.arrays)
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.array_dtypes)
    for k in range(call.array_count):  # small-loop(the method's array block: one graph keyword)
        if ptrs[unsafe_offset=k] == 0 or (Int(words[unsafe_offset=k]) & MEMBER_LAYOUT_SPARSE) == 0:
            continue
        var n = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ptrs[unsafe_offset=k])[unsafe_offset=1])
        if call.array_shapes != 0:
            var shape_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call.array_shapes)[unsafe_offset=k]
            if shape_at != 0:
                n = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape_at)[unsafe_offset=0])
        return max(n, 0)
    return 0


def _fit_answer_there(entry: MemberStatePtr, query: Int, dtype: Int) raises -> Bool:
    """Whether a fit leaves the answer of its output `query` in a slot of its route's store (lanes w1132, w1144): a
    transform's float32 rows, a HELD kind's (its fit's own rows) only where its fit writes the slot it is given: TSNE, a PCA
    (audit w1151a: its projection, decomposition/impl/pca_owner.mojo) and the
    x_decomp kinds that say MEMBER_FIT_OUTPUT_SLOT; a fit_predict's int32 labels, or an outlier detector's int64 ones, which
    its fit leaves as int32 (`_fit_output_result` widens them), of the families whose fit writes a slot of them. A few
    compares and one capability question, once per such fit of a session."""
    var family = entry[].plan.family
    if query == MEMBER_OP_TRANSFORM and dtype == MEMBER_F32:
        var held = ((entry[].record.mask & MEMBER_FIT_OUTPUT_HELD) != 0 and family != MEMBER_FAMILY_TSNE
                    and family != MEMBER_FAMILY_DECOMPOSITION)
        if held and family != MEMBER_FAMILY_XDECOMP:
            return False
        var mask = member_host_mask(entry[].plan, entry[].state)
        return ((not held or (mask & MEMBER_FIT_OUTPUT_SLOT) != 0) and member_device_dst(mask, query)
                and member_handoff_route(entry[].plan.route))
    if query != MEMBER_OP_PREDICT:
        return False
    # (lane w1196) a Pipeline's labels are its last step's, whose fit it hands the slot: its own word says where that one's
    # writes it (ensemble/ensemble_member.mojo `_pipe_slot_bits`)
    if (not (family == MEMBER_FAMILY_ENSEMBLE and (dtype == MEMBER_I32 or dtype == MEMBER_I64))
            and not (dtype == MEMBER_I32 and (entry[].record.reads & MEMBER_READS_FIT_LABELS) != 0)
            and not (dtype == MEMBER_I64 and (entry[].record.reads & MEMBER_READS_FIT_MARKS) != 0)):
        return False
    return ((member_host_mask(entry[].plan, entry[].state) & MEMBER_DEVICE_DST_CODES) != 0
            and member_handoff_route(entry[].plan.route))


def _fit_pair_there(entry: MemberStatePtr, mut call: MemberCall, out_rows: Int, out_cols: Int, rows: Int, cols: Int,
                    named: _Named, var name: String, var second_name: String, mut kept: List[ResultArray]) raises:
    """A FIT OUTPUT OF TWO ARRAYS (PLS / CCA fit_transform(X, y)) for a session that keeps answers on the device (audit
    w1151a): each in the RESULT's own device words, the second named to the fit door by its slot's address word, where a
    host caller names a buffer (core/member_host_door.mojo `_fit_second_pair`; decomposition/pls_member.mojo `_write`
    writes either). Before, both came to host buffers. Two answers and one fit."""
    var first = MemberAnswer(entry[].plan.route, out_rows, out_cols, MEMBER_F32)
    var second = MemberAnswer(entry[].plan.route, out_rows, out_cols, MEMBER_F32)
    call.dst = first.view()
    var words: List[Int] = [0, member_x_word(second.view())]  # (the first is `call.dst`; the door reads the second alone)
    var ranks: List[Int64] = [Int64(2), Int64(2)]
    var shape: List[Int64] = [Int64(out_rows), Int64(out_cols)]
    var shapes: List[Int] = [Int(shape.unsafe_ptr()), Int(shape.unsafe_ptr())]
    var dtypes: List[Int64] = [Int64(MEMBER_F32), Int64(MEMBER_F32)]
    call.dsts = Int(words.unsafe_ptr())
    call.dst_count = 2
    call.dst_ranks = Int(ranks.unsafe_ptr())
    call.dst_shapes = Int(shapes.unsafe_ptr())
    call.dst_dtypes = Int(dtypes.unsafe_ptr())
    call.dst_minted = True  # (published on the device: `MemberAnswer.field`)
    try:
        member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, named.keys, named.values)
    finally:
        call.dsts = 0
        call.dst_count = 0
        call.dst_ranks = 0
        call.dst_shapes = 0
        call.dst_dtypes = 0
        call.dst_minted = False
        call.dst = MemberMatrix()
        call.weights = MemberMatrix()  # (the second output's place in the member's call)
    _ = len(words)  # each read through its address during the fit
    _ = len(ranks)
    _ = len(shape)
    _ = len(shapes)
    _ = len(dtypes)
    var there: List[Int] = [out_rows, out_cols]
    kept.append(first.field(name^, there))
    kept.append(second.field(second_name^, there))


def _fit_output_result(entry: MemberStatePtr, mut call: MemberCall, query: Int, rows: Int, cols: Int, steps: Int,
                       named: _Named, mut kept: List[ResultArray], keeps: Bool) raises:
    """A FIT OUTPUT (fit_transform, fit_predict: fit_output `query`) ASKED WITH NO DST AND A RESULT, of a fit method
    whose outputs are not a RESULT (lane fix-csmoke, round 1: 52 member cases refused "<Estimator> has no fit method
    with fit_output N whose outputs are a RESULT", and every adapter's fit_transform of a width its fit decides refused
    "... output width is known after its fit"). The ABI 11 rule (no output buffers and a RESULT asked: the core sizes,
    allocates and keeps every output) applied to a fit, the two-call protocol every adapter runs, run once in the core:
    - its presented form (core/member_present_entry.mojo `member_present_output`, the fit ask: the settings and THIS
      input) gives the size: the fit runs into a held dst of that size and dtype, kept as the RESULT field named as
      the method's output, at the form's rank and extents;
    - TEXT labels (lane core-labels-out W5, row 5: fit_predict of a fit on TEXT labels): the fit runs into a held int32
      dst and the codes are answered as a TEXT field of the labels themselves (`member_result_text_labels`);
    - a width only the fit decides (`member_present_width_after_fit`: OneHotEncoder's categories, VarianceThreshold's
      kept columns, a binarizer's classes, TargetEncoder's target outputs): ONE FIT (fix-csmoke audit: the lane ran a
      plain fit to size and then the fit of the output, two fits of one public call; Care). A kind whose fit output is
      its own (MEMBER_FIT_OUTPUT_HELD: TargetEncoder's cross-fitting, IterativeImputer's last round, PCA's projection) is fitted once
      with `query`, no dst and the result list as `result_sink`, and appends that output itself (core/sparse_result.mojo
      `dense_f32_result`); every other such kind, whose fit output is its operation over the training rows (the
      member's own fit_output body runs that operation after its fit), is fitted once with no output and its
      operation run on the fitted state into a dst the core sizes from that state (`member_host_call_result`, the
      ABI 11 body). Paid only by such a fit output asked without a dst (its size is unknown to every caller before
      the fit).
    Once per such fit; no other call pays anything (the C root's branch is taken only for n_dst 0 and a fit_output
    whose outputs are not a RESULT)."""
    # a fit method the C path does not serve, or not under these settings, refused in its words before any sizing
    member_host_pending_fit_refuse(entry[].record, query)
    # a rank-3 X is sized as every other sizing ask sizes it: its whole row width with its steps (the member's OUTPUTS
    # reads x.cols and x.steps together; was cols // steps without the steps, so CSP / SPoC sized k from no channels)
    var features = cols
    var targets = call.y.cols if call.y.given() else 0
    var y_word = call.y.dtype if call.y.supplied() else -1
    # a label transformer's fit (LabelEncoder / LabelBinarizer: y only, no X) sizes its rows by y's; (lane w484a) a fit
    # from a GRAPH KEYWORD with neither X nor y (UMAP.fit_transform(None, graph=G): AnnData's tl.umap over the graph
    # pp.neighbors stored) by the graph's rows, its n x n samples (was 0: "not sized by the core ... (0 x 2)")
    var out_rows_of = rows if (call.x.given() or rows > 0) else (
        call.y.rows if call.y.given() else _sparse_keyword_rows(call))
    var form = member_present_output(entry[].plan, entry[].record, entry[].state, query, -1, True, steps, out_rows_of,
                                     features, targets, y_word)
    ref e = schema_estimator_ref(entry[].record.index)[]
    ref m = e.methods[_method_index(entry[].record, MEMBER_OP_FIT, query)]
    var name = m.out_names[0].copy() if len(m.out_names) > 0 else m.name.copy()
    if member_present_width_after_fit(form) or (
            sparse_given(call.x) and member_host_projects_sparse(entry[].plan, entry[].record, query)):
        _fit_output_after_fit(entry, call, query, rows, cols, named, name^, kept, keeps)
        return
    var out_rows = form[0]
    var out_cols = form[1]
    call.fit_output = query
    if form[7] == PRESENT_CALL_RESULT and form[2] == SCHEMA_DTYPE_TEXT:
        var codes = List[Int32](length=max(1, out_rows * out_cols), fill=Int32(0))
        call.dst = MemberMatrix(Int(codes.unsafe_ptr()), out_rows, out_cols, MEMBER_I32)
        if call.y.supplied():
            call.classes = MEMBER_CLASSES_GIVEN
        member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, named.keys, named.values)
        kept.append(member_result_text_labels(name^, entry[].record.labels, Int(codes.unsafe_ptr()), MEMBER_I32,
                                              out_rows, out_cols, member_present_text_form(entry[].record)))
        _ = len(codes)  # read through its address above
        return
    var dtype = form[2] if form[2] >= 0 else (m.out_dtypes[0] if len(m.out_dtypes) > 0 and m.out_dtypes[0] >= 0 else (
        m.output_dtype if m.output_dtype >= 0 else MEMBER_F32))
    if form[7] == PRESENT_CALL_RESULT:
        # a ZERO-WIDTH fit output (rows x 0, ABI 15): the fit still runs and checks its input on a dst it writes nothing
        # into (a vector's bytes, so no reader of cols 0 passes its end); kept as the zero-width field
        var room = List[UInt8](length=max(out_rows * member_dtype_bytes(dtype), 8), fill=UInt8(0))
        call.dst = MemberMatrix(Int(room.unsafe_ptr()), out_rows, 0, dtype)
        member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, named.keys, named.values)
        _ = len(room)  # lent as call.dst above
        kept.append(result_zero_width(name^, dtype, out_rows))
        return
    if out_rows <= 0 or out_cols <= 0:
        raise Error("NotImplementedError: mojolearn core C API: " + e.name + "." + m.name + "'s output is not sized "
            + "by the core for this input (" + String(out_rows) + " x " + String(out_cols) + "): pass its dst")
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # lane w1132: a Session keeps a fit_transform's float32 rows on the device where the member leaves them there
        # (core/member_device_io.mojo `MemberAnswer`; `member_host_call_result`'s rule for a transform), and (lane w1144) a
        # fit_predict's int32 labels (`_fit_answer_there`). One Bool test for every other such fit
        # (lane w1178: epochs' too, whose answer has the shape its form says: rows x columns, or a row of components x times;
        # and an X of three axes given to an estimator of matrices, by lane w1183's rule for a transform: a matrix answer)
        if (keeps and (steps <= 1 or form[3] != 3 or entry[].plan.family == MEMBER_FAMILY_SIGNAL_SPATIAL)
                and m.field_block < 0 and len(m.out_dtypes) < 2 and len(entry[].record.devices) == 0
                and _fit_answer_there(entry, query, dtype)):
            var answer = MemberAnswer(entry[].plan.route, out_rows, out_cols, dtype)
            # (audit w1149) int64 labels: the member leaves its int32 ones in a slot of this call's own, widened below
            var narrow = MemberLeft(MemberHandoff())
            if dtype == MEMBER_I64:
                narrow = MemberLeft(member_handoff_new(entry[].plan.route, out_rows, out_cols, MEMBER_I32))
            call.dst = narrow.slot.view() if dtype == MEMBER_I64 else answer.view()
            call.dst_minted = True  # (published on the device: `MemberAnswer.field`)
            try:
                member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, named.keys, named.values)
            finally:
                call.dst_minted = False
                call.dst = MemberMatrix()
            if dtype == MEMBER_I64:
                _ = answer.labels_of(narrow.slot, False, List[Int32](), 0)
            var there: List[Int] = [out_rows, out_cols]
            if form[3] == 1:
                there = [out_rows * out_cols]
            elif form[3] == 3 and steps > 1 and out_cols % steps == 0:
                there = [out_rows, steps, out_cols // steps]
            kept.append(answer.field(name^, there))
            return
        # (lane w1196) a composition that holds a step or an entry whose fit has an output of its own: its fit makes the slot
        if (keeps and steps <= 1 and query == MEMBER_OP_TRANSFORM and call.x.home == MEMBER_HOME_HANDOFF
                and entry[].plan.family == MEMBER_FAMILY_ENSEMBLE and _fit_makes_slot(entry, dtype)):
            _fit_output_made(entry, call, rows, cols, named, name^, kept)
            return
        # (lane w1196) a vote's and a stack's fit_transform, float64 rows: their fit, then their transform of the same rows, as
        # scikit-learn's TransformerMixin defines it, whose answer stays there where every estimator of them leaves its own
        if (keeps and steps <= 1 and query == MEMBER_OP_TRANSFORM and dtype == MEMBER_F64 and call.x.home == MEMBER_HOME_HANDOFF
                and entry[].plan.family == MEMBER_FAMILY_ENSEMBLE and (entry[].record.mask & MEMBER_FIT_OUTPUT_HELD) == 0
                and member_device_x(member_host_mask(entry[].plan, entry[].state), MEMBER_OP_TRANSFORM)):
            _fit_output_after_fit(entry, call, query, rows, cols, named, name^, kept, keeps)
            return
        if (keeps and m.second_in_weights and len(m.out_names) > 1 and call.y.given() and dtype == MEMBER_F32
                and len(entry[].record.devices) == 0 and member_handoff_route(entry[].plan.route)
                and member_device_dst(member_host_mask(entry[].plan, entry[].state), query)):
            _fit_pair_there(entry, call, out_rows, out_cols, rows, cols, named, name^, m.out_names[1].copy(), kept)
            return
    var bytes = List[UInt8](length=max(out_rows * out_cols * member_dtype_bytes(dtype), 8), fill=UInt8(0))
    call.dst = MemberMatrix(Int(bytes.unsafe_ptr()), out_rows, out_cols, dtype)
    if m.second_in_weights and len(m.out_names) > 1 and call.y.given():
        # A fit output of TWO arrays (`second_in_weights`: PLS / CCA fit_transform(X, y), Python's tuple (x_scores,
        # y_scores), both [n, c] in the schema): the core sizes the second as the first (float32, the form
        # core/member_host_door.mojo `_fit_second_pair` takes) and hands both as the n_dst 2 call does; both are kept
        # as RESULT fields named as the method's outputs. Was refused "call it with ... n_dst 2" (the RESULT rule,
        # no dst and a RESULT asked, sized one). Only such a fit pays the second buffer
        var second = List[UInt8](length=max(out_rows * out_cols * 4, 8), fill=UInt8(0))
        var ptrs: List[Int] = [Int(bytes.unsafe_ptr()), Int(second.unsafe_ptr())]
        var ranks: List[Int64] = [Int64(2), Int64(2)]
        var shape0: List[Int64] = [Int64(out_rows), Int64(out_cols)]
        var shape1: List[Int64] = [Int64(out_rows), Int64(out_cols)]
        var shapes: List[Int] = [Int(shape0.unsafe_ptr()), Int(shape1.unsafe_ptr())]
        var dtypes: List[Int64] = [Int64(dtype), Int64(MEMBER_F32)]
        call.dsts = Int(ptrs.unsafe_ptr())
        call.dst_count = 2
        call.dst_ranks = Int(ranks.unsafe_ptr())
        call.dst_shapes = Int(shapes.unsafe_ptr())
        call.dst_dtypes = Int(dtypes.unsafe_ptr())
        call.dst_minted = True  # both buffers are RESULT fields: published once at their mint, not by the door first
        try:
            member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, named.keys, named.values)
        finally:
            call.dsts = 0
            call.dst_count = 0
            call.dst_ranks = 0
            call.dst_shapes = 0
            call.dst_dtypes = 0
            call.dst_minted = False
        _ = len(ptrs)  # read through call.dsts during the fit
        _ = len(ranks)
        _ = len(shape0)
        _ = len(shape1)
        _ = len(shapes)
        _ = len(dtypes)
        kept.append(ResultArray(name^, dtype, 2, out_rows, out_cols, bytes^))
        kept.append(ResultArray(m.out_names[1].copy(), MEMBER_F32, 2, out_rows, out_cols, second^))
        return
    # `bytes` is a RESULT field (the caller's mint publishes it once, core/result_store.mojo): the door does not read it
    # first (lane w451a-audit: it was read twice)
    call.dst_minted = True
    try:
        member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, named.keys, named.values)
    finally:
        call.dst_minted = False
    var rank = form[3]
    if rank == 3:
        var three = ResultArray(name^, dtype, 3, out_rows, out_cols, bytes^)
        var extents: List[Int] = [form[4], form[5], form[6]]
        three.shape = extents^
        kept.append(three^)
    elif rank == 2:
        kept.append(ResultArray(name^, dtype, 2, out_rows, out_cols, bytes^))
    elif rank == 0:
        kept.append(ResultArray(name^, dtype, 0, 1, 0, bytes^))
    else:
        kept.append(ResultArray(name^, dtype, 1, out_rows * out_cols, 0, bytes^))


def _call_named_body(family: Int, state: Int, var op: Int, x: Int, rows: Int, cols: Int, x_dtype: Int,
                     y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int,
                     weights_dtype: Int, n_keywords: Int, keywords: Int, kinds: Int, numbers: Int,
                     integers: Int, texts: Int, tuples: Int, handles: Int, n_arrays: Int, array_keys: Int,
                     arrays: Int, ranks: Int, shapes: Int, array_dtypes: Int, n_dst: Int, dsts: Int,
                     dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int, flags: Int, value: Int,
                     result: Int, mut minted: List[Int], mut folds_made: List[Int],
                     mut lock: ProcessLockHold, classes_word: Int = MEMBER_CLASSES_GIVEN) -> Int:
    """`_call_named_steps`, then what a call that drew seeds from a RandomStream leaves to do
    (core/member_state_ops.mojo `member_seed_end`: nothing for every other call): the copies it made freed and its
    state's values put back, whether it returned or was refused (a refused call has used its seeds)."""
    var seeds = SeedRun()  # (empty lists: no allocation)
    var homes = CallerHomes()  # lane w1452: a caller's device tensors read on the host (two empty lists)
    var rc = _call_named_steps(family, state, op, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype, weights,
                               weights_len, weights_dtype, n_keywords, keywords, kinds, numbers, integers, texts,
                               tuples, handles, n_arrays, array_keys, arrays, ranks, shapes, array_dtypes, n_dst, dsts,
                               dst_ranks, dst_shapes, dst_dtypes, flags, value, result, minted, folds_made, seeds, lock,
                               classes_word, homes)
    _ = homes.kept()  # read through their addresses on every path of the steps (AGENTS.md part 6)
    if not seeds.idle():
        member_seed_end(seeds)
    return rc


# ---- A CALLER'S OWN DEVICE TENSORS (lane w1452; core/caller_arrays.mojo). Before, every one given to an estimator was refused
# ("an estimator reads host arrays"), and the adapters had its framework copy it to the host first. Now it is put to the
# question a Session puts to the state of its own tensors (`_member_reads_inside`), and lent the same way: one rule, one path


def _i64_at(at: Int, i: Int) -> Int:
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=i])


def _callers_there(x: Int, x_dtype: Int, y: Int, y_dtype: Int, weights: Int, weights_dtype: Int, n_arrays: Int,
                   arrays: Int, array_dtypes: Int) -> Bool:
    """Whether a call was given a caller's device tensor. Once per call: three tests, and one an array of its block."""
    if caller_there(x, x_dtype) or caller_there(y, y_dtype) or caller_there(weights, weights_dtype):
        return True
    if arrays == 0 or array_dtypes == 0:
        return False
    for i in range(n_arrays):  # small-loop(the call's arrays: one test each)
        if caller_there(_i64_at(arrays, i), _i64_at(array_dtypes, i)):
            return True
    return False


def _caller_homed(mut data: Int, mut word: Int, mut homes: CallerHomes) raises:
    """The tensor of the record at `data` brought to the host, `data` and `word` its descriptor's."""
    var at = homes.home(data)
    data = at
    word = ADMIT_LAYOUT_STRIDED


def _block_homed(i: Int, arrays: Int, ranks: Int, shapes: Int, array_dtypes: Int, mut homes: CallerHomes) raises:
    """`_caller_homed` of entry `i` of an array block. The block's words are the entry's own copy of the caller's, which the
    lowering made because it holds a DLPack tensor (core/dlpack_in.mojo `dlpack_lower_block`)."""
    var at = homes.home(_i64_at(arrays, i))
    _put(arrays + 8 * i, at)
    _put(array_dtypes + 8 * i, ADMIT_LAYOUT_STRIDED)
    _put(ranks + 8 * i, _i64_at(at, 2))
    _put(shapes + 8 * i, at + 6 * 8)  # (the descriptor's extents)


def _caller_forwarded(cpu: Bool, mut data: Int, mut word: Int, mut homes: CallerHomes) raises:
    """One argument of a call handed whole to another library of the process: a caller's device tensor goes as the caller
    gave it, for that library to describe; to the CPU library, which reads no device, its words, brought home once by this
    one, whose device it lies on."""
    if not caller_there(data, word):
        return
    if cpu and caller_ours(data):
        _caller_homed(data, word, homes)
    else:
        dlpack_given(data, word)  # (a device this library does not run on: refused there, in the words of that library)


def _callers_forwarded(library: Int, mut x: Int, mut x_dtype: Int, mut y: Int, mut y_dtype: Int, mut weights: Int,
                       mut weights_dtype: Int, n_arrays: Int, arrays: Int, ranks: Int, shapes: Int, array_dtypes: Int,
                       mut homes: CallerHomes) raises:
    """`_caller_forwarded` of every argument of the call; the tests of `_callers_there` for a call given no such tensor."""
    if not _callers_there(x, x_dtype, y, y_dtype, weights, weights_dtype, n_arrays, arrays, array_dtypes):
        return
    var cpu = library == COLUMN_FORWARD_CPU_LIBRARY
    var held = ProcessLockHold(process_lock_at() if cpu else 0)  # (the download is this library's device work)
    _caller_forwarded(cpu, x, x_dtype, homes)
    _caller_forwarded(cpu, y, y_dtype, homes)
    _caller_forwarded(cpu, weights, weights_dtype, homes)
    for i in range(n_arrays if arrays != 0 and array_dtypes != 0 else 0):  # small-loop(the call's arrays)
        var data = _i64_at(arrays, i)
        var word = _i64_at(array_dtypes, i)
        if not caller_there(data, word):
            continue
        if cpu and (word & CAPI_ARRAY_INOUT) == 0 and caller_ours(data):
            _block_homed(i, arrays, ranks, shapes, array_dtypes, homes)
            continue
        dlpack_given(data, word)  # (an array the call writes is never a copy's: the CPU library refuses it)
        _put(arrays + 8 * i, data)
        _put(array_dtypes + 8 * i, word)
    held.give()


def _caller_block_name(entry: MemberStatePtr, m: Int, names: List[String], i: Int) raises -> String:
    """The name of entry `i` of a call's array block: the caller's, or the declared array's at its place."""
    if i < len(names) and names[i].byte_length() > 0:
        return names[i].copy()
    if m >= 0:
        ref declared = schema_estimator_ref(entry[].record.index)[].methods[m].arrays
        if len(declared) > 0:
            return declared[min(i, len(declared) - 1)].name.copy()
    return String("array ") + String(i)


def _callers_built(index: Int, mut x: Int, mut x_dtype: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int,
                   shapes: Int, array_dtypes: Int, mut homes: CallerHomes) raises:
    """A caller's device tensors of a CONSTRUCTION of class `index`: every one brought home once, counted, before the state is
    made, for a construction keeps its data, and no state keeps a borrowed device array; but an optimizer's parameters, which
    stay the caller's and are stepped where they lie. Reached by a construction given such a tensor alone."""
    var held = ProcessLockHold(process_lock_at())
    if caller_there(x, x_dtype):
        caller_check(String("X"), x)
        _caller_homed(x, x_dtype, homes)
    if arrays != 0 and array_dtypes != 0 and schema_family_at(index) != MEMBER_FAMILY_NN_OPTIM:
        var names = _key_names(n_arrays, array_keys)
        for i in range(n_arrays):  # small-loop(the construction's arrays)
            var record = _i64_at(arrays, i)
            if caller_there(record, _i64_at(array_dtypes, i)):
                caller_check(names[i].copy() if i < len(names) else "array " + String(i), record)
                _block_homed(i, arrays, ranks, shapes, array_dtypes, homes)
    held.give()


def _callers_placed(entry: MemberStatePtr, family: Int, state: Int, op: Int, query: Int, keeps: Bool, mut x: Int,
                    mut rows: Int, mut cols: Int, mut x_dtype: Int, mut y: Int, mut y_rows: Int, mut y_cols: Int,
                    mut y_dtype: Int, mut weights: Int, mut weights_len: Int, mut weights_dtype: Int, n_arrays: Int, array_keys: Int,
                    arrays: Int, ranks: Int, shapes: Int, array_dtypes: Int, mut homes: CallerHomes) raises:
    """Each caller's device tensor among X, y, the weights and the array block of one call of the state's operation `op`
    (`query` the call's query field) made what the operation reads: the record a Session lends, where the state reads that
    argument on the device in the tensor's element type (`_member_reads_inside`, core/member_lend_dtypes.mojo), else host
    words, brought home once and counted. The rules of the mix are the Session's (autograd/ops_api.mojo `_member_reads_y`,
    `_member_reads_w`): y, the weights and a keyword array are lent beside an X that is lent, a y alone to a fit that takes no
    X; a host y beside a lent X stays one. `keeps`: the call asks a RESULT, whose fields stay on the device. A tensor of
    another device is refused before any is read. Reached by a call given such a tensor alone."""
    var block = n_arrays if arrays != 0 and array_dtypes != 0 else 0
    var names = _key_names(block, array_keys)
    var m = -1
    if entry[].record.named():
        try:
            m = _method_index(entry[].record, op, query if op == MEMBER_OP_FIT else query - 1)
        except:
            m = -1  # (no such method: the call's own refusal stands)
    # a Program's run and the optimizers' methods take the tensors of their block themselves, and an array the call
    # writes is never a copy (refused where it is read, if the method does not take it)
    var block_theirs = member_array_caller_method(family, query - 1)
    if caller_there(x, x_dtype):
        caller_check(String("X"), x)
    if caller_there(y, y_dtype):
        caller_check(String("y"), y)
    if caller_there(weights, weights_dtype):
        caller_check(String("sample_weight"), weights)
    if not block_theirs:
        for i in range(block):  # small-loop(the call's arrays)
            if caller_there(_i64_at(arrays, i), _i64_at(array_dtypes, i)) and (
                    _i64_at(array_dtypes, i) & CAPI_ARRAY_INOUT) == 0:
                caller_check(_caller_block_name(entry, m, names, i), _i64_at(arrays, i))
    var fits = op == MEMBER_OP_FIT or op == MEMBER_OP_PARTIAL_FIT
    var in_block = op == MEMBER_OP_PREDICT and member_array_lent_method(family, query - 1)
    var asked = 0
    if m >= 0 and not (len(entry[].record.ids_ops) > 0 and entry[].record.takes_ids(op, query if op == MEMBER_OP_FIT else query - 1)):
        # (a method that changes its state and is no fit reads X on the host: autograd/member_node.mojo
        # `member_reads_device`; one that changes it under a setting alone is taken for such a one)
        ref method = schema_estimator_ref(entry[].record.index)[].methods[m]
        var steady = fits or in_block or not (method.changes_state or method.changes_when_param.byte_length() > 0)
        # (an operation whose algorithm runs on the host refuses a Session's tensor in words; a caller's comes home, counted)
        if steady and host_only_reason(entry[].plan, op).byte_length() == 0:
            var said = Int64(0)
            if _member_reads_inside(family, state, op, query - 1, Int(MutPointer(to=said))) == CAPI_OK:
                asked = Int(said)
    var x_lent = False
    if caller_there(x, x_dtype):
        if caller_lendable(x, member_lend_x_dtypes(family, asked, caller_rank(x))):
            rows = caller_rows(x)
            cols = caller_cols(x)
            x_dtype = caller_lend(x, keeps)
            x_lent = True
        else:
            _caller_homed(x, x_dtype, homes)
    var beside = fits or op == MEMBER_OP_SCORE  # (y and the weights of a fit or a score; else y is a second operand)
    if caller_there(y, y_dtype):
        var alone = x == 0 and weights == 0 and op == MEMBER_OP_FIT and (asked & 32) != 0
        var y_read = alone or (x_lent and (asked & (2 if beside else 256)) != 0)
        var axes = caller_rank(y)
        if y_read and (axes == 1 or axes == 2) and caller_lendable(y, member_lend_y_dtypes(asked, caller_cols(y) == 1)):
            y_rows = caller_rows(y)
            y_cols = caller_cols(y)
            y_dtype = caller_lend(y, keeps and alone)
        else:
            _caller_homed(y, y_dtype, homes)
    if caller_there(weights, weights_dtype):
        if x_lent and beside and (asked & 8) != 0 and caller_rank(weights) == 1 and caller_lendable(
                weights, 1 << MEMBER_F32):
            weights_len = caller_rows(weights)
            weights_dtype = caller_lend(weights, False)
        else:
            _caller_homed(weights, weights_dtype, homes)
    if block_theirs:
        return
    for i in range(block):  # small-loop(the call's arrays)
        var record = _i64_at(arrays, i)
        var word = _i64_at(array_dtypes, i)
        if not caller_there(record, word) or (word & CAPI_ARRAY_INOUT) != 0:
            continue
        var name = _caller_block_name(entry, m, names, i)
        var dtypes = 0
        if in_block:
            dtypes = member_lend_block_dtypes(name, caller_rank(record)) if (asked & 64) != 0 else 0
        elif x_lent and len(names) > 0 and member_keyword_lent(family, name):
            dtypes = member_keyword_dtypes(name)
        if caller_lendable(record, dtypes):
            _put(array_dtypes + 8 * i, caller_lend(record, keeps and in_block))
        else:
            _block_homed(i, arrays, ranks, shapes, array_dtypes, homes)


def _call_named_steps(family: Int, state: Int, var op: Int, var x: Int, var rows: Int, var cols: Int, var x_dtype: Int,
                      var y: Int, var y_rows: Int, var y_cols: Int, var y_dtype: Int, var weights: Int,
                      var weights_len: Int, var weights_dtype: Int, n_keywords: Int, keywords: Int, kinds: Int,
                      numbers: Int, integers: Int, texts: Int, tuples: Int, handles: Int, n_arrays: Int, array_keys: Int,
                      arrays: Int, ranks: Int, shapes: Int, array_dtypes: Int, n_dst: Int, dsts: Int,
                      dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int, flags: Int, value: Int,
                      result: Int, mut minted: List[Int], mut folds_made: List[Int], mut seeds: SeedRun,
                      mut lock: ProcessLockHold, classes_word: Int, mut homes: CallerHomes) -> Int:
    """(audit of lane behind-c-a: `classes_word`, a fit's y role when no "__classes__" count is given: the named call's
    MOJOLEARN_CLASSES_GIVEN, or mojolearn_member_fit's own `classes`, whose entry forwards here.)
    ABI 9 (docs/plans/C_LIBRARY_PASS3_SPEC.md 2.6, docs/plans/C_LIBRARY_NN_SURFACE.md 6.3): `mojolearn_member_call`
    with the method's KEYWORDS (named, or positional in the method's order when `keywords` is NULL; ESTIMATOR values
    through `handles`), its OUTPUTS as a dst block (output 0 the call's dst, output 1 its second output: at most two,
    of rank 0-2), a method WITHOUT X (x NULL for a method the schema marks X-less), and the data-sized outputs of a
    RESULT method in a RESULT handle (*result; 0 when the method keeps none). The array block (`n_arrays` ...) is the
    neural surface's (wave 2): refused in words until a method reads it. A call with no keyword, one dst and no
    RESULT runs `mojolearn_member_call`'s body at its cost (core/member_host_door.mojo `member_host_call` -> `_apply`)."""
    if result != 0:
        _put(result, 0)
    if (op != MEMBER_OP_PREDICT and op != MEMBER_OP_PREDICT_PROBA and op != MEMBER_OP_DECISION
            and op != MEMBER_OP_SCORE and op != MEMBER_OP_TRANSFORM and op != MEMBER_OP_INVERSE_TRANSFORM
            and op != MEMBER_OP_PREDICT_STD and op != MEMBER_OP_SCORE_SAMPLES and op != MEMBER_OP_FIT
            and op != SCHEMA_OP_NAMES and op != MEMBER_OP_PARTIAL_FIT):
        # lane SFIX-CORE (sfix-misc 1): NAMES (get_feature_names_out, decision (a)) is answered by the core's door
        # (core/member_host_door.mojo `member_host_call`); this check refused it, so no adapter reached it
        return _arguments("mojolearn_member_call_named: operation " + String(op)
            + " is not PREDICT, PREDICT_PROBA, DECISION, SCORE, TRANSFORM, INVERSE_TRANSFORM, PREDICT_STD,"
            + " SCORE_SAMPLES, FIT (FIT only for a fit method whose outputs are a RESULT; any other fit, with its"
            + " keywords, is mojolearn_member_fit), PARTIAL_FIT (a step with keywords, ESTIMATOR values through"
            + " handles) or NAMES (64: get_feature_names_out, its names in a RESULT)")
    # lane behind-c-a (E1, ~/mojolearn-evidence/briefs-20261210/behind-c-CORE-ENTRIES.md): ONE CALL ENTRY. A PLAIN FIT
    # (query 0, no keyword, no array, no RESULT) is taken here too, by the plain-fit branch below (the body
    # mojolearn_member_fit runs, `member_state_fit`), so an adapter makes every fit, step and call through this one
    # entry and chooses nothing among mojolearn_member_fit / _call / _call_named. (Deleted: the refusal "a FIT through
    # this call answers its outputs in a RESULT ...", which made every adapter keep that choice.) A fit_output asked
    # with no dst and result NULL still reaches the RESULT branch, which keeps nothing for a NULL result.
    if state == 0:
        return _arguments("mojolearn_member_call_named: state is 0 (make one with mojolearn_estimator_new_named)")
    # interface version 13 (lane wire-core; contract A3.1): the ARRAY BLOCK is read by a method that declares one, and
    # by a FIT (its keyword arrays); checked against the method below. One compare for a call without arrays
    if n_arrays < 0 or n_arrays > _NAMED_MAX or (n_arrays > 0 and (arrays == 0 or ranks == 0 or array_dtypes == 0)):
        return _arguments("mojolearn_member_call_named: arrays, ranks and array_dtypes must hold n_arrays = "
            + String(n_arrays) + " arrays (0 .. " + String(_NAMED_MAX) + ")")
    # an admit method takes up to 64 outputs (each of rank 0 .. 8), a list-form fit one dst per output (any count: the
    # core checks it against the fit's own count, member_host_list_dst_sizes), every other method 0, 1 or 2 (all checked
    # below, once the state's methods are known). No limit an adapter has to know for a list-form fit: it sizes its dst
    # block from mojolearn_member_list_counts' *t (the adapters' own 64-output caps and Lean's RESULT detour past 64
    # are deleted)
    if n_dst < 0:
        return _arguments("mojolearn_member_call_named: n_dst is 0 .. 2 (0 .. 64 for an admit method, the fit's "
            + "output count for a list-form fit), got " + String(n_dst))
    if n_dst > 0 and (dsts == 0 or dst_ranks == 0 or dst_dtypes == 0):
        return _arguments("mojolearn_member_call_named: dsts, dst_ranks and dst_dtypes must hold n_dst = "
            + String(n_dst) + " outputs")
    var bad = _bad_matrix("x", x, rows, _x_checked_cols(cols, x_dtype))
    if bad.byte_length() == 0:
        bad = _bad_matrix("y", y, y_rows, y_cols)
    if bad.byte_length() == 0:
        bad = _bad_matrix("weights", weights, weights_len, 1)
    if bad.byte_length() == 0 and _weights_word_bad(weights_len, weights_dtype):
        bad = "weights_dtype is MOJOLEARN_DTYPE_F32 or _F64 (or a strided descriptor's), got " + String(weights_dtype)
    var fitting = op == MEMBER_OP_FIT or op == MEMBER_OP_PARTIAL_FIT
    # audit of lane behind-c-b (E1): a FIT / PARTIAL_FIT takes its sample_weight here as mojolearn_member_fit took it
    # (`call.weights` below, read by `member_state_fit`); every adapter now fits through this one entry, so the old
    # SCORE-only gate refused every weighted fit the package served. One compare more, refusal path only
    if bad.byte_length() == 0 and (weights_len > 0 or (weights != 0 and (
            weights_dtype & (ADMIT_LAYOUT_STRIDED | TABLE_X | MEMBER_LAYOUT_DEVICE)) != 0)
            ) and op != MEMBER_OP_SCORE and not fitting:
        bad = "weights are SCORE's or a fit's sample_weight; operation " + String(op) + " takes none"
    if bad.byte_length() == 0 and not fitting:
        # (lane behind-c-a, E1: a fit's TEXT y is its labels, checked below as mojolearn_member_fit checks it)
        bad = _text_y_refusal(family, op, y_rows, y_cols, y_dtype)
    if bad.byte_length() > 0:
        return _arguments("mojolearn_member_call_named: " + bad)
    if not fitting and _sparse_yw(y, y_dtype, weights, weights_dtype):
        # lane core9: only X takes the sparse layout (a fit's is the core's own refusal, member_host_door's fit)
        return _refused(_SPARSE_YW_TEXT)
    # lane wire6: CAPI_CALL_NOTICES (the caller reads the call's warnings: CAPI_NOTICED) taken out first, one bit test
    var notices_word = (flags & CAPI_CALL_NOTICES) if flags >= 0 else 0
    # lane behind-c-a (E1): MOJOLEARN_CALL_CHECK_DST, as mojolearn_member_call takes it (the core sizes the answer and
    # refuses a dst of other extents, `_dst_extents_refuse`); taken out first, one bit test
    var check_dst = flags >= 0 and (flags & CAPI_CALL_CHECK_DST) != 0
    var kept_word = (flags & (_KEPT_FIELDS | CAPI_CALL_CHECK_DST)) if (flags & CAPI_CALL_KEEP_FORM) != 0 else 0
    var fields = flags & ~CAPI_CALL_NOTICES & ~CAPI_CALL_CHECK_DST & ~CAPI_CALL_ANSWERS_THERE
    if kept_word != 0:
        fields &= ~_KEPT_FIELDS
        if (not check_dst or (fields & CAPI_QUERY_MASK) != 0 or not _plain_kept_op(op) or n_dst != 1
                or n_keywords != 0 or n_arrays != 0 or x == 0 or y != 0
                or (x_dtype & (TABLE_X | MEMBER_LAYOUT_SPARSE)) != 0 or (x_dtype & 255) == SCHEMA_DTYPE_TEXT):
            return _arguments("a cached form requires one plain output, dense X, and no y or keywords")
    var query = fields & CAPI_QUERY_MASK
    var steps = fields >> CAPI_X_STEPS_SHIFT
    if flags < 0 or steps > CAPI_X_STEPS_MAX:
        return _arguments("mojolearn_member_call_named: flags is a method's query + 1 (0 none, at most "
            + String(CAPI_QUERY_MASK) + ") plus MOJOLEARN_X_STEPS(t) for X of rank 3, got " + String(flags))
    if op == MEMBER_OP_PARTIAL_FIT and (query != 0 or n_dst != 0):
        # lane core8 (mojo-audit FOR capi-root2 1): a PARTIAL_FIT here is the plain step with its keywords (ESTIMATOR
        # / TREE / BYTES values through handles), as mojolearn_member_fit's step; one compare for every other call.
        # 2026-12-16: and with the ARRAY BLOCK its method declares (the recurrent estimators' partial_fit(X, y, lengths,
        # h_0, c_0, validation_data)), matched below by the one block reader a FIT's declared arrays take
        # (`member_array_block`); a block the method does not declare is refused there by the array's name. Was: every
        # block refused here, so partial_fit(X, y, lengths=...) was refused in every language
        return _arguments("mojolearn_member_call_named: a PARTIAL_FIT through this call is one step with keywords "
            + "and the arrays its method declares: flags carry no query and no dst")
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):
            # lane dev-cpu: a CPU state's call, whole, through the CPU library's mojolearn_member_call_named (its own
            # minted groups and folds are its own; this call's lists stay empty). One compare
            _callers_forwarded(entry[].library, x, x_dtype, y, y_dtype, weights, weights_dtype, n_arrays, arrays, ranks,
                               shapes, array_dtypes, homes)  # (lane w1452: `homes` outlives the forwarded call)
            return column_call36(_fwd(_FW_CALL_NAMED, "mojolearn_member_call_named", entry[].library), family, state, op, x, rows, cols,
                                 x_dtype, y, y_rows, y_cols, y_dtype, weights, weights_len, weights_dtype, n_keywords,
                                 keywords, kinds, numbers, integers, texts, tuples, handles, n_arrays, array_keys,
                                 arrays, ranks, shapes, array_dtypes, n_dst, dsts, dst_ranks, dst_shapes, dst_dtypes,
                                 flags, value, result)
        # the caller gives it back; lane core10 (item 5): a STATE_LOCKED kind's call takes its state's lock, or the
        # process lock and every named state's lock when its values name other states (`_call_locks`)
        _call_locks(entry, state, n_keywords, kinds, integers, handles, lock)
        if _callers_there(x, x_dtype, y, y_dtype, weights, weights_dtype, n_arrays, arrays, array_dtypes):
            # lane w1452: a caller's own device tensors: from here on each is a Session's lend or a host array
            _callers_placed(entry, family, state, op, query, n_dst == 0 and result != 0, x, rows, cols, x_dtype, y,
                            y_rows, y_cols, y_dtype, weights, weights_len, weights_dtype, n_arrays, array_keys, arrays, ranks,
                            shapes, array_dtypes, homes)
        if len(entry[].record.devices) > 0 or entry[].record.pending != 0:
            # lane w520-d2a: a state with `devices` (or a set_params waiting for the next fit, which may give them):
            # the drivers' entry published for the core's routing below (`_devices_publish`). Two compares otherwise
            _devices_publish()
        if fitting and y_rows > 0 and y_cols < 1 and (y_dtype & 255) == SCHEMA_DTYPE_TEXT:
            # lane behind-c-a (E1): a fit's TEXT y as mojolearn_member_fit checks it: y_rows x y_cols values. The core
            # reads several columns by the estimator (several outputs' labels, one label a step, a y taken as given)
            # and refuses them in its words where the estimator takes one. One compare for a y that has columns
            return _arguments("mojolearn_member_call_named: a TEXT y (MOJOLEARN_DTYPE_TEXT) is y_rows x y_cols labels "
                + "(y_cols 1 for one label a row), got y_cols " + String(y_cols))
        if family == MEMBER_FAMILY_LM_CAUSAL and op == MEMBER_OP_PREDICT and query == CAUSAL_CHECK_QUERY + 1:
            # lane thin7-core item 3 (wired by lane capi-root2): CausalLM.check is the core check of this state
            # (`_causal_check_call`, the check function's route row). One compare for every other state
            return _causal_check_call(state, n_keywords, keywords, kinds, numbers, integers, texts, tuples, handles,
                                      n_arrays, array_keys, arrays, ranks, shapes, array_dtypes, result,
                                      String("CausalLM"), 2)
        if family == MEMBER_FAMILY_NN_SEQUENTIAL and op == MEMBER_OP_TRANSFORM and query == SEQUENTIAL_CHECK_QUERY + 1:
            # lane core8 (nn-gaps FOR orchestrator 1): Sequential.check(X, *, method=None) is the core check of this
            # state, the same body as CausalLM.check (X of rank 1 .. 8). One compare for every other state
            return _causal_check_call(state, n_keywords, keywords, kinds, numbers, integers, texts, tuples, handles,
                                      n_arrays, array_keys, arrays, ranks, shapes, array_dtypes, result,
                                      String("Sequential"), 8)
        if op == MEMBER_OP_PREDICT and (query == COEF_SPARSIFY_QUERY + 1 or query == COEF_DENSIFY_QUERY + 1):
            # lane w1107: scikit-learn's sparsify() and densify(): the form in which this state's coef_ is presented, a
            # word of its record; the member is not asked. Two compares for every other call
            member_state_coef_form(entry, query == COEF_SPARSIFY_QUERY + 1)
            return CAPI_OK
        var method_query =(query if op == MEMBER_OP_FIT else (query - 1 if query > 0 else -1))
        # interface version 14 (lane wire5-core; core-state W-CS2, core-params W7, core-admission W-ADM7): a method with
        # a CALL FORM the core decides (a settings param, block keywords, lifted param groups, an input alias, a
        # session-tensor sibling), listed once at construction in the record (`forms_ops`). One length test for every
        # other state. A method whose `_tensor` sibling the keywords name runs that sibling (row 14): its op and query
        var forms = len(entry[].record.forms_ops) > 0 and entry[].record.has_forms(op, method_query)
        var fm = -1
        if forms:
            fm = _method_index(entry[].record, op, method_query)
            if x == 0 and keywords != 0 and n_keywords > 0 and op != MEMBER_OP_FIT:
                ref fe = schema_estimator_ref(entry[].record.index)[]
                # lane wire6 (audit-move-a W2): the sibling looked up FIRST (no string built); the keyword names are
                # read only for a method that has one, and the sibling is not looked up a second time
                var sibling = admission_tensor_sibling(fe, fm)
                if sibling >= 0:
                    sibling = admission_tensor_choice(fe, fm, sibling, _key_names(n_keywords, keywords))
                else:
                    sibling = fm
                if sibling != fm:
                    fm = sibling
                    op = fe.methods[sibling].op
                    query = fe.methods[sibling].query + 1
                    method_query = query - 1
        # interface version 13 (lane wire-core): an ADMIT method (C59) takes its dst block raw; a method that makes a
        # STATE (C55) writes that output itself (two int64), never through the member's dst. One compare / one length
        # test each for every other state
        var admit = (entry[].record.admit_all or len(entry[].record.admit_ops) > 0) and entry[].record.admits(
            op, method_query)
        var makes_state = len(entry[].record.state_ops) > 0 and entry[].record.makes_state(op, method_query)
        if kept_word != 0 and (admit or makes_state):
            return _arguments("this method requires a fresh output form")
        if admit and n_dst > 64:
            # (the admit members read their dst block by the 64-output bound; one compare, admit methods only)
            return _arguments("mojolearn_member_call_named: n_dst is 0 .. 64 for an admit method, got "
                + String(n_dst))
        if admit and n_dst > 0:
            # lane w461 (safe input): the admit member writes each output by the rank and extents given here; they
            # are checked once (rank 0 .. 8, a shape, no negative extent, no wrapping size), at most 64 outputs, admit
            # methods only. Any other method's dsts are `_member_dst`'s
            try:
                var dst_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dsts)
                var rank_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_ranks)
                var dtype_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_dtypes)
                var shape_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dst_shapes)
                for k in range(n_dst):  # small-loop(an admit method's outputs: at most 64)
                    member_array_extents_check(dst_words[unsafe_offset=k], Int(rank_words[unsafe_offset=k]),
                                               shape_words[unsafe_offset=k] if dst_shapes != 0 else 0, Int(dtype_words[unsafe_offset=k]),
                                               String(), k)
            except error:
                return _arguments("mojolearn_member_call_named: output block: " + String(error))
        if not admit and n_dst > 2 and member_host_list_attribute(entry[].record, op, method_query) < 0:
            # (lane thin2-core: a list-form method takes one dst per output of a several-output fit: checked against
            # the fit's counts in the call below. One compare for every other operation, only when n_dst > 2)
            return _arguments("mojolearn_member_call_named: n_dst is 0, 1 (the call's output) or 2 (and its second "
                + "output), got " + String(n_dst))
        var first = MemberMatrix()
        var second = MemberMatrix()
        if not admit and not makes_state:
            if n_dst > 0:
                first = _member_dst(0, dsts, dst_ranks, dst_shapes, dst_dtypes)
            if n_dst > 1:
                second = _member_dst(1, dsts, dst_ranks, dst_shapes, dst_dtypes)
        elif not admit:
            # a method with a STATE output: its non-state outputs (if any) go to the member as before
            ref sm = schema_estimator_ref(entry[].record.index)[].methods[_method_index(entry[].record, op,
                                                                                         method_query)]
            if n_dst > 0 and sm.out_kind(0) != SCHEMA_OUT_STATE:
                first = _member_dst(0, dsts, dst_ranks, dst_shapes, dst_dtypes)
            if n_dst > 1 and sm.out_kind(1) != SCHEMA_OUT_STATE:
                second = _member_dst(1, dsts, dst_ranks, dst_shapes, dst_dtypes)
        if op == MEMBER_OP_SCORE and value == 0 and (
                result == 0 or not entry[].record.returns_result(MEMBER_OP_SCORE, query - 1 if query > 0 else -1)):
            # a SCORE answered as a RESULT (a splitter's get_n_splits: one exact int64 `n_splits`, lane
            # AUDIT-N-SPLIT) needs only *result; every other SCORE still needs its double* (lane SFIX-SPLIT, applied
            # by SFIX-CORE). One record lookup over 0-3 RESULT methods, only on a SCORE without value
            return _arguments("mojolearn_member_call_named: SCORE needs value (a double*), or result for a SCORE "
                + "method whose answer is a RESULT (a splitter's get_n_splits)")
        ref plan = entry[].plan
        var order = List[String]()
        if keywords == 0 and n_keywords > 0:
            order = _method_order(entry[].record, op, query - 1 if query > 0 else -1)
        var named = _c_named(n_keywords, keywords, kinds, numbers, integers, texts, tuples, handles, True, order,
                             "mojolearn_member_call_named", base_state=state,  # lane core12: folds in the state's base
                             nul_texts=family == MEMBER_FAMILY_LM_CAUSAL)  # (Tokenizer.encode_batch's texts)
        if named.refusal.byte_length() > 0:
            # (lane w662: the optimizer setter's schedule device rule, `_optim_call_schedule_device`, removed with
            # the optimizers' lr_schedule)
            return _named_refusal(named)
        swap(folds_made, named.made)  # lane wiring-core: the caller gives them to the kept RESULT or frees them
        # lane core12 (last-g3 FOR core 4): the reserved "__classes__" INT keyword, a fit's CLASS COUNT (y holds int32
        # codes 0 .. count-1, as mojolearn_member_fit's `classes`), taken out of the values; 0 when not given (y routed
        # by the core, MOJOLEARN_CLASSES_GIVEN). One compare per keyword
        var classes_given = _take_classes(named)
        if classes_given > 0 and fitting and y_rows > 0 and (y_dtype & 255) == SCHEMA_DTYPE_TEXT:
            # (audit of lane behind-c-a: mojolearn_member_fit's rule, now that every fit is this entry: a class COUNT
            # says y holds int32 codes, which a TEXT y does not; its labels are encoded by the core. One compare)
            return _arguments("mojolearn_member_call_named: a TEXT y (MOJOLEARN_DTYPE_TEXT) is y_rows labels the core "
                + "encodes; \"__classes__\" " + String(classes_given) + " is a count of int32 codes")
        # interface version 14 (lane core-admission W-ADM8): the reserved "feature_names_in" keyword taken out (one
        # compare per keyword; nothing for a call without keywords)
        var feature_names = List[String]()
        var names_mode = FEATURE_NAMES_EXACT
        if n_keywords > 0:
            feature_names = _take_feature_names(named, names_mode)
        if n_keywords > 0 and entry[].index_base != 0 and entry[].record.named():
            # lane core11 (thin9-g2 FOR core11 1): a 1-based state's METHOD keywords that hold positions taken from its
            # base, as its construction and set_params take theirs (`_positions_from_base`), so no adapter marks a
            # value MOJOLEARN_VALUE_BASE1. One compare for every 0-based state; the scan only for a 1-based one
            var pm = -1
            try:
                pm = _method_index(entry[].record, op, method_query)
            except:
                pm = -1  # (no such method: the call's own refusal below stands)
            if pm >= 0:
                _positions_from_base_of(schema_estimator_ref(entry[].record.index)[].methods[pm].params, named,
                                        entry[].index_base)
        # lane wire6 (the per-call notice channel): a non-fit call's two feature-name warnings (two length tests for a
        # call and a state without names)
        var noticed = False
        if op != MEMBER_OP_FIT and op != MEMBER_OP_PARTIAL_FIT:
            noticed = _call_notices(entry, x != 0, feature_names, names_mode, op, method_query, notices_word)
        if forms:
            ref fmm = schema_estimator_ref(entry[].record.index)[].methods[fm]
            if fmm.settings_param >= 0:
                _apply_settings(entry, fmm, named)  # core-state W-CS2: the restore's settings set first (row 31)
            if len(fmm.block_items) > 0:
                # core-params W7 (b), row 27: a block keyword's flag / count params derived from the named block
                member_call_block_keywords(fmm.block_items, fmm.block_flags, fmm.block_counts,
                                           _key_names(n_arrays, array_keys), named.keys, named.values)
            if _lifts_groups(fmm):
                # core-params W7 (c), row 12: torch's param groups (a TREE) lifted into ParamGroup states, freed by the
                # caller after the call (`minted`)
                member_host_lift_groups(fmm.params, named.keys, named.values, minted)
        # a RandomStream given as a seed (core/seed_stream.mojo): the call's own argument drawn here, the state's by a
        # method that draws (a splitter's split, a mixture's sample; a fit draws in its own body). One length test and
        # one compare for every other call (and one load while no stream was ever given)
        if n_keywords > 0 and member_state_streams_seen():
            seed_given_draw(named.keys, named.values, seeds.taken)
        if entry[].record.seeds != 0 and not fitting:
            member_seed_call(entry, op, method_query, seeds)
        var call = MemberCall(plan.route, entry[].state)
        # audit doors-data F: MOJOLEARN_ARRAY_INOUT on x_dtype: X is writable (copy=False's write-back), taken out once
        var x_inout = (x_dtype & CAPI_ARRAY_INOUT) != 0
        call.x = _x_view(x, rows, cols, x_dtype & ~CAPI_ARRAY_INOUT)  # cast by the core's door when not f32 row-major
        call.x.steps = steps
        call.y = _y_view(y, y_rows, y_cols, y_dtype)
        if call.y.supplied() and _y_unread(entry[].record, op, method_query):
            call.y = MemberMatrix()  # lane capi-root2 (J1): a y the method does not read is ignored, as Python's is
        call.weights = _w_view(weights, weights_len, weights_dtype)
        var strided = _StridedHeld()
        # (lane thin2-core, row 23: a rank-1 X in the method's stated form; one bit test without a strided X)
        # (lane thin4-core, D1 a: a fit too, every x form; kept for the RESULT answer in X's terms below)
        var x_form = _x_vector(entry, op, method_query, x, x_dtype & ~CAPI_ARRAY_INOUT)
        _x_table_refuse(entry, op, method_query, x, x_dtype)  # lane core12: one bit test without a table X
        # lane core12: the ids method's test read once, before the admission (it takes an ids X exactly) and after
        var ids = len(entry[].record.ids_ops) > 0 and entry[].record.takes_ids(op, method_query)
        _strided_in(call, entry[].record.mask, family, strided, x_form, ids, plan.kind,
                    _x_complex_given(entry, op, method_query, x, x_dtype & ~CAPI_ARRAY_INOUT))
        if flags >= 0 and (flags & CAPI_CALL_ANSWERS_THERE) != 0:
            strided.keeps = True  # (lane w1132d: a session's call that is lent no X; one bit test)
        if len(strided.x) > 0:
            # lane core11 (py-thin FOR core 3): an X the core CONVERTED (a copy in `strided.x`) is never the caller's
            # words, so copy=False writes nothing back (numpy keeps a converted array a copy; the old dense path marked
            # only a float32 X taken by pointer); an X admitted by pointer keeps the write-back. One length test
            x_inout = False
            call.x_copied = True  # lane w27-core (THE LIFETIME RULE): the copy dies with this call
        var ids_held = List[Int64]()
        if ids:
            # lane core10 (item 4): int64 ids given as float64 / float32 / int32, cast once by the core
            member_call_ids_x(entry[].record.name, call, ids_held)
        var names_held = List[UInt64]()
        if len(feature_names) > 0 and op != MEMBER_OP_FIT:
            # row 32: X by name. A partial step too: a step of a state whose first step kept names matches them
            # (scikit-learn's validate_data(reset=False): names in another order refused, "The feature names should
            # match those that were passed during fit."); nothing for a state with no names (one length test)
            _feature_names_x(entry, call, feature_names, op, method_query, names_held)
        if forms:
            ref fma = schema_estimator_ref(entry[].record.index)[].methods[fm]
            if len(fma.alias_names) > 0:
                # core-params W7 (a), row 26: an alias keyword (PLS's Y) is the input when the input is not given
                member_call_alias(fma.alias_names, fma.alias_targets, call, named.keys, named.values)
        var exog_held = List[Float32]()
        var x_cols_held = List[Float64]()
        var y_cols_held = List[Float64]()
        if n_keywords > 0 and entry[].record.named():
            # lane runtime-decisions (was python_capi `_exog_rows`): a forecaster's regressors given by name are its X,
            # in the caller's rank, laid out by the member (one compare per keyword otherwise)
            # (lane w1382: the state's schema row found ONCE for the two readers; each found it by the schema section's
            # named slot, so every call given a keyword, a program's replay among them, looked the section up twice)
            ref keyword_schema = schema_estimator_ref(entry[].record.index)[]
            member_call_exog(keyword_schema, op, method_query, op == MEMBER_OP_FIT, call, named.keys, named.values,
                             exog_held)
            # audit runtime-decisions (was python_capi `_columns` / `_structured_y`): X or y given as its columns
            member_call_columns(keyword_schema, op, method_query, op == MEMBER_OP_FIT, call, named.keys, named.values,
                                x_cols_held, y_cols_held)
        call.dst = first
        if kept_word != 0:
            if first.data == 0:
                return _arguments("a cached form requires a nonempty destination")
            if not _dst_extents_refuse(entry, op, -1, call.x.steps, call, False, kept_word):
                capi_error_set("ValueError: mojolearn core C API: the cached output form changed")
                return CAPI_FORM_STALE
        call.flags = 0
        var kept = List[ResultArray]()
        # interface version 13 (lane wire-core; contract A3.1): the ARRAY BLOCK of a method that declares one (C54): the
        # caller's words in the declared order (no copy), or the block matched by name / cast once; a FIT's keyword
        # arrays (GradientBoosting's eval_set ...) into the member's fit fields. Nothing for a call without arrays
        var block = MemberArrayBlock()
        var ragged_x_held = List[UInt8]()  # lane thin3-core (row 31): a ragged X's joined items and their lengths,
        var ragged_y_held = List[Int64]()  # read through call.x / call.y (named again after the member call)
        var fit_held = FitArraysHeld()
        var fit_keys = List[String]()
        var fit_views = List[MemberMatrix]()
        var declares = n_arrays > 0 and len(entry[].record.array_ops) > 0 and entry[].record.takes_arrays(
            op, method_query)
        # (lane w1183) KEYWORD ARRAYS A SESSION LENT WHERE THEY LIE (a recurrent network's h_0): each a slot of `strided`'s,
        # named by the block's own word for a fit, by a value of the call for a method that packs its keywords
        # (core/member_keyword_slot.mojo). A call given arrays, of another family: two compares more; without arrays, one
        var in_block = n_arrays  # the entries that are still the block's
        var block_arrays = arrays
        var block_dtypes = array_dtypes
        var slots = KeywordSlots()
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if n_arrays > 0 and array_keys != 0 and member_keyword_family(family):
                in_block = member_keyword_slots(plan.route, family, declares,
                                                op != MEMBER_OP_SCORE or (call.x.home == MEMBER_HOME_HANDOFF
                                                                          and call.y.home == MEMBER_HOME_HANDOFF),
                                                _key_names(n_arrays, array_keys), arrays, array_dtypes, strided.lent,
                                                named.keys, named.values, slots)
                if len(slots.at) > 0:
                    block_arrays = Int(slots.at.unsafe_ptr())
                    block_dtypes = Int(slots.dtypes.unsafe_ptr())
        # lane core8 (capi-root2 NOT DONE: MultiLabelBinarizer): a LABEL SETS method's array list (one entry of labels
        # per sample) joined by the core into y, X their counts (core/member_call_forms.mojo `member_call_label_sets`).
        # One compare for a call without arrays; a method scan only for a call with an undeclared block of a named state
        var label_x_held = List[Float32]()
        var label_y_held = List[UInt8]()
        var label_sets = False
        if n_arrays > 0 and not declares and entry[].record.named():
            var lm = -1
            try:
                lm = _method_index(entry[].record, op, method_query)
            except:
                lm = -1  # (no such method: the block's own refusal below stands)
            if lm >= 0 and schema_estimator_ref(entry[].record.index)[].methods[lm].ragged_x == RAGGED_LABEL_SETS:
                label_sets = member_call_label_sets(entry[].record.name, n_arrays, array_keys, arrays, ranks, shapes,
                                                    array_dtypes, call, label_x_held, label_y_held)
        if label_sets:
            pass  # (the block is the samples' label sets: call.x / call.y hold them)
        elif declares:
            ref am = schema_estimator_ref(entry[].record.index)[].methods[_method_index(entry[].record, op,
                                                                                         method_query)]
            # (lane capi-root2, item 6: the block is the core's, core/member_array_block.mojo)
            block = member_array_block(am, entry[].record.name, n_arrays, array_keys, block_arrays, ranks, shapes,
                                       block_dtypes, member_array_device_method(family, am.query))
            # (2026-12-16) a declared array the schema marks "positions" (SCVI's gene_list) taken from a 1-based
            # state's base once, into the block's own copy; base 0 returns at its first compare
            member_array_block_from_base(block, am, entry[].record.name, entry[].index_base, n_arrays, block_arrays, ranks,
                                         shapes, block_dtypes)
            member_array_block_into(block, call, n_arrays, block_arrays, ranks, shapes, block_dtypes)
        elif in_block > 0 and not (op == MEMBER_OP_FIT and query == 0):
            var ragged_taken = False
            if op != MEMBER_OP_FIT and entry[].record.named():
                # rt-cnn (C smoke p3nncnn :728): another class's method of the family (MaxPool2d.set_weights) is
                # Python's AttributeError, before the block's own words (refusal path only; raises when the class
                # lacks the method)
                var rm = _method_index(entry[].record, op, method_query)
                if rm >= 0:
                    # lane thin3-core (row 31, THE RAGGED X): a ragged method's X given as an ARRAY LIST (the block's
                    # entries, one per item) is joined by the core, y their lengths (core/member_call_forms.mojo
                    # `member_call_ragged`). Only a call with a block that declares none pays this
                    ref rmm = schema_estimator_ref(entry[].record.index)[].methods[rm]
                    if rmm.ragged_x != 0:
                        ragged_taken = member_call_ragged(entry[].record.name, rmm.ragged_x, n_arrays, array_keys,
                                                          arrays, ranks, shapes, array_dtypes, call, ragged_x_held,
                                                          ragged_y_held)
            if not ragged_taken and op == MEMBER_OP_PARTIAL_FIT and array_keys != 0:
                # 2026-12-16: a partial step given a NAMED array its method does not declare is refused by that name in
                # the words a fit's undeclared keyword array is (core/member_fit_arrays.mojo); refusal path only
                var given_names = _key_names(n_arrays, array_keys)
                for g in range(len(given_names)):  # small-loop(the call's arrays, refusal path only)
                    if given_names[g].byte_length() > 0:
                        return _refused("TypeError: " + entry[].record.name + ".partial_fit() got an unexpected "
                            + "keyword argument '" + given_names[g] + "'")
            if not ragged_taken:
                return _arguments("mojolearn_member_call_named: n_arrays is " + String(n_arrays) + ": "
                    + entry[].record.name + "'s method of operation " + String(op) + " takes no array block (a fit "
                    + "takes its keyword arrays with operation FIT); pass X, y and the weights")
        elif n_arrays == 0 and len(entry[].record.ragged_ops) > 0 and not call.x.given() and not call.y.given():
            # lane thin5-core (D4): a ragged method given no X and no array list is the EMPTY item list (the X of zero
            # items, as before thin3-core); the member decides about zero items in its words. One length test for
            # every state without a ragged method
            var empty_form = entry[].record.ragged_dtype(op, method_query)
            if empty_form != 0:
                member_call_ragged_empty(empty_form, call, ragged_x_held, ragged_y_held)
        if admit:
            # an admit method's outputs: the caller's dst block as given (rank 0 .. 8); the member writes them
            call.dsts = dsts
            call.dst_count = n_dst
            call.dst_ranks = dst_ranks
            call.dst_shapes = dst_shapes
            call.dst_dtypes = dst_dtypes
        if op == MEMBER_OP_PARTIAL_FIT:
            # lane core8 (mojo-audit FOR capi-root2 1): ONE PARTIAL STEP with its keywords (handle-valued ones
            # included), the step mojolearn_member_fit takes with MOJOLEARN_OP_PARTIAL_FIT (`member_state_fit`; the
            # first step's feature names kept, a later step's matched to them); y as held, routed by the core. A step of a fitted state warns about
            # its feature names first, as that call does
            # (audit of lane behind-c-a: every fit branch below routes a y SUPPLIED at all, an empty y=[] included, as
            # mojolearn_member_fit's MOJOLEARN_CLASSES_GIVEN did: `member_state_fit` routes by `call.y.supplied()`; was
            # `given()`, which left an empty y unrouted now that every adapter fits through this entry)
            if call.y.supplied():
                call.classes = _classes_word(classes_given, classes_word)  # lane core12: "__classes__" a count, else routed
            # (audit of lane behind-c-a: the order mojolearn_member_fit's step keeps, now that every adapter's partial
            # step is this entry: the fit runs FIRST, then the step's feature-name warning, then the fit's own warnings
            # after it, as validate_data raises them. Was: the feature-name warning added before the fit, whose
            # `keep_fit` clears the channel, so a step of a fitted state lost it. One Bool read before the fit)
            var step_of_fitted = entry[].record.fitted
            var x_made_p = len(exog_held) > 0 or len(x_cols_held) > 0
            member_state_fit(entry, call, MEMBER_OP_PARTIAL_FIT,
                             call.x.rows if x_made_p else _x_rows(call, x_dtype, rows),
                             call.x.cols if x_made_p else _x_cols(call, x_dtype, cols), named.keys, named.values)
            _ = len(exog_held)  # read by the member through call.x / call.y during the step
            _ = len(x_cols_held)
            _ = len(y_cols_held)
            _ = len(names_held)  # a step's X gathered into the fitted order by name, read during the step
            _keep_label_source(entry, strided)
            if not step_of_fitted:
                # the FIRST step keeps the names it was given (scikit-learn's partial_fit: validate_data(reset=True) on
                # the first call), which feature_names_in_ answers and the later steps are matched to; a later step
                # keeps them (its own names are matched above, none given: the notice below). Was: no names kept after
                # any step, so feature_names_in_ was absent and a reordered step was not refused (replay
                # py_partial_fit_keeps_the_first_feature_names). One Bool read
                _feature_names_after_fit(entry, feature_names, names_mode)
            if step_of_fitted:
                var fit_texts = List[String]()
                var fit_categories = List[Int]()
                if len(entry[].record.call_notice_texts) > 0:
                    swap(fit_texts, entry[].record.call_notice_texts)
                    swap(fit_categories, entry[].record.call_notice_categories)
                noticed = _call_notices(entry, call.x.given(), feature_names, names_mode, MEMBER_OP_PARTIAL_FIT, -1,
                                        notices_word)
                for i in range(len(fit_texts)):  # small-loop(the fit's warnings: one or a few)
                    entry[].record.add_call_notice(fit_categories[i], fit_texts[i].copy())
            _ = len(strided.x)
            _ = len(strided.y)
            _ = len(strided.sparse)  # lane core12: a sparse X's described parts, read through call.x during the call
            # lane core-audit2: named again on this return path too (AGENTS.md part 6: a buffer is freed at its last
            # named use ON THE PATH; the empty ragged X of a step and cast ids were freed before the member read them)
            _ = len(ids_held)
            _ = len(ragged_x_held)
            _ = len(ragged_y_held)
            if len(block.back) > 0:
                member_array_block_write_back(block)  # lane w682c: an INOUT array copied for its layout (last raise above)
            _ = len(slots.at) + len(strided.lent)  # lane w1183: the slots' words, and the slots, read in the step
            _ = len(block.ptrs)  # the declared arrays' words (lengths, h_0, ...), read through call.arrays in the step
            _ = len(block.held)
            _ = len(block.admitted)  # lane core11: described block entries' copies
            if notices_word != 0 and len(entry[].record.call_notice_texts) > 0:
                noticed = True
            return CAPI_NOTICED if noticed else CAPI_OK
        if op == MEMBER_OP_FIT and query == 0 and not entry[].record.returns_result(MEMBER_OP_FIT, 0):
            # a plain FIT given arrays: a C54 block (BatchFeed's batches) is in `call` above; any other block is the
            # fit's KEYWORD ARRAYS by name (core/member_fit_arrays.mojo, lane lack-a2's W9), refused there in Python's
            # words for a class that takes none. A classifier's y is its labels (MOJOLEARN_CLASSES_LABELS): the
            # generated adapters hand labels as given. What the fit changed is kept as mojolearn_member_fit keeps it.
            # lane behind-c-a (E1): a plain fit with no keyword and no array too (was mojolearn_member_fit's alone: the
            # same `member_state_fit`), so every adapter fits through this one entry
            # (lane w1198: `in_block`, the entries still the block's: a mixed-effects fit's lent AMT .. COV are values by now)
            if (in_block > 0 or n_keywords > 0) and not declares and not label_sets:
                if in_block > 0:
                    fit_views = _fit_arrays_views(n_arrays, array_keys, arrays, ranks, shapes, array_dtypes,
                                                  member_hands_keywords(entry[].family, entry[].record.kind), fit_keys,
                                                  block.admitted)
                    _array_one_refusal(entry, fit_keys)  # lane core10 (mechanism 6): eval_set's one pair, counted here
                if n_keywords > 0:
                    # lane nf-pa: group_id / pairs / pairs_weight / subgroup_id (lane w726: X_val, y_val,
                    # sample_weight_val too) given as keyword VALUES join the keyword arrays (they were read as
                    # "ignored" params and dropped); one compare per keyword
                    member_fit_value_arrays(entry[].record, _x_cols(call, x_dtype, cols), named.keys,
                                            named.values, fit_keys, fit_views, fit_held)
                member_fit_arrays(entry[].record, fit_keys, fit_views, call, fit_held)
            if call.y.supplied():
                # interface version 14 (lane core-labels-out W1, row 4): y as given, routed by the fit method's schema
                # inputs in core (`member_state_fit`: labels, targets, as given), one mechanism for every fit
                call.classes = _classes_word(classes_given, classes_word)  # lane core12: "__classes__" a count, else routed
            # audit runtime-decisions: X made by the core from named values (the regressors, or X's columns, or the
            # label sets' counts: lane core8) has the shape the core gave it, not the caller's NULL X's 0 x 0
            var x_made = len(exog_held) > 0 or len(x_cols_held) > 0 or label_sets
            _feature_names_before_fit(entry, feature_names, names_mode)  # lane w28-compose (one compare)
            # (lane w520-d2a: a state with `devices` is routed to the multi-device drivers inside `member_state_fit`,
            # for this plain fit and for every other fit form of this entry alike: core/member_devices.mojo)
            member_state_fit(entry, call, MEMBER_OP_FIT, call.x.rows if x_made else _x_rows(call, x_dtype, rows),
                             call.x.cols if x_made else _x_cols(call, x_dtype, cols), named.keys, named.values)
            _ = len(exog_held)  # audit runtime-decisions: read by the member through call.x / call.y during the fit
            _ = len(x_cols_held)
            _ = len(y_cols_held)
            _keep_label_source(entry, strided)  # lane doors-data D1: two compares
            _feature_names_after_fit(entry, feature_names, names_mode)
            _ = len(strided.x)  # read through call's views during the fit
            _ = len(strided.y)
            _ = len(strided.sparse)  # lane core12: a sparse X's described parts, read through call.x during the call
            _ = len(fit_views)  # read through call's views during the fit
            _ = len(fit_held.eval_x)
            _ = len(fit_held.eval_table)  # lane old-python-core r2 F8: an eval_set X given as a table
            _ = len(fit_held.groups)
            _ = len(fit_held.eval_groups)
            _ = len(fit_held.eval_subgroups)
            _ = len(fit_held.eval_y)
            _ = len(fit_held.eval_weights)
            _ = len(fit_held.pairs_weight)
            _ = len(fit_held.tables)  # the keyword tables' and keyword values' own buffers, read through `fit_views`
            _ = len(fit_held.value_ints)
            _ = len(fit_held.value_words)
            _ = len(fit_held.value_texts)
            # lane w1086a2: a Pipeline's steps' row weights, and (the merge with lane w1087) the words of the arrays its
            # steps' fits declare, read by view through the fit
            _ = fit_held.step_given.count()
            _ = len(fit_held.step_words)
            _ = len(block.ptrs)
            _ = len(block.held)
            _ = len(block.admitted)  # lane core11: described block / fit keyword arrays' copies
            _ = len(label_x_held)  # lane core8: the label sets' counts and labels, read through call.x / call.y
            _ = len(label_y_held)
            _ = len(ids_held)  # lane core-audit2: named on this return path too (AGENTS.md part 6)
            _ = len(ragged_x_held)
            _ = len(ragged_y_held)
            if result != 0 and entry[].record.named():
                # lane core-forms (B2): a fit whose schema states Python's result object (STL.fit's DecomposeResult)
                # answers it in the call's RESULT: one field per attribute, read after the fit by the core, and
                # "@result_class" (was Julia `_result_object`, R `.ml_result_object`: 1 + 2k reads after the call).
                # One method scan, only for a fit asked with a RESULT
                _result_object_answer(entry, _method_index(entry[].record, MEMBER_OP_FIT, 0), result)
            if len(block.back) > 0:
                # lane w682c / audit w682d: an INOUT array copied for its layout, written back after the last raise of
                # this fit (the result object's answer above): a failing call leaves it as it was
                member_array_block_write_back(block)
            # lane behind-c-a (E1): a fit that left warnings on the channel answers MOJOLEARN_NOTICED to a caller that
            # asked (MOJOLEARN_CALL_NOTICES), as mojolearn_member_fit answers it (was CAPI_OK: a keyword fit's
            # column-vector y warning was read only by a kind with MOJOLEARN_CAN_NOTICES). One length test otherwise
            if notices_word != 0 and len(entry[].record.call_notice_texts) > 0:
                return CAPI_NOTICED
            return CAPI_OK
        if op == MEMBER_OP_FIT and query > 0 and n_dst > 0 and not admit and not entry[].record.returns_result(
                MEMBER_OP_FIT, query):
            # lane lack-b2 W4 (lane wire-core2): a fit_output written into the caller's dsts (PLS fit_transform's
            # x_scores, and with n_dst 2 its y_scores: core/member_host_door.mojo `_fit_second_pair`), as
            # mojolearn_member_fit's fit_output with its keywords; what the fit changed is kept as that call keeps it
            call.fit_output = query
            call.dst = first
            if n_dst == 2:
                call.dsts = dsts
                call.dst_count = 2
                call.dst_ranks = dst_ranks
                call.dst_shapes = dst_shapes
                call.dst_dtypes = dst_dtypes
            if call.y.supplied():
                call.classes = _classes_word(classes_given, classes_word)  # interface version 14 (core-labels-out W1); lane core12
            var x_made = len(exog_held) > 0 or len(x_cols_held) > 0 or label_sets  # (as the fit above)
            _feature_names_before_fit(entry, feature_names, names_mode)  # lane w28-compose (one compare)
            member_state_fit(entry, call, MEMBER_OP_FIT, call.x.rows if x_made else _x_rows(call, x_dtype, rows),
                             call.x.cols if x_made else _x_cols(call, x_dtype, cols), named.keys, named.values)
            _ = len(exog_held)  # audit runtime-decisions: read by the member through call.x / call.y during the fit
            _ = len(x_cols_held)
            _ = len(y_cols_held)
            _keep_label_source(entry, strided)  # lane doors-data D1: two compares
            _feature_names_after_fit(entry, feature_names, names_mode)
            _ = len(strided.x)
            _ = len(strided.y)
            _ = len(strided.sparse)  # lane core12: a sparse X's described parts, read through call.x during the call
            if len(block.back) > 0:
                member_array_block_write_back(block)  # lane w682c: an INOUT array copied for its layout (last raise above)
            _ = len(block.ptrs)
            _ = len(block.held)
            _ = len(block.admitted)  # lane core11: described block entries' copies
            _ = len(label_x_held)  # lane core8 (as above)
            _ = len(label_y_held)
            _ = len(ids_held)  # lane core-audit2: named on this return path too (AGENTS.md part 6)
            _ = len(ragged_x_held)
            _ = len(ragged_y_held)
            if notices_word != 0 and len(entry[].record.call_notice_texts) > 0:
                return CAPI_NOTICED  # lane behind-c-a (E1): as the plain fit above, mojolearn_member_fit's answer
            return CAPI_OK
        if op == MEMBER_OP_FIT:
            # ABI 10 (audit-p3-m-trees SHARED NEED 2): a FIT method whose outputs are a RESULT (RandomTreesEmbedding's
            # fit_transform: the width is known only after the fit). The flags' query field is the method's
            # *fit_output (mojolearn_estimator_method); the fit runs with no dst and its out_blocks are copied once into
            # the result (core/member_host_door.mojo `member_host_fit_result`). What the fit changed goes into the
            # record on both paths, as mojolearn_member_fit keeps it
            if n_dst == 0 and (x_dtype & MEMBER_LAYOUT_SPARSE) != 0 and not entry[].record.returns_result(
                    MEMBER_OP_FIT, query) and _member_writes_sparse(entry[].record, query):
                # lane sparse2 W1 (contract A3.6; wired by lane integ2): a sparse X's fit output of a new structure
                # (HighlyVariableGenes.fit_transform) is the member's CSR RESULT. One test for every other fit
                # (lane thin3-core: the one core body, core/member_state_ops.mojo `member_state_fit_result`, which the
                # Mojo API's Member calls too)
                if call.y.supplied():
                    call.classes = _classes_word(classes_given, classes_word)  # lane thin4-core: routed by the core; lane core12
                var sparse_y_column = member_state_fit_result(entry, call, query, True, named.keys, named.values, kept)
                _keep_label_source(entry, strided)  # lane doors-data D1: two compares
                if sparse_y_column and notices_word != 0:  # the caller asked (MOJOLEARN_CALL_NOTICES): MOJOLEARN_NOTICED
                    noticed = True
                _feature_names_after_fit(entry, feature_names, names_mode)
            elif n_dst == 0 and not entry[].record.returns_result(MEMBER_OP_FIT, query):
                # lane fix-csmoke (round 1, 52 member cases: "<Estimator> has no fit method with fit_output N whose
                # outputs are a RESULT"; the width-after-fit refusals of OneHotEncoder, SimpleImputer, ...): a fit
                # output asked with NO dst and a RESULT is sized, allocated and kept by the core (ABI 11's rule for a
                # fit: `_fit_output_result`), TEXT labels as before (lane core-labels-out W5, row 5); it was refused.
                # (lane core10, mechanism 3: X's steps as admitted, `call.x.steps`: the flags' word for a dense X, the
                # descriptor's extents[1] for a strided rank-3 X (`_strided_in`), so a caller sends X described only)
                if call.y.supplied():
                    call.classes = _classes_word(classes_given, classes_word)  # as every other fit branch; lane core12
                var x_made_r = len(exog_held) > 0 or len(x_cols_held) > 0 or label_sets  # (as the plain fit above)
                _feature_names_before_fit(entry, feature_names, names_mode)  # lane w28-compose (one compare)
                _fit_output_result(entry, call, query, call.x.rows if x_made_r else _x_rows(call, x_dtype, rows),
                                   call.x.cols if x_made_r else _x_cols(call, x_dtype, cols), call.x.steps, named, kept,
                                   strided.keeps)
                _keep_label_source(entry, strided)  # lane doors-data D1: as every other fit branch
                if notices_word != 0 and len(entry[].record.call_notice_texts) > 0:
                    noticed = True  # the caller asked (MOJOLEARN_CALL_NOTICES): a column-vector y's warning
                _feature_names_after_fit(entry, feature_names, names_mode)
            else:
                # (a FIT method whose outputs are a RESULT: `member_state_fit_result`, the one core body)
                # lane old-python-core r3 MY: y's rank and the column-vector y (ravel + DataConversionWarning), the
                # steps `member_state_fit` takes for every other fit; lane thin3-core: the one core body
                # (core/member_state_ops.mojo `member_state_fit_result`, which the Mojo API's Member calls too)
                if call.y.supplied():
                    call.classes = _classes_word(classes_given, classes_word)  # lane thin4-core: routed by the core; lane core12
                _feature_names_before_fit(entry, feature_names, names_mode)  # lane w28-compose (one compare)
                var y_column = member_state_fit_result(entry, call, query, False, named.keys, named.values, kept,
                                                       strided.keeps)
                if y_column and notices_word != 0:  # the caller asked (MOJOLEARN_CALL_NOTICES): MOJOLEARN_NOTICED
                    noticed = True
                if not member_host_fit_on_twin(entry[].plan, query):  # (lane w707a) a twin's fit is not this state's
                    _keep_label_source(entry, strided)  # lane doors-data D1: two compares
                    _feature_names_after_fit(entry, feature_names, names_mode)
        elif admit or makes_state:
            # interface version 13 (lane wire-core): an admit method (its outputs written by the member into the dst
            # block and the RESULT list) or a method that makes a state (minted below): never sized by the core
            if query > 0:
                call.flags = MEMBER_FAMILY_QUERY
                call.block = query - 1
            member_host_call(plan, entry[].record, op, call, named.keys, named.values, second, kept)
            if plan.family == MEMBER_FAMILY_NN_SCHEDULE and query == SCHEDULE_Q_LOAD_STATE_DICT + 1:
                member_state_schedule_loaded(entry)  # lane w800: its parameters say the loaded settings
        elif n_dst == 0 and result != 0 and op != SCHEMA_OP_NAMES:
            # ABI 11 (decision (m); audit-a3-rust SHARED NEED 4): NO OUTPUT BUFFERS AND A RESULT ASKED: every output of
            # the method (several, keyword-sized, X-less) sized and allocated by the core and kept under its output
            # names (core/member_host_door.mojo `member_host_call_result`; a RESULT / SCORE / scalar method answers as
            # member_host_call does). One compare for every other call
            if query > 0:
                call.flags = MEMBER_FAMILY_QUERY
                call.block = query - 1
            # lane w520-d2 (NO_DUPLICATES P1; resolved once by lane w520-d2a): a state with `devices`: the core sizes the
            # outputs as for every call, then the drivers run this call into them (core/member_devices.mojo). One
            # length compare otherwise
            if len(entry[].record.devices) > 0:
                member_host_call_result(plan, entry[].record, op, call, named.keys, named.values, kept, True,
                                        Int(entry))
            else:
                member_host_call_result(plan, entry[].record, op, call, named.keys, named.values, kept, True, 0,
                                        strided.keeps)
        elif op == SCHEMA_OP_NAMES and seam_meta_names_serves(plan):
            # lane w28-compose: get_feature_names_out of a Pipeline / FeatureUnion / ColumnTransformer: each entry's
            # names asked of the entry (core/seam_meta.mojo -> ensemble/meta_names_run.mojo). Two compares for every
            # other NAMES call, none for any other call
            kept.append(seam_meta_names_out(plan, entry[].record, entry[].state, named.keys, named.values))
        else:
            if query > 0:
                call.flags = MEMBER_FAMILY_QUERY
                call.block = query - 1
            var list_sizes = List[Int]()
            if n_dst > 0:
                # lane thin2-core (item 3): a dst call of a list-form fit of SEVERAL outputs with one dst per output is
                # the list form written in place (any other count refused in the core's words); a one-output fit, and
                # every other method, the plain call. One compare for every other operation
                list_sizes = member_host_list_dst_sizes(plan, entry[].record, entry[].state, op,
                                                        query - 1 if query > 0 else -1, n_dst)
            if len(list_sizes) > 0:
                var list_dsts = List[MemberMatrix](capacity=n_dst)
                for k in range(n_dst):  # small-loop(the fit's outputs: one dst each)
                    list_dsts.append(_member_dst(k, dsts, dst_ranks, dst_shapes, dst_dtypes))
                member_host_call_list_dsts(plan, entry[].record, op, call, named.keys, named.values, list_sizes,
                                           list_dsts)
            else:
                if check_dst and kept_word == 0:
                    # lane behind-c-a (E1): the caller's MOJOLEARN_CALL_CHECK_DST, as mojolearn_member_call takes it (was
                    # each adapter's own extent check of its `*_into` dst). One Bool test for every other call
                    # lane w27-core (wave27-core-causes-w27-python 1): the ADMITTED X's steps (a strided rank-3 X's
                    # second extent, `_strided_in`), as the kept-form check above reads them; the flags' word is 0 for a
                    # described X (Xdawn.transform's csp_space width was refused)
                    _ = _dst_extents_refuse(entry, op, query - 1 if query > 0 else -1, call.x.steps, call,
                                            n_keywords > 0)
                # lane w520-d2 (NO_DUPLICATES P1; resolved once by lane w520-d2a): a state with `devices`: the drivers
                # run this call into the caller's dsts (core/member_devices.mojo). One length compare otherwise
                if len(entry[].record.devices) > 0:
                    member_devices_call(entry, op, call, named.keys, named.values, second, Int(MutPointer(to=kept)),
                                        x_inout, False)
                else:
                    member_host_call(plan, entry[].record, op, call, named.keys, named.values, second, kept, x_inout)
        # (lane w682c's write-back of the block's INOUT arrays copied for their layout: audit w682d moved it to the two
        # returns below, after the outputs are finished and the RESULT minted, so a call refused while its outputs are
        # finished leaves the caller's arrays as they were)
        _ = len(block.ptrs)  # the block's own words (a cast, a reordered list) are read through call's words
        _ = len(block.held)
        _ = len(block.admitted)  # lane core11: described block entries' copies
        _ = len(label_x_held)  # lane core8: the label sets, read through call.x / call.y by the member call above
        _ = len(label_y_held)
        _ = len(strided.x)  # interface version 14: the strided copies and the reordered X, read through call's views
        _ = len(strided.y)
        _ = len(strided.sparse)  # lane core12: a sparse X's described parts, read through call.x during the call
        _ = len(strided.weights)
        _ = len(strided.weights_fill)  # lane doors-meta D6: a 0-d sample_weight's filled rows (AGENTS.md part 6)
        _ = len(strided.lent)  # lane w887: the slot of an X lent on the device, read by the member call above
        _ = len(names_held)
        _ = len(ids_held)  # lane core10 (item 4): the cast ids, read through call.x
        _ = len(exog_held)  # lane runtime-decisions: the named regressors' float32 words, read through call.x
        _ = len(x_cols_held)  # audit runtime-decisions: the stacked columns, read through call.x / call.y
        _ = len(y_cols_held)
        _ = len(ragged_x_held)  # lane thin3-core (row 31): the joined ragged X and its lengths, read through call.x / y
        _ = len(ragged_y_held)
        # lane old-python-core r2 F9: a complex t's ComplexWarning (ProphetForecaster.predict; a fit's is
        # member_state_fit's). Two compares for every other call
        if (op != MEMBER_OP_FIT and member_state_complex_notices(entry, x_dtype if x != 0 else -1, -1)
                and notices_word != 0):
            noticed = True
        if entry[].index_base != 0 and entry[].record.named() and not call.positions_off:
            # lane wiring-core (no adapter shifts an index): the state's index base added once to the outputs the
            # schema marks "positions" (kneighbors' indices, a tree's apply leaves); one compare for a 0-based state.
            # Lane w680 (T11): not when the member answered them as values this call (MemberCall.positions_off:
            # RandomStream.permutation of an array, whose answer is the array's entries); one Bool test more, only
            # on a 1-based state's call
            _outputs_add_base(entry, op, method_query, call.dst, second, kept)
        if makes_state:
            # the made states minted (one mint, their holds), written (family, handle) into their dsts or the RESULT
            _state_outputs(entry, state, op, method_query, call, named.keys, named.values, n_dst, dsts, kept)
        if value != 0:
            # SCORE's value: the one float64 NaN word (core/nan_canon.mojo; one compare)
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=value)[] = nan_canon_value_f64(call.value)
        if len(kept) == 0:
            if len(block.back) > 0:
                # lane w682c (THE WRITE-BACK, core/member_array_block.mojo): each INOUT array of the block the core
                # copied for its layout (an optimizer's column-major or strided params / grads) written back into the
                # caller's memory once the call can no longer be refused (audit w682d). One length test otherwise
                member_array_block_write_back(block)
            return CAPI_NOTICED if noticed else CAPI_OK
        if x_form != 0 and op != MEMBER_OP_FIT:
            # lane thin4-core (D1 a): the answer in X's terms (a scalar for one value of a vector X, X's shape for an
            # elementwise x_lead_rows / x_any_rank answer); one compare for every other RESULT call
            _x_answer_result(kept, x, x_form)
        var single_form = RESULT_ANSWER_VALUE
        if result != 0 and len(entry[].record.grid_keys) > 0 and entry[].record.named():
            # lane core-forms (B3): a ParameterGrid / ParameterSampler candidate answered as its VALUES (the method's
            # SchemaMethod.grid_candidates), never its positions. One length test for every other state
            ref grid_e = schema_estimator_ref(entry[].record.index)[]
            ref grid_m = grid_e.methods[_method_index(entry[].record, op, method_query)]
            if grid_m.grid_candidates != 0:
                kept = _grid_candidate_values(entry, kept, grid_m.grid_candidates == _GRID_CANDIDATES_LIST)
                single_form = RESULT_ANSWER_FIELDS  # (the parameters' names, not the method's outputs: no output order to keep)
        if result != 0 and len(kept) > 1 and single_form == RESULT_ANSWER_VALUE:
            _result_in_output_order(entry, op, method_query, kept)  # lane core8 (g2b J6)
        # the method's data-sized outputs, copied once by the core into the one result store (spec 9.1 D9)
        var handle = result_mint(-1, kept^, single_form)
        if result != 0:
            _put(result, handle)
        else:
            result_release(handle)  # the caller asked for no result: nothing kept
        if len(block.back) > 0:
            member_array_block_write_back(block)  # lane w682c / audit w682d: after the RESULT's mint (as above)
        return CAPI_NOTICED if noticed else CAPI_OK
    except error:
        # (lane w662: lane w98-optim-schedule's set_lr_schedule device rule removed with the optimizers' lr_schedule)
        return _refused(String(error))


#| int64_t mojolearn_member_outputs(int64_t family, int64_t state, int64_t op, int64_t flags, int64_t rows,
#|                                  int64_t features, int64_t targets, int64_t *out_rows, int64_t *out_cols,
#|                                  int64_t *out_dtype);
@export
def mojolearn_member_outputs(family: Int, state: Int, op: Int, flags: Int, rows: Int, features: Int, targets: Int,
                             out_rows: Int, out_cols: Int, out_dtype: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_outputs_locked(family, state, op, flags, rows, features, targets, out_rows, out_cols, out_dtype,
                                    lock)
    lock.give()
    return _of_state(rc, state, op, flags & CAPI_QUERY_MASK)


def _member_outputs_locked(family: Int, state: Int, op: Int, flags: Int, rows: Int, features: Int, targets: Int,
                           out_rows: Int, out_cols: Int, out_dtype: Int, mut lock: ProcessLockHold) -> Int:
    """THE SIZING CALL OF THE TWO-CALL PROTOCOL (ABI 9 amended, lane P3-W1B: `flags`, `rows` and *out_rows added):
    the output of `op` with the coming call's `flags` (its query + 1 and X's steps, as mojolearn_member_call takes
    them) for `rows` x `features` X and `targets` y columns: *out_rows, *out_cols, *out_dtype (core/member_host_door.mojo
    `member_host_outputs_sized`). A FIT OUTPUT's ask (fit_transform / fit_predict) carries MOJOLEARN_SIZE_FIT_OUTPUT in
    flags (ABI 10, decision (e)): it is answered from the constructor settings and the given rows / features whether
    the state is fitted or not (a refit on new X never answers from the last fit; core/member_host_door.mojo
    `member_host_fit_outputs_sized`)."""
    if out_cols == 0:
        return _arguments("mojolearn_member_outputs: out_cols is NULL")
    if state == 0:
        return _arguments("mojolearn_member_outputs: state is 0 (ask a state made by mojolearn_member_new)")
    if rows < 0 or features < 0 or targets < 0:
        return _arguments("mojolearn_member_outputs: rows, features and targets are counts >= 0, got " + String(rows)
            + ", " + String(features) + ", " + String(targets))
    # ABI 10 (decision (e)): MOJOLEARN_SIZE_FIT_OUTPUT marks a FIT OUTPUT's ask (fit_transform / fit_predict); the
    # rest of the word is the call's fields, as before
    var fit_ask = flags >= 0 and (flags & CAPI_SIZE_FIT_OUTPUT) != 0
    var fields = flags - CAPI_SIZE_FIT_OUTPUT if fit_ask else flags
    if fields >= 0:
        fields &= ~CAPI_CALL_NOTICES & ~CAPI_CALL_KEEP_FORM
    var query = fields & CAPI_QUERY_MASK
    var steps = fields >> CAPI_X_STEPS_SHIFT
    if fields < 0 or steps > CAPI_X_STEPS_MAX:
        return _arguments("mojolearn_member_outputs: flags is a method's query + 1 (0 none, at most "
            + String(CAPI_QUERY_MASK) + ") plus MOJOLEARN_X_STEPS(t) for X of rank 3, plus MOJOLEARN_SIZE_FIT_OUTPUT "
            + "for a fit output, got " + String(flags))
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's sizing (one compare)
            return column_call10(_fwd(_FW_OUTPUTS, "mojolearn_member_outputs", entry[].library), family, state, op, flags, rows,
                                 features, targets, out_rows, out_cols, out_dtype)
        _state_hold(entry, state, lock)
        if fit_ask:
            # a fit output is sized from the constructor settings and THIS input, fitted or not (a refit on wider X
            # never answers from the last fit): core/member_host_door.mojo `member_host_fit_outputs_sized`
            var sized = member_host_fit_outputs_sized(entry[].plan, entry[].record, entry[].state, op, rows,
                                                      features, targets, steps)
            _put_or_skip(out_rows, sized[0])
            _put(out_cols, sized[1])
            _put_or_skip(out_dtype, sized[2])
            return CAPI_OK
        # the member's answer; a classifier fitted on labels answers PREDICT in the labels' dtype (ABI 6; TEXT labels:
        # the class index); a query by its schema method's size rule (X's steps are validated as the call validates
        # them; `features` is the caller's per-step width, as the member's OUTPUTS reads it)
        # lane w17-core: X's steps reach the sizing, as mojolearn_member_output_form passes them (they were read from
        # flags and dropped: c.log 'restore Xdawn: the width of transform_into='csp_space' is n_components x the times
        # of X' for a rank-3 X whose call takes the same flags)
        var answer = member_host_outputs_sized(entry[].plan, entry[].record, entry[].state, op, query - 1, rows,
                                               features, targets, steps)
        _put_or_skip(out_rows, answer[0])
        _put(out_cols, answer[1])
        _put_or_skip(out_dtype, answer[2])
        if (flags & CAPI_CALL_KEEP_FORM) != 0 and out_dtype != 0:
            var check = 0
            if (query == 0 and targets == 1 and _plain_kept_op(op) and answer[0] > 0 and answer[1] > 0
                    and answer[2] >= 0 and answer[2] < 256 and not entry[].record.admits(op, -1)
                    and not entry[].record.makes_state(op, -1) and member_host_list_attribute(entry[].record, op, -1) < 0):
                check = CAPI_CALL_CHECK_DST | CAPI_CALL_KEEP_FORM | (answer[2] << _KEPT_DTYPE_SHIFT)
            _put(out_dtype + 8, check)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_member_output_form(int64_t family, int64_t state, int64_t op, int64_t flags, int64_t rows,
#|                                      int64_t features, int64_t targets, int64_t y_dtype, int64_t *form);
@export
def mojolearn_member_output_form(family: Int, state: Int, op: Int, flags: Int, rows: Int, features: Int, targets: Int,
                                 y_dtype: Int, form: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_output_form_locked(family, state, op, flags, rows, features, targets, y_dtype, form, lock)
    lock.give()
    return _of_state(rc, state, op, flags & CAPI_QUERY_MASK)


def _member_output_form_locked(family: Int, state: Int, op: Int, flags: Int, rows: Int, features: Int, targets: Int,
                               y_dtype: Int, form: Int, mut lock: ProcessLockHold) -> Int:
    """THE PRESENTED FORM of an output (interface version 14, lane core-labels-out W2, rows 5 and 7;
    core/member_present_entry.mojo `member_present_output`): asked as mojolearn_member_outputs (op, flags, rows,
    features, targets) plus the coming y's dtype word for a fit-output ask; form[8] = rows, cols, dtype, rank, extent0,
    extent1, extent2, call form (MOJOLEARN_CALL_FORM_DST / _RESULT). Once per sizing call."""
    if form == 0:
        return _arguments("mojolearn_member_output_form: form is NULL")
    if state == 0:
        return _arguments("mojolearn_member_output_form: state is 0 (ask a state made by name)")
    if rows < 0 or features < _CAPI_FEATURES_VECTOR or targets < 0:
        return _arguments("mojolearn_member_output_form: rows, features and targets are counts >= 0 (features "
            + "MOJOLEARN_FEATURES_VECTOR for a rank-1 X), got " + String(rows) + ", " + String(features) + ", "
            + String(targets))
    var fit_ask = flags >= 0 and (flags & CAPI_SIZE_FIT_OUTPUT) != 0
    var fields = flags - CAPI_SIZE_FIT_OUTPUT if fit_ask else flags
    if fields >= 0:
        fields &= ~CAPI_CALL_NOTICES & ~CAPI_CALL_KEEP_FORM
    var steps = fields >> CAPI_X_STEPS_SHIFT
    if fields < 0 or steps > CAPI_X_STEPS_MAX:
        return _arguments("mojolearn_member_output_form: flags is a method's query + 1 plus MOJOLEARN_X_STEPS(t), plus "
            + "MOJOLEARN_SIZE_FIT_OUTPUT for a fit output, got " + String(flags))
    if fit_ask and y_dtype >= 0 and (y_dtype & TABLE_X) != 0:
        # lane caps2-core: a table y's word holds no dtype (its low byte 0 read as float32 labels): the caller asks
        # mojolearn_member_y_word first. One compare for every other sizing call (form_x comes through here too)
        return _arguments("mojolearn_member_output_form: y_dtype is a table's (MOJOLEARN_X_TABLE); pass the word "
            + "mojolearn_member_y_word answers for that y")
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's form (one compare)
            return column_call9(_fwd(_FW_OUTPUT_FORM, "mojolearn_member_output_form", entry[].library), family, state, op, flags, rows,
                                features, targets, y_dtype, form)
        _state_hold(entry, state, lock)
        var x_rows = rows
        var x_features = features
        if features == _CAPI_FEATURES_VECTOR:
            # lane thin3-core (thin3-g2 NEEDS 5, rows 23 / 29): a RANK-1 X of `rows` values, its form the method's
            # (SchemaMethod.x_vector: one row (1, d) or one column (n, 1)), so no adapter needs a sizing word of its
            # own; a method that states none refuses it in words. One compare for every other sizing call
            var m = _method_index(entry[].record, op, (fields & CAPI_QUERY_MASK) - 1) if entry[].record.named() else -1
            var form_of = schema_estimator_ref(entry[].record.index)[].methods[m].x_vector if m >= 0 else 0
            if form_of == METHOD_X_VECTOR_ROW:
                x_rows = 1
                x_features = rows
            elif form_of == METHOD_X_VECTOR_COLUMN or form_of == METHOD_X_ANY_RANK:
                x_features = 1  # (lane thin4-core: an x_lead_rows method takes no vector)
            else:
                return _arguments("mojolearn_member_output_form: this method takes no rank-1 X (give rows x features)")
        if not fit_ask:
            # w2-core-b: a method the state's settings leave out (available_when) or the C path does not serve, refused
            # in the call's own words before the sizing reads the member (one length test for every other state)
            member_host_pending_refuse(entry[].record, op, (fields & CAPI_QUERY_MASK) - 1)
        # lane wire6 (audit-move-a W4; CARE: the Python runtime asks this on every predict): the eight int64 words
        # written straight into the caller's form (core/member_present_entry.mojo `member_present_output_into`): no
        # answer list, no copy
        member_present_output_into(entry[].plan, entry[].record, entry[].state, op, (fields & CAPI_QUERY_MASK) - 1,
                                   fit_ask, steps, x_rows, x_features, targets, y_dtype, form)
        if ((flags & CAPI_CALL_KEEP_FORM) != 0 and not fit_ask and (fields & CAPI_QUERY_MASK) == 0
                and _plain_kept_op(op) and not entry[].record.admits(op, -1)
                and not entry[].record.makes_state(op, -1)):
            var f = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=form)
            var word = _kept_form_word(f)
            if word != 0:
                f[unsafe_offset=7] = Int64(-word)  # call_form transfers this private tag to its unused final extent
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 15 (lane caps2-core, same bump): THE y DTYPE WORD OF A TABLE y. A fit-output form (MOJOLEARN_SIZE_FIT_OUTPUT)
#|  * reads the coming y's dtype word for the labels' dtype; a y given as a table of Arrow number columns
#|  * (MOJOLEARN_X_TABLE in y_dtype) holds no dtype in its word. Ask this first with the same y and y_dtype: *word is the
#|  * y dtype word the fit will keep (the columns' own label dtype where a classifier keeps it, bool / int8 / int16 /
#|  * uint8 .. uint64 / float16, else float64, float32 or int64 as the core writes the table; MOJOLEARN_LAYOUT_Y_MATRIX
#|  * for several columns), read from the table's piece words and Arrow formats only. Any other y_dtype is answered as
#|  * given. The two form entries refuse a fit-output ask whose y_dtype still carries MOJOLEARN_X_TABLE. */
#| int64_t mojolearn_member_y_word(const void *y, int64_t y_dtype, int64_t *word);
@export
def mojolearn_member_y_word(y: Int, y_dtype: Int, word: Int) abi("C") -> Int:
    """THE y DTYPE WORD OF A TABLE y (lane caps2-core; caps2-adapt's finding: a fit-output form read the
    MOJOLEARN_X_TABLE word's low byte, 0, as float32 labels): `*word` the y dtype word the coming fit keeps for the table
    at `y` (core/arrow_table_plan.mojo `table_label_word`: the pieces' words and Arrow formats only, the same rule as
    `_strided_in`'s table y), any other `y_dtype` as given. Once per sizing of a fit given such a y; no lock (reads the
    caller's words only)."""
    if word == 0:
        return _arguments("mojolearn_member_y_word: word is NULL")
    var answer = y_dtype
    if y != 0 and y_dtype >= 0 and (y_dtype & TABLE_X) != 0:
        try:
            answer = table_label_word(y, ADMIT_ACCEPT_CORE_REALS)
        except error:
            return _refused(String(error))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=word)[] = Int64(answer)
    return CAPI_OK


#: lane thin3-core: capi/mojolearn_core.h MOJOLEARN_FEATURES_VECTOR, the `features` word of a sizing call for a RANK-1 X
comptime _CAPI_FEATURES_VECTOR = -1
# (lane thin5-core: `_CAPI_OUTPUT_FORM_X_WORDS` moved to capi/capi_abi.mojo as CAPI_X_FORM_WORDS, the header's
# MOJOLEARN_X_FORM_WORDS mirror, so the header check ties the two)


#| int64_t mojolearn_member_output_form_x(int64_t family, int64_t state, int64_t op, int64_t flags, const void *x,
#|                                        int64_t x_dtype, int64_t targets, int64_t y_dtype, int64_t *form);
@export
def mojolearn_member_output_form_x(family: Int, state: Int, op: Int, flags: Int, x: Int, x_dtype: Int, targets: Int,
                                   y_dtype: Int, form: Int) abi("C") -> Int:
    # lane w687: a DLPack X sized as the call reads it
    var given = _CallArrays(x, x_dtype, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, sizing=True)
    if given.refusal.byte_length() > 0:
        return _refused(given.refusal.copy())
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_output_form_x_locked(family, state, op, flags, given.x.data, given.x.word, targets, y_dtype, form,
                                          lock)
    lock.give()
    _ = given.kept()
    return _of_state(rc, state, op, flags & CAPI_QUERY_MASK)


def _member_output_form_x_locked(family: Int, state: Int, op: Int, flags: Int, x: Int, x_dtype: Int, targets: Int,
                                 y_dtype: Int, form: Int, mut lock: ProcessLockHold) -> Int:
    """THE PRESENTED FORM GIVEN X AS THE CALL TAKES IT (lane thin4-core, D1 a; ABI 15, unreleased: added beside
    mojolearn_member_output_form, which is unchanged for every caller that does not pass X's descriptor): `x` the
    strided descriptor (MOJOLEARN_LAYOUT_STRIDED in x_dtype) of the X the coming call passes, of ANY rank. The core
    sizes the output as that call takes X (the method's x form: x_vector_row / _column, x_lead_rows, x_any_rank; a
    rank-3 X of a steps method its (n, t * f)) and answers form[17]: words 0 .. 7 as mojolearn_member_output_form
    (rows x cols is what the member writes), word 8 the ANSWER's rank in X's terms (0 .. 8: a scalar for one value of a
    vector X, X's own shape for an elementwise x_lead_rows / x_any_rank answer, else word 3), words 9 .. 16 its extents.
    The caller allocates its dst at words 8 .. 16 (the same C-order bytes as rows x cols): no adapter reshapes an answer
    or an X. Once per sizing call (a few descriptor words read)."""
    comptime assert CAPI_X_FORM_WORDS == 9 + 8, "form_x: words 0 .. 7, the rank at 8, eight extents at 9 .. 16"
    if form == 0 or x == 0:
        return _arguments("mojolearn_member_output_form_x: form and x must not be NULL")
    if (x_dtype & ADMIT_LAYOUT_STRIDED) == 0:
        return _arguments("mojolearn_member_output_form_x: x is a mojolearn_strided descriptor "
            + "(MOJOLEARN_LAYOUT_STRIDED in x_dtype)")
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x)
    var xr = Int(w[unsafe_offset=2])
    if xr < 0 or xr > 8:
        return _arguments("mojolearn_member_output_form_x: X's rank is 0 .. 8, got " + String(xr))
    try:
        var fit_ask = flags >= 0 and (flags & CAPI_SIZE_FIT_OUTPUT) != 0
        var fields = flags - CAPI_SIZE_FIT_OUTPUT if fit_ask else flags
        if fields < 0:
            return _arguments("mojolearn_member_output_form_x: flags is a method's query + 1, got " + String(flags))
        fields &= ~CAPI_CALL_NOTICES & ~CAPI_CALL_KEEP_FORM
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's form (one compare)
            return column_call9(_fwd(_FW_OUTPUT_FORM_X, "mojolearn_member_output_form_x", entry[].library), family, state, op, flags, x,
                                x_dtype, targets, y_dtype, form)
        _state_hold(entry, state, lock)
        var query = (fields & CAPI_QUERY_MASK)
        var x_vector = _x_vector(entry, MEMBER_OP_FIT if fit_ask else op,
                                 query if fit_ask else (query - 1 if query > 0 else -1), x, x_dtype)
        var rows = Int(w[unsafe_offset=6]) if xr >= 1 else 1
        var cols = 1
        for a in range(1, xr):  # small-loop(X's axes past the first)
            cols *= Int(w[unsafe_offset=6 + a])
        if xr == 3 and x_vector == 0:
            fields |= Int(w[unsafe_offset=7]) << CAPI_X_STEPS_SHIFT  # a rank-3 X of a steps method: its t (MOJOLEARN_X_STEPS)
        elif (xr == 4 or xr == 3) and x_vector == METHOD_X_IMAGES:
            # lane thin8-g3 (via core9): a CNN's (n, c, h, w) images, sized as `_strided_in` admits them: rows n, cols
            # c * h * w (above); lane core11: rank 3 too, which `_x_admit_ranks` admits for images (was refused here only)
            pass
        elif xr == 1 and x_vector == 0 and (entry[].record.mask & MEMBER_X_AS_GIVEN) != 0:
            pass  # lane core11 (py-thin R2): an X taken as given of rank 1 is one column, rows n, cols 1 (above)
        elif xr != 2 and not _x_form_rows(x, x_vector, rows, cols) and x_vector < METHOD_X_FIELD2:
            # (w2-core-b: a FIELD-FORM method given an X of fewer axes than one field keeps the plain rows x cols, as
            # METHOD_X_FIELD2's note says (the member reads it, `batch_of`, or refuses it in its own TypeError words,
            # as the dense C call meets it): was this entry's C-interface words, "takes no X of rank 3", for
            # RealVectorSHT's refusal case)
            # lane core11 (py-thin's sizing item): every adapter call given X sizes here FIRST, so a refused rank answers
            # the ADMISSION's words (a 1-D X to predict: scikit-learn's reshape hint), the same text `_strided_in` would
            # raise for the call, never a C-interface message. One call, refusal path only
            var ranks = _x_admit_ranks(x_vector, (entry[].record.mask & MEMBER_X_AS_GIVEN) != 0)
            if ((ranks >> xr) & 1) == 0:
                return _refused(admission_rank_text("X", xr, ranks))
            return _arguments("mojolearn_member_output_form_x: this method takes no X of rank " + String(xr))
        var form_flags = fields | (flags & CAPI_CALL_KEEP_FORM) | (CAPI_SIZE_FIT_OUTPUT if fit_ask else 0)
        var rc = mojolearn_member_output_form(family, state, op, form_flags,
                                              rows, cols, targets, y_dtype, form)
        if rc != CAPI_OK:
            return rc
        var f = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=form)
        var rank = Int(f[unsafe_offset=3])
        for a in range(8):  # small-loop(the answer's eight extent words)
            f[unsafe_offset=9 + a] = f[unsafe_offset=4 + a] if a < 3 else Int64(0)
        var out_cols = Int(f[unsafe_offset=1])
        var count = Int(f[unsafe_offset=0]) * (out_cols if out_cols > 0 else 1) if out_cols >= 0 else -1
        var call_form = Int(f[unsafe_offset=7])
        if call_form <= 0 or call_form == PRESENT_CALL_KEYWORDS:
            # MOJOLEARN_CALL_FORM_DST (and the dst of a call without keywords): only a dst is laid out at the answer's
            # extents
            _x_answer_extents(x, x_vector, count, rank, f.unsafe_offset(9))
        f[unsafe_offset=8] = Int64(rank)
        if (call_form <= 0 or call_form == PRESENT_CALL_KEYWORDS) and not fit_ask:
            # audit of lane fix-round2b: a field-form method's dst (the spherical transforms) laid out as the RESULT
            # call lays its answer out (`_x_field_answer`): X's leading axes, then one field's extents. Once per sizing
            # call of such a method (one metadata read of the member's field block); two compares for any other method
            # (`_x_field_axes`). w2-core-b: every dst form, not only KEYWORDS: a KEPT form (MOJOLEARN_CALL_KEEP_FORM, its
            # call_form the negative kept tag: the Python and Lean runtimes ask it) answered the plain rank-2 (2, 72) of
            # RealSHT where the RESULT call answers (2, 8, 9); the laid-out form is then never kept (`_member_call_form`
            # keeps a form only when its X terms equal its plain words), so the call checks no stale dst against it
            _x_field_form_extents(entry, op, query - 1 if query > 0 else -1, x, x_vector, f)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 15 (lane behind-c-a, E2; unreleased, so added in the same bump): THE FORM OF THE COMING CALL, ASKED WITH THE
#|  * CALL'S OWN ARGUMENTS. op, flags, x, rows, cols, x_dtype, y, y_rows, y_cols and y_dtype exactly as the coming
#|  * mojolearn_member_call_named passes them (x a strided, table, sparse or text descriptor or a dense array; flags with its
#|  * query field; MOJOLEARN_CALL_NOTICES and MOJOLEARN_CALL_CHECK_DST ignored), and n_keywords, the keyword count that call
#|  * passes. form[MOJOLEARN_X_FORM_WORDS] as mojolearn_member_output_form_x (words 0 .. 7 mojolearn_member_output_form's,
#|  * word 8 the answer's rank in X's terms, 9 .. 16 its extents; for an X that is no strided descriptor, word 3 and its
#|  * three extents). The core makes the call's sizing ask itself: op MOJOLEARN_OP_FIT with a query field q (a fit output)
#|  * is q's fit-output ask (MOJOLEARN_SIZE_FIT_OUTPUT), a FIT without one and a PARTIAL_FIT answer nothing to size and are
#|  * refused in words; a strided X is read as the call reads it; a TABLE y's word is the one its fit keeps (the
#|  * mojolearn_member_y_word rule: no second call), a strided y's element word beside MOJOLEARN_LAYOUT_STRIDED,
#|  * MOJOLEARN_LAYOUT_Y_MATRIX as y_dtype carries it, y's columns the targets; X NULL with y given is sized by y's rows;
#|  * MOJOLEARN_CALL_FORM_KEYWORDS asked with n_keywords > 0 answers MOJOLEARN_CALL_FORM_RESULT. Then: allocate the dst at
#|  * words 8 .. 16 in dtype form[2] and call (MOJOLEARN_CALL_FORM_DST), or call with n_dst 0 and result
#|  * (MOJOLEARN_CALL_FORM_RESULT), or ask mojolearn_member_list_counts (MOJOLEARN_CALL_FORM_LIST). One call (it replaces
#|  * mojolearn_member_output_form / _output_form_x and, for a table y, mojolearn_member_y_word, which stay for C callers).
#|  * Lane core-forms (B2, same bump): a FIT without a fit output whose schema states Python's RESULT OBJECT (STL.fit's
#|  * DecomposeResult; the manifest's "result_object") answers MOJOLEARN_CALL_FORM_RESULT (every other word 0): call
#|  * mojolearn_member_call_named with a result; its RESULT holds one field per result_object attribute (by its Python
#|  * name, each as mojolearn_estimator_present writes it) and "@result_class" (TEXT rank 0, the Python class). Any other
#|  * FIT without a fit output is refused as before. */
#| int64_t mojolearn_member_call_form(int64_t family, int64_t state, int64_t op, int64_t flags, const void *x,
#|                                    int64_t rows, int64_t cols, int64_t x_dtype, const void *y, int64_t y_rows,
#|                                    int64_t y_cols, int64_t y_dtype, int64_t n_keywords, int64_t *form);
@export
def mojolearn_member_call_form(family: Int, state: Int, op: Int, flags: Int, x: Int, rows: Int, cols: Int,
                               x_dtype: Int, y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, n_keywords: Int,
                               form: Int) abi("C") -> Int:
    """THE FORM OF THE COMING CALL, ASKED WITH THE CALL'S OWN ARGUMENTS (lane behind-c-a, E2;
    ~/mojolearn-evidence/briefs-20261210/behind-c-CORE-ENTRIES.md). op, flags, x, rows, cols, x_dtype, y, y_rows, y_cols
    and y_dtype exactly as the coming mojolearn_member_call_named passes them, and the keyword count it passes; form[17]
    as mojolearn_member_output_form_x (words 0 .. 7 mojolearn_member_output_form's, 8 the answer's rank in X's terms,
    9 .. 16 its extents; for an X that is no strided descriptor, word 3 and its three extents). The translation of a call
    into its sizing ask, which every adapter made itself (Rust `output_form` / `fit_output_form`, Go `presentedForm`,
    C++ `form_of`, Julia, R, MATLAB, Lean, Python), made once here:
    - op FIT with a query field q (a fit output) is q's fit-output ask (MOJOLEARN_SIZE_FIT_OUTPUT); a FIT without one and
      a PARTIAL_FIT answer nothing to size (refused in words);
    - a strided X (MOJOLEARN_LAYOUT_STRIDED) is asked as the call reads it (mojolearn_member_output_form_x), any other
      X by its rows and columns;
    - a TABLE y's word is the one its fit keeps (mojolearn_member_y_word's rule, no second call); a strided y's element
      word beside MOJOLEARN_LAYOUT_STRIDED; MOJOLEARN_LAYOUT_Y_MATRIX as the y word carries it; y's columns are the
      targets; X NULL with y given: y's rows (a method without X sized by y, as the label transformers' fits);
    - MOJOLEARN_CALL_FORM_KEYWORDS asked by a call with keywords (n_keywords > 0) answers MOJOLEARN_CALL_FORM_RESULT.
    One call, as the ask it replaces (two for a table y before). Locks: the two form entries' own."""
    return _member_call_form(family, state, op, flags, x, rows, cols, x_dtype, x != 0, y, y_rows, y_cols, y_dtype,
                             y != 0, n_keywords, form)


def _member_call_form(family: Int, state: Int, op: Int, flags: Int, x: Int, rows: Int, cols: Int, x_dtype: Int,
                      x_given: Bool, y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, y_in: Bool, n_keywords: Int,
                      form: Int) -> Int:
    """Lane w687 (ABI 17): the sizing ask of a call whose X or y is a DLPack tensor (MOJOLEARN_LAYOUT_DLPACK) sizes it
    as the call will read it: lowered here, as the call's entry lowers it (`_CallArrays`), then `_member_call_form_body`.
    Two compares for any other X and y."""
    var given = _CallArrays(x, x_dtype, y, y_dtype, 0, 0, 0, 0, 0, 0, 0, 0, sizing=True)
    if given.refusal.byte_length() > 0:
        return _refused(given.refusal.copy())
    var rc = _member_call_form_body(family, state, op, flags, given.x.data, rows, cols, given.x.word, x_given,
                                    given.y.data, y_rows, y_cols, given.y.word, y_in, n_keywords, form)
    if given.there and rc == CAPI_OK:
        # lane w1452: the answer of a call given a device tensor is read from the RESULT, never written into a host buffer
        # and carried back; no such form is a kept one (word 16)
        var f = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=form)
        if Int(f[unsafe_offset=7]) == PRESENT_CALL_DST or Int(f[unsafe_offset=7]) == PRESENT_CALL_KEYWORDS:
            f[unsafe_offset=7] = Int64(PRESENT_CALL_RESULT)
            f[unsafe_offset=16] = max(f[unsafe_offset=16], Int64(0))
    _ = given.kept()
    return _of_state(rc, state, op, flags & CAPI_QUERY_MASK)


def _member_call_form_body(family: Int, state: Int, op: Int, flags: Int, x: Int, rows: Int, cols: Int, x_dtype: Int,
                           x_given: Bool, y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, y_in: Bool, n_keywords: Int,
                           form: Int) -> Int:
    """mojolearn_member_call_form's body (lane core-asks, item 1: split out so mojolearn_member_call_form_named asks it
    for an X / y the call STACKS from its named columns: `x_given` / `y_in` say an input is given, and its address is
    read only for a described or table input, never for such a stacked block). Unchanged otherwise."""
    comptime assert CAPI_X_FORM_WORDS == 9 + 8, "call_form: form_x's words"
    if form == 0:
        return _arguments("mojolearn_member_call_form: form is NULL")
    if flags < 0 or n_keywords < 0:
        return _arguments("mojolearn_member_call_form: flags is the call's (a method's query + 1, a fit's fit output), "
            + "n_keywords a count, got " + String(flags) + ", " + String(n_keywords))
    if op == MEMBER_OP_PARTIAL_FIT:
        return _arguments("mojolearn_member_call_form: a PARTIAL_FIT writes no output to size")
    var fields = (flags & ~CAPI_CALL_NOTICES & ~CAPI_CALL_CHECK_DST & ~CAPI_CALL_KEEP_FORM & ~CAPI_CALL_DST_ORDER)
    var query = fields & CAPI_QUERY_MASK
    if not x_given and not y_in and n_keywords == 0 and op != MEMBER_OP_FIT:
        # lane w14-core item 4: a call that carries NOTHING is asked for the state's fitted check first, in scikit-learn's
        # order (core/member_host_door.mojo `member_host_unfitted_first`): an adapter that cannot read the caller's X
        # asks this once and raises the core's NotFittedError, never a second call of its own. Three compares for every
        # call given an input. Lane w15-audit (item 1): ONE check for both paths: a CPU state forwarded from a GPU
        # library is asked the same check from its entry's record (the shared state table's, read as
        # `_nested_of` reads a forwarded entry's record), before its form is forwarded (was skipped: its
        # forwarded mojolearn_member_output_form cannot tell a call carrying nothing from an empty block)
        try:
            var asked = _entry(family, state)
            member_host_unfitted_first(asked[].record, op, query - 1)
        except error:
            return _refused(String(error))
    var ask_op = op
    var ask_flags = fields
    if (x != 0 and y == 0 and n_keywords == 0 and query == 0 and op != MEMBER_OP_FIT
            and (flags & CAPI_CALL_KEEP_FORM) != 0):
        ask_flags |= CAPI_CALL_KEEP_FORM
    if op == MEMBER_OP_FIT:
        if query == 0:
            # lane core-forms (B2): a fit whose schema states Python's result object (STL.fit's DecomposeResult)
            # answers it in the call's RESULT: MOJOLEARN_CALL_FORM_RESULT, nothing to size (one record read and one
            # method scan, only for a FIT asked without a fit output)
            try:
                var fit_entry = member_state_find(state)
                if fit_entry[].record.named():
                    ref fit_e = schema_estimator_ref(fit_entry[].record.index)[]
                    ref fit_m = fit_e.methods[_method_index(fit_entry[].record, MEMBER_OP_FIT, 0)]
                    if len(fit_m.result_object_attributes) > 0:
                        var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=form)
                        for a in range(CAPI_X_FORM_WORDS):  # small-loop(the form's words)
                            w[unsafe_offset=a] = Int64(0)
                        w[unsafe_offset=7] = Int64(PRESENT_CALL_RESULT)
                        return CAPI_OK
            except:
                pass  # (no such state or method: the refusal below)
            return _arguments("mojolearn_member_call_form: a FIT without a fit output (its query field) writes no "
                + "output to size")
        ask_op = query  # the fit output's operation, asked from the settings and THIS input
        ask_flags = (fields - query) | CAPI_SIZE_FIT_OUTPUT
    var y_given = y_in and y_rows > 0
    var targets = y_cols if y_given else 0
    var y_word = y_dtype if y_given else -1
    try:
        if y_given and y_dtype >= 0 and (y_dtype & TABLE_X) != 0:
            # mojolearn_member_y_word's rule: the word the fit keeps for this table (its pieces' words and Arrow formats)
            y_word = table_label_word(y, ADMIT_ACCEPT_CORE_REALS) | (y_dtype & MEMBER_Y_MATRIX)
        elif y_given and y_dtype >= 0 and (y_dtype & ADMIT_LAYOUT_STRIDED) != 0:
            # a described y: its element dtype in the low byte beside MOJOLEARN_LAYOUT_STRIDED (the descriptor's word 1)
            var yw = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=y)
            y_word = (Int(yw[unsafe_offset=1]) & 255) | ADMIT_LAYOUT_STRIDED | (y_dtype & MEMBER_Y_MATRIX)
            if Int(yw[unsafe_offset=2]) == 2:
                # audit of lane behind-c-b: a strided y says its rank itself (header MOJOLEARN_LAYOUT_Y_MATRIX), as the
                # call reads it (`_strided_in`): a rank-2 descriptor is a matrix y, so the fit-output ask sizes the
                # "[n,t]" output a matrix. Julia and Lean describe every y and no longer send the bit (their `_y_word` /
                # `ydt` moved here); one compare
                y_word |= MEMBER_Y_MATRIX
    except error:
        return _refused(String(error))
    var f = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=form)
    var rc: Int
    if x_given and x_dtype >= 0 and (x_dtype & ADMIT_LAYOUT_STRIDED) != 0:
        rc = mojolearn_member_output_form_x(family, state, ask_op, ask_flags, x, x_dtype, targets, y_word, form)
    else:
        var ask_rows = rows
        var features = cols
        if not x_given:
            ask_rows = y_rows if y_given else 0
            features = 0
        rc = mojolearn_member_output_form(family, state, ask_op, ask_flags, ask_rows, features, targets, y_word, form)
        if rc == CAPI_OK:
            f[unsafe_offset=8] = f[unsafe_offset=3]  # the answer's rank and extents in X's terms: the form's own (no X descriptor to lay out)
            for a in range(8):  # small-loop(the answer's eight extent words)
                f[unsafe_offset=9 + a] = f[unsafe_offset=4 + a] if a < 3 else Int64(0)
    if rc != CAPI_OK:
        return rc
    if f[unsafe_offset=7] < 0:
        # Only ordinary vectors and matrices, in both the core's and X's terms.
        # Comparing the keyed input and the core's presented rank, dtype, rows
        # and cols is sufficient for their output layout.
        if f[unsafe_offset=8] == f[unsafe_offset=3] and f[unsafe_offset=9] == f[unsafe_offset=4] and (f[unsafe_offset=8] == 1 or f[unsafe_offset=10] == f[unsafe_offset=5]):
            f[unsafe_offset=16] = f[unsafe_offset=7]
        f[unsafe_offset=7] = Int64(PRESENT_CALL_DST)
    if n_keywords > 0 and Int(f[unsafe_offset=7]) == PRESENT_CALL_KEYWORDS:
        f[unsafe_offset=7] = Int64(PRESENT_CALL_RESULT)  # a keyworded call reads a keyword-sized answer from the RESULT
    if x_given and x_dtype >= 0 and (x_dtype & MEMBER_LAYOUT_SPARSE) != 0 and Int(f[unsafe_offset=7]) == PRESENT_CALL_DST:
        # a sparse X whose projection is a CSR matrix (SparseRandomProjection(dense_output=False)): read from the RESULT
        try:
            var asked = _entry(family, state)
            var operation = query if op == MEMBER_OP_FIT else (op if query == 0 else -1)
            if member_host_projects_sparse(asked[].plan, asked[].record, operation):
                f[unsafe_offset=7] = Int64(PRESENT_CALL_RESULT)
        except error:
            return _refused(String(error))
    if ((flags & CAPI_CALL_DST_ORDER) != 0 and Int(f[unsafe_offset=7]) == PRESENT_CALL_DST and f[unsafe_offset=3] == 2 and f[unsafe_offset=0] > 1 and f[unsafe_offset=1] > 1
            and f[unsafe_offset=2] >= 0 and f[unsafe_offset=2] < Int64(MEMBER_LAYOUT_COLUMN_MAJOR)):
        # order='F' (MOJOLEARN_CALL_DST_ORDER): the caller allocates its matrix column by column; such a form is never
        # a kept one (its word 16 holds the plain dtype)
        try:
            if member_host_order_f(_entry(family, state)[].record):
                f[unsafe_offset=2] += Int64(MEMBER_LAYOUT_COLUMN_MAJOR)
                f[unsafe_offset=16] = 0
        except error:
            return _refused(String(error))
    return CAPI_OK


def _named_column_rows(i: Int, kind: Int, numbers: Int, integers: Int, tuples: Int) -> Int:
    """The rows of named value i given as ONE COLUMN of an input ("X.<k>" / "y.<k>"): a described one
    (MOJOLEARN_VALUE_STRIDED: tuples[i] a mojolearn_strided) its extent 0 (word 6); a dense ARRAY / INTEGERS /
    DATETIMES its element count over its columns (integers[i] / numbers[i], 0 columns a vector). Only the words are
    read, never the elements. -1 when nothing says it (the call refuses the column in its words)."""
    if (kind & CAPI_VALUE_STRIDED) != 0:
        var desc = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i] if tuples != 0 else 0
        if desc == 0:
            return -1
        return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)[unsafe_offset=6])
    if integers == 0:
        return -1
    var count = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=integers)[unsafe_offset=i])
    var columns = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=numbers)[unsafe_offset=i]) if numbers != 0 else 0
    return count // max(columns, 1)


#| /* ABI 15 (lane core-asks, item 1; unreleased, so added in the same bump): THE FORM OF THE COMING CALL, ASKED WITH ITS
#|  * KEYWORDS. As mojolearn_member_call_form, with the coming mojolearn_member_call_named's named values (n_keywords,
#|  * keywords, kinds, numbers, integers, tuples exactly as that call passes them; texts and handles are not read) in place
#|  * of its keyword count. An input given as its COLUMNS (the named values "X.0" .. "X.<k-1>" / "y.0" .. "y.<k-1>", each
#|  * one vector as the language holds it: NonlinearMixedEffects.predict(ID=..., TIME=...)) is sized as the call stacks
#|  * it: X rows x k float64 (a column's rows: a described column's extent 0, a dense one's integers[i] over numbers[i]),
#|  * y a float64 matrix of its k columns (MOJOLEARN_LAYOUT_Y_MATRIX for a fit); x / y are then NULL. The KEYWORDS rule
#|  * counts the call's own keywords, including its n_arrays array entries (not the columns, not the reserved "feature_names_in" / "feature_names_by_name"). A
#|  * call given no column is answered exactly as mojolearn_member_call_form. One call; no element is read. */
#| int64_t mojolearn_member_call_form_named(int64_t family, int64_t state, int64_t op, int64_t flags, const void *x,
#|                                          int64_t rows, int64_t cols, int64_t x_dtype, const void *y, int64_t y_rows,
#|                                          int64_t y_cols, int64_t y_dtype, int64_t n_keywords,
#|                                          const char *const *keywords, const int64_t *kinds, const double *numbers,
#|                                          const int64_t *integers, const double *const *tuples, int64_t n_arrays, int64_t *form);
@export
def mojolearn_member_call_form_named(family: Int, state: Int, op: Int, flags: Int, x: Int, rows: Int, cols: Int,
                                     x_dtype: Int, y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, n_keywords: Int,
                                     keywords: Int, kinds: Int, numbers: Int, integers: Int, tuples: Int,
                                     n_arrays: Int, form: Int) abi("C") -> Int:
    """THE FORM OF THE COMING CALL, ASKED WITH THE CALL'S KEYWORDS (lane core-asks, item 1; behind-c-CORE-ENTRIES.md
    "audit adopt-py" 1; was python_capi `_columns_form`, the last mojolearn_member_output_form ask of an adapter): as
    mojolearn_member_call_form, with the coming mojolearn_member_call_named's named values in place of its keyword
    count (keywords, kinds, numbers, integers, tuples exactly as that call passes them; texts and handles are not read).
    An input given as its COLUMNS ("X.0" .. "X.<k-1>", "y.0" .. "y.<k-1>": NonlinearMixedEffects.predict(ID, TIME)) is
    sized as the call stacks it (core/member_call_forms.mojo `member_call_columns`): X rows x k float64 (its rows a
    column's), y a float64 matrix of its k columns (MOJOLEARN_LAYOUT_Y_MATRIX for a fit). The KEYWORDS rule counts
    the call's own named keywords and n_arrays array entries. Columns and reserved feature names are excluded. One
    pass over the keyword names, no element read."""
    if n_arrays < 0:
        return _arguments("mojolearn_member_call_form_named: n_arrays must be nonnegative")
    if n_keywords > _NAMED_MAX:
        return _arguments("mojolearn_member_call_form_named: too many named values")
    if n_keywords < 0 or (n_keywords > 0 and (keywords == 0 or kinds == 0)):
        return _arguments("mojolearn_member_call_form_named: keywords and kinds must hold n_keywords = "
            + String(n_keywords) + " entries")
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keywords)
    var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
    var x_columns = 0
    var x_rows = -1
    var y_columns = 0
    var y_rows_of = -1
    var own = Int(n_arrays > 0)
    var x_prefix = String("X")
    var y_prefix = String("y")
    for i in range(n_keywords):  # small-loop(the call's keywords: their names, and a column's row word)
        var key = _c_text(key_words[unsafe_offset=i])
        var xk = member_column_index(key, x_prefix)
        var yk = member_column_index(key, y_prefix) if xk < 0 else -1
        if xk < 0 and yk < 0:
            if key != _FEATURE_NAMES_KEYWORD and key != _FEATURE_NAMES_BY_NAME_KEYWORD:
                own += 1
            continue
        var r = _named_column_rows(i, Int(kind_words[unsafe_offset=i]), numbers, integers, tuples)
        if xk >= 0:
            x_columns += 1
            if x_rows < 0:
                x_rows = r
        else:
            y_columns += 1
            if y_rows_of < 0:
                y_rows_of = r
    if x_columns == 0 and y_columns == 0:
        return _member_call_form(family, state, op, flags, x, rows, cols, x_dtype, x != 0, y, y_rows, y_cols, y_dtype,
                                 y != 0, own, form)
    if (x_columns > 0 and x_rows < 0) or (y_columns > 0 and y_rows_of < 0):
        return _arguments("mojolearn_member_call_form_named: a column (\"X.<k>\" / \"y.<k>\") states no rows: give "
            + "it as a described or dense array value")
    if x_columns > 0:
        return _member_call_form(family, state, op, flags, 0, x_rows, x_columns, MEMBER_F64, True,
                                 y if y_columns == 0 else 0, y_rows if y_columns == 0 else y_rows_of,
                                 y_cols if y_columns == 0 else y_columns,
                                 y_dtype if y_columns == 0 else (MEMBER_F64 | (MEMBER_Y_MATRIX if op == MEMBER_OP_FIT
                                                                              else 0)),
                                 y != 0 or y_columns > 0, own, form)
    return _member_call_form(family, state, op, flags, x, rows, cols, x_dtype, x != 0, 0, y_rows_of, y_columns,
                             MEMBER_F64 | (MEMBER_Y_MATRIX if op == MEMBER_OP_FIT else 0), True, own, form)


#| int64_t mojolearn_member_list_counts(int64_t family, int64_t state, int64_t op, int64_t flags, int64_t *counts,
#|                                      int64_t cap, int64_t *t);
@export
def mojolearn_member_list_counts(family: Int, state: Int, op: Int, flags: Int, counts: Int, cap: Int,
                                 t: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_list_counts_locked(family, state, op, flags, counts, cap, t, lock)
    lock.give()
    return rc


def _member_list_counts_locked(family: Int, state: Int, op: Int, flags: Int, counts: Int, cap: Int,
                               t: Int, mut lock: ProcessLockHold) -> Int:
    """THE LIST FORM'S COUNTS (lane thin2-core, item 3; the sizing half of the list form written in place): for the
    method of `op` / `flags` (its query + 1) on the fitted `state`, *t the fit's output count when it has SEVERAL
    outputs and the method answers one array per output (mojolearn_member_output_form's MOJOLEARN_CALL_FORM_LIST), else
    0 (one output, or no list-form method: the plain call); counts[j] (j < min(*t, cap)) output j's column count. The
    caller then gives mojolearn_member_call_named *t dsts, dst j rows x counts[j] in the method's dtype. counts NULL
    with cap 0 asks *t only. One attribute read (a view of the state's words), once per sizing call."""
    if t == 0:
        return _arguments("mojolearn_member_list_counts: t is NULL")
    if cap < 0 or (cap > 0 and counts == 0):
        return _arguments("mojolearn_member_list_counts: counts must hold cap = " + String(cap) + " int64 words")
    if state == 0:
        return _arguments("mojolearn_member_list_counts: state is 0 (ask a state made by name)")
    if flags < 0:
        return _arguments("mojolearn_member_list_counts: flags is a method's query + 1, got " + String(flags))
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's counts (one compare)
            return column_call7(_fwd(_FW_LIST_COUNTS, "mojolearn_member_list_counts", entry[].library), family, state, op, flags, counts,
                                cap, t)
        _state_hold(entry, state, lock)
        var query = (flags & ~CAPI_CALL_NOTICES) & CAPI_QUERY_MASK
        var attribute = member_host_list_attribute(entry[].record, op, query - 1 if query > 0 else -1)
        var sizes = List[Int]()
        if attribute >= 0:
            sizes = member_host_list_sizes(entry[].plan, entry[].record, entry[].state, attribute)
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=t)[] = Int64(len(sizes))
        var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=counts)
        for j in range(min(len(sizes), cap)):  # small-loop(the fit's outputs)
            out[unsafe_offset=j] = Int64(sizes[j])
        return CAPI_OK
    except error:
        return _refused(String(error))


@always_inline
def _block_call(entry: MemberStatePtr, operation: Int, mut call: MemberCall) raises:
    """One EXPORT or IMPORT of a fitted block, a refusal's `{estimator}` (a member shared by several classes: the
    forecasters) named by the state's own class (core/member_schema_text.mojo `schema_class_named`; lane w754). The
    member call the two C functions made before; a call that succeeds does nothing more."""
    try:
        _ = member_call(entry[].plan.member, operation, call)
    except error:
        var text = schema_class_named(String(error), entry[].record.name)
        if text.startswith("ValueError: mojolearn core C API: mojolearn_member_*:"):
            # (the caller's own block name, size or order: where the accepted ones are read)
            text += ("; mojolearn_member_export with MOJOLEARN_BLOCK_BY_INDEX answers each block of a fitted state, its "
                + "name, shape and dtype, in the order an import takes them")
        raise Error(text)


def _shape_carried(entry: MemberStatePtr) -> Bool:
    """The state's SAVE walk carries its fitted shape as block MEMBER_BLOCK_FITTED_SHAPE (lane SFIX-CORE): its family
    has no fitted-shape reading of its own (core/member_host_surface.mojo `member_host_shape_from_fit`: the shape its
    last fit saw, kept in its record) and its record holds one. One compare chain and one length test per export."""
    return len(entry[].record.fitted_shape) == 3 and member_host_shape_from_fit(entry[].plan.family)


def _export_shape(entry: MemberStatePtr, dst: Int, dst_bytes: Int, rows: Int, cols: Int, dtype: Int, name: Int,
                  count: Int) raises -> Int:
    """Block MEMBER_BLOCK_FITTED_SHAPE of a carried state: int64 1 x 3 [features, outputs, classes] from its record,
    answered as mojolearn_member_export answers a member block (sized with dst NULL; a short dst refused, nothing
    written). *count the member's blocks plus this one (one export of the member's index 0 asks it, only when count is
    asked). Once per SAVE."""
    _put(rows, 1)
    _put(cols, 3)
    _put(dtype, MEMBER_I64)
    if name != 0:
        _put(name, MEMBER_BLOCK_FITTED_SHAPE)
    if count != 0:
        var first = MemberCall(entry[].plan.route, entry[].state)
        first.block = 0
        first.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, first)
        _put(count, first.out_cols + 1)
    if dst == 0:
        return CAPI_OK
    if dst_bytes < 24:
        return _arguments("mojolearn_member_export: the fitted-shape block needs 24 bytes, dst holds "
            + String(dst_bytes))
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
    for k in range(3):  # small-loop(the three fitted-shape words)
        words[unsafe_offset=k] = Int64(entry[].record.fitted_shape[k])
    return CAPI_OK


def _import_shape(entry: MemberStatePtr, flags: Int, src: Int, rows: Int, cols: Int, dtype: Int) raises:
    """IMPORT of block MEMBER_BLOCK_FITTED_SHAPE (lane SFIX-CORE): the three int64 words a SAVE exported become the
    state's fitted shape, kept by the RESTORE's member blocks that follow (`shape_imported`). Never sent to the member.
    Refused in words: a state whose family reads its own shape (the walk never carries it there), the last block of a
    RESTORE (it is index 0 of the walk), any other shape or dtype. Once per RESTORE."""
    if not member_host_shape_from_fit(entry[].plan.family):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_import: block " + String(MEMBER_BLOCK_FITTED_SHAPE)
            + " (the fitted shape) belongs to a family without a fitted-shape reading of its own; this state reads "
            + "its shape from its blocks")
    if flags == MEMBER_IMPORT_DONE:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_import: the fitted-shape block (index 0 of the "
            + "SAVE walk) is never the last block: import the member's blocks after it, the last with "
            + "MOJOLEARN_IMPORT_DONE")
    if rows * cols != 3 or dtype != MEMBER_I64 or src == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_import: the fitted-shape block is 1 x 3 int64 "
            + "words (features, outputs, classes) as mojolearn_member_export gave it, got " + String(rows) + " x "
            + String(cols) + " of dtype " + String(dtype))
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)
    var shape = List[Int](length=3, fill=0)
    for k in range(3):  # small-loop(the three fitted-shape words)
        shape[k] = Int(words[unsafe_offset=k])
    entry[].record.fitted_shape = shape^
    entry[].record.shape_imported = True


#| /* A fitted block (MOJOLEARN_BLOCK_*, e.g. KMeans centers MOJOLEARN_BLOCK_FAMILY, linear coefficients
#|  * MOJOLEARN_BLOCK_COEF): *rows, *cols, *dtype receive its shape; with dst != NULL the block is COPIED
#|  * into dst, which must hold dst_bytes >= rows * cols * element size (else refused, nothing written).
#|  * Call with dst NULL to size, then again to copy. flags 0 (block is a name) or MOJOLEARN_BLOCK_BY_INDEX
#|  * (block is an index 0 .. count-1). *name receives the block's name (with BY_INDEX: the name to import it
#|  * under), *count the state's block count (each may be NULL). SAVE = for i in 0 .. count-1: export by index.
#|  * THE FITTED SHAPE (lane SFIX-CORE, ABI 10 amended): a state made by name whose family keeps the shape its last fit
#|  * saw (no reading of its own: naive Bayes, trees, neighbors, GP, SGD, ...) answers it as index 0 of that walk, block
#|  * MOJOLEARN_BLOCK_FITTED_SHAPE, int64 1 x 3 (features, outputs, classes); its member's blocks follow. A RESTORE that
#|  * imports every exported (name, block) gives it back, so the restored state answers n_features_in_, its shape and
#|  * mojolearn_member_labels_restore as the saved one did. A walk needs no change for it. */
#| int64_t mojolearn_member_export(int64_t family, int64_t state, int64_t block, int64_t flags,
#|                                 void *dst, int64_t dst_bytes,
#|                                 int64_t *rows, int64_t *cols, int64_t *dtype, int64_t *name, int64_t *count);
@export
def mojolearn_member_export(family: Int, state: Int, block: Int, flags: Int, dst: Int, dst_bytes: Int,
                            rows: Int, cols: Int, dtype: Int, name: Int, count: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_export_locked(family, state, block, flags, dst, dst_bytes, rows, cols, dtype, name, count, lock)
    lock.give()
    return rc


def _member_export_locked(family: Int, state: Int, block: Int, flags: Int, dst: Int, dst_bytes: Int,
                          rows: Int, cols: Int, dtype: Int, name: Int, count: Int, mut lock: ProcessLockHold) -> Int:
    if rows == 0 or cols == 0 or dtype == 0:
        return _arguments("mojolearn_member_export: rows, cols and dtype must not be NULL")
    if flags != 0 and flags != MEMBER_BLOCK_BY_INDEX:
        return _arguments("mojolearn_member_export: flags is 0 or MOJOLEARN_BLOCK_BY_INDEX, got " + String(flags))
    if state == 0:
        return _arguments("mojolearn_member_export: state is 0 (make one with mojolearn_member_new)")
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's export (one compare)
            return column_call11(_fwd(_FW_EXPORT, "mojolearn_member_export", entry[].library), family, state, block, flags, dst,
                                 dst_bytes, rows, cols, dtype, name, count)
        _state_hold(entry, state, lock)
        # lane SFIX-CORE: THE FITTED SHAPE travels with the blocks (core/member_abi.mojo MEMBER_BLOCK_FITTED_SHAPE): a
        # state whose family keeps the shape its last fit saw answers it as index 0 of the walk by index (or by its
        # name); the member's own blocks follow at 1 .. count-1. Every other state: one compare and one length test.
        var carried = _shape_carried(entry)
        var by_index = flags == MEMBER_BLOCK_BY_INDEX
        if carried and ((by_index and block == 0) or (not by_index and block == MEMBER_BLOCK_FITTED_SHAPE)):
            return _export_shape(entry, dst, dst_bytes, rows, cols, dtype, name, count)
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.block = block - 1 if (carried and by_index) else block
        call.flags = flags
        _block_call(entry, MEMBER_OP_EXPORT, call)
        var view = call.dst
        _put(rows, view.rows)
        _put(cols, view.cols)
        _put(dtype, view.dtype)
        if name != 0:
            _put(name, call.block)
        if count != 0:
            _put(count, call.out_cols + 1 if carried else call.out_cols)
        if dst == 0:
            return CAPI_OK
        if view.stride != view.cols or view.offset != 0:
            return _refused("RuntimeError: mojolearn core C API: block " + String(block)
                + " is not a dense row-major view (stride " + String(view.stride) + ")")
        var need = view.rows * view.cols * view.element_bytes()
        if dst_bytes < need:
            return _arguments("mojolearn_member_export: block " + String(block) + " needs " + String(need)
                + " bytes, dst holds " + String(dst_bytes))
        if need > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data), count=need)
            # the exported copy of a float block: the one NaN word (core/nan_canon.mojo; the state's words untouched)
            _ = nan_canon_words(dst, view.dtype, view.rows * view.cols)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* IMPORT one block (by NAME) into a state made by mojolearn_member_new with the same words: src is rows x
#|  * cols of dtype, COPIED in (borrowed for the call). flags MOJOLEARN_IMPORT_DONE on the last block: the
#|  * state is checked complete and becomes fitted; classes then is a classifier's class count (else 0).
#|  * RESTORE = new, then import every exported (name, block), the last with MOJOLEARN_IMPORT_DONE. An import
#|  * forgets the numeric labels the core kept for the state (ABI 6): the blocks hold class codes only. */
#| int64_t mojolearn_member_import(int64_t family, int64_t state, int64_t block, int64_t flags,
#|                                 const void *src, int64_t rows, int64_t cols, int64_t dtype, int64_t classes);
@export
def mojolearn_member_import(family: Int, state: Int, block: Int, flags: Int, src: Int, rows: Int, cols: Int,
                            dtype: Int, classes: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_import_locked(family, state, block, flags, src, rows, cols, dtype, classes, lock)
    lock.give()
    return rc


def _member_import_locked(family: Int, state: Int, block: Int, flags: Int, src: Int, rows: Int, cols: Int,
                          dtype: Int, classes: Int, mut lock: ProcessLockHold) -> Int:
    if flags != 0 and flags != MEMBER_IMPORT_DONE:
        return _arguments("mojolearn_member_import: flags is 0 or MOJOLEARN_IMPORT_DONE, got " + String(flags))
    if state == 0:
        return _arguments("mojolearn_member_import: state is 0 (make one with mojolearn_member_new)")
    var bad = _bad_matrix("src", src, rows, cols)
    if bad.byte_length() > 0:
        return _arguments("mojolearn_member_import: " + bad)
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's import (one compare)
            return column_call9(_fwd(_FW_IMPORT, "mojolearn_member_import", entry[].library), family, state, block, flags, src, rows,
                                cols, dtype, classes)
        _state_hold(entry, state, lock)
        if block == MEMBER_BLOCK_FITTED_SHAPE:
            # lane SFIX-CORE: the fitted shape a SAVE carried (index 0 of its walk), the core's, never the member's
            _import_shape(entry, flags, src, rows, cols, dtype)
            return CAPI_OK
        var made = entry[].state
        var call = MemberCall(entry[].plan.route, made)
        call.block = block
        # lane SFIX-RESTORE: a state whose fit is SERIES-MAJOR by name (its record's fit flag MEMBER_SERIES_MAJOR: the
        # forecasters' C form, tsa/forecast_member.mojo and sequence/forecast_seq_member.mojo "THE C FORM") completes
        # its RESTORE in that form, as its fit did: the last block goes in plain (never borrowed: the caller's src is
        # its own), then a completion of block 0 carries MEMBER_IMPORT_DONE with MEMBER_SERIES_MAJOR. Before, a
        # restored forecaster answered PREDICT in the member's internal form. One test per import for every state.
        var major_done = flags == MEMBER_IMPORT_DONE and (entry[].record.fit_flags & MEMBER_SERIES_MAJOR) != 0
        call.flags = 0 if major_done else flags
        call.classes = classes
        # A block of 0 rows (an empty seen row, a 1 x 0 count block) keeps its width: the member reads the shape.
        call.x = MemberMatrix(src, rows, cols, dtype)
        if not (major_done and block == 0):  # a caller's own bare completion (block 0) is the one below
            _block_call(entry, MEMBER_OP_IMPORT, call)
        if major_done:
            var done = MemberCall(entry[].plan.route, made)
            done.block = 0
            done.flags = MEMBER_IMPORT_DONE | MEMBER_SERIES_MAJOR
            done.classes = classes
            _block_call(entry, MEMBER_OP_IMPORT, done)
        # the imported blocks replace the fit whose numeric labels, fitted shape and call refusal the record kept:
        # they go (an adapter that saved the labels hands them back with mojolearn_member_labels_restore; lane
        # AUDIT-ADMIT); what the construction kept stays
        entry[].record.forget_fit()
        # the imported state is fitted at its last block (audit-p3-m-xcl X1: a later partial_fit step is not the first)
        entry[].record.fitted = flags == MEMBER_IMPORT_DONE
        if flags == MEMBER_IMPORT_DONE:
            entry[].record.shape_imported = False  # the RESTORE is complete: a later import forgets the shape again
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* A classifier fitted on labels (MOJOLEARN_CLASSES_LABELS) keeps its classes in the core, not in its
#|  * exported blocks. SAVE such a state by also reading its "classes_" (mojolearn_estimator_attribute, dst_dtype -1:
#|  * float64 or int64 words, or TEXT bytes, and that dtype); RESTORE it by importing the blocks, then handing them back
#|  * here: labels is count words of dtype (MOJOLEARN_DTYPE_F64 or _I64), or (ABI 9) count NUL-ended UTF-8 values packed
#|  * in one buffer (MOJOLEARN_DTYPE_TEXT), strictly increasing (code-point order for TEXT), count the state's class count.
#|  * The restored state then predicts, scores and serves classes_ as the saved one did. ABI 6 (lane AUDIT-ADMIT). */
#| int64_t mojolearn_member_labels_restore(int64_t family, int64_t state, const void *labels, int64_t count,
#|                                         int64_t dtype);
@export
def mojolearn_member_labels_restore(family: Int, state: Int, labels: Int, count: Int, dtype: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_labels_restore_locked(family, state, labels, count, dtype, lock)
    lock.give()
    return rc


def _member_labels_restore_locked(family: Int, state: Int, labels: Int, count: Int, dtype: Int,
                                  mut lock: ProcessLockHold) -> Int:
    if state == 0:
        return _arguments("mojolearn_member_labels_restore: state is 0 (a fitted or imported state)")
    if labels == 0 or count < 1 or count > _ELEMENTS_MAX:
        return _arguments("mojolearn_member_labels_restore: labels must be a non-NULL array of count >= 1 values "
            + "(at most " + String(_ELEMENTS_MAX) + "), got count " + String(count))
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's labels (one compare)
            return column_call5(_fwd(_FW_LABELS_RESTORE, "mojolearn_member_labels_restore", entry[].library), family, state, labels,
                                count, dtype)
        _state_hold(entry, state, lock)
        # the classes_ a save read (float64 or int64 words), given back to the imported classifier (lane AUDIT-ADMIT),
        # checked by the core and kept in the entry's record
        var restored = member_host_labels_restore(entry[].plan, entry[].record, entry[].state, dtype, labels, count)
        entry[].record.keep_labels(restored^)
        return CAPI_OK
    except error:
        return _refused(String(error))


# ---- ABI 10: MODEL FILES (lane P3-S1, as revised by audit-p3-s1: core/archive_member_entry.mojo)


#| /* MODEL FILES (ABI 10; lane P3-S1, as revised by audit-p3-s1): ONE FORMAT, ONE READER, ONE WRITER for every language.
#|  * A model file is the BYTES the Python package's `save` writes (a ZIP of .npy members per format tag
#|  * "mojolearn-kmeans-1", ...); the file and its path are the caller's language's, the content and every check the
#|  * core's. A file saved by the Python package loads here and predicts what the saved model predicts; a file saved here
#|  * loads in the Python package.
#|  * mojolearn_model_save: the bytes of a fitted state made by mojolearn_estimator_new_named (or loaded). buf NULL asks
#|  * *length AND KEEPS THE BUILT FILE ON THE STATE until the copy call (or the state's next fit, import, labels restore,
#|  * set_params or free): call again with a buffer of that length, which takes the kept bytes (the file is built once
#|  * per pair); a short buffer is refused, nothing written, the bytes kept for the retry. The Python save's refusals in
#|  * its words (an unfitted state: "RuntimeError: this estimator is not fitted yet", ...). A state of
#|  * mojolearn_member_new is refused (no class). The pair is one operation of the state (THREADS).
#|  * mojolearn_model_load: a fitted state from the bytes of any format this library serves, made by name on `device`
#|  * (MOJOLEARN_DEVICE_*, as mojolearn_member_new) with the file's hyperparameters; *family / *state as
#|  * mojolearn_estimator_new_named answers them. The reader's refusals in its words ("mojolearn: the model bytes ..."
#|  * where Python names the path). A format whose estimator this library does not serve yet is refused in words naming
#|  * the lane that owes it. A loaded state answers an attribute its file does not hold as Python's loaded model does
#|  * (AttributeError). THE ONE WAY a saved model reaches the core from C (decision (k)):
#|  * a forest file loads here as its RandomForest* / ExtraTrees* state, on the device asked. A file whose class, or a
#|  * class inside it, has other parameters, defaults or stored attributes in this library is refused by the class's name
#|  * (a file holds the values its estimator was given; the others are read as the class's defaults).
#|  * mojolearn_model_format: the format tag, without loading. A meta-estimator (Voting*, Stacking*, OneVsRest,
#|  * CalibratedClassifierCV, MultiOutput*, Bagging*, AdaBoost*, GridSearchCV, RandomizedSearchCV, RFE, IterativeImputer)
#|  * saves the format "mojolearn-meta-1" (lane META-SAVE, core/member_meta_archive.mojo): a recursive archive of its
#|  * settings, its nested estimators' settings and every nested fitted state; every other fitted estimator with no
#|  * format of its own saves its settings and fitted blocks in the same format. It loads through
#|  * mojolearn_model_load like any other file. */
#| int64_t mojolearn_model_save(int64_t family, int64_t state, void *buf, int64_t cap, int64_t *length);
@export
def mojolearn_model_save(family: Int, state: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _model_save_locked(family, state, buf, cap, length, lock)
    lock.give()
    return rc


def _model_save_locked(family: Int, state: Int, buf: Int, cap: Int, length: Int, mut lock: ProcessLockHold) -> Int:
    """The model file's BYTES of a fitted state made by name (core/member_meta_archive.mojo
    `meta_model_save_into`): buf NULL builds the file once and keeps it on the state's record for the copy call
    (the record's `save_bytes`, dropped by the state's next fit, import, labels restore, set_params or free); a short
    buffer is refused, nothing written (the bytes stay kept for the retry)."""
    if state == 0:
        return _arguments("mojolearn_model_save: state is 0 (a fitted state)")
    if length == 0 and buf == 0:
        return _arguments("mojolearn_model_save: buf and length are both NULL")
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's model file (one compare)
            return column_call5(_fwd(_FW_MODEL_SAVE, "mojolearn_model_save", entry[].library), family, state, buf, cap, length)
        _state_hold(entry, state, lock)
        var n = meta_model_save_into(entry[].plan, entry[].record, entry[].state, buf, cap)
        if length != 0:
            _put(length, n)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_model_load(const void *bytes, int64_t length, int64_t device, int64_t *family, int64_t *state);
@export
def mojolearn_model_load(bytes: Int, length: Int, device: Int, family: Int, state: Int) abi("C") -> Int:
    """A fitted state from model file bytes of any format this library serves (core/archive_member_entry.mojo
    `archive_model_load`: the one load tail, a construction by name, the blocks imported, the labels restored), made
    on `device` (as mojolearn_member_new); *family its member family, *state its handle (free it with
    mojolearn_member_free). The ONE way a saved model reaches the core from C (decision (k)):
    a forest file loads here as its RandomForest* / ExtraTrees* state, on the device asked."""
    if family == 0 or state == 0:
        return _arguments("mojolearn_model_load: family and state must not be NULL")
    if length < 0 or (length > 0 and bytes == 0):
        return _arguments("mojolearn_model_load: bytes is NULL with length " + String(length))
    if not MEMBER_ROUTE_COLUMN_HOST and device == DEVICE_CPU:
        # lane dev-cpu: device='cpu' on a GPU library: loaded by the CPU column's library beside it (one compare)
        return _forward_load(_FW_MODEL_LOAD, bytes, length, device, 0, family, state)
    try:
        # the process lock (lane lock-core's rule): a load always takes it (the kind is known only once the file is
        # read; it runs the member's NEW and IMPORT). Once per load
        with ProcessLockScope(process_lock_at()):
            host_door_publish()  # before a load: the classes it makes call the host door's bodies through it
            member_state_publish_loads()
            var made = meta_model_load(bytes, length, device)
            var made_family = made.plan.family
            # the one mint of a state the core made (`_mint`: a refused mint frees the member state and a META's plan
            # store entry; lane AUDIT-W2-CAPI: this copy freed no plan store entry, which a META file (lane META-SAVE)
            # has)
            var handle = _mint(made^)
            _put(family, made_family)
            _put(state, handle)
            _devices_publish_for(handle)  # lane w520-d2a (one length compare for a load without devices)
        return CAPI_OK
    except error:
        var text = String(error)
        var to = _marked_library(text)
        if to != 0:
            # lane dev-cpu: the saved model asks device='cpu' (its own setting, device DEFAULT): the CPU library loads
            # it; lane dev-cpu-audit: its own numeric_mode 'identical' in a fast library: this column's identical one
            return _forward_load(_FW_MODEL_LOAD, bytes, length, device, 0, family, state, to)
        return _refused(text^)


def _marked_library(text: String) -> Int:
    """The forward word a refusal's words name (refusal path only): COLUMN_FORWARD_CPU_LIBRARY for the device='cpu'
    words (`_cpu_marked`), COLUMN_FORWARD_IDENTICAL_LIBRARY for the numeric_mode='identical' words of a fast library
    (`_identical_marked`), 0 for any other refusal (refused as before)."""
    if _cpu_marked(text):
        return COLUMN_FORWARD_CPU_LIBRARY
    if _identical_marked(text):
        return COLUMN_FORWARD_IDENTICAL_LIBRARY
    return 0


def _forward_load(which: Int, bytes: Int, length: Int, device: Int, expected: Int, family: Int, state: Int,
                  library: Int = COLUMN_FORWARD_CPU_LIBRARY) -> Int:
    """Lane dev-cpu: a load a GPU library forwards to the CPU column's library (mojolearn_model_load, or
    mojolearn_state_load / _model_load_as with `expected`), the caller's words unchanged; lane dev-cpu-audit: or to
    this column's identical library (`library` COLUMN_FORWARD_IDENTICAL_LIBRARY). Once per load."""
    try:
        if which == _FW_MODEL_LOAD:
            return column_call5(_fwd(_FW_MODEL_LOAD, "mojolearn_model_load", library), bytes, length, device, family,
                                state)
        if which == _FW_STATE_LOAD:
            return column_call6(_fwd(_FW_STATE_LOAD, "mojolearn_state_load", library), bytes, length, device, expected,
                                family, state)
        return column_call6(_fwd(_FW_MODEL_LOAD_AS, "mojolearn_model_load_as", library), bytes, length, device,
                            expected, family, state)
    except error:
        return _refused(String(error))


# ---- interface version 14 (lane core-state W-CS4, applied by lane wire5-core): THE STATE BLOB and the class-checked load


#| /* ABI 14 (lane core-state, rows 15, 21): THE STATE BLOB (core/member_meta_archive.mojo "mojolearn-state1"): the bytes of
#|  * any state made by name, fitted or not (pickle, copy, every language's saved state), with its fit's y rank / dtype and
#|  * kept feature names, by the two-call protocol of mojolearn_model_save (buf NULL sizes and keeps; a short buffer
#|  * refused). mojolearn_state_load: a state from a blob (borrowed), made on device (MOJOLEARN_DEVICE_DEFAULT: the saved
#|  * state's own device setting); expected the class restored into (NULL or "": any). Refused in words: another class,
#|  * another interface version, and a blob whose class, or a class inside it, this library describes otherwise (a change of
#|  * any other class does not matter). mojolearn_model_load_as: mojolearn_model_load refusing a file of another class than
#|  * expected (NULL or "": mojolearn_model_load). */
#| int64_t mojolearn_state_save(int64_t family, int64_t state, void *buf, int64_t cap, int64_t *length);
@export
def mojolearn_state_save(family: Int, state: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _state_save_locked(family, state, buf, cap, length, lock)
    lock.give()
    return rc


def _state_save_locked(family: Int, state: Int, buf: Int, cap: Int, length: Int, mut lock: ProcessLockHold) -> Int:
    """THE STATE BLOB of any state made by name, fitted or not (core/member_meta_archive.mojo `meta_state_save_into`:
    pickle, copy and every language's saved state), by mojolearn_model_save's two-call protocol (buf NULL sizes it and
    keeps the bytes on the state for the copy call; a short buffer refused, nothing written). Once per save."""
    if state == 0:
        return _arguments("mojolearn_state_save: state is 0 (a state made by name)")
    if length == 0 and buf == 0:
        return _arguments("mojolearn_state_save: buf and length are both NULL")
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's blob (one compare)
            return column_call5(_fwd(_FW_STATE_SAVE, "mojolearn_state_save", entry[].library), family, state, buf, cap, length)
        _state_hold(entry, state, lock)
        var n = meta_state_save_into(entry[].plan, entry[].record, entry[].state, buf, cap, CAPI_ABI_VERSION)
        if length != 0:
            _put(length, n)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_state_load(const void *bytes, int64_t length, int64_t device, const char *expected, int64_t *family,
#|                              int64_t *state);
@export
def mojolearn_state_load(bytes: Int, length: Int, device: Int, expected: Int, family: Int,
                         state: Int) abi("C") -> Int:
    """A state from a STATE BLOB (borrowed; core/member_meta_archive.mojo `meta_state_load`), made on `device`
    (MOJOLEARN_DEVICE_DEFAULT: the saved state's own device setting); `expected` the class restored into (NULL or "":
    any): a blob of another class, or of another library build, refused in words before anything is made. *family,
    *state as mojolearn_model_load. Once per load."""
    if family == 0 or state == 0:
        return _arguments("mojolearn_state_load: family and state must not be NULL")
    if length < 0 or (length > 0 and bytes == 0):
        return _arguments("mojolearn_state_load: bytes is NULL with length " + String(length))
    if not MEMBER_ROUTE_COLUMN_HOST and device == DEVICE_CPU:
        # lane dev-cpu: device='cpu' on a GPU library: restored by the CPU column's library beside it (one compare)
        return _forward_load(_FW_STATE_LOAD, bytes, length, device, expected, family, state)
    try:
        with ProcessLockScope(process_lock_at()):  # the process lock: a load always takes it (once per load)
            host_door_publish()  # before a load: the classes it makes call the host door's bodies through it
            member_state_publish_loads()
            var made = meta_state_load(bytes, length, device, _c_text(expected) if expected != 0 else String(""),
                                       CAPI_ABI_VERSION)
            var made_family = made.plan.family
            var handle = _mint(made^)
            _put(family, made_family)
            _put(state, handle)
            _devices_publish_for(handle)  # lane w520-d2a (one length compare for a load without devices)
        return CAPI_OK
    except error:
        var text = String(error)
        var to = _marked_library(text)
        if to != 0:
            # lane dev-cpu: the blob's own device setting is 'cpu' (pickle of a device='cpu' state): the CPU library;
            # lane dev-cpu-audit: its numeric_mode 'identical' in a fast library: this column's identical library
            return _forward_load(_FW_STATE_LOAD, bytes, length, device, expected, family, state, to)
        return _refused(text^)


#| /* ABI 15 (lane core-forms, R15; same bump): THE CLASS A STATE BLOB HOLDS, read from the blob itself (its header), by the
#|  * text buffer protocol (*length first; buf NULL asks it; a short buffer refused, nothing written); nothing is made.
#|  * The blob carries its class: a saved state is the blob alone, restored with mojolearn_state_load(expected NULL) into
#|  * the class it holds (mojolearn_estimator_class answers it after the load). No adapter frames a class name before the
#|  * blob. Bytes that are no blob are refused in mojolearn_state_load's words. Any thread. */
#| int64_t mojolearn_state_class(const void *bytes, int64_t length, char *buf, int64_t cap, int64_t *length_out);
#|@renamed 4 length_out out_length
@export
def mojolearn_state_class(bytes: Int, length: Int, buf: Int, cap: Int, out_length: Int) abi("C") -> Int:
    """THE CLASS A STATE BLOB HOLDS (lane core-forms, R15; was Rust's SavedState framing, which wrote the class name
    before the blob, and its Go / C++ twins): read from the blob itself (core/member_meta_archive.mojo
    `meta_state_class`), by the text buffer protocol (*out_length first; buf NULL asks it; a short buffer refused, nothing
    written). A blob is restored with mojolearn_state_load(expected NULL) into whatever class it holds; this answers that
    class before (or without) the load. Bytes that are no blob refused in the load's words. Any thread; once per ask."""
    if buf == 0 and out_length == 0:
        return _arguments("mojolearn_state_class: buf and length are both NULL")
    if length < 0 or (length > 0 and bytes == 0):
        return _arguments("mojolearn_state_class: bytes is NULL with length " + String(length))
    try:
        var name = meta_state_class(bytes, length)
        if out_length != 0:
            _put(out_length, name.byte_length())  # first: a refused buffer still answers the length
        _copy_name(name, buf, cap, "the class name")
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_model_load_as(const void *bytes, int64_t length, int64_t device, const char *expected,
#|                                 int64_t *family, int64_t *state);
@export
def mojolearn_model_load_as(bytes: Int, length: Int, device: Int, expected: Int, family: Int,
                            state: Int) abi("C") -> Int:
    """mojolearn_model_load refusing a model file of another class than `expected` (core/member_meta_archive.mojo
    `meta_model_load_as`; NULL or "": mojolearn_model_load). Once per load; one class compare."""
    if family == 0 or state == 0:
        return _arguments("mojolearn_model_load_as: family and state must not be NULL")
    if length < 0 or (length > 0 and bytes == 0):
        return _arguments("mojolearn_model_load_as: bytes is NULL with length " + String(length))
    if not MEMBER_ROUTE_COLUMN_HOST and device == DEVICE_CPU:
        # lane dev-cpu: device='cpu' on a GPU library: loaded by the CPU column's library beside it (one compare)
        return _forward_load(_FW_MODEL_LOAD_AS, bytes, length, device, expected, family, state)
    try:
        with ProcessLockScope(process_lock_at()):  # the process lock: a load always takes it (once per load)
            host_door_publish()  # before a load: the classes it makes call the host door's bodies through it
            member_state_publish_loads()
            var made = meta_model_load_as(bytes, length, device, _c_text(expected) if expected != 0 else String(""))
            var made_family = made.plan.family
            var handle = _mint(made^)
            _put(family, made_family)
            _put(state, handle)
            _devices_publish_for(handle)  # lane w520-d2a (one length compare for a load without devices)
        return CAPI_OK
    except error:
        var text = String(error)
        var to = _marked_library(text)
        if to != 0:
            # lane dev-cpu: the saved model's own device setting is 'cpu': the CPU library loads it (lane
            # dev-cpu-audit: its numeric_mode 'identical' in a fast library: this column's identical library)
            return _forward_load(_FW_MODEL_LOAD_AS, bytes, length, device, expected, family, state, to)
        return _refused(text^)


#| /* ABI 14 (lane core-admission, row 22): `device` as text: device NULL is None (MOJOLEARN_DEVICE_DEFAULT); is_text 1: its
#|  * UTF-8 text ('gpu', 'cpu'); is_text 0: the language's repr of a value that is not a text (always refused). Refused in
#|  * the constructor's words ("device must be None, 'gpu' or 'cpu', got ..."). Any time, any thread. */
#| int64_t mojolearn_device_word(const char *device, int64_t is_text, int64_t *word);
@export
def mojolearn_device_word(device: Int, is_text: Int, word: Int) abi("C") -> Int:
    """`device` as the core's device word (interface version 14, lane core-admission W-ADM1;
    core/admission_words.mojo `admission_device_word`): NULL is None (MOJOLEARN_DEVICE_DEFAULT); is_text 1 its UTF-8
    text ('gpu', 'cpu'); is_text 0 the language's repr of a non-text value (refused). The constructor's words. Any
    time, any thread."""
    if word == 0:
        return _arguments("mojolearn_device_word: word is NULL")
    try:
        _put(word, admission_device_word(device != 0, is_text != 0, _c_text(device) if device != 0 else String("")))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_model_format(const void *bytes, int64_t length, char *buf, int64_t cap, int64_t *len);
#|@renamed 4 len out_length
@export
def mojolearn_model_format(bytes: Int, length: Int, buf: Int, cap: Int, out_length: Int) abi("C") -> Int:
    """The format tag of model file bytes, without loading (core/archive_member_entry.mojo `archive_model_format`):
    NUL-terminated into buf; *out_length its bytes (the header's `len`; never `out` in Mojo, AGENTS.md part 6). buf
    NULL: the length alone; a short buffer refused, nothing written."""
    if length < 0 or (length > 0 and bytes == 0):
        return _arguments("mojolearn_model_format: bytes is NULL with length " + String(length))
    try:
        var tag = meta_model_format(bytes, length)
        if out_length != 0:
            _put(out_length, tag.byte_length())  # first: a refused buffer still answers the length
        _copy_name(tag, buf, cap, "the format")
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* The hyperparameter words of the Python class's constructor defaults for (family, kind): SCALER 0
#|  * StandardScaler / 1 MinMaxScaler; KMEANS 0; LINEAR 0 LinearRegression / 1 Ridge; FOREST 0 classifier /
#|  * 1 regressor. *n receives the word count; with dst != NULL and cap >= *n they are copied to dst (else
#|  * refused when dst != NULL). Edit a copy and pass it to mojolearn_member_new. random_state=None of the
#|  * forests is seed 0, the Python adapter's own reading of None; KMeans takes no None (default 0). */
#| int64_t mojolearn_member_defaults(int64_t family, int64_t kind, double *dst, int64_t cap, int64_t *n);
@export
def mojolearn_member_defaults(family: Int, kind: Int, dst: Int, cap: Int, n: Int) abi("C") -> Int:
    if n == 0:
        return _arguments("mojolearn_member_defaults: n is NULL")
    try:
        var words = member_host_defaults(family, kind)
        _put(n, len(words))
        if dst == 0:
            return CAPI_OK
        if cap < len(words):
            return _arguments("mojolearn_member_defaults: " + String(len(words)) + " words, dst holds " + String(cap))
        var out = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(len(words)):  # small-loop(about 61 parameter words, once per model)
            out[unsafe_offset=i] = words[i]
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* A fitted state's shape: *features (n_features_in_), *outputs (columns of predict / transform: targets,
#|  * transformed width, 1 for labels), *classes (a classifier's class count, else 0). Refused for an unfitted
#|  * state, in the member's words. */
#| int64_t mojolearn_member_shape(int64_t family, int64_t state, int64_t *features, int64_t *outputs,
#|                                int64_t *classes);
@export
def mojolearn_member_shape(family: Int, state: Int, features: Int, outputs: Int, classes: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _member_shape_locked(family, state, features, outputs, classes, lock)
    lock.give()
    return rc


def _member_shape_locked(family: Int, state: Int, features: Int, outputs: Int, classes: Int,
                         mut lock: ProcessLockHold) -> Int:
    if features == 0 or outputs == 0 or classes == 0:
        return _arguments("mojolearn_member_shape: features, outputs and classes must not be NULL")
    if state == 0:
        return _arguments("mojolearn_member_shape: state is 0 (make one with mojolearn_member_new)")
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's shape (one compare)
            return column_call5(_fwd(_FW_SHAPE, "mojolearn_member_shape", entry[].library), family, state, features, outputs, classes)
        _state_hold(entry, state, lock)
        ref plan = entry[].plan
        var made = entry[].state
        # the kind-exact mask kept in the record (was one CAPABILITIES call per shape read) and the fitted shape it
        # keeps for a family with no shape reading of its own
        var shape = member_host_shape(plan, made, entry[].record.mask, entry[].record.fitted_shape)
        _put(features, shape[0])
        _put(outputs, shape[1])
        _put(classes, shape[2])
        return CAPI_OK
    except error:
        return _refused(String(error))


# ---- estimators by name (core/member_schema.mojo; ABI 3)


def _c_text(address: Int) -> String:
    """The NUL-terminated UTF-8 text at `address` (a caller's const char*), copied once and made valid UTF-8 where it
    enters the core (core/text_utf8.mojo `text_admitted`: each invalid subpart U+FFFD), so no answer that carries it is
    scanned again."""
    return text_admitted(_c_bytes(address))


def _c_bytes(address: Int) -> List[UInt8]:
    """The bytes of the NUL-terminated text at `address` (a caller's const char*; none for NULL), as given: where texts
    are packed back to back the next one starts len + 1 bytes on (a repaired text's length would not say that)."""
    var bytes = List[UInt8]()
    if address == 0:
        return bytes^
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var i = 0
    while src[unsafe_offset=i] != 0:  # small-loop(the bytes of one parameter name or value, once per construction)
        bytes.append(src[unsafe_offset=i])
        i += 1
    return bytes^


def _copy_text(text: String, buf: Int, cap: Int):
    """At most cap - 1 bytes of `text` and a NUL into `buf` (nothing when buf is 0 or cap <= 0)."""
    if buf == 0 or cap <= 0:
        return
    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf)
    var bytes = text.as_bytes()
    var n = len(bytes) if len(bytes) < cap - 1 else cap - 1
    for k in range(n):  # small-loop(the bytes of one name, read once)
        dst[unsafe_offset=k] = bytes[k]
    dst[unsafe_offset=n] = 0


def _copy_name(text: String, buf: Int, cap: Int, what: String) raises:
    """`text` and a NUL into `buf` (nothing when buf is 0). A buffer too short for the whole text is REFUSED
    before anything is written (lane AUDIT-GEN: a truncated name with no length beside it cannot be told from a
    shorter real one). Callers check it before writing any other output."""
    if buf == 0:
        return
    if cap <= text.byte_length():
        raise Error("ValueError: mojolearn core C API: " + what + " '" + text + "' needs "
            + String(text.byte_length() + 1) + " bytes, the buffer holds " + String(cap))
    _copy_text(text, buf, cap)


def _estimator_index(name: Int) raises -> Int:
    if name == 0:
        # the NULL rules (lane P3-W1B): a NULL name is refused as NULL, not looked up as ''
        raise Error("ValueError: mojolearn core C API: the estimator name is NULL")
    var text = _c_text(name)
    var index = schema_find(text)
    if index < 0:
        # (lane w685: a removed constructor's name is refused naming the one that replaced it; read only here)
        var instead = schema_removed_name(text, String(""))
        if instead.byte_length() > 0:
            raise Error("ValueError: mojolearn core: no estimator named '" + text + "': it was removed; use "
                        + instead)
        raise Error("ValueError: mojolearn core: no estimator named '" + text + "' (mojolearn_estimator_name lists "
            + String(SCHEMA_PUBLIC_ESTIMATOR_COUNT) + ")")
    return index


#| /* The number of estimators the library describes (its public classes: MOJOLEARN_ESTIMATOR_COUNT). */
#| int64_t mojolearn_estimator_count(void);
@export
def mojolearn_estimator_count() abi("C") -> Int:
    # lane w513a: the PUBLIC classes, the manifest's and MOJOLEARN_ESTIMATOR_COUNT's set; a class the schema marks
    # internal (`_IterableCV`, made by the core from explicit folds) is in the table, never counted or named here
    return SCHEMA_PUBLIC_ESTIMATOR_COUNT


#| /* The name of estimator `index` (0 .. count-1) into buf (NUL-terminated, at most cap-1 bytes); *length its
#|  * full length in bytes. */
#| int64_t mojolearn_estimator_name(int64_t index, char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_estimator_name(index: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    if index < 0 or index >= SCHEMA_PUBLIC_ESTIMATOR_COUNT:
        return _arguments("mojolearn_estimator_name: index " + String(index) + " is not in 0 .. "
            + String(SCHEMA_PUBLIC_ESTIMATOR_COUNT - 1))
    var name = schema_estimator_name(schema_public_index(index))  # (lane w513a: public estimator `index`)
    _copy_text(name, buf, cap)
    if length != 0:
        _put(length, name.byte_length())
    return CAPI_OK


#| /* The member family, kind word and parameter count of the estimator `name` (its Python class name). */
#| int64_t mojolearn_estimator_describe(const char *name, int64_t *family, int64_t *kind, int64_t *n_params);
@export
def mojolearn_estimator_describe(name: Int, family: Int, kind: Int, n_params: Int) abi("C") -> Int:
    if family == 0 or kind == 0 or n_params == 0:
        return _arguments("mojolearn_estimator_describe: family, kind and n_params must not be NULL")
    try:
        ref e = schema_estimator_ref(_estimator_index(name))[]
        _put(family, e.family)
        _put(kind, e.kind)
        _put(n_params, len(e.params))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* Parameter `index` of `name` (in the door's check order): its name into name_buf, its reading
#|  * (*reads: 0 ignored, 1 truthy, 2 number, 3 enum, 4 numeric mode, 5 device, 6 refused unless default,
#|  * 7 max_leaves, 8 max_features, 9 a tuple of numbers; ABI 8: 10 a list of numbers, 11 a list of whole numbers,
#|  * 12 an array, 13 a dict, 14 a union of forms, 15 a core hook), its default as a value (a NUMBERS default reads as its kind
#|  * only: the manifest capi/mojolearn_api.json carries its elements) (*default_kind MOJOLEARN_VALUE_*, *default_number,
#|  * the text into text_buf). Either buffer may be NULL; a buffer too short for its whole text (and NUL) is refused
#|  * and nothing is written (ABI 5). */
#| int64_t mojolearn_estimator_param(const char *name, int64_t index, char *name_buf, int64_t name_cap,
#|                                   int64_t *reads, int64_t *default_kind, double *default_number,
#|                                   char *text_buf, int64_t text_cap);
@export
def mojolearn_estimator_param(name: Int, index: Int, name_buf: Int, name_cap: Int, reads: Int, default_kind: Int,
                              default_number: Int, text_buf: Int, text_cap: Int) abi("C") -> Int:
    try:
        ref e = schema_estimator_ref(_estimator_index(name))[]
        if index < 0 or index >= len(e.params):
            return _arguments("mojolearn_estimator_param: index " + String(index) + " is not in 0 .. "
                + String(len(e.params) - 1))
        if text_buf != 0 and text_cap <= e.params[index].default_value.text.byte_length():
            _copy_name(e.params[index].default_value.text, text_buf, text_cap, "the default text")  # refuses
        _copy_name(e.params[index].name, name_buf, name_cap, "the parameter name")
        if reads != 0:
            _put(reads, e.params[index].reads)
        if default_kind != 0:
            _put(default_kind, e.params[index].default_value.kind)
        if default_number != 0:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=default_number)[] = e.params[index].default_value.number
        _copy_name(e.params[index].default_value.text, text_buf, text_cap, "the default text")
        return CAPI_OK
    except error:
        return _refused(String(error))


def _devices_publish() raises:
    """lane w520-d2a: the multi-device drivers' entry (MEMBER_DEVICES_TABLE on this column: its route row; a split
    library's asks the meta unit) published into the late-bound slot (core/member_late_entry.mojo,
    MEMBER_DEVICES_LATE_KEY), where the core's routing reads it (core/member_devices.mojo `member_devices_entry`: a fit
    routed by core/member_state_ops.mojo `member_state_fit`, a method by this front). Taken here, at the front, which no
    driver reaches, so no module or call cycle closes through the drivers. Once per call of a state with devices (or a
    waiting set_params): one route lookup and one lock; a repeat publication is a no-op. A library without the table
    refuses in its route's words."""
    var route = _check_route_of(String(MEMBER_DEVICES_TABLE))
    if not route.served:
        raise Error(route.refusal)
    _devices_late_publish(MEMBER_DEVICES_LATE_KEY, route.entry.call)


def _devices_publish_for(handle: Int):
    """lane w520-d2a: after a construction, set_params, clone or load at the front, the drivers' entry published when
    the state's `devices` were resolved to a list (its own, or its nested estimators'), so a FUNCTION that fits a copy of
    it (cross_val_score's carrier, a search's candidates, resample's estimator) finds the entry before any named call of
    the state ran. Never raises: a failed publication leaves the core's routing to refuse in its words at the call.
    One length compare per construction otherwise."""
    host_door_publish()  # (a caller that made no handshake: a repeat is one lock and a scan of a few entries)
    try:
        if len(member_state_find(handle)[].record.devices) > 0:
            _devices_publish()
    except:
        pass


def _function_devices_publish(function: Int, result: Int) raises:
    """lane w818: the states a function call answers (base.clone's estimator, cross_validate's under return_estimator) are
    published as every construction and `mojolearn_estimator_clone` are: `_devices_publish_for` on each. The RESULT holds
    them as int64 rows (family, handle) (core/member_result.mojo `member_result_state_rows`). Only a call of a function
    that takes an estimator and keeps a RESULT comes here."""
    ref outputs = function_plan_at(function)[].layout.outputs
    for k in range(len(outputs)):  # small-loop(the function's outputs: a handful)
        if outputs[k].families_of < 0:
            continue
        var held = result_at(result)
        for i in range(len(held[].arrays)):  # small-loop(the RESULT's fields)
            if held[].arrays[i].name != outputs[k].name or held[].arrays[i].cols != 2:
                continue
            var rows = held[].arrays[i].rows
            var words = fn_lent[DType.int64](Int(held[].arrays[i].data.unsafe_ptr()), 2 * rows)
            for r in range(rows):  # small-loop(the states answered: one, or one a fold)
                if words[2 * r + 1] != 0:
                    _devices_publish_for(Int(words[2 * r + 1]))


struct _Named(Movable):
    """A caller's named values (keys and the core's values), or the library's refusal of the arguments
    (`refusal`, the `_arguments` text without its prefix; "" when they are well formed)."""
    var keys: List[String]
    var values: List[SchemaValue]
    var refusal: String
    # lane audit-move-c (wire5-core doubt 3): the refusal is the core's own raised words, class word included (a
    # strided value's admission, core/admission_array.mojo: Python's TypeError / ValueError), kept whole by
    # `_named_refusal`, never prefixed again
    var whole: Bool
    # ABI 15 (lane parity-wiring, W6): the `_IterableCV` states this decoding made for FOLD_PAIRS values; the call's
    # owner frees them after the call (`_free_made_all`)
    var made: List[Int]
    # lane core-audit3 (no double shift): the names of the values `_c_named_into` already took from base 1 (given
    # MOJOLEARN_VALUE_BASE1); `_positions_from_base_of` leaves them, so a value an adapter still marks is shifted once
    # whatever the state's base. Empty (no heap) for every call without a marked value
    var shifted: List[String]

    def __init__(out self, var keys: List[String], var values: List[SchemaValue]):
        self.keys = keys^
        self.values = values^
        self.refusal = String("")
        self.whole = False
        self.made = List[Int]()
        self.shifted = List[String]()

    @staticmethod
    def refused(var text: String) -> _Named:
        var out = _Named(List[String](), List[SchemaValue]())
        out.refusal = text^
        return out^

    @staticmethod
    def refused_whole(var text: String) -> _Named:
        var out = _Named(List[String](), List[SchemaValue]())
        out.refusal = text^
        out.whole = True
        return out^


def _folds_splitter(var folds: SchemaValue, mut made_states: List[Int]) raises -> SchemaValue:
    """THE FOLDS WORDS (a NUMBERS value) made an `_IterableCV(cv=<the words>)` state by name, answered as an ESTIMATOR value
    (a splitter: every cv path takes it); the state is appended to `made_states` (the call's owner frees it after the
    call, or the state that keeps it). One construction per explicit folds value (ABI 15 FOLD_PAIRS; lane adapters-thin:
    the folds a TREE holds too)."""
    var cv_keys: List[String] = ["cv"]
    var cv_values = List[SchemaValue]()
    cv_values.append(folds^)
    var cv_state = member_state_new_named(schema_find(String("_IterableCV")), cv_keys, cv_values)
    made_states.append(cv_state)
    var held_cv = List[Int64]()
    held_cv.append(Int64(cv_state))
    var cv_nested = List[SchemaNested]()
    cv_nested.append(_nested_of(Int64(cv_state)))
    var cv_value = SchemaValue(SCHEMA_VALUE_ESTIMATOR, held_cv^, List[String]())
    cv_value.nested = cv_nested^
    return cv_value^


def _free_made(handle: Int):
    """(W6) Free one `_IterableCV` state a FOLD_PAIRS value made; never raises (a state already gone is left)."""
    try:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var owner = _state_library(handle)
            if owner >= 0:
                # lane dev-cpu: a splitter the CPU column's library made (a forwarded call's RESULT owned it): freed
                # there (lane dev-cpu-audit: or this column's identical library's). One lookup per such free in a GPU
                # library (one per folds splitter, never per row)
                _ = column_call2(_fwd(_FW_FREE, "mojolearn_member_free", owner), MEMBER_FAMILY_SPLIT, handle)
                return
        member_state_free(MEMBER_FAMILY_SPLIT, handle)
    except:
        pass


def _free_made_all(named: _Named):
    """(W6) Free every state the decoding of `named` made, after the call that read them."""
    for k in range(len(named.made)):  # small-loop(the folds states of one call: none or one)
        _free_made(named.made[k])


def _named_refusal(named: _Named) -> Int:
    """The argument refusal of a caller's named values: `_arguments` (the library's prefix), or the core's raised
    words as they are (`_Named.whole`)."""
    if named.whole:
        return _arguments_as_raised(named.refusal.copy())
    # lane care-spine: was `return _named_refusal(named)` (itself: unbounded recursion, a stack overflow on every
    # refused keyword of every C call since audit-move-c bdad6b7c16)
    return _arguments(named.refusal)


def _nested_of(handle: Int64, foreign_ok: Bool = False) -> SchemaNested:
    """What nested estimator handle `handle` is (ABI 9; spec 3.3, 9.1 D2), resolved ONCE per construction or call
    that names it, before the reader checks the value: a live state of THIS library (core/member_state_table.mojo
    `member_state_find`, no lock; its library word) through core/member_host_door.mojo `member_host_nested` (one shape
    read: fitted or not). 'drop' / 'passthrough', 0, a freed or made-up handle and a state of another loaded library
    answer `SchemaNested()` (family -1), which the reader refuses in its words ("names state <h>, which is not a live
    estimator state of this library"). Lane VERIFY-COVER: the body moved, unchanged, to core/member_state_ops.mojo
    `member_state_nested_of` (the core verify resolves its lanes' nested handles by it).
    Lane capi-root2 (item 3, dev-cpu-audit A5 remainder): `foreign_ok` (a META construction of device None whose nested
    estimators are of BOTH libraries: `_new_named`) also answers a live state of ANOTHER library in this process (the
    CPU column's, or this column's identical one: its own member entry, `member_host_nested` through that state's plan,
    so that library's code reads that library's state); the META then runs each such leaf through its own library
    (ensemble/meta_admit.mojo `meta_nested_of_state`). One lookup per nested handle of such a construction only.
    Lane meta-cross (wave 6): a nested META of that library too (was left to `member_state_nested_of`, which answers
    another library's state as no live estimator): described the same way, through its own plan (that library's
    member reads that library's state: the fitted-shape probe), and cloned BY that library at the admission
    (`meta_nested_of_state` -> `_meta_nested_foreign`). Only a library this one forwards to (`column_forward_owned`:
    the CPU column's, or in a fast library this column's identical one); any other answers as before."""
    if foreign_ok and handle > 0:
        try:
            var entry = member_state_find(Int(handle))
            if entry[].library != MEMBER_STATE_LIBRARY and (entry[].family != MEMBER_FAMILY_ENSEMBLE
                                                            or column_forward_owned(entry[].library)):
                return member_host_nested(entry[].plan, entry[].state, entry[].record, Int(handle))
        except:
            pass
    return member_state_nested_of(handle)


def _lent_f32(desc: Int, name: String) -> SchemaValue:
    """A LENT float32 ARRAY (lane parity-wiring; parity-large-b PW-4): the `mojolearn_strided` descriptor's own float32
    memory as a VIEW (core/member_lent.mojo `lent_view_f32`) when it is dense C order of at least LENT_MIN_ELEMENTS
    elements; else a value that is not lent (lent_data 0: the caller admits and copies it as any STRIDED value). Only
    a float32 source is tried (no conversion here). Once per such value."""
    var none = SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](), 0, List[String]())
    if desc == 0 or Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)[unsafe_offset=1]) != MEMBER_F32:
        return none^
    try:
        var held = List[UInt64]()
        var a = admission_array(desc, 1 << MEMBER_F32, ADMIT_RANK_1_OR_2, name, False, False, held)
        var count = a.rows * a.cols
        if a.copied or len(held) > 0 or a.dtype != MEMBER_F32 or count < LENT_MIN_ELEMENTS:
            return none^
        return lent_view_f32(a.address, count, a.cols if a.rank == 2 else 0)
    except:
        return none^  # the STRIDED reading below refuses it in the admission's words


def _texts_value(at: Int, count: Int) -> SchemaValue:
    """A TEXTS value: the `count` NUL-ended texts back to back at `at` as the core's TEXT value of `texts` items, their
    chr(31) join its `text`. Each text copied once (moved here unchanged from `_c_named_into`, lane w712)."""
    var items = List[String](capacity=count)
    var joined = String("")
    var offset = 0
    for k in range(count):  # small-loop(the items of one text list value, once per call)
        var given = _c_bytes(at + offset)
        offset += len(given) + 1  # (the bytes as given: the next item starts there)
        var item = text_admitted(given^)
        if k > 0:
            joined += chr(31)
        joined += item
        items.append(item^)
    var listed = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, joined^)
    listed.texts = items^
    return listed^


def _texts_tree(var items: List[String]) -> SchemaValue:
    """A list of texts, some holding a NUL, as the TREE a C caller spells it with (capi/mojolearn_core.h "A TEXT LEAF
    WITH ITS LENGTH"): a LIST node, then one TEXT leaf an item, its second word its byte length + 1. Lane w855: a text
    column with a NUL in a value reaches a tokenizer's batch in this form, whose reader takes each leaf whole; the
    items are moved, not copied. Once per such value."""
    var count = len(items)
    var words = List[Int64](capacity=2 * (count + 1))
    words.append(Int64(TREE_LIST | (count << 8)))
    words.append(Int64(0))
    for k in range(count):  # small-loop(two words an item, no byte of a text read)
        words.append(Int64(SCHEMA_VALUE_TEXT))
        words.append(Int64(items[k].byte_length() + 1))
    items.insert(0, String(""))  # (the LIST node's own text)
    var tree = SchemaValue(CAPI_VALUE_TREE, Float64(count + 1), Int64(count + 1), String(""))
    tree.exact = words^
    tree.numbers = List[Float64](length=count + 1, fill=0.0)
    tree.texts = items^
    return tree^


def _strided_value(desc: Int, kind: Int, name: String) raises -> SchemaValue:
    """An INTEGERS / DATETIMES / ARRAY named value given as a `mojolearn_strided` descriptor (interface version 14, lane
    core-admission W-ADM3): admitted by core/admission_array.mojo `admission_array` (rank 1 or 2; int64, datetime64[ns]
    or float64 as the kind reads, any other element type, unit, stride or byte order converted once) and copied into
    the core's own form as `_c_named` decodes the dense kind (a Fortran-order matrix read in row-major order). Once
    per such value."""
    var held = List[UInt64]()
    # lane leftovers-b (wiring-rows item 10): the caller's element type (descriptor word 1), kept on a converted float
    # ARRAY for a refusal that names the caller's dtype (SCHEMA_ARRAY_FROM_*). One read per such value
    var source = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)[unsafe_offset=1]) if desc != 0 else -1
    var accept = 1 << MEMBER_F64
    if kind == CAPI_VALUE_INTEGERS:
        # lane core12 (last-g2 FOR core 8; was MATLAB `ml_row_major_int64` / R's whole-double INTEGERS rule): a float
        # array given as INTEGERS (R's and MATLAB's doubles) is taken as float64 and each element read as its whole
        # number below, a fraction refused in words; an integer array goes to int64 as before
        accept = (1 << MEMBER_I64) | (1 << MEMBER_F64)
    elif kind == CAPI_VALUE_DATETIMES:
        accept = 1 << MEMBER_DATETIME_NS
    # lane runtime-decisions: an ARRAY of rank 3 .. 8 is taken in the X_STEPS form (rows its leading axis, cols the
    # rest, row-major: the form python_capi's `_pack_array` sends a dense one in), so no adapter reshapes it first (a
    # forecaster's (series, n_obs, n_exog) regressors: Lean's `exogRows`, MATLAB's `exog_rows`); NUMBERS and DATETIMES
    # 1 or 2. Lane w560-array-params: an INTEGERS array of rank 3 .. 8 too (it was refused here before any row was
    # known): its true shape rides in the value (below), and a row that does not ask for it refuses it in these same
    # words (core/member_schema.mojo `_rank_refused`), so nothing reshapes it silently
    var ranks = 0x1FE if (kind == SCHEMA_VALUE_ARRAY or kind == CAPI_VALUE_INTEGERS) else ADMIT_RANK_1_OR_2
    var a = admission_array(desc, accept, ranks, name, True, False, held)
    var count = a.rows * a.cols
    var columns = a.cols if a.rank >= 2 else 0
    # lane w560-array-params (THE ARRAY'S OWN SHAPE): the descriptor's extents (words 6 .. 13) kept in the value beside
    # its X_STEPS form, ONLY where rows and cols cannot say the rank: a rank of 3 or more, or an empty matrix of 0
    # columns. A vector or a matrix (every value of before) allocates nothing more: its rank is its cols word's
    # (core/member_schema_types.mojo `schema_value_rank`). Nothing per element
    var shape = List[Int]()
    if a.rank >= 3 or (a.rank == 2 and columns == 0):
        var desc_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)
        shape = List[Int](capacity=a.rank)
        for k in range(a.rank):  # small-loop(the axes of one named value: at most eight)
            shape.append(Int(desc_words[unsafe_offset=6 + k]))
    var fortran = (a.dtype & ADMIT_LAYOUT_COLUMN_MAJOR) != 0
    var views = List[Float64](capacity=count)
    var exact = List[Int64]()
    if kind == SCHEMA_VALUE_ARRAY or kind == SCHEMA_VALUE_NUMBERS:
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a.address)
        for k in range(count):  # small-loop(the elements of one named value, once per call)
            views.append(src[unsafe_offset=(k % a.cols) * a.rows + k // a.cols] if fortran else src[unsafe_offset=k])
    elif (a.dtype & 255) == MEMBER_F64:
        # lane core12: INTEGERS given as float64 (above): each element its whole number, exact to 2^53; a fraction, a
        # NaN or an infinity refused in the words MATLAB's gateway used
        exact = List[Int64](capacity=count)
        var fsrc = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a.address)
        for k in range(count):  # small-loop(the elements of one named value, once per call)
            var f = fsrc[unsafe_offset=(k % a.cols) * a.rows + k // a.cols] if fortran else fsrc[unsafe_offset=k]
            if not (f == f and f > -9.2e18 and f < 9.2e18 and Float64(Int64(f)) == f):
                raise Error("TypeError: " + name + " holds a value that is not a whole number")
            exact.append(Int64(f))
            views.append(f)
    else:
        exact = List[Int64](capacity=count)
        var isrc = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a.address)
        for k in range(count):  # small-loop(the elements of one named value, once per call)
            var v = isrc[unsafe_offset=(k % a.cols) * a.rows + k // a.cols] if fortran else isrc[unsafe_offset=k]
            exact.append(v)
            views.append(Float64(v))
    _ = len(held)  # the converted copy, read above: alive past the last read
    var whole: SchemaValue
    if kind == CAPI_VALUE_DATETIMES:
        whole = SchemaValue(SCHEMA_VALUE_DATETIMES, views^, columns, List[String]())
    elif kind == SCHEMA_VALUE_ARRAY:
        whole = SchemaValue(SCHEMA_VALUE_ARRAY, views^, columns, List[String]())
        if source == MEMBER_F32:
            whole.integer = Int64(SCHEMA_ARRAY_FROM_F32)
        elif source == ADMIT_DTYPE_F16:
            whole.integer = Int64(SCHEMA_ARRAY_FROM_F16)
    elif kind == SCHEMA_VALUE_NUMBERS or columns == 0:
        whole = SchemaValue(views^)  # (lane core12: a NUMBERS value's elements in order, a 1 x n row included)
    else:
        whole = SchemaValue(SCHEMA_VALUE_ARRAY, views^, columns, List[String]())
    whole.exact = exact^
    whole.shape = shape^
    whole.elem_dtype = source  # (the caller's element type, descriptor word 1: MOJOLEARN_DTYPE_*)
    return whole^


def _c_named(n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int, tuples: Int, handles: Int,
             takes_handles: Bool, order: List[String], what: String, lends: Bool = False,
             f32_lends: Bool = False, folds_raw: Bool = False, function: Int = -1, foreign_ok: Bool = False,
             base_state: Int = 0, sizing: Bool = False, nul_texts: Bool = False) -> _Named:
    """`_c_named_into`, with the `_IterableCV` states its FOLD_PAIRS values made: on a refusal (any value after the
    folds, not only the folds' own) they are freed here, once; otherwise they ride in `made` to the call's owner, which
    gives them to what keeps them (lane wiring-core, parity-wiring's W6 defect: a refusal after the folds leaked them).
    `function` (thin-core audit): the function id of a function call's values (-1 any other call): a TREE given to its
    "tree_structure" param is kept a TREE (never read as explicit folds). `base_state` (lane core12): the state whose
    index base explicit folds are given in (a method call, set_params, a grid); 0: the values' own "__index_base__".
    `nul_texts` (lane w855): the call's lists of texts may hold a NUL (`_texts_tree`); else one is refused by name."""
    var made_states = List[Int]()
    var decoded = _c_named_into(n, keys, kinds, numbers, integers, texts, tuples, handles, takes_handles, order, what,
                                lends, f32_lends, folds_raw, function, made_states, foreign_ok, base_state, sizing,
                                nul_texts)
    if decoded.refusal.byte_length() > 0:
        for k in range(len(made_states)):  # small-loop(the states this decoding made: none or one)
            _free_made(made_states[k])
        return decoded^
    decoded.made = made_states^
    return decoded^


def _fold_base(n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, base_state: Int) -> Int:
    """Lane core12 (last-g2 FOR core 2): the index base explicit folds are given in: the state's (`base_state` != 0: a
    method call, set_params, a grid on that state), else the reserved "__index_base__" among the call's own n values (a
    construction or a function: an INT from R / Julia, MATLAB's untyped double); 0 when none. Read only when a TREE
    value IS explicit folds (once per such value)."""
    if base_state != 0:
        try:
            return member_state_find(base_state)[].index_base
        except:
            return 0  # a stale handle is refused by the call itself, in its words
    if keys == 0:
        return 0
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
    for i in range(n):  # small-loop(the call's named values, folds given only)
        if _c_text(key_words[unsafe_offset=i]) == "__index_base__":
            if (Int(kind_words[unsafe_offset=i]) & 63) == SCHEMA_VALUE_INT and integers != 0:
                return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=integers)[unsafe_offset=i])
            if numbers != 0:
                return Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=numbers)[unsafe_offset=i])
            return 0
    return 0


def _made_owned_by_state(state: Int, made: List[Int]) raises:
    """Lane wiring-core (parity-wiring's W6 defect): the `_IterableCV` states a construction's or set_params' FOLD_PAIRS
    value made are HELD AND OWNED by the state that keeps the value (core/member_state_table.mojo
    `member_state_keep_owned`): freed with it, exactly once. A refusal frees the ones not yet owned and raises. Once per
    construction / set_params given folds (none: not called)."""
    var k = 0
    try:
        while k < len(made):  # small-loop(the states one decoding made: none or one)
            member_state_keep_owned(state, made[k])
            k += 1
    except error:
        while k < len(made):  # small-loop(the states not yet owned)
            _free_made(made[k])
            k += 1
        raise error^


def _made_after_call(made: List[Int], rc: Int, result: Int):
    """Lane wiring-core (parity-wiring's W6 defect): the `_IterableCV` states a call's FOLD_PAIRS value made, after the
    call: OWNED by the RESULT the call kept (it may name them: check_cv answers its splitter), freed at
    mojolearn_result_free; freed now when the call kept none or was refused. Exactly once either way; never raises."""
    if len(made) == 0:
        return
    if (rc == CAPI_OK or rc == CAPI_NOTICED) and result != 0:
        var kept = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=result)[])
        if kept != 0:
            try:
                result_hold_states(kept, made)
                return
            except:
                pass  # (a result that is not live cannot own them: freed below)
    for k in range(len(made)):  # small-loop(the states one call made: none or one)
        _free_made(made[k])


def _made_answered(mut made: List[Int], values: Int, n_values: Int):
    """Lane wiring-core: the made states a function call answers as one of its `n_values` doubles leave `made` (the
    caller owns them now). A scan of the call's few value words per made state (none: not called)."""
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=values)
    var kept = List[Int]()
    for k in range(len(made)):  # small-loop(the states one call made: none or one)
        var answered = False
        for v in range(n_values):  # small-loop(the call's scalar value words)
            if words[unsafe_offset=v] == Float64(made[k]):
                answered = True
        if not answered:
            kept.append(made[k])
    made = kept^


def _base1_word(x: Float64) -> Bool:
    """A 1-based position given as a float (MATLAB's / R's whole double): a whole number of at least 1, or -1 (no
    position in every base: decided item 4). Lane capi-root2; one compare chain per element of a 1-based value."""
    if x == -1.0:
        return True
    if not (x >= 1.0 and x < 9.0e18):  # (NaN fails both)
        return False
    return Float64(Int(x)) == x


def _c_named_into(n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int, tuples: Int, handles: Int,
                  takes_handles: Bool, order: List[String], what: String, lends: Bool, f32_lends: Bool,
                  folds_raw: Bool, function: Int, mut made_states: List[Int], foreign_ok: Bool = False,
                  base_state: Int = 0, sizing: Bool = False, nul_texts: Bool = False) -> _Named:
    """The caller's n named values from the C arrays (mojolearn_estimator_new_named's parameters, a fit's keywords:
    ABI 6; a call's keywords and a function's values: ABI 9), each copied once: (kinds[i], numbers[i], integers[i],
    texts[i], tuples[i], handles[i]). Arguments the library refuses come back as `refusal` (the caller returns them as
    `_arguments`: CAPI_ARGUMENTS).
    ABI 9 (lane P3-W1): an ESTIMATOR value is integers[i] (a state handle), an ESTIMATOR_LIST value integers[i]
    handles at handles[i] with texts[i] its names joined by "\x1f" (NULL: an unnamed list); each handle is resolved
    here (`_nested_of`) into `SchemaValue.nested`, aligned with the handles, before the reader checks it. They travel
    only where `takes_handles` (the calls that take `handles`); elsewhere refused in words. POSITIONAL VALUES
    (docs/plans/C_LIBRARY_NN_SURFACE.md 6.2 D1): `keys` NULL with n > 0 names value i by `order[i]` (the method's or
    function's parameters in the schema's order; `order` empty: keys are required). Costs nothing new for a value of
    kind 0-7 (two compares of its kind). ABI 10: INTEGERS (11) and TEXTS (12), decoded into the core's own kinds
    (CORE's contract, decision (c)). ABI 11 (lane LENT): `lends` (the constructions: new_named / _with_handles,
    set_params) decodes an ARRAY or-ed with MOJOLEARN_VALUE_LENT of at least LENT_MIN_ELEMENTS elements as a VIEW of
    the caller's memory (core/member_lent.mojo `lent_view`: no copy); every other call decodes it as before."""
    if n < 0 or (n > 0 and (kinds == 0 or numbers == 0)):
        return _Named.refused(what + ": keys, kinds and numbers must hold n = "
            + String(n) + " values")
    if n > _NAMED_MAX:
        # the header's COUNTS rule (lane AUDIT-W2-CAPI): refused before the lists below are sized from it
        return _Named.refused(what + ": " + String(n) + " named values, at most " + String(_NAMED_MAX))
    if n > 0 and keys == 0 and (len(order) == 0 or n > len(order)):
        if len(order) == 0:
            return _Named.refused(what + ": keys, kinds and numbers must hold n = " + String(n) + " values")
        return _Named.refused(what + ": " + String(n) + " positional values, the parameters take at most "
            + String(len(order)))
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
    var number_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=numbers)
    var integer_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=integers)
    var named = List[String](capacity=n)
    var values = List[SchemaValue](capacity=n)
    # (W6) `made_states`: the `_IterableCV` states FOLD_PAIRS values made (the caller `_c_named` frees them on a refusal)
    var base1_at = List[Int]()  # lane wiring-core: the values given 1-based (MOJOLEARN_VALUE_BASE1); none: no heap
    # lane core-asks (item 4): some value was given UNTYPED, so a function's values are resolved by its params below
    var any_untyped = False
    var any_tree = False  # lane w783: some value is a nested one (`named_tuples_given` below)
    for i in range(n):  # small-loop(the caller's named values, once per construction or fit)
        if keys != 0:
            named.append(_c_text(key_words[unsafe_offset=i]))
        else:
            named.append(order[i].copy())  # D1: the i-th parameter in the schema's order (no text read)
        var kind = Int(kind_words[unsafe_offset=i])
        # lane core-asks (item 2): an untyped TREE or BYTES value, decoded by its own branch below, then marked
        var untyped_here = False
        if kind >= CAPI_VALUE_UNTYPED and (kind & CAPI_VALUE_UNTYPED) != 0:
            any_untyped = True
            # lane adapters-thin (rows 25, 26; MOJOLEARN_VALUE_UNTYPED): R's / MATLAB's double, decoded as a FLOAT marked
            # untyped (core/member_untyped.mojo UNTYPED_MARK); the schema reader decides int or float by the param's
            # value type. One compare for every other value
            kind &= ~CAPI_VALUE_UNTYPED
            # lane core10 (thin8-g2 FOR core, R and MATLAB): a POSITION given as a double scalar is UNTYPED | BASE1 |
            # FLOAT: the base word is taken off first and the value shifted with the others after the loop (was:
            # refused here beside UNTYPED in R, and read 0-based in MATLAB, which skipped the mark). One bit test
            var untyped_base1 = (kind & CAPI_VALUE_BASE1) != 0
            kind &= ~CAPI_VALUE_BASE1
            if kind == SCHEMA_VALUE_NUMBERS + CAPI_VALUE_STRIDED:
                # lane core-forms (B5; was R `.ml_values`, MATLAB `ml_value_of` / its row-major copies, Julia `_pack!`,
                # Lean `ml_pack_values`: each read the manifest's value type to choose ARRAY / NUMBERS / a tuple /
                # INTEGERS / a BOOLS mask): ONE numeric container described as held (tuples[i] a mojolearn_strided of any
                # real, integer or bool dtype), admitted once, its exactness kept for an integer or bool array, and
                # marked; the schema reader reads it by the parameter's stated type (core/member_untyped.mojo
                # `untyped_resolve`). One compare for every other untyped value
                var u_desc = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i] if tuples != 0 else 0
                if u_desc == 0:
                    # audit core-forms (the lane's doubt: the descriptor word was read with no NULL test)
                    return _Named.refused(what + ": " + named[i] + " is an UNTYPED STRIDED NUMBERS value with no "
                        + "descriptor (tuples[" + String(i) + "] is NULL)")
                var u_source = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=u_desc)[unsafe_offset=1]) & 255 if u_desc != 0 else -1
                var u_bool = u_source == CAPI_DTYPE_BOOL_WORD or u_source == MEMBER_BOOL32
                var u_integer = u_bool or u_source == MEMBER_I32 or u_source == MEMBER_I64 or u_source == MEMBER_U8 or (
                    u_source == CAPI_DTYPE_U32_WORD or u_source == CAPI_DTYPE_I8_WORD or u_source == CAPI_DTYPE_I16_WORD
                    or u_source == CAPI_DTYPE_U16_WORD or u_source == CAPI_DTYPE_U64_WORD)
                try:
                    var u_value = _strided_value(u_desc, CAPI_VALUE_INTEGERS if u_integer else SCHEMA_VALUE_ARRAY,
                                                 named[i])
                    u_value.integer = UNTYPED_BOOLS_MARK if u_bool else UNTYPED_MARK
                    values.append(u_value^)
                except error:
                    return _Named.refused_whole(String(error))  # the admission's own words
                if untyped_base1:
                    base1_at.append(i)
                continue
            if kind == SCHEMA_VALUE_INT:
                # An integer outside int64, given as its decimal spelling (texts[i]); integers[i] is not read: the
                # core takes the low word from the spelling itself (core/member_untyped.mojo `wide_int_low_word`), so
                # every language sends the same form. The schema decides whether this parameter takes its low bits
                # (`untyped_resolve`); every other parameter reads the spelling or refuses it in its own words.
                var spelling = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i] if texts != 0 else 0
                if spelling == 0 or untyped_base1:
                    return _Named.refused(what + ": " + named[i] + " is an integer outside int64 with no decimal "
                        + "spelling (texts[" + String(i) + "] is NULL)")
                var wide = SchemaValue(SCHEMA_VALUE_TEXT, UNTYPED_WIDE_INT_NUMBER, UNTYPED_MARK, _c_text(spelling))
                try:
                    wide.cols = Int(wide_int_low_word(wide.text, named[i]))
                except error:
                    return _Named.refused_whole(String(error))
                values.append(wide^)
                continue
            if kind == SCHEMA_VALUE_TEXT:
                # lane core-forms (B5): ONE text, a TEXTS list of one where the parameter's type takes "texts" and not
                # "str" (MATLAB's char given to input_features), else the TEXT: the reader decides, marked
                var u_text = _c_text(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i]) if texts != 0 else String("")
                values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, UNTYPED_MARK, u_text^))
                continue
            if kind == CAPI_VALUE_CALLABLE or kind == CAPI_VALUE_OBJECT:
                # lane core-asks (item 2 b; was python_capi `_pack`'s "callable_by_name" / "type_name" reads): a function
                # or a type GIVEN WITH ITS NAME (tuples[i] the address of the NUL-ended name; numbers[i] 1 for a type,
                # 0 for a function; an OBJECT is a type): the CALLABLE / OBJECT as always (texts[i] its repr /
                # description), marked with its name; the reader takes the name's TEXT where the parameter takes a
                # function's / a type's name (core/member_untyped.mojo `_untyped_python_forms`)
                var name_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i] if tuples != 0 else 0
                if name_at == 0:
                    return _Named.refused(what + ": " + named[i] + " is an UNTYPED CALLABLE / OBJECT with no name "
                        + "(tuples[" + String(i) + "] is NULL)")
                var shown = String("<function>") if kind == CAPI_VALUE_CALLABLE else String("<object>")
                if texts != 0 and MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i] != 0:
                    shown = _c_text(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i])
                var by_name = SchemaValue(SCHEMA_VALUE_CALLABLE if kind == CAPI_VALUE_CALLABLE else SCHEMA_VALUE_OBJECT,
                                          0.0, shown^)
                by_name.integer = (UNTYPED_TYPE_MARK if (kind == CAPI_VALUE_OBJECT or number_words[unsafe_offset=i] != 0.0)
                                   else UNTYPED_FUNCTION_MARK)
                by_name.keys = [_c_text(name_at)]
                values.append(by_name^)
                continue
            if kind == CAPI_VALUE_TREE or kind == CAPI_VALUE_BYTES:
                # lane core-asks (item 2 a, c, d): a byte string (BYTES of one item), a listed container (a TREE whose
                # root LIST holds its items and whose root text is its description), a dict (a TREE whose root is a
                # DICT) or a tuple holding None among numbers (a TREE whose root is a TUPLE): decoded by its own branch
                # below and marked there; read by the parameter's stated type. One compare for every other value
                untyped_here = True
            else:
                if kind != SCHEMA_VALUE_FLOAT:
                    return _Named.refused(what + ": " + named[i] + " is UNTYPED (MOJOLEARN_VALUE_UNTYPED) with kind "
                        + String(kind) + "; the flag marks a wide INT, a FLOAT, a STRIDED NUMBERS, a TEXT, a BYTES, a TREE, a "
                        + "CALLABLE or an OBJECT value only")
                values.append(SchemaValue(SCHEMA_VALUE_FLOAT, number_words[unsafe_offset=i], UNTYPED_MARK, String("")))
                if untyped_base1:
                    base1_at.append(i)
                continue
        # lane wiring-core (coordinator's rule: no adapter shifts an index): MOJOLEARN_VALUE_BASE1 or-ed into a kind
        # says the value's positions count from 1 (Julia, R): a TREE's explicit folds' rows (`tree_fold_words`), or an INT /
        # INTEGERS / NUMBERS / ARRAY of positions (`base1_at`: 1 taken off each element once, after the loop; -1, "no
        # position" in every base, stays -1; 0 or another non-position refused: lane capi-root2). One bit test per value
        # lane wiring-rows (parity-main G06 W-G06-1): MOJOLEARN_VALUE_BOOLS or-ed into an INTEGERS kind says its 0 / 1
        # elements are a boolean array's (a mask, never positions: no BASE1 shift); marked on the decoded value
        # (core/member_schema_types.mojo SCHEMA_INTEGERS_BOOLS) after its branch below. One bit test per value
        var bools = (kind & CAPI_VALUE_BOOLS) != 0
        if bools:
            kind &= ~CAPI_VALUE_BOOLS
            if (kind & ~(CAPI_VALUE_BASE1 | CAPI_VALUE_LENT | CAPI_VALUE_STRIDED)) != CAPI_VALUE_INTEGERS:
                return _Named.refused(what + ": " + named[i] + " is BOOLS (MOJOLEARN_VALUE_BOOLS) with kind "
                    + String(kind) + "; the flag marks an INTEGERS value only")
        var base1 = (kind & CAPI_VALUE_BASE1) != 0
        if base1:
            kind &= ~CAPI_VALUE_BASE1
            if kind != CAPI_VALUE_TREE and not bools:
                # (lane adapters-thin: a TREE's BASE1 is its explicit folds' rows, shifted where they are read)
                base1_at.append(i)
        var lent = False
        if kind >= CAPI_VALUE_LENT and (kind & CAPI_VALUE_LENT) != 0:
            # ABI 11 (decision (q); lane LENT, core/member_lent.mojo): THE LENT FLAG. On a construction (`lends`: new /
            # set_params) an ARRAY of at least LENT_MIN_ELEMENTS elements is decoded as a VIEW of the caller's memory
            # (below: no copy); an INTEGERS / DATETIMES value is converted once as before (its int64 elements become
            # the core's float64 views and exact words), a smaller ARRAY or any call / function value is copied as
            # before (lent for the call). One compare for every other value
            kind = kind - CAPI_VALUE_LENT
            # (lane parity-wiring, parity-large-b PW-4: LENT may also carry STRIDED: a float32 buffer described)
            var base = kind - CAPI_VALUE_STRIDED if (kind >= CAPI_VALUE_STRIDED and (kind & CAPI_VALUE_STRIDED) != 0) else kind
            if base != SCHEMA_VALUE_ARRAY and base != CAPI_VALUE_INTEGERS and base != CAPI_VALUE_DATETIMES:
                return _Named.refused(what + ": " + named[i] + " is LENT (MOJOLEARN_VALUE_LENT) with kind " + String(kind)
                    + "; the flag marks an ARRAY, INTEGERS or DATETIMES value only")
            # (lane adapters-thin: every construction ARRAY may carry the flag; positions given 1-based are shifted, so
            # the core copies them: the flag is ignored for a BASE1 value instead of refused)
            lent = lends and base == SCHEMA_VALUE_ARRAY and not base1
            if lent and base != kind and f32_lends and tuples != 0:
                # ABI 15 (lane parity-wiring; parity-large-b PW-4, the NN blocks' in-place state): a LENT float32 ARRAY
                # described by a `mojolearn_strided` descriptor, dense and C-ordered, of a construction whose member
                # reads float32 views in place (NN_BLOCK: Mamba / Transformer state pieces): a VIEW of the caller's
                # float32 memory (no copy, no conversion). Any other float32 layout is admitted and copied below.
                var desc_f32 = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i]
                var f32_view = _lent_f32(desc_f32, named[i])
                if f32_view.lent_data != 0:
                    values.append(f32_view^)
                    continue
        var by_descriptor = kind >= CAPI_VALUE_STRIDED and kind < CAPI_VALUE_LENT and (kind & CAPI_VALUE_STRIDED) != 0
        var names_desc = 0
        if by_descriptor:
            # interface version 14 (lane core-admission W-ADM3, applied by lane wire5-core): an INTEGERS / DATETIMES /
            # ARRAY value given as a `mojolearn_strided` descriptor at tuples[i] (any rank 1-2, strides, byte order,
            # element type, datetime unit): admitted by the core (core/admission_array.mojo) and copied once into the
            # core's own form, as the dense kinds are. One compare for every other value
            kind = kind - CAPI_VALUE_STRIDED
            if kind == CAPI_VALUE_TEXTS:
                # lane w712: a list of texts DESCRIBED with its byte count (core/dlpack_in.mojo DESCRIBED TEXTS), held
                # to it as an array of texts is, then read as the TEXTS value it is
                var t_desc = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i] if tuples != 0 else 0
                try:
                    var t_address = dlpack_lower_one(t_desc, ADMIT_LAYOUT_STRIDED | SCHEMA_DTYPE_TEXT, "a list of texts")
                    var t_count = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=t_desc)[unsafe_offset=6])
                    values.append(_texts_value(t_address.data, t_count))
                except error:
                    return _Named.refused_whole(String(error) + " (" + named[i] + ")")
                continue
            if kind == SCHEMA_VALUE_ESTIMATOR_LIST:
                # lane w712: its names described the same way; the list itself is decoded in its own branch below
                names_desc = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i] if tuples != 0 else 0
                by_descriptor = False
        if by_descriptor:
            # (lane core12, last-g2 FOR core 8: a NUMBERS value, a tuple of numbers, too: its elements in order)
            if (kind != SCHEMA_VALUE_ARRAY and kind != CAPI_VALUE_INTEGERS and kind != CAPI_VALUE_DATETIMES
                    and kind != SCHEMA_VALUE_NUMBERS):
                return _Named.refused(what + ": " + named[i] + " is STRIDED (MOJOLEARN_VALUE_STRIDED) with kind "
                    + String(kind) + "; the flag marks an ARRAY, NUMBERS, INTEGERS or DATETIMES value only")
            var desc = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i] if tuples != 0 else 0
            try:
                var strided = _strided_value(desc, kind, named[i])
                if bools:
                    strided.integer = Int64(SCHEMA_INTEGERS_BOOLS)  # (lane wiring-rows) a boolean array's elements
                values.append(strided^)
            except error:
                return _Named.refused_whole(String(error))  # the admission's own words (Python's class word first)
            continue
        if kind == CAPI_VALUE_TREE:
            # interface version 14 (lane core-params W3, applied by lane wire5-core): A NESTED VALUE of the caller's
            # language laid out as n nodes pre-order (core/member_param_tree.mojo: the core reads it): integers[i] n,
            # handles[i] the 2n int64 node words, tuples[i] the n doubles, texts[i] the n NUL-ended texts back to back.
            # Copied once; an ESTIMATOR node's handle is resolved by the core where it reads the node
            any_tree = True
            var t_n = Int(integer_words[unsafe_offset=i]) if integers != 0 else -1
            var t_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=handles)[unsafe_offset=i] if handles != 0 else 0
            var t_doubles = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i] if tuples != 0 else 0
            var t_texts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i] if texts != 0 else 0
            if t_n < 1 or t_n > 16777216 or t_words == 0 or t_doubles == 0 or t_texts == 0:
                return _Named.refused(what + ": " + named[i] + " is a TREE of " + String(t_n) + " nodes: integers (n, "
                    + "1 .. 16777216), handles (2n int64 node words: a call that takes `handles`), tuples (n doubles) "
                    + "and texts (n texts) must not be NULL")
            var node_words = List[Int64](capacity=2 * t_n)
            var node_doubles = List[Float64](capacity=t_n)
            var node_texts = List[String](capacity=t_n)
            var w_src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=t_words)
            var d_src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=t_doubles)
            for k in range(2 * t_n):  # small-loop(the node words of one caller's nested value, once per call)
                node_words.append(w_src[unsafe_offset=k])
            var t_offset = 0
            # the first TREE_OTHER or TREE_RECORD node (a value of a type, or an object, that only digest's value takes)
            var other_at = -1
            for k in range(t_n):  # small-loop(the nodes of one caller's nested value, once per call)
                node_doubles.append(d_src[unsafe_offset=k])
                var node_kind = Int(node_words[2 * k]) & 255
                if (node_kind == TREE_OTHER or node_kind == TREE_RECORD) and other_at < 0:
                    other_at = k
                # lane fix-py (round5 Python: "node 2 / 11 of the TREE carries MOJOLEARN_VALUE_UNTYPED on a kind other
                # than FLOAT" for a param grid, folds, a state dict): a CONTAINER node's word is its kind | (its child
                # count << 8), so a count with bit 2 set (4 .. 7, 12 .. 15, ...) has the UNTYPED bit (1024 = 4 << 8)
                # set. The mark is a LEAF's (a leaf has no children: count 0); a container's word is never tested
                var container = (node_kind == TREE_LIST or node_kind == TREE_TUPLE or node_kind == TREE_DICT
                    or node_kind == TREE_RECORD)
                if not container and (Int(node_words[2 * k]) & CAPI_VALUE_UNTYPED) != 0:
                    # lane core8 (thin6-g2 FOR 4, open decision 3): a FLOAT leaf of a language with no int literal (R,
                    # MATLAB) marked MOJOLEARN_VALUE_UNTYPED: the mark goes into the node's second word (unread for a
                    # FLOAT) and the leaf is read by the nested parameter's value type where it meets it
                    # (core/member_param_tree.mojo `tree_node_value` -> core/member_untyped.mojo). One bit test a node
                    if node_kind != SCHEMA_VALUE_FLOAT:
                        return _Named.refused(what + ": " + named[i] + ": node " + String(k) + " of the TREE carries "
                            + "MOJOLEARN_VALUE_UNTYPED on a kind other than FLOAT")
                    node_words[2 * k] = node_words[2 * k] & ~Int64(CAPI_VALUE_UNTYPED)
                    node_words[2 * k + 1] = UNTYPED_MARK
                var stated = Int(node_words[2 * k + 1]) if (
                    node_kind == SCHEMA_VALUE_TEXT or node_kind == TREE_BYTES) else 0
                # (lane thin3-core, thin3-g3 NEEDS FROM CORE 1: a BYTES leaf with its length is read as a TEXT one, its
                # RAW bytes kept with word 2; core/member_param_tree.mojo `tree_digest_structure` writes their hex)
                if stated > 0:
                    # thin-core audit (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): a TEXT node whose word 2
                    # is its byte length + 1: exactly that many bytes (a NUL among them kept), then the NUL that ends
                    # it in the buffer. One compare for every other node
                    # lane w461a (safe input): the next node's offset cannot wrap (it addressed text before the
                    # buffer), and the stated length reserves no more than a first block: the list grows as the bytes
                    # are read (a hostile length allocated its whole claim before one byte was read). One compare per
                    # text node, no call; the refusal text is built only when raising
                    if stated > Int.MAX - t_offset:
                        return _Named.refused(what + ": " + named[i] + ": node " + String(k) + " of the TREE states "
                            + "a text length past any buffer")
                    var raw = List[UInt8](capacity=min(stated, 4096))
                    var t_src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=t_texts + t_offset)
                    for b in range(stated - 1):  # small-loop(the bytes of one text node)
                        raw.append(t_src[unsafe_offset=b])
                    if node_kind == TREE_BYTES:
                        node_texts.append(String(StringSlice(unsafe_from_utf8=Span(raw))))  # (bytes, never text)
                        _ = len(raw)
                    else:
                        var admitted = text_admitted(raw^)  # (a TEXT node, made valid UTF-8 where it enters)
                        node_words[2 * k + 1] = Int64(admitted.byte_length() + 1)  # (its length as now kept)
                        node_texts.append(admitted^)
                    t_offset += stated
                    continue
                var given = _c_bytes(t_texts + t_offset)
                t_offset += len(given) + 1  # (the bytes as given: the next node's text starts there)
                if node_kind == TREE_BYTES:
                    node_texts.append(String(StringSlice(unsafe_from_utf8=Span(given))))  # (bytes, never text)
                    _ = len(given)
                else:
                    node_texts.append(text_admitted(given^))
            var tree = SchemaValue(CAPI_VALUE_TREE, Float64(t_n), Int64(t_n), String(""))
            tree.exact = node_words^
            tree.numbers = node_doubles^
            tree.texts = node_texts^
            if other_at >= 0:
                # A TREE_OTHER leaf (any value of a type the core takes nowhere, its text the type's name) or a
                # TREE_RECORD node (an object, its text the class name) is taken only by a function's
                # "tree_structure" param (digest's value: its structure names the type); any other value holding one
                # is refused here, once, for every adapter (the Julia and Lean adapters refused such a value
                # themselves before this check moved to the core; capi/mojolearn_core.h, the TREE leaves). Two
                # compares a node; nothing more for a TREE without such a node
                var digest_tree = False
                if function >= 0:
                    try:
                        digest_tree = _function_keeps_tree(function, named[i])
                    except error:
                        return _Named.refused_whole(String(error))
                if not digest_tree:
                    var where = String(" is not a value the core takes inside a nested value")
                    if other_at == 0:
                        where = String(" is not a value the core takes (a number, a text, true / false, None, a list, "
                            + "tuple or dict of such values, a numeric array, a model, or a list of models)")
                    var noun = String("a value of type ")
                    if (Int(tree.exact[2 * other_at]) & 255) == TREE_RECORD:
                        noun = String("a record (an object of class ")
                        where = String(") is a value of the digest functions only")
                    return _Named.refused_whole("TypeError: " + what + ": " + named[i] + ": " + noun
                        + tree.texts[other_at] + where)
            if untyped_here:
                # lane core-asks (item 2 c, d): an UNTYPED TREE (a listed container, a dict, a tuple holding None) is
                # marked and read by the parameter's stated type (core/member_untyped.mojo `_untyped_python_forms`);
                # never read as folds here. A flat dict is the DICT value, marked, as every dict TREE is decoded below.
                # One Bool test for every other TREE
                # (`_tree_dict` without `tuples`: a dict of lists, a param_grid, stays the TREE)
                if ((Int(tree.exact[0]) & 255) == TREE_DICT and not tree_dict_value_kind(tree, SCHEMA_VALUE_BOOL)):
                    var u_dict = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
                    if (_tree_dict(tree, named[i], u_dict).byte_length() == 0 and len(u_dict.texts) == 0):
                        u_dict.integer = UNTYPED_MARK
                        values.append(u_dict^)
                        continue
                tree.integer = UNTYPED_MARK
                values.append(tree^)
                continue
            # lane adapters-thin (rows 7, 8): EXPLICIT FOLDS GIVEN AS A TREE (a LIST / TUPLE of (train, test) sides of
            # INT nodes) are read here as FOLD_PAIRS are (was every adapter's folds detection and folds words):
            # core/member_param_tree.mojo `tree_fold_words`; any other TREE pays the root's kind compare and stays a TREE
            if function >= 0:
                # thin-core audit: a function's "tree_structure" param (digest's value) keeps its TREE whatever it holds
                # (a list of (train, test)-shaped lists is data there, never folds: the old encoders wrote its text).
                # One plan read only for a TREE given to a function
                var kept_tree = False
                try:
                    kept_tree = _function_keeps_tree(function, named[i])
                except error:
                    return _Named.refused_whole(String(error))
                if kept_tree:
                    values.append(tree^)
                    continue
            if (Int(tree.exact[0]) & 255) == TREE_DICT:
                # lane core-audit3 (del-g3 FOR core; the dict-tree conversion for EVERY dict reader): a dict of flat
                # number / bool values under all-text or all-number keys given as ONE TREE (Julia, R, MATLAB, Lean:
                # their one generic packer) is decoded as the DICT value Python's packer sends for the same dict, so
                # every reader (the schema reader, a method keyword or function value read by name, the class_weight
                # reads of core/member_host_door.mojo) meets one form. A dict of text values, mixed keys or nested
                # values stays a TREE (the schema reader converts or refuses it where a param takes a DICT:
                # core/member_schema.mojo `_kind_phase`). One compare for every other TREE; the entries once
                var as_dict = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
                # The one rule (core/member_schema.mojo `_tree_dict`, `tuples` False here): a text key's tuple / list
                # value is no DICT entry at this boundary, so {'alpha': [0.1, 1.0]} (a param_grid) stays the TREE
                # member_host_named_state takes out as the grid; a dict param given tuples (import_model's shapes) is
                # converted by the schema reader (`_kind_phase`, `tuples` True). One compare per dict TREE
                if (not tree_dict_value_kind(tree, SCHEMA_VALUE_BOOL)
                        and _tree_dict(tree, named[i], as_dict).byte_length() == 0 and len(as_dict.texts) == 0):
                    values.append(as_dict^)
                    continue
            var tree_folds = List[Float64]()
            try:
                # lane core12 (last-g2 FOR core 2): explicit folds are shifted by the CALL's index base, so no 1-based
                # adapter marks a fold TREE MOJOLEARN_VALUE_BASE1 (the mark is still read while adapters send it):
                # the state's base for a method call / set_params / grid, else the values' own "__index_base__" (a
                # construction, a function). The base is read only when the TREE IS folds; a 1-based call's folds are
                # read once more with the shift (rows only: once per folds value of a 1-based language)
                tree_folds = tree_fold_words(tree, base1)
                if len(tree_folds) > 0 and not base1 and _fold_base(n, keys, kinds, numbers, integers,
                                                                     base_state) == 1:
                    tree_folds = tree_fold_words(tree, True)
            except error:
                return _Named.refused_whole(String(error))  # scikit-learn's words (a fold of other than two sides)
            if len(tree_folds) > 0:
                var tree_folds_value = SchemaValue(SCHEMA_VALUE_NUMBERS, tree_folds^, 0, List[String]())
                if folds_raw:
                    values.append(tree_folds_value^)
                    continue
                if not takes_handles:
                    return _Named.refused(what + ": " + named[i] + " holds explicit folds, which this call does not "
                        + "take: pass it through a call that takes `handles`")
                try:
                    values.append(_folds_splitter(tree_folds_value^, made_states))
                except error:
                    return _Named.refused_whole(String(error))  # `_c_named` frees the states made so far, once
                continue
            values.append(tree^)
            continue
        var text = String("")
        if kind == CAPI_VALUE_CALLABLE:
            # ABI 11 (decision (s)): a function of the caller's language. Never called: decoded as the core's CALLABLE
            # kind, which the reader refuses in the parameter's own words (its repr in them)
            var shown = String("<function>")
            if texts != 0 and MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i] != 0:
                shown = _c_text(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i])
            values.append(SchemaValue(SCHEMA_VALUE_CALLABLE, 0.0, shown^))
            continue
        if kind == CAPI_VALUE_OBJECT:
            # lane fix-py: an object of the caller's language that is no value the core reads: decoded as the core's
            # OBJECT kind (its type's description in the text), refused by the reader at the parameter's stage
            var described = String("<object>")
            if texts != 0 and MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i] != 0:
                described = _c_text(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i])
            values.append(SchemaValue(SCHEMA_VALUE_OBJECT, 0.0, described^))
            continue
        if kind == _RETIRED_FOLD_PAIRS:
            # thin-core audit (2026-12-09): MOJOLEARN_VALUE_FOLD_PAIRS is deleted (no adapter sends it since lane
            # adapters-thin: explicit folds are ONE TREE, read in the TREE branch above). Its kind is refused in words,
            # one compare as before. (Deleted: THE FOLDS WORDS decode, recoverable at 0e27ff9815.)
            return _Named.refused(what + ": " + named[i] + " has kind 17, the deleted MOJOLEARN_VALUE_FOLD_PAIRS: give "
                + "explicit folds as a TREE (a list of (train, test) lists of INT nodes)")
        if kind == SCHEMA_VALUE_ESTIMATOR or kind == SCHEMA_VALUE_ESTIMATOR_LIST or kind == CAPI_VALUE_TENSORS:
            if (kind == SCHEMA_VALUE_ESTIMATOR and integers != 0 and seed_param_name(named[i])
                    and seed_is_stream(Int(integer_words[unsafe_offset=i]))):
                # a RandomStream of any library of the process given for random_state / seed / rng: a seed
                # (core/seed_stream.mojo), which every call that takes named values takes
                values.append(seed_value_of(Int(integer_words[unsafe_offset=i])))
                continue
            if not takes_handles:
                return _Named.refused(what + ": " + named[i] + " is an estimator (or tensor) value, which this call "
                    + "does not take: pass it through a call that takes `handles` (mojolearn_estimator_new_with_handles,"
                    + " mojolearn_member_call_named, mojolearn_function_call)")
            if kind == CAPI_VALUE_TENSORS:
                # interface version 13 (lane wire-core; lane NN1 W5 (c)): a session's tensor ids, decoded into the
                # core's NUMBERS (cols 0) whose `exact` holds the ids (their float64 views beside them), copied once.
                # A construction takes none (`lends`: new_named / _with_handles / set_params): tensor ids are call values
                if lends:
                    return _Named.refused(what + ": " + named[i] + " is a TENSORS value (tensor ids of a neural "
                        + "session), which a construction does not take: pass it to a method through "
                        + "mojolearn_member_call_named")
                var t_count = Int(integer_words[unsafe_offset=i]) if integers != 0 else -1
                var t_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=handles)[unsafe_offset=i] if handles != 0 else 0
                if t_count < 0 or t_count > 16777216 or (t_count > 0 and t_at == 0):
                    return _Named.refused(what + ": " + named[i] + " is TENSORS of " + String(t_count) + " ids at "
                        + (String("NULL") if t_at == 0 else String("handles[i]")) + " (0 .. 16777216 ids)")
                var ids = List[Int64](capacity=t_count)
                var views = List[Float64](capacity=t_count)
                var t_src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=t_at)
                for k in range(t_count):  # small-loop(the ids of one tensor list value, once per call)
                    ids.append(t_src[unsafe_offset=k])
                    views.append(Float64(t_src[unsafe_offset=k]))
                var listed = SchemaValue(views^)
                listed.exact = ids^
                values.append(listed^)
                continue
            if integers == 0:
                return _Named.refused(what + ": " + named[i] + " is an ESTIMATOR / ESTIMATOR_LIST value: integers "
                    + "(its handle, or its count) must not be NULL")
            var held = List[Int64]()
            var names = List[String]()
            if kind == SCHEMA_VALUE_ESTIMATOR:
                held.append(integer_words[unsafe_offset=i])
            else:
                var count = Int(integer_words[unsafe_offset=i])
                var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=handles)[unsafe_offset=i] if handles != 0 else 0
                if count < 0 or count > 4096 or (count > 0 and at == 0):
                    return _Named.refused(what + ": " + named[i] + " is an ESTIMATOR_LIST of " + String(count)
                        + " handles at " + (String("NULL") if at == 0 else String("handles[i]"))
                        + " (0 .. 4096 handles)")
                var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)
                for k in range(count):  # small-loop(the handles of one list value, once per construction or call)
                    held.append(src[unsafe_offset=k])
                var name_text = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i] if texts != 0 else 0
                if names_desc != 0 and count > 0:
                    # lane w712: the names NUL-ended and described with their byte count, so any character but NUL may
                    # be in a name and a NUL is refused (joined, a name holding the separator was read as two)
                    try:
                        var at_names = dlpack_lower_one(names_desc, ADMIT_LAYOUT_STRIDED | SCHEMA_DTYPE_TEXT,
                                                        "the names of a list of estimators").data
                        var given = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=names_desc)[unsafe_offset=6])
                        names = _texts_value(at_names, given).texts.copy()
                    except error:
                        return _Named.refused_whole(String(error) + " (" + named[i] + ")")
                elif name_text != 0 and count > 0:
                    var joined = _c_text(name_text)
                    var parts = joined.split(chr(31))  # the unit separator joins the names
                    for k in range(len(parts)):  # small-loop(the names of one list value)
                        names.append(String(parts[k]))
                    _ = joined.byte_length()  # the slices above read it
                if count > 0 and (names_desc != 0 or name_text != 0):  # (a description of no names is refused too)
                    if len(names) != count:
                        return _Named.refused(what + ": " + named[i] + " is a list of " + String(count)
                            + " (name, estimator) pairs with " + String(len(names)) + " names")
                    # lane adapters-thin (row 36; was every adapter's all-or-none check): a list naming some items
                    # ("" for an unnamed one) but not all is refused here, in one place. One pass over the names
                    var unnamed = 0
                    for k in range(len(names)):  # small-loop(the names of one list value)
                        if names[k].byte_length() == 0:
                            unnamed += 1
                    if unnamed > 0 and unnamed < len(names):
                        return _Named.refused_whole("TypeError: " + named[i] + ": a list of estimators names every item "
                            + "(name, estimator) or none (" + String(len(names) - unnamed) + " of "
                            + String(len(names)) + " are named)")
                    if unnamed == len(names):
                        names = List[String]()  # every item unnamed: a plain list
            var nested = List[SchemaNested](capacity=len(held))
            for k in range(len(held)):  # small-loop(the handles of one value: resolved once each)
                if held[k] == Int64(SCHEMA_HANDLE_DROP) or held[k] == Int64(SCHEMA_HANDLE_PASSTHROUGH):
                    nested.append(SchemaNested())  # the reader reads the handle word itself
                else:
                    nested.append(_nested_of(held[k], foreign_ok))  # (lane capi-root2: another library's leaf too)
            var value = SchemaValue(kind, held^, names^)
            value.nested = nested^
            values.append(value^)
            continue
        if kind == CAPI_VALUE_BYTES:
            # interface version 13 (lane wire-core; lm1's byte strings that may hold NUL): integers[i] the item count,
            # texts[i] the items' bytes back to back, handles[i] the address of their int64 lengths; decoded into the
            # core's BYTES kind (`texts` each item's raw bytes, `exact` the lengths), copied once
            var b_count = Int(integer_words[unsafe_offset=i]) if integers != 0 else -1
            var b_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i] if texts != 0 else 0
            var b_len = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=handles)[unsafe_offset=i] if handles != 0 else 0
            if b_count < 0 or b_count > 16777216 or (b_count > 0 and (b_at == 0 or b_len == 0)):
                return _Named.refused(what + ": " + named[i] + " is BYTES of " + String(b_count) + " items: integers "
                    + "(the count), texts (the bytes) and handles (the int64 lengths) must not be NULL")
            var lengths = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=b_len)
            var items = List[String](capacity=b_count)
            var sizes = List[Int64](capacity=b_count)
            var offset = 0
            for k in range(b_count):  # small-loop(the items of one bytes list value, once per call)
                var size = Int(lengths[unsafe_offset=k])
                # lane w461 (safe input): the items' running offset cannot wrap (it addressed bytes before the
                # buffer); one more compare in the compare this item already makes, no call
                if size < 0 or size > Int.MAX - offset:
                    return _Named.refused(what + ": " + named[i] + " is BYTES with a negative or overflowing length "
                        + "at item " + String(k))
                items.append(String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=MutPointer[UInt8, MutUntrackedOrigin](
                    unsafe_from_address=b_at + offset), length=size))))
                sizes.append(Int64(size))
                offset += size
            var bytes_value = SchemaValue(SCHEMA_VALUE_BYTES, Float64(b_count), Int64(b_count), String(""))
            bytes_value.texts = items^
            bytes_value.exact = sizes^
            if untyped_here:
                # lane core-asks (item 2 a; was python_capi `_pack`'s "bytes" / "array" reads): ONE byte string, marked:
                # one BYTES item, its byte values or the object, by the parameter's stated type
                if b_count != 1:
                    return _Named.refused(what + ": " + named[i] + " is an UNTYPED BYTES value of " + String(b_count)
                        + " items; the flag marks one byte string")
                bytes_value.integer = UNTYPED_BYTEARRAY_MARK if number_words[unsafe_offset=i] == 1.0 else UNTYPED_MARK
            values.append(bytes_value^)
            continue
        if kind == CAPI_VALUE_TEXT_COLUMN:
            # ABI 16 (lane w663, task L2; capi/mojolearn_core.h MOJOLEARN_VALUE_TEXT_COLUMN): a list of texts as ONE
            # offsets + bytes block (integers[i] the count, texts[i] the bytes, tuples[i] the offsets, numbers[i] their
            # width), admitted ONCE (core/text_column.mojo `text_column_admit`: one parallel pass) and kept as a VIEW of
            # the caller's block (borrowed for the call). A function parameter the core reads as a column in place
            # (`_reads_text_column`: name_positions' index / names, intersect_names' names) gets the view only: no text
            # object per value. Every other parameter also gets the items and their chr(31) join, the TEXTS value it
            # read before (text_column_items: the same Strings the TEXTS decode made, made once). One compare for every
            # other kind
            if integers == 0 or texts == 0 or tuples == 0 or numbers == 0:
                return _Named.refused(what + ": " + named[i] + " is a TEXT_COLUMN: integers (its count), texts (its "
                    + "bytes), tuples (its offsets) and numbers (their width) must not be NULL")
            var c_count = Int(integer_words[unsafe_offset=i])
            var c_bytes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i]
            var c_offsets = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i]
            var c_width = Int(number_words[unsafe_offset=i])
            var column = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(""))
            var in_place = _reads_text_column(function, named[i])
            if sizing and in_place:
                # lane w711a: a sizing question (mojolearn_function_outputs) reads no value of a column, so none is laid
                # out or checked for it: the call that follows does both, once (was: once for each of the two)
                column.column_width = CAPI_TEXT_COLUMN_WIDE
                column.column_count = c_count
                values.append(column^)
                continue
            # lane w711: the two forms the core lays out itself, once: the values' byte LENGTHS (their offsets made here)
            # and FIXED-width cells (their bytes and offsets made here, valid UTF-8 by the making). `column` owns what
            # is made (`exact`); two compares for a column given with its offsets
            var fixed = c_width == CAPI_TEXT_COLUMN_FIXED
            try:
                if fixed:
                    var cells = text_fixed_open(c_offsets, what + ": " + named[i])
                    if cells.count != c_count:
                        return _Named.refused(what + ": " + named[i] + " is a TEXT_COLUMN of " + String(c_count)
                            + " values described as " + String(cells.count) + " cells")
                    text_fixed_column(cells, column.exact, what + ": " + named[i])
                    c_bytes = 0
                elif c_width == CAPI_TEXT_COLUMN_LENGTHS:
                    text_column_lengths(c_offsets, c_count, column.exact, what + ": " + named[i])
                if fixed or c_width == CAPI_TEXT_COLUMN_LENGTHS:
                    c_offsets = 0
                    c_width = CAPI_TEXT_COLUMN_WIDE
                column.column_bytes = c_bytes
                column.column_offsets = c_offsets
                column.column_width = c_width
                column.column_count = c_count
                c_bytes = column.column_bytes_at()
                c_offsets = column.column_offsets_at()
                if not fixed:
                    text_column_admit(c_bytes, c_offsets, c_width, c_count, what + ": " + named[i])
            except problem:
                return _Named.refused_whole(String(problem))
            if not in_place:
                if c_count > 16777216:
                    return _Named.refused(what + ": " + named[i] + " is a TEXT_COLUMN of " + String(c_count)
                        + " values; a parameter that takes a list of str takes 0 .. 16777216 (as TEXTS)")
                var items = List[String]()
                if nul_texts:
                    # lane w855: a tokenizer's texts may hold a NUL (Hugging Face's library encodes it), as they could
                    # when each language sent such a list as a TREE; the column that replaced it was refused here
                    var nul_at = -1
                    column.text = text_column_items_found(c_bytes, c_offsets, c_width, c_count, items, nul_at)
                    if nul_at >= 0:
                        values.append(_texts_tree(items^))
                        continue
                else:
                    try:
                        column.text = text_column_items(c_bytes, c_offsets, c_width, c_count, items,
                                                        what + ": " + named[i])
                    except problem:
                        return _Named.refused_whole(String(problem))
                column.texts = items^
                # lane w663a: the items ARE the value now (the TEXTS value it was before); the borrowed view is
                # dropped, so a value an estimator keeps (a construction's, set_params') holds no address of the
                # caller's buffers past the call (lane w711: nor what the core laid out for it)
                column.exact = List[Int64]()
                column.column_bytes = 0
                column.column_offsets = 0
                column.column_width = 0
                column.column_count = 0
            values.append(column^)
            continue
        if kind == CAPI_VALUE_INTEGERS or kind == CAPI_VALUE_TEXTS or kind == CAPI_VALUE_DATETIMES:
            # ABI 10 (decision (c)): the two wire kinds, decoded into the core's own (CORE's contract): INTEGERS ->
            # NUMBERS (a vector) or ARRAY (numbers[i] columns) whose `exact` holds the int64 elements (naive Bayes
            # classes above 2^53, GBDT index lists); TEXTS -> TEXT whose `texts` holds the items and `text` them joined
            # by "\x1f" (a list of names: Harmony's reference values, a categories list). Copied once
            # ABI 11: DATETIMES (int64 nanoseconds, audit-p3-n-prophet X3) is laid out as INTEGERS and decoded the same
            # way into the core's DATETIMES kind (Float64 views and the exact words)
            var ints = kind != CAPI_VALUE_TEXTS
            if integers == 0 or (ints and tuples == 0) or (not ints and texts == 0):
                return _Named.refused(what + ": " + named[i] + " is INTEGERS / DATETIMES / TEXTS: integers (its count) "
                    + "and " + ("tuples (its int64 values)" if ints else "texts (its values)") + " must not be NULL")
            var count = Int(integer_words[unsafe_offset=i])
            var at = (MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i] if ints
                      else MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i])
            if count < 0 or count > 16777216 or (count > 0 and at == 0):
                return _Named.refused(what + ": " + named[i] + " is INTEGERS / DATETIMES / TEXTS of " + String(count)
                    + " values at " + (String("NULL") if at == 0 else String("its buffer")) + " (0 .. 16777216 values)")
            if ints:
                var columns = Int(number_words[unsafe_offset=i])
                if columns < 0 or (columns > 0 and count % columns != 0):
                    return _Named.refused(what + ": " + named[i] + " is INTEGERS of " + String(count)
                        + " values in " + String(columns) + " columns")
                var exact = List[Int64](capacity=count)
                var views = List[Float64](capacity=count)
                var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)
                for k in range(count):  # small-loop(the elements of one integer list value, once per call)
                    exact.append(src[unsafe_offset=k])
                    views.append(Float64(src[unsafe_offset=k]))
                var whole: SchemaValue
                if kind == CAPI_VALUE_DATETIMES:
                    whole = SchemaValue(SCHEMA_VALUE_DATETIMES, views^, columns, List[String]())
                elif columns == 0 and not bools:
                    whole = SchemaValue(views^)
                else:
                    # (lane wiring-rows: a boolean mask is an ARRAY, as a bool array always reached the core: a float64
                    # ARRAY of 0 / 1, so a parameter that reads no mask sees the kind it saw before)
                    whole = SchemaValue(SCHEMA_VALUE_ARRAY, views^, columns, List[String]())
                whole.exact = exact^
                if bools:
                    whole.integer = Int64(SCHEMA_INTEGERS_BOOLS)  # (lane wiring-rows) a boolean array's elements
                values.append(whole^)
            else:
                values.append(_texts_value(at, count))
            continue
        if kind == SCHEMA_VALUE_TEXT:
            if texts == 0 or MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i] == 0:
                return _Named.refused(what + ": " + named[i] + " is TEXT with no text")
            text = _c_text(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i])
        if kind == SCHEMA_VALUE_NUMBERS:
            # a tuple of numbers (ABI 5): integers[i] doubles at tuples[i], copied once
            if integers == 0 or tuples == 0:
                return _Named.refused(what + ": " + named[i]
                    + " is NUMBERS: integers (its length) and tuples (its doubles) must not be NULL")
            var count = Int(integer_words[unsafe_offset=i])
            var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i]
            if count < 0 or count > 4096 or (count > 0 and at == 0):
                return _Named.refused(what + ": " + named[i] + " is NUMBERS of length "
                    + String(count) + " at " + (String("NULL") if at == 0 else String("its tuple"))
                    + " (0 .. 4096 doubles)")
            var elements = List[Float64](capacity=count)
            var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)
            for k in range(count):  # small-loop(the elements of one tuple value, once per call)
                elements.append(src[unsafe_offset=k])
            values.append(SchemaValue(elements^))
        elif kind == SCHEMA_VALUE_ARRAY or kind == SCHEMA_VALUE_DICT:
            # ABI 8 (spec C5): an ARRAY is integers[i] elements (numbers[i] its columns, 0 a vector) at tuples[i],
            # row-major; a DICT is integers[i] entries: text keys joined by "\x1f" in texts[i] and the values at
            # tuples[i], or (texts[i] NULL) numeric keys: tuples[i] holds n keys then n values. Copied once.
            if integers == 0 or tuples == 0:
                return _Named.refused(what + ": " + named[i]
                    + " is ARRAY / DICT: integers (its size) and tuples (its doubles) must not be NULL")
            var count = Int(integer_words[unsafe_offset=i])
            var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tuples)[unsafe_offset=i]
            var key_text = 0
            if kind == SCHEMA_VALUE_DICT and texts != 0:
                key_text = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i]
            var doubles = count if kind == SCHEMA_VALUE_ARRAY or key_text != 0 else 2 * count
            if count < 0 or count > 16777216 or (doubles > 0 and at == 0):
                return _Named.refused(what + ": " + named[i] + " is ARRAY / DICT of size " + String(count)
                    + " at " + (String("NULL") if at == 0 else String("its doubles")) + " (0 .. 16777216 values)")
            var columns = Int(number_words[unsafe_offset=i]) if kind == SCHEMA_VALUE_ARRAY else 0
            if kind == SCHEMA_VALUE_ARRAY and (columns < 0 or (columns > 0 and count % columns != 0)):
                return _Named.refused(what + ": " + named[i] + " is an ARRAY of " + String(count)
                    + " elements in " + String(columns) + " columns")
            if lent and count >= LENT_MIN_ELEMENTS:
                # THE LENT VIEW (lane LENT): the caller's address, count and columns; nothing copied here, in the
                # reader or in the state (core/member_lent.mojo)
                values.append(lent_view(at, count, columns))
                continue
            var elements = List[Float64](capacity=doubles)
            var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)
            for k in range(doubles):  # small-loop(the elements of one array / dict value, once per call)
                elements.append(src[unsafe_offset=k])
            var dict_keys = List[String]()
            var dict_texts = List[String]()
            if key_text != 0 and count > 0:
                var joined = _c_text(key_text)
                # lane nn3b W1 (applied by lane wire-core2): a DICT with text keys may give TEXT values: the keys,
                # then "\x1e", then the n value texts joined by "\x1f" (an empty item for a numeric value). One
                # find of the record separator per dict value; a dict without it reads as before
                var sep = joined.find(chr(30))
                var key_part = String(joined[byte=0:sep]) if sep >= 0 else joined.copy()
                var parts = key_part.split(chr(31))  # the unit separator joins the keys
                for k in range(len(parts)):  # small-loop(the keys of one dict value)
                    dict_keys.append(String(parts[k]))
                if len(dict_keys) != count:
                    return _Named.refused(what + ": " + named[i] + " is a DICT of " + String(count)
                        + " entries with " + String(len(dict_keys)) + " keys")
                if sep >= 0:
                    var text_part = String(joined[byte=sep + 1:])
                    var items = text_part.split(chr(31))
                    for k in range(len(items)):  # small-loop(the values of one dict value)
                        dict_texts.append(String(items[k]))
                    if len(dict_texts) != count:
                        return _Named.refused(what + ": " + named[i] + " is a DICT of " + String(count)
                            + " entries with " + String(len(dict_texts)) + " value texts")
            var dict_value = SchemaValue(kind, elements^, columns, dict_keys^)
            if len(dict_texts) > 0:
                dict_value.texts = dict_texts^
            values.append(dict_value^)
        elif kind == SCHEMA_VALUE_INT and integers != 0:
            # INTEGERS STAY INTEGERS (ABI 5): the exact int64, never its float64 view
            values.append(SchemaValue(kind, 0.0, integer_words[unsafe_offset=i], text^))
        else:
            values.append(SchemaValue(kind, number_words[unsafe_offset=i], text^))
    for b in range(len(base1_at)):  # small-loop(the 1-based values of one call: none or a few)
        # lane wiring-core: THE INDEX BASE, applied once here (Julia / R positions); every element of the value
        var at = base1_at[b]
        if values[at].lent_data != 0:
            return _Named.refused(what + ": " + named[at] + " is 1-based (MOJOLEARN_VALUE_BASE1) and LENT: positions "
                + "are copied, never lent")
        # lane capi-root2 (thin7-core FOR 7, g2 #7): a 1-based position is a whole number of at least 1, or -1, "no
        # position" in every base (decided item 4: kept as -1, never shifted); any other is refused here in words (was
        # each 1-based adapter's own check, or a silent 0 / -2 after the shift). One compare per element
        var bad_position = False
        var bad_text = String("")
        if values[at].kind == SCHEMA_VALUE_INT:
            if values[at].integer < 1 and values[at].integer != -1:
                bad_position = True
                bad_text = String(values[at].integer)
        elif values[at].kind == SCHEMA_VALUE_FLOAT:
            if not _base1_word(values[at].number):
                bad_position = True
                bad_text = String(values[at].number)
        for k in range(len(values[at].numbers)):  # small-loop(the value's positions, once per call)
            if not bad_position and not _base1_word(values[at].numbers[k]):
                bad_position = True
                bad_text = String(values[at].numbers[k])
        for k in range(len(values[at].exact)):  # small-loop(the value's exact positions, once per call)
            if not bad_position and values[at].exact[k] < 1 and values[at].exact[k] != -1:
                bad_position = True
                bad_text = String(values[at].exact[k])
        if bad_position:
            return _Named.refused("ValueError: " + what + ": " + named[at] + " holds 1-based positions: " + bad_text
                + " is not one (a position is a whole number of at least 1; -1 is no position)")
        if values[at].kind == SCHEMA_VALUE_INT:
            if values[at].integer != -1:
                values[at].integer -= 1
                values[at].number -= 1.0
        elif values[at].kind == SCHEMA_VALUE_FLOAT:
            if values[at].number != -1.0:
                values[at].number -= 1.0  # (lane leftovers-b: MATLAB's whole double given as a position)
        for k in range(len(values[at].numbers)):  # small-loop(the value's positions, once per call)
            if values[at].numbers[k] != -1.0:
                values[at].numbers[k] -= 1.0
        for k in range(len(values[at].exact)):  # small-loop(the value's exact positions, once per call)
            if values[at].exact[k] != -1:
                values[at].exact[k] -= 1
    if any_tree and function >= 0:
        # lane w783: a window's (name, *parameters) tuple with a number or a list in it, marked or not, is the TEXTS
        # value every reading of the parameter takes (core/member_untyped.mojo)
        try:
            named_tuples_given(function_plan_at(function)[].params, named, values)
        except error:
            return _Named.refused_whole(String(error))
    if any_untyped and function >= 0:
        # lane core-asks (item 4; was Julia `_pack!` / `_names_keywords` and Lean `ml_pack_values`, which chose a function
        # value's kind from the manifest's value type): a FUNCTION's untyped values are read by the function's own params
        # (its params schema states each named argument's value type, `untyped_parts` / `untyped_rule`, generated by
        # gen_function_schema.py through gen_member_schema.py `mojo_param`) with the SAME rule a construction's and a
        # method keyword's are (core/member_untyped.mojo `untyped_resolve_given`), once, here, so every later reader of
        # the call's values (sizing, the reader, labels, per-key calls) meets the resolved kind. Only a call given an
        # untyped value pays the plan read
        try:
            untyped_resolve_given(function_plan_at(function)[].params, named, values)
        except error:
            return _Named.refused_whole(String(error))
    var decoded = _Named(named^, values^)
    for b in range(len(base1_at)):  # small-loop(the 1-based values of one call: none or a few)
        decoded.shifted.append(decoded.keys[base1_at[b]].copy())  # lane core-audit3: shifted once, here
    return decoded^


# MOVED TO CORE (decision (r), lane W2-CAPI 2026-12-06; a move, not an experiment): `_meta_new_named` (a META estimator
# by name: construct stage, the kind's admission, the state from the admitted plan, the nested fit-stage checks) is now
# core/member_host_params.mojo `member_host_meta_new_named` (lane W2-CORE, with audit-p3-e1c W-2 and audit-p3-e0b I);
# set_params' body, `_has_param`, `_sorted_param_names` and `_carry_fit` are `member_host_set_params` /
# `member_host_carry_fit` there, get_param's lookup `member_host_param_value`. The C library calls them.


#: lane dev-cpu: `_new_named`'s answer to a caller that forwards the construction itself (`forward` -1: new_with_block,
#: which forwards its whole call): this construction belongs to the CPU column's library. Never a C return word.
comptime _FORWARD_WHOLE = -1
#: lane dev-cpu-audit: the same, for this column's identical library (numeric_mode='identical' in a fast library)
comptime _FORWARD_WHOLE_IDENTICAL = -2


def _host_only(devices: Int) -> Bool:
    """A schema `devices` word (bits 1 << DEVICE_*) naming the CPU column and no GPU one: a host-only class or
    function (none since 2026-12-17, when HostGBDT, LanguageModelInference and the host_* functions were deleted: the
    rule stays for any schema row that names the CPU alone). False in the CPU library."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    return devices != 0 and (devices & (1 << DEVICE_GPU)) == 0 and (devices & (1 << DEVICE_CPU)) != 0


def _host_only_class(name: Int) -> Bool:
    """`_host_only` of the schema estimator named at `name` (0: none). Refusal path only."""
    if name == 0:
        return False
    try:
        return _host_only(schema_estimator_ref(_estimator_index(name))[].devices)
    except:
        return False


def _construction_column(text: String, name: Int, n: Int, keys: Int, kinds: Int, integers: Int, texts: Int,
                         handles: Int) -> Int:
    """Lane dev-cpu: whether a construction a GPU library REFUSED with `text` belongs to the CPU column's library: 1
    when its route was asked for device='cpu' (`_cpu_marked`, the named device), the class runs on the CPU column only
    (`_host_only_class`), or every nested estimator it names is a CPU state (`_nested_column`); 2 when it names
    estimators of both columns; 0 otherwise. Refusal path only. Lane dev-cpu-audit: _NESTED_IDENTICAL when a fast
    library's route was asked for numeric_mode='identical' (`_identical_marked`) or every nested estimator is a state
    of this column's identical library."""
    if _cpu_marked(text) or column_forward_named_cpu(n, keys, kinds, texts) or _host_only_class(name):
        return _NESTED_CPU
    if _identical_marked(text):
        return _NESTED_IDENTICAL
    return _nested_column(n, kinds, integers, handles)


# TOMBSTONE: `_optim_schedule_device` and `_optim_call_schedule_device` (lanes w90-column-forward / w90a-forward: an
# optimizer's device against its lr_schedule's, before the values are read; not an experiment) deleted 2026-12-23 by
# lane w662 (task O) with the optimizers' lr_schedule; code recoverable at 39dcd3ae75 (docs/TOMBSTONES.md "The
# optimizers' lr_schedule option").


def _new_named_forward(forward: Int, what: String, name: Int, n: Int, keys: Int, kinds: Int, numbers: Int,
                       integers: Int, texts: Int, tuples: Int, handles: Int, family: Int, state: Int,
                       var text: String) -> Int:
    """Lane dev-cpu: the end of a REFUSED construction by name in a GPU library: forwarded whole to the CPU column's
    library when it belongs there (`_construction_column`; `forward` the entry, or _FORWARD_WHOLE for a caller that
    forwards its own call), refused naming both columns, else refused in its own words as before."""
    var column = _construction_column(text, name, n, keys, kinds, integers, texts, handles)
    if column == _NESTED_BOTH:
        return _refused(_both_columns(what))
    if (column == _NESTED_CPU and column_forward_named_device(n, keys, kinds, texts) == "gpu"
            and not _host_only_class(name)):
        # lane w90-column-forward (L40S run 4, parity_c_optim): a construction NAMING device='gpu' sent to the CPU
        # column's library only because its nested estimators are CPU states is decided HERE, by the library the user
        # called: forwarded, the CPU library answered "device='gpu' needs a GPU build of mojolearn, and this
        # installation is CPU only" to a user of a GPU installation. Refused in the member device rule's words
        # (core/meta_nested_device.mojo; a nested state with device None: the both-columns words). Refusal path only
        var held = List[Int]()
        _ = _named_states(n, kinds, integers, handles, held)
        try:
            var owner = _c_text(name) if name != 0 else what.copy()
            for h in range(len(held)):  # small-loop(the construction's nested estimator handles)
                meta_nested_device_check(owner, String("gpu"), held[h])
        except error:
            return _refused(String(error))
        return _refused(_both_columns(what))
    if column == _NESTED_CPU or column == _NESTED_IDENTICAL:
        var to = _nested_library(column)
        if forward == _FORWARD_WHOLE:
            return _FORWARD_WHOLE if column == _NESTED_CPU else _FORWARD_WHOLE_IDENTICAL
        # lane dev-cpu-audit (A5): a meta-estimator made with device='cpu' whose nested estimators were made here
        # (device None: the old package handed them the meta-estimator's device, core/meta_device_rule.mojo): each
        # such nested state is re-made in the target library from its blob (`_nested_moved`) and the construction
        # gets those handles; the meta-estimator clones them at construction (the header's rule), then they are freed
        var ints = List[Int64]()
        var lists = List[List[Int64]]()
        var ptrs = List[Int]()
        var temps = List[Int]()
        var temp_families = List[Int]()
        var rc = CAPI_REFUSED
        try:
            var moved = _nested_moved(to, n, kinds, integers, handles, ints, lists, ptrs, temps, temp_families)
            var integers_given = Int(ints.unsafe_ptr()) if moved else integers
            var handles_given = (Int(ptrs.unsafe_ptr()) if moved and handles != 0 else handles)
            if forward == _FW_NEW_NAMED:
                rc = column_call10(_fwd(_FW_NEW_NAMED, "mojolearn_estimator_new_named", to), name, n, keys, kinds,
                                   numbers, integers_given, texts, tuples, family, state)
            else:
                rc = column_call11(_fwd(_FW_NEW_WITH_HANDLES, "mojolearn_estimator_new_with_handles", to), name, n,
                                   keys, kinds, numbers, integers_given, texts, tuples, handles_given, family, state)
        except error:
            rc = _refused(String(error))
        _ = len(ints)  # read through integers_given by the call above
        _ = len(lists)  # read through the handles words by the call above
        _ = len(ptrs)
        _free_temps(to, temps, temp_families, rc)
        return rc
    return _refused(text^)


def _remade_in(library: Int, handle: Int, mut temps: List[Int], mut temp_families: List[Int]) raises -> Int:
    """Lane dev-cpu-audit (A5): `handle` when it is not a live state of THIS library, else a state the target library
    (`library`, a forward word) restores from its blob (its settings and fit: `meta_state_bytes`; device CPU for the
    CPU column), kept in `temps` / `temp_families` for the caller to free. Refusal path of a forwarded construction
    only: once per nested estimator."""
    if handle <= 0 or handle == SCHEMA_HANDLE_DROP or handle == SCHEMA_HANDLE_PASSTHROUGH:
        return handle
    var owner = -1
    try:
        owner = member_state_find(handle)[].library
    except:
        return handle  # a freed or made-up handle: the target library's reader refuses it in its words
    if owner != MEMBER_STATE_LIBRARY or seed_is_stream(handle):
        return handle  # (a RandomStream is never copied: the other library draws from the caller's own)
    var entry = member_state_find(handle)
    var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, CAPI_ABI_VERSION)
    var device = DEVICE_CPU if library == COLUMN_FORWARD_CPU_LIBRARY else MEMBER_ROUTE_DEVICE_DEFAULT
    if device == DEVICE_CPU and entry[].record.named():
        # lane w90-column-forward (L40S run 4: MCMC(device='cpu') holding a NUTS, LanguageModelInference /
        # LanguageModelTrainer holding a LanguageModelConfig): a nested class with no `device` parameter (a sampler,
        # a model, a config: core/schema/bayes.json, lm_byte.json) is restored with the target library's DEFAULT
        # device, which in the CPU column's library IS the CPU; DEVICE_CPU made its load put device='cpu' into its
        # construction ("TypeError: NUTS.__init__() got an unexpected keyword argument 'device'"). A scan of the
        # class's few params, once per moved nested estimator (refusal path of a forwarded construction only)
        ref e = schema_estimator_ref(entry[].record.index)[]
        var takes_device = False
        for j in range(len(e.params)):  # small-loop(the nested class's params, once per moved nested estimator)
            if e.params[j].name == "device":
                takes_device = True
                break
        if not takes_device:
            device = MEMBER_ROUTE_DEVICE_DEFAULT
    var words = List[Int64](length=2, fill=Int64(0))  # *family, *state of the restored state
    var rc = column_call6(_fwd(_FW_STATE_LOAD, "mojolearn_state_load", library), Int(blob.unsafe_ptr()), len(blob),
                          device, 0, Int(words.unsafe_ptr()), Int(words.unsafe_ptr()) + 8)
    _ = len(blob)  # read by the call above
    if rc != CAPI_OK:
        var refusal = List[UInt8](length=last_error_get(0, 0) + 1, fill=UInt8(0))
        _ = last_error_get(Int(refusal.unsafe_ptr()), len(refusal))
        var words_kept = _c_text(Int(refusal.unsafe_ptr()))
        _ = len(refusal)
        raise Error(words_kept)
    temps.append(Int(words[1]))
    temp_families.append(Int(words[0]))
    var made = Int(words[1])
    _ = len(words)
    _seeds_moved(entry, made)
    return made


def _seeds_moved(entry: MemberStatePtr, made: Int) raises:
    """State `made`, restored from the state blob of `entry` in another library of the process: the blob holds its seeds
    as integers, so it is given the same RandomStreams again (core/seed_stream.mojo). One compare for a state given
    none."""
    if entry[].record.seeds == 0:
        return
    var restored = member_state_find(made)
    seed_marks_copy(entry[].record, restored[].record)
    member_seed_keep(restored)


def _nested_moved(library: Int, n: Int, kinds: Int, integers: Int, handles: Int, mut ints: List[Int64],
                  mut lists: List[List[Int64]], mut ptrs: List[Int], mut temps: List[Int],
                  mut temp_families: List[Int]) raises -> Bool:
    """Lane dev-cpu-audit (A5): the caller's integers / handles words with every nested estimator handle that is a
    state of THIS library replaced by one the target library restored (`_remade_in`); True when any was replaced
    (`ints` and `ptrs` then stand for the caller's integers and handles words; a replaced list's words live in
    `lists`, whose buffers never move). A scan of the construction's few values, refusal path only."""
    if n <= 0 or kinds == 0 or integers == 0:
        return False
    var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
    var integer_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=integers)
    var moved = False
    ints = List[Int64](capacity=n)
    ptrs = List[Int](length=n, fill=0)
    for i in range(n):  # small-loop(the construction's values, refusal path only)
        ints.append(integer_words[unsafe_offset=i])
        if handles != 0:
            ptrs[i] = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=handles)[unsafe_offset=i]
        var kind = Int(kind_words[unsafe_offset=i]) & ~CAPI_VALUE_STRIDED  # (a list whose names are described)
        if kind == SCHEMA_VALUE_ESTIMATOR:
            var made = _remade_in(library, Int(integer_words[unsafe_offset=i]), temps, temp_families)
            if made != Int(integer_words[unsafe_offset=i]):
                ints[i] = Int64(made)
                moved = True
        elif kind == SCHEMA_VALUE_ESTIMATOR_LIST and handles != 0:
            var count = Int(integer_words[unsafe_offset=i])
            var at = ptrs[i]
            if at != 0 and count > 0 and count <= 4096:
                var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)
                var copy = List[Int64](capacity=count)
                var changed = False
                for k in range(count):  # small-loop(the handles of one list value)
                    var made = _remade_in(library, Int(src[unsafe_offset=k]), temps, temp_families)
                    copy.append(Int64(made))
                    if made != Int(src[unsafe_offset=k]):
                        changed = True
                if changed:
                    lists.append(copy^)
                    ptrs[i] = Int(lists[len(lists) - 1].unsafe_ptr())
                    moved = True
    return moved


def _free_temps(library: Int, temps: List[Int], temp_families: List[Int], rc: Int):
    """Lane dev-cpu-audit (A5): free the nested states `_nested_moved` restored in the target library (the
    meta-estimator cloned them; a holder's deferred free waits for it), keeping the construction's own refusal as the
    thread's last error. Never raises; one free per restored nested estimator."""
    if len(temps) == 0:
        return
    var refusal = List[UInt8](length=last_error_get(0, 0) + 1, fill=UInt8(0))
    if rc != CAPI_OK:
        _ = last_error_get(Int(refusal.unsafe_ptr()), len(refusal))
    for k in range(len(temps)):  # small-loop(the restored nested estimators of one construction)
        try:
            _ = column_call2(_fwd(_FW_FREE, "mojolearn_member_free", library), temp_families[k], temps[k])
        except:
            pass
    if rc != CAPI_OK:
        capi_error_set(_c_text(Int(refusal.unsafe_ptr())))
    _ = len(refusal)


def _new_named(name: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int, tuples: Int,
               handles: Int, takes_handles: Bool, family: Int, state: Int, what: String,
               forward: Int, mut lock: ProcessLockHold) -> Int:
    """THE ONE BODY of a construction by name (`mojolearn_estimator_new_named`, ABI 3-8, and
    `mojolearn_estimator_new_with_handles`, ABI 9: the same steps, the second also decoding ESTIMATOR / ESTIMATOR_LIST
    values from `handles`). Lane dev-cpu: a construction a GPU library refuses because it belongs to the CPU column
    (device='cpu', or nested estimators made with it) is forwarded there (`_new_named_forward`; `forward` the entry
    it is forwarded to, _FORWARD_WHOLE for a caller that forwards its own call); the success path is unchanged.
    THE PROCESS LOCK (lane lock-core's rule): a META construction (family ENSEMBLE: it runs its nested and default
    kinds' member code) takes it into `lock`, which the caller gives back; any other construction takes nothing."""
    if family == 0 or state == 0:
        return _arguments(what + ": family and state must not be NULL")
    if n < 0 or (n > 0 and (keys == 0 or kinds == 0 or numbers == 0)):
        return _arguments(what + ": keys, kinds and numbers must hold n = " + String(n) + " values")
    try:
        var index = _estimator_index(name)
        ref e = schema_estimator_ref(index)[]
        lock = ProcessLockHold(process_lock_if(e.family == MEMBER_FAMILY_ENSEMBLE))  # one compare otherwise
        if takes_handles:
            # lane core-audit2: a construction given a state of a MEMBER_STATE_LOCKED kind (a Pipeline given a Sequential,
            # a search given a Generator) reads its record below (`_c_named` copies its settings) while that state's own
            # calls take only its own lock: the process lock first (a META's, taken above) then those states' own
            # locks, as a function call given one takes them (`_named_state_locks`; its docstring named this case, no
            # construction applied it). One kind compare per value; a lookup per named handle only
            var named = List[Int]()
            if _named_states(n, kinds, integers, handles, named) and _names_state_locked(named):
                if e.family != MEMBER_FAMILY_ENSEMBLE:
                    lock = ProcessLockHold(process_lock_at())
                member_state_locks_add(named^, lock)
        # ABI 8 (spec C27, C31): a c_pending estimator and an unrouted family are refused before anything else
        var first = member_host_named_refusal(e)
        if first.byte_length() > 0:
            # lane dev-cpu: a family this GPU library does not route, asked with device='cpu': the CPU library's
            # (`_new_named_forward` refuses in these words otherwise, as before)
            return _new_named_forward(forward, what, name, n, keys, kinds, numbers, integers, texts, tuples, handles,
                                      family, state, first^)
        # lane capi-root2 (item 3; dev-cpu-audit A5 remainder): a meta-estimator of device None holding estimators of
        # BOTH libraries (some made with device='cpu', some here) is served as the old package served it (each estimator
        # on its own device): the meta-estimator is made HERE and each other library's leaf runs through its own
        # library's member (`_nested_of`'s foreign_ok; ensemble/meta_admit.mojo `meta_nested_of_state`). A meta whose
        # nested estimators are all the CPU column's is still forwarded whole (below), as before. One family compare for
        # every other construction; the scan of the nested handles only for a META construction in a GPU library
        var foreign_ok = False
        if takes_handles and e.family == MEMBER_FAMILY_ENSEMBLE:
            # lane final-core (meta-cross FOR core-audit3 1): THE OLD PACKAGE'S MEMBER DEVICE RULE. A META naming a
            # device given a nested estimator made with ANOTHER explicit device is refused before anything is made, in
            # core/meta_device_rule.mojo's shared words (core/meta_nested_device.mojo `meta_nested_device_check`); without
            # it the foreign_ok route below served a GPU Pipeline(device='gpu') holding a device='cpu' estimator. One
            # scan of the keys per META construction; a lookup per nested handle only when the META names a device
            var device = column_forward_named_device(n, keys, kinds, texts)
            if device.byte_length() > 0:
                var held = List[Int]()
                _ = _named_states(n, kinds, integers, handles, held)
                try:
                    for h in range(len(held)):  # small-loop(the construction's nested estimator handles)
                        meta_nested_device_check(String(e.name), device, held[h])
                except error:
                    return _arguments_as_raised(String(error))
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                if device != "cpu":
                    foreign_ok = _nested_column(n, kinds, integers, handles) == _NESTED_BOTH
        # (lane w662: the construction's optimizer-schedule device rule removed with the optimizers' lr_schedule)
        var given = _c_named(n, keys, kinds, numbers, integers, texts, tuples, handles, takes_handles,
                             List[String](), what, lends=True,  # a construction: MOJOLEARN_VALUE_LENT arrays are views
                             f32_lends=e.family == MEMBER_FAMILY_NN_BLOCK,
                             folds_raw=e.name == "_IterableCV",  # (W6) its own cv takes the folds words
                             foreign_ok=foreign_ok)
        if given.refusal.byte_length() > 0:
            if not MEMBER_ROUTE_COLUMN_HOST and _nested_column(n, kinds, integers, handles) != 0:
                # lane dev-cpu: nested estimators made with device='cpu' (CPU states): the CPU library makes it, or
                # both columns are refused in words (refusal path only)
                return _new_named_forward(forward, what, name, n, keys, kinds, numbers, integers, texts, tuples,
                                          handles, family, state, given.refusal.copy())
            return _named_refusal(given)
        # ONE TIMING: only the construct stage refuses here (an unknown name, the constructor's checks); the
        # words are packed without refusing; the fit stages are checked by mojolearn_member_fit. One copy of these
        # steps, shared with the Mojo adapter (core/member_host_door.mojo `member_host_new_named`). A META estimator
        # (ABI 9) is made from its kind's admitted plan (core/member_host_params.mojo `member_host_meta_new_named`).
        # THE construction by name of any estimator is the core's ONE dispatch (core/member_host_params.mojo
        # `member_host_named_state`: a META by its admission, any other by `member_host_new_named`; lane AUDIT-W2-CAPI:
        # this entry kept a second copy of that dispatch)
        # the plan of this estimator's kind (with its route words) and the state's record (its named values among
        # them: the C library's own named store is gone, lane CAPI-STATE) kept with the state: the caller's handle is
        # the table's word, every later call reads both back; then a specification given as an ESTIMATOR value has its
        # fit-stage values kept (audit-p3-n-mixbayes R1-H) and a lent specification is marked (audit-p3-n-seqss SN2
        # (c)). Lane VERIFY-COVER: these steps moved, unchanged, to core/member_state_ops.mojo `member_state_new_named`
        # (the core verify makes its lanes' states, nested ones included, by it: one copy of the C construction)
        # lane capi-root2 (thin6-g2b J3): a construction given the reserved "__index_base__" (1 from a 1-based language,
        # as a function call takes it) has the schema's POSITION params taken in that base (1 off each element, -1 "no
        # position" kept) and the state answers its positions in it (`index_base`), so no adapter marks or shifts a
        # position param. One compare per value for a construction without it
        var base = _take_index_base(given)
        if base != 0:
            _positions_from_base(e, given, base)  # (ColumnTransformer's entries' column indices with them)
        var handle = 0
        try:
            handle = member_state_new_named(index, given.keys, given.values)
        except error:
            _free_made_all(given)  # (lane wiring-core) a refused construction: its folds splitter goes now, once
            raise error^
        if base != 0:
            member_state_find(handle)[].index_base = base
        if len(given.made) > 0:
            # lane wiring-core (parity-wiring's W6 defect: it lived until the process ended): the folds splitter a
            # FOLD_PAIRS value made is owned by the state that keeps it, freed with it; one length test otherwise
            try:
                _made_owned_by_state(handle, given.made)
            except error:
                try:
                    # (lane w703e) by the made state's own family, as *family below: a class whose construction makes
                    # another class's state was refused by its schema family here and the state stayed live
                    _free(member_state_find(handle)[].family, handle)
                except:
                    pass
                raise error^
        # lane w110f-verify-c-interface (found by the verify at the C interface: the old HostForest lane): *family is THE
        # MADE STATE's family, the word every later call of the state names (`_entry` -> `member_state_at` refuses any
        # other). A construction by name may mint another class's state (RandomForestRegressor.from_arrays
        # makes a RandomForest state, ensemble/host_forest_admit.mojo decision (k); the class's schema family is
        # EXTRA_TREES): it answered the CLASS's schema family, so a C caller's fit, predict and free of that state were
        # refused "state N is not a live ExtraTrees state" (core/member_state_ops.mojo `member_state_new_named` and the
        # old core verify read the state's own family for the same reason). One table read per construction
        _put(family, member_state_find(handle)[].family)
        _put(state, handle)
        _devices_publish_for(handle)
        return CAPI_OK
    except error:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            # lane dev-cpu: device='cpu' (or CPU nested estimators) asked of this GPU library: the CPU library makes it
            return _new_named_forward(forward, what, name, n, keys, kinds, numbers, integers, texts, tuples, handles,
                                      family, state, String(error))
        return _refused(String(error))


#| /* STAGES: each parameter's checks run where the Python surface raises them (capi/mojolearn_estimators.h
#|  * lists the stage per parameter): construct here; fit, fit_x (after X's shape; ABI 8), fit_xy (after X and y) and
#|  * fit_data (after the weights) in mojolearn_member_fit of this state; call (ABI 8) once after a successful fit, its
#|  * refusal raised by the state's next mojolearn_member_call; unfitted_call (ABI 11, MOJOLEARN_STAGE_UNFITTED_CALL)
#|  * checked here, its refusal raised by a call of the state before its first fit (a fit replaces it). */
#| /* NEW from named parameters: keys[i] is a parameter name, its value (kinds[i], numbers[i], integers[i], texts[i],
#|  * tuples[i]); an INT value is integers[i], EXACT (an int64: a random_state above 2**53 keeps every bit), when
#|  * integers is not NULL, else numbers[i] (exact up to 2**53); a FLOAT or BOOL is numbers[i]; a NUMBERS value is the
#|  * integers[i] doubles at tuples[i] (integers is then required); texts may be NULL when no value is TEXT, tuples
#|  * when none is NUMBERS; every array is borrowed for the call. A parameter not given takes its default. A whole number a member
#|  * reads as a float64 word (KMeans n_clusters, ...) is refused at its stage beyond 2**53 in magnitude, never
#|  * rounded. Refusals HERE: an unknown or repeated name (Python's TypeError words), then each construct-stage
#|  * check in the door's order; the fit stages refuse at mojolearn_member_fit (ABI 4). *family receives the member family, *state the new state (as mojolearn_member_new). */
#| int64_t mojolearn_estimator_new_named(const char *name, int64_t n, const char *const *keys,
#|                                       const int64_t *kinds, const double *numbers, const int64_t *integers,
#|                                       const char *const *texts, const double *const *tuples, int64_t *family,
#|                                       int64_t *state);
@export
def mojolearn_estimator_new_named(name: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                                  tuples: Int, family: Int, state: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock (a META construction's): taken in `_new_named`, given back here
    var rc = _new_named(name, n, keys, kinds, numbers, integers, texts, tuples, 0, False, family, state,
                        "mojolearn_estimator_new_named", _FW_NEW_NAMED, lock)
    lock.give()
    return _of_class(rc, name)


#| /* As mojolearn_estimator_new_named, with `handles` for MOJOLEARN_VALUE_ESTIMATOR / _ESTIMATOR_LIST values (handles[i]
#|  * points at the n handles of an ESTIMATOR_LIST value, NULL for every other value; `handles` itself may be NULL when
#|  * no value is a list). A meta-estimator (VotingClassifier, a search, ...) is made here from its nested estimators'
#|  * handles: their values are checked by the meta-estimator's parameters (role, capabilities, fitted or not) in the
#|  * Python class's words, then cloned.
#|  * A SEED PARAMETER (random_state, seed, rng) of any construction, set_params, grid, method or function takes the handle
#|  * of a RandomStream as a MOJOLEARN_VALUE_ESTIMATOR value beside an INT or NONE: each call that needs the seed (a fit, a
#|  * splitter's split, a function given it) draws the stream's next integers(0, 2**31), before any work is split across
#|  * workers; inside a search or a cross-validation function every fit of the estimator draws its own, in the order
#|  * candidate, fold, then the refit. A refused call has used its draws. The state keeps the stream alive: the caller may
#|  * free its handle. Several threads may draw from one stream at once (each draw a place of its own, in the order they
#|  * arrive; none lost or repeated). */
#| int64_t mojolearn_estimator_new_with_handles(const char *name, int64_t n, const char *const *keys,
#|                                              const int64_t *kinds, const double *numbers, const int64_t *integers,
#|                                              const char *const *texts, const double *const *tuples,
#|                                              const int64_t *const *handles, int64_t *family, int64_t *state);
@export
def mojolearn_estimator_new_with_handles(name: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int,
                                         texts: Int, tuples: Int, handles: Int, family: Int,
                                         state: Int) abi("C") -> Int:
    """ABI 9: `mojolearn_estimator_new_named` with `handles` (ESTIMATOR / ESTIMATOR_LIST values: a meta-estimator's
    nested estimators, a splitter as cv, a scorer specification)."""
    var lock = ProcessLockHold(0)  # the process lock (a META construction's): taken in `_new_named`, given back here
    var rc = _new_named(name, n, keys, kinds, numbers, integers, texts, tuples, handles, True, family, state,
                        "mojolearn_estimator_new_with_handles", _FW_NEW_WITH_HANDLES, lock)
    lock.give()
    return _of_class(rc, name)


#| /* ABI 14 (lane core-state, row 28): THE ONE-CALL CONSTRUCTION. As mojolearn_estimator_new_with_handles, then in the SAME
#|  * call the construction's ARRAY BLOCK (the block of mojolearn_member_call_named: n_arrays, array_keys, arrays, ranks,
#|  * shapes, array_dtypes) handed to every method the schema delivers it to (core member_construct_steps: CausalLM's
#|  * weights -> load_state_dict, an optimizer's params -> bind_params, a dict param's method), then, for a class that fits
#|  * on its data (core member_construct_fit: WaveletPacket(data), BatchFeed(batches)), that fit on x (rows x cols of
#|  * x_dtype; x NULL with the fit's arrays in the block). Any refusal frees the state and nothing is answered (*state 0). */
#| int64_t mojolearn_estimator_new_with_block(const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
#|     const double *numbers, const int64_t *integers, const char *const *texts, const double *const *tuples,
#|     const int64_t *const *handles, int64_t n_arrays, const char *const *array_keys, const void *const *arrays,
#|     const int64_t *ranks, const int64_t *const *shapes, const int64_t *array_dtypes, const void *x, int64_t rows,
#|     int64_t cols, int64_t x_dtype, int64_t *family, int64_t *state);
@export
def mojolearn_estimator_new_with_block(name: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int,
                                       texts: Int, tuples: Int, handles: Int, n_arrays: Int, array_keys: Int,
                                       arrays: Int, ranks: Int, shapes: Int, array_dtypes: Int, x: Int, rows: Int,
                                       cols: Int, x_dtype: Int, family: Int, state: Int) abi("C") -> Int:
    """THE ONE-CALL CONSTRUCTION (interface version 14, lane core-state W-CS1, row 28): mojolearn_estimator_new_with_
    handles, then in the same call the construction's ARRAY BLOCK handed to every method the schema delivers it to
    (core/member_construct_steps.mojo `member_construct_steps`: CausalLM's weights -> load_state_dict, an optimizer's
    params -> bind_params, a dict param's method; each through `_call_named_body`, the body of
    mojolearn_member_call_named), then, for a class that fits on its data (`member_construct_fit`: WaveletPacket(data),
    BatchFeed(batches)), that fit on x (rows x cols of x_dtype; x NULL: the fit's arrays in the block). Any refusal
    frees the state and answers *state 0. Once per construction: the member calls the adapters made, minus their C
    crossings."""
    # lane w687 (ABI 17): a DLPack tensor in the block or as x lowered once for the whole construction (`_CallArrays`)
    var given = _CallArrays(x, x_dtype, 0, 0, 0, 0, n_arrays, array_keys, arrays, ranks, shapes, array_dtypes)
    if given.refusal.byte_length() > 0:
        if state != 0:
            _put(state, 0)  # (the refusal rule: *state 0)
        return _refused(given.refusal.copy())
    var homes = CallerHomes()
    var x_at = given.x.data
    var x_word = given.x.word
    if _callers_there(x_at, x_word, 0, 0, 0, 0, n_arrays, given.block.arrays, given.block.dtypes):  # (lane w1452)
        try:
            _callers_built(_estimator_index(name), x_at, x_word, n_arrays, array_keys, given.block.arrays,
                           given.block.ranks, given.block.shapes, given.block.dtypes, homes)
        except error:
            if state != 0:
                _put(state, 0)  # (the refusal rule: *state 0)
            return _of_class(_refused(String(error)), name)
    var rc = _new_with_block_lowered(name, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                     array_keys, given.block.arrays, given.block.ranks, given.block.shapes,
                                     given.block.dtypes, x_at, rows, cols, x_word, family, state)
    _ = homes.kept()  # read through their addresses by the construction above
    _ = given.kept()
    return _of_class(rc, name)


def _new_with_block_lowered(name: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                            tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int,
                            shapes: Int, array_dtypes: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, family: Int,
                            state: Int) -> Int:
    """mojolearn_estimator_new_with_block's body over its lowered arrays (lane w687), unchanged otherwise."""
    var lock = ProcessLockHold(0)  # the construction's process lock (a META's), given back before the delivered steps,
    var rc = _new_named(name, n, keys, kinds, numbers, integers, texts, tuples, handles, True, family, state,
                        "mojolearn_estimator_new_with_block", _FORWARD_WHOLE, lock)
    lock.give()  # which each take it under the new state's rule (`_call_named_body`, mojolearn_member_fit)
    if rc == _FORWARD_WHOLE or rc == _FORWARD_WHOLE_IDENTICAL:
        # lane dev-cpu: device='cpu' (or CPU nested estimators) on a GPU library: the whole one-call construction, its
        # deliveries and its fit run in the CPU column's library beside it (lane dev-cpu-audit: numeric_mode=
        # 'identical' in a fast library: in this column's identical library)
        var to = COLUMN_FORWARD_CPU_LIBRARY if rc == _FORWARD_WHOLE else COLUMN_FORWARD_IDENTICAL_LIBRARY
        try:
            return column_call21(_fwd(_FW_NEW_WITH_BLOCK, "mojolearn_estimator_new_with_block", to), name, n, keys,
                                 kinds, numbers, integers, texts, tuples, handles, n_arrays, array_keys, arrays, ranks,
                                 shapes, array_dtypes, x, rows, cols, x_dtype, family, state)
        except error:
            return _refused(String(error))
    if rc != CAPI_OK:
        return rc
    var fam = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=family)[])
    var st = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=state)[])
    try:
        var index = _entry(fam, st)[].record.index
        ref e = schema_estimator_ref(index)[]
        # lane wire6 (genfix3 G3-5): the steps are read from the class the caller NAMED (a named constructor's params:
        # LanguageModel's `parameters` -> the constructed Sequential's load_registry), the methods from the made state's
        # class; a dict delivery only when a block is given
        var named_index = _estimator_index(name)
        var steps = member_construct_steps(named_index, index, n_arrays > 0)
        # lane wiring-core: these delivering calls pass no keywords, so no FOLD_PAIRS value makes a splitter here
        var no_folds = List[Int]()
        for k in range(len(steps)):  # driver-loop: over the methods the construction delivers its block to (one or two)
            ref m = e.methods[steps[k]]
            var minted = List[Int]()
            var step_lock = ProcessLockHold(0)  # the process lock: under the new state's rule, per delivered step
            rc = _call_named_body(fam, st, m.op,
                                  0, 0, 0, 0,  # x, rows, cols, x_dtype
                                  0, 0, 0, 0,  # y, y_rows, y_cols, y_dtype
                                  0, 0, 0,  # weights, weights_len, weights_dtype
                                  0, 0, 0, 0, 0, 0, 0, 0,  # n_keywords, keywords, kinds, numbers, integers, texts, tuples, handles
                                  n_arrays, array_keys, arrays, ranks, shapes, array_dtypes,
                                  0, 0, 0, 0, 0,  # n_dst, dsts, dst_ranks, dst_shapes, dst_dtypes
                                  m.query + 1, 0, 0, minted, no_folds, step_lock)  # flags (query + 1), value, result
            if len(minted) > 0:
                member_host_free_minted(minted)
            step_lock.give()
            if rc != CAPI_OK:
                break
        # (w2-core-b, from w2-adapters-b item 1: the construction fits on its data only when it is given, x or the
        # block's arrays; WaveletPacket() made with none is fitted later, as the C runner makes it: was a fit of no
        # rows refused "Found array with 0 sample(s)")
        var f = member_construct_fit(index) if (rc == CAPI_OK and (x != 0 or n_arrays > 0)) else -1
        if f >= 0:
            if x != 0:
                # lane capi-root2 (thin7-core FOR 6, g2 #8; was MATLAB Model.m:163-166 / R model.R:736): a construction's
                # data given as a RANK-1 strided descriptor is ONE ROW (WaveletPacket(data): one signal), its 22 words
                # copied once with the shape (1, n) and the row stride 0; a plain x is the rows x cols it states
                var one_row = List[Int64]()
                var fit_x = x
                if (x_dtype & ADMIT_LAYOUT_STRIDED) != 0 and (x_dtype & TABLE_X) == 0:
                    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x)
                    if w[unsafe_offset=2] == 1:
                        one_row = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
                        for a in range(6):  # small-loop(the descriptor's head words)
                            one_row[a] = w[unsafe_offset=a]
                        one_row[2] = 2
                        one_row[6] = 1
                        one_row[7] = w[unsafe_offset=6]
                        one_row[14] = 0
                        one_row[15] = w[unsafe_offset=14]
                        fit_x = Int(one_row.unsafe_ptr())
                # the plain fit on x (no y, weights, classes, flags, fit output or keywords)
                rc = mojolearn_member_fit(fam, st, fit_x, rows, cols, x_dtype,
                                          0, 0, 0, 0,  # y, y_rows, y_cols, y_dtype
                                          0, 0, 0,  # weights, weights_len, weights_dtype
                                          0, 0, 0,  # classes, flags, fit_output
                                          0, 0, 0, 0,  # dst, dst_rows, dst_cols, dst_dtype
                                          0, 0, 0, 0, 0, 0, 0)  # n_keywords, keywords, kinds, numbers, integers, texts, tuples
                _ = len(one_row)  # read through fit_x by the fit above
            else:
                var minted = List[Int]()
                var fit_lock = ProcessLockHold(0)  # the process lock: under the new state's rule
                rc = _call_named_body(fam, st, MEMBER_OP_FIT,
                                      0, 0, 0, 0,  # x, rows, cols, x_dtype
                                      0, 0, 0, 0,  # y, y_rows, y_cols, y_dtype
                                      0, 0, 0,  # weights, weights_len, weights_dtype
                                      0, 0, 0, 0, 0, 0, 0, 0,  # the keywords' eight words
                                      n_arrays, array_keys, arrays, ranks, shapes, array_dtypes,
                                      0, 0, 0, 0, 0,  # no dst block
                                      e.methods[f].fit_output, 0, 0, minted, no_folds,
                                      fit_lock)  # flags (fit_output), value, result
                if len(minted) > 0:
                    member_host_free_minted(minted)
                fit_lock.give()
        if rc != CAPI_OK:
            # the step's refusal (already this thread's last error) is the one reported; the state goes
            try:
                _free(fam, st)
            except:
                pass
            _put(state, 0)
            return rc
        # lane old-python-core r2 F9: CausalLM(plan, weights)'s model is built by its load_state_dict step: its
        # construction's NumericProfileSpeedWarning onto the state's notice channel (one compare for any other family)
        member_state_construction_notices(fam, st)
        return rc
    except error:
        try:
            _free(fam, st)
        except:
            pass
        _put(state, 0)
        return _refused(String(error))


# ---- methods and attributes by name (core/member_schema_run.mojo; lane ADAPTER-GEN)


def _put_or_skip(address: Int, value: Int):
    if address != 0:
        _put(address, value)


#: capi MOJOLEARN_INPUT_ROWS_INDEPENDENT (lane core-forms, T1): the bit mojolearn_estimator_method ors into *inputs for
#: a method whose SchemaMethod.rows_independent is set (core/member_schema_types.mojo SCHEMA_INPUT_ROWS_INDEPENDENT)
comptime _INPUT_ROWS_INDEPENDENT = SCHEMA_INPUT_ROWS_INDEPENDENT


#| /* Method `method` of `estimator` (by name; or, with method NULL, method `index` in 0 .. *count-1; index -1 with
#|  * count != NULL answers the count alone): its name into name_buf, *count the estimator's method count, *op its
#|  * MOJOLEARN_OP_* (FIT for fit, fit_predict, fit_transform: call mojolearn_member_fit; else mojolearn_member_call),
#|  * *fit_output the operation a fit also writes for the training rows (0 none), *inputs a MOJOLEARN_INPUT_* mask,
#|  * *output a MOJOLEARN_OUTPUT_*, *output_dtype its MOJOLEARN_DTYPE_* (-1 for OUTPUT_SELF), *role a MOJOLEARN_ROLE_*,
#|  * *query (ABI 8) -1, or the query word the call passes as mojolearn_member_call's flags = *query + 1.
#|  * Every output pointer may be NULL. An unknown method is refused with Python's AttributeError words; a name_buf
#|  * too short for the whole name (and NUL) is refused and nothing is written. */
#| int64_t mojolearn_estimator_method(const char *estimator, const char *method, int64_t index, char *name_buf,
#|                                    int64_t name_cap, int64_t *count, int64_t *op, int64_t *fit_output,
#|                                    int64_t *inputs, int64_t *output, int64_t *output_dtype, int64_t *role,
#|                                    int64_t *query);
@export
def mojolearn_estimator_method(estimator: Int, method: Int, index: Int, name_buf: Int, name_cap: Int, count: Int,
                               op: Int, fit_output: Int, inputs: Int, output: Int, output_dtype: Int,
                               role: Int, query: Int) abi("C") -> Int:
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var which = index
        if method != 0:
            # (lane w685: the one refusal, a removed name's words naming its new spelling)
            which = schema_method_index(e, _c_text(method))
        elif index == -1 and count != 0:
            _put(count, len(e.methods))
            return CAPI_OK  # the count alone
        elif index < 0 or index >= len(e.methods):
            return _arguments("mojolearn_estimator_method: index " + String(index) + " is not in 0 .. "
                + String(len(e.methods) - 1))
        ref m = e.methods[which]
        _copy_name(m.name, name_buf, name_cap, "the method name")  # a short buffer: refused, nothing written
        _put_or_skip(count, len(e.methods))
        _put_or_skip(op, m.op)
        _put_or_skip(fit_output, m.fit_output)
        # lane core-forms (T1): MOJOLEARN_INPUT_ROWS_INDEPENDENT or-ed in where the schema states each output row is a
        # function of its own input row and the fitted state alone (a new bit: every reader tests bits, none changes)
        # (lane w937a) MOJOLEARN_INPUT_CHANGES_STATE likewise, where a call of the method changes its estimator
        # (lane w1439) MOJOLEARN_INPUT_CHANGES_STATE_WHEN where it changes it under one setting alone (one length test)
        _put_or_skip(inputs, m.inputs | (_INPUT_ROWS_INDEPENDENT if m.rows_independent else 0)
                     | (SCHEMA_INPUT_CHANGES_STATE if m.changes_state else 0)
                     | (SCHEMA_INPUT_CHANGES_STATE_WHEN if m.changes_when_param.byte_length() > 0 else 0))
        _put_or_skip(output, m.output)
        _put_or_skip(output_dtype, m.output_dtype)
        _put_or_skip(role, m.role)
        _put_or_skip(query, m.query)  # ABI 8: -1 none; else mojolearn_member_call's flags = query + 1
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* Fitted attribute `attribute` of `estimator` (by name; or by index as above): its name, *count the estimator's
#|  * attribute count, *rank (0 a scalar, 1 a vector, 2 a matrix) and *dtype (MOJOLEARN_DTYPE_*; -1: the dtype of the
#|  * fit's labels, "classes_", which mojolearn_estimator_attribute answers per state); a name_buf too
#|  * short for the whole name is refused, nothing written. ABI 10: *rank -2 for an attribute whose rank a setting decides
#|  * (ask the state: mojolearn_estimator_attribute_shape). */
#| int64_t mojolearn_estimator_attribute_info(const char *estimator, const char *attribute, int64_t index,
#|                                            char *name_buf, int64_t name_cap, int64_t *count, int64_t *rank,
#|                                            int64_t *dtype);
@export
def mojolearn_estimator_attribute_info(estimator: Int, attribute: Int, index: Int, name_buf: Int, name_cap: Int,
                                       count: Int, rank: Int, dtype: Int) abi("C") -> Int:
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var which = index
        if attribute != 0:
            which = schema_attribute_index(e, _c_text(attribute))  # the core's one refusal (thin6-g3 T11)
        elif index == -1 and count != 0:
            _put(count, len(e.attributes))
            return CAPI_OK  # the count alone
        elif index < 0 or index >= len(e.attributes):
            return _arguments("mojolearn_estimator_attribute_info: index " + String(index) + " is not in 0 .. "
                + String(len(e.attributes) - 1))
        ref a = e.attributes[which]
        _copy_name(a.name, name_buf, name_cap, "the attribute name")  # a short buffer: refused, nothing written
        _put_or_skip(count, len(e.attributes))
        # ABI 10 (decision (f)): an attribute whose rank a setting decides (GaussianMixture covariances_) answers -2:
        # ask the state (mojolearn_estimator_attribute_shape)
        # ABI 11 (audit-p3-n-rand N-1): an attribute whose value is Python's None answers rank 0, dtype NONE
        var none = a.source == SCHEMA_ATTR_NONE
        _put_or_skip(rank, 0 if none else (-2 if a.rank_at >= 0 else a.rank))
        # w2-core-b item 1: a uint8 attribute that is not a list of byte strings is a flag: BOOL, as the read answers
        var flag = a.dtype == MEMBER_U8 and a.ragged_block < 0
        _put_or_skip(dtype, CAPI_DTYPE_NONE if none else (_MEMBER_BOOL_WORD if flag else a.dtype))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* READ fitted attribute `attribute` (e.g. "cluster_centers_", "coef_", "n_features_in_", "classes_") of a fitted
#|  * `state` of `estimator` (its family's state; of that estimator's own kind, else refused): *rows, *cols, *dtype
#|  * receive its shape and stored dtype (a scalar is 1 x 1; a vector 1 x n); with dst != NULL it is COPIED into dst:
#|  * dst_dtype -1 as stored, dense row-major, dst_bytes >= rows * cols * element size; else in the dtype dst_dtype
#|  * names (MOJOLEARN_DTYPE_F32 / _F64 / _I32 / _I64, or-ed with MOJOLEARN_LAYOUT_COLUMN_MAJOR for a column-major
#|  * matrix; ABI 6), dst_bytes >= rows * cols of that dtype (else refused, nothing written). Call with dst NULL to
#|  * size, then again to copy (as mojolearn_member_export). An unfitted state is refused in the member's words.
#|  * SIZING BY DTYPE (lane P3-W1B, core/member_schema_run.mojo): a TEXT attribute (*dtype MOJOLEARN_DTYPE_TEXT) is
#|  * rows 1 x cols = its BYTE COUNT (every value's UTF-8 bytes and its NUL): dst_bytes >= cols, copied as stored only
#|  * (dst_dtype -1 or MOJOLEARN_DTYPE_TEXT; another is refused in words). A FLAG attribute (a Python bool or a bool
#|  * array, stored one byte 0 or 1 per element) answers *dtype MOJOLEARN_DTYPE_BOOL (Wave 2 below) and is copied as stored
#|  * only (dst_dtype -1, one byte an element; a converted dtype is refused in the converter's words): the adapter reads
#|  * each byte as its language's boolean (nonzero = true), a change of type, not a computation. *dtype
#|  * MOJOLEARN_DTYPE_U8 is NUMBERS, never a flag (an item of a list of byte strings: its bytes, read as the language's
#|  * uint8 / byte vector). A held scalar (n_features_in_, ...) is 1 x 1 of
#|  * int64. ABI 11 (audit-p3-n-rand N-1): an attribute whose value is Python's None (a copula's always-None theta_, ...)
#|  * answers *rows 0, *cols 0, *dtype MOJOLEARN_DTYPE_NONE, fitted or not, and copies nothing (dst may be NULL): the
#|  * adapter answers its language's null (None, NULL, nothing, nil, std::nullopt).
#|  * ABI 15 (lane core-forms, B6; same bump): MOJOLEARN_LAYOUT_COLUMN_MAJOR at ANY RANK: an attribute of rank above 2
#|  * (mojolearn_estimator_attribute_shape_n's rank: a GaussianMixture's covariances_, a Conv2d weight_) read with the flag
#|  * is written in the column-major order of ITS extents (the first axis fastest), once, by the core (no adapter reorders
#|  * after the copy); a rank-2 read as before.
#|  * Wave 2 (one rule for flag attributes; signature unchanged): a BYTE attribute answers *dtype MOJOLEARN_DTYPE_BOOL
#|  * (16), the kind mojolearn_estimator_attribute_form / _present answer for it, here, in mojolearn_estimator_attribute_item
#|  * / _item_shaped and in mojolearn_estimator_attribute_info; the bytes are the same one byte 0 / 1 an element. A list of
#|  * byte strings (LMTokenizer tokens) stays MOJOLEARN_DTYPE_U8. */
#| int64_t mojolearn_estimator_attribute(const char *estimator, int64_t state, const char *attribute, void *dst,
#|                                       int64_t dst_bytes, int64_t dst_dtype, int64_t *rows, int64_t *cols,
#|                                       int64_t *dtype);
@export
def mojolearn_estimator_attribute(estimator: Int, state: Int, attribute: Int, dst: Int, dst_bytes: Int,
                                  dst_dtype: Int, rows: Int, cols: Int, dtype: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_attribute_locked(estimator, state, attribute, dst, dst_bytes, dst_dtype, rows, cols, dtype,
                                         lock)
    lock.give()
    return rc


def _estimator_attribute_locked(estimator: Int, state: Int, attribute: Int, dst: Int, dst_bytes: Int,
                                dst_dtype: Int, rows: Int, cols: Int, dtype: Int, mut lock: ProcessLockHold) -> Int:
    if rows == 0 or cols == 0 or dtype == 0:
        return _arguments("mojolearn_estimator_attribute: rows, cols and dtype must not be NULL")
    if state == 0:
        return _arguments("mojolearn_estimator_attribute: state is 0 (make one with mojolearn_estimator_new_named)")
    if attribute == 0:
        return _arguments("mojolearn_estimator_attribute: attribute is NULL")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var wanted = _c_text(attribute)
        var which = schema_attribute_find(e, wanted)
        if which < 0 and wanted != SCHEMA_FEATURE_NAMES_ATTRIBUTE and wanted != MODEL_SHA256_ATTRIBUTE:
            _ = schema_attribute_index(e, wanted)  # raises: the core's one refusal (thin6-g3 T11)
        var entry = _entry_read(e, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's attribute (one compare)
            return column_call9(_fwd(_FW_ATTRIBUTE, "mojolearn_estimator_attribute", entry[].library), estimator, state, attribute, dst,
                                dst_bytes, dst_dtype, rows, cols, dtype)
        _state_hold(entry, state, lock)
        # `attr`, never `read` (AGENTS.md part 6, 2026-12-06: the parser still claims the word). Interface version 14
        # (lane core-admission W-ADM8): "feature_names_in_" of a class whose schema has none is the kept names;
        # (audit deleted-api-audit P2) "model_sha256" the SHA-256 of the state's model file bytes (core/model_sha256.mojo)
        var attr = (schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which) if which >= 0
                    else (model_sha256_read(entry[].plan, entry[].record, entry[].state)
                          if wanted == MODEL_SHA256_ATTRIBUTE else schema_feature_names_read(entry[].record)))
        if attr.none:
            # ABI 11 (audit-p3-n-rand N-1): Python's None (SCHEMA_ATTR_NONE): rows 0, cols 0, dtype NONE, nothing
            # copied (dst may be NULL), fitted or not
            _put(rows, 0)
            _put(cols, 0)
            _put(dtype, CAPI_DTYPE_NONE)
            return CAPI_OK
        _put(rows, attr.rows)
        _put(cols, attr.cols)
        # ABI 9: NUL-ended UTF-8 values answer TEXT; w2-core-b: a uint8 flag read BOOL, as its presented read
        _put(dtype, schema_attribute_read_dtype(attr, which >= 0 and e.attributes[which].ragged_block >= 0))
        if dst != 0:
            var nd_done = False
            if (dst_dtype >= 0 and (dst_dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and which >= 0 and not attr.text
                    and not attr.held and attr.rows > 1 and attr.cols > 1):
                # lane core-forms (B6; was MATLAB `ml_reorder`'s element copy after the core's): a column-major read of
                # an attribute of rank above 2 written in the column-major order of ITS extents, once, by the core (a
                # rank-2 read is member_convert's column pass below). One shape read, only for a column-major matrix read
                nd_done = _attribute_column_major_nd(entry, e, which, attr, dst, dst_bytes, dst_dtype)
            if not nd_done:
                schema_attribute_copy(attr, dst, dst_bytes, dst_dtype)  # dst_dtype -1: as stored (ABI 6)
            if which >= 0 and e.attributes[which].positions and entry[].index_base != 0:
                # lane wiring-core: the state's index base added to a read of positions, once, in the caller's dst
                _add_base(dst, attr.rows * max(attr.cols, 1),
                          dst_dtype if dst_dtype >= 0 else attr.dtype, entry[].index_base)
        return CAPI_OK
    except error:
        return _refused(String(error))


#: MOJOLEARN_DTYPE_BOOL (core/member_abi.mojo MEMBER_BOOL 16), restated for B6's byte-matrix test
comptime _MEMBER_BOOL_WORD = 16


def _attribute_column_major_nd(entry: MemberStatePtr, e: SchemaEstimator, which: Int, attr: SchemaAttributeRead,
                               dst: Int, dst_bytes: Int, dst_dtype: Int) raises -> Bool:
    """Lane core-forms (B6): attribute `which` read COLUMN-MAJOR at its full rank when that rank is above 2
    (core/member_schema_run.mojo `schema_attribute_shape`: a rank-3 attribute's extents, a "shape_block" attribute's up
    to 8), by core/result_store.mojo `column_major_nd_copy` in the caller's dtype, and a uint8 / bool matrix; False
    (nothing written) for a real matrix or vector, which member_convert's column pass writes. The read's row-major words are taken as they are (a strided
    read copied contiguous once first). A buffer too small is refused before anything is written. Once per such read."""
    var wanted = dst_dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    # (a uint8 / bool matrix too: member_convert's column pass takes the four reals, as result_copy's rule)
    var byte_dtype = wanted == MEMBER_U8 or wanted == _MEMBER_BOOL_WORD
    # audit adopt-r-matlab: a matrix of any other dtype read AS STORED that the column pass does not take (int8, int16,
    # uint16, uint32, uint64, datetime ns) goes through the same N-d pass by element size: was MATLAB's gateway reading
    # it row-major and reordering it, a second copy
    if wanted == attr.dtype and wanted != MEMBER_F32 and wanted != MEMBER_F64 and wanted != MEMBER_I32 and (
            wanted != MEMBER_I64) and result_item_bytes(wanted) > 0:
        byte_dtype = True
    var shape = schema_attribute_shape(entry[].plan, entry[].record, entry[].state, e, which)
    if shape[0] <= 2 and not byte_dtype:
        return False
    if shape[0] <= 2:
        shape = [2, attr.rows, attr.cols]
    _copy_column_major_nd(attr, shape, dst, dst_bytes, wanted, e.name + "." + e.attributes[which].name)
    return True


def _copy_column_major_nd(attr: SchemaAttributeRead, shape: List[Int], dst: Int, dst_bytes: Int, wanted: Int,
                          what: String) raises:
    """`attr`'s row-major words into `dst` in the column-major order of `shape` ([rank, extent 0, ...]), as `wanted`:
    the one body for a whole attribute (`_attribute_column_major_nd`) and a list item (lane w711). THE BOUND of the pass
    is the extents' product (lane w711a; was rows x cols, 0 for a vector kept with no column count): as many elements
    as the read holds, at most, and as `dst` holds."""
    var item = result_item_bytes(wanted)
    if item == 0:
        raise Error("TypeError: mojolearn core: an attribute is read column-major as float32, float64, int32, int64, "
            + "uint8 or bool, not dtype " + String(wanted))
    var count = 1
    var extents = List[Int](capacity=shape[0])
    for a in range(shape[0]):  # small-loop(the attribute's axes: at most 8)
        var extent = shape[1 + a] if 1 + a < len(shape) else 1
        extents.append(extent)
        count = checked_mul(count, extent, "an attribute's extents")
    if count > attr.rows * max(attr.cols, 1):
        raise Error("ValueError: mojolearn core: " + what + " holds " + String(attr.rows * max(attr.cols, 1))
            + " values; its stated shape holds " + String(count))
    if dst_bytes < count * item:
        raise Error("ValueError: mojolearn core: the attribute needs " + String(count * item) + " bytes, dst holds "
            + String(dst_bytes))
    var src_item = attr.element_bytes()
    var contiguous = List[UInt8]()
    var src = Int(attr.owned.unsafe_ptr()) if len(attr.owned) > 0 else attr.data
    if len(attr.owned) == 0 and attr.stride != attr.cols:
        contiguous = List[UInt8](length=count * src_item, fill=UInt8(0))
        # (not published: only its reordered copy below leaves, passed once into the caller's dst)
        schema_attribute_copy(attr, Int(contiguous.unsafe_ptr()), len(contiguous), -1, publish=False)
        src = Int(contiguous.unsafe_ptr())
    column_major_nd_copy(src, attr.dtype, src_item, extents, dst, wanted, what)
    _ = nan_canon_words(dst, wanted, count)  # the publishing pass: the one NaN word (core/nan_canon.mojo)
    _ = len(contiguous)  # read through `src` above
    _ = len(attr.owned)


# `_add_base` (THE INDEX BASE added once to a read's positions) is core/index_base.mojo `index_base_add`, imported
# above under its old name (lane split-coremove, 2026-12-08: moved unchanged so a native check drives the fault arm).


def _outputs_add_base(entry: MemberStatePtr, op: Int, method_query: Int, dst: MemberMatrix, second: MemberMatrix,
                      mut kept: List[ResultArray]) raises:
    """Lane wiring-core: a call's outputs of positions (SchemaMethod.out_positions bit k) in the state's index base:
    output 0 in the call's dst, output 1 in its second dst, any output kept in the RESULT by its name. Once per call of
    a 1-based state."""
    ref m = schema_estimator_ref(entry[].record.index)[].methods[_method_index(entry[].record, op, method_query)]
    var pos = m.out_positions
    if pos == 0:
        return
    var base = entry[].index_base
    if (pos & 1) != 0 and dst.data != 0:
        _add_base(dst.data, dst.rows * max(dst.cols, 1), dst.dtype, base)
    if (pos & 2) != 0 and second.data != 0:
        _add_base(second.data, second.rows * max(second.cols, 1), second.dtype, base)
    if m.fold_pairs:
        # lane thin2-core (THE PAIRS FORM): the window's (train, test) pairs "<j>.0" / "<j>.1" are the positions
        # outputs' rows, cut by the core under new names: every public field takes the base (the "@" nesting fields
        # never). Once per window call of a 1-based state
        if (pos & 1) != 0:
            for f in range(len(kept)):  # small-loop(the RESULT's fields: two per split of the window)
                if not kept[f].name.startswith("@"):
                    _add_base(Int(kept[f].data.unsafe_ptr()), kept[f].count(), kept[f].dtype, base)
        return
    for k in range(len(m.out_names)):  # small-loop(the method's outputs: a handful)
        if ((pos >> k) & 1) == 0:
            continue
        for f in range(len(kept)):  # small-loop(the RESULT's fields)
            if kept[f].name == m.out_names[k]:
                _add_base(Int(kept[f].data.unsafe_ptr()), kept[f].count(), kept[f].dtype, base)


def _positions_from_base(e: SchemaEstimator, mut named: _Named, base: Int) raises:
    """Lane capi-root2 (J3): the construction's values of the params the schema marks "positions" taken from index
    base `base` to the core's 0 (each element less `base`; -1, no position in every base, kept). Once per construction
    given a base: a scan of the values against the estimator's params. (2026-12-16) With ColumnTransformer's
    `transformers` columns (core/meta_make_names.mojo `meta_columns_based`, one compare per value for every other
    estimator), so set_params takes them as the construction does (was: the construction only; a 1-based caller's
    set_params(transformers = ...) read its columns one off)."""
    _positions_from_base_of(e.params, named, base)
    if len(e.alias_names) > 0:
        _aliased_positions_from_base(e, named, base)
    meta_columns_based(e.name, named.values, named.keys.copy(), base)


def _aliased_positions_from_base(e: SchemaEstimator, mut named: _Named, base: Int) raises:
    """(audit w1057a) The values given under a parameter's ALIAS (core/member_param_aliases.mojo, which resolves the
    names after this) taken from `base` as the parameter's own are: a 1-based caller's categorical_feature = c(1) was
    read as column 1 counted from 0, the next column. Once per construction or set_params of a class with aliases given
    a base."""
    for i in range(len(named.keys)):  # small-loop(the call's named values)
        var at = -1
        for k in range(len(e.alias_names)):  # small-loop(the class's aliases)
            if e.alias_names[k] == named.keys[i]:
                at = e.alias_params[k]
        for j in range(len(named.shifted)):  # small-loop(the values given BASE1: none or a few)
            if named.shifted[j] == named.keys[i]:
                at = -1  # already taken from base 1
        if at >= 0:
            _leaf_from_base(e.params[at], named.values[i], named.keys[i], base)


def _leaf_from_base(leaf: SchemaParam, mut value: SchemaValue, name: String, base: Int) raises:
    """One given value of the param `leaf`, given under `name`, taken from `base` when the schema marks it "positions"
    or "positions_keys"."""
    if leaf.positions:
        _position_value_from_base(value, name, base, leaf.none_number == -1.0, leaf.positions_text)
    elif leaf.positions_keys:
        _position_keys_from_base(value, name, base)  # (w408a)


def _positions_from_base_of(params: List[SchemaParam], mut named: _Named, base: Int) raises:
    """`_positions_from_base`'s body over a param list: an estimator's, a function's, or (lane core11, thin9-g2 FOR
    core11 1) a METHOD's keyword params, so a 1-based state's method positions are shifted by the core and no adapter
    marks a value MOJOLEARN_VALUE_BASE1. Once per call given a base.
    (2026-12-16) A given element with no position in the caller's base (a 1-based caller's 0 or a negative; -1 too,
    unless -1 is the param's None, id_col's) is refused in words naming the param, never turned into -1 ("none") or
    Python's last row (core/index_base.mojo `index_base_given_ok`)."""
    for i in range(len(named.keys)):  # small-loop(the construction's named values)
        var positions = False
        var none_kept = False
        var text_refused = String("")
        var keys_only = False
        for j in range(len(params)):  # small-loop(the params)
            if params[j].name == named.keys[i] and params[j].positions:
                positions = True
                none_kept = params[j].none_number == -1.0
                text_refused = params[j].positions_text.copy()
            elif params[j].name == named.keys[i] and params[j].positions_keys:
                keys_only = True  # (w408a) a numeric-keyed dict's keys alone (monotone_constraints {column: sign})
        for j in range(len(named.shifted)):  # small-loop(the values given BASE1: none or a few)
            if named.shifted[j] == named.keys[i]:
                positions = False  # lane core-audit3: already taken from base 1 by `_c_named_into` (no double shift)
                keys_only = False
        if keys_only:
            _position_keys_from_base(named.values[i], named.keys[i], base)
        if not positions:
            continue
        _position_value_from_base(named.values[i], named.keys[i], base, none_kept, text_refused)


def _position_keys_from_base(mut value: SchemaValue, name: String, base: Int) raises:
    """(2026-12-16, w408a) The KEYS of a DICT value with numeric keys (`keys` empty: `numbers` its n keys then its n
    values) of a param whose keys alone are positions (SchemaParam.positions_keys: GBDT's monotone_constraints
    {column: sign} from Julia's or MATLAB's numeric map), taken from index base `base` once, each checked
    (`_given_position`); the values and every other form (a list of signs by place, text keys naming features) are
    left as given. Was: such keys were read 0-based from a 1-based caller, constraining the next column. Once per
    such value of a call given a base."""
    if value.kind != SCHEMA_VALUE_DICT or len(value.keys) > 0:
        return
    var n = len(value.numbers) // 2
    for k in range(n):  # small-loop(the dict's keys)
        _given_position(name, value.numbers[k], base, False)
        value.numbers[k] -= Float64(base)


def _tree_positions_moved(mut value: SchemaValue, by: Int):
    """(lane w1089) The number nodes of a nested value of positions moved by `by` (an index base added or taken off);
    -1, no position in every base, kept. Once per such value of a call or read in a base."""
    for j in range(len(value.numbers)):  # small-loop(the value's nodes)
        var kind = Int(value.exact[2 * j]) & 255
        if kind == SCHEMA_VALUE_INT and value.exact[2 * j + 1] != -1:
            value.exact[2 * j + 1] += Int64(by)
            value.numbers[j] = Float64(value.exact[2 * j + 1])
        elif kind == SCHEMA_VALUE_FLOAT and value.numbers[j] != -1.0:
            value.numbers[j] += Float64(by)


def _position_value_from_base(mut value: SchemaValue, name: String, base: Int, none_kept: Bool,
                              text_refused: String) raises:
    """ONE given value of a param marked "positions" taken from index base `base` (`_positions_from_base_of`'s body
    per value, and the nested keys' of `_nested_positions_from_base`): a boolean mask kept, a lent view owned, each
    element checked (`_given_position`) and less `base`, -1 kept. Once per such value of a call given a base.
    (w408a; the orchestrator's decision) A TEXT value of a param whose text form counts from 0 by its own format
    (SchemaParam.positions_text: GBDT's interaction_constraints, XGBoost's '[[0, 1], [2, 3]]') is refused in those
    words for a caller of base 1, never read either way silently; a 0-based caller's text passes as before. A WORD
    (audit w1049a: HistGradientBoosting's interaction_cst 'pairwise' and 'no_interactions') writes no list, holds no
    position and is every caller's: only a text that opens a bracket is that form."""
    if (base != 0 and value.kind == SCHEMA_VALUE_TEXT and text_refused.byte_length() > 0
            and value.text.find("[") >= 0):
        raise Error(text_refused)
    if ((value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY)
            and value.integer == Int64(SCHEMA_INTEGERS_BOOLS)):
        # (2026-12-16) a BOOLEAN MASK given to a param that takes a mask or positions (TotalCountNormalizer's columns,
        # mutual_info's discrete_features): its 0 / 1 elements are no positions, never shifted (was: a 1-based
        # caller's mask [1, 0, 1] became [0, -1, 0]). One compare for a position value
        return
    if value.kind == CAPI_VALUE_TREE:
        # (lane w1089) groups given as lists (interaction_constraints): the number nodes are the positions; a node's
        # kind word and a text are none (they were shifted with the rest, which made the value unreadable)
        for j in range(len(value.numbers)):  # small-loop(the value's nodes)
            var node_kind = Int(value.exact[2 * j]) & 255
            if node_kind == SCHEMA_VALUE_INT:
                _given_position(name, Float64(value.exact[2 * j + 1]), base, none_kept)
            elif node_kind == SCHEMA_VALUE_FLOAT:
                _given_position(name, value.numbers[j], base, none_kept)
        _tree_positions_moved(value, -base)
        return
    if value.lent_data != 0 or value.lent_dtype == MEMBER_F32:
        # lane core9 (thin8-g2 FOR core9 3): a 1-based language lends every construction ARRAY; positions are
        # shifted, so the elements are copied once into the value's own words (as `_c_named_into` ignores LENT for a
        # BASE1 value) and the view (or a float32 view's back reference) dropped. Once per construction / set_params
        # given a base, the elements of a position param only
        var owned = lent_owned(value)
        owned.lent_data = 0
        owned.lent_dtype = -1
        owned.lent_count = 0
        owned.integer = 0
        value = owned^
    if value.kind == SCHEMA_VALUE_INT:
        _given_position(name, Float64(value.integer), base, none_kept)
        if value.integer != -1:
            value.integer -= Int64(base)
            value.number -= Float64(base)
    elif value.kind == SCHEMA_VALUE_FLOAT:
        _given_position(name, value.number, base, none_kept)
        if value.number != -1.0:
            value.number -= Float64(base)
    for k in range(len(value.numbers)):  # small-loop(the value's positions)
        _given_position(name, value.numbers[k], base, none_kept)
        if value.numbers[k] != -1.0:
            value.numbers[k] -= Float64(base)
    for k in range(len(value.exact)):  # small-loop(the value's exact positions)
        _given_position(name, Float64(value.exact[k]), base, none_kept)
        if value.exact[k] != -1:
            value.exact[k] -= Int64(base)


def _nested_positions_from_base(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                                mut named: _Named, base: Int, prefix: String) raises:
    """(2026-12-16) A 1-based caller's NESTED keys ("step__param", a search grid's "param" under its estimator,
    `prefix` "estimator__") whose leaf the nested estimator's schema marks "positions", taken from `base` once
    (`_position_value_from_base`), as the leaf's own state takes it (was: sent down unshifted, so
    set_params(pipeline, combat__batch_col = 2) or a grid of a position param read one off). `keys` / `values`: the
    state's record. One "__" scan per key of a 1-based state's set_params or grid; nothing for a 0-based one."""
    for i in range(len(named.keys)):  # small-loop(the call's named values)
        var key = prefix + named.keys[i]
        if key.find("__") < 0:
            continue
        var given_shifted = False
        for j in range(len(named.shifted)):  # small-loop(the values given BASE1: none or a few)
            if named.shifted[j] == named.keys[i]:
                given_shifted = True
        if given_shifted:
            continue
        var found = member_host_nested_param(e, keys, values, key)
        if found[0] < 0:
            continue
        ref leaf = schema_estimator_ref(found[0])[].params[found[1]]
        _leaf_from_base(leaf, named.values[i], named.keys[i], base)


def _has_estimator_param(e: SchemaEstimator) -> Bool:
    """Whether `e` (a search) has the param "estimator", whose params its grid's keys name. One scan of a few params,
    once per grid entry of a 1-based search."""
    for j in range(len(e.params)):  # small-loop(the search's params)
        if e.params[j].name == "estimator":
            return True
    return False


def _given_position(name: String, v: Float64, base: Int, none_kept: Bool) raises:
    """(2026-12-16) One element of a position param a caller of index base `base` gave: refused in words when it names
    no position there (core/index_base.mojo `index_base_given_ok`: a 1-based caller's 0 or negative; -1 unless the
    param's None is -1). A non-whole float is the reader's to refuse. One compare per given element."""
    if v != v or v > 9.0e18 or v < -9.0e18 or v != Float64(Int64(v)):
        return
    if not index_base_given_ok(Int64(v), base, none_kept):
        raise Error("ValueError: mojolearn: " + name + " counts from " + String(base) + " in this language (a position): "
            + "got " + String(Int64(v)) + (", which names no position (its None is -1)" if none_kept else
                                           ", which names no position"))


def _take_classes(mut named: _Named) -> Int:
    """Lane core12 (last-g3 FOR core 4; was lean.c's refusal "a classes count is taken by a fit of mojolearn_member_fit"):
    a named call's reserved INT "__classes__", the fit's class count (y int32 codes 0 .. count-1: classes the codes may
    not all show, as mojolearn_member_fit's `classes`), taken out of the values the method reads; 0 when not given. A
    count below 1 is no count. One compare per value."""
    for i in range(len(named.keys)):  # small-loop(the call's named values)
        if named.keys[i] == "__classes__":
            var count = Int(named.values[i].number) if named.values[i].kind == SCHEMA_VALUE_FLOAT else Int(
                named.values[i].integer)
            _ = named.keys.pop(i)
            _ = named.values.pop(i)
            return count if count > 0 else 0
    return 0


@always_inline
def _classes_word(count: Int, word: Int) -> Int:
    """A named fit's `call.classes`: the "__classes__" count when given, else `word`: MEMBER_CLASSES_GIVEN (y routed by
    the fit method's schema in core) for the named call, mojolearn_member_fit's own `classes` for that entry's forward
    (audit of lane behind-c-a). Lane core12."""
    return count if count > 0 else word


def _take_index_base(mut named: _Named) -> Int:
    """Lane wiring-core: a function call's index base, the reserved named INT "__index_base__" (1 from a 1-based
    language: Julia, R), taken out of the values the function reads; 0 when not given. One compare per value."""
    for i in range(len(named.keys)):  # small-loop(the call's named values)
        if named.keys[i] == "__index_base__":
            # lane thin2-core (item 7: the raw value read here, never a schema param's resolved final): MATLAB sends a
            # double, which arrives as a FLOAT marked MOJOLEARN_VALUE_UNTYPED whose `integer` word is the mark: the
            # base is the number then (R and Julia send an INT)
            var base = Int(named.values[i].number) if named.values[i].kind == SCHEMA_VALUE_FLOAT else Int(
                named.values[i].integer)
            _ = named.keys.pop(i)
            _ = named.values.pop(i)
            return base
    return 0


def _function_add_base(function: Int, outs: List[FunctionView], result: Int, base: Int) raises:
    """Lane wiring-core: a function's outputs of positions (FunctionOutputSpec.positions) in the caller's index base:
    the caller's dst views (visible outputs in order) and the RESULT's fields by name. Once per call given a base."""
    var plan = function_plan_at(function)
    ref specs = plan[].layout.outputs
    var visible = 0
    for k in range(len(specs)):  # small-loop(the function's outputs)
        if specs[k].hidden:
            continue
        if specs[k].positions:
            if visible < len(outs) and outs[visible].data != 0:
                _add_base(outs[visible].data, outs[visible].rows * max(outs[visible].cols, 1),
                          outs[visible].dtype, base)
            elif result != 0:
                var kept = result_at(result)
                var parts = specs[k].name + "."
                # (an output that holds counts in this call, KDTree's return_length: the entry's empty form field
                # "@values.<name>" says so, as MemberCall.positions_off does of a member's)
                var valued = False
                for f in range(len(kept[].arrays)):  # small-loop(the RESULT's fields)
                    valued = valued or kept[].arrays[f].name == "@values." + specs[k].name
                if valued:
                    visible += 1
                    continue
                for f in range(len(kept[].arrays)):  # small-loop(the RESULT's fields)
                    # (lane capi-root2, thin7-core FOR 3: a listed output's parts "<name>.<i>" (butina's members) take
                    # the base too; "@" fields never match)
                    if kept[].arrays[f].name == specs[k].name or kept[].arrays[f].name.startswith(parts):
                        _add_base(Int(kept[].arrays[f].data.unsafe_ptr()), kept[].arrays[f].count(),
                                  kept[].arrays[f].dtype, base)
        visible += 1


#| /* ABI 15 (lane wiring-core): THE INDEX BASE of a state's position outputs, 0 (the core's, the default) or 1 (a 1-based
#|  * language: Julia, R). The library adds it where it writes an attribute, a method output, a RESULT field or a
#|  * get_param value the schema marks "positions" (the core's "none" word -1 becomes 0). Values a caller GIVES 1-based
#|  * carry MOJOLEARN_VALUE_BASE1 (the library takes 1 off once). A function call takes its base as the reserved named
#|  * INT "__index_base__". No adapter adds or subtracts 1.
#|  * Lane core12: explicit folds (a TREE of (train, test) sides) are taken in the CALL's base: the state's for a method
#|  * call, set_params or a grid, the values' own "__index_base__" for a construction or a function, so no adapter marks a
#|  * folds TREE MOJOLEARN_VALUE_BASE1 (a marked one is still taken once). A method keyword the schema marks "positions"
#|  * (ParameterGrid.__getitem__'s ind) is taken in the state's base likewise.
#|  * Lane core12: mojolearn_member_call_named takes the reserved INT keyword "__classes__" on a fit: its class count (y
#|  * int32 codes 0 .. count-1, as mojolearn_member_fit's `classes`), so a fit with handles or a RESULT form passes it.
#|  * Lane core-audit3: mojolearn_member_fit takes the same keyword (it then overrides `classes`), so a language passes a
#|  * class count the same way on either entry. A value given MOJOLEARN_VALUE_BASE1 is shifted once, never again by the
#|  * state's base. */
#| int64_t mojolearn_estimator_index_base(int64_t state, int64_t base);
@export
def mojolearn_estimator_index_base(state: Int, base: Int) abi("C") -> Int:
    """THE INDEX BASE of a state's position outputs (ABI 15, lane wiring-core): 0 (the core's, the default) or 1 (a
    1-based language: Julia, R), added by the C library where it writes an attribute, a method output or a RESULT field
    the schema marks "positions". The values a caller GIVES 1-based carry MOJOLEARN_VALUE_BASE1 instead. Once per state,
    after its construction (a loaded or handle-valued state too)."""
    if state == 0 or (base != 0 and base != 1):
        return _arguments("mojolearn_estimator_index_base: state is a live handle and base 0 or 1, got "
            + String(state) + ", " + String(base))
    try:
        var entry = member_state_find(state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call2(_fwd(_FW_INDEX_BASE, "mojolearn_estimator_index_base", entry[].library), state, base)
        entry[].index_base = base
        return CAPI_OK
    except error:
        return _refused(String(error))


# ---- ABI 9: several outputs, list attributes, parameters after construction, grids and folds, notices


#| /* Output `index` of method `method` of `estimator`: its name into name_buf, *dtype (MOJOLEARN_DTYPE_*) and *rank (0 a
#|  * number, 1 a vector, 2 a matrix, -1 the estimator itself); *n_outputs the method's output count (index -1 with
#|  * n_outputs != NULL: the count alone). A method of one output answers one output named as the method. Every
#|  * pointer but method may be NULL. Index -2 (MOJOLEARN_INPUT_CHANGES_STATE_WHEN): into name_buf the setting under
#|  * which a call of the method changes its estimator: the parameter's name, then each value that leaves the estimator
#|  * as it was, a newline before each; the empty text for a method without one. */
#| int64_t mojolearn_estimator_method_output(const char *estimator, const char *method, int64_t index, char *name_buf,
#|                                           int64_t cap, int64_t *n_outputs, int64_t *dtype, int64_t *rank);
@export
def mojolearn_estimator_method_output(estimator: Int, method: Int, index: Int, name_buf: Int, cap: Int,
                                      n_outputs: Int, dtype: Int, rank: Int) abi("C") -> Int:
    """Output `index` of method `method` (by name) of `estimator` (spec 2.6): its name, MOJOLEARN_DTYPE_* and rank;
    *n_outputs the method's output count (index -1 with n_outputs: the count alone). A method of one output (every
    method before ABI 9) answers 1 output, named as the method, of its *output_dtype, rank 2 for rows (0 a scalar,
    -1 the estimator itself)."""
    if method == 0:
        return _arguments("mojolearn_estimator_method_output: method is NULL")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var which = schema_method_index(e, _c_text(method))  # (lane w685: the one refusal, as above)
        ref m = e.methods[which]
        var count = len(m.out_names) if len(m.out_names) > 0 else 1
        _put_or_skip(n_outputs, count)
        if index == -1 and n_outputs != 0:
            return CAPI_OK  # the count alone
        if index == -2:
            # lane w1439: the setting under which the method changes its estimator (SchemaMethod.changes_when_param and
            # _not_in), as one text. Asked once a node of a Session for a method that holds the bit
            var when = m.changes_when_param.copy()
            for j in range(len(m.changes_when_not_in)):  # small-loop(the values that leave the estimator as it was)
                when += "\n"
                when += m.changes_when_not_in[j]
            _copy_name(when, name_buf, cap, "the setting under which the method changes its estimator")
            return CAPI_OK
        if index < 0 or index >= count:
            return _arguments("mojolearn_estimator_method_output: index " + String(index) + " is not in 0 .. "
                + String(count - 1))
        if len(m.out_names) == 0:
            _copy_name(m.name, name_buf, cap, "the output name")
            _put_or_skip(dtype, m.output_dtype)
            var one = -1 if m.output == SCHEMA_OUTPUT_SELF else (0 if m.output == SCHEMA_OUTPUT_SCALAR else 2)
            _put_or_skip(rank, one)
            return CAPI_OK
        _copy_name(m.out_names[index], name_buf, cap, "the output name")
        _put_or_skip(dtype, m.out_dtypes[index] if index < len(m.out_dtypes) else -1)
        # lane w933 (round r47): an output of kind "self" in a method's outputs list IS the estimator itself: rank -1,
        # as this entry's own words say and as the one-output form above answers. It was the list's rank word, 0 (a
        # number), so a Session's estimator node took set_weights / load_state_dict / eval of a layer for a method
        # that answers a number and gave the next call no state. One compare per asked output
        var rank_word = m.out_ranks[index] if index < len(m.out_ranks) else -1
        if m.out_kind(index) == SCHEMA_OUT_SELF:
            rank_word = -1
        _put_or_skip(rank, rank_word)
        return CAPI_OK
    except error:
        return _refused(String(error))


def _attribute_index(e: SchemaEstimator, attribute: Int) raises -> Int:
    """The index of `e`'s attribute `attribute` (Python's AttributeError words for an unknown one). Once per
    attribute read. The refusal is the core's one (core/member_schema_run.mojo `schema_attribute_index`)."""
    return schema_attribute_index(e, _c_text(attribute))


#: capi MOJOLEARN_ITEMS_REFUSE (lane core-forms, R13): *items given as this asks a refusal for an attribute that is no list
comptime _ITEMS_REFUSE = CAPI_ITEMS_REFUSE


#| int64_t mojolearn_estimator_attribute_items(const char *estimator, int64_t state, const char *attribute,
#|                                             int64_t *items);
@export
def mojolearn_estimator_attribute_items(estimator: Int, state: Int, attribute: Int, items: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_attribute_items_locked(estimator, state, attribute, items, lock)
    lock.give()
    return rc


def _estimator_attribute_items_locked(estimator: Int, state: Int, attribute: Int, items: Int,
                                      mut lock: ProcessLockHold) -> Int:
    """*items: the item count of LIST attribute `attribute` of a fitted `state` (coefs_, category_count_), -1 for an
    attribute that is not a list (read it with mojolearn_estimator_attribute). Spec 2.6."""
    if items == 0 or attribute == 0:
        return _arguments("mojolearn_estimator_attribute_items: attribute and items must not be NULL")
    if state == 0:
        return _arguments("mojolearn_estimator_attribute_items: state is 0 (a fitted state)")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var which = _attribute_index(e, attribute)
        var entry = _entry_read(e, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call4(_fwd(_FW_ATTRIBUTE_ITEMS, "mojolearn_estimator_attribute_items", entry[].library), estimator, state,
                                attribute, items)
        _state_hold(entry, state, lock)
        # lane core-forms (R13 and its Go / C++ twins: each adapter built its own words for a read that is no list,
        # three texts for one misuse): *items given as MOJOLEARN_ITEMS_REFUSE (-2) asks the core to refuse an attribute
        # that is not a list, in one text (Rust's, the one naming class and attribute), instead of answering -1.
        # One read of the word the caller passes
        var refuse = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=items)[]) == _ITEMS_REFUSE
        var count = schema_attribute_items(entry[].plan, entry[].record, entry[].state, e, which)
        if count < 0 and refuse:
            raise Error("TypeError: " + e.name + "." + e.attributes[which].name + " is not a list attribute")
        _put(items, count)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_estimator_attribute_form(const char *estimator, int64_t state, const char *attribute, int64_t *form);
@export
def mojolearn_estimator_attribute_form(estimator: Int, state: Int, attribute: Int, form: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_attribute_form_locked(estimator, state, attribute, form, lock)
    lock.give()
    return rc


def _estimator_attribute_form_locked(estimator: Int, state: Int, attribute: Int, form: Int,
                                     mut lock: ProcessLockHold) -> Int:
    """THE PRESENTED FORM of a fitted attribute (interface version 14, lane core-labels-out W3, rows 8 and 9;
    core/member_present.mojo `member_present_attribute`): form[6] = kind (MOJOLEARN_PRESENT_*), rank, extent0,
    extent1, extent2, dtype. "feature_names_in_" of a class whose schema has none (core-admission row 32): a TEXT list
    of the kept names. Once per first read after a fit."""
    if form == 0 or attribute == 0:
        return _arguments("mojolearn_estimator_attribute_form: attribute and form must not be NULL")
    if state == 0:
        return _arguments("mojolearn_estimator_attribute_form: state is 0 (a fitted state)")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var wanted = _c_text(attribute)
        var which = schema_attribute_find(e, wanted)
        var entry = _entry_read(e, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call4(_fwd(_FW_ATTRIBUTE_FORM, "mojolearn_estimator_attribute_form", entry[].library), estimator, state,
                                attribute, form)
        _state_hold(entry, state, lock)
        var answer: List[Int]
        if which < 0 and wanted == SCHEMA_FEATURE_NAMES_ATTRIBUTE:
            var names = schema_feature_names_read(entry[].record)  # Python's AttributeError when none were kept
            _ = names.rows
            answer = [PRESENT_TEXTS, 1, len(entry[].record.feature_names), 0, 0, SCHEMA_DTYPE_TEXT]
        elif which < 0 and wanted == MODEL_SHA256_ATTRIBUTE:
            # (audit deleted-api-audit P2) one text value: core/model_sha256.mojo (the save's refusal
            # words for a class with no model file or an unfitted state, asked here so the form answers as the read)
            var digest = model_sha256_read(entry[].plan, entry[].record, entry[].state)
            _ = digest.rows
            answer = [PRESENT_TEXTS, 1, 1, 0, 0, SCHEMA_DTYPE_TEXT]  # every TEXT read's form: a list of one value
        else:
            if which < 0:
                _ = schema_attribute_index(e, wanted)  # raises: the core's one refusal (thin6-g3 T11)
            if e.attributes[which].container != 0 and schema_attribute_given_text(
                    entry[].record, e, which).byte_length() > 0:
                # lane core10 (mechanism 9): a container attribute held only for some forms of its parameter answers
                # the parameter as given (Conv padding='same'), a RESULT of one text field (member_container_result);
                # was python_capi `_Contained`'s AttributeError -> get_params fallback. Only a when_word attribute scans
                answer = [PRESENT_RESULT, 0, 1, 0, 0, SCHEMA_DTYPE_TEXT]
            else:
                answer = member_present_attribute(entry[].plan, entry[].record, entry[].state, e, which)
            if (e.attributes[which].container != 0 or attribute_sparse_now(entry[].record, e.attributes[which])) and (
                    answer[0] != PRESENT_NONE):
                # lane adapters-thin (rows 3-5): a container attribute is read with mojolearn_estimator_result (the
                # core's nested RESULT); its None stays PRESENT_NONE. One compare for every other attribute
                # (lane w1107: and coef_ after `sparsify`, a CSR record)
                answer[0] = PRESENT_RESULT
        var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=form)
        for k in range(6):  # small-loop(the six form words)
            out[unsafe_offset=k] = Int64(answer[k])
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* Item `item` (0 .. items-1) of a LIST attribute, read as mojolearn_estimator_attribute reads a whole attribute
#|  * (*rows, *cols, *dtype; copied into dst when dst != NULL; dst_dtype -1 as stored). A TEXT attribute
#|  * (MOJOLEARN_DTYPE_TEXT) is its UTF-8 values, each followed by a NUL byte: rows 1, cols its byte count (one class of
#|  * a TEXT classes_: its bytes and one NUL). */
#| int64_t mojolearn_estimator_attribute_item(const char *estimator, int64_t state, const char *attribute,
#|                                            int64_t item, void *dst, int64_t dst_bytes, int64_t dst_dtype,
#|                                            int64_t *rows, int64_t *cols, int64_t *dtype);
@export
def mojolearn_estimator_attribute_item(estimator: Int, state: Int, attribute: Int, item: Int, dst: Int,
                                       dst_bytes: Int, dst_dtype: Int, rows: Int, cols: Int,
                                       dtype: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_attribute_item_locked(estimator, state, attribute, item, dst, dst_bytes, dst_dtype, rows,
                                              cols, dtype, lock)
    lock.give()
    return rc


def _estimator_attribute_item_locked(estimator: Int, state: Int, attribute: Int, item: Int, dst: Int,
                                     dst_bytes: Int, dst_dtype: Int, rows: Int, cols: Int,
                                     dtype: Int, mut lock: ProcessLockHold) -> Int:
    """Item `item` of LIST attribute `attribute` of a fitted `state`, as mojolearn_estimator_attribute reads a whole
    attribute: *rows, *cols, *dtype (MOJOLEARN_DTYPE_TEXT for NUL-ended UTF-8 values), copied into dst when given.
    Spec 2.6."""
    if rows == 0 or cols == 0 or dtype == 0 or attribute == 0:
        return _arguments("mojolearn_estimator_attribute_item: attribute, rows, cols and dtype must not be NULL")
    if state == 0:
        return _arguments("mojolearn_estimator_attribute_item: state is 0 (a fitted state)")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var which = _attribute_index(e, attribute)
        var entry = _entry_read(e, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call10(_fwd(_FW_ATTRIBUTE_ITEM, "mojolearn_estimator_attribute_item", entry[].library), estimator, state,
                                 attribute, item, dst, dst_bytes, dst_dtype, rows, cols, dtype)
        _state_hold(entry, state, lock)
        var attr = schema_attribute_item(entry[].plan, entry[].record, entry[].state, e, which, item)
        _put(rows, attr.rows)
        _put(cols, attr.cols)
        _put(dtype, schema_attribute_read_dtype(attr, e.attributes[which].ragged_block >= 0))  # (a flag item BOOL)
        if dst != 0:
            schema_attribute_copy(attr, dst, dst_bytes, dst_dtype)
            _item_add_base(entry, e, which, attr, dst, dst_dtype)
        return CAPI_OK
    except error:
        return _refused(String(error))


def _item_add_base(entry: MemberStatePtr, e: SchemaEstimator, which: Int, attr: SchemaAttributeRead, dst: Int,
                   dst_dtype: Int):
    """(2026-12-16) An item of a LIST attribute the schema marks "positions" (Bagging's estimators_samples_ /
    estimators_features_, an index's list_indices_) in the state's index base, as mojolearn_estimator_attribute
    writes a whole attribute (was: the item read 0-based for R, which reads list items here, while the same
    attribute through mojolearn_estimator_present came in R's base). One compare for every other read."""
    if which >= 0 and e.attributes[which].positions and entry[].index_base != 0:
        _add_base(dst, attr.rows * max(attr.cols, 1), dst_dtype if dst_dtype >= 0 else attr.dtype,
                  entry[].index_base)


# ---- ABI 10: attribute shapes, handle-valued attributes, clone (decisions (d), (e), (f))


#| /* ABI 10 (decision (f)): THE RUN-TIME SHAPE of attribute `attribute` of `state`: *rank (0 .. 3) and extents[0 .. 2]
#|  * (the unused ones 0). For an attribute whose rank a setting decides (mojolearn_estimator_attribute_info answers *rank
#|  * -2: GaussianMixture's covariances_ / precisions_cholesky_ by covariance_type) the state's own rank; a rank-3
#|  * attribute is rows x n_features_in_ x (cols / n_features_in_) of the row-major words mojolearn_estimator_attribute
#|  * copies. */
#| int64_t mojolearn_estimator_attribute_shape(const char *estimator, int64_t state, const char *attribute,
#|                                             int64_t *rank, int64_t *extents);
@export
def mojolearn_estimator_attribute_shape(estimator: Int, state: Int, attribute: Int, rank: Int,
                                        extents: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_attribute_shape_locked(estimator, state, attribute, rank, extents, lock)
    lock.give()
    return rc


def _estimator_attribute_shape_locked(estimator: Int, state: Int, attribute: Int, rank: Int,
                                      extents: Int, mut lock: ProcessLockHold) -> Int:
    """The run-time shape of attribute `attribute` of `state` (decision (f), audit-p3-m-mix S1): *rank (0 .. 3) and
    extents[0 .. 2] (unused ones 0). For an attribute whose rank a setting decides (attribute_info's rank -2:
    GaussianMixture covariances_ by covariance_type) the rank of the state's setting; a rank-3 attribute is rows x
    n_features_in_ x (cols / n_features_in_) of its row-major words (core/member_schema_run.mojo
    `schema_attribute_shape`: one shape read, no copy). Once per read."""
    if attribute == 0 or rank == 0 or extents == 0:
        return _arguments("mojolearn_estimator_attribute_shape: attribute, rank and extents must not be NULL")
    if state == 0:
        return _arguments("mojolearn_estimator_attribute_shape: state is 0 (a fitted state)")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var which = _attribute_index(e, attribute)
        var entry = _entry_read(e, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call5(_fwd(_FW_ATTRIBUTE_SHAPE, "mojolearn_estimator_attribute_shape", entry[].library), estimator, state,
                                attribute, rank, extents)
        _state_hold(entry, state, lock)
        var shape = schema_attribute_shape(entry[].plan, entry[].record, entry[].state, e, which)
        _put(rank, shape[0])
        var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=extents)
        for a in range(3):  # small-loop(the three extents)
            out[unsafe_offset=a] = Int64(shape[1 + a]) if 1 + a < len(shape) else Int64(0)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_estimator_attribute_shape_n(const char *estimator, int64_t state, const char *attribute,
#|                                               int64_t *rank, int64_t *extents, int64_t capacity);
@export
def mojolearn_estimator_attribute_shape_n(estimator: Int, state: Int, attribute: Int, rank: Int, extents: Int,
                                          capacity: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_attribute_shape_n_locked(estimator, state, attribute, rank, extents, capacity, lock)
    lock.give()
    return rc


def _estimator_attribute_shape_n_locked(estimator: Int, state: Int, attribute: Int, rank: Int, extents: Int,
                                        capacity: Int, mut lock: ProcessLockHold) -> Int:
    """ABI 15 (lane parity-wiring; parity-large-c W5): mojolearn_estimator_attribute_shape with an extents buffer of
    `capacity` int64 words: *rank (0 .. 8) and extents[0 .. min(rank, capacity) - 1] (the rest of the buffer 0). A
    "shape_block" attribute (Conv2d weight_ (out, in / groups, kh, kw)) answers its full rank; a capacity below the
    rank is refused before anything is written past *rank. Once per read."""
    if attribute == 0 or rank == 0 or extents == 0 or capacity < 0:
        return _arguments("mojolearn_estimator_attribute_shape_n: attribute, rank and extents must not be NULL, "
            + "capacity >= 0")
    if state == 0:
        return _arguments("mojolearn_estimator_attribute_shape_n: state is 0 (a fitted state)")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var which = _attribute_index(e, attribute)
        var entry = _entry_read(e, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call6(_fwd(_FW_ATTRIBUTE_SHAPE_N, "mojolearn_estimator_attribute_shape_n", entry[].library), estimator, state,
                                attribute, rank, extents, capacity)
        _state_hold(entry, state, lock)
        var shape = schema_attribute_shape(entry[].plan, entry[].record, entry[].state, e, which)
        _put(rank, shape[0])
        if capacity < shape[0]:
            return _arguments("mojolearn_estimator_attribute_shape_n: the attribute has rank " + String(shape[0])
                + ", extents holds " + String(capacity))
        var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=extents)
        for a in range(capacity):  # small-loop(the extents: up to eight)
            out[unsafe_offset=a] = Int64(shape[1 + a]) if a < shape[0] and 1 + a < len(shape) else Int64(0)
        return CAPI_OK
    except error:
        return _refused(String(error))


def _mint(var made: MemberNamed) raises -> Int:
    """A state the core made (a clone, a handle-valued attribute's state) into this library's state table: its handle.
    The table's refusal (full) frees the member state (and a META's plan store entry) first. Once per state. Lane
    CORE-VERIFY: the body moved, unchanged, to core/member_state_ops.mojo `member_state_mint_made`."""
    return member_state_mint_made(made^)


def _int64_field(var name: String, values: List[Int64], rank: Int) -> ResultArray:
    """A RESULT field of int64 words (state handles, family numbers): rank 0 one word, rank 1 a vector."""
    var data = List[UInt8](length=8 * len(values), fill=UInt8(0))
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(values)):  # small-loop(the handles of one attribute: one, or a list's items)
        words[unsafe_offset=k] = values[k]
    return ResultArray(name^, MEMBER_I64, rank, len(values), 0, data^)


def _result_states(arrays: List[ResultArray], name: String) -> List[Int64]:
    """The NEW states a handle-valued RESULT holds (its int64 field `name` and its "family" field, item by item), as
    (family, handle) pairs: what a refused mint must free (lane AUDIT-W2-CAPI). Empty when the fields are not both
    there. Once per estimator_result."""
    var pairs = List[Int64]()
    var at = -1
    var fam = -1
    for k in range(len(arrays)):  # small-loop(the RESULT's fields)
        if arrays[k].dtype == MEMBER_I64 and arrays[k].name == name:
            at = k
        elif arrays[k].dtype == MEMBER_I64 and arrays[k].name == "family":
            fam = k
    if at < 0 or fam < 0 or arrays[at].count() != arrays[fam].count():
        return pairs^
    var held = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(arrays[at].data.unsafe_ptr()))
    var families = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(arrays[fam].data.unsafe_ptr()))
    for k in range(arrays[at].count()):  # small-loop(the attribute's states: one, or a list's items)
        pairs.append(families[unsafe_offset=k])
        pairs.append(held[unsafe_offset=k])
    return pairs^


def _free_states(pairs: List[Int64]):
    """Frees every (family, handle) pair of `_result_states` (a refusal after the states were made); the first refusal
    is the one reported, so each free's own refusal is dropped."""
    for k in range(len(pairs) // 2):  # small-loop(the states made before the refusal)
        try:
            _free(Int(pairs[2 * k]), Int(pairs[2 * k + 1]))
        except:
            pass


#| int64_t mojolearn_estimator_result(int64_t state, const char *name, int64_t *result);
@export
def mojolearn_estimator_result(state: Int, name: Int, result: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_result_locked(state, name, result, lock)
    lock.give()
    return rc


def _estimator_result_locked(state: Int, name: Int, result: Int, mut lock: ProcessLockHold) -> Int:
    """A HANDLE-VALUED ATTRIBUTE as a RESULT (ABI 10, decision (d): the one form audit-p3-e1c built for
    best_estimator_; GP's kernel_, a meta-estimator's estimators_ as their members export them): each value is a NEW
    state the caller owns (free it with mojolearn_member_free), made by the core from the words the fitted state exports
    (core/member_host_door.mojo `member_host_attribute_state`). Fields: `<name>` int64 (rank 0 one handle; rank 1 one per
    item of a list attribute) and "family" (int64, the same rank: each handle's member family). Refused in Python's
    words where the attribute does not exist, and in words for an attribute that is not handle-valued (read it with
    mojolearn_estimator_attribute). A refusal part-way frees the states already made. Once per read."""
    if state == 0 or name == 0 or result == 0:
        return _arguments("mojolearn_estimator_result: state, name and result must not be 0 / NULL")
    _put(result, 0)
    try:
        var entry = _entry_here(state, "mojolearn_estimator_result")
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call3(_fwd(_FW_RESULT, "mojolearn_estimator_result", entry[].library), state, name, result)
        _state_hold(entry, state, lock)
        var wanted = _c_text(name)
        # lane core-forms (B1): the body is `_estimator_result_arrays`, which mojolearn_estimator_present answers too;
        # the mint and its cleanup are here once (the NEW states the RESULT holds are the caller's only once it has the
        # handle: a refused mint, the result store full, frees them: lane AUDIT-W2-CAPI)
        var arrays = _estimator_result_arrays(entry, state, wanted)
        _mint_result_arrays(arrays^, wanted, result)
        return CAPI_OK
    except error:
        return _refused(String(error))


#: SchemaMethod.grid_candidates (lane core-forms, B3; core/member_schema_types.mojo SCHEMA_GRID_CANDIDATES_*): one
#: candidate (__getitem__), the list of them (__iter__)
comptime _GRID_CANDIDATES_ONE = 1
comptime _GRID_CANDIDATES_LIST = 2


def _grid_kept_words(kept: List[ResultArray], name: String, base: Int) raises -> List[Int]:
    """The int64 words of RESULT field `name` (a candidate's dict / choices / order), each taken back from the state's
    index base (-1, no position in every base, kept). Once per grid answer."""
    for f in range(len(kept)):  # small-loop(the call's few fields)
        if kept[f].name == name and kept[f].dtype == MEMBER_I64:
            var n = kept[f].count()
            var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(kept[f].data.unsafe_ptr()))
            var out = List[Int](capacity=n)
            for k in range(n):  # small-loop(the candidates' words, once per grid answer)
                var v = Int(words[unsafe_offset=k])
                out.append(v - base if v != -1 else -1)
            return out^
    raise Error("RuntimeError: mojolearn core: the grid call kept no int64 field " + name)


def _grid_candidate_values(entry: MemberStatePtr, kept: List[ResultArray], listed: Bool) raises -> List[ResultArray]:
    """THE CANDIDATES AS VALUES (lane core-forms, B3; was Julia `_grid_of` / `_grid_candidate` / `_protocol_getindex` /
    `_protocol_iterate`, a second call reading the grid's TREE back and a lookup per candidate; R, MATLAB and Lean
    answered the positions as they came): the call's "dict" / "choices" / "order" read against the grid the record keeps
    (`grid_keys`, `grid_counts`, `grid_values`, entry by entry as mojolearn_estimator_grid or the whole TREE gave them).
    One candidate (`listed` False): FIELDS, one per parameter name in the candidate's dict's key order, its value as
    given (core/answer_fields.mojo `answer_value_fields`: a number, a text, None, an ESTIMATOR handle as given). The
    list (`listed`): "<i>.<name>" per candidate i, "@nesting" a LIST at the root. The call's notices are kept. Once
    per call of such a method; nothing per row."""
    ref record = entry[].record
    var base = entry[].index_base
    var choices = _grid_kept_words(kept, String("choices"), base)
    var order = _grid_kept_words(kept, String("order"), base)
    var dicts = _grid_kept_words(kept, String("dict"), base)
    var fields = List[ResultArray]()
    var nesting = ResultNesting()
    # audit core-forms: the body is core/answer_fields.mojo `answer_grid_candidates` (a native check drives it)
    answer_grid_candidates(record.grid_keys, record.grid_counts, record.grid_values, choices, order, len(dicts),
                           listed, fields, nesting)
    for f in range(len(kept)):  # small-loop(the call's few fields): its notices stay
        if kept[f].name == RESULT_NOTICES or kept[f].name == RESULT_NOTICE_CATEGORIES:
            fields.append(kept[f].copy())
    var reserved = nesting.fields()
    for i in range(len(reserved)):  # small-loop(the three nesting fields)
        fields.append(reserved[i].copy())
    return fields^


def _result_object_answer(entry: MemberStatePtr, method: Int, result: Int) raises:
    """Lane core-forms (B2): method `method`'s Python result object (SchemaMethod.result_object_*), read after the call
    into a RESULT at *result: each attribute as mojolearn_estimator_present writes it (core/answer_fields.mojo, by its
    Python name) and "@result_class" (TEXT rank 0). Nothing for a method without one (*result stays 0). Once per such
    call."""
    ref e = schema_estimator_ref(entry[].record.index)[]
    ref m = e.methods[method]
    if len(m.result_object_attributes) == 0:
        return
    var fields = List[ResultArray]()
    var nesting = ResultNesting()
    for k in range(len(m.result_object_attributes)):  # small-loop(the result object's attributes: a handful)
        var which = schema_attribute_index(e, m.result_object_attributes[k])
        answer_attribute_fields(entry[].plan, entry[].record, entry[].state, e, which, entry[].index_base,
                                m.result_object_attributes[k], m.result_object_attributes[k], fields, nesting)
    fields.append(answer_text(String("@result_class"), m.result_object_class))
    var reserved = nesting.fields()
    for i in range(len(reserved)):  # small-loop(the three nesting fields)
        fields.append(reserved[i].copy())
    _put(result, result_mint(-1, fields^))


def _mint_result_arrays(var arrays: List[ResultArray], wanted: String, result: Int) raises:
    """`arrays` minted into *result; the NEW states they hold (`_result_states`) freed when the mint is refused. Once
    per RESULT answer of an attribute (lane core-forms: estimator_result's and estimator_present's one mint)."""
    var made = _result_states(arrays, wanted)
    try:
        _put(result, result_mint(-1, arrays^))
    except error:
        _free_states(made)
        raise error^


def _estimator_result_arrays(entry: MemberStatePtr, state: Int, wanted: String) raises -> List[ResultArray]:
    """mojolearn_estimator_result's answer for attribute `wanted` of the locked `entry` (lane core-forms, B1: moved
    unchanged out of `_estimator_result_locked` so mojolearn_estimator_present answers the same arrays): a container
    attribute's nested RESULT, a meta-estimator's RESULT attribute, CausalLM.blocks, a conformal class's held
    estimators, or a handle-valued attribute's NEW states with their "@form" words. A refusal part-way frees the states
    already made. Once per read."""
    if not entry[].record.named():
        raise Error("ValueError: mojolearn core C API: mojolearn_estimator_result reads the schema: the state was "
            + "made by mojolearn_member_new, not by name")
    ref e = schema_estimator_ref(entry[].record.index)[]
    var contained = schema_attribute_find(e, wanted)
    if contained >= 0 and (e.attributes[contained].container != 0
                           or attribute_sparse_now(entry[].record, e.attributes[contained])):
        # lane adapters-thin (rows 3-5, MOJOLEARN_PRESENT_RESULT): a CONTAINER attribute (tuple / list / csr) as the
        # nested RESULT the core writes (core/member_container_result.mojo), any family (a meta-estimator's too);
        # one attribute find per RESULT read of an attribute (not a loop path)
        return member_container_result(entry[].plan, entry[].record, entry[].state, e, contained)
    if contained >= 0 and e.attributes[contained].source == SCHEMA_ATTR_PENDING and made_attribute_names(e.name, wanted):
        # lane w1107: an attribute that is another estimator made at the read, of any family (core/attribute_made.mojo);
        # one compare for every other RESULT read but a meta-estimator's, which pays the few of its names
        var made_arrays = made_attribute(entry, wanted)
        member_result_form(made_arrays, wanted)
        return made_arrays^
    if e.family == MEMBER_FAMILY_ENSEMBLE:
        # ABI 11 (audit-p3-e0b SHARED NEED B): a meta-estimator's RESULT attributes (a search's PACK attributes,
        # every kind's handle-valued ones) are the core's (core/meta_admit_named.mojo `meta_admit_result`: each
        # handle a NEW state the caller owns); one compare for every other family
        var meta_arrays = seam_meta_admit_result(entry, wanted)
        if contained >= 0 and e.attributes[contained].split_values.byte_length() > 0:
            # lane thin4-core (D1 d; was python_capi `_SplitFields`): the values field cut by its lengths into the
            # list of per-item arrays (MultiOutputClassifier.classes_ by class_counts); one length test otherwise
            try:
                member_result_cut_by(meta_arrays, e.attributes[contained].split_values,
                                     e.attributes[contained].split_lengths, False)
            except error:
                _free_states(_result_states(meta_arrays, wanted))
                raise error^
        member_result_form(meta_arrays, wanted)  # interface version 14 (core-labels-out W4): "@form" words
        if contained >= 0 and e.attributes[contained].positions and entry[].index_base != 0:
            # (2026-12-16) a RESULT attribute the schema marks "positions" (a search's best_index_, a row of
            # cv_results_) in the state's index base, as mojolearn_estimator_attribute writes a plain one (was: R read
            # it 0-based and picked the next candidate's row). One compare for every other RESULT attribute
            for f in range(len(meta_arrays)):  # small-loop(the RESULT's fields: a handful)
                if meta_arrays[f].name == wanted:
                    _add_base(Int(meta_arrays[f].data.unsafe_ptr()), meta_arrays[f].count(), meta_arrays[f].dtype,
                              entry[].index_base)
        return meta_arrays^
    if e.family == MEMBER_FAMILY_LM_CAUSAL and wanted == CAUSAL_BLOCKS_NAME:
        # interface version 14 (lane core-state W-CS6, row 29): CausalLM.blocks as ONE RESULT of NEW NN_BLOCK states
        # (core/causal_blocks_result.mojo, each made by the body of blocks(i)); one compare for every other family
        var block_arrays = seam_causal_blocks_result(entry, state)
        member_result_form(block_arrays, wanted)
        return block_arrays^
    var which = schema_attribute_index(e, wanted)  # the core's one refusal (thin6-g3 T11)
    if e.family == MEMBER_FAMILY_CONFORMAL and conformal_held_names(wanted):
        # leftovers (misc-a2 W-META-ATTR): a conformal class's held estimator_ / estimators_ as fitted copies the
        # caller owns (core/conformal_held_result.mojo); one compare for every other family
        var held_arrays = seam_conformal_held_result(entry[].plan, entry[].state, wanted)
        member_result_form(held_arrays, wanted)  # interface version 14 (core-labels-out W4)
        return held_arrays^
    var learner_block = causal_held_block(wanted) if e.family == MEMBER_FAMILY_CAUSAL else 0
    if learner_block != 0:
        # lane w1106g: the fitted models of a causal learner over models of any class, each a NEW state the caller owns
        # (core/nested_start.mojo `causal_held_copy`); one compare for every other family
        var pairs = causal_held_pairs(entry[].plan, entry[].state, learner_block)
        var models = List[Int64]()
        var kinds = List[Int64]()
        try:
            for i in range(len(pairs) // 2):  # small-loop(the learner's models: one copy each, once per read)
                var copy = causal_held_copy(pairs[2 * i], pairs[2 * i + 1])
                models.append(Int64(copy))
                kinds.append(Int64(member_state_find(copy)[].plan.family))
        except error:
            for k in range(len(kinds)):  # small-loop(the copies made before the refusal)
                try:
                    _free(Int(kinds[k]), Int(models[k]))
                except:
                    pass  # the first refusal is the one reported
            raise error^
        var learner_rank = 0 if wanted == "featurizer_" else 1
        var learner_arrays = List[ResultArray]()
        learner_arrays.append(_int64_field(wanted.copy(), models, learner_rank))
        learner_arrays.append(_int64_field(String("family"), kinds, learner_rank))
        member_result_form(learner_arrays, wanted)
        return learner_arrays^
    if e.attributes[which].source == SCHEMA_ATTR_LABELS:
        # lane r8-core (smoke round 8 owed_core.classes_per_output_*): a multi-output fit's classes_ as ONE RESULT of
        # the items "<j>" (core/member_present.mojo `member_present_label_list`), the form MultiOutputClassifier's
        # classes_ answers above; a one-output fit's is refused there in words (read it whole). One compare for
        # every other attribute; no state is made, so nothing to free on a refusal (merged into the moved body by lane
        # core-forms)
        var label_arrays = member_present_label_list(entry[].plan, entry[].record, entry[].state, e, which)
        member_result_form(label_arrays, wanted)
        return label_arrays^
    if e.attributes[which].source != SCHEMA_ATTR_STATE:
        raise Error("ValueError: mojolearn core C API: " + e.name + "." + wanted + " is not a handle-valued "
            + "attribute: read it with mojolearn_estimator_attribute")
    var started = nested_start_of(entry[].plan, entry[].state) if wanted == "init_" else 0
    if started != 0:
        # lane w1072: `init_` of a boosting that starts from an estimator is that estimator, fitted, whatever its class: a
        # NEW state the caller owns. One name compare, once per read of a handle-valued attribute
        var copy = nested_start_copy(started)
        var start_arrays = List[ResultArray]()
        start_arrays.append(_int64_field(wanted.copy(), List[Int64](length=1, fill=Int64(copy)), 0))
        start_arrays.append(_int64_field(String("family"),
                                         List[Int64](length=1, fill=Int64(member_state_find(copy)[].plan.family)), 0))
        member_result_form(start_arrays, wanted)
        return start_arrays^
    var items = schema_attribute_items(entry[].plan, entry[].record, entry[].state, e, which)
    var handles = List[Int64]()
    var families = List[Int64]()
    try:
        for i in range(items if items >= 0 else 1):  # small-loop(one state, or a list attribute's items)
            var made = member_host_attribute_state(entry[].plan, entry[].record, entry[].state, e, which,
                                                   i if items >= 0 else -1)
            var made_family = made.plan.family
            handles.append(Int64(member_state_mint_words(made^)))
            families.append(Int64(made_family))
    except error:
        for k in range(len(handles)):  # small-loop(the states made before the refusal)
            try:
                _free(Int(families[k]), Int(handles[k]))
            except:
                pass  # the first refusal is the one reported
        raise error^
    var rank = 1 if items >= 0 else 0
    var arrays = List[ResultArray]()
    arrays.append(_int64_field(wanted.copy(), handles, rank))
    arrays.append(_int64_field(String("family"), families, rank))
    member_result_form(arrays, wanted)  # interface version 14 (core-labels-out W4): "@form", "@handles"
    return arrays^


#| /* ABI 15 (lane core-forms, B1; same bump): EVERY ATTRIBUTE ANSWER, BY THE CORE, in ONE RESULT (*result; free it with
#|  * mojolearn_result_free) the one nested reader reads, for any attribute the manifest marks with an answer and for every
#|  * other one: a class constant one TEXT rank 0; the construction's value (the manifest's "param") get_params()[name] as
#|  * mojolearn_estimator_get_params writes it; a composed object (the manifest's "compose": monitor_) FIELDS, one per
#|  * Python field name (each attribute as presented, each parameter as get_params writes it) and "@result_class" (TEXT) its
#|  * class; a state attribute keyed by another (the manifest's "dict" + "keys_from") the NEW states with their families
#|  * in the NAMED_STATES form ("@handles", "@names": the names the keys' values, a text as given, a whole number its
#|  * digits, any other Python's repr; numeric keys as numbers too, "@keys"); a U8 text (the manifest's "text") utf8 /
#|  * json ONE TEXT rank 0, trailing NULs cut (a JSON text is never parsed), bool a BOOL rank 1; a list of byte strings a
#|  * LIST of uint8 rank-1 fields; a container, handle-valued or meta-estimator RESULT attribute what
#|  * mojolearn_estimator_result answers (its NEW states the caller frees); any other attribute its PRESENTED value
#|  * (mojolearn_estimator_attribute_form's form) as one field named `name`, a list a LIST at the root (an item None MOJOLEARN_DTYPE_NONE, an optional item int64, a scalar int64
#|  * for an integer read else float64), positions in the state's index base. Refused in the core's words for an unknown
#|  * name. One call where the adapter made two per read (and 1 + 2k for a composed object). */
#| int64_t mojolearn_estimator_present(int64_t state, const char *name, int64_t *result);
@export
def mojolearn_estimator_present(state: Int, name: Int, result: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_present_locked(state, name, result, lock)
    lock.give()
    return rc


def _present_param(entry: MemberStatePtr, e: SchemaEstimator, param: String, at: String,
                   mut fields: List[ResultArray], mut nesting: ResultNesting) raises:
    """get_params()[param] as the fields at `at` (B1's "param" answer and a composed object's params; B4's one rule,
    core/answer_fields.mojo `answer_value_fields`). Once per such read."""
    var value = _param_value_named(entry, param)
    if value.lent_data != 0 and value.lent_dtype == MEMBER_F32:
        value = lent_owned(value)
    var as_tuple = False
    for j in range(len(e.params)):  # small-loop(the estimator's params: the param's stated type)
        if e.params[j].name == param and e.params[j].numbers_tuple:
            as_tuple = True
    answer_value_fields(value, at, as_tuple, fields, nesting)


def _estimator_present_locked(state: Int, name: Int, result: Int, mut lock: ProcessLockHold) -> Int:
    """EVERY ATTRIBUTE ANSWER, BY THE CORE (lane core-forms, B1; was each adapter's assembly from the manifest: Julia
    `attribute` / `_attribute_value` / `_compose` / `_text_value` / `_int64_items` and its `:keyed` branch, R `attribute`
    / `.ml_compose` / `.ml_text_value`, MATLAB Model.m `attribute_plain` / `compose` / `keyed_map` / `text_value` / mex
    `ml_items_as_read`, Lean `containDict` / `typedItem`, the Mojo API `attribute_dict`, Go / C++ / Rust compose records
    and keyed states): attribute `name` of the state as ONE RESULT the one nested reader reads.
      a class constant ("class_value")        one TEXT rank 0
      the construction's value ("param")      get_params()[name] as mojolearn_estimator_get_params writes it
      a composed object ("compose": monitor_) FIELDS, one per Python field name: each attribute as presented, each
                                              param as get_params writes it; "@result_class" (TEXT) its class
      keyed states ("dict" + "keys_from")     the NEW states with their families as RESULT_FORM_NAMED_STATES, the
                                              names the key attribute's values (a text as given, a whole number its
                                              digits, any other Python's repr)
      a U8 text ("text": utf8 / json / bool)  one TEXT rank 0 (trailing NULs cut) / a BOOL rank 1 / the U8 bytes
      a list of byte strings                  a LIST of U8 rank-1 fields
      a container / handle-valued / a meta-estimator's RESULT attribute: what mojolearn_estimator_result answers
      any other attribute                     its PRESENTED value (mojolearn_estimator_attribute_form's form) as one
                                              field named `name` (a list a LIST at the root; every int item int64)
    Refused in the core's words for an unknown name. One call where the adapter made two per read (and 1 + 2k for a
    composed object); nothing per row."""
    if state == 0 or name == 0 or result == 0:
        return _arguments("mojolearn_estimator_present: state, name and result must not be 0 / NULL")
    _put(result, 0)
    try:
        var entry = _entry_here(state, "mojolearn_estimator_present")
        if column_forward_owned(entry[].library):  # a CPU state's (one compare), as mojolearn_estimator_result
            return column_call3(_fwd(_FW_PRESENT, "mojolearn_estimator_present", entry[].library), state, name, result)
        _state_hold(entry, state, lock)
        if not entry[].record.named():
            raise Error("ValueError: mojolearn core C API: mojolearn_estimator_present reads the schema: the state was "
                + "made by mojolearn_member_new, not by name")
        var wanted = _c_text(name)
        ref e = schema_estimator_ref(entry[].record.index)[]
        var base = entry[].index_base
        var fields = List[ResultArray]()
        var nesting = ResultNesting()
        var which = schema_attribute_find(e, wanted)
        if which < 0 and (wanted == SCHEMA_FEATURE_NAMES_ATTRIBUTE or wanted == MODEL_SHA256_ATTRIBUTE):
            # the kept feature names (a TEXT list) and a model file's SHA-256 (one text value), as attribute_form
            # presents them: a list of texts
            var attr = (model_sha256_read(entry[].plan, entry[].record, entry[].state)
                        if wanted == MODEL_SHA256_ATTRIBUTE else schema_feature_names_read(entry[].record))
            fields.append(answer_read_texts(attr, wanted.copy()))
        else:
            if which < 0 and (e.family == MEMBER_FAMILY_ENSEMBLE or (e.family == MEMBER_FAMILY_LM_CAUSAL
                                                                     and wanted == CAUSAL_BLOCKS_NAME)):
                # a meta-estimator's RESULT attribute and CausalLM.blocks, which mojolearn_estimator_result answers
                # before any schema lookup (its own words for an unknown name)
                var named_arrays = _estimator_result_arrays(entry, state, wanted)
                _mint_result_arrays(named_arrays^, wanted, result)
                return CAPI_OK
            if which < 0:
                which = schema_attribute_index(e, wanted)  # raises: the core's one refusal (thin6-g3 T11)
            ref a = e.attributes[which]
            if a.has_class_value:
                fields.append(answer_text(wanted.copy(), a.class_value))
            elif a.answer_param:
                _present_param(entry, e, wanted, wanted, fields, nesting)
            elif len(a.compose_names) > 0:
                for k in range(len(a.compose_names)):  # small-loop(the composed object's fields: a handful)
                    if a.compose_params[k]:
                        _present_param(entry, e, a.compose_sources[k], a.compose_names[k], fields, nesting)
                    else:
                        var source = schema_attribute_index(e, a.compose_sources[k])
                        answer_attribute_fields(entry[].plan, entry[].record, entry[].state, e, source, base,
                                                a.compose_names[k], a.compose_names[k], fields, nesting)
                if a.compose_class.byte_length() > 0:
                    fields.append(answer_text(String("@result_class"), a.compose_class))
            elif a.keyed_from_at >= 0:
                # the states (mojolearn_estimator_result's NEW states) named by the keys read: the NAMED_STATES form
                # every reader maps to its language's map (a Voting's named estimators_), so float, negative and text
                # keys travel as names, never as dotted paths
                var states = _estimator_result_arrays(entry, state, wanted)
                var made = _result_states(states, wanted)
                try:
                    var keys_read = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, a.keyed_from_at)
                    var keys = answer_key_texts(keys_read)
                    var kept = List[ResultArray]()
                    var count = 0
                    for f in range(len(states)):  # small-loop(the states RESULT's fields: handles, family, form)
                        if states[f].name == wanted or states[f].name == "family":
                            kept.append(states[f].copy())
                            if states[f].name == wanted:
                                count = states[f].count()
                    if len(keys) != count:
                        raise Error("ValueError: mojolearn core C API: " + e.name + "." + wanted + " holds "
                            + String(count) + " states and " + e.attributes[a.keyed_from_at].name + " "
                            + String(len(keys)) + " keys")
                    kept.append(answer_texts(String("keys"), keys))
                    member_result_form(kept, wanted)
                    answer_key_numbers(keys_read, kept)  # lane w712: numeric keys as numbers too ("@keys")
                    _put(result, result_mint(-1, kept^))
                except error:
                    _free_states(made)
                    raise error^
                return CAPI_OK
            elif a.text_form != 0:
                var attr = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
                fields.append(answer_read_text_form(attr, wanted.copy(), a.text_form))
            elif a.ragged_block >= 0:
                answer_ragged_fields(entry[].plan, entry[].record, entry[].state, e, which, String(""), fields,
                                     nesting)
            elif (a.container != 0 or a.source == SCHEMA_ATTR_STATE or attribute_sparse_now(entry[].record, a)
                    or (a.source == SCHEMA_ATTR_PENDING
                        and (e.family == MEMBER_FAMILY_ENSEMBLE or made_attribute_names(e.name, wanted)))
                    or (e.family == MEMBER_FAMILY_CONFORMAL and conformal_held_names(wanted))):
                # what mojolearn_estimator_result answers (its NEW states freed if the mint is refused)
                var arrays = _estimator_result_arrays(entry, state, wanted)
                _mint_result_arrays(arrays^, wanted, result)
                return CAPI_OK
            else:
                answer_attribute_fields(entry[].plan, entry[].record, entry[].state, e, which, base, wanted,
                                        String(""), fields, nesting)
        var reserved = nesting.fields()
        for i in range(len(reserved)):  # small-loop(the three nesting fields)
            fields.append(reserved[i].copy())
        _put(result, result_mint(-1, fields^))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 10 (decision (e)): scikit-learn's clone: a NEW UNFITTED state with the state's parameters (its named values;
#|  * nested estimators as the core cloned them at construction), *family its member family, *clone its handle (free it
#|  * with mojolearn_member_free). What an adapter sizes a refit on, and remakes a state from. */
#| /* ABI 14 (lane core-state, row 19): a META state, or one holding a param grid or explicit folds, is cloned too, through
#|  * its settings (core/member_meta_archive.mojo meta_clone: each nested estimator made again from its current settings,
#|  * the grid and folds carried, unfitted). */
#| int64_t mojolearn_estimator_clone(int64_t state, int64_t *family, int64_t *clone);
@export
def mojolearn_estimator_clone(state: Int, family: Int, clone: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_clone_locked(state, family, clone, lock)
    lock.give()
    return rc


def _estimator_clone_locked(state: Int, family: Int, clone: Int, mut lock: ProcessLockHold) -> Int:
    """scikit-learn's clone (ABI 10, decision (e); audit-a2-julia SHARED NEED 1): a NEW UNFITTED state with the
    state's parameters, made by the core from the state's record (core/member_host_door.mojo `member_host_clone`: its
    named values; nested estimators as the core cloned them at construction). *family its member family, *clone its
    handle (free it with mojolearn_member_free). Once per clone."""
    if state == 0 or family == 0 or clone == 0:
        return _arguments("mojolearn_estimator_clone: state, family and clone must not be 0 / NULL")
    try:
        var entry = _entry_here(state, "mojolearn_estimator_clone")
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's clone is a CPU state (one compare)
            return column_call3(_fwd(_FW_CLONE, "mojolearn_estimator_clone", entry[].library), state, family, clone)
        _state_hold(entry, state, lock)
        # lane thin4-core: the body is core/member_state_ops.mojo `member_state_clone` (moved; the Mojo API's
        # Member.clone calls it too, META and causal / parallel / conformal / explainer states included)
        var made_family = 0
        var handle = member_state_clone(entry, made_family)
        _put(family, made_family)
        _put(clone, handle)
        _devices_publish_for(handle)  # lane w520-d2a (one length compare for a clone without devices)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 11 (decision (m); audit-a3-go / -rust / -cpp / -julia SHARED NEED "the class of a state"): the Python class name
#|  * of a state made by name, loaded (mojolearn_model_load), cloned (mojolearn_estimator_clone) or handed out
#|  * (mojolearn_estimator_result), UTF-8 into buf with its NUL; THE TEXT BUFFER PROTOCOL (*length, the name's bytes without
#|  * the NUL, always written first; a buffer too short refused, nothing written; buf NULL asks the length). A state of
#|  * mojolearn_member_new is refused in words (it has no class). It reads the state's record: one state, one thread. */
#| int64_t mojolearn_estimator_class(int64_t state, char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_estimator_class(state: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_class_locked(state, buf, cap, length, lock)
    lock.give()
    return rc


def _estimator_class_locked(state: Int, buf: Int, cap: Int, length: Int, mut lock: ProcessLockHold) -> Int:
    """ABI 11 (decision (m); audit-a3-go / -rust / -cpp / -julia SHARED NEED): the Python class name of a state made by
    name, loaded, cloned or handed out (core/member_host_params.mojo `member_host_class`: the record's class; refused
    in words for a state of mojolearn_member_new), by the text buffer protocol (*length first, always; a short buffer
    refused, nothing written; buf NULL asks the length). One record read."""
    if state == 0:
        return _arguments("mojolearn_estimator_class: state is 0 (a state made by name)")
    if buf == 0 and length == 0:
        return _arguments("mojolearn_estimator_class: buf and length are both NULL")
    try:
        var entry = _entry_here(state, "mojolearn_estimator_class")
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call4(_fwd(_FW_CLASS, "mojolearn_estimator_class", entry[].library), state, buf, cap, length)
        _state_hold(entry, state, lock)
        var name = member_host_class(entry[].record)
        if length != 0:
            _put(length, name.byte_length())  # first: a refused buffer still answers the length
        _copy_name(name, buf, cap, "the class name")
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 11 (decision (m)): the model file format class `estimator` saves (mojolearn_model_save: "mojolearn-kmeans-1",
#|  * ...), UTF-8 into buf with its NUL by the text buffer protocol; *length 0 and an empty text when the class has no
#|  * model file (its save is refused in words: use the block form, mojolearn_member_export / _import). The same table the
#|  * save and the load read (core/archive_member_entry.mojo), so an adapter's one `save` picks the model file or the
#|  * blocks without trying. A schema read: any time, any thread. */
#| int64_t mojolearn_estimator_model_format(const char *estimator, char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_estimator_model_format(estimator: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    """ABI 11 (decision (m)): the model file format class `estimator` saves (core/archive_member_entry.mojo
    `archive_class_format`, the table the save reads; "" with *length 0 when the class has no file), by the text buffer
    protocol. A schema read: no state."""
    if buf == 0 and length == 0:
        return _arguments("mojolearn_estimator_model_format: buf and length are both NULL")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var tag = meta_class_format(e.name)
        if length != 0:
            _put(length, tag.byte_length())  # first: a refused buffer still answers the length
        _copy_name(tag, buf, cap, "the model format")
        return CAPI_OK
    except error:
        return _refused(String(error))


# lane core12 (last-g1 (a); brief item 3): THE WORDS AFTER CLOSE, ONE DEFAULT. The old package's closeable classes
# refused a call after close() as "RuntimeError: this <Class> has been closed" (216b2387dc bindings/trees_import_door.
# mojo:413, TreeExplainer the same); a class whose schema states other words ("closed_text": the retired layer-placed causal LM class's
# "RuntimeError: the retired layer-placed causal LM class is closed") keeps them. Every adapter asks this ONCE per refused call (a closed
# model holds no state the core could name), so no language keeps fallback words of its own. The words:
# core/member_schema_types.mojo `schema_closed_text` (SCHEMA_CLOSED_TEXT).


#| /* Lane core12: the words a call on a CLOSED model of class `estimator` is refused in (an adapter's model freed by its
#|  * close / reset / move: it holds no state the core could name), by the text buffer protocol: the class's own words
#|  * where its schema states them ("RuntimeError: the retired layer-placed causal LM class is closed"), else the core's one default "RuntimeError:
#|  * this <Class> has been closed" (the old package's). The adapter raises them as any refusal (the class word first), so
#|  * no language keeps words of its own. A schema read: any time, any thread; read on the refusal path only.
#|  * ABI 15 (lane core-forms, B8b; same bump, signature unchanged): buf NULL with cap -1 asks the words AS A REFUSAL: they
#|  * become the calling thread's last refusal and the call returns 1, a refusal (*length answered when given), so
#|  * mojolearn_core_last_error_result answers their kind and message and no adapter classes a text. */
#| int64_t mojolearn_estimator_closed_text(const char *estimator, char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_estimator_closed_text(estimator: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    """Lane core12 (last-g1 (a)): the refusal words of a call on a CLOSED (freed, reset, moved-from) model of class
    `estimator` (a name), by the text buffer protocol (`*length` the byte count first, so a refused buffer still answers
    it). The adapter raises them as the core's refusal (the class word first). A schema read: no state; read on the
    refusal path only.
    Lane core-forms (B8b; was Julia `_live` + `_error_kind` / `_refusal_fields`, R `.ml_condition`: each classed the words
    itself): buf NULL with cap -1 ASKS THE WORDS AS A REFUSAL: they become the calling thread's last refusal and the call
    returns 1, a refusal (*length still answered when given), so mojolearn_core_last_error_result answers their kind
    and message and no adapter classes a text. Refusal path only (one compare more)."""
    if buf == 0 and length == 0 and cap != -1:
        return _arguments("mojolearn_estimator_closed_text: buf and length are both NULL")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var text = schema_closed_text(e)
        if length != 0:
            _put(length, text.byte_length())
        if buf == 0 and cap == -1:
            return _refused(text^)  # B8b: the words as the thread's refusal
        _copy_name(text, buf, cap, "the closed words")
        return CAPI_OK
    except error:
        return _refused(String(error))


def _entry_here(state: Int, what: String) raises -> MemberStatePtr:
    """The live entry of `state` of any family made by THIS library, or by a library this GPU library forwards to (a
    call that names no family: set_params, get_param, grid, folds, class, clone, result): every caller compares
    `column_forward_owned` right after and forwards such a state's call whole. Once per such call.
    Lane w90-column-forward (L40S run 4, the first with the CPU library beside a GPU one): this refused EVERY state
    the CPU column's library made before its caller's forward compare could run, so a device='cpu' state's class,
    clone, get_param, set_params, result, ... answered "made by another core library" ('state N has no class' in the
    Mojo API). The forward word is compared only when the library word is not this library's: the same one compare
    on a state of this library."""
    var entry = member_state_find(state)
    if entry[].library != MEMBER_STATE_LIBRARY and not column_forward_owned(entry[].library):
        raise Error("ValueError: mojolearn core C API: " + what + ": state " + String(state) + " was made by another "
            + "core library loaded in this process; use it with that library")
    return entry


#| /* scikit-learn's set_params on a state made by name: the n named values (as mojolearn_estimator_new_with_handles
#|  * takes them) replace or join the state's own and the state is made again from them (its construct-stage checks run
#|  * again). The handle stays the same. A key that is not a parameter is refused as scikit-learn refuses it
#|  * ("ValueError: Invalid parameter ..."); another library's spelling of a parameter (a GBDT's CatBoost / XGBoost /
#|  * LightGBM names) is mapped onto the class's first. ABI 10: a FITTED state KEEPS ITS FIT, as scikit-learn's does: its
#|  * fitted blocks, labels and fitted shape are carried into the new state, so predict answers from the fit and a
#|  * partial_fit / warm start continues it with the new values; where the member refuses the carry (the new values change
#|  * what its blocks mean) it is refused in words and the state is left as it was. Refused in words: a specification's
#|  * set_params (the GP kernels: Python's have none).
#|  * ABI 14 (lane core-params, rows 16, 35): keys as scikit-learn takes them: `a__b` at any depth (the nested state set,
#|  * each state above made again), a NAMED MEMBER of a list parameter replaced whole (an ESTIMATOR, 'drop' or
#|  * 'passthrough'), a whole param_grid as ONE TREE value, cv given drops explicit folds; a fit the new values cannot carry
#|  * WAITS: the state answers its old fit until the next fit, which takes the new values (a meta-estimator's partial_fit
#|  * goes on from the old fit; any other's is refused in the carry's words). */
#| int64_t mojolearn_estimator_set_params(int64_t state, int64_t n, const char *const *keys, const int64_t *kinds,
#|                                        const double *numbers, const int64_t *integers, const char *const *texts,
#|                                        const double *const *tuples, const int64_t *const *handles);
@export
def mojolearn_estimator_set_params(state: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int,
                                   texts: Int, tuples: Int, handles: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_set_params_locked(state, n, keys, kinds, numbers, integers, texts, tuples, handles, lock)
    lock.give()
    return _of_state(rc, state, -1, 0)


def _estimator_set_params_locked(state: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int,
                                 texts: Int, tuples: Int, handles: Int, mut lock: ProcessLockHold) -> Int:
    """scikit-learn's set_params of a state made by name (spec 3.3): the named values replace or join the state's own,
    and the state is made again from them (its construct-stage checks, its methods' availability and, for a
    meta-estimator, its admission: once per call); the handle stays the same. ABI 10 (audit-a-python SHARED NEED): a
    FITTED state keeps its fit, as scikit-learn's does: the fitted blocks are carried into the new state by the
    export-by-index / import walk (core `member_host_carry_fit`; its labels and fitted shape with them), so predict
    answers from the fit and a partial_fit / warm start continues it with the new values; where the member refuses the
    carry, refused in words and the state left as it was. Refused in words: a nested `a__b` key, a GP kernel's
    set_params (Python's kernels have none) and that of a specification another state holds (audit-p3-n-seqss SN2).
    Another library's parameter names (a GBDT's CatBoost / XGBoost / LightGBM spellings) are mapped onto the class's
    first. ABI 11 (decision (r)): every step is the core's (core/member_host_params.mojo `member_host_set_params`);
    this entry decodes the C values and reports."""
    if state == 0:
        return _arguments("mojolearn_estimator_set_params: state is 0 (a state made by name)")
    # lane capi-root2 (item 3): this library's META state given estimators of both libraries takes them as its
    # construction does (`_new_named`'s foreign_ok). In a GPU library: a scan of the values' kinds (handles looked up
    # only for ESTIMATOR values), then, only for estimators of both libraries, the state's own word and family
    var foreign_ok = False
    if not MEMBER_ROUTE_COLUMN_HOST and _nested_column(n, kinds, integers, handles) == _NESTED_BOTH:
        try:
            var own = member_state_find(state)
            foreign_ok = own[].library == MEMBER_STATE_LIBRARY and own[].family == MEMBER_FAMILY_ENSEMBLE
        except:
            pass  # a stale handle: refused below in the entry's words
    # lane core-audit2: THE LOCKS BEFORE THE VALUES ARE DECODED (`_c_named` reads the named estimators' records), as
    # mojolearn_member_call_named takes them (`_call_locks`, "before any value is decoded"); a forwarded set_params
    # takes them in the library that runs it. The process lock is taken FIRST, always, for a META state (its
    # admission is made again: the nested kinds' NEW runs whatever its mask said before) and for a MEMBER_STATE_LOCKED
    # state (a set_params may move it to another library: that library's restore takes the process lock, which must
    # never be taken after a state lock), then the own lock of every named STATE_LOCKED state, the receiver's
    # included, in ascending handle order; every other kind: `_call_locks`. Once per set_params
    try:
        var pre = member_state_find(state)
        if not column_forward_owned(pre[].library):
            if pre[].family == MEMBER_FAMILY_ENSEMBLE or (pre[].record.mask & MEMBER_STATE_LOCKED) != 0:
                lock = ProcessLockHold(pre[].process_lock, 0)  # (mask 0: taken)
                var named = List[Int]()
                _ = _named_states(n, kinds, integers, handles, named)
                named.append(state)
                member_state_locks_add(named^, lock)
            else:
                _call_locks(pre, state, n, kinds, integers, handles, lock)
    except:
        pass  # a stale handle: refused below in the entry's words (nothing taken)
    # lane final-core (meta-cross FOR core-audit3 1): THE OLD PACKAGE'S MEMBER DEVICE RULE, as the construction applies
    # it (`_new_named`): this library's META state, whose device is the one this call names or else its own explicit
    # one, given a nested estimator made with ANOTHER explicit device is refused in core/meta_device_rule.mojo's words
    # before anything changes. After the locks above (the named records are read under them). One family compare for
    # every other state; the key scan and a lookup per named handle only for a META set_params
    var meta_device = String("")
    var meta_name = String("")
    try:
        var me = member_state_find(state)
        if me[].family == MEMBER_FAMILY_ENSEMBLE and not column_forward_owned(me[].library):
            meta_name = me[].record.name.copy()
            meta_device = column_forward_named_device(n, keys, kinds, texts)
            if meta_device.byte_length() == 0:
                for k in range(len(me[].record.keys)):  # small-loop(the META's own named values)
                    if me[].record.keys[k] == "device" and me[].record.values[k].kind == SCHEMA_VALUE_TEXT:
                        meta_device = me[].record.values[k].text.copy()
        # (lane w662: the optimizer's set_params(lr_schedule=) device rule removed with the optimizers' lr_schedule)
    except:
        pass  # a stale handle: refused below in the entry's words
    if meta_device.byte_length() > 0:
        var held = List[Int]()
        _ = _named_states(n, kinds, integers, handles, held)
        try:
            for h in range(len(held)):  # small-loop(the call's nested estimator handles)
                meta_nested_device_check(meta_name, meta_device, held[h])
        except error:
            return _arguments_as_raised(String(error))
    var given = _c_named(n, keys, kinds, numbers, integers, texts, tuples, handles, True, List[String](),
                         "mojolearn_estimator_set_params", lends=True,  # a construction: LENT arrays are views
                         foreign_ok=foreign_ok, base_state=state)  # lane core12: folds in the state's base
    if given.refusal.byte_length() > 0:
        if not MEMBER_ROUTE_COLUMN_HOST and _nested_column(n, kinds, integers, handles) != 0:
            # lane dev-cpu: nested estimators made with device='cpu' (refusal path only): a CPU state takes them in
            # the CPU library; this library's own state cannot hold them (both columns named). Lane dev-cpu-audit: or
            # this column's identical library's state its identical estimators (the state's own library answers)
            var owner = _state_library(state)
            if owner >= 0:
                try:
                    return column_call9(_fwd(_FW_SET_PARAMS, "mojolearn_estimator_set_params", owner), state, n, keys,
                                        kinds, numbers, integers, texts, tuples, handles)
                except error:
                    return _refused(String(error))
            return _refused(_both_columns("this estimator (set_params)"))
        return _named_refusal(given)
    var seeds = SeedTaken()  # the seeds drawn from a RandomStream given to a class that reads its seed when made
    try:
        var entry = _entry_here(state, "mojolearn_estimator_set_params")
        if column_forward_owned(entry[].library):
            # lane dev-cpu: a CPU state's set_params, whole, in the CPU library (one compare); the folds splitters this
            # library's decoding made go now (the CPU library makes its own)
            var address = _fwd(_FW_SET_PARAMS, "mojolearn_estimator_set_params", entry[].library)  # first: a refusal frees them once
            _free_made_all(given)
            if (column_forward_target(entry[].library) == COLUMN_FORWARD_CPU
                    and _named_device_home(n, keys, kinds, texts)):
                # lane dev-cpu-audit (B6): set_params(device='gpu' or None) of a CPU state on a GPU installation: the
                # old package ran the estimator on the GPU after it; the state comes home to this library
                return _set_params_home(state, entry[].family, entry[].library, n, keys, kinds, numbers, integers,
                                        texts, tuples, handles)
            return column_call9(address, state, n, keys, kinds, numbers, integers, texts, tuples, handles)
        # (the locks: taken above, before the values were decoded; lane core-audit2)
        if entry[].index_base != 0 and entry[].record.named():
            # lane core9 (thin8-g2 FOR core9 1): a 1-based state's set_params takes its position params in that base,
            # as its construction did ("__index_base__"): no adapter marks a position param MOJOLEARN_VALUE_BASE1.
            # One compare per set_params; the scan only for a 1-based state
            _positions_from_base(schema_estimator_ref(entry[].record.index)[], given, entry[].index_base)
            _nested_positions_from_base(schema_estimator_ref(entry[].record.index)[], entry[].record.keys,
                                        entry[].record.values, given, entry[].index_base, String(""))
        # decision (r): THE BODY IS THE CORE'S (core/member_host_params.mojo `member_host_set_params`, lane W2-CORE:
        # the specification / lent refusals, the other libraries' names, scikit-learn's Invalid parameter and the
        # nested `a__b` words, the merge, the remake (a META by its admission), the fit carried, the old member state
        # freed, the record swapped with the given grid and folds kept); the entry's plan, state and record are handed
        # over in place, so the caller's handle and its holders stay
        if member_state_streams_seen() and entry[].record.named():
            ref se = schema_estimator_ref(entry[].record.index)[]
            if not seed_class_draws(se) and not member_seed_elsewhere(se.devices, given.keys, given.values):
                # (a class that reads its seed when it is made: a RandomStream given now is drawn from now, as at its
                # construction, unless the set_params is handed to the other library, which draws; nothing for a
                # set_params given none)
                seed_given_draw(given.keys, given.values, seeds)
        member_state_write_reaches(entry, given.keys)  # lane w824: a write to a Gaussian process kernel
        member_state_own_written(entry, given.keys)  # lane w773: a nested state a clone shares, copied for this write
        member_host_set_params(entry[].plan, entry[].state, entry[].record, given.keys, given.values)
        member_state_shared_written(entry, given.keys)  # lane w776: the other loaded states that name what was written
        # lane wire6: a conformal class / explainer holds the caller's estimators its new values name (two compares
        # for every other family)
        member_state_hold_callers(entry)
        _devices_publish_for(state)  # lane w520-d2a (one length compare for a set_params without devices)
    except error:
        _free_made_all(given)  # (lane wiring-core) a refused set_params: nothing names its folds splitter
        var text = String(error)
        var to = _marked_library(text)
        if to != 0:
            # lane dev-cpu-audit (B6): set_params(device='cpu') of this GPU library's state (or numeric_mode=
            # 'identical' of a fast library's): the old package ran the estimator there after it; the state moves to
            # that library under the same handle (refusal path only: the remake refused in the forward words)
            return _set_params_moved(state, to, n, keys, kinds, numbers, integers, texts, tuples, handles)
        return _refused(text^)
    if len(given.made) > 0:
        # lane wiring-core (parity-wiring's W6 defect: it lived until the process ended): the new cv's folds splitter
        # is owned by the state, freed with it (one length test for every other set_params)
        try:
            _made_owned_by_state(state, given.made)
        except error:
            return _refused(String(error))
    return CAPI_OK


def _named_device_home(n: Int, keys: Int, kinds: Int, texts: Int) -> Bool:
    """Lane dev-cpu-audit: whether a set_params of a CPU state names device 'gpu' or None (this GPU library's device:
    the old package ran the estimator on the installation's GPU after such a set_params). A scan of the call's few
    keys, on a forwarded set_params only; False in the CPU library and for positional values (keys NULL)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    if n <= 0 or keys == 0 or kinds == 0:
        return False
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
    for i in range(n):  # small-loop(the call's named values, a forwarded set_params only)
        if key_words[unsafe_offset=i] == 0 or _c_text(key_words[unsafe_offset=i]) != "device":
            continue
        # lane core-asks (items 2, 4: R, MATLAB and Julia send one text MOJOLEARN_VALUE_UNTYPED): the base kind, the
        # UNTYPED bit off, as column_forward_named_device reads it (`& 63`); device='gpu' from those languages was missed
        var kind = Int(kind_words[unsafe_offset=i]) & ~CAPI_VALUE_UNTYPED
        if kind == SCHEMA_VALUE_NONE:
            return True
        if kind == SCHEMA_VALUE_TEXT and texts != 0:
            var word = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)[unsafe_offset=i]
            if word != 0 and _c_text(word) == "gpu":
                return True
    return False


def _set_params_moved(state: Int, library: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int,
                      texts: Int, tuples: Int, handles: Int) -> Int:
    """Lane dev-cpu-audit (B6; decided item 8): set_params moving THIS library's state to the library a forwarded
    request runs in (`library`: the CPU column's for device='cpu', this column's identical one for numeric_mode=
    'identical'), as the old package ran the estimator on the new device or set after a set_params. The state's blob
    (its settings and its fit: `meta_state_bytes`, the pickle form) is restored by that library (mojolearn_state_load,
    forwarded; device CPU for the CPU column), set_params is made there with the caller's values, then the two table
    entries are exchanged (core/member_state_table.mojo `member_state_swap`): the caller's handle is now the other
    library's state (every later call forwarded there) and the old state is freed here. A refusal on the way leaves
    the caller's state as it was. Once per such set_params, never on a call's success path."""
    try:
        var entry = member_state_find(state)
        var old_family = entry[].family
        var blob = meta_state_bytes(entry[].plan, entry[].record, entry[].state, CAPI_ABI_VERSION)
        var device = DEVICE_CPU if library == COLUMN_FORWARD_CPU_LIBRARY else MEMBER_ROUTE_DEVICE_DEFAULT
        var words = List[Int64](length=2, fill=Int64(0))  # *family, *state of the restored state
        var rc = column_call6(_fwd(_FW_STATE_LOAD, "mojolearn_state_load", library), Int(blob.unsafe_ptr()),
                              len(blob), device, 0, Int(words.unsafe_ptr()), Int(words.unsafe_ptr()) + 8)
        _ = len(blob)  # read by the call above
        if rc != CAPI_OK:
            return rc  # the other library's refusal is this thread's last error
        var made_family = Int(words[0])
        var made = Int(words[1])
        _ = len(words)
        if entry[].index_base != 0:
            # (2026-12-16) the restored state takes the caller's index base BEFORE the set_params made on it, so a
            # 1-based caller's position params (and folds) are taken from that base there (was: the fresh state's 0,
            # so set_params(device = 'cpu', batch_col = 2) read column 2 as the third; the handle keeps its base
            # through the swap). One compare for a 0-based state
            rc = column_call2(_fwd(_FW_INDEX_BASE, "mojolearn_estimator_index_base", library), made,
                              entry[].index_base)
            if rc != CAPI_OK:
                _ = column_call2(_fwd(_FW_FREE, "mojolearn_member_free", library), made_family, made)
                return rc
        _seeds_moved(entry, made)
        rc = column_call9(_fwd(_FW_SET_PARAMS, "mojolearn_estimator_set_params", library), made, n, keys, kinds,
                          numbers, integers, texts, tuples, handles)
        if rc != CAPI_OK:
            var refusal = List[UInt8](length=last_error_get(0, 0) + 1, fill=UInt8(0))
            _ = last_error_get(Int(refusal.unsafe_ptr()), len(refusal))  # kept across the free below
            var words_kept = _c_text(Int(refusal.unsafe_ptr()))
            _ = len(refusal)
            _ = column_call2(_fwd(_FW_FREE, "mojolearn_member_free", library), made_family, made)
            capi_error_set(words_kept^)
            return rc
        try:
            member_state_swap(state, made)
        except problem:
            # (lane capi-root2, item 5: a swap refused (the caller's handle freed meanwhile) leaked the other
            # library's restored state; it is freed there, the refusal kept)
            _ = column_call2(_fwd(_FW_FREE, "mojolearn_member_free", library), made_family, made)
            raise problem^
        _free(old_family, made)  # `made` now names the old state, this library's
        return CAPI_OK
    except error:
        return _refused(String(error))


def _set_params_home(state: Int, family: Int, library: Int, n: Int, keys: Int, kinds: Int, numbers: Int,
                     integers: Int, texts: Int, tuples: Int, handles: Int) -> Int:
    """Lane dev-cpu-audit (B6): set_params(device='gpu' or None) of a CPU state on a GPU installation, the reverse of
    `_set_params_moved`: the CPU library's blob of it (mojolearn_state_save, forwarded, its two-call protocol) is
    restored HERE on this library's device, set_params is made on it, the table entries are exchanged and the old CPU
    state is freed by the CPU library. A refusal on the way leaves the caller's state as it was. Once per such
    set_params."""
    try:
        # (lane capi-root2, item 5: a specification another state copied when it was made is refused here as the CPU
        # library's own set_params refuses it (core/member_host_door.mojo, the `lent_to` words); the fresh state
        # restored below has no `lent_to`, so moving it home bypassed that refusal. The record is read in place: one
        # table entry layout in every library)
        var held_by = member_state_find(state)[].record.lent_to.copy()
        if held_by.byte_length() > 0:
            raise Error("ValueError: mojolearn core C API: this estimator was given to a " + held_by + ", which "
                + "copied it when it was made: set its parameters before giving it, or set them on the " + held_by)
        var size = List[Int64](length=1, fill=Int64(0))
        var save = _fwd(_FW_STATE_SAVE, "mojolearn_state_save", library)
        var rc = column_call5(save, family, state, 0, 0, Int(size.unsafe_ptr()))
        if rc != CAPI_OK:
            return rc
        var blob = List[UInt8](length=max(Int(size[0]), 1), fill=UInt8(0))
        rc = column_call5(save, family, state, Int(blob.unsafe_ptr()), len(blob), Int(size.unsafe_ptr()))
        if rc != CAPI_OK:
            return rc
        var made = 0
        with ProcessLockScope(process_lock_at()):  # a load's rule (lane lock-core): re-entrant under the caller's
            var loaded = meta_state_load(Int(blob.unsafe_ptr()), Int(size[0]), MEMBER_ROUTE_DEVICE, String(""),
                                         CAPI_ABI_VERSION)
            made = _mint(loaded^)
        _ = len(blob)  # read by the load above
        # (2026-12-16) the restored state takes the caller's index base first (the handle keeps it through the swap
        # below), so its folds and position params are taken from that base, as mojolearn_estimator_set_params takes
        # them (was: the fresh state's 0: a 1-based caller's positions read one off)
        var base = member_state_find(state)[].index_base
        member_state_find(made)[].index_base = base
        _seeds_moved(member_state_find(state), made)
        # set_params on the restored state: the entry's own steps, inline (never a call back into
        # mojolearn_estimator_set_params: no recursion between C entries, AGENTS.md part 6)
        var given = _c_named(n, keys, kinds, numbers, integers, texts, tuples, handles, True, List[String](),
                             "mojolearn_estimator_set_params", lends=True, base_state=made)  # lane core12
        var made_entry = member_state_find(made)
        if given.refusal.byte_length() > 0:
            _free(made_entry[].family, made)
            return _named_refusal(given)
        try:
            if base != 0 and made_entry[].record.named():
                _positions_from_base(schema_estimator_ref(made_entry[].record.index)[], given, base)
                ref made_e = schema_estimator_ref(made_entry[].record.index)[]
                _nested_positions_from_base(made_e, made_entry[].record.keys, made_entry[].record.values, given, base,
                                            String(""))
            # (lane capi-root2, item 5: the process lock under the state's rule, and always for a META state, as
            # mojolearn_estimator_set_params takes it; this path reached the body with none held)
            with ProcessLockScope(made_entry[].process_lock,
                                  0 if made_entry[].family == MEMBER_FAMILY_ENSEMBLE else made_entry[].record.mask):
                if member_state_streams_seen() and made_entry[].record.named() and not seed_class_draws(
                        schema_estimator_ref(made_entry[].record.index)[]):
                    var drawn = SeedTaken()  # (as mojolearn_estimator_set_params)
                    seed_given_draw(given.keys, given.values, drawn)
                member_host_set_params(made_entry[].plan, made_entry[].state, made_entry[].record, given.keys,
                                       given.values)
                member_state_hold_callers(made_entry)
            if len(given.made) > 0:
                _made_owned_by_state(made, given.made)
        except problem:
            _free_made_all(given)
            _free(made_entry[].family, made)
            raise problem^
        try:
            member_state_swap(state, made)
        except problem:
            _free(made_entry[].family, made)  # (lane capi-root2, item 5: the restored state was leaked)
            raise problem^
        # `made` now names the old CPU state (its library word the CPU column's): its free is forwarded there
        return mojolearn_member_free(family, made)
    except error:
        return _refused(String(error))


# ---- interface version 14 (lane core-params W4, applied by lane wire5-core): get_params(deep) keys, a framework's
# model description, the method a flagged call runs


#| /* ABI 14 (lane core-params, rows 17, 20): get_param takes `name__key` (a nested state's or a named member's value), a
#|  * member name (its state, or 'drop' / 'passthrough' as TEXT), a whole grid; a waiting set_params' values answer.
#|  * mojolearn_estimator_param_names: scikit-learn's get_params(deep) KEYS of a state made by name (core/member_host_params
#|  * .mojo member_host_param_names): every parameter; with deep != 0 a nested estimator's keys as name__key and the named
#|  * members of a list parameter, depth first. The keys into buf, each ended by its NUL (ABI 17; they were joined by
#|  * "\x1f"; the text buffer protocol: *length first, without the last NUL, buf NULL asks it), *count their number. Read
#|  * each value with mojolearn_estimator_get_param. */
#| int64_t mojolearn_estimator_param_names(int64_t state, int64_t deep, char *buf, int64_t cap, int64_t *length,
#|                                         int64_t *count);
@export
def mojolearn_estimator_param_names(state: Int, deep: Int, buf: Int, cap: Int, length: Int,
                                    count: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_param_names_locked(state, deep, buf, cap, length, count, lock)
    lock.give()
    return rc


def _estimator_param_names_locked(state: Int, deep: Int, buf: Int, cap: Int, length: Int,
                                  count: Int, mut lock: ProcessLockHold) -> Int:
    """scikit-learn's get_params(deep) KEYS of a state made by name (core/member_host_params.mojo
    `member_host_param_names`): every parameter; deep != 0 adds a nested estimator's keys as name__key and the named
    members of a list parameter, depth first. Each ended by its NUL in buf, by the text buffer protocol (*length first,
    without the last NUL; buf NULL asks it; a short buffer refused, nothing written), *count their number. Once per
    get_params. (Lane w712a: was joined at the unit separator, so a member named with one read as two keys.)"""
    if state == 0:
        return _arguments("mojolearn_estimator_param_names: state is 0 (a state made by name)")
    if buf == 0 and length == 0 and count == 0:
        return _arguments("mojolearn_estimator_param_names: buf, length and count are all NULL")
    try:
        var entry = _entry_here(state, "mojolearn_estimator_param_names")
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call6(_fwd(_FW_PARAM_NAMES, "mojolearn_estimator_param_names", entry[].library), state, deep, buf, cap, length,
                                count)
        _state_hold(entry, state, lock)
        var listed = member_host_param_names(entry[].record, deep != 0)
        # lane capi-root2 (thin6-g3 T6, thin7-core FOR 5): only the keys get_param answers for THIS state (a key whose
        # read is refused, a nested state's key the core keeps no value for, is not listed), so no adapter catches a
        # read's refusal to skip a key. One read per key, once per get_params (the adapter reads each key after this)
        var names = List[String](capacity=len(listed))
        for k in range(len(listed)):  # small-loop(the keys of one get_params)
            try:
                _ = member_host_param_value(entry[].record, listed[k])
                names.append(listed[k].copy())
            except:
                pass
        var joined = String("")
        for k in range(len(names)):  # small-loop(the keys of one get_params)
            if k > 0:
                joined += chr(0)
            joined += names[k]
        if length != 0:
            _put(length, joined.byte_length())  # first: a refused buffer still answers the length
        _put_or_skip(count, len(names))
        _copy_name(joined, buf, cap, "the parameter names")
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 14 (lane core-params, row 33): a state made from another framework's model description (core/member_parsnip.mojo):
#|  * framework "parsnip" (tidymodels: model "logistic_reg", mode "classification", parsnip's main arguments by parsnip's
#|  * names and set_engine()'s by the estimator's). The estimator chosen and the arguments converted by the core.
#|  * *family, *state as mojolearn_estimator_new_named's. */
#| int64_t mojolearn_estimator_new_framework(const char *framework, const char *model, const char *mode, int64_t n,
#|                                           const char *const *keys, const int64_t *kinds, const double *numbers,
#|                                           const int64_t *integers, const char *const *texts,
#|                                           const double *const *tuples, const int64_t *const *handles,
#|                                           int64_t *family, int64_t *state);
@export
def mojolearn_estimator_new_framework(framework: Int, model: Int, mode: Int, n: Int, keys: Int, kinds: Int,
                                      numbers: Int, integers: Int, texts: Int, tuples: Int, handles: Int, family: Int,
                                      state: Int) abi("C") -> Int:
    """A state made from another framework's model description (core/member_host_params.mojo
    `member_host_framework_state`; core/member_parsnip.mojo): framework "parsnip" (model, mode, parsnip's main
    arguments by parsnip's names and set_engine()'s by the estimator's). *family, *state as
    mojolearn_estimator_new_named. Once per construction."""
    if family == 0 or state == 0:
        return _arguments("mojolearn_estimator_new_framework: family and state must not be NULL")
    if framework == 0 or model == 0 or mode == 0:
        return _arguments("mojolearn_estimator_new_framework: framework, model and mode must not be NULL")
    var given = _c_named(n, keys, kinds, numbers, integers, texts, tuples, handles, True, List[String](),
                         "mojolearn_estimator_new_framework", lends=True)
    if given.refusal.byte_length() > 0:
        return _named_refusal(given)
    try:
        var made = member_host_framework_state(_c_text(framework), _c_text(model), _c_text(mode), given.keys,
                                               given.values)
        var made_family = made.plan.family
        var handle = _mint(made^)
        if len(given.made) > 0:
            # lane wiring-core (parity-wiring's W6 defect): owned by the made state, freed with it
            try:
                _made_owned_by_state(handle, given.made)
            except error:
                try:
                    _free(made_family, handle)  # the ones it owned go with it; the helper freed the rest
                except:
                    pass
                given.made.clear()
                raise error^
        _put(family, made_family)
        _put(state, handle)
        _devices_publish_for(handle)  # (lane w703e) as every construction; one length compare without devices
        return CAPI_OK
    except error:
        _free_made_all(given)  # (lane wiring-core) a refusal before the ownership: the splitter goes, once
        var text = String(error)
        var column = _construction_column(text, 0, n, keys, kinds, integers, texts, handles)
        if column == _NESTED_CPU or column == _NESTED_IDENTICAL:
            # lane dev-cpu: parsnip's engine asked with device='cpu' of a GPU library: the CPU library makes it
            # (lane dev-cpu-audit: numeric_mode='identical' of a fast library: this column's identical library;
            # refusal path only)
            try:
                return column_call13(_fwd(_FW_NEW_FRAMEWORK, "mojolearn_estimator_new_framework",
                                          _nested_library(column)), framework, model,
                                     mode, n, keys, kinds, numbers, integers, texts, tuples, handles, family, state)
            except problem:
                return _refused(String(problem))
        return _refused(text^)


#| /* ABI 14 (lane core-params, row 26): the method a call of `method` (its index in the estimator's methods) with these
#|  * keywords runs (core/member_call_forms.mojo member_call_flag_choice): a flag keyword set (GaussianProcessRegressor
#|  * .predict's return_std, RFE.get_support's indices) selects another method, answered in *chosen; none set: `method`.
#|  * Two flags set, or a flag whose method this library does not serve, refused in words. */
#| int64_t mojolearn_estimator_method_for(int64_t state, int64_t method, int64_t n, const char *const *keys,
#|                                        const int64_t *kinds, const double *numbers, const int64_t *integers,
#|                                        const char *const *texts, const double *const *tuples,
#|                                        const int64_t *const *handles, int64_t *chosen);
@export
def mojolearn_estimator_method_for(state: Int, method: Int, n: Int, keys: Int, kinds: Int, numbers: Int,
                                   integers: Int, texts: Int, tuples: Int, handles: Int, chosen: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_method_for_locked(state, method, n, keys, kinds, numbers, integers, texts, tuples, handles,
                                          chosen, lock)
    lock.give()
    return rc


def _estimator_method_for_locked(state: Int, method: Int, n: Int, keys: Int, kinds: Int, numbers: Int,
                                 integers: Int, texts: Int, tuples: Int, handles: Int, chosen: Int,
                                 mut lock: ProcessLockHold) -> Int:
    """The method a call of `method` (its index in the estimator's methods) with these keywords runs
    (core/member_call_forms.mojo `member_call_flag_choice`): a flag keyword set (GaussianProcessRegressor.predict's
    return_std) selects another method; none set: `method`. Two flags, or a flag whose method is not served, refused
    in words. Once per call of a method with flags."""
    if state == 0 or chosen == 0:
        return _arguments("mojolearn_estimator_method_for: state and chosen must not be 0 / NULL")
    var given = _c_named(n, keys, kinds, numbers, integers, texts, tuples, handles, True, List[String](),
                         "mojolearn_estimator_method_for", base_state=state)  # lane core12: folds in the state's base
    if given.refusal.byte_length() > 0:
        var owner = _state_library(state) if _nested_column(n, kinds, integers, handles) != _NESTED_NONE else -1
        if owner >= 0:
            # lane dev-cpu: a CPU state's call naming CPU estimators (refusal path only): the CPU library answers (lane
            # dev-cpu-audit: the state's own library, the identical one too)
            try:
                return column_call11(_fwd(_FW_METHOD_FOR, "mojolearn_estimator_method_for", owner), state, method, n,
                                     keys, kinds, numbers, integers, texts, tuples, handles, chosen)
            except error:
                return _refused(String(error))
        return _named_refusal(given)
    try:
        var entry = _entry_here(state, "mojolearn_estimator_method_for")
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            var address = _fwd(_FW_METHOD_FOR, "mojolearn_estimator_method_for", entry[].library)  # first: a refusal frees them once
            _free_made_all(given)  # this library's decoding's folds splitters (none for most calls)
            return column_call11(address, state, method, n, keys, kinds, numbers, integers, texts, tuples, handles,
                                 chosen)
        _state_hold(entry, state, lock)
        if not entry[].record.named():
            raise Error("ValueError: mojolearn core C API: mojolearn_estimator_method_for reads the schema: the state "
                + "was made by mojolearn_member_new, not by name")
        ref e = schema_estimator_ref(entry[].record.index)[]
        if method < 0 or method >= len(e.methods):
            _free_made_all(given)
            return _arguments("mojolearn_estimator_method_for: method " + String(method) + " is not in 0 .. "
                + String(len(e.methods) - 1))
        ref m = e.methods[method]
        _put(chosen, member_call_flag_choice(e, method, m.flag_names, m.flag_methods, m.flag_exclusive, given.keys,
                                             given.values))
        _free_made_all(given)  # (lane wiring-core) a choice keeps nothing: a folds splitter goes now (none: no work)
        return CAPI_OK
    except error:
        _free_made_all(given)
        return _refused(String(error))


#| /* scikit-learn's get_params()[key] of a state made by name: the value it was made with, else the parameter's
#|  * default. *kind MOJOLEARN_VALUE_*, *number, *integer (an INT's exact value, the element count of a NUMBERS /
#|  * ARRAY / DICT value, the count of an ESTIMATOR_LIST), a TEXT into text_buf with its NUL, *text_length the TEXT's
#|  * length in bytes without the NUL (0 for every other kind), *handle (an ESTIMATOR's handle as given, an
#|  * ESTIMATOR_LIST's first). THE TEXT BUFFER PROTOCOL (as every text entry): *text_length is ALWAYS written; a buffer
#|  * too short (text_cap <= *text_length) is refused and nothing is written into it: call again with *text_length + 1
#|  * bytes; text_buf NULL asks the length alone. ABI 9 (amended, lane P3-W1B: text_length added before handle). Every
#|  * pointer but key may be NULL. An unknown key is refused with Python's KeyError words. ABI 10: a value given as
#|  * MOJOLEARN_VALUE_INTEGERS / _TEXTS answers that kind (*integer its count; a TEXTS value's text its items joined by
#|  * "\x1f"). ABI 11 (audit-a3-rust SHARED NEED 2): *number is an ARRAY's (or a matrix INTEGERS value's) COLUMN COUNT, 0
#|  * for a vector, as the value encoding's numbers[i]; a DATETIMES value answers MOJOLEARN_VALUE_DATETIMES; a value given
#|  * LENT answers its plain kind, and *handle THE ADDRESS THE CALLER LENT (no copy; 0 for a value the core copied). */
#| int64_t mojolearn_estimator_get_param(int64_t state, const char *key, int64_t *kind, double *number,
#|                                       int64_t *integer, char *text_buf, int64_t text_cap, int64_t *text_length,
#|                                       int64_t *handle);
@export
def mojolearn_estimator_get_param(state: Int, key: Int, kind: Int, number: Int, integer: Int, text_buf: Int,
                                  text_cap: Int, text_length: Int, handle: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_get_param_locked(state, key, kind, number, integer, text_buf, text_cap, text_length, handle,
                                         lock)
    lock.give()
    return rc


def _estimator_get_param_locked(state: Int, key: Int, kind: Int, number: Int, integer: Int, text_buf: Int,
                                text_cap: Int, text_length: Int, handle: Int, mut lock: ProcessLockHold) -> Int:
    """scikit-learn's get_params()[key] of a state made by name (spec 3.3): the value it was made (or set_params) with,
    else the parameter's default: *kind MOJOLEARN_VALUE_*, *number, *integer (an INT's exact value; the element count
    of a NUMBERS / ARRAY / DICT value, the handle count of an ESTIMATOR_LIST), the TEXT into text_buf (a buffer too
    short is refused, nothing written into it), *text_length the TEXT's length in bytes without its NUL (0 for any
    other kind; written also when the buffer is refused: lane P3-W1B, the buffer protocol of the other text entries),
    *handle (an ESTIMATOR's handle as given; an ESTIMATOR_LIST's first). Every pointer may be NULL. An unknown key is
    refused with Python's KeyError words."""
    if state == 0 or key == 0:
        return _arguments("mojolearn_estimator_get_param: state and key must not be 0 / NULL")
    try:
        var entry = _entry_here(state, "mojolearn_estimator_get_param")
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call9(_fwd(_FW_GET_PARAM, "mojolearn_estimator_get_param", entry[].library), state, key, kind, number,
                                integer, text_buf, text_cap, text_length, handle)
        _state_hold(entry, state, lock)
        var value = _param_value(entry, key)
        _put_or_skip(text_length, value.text.byte_length() if value.kind == SCHEMA_VALUE_TEXT else 0)
        if value.kind == SCHEMA_VALUE_TEXT:
            _copy_name(value.text, text_buf, text_cap, "the text")  # a short buffer: refused, nothing written
        # ABI 10: a value given as INTEGERS / TEXTS answers its wire kind (its elements: get_param_items); a TEXTS
        # value's text is its items joined by "\x1f"
        _put_or_skip(kind, _wire_kind(value))
        if number != 0:
            # ABI 11 (audit-a3-rust SHARED NEED 2): an ARRAY's (or a matrix INTEGERS value's: kind ARRAY with `exact`)
            # COLUMN COUNT, as the value encoding's numbers[i] (0 a vector); a DATETIMES value's likewise
            var shown = (Float64(value.cols) if value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_DATETIMES
                         else value.number)
            # published: a NaN value (a caller's payload, a 'nan' default) as the one float64 NaN word (one compare)
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=number)[] = nan_canon_value_f64(shown)
        if integer != 0:
            var whole = Int(value.integer)
            if (value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY
                    or value.kind == SCHEMA_VALUE_DATETIMES):
                whole = lent_len(value)  # a LENT view's count (lane LENT), else len(numbers)
            elif value.kind == SCHEMA_VALUE_DICT:
                # text keys: n keys and n values; numeric keys: the n keys then the n values in `numbers`
                whole = len(value.keys) if len(value.keys) > 0 else len(value.numbers) // 2
            elif value.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
                whole = len(value.handles)
            if len(value.texts) > 0:
                whole = len(value.texts)
            _put(integer, whole)
        if handle != 0:
            # a LENT array (lane LENT): *handle is the caller's own address, the view the state borrows (no copy)
            _put(handle, Int(value.handles[0]) if len(value.handles) > 0 else value.lent_data)
        return CAPI_OK
    except error:
        return _refused(String(error))


def _wire_kind(value: SchemaValue) -> Int:
    """The MOJOLEARN_VALUE_* a value answers: DATETIMES for a datetimes value (ABI 11; the core's kind 13 is the wire
    kind 13), INTEGERS for one given with exact int64 elements, TEXTS for a list of texts, else its own kind. The C
    wire encoding (decision (r) leaves it here: words of this API, not core logic). Three tests."""
    if value.kind == SCHEMA_VALUE_DATETIMES:
        return CAPI_VALUE_DATETIMES
    if value.kind == CAPI_VALUE_TREE:
        # lane core8 (g2 #6): a nested value (a param_grid, param groups) answers TREE, read whole by
        # mojolearn_estimator_get_param_tree (its node words were read as INTEGERS here)
        return CAPI_VALUE_TREE
    if len(value.exact) > 0:
        return CAPI_VALUE_INTEGERS
    if value.kind == SCHEMA_VALUE_TEXT and len(value.texts) > 0:
        return CAPI_VALUE_TEXTS
    return value.kind


def _param_value(entry: MemberStatePtr, key: Int) raises -> SchemaValue:
    """get_params()[key] of a state made by name (decision (r): the core's lookup, core/member_host_params.mojo
    `member_host_param_value`: the named check, the value it was made or set_params with, else the default, Python's
    KeyError words). The C entry finds the state (`_entry_here`; lane dev-cpu: its caller forwards a CPU state's read
    first, so the state was passed in) and this decodes the key. Once per read."""
    return _param_value_named(entry, _c_text(key))


def _param_value_named(entry: MemberStatePtr, wanted: String) raises -> SchemaValue:
    """`_param_value`'s body for a key already decoded (lane core-forms, B4: get_params reads every key through it, so
    the index base and the record's lookup are the one rule of every get_param read). Once per key read."""
    var value = seed_stream_value(member_host_param_value(entry[].record, wanted))  # (a stream given as a seed)
    # (thin-core audit: the untyped double's resolve here is deleted; the record keeps it resolved, nested states'
    # too: core/member_host_door.mojo `_made_record` -> core/member_untyped.mojo `untyped_resolve_given`)
    if entry[].index_base != 0 and entry[].record.named():
        # lane wiring-core (no adapter shifts an index): a positions param answered in the state's index base (a
        # 1-based language's get_params); one compare for a 0-based state
        ref e = schema_estimator_ref(entry[].record.index)[]
        for j in range(len(e.params)):  # small-loop(the estimator's params, once per such read)
            if (e.params[j].name == wanted and e.params[j].positions_keys and value.kind == SCHEMA_VALUE_DICT
                    and len(value.keys) == 0):
                # (w408a) a numeric-keyed dict's keys answered in the state's base, its values as given (the way
                # back of `_position_keys_from_base`)
                for k in range(len(value.numbers) // 2):  # small-loop(the dict's keys)
                    value.numbers[k] += Float64(entry[].index_base)
                break
            if e.params[j].name == wanted and e.params[j].positions:
                if ((value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY)
                        and value.integer == Int64(SCHEMA_INTEGERS_BOOLS)):
                    # (w408a) a BOOLEAN MASK kept for a param that takes a mask or positions (TotalCountNormalizer's
                    # columns): never shifted, as `_position_value_from_base` takes it (was: a 1-based get_params
                    # answered the mask [1, 0, 1] as [2, 1, 2])
                    break
                var base = entry[].index_base
                if value.kind == CAPI_VALUE_TREE:
                    _tree_positions_moved(value, base)  # (lane w1089) groups given as lists
                    break
                # (lane capi-root2: -1, no position in every base (decided item 4), is answered as -1)
                if value.kind == SCHEMA_VALUE_INT and value.integer != -1:
                    value.integer += Int64(base)
                    value.number += Float64(base)
                for k in range(len(value.numbers)):  # small-loop(the value's positions)
                    if value.numbers[k] != -1.0:
                        value.numbers[k] += Float64(base)
                for k in range(len(value.exact)):  # small-loop(the value's exact positions)
                    if value.exact[k] != -1:
                        value.exact[k] += Int64(base)
    return value^


#| /* ABI 10 (a2-go SHARED NEED 1): THE ELEMENTS of get_params()[key]: `numbers` the value's doubles as stored (a NUMBERS
#|  * / ARRAY value's elements row-major; a DICT with text keys its n values, with numeric keys its n keys then its n
#|  * values; numbers_cap doubles), `integers` an ESTIMATOR_LIST's handles or an INTEGERS value's exact elements
#|  * (integers_cap words), `texts_buf` a DICT's text keys, a TEXTS value's items or an ESTIMATOR_LIST's names, each
#|  * ended by its NUL, back to back (texts_cap bytes: one may hold any character but NUL; lane w712a, ABI 17: they were
#|  * joined by "\x1f"); *count the item count (as get_param's *integer), *texts_length their bytes without the last NUL.
#|  * The counts are written first; a buffer too short for its part is refused before anything is
#|  * written into any. Every pointer but key may be NULL (that part not written). ABI 11: a DATETIMES value answers as an
#|  * INTEGERS value does: its int64 nanoseconds in `integers` (exact) and their float64 views in `numbers`.
#|  * `flags` (ABI 17, lane w712a: was a capacity passed negated): 0, or MOJOLEARN_LAYOUT_COLUMN_MAJOR: a MATRIX value (an
#|  * ARRAY, a matrix INTEGERS or DATETIMES value) in numbers and integers COLUMN-MAJOR, the same one copy in MATLAB's /
#|  * R's / Julia's order (a vector, a list or a dict is the same either way); any other bit is refused. */
#| int64_t mojolearn_estimator_get_param_items(int64_t state, const char *key, int64_t flags, double *numbers,
#|                                             int64_t numbers_cap, int64_t *integers, int64_t integers_cap,
#|                                             char *texts_buf, int64_t texts_cap, int64_t *count,
#|                                             int64_t *texts_length);
@export
def mojolearn_estimator_get_param_items(state: Int, key: Int, flags: Int, numbers: Int, numbers_cap: Int,
                                        integers: Int, integers_cap: Int, texts_buf: Int, texts_cap: Int, count: Int,
                                        texts_length: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_get_param_items_locked(state, key, flags, numbers, numbers_cap, integers, integers_cap,
                                               texts_buf, texts_cap, count, texts_length, lock)
    lock.give()
    return rc


def _estimator_get_param_items_locked(state: Int, key: Int, flags: Int, numbers: Int, numbers_cap: Int, integers: Int,
                                      integers_cap: Int, texts_buf: Int, texts_cap: Int, count: Int,
                                      texts_length: Int, mut lock: ProcessLockHold) -> Int:
    """THE ELEMENTS of get_params()[key] (ABI 10; a2-go SHARED NEED 1: get_param answers a list / array / dict
    value's count only): `numbers` the value's doubles as stored (NUMBERS / ARRAY elements row-major; a DICT with text
    keys its n values, with numeric keys its n keys then its n values), `integers` an ESTIMATOR_LIST's handles or an
    INTEGERS value's exact elements, `texts_buf` a DICT's text keys, a TEXTS value's items or an ESTIMATOR_LIST's
    names, each ended by its NUL; *count the item count (as get_param's *integer), *texts_length the texts' bytes
    without the last NUL; `flags` MEMBER_LAYOUT_COLUMN_MAJOR for a matrix value column-major. Every pointer may be NULL
    (that part not written); a buffer too short for its part is refused before anything is written (the lengths are
    answered first). Once per read."""
    if state == 0 or key == 0:
        return _arguments("mojolearn_estimator_get_param_items: state and key must not be 0 / NULL")
    if (flags & ~MEMBER_LAYOUT_COLUMN_MAJOR) != 0:
        return _arguments("mojolearn_estimator_get_param_items: flags is 0 or MOJOLEARN_LAYOUT_COLUMN_MAJOR, got "
            + String(flags))
    try:
        var entry = _entry_here(state, "mojolearn_estimator_get_param_items")
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call11(_fwd(_FW_GET_PARAM_ITEMS, "mojolearn_estimator_get_param_items", entry[].library), state, key, flags,
                                 numbers, numbers_cap, integers, integers_cap, texts_buf, texts_cap, count, texts_length)
        _state_hold(entry, state, lock)
        var value = _param_value(entry, key)
        if value.lent_data != 0 and value.lent_dtype == MEMBER_F32:
            value = lent_owned(value)  # (PW-4) a float32 view's elements as float64, copied once for this read
        var ints = List[Int64]()
        if len(value.exact) > 0:
            ints = value.exact.copy()
        elif value.kind == SCHEMA_VALUE_ESTIMATOR_LIST or value.kind == SCHEMA_VALUE_ESTIMATOR:
            ints = value.handles.copy()
        # the texts, each ended by its NUL (the last by `_copy_text`'s): lane w712a, one form (was joined by the unit
        # separator, which a text may hold, unless a capacity was passed negated)
        var joined = String("")
        for k in range(len(value.texts)):  # small-loop(a list's texts, once per read)
            if k > 0:
                joined += chr(0)
            joined += value.texts[k]
        if len(value.texts) == 0:
            for k in range(len(value.keys)):  # small-loop(a dict's keys / a list's names, once per read)
                if k > 0:
                    joined += chr(0)
                joined += value.keys[k]
        var doubles = lent_len(value)  # a LENT view's count (lane LENT), else len(numbers)
        var items = doubles
        if len(ints) > 0:
            items = len(ints)
        elif len(value.texts) > 0:
            items = len(value.texts)
        elif value.kind == SCHEMA_VALUE_DICT:
            items = len(value.keys) if len(value.keys) > 0 else len(value.numbers) // 2
        _put_or_skip(count, items)
        _put_or_skip(texts_length, joined.byte_length())
        if numbers != 0 and numbers_cap < doubles:
            return _arguments("mojolearn_estimator_get_param_items: the value holds " + String(doubles)
                + " doubles, numbers holds " + String(numbers_cap))
        if integers != 0 and integers_cap < len(ints):
            return _arguments("mojolearn_estimator_get_param_items: the value holds " + String(len(ints))
                + " integers, integers holds " + String(integers_cap))
        if texts_buf != 0 and texts_cap <= joined.byte_length():
            raise Error("ValueError: mojolearn core C API: the texts need " + String(joined.byte_length() + 1)
                + " bytes, the buffer holds " + String(texts_cap))
        # lane core-forms (B6; was MATLAB's / R's reorder of a matrix value after the copy): a matrix value (its `cols`
        # > 0) in the caller's order, the same one copy
        var column_major = (flags & MEMBER_LAYOUT_COLUMN_MAJOR) != 0
        var matrix_cols = value.cols if (value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_DATETIMES) else 0
        if numbers != 0:
            var dst = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=numbers)
            var src = lent_f64_ptr(value)  # where the elements are: the caller's memory for a LENT view (lane LENT)
            if column_major and matrix_cols > 0 and doubles % matrix_cols == 0:
                var m_rows = doubles // matrix_cols
                for k in range(doubles):  # small-loop(the value's doubles, once per read)
                    dst[unsafe_offset=(k % matrix_cols) * m_rows + k // matrix_cols] = nan_canon_value_f64(src[unsafe_offset=k])
            else:
                # published: a NaN element as the one float64 NaN word in this same copy (one compare an element)
                for k in range(doubles):  # small-loop(the value's doubles, once per read)
                    dst[unsafe_offset=k] = nan_canon_value_f64(src[unsafe_offset=k])
            _ = len(value.numbers)  # read through `src` above: named again past the copy (AGENTS.md part 6)
        if integers != 0:
            var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=integers)
            var n_ints = len(ints)
            if column_major and matrix_cols > 0 and len(value.exact) > 0 and n_ints % matrix_cols == 0:
                var i_rows = n_ints // matrix_cols
                for k in range(n_ints):  # small-loop(the value's integers, once per read)
                    dst[unsafe_offset=(k % matrix_cols) * i_rows + k // matrix_cols] = ints[k]
            else:
                for k in range(n_ints):  # small-loop(the value's integers, once per read)
                    dst[unsafe_offset=k] = ints[k]
        if texts_buf != 0:
            _copy_text(joined, texts_buf, texts_cap)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 15 (lane behind-c-a, E3; same bump): THE PARTS OF get_params()[key], SIZED BY THE CORE: *n_numbers, *n_integers
#|  * and *texts_length are the element counts mojolearn_estimator_get_param_items writes into numbers, integers and
#|  * texts_buf for this value (0 for a part the value has not; *texts_length without the NUL: give texts_cap
#|  * *texts_length + 1). Allocate exactly those and call mojolearn_estimator_get_param_items once: no adapter keeps a
#|  * table of the parts each kind has. Every pointer but key may be NULL. */
#| int64_t mojolearn_estimator_get_param_sizes(int64_t state, const char *key, int64_t *n_numbers, int64_t *n_integers,
#|                                             int64_t *texts_length);
@export
def mojolearn_estimator_get_param_sizes(state: Int, key: Int, n_numbers: Int, n_integers: Int,
                                        texts_length: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_get_param_sizes_locked(state, key, n_numbers, n_integers, texts_length, lock)
    lock.give()
    return rc


def _estimator_get_param_sizes_locked(state: Int, key: Int, n_numbers: Int, n_integers: Int, texts_length: Int,
                                      mut lock: ProcessLockHold) -> Int:
    """THE PARTS OF get_params()[key], SIZED BY THE CORE (lane behind-c-a, E3;
    ~/mojolearn-evidence/briefs-20261210/behind-c-CORE-ENTRIES.md): the element counts mojolearn_estimator_get_param_items
    writes into each of its three buffers (the same rule as its body above: the value's doubles, its exact integers or
    handles, the joined text's bytes without its NUL), 0 for a part the value has not. Was every adapter's per-kind
    table (NUMBERS / ARRAY n doubles, DICT 2n or n, INTEGERS / ESTIMATOR_LIST n integers, texts for DICT / TEXTS /
    ESTIMATOR_LIST: Rust `param_items`, Go `paramItems`, C++, Julia, R, Lean, the Mojo API, Python) and the sizing call
    of get_param_items. Each pointer may be NULL. Once per read; nothing copied."""
    if state == 0 or key == 0:
        return _arguments("mojolearn_estimator_get_param_sizes: state and key must not be 0 / NULL")
    try:
        var entry = _entry_here(state, "mojolearn_estimator_get_param_sizes")
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare), as get_param_items
            return column_call5(_fwd(_FW_GET_PARAM_SIZES, "mojolearn_estimator_get_param_sizes", entry[].library), state,
                                key, n_numbers, n_integers, texts_length)
        _state_hold(entry, state, lock)
        var value = _param_value(entry, key)
        var ints = len(value.exact)
        if ints == 0 and (value.kind == SCHEMA_VALUE_ESTIMATOR_LIST or value.kind == SCHEMA_VALUE_ESTIMATOR):
            ints = len(value.handles)
        var text_bytes = 0
        if len(value.texts) > 0:
            text_bytes = value.text.byte_length()
        else:
            for k in range(len(value.keys)):  # small-loop(a dict's keys / a list's names, once per read)
                text_bytes += value.keys[k].byte_length() + (1 if k > 0 else 0)  # the "\x1f" between two
        _put_or_skip(n_numbers, lent_len(value))
        _put_or_skip(n_integers, ints)
        _put_or_skip(texts_length, text_bytes)
        return CAPI_OK
    except error:
        return _refused(String(error))


#: the forwarded-entry slots of lane core-forms' entries (counting down from 59: 60 .. 63 are taken, see
#: _FW_SET_ATTRIBUTE): mojolearn_estimator_get_params, mojolearn_estimator_present
comptime _FW_GET_PARAMS = 59
comptime _FW_PRESENT = 58


#| /* ABI 15 (lane core-forms, B4; same bump): scikit-learn's get_params(deep) WHOLE, in ONE RESULT (*result; free it with
#|  * mojolearn_result_free), read with the one nested reader: one field per key in mojolearn_estimator_param_names order
#|  * (deep as there; a key whose read is refused refuses the call): an int an int64 rank 0, a float float64 rank 0, a bool BOOL
#|  * rank 0, a text TEXT rank 0 (a list of texts TEXT rank 1), None MOJOLEARN_DTYPE_NONE, a tuple / list of numbers
#|  * float64 rank 1 (exact integers int64) listed in "@nesting" as a TUPLE where the parameter's stated type is a tuple,
#|  * else a LIST; an array float64 (int64) rank 1 / 2; date-times MOJOLEARN_DTYPE_DATETIME_NS; a dict a mapping of its
#|  * entries (each key a segment encoded as MOJOLEARN_NESTING_MAPPING states: a whole numeric key its digits, an empty
#|  * dict an empty mapping listed there), a nested value (MOJOLEARN_VALUE_TREE) its nested fields; an estimator
#|  * the handle GIVEN (a MOJOLEARN_DTYPE_ESTIMATOR field: never a new state; the adapter answers its own model for it), an
#|  * estimator list a LIST of them ((name, handle) TUPLEs when named; 'drop' / 'passthrough' their TEXT). A lent array's
#|  * field holds its elements and "@lent.<key>" (int64) the address the caller lent (the adapter answers its own array).
#|  * One call where the adapter made 1 + N (or 1 + 3N) reads. */
#| int64_t mojolearn_estimator_get_params(int64_t state, int64_t deep, int64_t *result);
@export
def mojolearn_estimator_get_params(state: Int, deep: Int, result: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_get_params_locked(state, deep, result, lock)
    lock.give()
    return rc


def _estimator_get_params_locked(state: Int, deep: Int, result: Int, mut lock: ProcessLockHold) -> Int:
    """scikit-learn's get_params(deep) WHOLE, ONE RESULT (lane core-forms, B4; was every adapter's loop: Julia
    `get_params`, R `.ml_param_values`, MATLAB `get_params`, Lean `getParams`, the Mojo API, Go / Rust / C++: param_names
    then get_param (and E3's sizes and items) per key, 1 + 3N C calls). One field per key, in
    mojolearn_estimator_param_names order (deep as there; a key whose read is refused refuses the call, as Python's
    get_params raises), each
    written by core/answer_fields.mojo `answer_value_fields` from the value get_param reads (`_param_value_named`: the
    index base applied): INT int64, FLOAT float64, BOOL BOOL, TEXT TEXT (TEXTS a TEXT rank 1), None NONE, NUMBERS float64
    rank 1 (INTEGERS int64) listed in "@nesting" as a TUPLE where the parameter's stated type is a tuple else a LIST,
    ARRAY rank 1 / 2, DATETIMES DATETIME_NS, a DICT / TREE nested, ESTIMATOR / ESTIMATOR_LIST the handles GIVEN
    (MOJOLEARN_DTYPE_ESTIMATOR fields, never new states: the adapter maps each to its own model). A LENT value's field is
    its elements, and "@lent.<key>" (int64) the caller's address it lends (the adapter answers its own array for it).
    Once per get_params; nothing per element beyond the one copy of an array value."""
    if state == 0 or result == 0:
        return _arguments("mojolearn_estimator_get_params: state and result must not be 0 / NULL")
    _put(result, 0)
    try:
        var entry = _entry_here(state, "mojolearn_estimator_get_params")
        if column_forward_owned(entry[].library):  # a CPU state's (one compare), as get_param
            return column_call3(_fwd(_FW_GET_PARAMS, "mojolearn_estimator_get_params", entry[].library), state, deep,
                                result)
        _state_hold(entry, state, lock)
        var listed = member_host_param_names(entry[].record, deep != 0)
        var fields = List[ResultArray]()
        var nesting = ResultNesting()
        var named = entry[].record.named()
        for k in range(len(listed)):  # small-loop(the keys of one get_params)
            # audit core-forms: a key param_names lists whose read is refused is the refusal of the whole get_params,
            # as Python's get_params raises (was: left out silently, which hid a defect; Julia's skip was of its own
            # reader's NotImplementedError for a value the C library answered by count only, which this read answers)
            var value = _param_value_named(entry, listed[k])
            var lent_at = value.lent_data
            if value.lent_data != 0 and value.lent_dtype == MEMBER_F32:
                value = lent_owned(value)  # (PW-4) a float32 view's elements as float64, as get_param_items reads it
            var as_tuple = False
            if named:
                ref e = schema_estimator_ref(entry[].record.index)[]
                for j in range(len(e.params)):  # small-loop(the estimator's params: the key's stated type)
                    if e.params[j].name == listed[k] and e.params[j].numbers_tuple:
                        as_tuple = True
            answer_value_fields(value, listed[k], as_tuple, fields, nesting)
            if lent_at != 0:
                fields.append(answer_i64(String("@lent.") + listed[k], Int64(lent_at)))
        var reserved = nesting.fields()
        for i in range(len(reserved)):  # small-loop(the three nesting fields)
            fields.append(reserved[i].copy())
        # get_params returns a mapping even for a class with a single scalar parameter.
        _put(result, result_mint(-1, fields^, RESULT_ANSWER_FIELDS))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 15: THE ELEMENTS of a DATETIMES get_params()[key] in the CALLER'S tick: int64 ticks of `unit` x `unit_count`
#|  * (the mojolearn_strided unit words: D 4, h 5, m 6, s 7, ms 8, us 9, ns 10; floored as numpy's astype), counted from
#|  * 1970-01-01, or from 0000-12-31 with MOJOLEARN_STRIDED_EPOCH_RATA_DIE in `flags` (Julia's DateTime milliseconds).
#|  * The core converts; the adapter wraps the ticks in its own date-time type. NaT stays INT64_MIN. *count the element
#|  * count, written first (ticks may be NULL to ask it; count may be NULL); a ticks_cap too short is refused before
#|  * anything is written; a value that is not DATETIMES, or a calendar unit, is refused in words.
#|  * MOJOLEARN_LAYOUT_COLUMN_MAJOR in `flags` (ABI 17, lane w712): a MATRIX value COLUMN-MAJOR (MATLAB's / Julia's
#|  * order), as in mojolearn_estimator_get_param_items; a vector is the same either way. Any other bit is refused. */
#| int64_t mojolearn_estimator_get_param_times(int64_t state, const char *key, int64_t unit, int64_t unit_count,
#|                                             int64_t flags, int64_t *ticks, int64_t ticks_cap, int64_t *count);
@export
def mojolearn_estimator_get_param_times(state: Int, key: Int, unit: Int, unit_count: Int, flags: Int, ticks: Int,
                                        ticks_cap: Int, count: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_get_param_times_locked(state, key, unit, unit_count, flags, ticks, ticks_cap, count, lock)
    lock.give()
    return rc


def _estimator_get_param_times_locked(state: Int, key: Int, unit: Int, unit_count: Int, flags: Int, ticks: Int,
                                      ticks_cap: Int, count: Int, mut lock: ProcessLockHold) -> Int:
    """ABI 15 (parity-wiring; lane adapters-cost W1 left): THE ELEMENTS of a DATETIMES get_params()[key] in the
    CALLER'S tick: int64 ticks of `unit` x `unit_count` (the mojolearn_strided words: D 4, h 5, m 6, s 7, ms 8, us 9,
    ns 10; floored as numpy's astype), counted from 1970-01-01 or, with MOJOLEARN_STRIDED_EPOCH_RATA_DIE in `flags`,
    from 0000-12-31 (Julia's DateTime milliseconds): the core converts, the adapter wraps the ticks in its own type.
    NaT stays INT64_MIN. *count the element count (written first; `ticks` may be NULL to ask it); a `ticks_cap` too
    short is refused before anything is written. A value that is not DATETIMES is refused in words. Once per read."""
    if state == 0 or key == 0:
        return _arguments("mojolearn_estimator_get_param_times: state and key must not be 0 / NULL")
    if (flags & ~(ADMIT_STRIDED_EPOCH_RATA_DIE | MEMBER_LAYOUT_COLUMN_MAJOR)) != 0:
        return _arguments("mojolearn_estimator_get_param_times: flags holds MOJOLEARN_STRIDED_EPOCH_RATA_DIE and "
            + "MOJOLEARN_LAYOUT_COLUMN_MAJOR only, got " + String(flags))
    try:
        var entry = _entry_here(state, "mojolearn_estimator_get_param_times")
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call8(_fwd(_FW_GET_PARAM_TIMES, "mojolearn_estimator_get_param_times", entry[].library), state, key, unit,
                                unit_count, flags, ticks, ticks_cap, count)
        _state_hold(entry, state, lock)
        var value = _param_value(entry, key)
        if value.kind != SCHEMA_VALUE_DATETIMES:
            return _arguments("mojolearn_estimator_get_param_times: " + _c_text(key) + " does not hold date-times")
        var exact = len(value.exact) > 0
        var n = len(value.exact) if exact else len(value.numbers)
        _put_or_skip(count, n)
        if ticks == 0:
            return CAPI_OK
        if ticks_cap < n:
            return _arguments("mojolearn_estimator_get_param_times: the value holds " + String(n)
                + " date-times, ticks holds " + String(ticks_cap))
        var per = admission_ns_per_tick(unit, unit_count, "mojolearn_estimator_get_param_times")
        var shift = Int64(0)
        if (flags & ADMIT_STRIDED_EPOCH_RATA_DIE) != 0:
            shift = admission_epoch_shift_ticks(ADMIT_DTYPE_DATETIME, unit, unit_count,
                                                "mojolearn_estimator_get_param_times")
        var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ticks)
        # lane w712 (was Julia's permutedims and MATLAB's ml_reorder of the ticks after the copy): a matrix value written
        # column by column when asked; row-major, or a vector, is one run of n
        var by_column = (flags & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and value.cols > 0 and n % value.cols == 0
        var cols = value.cols if by_column else 1
        var rows = n // cols
        for r in range(rows):  # small-loop(the value's date-times, once per read; a vector is one column)
            for c in range(cols):
                var k = r * cols + c
                dst[unsafe_offset=c * rows + r] = admission_ns_ticks(value.exact[k] if exact else Int64(Int(value.numbers[k])), per,
                                                       shift)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* One entry of a search's param_grid (or param_distributions): `grid` the index of its dict in a list of dicts
#|  * (0 for one dict), `key` the parameter, its n candidate values (kinds[i], numbers[i], integers[i], texts[i],
#|  * tuples[i], handles[i], as named values without names). Called once per (dict, key), before the fit. An empty
#|  * list is refused in scikit-learn's words. */
#| int64_t mojolearn_estimator_grid(int64_t state, int64_t grid, const char *key, int64_t n, const int64_t *kinds,
#|                                  const double *numbers, const int64_t *integers, const char *const *texts,
#|                                  const double *const *tuples, const int64_t *const *handles);
@export
def mojolearn_estimator_grid(state: Int, grid: Int, key: Int, n: Int, kinds: Int, numbers: Int, integers: Int,
                             texts: Int, tuples: Int, handles: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_grid_locked(state, grid, key, n, kinds, numbers, integers, texts, tuples, handles, lock)
    lock.give()
    return rc


def _estimator_grid_locked(state: Int, grid: Int, key: Int, n: Int, kinds: Int, numbers: Int, integers: Int,
                           texts: Int, tuples: Int, handles: Int, mut lock: ProcessLockHold) -> Int:
    """One entry of a search's param_grid / param_distributions (spec 3.3; core/member_host_door.mojo
    `member_host_grid`): dict `grid` (its index in a list of dicts), key `key`, its n candidate values (as named values
    without names: kinds[i], numbers[i], ...). Once per (dict, key), before the fit."""
    if state == 0 or key == 0:
        return _arguments("mojolearn_estimator_grid: state and key must not be 0 / NULL")
    if n < 0 or n > _NAMED_MAX:
        # before the key list below is built from n (lane AUDIT-W2-CAPI); `_c_named` refuses the rest in its words
        return _arguments("mojolearn_estimator_grid: n is 0 .. " + String(_NAMED_MAX) + " candidate values, got "
            + String(n))
    try:
        var wanted = _c_text(key)
        var order = List[String](capacity=max(n, 0))
        for _ in range(n):  # small-loop(the candidates of one grid entry: each named by the key)
            order.append(wanted.copy())
        # lane core-audit2: the locks BEFORE the candidates are decoded (`_c_named` reads a candidate estimator's record:
        # a grid of Sequentials), by the call rule (`_call_locks`: the search's own rule, plus the process lock and every
        # named STATE_LOCKED candidate's own lock); a forwarded grid entry takes them in the library that runs it
        try:
            var pre = member_state_find(state)
            if not column_forward_owned(pre[].library):
                _call_locks(pre, state, n, kinds, integers, handles, lock)
        except:
            pass  # a stale handle: refused below in the entry's words (nothing taken)
        var given = _c_named(n, 0, kinds, numbers, integers, texts, tuples, handles, True, order,
                             "mojolearn_estimator_grid", base_state=state)  # lane core12: folds in the state's base
        if given.refusal.byte_length() > 0:
            var owner = _state_library(state) if _nested_column(n, kinds, integers, handles) != _NESTED_NONE else -1
            if owner >= 0:
                # lane dev-cpu: a CPU search's candidates made with device='cpu' (refusal path only): the CPU library's
                # (lane dev-cpu-audit: the search state's own library, the identical one too)
                return column_call10(_fwd(_FW_GRID, "mojolearn_estimator_grid", owner), state, grid, key, n, kinds,
                                     numbers, integers, texts, tuples, handles)
            return _named_refusal(given)
        try:
            var entry = _entry_here(state, "mojolearn_estimator_grid")
            if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's grid (one compare)
                var address = _fwd(_FW_GRID, "mojolearn_estimator_grid", entry[].library)  # first: a refusal frees them once
                _free_made_all(given)  # this library's decoding's folds splitters (the CPU library makes its own)
                return column_call10(address, state, grid, key, n, kinds, numbers, integers, texts, tuples, handles)
            if entry[].index_base != 0 and entry[].record.named():
                # (2026-12-16) a 1-based search's candidates of a position param of its estimator ("batch_col",
                # "combat__batch_col") taken from that base, as set_params on the estimator takes them (was: set on
                # the clones as given, one off). One compare for a 0-based search
                ref se = schema_estimator_ref(entry[].record.index)[]
                if _has_estimator_param(se):
                    _nested_positions_from_base(se, entry[].record.keys, entry[].record.values, given,
                                                entry[].index_base, String("estimator__"))
            member_host_grid(entry[].record, grid, wanted, given.values)
            member_seed_keep(entry)  # (a RandomStream among the candidate seeds is held)
        except error:
            _free_made_all(given)  # (lane wiring-core) a refused entry: nothing names its folds splitters
            raise error^
        if len(given.made) > 0:
            # lane wiring-core (parity-wiring's W6 defect): a candidate cv's folds splitter is kept by the search's
            # record: owned by its state, freed with it (one length test otherwise)
            _made_owned_by_state(state, given.made)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* Explicit folds of a `cv` parameter: fold `fold` (given in order 0, 1, ...) of n_train train and n_test test row
#|  * numbers (int64; one below 0 counts from the end), before the fit. */
#| int64_t mojolearn_estimator_folds(int64_t state, int64_t fold, const int64_t *train, int64_t n_train,
#|                                   const int64_t *test, int64_t n_test);
@export
def mojolearn_estimator_folds(state: Int, fold: Int, train: Int, n_train: Int, test: Int, n_test: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_folds_locked(state, fold, train, n_train, test, n_test, lock)
    lock.give()
    return rc


def _estimator_folds_locked(state: Int, fold: Int, train: Int, n_train: Int, test: Int, n_test: Int,
                            mut lock: ProcessLockHold) -> Int:
    """Explicit folds of a `cv` parameter (spec 3.3; core/member_host_door.mojo `member_host_folds`): fold `fold`'s
    train and test row numbers (int64, borrowed for the call; one below 0 counts from the end), given in order 0, 1, ...
    before the fit."""
    if state == 0:
        return _arguments("mojolearn_estimator_folds: state is 0 (a state made by name)")
    try:
        var entry = _entry_here(state, "mojolearn_estimator_folds")
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's (one compare)
            return column_call6(_fwd(_FW_FOLDS, "mojolearn_estimator_folds", entry[].library), state, fold, train, n_train, test, n_test)
        _state_hold(entry, state, lock)
        member_host_folds(entry[].record, fold, train, n_train, test, n_test)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* The WARNINGS a fit left (UMAP's n_neighbors truncation, a forest's max_samples ignored, ...), as Python raises
#|  * them: index -1 answers *count alone; index i writes warning i's text into buf (UTF-8 with a NUL; a buffer too
#|  * short is refused, nothing written into it, *length still set: call again with *length + 1 bytes; buf NULL asks
#|  * the length alone), *length its length in bytes without the NUL and *category its class
#|  * (MOJOLEARN_NOTICE_CATEGORY_USER 1 UserWarning, _RUNTIME 2 RuntimeWarning, _UNDEFINED_METRIC 3
#|  * UndefinedMetricWarning, ABI 15 _DATA_CONVERSION 4 DataConversionWarning, _DEPRECATION 5 DeprecationWarning,
#|  * _COMPLEX 6 numpy's ComplexWarning, _NUMERIC_SPEED 7 NumericProfileSpeedWarning, _FIT_FAILED 8 scikit-learn's
#|  * FitFailedWarning, _OPTIMIZE 9 SciPy's OptimizeWarning: mojolearn_estimators.h). Every pointer may be NULL.
#|  * A meta-estimator's warnings are its members' and its own, in the order of their fits, as scikit-learn's appear while
#|  * a fit runs; after a refused fit, those given before the refusal. */
#| int64_t mojolearn_estimator_notice(int64_t family, int64_t state, int64_t index, char *buf, int64_t cap,
#|                                    int64_t *length, int64_t *category, int64_t *count);
@export
def mojolearn_estimator_notice(family: Int, state: Int, index: Int, buf: Int, cap: Int, length: Int, category: Int,
                               count: Int) abi("C") -> Int:
    var lock = ProcessLockHold(0)  # the process lock: taken in the body, given back here
    var rc = _estimator_notice_locked(family, state, index, buf, cap, length, category, count, lock)
    lock.give()
    return rc


def _estimator_notice_locked(family: Int, state: Int, index: Int, buf: Int, cap: Int, length: Int, category: Int,
                             count: Int, mut lock: ProcessLockHold) -> Int:
    """THE FITTED STATE'S WARNINGS AS TEXT (lane RECONCILE's decided channel, core/member_notice_text.mojo): the
    state's pending fit notices rendered in the Python door's words and order; index -1 answers *count alone; index i
    its text (UTF-8, NUL-ended; a short buffer refused, nothing written), *length and *category
    (MOJOLEARN_NOTICE_CATEGORY_*). Rendered per call (a handful of notices)."""
    try:
        var entry = _entry(family, state)
        if column_forward_owned(entry[].library):  # lane dev-cpu: a CPU state's notices (one compare)
            return column_call8(_fwd(_FW_NOTICE, "mojolearn_estimator_notice", entry[].library), family, state, index, buf, cap, length,
                                category, count)
        _state_hold(entry, state, lock)
        if len(entry[].record.call_notice_texts) > 0:
            # lane wire6 (the per-call notice channel): the warnings the LAST call raised (it answered CAPI_NOTICED),
            # read before any fit's; one length test for every state without them
            ref texts = entry[].record.call_notice_texts
            if count != 0:
                _put(count, len(texts))
            if index < 0:
                return CAPI_OK
            if index >= len(texts):
                return _arguments("mojolearn_estimator_notice: index " + String(index) + " is not in 0 .. "
                    + String(len(texts) - 1))
            if length != 0:
                _put(length, texts[index].byte_length())
            if category != 0:
                _put(category, entry[].record.call_notice_categories[index])
            _copy_name(texts[index], buf, cap, "the notice text")
            return CAPI_OK
        if meta_search_renews(entry[].plan):
            # a search renders its own warnings (core/meta_admit_search.mojo: the sampler's, the failed scores' words,
            # the FitFailedWarning, the non-finite means), read at every call (audit-p3-e1c W-5); one family compare
            # for every other state. Lane audit-late-a (design-choices WIRING W1, not applied by wire6): rendered ONCE
            # per fit into the record (`meta_search_notices_keep`, one Int compare when current) and read in place;
            # was a copy of every kept text at every read (the count, then each index: O(N^2) strings)
            seam_meta_search_notices_keep(entry)
            ref kept_texts = entry[].record.notice_texts
            var n_kept = len(kept_texts)
            if count != 0:
                _put(count, n_kept)
            if index < 0:
                return CAPI_OK
            if index >= n_kept:
                return _arguments("mojolearn_estimator_notice: index " + String(index) + " is not in 0 .. "
                    + String(n_kept - 1))
            if length != 0:
                _put(length, kept_texts[index].byte_length())
            if category != 0:
                _put(category, entry[].record.notice_categories[index])
            _copy_name(kept_texts[index], buf, cap, "the notice text")
            return CAPI_OK
        if (entry[].record.mask & MEMBER_CAN_NOTICES) == 0:
            # a family that keeps no notices (most of them: every R fit asks once): no plan copy, no member call
            # (audit P3-W1-AUDIT: the R runtime reads the notices after every fit)
            if count != 0:
                _put(count, 0)
            if index < 0:
                return CAPI_OK
            return _arguments("mojolearn_estimator_notice: index " + String(index) + " is not in 0 .. -1 (the "
                + "state has no warnings)")
        # the kept plan's member carries no capability mask (core/member_route_resolve.mojo: resolved with
        # capabilities 0), and core/member_notices.mojo `member_notices_take` asks MEMBER_CAN_NOTICES of it: the
        # state's kind-exact mask (its record's, read once at construction) is given to a copy of the plan here
        var plan = entry[].plan.copy()
        plan.member.capabilities = entry[].record.mask
        var notes = member_notices_render_named(plan, entry[].state, entry[].record)
        if count != 0:
            _put(count, notes.count())
        if index < 0:
            return CAPI_OK
        if index >= notes.count():
            return _arguments("mojolearn_estimator_notice: index " + String(index) + " is not in 0 .. "
                + String(notes.count() - 1))
        # *length and *category first (audit P3-W1-AUDIT): a buffer too short is refused with nothing written into
        # it, and the caller still learns the length it needs (buf NULL: the length alone)
        if length != 0:
            _put(length, notes.texts[index].byte_length())
        if category != 0:
            _put(category, notes.categories[index])
        _copy_name(notes.texts[index], buf, cap, "the notice text")
        return CAPI_OK
    except error:
        return _refused(String(error))


# ---- THE FUNCTIONS (ABI 9; lane P3-F0's bodies, its audit's changes and lane RECONCILE's ranks; core/function_route.mojo)


struct _Views(Movable):
    var keys: List[String]
    var views: List[FunctionView]

    def __init__(out self):
        self.keys = List[String]()
        self.views = List[FunctionView]()


def _c_views(n: Int, keys: Int, data: Int, ranks: Int, shapes: Int, dtypes: Int, what: String) raises -> _Views:
    """A call's arrays (keys != 0) or dsts (keys 0: positional over the visible outputs), each BORROWED: only its
    words are read here, once per call. Array i is `ranks[i]` (0 .. 8) with `shapes[i]` its extents, row-major
    (core/function_call.mojo `FunctionView.ranked`: a rank outside 0 .. 8, a missing shape or a negative extent is
    refused in words). A NULL entry is "not given" (an optional array absent; an output kept in the RESULT); a NULL
    entry whose shape holds elements is refused. `data` may be 0 for a sizing question (no data read)."""
    var given = _Views()
    if n > _NAMED_MAX:
        raise Error("ValueError: mojolearn core C API: " + what + ": " + String(n) + " entries, at most "
            + String(_NAMED_MAX))
    if n < 0 or (n > 0 and (ranks == 0 or (data != 0 and dtypes == 0))):
        raise Error("ValueError: mojolearn core C API: " + what + ": the ranks and dtypes arrays must hold "
            + String(n) + " entries")
    var rk = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ranks)
    var t = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dtypes)
    if n > 0:
        # (lane w1351: the two lists sized once for the call's n entries, n checked above; each grew an entry at a time,
        # an allocation and a move of what it held at each doubling, in every function call and every sizing)
        given.views.reserve(n)
        if keys != 0:
            given.keys.reserve(n)
    for i in range(n):  # small-loop(the call's arrays, once per call)
        if keys != 0:
            given.keys.append(_c_text(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)[unsafe_offset=i]))
        var address = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=data)[unsafe_offset=i] if data != 0 else 0
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=shapes)[unsafe_offset=i] if shapes != 0 else 0
        var rank = Int(rk[unsafe_offset=i])
        if address == 0 and (rank == 0 or at == 0 or keys == 0) and data != 0:
            # not given (an optional array left out), or a None item of an ARRAY LIST (lane core12: NULL data with
            # rank 0 is the one None form in every language; an empty array has rank >= 1 and its shape). A NULL DST
            # (keys 0) is an output kept in the RESULT whatever its words say (lane r8-cpp-rust: they are the sizing
            # answer's, passed back as given: rank -1 for an output the entry shapes, extent -1 for a data-sized one;
            # read as an array they were refused "an array's rank is 0 .. 8, got -1" / "extent 0 is -1", 1,559 C++
            # function-case lines of round 8, though the header and this function's note say NULL keeps it)
            given.views.append(FunctionView.no_array())
            continue
        if address != 0 and dtypes != 0 and (Int(t[unsafe_offset=i]) & ADMIT_LAYOUT_STRIDED) != 0:
            # interface version 14 (lane core-admission W-ADM3): a `mojolearn_strided` descriptor (its rank / shape
            # words unread): admitted by the core's function body (core/function_call.mojo `_strided_views`)
            given.views.append(FunctionView(address, 1, 0, Int(t[unsafe_offset=i])))
            continue
        var view = FunctionView.ranked(address, rank, at, Int(t[unsafe_offset=i]) if dtypes != 0 else 0)
        if address == 0 and data != 0 and view.count() > 0:
            raise Error("ValueError: mojolearn core C API: " + what + " " + String(i) + " is NULL with "
                + String(view.count()) + " elements")
        given.views.append(view)
    return given^


def _function_keeps_tree(function: Int, key: String) raises -> Bool:
    """Whether `key` names a "tree_structure" param of `function` (thin-core audit: digest's value stays a TREE, never
    read as explicit folds). Read only for a TREE value given to a function; one Bool for a function with no TREE
    params."""
    var plan = function_plan_at(function)
    if not plan[].params.tree_params:
        return False
    for j in range(len(plan[].params.params)):  # small-loop(the function's parameters, for a TREE value only)
        if plan[].params.params[j].name == key:
            return plan[].params.params[j].tree_structure
    return False


def _reads_text_column(function: Int, name: String) -> Bool:
    """ABI 16 (lane w663, L2): whether function `function`'s parameter `name` is read as a TEXT COLUMN in place (its
    layout lends it with offsets: core/function_call.mojo FunctionTextSpec.offsets_slot), so a column given to it stays
    a view (no String per value). False for any other call (`function` -1: a construction, a method, set_params) and
    for every other parameter. Once per column value per call: one acquire load of the built plan, then its few lent
    texts."""
    if function < 0:
        return False
    try:
        var plan = function_plan_at(function)
        for t in range(len(plan[].layout.texts)):  # small-loop(the function's lent texts: a few)
            if plan[].layout.texts[t].offsets_slot >= 0 and plan[].layout.texts[t].param == name:
                return True
    except:
        return False  # a plan the call cannot build is refused by the call itself, in its words
    return False


def _function_order(function: Int, keys: Int, n: Int) raises -> List[String]:
    """The function's parameter names in the schema's order when the caller passes POSITIONAL values (`keys` NULL,
    n > 0; docs/plans/C_LIBRARY_NN_SURFACE.md 6.2 D1); empty otherwise (nothing read)."""
    var names = List[String]()
    if keys != 0 or n <= 0:
        return names^
    var plan = function_plan_at(function)
    for j in range(len(plan[].params.params)):  # small-loop(the function's parameters, once per positional call)
        names.append(plan[].params.params[j].name.copy())
    return names^


#| /* The number of functions the library describes, and the public path of function `index` ("metrics.r2_score"; a
#|  * top-level function its name) into buf (NUL-terminated, at most cap-1 bytes), *length its full length. */
#| int64_t mojolearn_function_count(void);
@export
def mojolearn_function_count() abi("C") -> Int:
    return function_count()


#| int64_t mojolearn_function_name(int64_t index, char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_function_name(index: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    try:
        var name = function_name(index)
        _copy_text(name, buf, cap)
        if length != 0:
            _put(length, name.byte_length())
        return CAPI_OK
    except error:
        return _arguments_as_raised(String(error))


def _publish_verify_commands() raises:
    """Lane wire6 (core-verify-commands W-VC1): the verify subcommands' entry published for its LATE-BOUND route row
    (core/function_rows_verify_commands.mojo: importing it there would close a module cycle through the core verify).
    One lock and a scan of a list of a few, once per function lookup / describe / verify run; a repeat is a no-op.
    Lane w878: this library's C entries (`verify_publish_c_entries`) are NOT published here any more:
    mojolearn_function_describe runs this function and its own address is one of them, so it reached itself (the name
    lint's address-cycle, AGENTS.md part 6). They are published at the handshake (mojolearn_core_abi_version) and, for
    a caller that made none, by mojolearn_function_find, mojolearn_verify_run and mojolearn_verify_multi_gpu, none of
    which any published entry reaches."""
    member_late_publish(VERIFY_COMMANDS_LATE_KEY, verify_commands_fn_entry_v1)


def _function_find_inside(name: Int, function: Int) abi("C") -> Int:
    """The published form of `mojolearn_function_find` for a call made from INSIDE the library (the single-cell
    workflow, formats/single_cell_exec.mojo through core/verify_c.mojo `verify_c_function_find`): the same find,
    WITHOUT the publications. The exported entry publishes this table first (`verify_publish_c_entries`), which
    takes the table's addresses: publishing the exported entry's own address there made it reach itself (the name
    lint's address-cycle: the form that deadlocks the compiler, AGENTS.md part 6). A step or a node names a plain
    function, never a late-bound verify row, so nothing needs publishing here."""
    if name == 0 or function == 0:
        return _arguments("mojolearn_function_find: name and function must not be NULL")
    try:
        _put(function, function_find(_c_text(name)))
        return CAPI_OK
    except error:
        return _refused(String(error))


def _function_signature_inside(function: Int, buf: Int, cap: Int, length: Int, unused: Int) abi("C") -> Int:
    """Lane w885: the signature of function `function` as its reference writes it (core/function_call.mojo
    FunctionLayout.signature) into `buf` with its NUL when `cap` holds it, and its bytes into *length, always. Published
    for a Session's function nodes only (core/verify_c.mojo `verify_c_function_signature`), never exported: every
    language's module functions carry the signature in their own form."""
    if length == 0:
        return _arguments("a function's signature needs a length to write")
    try:
        var plan = function_plan_at(function)
        var size = plan[].layout.signature.byte_length()
        _put(length, size)
        if size < cap:
            _copy_text(plan[].layout.signature, buf, cap)
        return CAPI_OK
    except error:
        return _refused(String(error))


def _member_signature_inside(path: Int, buf: Int, cap: Int, length: Int, kind: Int) abi("C") -> Int:
    """Lane w897: what the path `path` names into *kind (0 no class, 1 a class, 2 a method or a fitted attribute of one), and
    the arguments it takes by position (core/member_schema_types.mojo SchemaEstimator.signature, SchemaMethod.signature; ""
    for an attribute) into `buf` with its NUL when `cap` holds it, its bytes into *length. A member the class has not is
    refused in Python's words. Published for a Session's estimator calls only (core/verify_c.mojo
    `verify_c_member_signature`), never exported."""
    if length == 0 or kind == 0:
        return _arguments("a path's signature needs a length and a kind to write")
    try:
        var text = _c_text(path)
        _put(kind, 0)
        _put(length, 0)
        var which = schema_find(text)
        var dot = text.rfind(".")
        if which < 0 and dot > 0:
            which = schema_find(String(text[byte=:dot]))
            if which >= 0:
                _put(kind, 2)
        elif which >= 0:
            _put(kind, 1)
            dot = -1
        if which < 0:
            return CAPI_OK
        ref e = schema_estimator_ref(which)[]
        var signature = e.signature.copy()
        if dot > 0:
            var member = String(text[byte=dot + 1:])
            signature = String("")
            var attribute = False
            for k in range(len(e.attributes)):  # small-loop(the class's fitted attributes)
                attribute = attribute or e.attributes[k].name == member
            if not attribute:
                signature = e.methods[schema_method_index(e, member)].signature.copy()
        _put(length, signature.byte_length())
        if signature.byte_length() < cap:
            _copy_text(signature, buf, cap)
        return CAPI_OK
    except error:
        return _refused(String(error))


def _node_method(estimator: Int, method: Int, index: Int, name_buf: Int, name_cap: Int, states: Int, op: Int,
                 fit_output: Int, inputs: Int, output: Int, output_dtype: Int, role: Int, query: Int) abi("C") -> Int:
    """mojolearn_estimator_method as an estimator node asks it (core/verify_c.mojo `verify_c_method`; lane w887), with one
    answer more where that entry writes the method count: into `states`, bit k when output k of the method is a NEW state
    (SCHEMA_OUT_STATE), whose two int64 words no other answer tells from any two numbers. Once per node per session."""
    var rc = mojolearn_estimator_method(estimator, method, index, name_buf, name_cap, 0, op, fit_output, inputs, output,
                                        output_dtype, role, query)
    if rc != CAPI_OK:
        return rc
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        ref m = e.methods[schema_method_index(e, _c_text(method))]
        var made = 0
        for k in range(len(m.out_kinds)):  # small-loop(the outputs of one method)
            if m.out_kinds[k] == SCHEMA_OUT_STATE:
                made |= 1 << k
        _put(states, made)
        return CAPI_OK
    except error:
        return _refused(String(error))


def _state_class_inside(state: Int, buf: Int, cap: Int, length: Int, unused: Int) abi("C") -> Int:
    """mojolearn_estimator_class as an estimator node asks it of a state another state answered (best_estimator_; lane
    w887), in the published table's five-word form (`unused` is not read). Once per such state."""
    return mojolearn_estimator_class(state, buf, cap, length)


def _array_read_there(index: Int, op: Int) raises -> Bool:
    """Whether a method of operation `op` of the schema estimator `index` (negative: a state not made by name) declares a
    keyword array that its member reads where it lies on a device (the schema's "device_read"; audit w1090b). A walk of
    the estimator's methods and their arrays, a handful, once a question of a state whose X is read there."""
    if index < 0:
        return False
    ref e = schema_estimator_ref(index)[]
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once a question)
        if e.methods[i].op != op:
            continue
        for j in range(len(e.methods[i].arrays)):  # small-loop(one method's keyword arrays)
            if e.methods[i].arrays[j].device_read != 0:
                return True
    return False


def _member_reads_inside(family: Int, state: Int, op: Int, query: Int, reads: Int) abi("C") -> Int:
    """Lane w887: into *reads, 1 when the fitted state reads the float32 rows of its operation `op` (`query` its family
    query, -1 none) where they lie on the device, 3 when its fit or partial_fit reads y there too (lanes w1090, w1108), else 0: the kind's own
    answer (core/member_abi.mojo THE DEVICE HAND-OFF), for every operation, family and vendor (lane w1132). A session's
    words become a hand-off slot by one copy on the store's context, which is the session's (x_prep/store_slot.mojo;
    XP_DEV_LENT), and a member on another context copies the slot into a buffer of its own (core/fold_x_device.mojo
    `fold_x_fill`), on Metal as elsewhere. A score is lent X, and its y and weights (3, bit 8; lane w1143) where it is the
    accuracy or the R^2 of its predictions (core/member_host_door.mojo `member_host_score_reads`). A fit is asked of a state
    not yet fitted.
    Bit 4: a fit's sparse keyword array that the schema declares read on the device (`_array_read_there`).
    Bit 8 (lane w1090c): a fit's sample weights, for a kind that reads them in a slot (MEMBER_DEVICE_W_FIT).
    Bit 16 (lane w1132c): float64 words as well as float32 ones. Bit 32: the fit's y though it has no X. Bit 64 alone (lane
    w1143): the arrays of the method's block (core/device_array_rule.mojo `member_array_lent_method`). Bit 128 (lane w1143): an
    int32 or a float64 matrix X as well, which becomes a slot of float32 rows on the device. Bit 256 (lane w1145): the y of a
    call that is no fit, a second operand. X OF ANY RANK is lent where bit 1 stands (lane w1183): `_strided_in` lays it out in
    the method's form or refuses it, as a host X (before, a particle filter's vector had a bit of its own, 512), and so are the
    keyword arrays of core/device_array_rule.mojo `member_keyword_lent`. Bit 512 with bit 16 (lane w1180): a Prophet model's
    times, a vector of float32, int32 or float64 numbers, each in its own width.
    Published for a Session's estimator nodes only, never exported. (Lane w1452: and asked by this root itself of a caller's
    own device tensors, `_callers_placed`.)"""
    if reads == 0:
        return _arguments("the answer must not be NULL")
    try:
        _put(reads, 0)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var entry = _entry(family, state)
            var fits = op == MEMBER_OP_FIT or op == MEMBER_OP_PARTIAL_FIT
            var said = entry[].record.reads  # (core/abi/abi_reads.mojo: the kind's own words, kept at its construction)
            if (member_array_lent_method(family, query) and op == MEMBER_OP_PREDICT and not column_forward_owned(entry[].library)
                    and entry[].record.pending == 0 and len(entry[].record.devices) == 0):
                # (lane w1143) bit 64: a method whose rows and targets are arrays of its block, fitted or not
                if (member_host_mask(entry[].plan, entry[].state) & MEMBER_DEVICE_X_FIT) != 0:
                    _put(reads, 64)
                return CAPI_OK
            # (lane w1145: a Kalman filter has no fit, and a stateless preparation class transforms before one; lane w1180: and
            # a Gaussian process answers its prior before one)
            if (column_forward_owned(entry[].library) or (not fits and not entry[].record.fitted
                                                          and (said & MEMBER_READS_UNFITTED) == 0)
                    or entry[].record.pending != 0 or len(entry[].record.devices) > 0):
                return CAPI_OK
            var host_only = host_only_reason(entry[].plan, op)  # (lane w1132c: refused in words, never brought home in silence)
            if host_only.byte_length() > 0:
                raise Error("NotImplementedError: mojolearn: " + entry[].record.name + " does not read a session's tensor: "
                    + host_only + ". Give X as numbers (Session.numpy of the tensor)")
            # lane w1025: an n x n matrix ('precomputed') is read where it lies by the spectral estimators (fit, predict)
            # and by the fits of AgglomerativeClustering, FeatureAgglomeration, DBSCAN, OPTICS, AffinityPropagation and (lane
            # w1144) HDBSCAN, and by OneClassSVM and KernelPCA (their queries too), whose kinds answer below; the other
            # families' members read its words on the host
            # (lane w1145: KernelRidge, SVC, NuSVC, SVR, NuSVR too: their own bits say it, kernel_ridge_member.mojo, kernel_svm_member.mojo)
            if (entry[].record.precomputed and (said & MEMBER_READS_SQUARE) == 0
                    and not (op == MEMBER_OP_FIT and (said & MEMBER_READS_SQUARE_FIT) != 0)):
                return CAPI_OK
            # THE KIND'S OWN BITS ANSWER, WHATEVER THE FAMILY AND THE VENDOR (lane w1132): the host door leaves a hand-off X
            # to the member at every operation, or tests it on the device in the admission's words
            # (core/member_host_surface.mojo `member_host_handed_flags`, `member_host_handed_refuse`)
            var alone = (said & MEMBER_READS_INVERSE) != 0  # (whose inverse_transform reads a slot as the transform does)
            var mask = member_host_mask(entry[].plan, entry[].state)
            # A FIT'S `query` IS ITS FIT OUTPUT LESS ONE (autograd/member_node.mojo `member_reads_device`), no family query (lane
            # w1151: read as one, it held back the X and the y of every fit_transform, fit_predict and forecast of a kind
            # without MEMBER_DEVICE_X_QUERY). Such a fit reads them as fit does; a fit_transform where the kind's transform
            # reads a slot, or its fit writes the answer or holds it; a composition's where its operation reads one
            if ((not fits and query >= 0 and (mask & MEMBER_DEVICE_X_QUERY) == 0)
                    or (op == MEMBER_OP_FIT and query + 1 == MEMBER_OP_TRANSFORM
                        and (mask & (MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM | MEMBER_FIT_OUTPUT_HELD)) == 0)
                    or (op == MEMBER_OP_FIT and query >= 0 and family == MEMBER_FAMILY_ENSEMBLE
                        and not member_device_x(mask, query + 1))
                    # (lane w1090: a fingerprint's bits are packed on the host; lane w1144: a neighbour estimator's MinMax
                    # counts are numbers, and its kind says that it reads them)
                    or (fits and (mask & MEMBER_X_FP_WORDS) != 0
                        and (family != MEMBER_FAMILY_NEIGHBORS or (mask & MEMBER_DEVICE_X_FIT) == 0))):
                return CAPI_OK
            # (an inverse_transform reads its input as the transform does: one bit for both)
            # (lane w1132c: and a Gaussian process's predict_std as its predict, one query)
            var asked = MEMBER_OP_TRANSFORM if alone and op == MEMBER_OP_INVERSE_TRANSFORM else (
                MEMBER_OP_PREDICT if op == MEMBER_OP_PREDICT_STD and (said & MEMBER_READS_STD) != 0 else op)
            if member_device_x(mask, asked) and member_handoff_route(entry[].plan.route):
                # lane w1090: bit 2, a fit's y beside it (MEMBER_DEVICE_Y_FIT). What reads a y before the member does takes a
                # host one: a composition admitted again at each fit, splits drawn from y, a state not made by name
                # (audit w1090g: A SEARCH is admitted again at each fit and is lent its y all the same: its admission codes
                # a classifier's labels where they lie and reads no target, model_selection/meta_admit_search.mojo
                # `_fit_labels_there`. Until this clause let it through no session lent a search its y, and what the
                # search does with one in a slot ran for no caller. The answer is the state's as it stands before the
                # fit, its construction's or its last fit's; a fit that reads y on the host after all brings it home
                # once, counted, which is what the session's own download would have been)
                # SPLITS OF THE ROWS ALONE (audit w1090g): the x_linear CV kinds and a search read y in its slot under the
                # caller's folds or a splitter that does not stratify (core/member_host_door.mojo `_y_stays`' `rows_split`,
                # the same rule: lane w1090e wrote it there, and this answer still held every such fit's y back, so it ran
                # for no caller). A STRATIFYING SPLITTER TOO (lane w1090h): it reads the labels where they lie
                # (model_selection/msel_split_spec_run.mojo `msel_spec_sides`, THE CODES IN A DEVICE SLOT), and a fit
                # whose splitter's programs do not read the store that holds the slot brings y home itself, once, counted
                # (`_y_stays`, ensemble/ensemble_member.mojo `_search_y_stays`: `msel_spec_slot_ok`). Before, this answer
                # held back the y of every fit under StratifiedKFold, StratifiedShuffleSplit and their kin
                # (lane w1196: the rule itself is core/held_state_fit.mojo's, which the holders of a nested fit ask too)
                var y_too = op == MEMBER_OP_FIT and state_fit_reads_y(entry, mask)
                if op == MEMBER_OP_PARTIAL_FIT:
                    # (lane w1108: a partial_fit draws no split and is admitted once, at the construction: its batch's
                    # labels are coded where they lie, core/member_partial_there.mojo)
                    y_too = ((mask & MEMBER_DEVICE_Y_FIT) != 0 and not entry[].record.y_raw
                             and entry[].record.index >= 0)
                if (said & MEMBER_READS_SERIES) != 0:
                    # (lane w1132d) bit 32 alone: a forecaster's series. Its regressors, or an X its models refuse, are host words
                    _put(reads, 32 if y_too and op == MEMBER_OP_FIT else 0)
                    return CAPI_OK
                if (said & MEMBER_READS_TIMES) != 0:
                    # (lane w1180) Prophet's, whose X is its times: a vector (512) of float32, int32 or float64 numbers (16), at a
                    # fit and at a predict, and a fit's series beside them
                    _put(reads, 1 | 16 | 512 | (2 if y_too else 0))
                    return CAPI_OK
                # bit 4: a fit's sparse keyword array, each part where it lies. THE SCHEMA SAYS WHICH (audit w1090b): the
                # "device_read" of the method's array (core/member_schema_types.mojo SchemaArray.device_read; a merge
                # tree's connectivity, core/schema/hierarchy.json, read by hierarchy/connectivity_lent.mojo), so the
                # manifest, the adapters and this answer have one source. Lane w1090 said it here, by the family's name
                var graph_too = op == MEMBER_OP_FIT and _array_read_there(entry[].record.index, op)
                # bit 8 (lane w1090c): a fit's sample weights beside X (MEMBER_DEVICE_W_FIT: the kind's own answer; the
                # host door admits them where they lie, core/member_handed_y.mojo `handed_weights`)
                var w_too = fits and (mask & MEMBER_DEVICE_W_FIT) != 0
                # (lane w1132c) bit 16: X and y in float64 too, for the families that read them as given and whose uploads take a
                # slot of float64 words (survival/device_words.mojo `surv_up_w`); bit 32: y with no X, for a fit that has none.
                # Three compares a question
                # (lane w1143: before it, a score that is the accuracy or the R^2 of the predictions reads y and its weights there)
                if op == MEMBER_OP_SCORE and query < 0 and member_host_score_reads(entry[].plan, entry[].record, entry[].state):
                    y_too = True
                    w_too = True
                # (lane w1178: Pelt's signal as given; and a causal learner's outcome, whose X beside it is made float32, bit 128)
                var wide_too = ((said & MEMBER_READS_WIDE) != 0 and (mask & MEMBER_X_AS_GIVEN) != 0) or (
                    said & MEMBER_READS_Y_WIDE) != 0
                # (an accelerated failure time model's X is optional: its intercept alone)
                # (lane w1178: an IPWEstimator given its scores, an S-learner and a DRLearner given W have no X)
                var alone_too = y_too and op == MEMBER_OP_FIT and (
                    entry[].record.fit_no_x or (said & MEMBER_READS_Y_ALONE) != 0)
                # (lane w1145) bit 256: the second operand of a call that is no fit, by the family's y bit: a PLS pair's y, the
                # durations of a Cox model's residuals (survival/survival_member.mojo SURV_Q_COX_RESIDUALS, 8). Two compares
                var operand_too = (mask & MEMBER_DEVICE_Y_FIT) != 0 and not fits and (
                    # (lanes w1177, w1179: the labels a splitter's `split` reads and RegressOut's covariates too)
                    ((said & MEMBER_READS_PAIR) != 0 and asked == MEMBER_OP_TRANSFORM)
                    or (query >= 0 and said >> MEMBER_READS_QUERY_SHIFT == query + 1))
                _put(reads, (3 if y_too else 1) | (4 if graph_too else 0) | (8 if w_too else 0) | (16 if wide_too else 0)
                     | (32 if alone_too else 0) | (256 if operand_too else 0))
                if (mask & (MEMBER_X_AS_GIVEN | MEMBER_X_FP_WORDS)) == 0 or (said & MEMBER_READS_X_ROUNDED) != 0:
                    # (lane w1143) bit 128: an X of int32 or float64 numbers, made float32 rows on the device (`_strided_in`)
                    _put(reads, Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=reads)[]) | 128)
        return CAPI_OK
    except error:
        return _refused(String(error))


def _function_reads_inside(function: Int, array: Int, codes: Int) abi("C") -> Int:
    """Lane w880: into *codes, the dtypes in which function `function` reads its array `array` where it lies on the
    device, one bit 1 << MEMBER dtype code each, 0 when it reads that array on the host or this library does not serve it
    on its GPU (core/function_call.mojo `function_device_read`). Published for a Session's function nodes only
    (core/verify_c.mojo `verify_c_function_reads`), never exported: a caller's device tensor is taken or refused by the
    call itself."""
    if array == 0 or codes == 0:
        return _arguments("a function's array name and answer must not be NULL")
    try:
        _put(codes, 0)
        if function < 0:
            # lane w1110e: no function's id: the name is "@unit:" and a CLASS, and the answer 1 + the library unit whose rows
            # hold the class's member family (0: a single library, or no such class), by the same question a function's unit
            # is asked with and for the same caller: a Session's estimator node, once per node, so that it asks that unit for
            # the derivative rules of the class's methods. Every other question of a negative id is refused as before
            var named = _c_text(array)
            if named.startswith(RULE_UNIT_OF + ":"):
                var index = schema_find(String(named[byte=RULE_UNIT_OF.byte_length() + 1:]))
                if index >= 0:
                    _put(codes, member_route_unit(schema_family_at(index)) + 1)
                return CAPI_OK
        var plan = function_plan_at(function)
        # lane w1110 (core/rule_route.mojo RULE_UNIT_OF): asked under the name "@unit", which no array has, the answer is 1 +
        # the library unit whose rows hold this function's entry table (0: a single library, or the front's own table), on
        # every column. A Session asks it once per function path that a gradient is asked of, to ask that unit for the
        # function's derivative rule (capi/split/front/autograd/rule_rows.mojo); one compare of the name's first bytes for
        # every other question
        var asked = _c_text(array)
        if asked == RULE_UNIT_OF:
            _put(codes, _rule_unit_of(plan[].layout.table) + 1)
            return CAPI_OK
        if asked.startswith("@"):
            # THE FACTS OF THE FUNCTION, answered on EVERY column and whether or not this library serves the function on
            # its GPU: they say what the function is, not where an array lies. One compare of the name's first byte for
            # a question about an array (no array's name begins with "@").
            #   "@batched:"  lane w1301 (core/function_call.mojo FUNCTION_BATCHED): what the schema row says of the
            #                function's body of many problems, asked by a transform of a program, once a call node.
            #   "@inplace:", "@complex:", "@nograd:", "@text:"  lane w1301c (lane w1301b's doubt 25, settled by reading):
            #                whether the function writes an array in place, takes complex numbers there, writes it under
            #                no_grad, and whether a parameter may take a text (FUNCTION_WRITES_ANY, FUNCTION_TAKES_COMPLEX,
            #                FUNCTION_WRITES_NO_GRAD, FUNCTION_TAKES_TEXT). A Session asks them of EVERY function node,
            #                on a host session too (autograd/function_node.mojo `fn_plan_marks`), and they stood behind
            #                the branch below, which a CPU library does not compile and a function without a GPU body
            #                does not take: there every one answered 0, so a tensor marked "@complex" was refused for a
            #                function that takes complex numbers, an array written in place and not marked so was not
            #                refused, an initializer's write was not known to run under no_grad, and a parameter that
            #                may take a text was taken for numbers alone. Now the same answers on every column.
            # The device's own facts ("@writes:", "@value:", the kept answers' slot) stay behind the branch.
            if (asked.startswith(FUNCTION_BATCHED_ASK) or asked.startswith(FUNCTION_WRITES_ANY)
                    or asked.startswith(FUNCTION_TAKES_COMPLEX) or asked.startswith(FUNCTION_WRITES_NO_GRAD)
                    or asked.startswith(FUNCTION_TAKES_TEXT)):
                _put(codes, function_device_read(plan[], asked))
                return CAPI_OK
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if plan[].route.served:
                _put(codes, function_device_read(plan[], asked))
        return CAPI_OK
    except error:
        return _refused(String(error))


def verify_publish_c_entries() raises:
    """THE VERIFY'S C ENTRIES (lane w110-verify-c-interface; core/verify_c.mojo WHERE THE ENTRIES COME FROM): the
    addresses of this library's own exported entries a verify lane calls, as any caller calls them, published into
    this library's slot (the core imports nothing of capi/). In a split library these are the FRONT's entries. A
    program that imports the core and this root without loading the library
    calls it before its first lane. A repeat is one slot fetch and one acquire load."""
    # the C words core/verify_c.mojo restates (the core imports nothing of capi/): asserted equal here, at compile time
    comptime assert VERIFY_C_OK == CAPI_OK, "core/verify_c.mojo VERIFY_C_OK is CAPI_OK"
    comptime assert VERIFY_C_NOTICED == CAPI_NOTICED, "core/verify_c.mojo VERIFY_C_NOTICED is CAPI_NOTICED"
    comptime assert VERIFY_C_VALUE_INTEGERS == CAPI_VALUE_INTEGERS, "VERIFY_C_VALUE_INTEGERS is CAPI_VALUE_INTEGERS"
    comptime assert VERIFY_C_VALUE_TEXTS == CAPI_VALUE_TEXTS, "VERIFY_C_VALUE_TEXTS is CAPI_VALUE_TEXTS"
    comptime assert VERIFY_C_VALUE_TEXT_COLUMN == CAPI_VALUE_TEXT_COLUMN, "VERIFY_C_VALUE_TEXT_COLUMN is CAPI's"
    comptime assert VERIFY_C_VALUE_TREE == CAPI_VALUE_TREE, "VERIFY_C_VALUE_TREE is CAPI_VALUE_TREE"
    comptime assert VERIFY_C_VALUE_BYTES == CAPI_VALUE_BYTES, "VERIFY_C_VALUE_BYTES is CAPI_VALUE_BYTES"
    comptime assert VERIFY_C_VALUE_BOOLS == CAPI_VALUE_BOOLS, "VERIFY_C_VALUE_BOOLS is CAPI_VALUE_BOOLS"
    comptime assert VERIFY_C_VALUE_STRIDED == CAPI_VALUE_STRIDED, "VERIFY_C_VALUE_STRIDED is CAPI_VALUE_STRIDED"
    comptime assert VERIFY_C_X_STEPS_SHIFT == CAPI_X_STEPS_SHIFT, "VERIFY_C_X_STEPS_SHIFT is CAPI_X_STEPS_SHIFT"
    comptime assert VERIFY_C_DTYPE_TEXT == SCHEMA_DTYPE_TEXT, "VERIFY_C_DTYPE_TEXT is MOJOLEARN_DTYPE_TEXT"
    comptime assert VERIFY_C_DEVICE_DEFAULT == MEMBER_ROUTE_DEVICE_DEFAULT, "VERIFY_C_DEVICE_DEFAULT is DEVICE_DEFAULT"
    comptime assert VERIFY_C_ENTRIES == 39, "VERIFY_C_ENTRIES: one address below per entry, in its order"
    comptime assert VERIFY_C_KEPT_NONE == _KEPT_NONE, "core/verify_c.mojo VERIFY_C_KEPT_NONE is this root's _KEPT_NONE"
    comptime assert VERIFY_C_ARRAY_INOUT == CAPI_ARRAY_INOUT, "VERIFY_C_ARRAY_INOUT is MOJOLEARN_ARRAY_INOUT"
    comptime assert VERIFY_C_LAYOUT_DLPACK == DLPACK_LAYOUT_DLPACK, "VERIFY_C_LAYOUT_DLPACK is MOJOLEARN_LAYOUT_DLPACK"
    if verify_c_published():
        return
    # lane w1037: the entry a FUNCTION fits a covariance estimator through (signal.covariances(estimator='mcd');
    # core/nested_covariance.mojo): a member that holds one publishes it at its construction, a function has none. Before
    # the table below, so whoever finds the table finds this too
    member_late_publish(NESTED_COVARIANCE_LATE_KEY, nested_covariance_v1)
    host_door_publish()  # the entry a unit runs the host door's bodies through (core/host_door_words.mojo)
    # each entry as a value of its C type (lane w110f: the type checks the entry's word count against the wrapper's),
    # its address read from the value; the order is core/verify_c.mojo VERIFY_C_*
    var new_named: VerifyC10 = mojolearn_estimator_new_named
    var new_with_handles: VerifyC11 = mojolearn_estimator_new_with_handles
    var fit: VerifyC27 = mojolearn_member_fit
    var digest: VerifyC5 = mojolearn_member_digest
    var state_free: VerifyC2 = mojolearn_member_free
    var function_call: VerifyC23 = mojolearn_function_call
    var result_free: VerifyC1 = mojolearn_result_free
    var grid: VerifyC10 = mojolearn_estimator_grid
    var call_named: VerifyC36 = mojolearn_member_call_named
    var set_params: VerifyC9 = mojolearn_estimator_set_params
    var model_save: VerifyC5 = mojolearn_model_save
    var model_load_as: VerifyC6 = mojolearn_model_load_as
    var result_digest: VerifyC5 = mojolearn_result_digest
    var get_param: VerifyC9 = mojolearn_estimator_get_param
    var param_names: VerifyC6 = mojolearn_estimator_param_names
    var get_param_sizes: VerifyC5 = mojolearn_estimator_get_param_sizes
    var get_param_items: VerifyC11 = mojolearn_estimator_get_param_items
    var attribute: VerifyC9 = mojolearn_estimator_attribute
    var state_save: VerifyC5 = mojolearn_state_save
    var state_load: VerifyC6 = mojolearn_state_load
    var attribute_shape: VerifyC6 = mojolearn_estimator_attribute_shape_n  # (2026-12-15) a fit-only lane's attributes
    # lane w520-s3a: an attribute as presented, as a RESULT (core/estimator_form.mojo: the estimators' function forms)
    var present: VerifyC3 = mojolearn_estimator_present
    # lane w657 (task L9): a function's id by its path, for the single-cell workflow the core executes
    # (formats/single_cell_exec.mojo through core/verify_c.mojo `verify_c_function_find`)
    var function_find: VerifyC2 = _function_find_inside
    # (lane w691: entry 23, mojolearn_dlpack_describe, deleted with the entry: a function lane's DLPack array goes to
    # mojolearn_function_call in the direct form, core/verify_run.mojo `_dlpack_in`)
    var notice: VerifyC8 = mojolearn_estimator_notice  # lane w708a: a function form's fit warnings
    # lane w877: what a Session's function node asks of the function it calls (autograd/function_node.mojo through
    # core/verify_c.mojo `verify_c_function_describe` / `verify_c_function_output`), once per function per session
    var function_describe: VerifyC7 = mojolearn_function_describe
    var function_output: VerifyC8 = mojolearn_function_output
    var function_reads: VerifyC3 = _function_reads_inside  # lane w880: which arrays it reads on the device
    var function_signature: VerifyC5 = _function_signature_inside  # lane w885: the arguments as the reference writes them
    # lane w887: what a Session's estimator node asks (autograd/member_node.mojo through core/verify_c.mojo)
    var estimator_method: VerifyC13 = _node_method
    var method_output: VerifyC8 = mojolearn_estimator_method_output
    var state_used: VerifyC5 = mojolearn_member_used
    var member_reads: VerifyC5 = _member_reads_inside
    var state_class: VerifyC5 = _state_class_inside
    var member_signature: VerifyC5 = _member_signature_inside  # lane w897: the arguments a class or a member takes
    # lane w1043: a Program's device output as its caller takes it and gives it back
    var result_dlpack: VerifyC4 = mojolearn_result_dlpack
    var tensor_free: VerifyC2 = mojolearn_dlpack_free
    var folds: VerifyC6 = mojolearn_estimator_folds  # audit w1073a: a verify make's explicit folds
    # lane w1382: a Session's function node's call, whose named values this root keeps decoded after the node's first
    # call, and the free of what it kept (`_function_call_body`, the note before it)
    var function_call_kept: VerifyC23 = _function_call_kept_inside
    var function_kept_free: VerifyC1 = _function_kept_free_inside
    var addresses = List[Int](capacity=VERIFY_C_ENTRIES)
    addresses.append(Pointer(to=new_named).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=new_with_handles).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=fit).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=digest).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=state_free).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=function_call).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=result_free).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=grid).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=call_named).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=set_params).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=model_save).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=model_load_as).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=result_digest).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=get_param).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=param_names).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=get_param_sizes).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=get_param_items).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=attribute).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=state_save).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=state_load).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=attribute_shape).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=present).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=function_find).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=notice).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=function_describe).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=function_output).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=function_reads).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=function_signature).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=estimator_method).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=method_output).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=state_used).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=member_reads).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=state_class).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=member_signature).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=result_dlpack).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=tensor_free).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=folds).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=function_call_kept).unsafe_bitcast[Int]()[])
    addresses.append(Pointer(to=function_kept_free).unsafe_bitcast[Int]()[])
    var refusal_read: VerifyC1 = mojolearn_core_last_error_result  # lane w1212 (first: `verify_c_published` is the early-out)
    verify_error_publish(Pointer(to=refusal_read).unsafe_bitcast[Int]()[])
    _ = refusal_read
    verify_c_publish(addresses)
    _ = new_named  # the addresses above were read from these values: alive past the reads (AGENTS.md part 6)
    _ = new_with_handles
    _ = fit
    _ = digest
    _ = state_free
    _ = function_call
    _ = result_free
    _ = grid
    _ = call_named
    _ = set_params
    _ = model_save
    _ = model_load_as
    _ = result_digest
    _ = get_param
    _ = param_names
    _ = get_param_sizes
    _ = get_param_items
    _ = attribute
    _ = state_save
    _ = state_load
    _ = attribute_shape
    _ = present
    _ = function_find
    _ = notice
    _ = function_describe
    _ = function_output
    _ = function_reads
    _ = function_signature
    _ = estimator_method
    _ = method_output
    _ = state_used
    _ = member_reads
    _ = state_class
    _ = member_signature
    _ = result_dlpack
    _ = tensor_free
    _ = folds
    _ = function_call_kept
    _ = function_kept_free


#| /* The id of the function whose path is `name`: resolve it once and keep it (a call by id looks nothing up). */
#| int64_t mojolearn_function_find(const char *name, int64_t *function);
@export
def mojolearn_function_find(name: Int, function: Int) abi("C") -> Int:
    if name == 0 or function == 0:
        return _arguments("mojolearn_function_find: name and function must not be NULL")
    try:
        _publish_verify_commands()
        verify_publish_c_entries()  # (a caller that made no handshake; lane w878: was inside the line above)
        _put(function, function_find(_c_text(name)))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* Its parameter, array and VISIBLE output counts, the devices / modes this library serves it on (as
#|  * mojolearn_member_capabilities answers them), and *flags (ABI 9 amended, lane P3-W1B) its thread word:
#|  * MOJOLEARN_GIL_FREE when calls of it may run on several threads at once ("THREADS"). No function is traced for that
#|  * yet: every function answers 0 today (one call of it at a time per process). *flags also carries
#|  * MOJOLEARN_FUNCTION_PROCESS_STATE when the function reads or writes process state (lane fnfix), and
#|  * MOJOLEARN_FUNCTION_WRITES_IN_PLACE when it writes an array it is given (audit w682d). It carries
#|  * MOJOLEARN_FUNCTION_REPEATABLE when two calls with equal arguments, given no array to write, answer equal words and do
#|  * nothing else, and with it MOJOLEARN_FUNCTION_ELEMENTWISE when each element of its answers depends on the same element
#|  * of its array arguments alone. It carries MOJOLEARN_FUNCTION_BATCHED when arrays of the function may carry one more
#|  * leading axis of problems, each answered as the call given that problem alone, and MOJOLEARN_FUNCTION_UNSEEDED_FIXED
#|  * when a call that gives none of its seeds draws from a fixed number. Every pointer may be NULL. */
#| int64_t mojolearn_function_describe(int64_t function, int64_t *n_params, int64_t *n_arrays, int64_t *n_outputs,
#|                                     int64_t *devices, int64_t *modes, int64_t *flags);
@export
def mojolearn_function_describe(function: Int, n_params: Int, n_arrays: Int, n_outputs: Int, devices: Int,
                                modes: Int, flags: Int) abi("C") -> Int:
    """The function's counts and the devices / modes it is served on; *flags (ABI 9 amended, lane P3-W1B) its thread
    word: MOJOLEARN_GIL_FREE when calls of it may run on several threads at once. No function's host state has been
    traced for that yet (the member kinds' MEMBER_GIL_FREE trace has no function counterpart: F0's route rows carry
    no such bit), so every function answers 0 today: one call of it at a time per process. A function lane that
    traces its body adds the bit to its route row and this answer reads it. Lane fnfix: MOJOLEARN_FUNCTION_PROCESS_STATE
    (FUNCTION_PROCESS_STATE) when the function reads or writes process state (its schema's "process_state": two equal
    calls may answer differently by design). Lane w1260: MOJOLEARN_FUNCTION_REPEATABLE and
    MOJOLEARN_FUNCTION_ELEMENTWISE (FUNCTION_REPEATABLE, FUNCTION_ELEMENTWISE) where its schema's row declares them; a
    function that declares nothing answers neither. Lane w1301: MOJOLEARN_FUNCTION_BATCHED (FUNCTION_BATCHED) where the
    row declares "batched". Lane w1453: MOJOLEARN_FUNCTION_UNSEEDED_FIXED (FUNCTION_UNSEEDED_FIXED) where a seed left
    out is a fixed number. Every pointer may be NULL."""
    if flags != 0:
        _put(flags, 0)
    try:
        _publish_verify_commands()  # lane wire6: a caller that knows an id without a find (one lock, a short scan)
        var plan = function_plan_at(function)
        if flags != 0:
            var word: Int = 0
            if plan[].layout.process_state:
                word = FUNCTION_PROCESS_STATE
            # lane w1260: what the function's schema row declares of it (two field reads a describe)
            if plan[].layout.repeatable:
                word |= FUNCTION_REPEATABLE
            if plan[].layout.elementwise:
                word |= FUNCTION_ELEMENTWISE
            if plan[].layout.batched:  # lane w1301: one more field read a describe
                word |= FUNCTION_BATCHED
            if plan[].layout.unseeded_fixed:  # lane w1453 (audit w1445, F1): one more field read a describe
                word |= FUNCTION_UNSEEDED_FIXED
            # audit w682d: MOJOLEARN_FUNCTION_WRITES_IN_PLACE when some array spec is "inplace" (one pass over the
            # function's few array specs per describe, which an adapter asks once per function per process)
            for a in range(len(plan[].layout.arrays)):  # small-loop(the function's array specs)
                if plan[].layout.arrays[a].inplace:
                    word |= FUNCTION_WRITES_IN_PLACE
                    break
            if word != 0:
                _put(flags, word)
        if n_params != 0:
            _put(n_params, len(plan[].params.params))
        if n_arrays != 0:
            _put(n_arrays, len(plan[].layout.arrays))
        if n_outputs != 0:
            _put(n_outputs, len(plan[].visible))
        # (audit w704a) in a Metal library that cannot run on this Mac the function is served by the CPU library beside it:
        # its route is refused in the forward words, its device the CPU
        var on_cpu = not plan[].route.served and _cpu_marked(plan[].route.refusal)
        var served = plan[].route.served or on_cpu
        if devices != 0:
            _put(devices, (plan[].layout.devices
                           & (Int(1 << DEVICE_CPU) if on_cpu else member_route_devices_mask())) if served else 0)
        if modes != 0:
            _put(modes, member_route_modes_mask() if served else 0)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* Parameter `index`: as mojolearn_estimator_param answers an estimator's. */
#| int64_t mojolearn_function_param(int64_t function, int64_t index, char *name_buf, int64_t name_cap, int64_t *reads,
#|                                  int64_t *default_kind, double *default_number, char *text_buf, int64_t text_cap);
@export
def mojolearn_function_param(function: Int, index: Int, name_buf: Int, name_cap: Int, reads: Int, default_kind: Int,
                             default_number: Int, text_buf: Int, text_cap: Int) abi("C") -> Int:
    try:
        var plan = function_plan_at(function)
        ref params = plan[].params.params
        if index < 0 or index >= len(params):
            return _arguments("mojolearn_function_param: index " + String(index) + " is not in 0 .. "
                + String(len(params) - 1))
        ref p = params[index]
        # a text buffer too short for the default is refused BEFORE the name is written (the first call copies
        # nothing: it runs only when it refuses; lane P3-W1 kept it, as mojolearn_estimator_param does, against the
        # F0 audit's note, which read it as a second copy)
        if text_buf != 0 and text_cap <= p.default_value.text.byte_length():
            _copy_name(p.default_value.text, text_buf, text_cap, "the default text")  # refuses
        _copy_name(p.name, name_buf, name_cap, "the parameter name")
        if reads != 0:
            _put(reads, p.reads)
        if default_kind != 0:
            _put(default_kind, p.default_value.kind)
        if default_number != 0:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=default_number)[] = p.default_value.number
        _copy_name(p.default_value.text, text_buf, text_cap, "the default text")
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* Array `index`: its name, the dtypes it takes as given (*dtypes, MOJOLEARN_FUNCTION_DTYPE_* bits: any other is
#|  * converted once, or refused; MOJOLEARN_FUNCTION_WRITES_IN_PLACE beside them for an array the function writes in
#|  * place when it is given), its *rank (MOJOLEARN_FUNCTION_RANK_1_OR_2: a vector or a matrix) and whether it is
#|  * optional. */
#| int64_t mojolearn_function_array(int64_t function, int64_t index, char *name_buf, int64_t cap, int64_t *dtypes,
#|                                  int64_t *rank, int64_t *optional);
@export
def mojolearn_function_array(function: Int, index: Int, name_buf: Int, cap: Int, dtypes: Int, rank: Int,
                             optional: Int) abi("C") -> Int:
    try:
        var plan = function_plan_at(function)
        ref arrays = plan[].layout.arrays
        if index < 0 or index >= len(arrays):
            return _arguments("mojolearn_function_array: index " + String(index) + " is not in 0 .. "
                + String(len(arrays) - 1))
        _copy_name(arrays[index].name, name_buf, cap, "the array name")
        if dtypes != 0:
            _put(dtypes, arrays[index].dtypes | (FUNCTION_WRITES_IN_PLACE if arrays[index].inplace else 0))
        if rank != 0:
            _put(rank, arrays[index].rank)
        if optional != 0:
            _put(optional, 1 if arrays[index].optional else 0)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* Visible output `index`: its name into name_buf with its NUL, *length the name's length in bytes (always written; a
#|  * buffer too short is refused, nothing written into it: the text buffer protocol of mojolearn_estimator_get_param;
#|  * ABI 9 amended, lane P3-W1B), *kind (MOJOLEARN_OUTPUT_KIND_*), *dtype and *rank. */
#| int64_t mojolearn_function_output(int64_t function, int64_t index, char *name_buf, int64_t cap, int64_t *length,
#|                                   int64_t *kind, int64_t *dtype, int64_t *rank);
@export
def mojolearn_function_output(function: Int, index: Int, name_buf: Int, cap: Int, length: Int, kind: Int, dtype: Int,
                              rank: Int) abi("C") -> Int:
    """Visible output `index`: its name into name_buf (a buffer too short for the name and its NUL is refused, nothing
    written into it; *length the name's length in bytes, written also then: lane P3-W1B), *kind, *dtype, *rank."""
    try:
        var plan = function_plan_at(function)
        if index < 0 or index >= len(plan[].visible):
            return _arguments("mojolearn_function_output: index " + String(index) + " is not in 0 .. "
                + String(len(plan[].visible) - 1))
        ref o = plan[].layout.outputs[plan[].visible[index]]
        _put_or_skip(length, o.name.byte_length())
        _copy_name(o.name, name_buf, cap, "the output name")
        if kind != 0:
            _put(kind, o.kind)
        if dtype != 0:
            _put(dtype, o.dtype)
        if rank != 0:
            _put(rank, o.rank)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* THE DTYPE AN OUTPUT FOLLOWS (lane thin2-core): mojolearn_function_outputs sizes from the shapes alone; then this
#|  * call, given the arrays' keys and their dtype words (as mojolearn_function_call takes them), sets dst_dtypes[k] of
#|  * each visible output k < n_dst whose dtype follows an input array (linalg.matmul's product of a float64 `a`) to
#|  * MOJOLEARN_DTYPE_F64 when that array is float64, and leaves every other entry as it is. A function with no such
#|  * output returns at once. ABI 17: a strided descriptor's or a DLPack tensor's word (its element dtype is inside it)
#|  * is refused in words: mojolearn_function_call_form, given the block's addresses, sizes such a call. */
#| int64_t mojolearn_function_output_dtypes(int64_t function, int64_t n_arrays, const char *const *array_keys,
#|                                          const int64_t *array_dtypes, int64_t n_dst, int64_t *dst_dtypes);
@export
def mojolearn_function_output_dtypes(function: Int, n_arrays: Int, array_keys: Int, array_dtypes: Int, n_dst: Int,
                                     dst_dtypes: Int) abi("C") -> Int:
    """THE DTYPE AN OUTPUT FOLLOWS (lane thin2-core, row 18; was every adapter's "follows" rule: C++ hpp:4884, Rust
    FunctionCall::run, Go rt.go:4199, Julia, R, MATLAB, Lean, Python `_function_call`): after mojolearn_function_outputs
    (which sizes from the shapes alone), each visible output k < n_dst whose dtype follows an input array (the schema's
    "dtype_follows": linalg.matmul's product) gets MOJOLEARN_DTYPE_F64 in dst_dtypes[k] when that array is given in
    float64 (array_dtypes[i], the call's dtype words); every other entry is left as it is. So the caller allocates the
    dst the call will write. One pass over the function's outputs, once per sizing. Lane w691a (ABI 17): a word that
    carries no element dtype (a strided descriptor's MOJOLEARN_LAYOUT_STRIDED, a DLPack tensor's
    MOJOLEARN_LAYOUT_DLPACK, a device word: the element type is inside the descriptor or the tensor, which this entry
    is not given) is refused in words naming mojolearn_function_call_form, which reads it (was: read as float32, a
    float64 strided or DLPack array's following output sized float32 silently). One compare per array, refusal only."""
    if n_arrays < 0 or n_dst < 0 or (n_arrays > 0 and (array_keys == 0 or array_dtypes == 0)) or (
            n_dst > 0 and dst_dtypes == 0):
        return _arguments("mojolearn_function_output_dtypes: array_keys and array_dtypes must hold n_arrays, "
            + "dst_dtypes n_dst entries")
    var given = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=array_dtypes)
    for i in range(n_arrays):  # small-loop(the call's arrays: one compare each)
        var word = Int(given[unsafe_offset=i])
        if word >= 0 and (word & (ADMIT_LAYOUT_STRIDED | DLPACK_LAYOUT_DLPACK | DLPACK_LAYOUT_DEVICE)) != 0:
            return _arguments("mojolearn_function_output_dtypes: array " + String(i) + " is a strided descriptor or a "
                + "DLPack tensor, whose element dtype is inside it: size the call with mojolearn_function_call_form, "
                + "given the block's addresses")
    return _function_output_dtypes(function, n_arrays, array_keys, array_dtypes, n_dst, dst_dtypes)


def _function_output_dtypes(function: Int, n_arrays: Int, array_keys: Int, array_dtypes: Int, n_dst: Int,
                            dst_dtypes: Int) -> Int:
    """mojolearn_function_output_dtypes' body over ELEMENT dtype words (lane w691a: mojolearn_function_call_form gives
    it `dlpack_lower_sizing`'s element words; the exported entry refuses the words that carry none)."""
    try:
        var plan = function_plan_at(function)
        if not plan[].dtype_follows or not MEMBER_ROUTE_F64_OPEN:
            # no output follows an input, or a library without float64 routes (lane core-owed-d: its float64 inputs
            # are cast to float32 at admission and the product is float32, core/function_call.mojo): one Bool test
            return CAPI_OK
        ref specs = plan[].layout.outputs
        var keys = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=array_keys)
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=array_dtypes)
        var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_dtypes)
        var visible = 0
        for k in range(len(specs)):  # small-loop(the function's outputs)
            if specs[k].hidden:
                continue
            if specs[k].dtype_follows >= 0 and visible < n_dst:
                var followed = plan[].layout.arrays[specs[k].dtype_follows].name.copy()
                for i in range(n_arrays):  # small-loop(the call's arrays)
                    if _c_text(keys[unsafe_offset=i]) == followed and (Int(words[unsafe_offset=i]) & 255) == MEMBER_F64:
                        out[unsafe_offset=visible] = Int64(MEMBER_F64)
            visible += 1
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* The size of each visible output for these values and array shapes, BEFORE a call (to allocate the dsts): per
#|  * output k, dst_ranks[k], dst_dtypes[k] and its MOJOLEARN_FUNCTION_RANK_MAX extents at dst_shapes[8k .. 8k+7] (the
#|  * unused ones 0). A data-sized output answers a first extent of -1 (read it from the RESULT after the call); an output
#|  * that does not exist for these values answers rank 0 and dtype -1. An output the ENTRY makes answers rank -1 (its rank
#|  * and extents known after the call) with its dtype, which is -1 when the entry also decides the dtype per call (the
#|  * schema's "dtype": "entry": accuracy_score's score, the confusion matrices): rank -1 with dtype -1 EXISTS and is read
#|  * from the RESULT; only rank >= 0 with dtype -1 is absent. An array output the call keeps in the RESULT and takes no
#|  * dst for (a result object's field, an item list, one cut by or cutting another) answers rank -1 too. An entry output the entry writes for some calls only (the
#|  * schema's and the manifest's "entry_omits": lfilter / sosfilt zf without zi, rank_genes_groups pts_rest, lu_factor's a
#|  * for a plain pair) cannot be told absent before the call: it is sized rank -1 and, when the entry left it out, is 0 in
#|  * the RESULT's "@present" (mojolearn_function_call); every adapter reads it absent there, as the language's
#|  * None / nil / missing. A function this library does not run is refused in the words mojolearn_function_call says,
#|  * before any argument is admitted, or, where the call would be forwarded to the library beside this one (a CPU-only
#|  * function asked of a GPU library, a function with no fast kernel asked of a fast library), answered by that library.
#|  * No data is read. ABI 17: the ranks and shapes are read as given (this entry takes no array address): a DLPack
#|  * tensor in the direct form, whose rank and extents are inside it, is sized by mojolearn_function_call_form. */
#| int64_t mojolearn_function_outputs(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
#|                                    const double *numbers, const int64_t *integers, const char *const *texts,
#|                                    const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
#|                                    const char *const *array_keys, const int64_t *ranks, const int64_t *const *shapes,
#|                                    int64_t *dst_ranks, int64_t *dst_shapes, int64_t *dst_dtypes);
@export
def mojolearn_function_outputs(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                               tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, ranks: Int, shapes: Int,
                               dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int) abi("C") -> Int:
    """Each visible output's rank, dtype and extents for these values and array shapes, before a call (spec 9.5:
    core/function_route.mojo `function_sizes`, FUNCTION_SIZE_WORDS words an output): dst_ranks[k], dst_dtypes[k],
    dst_shapes[8k .. 8k+7]; a data-sized output's first extent -1; an output absent for these values rank 0, dtype
    -1. No data is read and nothing is called."""
    comptime assert CAPI_FUNCTION_SIZE_WORDS == FUNCTION_SIZE_WORDS, "the C words per output mirror the core's"
    if dst_ranks == 0 or dst_shapes == 0 or dst_dtypes == 0 or (n_arrays > 0 and array_keys == 0):
        return _arguments("mojolearn_function_outputs: array_keys, dst_ranks, dst_shapes and dst_dtypes must not be "
            + "NULL")
    try:
        var order = _function_order(function, keys, n)
        var named = _c_named(n, keys, kinds, numbers, integers, texts, tuples, handles, True, order,
                             "mojolearn_function_outputs", function=function, sizing=True)
        if named.refusal.byte_length() > 0:
            # audit r8-cpp-rust: as mojolearn_function_call forwards a call given other libraries' estimators, its
            # sizing question goes there too (refusal path only)
            var nested = _nested_column(n, kinds, integers, handles)
            if nested == _NESTED_CPU or nested == _NESTED_IDENTICAL:
                return _forward_outputs(function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                        array_keys, ranks, shapes, dst_ranks, dst_shapes, dst_dtypes,
                                        _nested_library(nested))
            return _named_refusal(named)
        _ = _take_index_base(named)  # lane wiring-core: the reserved base value is no value of the function's
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            # lane r8-go-py (round 8: 19 parallel_classical.* cases in Go and Python, "missing 2 required positional
            # arguments" where the C runner, which sizes nothing, met "has no kernel on this library's column"): the
            # call refuses a route this column does not serve FIRST (core/function_call.mojo step 0), before the keys;
            # the sizing now answers the same words in the same order. Only in the CPU library, which forwards no
            # refused function call (a GPU library's sizing stays as it was: its call may forward to the CPU library)
            var plan = function_plan_at(function)
            # (audit r8-go-py: the call's step 0 refuses the C path's c_pending BEFORE the route, so the sizing does too;
            # was the route's words for a function refused by both)
            if plan[].layout.c_pending.byte_length() > 0:
                _free_made_all(named)
                return _refused(plan[].layout.c_pending)
            if not plan[].route.served:
                _free_made_all(named)
                return _refused(plan[].route.refusal)
        var sizes = List[Int]()
        try:
            var given = _c_views(n_arrays, array_keys, 0, ranks, shapes, 0, "mojolearn_function_outputs array")
            sizes = function_sizes(function, named.keys, named.values, given.keys, given.views)
        except error:
            _free_made_all(named)  # (lane wiring-core) a refused sizing frees its folds splitter too (it leaked)
            raise error^
        _free_made_all(named)  # (W6) the sizing call's folds splitter, read
        var r = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_ranks)
        var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_shapes)
        var t = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_dtypes)
        for k in range(len(sizes) // FUNCTION_SIZE_WORDS):  # small-loop(the visible outputs)
            var at = FUNCTION_SIZE_WORDS * k
            r[unsafe_offset=k] = Int64(sizes[at])
            t[unsafe_offset=k] = Int64(sizes[at + 1])
            for a in range(FUNCTION_RANK_MAX):  # small-loop(one output's axes: 8)
                s[unsafe_offset=FUNCTION_RANK_MAX * k + a] = Int64(sizes[at + 2 + a])
        return CAPI_OK
    except error:
        # audit r8-cpp-rust: the sizing refuses a function this column does not run in the call's words
        # (core/function_route.mojo `_function_sizes_of`); on the marks the call forwards on, the question is
        # forwarded to the library that runs the call, so the adapter gets that library's fixed sizes and its dsts
        # are written in place (refusal path only; nothing in the CPU library)
        var text = String(error)
        var no_gpu = _named_gpu_absent(text, n, keys, kinds, texts)
        if no_gpu.byte_length() > 0:
            return _refused(no_gpu^)
        if _cpu_marked(text) or column_forward_named_cpu(n, keys, kinds, texts) or _function_host_only(function):
            return _forward_outputs(function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                    array_keys, ranks, shapes, dst_ranks, dst_shapes, dst_dtypes)
        if _identical_marked(text):
            return _forward_outputs(function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                    array_keys, ranks, shapes, dst_ranks, dst_shapes, dst_dtypes,
                                    COLUMN_FORWARD_IDENTICAL_LIBRARY)
        return _of_function(_refused(text^), function)


#: audit r8-cpp-rust: mojolearn_function_outputs forwarded as mojolearn_function_call is. Audit core-forms: 48, a free
#: entry number (it was 47, which _FW_GET_PARAM_SIZES (lane behind-c-a, E3) already held: the slot caches the address
#: of the FIRST name resolved through it, so whichever of the two entries a process forwarded second called the
#: other's C function; slots in use: grep "comptime _FW_" here and core/column_forward.mojo *_ENTRY)
comptime _FW_FUNCTION_OUTPUTS = 48


def _forward_outputs(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                     tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, ranks: Int, shapes: Int,
                     dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int,
                     library: Int = COLUMN_FORWARD_CPU_LIBRARY) -> Int:
    """Audit r8-cpp-rust: the sizing question of a call this GPU library forwards (`_forward_function`'s marks), asked
    of the library that runs it, in the caller's words. Once per such sizing."""
    try:
        return column_call16(_fwd(_FW_FUNCTION_OUTPUTS, "mojolearn_function_outputs", library), function, n, keys,
                             kinds, numbers, integers, texts, tuples, handles, n_arrays, array_keys, ranks, shapes,
                             dst_ranks, dst_shapes, dst_dtypes)
    except error:
        return _refused(String(error))


#: lane behind-c-a (E4): mojolearn_function_call_form's per-output call forms, the member's words (capi/mojolearn_core.h
#: MOJOLEARN_CALL_FORM_DST 0, _RESULT 1, _NONE 4, _SCALAR 5; core/member_present_entry.mojo PRESENT_CALL_*)
comptime _FUNCTION_FORM_DST = PRESENT_CALL_DST
comptime _FUNCTION_FORM_RESULT = PRESENT_CALL_RESULT
comptime _FUNCTION_FORM_NONE = PRESENT_CALL_NONE
comptime _FUNCTION_FORM_SCALAR = PRESENT_CALL_SCALAR


def _function_output_form(plan_outputs: List[FunctionOutputSpec], k: Int, rank: Int, dtype: Int,
                          extents: MutPointer[Int64, MutUntrackedOrigin], result_object: Bool) -> Int:
    """How the coming mojolearn_function_call takes visible output `k` (index into the layout's outputs): a SCALAR its
    value slot; an output no call writes for these values (rank 0, dtype -1), or the sizes output another is cut by or
    whose families another answers (it leaves the RESULT), NONE; an ARRAY of known extents that is answered as itself,
    a DST of those extents; any other (data-sized, nested, written by the entry, a STATE) a RESULT field. The rule each
    adapter wrote from the kind, the extents and its generated nested / sizes facts. Once per output per sizing."""
    ref o = plan_outputs[k]
    if o.kind == FUNCTION_OUTPUT_SCALAR:
        return _FUNCTION_FORM_SCALAR
    for j in range(len(plan_outputs)):  # small-loop(the function's outputs)
        if plan_outputs[j].split_by == k or plan_outputs[j].families_of == k:
            return _FUNCTION_FORM_NONE
    if dtype < 0 and rank >= 0:
        return _FUNCTION_FORM_NONE  # the header's rule: rank >= 0 with dtype -1 is absent (rank -1, dtype -1 exists)
    # lane adopt-py: a RESULT OBJECT's outputs are its RESULT's fields: the call refuses a dst for any of them
    # (core/function_call.mojo `_takes_no_dst`, `lay.result_object`), so the form is RESULT (was DST for an array of
    # known extents: an adapter following the form had every result-object function refused). One test per output
    if (result_object or rank < 0 or o.kind != FUNCTION_OUTPUT_ARRAY or o.by_entry or o.from_result or o.list_items
            or o.split_by >= 0
            or o.per_item >= 0 or o.container_form != 0 or o.container_rows or o.parts_tuple
            or len(o.field_names) > 0 or o.families_of >= 0 or o.text_form != 0 or dtype < 0
            or dtype == SCHEMA_DTYPE_TEXT):
        return _FUNCTION_FORM_RESULT  # (a TEXT output is its texts, read from the RESULT: no language buffer holds it)
    for a in range(min(rank, FUNCTION_RANK_MAX)):  # small-loop(the output's axes)
        if extents[unsafe_offset=a] < 0:
            return _FUNCTION_FORM_RESULT
    return _FUNCTION_FORM_DST


#| int64_t mojolearn_function_call_form(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
#|                                      const double *numbers, const int64_t *integers, const char *const *texts,
#|                                      const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
#|                                      const char *const *array_keys, const void *const *arrays, const int64_t *ranks,
#|                                      const int64_t *const *shapes, const int64_t *array_dtypes, int64_t *dst_ranks,
#|                                      int64_t *dst_shapes, int64_t *dst_dtypes, int64_t *dst_forms);
@export
def mojolearn_function_call_form(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                                 tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int,
                                 shapes: Int, array_dtypes: Int, dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int,
                                 dst_forms: Int) abi("C") -> Int:
    """A FUNCTION'S OUTPUTS SIZED AND FORMED FOR THE CALL'S ARRAYS (lane behind-c-a, E4;
    ~/mojolearn-evidence/briefs-20261210/behind-c-CORE-ENTRIES.md): mojolearn_function_outputs (dst_ranks, dst_dtypes one
    word per visible output, dst_shapes eight), with the arrays' dtype words given so an output whose dtype follows an
    input array is answered in it (mojolearn_function_output_dtypes' rule folded in: no generated "follows" fact and no
    second call), and dst_forms[k] how the coming mojolearn_function_call takes output k (`_function_output_form`:
    MOJOLEARN_CALL_FORM_DST, _RESULT, _NONE, _SCALAR). Was every adapter's per-output allocation rule. array_dtypes may
    be NULL (no output then follows an array: the plain sizes). Lane w691 (ABI 17): `arrays`, the addresses the coming
    call passes (mojolearn_function_call's block, in its order), so a DLPack tensor in the direct form is sized from
    the tensor itself (its rank and extents read where it is lowered, `dlpack_lower_sizing`) and a strided
    descriptor's element dtype is read from the descriptor (was each runtime's copy of the dtype words); arrays NULL:
    the block's ranks, shapes and words as given. Nothing of an array's elements is read. CARE: one compare per array
    for a block of dense arrays; nothing copied or allocated for it."""
    if dst_forms == 0:
        return _arguments("mojolearn_function_call_form: dst_forms must not be NULL")
    var low = DLPackLowered(arrays, ranks, shapes, array_dtypes)
    try:
        low = dlpack_lower_sizing(n_arrays, array_keys, arrays, ranks, shapes, array_dtypes)
    except error:
        return _refused(String(error))
    var rc = _function_call_form_lowered(function, n, keys, kinds, numbers, integers, texts, tuples, handles,
                                         n_arrays, array_keys, low.ranks, low.shapes, low.element_dtypes, dst_ranks,
                                         dst_shapes, dst_dtypes, dst_forms)
    if rc == CAPI_OK and _callers_there(0, 0, 0, 0, 0, 0, n_arrays, low.arrays, low.dtypes):
        # lane w1452: the answers of a call given a caller's device tensor are read from the RESULT, whose fields stay on
        # the device where the function leaves them there; a host buffer would carry them off it
        var counted = _function_visible(function)
        for v in range(counted):  # small-loop(the visible outputs)
            if _i64_at(dst_forms, v) == _FUNCTION_FORM_DST:
                _put(dst_forms + 8 * v, _FUNCTION_FORM_RESULT)
    _ = low.kept()  # the descriptions and copies read through their addresses above (AGENTS.md part 6)
    return _of_function(rc, function)


def _function_visible(function: Int) -> Int:
    """The function's visible outputs (0: no such function, which the sizing refused)."""
    try:
        return len(function_plan_at(function)[].visible)
    except:
        return 0


def _function_callers_home(function: Int, cpu: Bool, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int, shapes: Int,
                           dtypes: Int, mut homes: CallerHomes) raises:
    """Lane w1452: each caller's device tensor of a function's block that the function reads on the host brought home once,
    counted, as a Session brings its own: an array the schema does not mark "device_read", or one in another element type or
    layout than it is read in there. Before, the call refused it. What stays a device tensor, for the call to take or refuse
    in its words (core/function_call.mojo `_device_view_of`): one the function reads there, one it writes, a value it reads
    there, and one on a device that is not this library's. `cpu`: the call goes to the CPU library, which reads none. An
    unserved function's stay as given: its call is refused or handed to another library (`_forward_function`)."""
    if array_keys == 0 or arrays == 0 or dtypes == 0:
        return
    var planned = function_plan_at(function)
    if not cpu and not planned[].route.served:
        return
    var held = ProcessLockHold(0)
    for i in range(n_arrays):  # small-loop(the call's arrays)
        var record = _i64_at(arrays, i)
        if not caller_there(record, _i64_at(dtypes, i)) or not caller_ours(record):
            continue
        var name = _c_text(_i64_at(array_keys, i))
        if (function_device_read(planned[], String(FUNCTION_WRITES_ANY) + name) != 0
                or function_device_read(planned[], String(FUNCTION_VALUE_THERE) + name) != 0):
            continue
        if not cpu and caller_lendable(record, function_device_read(planned[], name)):
            continue
        if held.token == 0:
            held = ProcessLockHold(process_lock_at())  # (the download is this library's device work)
        _block_homed(i, arrays, ranks, shapes, dtypes, homes)
    held.give()


def _function_call_form_lowered(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                                tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, ranks: Int, shapes: Int,
                                array_dtypes: Int, dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int,
                                dst_forms: Int) -> Int:
    """mojolearn_function_call_form's body over the lowered block (lane w691: split out so the block's descriptions
    outlive every reader): `array_dtypes` the words the outputs are sized by (element dtypes)."""
    var rc = mojolearn_function_outputs(function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                        array_keys, ranks, shapes, dst_ranks, dst_shapes, dst_dtypes)
    if rc != CAPI_OK:
        return rc
    try:
        var plan = function_plan_at(function)
        var n_visible = len(plan[].visible)
        if array_dtypes != 0:
            # (array_keys checked by mojolearn_function_outputs above)
            rc = _function_output_dtypes(function, n_arrays, array_keys, array_dtypes, n_visible, dst_dtypes)
            if rc != CAPI_OK:
                return rc
        var r = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_ranks)
        var t = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_dtypes)
        var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_shapes)
        var f = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_forms)
        for v in range(n_visible):  # small-loop(the visible outputs)
            f[unsafe_offset=v] = Int64(_function_output_form(plan[].layout.outputs, plan[].visible[v], Int(r[unsafe_offset=v]), Int(t[unsafe_offset=v]),
                                               s.unsafe_offset(FUNCTION_RANK_MAX * v), plan[].layout.result_object))
        return CAPI_OK
    except error:
        return _refused(String(error))


#: the RESULT form field naming which visible outputs exist for the call's values (lane core8)
comptime _PRESENT_FIELD = "@present"


def _function_present(function: Int, n: Int, handle: Int, var present: List[UInt8]) raises -> Int:
    """THE PRESENCE FIELD of a function call that asked a RESULT (lane core8; mojo-audit FOR capi-root2 2): when some
    visible output does not exist for the call's values, the uint8 rank-1 form field "@present" (one byte per visible
    output in mojolearn_function_output's order, 1 exists / 0 absent) is added to the call's RESULT, minted for it when
    the call kept none. A call whose outputs all exist adds nothing. The RESULT handle the caller receives. Once per
    call; one scan of a few bytes. `n`: the function's visible outputs, which the caller read from its plan (lane
    w1351: the plan table was read here again)."""
    var absent = False
    for k in range(min(n, len(present))):  # small-loop(the function's visible outputs)
        absent = absent or present[k] == 0
    if not absent:
        return handle
    present.resize(n, UInt8(1))
    var field = ResultArray(String(_PRESENT_FIELD), MEMBER_U8, 1, n, 0, present^)
    if handle == 0:
        var fields = List[ResultArray]()
        fields.append(field^)
        return result_mint(function, fields^)
    var held = result_at(handle)
    held[].arrays.append(field^)
    held[].reindex()
    return handle


#| /* ONE CALL. dsts[k] is visible output k's buffer (dst_ranks[k], dst_shapes[k], dst_dtypes[k] as an array's; the
#|  * function's own dtype or any other, converted once), NULL to keep that output in the RESULT. `values` receives the
#|  * visible SCALAR outputs in order (n_values places; an output absent for these values keeps its place as NaN); a
#|  * function whose result is a result object keeps them in the RESULT as well, and may be given values NULL.
#|  * *result receives the RESULT handle when an output is kept (0 otherwise; result NULL: nothing is kept). ABI 11: a call
#|  * that leaves WARNINGS keeps a RESULT for them even when every output went into a dst (its only fields then the
#|  * reserved "notices" / "notice_categories": core/function_call.mojo appends them before it decides to mint), so an
#|  * adapter reads mojolearn_result_notice from any nonzero *result. A RESULT asked (result not NULL) carries the form
#|  * field "@present" (uint8, one byte per visible output in mojolearn_function_output's order, 1 exists / 0 absent for
#|  * these values; read by name, never enumerated) when any visible output is absent; a scalar absent keeps its place in
#|  * `values` as NaN. A call whose outputs all exist has no such field. A dst given for an output absent for these
#|  * values is left UNTOUCHED (not written); a method's output absent by its call's keywords is treated the same.
#|  * Lane core-audit3: a dst is described by ITS OWN rank and extents (a language's out= buffer as the caller holds it):
#|  * one of another element count than the output is refused in the core's words ("<fn>() out= for '<output>' holds m
#|  * elements; this output has n"), and a row-major one of the same count in another shape takes the output's
#|  * row-major words, so no adapter checks an out= count of its own. */
#| int64_t mojolearn_function_call(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
#|                                 const double *numbers, const int64_t *integers, const char *const *texts,
#|                                 const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
#|                                 const char *const *array_keys, const void *const *arrays, const int64_t *ranks,
#|                                 const int64_t *const *shapes, const int64_t *dtypes, int64_t n_dst,
#|                                 void *const *dsts, const int64_t *dst_ranks, const int64_t *const *dst_shapes,
#|                                 const int64_t *dst_dtypes, double *values, int64_t n_values, int64_t *result);
@export
def mojolearn_function_call(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                            tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int,
                            shapes: Int, dtypes: Int, n_dst: Int, dsts: Int, dst_ranks: Int, dst_shapes: Int,
                            dst_dtypes: Int, values: Int, n_values: Int, result: Int) abi("C") -> Int:
    # lane core10 (wave 6 item 5): a function given a state of a MEMBER_STATE_LOCKED kind (cross_val_score(Sequential))
    # holds the process lock and that state's own lock across the whole call (`_named_state_locks`, before any value is
    # decoded); nothing for every other call (one kind compare per value)
    var state_locks = ProcessLockHold(0)
    # lane w691 (ABI 17; was w687's refusal, `dlpack_function_refused`): a DLPack tensor in the direct form is lowered
    # here once, as a member call's block is (`dlpack_lower_block`: one compare per array for a block with none,
    # nothing copied); the description lives to the end of this entry (`low.kept()` below)
    var low = DLPackLowered(arrays, ranks, shapes, dtypes)
    var homes = CallerHomes()
    try:
        low = dlpack_lower_block(n_arrays, array_keys, arrays, ranks, shapes, dtypes, mark_matrix=True)
        _named_state_locks(n, kinds, integers, handles, state_locks)
        if len(low.words) > 0:  # (a DLPack tensor among the arrays: lane w1452)
            _function_callers_home(function, False, n_arrays, array_keys, low.arrays, low.ranks, low.shapes, low.dtypes,
                                   homes)
    except error:
        return _refused(String(error))
    var rc = _function_call_body[False](function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                        array_keys, low.arrays, low.ranks, low.shapes, low.dtypes, n_dst, dsts,
                                        dst_ranks, dst_shapes, dst_dtypes, values, n_values, result, arrays, dtypes, 0)
    _ = homes.kept()
    _ = low.kept()  # read through its addresses by the body (AGENTS.md part 6)
    state_locks.give()
    return _of_function(rc, function)


# ---- A CALL WHOSE VALUES THE CALLER KEEPS (lane w1382; lane w1351's T1, the question of audit w1374)
#
# A Session's function node (autograd/function_node.mojo `fn_call`) makes the SAME call at every training step and at
# every replay of a captured program: the same function, the same named values, other arrays. Through
# mojolearn_function_call it packed those values into the C arrays at every call (core/verify_c.mojo `_CNamed`: two or
# three buffers) and this root decoded them back (`_c_named_into`: one String a key, one SchemaValue a value, a list a
# tuple), to hand `function_run_planned` the values the node held all along. The C arrays are the form of the LANGUAGE
# boundary; a node of a session is inside the library.
#
# THE ONE BODY. `_function_call_body` is the body of both entries: mojolearn_function_call (`KEPT` False: the statements
# it ran, none added) and the inside entry below (`KEPT` True). What differs is ONE step, where the named values come
# from: decoded from the C arrays, or the values this root decoded at the node's first call and kept. Everything after
# that step (`_function_call_decoded`: the seeds, the views, the plan, the run, the presence field, the RESULT) is the
# same statements on the same typed values, so the bits of a node are the bits of the call, as before.
#
# WHO OWNS THE KEPT VALUES, AND WHAT MAKES THEM STALE (audit w1374's question (a), (b), (c)).
#   * OWNER: this root. The decoded `_Named` is moved into a heap block; its address is written into the caller's word
#     (`*kept`). The caller never reads the block: it hands the word back at each call and gives it to
#     `_function_kept_free_inside` once. The session may sit in another library of a split build than this root: only
#     the address crosses, and only this root's code reads what is behind it.
#   * THE CALLER'S PART: it keeps the C arrays the values were decoded from alive and unchanged for as long as it
#     holds the word (core/verify_c.mojo `VerifyCPacked` owns both, and frees the word first). So a value this root
#     keeps as a VIEW of the caller's block (a TEXT_COLUMN a function reads in place) stays valid, and the refusal and
#     forward paths, which read the C arrays, read what they always read.
#   * WHAT IS KEPT (`_function_named_fixed`): values whose decoding is a function of the C arrays alone: a number, a
#     bool, a text, None, a tuple or an array of numbers, a dict, a list of texts. NOT kept (the word is then
#     `_KEPT_NONE` and every call decodes, as before): a state or a list of states (its record is read at the decode,
#     and a RandomStream among them is drawn per call: core/member_state_ops.mojo `member_seed_function`), a TREE (it
#     may be explicit folds, which MAKE a state per call), BYTES, tensor ids, an untyped or 1-based value, the
#     reserved "__index_base__" (`_positions_from_base` rewrites the values per call).
#     (Audit w1389: the rule reads the CALLER's kind words, not the values after the call, because the call itself
#     rewrites a stream given as a seed into the integer it drew, core/seed_stream.mojo `seed_given_draw`: kept, that
#     integer would seed every later call. Verify tests core:identity.w1389.node-stream-second and its same_as twin,
#     fault arm w1389-root-keeps-a-state.)
#   * A VALUE READ FROM A TENSOR ({"@value": i}) and an estimator of the session among the values change per call: the
#     caller asks for no keeping then (`kept` NULL), and such a call is decoded as before.
#   * TWO CALLS AT ONCE: the kept values are never written after they are kept (`_function_call_decoded` with `kept`
#     True takes no index base, and the kept kinds have no state to seed and make none), so a second call that reads
#     them while a first is inside the function reads the same words.
#   * WHAT STILL RUNS AT EVERY CALL (question (d)): every check of core/function_call.mojo `function_call_body`: the
#     keys' admission, the params' stages, the shapes, the finite rules, the route. One body stays one body.
# COST. mojolearn_function_call: nothing (its instance of the body compiles none of this). The inside entry: one load
# of the caller's word a call; at a node's first call one scan of its few kinds and one heap block.

#: `*kept` of a caller whose values are decoded at every call (no address is 1)
comptime _KEPT_NONE = 1
comptime _NamedPtr = MutPointer[_Named, MutUntrackedOrigin]


def _function_named_fixed(n: Int, kinds: Int, named: _Named) -> Bool:
    """Whether the decoded values `named` of a function call are a function of the caller's C arrays alone, so that the
    next call of the same arrays may read them again (the note above, WHAT IS KEPT). `kinds`: the caller's n kind words.
    Once per node of a session, at its first call that was not refused."""
    if len(named.made) > 0 or len(named.shifted) > 0 or len(named.keys) != n or len(named.values) != n:
        return False
    var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
    for i in range(n):  # small-loop(the node's named values, once per node per session)
        # (a bool mask's and a descriptor's flag stay; any other flag, UNTYPED, BASE1 or LENT, leaves a kind of no name)
        var kind = Int(kind_words[unsafe_offset=i]) & ~(CAPI_VALUE_BOOLS | CAPI_VALUE_STRIDED)
        if not (kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL
                or kind == SCHEMA_VALUE_TEXT or kind == SCHEMA_VALUE_NONE or kind == SCHEMA_VALUE_NUMBERS
                or kind == SCHEMA_VALUE_ARRAY or kind == SCHEMA_VALUE_DICT or kind == CAPI_VALUE_INTEGERS
                or kind == CAPI_VALUE_TEXT_COLUMN):
            return False
        if named.keys[i] == "__index_base__":
            return False
        if len(named.values[i].handles) > 0 or len(named.values[i].nested) > 0 or named.values[i].lent_data != 0:
            return False
    return True


def _function_call_kept_inside(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                               tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int,
                               shapes: Int, dtypes: Int, kept: Int, unused0: Int, unused1: Int, unused2: Int,
                               unused3: Int, values: Int, n_values: Int, result: Int) abi("C") -> Int:
    """mojolearn_function_call for a caller INSIDE the library that repeats one call (the note above): no dsts (every
    output kept in the RESULT), and `kept`, NULL or the address of the caller's word: 0 at the first call, then what
    this entry wrote there. Published for a Session's function nodes (core/verify_c.mojo
    `verify_c_function_call_kept`), never exported: a caller of the library calls mojolearn_function_call. The words
    are that export's, `kept` in the place of its dst count, so one C type serves both (VerifyC23)."""
    var state_locks = ProcessLockHold(0)
    var low = DLPackLowered(arrays, ranks, shapes, dtypes)
    try:
        low = dlpack_lower_block(n_arrays, array_keys, arrays, ranks, shapes, dtypes, mark_matrix=True)
        _named_state_locks(n, kinds, integers, handles, state_locks)
    except error:
        return _refused(String(error))
    var rc = _function_call_body[True](function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                       array_keys, low.arrays, low.ranks, low.shapes, low.dtypes, 0, 0, 0, 0, 0,
                                       values, n_values, result, arrays, dtypes, kept)
    _ = low.kept()  # read through its addresses by the body (AGENTS.md part 6)
    state_locks.give()
    return _of_function(rc, function)


def _function_kept_free_inside(kept: Int) abi("C") -> Int:
    """The values `_function_call_kept_inside` kept at `kept` (the caller's word, by value) destroyed and their block
    freed, once; 0 and `_KEPT_NONE`: nothing. Never refuses."""
    if kept == 0 or kept == _KEPT_NONE:
        return CAPI_OK
    var block = _NamedPtr(unsafe_from_address=kept)
    block.unsafe_deinit_pointee()
    block.unsafe_free()
    return CAPI_OK


def _function_call_body[KEPT: Bool](function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int,
                                    texts: Int, tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int,
                                    ranks: Int, shapes: Int, dtypes: Int, n_dst: Int, dsts: Int, dst_ranks: Int,
                                    dst_shapes: Int, dst_dtypes: Int, values: Int, n_values: Int, result: Int,
                                    own_arrays: Int, own_dtypes: Int, kept_at: Int) -> Int:
    """mojolearn_function_call's body (lane core10: split out so the named states' locks span it). `own_arrays`,
    `own_dtypes`: the caller's block before its DLPack tensors were lowered (`_forward_function` reads it). `KEPT`
    (lane w1382, the note above): the inside entry's instance, which reads the values it kept at `*kept_at`; the
    export's instance compiles no statement of it and never reads `kept_at`."""
    if result != 0:
        _put(result, 0)
    if n_arrays > 0 and (array_keys == 0 or arrays == 0):
        return _arguments("mojolearn_function_call: array_keys and arrays must hold n_arrays = " + String(n_arrays)
            + " entries")
    if n_values < 0 or (n_values > 0 and values == 0):
        # the NULL rules (lane P3-W1B): values may be NULL only when n_values is 0
        return _arguments("mojolearn_function_call: values must hold n_values = " + String(n_values) + " doubles")
    if n_dst > 0 and dsts == 0:
        return _arguments("mojolearn_function_call: dsts must hold n_dst = " + String(n_dst) + " entries")
    try:
        comptime if KEPT:
            if kept_at != 0:
                var kept_word = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kept_at)[])
                if kept_word != 0 and kept_word != _KEPT_NONE:
                    # THE KEPT VALUES: no key read, no value decoded; the rest of the call as it is
                    var kept_values = _NamedPtr(unsafe_from_address=kept_word)
                    return _function_call_decoded(function, kept_values[], True, n, n_arrays, array_keys, arrays,
                                                  ranks, shapes, dtypes, n_dst, dsts, dst_ranks, dst_shapes,
                                                  dst_dtypes, values, n_values, result)
        var order = _function_order(function, keys, n)
        var named = _c_named(n, keys, kinds, numbers, integers, texts, tuples, handles, True, order,
                             "mojolearn_function_call", function=function)
        if named.refusal.byte_length() > 0:
            var nested = _nested_column(n, kinds, integers, handles)  # lane dev-cpu: refusal path only
            if nested == _NESTED_CPU or nested == _NESTED_IDENTICAL:
                # estimators made with device='cpu' handed to a function (cross_val_score(est), ...): the CPU library
                # (lane dev-cpu-audit: made with numeric_mode='identical' in a fast library: the identical library)
                return _forward_function(function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                         array_keys, arrays, ranks, shapes, dtypes, n_dst, dsts, dst_ranks, dst_shapes,
                                         dst_dtypes, values, n_values, result, own_arrays, own_dtypes,
                                         _nested_library(nested))
            if nested == _NESTED_BOTH:
                return _refused(_both_columns("this function call"))
            return _named_refusal(named)
        var rc = _function_call_decoded(function, named, False, n, n_arrays, array_keys, arrays, ranks, shapes, dtypes,
                                        n_dst, dsts, dst_ranks, dst_shapes, dst_dtypes, values, n_values, result)
        comptime if KEPT:
            # (the word is still what the first block read: nothing of the call writes it)
            if kept_at != 0 and Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kept_at)[]) == 0:
                # the node's first call that ran: its values kept for its later calls, or marked as decoded each time
                if _function_named_fixed(n, kinds, named):
                    # (audit w1389: the values change places with an empty `_Named` written into the block first, the
                    # form of AGENTS.md part 6 for an owned value handed on; it was a move of `named` on this path
                    # alone, behind `comptime if`, inside the `try`. No value is copied; `named` ends empty)
                    var block = unsafe_alloc[_Named](1)
                    block.unsafe_write(_Named(List[String](), List[SchemaValue]()))
                    swap(block[], named)
                    _put(kept_at, Int(block))
                else:
                    _put(kept_at, _KEPT_NONE)
        return rc
    except error:
        var text = String(error)
        var no_gpu = _named_gpu_absent(text, n, keys, kinds, texts)
        if no_gpu.byte_length() > 0:
            return _refused(no_gpu^)
        if _cpu_marked(text) or column_forward_named_cpu(n, keys, kinds, texts) or _function_host_only(function):
            # lane dev-cpu: device='cpu' asked of this GPU library's function (its route's words, or a function this
            # column does not serve), or a host-only function (device None: the old package ran it on the CPU images
            # beside the GPU set): the CPU column's library beside it runs the call (refusal path only)
            return _forward_function(function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                     array_keys, arrays, ranks, shapes, dtypes, n_dst, dsts, dst_ranks, dst_shapes,
                                     dst_dtypes, values, n_values, result, own_arrays, own_dtypes)
        if _identical_marked(text):
            # lane dev-cpu-audit: numeric_mode='identical' asked of this fast library's function, or a function with no
            # fast kernel (core/function_route.mojo): this column's identical library runs the call (refusal path only)
            return _forward_function(function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                     array_keys, arrays, ranks, shapes, dtypes, n_dst, dsts, dst_ranks, dst_shapes,
                                     dst_dtypes, values, n_values, result, own_arrays, own_dtypes,
                                     COLUMN_FORWARD_IDENTICAL_LIBRARY)
        return _refused(text^)


def _function_door_first(planned: FunctionPlanPtr):
    """The first call of a function: the host door's entry published (a repeat is one lock and a scan of a few entries),
    then the plan told. Once per function per process."""
    host_door_publish()
    function_plan_door_set(planned)


@always_inline
def _function_call_decoded(function: Int, mut named: _Named, kept: Bool, n: Int, n_arrays: Int, array_keys: Int,
                           arrays: Int, ranks: Int, shapes: Int, dtypes: Int, n_dst: Int, dsts: Int, dst_ranks: Int,
                           dst_shapes: Int, dst_dtypes: Int, values: Int, n_values: Int, result: Int) raises -> Int:
    """A function call from its decoded named values on: `_function_call_body`'s statements after the decode, moved
    here whole and inlined where they stood (lane w1382), so that the inside entry's call of values it kept runs them
    too. `kept`: `named` is the kept values of an earlier call, which hold no "__index_base__" (`_function_named_fixed`)
    and are never written: no base is looked for (the scan of the keys, one compare a value, is not made)."""
    var handle = 0
    var base = 0
    if not kept:
        base = _take_index_base(named)  # lane wiring-core: the reserved "__index_base__" value (0 none given)
    var seeds = SeedRun()
    try:
        if n > 0 and member_state_streams_seen():
            # the RandomStreams given as seeds, and the splitters and estimators given that hold one
            # (core/member_state_ops.mojo `member_seed_function`): drawn once, here, before anything runs, unless
            # this library hands the call whole to the other one, which draws them (`_function_elsewhere`). One load
            # while no stream was ever given; one kind compare per value for a call given none
            var fplan = function_plan_at(function)
            if not _function_elsewhere(function, named.keys, named.values):
                member_seed_function(fplan[].layout.path, fplan[].params.params, _answered_params(function),
                                     named.keys, named.values, seeds)
        if base != 0:
            # lane core10 (thin8-g2 FOR core): the function's POSITION params (the schema's "positions" mark on a
            # param, as a construction's) taken from the caller's base, as a construction given "__index_base__"
            # takes them, so no language marks a value MOJOLEARN_VALUE_BASE1. Only a call given a base pays the scan
            _positions_from_base(function_plan_at(function)[].params, named, base)
        var given = _c_views(n_arrays, array_keys, arrays, ranks, shapes, dtypes, "mojolearn_function_call array")
        var outs = _c_views(n_dst, 0, dsts, dst_ranks, dst_shapes, dst_dtypes, "mojolearn_function_call dst")
        # lane core8 (mojo-audit FOR capi-root2 2): a RESULT asked keeps which visible outputs exist ("@present"),
        # so an absent scalar (NaN in `values`) is told from a real NaN. Only a call that asks a RESULT pays the
        # few bytes (one per visible output)
        # (lane w1351: THE PLAN READ ONCE A CALL, where the first of these reads stood: the presence bytes' count, the
        # call, the estimator's test and the presence field each read the plan table again, a named-slot fetch each;
        # a plan is kept for the process and never moved, core/function_route.mojo `function_plan_at`)
        var planned = function_plan_at(function)
        var visible = len(planned[].visible)
        var present = List[UInt8]()
        if result != 0:
            present = List[UInt8](length=max(visible, 1), fill=UInt8(1))
        # (2026-12-16: the base reaches the call too: an array the schema marks "positions", fit_ordered_rmse's
        # permutation, is taken from it once, core/function_call.mojo `_arrays_from_base`)
        # (lane w1410: asked of the plan in hand, one load; it was the C entries' table, a named-slot fetch in every call
        # of every function, a session's nodes among them)
        if not function_plan_door_seen(planned):
            _function_door_first(planned)  # a caller that made no handshake: a function may fit an estimator it makes itself
        handle = function_run_planned(planned, named.keys, named.values, given.keys, given.views, outs.views, values,
                                      n_values, Int(present.unsafe_ptr()) if result != 0 else 0, base)
        if base != 0:
            _function_add_base(function, outs.views, handle, base)
        if handle != 0 and planned[].layout.takes_estimator:
            _function_devices_publish(function, handle)  # lane w818 (two compares for every other call)
        if result != 0:
            handle = _function_present(function, visible, handle, present^)
    except error:
        member_seed_end(seeds)  # (the copies freed; a refused call has used its seeds)
        _free_made_all(named)  # (lane wiring-core) a refused call frees its folds splitter too (it leaked)
        raise error^
    member_seed_end(seeds)
    if len(named.made) > 0 and n_values > 0:
        # lane wiring-core: a folds splitter the call ANSWERS as one of its values (check_cv's cv given as folds:
        # its result word is the splitter) is the caller's, as every state such a call makes ("freed by the
        # caller with mojolearn_member_free"): it leaves the made list (a handle is >= 2^32, never a score)
        _made_answered(named.made, values, n_values)
    if result != 0:
        _put(result, handle)
        # lane wiring-core (parity-wiring's W6 defect: it lived until the process ended): any other folds splitter
        # is owned by the RESULT, freed with it at mojolearn_result_free
        _made_after_call(named.made, CAPI_OK, result)
    else:
        result_release(handle)  # the caller asked for no result: nothing kept
        _free_made_all(named)  # (W6) nothing names the folds splitter now
    return CAPI_OK


def _function_elsewhere(function: Int, keys: List[String], values: List[SchemaValue]) -> Bool:
    """Whether this library hands function call `function` whole to another library of the process before it runs (its
    route refused here with a forward mark, a host-only function on a GPU library, device='cpu' or a fast library's
    numeric_mode='identical' named: `_function_call_body`'s refusal path), so the RandomStreams it is given are drawn by
    the library that runs it, never by both (a draw is never given back). Asked only of a call given named values in a
    process where a stream was given; a plan read and a scan of the call's values."""
    try:
        ref route = function_plan_at(function)[].route
        if not route.served and (_cpu_marked(route.refusal) or _identical_marked(route.refusal)):
            return True
    except:
        return False
    return _function_host_only(function) or member_seed_elsewhere(0, keys, values)


def _answered_params(function: Int) raises -> List[String]:
    """The parameters whose given state the function may answer back (check_cv's cv): never replaced by a copy. Empty for
    almost every function; a scan of its few outputs, once per call given named values."""
    var answered = List[String]()
    ref outputs = function_plan_at(function)[].layout.outputs
    for k in range(len(outputs)):  # small-loop(the function's outputs)
        if outputs[k].given_param.byte_length() > 0:
            answered.append(outputs[k].given_param.copy())
    return answered^


def _named_gpu_absent(text: String, n: Int, keys: Int, kinds: Int, texts: Int) -> String:
    """(audit w704a) The refusal of a function call that NAMES device='gpu' in a Metal library that cannot run on this Mac:
    its route was refused in the forward words (`text`), and the CPU library must not be asked for a GPU. "" for every
    other call, which is forwarded as before. Refusal path only."""
    if not _cpu_marked(text) or column_forward_named_device(n, keys, kinds, texts) != "gpu":
        return String("")
    return column_metal_device_refusal(DEVICE_GPU, MEMBER_ROUTE_MODE)


def _function_host_only(function: Int) -> Bool:
    """Lane dev-cpu: function `function` has kernels on the CPU column only (`_host_only` of its schema layout's
    devices: the host_* functions), so a GPU library forwards it. Refusal path only (its plan is built once per
    process and kept)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    try:
        return _host_only(function_plan_at(function)[].layout.devices)
    except:
        return False


def _forward_function(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                      tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int, shapes: Int,
                      dtypes: Int, n_dst: Int, dsts: Int, dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int, values: Int,
                      n_values: Int, result: Int, own_arrays: Int, own_dtypes: Int,
                      library: Int = COLUMN_FORWARD_CPU_LIBRARY) -> Int:
    """Lane dev-cpu: a function call a GPU library forwards whole to the CPU column's library (the caller's words; the
    function id is the same in both: the open checked the schema hash). Its RESULT is kept in the one process-wide
    store, read and freed through either library. Once per such call. Lane dev-cpu-audit: `library`
    COLUMN_FORWARD_IDENTICAL_LIBRARY forwards it to this column's identical library instead.
    Lane w701b: a DEVICE tensor goes on as the caller gave it (`own_arrays`, `own_dtypes`: its DLPack tensor in the
    direct form), never as this library's lowered record, which every library refuses as "the core's own": the identical
    library then writes it on the device, and the CPU library refuses it in the words a CPU install says
    (core/device_array_rule.mojo). A host tensor stays lowered: this library knows its own read-only 0.x export, the
    other one does not. One bit test per array of a forwarded call; the block is copied only when one is a device
    tensor. Lane w1452: a tensor on this library's device that the CPU library is to READ goes as its host words, brought
    home here once (`_function_callers_home`)."""
    var homes = CallerHomes()
    if library == COLUMN_FORWARD_CPU_LIBRARY and _callers_there(0, 0, 0, 0, 0, 0, n_arrays, arrays, dtypes):
        try:
            _function_callers_home(function, True, n_arrays, array_keys, arrays, ranks, shapes, dtypes, homes)
        except error:
            return _refused(String(error))
    var sent_arrays = arrays
    var sent_dtypes = dtypes
    var addresses = List[Int64]()
    var words = List[Int64]()
    if dtypes != 0 and arrays != 0:
        var lowered = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dtypes)
        var held = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=arrays)
        var device = False
        for i in range(n_arrays):  # small-loop(the forwarded call's arrays: one bit test each)
            device = device or (Int(lowered[unsafe_offset=i]) >= 0 and (Int(lowered[unsafe_offset=i]) & MEMBER_LAYOUT_DEVICE) != 0)
        if device:
            var given = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=own_arrays)
            var given_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=own_dtypes)
            for i in range(n_arrays):  # small-loop(the forwarded call's arrays)
                var on_device = Int(lowered[unsafe_offset=i]) >= 0 and (Int(lowered[unsafe_offset=i]) & MEMBER_LAYOUT_DEVICE) != 0
                addresses.append(given[unsafe_offset=i] if on_device else held[unsafe_offset=i])
                words.append(given_words[unsafe_offset=i] if on_device else lowered[unsafe_offset=i])
            sent_arrays = Int(addresses.unsafe_ptr())
            sent_dtypes = Int(words.unsafe_ptr())
    try:
        var status = column_call23(_fwd(_FW_FUNCTION_CALL, "mojolearn_function_call", library), function, n, keys, kinds,
                                   numbers, integers, texts, tuples, handles, n_arrays, array_keys, sent_arrays, ranks,
                                   shapes, sent_dtypes, n_dst, dsts, dst_ranks, dst_shapes, dst_dtypes, values, n_values,
                                   result)
        _ = len(addresses)  # the forwarded block is read through its addresses above (AGENTS.md part 6)
        _ = len(words)
        _ = homes.kept()
        return status
    except error:
        return _refused(String(error))


# ---- THE RESULT READERS: each export is one call of its body in capi/result_c.mojo (moved there unchanged,
# 2026-12-14), the bodies the forms test's stand-in library calls too


#| /* Field `name` of a result: *rows, *cols (0: a vector), *dtype; copied into dst (dst_bytes long; dst_dtype -1 as
#|  * stored, else the dtype wanted, or-ed with MOJOLEARN_LAYOUT_COLUMN_MAJOR) when dst != NULL; a buffer too short is
#|  * refused, nothing written. A field of rank above 2 answers its row-major flat view (rows = its first extent); read
#|  * with MOJOLEARN_LAYOUT_COLUMN_MAJOR in dst_dtype it is written in COLUMN-MAJOR (Fortran) order, the first axis
#|  * fastest (lane thin2-core: MATLAB's and Julia's N-d order; was refused). ABI 10
#|  * (decision (a)): a TEXT field (*dtype MOJOLEARN_DTYPE_TEXT; get_feature_names_out's names) is *rows NUL-ended UTF-8
#|  * values back to back and *cols its BYTE count: dst_bytes >= *cols, copied as stored (dst_dtype -1 or TEXT).
#|  * ABI 15 (lane parity-api): a ZERO-WIDTH field (rows x 0: MOJOLEARN_COLS_ZERO_WIDTH above) answers *rows its rows,
#|  * *cols MOJOLEARN_COLS_ZERO_WIDTH (never 0, which is a vector) and copies nothing; mojolearn_result_shape answers
#|  * rank 2 and extents (rows, 0).
#|  * dst_dtype MOJOLEARN_LAYOUT_STRIDED: dst is a mojolearn_strided of the field's rank and extents (dst_bytes unread):
#|  * a complex field's two planes (MOJOLEARN_STRIDED_IMAG_PLANE), or (ABI 17, lane w711) a MOJOLEARN_DTYPE_DATETIME_NS
#|  * field as float64 ticks of the descriptor's unit x count (its dtype MOJOLEARN_DTYPE_DATETIME_F64: R's POSIXct
#|  * seconds; the fraction kept, NaT NaN), the form such an array is given in. */
#| int64_t mojolearn_result_get(int64_t result, const char *name, void *dst, int64_t dst_bytes, int64_t dst_dtype,
#|                              int64_t *rows, int64_t *cols, int64_t *dtype);
@export
def mojolearn_result_get(result: Int, name: Int, dst: Int, dst_bytes: Int, dst_dtype: Int, rows: Int, cols: Int,
                         dtype: Int) abi("C") -> Int:
    return result_c_get(result, name, dst, dst_bytes, dst_dtype, rows, cols, dtype)


#| /* Field `name`'s rank (0 .. 8) and its extents into shape[0 .. 7] (the unused ones 0). */
#| int64_t mojolearn_result_shape(int64_t result, const char *name, int64_t *rank, int64_t *shape);
@export
def mojolearn_result_shape(result: Int, name: Int, rank: Int, shape: Int) abi("C") -> Int:
    """A result field's rank (0 .. 8) and its extents into shape[0 .. 7] (capi/result_c.mojo `result_c_shape`)."""
    return result_c_shape(result, name, rank, shape)


#| /* The number of fields, and field `index`'s name. ABI 15 (lane adapters-thin, rows 13-15): the PUBLIC fields only, in
#|  * their order: a field whose name starts with '@' (the core's form words: "@form", "@handles", "@names", "@nesting",
#|  * "@nesting_forms", "@nesting_counts") and the notices' "notices" / "notice_categories" are left out of the count and
#|  * the names (each still read by name: mojolearn_result_get / _shape; the notices by mojolearn_result_notice). No
#|  * adapter filters a field name. */
#| int64_t mojolearn_result_count(int64_t result, int64_t *count);
@export
def mojolearn_result_count(result: Int, count: Int) abi("C") -> Int:
    return result_c_count(result, count)


#| int64_t mojolearn_result_name(int64_t result, int64_t index, char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_result_name(result: Int, index: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    return result_c_name(result, index, buf, cap, length)


#| /* ABI 15 (thin-core audit of lane adapters-thin, its remainder 4; same bump, no signature changed): A C-ORDER COPY OF A
#|  * DESCRIBED ARRAY. The elements of the array `src` describes (data, dtype, rank 0 .. 8, extents, byte strides of any
#|  * sign) written to `dst` in C order, each element's bytes as stored (no conversion, no byte swap), the rows split
#|  * across the host's cores (core/array_contiguous.mojo). `dst_bytes` must hold the element count times the element size
#|  * of the dtype; a shorter dst, a NULL src / data / dst, a dtype with no element size or a rank outside 0 .. 8 is
#|  * refused in words and nothing is written. A language's own array type made from a column-major, strided or read-only
#|  * buffer (the Python Array.from_buffer without NumPy) calls it; no adapter walks strides. Any thread. */
#| int64_t mojolearn_array_contiguous(const mojolearn_strided *src, void *dst, int64_t dst_bytes);
@export
def mojolearn_array_contiguous(src: Int, dst: Int, dst_bytes: Int) abi("C") -> Int:
    """ABI 15 (thin-core audit; adapters-thin remainder 4): the array `src` describes (a `mojolearn_strided`) copied
    into `dst` in C order, each element's bytes as stored (core/array_contiguous.mojo, the rows across the host's cores):
    a language's own array type made from a column-major, strided or read-only buffer, with no layout code of its own.
    `dst_bytes` must hold the element count times the element size (the caller knows both); a shorter dst is refused
    in words and nothing is written. Any thread; once per copy."""
    try:
        array_contiguous(src, dst, dst_bytes)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 17 (lane w711): AN ARRAY OF FIXED-WIDTH TEXTS AS THE CORE'S TEXT ELEMENTS. `src` describes the array as a
#|  * column of kind MOJOLEARN_COLUMN_FIXED_TEXT (NumPy's '<U5' and 'S5' arrays: rows the value count, flags
#|  * MOJOLEARN_FIXED_*, data the first cell, itemsize a cell's bytes, stride the bytes from one cell to the next, of any
#|  * sign); trailing NULs are padding. Each value is written to `dst` as UTF-8 followed by one NUL, back to back: an
#|  * array of dtype MOJOLEARN_DTYPE_TEXT, as a fit's y or any text argument is passed. rows * (itemsize + 1) bytes
#|  * always suffice; *length (may be NULL) is the bytes written. `name` is the argument's name in a refusal ("y"; NULL:
#|  * "the text array"). Refused in words: another column kind, a value holding a NUL inside it, a cell that is not
#|  * Unicode text, a dst too short (nothing written). Cells of either byte order (MOJOLEARN_FIXED_SWAPPED) are read.
#|  * A LIST of texts in cells needs no call: it goes as a MOJOLEARN_VALUE_TEXT_COLUMN of MOJOLEARN_TEXT_COLUMN_FIXED.
#|  * The rows across the host's cores. Any thread. */
#| int64_t mojolearn_text_values(const mojolearn_column *src, const char *name, void *dst, int64_t dst_bytes,
#|                               int64_t *length);
@export
def mojolearn_text_values(src: Int, name: Int, dst: Int, dst_bytes: Int, length: Int) abi("C") -> Int:
    """ABI 17 (lane w711): a language's fixed-width text array as the core's NUL-ended TEXT elements
    (core/text_fixed.mojo `text_fixed_values`), so no adapter encodes, trims or joins cells. Once per array."""
    comptime assert (TEXT_FIXED_KIND == TABLE_COLUMN_FIXED_TEXT and TEXT_FIXED_UCS4 == TABLE_FIXED_UCS4
                     and TEXT_FIXED_SWAPPED == TABLE_FIXED_SWAPPED), "core/text_fixed.mojo restates TABLE_*"
    try:
        var what = _c_text(name) if name != 0 else String("the text array")
        var written = text_fixed_values(text_fixed_open(src, what), dst, dst_bytes, what)
        if length != 0:
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=length)[unsafe_offset=0] = Int64(written)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 17 (lane w711): A NESTED LIST AS ONE ARRAY (a language's own array type made from its lists of lists). `depth`
#|  * the nesting levels (0: a bare number; at most 8); counts[k] the item count of every list of level k, in reading
#|  * order, widths[k] how many lists that level has (widths[0] 1, the outermost); a count of -1 marks a value that is no
#|  * list where lists are. values: the `count` numbers in reading order, dtype MOJOLEARN_DTYPE_F64, _I64 or _U64. The core
#|  * refuses lists that are not rectangular, answers the array's `depth` extents in shape[], and writes the numbers to
#|  * `dst` in C order as elements of `target` (F32, F64, F16, I8, I16, I32, I64, U8, U32 or U64), each rounded once;
#|  * real numbers given for an integer target and a number the target cannot hold are refused in words. dst_bytes must
#|  * hold count elements. Any thread; one call per array made. */
#| int64_t mojolearn_array_nested(int64_t depth, const int64_t *const *counts, const int64_t *widths, const void *values,
#|                                int64_t count, int64_t dtype, int64_t target, void *dst, int64_t dst_bytes,
#|                                int64_t *shape);
@export
def mojolearn_array_nested(depth: Int, counts: Int, widths: Int, values: Int, count: Int, dtype: Int, target: Int,
                           dst: Int, dst_bytes: Int, shape: Int) abi("C") -> Int:
    """ABI 17 (lane w711): a nested list's shape, its refusal and its numbers in the element type asked for
    (core/array_nested.mojo), so no adapter infers a shape or converts a number. Once per array made."""
    try:
        array_nested(depth, counts, widths, values, count, dtype, target, dst, dst_bytes, shape)
        return CAPI_OK
    except error:
        return _refused(String(error))


# ---- lane interchange (2026-12-10; ABI 15, same bump, no signature changed): DLPACK AND THE ARROW C DATA INTERFACE.
# Each entry is the C shell of one core body (core/dlpack_in.mojo, core/interchange_out.mojo); none is reached by an
# existing call: a caller that never asks pays nothing.


# (Deleted, lane w691, ABI 17: mojolearn_dlpack_describe, the exported description of a host DLPack tensor, a second
# way to hand one over beside the direct form; every array argument, a function's included, takes the tensor itself
# with MOJOLEARN_LAYOUT_DLPACK, lowered at the entry: core/dlpack_in.mojo "THE DIRECT FORM". It shipped with ABI 15
# (0.9.1); its removal is docs/MIGRATION_0.9.2.md's row. An interface entry, not an experiment: no tombstone.)


#| int64_t mojolearn_dlpack_free(void *managed, int64_t flags);
@export
def mojolearn_dlpack_free(managed: Int, flags: Int) abi("C") -> Int:
    """The tensor's deleter, called once (core/dlpack_in.mojo `dlpack_free`); the caller calls this exactly once."""
    dlpack_free(managed, flags)
    return CAPI_OK


#| int64_t mojolearn_arrow_release(void *array, void *schema);
@export
def mojolearn_arrow_release(array: Int, schema: Int) abi("C") -> Int:
    """An ArrowArray's and an ArrowSchema's release callbacks, each called when set (a released struct's release is
    NULL: a second call does nothing, the Arrow rule). Either may be NULL."""
    release_arrow_structs(array, schema)
    return CAPI_OK


#| int64_t mojolearn_result_dlpack(int64_t result, const char *name, int64_t flags, int64_t *managed);
@export
def mojolearn_result_dlpack(result: Int, name: Int, flags: Int, managed: Int) abi("C") -> Int:
    """RESULT field `name` handed out as a DLPack managed tensor over its own bytes (*managed; versioned with
    MOJOLEARN_DLPACK_VERSIONED, READ_ONLY then): no copy; the result's bytes live until both mojolearn_result_free and
    the tensor's deleter have run (core/interchange_out.mojo)."""
    if name == 0 or managed == 0:
        return _arguments("mojolearn_result_dlpack: name and managed must not be NULL")
    try:
        _put(managed, result_export_dlpack(result, _c_text(name), flags))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_result_arrow(int64_t result, const char *name, void *array, void *schema);
@export
def mojolearn_result_arrow(result: Int, name: Int, array: Int, schema: Int) abi("C") -> Int:
    """RESULT field `name` written into the caller's ArrowArray and ArrowSchema over its own bytes (no copy); the
    result's bytes live until mojolearn_result_free and both releases have run (core/interchange_out.mojo)."""
    if name == 0:
        return _arguments("mojolearn_result_arrow: name must not be NULL")
    try:
        result_export_arrow(result, _c_text(name), array, schema)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_dlpack_lend(const mojolearn_strided *descriptor, int64_t flags, void *release, void *context,
#|                               int64_t *managed);
@export
def mojolearn_dlpack_lend(descriptor: Int, flags: Int, release: Int, context: Int, managed: Int) abi("C") -> Int:
    """The caller's array (a `mojolearn_strided`) handed out as a DLPack managed tensor over its own bytes (*managed);
    release(context) is called once when the tensor's deleter runs, never on a refusal (core/interchange_out.mojo)."""
    if managed == 0:
        return _arguments("mojolearn_dlpack_lend: managed must not be NULL")
    try:
        _put(managed, lend_dlpack(descriptor, flags, release, context))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| int64_t mojolearn_arrow_lend(const mojolearn_strided *descriptor, void *release, void *context, void *array,
#|                              void *schema);
@export
def mojolearn_arrow_lend(descriptor: Int, release: Int, context: Int, array: Int, schema: Int) abi("C") -> Int:
    """The caller's array (a `mojolearn_strided`) written into an ArrowArray and an ArrowSchema over its own bytes;
    release(context) is called once when both are released, never on a refusal (core/interchange_out.mojo)."""
    try:
        lend_arrow(descriptor, release, context, array, schema)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* A SPARSE MATRIX IN THE CALLER'S OWN FORM (lane w712): the matrix `src` describes (CSR or CSC, either index base,
#|  * int32 or int64 indices and pointers, float32, float64, int32 or int64 values; data NULL: every stored value 1)
#|  * written into the three arrays `dst` names, as `dst` says: its layout (CSR or CSC), its MOJOLEARN_SPARSE_ONE_BASED,
#|  * its int32 or int64 index and pointer dtypes, its float32 or float64 values; dst's rows and cols are src's, its nnz the
#|  * entries its indices and data can hold (at least src's). A RESULT's sparse answer is a 0-based CSR (its indptr,
#|  * indices and data fields: the src); a language whose sparse type is another form (Julia's SparseMatrixCSC, MATLAB's
#|  * sparse, both CSC) allocates that type's arrays and has them filled here: no adapter shifts an index, widens a value
#|  * or transposes a matrix. `flags`: 0, or MOJOLEARN_SPARSE_WRITE_NONZERO: stored values equal to zero are left out.
#|  * *nnz (may be NULL) the entries written. Of a matrix written in the other layout the indices ascend within each line.
#|  * Refused in words before anything is written. Stateless; any thread. */
#| int64_t mojolearn_sparse_write(const mojolearn_sparse *src, const mojolearn_sparse *dst, int64_t flags, int64_t *nnz);
@export
def mojolearn_sparse_write(src: Int, dst: Int, flags: Int, nnz: Int) abi("C") -> Int:
    """A sparse matrix written into the caller's own three arrays, in their layout, base and dtypes
    (core/sparse_write.mojo)."""
    try:
        _put_or_skip(nnz, sparse_write(src, dst, flags))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 15 (lane adapters-thin, rows 11-15): THE FORM OF A RESULT, one call: form[4] = (MOJOLEARN_RESULT_FORM_*: the form
#|  * the core wrote in "@form", else MOJOLEARN_RESULT_FORM_VALUE for exactly one public field of a RESULT that is not
#|  * nested (a nested RESULT of one field, a container of one item, is _FIELDS: its structure stands) and _FIELDS otherwise;
#|  * the public field count (mojolearn_result_count's); 1 when the RESULT is NESTED (it holds "@nesting": read the three
#|  * nesting fields by name and build the value by the grammar beside MOJOLEARN_NESTING_LIST), else 0; the bytes of the
#|  * public field names, each NUL-ended: the `names` buffer mojolearn_result_fields fills (audit adopt-py; was 0 reserved)).
#|  * VALUE: the answer is the one field itself (rank 0 a number, a rank-0 TEXT one string, MOJOLEARN_DTYPE_NONE the
#|  * language's none / absent, else an array); FIELDS: a mapping of the public fields by name (dotted names nested by the
#|  * grammar); STATE / STATES / NAMED_STATES: as mojolearn_estimator_result says; CSR: a sparse matrix. A dynamic
#|  * language answers the form; a typed wrapper whose return type is fixed reads its fields by name. Any thread; one read
#|  * of the RESULT's few names (no copy). */
#| int64_t mojolearn_result_form(int64_t result, int64_t *form);
@export
def mojolearn_result_form(result: Int, form: Int) abi("C") -> Int:
    """ABI 15: THE FORM OF A RESULT, form[4] (capi/result_c.mojo `result_c_form`)."""
    return result_c_form(result, form)


#| int64_t mojolearn_result_fields(int64_t result, int64_t *words, int64_t n_fields, char *names, int64_t names_cap,
#|                                 int64_t *names_length);
@export
def mojolearn_result_fields(result: Int, words: Int, n_fields: Int, names: Int, names_cap: Int,
                            names_length: Int) abi("C") -> Int:
    """THE DIRECTORY OF A RESULT in one call (capi/result_c.mojo `result_c_fields`)."""
    return result_c_fields(result, words, n_fields, names, names_cap, names_length)


#| int64_t mojolearn_result_read(int64_t result, int64_t *form, int64_t *words, int64_t n_fields, char *names,
#|                               int64_t names_cap);
@export
def mojolearn_result_read(result: Int, form: Int, words: Int, n_fields: Int, names: Int, names_cap: Int) abi("C") -> Int:
    """A WHOLE RESULT IN ONE CALL (capi/result_c.mojo `result_c_read`)."""
    return result_c_read(result, form, words, n_fields, names, names_cap)


def _minted_read(rc: Int, result: Int, form: Int, words: Int, n_fields: Int, names: Int, names_cap: Int) -> Int:
    """The read of the RESULT a minting entry just wrote at `result` (mojolearn_result_read's answer), when it
    succeeded; its refusal otherwise, untouched. Once per call."""
    if rc != CAPI_OK:
        return rc
    var handle = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0])
    return mojolearn_result_read(handle, form, words, n_fields, names, names_cap)


#| /* ABI 15 (lane fields-form, 2026-12-11; same bump, additions): AN ANSWER AND ITS READ IN ONE CALL, for the two reads
#|  * whose answer is a small RESULT on every attribute or parameter read: mojolearn_estimator_present (an attribute's
#|  * whole answer) and mojolearn_estimator_get_params, each followed by mojolearn_result_read of the RESULT it wrote, so
#|  * a param attribute, a text attribute or get_params of a few parameters is ONE C call. Arguments: the entry's, then
#|  * mojolearn_result_read's (form NULL refused). A refused answer writes *result 0 and returns its refusal (nothing
#|  * read); an answer written: *result holds the RESULT (the caller frees it, also when the read's capacity was short:
#|  * form[6] 0, call mojolearn_result_read once more). Thread rules: the entry's. */
#| int64_t mojolearn_estimator_present_read(int64_t state, const char *name, int64_t *result, int64_t *form,
#|                                          int64_t *words, int64_t n_fields, char *names, int64_t names_cap);
@export
def mojolearn_estimator_present_read(state: Int, name: Int, result: Int, form: Int, words: Int, n_fields: Int,
                                     names: Int, names_cap: Int) abi("C") -> Int:
    """Lane fields-form: mojolearn_estimator_present and mojolearn_result_read of its RESULT in ONE call (an attribute's
    answer read whole in one C call where the two made two; capi/mojolearn_core.h). Any thread rules as present's."""
    if form == 0:
        return _arguments("mojolearn_estimator_present_read: form must not be NULL")
    return _minted_read(mojolearn_estimator_present(state, name, result), result, form, words, n_fields, names,
                        names_cap)


#| int64_t mojolearn_estimator_get_params_read(int64_t state, int64_t deep, int64_t *result, int64_t *form,
#|                                             int64_t *words, int64_t n_fields, char *names, int64_t names_cap);
@export
def mojolearn_estimator_get_params_read(state: Int, deep: Int, result: Int, form: Int, words: Int, n_fields: Int,
                                        names: Int, names_cap: Int) abi("C") -> Int:
    """Lane fields-form: mojolearn_estimator_get_params and mojolearn_result_read of its RESULT in ONE call
    (capi/mojolearn_core.h)."""
    if form == 0:
        return _arguments("mojolearn_estimator_get_params_read: form must not be NULL")
    return _minted_read(mojolearn_estimator_get_params(state, deep, result), result, form, words, n_fields, names,
                        names_cap)


#| /* ABI 11 (THE ONE LIST row 2, audit-p3-f1b): the WARNINGS a RESULT carries (a function call's, a method's), in the
#|  * order Python raises them: notice `index` (0, 1, ...) into buf (UTF-8 with its NUL; the text buffer protocol: *length
#|  * first, always; a buffer too short refused, nothing written; buf NULL asks the length) and *category
#|  * (MOJOLEARN_NOTICE_CATEGORY_USER 1 UserWarning, _RUNTIME 2 RuntimeWarning, _UNDEFINED_METRIC 3 UndefinedMetricWarning;
#|  * the full list in mojolearn_estimators.h).
#|  * PAST THE END (index >= the notice count, or a RESULT with no warning) answers *category -1 and *length 0 and returns
#|  * 0: an adapter reads 0, 1, ... until *category is -1 and raises each as its language's warning. A negative index is
#|  * refused. It reads the RESULT's fields "notices" (TEXT, one value per warning) and "notice_categories" (int64); no
#|  * other field may carry those names. category, length may be NULL. A read: any thread (RESULT HANDLES). */
#| int64_t mojolearn_result_notice(int64_t result, int64_t index, int64_t *category, char *buf, int64_t cap,
#|                                 int64_t *length);
@export
def mojolearn_result_notice(result: Int, index: Int, category: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    """ABI 11 (THE ONE LIST row 2, audit-p3-f1b): warning `index` of a RESULT, read from its reserved fields "notices" /
    "notice_categories" (core/result_store.mojo `result_notice_at`, lane W2-CORE): *length (first, always) and the text
    by the text buffer protocol, *category its class (1 UserWarning, 2 RuntimeWarning, 3 UndefinedMetricWarning). Past
    the end (or a RESULT with no warning): *category -1, *length 0, return 0 (the adapter's loop end). One read
    (capi/result_c.mojo `result_c_notice`)."""
    return result_c_notice(result, index, category, buf, cap, length)


#| /* THE KEY A PATH SEGMENT ENCODES (THE KEY SEGMENTS, beside MOJOLEARN_NESTING_MAPPING), decoded by the core for every
#|  * adapter: the `length` bytes at `segment` (one segment of a RESULT field's dotted name, or a SHARED_TABLE key) as
#|  * *kind (MOJOLEARN_VALUE_TEXT, _INT, _FLOAT, _BOOL, _NONE), *integer (an int key's value, a bool key's 1 or 0, else 0)
#|  * and the key's text into buf by the text buffer protocol (*len first, always; buf NULL asks the length; a buffer too
#|  * short for the text and its NUL refused, nothing written to it): a text key its text, an int key its digits, a float
#|  * key Python's repr, a bool key "True" / "False", None "None". The text never exceeds length + 3 bytes, so a buffer of
#|  * length + 4 always holds it; a segment with no '%' that is not all digits is a text key whose text is the segment
#|  * itself (*len == length). kind, integer, len may be NULL. Reads the segment in place, allocates nothing: any thread. */
#| int64_t mojolearn_result_key(const char *segment, int64_t length, int64_t *kind, int64_t *integer, char *buf, int64_t cap,
#|                              int64_t *len);
#|@renamed 6 len out_length
@export
def mojolearn_result_key(segment: Int, length: Int, kind: Int, integer: Int, buf: Int, cap: Int,
                         out_length: Int) abi("C") -> Int:
    """THE KEY A PATH SEGMENT ENCODES, decoded once for every adapter (core/result_keys.mojo; capi/result_c.mojo
    `result_c_key`): its value kind, the integer of an int or bool key, and its text by the text buffer protocol
    (*out_length, the header's `len`; never `out` in Mojo, AGENTS.md part 6). Any thread; no allocation."""
    return result_c_key(segment, length, kind, integer, buf, cap, out_length)


#| /* Free a result; 0 and a result already freed are nothing to free (a freed handle is refused by every read). */
#| int64_t mojolearn_result_free(int64_t result);
@export
def mojolearn_result_free(result: Int) abi("C") -> Int:
    # lane wiring-core (parity-wiring's W6 defect): the folds splitters the result owned go with it, exactly once (the
    # release hands them back once); none for every other result: one empty list
    var owned = result_release_states(result)
    for k in range(len(owned)):  # small-loop(the states one result owns: none or one)
        _free_made(owned[k])
    return CAPI_OK


# ---- THE CORE VERIFY (ABI 12, lane CORE-VERIFY; core/core_verify.mojo): the lanes, a run's report and the coverage
# listing as RESULT handles (read with mojolearn_result_get / _shape / _count / _name: no new reader), and the digest of
# a RESULT (core/member_digest.mojo `result_digest_hex`, the function lanes' digest). What an ABI 11 caller pays:
# nothing (no existing entry reads these).


#| /* The number of lanes (estimator lanes 0 .. e - 1 first, then function lanes); -1 when the package's verify tables
#|  * cannot be read (missing or altered: the words in mojolearn_last_error). */
#| int64_t mojolearn_verify_count(void);
@export
def mojolearn_verify_count() abi("C") -> Int:
    """The number of verify lanes of this library (estimator lanes first, then function lanes); -1, with the refusal's
    words as the last error, when the package's verify tables cannot be read (lane w591: they are run-time data,
    core/verify_data.mojo)."""
    try:
        return verify_lane_count()
    except error:
        _ = _refused(String(error))
        return -1


#| /* Lane `lane`'s name (an estimator's class name, a function's path) by the text buffer protocol (*length first; buf NULL
#|  * asks the length; a short buffer refused, nothing written) and its MOJOLEARN_VERIFY_KIND_* into *kind. A lane outside
#|  * 0 .. count - 1 is refused (return 2). buf, length, kind may be NULL. */
#| int64_t mojolearn_verify_name(int64_t lane, char *buf, int64_t cap, int64_t *length, int64_t *kind);
@export
def mojolearn_verify_name(lane: Int, buf: Int, cap: Int, length: Int, kind: Int) abi("C") -> Int:
    """Lane `lane`'s name (an estimator's class name, a function's path) by the text buffer protocol (*length first;
    buf NULL asks the length; a short buffer refused, nothing written) and its kind (MOJOLEARN_VERIFY_KIND_*) into
    *kind (may be NULL)."""
    try:
        var name = verify_lane_name(lane)
        _put_or_skip(length, name.byte_length())
        _copy_name(name, buf, cap, "the verify test name")
        _put_or_skip(kind, verify_lane_kind(lane))
        return CAPI_OK
    except error:
        return _arguments_as_raised(String(error))


#| /* The lane named `name` into *lane; an unknown name is refused in words (return 1). name, lane may NOT be NULL. */
#| int64_t mojolearn_verify_find(const char *name, int64_t *lane);
@export
def mojolearn_verify_find(name: Int, lane: Int) abi("C") -> Int:
    """The lane named `name` into *lane; an unknown name refused in words (return 1)."""
    if name == 0 or lane == 0:
        return _arguments("mojolearn_verify_find: name and lane must not be NULL")
    try:
        _put(lane, verify_lane_find(_c_text(name)))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* RUN THE VERIFY: lane `lane` (MOJOLEARN_VERIFY_ALL: every lane) with `flags` 0, MOJOLEARN_VERIFY_FLAG_TAMPER or
#|  * MOJOLEARN_VERIFY_FLAG_TAMPER_ANSWER. The
#|  * report into *result, a RESULT handle (free it with mojolearn_result_free), ONE ROW PER LANE RUN, in lane order:
#|  *   "lane"      TEXT   the lane's name
#|  *   "kind"      int64  MOJOLEARN_VERIFY_KIND_*
#|  *   "outcome"   int64  MOJOLEARN_VERIFY_OUTCOME_*: MATCHED (the reference), DIFFERS (a FAIL), OWED (no reference yet),
#|  *                      REFUSED (the lane did not reach a digest: a FAIL, its words in "text"), NOT_ON_COLUMN (kernels on
#|  *                      a GPU column only, and this is the CPU)
#|  *   "digest"    TEXT   the digest the lane got ("" none)
#|  *   "expected"  TEXT   the reference ("" OWED; under a tamper with no reference, this run's untampered digest)
#|  *   "text"      TEXT   the refusal's or the note's words ("" none)
#|  *   "ns"        int64  the lane's wall time in nanoseconds
#|  *   "answer"    int64  MOJOLEARN_VERIFY_ANSWER_*: the same fit's outputs against the lane's stated expectations
#|  *   "answer_text" TEXT the first expectation that does not hold ("" none)
#|  * A lane's own refusal is its row (return 0); the run is refused (return 1) for a fast library, a verify table of another
#|  * schema than the library's, a lane outside 0 .. count - 1 or another flag. result may NOT be NULL. */
#| int64_t mojolearn_verify_run(int64_t lane, int64_t flags, int64_t *result);
@export
def mojolearn_verify_run(lane: Int, flags: Int, result: Int) abi("C") -> Int:
    """THE VERIFY: lane `lane` (MOJOLEARN_VERIFY_ALL: every lane, the independent lanes over the host's cores) with
    `flags` 0, MOJOLEARN_VERIFY_FLAG_TAMPER or MOJOLEARN_VERIFY_FLAG_TAMPER_ANSWER; the report into *result, a RESULT
    handle (free it with mojolearn_result_free), one row per lane run: "lane" (TEXT), "kind", "outcome"
    (MOJOLEARN_VERIFY_OUTCOME_*), "digest", "expected", "text" (TEXT), "ns", "answer" (MOJOLEARN_VERIFY_ANSWER_*: the
    same fit's outputs against the lane's stated expectations), "answer_text" (TEXT). A lane's own refusal is its row's
    outcome REFUSED with its words (return 0);
    the run itself is refused (return 1) for a fast library, a table of another schema, an unknown lane or flag."""
    if result == 0:
        return _arguments("mojolearn_verify_run: result must not be NULL")
    # (audit w704a) a Metal library that cannot run on this Mac verifies nothing: its own column is what verify answers
    # for, so the run is refused with the reason, never made on the CPU library in its name
    var metal = column_metal_device_refusal(DEVICE_GPU, MEMBER_ROUTE_MODE)
    if metal.byte_length() > 0:
        return _refused(metal^)
    # the once-per-process setup before any device context (core/process_setup.mojo), for a caller that made no
    # handshake: once per verify run (one slot lookup and one load after the first; nothing off the AMD library)
    process_setup()
    try:
        # the process lock (lane lock-core's rule): the whole run on the calling thread (its function lanes re-take it
        # there, one level each; its GIL_FREE pool lanes take nothing)
        with ProcessLockScope(process_lock_at()):
            _publish_verify_commands()  # lane wire6: its function lanes plan the late-bound verify table too
            verify_publish_c_entries()  # the C entries its lanes call (a caller that made no handshake)
            _put(result, verify_run_report(lane, flags))
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* THE COVERAGE LISTING into *result, a RESULT handle: one row per estimator and per function of the manifest:
#|  * "name" (TEXT), "kind" (MOJOLEARN_VERIFY_KIND_*), "lane", "fixture", "digest", "reference" (int64 1 / 0: it has a verify
#|  * lane, a conformance fixture or succeeding case, a defined digest, a recorded reference) and "why" (TEXT: why it has no
#|  * lane; "" when it has one). result may NOT be NULL. */
#| int64_t mojolearn_verify_coverage(int64_t *result);
@export
def mojolearn_verify_coverage(result: Int) abi("C") -> Int:
    """THE COVERAGE LISTING into *result, a RESULT handle: one row per estimator and function of the manifest, its
    fields "name" (TEXT), "kind", "lane", "fixture", "digest", "reference" (int64 0 / 1) and "why" (TEXT: why it has
    no lane, "" when it has one)."""
    if result == 0:
        return _arguments("mojolearn_verify_coverage: result must not be NULL")
    try:
        with ProcessLockScope(process_lock_at()):  # the process lock: the whole listing (lane lock-core's rule)
            _put(result, verify_coverage_report())
        return CAPI_OK
    except error:
        return _refused(String(error))


@export
def mojolearn_verify_multi_gpu(out_path: Int, mode: Int) abi("C") -> Int:
    """INTERNAL (lanes mgpu-evidence, w507; not in mojolearn_core.h, the manifest or any adapter): one role of the
    one-time cross-vendor test (core/multi_gpu_evidence.mojo), its document written to the NUL-ended path `out_path`;
    `mode` the NUL-ended role words ("coordinator ...", "worker ...", "reference ...", "compare ..."). 0 when the
    document was written (PASS or FAIL: read it), 1 refused (words in mojolearn_core_last_error). Only the test's
    program tests/native/cross_vendor_once.mojo calls it (tools/ops/cross_vendor_once.sh starts it once per role)."""
    if out_path == 0:
        return _arguments("mojolearn_verify_multi_gpu: out_path must not be NULL")
    # as mojolearn_verify_run: its one caller makes no handshake, and each role is a process of its own; once per call
    process_setup()
    try:
        _publish_verify_commands()  # as mojolearn_verify_run: the verify table's late-bound rows
        verify_publish_c_entries()  # and the C entries its lanes call
        var words = _c_text(mode)  # "" for NULL
        if words.byte_length() == 0:
            return _arguments("mojolearn_verify_multi_gpu: mode names no role (coordinator, worker, reference, compare)")
        _ = seam_multi_gpu_evidence_role(_c_text(out_path), words)
        return CAPI_OK
    except error:
        return _refused(String(error))


#| /* ABI 12: THE DIGEST OF A RESULT (core/member_digest.mojo `result_digest_hex`): 64 lowercase hex digits over the RESULT's
#|  * fields in name order (byte order; the notice fields "notices" / "notice_categories" excepted), each its dtype word, its
#|  * extents and its bytes, under `name` (the function's path: "metrics.r2_score"), by the format of the fitted digest
#|  * (mojolearn_member_digest), into buf by the text buffer protocol (*length first; buf NULL asks the length; a short buffer
#|  * refused, nothing written). The core verify's function lanes take the same digest, with the call's visible SCALAR
#|  * outputs (handed back in `values`, not kept) as rank-0 float64 fields beside the RESULT's: for a function whose outputs
#|  * are all arrays, or whose result is a result object (its scalars are RESULT fields), the two are one digest. name may
#|  * NOT be NULL; length may be NULL. A read: any thread. */
#| int64_t mojolearn_result_digest(int64_t result, const char *name, char *buf, int64_t cap, int64_t *length);
@export
def mojolearn_result_digest(result: Int, name: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    """THE DIGEST OF A RESULT (core/member_digest.mojo `result_digest_hex`): 64 lowercase hex digits over its fields in
    name order (the notice fields excepted) under `name` (the function's path: the verify's function lanes hash under
    it), into buf by the text buffer protocol (*length first; buf NULL asks the length). A verify function lane also
    hashes the call's visible SCALAR outputs (handed back in `values`, not kept in the RESULT), so its digest equals
    this one for a function whose outputs are all arrays or whose result is a result object (its scalars are RESULT
    fields)."""
    if name == 0:
        return _arguments("mojolearn_result_digest: name must not be NULL")
    try:
        var kept = result_at(result)
        for i in range(len(kept[].arrays)):  # small-loop(the fields of one result, once per digest)
            # lane w683: a device field's data is its header (device address words), never its elements: refused
            if kept[].arrays[i].on_device():
                raise Error("TypeError: mojolearn_result_digest: result field '" + kept[].arrays[i].name + "' lives "
                    + "on the device; the digest is over host fields (run on host arrays, or digest the device "
                    + "output after its owner copied it to the host)")
        var digest = result_digest_hex(_c_text(name), kept[].arrays)
        _put_or_skip(length, digest.byte_length())
        _copy_name(digest, buf, cap, "the digest")
        return CAPI_OK
    except error:
        return _refused(String(error))


# ---- lane thin7-core (wave 6, appended): entries the adapters' last decisions moved into the core

# (lane core8: this section's imports are in the import block at the top; `_Thin7LockScope` was an alias of
# ProcessLockScope, now named as itself)

#: the forwarded-entry slot of mojolearn_estimator_set_attribute (core/column_forward.mojo COLUMN_FORWARD_SLOTS 64:
#: the C root numbers its own from 0 upward; this lane's appended entries count down from the last slot)
comptime _FW_SET_ATTRIBUTE = 63


#| /* ASSIGN A FITTED ATTRIBUTE: `rows` x `cols` dense values of `dtype` (MOJOLEARN_DTYPE_F32 / _F64 / _I32 / _I64, row-major,
#|  * or-ed with MOJOLEARN_LAYOUT_COLUMN_MAJOR for column-major) at `src`, or `src` a mojolearn_strided descriptor with
#|  * MOJOLEARN_LAYOUT_STRIDED in `dtype` (rows, cols then read from it); the attribute's current shape, into the fitted
#|  * `state` (IncrementalPCA.components_, KernelPCA.eigenvectors_: the next call uses them). Only an attribute the
#|  * manifest marks "assignable"; any other is refused in AttributeError's words, a shape in ValueError's, a dtype in
#|  * TypeError's. The values are converted once and copied (src is not kept). estimator, attribute and src may NOT be
#|  * NULL. */
#| int64_t mojolearn_estimator_set_attribute(const char *estimator, int64_t state, const char *attribute, const void *src,
#|                                           int64_t rows, int64_t cols, int64_t dtype);
@export
def mojolearn_estimator_set_attribute(estimator: Int, state: Int, attribute: Int, src: Int, rows: Int, cols: Int,
                                      dtype: Int) abi("C") -> Int:
    """ASSIGN A FITTED ATTRIBUTE (lane thin7-core, item 2; the old package's IncrementalPCA.components_ /
    KernelPCA.eigenvectors_ assigned and used by the next call): `rows` x `cols` dense row-major MOJOLEARN_DTYPE_F32 or
    _F64 values at `src`, the attribute's current shape, into fitted `state`. Only an attribute the schema declares
    assignable (core/member_schema_run.mojo `schema_attribute_assign`); any other is refused in Python's AttributeError
    words, a wrong shape in ValueError's, a dtype in TypeError's. The values are copied: src is not kept. Under the
    process lock as every call naming a state of a kind without MOJOLEARN_GIL_FREE (core/process_lock.mojo). Once per
    assignment."""
    if attribute == 0 or src == 0:
        return _arguments("mojolearn_estimator_set_attribute: attribute and src must not be NULL")
    if state == 0:
        return _arguments("mojolearn_estimator_set_attribute: state is 0 (a fitted state)")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var which = _attribute_index(e, attribute)
        var entry = _entry(e.family, state)
        if column_forward_owned(entry[].library):  # a CPU state's (one compare), as every attribute entry
            # (lane core-audit2: forwarded to the state's OWN library, as every state entry: an identical-library
            # state of a fast GPU library went to the CPU column's library)
            return column_call7(_fwd(_FW_SET_ATTRIBUTE, "mojolearn_estimator_set_attribute", entry[].library), estimator, state,
                                attribute, src, rows, cols, dtype)
        with ProcessLockScope(entry[].process_lock, entry[].record.mask, entry[].state_lock):
            if (dtype & ADMIT_LAYOUT_STRIDED) != 0:
                # a strided descriptor (any layout, any real dtype, as every array argument): admitted once by the core
                # (core/admission_array.mojo), then assigned from its dense view; rows / cols come from the descriptor
                var held = List[UInt64]()
                var a = admission_array(src, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1_OR_2, e.attributes[which].name,
                                        False, True, held)
                schema_attribute_assign(entry[].plan, entry[].record, entry[].state, e, which, a.address,
                                        a.rows if a.rank == 2 else 1, a.cols if a.rank == 2 else a.rows, a.dtype)
                _ = len(held)  # read through a.address above
            else:
                schema_attribute_assign(entry[].plan, entry[].record, entry[].state, e, which, src, rows, cols, dtype)
            # lane w15-audit (w14-core item 4): the fitted content changed: a copy keyed by the fit epoch (a device copy,
            # parallel/parallel_drive.mojo; a held index's hash) is never reused, and a model file kept between a save's
            # sizing and copy is of the old values. One add and one list reset per assignment
            entry[].record.fit_epoch += 1
            entry[].record.save_bytes = List[UInt8]()
        return CAPI_OK
    except error:
        return _refused(String(error))


#: the forwarded-entry slot of mojolearn_estimator_attribute_item_shaped (counting down: see _FW_SET_ATTRIBUTE)
comptime _FW_ATTRIBUTE_ITEM_SHAPED = 62

comptime _Thin7C12 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int


def _thin7_column_call12(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int,
                         a8: Int, a9: Int, a10: Int, a11: Int) -> Int:
    """A forwarded entry of twelve words (core/column_forward.mojo's `column_call11` form; that file has none of twelve
    and is not this lane's)."""
    var word = address
    var callee = Pointer(to=word).unsafe_bitcast[_Thin7C12]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11)


#| /* mojolearn_estimator_attribute_item with the item's PRESENTED SHAPE, decided by the core for every language: *rank -1
#|  * None (*dtype MOJOLEARN_DTYPE_NONE, nothing copied), 0 one integer, else its extents in extents[0 .. 7] (the rest 0):
#|  * the shape the manifest's "item_shapes_from" list holds for this item (a CNN's weights), else [cols] for a single-row
#|  * item and [rows, cols] otherwise (a TEXT item's NUL-ended values as stored). The elements are copied row-major, or
#|  * with MOJOLEARN_LAYOUT_COLUMN_MAJOR in dst_dtype in the column-major order of those extents, at any rank. Every
#|  * other argument as mojolearn_estimator_attribute_item; rank and extents (8 int64) may NOT be NULL. */
#| int64_t mojolearn_estimator_attribute_item_shaped(const char *estimator, int64_t state, const char *attribute,
#|                                                   int64_t item, void *dst, int64_t dst_bytes, int64_t dst_dtype,
#|                                                   int64_t *rows, int64_t *cols, int64_t *dtype, int64_t *rank,
#|                                                   int64_t *extents);
@export
def mojolearn_estimator_attribute_item_shaped(estimator: Int, state: Int, attribute: Int, item: Int, dst: Int,
                                              dst_bytes: Int, dst_dtype: Int, rows: Int, cols: Int, dtype: Int,
                                              rank: Int, extents: Int) abi("C") -> Int:
    """mojolearn_estimator_attribute_item with the item's PRESENTED SHAPE (lane thin7-core, item 1: was each language's
    "a one-row item is a vector" rule, python_capi `_read_item` / Lean `ml_attribute_value`, and Python's reshape of a
    CNN's weights() by weight_shapes_): *rank -1 None, 0 one integer, else its extents into extents[0 .. 7] (the rest
    0): the shape the schema's "item_shapes_from" list holds for this item, else [cols] for a single-row item and
    [rows, cols] otherwise (core/member_schema_run.mojo `schema_attribute_item_shape`). The elements are copied
    row-major as attribute_item copies them. The same one call; rank and extents may NOT be NULL."""
    if rank == 0 or extents == 0:
        return _arguments("mojolearn_estimator_attribute_item_shaped: rank and extents must not be NULL")
    if rows == 0 or cols == 0 or dtype == 0 or attribute == 0:
        return _arguments("mojolearn_estimator_attribute_item_shaped: attribute, rows, cols and dtype must not be NULL")
    if state == 0:
        return _arguments("mojolearn_estimator_attribute_item_shaped: state is 0 (a fitted state)")
    try:
        ref e = schema_estimator_ref(_estimator_index(estimator))[]
        var which = _attribute_index(e, attribute)
        var entry = _entry_read(e, state)
        if column_forward_owned(entry[].library):  # a CPU state's (one compare), as attribute_item
            return _thin7_column_call12(_fwd(_FW_ATTRIBUTE_ITEM_SHAPED, "mojolearn_estimator_attribute_item_shaped",
                                             entry[].library),  # (lane core-audit2: the state's own library)
                                 estimator, state, attribute, item, dst, dst_bytes, dst_dtype, rows, cols, dtype, rank,
                                 extents)
        with ProcessLockScope(entry[].process_lock, entry[].record.mask, entry[].state_lock):
            var attr = schema_attribute_item(entry[].plan, entry[].record, entry[].state, e, which, item)
            var shape = schema_attribute_item_shape(entry[].plan, entry[].record, entry[].state, e, which, item, attr)
            _put(rows, attr.rows)
            _put(cols, attr.cols)
            _put(dtype, CAPI_DTYPE_NONE if attr.none else schema_attribute_read_dtype(
                attr, e.attributes[which].ragged_block >= 0))
            _put(rank, shape[0])
            var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=extents)
            for a in range(8):  # small-loop(the eight extent words)
                out[unsafe_offset=a] = Int64(shape[1 + a]) if 1 + a < len(shape) else Int64(0)
            if dst != 0 and not attr.none:
                if (shape[0] > 2 and dst_dtype >= 0 and (dst_dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0
                        and not attr.text and not attr.held):
                    # lane w711: an item of rank above 2 (a CNN's weights) in the column-major order of ITS extents, as
                    # a whole attribute of such a rank is read (was: its flat rows x cols view, column-major)
                    _copy_column_major_nd(attr, shape, dst, dst_bytes, dst_dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1),
                                          e.name + "." + e.attributes[which].name)
                else:
                    schema_attribute_copy(attr, dst, dst_bytes, dst_dtype)
                _item_add_base(entry, e, which, attr, dst, dst_dtype)
        return CAPI_OK
    except error:
        return _refused(String(error))


#: the forwarded-entry slot of mojolearn_estimator_get_param_shape (counting down: see _FW_SET_ATTRIBUTE)
comptime _FW_GET_PARAM_SHAPE = 61


#| /* THE SHAPE OF get_params()[key], decided by the core for every language: *rank 0 a scalar / text / estimator, 1 a
#|  * numbers / integers / texts value or a vector array (extents[0] its count), 2 a matrix array (extents[0..1] rows, cols;
#|  * its elements row-major as mojolearn_estimator_get_param_items gives them); *container 1 a tuple, 2 a list for a
#|  * sequence value (the parameter's stated type), 0 otherwise. extents holds 2 int64; no pointer may be NULL. */
#| int64_t mojolearn_estimator_get_param_shape(int64_t state, const char *key, int64_t *rank, int64_t *extents,
#|                                             int64_t *container);
@export
def mojolearn_estimator_get_param_shape(state: Int, key: Int, rank: Int, extents: Int,
                                        container: Int) abi("C") -> Int:
    """THE SHAPE OF get_params()[key] (lane thin7-core, item 1 (h); was Julia's and R's reshape of an array parameter
    from the value they had given and Julia's tuple-vs-list by the manifest type): *rank 0 for a scalar / text /
    estimator, 1 for a numbers / integers / texts value or a vector ARRAY (extents[0] its count), 2 for a matrix ARRAY
    (extents [rows, cols], its elements row-major as mojolearn_estimator_get_param_items gives them); *container 1 a
    tuple, 2 a list for a numbers value (the param's stated value type), else 0. extents holds 2 int64. Once per read;
    every pointer may NOT be NULL."""
    if state == 0 or key == 0 or rank == 0 or extents == 0 or container == 0:
        return _arguments("mojolearn_estimator_get_param_shape: state, key, rank, extents and container must not be "
            + "0 / NULL")
    try:
        var entry = _entry_here(state, "mojolearn_estimator_get_param_shape")
        if column_forward_owned(entry[].library):  # a CPU state's (one compare), as get_param
            return column_call5(_fwd(_FW_GET_PARAM_SHAPE, "mojolearn_estimator_get_param_shape", entry[].library), state, key, rank,
                                extents, container)
        with ProcessLockScope(entry[].process_lock, entry[].record.mask, entry[].state_lock):
            var value = _param_value(entry, key)
            var n = lent_len(value)
            var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=extents)
            out[unsafe_offset=0] = 0
            out[unsafe_offset=1] = 0
            var r = 0
            var holder = 0
            if value.kind == SCHEMA_VALUE_ARRAY and value.cols > 0:
                r = 2
                out[unsafe_offset=0] = Int64(n // value.cols)
                out[unsafe_offset=1] = Int64(value.cols)
            elif value.kind != SCHEMA_VALUE_DICT and (len(value.texts) > 0 or len(value.exact) > 0
                                                       or value.kind == SCHEMA_VALUE_ARRAY or n > 0):
                r = 1
                out[unsafe_offset=0] = Int64(len(value.texts) if len(value.texts) > 0 else (
                    len(value.exact) if len(value.exact) > 0 else n))
                holder = 2
                if entry[].record.named():
                    var wanted = _c_text(key)
                    ref e = schema_estimator_ref(entry[].record.index)[]
                    for j in range(len(e.params)):  # small-loop(the estimator's params, once per read)
                        if e.params[j].name == wanted and e.params[j].numbers_tuple:
                            holder = 1
                if value.kind == SCHEMA_VALUE_ARRAY:
                    holder = 0  # (an array is an array, not a sequence)
            _put(rank, r)
            _put(container, holder)
        return CAPI_OK
    except error:
        return _refused(String(error))


#: the forwarded-entry slot of mojolearn_estimator_get_param_tree (counting down: see _FW_SET_ATTRIBUTE; lane core8)
comptime _FW_GET_PARAM_TREE = 60


def _dict_as_tree(value: SchemaValue) -> SchemaValue:
    """Lane core9 (thin8-g3 FOR core9 2): a DICT value (text keys, or numeric keys as the first n numbers; each value a
    number or, where the DICT carries value texts, a TEXT) in the TREE node form mojolearn_estimator_get_param_tree
    answers: a TREE_DICT node of n entries, each a key node (TEXT, or an INT for a whole numeric key, else FLOAT) then
    its value node (TEXT for a value given as text, else FLOAT). Once per read; nodes 1 + 2n."""
    var v = lent_owned(value)
    var text_keys = len(v.keys) > 0
    var n = len(v.keys) if text_keys else len(v.numbers) // 2
    var off = 0 if text_keys else n  # where the values start in `numbers`
    var texted = len(v.texts) == n
    var exact = List[Int64](capacity=2 * (1 + 2 * n))
    var numbers = List[Float64](capacity=1 + 2 * n)
    var texts = List[String](capacity=1 + 2 * n)
    exact.append(Int64(TREE_DICT | (n << 8)))
    exact.append(Int64(0))
    numbers.append(0.0)
    texts.append(String(""))
    for k in range(n):  # small-loop(the dict's entries, once per read)
        if text_keys:
            exact.append(Int64(SCHEMA_VALUE_TEXT))
            exact.append(Int64(0))
            numbers.append(0.0)
            texts.append(v.keys[k].copy())
        else:
            var key_number = v.numbers[k]
            var whole = (key_number == key_number and abs(key_number) < 9.0e18
                         and Float64(Int64(key_number)) == key_number)
            exact.append(Int64(SCHEMA_VALUE_INT if whole else SCHEMA_VALUE_FLOAT))
            exact.append(Int64(key_number) if whole else Int64(0))
            numbers.append(key_number)
            texts.append(String(""))
        if texted and v.texts[k].byte_length() > 0:
            exact.append(Int64(SCHEMA_VALUE_TEXT))
            exact.append(Int64(0))
            numbers.append(0.0)
            texts.append(v.texts[k].copy())
        else:
            exact.append(Int64(SCHEMA_VALUE_FLOAT))
            exact.append(Int64(0))
            numbers.append(v.numbers[off + k] if off + k < len(v.numbers) else 0.0)
            texts.append(String(""))
    var tree = SchemaValue(CAPI_VALUE_TREE, numbers^, 0, List[String]())
    tree.exact = exact^
    tree.texts = texts^
    return tree^


#| /* get_params()[key] OF A NESTED VALUE (a param_grid, param groups: anything given as MOJOLEARN_VALUE_TREE; its
#|  * mojolearn_estimator_get_param kind is MOJOLEARN_VALUE_TREE), whole, in the TREE form a caller sends: *n_nodes n,
#|  * words[0 .. 2n) the node words, doubles[0 .. n) the node numbers, the n NUL-ended texts back to back into texts_buf
#|  * (*texts_length their bytes, NULs counted). words, doubles and texts_buf may be NULL to size first; a texts_buf
#|  * shorter than the texts is refused and nothing is written into it. A DICT value (lane core9) is answered in the same
#|  * form: a MOJOLEARN_TREE_DICT node of its entries, each a key node (TEXT; a whole numeric key an INT, else FLOAT) then
#|  * its value node (TEXT for a value given as text, else FLOAT), so no adapter tells a text value from a number by NaN.
#|  * Any other value is refused in words. */
#| int64_t mojolearn_estimator_get_param_tree(int64_t state, const char *key, int64_t *n_nodes, int64_t *words,
#|                                            double *doubles, char *texts_buf, int64_t texts_cap,
#|                                            int64_t *texts_length);
@export
def mojolearn_estimator_get_param_tree(state: Int, key: Int, n_nodes: Int, words: Int, doubles: Int, texts_buf: Int,
                                       texts_cap: Int, texts_length: Int) abi("C") -> Int:
    """get_params()[key] OF A NESTED VALUE (lane core8, thin6-g2 FOR 6 / capi-root2 g2 #6: a param_grid, param groups,
    any value given as a TREE), answered whole in the TREE form the caller sends one in (capi/mojolearn_core.h
    MOJOLEARN_VALUE_TREE): *n_nodes its node count n; words[0 .. 2n) its node words, doubles[0 .. n) its numbers, the n
    NUL-ended texts back to back into texts_buf, *texts_length their bytes (NULs counted). Every buffer may be NULL to
    size first (n and the text bytes are written); a buffer given is filled whole (words holds 2n int64, doubles n,
    texts_buf texts_cap bytes: a short one refused, nothing written into it). A value that is not a TREE refused in
    words (read it with mojolearn_estimator_get_param). An untyped FLOAT leaf answers its resolved kind's word as sent.
    Once per read."""
    if state == 0 or key == 0 or n_nodes == 0 or texts_length == 0:
        return _arguments("mojolearn_estimator_get_param_tree: state, key, n_nodes and texts_length must not be 0 / NULL")
    try:
        var entry = _entry_here(state, "mojolearn_estimator_get_param_tree")
        if column_forward_owned(entry[].library):  # a CPU state's (one compare), as get_param
            return column_call8(_fwd(_FW_GET_PARAM_TREE, "mojolearn_estimator_get_param_tree", entry[].library), state,
                                key, n_nodes, words, doubles, texts_buf, texts_cap, texts_length)
        with ProcessLockScope(entry[].process_lock, entry[].record.mask, entry[].state_lock):
            var value = _param_value(entry, key)
            if value.kind == SCHEMA_VALUE_DICT:
                value = _dict_as_tree(value)  # lane core9 (thin8-g3 FOR core9 2): its entries' kinds, no NaN guessing
            if value.kind != CAPI_VALUE_TREE:
                raise Error("TypeError: mojolearn_estimator_get_param_tree: get_params()['" + _c_text(key)
                    + "'] is not a nested value (kind " + String(_wire_kind(value))
                    + "): read it with mojolearn_estimator_get_param")
            var n = len(value.numbers)
            # (every node text but a BYTES node's raw bytes was made valid UTF-8 when the TREE entered the core:
            # core/text_utf8.mojo; nothing is scanned here)
            var bytes = 0
            for k in range(len(value.texts)):  # small-loop(the value's nodes, once per read)
                bytes += value.texts[k].byte_length() + 1
            _put(n_nodes, n)
            _put(texts_length, bytes)
            if texts_buf != 0 and texts_cap < bytes:
                raise Error("ValueError: mojolearn_estimator_get_param_tree: texts_cap " + String(texts_cap)
                    + " is short of the " + String(bytes) + " text bytes")
            if words != 0:
                var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=words)
                for k in range(len(value.exact)):  # small-loop(the node words)
                    w[unsafe_offset=k] = value.exact[k]
                    if k % 2 == 1 and value.exact[k] == UNTYPED_MARK:
                        w[unsafe_offset=k] = 0  # (the core's untyped mark is no word of the wire form)
            if doubles != 0:
                var d = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=doubles)
                for k in range(n):  # small-loop(the node numbers)
                    d[unsafe_offset=k] = nan_canon_value_f64(value.numbers[k])  # published: the one NaN word (one compare)
            if texts_buf != 0:
                var t = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=texts_buf)
                var at = 0
                for k in range(len(value.texts)):  # small-loop(the node texts)
                    var src = value.texts[k].as_bytes()
                    for b in range(len(src)):  # small-loop(one node's text)
                        t[unsafe_offset=at + b] = src[b]
                    at += len(src)
                    t[unsafe_offset=at] = 0
                    at += 1
        return CAPI_OK
    except error:
        return _refused(String(error))


# lane capi-root2 (item 2, layering rule a): the check body is reached through ITS ROUTE ROW (the function table
# "mojolearn.check.v1", recipe/function_rows_misc_b.mojo, dispatched by core/function_route_rows.mojo as every
# function's), never by importing recipe/ (a family module) into the C root. The request words are the check entry's
# (recipe/check_entry.mojo THE REQUEST), restated here as numbers because that module is not imported.
# (lane core8: the three imports of this section are in the import block at the top)

#: CausalLM's "check" method (core/schema/lm_causal.json query 15; transformer/causal_member.mojo LM_M_CHECK)
comptime CAUSAL_CHECK_QUERY = 15
#: Sequential's "check" method (core/schema/nn_sequential.json, op TRANSFORM query 127; lane nn-gaps item 2)
comptime SEQUENTIAL_CHECK_QUERY = 127
#: the check function's entry table and its request (recipe/check_entry.mojo CHECK_ABI, CHECK_OP_CHECK,
#: CHECK_ADDRESSES, CHECK_INTS, CHECK_NONE) and the bound of its one output (core/schema/functions/check.json "bound")
comptime _CHECK_TABLE = "mojolearn.check.v1"
comptime _CHECK_OP = 0
comptime _CHECK_ADDRESSES = 5
comptime _CHECK_INTS = 11
comptime _CHECK_NONE = -9223372036854775808
comptime _CHECK_BOUND = 65536


def _causal_check_call(state: Int, n_keywords: Int, keywords: Int, kinds: Int, numbers: Int, integers: Int,
                       texts: Int, tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int,
                       shapes: Int, array_dtypes: Int, result: Int, cls: String, rank_max: Int) -> Int:
    """CAUSALLM.CHECK (lane thin7-core, item 3; gaps-core FOR 4): `CausalLM.check(ids, *, method=None)` is the core
    check of THIS state (the old package's causal_lm.py `check`: mojolearn.check(self, ids, method=method)): its
    request laid out as recipe/check_model_entry.mojo lays it out over a loaded state (ids as X, the method text, the
    state's handle) and the ONE check body run (recipe/check_entry.mojo `check_state_text`); the answer is the method's
    "value" output, ONE JSON text in a RESULT. The C root is the one place that imports both the check and the member
    table without a module cycle (the host door is imported by the check). Called by `_call_named_body` for a
    LM_CAUSAL state's query 15 (`cls` "CausalLM", ids of rank 1 or 2) and a NN_SEQUENTIAL state's query 127 (lane
    core8, nn-gaps: `cls` "Sequential", X of rank 1 .. 8: rows its first extent, columns the product of the rest, the
    check's X rank word min(rank, 2)); once per check, never on another call."""
    var what = cls + ".check"
    var x_name = String("ids") if rank_max == 2 else String("X")
    if result == 0:
        return _arguments(what + ": its answer is a RESULT (result must not be NULL)")
    if n_arrays != 1 or arrays == 0 or ranks == 0 or shapes == 0 or array_dtypes == 0:
        return _arguments(what + ": takes one array, " + x_name + " (rank 1 .. " + String(rank_max) + "), got "
            + String(n_arrays) + " arrays")
    var order: List[String] = ["method"]
    var named = _c_named(n_keywords, keywords, kinds, numbers, integers, texts, tuples, handles, False, order,
                         what)
    if named.refusal.byte_length() > 0:
        return _named_refusal(named)
    try:
        var method = String("")
        var given_method = False
        for i in range(len(named.keys)):  # small-loop(the call's keywords: method)
            if named.keys[i] != "method":
                raise Error("TypeError: " + what + "() got an unexpected keyword argument '" + named.keys[i] + "'")
            if named.values[i].kind == SCHEMA_VALUE_TEXT:
                method = named.values[i].text.copy()
                given_method = True
            elif named.values[i].kind != SCHEMA_VALUE_NONE:
                raise Error("TypeError: " + what + ": method must be a str or None")
        var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ranks)[unsafe_offset=0])
        var extents = Int(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=shapes)[unsafe_offset=0])
        var ext = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=extents)
        if rank < 1 or rank > rank_max or extents == 0:
            raise Error("ValueError: " + what + ": " + x_name + " is rank 1 .. " + String(rank_max) + ", got rank "
                + String(rank))
        var x_cols = 1
        for a in range(1, rank):  # small-loop(X's extents past the first: at most 7)
            x_cols *= Int(ext[unsafe_offset=a])
        var route = _check_route_of(String(_CHECK_TABLE))  # the route row (once per check: a few compares)
        if not route.served:
            raise Error(route.refusal)
        var bytes = List[UInt8](length=_CHECK_BOUND, fill=0)  # the answer's bytes (the entry writes them here)
        var words_a = List[Int](length=_CHECK_ADDRESSES, fill=0)
        var words_q = List[Int](length=_CHECK_INTS, fill=0)
        words_a[0] = Int(bytes.unsafe_ptr())
        words_a[1] = Int(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)[unsafe_offset=0])
        words_a[2] = Int(method.unsafe_ptr()) if given_method else 0
        words_q[0] = _CHECK_BOUND
        words_q[1] = Int(ext[unsafe_offset=0])
        words_q[2] = x_cols
        words_q[3] = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=array_dtypes)[unsafe_offset=0])
        words_q[4] = min(rank, 2)
        words_q[5] = method.byte_length()
        words_q[7] = state
        words_q[9] = _CHECK_NONE
        var floats = List[Float64]()
        var n = _check_entry_call(route.entry, _CHECK_OP, words_a, words_q, floats)  # the answer's length
        _ = len(words_a)  # read through their addresses by the check above
        _ = len(words_q)
        _ = method.byte_length()  # its bytes lent through words_a[2]
        bytes.resize(n, UInt8(0))  # the answer's bytes, its length (the entry refused an answer over the bound)
        var fields = List[ResultArray]()
        fields.append(_thin7_text_value(ResultArray(String("value"), MEMBER_U8, 1, n, 0, bytes^)))
        _put(result, result_mint(-1, fields^))
        return CAPI_OK
    except error:
        return _refused(String(error))
