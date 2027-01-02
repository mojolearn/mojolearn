# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE VERIFY'S LANE RUN (sub-lane split-verify, 2026-12-08: moved unchanged out of core/core_verify.mojo, which
keeps the front: the lane index, the runner, the comparison's report and the documents). This module runs ONE lane on
this library's column: its construction, fit, calls and digest. Lane verify-parts (2026-12-09): it is compiled into the
FRONT (core/core_verify.mojo `_ask` calls `verify_run_lane`), and the lane is decoded from its table's row, which
since lane w591 (2026-12-21) is run-time data (core/verify_data.mojo; was compiled into the unit owning the table and
asked through SPLIT_OP_VERIFY); before, every unit compiled this module and its hubs (about 1,300 modules). The
module note of core/core_verify.mojo is the verify's whole description; what a lane does is below (unchanged).

ONE LANE per served estimator (its conformance case: capi/tests/conformance.d, the schema's tiny fixture, a few
rows) and one per public function with a conformance case whose outputs have a digest (its first succeeding case of
the same file's function records). The lanes, their inputs and their RECORDED REFERENCES are the generated table
core/verify_table.mojo (tools/ops/gen_verify_table.py; references in core/verify_references.json, recorded from a
run's report by `gen_verify_table.py --record`, never from a failing column).

A lane runs on THIS library's column, EVERY STEP THROUGH THE EXPORTED C FUNCTIONS, as a caller makes it (below,
THROUGH THE C FUNCTIONS):
  estimator  made by name with its construct values (mojolearn_estimator_new_named) and fitted on its fixture
             (mojolearn_member_fit; the fixture handed to the fit exactly as capi/tests/capi_smoke.c `case_fit_of` /
             `case_fit_call` hand it: the conformance case is the one specification of both), its digest read
             through mojolearn_member_digest (no second hash here), the state freed (mojolearn_member_free)
  function   called with its case's named values and arrays (mojolearn_function_call), every visible output kept, the
             RESULT's digest the one mojolearn_result_digest answers (core/member_digest.mojo `result_digest_hex`,
             over the RESULT's fields and the call's visible scalars), the RESULT freed (mojolearn_result_free)
  (lane VERIFY-COVER) a lane may also make other states first and hand them over by handle (a meta-estimator's
             nested estimators, a search's base estimator and splitter, a specification given to the estimator that
             reads it: a GP kernel to GaussianProcessRegressor, a family to GEE, a model and a sampler to MCMC, a
             state-space model to ParticleFilter), each made through the C construction
             (mojolearn_estimator_new_with_handles); give a search its grid (mojolearn_estimator_grid); fit through a
             FIT method of another name (ParticleFilter's filter) or not at all (a splitter, a copula, a random
             stream); and digest the outputs of ONE method call (a splitter's split, a copula's fit_corr_param, a
             meta-estimator's predict_proba) instead of the fitted state: mojolearn_member_call_named with no output
             buffers and a RESULT asked, its RESULT's digest through mojolearn_result_digest under "<class>.<method>"
and its digest is compared with the lane's ONE recorded reference: in `identical` mode the same digest is expected on
every column (CPU, Metal, sm_80, sm_89, gfx942), so a lane has one value, never one per vendor. A lane with no
reference reports OWED, never a pass. A fast library refuses the verify whole (fast promises no identical bits).

IT CAN FAIL: VERIFY_FLAG_TAMPER changes the lane's first input word by one unit in its last place (its raw word + 1;
lane design-choices: the first NORMAL float word, so a flush-to-zero device sees it; a labels-only lane one label to
another valid code, `_tamper_codes`)
and compares the digest with the reference (or, while the reference is OWED, with this run's untampered digest). A
digest that did not move is asked again with another word (the choice in VerifyLane.bump: core/verify_probe.mojo,
core/core_verify.mojo `_choose_again`); a verify that no choice moves reports MATCHED where DIFFERS is expected
(capi/tests/smoke_verify.h runs it).

THE ANSWER (2026-12-14; Andrew: "imagine every vendor returning exactly the same incorrect answer. Your identity
verification could pass"): the same fit that gives a lane's digest also judges its outputs against the expectations its
conformance case states (VerifyLane expect_*: values within a tolerance, a dtype, a text, extents; a refusal's words),
by the rule the C runner replays the same case with (section THE ANSWER, `_answer_check`). The outcome says whether the
bits are the reference's; the answer (VerifyOutcome.answer: NONE, CORRECT, WRONG, UNJUDGED) whether they are right. A
WRONG answer fails the lane whatever its digest. The check reads the fields the digest reads (no second call, no second
download): the digests are the ones they were. VERIFY_FLAG_TAMPER_ANSWER moves a lane's first expectation instead of
an input, so the answer check is shown able to fail too.

THE OLD VERIFY COMMANDS (lane core-verify-commands, 2026-12-07): a run of a SELECTION (`verify_outcomes_selected`,
`verify_select`: lanes by name, by a name prefix, one per family) repeated (a lane whose later run gives another
digest is UNSTABLE), a lane's same-run EQUALITY (VerifyLane.same_as: its digest must be the named lane's), its ORACLE
(2026-12-14: one expectation of THE ANSWER below, VERIFY_EXPECT_LEADING: the digested call's first numeric field
against stated values), THE TAMPER'S CALL
(VerifyCall.tamper) and the tamper's BUMP (VerifyLane.bump, a challenge run's units: 1 .. 255). The old commands' flows
over these runs (evidence documents, compare, commitment, challenge, the profiles of the single-family commands,
conformance bundles) are core/verify_documents.mojo, core/verify_profiles.mojo and core/verify_conformance.mojo, served
by core/verify_commands_entry.mojo. A run of every lane with no flag is the run it was: the same split, the same
digests (a bump of 1 is the old one-ULP tamper).

PARALLEL PLAN. The lanes are independent units (each a few kilobytes of state). Every estimator lane whose kind
answers MEMBER_GIL_FREE runs on the host's worker pool (`host_parallelize`: the worker count is the pool's, the host's
cores; the device lock, taken inside the core's member entries, serializes their device work on a GPU column). A lane
of a kind WITHOUT MEMBER_GIL_FREE, every META lane (its construction runs its nested kinds' NEW on the calling
thread), every lane that makes other states first or gives a grid (lane VERIFY-COVER: its nested constructions run
on the calling thread, as a META's do) and every function lane (no function answers MOJOLEARN_GIL_FREE: capi/mojolearn_core.h THREADS) runs after
the split, one after another on the calling thread: those kinds' host registries are process-wide and untraced, so
the header's one process-wide lock is what the verify keeps for them. Inside a pool task a lane's own host splits run
on its thread (core/host_parallel.mojo, the nested rule); a serial lane's run parallel inside as its family does.

THREADS (the C entries): the verify makes, fits and frees its own states and calls functions: an adapter holds its
process-wide lock for the call, as for any call of a kind without MOJOLEARN_GIL_FREE.

THROUGH THE C FUNCTIONS (lane w110-verify-c-interface, finished by lane w110f, 2026-12-14; Andrew: "verify tests at the
C INTERFACE, in ONE fit per lane"; AGENTS.md "All testing is in verify, at the C interface";
docs/plans/VERIFY_THROUGH_THE_PUBLIC_FUNCTIONS.md). EVERY lane hands its inputs over AS A CALLER DOES and calls THE
EXPORTED C FUNCTIONS every adapter calls (core/verify_c.mojo: the C root publishes their addresses, so the core imports
nothing of capi/; in a split library they are the front's entries, whose calls reach the lane's family through the
front's resolver and seams as a caller's call does). THE VERIFY HAS ONE PATH: there is no core-side lane driver.
  construction   mojolearn_estimator_new_named / _new_with_handles (`_made`: the values as named values, the earlier
                 makes as handles); the family the entry answers is the one every later call names (`_family_of`)
  grid           mojolearn_estimator_grid
  fit            mojolearn_member_fit (`_fit_c`, `_fixture_fit`: X, y, weights, the y role word, X's step count, the
                 fit keywords as named values); a fit whose keyword names a state (a BatchSource), that gives keyword
                 arrays (`_fixture_fit_block`) or writes a fit output (`_own_fit_digest`): mojolearn_member_call_named
                 with operation FIT
  method call    mojolearn_member_call_named with no dst and a RESULT asked (`_run_method`, `_call_digest`): the
                 method's query in the flags, X and y as the call's own words, every other array in the array block,
                 the values as named values; the states it made read from its RESULT (`_result_states`)
  set_params     mojolearn_estimator_set_params
  digest, free   mojolearn_member_digest, mojolearn_member_free; a call's RESULT through mojolearn_result_digest
                 (where the lane digests the RESULT whole) and mojolearn_result_free
  function call  mojolearn_function_call (`_function_c`: its arrays as the block, a RESULT asked; which scalars exist
                 read from the RESULT's "@present" field, which a function lane never hashes)
  save, load     mojolearn_model_save / mojolearn_model_load_as (a saved make, a load call, the model round trip),
                 mojolearn_state_save / mojolearn_state_load (the saved state, `_walk_roundtrip`)
  reads          mojolearn_estimator_get_param / _param_names (a lane's get_params reads), mojolearn_estimator_attribute
                 (a TEXT attribute a lane's value names)
ONE fit per lane, as before: the lane's one digest proves the C layer's decoding and the core together on the column,
and the one reference across the columns proves what a caller gets. A refusal is the text a caller reads
(mojolearn_core_last_error); a value no caller can hand over (core/verify_c.mojo `verify_c_values_carried`) refuses
its lane in words. A RESULT's fields are read from its own record (core/result_store.mojo: what the C readers read),
copied; nothing of the device, the vendor, the route or the binary enters a digest.
WHAT STAYS INTERNAL (no public function answers it; none is a step of the product; each says so where it is):
  - the model round trip's MEASURE, core/member_digest.mojo `member_file_digest` (what a file must carry of a fitted
    state: `_roundtrip_check`); its save, load and second save are the public functions
  - the settings digest of an UNFITTED state a function answers (`member_settings_digest_hex`: mojolearn_member_digest
    refuses an unfitted state), in `_function_digest_with`
  - the loopback peer's WAIT for the port its Coordinator bound (`_peer_port`: the lane takes port 0 so two runs never
    collide; a caller gives both sides a port)
  - the pool's question whether a family has a GIL_FREE kind (`_pool_outcome`: its capability mask, what
    mojolearn_member_capabilities answers), the schema's description of a method and the state table's record of a
    handle (its family and class): data, read to shape a call
THE Y OF A GENERIC CASE (`_case_y`): a lane that is its conformance case's own fit (an estimator lane named by its own
class, with no makes and no grid) hands y as the case does (capi/tests/capi_smoke.c `case_fit_of`): the class codes
with their count where the fit's schema says codes, else the float column, and a Y_PAIRS y unmarked. `_fixture_y_codes`
and the Y_PAIRS matrix mark stay for the lanes with their own setup (a META over a classifier, a regressor search,
MultiOutput*, the verify_lanes.json lanes), whose y no case gives. The rule reads the lane and the schema only: the
same on every column. Bits change for the generic lanes where the two rules differ (module note of
core/core_verify.mojo).
THE POOL AND THE LOCKS (core/process_lock.mojo R1: a pool task and the loopback peer's thread wait for no lock of
level 1 or 2, because the verify's own thread holds the process lock while it waits for them): a pool lane is of a
GIL_FREE kind that is not MEMBER_STATE_LOCKED and makes no other state, so every C entry it calls takes no lock; a
MEMBER_STATE_LOCKED kind's lane runs in the serial pass (its entries take its state lock); a LOAD always takes the
process lock, so a pool lane's model round trip runs on the verify's own thread after the pool, on the fitted state
the lane kept (`verify_run_roundtrip`; _ROUNDTRIP_*); the peer's entries are checked lock-free before its thread
starts (`_peer_lock_free`), else the lane is refused in words.

Cost: nothing on any other path (no existing call reads this file). A verify run: per lane one construction, one fit
on a few rows, one digest, one free (or one function call and one digest), each one C call with the C layer's
decoding of a few values: the whole verify runs in seconds on a CPU.
"""
from std.memory import bitcast
from core.verify_types import (
    VerifyLane, VerifyArray, VerifyFixture, verify_hex_bytes, VERIFY_ALL, VERIFY_FLAG_TAMPER, VERIFY_KIND_ESTIMATOR,
    VERIFY_KIND_FUNCTION, VERIFY_OUTCOME_MATCHED, VERIFY_OUTCOME_DIFFERS, VERIFY_OUTCOME_OWED, VERIFY_OUTCOME_REFUSED,
    VERIFY_OUTCOME_NOT_ON_COLUMN, VERIFY_FIT_LABEL_COUNTS, VERIFY_FIT_Y_COLUMN, VERIFY_FIT_Y_PAIRS, VERIFY_FIT_EPOCHS,
    VerifyRef, VERIFY_INPUT_NONE, VERIFY_INPUT_XY,
)
from core.verify_types import VERIFY_INPUT_X  # lane verify-in-core: `_batch_check`
from core.forest_class_names import forest_file_class  # `_documented_not_held`
from core.sha256 import sha256_hex_text  # lane verify-in-core: `_refusal_digest`
# sub-lane split-verify: the conformance fixtures (generated beside the per-unit tables), the request's layout and the
# outcome (core/split_verify.mojo); the lanes themselves are built by the unit's table and handed to `verify_run_lane`
from core.verify_data import verify_fixture  # lane w591: run-time data (was the generated core/verify_fixtures.mojo)
from core.split_verify import VerifyOutcome, VerifyAnswer
# lane w55-fn-verify-tables: the ask and its words are core/verify_ask.mojo's (a unit's table compiles them alone)
from core.verify_ask import VerifyAsk, VERIFY_ASK_RUN, VERIFY_ASK_POOL, VERIFY_ASK_LANE, VERIFY_ASK_INPUT
# THE C FUNCTIONS (lane w110-verify-c-interface, finished by lane w110f): every step of a lane goes through the
# exported entries the C root published (core/verify_c.mojo). What this module still reads of the core is DATA, never a
# step of the product: the schema (a method's operation, query, inputs and declared arrays: what
# mojolearn_estimator_method answers), the state table's record of a handle (its family and class: what the
# construction answered; its capability mask), a RESULT's own record (the store the C readers read) and a function's
# plan (its outputs: what mojolearn_function_output answers).
from core.abi.abi_core import (
    MemberCall, MEMBER_GIL_FREE, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_FIT, MEMBER_CAN_CLASSIFIER, member_call,
    MEMBER_OP_CAPABILITIES,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_dtypes import MEMBER_BOOL, MEMBER_F16, MEMBER_U32  # `_leading_check` reads float16, boolean and uint32 answers
from core.member_route_resolve import member_route, MEMBER_ROUTE_KIND_ANY
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.member_state_ops import member_state_publish_late
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_NN_LAYER
from core.member_labels_types import MEMBER_CLASSES_LABELS
# lane verify-forms: the fit on a lane's own arrays (VerifyLane.fit_arrays): y as held, a 2-D y's rank bit
from core.member_labels_types import MEMBER_CLASSES_GIVEN
from core.member_present import MEMBER_Y_MATRIX
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_schema_run import schema_attribute_find  # lane w1373: `_attribute_is_result`
from core.member_schema_types import SCHEMA_ATTR_PENDING
from core.member_schema_types import SCHEMA_ESTIMATOR_SPEC  # `_roundtrip_check`: a specification may have no model file
from core.member_schema_types import SCHEMA_INPUT_EXOG  # audit runtime-decisions: the regressors by name
from core.member_schema_types import SCHEMA_OUT_SCALAR  # `_value_scalars`: an admit method's value word
from core.member_schema_types import (
    SchemaValue, SCHEMA_INPUT_X, SCHEMA_INPUT_Y, SCHEMA_INPUT_Y_CODES, SCHEMA_INPUT_NO_X, SCHEMA_INPUT_X3,
    SCHEMA_INPUT_WEIGHTS, SchemaMethod, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_OUT_STATE,
)
from core.member_state_entry import MemberStatePtr, member_state_find
# the digest of a RESULT's fields beside the verify's own (the function mojolearn_result_digest runs); the settings
# digest of an UNFITTED state a function answers (no public function digests one: INTERNAL, `_function_digest_with`)
from core.member_digest import result_digest_hex, member_settings_digest_hex
# lane verify-parts: `_roundtrip_check`'s compare (INTERNAL: no public function answers a model file's digest)
from core.member_digest import member_file_digest, MemberFileDigest, member_training_digest_hex
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_DEVICE
from core.default_stream import default_stream_get, default_stream_put  # lane w710a: `_lane_digest_run`
from core.device_route import DEVICE_CPU
from core.function_route import function_find, function_plan_at
from core.function_call import FUNCTION_OUTPUT_SCALAR
# lane integ2 (misc-a2 W-VERIFY-SAVE, lm1b W-V2): the verify's scratch files
from core.verify_scratch import verify_scratch_write, verify_scratch_remove, verify_scratch_text, VERIFY_DIR_MARK
# lane w526: the packaged models (MNIST-12, MobileNet V3 Small, BERT-Tiny), read where the package keeps them
from core.verify_scratch import VERIFY_MODELS_MARK
from core.verify_decode import _texts_value  # lane w837: a list of paths, made again from its items
from core.package_models import package_model_path  # (lane w620c: was verify_scratch's verify_models_path)
from core.sha256 import sha256_hex
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock  # lane w944: `_PackageSeen`
from core.refused_methods import refused_method_error, refused_method_words  # lane w1107: `_run_method_c`
# lane w6-core: the save's settings refusals, one list shared with the hand-over (was verify_run `_no_model_file`)
from core.member_meta_archive import archive_save_settings_refused, archive_walk_serves, _tagged
from core.result_store import ResultArray, result_at, RESULT_DTYPE_TEXT
# (lane fix-locks: `host_parallelize` is no longer imported here: its one use, the loopback peer's two tasks, is the
# peer's own thread now; the pool lanes' split is the module note's, in the verify's pool driver)
# interface version 13 (lane wire-core; contract A6): fitted makes, function lanes' makes, the multi-call form, the
# TEXT and SEQUENCE fixtures, state outputs
from core.verify_types import VerifyCall, VERIFY_FILL_RAMP, VERIFY_FILL_NN3_RAMP, VERIFY_ON_LANE
from core.member_schema_types import SchemaArray
from core.member_dtypes import MEMBER_U8
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS
from core.member_schema_types import SCHEMA_VALUE_ARRAY  # audit verify-parts (W1): `_fit_keyword_value`
from core.member_schema_types import SCHEMA_VALUE_DICT  # WIRING fix-neural W1: `_dict_refs`
# lane w872: which input word a tampered run moves, and where to (VerifyLane.bump carries the choice)
from core.verify_probe import (
    probe_choice, probe_letter, probe_letter_at, probe_moved, probe_number, probe_rule, probe_skip, probe_text,
    probe_units, probe_value,
)
from core.verify_batch_shards import batch_source_light_write
# lane core-asks: a fit from a BatchSource of the lane fixture's rows (VerifyLane.source_batch)
from core.verify_batch_shards import batch_source_rows_write
from core.resident_scope import resident_open, resident_close  # lane doors-device (P1): a resident lane's scope
from core.resident_scope import resident_stats  # doors-device-audit: the resident lane ran inside its scope
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST  # doors-device-audit: the CPU column keeps nothing
from core.member_route_rule import MEMBER_ROUTE_VENDOR  # lane w930a: `_entry_here`
# THE CPU ROUTE (2026-12-17): a lane made with device='cpu' runs on a GPU column through its C functions' forward to the
# CPU column's library beside it (VerifyLane.cpu_route; `_made`, `_roundtrip_check`, `_outcome_run`)
from core.verify_types import VERIFY_CPU_ROUTE_NONE, VERIFY_CPU_ROUTE_REPEAT
from core.verify_types import VERIFY_CPU_ROUTE_FORWARD  # lane w520-v1: the CPU route rerun (`_cpu_rerun_check`)
from core.column_forward import (
    COLUMN_FORWARD_CPU_LIBRARY, COLUMN_FORWARD_ABI_VERSION, column_forward_owned, column_forward_cpu_refusal,
)
from core.member_route_rule import member_route_column_name
from core.member_schema_types import SCHEMA_VALUE_BOOL
# lane w507: THE MULTI-DRIVER CHECK (two ranks on the lane's one device; the device rewrite and the logical ranks)
from core.verify_devices import verify_devices_rewrite, verify_lane_device, multi_driver_fact
from core.device_plan import device_plan_logical_set, device_plan_log_take, device_plan_ranks_take
# lane leftovers3: the loopback peer (Worker's lane: a Coordinator's run and a Worker's run in two host tasks)
from std.atomic import Atomic, Ordering
from std.ffi import c_int, external_call
from std.time import perf_counter_ns
from core.verify_types import VERIFY_PORT_MARK
# lane core-verify-commands: the selection, the repeats, the same-run equality and the challenge's bump
from core.verify_types import VERIFY_OUTCOME_UNSTABLE, VERIFY_REPEATS_MAX
# lane split-seams-a: the Coordinator's port word through core/seam_cross_vendor.mojo (a split front compiles no
# cross_vendor member)
from core.seam_cross_vendor import seam_cross_vendor_port_word
from core.seam_verify import seam_cross_socket_open  # audit verify-parts (untangle-front OWED 4): no family import
from core.native_posix_transport_run import posix_close
# lane verify-in-core round 2 (sub-lane P): a fit's keyword arrays, set_params, array refs between calls, kept INOUT
# arrays, value tampers and binary files in a sub-directory of the scratch directory
from core.verify_types import VERIFY_ARRAY_REF
from core.member_schema_types import SCHEMA_ARRAY_INOUT, SCHEMA_VALUE_FLOAT
from core.verify_scratch import verify_scratch_dir
from core.native_json_value import (  # wave3: `_keep_picks` json:, the digest's blanked tensor ids
    JsonDoc, json_parse, json_member, json_number_int, json_kind, json_put, json_add_null, json_write, JSON_NUMBER,
    JSON_OBJECT, JSON_ARRAY, json_count, json_item,
)
from std.os import mkdir
from std.os.path import isdir
# lane verify-in-core round 3 (sub-lane P3): CSR arrays (the C library's sparse descriptor), function and make calls
# inside the calls form, several digested calls, element picks, and the per-lane activity record
from core.verify_types import VERIFY_ARRAY_CSR, VERIFY_CSR_HEAD, VERIFY_FLAG_ACTIVITY
from core.verify_types import VERIFY_ARRAY_CSR_PARTS  # lane w484a: a keyword CSR in the parts form
# audit w683a: a function lane's array handed through DLPack (`_dlpack_in`)
from core.verify_types import VERIFY_ARRAY_DLPACK, VERIFY_DLPACK_HEAD, VERIFY_DLPACK_READ_ONLY
from core.verify_c import VERIFY_C_LAYOUT_DLPACK  # lane w691: that array in the direct form
# lane w703a: a method's vector handed on the device (`_lend_in`)
from core.verify_types import VERIFY_ARRAY_DEVICE
# lane w1452: a method's or a fit's arrays read where they lie (`_held_in_place`)
from core.verify_types import VERIFY_ARRAY_IN_PLACE, VERIFY_ARRAY_IN_PLACE_I32
from core.resident_upload_count import handoff_crossings
from core.device_route import VENDOR_CUDA, VENDOR_METAL
from core.seam_verify import seam_verify_lend
# lane w1043: a Program's run on device arrays (`_device_answer`)
from core.verify_types import VERIFY_ARRAY_PROGRAM_KERNEL, VERIFY_ARRAY_PROGRAM_STREAM, VERIFY_ARRAY_PROGRAM_OUTPUT
from core.seam_ids_verify import (
    VERIFY_LEND_COPY, VERIFY_LEND_KERNEL, VERIFY_LEND_LATE, VERIFY_LEND_READ_AT, VERIFY_LEND_DONE,
)
from core.verify_c import verify_c_result_dlpack, verify_c_dlpack_free, VERIFY_C_ARRAY_INOUT
from core.result_array import RESULT_LAYOUT_DEVICE, result_item_bytes
from core.result_store import ResultDeviceFree, _device_free_of
from core.admission_array import ADMIT_STRIDED_WORDS  # lane w484a: `_csr_parts_words`
from core.admission_array import ADMIT_LAYOUT_STRIDED  # lane w682c: a function lane's array lent in another layout
from core.sparse_strided_parts import SPARSE_STRIDED_PARTS  # lane w484a: `_csr_parts_words`
from core.verify_types import VERIFY_REF_LANE  # lane fault-arms: a call value naming the lane's own state
from core.float_text import decimal_float64  # lane fault-arms: `_json_dict_values` reads a JSON number's token
from core.member_csr_input import MEMBER_LAYOUT_SPARSE, MEMBER_SPARSE_CSR
from core.c_array_block import CArrayBlock, c_sparse_words  # lane w884: the one builder of a C call's array block
from core.launch_log import activity_begin, activity_end
from core.runtime_fn_entry import runtime_activity_json
# THE C FUNCTIONS (module note THROUGH THE C FUNCTIONS): every construction, fit, call, digest, free, save, load and
# read of a lane through the exported entries the C root published (core/verify_c.mojo)
from core.verify_c import (
    verify_c_new, verify_c_fit, verify_c_call, verify_c_digest, verify_c_result_digest, verify_c_free,
    verify_c_folds, verify_c_function_call, verify_c_result_free, verify_c_grid, verify_c_set_params, verify_c_saved_bytes,
    verify_c_loaded, verify_c_param_names, verify_c_param_text, verify_c_param_value, verify_c_attribute_text, verify_c_values_carried,
    verify_c_attribute_shape, VERIFY_C_X_STEPS_SHIFT, VERIFY_C_CLASSES_KEYWORD,
    verify_c_attribute_values,
    verify_c_present,  # lane w695b: a container attribute's items (`_attributes_judge`)
    VERIFY_C_DEVICE_CPU, VERIFY_C_DEVICE_DEFAULT,
)
from core.abi.abi_core import MEMBER_STATE_LOCKED  # lane w110-verify-c-interface: a pool lane's and the peer's lock test
# THE ANSWER (2026-12-14): a lane's outputs judged against its stated expectations in the same fit (`_answer_check`)
from std.math import isinf, isnan
from core.verify_types import (
    VERIFY_ANSWER_NONE, VERIFY_ANSWER_CORRECT, VERIFY_ANSWER_WRONG, VERIFY_ANSWER_UNJUDGED, VERIFY_EXPECT_VALUES,
    VERIFY_EXPECT_LEADING, VERIFY_EXPECT_TEXT, VERIFY_EXPECT_CONTAINS, VERIFY_EXPECT_DTYPE, VERIFY_EXPECT_SHAPE,
    VERIFY_EXPECT_FINITE, VERIFY_EXPECT_RANGE, VERIFY_EXPECT_ROWS_SUM, VERIFY_EXPECT_IN_SET, VERIFY_EXPECT_ABSENT,
    VERIFY_EXPECT_COLUMN_ZEROS, VERIFY_EXPECT_EIGENVECTORS, VERIFY_CALL_ATTRIBUTES, VERIFY_CALL_AFTER,
)
from core.verify_types import VERIFY_EXPECT_ON_CPU, VERIFY_EXPECT_ON_GPU  # audit w749a: an entry of one column
from core.verify_types import VERIFY_EXPECT_ON_METAL, VERIFY_EXPECT_OFF_METAL  # lane w930a: the Apple GPU's, or not
from core.verify_types import VERIFY_EXPECT_TEXT_IN  # lane w863: a text of a closed set (`_text_in_check`)
from core.verify_types import VERIFY_EXPECT_RELATION  # lane w1035: a relation of a drawn answer (`_relation_check`)
from core.verify_types import VERIFY_EXPECT_FILE, VERIFY_EXPECT_FILE_SHA256  # lane w1035: a file the test wrote
# lane w863: what a test that sets the process's own settings puts back (`_settings_put_back`)
from core.abi.abi_core import MEMBER_SCOPE_NONE
from core.resident_scope import resident_active
from core.numeric_profile_table import np_default, np_set_default, NP_USE_INFERENCE
# lane w863: a scratch file's bytes as a value ("{verify_bytes}/<file>": `_scratch_values`)
from core.schema_bytes_value import schema_bytes_value_text
from core.verify_scratch import verify_scratch_bytes_text, VERIFY_BYTES_MARK
from core.verify_error import verify_error_line  # lane w1212: a refusal stated by its identity (`_refusal_judged`)
from core.resident_upload_count import device_answers_alive  # lane w1332: a refused call's device answers (`_lane_call`)
from core.verify_c import verify_c_notices  # audit w749a: a fitted state's notices as the attribute "notices"
from core.result_array import result_shaped  # `_attributes_judge`: an attribute's descriptor as a field of no bytes
from core.result_store import result_copy
from core.member_result import member_result_per_output_list  # a Program's outputs in the caller's device arrays: their names
from core.result_array import RESULT_NOTICES, RESULT_NOTICE_CATEGORIES  # `_one_public`: a member case's "" output
from core.member_dtypes import MEMBER_C64, MEMBER_C128, MEMBER_DATETIME_NS, MEMBER_DATETIME, MEMBER_TIMEDELTA

comptime _WORDS = "mojolearn core verify: "


# ---- one estimator lane


def _lane_index(lane: VerifyLane) -> Int:
    """The schema estimator a lane makes, fits and digests: its own name's, or (lane VERIFY-COVER) the estimator that
    reads the lane's specification (`lane.estimator`); -1 none. No copy of either name."""
    if lane.estimator.byte_length() > 0:
        return schema_find(lane.estimator)
    return schema_find(lane.name)


def _family_of(handle: Int) raises -> Int:
    """The family word of live state `handle`: what its construction (or the call or load that made it) answered, the
    word a caller names in every later call of the state (`_made` checks the construction answered this one). One
    table read; a stale handle refused in the table's words."""
    return member_state_find(handle)[].family


def _case_y(lane: VerifyLane) -> Bool:
    """Whether a lane hands y AS ITS CONFORMANCE CASE DOES (capi/tests/capi_smoke.c `case_fit_of`, every C caller's
    form of the generic case): an estimator lane named by its own class (no `lane.estimator`:
    tools/ops/gen_verify_table.py writes one only for a lane of another name, the verify_lanes.json lanes and every
    estimator's own verify form) that makes no other state and gives no grid, the generic case's own fit. Such a lane's
    y is the class codes with their count where the fit's schema says codes (MOJOLEARN_INPUT_Y_CODES), else the float
    column, and a Y_PAIRS y unmarked; `_fixture_y_codes` and the Y_PAIRS matrix mark stay for the lanes with their own
    setup (a META over a classifier given the codes, a regressor search the float y, MultiOutput* the marked 2-D y,
    the verify_lanes.json lanes), whose y no conformance case gives. A rule of the lane and the schema alone: the same
    on every column."""
    return (lane.kind == VERIFY_KIND_ESTIMATOR and lane.estimator.byte_length() == 0 and len(lane.makes) == 0
            and len(lane.refs) == 0 and len(lane.grid) == 0)


def _class_index(index: Int) raises -> Int:
    """The schema estimator whose methods a lane's state answers (contract B5 14, lane wire-core3): a NAMED
    CONSTRUCTOR's entry (SchemaEstimator.constructs >= 0: CausalLM.load) makes the constructed
    class's state, so its fit, its call and its family are that class's; any other index as given. Once per lane."""
    if index < 0:
        return index
    var made = schema_estimator_ref(index)[].constructs
    return made if made >= 0 else index


def _fit_inputs(index: Int, method: String) raises -> Int:
    """The fit method's SCHEMA_INPUT_* mask of schema estimator `index` (what mojolearn_estimator_method answers in
    *inputs: the C smoke's `case_fit_of` reads the same word). `method`: the lane's FIT method's name ("fit";
    ParticleFilter's "filter", lane VERIFY-COVER)."""
    ref e = schema_estimator_ref(index)[]
    var m = schema_method_find(e, method)
    if m < 0:
        raise Error("RuntimeError: " + _WORDS + e.name + " has no " + method + " method")
    return e.methods[m].inputs


def _bump_f32(mut values: List[Float32], bump: Int = 1):
    """VERIFY_FLAG_TAMPER of a float32 fixture array: the first NORMAL element's raw word + `bump` (one ULP away from
    zero; lane core-verify-commands: a challenge run's `VerifyLane.bump` units). Lane design-choices (decision 9;
    audit-verify): a zero (or subnormal) first word bumped by one raw unit is a subnormal, which a flush-to-zero device
    reads as the same 0.0, so the tamper run MATCHED there: the bump goes to the first element whose value is a normal
    number (exponent bits neither 0 nor all ones), and an array with none has its first element set to `bump` (a value
    every reader sees). Once per tamper run (a scan of a fixture's few dozen words). Lane w872: a later choice
    (core/verify_probe.mojo) moves the array by its rule instead."""
    if len(values) == 0:
        return
    if probe_rule(bump) > 0:
        var moved = List[Float64](capacity=len(values))
        for i in range(len(values)):  # small-loop(the fixture's words: tens, once per tamper run)
            moved.append(values[i].cast[DType.float64]())
        probe_moved(moved, probe_rule(bump), probe_units(bump), False)
        for i in range(len(values)):  # small-loop(the same words)
            values[i] = moved[i].cast[DType.float32]()
        return
    for i in range(len(values)):  # small-loop(the fixture's words: tens, once per tamper run)
        var e = (bitcast[DType.uint32](values[i]) >> 23) & UInt32(0xFF)
        if e != UInt32(0) and e != UInt32(0xFF):
            values[i] = bitcast[DType.float32](bitcast[DType.uint32](values[i]) + UInt32(bump))
            return
    values[0] = Float32(bump)


def _bump_text(mut bytes: List[UInt8], bump: Int):
    """VERIFY_FLAG_TAMPER of a text (the TEXT fixture's bytes, a text file's): its first byte moved by the bump's units;
    a later choice (lane w872, core/verify_probe.mojo) moves one letter or digit further in to another, so the text
    still reads as one. Once per tamper run; `bytes` holds at least one."""
    if probe_choice(bump) > 0 and probe_text(bytes, bump):
        return
    bytes[0] = bytes[0] + UInt8(probe_units(bump))


def _tamper_codes(mut codes: List[Int32], classes: Int, bump: Int):
    """VERIFY_FLAG_TAMPER of a labels-only lane (LabelEncoder, LabelBinarizer: the fit reads class codes alone). Lane
    design-choices (decision 9; audit-verify): code 0 + 1 could name a class past the fixture's `classes`, so the tamper
    run was REFUSED, not DIFFERS. The label changed now stays a valid code and changes the SET of codes the fit sees
    where one can: a code in [0, classes) the fixture never uses (added), else a different code for a label that occurs
    once (removed). Where every code occurs and every label repeats, no valid one-label change moves what such a fit
    keeps: the old out-of-range change is kept there (the run reports REFUSED, never MATCHED). Once per tamper run."""
    if len(codes) == 0:
        return
    if probe_rule(bump) > 0:
        # lane w872: a later choice (core/verify_probe.mojo) moves the codes by its rule, between the codes the
        # fixture holds, so each stays a class the fit was told of
        var moved = List[Float64](capacity=len(codes))
        for i in range(len(codes)):  # small-loop(the fixture's labels: a dozen)
            moved.append(codes[i].cast[DType.float64]())
        probe_moved(moved, probe_rule(bump), probe_units(bump), True)
        for i in range(len(codes)):  # small-loop(the same labels)
            codes[i] = Int32(Int(moved[i]))
        return
    var step = bump if bump > 0 else 1
    if classes > 1:
        var seen = List[Bool](length=classes, fill=False)
        for i in range(len(codes)):  # small-loop(the fixture's labels: a dozen)
            var c = Int(codes[i])
            if c >= 0 and c < classes:
                seen[c] = True
        for t in range(classes):  # small-loop(the fixture's classes)
            var c = (Int(codes[0]) + step + t) % classes
            if not seen[c]:
                codes[0] = Int32(c)
                return
        var once = True
        for i in range(1, len(codes)):  # small-loop(the fixture's labels)
            if codes[i] == codes[0]:
                once = False
        if once:
            codes[0] = Int32((Int(codes[0]) + step) % classes)
            return
    codes[0] = codes[0] + Int32(step)


def _fixture_y_codes(entry: MemberStatePtr, inputs: Int, fx: VerifyFixture) -> Bool:
    """WIRING fix-trees-meta W2 (applied and merged with fix-classical W2 by audit verify-parts, 2026-12-09; 21 score
    lanes and the regressor-search make_scorer lanes): whether a lane's fixture fit gives y as the int32 CODES (else
    the float column). The fit method's SCHEMA_INPUT_Y_CODES, as before; and a classifier state (the record's
    classifier bit: its own class, or a META over a classifier, whose schema y is generic) takes the codes; a
    non-classifier META (a regressor search, RFE over a regressor) whose schema says codes takes the float y. The score
    call (`_call_digest`) gives the SAME y the fit got. Two bit tests, once per fit or call."""
    var codes = (inputs & SCHEMA_INPUT_Y_CODES) != 0
    var classifier = (entry[].record.mask & MEMBER_CAN_CLASSIFIER) != 0
    if not codes and (inputs & SCHEMA_INPUT_Y) != 0 and classifier and len(fx.codes) >= fx.rows:
        return True
    if codes and entry[].plan.family == MEMBER_FAMILY_ENSEMBLE and not classifier:
        return False
    return codes


def _fit_c(family: Int, handle: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, steps: Int, y: Int, y_rows: Int,
           y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int, weights_dtype: Int, classes: Int, partial: Bool,
           keys: List[String], values: List[SchemaValue]) raises:
    """ONE FIT of C state `handle` (family `family`) as a caller fits it: mojolearn_member_fit with X (rows x cols of
    `x_dtype`, `steps` its step count when rank 3), y, the weights, the y role word `classes` (a code count, 0,
    MOJOLEARN_CLASSES_LABELS or MOJOLEARN_CLASSES_GIVEN), MOJOLEARN_OP_PARTIAL_FIT for `partial`, and the keywords as
    named values. A keyword that names a state (a BatchSource handed as `source`) goes through
    mojolearn_member_call_named, the fit entry that takes handles (operation FIT or PARTIAL_FIT; its y is routed by
    the core, MOJOLEARN_CLASSES_GIVEN, or, for a code count, the reserved "__classes__" keyword). Once per fit."""
    var x_steps = steps << VERIFY_C_X_STEPS_SHIFT  # MOJOLEARN_X_STEPS(t): X's step count in the flags
    if verify_c_values_carried(values, False):
        verify_c_fit(family, handle, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype, weights, weights_len,
                     weights_dtype, classes, (MEMBER_OP_PARTIAL_FIT if partial else 0) + x_steps, keys, values)
        return
    var named_keys = keys.copy()
    var named_values = values.copy()
    if y != 0 and classes > 0:
        named_keys.append(String(VERIFY_C_CLASSES_KEYWORD))
        named_values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(classes), Int64(classes), String("")))
    elif y != 0 and classes != MEMBER_CLASSES_GIVEN:
        raise Error("RuntimeError: " + _WORDS + "a fit whose keyword names a state goes through "
            + "mojolearn_member_call_named, which routes y itself (MOJOLEARN_CLASSES_GIVEN) or takes a class count; "
            + "this fit gives y with the role word " + String(classes))
    var result = verify_c_call(family, handle, MEMBER_OP_PARTIAL_FIT if partial else MEMBER_OP_FIT, x, rows, cols,
                               x_dtype, y, y_rows, y_cols, y_dtype, weights, weights_len, weights_dtype, named_keys,
                               named_values, List[String](), List[Int](), List[Int64](), List[Int](), List[Int64](),
                               0, 0, 0, 0, x_steps)
    verify_c_result_free(result)  # (a fit whose schema states a result object answers one: not the lane's digest)


def _y_as_codes(handle: Int, inputs: Int, fx: VerifyFixture, lane: VerifyLane) raises -> Bool:
    """Whether a lane's fixture fit (and the score call on the same fixture) gives y as the int32 class CODES, else
    the float column: a generic case's lane (`_case_y`) by the conformance case's rule (capi/tests/capi_smoke.c
    `case_fit_of`: the codes where the fit's schema says codes), any other lane by `_fixture_y_codes`. One rule for the
    fit and the call; once per fit or call."""
    if _case_y(lane):
        return (inputs & SCHEMA_INPUT_Y_CODES) != 0
    return _fixture_y_codes(member_state_find(handle), inputs, fx)


def _fixture_fit(handle: Int, index: Int, lane: VerifyLane, mut fx: VerifyFixture, tamper: Bool,
                 later: Bool) raises -> Bool:
    """The lane's state `handle` fitted on its fixture THROUGH THE C FUNCTIONS, as capi/tests/capi_smoke.c
    `case_fit_of` / `case_fit_call` fit it (the same rules, in the same order): mojolearn_member_fit with X, y, the
    lane's sample weights, the y role word, X's step count in the flags and the fit keywords as named values; first
    the X-less partial fit (`before_fit`), then the fit (a partial fit for `fit_partial`) and `partial_fits` more
    partial fits. A lane's keyword ARRAYS (`fit_block`) go with the first fit through mojolearn_member_call_named
    (`_fixture_fit_block`). Under VERIFY_FLAG_TAMPER the first input word the fit reads is changed: True; a fit that
    reads none answers False when the lane's call reads X (`later`: tampered there), else is refused in words."""
    if lane.source_batch > 0:
        return _fixture_fit_source(handle, lane, fx, tamper)  # lane core-asks: the fit from a BatchSource
    var family = _family_of(handle)
    var case_y = _case_y(lane)
    var inputs = _fit_inputs(index, lane.fit_method)
    var ones = List[Float32]()
    var pairs = List[Float32]()
    var x_at = 1      # 1: the fixture's X, 2: the ones column, 0: none
    var x_rows = fx.rows
    var x_cols = fx.cols
    var y_at = 0      # 0: none, 1: the codes, 2: the float y, 3: the pairs
    var y_rows = 0
    var y_cols = 0
    var y_dtype = MEMBER_F32
    var classes = 0
    # WIRING fix-trees-meta W2 (applied by audit verify-parts, 2026-12-09): codes or the float column by
    # `_fixture_y_codes` (a META over a classifier: codes; a non-classifier META whose schema says codes: the float y);
    # lane w110-verify-c-interface: a generic case's lane by the case's rule (`_y_as_codes`, `_case_y`: the conformance
    # case is the caller's form; Andrew, 2026-12-14)
    var use_codes = _y_as_codes(handle, inputs, fx, lane)
    if (inputs & (SCHEMA_INPUT_Y_CODES | SCHEMA_INPUT_Y)) != 0 and use_codes:
        y_at = 1
        y_rows = fx.rows
        y_cols = 1
        y_dtype = MEMBER_I32
        classes = fx.classes
    elif (inputs & (SCHEMA_INPUT_Y_CODES | SCHEMA_INPUT_Y)) != 0:
        y_at = 2
        y_rows = fx.rows
        y_cols = 1
    if (inputs & SCHEMA_INPUT_NO_X) != 0 and (inputs & SCHEMA_INPUT_X) == 0 and (inputs & SCHEMA_INPUT_Y_CODES) != 0:
        # a label-only transformer (LabelEncoder, LabelBinarizer): y alone, no X. lane rt4-neural (smoke 3347bc5613:
        # "an LSTMClassifier member reads X as a dense host float32 view"): an OPTIONAL X ("X:F32[n,t,f]?" sets NO_X
        # beside X: the recurrent classifiers, whose fit(source=) takes no X) keeps the fixture's X, as the C smoke's
        # `case_fit_of` already tests (lane rt-seq); the regressors' float y never took this branch
        x_at = 0
        x_rows = 0
        x_cols = 0
    if lane.fit_form == VERIFY_FIT_LABEL_COUNTS:
        # MultiLabelBinarizer's ragged input: X each row's label count (one label a row)
        ones = List[Float32](length=fx.rows, fill=Float32(1.0))
        x_at = 2
        x_rows = fx.rows
        x_cols = 1
    if ((inputs & SCHEMA_INPUT_NO_X) != 0 and (inputs & SCHEMA_INPUT_X) == 0 and (inputs & SCHEMA_INPUT_Y) != 0
            and (inputs & SCHEMA_INPUT_Y_CODES) == 0):
        # a fit with no X input at all (a forecaster's series): y one series of `rows` observations
        x_at = 0
        x_rows = 0
        x_cols = 0
        y_rows = 1
        y_cols = fx.rows
    if ((inputs & SCHEMA_INPUT_NO_X) != 0
            and (inputs & (SCHEMA_INPUT_X | SCHEMA_INPUT_Y | SCHEMA_INPUT_Y_CODES)) == 0):
        # a fit whose inputs name no data (its arrays are the constructor's)
        x_at = 0
        x_rows = 0
        x_cols = 0
        y_at = 0
        y_rows = 0
        y_cols = 0
    if ((inputs & SCHEMA_INPUT_X) != 0 and (inputs & SCHEMA_INPUT_Y) != 0 and (inputs & SCHEMA_INPUT_Y_CODES) == 0
            and fx.name == "series_times"):
        # a forecaster that takes its times beside the series: y series-major
        y_rows = 1
        y_cols = fx.rows
    if lane.fit_form == VERIFY_FIT_Y_COLUMN:
        x_at = 0
        x_rows = 0
        x_cols = 0
        y_at = 2
        y_rows = fx.rows
        y_cols = 1
        y_dtype = MEMBER_F32
        classes = 0
    elif lane.fit_form == VERIFY_FIT_Y_PAIRS:
        pairs = List[Float32](length=2 * fx.rows, fill=Float32(0.0))
        for i in range(fx.rows):  # small-loop(the fixture's rows: a dozen, once per lane)
            pairs[2 * i] = fx.codes[i].cast[DType.float32]()
            pairs[2 * i + 1] = fx.y[i]
        y_at = 3
        y_rows = fx.rows
        y_cols = 2
        # lane old-python-core r2 F12: a two-column y is a matrix, marked as an adapter marks a 2-D y (a
        # MultiOutputRegressor / MultiOutputClassifier refuses a y without the mark in scikit-learn's words). Lane
        # w110-verify-c-interface: a generic case's lane (`case_y`: RandomSurvivalForest's (event, time)) hands it
        # unmarked, as `case_fit_of` does
        y_dtype = MEMBER_F32 if case_y else (MEMBER_F32 | MEMBER_Y_MATRIX)
        classes = 0
    var steps = fx.cols if (inputs & SCHEMA_INPUT_X3) != 0 else 0
    if lane.fit_form == VERIFY_FIT_EPOCHS and (inputs & SCHEMA_INPUT_X3) != 0:
        steps = 1
    var tampered = False
    if tamper:
        # the first input word the fit reads (module note: VERIFY_FLAG_TAMPER)
        tampered = True
        if probe_skip(lane.bump) > 0 and x_at != 0 and len(fx.bytes) == 0 and (
                y_at >= 2 or (y_at == 1 and len(fx.codes) > 0)):
            # lane w872: a choice past the first array moves the fit's y (a fit that reads its X's extents only, as
            # DummyClassifier's, answers the same for any X)
            if y_at == 1:
                _tamper_codes(fx.codes, classes, lane.bump)
            elif y_at == 2:
                _bump_f32(fx.y, lane.bump)
            else:
                _bump_f32(pairs, lane.bump)
        elif x_at == 1 and len(fx.bytes) > 0:
            _bump_text(fx.bytes, lane.bump)  # the TEXT fixture's X is its bytes (lane wire-core3)
        elif x_at == 1:
            _bump_f32(fx.x, lane.bump)
        elif x_at == 2:
            _bump_f32(ones, lane.bump)
        elif y_at == 2:
            _bump_f32(fx.y, lane.bump)
        elif y_at == 3:
            _bump_f32(pairs, lane.bump)
        elif y_at == 1 and len(fx.codes) > 0:
            _tamper_codes(fx.codes, classes, lane.bump)
        elif later:
            tampered = False  # lane VERIFY-COVER: the lane's call reads X; the word is changed there
        else:
            raise Error("ValueError: " + _WORDS + lane.name + "'s fit reads no input word to tamper with")
    var x_data = 0
    if x_at == 1:
        x_data = Int(fx.x.unsafe_ptr())
    elif x_at == 2:
        x_data = Int(ones.unsafe_ptr())
    var y_data = 0
    if y_at == 1:
        y_data = Int(fx.codes.unsafe_ptr())
    elif y_at == 2:
        y_data = Int(fx.y.unsafe_ptr())
    elif y_at == 3:
        y_data = Int(pairs.unsafe_ptr())
    # the words as a caller hands them: an X or a y of no rows is NOT GIVEN (NULL, 0 x 0)
    var x = x_data if x_rows > 0 else 0
    var rows = x_rows if x != 0 else 0
    var cols = x_cols if x != 0 else 0
    var x_dtype = MEMBER_F32
    var y = y_data if y_rows > 0 else 0
    var yr = y_rows if y != 0 else 0
    var yc = y_cols if y != 0 else 0
    var yd = y_dtype
    var x_steps = steps if fx.steps == 0 else fx.steps  # a SEQUENCE fixture's L (lane wire-core, contract A6)
    if len(fx.bytes) > 0:
        # THE TEXT FIXTURE (lane LM1 G8; contract A6): X the documents' bytes (U8 1 x n), y their lengths (I64 d x 1)
        x = Int(fx.bytes.unsafe_ptr())
        rows = 1
        cols = len(fx.bytes)
        x_dtype = MEMBER_U8
        y = Int(fx.lengths.unsafe_ptr()) if len(fx.lengths) > 0 else 0
        yr = len(fx.lengths) if y != 0 else 0
        yc = 1 if y != 0 else 0
        yd = MEMBER_I64
        x_steps = 0  # (the text view carries no step count)
    if x == 0:
        x_steps = 0
    var weights = 0
    var weights_len = 0
    if len(lane.fit_weights) > 0:
        # lane verify-in-core: the old verify's sample_weight fits (VerifyLane.fit_weights), one weight per X row
        if len(lane.fit_weights) != rows:
            raise Error("ValueError: " + _WORDS + lane.name + " gives " + String(len(lane.fit_weights))
                + " sample weights for " + String(rows) + " rows")
        weights = Int(lane.fit_weights.unsafe_ptr())
        weights_len = rows
    if lane.before_fit and not lane.calls_first:
        # conformance_before_fit: the X-less, keyword-free partial fit the estimator's fit needs first (AutoARIMA's
        # search), as the C smoke's `case_fit_call` runs it. Lane w719 (run r18): never after a lane's own calls that
        # build the state (its search(...) with its options), which this default search replaced: three AutoARIMA
        # tests fitted the default search whatever they stated, and trace_ was gone
        _fit_c(family, handle, 0, 0, 0, MEMBER_F32, 0, 0, 0, 0, MEMBER_F32, 0, 0, MEMBER_F32, 0, True, List[String](),
               List[SchemaValue]())
    # lane dist-train W-5 (wired by genfix4): a fit keyword's "{verify_dir}" text (Sequential.fit checkpoint_path)
    # names a file of the verify's scratch directory, as a call's or a make's does; removed with them after the lane
    # (`_scratch_paths`). One copy of the lane's few fit values per lane fit
    var fit_values = _scratch_values(lane.fit_values)
    # lane verify-in-core round 2 (sub-lane P): THE FIT'S KEYWORD ARRAYS (VerifyLane.fit_block, given to the first fit
    # only) and `partial_fits` more partial fits on the same fixture (the old warm-start lanes): a lane fitted through
    # partial_fit (VerifyLane.fit_partial: one batch, the fixture), and every repeat after the first is a partial_fit
    for rep in range(1 + lane.partial_fits):  # driver-loop: over the lane's fit and its extra partial fits (a few)
        var partial = lane.fit_partial or rep > 0
        if rep == 0 and len(lane.fit_block) > 0:
            _fixture_fit_block(family, handle, index, lane, x, rows, cols, x_dtype, x_steps, y, yr, yc, yd, weights,
                               weights_len, classes, partial, fit_values)
        else:
            _fit_c(family, handle, x, rows, cols, x_dtype, x_steps, y, yr, yc, yd, weights, weights_len, MEMBER_F32,
                   classes, partial, lane.fit_keys, fit_values)
    _ = len(fit_values)  # read through the named values' addresses during the fits (AGENTS.md part 6)
    _ = len(fx.x)  # the fits read these lists through their addresses
    _ = len(fx.y)
    _ = len(fx.codes)
    _ = len(fx.bytes)
    _ = len(fx.lengths)
    _ = len(ones)
    _ = len(pairs)
    _ = len(lane.fit_weights)
    return tampered


struct _LentArrays(Movable):
    """Lane w703a: the device vectors one call was lent (VERIFY_ARRAY_DEVICE) and the DLPack tensors over them, freed
    when the holder ends: after the call, or on its refusal. Empty, no allocation, for every other call. The caller
    names it after the call (Mojo ends a value at its last use). `at[i]`: the call array the i-th vector is. Lane w1043:
    `program`: they are a Program's run's (VERIFY_ARRAY_PROGRAM_*); `stream`: the second stream that writes one of them, the
    run's `stream` (0 none)."""
    var handles: List[Int]
    var at: List[Int]
    var tensors: List[List[Int64]]
    var program: Bool
    var stream: Int

    def __init__(out self):
        self.handles = List[Int]()
        self.at = List[Int]()
        self.tensors = List[List[Int64]]()
        self.program = False
        self.stream = 0

    def __deinit__(deinit self):
        for i in range(len(self.handles)):  # small-loop(the call's device arrays: one or two)
            try:
                _ = _lend_ask(0, 0, self.handles[i], VERIFY_LEND_COPY)
            except:
                pass  # (a failed free leaves the vector to the process's end; the call's own answer stands)


def _lend_ask(source: Int, n: Int, handle: Int, how: Int) raises -> List[Int]:
    """One ask of sequence/verify_lend_run.mojo `verify_lend`: its four answer words (0 where it writes none)."""
    var words = List[Int](length=4, fill=0)
    seam_verify_lend(source, n, handle, how, MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())))
    _ = len(words)  # written through its address above
    return words^


def _on_device(dtype: Int) -> Bool:
    """Whether a call array's dtype word says that it is lent on the device (VERIFY_ARRAY_DEVICE, _PROGRAM_*, _IN_PLACE*)."""
    return dtype <= VERIFY_ARRAY_DEVICE and dtype >= VERIFY_ARRAY_IN_PLACE_I32


def _of_program(dtype: Int) -> Bool:
    """Whether it is an array of a Program's run (VERIFY_ARRAY_PROGRAM_*)."""
    return dtype < VERIFY_ARRAY_DEVICE and dtype >= VERIFY_ARRAY_PROGRAM_OUTPUT


def _lent_dtype(dtype: Int) -> Int:
    """The element type of an array lent on the device."""
    return MEMBER_I32 if dtype == VERIFY_ARRAY_IN_PLACE_I32 else MEMBER_F32


def _held_in_place(arrays: List[VerifyArray], lent: _LentArrays, before: Int, name: String) raises:
    """Lane w1452: after a call given arrays it must read where they lie (VERIFY_ARRAY_IN_PLACE*): refused when a block moved
    between the host and the device since the count `before`. Nothing for any other call, and where no array was lent."""
    for q in range(len(lent.at)):  # small-loop(the call's device arrays: one to three)
        if arrays[lent.at[q]].dtype <= VERIFY_ARRAY_IN_PLACE:
            var moved = handoff_crossings() - before
            if moved != 0:
                raise Error("RuntimeError: " + _WORDS + name + " given its arrays on the device made " + String(moved)
                    + " copies between the host and the device (expected 0)")
            return


def _field_home(result: Int, field: ResultArray) raises -> ResultArray:
    """Device field `field` of RESULT `result` as a field of host words, read as its caller reads it: mojolearn_result_dlpack, the
    words copied to the host, the tensor's deleter called. Once per device output."""
    var dtype = field.dtype & ~RESULT_LAYOUT_DEVICE
    var extents = List[Int](capacity=max(field.rank, 1))
    for a in range(field.rank):  # small-loop(the field's axes: at most 8)
        extents.append(field.extent(a))
    var nbytes = field.count() * result_item_bytes(dtype)
    if nbytes < 4 or nbytes % 4 != 0:
        raise Error("RuntimeError: " + _WORDS + "the device output '" + field.name + "' holds " + String(nbytes)
            + " bytes: the verify reads whole words of 4")
    var tensor = verify_c_result_dlpack(result, field.name)
    var bytes = List[UInt8](length=nbytes, fill=UInt8(0))
    try:
        var words = _words_at(tensor)  # (DLTensor: core/dlpack_in.mojo)
        if (Int(words[unsafe_offset=1]) & 0xFFFFFFFF) != (2 if MEMBER_ROUTE_VENDOR == VENDOR_CUDA else 10):
            raise Error("RuntimeError: " + _WORDS + "output '" + field.name + "' is not on this library's device")
        _ = _lend_ask(Int(bytes.unsafe_ptr()), nbytes // 4, Int(words[]), VERIFY_LEND_READ_AT)
    except error:
        verify_c_dlpack_free(tensor)
        raise error^
    _ = len(bytes)  # written through its address above
    verify_c_dlpack_free(tensor)
    var name = field.name.copy()
    return result_shaped(name^, dtype, extents, bytes^)


def _answers_home(result: Int, arrays: List[VerifyArray], lent: _LentArrays, mut kept: List[ResultArray], name: String) raises -> Bool:
    """Lane w1452: each device field of a call given device arrays made a field of host words in `kept`, so its digest and its
    answer are the ones of the call given host arrays. An array answered in host memory is refused where every array given must
    be read in place. Whether a field came from the device."""
    var in_place = len(lent.at) > 0
    for q in range(len(lent.at)):  # small-loop(the call's device arrays: one to three)
        in_place = in_place and arrays[lent.at[q]].dtype <= VERIFY_ARRAY_IN_PLACE
    var came = False
    for k in range(len(kept)):  # small-loop(the RESULT's fields: a handful)
        if kept[k].on_device():
            var home = _field_home(result, kept[k])
            kept[k] = home^
            came = True
        elif in_place and kept[k].rank > 0 and kept[k].name != _PRESENT_FIELD:
            raise Error("RuntimeError: " + _WORDS + name + " given its arrays on the device answered '" + kept[k].name
                + "' in host memory")
    return came


def _lend_in(source: Int, shape: List[Int64], how: Int, mut lent: _LentArrays, code: Int = 2) raises -> Int:
    """Lane w703a (VERIFY_ARRAY_DEVICE): the float32 array of `shape` (one axis or more; lane w703c) at host address `source`
    put on the library's device (`how`: VERIFY_LEND_*, lane w1043) and
    described as a framework hands it: a DLManagedTensor (DLPack 0.x: data the device address, device_type kDLCUDA 2
    or kDLROCM 10, device 0, its axes, strides NULL (C order), byte_offset 0, no manager and no deleter: the verify owns
    the words; `code` its DLPack type code, 2 float32, 0 int32, whose words are moved as they are). Answers the tensor's address, 0 where no device array can be lent (the CPU library, Metal). Once per such
    array per call."""
    var count = 1
    for axis in range(len(shape)):  # small-loop(the array's axes)
        count *= Int(shape[axis])
    var words = _lend_ask(source, count, 0, how)
    var handle = words[0]
    var address = words[1]
    var vendor = words[2]
    if handle == 0:
        return 0
    if how == VERIFY_LEND_LATE:
        lent.stream = words[3]
    lent.handles.append(handle)
    var managed = List[Int64](length=8, fill=Int64(0))  # DLTensor (48 bytes), manager_ctx 0, deleter 0
    managed[0] = Int64(address)
    managed[1] = Int64(2 if vendor == VENDOR_CUDA else 10)  # device_type (int32 @8), device_id 0 (int32 @12)
    managed[2] = Int64(len(shape) + (code << 32) + (32 << 40) + (1 << 48))  # ndim @16, the code @20, 32 bits @21, lanes 1 @22
    managed[3] = Int64(Int(shape.unsafe_ptr()))
    lent.tensors.append(managed^)
    return Int(lent.tensors[len(lent.tensors) - 1].unsafe_ptr())  # (its words do not move when the outer list grows)


# ---- A PROGRAM'S RUN ON DEVICE ARRAYS (lane w1043; docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, "EXACTLY WHAT L5
# ADDS FOR THE DEVICE RUN"). The inputs, and the outputs a caller gives, are lent as above (VERIFY_ARRAY_PROGRAM_*). The
# answer is read as its caller reads it and becomes the RESULT field "output<k>" of host words the run on host arrays
# answers, so one digest judges both. Two things no digest can show are held beside it: the device memory of an output the
# core allocated is given back once, with its RESULT, and a refused run has ended on the device when it returns. All of it is
# paid by such a call only.


def _program_device_absent(lane: VerifyLane) -> Bool:
    """Whether a call of the lane runs a Program on device arrays and this library is one whose arrays no caller can lend
    (the CPU library, Metal: the run refuses them by design). A scan of the lane's few arrays, once per lane run there."""
    comptime if MEMBER_ROUTE_COLUMN_HOST or MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        for c in range(len(lane.calls)):  # small-loop(the lane's calls)
            for j in range(len(lane.calls[c].arrays)):  # small-loop(one call's arrays)
                var dtype = lane.calls[c].arrays[j].dtype
                if _of_program(dtype):
                    return True
    return False


def _lent_how(dtype: Int) -> Int:
    """How a device array's words get there (core/seam_ids_verify.mojo VERIFY_LEND_*)."""
    if dtype == VERIFY_ARRAY_PROGRAM_STREAM:
        return VERIFY_LEND_LATE
    return VERIFY_LEND_KERNEL if dtype == VERIFY_ARRAY_PROGRAM_KERNEL else VERIFY_LEND_COPY


def _read_back(handle: Int, nbytes: Int) raises -> List[UInt8]:
    """The float32 words of lent vector `handle` as they are now."""
    var bytes = List[UInt8](length=nbytes, fill=UInt8(0))
    _ = _lend_ask(Int(bytes.unsafe_ptr()), nbytes // 4, handle, VERIFY_LEND_COPY)
    _ = len(bytes)  # written through its address above
    return bytes^


def _writer_has_run(arrays: List[VerifyArray], lent: _LentArrays, what: StaticString) raises:
    """After a run (`what`: "served" or "refused") given the second stream that writes one of its inputs: that stream has
    run. The run's queue waited for it and the run drained its queue before it returned, however fast or slow either is; a
    run that returns before the write never waited (its answer is of the words before it), or left its queue running."""
    for q in range(len(lent.at)):  # small-loop(the call's device arrays: one to four)
        var j = lent.at[q]
        if arrays[j].dtype == VERIFY_ARRAY_PROGRAM_STREAM and _lend_ask(0, 0, lent.handles[q], VERIFY_LEND_DONE)[0] == 0:
            raise Error("RuntimeError: " + _WORDS + "the " + String(what) + " run returned before the stream it was given had "
                + "written the caller's input '" + arrays[j].key + "'")


def _refused_run_ended(arrays: List[VerifyArray], bufs: List[List[UInt8]], lent: _LentArrays) raises:
    """After a REFUSED run on device arrays: the caller may free its tensors as soon as the call returns, so nothing the run
    queued may still wait to read an input (`_writer_has_run`), and the caller's outputs hold what they held. Raises in its
    own words, which are not the refusal the test expects."""
    _writer_has_run(arrays, lent, "refused")
    for q in range(len(lent.at)):  # small-loop(the call's device arrays: one to four)
        var j = lent.at[q]
        if arrays[j].dtype == VERIFY_ARRAY_PROGRAM_OUTPUT:
            var now = _read_back(lent.handles[q], len(bufs[j]))
            for i in range(len(now)):  # small-loop(one light output's bytes)
                if now[i] != bufs[j][i]:
                    raise Error("RuntimeError: " + _WORDS + "the refused run wrote the caller's output '" + arrays[j].key + "'")


def _put_header_word(mut header: List[UInt8], k: Int, value: Int):
    """Word k of a device field's header (core/result_array.mojo RESULT_DEVICE_WORDS), little-endian."""
    for b in range(8):  # small-loop(one word's bytes)
        header[8 * k + b] = UInt8((value >> (8 * b)) & 255)


@always_inline
def _words_at(address: Int) -> MutPointer[Int64, MutUntrackedOrigin]:
    """The int64 words at `address`: the one place a device run's judging reads raw memory (the count a free callback is
    handed, the exported tensor's record). The caller holds their owner past the last read."""
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)


def _counted_free(count: Int) abi("C") -> NoneType:
    """The free callback of a device field the verify counts: `count` the address of its five words [the field's owner, its own
    free callback, the device bytes still held, how often they were freed, their size]. The field's own callback runs
    once, on the first call, so a second one is counted and frees nothing."""
    var w = _words_at(count)
    w[unsafe_offset=2] -= w[unsafe_offset=4]
    w[unsafe_offset=3] += 1
    if w[unsafe_offset=3] == 1:
        _device_free_of(Int(w[unsafe_offset=1]))(Int(w[unsafe_offset=0]))
    return None


def _device_answer(result: Int, given: Int, mut kept: List[ResultArray], mut counts: List[List[Int64]]) raises:
    """Each device field of RESULT `result` read as its caller reads it (mojolearn_result_dlpack, the words copied to the
    host, the tensor's deleter called) into `kept`, where it becomes the field of host words a run on host arrays answers.
    Its device memory is counted from here (`counts`, `_counted_free`): held until the RESULT goes, `_device_memory_back`.
    `counts` outlives the RESULT. Once per output of such a run.
    THE DEVICE PATH WAS TAKEN, or the run is refused here: its digest is the host run's, so a run served through the host
    would match. With no output array of the caller's (`given` 0) the RESULT answers its outputs in device memory; with
    `given` of them it answers none, and the caller's device arrays hold them (they held -1 before the run)."""
    var outputs = 0
    for k in range(len(kept)):  # small-loop(the RESULT's fields: a handful)
        if not kept[k].name.startswith("output"):
            continue
        outputs += 1
        if not kept[k].on_device():
            raise Error("RuntimeError: " + _WORDS + "a run on device arrays answered '" + kept[k].name + "' in host memory")
    if (outputs == 0) != (given > 0):
        raise Error("RuntimeError: " + _WORDS + "a run on device arrays given " + String(given) + " output arrays answered "
            + String(outputs) + " outputs in its RESULT (none beside the caller's own, else one or more on the device)")
    if result == 0:
        return
    var callback: ResultDeviceFree = _counted_free
    var code = Pointer(to=callback).unsafe_bitcast[Int]()[]
    _ = callback
    var record = result_at(result)
    for k in range(len(kept)):  # small-loop(the RESULT's fields, copied in its order: a handful)
        if not kept[k].on_device():
            continue
        var dtype = kept[k].dtype & ~RESULT_LAYOUT_DEVICE
        var n = kept[k].count()
        if result_item_bytes(dtype) != 4 or n < 1:
            raise Error("RuntimeError: " + _WORDS + "a device output of " + String(n) + " elements of dtype "
                + String(dtype) + ": a Program answers float32 or int32 words")
        var count: List[Int64] = [Int64(kept[k].device_word(3)), Int64(kept[k].device_word(4)), Int64(4 * n), Int64(0),
                                  Int64(4 * n)]
        counts.append(count^)
        var at = len(counts) - 1
        _put_header_word(record[].arrays[k].data, 3, Int(counts[at].unsafe_ptr()))  # (its words never move)
        _put_header_word(record[].arrays[k].data, 4, code)
        var home = _field_home(result, kept[k])
        if counts[at][3] != 0:
            raise Error("RuntimeError: " + _WORDS + "output '" + kept[k].name + "' lost its device memory with the exported "
                + "tensor, while its RESULT still held it")
        kept[k] = home^


def _device_memory_back(counts: List[List[Int64]]) raises:
    """After mojolearn_result_free: no device byte of the outputs is held, and each was freed once."""
    for k in range(len(counts)):  # small-loop(the run's device outputs)
        if counts[k][2] != 0 or counts[k][3] != 1:
            raise Error("RuntimeError: " + _WORDS + "after mojolearn_result_free the RESULT's device output " + String(k)
                + " holds " + String(Int(counts[k][2])) + " of its " + String(Int(counts[k][4])) + " device bytes and was freed "
                + String(Int(counts[k][3])) + " times (0 and once)")


# A call's ARRAY BLOCK as the C entries take it is core/c_array_block.mojo's (lane w884; was a struct of this file, one of
# three). A verify test lends its arrays' bytes and extents in place, named by `keys` (one name per array) or, `keys`
# empty, positional in the method's declared order (an absent optional array: address 0).


def _shape_at(shape: List[Int64]) -> Int:
    """The address of an array's extents, 0 for a scalar's (none to read). The caller keeps `shape` alive."""
    return Int(shape.unsafe_ptr()) if len(shape) > 0 else 0


def _lend_bytes(mut block: CArrayBlock, a: VerifyArray):
    """Array `a` in the block, its bytes and extents read in place: the caller keeps `a` alive past the call."""
    block.lend(Int(a.bytes.unsafe_ptr()), a.dtype, len(a.shape), _shape_at(a.shape))


def _declared_block(index: Int, method_name: String, arrays: List[VerifyArray], lane_name: String, skip_xy: Bool,
                    mut block: CArrayBlock) raises:
    """The arrays of `arrays` (less "X" and "y" with `skip_xy`: they are the call's X and y) as the DECLARED array
    block (C54) of method `method_name` of schema estimator `index`, POSITIONAL in its declared order, as a C caller
    hands a declared block with no names: a declared array the lane does not give absent (address 0; the trailing
    variadic list given empty), a CSR one its descriptor with MOJOLEARN_LAYOUT_SPARSE (lane verify-in-core round 3:
    UMAP.fit's graph); a name the method does not declare refused in words. The bytes are read in place: the caller
    keeps `arrays` and `block` alive past the call. Once per such lane run."""
    ref e = schema_estimator_ref(index)[]
    var m = schema_method_find(e, method_name)
    if m < 0:
        raise Error("RuntimeError: " + _WORDS + e.name + " has no method " + method_name)
    ref declared = e.methods[m].arrays
    var fixed = len(declared) - (1 if len(declared) > 0 and declared[len(declared) - 1].variadic else 0)
    for k in range(len(arrays)):  # small-loop(the lane's fit arrays: a few)
        if skip_xy and (arrays[k].key == "X" or arrays[k].key == "y"):
            continue
        var known = False
        for j in range(fixed):  # small-loop(the method's declared arrays)
            if declared[j].name == arrays[k].key:
                known = True
        if not known:
            raise Error("RuntimeError: " + _WORDS + lane_name + ": " + e.name + "." + method_name
                + " declares no array '" + arrays[k].key + "'")
    for j in range(fixed):  # small-loop(the method's declared arrays)
        var at = -1
        for k in range(len(arrays)):  # small-loop(the lane's fit arrays)
            if arrays[k].key == declared[j].name:
                at = k
                break
        if at < 0:
            block.lend_absent()  # an absent optional array
            continue
        if arrays[at].dtype == VERIFY_ARRAY_CSR:
            block.lend_described(_csr_words(arrays[at]), MEMBER_LAYOUT_SPARSE, 2, _shape_at(arrays[at].shape))
            continue
        if arrays[at].dtype == VERIFY_ARRAY_CSR_PARTS:
            # lane w484a: the same CSR in the PARTS form Python and Julia send (`_csr_parts_words`: three rank-1
            # strided descriptors, then the sparse descriptor naming them), every list kept in `block.descs`
            var parts = _csr_parts_words(arrays[at], block)
            block.lend_described(parts^, MEMBER_LAYOUT_SPARSE, 2, _shape_at(arrays[at].shape))
            continue
        _lend_bytes(block, arrays[at])


def _csr_parts_words(a: VerifyArray, mut block: CArrayBlock) raises -> List[Int64]:
    """Lane w484a: CSR array `a` as Python's `_sparse_in` hands it (python_capi/mojolearn_capi/_runtime.py:
    MOJOLEARN_SPARSE_STRIDED_PARTS, the dtype words 0, the parts' counts their extents): three rank-1
    `mojolearn_strided` descriptors (core/admission_array.mojo: word 0 the address, 1 the dtype, 2 the rank 1, 6 the
    extent, 14 the byte stride) over the data, the column indices and the row pointers of `_csr_words`, appended to
    `block.descs`; the answer is the sparse descriptor naming them (the caller keeps it in the block too). Each list's
    heap words stay put while `block.descs` grows; the caller keeps `a` and `block` alive past the call. Once per such
    array per lane run."""
    var plain = _csr_words(a)
    var rows = Int(plain[1])
    var nnz = Int(plain[3])
    var value_dtype = Int(plain[5])
    var index_dtype = Int(plain[7])
    var vw = 4 if value_dtype == MEMBER_F32 else 8
    var iw = 4 if index_dtype == MEMBER_I32 else 8
    for p in range(3):  # small-loop(the descriptor's three parts: data, indices, pointers)
        var part = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
        part[0] = plain[4 + 2 * p]
        part[1] = Int64(value_dtype if p == 0 else index_dtype)
        part[2] = Int64(1)
        part[6] = Int64(nnz if p < 2 else rows + 1)
        part[14] = Int64(vw if p == 0 else iw)
        block.descs.append(part^)
        plain[4 + 2 * p] = Int64(Int(block.descs[len(block.descs) - 1].unsafe_ptr()))
        plain[5 + 2 * p] = Int64(0)  # (unread with the flag, as Python sends it)
    plain[10] = Int64(SPARSE_STRIDED_PARTS)
    _ = len(a.bytes)  # the parts name these bytes: the caller keeps `a` alive past the call
    return plain^


def _named_block(arrays: List[VerifyArray], skip_xy: Bool, mut block: CArrayBlock):
    """The arrays of `arrays` (less "X" and "y" with `skip_xy`) as the NAMED array block of a fit that declares none
    (GradientBoosting's eval_set items, group_id, pairs, pairs_weight; HistGradientBoosting's X_val, y_val,
    sample_weight_val): each a vector or a matrix, checked by the C layer and the core in their words. The bytes are
    read in place: the caller keeps `arrays` alive past the call. Once per such lane run."""
    for k in range(len(arrays)):  # small-loop(the lane's fit arrays: a few)
        ref a = arrays[k]
        if skip_xy and (a.key == "X" or a.key == "y"):
            continue
        block.keys.append(a.key.copy())
        _lend_bytes(block, a)


def _fixture_fit_block(family: Int,handle: Int, index: Int, lane: VerifyLane, x: Int, rows: Int, cols: Int,
                       x_dtype: Int, x_steps: Int, y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int,
                       weights_len: Int, classes: Int, partial: Bool, fit_values: List[SchemaValue]) raises:
    """lane verify-in-core round 2 (sub-lane P; VerifyLane.fit_block): the lane's fixture fit WITH ITS KEYWORD ARRAYS,
    as a caller gives them to a FIT through mojolearn_member_call_named: a fit method that declares an ARRAY BLOCK
    (C54: Sequential.fit's lengths, target_lengths, graph, graph_weight) takes them positional in its declared order
    (`_declared_block`); any other fit takes them BY NAME (`_named_block`). The fixture's class
    count goes as the reserved "__classes__" keyword (the named call's form of mojolearn_member_fit's `classes`; a y
    with no count is routed by the core, MOJOLEARN_CLASSES_GIVEN). The lane's bytes are read in place (no copy). Once
    per such lane run."""
    ref e = schema_estimator_ref(index)[]
    var m = schema_method_find(e, lane.fit_method)
    if m < 0:
        raise Error("RuntimeError: " + _WORDS + e.name + " has no method " + lane.fit_method)
    var block = CArrayBlock()
    if len(e.methods[m].arrays) > 0:
        _declared_block(index, lane.fit_method, lane.fit_block, lane.name, False, block)
    else:
        _named_block(lane.fit_block, False, block)
    var keys = lane.fit_keys.copy()
    var values = fit_values.copy()
    if y != 0 and classes > 0:
        keys.append(String(VERIFY_C_CLASSES_KEYWORD))
        values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(classes), Int64(classes), String("")))
    var result = verify_c_call(family, handle, MEMBER_OP_PARTIAL_FIT if partial else MEMBER_OP_FIT, x, rows, cols,
                               x_dtype, y, y_rows, y_cols, y_dtype, weights, weights_len, MEMBER_F32, keys, values,
                               block.keys, block.datas, block.ranks, block.shapes, block.dtypes, 0, 0, 0, 0,
                               x_steps << VERIFY_C_X_STEPS_SHIFT)
    verify_c_result_free(result)
    _ = len(block.descs)  # the CSR descriptors the fit read through the block's addresses (AGENTS.md part 6)
    _ = len(lane.fit_block)  # the arrays' bytes and extents, read in place


def _fixture_fit_source(handle: Int, lane: VerifyLane, mut fx: VerifyFixture, tamper: Bool) raises -> Bool:
    """lane core-asks (VerifyLane.source_batch; genfix6's open row distributed.sequential_source): the lane's fit from a
    BatchSource of the fixture's ROWS, as a caller's `fit(source=BatchSource(path, batch_size, inputs=('steps',),
    target='targets', shuffle=False))` gives it: the rows written as one-step records (core/verify_batch_shards.mojo
    `batch_source_rows_write`), the source made by name through the C construction, handed to the fit as the ESTIMATOR
    value `source` (its handle: the fit goes through mojolearn_member_call_named, `_fit_c`) beside the lane's fit
    keywords, the fit given no X or y; the source freed after the fit. Under VERIFY_FLAG_TAMPER the fixture's first
    normal X word is bumped BEFORE the rows are written (the fit reads it from the file): True. Once per lane run."""
    if tamper:
        _bump_f32(fx.x, lane.bump)
    var path = batch_source_rows_write(lane.name, fx.x, fx.rows, fx.cols, fx.y)
    var keys: List[String] = [String("path"), String("batch_size"), String("inputs"), String("target"),
                              String("shuffle")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, path^))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(lane.source_batch), String("")))
    var inputs = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("steps"))  # a TEXTS value of one item
    inputs.texts.append(String("steps"))
    values.append(inputs^)
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("targets")))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
    var source = _made(String("BatchSource"), keys, values)
    try:
        var fit_keys = lane.fit_keys.copy()
        var fit_values = _scratch_values(lane.fit_values)
        fit_keys.append(String("source"))
        var handles: List[Int64] = [Int64(source)]
        fit_values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]()))
        _fit_c(_family_of(handle), handle, 0, 0, 0, MEMBER_F32, 0, 0, 0, 0, MEMBER_F32, 0, 0, MEMBER_F32, 0, False,
               fit_keys, fit_values)
    finally:
        _free_handle(source)
    return tamper


def _method_flags(method: SchemaMethod, steps: Int) -> Int:
    """A method call's `flags` word as mojolearn_member_call_named takes it (capi/mojolearn_core.h): a FIT method's fit
    output, any other method's query + 1 (0 none), plus X's step count (MOJOLEARN_X_STEPS). Once per call."""
    var word = 0
    if method.op == MEMBER_OP_FIT:
        word = method.fit_output
    elif method.query >= 0:
        word = method.query + 1
    return word + (steps << VERIFY_C_X_STEPS_SHIFT)


def _result_fields(result: Int) raises -> List[ResultArray]:
    """The fields of RESULT `result` as the C call left them, copied (the RESULT's own record: the store the C readers
    mojolearn_result_get / _fields read; core/result_store.mojo); none for a call that kept no RESULT (0). The caller
    frees the RESULT (`verify_c_result_free`). Once per call whose fields the lane reads."""
    var fields = List[ResultArray]()
    if result == 0:
        return fields^
    var kept = result_at(result)
    for k in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
        fields.append(kept[].arrays[k].copy())
    return fields^


def _result_states(method: SchemaMethod, fields: List[ResultArray]) -> List[Int]:
    """The states a call of `method` MADE, read from its RESULT as a caller reads them (capi/mojolearn_core.h: a
    state output of a call given no dst is the RESULT field of its output's name, two int64 words (family, handle)):
    their handles in output order; none for a method without a state output, or one that made none this call. The
    lane owns them and frees them (`_free_handle`). Once per call."""
    var made = List[Int]()
    for k in range(len(method.out_kinds)):  # small-loop(the outputs of one method)
        if method.out_kinds[k] != SCHEMA_OUT_STATE:
            continue
        var name = method.out_names[k].copy() if k < len(method.out_names) else String("state")
        for f in range(len(fields)):  # small-loop(the RESULT's fields: a handful)
            if fields[f].name == name and fields[f].dtype == MEMBER_I64 and len(fields[f].data) >= 16:
                var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fields[f].data.unsafe_ptr()))
                var state = Int(words[unsafe_offset=1])
                if state != 0:
                    made.append(state)
                break
    _ = len(fields)  # read through the fields' addresses above
    return made^


#: audit w530-t17a: a lane's call "attribute:<name>" (tools/ops/gen_member_schema.py VERIFY_ATTRIBUTE_CALL, the same
#: word): the fitted attribute <name> read and digested (`_attribute_digest`) instead of a method call
comptime VERIFY_ATTRIBUTE_CALL = "attribute:"


def _attribute_is_result(handle: Int, name: String) raises -> Bool:
    """Lane w1373: whether fitted attribute `name` of state `handle` is a meta-estimator's RESULT (the schema's "result":
    a search's best_score_, n_resources_, cv_results_), which mojolearn_estimator_attribute refuses, naming the other
    read. One attribute find per attribute a test reads."""
    ref e = schema_estimator_ref(member_state_find(handle)[].record.index)[]
    var which = schema_attribute_find(e, name)
    return which >= 0 and e.family == MEMBER_FAMILY_ENSEMBLE and e.attributes[which].source == SCHEMA_ATTR_PENDING


def _result_attribute_fields(handle: Int, name: String) raises -> List[ResultArray]:
    """Lane w1373: the fields of RESULT attribute `name` (`_attribute_is_result`) as a caller reads it, through
    mojolearn_estimator_present, copied (the RESULT is freed here): best_score_'s one, cv_results_'s by their names
    (mean_train_score). Of attributes of numbers and texts: one that holds estimators answers new states, which a test
    reads through a call that keeps them. One present and one copy per attribute a test reads."""
    var shown = verify_c_present(handle, name)
    var fields = List[ResultArray]()
    try:
        var kept = result_at(shown)
        for q in range(len(kept[].arrays)):  # small-loop(the attribute's fields: a handful)
            fields.append(kept[].arrays[q].copy())
    finally:
        verify_c_result_free(shown)
    return fields^


def _attribute_read(handle: Int, word: String) raises -> _CallDone:
    """The attribute that `word` ("attribute:<name>") names of the state `handle`, read whole through
    mojolearn_estimator_attribute (its extents, dtype and bytes), as a call that answered one RESULT field of its name under
    "<class>.<attribute>": the one-call form's digest (`_attribute_digest`) and a call among a test's calls
    (`_run_lane_call`, lane w1035). One shape read and one copy a call. An attribute of a meta-estimator that is a
    RESULT (`_attribute_is_result`: a search's best_score_, its cv_results_) answers its fields."""
    var start = String(VERIFY_ATTRIBUTE_CALL).byte_length()
    var name = String(word[byte=start:word.byte_length()])
    var cls = member_state_find(handle)[].record.name.copy()
    if _attribute_is_result(handle, name):
        return _CallDone(List[Int](), _result_attribute_fields(handle, name), cls + "." + name)
    var shape = verify_c_attribute_shape(cls, handle, name)
    var extents = List[Int](capacity=max(len(shape) - 1, 1))
    for a in range(1, len(shape)):  # small-loop(the attribute's axes: at most 8)
        extents.append(shape[a])
    var data = List[UInt8]()
    var dtype = verify_c_attribute_values(cls, handle, name, data)
    var fields = List[ResultArray]()
    fields.append(result_shaped(name.copy(), dtype, extents, data^))
    return _CallDone(List[Int](), fields^, cls + "." + name)


#: lane w1076: a call among a test's calls, "get_params:<name>" (tools/ops/gen_member_schema.py VERIFY_PARAM_CALL, the same
#: word): get_params()[name] of the state as it stands there
comptime VERIFY_PARAM_CALL = "get_params:"


#: lane w1350: the one value of a make call that takes its parameters from a state ({"key": "*params", "ref": "lane" or
#: "make:<k>"}; tools/ops/gen_member_schema.py VERIFY_PARAMS_OF, the same word): cls(**state.get_params(deep=False))
comptime VERIFY_PARAMS_OF = "*params"


def _params_of(handle: Int, mut keys: List[String], mut values: List[SchemaValue]) raises:
    """`keys` and `values` become every parameter of the state `handle` as a caller reads them (core/verify_c.mojo
    `verify_c_param_names`, `verify_c_param_value`). A parameter that holds an estimator, a dict or a tree is refused: only
    its kind is read there. Once per such make call."""
    keys = List[String]()
    values = List[SchemaValue]()
    var listed = verify_c_param_names(handle)
    var names = listed.split("\n")
    for k in range(1, len(names)):  # small-loop(the state's parameters)
        var key = String(names[k])
        if key.byte_length() == 0:
            continue
        var value = verify_c_param_value(handle, key)
        if value.kind > SCHEMA_VALUE_NUMBERS:
            raise Error("RuntimeError: " + _WORDS + "get_params()['" + key + "'] is no number, text, tuple or None")
        keys.append(key^)
        values.append(value^)


def _param_read(handle: Int, word: String) raises -> _CallDone:
    """get_params()[name] of the state `handle`, the name `word` ("get_params:<name>") gives, read as a caller reads it
    (core/verify_c.mojo `verify_c_param_text`: "<kind>:<integer>:<number's word>:.."), as a call that answered one float64
    of that name. A parameter that is a number only; any other is refused in words. One read a call."""
    var start = String(VERIFY_PARAM_CALL).byte_length()
    var name = String(word[byte=start:word.byte_length()])
    var cls = member_state_find(handle)[].record.name.copy()
    var said = verify_c_param_text(handle, name)
    var parts = said.split(":")
    var kind = Int(atol(String(parts[0])))
    var number: Float64
    if len(parts) > 2 and (kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL):
        number = Float64(atol(String(parts[1])))
    elif len(parts) > 2 and kind == SCHEMA_VALUE_FLOAT:
        number = bitcast[DType.float64](Int64(atol(String(parts[2]))))
    else:
        raise Error("RuntimeError: " + _WORDS + "get_params()['" + name + "'] of " + cls + " is no number: " + said)
    var bits = bitcast[DType.uint64](number)
    var data = List[UInt8](capacity=8)
    for b in range(8):  # small-loop(the eight bytes of one float64, the lowest first)
        data.append(UInt8((bits >> UInt64(8 * b)) & UInt64(255)))
    var fields = List[ResultArray]()
    fields.append(ResultArray(name.copy(), MEMBER_F64, 0, 1, 0, data^))
    return _CallDone(List[Int](), fields^, cls + ".get_params")


def _attribute_digest(handle: Int, lane: VerifyLane, judge: Bool, mut judged: VerifyJudged) raises -> String:
    """THE DIGEST OF ONE FITTED ATTRIBUTE (audit w530-t17a): the attribute `lane.call_method` names after
    VERIFY_ATTRIBUTE_CALL, read whole through mojolearn_estimator_attribute as a caller reads it (core/verify_c.mojo
    `verify_c_attribute_shape`, `verify_c_attribute_values`: its extents, dtype and bytes), digested as one RESULT field
    under "<class>.<attribute>" (core/member_digest.mojo `result_digest_hex`). It is how a rider judges an
    intermediate result made at its first read from the fitted state, which digest_ does not hash (member_digest
    `_run_names`: GARCH resid_, ARIMA fittedvalues_, ...), on its owner's one fit; reading it is what makes it. Once per
    such rider, after the fit; no input is read (a tamper reaches it through the fit). `judge`: the values the lane's
    own "expect" states are judged on the field the digest hashes (lane w718: CompoundKernel's theta)."""
    var done = _attribute_read(handle, lane.call_method)
    if judge and lane.states_answer():
        _judge(lane, List[ResultArray](), done.kept, judged)
    return result_digest_hex(done.name, done.kept)


def _call_digest(handle: Int, index: Int, lane: VerifyLane, mut fx: VerifyFixture, tamper: Bool,
                 held: List[Int], judge: Bool, mut judged: VerifyJudged) raises -> String:
    """The lane's ONE method call (lane VERIFY-COVER) on its state `handle`, THROUGH mojolearn_member_call_named as a
    caller makes it with no output buffers and a RESULT asked (every output sized and kept by the core under its name;
    the method's query in the flags), on what the lane's call reads of its fixture (nothing, X, or X and y); its
    digest the RESULT's, read through mojolearn_result_digest under "<class>.<method>" (a call that made a STATE: that
    state's member digest; `digest_make`: that make's). `tamper`: the first word of X is changed (the caller checked
    the call reads X).
    THE ANSWER (`judge`: the lane's run is not an input tamper): a lane whose digest is this call's RESULT judges the
    expectations its joined member case states for this call (tools/ops/gen_verify_table.py `member_join`) against
    the RESULT's fields read in place before it is freed (`_judge_result`: the bytes the digest reads; no copy, no
    second call, no download), into `judged`."""
    if lane.call_method.startswith(VERIFY_ATTRIBUTE_CALL):
        return _attribute_digest(handle, lane, judge, judged)
    ref e = schema_estimator_ref(index)[]
    var m = schema_method_find(e, lane.call_method)
    if m < 0:
        raise Error("RuntimeError: " + _WORDS + e.name + " has no method " + lane.call_method)
    var op = e.methods[m].op
    if op == MEMBER_OP_FIT:
        raise Error("RuntimeError: " + _WORDS + lane.name + "'s call " + lane.call_method + " is a fit: a lane's "
            + "fit is its fit_method")
    if tamper and len(fx.bytes) > 0:
        _bump_text(fx.bytes, lane.bump)  # the TEXT fixture's X is its bytes (lane wire-core3)
    elif tamper:
        _bump_f32(fx.x, lane.bump)
    var family = _family_of(handle)
    var score_pairs = List[Float32]()  # W5: the PAIRS y of a MultiOutput score (empty: no heap)
    var x = 0
    var rows = 0
    var cols = 0
    var x_dtype = MEMBER_F32
    var steps = 0
    var y = 0
    var y_rows = 0
    var y_cols = 0
    var y_dtype = MEMBER_F32
    if lane.call_input != VERIFY_INPUT_NONE and fx.rows > 0 and len(fx.x) > 0:
        x = Int(fx.x.unsafe_ptr())
        rows = fx.rows
        cols = fx.cols
        # lane w10-glcm: a SEQUENCE fixture's L (15 / 16), as the fit's X carries it (`_fixture_fit`); since
        # 21238286e2 a neural block's forward / decode refuses a 2-D x (steps 0), so the 20 block, decode-session and
        # state lanes were refused 'got a 2-D x of shape (2, 48)'. 0 for every other fixture
        steps = fx.steps
    if lane.call_input == VERIFY_INPUT_XY and fx.rows > 0:
        y = Int(fx.y.unsafe_ptr())
        y_rows = fx.rows
        y_cols = 1
        # WIRING fix-classical W2 (applied by audit verify-parts, 2026-12-09; 19 score lanes): a classifier fitted on
        # the fixture's int32 codes (`_fixture_fit`) scores the same codes, never the float y (a C caller's score
        # takes y alone: the call has no class count). (fix-trees-meta W2, merged: the score gets the y the fixture
        # fit got, `_y_as_codes`: a META over a classifier too. W5: a fit on the PAIRS y (MultiOutput) is scored on
        # the same two columns, `score_pairs`; a call takes no Y_MATRIX mark, only a fit strips it)
        if lane.fit_form == VERIFY_FIT_Y_PAIRS:
            score_pairs = List[Float32](length=2 * fx.rows, fill=Float32(0.0))
            for i in range(fx.rows):  # small-loop(the fixture's rows: a dozen, once per lane call)
                score_pairs[2 * i] = fx.codes[i].cast[DType.float32]()
                score_pairs[2 * i + 1] = fx.y[i]
            y = Int(score_pairs.unsafe_ptr())
            y_cols = 2
        elif (len(fx.codes) >= fx.rows and lane.fit_method.byte_length() > 0
                and _y_as_codes(handle, _fit_inputs(index, lane.fit_method), fx, lane)):
            y = Int(fx.codes.unsafe_ptr())
            y_dtype = MEMBER_I32
    if len(fx.bytes) > 0 and lane.call_input != VERIFY_INPUT_NONE:
        # THE TEXT FIXTURE (lane LM1 G8; contract A6): the documents' bytes and their lengths, as given
        x = Int(fx.bytes.unsafe_ptr())
        rows = 1
        cols = len(fx.bytes)
        x_dtype = MEMBER_U8
        steps = 0
        y = Int(fx.lengths.unsafe_ptr()) if len(fx.lengths) > 0 else 0
        y_rows = len(fx.lengths) if y != 0 else 0
        y_cols = 1 if y != 0 else 0
        y_dtype = MEMBER_I64
    # lane rt4-neural: the call's references to earlier makes (an nn3 "refs_call": forward's state), handed over as
    # MOJOLEARN_VALUE_ESTIMATOR keywords; `_estimator_state` left them out of the construction. A lane without them
    # reads its own lists (two empty-list copies per lane run)
    var call_keys = lane.call_keys.copy()
    var call_values = lane.call_values.copy()
    if _has_call_refs(lane):
        for r in range(len(lane.refs)):  # small-loop(the lane's references: a few)
            if _call_ref(lane, lane.refs[r].param):
                call_keys.append(lane.refs[r].param.copy())
                call_values.append(_ref_value(lane.refs[r], held))
    var name = e.name + "." + lane.call_method
    var value_word = List[UInt8](length=8, fill=UInt8(0))  # the call's value word (`_value_scalars`)
    var result = verify_c_call(family, handle, op, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype, 0, 0,
                               MEMBER_F32, call_keys, call_values, List[String](), List[Int](), List[Int64](),
                               List[Int](), List[Int64](), 0, 0, 0, 0, _method_flags(e.methods[m], steps),
                               Int(value_word.unsafe_ptr()))
    _ = len(value_word)  # written through its address by the call (AGENTS.md part 6)
    _ = len(fx.x)  # the call read the fixture's lists through their addresses: alive past it (AGENTS.md part 6)
    _ = len(fx.y)
    _ = len(fx.codes)  # W2: a score call reads the codes
    _ = len(score_pairs)  # W5: read as the call's y
    _ = len(fx.bytes)
    _ = len(fx.lengths)
    var digest = String("")
    try:
        if e.methods[m].has_state_output():
            # a call whose output is a NEW STATE (lane LM1 G8: BpeVocabularyTrainer.train): the state the C call
            # minted (its RESULT's state field), its member digest the lane's, the state freed
            var made = _result_states(e.methods[m], _result_fields(result))
            if len(made) == 0:
                raise Error("RuntimeError: " + _WORDS + lane.name + "." + lane.call_method + " made no state")
            try:
                digest = verify_c_digest(_family_of(made[0]), made[0])
            except error:
                _free_held(made)
                raise error^
            _free_held(made)
        elif lane.digest_make >= 0:
            # lane rt4-neural: an nn3 "then_digest" (Mamba1State's lane: forward updates the state it is given): the
            # digest is that make's member digest after the call, as `_function_digest_with` answers it for a function
            # lane (it was read for function lanes only: an estimator lane digested the call's outputs)
            if lane.digest_make >= len(held):
                raise Error("RuntimeError: " + _WORDS + lane.name + " digests make " + String(lane.digest_make)
                    + " of " + String(len(held)))
            digest = verify_c_digest(_family_of(held[lane.digest_make]), held[lane.digest_make])
        else:
            if lane.batch:
                # lane verify-in-core: the old `batch` part
                _batch_check(handle, family, index, m, lane, fx, _result_fields(result))
            # an admit method's scalar output is its value word (`_value_scalars`), judged beside the RESULT's fields and
            # digested when it is the call's one answer (`_call_part`'s rule)
            var value_scalars = List[ResultArray]()
            var no_field = result == 0 or len(result_at(result)[].arrays) == 0
            if result != 0:
                value_scalars = _value_scalars(e.methods[m], result_at(result)[].arrays, value_word)
            else:
                value_scalars = _value_scalars(e.methods[m], List[ResultArray](), value_word)
            if judge and len(lane.expect_names) > 0:
                # THE ANSWER: the RESULT's fields in place, before the digest reads the same bytes (a RESULT 0: the
                # call kept nothing, so no output it states exists)
                _judge_result(lane, value_scalars, result, judged)
            if no_field and len(value_scalars) > 0:
                digest = result_digest_hex(name, value_scalars)
            elif result != 0:
                digest = verify_c_result_digest(result, name)  # as a caller digests the call's RESULT
            else:
                digest = result_digest_hex(name, List[ResultArray]())  # a call that kept nothing: no field
    except error:
        verify_c_result_free(result)
        raise error^
    verify_c_result_free(result)
    return digest^


def _rows_result(handle: Int, family: Int, index: Int, m: Int, lane: VerifyLane, x: List[Float32], rows: Int,
                 cols: Int, steps: Int) raises -> List[ResultArray]:
    """`_batch_check`'s one call: the lane's method on `rows` x `cols` float32 rows `x` (`steps` a SEQUENCE fixture's
    L, 0 otherwise) through mojolearn_member_call_named, every output kept; its RESULT's fields (the RESULT freed)."""
    ref e = schema_estimator_ref(index)[]
    # (lane w10-glcm: X's steps as `_call_digest` gives them; a neural block refuses a 2-D x)
    var result = verify_c_call(family, handle, e.methods[m].op, Int(x.unsafe_ptr()), rows, cols, MEMBER_F32, 0, 0, 0,
                               MEMBER_F32, 0, 0, MEMBER_F32, lane.call_keys, lane.call_values, List[String](),
                               List[Int](), List[Int64](), List[Int](), List[Int64](), 0, 0, 0, 0,
                               _method_flags(e.methods[m], steps))
    _ = len(x)  # the call read these rows through their address: alive past it (AGENTS.md part 6)
    var kept = List[ResultArray]()
    try:
        kept = _result_fields(result)
    except error:
        verify_c_result_free(result)
        raise error^
    verify_c_result_free(result)
    return kept^


def _batch_check(handle: Int, family: Int, index: Int, m: Int, lane: VerifyLane, fx: VerifyFixture,
                 kept: List[ResultArray]) raises:
    """lane verify-in-core (2026-12-08; the old Python verify's per-lane `batch` part, `_batch_decl(_rows_calls(...))`,
    now in the core): the lane's call on its fixture's X split in two (the first half of the rows, then the rest)
    must answer, row for row, the bytes of the call on the whole X (`kept`): every output whose leading extent is
    the fixture's rows (a rank 1 or 2 field) is compared; a scalar or a field of another extent is not. Only a call
    that reads X alone (VERIFY_INPUT_X) on a float32 fixture; any other lane passes over. Refused in words naming the
    first field that differs. Once per such lane, two more calls."""
    var rows = fx.rows
    var cols = fx.cols
    if lane.call_input != VERIFY_INPUT_X or len(fx.bytes) > 0 or rows < 2 or len(fx.x) < rows * cols:
        return
    var h = rows // 2
    var top = List[Float32](capacity=h * cols)
    for i in range(h * cols):  # small-loop(the light fixture's first rows: tens of values)
        top.append(fx.x[i])
    var low = List[Float32](capacity=(rows - h) * cols)
    for i in range(h * cols, rows * cols):  # small-loop(the light fixture's other rows)
        low.append(fx.x[i])
    var a = _rows_result(handle, family, index, m, lane, top, h, cols, fx.steps)
    var b = _rows_result(handle, family, index, m, lane, low, rows - h, cols, fx.steps)
    if len(a) != len(kept) or len(b) != len(kept):
        raise Error("ValueError: " + _WORDS + lane.name + "." + lane.call_method + " answers " + String(len(a))
            + " and " + String(len(b)) + " fields on the two halves of its rows, " + String(len(kept)) + " on all")
    for k in range(len(kept)):  # small-loop(the call's outputs: a few)
        if kept[k].rank < 1 or kept[k].rank > 2 or kept[k].rows != rows:
            continue
        var per = kept[k].byte_count() // rows
        # wave3 audit (identity.x-neighbors-svm-precomputed / .svr, smoke 5767d8c673 'differs when its rows are called
        # in two halves (rows 0..1 and 1..3)'): a half is compared by ITS FIELD's bytes (`byte_count`: rows x cols x
        # the item), never by its buffer's length. The door allocates a sized output at max(bytes, 8)
        # (core/member_host_door.mojo `member_host_call_result`, `first`), so a one-row, one-column float32 half (4
        # bytes: the 3-row square fixture's first half) held 8 and was refused with equal values. The product was
        # row-independent all along; the four readings and the trace prints were chasing this check
        var same = (a[k].byte_count() == h * per and b[k].byte_count() == (rows - h) * per
                    and len(a[k].data) >= h * per and len(b[k].data) >= (rows - h) * per)
        if same:
            for j in range(h * per):  # small-loop(one field's bytes: the light fixture's rows)
                if a[k].data[j] != kept[k].data[j]:
                    same = False
                    break
        if same:
            for j in range((rows - h) * per):  # small-loop(one field's bytes: the light fixture's rows)
                if b[k].data[j] != kept[k].data[h * per + j]:
                    same = False
                    break
        if not same:
            raise Error("ValueError: " + _WORDS + lane.name + "." + lane.call_method + ": output " + kept[k].name
                + " differs when its rows are called in two halves (rows 0.." + String(h) + " and " + String(h)
                + ".." + String(rows) + ")")


def _fixture_fit_digest(handle: Int, index: Int, lane: VerifyLane, mut fx: VerifyFixture, tamper: Bool,
                        held: List[Int], mut judged: VerifyJudged, mut riders: VerifyRiders) raises -> String:
    """The lane's state `handle` fitted on its fixture (`_fixture_fit`; lane VERIFY-COVER: no fit when the lane has no
    FIT method), then the digest of the fitted state through mojolearn_member_digest, or (lane VERIFY-COVER) of its one
    call's RESULT (`_call_digest`), or (interface version 13) of its MULTI-CALL run (`_calls_digest`): every step
    through the C functions, as a caller makes it. Under VERIFY_FLAG_TAMPER one input word is changed: the fit's
    first, else the call's X, else the calls' first array."""
    if len(lane.fit_arrays) > 0:
        # lane verify-forms: the fit on the lane's own arrays, its fit output digested (`_own_fit_digest`; the
        # generator gives such a lane no call, no calls and no fixture fit). One length test for every other lane
        return _own_fit_digest(handle, index, lane, tamper, judged)
    var calls = lane.call_method.byte_length() > 0
    var multi = len(lane.calls) > 0 and not lane.calls_first
    var call_reads = (calls and lane.call_input != VERIFY_INPUT_NONE) or multi
    var tampered = False
    if lane.calls_first:
        # contract B7 (lane wire-gen2, nn2a W8): the calls BUILD the state (Sequential's layers, compile) before its
        # fit; the digest is then the fitted state's (or the lane's one call's)
        _run_calls(lane, handle, held)
    if len(lane.set_keys) > 0 and not (lane.set_after_fit and (lane.fit_method.byte_length() > 0 or multi)):
        _set_params(handle, lane)  # lane verify-in-core round 2: set_params on the made state, before its fit
    if lane.fit_method.byte_length() > 0:
        if len(lane.set_keys) > 0 and lane.set_after_fit:
            # lane verify-in-core round 2 (the old public-set-params lane): fitted, set_params, fitted again; the
            # first fit is never tampered (the second's input is)
            var first = verify_fixture(lane.fixture)
            _ = _fixture_fit(handle, index, lane, first, False, call_reads)
            _set_params(handle, lane)
        tampered = _fixture_fit(handle, index, lane, fx, tamper, call_reads)
    elif tamper and not call_reads and not _files_take_tamper(lane):
        # (lane verify-in-core round 2: a lane whose files take the tamper, `_lane_files`, reads its moved word there)
        raise Error("ValueError: " + _WORDS + lane.name + " reads no input word to tamper with")
    if multi:
        # (THE ANSWER: judged only when the LANE's run is not tampered, wherever its tamper landed; lane w520-d2a: a
        # multi-call owner's riders each digest one call of this same run, `_calls_digest`)
        if lane.peer_listens:  # lane w1031: the calls beside a listening peer (one Bool a multi-call lane run)
            return _calls_beside_listener(lane, handle, held, tamper and not tampered, not tamper, judged, riders)
        return _calls_digest(lane, handle, held, tamper and not tampered, not tamper, judged, riders)
    if len(riders.lanes) == 0:
        if not calls:
            var fitted = verify_c_digest(_family_of(handle), handle)
            if not tamper and _has_call_entries(lane, VERIFY_CALL_ATTRIBUTES):
                _attributes_judge(lane, handle, judged)  # THE ANSWER: the fitted attributes' shapes, after the digest
            return fitted^
        return _call_digest(handle, index, lane, fx, tamper and not tampered, held, not tamper, judged)
    # lane w520-v1 (B3): an owner with RIDERS. Its own digest first; a refusal of its own call is its own (audit
    # w520-v1a: a rider's run never ran the owner's call, so the riders still run on the fit and the owner's refusal
    # is raised after them). Then THE RIDERS' calls on this one fit (`_riders_run`): the fit's moved word reached them
    # when the fit took the tamper; else the owner's call moved X in `fx` when it reads X (once, as each rider's own
    # run moved it once)
    var digest = String("")
    var own_refusal = String("")
    try:
        if not calls:
            digest = verify_c_digest(_family_of(handle), handle)
            if not tamper and _has_call_entries(lane, VERIFY_CALL_ATTRIBUTES):
                _attributes_judge(lane, handle, judged)  # THE ANSWER: the fitted attributes' shapes, after the digest
        else:
            digest = _call_digest(handle, index, lane, fx, tamper and not tampered, held, not tamper, judged)
    except error:
        own_refusal = String(error)
    var x_moved = tamper and not tampered and calls and lane.call_input != VERIFY_INPUT_NONE
    var no_word_left = lane.fit_method.byte_length() > 0 or not _files_take_tamper(lane)
    _riders_run(handle, index, fx, tamper, tampered, x_moved, no_word_left, held, riders)
    if own_refusal.byte_length() > 0:
        raise Error(own_refusal)
    return digest^


def _set_params(handle: Int, lane: VerifyLane) raises:
    """lane verify-in-core round 2 (sub-lane P; the old get/set_params lanes): set_params on the lane's state with
    VerifyLane.set_keys / set_values through mojolearn_estimator_set_params, as a caller sets them (the state made
    again from the merged values in place, its fit carried). An unknown name or a refused value is refused in the
    entry's words (an expect_refusal lane). Once per such lane run."""
    verify_c_set_params(handle, lane.set_keys, lane.set_values)


def _own_fit_digest(handle: Int, index: Int, lane: VerifyLane, tamper: Bool, mut judged: VerifyJudged) raises -> String:
    """lane verify-forms (2026-12-08; VerifyLane.fit_arrays; coverage round 4's "not covered": the core verify fitted
    label transformers on class codes only and ran no fit output, so MultiLabelBinarizer's classes=, LabelBinarizer's
    2-D indicator y and TargetEncoder's cv, which only fit_transform reads, had no lane): the lane's own state fitted
    through `lane.fit_method` on the lane's OWN case arrays ("X", and "y" as the caller holds it: raw labels, an
    indicator matrix, targets), THROUGH mojolearn_member_call_named as a caller runs a fit output into its own dst
    (operation FIT, the fit output in the flags, the dst of the lane's `fit_dst_shape` / `fit_dst_dtype`, y routed by
    the core: MOJOLEARN_CLASSES_GIVEN). The digest: the fit output's (the dst the call wrote; a fit whose outputs are
    a RESULT: that RESULT's, through mojolearn_result_digest) under "<class>.<method>", or the fitted state's for a
    method without a fit_output. Under VERIFY_FLAG_TAMPER the first numeric word of the first array is moved
    (`_bump_first`; a lane lists y first to tamper with a label). Once per such lane run.
    THE ANSWER (an untampered run, 2026-12-15): the fit output is judged against the lane's expectations as any call's
    output (`_judge_result` on the RESULT read in place before it is freed; `_judge` on the dst the call wrote, the
    field "output"), before its digest reads the same bytes; a fit with no fit output is the fitted state's digest
    (`_attributes_judge`: its fitted attributes' shapes)."""
    ref e = schema_estimator_ref(index)[]
    var m = schema_method_find(e, lane.fit_method)
    if m < 0:
        raise Error("RuntimeError: " + _WORDS + e.name + " has no method " + lane.fit_method)
    if e.methods[m].op != MEMBER_OP_FIT:
        raise Error("RuntimeError: " + _WORDS + lane.name + "'s fit_method " + lane.fit_method + " is no fit")
    var fit_output = e.methods[m].fit_output
    var family = _family_of(handle)
    var own = lane.fit_arrays.copy()
    if tamper and not _bump_first(own, lane.bump):
        raise Error("ValueError: " + _WORDS + lane.name + "'s fit arrays hold no numeric word to tamper with")
    var x_at = -1
    var y_at = -1
    for k in range(len(own)):  # small-loop(the lane's fit arrays: X and y)
        if own[k].key == "X":
            x_at = k
        elif own[k].key == "y":
            y_at = k
    var x = 0  # X: none (NULL, 0 x 0: a label-only fit, as `_fixture_fit` hands LabelBinarizer's)
    var n = 0
    var d = 0
    var x_dtype = MEMBER_F32
    var x_words = List[Int64]()  # lane verify-in-core round 3: a CSR X's descriptor (none for every other lane)
    var x_steps = 0  # a rank-3 X's steps (a recurrent fit on the lane's own sequences), in the call's flags
    if x_at >= 0 and len(own[x_at].shape) >= 1 and Int(own[x_at].shape[0]) > 0:
        n = Int(own[x_at].shape[0])
        d = Int(own[x_at].shape[1]) if len(own[x_at].shape) == 2 else 1
        if len(own[x_at].shape) == 3:
            # X (n, T, f): its rows of T f words and T in the flags, as `_fit_c` hands the shared fixture's sequences
            # (a recurrent classifier fitted with one label a step on its own (n, T) y)
            x_steps = Int(own[x_at].shape[1])
            d = x_steps * Int(own[x_at].shape[2])
        if own[x_at].dtype == VERIFY_ARRAY_CSR:
            # lane verify-in-core round 3 (sub-lane P3; the old x-decomp-pca-csr): a SPARSE X, its descriptor as the C
            # caller's x with x_dtype MOJOLEARN_LAYOUT_SPARSE (the method's sparse rule admits it in core)
            x_words = _csr_words(own[x_at])
            x = Int(x_words.unsafe_ptr())
            x_dtype = MEMBER_LAYOUT_SPARSE
        else:
            x = Int(own[x_at].bytes.unsafe_ptr())
            x_dtype = own[x_at].dtype
    var y = 0
    var y_rows = 0
    var y_cols = 0
    var y_word = MEMBER_F32
    if y_at >= 0 and len(own[y_at].shape) >= 1 and Int(own[y_at].shape[0]) > 0:
        y = Int(own[y_at].bytes.unsafe_ptr())
        y_rows = Int(own[y_at].shape[0])
        y_cols = Int(own[y_at].shape[1]) if len(own[y_at].shape) == 2 else 1
        y_word = own[y_at].dtype
        if len(own[y_at].shape) == 2:
            y_word = y_word | MEMBER_Y_MATRIX  # a 2-D y is a matrix (LabelBinarizer's indicator), as an adapter marks it
    # lane verify-in-core round 3 (sub-lane P3; the old umap-supplied-graph): the lane's arrays that are neither X nor y
    # are the fit method's DECLARED arrays (C54: UMAP.fit's graph, a CSR), in its declared order (`_declared_block`);
    # audit w726a: of a fit that declares none, its keyword arrays by name (`_named_block`: HistGradientBoosting's
    # X_val, y_val, sample_weight_val), so a lane can list one of them first and the tamper moves it
    var block = CArrayBlock()
    if len(own) > (1 if x_at >= 0 else 0) + (1 if y_at >= 0 else 0):
        if len(e.methods[m].arrays) > 0:
            _declared_block(index, lane.fit_method, own, lane.name, True, block)
        else:
            _named_block(own, True, block)
    var fit_values = _scratch_values(lane.fit_values)
    var name = e.name + "." + lane.fit_method
    # lane w702: the lane's "sample_weight" goes to its own-array fit too (one weight per row of its X, as
    # `_fixture_fit` hands a fixture fit's); such a lane fitted unweighted in silence before
    var weights = 0
    var weights_len = len(lane.fit_weights)
    if weights_len > 0:
        if weights_len != n:
            raise Error("ValueError: " + _WORDS + lane.name + " gives " + String(weights_len)
                + " sample weights for " + String(n) + " rows")
        weights = Int(lane.fit_weights.unsafe_ptr())
    if fit_output == 0:
        var none = verify_c_call(family, handle, MEMBER_OP_FIT, x, n, d, x_dtype, y, y_rows, y_cols, y_word, weights,
                                 weights_len, MEMBER_F32, lane.fit_keys, fit_values, block.keys, block.datas, block.ranks,
                                 block.shapes, block.dtypes, 0, 0, 0, 0, x_steps << VERIFY_C_X_STEPS_SHIFT)
        verify_c_result_free(none)
        _ = len(own)  # the fit read the arrays through their addresses: alive past it (AGENTS.md part 6)
        _ = len(x_words)  # lane verify-in-core round 3: a CSR X's descriptor
        _ = len(block.descs)  # and the declared arrays' descriptors
        _ = len(lane.fit_weights)  # and the weights
        var fitted = verify_c_digest(family, handle)
        if not tamper and _has_call_entries(lane, VERIFY_CALL_ATTRIBUTES):
            _attributes_judge(lane, handle, judged)  # THE ANSWER: the fitted attributes' shapes, after the digest
        return fitted^
    # lane w484a: a lane whose dst is "result" (no dtype, no shape) asks the fit output with NO dst, as a caller
    # holding no buffer does (the core sizes and keeps it: capi `_fit_output_result`; UMAP.fit_transform(None,
    # graph=G) sized from the graph); every other lane gives its dst as before
    var no_dst = lane.fit_dst_dtype < 0 and len(lane.fit_dst_shape) == 0
    if not no_dst and (lane.fit_dst_dtype < 0 or len(lane.fit_dst_shape) == 0 or len(lane.fit_dst_shape) > 2):
        raise Error("RuntimeError: " + _WORDS + lane.name + "'s " + lane.fit_method + " writes a fit output: the "
            + "lane gives its dst's shape (rank 1 or 2) and dtype, or none (\"result\")")
    var out_rows = 0 if no_dst else Int(lane.fit_dst_shape[0])
    var out_cols = Int(lane.fit_dst_shape[1]) if len(lane.fit_dst_shape) == 2 else 0
    var dst = List[UInt8](length=max(out_rows * max(out_cols, 1) * _element_width(lane.fit_dst_dtype), 1),
                          fill=UInt8(0))
    var result = verify_c_call(family, handle, MEMBER_OP_FIT, x, n, d, x_dtype, y, y_rows, y_cols, y_word, weights,
                               weights_len, MEMBER_F32, lane.fit_keys, fit_values, block.keys, block.datas, block.ranks,
                               block.shapes, block.dtypes, 0 if no_dst else Int(dst.unsafe_ptr()),
                               len(lane.fit_dst_shape), 0 if no_dst else Int(lane.fit_dst_shape.unsafe_ptr()),
                               lane.fit_dst_dtype, fit_output + (x_steps << VERIFY_C_X_STEPS_SHIFT))
    _ = len(own)  # the fit read the arrays through their addresses: alive past it (AGENTS.md part 6)
    _ = len(x_words)  # lane verify-in-core round 3: a CSR X's descriptor
    _ = len(block.descs)  # and the declared arrays' descriptors
    _ = len(lane.fit_dst_shape)  # the dst's extents, read through their address
    _ = len(lane.fit_weights)  # and the weights
    if result != 0:
        # a fit whose outputs are a RESULT (its width known only after the fit: the call wrote no dst): the RESULT's
        # digest, as a caller reads it
        if not tamper and len(lane.expect_names) > 0:
            _judge_result(lane, List[ResultArray](), result, judged)  # THE ANSWER: its fields in place
        var answered = String("")
        try:
            answered = verify_c_result_digest(result, name)
        except error:
            verify_c_result_free(result)
            raise error^
        verify_c_result_free(result)
        _ = len(dst)
        return answered^
    if no_dst:
        raise Error("RuntimeError: " + _WORDS + lane.name + "'s " + lane.fit_method + " asked with no dst kept no "
            + "output (the core sizes and keeps a fit output asked with none)")
    var kept = List[ResultArray]()
    kept.append(ResultArray(String("output"), lane.fit_dst_dtype, len(lane.fit_dst_shape), out_rows, out_cols, dst^))
    if not tamper and len(lane.expect_names) > 0:
        _judge(lane, List[ResultArray](), kept, judged)  # THE ANSWER: the dst the call wrote, as its digest reads it
    return result_digest_hex(name, kept)


def _made(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """Schema estimator `name` made by name THROUGH THE C CONSTRUCTION (core/verify_c.mojo `verify_c_new`:
    mojolearn_estimator_new_named, or _new_with_handles for values naming states), the values as a caller hands them:
    its handle. THE ONE CONSTRUCTION of the verify (lane w110-verify-c-interface: was the core's own steps). The family
    the entry answered is the one a caller names in every later call, so it must be the made state's own (`_family_of`
    reads it from here on): refused in words otherwise, the state freed (a forest's from_arrays state is a RandomForest* /
    ExtraTrees* one: the entry answers that family). Once per construction."""
    var family = 0
    var handle = verify_c_new(name, keys, values, family)
    var own = member_state_find(handle)[].family
    if own != family:
        _free_handle(handle)
        raise Error("RuntimeError: " + _WORDS + "mojolearn_estimator_new_named answered family " + String(family)
            + " for " + name + ", and the state it made is of family " + String(own) + ": a caller's later calls of "
            + "the state name the family it was answered")
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # THE CPU ROUTE (2026-12-17): device='cpu' asked of this GPU library must be made by the CPU column's library
        # beside it (its C functions forward the construction). Its bits equal this column's by design, so only the
        # state's recorded library tells a forward from a GPU library that answered device='cpu' itself (device=
        # recorded and not obeyed). A scan of the construction's few keys, a GPU column's verify only
        if _asks_device_cpu(keys, values):
            var library = member_state_find(handle)[].library
            if library != COLUMN_FORWARD_CPU_LIBRARY:
                _free_handle(handle)
                raise Error("ValueError: " + _WORDS + name + " was made with device='cpu', and this "
                    + member_route_column_name() + " library made it itself (its state's library word "
                    + String(library) + "; the CPU column's library is " + String(COLUMN_FORWARD_CPU_LIBRARY)
                    + "): device='cpu' was recorded and not obeyed")
    return handle


#: rt4 round 2 (2026-12-08): a TEXT value may name a TEXT attribute of one of the lane's makes, computed by the core
#: at verify time: "{attribute:make:<k>:<name>}" is replaced by that attribute's text (lm_corpus's checkpoint record
#: names the identity, SHA-256 included, of the vocabulary the lane's own tokenizer make holds; was a placeholder hash
#: no run could match)
comptime _ATTRIBUTE_MARK = "{attribute:make:"


def _attribute_text(handle: Int, name: String) raises -> String:
    """The text of TEXT attribute `name` of the made state `handle`, read through mojolearn_estimator_attribute as a
    caller reads it (core/verify_c.mojo `verify_c_attribute_text`: the state's own class names the attribute). Once
    per marked value."""
    var entry = member_state_find(handle)
    return verify_c_attribute_text(entry[].record.name, handle, name)


def _attribute_values(mut values: List[SchemaValue], held: List[Int], lane: VerifyLane) raises:
    """Each TEXT value holding "{attribute:make:<k>:<name>}" gets the text of make k's attribute `name` in its place
    (`_attribute_text`). One `find` per TEXT value of a lane with makes; nothing for any other lane."""
    for v in range(len(values)):  # small-loop(the lane's values: a few)
        if values[v].kind != SCHEMA_VALUE_TEXT:
            continue
        var at = values[v].text.find(_ATTRIBUTE_MARK)
        while at >= 0:  # small-loop(the marks in one value: one)
            var text = values[v].text.copy()
            var from_k = at + _ATTRIBUTE_MARK.byte_length()
            var tail = String(text[byte=from_k:text.byte_length()])
            var colon = tail.find(":")
            var close = tail.find("}")
            if colon >= 0:
                colon += from_k
            if close >= 0:
                close += from_k
            if colon < 0 or close < colon:
                raise Error("RuntimeError: " + _WORDS + lane.name + ": a value's attribute mark is "
                    + "{attribute:make:<k>:<name>}")
            var k = Int(String(text[byte=from_k:colon]))
            if k < 0 or k >= len(held):
                raise Error("RuntimeError: " + _WORDS + lane.name + " names the attribute of make " + String(k) + " of "
                    + String(len(held)))
            var name = String(text[byte=colon + 1:close])
            var replaced = String(text[byte=0:at]) + _attribute_text(held[k], name) + String(
                text[byte=close + 1:text.byte_length()])
            values[v].text = replaced^
            at = values[v].text.find(_ATTRIBUTE_MARK)


def _ref_value(r: VerifyRef, held: List[Int], lane_handle: Int = 0) raises -> SchemaValue:
    """An ESTIMATOR / ESTIMATOR_LIST value naming states the lane made earlier (`held`: their handles in make order),
    as a caller hands MOJOLEARN_VALUE_ESTIMATOR / _LIST over: the handles and the list's names (the C layer resolves
    each handle, capi `_c_named`). Once per reference of a construction (lane VERIFY-COVER).
    lane fault-arms (2026-12-09): an index VERIFY_REF_LANE names the lane's own state, `lane_handle` (a CALL's value
    only: `_run_lane_call` passes it; a construction passes none, 0, and such a reference is refused in words)."""
    var handles = List[Int64](capacity=len(r.makes))
    for k in range(len(r.makes)):  # small-loop(the handles of one value: a few)
        var at = r.makes[k]
        if at == VERIFY_REF_LANE:
            if lane_handle <= 0:
                raise Error("RuntimeError: " + _WORDS + r.param + " names the lane's own state where there is none"
                    + " (a construction, or a lane without a state)")
            handles.append(Int64(lane_handle))
            continue
        if at < 0 or at >= len(held):
            raise Error("RuntimeError: " + _WORDS + r.param + " names make " + String(at) + " of "
                + String(len(held)) + " (an internal error: the tables of this build disagree; please report it)")
        handles.append(Int64(held[at]))
    return SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST if r.is_list else SCHEMA_VALUE_ESTIMATOR, handles^, r.names.copy())


def _made_with(name: String, keys: List[String], values: List[SchemaValue], refs: List[VerifyRef],
               held: List[Int]) raises -> Int:
    """`_made` with the construction's references to earlier makes appended as ESTIMATOR values, the handles a caller
    hands over (lane VERIFY-COVER). A construction without references passes its own lists (no copy)."""
    if len(refs) == 0:
        return _made(name, keys, values)
    var all_keys = keys.copy()
    var all_values = values.copy()
    for r in range(len(refs)):  # small-loop(the references of one construction: a few)
        all_keys.append(refs[r].param.copy())
        all_values.append(_ref_value(refs[r], held))
    return _made(name, all_keys, all_values)


def _free_handle(handle: Int):
    """Free a state this verify made through mojolearn_member_free, as a caller frees it (its family the one its
    construction answered: `_family_of`); a refusal is dropped (the lane's own outcome is the one reported). 0:
    nothing."""
    if handle == 0:
        return
    try:
        verify_c_free(_family_of(handle), handle)
    except:
        pass


def _free_held(held: List[Int]):
    """Free a lane's earlier makes (lane VERIFY-COVER), the last made first."""
    var k = len(held)
    while k > 0:  # small-loop(the lane's earlier states: a few)
        k -= 1
        _free_handle(held[k])


def _makes(lane: VerifyLane, mut held: List[Int], tamper: Bool, arrays: List[VerifyArray]) raises:
    """The lane's earlier states (`lane.makes`, in order, each with its references to the ones before it), their
    handles appended to `held` (the caller frees them, also when this raises). THE ONE MAKE PATH (lane wire-core2:
    lane wire-core's fixture fit and lane p1b2's array fit were two loops over the same makes; one now). Interface
    version 13 (contract A6; lane P1b V1 / p1b2, lane P1a W3): a make with `fit` is fitted right after it is made, as a
    fitted estimator handed to a function or a holder: on its own `fit_arrays` (the estimator-case `prefit`) when
    given (`_make_fit_arrays`), else a function lane's make on `arrays` (the call's own, already tampered by the
    caller), else on the lane's fixture (`_fit_make`). `tamper`: the FIRST fitted make's inputs are the ones changed
    (its fixture word, or one word of its own fit arrays): the caller asks it only when the call's own arrays had no
    numeric word to change. Lane w110-verify-c-interface: every make through the C functions, as a caller makes it: a
    construction by name (`_made_with`: the earlier makes handed over as handles), the state output of a method call
    (`_run_method`: mojolearn_member_call_named), the state a function answers (`_function_state`:
    mojolearn_function_call), its fill (`_fill`) and its fit (mojolearn_member_fit)."""
    var bump = tamper
    for k in range(len(lane.makes)):  # driver-loop: over the lane's earlier states (a few), in make order
        ref mk = lane.makes[k]
        var made = 0
        if mk.on_make >= 0:
            # contract B7 (nn3 "call_make"): the STATE OUTPUT of a call on an earlier make (a block's allocate_state)
            if mk.on_make >= len(held):
                raise Error("RuntimeError: " + _WORDS + lane.name + " make " + String(k) + " calls on make "
                    + String(mk.on_make) + " of " + String(len(held)))
            var keys = mk.keys.copy()
            var values = _scratch_values(mk.values)  # fix-trees-meta W3 (audit verify-parts): "{verify_dir}" here too
            for r in range(len(mk.refs)):  # small-loop(the call's made-state values: a few)
                keys.append(mk.refs[r].param.copy())
                values.append(_ref_value(mk.refs[r], held))
            var no_tamper = True
            var done = _run_method(held[mk.on_make], mk.on_method, keys, values, List[VerifyArray](), no_tamper)
            if len(done.made) == 0:
                raise Error("RuntimeError: " + _WORDS + lane.name + " make " + String(k) + ": " + done.name
                    + " made no state")
            made = done.made[0]
            for s in range(1, len(done.made)):  # small-loop(a second state one call made: none)
                _free_handle(done.made[s])
        elif mk.on_function.byte_length() > 0:
            # lm1b W-V2 (leftovers2): the state a FUNCTION makes (lm_corpus.prepare's TokenizedCorpus)
            var keys = mk.keys.copy()
            var values = _scratch_values(mk.values)
            for r in range(len(mk.refs)):  # small-loop(the call's made-state values: a few)
                keys.append(mk.refs[r].param.copy())
                values.append(_ref_value(mk.refs[r], held))
            made = _function_state(mk.on_function, keys, values, lane.name, k)
        else:
            made = _made_with(mk.estimator, mk.keys, _scratch_values(mk.values), mk.refs, held)
        held.append(made)
        if mk.fill_method.byte_length() > 0:
            _fill(made, mk.fill_method, mk.fill_rule, mk.fill_keys, mk.fill_values)  # contract B7: right after NEW
        for g in range(len(mk.grid)):  # small-loop(a nested search's grid entries: a few)
            verify_c_grid(made, mk.grid[g].which, mk.grid[g].key, mk.grid[g].values)
        verify_c_folds(made, mk.folds)  # (audit w1073a: a nested cv's explicit folds; none for any other make)
        if not lane.makes[k].fit:
            continue
        if len(lane.makes[k].fit_arrays) > 0:
            if bump:
                var own = lane.makes[k].fit_arrays.copy()
                bump = not _bump_first(own, lane.bump)
                _make_fit_arrays(made, lane, own)
                _ = len(own)  # the fit read these bytes through their addresses: alive past the fit
            else:
                _make_fit_arrays(made, lane, lane.makes[k].fit_arrays)
        elif lane.kind == VERIFY_KIND_FUNCTION:
            _make_fit_arrays(made, lane, arrays)
        else:
            _fit_make(made, lane.fixture, bump, String(""))
            bump = False


# leftovers3: genfix2's `_calls_before` (a call marked `before_make` k run before make k: the vocabulary's write_ranks
# writing the corpus prepare reads) was removed with VerifyCall.before_make: the corpus lanes take the lane's own FILES
# (VerifyLane.file_names, `_lane_files`), which a tamper run changes; the write_ranks corpus gave the tamper nothing to
# change. One mechanism (AGENTS.md "remove what a change made unnecessary"); recoverable at 64295164b8.


def _csr_words(a: VerifyArray) raises -> List[Int64]:
    """lane verify-in-core round 3 (sub-lane P3; core/verify_types.mojo VERIFY_ARRAY_CSR): the twelve-word CSR
    descriptor (capi/mojolearn_core.h `mojolearn_sparse`: layout CSR, rows, cols, nnz, the values' address and dtype,
    the column indices' address and dtype, the row pointers' address and dtype, flags 0, reserved 0) over the bytes of
    `a` IN PLACE: the caller keeps `a` alive, unmoved, while a call reads the descriptor. Once per CSR array per call."""
    var words = _csr_words_of(Int(a.bytes.unsafe_ptr()), len(a.bytes), a.shape, a.key)
    _ = len(a.bytes)  # the descriptor names these bytes: the caller keeps `a` alive past the call
    return words^


def _csr_words_of(base: Int, count: Int, shape: List[Int64], key: String) raises -> List[Int64]:
    """`_csr_words` over `count` bytes at `base` (a call's own copy of a CSR array's bytes). A byte count that is not
    the header's is refused in words."""
    if len(shape) != 2 or count < VERIFY_CSR_HEAD or base == 0:
        raise Error("RuntimeError: " + _WORDS + "the CSR array '" + key + "' has no [rows, cols] or no header "
            + "(an internal error: the tables of this build disagree; please report it)")
    var head = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=base)
    var nnz = Int(head[unsafe_offset=0])
    var value_dtype = Int(head[unsafe_offset=1])
    var index_dtype = Int(head[unsafe_offset=2])
    var vw = 4 if value_dtype == MEMBER_F32 else 8
    var iw = 4 if index_dtype == MEMBER_I32 else 8
    var rows = Int(shape[0])
    var cols = Int(shape[1])
    if nnz < 0 or count != VERIFY_CSR_HEAD + nnz * vw + nnz * iw + (rows + 1) * iw:
        raise Error("RuntimeError: " + _WORDS + "the CSR array '" + key + "' holds " + String(count)
            + " bytes, not its header's (an internal error: the tables of this build disagree; please report it)")
    var indices = base + VERIFY_CSR_HEAD + nnz * vw
    return c_sparse_words(MEMBER_SPARSE_CSR, rows, cols, nnz, base + VERIFY_CSR_HEAD, value_dtype, indices, index_dtype,
                          indices + nnz * iw, index_dtype)


def _bump_csr(mut bytes: List[UInt8], bump: Int) -> Bool:
    """VERIFY_FLAG_TAMPER of a VERIFY_ARRAY_CSR array: its first normal stored value moved by `bump` units in its last
    place (`_bump_bytes` on the values' words); whether it holds a value. Once per tampered CSR array."""
    if len(bytes) < VERIFY_CSR_HEAD:
        return False
    var head = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    var nnz = Int(head[unsafe_offset=0])
    var value_dtype = Int(head[unsafe_offset=1])
    var vw = 4 if value_dtype == MEMBER_F32 else 8
    if nnz <= 0 or len(bytes) < VERIFY_CSR_HEAD + nnz * vw:
        return False
    var values = List[UInt8](capacity=nnz * vw)
    for i in range(nnz * vw):  # small-loop(a light CSR's stored values: tens of bytes)
        values.append(bytes[VERIFY_CSR_HEAD + i])
    _bump_bytes(values, vw, bump, value_dtype)
    for i in range(nnz * vw):  # small-loop(the same bytes back)
        bytes[VERIFY_CSR_HEAD + i] = values[i]
    return True


def _dlpack_element(bytes: List[UInt8]) -> Int:
    """The MEMBER dtype of a VERIFY_ARRAY_DLPACK array's elements (its header word's low byte), -1 for bytes without a
    header."""
    if len(bytes) < VERIFY_DLPACK_HEAD:
        return -1
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[unsafe_offset=0]) & 255


def _dlpack_read_only(bytes: List[UInt8]) -> Bool:
    """Lane w701: whether a VERIFY_ARRAY_DLPACK array is handed as a tensor its producer marked read-only (the header
    word's VERIFY_DLPACK_READ_ONLY; `_dlpack_element` read the header before)."""
    return (Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[unsafe_offset=0])
            & VERIFY_DLPACK_READ_ONLY) != 0


def _bump_dlpack(mut bytes: List[UInt8], bump: Int) -> Bool:
    """VERIFY_FLAG_TAMPER of a VERIFY_ARRAY_DLPACK array: its first element after the header moved by `bump` units
    (`_bump_bytes` on the element words, as a plain array's); whether it holds one. Once per tampered such array."""
    var dtype = _dlpack_element(bytes)
    var width = _element_width(dtype)
    var n = len(bytes) - VERIFY_DLPACK_HEAD
    if width <= 0 or n < width:
        return False
    var values = List[UInt8](capacity=n)
    for i in range(n):  # small-loop(a light fixture's element bytes: tens)
        values.append(bytes[VERIFY_DLPACK_HEAD + i])
    _bump_bytes(values, width, bump, dtype)
    for i in range(n):  # small-loop(the same bytes back)
        bytes[VERIFY_DLPACK_HEAD + i] = values[i]
    return True


def _dlpack_in(a: VerifyArray) raises -> List[Int64]:
    """Audit w683a (core/verify_types.mojo VERIFY_ARRAY_DLPACK): array `a` handed THROUGH DLPACK, as a framework's host
    tensor arrives: a DLManagedTensor (DLPack 0.x, the "dltensor" layout: data the bytes' address, device kDLCPU 1,
    ndim, dtype {code, bits, lanes 1}, shape `a.shape`, strides NULL (C order), byte_offset VERIFY_DLPACK_HEAD, no
    manager and no deleter: the lane owns the bytes), answered as its eight words. Lane w691 (ABI 17, the direct form):
    the caller puts the tensor's address where the array goes with VERIFY_C_LAYOUT_DLPACK as its dtype word (rank 0,
    shape NULL: the tensor states them) and mojolearn_function_call's entry describes it (core/dlpack_in.mojo
    `dlpack_lower_block`; was described here through mojolearn_dlpack_describe, which left the header). The caller keeps
    `a` and the answer alive and unmoved while the call reads them. Once per such array per call. Lane w701: an array
    marked read-only (`_dlpack_read_only`) is a DLManagedTensorVersioned (DLPack 1.0: version, manager, deleter and the
    READ_ONLY flag before the same DLTensor), its dtype word with the versioned bit (the caller's)."""
    var dtype = _dlpack_element(a.bytes)
    var code = -1
    var bits = 0
    if dtype == MEMBER_F32 or dtype == MEMBER_F64 or dtype == 6:  # float32, float64, float16: kDLFloat
        code = 2
        bits = 32 if dtype == MEMBER_F32 else (64 if dtype == MEMBER_F64 else 16)
    elif dtype == MEMBER_I32 or dtype == MEMBER_I64 or dtype == 10:  # int32, int64, int8: kDLInt
        code = 0
        bits = 32 if dtype == MEMBER_I32 else (64 if dtype == MEMBER_I64 else 8)
    elif dtype == MEMBER_U8 or dtype == 9:  # uint8, uint32: kDLUInt
        code = 1
        bits = 8 if dtype == MEMBER_U8 else 32
    if code < 0:
        raise Error("RuntimeError: " + _WORDS + "the DLPack array '" + a.key + "' has no element type header (an "
            + "internal error: the tables of this build disagree; please report it)")
    var rank = len(a.shape)
    var managed = List[Int64](length=10, fill=Int64(0))  # DLTensor (48 bytes), manager_ctx 0, deleter 0
    var at = 0  # the DLTensor's first word
    if _dlpack_read_only(a.bytes):
        managed[0] = Int64(1)  # version {major 1, minor 0}; manager_ctx @8 and deleter @16 stay 0
        managed[3] = Int64(1)  # flags @24: READ_ONLY
        at = 4
    managed[at] = Int64(Int(a.bytes.unsafe_ptr()))
    managed[at + 1] = Int64(1)  # device_type kDLCPU (int32 @8), device_id 0 (int32 @12)
    managed[at + 2] = Int64(rank + (code << 32) + (bits << 40) + (1 << 48))  # ndim @16, code @20, bits @21, lanes 1 @22
    managed[at + 3] = Int64(Int(a.shape.unsafe_ptr()) if rank > 0 else 0)  # shape (int64 extents)
    managed[at + 5] = Int64(VERIFY_DLPACK_HEAD)  # byte_offset: the elements follow the header word
    return managed^


def _bump_first(mut arrays: List[VerifyArray], bump: Int = 1) -> Bool:
    """Change one word of the first numeric array of `arrays` (VERIFY_FLAG_TAMPER; by `bump` units, lane
    core-verify-commands); whether one was changed. Lane verify-in-core round 3: a CSR array's first stored value. Lane
    w872: a later choice passes over `probe_skip` arrays that hold a number."""
    var skip = probe_skip(bump)
    for k in range(len(arrays)):  # small-loop(a make's or a call's arrays: a few)
        if _bump_array(arrays[k], skip, bump):
            return True
    return False


def _bump_call_array(mut bytes: List[UInt8], dtype: Int, mut skip: Int, bump: Int) -> Bool:
    """One array of a call as the tamper of that call moves it: a CSR array's first stored value or a float32 array's
    first word by the bump's units; a later choice (lane w872, core/verify_probe.mojo) an array of any numeric dtype by
    its rule, after `skip` of them passed over. Whether it was moved. Once per array of a tampered call."""
    var width = _element_width(dtype)
    var csr = dtype == VERIFY_ARRAY_CSR
    if not csr and (width <= 0 or len(bytes) < min(width, 8) or (dtype != MEMBER_F32 and probe_choice(bump) == 0)):
        return False
    if skip > 0:
        skip -= 1
        return False
    if csr:
        return _bump_csr(bytes, bump)
    _bump_bytes(bytes, width, bump, dtype)
    return True


def _bump_array(mut array: VerifyArray, mut skip: Int, bump: Int) -> Bool:
    """`_bump_first`'s one array (every dtype a test gives; the function lanes' own arrays too): whether it was moved;
    an array that holds a number while `skip` is positive takes one off it instead."""
    if array.dtype == VERIFY_ARRAY_CSR or array.dtype == VERIFY_ARRAY_CSR_PARTS:  # (lane w484a: the same bytes)
        if skip > 0:
            skip -= 1
            return False
        return _bump_csr(array.bytes, bump)
    if array.dtype == VERIFY_ARRAY_DLPACK:  # (audit w683a: the element after the header word)
        if skip > 0:
            skip -= 1
            return False
        return _bump_dlpack(array.bytes, bump)
    var width = _element_width(array.dtype)
    if width <= 0 or len(array.bytes) < min(width, 8):
        return False
    if skip > 0:
        skip -= 1
        return False
    _bump_bytes(array.bytes, width, bump, array.dtype)
    return True


def _makes_fit(lane: VerifyLane) -> Bool:
    """Whether a make of the lane is fitted (its tamper is that fit's)."""
    for k in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
        if lane.makes[k].fit:
            return True
    return False


def _fit_make(handle: Int, fixture: Int, tamper: Bool, fit_method: String) raises:
    """A make fitted on fixture `fixture` through the lane fit's own steps (`_fixture_fit`: mojolearn_member_fit, no
    keywords), by its class's plain fit, or by `fit_method` when a make call names one ("": the plain fit). Its y by
    `_fixture_y_codes`: a make's fit is no conformance case's (the probe lane names its estimator, so `_case_y` is
    False). Once per fitted make."""
    var entry = member_state_find(handle)
    var probe = VerifyLane(entry[].record.name.copy(), VERIFY_KIND_ESTIMATOR, String(""), False)
    probe.fixture = fixture
    probe.estimator = entry[].record.name.copy()
    if fit_method.byte_length() > 0:
        probe.fit_method = fit_method.copy()
    var fx = verify_fixture(fixture)
    _ = _fixture_fit(handle, entry[].record.index, probe, fx, tamper, False)


def _ramp_bytes(shape: List[Int64], j: Int) -> List[UInt8]:
    """Lane NN3's ramp fill (contract A6, VERIFY_FILL_RAMP) of array `j` of a call: float32 little-endian, element k
    ((k * 37 + j * 11) % 17 - 8) / 256, + 1 for array 0. Once per filled array."""
    var count = 1
    for d in range(len(shape)):  # small-loop(the array's extents)
        count *= Int(shape[d])
    var bytes = List[UInt8](length=max(count, 1) * 4, fill=UInt8(0))
    var words = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for k in range(count):  # small-loop(a fixture's elements: tens; the packaged MobileNet's image 150,528, once a run)
        var v = Float32(((k * 37 + j * 11) % 17) - 8) / Float32(256.0)
        words[unsafe_offset=k] = v + Float32(1.0) if j == 0 else v
    return bytes^


def _first_word(kept: List[ResultArray]) -> Int:
    """The first int64 word of the first int64 field of a call's RESULT (a tensor id a session method answered without a
    dst), else (lane w863) the count a short TEXT field spells (`resident_open`'s scope handle, a JSON integer), 0
    none."""
    for k in range(len(kept)):  # small-loop(the call's fields: a handful)
        if kept[k].dtype == MEMBER_I64 and len(kept[k].data) >= 8:
            return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(kept[k].data.unsafe_ptr()))[])
    for k in range(len(kept)):  # small-loop(the call's fields: a handful)
        if kept[k].dtype == RESULT_DTYPE_TEXT and len(kept[k].data) <= 19:
            return _digits_int(_field_text(kept[k], False))
    return 0


def _digits_int(text: String) -> Int:
    """The integer that `text`, at most 18 decimal digits and nothing else, spells; 0 for any other text."""
    var digits = text.as_bytes()
    var value = 0
    if len(digits) > 18:
        return 0
    for b in range(len(digits)):  # small-loop(at most 18 digits)
        if digits[b] < UInt8(48) or digits[b] > UInt8(57):
            return 0
        value = value * 10 + Int(digits[b]) - 48
    return value


def _calls_rider_index(rider: VerifyLane) -> Int:
    """The call a RIDER of a multi-call owner digests (lane w520-d2a): its `digest_call`, else the one call its lane
    marks `digest` (the generator writes the rider as the owner's calls with only that call marked:
    tools/ops/gen_member_schema.py `_rider_lanes`); -1 for a rider with no calls (a plain owner's call rider)."""
    if len(rider.calls) == 0:
        return -1
    if rider.digest_call >= 0:
        return rider.digest_call
    for c in range(len(rider.calls)):  # small-loop(the rider's calls: a few)
        if rider.calls[c].digest:
            return c
    return -1


def _call_part(lane: VerifyLane, c: Int, handle: Int, done: _CallDone) raises -> String:
    """The digest of call `c` of a multi-call lane from what the call answered (`done`): a state it made, the lane's
    own FITTED STATE for a fit of the lane's state, else its RESULT (json picks blanked, skipped fields left out, or
    whole). The one body of the owner's digested calls and of its riders' (lane w520-d2a moved it out of
    `_calls_digest` unchanged)."""
    if len(done.made) > 0:
        return verify_c_digest(_family_of(done.made[0]), done.made[0])
    if (lane.calls[c].method == "fit" and lane.calls[c].on == VERIFY_ON_LANE and lane.calls[c].on_call < 0
            and lane.calls[c].function.byte_length() == 0 and lane.calls[c].make.byte_length() == 0):
        # lane trees-multi2: a digested FIT of the lane's own state digests that FITTED STATE (the member
        # digest: the forest's arrays and the fitted blocks, a multi-output fit's out-of-bag outputs
        # among them, which no method returns), not the fit's empty RESULT. A refused fit raises before
        # this (REFUSED, as before); one string compare per digested call
        return verify_c_digest(_family_of(handle), handle)
    if _has_json_pick(lane.calls[c].keep_picks):
        # wave3 audit: the tensor ids its json picks read are blanked (their buffers are digested by
        # value through the picks); the text's other members stay digested as values
        var blanked = _json_ids_blanked(lane, c, done.kept)
        if len(lane.skip_fields) > 0:
            return result_digest_hex(done.name, _unskipped(blanked, lane.skip_fields))
        return result_digest_hex(done.name, blanked)
    if len(lane.skip_fields) > 0:
        # lane leftovers3: an estimator lane's RESULT fields that are no bits of the computation (a
        # Coordinator's row vendors and timing) left out, as a function lane's (`_function_digest_with`)
        return result_digest_hex(done.name, _unskipped(done.kept, lane.skip_fields))
    if len(done.kept) == 0 and len(done.scalars) > 0:
        # lane w719 (run r18): a call whose one answer is its value word (Sequential.evaluate, Session.equal) digests
        # that word: its RESULT holds no field, so six tests of six answers had one digest and no difference between
        # two devices, or a tampered input, could show in it
        return result_digest_hex(done.name, done.scalars)
    if done.digest.byte_length() > 0:
        # the call's RESULT whole: its digest as the C call's caller read it (mojolearn_result_digest,
        # taken by `_run_method` before the RESULT was freed; the same digest as the fields' below)
        return done.digest.copy()
    return result_digest_hex(done.name, done.kept)


def _digests_call(lane: VerifyLane, c: Int) -> Bool:
    """Whether a multi-call lane digests its call `c`."""
    return c == lane.digest_call or lane.calls[c].digest


def _take_call(lane: VerifyLane, c: Int, handle: Int, done: _CallDone, digested: Bool, judge: Bool, mut digest: String,
               mut judged: VerifyJudged, mut lead_judged: Bool) raises:
    """What a multi-call lane takes of its call `c` from what the call answered (`done`): THE ANSWER of the call itself, then,
    when the lane digests it, its part of the digest and the lane's own expectations. The one body of an owner's run
    and of a rider of a shared prefix (lane w1429 moved it out of `_calls_digest` unchanged)."""
    if judge and _has_call_entries(lane, c):
        # (lane w1031: beside a state the call makes too, Session.load_control's kind and seed: the generator
        # writes entries of such a call only where the lane states them, tools/ops/gen_verify_table.py
        # `own_call_lines`; the schema's own pass over it, `_calls_expects`)
        # THE ANSWER of call c itself (2026-12-15: the schema's structure for each call of the lane,
        # VerifyLane.expect_calls): its kept RESULT fields, read as they are (no extra call, no copy), and its
        # value word's scalar (`_value_scalars`)
        _judge(lane, done.scalars, done.kept, judged, c)
    if not digested:
        return
    var part = _call_part(lane, c, handle, done)
    # lane verify-in-core round 3 (sub-lane P3; the old step-at-a-time against one predict, transform with
    # its feature names): a lane that marks SEVERAL calls digested gets the SHA-256 of their digests in
    # call order, chained ("<so far>\n<this one>"); a lane with one digested call keeps that call's digest
    if digest.byte_length() == 0:
        digest = part^
    else:
        digest = sha256_hex_text(digest + "\n" + part)
    if len(lane.expect_names) > 0 and judge and len(done.made) == 0 and not lead_judged:
        # THE ANSWER (lane core-verify-commands' oracle, VERIFY_EXPECT_LEADING, and any named
        # expectation): the fields this digest read, judged beside it; a tamper run is judged by its
        # digest alone (its moved input moves the answer off the expectation by design).
        # (lane w695) The lane's own entries (-1, "the lane's one judged call": `_entry_call`) are judged
        # on its FIRST digested call only; a call k's own entries are judged above. Every digested call
        # was judged against them, so a lane digesting two different states failed on its second
        # (the first verify run, local-units-r9: identity.sequential-parameters-live.two-models judged
        # model b's state_dict, then model a's against b's numbers)
        _judge(lane, done.scalars, done.kept, judged)
        lead_judged = True


# ---- THE RIDERS OF A SHARED PREFIX (lane w1429, 2027-01-01). Two multi-call lanes whose calls are the same through the fit and
# that then only read the fitted state differently: the one is the other's rider with a number (VerifyRiders.shared, the index's
# "shared_calls"), how many of its leading calls are its owner's, call for call (tools/ops/gen_verify_table.py
# `prefix_shared` finds them, `_check_prefix_rider` proves each). The owner's run makes those calls once. The rider takes each
# of them as its own run would (`_take_call`: its own digest marks, its own expectations); after the last of them, before
# the owner's next call, its remaining calls run on the same state. So its digest and its answer are those of its own run, a
# wrong answer fails it by name, and what the owner does to the state afterwards never reaches it. Every rider takes a call
# before any rider's own calls follow it (audit w1438): a rider that digests the fit reads the state the fit left, not what
# another's predict kept in it. THE TAMPER: the word choice 0 moves is one of the shared calls' for both lanes. A later choice
# (core/verify_probe.mojo) passes over arrays and may find none there; each rider's own calls then move one of their own, as its
# own run would, and a rider that has none says so (audit w1438: it gave the untouched digest). An owner refused before the
# branch leaves the rider refused, in the owner's words (its own run makes the same refused call); one refused after it leaves
# the rider its own outcome.


def _prefix_rider_take(r: Int, c: Int, handle: Int, done: _CallDone, judge: Bool, mut riders: VerifyRiders) raises:
    """Rider `r`'s share of call `c` (section note), added to what it holds so far."""
    var digest = riders.digests[r].copy()
    var judged = VerifyJudged()
    judged.answer = riders.answers[r]
    judged.text = riders.answer_texts[r].copy()
    var lead_judged = riders.progress[r] == RIDER_LED
    _take_call(riders.lanes[r], c, handle, done, _digests_call(riders.lanes[r], c), judge, digest, judged, lead_judged)
    riders.digests[r] = digest^
    riders.answers[r] = judged.answer
    swap(riders.answer_texts[r], judged.text)
    if lead_judged:
        riders.progress[r] = RIDER_LED


def _prefix_rider_tail(r: Int, handle: Int, held: List[Int], judge: Bool, word_moved: Bool,
                       mut kept_bufs: List[List[List[UInt8]]], mut riders: VerifyRiders) raises:
    """Rider `r`'s calls after the shared ones (section note) on the owner's state `handle`: they name no earlier call's answer and
    only read the state. `word_moved`: a shared call moved the tamper's word, or there is none to move. Their arrays live
    until the owner's calls end (`kept_bufs`), as the owner's do."""
    var outs = List[Int]()
    var fields = List[ResultArray]()
    var moved = word_moved
    var stated = False  # the lane says whose word a tamper moves (VerifyCall.tamper): a shared call's, and no other's
    for c in range(riders.shared[r]):  # small-loop(the shared calls: a few)
        stated = stated or riders.lanes[r].calls[c].tamper
    for c in range(riders.shared[r], len(riders.lanes[r].calls)):  # driver-loop: over the rider's own calls (one or two)
        if stated and not moved:
            break
        var done = _lane_call(riders.lanes[r], c, handle, held, outs, fields, moved, _digests_call(riders.lanes[r], c))
        var call_bufs = List[List[UInt8]]()
        swap(call_bufs, done.bufs)
        kept_bufs.append(call_bufs^)
        if len(done.made) > 0:
            _free_held(done.made)
            raise Error("RuntimeError: " + _WORDS + riders.lanes[r].name + " call " + String(c)
                + " made a state on the fit it shares")
        _prefix_rider_take(r, c, handle, done, judge, riders)
    if not moved:
        raise Error("ValueError: " + _WORDS + riders.lanes[r].name + " gives no float32 array word to tamper with")
    if riders.digests[r].byte_length() == 0:
        raise Error("RuntimeError: " + _WORDS + riders.lanes[r].name + " marks no call's digest")


def _prefix_riders_at(c: Int, handle: Int, held: List[Int], done: _CallDone, judge: Bool, word_moved: Bool,
                      mut kept_bufs: List[List[List[UInt8]]], mut riders: VerifyRiders):
    """Every rider of a shared prefix that shares the owner's call `c`, which answered `done`, takes it; then those whose last
    shared call it is run their own calls (section note). Never raises: a rider's refusal is its own. Once per call of an
    owner that has such riders."""
    for r in range(len(riders.lanes)):  # driver-loop: over the owner's riders (a few)
        if riders.shared[r] <= c or riders.progress[r] == RIDER_REFUSED:
            continue  # (-1: a rider of another form)
        var start = perf_counter_ns()
        try:
            _prefix_rider_take(r, c, handle, done, judge, riders)
        except error:
            riders.refuse(r, String(error))
        riders.ns[r] += Int(perf_counter_ns() - start)
    for r in range(len(riders.lanes)):  # driver-loop: over the owner's riders (a few)
        if riders.shared[r] != c + 1 or riders.progress[r] == RIDER_REFUSED:
            continue
        var start = perf_counter_ns()
        try:
            _prefix_rider_tail(r, handle, held, judge, word_moved, kept_bufs, riders)
            riders.refusals[r] = String("")
            riders.reached = True
        except error:
            riders.refuse(r, String(error))
        riders.ns[r] += Int(perf_counter_ns() - start)


def _calls_digest(lane: VerifyLane, handle: Int, held: List[Int], tamper: Bool, judge: Bool,
                  mut judged: VerifyJudged, mut riders: VerifyRiders) raises -> String:
    """THE MULTI-CALL FORM (interface version 13, lane wire-core; contract A6: lane NN1's W9, lane NN3's keys): the
    lane's calls in order on the lane's state `handle` (or a make, or a state an earlier call made), each made THROUGH
    mojolearn_member_call_named with no dsts and a RESULT asked, as a caller makes it (`_run_method`: an admit method's
    values, a C54 method's array block), each call's product (a state it made, else the first int64 word of its
    RESULT: a tensor id) kept for later calls' `slot_keys`; the digest of the call marked `digest` (a state it made:
    that state's member digest through mojolearn_member_digest; else its RESULT's under "<class>.<method>", read
    through mojolearn_result_digest when the lane digests the RESULT whole). Every state a call made is freed.
    VERIFY_FLAG_TAMPER changes the first float32 word of the first array a call gives.
    Contract B7 (lane wire-core2 takes lane wire-gen's spelling): `on` -1 the lane's state, k make k; `refs` values that
    are made states; `ref_keys` / `ref_calls` values that are an earlier call's product; the digested call is the one
    `lane.digest_call` names (or marked `digest`). `calls_first` lanes run their calls in `_run_calls` before the fit
    and digest the fitted state instead (`_fixture_fit_digest`).
    THE ANSWER (`judge`: the lane's run is not an input tamper): each digested call that made no state is judged
    against the lane's expectations of the digested call (`_judge`: the kept fields its digest reads), and each call
    against the entries of that call (VerifyLane.expect_calls), into `judged`."""
    var minted = List[Int]()
    var digest = String("")
    # lane nn1b: a shards lane's tamper is its fixture's (_estimator_state); lane leftovers3: a lane with files, its
    # first file's (_lane_files)
    var tampered = not tamper or lane.shards or _files_take_tamper(lane)
    # lane core-verify-commands: THE TAMPER'S CALL (VerifyCall.tamper): only that call's first float32 word moves
    var marked = -1
    if not tampered:
        for c in range(len(lane.calls)):  # small-loop(the lane's calls: a few)
            if lane.calls[c].tamper:
                marked = c
                break
    var marked_done = False
    var lead_judged = False  # (lane w695) the lane's own entries judged on its first digested call (`_take_call`)
    var prefixed = riders.any_shared()  # lane w1429: THE RIDERS OF A SHARED PREFIX; one length test for a lane with no riders
    if prefixed:
        riders.start_shared()
    try:
        var outs = List[Int]()
        var kept_bufs = List[List[List[UInt8]]]()  # W3: every call's arrays, alive until the lane's calls end
        var fields = List[ResultArray]()  # lane verify-in-core round 2: kept RESULT fields a ref array reads
        for c in range(len(lane.calls)):  # driver-loop: over the lane's calls (a few)
            var digested = _digests_call(lane, c)
            # lane w520-d2a: a RIDER of this multi-call owner digests call c of the same run (`_calls_rider_index`); the
            # call then reads its RESULT digest as a digested call does. One compare per call for an owner with none
            # (`shared_digest`, lane w1429: the same for a rider of a shared prefix)
            var ridden = False
            var shared_digest = False
            for r in range(len(riders.lanes)):  # small-loop(the owner's riders: a few)
                if riders.shared[r] < 0:
                    ridden = ridden or _calls_rider_index(riders.lanes[r]) == c
                elif c < riders.shared[r]:
                    shared_digest = shared_digest or _digests_call(riders.lanes[r], c)
            if marked >= 0:
                tampered = c != marked  # True: no bump in this call
            var done = _lane_or_peer_call(lane, c, digested or ridden or shared_digest, handle, held, outs, fields,
                                          tampered)
            if c == 0 and lane.set_after_fit and len(lane.set_keys) > 0 and lane.fit_method.byte_length() == 0:
                # lane w773: the first call is the fit; set_params carries it, and the later calls read it carried
                _set_params(handle, lane)
            var call_bufs = List[List[UInt8]]()
            swap(call_bufs, done.bufs)
            kept_bufs.append(call_bufs^)
            if marked >= 0 and c == marked:
                marked_done = tampered
            for k in range(len(done.made)):  # small-loop(the states one call made: one)
                minted.append(done.made[k])
            _take_call(lane, c, handle, done, digested, judge, digest, judged, lead_judged)
            if ridden:
                # lane w520-d2a: each rider of call c takes the digest its own run gives that call (its lane is this
                # lane with only call c marked: `_call_part` on the same call of the same run). Kept aside until the
                # whole run succeeds (`riders.reached` below), since the rider's own run runs every call too
                var ridden_part = _call_part(lane, c, handle, done)
                # (lane w695) THE RIDER'S ANSWER, judged on the same call as its own run judges it: a digested fit of
                # the lane's own state by its fitted attributes (`_attributes_judge`, a fit-only lane's form), any
                # other call by its RESULT fields (`_judge`: the digested call's entries and the entries of call c).
                # Before, a multi-call owner's riders were never judged: the first verify run (local-units-r9)
                # reported the seven distributed.driver_* fit riders and identity.hf-causal-lm.generate-scores WRONG
                # "its run gave a digest and judged none of the expectations its case states". Once per rider
                var own_fit = (lane.calls[c].method == "fit" and lane.calls[c].on == VERIFY_ON_LANE
                               and lane.calls[c].on_call < 0 and lane.calls[c].function.byte_length() == 0
                               and lane.calls[c].make.byte_length() == 0)
                for r in range(len(riders.lanes)):  # small-loop(the owner's riders: a few)
                    if riders.shared[r] < 0 and _calls_rider_index(riders.lanes[r]) == c:
                        riders.digests[r] = ridden_part.copy()
                        riders.refusals[r] = String("")
                        if judge and riders.lanes[r].states_answer() and len(done.made) == 0:
                            var rider_judged = VerifyJudged()
                            if own_fit:
                                _attributes_judge(riders.lanes[r], handle, rider_judged)
                            else:
                                _judge(riders.lanes[r], done.scalars, done.kept, rider_judged)
                                if _has_call_entries(riders.lanes[r], c):
                                    _judge(riders.lanes[r], done.scalars, done.kept, rider_judged, c)
                            riders.answers[r] = rider_judged.answer
                            swap(riders.answer_texts[r], rider_judged.text)
            if prefixed:
                # (after the riders of the whole run, which read the state as this call left it: audit w1438)
                _prefix_riders_at(c, handle, held, done, judge, marked_done if marked >= 0 else tampered, kept_bufs, riders)
        if judge and _has_call_entries(lane, VERIFY_CALL_ATTRIBUTES):
            # audit w748a, AN ATTRIBUTE AFTER A METHOD CALL (tools/ops/gen_member_schema.py `_expect_attributes`): a
            # multi-call lane's stated attributes, read from the lane's own state after its last call, as a fit-only
            # lane's are read after its fit (`_attributes_judge`: one read per stated attribute, once per lane). So
            # a test reads a word a method call sets (KDTree.execution_ after a query). A lane that states none
            # pays the scan of its few entries
            _attributes_judge(lane, handle, judged)
        _ = len(kept_bufs)  # W3: the calls' arrays alive until here
    except error:
        _free_held(minted)
        if prefixed:
            riders.cut_short(lane.name, String(error))  # (lane w1429: a rider that has its own outcome keeps it)
        raise error^
    _free_held(minted)
    if marked >= 0:
        tampered = marked_done
    if not tampered:
        var wordless = String("ValueError: ") + _WORDS + lane.name + " gives no float32 array word to tamper with"
        if prefixed:
            riders.cut_short(lane.name, wordless)  # (a rider of the whole run has the owner's arrays, and no word either)
        raise Error(wordless)
    # lane w520-d2a: every call ran, as each rider's own run runs them all: the riders' digests stand (a refusal before
    # here left them answering the owner's refusal, as their own runs would have been refused)
    if len(riders.lanes) > 0:
        riders.reached = True
    if digest.byte_length() == 0:
        raise Error("RuntimeError: " + _WORDS + lane.name + " marks no call's digest")
    return digest^


def _run_calls(lane: VerifyLane, handle: Int, held: List[Int]) raises:
    """A `calls_first` lane's calls (contract B7, lane wire-gen2 nn2a W8: Sequential's layer methods and compile build
    the state before its fit): each run as `_calls_digest` runs it, none digested, the states they made freed (a
    building call answers its state itself: `self`). Never tampered (the fit's input is)."""
    var minted = List[Int]()
    var tampered = True
    try:
        var outs = List[Int]()
        var kept_bufs = List[List[List[UInt8]]]()  # W3: every call's arrays, alive until the lane's calls end
        var fields = List[ResultArray]()
        for c in range(len(lane.calls)):  # driver-loop: over the lane's building calls (a few)
            var done = _lane_call(lane, c, handle, held, outs, fields, tampered)
            for k in range(len(done.made)):  # small-loop(the states one call made: one)
                minted.append(done.made[k])
            var call_bufs = List[List[UInt8]]()
            swap(call_bufs, done.bufs)
            kept_bufs.append(call_bufs^)
        _ = len(kept_bufs)
    except error:
        _free_held(minted)
        raise error^
    _free_held(minted)


struct _CallDone(Movable):
    """What one verify call answered: the states it made (the lane owns them; the caller frees them), its RESULT
    fields (copied; the RESULT is freed by the call's runner) and the "<class>.<method>" its RESULT digest is named
    by."""
    var made: List[Int]
    var kept: List[ResultArray]
    var name: String
    # WIRING fix-neural W3 (HELD VIEWS, 11 lanes): the call's array bytes, kept by the lane's call loop until its
    # calls end (a member may hold a view of them: GCNConv / SAGEConv's forward x, read by the next backward); empty for
    # a call that made none
    var bufs: List[List[UInt8]]
    # lane w110-verify-c-interface: the digest of the call's RESULT read through mojolearn_result_digest under `name`
    # before the RESULT was freed, for a call the lane digests whose `kept` IS the RESULT (no field added); "" otherwise
    var digest: String
    # (2026-12-15) the call's visible scalars (`_value_scalars`: an admit method's scalar output, its value word),
    # judged beside `kept`, digested when `kept` is empty (`_call_part`); empty for every other call
    var scalars: List[ResultArray]

    def __init__(out self, var made: List[Int], var kept: List[ResultArray], var name: String):
        self.made = made^
        self.kept = kept^
        self.name = name^
        self.bufs = List[List[UInt8]]()
        self.digest = String("")
        self.scalars = List[ResultArray]()


def _value_scalars(method: SchemaMethod, kept: List[ResultArray], value: List[UInt8]) -> List[ResultArray]:
    """THE CALL'S VALUE WORD as a visible scalar (2026-12-15; the first strict verify read 67 tests WRONG "no output
    named 'loss'"): an ADMIT method's SCALAR output (SCHEMA_OUT_SCALAR: Sequential.train_step's, evaluate's and
    loss_and_grads' loss) is the call's value word, which the C caller reads through mojolearn_member_call_named's
    `value` (capi/mojolearn_core_capi.mojo: `call.value` written there after the call), never a RESULT field. The
    method's first such output, when the RESULT does not hold a field of its name, is answered as a rank-0 float64
    field of that name holding the 8 bytes `value` (checks/native_tests/parity_c_common.mojo `_keep_scalars`, the same
    reading). One value word per call: only the first. A scan of the method's few outputs."""
    var out = List[ResultArray]()
    for k in range(len(method.out_names)):  # small-loop(the method's outputs: a handful)
        if method.out_kind(k) != SCHEMA_OUT_SCALAR:
            continue
        var held = False
        for q in range(len(kept)):  # small-loop(the RESULT's fields: a handful)
            if kept[q].name == method.out_names[k]:
                held = True
        if not held:
            out.append(ResultArray(method.out_names[k].copy(), MEMBER_F64, 0, 1, 0, value.copy()))
        break
    return out^


def _run_lane_call(lane: VerifyLane, c: Int, handle: Int, held: List[Int], mut outs: List[Int],
                   mut fields: List[ResultArray], mut tampered: Bool, digested: Bool = False) raises -> _CallDone:
    """Call `c` of the lane (contract B7): its target (-1 the lane's state, k make k), its values with its references
    (made states, earlier calls' products), its array block; its product appended to `outs`. `fields` (lane
    verify-in-core round 2): the kept RESULT fields of earlier calls a ref array reads (empty for every lane without).
    `digested`: the lane digests this call (`_calls_digest`): a method call's RESULT digest is read through
    mojolearn_result_digest (`_CallDone.digest`)."""
    ref vc = lane.calls[c]
    var target = handle
    if vc.on_call >= 0:
        # lane nn1b (W9 follow-up): the call runs on the STATE an earlier call made (a captured Program's run)
        if vc.on_call >= len(outs) or outs[vc.on_call] >= 0:
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " runs on call "
                + String(vc.on_call) + ", which made no state")
        target = -outs[vc.on_call]
    elif vc.on != VERIFY_ON_LANE:
        if vc.on < 0 or vc.on >= len(held):
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " names make " + String(vc.on)
                + " of " + String(len(held)))
        target = held[vc.on]
    var keys = vc.keys.copy()
    var values = _scratch_values(vc.values)  # lm1b W-V2 (leftovers2): a "{verify_dir}" text names a scratch file
    for r in range(len(vc.refs)):  # small-loop(the call's made-state values: a few)
        keys.append(vc.refs[r].param.copy())
        values.append(_ref_value(vc.refs[r], held, handle))  # lane fault-arms: "lane" the lane's own state
    for s in range(len(vc.ref_keys)):  # small-loop(the call's values naming earlier products)
        var r = vc.ref_calls[s]
        if r < 0 or r >= len(outs) or outs[r] == 0:
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " names no product of call "
                + String(r))
        _append_product(keys, values, vc.ref_keys[s], outs[r])
    if len(vc.array_ref_calls) > 0:
        _dict_refs(lane, c, fields, keys, values)  # WIRING fix-neural W1: "*dict" refs as one DICT value
    if len(vc.json_dict_keys) > 0:
        _json_dict_values(lane, c, fields, outs, keys, values)  # lane fault-arms: a kept JSON object as a DICT value
    if len(vc.text_keys) > 0:
        _text_values(lane, c, fields, keys, values)  # lane w1031: a kept TEXT answer as a text value
    for s in range(len(vc.saved_values)):  # small-loop(the call's saved states: one)
        # lane verify-cover2: the state `saved_of[s]` (VERIFY_ON_LANE the lane's own, k make k) saved through
        # mojolearn_model_save, as a caller saves it, into the scratch file its "{verify_dir}" value names (already the
        # scratch path here); `_scratch_paths` removes it after the run, as every "{verify_dir}" file of a call
        var at = vc.saved_values[s]
        var of = vc.saved_of[s]
        if at < 0 or at >= len(values) or (of != VERIFY_ON_LANE and (of < 0 or of >= len(held))):
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " saves state " + String(of)
                + " into value " + String(at) + " of " + String(len(values)))
        var saved = handle if of == VERIFY_ON_LANE else held[of]
        var file_bytes = verify_c_saved_bytes(_family_of(saved), saved, False)
        with open(values[at].text, "w") as fh:
            fh.write_bytes(Span(file_bytes))
    if vc.load_path.byte_length() > 0:
        # lane onnx-ext (2026-12-11): THE LOAD CALL (VerifyCall.load_path): the C library's model load of a file an
        # earlier call wrote (exporters.onnx.write's ONNX file), as class `load_as`, on this library's column; the
        # loaded state is the call's product, freed with the lane's other made states. Once per such call
        var loaded = _load_call(lane, c, vc.load_path, vc.load_as)
        _keep_result(vc, len(outs), loaded, fields)
        outs.append(-loaded.made[0])
        try:
            _keep_picks(lane, c, loaded, outs)  # (the generator gives a load call no picks: a no-op today)
        except error:
            # audit onnx-ext: the loaded state is not yet in the caller's minted list: freed here, once, on a refusal
            _free_held(loaded.made)
            raise error^
        return loaded^
    if vc.function.byte_length() > 0 or vc.make.byte_length() > 0:
        # lane verify-in-core round 3 (sub-lane P3): THE FUNCTION CALL (VerifyCall.function: lowbit.pack between a
        # block's calls, set_numeric_profile around one) and THE MAKE CALL (VerifyCall.make: a construction after the
        # calls before it, naming their products); its product, kept fields and picks as a method call's
        var own = _resolved_arrays(lane, c, fields) if len(vc.array_ref_calls) > 0 else vc.arrays.copy()
        var done: _CallDone
        if vc.function.byte_length() > 0:
            done = _call_function(vc.function, keys, values, own, tampered, lane.bump, vc.tamper, vc.keep_inout)
        else:
            if len(own) > 0:
                raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " makes " + vc.make
                    + ": a make call takes values, not arrays")
            if len(keys) == 1 and keys[0] == VERIFY_PARAMS_OF:
                _params_of(Int(values[0].handles[0]), keys, values)
            var made = List[Int]()
            made.append(_made(vc.make, keys, values))
            if vc.make_fit.byte_length() > 0:
                # the made state fitted through its FIT method on the lane's fixture (VerifyCall.make_fit); never
                # tampered (the lane's marked call or its files take the tamper)
                try:
                    _fit_make(made[0], lane.fixture, False, vc.make_fit)
                except error:
                    _free_held(made)
                    raise error^
            done = _CallDone(made^, List[ResultArray](), vc.make + ".__init__")
        _ = len(own)  # the call read these bytes through their addresses
        _keep_result(vc, len(outs), done, fields)
        outs.append(-done.made[0] if len(done.made) > 0 else _first_word(done.kept))
        _picks_or_free(lane, c, done, outs)
        return done^
    if vc.method == "set_params":
        # (audit w707a) set_params BETWEEN a lane's calls ({"method": "set_params", "keywords": {param: value}}), as a
        # caller sets them through mojolearn_estimator_set_params: a warm start's fit, set_params, fit on the lane's own
        # few rows, so its answer is stated. No product; one text compare a call
        verify_c_set_params(target, keys, values)
        outs.append(0)
        return _CallDone(List[Int](), List[ResultArray](), String("set_params"))
    var asks_param = vc.method.startswith(VERIFY_PARAM_CALL)
    if asks_param or vc.method.startswith(VERIFY_ATTRIBUTE_CALL):
        # lane w1035: A FITTED ATTRIBUTE READ AMONG THE CALLS ({"method": "attribute:<name>"}): the state as it stands between
        # two of them, on the lane's state, a make or a state a make call made. It takes no input and no tamper; its answer
        # is one field, kept, judged and digested as a method's. Lane w1076: and A PARAMETER ({"method":
        # "get_params:<name>"}), the same way. Two text compares a call
        var got: _CallDone
        if asks_param:
            got = _param_read(target, vc.method)
        else:
            got = _attribute_read(target, vc.method)
        _keep_result(vc, len(outs), got, fields)
        outs.append(_first_word(got.kept))
        _picks_or_free(lane, c, got, outs)
        return got^
    if not tampered and len(lane.peer) > 0 and len(vc.arrays) > 0:
        # lane leftovers3: a loopback lane's inputs are token ids (a BatchFeed's int32 batches, no float32 word): its
        # tamper is their first word's raw value + 1 (`_bump_first`)
        var own = vc.arrays.copy()
        tampered = _bump_first(own, lane.bump)
        var bumped = _run_method(target, vc.method, keys, values, own, tampered, lane.bump, False, False, False,
                                 digested)
        _ = len(own)  # the call read these bytes through its words
        _keep_result(vc, len(outs), bumped, fields)
        outs.append(-bumped.made[0] if len(bumped.made) > 0 else _first_word(bumped.kept))
        _picks_or_free(lane, c, bumped, outs)
        return bumped^
    if len(vc.array_ref_calls) > 0:
        # lane verify-in-core round 2 (sub-lane P): THE ARRAY REFS: the call's arrays with each ref array replaced by
        # the RESULT field of the earlier call it names (state_dict's arrays to load_state_dict, encode's ids to
        # decode); one copy of those few fields per such call, none for any other call
        var own = _resolved_arrays(lane, c, fields)
        var resolved = _run_method(target, vc.method, keys, values, own, tampered, lane.bump, vc.tamper,
                                   vc.keep_inout, vc.named_arrays, digested)
        _ = len(own)  # the call read these bytes through its words
        _keep_result(vc, len(outs), resolved, fields)
        outs.append(-resolved.made[0] if len(resolved.made) > 0 else _first_word(resolved.kept))
        _picks_or_free(lane, c, resolved, outs)
        return resolved^
    var done = _run_method(target, vc.method, keys, values, vc.arrays, tampered, lane.bump, vc.tamper, vc.keep_inout,
                           vc.named_arrays, digested)
    _keep_result(vc, len(outs), done, fields)
    # a state a call made is kept NEGATED (its handle), a tensor id as it is: `_product_value` gives the one an
    # ESTIMATOR value (a Program handed to Session.run / gradcheck), the other an INT (lane nn1b)
    outs.append(-done.made[0] if len(done.made) > 0 else _first_word(done.kept))
    _picks_or_free(lane, c, done, outs)
    return done^


def _refusal_judged(words: String, stated: String) raises -> String:
    """What a refusal the test states as `stated` is looked for in: the refusal's words, or, where it is stated by its
    identity ("@error: NOT_FITTED @operation: Ridge.predict"), the identity line of the refusal as the C interface answers
    it (core/verify_error.mojo), which must be the stated one WHOLE: a field the test does not state is one the refusal must
    not answer (an argument named wrongly is worse than none). Refusal path only."""
    if stated.startswith("@error: "):
        var line = verify_error_line()
        if line != stated:  # (written so that the stated words are not found in it)
            return line.replace("@", "@ ")
        return line^
    return words.copy()


def _lane_call(lane: VerifyLane, c: Int, handle: Int, held: List[Int], mut outs: List[Int],
               mut fields: List[ResultArray], mut tampered: Bool, digested: Bool = False) raises -> _CallDone:
    """Call `c` of the lane (`_run_lane_call`), or, for THE REFUSED CALL (lane w703e: VerifyCall.refusal), its refusal
    judged: refused in words that hold the stated text (read as a caller reads them, the C entry's last error), it
    answers nothing (product 0) and the lane goes on; else the lane is refused, saying what happened. Never tampered.
    One byte_length() per call of every other lane."""
    if lane.calls[c].refusal.byte_length() == 0:
        return _run_lane_call(lane, c, handle, held, outs, fields, tampered, digested)
    var words = String("")
    var whole = True
    var before = len(outs)
    # lane w1332: a session's function refused after its run holds none of the answers it made on the device (counted where
    # they are allocated and freed, core/device_result.mojo; such a lane runs on the verify's own thread, so no other call
    # counts between the two reads)
    var in_session = lane.calls[c].method == "function"
    var alive = device_answers_alive() if in_session else 0
    try:
        var done = _run_lane_call(lane, c, handle, held, outs, fields, whole)
        _free_held(done.made)
    except error:
        words = String(error)
    if words.byte_length() == 0:  # (first: the answers of a call that was not refused live with its session)
        raise Error("ValueError: " + _WORDS + lane.name + " call " + String(c) + " was not refused (expected: "
            + lane.calls[c].refusal + ")")
    if in_session and device_answers_alive() != alive:
        raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " left " + String(device_answers_alive() - alive)
            + " of its device answers allocated")
    words = _refusal_judged(words, lane.calls[c].refusal)
    if words.find(lane.calls[c].refusal) < 0:
        raise Error("ValueError: " + _WORDS + lane.name + " call " + String(c) + " was refused in other words than '"
            + lane.calls[c].refusal + "': " + words)
    outs.resize(before, 0)
    outs.append(0)
    return _CallDone(List[Int](), List[ResultArray](), lane.calls[c].method.copy())


def _keep_result(vc: VerifyCall, product: Int, done: _CallDone, mut fields: List[ResultArray]):
    """lane verify-in-core round 2 (VerifyCall.keep_result): the RESULT fields of a call a later call's array ref reads,
    kept under "<product>:<field>" (`product` the call's product index, the generator's "$name"). Nothing for any
    other call (one Bool test)."""
    if not vc.keep_result:
        return
    for k in range(len(done.kept)):  # small-loop(the call's RESULT fields: a handful)
        ref f = done.kept[k]
        var kept = ResultArray(String(product) + ":" + f.name, f.dtype, f.rank, f.rows, f.cols, f.data.copy())
        kept.shape = f.shape.copy()
        fields.append(kept^)


def _picks_or_free(lane: VerifyLane, c: Int, done: _CallDone, mut outs: List[Int]) raises:
    """`_keep_picks` of call `c`, and on its refusal the states the call made freed (`_free_handle`) before the refusal
    is raised: they are not yet in the caller's minted list (lane w110a, audit of w110f: a refused pick left them in
    the table until the process ended; the load call's own form, `_load_call`'s caller, already freed them). One call
    per lane call; nothing more on the passing path."""
    try:
        _keep_picks(lane, c, done, outs)
    except error:
        _free_held(done.made)
        raise error^


def _field_array(key: String, f: ResultArray) -> VerifyArray:
    """A kept RESULT field as a call array named `key`: its dtype, its extents (rank 0 a scalar, 1 [rows], 2 [rows,
    cols], 3 .. 8 its `shape`) and the bytes of its elements."""
    var shape = List[Int64]()
    if len(f.shape) > 0:
        for d in range(len(f.shape)):  # small-loop(the field's extents)
            shape.append(Int64(f.shape[d]))
    elif f.rank == 1:
        shape.append(Int64(f.rows))
    elif f.rank >= 2:
        shape.append(Int64(f.rows))
        shape.append(Int64(f.cols))
    var width = _element_width(f.dtype)
    var n = f.count() * width if width > 0 else len(f.data)
    var bytes = List[UInt8](capacity=max(n, 1))
    for i in range(min(n, len(f.data))):  # small-loop(one light field's bytes)
        bytes.append(f.data[i])
    if f.dtype == RESULT_DTYPE_TEXT:
        # lane w699c (2026-12-22): a TEXT answer given to a later call as its array of values (digest's text, compared
        # with another's by metrics.accuracy_score): one text (rank 0) is an array of one value, each value NUL-ended
        if len(shape) == 0:
            shape.append(Int64(1))
        if len(bytes) == 0 or bytes[len(bytes) - 1] != 0:
            bytes.append(UInt8(0))
    return VerifyArray(key.copy(), f.dtype, shape^, bytes^)


def _resolved_arrays(lane: VerifyLane, c: Int, fields: List[ResultArray]) raises -> List[VerifyArray]:
    """Call `c`'s arrays with its ref arrays (dtype VERIFY_ARRAY_REF) resolved from the kept RESULT fields
    (`_keep_result`): the i-th ref array is field `array_ref_fields[i]` of product `array_ref_calls[i]` under the ref
    array's own key, or with field "*" every field of that product in order, each under its own name, or with field
    "#0" its first field under the ref array's key; one of field "*words" is no array (`_words_into`). A field that was not
    kept is refused in words naming it. Once per such call."""
    ref vc = lane.calls[c]
    var out = List[VerifyArray](capacity=len(vc.arrays))
    var r = 0
    for j in range(len(vc.arrays)):  # small-loop(the call's arrays: a few)
        if vc.arrays[j].dtype != VERIFY_ARRAY_REF:
            out.append(vc.arrays[j].copy())
            continue
        if r >= len(vc.array_ref_calls):
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " has more ref arrays than refs")
        var prefix = String(vc.array_ref_calls[r]) + ":"
        var want = vc.array_ref_fields[r].copy()
        r += 1
        if want == "*words":
            continue  # (lane w941: no array of the call: `_words_into`)
        var found = False
        for k in range(len(fields)):  # small-loop(the kept fields: a handful)
            if not fields[k].name.startswith(prefix):
                continue
            var name = String(fields[k].name[byte = prefix.byte_length() : fields[k].name.byte_length()])
            if (want == "*" or want == "*dict") and name.startswith("@"):
                # thin-core audit: a RESULT's form words ("@nesting" and its two companions, which the core now writes
                # for a function's list / per-item / split outputs) are no array a later call reads
                continue
            if want == "*":
                # every numeric field (a TEXT field, a state_dict's list of names, is no array a load reads); lane
                # verify-in-core round 3 (sub-lane P3): a ref array whose key ends with "." prefixes each field's name
                # with it (lowbit.pack's fields "w" given to lowbit.unpack as "weights.w"); any other key, the names
                if fields[k].dtype != RESULT_DTYPE_TEXT:
                    if vc.arrays[j].key.endswith("."):
                        out.append(_field_array(vc.arrays[j].key + name, fields[k]))
                    else:
                        out.append(_field_array(name, fields[k]))
                found = True
            elif want == "*dict":
                # WIRING fix-neural W1 (applied by audit verify-parts): a flattened dict param's arrays (rank >= 1 numeric
                # fields) by their names; its rank-0 numeric fields go as one DICT value (`_dict_refs`)
                if fields[k].dtype != RESULT_DTYPE_TEXT and fields[k].rank > 0:
                    out.append(_field_array(name, fields[k]))
                found = True
            elif want == "#0":
                # the RESULT's FIRST field under the ref array's own key (a transform's one output as inverse_transform's
                # X, whatever the output is named)
                out.append(_field_array(vc.arrays[j].key, fields[k]))
                found = True
                break
            elif name == want:
                out.append(_field_array(vc.arrays[j].key, fields[k]))
                found = True
                break
        if not found:
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " reads field '" + want
                + "' of an earlier call's RESULT, which holds no such field")
    return out^


def _words_into(lane: VerifyLane, c: Int, prefix: String, key: String, fields: List[ResultArray], keys: List[String],
                mut values: List[SchemaValue]) raises:
    """lane w941: a "*words" ref array of call `c`: the kept int64 words of Session.function_value of an estimator's state
    (its saved state, whole numbers) written, separated by commas, in place of the text "{words}", quotes included, in the
    call's text value `key`, as a caller writes a saved state into a node's arguments ({"@state": [..]}). Refused in words
    when the earlier call kept no such field or the call has no such text. Once per such call."""
    for k in range(len(fields)):  # small-loop(the kept fields: a handful)
        if fields[k].name != prefix + "array" or fields[k].dtype != MEMBER_I64:
            continue
        var text = String("")
        for w in range(len(fields[k].data) // 8):  # small-loop(a small saved state's words)
            var word = 0
            for b in range(8):  # small-loop(one word's bytes)
                word |= Int(fields[k].data[8 * w + b]) << (8 * b)
            text += (", " if w > 0 else "") + String(word)
        for v in range(len(keys)):  # small-loop(the call's values: a handful)
            if keys[v] == key and values[v].text.find("\"{words}\"") >= 0:
                var whole = values[v].text.replace("\"{words}\"", text)
                values[v].text = whole^
                return
    raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " writes a saved state's words into '" + key
        + "', and has no such text or no such words")


def _dict_refs(lane: VerifyLane, c: Int, fields: List[ResultArray], mut keys: List[String],
               mut values: List[SchemaValue]) raises:
    """WIRING fix-neural W1 (applied by audit verify-parts, 2026-12-09; smoke 2afcec3334 identity.optim-resume.*.resumed:
    "<Opt>.load_state_dict() missing 1 required positional argument"): each "*dict" ref array of call `c` gives the kept
    RESULT's rank-0 numeric fields as ONE DICT value under the ref array's key (an optimizer's flattened state dict:
    the member reads finals[0] as the state's numeric leaves, as python_capi `_flatten_dict` sends them). Nothing for
    any other ref. Once per such call."""
    ref vc = lane.calls[c]
    var r = 0
    for j in range(len(vc.arrays)):  # small-loop(the call's arrays: a few)
        if vc.arrays[j].dtype != VERIFY_ARRAY_REF:
            continue
        if r >= len(vc.array_ref_calls) or r >= len(vc.array_ref_fields):
            return  # `_resolved_arrays` refuses it in words
        var want = vc.array_ref_fields[r].copy()
        var prefix = String(vc.array_ref_calls[r]) + ":"
        r += 1
        if want == "*words":
            _words_into(lane, c, prefix, vc.arrays[j].key, fields, keys, values)
            continue
        if want != "*dict":
            continue
        var d = SchemaValue(SCHEMA_VALUE_DICT, 0.0, String(""))
        for k in range(len(fields)):  # small-loop(the kept fields: a handful)
            ref f = fields[k]
            if not f.name.startswith(prefix) or f.dtype == RESULT_DTYPE_TEXT or f.rank != 0 or len(f.data) == 0:
                continue
            d.keys.append(String(f.name[byte = prefix.byte_length() : f.name.byte_length()]))
            d.numbers.append(_scalar_f64(f))
        keys.append(vc.arrays[j].key.copy())
        values.append(d^)


def _json_dict_values(lane: VerifyLane, c: Int, fields: List[ResultArray], outs: List[Int], mut keys: List[String],
                      mut values: List[SchemaValue]) raises:
    """lane fault-arms (2026-12-09; VerifyCall.json_dict_keys): each JSON DICT value of call `c`, appended to the call's
    `keys` / `values`: the JSON object in the kept TEXT field <product>:<field> (an earlier call's RESULT, kept by its
    `keep_result`), every NUMBER member as float64 from its token, each remapped member as the product of the call
    its remap names (a tensor id of this lane's other session). A field that was not kept, a text that is no JSON
    object, a remap naming no member, and a remapped product that is no tensor id (0, or a state: negative) are each
    refused in words: the lane must fail, never load a half state. Only a call with such a value pays it (one len()
    per call for every other call); once per such call."""
    ref vc = lane.calls[c]
    for d in range(len(vc.json_dict_keys)):  # small-loop(the call's JSON dict values: one)
        var want = String(vc.json_dict_calls[d]) + ":" + vc.json_dict_fields[d]
        var doc = JsonDoc()
        var root = _json_pick_root(lane, c, fields, want, doc)  # refuses a field not kept, or no JSON object
        var dv = SchemaValue(SCHEMA_VALUE_DICT, 0.0, String(""))
        var used = 0
        var wanted = 0
        for r in range(len(vc.json_remap_of)):  # small-loop(the value's remaps: two)
            if vc.json_remap_of[r] == d:
                wanted += 1
        for m in range(len(doc.names[root])):  # small-loop(the object's members: a handful)
            var name = doc.names[root][m].copy()
            var node = doc.kids[root][m]
            var remapped = -1
            for r in range(len(vc.json_remap_names)):  # small-loop(the value's remaps: two)
                if vc.json_remap_of[r] == d and vc.json_remap_names[r] == name:
                    remapped = r
                    break
            if remapped >= 0:
                var p = vc.json_remap_calls[remapped]
                if p < 0 or p >= len(outs) or outs[p] <= 0:
                    raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " remaps member "
                        + name + " to product " + String(p) + ", which is no tensor id")
                dv.keys.append(name)
                dv.numbers.append(Float64(outs[p]))
                used += 1
            elif json_kind(doc, node) == JSON_NUMBER:
                dv.keys.append(name)
                dv.numbers.append(decimal_float64(doc.text[node]))
        # audit fault-arms: an object with no number member would pass an empty DICT (verify must be able to fail)
        if len(dv.keys) == 0:
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " builds its JSON dict value"
                + " from field " + vc.json_dict_fields[d] + ", which holds no number member")
        if used != wanted:
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " remaps a member the JSON object"
                + " in field " + vc.json_dict_fields[d] + " does not hold")
        keys.append(vc.json_dict_keys[d].copy())
        values.append(dv^)


def _text_values(lane: VerifyLane, c: Int, fields: List[ResultArray], mut keys: List[String],
                 mut values: List[SchemaValue]) raises:
    """Lane w1031 (VerifyCall.text_keys): each TEXT VALUE of call `c`, appended to the call's `keys` / `values`: the text in
    the kept TEXT field <product>:<field> of an earlier call, up to its first NUL, as a caller reads and hands it on. A
    field that was not kept or is no TEXT field is refused in words. Once per such call."""
    ref vc = lane.calls[c]
    for t in range(len(vc.text_keys)):  # small-loop(the call's text values: one)
        var want = String(vc.text_calls[t]) + ":" + vc.text_fields[t]
        var found = False
        for k in range(len(fields)):  # small-loop(the kept fields: a handful)
            if fields[k].name == want and fields[k].dtype == RESULT_DTYPE_TEXT:
                keys.append(vc.text_keys[t].copy())
                values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, _field_text(fields[k], False)))
                found = True
                break
        if not found:
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " takes the text of field '"
                + vc.text_fields[t] + "' of an earlier call's RESULT, which holds no such TEXT field")


def _scalar_f64(f: ResultArray) -> Float64:
    """A rank-0 RESULT field's one element as float64 (F64, F32, I64, I32, U8: the dtypes a state_dict answers)."""
    var p = Int(f.data.unsafe_ptr())
    if f.dtype == MEMBER_F64 and len(f.data) >= 8:
        return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=p)[]
    if f.dtype == MEMBER_I64 and len(f.data) >= 8:
        return Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p)[])
    if f.dtype == MEMBER_F32 and len(f.data) >= 4:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=p)[])
    if f.dtype == MEMBER_I32 and len(f.data) >= 4:
        return Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=p)[])
    return Float64(Int(f.data[0]))


def _keep_picks(lane: VerifyLane, c: Int, done: _CallDone, mut outs: List[Int]) raises:
    """Lane parity-large-c (G16): call `c`'s further products (VerifyCall.keep_picks), each appended to `outs` after the
    call's own product: "made:<k>" the k-th state it made (negated, as a product state), "field:<name>" the first integer
    word of its RESULT field <name> (0 when the call answered no such field). Nothing for a call without picks (every
    lane but the control-checkpoint ones): one len() per call."""
    ref picks = lane.calls[c].keep_picks
    for p in range(len(picks)):  # small-loop(the call's kept picks: a few)
        if picks[p].startswith("made:"):
            var k = atol(String(picks[p][byte=5:]))
            if k < 0 or k >= len(done.made):
                raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " made "
                    + String(len(done.made)) + " states, not a state " + String(k))
            outs.append(-done.made[k])
        elif picks[p].startswith("field:"):
            var name = String(picks[p][byte=6:])
            # lane verify-in-core round 3 (sub-lane P3; the old tape_layout split): "field:<name>#<i>" picks the field's
            # i-th integer word (split's second view id), "field:<name>" its first (every pick before)
            var item = 0
            var hash_at = name.rfind("#")
            if hash_at > 0:
                item = Int(atol(String(name[byte = hash_at + 1 :])))
                var bare = String(name[byte=0:hash_at])
                name = bare^
            var word = 0
            for f in range(len(done.kept)):  # small-loop(the call's RESULT fields: a handful)
                if done.kept[f].name != name:
                    continue
                var at = Int(done.kept[f].data.unsafe_ptr())
                if done.kept[f].dtype == MEMBER_I64 and len(done.kept[f].data) >= 8 * (item + 1):
                    word = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=item])
                elif done.kept[f].dtype == MEMBER_I32 and len(done.kept[f].data) >= 4 * (item + 1):
                    word = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=item])
                _ = len(done.kept[f].data)  # read through `at` above
                break
            outs.append(word)
        elif picks[p].startswith("json:"):
            # wave3 (smoke 5767d8c673, identity.graph.broadcast_relu_training_run_first): "json:<field>:<key>" the
            # integer member <key> of the JSON object in TEXT field <field> (0 when the call answered no such field or
            # member): Session.optimizer_state's "state" names its buffers by TENSOR ID, a session handle whose number
            # depends on every handle the session retired before (a run's replay temporaries), never on the buffer;
            # a later numpy(h=<pick>) digests the buffer itself
            # wave3 audit: a field or member the call did not answer is REFUSED in words (it was 0, a handle that
            # names nothing: the lane's later numpy would have been refused in other words, or a digest made of
            # nothing); verify must be able to fail
            var field = String("")
            var member = String("")
            # lane w1415: "json:<field>:<key>#<i>" the i-th number of the list <key> (Program.describe's "params")
            var item = _json_pick_parts(lane, c, picks[p], field, member)
            var doc = JsonDoc()
            var root = _json_pick_root(lane, c, done.kept, field, doc)
            var node = json_member(doc, root, member)
            if item >= 0:
                node = json_item(doc, node, item) if (node >= 0 and json_kind(doc, node) == JSON_ARRAY
                                                     and item < json_count(doc, node)) else -1
            if node < 0 or json_kind(doc, node) != JSON_NUMBER:
                raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " keeps '" + picks[p]
                    + "': its JSON object in field " + field + " has no number member " + member)
            outs.append(json_number_int(doc, node))
        else:
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " keeps '" + picks[p]
                + "': a pick is made:<k>, field:<name> or json:<field>:<key>")


def _json_pick_parts(lane: VerifyLane, c: Int, pick: String, mut field: String, mut member: String) raises -> Int:
    """wave3 audit: "json:<field>:<key>" split at its first colon after the prefix; an empty field or key is refused
    in words (tools/ops/gen_verify_table.py refuses it first). Answers the place <i> of "json:<field>:<key>#<i>" (lane
    w1415), -1 without one. Once per pick."""
    var spec = String(pick[byte=5:])
    var colon = spec.find(":")
    if colon <= 0 or colon + 1 >= spec.byte_length():
        raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " keeps '" + pick
            + "': a json pick is json:<field>:<key>")
    field = String(spec[byte=0:colon])
    member = String(spec[byte = colon + 1 :])
    var hash_at = member.rfind("#")
    if hash_at <= 0:
        return -1
    var item = Int(atol(String(member[byte = hash_at + 1 :])))
    var bare = String(member[byte=0:hash_at])
    member = bare^
    return item


def _json_pick_root(lane: VerifyLane, c: Int, kept: List[ResultArray], field: String, mut doc: JsonDoc) raises -> Int:
    """wave3 audit: the JSON object in TEXT field `field` of call `c`'s RESULT, parsed into `doc` (its root node). A
    call that answered no such TEXT field, or a text that is no JSON object, is refused in words. Once per pick."""
    for f in range(len(kept)):  # small-loop(the call's RESULT fields: a handful)
        if kept[f].name != field or kept[f].dtype != RESULT_DTYPE_TEXT:
            continue
        var raw = List[UInt8](capacity=len(kept[f].data))
        for b in range(len(kept[f].data)):  # small-loop(one small JSON text's bytes, once per pick)
            if kept[f].data[b] == 0:
                break  # a TEXT field's bytes end with one NUL
            raw.append(kept[f].data[b])
        var root = json_parse(doc, raw)
        if json_kind(doc, root) != JSON_OBJECT:
            raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " keeps a json pick of field "
                + field + ", whose text is no JSON object")
        return root
    raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " keeps a json pick of field " + field
        + ", which its RESULT does not answer as a TEXT field")


def _json_ids_blanked(lane: VerifyLane, c: Int, kept: List[ResultArray]) raises -> List[ResultArray]:
    """wave3 audit: a DIGESTED call's RESULT with each member its json picks name set to null in its TEXT field, every
    other field and member as answered. Session.optimizer_state answers its buffers as tensor ids (session handle
    numbers a run before the call renumbers); the lane digests those buffers' values through the picks, and the
    text's other members (step, beta1_power, beta2_power, mu_product) stay in the digest as values. Only a digested
    call with a json pick pays it (six lanes), once per lane run."""
    var out = kept.copy()
    ref picks = lane.calls[c].keep_picks
    for p in range(len(picks)):  # small-loop(the call's kept picks: a few)
        if not picks[p].startswith("json:"):
            continue
        var field = String("")
        var member = String("")
        _ = _json_pick_parts(lane, c, picks[p], field, member)
        for f in range(len(out)):  # small-loop(the call's RESULT fields: a handful)
            if out[f].name != field or out[f].dtype != RESULT_DTYPE_TEXT:
                continue
            var doc = JsonDoc()
            var root = _json_pick_root(lane, c, out, field, doc)
            json_put(doc, root, member, json_add_null(doc))
            var text = List[UInt8]()
            json_write(doc, root, text)
            text.append(0)  # a TEXT field's bytes end with one NUL
            out[f].data = text^
            break
    return out^


def _has_json_pick(picks: List[String]) -> Bool:
    """wave3 audit: whether a call keeps a json pick (one prefix test per pick; none for a call without picks)."""
    for p in range(len(picks)):  # small-loop(the call's kept picks: a few)
        if picks[p].startswith("json:"):
            return True
    return False


def _lane_or_peer_call(lane: VerifyLane, c: Int, digested: Bool, handle: Int, held: List[Int], mut outs: List[Int],
                       mut fields: List[ResultArray], mut tampered: Bool) raises -> _CallDone:
    """Call `c` of a multi-call lane: with its loopback peer (`_run_with_peer`) when it is the digested call of a lane
    that has one, else alone (`_run_lane_call`)."""
    if digested and len(lane.peer) > 0:
        return _run_with_peer(lane, c, handle, held, outs, fields, tampered)
    return _lane_call(lane, c, handle, held, outs, fields, tampered, digested)


# ---- THE ANSWER (2026-12-14; docs/plans/VERIFY_THROUGH_THE_PUBLIC_FUNCTIONS.md "Expected values in the same fit")
#
# A lane's outputs are judged against the expectations its conformance case states (VerifyLane expect_*), IN THE SAME
# FIT that gives its digest: the check reads the fields the digest reads (a function lane's visible scalars and its
# RESULT's fields before the RESULT is freed; a multi-call lane's digested call's kept fields), so there is no second
# call, no second pass over the data and, on a GPU column, no download beside the one the RESULT already holds (a
# RESULT's fields are host bytes: core/result_store.mojo). The check only READS: no digest changes. The rule is the C
# runner's (capi/tests/function_smoke.c `replay_case`), so one case means the same thing to both: an output by name (a
# visible scalar first, then the RESULT's field), its dtype when stated (never a visible scalar's: it is read as
# float64), a TEXT field's exact value or a text it contains, else its float64 elements (as mojolearn_result_get reads
# them with dst dtype F64: core/result_store.mojo `result_copy`) as many as stated, each within the tolerance (0: the
# same float64 bits; a NaN matches any NaN; an infinity only itself); and the stated extents (the case's "shape", which
# the C runner does not read). A tamper run (VERIFY_FLAG_TAMPER) judges nothing (its moved input moves the answer by
# design); the answer tamper (VERIFY_FLAG_TAMPER_ANSWER) moves the first expectation so the lane must read WRONG.


struct VerifyJudged(Movable, Defaultable):
    """A lane run's answer so far: VERIFY_ANSWER_* and the first wrong expectation's words. UNJUDGED until a check
    runs; a WRONG stays WRONG (a lane with several judged calls). One per lane run."""
    var answer: Int
    var text: String

    def __init__(out self):
        self.answer = VERIFY_ANSWER_UNJUDGED
        self.text = String("")

    def correct(mut self):
        if self.answer != VERIFY_ANSWER_WRONG:
            self.answer = VERIFY_ANSWER_CORRECT

    def wrong(mut self, var words: String):
        if self.answer != VERIFY_ANSWER_WRONG:
            self.answer = VERIFY_ANSWER_WRONG
            self.text = words^


# ---------------------------------------------------------------- THE RIDERS (lane w520-v1, 2026-12-20; B3)
# A rider (its owner named by the index's `verify_lane_owner`) is a lane whose construction, makes, fixture and fit
# are its owner's and whose digest is
# one more call of that fit (an estimator rider's `call_method`) or one make of its owner's run (a function rider's
# `digest_make`): tools/ops/gen_verify_table.py `check_riders` proves it. When the owner runs in the same verify run, the
# front (core/core_verify.mojo `_outcomes_of`) builds its riders and hands them over here: the owner's run fits ONCE,
# runs its own call, then each rider's call on the same fitted state and the same (possibly tampered) fixture
# (`_riders_run`), or reads each rider's make (`_function_riders`); each rider's digest is compared with ITS OWN reference
# and its answer judged on ITS OWN expectations (`_rider_outcomes`), so a wrong answer or a changed digest of any one
# method fails that method's lane by name. (Lane w1429: a third form, a rider whose leading calls are its multi-call owner's, is
# THE RIDERS OF A SHARED PREFIX above `_calls_digest`.) A rider selected without its owner runs whole, as the lane it is (the same
# digest by construction). The tamper: the fit's moved word (or the first call that reads X when the fit reads none)
# reaches every rider, as each rider's own run moved it before. Before this, every rider refitted (266 lanes in 100
# groups). Small loops over an owner's few riders, once per run: no loop of a product call path.


#: VerifyRiders.progress: the rider's own expectations were judged on its first digested call; a call of its run was refused
comptime RIDER_LED = 1
comptime RIDER_REFUSED = 2


def _unreached_words() -> String:
    return String("RuntimeError: ") + _WORDS + "its owner's run did not reach this rider's call"


struct VerifyRiders(Movable, Defaultable):
    """An owner's riders for one run (section note): the rider lanes the front built (references and bump set), and per
    rider what the owner's run gave it: its digest ("" none), its refusal's words ("" none), its answer (VERIFY_ANSWER_*
    and the first wrong expectation's words), its call's wall time; then its OUTCOME (`_rider_outcomes`). Empty (no
    allocation) for every lane without riders: one length test per lane run."""
    var lanes: List[VerifyLane]
    var digests: List[String]
    var refusals: List[String]
    var answers: List[Int]
    var answer_texts: List[String]
    var ns: List[Int]
    var outcomes: List[VerifyOutcome]
    # audit w520-v1a: the owner's run reached its riders' calls (`_riders_run`, `_function_riders`), so a refusal of
    # the owner raised after them (its own call, its round trip, its multi-driver check) leaves each rider its own
    # outcome; False: no rider's call ran, and every rider answers the owner's refusal (`_outcome_lane`)
    var reached: Bool
    # lane w1429 (THE RIDERS OF A SHARED PREFIX): per rider, how many of its leading calls the owner's run makes for it, -1 for a
    # rider of another form (the front sets it beside `lanes`); and how far its run is (0, RIDER_LED, RIDER_REFUSED)
    var shared: List[Int]
    var progress: List[Int]

    def __init__(out self):
        self.shared = List[Int]()
        self.progress = List[Int]()
        self.lanes = List[VerifyLane]()
        self.digests = List[String]()
        self.refusals = List[String]()
        self.answers = List[Int]()
        self.answer_texts = List[String]()
        self.ns = List[Int]()
        self.outcomes = List[VerifyOutcome]()
        self.reached = False

    def reset(mut self):
        """Every rider's results cleared to "the owner's run did not reach its call" (once per owner run)."""
        self.reached = False
        var n = len(self.lanes)
        if n == 0:
            return  # (audit w520-v1a: a lane without riders builds no words and allocates nothing here)
        self.digests = List[String](length=n, fill=String(""))
        self.refusals = List[String](length=n, fill=_unreached_words())
        self.answers = List[Int](length=n, fill=VERIFY_ANSWER_UNJUDGED)
        self.answer_texts = List[String](length=n, fill=String(""))
        self.ns = List[Int](length=n, fill=0)
        self.progress = List[Int](length=n, fill=0)

    def any_shared(self) -> Bool:
        """Whether some rider is one of a shared prefix of calls (lane w1429)."""
        for r in range(len(self.shared)):  # small-loop(an owner's riders: a few)
            if self.shared[r] >= 0:
                return True
        return False

    def start_shared(mut self):
        """The results of the riders of a shared prefix back to "the owner's run did not reach its call", before a run: they
        are added up over the calls (lane w1429)."""
        for r in range(len(self.lanes)):  # small-loop(an owner's riders: a few)
            if self.shared[r] < 0:
                continue
            self.digests[r] = String("")
            self.refusals[r] = _unreached_words()
            self.answers[r] = VERIFY_ANSWER_UNJUDGED
            self.answer_texts[r] = String("")
            self.ns[r] = 0
            self.progress[r] = 0

    def refuse(mut self, r: Int, var words: String):
        """Rider `r` of a shared prefix is refused in `words`, its own: none of its later calls runs."""
        self.refusals[r] = words^
        self.progress[r] = RIDER_REFUSED
        self.reached = True

    def cut_short(mut self, owner: String, why: String):
        """The run of `owner` ended in the refusal `why`: each rider it had not answered yet (one of a prefix whose own calls did
        not run, and every rider of the whole run, whose own run makes the refused call too) is refused, by its name and in
        those words (audit w1438: beside a rider that was answered, the others said only that they were not reached)."""
        for r in range(len(self.lanes)):  # small-loop(an owner's riders: a few)
            if self.shared[r] >= 0 and (self.progress[r] == RIDER_REFUSED or self.refusals[r].byte_length() == 0):
                continue  # (its own outcome stands)
            self.digests[r] = String("")
            self.refusals[r] = (String("RuntimeError: ") + _WORDS + "its owner lane '" + owner
                + "' was refused, and this rider's call runs on its fit: " + why)
            if self.shared[r] < 0:
                self.answers[r] = VERIFY_ANSWER_UNJUDGED
                self.answer_texts[r] = String("")

    def twin(self) -> VerifyRiders:
        """The same riders with no results (a tamper run's untampered baseline)."""
        var other = VerifyRiders()
        if len(self.lanes) > 0:
            other.lanes = self.lanes.copy()
            other.shared = self.shared.copy()
            other.reset()
        return other^

    def owed(self) -> Bool:
        """Whether some rider has no recorded reference."""
        for r in range(len(self.lanes)):  # small-loop(an owner's riders: a few)
            if self.lanes[r].expected.byte_length() == 0:
                return True
        return False


def _riders_run(handle: Int, index: Int, mut fx: VerifyFixture, tamper: Bool, fit_moved: Bool, x_moved_in: Bool,
                no_word_left: Bool, held: List[Int], mut riders: VerifyRiders):
    """Each estimator rider's call (section note) on the owner's fitted state `handle`, through `_call_digest` with the
    rider's own lane (its call, its expectations, its batch part), on the owner's fixture `fx` as the owner's run
    left it. THE TAMPER, as each rider's own run took it (audit w520-v1a: was one flag, so a rider that reads nothing,
    after an owner's call that moved X, gave the untampered digest where its own run refused): `fit_moved`, the fit
    moved a word (no rider moves another); else X is moved once for every rider that reads it (`x_moved_in`: the
    owner's call moved it in `fx`; otherwise the first such rider moves it), and a rider that reads nothing refuses as
    its own run did when no word is left to move (`no_word_left`: the lane fits, or its files take no tamper). Never
    raises: a rider's refusal is its own (the others still run)."""
    riders.reached = True
    var x_moved = x_moved_in
    for r in range(len(riders.lanes)):  # driver-loop: over the owner's riders (a few digested calls)
        var judged = VerifyJudged()
        var start = perf_counter_ns()
        try:
            var reads_x = riders.lanes[r].call_input != VERIFY_INPUT_NONE
            if tamper and not fit_moved and not reads_x and no_word_left:
                raise Error("ValueError: " + _WORDS + riders.lanes[r].name + " reads no input word to tamper with")
            var rider_tamper = tamper and not fit_moved and reads_x and not x_moved
            var got = _call_digest(handle, index, riders.lanes[r], fx, rider_tamper, held, not tamper, judged)
            if rider_tamper:
                x_moved = True
            riders.digests[r] = got^
            riders.refusals[r] = String("")
        except error:
            riders.refusals[r] = String(error)
        riders.ns[r] = Int(perf_counter_ns() - start)
        riders.answers[r] = judged.answer
        swap(riders.answer_texts[r], judged.text)


def _function_riders(held: List[Int], mut riders: VerifyRiders):
    """Each function rider's digest (section note): the member digest of the make its `digest_make` names, after the
    owner's run (its calls and its function), as the rider's own run reads it. Never raises."""
    riders.reached = True
    for r in range(len(riders.lanes)):  # driver-loop: over the owner's riders (a few made states)
        var start = perf_counter_ns()
        try:
            var k = riders.lanes[r].digest_make
            if k < 0 or k >= len(held):
                raise Error("RuntimeError: " + _WORDS + riders.lanes[r].name + " digests make " + String(k) + " of "
                    + String(len(held)))
            var got = verify_c_digest(_family_of(held[k]), held[k])
            riders.digests[r] = got^
            riders.refusals[r] = String("")
        except error:
            riders.refusals[r] = String(error)
        riders.ns[r] = Int(perf_counter_ns() - start)


def _rider_outcomes(tamper: Bool, base: VerifyRiders, mut riders: VerifyRiders):
    """Each rider's OUTCOME from what the owner's run gave it (section note), as `_outcome_run` makes the owner's: its
    digest against ITS reference (under a tamper with no reference, against `base`'s untampered digest), its answer
    judged on its own expectations (a run that never reached them is WRONG; a rider that states none is NONE)."""
    riders.outcomes = List[VerifyOutcome](capacity=len(riders.lanes))
    for r in range(len(riders.lanes)):  # small-loop(an owner's riders: a few)
        # (the rider's words read first: no borrow of a rider lives while the per-rider results are written)
        var own_expected = riders.lanes[r].expected.copy()
        var states = riders.lanes[r].states_answer()
        var rider_name = riders.lanes[r].name.copy()
        var answer = riders.answers[r]
        var answer_text = riders.answer_texts[r].copy()
        var got: VerifyOutcome
        if riders.refusals[r].byte_length() > 0:
            got = VerifyOutcome(VERIFY_OUTCOME_REFUSED, String(""), own_expected^, riders.refusals[r].copy())
        else:
            var expected = own_expected^
            var note = String("")
            if tamper and expected.byte_length() == 0:
                if r < len(base.digests) and base.digests[r].byte_length() > 0:
                    expected = base.digests[r].copy()
                    note = String("tamper: compared with this run's untampered digest (no reference recorded)")
            var digest = riders.digests[r].copy()
            if expected.byte_length() == 0:
                got = VerifyOutcome(VERIFY_OUTCOME_OWED, digest^, String(""),
                                    String("no reference recorded (tools/ops/gen_verify_table.py --record)"))
            elif digest == expected:
                got = VerifyOutcome(VERIFY_OUTCOME_MATCHED, digest^, expected^, note^)
            else:
                got = VerifyOutcome(VERIFY_OUTCOME_DIFFERS, digest^, expected^, note^)
            if not tamper and answer == VERIFY_ANSWER_UNJUDGED and states:
                answer = VERIFY_ANSWER_WRONG
                answer_text = (String("ValueError: ") + _WORDS + rider_name + ": its run gave a digest and judged "
                    + "none of the expectations its case states (no judged call reached them)")
        got.answer = answer
        got.answer_text = answer_text^
        got.ns = riders.ns[r]
        if not states:
            got.answer = VERIFY_ANSWER_NONE
            got.answer_text = String("")
        riders.outcomes.append(got^)


def _riders_like(outcome: Int, text: String, mut riders: VerifyRiders):
    """Every rider's outcome is the owner's (a column that does not run the owner, or an owner whose run was refused
    before any rider's call): `outcome` and the words `text`, each with its own reference."""
    riders.outcomes = List[VerifyOutcome](capacity=len(riders.lanes))
    for r in range(len(riders.lanes)):  # small-loop(an owner's riders: a few)
        riders.outcomes.append(VerifyOutcome(outcome, String(""), riders.lanes[r].expected.copy(), text.copy()))


def _moved(want: Float64, tol: Float64) -> Float64:
    """THE ANSWER TAMPER of one stated value: a value no check within `tol` accepts (four tolerances away, or the next
    float64 when that rounds back to `want`; a NaN or an infinity becomes 0)."""
    if isnan(want) or isinf(want):
        return 0.0
    var moved = want + 4.0 * tol
    if moved == want:
        moved = bitcast[DType.float64](bitcast[DType.uint64](want) + UInt64(1))
    return moved


def _short(text: String) -> String:
    """A text for a refusal's words: at most 600 bytes of it (as the C runner prints `%.600s`)."""
    if text.byte_length() <= 600:
        return text.copy()
    # (cut at a character's first byte: a UTF-8 continuation byte is 10xxxxxx, so the words stay well formed)
    var cut = 600
    var bytes = text.as_bytes()
    while cut > 0 and (bytes[cut] & UInt8(0xC0)) == UInt8(0x80):  # small-loop(at most three continuation bytes)
        cut -= 1
    return String(text[byte=0:cut]) + "..."


def _field_text(f: ResultArray, whole: Bool) -> String:
    """A TEXT field's bytes as a text: up to its first NUL (`whole` False: the exact value the C runner compares), or
    all of them with each NUL read as a newline (`whole`: the text a `contains` expectation searches)."""
    var raw = List[UInt8](capacity=len(f.data) + 1)
    for b in range(len(f.data)):  # small-loop(one TEXT field's bytes)
        var c = f.data[b]
        if c == 0:
            if not whole:
                break
            c = UInt8(10)
        raw.append(c)
    return String(StringSlice(unsafe_from_utf8=Span(raw)))


def _field_f64(f: ResultArray) raises -> List[Float64]:
    """A field's elements as float64 in row-major order, as a caller reads them through mojolearn_result_get with dst
    dtype F64 (`result_copy`: a complex field as its (re, im) parts); a time field's int64 ticks widened, as
    capi/tests/function_smoke.c `read_output` widens a DATETIME_NS field's words. A field no float64 read takes (TEXT)
    is refused in the reader's words."""
    var n = f.count()
    if f.dtype == MEMBER_C64 or f.dtype == MEMBER_C128:
        n *= 2
    var out = List[Float64]()
    if n <= 0:
        return out^
    if f.dtype == MEMBER_DATETIME_NS or f.dtype == MEMBER_DATETIME or f.dtype == MEMBER_TIMEDELTA:
        if len(f.data) < 8 * n:
            raise Error("ValueError: " + _WORDS + "the time field '" + f.name + "' holds " + String(len(f.data))
                + " bytes for " + String(n) + " ticks")
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(f.data.unsafe_ptr()))
        for i in range(n):  # small-loop(one judged field's elements: a case states at most 4,096)
            out.append(words[unsafe_offset=i].cast[DType.float64]())
        _ = len(f.data)  # read through `words` above
        return out^
    out = List[Float64](length=n, fill=0.0)
    result_copy(f, Int(out.unsafe_ptr()), 8 * n, MEMBER_F64)
    return out^


def _same_value(got: Float64, want: Float64, tol: Float64) -> Bool:
    """The C runner's rule for one element (capi/tests/function_smoke.c `replay_case`)."""
    if isnan(want):
        return isnan(got)
    if tol == 0.0:
        return bitcast[DType.uint64](got) == bitcast[DType.uint64](want)
    if isinf(want):
        return got == want
    return abs(got - want) <= tol


def _member_check(lane: VerifyLane, e: Int, at: Int, f: ResultArray, got: List[Float64], label: String) raises:
    """Expectation `e`'s member-case check (VERIFY_EXPECT_FINITE / _RANGE / _ROWS_SUM / _IN_SET, and a function test's
    own _COLUMN_ZEROS and _EIGENVECTORS; its stated values from
    `expect_values[at]`) against `got`, field `f`'s elements as float64, by capi/tests/member_cases_run.h `mc_expect`'s
    rule (no selection, rtol 0: the generator carries no other). Refused in words naming the element. One pass over
    the field's elements; once per such expectation of a judged call."""
    var form = lane.expect_forms[e]
    var tol = lane.expect_tolerances[e]
    if (form & VERIFY_EXPECT_FINITE) != 0:
        for i in range(len(got)):  # small-loop(one judged field's elements: the fixture's dozen rows)
            if isnan(got[i]) or isinf(got[i]):
                raise Error(label + "[" + String(i) + "] is " + String(got[i]) + ", which is not finite")
    elif (form & VERIFY_EXPECT_RANGE) != 0:
        var lo = lane.expect_values[at]
        var hi = lane.expect_values[at + 1]
        for i in range(len(got)):  # small-loop(one judged field's elements)
            if not (got[i] >= lo and got[i] <= hi):
                raise Error(label + "[" + String(i) + "] is " + String(got[i]) + ", outside [" + String(lo) + ", "
                    + String(hi) + "]")
    elif (form & VERIFY_EXPECT_ROWS_SUM) != 0:
        var want = lane.expect_values[at]
        # (mc_expect: a rank-2 field's rows; any other field is one row)
        var rows = f.extent(0) if f.rank == 2 and len(got) == f.count() else 1
        var cols = len(got) // rows if rows > 0 and len(got) > 0 else 0
        for r in range(rows):  # small-loop(one judged field's rows)
            var total = Float64(0.0)
            for j in range(cols):  # small-loop(one row's elements)
                total += got[r * cols + j]
            if not (abs(total - want) <= tol):
                raise Error(label + " row " + String(r) + " sums to " + String(total) + ", its case states "
                    + String(want) + " (tolerance " + String(tol) + ")")
    elif (form & VERIFY_EXPECT_IN_SET) != 0:
        var n = lane.expect_counts[e]
        for i in range(len(got)):  # small-loop(one judged field's elements)
            var found = False
            for p in range(n):  # small-loop(the stated set: a few values)
                if _same_value(got[i], lane.expect_values[at + p], tol):
                    found = True
                    break
            if not found:
                raise Error(label + "[" + String(i) + "] is " + String(got[i]) + ", in none of the " + String(n)
                    + " values its case states")
    elif (form & VERIFY_EXPECT_COLUMN_ZEROS) != 0:
        if f.rank != 2 or len(got) != f.count():
            raise Error(label + " is no matrix, its case states the zeros of each column")
        var rows = f.extent(0)
        var cols = f.extent(1)
        for c in range(cols):  # small-loop(one judged field's columns)
            var zeros = 0
            for r in range(rows):  # small-loop(one column's elements)
                if got[r * cols + c] == 0.0:
                    zeros += 1
            if Float64(zeros) != lane.expect_values[at]:
                raise Error(label + " column " + String(c) + " holds " + String(zeros) + " zeros, its case states "
                    + String(lane.expect_values[at]))
    elif (form & VERIFY_EXPECT_EIGENVECTORS) != 0:
        _eigenvectors_check(lane, e, at, f, got, label)


def _eigenvectors_check(lane: VerifyLane, e: Int, at: Int, f: ResultArray, got: List[Float64], label: String) raises:
    """VERIFY_EXPECT_EIGENVECTORS (core/verify_types.mojo): A V = V diag(w) and V^H V = I, each word within the
    tolerance, for the w and A that the test states. Once per such expectation: n^3 sums of a test's small n."""
    var n = f.extent(0) if f.rank == 2 else 0
    if n == 0 or f.extent(1) != n:
        raise Error(label + " is no square matrix, its case states the matrix whose eigenvectors it holds")
    var parts = len(got) // (n * n)
    if lane.expect_counts[e] != n + parts * n * n:
        raise Error(label + " holds " + String(parts) + " parts of a number, its case states "
            + String(lane.expect_counts[e]) + " values for order " + String(n))
    var tol = lane.expect_tolerances[e]
    for j in range(n):  # small-loop(one judged field's columns)
        var w = lane.expect_values[at + j]
        for i in range(n):  # small-loop(one column's elements)
            var own = parts * (i * n + j)
            # word (i, j) of A V - V diag(w), and of V^H V - I
            var re = -w * got[own]
            var im = -w * got[own + 1] if parts == 2 else 0.0
            var gram_re = -1.0 if i == j else 0.0
            var gram_im = 0.0
            for k in range(n):  # small-loop(the inner sum)
                var a_at = at + n + parts * (i * n + k)
                var v_at = parts * (k * n + j)
                var u_at = parts * (k * n + i)
                re += lane.expect_values[a_at] * got[v_at]
                gram_re += got[u_at] * got[v_at]
                if parts == 2:
                    re -= lane.expect_values[a_at + 1] * got[v_at + 1]
                    im += lane.expect_values[a_at] * got[v_at + 1] + lane.expect_values[a_at + 1] * got[v_at]
                    gram_re += got[u_at + 1] * got[v_at + 1]
                    gram_im += got[u_at] * got[v_at + 1] - got[u_at + 1] * got[v_at]
            if not (abs(re) <= tol and abs(im) <= tol):
                raise Error(label + " column " + String(j) + " is no eigenvector for " + String(w) + ": A v - w v is ("
                    + String(re) + ", " + String(im) + ") at " + String(i) + " (tolerance " + String(tol) + ")")
            if not (abs(gram_re) <= tol and abs(gram_im) <= tol):
                raise Error(label + " columns " + String(i) + " and " + String(j) + " are not orthonormal: V^H V - I is ("
                    + String(gram_re) + ", " + String(gram_im) + ") (tolerance " + String(tol) + ")")


def _one_public(fields: List[ResultArray]) -> Int:
    """The index of a call's ONE public field (a name that does not start with '@' and is not a notice field), as a
    member case's expectation of "" reads it (capi/tests/member_cases_run.h `mc_read_quiet`: its one output); -1 when
    the call answers none or several. A scan of the call's few fields."""
    var found = -1
    for q in range(len(fields)):  # small-loop(the RESULT's fields: a handful)
        var bytes = fields[q].name.as_bytes()
        if len(bytes) == 0 or bytes[0] == UInt8(64):  # '@': a form field
            continue
        if fields[q].name == RESULT_NOTICES or fields[q].name == RESULT_NOTICE_CATEGORIES:
            continue
        if found >= 0:
            return -1
        found = q
    return found


def _leading_check(lane: VerifyLane, e: Int, at: Int, fields: List[ResultArray]) raises -> Bool:
    """THE OLD ORACLE's form (VERIFY_EXPECT_LEADING, name ""; lane core-verify-commands): the first numeric field of
    `fields`, the digested call's RESULT or its value word (float32, float64, float16, int32 or int64; row-major), its
    leading values equal to the stated ones or within the tolerance (an infinity only itself; a NaN answer only a
    stated "nan"); a call that answers one field of booleans is read as its 1 and 0, one of uint32 words as those. Refused in words naming the first
    that differs; False when `fields` holds no such field."""
    var n = lane.expect_counts[e]
    var tol = lane.expect_tolerances[e]
    for k in range(len(fields)):  # small-loop(the RESULT's fields: a handful)
        var dtype = fields[k].dtype
        var width = 4 if dtype == MEMBER_F32 or dtype == MEMBER_I32 else (8 if dtype == MEMBER_F64
                                                                          or dtype == MEMBER_I64 else (
            2 if dtype == MEMBER_F16 else 0))  # (lane w719: a float16 model's probabilities are numbers too)
        if (dtype == MEMBER_BOOL or dtype == MEMBER_U8) and _one_public(fields) == k:
            width = 1  # (lane w771) BernoulliRBM.gibbs answers booleans alone: read as 1 and 0
        elif dtype == MEMBER_U32 and _one_public(fields) == k:
            width = 4  # (lane w1266) odr.make_model answers its uint32 words alone: the first are its numbers
        if width == 0:
            continue
        var count = len(fields[k].data) // width
        if count < n:
            raise Error("ValueError: " + _WORDS + lane.name + ": its answer '" + fields[k].name + "' holds "
                + String(count) + " values, the oracle states " + String(n))
        var p = Int(fields[k].data.unsafe_ptr())
        for i in range(n):  # small-loop(the oracle's values: a few)
            var got = Float64(0.0)
            if dtype == MEMBER_F32:
                got = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=p)[unsafe_offset=i].cast[DType.float64]()
            elif dtype == MEMBER_F64:
                got = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=p)[unsafe_offset=i]
            elif dtype == MEMBER_F16:
                var half = UInt16(fields[k].data[2 * i]) | (UInt16(fields[k].data[2 * i + 1]) << 8)
                got = bitcast[DType.float16](half).cast[DType.float64]()
            elif dtype == MEMBER_I32:
                got = Float64(Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=p)[unsafe_offset=i]))
            elif dtype == MEMBER_U32:
                got = Float64(Int(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=p)[unsafe_offset=i]))
            elif width == 1:
                got = Float64(Int(fields[k].data[i]))
            else:
                got = Float64(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p)[unsafe_offset=i]))
            var want = lane.expect_values[at + i]
            if lane.tamper_answer and e == 0 and i == 0:
                want = _moved(want, tol)
            # lane verify-in-core round 3 (sub-lane P3; sub-lane C3's ask): an oracle may state -inf / inf (an exact
            # match: inf - inf is NaN), and a NaN answer never passes (NaN > atol was False: it passed)
            # lane w601a: a NaN expectation (the lane's "nan", written as its word) passes only against a NaN answer
            var nan_ok = isnan(want) and isnan(got)
            if not nan_ok and got != want and not (abs(got - want) <= tol):
                raise Error("ValueError: " + _WORDS + lane.name + ": its answer '" + fields[k].name + "'[" + String(i)
                    + "] is " + String(got) + ", the oracle says " + String(want) + " (atol " + String(tol) + ")")
        _ = len(fields[k].data)  # read through `p` above
        return True
    return False


def _text_in_check(stated: String, f: ResultArray, label: String) raises:
    """VERIFY_EXPECT_TEXT_IN (core/verify_types.mojo): field `f` is a TEXT equal to one of the texts `stated` joins by
    '|', or starting with one that ends in '*'. The answer tamper moves such an entry by its name (`_answer_check`).
    Once per such expectation of a judged call."""
    if f.dtype != RESULT_DTYPE_TEXT:
        raise Error(label + " has dtype " + String(f.dtype) + ", its case states a TEXT field")
    var got = _field_text(f, False)
    var parts = stated.split("|")
    for k in range(len(parts)):  # small-loop(the stated set: a few texts)
        var item = String(parts[k])
        if item.endswith("*"):
            if got.startswith(String(item[byte = 0 : item.byte_length() - 1])):
                return
        elif got == item:
            return
    raise Error(label + " is the text '" + _short(got) + "', none of the texts its case states: " + _short(stated))


def _scratch_file(path: String) raises -> List[UInt8]:
    """The bytes of the scratch file `path` ("{verify_dir}/<file>") names. Once per expectation about a file."""
    var bytes = List[UInt8]()
    with open(verify_scratch_text(path), "r") as fh:
        bytes = fh.read_bytes()
    return bytes^


def _own_sha256_check(label: String) raises:
    """Before a file's SHA-256 is held against the one a call answered (VERIFY_EXPECT_FILE_SHA256): the two are of one body
    (core/sha256.mojo), so one that is wrong would agree with itself. FIPS 180-4's published digests judge it first: one
    block, two blocks by the padding, and a million bytes, 15,625 whole blocks. A few milliseconds, once per such entry."""
    var said: List[String] = [
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
    ]
    var found = List[String]()
    found.append(sha256_hex_text(String("abc")))
    found.append(sha256_hex_text(String("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")))
    found.append(sha256_hex(List[UInt8](length=1000000, fill=UInt8(97))))
    for k in range(3):  # small-loop(the three published messages)
        if found[k] != said[k]:
            raise Error(label + " cannot be judged: this library's SHA-256 of FIPS 180-4's message " + String(k + 1) + " is "
                + found[k] + ", published " + said[k])


def _file_check(lane: VerifyLane, e: Int) raises:
    """VERIFY_EXPECT_FILE (core/verify_types.mojo): the scratch file expectation `e` names holds its text, exactly
    (VERIFY_EXPECT_TEXT) or somewhere (_CONTAINS); judged with the call that wrote it, while the file is there. Under the
    answer tamper a first expectation's text gains one byte no such text holds."""
    var label = String("ValueError: ") + _WORDS + lane.name + ": the file '" + lane.expect_names[e] + "'"
    # (the reader of a "{verify_bytes}/<file>" value, given the name after "{verify_dir}/")
    var got = verify_scratch_bytes_text(lane.expect_names[e].replace(String(VERIFY_DIR_MARK) + "/", VERIFY_BYTES_MARK))
    var want = lane.expect_texts[e].copy()
    if lane.tamper_answer and e == 0:
        want += chr(1)
    if (lane.expect_forms[e] & VERIFY_EXPECT_TEXT) != 0:
        if got != want:
            raise Error(label + " holds '" + _short(got) + "', its case states '" + _short(want) + "'")
    elif got.find(want) < 0:
        raise Error(label + " lacks the text '" + _short(want) + "': '" + _short(got) + "'")


def _relation_field(lane: VerifyLane, fields: List[ResultArray], name: String) raises -> Int:
    """The index in `fields` of the output a relation names ("": the call's one public field), refused in words when the
    call answers none of that name."""
    var found = -1
    if name.byte_length() == 0:
        found = _one_public(fields)
    for q in range(len(fields)):  # small-loop(the RESULT's fields: a handful)
        if found < 0 and name.byte_length() > 0 and fields[q].name == name:
            found = q
    if found < 0:
        raise Error("ValueError: " + _WORDS + lane.name + ": its call answers no output named '" + name
            + "' (or no one output for ''), of which it states a relation")
    return found


def _relation_statistic(word: String, f: ResultArray, got: List[Float64], label: String) raises -> Float64:
    """The statistic a "within" relation bounds, of field `f`'s elements `got`: their sum, their mean, the least or the
    greatest of them, or Kendall's tau-a of a matrix's first two columns (the concordant pairs of rows less the discordant
    ones, over all pairs). A NaN among them has none: it would only leave its pairs out of the last three."""
    for i in range(len(got)):  # small-loop(one judged field's elements)
        if isnan(got[i]):
            raise Error(label + "[" + String(i) + "] is no number: it has no " + word)
    if word == "kendall":
        var rows = f.extent(0) if f.rank == 2 and len(got) == f.count() else 0
        var cols = f.extent(1) if rows > 0 else 0
        if rows < 2 or cols < 2:
            raise Error(label + " is no matrix of two rows and two columns, whose rank correlation its case states")
        var score = 0
        for i in range(rows):  # small-loop(a test's few hundred drawn rows)
            for j in range(i + 1, rows):  # small-loop(the pairs of them)
                var a = got[i * cols] - got[j * cols]
                var b = got[i * cols + 1] - got[j * cols + 1]
                if (a > 0.0 and b > 0.0) or (a < 0.0 and b < 0.0):
                    score += 1
                elif (a > 0.0 and b < 0.0) or (a < 0.0 and b > 0.0):
                    score -= 1
        return Float64(score) / Float64(rows * (rows - 1) // 2)
    if len(got) == 0 or (word != "sum" and word != "mean" and word != "min" and word != "max"):
        raise Error(label + " has no " + word + " to compare with its case's")
    if word == "min" or word == "max":
        var most = got[0]
        for i in range(1, len(got)):  # small-loop(one judged field's elements)
            most = min(most, got[i]) if word == "min" else max(most, got[i])
        return most
    var total = Float64(0.0)
    for i in range(len(got)):  # small-loop(one judged field's elements)
        total += got[i]
    return total if word == "sum" else total / Float64(len(got))


def _relation_check(lane: VerifyLane, e: Int, at: Int, fields: List[ResultArray]) raises:
    """VERIFY_EXPECT_RELATION (core/verify_types.mojo; the words: tools/ops/verify_relations.py): expectation `e`, its
    numbers from `expect_values[at]`, against the call's outputs `fields`, exactly: refused in words naming the first
    value that breaks it. Under the answer tamper a first expectation of this form is moved by its output's name. Once
    per such expectation of a judged call, over a test's small answers."""
    var parts = lane.expect_texts[e].split("|")
    var word = String(parts[0])
    var name = lane.expect_names[e].copy()
    if lane.tamper_answer and e == 0:
        name += chr(1)  # a byte no output name holds
    var own = _relation_field(lane, fields, name)
    var got = _field_f64(fields[own])
    var label = String("ValueError: ") + _WORDS + lane.name + ": its answer '" + fields[own].name + "'"
    var n = lane.expect_counts[e]
    var tol = lane.expect_tolerances[e]
    if word == "disjoint":
        for k in range(1, len(parts)):  # small-loop(the outputs it names: a few)
            var other = _field_f64(fields[_relation_field(lane, fields, String(parts[k]))])
            if len(got) == 0 or len(other) == 0:
                raise Error(label + " or '" + String(parts[k]) + "' is empty, its case states two sides")
            for i in range(len(got)):  # small-loop(one judged field's elements)
                for j in range(len(other)):  # small-loop(the other field's)
                    if got[i] == other[j]:
                        raise Error(label + " shares " + String(got[i]) + " with '" + String(parts[k])
                            + "', its case states them disjoint")
    elif word == "union-is" or word == "permutation-of":
        for k in range(1, len(parts)):  # small-loop(the outputs it names: a few)
            var other = _field_f64(fields[_relation_field(lane, fields, String(parts[k]))])
            for j in range(len(other)):  # small-loop(the other field's elements)
                got.append(other[j])
        if len(got) != n:
            raise Error(label + (" with the outputs beside it" if len(parts) > 1 else "") + " holds " + String(len(got))
                + " values, its case states " + String(n))
        var taken = List[Bool](length=n, fill=False)
        for i in range(n):  # small-loop(the values: a test's few rows)
            var found = False
            for p in range(n):  # small-loop(the stated ones)
                if not taken[p] and got[i] == lane.expect_values[at + p]:
                    taken[p] = True
                    found = True
                    break
            if not found:
                raise Error(label + (" with the outputs beside it" if len(parts) > 1 else "") + " holds " + String(got[i])
                    + ", which its case does not state, or not as often")
    elif word == "size-is":
        if Float64(len(got)) != lane.expect_values[at]:
            raise Error(label + " holds " + String(len(got)) + " values, its case states "
                + String(lane.expect_values[at]))
    elif word == "count-in":
        var held = 0
        for i in range(len(got)):  # small-loop(one judged field's elements)
            for p in range(1, n):  # small-loop(the stated set: a few values)
                if got[i] == lane.expect_values[at + p]:
                    held += 1
                    break
        if Float64(held) != lane.expect_values[at]:
            raise Error(label + " holds " + String(held) + " of the stated values, its case states "
                + String(lane.expect_values[at]))
    elif word == "sorted":
        if len(got) < 2:
            raise Error(label + " holds fewer than two values, its case states their order")
        for i in range(1, len(got)):  # small-loop(one judged field's elements)
            if not (got[i - 1] <= got[i]):
                raise Error(label + "[" + String(i) + "] is " + String(got[i]) + ", below " + String(got[i - 1])
                    + " before it")
    elif word == "whole-groups":
        var inside = List[Bool](length=n, fill=False)
        for i in range(len(got)):  # small-loop(the rows of one side)
            var row = Int(got[i]) if got[i] >= 0.0 and got[i] < Float64(n) else -1
            if row < 0 or Float64(row) != got[i]:
                raise Error(label + "[" + String(i) + "] is " + String(got[i]) + ", no row of the " + String(n) + " grouped")
            if inside[row]:
                raise Error(label + " holds row " + String(row) + " twice")
            inside[row] = True
        if len(got) == 0 or len(got) == n:
            # (every group is whole in a side of nothing and in one of everything)
            raise Error(label + " holds " + String(len(got)) + " of the " + String(n) + " rows, its case states one side")
        for i in range(n):  # small-loop(the rows)
            for j in range(i + 1, n):  # small-loop(the pairs of them)
                if lane.expect_values[at + i] == lane.expect_values[at + j] and inside[i] != inside[j]:
                    raise Error(label + " parts the group " + String(lane.expect_values[at + i]) + ": it holds one of rows "
                        + String(i) + " and " + String(j))
    elif word == "within":
        var of = String(parts[1])
        var held = _relation_statistic(of, fields[own], got, label)
        if not (held >= lane.expect_values[at] and held <= lane.expect_values[at + 1]):
            raise Error(label + ": its " + of + " is " + String(held) + ", outside [" + String(lane.expect_values[at])
                + ", " + String(lane.expect_values[at + 1]) + "]")
    elif word == "gram":
        var rows = fields[own].extent(0) if fields[own].rank == 2 and len(got) == fields[own].count() else 0
        if rows == 0 or rows * rows != n:
            raise Error(label + " is no matrix of the rows whose products its case states")
        var cols = fields[own].extent(1)
        if cols != _digits_int(String(parts[1])):  # (a column of zeros more changes no product)
            raise Error(label + " has " + String(cols) + " columns, its case states " + String(parts[1]))
        for i in range(rows):  # small-loop(one judged field's rows)
            for j in range(rows):  # small-loop(the pairs of them)
                var total = Float64(0.0)
                for k in range(cols):  # small-loop(one row's elements)
                    total += got[i * cols + k] * got[j * cols + k]
                if not (abs(total - lane.expect_values[at + i * rows + j]) <= tol):
                    raise Error(label + ": the product of rows " + String(i) + " and " + String(j) + " is " + String(total)
                        + ", its case states " + String(lane.expect_values[at + i * rows + j]) + " (tolerance "
                        + String(tol) + ")")
    elif word == "partition":
        if len(got) != n:
            raise Error(label + " holds " + String(len(got)) + " values, its case states " + String(n))
        for i in range(n):  # small-loop(the labels: a test's few rows)
            if isnan(got[i]):
                raise Error(label + "[" + String(i) + "] is no label")
            for j in range(i + 1, n):  # small-loop(the pairs of them)
                if (got[i] == got[j]) != (lane.expect_values[at + i] == lane.expect_values[at + j]):
                    raise Error(label + " has " + String(got[i]) + " and " + String(got[j]) + " at " + String(i) + " and "
                        + String(j) + ", which its case states " + ("in one group" if got[i] != got[j] else "apart"))
    elif word == "column-signs":
        var cols = fields[own].extent(1) if fields[own].rank == 2 and len(got) == fields[own].count() else 1
        if len(got) != n or cols == 0:
            raise Error(label + " holds " + String(len(got)) + " values, its case states " + String(n))
        if cols != _digits_int(String(parts[1])):
            raise Error(label + " has " + String(cols) + " columns, its case states " + String(parts[1]))
        for c in range(cols):  # small-loop(one judged field's columns)
            # the column's sign: the one its largest stated value fixes
            var most = Float64(0.0)
            var sign = Float64(1.0)
            for r in range(n // cols):  # small-loop(one column's elements)
                var want = lane.expect_values[at + r * cols + c]
                if abs(want) > most:
                    most = abs(want)
                    sign = Float64(1.0) if want * got[r * cols + c] >= 0.0 else Float64(-1.0)
            for r in range(n // cols):  # small-loop(one column's elements)
                var want = lane.expect_values[at + r * cols + c]
                if not (abs(sign * got[r * cols + c] - want) <= tol):
                    raise Error(label + " column " + String(c) + " is " + String(got[r * cols + c]) + " at " + String(r)
                        + ", its case states " + String(want) + " up to the column's sign (tolerance " + String(tol) + ")")
    else:
        raise Error(label + ": no relation '" + word + "'")


def _expectation_check(lane: VerifyLane, e: Int, at: Int, at_extent: Int, f: ResultArray, scalar: Bool) raises:
    """Expectation `e` of `lane` (its values from `expect_values[at]`, its extents from `expect_extents[at_extent]`)
    against output field `f` (`scalar`: a visible scalar of the call, read as float64), by the C runner's rule (section
    note above), refused in words naming the output, the element, both values and the tolerance. Under the answer
    tamper the first expectation's first stated part is moved (`_moved`; a text by one byte, a dtype or an extent to
    another), so it fails."""
    var form = lane.expect_forms[e]
    var move = lane.tamper_answer and e == 0
    var label = String("ValueError: ") + _WORDS + lane.name + ": its answer '" + f.name + "'"
    if (form & VERIFY_EXPECT_DTYPE) != 0 and not scalar:
        var want_dtype = lane.expect_dtypes[e]
        if move:
            want_dtype += 64  # no dtype word
            move = False
        if f.dtype != want_dtype:
            raise Error(label + " has dtype " + String(f.dtype) + ", its case states " + String(want_dtype))
    if (form & VERIFY_EXPECT_SHAPE) != 0:
        var want_rank = lane.expect_ranks[e]
        var moved_extent = False
        if move:
            # the first stated extent moved by one; with none stated (rank 0, or every extent any) a rank this field
            # does not have (the extents below are then never read)
            if want_rank > 0 and lane.expect_extents[at_extent] >= 0:
                moved_extent = True
            else:
                want_rank += 1
            move = False
        if f.rank != want_rank:
            raise Error(label + " has rank " + String(f.rank) + ", its case states " + String(want_rank))
        for a in range(want_rank):  # small-loop(the field's axes: at most 8)
            var want_extent = lane.expect_extents[at_extent + a]
            if moved_extent and a == 0:
                want_extent += 1
            # (an extent stated -1 is any extent: the member cases' "shape_any", capi/tests/member_cases_run.h)
            if want_extent >= 0 and f.extent(a) != want_extent:
                raise Error(label + " has extent " + String(f.extent(a)) + " on axis " + String(a)
                    + ", its case states " + String(want_extent))
    if (form & (VERIFY_EXPECT_TEXT | VERIFY_EXPECT_CONTAINS)) != 0:
        if f.dtype != RESULT_DTYPE_TEXT:
            raise Error(label + " has dtype " + String(f.dtype) + ", its case states a TEXT field")
        var want_text = lane.expect_texts[e].copy()
        if move:
            want_text += chr(1)  # a byte no answer text holds
        if (form & VERIFY_EXPECT_TEXT) != 0:
            var got_text = _field_text(f, False)
            if got_text != want_text:
                raise Error(label + " is the text '" + _short(got_text) + "', its case states '" + _short(want_text)
                    + "'")
        elif _field_text(f, True).find(want_text) < 0:
            raise Error(label + " lacks the text '" + _short(want_text) + "': '" + _short(_field_text(f, True)) + "'")
        return
    if (form & VERIFY_EXPECT_TEXT_IN) != 0:
        _text_in_check(lane.expect_texts[e], f, label)
        return
    if (form & VERIFY_EXPECT_FILE_SHA256) != 0:
        # lane w1035: the digest the call answers is the file's, read as it stands on the disk. The answer tamper moves
        # such an entry by its name (`_answer_check`)
        if f.dtype != RESULT_DTYPE_TEXT:
            raise Error(label + " has dtype " + String(f.dtype) + ", its case states a TEXT field")
        _own_sha256_check(label)
        var of_file = sha256_hex(_scratch_file(lane.expect_texts[e]))
        if _field_text(f, False) != of_file:
            raise Error(label + " is the text '" + _short(_field_text(f, False)) + "', the SHA-256 of the file it wrote is "
                + of_file)
        return
    var checks = (VERIFY_EXPECT_FINITE | VERIFY_EXPECT_RANGE | VERIFY_EXPECT_ROWS_SUM | VERIFY_EXPECT_IN_SET
                  | VERIFY_EXPECT_COLUMN_ZEROS | VERIFY_EXPECT_EIGENVECTORS)
    if (form & (VERIFY_EXPECT_VALUES | checks)) == 0:
        return  # (a dtype, a shape, or "answered": the field exists by name)
    var n = lane.expect_counts[e]
    var tol = lane.expect_tolerances[e]
    var got = _field_f64(f)
    if (form & VERIFY_EXPECT_VALUES) == 0:
        _member_check(lane, e, at, f, got, label)
        return
    var want_count = n
    if move and n == 0:
        want_count = 1  # an empty output stated: moved to one element
        move = False
    if len(got) != want_count:
        raise Error(label + " holds " + String(len(got)) + " elements, its case states " + String(want_count))
    for i in range(n):  # small-loop(the stated values of one output: a case states at most 4,096)
        var want = lane.expect_values[at + i]
        if move and i == 0:
            want = _moved(want, tol)
        if not _same_value(got[i], want, tol):
            raise Error(label + "[" + String(i) + "] is " + String(got[i]) + ", its case states " + String(want)
                + " (tolerance " + String(tol) + (String(": the same float64 bits)") if tol == 0.0 else String(")")))


def _entry_call(lane: VerifyLane, e: Int) -> Int:
    """The call entry `e` of `lane` judges (VerifyLane.expect_calls): -1 the lane's one judged call (every entry of a
    lane whose list is empty), k call k of a multi-call lane."""
    if e < len(lane.expect_calls):
        return lane.expect_calls[e]
    return -1


def _has_call_entries(lane: VerifyLane, call: Int) -> Bool:
    """Whether some entry of `lane` judges call `call` (a scan of the lane's few entries; empty list: none for k >= 0)."""
    for e in range(len(lane.expect_calls)):  # small-loop(the lane's expectations: a few)
        if lane.expect_calls[e] == call:
            return True
    return False


@always_inline
def _entry_here(form: Int) -> Bool:
    """Whether an expectation of form `form` is this library's to judge (audit w749a; core/verify_types.mojo
    VERIFY_EXPECT_ON_CPU / _ON_GPU): an entry of the other column is skipped. The column is the library's own
    compile-time word; an entry of both columns (neither bit) is always judged. Lane w930a: an Apple GPU library passes
    over the entries of every library but it (_OFF_METAL), and each other library over Apple's (_ON_METAL)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return (form & (VERIFY_EXPECT_ON_GPU | VERIFY_EXPECT_ON_METAL)) == 0
    elif MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        return (form & (VERIFY_EXPECT_ON_CPU | VERIFY_EXPECT_OFF_METAL)) == 0
    else:
        return (form & (VERIFY_EXPECT_ON_CPU | VERIFY_EXPECT_ON_METAL)) == 0


def _answer_check(lane: VerifyLane, scalars: List[ResultArray], fields: List[ResultArray], call: Int = -1) raises:
    """Every expectation of `lane` against one call's outputs: its visible scalars (`scalars`, rank-0 float64 fields
    by name: `_function_c`) and its RESULT's fields (`fields`), each by name (the old oracle's "": the first numeric
    field of `fields`, else the value word in `scalars`: `_leading_check`). The first that does not hold is raised in its words; a name the call does
    not answer is raised too. A member case's "" (a joined estimator lane: VERIFY_EXPECT_LEADING not set) is the
    call's one public field (`_one_public`). Under the answer tamper, a first expectation that states no value, text,
    dtype or shape (finite, range, rows_sum, in_set, answered) is moved by its NAME (one byte no output name holds), so
    the lane reads WRONG; a first absence is flipped (`_absent_check`). `call`: only the entries that judge that call
    (`_entry_call`: -1 the lane's one judged call, k call k of a multi-call lane). One pass over a few stated values per
    judged call."""
    var at = 0
    var at_extent = 0
    var stated = (VERIFY_EXPECT_VALUES | VERIFY_EXPECT_TEXT | VERIFY_EXPECT_CONTAINS | VERIFY_EXPECT_DTYPE
                  | VERIFY_EXPECT_SHAPE)
    for e in range(len(lane.expect_names)):  # small-loop(the lane's expectations: a few)
        var form = lane.expect_forms[e]
        if _entry_call(lane, e) != call:
            pass  # another call's entry: its values and extents are skipped below
        elif not _entry_here(form):
            pass  # (audit w749a) the other column's entry: skipped the same way
        elif (form & VERIFY_EXPECT_LEADING) != 0:
            # the RESULT's first numeric field; a call whose RESULT holds none answers its value word (`_value_scalars`:
            # Sequential.evaluate's loss, Session.equal's 1.0 / 0.0), the word its digest reads (`_call_part`). Lane w721
            # (run r23): the word was handed here and not read, so 26 tests were WRONG "no numeric field"
            if not _leading_check(lane, e, at, fields) and not _leading_check(lane, e, at, scalars):
                raise Error("ValueError: " + _WORDS + lane.name + ": its answer has no numeric field for the oracle")
        elif (form & VERIFY_EXPECT_ABSENT) != 0:
            _absent_check(lane, e, scalars, fields)
        elif (form & VERIFY_EXPECT_RELATION) != 0:
            _relation_check(lane, e, at, fields)
        elif (form & VERIFY_EXPECT_FILE) != 0:
            _file_check(lane, e)
        else:
            var name = lane.expect_names[e].copy()
            if lane.tamper_answer and e == 0 and (form & stated) == 0:
                name += chr(1)
            var found = False
            if name.byte_length() == 0:
                var one = _one_public(fields)
                if one >= 0:
                    _expectation_check(lane, e, at, at_extent, fields[one], False)
                    found = True
            for q in range(len(scalars) if not found else 0):  # small-loop(the call's visible scalars: a few)
                if scalars[q].name == name:
                    _expectation_check(lane, e, at, at_extent, scalars[q], True)
                    found = True
                    break
            if not found:
                for q in range(len(fields)):  # small-loop(the RESULT's fields: a handful)
                    if name.byte_length() > 0 and fields[q].name == name and name != _PRESENT_FIELD:
                        _expectation_check(lane, e, at, at_extent, fields[q], False)
                        found = True
                        break
            if not found:
                raise Error("ValueError: " + _WORDS + lane.name + ": its call answers no output named '" + name
                    + "' (or no one output for ''), which its case states")
        at += lane.expect_counts[e]
        if lane.expect_ranks[e] > 0:
            at_extent += lane.expect_ranks[e]


def _absent_check(lane: VerifyLane, e: Int, scalars: List[ResultArray], fields: List[ResultArray]) raises:
    """Expectation `e` of the VERIFY_EXPECT_ABSENT form: the call answers no output of its name, neither a visible
    scalar (`scalars` holds only the ones its "@present" field marks present: `_function_c`) nor a RESULT field. Under
    the answer tamper a first absence is flipped (the moved entry states the output present), so a right answer reads
    wrong. Reads names only: no field's bytes. A scan of the call's few outputs, once per such expectation."""
    var name = lane.expect_names[e].copy()
    var answered = False
    for q in range(len(scalars)):  # small-loop(the call's visible scalars: a few)
        if scalars[q].name == name:
            answered = True
    for q in range(len(fields)):  # small-loop(the RESULT's fields: a handful)
        if fields[q].name == name and name != _PRESENT_FIELD:
            answered = True
    var flipped = lane.tamper_answer and e == 0
    if answered and not flipped:
        raise Error("ValueError: " + _WORDS + lane.name + ": its call answers '" + name
            + "', which its schema leaves out for the settings it passes")
    if flipped and not answered:
        raise Error("ValueError: " + _WORDS + lane.name + ": its call answers no output named '" + name
            + "', which the moved expectation states present")


def _attributes_judge(lane: VerifyLane, handle: Int, mut judged: VerifyJudged):
    """THE FITTED ATTRIBUTES of a fit-only lane (its digest is the fitted state; 2026-12-15): each entry of
    VERIFY_CALL_ATTRIBUTES names an attribute the schema declares; its run-time shape is read through
    mojolearn_estimator_attribute_shape_n (core/verify_c.mojo `verify_c_attribute_shape`: the export view the digest's
    walk already read, no download of its own) and judged as a field of that rank and those extents holding no bytes
    (`_answer_check`: its rank and extents only; the schema's dtype and finiteness need the elements, which only the
    digest's own walk reads, core/member_digest.mojo `_attributes`, and it hands none back). One shape read per such
    entry, after the fit and its digest. Never raises: an attribute the state does not hold is a WRONG answer in the refusal's words.

    THE ATTRIBUTES' VALUES (audit w530-t16a): an attribute whose values (or dtype) the lane states (a verify lane's
    "expect_attributes", hand-worked answers on a fixture: tools/ops/gen_verify_table.py `_attribute_expects`) is read
    whole through mojolearn_estimator_attribute (core/verify_c.mojo `verify_c_attribute_values`: its bytes and dtype),
    and its field then holds them, so `_answer_check` judges every stated element by the C runner's rule. One field per
    attribute name (the schema's shape entry and the lane's values entry of the same attribute read the same field);
    one copy per such attribute, never on a fit or a call. An entry that states phrases ("contains") reads the attribute's
    TEXT (`verify_c_attribute_text`)."""
    try:
        var cls = member_state_find(handle)[].record.name.copy()
        var fields = List[ResultArray]()
        for e in range(len(lane.expect_names)):  # small-loop(the lane's expectations: the class's few attributes)
            if _entry_call(lane, e) != VERIFY_CALL_ATTRIBUTES or not _entry_here(lane.expect_forms[e]):
                continue  # (audit w749a: the other column's entry reads nothing)
            var seen = False
            for q in range(len(fields)):  # small-loop(the fields read so far: a few attributes)
                if fields[q].name == lane.expect_names[e]:
                    seen = True
            if seen:
                continue
            if lane.expect_names[e] == RESULT_NOTICES:
                # audit w749a: THE STATE'S NOTICES as the attribute "notices" (the name a function's RESULT gives its
                # own): the warnings the last fit left, read through mojolearn_estimator_notice as a caller reads
                # them (core/verify_c.mojo `verify_c_notices`), one TEXT field, a newline after each. A state with no
                # notice has no such field, so an entry that states the notice absent holds and one that states a
                # phrase of it is WRONG. With "column" it is how a test reads where a part ran (core/host_ran.mojo:
                # a GPU library that computed a data-sized part on the CPU says so; the CPU library says nothing).
                # One read per test that names it, after the fit.
                var texts = List[String]()
                var categories = List[Int]()
                verify_c_notices(member_state_find(handle)[].family, handle, texts, categories)
                if len(texts) > 0:
                    var joined = List[UInt8]()
                    for i in range(len(texts)):  # small-loop(one fit's warnings: a handful)
                        var raw = texts[i].as_bytes()
                        for b in range(len(raw)):  # small-loop(one warning's text)
                            joined.append(raw[b])
                        joined.append(UInt8(10))
                    var one_text = List[Int](length=1, fill=len(joined))
                    fields.append(result_shaped(String(RESULT_NOTICES), RESULT_DTYPE_TEXT, one_text, joined^))
                _ = len(categories)
                continue
            var dot = lane.expect_names[e].find(".")
            if dot > 0:
                # lane w695b, AN ITEM OF A CONTAINER ATTRIBUTE ("<attribute>.<item>", tools/ops/gen_member_schema.py
                # `_expect_attributes`): the attribute as a caller reads a container, its PRESENTED RESULT
                # (mojolearn_estimator_present, core/member_container_result.mojo: one field an item, named by its
                # key, its CSR part (connectivities_.indptr) or its index), and that item's field judged under the
                # dotted name (a tree's tree_.value, a list attribute's item "0"). One present and one field copy per
                # stated item, after the fit
                var attribute = String(lane.expect_names[e][byte=0:dot])
                var item = String(lane.expect_names[e][byte=dot + 1:lane.expect_names[e].byte_length()])
                var shown = verify_c_present(handle, attribute)
                var found = False
                try:
                    var kept = result_at(shown)
                    for q in range(len(kept[].arrays)):  # small-loop(the container's items: a handful)
                        if kept[].arrays[q].name == item:
                            var taken = kept[].arrays[q].copy()
                            taken.name = lane.expect_names[e].copy()
                            fields.append(taken^)
                            found = True
                            break
                finally:
                    verify_c_result_free(shown)
                if not found:
                    raise Error("AttributeError: '" + cls + "' attribute " + attribute + " presents no item '" + item
                        + "'")
                continue
            if (lane.expect_forms[e] & VERIFY_EXPECT_ABSENT) != 0:
                # lane w876: AN ATTRIBUTE THIS FIT DOES NOT HAVE (scikit-learn's coef_path_ of Lars(fit_path=False)):
                # its read answers an AttributeError, so no field of its name, which `_absent_check` wants; one it
                # answers is a field. One shape read per such entry, after the fit
                try:
                    _ = len(verify_c_attribute_shape(cls, handle, lane.expect_names[e]))
                    fields.append(result_shaped(lane.expect_names[e].copy(), -1, List[Int](), List[UInt8]()))
                except refused:
                    if String(refused).find("AttributeError") < 0:
                        raise Error(String(refused))
                continue
            if _attribute_is_result(handle, lane.expect_names[e]):
                # lane w1373: a search's best_score_ stated by its own name: the RESULT's field of that name
                var held = _result_attribute_fields(handle, lane.expect_names[e])
                for q in range(len(held)):  # small-loop(the attribute's fields: one, or a handful)
                    if held[q].name == lane.expect_names[e]:
                        fields.append(held[q].copy())
                continue
            var elements = False
            var worded = False
            for k in range(e, len(lane.expect_names)):  # small-loop(the lane's expectations: a few)
                if _entry_call(lane, k) == VERIFY_CALL_ATTRIBUTES and lane.expect_names[k] == lane.expect_names[e]:
                    if (lane.expect_forms[k] & (VERIFY_EXPECT_TEXT | VERIFY_EXPECT_CONTAINS)) != 0:
                        worded = True
                    elif (lane.expect_forms[k] & (VERIFY_EXPECT_VALUES | VERIFY_EXPECT_DTYPE)) != 0:
                        elements = True
            var shape = verify_c_attribute_shape(cls, handle, lane.expect_names[e])
            var extents = List[Int](capacity=max(len(shape) - 1, 1))
            for a in range(1, len(shape)):  # small-loop(the attribute's axes: at most 8)
                extents.append(shape[a])
            var dtype = -1
            var data = List[UInt8]()
            if worded:
                # (lane w732) a TEXT attribute whose phrases the lane states (a boosting model's model_): its first
                # value, read as a caller reads it
                var text = verify_c_attribute_text(cls, handle, lane.expect_names[e])
                var raw = text.as_bytes()
                data = List[UInt8](capacity=len(raw) + 1)
                for b in range(len(raw)):  # small-loop(one attribute's text, once per lane that states a phrase)
                    data.append(raw[b])
                _ = text.byte_length()  # read through `raw` above
                dtype = RESULT_DTYPE_TEXT
            elif elements:
                dtype = verify_c_attribute_values(cls, handle, lane.expect_names[e], data)
            fields.append(result_shaped(lane.expect_names[e].copy(), dtype, extents, data^))
        _judge(lane, List[ResultArray](), fields, judged, VERIFY_CALL_ATTRIBUTES)
    except error:
        judged.wrong(String("ValueError: ") + _WORDS + lane.name + ": its fitted attributes: " + String(error))


def _judge(lane: VerifyLane, scalars: List[ResultArray], fields: List[ResultArray], mut judged: VerifyJudged,
           call: Int = -1):
    """`_answer_check` of one call into `judged` (CORRECT, or WRONG with the first failing expectation's words; a
    WRONG stays WRONG, so a multi-call lane is WRONG when any call is). `call`: the entries of that call only
    (`_entry_call`). Never raises: a wrong answer is reported beside the digest, never in its place."""
    try:
        _answer_check(lane, scalars, fields, call)
        judged.correct()
    except error:
        judged.wrong(String(error))


def _judge_result(lane: VerifyLane, scalars: List[ResultArray], handle: Int, mut judged: VerifyJudged):
    """`_judge` of a function call's outputs: its visible scalars and the fields of its RESULT `handle` (0: none),
    read in place before the RESULT is freed. Never raises."""
    try:
        if handle != 0:
            var kept = result_at(handle)
            _judge(lane, scalars, kept[].arrays, judged)
            return
    except error:
        judged.wrong(String(error))
        return
    _judge(lane, scalars, List[ResultArray](), judged)


def _unskipped(kept: List[ResultArray], skip: List[String]) -> List[ResultArray]:
    """A RESULT's fields without the ones `skip` names (lane leftovers3: a digested call's fields that are no bits of
    the computation). Once per digest of a lane that skips fields."""
    var out = List[ResultArray](capacity=len(kept))
    for k in range(len(kept)):  # small-loop(the RESULT's fields: a handful)
        var skipped = False
        for q in range(len(skip)):  # small-loop(the skipped names: a few)
            if skip[q] == kept[k].name:
                skipped = True
        if not skipped:
            out.append(kept[k].copy())
    return out^


#: how long the loopback peer waits for the lane's call to listen, and the one connection a failed peer makes so the
#: call's accept returns at once (lane leftovers3)
comptime _PEER_WAIT_NS = 120_000_000_000
comptime _PEER_HOST = "127.0.0.1"


def _peer_nap():
    """One millisecond off the CPU (nanosleep), between two polls of the listening port."""
    var request = List[Int64](length=2, fill=Int64(0))
    request[1] = Int64(1_000_000)
    var remaining = List[Int64](length=2, fill=Int64(0))
    _ = external_call["nanosleep", c_int](request.unsafe_ptr(), remaining.unsafe_ptr())
    _ = len(request)
    _ = len(remaining)


def _peer_port(server: Int, stop_at: Int) raises -> Int:
    """The port the Coordinator `server` (its CROSS_VENDOR handle) listens on once its run bound it (`bound_port`, -1
    before; stored with a release by core/cross_vendor_member.mojo `_coordinator_run`), polled each millisecond with an
    acquire load; refused when the run failed first (the word at `stop_at` turned nonzero) or after _PEER_WAIT_NS."""
    # the state's store cell never moves while the state lives, so neither does the word (one seam call per lane run)
    var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=seam_cross_vendor_port_word(server))
    var stop = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=stop_at)
    var start = perf_counter_ns()
    while True:  # driver-loop: over one-millisecond polls until the lane's call listens
        var port = Atomic.load[ordering=Ordering.ACQUIRE](word)
        if port > 0:
            return Int(port)
        if Atomic.load[ordering=Ordering.ACQUIRE](stop) != 0:
            raise Error("RuntimeError: " + _WORDS + "the loopback call failed before it listened")
        if Int(perf_counter_ns() - start) > _PEER_WAIT_NS:
            raise Error("RuntimeError: " + _WORDS + "the loopback call did not listen within 120 s")
        _peer_nap()


def _peer_lock_free(lane: VerifyLane, held: List[Int]) raises:
    """THE PEER'S C CALLS TAKE NO LOCK (lane w110-verify-c-interface; core/process_lock.mojo R1: levels 1 and 2 are
    never taken on the loopback peer's thread, whose starter holds the process lock and waits for it): the peer is
    made, called and freed through the C entries on its own thread, as a caller's second thread does it, so before
    the thread starts this checks, on the starter's thread, that those entries will wait for no lock: the peer's
    class is no META (its construction would take the process lock), its family has a MEMBER_GIL_FREE kind and no
    MEMBER_STATE_LOCKED one (the family's union mask: a kind's own mask is known once its state exists, so `_peer_run`
    checks the made peer's own before it calls or frees it), and no state it is handed is of a MEMBER_STATE_LOCKED
    kind (a construction naming one takes the process lock). Refused in words otherwise (the lane never waits on a
    lock it cannot get). Once per loopback lane run."""
    ref mk = lane.peer[0]
    var index = schema_find(mk.estimator)
    if index < 0:
        raise Error("RuntimeError: " + _WORDS + lane.name + " peer " + mk.estimator + " is no estimator of the schema")
    var family = schema_estimator_ref(index)[].family
    var free = family != MEMBER_FAMILY_ENSEMBLE
    if free:
        member_state_publish_late(family)  # a late family's entry (locked; a no-op once published)
        var any_plan = member_route(family, MEMBER_ROUTE_KIND_ANY, MEMBER_ROUTE_DEVICE_DEFAULT,
                                    MEMBER_ROUTE_MODE_DEFAULT, -1)
        var whole = MemberCall(any_plan.route, 0)
        var mask = member_call(any_plan.member, MEMBER_OP_CAPABILITIES, whole)
        free = (mask & MEMBER_GIL_FREE) != 0 and (mask & MEMBER_STATE_LOCKED) == 0
    for r in range(len(mk.refs)):  # small-loop(the peer's references: a few)
        for k in range(len(mk.refs[r].makes)):  # small-loop(the states of one reference)
            var at = mk.refs[r].makes[k]
            if at >= 0 and at < len(held):
                if (member_state_find(held[at])[].record.mask & MEMBER_STATE_LOCKED) != 0:
                    free = False
    if not free:
        raise Error("RuntimeError: " + _WORDS + lane.name + " peer " + mk.estimator + ": its calls through the C "
            + "library would wait for the process lock (or a state's lock) this verify's thread holds while it waits "
            + "for the peer: a loopback peer is of a MOJOLEARN_GIL_FREE kind and names no state-locked state")


def _peer_made(lane: VerifyLane, values: List[SchemaValue], held: List[Int]) raises -> Int:
    """The lane's peer (`lane.peer[0]`) made with `values` and its references to the lane's makes, its OWN kind checked
    (its mask: MEMBER_GIL_FREE, not MEMBER_STATE_LOCKED) before any call: a peer of any other kind is freed and refused
    in words. One body of the connecting peer's (`_peer_run`) and the listening one's (`_calls_beside_listener`)."""
    ref mk = lane.peer[0]
    var made = _made_with(mk.estimator, mk.keys, values, mk.refs, held)
    var own_mask = 0
    try:
        own_mask = member_state_find(made)[].record.mask
    except error:
        _free_handle(made)
        raise error^
    if (own_mask & MEMBER_GIL_FREE) == 0 or (own_mask & MEMBER_STATE_LOCKED) != 0:
        _free_handle(made)  # (a free takes no lock: `_peer_run`)
        raise Error("RuntimeError: " + _WORDS + lane.name + " peer " + mk.estimator + " is of a kind whose calls "
            + "through the C library wait for a lock this verify's thread holds while it waits for the peer: a "
            + "loopback peer is of a MOJOLEARN_GIL_FREE kind")
    return made


def _peer_run(lane: VerifyLane, held: List[Int], port: Int) raises:
    """The lane's peer (`lane.peer[0]`) made with its VERIFY_PORT_MARK texts naming `port` and its references to the
    lane's makes, its `peer_method` called (no values, no arrays), every state it made and the peer freed: through the
    C entries (`_made_with`, `_run_method`, `_free_handle`), as a caller's second thread makes and runs its Worker;
    `_peer_lock_free` checked they take no lock. The made peer's OWN kind is checked by `_peer_made` (its mask:
    MEMBER_GIL_FREE, not MEMBER_STATE_LOCKED) before its call: a peer of any other kind is refused in words.
    Lane w110a (audit of w110f, doubt 2): every state is freed HERE, on the peer's thread, the refused peer and every
    state its run made included: mojolearn_member_free takes no lock of level 1 or 2 for any kind
    (core/process_lock.mojo "CONSTRUCTION ... and FREE (mojolearn_member_free): nothing"; capi `mojolearn_member_free`
    takes no hold), so no state is handed back to the starter. Was: the first lock-kind state handed back in one word,
    a second one leaked."""
    ref mk = lane.peer[0]
    var values = _scratch_values(mk.values)
    for k in range(len(values)):  # small-loop(the peer's values: a few)
        if values[k].kind == SCHEMA_VALUE_TEXT:
            values[k].text = values[k].text.replace(VERIFY_PORT_MARK, String(port))
    var made = _peer_made(lane, values, held)
    try:
        var none = True  # the peer is never tampered with: the lane's call's inputs are
        var done = _run_method(made, lane.peer_method, List[String](), List[SchemaValue](), List[VerifyArray](), none)
        _free_held(done.made)  # every state the peer's run made (none for a Worker), whatever its kind (docstring)
    except error:
        _free_handle(made)
        raise error^
    _free_handle(made)


def _peer_knock(port: Int):
    """One connection to the lane's listening call, closed at once: a peer that failed after the call listened makes
    the call's accept return (its hello read is refused) instead of waiting its accept_timeout."""
    try:
        var fd = seam_cross_socket_open(String(_PEER_HOST), port, 5.0, False)  # once per knock
        posix_close(fd)
    except:
        pass  # the call's own timeout ends it


#: the loopback peer's thread entry (pthread_create's start routine: one pointer-sized argument, one answer)
comptime _PeerThreadMain = def(Int) thin abi("C") -> Int
#: the loopback peer's thread stack (lane fix-locks audit): 8 MiB, the Linux main-thread default, on every target
comptime _PEER_STACK_BYTES = 8 * 1024 * 1024


struct _PeerJob(Movable):
    """What the loopback peer's own thread reads (lane fix-locks): the Coordinator's member state word, the stop word,
    the two refusal texts, the lane and the lane's made states (addresses on the calling thread's frame, alive until
    the join in `_run_with_peer`)."""
    var server: Int
    var stop_at: Int
    var words_at: Int
    var lane_at: Int
    var held_at: Int

    def __init__(out self, server: Int, stop_at: Int, words_at: Int, lane_at: Int, held_at: Int):
        self.server = server
        self.stop_at = stop_at
        self.words_at = words_at
        self.lane_at = lane_at
        self.held_at = held_at


def _peer_side(job: _PeerJob):
    """The peer's side of a loopback lane (the old split's task 1, unchanged): the port the call bound, the peer made
    and run, a refusal into the second text and a knock that ends the call's accept."""
    var said = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=job.words_at)
    ref the_lane = MutPointer[VerifyLane, MutUntrackedOrigin](unsafe_from_address=job.lane_at)[]
    ref the_held = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=job.held_at)[]
    var port = -1
    try:
        port = _peer_port(job.server, job.stop_at)
        _peer_run(the_lane, the_held, port)  # (every state it made freed on this thread, lane w110a)
    except error:
        said[unsafe_offset=1] = String(error)
        if port > 0:
            _peer_knock(port)


def _peer_thread_main(arg: Int) abi("C") -> Int:
    """The loopback peer's own thread (`_run_with_peer`)."""
    _peer_side(Pointer[_PeerJob, MutAnyOrigin](unsafe_from_address=arg)[])
    return 0


def _peer_thread_start(entry: _PeerThreadMain, job_at: Int, who: String) raises -> Int:
    """A thread of the loopback peer's own running `entry` on the job at `job_at` (the caller keeps the job until it
    joined the thread); its pthread id. Refused in words naming `who` when the system starts none. Lane w1031: the one
    body of the connecting peer's start and the listening one's (moved out of `_run_with_peer` unchanged)."""
    var tid = List[Int64](length=1, fill=Int64(0))
    var start: _PeerThreadMain = entry
    var code = Pointer(to=start).unsafe_bitcast[Int]()[]
    _ = start
    # lane fix-locks audit: the peer's thread gets an explicit stack (_PEER_STACK_BYTES). A thread started with no
    # attributes gets the platform default, which on macOS is 512 KiB for a secondary thread: the peer makes a Worker
    # and trains, so the Apple column's verify must not depend on that default. The attribute object is opaque
    # (56 bytes on Linux x86_64, 64 on Linux arm64 and macOS): 128 bytes of words hold it on every target; it is
    # destroyed after the create (pthread_create copies what it needs).
    var attr = List[Int64](length=16, fill=Int64(0))
    var attr_at = Int(attr.unsafe_ptr())
    if external_call["pthread_attr_init", c_int](attr_at) != 0:
        raise Error("RuntimeError: " + _WORDS + who
            + ": the peer's thread could not be started (pthread_attr_init)")
    _ = external_call["pthread_attr_setstacksize", c_int](attr_at, _PEER_STACK_BYTES)
    var made_thread = external_call["pthread_create", c_int](Int(tid.unsafe_ptr()), attr_at, code, job_at)
    _ = external_call["pthread_attr_destroy", c_int](attr_at)
    _ = len(attr)  # the attribute words are read by pthread_create
    if made_thread != 0:
        raise Error("RuntimeError: " + _WORDS + who
            + ": the peer's thread could not be started (pthread_create)")
    return Int(tid[0])


struct _ListenJob(Copyable, Movable):
    """What a LISTENING peer's thread reads and writes (lane w1031): the made peer's handle and the method it runs; the
    word it stores once that call ended, and the call's refusal. Held in a list of the starting thread until its join."""
    var handle: Int
    var method: String
    var ended: Int64
    var refused: String

    def __init__(out self, handle: Int, var method: String):
        self.handle = handle
        self.method = method^
        self.ended = Int64(0)
        self.refused = String("")


def _listen_thread_main(arg: Int) abi("C") -> Int:
    """A listening peer's own thread (`_calls_beside_listener`): its one call, no values and no arrays, every state the
    call made freed; a refusal's words kept for the starter, then the ended word stored with a release."""
    ref job = MutPointer[_ListenJob, MutUntrackedOrigin](unsafe_from_address=arg)[]
    try:
        var none = True  # the peer is never tampered with: the lane's calls' inputs are
        var done = _run_method(job.handle, job.method, List[String](), List[SchemaValue](), List[VerifyArray](), none)
        _free_held(done.made)
    except error:
        job.refused = String(error)
    Atomic.store[ordering=Ordering.RELEASE](
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=job.ended))), Int64(1))
    return 0


def _calls_before_worker(lane: VerifyLane) -> Int:
    """How many of the lane's calls stand before the first that names the peer's port, when that one makes a Worker; else 0
    (a join's: an optimizer's bind_params is not made twice). A scan of the lane's few calls, once per such lane run."""
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a few)
        for k in range(len(lane.calls[c].values)):  # small-loop(one call's values: a few)
            if lane.calls[c].values[k].kind == SCHEMA_VALUE_TEXT and lane.calls[c].values[k].text.find(VERIFY_PORT_MARK) >= 0:
                return c if lane.calls[c].make == "Worker" else 0
    return 0


def _calls_beside_listener(lane: VerifyLane, handle: Int, held: List[Int], tamper: Bool, judge: Bool,
                           mut judged: VerifyJudged, mut riders: VerifyRiders) raises -> String:
    """THE PEER THAT LISTENS (lane w1031, VerifyLane.peer_listens; the group's Coordinator beside an optimizer's bind_params,
    join, step_all_reduce and leave, or a captured program's): the peer is made here (port 0: the system's choice, so
    two verify runs never collide), its call runs on a thread of its own, and once it listens (`_peer_port`) ALL the
    lane's calls run on this thread by `_calls_digest`, their TEXT values' VERIFY_PORT_MARK the bound port: judged,
    digested and tampered as any multi-call lane's. Then the thread is joined and the peer freed.
    THE LOCKS (core/process_lock.mojo R1): this thread holds the process lock, which an optimizer's and a Session's calls
    take again on it; the peer's take none (`_peer_lock_free`, `_peer_made`). THE DEVICE LOCK: a member call that waits for
    the group holds its device's lock on a GPU column, and a Coordinator folding TWO shards or more takes that lock for
    its fold (core/device_work_lock.mojo): in one process neither would end. So a lane's Coordinator has ONE logical shard,
    whose total is the shard itself (training/cross_vendor_native_run.mojo: no fold is launched); the generator refuses
    another count (tools/ops/gen_member_schema.py "listens").
    A refusal of the lane's calls is the lane's; else the peer's. THE JOIN NEVER WAITS FOR A TIMEOUT (audit w1031a): after
    a refused call the lane's states are freed, which closes the connection of a worker that joined (the peer's receive
    ends at once: core/native_posix_transport_run.mojo "peer closed the connection"), and one connection ends a peer that
    still accepts (`_peer_knock`); after calls that were all served the peer is done, because the generator wants a served
    `leave` after the last `join`, and a leave is served only by the group's "done"
    (training/optimizer_cross_worker.mojo `optimizer_worker_leave`). The construction's `timeout`, at most 60 s (the
    generator's rule), bounds a peer that a defect of the product keeps waiting.
    A WORKER'S KERNELS EXIST BEFORE THE PEER WAITS (audit w1035a): a lane whose calls make a Worker for the port runs the
    calls before it once here, before the peer is made, and again as the lane's own. The generator wants a shard_gradient
    and an apply_gradient of another trainer among them, the two device calls of a Worker's step, so a GPU's first compile
    of their kernels falls outside the peer's timeouts and the Worker's run launches kernels that are there. Those calls
    can be made twice: a feed's fit, a gradient, an update of a trainer nothing else reads.
    WHAT THE THREAD SHARES: the one `_ListenJob`, in a list this frame holds past the join. The thread reads its handle
    and method (written before it starts), writes `refused` (read after the join) and `ended` (a release store, polled
    with acquire loads); its state is its own until the join. The thread's argument is one machine word, so the job goes
    by address, as the connecting peer's (`_PeerJob`). Once per such lane run; nothing here runs for any other lane."""
    var warm = _calls_before_worker(lane)
    if warm > 0:
        # THE TIMEOUTS BOUND THE GROUP'S WAITS, NOT A COMPILE (audit w1035a; docstring)
        var first = lane.copy()
        first.peer.clear()
        first.peer_listens = False
        while len(first.calls) > warm:  # small-loop(the calls that need the port: a few)
            _ = first.calls.pop()
        _run_calls(first, handle, held)
    _peer_lock_free(lane, held)
    var made = _peer_made(lane, _scratch_values(lane.peer[0].values), held)
    var jobs = List[_ListenJob]()
    jobs.append(_ListenJob(made, lane.peer_method.copy()))
    var tid = 0
    try:
        tid = _peer_thread_start(_listen_thread_main, Int(jobs.unsafe_ptr()), lane.name + " peer")
    except error:
        _free_handle(made)
        raise error^
    var digest = String("")
    var words = String("")
    var port = -1
    try:
        port = _peer_port(member_state_find(made)[].state, Int(Pointer(to=jobs[0].ended)))
        var own = lane.copy()
        own.peer.clear()  # (the calls run as a lane's without a peer)
        own.peer_listens = False
        for c in range(len(own.calls)):  # small-loop(the lane's calls: a few)
            for k in range(len(own.calls[c].values)):  # small-loop(one call's values: a few)
                if own.calls[c].values[k].kind == SCHEMA_VALUE_TEXT:
                    var text = own.calls[c].values[k].text.replace(VERIFY_PORT_MARK, String(port))
                    own.calls[c].values[k].text = text^
        digest = _calls_digest(own, handle, held, tamper, judge, judged, riders)
    except error:
        words = String(error)
        # (audit w1031a: the group's worker is one of these states, or one a call made, which `_calls_digest` freed: its
        # free closes its connection, so a peer waiting for it ends now, not at its timeout; as `_peer_run` frees its
        # Worker before the knock. The caller's own frees of them after a refusal find them gone and are dropped)
        _free_handle(handle)
        _free_held(held)
        if port > 0:
            _peer_knock(port)
    _ = external_call["pthread_join", c_int](tid, 0)
    _free_handle(made)
    var refused = jobs[0].refused.copy()  # (written by the peer's thread, which the join ended)
    if words.byte_length() > 0 and (port > 0 or refused.byte_length() == 0):
        raise Error(words)
    if refused.byte_length() > 0:
        raise Error("RuntimeError: " + _WORDS + lane.name + " peer " + lane.peer[0].estimator + ": " + refused)
    return digest^


def _run_with_peer(lane: VerifyLane, c: Int, handle: Int, held: List[Int], mut outs: List[Int],
                   mut fields: List[ResultArray], mut tampered: Bool) raises -> _CallDone:
    """THE LOOPBACK PEER (lane leftovers3, Worker's lane: the door's cross-vendor run with its two sides in one process).
    Call `c`, a Coordinator's run on the lane's state (it listens, accepts the peer, drives its steps), runs on the
    calling thread while the peer's own thread (`_peer_thread_main`, lane fix-locks: was a host split's second task,
    which the split budget could run after the first, never beside it) waits for the port that run bound
    (`_peer_port`), makes the lane's peer with that port and calls its method (`_peer_run`: a Worker's run, which
    connects, trains and commits). A refusal on either side is the lane's (the call's first, else the peer's); a peer
    that failed after the port was bound connects once so the call ends at once (`_peer_knock`). Once per loopback lane
    run; nothing here runs for any other lane."""
    if lane.calls[c].on_call >= 0 or lane.calls[c].on != VERIFY_ON_LANE:
        raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c)
            + ": the call a peer joins runs on the lane's state")
    _peer_lock_free(lane, held)  # lane w110-verify-c-interface: the peer's C calls wait for no lock (R1), else refused
    # INTERNAL (the verify's own wait, no step of the product): the Coordinator's member state word, whose bound-port
    # word the peer's thread polls (`_peer_port`) to learn the port this run listens on; a caller gives its Coordinator
    # a port and its Worker the same one, where this lane takes port 0 (any free port) so two verify runs never collide
    var server = member_state_find(handle)[].state
    # the joined call's answer, taken out of its _CallDone by swaps (an owned field leaves by swap)
    var got_made = List[Int]()
    var got_kept = List[ResultArray]()
    var got_name = String("")
    var words = List[String](length=2, fill=String(""))
    var stop = List[Int64](length=1, fill=Int64(0))  # the stop word (the peer frees its own states: `_peer_run`)
    var words_at = Int(words.unsafe_ptr())
    var stop_at = Int(stop.unsafe_ptr())
    var lane_at = Int(Pointer(to=lane))
    var held_at = Int(Pointer(to=held))

    # lane fix-locks (2026-12-10): the two sides MUST run at once (the call waits for the peer's connection), so the
    # peer gets its OWN thread and the call runs on this one. They were the two tasks of `host_parallelize(task, 2)`,
    # which runs a split's tasks one after another on its caller whenever the split budget has fewer than two threads
    # free (another C caller's splits: any multi-threaded process), the ceiling is 1 (MOJOLEARN_CPU_THREADS=1) or a
    # region is open: then the call waited for a peer that started only after it (the call's accept timeout, the lane
    # refused). A thread of its own runs whatever the budget; nothing else changes (the same two bodies, the same stop
    # word, the same knock). Once per loopback lane run.
    var peer = _PeerJob(server, stop_at, words_at, lane_at, held_at)
    var tid = _peer_thread_start(_peer_thread_main, Int(Pointer(to=peer)), lane.name + " call " + String(c))
    var said = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=words_at)
    var got_digest = String("")
    try:
        var done = _run_lane_call(lane, c, handle, held, outs, fields, tampered, True)
        swap(got_made, done.made)
        swap(got_kept, done.kept)
        swap(got_name, done.name)
        swap(got_digest, done.digest)
    except error:
        said[unsafe_offset=0] = String(error)
        Atomic.store[ordering=Ordering.RELEASE](
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=stop_at), Int64(1))
    _ = external_call["pthread_join", c_int](tid, 0)
    _ = peer.server  # read by the peer's thread until the join
    _ = len(stop)  # polled through stop_at by the peer's thread
    _ = len(words)  # written through words_at by the peer's thread
    if words[0].byte_length() > 0:
        _free_held(got_made)
        raise Error(words[0])
    if words[1].byte_length() > 0:
        _free_held(got_made)  # the call's states: the lane refuses
        raise Error("RuntimeError: " + _WORDS + lane.name + " peer " + lane.peer[0].estimator + ": " + words[1])
    if got_name.byte_length() == 0:
        raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " answered nothing")
    var joined = _CallDone(got_made^, got_kept^, got_name^)
    swap(joined.digest, got_digest)
    return joined^


def _append_product(mut keys: List[String], mut values: List[SchemaValue], key: String, product: Int) raises:
    """Append an earlier call's product as the value of `key` (lane nn1b). A tensor id whose key the call already gave
    as a tensor id (or a list of them) joins it: the key given twice is ONE list value, a NUMBERS value of the ids
    (`exact` the ids), as the C library decodes MOJOLEARN_VALUE_TENSORS (Session.capture(inputs=[x, gy]))."""
    if product > 0:
        for k in range(len(keys)):  # small-loop(the call's values: a handful)
            if keys[k] == key and (values[k].kind == SCHEMA_VALUE_INT or values[k].kind == SCHEMA_VALUE_NUMBERS):
                var ids = values[k].exact.copy()
                if values[k].kind == SCHEMA_VALUE_INT:
                    ids = [values[k].integer]
                ids.append(Int64(product))
                var views = List[Float64](capacity=len(ids))
                for j in range(len(ids)):  # small-loop(the list's ids: a few)
                    views.append(Float64(ids[j]))
                var listed = SchemaValue(views^)
                listed.exact = ids^
                values[k] = listed^
                return
    if product < 0:
        # lane verify-in-core round 3 (sub-lane P3): a STATE product whose key the call already gave a state joins it:
        # the key given twice is ONE ESTIMATOR_LIST value (Session.param_group_optimizer's param_groups: the ParamGroup
        # states two make calls made), as the C library decodes MOJOLEARN_VALUE_ESTIMATOR_LIST
        for k in range(len(keys)):  # small-loop(the call's values: a handful)
            if keys[k] == key and (values[k].kind == SCHEMA_VALUE_ESTIMATOR
                                   or values[k].kind == SCHEMA_VALUE_ESTIMATOR_LIST):
                values[k].kind = SCHEMA_VALUE_ESTIMATOR_LIST
                values[k].handles.append(Int64(-product))
                return
    keys.append(key.copy())
    values.append(_product_value(product))


def _product_value(product: Int) raises -> SchemaValue:
    """An earlier call's product as a value (lane nn1b): a STATE it made (kept negated) as an ESTIMATOR value (its
    handle, as a caller hands MOJOLEARN_VALUE_ESTIMATOR over), else the tensor id as an INT. Once per referenced
    product."""
    if product < 0:
        var handles: List[Int64] = [Int64(-product)]
        return SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    return SchemaValue(SCHEMA_VALUE_INT, Float64(product), Int64(product), String(""))


def _load_call(lane: VerifyLane, c: Int, path: String, expected: String) raises -> _CallDone:
    """lane onnx-ext (VerifyCall.load_path): the file at `path` ("{verify_dir}" a scratch file) read and loaded through
    mojolearn_model_load_as, as a caller loads it (an ONNX-ML file is one of its formats, core/onnx_ml_import.mojo), as
    class `expected` ("" any), on this library's column; the loaded state is the call's one made state (the lane frees
    it). A file that cannot be read or loaded is refused in words naming the lane's call. Once per such call."""
    var at = verify_scratch_text(path)  # "{verify_dir}" replaced; any other text as it is
    var bytes = List[UInt8]()
    try:
        with open(at, "r") as fh:
            bytes = fh.read_bytes()
    except error:
        raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " cannot read the model file "
            + at + ": " + String(error))
    var made = List[Int]()
    try:
        # (a load the entry refuses leaves nothing made: it frees a state of another class before its refusal)
        var family = 0
        made.append(verify_c_loaded(bytes, expected, False, family))
    except error:
        # audit onnx-ext: a load the library refuses is the lane's FAILURE in words naming the lane, its call and the
        # file (as an unreadable file above), never a skip
        var as_words = String("any class")
        if expected.byte_length() > 0:
            as_words = String("a ") + expected
        raise Error("RuntimeError: " + _WORDS + lane.name + " call " + String(c) + " cannot load the model file "
            + at + " as " + as_words + ": " + String(error))
    _ = len(bytes)  # the load read these bytes through their address: alive past it (AGENTS.md part 6)
    return _CallDone(made^, List[ResultArray](), String("load"))


def _call_function(path: String, keys: List[String], values: List[SchemaValue], arrays: List[VerifyArray],
                   mut tampered: Bool, bump: Int = 1, any_dtype: Bool = False, keep_inout: Bool = False) raises -> _CallDone:
    """lane verify-in-core round 3 (sub-lane P3; VerifyCall.function): ONE PUBLIC FUNCTION CALL inside the calls form,
    made as a function lane's call is made (`_function_c`: mojolearn_function_call with the call's values and its
    arrays as the named block; a ramp array filled by lane NN3's rule over its shape, a CSR array as its descriptor).
    Its RESULT's fields are kept (a later ref array reads them: lowbit.pack's packed weights into lowbit.unpack, its
    float32 weights into a block's load_state_dict), its visible scalars as rank-0 float64 fields beside them, a STATE
    output taken as a made state (the lane frees it), the RESULT freed (mojolearn_result_free) on every path.
    `tampered` False: the first float32 word of the first float32 array moves (a CSR array's first value; with
    `any_dtype`, the first numeric array of any dtype), as `_run_method` moves a method call's. Lane w1415: with `keep_inout`
    (VerifyCall.keep_inout) every plain array of the call is kept as the call left it, a field of its key in memory order: the
    array a function writes its answer into (ndimage's output=). Once per such call."""
    var id = function_find(path)
    var bufs = List[List[UInt8]]()
    var extents = List[List[Int64]]()
    var dtypes = List[Int]()
    var skip = probe_skip(bump)  # lane w872: the arrays a later choice passes over
    for j in range(len(arrays)):  # small-loop(the call's arrays: a few)
        var bytes = arrays[j].bytes.copy()
        var dtype = arrays[j].dtype
        if dtype == VERIFY_FILL_RAMP:
            bytes = _ramp_bytes(arrays[j].shape, j)
            dtype = MEMBER_F32
        if _on_device(dtype) and not _of_program(dtype):
            dtype = _lent_dtype(dtype)  # lane w1452: its words, moved to the device below
        if not tampered:
            tampered = _bump_call_array(bytes, dtype, skip, bump)
        if dtype < 0 and dtype != VERIFY_ARRAY_CSR:
            raise Error("RuntimeError: " + _WORDS + path + "'s array '" + arrays[j].key + "' is absent or unresolved: a "
                + "function call is given every array it reads")
        extents.append(arrays[j].shape.copy())
        dtypes.append(dtype)
        bufs.append(bytes^)
    if not tampered and any_dtype:
        for j in range(len(bufs)):  # small-loop(the call's arrays: a few)
            var width = _element_width(dtypes[j])
            if width > 0 and len(bufs[j]) >= min(width, 8):
                _bump_bytes(bufs[j], width, bump, dtypes[j])
                tampered = True
                break
    var block = CArrayBlock()
    var lent = _LentArrays()  # lane w1452: the call's device arrays (none for every other)
    for j in range(len(bufs)):  # small-loop(the call's arrays): addresses once the lists stop growing
        block.keys.append(arrays[j].key.copy())
        if dtypes[j] == VERIFY_ARRAY_CSR:
            block.lend_described(_csr_words_of(Int(bufs[j].unsafe_ptr()), len(bufs[j]), extents[j], arrays[j].key),
                                 MEMBER_LAYOUT_SPARSE, 2, _shape_at(extents[j]))
            continue
        if _on_device(arrays[j].dtype):
            # as `_run_method_c` lends one: a DLPack tensor on the device, the host array where none can be lent
            var tensor = _lend_in(Int(bufs[j].unsafe_ptr()), extents[j], VERIFY_LEND_COPY, lent,
                                  0 if dtypes[j] == MEMBER_I32 else 2)
            if tensor != 0:
                lent.at.append(j)
                block.lend(tensor, VERIFY_C_LAYOUT_DLPACK, 0, 0)
                continue
        block.lend(Int(bufs[j].unsafe_ptr()), dtypes[j], len(extents[j]), _shape_at(extents[j]))
    var plan = function_plan_at(id)
    var kept = List[ResultArray]()  # the visible scalars first, then the RESULT's fields
    var crossed = handoff_crossings() if len(lent.at) > 0 else 0  # lane w1452: `_held_in_place`
    var handle = _function_c(id, keys, values, block, kept)
    _ = len(bufs)  # the call read these bytes and shapes through the block: alive past it (AGENTS.md part 6)
    _ = len(extents)
    _ = len(block.descs)
    var made = List[Int]()
    try:
        _held_in_place(arrays, lent, crossed, path)
        var fields = _result_fields(handle)
        if len(lent.at) > 0:
            _ = _answers_home(handle, arrays, lent, fields, path)
        _ = len(lent.handles)  # the device arrays, alive past the call
        for k in range(len(fields)):  # small-loop(the RESULT's fields: a handful)
            ref field = fields[k]
            if field.name == _PRESENT_FIELD:
                continue  # the call's form field, never an output
            var state_out = False
            for q in range(len(plan[].layout.outputs)):  # small-loop(the function's outputs)
                if plan[].layout.outputs[q].name == field.name and (plan[].layout.outputs[q].is_state
                        # lane w818: one state of a class the call decides (base.clone's), one row (family, handle)
                        or (plan[].layout.outputs[q].families_of >= 0 and field.count() == 2)):
                    state_out = True
            if state_out and len(field.data) >= 8:
                # a STATE output: the handle the lane owns (its digest, when digested, the state's)
                made.append(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(
                    field.data.unsafe_ptr()))[unsafe_offset=len(field.data) // 8 - 1]))
                continue
            kept.append(field.copy())
    except error:
        verify_c_result_free(handle)
        _free_held(made)
        raise error^
    verify_c_result_free(handle)
    for j in range(len(bufs) if keep_inout else 0):  # small-loop(the call's arrays: a few)
        var width = _element_width(dtypes[j])
        if width > 0:
            kept.append(ResultArray(arrays[j].key.copy(), dtypes[j], 1, len(bufs[j]) // width, 0, bufs[j].copy()))
    return _CallDone(made^, kept^, path.copy())


def _function_c(id: Int, keys: List[String], values: List[SchemaValue], block: CArrayBlock,
                mut scalar_fields: List[ResultArray]) raises -> Int:
    """ONE FUNCTION CALL through mojolearn_function_call, as a caller makes it (core/verify_c.mojo
    `verify_c_function_call`): function `id` with its values as named values (the states a lane made as handles), its
    arrays as `block` (named, read in place), no dsts (every output kept in the RESULT), its visible SCALAR outputs
    into the call's `values` buffer and a RESULT asked. Answers the RESULT's handle (0 none; the caller reads its
    fields, `_result_fields`, and frees it, `verify_c_result_free`) and appends to `scalar_fields` each visible scalar
    that EXISTS for these values as a rank-0 float64 field of its name: which exist is read as a caller reads it, from
    the RESULT's "@present" form field (one byte per visible output; no such field: every output exists). A function
    whose result is a result object keeps its scalars as RESULT fields in their own dtype and writes none into
    `values` (lane AUDIT-VERIFY: they were hashed twice). Once per function call of a lane."""
    var plan = function_plan_at(id)
    var n_scalars = len(plan[].scalars)
    var scalars = List[Float64](length=n_scalars if n_scalars > 0 else 1, fill=0.0)
    var handle = verify_c_function_call(id, keys, values, block.keys, block.datas, block.ranks, block.shapes,
                                        block.dtypes, Int(scalars.unsafe_ptr()), n_scalars)
    try:
        var present = List[UInt8]()
        if handle != 0:
            var kept = result_at(handle)
            for k in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
                if kept[].arrays[k].name == _PRESENT_FIELD:
                    present = kept[].arrays[k].data.copy()
        var s = 0
        var scalars_in_values = not plan[].layout.result_object
        for k in range(len(plan[].visible) if scalars_in_values else 0):  # small-loop(the function's visible outputs)
            ref o = plan[].layout.outputs[plan[].visible[k]]
            if o.kind != FUNCTION_OUTPUT_SCALAR:
                continue
            var exists = k >= len(present) or present[k] != 0
            if exists and s < len(scalars):
                var word = List[UInt8](length=8, fill=UInt8(0))
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(word.unsafe_ptr()))[] = scalars[s]
                scalar_fields.append(ResultArray(o.name.copy(), MEMBER_F64, 0, 1, 0, word^))
            s += 1
    except error:
        verify_c_result_free(handle)
        raise error^
    _ = len(scalars)  # written through its address by the call
    return handle


def _fit_keyword_value(a: VerifyArray, at: Int) raises -> SchemaValue:
    """A fit call's array other than X, y and sample_weight as the NAMED VALUE the C caller sends it with
    mojolearn_member_fit (python_capi `_with_inputs`, decoded by capi/mojolearn_core_capi.mojo's named values): an
    integer array (partial_fit's `classes`, `lengths`) the INTEGERS form (float64 views and the exact int64 words: a
    vector NUMBERS, a matrix ARRAY of its columns); any other an ARRAY of float64 (a vector: 0 columns; rank 3 or more
    in the X_STEPS form: rows its leading axis, cols the rest). `at`: the bytes' address. Once per such array."""
    var rank = len(a.shape)
    var count = 1
    for d in range(rank):  # small-loop(the array's extents)
        count *= Int(a.shape[d])
    var columns = 0
    if rank >= 2:
        columns = count // max(Int(a.shape[0]), 1)
    var views = List[Float64](capacity=count)
    if a.dtype == MEMBER_I32 or a.dtype == MEMBER_I64:
        var exact = List[Int64](capacity=count)
        for k in range(count):  # small-loop(one keyword array's elements, once per call)
            var v = (Int64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k]) if a.dtype == MEMBER_I32
                     else MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k])
            exact.append(v)
            views.append(Float64(v))
        var whole: SchemaValue
        if columns == 0:
            whole = SchemaValue(views^)
        else:
            whole = SchemaValue(SCHEMA_VALUE_ARRAY, views^, columns, List[String]())
        whole.exact = exact^
        return whole^
    if a.dtype != MEMBER_F32 and a.dtype != MEMBER_F64:
        raise Error("RuntimeError: " + _WORDS + "the fit's keyword array '" + a.key + "' has dtype " + String(a.dtype)
            + ": a fit keyword array is float32, float64, int32 or int64")
    for k in range(count):  # small-loop(one keyword array's elements, once per call)
        views.append(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k]) if a.dtype == MEMBER_F32
                     else MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k])
    return SchemaValue(SCHEMA_VALUE_ARRAY, views^, columns, List[String]())


def _run_fit_call(target: Int, family: Int, op: Int, keys: List[String], values: List[SchemaValue],
                  arrays: List[VerifyArray], mut tampered: Bool, bump: Int, name: String) raises -> _CallDone:
    """WIRING fix-classical W1 (applied and corrected by audit verify-parts, 2026-12-09): a lane's FIT or PARTIAL_FIT
    call THROUGH mojolearn_member_fit, as an adapter's fit makes it (`_fit_c`): "X" the fit's X (rank 1 one row; rank
    3 n x t*f with t steps; a CSR its descriptor, as `_run_method_c` hands one: lane w875, it was passed over and the
    fit of a sparse X was given no X), "y" AS GIVEN with MOJOLEARN_CLASSES_GIVEN (rank 2 marked
    MOJOLEARN_LAYOUT_Y_MATRIX: the core routes labels / targets by the method's schema inputs), "sample_weight" the
    weights in their own dtype, and every other array ("classes", a forecaster's "exog", ...) a NAMED VALUE beside the
    call's keywords (`_fit_keyword_value`: partial_fit's classes the exact INTEGERS form; the regressors given by name and an input
    given as its columns are taken by the C layer as every caller's are). `tampered` False: the first float32 word of
    the first float32 array (a CSR X's first stored value) moves by `bump` (a copy of that one array). An array of a
    form this fit does not hand on is refused by name, never dropped. Once per such verify call."""
    var fkeys = keys.copy()
    var fvalues = values.copy()
    var x_words = List[Int64]()  # a CSR X's descriptor (none for every other call)
    var bumped = List[UInt8]()
    var bumped_at = -1
    if not tampered:
        var skip = probe_skip(bump)  # lane w872: the arrays a later choice passes over
        for j in range(len(arrays)):  # small-loop(the call's arrays: a few)
            var held = _lent_dtype(arrays[j].dtype) if _on_device(arrays[j].dtype) else arrays[j].dtype
            if held < 0 and held != VERIFY_ARRAY_CSR:
                continue  # (an absent optional array)
            bumped = arrays[j].bytes.copy()
            if _bump_call_array(bumped, held, skip, bump):
                bumped_at = j
                tampered = True
                break
    var x = 0
    var x_rows = 0
    var x_cols = 0
    var x_dtype = MEMBER_F32
    var steps = 0
    var y = 0
    var y_rows = 0
    var y_cols = 0
    var y_dtype = MEMBER_F32
    var weights = 0
    var weights_len = 0
    var weights_dtype = MEMBER_F32
    var lent = _LentArrays()  # lane w1452: the fit's device arrays (none for every other)
    for j in range(len(arrays)):  # small-loop(the call's arrays: a few)
        ref a = arrays[j]
        var at = Int(bumped.unsafe_ptr()) if j == bumped_at else Int(a.bytes.unsafe_ptr())
        var rank = len(a.shape)
        var held = a.dtype
        if _on_device(held) and not _of_program(held) and (a.key == "X" or a.key == "y" or a.key == "sample_weight"):
            # as `_run_method_c` lends one: a DLPack tensor on the device, the host array where none can be lent
            held = _lent_dtype(a.dtype)
            var tensor = _lend_in(at, a.shape, VERIFY_LEND_COPY, lent, 0 if held == MEMBER_I32 else 2)
            if tensor != 0:
                lent.at.append(j)
                at = tensor
                held = VERIFY_C_LAYOUT_DLPACK
        if a.dtype == VERIFY_ARRAY_CSR and a.key == "X":
            x_words = _csr_words_of(at, len(a.bytes), a.shape, a.key)  # (a moved copy holds as many bytes)
            x = Int(x_words.unsafe_ptr())
            x_rows = Int(a.shape[0])
            x_cols = Int(a.shape[1])
            x_dtype = MEMBER_LAYOUT_SPARSE
            continue
        if a.dtype == -1 or rank < 1:
            continue  # an absent optional array: not given
        if held < 0:
            raise Error("RuntimeError: " + _WORDS + name + "'s array '" + a.key + "' is of a form (" + String(a.dtype)
                + ") a fit call does not hand on: a sparse X, or dense arrays")
        var rows = Int(a.shape[0])
        var cols = Int(a.shape[1]) if rank >= 2 else 1
        if a.key == "X":
            var t = 0
            if rank == 3:
                t = cols
                cols = t * Int(a.shape[2])
            if rank == 1:
                rows = 1
                cols = Int(a.shape[0])
            if at != 0 and rows > 0:  # (an X of no rows is not given)
                x = at
                x_rows = rows
                x_cols = cols
                x_dtype = held
                steps = t
        elif a.key == "y" and rank <= 2:
            if at != 0 and rows > 0:
                y = at
                y_rows = rows
                y_cols = cols
                y_dtype = held | (MEMBER_Y_MATRIX if rank == 2 and held != VERIFY_C_LAYOUT_DLPACK else 0)
        elif a.key == "sample_weight" and rank == 1:
            if at != 0 and rows > 0:
                weights = at
                weights_len = rows
                weights_dtype = held
        else:
            fkeys.append(a.key.copy())
            fvalues.append(_fit_keyword_value(a, at))
    var crossed = handoff_crossings() if len(lent.at) > 0 else 0
    # y as the caller holds it, routed by the core (capi ABI 14: MOJOLEARN_CLASSES_GIVEN)
    _fit_c(family, target, x, x_rows, x_cols, x_dtype, steps, y, y_rows, y_cols, y_dtype, weights, weights_len,
           weights_dtype, MEMBER_CLASSES_GIVEN, op == MEMBER_OP_PARTIAL_FIT, fkeys, fvalues)
    _held_in_place(arrays, lent, crossed, name)
    _ = len(lent.handles)  # the device arrays, alive past the fit
    _ = len(fvalues)  # the named values' elements, read through their addresses during the fit (AGENTS.md part 6)
    _ = len(arrays)
    _ = len(x_words)  # a CSR X's descriptor
    var done = _CallDone(List[Int](), List[ResultArray](), name.copy())
    done.bufs.append(bumped^)  # HELD VIEWS (fix-neural W3): the moved copy lives until the lane's calls end
    return done^


def _block_names(method: SchemaMethod, key: String) -> Bool:
    """Whether `method`'s declared array block names an array `key` (WIRING fix-classical W4). Once per call array."""
    for s in range(len(method.arrays)):  # small-loop(the method's declared arrays: a few)
        if method.arrays[s].name == key:
            return True
    return False


def _declared_order(method: SchemaMethod, keys: List[String], mut block: CArrayBlock):
    """(lane w695) A POSITIONAL block (no names) laid in the method's DECLARED order, as the C entry reads one and
    as a generated adapter lays it: each given array at its declared array's place by its key, a declared optional
    array the call does not give absent (address 0) before a later one it gives. Was the lane's own order, so an array
    after a skipped optional one took that one's place (SingleCellData.set's categories read as indices: the first
    verify run, local-units-r9, identity.single-cell-data.categorical-obs / .text-list refused "indices has dtype
    uint8"). The arrays keyed by the method's VARIADIC last array follow every declared one before it, in the order given
    (lane w937: RNNRegressor.partial_fit(lengths=None, validation_data=(X, y, lengths)) left h_0 and c_0 out, and its
    y was read as c_0). Left as given when a key names no declared array, two keys name one that is not variadic, or the
    method has two variadic arrays, which the core parts by their counts (lane w937a: an optimizer's step(params, grads);
    its first gradient was laid one place late, behind an absent array). A few compares per call array, once per call."""
    var n = len(keys)
    var slots = List[Int](length=n, fill=-1)
    var last = -1
    var tail = 0  # (the variadic last array's items met so far: item t's place is that array's own + t)
    var moved = False
    var lists = 0
    for s in range(len(method.arrays)):  # small-loop(the method's declared arrays: a few)
        if method.arrays[s].variadic:
            lists += 1
    for q in range(n):  # small-loop(the call's block arrays: a few)
        for s in range(len(method.arrays)):  # small-loop(the method's declared arrays: a few)
            if method.arrays[s].name == keys[q]:
                slots[q] = s
                if method.arrays[s].variadic:
                    if lists > 1:
                        return
                    slots[q] += tail
                    tail += 1
                break
        if slots[q] < 0:
            return
        for p in range(q):  # small-loop(the arrays placed before this one)
            if slots[p] == slots[q]:
                return
        last = max(last, slots[q])
        moved = moved or slots[q] != q
    if not moved:
        return
    var laid = CArrayBlock()
    for s in range(last + 1):  # small-loop(the declared arrays up to the last given)
        var at = -1
        for q in range(n):  # small-loop(the call's block arrays)
            if slots[q] == s:
                at = q
        if at < 0:
            laid.lend_absent()  # an absent optional array (as `_declared_block` lays one)
            continue
        laid.lend(block.datas[at], Int(block.dtypes[at]), Int(block.ranks[at]), block.shapes[at])
    swap(laid.descs, block.descs)  # the descriptors the addresses point at move with them (their heap blocks stay)
    swap(laid, block)


def _names_block_keyword(method: SchemaMethod, arrays: List[VerifyArray]) -> Bool:
    """Whether a call array is keyed by one of `method`'s block keywords (Program.fit's "targets", vjp_if's "seeds"):
    such a block travels NAMED, as a caller passes it (src/capi/tests/smoke_dist_train.h `dtrain_program_fit`: the
    entries "arrays" then "targets"), so the C entry derives the keyword's flag and count params from the names
    (core/member_call_forms.mojo `member_call_block_keywords`). One length test for a method with no block keyword."""
    if len(method.block_items) == 0:
        return False
    for j in range(len(arrays)):  # small-loop(the call's arrays: a few)
        for b in range(len(method.block_items)):  # small-loop(the method's block keywords: one to three)
            if arrays[j].key == method.block_items[b]:
                return True
    return False


def _run_method(target: Int, method_name: String, keys: List[String], values: List[SchemaValue],
                arrays: List[VerifyArray], mut tampered: Bool, bump: Int = 1, any_dtype: Bool = False,
                keep_inout: Bool = False, named_arrays: Bool = False, digested: Bool = False) raises -> _CallDone:
    """ONE METHOD CALL of the verify, through the C functions (`_run_method_c`). Audit runtime-decisions: a call array
    keyed "exog" of a method that declares the regressors input (SCHEMA_INPUT_EXOG: a forecaster's forecast / predict)
    goes as the C caller sends it, a NAMED ARRAY value of its own rank (`_fit_keyword_value`: the form capi
    `_strided_value` makes), which the C layer takes as X (core/member_call_forms.mojo `member_call_exog`); every
    other array and call as before. `digested`: the lane digests this call's RESULT (`_CallDone.digest`). One method
    lookup and one key scan per verify call."""
    var t_entry: MemberStatePtr
    try:
        t_entry = member_state_find(target)
    except error:
        # the refusal names the call whose target is no live state (an earlier call's state output, or a make, read
        # wrongly), so the report tells it from a refusal of the call itself. Refusal path only
        raise Error(String(error) + " (the target of the verify call " + method_name + ")")
    var takes_exog = False
    if t_entry[].record.named():
        ref e = schema_estimator_ref(t_entry[].record.index)[]
        var m = schema_method_find(e, method_name)
        takes_exog = m >= 0 and (e.methods[m].inputs & SCHEMA_INPUT_EXOG) != 0
    var own_keys = keys.copy()
    var own_values = values.copy()
    if not takes_exog:
        return _run_method_c(target, method_name, own_keys^, own_values^, arrays, tampered, bump, any_dtype,
                             keep_inout, named_arrays, digested)
    var rest = List[VerifyArray]()
    for j in range(len(arrays)):  # small-loop(the call's arrays: a few)
        if arrays[j].key == "exog" and arrays[j].dtype >= 0:
            own_keys.append(String("exog"))
            own_values.append(_fit_keyword_value(arrays[j], Int(arrays[j].bytes.unsafe_ptr())))
        else:
            rest.append(arrays[j].copy())
    return _run_method_c(target, method_name, own_keys^, own_values^, rest, tampered, bump, any_dtype, keep_inout,
                         named_arrays, digested)


def _run_method_c(target: Int, method_name: String, var keys: List[String], var values: List[SchemaValue],
                  arrays: List[VerifyArray], mut tampered: Bool, bump: Int, any_dtype: Bool, keep_inout: Bool,
                  named_arrays: Bool, digested: Bool) raises -> _CallDone:
    """ONE METHOD CALL of the verify THROUGH mojolearn_member_call_named, as a caller makes it with no dsts and a
    RESULT asked (core/verify_c.mojo `verify_c_call`): the method's operation and query (its fit output for a FIT), X
    and y as the call's own words, every other array in the ARRAY BLOCK (a C54 method's in the declared order with no
    names; a method whose arrays the caller names with their names; an array of dtype -1 is an absent optional one,
    address 0; VERIFY_FILL_RAMP filled by the ramp over its shape; a CSR array its descriptor), the values as named
    values. The call's RESULT fields are copied and the RESULT freed (mojolearn_result_free); the states it made are
    read from its RESULT (`_result_states`: the lane owns them). A plain fit or partial fit is mojolearn_member_fit's
    (`_run_fit_call`). `tampered` False: the first float32 word of the first array given is changed (by `bump` units:
    lane core-verify-commands), and it turns True. Once per verify call."""
    var t_entry = member_state_find(target)
    var family = t_entry[].family
    ref e = schema_estimator_ref(t_entry[].record.index)[]
    var m = schema_method_find(e, method_name)
    if m < 0:
        if refused_method_words(e.name, method_name).byte_length() > 0:
            # lane w1107: a method of the reference refused in words: the text a caller reads (capi/removed_names.mojo)
            raise Error(refused_method_error(e.name, method_name))
        raise Error("RuntimeError: " + _WORDS + e.name + " has no method " + method_name)
    ref method = e.methods[m]
    if ((method.op == MEMBER_OP_FIT or method.op == MEMBER_OP_PARTIAL_FIT) and method.fit_output == 0
            and method.query < 0 and len(method.arrays) == 0):
        # WIRING fix-classical W1 (applied by audit verify-parts, 2026-12-09; 21 lanes refused "has no method of
        # operation 3"): a lane's plain "fit" (with sample_weight, a y, a forecaster's exog) or "partial_fit" (with
        # classes) is the C library's mojolearn_member_fit, never a method call. Two compares for every other call
        return _run_fit_call(target, family, method.op, keys, values, arrays, tampered, bump,
                             e.name + "." + method_name)
    var bufs = List[List[UInt8]]()
    var ptrs = List[Int]()
    var ranks = List[Int64]()
    var shapes = List[Int]()
    var dtypes = List[Int64]()
    var extents = List[List[Int64]]()
    var skip = probe_skip(bump)  # lane w872: the arrays a later choice passes over
    for j in range(len(arrays)):  # small-loop(the call's arrays: a few)
        var bytes = arrays[j].bytes.copy()
        var dtype = arrays[j].dtype
        if dtype == VERIFY_ARRAY_CSR:
            # lane verify-in-core round 3 (sub-lane P3): a CSR array, handed as the C caller hands one (its descriptor
            # below, the dtype word MEMBER_LAYOUT_SPARSE, rank 2); the tamper moves its first stored value
            if not tampered:
                tampered = _bump_call_array(bytes, dtype, skip, bump)
            extents.append(arrays[j].shape.copy())
            ranks.append(Int64(2))
            dtypes.append(Int64(MEMBER_LAYOUT_SPARSE))
            bufs.append(bytes^)
            continue
        if dtype == VERIFY_FILL_RAMP:
            bytes = _ramp_bytes(arrays[j].shape, j)
            dtype = MEMBER_F32
        if _on_device(dtype):
            dtype = _lent_dtype(dtype)  # lane w703a: its words, moved to the device below
        # (lane w1043: what an output array holds before the run is no input: moved, it would change no answer)
        if dtype >= 0 and not tampered and arrays[j].dtype != VERIFY_ARRAY_PROGRAM_OUTPUT:
            tampered = _bump_call_array(bytes, dtype, skip, bump)
        extents.append(arrays[j].shape.copy() if dtype >= 0 else List[Int64]())
        ranks.append(Int64(len(arrays[j].shape)) if dtype >= 0 else Int64(0))
        dtypes.append(Int64(dtype) if dtype >= 0 else Int64(MEMBER_F32))
        bufs.append(bytes^)
    if not tampered and any_dtype:
        # lane verify-in-core round 2 (sub-lane P): the marked call (VerifyCall.tamper) gave no float32 word: the first
        # word of its first numeric array of any dtype moves (an int32 token id + bump)
        for j in range(len(bufs)):  # small-loop(the call's arrays: a few)
            var width = _element_width(Int(dtypes[j]))
            if arrays[j].dtype >= 0 and width > 0 and len(bufs[j]) >= min(width, 8):
                _bump_bytes(bufs[j], width, bump, Int(dtypes[j]))
                tampered = True
                break
    var descs = List[List[Int64]]()  # lane verify-in-core round 3: the CSR arrays' descriptors (none for every other)
    var lent = _LentArrays()  # lane w703a: the call's device vectors (none for every other)
    for j in range(len(bufs)):  # small-loop(the call's arrays): addresses once the lists stop growing
        if arrays[j].dtype == VERIFY_ARRAY_CSR:
            descs.append(_csr_words_of(Int(bufs[j].unsafe_ptr()), len(bufs[j]), extents[j], arrays[j].key))
            ptrs.append(Int(descs[len(descs) - 1].unsafe_ptr()))  # a list's words never move when the outer list grows
            shapes.append(Int(extents[j].unsafe_ptr()))
            continue
        if _on_device(arrays[j].dtype):
            # lane w703a: the words (moved by the tamper above) on the device, as a DLPack tensor; the host array where no
            # device array can be lent
            var tensor = _lend_in(Int(bufs[j].unsafe_ptr()), extents[j], _lent_how(arrays[j].dtype), lent,
                                  0 if arrays[j].dtype == VERIFY_ARRAY_IN_PLACE_I32 else 2)
            if tensor != 0:
                lent.at.append(j)
                ptrs.append(tensor)
                ranks[j] = Int64(0)
                shapes.append(0)
                dtypes[j] = Int64(VERIFY_C_LAYOUT_DLPACK)
                if _of_program(arrays[j].dtype):
                    lent.program = True
                    if arrays[j].dtype == VERIFY_ARRAY_PROGRAM_OUTPUT:
                        dtypes[j] = Int64(VERIFY_C_LAYOUT_DLPACK | VERIFY_C_ARRAY_INOUT)
                continue
            if _of_program(arrays[j].dtype):
                # lane w1043: a test of the device run is never served by a host run (`_program_device_absent` left it out)
                raise Error("RuntimeError: " + _WORDS + e.name + "." + method_name + ": this library can lend no device array")
        var absent = arrays[j].dtype < 0 and arrays[j].dtype != VERIFY_FILL_RAMP and not _on_device(arrays[j].dtype)
        ptrs.append(0 if absent else Int(bufs[j].unsafe_ptr()))
        shapes.append(0 if absent else Int(extents[j].unsafe_ptr()))
    var x = 0  # the call's X and y as a caller hands them (0: none): address, rows x cols, dtype word, X's steps
    var x_rows = 0
    var x_cols = 0
    var x_dtype = MEMBER_F32
    var x_steps = 0
    var y = 0
    var y_rows = 0
    var y_cols = 0
    var y_dtype = MEMBER_F32
    # lane verify-in-core round 2 (sub-lane P): a method that declares NO array block reads its data as X and y (the
    # byte language models' train_step / logits on int32 ids "X:given[b,l]"): a call array keyed "X" or "y" is that
    # input (rank 1: X one row of n, y n x 1; rank 2: rows x cols; rank 3 (an X of n sequences of t steps of f): n x t*f
    # with t steps, as the fixture fit hands a sequence X), in its own dtype, as the C caller gives it, never a block entry
    # WIRING fix-classical W4 (applied by audit verify-parts, 2026-12-09; 3 ANN filter lanes: X handed in the block, "Found
    # array with 0 sample(s)"): also a method that DECLARES a block (a search's `filter`) takes "X" and "y" as call.x /
    # call.y when its block does not name them; an array the block names stays in the block. Was: only a method with
    # no block. WIRING fix-neural W4 (8 lanes, Sequential.predict / fit: "X has a different feature count") merged with
    # it: the method must DECLARE the input (SCHEMA_INPUT_X / SCHEMA_INPUT_Y) for a block method to take it as call.x /
    # call.y (an array keyed "X" of a block that reads no X stays a block entry, as before); rank 4 .. 8 X is n x the
    # product of its sample axes. One name compare per declared array per call array (a few), once per verify call
    var block_at = List[Int]()
    var xy = False
    var no_block = len(method.arrays) == 0
    var takes_x = no_block or (method.inputs & SCHEMA_INPUT_X) != 0
    var takes_y = no_block or (method.inputs & SCHEMA_INPUT_Y) != 0
    # A method that declares the sample weights input (a score's sample_weight) takes a rank-1 array keyed
    # "sample_weight" as the call's own weights words, as a caller passes them (python_capi `_w_in`: weights, rows,
    # dtype beside X and y); the C entry refuses it in an array block of a method that declares none ("takes no array
    # block ... pass X, y and the weights"). An array the block names stays a block entry
    var takes_w = (method.inputs & SCHEMA_INPUT_WEIGHTS) != 0
    var weights = 0
    var weights_len = 0
    var weights_dtype = MEMBER_F32
    if takes_x or takes_y or takes_w:
        for j in range(len(arrays)):  # small-loop(the call's arrays: a few)
            if (takes_w and arrays[j].key == "sample_weight" and ptrs[j] != 0 and len(extents[j]) == 1
                    and (no_block or not _block_names(method, arrays[j].key))):
                weights = ptrs[j]
                weights_len = Int(extents[j][0])
                weights_dtype = Int(dtypes[j])
                xy = True
            elif (((arrays[j].key == "X" and takes_x) or (arrays[j].key == "y" and takes_y)) and ptrs[j] != 0
                    and len(extents[j]) >= 1 and len(extents[j]) <= 8
                    and (no_block or not _block_names(method, arrays[j].key))):
                # a rank-1 X is ONE row (a text's bytes, a sequence's ids: "X:given[1,n]"); a rank-1 y is a column
                var rows = Int(extents[j][0])
                var cols = Int(extents[j][1]) if len(extents[j]) >= 2 else 1
                var t = 0
                if len(extents[j]) == 3:
                    t = cols
                    cols = t * Int(extents[j][2])
                elif len(extents[j]) > 3:
                    for a in range(2, len(extents[j])):  # small-loop(the sample's axes: at most 7)
                        cols *= Int(extents[j][a])
                if len(extents[j]) == 1 and arrays[j].key == "X":
                    rows = 1
                    cols = Int(extents[j][0])
                if arrays[j].key == "X":
                    x = ptrs[j]
                    x_rows = rows
                    x_cols = cols
                    x_dtype = Int(dtypes[j])
                    x_steps = t
                else:
                    y = ptrs[j]
                    y_rows = rows
                    y_cols = cols
                    y_dtype = Int(dtypes[j])
                xy = True
            else:
                block_at.append(j)
    # THE ARRAY BLOCK (every array the call's X and y did not take): the call's own words, in the lane's order
    var block = CArrayBlock()
    var bkeys = List[String]()  # (lane w695) each block entry's key, for the declared order below
    for j in range(len(arrays)):  # small-loop(the call's arrays: a few)
        var in_block = True
        if xy:
            in_block = False
            for q in range(len(block_at)):  # small-loop(the call's other arrays)
                if block_at[q] == j:
                    in_block = True
        if not in_block:
            continue
        block.lend(ptrs[j], Int(dtypes[j]), Int(ranks[j]), shapes[j])
        bkeys.append(arrays[j].key.copy())
    # lane verify-in-core round 2 (sub-lane P): a method that declares no array block but is given arrays reads them BY
    # NAME (an optimizer's load_state_dict of state_dict's named arrays, "named": true): the arrays' keys as the C
    # caller's names (array_keys); every other block is positional, in the method's declared order (array_keys NULL)
    # audit deleted-doors-audit: also a call that says "named_arrays" to a method whose arrays the caller names
    # (VerifyCall.named_arrays: ImportedProgram.run's inputs by name, in an order other than the declared one)
    # A call whose arrays a block keyword names (Program.fit / fit_if's targets, vjp_if's seeds) is named too: the C
    # entry derives the keyword's flag from the block's names and refuses the flag given as a value ("targets is
    # derived from the call's array block; do not give it"), so the lane gives the array, never the flag
    if ((len(method.arrays) == 0 or (named_arrays and method.arrays_named) or _names_block_keyword(method, arrays))
            and len(block.datas) > 0):
        for j in range(len(arrays)):  # small-loop(the call's arrays: a few)
            var in_block = True
            if xy:
                in_block = False
                for q in range(len(block_at)):  # small-loop(the call's other arrays)
                    if block_at[q] == j:
                        in_block = True
            if in_block:
                block.keys.append(arrays[j].key.copy())
    if len(block.keys) == 0 and len(method.arrays) > 0 and len(block.datas) > 0:
        _declared_order(method, bkeys, block)
    # (audit runtime-decisions: the regressors given by name, `_run_method`, are taken as X by the C layer itself:
    # capi `_call_named_body` -> core/member_call_forms.mojo `member_call_exog`; lane fix-verify: its output is then
    # sized and kept by the core, as for every call that asks a RESULT)
    var name = e.name + "." + method_name
    if (method.op == MEMBER_OP_FIT or method.op == MEMBER_OP_PARTIAL_FIT) and method.fit_output == 0 and method.query < 0:
        # WIRING fix-neural W6 (applied by audit verify-parts, 2026-12-09; identity.sequence-composed-losses-4.*): a
        # plain fit of a method that DECLARES an array block (a fit without one is `_run_fit_call`'s) through
        # mojolearn_member_call_named, the fit entry that takes an array block: x / y as this call gave them (y as
        # given, routed by the core: MOJOLEARN_CLASSES_GIVEN), the block, the call's values as the fit keywords
        var fit_result = verify_c_call(family, target, method.op, x, x_rows, x_cols, x_dtype, y, y_rows, y_cols,
                                       y_dtype, weights, weights_len, weights_dtype, keys, values, block.keys,
                                       block.datas, block.ranks, block.shapes, block.dtypes, 0, 0, 0, 0,
                                       x_steps << VERIFY_C_X_STEPS_SHIFT)
        verify_c_result_free(fit_result)
        _ = len(extents)  # the fit read the arrays through the block's words: alive past it (AGENTS.md part 6)
        _ = len(descs)
        _ = len(lent.handles)
        var fitted = _CallDone(List[Int](), List[ResultArray](), name^)
        swap(fitted.bufs, bufs)  # HELD VIEWS (fix-neural W3)
        return fitted^
    # THE CALL: no dst, a RESULT asked: every output sized and kept by the core under the method's output names (a
    # state output: the RESULT field of its name, the state the lane now owns; the value word as the caller reads it,
    # `_value_scalars`)
    var value_word = List[UInt8](length=8, fill=UInt8(0))
    if lent.stream != 0:
        # lane w1043: the second stream that writes an input, as the caller hands it to the run
        keys.append(String("stream"))
        values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(lent.stream), Int64(lent.stream), String("")))
    var result = 0
    var crossed = handoff_crossings() if len(lent.at) > 0 else 0  # lane w1452: `_held_in_place`
    try:
        result = verify_c_call(family, target, method.op, x, x_rows, x_cols, x_dtype, y, y_rows, y_cols, y_dtype,
                               weights, weights_len, weights_dtype, keys, values, block.keys, block.datas, block.ranks,
                               block.shapes, block.dtypes, 0, 0, 0, 0, _method_flags(method, x_steps),
                               Int(value_word.unsafe_ptr()))
    except error:
        if lent.program:
            _refused_run_ended(arrays, bufs, lent)
        raise error^
    _ = len(value_word)  # written through its address by the call (AGENTS.md part 6)
    var kept = List[ResultArray]()
    var made = List[Int]()
    var result_digest = String("")
    var counts = List[List[Int64]]()  # lane w1043: the device memory of a Program's outputs (none for every other call)
    try:
        _held_in_place(arrays, lent, crossed, name)
        kept = _result_fields(result)
        made = _result_states(method, kept)
        var came = False  # lane w1452: an answer left the device here, so its digest is its host words' (`_call_part`)
        if len(lent.at) > 0 and not lent.program:
            came = _answers_home(result, arrays, lent, kept, name)
        if lent.program:
            # lane w1043: the outputs as host words, the core's own and then the caller's; digested as fields (`_call_part`)
            if lent.stream != 0:
                _writer_has_run(arrays, lent, "served")
            var asked = 0
            for q in range(len(lent.at)):  # small-loop(the call's device arrays: one to four)
                if arrays[lent.at[q]].dtype == VERIFY_ARRAY_PROGRAM_OUTPUT:
                    asked += 1
            _device_answer(result, asked, kept, counts)
            var given = 0
            for q in range(len(lent.at)):  # small-loop(the call's device arrays: one to four)
                var j = lent.at[q]
                if arrays[j].dtype != VERIFY_ARRAY_PROGRAM_OUTPUT:
                    continue
                var shape = List[Int](capacity=len(extents[j]))
                for d in range(len(extents[j])):  # small-loop(the output's axes)
                    shape.append(Int(extents[j][d]))
                kept.append(result_shaped("output" + String(given), MEMBER_F32, shape,
                                          _read_back(lent.handles[q], len(bufs[j]))))
                given += 1
            if given > 0:
                # the caller's own outputs under the names a run on host arrays answers (the list "outputs" of "outputs.<k>"
                # with its nesting fields: core/member_host_door.mojo makes that answer by this same function). The digest
                # reads names and values, so under "output<k>" it could not be the host run's whatever the values were
                member_result_per_output_list(kept, method.per_output)
        elif digested and result != 0 and not keep_inout and len(made) == 0 and not came:
            # the lane digests this call's RESULT whole: read as its caller reads it (mojolearn_result_digest)
            result_digest = verify_c_result_digest(result, name)
    except error:
        verify_c_result_free(result)
        _ = len(counts)  # (the RESULT's free wrote its words through their addresses)
        _free_held(made)
        raise error^
    verify_c_result_free(result)
    _device_memory_back(counts)
    if keep_inout:
        # lane verify-in-core round 2 (VerifyCall.keep_inout; the old zero_grad lanes): each declared INOUT array as the
        # call left it, a RESULT field named by the array (its bytes in the call's own buffer)
        var n_decl = len(method.arrays)
        for j in range(len(bufs)):  # small-loop(the call's arrays: a few)
            # a variadic last array (zero_grad's grads) names every array from its place on
            var s = j if j < n_decl else n_decl - 1
            if s < 0 or (j >= n_decl and not method.arrays[s].variadic):
                continue
            if method.arrays[s].role != SCHEMA_ARRAY_INOUT or ptrs[j] == 0:
                continue
            var rank = len(extents[j])
            var rows = Int(extents[j][0]) if rank >= 1 else 1
            var cols = 0
            if rank >= 2:
                cols = 1
                for d in range(1, rank):  # small-loop(the array's extents)
                    cols *= Int(extents[j][d])
            var word = Int(dtypes[j])
            for q in range(len(lent.at)):  # small-loop(the call's device arrays: one to four)
                if lent.at[q] == j:
                    # lane w703b: written where it lies, on the device: its words read back into the call's buffer
                    _ = _lend_ask(Int(bufs[j].unsafe_ptr()), len(bufs[j]) // 4, lent.handles[q], VERIFY_LEND_COPY)
                    word = MEMBER_F32
            kept.append(ResultArray(method.arrays[s].name + String(j), word, min(rank, 2), rows, cols, bufs[j].copy()))
    _ = len(bufs)  # the call read the arrays through the block's words: alive past it (AGENTS.md part 6)
    _ = len(extents)
    _ = len(descs)  # lane verify-in-core round 3: the CSR descriptors the call read
    _ = len(lent.handles)  # lane w703a: the device vectors live past the call and its reads, then are freed
    var scalars = _value_scalars(method, kept, value_word)
    var done = _CallDone(made^, kept^, name^)
    swap(done.digest, result_digest)
    swap(done.bufs, bufs)  # HELD VIEWS (W3): the caller keeps these bytes until the lane's calls end; a swap, no copy
    swap(done.scalars, scalars)
    return done^


def _fill_extent(text: String, keys: List[String], values: List[Int], what: String) raises -> Int64:
    """One symbolic extent of a schema array ("2*d_inner+256+nheads"): a sum of products of integers and the fill's
    named words. A name the fill does not give is refused in words naming it (the lane's REFUSED outcome, never a
    guess). Once per filled extent."""
    var total = 0
    var terms = text.split("+")
    for t in range(len(terms)):  # small-loop(the terms of one extent: a few)
        var product = 1
        var factors = String(terms[t]).split("*")
        for f in range(len(factors)):  # small-loop(the factors of one term: one or two)
            var word = String(String(factors[f]).strip())
            var known = -1
            for k in range(len(keys)):  # small-loop(the fill's words: a few)
                if keys[k] == word:
                    known = values[k]
                    break
            if known < 0:
                try:
                    known = Int(atol(word))
                except:
                    raise Error("RuntimeError: " + _WORDS + what + ": the fill gives no word '" + word
                        + "' (conformance_verify arrays.words must name every symbol of the method's shapes)")
            product *= known
        total += product
    return Int64(total)


def _fill(handle: Int, method_name: String, rule: Int, keys: List[String], values: List[Int]) raises:
    """THE FILL (contract B7; lane NN3's form): method `method_name` of the state `handle` called right after NEW with
    every declared array of its block filled by rule `rule` (VERIFY_FILL_NN3_RAMP: the ramp over the array's schema
    shape, SchemaArray.shape, evaluated over the fill's words `keys` / `values`); an optional array with no stated shape
    is given absent. Never tampered (the lane's later call reads the tampered word). Once per filled state."""
    if rule != VERIFY_FILL_NN3_RAMP:
        raise Error("RuntimeError: " + _WORDS + "fill rule " + String(rule) + " is not known")
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var m = schema_method_find(e, method_name)
    if m < 0:
        raise Error("RuntimeError: " + _WORDS + e.name + " has no method " + method_name)
    ref declared = e.methods[m].arrays
    var arrays = List[VerifyArray](capacity=len(declared))
    for j in range(len(declared)):  # small-loop(the method's declared arrays: a handful)
        ref spec = declared[j]
        if spec.optional:
            # lane rt4-neural (smoke 3347bc5613: "CausalLM: q_proj.bias is present but its option is off"): an
            # OPTIONAL array is given only when the fill's words name it (`"gate_proj.weight": 1`: a gated MLP's
            # gate), else absent, as a caller loads only the tensors its options use; the product refuses a tensor
            # whose option is off. One scan of the fill's words per optional array, once per filled state
            var named = False
            for k in range(len(keys)):  # small-loop(the fill's words: a handful)
                if keys[k] == spec.name and values[k] != 0:
                    named = True
                    break
            if not named:
                arrays.append(VerifyArray(spec.name.copy(), -1, List[Int64](), List[UInt8]()))
                continue
        if len(spec.shape) == 0:
            raise Error("RuntimeError: " + _WORDS + e.name + "." + method_name + " array '" + spec.name
                + "' states no shape for the fill (GEN writes SchemaArray.shape)")
        var shape = List[Int64](capacity=len(spec.shape))
        for d in range(len(spec.shape)):  # small-loop(the array's extents)
            shape.append(_fill_extent(spec.shape[d], keys, values, e.name + "." + method_name))
        arrays.append(VerifyArray(spec.name.copy(), VERIFY_FILL_RAMP, shape^, List[UInt8]()))
    var tampered = True
    var done = _run_method(handle, method_name, List[String](), List[SchemaValue](), arrays, tampered)
    _free_held(done.made)  # a fill answers `self`: any state it made is not the lane's


def _call_ref(lane: VerifyLane, param: String) -> Bool:
    """lane rt4-neural: whether a lane reference names a param of the lane's CALL method that its estimator's
    construction does not take (an nn3 "refs_call", tools/ops/gen_verify_table.py `verify_lane_lines`: lowered into
    `lane.refs` beside the construction's own). Once per reference of a lane with a call."""
    if lane.call_method.byte_length() == 0:
        return False
    try:
        var index = _class_index(_lane_index(lane))
        if index < 0:
            return False
        ref e = schema_estimator_ref(index)[]
        for p in range(len(e.params)):  # small-loop(the estimator's construct params)
            if e.params[p].name == param:
                return False
        var m = schema_method_find(e, lane.call_method)
        if m < 0:
            return False
        for p in range(len(e.methods[m].params)):  # small-loop(the call method's params)
            if e.methods[m].params[p].name == param:
                return True
    except:
        return False
    return False


def _has_call_refs(lane: VerifyLane) -> Bool:
    """lane rt4-neural: whether any reference of the lane is its call's (`_call_ref`). No scan for a lane without
    references or without a call."""
    if len(lane.refs) == 0 or lane.call_method.byte_length() == 0:
        return False
    for r in range(len(lane.refs)):  # small-loop(the lane's references: a few)
        if _call_ref(lane, lane.refs[r].param):
            return True
    return False


def _estimator_state(lane: VerifyLane, mut held: List[Int], tamper: Bool = False) raises -> Int:
    """The lane's estimator made by name with its construct values and minted into the state table (`_made`): its
    handle. Lane VERIFY-COVER: the lane's earlier states first (`lane.makes`, in order, each with its references to
    the ones before it; their handles appended to `held`, which the caller frees, also when this raises), then its own
    construction with its references, then its grid entries. Lane w110-verify-c-interface: every step through the C
    functions, as a caller makes it: the earlier states and the lane's own through the C construction (the references
    as handles), its fill through mojolearn_member_call_named and its grid through mojolearn_estimator_grid."""
    _makes(lane, held, False, List[VerifyArray]())
    # WIRING fix-neural W2 (applied by audit verify-parts; 13 file lanes, smoke 2afcec3334): the construction's
    # "{verify_dir}" texts name the lane's scratch files (`_lane_files` wrote them), as a make's and a call's values do;
    # one copy per construction
    var own_values = _scratch_values(lane.values)
    var handle = 0
    if not lane.shards and _has_call_refs(lane):
        # lane rt4-neural (smoke 3347bc5613: "Mamba1Block.__init__() got an unexpected keyword argument 'state'"): a
        # reference the lane's CALL takes (an nn3 "refs_call": forward's state) is the call's keyword (`_call_digest`),
        # never a construction value. One scan for a lane with references; none for every other lane
        var own = List[VerifyRef]()
        for r in range(len(lane.refs)):  # small-loop(the lane's references: a few)
            if not _call_ref(lane, lane.refs[r].param):
                own.append(lane.refs[r].copy())
        handle = _made_with(lane.estimator if lane.estimator.byte_length() > 0 else lane.name, lane.keys, own_values,
                            own, held)
    elif lane.shards:
        # lane nn1b: a BatchSource lane: the light shard fixture written (a tamper run: one record one step longer),
        # its directory the construction's `path`
        var keys = lane.keys.copy()
        var values = own_values.copy()
        keys.append(String("path"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, batch_source_light_write(lane.name, tamper)))
        handle = _made_with(lane.estimator if lane.estimator.byte_length() > 0 else lane.name, keys, values,
                            lane.refs, held)
    elif lane.estimator.byte_length() > 0:
        handle = _made_with(lane.estimator, lane.keys, own_values, lane.refs, held)
    else:
        handle = _made_with(lane.name, lane.keys, own_values, lane.refs, held)
    if lane.fill_method.byte_length() > 0:
        # contract B7: the lane's own state's FILL (lane NN3: its weights by load_state_dict), right after NEW
        try:
            _fill(handle, lane.fill_method, lane.fill_rule, lane.fill_keys, lane.fill_values)
        except error:
            _free_handle(handle)
            raise error^
    if len(lane.grid) > 0:
        try:
            for g in range(len(lane.grid)):  # small-loop(the search's grid entries: a few)
                verify_c_grid(handle, lane.grid[g].which, lane.grid[g].key, lane.grid[g].values)
        except error:
            _free_handle(handle)
            raise error^
    return handle


# lane wire-core2: lane p1b2's `_make_fit_fixture` (the same fit as `_fit_make`, by name) removed: one fixture fit
def _make_fit_arrays(handle: Int, lane: VerifyLane, arrays: List[VerifyArray]) raises:
    """A FITTED make of a function lane (lane p1b2, VerifyMake.fit; the estimator-case form's `prefit`,
    capi/tests/function_estimator_cases_p1a.json): the state's plain fit on the lane's arrays "X" (n x d, when given
    at rank 2) and "y" (as given: a classifier's labels encoded by the fit, MOJOLEARN_CLASSES_LABELS), through
    mojolearn_member_fit as a caller fits it. The function call then runs on that fitted state. Once per such make."""
    var x_at = -1
    var y_at = -1
    for k in range(len(arrays)):  # small-loop(the lane's arrays: a few)
        if arrays[k].key == "X":
            x_at = k
        elif arrays[k].key == "y":
            y_at = k
    var entry = member_state_find(handle)
    var x = 0
    var x_rows = 0
    var x_cols = 0
    var x_dtype = MEMBER_F32
    if x_at >= 0 and len(arrays[x_at].shape) == 2 and Int(arrays[x_at].shape[0]) > 0:
        x = Int(arrays[x_at].bytes.unsafe_ptr())
        x_rows = Int(arrays[x_at].shape[0])
        x_cols = Int(arrays[x_at].shape[1])
        x_dtype = arrays[x_at].dtype
    var y = 0
    var y_rows = 0
    var y_cols = 0
    var y_dtype = MEMBER_F32
    var classes = 0
    if y_at >= 0 and len(arrays[y_at].shape) >= 1 and Int(arrays[y_at].shape[0]) > 0:
        y = Int(arrays[y_at].bytes.unsafe_ptr())
        y_rows = Int(arrays[y_at].shape[0])
        y_cols = Int(arrays[y_at].shape[1]) if len(arrays[y_at].shape) == 2 else 1
        y_dtype = arrays[y_at].dtype
        if (entry[].record.mask & MEMBER_CAN_CLASSIFIER) != 0:
            classes = MEMBER_CLASSES_LABELS
    verify_c_fit(entry[].family, handle, x, x_rows, x_cols, x_dtype, y, y_rows, y_cols, y_dtype, 0, 0, MEMBER_F32,
                 classes, 0, List[String](), List[SchemaValue]())
    _ = len(arrays)  # read through their addresses during the fit: alive past it (AGENTS.md part 6)


def _roundtrip_check(lane_name: String, handle: Int) raises:
    """lane verify-in-core (2026-12-08; the old Python verify's per-lane `model` part): the fitted state `handle`
    written to its model file THROUGH mojolearn_model_save, read back THROUGH mojolearn_model_load_as (a new state on
    this library's column), as a caller saves and loads it, and the loaded state's MODEL FILE DIGEST compared with the
    fitted state's: a model file that does not carry the fitted state is refused in words, naming the attributes that
    differ. The loaded state is freed on every path. Once per such lane, on the verify's own thread (a load takes the
    process lock: a pool lane's round trip runs after the pool, `verify_run_roundtrip`).

    lane verify-parts (2026-12-09): the compare is core/member_digest.mojo `member_file_digest` (the fitted attributes,
    held and nested states; not the settings; not the attributes the file does not hold, the loaded state's
    `absent_attributes`). INTERNAL: no public function answers that digest (it is this check's own measure of what a
    file must carry; the save, the load and the second save are the public functions). Before, it compared `digest_`,
    which hashes the settings: a model file holds its format's hyperparameters, resolved (PCA:
    n_components=<n_components_>, never the fit's None), so every lane of a class with a model file and a resolved or
    unsaved setting was refused (258 lanes of the smoke at 2afcec3334)."""
    var entry = member_state_find(handle)
    var family = entry[].family
    var fitted = verify_c_digest(family, handle)
    # the old generic-digest-<group> lanes: the fitted state's digest is the same when read twice
    var twice = verify_c_digest(family, handle)
    if twice != fitted:
        raise Error("ValueError: " + _WORDS + lane_name + ": the fitted state's digest moves between two reads ("
            + fitted + ", then " + twice + ")")
    var bytes = List[UInt8]()
    try:
        bytes = verify_c_saved_bytes(family, handle, False)
    except error:
        # a class with no model file, or a configuration its save documents as having none, has nothing to round
        # trip; every other refusal of a save is the lane's (`archive_save_settings_refused`: exact words, class by
        # class; core/member_meta_archive.mojo, shared with the hand-over's fallback). A FITTED estimator always has a
        # model file (`meta_walk_class`; lane w723: over 100 classes had none and were passed over here)
        var missing = (entry[].record.fitted and entry[].record.role != SCHEMA_ESTIMATOR_SPEC
                       and String(error).endswith("object has no attribute 'save'"))
        # (a configuration the class's own format does not hold is saved as the state's walk: refused here, it is lost)
        if (not missing and archive_save_settings_refused(String(error), entry[].record)
                and not archive_walk_serves(String(error), entry[].record)):
            return
        raise error^
    var loaded_family = 0
    # a model file holds no device (one saved on a GPU opens on a computer without one): a caller who wants the CPU says
    # device='cpu' at the load, as he did at the construction
    var loaded = verify_c_loaded(bytes, String(""), False, loaded_family,
                                 VERIFY_C_DEVICE_CPU if column_forward_owned(entry[].library) else VERIFY_C_DEVICE_DEFAULT)
    var again = MemberFileDigest(String(""))
    var want = MemberFileDigest(String(""))
    var resaved = List[UInt8]()
    try:
        var found = member_state_find(loaded)
        var skip = found[].record.absent_attributes.copy()
        # audit verify-parts J (2026-12-09): an attribute a file declares NOT HELD is skipped by the digest only where
        # the class's documented load contract says the file does not hold it (`_documented_not_held`); any other
        # declaration is a fitted attribute the file lost, refused here. One small table read per declared name
        for k in range(len(skip)):  # small-loop(the attributes a loaded file declares not held: a few)
            if not _documented_not_held(found[].record.name, skip[k]):
                raise Error("ValueError: " + _WORDS + lane_name + ": the model file of " + found[].record.name
                    + " declares '" + skip[k] + "' not held, which no documented load contract of the class lists "
                    + "as one a saved model may leave out: the file loses a fitted attribute")
        if column_forward_owned(entry[].library):
            # THE CPU ROUTE on a GPU column: the fitted state is the CPU column's library's (made with device='cpu'), so
            # its file loaded with device='cpu' must come back into that library (the load forwards), and only that
            # library's code reads its state: the file digest below (this library's member code) is the CPU column's
            # twin lane's check; the byte-for-byte second save below, through the C functions, is this one's
            if found[].library != entry[].library:
                raise Error("ValueError: " + _WORDS + lane_name + ": a model file loaded with device='cpu' "
                    + "came into library word " + String(found[].library) + ", not the CPU column's library ("
                    + String(entry[].library) + "): device='cpu' was recorded and not obeyed")
        else:
            again = member_file_digest(found[].plan, found[].record, found[].state, skip, False)
            want = member_file_digest(entry[].plan, entry[].record, entry[].state, skip, False)
        if again.whole != want.whole:
            # the failure path only: each member's own digest on both sides, to name what the file lost
            again = member_file_digest(found[].plan, found[].record, found[].state, skip, True)
            want = member_file_digest(entry[].plan, entry[].record, entry[].state, skip, True)
        elif not column_forward_owned(entry[].library) and _tagged(Int(bytes.unsafe_ptr()), len(bytes)):
            # lane w723a: a "mojolearn-meta-1" file holds the state's whole walk, so its training records (n_iter_,
            # loss_curve_, reconstruction_err_: the digest above leaves them out) come back too. A class with its own
            # format may document one as not held; this format documents none
            if (member_training_digest_hex(found[].plan, found[].record, found[].state)
                    != member_training_digest_hex(entry[].plan, entry[].record, entry[].state)):
                raise Error("ValueError: " + _WORDS + lane_name + ": the model file of " + found[].record.name
                    + " loses a training record of its fit (training_digest_ of the loaded state differs)")
        if found[].library == entry[].library and not column_forward_owned(entry[].library):
            # lane w773: each nested state the loaded state names (a pipeline's steps, a search's estimator, a kernel) is a
            # live state, and a specification answers its parameters, as the fitted state's does: refused where the load
            # freed it
            for k in range(len(found[].record.values)):  # small-loop(the loaded state's named values)
                ref v = found[].record.values[k]
                if v.kind == SCHEMA_VALUE_ESTIMATOR or v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
                    for j in range(len(v.handles)):  # small-loop(one value's nested states)
                        if v.handles[j] > 0:  # (None, 'drop', 'passthrough')
                            _ = member_state_find(Int(v.handles[j]))
                if (v.kind != SCHEMA_VALUE_ESTIMATOR or len(v.nested) == 0
                        or v.nested[0].role != SCHEMA_ESTIMATOR_SPEC or v.nested[0].index < 0):
                    continue
                ref inner = schema_estimator_ref(v.nested[0].index)[]
                if len(inner.params) > 0:
                    _ = verify_c_param_text(loaded, found[].record.keys[k] + "__" + inner.params[0].name)
        # audit verify-parts (2026-12-09): THE SETTINGS THE FILE STORES. The digest above leaves the settings out
        # (a file holds them resolved, or not at all); the loaded state saved again must write the SAME bytes as the
        # first save: every setting the format stores (resolved as the first save resolved it), every fitted block
        # and every nested member, byte for byte, with no rule of which settings resolve how. The writers are
        # deterministic (fixed ZIP header words, members in name order). A loaded state whose save refuses is the
        # lane's refusal (a model file must save again). Once per lane, never on a fit or a call
        resaved = verify_c_saved_bytes(loaded_family, loaded, False)
    except error:
        _free_handle(loaded)
        raise error^
    _free_handle(loaded)
    if again.whole != want.whole:
        raise Error("ValueError: " + _WORDS + lane_name + ": the model file's save and load answer digest "
            + again.whole + ", the fitted state " + want.whole + " (" + _file_digest_diff(want, again) + ")")
    if len(resaved) != len(bytes):
        raise Error("ValueError: " + _WORDS + lane_name + ": the model file saved again from its loaded state holds "
            + String(len(resaved)) + " bytes, the first save " + String(len(bytes))
            + " (a setting or member the file stores does not come back from its load)")
    for i in range(len(bytes)):  # small-loop(the model file's bytes, once per lane; a verify check, never a call)
        if resaved[i] != bytes[i]:
            raise Error("ValueError: " + _WORDS + lane_name + ": the model file saved again from its loaded state "
                + "differs from the first save at byte " + String(i) + " of " + String(len(bytes))
                + " (a setting or member the file stores does not come back from its load)")
    _ = len(bytes)  # the load read these bytes and the compare above reads them: alive past both (AGENTS.md part 6)
    if _blob_roundtrip(entry[].record.name):
        _walk_roundtrip(lane_name, handle)


def _blob_roundtrip(name: String) -> Bool:
    """A class whose SAVED STATE (every adapter's pickle: the state blob) makes the round trip beside its model file:
    AutoARIMA, verify's one execution of mojolearn_state_save and mojolearn_state_load."""
    return name == "AutoARIMA"


def _walk_roundtrip(lane_name: String, handle: Int) raises:
    """lane doors-data P8: the fitted state `handle` saved as its STATE BLOB through mojolearn_state_save (every
    language's saved state: the walk of its blocks), loaded through mojolearn_state_load (NEW, every block IMPORTed)
    as a caller restores it, and the loaded state's MODEL FILE DIGEST (`member_file_digest`) compared with the fitted
    state's, refused in words naming what differs. The loaded state is freed on every path. Once per such lane, never
    on a fit or a call."""
    var entry = member_state_find(handle)
    var bytes = verify_c_saved_bytes(entry[].family, handle, True)
    var loaded_family = 0
    var loaded = verify_c_loaded(bytes, String(""), True, loaded_family)
    var again = MemberFileDigest(String(""))
    var want = MemberFileDigest(String(""))
    try:
        var found = member_state_find(loaded)
        var skip = List[String]()
        again = member_file_digest(found[].plan, found[].record, found[].state, skip, False)
        want = member_file_digest(entry[].plan, entry[].record, entry[].state, skip, False)
        if again.whole != want.whole:
            again = member_file_digest(found[].plan, found[].record, found[].state, skip, True)
            want = member_file_digest(entry[].plan, entry[].record, entry[].state, skip, True)
    except error:
        _free_handle(loaded)
        raise error^
    _free_handle(loaded)
    _ = len(bytes)  # read by the load through its address
    if again.whole != want.whole:
        raise Error("ValueError: " + _WORDS + lane_name + ": the saved state's walk (save, load) answers digest "
            + again.whole + ", the fitted state " + want.whole + " (" + _file_digest_diff(want, again) + ")")


def _documented_not_held(name: String, attr: String) -> Bool:
    """audit verify-parts J (2026-12-09): the attributes a class's model file DOCUMENTS as not held (its load sets
    none of them, as the Python package's load did), exactly, by class, with the load body that declares each:
      AgglomerativeClustering  children_, distances_, n_boruvka_rounds_, n_connected_components_, linkage_matrix_
                               (dbscan/archive_member_density.mojo, its load)
      IsolationForest          estimators_features_, estimators_samples_ (xtrees/archive_member_trees.mojo
                               `archive_load_iforest`, format 2)
      SpectralClustering       embedding_, affinity_matrix_, n_features_in_ (the last only without saved training rows;
                               spectral/archive_member_spectral.mojo)
      HDBSCAN                  probabilities_ (dbscan/archive_member_density.mojo)
      RandomForest*, ExtraTrees*, DecisionTree*, ExtraTree*   feature_importances_, oob_score_, oob_decision_function_,
                               oob_prediction_ (xtrees/archive_member_trees.mojo `archive_load_forest`,
                               ensemble/host_forest_admit.mojo)
      GradientBoosting, OrderedRMSE, ExperimentalTwoLevelFeatureFreq   learning_rate_, fit_loop_
                               (gbdt/archive_member_gbdt.mojo `archive_load_gbdt`)
      GradientBoostingClassifier, GradientBoostingRegressor   fit_loop_ (the same load)
      LogisticRegression       n_iter_, objective_, retcode_ (glm/archive_member_linear.mojo)
      UMAP                     a_, b_, _knn_indices, _knn_dists, _sigmas, _rhos
                               (umap/archive_member_manifold.mojo)
      TruncatedSVD             explained_variance_, explained_variance_ratio_ (x_decomp/archive_member_decomp.mojo)
    A new not_held declaration in a load body is added here in the same change, or verify refuses it. Once per
    declared name of a round trip."""
    if name == "AgglomerativeClustering":
        # (lane w695) linkage_matrix_ is built from children_ and distances_, which the file does not hold
        return (attr == "children_" or attr == "distances_" or attr == "n_boruvka_rounds_"
                or attr == "n_connected_components_" or attr == "linkage_matrix_")
    if name == "IsolationForest":
        # (lane w695) regenerated from the fit's draw at the read, which no model file holds
        # (xtrees/archive_member_trees.mojo `archive_load_iforest`; core/schema/isolation_forest.json)
        return attr == "estimators_features_" or attr == "estimators_samples_"
    if name == "SpectralClustering":
        return attr == "embedding_" or attr == "affinity_matrix_" or attr == "n_features_in_"
    if name == "HDBSCAN":
        # (audit w530-t16a: minimum_spanning_tree_ is held by `mojolearn-hdbscan-4`, so its load declares nothing for it)
        return attr == "probabilities_"
    if forest_file_class(name):
        return (attr == "feature_importances_" or attr == "oob_score_" or attr == "oob_decision_function_"
                or attr == "oob_prediction_")
    if name == "GradientBoosting" or name == "OrderedRMSE" or name == "ExperimentalTwoLevelFeatureFreq":
        return attr == "learning_rate_" or attr == "fit_loop_"
    if name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor":
        # lane roundtrip-trees: the same file of the same member; fit_loop_ is the fit's loop clock ([iterations,
        # milliseconds], a run record: core/schema/gbdt.json "As on GradientBoosting"), which no model file holds
        return attr == "fit_loop_"
    if name == "LogisticRegression":
        return attr == "n_iter_" or attr == "objective_" or attr == "retcode_"
    if name == "UMAP":
        # lane w530-t16: the graph's k-NN, sigmas and rhos are declared by a supplied graph's state, which never had
        # them; the file of any other fit holds the graph record, from which its loaded model builds graph_ and the four
        return (attr == "a_" or attr == "b_" or attr == "_knn_indices" or attr == "_knn_dists"
                or attr == "_sigmas" or attr == "_rhos")
    if name == "TruncatedSVD":
        return attr == "explained_variance_" or attr == "explained_variance_ratio_"
    return False


def _file_digest_diff(want: MemberFileDigest, got: MemberFileDigest) -> String:
    """The members a model file's round trip changed, for `_roundtrip_check`'s refusal: `name` (differs), `-name`
    (the loaded state lacks it), `+name` (only the loaded state has it); at most 12 named, then the count. Failure
    path only."""
    var words = List[String]()
    for i in range(len(want.names)):  # small-loop(the fitted state's members, on a failure only)
        var found = -1
        for j in range(len(got.names)):  # small-loop(the loaded state's members)
            if got.names[j] == want.names[i]:
                found = j
                break
        if found < 0:
            words.append("-" + want.names[i])
        elif got.parts[found] != want.parts[i]:
            words.append(want.names[i].copy())
    for j in range(len(got.names)):  # small-loop(the loaded state's members, on a failure only)
        var found = False
        for i in range(len(want.names)):  # small-loop(the fitted state's members)
            if want.names[i] == got.names[j]:
                found = True
                break
        if not found:
            words.append("+" + got.names[j])
    if len(words) == 0:
        return String("the members agree one by one: their order or count differs")
    var text = String("differs: ")
    for k in range(min(len(words), 12)):  # small-loop(at most 12 names)
        if k > 0:
            text += ", "
        text += words[k]
    if len(words) > 12:
        text += ", and " + String(len(words) - 12) + " more"
    return text^


def _params_digest(lane: VerifyLane, handle: Int, digest: String) raises -> String:
    """lane fault-arms (2026-12-09; VerifyLane.param_reads, the old get_params lanes' read part): the lane's digest
    joined with what get_params answers for its state `handle`, read as a caller reads it
    (mojolearn_estimator_get_param with its sizes and items for each named read: its kind, exact integer, float64
    word, text and elements, core/verify_c.mojo `verify_c_param_text`; mojolearn_estimator_param_names (deep False)
    for "*": the names in order), then hashed. A nested state's handle differs per run, so of a handle only the count
    is read. A read refused (an unknown name) refuses the lane. Once per such lane run, after its fit; a few names."""
    var text = digest.copy()
    for k in range(len(lane.param_reads)):  # small-loop(the lane's named reads: a few)
        ref name = lane.param_reads[k]
        if name == "*":
            text += "\n*" + verify_c_param_names(handle)
            continue
        text += "\n" + name + "=" + verify_c_param_text(handle, name)
    return sha256_hex_text(text)


#: WHEN AN ESTIMATOR LANE'S MODEL ROUND TRIP RUNS (`_estimator_digest`; VerifyLane.roundtrip). A load takes the process
#: lock (core/process_lock.mojo: mojolearn_model_load always takes it, the kind is known only once the file is read),
#: which the verify's own thread holds while it waits for its pool: a pool lane's thread cannot take it. So the round
#: trip runs on the verify's own thread: with the lane (NOW: the serial pass, a single lane's run), or, for a pool
#: lane, after the pool joined, on the fitted state the lane kept for it (LATER: `verify_run_roundtrip`); a pool lane's
#: earlier run of the same ask (the tamper's own untampered baseline) keeps nothing (SKIP).
comptime _ROUNDTRIP_NOW = 0
comptime _ROUNDTRIP_LATER = 1
comptime _ROUNDTRIP_SKIP = 2


def _estimator_digest(lane: VerifyLane, tamper: Bool, made: Int, roundtrip: Int, mut kept: Int,
                      mut judged: VerifyJudged, mut riders: VerifyRiders) raises -> String:
    """One estimator lane's digest (module note), every step through the C functions (`_estimator_state`,
    `_fixture_fit_digest`, mojolearn_member_free), its state (and its earlier makes) freed on every path. `made`: the
    lane's state already made by `_estimator_state` and not yet fitted (the pool's GIL_FREE probe hands it over: lane
    AUDIT-VERIFY, was a second construction per lane; never a lane that makes others first), taken over and freed
    here; 0: made here. `roundtrip` (_ROUNDTRIP_*): a round-trip lane run with _ROUNDTRIP_LATER answers its FITTED
    STATE in `kept`, not freed: the caller runs the round trip on it and frees it (`verify_run_roundtrip`); `kept` is
    left as it was on every other path. `judged`: THE ANSWER of its digested calls (`_calls_digest`)."""
    var index = _class_index(_lane_index(lane))
    var family = schema_estimator_ref(index)[].family if index >= 0 else -1
    var held = List[Int]()  # lane VERIFY-COVER: the lane's earlier makes (empty, no allocation, for every other lane)
    var files = List[String]()  # lane leftovers3: the lane's own files (none, no allocation, for every other lane)
    var handle = made
    if handle == 0:
        try:
            files = _lane_files(lane, tamper)
            handle = _estimator_state(lane, held, tamper)
        except error:
            _free_held(held)
            verify_scratch_remove(files)
            raise error^
    var digest = String("")
    var keep = False  # the fitted state is kept for its round trip after the pool (`roundtrip` LATER)
    try:
        # rt4 (2026-12-08): the state's OWN family, the one mojolearn_estimator_new_named answered (`_made`): a
        # construction by name may make another class's state (a from_arrays RandomForest* / ExtraTrees* state,
        # core/host_forest_admit.mojo decision (k)); the class's schema family refused it ("not a live ExtraTrees
        # state") and its free. One lookup per lane
        family = _family_of(handle)
        # lane AUDIT-VERIFY: the fixture is read inside the try (a refused fixture left the made state in the table)
        var fx = verify_fixture(lane.fixture)
        digest = _fixture_fit_digest(handle, index, lane, fx, tamper, held, judged, riders)
        if lane.roundtrip:
            # lane verify-in-core: the old `model` part, on the verify's own thread (_ROUNDTRIP_*)
            if roundtrip == _ROUNDTRIP_NOW:
                _roundtrip_check(lane.name, handle)
            elif roundtrip == _ROUNDTRIP_LATER:
                keep = True
        if len(lane.param_reads) > 0:
            # lane fault-arms: the old get_params lanes' read part (VerifyLane.param_reads); one length test elsewhere
            digest = _params_digest(lane, handle, digest)
    except error:
        _free_handle(handle)  # (its own refusal dropped: the lane's refusal is the one reported)
        _free_held(held)
        verify_scratch_remove(files)
        try:
            verify_scratch_remove(_scratch_paths(lane))  # genfix4 (dist-train W-5): the checkpoint the fit wrote
        except:
            pass  # the lane's refusal is the one reported
        raise error^
    var free_refusal = String("")
    if keep:
        kept = handle
    else:
        try:
            verify_c_free(family, handle)  # as a caller frees it; a refused free is the lane's refusal (below)
        except error:
            free_refusal = String(error)
    _free_held(held)
    verify_scratch_remove(files)
    # genfix4 (dist-train W-5): the files the lane's "{verify_dir}" values named (its fit's checkpoint_path, its calls'
    # and makes' paths), as a function lane removes them; one pass over the lane's few values
    verify_scratch_remove(_scratch_paths(lane))
    if free_refusal.byte_length() > 0:
        raise Error(free_refusal)
    return digest^


# ---- one function lane


def _probe_bytes(mut bytes: List[UInt8], width: Int, bump: Int, dtype: Int):
    """`_bump_bytes` under a later choice (lane w872): the array's little-endian words (`dtype`'s: float32 or float64
    values, a complex number's two parts, whole numbers signed or not; a float16 / bfloat16 word as its bits) moved by
    `probe_moved` (core/verify_probe.mojo), and only the words that changed written back. Once per tampered run, over a
    fixture's few dozen words, read and written byte by byte: no address is taken."""
    var single = dtype == MEMBER_F32 or dtype == 11  # F32, C64 (float32 pairs)
    var double = dtype == MEMBER_F64 or dtype == 12  # F64, C128 (float64 pairs)
    var signed = dtype == MEMBER_I32 or dtype == MEMBER_I64 or dtype == 10 or dtype == 15  # 10 I8, 15 DATETIME_NS
    var w = 4 if single else min(width, 8)
    var words = List[Float64](capacity=len(bytes) // w)
    for i in range(len(bytes) // w):  # small-loop(a light fixture's words: tens)
        var raw = UInt64(0)
        for b in range(w):  # small-loop(a word's bytes)
            raw |= bytes[i * w + b].cast[DType.uint64]() << UInt64(8 * b)
        if single:
            words.append(bitcast[DType.float32](raw.cast[DType.uint32]()).cast[DType.float64]())
        elif double:
            words.append(bitcast[DType.float64](raw))
        elif signed:
            var up = UInt64(64 - 8 * w)
            words.append((bitcast[DType.int64](raw << up) >> up.cast[DType.int64]()).cast[DType.float64]())
        else:
            words.append(raw.cast[DType.float64]())
    var moved = words.copy()
    probe_moved(moved, probe_rule(bump), probe_units(bump), not (single or double))
    for i in range(len(words)):  # small-loop(the same words)
        if moved[i] == words[i]:
            continue
        var raw: UInt64
        if single:
            raw = bitcast[DType.uint32](moved[i].cast[DType.float32]()).cast[DType.uint64]()
        elif double:
            raw = bitcast[DType.uint64](moved[i])
        else:
            raw = bitcast[DType.uint64](Int64(Int(moved[i])))
        for b in range(w):  # small-loop(a word's bytes)
            bytes[i * w + b] = ((raw >> UInt64(8 * b)) & UInt64(255)).cast[DType.uint8]()


def _bump_bytes(mut bytes: List[UInt8], width: Int, bump: Int = 1, dtype: Int = -1):
    """VERIFY_FLAG_TAMPER of a function array: its first element's raw little-endian word + `bump` (1; a challenge
    run's units, lane core-verify-commands) (the first `width` bytes; a 16-byte complex128 element its real part's 8).
    A one-byte word wraps (a bump is 1 .. 255, never a multiple of 256). Lane design-choices (decision 9): a FLOAT
    array (`dtype` F32 / C64: float32 words, F64 / C128: float64 words) has its first NORMAL word bumped (a zero word's
    +1 is a subnormal a flush-to-zero device reads as 0), or its first word set to `bump` when it has none. Lane w872:
    a later choice moves the array by its rule (`_probe_bytes`)."""
    if probe_rule(bump) > 0:
        _probe_bytes(bytes, width, bump, dtype)
        return
    var at = Int(bytes.unsafe_ptr())
    if dtype == MEMBER_F32 or dtype == 11:  # F32, C64 (float32 pairs)
        var w = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=at)
        for i in range(len(bytes) // 4):  # small-loop(a light fixture's words: tens)
            var e = (w[unsafe_offset=i] >> 23) & UInt32(0xFF)
            if e != UInt32(0) and e != UInt32(0xFF):
                w[unsafe_offset=i] += UInt32(bump)
                _ = len(bytes)
                return
        MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[] = Float32(bump)
        _ = len(bytes)
        return
    if dtype == MEMBER_F64 or dtype == 12:  # F64, C128 (float64 pairs)
        var w = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=at)
        for i in range(len(bytes) // 8):  # small-loop(a light fixture's words: tens)
            var e = (w[unsafe_offset=i] >> 52) & UInt64(0x7FF)
            if e != UInt64(0) and e != UInt64(0x7FF):
                w[unsafe_offset=i] += UInt64(bump)
                _ = len(bytes)
                return
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[] = Float64(bump)
        _ = len(bytes)
        return
    if width == 1:
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)[] += UInt8(bump % 256)
    elif width == 2:
        MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=at)[] += UInt16(bump)
    elif width == 4:
        MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=at)[] += UInt32(bump)
    else:
        MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=at)[] += UInt64(bump)
    _ = len(bytes)


def _element_width(dtype: Int) -> Int:
    """The bytes of one element of a lane array's dtype (THE ONE dtype table; TEXT 0: never tampered with)."""
    if dtype == RESULT_DTYPE_TEXT:
        return 0
    if dtype == MEMBER_F32 or dtype == MEMBER_I32 or dtype == 9:  # 9: MEMBER_U32
        return 4
    if dtype == MEMBER_F64 or dtype == MEMBER_I64 or dtype == 11 or dtype == 15:  # C64, DATETIME_NS
        return 8
    if dtype == 4 or dtype == 10:  # U8, I8
        return 1
    if dtype == 6 or dtype == 7:  # F16, BF16 bits
        return 2
    if dtype == 12:  # C128
        return 16
    return 0


def _bump_value(mut values: List[SchemaValue], keys: List[String], name: String, bump: Int, lane: String) raises:
    """lane verify-in-core round 2 (sub-lane P; VerifyLane.tamper_value): VERIFY_FLAG_TAMPER of the value named `name`: a
    FLOAT by `bump` float32 ULPs (its float32 word + bump, so a function that reads it as float32 sees it; a zero or
    subnormal one set to `bump`), an INT by `bump`, a TEXT's first ASCII digit by `bump` within 0 .. 9 (a TEXTS
    value's: the first digit of its joined items, in the item that holds it).
    Refused in words for a name the lane does not give or a value of another kind. Once per tamper run. Lane w872: a
    later choice (core/verify_probe.mojo) moves the same value further, or another digit of the text."""
    var units = probe_units(bump)
    var turn = probe_choice(bump)
    for k in range(min(len(keys), len(values))):  # small-loop(the lane's values: a few)
        if keys[k] != name:
            continue
        if values[k].kind == SCHEMA_VALUE_FLOAT:
            var word = Float32(values[k].number)
            var e = (bitcast[DType.uint32](word) >> 23) & UInt32(0xFF)
            if turn > 0:
                # lane w872: a later choice moves it by sixteenths of its size, up then down, further each time
                var size = abs(values[k].number) if values[k].number != 0.0 else Float64(1.0)
                values[k].number += size * Float64(turn if turn % 2 == 1 else -turn) / 16.0
            elif e == UInt32(0) or e == UInt32(0xFF):
                values[k].number = Float64(units)
            else:
                values[k].number = bitcast[DType.float32](bitcast[DType.uint32](word) + UInt32(units)).cast[
                    DType.float64]()
            return
        if values[k].kind == SCHEMA_VALUE_INT:
            var by = units
            if turn > 0:
                by = (turn + 1) // 2 if turn % 2 == 1 else -(turn // 2)
            values[k].integer += Int64(by)
            values[k].number = values[k].integer.cast[DType.float64]()  # (its float64 view: a reader may take either)
            return
        if values[k].kind == SCHEMA_VALUE_TEXT and values[k].text.byte_length() > 0:
            # the text's FIRST ASCII DIGIT moves by `bump` within 0 .. 9 (a control stream's or a JSON text's number:
            # the text still parses, its value differs); a text with no digit is refused in words below
            var raw = values[k].text.as_bytes()
            var at = -1
            var left = turn  # lane w872: a later choice moves a later digit (the last one, past them)
            for i in range(len(raw)):  # small-loop(one light text's bytes)
                if raw[i] >= 48 and raw[i] <= 57:
                    at = i
                    if left == 0:
                        break
                    left -= 1
            if at < 0:
                break
            var digit = Int(raw[at]) - 48
            var moved = (digit + units) % 10
            if moved == digit:
                moved = (digit + 1) % 10  # a bump of a multiple of 10 still moves it
            var n = values[k].text.byte_length()
            values[k].text = (String(values[k].text[byte=0:at]) + chr(48 + moved)
                + String(values[k].text[byte = at + 1 : n]))
            if len(values[k].texts) > 0:
                # audit extras-into-core (2026-12-09): a TEXTS value is lent from its ITEMS (`texts`; core/function_call
                # .mojo reads them when present), so the moved digit goes into its item too: the items are read again
                # from the joined text (the digit adds no separator). Before, a TEXTS tamper moved only the joined
                # text, which the call never reads, and the lane MATCHED under tamper
                var joined = values[k].text.copy()
                var parts = joined.split(chr(31))
                var items = List[String](capacity=len(parts))
                for p in range(len(parts)):  # small-loop(the items of one light TEXTS value)
                    items.append(String(parts[p]))
                values[k].texts = items^
            return
        break
    raise Error("ValueError: " + _WORDS + lane + "'s tamper_value '" + name + "' names no float, int or ASCII text "
        + "value of the lane")


def _value_moves(mut value: SchemaValue, texts: Bool, bump: Int) -> Bool:
    """Lane w872: one stated value moved by a stated-value choice (core/verify_probe.mojo `probe_number`,
    `probe_text`); whether it is one the pass moves: a number or the first of a list of numbers, or (`texts`) a text."""
    if texts:
        if value.kind != SCHEMA_VALUE_TEXT or value.column_width != 0 or len(value.texts) > 0:
            return False
        var raw = value.text.as_bytes()
        var bytes = List[UInt8](capacity=len(raw))
        for i in range(len(raw)):  # small-loop(one light text's bytes)
            bytes.append(raw[i])
        var at = probe_letter_at(bytes, bump)
        if at < 0:
            return False
        var c = probe_letter(Int(bytes[at]), probe_units(bump) - 1)
        var n = value.text.byte_length()
        var moved = String(value.text[byte=0:at]) + chr(c) + String(value.text[byte = at + 1 : n])
        value.text = moved^
        return True
    if value.kind == SCHEMA_VALUE_INT:
        value.integer += Int64(1 if probe_value(bump) % 2 == 0 else -1)
        value.number = value.integer.cast[DType.float64]()
        return True
    if value.kind == SCHEMA_VALUE_FLOAT:
        value.number = probe_number(value.number, bump, False)
        return True
    if (value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY) and len(value.numbers) > 0:
        value.numbers[0] = probe_number(value.numbers[0], bump, len(value.exact) > 0)
        if len(value.exact) > 0:
            value.exact[0] += Int64(1 if probe_value(bump) % 2 == 0 else -1)
        return True
    return False


def _values_move(mut values: List[SchemaValue], keys: List[String], texts: Bool, bump: Int, mut skip: Int) -> Bool:
    """`_move_value`'s one list of stated values: the first one the pass moves after `skip` of them passed over. A
    device ordinal is no input of the answer (no digest may read it) and is never one."""
    for k in range(min(len(keys), len(values))):  # small-loop(a construction's or a call's values: a few)
        if keys[k] == "device" or keys[k] == "devices":
            continue
        var tried = values[k].copy()
        if not _value_moves(tried, texts, bump):
            continue
        if skip > 0:
            skip -= 1
            continue
        values[k] = tried^
        return True
    return False


def _move_value(mut lane: VerifyLane, bump: Int) raises:
    """Lane w872 (core/verify_probe.mojo, the choices past the arrays): one value `lane` states moved: its own (a
    constructor's or a function's keywords), its fit's, its call's, then its calls', then its makes', the numbers
    first and then the texts. A splitter's row count, a window's length, a distribution's shape: the inputs of a test
    that hands over no array word. Refused in words when the lane states fewer. Once per tampered run."""
    var skip = probe_value(bump) // 2
    for pass_at in range(2):  # small-loop(the numbers, then the texts)
        var texts = pass_at == 1
        # (the names are copied: no borrow of the lane's names lives while its values are written)
        var keys = lane.keys.copy()
        if _values_move(lane.values, keys, texts, bump, skip):
            return
        keys = lane.fit_keys.copy()
        if _values_move(lane.fit_values, keys, texts, bump, skip):
            return
        keys = lane.call_keys.copy()
        if _values_move(lane.call_values, keys, texts, bump, skip):
            return
        for c in range(len(lane.calls)):  # small-loop(the lane's calls: a few)
            keys = lane.calls[c].keys.copy()
            if _values_move(lane.calls[c].values, keys, texts, bump, skip):
                return
        for m in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
            keys = lane.makes[m].keys.copy()
            if _values_move(lane.makes[m].values, keys, texts, bump, skip):
                return
    raise Error("ValueError: " + _WORDS + lane.name + " states no further value and has no input word to tamper with")


def _function_digest(lane: VerifyLane, tamper: Bool, mut judged: VerifyJudged) raises -> String:
    """One function lane's digest (module note). Interface version 13 (lane wire-core; contract A6): a lane that makes
    states first (misc-a W-VERIFY-1, P1a W3) makes them (fitted where its make says), hands them to its params by
    handle (`refs`), and frees them after the call; `digest_make` >= 0 digests that make after the call, else the
    RESULT's fields AND every FITTED make's member digest (lane p1b2: a fit function answers its own state). One path
    for every function lane (lane wire-core2: lane p1b2's `_function_with_states`, a second body making the same
    states again after `_makes`, folded in). Under VERIFY_FLAG_TAMPER the call's first numeric array word is changed,
    else (no numeric array) the first fitted make's inputs (`_makes`). Lane w110-verify-c-interface: a lane
    makes its states, runs its calls and calls the function through the C functions, as a caller does. THE ANSWER: an
    untampered run's call is judged against the lane's expectations into `judged` (`_function_digest_with`)."""
    var none = VerifyRiders()  # (lane w520-v1: no riders; one empty record)
    return _function_digest_riders(lane, tamper, judged, none)


def _function_digest_riders(lane: VerifyLane, tamper: Bool, mut judged: VerifyJudged,
                            mut riders: VerifyRiders) raises -> String:
    """`_function_digest` with the owner's riders (lane w520-v1, THE RIDERS: each reads one make after the run)."""
    var arrays = lane.arrays.copy()  # this run's own bytes (a tamper changes them)
    return _function_digest(lane, tamper, judged, arrays, riders)


def _function_digest(lane: VerifyLane, tamper: Bool, mut judged: VerifyJudged,
                     mut arrays: List[VerifyArray], mut riders: VerifyRiders) raises -> String:
    """`_function_digest` over `arrays`, the caller's copy of the lane's arrays (index for index; a tamper changes
    them in place). A resident lane's two executions in its scope pass ONE copy (`_lane_digest_kept`): a caller of
    the scope hands the same buffers again, so the second execution can find the inputs the first kept."""
    var tampered = not tamper or _files_take_tamper(lane)  # lane leftovers3: a lane with files, its first file's
    # lane verify-in-core round 2 (sub-lane P): THE VALUE TAMPER (VerifyLane.tamper_value): the named value moves
    # instead of an array word (a lane whose inputs are values); no copy for any other lane
    var bumped_values = List[SchemaValue]()
    var by_value = False
    if not tampered and lane.tamper_value.byte_length() > 0:
        bumped_values = lane.values.copy()
        _bump_value(bumped_values, lane.keys, lane.tamper_value, lane.bump, lane.name)
        by_value = True
        tampered = True
    # lane w520-v1 (B5): THE TAMPER'S CALL of a function lane (VerifyCall.tamper, as an estimator lane's multi-call
    # form reads it; no function lane marked one before): only that call's first array word moves, so a lane whose
    # rider digests a make that call fits sees the moved input; no array of the function's own and no make moves
    var marked = -1
    if not tampered:
        for c in range(len(lane.calls)):  # small-loop(the lane's calls: a few)
            if lane.calls[c].tamper:
                marked = c
                break
    var skip = probe_skip(lane.bump)  # lane w872: the arrays a later choice passes over
    for k in range(len(arrays)):  # small-loop(the lane's arrays: a few)
        if len(lane.arrays[k].bytes) == 0:
            # an empty array is GIVEN with no elements (the C smoke passes a non-NULL address): one zero word to
            # point at, never read (its extents say 0 elements); a shared copy has it from the first execution
            if len(arrays[k].bytes) == 0:
                arrays[k].bytes = List[UInt8](length=16, fill=UInt8(0))
        elif not tampered and marked < 0:
            # (audit w683a: a DLPack array's first element after its header word)
            tampered = _bump_array(arrays[k], skip, lane.bump)
    if not tampered and marked < 0 and not _makes_fit(lane) and len(lane.calls) == 0:
        raise Error("ValueError: " + _WORDS + lane.name + " has no numeric input word to tamper with")
    if (len(lane.makes) == 0 and len(lane.refs) == 0 and len(lane.calls) == 0 and len(lane.file_names) == 0
            and len(lane.package_files) == 0):  # audit w526a: a packaged model is checked by `_lane_files` first
        if by_value:
            return _function_digest_with(lane, lane.keys, bumped_values, arrays, List[Int](), not tamper, judged)
        return _function_digest_with(lane, lane.keys, lane.values, arrays, List[Int](), not tamper, judged)
    var held = List[Int]()
    var minted = List[Int]()
    var digest = String("")
    var written = List[String]()  # misc-a2 W-VERIFY-SAVE: the files this run wrote (removed after the call)
    try:
        written = _lane_files(lane, tamper)  # lane leftovers3: the lane's own files, before its makes read them
        _makes(lane, held, not tampered and marked < 0, arrays)  # (lane w520-v1: not when a call is marked)
        var keys = lane.keys.copy()
        var values: List[SchemaValue]
        if by_value:
            values = _scratch_values(bumped_values)
        else:
            values = _scratch_values(lane.values)
        _attribute_values(values, held, lane)  # rt4 round 2: "{attribute:make:<k>:<name>}" (lm_corpus's record)
        for r in range(len(lane.refs)):  # small-loop(the references of one call: a few)
            keys.append(lane.refs[r].param.copy())
            values.append(_ref_value(lane.refs[r], held))
        for s in range(len(lane.saved_keys)):  # small-loop(the saved makes: one)
            # misc-a2 W-VERIFY-SAVE (wired by lane integ2): make k, fitted, saved through mojolearn_model_save, as a
            # caller saves it, into the verify's scratch directory; its path is the value
            var k = lane.saved_makes[s]
            if k < 0 or k >= len(held):
                raise Error("RuntimeError: " + _WORDS + lane.name + " saves make " + String(k) + " of "
                    + String(len(held)))
            var file_bytes = verify_c_saved_bytes(_family_of(held[k]), held[k], False)
            var path = verify_scratch_write(_safe_name(lane.name) + "-make" + String(k) + ".model", file_bytes)
            written.append(path.copy())
            keys.append(lane.saved_keys[s].copy())
            values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, path))
        var kept_bufs = List[List[List[UInt8]]]()  # W3: every call's arrays, alive past the function's run
        if len(lane.calls) > 0:
            # contract B7 (nn1 W9, misc-a W-VERIFY-1): the lane's calls on its makes before the function; a value that
            # is call k's product (a tensor id, a state handle) given as an INT
            var outs = List[Int]()
            var fields = List[ResultArray]()  # lane verify-in-core round 2: kept RESULT fields a ref array reads
            var call_tampered = tampered or _makes_fit(lane)  # the calls' first float32 word when nothing else took it
            var marked_done = False  # lane w520-v1: the marked call moved its word
            for c in range(len(lane.calls)):  # driver-loop: over the lane's calls (a few)
                var t = call_tampered
                if marked >= 0:
                    t = c != marked  # lane w520-v1: only the marked call takes the tamper (True: no bump here)
                var done = _lane_call(lane, c, 0, held, outs, fields, t)
                if marked < 0:
                    call_tampered = t
                elif c == marked:
                    marked_done = t
                for k in range(len(done.made)):  # small-loop(the states one call made: one)
                    minted.append(done.made[k])
                var call_bufs = List[List[UInt8]]()
                swap(call_bufs, done.bufs)
                kept_bufs.append(call_bufs^)
            if marked >= 0:
                call_tampered = marked_done
            if not call_tampered:
                raise Error("ValueError: " + _WORDS + lane.name + " has no numeric input word to tamper with")
            for s in range(len(lane.ref_keys)):  # small-loop(the function's values naming call products)
                var r = lane.ref_calls[s]
                if r < 0 or r >= len(outs) or outs[r] == 0:
                    raise Error("RuntimeError: " + _WORDS + lane.name + " names no product of call " + String(r))
                _append_product(keys, values, lane.ref_keys[s], outs[r])  # lane nn1b: a state as an ESTIMATOR
        digest = _function_digest_with(lane, keys, values, arrays, held, not tamper, judged)
        if len(riders.lanes) > 0:
            _function_riders(held, riders)  # lane w520-v1 (B3/B5): each rider's make, after the owner's run
        _ = len(kept_bufs)
    except error:
        _free_held(minted)
        _free_held(held)
        verify_scratch_remove(written)
        verify_scratch_remove(_scratch_paths(lane))
        raise error^
    _free_held(minted)
    _free_held(held)
    verify_scratch_remove(written)
    verify_scratch_remove(_scratch_paths(lane))  # lm1b W-V2 (leftovers2): the files the lane's calls wrote
    _ = len(arrays)  # the fitted makes' views read these bytes
    return digest^


def _function_state(name: String, keys: List[String], values: List[SchemaValue], lane: String, k: Int) raises -> Int:
    """lm1b W-V2 (leftovers2): make `k` of lane `lane` as the state function `name` answers through
    mojolearn_function_call (`_function_c`; its STATE output, or a result object's one int64 handle field:
    lm_corpus.prepare's `corpus`), the RESULT freed; the lane owns and frees the state. Once per such make."""
    var id = function_find(name)
    var plan = function_plan_at(id)
    var scalar_fields = List[ResultArray]()  # (the call's visible scalars: no state among them)
    var handle = _function_c(id, keys, values, CArrayBlock(), scalar_fields)
    var made = 0
    var seen = String("")  # the read field's form, named by a refusal below (refusal path only reads it)
    try:
        var fields = _result_fields(handle)
        for f in range(len(fields)):  # small-loop(the RESULT's fields: a handful)
            ref field = fields[f]
            var state_out = False
            var o_state = False  # a STATE output: two int64 words [family, handle]
            for q in range(len(plan[].layout.outputs)):  # small-loop(the function's outputs)
                ref o = plan[].layout.outputs[q]
                if o.name == field.name and (o.is_state or (
                        plan[].layout.result_object and field.dtype == MEMBER_I64)):
                    state_out = True
                    o_state = o.is_state
            # the handle as a caller reads it: mojolearn_result_get copies the field's ELEMENTS from its first byte
            # (capi/tests/smoke_p3lm1.h `lm1_function`: element 0 of a scalar handle output; `lm1_state_output`:
            # element 1 of a [family, handle] state output; python_capi `_function_call_body`: reshape(-1)[0]). A
            # field's `data` may hold more bytes than its elements (core/result_array.mojo ResultArray), so the
            # element is taken by the field's element count, never by its byte length (was data[len // 8 - 1]: a
            # word past the field's one element, an address, "state <n> is not a live member state")
            var n = field.count() if field.rank > 0 else 1
            if state_out and n >= 1 and len(field.data) >= 8 * n:
                var at = 1 if (n == 2 and o_state) else 0
                made = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))[unsafe_offset=at])
                seen = ("field '" + field.name + "' dtype " + String(field.dtype) + " rank " + String(field.rank)
                    + " rows " + String(field.rows) + " cols " + String(field.cols) + " bytes " + String(len(field.data))
                    + " of " + String(len(fields)) + " fields, element " + String(at))
                break
    except error:
        verify_c_result_free(handle)
        raise error^
    verify_c_result_free(handle)
    if made == 0:
        raise Error("RuntimeError: " + _WORDS + lane + " make " + String(k) + ": " + name + " answered no state")
    try:
        _ = member_state_find(made)  # a live state of this library, else refused in its words
    except error:
        # the refusal names the function and its answer, so the report tells a wrong read of the function's state
        # output from a refusal of a later call. Refusal path only
        raise Error(String(error) + " (the state " + name + " answered for make " + String(k) + " of " + lane + ": "
            + seen + ")")
    return made


def _scratch_paths(lane: VerifyLane) raises -> List[String]:
    """lm1b W-V2 (leftovers2): every scratch file a lane's values name ("{verify_dir}" texts of the lane, its makes and
    its calls), removed after the run (a directory such as a cache_dir stays with the process's scratch directory)."""
    var paths = List[String]()
    _add_scratch_paths(lane.values, paths)
    _add_scratch_paths(lane.fit_values, paths)  # genfix4, dist-train W-5
    for m in range(len(lane.makes)):  # small-loop(the lane's makes)
        _add_scratch_paths(lane.makes[m].values, paths)
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        _add_scratch_paths(lane.calls[c].values, paths)
    return paths^


def _add_scratch_paths(values: List[SchemaValue], mut paths: List[String]) raises:
    """The scratch files `values` name, each item of a list of texts its own (lane w837), appended to `paths`."""
    for k in range(len(values)):  # small-loop(one call's values: a few)
        if values[k].kind != SCHEMA_VALUE_TEXT:
            continue
        for t in range(len(values[k].texts)):  # small-loop(the items of one TEXTS value)
            if values[k].texts[t].startswith(VERIFY_DIR_MARK):
                paths.append(verify_scratch_text(values[k].texts[t]))
        if len(values[k].texts) == 0 and values[k].text.startswith(VERIFY_DIR_MARK):
            paths.append(verify_scratch_text(values[k].text))


def _scratch_values(values: List[SchemaValue]) raises -> List[SchemaValue]:
    """lm1b W-V2 (lane integ2): the lane's values with a TEXT that starts "{verify_dir}" naming a file of the verify's
    scratch directory (core/verify_scratch.mojo), or "{models_dir}/" standing for the bytes of a packaged model file
    (lane w965: one BYTES item, the bytes the lane's digest check read); a few compares per value
    otherwise. Lane w837 (run r36): each item of a list of texts likewise, the value made again from its items (a call
    reads the items: load_svmlight_files was handed the mark itself)."""
    var out = values.copy()
    for k in range(len(out)):  # small-loop(the lane's values: a few)
        if out[k].kind != SCHEMA_VALUE_TEXT:
            continue
        if len(out[k].texts) > 0:
            var items = List[String](capacity=len(out[k].texts))
            var named = False
            for t in range(len(out[k].texts)):  # small-loop(the items of one TEXTS value)
                named = named or out[k].texts[t].startswith(VERIFY_DIR_MARK)
                items.append(verify_scratch_text(out[k].texts[t]))  # (any other text as it is)
            if named:
                out[k] = _texts_value(items^)
        elif out[k].text.startswith(VERIFY_DIR_MARK):
            out[k].text = verify_scratch_text(out[k].text)
        elif out[k].text.startswith(VERIFY_MODELS_MARK):
            var model = _package_value(out[k].text)
            out[k] = model^
        elif out[k].text.startswith(VERIFY_BYTES_MARK):
            # lane w863: the bytes of a scratch file an earlier call of the lane wrote (a checkpoint, which no table
            # can state: LanguageModelTrainer.from_checkpoint_bytes), as one BYTES item
            var held = verify_scratch_bytes_text(out[k].text)
            out[k] = schema_bytes_value_text(held^)
        elif out[k].text.startswith("{\"") and out[k].text.find(VERIFY_DIR_MARK) > 0:
            # lane w877: a JSON object text (Session.function's `arguments`) that names a scratch file INSIDE it
            # ({"f": {"@make": "UserObjective", "program": "{verify_dir}/model.prog"}, ...}): each mark replaced by the
            # scratch directory. One find per JSON-object text of a lane; no other text is read
            var text = out[k].text.copy()
            var scratch = verify_scratch_dir()
            var at = text.find(VERIFY_DIR_MARK)
            while at >= 0:  # small-loop(the scratch files one JSON text names: one)
                var head = String(text[byte = 0 : at])
                var tail = String(text[byte = at + VERIFY_DIR_MARK.byte_length() : text.byte_length()])
                text = head + scratch + tail
                at = text.find(VERIFY_DIR_MARK)
            out[k].text = text^
    return out^


def _after_expectations(lane: VerifyLane, mut post: VerifyLane) -> Bool:
    """audit w684a (2026-12-23): THE AFTER CALLS' ANSWER. The lane's entries that judge after call k (VerifyLane.
    expect_calls word VERIFY_CALL_AFTER - k, written by tools/ops/gen_verify_table.py `function_verify_lines` from an
    after call's "expect") copied into `post`, the after calls' run, as entries of its call k, with their values and
    extents in order; the lane's answer tamper goes with them when the lane's first entry is one (`_expectation_check`
    moves the first entry of the lane it judges). Whether any was copied. One pass over the lane's few entries, once
    per state field, never in a call's loop; no entry: nothing copied, no allocation."""
    var at = 0
    var at_extent = 0
    var found = False
    for e in range(len(lane.expect_names)):  # small-loop(the lane's expectations: a few)
        var code = _entry_call(lane, e)
        var count = lane.expect_counts[e]
        var rank = lane.expect_ranks[e]
        if code <= VERIFY_CALL_AFTER:
            if e == 0:
                post.tamper_answer = lane.tamper_answer
            found = True
            post.expect_names.append(lane.expect_names[e].copy())
            post.expect_forms.append(lane.expect_forms[e])
            post.expect_counts.append(count)
            for i in range(count):  # small-loop(the stated values of one output: a case states at most 4,096)
                post.expect_values.append(lane.expect_values[at + i])
            post.expect_tolerances.append(lane.expect_tolerances[e])
            post.expect_texts.append(lane.expect_texts[e].copy())
            post.expect_dtypes.append(lane.expect_dtypes[e])
            post.expect_ranks.append(rank)
            for a in range(max(rank, 0)):  # small-loop(the entry's stated axes: at most 8)
                post.expect_extents.append(lane.expect_extents[at_extent + a])
            post.expect_calls.append(VERIFY_CALL_AFTER - code)
        at += count
        if rank > 0:
            at_extent += rank
    return found


def _after_digest(lane: VerifyLane, state: Int, held: List[Int], judge: Bool,
                  mut judged: VerifyJudged) raises -> String:
    """lane leftovers3: the digest of a function lane's STATE output (`state`, a handle the lane owns) as the RESULT of
    the lane's `after` calls run on it by the multi-call form (`_calls_digest`: "on" -1 the state, later calls on the
    states earlier ones made, the call marked digest); every state those calls made and `state` freed. Never tampered
    (the function's inputs are). Once per such field.
    THE ANSWER (audit w684a, `judge`: an untampered run): the lane's entries of its after calls
    (`_after_expectations`) are judged on each after call's kept RESULT fields into `judged`, as a multi-call lane's
    entries are; a lane that states none is run as before, judged by its digest only.
    Lane w699c (2026-12-22): a function that answers the caller's OWN handle (lm_corpus.require_vocabulary returns the
    tokenizer it was given) answers one of `held`, the lane's makes: the after calls run on it and it stays the lane's
    (`lent`: freed once, with the makes)."""
    var lent = False
    for k in range(len(held)):  # small-loop(the lane's makes: one or two)
        if held[k] == state:
            lent = True
    var post = VerifyLane(lane.name.copy(), VERIFY_KIND_ESTIMATOR, String(""), False)
    post.calls = lane.after.copy()
    var digest = String("")
    try:
        if len(post.calls) == 0:
            raise Error("RuntimeError: " + _WORDS + lane.name + " names a state field and no after calls")
        var no_riders = VerifyRiders()  # (the after-calls of a state field carry no riders)
        if judge and _after_expectations(lane, post):
            digest = _calls_digest(post, state, held, False, True, judged, no_riders)
        else:
            var none = VerifyJudged()  # (`post` states no expectation: nothing is judged)
            digest = _calls_digest(post, state, held, False, False, none, no_riders)
    except error:
        if not lent:
            _free_handle(state)
        raise error^
    if not lent:
        _free_handle(state)
    return digest^


struct _PackageSeen(Defaultable, Movable):
    """The packaged model files of this process whose bytes were read and hashed to their pin: each one's path, its pin
    and the bytes themselves (lane w965: the import is given the bytes that were hashed, so a file is read once a
    process: about 28 MB for the three, held to its end). Only a match is kept, so a file that is not the shipped one is
    refused every time it is asked for."""
    var word: List[Int64]  # the lock word, at one address for the process
    var paths: List[String]
    var pins: List[String]
    var contents: List[String]

    def __init__(out self):
        self.word = List[Int64](length=1, fill=Int64(0))
        self.paths = List[String]()
        self.pins = List[String]()
        self.contents = List[String]()

    def lock(self) -> MutPointer[Int64, MutUntrackedOrigin]:
        return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(self.word.unsafe_ptr()))


comptime _PACKAGE_SEEN = SharedSlot[_PackageSeen, "MojolearnVerifyPackageSeenV2", 2]


def _package_passed(path: String, pinned: String) raises -> Bool:
    """The file at `path` is among those that passed, against `pinned`."""
    var slot = _PACKAGE_SEEN.get_or_create_ptr()
    var found = False
    shared_slot_lock(slot[].lock())
    for k in range(len(slot[].paths)):  # small-loop(the packaged models: three)
        if slot[].paths[k] == path and slot[].pins[k] == pinned:
            found = True
    shared_slot_unlock(slot[].lock())
    return found


def _package_keep(path: String, pinned: String, var contents: String) raises:
    """The file at `path`, whose bytes are `contents`, passed against `pinned`."""
    var slot = _PACKAGE_SEEN.get_or_create_ptr()
    shared_slot_lock(slot[].lock())
    slot[].paths.append(path.copy())
    slot[].pins.append(pinned.copy())
    slot[].contents.append(contents^)
    shared_slot_unlock(slot[].lock())


def _package_value(mark: String) raises -> SchemaValue:
    """The BYTES value that `mark`, "{models_dir}/<file>", stands for: the bytes `_package_check` hashed for this run of
    the lane, never the file again. A file the lane does not list, so that nothing checked it, is refused. Once per
    such value of a run."""
    var name = String(mark[byte = VERIFY_MODELS_MARK.byte_length() : mark.byte_length()])
    var path = package_model_path(name)
    var slot = _PACKAGE_SEEN.get_or_create_ptr()
    var contents = String("")
    shared_slot_lock(slot[].lock())
    for k in range(len(slot[].paths)):  # small-loop(the packaged models: three)
        if slot[].paths[k] == path:
            contents = slot[].contents[k].copy()
    shared_slot_unlock(slot[].lock())
    if contents.byte_length() == 0:
        raise Error("RuntimeError: " + _WORDS + "a value names the packaged model " + name
            + ", which the test's \"files\" do not list: its bytes were not checked against their catalog digest")
    return schema_bytes_value_text(contents^)


def _package_check(name: String, pinned: String) raises:
    """THE PACKAGED MODEL'S CATALOG DIGEST (lane w526, 2026-12-21; VerifyLane.package_files): the model file `name` of
    the package's models directory (core/package_models.mojo `package_model_path`) is read whole and its SHA-256 must be
    `pinned`, the one its catalog entry holds (transformer/model_catalog.json "package"); else the lane is refused in
    words naming both digests, before anything imports the file. Nothing is written: the lane's values that name the
    file ("{models_dir}/<file>") are given the bytes hashed here (`_package_value`). Once per packaged file per lane run
    (a model of 26 KB to about 18 MB: one read and one hash a process, `_PackageSeen`), never in a loop of the
    product."""
    var path = package_model_path(name)
    if _package_passed(path, pinned):
        return
    var body = List[UInt8]()
    with open(path, "r") as fh:
        body = fh.read_bytes()
    var found = sha256_hex(body)
    if found != pinned:
        raise Error("ValueError: " + _WORDS + "the packaged model " + name + " (" + path + ", " + String(len(body))
            + " bytes) has SHA-256 " + found + ", not the " + pinned + " its catalog entry pins: a model file that "
            + "is not the shipped one is never run")
    _package_keep(path, pinned, String(StringSlice(unsafe_from_utf8=Span(body))))


def _lane_files(lane: VerifyLane, tamper: Bool) raises -> List[String]:
    """lane leftovers3: the lane's files (`file_names` / `file_texts`) written into the scratch directory before its
    makes; a tamper run writes the first with its first byte + 1 (the lane's tamper: a corpus's first character). Their
    paths (the caller removes them after the lane). No file: nothing done, no allocation.
    Lane w526: first, each packaged model the lane names (`package_files`) is checked against its catalog digest
    (`_package_check`); it is read where the package keeps it, never written here, so no path is returned for it."""
    for k in range(len(lane.package_files)):  # small-loop(the lane's packaged models: one)
        _package_check(lane.package_files[k],
                       lane.package_sha256[k] if k < len(lane.package_sha256) else String(""))
    var paths = List[String]()
    var moved = False  # lane verify-in-core round 2: one file takes the tamper
    for k in range(len(lane.file_names)):  # small-loop(the lane's files: one or two)
        var bytes: List[UInt8]
        if k < len(lane.file_binary) and lane.file_binary[k]:
            # lane verify-in-core round 2 (sub-lane P): a BINARY file (a safetensors checkpoint, an ONNX model), its
            # bytes as hex in the table
            bytes = verify_hex_bytes(lane.file_texts[k])
        else:
            var raw = lane.file_texts[k].as_bytes()
            bytes = List[UInt8](capacity=max(len(raw), 1))
            for i in range(len(raw)):  # small-loop(one light fixture file's bytes: tens)
                bytes.append(raw[i])
        var at = 0 if k == 0 else -1  # the old rule: the first file's first byte
        if len(lane.file_tamper) > 0:
            at = lane.file_tamper[k] if k < len(lane.file_tamper) else -1
        if tamper and not moved and at >= 0 and at < len(bytes):
            var turn = probe_choice(lane.bump)
            if turn == 0:
                bytes[at] += UInt8(probe_units(lane.bump))
            elif k < len(lane.file_binary) and lane.file_binary[k]:
                # lane w872: a later choice moves the high mantissa bits of the float32 weight whose low byte is `at`
                # (safetensors_bytes, onnx_bytes), or of one of the weights after it: an eighth of its value or more
                var high = at + 2 + 4 * (turn - 1)
                bytes[high if high < len(bytes) else at] ^= UInt8(0x40)
            elif len(lane.file_tamper) > 0 and probe_letter(Int(bytes[at]), 0) >= 0:
                bytes[at] = UInt8(probe_letter(Int(bytes[at]), turn))  # the named digit of a text, further each time
            else:
                _bump_text(bytes, lane.bump)
            moved = True
        var slash = lane.file_names[k].rfind("/")
        if slash > 0:
            # a file of a sub-directory of the scratch directory (a checkpoint directory a loader reads whole), made
            # at its first use and left with the scratch directory
            var sub = verify_scratch_dir() + "/" + String(lane.file_names[k][byte=0:slash])
            if not isdir(sub):
                mkdir(sub, 0o700)
        paths.append(verify_scratch_write(lane.file_names[k], bytes))
    return paths^


def _files_take_tamper(lane: VerifyLane) -> Bool:
    """Whether the lane's files take its tamper (`_lane_files`): a lane with files whose tamper bytes are the old rule's
    (no `file_tamper`), or one file with a tamper byte (lane verify-in-core round 2); else the lane's calls take it."""
    if len(lane.file_names) == 0:
        return False
    if len(lane.file_tamper) == 0:
        return True
    for k in range(len(lane.file_tamper)):  # small-loop(the lane's files: one or two)
        if lane.file_tamper[k] >= 0:
            return True
    return False


def _safe_name(name: String) -> String:
    """A lane's name as a file word (letters, digits, '_'; anything else '_')."""
    var out = String("")
    for b in name.as_bytes():  # small-loop(one lane name's bytes)
        var c = Int(b)
        if (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122):
            out += chr(c)
        else:
            out += "_"
    return out^


#: The presence field mojolearn_function_call adds to a RESULT it was asked for when some visible output is absent
#: (capi/mojolearn_core_capi.mojo `_PRESENT_FIELD`): the call's form, never an output, so a function lane never hashes it (a method's
#: RESULT is hashed whole, this field with it: the same on every column); the verify
#: reads from it which visible scalars exist, as a caller does (`_function_c`)
comptime _PRESENT_FIELD = "@present"


def _strided_layout(lane: VerifyLane, a: VerifyArray, mut span: List[UInt8], mut desc: List[Int64]) raises -> Bool:
    """Lane w682c (VerifyLane.strided_keys / strided_steps, THE WRITE-BACK): array `a`'s C-order elements laid at the
    lane's ELEMENT strides for it (one per axis; any sign; 0 a broadcast axis, whose later indices lay the elements
    its first gives again) in `span`, a buffer of their own whose gaps are zero bytes, and `desc` the
    mojolearn_strided descriptor over it (element (0, ..., 0) at its place in the span: above the lowest one when a
    stride is negative; the byte strides the element strides times the element size), as a caller hands a strided view
    (capi/tests/member_cases_run.h `mc_strided_word`, which takes no negative stride). False, nothing laid, when the
    lane states no strides for `a`. Serial by nature: a lane's light array (a few dozen elements), laid once per run."""
    var steps = List[Int]()
    for i in range(len(lane.strided_keys)):  # small-loop(the lane's stride entries: one per axis of its arrays)
        if lane.strided_keys[i] == a.key:
            steps.append(lane.strided_steps[i])
    if len(steps) == 0:
        return False
    var rank = len(a.shape)
    var width = _element_width(a.dtype)
    if len(steps) != rank or rank == 0 or rank > 8 or width == 0 or a.dtype == RESULT_DTYPE_TEXT:
        raise Error("RuntimeError: " + _WORDS + lane.name + "'s array '" + a.key + "' states " + String(len(steps))
            + " strides: a strided array is a numeric array of rank 1 .. 8 with one element stride per axis")
    var count = 1
    var low = 0
    var high = 0
    for d in range(rank):  # small-loop(the array's axes: at most 8)
        var extent = Int(a.shape[d])
        count *= extent
        var reach = steps[d] * (extent - 1) if extent > 0 else 0
        if reach < 0:
            low += reach
        else:
            high += reach
    if len(a.bytes) < count * width:
        raise Error("RuntimeError: " + _WORDS + lane.name + "'s array '" + a.key + "' holds fewer bytes than its shape")
    var origin = -low  # element (0, ..., 0)'s place in the span
    span = List[UInt8](length=max(high - low + 1, 1) * width, fill=UInt8(0))
    var index = List[Int](length=rank, fill=0)
    for e in range(count):  # small-loop(a lane's light array: its elements in C order)
        var at = origin
        for d in range(rank):  # small-loop(the array's axes: at most 8)
            at += index[d] * steps[d]
        for b in range(width):  # small-loop(one element's bytes: at most 16)
            span[at * width + b] = a.bytes[e * width + b]
        var d = rank - 1
        while d >= 0:  # small-loop(the next C-order index: at most 8 axes)
            index[d] += 1
            if index[d] < Int(a.shape[d]):
                break
            index[d] = 0
            d -= 1
    desc = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    desc[0] = Int64(Int(span.unsafe_ptr()) + origin * width)
    desc[1] = Int64(a.dtype)
    desc[2] = Int64(rank)
    for d in range(rank):  # small-loop(the array's axes: at most 8)
        desc[6 + d] = a.shape[d]
        desc[14 + d] = Int64(steps[d] * width)
    return True


def _written_index(lane: VerifyLane, w: Int, arrays: List[VerifyArray]) raises -> Int:
    """Lane w682c: the lane array the read-back entry `w` (VerifyLane.written_arrays) names, refused in words when the
    lane gives none of that key. Once per read-back entry."""
    for k in range(len(arrays)):  # small-loop(the lane's arrays)
        if arrays[k].key == lane.written_arrays[w]:
            return k
    raise Error("RuntimeError: " + _WORDS + lane.name + " reads back the array '" + lane.written_arrays[w]
        + "', which it does not give")


def _written_bytes(lane: VerifyLane, w: Int, arrays: List[VerifyArray], laid: List[List[UInt8]],
                   laid_of: List[Int]) raises -> List[UInt8]:
    """Lane w682c: the bytes of read-back entry `w` as they are now: its laid buffer whole, in memory order (a strided
    array's gaps included), or the array's own bytes (dense, C order; lane w701: a DLPack array's elements, without the
    header word its byte_offset skips). One copy of a light array."""
    var k = _written_index(lane, w, arrays)
    if laid_of[k] >= 0:
        return laid[laid_of[k]].copy()
    if arrays[k].dtype == VERIFY_ARRAY_DLPACK:
        var elements = List[UInt8](capacity=max(len(arrays[k].bytes) - VERIFY_DLPACK_HEAD, 1))
        for b in range(VERIFY_DLPACK_HEAD, len(arrays[k].bytes)):  # small-loop(a light array's bytes)
            elements.append(arrays[k].bytes[b])
        return elements^
    return arrays[k].bytes.copy()


def _written_dtype(lane: VerifyLane, w: Int, arrays: List[VerifyArray]) raises -> Int:
    """Lane w682c: the dtype of read-back entry `w` (its array's; a DLPack array's elements', lane w701)."""
    var k = _written_index(lane, w, arrays)
    return _dlpack_element(arrays[k].bytes) if arrays[k].dtype == VERIFY_ARRAY_DLPACK else arrays[k].dtype


def _function_digest_with(lane: VerifyLane, keys_in: List[String], values_in: List[SchemaValue],
                          arrays: List[VerifyArray], held: List[Int], judge: Bool,
                          mut judged: VerifyJudged) raises -> String:
    """`_function_digest`'s call (module note) on this run's `arrays` (tampered by the caller), THROUGH
    mojolearn_function_call as a caller makes it (`_function_c`: the values as named values, the states as handles,
    the arrays as the block of pointers, ranks, extents and dtype words, the scalars into `values`, a RESULT asked,
    freed through mojolearn_result_free on every path): the visible scalars as rank-0 float64 fields beside the
    RESULT's fields and every fitted make's member digest, digested under the function's path (or make
    `digest_make`'s member digest). A call whose RESULT is the whole of what is digested (no scalar beside it, no
    field skipped or replaced, no fitted make) is digested as its caller digests it, through mojolearn_result_digest
    (the same digest as the fields': core/member_digest.mojo `result_digest_hex` is what that entry runs).
    THE ANSWER (`judge`: an untampered run): right after the call, the lane's expectations are judged against the
    call's visible scalars and its RESULT's fields, read in place (`_judge_result`; the same bytes the digest below
    reads, before the RESULT is freed), into `judged`. The check reads only: the digest is the one it was."""
    # lane verify-in-core: a verify_lanes.json function lane names its function apart from its own name
    var id: Int
    if lane.function_path.byte_length() > 0:
        id = function_find(lane.function_path)
    else:
        id = function_find(lane.name)
    # the array block as a caller hands it (each array read in place)
    var block = CArrayBlock()
    # lane w682c (VerifyLane.strided_keys / written_arrays, THE WRITE-BACK): an array the lane lends in another layout
    # is laid in a buffer of its own (`laid`, kept past the call) and handed as a descriptor (`block.descs`); `laid_of[k]`
    # is array k's buffer (-1: the array's own bytes, dense in C order). One length test for every other lane
    var laid = List[List[UInt8]]()
    var laid_of = List[Int](length=len(arrays), fill=-1)
    for k in range(len(arrays)):  # small-loop(the lane's arrays)
        block.keys.append(arrays[k].key.copy())
        if len(lane.strided_keys) > 0 and arrays[k].dtype >= 0:
            var span = List[UInt8]()
            var desc = List[Int64]()
            if _strided_layout(lane, arrays[k], span, desc):
                laid_of[k] = len(laid)
                laid.append(span^)  # (its elements do not move with the list that holds it: desc[0] points into it)
                block.lend_described(desc^, arrays[k].dtype | ADMIT_LAYOUT_STRIDED, len(arrays[k].shape),
                                     _shape_at(arrays[k].shape))
                continue
        if arrays[k].dtype == VERIFY_ARRAY_CSR:
            # lane w484 (F): a CSR array of a function lane, handed as the C caller hands one (its twelve-word
            # descriptor over the lane's bytes in place, the dtype word MEMBER_LAYOUT_SPARSE, rank 2 with its
            # [rows, cols]), as `_declared_block` hands a method's; was passed with the dtype word -9
            block.lend_described(_csr_words(arrays[k]), MEMBER_LAYOUT_SPARSE, 2, _shape_at(arrays[k].shape))
            continue
        if arrays[k].dtype == VERIFY_ARRAY_DLPACK:
            # audit w683a: an array handed through DLPack (`_dlpack_in`: the kDLCPU managed tensor over the lane's
            # bytes). Lane w691 (ABI 17): IN THE DIRECT FORM, as a caller passes a framework's tensor: the tensor's
            # address where the array goes, VERIFY_C_LAYOUT_DLPACK its dtype word, rank 0 and shape NULL (the entry
            # reads them from the tensor); the same values as the plain form, so the same digest (the lane's same_as)
            # (the tensor's words are kept in the block, alive past the call; lane w701: a read-only one is a versioned
            # tensor, MOJOLEARN_DLPACK_VERSIONED 1)
            block.lend_described(_dlpack_in(arrays[k]),
                                 VERIFY_C_LAYOUT_DLPACK + (1 if _dlpack_read_only(arrays[k].bytes) else 0), 0, 0)
            continue
        _lend_bytes(block, arrays[k])
    var plan = function_plan_at(id)
    var fields = List[ResultArray]()  # the visible scalars that exist, then the RESULT's fields as digested
    # lane w682c: the bytes of every array the lane reads back, before the call (a refused call must leave them so)
    var before = List[List[UInt8]]()
    for w in range(len(lane.written_arrays)):  # small-loop(the arrays the lane reads back: one or two)
        before.append(_written_bytes(lane, w, arrays, laid, laid_of))
    var handle = 0
    try:
        handle = _function_c(id, keys_in, values_in, block, fields)
    except error:
        # lane w682c: a REFUSED call writes nothing back: each read-back array byte for byte as it was given, else the
        # lane fails in these words, which hold none of the refusal's (so a refusal lane's expected words are not
        # found in them: `_refusal_digest`)
        for w in range(len(lane.written_arrays)):  # small-loop(the arrays the lane reads back: one or two)
            var now = _written_bytes(lane, w, arrays, laid, laid_of)
            var same = len(now) == len(before[w])
            for b in range(len(now) if same else 0):  # small-loop(a light array's bytes, refusal path only)
                if now[b] != before[w][b]:
                    same = False
                    break
            if not same:
                raise Error("ValueError: " + _WORDS + lane.name + ": its call was refused but changed the array '"
                    + lane.written_arrays[w] + "' it writes in place (a refused call writes nothing back)")
        raise error^
    _ = len(arrays)  # the call read the arrays' bytes and shapes in place: alive past it (AGENTS.md part 6)
    _ = len(block.descs)  # lane w682c: the strided descriptors and their buffers, read and written by the call
    for w in range(len(lane.written_arrays)):  # small-loop(the arrays the lane reads back: one or two)
        # lane w682c: the array as the call left it, the field of its key (every element of its buffer in memory order),
        # judged and digested beside the RESULT (`fields` no longer empty: the digest is the fields', below)
        var bytes = _written_bytes(lane, w, arrays, laid, laid_of)
        var dtype = _written_dtype(lane, w, arrays)
        var count = len(bytes) // max(_element_width(dtype), 1)
        fields.append(ResultArray(lane.written_arrays[w].copy(), dtype, 1, count, 0, bytes^))
    _ = len(laid)
    if judge and len(lane.expect_names) > 0:
        # THE ANSWER: `fields` holds the visible scalars only here; the RESULT's fields are read in place
        _judge_result(lane, fields, handle, judged)
    # whether the digest is the RESULT's own, whole (no field beside, left out or replaced): then read through the C
    # digest entry
    var whole = handle != 0 and len(fields) == 0
    var digest = String("")
    if lane.digest_make >= 0:
        # a function that fits a make in place (lane P1a's fit_* drivers): the make's member digest after the call
        verify_c_result_free(handle)
        if lane.digest_make >= len(held):
            raise Error("RuntimeError: " + _WORDS + lane.name + " digests make " + String(lane.digest_make) + " of "
                + String(len(held)))
        return verify_c_digest(_family_of(held[lane.digest_make]), held[lane.digest_make])
    try:
        if handle != 0:
            var kept = result_at(handle)
            for k in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
                ref field = kept[].arrays[k]
                var skipped = field.name == _PRESENT_FIELD  # the C call's form field (lane w110): never an output
                for q in range(len(lane.skip_fields)):  # small-loop(misc-a2 W-VERIFY-SKIP: none or two names)
                    if lane.skip_fields[q] == field.name:
                        skipped = True
                if skipped:
                    whole = False
                    continue
                var after_state = False
                for q in range(len(lane.state_fields)):  # small-loop(lane leftovers3: none or one name)
                    if lane.state_fields[q] == field.name:
                        after_state = True
                if after_state and len(field.data) >= 8:
                    # lane leftovers3: a result object's STATE handle (prepare's corpus): hashed as the RESULT of the
                    # lane's `after` calls on it (`_after_digest`; its member digest walks paths), the state freed
                    # (as `_function_state`: the handle by its element, element 0 of a scalar handle field, element 1
                    # of a [family, handle] pair, never the last word of the field's bytes)
                    var n_words = field.count() if field.rank > 0 else 1
                    var handle_word = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(
                        field.data.unsafe_ptr()))[unsafe_offset=1 if n_words == 2 and len(field.data) >= 16 else 0])
                    var after_hex = _after_digest(lane, handle_word, held, judge, judged)
                    var after_raw = after_hex.as_bytes()
                    var after_bytes = List[UInt8](capacity=max(len(after_raw), 1))
                    for i in range(len(after_raw)):  # small-loop(the 64 hex digits of one digest)
                        after_bytes.append(after_raw[i])
                    var n_after = len(after_bytes)
                    fields.append(ResultArray(field.name.copy(), 4, 1, n_after, 0, after_bytes^))
                    whole = False
                    continue
                var state_out = False
                var handle_scalar = False
                for q in range(len(plan[].layout.outputs)):  # small-loop(the function's outputs)
                    if plan[].layout.outputs[q].name != field.name:
                        continue
                    if plan[].layout.outputs[q].is_state:
                        state_out = True
                    elif plan[].layout.outputs[q].given_param.byte_length() > 0:
                        # lane w5-verify (2026-12-12): a handle-valued SCALAR of a result-object function (schema
                        # "handle_of" with "given_param": compute_propensity_score's p_model, check_cv's cv,
                        # get_scorer's scorer, tokenizer_for / require_vocabulary's tokenizer) holds a state table
                        # NUMBER. Hashed as that I64 word it made the digest depend on how many states the run held
                        # before the call (the pool's order): causal.compute_propensity_score and
                        # compute_propensity_score gave three digests in three runs (box logs Dec 11 x2, cpc1-0084).
                        # The number is never hashed: the state's member digest is, as a STATE output's
                        handle_scalar = True
                if handle_scalar and len(field.data) >= 8:
                    var given = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(
                        field.data.unsafe_ptr()))[unsafe_offset=len(field.data) // 8 - 1])
                    var given_hex = String("none")
                    if given != 0:
                        var given_entry = member_state_find(given)
                        var lent = False
                        for q in range(len(held)):  # small-loop(the made states: a few)
                            if held[q] == given:
                                lent = True
                        # w7-audit: a fitted state by its member digest (mojolearn_member_digest); an unfitted or
                        # unnamed state (check_cv's cv, get_scorer's scorer, a tokenizer) by its settings, and a state
                        # the call made is freed on every path (it leaked when the digest raised). INTERNAL: no public
                        # function digests an UNFITTED state (mojolearn_member_digest refuses one), so its settings
                        # digest is the core's own (`member_settings_digest_hex`: the verify's measure, no product step)
                        try:
                            if not given_entry[].record.named():
                                given_hex = String("unnamed state")
                            elif given_entry[].record.fitted:
                                given_hex = verify_c_digest(given_entry[].family, given)
                            else:
                                try:
                                    # a state fitted at NEW answers the whole digest (its probe export holds)
                                    given_hex = verify_c_digest(given_entry[].family, given)
                                except:
                                    given_hex = member_settings_digest_hex(given_entry[].plan, given_entry[].record,
                                                                           given_entry[].state)
                        finally:
                            if not lent:
                                # a state the call made for the caller (p_model None): the lane owns it, freed here
                                var given_family = given_entry[].family
                                verify_c_free(given_family, given)
                    var given_raw = given_hex.as_bytes()
                    var given_bytes = List[UInt8](capacity=max(len(given_raw), 1))
                    for i in range(len(given_raw)):  # small-loop(the 64 hex digits of one digest)
                        given_bytes.append(given_raw[i])
                    var n_given = len(given_bytes)
                    fields.append(ResultArray(field.name.copy(), 4, 1, n_given, 0, given_bytes^))
                    whole = False
                    continue
                if state_out and len(field.data) >= 8:
                    # lm1b W-V3 (wired by lane integ2): a STATE output is hashed as the made state's member digest
                    # (mojolearn_member_digest), never its handle number; the state is freed after (the lane owns it)
                    var made = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(
                        field.data.unsafe_ptr()))[unsafe_offset=len(field.data) // 8 - 1])
                    var made_family = _family_of(made)
                    var hex = String("")
                    try:
                        hex = verify_c_digest(made_family, made)
                    finally:
                        verify_c_free(made_family, made)  # (w7-audit: freed when the digest raises too)
                    var raw = hex.as_bytes()
                    var bytes = List[UInt8](capacity=max(len(raw), 1))
                    for i in range(len(raw)):  # small-loop(the 64 hex digits of one digest)
                        bytes.append(raw[i])
                    var n_bytes = len(bytes)
                    fields.append(ResultArray(field.name.copy(), 4, 1, n_bytes, 0, bytes^))
                    whole = False
                    continue
                fields.append(field.copy())
        # lane p1b2 (folded in by lane wire-core2): every FITTED make's member digest beside the RESULT (a fit function
        # answers its own state: its fitted model is what the lane checks; a handle's NUMBER is never hashed)
        for k in range(min(len(held), len(lane.makes))):  # small-loop(the made states: a few)
            if not lane.makes[k].fit:
                continue
            var hex = verify_c_digest(_family_of(held[k]), held[k])
            var bytes = List[UInt8](capacity=max(hex.byte_length(), 1))
            var raw = hex.as_bytes()
            for i in range(len(raw)):  # small-loop(the 64 hex digits of one digest)
                bytes.append(raw[i])
            var n_bytes = len(bytes)
            fields.append(ResultArray(String("state_") + String(k), 4, 1, n_bytes, 0, bytes^))
            whole = False
        # lane fix-verify (round 1: identity.resident-scope.metric-regression / -classification DIFFERS from their
        # same_as twins): the RESULT is hashed under the FUNCTION's path, not the lane's own name, so two lanes calling
        # one function on the same inputs (a resident-scope lane and its scope-less twin) give one digest. A lane
        # without a function_path is named by its function (unchanged). Bits change: the digests of lanes with a
        # function_path (identity.* lanes, all OWED: no reference names them)
        var name = lane.function_path.copy() if lane.function_path.byte_length() > 0 else lane.name.copy()
        if whole:
            digest = verify_c_result_digest(handle, name)  # the RESULT whole: as its caller digests it
        else:
            digest = result_digest_hex(name, fields)
    except error:
        verify_c_result_free(handle)  # a handle 0 or a stale one is left alone
        raise error^
    verify_c_result_free(handle)
    return digest^


# ---- a lane's outcome


def _is_gpu_only_here(lane: VerifyLane) -> Bool:
    return lane.gpu_only and MEMBER_ROUTE_DEVICE == DEVICE_CPU


def _is_cpu_repeat_here(lane: VerifyLane) -> Bool:
    """VerifyLane.cpu_route REPEAT on the CPU column: the lane is its same_as twin but for device='cpu', which is this
    library's own column, so it would only repeat the twin (one Int compare and one compile-time constant a lane)."""
    return lane.cpu_route == VERIFY_CPU_ROUTE_REPEAT and MEMBER_ROUTE_COLUMN_HOST


def _is_cpu_forward_here(lane: VerifyLane) -> Bool:
    """VerifyLane.cpu_route on a GPU column: the lane's device='cpu' states are made through the C functions' forward to
    the CPU column's library beside this one (one Int compare and one compile-time constant a lane)."""
    return lane.cpu_route != VERIFY_CPU_ROUTE_NONE and not MEMBER_ROUTE_COLUMN_HOST


def _asks_device_cpu(keys: List[String], values: List[SchemaValue]) -> Bool:
    """Whether a construction's named values hold device='cpu' (a scan of its few keys)."""
    for i in range(min(len(keys), len(values))):  # small-loop(a construction's named values: a few)
        if keys[i] == "device" and values[i].kind == SCHEMA_VALUE_TEXT and values[i].text == "cpu":
            return True
    return False


def _lane_digest(lane: VerifyLane, tamper: Bool, made: Int) raises -> String:
    """A lane's digest, run whole on the calling thread (its model round trip with it: _ROUNDTRIP_NOW): the form the
    multi-GPU evidence (core/multi_gpu_evidence.mojo) and a lane run outside the pool take. `made`: an estimator
    lane's unfitted state made earlier (taken over and freed on every path), 0 none."""
    var none = 0
    var judged = VerifyJudged()  # (the multi-GPU evidence compares digests only)
    var no_riders = VerifyRiders()  # (lane w520-v1: a run outside the front carries no riders)
    return _lane_digest_kept(lane, tamper, made, _ROUNDTRIP_NOW, none, judged, no_riders)


def _lane_digest_kept(lane: VerifyLane, tamper: Bool, made: Int, roundtrip: Int, mut kept: Int,
                      mut judged: VerifyJudged, mut riders: VerifyRiders) raises -> String:
    """`made`: an estimator lane's unfitted state made earlier (taken over and freed on every path), 0 none. A
    resident lane (lane doors-device, P1: VerifyLane.resident) runs whole inside a caller-held resident scope opened
    on its thread with floor 0 (core/resident_scope.mojo), closed on every path: its fit and calls read their inputs
    from the scope's device copies, and its digest must be its scope-less twin's (same_as). `roundtrip` / `kept`: when
    an estimator lane's model round trip runs (`_estimator_digest`, _ROUNDTRIP_*; a resident lane never runs in the
    pool, so its two runs take the caller's word). `judged`: THE ANSWER of the run that gives the digest (a resident
    lane's: both of its runs, each judged when untampered)."""
    if not lane.resident:
        return _lane_digest_run(lane, tamper, made, roundtrip, kept, judged, riders)
    var scope = resident_open(0)
    var digest = String("")
    try:
        # doors-device-audit: the lane runs TWICE in its scope: the first run puts its inputs (a metric program keeps
        # an input on its second sight only: core/resident_scope.mojo `resident_metric_slots`), the second reads them
        # from the scope's device copies and is the lane's digest; untampered, the two must agree
        # (2026-12-17) a function lane's two runs hand the SAME buffers, as a caller of the scope does (it promises
        # them unchanged and allocated until the close: core/resident_scope.mojo THE IDENTITY RULE): with a fresh copy
        # per run, the second run's inputs were new buffers, and an input kept by its buffer was found again only
        # when the allocator happened to give the copy the first run's address
        var shared = lane.arrays.copy()
        var first_judged = VerifyJudged()
        var first = _lane_digest_run_shared(lane, False, made, roundtrip, kept, first_judged, shared)
        if not tamper and first_judged.answer == VERIFY_ANSWER_WRONG:
            judged.wrong(first_judged.text.copy())  # (a tamper run judges nothing)
        digest = _lane_digest_run_shared(lane, tamper, 0, roundtrip, kept, judged, shared)
        if not tamper and first != digest:
            raise Error("RuntimeError: " + _WORDS + "the resident lane's second run in its scope (inputs from the "
                + "scope's device copies) gave " + digest + ", its first gave " + first)
        # doors-device-audit: the lane must really have run INSIDE its scope on a GPU column (some input put or
        # found in it), else its same_as pair would compare two scope-less runs and pass whatever the scope does.
        # The CPU column keeps nothing resident by design (core/resident_scope.mojo `resident_offer_scope`)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var counts = resident_stats(scope)
            var used = 0
            for i in range(len(counts)):  # small-loop(the scope's caches: one per family and mode)
                used += counts[i].uploads + counts[i].hits
            if used == 0:
                raise Error("RuntimeError: " + _WORDS + "the resident lane kept no input in its scope (no upload or "
                    + "hit): its calls ran outside the scope, so its same_as pair proves nothing")
    except error:
        try:
            resident_close(scope)
        except:
            pass  # the lane's own refusal is the one reported
        raise error^
    resident_close(scope)
    return digest^


def _lane_digest_run_shared(lane: VerifyLane, tamper: Bool, made: Int, roundtrip: Int, mut kept: Int,
                            mut judged: VerifyJudged, mut arrays: List[VerifyArray]) raises -> String:
    """A resident lane's run in its scope: a function lane (not a refusal) over `arrays`, the copy both of its runs
    share; any other lane as `_lane_digest_run`."""
    if lane.kind == VERIFY_KIND_FUNCTION and lane.expect_refusal.byte_length() == 0:
        var no_riders = VerifyRiders()  # (a resident lane has no riders: tools/ops/gen_verify_table.py check_riders)
        return _function_digest(lane, tamper, judged, arrays, no_riders)
    var none_riders = VerifyRiders()
    return _lane_digest_run(lane, tamper, made, roundtrip, kept, judged, none_riders)


def _makes_layer(lane: VerifyLane) raises -> Bool:
    """Whether an estimator lane's own state is a neural layer (family NN_LAYER), whose construction with no seed draws
    from the process's default sequence. One name lookup per lane run."""
    var index = _class_index(_lane_index(lane))
    return index >= 0 and schema_estimator_ref(index)[].family == MEMBER_FAMILY_NN_LAYER


def _lane_digest_run(lane: VerifyLane, tamper: Bool, made: Int, roundtrip: Int, mut kept: Int,
                     mut judged: VerifyJudged, mut riders: VerifyRiders) raises -> String:
    """`_lane_digest_kept`'s body (the lane's run, a resident lane's inside its scope). A lane that calls functions or
    makes other states, and a neural layer's own lane, runs with a new default sequence (core/default_stream.mojo:
    mojolearn.nn.init with no generator, a layer made with no seed) and the caller's is put back after it, so its draws
    do not depend on what the process drew before and the verify moves none of the caller's (lanes w710a, w714). None of
    these runs on the pool (`VerifyLane.builds`, `_makes_layer`; `_pool_outcome`), so no pool thread touches the
    sequence; a resident function lane (`_lane_digest_run_shared`) keeps the caller's, and none draws without a
    Generator."""
    if lane.kind != VERIFY_KIND_FUNCTION and not lane.builds() and not _makes_layer(lane):
        return _lane_digest_body(lane, tamper, made, roundtrip, kept, judged, riders)
    var profile = String("")
    if _names_function(lane, "set_numeric_profile"):
        profile = np_default(NP_USE_INFERENCE)
    var scope = resident_active()
    var callers = default_stream_get()
    default_stream_put(0)
    try:
        var digest = _lane_digest_body(lane, tamper, made, roundtrip, kept, judged, riders)
        default_stream_put(callers)
        _settings_put_back(lane, profile, scope)
        return digest^
    except error:
        default_stream_put(callers)
        try:
            _settings_put_back(lane, profile, scope)
        except:
            pass  # the lane's own refusal is the one reported
        raise error^


def _names_function(lane: VerifyLane, path: StaticString) -> Bool:
    """Whether the lane calls the public function `path`: its own function or one of its calls. A few text compares, once
    per lane run."""
    if lane.function_path == path:
        return True
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a few)
        if lane.calls[c].function == path:
            return True
    return False


def _settings_put_back(lane: VerifyLane, profile: String, scope: Int) raises:
    """lane w863: the process's own settings as they were before a lane that sets them ran, so no later lane and no later
    call of the caller sees them moved: the default inference profile (`profile`, "" for a lane that sets none) and the
    calling thread's resident scope (`scope`: the one open before the run, MEMBER_SCOPE_NONE for none). A lane that
    leaves a scope of its own open has it closed here and is refused: its close closed nothing."""
    if profile.byte_length() > 0:
        _ = np_set_default(profile, NP_USE_INFERENCE)
    var left = resident_active()
    if left == scope or left == MEMBER_SCOPE_NONE:
        return
    resident_close(left)
    raise Error("RuntimeError: " + _WORDS + lane.name + " left the resident scope it opened open")


def _lane_digest_body(lane: VerifyLane, tamper: Bool, made: Int, roundtrip: Int, mut kept: Int,
                      mut judged: VerifyJudged, mut riders: VerifyRiders) raises -> String:
    """The lane's run by its kind (`_lane_digest_run`)."""
    if lane.expect_refusal.byte_length() > 0:
        return _refusal_digest(lane, tamper, made, roundtrip, kept, judged)
    if lane.kind == VERIFY_KIND_FUNCTION:
        return _function_digest_riders(lane, tamper, judged, riders)
    return _estimator_digest(lane, tamper, made, roundtrip, kept, judged, riders)


def _refusal_digest(lane: VerifyLane, tamper: Bool, made: Int, roundtrip: Int, mut kept: Int,
                    mut judged: VerifyJudged) raises -> String:
    """lane verify-in-core (2026-12-08; the old Python verify's refusal checks: a closed model, an unsupported value,
    a norm the clip refuses): the lane's run must be REFUSED in words that hold `lane.expect_refusal`, read as a
    caller reads them (the C entry's last error: core/verify_c.mojo `verify_c_refusal`); its digest is the SHA-256 of
    those expected words (the same on every column), else the lane is refused in words saying what happened instead.
    The state is freed on every path by the run itself (a run that was NOT refused and kept its fitted state for a
    later round trip frees it here: the lane is refused).
    THE ANSWER of such a lane is its refusal's words (a refusal expectation): an untampered run that is refused in
    them is CORRECT, one that is not refused or refused in other words is WRONG (and REFUSED, as before); under the
    answer tamper the words looked for are moved by one byte, so the lane reads WRONG. A tamper run judges nothing."""
    var words = String("")
    var fitted = 0
    var inner = VerifyJudged()  # (a refusal lane states no output expectation: its run judges nothing else)
    try:
        if lane.kind == VERIFY_KIND_FUNCTION:
            _ = _function_digest(lane, tamper, inner)
        else:
            var no_riders = VerifyRiders()  # (a refusal lane has no riders: tools/ops/gen_verify_table.py check_riders)
            _ = _estimator_digest(lane, tamper, made, roundtrip, fitted, inner, no_riders)
    except error:
        words = String(error)
    _free_handle(fitted)  # (0 unless the run was not refused and kept its state: nothing to round trip)
    if words.byte_length() == 0:
        var not_refused = (String("ValueError: ") + _WORDS + lane.name + " was not refused (expected: "
            + lane.expect_refusal + ")")
        if not tamper:
            judged.wrong(not_refused.copy())
        raise Error(not_refused)
    words = _refusal_judged(words, lane.expect_refusal)
    if words.find(lane.expect_refusal) < 0:
        var other = String("ValueError: ") + _WORDS + lane.name + " was refused in other words: " + words
        if not tamper:
            judged.wrong(other.copy())
        raise Error(other)
    if not tamper:
        # the answer judged apart from the digest, so the answer tamper moves the answer only (the digest, the stated
        # words' SHA-256, is the one it was): the words looked for, moved by one byte no refusal holds
        var stated = lane.expect_refusal.copy()
        if lane.tamper_answer:
            stated += chr(1)
        if words.find(stated) < 0:
            judged.wrong(String("ValueError: ") + _WORDS + lane.name + " was refused in other words than '"
                + _short(stated) + "': " + _short(words))
        else:
            judged.correct()
    return sha256_hex_text(lane.expect_refusal)


def _outcome_of(lane: VerifyLane, tamper: Bool, made: Int, pool: Bool, mut kept: Int,
                mut riders: VerifyRiders) -> VerifyOutcome:
    """`_outcome_run` with its wall time (lane fixtures-fast round 2: VerifyOutcome.ns, two clock reads a lane, the
    form of the peer wait's `perf_counter_ns` below). Never raises."""
    var start = perf_counter_ns()
    var got = _outcome_run(lane, tamper, made, pool, kept, riders)
    got.ns = Int(perf_counter_ns() - start)
    if not lane.states_answer():
        # THE ANSWER: a lane that states no expectation is digest only, whatever its run did (listed by the generator
        # in core/verify_expectations.tsv, the work list of its cases)
        got.answer = VERIFY_ANSWER_NONE
        got.answer_text = String("")
    return got^


# ---------------------------------------------------------------- THE MULTI-DRIVER CHECK (lane w507, 2026-12-19)
# Andrew, 2026-12-19: "it is supposed to be a multi DRIVER single gpu check in verify". Every lane of a multi-device
# driver (a lane that names a `devices` value: the parallel_classical / parallel_ensemble drivers, DistributedProgram,
# PartitionedProgram, Sequential's devices=, the byte LM trainer; and the optimizer's step_all_reduce) runs a second
# time with each `devices` value rewritten to TWO RANKS ON THE LANE'S ONE DEVICE, under the multi-driver check's logical
# ranks (core/device_plan.mojo: the admissions take the repeated index on this thread, every rank opens its own context
# and stream, the optimizer's plan is two ranks): the drivers split, move and fold exactly as on two GPUs, and the run
# must give the lane's own one-device digest. A run that bound device plans must also have spread: a plan of two ranks
# with work on both, or two of a driver's one-device unit plans (THE SPREAD RULE: equal digests of work that stayed on
# one rank prove nothing). Untampered runs only; every column (on the CPU column the ranks are host workers). WHICH
# LANES: every one whose driver has a two-rank form on this column; a driver that has none by a stated fact (an
# offloaded replay, fewer logical shards or stages than ranks, the CPU library's one-device doors) is not rerun, decided
# before the run by THE TABLE (core/verify_devices.mojo `multi_driver_fact`), and a refusal of the rerun fails the lane
# on every column: no refusal's words are read (2026-12-20; the first CPU and Mac runs). It is part
# of the lane, so it is in the one verification of every release, on every device, public, through the C functions.
# Two different vendors' GPUs at once is the one-time cross-vendor test (core/multi_gpu_evidence.mojo), never this.
# A lane whose run joins a Coordinator (its peer is another process or thread) or that expects a refusal is not rerun.
comptime _MULTI_DRIVER_RANKS = 2


def _multi_driver_lane(lane: VerifyLane) -> Bool:
    """True for a lane of a multi-device driver (the section's note)."""
    if lane.expect_refusal.byte_length() > 0:
        return False
    var step_all_reduce = False
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a dozen)
        var m = lane.calls[c].method
        if m == "join" or m == "leave" or m == "run":
            return False
        if m == "step_all_reduce":
            step_all_reduce = True
    if not (step_all_reduce or verify_lane_device(lane) >= 0):
        return False
    # THE TABLE (core/verify_devices.mojo THE TABLE OF THE MULTI-DRIVER CHECK): a driver that has no two-rank form
    # (an offloaded replay; fewer logical shards or stages than ranks; the CPU library's one-device doors) is not
    # rerun, by a stated fact about the driver and the column, decided here before anything runs
    return multi_driver_fact(lane, _MULTI_DRIVER_RANKS, MEMBER_ROUTE_COLUMN_HOST).byte_length() == 0


def _multi_driver_check(lane: VerifyLane, digest: String, mut riders: VerifyRiders) raises:
    """THE MULTI-DRIVER CHECK of `lane` (the section's note), whose one-device digest is `digest`; raises the words of a
    difference or of a run that did not spread. Lane w520-v1 (B3/B5): an owner's riders ride the two-rank run too, and
    each rider's digest there must be the one the one-device run gave it (`riders.digests`), so a difference that leaves
    the owner's own digest equal still fails (a forest that differs where 32 scores do not). Audit w520-v1a: such a
    difference fails THAT RIDER by name (its refusal words, `_rider_outcomes`), as its own lane's check failed it
    before; a two-rank run that was refused or did not spread fails the owner and every rider (none of their two-rank
    digests proves anything); the owner's own difference fails the owner (each rider keeps its own comparison)."""
    var variant = lane.copy()
    var device = verify_lane_device(lane)
    var ranks = List[Int](length=_MULTI_DRIVER_RANKS, fill=max(device, 0))
    _ = verify_devices_rewrite(variant, ranks, ranks)
    device_plan_logical_set(_MULTI_DRIVER_RANKS)
    var got = String("")
    var plans = 0
    var wide = 0
    var units = 0
    var used = 0
    var twin = riders.twin()
    try:
        _ = device_plan_log_take()
        _ = device_plan_ranks_take()
        var none = 0
        var judged = VerifyJudged()  # (the multi-driver run compares digests only)
        got = _lane_digest_kept(variant, False, 0, _ROUNDTRIP_NOW, none, judged, twin)
        var logged = device_plan_log_take()
        plans = len(logged)
        for p in range(len(logged)):  # small-loop(the plans the run bound: a few)
            if len(logged[p]) > 1:
                wide += 1
            elif len(logged[p]) == 1:
                units += 1
        used = device_plan_ranks_take()
    except error:
        device_plan_logical_set(0)
        # a refusal of the rerun fails the lane, on every column: which lanes are rerun is decided before the run by
        # the table (`_multi_driver_lane`), never by a refusal's words afterwards
        var refused = (String("RuntimeError: ") + _WORDS + lane.name + ": the multi-driver run ("
            + String(_MULTI_DRIVER_RANKS) + " ranks on device " + String(max(device, 0)) + ") was refused: "
            + String(error))
        _riders_refused(refused, riders)  # (audit w520-v1a: their two-rank run is the owner's)
        raise Error(refused)
    device_plan_logical_set(0)
    if plans > 0 and not ((wide > 0 and used >= 2) or units >= 2):
        var narrow = (String("RuntimeError: ") + _WORDS + lane.name + ": the multi-driver run bound " + String(plans)
            + " device plans and its work reached " + String(used) + " rank(s): the fixture is under the driver's "
            + "split, so equal digests would prove nothing")
        _riders_refused(narrow, riders)  # (audit w520-v1a: no rider's equal digest proves anything either)
        raise Error(narrow)
    for r in range(len(twin.lanes)):  # small-loop(the owner's riders: a few)
        # each rider's two-rank digest against the one its one-device run gave (a rider refused there is red already)
        if (r < len(riders.digests) and r < len(riders.refusals) and riders.refusals[r].byte_length() == 0
                and twin.digests[r] != riders.digests[r]):
            var said = String("no digest (") + twin.refusals[r] + ")"
            if twin.digests[r].byte_length() > 0:
                said = twin.digests[r].copy()
            # (the words built first, in a local: no read of `riders` lives while its refusal is written)
            var words = (String("RuntimeError: ") + _WORDS + twin.lanes[r].name + ": the multi-driver run ("
                + String(_MULTI_DRIVER_RANKS) + " ranks on device " + String(max(device, 0)) + ") of its owner lane '"
                + lane.name + "' gave " + said + ", the one-device run " + riders.digests[r])
            riders.refusals[r] = words^
    if got != digest:
        raise Error("RuntimeError: " + _WORDS + lane.name + ": the multi-driver run (" + String(_MULTI_DRIVER_RANKS)
            + " ranks on device " + String(max(device, 0)) + ") gave " + got + ", the one-device run " + digest)


def _riders_refused(words: String, mut riders: VerifyRiders):
    """Audit w520-v1a: every rider that the one-device run did not already refuse refused with `words` (a check of the
    owner's run that holds for its riders' calls too: the multi-driver run refused or not spread)."""
    for r in range(len(riders.refusals)):  # small-loop(the owner's riders: a few)
        if riders.refusals[r].byte_length() == 0:
            riders.refusals[r] = words.copy()


# ---------------------------------------------------------------- THE CPU ROUTE RERUN (lane w520-v1, 2026-12-20; B2)
# Was 17 `.cpu` twin lanes: each its twin's source with device='cpu' (some also threaded=False), held to the twin by
# same_as. Now the device is a value of the one lane (VerifyLane.cpu_rerun_keys): after the lane's untampered digest it
# runs again with those values set, as THE CPU ROUTE (on a GPU column every device='cpu' state is made by the CPU
# column's library beside this one through the C functions' forward, and `_made` refuses a GPU library that made it
# itself), and must give the same digest. On the CPU column device='cpu' is the library's own, so the rerun runs there
# only when it sets another value too (threaded=False: the single-thread arm, which the old twins ran on every column).
# Untampered runs only, as the same-run equality was. One length test per lane run for every other lane.


def _cpu_rerun_here(lane: VerifyLane) -> Bool:
    """Whether the lane's CPU route rerun runs on this column (section note)."""
    if len(lane.cpu_rerun_keys) == 0:
        return False
    if not MEMBER_ROUTE_COLUMN_HOST:
        return True
    for k in range(len(lane.cpu_rerun_keys)):  # small-loop(the rerun's values: one or two)
        if lane.cpu_rerun_keys[k] != "device":
            return True
    return False


def _cpu_rerun_words(lane: VerifyLane) -> String:
    """The rerun's values in words ("device='cpu', threaded" ...), for its refusals."""
    var words = String("")
    for k in range(len(lane.cpu_rerun_keys)):  # small-loop(the rerun's values: one or two)
        if k > 0:
            words += ", "
        words += lane.cpu_rerun_keys[k]
    return words^


def _cpu_rerun_check(lane: VerifyLane, digest: String) raises:
    """THE CPU ROUTE RERUN of `lane`, whose own digest is `digest` (section note); raises the words of a refusal or of
    a different digest."""
    var variant = lane.copy()
    variant.cpu_rerun_keys = List[String]()
    variant.cpu_rerun_values = List[SchemaValue]()
    variant.same_as = String("")
    variant.cpu_route = VERIFY_CPU_ROUTE_FORWARD
    var at = lane.cpu_rerun_call
    if at >= len(variant.calls):
        raise Error("RuntimeError: " + _WORDS + lane.name + "'s CPU route rerun names call " + String(at) + " of "
            + String(len(variant.calls)))
    for k in range(len(lane.cpu_rerun_keys)):  # small-loop(the rerun's values: one or two)
        # (the names are read from a copy: no borrow of the names lives while the values are written; an if, not a
        # conditional expression of two lists: audit w520-v1a, the form the rest of this file uses)
        var names = List[String]()
        if at < 0:
            names = variant.keys.copy()
        else:
            names = variant.calls[at].keys.copy()
        var found = -1
        for i in range(len(names)):  # small-loop(a construction's named values: a few)
            if names[i] == lane.cpu_rerun_keys[k]:
                found = i
        if at < 0:
            if found >= 0:
                variant.values[found] = lane.cpu_rerun_values[k].copy()
            else:
                variant.keys.append(lane.cpu_rerun_keys[k].copy())
                variant.values.append(lane.cpu_rerun_values[k].copy())
        else:
            if found >= 0:
                variant.calls[at].values[found] = lane.cpu_rerun_values[k].copy()
            else:
                variant.calls[at].keys.append(lane.cpu_rerun_keys[k].copy())
                variant.calls[at].values.append(lane.cpu_rerun_values[k].copy())
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # a GPU install without the CPU column's library beside it cannot serve device='cpu', and says so (a red
        # lane, never skipped), as a device='cpu' lane said before
        var absent = column_forward_cpu_refusal(COLUMN_FORWARD_ABI_VERSION)
        if absent.byte_length() > 0:
            raise Error("RuntimeError: " + _WORDS + lane.name + "'s CPU route rerun (" + _cpu_rerun_words(lane)
                + ") makes a state with device='cpu', which this " + member_route_column_name() + " library serves "
                + "through the CPU column's library beside it, and this install has none: " + absent)
    var got = String("")
    try:
        got = _lane_digest(variant, False, 0)
    except error:
        raise Error("RuntimeError: " + _WORDS + lane.name + ": the CPU route rerun (" + _cpu_rerun_words(lane)
            + ") was refused: " + String(error))
    if got != digest:
        raise Error("RuntimeError: " + _WORDS + lane.name + ": the CPU route rerun (" + _cpu_rerun_words(lane)
            + ") gave " + got + ", the lane's own run " + digest + "; they must be equal")


def _outcome_lane(lane: VerifyLane, tamper: Bool, made: Int, pool: Bool, mut kept: Int,
                  mut riders: VerifyRiders) -> VerifyOutcome:
    """Lane `lane` run on this column and compared (module note); never raises: a refusal is the REFUSED outcome with
    its words. `made`: an estimator lane's unfitted state the pool made (its first digest takes it over), 0 none; it
    is freed on every path. `pool`: the run is a pool task's (not the verify's own thread): a round-trip lane's
    FITTED STATE is answered in `kept`, alive, for its model round trip after the pool (`verify_run_roundtrip`: the
    front runs it on its own thread and frees the state); `kept` 0 on every other path, a refusal included."""
    kept = 0
    var pending = made
    if _is_gpu_only_here(lane):
        _free_handle(pending)
        return VerifyOutcome(VERIFY_OUTCOME_NOT_ON_COLUMN, String(""), lane.expected.copy(),
                             String("its kernels exist on a GPU column only, and this library is the CPU column"))
    if _program_device_absent(lane):
        _free_handle(pending)
        return VerifyOutcome(VERIFY_OUTCOME_NOT_ON_COLUMN, String(""), lane.expected.copy(),
                             String("its program reads arrays on a CUDA or ROCm device, and this ")
                             + member_route_column_name() + " library takes host arrays only")
    if _is_cpu_repeat_here(lane):
        # THE CPU ROUTE: on the CPU column device='cpu' is the library's own, so the lane would run its twin again;
        # every GPU column runs it through the forward
        _free_handle(pending)
        return VerifyOutcome(VERIFY_OUTCOME_NOT_ON_COLUMN, String(""), lane.expected.copy(),
                             String("on the CPU column it would repeat lane '") + lane.same_as
                             + "' (only device='cpu' differs, and the CPU is this library's own column); every GPU "
                             + "column runs it through its C functions' forward to the CPU column's library")
    if _is_cpu_forward_here(lane):
        # THE CPU ROUTE on a GPU column: its device='cpu' states are made by the CPU column's library beside this one;
        # an install without that library cannot serve device='cpu', and says so (a red lane, never skipped). One
        # check per such lane (the open is kept for the process)
        var absent = column_forward_cpu_refusal(COLUMN_FORWARD_ABI_VERSION)
        if absent.byte_length() > 0:
            _free_handle(pending)
            return VerifyOutcome(VERIFY_OUTCOME_REFUSED, String(""), lane.expected.copy(),
                                 String("RuntimeError: ") + _WORDS + lane.name + " makes a state with device='cpu', "
                                 + "which this " + member_route_column_name() + " library serves through the CPU "
                                 + "column's library beside it, and this install has none: " + absent)
    if lane.refusal_cpu_only and MEMBER_ROUTE_DEVICE != DEVICE_CPU:
        # lane verify-in-core round 2 (VerifyLane.refusal_cpu_only): the CPU library's refusal; a GPU column serves it
        _free_handle(pending)
        return VerifyOutcome(VERIFY_OUTCOME_NOT_ON_COLUMN, String(""), lane.expected.copy(),
                             String("its refusal is the CPU column's; a GPU column serves the call"))
    var fitted = 0  # a pool lane's fitted state, kept for its round trip (0 none)
    var judged = VerifyJudged()  # THE ANSWER of the run that gives the digest (UNJUDGED until a check runs)
    var base_riders = riders.twin()  # lane w520-v1: the riders' untampered digests of a tamper run's baseline
    try:
        var expected = lane.expected.copy()
        var note = String("")
        if tamper and (expected.byte_length() == 0 or riders.owed()):
            # no reference yet (the owner's, or a rider's): the tampered digest is compared with this run's own
            # untampered one (in a pool task that baseline run keeps no state: its round trip is the lane's next
            # run's); its answer is not this run's (a tamper run reports its answer UNJUDGED)
            var first = pending
            pending = 0  # handed over: `_lane_digest_kept` frees it on every path
            var none = 0
            var baseline = VerifyJudged()
            var untampered = _lane_digest_kept(lane, False, first, _ROUNDTRIP_SKIP if pool else _ROUNDTRIP_NOW, none,
                                               baseline, base_riders)
            if expected.byte_length() == 0:
                expected = untampered^
                note = String("tamper: compared with this run's untampered digest (no reference recorded)")
        var use = pending
        pending = 0
        var digest: String
        if tamper and probe_value(lane.bump) >= 0:
            # lane w872: the choices past the arrays move a value the lane states (`_move_value`), so the lane runs as
            # one that states that value, no word of its arrays moved. The state made from its own values is not it;
            # the run is not judged (its expectations are the unmoved lane's)
            _free_handle(use)
            var stated = lane.copy()
            _move_value(stated, lane.bump)
            var unjudged = VerifyJudged()
            digest = _lane_digest_kept(stated, False, 0, _ROUNDTRIP_LATER if pool else _ROUNDTRIP_NOW, fitted,
                                       unjudged, riders)
            for r in range(len(riders.answers)):  # small-loop(the owner's riders: a few)
                riders.answers[r] = VERIFY_ANSWER_UNJUDGED
                riders.answer_texts[r] = String("")
        else:
            digest = _lane_digest_kept(lane, tamper, use, _ROUNDTRIP_LATER if pool else _ROUNDTRIP_NOW, fitted,
                                       judged, riders)
        kept = fitted
        if not tamper and _multi_driver_lane(lane):
            # THE MULTI-DRIVER CHECK (lane w507): two ranks on this one device (an owner's riders ride it too)
            _multi_driver_check(lane, digest, riders)
        if not tamper and _cpu_rerun_here(lane):
            _cpu_rerun_check(lane, digest)   # THE CPU ROUTE RERUN (lane w520-v1, B2): device='cpu', the same digest
        if not tamper and judged.answer == VERIFY_ANSWER_UNJUDGED and lane.states_answer():
            # the run gave its digest and never reached the outputs its expectations name (a digested call that
            # made a state, a lane whose digest is not its call's): a check that did not run is never a pass
            judged.wrong(String("ValueError: ") + _WORDS + lane.name + ": its run gave a digest and judged none of "
                + "the expectations its case states (no judged call reached them)")
        var got: VerifyOutcome
        if expected.byte_length() == 0:
            got = VerifyOutcome(VERIFY_OUTCOME_OWED, digest^, String(""),
                                String("no reference recorded (tools/ops/gen_verify_table.py --record)"))
        elif digest == expected:
            got = VerifyOutcome(VERIFY_OUTCOME_MATCHED, digest^, expected^, note^)
        else:
            got = VerifyOutcome(VERIFY_OUTCOME_DIFFERS, digest^, expected^, note^)
        got.answer = judged.answer
        swap(got.answer_text, judged.text)
        if len(riders.lanes) > 0:
            _rider_outcomes(tamper, base_riders, riders)  # lane w520-v1 (B3): each rider under its own name
        return got^
    except error:
        _free_handle(pending)  # not yet handed over (0 once it was)
        _free_handle(fitted)  # a kept fitted state of a run that then refused (0 otherwise)
        kept = 0
        var refused = VerifyOutcome(VERIFY_OUTCOME_REFUSED, String(""), lane.expected.copy(), String(error))
        refused.answer = judged.answer  # UNJUDGED, or WRONG when its check ran first (a refusal lane's words)
        swap(refused.answer_text, judged.text)
        if len(riders.lanes) > 0:
            if riders.reached:
                # audit w520-v1a: the owner was refused after its riders' calls ran (its own call, its round trip, its
                # multi-driver check): each rider keeps the outcome its own call gave (`_rider_outcomes`; a rider the
                # multi-driver check found different carries those words), the owner's refusal is the owner's
                _rider_outcomes(tamper, base_riders, riders)
            else:
                # lane w520-v1 (B3): the owner's run was refused before any rider's call (its construction or fit), so
                # no rider's digest is held (its fit is the owner's)
                _riders_like(VERIFY_OUTCOME_REFUSED, String("RuntimeError: ") + _WORDS + "its owner lane '"
                    + lane.name + "' was refused, and this rider's call runs on its fit: " + refused.text, riders)
        return refused^


def _outcome_run(lane: VerifyLane, tamper: Bool, made: Int, pool: Bool, mut kept: Int,
                 mut riders: VerifyRiders) -> VerifyOutcome:
    """`_outcome_lane` with the owner's riders (lane w520-v1, THE RIDERS): their results cleared first, and when the
    owner did not run on this column (NOT_ON_COLUMN, or REFUSED before its run) every rider answers the same, each
    with its own reference. Never raises."""
    if len(riders.lanes) > 0:
        riders.reset()
        riders.outcomes = List[VerifyOutcome]()
    var got = _outcome_lane(lane, tamper, made, pool, kept, riders)
    if len(riders.lanes) > 0 and len(riders.outcomes) == 0:
        _riders_like(got.outcome, got.text, riders)
    return got^


def _trace_lane(which: Int, name: String, what: StaticString):
    """Lane rt2 (the verify part's segmentation fault, smokes cfcc7709c5 and ab258b816e, right after "verify column":
    inside the parallel run): with MOJOLEARN_VERIFY_TRACE=1 (read ONCE per run by the front, core/core_verify.mojo
    `_outcomes_of`, and handed over in the ask) each lane's phase printed and FLUSHED before it runs, so a crash names
    its lane and its phase (pool construct, pool fit, serial). No trace: never called (one Bool test per lane). Never
    raises. (Sub-lane split-verify: the pool's phases print here, in the unit that runs the lane, with the name of the
    lane it built; the same words.)"""
    print("mojolearn verify trace:", what, which, name, flush=True)


def _pool_outcome(lane: VerifyLane, which: Int, tamper: Bool, mut deferred: Bool, mut kept: Int,
                  mut riders: VerifyRiders, trace: Bool = False) -> VerifyOutcome:
    """A pool task's lane (module note, PARALLEL PLAN): an estimator lane of a GIL_FREE kind runs here; any other
    lane is left for the serial pass (`deferred`). The kind is known only once a state exists (a construction is safe
    on any thread, capi/mojolearn_core.h THREADS): a GIL_FREE lane's state is the one its digest fits, and a lane
    whose state is not GIL_FREE hands its unfitted state to the serial pass in `kept` (lane AUDIT-VERIFY: both were
    freed here and made again, one wasted construction per estimator lane); `kept` 0: nothing handed. The lane's bump
    (lane core-verify-commands: a challenge run's units; 1 otherwise) and its same_as are set and read by
    `verify_serve`. (Sub-lane split-verify: was `_parallel_outcome(which, ...)`, which built lane `which` itself; the
    unit's table builds it now, and a lane its table cannot build is deferred by `verify_serve_refused`, as the
    `except` below defers it.)
    Lane w110-verify-c-interface (THE C ENTRIES ON A POOL THREAD; core/process_lock.mojo R1): every step here is a C
    entry's call, and a pool task may wait for no lock of level 1 or 2 (the verify's own thread holds the process
    lock while it waits for the pool): a GIL_FREE kind's construction, fit, calls, reads, digest, save and free take
    none; a MEMBER_STATE_LOCKED kind's take its state lock, so such a lane is left to the serial pass; and a LOAD
    always takes the process lock, so a round-trip lane that RAN here (`deferred` False) answers its FITTED STATE in
    `kept`: the front runs its model round trip on its own thread after the pool and frees it
    (`verify_run_roundtrip`)."""
    deferred = True
    kept = 0
    try:
        if (lane.kind != VERIFY_KIND_ESTIMATOR or _is_gpu_only_here(lane) or _is_cpu_repeat_here(lane)
                or _is_cpu_forward_here(lane) or lane.builds() or lane.resident or _cpu_rerun_here(lane)):
            # lane VERIFY-COVER: a lane that makes other states first (or gives a grid) runs on the calling thread; a
            # resident lane runs whole inside its scope on the calling thread (its round trip with it); a lane whose
            # states the CPU column's library makes (THE CPU ROUTE on a GPU column: that library's locks, not this
            # library's capability mask, decide its threads) runs in the serial pass
            return VerifyOutcome()
        var index = _class_index(_lane_index(lane))
        if index < 0 or schema_estimator_ref(index)[].family == MEMBER_FAMILY_ENSEMBLE:
            return VerifyOutcome()
        var family = schema_estimator_ref(index)[].family
        if family == MEMBER_FAMILY_NN_LAYER:
            # lane w714: a layer made with no seed draws from the process's one default sequence, in the order of the
            # calls (core/default_stream.mojo): its lane is made and run on the verify's own thread, never made here
            return VerifyOutcome()
        if lane.call_method.byte_length() > 0:
            # lane w110-verify-c-interface: a call that MAKES A STATE (BpeVocabularyTrainer.train) is digested and
            # freed through that state's own entries, whose kind (and so its lock) is known only once it exists: such a
            # lane runs in the serial pass. One method lookup per lane with a call
            ref called = schema_estimator_ref(index)[]
            var cm = schema_method_find(called, lane.call_method)
            if cm >= 0 and called.methods[cm].has_state_output():
                return VerifyOutcome()
        if len(riders.lanes) > 0:
            # lane w520-v1 (B3): a rider whose call makes a state is digested through that state's own entries too:
            # the owner and its riders then run in the serial pass
            ref owner_class = schema_estimator_ref(index)[]
            for r in range(len(riders.lanes)):  # small-loop(the owner's riders: a few)
                var rm = schema_method_find(owner_class, riders.lanes[r].call_method)
                if rm >= 0 and owner_class.methods[rm].has_state_output():
                    return VerifyOutcome()
        # lane leftovers-a (rt2 hypothesis (a), the verify run's segmentation fault): CHECK FIRST, CONSTRUCT AFTER. A
        # family whose union capability mask has no MEMBER_GIL_FREE has no kind that may run on a pool thread, so its
        # lane is left to the serial pass before anything is made here (was: every such lane's NEW ran on a pool
        # thread, then was handed over). One route resolve and one metadata call per lane, once per verify run; the
        # kind-exact test below still decides for a family with some GIL_FREE kinds.
        member_state_publish_late(family)  # a late family's entry (locked; a no-op once published)
        var any_plan = member_route(family, MEMBER_ROUTE_KIND_ANY, MEMBER_ROUTE_DEVICE_DEFAULT,
                                    MEMBER_ROUTE_MODE_DEFAULT, -1)
        var whole = MemberCall(any_plan.route, 0)
        if (member_call(any_plan.member, MEMBER_OP_CAPABILITIES, whole) & MEMBER_GIL_FREE) == 0:
            return VerifyOutcome()
        var none = List[Int]()  # no earlier makes (`builds` is False): no allocation
        if trace:
            _trace_lane(which, lane.name, "pool construct")
        var handle = _estimator_state(lane, none)
        var free_kind = False
        try:
            # rt4: the state's own entry (a from_arrays forest is a RandomForest* state, whichever name made it)
            var mask = member_state_find(handle)[].record.mask
            free_kind = (mask & MEMBER_GIL_FREE) != 0
            if free_kind and (mask & MEMBER_STATE_LOCKED) != 0:
                # lane w110-verify-c-interface: the C entries take a MEMBER_STATE_LOCKED kind's own state lock (level
                # 2), which a pool task never takes (core/process_lock.mojo R1): such a lane runs in the serial pass
                free_kind = False
        except:
            pass
        if not free_kind:
            kept = handle  # the serial pass fits it on the calling thread
            return VerifyOutcome()
        deferred = False
        if trace:
            _trace_lane(which, lane.name, "pool fit and digest")
        # `kept`: its fitted state, for the round trip
        var got = _outcome_of(lane, tamper, handle, True, kept, riders)
        if trace:
            _trace_lane(which, lane.name, "pool done")
        return got^
    except:
        # anything refused here (the table, the construction) is run again, and reported, by the serial pass
        deferred = True
        kept = 0
        return VerifyOutcome()


def verify_run_roundtrip(name: String, handle: Int, mut ns: Int) -> String:
    """A POOL LANE'S MODEL ROUND TRIP, run by the front on the verify's own thread after the pool joined
    (core/core_verify.mojo `_outcomes_of`): the fitted state `handle` the lane named `name` kept (`_pool_outcome`'s
    `kept` of a lane that ran) saved, loaded and compared (`_roundtrip_check`: mojolearn_model_save,
    mojolearn_model_load_as), then freed on every path. Answers "" when the round trip holds, else the refusal's words
    (the front makes the lane REFUSED with them); its wall time is added to `ns` (the lane's time). SERIAL BY NATURE:
    a load takes the process lock (core/process_lock.mojo: one load at a time per process), which the verify's own
    thread holds, so the round trips of the pool's lanes run one after another here, each a save, a load and a second
    save of a few kilobytes; the fits they follow ran on the pool. Never raises."""
    var start = perf_counter_ns()
    var words = String("")
    try:
        _roundtrip_check(name, handle)
    except error:
        words = String(error)
    _free_handle(handle)
    ns += Int(perf_counter_ns() - start)
    return words^


# ---- the run of a built lane (lane verify-parts, 2026-12-09: IN THE FRONT; was the unit's answer)


def verify_run_lane(var lane: VerifyLane, ask: VerifyAsk, mut answer: VerifyAnswer, extra: Int,
                    mut riders: VerifyRiders) raises:
    """The front's run of `lane` for `ask` (core/split_verify.mojo THE REQUEST), the lane decoded by the front from its
    table's row (core/verify_data.mojo `verify_table_row`; audit w591a: was built by the unit holding the table through
    `verify_serve`, retired with SPLIT_OP_VERIFY). Once per lane per verify run (or per index question of a document). RUN and POOL never raise: their
    refusals are the outcome's, as before; LANE and INPUT raise to the caller in their words.
      RUN    the serial pass's lane (core/core_verify.mojo `_outcomes_of`'s serial body, `verify_outcomes`' one lane
             and the same-run pass's named lane): its bump and reference set, `_outcome_of` with the made state
      POOL   a pool task's lane (`_pool_outcome`)
      LANE   the lane itself, into the VerifyLane at `extra` (its reference is the caller's to set)
      INPUT  its input bytes (`verify_input_bytes`), into the List[UInt8] at `extra`
    lane verify-parts (2026-12-09, DOUBT item 5 of split-verify-RESULT): the run moved from each unit to the front.
    Before, every unit compiled this module, whose construction, fit, archive and digest hubs reached every family
    (about 1,300 modules per unit's verify); now a unit's table only builds lanes (data: core/verify_types.mojo,
    core/member_schema_types.mojo) and the run goes through the same core hubs a C call goes through, which in a split
    library reach the lane's families through their units' seams. Same statements, same split and order: bits
    unchanged."""
    var op = ask.op
    if op == VERIFY_ASK_LANE:
        MutPointer[VerifyLane, MutUntrackedOrigin](unsafe_from_address=extra)[] = lane^
        return
    if op == VERIFY_ASK_INPUT:
        MutPointer[List[UInt8], MutUntrackedOrigin](unsafe_from_address=extra)[] = verify_input_bytes(lane)
        return
    lane.expected = ask.expected.copy()  # the front's index holds the references (core/split_verify.mojo)
    lane.bump = ask.bump
    for r in range(len(riders.lanes)):  # small-loop(lane w520-v1: the owner's riders take the run's bump)
        riders.lanes[r].bump = ask.bump
    answer.same_as = lane.same_as.copy()
    if op == VERIFY_ASK_POOL:
        var deferred = True
        var kept = 0
        answer.outcome = _pool_outcome(lane, ask.which, ask.tamper, deferred, kept, riders, ask.trace)
        answer.deferred = deferred
        answer.kept = kept
        if not deferred:
            swap(answer.more, riders.outcomes)  # lane w520-v1 (B3): the riders' outcomes, in the front's order
        return
    if op == VERIFY_ASK_RUN:
        var none = 0  # (a run on the verify's own thread keeps no state: its round trip ran with it)
        answer.outcome = _outcome_of(lane, ask.tamper, ask.made, False, none, riders)
        answer.deferred = False
        swap(answer.more, riders.outcomes)  # lane w520-v1 (B3): the riders' outcomes, in the front's order
        return
    raise Error("RuntimeError: " + _WORDS + "no verify operation " + String(op))


def verify_run_refused(error: Error, ask: VerifyAsk, mut answer: VerifyAnswer) raises:
    """The answer when the lane's table could not build it (or its unit could not be asked): RUN reports the lane
    REFUSED in the refusal's words and frees the state made for it (`_outcomes_of`'s `except` of the serial pass);
    POOL leaves the lane to the serial pass, which asks again and reports it; LANE and INPUT raise the refusal."""
    var op = ask.op
    if op == VERIFY_ASK_RUN:
        _free_handle(ask.made)  # (0: nothing; a refused free is dropped)
        answer.outcome = VerifyOutcome(VERIFY_OUTCOME_REFUSED, String(""), String(""), String(error))
        answer.deferred = False
        return
    if op == VERIFY_ASK_POOL:
        answer.outcome = VerifyOutcome()
        answer.deferred = True
        answer.kept = 0
        return
    raise Error(String(error))


def _put_text(mut out: List[UInt8], text: String):
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(one header line's bytes)
        out.append(view[i])


def _put_bytes(mut out: List[UInt8], address: Int, n: Int):
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    for i in range(n):  # small-loop(one light input array's bytes)
        out.append(src[unsafe_offset=i])


def verify_input_bytes(lane: VerifyLane) raises -> List[UInt8]:
    """The lane's INPUT BYTES, rebuilt from the verify table in one canonical stream (check-fixture hashes it, a
    conformance bundle ships it): a header line per part, then its little-endian bytes. An estimator lane's fixture (X,
    y and class codes as float32 / int32; a text fixture's bytes and int64 lengths), a function lane's arrays (key,
    dtype, int64 extents, bytes), every call's and make's given arrays (a ramp array as its rule word and shape: the
    core fills it), the lane's files. (Moved unchanged from core/verify_documents.mojo `lane_input_bytes` by sub-lane
    split-verify: the lane and the fixtures are the unit's; the front asks for the bytes, VERIFY_ASK_INPUT.)"""
    var out = List[UInt8]()
    _put_text(out, lane.name + "\n")
    if lane.kind != VERIFY_KIND_FUNCTION:
        var fx = verify_fixture(lane.fixture)
        _put_text(out, String("fixture ") + fx.name + " " + String(fx.rows) + "x" + String(fx.cols) + "\n")
        _put_bytes(out, Int(fx.x.unsafe_ptr()), 4 * len(fx.x))
        _put_bytes(out, Int(fx.y.unsafe_ptr()), 4 * len(fx.y))
        _put_bytes(out, Int(fx.codes.unsafe_ptr()), 4 * len(fx.codes))
        _put_bytes(out, Int(fx.bytes.unsafe_ptr()), len(fx.bytes))
        _put_bytes(out, Int(fx.lengths.unsafe_ptr()), 8 * len(fx.lengths))
        _ = len(fx.x)
        _ = len(fx.y)
        _ = len(fx.codes)
        _ = len(fx.bytes)
        _ = len(fx.lengths)
    for j in range(len(lane.arrays)):  # small-loop(the lane's arrays)
        ref a = lane.arrays[j]
        _put_text(out, String("array ") + a.key + " " + String(a.dtype) + "\n")
        _put_bytes(out, Int(a.shape.unsafe_ptr()), 8 * len(a.shape))
        _put_bytes(out, Int(a.bytes.unsafe_ptr()), len(a.bytes))
    for s in range(len(lane.strided_keys)):  # small-loop(lane w682c: the lane's stride entries, none for most lanes)
        # (an array lent in another layout is another input: its element strides, one line per axis)
        _put_text(out, String("strides ") + lane.strided_keys[s] + " " + String(lane.strided_steps[s]) + "\n")
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        for j in range(len(lane.calls[c].arrays)):  # small-loop(one call's arrays)
            ref a = lane.calls[c].arrays[j]
            _put_text(out, String("call ") + String(c) + " " + a.key + " " + String(a.dtype) + "\n")
            _put_bytes(out, Int(a.shape.unsafe_ptr()), 8 * len(a.shape))
            _put_bytes(out, Int(a.bytes.unsafe_ptr()), len(a.bytes))
    for m in range(len(lane.makes)):  # small-loop(the lane's makes)
        for j in range(len(lane.makes[m].fit_arrays)):  # small-loop(one make's fit arrays)
            ref a = lane.makes[m].fit_arrays[j]
            _put_text(out, String("make ") + String(m) + " " + a.key + " " + String(a.dtype) + "\n")
            _put_bytes(out, Int(a.shape.unsafe_ptr()), 8 * len(a.shape))
            _put_bytes(out, Int(a.bytes.unsafe_ptr()), len(a.bytes))
    for f in range(len(lane.file_texts)):  # small-loop(the lane's files)
        _put_text(out, String("file ") + lane.file_names[f] + "\n" + lane.file_texts[f] + "\n")
    _ = len(lane.arrays)
    return out^
