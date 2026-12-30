# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The version of the flat C API (capi/mojolearn_core.h `MOJOLEARN_CORE_ABI_VERSION` mirrors it;
tools/ops/check_capi_header.py fails when they differ). Bump both on any change of a function's
signature or meaning in the header."""

comptime CAPI_ABI_VERSION = 17
#: 17 (2026-12-23, lane w683, task L3 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 1): a device
#:   run's outputs by an explicit word (MOJOLEARN_ARRAY_INOUT on each caller output array; none given: the core allocates
#:   them on the device and answers RESULT device fields, exported by mojolearn_result_dlpack as kDLCUDA / kDLROCM);
#:   io_layout. Every ABI 16 signature unchanged. Same bump, lanes w711 / w711a (no struct changed): the entries
#:   mojolearn_text_values and mojolearn_array_nested, the TEXT COLUMN's two forms below, a date-time field read as
#:   float64 ticks, a list item read column-major at any rank, a table X of NUMBERS columns taken as a matrix. Same bump,
#:   lanes w712 / w712a: the entry mojolearn_sparse_write, texts described with their byte count, "@keys", and ONE
#:   SIGNATURE CHANGED: mojolearn_estimator_get_param_items takes `flags` (column-major; was a negated capacity) and ends
#:   each text by its NUL.
#: 16 (2026-12-23, lane w663, task L2 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 2; ABI 15
#:   shipped with 0.9.1, so a new value kind every adapter sends moves the number): the value kind TEXT_COLUMN 19 (a list
#:   of texts as ONE offsets + bytes block, Arrow's utf8 / large_utf8 layout; CAPI_VALUE_TEXT_COLUMN below). Every ABI
#:   15 signature and meaning unchanged (MOJOLEARN_VALUE_TEXTS stays accepted).
#: 15 (2026-12-08, wave 3, ONE bump for the wave's additions; lane parity-wiring): new entry
#:   mojolearn_estimator_get_param_times (a DATETIMES parameter in the caller's tick and epoch); a block's BOOL (16)
#:   array taken where the method declares BOOL / U8. Every ABI 14 signature unchanged.
#: 14 (2026-12-07, lane wire5-core: the move lanes' logic behind the C interface, ONE bump for every addition;
#:   docs/plans/WIRE_MOVE_CONTRACT.md): new entries mojolearn_estimator_new_with_block (construction + array block +
#:   construct fit in one call), mojolearn_state_save / _state_load (THE STATE BLOB), mojolearn_model_load_as,
#:   mojolearn_device_word, mojolearn_member_output_form, mojolearn_estimator_attribute_form,
#:   mojolearn_estimator_param_names, mojolearn_estimator_new_framework, mojolearn_estimator_method_for; the value kind
#:   TREE 16 and the STRIDED flag 64; the strided descriptor `mojolearn_strided` with MOJOLEARN_LAYOUT_STRIDED 2048 and
#:   dtype words BOOL 16 .. DATETIME 20; MOJOLEARN_LAYOUT_Y_MATRIX 4096; MOJOLEARN_CLASSES_GIVEN -2;
#:   MOJOLEARN_SPARSE_DENSIFY 4; the presented-form words (CALL_FORM, PRESENT, RESULT_FORM, NESTING). Amended meanings:
#:   clone of a META / grid / folds state, CausalLM's "blocks" result, set_params `a__b`, get_param `a__b`, the RESULT's
#:   "@" form fields, a waiting set_params applied at the next fit. Every ABI 13 signature is unchanged.
#: The C words of ABI 14 the core has no constant of its own for: the TREE value kind (the core's is
#: core/member_param_tree.mojo SCHEMA_VALUE_TREE, the same 16) and the STRIDED flag (or-ed into an INTEGERS / DATETIMES /
#: ARRAY value's kind word, never a kind of its own: tuples[i] is then a `mojolearn_strided` descriptor).
comptime CAPI_VALUE_TREE = 16
comptime CAPI_VALUE_STRIDED = 64
#: (Deleted, thin-core audit 2026-12-09: CAPI_VALUE_FOLD_PAIRS 17; explicit folds are a TREE since lane adapters-thin)
#: (capi/mojolearn_core.h MOJOLEARN_VALUE_BASE1; lane wiring-core) or-ed into a TREE kind of explicit folds (or a
#: positions value): its rows count from 1
comptime CAPI_VALUE_BASE1 = 512
#: (capi/mojolearn_core.h MOJOLEARN_VALUE_BOOLS; lane wiring-rows, parity-main G06 W-G06-1) or-ed into an INTEGERS kind:
#: its 0 / 1 elements are a boolean array's (core/member_schema_types.mojo SCHEMA_INTEGERS_BOOLS on the decoded value)
comptime CAPI_VALUE_BOOLS = 128
#: (capi/mojolearn_core.h MOJOLEARN_VALUE_UNTYPED; lane adapters-thin, rows 25-26) or-ed into a top-level FLOAT kind: a
#: double of a language whose numbers are untyped (R, MATLAB); the core decides int or float by the parameter's value
#: type (core/member_untyped.mojo `untyped_resolve`)
comptime CAPI_VALUE_UNTYPED = 1024
#: (capi/mojolearn_core.h MOJOLEARN_X_FORM_WORDS; lane thin4-core D1 a, named at its merge, moved here by lane thin5-core
#: so tools/ops/check_capi_header.py ties the two) the words of mojolearn_member_output_form_x's form: 8 as
#: mojolearn_member_output_form's, the answer's rank in X's terms, its 8 extents
comptime CAPI_X_FORM_WORDS = 17
#: 13 (2026-12-07, lane wire-core: wave 1 of "everything behind the C interface", ONE bump for every addition of the
#:   sixteen wave-1 lanes; docs/plans/WIRE_WAVE1_CONTRACT.md): the families NN_SESSION 62 .. LM_CAUSAL 72 (63, 64, 66,
#:   69 reserved), PARALLEL 76, CROSS_VENDOR 77 (COUNT 78); mojolearn_member_call_named takes the ARRAY BLOCK (C54
#:   arrays of a method, a fit's keyword arrays, sparse keyword arrays), an admit method's dst block of up to its
#:   declared outputs at rank 0-8, output 0 at rank 3, the TENSORS value kind and the new BYTES value kind 15, and
#:   answers STATE outputs (two int64 words: family, handle; the new state holds what it names and is freed after its
#:   holders); a function's state outputs the same. Every signature is unchanged.
#: The BYTES value kind (a list of byte strings that may hold NUL bytes: integers[i] the count, texts[i] the bytes back
#: to back, handles[i] the address of the int64 lengths).
comptime CAPI_VALUE_BYTES = 15
#: The rank an ADMIT method's array or output takes (the neural surface's tensors), and output 0 of any other method
#: (rank 3: n x t x f written as n rows of t * f).
comptime CAPI_ADMIT_RANK_MAX = 8
comptime CAPI_MEMBER_RANK_OUT0 = 3
#: 12 (2026-12-06, lane CORE-VERIFY: the verify inside the core, docs/plans/C_LIBRARY_PASS3_SPEC.md section 7 M-DIGEST /
#:   V1): new entries mojolearn_verify_count / _name / _find / _run / _coverage (core/core_verify.mojo; the report and
#:   the coverage listing are RESULT handles) and mojolearn_result_digest (the digest of a RESULT, core/member_digest.mojo
#:   `result_digest_hex`); the words MOJOLEARN_VERIFY_* (core/verify_types.mojo). Every ABI 11 function keeps its
#:   signature and meaning; the manifest gains its "verify" table (so the schema hash moves with it).
#: 11 (2026-12-06, lane W2-CAPI, ONE bump for the second wiring pass of pass 3: docs/plans/C_LIBRARY_PASS3_SPEC.md 9.9;
#:   decisions (m)-(v) of ~/mojolearn-evidence/briefs-20261206/w2-common.md): new entries mojolearn_estimator_class (a
#:   state's Python class name), mojolearn_estimator_model_format (a class's model file format), mojolearn_result_notice
#:   (the warnings a RESULT carries); dtype codes U32 9, I8 10, C64 11, C128 12, ESTIMATOR 13, NONE 14, DATETIME_NS 15
#:   (THE ONE dtype table, audit-p3-n-prophet; 8 stays unused); value kinds DATETIMES 13 and CALLABLE 14 and the LENT
#:   flag 256; the capability words MOJOLEARN_X_AS_GIVEN / _Y_AS_GIVEN; the function words RANK_ANY 13, RANK_2_OR_3 14
#:   and the dtype mask bits U8 .. C128; the families BIOMED 73, SIGNAL_SPATIAL 74, COVARIANCE 75 (COUNT 76; 62-72 the
#:   neural surface's). Amended meanings: call_named with no output buffers keeps every output in the RESULT; a given
#:   empty y is given; get_param's *number of an ARRAY is its column count; a META state's RESULT attributes through
#:   mojolearn_estimator_result; a None attribute answers dtype NONE.
#: The C words of ABI 11 the core may have no constant for (tools/ops/check_capi_header.py pairs each with MEMBER_<N>
#: when core/member_abi.mojo declares it, else with these): the new dtype codes, and the LENT flag (a flag or-ed into an
#: ARRAY / INTEGERS / DATETIMES value's kind word, never a kind of its own).
comptime CAPI_DTYPE_U32 = 9
comptime CAPI_DTYPE_I8 = 10
comptime CAPI_DTYPE_C64 = 11
comptime CAPI_DTYPE_C128 = 12
comptime CAPI_DTYPE_ESTIMATOR = 13
comptime CAPI_DTYPE_NONE = 14
comptime CAPI_DTYPE_DATETIME_NS = 15
comptime CAPI_VALUE_DATETIMES = 13
comptime CAPI_VALUE_CALLABLE = 14
#: lane fix-py: an object of the caller's language that is no value the core reads (capi/mojolearn_core.h
#: MOJOLEARN_VALUE_OBJECT): decoded as SCHEMA_VALUE_OBJECT, refused at the parameter's stage
comptime CAPI_VALUE_OBJECT = 18
comptime CAPI_VALUE_LENT = 256
#: the header's MOJOLEARN_LENT_MIN_ELEMENTS (lane LENT): the C entry lends an ARRAY of at least this many elements; the
#: core's own constant is core/member_lent.mojo LENT_MIN_ELEMENTS (the C entry reads that one; this mirrors it)
comptime CAPI_LENT_MIN_ELEMENTS = 64
#: 10 (2026-12-06, lane W1C-CAPI, ONE bump for the wave-1 wiring of pass 3: docs/plans/C_LIBRARY_PASS3_SPEC.md 9.8):
#:   new entries mojolearn_core_version, mojolearn_member_training_digest (lane M-DIGEST), mojolearn_member_used (lane
#:   F9), mojolearn_model_save / _load / _format (lane S1 as revised by its audit: the sizing call keeps the bytes on the
#:   state, the copy call takes them), mojolearn_estimator_clone, mojolearn_estimator_attribute_shape (an attribute
#:   shaped by a setting; attribute_info answers rank -2 for it), mojolearn_estimator_result (a handle-valued attribute
#:   as a RESULT of state handles), mojolearn_estimator_get_param_items (the elements of a list / array / dict value);
#:   value kinds MOJOLEARN_VALUE_INTEGERS 11 (exact int64 arrays) and _TEXTS 12 (a list of texts); the sizing flag
#:   MOJOLEARN_SIZE_FIT_OUTPUT (a fit output asked of a fitted state is sized from the settings and the new input); the
#:   sparse descriptor `mojolearn_sparse` with MOJOLEARN_LAYOUT_SPARSE 1024, MOJOLEARN_SPARSE_*, MOJOLEARN_INPUT_SPARSE
#:   4096; amended meanings: set_params on a FITTED state (the fit carried over where the member takes it),
#:   call_named FIT of a RESULT fit method, a TEXT y for TRANSFORM (label transformers, splitters), a TEXT RESULT field;
#:   the THREADS paragraph's ONE PROCESS-WIDE LOCK for kinds without MOJOLEARN_GIL_FREE (was one lock per family).
#: The C words of ABI 10 the core has no constant for: the two wire value kinds (decoded here into the core's NUMBERS /
#: ARRAY with exact int64 elements, and TEXT with its items: the core never stores them as a kind) and the sizing flag
#: (bit 48 of mojolearn_member_outputs' flags, above the step field of bits 16-47).
comptime CAPI_VALUE_INTEGERS = 11
comptime CAPI_VALUE_TEXTS = 12
#: ABI 16 (lane w663, L2): A TEXT COLUMN (capi/mojolearn_core.h MOJOLEARN_VALUE_TEXT_COLUMN), a wire kind like TEXTS:
#: integers[i] the value count n, texts[i] the address of the UTF-8 bytes, tuples[i] the address of the n + 1 offsets,
#: numbers[i] their width (4: int32, Arrow utf8; 8: int64, large_utf8). Decoded into the core's TEXT kind: a view over
#: the caller's block (core/member_schema_types.mojo SchemaValue.column_*) where the function reads a text column, else
#: also its items (`texts`, `text` joined by "\x1f"), as a TEXTS value is. The core stores no kind of this number.
comptime CAPI_VALUE_TEXT_COLUMN = 19
#: the two offset widths of a TEXT COLUMN (Arrow's int32 utf8 and int64 large_utf8)
comptime CAPI_TEXT_COLUMN_NARROW = 4
comptime CAPI_TEXT_COLUMN_WIDE = 8
#: ABI 17 (lane w711): the two other words numbers[i] of a TEXT COLUMN takes, the forms the core lays out itself:
#: LENGTHS (tuples[i] the n int64 byte lengths: the core makes the offsets) and FIXED (tuples[i] a `mojolearn_column` of
#: kind FIXED_TEXT, texts[i] not read: the core makes the bytes and the offsets, core/text_fixed.mojo)
comptime CAPI_TEXT_COLUMN_LENGTHS = 1
comptime CAPI_TEXT_COLUMN_FIXED = 2
comptime CAPI_SIZE_FIT_OUTPUT = 281474976710656
#: 9 (2026-12-06, lane P3-W1, ONE bump for pass 3: docs/plans/C_LIBRARY_PASS3_SPEC.md 2.6, 3.3, 4.2, 9 and
#:   docs/plans/C_LIBRARY_NN_SURFACE.md 6.2): value kinds MOJOLEARN_VALUE_ESTIMATOR 8 (a state handle in integers[i]),
#:   _ESTIMATOR_LIST 9 (n handles in handles[i], names joined by "\x1f" in texts[i]), _TENSORS 10 (the neural
#:   surface's ids, wave 2: refused in words until then); MOJOLEARN_HANDLE_DROP / _PASSTHROUGH; the `handles` argument
#:   (mojolearn_estimator_new_with_handles, mojolearn_member_call_named, mojolearn_function_call / _outputs,
#:   mojolearn_estimator_set_params); mojolearn_member_call_named (method keywords, by name or in the method's order
#:   when keywords is NULL; several outputs; X-less methods; a RESULT handle; the rank-N array block of the neural
#:   surface, refused in words until wave 2); mojolearn_estimator_method_output; list and text attributes
#:   (mojolearn_estimator_attribute_items / _item, MOJOLEARN_DTYPE_TEXT 5); mojolearn_estimator_set_params / _get_param
#:   / _grid / _folds; mojolearn_estimator_notice (a fitted state's warnings as text); the function surface
#:   (mojolearn_function_*, ranks 0 .. 8 and shapes) and RESULT handles (mojolearn_result_*); MOJOLEARN_DTYPE_F16 6 /
#:   _BF16 7 and MOJOLEARN_ARRAY_INOUT 512 (the neural surface's words, wave 2); MOJOLEARN_CAN_NOTICES; the pass-3
#:   family numbers 44-61 (COUNT 62); a state held by another state is freed when its last holder goes.
#: The C words of ABI 9 the core has no constant for (tools/ops/check_capi_header.py mirrors each): the TENSORS value
#: kind (the neural surface, wave 2), the float16 / bfloat16 dtype words (wave 2), the in-place array flag (wave 2),
#: the words per output of mojolearn_function_outputs (core/function_call.mojo FUNCTION_SIZE_WORDS, asserted equal in
#: mojolearn_function_outputs).
comptime CAPI_VALUE_TENSORS = 10
comptime CAPI_DTYPE_F16 = 6
comptime CAPI_DTYPE_BF16 = 7
comptime CAPI_ARRAY_INOUT = 512
comptime CAPI_FUNCTION_SIZE_WORDS = 10
#: The rank of an array the member calls read (a matrix); the function surface reads up to FUNCTION_RANK_MAX.
comptime CAPI_MEMBER_RANK_MAX = 2
#: 8 (2026-12-06, lane SCHEMA-READER, ONE bump for all of it: docs/plans/SCHEMA_READER_SPEC.md 2.4): value kinds
#:   MOJOLEARN_VALUE_ARRAY 6 (integers[i] elements, numbers[i] columns, tuples[i] row-major) and MOJOLEARN_VALUE_DICT 7
#:   (integers[i] entries; texts[i] the keys joined by "\x1f" and tuples[i] the values, or texts[i] NULL and tuples[i]
#:   n keys then n values); MOJOLEARN_INPUT_CLASSES / _EXOG / _LENGTHS / _NO_X / _X3 / _SCALARS;
#:   mojolearn_estimator_method answers `*query`; mojolearn_member_call's `flags` IS the query field (k + 1, 0 none),
#:   every other bit refused in words; mojolearn_member_fit's `flags` must be 0 (core sets its own flags; a caller bit
#:   is refused in words: the orchestrator's decision on the spec's Q18); mojolearn_estimator_param's *reads 10-15;
#:   new_named refuses a c_pending estimator and an unrouted family first; stages fit_x 4 and call 5.
#:   Added to 8 before it was ever built or shipped (lane PASS2-WIRE, 2026-12-06; no further bump): the C state
#:   handle is the core's state-table word (opaque, as before; the route kept with the state, resolved once); the
#:   `flags` of mojolearn_member_fit and mojolearn_member_call carry the CALLER'S FIELDS: bits 0-15 the operation
#:   field (fit: 0 FIT or MOJOLEARN_OP_PARTIAL_FIT; call: the query + 1) and bits 16-47 X's STEP COUNT (0: X is a
#:   matrix; t >= 1: X is rank 3, n x t x f, passed as n rows of t * f columns: MOJOLEARN_INPUT_X3);
#:   mojolearn_member_call takes the sample weights (weights, weights_len, weights_dtype after y_dtype, as
#:   mojolearn_member_fit): SCORE's sample_weight.
#: The caller's fields of a `flags` word (above): the operation / query field and the shift of the step count.
comptime CAPI_QUERY_MASK = 65535
comptime CAPI_X_STEPS_SHIFT = 16
#: The largest step count the field holds (bits 16-47).
comptime CAPI_X_STEPS_MAX = 4294967295
#: 7 (2026-12-06, lane CAPI-DEVICES, ONE bump for all of it): ONE LIBRARY PER COLUMN AND MODE (the host
#:   libmojolearn_core, identical; libmojolearn_core_<target>_<identical|fast> for metal, sm_80, sm_89, gfx942;
#:   core/member_route_rule.mojo), the route of the library's column (core/member_route_resolve.mojo `member_route`);
#:   MOJOLEARN_DEVICE_DEFAULT (None: the library's column); mojolearn_core_column (device, vendor, mode);
#:   mojolearn_member_route_check takes `mode`; mojolearn_member_capabilities answers `devices` and `modes`;
#:   mojolearn_member_digest (the fitted digest, core/fitted_digest.mojo); MOJOLEARN_MODE_*, MOJOLEARN_VENDOR_*;
#:   the manifest's per-estimator "devices" / "modes"; device=None and numeric_mode by the library's rule.
#: 6 (2026-12-05, lane CORE-ADMIT, ONE bump for all of it): mojolearn_member_fit takes `weights_dtype` (float64
#:   weights cast once by the core) and the fit method's KEYWORDS by name (n_keywords, keywords, kinds, numbers,
#:   integers, texts, tuples: RandomForest's feature_importances); `classes` MOJOLEARN_CLASSES_LABELS (y holds the
#:   caller's numeric labels: the core encodes them, keeps classes_, predicts and scores labels); every output (a
#:   fit output, a call's dst) is written in the dtype and layout the caller names (float64 / int64,
#:   MOJOLEARN_LAYOUT_COLUMN_MAJOR); MOJOLEARN_INPUT_Y_LABELS; mojolearn_member_labels_restore (lane AUDIT-ADMIT:
#:   the classes of a labelled fit given back to a restored state; an import forgets them).
#: 5 (2026-12-05, lane ADAPTER-GEN): methods and attributes by name (mojolearn_estimator_method / _attribute_info /
#:   _attribute), exact integers (new_named's `integers`), mojolearn_core_schema_hash. ONE bump for both, built to
#:   stop the churn: an adapter generated from capi/mojolearn_api.json calls only the generic functions.
#: 4 (2026-12-05): new_named checks the construct stage only; the fit stages refuse at fit (one timing).
#: 3 (2026-12-05): estimators by name from named parameters (the core schema).
#: 2 (2026-12-05): fit-output buffer on fit, export name / count, import, defaults, shape, the admission.
#: Return words of every member function: 0 success; the core refused (its text kept); this library
#: refused the arguments before calling the core (its text kept).
#: MOJOLEARN_LAYOUT_COLUMN_MAJOR (or-ed into an x_dtype / y_dtype / dst_dtype word: a column-major matrix) is core's
#: core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR: the core casts such an input matrix, or a float64 / int32 /
#: int64 X, ONCE (`member_host_cast`, after a named state's FIT stage; lanes ADAPTER-GEN, AUDIT-GEN), and writes such
#: an output once (`_out_close`, lane CORE-ADMIT). MOJOLEARN_CLASSES_LABELS is core/member_labels.mojo
#: MEMBER_CLASSES_LABELS.
comptime CAPI_OK = 0
comptime CAPI_REFUSED = 1
comptime CAPI_ARGUMENTS = 2
#: interface version 14 (lane wire6, the per-call notice channel): or-ed into the `flags` of mojolearn_member_call,
#: mojolearn_member_call_named and mojolearn_member_fit (a partial step) by a caller that reads a call's warnings
#: (the old Python package's two feature-name UserWarnings): the call then answers CAPI_NOTICED (success, with
#: warnings: read them with mojolearn_estimator_notice) instead of CAPI_OK. Without the bit a call answers CAPI_OK as
#: before (its warnings are still readable). Bit 61: above the step count's bits 16-47 and MOJOLEARN_SIZE_FIT_OUTPUT;
#: the sizing entries ignore it.
comptime CAPI_CALL_NOTICES = 2305843009213693952
#: lane w1132d: or-ed into mojolearn_member_call_named's `flags` by a Session's estimator node alone (autograd/member_node.mojo
#: `_method`), for a call that is lent no X, a forecaster's predict(h): that session keeps the answer on the device. A call that
#: is lent one says so in the lent array's own record (core/device_array_rule.mojo DEVICE_LEND_KEEPS). Bit 58; the CPU library
#: reads it as nothing.
comptime CAPI_CALL_ANSWERS_THERE = 288230376151711744
#: lane fix-py: in mojolearn_member_capabilities' mask of a STATE whose class has no set_params (capi/mojolearn_core.h
#: MOJOLEARN_STATE_NO_SET_PARAMS; core/member_host_door.mojo `member_host_set_params_refusal`). Bit 59.
comptime CAPI_STATE_NO_SET_PARAMS = 576460752303423488
#: lane core12 (last-g1 (c)): or-ed into mojolearn_member_call's `flags` by a caller that hands a dst it did NOT size
#: with mojolearn_member_output_form (C++ call_into, Go out=): the core sizes the answer itself (the same sizing the
#: form entry does, inside the call: one C crossing fewer) and refuses a dst whose rows x cols are not the answer's, in
#: words, before anything is written. Without the bit nothing more is done (a caller that sized pays no second probe).
#: Bit 60: above the step count's bits 16-47 and MOJOLEARN_SIZE_FIT_OUTPUT, below MOJOLEARN_CALL_NOTICES.
comptime CAPI_CALL_CHECK_DST = 1152921504606846976
#: Opt in to an opaque checked-form word in the last unused extent of a plain vector or matrix form.
comptime CAPI_CALL_KEEP_FORM = 576460752303423488
#: Asked of mojolearn_member_call_form by a caller whose arrays have either memory order: a matrix answer of a model
#: made with order='F' is presented with MOJOLEARN_LAYOUT_COLUMN_MAJOR in its dtype word. Bit 62; an ask's flag only.
comptime CAPI_CALL_DST_ORDER = 4611686018427387904
#: lane core-forms (R13): mojolearn_estimator_attribute_items' *items given as this word asks the core to refuse an
#: attribute that is no list in its one text ("TypeError: <Class>.<attribute> is not a list attribute"), not answer -1
comptime CAPI_ITEMS_REFUSE = -2
comptime CAPI_NOTICED = 3
#: A retained destination was refused before execution. Ask once for its current form.
comptime CAPI_FORM_STALE = 4
