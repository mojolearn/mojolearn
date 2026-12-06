# SPDX-License-Identifier: Apache-2.0
"""The version of the flat C API (capi/mojolearn_core.h `MOJOLEARN_CORE_ABI_VERSION` mirrors it;
tools/ops/check_capi_header.py fails when they differ). Bump both on any change of a function's
signature or meaning in the header."""

comptime CAPI_ABI_VERSION = 8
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
