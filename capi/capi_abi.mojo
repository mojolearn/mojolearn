# SPDX-License-Identifier: Apache-2.0
"""The version of the flat C API (capi/mojolearn_core.h `MOJOLEARN_CORE_ABI_VERSION` mirrors it;
tools/ops/check_capi_header.py fails when they differ). Bump both on any change of a function's
signature or meaning in the header."""

comptime CAPI_ABI_VERSION = 6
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
