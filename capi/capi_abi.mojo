# SPDX-License-Identifier: Apache-2.0
"""The version of the flat C API (capi/mojolearn_core.h `MOJOLEARN_CORE_ABI_VERSION` mirrors it;
tools/ops/check_capi_header.py fails when they differ). Bump both on any change of a function's
signature or meaning in the header."""

comptime CAPI_ABI_VERSION = 5
#: 5 (2026-12-05, lane ADAPTER-GEN): methods and attributes by name (mojolearn_estimator_method / _attribute_info /
#:   _attribute), exact integers (new_named's `integers`), mojolearn_core_schema_hash. ONE bump for both, built to
#:   stop the churn: an adapter generated from capi/mojolearn_api.json calls only the generic functions.
#: 4 (2026-12-05): new_named checks the construct stage only; the fit stages refuse at fit (one timing).
#: 3 (2026-12-05): estimators by name from named parameters (the core schema).
#: 2 (2026-12-05): fit-output buffer on fit, export name / count, import, defaults, shape, the admission.
#: Return words of every member function: 0 success; the core refused (its text kept); this library
#: refused the arguments before calling the core (its text kept).
#: Or-ed into an x_dtype / y_dtype word of mojolearn_member_fit / _call: the matrix is COLUMN-MAJOR (R, Julia,
#: Fortran order). Such a matrix, or one of float64 / int32 / int64, is cast ONCE by the core into dense row-major
#: float32 (core/admitted_input.mojo `admitted_cast_f32`, the Python door's cast; lane ADAPTER-GEN).
comptime CAPI_LAYOUT_COLUMN_MAJOR = 256
comptime CAPI_OK = 0
comptime CAPI_REFUSED = 1
comptime CAPI_ARGUMENTS = 2
