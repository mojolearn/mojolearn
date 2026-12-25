# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTION FORM OF AN ESTIMATOR (lane w520-s3a, 2026-12-20; rewritten the same day for the unit libraries):
scikit-learn has, beside several classes, a function that constructs the class, fits it once and returns some of its
fitted attributes (`k_means` beside `KMeans`, `dbscan` beside `DBSCAN`, `scale` beside `StandardScaler`). Those
functions are written with this one helper so that the function and the class run ONE BODY.

THROUGH THE C FUNCTIONS, NOT THE HOST DOOR. A function form runs inside a unit of the split library, and a unit never
compiles the front's host door (core/member_host_door.mojo and the schema reader behind it: tens of thousands of lines
per unit). So the class is made, fitted, read and freed through the library's OWN exported C functions, exactly as
any caller makes and fits it: mojolearn_estimator_new_named, mojolearn_member_fit / mojolearn_member_call_named,
mojolearn_estimator_present, mojolearn_member_free. The C root publishes their addresses into one process-wide slot
(core/verify_c.mojo, `verify_publish_c_entries`, run by the handshake, mojolearn_core_abi_version, and by every function
lookup, mojolearn_function_find), and a unit reads the FRONT's entries from that slot (in a split library: the front's,
whose calls reach the class's family through the front's resolver and seams). The construction, its refusals, the
fit's admission and the attribute's presented form are therefore the class's own, word for word.

Who uses it: decomposition/forms_entry.mojo (the cluster, decomposition, manifold and covariance function forms) and
x_prep/prep_fn_entry.mojo `_form` (the preprocessing function forms, lane w520-s5).

  EstimatorForm(name, public, keys, values)    the class made by name (refused in the class's words)
  .fit(x, y, weights, fit_output, dst, fit_keys, fit_values)
                                               ONE fit; fit_output 0 (no output) or the op whose output for the
                                               training rows the fit also writes into dst (fit_transform)
  .attribute(name, field, fields)              fitted attribute `name` as presented, appended under the name `field`
  .call(operation, x, field, fields)           one call of a rows method (transform) on the fitted state, its first
                                               output appended under the name `field`
  .notices(texts, categories)                  the warnings the fit left, as the class's caller reads them (lane w708a)

Imports: the slot's wrappers (core/verify_c.mojo: the slot, the named values' C form, column calls), the member ABI's
words and the result store: nothing of the host door, the schema reader or a family.

CARE: once per public call: one construction, one fit (the class's own program), one read per returned attribute (the
read an adapter makes after `Class().fit(X)`), one free. Nothing per row, element or iteration runs here. State: none
kept between calls (the C state lives for the call only).
"""
from core.member_abi import MemberMatrix, MEMBER_OP_FIT
from core.member_dtypes import MEMBER_F32
from core.member_schema_types import SchemaValue
from core.result_store import ResultArray, result_at
from core.verify_c import (
    verify_c_new, verify_c_fit, verify_c_call, verify_c_present, verify_c_free, verify_c_result_free, verify_c_notices,
)


def _take_fields(handle: Int, prefix: String, field: String, mut fields: List[ResultArray]) raises:
    """The fields of RESULT `handle` appended to `fields`, a field named `prefix` (or `prefix.<path>`) renamed to
    `field` (or `field.<path>`); the reserved fields ("@...") and, with `prefix` empty, every field but the first, left
    out; then the RESULT freed. Once per read."""
    try:
        var held = result_at(handle)
        var first = True
        for k in range(len(held[].arrays)):  # small-loop(one answer's fields: a handful)
            ref one = held[].arrays[k]
            if one.name.startswith("@"):
                continue
            var copy = one.copy()
            if prefix.byte_length() == 0:
                if not first:
                    continue
                copy.name = field.copy()
            elif one.name == prefix:
                copy.name = field.copy()
            elif one.name.startswith(prefix + "."):
                copy.name = field + String(one.name[byte=prefix.byte_length():])
            else:  # a list attribute's item, laid out at the RESULT's root ("<i>")
                copy.name = field + "." + one.name
            first = False
            fields.append(copy^)
    finally:
        verify_c_result_free(handle)


struct EstimatorForm(Movable):
    """One estimator made by name through the C functions for one function call; freed at its end (`__del__`)."""
    var family: Int
    var state: Int
    var public: String

    def __init__(out self, name: String, public: String, keys: List[String], values: List[SchemaValue]) raises:
        var family = 0
        self.state = verify_c_new(name, keys, values, family)
        self.family = family
        self.public = public.copy()

    def fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, fit_output: Int, dst: MemberMatrix,
            fit_keys: List[String], fit_values: List[SchemaValue]) raises:
        """ONE fit of the class on X (float32 rows x cols; y and the weights given or not: rows 0), with the fit
        method's keywords (`fit_keys` / `fit_values`: NMF's W and H), through mojolearn_member_fit, or with a fit
        output (`fit_output` the op, `dst` its float32 rows x cols buffer) through mojolearn_member_call_named."""
        var y_at = y.data if y.rows > 0 else 0
        var w_at = weights.data if weights.rows > 0 else 0
        var w_len = weights.rows * max(weights.cols, 1) if weights.rows > 0 else 0
        if fit_output == 0:
            verify_c_fit(self.family, self.state, x.data, x.rows, x.cols, MEMBER_F32, y_at, y.rows, y.cols,
                         MEMBER_F32, w_at, w_len, MEMBER_F32, 0, 0, fit_keys, fit_values)
            return
        var shape: List[Int64] = [Int64(dst.rows), Int64(dst.cols)]
        var handle = verify_c_call(self.family, self.state, MEMBER_OP_FIT, x.data, x.rows, x.cols, MEMBER_F32, y_at,
                                   y.rows, y.cols, MEMBER_F32, w_at, w_len, MEMBER_F32, fit_keys, fit_values,
                                   List[String](), List[Int](), List[Int64](), List[Int](), List[Int64](), dst.data, 2,
                                   Int(shape.unsafe_ptr()), MEMBER_F32, fit_output)
        _ = len(shape)  # read through its address during the call (AGENTS.md part 6)
        verify_c_result_free(handle)

    def attribute(self, name: String, field: String, mut fields: List[ResultArray]) raises:
        """Fitted attribute `name` as presented (a scalar, a vector, a matrix, None), appended under `field`."""
        _take_fields(verify_c_present(self.state, name), name, field, fields)

    def notices(self, mut texts: List[String], mut categories: List[Int]) raises:
        """The warnings the fit left (the class's own), appended: a form whose class warns hands them to its RESULT
        (core/result_array.mojo `result_notices_append`)."""
        verify_c_notices(self.family, self.state, texts, categories)

    def call(mut self, operation: Int, x: MemberMatrix, field: String, mut fields: List[ResultArray]) raises:
        """One call of a rows method (MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT) on the fitted state over X (float32): its
        first output, sized and kept by the core, appended under `field`."""
        var handle = verify_c_call(self.family, self.state, operation, x.data, x.rows, x.cols, MEMBER_F32, 0, 0, 0,
                                   MEMBER_F32, 0, 0, MEMBER_F32, List[String](), List[SchemaValue](), List[String](),
                                   List[Int](), List[Int64](), List[Int](), List[Int64](), 0, 0, 0, 0, 0)
        if handle == 0:
            raise Error("RuntimeError: mojolearn core: " + self.public + ": the call answered no output")
        _take_fields(handle, String(""), field, fields)

    def __del__(deinit self):
        try:
            verify_c_free(self.family, self.state)
        except:
            pass
