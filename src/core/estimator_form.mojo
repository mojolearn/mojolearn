# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTION FORM OF AN ESTIMATOR (lane w520-s3a, 2026-12-20): scikit-learn has, beside several classes, a function
that constructs the class, fits it once and returns some of its fitted attributes (`k_means` beside `KMeans`,
`dbscan` beside `DBSCAN`, `scale` beside `StandardScaler`). Those functions are written with this one helper so that
the function and the class run ONE BODY: the class is made BY NAME with the function's settings
(core/member_host_door.mojo `member_host_new_named`: the class's own construction and refusals), fitted ONCE through
the C fit's core steps (`member_host_fit`), and its fitted attributes are read AS PRESENTED
(core/answer_fields.mojo `answer_attribute_fields`, the form every adapter reads after `Class(...).fit(X)`); the state
is freed when the form goes out of scope. Nothing of any estimator's math is here.

Who uses it: decomposition/forms_entry.mojo (the cluster, decomposition, manifold and covariance function forms of
table mojolearn.estimator_forms.v1). It sits in core, below every family, so the preprocessing function forms
(x_prep/prep_fn_entry.mojo `_form`, lane w520-s5) can use the same helper: `EstimatorForm(name, public, keys,
values)`, `fit(x, MemberMatrix(), MemberMatrix(), MEMBER_OP_TRANSFORM, dst)`.

  EstimatorForm(name, public, keys, values)    the class made by name (refused in words naming `public` when the
                                               library's schema has no such class)
  .fit(x, y, weights, fit_output, dst, fit_keys, fit_values)
                                               ONE fit; fit_output 0 (dst not given) or the op whose output for the
                                               training rows the fit also writes into dst (fit_transform, fit_predict)
  .attribute(name, field, fields)              fitted attribute `name` appended to `fields` under the name `field`
  .call(operation, x, field, fields)           one call of a method on the fitted state (transform(X)) whose output the
                                               core sizes, appended under the name `field`

CARE: once per public call: one construction, one fit (the class's own program, parallel inside), one read per
returned attribute (one copy of each, the copy the adapter's own read of `Class().fit(X).attr` makes), one free.
Nothing per row, element or iteration runs here. State: none kept between calls (the member state lives for the
call only); a second binary compiling this file in holds no state.
"""
from core.member_abi import MemberCall, MemberMatrix, MEMBER_OP_FREE, member_call
from core.member_host_door import MemberNamed, member_host_new_named, member_host_fit, member_host_call_result
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_index
from core.member_schema_state import MemberFitKept
from core.member_schema_types import SchemaValue
from core.answer_fields import answer_attribute_fields
from core.result_store import ResultArray, ResultNesting


struct EstimatorForm(Movable):
    """One estimator made by name for one function call; freed at its end (`__del__`)."""
    var made: MemberNamed
    var public: String

    def __init__(out self, name: String, public: String, keys: List[String], values: List[SchemaValue]) raises:
        var index = schema_find(name)
        if index < 0:
            raise Error("ImportError: mojolearn: " + public + " runs " + name
                + ", which is not in this library's schema")
        self.made = member_host_new_named(index, keys, values)
        self.public = public.copy()

    def fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, fit_output: Int, dst: MemberMatrix,
            fit_keys: List[String], fit_values: List[SchemaValue]) raises:
        """ONE fit of the class on X (y and the weights given or not: rows 0), with the fit method's keywords
        (`fit_keys` / `fit_values`: NMF's W and H); what the fit changed is kept in the record, as the C library's
        fit keeps it, so every attribute read afterwards sees this fit."""
        var call = MemberCall(self.made.plan.route, self.made.state)
        call.x = x
        call.y = y
        call.weights = weights
        call.flags = 0
        call.fit_output = fit_output
        call.dst = dst
        var kept = MemberFitKept()
        member_host_fit(self.made.plan, self.made.record, call, fit_keys, fit_values, kept)
        self.made.record.keep_fit(kept)

    def attribute(self, name: String, field: String, mut fields: List[ResultArray]) raises:
        """Fitted attribute `name` as presented (a scalar, a vector, a matrix, None), appended under `field`."""
        ref e = schema_estimator_ref(self.made.record.index)[]
        var which = schema_attribute_index(e, name)
        var nesting = ResultNesting()
        answer_attribute_fields(self.made.plan, self.made.record, self.made.state, e, which, 0, field, field, fields,
                                nesting)

    def call(mut self, operation: Int, x: MemberMatrix, field: String, mut fields: List[ResultArray]) raises:
        """One call of a rows method (MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT) on the fitted state over X: its one
        output, sized by the core, appended under `field`."""
        var call = MemberCall(self.made.plan.route, self.made.state)
        call.x = x
        call.flags = 0
        var kept = List[ResultArray]()
        member_host_call_result(self.made.plan, self.made.record, operation, call, List[String](),
                                List[SchemaValue](), kept)
        if len(kept) == 0:
            raise Error("RuntimeError: mojolearn core: " + self.public + ": the call answered no output")
        var answer = kept[0].copy()
        answer.name = field.copy()
        fields.append(answer^)

    def __del__(deinit self):
        var free = MemberCall(self.made.plan.route, self.made.state)
        try:
            _ = member_call(self.made.plan.member, MEMBER_OP_FREE, free)
        except:
            pass
