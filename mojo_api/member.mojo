# SPDX-License-Identifier: Apache-2.0
"""THE MOJO ADAPTER'S ONE GENERIC OWNER (lane MOJOAPI, 2026-12-05): `Member`, a member state of the core's member
layer (core/member_abi.mojo), owned by a Mojo value and freed exactly once by its destructor.

The Mojo adapter is core-side: it imports core and the family directories, never bindings/ (the Python adapter),
never capi/ (the C adapter) and never Python (tools/ops/check_python_only_in_adapter.py --adapter-imports). It
is the same path the C API takes, with the same functions, so a Mojo or MAX user gets exactly the behaviour,
admission, refusal texts and fixes every other adapter gets:

  route       core/member_route_resolve.mojo `member_route` (the compiled-in kernel tables of the binary's column: the
              CPU with -D MOJOLEARN_COLUMN_CPU, else the GPU of its accelerator target, in the binary's numeric mode;
              device= / numeric_mode= of a state made by name follow core/member_route_rule.mojo; the families it
              routes: its MEMBER_ROUTE_FAMILIES; any other refused in words), resolved ONCE per state with its kind
              and kept in `Member.plan`
  digest      core/member_digest.mojo `member_digest_hex` (`Member.digest`: the fitted digest, ABI 7; Python's
              `digest_` of the same fit, lane CAPI-STATE)
  admission   core/member_host_door.mojo `member_host_fit` / `member_host_apply` (the Python doors' words,
              core/member_host_surface.mojo `member_host_admit`), and THE LIFETIME RULE after a fit
  by name     core/member_host_door.mojo `member_host_new_named` / `member_host_fit` (its record named): a state of a schema
              estimator from NAMED values (the core's defaults, checks, refusal texts and stages, as the C path);
              the typed wrappers are GENERATED from capi/mojolearn_api.json into mojo_api/estimators_generated.mojo
              (python3 tools/ops/gen_adapters.py --lang mojo, lane ADAPTER-GEN)
  attributes  core/member_schema_run.mojo: a fitted attribute read BY NAME (no wrapper knows its storage)
  defaults    core/member_host_surface.mojo `member_host_defaults` (positional callers of `Member(family, params)`)
  shape       core/member_host_surface.mojo `member_host_shape`

Ownership: `Member` is Movable and not Copyable, so exactly one value owns a state; its `__del__` sends
MEMBER_OP_FREE once (a refusal there is dropped: a destructor cannot raise). A view a fit or a call reads is the
caller's for that call only (the lifetime rule copies what a fitted state would read later). A view `export`
returns is the state's own words: valid until the next operation on this member or its end.

Errors: every refusal raises an `Error` whose text is the core's (the member's or the admission's words); an
argument error of this file starts "ValueError: mojolearn Mojo API: ".

One member operation per call (serial by nature); the member's RUN is parallel inside as its family is.
"""
from std.memory import unsafe_memcpy
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call,
    MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_F32, MEMBER_F64, MEMBER_I32,
    MEMBER_FAMILY_QUERY, MEMBER_OP_PARTIAL_FIT,
)
from std.collections import Optional
from core.member_route_resolve import member_route, member_route_new_kind
from core.member_host_door import (
    member_host_fit, member_host_apply, member_host_new_named, member_host_outputs, member_host_partial_fit,
    member_host_record,
)
from core.member_digest import member_digest_hex
from core.member_schema_state import MemberSchemaRecord, MemberFitKept
from core.member_labels import MEMBER_CLASSES_LABELS
from core.member_host_surface import member_host_shape
from core.member_schema import schema_find
from core.member_schema_table import schema_estimator
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_find, schema_attribute_read, schema_attribute_copy
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)

comptime _ARGS = "ValueError: mojolearn Mojo API: "


def mojo_api_error(text: String) -> Error:
    """An argument refusal of the Mojo adapter itself (not the core's)."""
    return Error(_ARGS + text)


def host_matrix(data: Int, rows: Int, cols: Int, dtype: Int = MEMBER_F32) raises -> MemberMatrix:
    """A dense row-major host view of `rows` x `cols` elements of `dtype` at address `data` (no copy): the
    zero-copy door for a caller holding its own memory (a pointer from a MAX host buffer, an UnsafePointer). Rows
    0 is a view of no rows (the admission refuses an empty X in the Python door's words)."""
    if rows < 0 or cols < 0:
        raise mojo_api_error("negative shape (" + String(rows) + ", " + String(cols) + ")")
    if rows > 0 and cols > 0 and data == 0:
        raise mojo_api_error("a NULL address with shape (" + String(rows) + ", " + String(cols) + ")")
    return MemberMatrix(data, rows, cols, dtype)


def f32_matrix(x: List[Float32], rows: Int, cols: Int, name: String) raises -> MemberMatrix:
    """`x` (row-major, `rows` x `cols`) as a host view, for the duration of the caller's call."""
    if rows < 0 or cols < 0:
        raise mojo_api_error(name + ": negative shape (" + String(rows) + ", " + String(cols) + ")")
    if len(x) != rows * cols:
        raise mojo_api_error(name + " holds " + String(len(x)) + " values; shape (" + String(rows) + ", "
            + String(cols) + ") needs " + String(rows * cols))
    return MemberMatrix(Int(x.unsafe_ptr()) if len(x) > 0 else 0, rows, cols, MEMBER_F32)


def i32_matrix(y: List[Int32], rows: Int, name: String) raises -> MemberMatrix:
    """`y` (one int32 class code a row) as a host column view."""
    if len(y) != rows:
        raise mojo_api_error(name + " holds " + String(len(y)) + " values; " + String(rows) + " rows need "
            + String(rows))
    return MemberMatrix(Int(y.unsafe_ptr()) if len(y) > 0 else 0, rows, 1, MEMBER_I32)


def labels_matrix(y: List[Float64], rows: Int, name: String) raises -> MemberMatrix:
    """`y` (one NUMERIC class label a row, float64) as a host column view: the core encodes the labels (fit with
    `classes` MEMBER_CLASSES_LABELS; core/member_labels.mojo), predicts and scores them back (lane CORE-ADMIT)."""
    if len(y) != rows:
        raise mojo_api_error(name + " holds " + String(len(y)) + " values; " + String(rows) + " rows need "
            + String(rows))
    return MemberMatrix(Int(y.unsafe_ptr()) if len(y) > 0 else 0, rows, 1, MEMBER_F64)


def weights_matrix(w: List[Float32], rows: Int) raises -> MemberMatrix:
    """sample_weight: empty = not given, else one float32 a row."""
    if len(w) == 0:
        return MemberMatrix()
    if len(w) != rows:
        raise mojo_api_error("sample_weight holds " + String(len(w)) + " values; X has " + String(rows) + " rows")
    return MemberMatrix(Int(w.unsafe_ptr()), rows, 1, MEMBER_F32)


def out_matrix(dst: List[Float32], rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    """A caller's output List as the dst view (written during the call; the caller names it again after)."""
    return MemberMatrix(Int(dst.unsafe_ptr()) if len(dst) > 0 else 0, rows, cols, dtype)


def out_matrix(dst: List[Int32], rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    return MemberMatrix(Int(dst.unsafe_ptr()) if len(dst) > 0 else 0, rows, cols, dtype)


def out_matrix(dst: List[Float64], rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    return MemberMatrix(Int(dst.unsafe_ptr()) if len(dst) > 0 else 0, rows, cols, dtype)


# ---- named values (the generated wrappers turn each typed argument into one; lane ADAPTER-GEN)


def named_bool(value: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if value else 0.0, String(""))


def named_int(value: Int) -> SchemaValue:
    """An int, exact (an int64 travels whole: core/member_schema_types.mojo SchemaValue.integer)."""
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def named_float(value: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, value, String(""))


def named_text(value: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.copy())


def named_none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def named_numbers(values: List[Float64]) -> SchemaValue:
    """A tuple of numbers (MinMaxScaler's feature_range; core/member_schema_types.mojo SCHEMA_VALUE_NUMBERS)."""
    return SchemaValue(values.copy())


def named_array(values: List[Float64], cols: Int) -> SchemaValue:
    """An ARRAY (ABI 8, spec C5): `values` row-major, `cols` its columns (0: a vector; KMeans' init centres)."""
    return SchemaValue(SCHEMA_VALUE_ARRAY, values.copy(), cols, List[String]())


def named_dict(keys: List[String], values: List[Float64]) -> SchemaValue:
    """A DICT with text keys (ABI 8, spec C5): `values[k]` of `keys[k]` (KernelDensity's metric_params)."""
    return SchemaValue(SCHEMA_VALUE_DICT, values.copy(), 0, keys.copy())


def named_dict(keys: List[Float64], values: List[Float64]) -> SchemaValue:
    """A DICT with numeric keys (ABI 8, spec C5: class_weight {label: weight}): the keys then the values."""
    var both = keys.copy()
    for k in range(len(values)):  # small-loop(the entries of one dict value)
        both.append(values[k])
    return SchemaValue(SCHEMA_VALUE_DICT, both^, 0, List[String]())


def named_opt_int(value: Optional[Int]) -> SchemaValue:
    if value:
        return named_int(value.value())
    return named_none()


def named_opt_float(value: Optional[Float64]) -> SchemaValue:
    if value:
        return named_float(value.value())
    return named_none()


def named_opt_text(value: Optional[String]) -> SchemaValue:
    if value:
        return named_text(value.value())
    return named_none()


struct Value(Copyable, Movable):
    """A parameter value of more than one type (RandomForest's max_features: a name, a count, a fraction or None):
    `Value.text("sqrt")`, `Value.integer(3)`, `Value.number(0.5)`, `Value.boolean(True)`, `Value.none()`."""

    var held: SchemaValue

    def __init__(out self, var held: SchemaValue):
        self.held = held^

    @staticmethod
    def none() -> Value:
        return Value(named_none())

    @staticmethod
    def boolean(value: Bool) -> Value:
        return Value(named_bool(value))

    @staticmethod
    def integer(value: Int) -> Value:
        return Value(named_int(value))

    @staticmethod
    def number(value: Float64) -> Value:
        return Value(named_float(value))

    @staticmethod
    def text(value: String) -> Value:
        return Value(named_text(value))

    def named(self) -> SchemaValue:
        return self.held.copy()


struct Member(Movable):
    """One member state of a routed family, owned by this value (module note), with its record
    (core/member_schema_state.mojo: its capability mask and class name, and for a state made BY NAME its schema
    estimator index and named values, so its fit runs the schema's fit stages, the C path's timing, and its
    attributes are read by name; the labels of a fit on numeric labels and its fitted shape). The record is this
    value's own, read in place by every call (lane CAPI-STATE: the process-wide stores it was looked up in are
    gone)."""

    var plan: MemberPlan
    var state: Int
    var record: MemberSchemaRecord

    def __init__(out self, estimator: String, var keys: List[String], var values: List[SchemaValue]) raises:
        """A state of the schema estimator `estimator` (its Python class name) from named values: the construct
        stage refuses here (an unknown or repeated name, the constructor's checks), the later stages at `fit`."""
        var index = schema_find(estimator)
        if index < 0:
            raise mojo_api_error("no estimator named '" + estimator + "' in the core schema")
        # the NEW state with its record (its mask read once; a refused mask frees the state in the core)
        var made = member_host_new_named(index, keys, values)
        self.plan = made.plan.copy()
        self.state = made.state
        self.record = MemberSchemaRecord()
        swap(self.record, made.record)  # AGENTS.md part 6: never a nested field moved out with ^

    def __init__(out self, family: Int, params: List[Float64]) raises:
        """MEMBER_OP_NEW of `family` on this binary's column with the NEW words `params` (the family's documented
        order; core/member_host_surface.mojo `member_host_defaults` gives the library's defaults)."""
        # the route of the kind NEW word 0 names (a kind-dependent family), resolved once and kept in `self.plan`
        var address = Int(params.unsafe_ptr()) if len(params) > 0 else 0
        var plan = member_route(family, member_route_new_kind(family, address, len(params)),
                                MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
        var new = MemberCall(plan.route)
        new.params = Int(params.unsafe_ptr()) if len(params) > 0 else 0
        new.param_count = len(params)
        _ = member_call(plan.member, MEMBER_OP_NEW, new)
        var state = new.state
        var record = MemberSchemaRecord()
        try:
            record = member_host_record(plan, state)  # its mask and class name, once
        except error:
            var free = MemberCall(plan.route, state)
            try:
                _ = member_call(plan.member, MEMBER_OP_FREE, free)
            except:
                pass  # the NEW state's mask refused; its free is best effort and the first refusal is raised
            raise error^
        self.plan = plan^
        self.state = state
        self.record = record^

    def __del__(deinit self):
        if self.state != 0:
            try:
                var free = MemberCall(self.plan.route, self.state)
                _ = member_call(self.plan.member, MEMBER_OP_FREE, free)
            except:
                pass  # a destructor cannot raise; the store's generation check refuses any later use
            # the record (labels, named values) goes with this value (lane CAPI-STATE: no store to forget it in)

    def family(self) -> Int:
        return self.plan.family

    def estimator(self) -> String:
        """The public class name of this state's kind (the name the refusal texts use): its schema estimator for a
        state made by name, else the capability mask's rule (kept in the record at construction)."""
        return self.record.name.copy()

    def fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int) raises:
        """Admit and fit on host views (y, weights: `MemberMatrix()` when not given; classes 0 unless a
        classifier: its class count with int32 codes, or MEMBER_CLASSES_LABELS with numeric labels the core
        encodes)."""
        self.fit(x, y, weights, classes, List[String](), List[SchemaValue]())

    def fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
            fit_keys: List[String], fit_values: List[SchemaValue]) raises:
        """`fit` with the fit method's keywords by name (lane CORE-ADMIT: RandomForest's feature_importances),
        checked by the schema at their stages (a state made by name)."""
        var call = MemberCall(self.plan.route, self.state)
        call.x = x
        call.y = y
        call.weights = weights
        call.classes = classes
        self._fit(call, fit_keys, fit_values)

    def _fit(mut self, mut call: MemberCall, fit_keys: List[String], fit_values: List[SchemaValue]) raises:
        """A state made by name runs its schema fit stages (the C path's timing); else the plain host fit. What the
        fit changed (its labels, fitted shape, call-stage refusal) is kept in this value's record."""
        if not self.record.named() and len(fit_keys) > 0:
            raise mojo_api_error("fit keywords need a state made by name")
        # kept on both paths: a fit that raises after the member's own FIT has refitted it (lane AUDIT-STATE)
        var kept = MemberFitKept()
        try:
            member_host_fit(self.plan, self.record, call, fit_keys, fit_values, kept)
        except error:
            self.record.keep_fit(kept)
            raise error^
        self.record.keep_fit(kept)

    def fit_output(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
                   operation: Int, dst: MemberMatrix) raises:
        """`fit` that also writes `operation`'s output for the training rows into `dst` (fit_predict,
        fit_transform) in the same call."""
        var call = MemberCall(self.plan.route, self.state)
        call.x = x
        call.y = y
        call.weights = weights
        call.classes = classes
        call.fit_output = operation
        call.dst = dst
        self._fit(call, List[String](), List[SchemaValue]())

    def apply(mut self, operation: Int, x: MemberMatrix, dst: MemberMatrix) raises -> Float64:
        """Admit and run PREDICT, PREDICT_PROBA, DECISION, TRANSFORM, INVERSE_TRANSFORM, PREDICT_STD or
        SCORE_SAMPLES from `x` into `dst`; returns `call.value` (0 for these)."""
        var call = MemberCall(self.plan.route, self.state)
        call.x = x
        call.dst = dst
        member_host_apply(self.plan, self.record, operation, call)
        return call.value

    def call(mut self, operation: Int, x: MemberMatrix, dst: MemberMatrix, query: Int) raises -> Float64:
        """`apply` of a method with a QUERY word (ABI 8, spec C24: predict_log_proba, kneighbors, sample, ...: the
        base operation with MEMBER_FAMILY_QUERY and `call.block` = query; the schema method's `query`, -1 none)."""
        var call = MemberCall(self.plan.route, self.state)
        call.x = x
        call.dst = dst
        if query >= 0:
            call.flags = MEMBER_FAMILY_QUERY
            call.block = query
        member_host_apply(self.plan, self.record, operation, call)
        return call.value

    def update(mut self, operation: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int) raises:
        """Admit and run a training operation over the fitted state that returns nothing (PARTIAL_FIT: the C path's
        partial fit, core/member_host_door.mojo `member_host_partial_fit`: the casts, admission, weights and a
        named state's fit stages of a fit, then one more batch)."""
        var call = MemberCall(self.plan.route, self.state)
        call.x = x
        call.y = y
        call.weights = weights
        call.classes = classes
        if operation == MEMBER_OP_PARTIAL_FIT:
            var kept = MemberFitKept()  # kept on both paths, as `_fit` (lane AUDIT-STATE)
            try:
                member_host_partial_fit(self.plan, self.record, call, List[String](), List[SchemaValue](), kept)
            except error:
                self.record.keep_fit(kept)
                raise error^
            self.record.keep_fit(kept)
        else:
            member_host_apply(self.plan, self.record, operation, call)

    def score(mut self, operation: Int, x: MemberMatrix, y: MemberMatrix) raises -> Float64:
        """Admit and run SCORE: x (and y: `MemberMatrix()` when the estimator scores X alone) -> the value."""
        return self.score(operation, x, y, MemberMatrix())

    def score(mut self, operation: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix) raises -> Float64:
        """`score` with sample_weight (`MemberMatrix()`: none): the weighted accuracy or R^2 the estimator's score
        computes."""
        var call = MemberCall(self.plan.route, self.state)
        call.x = x
        call.y = y
        call.weights = weights
        member_host_apply(self.plan, self.record, operation, call)
        return call.value

    def attribute(self, name: String) raises -> List[UInt8]:
        """Fitted attribute `name` of a state made by name, as dense row-major bytes (the core says where it is
        stored: core/member_schema_run.mojo); the typed accessors below read them."""
        if not self.record.named():
            raise mojo_api_error("attribute " + name + ": this state was not made by name (no schema estimator)")
        ref e = schema_estimator_ref(self.record.index)[]  # read in place (lane LOOP-SPINE: was built per read)
        var which = schema_attribute_find(e, name)
        if which < 0:
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + name + "'")
        # never `read` (AGENTS.md part 6)
        var attr = schema_attribute_read(self.plan, self.record, self.state, e, which)
        var bytes = List[UInt8](length=attr.bytes(), fill=0)
        if len(bytes) > 0:
            schema_attribute_copy(attr, Int(bytes.unsafe_ptr()), len(bytes))
        return bytes^

    def attribute_f32(self, name: String) raises -> List[Float32]:
        var bytes = self.attribute(name)
        var out = List[Float32](length=len(bytes) // 4, fill=0.0)
        if len(out) > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(), src=bytes.unsafe_ptr().bitcast[Float32](), count=len(out))
        _ = len(bytes)
        return out^

    def attribute_f64(self, name: String) raises -> List[Float64]:
        var bytes = self.attribute(name)
        var out = List[Float64](length=len(bytes) // 8, fill=0.0)
        if len(out) > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(), src=bytes.unsafe_ptr().bitcast[Float64](), count=len(out))
        _ = len(bytes)
        return out^

    def attribute_as_f64(self, name: String) raises -> List[Float64]:
        """Attribute `name` as float64 values whatever its stored dtype (core/member_convert.mojo: the classes_ of a
        fit on numeric labels, float64 or int64 as the labels were; lane CORE-ADMIT)."""
        if not self.record.named():
            raise mojo_api_error("attribute " + name + ": this state was not made by name (no schema estimator)")
        ref e = schema_estimator_ref(self.record.index)[]  # read in place (lane LOOP-SPINE: was built per read)
        var which = schema_attribute_find(e, name)
        if which < 0:
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + name + "'")
        # never `read` (AGENTS.md part 6)
        var attr = schema_attribute_read(self.plan, self.record, self.state, e, which)
        var out = List[Float64](length=attr.rows * attr.cols, fill=0.0)
        if len(out) > 0:
            schema_attribute_copy(attr, Int(out.unsafe_ptr()), len(out) * 8, MEMBER_F64)
        return out^

    def attribute_int(self, name: String) raises -> Int:
        """A scalar int64 attribute (n_features_in_, n_classes_)."""
        var bytes = self.attribute(name)
        if len(bytes) != 8:
            raise mojo_api_error("attribute " + name + " is not one int64")
        var value = Int(bytes.unsafe_ptr().bitcast[Int64]()[])
        _ = len(bytes)
        return value

    def attribute_float(self, name: String) raises -> Float64:
        """A scalar float64 attribute (intercept_)."""
        var values = self.attribute_f64(name)
        if len(values) != 1:
            raise mojo_api_error("attribute " + name + " is not one float64")
        return values[0]

    def outputs(self, operation: Int, features: Int, targets: Int) raises -> List[Int]:
        """[columns, dtype] of `operation`'s dst for `features` input columns (MEMBER_OP_OUTPUTS; the labels' dtype
        for a classifier fitted on numeric labels: core/member_host_door.mojo `member_host_outputs`)."""
        return member_host_outputs(self.plan, self.record, self.state, operation, features, targets)

    def export(self, block: Int) raises -> MemberMatrix:
        """The fitted block `block` as a view of the state's own words (no copy; module note)."""
        var call = MemberCall(self.plan.route, self.state)
        call.block = block
        _ = member_call(self.plan.member, MEMBER_OP_EXPORT, call)
        return call.dst

    def export_f32(self, block: Int) raises -> List[Float32]:
        """A copy of a float32 block, row-major."""
        var view = self.export(block)
        _require_dense(view, MEMBER_F32, block)
        var out = List[Float32](length=view.rows * view.cols, fill=0.0)
        if len(out) > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(),
                          src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data), count=len(out))
        return out^

    def export_f64(self, block: Int) raises -> List[Float64]:
        """A copy of a float64 block (SCALARS), row-major."""
        var view = self.export(block)
        _require_dense(view, MEMBER_F64, block)
        var out = List[Float64](length=view.rows * view.cols, fill=0.0)
        if len(out) > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(),
                          src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data), count=len(out))
        return out^

    def shape(self) raises -> List[Int]:
        """[features, outputs, classes] of the fitted state."""
        return member_host_shape(self.plan, self.state, self.record.mask, self.record.fitted_shape)

    def digest(self) raises -> String:
        """The fitted digest: 64 lowercase hex digits, Python's `digest_` of the same fit (core/member_digest.mojo,
        the identity digest; the C API's mojolearn_member_digest), or refused in words for an estimator whose
        digest_ fields the core schema does not describe yet. The same fit gives the same digest on every column."""
        return member_digest_hex(self.plan, self.record, self.state)


def apply_float32(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
    """`operation` into a new float32 rows x (its OUTPUTS width) List (moved from mojo_api/estimators.mojo)."""
    var view = f32_matrix(x, rows, cols, "X")
    var width = member.outputs(operation, cols, 1)[0]
    var out = List[Float32](length=rows * width, fill=0.0)
    _ = member.apply(operation, view, out_matrix(out, rows, width, MEMBER_F32))
    return out^


def apply_float64(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Float64]:
    """`operation` into a new float64 rows x (its OUTPUTS width) List, written by the core (a classifier fitted on
    numeric labels predicts the labels; a float32 output widened once: core/member_host_door.mojo)."""
    var view = f32_matrix(x, rows, cols, "X")
    var width = member.outputs(operation, cols, 1)[0]
    var out = List[Float64](length=rows * width, fill=0.0)
    _ = member.apply(operation, view, out_matrix(out, rows, width, MEMBER_F64))
    return out^


def apply_int32(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:
    """`operation` (one int32 a row: labels, codes) into a new List."""
    var view = f32_matrix(x, rows, cols, "X")
    var out = List[Int32](length=rows, fill=-1)
    _ = member.apply(operation, view, out_matrix(out, rows, 1, MEMBER_I32))
    return out^


def _require_dense(view: MemberMatrix, dtype: Int, block: Int) raises:
    if view.dtype != dtype:
        raise Error("RuntimeError: mojolearn Mojo API: block " + String(block) + " has dtype " + String(view.dtype)
            + ", expected " + String(dtype))
    if view.stride != view.cols or view.offset != 0:
        raise Error("RuntimeError: mojolearn Mojo API: block " + String(block) + " is not a dense row-major view")
