# SPDX-License-Identifier: Apache-2.0
"""THE MOJO ADAPTER'S ONE GENERIC OWNER (lane MOJOAPI, 2026-12-05): `Member`, a member state of the core's member
layer (core/member_abi.mojo), owned by a Mojo value and freed exactly once by its destructor.

The Mojo adapter is core-side: it imports core and the family directories, never bindings/ (the Python adapter),
never capi/ (the C adapter) and never Python (tools/ops/check_python_only_in_adapter.py --adapter-imports). It
is the same path the C API takes, with the same functions, so a Mojo or MAX user gets exactly the behaviour,
admission, refusal texts and fixes every other adapter gets:

  route       core/member_route_resolve.mojo `member_route_host` (the compiled-in host kernel tables; the CPU
              column; the families it routes: Scaler, KMeans, Linear, Forest; any other refused in words)
  admission   core/member_host_door.mojo `member_host_fit` / `member_host_apply` (the Python doors' words,
              core/member_host_surface.mojo `member_host_admit`), and THE LIFETIME RULE after a fit
  defaults    core/member_host_surface.mojo `member_host_defaults` (the typed wrappers, mojo_api/estimators.mojo)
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
from core.device_route import DEVICE_CPU
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call,
    MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_F32, MEMBER_F64, MEMBER_I32,
)
from core.member_route_resolve import member_route_host
from core.member_host_door import member_host_mask, member_host_fit, member_host_apply
from core.member_host_surface import member_host_shape, member_host_estimator
from checks.numerics import GLOBAL_NUMERIC_MODE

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


struct Member(Movable):
    """One member state of a routed family, owned by this value (module note)."""

    var plan: MemberPlan
    var state: Int
    var mask: Int

    def __init__(out self, family: Int, params: List[Float64]) raises:
        """MEMBER_OP_NEW of `family` on the host column with the NEW words `params` (the family's documented
        order; mojo_api/estimators.mojo builds them from the library's defaults)."""
        var plan = member_route_host(family, DEVICE_CPU, Int(GLOBAL_NUMERIC_MODE), 0)
        var new = MemberCall(plan.route)
        new.params = Int(params.unsafe_ptr()) if len(params) > 0 else 0
        new.param_count = len(params)
        _ = member_call(plan.member, MEMBER_OP_NEW, new)
        var state = new.state
        var mask = 0
        try:
            mask = member_host_mask(plan, state)
        except error:
            var free = MemberCall(plan.route, state)
            try:
                _ = member_call(plan.member, MEMBER_OP_FREE, free)
            except:
                pass  # the NEW state's mask refused; its free is best effort and the first refusal is raised
            raise error^
        self.plan = plan^
        self.state = state
        self.mask = mask

    def __del__(deinit self):
        if self.state != 0:
            try:
                var free = MemberCall(self.plan.route, self.state)
                _ = member_call(self.plan.member, MEMBER_OP_FREE, free)
            except:
                pass  # a destructor cannot raise; the store's generation check refuses any later use

    def family(self) -> Int:
        return self.plan.family

    def estimator(self) -> String:
        """The public class name of this state's kind (the name the refusal texts use)."""
        return member_host_estimator(self.plan.family, self.mask)

    def fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int) raises:
        """Admit and fit on host views (y, weights: `MemberMatrix()` when not given; classes 0 unless a
        classifier)."""
        var call = MemberCall(self.plan.route, self.state)
        call.x = x
        call.y = y
        call.weights = weights
        call.classes = classes
        member_host_fit(self.plan, call)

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
        member_host_fit(self.plan, call)

    def apply(mut self, operation: Int, x: MemberMatrix, dst: MemberMatrix) raises -> Float64:
        """Admit and run PREDICT, PREDICT_PROBA, DECISION, TRANSFORM, INVERSE_TRANSFORM, PREDICT_STD or
        SCORE_SAMPLES from `x` into `dst`; returns `call.value` (0 for these)."""
        var call = MemberCall(self.plan.route, self.state)
        call.x = x
        call.dst = dst
        member_host_apply(self.plan, operation, call)
        return call.value

    def outputs(self, operation: Int, features: Int, targets: Int) raises -> List[Int]:
        """[columns, dtype] of `operation`'s dst for `features` input columns (MEMBER_OP_OUTPUTS)."""
        var call = MemberCall(self.plan.route, self.state)
        call.flags = operation
        call.x.cols = features
        call.y.cols = targets
        _ = member_call(self.plan.member, MEMBER_OP_OUTPUTS, call)
        var out = List[Int](length=2, fill=0)
        out[0] = call.out_cols
        out[1] = call.out_dtype
        return out^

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
        return member_host_shape(self.plan, self.state, self.mask)


def _require_dense(view: MemberMatrix, dtype: Int, block: Int) raises:
    if view.dtype != dtype:
        raise Error("RuntimeError: mojolearn Mojo API: block " + String(block) + " has dtype " + String(view.dtype)
            + ", expected " + String(dtype))
    if view.stride != view.cols or view.offset != 0:
        raise Error("RuntimeError: mojolearn Mojo API: block " + String(block) + " is not a dense row-major view")
