# SPDX-License-Identifier: Apache-2.0
"""The public AdditiveChi2Sampler methods (python/mojolearn/_neighbors_chi2_samplers.py
`fit`, `transform`, `fit_transform`) as an adapter over the XNEIGHBORS member,
kind XNEIGHBORS_KIND_ACHI2 (core/xneighbors_member.mojo `_ac_fit`,
`_ac_transform`): UNPACK -> member_call -> PACK. The member is the only
implementation (wave 4b, lane typed-core-L4); the old door's `_achi2_fit` /
`_achi2_transform` (bindings/neighbors_semi_native_door.mojo) are deleted.

  * The hold: the class is stateless (its transform reads no fitted array and
    needs no fit), so the held member state carries the parameter words only:
    sample_steps, the interval and its validity, compared on every transform
    (a set_params(...) after fit makes one new state, as the old door read
    the fields per call). The view list is one fixed marker word: the shared
    hold reads an empty list as the generation hold (bindings/member_held_view_door.mojo
    :102, ask in the RESULT), and no fitted block exists to compare.
  * The plan (route, entry, pins) is resolved once per estimator: the held
    plan when one exists, else `_route_of` on the door's binding.
  * A sparse X keeps its sparse result: the member counts the map's stored
    entries (MEMBER_DST_NONZEROS) and `achi2_csr_pack` builds the CSR arrays
    from the dense map, as the old door did.

SERIAL BY NATURE: one public call; the kernels run inside the member.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_pack import family_field
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_view, member_held_view_keep, member_held_route_plan,
)
from bindings.member_owner_unpack import MemberOwner
from bindings.neighbors_semi_native_door import (
    _achi2_interval_unpack, _semi_kfeat_flags, _semi_int, _semi_x, _semi_out_written, _semi_at, _semi_b,
    achi2_csr_pack,
)
from bindings.py_balanced import py_call, py_fields, py_setitem
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_DST_NONZEROS,
)
from core.member_families import MEMBER_FAMILY_XNEIGHBORS
from core.xneighbors_member import XNEIGHBORS_KIND_ACHI2
from neighbors.neighbors_semi_run import xn_achi2_width
from providers.python.family_public_lifecycle_pyapi_door import family_lifecycle_begin, family_lifecycle_finish
from providers.python.family_public_lifecycle_run import family_lifecycle_spec
from providers.python.member_xneighbors_boundary_door import _route_of
from providers.python.neighbors_public_lifecycle_pyapi_door import neighbors_public_end, neighbors_public_refusal
from providers.python.x_neighbors_descriptor_pyapi_door import xn_admit_arguments


# The one view word of an AdditiveChi2Sampler hold (no fitted block exists;
# see the module docstring). Any fixed nonzero word: never a data address.
comptime _ACHI2_HOLD_MARKER = 1


def _achi2_sparse(source: PythonObject, b: PythonObject) raises -> Bool:
    """The old door's sparse test of the public X (a scipy.sparse matrix)."""
    return (Bool(py=py_call(b.hasattr, source, PythonObject("toarray")))
            and Bool(py=py_call(b.hasattr, source, PythonObject("nnz"))))


def _achi2_plan(model: PythonObject, binding: PythonObject, context: PythonObject, b: PythonObject,
    mut pins: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's binding: the held one (a refit or a
    new transform state resolves nothing), else resolved ONCE here (the
    image's route and entry, `_route_of`, then the member entry). `pins`:
    what keeps the image loaded (the held owner's, or the route's)."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        return prior.plan.copy()
    var owner = MemberOwner()
    _route_of(binding, b, owner)
    owner.plan.family = MEMBER_FAMILY_XNEIGHBORS
    owner.plan.kind = XNEIGHBORS_KIND_ACHI2
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_XNEIGHBORS, owner.plan.route)
    pins = owner.pins
    return owner.plan.copy()


def _achi2_keep(model: PythonObject, binding: PythonObject, context: PythonObject, pins: PythonObject,
    plan: MemberPlan, state: Int, steps: Int, interval: Tuple[Float64, Bool]) raises -> PythonObject:
    """Hand `state` to the estimator's held owner (one record write)."""
    var views: List[Int] = [_ACHI2_HOLD_MARKER]
    var words: List[Float64] = [Float64(steps), interval[0], 1.0 if interval[1] else 0.0]
    return member_held_view_keep(model, binding, context, pins, plan, state, views^, words^)


def _achi2_hold(model: PythonObject, binding: PythonObject, context: PythonObject, b: PythonObject,
    steps: Int, interval: Tuple[Float64, Bool]) raises -> MemberHeldView:
    """THE HOLD of a transform: the held state while the parameter words are
    the ones it was made with; else (no fit, load, unpickle, clone, a
    set_params) ONE new state with the current words, kept. Nothing is
    imported: the map reads no fitted state (the member transforms an
    unfitted state), so no refusal moves ahead of the transform's own."""
    var views: List[Int] = [_ACHI2_HOLD_MARKER]
    var words: List[Float64] = [Float64(steps), interval[0], 1.0 if interval[1] else 0.0]
    var held = member_held_view(model, binding, context, views, words)
    if held.published:
        return held^
    var pins = PythonObject(None)
    var plan = _achi2_plan(model, binding, context, b, pins)
    # Word [4], the fit's device scan, is read by fit only.
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_ACHI2), Float64(steps), interval[0],
        1.0 if interval[1] else 0.0, 0.0]
    plan.params = params^
    var call = member_new(plan)
    var owner = PythonObject(None)
    try:
        owner = _achi2_keep(model, binding, context, pins, plan, call.state, steps, interval)
    except error:
        member_free(plan, call)
        raise error^
    held.state = call.state
    held.plan = plan^
    held.keeper = owner
    held.published = True
    return held^


def _achi2_public_fit(model: PythonObject, args: PythonObject, context: PythonObject,
    transformed: Bool) raises -> PythonObject:
    """`AdditiveChi2Sampler.fit(X)` (`transformed` False: the model) or
    `fit_transform(X)` (the map of X, sparse for a sparse X), in the old
    door's order: X, the negative-entry refusal (the device scan where the
    image has it), the interval check, n_features_in_; fit_transform then
    maps the same rows without the transform's second scan (`checked`).
    args: (binding, X)."""
    var b = _semi_b()
    var fields = py_fields(model)
    var binding = args[0]
    var source = args[1]
    var sparse = transformed and _achi2_sparse(source, b)
    var x = _semi_x(source, context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var count = Int(py=x.size)
    # XN_FAST_ACHI2_DEVSCAN: the device scan; it answers -2 below its size gate.
    var scan = count != 0 and (_semi_kfeat_flags(binding, context) & 1) != 0
    var interval = _achi2_interval_unpack(fields)
    var steps = _semi_int(family_field(fields, "sample_steps"))
    var width = xn_achi2_width(d, steps)
    var pins = PythonObject(None)
    var plan = _achi2_plan(model, binding, context, b, pins)
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_ACHI2), Float64(steps), interval[0],
        1.0 if interval[1] else 0.0, 1.0 if scan else 0.0]
    plan.params = words^
    # A negative width (sample_steps < 1): the old fit_transform fitted, then
    # its transform refused the map's shape; the fit runs alone here and the
    # same refusal follows it.
    var mapped = transformed and width >= 0
    var dst = PythonObject(None)
    if mapped:
        dst = _semi_out_written(Python.tuple(n, width), context)
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(_semi_at(x), n, d)
        if mapped:
            call.dst = MemberMatrix(_semi_at(dst), n, width)
            call.fit_output = MEMBER_OP_TRANSFORM
            if sparse:
                call.flags |= MEMBER_DST_NONZEROS
        with GILReleased(Python()):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = x  # keep the admitted words alive through the member call above
    _ = dst
    _ = _achi2_keep(model, binding, context, pins, plan, call.state, steps, interval)
    py_setitem(fields, "n_features_in_", PythonObject(d))
    if not transformed:
        return model
    if not mapped:
        return _semi_out_written(Python.tuple(n, width), context)  # refuses the negative dimension
    if sparse:
        return achi2_csr_pack(dst, n, width, Int(call.value), context)
    return dst


def _achi2_public_transform(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`AdditiveChi2Sampler.transform(X)` (no fit needed), in the old door's
    order: X, sample_steps, the map's shape, the interval; RUN refuses a
    negative entry, then an invalid interval. args: (binding, X)."""
    var b = _semi_b()
    var fields = py_fields(model)
    var binding = args[0]
    var source = args[1]
    var sparse = _achi2_sparse(source, b)
    var x = _semi_x(source, context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var steps = _semi_int(family_field(fields, "sample_steps"))
    var width = xn_achi2_width(d, steps)
    var dst = _semi_out_written(Python.tuple(n, width), context)
    var interval = _achi2_interval_unpack(fields)
    var held = _achi2_hold(model, binding, context, b, steps, interval)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(_semi_at(x), n, d)
    call.dst = MemberMatrix(_semi_at(dst), n, width)
    if sparse:
        call.flags |= MEMBER_DST_NONZEROS
    with GILReleased(Python()):
        _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    _ = held.keeper  # the held owner (its state) through the member call above
    _ = x
    if sparse:
        return achi2_csr_pack(dst, n, width, Int(call.value), context)
    return dst


def _achi2_public_route(model: PythonObject, operation: String, var args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    args = xn_admit_arguments(args, context)
    classical_connect_numpy(context)
    if operation == "family_xn_semi_achi2_fit":
        return _achi2_public_fit(model, args, context, False)
    if operation == "family_xn_semi_achi2_transform":
        return _achi2_public_transform(model, args, context)
    if operation == "family_xn_semi_achi2_fit_transform":
        return _achi2_public_fit(model, args, context, True)
    raise Error("RuntimeError: unknown neighbors operation " + operation)


def achi2_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """The public operation inside its lifecycle (the same lifecycle the old
    door's `neighbors_semi_operation` ran: begin, refusal translation, end,
    finish)."""
    var lifecycle = family_lifecycle_spec(operation)
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        result = _achi2_public_route(model, operation, call.args, context)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)
