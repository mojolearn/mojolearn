# SPDX-License-Identifier: Apache-2.0
"""The public AdditiveChi2Sampler and SkewedChi2Sampler methods
(python/mojolearn/_neighbors_chi2_samplers.py `fit`, `transform`,
`fit_transform`) as adapters over the XNEIGHBORS member, kinds
XNEIGHBORS_KIND_ACHI2 (core/xneighbors_member.mojo `_ac_fit`, `_ac_transform`)
and XNEIGHBORS_KIND_SCHI2 (`_sc_fit`, `_sc_transform`): UNPACK -> member_call
-> PACK. The member is the only implementation (wave 4b, lane typed-core-L4);
the old door's `_achi2_fit` / `_achi2_transform` / `_schi2_fit` /
`_schi2_transform` (bindings/neighbors_semi_native_door.mojo) are deleted.

SkewedChi2Sampler (THE VIEW HOLD of the recipe): `_random_weights` (what the
public `random_weights_` property reads) -> SC_BLOCK_WEIGHTS and
`random_offset_` -> SC_BLOCK_OFFSET are views of the state's blocks (both
compared: every transform read them by address); skewedness and
n_components are words (compared: the old door read them per transform).
A miss (load, unpickle, clone, an assigned `random_weights_`, a set_params)
imports the two arrays ONCE (`_schi2_state`) and re-points both fields.

AdditiveChi2Sampler:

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
from core.xneighbors_member import XNEIGHBORS_KIND_ACHI2, XNEIGHBORS_KIND_SCHI2, SC_BLOCK_WEIGHTS, SC_BLOCK_OFFSET
from bindings.classical_arrays_door import classical_address
from bindings.family_common_pack import family_call
from bindings.family_common_unpack import family_is_int
from bindings.member_view_array_pack import member_view_array
from bindings.native_loaded_module_door import native_loaded_module
from bindings.neighbors_semi_native_door import _semi_seed, _semi_float, _semi_out, _schi2_weights
from bindings.py_balanced import py_get
from core.member_abi import MEMBER_OP_EXPORT
from neighbors.neighbors_semi_run import xn_schi2_missing_fit
from providers.python.member_xneighbors_boundary_door import _schi2_state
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


def _xn_public_plan(model: PythonObject, binding: PythonObject, context: PythonObject, b: PythonObject,
    kind: Int, mut pins: PythonObject) raises -> MemberPlan:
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
    owner.plan.kind = kind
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
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_ACHI2, pins)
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
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_ACHI2, pins)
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


# ---------------------------------------------------------------- SkewedChi2Sampler


def _field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without
    one (a missing field, a list): a miss, never a refusal here."""
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _schi2_fit_skew(fields: PythonObject) -> Float64:
    """skewedness as the state's word at fit. The old fit never read it (its
    transform did, first): an unreadable value is the word 0.0 here, so the
    fit refuses nothing new and the next transform misses the hold and
    raises its own refusal where the old transform did."""
    try:
        return _semi_float(family_field(fields, "skewedness"))
    except:
        return Float64(0.0)


def _schi2_pack_views(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    pins: PythonObject, plan: MemberPlan, state: Int, skew: Float64, components: Int, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the held owner (one record write) and
    point `_random_weights` and `random_offset_` at views of its blocks, in
    the old fit's order; `fit`: also n_features_in_. Used by fit and by the
    hold's import fallback (the re-point). Returns the owner."""
    var call = MemberCall(plan.route, state)
    var weights_address = 0
    var features = 0
    var offset_address = 0
    try:
        call.block = SC_BLOCK_WEIGHTS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        weights_address = call.dst.data
        features = call.dst.rows
        call.block = SC_BLOCK_OFFSET
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        offset_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var views: List[Int] = [weights_address, offset_address]
    var words: List[Float64] = [skew, Float64(components)]
    var owner = member_held_view_keep(model, binding, context, pins, plan, state, views^, words^)
    py_setitem(fields, "_random_weights", member_view_array(owner, weights_address, features, components, "<f4",
        context))
    py_setitem(fields, "random_offset_", member_view_array(owner, offset_address, components, 0, "<f4", context))
    if fit:
        py_setitem(fields, "n_features_in_", PythonObject(features))
    return owner


def _schi2_hold(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    skew: Float64, components: Int) raises -> MemberHeldView:
    """THE VIEW HOLD of a transform: the held state while `_random_weights`
    (else a plain `random_weights_`, as the getter reads) and
    `random_offset_` are still its views and skewedness and n_components its
    words; else the two arrays imported ONCE (the member's float32 import),
    kept, and both fields re-pointed."""
    var weights = py_get(fields, PythonObject("_random_weights"), PythonObject(None))
    if weights is None:
        weights = py_get(fields, PythonObject("random_weights_"), PythonObject(None))
    var offset = py_get(fields, PythonObject("random_offset_"), PythonObject(None))
    var views: List[Int] = [_field_address(weights), _field_address(offset)]
    var words: List[Float64] = [skew, Float64(components)]
    var held = member_held_view(model, binding, context, views, words)
    if held.published:
        return held^
    # The old getter's AttributeError when no weights were fitted or set.
    _ = _schi2_weights(fields)
    var b = _semi_b()
    var pins = PythonObject(None)
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_SCHI2, pins)
    # SCHI2_LAZYW (kfeat bit 4: the image's one-call transform over the stored
    # weights), as the old transform read it; word [3], the seed, is fit's only.
    var lazy = (_semi_kfeat_flags(binding, context) & 4) != 0
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_SCHI2), Float64(components), skew, 0.0,
        1.0 if lazy else 0.0]
    plan.params = params^
    var state = _schi2_state(fields, context, plan)
    var owner = _schi2_pack_views(model, fields, binding, context, pins, plan, state, skew, components, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _schi2_public_transform(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`SkewedChi2Sampler.transform(X)`: X, skewedness, n_components, the
    map's buffer, the hold; RUN refuses an entry at or below -skewedness,
    then maps (log into the state's scratch and the map, or the one-call
    lazy map). args: (binding, X)."""
    var fields = py_fields(model)
    var binding = args[0]
    var x = _semi_x(args[1], context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var skew = _semi_float(family_field(fields, "skewedness"))
    var components = _semi_int(family_field(fields, "n_components"))
    var dst = _semi_out(Python.tuple(n, components), "<f4", context)
    var held = _schi2_hold(model, fields, binding, context, skew, components)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(_semi_at(x), n, d)
    call.dst = MemberMatrix(_semi_at(dst), n, components)
    with GILReleased(Python()):
        _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    _ = held.keeper  # the held owner (its state and blocks) through the member call above
    _ = x
    return dst


def _schi2_public_fit(model: PythonObject, args: PythonObject, context: PythonObject,
    transformed: Bool) raises -> PythonObject:
    """`SkewedChi2Sampler.fit(X)`: the weights and offsets from the
    counter-based draw of the bound image, in the old door's order (X,
    n_components, the seed: a RandomState or None is one native draw, the
    refusal of an unusable shape or seed), PACK as views. fit_transform: then
    the transform, as the old door ran it. args: (binding, X)."""
    var fields = py_fields(model)
    var binding = args[0]
    var x = _semi_x(args[1], context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var components = _semi_int(family_field(fields, "n_components"))
    var seed = _semi_seed(family_field(fields, "random_state"), context)
    if not (family_is_int(seed) and d > 0 and components > 0):
        xn_schi2_missing_fit(d, components)
    var word = Int(py=family_call(native_loaded_module("operator").and_, seed, PythonObject(0xFFFFFFFF)))
    var skew = _schi2_fit_skew(fields)
    var lazy = (_semi_kfeat_flags(binding, context) & 4) != 0
    var b = _semi_b()
    var pins = PythonObject(None)
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_SCHI2, pins)
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_SCHI2), Float64(components), skew, Float64(word),
        1.0 if lazy else 0.0]
    plan.params = words^
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(_semi_at(x), n, d)
        with GILReleased(Python()):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = x  # keep the admitted words alive through the member call above
    _ = _schi2_pack_views(model, fields, binding, context, pins, plan, call.state, skew, components, True)
    if transformed:
        return _schi2_public_transform(model, args, context)
    return model


# ---------------------------------------------------------------- dispatch


def _xn_public_route(model: PythonObject, operation: String, var args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    args = xn_admit_arguments(args, context)
    classical_connect_numpy(context)
    if operation == "family_xn_semi_achi2_fit":
        return _achi2_public_fit(model, args, context, False)
    if operation == "family_xn_semi_achi2_transform":
        return _achi2_public_transform(model, args, context)
    if operation == "family_xn_semi_achi2_fit_transform":
        return _achi2_public_fit(model, args, context, True)
    if operation == "family_xn_semi_schi2_fit":
        return _schi2_public_fit(model, args, context, False)
    if operation == "family_xn_semi_schi2_transform":
        return _schi2_public_transform(model, args, context)
    if operation == "family_xn_semi_schi2_fit_transform":
        return _schi2_public_fit(model, args, context, True)
    raise Error("RuntimeError: unknown neighbors operation " + operation)


def xn_sampler_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """The public operation inside its lifecycle (the same lifecycle the old
    door's `neighbors_semi_operation` ran: begin, refusal translation, end,
    finish)."""
    var lifecycle = family_lifecycle_spec(operation)
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        result = _xn_public_route(model, operation, call.args, context)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)
