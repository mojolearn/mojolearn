# SPDX-License-Identifier: Apache-2.0
"""The Prep member's route admission and the Binarizer / Normalizer admission and import, shared by the member
boundary (providers/python/member_prep_boundary_door.mojo, which imports these back under its old names) and the
public adapters the stateless door calls (providers/python/prep_binarizer_public_door.mojo). Moved unchanged from
the boundary (lane pyout-w4d-L6; PolynomialFeatures' admission, lane pyout-w4f-L6). A leaf: it imports no preprocessing door (prep_stateless_native_door,
prep_encode_native_door, prep_scprep_native_door) and not the boundary, so the stateless door's adapters import it
without a module cycle (AGENTS.md part 6)."""
from std.python import PythonObject
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_get, py_type, py_contains
from bindings.scaler_door_unpack import scaler_door_calls
from bindings.prep_stateless_route_unpack import stateless_entries, stateless_caps
from bindings.prep_normalizer_lifecycle_unpack import _normalizer_norm as normalizer_norm
from bindings.x_prep_native_owner_run import XprepCaps
from bindings.x_prep_native_owner_door import xprep_caps
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import entry_ref_mode, entry_ref_vendor
from bindings.prep_stateless_words_unpack import _degrees as poly_degrees
from bindings.p3_prep_fitted_unpack import prep_fitted_vector
from bindings.classical_arrays_door import classical_address
from core.prep_member import (
    PREP_KIND_BINARIZER, PREP_STATELESS_PARAM_COUNT, PREP_KIND_POLYNOMIAL, PREP_POLY_PARAM_COUNT,
    PREP_BLOCK_POLY_INDEX, PREP_BLOCK_POLY_START,
    PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH, PREP_ROUTE_RANGES, PREP_ROUTE_DEV_PUT, PREP_ROUTE_TAKE_ROWS,
)
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS,
    MEMBER_IMPORT_DONE, MEMBER_F64,
)


def prep_route_admit(model: PythonObject, entries: PythonObject, context: PythonObject, mut owner: MemberOwner,
    held_caps: XprepCaps, scaler_route: Bool) raises:
    # The x_prep transport entry and its capability bits (the route's held
    # selection, else read by name) and the preprocessing image's words.
    # `scaler_route`: the estimator holds a scaler device route (the scalers);
    # the stateless classes read the table from their entries.
    var caps = held_caps
    if not caps.held:
        caps = xprep_caps(entries)
    var flags = 0
    if caps.has_out:
        flags |= PREP_ROUTE_OUT
    if caps.has_scratch:
        flags |= PREP_ROUTE_SCRATCH
    # TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
    if caps.has_ranges:
        flags |= PREP_ROUTE_RANGES
    if caps.dev_put:
        flags |= PREP_ROUTE_DEV_PUT
        # The device row gather of a fold (the door's DeviceRows test, read
        # once here; the door per run).
        if py_get(entries, "x_prep_dev_take_rows") is not None:
            flags |= PREP_ROUTE_TAKE_ROWS
    # The image words of the preprocessing route (the scaler member's): the
    # member table key this family is published under.
    var calls = scaler_door_calls(model, entries, context) if scaler_route else scaler_door_calls(entries)
    if not calls.has_table:
        raise Error("ImportError: mojolearn: this preprocessing image publishes no scaler kernel table entry")
    var vendor = entry_ref_vendor(calls.table.scaler)
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = entry_ref_mode(calls.table.scaler)
    route.vendor = vendor
    route.second = caps.key
    route.has_second = True
    route.flags = flags
    owner.plan.route = route
    owner.pins = entries


def prep_stateless_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    mut owner: MemberOwner) raises:
    # The doors' fit runs on the process's default mode and the estimator's
    # stateless route (bindings/prep_stateless_native_door.mojo, prep_normalizer_fit_pack.mojo).
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    prep_stateless_admit_on(model, fields, kind, stateless_entries(model, mode, context), context, owner)


def prep_stateless_admit_on(model: PythonObject, fields: PythonObject, kind: Int, entries: PythonObject,
    context: PythonObject, mut owner: MemberOwner) raises:
    # The same admission on the image selection `entries` the caller's door already made for this operation (lane
    # pyout-w4e-L6: a transform's miss admits on the fitted mode's image, as the door ran it; no second selection).
    var words = List[Float64](length=PREP_STATELESS_PARAM_COUNT, fill=0.0)
    words[0] = Float64(kind)
    # Binarizer: no threshold here (lane pyout-w4e-L6). The door's fit never read it, so a fit with a threshold
    # float() refuses still fits and a later set_params can fix it; every transform and fit_transform passes the
    # current word in `call.params` [1], read where the door's transform read it
    # (providers/python/prep_binarizer_public_door.mojo `_threshold`). The state's word stays 0.0 (never read by a
    # public call).
    if kind != PREP_KIND_BINARIZER:
        words[1] = Float64(normalizer_norm(fields["norm"]))
    prep_route_admit(model, entries, context, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^


def prep_poly_words(fields: PythonObject, context: PythonObject) raises -> List[Float64]:
    # PolynomialFeatures' parameter words: the door's `_fit` checks, in its order (order, degree), read where the
    # door read them (per fit). Moved from the boundary's `_poly_admit` (lane pyout-w4f-L6).
    var b = builtin_types()
    var order = fields["order"]
    if py_type(order) is not b[].t_str or (String(order) != "C" and String(order) != "F"):
        raise Error("mojolearn: PolynomialFeatures order must be 'C' or 'F'")
    var degrees = poly_degrees(fields, context)
    var words = List[Float64](length=PREP_POLY_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_POLYNOMIAL)
    words[1] = Float64(degrees[0])
    words[2] = Float64(degrees[1])
    words[3] = 1.0 if Bool(py=fields["interaction_only"]) else 0.0
    words[4] = 1.0 if Bool(py=fields["include_bias"]) else 0.0
    return words^


def prep_poly_admit_on(model: PythonObject, fields: PythonObject, entries: PythonObject, context: PythonObject,
    mut owner: MemberOwner) raises:
    # The boundary's `_poly_admit` on the image selection `entries` the caller already made (the selection first,
    # then the door's checks, then the route: the old order).
    var words = prep_poly_words(fields, context)
    prep_route_admit(model, entries, context, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^


def prep_poly_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    # The boundary's `_poly_admit` (moved unchanged): the door's fit selection on the process's default mode.
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    prep_poly_admit_on(model, fields, stateless_entries(model, mode, context), context, owner)


def prep_stateless_state(fields: PythonObject, plan: MemberPlan) raises -> Int:
    # A fitted Binarizer / Normalizer is its width.
    if not py_contains(fields, "n_features_in_"):
        raise Error("NotFittedError: this member is not fitted yet")
    if py_type(fields["n_features_in_"]) is not builtin_types()[].t_int:
        raise Error("TypeError: n_features_in_ must be a native integer")
    var scalars: List[Float64] = [Float64(Int(py=fields["n_features_in_"]))]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 1, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


def _poly_int(fields: PythonObject, name: String) raises -> Int:
    # The boundary's `_int_field` (its words).
    if not py_contains(fields, name):
        raise Error("NotFittedError: this member is not fitted yet")
    if py_type(fields[name]) is not builtin_types()[].t_int:
        raise Error("TypeError: " + name + " must be a native integer")
    return Int(py=fields[name])


def _poly_vector(plan: MemberPlan, mut call: MemberCall, source: PythonObject, block: Int, count: Int,
    context: PythonObject) raises:
    # The boundary's `_import_vector` for a term table vector (never None), its size checked (count < 0: any).
    call.block = block
    call.flags = 0
    var vector = prep_fitted_vector(source, context)
    var size = Int(py=vector.size)
    if count >= 0 and size != count:
        raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
    call.x = MemberMatrix(Int(py=classical_address(vector)), 1, size)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = vector


def prep_poly_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    """A fitted PolynomialFeatures imported ONCE from the attributes the door's transform read (`n_features_in_`,
    `n_output_features_`, `_poly_index`, `_poly_start`): the boundary's `_fitted_state` polynomial branch, moved here
    unchanged (lane pyout-w4f-L6) so the public adapter imports it without a module cycle."""
    var d = _poly_int(fields, "n_features_in_")
    var scalars: List[Float64] = [Float64(d), Float64(_poly_int(fields, "n_output_features_"))]
    var call = member_new(plan)
    try:
        _poly_vector(plan, call, fields["_poly_index"], PREP_BLOCK_POLY_INDEX, -1, context)
        _poly_vector(plan, call, fields["_poly_start"], PREP_BLOCK_POLY_START, Int(scalars[1]) + 1, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state
