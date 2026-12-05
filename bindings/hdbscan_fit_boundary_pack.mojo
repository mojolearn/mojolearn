# SPDX-License-Identifier: Apache-2.0
"""HDBSCAN fit PACK and the fit's one operator (UNPACK -> RUN -> PACK):
public output allocation, fitted-attribute publication, the prediction-data
mapping and the head copy of native scratch into a public array. UNPACK is
bindings/hdbscan_fit_boundary_unpack.mojo; RUN is the HDBSCAN member
(hdbscan/hdbscan_member.mojo, lane L4d wave 6: the door's typed driver calls
of core/hdbscan_fit_api.mojo moved in body for body), entered with the GIL
released, and the number refusals of providers/python/hdbscan_public_lifecycle_run.mojo.
The member writes the fit's outputs into the public arrays allocated here and
keeps the tree scratch for this PACK's head copies; its fit state ends with
the call (the door kept nothing native past its fit)."""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.memory import unsafe_memcpy
from core.hdbscan_fit_api import HDBSCAN_FIT_COUNT
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS,
)
from hdbscan.hdbscan_member import (
    HDBSCAN_MEMBER_KIND, HDB_FIT_WORDS, HDB_PREDICTION_WORDS, HDB_PREDICTION, HDB_BLOCK_PARENTS, HDB_BLOCK_CHILDREN,
    HDB_BLOCK_LAMBDAS, HDB_BLOCK_SIZES, HDB_BLOCK_INVERSE, HDB_BLOCK_EXEMPLARS, HDB_FIT_CAPTURE,
    HDB_PREDICTION_CAPTURE,
)
from bindings.admitted_family_door import admit_family
from bindings.family_common_unpack import FAMILY_I32P, FAMILY_F32P, FAMILY_F64P
from bindings.family_common_pack import family_array
from bindings.classical_arrays_door import classical_address
from bindings.py_balanced import py_setattr, py_setitem
from bindings.hdbscan_fit_boundary_unpack import (
    hdbscan_fit_connection, hdbscan_buffer_span, hdbscan_fit_settings, hdbscan_fit_stage,
    hdbscan_fit_options, hdbscan_member_plan, _hdbscan_mode,
)
from providers.python.hdbscan_public_lifecycle_run import hdbscan_fit_rows


def hdbscan_pack_head(address: Int, count: Int, typestr: String, context: PythonObject) raises -> PythonObject:
    # Same allocation and 4-byte word copy as the replaced Array head helper.
    # The caller pins the native scratch owner until this synchronous copy ends.
    var result = family_array(Python.tuple(count), typestr, context)
    if count:
        unsafe_memcpy(dest=FAMILY_I32P(unsafe_from_address=Int(py=classical_address(result))),
            src=FAMILY_I32P(unsafe_from_address=address), count=count)
        _ = result
    return result


def _set(model: PythonObject, var name: String, value: PythonObject) raises:
    """`setattr(model, name, value)`."""
    py_setattr(model, name^, value)


def hdbscan_fit(model: PythonObject, binding: PythonObject, source: PythonObject,
                context: PythonObject) raises -> PythonObject:
    """`HDBSCAN.fit(X)` on the given image; returns the new `labels_`.

    Same refusals in the same order, the same allocations and address reads
    at the same stages, the same driver calls (now inside the member) and the
    same published attributes as the door body this adapter replaced
    (recoverable at 742af83e5c). The prediction data takes its counts and
    labels from this fit's typed result."""
    # UNPACK. The one admission path: the rank and emptiness refusals, then
    # the borrow or the cast.
    var admitted = admit_family(source, 2, "X", context)
    var x = admitted.array
    # `as_f32_c`'s `copied`: the cast made new storage.
    var copied = not admitted.borrowed
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    hdbscan_fit_rows(n, d)
    var settings = hdbscan_fit_settings(model, context)
    var want_pd = settings.prediction_data
    var labels = family_array(Python.tuple(n), "<i4", context)
    var core = family_array(Python.tuple(n), "<f4", context)
    # Preserve the original initial address admission before probabilities
    # allocation. The info / tree scratch is the member state's.
    var source_address = Int(py=classical_address(x))
    var label_address = Int(py=classical_address(labels))
    var core_address = Int(py=classical_address(core))
    var probs = family_array(Python.tuple(n), "<f4", context)
    var probability_address = Int(py=classical_address(probs))
    _hdbscan_mode(model, binding, context)
    hdbscan_fit_stage(settings, model)
    var connection = hdbscan_fit_connection(binding)
    var options = hdbscan_fit_options(settings, n, d)
    # RUN: one fit state of the member for this call (the door's plan, host
    # snapshot and driver call), its outputs the three arrays above.
    var plan = hdbscan_member_plan(model, binding, context, connection.driver.entry, HDBSCAN_FIT_COUNT,
        connection.host)
    var words: List[Float64] = [Float64(HDBSCAN_MEMBER_KIND), Float64(options.min_samples),
        Float64(options.min_cluster_size), Float64(options.max_cluster_size), 1.0 if options.allow_single else 0.0,
        Float64(options.method), Float64(options.metric), 1.0 if options.prediction_data else 0.0, options.alpha,
        options.epsilon]
    plan.params = words^
    var outputs: List[Float64] = [Float64(label_address), Float64(core_address), Float64(probability_address)]
    var call = member_new(plan)
    var n_clusters = 0
    # The fit's info words: [n_clusters, info[0], info[1], info[2], info[3], info[4]].
    var info = List[Int](length=6, fill=0)
    try:
        call.x = MemberMatrix(source_address, n, d)
        call.params = Int(outputs.unsafe_ptr())
        call.param_count = HDB_FIT_WORDS
        if connection.host:
            # THE SNAPSHOTS UNDER THE GIL (audit lane XG, wave 6): the host image's snapshot of X is taken with
            # the GIL held, as at f2ed0dbf1e (`plan.capture_host_source` before the release); the FIT below takes
            # the plan it made.
            var block = call.block
            call.block = HDB_FIT_CAPTURE
            _ = member_call(plan.member, MEMBER_OP_TRANSFORM, call)
            call.block = block
        with GILReleased(Python()):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
        n_clusters = Int(call.value)
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = FAMILY_F64P(unsafe_from_address=call.dst.data)
        for i in range(6):  # small-loop(the fit's six scalar words)
            info[i] = Int(scalars[i])
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = labels
        _ = core
        _ = probs
        _ = x
        member_free(plan, call)
        _ = connection.provider
        raise error^
    _ = outputs
    # PACK.
    var n_condensed = info[4]
    try:
        _set(model, "n_features_in_", PythonObject(d))
        _set(model, "labels_", labels)
        _set(model, "core_distances_", core)
        _set(model, "probabilities_", probs)
        _set(model, "n_clusters_", PythonObject(n_clusters))
        _set(model, "n_outliers_", PythonObject(info[2]))
        _set(model, "n_boruvka_rounds_", PythonObject(info[3]))
        _set(model, "n_condensed_clusters_", PythonObject(n_condensed))
        _set(model, "_prediction_data", PythonObject(None))
        _set(model, "_raw_data", PythonObject(None))
        if want_pd:
            _set(model, "_prediction_data", _hdbscan_prediction_data(labels, n, info[5], n_condensed, n_clusters,
                plan, call, context))
            # Keep the original borrowed-input copy and publication stage.
            var raw = x
            if not copied:
                raw = family_array(Python.tuple(n, d), "<f4", context)
                unsafe_memcpy(dest=FAMILY_F32P(unsafe_from_address=Int(py=classical_address(raw))),
                    src=FAMILY_F32P(unsafe_from_address=Int(py=classical_address(x))), count=n * d)
                _ = raw
                _ = x
            _set(model, "_raw_data", raw)
    finally:
        # The fit state ends here, as the door's typed plan did.
        member_free(plan, call)
        _ = connection.provider
    _ = x
    _ = core
    _ = probs
    return labels


def _hdbscan_head(plan: MemberPlan, mut call: MemberCall, block: Int, typestr: String,
    context: PythonObject) raises -> PythonObject:
    """The door's head copy (`hdbscan_pack_head`) of one EXPORT view of the fit state's scratch (the count is
    the door's: n_edges, max(n_clusters, 1) or max(n_exemplars, 1))."""
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return hdbscan_pack_head(call.dst.data, call.dst.cols, typestr, context)


def _hdbscan_prediction_data(labels: PythonObject, n: Int, n_edges: Int, n_cond: Int, n_sel: Int,
    plan: MemberPlan, mut call: MemberCall, context: PythonObject) raises -> PythonObject:
    """Same prediction-data mapping, allocations and head copies in the same
    order; the prediction RUN is the fit state's member step (HDB_PREDICTION:
    the door's native snapshot of its six inputs, driver call and release),
    the exemplars its EXPORT head."""
    var pd = Python.dict()
    py_setitem(pd, PythonObject("n_edges"), PythonObject(n_edges))
    py_setitem(pd, PythonObject("n_condensed"), PythonObject(n_cond))
    var parents = _hdbscan_head(plan, call, HDB_BLOCK_PARENTS, "<i4", context)
    var children = _hdbscan_head(plan, call, HDB_BLOCK_CHILDREN, "<i4", context)
    var lambdas = _hdbscan_head(plan, call, HDB_BLOCK_LAMBDAS, "<f4", context)
    var sizes = _hdbscan_head(plan, call, HDB_BLOCK_SIZES, "<i4", context)
    var inverse = _hdbscan_head(plan, call, HDB_BLOCK_INVERSE, "<i4", context)
    var deaths = family_array(Python.tuple(n_cond), "<f4", context)
    var selected = family_array(Python.tuple(max(n_sel, 1)), "<i4", context)
    var offsets = family_array(Python.tuple(n_sel + 1), "<i4", context)
    var index_into = family_array(Python.tuple(n_edges + 1), "<i4", context)
    py_setitem(pd, PythonObject("parents"), parents)
    py_setitem(pd, PythonObject("children"), children)
    py_setitem(pd, PythonObject("lambdas"), lambdas)
    py_setitem(pd, PythonObject("sizes"), sizes)
    py_setitem(pd, PythonObject("inverse_label_map"), inverse)
    py_setitem(pd, PythonObject("deaths"), deaths)
    py_setitem(pd, PythonObject("selected_clusters"), selected)
    # The mapping is still private until return. Preserve its original key
    # insertion order without constructing the replaced full-capacity Array.
    py_setitem(pd, PythonObject("exemplar_idx"), PythonObject(None))
    py_setitem(pd, PythonObject("exemplar_label_offsets"), offsets)
    py_setitem(pd, PythonObject("index_into_children"), index_into)
    # The door's span address reads, in its order (labels, the five heads, the four outputs).
    var spans: List[Float64] = [Float64(hdbscan_buffer_span(labels, n).address),
        Float64(hdbscan_buffer_span(parents, n_edges).address),
        Float64(hdbscan_buffer_span(children, n_edges).address),
        Float64(hdbscan_buffer_span(lambdas, n_edges).address), Float64(hdbscan_buffer_span(sizes, n_edges).address),
        Float64(hdbscan_buffer_span(inverse, n_sel).address), Float64(hdbscan_buffer_span(deaths, n_cond).address),
        Float64(hdbscan_buffer_span(selected, n_sel).address),
        Float64(hdbscan_buffer_span(offsets, n_sel + 1).address),
        Float64(hdbscan_buffer_span(index_into, n_edges + 1).address)]
    var n_exemplars = 0
    try:
        call.params = Int(spans.unsafe_ptr())
        call.param_count = HDB_PREDICTION_WORDS
        # THE SNAPSHOTS UNDER THE GIL (audit lane XG, wave 6): the six input copies (labels_, published above,
        # and the five heads) with the GIL held, as at f2ed0dbf1e (the plan's `capture` before the release); the
        # step below takes the plan it made.
        call.block = HDB_PREDICTION_CAPTURE
        _ = member_call(plan.member, MEMBER_OP_TRANSFORM, call)
        call.block = HDB_PREDICTION
        try:
            with GILReleased(Python()):
                _ = member_call(plan.member, MEMBER_OP_TRANSFORM, call)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = pd
            raise released_error^
        n_exemplars = Int(call.value)
    finally:
        _ = spans
        _ = labels
        _ = parents
        _ = children
        _ = lambdas
        _ = sizes
        _ = inverse
        _ = deaths
        _ = selected
        _ = offsets
        _ = index_into
    py_setitem(pd, PythonObject("n_exemplars"), PythonObject(n_exemplars))
    py_setitem(pd, PythonObject("exemplar_idx"), _hdbscan_head(plan, call, HDB_BLOCK_EXEMPLARS, "<i4", context))
    _ = labels
    return pd
