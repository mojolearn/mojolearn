# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the KMeans family (KMeans, kind 0;
`_mojolearn_member = (MEMBER_FAMILY_KMEANS, 0)` on the class). Recipe:
MEMBER-ABI-V2.md; RUN: core/kmeans_member.mojo.

  * `kmeans_member_admit` (UNPACK, once per member): the estimator's own
    parameter admission (bindings/kmeans_native_unpack.mojo
    `kmeans_fit_init`, `kmeans_fit_scalars`: same refusals, same order),
    its binding through the estimator's own binding route (`device=` and
    the numeric mode, `estimator_binding`), and that binding's KMeans entry
    as the route's `entry` with its capability word in `route.flags`.
    Explicit starting centers (`init='array'` with `init_centroids`, or an
    array `init`) are DATA read once here (lane mf-clu6): the rank and
    emptiness refusals of the door's admission, one cast to float32, the
    words packed behind the scalar words (core/cluster_member_words.mojo);
    the shape and finiteness refusals run in RUN at fit, where X gives the
    feature count, in the door's order.
  * `kmeans_member_pack` (PACK): the fitted attributes the estimator's own
    fit writes (cluster_centers_ frozen, labels_, inertia_, n_iter_,
    sum_scale_, weight_scale_, n_features_in_), from the member state's blocks.
  * `kmeans_member_state` (UNPACK): a member state from a fitted KMeans.

SERIAL BY NATURE: one member's admission or publication (a few record reads
and two block copies); a caller runs its members in parallel.
"""
from core.member_schema import schema_pack
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT
from core.member_schema_table import SCHEMA_INDEX_KMEANS
from std.memory import bitcast, unsafe_memcpy
from std.python import Python, PythonObject
from bindings.image_identity_pack import image_identity_words_of
from std.python._cpython import GILReleased
from bindings.admitted_family_door import (
    admit_family, admit_family_input, admit_family_cast, admit_family_weights_array,
)
from bindings.admitted_input_unpack import AdmittedX
from bindings.family_common_pack import family_call
from bindings.family_common_unpack import family_repr, family_str
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.kmeans_native_unpack import (
    _HOLDER, _kmeans_admitted, _kmeans_host_x, _kmeans_metric, _kmeans_x,
)
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_family_view_pack import member_family_view
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_fields
from core.kmeans_native_api import KMEANS_CAP_FOLD
from core.member_abi import (
    member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_OP_SCORE,
    MEMBER_X_ROWS_TESTED, MEMBER_WEIGHTS_TESTED, MEMBER_HOME_DEVICE, MEMBER_I32, MEMBER_I64,
)
from core.member_families import MEMBER_FAMILY_KMEANS
from bindings.array_metadata_pyapi_door import array_python_shape
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.cluster_keys_unpack import cluster_keys
from bindings.family_common_pack import family_array
from bindings.kmeans_descriptor_boundary_door import kmeans_connection, kmeans_provider
from bindings.kmeans_native_unpack import kmeans_fit_init, kmeans_fit_scalars, KMeansFitScalars, KMeansFitInit
from bindings.member_owner_unpack import MemberOwner
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze
from bindings.py_balanced import py_call, py_get, py_setitem
from core.cluster_member_words import member_words_append_f32
from bindings.array_metadata_pyapi_door import ArrayPin
from core.device_route import DeviceRoute, device_vendor_code
from core.member_route_rows import kmeans_route_row
from core.entry_table import EntryRef, entry_ref_word
from core.hostptr import f32_ptr
from core.kmeans_native_api import KMEANS_MODE, KMEANS_CAP_HOST, KMEANS_NATIVE_COUNT
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_F64,
)
from bindings.host_estimator_binding_pyapi_door import estimator_member_binding
from x_cluster.kmeans_descriptor_boundary_run import kmeans_capabilities, kmeans_driver

comptime _INIT_ARRAY = 2


def _held_keep_or_free(model: PythonObject, plan_key: PythonObject, context: PythonObject, pins: PythonObject,
    plan: MemberPlan, state: Int, var words: List[Float64]) raises -> PythonObject:
    """`member_held_object_keep` of a NEW `state` (obligation 4 of bindings/member_held_view_door.mojo THE SAFETY
    RULES; wave 7 round 3, lane R3-CLU): the keep's only raise before it allocates the owner is its type refusal
    (the owner type is not loaded): the state is then still the caller's and is freed here, never leaked; any
    later raise is the owner's to free."""
    try:
        return member_held_object_keep(model, plan_key, context, pins, plan, state, words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^


def kmeans_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator."""
    classical_connect_numpy(context)
    var settings = kmeans_fit_init(fields, b, context)
    # An explicit Host* class (its own host-only word, lane mf-iterimp3b): the host image its own methods
    # bind (`estimator_member_binding`); any other class: the estimator's binding route, as before.
    var binding = estimator_member_binding(model, "_mojolearn", context)
    var connection = kmeans_connection(binding)
    var capabilities = kmeans_capabilities(connection)
    var host = (capabilities & KMEANS_CAP_HOST) != 0
    var scalars = kmeans_fit_scalars(fields, settings.clusters, host, b, context)
    owner.plan.route = _kmeans_route(binding, connection, capabilities)
    var words = kmeans_member_words(scalars, settings)
    if settings.init_code == _INIT_ARRAY:
        _start_words(settings.init_centroids, context, words)
    owner.plan.params = words^
    owner.pins = Python.tuple(binding, kmeans_provider(connection))
    return True


def kmeans_member_words(scalars: KMeansFitScalars, settings: KMeansFitInit) raises -> List[Float64]:
    """The member's eight NEW words packed by the core schema (core/schema/kmeans.json through
    core/member_schema.mojo `schema_pack`, the C path's packing): n_clusters, init code, n_init, max_iter, tol,
    random_state's bits, metric code, oversampling_factor, every value admitted by this door already (its
    Python conversions), so nothing is refused here. The integers travel exact (SchemaValue.integer): a
    random_state above 2**53 keeps every bit of its int64 word (lane ADAPTER-GEN item 2). Once per fit / plan."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    keys.append(String("n_clusters"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(scalars.clusters), Int64(scalars.clusters), String("")))
    keys.append(String("init"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(settings.init_code), Int64(settings.init_code), String("")))
    keys.append(String("n_init"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(scalars.restarts), Int64(scalars.restarts), String("")))
    keys.append(String("max_iter"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(scalars.iterations), Int64(scalars.iterations), String("")))
    keys.append(String("tol"))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, scalars.tolerance, String("")))
    keys.append(String("random_state"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(scalars.seed), Int64(scalars.seed), String("")))
    keys.append(String("metric"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(settings.metric_code), Int64(settings.metric_code), String("")))
    keys.append(String("oversampling_factor"))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, settings.oversampling, String("")))
    var packed = schema_pack(SCHEMA_INDEX_KMEANS, keys, values)
    return packed.words.copy()


def _kmeans_route(binding: PythonObject, connection: Int, capabilities: Int) raises -> DeviceRoute:
    """The member route of `binding`'s KMeans entry: its mode, vendor, entry
    and capability word (one metadata read, one vendor read on a GPU image)."""
    var host = (capabilities & KMEANS_CAP_HOST) != 0
    var driver = kmeans_driver(connection)
    var mode = driver.metadata(KMEANS_MODE)
    var vendor = 0
    if not host:
        # Lane IDR (wave 6): from the binding's identity record (core/image_identity.mojo) when it published one.
        var vendor_text = String()
        var image_mode = 0
        if not image_identity_words_of(binding, "mojolearn", vendor_text, image_mode):
            vendor_text = String(py_call(binding.mojolearn_vendor))
        vendor = device_vendor_code(vendor_text)
        if vendor <= 0:
            raise Error("ImportError: mojolearn: the KMeans binding names no GPU vendor")
    # The family's one route row (core/member_route_rows.mojo; the C library's too, lane CAPI-DEVICES).
    return kmeans_route_row(mode, vendor, EntryRef(driver.entry, entry_ref_word(mode, vendor, KMEANS_NATIVE_COUNT)),
                            capabilities)


def _start_words(source: PythonObject, context: PythonObject, mut words: List[Float64]) raises:
    """Explicit starting centers as parameter words: [8] 1 given / 0 absent,
    [9] rows, [10] columns, then the float32 words (the door's admission:
    `admit_family_input`'s rank and emptiness refusals, then one cast)."""
    if source is None:
        words.append(0.0)
        words.append(0.0)
        words.append(0.0)
        return
    var pin = ArrayPin()
    var snapshot = admit_family_input(source, 2, "init_centroids", context, pin)
    admit_family_cast(snapshot, pin, "init_centroids", context)
    var rows = snapshot.shape[0]
    var cols = snapshot.shape[1]
    words.append(1.0)
    words.append(Float64(rows))
    words.append(Float64(cols))
    member_words_append_f32(words, snapshot.source.addr, rows * cols)
    _ = source  # the borrowed words stay alive through the copy above
    _ = snapshot^
    _ = pin^


def kmeans_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (bindings/kmeans_native_pack.mojo
    `_kmeans_fit`: the same names, frozen centers; the held state owns
    the resident centers)."""
    classical_connect_numpy(context)
    var nk = cluster_keys()
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_FAMILY
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var k = call.dst.rows
    var d = call.dst.cols
    var centers = family_array(Python.tuple(k, d), "<f4", context)
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(centers))), src=f32_ptr(call.dst.data), count=k * d)
    call.block = MEMBER_BLOCK_FAMILY + 1
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var n = call.dst.cols
    var labels = family_array(Python.tuple(n), "<i4", context)
    if n > 0:
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(labels))),
            src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call.dst.data), count=n)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var inertia = scalars[0]
    var iterations = Int(scalars[1])
    var sum_scale = scalars[2]
    var weight_scale = scalars[3]
    _ = fitted_freeze(centers, context)
    py_setitem(fields, nk[].k_cluster_centers_, centers)
    py_setitem(fields, nk[].k_labels_, labels)
    py_setitem(fields, nk[].k_inertia_, PythonObject(inertia))
    py_setitem(fields, nk[].k_n_iter_, PythonObject(iterations))
    py_setitem(fields, nk[].k_sum_scale_, PythonObject(sum_scale))
    py_setitem(fields, nk[].k_weight_scale_, PythonObject(weight_scale))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    # The estimator's own `_kmeans_release` (f2ed0dbf1e bindings/kmeans_native_pack.mojo:228-230): the field
    # stays in `__dict__` as None, as the public fit writes it (`_kmeans_pack_views`). Nothing reads it; the
    # write keeps the fitted model's fields (vars, pickle state) the old door's (wave 7 round 2, R2-CLU).
    py_setitem(fields, _HOLDER, PythonObject(None))


def kmeans_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, query: Bool = False) raises -> Int:
    """UNPACK: a new member state holding the fitted centers and scalars of
    `model` (labels_ are not needed to predict or transform and are not
    imported). The caller frees it (`member_free`). `query` (the public
    hold's miss): a scalar attribute that is not a number is imported as 0.0
    instead of refused, as the old door's queries never read the four."""
    classical_connect_numpy(context)
    var source = py_get(fields, PythonObject("cluster_centers_"), PythonObject(None))
    if source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    # The finite scan stays: the old door's query admitted cluster_centers_ with it on every miss of its
    # resident record (f2ed0dbf1e bindings/kmeans_native_pack.mojo:315-321, the same refusal text).
    var centers = admit_family(source, 2, "cluster_centers_", context, finite=True).array
    var k = Int(py=centers.shape[0])
    var d = Int(py=centers.shape[1])
    var scalars: List[Float64] = [0.0, 0.0, 0.0, 0.0]
    var names: List[String] = ["inertia_", "n_iter_", "sum_scale_", "weight_scale_"]
    for i in range(4):  # driver-loop: four fitted scalar attributes
        var value = py_get(fields, PythonObject(names[i]), PythonObject(None))
        if value is not None:
            if query:
                # wave 6 audit AN: the old query read none of these (f2ed0dbf1e kmeans_native_pack.mojo
                # `_kmeans_query`); no query reads them from the state (`_kmeans_pack_views` with fit False
                # republishes none), so an assigned non-number is not a refusal here.
                try:
                    scalars[i] = Float64(py=value)
                except:
                    scalars[i] = 0.0
            else:
                scalars[i] = Float64(py=value)
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_FAMILY
        call.x = MemberMatrix(Int(py=classical_address(centers)), k, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 4, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = centers
    _ = source
    _ = len(scalars)
    return call.state


# ================================================================ THE PUBLIC DOOR
# (lane typed-core-L4, wave 4, 2026-12-04: Python out of the core). KMeans'
# public fit / fit_predict / fit_transform / predict / transform / score
# (bindings/kmeans_native_pack.mojo `_kmeans_operation_route`) are UNPACK ->
# member_call -> PACK over THIS family's member (core/kmeans_member.mojo), with
# THE VIEW HOLD (bindings/member_held_view_door.mojo): `cluster_centers_` and
# `labels_` ARE views of the member state's blocks (no copy at fit; the kernel
# writes the state's centers and labels in place, as the old door's kernel
# wrote the published arrays). UNPACK keeps the old door's admissions,
# refusals and their order; RUN is the member, on the same KMeans native entry
# (`KMeansNativeDriver.fit` / `.query` / `.score` / `.prepare`); nothing here
# decides a route or runs a kernel. The resident device centers are the
# state's (minted at its first query, released at its next fit, import or
# free), where the old door kept a `KMeansResidentOwner` keyed by the frozen
# centers' identity. Old door deleted (code recoverable at f2ed0dbf1e):
# bindings/kmeans_native_pack.mojo `_kmeans_fit`, `_kmeans_query`,
# `_kmeans_held`, `_kmeans_resident`; bindings/kmeans_owner_boundary_door.mojo
# `KMeansResidentOwner` and its prepare / match / handle functions.

# The member's family-local FIT flag core/kmeans_member.mojo `KMEANS_START_TESTED` (2^50; spelled here so this
# adapter, linked into the META images through bindings/member_leaf_boundary_door.mojo, does not import the
# member module): the public admission tested the starting centers (`_public_start_words`), the member does not
# scan them again (wave 7 round 1, lane R1-CLU).
comptime _KMEANS_START_TESTED = 1 << 50
comptime KMEANS_PUBLIC_FIT = 0
comptime KMEANS_PUBLIC_FIT_PREDICT = 1
comptime KMEANS_PUBLIC_FIT_TRANSFORM = 2
comptime KMEANS_PUBLIC_PREDICT = 0
comptime KMEANS_PUBLIC_TRANSFORM = 1
comptime KMEANS_PUBLIC_SCORE = 2


def _kmeans_public_plan(model: PythonObject, binding: PythonObject, connection: Int, capabilities: Int,
    context: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's binding: the one its held state
    was made with (a refit or an import resolves nothing), else resolved ONCE
    here (the route's mode and vendor, then the member entry)."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    else:
        plan.family = MEMBER_FAMILY_KMEANS
        plan.kind = 0
        plan.route = _kmeans_route(binding, connection, capabilities)
        plan.member = member_resolve_family(MEMBER_FAMILY_KMEANS, plan.route)
    return plan^


def _kmeans_x_view(x: AdmittedX, cols: Int, mut call: MemberCall) raises:
    """X of the call: the admitted host words, or a model-selection fold's
    resident store ids (a device-home base with its device-home int64 row
    index: the member gathers on the device, as the old door's fold entry)."""
    if x.store.active():
        var base = MemberMatrix(x.store.base_id, x.store.base_rows, cols)
        base.home = MEMBER_HOME_DEVICE
        var index = MemberMatrix(x.store.index_id, x.rows, 1, MEMBER_I64)
        index.home = MEMBER_HOME_DEVICE
        call.x = base
        call.row_index = index
    else:
        call.x = MemberMatrix(x.address, x.rows, cols)
    # A cast X was tested in the cast (the old door's `not x.finite`).
    if x.finite and not x.store.active():
        call.flags |= MEMBER_X_ROWS_TESTED


def _kmeans_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, binding: PythonObject, pins: PythonObject, fit: Bool, metric: Int) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and point `cluster_centers_` (frozen, as the old door froze it) at
    a view of its centers block; `fit`: also `labels_` (a view of its labels
    block) and the scalar fitted attributes, in the old door's order. Used by
    fit and by the hold's import fallback (the re-point). Returns the owner."""
    var nk = cluster_keys()
    var call = MemberCall(plan.route, state)
    var centers_address = 0
    var k = 0
    var d = 0
    var labels_address = 0
    var n = 0
    var scalars_address = 0
    var loop_address = 0
    var loop_words = 0
    try:
        call.block = MEMBER_BLOCK_FAMILY
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        centers_address = call.dst.data
        k = call.dst.rows
        d = call.dst.cols
        if fit:
            call.block = MEMBER_BLOCK_FAMILY + 1
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            labels_address = call.dst.data
            n = call.dst.cols
            call.block = MEMBER_BLOCK_SCALARS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            scalars_address = call.dst.data
            call.block = MEMBER_BLOCK_FAMILY + 2
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            loop_address = call.dst.data
            loop_words = call.dst.cols
    except error:
        member_free(plan, call)
        raise error^
    # THE BLOCK LIST of the KMeans family: cluster_centers_ -> FAMILY (a
    # frozen view, compared: every query reads it); labels_ -> FAMILY + 1 (a
    # view; no query reads it, not compared); the metric code a query reads
    # from the parameters (a word, compared: a set_params(metric=...) after
    # fit makes the next query import once with the new code, as the old
    # door read it per query); inertia_, n_iter_, sum_scale_, weight_scale_
    # (SCALARS) and fit_loop_ (FAMILY + 2) are copied attributes no query reads.
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): cluster_centers_ is keyed on
    # its data address AND the identity of the published view (the view itself is the field: premise 1).
    var words: List[Float64] = [Float64(metric)]
    var owner = _held_keep_or_free(model, binding, context, pins, plan, state, words^)
    var centers = member_family_view(owner, centers_address, k, d, "<f4", True, context)
    var keys = List[Int](capacity=2)
    member_held_key(keys, centers, centers_address)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, nk[].k_cluster_centers_, centers)
    if fit:
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_address)
        py_setitem(fields, nk[].k_labels_, member_family_view(owner, labels_address, n, 0, "<i4", False, context))
        py_setitem(fields, nk[].k_inertia_, PythonObject(scalars[0]))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[1])))
        # `fit_loop_` (lane ab-loop-mode): (Lloyd iterations summed over the
        # restarts, loop milliseconds); not saved in the archive.
        var iterations = 0
        var milliseconds = Float64(0.0)
        if loop_words >= 2:
            var loop = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=loop_address)
            iterations = Int(loop[0])
            milliseconds = loop[1]
        py_setitem(fields, nk[].k_fit_loop_, Python.tuple(iterations, milliseconds))
        py_setitem(fields, nk[].k_sum_scale_, PythonObject(scalars[2]))
        py_setitem(fields, nk[].k_weight_scale_, PythonObject(scalars[3]))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
        # The old door's `_kmeans_release`: the field stays in `__dict__` as None.
        py_setitem(fields, _HOLDER, PythonObject(None))
    return owner


def kmeans_public_fit(model: PythonObject, args: PythonObject, output: Int, context: PythonObject) raises -> PythonObject:
    """`KMeans.fit(X, sample_weight)` (`output` KMEANS_PUBLIC_FIT: the
    model), `fit_predict` (the `labels_` view) or `fit_transform` (the
    fitted rows' distances: one fused call where the image has it). UNPACK
    in the old door's order, a NEW member state fitted, PACK as views.
    args: (binding, X, sample_weight)."""
    classical_connect_numpy(context)
    var b = native_loaded_module("builtins")
    var binding = args[0]
    var source = args[1]
    var sample_weight = args[2]
    var fields = py_fields(model)
    var settings = kmeans_fit_init(fields, b, context)
    var k_obj = settings.clusters
    var x = _kmeans_x(source, context)
    var connection = kmeans_connection(binding)
    var capabilities = kmeans_capabilities(connection)
    # THE DOOR'S WEIGHTED FOLD (lane vdf-scope-cluster3): a DeviceRows fold
    # stays on the device on an image with the fold entry, weighted or not;
    # otherwise its rows are gathered on the host.
    var fold_fit = x.store.active() and (capabilities & KMEANS_CAP_FOLD) != 0
    if x.store.active() and not fold_fit:
        x = _kmeans_host_x(source, x, context)
    var n = x.rows
    var d = x.cols
    host_inference_scalar(k_obj, context)
    if Bool(py=family_call(native_loaded_module("operator").gt, k_obj, PythonObject(n))):
        raise Error("mojolearn: n_clusters=" + family_str(k_obj) + " exceeds n_samples=" + String(n))
    var k = Int(py=family_call(b.int, k_obj))
    var start = List[Float64]()
    if settings.init_code == _INIT_ARRAY:
        if settings.init_centroids is None:
            raise Error("mojolearn: init='array' needs init_centroids")
        _public_start_words(settings.init_centroids, k_obj, k, d, context, start)
    var weights = PythonObject(None)
    if sample_weight is not None:
        weights = admit_family_weights_array(sample_weight, n, True, context)
    var distances = PythonObject(None)
    if output == KMEANS_PUBLIC_FIT_TRANSFORM:
        distances = family_array(Python.tuple(n, k), "<f4", context)
    var scalars = kmeans_fit_scalars(fields, k_obj, (capabilities & KMEANS_CAP_HOST) != 0, b, context)
    var plan = _kmeans_public_plan(model, binding, connection, capabilities, context)
    var words = kmeans_member_words(scalars, settings)
    for i in range(len(start)):  # small-loop(the starting centers' packed words, once per fit)
        words.append(start[i])
    plan.params = words^
    var call = member_new(plan)
    var py = Python()
    try:
        _kmeans_x_view(x, d, call)
        if settings.init_code == _INIT_ARRAY:
            # `_public_start_words` refused a non-finite start (admit_family_cast, finite True).
            call.flags |= _KMEANS_START_TESTED
        if sample_weight is not None:
            call.weights = MemberMatrix(Int(py=classical_address(weights)), n, 1)
            call.flags |= MEMBER_WEIGHTS_TESTED
        if output == KMEANS_PUBLIC_FIT_TRANSFORM:
            call.dst = MemberMatrix(Int(py=classical_address(distances)), n, k)
            call.fit_output = MEMBER_OP_TRANSFORM
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = fields
        _ = settings
        _ = x
        _ = weights
        _ = distances
        member_free(plan, call)
        raise error^
    _ = x^
    _ = weights
    # The member read its parameter words at NEW only: the kept plan holds none, so a query's hold hit copies
    # no parameter list (bindings/member_held_view_door.mojo `member_held_object_view` copies the plan per hit;
    # with an array init the words held the k x d starting centers). A refit sets them again.
    plan.params = List[Float64]()
    var pins = Python.tuple(binding, kmeans_provider(connection))
    _ = _kmeans_pack_views(model, fields, context, plan, call.state, binding, pins, True, settings.metric_code)
    if output == KMEANS_PUBLIC_FIT_TRANSFORM:
        return distances
    if output == KMEANS_PUBLIC_FIT_PREDICT:
        var nk = cluster_keys()
        var labels = py_get(fields, nk[].k_labels_)
        return labels
    return model


def _public_start_words(source: PythonObject, k_obj: PythonObject, k: Int, d: Int, context: PythonObject,
    mut words: List[Float64]) raises:
    """Explicit starting centers of a public fit, admitted in the old door's
    order and words (rank and emptiness, the shape against (n_clusters,
    features of X), then the cast with its finite refusal), as the member's
    words [8] 1, [9] rows, [10] columns, then the float32 words."""
    var pin = ArrayPin()
    var snapshot = admit_family_input(source, 2, "init_centroids", context, pin)
    if snapshot.shape[0] != k or snapshot.shape[1] != d:
        raise Error("mojolearn: init_centroids must be (" + family_str(k_obj) + ", " + String(d)
                    + "), got " + family_repr(array_python_shape(snapshot)))
    admit_family_cast(snapshot, pin, "init_centroids", context, True,
                      "Input init_centroids contains NaN or infinity (KMeans).")
    words.append(1.0)
    words.append(Float64(k))
    words.append(Float64(d))
    member_words_append_f32(words, snapshot.source.addr, k * d)
    _ = source  # the borrowed words stay alive through the copy above
    _ = snapshot^
    _ = pin^


def _field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without
    one: a miss, never a refusal here."""
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _kmeans_hold(model: PythonObject, fields: PythonObject, centers: PythonObject, binding: PythonObject,
    connection: Int, capabilities: Int, clusters: Int, metric: Int, context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while `cluster_centers_` is
    still its view and the metric its word; else (load, unpickle, clone, an
    assigned field, a set_params(metric=...)) the fields imported ONCE into a
    new state (the old door's admission of `cluster_centers_`: same refusals),
    kept, and `cluster_centers_` re-pointed to its frozen view."""
    var keys = List[Int](capacity=2)
    member_held_key(keys, centers, _field_address(centers))
    var words: List[Float64] = [Float64(metric)]
    var held = member_held_object_view(model, binding, context, keys, words)
    if held.published:
        return held^
    var plan = _kmeans_public_plan(model, binding, connection, capabilities, context)
    # A query reads only n_clusters (the centers' rows) and the metric.
    var params: List[Float64] = [Float64(clusters), 0.0, 1.0, 0.0, 0.0, 0.0, Float64(metric), 0.0]
    plan.params = params^
    var state = kmeans_member_state(model, fields, context, PythonObject(None), plan, True)
    plan.params = List[Float64]()  # read at NEW only; the kept plan holds none (as the fit's)
    var pins = Python.tuple(binding, kmeans_provider(connection))
    var owner = _kmeans_pack_views(model, fields, context, plan, state, binding, pins, False, metric)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def kmeans_public_query(model: PythonObject, binding: PythonObject, source: PythonObject, query: Int,
    sample_weight: PythonObject, context: PythonObject, admitted: Bool) raises -> PythonObject:
    """`KMeans.predict` (int32 labels), `transform` (float32 distances) or
    `score(X, sample_weight)` (minus the inertia, a Python float), RUN by the
    held member state. `admitted`: X is the public lifecycle's admitted
    float32 snapshot (tested by the kernel over its upload, as before)."""
    classical_connect_numpy(context)
    var fields = py_fields(model)
    var centers = py_get(fields, PythonObject("cluster_centers_"), PythonObject(None))
    if centers is None:
        raise Error("RuntimeError: this estimator is not fitted yet")
    var metric_code = _kmeans_metric(fields, context)
    var x: AdmittedX
    if admitted and _kmeans_admitted(source, context):
        x = AdmittedX(source, source, Int(py=classical_address(source)), Int(py=source.shape[0]),
                      Int(py=source.shape[1]), 2, True, False)
    else:
        x = _kmeans_x(source, context)
    var connection = kmeans_connection(binding)
    var capabilities = kmeans_capabilities(connection)
    # A weighted fold score stays on the device as a weighted fold fit does.
    var fold_query = x.store.active() and (capabilities & KMEANS_CAP_FOLD) != 0
    if x.store.active() and not fold_query:
        x = _kmeans_host_x(source, x, context)
    var n = x.rows
    var d = x.cols
    var shape = centers.shape
    var dc = Int(py=shape[1])
    if d != dc:
        raise Error("mojolearn: X has " + String(d) + " features, KMeans was fitted with " + String(dc))
    var k = Int(py=shape[0])
    var held = _kmeans_hold(model, fields, centers, binding, connection, capabilities, k, metric_code, context)
    var call = MemberCall(held.plan.route, held.state)
    _kmeans_x_view(x, d, call)
    var destination = PythonObject(None)
    var weights = PythonObject(None)
    var operation = MEMBER_OP_PREDICT
    if query == KMEANS_PUBLIC_SCORE:
        operation = MEMBER_OP_SCORE
        if sample_weight is not None:
            weights = admit_family_weights_array(sample_weight, n, True, context)
            call.weights = MemberMatrix(Int(py=classical_address(weights)), n, 1)
            call.flags |= MEMBER_WEIGHTS_TESTED
    elif query == KMEANS_PUBLIC_TRANSFORM:
        operation = MEMBER_OP_TRANSFORM
        destination = family_array(Python.tuple(n, k), "<f4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, k)
    else:
        destination = family_array(Python.tuple(n), "<i4", context)
        call.dst = MemberMatrix(Int(py=classical_address(destination)), n, 1, MEMBER_I32)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, operation, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = held.keeper
        _ = destination
        _ = weights
        _ = x
        raise released_error^
    # In-flight queries pin the held owner (its state, resident centers and
    # pins) and the admitted words.
    _ = held.keeper
    _ = x^
    _ = weights
    if query == KMEANS_PUBLIC_SCORE:
        return PythonObject(call.value)
    return destination
