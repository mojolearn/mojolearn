# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the XDecomp family: its place in
`bindings/member_boundary_door.mojo` (recipe: MEMBER-ABI-V2.md; RUN:
core/xdecomp_member.mojo). Published: IncrementalPCA (kind 0,
`_mojolearn_member = (32, 0)`), NMF (kind 3, `(32, 3)`),
GaussianRandomProjection (kind 5, `(32, 5)`), SparseRandomProjection (kind 6,
`(32, 6)`), FastICA (kind 7, `(32, 7)`), FactorAnalysis (kind 8, `(32, 8)`),
DictionaryLearning (9), MiniBatchDictionaryLearning (10), SparseCoder (11),
SparsePCA (12), MiniBatchSparsePCA (13), EllipticEnvelope (14), LatentDirichletAllocation (15), Isomap (16),
LocallyLinearEmbedding (17). Every setting is a member or a native refusal
(lane mf-nbr6): a given w_init (FastICA), code_init / dict_init (the
dictionary learners) and V_init / U_init (SparsePCA) are DATA, admitted once
here as the doors admit them (`decomp_input`, C-order float32), pinned with
the plan and handed to the fit by address; a Python callback (the dictionary
learners) is refused in the door's words, with the native alternative; an
Isomap radius model carries its radius and its text; a
LocallyLinearEmbedding whose default-mode helper image differs from its
route carries the helper as `route.second`. The family's other classes carry
no mark yet: a caller keeps their own doors, and admit refuses their kinds
in words.

  * `xdecomp_member_admit` (UNPACK, once per member): the estimator's own
    route through its resolver (the IncrementalPCA door's `_ipca_route`: a
    hit is one record read), turned into the member's `DeviceRoute`, and the
    parameter words of the member file, read with the door's own checks.
  * `xdecomp_member_pack` (PACK): the fitted attributes of the estimator's
    own fit, from the member state's blocks.
  * `xdecomp_member_state` (UNPACK): a member state from a fitted estimator.

SERIAL BY NATURE: one member's admission or publication (a few record reads
and seven block copies); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.math import nan
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_input_unpack import admit_f32, admit_x
from bindings.classical_arrays_door import classical_address
from bindings.admitted_family_door import admit_family
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_get, py_setitem, py_call, py_contains
from bindings.decomp_device_route_door import decomp_route_hit
from bindings.decomp_truth_boundary_unpack import decomp_truth
from bindings.ipca_descriptor_boundary_door import _ipca_route as ipca_route, ipca_provider
from bindings.ipca_keys_unpack import ipca_keys
from bindings.ipca_owner_boundary_door import _freeze as ipca_freeze
from bindings.ipca_descriptor_boundary_door import ipca_connection
from bindings.admitted_input_unpack import AdmittedX
from bindings.classical_arrays_door import classical_numpy
from core.ipca_native_state import ipca_output_shape
from x_decomp.ipca_run import ipca_batch_size, ipca_check_features, ipca_reads_previous
from core.rp_native_run import rp_check_features
from core.xdecomp_member import XDECOMP_IPCA_PARTIAL_WORDS, XDECOMP_IPCA_PARAM_COUNT
from core.member_abi import MEMBER_OP_PARTIAL_FIT
from bindings.ipca_keys_unpack import IpcaKeys
from x_decomp.ipca_descriptor_boundary_run import ipca_driver, ipca_mode, ipca_vendor, ipca_resident
from bindings.decomp_scalar_admission_unpack import decomp_scalar_admit, decomp_scalar_repr
from bindings.decomp_scalar_compare_unpack import decomp_name_admitted as decomp_name
from bindings.decomp_owner_common_unpack import decomp_set_mode
from bindings.classical_arrays_door import classical_typed_native
from bindings.nmf_descriptor_boundary_door import _nmf_route as nmf_route, NMF_PROVIDER_PINS
from bindings.nmf_native_door import (
    _int as nmf_int, _float as nmf_float, _truth as nmf_truth, _seed as nmf_seed, _validate as nmf_validate,
    _address as nmf_address,
)
from bindings.nmf_keys_unpack import nmf_keys
from bindings.py_balanced import py_item
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from core.nmf_native_state import nmf_output_shape
from x_decomp.nmf_native_run import (
    nmf_components, nmf_fit_init, nmf_check_custom, nmf_check_features, NMF_INIT_WORD_DEFAULT, NMF_INIT_WORD_UNKNOWN,
)
from x_decomp.nmf_descriptor_boundary_run import nmf_driver, nmf_mode, nmf_vendor, nmf_capabilities
from x_decomp.nmf_owner import NMF_INIT_RANDOM, NMF_INIT_NNDSVD, NMF_INIT_NNDSVDA, NMF_INIT_NNDSVDAR, NMF_INIT_GIVEN
from core.nmf_native_api import NMF_NATIVE_COUNT, NMF_CAP_FIT, NMF_CAP_INVERSE
from core.device_route import DeviceRoute
from core.seq_member_rows import SEQ_ROUTE_STORE
from bindings.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)
from x_prep.transport_abi import XP_TRANSPORT_ABI, XP_OP_COUNT
from core.entry_table import EntryRef, entry_ref_word
from core.hostptr import f32_ptr
from core.ipca_native_api import IPCA_NATIVE_COUNT
from core.xdecomp_member import (
    XDECOMP_KIND_IPCA, XDECOMP_KIND_NMF, XDECOMP_ROUTE_RESIDENT, XDECOMP_ROUTE_NMF_INVERSE, XDECOMP_BLOCK_COMPONENTS, XDECOMP_BLOCK_SINGULAR,
    XDECOMP_BLOCK_MEAN, XDECOMP_BLOCK_VAR, XDECOMP_BLOCK_VARIANCE, XDECOMP_BLOCK_RATIO,
    XDECOMP_KIND_GRP, XDECOMP_KIND_SRP, XDECOMP_ROUTE_POOL, XDECOMP_BLOCK_RP_INVERSE, XDECOMP_KIND_ICA,
    XDECOMP_KIND_FA, XDECOMP_KIND_DL, XDECOMP_KIND_MBDL, XDECOMP_KIND_CODER, XDECOMP_KIND_SPCA, XDECOMP_KIND_MBSPCA,
    XDECOMP_DL_PARAM_COUNT, XDECOMP_MBDL_PARAM_COUNT, XDECOMP_CODER_PARAM_COUNT, XDECOMP_SPCA_PARAM_COUNT,
    XDECOMP_MBSPCA_PARAM_COUNT, XDECOMP_ROUTE_KIT_RESIDENT, XDECOMP_ROUTE_KIT_SHIFT, XDECOMP_KIND_ENVELOPE,
    XDECOMP_ENVELOPE_PARAM_COUNT, XDECOMP_KIND_LDA, XDECOMP_LDA_PARAM_COUNT, XDECOMP_KIND_ISOMAP,
    XDECOMP_ISOMAP_PARAM_COUNT, XDECOMP_KIND_LLE, XDECOMP_LLE_PARAM_COUNT, XDECOMP_ICA_PARAM_COUNT,
    XDECOMP_DL_INIT_WORD, XDECOMP_MBDL_INIT_WORD, XDECOMP_SPCA_INIT_WORD, XDECOMP_LLE_HELPER_WORD,
    XDECOMP_KIND_MDS, XDECOMP_MDS_PARAM_COUNT, XDECOMP_RP_PARAM_COUNT, XDECOMP_FA_PARAM_COUNT,
    XDECOMP_NMF_PARAM_COUNT, XDECOMP_CODER_LENT, XDECOMP_MDS_INIT_LENT,
    XDECOMP_KIND_CMDS, XDECOMP_CMDS_PARAM_COUNT,
)
from bindings.manifold_settings_native_door import ManifoldSettings, mani_route_context
from bindings.manifold_storage_native_unpack import ManifoldMatrix
from core.operation_names_mani import MANI_OPN_FAMILY_MANI_ISO_FIT, MANI_OPN_FAMILY_MANI_LLE_FIT
from core.operation_names_mani import MANI_OPN_FAMILY_MANI_MDS_FIT
from bindings.mani_decomp_native_door import mani_iso_plan, mani_lle_plan, _mani_check
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.member_held_owner_unpack import MemberHeldOwner
from core.array_metadata import ArrayMetadata
from bindings.family_common_unpack import family_repr
from bindings.mani_decomp_native_door import _mani_metric, _mani_truth, _mani_eq, _mani_int, _mani_float, _mani_seed
from bindings.mani_decomp_native_door import _mani_f32
from core.xdecomp_member import XDECOMP_ISO_RECON, XDECOMP_DEVICE_RELEASE, XDECOMP_MANI_EXPORT_DEVICE
from core.xdecomp_member import XDECOMP_LDA_CALL_WORDS, XDECOMP_LDA_PARTIAL_WORDS, XDECOMP_LDA_PERPLEXITY
from core.mani_decomp_run import MDS_INIT_CLASSICAL, MDS_INIT_RANDOM, MDS_INIT_ARRAY, MdsPlan
from bindings.admitted_family_door import admit_family_meta
from bindings.array_metadata_pyapi_door import ArrayPin
from bindings.mani_keys_unpack import mani_keys
from bindings.manifold_settings_native_door import mani_field
from bindings.mani_kit_door import mk_image, mk_fitted, mk_keep, mk_seed_word
from core.mani_kit_run import MRun, MImage, OP_DIV, OP_SQRT
from bindings.family_common_pack import family_array
from bindings.metrics_native_support_door import metric_warn
from bindings.estimator_binding_pyapi_door import estimator_binding_routed
from bindings.lda_native_door import _batch_size as lda_batch_size, _init_fields as lda_init_fields, lda_keys
from bindings.mcd_keys_unpack import (
    mcd_keys, MCD_OPN_GET_PRECISION, MCD_OPN_SCORE, MCD_OPN_MAHALANOBIS, MCD_OPN_SCORE_SAMPLES,
    MCD_OPN_DECISION_FUNCTION, MCD_OPN_PREDICT,
)
from core.mcd_run import (
    mcd_check_samples, mcd_support_size, MCD_FRACTION_NONE, MCD_FRACTION_FLOAT, MCD_FRACTION_OTHER,
)
from bindings.classical_arrays_door import classical_wrap_array, classical_wrap_layout
from bindings.native_array_storage_door import native_array_unfilled
from core.native_array_layout import NativeArrayLayout
from bindings.array_layout_boundary_unpack import native_shape_unpack
from core.xdecomp_member import XDECOMP_MCD_SUPPORT_GIVEN, XDECOMP_MCD_MAHALANOBIS
from core.member_abi import MEMBER_OP_PREDICT, MEMBER_OP_DECISION, MEMBER_I32
from core.decomp_native_impl import decomp_f32_to_u8
from bindings.dict_learning_native_unpack import (
    _check_algos as dl_check_algos, _algo_index as dl_algo_index, _fit_index as dl_fit_index,
    _dict_words as dl_dict_words, _coder_dictionary as dl_coder_dictionary, _is_str as dl_is_str,
    DL_CALLBACK_WORDS, _check_fitted as dl_check_fitted, _is_a as dl_is_a, _coder_check as dl_coder_check,
)
from bindings.p3nc_fitted_freeze_unpack import fitted_owns_store_any, fitted_is_freezable_any
from bindings.dict_keys_unpack import dict_keys
from core.dict_learning_run import dl_fit_components, dl_fit_split, dl_coder_check_width
from bindings.py_lists import py_list_f64
from bindings.decomp_inputs_unpack import decomp_input
from bindings.family_common_unpack import family_str
from core.cluster_member_words import member_words_append_text
from bindings.native_loaded_module_door import native_loaded_module
from bindings.decomp_kit_native_door import (
    decomp_entries_routed, decomp_entries_ref, decomp_resident_binding,
    decomp_kit_unpack, decomp_seed as kit_seed, decomp_seed_word, XD_SPARSE_ALGOS, _repr as kit_repr,
    decomp_mode as kit_mode, decomp_shape as kit_shape, decomp_resident_freeze,
)
# `kit_input`: the kit doors' `_M.from_input` (MinCovDet / EllipticEnvelope, the dictionary learners, the sparse
# PCAs, SparseCoder): the old doors' X / code / dictionary / start-matrix admission and its words ("X: input must
# be finite; NaN/inf are unsupported", "mojolearn: X must be 2-D ..."), not bindings/decomp_inputs_unpack's
from bindings.decomp_kit_native_door import decomp_input as kit_input
# AlternatingLeastSquares's public door (audit lane A5, wave 5 second run): the old door's own reads and helpers
from bindings.decomp_kit_native_door import decomp_int as kit_int, decomp_float as kit_float
from bindings.decomp_scalar_compare_unpack import decomp_equal_admitted
from bindings.als_keys_unpack import als_keys
from core.als_run import als_fit_check_cg, als_count_refused
from bindings.py_attr import py_attr
from bindings.umap_graph_pack import umap_store_address
from core.member_abi import MEMBER_I64
from core.xdecomp_member import XDECOMP_KIND_ALS, XDECOMP_ALS_PARAM_COUNT, XDECOMP_ALS_QUERY_WORDS
from bindings.decomp_owner_common_unpack import (
    decomp_eq, decomp_int, decomp_float, decomp_seed, decomp_repr, decomp_f32, decomp_le,
)
from bindings.py_cpython_table import cpython_table
from bindings.jl_scalar_pyapi_unpack import jl_scalar_word, jl_type_word, jl_type_words
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_F64,
)
from std.python._cpython import GILReleased
from core.member_abi import (
    member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_X_UNTESTED,
    MEMBER_X_FROM_SPARSE, MEMBER_DERIVED, MEMBER_OP_SCORE, MEMBER_OP_SCORE_SAMPLES, MEMBER_X_FINITE,
)
from core.member_abi import MEMBER_STATE_UNTESTED, MEMBER_HOME_DEVICE
from core.member_families import MEMBER_FAMILY_XDECOMP
from bindings.admitted_input_run import admitted_finite_entry_refuse
from bindings.decomp_inputs_unpack import decomp_admit
from bindings.host_sparse_native_door import host_sparse_format
from bindings.py_balanced import py_fields, py_type
from bindings.decomp_owner_common_unpack import decomp_attr
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view, member_held_object_extra, member_held_refit_view,
)
from bindings.member_view_array_pack import member_view_array, member_view_native_array
from bindings.decomp_owner_common_unpack import decomp_check
from x_decomp.decomp_owner_common_run import decomp_min_samples
from core.fit_loop_clock import FitLoop
from x_decomp.fa_native_run import fa_reads_x, fa_query_plan, FA_OUT_NONE, FA_OUT_MATRIX


def _ipca_mode_object(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    # The door's `_set_mode`: numeric_mode, else the process default object.
    var mode = py_get(fields, "numeric_mode")
    if mode is None:
        mode = context["backend_fields"]["_DEFAULT_MODE"]
    return mode


def _ipca_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    var mode = _ipca_mode_object(fields, context)
    var connection = ipca_route(model, mode, fields, context)
    var hit = decomp_route_hit(model, mode, context)
    var words = List[Float64](length=4, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_IPCA)
    var requested = fields["n_components"]
    words[1] = -1.0 if requested is None else Float64(ipca_int(requested, context))
    words[2] = 1.0 if decomp_truth(fields["whiten"], context) else 0.0
    var batch = fields["batch_size"]
    words[3] = -1.0 if batch is None else Float64(ipca_int(batch, context))
    var route = DeviceRoute(hit.route.device if hit.found else 0)
    route.mode = ipca_mode(connection)
    # The connection's PCA-style vendor code (1 cpu, 2 metal, 3 cuda, 4 hip).
    route.vendor = ipca_vendor(connection) - 1
    route.entry = EntryRef(ipca_driver(connection).entry, entry_ref_word(route.mode, route.vendor, IPCA_NATIVE_COUNT))
    route.flags = XDECOMP_ROUTE_RESIDENT if ipca_resident(connection) else 0
    owner.plan.route = route
    owner.plan.params = words^
    owner.pins = ipca_provider(connection)


def _nmf_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    # The door's data-independent checks, in its order (bindings/nmf_native_door.mojo
    # `nmf_fit_transform` / `_run`); the data-dependent ones the member raises at fit.
    var mode = _ipca_mode_object(fields, context)
    var connection = nmf_route(model, fields, mode, context, NMF_CAP_FIT, "x_decomp_nmf_fit")
    var hit = decomp_route_hit(model, mode, context)
    var options = nmf_validate(fields, context)
    var words = List[Float64](length=12, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_NMF)
    var init_value = fields["init"]
    decomp_scalar_admit(init_value, context)
    if decomp_name(init_value, "custom"):
        raise Error("ValueError: mojolearn NMF: init='custom' takes W and H at fit; it does not run as a member")
    var requested = fields["n_components"]
    decomp_scalar_admit(requested, context)
    words[1] = -1.0 if (requested is None or decomp_name(requested, "auto")) else Float64(nmf_int(requested, context))
    var code = -1
    if nmf_truth(init_value, context):
        if decomp_name(init_value, "random"):
            code = NMF_INIT_RANDOM
        elif decomp_name(init_value, "nndsvd"):
            code = NMF_INIT_NNDSVD
        elif decomp_name(init_value, "nndsvda"):
            code = NMF_INIT_NNDSVDA
        elif decomp_name(init_value, "nndsvdar"):
            code = NMF_INIT_NNDSVDAR
        else:
            raise Error("init=" + decomp_scalar_repr(init_value, context)
                        + " is not supported here (random, nndsvd, nndsvda, nndsvdar)")
    words[2] = Float64(code)
    words[3] = Float64(options.solver)
    words[4] = options.beta
    # The door's `_regs` words (scaled by rows at each call in RUN).
    var alpha_h = fields["alpha_H"]
    var a_w = nmf_float(fields["alpha_W"], context)
    decomp_scalar_admit(alpha_h, context)
    var a_h = a_w if decomp_name(alpha_h, "same") else nmf_float(alpha_h, context)
    var l1 = nmf_float(fields["l1_ratio"], context)
    words[5] = Float64(nmf_int(fields["max_iter"], context))
    words[10] = 1.0 if nmf_truth(fields["shuffle"], context) else 0.0
    words[6] = nmf_float(fields["tol"], context)
    words[7] = a_w
    words[8] = a_h
    words[9] = l1
    words[11] = Float64(nmf_seed(fields["random_state"]))
    owner.plan.route = _nmf_member_route(connection, hit.route.device if hit.found else 0)
    owner.plan.params = words^
    owner.pins = NMF_PROVIDER_PINS.get_or_create_ptr()[].providers[connection]


def _nmf_member_route(connection: Int, device: Int) raises -> DeviceRoute:
    """The member route of an NMF connection (the door's `_nmf_route` index): its image's entry, mode and
    vendor, and XDECOMP_ROUTE_NMF_INVERSE when the entry exports the inverse. Built once per route."""
    var route = DeviceRoute(device)
    route.mode = nmf_mode(connection)
    route.vendor = nmf_vendor(connection) - 1
    route.entry = EntryRef(nmf_driver(connection).entry, entry_ref_word(route.mode, route.vendor, NMF_NATIVE_COUNT))
    route.flags = XDECOMP_ROUTE_NMF_INVERSE if (nmf_capabilities(connection) & NMF_CAP_INVERSE) != 0 else 0
    return route


def _rp_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    mut owner: MemberOwner) raises:
    # bindings/rp_native_door.mojo `rp_fit` (deleted, wave 4; the public door is now `rp_public_fit`
    # below): the estimator's entries through its resolver (`decomp_entries_routed`: a hit is one record
    # read), the data-independent checks in the door's words; the target dimension of 'auto' and the
    # density of 'auto' need X's shape: RUN computes them.
    _ = _table_route(model, fields, context, owner)
    owner.plan.params = _rp_words(fields, kind, context, True)


def _rp_words(fields: PythonObject, kind: Int, context: PythonObject, check_density: Bool) raises -> List[Float64]:
    """The six NEW words of a random projection (core/xdecomp_member.mojo). `check_density` False (the
    public fit): a given density is read (`float(density)`, the door's conversion) but its range is
    refused by the member's fit, after the 'auto' target dimension's refusals, the old door's order."""
    var words = List[Float64](length=6, fill=0.0)
    words[0] = Float64(kind)
    var requested = fields["n_components"]
    if decomp_eq(requested, PythonObject("auto")):
        words[1] = -1.0
        # johnson_lindenstrauss_min_dim's own admission of eps (its refusals).
        var eps = fields["eps"]
        words[2] = jl_scalar_word(eps._obj_ptr, jl_type_word(eps._obj_ptr), True, context._obj_ptr,
            cpython_table(), jl_type_words())
        _ = eps
    else:
        var count = decomp_int(requested)
        if count <= 0:
            raise Error("n_components must be greater than 0, got " + String(count))
        words[1] = Float64(count)
    if kind == XDECOMP_KIND_SRP:
        var given = fields["density"]
        if decomp_eq(given, PythonObject("auto")):
            words[3] = -1.0
        else:
            var density = decomp_float(given)
            if check_density and not (density > 0 and density <= 1):
                raise Error("Expected density in range ]0, 1], got: " + decomp_repr(PythonObject(density)))
            words[3] = density
    words[4] = 1.0 if Bool(py=fields["compute_inverse_components"]) else 0.0
    words[5] = Float64(decomp_seed(fields["random_state"]))
    return words^


def _table_route(model: PythonObject, fields: PythonObject, context: PythonObject,
    mut owner: MemberOwner) raises -> PythonObject:
    """The x_decomp operations table of the estimator's image, through its
    resolver (`decomp_entries_routed`: a hit is one record read), as the
    random projection, FastICA and FactorAnalysis doors resolve it:
    `owner.plan.route` (mode and vendor from the entries' native key, bit
    XDECOMP_ROUTE_POOL on a GPU binding) and `owner.pins` = the entries."""
    var mode = _ipca_mode_object(fields, context)
    var entries = decomp_entries_routed(model, fields, mode, context)
    _table_route_of(model, entries, mode, context, owner, True)
    return entries


def _table_route_of(model: PythonObject, entries: PythonObject, mode: PythonObject, context: PythonObject,
    mut owner: MemberOwner, store: Bool) raises:
    """`_table_route` over entries already resolved with `mode`. `store`
    False (a public door, which never passes a scope): no member store in
    the route, as the old door had none."""
    var hit = decomp_route_hit(model, mode, context)
    var entry = decomp_entries_ref(entries)
    var key = entries["x_decomp_native_key"]
    var route = DeviceRoute(hit.route.device if hit.found else 0)
    route.mode = Int(py=key[0])
    route.vendor = Int(py=key[1])
    route.entry = entry
    route.flags = XDECOMP_ROUTE_POOL if decomp_resident_binding(entries) else 0
    if store and (route.flags & XDECOMP_ROUTE_POOL) != 0:
        _store_route(entries, route)
    owner.plan.route = route
    owner.pins = entries


def _store_route(entries: PythonObject, mut route: DeviceRoute) raises:
    """The GPU image's device pool as a scope transport (x_decomp/member_store.mojo `x_decomp_store_v1`, lane
    vdf-scope-neural3) into `route.fifth` with SEQ_ROUTE_STORE: the member then keeps a scoped X in the pool
    (`arena_scope_store_put`) and takes each fold's rows there (core/seq_member_rows.mojo `member_rows_open`,
    prefix "x_decomp"). `route.second` stays the LLE helper image's. An image that exports no store (an older
    build) keeps the route as it was: its kinds answer no row index. The connection is held by the process
    record of `neural_descriptor_connect_factory_once`, so no member pin is needed for it."""
    var binding = py_get(entries, "x_decomp_module")
    if binding is None:
        return
    var factory = neural_descriptor_entry(binding, "x_decomp_store_v1", False)
    if factory is None:
        return
    var provider = neural_descriptor_connect_factory_once(factory, String(XP_TRANSPORT_ABI), XP_OP_COUNT)
    var entry = provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry
    route.fifth = EntryRef(entry, entry_ref_word(route.mode, route.vendor, XP_OP_COUNT))
    route.has_fifth = True
    route.flags |= SEQ_ROUTE_STORE


def _ica_whiten_code(whiten: PythonObject) raises -> Int:
    # False -> 0, 'unit-variance' -> 1, 'arbitrary-variance' -> 2, by the
    # shell's `in` / `==` / truthiness tests (moved from the deleted old door
    # bindings/ica_native_unpack.mojo `_whiten_code`, wave 4b).
    var allowed = Python.tuple(False, "unit-variance", "arbitrary-variance")
    if not Bool(py=py_call(native_loaded_module("operator").contains, allowed, whiten)):
        raise Error("whiten=" + decomp_repr(whiten) + " is not supported")
    if not Bool(py=whiten):
        return 0
    return 1 if decomp_eq(whiten, PythonObject("unit-variance")) else 2


def _ica_admit(model: PythonObject, fields: PythonObject, context: PythonObject,
    mut owner: MemberOwner) raises -> Bool:
    # The old door's (`ica_fit`, deleted wave 4b; now `ica_public_fit`)
    # data-independent checks in its words; nc = min(n_components, rows,
    # features) in RUN. A given w_init (lane mf-nbr6) is admitted as the door
    # admits it (`decomp_input`), pinned with the plan.
    var entries = _table_route(model, fields, context, owner)
    var start = PythonObject(None)
    owner.plan.params = _ica_words(fields, context, start)
    if start is not None:
        owner.pins = Python.tuple(entries, start)
    return True


def _ica_words(fields: PythonObject, context: PythonObject, mut start: PythonObject) raises -> List[Float64]:
    """FastICA's twelve NEW words, read with the old door's checks in its order (algorithm, whiten,
    n_components, fun / alpha, then w_init or the seed, then max_iter and tol). A given w_init is admitted
    here (`decomp_input`) into `start` (the caller keeps it alive through the fit), words [9 .. 11] (address,
    rows, columns); its (nc, nc) shape is checked at fit in the door's words."""
    var operator = native_loaded_module("operator")
    var algorithm = fields["algorithm"]
    if not Bool(py=py_call(operator.contains, Python.tuple("parallel", "deflation"), algorithm)):
        raise Error("algorithm must be 'parallel' or 'deflation'")
    var code = _ica_whiten_code(fields["whiten"])
    var words = List[Float64](length=XDECOMP_ICA_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_ICA)
    var requested = fields["n_components"]
    words[1] = Float64(decomp_int(requested)) if (code != 0 and requested is not None) else -1.0
    words[2] = Float64(code)
    words[3] = 0.0 if decomp_eq(algorithm, PythonObject("parallel")) else 1.0
    var alpha = PythonObject(1.0)
    var fun = fields["fun"]
    if decomp_eq(fun, PythonObject("logcosh")):
        var fun_args = fields["fun_args"]
        var options = fun_args if Bool(py=fun_args) else Python.dict()
        alpha = py_call(options.get, "alpha", 1.0)
        if not (decomp_le(PythonObject(1), alpha) and decomp_le(alpha, PythonObject(2))):
            raise Error("alpha must be in [1,2]")
        words[4] = 0.0
    elif decomp_eq(fun, PythonObject("exp")):
        words[4] = 1.0
    elif decomp_eq(fun, PythonObject("cube")):
        words[4] = 2.0
    else:
        raise Error("fun must be 'logcosh', 'exp' or 'cube' (a callable is not carried)")
    words[5] = decomp_float(alpha)
    var given = py_get(fields, "w_init")
    if given is None:
        words[8] = Float64(decomp_seed(fields["random_state"]))
    else:
        # The door reads no seed with a given w_init (word [8] stays 0).
        start = decomp_input(given, "FastICA", context)
        words[9] = Float64(Int(py=classical_address(start)))
        words[10] = Float64(Int(py=start.shape[0]))
        words[11] = Float64(Int(py=start.shape[1]))
    words[6] = Float64(decomp_int(fields["max_iter"]))
    words[7] = decomp_float(fields["tol"])
    return words^


def xdecomp_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator."""
    if kind == XDECOMP_KIND_IPCA:
        _ipca_admit(model, fields, context, owner)
        return True
    if kind == XDECOMP_KIND_NMF:
        _nmf_admit(model, fields, context, owner)
        return True
    if kind == XDECOMP_KIND_GRP or kind == XDECOMP_KIND_SRP:
        _rp_admit(model, fields, kind, context, owner)
        return True
    if kind == XDECOMP_KIND_ICA:
        return _ica_admit(model, fields, context, owner)
    if kind == XDECOMP_KIND_FA:
        _fa_admit(model, fields, context, owner)
        return True
    if kind == XDECOMP_KIND_DL or kind == XDECOMP_KIND_MBDL:
        return _dl_admit(model, fields, kind, context, owner)
    if kind == XDECOMP_KIND_CODER:
        _coder_admit(model, fields, context, owner)
        return True
    if kind == XDECOMP_KIND_SPCA or kind == XDECOMP_KIND_MBSPCA:
        return _spca_admit(model, fields, kind, context, owner)
    if kind == XDECOMP_KIND_ENVELOPE:
        _mcd_admit(model, fields, context, owner)
        return True
    if kind == XDECOMP_KIND_LDA:
        _lda_admit(model, fields, context, owner)
        return True
    if kind == XDECOMP_KIND_ISOMAP:
        return _iso_admit(model, fields, context, owner)
    if kind == XDECOMP_KIND_LLE:
        return _lle_admit(model, fields, context, owner)
    if kind == XDECOMP_KIND_MDS:
        return _mds_admit(model, fields, context, owner)
    raise Error("ValueError: mojolearn: XDecomp member kind " + String(kind) + " is not published")


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


comptime _IpcaKeysPtr = UnsafePointer[IpcaKeys, MutUntrackedOrigin]


def ipca_int(value: PythonObject, context: PythonObject) raises -> Int:
    """The old door's `_int` (bindings/ipca_native_door.mojo): the scalar admitted, then `int(value)`."""
    decomp_scalar_admit(value, context)
    return Int(py=py_call(builtin_types()[].t_int, value))


def ipca_f32(rows: Int, cols: Int, context: PythonObject, nk: _IpcaKeysPtr, vector: Bool = False) raises -> PythonObject:
    """The old door's `_f32`: a new float32 output of the estimator's array type."""
    return classical_typed_native(ipca_output_shape(rows, cols, vector), "<f4", py_item(context, nk[].k_output_context))


def _array(view: MemberMatrix, matrix: Bool, context: PythonObject) raises -> PythonObject:
    # The door's `_f32`: the same native array type its transform and save read.
    # One keys-slot fetch per array (was a str build of "output_context" per array).
    var array = ipca_f32(view.rows if matrix else view.cols, view.cols if matrix else 0, context, ipca_keys(), not matrix)
    var count = view.rows * view.cols
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(array))), src=f32_ptr(view.data), count=count)
    return array


def xdecomp_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (bindings/ipca_native_door.mojo
    `ipca_fit` / `_finish_fit` / `_publish`: the same names and array types)."""
    if plan.kind == XDECOMP_KIND_NMF:
        _nmf_pack(model, fields, context, plan, state)
        return
    if plan.kind == XDECOMP_KIND_GRP or plan.kind == XDECOMP_KIND_SRP:
        _rp_pack(model, fields, context, plan, state)
        return
    if plan.kind == XDECOMP_KIND_ICA:
        _ica_pack(fields, context, plan, state)
        return
    if plan.kind == XDECOMP_KIND_FA:
        _fa_pack(fields, context, plan, state)
        return
    if plan.kind >= XDECOMP_KIND_DL and plan.kind <= XDECOMP_KIND_MBSPCA:
        _kit_pack(fields, context, plan, state)
        return
    if plan.kind == XDECOMP_KIND_ENVELOPE:
        _mcd_pack(fields, context, plan, state)
        return
    if plan.kind == XDECOMP_KIND_LDA:
        _lda_pack(fields, context, plan, state)
        return
    if plan.kind == XDECOMP_KIND_ISOMAP:
        _iso_pack(model, fields, context, plan, state)
        return
    if plan.kind == XDECOMP_KIND_LLE:
        _lle_pack(model, fields, context, plan, state)
        return
    if plan.kind == XDECOMP_KIND_MDS:
        _mds_pack(model, fields, context, plan, state)
        return
    if plan.kind != XDECOMP_KIND_IPCA:
        raise Error("ValueError: mojolearn: XDecomp member kind " + String(plan.kind) + " is not published")
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var count = Int(scalars[0])
    var features = Int(scalars[1])
    var seen = Int(scalars[2])
    var noise = scalars[3]
    var batch = Int(scalars[4])
    var components = _array(_export(plan, call, XDECOMP_BLOCK_COMPONENTS), True, context)
    var singular = _array(_export(plan, call, XDECOMP_BLOCK_SINGULAR), False, context)
    var mean = _array(_export(plan, call, XDECOMP_BLOCK_MEAN), False, context)
    var variance = _array(_export(plan, call, XDECOMP_BLOCK_VAR), False, context)
    var explained = _array(_export(plan, call, XDECOMP_BLOCK_VARIANCE), False, context)
    var ratio = _array(_export(plan, call, XDECOMP_BLOCK_RATIO), False, context)
    py_setitem(fields, "numeric_mode_", _ipca_mode_object(fields, context))
    py_setitem(fields, "batch_size_", PythonObject(batch))
    py_setitem(fields, "n_samples_seen_", PythonObject(seen))
    py_setitem(fields, "n_components_", PythonObject(count))
    py_setitem(fields, "n_features_in_", PythonObject(features))
    py_setitem(fields, "components_", components)
    py_setitem(fields, "singular_values_", singular)
    py_setitem(fields, "mean_", mean)
    py_setitem(fields, "var_", variance)
    py_setitem(fields, "explained_variance_", explained)
    py_setitem(fields, "explained_variance_ratio_", ratio)
    py_setitem(fields, "noise_variance_", PythonObject(noise))


def _nmf_pack(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int) raises:
    # bindings/nmf_native_door.mojo `nmf_fit_transform`: numeric_mode_, then
    # components_, n_components_, n_iter_, n_features_in_, reconstruction_err_.
    decomp_set_mode(fields, context)
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var count = Int(scalars[0])
    var features = Int(scalars[1])
    var iterations = Int(scalars[2])
    var residual = scalars[3]
    var view = _export(plan, call, XDECOMP_BLOCK_COMPONENTS)
    var shape = List[Int](length=1, fill=count)
    shape.append(features)
    var h = classical_typed_native(shape, "<f4", context["output_context"])
    if count * features > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(h))), src=f32_ptr(view.data), count=count * features)
    py_setitem(fields, "components_", h)
    py_setitem(fields, "n_components_", PythonObject(count))
    py_setitem(fields, "n_iter_", PythonObject(iterations))
    py_setitem(fields, "n_features_in_", PythonObject(features))
    py_setitem(fields, "reconstruction_err_", PythonObject(residual))


def _import(plan: MemberPlan, mut call: MemberCall, fields: PythonObject, name: String, ndim: Int, block: Int,
    context: PythonObject) raises:
    var source = py_get(fields, name)
    if source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var words = admit_f32(source, ndim, name, context)
    call.block = block
    call.x = MemberMatrix(words.address, 1, words.rows * (words.cols if ndim == 2 else 1))
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = words


# A public hold miss (after unpickle, load, clone or an assigned field) imports each field as the caller's OLD door
# read it, and a field that door never read with `_xd_import_unread`, whose verdict says what came in:
comptime _UNREAD_SCANNED = 0  # the field's own words, finite (what a caller that reads it would have admitted)
comptime _UNREAD_OWN = 1  # the field's own words, not all finite (NaN / inf): imported as they are, unscanned
comptime _UNREAD_STAND_IN = 2  # not admitted as `size` float32 words: zero words stand in; the field is left as it was


def _xd_import_words(plan: MemberPlan, mut call: MemberCall, block: Int, address: Int, size: Int) raises:
    call.block = block
    call.x = MemberMatrix(address, 1, size)
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)


def _xd_import_unread(plan: MemberPlan, mut call: MemberCall, fields: PythonObject, name: String, block: Int,
    size: Int, context: PythonObject) raises -> Int:
    """A fitted vector the caller's old door never read: never refused (no value of it could change that call).
    Its own `size` float32 words when they admit (first with the finite test, then without: a NaN
    explained_variance_ratio_ of a zero-variance fit imports as it is), else `size` zero words stand in. Returns
    the verdict (`_UNREAD_*`). Once per miss; a failed admission is caught here only."""
    var source = py_get(fields, name)
    var verdict = _UNREAD_STAND_IN
    var words = PythonObject(None)
    if source is not None and size > 0:
        try:
            var scanned = admit_f32(source, 1, name, context)
            if scanned.rows == size:
                words = scanned.array
                verdict = _UNREAD_SCANNED
        except:
            verdict = _UNREAD_STAND_IN
        if verdict == _UNREAD_STAND_IN:
            try:
                var own = admit_f32(source, 1, name, context, finite=False)
                if own.rows == size:
                    words = own.array
                    verdict = _UNREAD_OWN
            except:
                verdict = _UNREAD_STAND_IN
    if verdict == _UNREAD_STAND_IN:
        var zeros = List[Float32](length=size + 1, fill=0.0)
        _xd_import_words(plan, call, block, Int(zeros.unsafe_ptr()), size)
        _ = len(zeros)
        return verdict
    _xd_import_words(plan, call, block, Int(py=classical_address(words)), size)
    _ = words
    return verdict


def _xd_import_unread_matrix(plan: MemberPlan, mut call: MemberCall, fields: PythonObject, name: String, block: Int,
    rows: Int, cols: Int, context: PythonObject) raises -> Int:
    """`_xd_import_unread` for a fitted matrix of `rows` x `cols`: never refused; its own words when they admit as
    that shape (with the finite test, then without), else zero words stand in. Returns the verdict."""
    var source = py_get(fields, name)
    var verdict = _UNREAD_STAND_IN
    var words = PythonObject(None)
    var size = rows * cols
    if source is not None and size > 0:
        try:
            var scanned = admit_f32(source, 2, name, context)
            if scanned.rows == rows and scanned.cols == cols:
                words = scanned.array
                verdict = _UNREAD_SCANNED
        except:
            verdict = _UNREAD_STAND_IN
        if verdict == _UNREAD_STAND_IN:
            try:
                var own = admit_f32(source, 2, name, context, finite=False)
                if own.rows == rows and own.cols == cols:
                    words = own.array
                    verdict = _UNREAD_OWN
            except:
                verdict = _UNREAD_STAND_IN
    if verdict == _UNREAD_STAND_IN:
        var zeros = List[Float32](length=size + 1, fill=0.0)
        _xd_import_words(plan, call, block, Int(zeros.unsafe_ptr()), size)
        _ = len(zeros)
        return verdict
    _xd_import_words(plan, call, block, Int(py=classical_address(words)), size)
    _ = words
    return verdict


def _xd_lenient_float(value: PythonObject) raises -> Float64:
    """A fitted scalar no query reads: its float, 0.0 when absent or not a number (public misses only)."""
    if value is None:
        return 0.0
    try:
        return Float64(py=value)
    except:
        return 0.0


def xdecomp_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    if plan.kind == XDECOMP_KIND_NMF:
        return _nmf_state(fields, context, plan)
    if plan.kind == XDECOMP_KIND_GRP or plan.kind == XDECOMP_KIND_SRP:
        return _rp_state(fields, context, plan)
    if plan.kind == XDECOMP_KIND_ICA:
        return _ica_state(fields, context, plan)
    if plan.kind == XDECOMP_KIND_FA:
        return _fa_state(fields, context, plan)
    if plan.kind >= XDECOMP_KIND_DL and plan.kind <= XDECOMP_KIND_MBSPCA:
        return _kit_state(fields, context, plan)
    if plan.kind == XDECOMP_KIND_ENVELOPE:
        return _mcd_state(fields, context, plan, False)
    if plan.kind == XDECOMP_KIND_LDA:
        return _lda_state(fields, context, plan)
    if plan.kind == XDECOMP_KIND_ISOMAP:
        return _iso_state(fields, context, plan)
    if plan.kind == XDECOMP_KIND_LLE:
        return _lle_state(fields, context, plan)
    if plan.kind == XDECOMP_KIND_MDS:
        return _mds_state(fields, context, plan)
    if plan.kind != XDECOMP_KIND_IPCA:
        raise Error("ValueError: mojolearn: XDecomp member kind " + String(plan.kind) + " is not published")
    return _ipca_state(fields, context, plan)


def _ipca_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    # IMPORT an IncrementalPCA's six fitted arrays and five scalars from its fields.
    var count = py_get(fields, "n_components_")
    var features = py_get(fields, "n_features_in_")
    var seen = py_get(fields, "n_samples_seen_")
    var noise = py_get(fields, "noise_variance_")
    var batch = py_get(fields, "batch_size_")
    if count is None or features is None or py_get(fields, "components_") is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var scalars: List[Float64] = [Float64(ipca_int(count, context)), Float64(ipca_int(features, context)),
        Float64(ipca_int(seen, context)) if seen is not None else 0.0,
        Float64(py=noise) if noise is not None else 0.0,
        Float64(ipca_int(batch, context)) if batch is not None else 0.0]
    var call = member_new(plan)
    try:
        _import(plan, call, fields, "components_", 2, XDECOMP_BLOCK_COMPONENTS, context)
        _import(plan, call, fields, "singular_values_", 1, XDECOMP_BLOCK_SINGULAR, context)
        _import(plan, call, fields, "mean_", 1, XDECOMP_BLOCK_MEAN, context)
        _import(plan, call, fields, "var_", 1, XDECOMP_BLOCK_VAR, context)
        _import(plan, call, fields, "explained_variance_", 1, XDECOMP_BLOCK_VARIANCE, context)
        _import(plan, call, fields, "explained_variance_ratio_", 1, XDECOMP_BLOCK_RATIO, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# The two callers of the IncrementalPCA public hold (`_ipca_hold`'s `reads`): what each one's old door read.
comptime _IPCA_READS_QUERY = 1  # transform / inverse_transform: components_, n_features_in_, mean_, explained_variance_
comptime _IPCA_READS_PARTIAL = 2  # partial_fit's previous state: components_, singular_values_, mean_, var_


def _ipca_read(plan: MemberPlan, mut call: MemberCall, model: PythonObject, fields: PythonObject, key: PythonObject,
    name: String, ndim: Int, block: Int, context: PythonObject) raises -> AdmittedX:
    """One field the caller's old door read, as it read it (f2ed0dbf1e bindings/ipca_native_door.mojo `_attr`
    then admit_f32 with its finite test: `_project` :280-288, `ipca_partial_fit` :242-248)."""
    var words = admit_f32(_ipca_attr(model, fields, key), ndim, name, context)
    _xd_import_words(plan, call, block, words.address, words.rows * words.cols)
    return words^


def _ipca_state_read(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, reads: Int,
    mut verdicts: List[Int]) raises -> Int:
    """IMPORT on a public hold miss: what the `reads` caller's old door read, read as it read it, in its order;
    the other fields by `_xd_import_unread` (verdicts per block in `verdicts`, index = block - components) and the
    scalars no caller reads leniently. The count and width are components_'s shape (the old doors' `rows` /
    `cols`), the query's width n_features_in_ (its old feature check's word). META (`_ipca_state`) unchanged."""
    var nk = ipca_keys()
    verdicts = List[Int](length=6, fill=_UNREAD_SCANNED)
    var scalars = List[Float64]()
    var call = member_new(plan)
    try:
        var components = _ipca_read(plan, call, model, fields, nk[].k_components_, "components_", 2,
                                    XDECOMP_BLOCK_COMPONENTS, context)
        var count = components.rows
        var features = components.cols
        _ = components^
        if reads == _IPCA_READS_QUERY:
            features = ipca_int(_ipca_attr(model, fields, nk[].k_n_features_in_), context)
            verdicts[1] = _xd_import_unread(plan, call, fields, "singular_values_", XDECOMP_BLOCK_SINGULAR, count,
                                            context)
            _ = _ipca_read(plan, call, model, fields, nk[].k_mean_, "mean_", 1, XDECOMP_BLOCK_MEAN, context)
            verdicts[3] = _xd_import_unread(plan, call, fields, "var_", XDECOMP_BLOCK_VAR, features, context)
            _ = _ipca_read(plan, call, model, fields, nk[].k_explained_variance_, "explained_variance_", 1,
                           XDECOMP_BLOCK_VARIANCE, context)
        else:
            _ = _ipca_read(plan, call, model, fields, nk[].k_singular_values_, "singular_values_", 1,
                           XDECOMP_BLOCK_SINGULAR, context)
            _ = _ipca_read(plan, call, model, fields, nk[].k_mean_, "mean_", 1, XDECOMP_BLOCK_MEAN, context)
            _ = _ipca_read(plan, call, model, fields, nk[].k_var_, "var_", 1, XDECOMP_BLOCK_VAR, context)
            verdicts[4] = _xd_import_unread(plan, call, fields, "explained_variance_", XDECOMP_BLOCK_VARIANCE, count,
                                            context)
        verdicts[5] = _xd_import_unread(plan, call, fields, "explained_variance_ratio_", XDECOMP_BLOCK_RATIO, count,
                                        context)
        # n_samples_seen_ (partial_fit converted it before), noise_variance_, batch_size_: read by no query
        var seen = Float64(0.0)
        var batch = Float64(0.0)
        var seen_value = py_get(fields, "n_samples_seen_")
        var batch_value = py_get(fields, "batch_size_")
        try:
            seen = Float64(ipca_int(seen_value, context)) if seen_value is not None else 0.0
        except:
            seen = 0.0
        try:
            batch = Float64(ipca_int(batch_value, context)) if batch_value is not None else 0.0
        except:
            batch = 0.0
        scalars = [Float64(count), Float64(features), seen, _xd_lenient_float(py_get(fields, "noise_variance_")),
            batch]
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


def _nmf_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, query: Bool = False) raises -> Int:
    # The old door took the component count and width from components_'s shape (h.rows / h.cols of its admitted
    # components_), never from n_components_ / n_features_in_: a model carrying components_ alone (loaded, cloned,
    # user-assigned) was accepted. Kept the same: the shape decides, so the view is always components_'s own shape.
    # Import path only (a hold hit never gets here); transform still checks X against n_features_in_ in its door.
    var components = py_get(fields, "components_")
    if components is None and not query:
        raise Error("NotFittedError: this member is not fitted yet")
    var iterations = py_get(fields, "n_iter_")
    var residual = py_get(fields, "reconstruction_err_")
    var call = member_new(plan)
    var scalars = List[Float64]()
    try:
        if query:
            # the public hold's miss (`query`), as the old transform / inverse_transform read the state
            # (f2ed0dbf1e bindings/nmf_native_door.mojo :266, :280): components_ alone, admit_f32 2-D with its finite
            # test (presence was the caller's decomp_check), its admitted rows / cols the count and width.
            # n_iter_ / reconstruction_err_ are read by neither: a value that does not convert is 0.0 here, never
            # a refusal (the re-point publishes neither)
            var h = admit_f32(py_item(fields, "components_"), 2, "components_", context)
            _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS, h.address, h.rows * h.cols)
            var iterations_word = Float64(0.0)
            try:
                iterations_word = Float64(nmf_int(iterations, context)) if iterations is not None else 0.0
            except:
                iterations_word = 0.0
            scalars = [Float64(h.rows), Float64(h.cols), iterations_word, _xd_lenient_float(residual)]
            _ = h^
        else:
            # components_ admitted first (2-D f32, the old door's refusal), then its shape is the count and width
            _import(plan, call, fields, "components_", 2, XDECOMP_BLOCK_COMPONENTS, context)
            scalars = [Float64(Int(py=components.shape[0])), Float64(Int(py=components.shape[1])),
                Float64(nmf_int(iterations, context)) if iterations is not None else 0.0,
                Float64(py=residual) if residual is not None else 0.0]
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


def _rp_matrix(view: MemberMatrix, context: PythonObject) raises -> PythonObject:
    # The door's `decomp_f32` array (the type its transform and save read).
    var array = decomp_f32(Python.tuple(view.rows, view.cols), context)
    var count = view.rows * view.cols
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(array))), src=f32_ptr(view.data), count=count)
    return array


def _rp_pack(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int) raises:
    # the old door's `rp_fit` (bindings/rp_native_door.mojo, deleted wave 4), in its order: numeric_mode_,
    # density_ (Sparse), n_components_, n_features_in_, the `components_` setter's fields,
    # inverse_components_ (with compute_inverse_components). The old door first dropped the model's door-side
    # resident record; nothing writes that record since the member states keep their own device copies (freed
    # with the state its held owner replaces), so the drop went (audit lane AMISC, wave 6).
    decomp_set_mode(fields, context)
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var count = Int(scalars[0])
    var features = Int(scalars[1])
    var density = scalars[2]
    var inverse = scalars[3] != 0.0
    var components = _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS), context)
    if plan.kind == XDECOMP_KIND_SRP:
        py_setitem(fields, "density_", PythonObject(density))
    py_setitem(fields, "n_components_", PythonObject(count))
    py_setitem(fields, "n_features_in_", PythonObject(features))
    if py_contains(fields, "_rp_lazy"):
        _ = py_call(fields.pop, "_rp_lazy")
    py_setitem(fields, "_rp_components", components)
    if inverse:
        py_setitem(fields, "inverse_components_", _rp_matrix(_export(plan, call, XDECOMP_BLOCK_RP_INVERSE), context))


def _rp_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    # The fitted fields the door's transform reads: `_rp_components` (what
    # the `components_` property holds), n_features_in_, inverse_components_.
    var count = py_get(fields, "n_components_")
    var features = py_get(fields, "n_features_in_")
    if count is None or features is None or py_get(fields, "_rp_components") is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var density = py_get(fields, "density_")
    var inverse = py_get(fields, "inverse_components_") is not None
    var scalars: List[Float64] = [Float64(decomp_int(count)), Float64(decomp_int(features)),
        Float64(py=density) if density is not None else 0.0, 1.0 if inverse else 0.0]
    var call = member_new(plan)
    try:
        _import(plan, call, fields, "_rp_components", 2, XDECOMP_BLOCK_COMPONENTS, context)
        if inverse:
            _import(plan, call, fields, "inverse_components_", 2, XDECOMP_BLOCK_RP_INVERSE, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# The two callers of the random projections' public hold (`_rp_hold`'s `reads`) and the import's stand-in bits.
comptime _RP_READS_TRANSFORM = 1  # the old transform read n_features_in_ and `_rp_components` (admit_x, finite)
comptime _RP_READS_INVERSE = 2  # the old inverse_transform read inverse_components_ (admit_x, finite) alone
comptime _RP_STOOD_COMPONENTS = 1
comptime _RP_STOOD_INVERSE = 2


def _rp_state_read(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, reads: Int,
    mut stood: Int, mut complete: Bool) raises -> Int:
    """IMPORT on a public hold miss (f2ed0dbf1e bindings/rp_native_door.mojo `rp_project` :150-175): what the
    `reads` caller's old door read, read as it read it (decomp_attr, decomp_int, admit_x with its finite test, its
    order), the count and width from that matrix's shape; the other matrix by `_xd_import_unread` (never refused;
    a stand-in sets its `_RP_STOOD_*` bit); density_ and n_components_ (read by no query) not required.
    `complete`: the other matrix came in with that caller's finite test (the state then serves both)."""
    stood = 0
    complete = True
    var count = 0
    var features = 0
    var density = _xd_lenient_float(py_get(fields, "density_"))
    var inverse_present = py_get(fields, "inverse_components_") is not None
    var call = member_new(plan)
    var scalars = List[Float64]()
    try:
        if reads == _RP_READS_INVERSE:
            var matrix = admit_x(py_item(fields, "inverse_components_"), 2, "inverse_components_", context)
            features = Int(py=matrix.shape[0])
            count = Int(py=matrix.shape[1])
            var verdict = _xd_import_unread_matrix(plan, call, fields, "_rp_components", XDECOMP_BLOCK_COMPONENTS,
                                                   count, features, context)
            if verdict == _UNREAD_STAND_IN:
                stood |= _RP_STOOD_COMPONENTS
            complete = verdict == _UNREAD_SCANNED
            _xd_import_words(plan, call, XDECOMP_BLOCK_RP_INVERSE, Int(py=classical_address(matrix)), features * count)
            _ = matrix
            inverse_present = True
        else:
            features = decomp_int(decomp_attr(model, fields, "n_features_in_"))
            var matrix = admit_x(py_get(fields, "_rp_components"), 2, "components_", context)
            count = Int(py=matrix.shape[0])
            _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS, Int(py=classical_address(matrix)),
                             count * Int(py=matrix.shape[1]))
            _ = matrix
            if inverse_present:
                var verdict = _xd_import_unread_matrix(plan, call, fields, "inverse_components_",
                                                       XDECOMP_BLOCK_RP_INVERSE, features, count, context)
                if verdict == _UNREAD_STAND_IN:
                    stood |= _RP_STOOD_INVERSE
                complete = verdict == _UNREAD_SCANNED
        scalars = [Float64(count), Float64(features), density, 1.0 if inverse_present else 0.0]
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


def _ica_pack(fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int) raises:
    # bindings/ica_native_unpack.mojo `ica_fit`, in its order: numeric_mode_,
    # n_iter_, whitening_ and mean_ (whitening), components_, mixing_,
    # `_whiten` (the parameter as given), n_features_in_.
    decomp_set_mode(fields, context)
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var features = Int(scalars[1])
    var iterations = Int(scalars[2])
    var whiten = scalars[3] != 0.0
    py_setitem(fields, "n_iter_", PythonObject(iterations))
    if whiten:
        py_setitem(fields, "whitening_", _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 2), context))
        var mean_view = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + 3)
        var mean = decomp_f32(Python.tuple(features), context)
        if features > 0:
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(mean))), src=f32_ptr(mean_view.data), count=features)
        py_setitem(fields, "mean_", mean)
    py_setitem(fields, "components_", _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS), context))
    py_setitem(fields, "mixing_", _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1), context))
    py_setitem(fields, "_whiten", fields["whiten"])
    py_setitem(fields, "n_features_in_", PythonObject(features))


def _ica_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    # What the door's transform reads: components_, mixing_, `_whiten`,
    # mean_ (whitening); whitening_ and n_iter_ when present.
    var features = py_get(fields, "n_features_in_")
    var components = py_get(fields, "components_")
    var whiten_value = py_get(fields, "_whiten")
    if features is None or components is None or py_get(fields, "mixing_") is None or whiten_value is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var whiten = Bool(py=whiten_value)
    var iterations = py_get(fields, "n_iter_")
    var scalars: List[Float64] = [Float64(Int(py=components.shape[0])), Float64(decomp_int(features)),
        Float64(decomp_int(iterations)) if iterations is not None else 0.0, 1.0 if whiten else 0.0,
        Float64(Int(py=components.shape[1]))]
    var call = member_new(plan)
    try:
        _import(plan, call, fields, "components_", 2, XDECOMP_BLOCK_COMPONENTS, context)
        _import(plan, call, fields, "mixing_", 2, XDECOMP_BLOCK_COMPONENTS + 1, context)
        if whiten:
            if py_get(fields, "whitening_") is not None:
                _import(plan, call, fields, "whitening_", 2, XDECOMP_BLOCK_COMPONENTS + 2, context)
            _import(plan, call, fields, "mean_", 1, XDECOMP_BLOCK_COMPONENTS + 3, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# FastICA's public hold callers (`_ica_hold`'s `reads`) and the import's stand-in bits.
comptime _ICA_READS_TRANSFORM = 1  # the old transform read components_, `_whiten`, mean_ (whitening)
comptime _ICA_READS_INVERSE = 2  # the old inverse_transform read mixing_, `_whiten`, mean_ (whitening)
comptime _ICA_STOOD_COMPONENTS = 1
comptime _ICA_STOOD_MIXING = 2
comptime _ICA_STOOD_WHITENING = 4


def _ica_state_read(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, reads: Int,
    mut stood: Int, mut complete: Bool) raises -> Int:
    """IMPORT on a public hold miss (f2ed0dbf1e bindings/ica_native_unpack.mojo `ica_project` :143-148): the
    `reads` caller's matrix (decomp_attr, admit_x with its finite test), `_whiten` (decomp_attr, its truth) and,
    whitening, mean_ (admit_x, finite), in that order; the other matrix and whitening_ (no query reads it) by
    `_xd_import_unread_matrix` (never refused; stand-in bits in `stood`); n_iter_ and n_features_in_ (read by no
    query) not required: the width is the matrix's. `complete`: the other matrix came in with its finite test."""
    stood = 0
    complete = True
    var inverse = reads == _ICA_READS_INVERSE
    var call = member_new(plan)
    var scalars = List[Float64]()
    try:
        var name = String("mixing_") if inverse else String("components_")
        var matrix = admit_x(decomp_attr(model, fields, name), 2, name, context)
        var nc = Int(py=matrix.shape[1]) if inverse else Int(py=matrix.shape[0])
        var cols = Int(py=matrix.shape[0]) if inverse else Int(py=matrix.shape[1])
        _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS + 1 if inverse else XDECOMP_BLOCK_COMPONENTS,
                         Int(py=classical_address(matrix)), nc * cols)
        _ = matrix
        var whiten = Bool(py=decomp_attr(model, fields, "_whiten"))
        var verdict = _UNREAD_SCANNED
        if inverse:
            verdict = _xd_import_unread_matrix(plan, call, fields, "components_", XDECOMP_BLOCK_COMPONENTS, nc, cols,
                                               context)
            if verdict == _UNREAD_STAND_IN:
                stood |= _ICA_STOOD_COMPONENTS
        else:
            verdict = _xd_import_unread_matrix(plan, call, fields, "mixing_", XDECOMP_BLOCK_COMPONENTS + 1, cols, nc,
                                               context)
            if verdict == _UNREAD_STAND_IN:
                stood |= _ICA_STOOD_MIXING
        complete = verdict == _UNREAD_SCANNED
        if whiten:
            if py_get(fields, "whitening_") is not None:
                if _xd_import_unread_matrix(plan, call, fields, "whitening_", XDECOMP_BLOCK_COMPONENTS + 2, nc, cols,
                                            context) == _UNREAD_STAND_IN:
                    stood |= _ICA_STOOD_WHITENING
            var mean = admit_x(decomp_attr(model, fields, "mean_"), 1, "mean_", context)
            _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS + 3, Int(py=classical_address(mean)),
                             Int(py=mean.shape[0]))
            _ = mean
        var iterations = Float64(0.0)
        var iterations_source = py_get(fields, "n_iter_")
        if iterations_source is not None:
            try:
                iterations = Float64(decomp_int(iterations_source))
            except:
                iterations = 0.0
        scalars = [Float64(nc), Float64(cols), iterations, 1.0 if whiten else 0.0, Float64(cols)]
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


def _fa_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    # The old door's (`fa_fit`, deleted wave 4b; now `fa_public_fit`) two option checks first, in its words;
    # noise_variance_init read as its `_psi_init` read it (the length checked against n_features in RUN).
    _fa_options(fields)
    _ = _table_route(model, fields, context, owner)
    owner.plan.params = _fa_words(fields)


def _fa_options(fields: PythonObject) raises:
    """The old door's two option checks, in its words."""
    var operator = native_loaded_module("operator")
    if not Bool(py=py_call(operator.contains, Python.tuple("lapack", "randomized"), fields["svd_method"])):
        raise Error("svd_method must be 'lapack' or 'randomized'")
    if not Bool(py=py_call(operator.contains, Python.tuple(None, "varimax", "quartimax"), fields["rotation"])):
        raise Error("rotation must be None, 'varimax' or 'quartimax'")


def _fa_words(fields: PythonObject) raises -> List[Float64]:
    """FactorAnalysis's NEW words in the old door's read order (n_components, max_iter, the noise_variance_init
    values, tol)."""
    var rotation = fields["rotation"]
    var words = List[Float64](length=6, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_FA)
    var requested = fields["n_components"]
    words[1] = Float64(decomp_int(requested)) if Bool(py=requested) else -1.0
    words[2] = Float64(decomp_int(fields["max_iter"]))
    var code = 0
    if rotation is not None:
        code = 1 if decomp_eq(rotation, PythonObject("varimax")) else 2
    words[3] = Float64(code)
    words[5] = -1.0
    var given = fields["noise_variance_init"]
    if given is not None:
        var values = py_call(builtin_types()[].t_list, given)
        var count = len(values)
        words[5] = Float64(count)
        for j in range(count):  # driver-loop: over the caller's noise_variance_init entries (model structure)
            words.append(decomp_float(values[j]))
    words[4] = decomp_float(fields["tol"])
    return words^


def _fa_pack(fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int) raises:
    # bindings/fa_native_unpack.mojo `fa_fit`, in its order: numeric_mode_,
    # components_, noise_variance_, mean_, loglike_, n_iter_, n_features_in_.
    decomp_set_mode(fields, context)
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var words = scalars_view.rows * scalars_view.cols
    var features = Int(scalars[1])
    var iterations = Int(scalars[2])
    var loglike = Python.list()
    for k in range(4, words):  # driver-loop: over the EM iterations' log-likelihoods (after the loop ns word)
        _ = py_call(loglike.append, PythonObject(scalars[k]))
    py_setitem(fields, "components_", _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS), context))
    for block in range(2):  # driver-loop: noise_variance_ and mean_
        var view = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1 + block)
        var vector = decomp_f32(Python.tuple(features), context)
        if features > 0:
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(vector))), src=f32_ptr(view.data), count=features)
        py_setitem(fields, PythonObject("noise_variance_") if block == 0 else PythonObject("mean_"), vector)
    py_setitem(fields, "loglike_", loglike)
    py_setitem(fields, "n_iter_", PythonObject(iterations))
    py_setitem(fields, "n_features_in_", PythonObject(features))


def _fa_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    # What the door's queries read: components_, noise_variance_, mean_.
    var components = py_get(fields, "components_")
    if (components is None or py_get(fields, "noise_variance_") is None or py_get(fields, "mean_") is None):
        raise Error("NotFittedError: this member is not fitted yet")
    var iterations = py_get(fields, "n_iter_")
    var scalars: List[Float64] = [Float64(Int(py=components.shape[0])), Float64(Int(py=components.shape[1])),
        Float64(decomp_int(iterations)) if iterations is not None else 0.0, 0.0]
    var call = member_new(plan)
    try:
        _import(plan, call, fields, "components_", 2, XDECOMP_BLOCK_COMPONENTS, context)
        _import(plan, call, fields, "noise_variance_", 1, XDECOMP_BLOCK_COMPONENTS + 1, context)
        _import(plan, call, fields, "mean_", 1, XDECOMP_BLOCK_COMPONENTS + 2, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


def _fa_state_read(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    """IMPORT on the public hold's miss, as every old query read the state (f2ed0dbf1e
    bindings/fa_native_unpack.mojo `fa_query` :156-160): components_ (py_item), noise_variance_ and mean_
    (decomp_attr: Python's AttributeError when absent), each admit_x with its finite test, in that order; the
    count and width from the admitted components_; n_iter_ (read by no query) 0 when it does not convert."""
    var call = member_new(plan)
    var scalars = List[Float64]()
    try:
        var w = admit_x(py_item(fields, "components_"), 2, "components_", context)
        var nc = Int(py=w.shape[0])
        var d = Int(py=w.shape[1])
        _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS, Int(py=classical_address(w)), nc * d)
        _ = w
        var psi = admit_x(decomp_attr(model, fields, "noise_variance_"), 1, "noise_variance_", context)
        _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS + 1, Int(py=classical_address(psi)),
                         Int(py=psi.shape[0]))
        _ = psi
        var mean = admit_x(decomp_attr(model, fields, "mean_"), 1, "mean_", context)
        _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS + 2, Int(py=classical_address(mean)),
                         Int(py=mean.shape[0]))
        _ = mean
        var iterations = Float64(0.0)
        var iterations_source = py_get(fields, "n_iter_")
        if iterations_source is not None:
            try:
                iterations = Float64(decomp_int(iterations_source))
            except:
                iterations = 0.0
        scalars = [Float64(nc), Float64(d), iterations, 0.0]
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# ---------------------------------------------------------------- the dictionary-learning kit


def _kit_route(model: PythonObject, fields: PythonObject, context: PythonObject,
    mut owner: MemberOwner) raises -> PythonObject:
    """`_table_route` plus what `decomp_kit_unpack(entries)` reads: the
    image's residency and its optional entries, as route flags."""
    var entries = _table_route(model, fields, context, owner)
    var kit = decomp_kit_unpack(entries)
    var flags = owner.plan.route.flags | (kit.present << XDECOMP_ROUTE_KIT_SHIFT)
    if kit.resident:
        flags |= XDECOMP_ROUTE_KIT_RESIDENT
    owner.plan.route.flags = flags
    return entries


def _flag(value: PythonObject) raises -> Float64:
    return 1.0 if Bool(py=value) else 0.0


#: n_components / transform_n_nonzero_coefs None in the dictionary-learning NEW words (core/xdecomp_member.mojo `_count_given`).
comptime _DL_NONE = nan[DType.float64]()


def _coding_admit(fields: PythonObject, mut words: List[Float64]) raises:
    # bindings/dict_learning_native_unpack.mojo `_coding_words` /
    # `_encode_words`: each option read only where its route reads it; the
    # lars / omp default budget needs the width and the atoms (RUN).
    var index = dl_algo_index(fields["transform_algorithm"])
    if index < 0:
        raise Error("transform_algorithm must be one of " + String(XD_SPARSE_ALGOS))
    words[1] = Float64(index)
    words[2] = _DL_NONE
    words[3] = 1.0
    if index == 2 or index == 3:
        var nnz = fields["transform_n_nonzero_coefs"]
        if nnz is not None:
            words[2] = Float64(decomp_int(nnz))
    else:
        var alpha = py_get(fields, "transform_alpha")
        if alpha is None:
            alpha = py_get(fields, "alpha", PythonObject(1.0))
        if alpha is not None:
            words[3] = decomp_float(alpha)
    var positive = fields["positive_code"]
    if index == 4:
        words[6] = _flag(positive)
    elif index == 0 or index == 1:
        words[4] = Float64(decomp_int(fields["transform_max_iter"]))
        words[5] = Float64(decomp_int(positive))
    words[7] = _flag(fields["split_sign"])


def _init_words(fields: PythonObject, name: String, context: PythonObject, mut words: List[Float64], at: Int,
    mut held: PythonObject) raises:
    """A caller-given start matrix (code_init, dict_init, V_init, U_init) as
    the dictionary doors admit it (`_matrix`: `decomp_input`, C-order
    float32): words [at, at + 3) = its address, rows and columns (address 0:
    none), the admitted array appended to `held` (the plan pins it)."""
    var given = py_get(fields, PythonObject(name))
    if given is None:
        return
    var start = kit_input(given, name, context)
    words[at] = Float64(Int(py=classical_address(start)))
    words[at + 1] = Float64(Int(py=start.shape[0]))
    words[at + 2] = Float64(Int(py=start.shape[1]))
    _ = py_call(held.append, start)


def _dl_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    mut owner: MemberOwner) raises -> Bool:
    # `dictionary_learning_fit` / `minibatch_dictionary_fit`: the algorithm
    # check first, then the callback refusal, in their words. A Python
    # callback would be called back on every iteration: refused natively with
    # its native alternative (lane mf-nbr6). code_init / dict_init are DATA:
    # admitted here, pinned with the plan, words [17 ..) (`_init_words`).
    dl_check_algos(fields["fit_algorithm"], fields["transform_algorithm"])
    if py_get(fields, "callback") is not None:
        raise Error(String(DL_CALLBACK_WORDS))
    var entries = _kit_route(model, fields, context, owner)
    var count = XDECOMP_DL_PARAM_COUNT if kind == XDECOMP_KIND_DL else XDECOMP_MBDL_PARAM_COUNT
    var words = List[Float64](length=count, fill=0.0)
    words[0] = Float64(kind)
    var requested = fields["n_components"]
    # None is NaN; a given count goes as given, a negative one included (wave 4g, the member's `_count_given`)
    words[8] = _DL_NONE if requested is None else Float64(decomp_int(requested))
    var method = dl_fit_index(fields["fit_algorithm"])
    if kind == XDECOMP_KIND_DL:
        var dw = dl_dict_words(-1, fields["alpha"], fields["max_iter"], fields["tol"], method, fields["random_state"],
                               Bool(py=fields["positive_dict"]), Bool(py=fields["positive_code"]),
                               fields["transform_max_iter"])
        words[9] = dw.alpha
        words[10] = Float64(dw.max_iter)
        words[11] = dw.tol
        words[12] = Float64(dw.method)
        words[13] = Float64(dw.seed)
        words[14] = 1.0 if dw.positive_dict else 0.0
        words[15] = 1.0 if dw.positive_code else 0.0
        words[16] = Float64(dw.method_max_iter)
    else:
        # `_minibatch_words`' reads in its order; min(batch_size, n) and the
        # zero-batch refusal need n (RUN).
        words[9] = Float64(decomp_int(fields["batch_size"]))
        words[10] = Float64(decomp_seed_word(kit_seed(fields["random_state"])))
        words[11] = _flag(fields["shuffle"])
        words[12] = decomp_float(fields["max_iter"])
        var patience = fields["max_no_improvement"]
        words[13] = -1.0 if patience is None else Float64(decomp_int(patience))
        words[14] = Float64(method)
        words[15] = Float64(decomp_int(fields["transform_max_iter"]))
        words[16] = _flag(fields["positive_dict"])
        words[17] = _flag(fields["positive_code"])
        words[18] = decomp_float(fields["alpha"])
        words[19] = decomp_float(fields["tol"])
    _coding_admit(fields, words)
    var held = Python.list()
    if kind == XDECOMP_KIND_DL:
        _init_words(fields, "code_init", context, words, XDECOMP_DL_INIT_WORD, held)
        _init_words(fields, "dict_init", context, words, XDECOMP_DL_INIT_WORD + 3, held)
    else:
        _init_words(fields, "dict_init", context, words, XDECOMP_MBDL_INIT_WORD, held)
    if len(held) > 0:
        owner.pins = Python.tuple(entries, held)
    owner.plan.params = words^
    return True


def _coder_admit(model: PythonObject, fields: PythonObject, context: PythonObject,
    mut owner: MemberOwner) raises:
    # `sparse_coder`: the algorithm check and the dictionary admitted as
    # float32 once (`_coder_dictionary`); the plan pins it with the entries
    # and its words go to the fit by address (no copy into the plan).
    var dictionary = dl_coder_dictionary(fields, context)
    var entries = _kit_route(model, fields, context, owner)
    owner.pins = Python.tuple(entries, dictionary)
    var words = List[Float64](length=XDECOMP_CODER_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_CODER)
    _coding_admit(fields, words)
    words[8] = Float64(Int(py=classical_address(dictionary)))
    words[9] = Float64(Int(py=dictionary.shape[0]))
    words[10] = Float64(Int(py=dictionary.shape[1]))
    owner.plan.params = words^


def _spca_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    mut owner: MemberOwner) raises -> Bool:
    # `sparse_pca_fit`: the method check first, in its words; a V_init or a
    # U_init is DATA (lane mf-nbr6): admitted here, pinned with the plan,
    # words [8 .. 14) (`_init_words`), read by the fit as the door's vi / ui.
    var method = fields["method"]
    if kind == XDECOMP_KIND_SPCA:
        if not dl_is_str(method, "lars") and not dl_is_str(method, "cd"):
            raise Error("method must be 'lars' or 'cd'")
    else:
        dl_check_algos(method, PythonObject("lasso_lars"))
    var entries = _kit_route(model, fields, context, owner)
    var count = XDECOMP_SPCA_PARAM_COUNT if kind == XDECOMP_KIND_SPCA else XDECOMP_MBSPCA_PARAM_COUNT
    var words = List[Float64](length=count, fill=0.0)
    words[0] = Float64(kind)
    var requested = fields["n_components"]
    words[1] = _DL_NONE if requested is None else Float64(decomp_int(requested))
    if kind == XDECOMP_KIND_SPCA:
        var dw = dl_dict_words(-1, fields["alpha"], fields["max_iter"], fields["tol"], dl_fit_index(method),
                               fields["random_state"], False, False, PythonObject(1000))
        words[2] = dw.alpha
        words[3] = Float64(dw.max_iter)
        words[4] = dw.tol
        words[5] = Float64(dw.method)
        words[6] = Float64(dw.seed)
        words[7] = decomp_float(fields["ridge_alpha"])
        var held = Python.list()
        _init_words(fields, "V_init", context, words, XDECOMP_SPCA_INIT_WORD, held)
        _init_words(fields, "U_init", context, words, XDECOMP_SPCA_INIT_WORD + 3, held)
        if len(held) > 0:
            owner.pins = Python.tuple(entries, held)
    else:
        words[2] = decomp_float(fields["alpha"])
        words[3] = Float64(decomp_int(fields["batch_size"]))
        words[4] = Float64(decomp_seed_word(kit_seed(fields["random_state"])))
        words[5] = _flag(fields["shuffle"])
        words[6] = decomp_float(fields["max_iter"])
        var patience = fields["max_no_improvement"]
        words[7] = -1.0 if patience is None else Float64(decomp_int(patience))
        words[8] = Float64(dl_fit_index(method))
        words[9] = decomp_float(fields["tol"])
        words[10] = decomp_float(fields["ridge_alpha"])
    owner.plan.params = words^
    return True


def _kit_pack(fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int) raises:
    # The doors' fitted attributes, in their order (dictionary_learning_fit,
    # minibatch_dictionary_fit, sparse_coder fit, sparse_pca_fit).
    decomp_set_mode(fields, context)
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var words = scalars_view.rows * scalars_view.cols
    var count = Int(scalars[0])
    var features = Int(scalars[1])
    var iterations = Int(scalars[2])
    var steps = Int(scalars[3])
    var errors = List[Float64](capacity=max(words - 4, 0))
    for k in range(4, words):  # driver-loop: over the fit's recorded errors
        errors.append(scalars[k])
    var kind = plan.kind
    var spca = kind == XDECOMP_KIND_SPCA or kind == XDECOMP_KIND_MBSPCA
    if kind == XDECOMP_KIND_MBDL:
        py_setitem(fields, "n_steps_", PythonObject(steps))
        py_setitem(fields, "n_iter_", PythonObject(iterations))
    py_setitem(fields, "components_", _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS), context))
    if kind == XDECOMP_KIND_CODER or spca:
        py_setitem(fields, "n_components_", PythonObject(count))
    if kind == XDECOMP_KIND_DL or kind == XDECOMP_KIND_SPCA:
        py_setitem(fields, "error_", py_list_f64(errors))
        py_setitem(fields, "n_iter_", PythonObject(iterations))
    if kind == XDECOMP_KIND_MBSPCA:
        py_setitem(fields, "n_iter_", PythonObject(iterations))
    if spca:
        var view = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1)
        var mean = decomp_f32(Python.tuple(features), context)
        if features > 0:
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(mean))), src=f32_ptr(view.data), count=features)
        py_setitem(fields, "mean_", mean)
    py_setitem(fields, "n_features_in_", PythonObject(features))


def _kit_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    # What the doors' queries read: components_ (and mean_ for the
    # SparsePCA kinds); SparseCoder reads its dictionary parameter, as its
    # transform door does.
    var kind = plan.kind
    var spca = kind == XDECOMP_KIND_SPCA or kind == XDECOMP_KIND_MBSPCA
    var source = PythonObject(None)
    if kind == XDECOMP_KIND_CODER:
        source = dl_coder_dictionary(fields, context)
    else:
        source = py_get(fields, "components_")
        if source is None or (spca and py_get(fields, "mean_") is None):
            raise Error("NotFittedError: this member is not fitted yet")
    var iterations = py_get(fields, "n_iter_")
    var steps = py_get(fields, "n_steps_")
    var scalars: List[Float64] = [Float64(Int(py=source.shape[0])), Float64(Int(py=source.shape[1])),
        Float64(decomp_int(iterations)) if iterations is not None else 0.0,
        Float64(decomp_int(steps)) if steps is not None else 0.0]
    var call = member_new(plan)
    try:
        if kind == XDECOMP_KIND_CODER:
            call.block = XDECOMP_BLOCK_COMPONENTS
            call.x = MemberMatrix(Int(py=classical_address(source)), 1, Int(scalars[0]) * Int(scalars[1]))
            call.flags = 0
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        else:
            _import(plan, call, fields, "components_", 2, XDECOMP_BLOCK_COMPONENTS, context)
        if spca:
            _import(plan, call, fields, "mean_", 1, XDECOMP_BLOCK_COMPONENTS + 1, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    _ = source
    return call.state


def _kit_state_read(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    """IMPORT on the public hold's miss of the dictionary learners and sparse PCAs (`_dl_hold`), as their old
    queries read the state (f2ed0dbf1e bindings/dict_learning_native_unpack.mojo `coding_transform` :272 / :280,
    `sparse_pca_transform` :320-322): the sparse PCAs' mean_ first (py_item, admit_x 1-D with its finite test), then
    components_ (py_item, decomp_admit named 'components_': its refusals and words); the count and width from the
    admitted components_; n_iter_ / n_steps_ (read by no query) 0 when they do not convert."""
    var kind = plan.kind
    var spca = kind == XDECOMP_KIND_SPCA or kind == XDECOMP_KIND_MBSPCA
    var call = member_new(plan)
    var scalars = List[Float64]()
    try:
        var mean = PythonObject(None)
        if spca:
            mean = admit_x(py_item(fields, "mean_"), 1, "mean_", context)
        var d = decomp_admit(py_item(fields, "components_"), "components_", context)
        _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS, d.address, d.rows * d.cols)
        if spca:
            _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS + 1, Int(py=classical_address(mean)),
                             Int(py=mean.shape[0]))
        var iterations = Float64(0.0)
        var steps = Float64(0.0)
        var iterations_source = py_get(fields, "n_iter_")
        var steps_source = py_get(fields, "n_steps_")
        try:
            iterations = Float64(decomp_int(iterations_source)) if iterations_source is not None else 0.0
        except:
            iterations = 0.0
        try:
            steps = Float64(decomp_int(steps_source)) if steps_source is not None else 0.0
        except:
            steps = 0.0
        scalars = [Float64(d.rows), Float64(d.cols), iterations, steps]
        _ = d^
        _ = mean
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# ---------------------------------------------------------------- EllipticEnvelope


def _mcd_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    # bindings/mcd_native_door.mojo `mcd_operation` fit: the contamination
    # check first, in its words; then `mcd_fit`'s reads (h needs n: RUN).
    # MinCovDet (lane w3f3-f: the same kind, no contamination field) runs the fit without the envelope: its
    # contamination word is 0 (core/xdecomp_member.mojo: no predict, no offset_). EllipticEnvelope's is in (0, 0.5].
    var envelope = py_contains(fields, PythonObject("contamination"))
    var c = fields["contamination"] if envelope else PythonObject(0.0)
    var op = native_loaded_module("operator")
    if envelope and not (Bool(py=py_call(op.lt, PythonObject(0), c)) and Bool(py=py_call(op.le, c,
                                                                                            PythonObject(0.5)))):
        raise Error("contamination must be in (0, 0.5]")
    _ = _kit_route(model, fields, context, owner)
    var words = List[Float64](length=XDECOMP_ENVELOPE_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_ENVELOPE)
    var fraction = fields["support_fraction"]
    words[1] = -1.0 if fraction is None else decomp_float(fraction)
    words[2] = Float64(decomp_seed_word(kit_seed(fields["random_state"])))
    words[3] = _flag(fields["assume_centered"])
    words[4] = decomp_float(c)
    words[5] = _flag(fields["store_precision"])
    owner.plan.params = words^


def mcd_typed(n: Int, typestr: String, code: String, item: Int, context: PythonObject) raises -> PythonObject:
    """A zero-filled (n,) Array of a fixed small dtype (moved verbatim from bindings/mcd_native_door.mojo `_typed`,
    wave 5: the public door is here now and that door imports this one)."""
    var nk = mcd_keys()
    var output = py_item(context, nk[].k_output_context)
    var store = py_call(py_item(output, nk[].k_array_type), PythonObject(code), py_call(py_item(output, nk[].k_native_bytes_type), n * item))
    return classical_wrap_array(store, Python.tuple(n), typestr, "C", output)


def _mcd_vector(view: MemberMatrix, context: PythonObject) raises -> PythonObject:
    # A fitted (n,) float32 vector, the door's `decomp_kit_out_shape` type.
    var count = view.rows * view.cols
    var vector = decomp_f32(Python.tuple(count), context)
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(vector))), src=f32_ptr(view.data), count=count)
    return vector


def _mcd_support(view: MemberMatrix, context: PythonObject) raises -> PythonObject:
    # The door's `_support_pack`: the 0 / 1 words as the public '<u1' (n,) Array.
    var n = view.rows * view.cols
    var out = mcd_typed(n, "<u1", "B", 1, context)
    if n > 0:
        decomp_f32_to_u8(f32_ptr(view.data), MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(py=out._addr)), n)
    return out


def _mcd_pack(fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int) raises:
    # `mcd_fit`'s fitted fields, in its order.
    decomp_set_mode(fields, context)
    py_setitem(fields, "_seed", kit_seed(fields["random_state"]))
    py_setitem(fields, "_draws", PythonObject(0))
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var features = Int(scalars[0])
    var offset = scalars[2]
    py_setitem(fields, "raw_location_", _mcd_vector(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 2), context))
    py_setitem(fields, "raw_covariance_", _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 3), context))
    py_setitem(fields, "raw_support_", _mcd_support(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 6), context))
    py_setitem(fields, "location_", _mcd_vector(_export(plan, call, XDECOMP_BLOCK_COMPONENTS), context))
    py_setitem(fields, "covariance_", _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 4), context))
    var stored = _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1), context)
    py_setitem(fields, "_precision", stored)
    py_setitem(fields, "precision_", stored if Bool(py=fields["store_precision"]) else PythonObject(None))
    py_setitem(fields, "support_", _mcd_support(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 7), context))
    py_setitem(fields, "dist_", _mcd_vector(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 5), context))
    py_setitem(fields, "n_features_in_", PythonObject(features))
    if plan.params[4] != 0.0:
        # EllipticEnvelope only (MinCovDet publishes no offset_, as its door: bindings/mcd_native_door.mojo)
        py_setitem(fields, "offset_", PythonObject(offset))


def _mcd_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, offset_per_call: Bool) raises -> Int:
    # What the door's queries read: location_, _precision, offset_. `offset_per_call` (the public door, which
    # hands offset_ over per call where the old door read it): the state's offset word is not read, so it is 0.
    var precision = py_get(fields, "_precision")
    var offset = PythonObject(0.0) if offset_per_call else py_get(fields, "offset_")
    if offset is None and plan.params[4] == 0.0:
        offset = PythonObject(0.0)  # MinCovDet: no offset_ (its state answers no query that reads it)
    if precision is None or py_get(fields, "location_") is None or offset is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var dist = py_get(fields, "dist_")
    var scalars: List[Float64] = [Float64(Int(py=precision.shape[0])),
        Float64(Int(py=dist.shape[0])) if dist is not None else 0.0, Float64(py=offset)]
    var call = member_new(plan)
    try:
        _import(plan, call, fields, "location_", 1, XDECOMP_BLOCK_COMPONENTS, context)
        _import(plan, call, fields, "_precision", 2, XDECOMP_BLOCK_COMPONENTS + 1, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# MinCovDet / EllipticEnvelope public hold callers (`_mcd_hold`'s `reads`).
comptime _MCD_READS_X = 1  # score / mahalanobis / score_samples / decision / predict: location_ then _precision
comptime _MCD_READS_PRECISION = 2  # get_precision: _precision alone


def _mcd_state_read(fields: PythonObject, context: PythonObject, plan: MemberPlan, reads: Int,
    mut location_stood: Bool) raises -> Int:
    """IMPORT on a public hold miss (f2ed0dbf1e bindings/mcd_native_door.mojo `mcd_operation` :216-224, `_fitted`
    :81): the fields the `reads` caller's old door read, admit_x of their own rank, in its order, WITHOUT the
    finite scan here: that scan, in its words, is the member's per-call retest under MEMBER_STATE_UNTESTED
    (`_mcd_retest`, `_derived_mcd`), which every public query sets. get_precision did not read location_: it comes
    by `_xd_import_unread` (never refused; a stand-in sets `location_stood`, and such a state serves get_precision
    only). p from the admitted _precision; dist_ (read by no query) its length when it has one; offset_ the call's
    word."""
    location_stood = False
    var call = member_new(plan)
    var scalars = List[Float64]()
    try:
        var p = 0
        if reads == _MCD_READS_X:
            var location = admit_x(py_item(fields, "location_"), 1, "location_", context, finite=False)
            var precision = admit_x(py_item(fields, "_precision"), 2, "_precision", context, finite=False)
            p = Int(py=precision.shape[0])
            _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS, Int(py=classical_address(location)),
                             Int(py=location.size))
            _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS + 1, Int(py=classical_address(precision)),
                             Int(py=precision.size))
            _ = location
            _ = precision
        else:
            var precision = admit_x(py_item(fields, "_precision"), 2, "_precision", context, finite=False)
            p = Int(py=precision.shape[0])
            _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS + 1, Int(py=classical_address(precision)),
                             Int(py=precision.size))
            _ = precision
            location_stood = (_xd_import_unread(plan, call, fields, "location_", XDECOMP_BLOCK_COMPONENTS, p, context)
                              == _UNREAD_STAND_IN)
        var rows = Float64(0.0)
        var dist = py_get(fields, "dist_")
        if dist is not None:
            try:
                rows = Float64(Int(py=dist.shape[0]))
            except:
                rows = 0.0
        scalars = [Float64(p), rows, 0.0]
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# ---------------------------------------------------------------- LatentDirichletAllocation


def _lda_prior(fields: PythonObject, name: String) raises -> PythonObject:
    # `_init_fields`: the prior as given, else 1 / n_components.
    var given = py_get(fields, PythonObject(name))
    if given is not None:
        return given
    return PythonObject(1.0 / decomp_float(fields["n_components"]))


def _lda_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    # bindings/lda_native_door.mojo `lda_fit`: the learning_method check
    # first, in its words, then `_init_fields` and `_run`'s reads.
    var method = fields["learning_method"]
    if not Bool(py=py_call(native_loaded_module("operator").contains, Python.tuple("batch", "online"), method)):
        raise Error("learning_method must be 'batch' or 'online'")
    _ = _table_route(model, fields, context, owner)
    var online = decomp_eq(method, PythonObject("online"))
    var words = List[Float64](length=XDECOMP_LDA_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_LDA)
    words[1] = Float64(decomp_int(fields["n_components"]))
    words[2] = decomp_float(_lda_prior(fields, "doc_topic_prior"))
    words[3] = decomp_float(_lda_prior(fields, "topic_word_prior"))
    words[8] = Float64(decomp_seed(fields["random_state"]))
    words[4] = 1.0 if online else 0.0
    words[5] = Float64(lda_batch_size(fields)) if online else 1.0
    words[6] = Float64(decomp_int(fields["max_iter"]))
    words[7] = Float64(decomp_int(fields["max_doc_update_iter"]))
    words[9] = Float64(decomp_int(fields["evaluate_every"]))
    words[10] = decomp_float(fields["learning_offset"])
    words[11] = decomp_float(fields["learning_decay"])
    words[12] = decomp_float(fields["mean_change_tol"])
    words[13] = decomp_float(fields["total_samples"])
    words[14] = decomp_float(fields["perp_tol"])
    owner.plan.params = words^


def _lda_pack(fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int) raises:
    # `lda_fit`'s fields, in its order (`_init_fields`, then the run's).
    decomp_set_mode(fields, context)
    py_setitem(fields, "doc_topic_prior_", _lda_prior(fields, "doc_topic_prior"))
    py_setitem(fields, "topic_word_prior_", _lda_prior(fields, "topic_word_prior"))
    var seed = fields["random_state"]
    py_setitem(fields, "_seed", PythonObject(0) if seed is None else seed)
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    py_setitem(fields, "_draw", PythonObject(Int(scalars[3])))
    py_setitem(fields, "n_batch_iter_", PythonObject(Int(scalars[4])))
    py_setitem(fields, "n_iter_", PythonObject(Int(scalars[2])))
    py_setitem(fields, "bound_", PythonObject(scalars[5]))
    py_setitem(fields, "components_", _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS), context))
    py_setitem(fields, "exp_dirichlet_component_",
               _rp_matrix(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1), context))
    py_setitem(fields, "n_features_in_", PythonObject(Int(scalars[1])))


def _lda_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, query: Bool = False) raises -> Int:
    # What `lda_project` reads: components_, exp_dirichlet_component_, the
    # fitted priors and the draw counters. `query` (the public hold's miss: transform / score / perplexity /
    # partial_fit, whose `_lda_words` read the priors and counters just before, f2ed0dbf1e
    # bindings/lda_native_door.mojo `_run`): n_iter_ and bound_, which none of them read (a partial_fit carries
    # them in the state and publishes neither), are 0 when they do not convert; the count and width are the
    # admitted components_'s rows / cols (the old door's), not its `.shape`.
    var components = py_get(fields, "components_")
    if components is None or py_get(fields, "exp_dirichlet_component_") is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var iterations = py_get(fields, "n_iter_")
    var bound = py_get(fields, "bound_")
    var scalars = List[Float64]()
    if query:
        var iterations_word = Float64(0.0)
        var bound_word = Float64(0.0)
        try:
            iterations_word = Float64(decomp_int(iterations)) if iterations is not None else 0.0
        except:
            iterations_word = 0.0
        try:
            bound_word = decomp_float(bound) if bound is not None else 0.0
        except:
            bound_word = 0.0
        scalars = [0.0, 0.0, iterations_word,
            Float64(Int(py=py_get(fields, "_draw", PythonObject(0)))),
            Float64(Int(py=py_get(fields, "n_batch_iter_", PythonObject(1)))),
            bound_word, decomp_float(fields["doc_topic_prior_"]), decomp_float(fields["topic_word_prior_"])]
    else:
        scalars = [Float64(Int(py=components.shape[0])), Float64(Int(py=components.shape[1])),
            Float64(decomp_int(iterations)) if iterations is not None else 0.0,
            Float64(Int(py=py_get(fields, "_draw", PythonObject(0)))),
            Float64(Int(py=py_get(fields, "n_batch_iter_", PythonObject(1)))),
            decomp_float(bound) if bound is not None else 0.0,
            decomp_float(fields["doc_topic_prior_"]), decomp_float(fields["topic_word_prior_"])]
    var call = member_new(plan)
    try:
        if query:
            var c = admit_f32(components, 2, "components_", context)
            scalars[0] = Float64(c.rows)
            scalars[1] = Float64(c.cols)
            _xd_import_words(plan, call, XDECOMP_BLOCK_COMPONENTS, c.address, c.rows * c.cols)
            _ = c^
        else:
            _import(plan, call, fields, "components_", 2, XDECOMP_BLOCK_COMPONENTS, context)
        _import(plan, call, fields, "exp_dirichlet_component_", 2, XDECOMP_BLOCK_COMPONENTS + 1, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# ---------------------------------------------------------------- Isomap (16), LocallyLinearEmbedding (17)
# The manifold doors (bindings/mani_decomp_native_door.mojo) over the typed
# manifold kit. Their fitted attributes are `_ManifoldMatrix` owners
# (bindings/mani_kit_door.mojo); PACK writes them as host-word owners (the
# door's first query uploads and keeps their device copies, as for a loaded
# model), the public embedding_ / dist_matrix_ as float32 Arrays (`mk_out2`).

def _mani_route(model: PythonObject, fields: PythonObject, settings: ManifoldSettings, helper_word: Int,
    context: PythonObject, binding_in: PythonObject, helper_in: PythonObject, mut owner: MemberOwner,
    mut words: List[Float64]) raises:
    """The family's route (`_table_route`) plus what `mk_image` reads from the
    estimator's x_decomp binding: its entry, capability word, ordered-LLE word
    and key, into params [1 .. 3]. `binding_in`: the image the caller already
    holds (the public doors' `_mani_binding`: the estimator's route, or the
    explicit module the old `_mani_arguments` admitted, lane typed-core-L5
    wave 5); None (the meta admits): the estimator's route, resolved here as
    before. `helper_word` >= 0 (LocallyLinearEmbedding):
    its fit also runs a helper image, the default mode's binding (`_lle_fit`'s
    `hk`); when that is another binding (lane mf-nbr6) its entry is
    `route.second` and its capability, ordered-LLE and key words go to params
    [helper_word .. helper_word + 3) (capability -1: the same image). `helper_in`: an explicit default-mode image
    (the LLE public fit's args[1], as the old `_lle_fit` read it); None: the estimator's route of the default mode."""
    var binding = binding_in
    if binding is None:
        binding = estimator_binding_routed(model, settings.mode, "_mojolearn_x_decomp", context)
    var helper = PythonObject(None)
    if helper_word >= 0:
        words[helper_word] = -1.0
        var default_binding = helper_in
        if default_binding is None:
            default_binding = estimator_binding_routed(model, settings.default_mode, "_mojolearn_x_decomp", context)
        if not (default_binding is binding):
            helper = default_binding
    var entries = _table_route(model, fields, context, owner)
    var run = MRun()
    try:
        var k = mk_image(run, String(py=py_call(builtin_types()[].t_str, settings.mode)), binding,
                         context)
        words[1] = Float64(run.images[k].capabilities())
        words[2] = 1.0 if run.images[k].lle_ordered else 0.0
        words[3] = Float64(run.images[k].key)
        owner.plan.route.entry = run.images[k].entry
        if helper is not None:
            var hk = mk_image(run, String(py=py_call(builtin_types()[].t_str, settings.default_mode)),
                              helper, context)
            words[helper_word] = Float64(run.images[hk].capabilities())
            words[helper_word + 1] = 1.0 if run.images[hk].lle_ordered else 0.0
            words[helper_word + 2] = Float64(run.images[hk].key)
            owner.plan.route.second = run.images[hk].entry
            owner.plan.route.has_second = True
    finally:
        run.close()
    if helper_in is None:
        owner.pins = Python.tuple(entries, binding, helper)
    else:
        # the explicit helper image wrapped in a 1-tuple marks a route built on it (`_mani_public_plan` never reuses
        # it for a fit that names none: the old door resolved the default mode's image per fit)
        owner.pins = Python.tuple(entries, binding, Python.tuple(helper_in))


def _iso_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    # `Isomap.fit`'s checks in its words (`mani_iso_plan`, shared with the
    # door). A radius model (lane mf-nbr6): word [9] 1, [10] the radius as
    # the plan rounds it, [11] the byte count of `str(radius)` (the text the
    # door's transform refusal names), its UTF-8 bytes from word [12]
    # (core/cluster_member_words.mojo `member_words_append_text`).
    var settings = ManifoldSettings(model, MANI_OPN_FAMILY_MANI_ISO_FIT, context)
    var plan = mani_iso_plan(settings.values, context)
    var words = List[Float64](length=XDECOMP_ISOMAP_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_ISOMAP)
    _mani_route(model, fields, settings, -1, context, PythonObject(None), PythonObject(None), owner, words)
    words[4] = Float64(-1 if plan.use_radius else plan.nn)
    words[5] = Float64(plan.kind)
    words[6] = plan.pw
    words[7] = 1.0 if plan.topk else 0.0
    words[8] = Float64(plan.nc)
    if plan.use_radius:
        var text = family_str(py_get(settings.values, "radius"))
        words[9] = 1.0
        words[10] = plan.radius
        words[11] = Float64(text.byte_length())
        member_words_append_text(words, text)
    owner.plan.params = words^
    return True


def _lle_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    # `LocallyLinearEmbedding.fit`'s data-independent checks in its words
    # (`mani_lle_plan`, shared with the door); the n-dependent ones run in
    # the member's fit, in the same words.
    var settings = ManifoldSettings(model, MANI_OPN_FAMILY_MANI_LLE_FIT, context)
    var plan = mani_lle_plan(settings.values, context)
    var words = List[Float64](length=XDECOMP_LLE_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_LLE)
    _mani_route(model, fields, settings, XDECOMP_LLE_HELPER_WORD, context, PythonObject(None), PythonObject(None),
        owner, words)
    words[4] = Float64(plan.method)
    words[5] = Float64(plan.nn)
    words[6] = Float64(plan.nc)
    words[7] = plan.reg
    words[8] = plan.tol
    words[9] = 1.0 if plan.auto_solver else 0.0
    words[10] = Float64(plan.max_iter)
    words[11] = Float64(plan.seed)
    owner.plan.params = words^
    return True


def _mds_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    # Lane mf-member8: `_mds_fit`'s settings in its order and words (metric,
    # metric_mds, normalized_stress, n_components, random_state, init and
    # n_init, max_iter, eps); X is the fit's. An `init` array is a fit
    # argument (`MDS.fit(X, init=...)`), which this member does not take.
    var settings = ManifoldSettings(model, MANI_OPN_FAMILY_MANI_MDS_FIT, context)
    var values = settings.values
    var nk = mani_keys()
    var spec = _mani_metric(mani_field(values, nk[].k_metric, "metric"),
                            mani_field(values, nk[].k_metric_params, "metric_params"), "MDS", context)
    var words = List[Float64](length=XDECOMP_MDS_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_MDS)
    _mani_route(model, fields, settings, -1, context, PythonObject(None), PythonObject(None), owner, words)
    var metric_mds = _mani_truth(mani_field(values, nk[].k_metric_mds, "metric_mds"), context)
    var normalized = mani_field(values, nk[].k_normalized_stress, "normalized_stress")
    var norm = (normalized is PythonObject(True)) or (_mani_eq(normalized, "auto", context) and not metric_mds)
    var nc = _mani_int(mani_field(values, nk[].k_n_components, "n_components"), context)
    var seed = _mani_seed(mani_field(values, nk[].k_random_state, "random_state"))
    var init = mani_field(values, nk[].k_init, "init")
    var init_code = MDS_INIT_RANDOM
    var restarts = 1
    var seed_word = 0
    if _mani_eq(init, "classical_mds", context):
        init_code = MDS_INIT_CLASSICAL
    elif _mani_eq(init, "random", context):
        restarts = _mani_int(mani_field(values, nk[].k_n_init, "n_init"), context)
        seed_word = mk_seed_word(seed)
    else:
        raise Error("init must be 'random', 'classical_mds' or an array")
    words[4] = Float64(spec[0])
    words[5] = spec[1]
    words[6] = 1.0 if metric_mds else 0.0
    words[7] = 1.0 if norm else 0.0
    words[8] = Float64(nc)
    words[9] = Float64(init_code)
    words[10] = Float64(restarts)
    words[11] = Float64(seed_word)
    words[12] = Float64(_mani_int(mani_field(values, nk[].k_max_iter, "max_iter"), context))
    words[13] = _mani_float(mani_field(values, nk[].k_eps, "eps"), context)
    owner.plan.params = words^
    return True


def _mds_pack(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int) raises:
    # Lane mf-member8: `_mds_fit`'s PACK, in its order. Matrix blocks: 0 the
    # dissimilarities, 1 the embedding; scalars [n, features, n_components,
    # stress_, shapes, n_iter_].
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var features = Int(scalars[1])
    var stress = scalars[3]
    var iterations = Int(scalars[scalars_view.cols - 1])
    var settings = ManifoldSettings(model, MANI_OPN_FAMILY_MANI_MDS_FIT, context)
    var dissimilarity = _mani_public(_export(plan, call, XDECOMP_BLOCK_COMPONENTS), context)
    var embedding = _mani_public(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1), context)
    py_setitem(fields, "numeric_mode_", settings.mode)
    py_setitem(fields, "dissimilarity_matrix_", dissimilarity)
    py_setitem(fields, "_norm", PythonObject(plan.params[7] != 0.0))
    py_setitem(fields, "stress_", PythonObject(stress))
    py_setitem(fields, "n_iter_", PythonObject(iterations))
    py_setitem(fields, "embedding_", embedding)
    py_setitem(fields, "n_features_in_", PythonObject(features))


def _mds_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    # Round b (lane mf-member8): a member state from a fitted MDS (a meta-estimator's held estimator): its public
    # dissimilarity_matrix_ and embedding_ (float32 Arrays, as `_mds_pack` writes them) and the scalars
    # [n, n_features_in_, n_components, stress_, (rows, cols) of both, n_iter_].
    var dis_source = py_get(fields, "dissimilarity_matrix_")
    var em_source = py_get(fields, "embedding_")
    var features = py_get(fields, "n_features_in_")
    if dis_source is None or em_source is None or features is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var dis = admit_family(dis_source, 2, "dissimilarity_matrix_", context).array
    var em = admit_family(em_source, 2, "embedding_", context).array
    var stress = py_get(fields, "stress_")
    var iterations = py_get(fields, "n_iter_")
    var n = Int(py=em.shape[0])
    var nc = Int(py=em.shape[1])
    var scalars: List[Float64] = [Float64(n), Float64(decomp_int(features)), Float64(nc),
        decomp_float(stress) if stress is not None else 0.0, Float64(Int(py=dis.shape[0])),
        Float64(Int(py=dis.shape[1])), Float64(n), Float64(nc),
        Float64(decomp_int(iterations)) if iterations is not None else 0.0]
    var call = member_new(plan)
    try:
        call.block = XDECOMP_BLOCK_COMPONENTS
        call.x = MemberMatrix(Int(py=classical_address(dis)), Int(py=dis.shape[0]), Int(py=dis.shape[1]))
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = XDECOMP_BLOCK_COMPONENTS + 1
        call.x = MemberMatrix(Int(py=classical_address(em)), n, nc)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = dis
    _ = em
    _ = len(scalars)
    return call.state


def _mani_owner(view: MemberMatrix) raises -> PythonObject:
    # `mk_owner` of a host matrix: a `_ManifoldMatrix` holding a copy.
    # NOTE (audit round 1, cost): the old public fit's `mk_owner` (bindings/mani_kit_door.mojo at f2ed0dbf1e) MOVED
    # the RUN's words into the owner; this is a copy of a block the member state keeps too (an open design item:
    # who owns the words). Its zero fill is gone: the memcpy writes every word.
    var owner = ManifoldMatrix(view.rows, view.cols)
    var count = view.rows * view.cols
    if count > 0:
        owner.words = List[Float32](unsafe_uninit_length=count)
        unsafe_memcpy(dest=owner.words.unsafe_ptr(), src=f32_ptr(view.data), count=count)
    else:
        owner.words = List[Float32](length=1, fill=0.0)
    owner.has_words = True
    return PythonObject(alloc=owner^)


def _mani_public(view: MemberMatrix, context: PythonObject) raises -> PythonObject:
    # `mk_out2`: a public float32 Array (C order) holding a copy.
    var out = family_array(Python.tuple(view.rows, view.cols), "<f4", context)
    var count = view.rows * view.cols
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(view.data), count=count)
    return out


def _iso_pack(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int) raises:
    # `_iso_fit`'s PACK, in its order. Its UserWarning for a disconnected
    # graph is raised here (the member's fit cannot warn; fx-audit's notice
    # word is not on the integration branch).
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var components = Int(scalars[3])
    var features = Int(scalars[1])
    if components > 1:
        metric_warn("The number of connected components of the neighbors graph is " + String(components)
                    + " > 1. Completing the graph to fit Isomap might be slow.",
                    native_loaded_module("builtins").UserWarning, context)
    var settings = ManifoldSettings(model, MANI_OPN_FAMILY_MANI_ISO_FIT, context)
    # Matrix blocks (core/xdecomp_member.mojo): 0 d, 1 col, 2 allm, 3 w,
    # 4 v, 5 em, 6 kc, 7 iv, 8 fit_x.
    var d = _export(plan, call, XDECOMP_BLOCK_COMPONENTS)
    var dist = _mani_public(d, context)
    var em = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + 5)
    var embedding = _mani_public(em, context)
    py_setitem(fields, "numeric_mode_", settings.mode)
    py_setitem(fields, "_kind", PythonObject(Int(plan.params[5])))
    py_setitem(fields, "_pw", PythonObject(plan.params[6]))
    py_setitem(fields, "n_connected_components_", PythonObject(components))
    py_setitem(fields, "dist_matrix_m_", _mani_owner(d))
    py_setitem(fields, "dist_matrix_", dist)
    py_setitem(fields, "_k_col", _mani_owner(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1)))
    py_setitem(fields, "_k_all", _mani_owner(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 2)))
    py_setitem(fields, "eigenvalues_m_", _mani_owner(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 3)))
    py_setitem(fields, "eigenvectors_m_", _mani_owner(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 4)))
    py_setitem(fields, "embedding_m_", _mani_owner(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 5)))
    py_setitem(fields, "embedding_", embedding)
    py_setitem(fields, "_fit_X", _mani_owner(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 8)))
    # A radius model's `_knn` is None (the door's `nn_out`).
    py_setitem(fields, "_knn", PythonObject(None) if plan.params[4] < 0.0 else PythonObject(Int(plan.params[4])))
    py_setitem(fields, "n_features_in_", PythonObject(features))
    py_setitem(fields, "_Kc", _mani_owner(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 6)))
    py_setitem(fields, "_iso_v_m_", _mani_owner(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 7)))


def _lle_pack(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int) raises:
    # `_lle_fit`'s PACK, in its order. Matrix blocks: 0 em, 1 fit_x.
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var features = Int(scalars[1])
    var error = scalars[3]
    var settings = ManifoldSettings(model, MANI_OPN_FAMILY_MANI_LLE_FIT, context)
    var em = _export(plan, call, XDECOMP_BLOCK_COMPONENTS)
    var embedding = _mani_public(em, context)
    py_setitem(fields, "numeric_mode_", settings.mode)
    py_setitem(fields, "embedding_m_", _mani_owner(em))
    py_setitem(fields, "embedding_", embedding)
    py_setitem(fields, "reconstruction_error_", PythonObject(error))
    py_setitem(fields, "_fit_X", _mani_owner(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1)))
    py_setitem(fields, "_knn", PythonObject(Int(plan.params[5])))
    py_setitem(fields, "n_features_in_", PythonObject(features))


def _mani_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, names: List[String],
    blocks: List[Int], matrices: Int, width_of: Int, fourth: Float64, query: Bool = False,
    iso_derive: Bool = False) raises -> Int:
    # IMPORT what the kind's transform reads, from its `_ManifoldMatrix`
    # owners (`mk_fitted`; a device-only owner comes down once and keeps the
    # host copy, `mk_keep`), then the scalars and shapes. `blocks[j]` is the
    # member's matrix index of `names[j]`; fit_x (the training rows) is
    # names[0]; `width_of` the index into names of the n_components source.
    # `query` (a public hold's miss): each owner read as the old transform read it (f2ed0dbf1e
    # bindings/mani_decomp_native_door.mojo `_iso_transform` :423-451 / `_lle_transform` :608-611: `mani_field`,
    # Python's AttributeError when absent; a None owner is `mk_fitted`'s RuntimeError below).
    # `iso_derive` (an Isomap saved before `_iso_v_m_` was kept, lane w6-FW-TB by the orchestrator's decision): the
    # `_iso_v_m_` block is MADE here, once per import, as the fit makes it (core/mani_decomp_run.mojo
    # `iso_fit_run`: eigenvectors / sqrt(eigenvalues), `run.ew` OP_SQRT then OP_DIV on the route's image) and as the
    # old transform made it for such a model (f2ed0dbf1e `_iso_transform`: eigenvalues_m_ then eigenvectors_m_ read
    # in that order with its words); the member's transform is unchanged.
    var owners = List[PythonObject]()
    var w_owner = PythonObject(None)
    var v_owner = PythonObject(None)
    for j in range(len(names)):  # driver-loop: the kind's fitted matrices (at most five)
        if iso_derive and names[j] == "_iso_v_m_":
            if query:
                w_owner = mani_field(fields, PythonObject("eigenvalues_m_"), "eigenvalues_m_")
                v_owner = mani_field(fields, PythonObject("eigenvectors_m_"), "eigenvectors_m_")
            else:
                w_owner = py_get(fields, "eigenvalues_m_")
                v_owner = py_get(fields, "eigenvectors_m_")
                if w_owner is None or v_owner is None:
                    raise Error("NotFittedError: this member is not fitted yet")
            owners.append(PythonObject(None))  # made below, not imported from an owner
            continue
        if query:
            owners.append(mani_field(fields, PythonObject(names[j]), names[j]))
            continue
        var held = py_get(fields, names[j])
        if held is None:
            raise Error("NotFittedError: this member is not fitted yet")
        owners.append(held)
    var scalars = List[Float64](length=4 + 2 * matrices, fill=0.0)
    var run = MRun()
    var kit = run.image(MImage(plan.route.entry, Int(plan.params[3]), Int(plan.params[1]), plan.params[2] != 0.0, -1))
    var derived_w = -1  # the arena matrices the derivation read (`iso_derive`), kept for their owners below
    var derived_v = -1
    var call = member_new(plan)
    try:
        for j in range(len(names)):  # driver-loop: the kind's fitted matrices (at most five)
            var a = -1
            if iso_derive and names[j] == "_iso_v_m_":
                derived_w = mk_fitted(run, w_owner, "eigenvalues_m_")
                derived_v = mk_fitted(run, v_owner, "eigenvectors_m_")
                a = run.ew(kit, OP_DIV, derived_v, run.ew(kit, OP_SQRT, derived_w))
            elif iso_derive and names[j] == "eigenvalues_m_" and derived_w >= 0:
                a = derived_w  # the same owner, already in the arena: not read twice
            else:
                a = mk_fitted(run, owners[j], names[j])
            var address = run.addr(a)
            var rows = run.r(a)
            var cols = run.c(a)
            scalars[4 + 2 * blocks[j]] = Float64(rows)
            scalars[5 + 2 * blocks[j]] = Float64(cols)
            if j == 0:
                scalars[0] = Float64(rows)
                scalars[1] = Float64(cols)
            if j == width_of:
                scalars[2] = Float64(cols)
            call.block = XDECOMP_BLOCK_COMPONENTS + blocks[j]
            call.x = MemberMatrix(address, rows, cols)
            call.flags = 0
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
            if owners[j] is not None:
                mk_keep(run, a, owners[j])
        if derived_w >= 0:
            # the copies the derivation made of eigenvalues_m_ / eigenvectors_m_, kept by their owners (the old
            # transform's `mk_keep(run, st.w, w)` / `mk_keep(run, st.v, v)`); a second keep of one owner keeps nothing
            mk_keep(run, derived_w, w_owner)
            mk_keep(run, derived_v, v_owner)
        scalars[3] = fourth
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        run.close()
        member_free(plan, call)
        raise error
    run.close()
    _ = len(scalars)
    _ = len(owners)
    return call.state


def _iso_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    # What `_iso_transform` reads: _fit_X, dist_matrix_m_, _k_col, _k_all,
    # _iso_v_m_. A model saved before _iso_v_m_ was kept: it is made once here from eigenvalues_m_ /
    # eigenvectors_m_ with the fit's kit operations (`_mani_state` `iso_derive`; lane w6-FW-TB, the
    # orchestrator's decision; was refused).
    var derive = py_get(fields, "_iso_v_m_") is None
    var components = py_get(fields, "n_connected_components_")
    var names: List[String] = ["_fit_X", "dist_matrix_m_", "_k_col", "_k_all", "_iso_v_m_"]
    var blocks: List[Int] = [8, 0, 1, 2, 7]
    return _mani_state(fields, context, plan, names, blocks, 9, 4,
                       Float64(decomp_int(components)) if components is not None else 1.0, False, derive)


def _lle_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, query: Bool = False) raises -> Int:
    # What `_lle_transform` reads: _fit_X, embedding_m_. `query` (the public transform's miss): the owners in the
    # old words (`_mani_state`), and reconstruction_error_ (which the old transform never read) 0.0 when it does
    # not convert.
    var error = py_get(fields, "reconstruction_error_")
    var names: List[String] = ["_fit_X", "embedding_m_"]
    var blocks: List[Int] = [1, 0]
    var fourth = Float64(0.0)
    if query:
        try:
            fourth = decomp_float(error) if error is not None else 0.0
        except:
            fourth = 0.0
    else:
        fourth = decomp_float(error) if error is not None else 0.0
    return _mani_state(fields, context, plan, names, blocks, 2, 1, fourth, query)


# ================================================================ THE PUBLIC DOOR: random projections
# (lane typed-core-L5, wave 4, 2026-12-04: Python out of the core.) The public GaussianRandomProjection /
# SparseRandomProjection operations of bindings/decomp_native_door.mojo are UNPACK -> member_call -> PACK over
# this family's member (core/xdecomp_member.mojo kinds 5, 6), with THE VIEW HOLD
# (bindings/member_held_view_door.mojo): `components_` (`_rp_components`) and `inverse_components_` ARE views of
# the member state's blocks (bindings/member_view_array_pack.mojo), mojolearn Arrays as the old door made them
# (the numpy-free `output_context`). UNPACK keeps the old door's admissions, refusals and their order; RUN is the
# member (the same RPFitRequest / RPProjectRequest through the same x_decomp table entry, the same fused / tiled
# choices, the matrix kept on the device across projections as the door's resident record kept it); nothing here
# decides a route or runs a kernel. Old door deleted: bindings/rp_native_door.mojo (code recoverable at
# f2ed0dbf1e).
#
# THE BLOCK LIST: `_rp_components` -> XDECOMP_BLOCK_COMPONENTS (a view, compared: transform reads it);
# `inverse_components_` -> XDECOMP_BLOCK_RP_INVERSE (a view, compared: inverse_transform reads it); the scalars
# n_components_, n_features_in_, density_ are written once at fit and read by nothing after it (the member reads
# its own scalars block), so they are not words of the hold.


def _rp_kind_name(kind: Int) -> String:
    return String("SparseRandomProjection") if kind == XDECOMP_KIND_SRP else String("GaussianRandomProjection")


def _rp_refuse(error: Error, est: String, kind: Int) raises:
    """The public words of a member refusal (failure path only): a deferred finite test in the admission's
    words (as the old door's `admitted_finite_refuse`), a width refusal with the estimator's class name. Returns
    for any other error (the caller re-raises)."""
    admitted_finite_entry_refuse(error, est)
    var text = String(error)
    var member_name = _rp_kind_name(kind)
    var head = " features, but " + member_name + " is expecting "
    if est != member_name and text.startswith("X has ") and head in text:
        raise Error(text.replace(head, " features, but " + est + " is expecting "))


def _rp_fit_words(error: Error, fields: PythonObject) raises -> Error:
    """The old door's words of the fit's 'auto' bound and density refusals (round 2, behaviour; failure path
    only): the old `rp_fit` (f2ed0dbf1e bindings/rp_native_door.mojo :64-80) printed `str(eps)` of the caller's
    own `eps` object and `str(density)` of the converted float; the member prints its Float64 words with Mojo's
    format (an `eps` given as a NumPy float32 printed its widened digits). Any other error is returned as it is."""
    var text = String(error)
    var bt = builtin_types()
    var tail = String(" and n_samples=")
    var at = text.find(tail)
    if text.startswith("eps=") and at > 0:
        return Error("eps=" + String(py=py_call(bt[].t_str, fields["eps"])) + String(text[byte=at:]))
    var head = String("Expected density in range ]0, 1], got: ")
    if text.startswith(head):
        var number = py_call(bt[].t_float, PythonObject(String(text[byte=head.byte_length():])))
        return Error(head + String(py=py_call(bt[].t_str, number)))
    return Error(String(error))  # the compiled precedent's form (bindings/admitted_input_unpack.mojo `classical_weight_refusal`)


def _rp_field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without one: a miss, never a refusal here."""
    if value is None:
        return -1
    try:
        return Int(py=classical_address(value))
    except:
        return -1


# THE OBJECT KEY (bindings/member_held_view_door.mojo; lane HK's recipe, applied to this lane's families by audit
# lane A5, wave 5): every hold of this file keys each compared fitted array on BOTH its data address and the
# identity of the field object that address was read from, so a different array starting at the same byte (a
# slice, a reshape, a dtype view assigned to the field) misses and is imported as the old doors admitted it per
# call. A fit or a re-pointing import keeps the owner with `member_held_object_keep`, publishes the views, then
# keys them (`member_held_view_identify`); every published field is the view itself (the root of its base chain).
# A key of an owner object the held state pins (a `_ManifoldMatrix` owner, a parameter) is (0, identity) on both
# sides: no address read at a hit.


def _held_field_key(mut keys: List[Int], value: PythonObject) raises:
    """A query's key of one fitted array field: its data address (`_rp_field_address`: -1 for a field with none, a
    miss) and the identity of that same field object. The address form's one read, plus one append."""
    member_held_key(keys, value, _rp_field_address(value))


def _query_freeze(value: PythonObject) raises:
    """THE READ-ONLY RULE of the old kit doors (bindings/decomp_kit_native_door.mojo `decomp_door_resident_input`,
    the RP door's `decomp_resident_operand`): on a route whose member state keeps a device copy of a fitted block
    across queries (`_rp_pool`: XDECOMP_ROUTE_POOL), the public array of that block is frozen at the first query
    that uploads it, as the old door froze the stored Array before its upload, so its host words cannot change
    under the kept copy. Once frozen: one attribute read per call (the old door read its resident record)."""
    if value is None or Bool(py=value._readonly):
        return
    _ = decomp_resident_freeze(value)


def _prior_frozen_keep(view: PythonObject, fields: PythonObject, name: PythonObject, fit: Bool) raises:
    """A hold-miss re-point keeps the replaced field's read-only flag (wave 7 leftovers; lane R2-SAVE's rule,
    c54203e38c / 337ed7f0cd): when `fit` is False and the field `name` that `view` is about to replace is an exact
    mojolearn Array marked read-only (an unpickled model whose resident query froze it before the pickle; the old
    queries read it as it was on every route), `view` is frozen by the same rule (`decomp_resident_freeze`). A fit
    publishes writable views. Call it before the field is replaced; one field read per miss, a hit reads nothing."""
    if fit:
        return
    var prior = py_get(fields, name)
    if fitted_is_freezable_any(prior) and Bool(py=prior._readonly):
        _ = decomp_resident_freeze(view)


def _refit_release_device(model: PythonObject, kind: Int) raises:
    """A REFIT'S FIRST STEP (audit lane AMISC, wave 6) for the kinds whose old door dropped the model's resident
    record before fitting (f2ed0dbf1e bindings/rp_native_door.mojo :53, bindings/als_native_door.mojo :90:
    `decomp_resident_drop(model)`): the device copies of the state `model` holds now (its held owner, any route)
    are released (XDECOMP_DEVICE_RELEASE), so the new fit allocates with no old copy beside it, the old door's
    peak. The old state stays held and fitted on its host words: a refit that fails leaves the model as the old
    door left it (fitted, its next query uploading again). A query still running on that state on another
    thread keeps reading live copies: the member frees them when it ends (core/xdecomp_member.mojo THE REFIT
    RELEASE), as the old record entry that query held kept its buffer. No held state, or one of another kind:
    nothing. One record read per fit, through the view hold (`member_held_refit_view`, lane FZ: the door keeps
    and reads no record of its own)."""
    var held = member_held_refit_view(model)
    if not held.published or held.state == 0:
        return
    if held.plan.family != MEMBER_FAMILY_XDECOMP or held.plan.kind != kind:
        return
    if (held.plan.route.flags & XDECOMP_ROUTE_POOL) == 0:
        return
    var call = MemberCall(held.plan.route, held.state)
    call.flags = XDECOMP_DEVICE_RELEASE
    _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
    _ = held.keeper  # the owner (and so its state) stays alive through the call above


def _table_public_plan(model: PythonObject, kind: Int, count: Int, entries: PythonObject, mode: PythonObject,
    context: PythonObject) raises -> MemberPlan:
    """The member plan of a table-entry kind's route (`entries`, the table its resolver returned: a changed
    device or mode is a new table): the one its held state was made with (a refit resolves nothing), else
    resolved ONCE here. `params` is the held fit's words, or `count` words holding the kind alone (an import
    reads no parameter word; word [5] -1 so a FactorAnalysis NEW counts no noise_variance_init words)."""
    var prior = member_held_route_plan(model, entries, context)
    if prior.published:
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var owner = MemberOwner()
    _table_route_of(model, entries, mode, context, owner, False)
    var plan = owner.plan.copy()
    plan.family = MEMBER_FAMILY_XDECOMP
    plan.kind = kind
    plan.member = member_resolve_family(MEMBER_FAMILY_XDECOMP, plan.route)
    var words = List[Float64](length=count, fill=0.0)
    words[0] = Float64(kind)
    if kind == XDECOMP_KIND_FA:
        words[5] = -1.0
    plan.params = words^
    return plan^


def _rp_public_plan(model: PythonObject, fields: PythonObject, kind: Int, entries: PythonObject,
    mode: PythonObject, context: PythonObject) raises -> MemberPlan:
    """`_table_public_plan` of a random projection (six NEW words)."""
    return _table_public_plan(model, kind, XDECOMP_RP_PARAM_COUNT, entries, mode, context)


def _rp_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool, stood: Int, var held_words: List[Float64]) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point `_rp_components`
    (and `inverse_components_`) at views of its blocks; `fit`: also the scalar fitted attributes, in the old
    door's order. Returns the owner. Used by fit and by the hold's import fallback (the re-point). `stood` (the
    import's `_RP_STOOD_*` bits): that matrix is left as the user's field, keyed as it is and pinned by the
    owner. `held_words`: the hold's words (none after a fit)."""
    var call = MemberCall(plan.route, state)
    var count = 0
    var features = 0
    var density = Float64(0.0)
    var inverse = False
    var components_address = 0
    var inverse_address = 0
    var left_components = PythonObject(None)
    var left_inverse = PythonObject(None)
    var pins = entries
    try:
        var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        count = Int(scalars[0])
        features = Int(scalars[1])
        density = scalars[2]
        inverse = scalars[3] != 0.0
        components_address = _export(plan, call, XDECOMP_BLOCK_COMPONENTS).data
        if inverse:
            inverse_address = _export(plan, call, XDECOMP_BLOCK_RP_INVERSE).data
        # the owner's pins, inside the try (round 3 safety, NEW-TO-KEEP: a raise here frees the state)
        if (stood & _RP_STOOD_COMPONENTS) != 0:
            left_components = py_get(fields, "_rp_components")
        if (stood & _RP_STOOD_INVERSE) != 0:
            left_inverse = py_get(fields, "inverse_components_")
        if stood != 0:
            pins = Python.tuple(entries, left_components, left_inverse)
    except error:
        member_free(plan, call)
        raise error^
    var owner = member_held_object_keep(model, entries, context, pins, plan, state, held_words^)
    var output = context["output_context"]
    var components = member_view_array(owner, components_address, count, features, "<f4", output)
    var inverse_view = PythonObject(None)
    if inverse:
        inverse_view = member_view_array(owner, inverse_address, features, count, "<f4", output)
    var keys = List[Int](capacity=4)
    if (stood & _RP_STOOD_COMPONENTS) != 0:
        _held_field_key(keys, left_components)
    else:
        member_held_key(keys, components, components_address)
    if inverse:
        if (stood & _RP_STOOD_INVERSE) != 0:
            _held_field_key(keys, left_inverse)
        else:
            member_held_key(keys, inverse_view, inverse_address)
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        if plan.kind == XDECOMP_KIND_SRP:
            py_setitem(fields, "density_", PythonObject(density))
        py_setitem(fields, "n_components_", PythonObject(count))
        py_setitem(fields, "n_features_in_", PythonObject(features))
        # the `components_` setter's fields
        if py_contains(fields, "_rp_lazy"):
            _ = py_call(fields.pop, "_rp_lazy")
    if (stood & _RP_STOOD_COMPONENTS) == 0:
        _prior_frozen_keep(components, fields, PythonObject("_rp_components"), fit)
        py_setitem(fields, "_rp_components", components)
    if inverse and (stood & _RP_STOOD_INVERSE) == 0:
        _prior_frozen_keep(inverse_view, fields, PythonObject("inverse_components_"), fit)
        py_setitem(fields, "inverse_components_", inverse_view)
    return owner


def rp_public_fit(model: PythonObject, source: PythonObject, kind: Int, transform: Bool,
    context: PythonObject) raises -> PythonObject:
    """`_RandomProjection.fit(X)` (returns the model) / `fit_transform(X)` (returns the projection of the X the
    fit admitted, one conversion): UNPACK as the old door, a NEW member state fitted, PACK as views."""
    var fields = py_fields(model)
    # A new fitted matrix replaces the old: the held state's device copies go now, before the fit allocates
    # (N350; the old door's `decomp_resident_drop(model)` at this point; audit lane AMISC, wave 6).
    _refit_release_device(model, kind)
    decomp_set_mode(fields, context)
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var entries = decomp_entries_routed(model, fields, mode, context)
    var sparse_input = host_sparse_format(source).byte_length() > 0
    var est = String(py_type(model).__name__)
    var x = decomp_input(source, est, context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var plan = _rp_public_plan(model, fields, kind, entries, mode, context)
    # the door's parameter reads, after X's admission as before; the density range and the 'auto' bound are
    # the member fit's refusals (RUN), in the door's order
    plan.params = _rp_words(fields, kind, context, False)
    # NEW-TO-KEEP (round 3 safety): every Python read before NEW, so no raise between NEW and the try leaks it
    var x_address = Int(py=classical_address(x))
    var call = member_new(plan)
    call.x = MemberMatrix(x_address, n, d)
    call.flags = MEMBER_X_FROM_SPARSE if sparse_input else 0
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = x
        _ = entries
        member_free(plan, call)
        _rp_refuse(error, est, kind)
        var refused = _rp_fit_words(error, fields)
        raise refused^
    var state = call.state
    var owner = _rp_pack_views(model, fields, context, plan, state, entries, True, 0, List[Float64]())
    if not transform:
        _ = x
        return model
    # fit_transform: the door's second step, the projection of the admitted (tested) X
    if (plan.route.flags & XDECOMP_ROUTE_POOL) != 0:
        _query_freeze(py_get(fields, "_rp_components"))  # uploaded and kept by this projection (`_rp_pool`)
    var count = Int(py=fields["n_components_"])
    var out = decomp_f32(Python.tuple(n, count), context)
    var query = MemberCall(plan.route, state)
    query.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    query.dst = MemberMatrix(Int(py=classical_address(out)), n, count)
    query.flags = MEMBER_X_FROM_SPARSE if sparse_input else 0
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_TRANSFORM, query)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        # KEEPER AFTER THE WINDOW on the raise edge too (obligation 1, round 3 safety): the owner, X and the output
        # stay named until the GIL is back
        _ = x
        _ = owner
        _rp_refuse(error, est, kind)
        raise error^
    _ = x
    _ = owner
    return out


def _rp_hold(model: PythonObject, fields: PythonObject, kind: Int, entries: PythonObject, mode: PythonObject,
    context: PythonObject, reads: Int) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when `_rp_components` (and `inverse_components_`) are still its
    views; else (load, unpickle, clone, an assigned `components_`, a changed device or mode) the fields
    imported ONCE into a new state (`_rp_state_read`, as the `reads` caller's old door read them), kept, and
    re-pointed to its views (`_rp_pack_views`). A state whose other matrix came in unscanned serves only the
    caller kind that imported it (its words [reads]; the second lookup runs on a miss only)."""
    var inverse_source = py_get(fields, "inverse_components_")
    var keys = List[Int](capacity=4)
    _held_field_key(keys, py_get(fields, "_rp_components"))
    if inverse_source is not None:
        _held_field_key(keys, inverse_source)
    var held = member_held_object_view(model, entries, context, keys, List[Float64]())
    if held.published:
        return held^
    # a state an earlier miss of this caller's kind imported with the other matrix unscanned (word [reads])
    var partial_words: List[Float64] = [Float64(reads)]
    held = member_held_object_view(model, entries, context, keys, partial_words)
    if held.published:
        return held^
    # THE FALLBACK: the old door read these fields by address on every call; the imported state holds the same
    # words, and the re-pointed fields are its views, so later in-place writes through the model reach transform.
    var plan = _rp_public_plan(model, fields, kind, entries, mode, context)
    var stood = 0
    var complete = True
    var state = _rp_state_read(model, fields, context, plan, reads, stood, complete)
    var held_words = List[Float64]()
    if not complete:
        held_words.append(Float64(reads))
    var owner = _rp_pack_views(model, fields, context, plan, state, entries, False, stood, held_words^)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def rp_public_query(model: PythonObject, source: PythonObject, kind: Int, inverse: Bool,
    context: PythonObject) raises -> PythonObject:
    """`transform(X)` (X components_^T) / `inverse_transform(X)` (X inverse_components_^T), RUN by the held
    member state. A dense X's finite test is deferred to the tiled projection as the old door deferred it
    (MEMBER_X_UNTESTED; fx-board-preprocess 2026-11-19: no host pass over X where the device tests it)."""
    var fields = py_fields(model)
    var est = String(py_type(model).__name__)
    if py_get(fields, "_rp_components") is None:
        raise Error("RuntimeError: " + est + " is not fitted; call fit first")
    var sparse_input = host_sparse_format(source).byte_length() > 0
    var device_tested = not inverse and not sparse_input
    var admitted = decomp_admit(source, est, context, defer_finite=device_tested)
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var entries = decomp_entries_routed(model, fields, mode, context)
    # inverse_transform without inverse_components_ (Andrew 2026-12-06, scikit-learn's `inverse_transform`: the
    # pseudo-inverse of components_): the member makes it from the components block at the state's first such call
    # and keeps it (core/xdecomp_member.mojo `_rp_lazy_inverse`), so the hold reads what transform's reads.
    # Before, this refused ("inverse_transform needs compute_inverse_components=True"). One field read per call.
    var pinv = inverse and py_get(fields, "inverse_components_") is None
    if not inverse:
        # The old transform's per-call width check (f2ed0dbf1e bindings/rp_native_door.mojo :162-164), before the
        # components were read, as it ran: n_features_in_ is no key of the hold, so on a hit only this read sees a
        # rebound value. One field read per call; the name is built on the refusal path only (lane TFIX2-OWNERS,
        # the sibling of IncrementalPCA's restored check).
        var fitted = decomp_int(decomp_attr(model, fields, "n_features_in_"))
        if admitted.cols != fitted:
            rp_check_features(admitted.cols, fitted, est)
    var held = _rp_hold(model, fields, kind, entries, mode, context,
                        _RP_READS_INVERSE if inverse and not pinv else _RP_READS_TRANSFORM)
    # The output's width: the held matrix's rows (the old door read the admitted matrix's first axis per call);
    # the pseudo-inverse's rows are components_'s columns (n_features_in_).
    var matrix_key = String("inverse_components_") if inverse and not pinv else String("_rp_components")
    var matrix = py_get(fields, PythonObject(matrix_key))
    if pinv or (held.plan.route.flags & XDECOMP_ROUTE_POOL) != 0:
        # the member uploads it once and keeps the copy (`_rp_pool`); with `pinv` it also keeps the pseudo-inverse
        # made from these words (`_rp_lazy_inverse`), so they are frozen on every route (THE READ-ONLY RULE: an
        # in-place write would leave the kept inverse stale; assigning components_ is a hold miss and refills it)
        _query_freeze(matrix)
    var width = Int(py=matrix.shape[1]) if pinv else Int(py=matrix.shape[0])
    var m = admitted.rows
    var out = decomp_f32(Python.tuple(m, width), context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(admitted.address, m, admitted.cols)
    call.dst = MemberMatrix(Int(py=classical_address(out)), m, width)
    call.flags = ((MEMBER_X_FROM_SPARSE if sparse_input else 0)
        | (MEMBER_X_UNTESTED if device_tested and not admitted.finite else 0))
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        # KEEPER AFTER THE WINDOW on the raise edge too (obligation 1, round 3 safety)
        _ = admitted
        _ = held.keeper
        _rp_refuse(error, est, kind)
        raise error^
    _ = admitted
    _ = held.keeper
    return out


def rp_public_components(model: PythonObject) raises -> PythonObject:
    """The `components_` getter: the fitted matrix (a view of the held state's block), or AttributeError."""
    var value = py_get(py_fields(model), "_rp_components")
    if value is None:
        raise Error("AttributeError: components_")
    return value


def rp_public_set_components(model: PythonObject, value: PythonObject) raises:
    """The `components_` setter: replaces the fitted matrix field (the next transform's hold misses on its
    address and imports it once)."""
    var fields = py_fields(model)
    if py_contains(fields, "_rp_lazy"):
        _ = py_call(fields.pop, "_rp_lazy")
    py_setitem(fields, "_rp_components", value)


def rp_public_getstate(model: PythonObject) raises -> PythonObject:
    """`__getstate__`: a shallow copy of the instance fields."""
    var fields = py_fields(model)
    return py_call(py_attr(fields, "copy"))


# ================================================================ THE PUBLIC DOOR: FastICA
# (lane typed-core-L5, wave 4b, 2026-12-04: Python out of the core.) The public FastICA operations of
# bindings/decomp_native_door.mojo are UNPACK -> member_call -> PACK over this family's member (core/xdecomp_member.mojo
# kind 7) with THE VIEW HOLD, as the random projections above. UNPACK keeps the old door's admissions, refusals
# and their order (bindings/ica_native_unpack.mojo `ica_fit` / `ica_project`, deleted; recoverable at f934134960);
# RUN is the member (the same ICAFitRequest / ICAProjectRequest through the same x_decomp table entry, the sources
# of fit_transform written by the fit call itself as the door's `project`).
#
# THE BLOCK LIST: components_ -> XDECOMP_BLOCK_COMPONENTS (view, compared: transform reads it); mixing_ ->
# XDECOMP_BLOCK_COMPONENTS + 1 (view, compared: inverse_transform reads it); mean_ -> XDECOMP_BLOCK_COMPONENTS + 3
# (1-D view, compared, whitening only: both queries read it); whitening_ -> XDECOMP_BLOCK_COMPONENTS + 2 (view,
# not compared: no query reads it); the word `_whiten` (0 / 1, its truth: the old door read it per call, compared).
# n_iter_, fit_loop_, n_features_in_ are written once at fit and read by no query.


def _ica_whiten_word(fields: PythonObject) raises -> Float64:
    """The hold word of `_whiten`: its truth as the old door's query read it, -1 when absent (a miss)."""
    var value = py_get(fields, "_whiten")
    if value is None:
        return -1.0
    return 1.0 if Bool(py=value) else 0.0


def _ica_keys(fields: PythonObject, whiten: Bool) raises -> List[Int]:
    """The compared views' keys (THE OBJECT KEY), in the block list's order."""
    var keys = List[Int](capacity=6)
    _held_field_key(keys, py_get(fields, "components_"))
    _held_field_key(keys, py_get(fields, "mixing_"))
    if whiten:
        _held_field_key(keys, py_get(fields, "mean_"))
    return keys^


def _ica_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool, stood: Int, partial: Int) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point components_,
    mixing_, whitening_ and mean_ at views of its blocks; `fit`: also n_iter_, fit_loop_, `_whiten` and
    n_features_in_, in the old door's order. Returns the owner. Used by fit and by the hold's import fallback
    (which re-points whitening_ only when the model has it). `stood` (the import's `_ICA_STOOD_*` bits): that
    field is left as the user's, keyed as it is (a compared one) and pinned; `partial` (non-zero): the importing
    caller's kind, appended to the hold's words (`_ica_hold`)."""
    var call = MemberCall(plan.route, state)
    var count = 0
    var features = 0
    var cols = 0
    var iterations = 0
    var loop_ns = 0
    var whiten = False
    var components_address = 0
    var mixing_address = 0
    var whitening_address = 0
    var mean_address = 0
    var whitening = fit
    var left_components = PythonObject(None)
    var left_mixing = PythonObject(None)
    var pins = entries
    try:
        # every Python read before the keep is inside this try (round 3 safety, NEW-TO-KEEP: a raise frees the state)
        if not fit:
            whitening = py_get(fields, "whitening_") is not None
        if (stood & _ICA_STOOD_COMPONENTS) != 0:
            left_components = py_get(fields, "components_")
        if (stood & _ICA_STOOD_MIXING) != 0:
            left_mixing = py_get(fields, "mixing_")
        if (stood & (_ICA_STOOD_COMPONENTS | _ICA_STOOD_MIXING)) != 0:
            pins = Python.tuple(entries, left_components, left_mixing)
        var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        count = Int(scalars[0])
        features = Int(scalars[1])
        iterations = Int(scalars[2])
        whiten = scalars[3] != 0.0
        cols = Int(scalars[4])
        loop_ns = Int(scalars[5])
        components_address = _export(plan, call, XDECOMP_BLOCK_COMPONENTS).data
        mixing_address = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1).data
        if whiten:
            if whitening:
                whitening_address = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + 2).data
            mean_address = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + 3).data
    except error:
        member_free(plan, call)
        raise error^
    var words: List[Float64] = [1.0 if whiten else 0.0]
    if partial != 0:
        words.append(Float64(partial))
    var owner = member_held_object_keep(model, entries, context, pins, plan, state, words^)
    var output = context["output_context"]
    var components = member_view_array(owner, components_address, count, cols, "<f4", output)
    var mixing = member_view_array(owner, mixing_address, cols, count, "<f4", output)
    var mean = PythonObject(None)
    var keys = List[Int](capacity=6)
    if (stood & _ICA_STOOD_COMPONENTS) != 0:
        _held_field_key(keys, left_components)
    else:
        member_held_key(keys, components, components_address)
    if (stood & _ICA_STOOD_MIXING) != 0:
        _held_field_key(keys, left_mixing)
    else:
        member_held_key(keys, mixing, mixing_address)
    if whiten:
        mean = member_view_array(owner, mean_address, features, 0, "<f4", output)
        member_held_key(keys, mean, mean_address)
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        py_setitem(fields, "n_iter_", PythonObject(iterations))
        # `fit_loop_`: (n_iter_, the fixed-point loop's milliseconds), Mojo values packed once per fit
        var loop = FitLoop(iterations, loop_ns, True)
        py_setitem(fields, "fit_loop_", Python.tuple(PythonObject(loop.iterations), PythonObject(loop.milliseconds())))
    if whiten:
        if whitening and (stood & _ICA_STOOD_WHITENING) == 0:
            py_setitem(fields, "whitening_", member_view_array(owner, whitening_address, count, features, "<f4",
                output))
        py_setitem(fields, "mean_", mean)
    if (stood & _ICA_STOOD_COMPONENTS) == 0:
        py_setitem(fields, "components_", components)
    if (stood & _ICA_STOOD_MIXING) == 0:
        py_setitem(fields, "mixing_", mixing)
    if fit:
        py_setitem(fields, "_whiten", fields["whiten"])
        py_setitem(fields, "n_features_in_", PythonObject(features))
    return owner


def ica_public_fit(model: PythonObject, source: PythonObject, project: Bool, context: PythonObject) raises -> PythonObject:
    """`FastICA._fit(X, project)`: self, or the sources with `project` (fit_transform: written by the fit call
    itself, as the old door's `project`). UNPACK as the old door, a NEW member state fitted, PACK as views."""
    var fields = py_fields(model)
    decomp_set_mode(fields, context)
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var entries = decomp_entries_routed(model, fields, mode, context)
    var x = decomp_input(source, "FastICA", context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    # the old door's first data check, before its parameter reads (the member's fit repeats this one integer
    # compare for its other callers)
    decomp_min_samples(n, d, "FastICA")
    var plan = _table_public_plan(model, XDECOMP_KIND_ICA, XDECOMP_ICA_PARAM_COUNT, entries, mode, context)
    var start = PythonObject(None)
    plan.params = _ica_words(fields, context, start)
    # NEW-TO-KEEP (round 3 safety): the sources allocated and every address read before NEW, so no raise between
    # NEW and the try leaks the state (same allocation, same order relative to the fit)
    var x_address = Int(py=classical_address(x))
    var sources = PythonObject(None)
    var nc = 0
    var sources_address = 0
    if project:
        # the sources' width, as the member's fit computes nc (the door allocated them before its fit)
        var smaller = min(n, d)
        nc = smaller
        if plan.params[2] != 0.0 and plan.params[1] >= -0.5:
            nc = min(Int(plan.params[1]), smaller)
        sources = decomp_f32(Python.tuple(n, max(nc, 0)), context)
        sources_address = Int(py=classical_address(sources))
    var call = member_new(plan)
    call.x = MemberMatrix(x_address, n, d)
    if project:
        call.dst = MemberMatrix(sources_address, n, max(nc, 0))
        call.fit_output = MEMBER_OP_TRANSFORM
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = x
        _ = entries
        _ = sources
        _ = start
        member_free(plan, call)
        raise error^
    _ = x
    _ = start
    var owner = _ica_pack_views(model, fields, context, plan, call.state, entries, True, 0, 0)
    _ = owner
    return sources if project else model


def _ica_hold(model: PythonObject, fields: PythonObject, entries: PythonObject, mode: PythonObject,
    context: PythonObject, reads: Int) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when components_, mixing_ (and mean_) are still its views and
    `_whiten` its truth; else (load, unpickle, clone, an assigned array, a changed device or mode) the fields
    imported ONCE into a new state (`_ica_state_read`, as the `reads` caller's old door read them), kept, and
    re-pointed to its views (`_ica_pack_views`). A state whose other matrix came in unscanned serves only the
    caller kind that imported it (words [whiten, reads]; the second lookup runs on a miss only)."""
    var word = _ica_whiten_word(fields)
    var words: List[Float64] = [word]
    var keys = _ica_keys(fields, word > 0.5)
    var held = member_held_object_view(model, entries, context, keys, words)
    if held.published:
        return held^
    var partial_words: List[Float64] = [word, Float64(reads)]
    held = member_held_object_view(model, entries, context, keys, partial_words)
    if held.published:
        return held^
    # THE FALLBACK: the old door admitted these fields on every call; the imported state holds the same words,
    # and the re-pointed fields are its views.
    var plan = _table_public_plan(model, XDECOMP_KIND_ICA, XDECOMP_ICA_PARAM_COUNT, entries, mode, context)
    var stood = 0
    var complete = True
    var state = _ica_state_read(model, fields, context, plan, reads, stood, complete)
    var owner = _ica_pack_views(model, fields, context, plan, state, entries, False, stood,
                                0 if complete else reads)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def ica_public_query(model: PythonObject, source: PythonObject, inverse: Bool, context: PythonObject) raises -> PythonObject:
    """transform: (X - mean_) components_^T; inverse_transform: X mixing_^T (+ mean_), RUN by the held state
    (the member's `_query_ica`: the door's inner-dimension refusal, the same ICAProjectRequest)."""
    var fields = py_fields(model)
    decomp_check(model, fields, "components_")
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var entries = decomp_entries_routed(model, fields, mode, context)
    var x = decomp_input(source, "FastICA", context)
    var n = Int(py=x.shape[0])
    var width = Int(py=x.shape[1])
    var held = _ica_hold(model, fields, entries, mode, context,
                         _ICA_READS_INVERSE if inverse else _ICA_READS_TRANSFORM)
    # The output's width: the held matrix's rows (components_ n_components_ x cols, mixing_ cols x n_components_).
    var matrix_key = String("mixing_") if inverse else String("components_")
    var rows = Int(py=py_get(fields, PythonObject(matrix_key)).shape[0])
    var out = decomp_f32(Python.tuple(n, rows), context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, width)
    call.dst = MemberMatrix(Int(py=classical_address(out)), n, rows)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = x
        _ = held.keeper
        raise released_error^
    _ = x
    _ = held.keeper
    return out


# ================================================================ THE PUBLIC DOOR: FactorAnalysis
# (lane typed-core-L5, wave 4b.) The public FactorAnalysis operations of bindings/decomp_native_door.mojo are
# UNPACK -> member_call -> PACK over this family's member (core/xdecomp_member.mojo kind 8) with THE VIEW HOLD.
# UNPACK keeps the old door's admissions, refusals and their order (bindings/fa_native_unpack.mojo `fa_fit` /
# `fa_query`, deleted; recoverable at f934134960); RUN is the member (the same FAFitRequest / FAQueryRequest
# through the same x_decomp table entry; get_covariance / get_precision are TRANSFORM with MEMBER_DERIVED).
#
# THE BLOCK LIST: components_ -> XDECOMP_BLOCK_COMPONENTS, noise_variance_ -> XDECOMP_BLOCK_COMPONENTS + 1 (1-D),
# mean_ -> XDECOMP_BLOCK_COMPONENTS + 2 (1-D): views, all compared (every query reads all three). loglike_, n_iter_,
# fit_loop_, n_features_in_ are written once at fit and read by no query: not words.


def _fa_keys(fields: PythonObject) raises -> List[Int]:
    """The compared views' keys (THE OBJECT KEY): components_, noise_variance_, mean_."""
    var keys = List[Int](capacity=6)
    _held_field_key(keys, py_get(fields, "components_"))
    _held_field_key(keys, py_get(fields, "noise_variance_"))
    _held_field_key(keys, py_get(fields, "mean_"))
    return keys^


def _fa_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point components_,
    noise_variance_ and mean_ at views of its blocks; `fit`: also loglike_, n_iter_, fit_loop_ and n_features_in_,
    in the old door's order. Returns the owner. Used by fit and by the hold's import fallback (the re-point)."""
    var call = MemberCall(plan.route, state)
    var count = 0
    var features = 0
    var iterations = 0
    var loop_ns = 0
    var loglike = PythonObject(None)
    var addresses = List[Int](length=3, fill=0)
    try:
        var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        count = Int(scalars[0])
        features = Int(scalars[1])
        iterations = Int(scalars[2])
        loop_ns = Int(scalars[3])
        if fit:
            loglike = Python.list()
            for k in range(4, scalars_view.rows * scalars_view.cols):  # driver-loop: the EM log-likelihoods
                _ = py_call(loglike.append, PythonObject(scalars[k]))
        for block in range(3):  # driver-loop: the three fitted blocks
            addresses[block] = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + block).data
    except error:
        member_free(plan, call)
        raise error^
    var owner = member_held_object_keep(model, entries, context, entries, plan, state, List[Float64]())
    var output = context["output_context"]
    var components = member_view_array(owner, addresses[0], count, features, "<f4", output)
    var noise = member_view_array(owner, addresses[1], features, 0, "<f4", output)
    var mean = member_view_array(owner, addresses[2], features, 0, "<f4", output)
    var keys = List[Int](capacity=6)
    member_held_key(keys, components, addresses[0])
    member_held_key(keys, noise, addresses[1])
    member_held_key(keys, mean, addresses[2])
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, "components_", components)
    py_setitem(fields, "noise_variance_", noise)
    py_setitem(fields, "mean_", mean)
    if fit:
        py_setitem(fields, "loglike_", loglike)
        py_setitem(fields, "n_iter_", PythonObject(iterations))
        var loop = FitLoop(iterations, loop_ns, True)
        py_setitem(fields, "fit_loop_", Python.tuple(PythonObject(loop.iterations), PythonObject(loop.milliseconds())))
        py_setitem(fields, "n_features_in_", PythonObject(features))
    return owner


def fa_public_fit(model: PythonObject, source: PythonObject, transform: Bool, context: PythonObject) raises -> PythonObject:
    """`FactorAnalysis.fit(X)` (the model) / `fit_transform(X)` (`_Base.fit_transform`: fit, then the
    transform of the X the fit admitted, one conversion): UNPACK as the old door, a NEW member state fitted,
    PACK as views."""
    var fields = py_fields(model)
    decomp_set_mode(fields, context)
    _fa_options(fields)
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var entries = decomp_entries_routed(model, fields, mode, context)
    var x = decomp_input(source, "FactorAnalysis", context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var plan = _table_public_plan(model, XDECOMP_KIND_FA, XDECOMP_FA_PARAM_COUNT, entries, mode, context)
    plan.params = _fa_words(fields)
    var x_address = Int(py=classical_address(x))  # before NEW: no raise between NEW and the try (round 3 safety)
    var call = member_new(plan)
    call.x = MemberMatrix(x_address, n, d)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = x
        _ = entries
        member_free(plan, call)
        raise error^
    var state = call.state
    var owner = _fa_pack_views(model, fields, context, plan, state, entries, True)
    if not transform:
        _ = x
        return model
    # fit_transform: the old door's second step (its transform), on the held state
    var count = Int(py=fields["components_"].shape[0])
    var out = decomp_f32(Python.tuple(n, count), context)
    var query = MemberCall(plan.route, state)
    query.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    query.dst = MemberMatrix(Int(py=classical_address(out)), n, count)
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_TRANSFORM, query)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = owner
        _ = x
        raise released_error^
    _ = x
    _ = owner
    return out


def _fa_hold(model: PythonObject, fields: PythonObject, entries: PythonObject, mode: PythonObject,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when components_, noise_variance_ and mean_ are still its views;
    else the fields imported ONCE into a new state (`_fa_state_read`, as the old queries read them), kept, and
    re-pointed to its views."""
    var held = member_held_object_view(model, entries, context, _fa_keys(fields), List[Float64]())
    if held.published:
        return held^
    var plan = _table_public_plan(model, XDECOMP_KIND_FA, XDECOMP_FA_PARAM_COUNT, entries, mode, context)
    var state = _fa_state_read(model, fields, context, plan)
    var owner = _fa_pack_views(model, fields, context, plan, state, entries, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def fa_public_query(model: PythonObject, source: PythonObject, op: Int, context: PythonObject) raises -> PythonObject:
    """transform (0) / get_covariance (1) / get_precision (2) / score_samples (3) / score (4), RUN by the held
    state (the member's `_query_fa` with the door's broadcast refusal; `_derived_fa` for 1 and 2)."""
    var fields = py_fields(model)
    decomp_check(model, fields, "components_")
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var entries = decomp_entries_routed(model, fields, mode, context)
    var derived = not fa_reads_x(op)
    # The hold BEFORE X (round 2, behaviour): the old `fa_query` (f2ed0dbf1e bindings/fa_native_unpack.mojo
    # :156-166) admitted components_, noise_variance_ and mean_ before X, so a bad fitted field beside a bad X
    # raised the field's refusal; since the hold (wave 4b) X was admitted first. A hit refuses nothing.
    var held = _fa_hold(model, fields, entries, mode, context)
    var x = PythonObject(None)
    var n = 0
    var width = 0
    if not derived:
        x = decomp_input(source, "FactorAnalysis", context)
        n = Int(py=x.shape[0])
        width = Int(py=x.shape[1])
    var shape = fields["components_"].shape
    # RUN's output plan (x_decomp/fa_native_run.mojo, the old door's): none (score), a matrix or a vector
    var plan = fa_query_plan(op, n, Int(py=shape[1]), Int(py=shape[0]))
    var out = PythonObject(None)
    var call = MemberCall(held.plan.route, held.state)
    var operation = MEMBER_OP_TRANSFORM
    if plan.out == FA_OUT_MATRIX:
        out = decomp_f32(Python.tuple(plan.rows, plan.cols), context)
        call.dst = MemberMatrix(Int(py=classical_address(out)), plan.rows, plan.cols)
    elif plan.out != FA_OUT_NONE:
        out = decomp_f32(Python.tuple(plan.rows), context)
        call.dst = MemberMatrix(Int(py=classical_address(out)), plan.rows, 1)
        operation = MEMBER_OP_SCORE_SAMPLES
    else:
        operation = MEMBER_OP_SCORE
    if derived:
        call.block = op
        call.flags = MEMBER_DERIVED
    else:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, width)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, operation, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = x
        _ = held.keeper
        raise released_error^
    _ = x
    _ = held.keeper
    if plan.out == FA_OUT_NONE:
        return PythonObject(call.value)
    return out


# ---------------------------------------------------------------- THE PUBLIC DOOR: NMF (wave 4c)
# UNPACK -> member_call -> PACK over the XDecomp member with the view hold, as FastICA / FactorAnalysis. The old
# door (bindings/nmf_native_door.mojo `nmf_fit_transform` / `nmf_fit` / `nmf_transform` / `nmf_inverse_transform`
# / `_run`, deleted here; its typed readers stay there) read its parameters in this order, which UNPACK keeps:
# X (deferred finite), beta/solver, init, [W, H, the custom shape check] or [n_components, the init word, the
# nndsvd bound], random_state, the connection (the estimator's route: a hit is one record read), alpha_W/alpha_H/
# l1_ratio, max_iter, shuffle, tol. The plan key of the hold is the connection's provider pin (a changed device or
# mode is a new connection, so a miss); the plan is resolved once per route (`_nmf_public_plan`).

comptime _NMF_WORDS = MutPointer[Float64, MutUntrackedOrigin]


def _nmf_settings(fields: PythonObject, seed: Int, solver: Int, beta: Float64, context: PythonObject,
    words: _NMF_WORDS) raises:
    """NEW words [3] .. [11] (core/xdecomp_member.mojo NMF), read as the old door's `_regs` and `_run` read them,
    after the connection: alpha_W, alpha_H ('same'), l1_ratio, max_iter, shuffle, tol."""
    var nk = nmf_keys()
    var alpha_h = py_item(fields, nk[].k_alpha_H)
    var a_w = nmf_float(py_item(fields, nk[].k_alpha_W), context)
    decomp_scalar_admit(alpha_h, context)
    var a_h = a_w if decomp_name(alpha_h, "same") else nmf_float(alpha_h, context)
    var l1 = nmf_float(py_item(fields, nk[].k_l1_ratio), context)
    words[5] = Float64(nmf_int(py_item(fields, nk[].k_max_iter), context))
    words[10] = 1.0 if nmf_truth(py_item(fields, nk[].k_shuffle), context) else 0.0
    words[6] = nmf_float(py_item(fields, nk[].k_tol), context)
    words[3] = Float64(solver)
    words[4] = beta
    words[7] = a_w
    words[8] = a_h
    words[9] = l1
    words[11] = Float64(seed)


def _nmf_public_plan(model: PythonObject, connection: Int, provider: PythonObject, mode: PythonObject,
    context: PythonObject) raises -> MemberPlan:
    """The member plan of the estimator's NMF connection: the one its held state was made with (a refit resolves
    nothing), else built ONCE here from the connection (`_nmf_member_route`, the device of its kept route)."""
    var prior = member_held_route_plan(model, provider, context)
    if prior.published:
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var hit = decomp_route_hit(model, mode, context)
    var owner = MemberOwner()
    owner.plan.route = _nmf_member_route(connection, hit.route.device if hit.found else 0)
    var plan = owner.plan.copy()
    plan.family = MEMBER_FAMILY_XDECOMP
    plan.kind = XDECOMP_KIND_NMF
    plan.member = member_resolve_family(MEMBER_FAMILY_XDECOMP, plan.route)
    return plan^


def _nmf_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    provider: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point components_ at a view
    of its block; `fit`: also n_components_, n_iter_, fit_loop_, n_features_in_ and reconstruction_err_, in the old
    door's order. Returns the owner. Used by fit and by the hold's import fallback (the re-point)."""
    var nk = nmf_keys()
    var call = MemberCall(plan.route, state)
    var count = 0
    var features = 0
    var iterations = 0
    var residual = Float64(0.0)
    var loop_ns = 0
    var address = 0
    try:
        var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        count = Int(scalars[0])
        features = Int(scalars[1])
        iterations = Int(scalars[2])
        residual = scalars[3]
        loop_ns = Int(scalars[4])
        address = _export(plan, call, XDECOMP_BLOCK_COMPONENTS).data
    except error:
        member_free(plan, call)
        raise error^
    var owner = member_held_object_keep(model, provider, context, provider, plan, state, List[Float64]())
    var components = member_view_array(owner, address, count, features, "<f4", py_item(context, nk[].k_output_context))
    var keys = List[Int](capacity=2)
    member_held_key(keys, components, address)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, nk[].k_components_, components)
    if fit:
        py_setitem(fields, nk[].k_n_components_, PythonObject(count))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(iterations))
        # `fit_loop_`: (n_iter_, the solver loop's milliseconds), packed once per fit
        var loop = FitLoop(iterations, loop_ns, True)
        py_setitem(fields, nk[].k_fit_loop_, Python.tuple(PythonObject(loop.iterations),
            PythonObject(loop.milliseconds())))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
        py_setitem(fields, nk[].k_reconstruction_err_, PythonObject(residual))
    return owner


def nmf_public_fit_transform(model: PythonObject, source: PythonObject, w_given: PythonObject,
    h_given: PythonObject, publish_w: Bool, context: PythonObject) raises -> PythonObject:
    """`NMF.fit_transform(X, W=None, H=None)`: W of the fit itself, written by the ONE fit call (`publish_w`;
    `fit` passes False: W stays the member's scratch, None is returned). UNPACK as the old door, a NEW member
    state fitted (init='custom': W and H by address, as the door's request read them), PACK as views."""
    var nk = nmf_keys()
    var fields = py_fields(model)
    decomp_set_mode(fields, context)
    # TOMBSTONE: NMF admission host scan of a borrowed X deleted 2026-11-09 by lane a8d-device-x-decomp-manifold; code recoverable at 0ce88411d3.
    # Restore: experiments/removed/A8D_DECOMP_MANIFOLD_HOST_FINITE.patch.
    var admitted = decomp_admit(source, "NMF", context, defer_finite=True)
    var n = admitted.rows
    var d = admitted.cols
    var options = nmf_validate(fields, context)
    var init_value = py_item(fields, nk[].k_init)
    decomp_scalar_admit(init_value, context)
    var words = List[Float64](length=XDECOMP_NMF_PARAM_COUNT, fill=-1.0)
    words[0] = Float64(XDECOMP_KIND_NMF)
    var nc: Int
    var w_pin = PythonObject(None)
    var h_pin = PythonObject(None)
    var w_view = MemberMatrix()
    var h_view = MemberMatrix()
    if decomp_name(init_value, "custom"):
        var wm = decomp_admit(w_given, "NMF", context)
        var hm = decomp_admit(h_given, "NMF", context)
        nc = nmf_check_custom(n, d, wm.rows, wm.cols, hm.rows, hm.cols)  # RUN (the member repeats it)
        words[2] = Float64(NMF_INIT_GIVEN)
        w_view = MemberMatrix(wm.address, wm.rows, wm.cols)
        h_view = MemberMatrix(hm.address, hm.rows, hm.cols)
        w_pin = wm.array
        h_pin = hm.array
    else:
        var requested = py_item(fields, nk[].k_n_components)
        decomp_scalar_admit(requested, context)
        var given_auto = requested is None or decomp_name(requested, "auto")
        # The requested int is read (and admitted) only when it is not None/'auto', as the old conditional did.
        var requested_count = 0
        if not given_auto:
            requested_count = nmf_int(requested, context)
        nc = nmf_components(given_auto, requested_count, d)  # RUN
        words[1] = -1.0 if given_auto else Float64(requested_count)
        # UNPACK reads the initialization word; an unknown name is refused in its repr, the rest is RUN.
        var word = NMF_INIT_WORD_UNKNOWN
        if not nmf_truth(init_value, context):
            word = NMF_INIT_WORD_DEFAULT
        elif decomp_name(init_value, "random"):
            word = NMF_INIT_RANDOM
        elif decomp_name(init_value, "nndsvd"):
            word = NMF_INIT_NNDSVD
        elif decomp_name(init_value, "nndsvda"):
            word = NMF_INIT_NNDSVDA
        elif decomp_name(init_value, "nndsvdar"):
            word = NMF_INIT_NNDSVDAR
        if word == NMF_INIT_WORD_UNKNOWN:
            raise Error("init=" + decomp_scalar_repr(init_value, context) + " is not supported here (random, nndsvd, nndsvda, nndsvdar)")
        # RUN, at the old door's stage (the default route and the nndsvd bound); the member repeats it on the word
        _ = nmf_fit_init(word, nc, n, d)
        words[2] = Float64(word)
    var seed = nmf_seed(py_item(fields, nk[].k_random_state))
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var connection = nmf_route(model, fields, mode, context, NMF_CAP_FIT, "x_decomp_nmf_fit")
    _nmf_settings(fields, seed, options.solver, options.beta, context,
        _NMF_WORDS(unsafe_from_address=Int(words.unsafe_ptr())))
    var provider = NMF_PROVIDER_PINS.get_or_create_ptr()[].providers[connection]
    var plan = _nmf_public_plan(model, connection, provider, mode, context)
    plan.params = words^
    var w = PythonObject(None)
    # NEW-TO-KEEP (round 3 safety): W allocated and its address read before NEW, so no raise between NEW and the
    # try leaks the state (same allocation, still before the fit)
    var w_address = 0
    if publish_w:
        w = classical_typed_native(nmf_output_shape(n, nc), "<f4", py_item(context, nk[].k_output_context))
        w_address = nmf_address(w, context)
    var call = member_new(plan)
    call.x = MemberMatrix(admitted.address, n, d)
    call.y = w_view
    call.weights = h_view
    call.flags = MEMBER_X_FINITE if admitted.finite else 0
    if publish_w:
        call.fit_output = MEMBER_OP_TRANSFORM
        call.dst = MemberMatrix(w_address, n, nc)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = admitted
        _ = w
        _ = h_pin
        _ = w_pin
        member_free(plan, call)
        raise error^
    # Re-admit model namespace keys after the GIL release, before publishing fit attributes (the old door's).
    lifecycle_admit_fields(fields)
    var state = call.state
    _ = _nmf_pack_views(model, fields, context, plan, state, provider, True)
    _ = w_pin
    _ = h_pin
    _ = admitted^
    return w


def nmf_public_fit(model: PythonObject, source: PythonObject, params: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`NMF.fit(X, y=None, **params)`: the keyword names refused as the old door's `nmf_fit` did, then
    `nmf_public_fit_transform` with W kept as the member's scratch. Returns the model."""
    var nk = nmf_keys()
    var b = builtin_types()
    if py_type(params) is not b[].t_dict:
        raise Error("TypeError: NMF fit keywords require a native dictionary")
    var keys = py_call(b[].t_list, params)
    for k in range(len(keys)):  # driver-loop: the caller's keyword names
        if py_type(keys[k]) is not b[].t_str:
            raise Error("TypeError: NMF fit keywords require native string names")
        var key = String(keys[k])
        if key != "W" and key != "H" and key != "y":
            raise Error("TypeError: fit_transform() got an unexpected keyword argument " + decomp_scalar_repr(keys[k], context))
    _ = nmf_public_fit_transform(model, source, py_get(params, nk[].k_W), py_get(params, nk[].k_H), False, context)
    return model


def _nmf_hold(model: PythonObject, fields: PythonObject, connection: Int, mode: PythonObject, words_at: Int,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when components_ is still its view and the connection's provider is
    the one it was made for; else components_ imported ONCE into a new state (`_nmf_state`), kept, and re-pointed
    to its view. `words_at`: the transform's current setting words (0: none read, an inverse_transform)."""
    var nk = nmf_keys()
    var provider = NMF_PROVIDER_PINS.get_or_create_ptr()[].providers[connection]
    var keys = List[Int](capacity=2)
    _held_field_key(keys, py_get(fields, nk[].k_components_))
    var held = member_held_object_view(model, provider, context, keys, List[Float64]())
    if held.published:
        return held^
    var plan = _nmf_public_plan(model, connection, provider, mode, context)
    var params = List[Float64](length=XDECOMP_NMF_PARAM_COUNT, fill=-1.0)
    if words_at != 0:
        var current = _NMF_WORDS(unsafe_from_address=words_at)
        for index in range(XDECOMP_NMF_PARAM_COUNT):  # driver-loop: twelve setting words, once per import
            params[index] = current[index]
    params[0] = Float64(XDECOMP_KIND_NMF)
    plan.params = params^
    var state = _nmf_state(fields, context, plan, True)
    var owner = _nmf_pack_views(model, fields, context, plan, state, provider, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def nmf_public_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`NMF.transform(X)`: the solver with H fixed, RUN by the held state with the CURRENT settings (read per call
    as the old door read them, handed over as the call's parameter words: no import when they change)."""
    var nk = nmf_keys()
    var fields = py_fields(model)
    decomp_check(model, fields, "components_")
    var admitted = decomp_admit(source, "NMF", context, defer_finite=True)
    nmf_check_features(admitted.cols, nmf_int(decomp_attr(model, fields, "n_features_in_"), context))  # RUN
    var options = nmf_validate(fields, context)
    var seed = nmf_seed(py_item(fields, nk[].k_random_state))
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var connection = nmf_route(model, fields, mode, context, NMF_CAP_FIT, "x_decomp_nmf_fit")
    # the twelve words on this frame (no heap): [0] kind, [1] [2] unused by a transform
    var words = Array[Float64, XDECOMP_NMF_PARAM_COUNT](fill=-1.0)
    words[0] = Float64(XDECOMP_KIND_NMF)
    var words_at = Int(words.unsafe_ptr())
    _nmf_settings(fields, seed, options.solver, options.beta, context, _NMF_WORDS(unsafe_from_address=words_at))
    var held = _nmf_hold(model, fields, connection, mode, words_at, context)
    var rows = admitted.rows
    var nc = Int(py=py_get(fields, nk[].k_components_).shape[0])
    var w = classical_typed_native(nmf_output_shape(rows, nc), "<f4", py_item(context, nk[].k_output_context))
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(admitted.address, rows, admitted.cols)
    call.dst = MemberMatrix(nmf_address(w, context), rows, nc)
    call.params = words_at
    call.param_count = XDECOMP_NMF_PARAM_COUNT
    call.flags = MEMBER_X_FINITE if admitted.finite else 0
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = admitted
        _ = w
        _ = held.keeper
        raise released_error^
    lifecycle_admit_fields(fields)
    _ = words[0]
    _ = admitted^
    _ = held.keeper
    return w


def nmf_public_inverse(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`NMF.inverse_transform(W)`: W H, RUN by the held state (the member's inverse with the door's gemm check)."""
    var nk = nmf_keys()
    var fields = py_fields(model)
    decomp_check(model, fields, "components_")
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var connection = nmf_route(model, fields, mode, context, NMF_CAP_INVERSE, "x_decomp_nmf_inverse")
    var w = decomp_admit(source, "NMF", context)
    var held = _nmf_hold(model, fields, connection, mode, 0, context)
    var features = Int(py=py_get(fields, nk[].k_components_).shape[1])
    var dst = classical_typed_native(nmf_output_shape(w.rows, features), "<f4", py_item(context, nk[].k_output_context))
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(w.address, w.rows, w.cols)
    call.dst = MemberMatrix(nmf_address(dst, context), w.rows, features)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_INVERSE_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = w
        _ = held.keeper
        _ = dst
        raise released_error^
    _ = w^
    _ = held.keeper
    return dst


# ================================================================ THE PUBLIC DOOR: MinCovDet / EllipticEnvelope (wave 5)
# (lane typed-core-L5, wave 5.) fit / fit_predict / score / mahalanobis / get_precision / score_samples /
# decision_function / predict of bindings/mcd_native_door.mojo are UNPACK -> member_call -> PACK over this family's
# member (kind 14: the same core/mcd_run.mojo steps over the same x_decomp kit: mcd_fit_run, mcd_mahal,
# mcd_score_run, mcd_labels_run). The old door (`mcd_fit`, `mcd_operation`'s queries, `_fitted`, `_support_pack`,
# `_labels_pack`; recoverable at the parent of the switch commit) read X, the options and the fitted location_ /
# _precision per call (admitted, or served frozen from the model's resident record on a device image). Here the
# same reads in the same order fill the member's words (h computed in UNPACK as the old door did:
# XDECOMP_MCD_SUPPORT_GIVEN); the float32 fitted arrays are VIEWS of the state's blocks (were six fresh copies;
# the two '<u1' supports stay copies: another dtype), held by the estimator's owner (THE VIEW HOLD keyed on
# location_ and _precision, the two the queries read; offset_ read per call where the old door read it and handed
# over as the call's word). On a device route location_ / _precision are frozen at the first query that uploads
# them, as the old door froze them (`_query_freeze`), and re-tested finite in the member where the old door
# admitted them (MEMBER_STATE_UNTESTED).


def _mcd_unfilled(shape: PythonObject, count: Int, context: PythonObject) raises -> PythonObject:
    """The old door's `decomp_kit_out_shape` output: a float32 Array of `shape` over an unfilled store (the member
    writes every word), in the NumPy-free output context."""
    var nk = mcd_keys()
    return classical_wrap_layout(native_array_unfilled(String("f"), count),
        NativeArrayLayout(native_shape_unpack(shape), 4), "<f4", py_item(context, nk[].k_output_context))


def _mcd_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, envelope: Bool, fit: Bool, location_stood: Bool) raises -> PythonObject:
    """`location_stood` (get_precision's import found no admissible location_): location_ is left as the user's
    field, keyed as it is and pinned, and the state carries the word [_MCD_READS_PRECISION] (`_mcd_hold`).
    PACK AS VIEWS: `state` to the estimator's held owner (one record write). `fit`: the old `mcd_fit` PACK in its
    order (raw_location_, raw_covariance_, raw_support_, location_, covariance_, _precision, precision_ (the same
    object, or None without store_precision), support_, dist_, n_features_in_, offset_ for an EllipticEnvelope),
    the float32 arrays views of the state's blocks, the supports '<u1' copies. Not `fit` (the import fallback):
    location_ and _precision re-pointed (precision_ too when it was the same object as _precision). Returns the
    owner."""
    var nk = mcd_keys()
    var call = MemberCall(plan.route, state)
    var scalars_view = MemberMatrix()
    var blocks = List[MemberMatrix]()
    var held_words = List[Float64]()
    var left_location = PythonObject(None)
    var pins = entries
    try:
        scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        var last = 8 if fit else 2
        for k in range(last):  # driver-loop: the fitted blocks (eight at a fit, the two queried at an import)
            blocks.append(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + k))
        if location_stood:
            # the owner's pins, inside the try (round 3 safety, NEW-TO-KEEP: a raise here frees the state)
            held_words.append(Float64(_MCD_READS_PRECISION))
            left_location = py_get(fields, nk[].k_location_)
            pins = Python.tuple(entries, left_location)
    except error:
        member_free(plan, call)
        raise error^
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var p = Int(scalars[0])
    var owner = member_held_object_keep(model, entries, context, pins, plan, state, held_words^)
    var output = py_item(context, nk[].k_output_context)
    var location = member_view_array(owner, blocks[0].data, p, 0, "<f4", output)
    var precision = member_view_array(owner, blocks[1].data, p, p, "<f4", output)
    var keys = List[Int](capacity=4)
    if location_stood:
        _held_field_key(keys, left_location)
    else:
        member_held_key(keys, location, blocks[0].data)
    member_held_key(keys, precision, blocks[1].data)
    member_held_view_identify(owner, keys, List[Int]())
    if not fit:
        var previous = py_get(fields, nk[].k__precision)
        if not location_stood:
            _prior_frozen_keep(location, fields, nk[].k_location_, fit)
            py_setitem(fields, nk[].k_location_, location)
        _prior_frozen_keep(precision, fields, nk[].k__precision, fit)
        py_setitem(fields, nk[].k__precision, precision)
        if previous is not None and py_get(fields, nk[].k_precision_) is previous:
            py_setitem(fields, nk[].k_precision_, precision)
        return owner
    var n = blocks[5].rows * blocks[5].cols
    py_setitem(fields, nk[].k_raw_location_, member_view_array(owner, blocks[2].data, p, 0, "<f4", output))
    py_setitem(fields, nk[].k_raw_covariance_, member_view_array(owner, blocks[3].data, p, p, "<f4", output))
    py_setitem(fields, nk[].k_raw_support_, _mcd_support(blocks[6], context))
    py_setitem(fields, nk[].k_location_, location)
    py_setitem(fields, nk[].k_covariance_, member_view_array(owner, blocks[4].data, p, p, "<f4", output))
    py_setitem(fields, nk[].k__precision, precision)
    py_setitem(fields, nk[].k_precision_, precision if Bool(py=py_item(fields, nk[].k_store_precision)) else PythonObject(None))
    py_setitem(fields, nk[].k_support_, _mcd_support(blocks[7], context))
    py_setitem(fields, nk[].k_dist_, member_view_array(owner, blocks[5].data, n, 0, "<f4", output))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(p))
    if envelope:
        py_setitem(fields, nk[].k_offset_, PythonObject(scalars[2]))
    return owner


def mcd_public_fit(model: PythonObject, source: PythonObject, envelope: Bool, predict: Bool,
    context: PythonObject) raises -> PythonObject:
    """`MinCovDet.fit(X)` / `EllipticEnvelope.fit(X)` (the model) and `fit_predict(X)` (`predict`: the int32 labels
    of the fit's own distances, written by the FIT call): the old `mcd_fit`'s reads in its order, one member FIT into
    a NEW state, PACK as views. The contamination check stays the caller's (bindings/mcd_native_door.mojo)."""
    var nk = mcd_keys()
    var bt = builtin_types()
    var fields = py_fields(model)
    var mode = kit_mode(py_item(fields, nk[].k_numeric_mode), context)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    var entries = decomp_entries_routed(model, fields, mode, context)
    var plan = _kit_public_plan(model, XDECOMP_KIND_ENVELOPE, XDECOMP_ENVELOPE_PARAM_COUNT, entries, mode, context)
    var x = kit_input(source, "X", context)
    var n = Int(py=x.shape[0])
    var p = Int(py=x.shape[1])
    mcd_check_samples(n, p)  # RUN: the sample-count refusal
    var seed = kit_seed(py_item(fields, nk[].k_random_state))
    py_setitem(fields, nk[].k__seed, seed)
    py_setitem(fields, nk[].k__draws, PythonObject(0))
    # support_fraction as a typed word; RUN decides h, Python's own `int(fraction * n)` only where RUN cannot
    var fraction = py_item(fields, nk[].k_support_fraction)
    var kind = MCD_FRACTION_NONE
    var fraction_word = Float64(0.0)
    if fraction is not None:
        kind = MCD_FRACTION_OTHER
        if py_type(fraction) is bt[].t_float:
            kind = MCD_FRACTION_FLOAT
            fraction_word = Float64(py=fraction)
    var h = mcd_support_size(n, p, kind, fraction_word)
    if h < 0:
        h = decomp_int(fraction * PythonObject(n))
    var seed_word = decomp_seed_word(seed)
    var assume_centered = Bool(py=py_item(fields, nk[].k_assume_centered))
    var contamination = decomp_float(py_item(fields, nk[].k_contamination)) if envelope else 0.0
    var words = List[Float64](length=XDECOMP_ENVELOPE_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_ENVELOPE)
    words[1] = Float64(h)
    words[2] = Float64(seed_word)
    words[3] = 1.0 if assume_centered else 0.0
    words[4] = contamination
    plan.params = words^
    var labels = PythonObject(None)
    var x_address = Int(py=classical_address(x))  # before NEW: no raise between NEW and the try (round 3 safety)
    var call = member_new(plan)
    call.x = MemberMatrix(x_address, n, p)
    call.flags = XDECOMP_MCD_SUPPORT_GIVEN
    var py = Python()
    try:
        if predict:
            labels = mcd_typed(n, "<i4", "i", 4, context)
            call.fit_output = MEMBER_OP_PREDICT
            call.dst = MemberMatrix(Int(py=labels._addr), n, 1, MEMBER_I32)
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = x
        _ = entries
        _ = labels
        member_free(plan, call)
        raise error^
    var owner = _mcd_pack_views(model, fields, context, plan, call.state, entries, envelope, True, False)
    _ = x
    _ = owner
    if not predict:
        return model
    return labels


def _mcd_hold(model: PythonObject, fields: PythonObject, entries: PythonObject, mode: PythonObject, envelope: Bool,
    context: PythonObject, reads: Int) raises -> MemberHeldView:
    """THE VIEW HOLD: the held state when location_ and _precision are still its views (for this route's table);
    else both imported ONCE (`_mcd_state_read`, as the `reads` caller's old door read them; offset_ is the call's
    word, so its absence refuses nothing here), kept and re-pointed to the new state's views."""
    var nk = mcd_keys()
    var keys = List[Int](capacity=4)
    _held_field_key(keys, py_get(fields, nk[].k_location_))
    _held_field_key(keys, py_get(fields, nk[].k__precision))
    var held = member_held_object_view(model, entries, context, keys, List[Float64]())
    if held.published:
        return held^
    # a state get_precision imported with a stand-in location_ serves get_precision only (its word [reads])
    var partial_words: List[Float64] = [Float64(reads)]
    held = member_held_object_view(model, entries, context, keys, partial_words)
    if held.published:
        return held^
    var plan = _kit_public_plan(model, XDECOMP_KIND_ENVELOPE, XDECOMP_ENVELOPE_PARAM_COUNT, entries, mode, context)
    plan.params[4] = 1.0 if envelope else 0.0  # the member's EllipticEnvelope marker (no fit reads it here)
    var location_stood = False
    var state = _mcd_state_read(fields, context, plan, reads, location_stood)
    held.keeper = _mcd_pack_views(model, fields, context, plan, state, entries, envelope, False, location_stood)
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def mcd_public_query(model: PythonObject, source: PythonObject, operation: Int, envelope: Bool,
    context: PythonObject) raises -> PythonObject:
    """score / mahalanobis / get_precision (MinCovDet and EllipticEnvelope), score_samples / decision_function /
    predict (EllipticEnvelope): the old `mcd_operation` query (the fitted check, the route, X, the fitted operands,
    offset_ where it read it), RUN by the held state."""
    var nk = mcd_keys()
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k__precision):
        raise Error("RuntimeError: " + String(py=py_type(model).__name__) + " is not fitted; call fit first")
    var mode = py_get(fields, nk[].k_numeric_mode_)
    var entries = decomp_entries_routed(model, fields, mode, context)
    var py = Python()
    if operation == MCD_OPN_GET_PRECISION:
        # the old get_precision ran with no query model: _precision admitted every call (MEMBER_STATE_UNTESTED),
        # never frozen, never uploaded
        var held = _mcd_hold(model, fields, entries, mode, envelope, context, _MCD_READS_PRECISION)
        var p = Int(py=py_item(fields, nk[].k__precision).shape[0])
        var out = _mcd_unfilled(Python.tuple(p, p), p * p, context)
        var call = MemberCall(held.plan.route, held.state)
        call.flags = MEMBER_DERIVED | MEMBER_STATE_UNTESTED
        call.block = 1
        call.dst = MemberMatrix(Int(py=classical_address(out)), p, p)
        try:
            with GILReleased(py):
                _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fields
            _ = out
            _ = held.keeper
            _ = entries
            _ = mode
            raise released_error^
        _ = held.keeper
        return out
    var x = kit_input(source, "X", context)
    var n = Int(py=x.shape[0])
    var held = _mcd_hold(model, fields, entries, mode, envelope, context, _MCD_READS_X)
    var flags = held.plan.route.flags
    if (flags & XDECOMP_ROUTE_KIT_RESIDENT) != 0 and (flags & XDECOMP_ROUTE_POOL) != 0:
        # the member keeps their device copies (`_kit_operand`): frozen at the first query, as the old door
        _query_freeze(py_item(fields, nk[].k_location_))
        _query_freeze(py_item(fields, nk[].k__precision))
    var offset = Array[Float64, 1](fill=0.0)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, Int(py=x.shape[1]))
    call.flags = MEMBER_STATE_UNTESTED
    var out = PythonObject(None)
    var op = MEMBER_OP_SCORE
    if operation == MCD_OPN_SCORE:
        # the MinCovDet method on either class's state (`MinCovDet.score(envelope, X)` too), as the old door
        call.flags |= XDECOMP_MCD_MAHALANOBIS
    if operation == MCD_OPN_DECISION_FUNCTION or operation == MCD_OPN_PREDICT:
        offset[0] = Float64(py=py_item(fields, nk[].k_offset_))  # read here, as the old door
        call.params = Int(offset.unsafe_ptr())
        call.param_count = 1
    if operation == MCD_OPN_PREDICT:
        op = MEMBER_OP_PREDICT
        out = mcd_typed(n, "<i4", "i", 4, context)
        call.dst = MemberMatrix(Int(py=out._addr), n, 1, MEMBER_I32)
    elif operation != MCD_OPN_SCORE:
        if operation == MCD_OPN_MAHALANOBIS:
            op = MEMBER_OP_SCORE_SAMPLES
            call.flags |= XDECOMP_MCD_MAHALANOBIS
        elif operation == MCD_OPN_SCORE_SAMPLES:
            op = MEMBER_OP_SCORE_SAMPLES
        elif operation == MCD_OPN_DECISION_FUNCTION:
            op = MEMBER_OP_DECISION
        else:
            raise Error("unknown native MinCovDet operation")
        out = _mcd_unfilled(Python.tuple(n), n, context)
        call.dst = MemberMatrix(Int(py=classical_address(out)), n, 1)
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, op, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = x
        _ = held.keeper
        raise released_error^
    var value = call.value
    _ = offset[0]
    _ = x
    _ = held.keeper
    if operation == MCD_OPN_SCORE:
        return PythonObject(value)
    return out


# ================================================================ THE PUBLIC DOOR: LatentDirichletAllocation (wave 5)
# (lane typed-core-L5, wave 5.) `fit` / `fit_transform` / `partial_fit` / `transform` / `score` / `perplexity` of
# bindings/decomp_native_door.mojo are UNPACK -> member_call -> PACK over this family's member (kind 15: the same
# LDARequest through the same x_decomp table entry, `lda_call`). The old door (bindings/lda_native_door.mojo
# `lda_fit`, `lda_partial_fit`, `lda_query`, `lda_project`, `_run`; recoverable at the parent of the switch commit)
# read every word from the estimator on every call and wrote two new arrays per fit and per partial_fit. Here the
# same reads in the same order fill the member's words: the NEW words at fit, THE CALL'S WORDS of a query or a
# partial_fit (core/xdecomp_member.mojo XDECOMP_LDA_CALL_WORDS: a set_params between calls needs no import);
# components_ and exp_dirichlet_component_ are VIEWS of the state's two blocks (were two new arrays: the same
# count), held by the estimator's owner (THE VIEW HOLD keyed on their two addresses, re-pointed after an import),
# and re-tested finite per call in the member as the old door's admission scanned them (MEMBER_STATE_UNTESTED).
# partial_fit fits a NEW state from the previous one (MEMBER_OP_PARTIAL_FIT), as the old door made two new arrays,
# so an array the user still holds keeps its words.

comptime _LDA_READS_FIT = 0
comptime _LDA_READS_PARTIAL = 1
comptime _LDA_READS_QUERY = 2


def _lda_words(model: PythonObject, fields: PythonObject, w: _NMF_WORDS, total: Float64, reads: Int) raises:
    """The old `_run`'s reads after the route and n_components, in its order, into the member's word positions
    (core/xdecomp_member.mojo LatentDirichletAllocation): learning_method ([4] online, a fit's only), batch_size
    ([5]: a partial_fit, or an online fit), max_iter, max_doc_update_iter, `_seed`, evaluate_every, `_draw` and
    `n_batch_iter_` ([15], [16]: not a fit's, whose counters `_init_fields` has just set to 0 and 1, as the member's
    fit uses), the two fitted priors, learning_offset, learning_decay, mean_change_tol, [13] `total`, perp_tol."""
    var nk = lda_keys()
    var online = decomp_eq(py_item(fields, nk[].k_learning_method), PythonObject("online"))
    w[4] = 1.0 if (reads == _LDA_READS_FIT and online) else 0.0
    w[5] = 1.0
    if reads == _LDA_READS_PARTIAL or (reads == _LDA_READS_FIT and online):
        w[5] = Float64(lda_batch_size(fields))
    w[6] = Float64(decomp_int(py_item(fields, nk[].k_max_iter)))
    w[7] = Float64(decomp_int(py_item(fields, nk[].k_max_doc_update_iter)))
    w[8] = Float64(decomp_seed(decomp_attr(model, fields, "_seed")))
    w[9] = Float64(decomp_int(py_item(fields, nk[].k_evaluate_every)))
    if reads != _LDA_READS_FIT:
        w[15] = Float64(Int(py=py_get(fields, nk[].k__draw, PythonObject(0))))
        w[16] = Float64(Int(py=py_get(fields, nk[].k_n_batch_iter_, PythonObject(1))))
    w[2] = decomp_float(decomp_attr(model, fields, "doc_topic_prior_"))
    w[3] = decomp_float(decomp_attr(model, fields, "topic_word_prior_"))
    w[10] = decomp_float(py_item(fields, nk[].k_learning_offset))
    w[11] = decomp_float(py_item(fields, nk[].k_learning_decay))
    w[12] = decomp_float(py_item(fields, nk[].k_mean_change_tol))
    w[13] = total
    w[14] = decomp_float(py_item(fields, nk[].k_perp_tol))


def _lda_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, reads: Int, publish: Bool) raises -> PythonObject:
    """PACK AS VIEWS: `state` to the estimator's held owner (one record write), components_ and
    exp_dirichlet_component_ views of its two blocks. `publish` with `reads` a fit: the old `lda_fit` writes in its
    order (_draw, n_batch_iter_, n_iter_, bound_, components_, exp_dirichlet_component_, n_features_in_); a
    partial_fit: the old `lda_partial_fit`'s (_draw, n_batch_iter_, components_, exp_dirichlet_component_,
    n_features_in_). Not `publish` (the import fallback): the two arrays re-pointed only. Returns the owner."""
    var nk = lda_keys()
    var call = MemberCall(plan.route, state)
    var scalars_view = MemberMatrix()
    var comps = MemberMatrix()
    var exp_dir = MemberMatrix()
    try:
        scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        comps = _export(plan, call, XDECOMP_BLOCK_COMPONENTS)
        exp_dir = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1)
    except error:
        member_free(plan, call)
        raise error^
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var owner = member_held_object_keep(model, entries, context, entries, plan, state, List[Float64]())
    var output = context["output_context"]
    var components = member_view_array(owner, comps.data, comps.rows, comps.cols, "<f4", output)
    var exp_view = member_view_array(owner, exp_dir.data, exp_dir.rows, exp_dir.cols, "<f4", output)
    var keys = List[Int](capacity=4)
    member_held_key(keys, components, comps.data)
    member_held_key(keys, exp_view, exp_dir.data)
    member_held_view_identify(owner, keys, List[Int]())
    if publish:
        py_setitem(fields, nk[].k__draw, PythonObject(Int(scalars[3])))
        py_setitem(fields, nk[].k_n_batch_iter_, PythonObject(Int(scalars[4])))
        if reads == _LDA_READS_FIT:
            py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[2])))
            py_setitem(fields, nk[].k_bound_, PythonObject(scalars[5]))
    py_setitem(fields, nk[].k_components_, components)
    py_setitem(fields, nk[].k_exp_dirichlet_component_, exp_view)
    if publish:
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(Int(scalars[1])))
    return owner


def _lda_hold(model: PythonObject, fields: PythonObject, entries: PythonObject, mode: PythonObject,
    context: PythonObject) raises -> MemberHeldView:
    """THE VIEW HOLD: the held state when components_ and exp_dirichlet_component_ are still its views (for this
    route's table); else both imported ONCE (the old admissions' words, `_lda_state`), kept and re-pointed to the
    new state's views. Called after the call's words are read, so the fitted priors the import reads exist."""
    var nk = lda_keys()
    var exp_dir = py_get(fields, nk[].k_exp_dirichlet_component_)
    var keys = List[Int](capacity=4)
    _held_field_key(keys, py_get(fields, nk[].k_components_))
    _held_field_key(keys, exp_dir)
    var held = member_held_object_view(model, entries, context, keys, List[Float64]())
    if held.published:
        return held^
    if exp_dir is None:
        _ = decomp_attr(model, fields, "exp_dirichlet_component_")  # the old door's AttributeError
    var plan = _table_public_plan(model, XDECOMP_KIND_LDA, XDECOMP_LDA_PARAM_COUNT, entries, mode, context)
    var state = _lda_state(fields, context, plan, True)
    held.keeper = _lda_pack_views(model, fields, context, plan, state, entries, _LDA_READS_QUERY, False)
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def _lda_project(model: PythonObject, fields: PythonObject, x: PythonObject, op: Int, flag: Bool,
    context: PythonObject) raises -> PythonObject:
    """The old `lda_project`: transform (op 2, `flag` normalize: the (rows x n_components) float32 Array), score
    (op 3) or perplexity (op 4, `flag` sub_sampling: a float), RUN by the held state with THE CALL'S WORDS read in
    the old `_run`'s order (total_samples, the route, n_components, then `_lda_words`)."""
    var nk = lda_keys()
    var total = decomp_float(py_item(fields, nk[].k_total_samples))
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var entries = decomp_entries_routed(model, fields, mode, context)
    _ = decomp_int(py_item(fields, nk[].k_n_components))  # the old `_run`'s read and refusal (the rows come from components_)
    var words = Array[Float64, XDECOMP_LDA_CALL_WORDS](fill=0.0)
    words[0] = Float64(XDECOMP_KIND_LDA)
    words[17] = 1.0 if flag else 0.0
    var words_at = Int(words.unsafe_ptr())
    _lda_words(model, fields, _NMF_WORDS(unsafe_from_address=words_at), total, _LDA_READS_QUERY)
    var held = _lda_hold(model, fields, entries, mode, context)
    var n = Int(py=x.shape[0])
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, Int(py=x.shape[1]))
    call.params = words_at
    call.param_count = XDECOMP_LDA_CALL_WORDS
    call.flags = MEMBER_STATE_UNTESTED
    var transform = op == 2
    var out = PythonObject(None)
    if transform:
        var nc = Int(py=py_get(fields, nk[].k_components_).shape[0])
        out = decomp_f32(Python.tuple(n, nc), context)
        call.dst = MemberMatrix(Int(py=classical_address(out)), n, nc)
    elif op == 4:
        call.flags |= XDECOMP_LDA_PERPLEXITY
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM if transform else MEMBER_OP_SCORE, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = held.keeper
        raise released_error^
    var value = call.value
    _ = words[0]
    _ = x
    _ = held.keeper
    if transform:
        return out
    return PythonObject(value)


def lda_public_fit(model: PythonObject, source: PythonObject, project: Bool, normalize: Bool,
    context: PythonObject) raises -> PythonObject:
    """`LatentDirichletAllocation.fit(X)` (the model) / `fit_transform(X)` (`project`: the transform of the X the
    fit converted, `normalize` its flag, as the old door's `lda_project` after `lda_fit`): the old `lda_fit`'s
    reads in its order, one member FIT into a NEW state, PACK as views."""
    var nk = lda_keys()
    var fields = py_fields(model)
    decomp_set_mode(fields, context)
    var method = py_item(fields, nk[].k_learning_method)
    if not Bool(py=py_call(native_loaded_module("operator").contains, Python.tuple("batch", "online"), method)):
        raise Error("learning_method must be 'batch' or 'online'")
    var x = decomp_input(source, "LatentDirichletAllocation", context)
    lda_init_fields(fields)
    var n = Int(py=x.shape[0])
    var v = Int(py=x.shape[1])
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var entries = decomp_entries_routed(model, fields, mode, context)
    var plan = _table_public_plan(model, XDECOMP_KIND_LDA, XDECOMP_LDA_PARAM_COUNT, entries, mode, context)
    var words = List[Float64](length=XDECOMP_LDA_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_LDA)
    words[1] = Float64(decomp_int(py_item(fields, nk[].k_n_components)))
    _lda_words(model, fields, _NMF_WORDS(unsafe_from_address=Int(words.unsafe_ptr())), Float64(n), _LDA_READS_FIT)
    plan.params = words^
    var x_address = Int(py=classical_address(x))  # before NEW: no raise between NEW and the try (round 3 safety)
    var call = member_new(plan)
    call.x = MemberMatrix(x_address, n, v)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = x
        _ = entries
        member_free(plan, call)
        raise error^
    var owner = _lda_pack_views(model, fields, context, plan, call.state, entries, _LDA_READS_FIT, True)
    if not project:
        _ = x
        _ = owner
        return model
    var out = _lda_project(model, fields, x, 2, normalize, context)
    _ = x
    _ = owner
    return out


def lda_public_partial_fit(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`LatentDirichletAllocation.partial_fit(X)`: the old `lda_partial_fit`'s reads in its order; the previous
    state (the held one, or the fields imported once) read by a NEW state's MEMBER_OP_PARTIAL_FIT; PACK as views."""
    var nk = lda_keys()
    var fields = py_fields(model)
    var fresh = not py_contains(fields, nk[].k_components_)
    if fresh:
        decomp_set_mode(fields, context)
    var x = decomp_input(source, "LatentDirichletAllocation", context)
    if fresh:
        lda_init_fields(fields)
    var total = decomp_float(py_item(fields, nk[].k_total_samples))
    var mode = decomp_attr(model, fields, "numeric_mode_")
    var entries = decomp_entries_routed(model, fields, mode, context)
    var words = Array[Float64, XDECOMP_LDA_PARTIAL_WORDS](fill=0.0)
    words[0] = Float64(XDECOMP_KIND_LDA)
    words[1] = Float64(decomp_int(py_item(fields, nk[].k_n_components)))
    words[17] = 1.0 if fresh else 0.0
    var words_at = Int(words.unsafe_ptr())
    _lda_words(model, fields, _NMF_WORDS(unsafe_from_address=words_at), total, _LDA_READS_PARTIAL)
    var prior = PythonObject(None)
    var plan: MemberPlan
    if not fresh:
        var held = _lda_hold(model, fields, entries, mode, context)
        words[18] = Float64(held.state)
        prior = held.keeper  # the previous state stays alive through the partial fit
        plan = MemberPlan()
        swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B); the same route: no second record read
    else:
        plan = _table_public_plan(model, XDECOMP_KIND_LDA, XDECOMP_LDA_PARAM_COUNT, entries, mode, context)
    var params = List[Float64](length=XDECOMP_LDA_PARAM_COUNT, fill=0.0)
    for index in range(XDECOMP_LDA_PARAM_COUNT):  # driver-loop: fifteen NEW words, once per partial_fit
        params[index] = words[index]
    plan.params = params^
    # before NEW: no raise between NEW and the try (round 3 safety)
    var x_view = MemberMatrix(Int(py=classical_address(x)), Int(py=x.shape[0]), Int(py=x.shape[1]))
    var call = member_new(plan)
    call.x = x_view
    call.params = words_at
    call.param_count = XDECOMP_LDA_PARTIAL_WORDS
    call.flags = 0 if fresh else MEMBER_STATE_UNTESTED
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_PARTIAL_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = entries
        # the previous state the run read stays named until the GIL is back (obligation 1, round 3 safety)
        _ = prior
        _ = x
        member_free(plan, call)
        raise error^
    _ = words[0]
    _ = x
    _ = _lda_pack_views(model, fields, context, plan, call.state, entries, _LDA_READS_PARTIAL, True)
    _ = prior
    return model


def lda_public_query(model: PythonObject, source: PythonObject, op: Int, flag: Bool,
    context: PythonObject) raises -> PythonObject:
    """transform (op 2, `flag` normalize), score (op 3), perplexity (op 4, `flag` sub_sampling): the old
    `lda_query` (the fitted check, X converted), then `_lda_project`."""
    var fields = py_fields(model)
    decomp_check(model, fields, "components_")
    var x = decomp_input(source, "LatentDirichletAllocation", context)
    return _lda_project(model, fields, x, op, flag, context)


# ================================================================ THE PUBLIC DOOR: IncrementalPCA (wave 4i)
# (lane typed-core-L5, wave 4i.) `IncrementalPCA.fit` / `fit_transform` / `partial_fit` / `transform` /
# `inverse_transform` of bindings/ipca_native_door.mojo are UNPACK -> member_call -> PACK over this family's member
# (kind 0: the same IPCA_FIT / IPCA_PARTIAL / IPCA_QUERY requests through the connection's driver). The old door
# (`ipca_fit`, `ipca_partial_fit`, `_project`, `_publish`, `_finish_fit`, `_adopt_state`, recoverable at the parent
# of the switch commit) copied the six outputs into new arrays and, on a resident image, froze them and held their
# device copies in resident owners (bindings/ipca_owner_boundary_door.mojo). Here the six arrays are VIEWS of the
# state's rooms (no copy), held by the estimator's owner; the state keeps the device copies itself. On a resident
# image the five arrays the old door froze are frozen at publication as it did; with NumPy connected (outputs are
# ndarrays, which the old door never froze, so it kept no device copy) the route is not resident, as before.
# partial_fit fits a NEW state from the previous one (MEMBER_OP_PARTIAL_FIT), so an array the user still holds
# keeps its words. The hold is keyed on the five arrays a query or a partial_fit reads.


def _ipca_route_of(model: PythonObject, fields: PythonObject, connection: Int, context: PythonObject) raises -> DeviceRoute:
    """The member route of the estimator's IPCA connection (as `_ipca_admit`); resident only when the published
    arrays can be frozen (no NumPy), as the old door kept device copies only of frozen Arrays."""
    var hit = decomp_route_hit(model, decomp_attr(model, fields, "numeric_mode_"), context)
    var route = DeviceRoute(hit.route.device if hit.found else 0)
    route.mode = ipca_mode(connection)
    route.vendor = ipca_vendor(connection) - 1
    route.entry = EntryRef(ipca_driver(connection).entry, entry_ref_word(route.mode, route.vendor, IPCA_NATIVE_COUNT))
    # The arrays are published in the NumPy-free `output_context` (`_ipca_pack_views`), as the old door's `_f32`
    # did: exact Arrays, freezable, so the old door adopted the fit's device copies with NumPy loaded too
    # (lane TFIX3-B: wave 4i tested the caller's context here, so with NumPy loaded nothing was frozen or kept).
    var nk = ipca_keys()
    var output = py_item(context, nk[].k_output_context)
    route.flags = XDECOMP_ROUTE_RESIDENT if (ipca_resident(connection) and not classical_numpy(output)) else 0
    return route^


def _ipca_public_plan(model: PythonObject, fields: PythonObject, connection: Int, provider: PythonObject,
    context: PythonObject) raises -> MemberPlan:
    """The member plan of the estimator's connection: the held state's (a refit resolves nothing), else built once."""
    var prior = member_held_route_plan(model, provider, context)
    if prior.published and prior.plan.kind == XDECOMP_KIND_IPCA:
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var plan = MemberPlan()
    plan.route = _ipca_route_of(model, fields, connection, context)
    plan.family = MEMBER_FAMILY_XDECOMP
    plan.kind = XDECOMP_KIND_IPCA
    plan.member = member_resolve_family(MEMBER_FAMILY_XDECOMP, plan.route)
    return plan^


def _ipca_keys(fields: PythonObject, nk: _IpcaKeysPtr) raises -> List[Int]:
    """The hold's keys (THE OBJECT KEY): the five arrays a query or a partial_fit reads (components_,
    singular_values_, mean_, var_, explained_variance_)."""
    var keys = List[Int](capacity=10)
    _held_field_key(keys, py_get(fields, nk[].k_components_))
    _held_field_key(keys, py_get(fields, nk[].k_singular_values_))
    _held_field_key(keys, py_get(fields, nk[].k_mean_))
    _held_field_key(keys, py_get(fields, nk[].k_var_))
    _held_field_key(keys, py_get(fields, nk[].k_explained_variance_))
    return keys^


def _ipca_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    provider: PythonObject, fit: Bool, verdicts: List[Int], var held_words: List[Float64]) raises -> PythonObject:
    """PACK AS VIEWS: `state` to the estimator's held owner; `fit`: n_samples_seen_, n_components_,
    n_features_in_ first (the old `_finish_fit`), then the six arrays as views of the state's rooms and
    noise_variance_ (the old `_publish` order); not `fit` (the import fallback): the six arrays re-pointed. On a
    resident route the five arrays the old door froze are frozen. Returns the owner. `verdicts` (the import's,
    per block): a stand-in block is not re-pointed; a compared one is keyed from the field the user left, which
    the owner pins (the hold's rule for a user's array held as it is). `held_words`: the hold's words."""
    var nk = ipca_keys()
    var call = MemberCall(plan.route, state)
    var scalars_view = MemberMatrix()
    var blocks = List[MemberMatrix]()
    # the import's stand-ins (none after a fit): those fields stay the user's, keyed as they are and pinned
    var stood = List[Bool](length=6, fill=False)
    for k in range(len(verdicts)):  # driver-loop: the six fitted rooms
        stood[k] = verdicts[k] == _UNREAD_STAND_IN
    var left_singular = PythonObject(None)
    var left_variance = PythonObject(None)
    var left_explained = PythonObject(None)
    var pins = provider
    try:
        scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        for k in range(6):  # driver-loop: the six fitted rooms
            blocks.append(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + k))
        # the owner's pins, inside the try (round 3 safety, NEW-TO-KEEP: a raise here frees the state)
        if stood[1]:
            left_singular = py_get(fields, nk[].k_singular_values_)
        if stood[3]:
            left_variance = py_get(fields, nk[].k_var_)
        if stood[4]:
            left_explained = py_get(fields, nk[].k_explained_variance_)
        if stood[1] or stood[3] or stood[4]:
            pins = Python.tuple(provider, left_singular, left_variance, left_explained)
    except error:
        member_free(plan, call)
        raise error^
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var count = Int(scalars[0])
    var features = Int(scalars[1])
    var seen = Int(scalars[2])
    var noise = scalars[3]
    var owner = member_held_object_keep(model, provider, context, pins, plan, state, held_words^)
    var output = py_item(context, nk[].k_output_context)
    var components = member_view_array(owner, blocks[0].data, count, features, "<f4", output)
    var singular = member_view_array(owner, blocks[1].data, count, 0, "<f4", output)
    var mean = member_view_array(owner, blocks[2].data, features, 0, "<f4", output)
    var variance = member_view_array(owner, blocks[3].data, features, 0, "<f4", output)
    var explained = member_view_array(owner, blocks[4].data, count, 0, "<f4", output)
    var ratio = member_view_array(owner, blocks[5].data, count, 0, "<f4", output)
    var keys = List[Int](capacity=10)
    member_held_key(keys, components, blocks[0].data)
    if stood[1]:
        _held_field_key(keys, left_singular)
    else:
        member_held_key(keys, singular, blocks[1].data)
    member_held_key(keys, mean, blocks[2].data)
    if stood[3]:
        _held_field_key(keys, left_variance)
    else:
        member_held_key(keys, variance, blocks[3].data)
    if stood[4]:
        _held_field_key(keys, left_explained)
    else:
        member_held_key(keys, explained, blocks[4].data)
    member_held_view_identify(owner, keys, List[Int]())
    lifecycle_admit_fields(fields)
    if fit:
        py_setitem(fields, nk[].k_n_samples_seen_, PythonObject(seen))
        py_setitem(fields, nk[].k_n_components_, PythonObject(count))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
    else:
        # the import's re-point keeps each replaced field's read-only flag (`_prior_frozen_keep`)
        _prior_frozen_keep(components, fields, nk[].k_components_, fit)
        if not stood[1]:
            _prior_frozen_keep(singular, fields, nk[].k_singular_values_, fit)
        _prior_frozen_keep(mean, fields, nk[].k_mean_, fit)
        if not stood[3]:
            _prior_frozen_keep(variance, fields, nk[].k_var_, fit)
        if not stood[4]:
            _prior_frozen_keep(explained, fields, nk[].k_explained_variance_, fit)
        if not stood[5]:
            _prior_frozen_keep(ratio, fields, nk[].k_explained_variance_ratio_, fit)
    py_setitem(fields, nk[].k_components_, components)
    if not stood[1]:
        py_setitem(fields, nk[].k_singular_values_, singular)
    py_setitem(fields, nk[].k_mean_, mean)
    if not stood[3]:
        py_setitem(fields, nk[].k_var_, variance)
    if not stood[4]:
        py_setitem(fields, nk[].k_explained_variance_, explained)
    if not stood[5]:
        py_setitem(fields, nk[].k_explained_variance_ratio_, ratio)
    if fit:
        py_setitem(fields, nk[].k_noise_variance_, PythonObject(noise))
    if (plan.route.flags & XDECOMP_ROUTE_RESIDENT) != 0:
        # the old `_adopt_state`: each kept array frozen (the state's device copy is then never stale)
        _ = ipca_freeze(components)
        _ = ipca_freeze(singular)
        _ = ipca_freeze(mean)
        _ = ipca_freeze(variance)
        _ = ipca_freeze(explained)
    return owner


def _ipca_hold(model: PythonObject, fields: PythonObject, connection: Int, context: PythonObject,
    reads: Int) raises -> MemberHeldView:
    """THE VIEW HOLD: the held state when the five arrays are still its views and the connection's provider is the
    one it was made for; else the six arrays imported ONCE (`_ipca_state_read`, as the `reads` caller's old door
    read them), kept and re-pointed to its views. A state whose import admitted a block the OTHER caller reads
    without that caller's finite test (its words [reads]; a complete one has none, as a fit's) serves only the
    caller kind that imported it: the second lookup runs on a miss only, so a hit costs what it cost."""
    var nk = ipca_keys()
    var provider = ipca_provider(connection)
    var keys = _ipca_keys(fields, nk)
    var held = member_held_object_view(model, provider, context, keys, List[Float64]())
    if held.published:
        return held^
    var partial_words: List[Float64] = [Float64(reads)]
    held = member_held_object_view(model, provider, context, keys, partial_words)
    if held.published:
        return held^
    var plan = _ipca_public_plan(model, fields, connection, provider, context)
    var words = List[Float64](length=XDECOMP_IPCA_PARAM_COUNT, fill=-1.0)
    words[0] = Float64(XDECOMP_KIND_IPCA)
    words[2] = 0.0
    plan.params = words^
    var verdicts = List[Int]()
    var state = _ipca_state_read(model, fields, context, plan, reads, verdicts)
    # complete: every block the other caller reads came in with that caller's finite test
    var complete = verdicts[1] == _UNREAD_SCANNED and verdicts[3] == _UNREAD_SCANNED
    if reads == _IPCA_READS_PARTIAL:
        complete = verdicts[4] == _UNREAD_SCANNED
    var held_words = List[Float64]()
    if not complete:
        held_words.append(Float64(reads))
    held.keeper = _ipca_pack_views(model, fields, context, plan, state, provider, False, verdicts, held_words^)
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def _ipca_set_mode(fields: PythonObject, context: PythonObject, nk: _IpcaKeysPtr) raises:
    # The old door's `_set_mode`.
    lifecycle_admit_fields(fields)
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    py_setitem(fields, nk[].k_numeric_mode_, mode)


def _ipca_requested(fields: PythonObject, context: PythonObject, nk: _IpcaKeysPtr) raises -> Int:
    # The old door's `_requested`.
    lifecycle_admit_fields(fields)
    var value = py_item(fields, nk[].k_n_components)
    return -1 if value is None else ipca_int(value, context)


def _ipca_attr(model: PythonObject, fields: PythonObject, key: PythonObject) raises -> PythonObject:
    """The old door's `_attr`: an instance field, with Python's AttributeError."""
    lifecycle_admit_fields(fields)
    if not py_contains(fields, key):
        raise Error("AttributeError: '" + String(py_type(model).__name__) + "' object has no attribute '" + String(key) + "'")
    return py_item(fields, key)


def ipca_public_fit(model: PythonObject, source: PythonObject, context: PythonObject) raises -> AdmittedX:
    """`IncrementalPCA.fit(X)`: the old `ipca_fit`'s reads in its order, one member FIT, PACK as views. Returns the
    admitted X (fit_transform projects it)."""
    var nk = ipca_keys()
    var fields = py_fields(model)
    _ipca_set_mode(fields, context, nk)
    if py_contains(fields, nk[].k_components_):
        _ = py_call(fields.pop, nk[].k_components_)
    if py_contains(fields, nk[].k_n_samples_seen_):
        _ = py_call(fields.pop, nk[].k_n_samples_seen_)
    var x = decomp_admit(source, "IncrementalPCA", context)
    lifecycle_admit_fields(fields)
    var batch = py_item(fields, nk[].k_batch_size)
    var given = batch is not None
    var batch_size = ipca_batch_size(given, ipca_int(batch, context) if given else 0, x.cols)  # RUN
    py_setitem(fields, nk[].k_batch_size_, PythonObject(batch_size))
    var requested = _ipca_requested(fields, context, nk)
    var connection = ipca_connection(model, fields, context)
    var provider = ipca_provider(connection)
    var plan = _ipca_public_plan(model, fields, connection, provider, context)
    # [3] the batch the door derived (the member's `ipca_batch_size` of a given size returns it)
    var words: List[Float64] = [Float64(XDECOMP_KIND_IPCA), Float64(requested), 0.0, Float64(batch_size)]
    plan.params = words^
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, x.rows, x.cols)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = provider
        _ = x
        member_free(plan, call)
        raise error^
    _ = _ipca_pack_views(model, fields, context, plan, call.state, provider, True, List[Int](), List[Float64]())
    return x^


def ipca_public_partial_fit(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`IncrementalPCA.partial_fit(X)`: the old `ipca_partial_fit`'s reads in its order; the previous state (the
    held one, or the fields imported once) read by a NEW state's MEMBER_OP_PARTIAL_FIT; PACK as views."""
    var nk = ipca_keys()
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_numeric_mode_):
        _ipca_set_mode(fields, context, nk)
    var x = decomp_admit(source, "IncrementalPCA", context)
    lifecycle_admit_fields(fields)
    var seen_value = py_get(fields, nk[].k_n_samples_seen_)
    var seen = 0 if seen_value is None else ipca_int(seen_value, context)
    var connection = ipca_connection(model, fields, context)
    var requested = _ipca_requested(fields, context, nk)
    var previous = 0
    var prior = PythonObject(None)
    var provider = ipca_provider(connection)
    var plan = MemberPlan()
    if ipca_reads_previous(seen):  # RUN
        # the old door's reads of the previous state, by name, in its order (AttributeError when one is missing)
        _ = _ipca_attr(model, fields, nk[].k_components_)
        _ = _ipca_attr(model, fields, nk[].k_singular_values_)
        _ = _ipca_attr(model, fields, nk[].k_mean_)
        _ = _ipca_attr(model, fields, nk[].k_var_)
        var held = _ipca_hold(model, fields, connection, context, _IPCA_READS_PARTIAL)
        previous = held.state
        prior = held.keeper  # the previous state stays alive through the partial fit
        # LOOP AUDIT (lane loop-decomp, 2026-12-06): the held state's plan IS the plan `_ipca_public_plan` answers
        # here (the hold was looked up, or made, for this provider and context: kind IPCA), so it is moved out of
        # the view as `lda_public_partial_fit` does. Every step after the first paid a second held-record read and
        # a second plan copy (`member_held_route_plan`) for the same plan; the params are replaced below either way.
        if held.plan.kind == XDECOMP_KIND_IPCA:
            swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
        else:
            plan = _ipca_public_plan(model, fields, connection, provider, context)
    else:
        plan = _ipca_public_plan(model, fields, connection, provider, context)
    var params: List[Float64] = [Float64(XDECOMP_KIND_IPCA), Float64(requested), 0.0, -1.0]
    plan.params = params^
    var words = Array[Float64, XDECOMP_IPCA_PARTIAL_WORDS](fill=0.0)
    words[0] = Float64(requested)
    words[1] = Float64(seen)
    words[2] = Float64(previous)
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, x.rows, x.cols)
    call.params = Int(words.unsafe_ptr())
    call.param_count = XDECOMP_IPCA_PARTIAL_WORDS
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_PARTIAL_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = provider
        _ = x
        # the previous state the run read stays named until the GIL is back (obligation 1, round 3 safety)
        _ = prior
        member_free(plan, call)
        raise error^
    _ = words[0]
    _ = x^
    _ = _ipca_pack_views(model, fields, context, plan, call.state, provider, True, List[Int](), List[Float64]())
    _ = prior
    return model


def ipca_public_query(model: PythonObject, x: AdmittedX, inverse: Bool, context: PythonObject) raises -> PythonObject:
    """`IncrementalPCA.transform(X)` / `inverse_transform(X)` (and fit_transform's projection) by the held state,
    whiten read per call (`call.params`), as the old `_project`."""
    var nk = ipca_keys()
    var fields = py_fields(model)
    lifecycle_admit_fields(fields)
    var connection = ipca_connection(model, fields, context)
    var held = _ipca_hold(model, fields, connection, context, _IPCA_READS_QUERY)
    if not inverse:
        # The old `_project`'s per-call width check (f2ed0dbf1e bindings/ipca_native_door.mojo :284), after
        # components_ and before mean_ / explained_variance_ / whiten, as it ran: n_features_in_ is no key of the
        # hold, so on a hit only this read sees a rebound value (a hook object is refused by `ipca_int` before any
        # conversion; a changed width refuses X in scikit-learn's words). One field read per call (lane
        # TFIX2-OWNERS; test_ipca_native_boundary's rebound n_features_in_ cases).
        ipca_check_features(ipca_int(_ipca_attr(model, fields, nk[].k_n_features_in_), context), x.cols)
    var shape = py_item(fields, nk[].k_components_).shape
    var count = Int(py=shape[0])
    var features = Int(py=shape[1])
    var whiten = decomp_truth(_ipca_attr(model, fields, nk[].k_whiten), context)
    var dst = ipca_f32(x.rows, features if inverse else count, context, nk)
    var words = Array[Float64, XDECOMP_IPCA_PARAM_COUNT](fill=-1.0)
    words[0] = Float64(XDECOMP_KIND_IPCA)
    words[2] = 1.0 if whiten else 0.0
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.address, x.rows, x.cols)
    call.dst = MemberMatrix(Int(py=classical_address(dst)), x.rows, features if inverse else count)
    call.params = Int(words.unsafe_ptr())
    call.param_count = XDECOMP_IPCA_PARAM_COUNT
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = held.keeper
        _ = dst
        raise released_error^
    _ = words[0]
    _ = x
    _ = held.keeper
    return dst


# ================================================================ THE PUBLIC DOOR: dictionary learning (wave 4g)
# (lane typed-core-L5, wave 4g.) DictionaryLearning, MiniBatchDictionaryLearning, SparsePCA and MiniBatchSparsePCA
# (fit, fit_transform, transform, inverse_transform) are UNPACK -> member_call -> PACK over this family's member
# (core/xdecomp_member.mojo kinds 9, 10, 12, 13: `_fit_dl`, `_fit_spca`, `_query_kit`) with THE VIEW HOLD. UNPACK
# keeps the old doors' reads, refusals and their order (bindings/dict_learning_native_pack.mojo
# `dictionary_learning_fit`, `minibatch_dictionary_fit`, `sparse_pca_fit`; bindings/dict_learning_native_unpack.mojo
# `coding_transform`, `sparse_pca_transform`; deleted, recoverable at e027d87d4c); RUN is the member (the same
# dl_dict_learning / dl_minibatch_fit / dl_spca_fit_run / dl_encode_run / dl_inverse_run / dl_spca_project /
# dl_spca_inverse over the same typed kit and x_decomp entries, in the same order). A query reads the transform
# options per call, as the old doors did, and hands them over as the call's parameter words (`call.params`): a
# set_params between calls takes effect with no import.
#
# THE BLOCK LIST: components_ -> XDECOMP_BLOCK_COMPONENTS; mean_ (the SparsePCA kinds) -> XDECOMP_BLOCK_COMPONENTS
# + 1 (1-D): views, all compared. error_, n_iter_, n_steps_, n_components_, n_features_in_ are written once at fit
# and read by no query: not words. The device copies of components_ / mean_ and the Gram of components_ are kept per
# state by the member (the old doors kept them in the model's resident record under the frozen Array).


def _dl_count(kind: Int) -> Int:
    if kind == XDECOMP_KIND_CODER:
        return XDECOMP_CODER_PARAM_COUNT
    if kind == XDECOMP_KIND_SPCA:
        return XDECOMP_SPCA_PARAM_COUNT
    if kind == XDECOMP_KIND_MBSPCA:
        return XDECOMP_MBSPCA_PARAM_COUNT
    return XDECOMP_DL_PARAM_COUNT if kind == XDECOMP_KIND_DL else XDECOMP_MBDL_PARAM_COUNT


def _dl_public_plan(model: PythonObject, kind: Int, entries: PythonObject, mode: PythonObject,
    context: PythonObject) raises -> MemberPlan:
    """`_kit_public_plan` of a dictionary-learning kind (its NEW word count)."""
    return _kit_public_plan(model, kind, _dl_count(kind), entries, mode, context)


def _kit_public_plan(model: PythonObject, kind: Int, count: Int, entries: PythonObject, mode: PythonObject,
    context: PythonObject) raises -> MemberPlan:
    """The member plan of a kit kind over the estimator's x_decomp table (`entries`): the one its held state was
    made with (a refit resolves nothing), else resolved ONCE here with what the old doors'
    `decomp_kit_unpack(entries)` read per call (the image's optional entries and residency, as route flags:
    `_kit_route`). `params`: `count` words holding the kind alone."""
    var prior = member_held_route_plan(model, entries, context)
    if prior.published and prior.plan.kind == kind:
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var owner = MemberOwner()
    _table_route_of(model, entries, mode, context, owner, False)
    var kit = decomp_kit_unpack(entries)
    var flags = owner.plan.route.flags | (kit.present << XDECOMP_ROUTE_KIT_SHIFT)
    if kit.resident:
        flags |= XDECOMP_ROUTE_KIT_RESIDENT
    owner.plan.route.flags = flags
    var plan = owner.plan.copy()
    plan.family = MEMBER_FAMILY_XDECOMP
    plan.kind = kind
    plan.member = member_resolve_family(MEMBER_FAMILY_XDECOMP, plan.route)
    var words = List[Float64](length=count, fill=0.0)
    words[0] = Float64(kind)
    plan.params = words^
    return plan^


def _dl_coding_words(fields: PythonObject, words: _NMF_WORDS) raises:
    """Coding words [1 .. 7] read as the old doors' `_coding_words` / `_encode_words` read them, in their order and
    words (the alpha fallback first, then the five option items, the algorithm refusal, the route's own reads,
    split_sign); the lars / omp budget is the member's (`_encode_at`, the same dl_encode_budget)."""
    var nk = dict_keys()
    var alpha = py_get(fields, nk[].k_transform_alpha)
    if alpha is None:
        alpha = py_get(fields, nk[].k_alpha, PythonObject(1.0))
    var algorithm = py_item(fields, nk[].k_transform_algorithm)
    var nnz = py_item(fields, nk[].k_transform_n_nonzero_coefs)
    var max_iter = py_item(fields, nk[].k_transform_max_iter)
    var positive = py_item(fields, nk[].k_positive_code)
    var index = dl_algo_index(algorithm)
    if index < 0:
        raise Error("algorithm=" + kit_repr(algorithm) + " is not carried; one of " + String(XD_SPARSE_ALGOS))
    words[1] = Float64(index)
    words[2] = _DL_NONE
    words[3] = 1.0
    words[4] = 0.0
    words[5] = 0.0
    words[6] = 0.0
    if index == 2 or index == 3:
        if nnz is not None:
            words[2] = Float64(decomp_int(nnz))
    elif alpha is not None:
        words[3] = decomp_float(alpha)
    if index == 4:
        words[6] = 1.0 if Bool(py=positive) else 0.0
    elif index == 0 or index == 1:
        words[4] = Float64(decomp_int(max_iter))
        words[5] = Float64(decomp_int(positive))
    words[7] = 1.0 if Bool(py=py_item(fields, nk[].k_split_sign)) else 0.0


def _dl_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point components_ (and
    mean_) at views of its blocks; `fit`: also the fitted scalars, in the old doors' order. Returns the owner. Used
    by fit and by the hold's import fallback (the re-point)."""
    var nk = dict_keys()
    var kind = plan.kind
    var spca = kind == XDECOMP_KIND_SPCA or kind == XDECOMP_KIND_MBSPCA
    var call = MemberCall(plan.route, state)
    var count = 0
    var features = 0
    var iterations = 0
    var steps = 0
    var errors = List[Float64]()
    var addresses = List[Int](length=2 if spca else 1, fill=0)
    try:
        var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        count = Int(scalars[0])
        features = Int(scalars[1])
        iterations = Int(scalars[2])
        steps = Int(scalars[3])
        if fit:
            for k in range(4, scalars_view.rows * scalars_view.cols):  # driver-loop: the fit's recorded errors
                errors.append(scalars[k])
        addresses[0] = _export(plan, call, XDECOMP_BLOCK_COMPONENTS).data
        if spca:
            addresses[1] = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1).data
    except error:
        member_free(plan, call)
        raise error^
    var owner = member_held_object_keep(model, entries, context, entries, plan, state, List[Float64]())
    var output = py_item(context, nk[].k_output_context)
    var components = member_view_array(owner, addresses[0], count, features, "<f4", output)
    var mean = PythonObject(None)
    var keys = List[Int](capacity=4)
    member_held_key(keys, components, addresses[0])
    if spca:
        mean = member_view_array(owner, addresses[1], features, 0, "<f4", output)
        member_held_key(keys, mean, addresses[1])
    member_held_view_identify(owner, keys, List[Int]())
    if not fit:
        # the re-point keeps each replaced field's read-only flag (`_prior_frozen_keep`)
        _prior_frozen_keep(components, fields, nk[].k_components_, fit)
        py_setitem(fields, nk[].k_components_, components)
        if spca:
            _prior_frozen_keep(mean, fields, nk[].k_mean_, fit)
            py_setitem(fields, nk[].k_mean_, mean)
        return owner
    if kind == XDECOMP_KIND_DL:
        py_setitem(fields, nk[].k_components_, components)
        py_setitem(fields, nk[].k_error_, py_list_f64(errors))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(iterations))
    elif kind == XDECOMP_KIND_MBDL:
        py_setitem(fields, nk[].k_n_steps_, PythonObject(steps))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(iterations))
        py_setitem(fields, nk[].k_components_, components)
    else:
        py_setitem(fields, nk[].k_components_, components)
        py_setitem(fields, nk[].k_n_components_, PythonObject(count))
        if kind == XDECOMP_KIND_SPCA:
            py_setitem(fields, nk[].k_error_, py_list_f64(errors))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(iterations))
        py_setitem(fields, nk[].k_mean_, mean)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
    return owner


def dl_public_fit(model: PythonObject, source: PythonObject, family: Int, project: Bool,
    context: PythonObject) raises -> PythonObject:
    """fit (the model) / fit_transform (the code or projection the fit computes) of DictionaryLearning
    (`family` XDECOMP_KIND_DL), MiniBatchDictionaryLearning (XDECOMP_KIND_MBDL) or the sparse PCAs
    (XDECOMP_KIND_SPCA: the class tells SparsePCA from MiniBatchSparsePCA, as the old door's `_is_a`): UNPACK as
    the old doors, a NEW member state fitted, PACK as views."""
    var nk = dict_keys()
    var fields = py_fields(model)
    var mode = kit_mode(py_item(fields, nk[].k_numeric_mode), context)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    var kind = family
    if family == XDECOMP_KIND_SPCA:
        if dl_is_a(model, py_item(context, nk[].k_minibatch_sparse_pca_class)):
            kind = XDECOMP_KIND_MBSPCA
        elif (not dl_is_str(py_item(fields, nk[].k_method), "lars")
                and not dl_is_str(py_item(fields, nk[].k_method), "cd")):
            raise Error("method must be 'lars' or 'cd'")
    else:
        dl_check_algos(py_item(fields, nk[].k_fit_algorithm), py_item(fields, nk[].k_transform_algorithm))
        if py_get(fields, nk[].k_callback) is not None:
            raise Error(String(DL_CALLBACK_WORDS))
    var entries = decomp_entries_routed(model, fields, mode, context)
    var x = kit_input(source, "X", context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var requested = py_item(fields, nk[].k_n_components)
    var has_nc = requested is not None
    var given = decomp_int(requested) if has_nc else 0
    # the old doors' atom count (dl_fit_components: no refusal), for the output's shape
    var nc = dl_fit_components(d, has_nc, given)
    var count_word = Float64(given) if has_nc else _DL_NONE
    var plan = _dl_public_plan(model, kind, entries, mode, context)
    var words = List[Float64](length=_dl_count(kind), fill=0.0)
    words[0] = Float64(kind)
    var inits = Python.list()  # the admitted starts, alive through the FIT (it copies them)
    var out_cols = nc
    if kind == XDECOMP_KIND_DL:
        words[8] = count_word
        _init_words(fields, "code_init", context, words, XDECOMP_DL_INIT_WORD, inits)
        _init_words(fields, "dict_init", context, words, XDECOMP_DL_INIT_WORD + 3, inits)
        var dw = dl_dict_words(-1, py_item(fields, nk[].k_alpha), py_item(fields, nk[].k_max_iter),
            py_item(fields, nk[].k_tol), dl_fit_index(py_item(fields, nk[].k_fit_algorithm)),
            py_item(fields, nk[].k_random_state), Bool(py=py_item(fields, nk[].k_positive_dict)),
            Bool(py=py_item(fields, nk[].k_positive_code)), py_item(fields, nk[].k_transform_max_iter))
        words[9] = dw.alpha
        words[10] = Float64(dw.max_iter)
        words[11] = dw.tol
        words[12] = Float64(dw.method)
        words[13] = Float64(dw.seed)
        words[14] = 1.0 if dw.positive_dict else 0.0
        words[15] = 1.0 if dw.positive_code else 0.0
        words[16] = Float64(dw.method_max_iter)
        if project and dl_fit_split(project, Bool(py=py_item(fields, nk[].k_split_sign))):
            words[7] = 1.0
            out_cols = 2 * nc
    elif kind == XDECOMP_KIND_MBDL:
        words[8] = count_word
        if py_item(fields, nk[].k_dict_init) is not None:
            # (after the batch size and the seed are read, as the old door did)
            _ = decomp_int(py_item(fields, nk[].k_batch_size))
            _ = kit_seed(py_item(fields, nk[].k_random_state))
            _init_words(fields, "dict_init", context, words, XDECOMP_MBDL_INIT_WORD, inits)
        # `_minibatch_words`' reads in its order; min(batch_size, n), its refusal and max_iter * per pass are the
        # member's (dl_batch_plan on the same n)
        words[9] = Float64(decomp_int(py_item(fields, nk[].k_batch_size)))
        words[10] = Float64(decomp_seed_word(kit_seed(py_item(fields, nk[].k_random_state))))
        words[11] = 1.0 if Bool(py=py_item(fields, nk[].k_shuffle)) else 0.0
        words[12] = decomp_float(py_item(fields, nk[].k_max_iter))
        var patience = py_item(fields, nk[].k_max_no_improvement)
        words[13] = -1.0 if patience is None else Float64(decomp_int(patience))
        words[14] = Float64(dl_fit_index(py_item(fields, nk[].k_fit_algorithm)))
        words[15] = Float64(decomp_int(py_item(fields, nk[].k_transform_max_iter)))
        words[16] = 1.0 if Bool(py=py_item(fields, nk[].k_positive_dict)) else 0.0
        words[17] = 1.0 if Bool(py=py_item(fields, nk[].k_positive_code)) else 0.0
        words[18] = decomp_float(py_item(fields, nk[].k_alpha))
        words[19] = decomp_float(py_item(fields, nk[].k_tol))
        if project:
            # X against the nc atoms the fit keeps
            _dl_coding_words(fields, _NMF_WORDS(unsafe_from_address=Int(words.unsafe_ptr())))
            if words[7] != 0.0:
                out_cols = 2 * nc
    elif kind == XDECOMP_KIND_SPCA:
        words[1] = count_word
        _init_words(fields, "V_init", context, words, XDECOMP_SPCA_INIT_WORD, inits)
        _init_words(fields, "U_init", context, words, XDECOMP_SPCA_INIT_WORD + 3, inits)
        var dw = dl_dict_words(-1, py_item(fields, nk[].k_alpha), py_item(fields, nk[].k_max_iter),
            py_item(fields, nk[].k_tol), dl_fit_index(py_item(fields, nk[].k_method)),
            py_item(fields, nk[].k_random_state), False, False, PythonObject(1000))
        words[2] = dw.alpha
        words[3] = Float64(dw.max_iter)
        words[4] = dw.tol
        words[5] = Float64(dw.method)
        words[6] = Float64(dw.seed)
        if project:
            words[7] = decomp_float(py_item(fields, nk[].k_ridge_alpha))
    else:
        words[1] = count_word
        # MiniBatchDictionaryLearning(n_components=nc, fit_algorithm=method, transform_algorithm="lasso_lars",
        # transform_alpha=alpha, ...) on X^T, read in the old door's order
        dl_check_algos(py_item(fields, nk[].k_method), PythonObject("lasso_lars"))
        words[3] = Float64(decomp_int(py_item(fields, nk[].k_batch_size)))
        words[4] = Float64(decomp_seed_word(kit_seed(py_item(fields, nk[].k_random_state))))
        words[5] = 1.0 if Bool(py=py_item(fields, nk[].k_shuffle)) else 0.0
        words[6] = decomp_float(py_item(fields, nk[].k_max_iter))
        var patience = py_item(fields, nk[].k_max_no_improvement)
        words[7] = -1.0 if patience is None else Float64(decomp_int(patience))
        words[8] = Float64(dl_fit_index(py_item(fields, nk[].k_method)))
        words[2] = decomp_float(py_item(fields, nk[].k_alpha))
        words[9] = decomp_float(py_item(fields, nk[].k_tol))
        if project:
            words[10] = decomp_float(py_item(fields, nk[].k_ridge_alpha))
    plan.params = words^
    # NEW-TO-KEEP (round 3 safety): the output allocated and every address read before NEW, so no raise between
    # NEW and the try leaks the state (same allocation, still before the fit)
    var x_address = Int(py=classical_address(x))
    var out = PythonObject(None)
    var out_address = 0
    if project:
        # the old PACK's unfilled store (`decomp_kit_publish`): the member's `_kit_out` writes every word
        out = _mcd_unfilled(Python.tuple(n, out_cols), n * out_cols, context)
        out_address = Int(py=classical_address(out))
    var call = member_new(plan)
    call.x = MemberMatrix(x_address, n, d)
    if project:
        call.fit_output = MEMBER_OP_TRANSFORM
        call.dst = MemberMatrix(out_address, n, out_cols)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = out
        _ = x
        _ = inits
        _ = entries
        member_free(plan, call)
        raise error^
    var owner = _dl_pack_views(model, fields, context, plan, call.state, entries, True)
    _ = x
    _ = inits
    _ = owner
    if not project:
        return model
    return out


def _dl_hold(model: PythonObject, fields: PythonObject, spca: Bool, entries: PythonObject, mode: PythonObject,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when components_ (and mean_) are still its views; else the fields
    imported ONCE into a new state (`_kit_state`), kept, and re-pointed to its views. The kind of an import: the
    class for the sparse PCAs (the old fit's `_is_a`), n_steps_ (written by the mini-batch fit only) for the
    dictionary learners; the two learners' queries run the same member code."""
    var nk = dict_keys()
    var keys = List[Int](capacity=4)
    _held_field_key(keys, py_get(fields, nk[].k_components_))
    if spca:
        _held_field_key(keys, py_get(fields, nk[].k_mean_))
    var held = member_held_object_view(model, entries, context, keys, List[Float64]())
    if held.published:
        return held^
    var kind = XDECOMP_KIND_MBDL if py_contains(fields, nk[].k_n_steps_) else XDECOMP_KIND_DL
    if spca:
        var minibatch = dl_is_a(model, py_item(context, nk[].k_minibatch_sparse_pca_class))
        kind = XDECOMP_KIND_MBSPCA if minibatch else XDECOMP_KIND_SPCA
    var plan = _dl_public_plan(model, kind, entries, mode, context)
    var state = _kit_state_read(fields, context, plan)
    var owner = _dl_pack_views(model, fields, context, plan, state, entries, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def dl_public_query(model: PythonObject, source: PythonObject, spca: Bool, inverse: Bool,
    context: PythonObject) raises -> PythonObject:
    """transform / inverse_transform of the dictionary learners (`spca` False: the old `coding_transform`) and the
    sparse PCAs (`sparse_pca_transform`), RUN by the held state with the options read now (`call.params`)."""
    var nk = dict_keys()
    var fields = py_fields(model)
    dl_check_fitted(model, fields)
    var mode = py_get(fields, nk[].k_numeric_mode_)
    var entries = decomp_entries_routed(model, fields, mode, context)
    var x = kit_input(source, String("code") if inverse and not spca else String("X"), context)
    var rows = Int(py=x.shape[0])
    var width = Int(py=x.shape[1])
    var held = _dl_hold(model, fields, spca, entries, mode, context)
    var kind = held.plan.kind
    var flags = held.plan.route.flags
    if (flags & XDECOMP_ROUTE_KIT_RESIDENT) != 0 and (flags & XDECOMP_ROUTE_POOL) != 0:
        # the member keeps their device copies (`_kit_operand`): frozen at the first query, as the old door
        _query_freeze(py_item(fields, nk[].k_components_))
        if spca:
            _query_freeze(py_item(fields, nk[].k_mean_))
    var shape = py_item(fields, nk[].k_components_).shape
    var atoms = Int(py=shape[0])
    var features = Int(py=shape[1])
    # the call's parameter words on this frame (no heap): 23 covers every kind's count
    var words = Array[Float64, XDECOMP_DL_PARAM_COUNT](fill=0.0)
    words[0] = Float64(kind)
    var cols = features if inverse else atoms
    if spca:
        if not inverse:
            words[7 if kind == XDECOMP_KIND_SPCA else 10] = decomp_float(py_item(fields, nk[].k_ridge_alpha))
    elif inverse:
        words[7] = 1.0 if Bool(py=py_item(fields, nk[].k_split_sign)) else 0.0
    else:
        _dl_coding_words(fields, _NMF_WORDS(unsafe_from_address=Int(words.unsafe_ptr())))
        if words[7] != 0.0:
            cols = 2 * atoms
    # the old PACK's unfilled store (`decomp_kit_publish`): the member's `_kit_out` writes every word
    var out = _mcd_unfilled(Python.tuple(rows, cols), rows * cols, context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), rows, width)
    call.dst = MemberMatrix(Int(py=classical_address(out)), rows, cols)
    call.params = Int(words.unsafe_ptr())
    call.param_count = _dl_count(kind)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = x
        _ = held.keeper
        raise released_error^
    _ = words[0]
    _ = x
    _ = held.keeper
    return out


# ------------------------------------------------------------ SparseCoder (lane typed-core-L5, wave 4h)
# The old door (bindings/dict_learning_native_pack.mojo `sparse_coder`, recoverable at cfff2e2677) read the
# `dictionary` parameter per call: an exact owning Array (frozen at its first query on a resident image) had its
# device copy and Gram kept in the model's record; any other storage was admitted (float32) and borrowed per call.
# Here the held owner keeps one member state whose components_ is the admitted dictionary LENT in place
# (XDECOMP_CODER_LENT: no copy at fit, none per call), pinned by the owner with the parameter object; the hold is
# keyed on that object's identity (a set_params of a new dictionary misses and keeps a new state). A query on the
# frozen owning Array of a resident image is served by the state (device copy and Gram kept, as the old record);
# every other query admits the dictionary as the old door did and lends THAT call's words in `call.y`, so an
# in-place edit is read, as before.


def _coder_keep(model: PythonObject, fields: PythonObject, source: PythonObject, dictionary: PythonObject,
    entries: PythonObject, mode: PythonObject, frozen: Float64, context: PythonObject) raises -> MemberHeldView:
    """NEW + FIT a SparseCoder state over `dictionary` (the admitted parameter) lent in place, kept by a new held
    owner pinning `source` (the parameter object) and `dictionary`. `frozen` 1: a query's keep of an owning Array:
    it is frozen here on a resident image (the old door's first-query freeze), and the hold's word says so."""
    var rows = Int(py=dictionary.shape[0])
    var cols = Int(py=dictionary.shape[1])
    var plan = _dl_public_plan(model, XDECOMP_KIND_CODER, entries, mode, context)
    var words = List[Float64](length=XDECOMP_CODER_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_CODER)
    var address = Int(py=classical_address(dictionary))
    words[8] = Float64(address)
    words[9] = Float64(rows)
    words[10] = Float64(cols)
    plan.params = words^
    if frozen != 0.0 and (plan.route.flags & XDECOMP_ROUTE_KIT_RESIDENT) != 0:
        _ = decomp_resident_freeze(source)
    var pins = Python.tuple(entries, source, dictionary)  # before NEW (round 3 safety, NEW-TO-KEEP)
    var call = member_new(plan)
    call.flags = XDECOMP_CODER_LENT
    call.x = MemberMatrix(address, rows, cols)  # not read under the lent flag
    try:
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    var held_words: List[Float64] = [frozen]
    var owner = member_held_object_keep(model, entries, context, pins, plan, call.state, held_words^)
    # THE OBJECT KEY, case (b): the parameter object itself, pinned by the owner (its identity cannot be reused
    # while held); address 0 on both sides (a hit reads no address, as before)
    var keys = List[Int](capacity=2)
    member_held_key(keys, source, 0)
    member_held_view_identify(owner, keys, List[Int]())
    var held = MemberHeldView()
    held.plan = plan^
    held.state = call.state
    held.keeper = owner
    held.published = True
    return held^


def coder_public_fit(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """SparseCoder.fit: the old door's checks in its order (X's shape, the parameters and the dictionary admitted,
    the width), numeric_mode_, then components_ a fresh copy of the admitted dictionary (as before),
    n_components_, n_features_in_."""
    var nk = dict_keys()
    var fields = py_fields(model)
    var shape = kit_shape(source, "X", context)
    var dictionary = dl_coder_dictionary(fields, context)
    var rows = Int(py=dictionary.shape[0])
    var cols = Int(py=dictionary.shape[1])
    dl_coder_check_width(rows, cols, shape[0], shape[1])
    var param_mode = py_item(fields, nk[].k_numeric_mode)
    py_setitem(fields, nk[].k_numeric_mode_, kit_mode(param_mode, context))
    var parameter = py_item(fields, nk[].k_dictionary)
    var entries = decomp_entries_routed(model, fields, param_mode, context)
    var held = _coder_keep(model, fields, parameter, dictionary, entries, param_mode, 0.0, context)
    # components_ a FRESH copy of the admitted dictionary, as the old door's `_copy_out` made it at fit (one copy at
    # attribute publication, none per call): a user write into components_ never reaches the user's dictionary nor
    # the held state (which keeps the lent dictionary, read by queries as the old door read `dictionary`).
    # (named apart from X's `shape` above: one name per scope)
    var components_shape = List[Int](length=1, fill=rows)
    components_shape.append(cols)
    var components = classical_typed_native(components_shape, "<f4", py_item(context, nk[].k_output_context))
    if rows * cols > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(components))),
            src=f32_ptr(Int(py=classical_address(dictionary))), count=rows * cols)
    _ = dictionary  # the copy above reads its words through the address: named after it
    _ = held.keeper  # the owner pins the admitted words through the copy above
    py_setitem(fields, nk[].k_components_, components)
    py_setitem(fields, nk[].k_n_components_, PythonObject(rows))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
    return model


def coder_public_query(model: PythonObject, source: PythonObject, inverse: Bool,
    context: PythonObject) raises -> PythonObject:
    """SparseCoder.transform / fit_transform (the old door's fit_transform is its transform) / inverse_transform,
    RUN by the held state with the coding options read now (`call.params`)."""
    var nk = dict_keys()
    var fields = py_fields(model)
    var parameter = py_item(fields, nk[].k_dictionary)
    var owns = fitted_owns_store_any(parameter)
    var dictionary = PythonObject(None)
    if owns:
        dl_coder_check(fields)
    else:
        dictionary = dl_coder_dictionary(fields, context)
    var mode = py_item(fields, nk[].k_numeric_mode)
    var entries = decomp_entries_routed(model, fields, mode, context)
    var keys = List[Int](capacity=2)
    member_held_key(keys, parameter, 0)  # THE OBJECT KEY, case (b): the pinned parameter object, no address
    var frozen = 1.0 if owns else 0.0
    var held_words: List[Float64] = [frozen]
    var held = member_held_object_view(model, entries, context, keys, held_words)
    var served = owns and (held.plan.route.flags & XDECOMP_ROUTE_KIT_RESIDENT) != 0
    if owns and not (held.published and served):
        # the old door's `_fitted_matrix` miss (or a host image): the owning Array admitted for this call
        dictionary = kit_input(parameter, "dictionary", context)
    if not held.published:
        held = _coder_keep(model, fields, parameter, dictionary, entries, mode, frozen, context)
        served = owns and (held.plan.route.flags & XDECOMP_ROUTE_KIT_RESIDENT) != 0
    var x = kit_input(source, String("code") if inverse else String("X"), context)
    var rows = Int(py=x.shape[0])
    var width = Int(py=x.shape[1])
    var atoms = Int(held.plan.params[9]) if served else Int(py=dictionary.shape[0])
    var features = Int(held.plan.params[10]) if served else Int(py=dictionary.shape[1])
    var words = Array[Float64, XDECOMP_CODER_PARAM_COUNT](fill=0.0)
    words[0] = Float64(XDECOMP_KIND_CODER)
    var cols = features if inverse else atoms
    if inverse:
        words[7] = 1.0 if Bool(py=py_item(fields, nk[].k_split_sign)) else 0.0
    else:
        _dl_coding_words(fields, _NMF_WORDS(unsafe_from_address=Int(words.unsafe_ptr())))
        if words[7] != 0.0:
            cols = 2 * atoms
    # the old PACK's unfilled store (`decomp_kit_publish`): the member's `_kit_out` writes every word
    var out = _mcd_unfilled(Python.tuple(rows, cols), rows * cols, context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), rows, width)
    call.dst = MemberMatrix(Int(py=classical_address(out)), rows, cols)
    call.params = Int(words.unsafe_ptr())
    call.param_count = XDECOMP_CODER_PARAM_COUNT
    if not served:
        call.flags = XDECOMP_CODER_LENT
        call.y = MemberMatrix(Int(py=classical_address(dictionary)), atoms, features)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = x
        _ = held.keeper
        _ = dictionary
        raise released_error^
    _ = words[0]
    _ = x
    _ = dictionary
    _ = held.keeper
    return out


# ------------------------------------------------------------ LocallyLinearEmbedding (lane typed-core-L5, wave 4h)
# The old door (bindings/mani_decomp_native_door.mojo `_lle_fit` / `_lle_transform`, recoverable at 302806a6dd):
# one kit RUN per call over the estimator's x_decomp image (and the default mode's helper image). Here: UNPACK as
# the old door (mani_lle_plan before X, the X the manifold entry admitted), RUN by the member (kind 17, the same
# lle_fit_run / lle_transform_run on the same images, its n-dependent refusals in the door's words), PACK with
# embedding_ a fresh copy (the old `mk_out2`; the held state keeps its own block, so a user write into embedding_
# never reaches a later transform, as before) and embedding_m_ / _fit_X the `_ManifoldMatrix` copies the old PACK
# made (the digest and the import fallback read them). THE VIEW HOLD keyed on those two owners (pinned): transform
# finds the held state (no image built, no fitted matrix re-read), else imports _fit_X / embedding_m_ ONCE
# (`_lle_state`). `_knn` and `reg` are read per call, as the old transform did.


def _mani_hold(context: PythonObject) raises -> PythonObject:
    """The context a manifold estimator's held owner is kept and found under: the entry's SHARED context
    (bindings/manifold_native_pack.mojo makes an operation-local copy per call, which no later call `is`, so a
    hold keyed on it never hit and every transform imported again). One dictionary read per operation."""
    return py_item(context, mani_keys()[].k_family_mani_shared)


def _mani_owner_key(mut keys: List[Int], value: PythonObject) raises:
    """THE OBJECT KEY of a fitted `_ManifoldMatrix` field (LLE, Isomap).
    A VIEW (the fit's publication, THE VIEW FORM of bindings/manifold_storage_native_unpack.mojo; audit round 1,
    D1): (identity of the held owner it pins, its own identity). The held owner does not pin its views (the cycle
    rule); a view pins the held owner, so while that owner is alive its identity is not reused, and an object whose
    pin is that owner is a view the fit made of that owner's state: the pair names that view and no other object.
    Case (b), an owner the import read (not a view: a load, an assignment): (0, its identity), the held owner PINS
    it. An absent field keys None's identity (a miss); any other object keys (0, identity), which no held owner
    pinned (a miss). Per hit: one checked downcast and one field read per owner."""
    var address = 0
    if value is not None:
        try:
            var p = value.downcast_value_ptr[ManifoldMatrix]()
            if p[].pin is not None:
                address = Int(p[].pin._obj_ptr)
        except:
            address = 0
    member_held_key(keys, value, address)


def _mani_view(owner: PythonObject, plan: MemberPlan, mut call: MemberCall, block: Int) raises -> PythonObject:
    """A fitted matrix of the state as a `_ManifoldMatrix` VIEW pinned by the held `owner` (audit round 1, D1: the
    old fit's `mk_owner` MOVED the RUN's matrix into the owner, no copy; a device matrix kept its pool id). A
    device-only matrix is viewed as its pool id (XDECOMP_MANI_EXPORT_DEVICE: no download), a host one as the state's
    words; an empty matrix keeps one word of its own, as the old export gave it."""
    call.block = block
    call.flags = XDECOMP_MANI_EXPORT_DEVICE
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    call.flags = 0
    var view = call.dst
    var matrix = ManifoldMatrix(view.rows, view.cols)
    if view.home == MEMBER_HOME_DEVICE:
        matrix.device = view.data
        matrix.device_key = Int(plan.params[3])  # the image key of the state's route (`_mani_image`)
        matrix.device_entry = plan.route.entry
        matrix.on_device = True
        matrix.lent_device = True
    elif view.data != 0 and view.rows * view.cols > 0:
        matrix.lent = view.data
    else:
        matrix.words = List[Float32](length=1, fill=0.0)
        matrix.has_words = True
    matrix.pin = owner
    return PythonObject(alloc=matrix^)


def _mani_public_plan(model: PythonObject, settings: ManifoldSettings, binding: PythonObject, kind: Int, count: Int,
    helper_word: Int, helper: PythonObject, context: PythonObject, mut pins: PythonObject) raises -> MemberPlan:
    """The manifold member plan (LLE `helper_word` XDECOMP_LLE_HELPER_WORD, MDS -1) for the estimator's image (`binding`, the route owner): the held state's when it was
    made for this binding (a refit resolves nothing), else resolved ONCE with what the old door's `_mani_kit` /
    `mk_image` read (`_mani_route` over `binding` itself: the image and the helper image words). `helper`: an
    explicit LLE helper image (the fit's args[1], `_mani_helper`), None otherwise; a fit given one resolves its plan
    on it (no held plan reused: that plan's helper words may be another image's). No scope transport: a public
    door never passes a scope (the old door had none). `pins` receives what keeps the route's images loaded."""
    var prior = member_held_route_plan(model, binding, _mani_hold(context))
    if prior.published and prior.plan.kind == kind and helper is None:
        # the held owner's pins are (route pins, the fitted owners it is keyed on): the route's are item 0, so a
        # refit pins the images again and never the previous fit's owners. An LLE route built on an explicit helper
        # image (its third route pin a 1-tuple, `_mani_route`) is not reused by a fit that names none (audit lane A5,
        # wave 5 second run): the old door resolved the default mode's image on every fit. One item read and one
        # type compare per LLE refit.
        var held_pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        var route_pins = held_pins[0]
        if helper_word < 0 or not (py_type(route_pins[2]) is builtin_types()[].t_tuple):
            pins = route_pins
            var moved = MemberPlan()
            swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
            return moved^
    var owner = MemberOwner()
    var words = List[Float64](length=count, fill=0.0)
    words[0] = Float64(kind)
    # `binding` is the image the caller resolved (`_mani_binding`), so the route is built on it: the same module
    # `_mani_route`'s own lookup selected for the estimator, and an explicit module where one was passed (wave 5)
    _mani_route(model, settings.values, settings, helper_word, context, binding, helper, owner, words)
    var plan = owner.plan.copy()
    plan.route.flags &= ~SEQ_ROUTE_STORE
    plan.route.has_fifth = False
    plan.family = MEMBER_FAMILY_XDECOMP
    plan.kind = kind
    plan.member = member_resolve_family(MEMBER_FAMILY_XDECOMP, plan.route)
    plan.params = words^
    pins = owner.pins
    return plan^


def _lle_refusal(error: Error) raises -> Error:
    """The old door's refusal words for a refused subspace iteration: the member prints its numbers with Mojo's
    float format; the door printed the change with Python's '.3g' and the norms as a Python list's repr. Refusal
    path only."""
    var text = String(error)
    var b = native_loaded_module("builtins")
    var bt = builtin_types()
    var change = String("(last subspace change ")
    var at = text.find(change)
    if text.find("did not settle in") >= 0 and at >= 0:
        var start = at + change.byte_length()
        var end = text.find(")", start)
        if end > start:
            var number = py_call(bt[].t_float, PythonObject(String(text[byte=start:end])))
            var shown = String(py=py_call(b.format, number, PythonObject(".3g")))
            return Error(String(text[byte=0:start]) + shown + String(text[byte=end:]))
    var norms = String("squared norm [")
    at = text.find(norms)
    if text.find("(not unit)") >= 0 and at >= 0:
        var start = at + norms.byte_length()
        var end = text.find("]", start)
        if end > start:
            var items = Python.list()
            var pieces = String(text[byte=start:end]).split(", ")
            for i in range(len(pieces)):  # driver-loop: the refused columns (n_components), refusal path only
                _ = py_call(items.append, py_call(bt[].t_float, PythonObject(String(pieces[i]))))
            return Error(String(text[byte=0:at]) + "squared norm " + family_repr(items) + String(text[byte=end + 1:]))
    return error


def _lle_pack_views(model: PythonObject, settings: ManifoldSettings, binding: PythonObject, context: PythonObject,
    plan: MemberPlan, state: Int, pins: PythonObject, nn: Int, fit: Bool, mut embedding: PythonObject) raises -> PythonObject:
    """PACK: `state` to the estimator's held owner, keyed on the two `_ManifoldMatrix` owners the transform reads
    (`_fit_X`, `embedding_m_`; `_mani_owner_key`, both pinned by the held owner). `fit`: the old `_lle_fit` PACK
    in its order (numeric_mode_, embedding_m_, embedding_, reconstruction_error_, _fit_X, _knn, n_features_in_),
    embedding_ a FRESH float32 Array (the old `mk_out2` copy: a user write into it never reaches the held state,
    as the old transform read the private embedding_m_); `embedding` receives it. Not `fit` (the import fallback):
    nothing is re-published (the old transform never wrote a field); the key is the two owners the import read.
    Returns the owner."""
    var fields = settings.fields
    var call = MemberCall(plan.route, state)
    var features = 0
    var error = 0.0
    var em = MemberMatrix()
    # every Python read and allocation before the keep is inside a try that frees the state (round 3 safety,
    # NEW-TO-KEEP): the hold context, the import's two owners and keys, the owner's pins
    var hold = PythonObject(None)
    var fit_held = PythonObject(None)
    var em_held = PythonObject(None)
    var kept = List[Int](capacity=4)
    var held_pins = PythonObject(None)
    try:
        var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        features = Int(scalars[1])
        error = scalars[3]
        # embedding_m_ is on the host (the fit moved it, as the old `mk_out2`); _fit_X is viewed below on the side
        # the fit left it (no export here: a device-only one would come down)
        em = _export(plan, call, XDECOMP_BLOCK_COMPONENTS)
        hold = _mani_hold(context)
        if not fit:
            # the import fallback: keyed on the two owners the import read, pinned (see `_mani_owner_key`)
            fit_held = py_get(fields, "_fit_X")
            em_held = py_get(fields, "embedding_m_")
            _mani_owner_key(kept, fit_held)
            _mani_owner_key(kept, em_held)
            held_pins = Python.tuple(pins, fit_held, em_held)
        else:
            held_pins = Python.tuple(pins)
            embedding = _mani_public(em, context)  # the old `mk_out2`: one copy, as before
    except e:
        member_free(plan, call)
        raise e^
    if not fit:
        var imported = member_held_object_keep(model, binding, hold, held_pins, plan, state, List[Float64]())
        member_held_view_identify(imported, kept, List[Int]())
        return imported
    # The old PACK's two `mk_owner`s MOVED the matrices into the owners; here they are VIEWS of the state's two
    # blocks pinned by the held owner (audit round 1, D1; THE VIEW FORM), which pins only the route's images.
    var owner = member_held_object_keep(model, binding, hold, held_pins, plan, state, List[Float64]())
    var em_owner = _mani_view(owner, plan, call, XDECOMP_BLOCK_COMPONENTS)
    var fit_owner = _mani_view(owner, plan, call, XDECOMP_BLOCK_COMPONENTS + 1)
    var keys = List[Int](capacity=4)
    _mani_owner_key(keys, fit_owner)
    _mani_owner_key(keys, em_owner)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, "numeric_mode_", settings.mode)
    py_setitem(fields, "embedding_m_", em_owner)
    py_setitem(fields, "embedding_", embedding)
    py_setitem(fields, "reconstruction_error_", PythonObject(error))
    py_setitem(fields, "_fit_X", fit_owner)
    py_setitem(fields, "_knn", PythonObject(nn))
    py_setitem(fields, "n_features_in_", PythonObject(features))
    return owner


def _mani_binding(settings: ManifoldSettings, args: PythonObject, model: PythonObject,
    context: PythonObject) raises -> PythonObject:
    # The old `_mani_arguments`: the estimator's x_decomp image of the requested mode. The public shell passes no
    # module; an explicit module in args[0] (an internal caller's slot) is the image, as the old door admitted it
    # for every operation of the four (`mk_image` refuses a non-module in the route resolve, as before). args[1],
    # the default mode's image, is read by the LocallyLinearEmbedding fit only (its helper image, `_mani_helper`),
    # as the old door read it. (Audit lane A5, wave 5: LLE and Isomap refused both slots since wave 4h.)
    if len(args) < 2:
        raise Error("TypeError: manifold operation requires two binding slots")
    var given = args[0]  # a local, never `return args[0]` (the borrowed-argument tail-call rule)
    if not (given is None):
        return given
    return estimator_binding_routed(model, settings.mode, "_mojolearn_x_decomp", mani_route_context(context))


def _mani_helper(args: PythonObject) raises -> PythonObject:
    """The LocallyLinearEmbedding fit's explicit helper image (the old `_lle_fit`'s args[1]), None when the slot is
    empty (the default mode's image is then the estimator's route, `_mani_route`)."""
    var given = args[1]  # a local (the borrowed-argument tail-call rule)
    return given


def lle_public_fit(model: PythonObject, settings: ManifoldSettings, args: PythonObject, x: ArrayMetadata,
    context: PythonObject) raises -> PythonObject:
    """`LocallyLinearEmbedding.fit(X)` / fit_transform: returns embedding_ (the caller returns the model for fit)."""
    var binding = _mani_binding(settings, args, model, context)
    classical_connect_numpy(context)
    var lle = mani_lle_plan(settings.values, context)  # before X, as the old door
    var pins = PythonObject(None)
    var plan = _mani_public_plan(model, settings, binding, XDECOMP_KIND_LLE, XDECOMP_LLE_PARAM_COUNT,
        XDECOMP_LLE_HELPER_WORD, _mani_helper(args), context, pins)
    plan.params[4] = Float64(lle.method)
    plan.params[5] = Float64(lle.nn)
    plan.params[6] = Float64(lle.nc)
    plan.params[7] = lle.reg
    plan.params[8] = lle.tol
    plan.params[9] = 1.0 if lle.auto_solver else 0.0
    plan.params[10] = Float64(lle.max_iter)
    plan.params[11] = Float64(lle.seed)
    var call = member_new(plan)
    call.x = MemberMatrix(x.source.addr, x.source.rows, x.source.cols)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = pins
        member_free(plan, call)
        var refused = _lle_refusal(error)
        raise refused^
    _ = x
    var embedding = PythonObject(None)
    _ = _lle_pack_views(model, settings, binding, context, plan, call.state, pins, lle.nn, True, embedding)
    return embedding


def lle_public_transform(model: PythonObject, settings: ManifoldSettings, args: PythonObject, x: ArrayMetadata,
    context: PythonObject) raises -> PythonObject:
    """`LocallyLinearEmbedding.transform(X)` by the held state, `_knn` and `reg` read now (`call.params`)."""
    var fields = settings.values
    var nk = mani_keys()
    _mani_check(model, fields, "embedding_m_")
    var binding = _mani_binding(settings, args, model, context)
    classical_connect_numpy(context)
    var bt = builtin_types()
    var keys = List[Int](capacity=4)
    _mani_owner_key(keys, py_get(fields, nk[].k__fit_X))
    _mani_owner_key(keys, py_get(fields, nk[].k_embedding_m_))
    var held = member_held_object_view(model, binding, _mani_hold(context), keys, List[Float64]())
    var em_owner = PythonObject(None)
    if not held.published:
        # The old `_lle_transform`'s reads in its order (round 2, behaviour): the two owners by name
        # (AttributeError), then _fit_X's `mk_fitted` (None / not an owner), BEFORE `_knn` and `reg`; embedding_m_'s
        # after them. A hit has both owners (their identities are the keys), so this runs on the miss only.
        var fit_owner = mani_field(fields, nk[].k__fit_X, "_fit_X")
        em_owner = mani_field(fields, nk[].k_embedding_m_, "embedding_m_")
        if fit_owner is None:
            raise Error("RuntimeError: fitted manifold matrix _fit_X is missing")
        _ = fit_owner.downcast_value_ptr[ManifoldMatrix]()[].rows
    var nn = _mani_int(mani_field(fields, nk[].k__knn, "_knn"), context)
    var reg = Float64(py=py_call(bt[].t_float, mani_field(fields, nk[].k_reg, "reg")))
    if not held.published:
        # THE VIEW HOLD's import fallback: _fit_X and embedding_m_ imported ONCE, kept keyed on those two owners
        if em_owner is None:
            raise Error("RuntimeError: fitted manifold matrix embedding_m_ is missing")
        var pins = PythonObject(None)
        var plan = _mani_public_plan(model, settings, binding, XDECOMP_KIND_LLE, XDECOMP_LLE_PARAM_COUNT,
        XDECOMP_LLE_HELPER_WORD, PythonObject(None), context, pins)
        plan.params[5] = Float64(nn)
        plan.params[6] = Float64(em_owner.downcast_value_ptr[ManifoldMatrix]()[].cols)
        plan.params[7] = reg
        var state = _lle_state(fields, context, plan, True)
        var embedding = PythonObject(None)
        held.keeper = _lle_pack_views(model, settings, binding, context, plan, state, pins, nn, False, embedding)
        held.plan = plan^
        held.state = state
        held.published = True
    var rows = x.source.rows
    var width = Int(held.plan.params[6])
    var words = Array[Float64, XDECOMP_LLE_PARAM_COUNT](fill=0.0)
    words[0] = Float64(XDECOMP_KIND_LLE)
    words[5] = Float64(nn)
    words[7] = reg
    var out = family_array(Python.tuple(rows, width), "<f4", context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.source.addr, rows, x.source.cols)
    call.dst = MemberMatrix(Int(py=classical_address(out)), rows, width)
    call.params = Int(words.unsafe_ptr())
    call.param_count = XDECOMP_LLE_PARAM_COUNT
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = held.keeper
        raise released_error^
    _ = words[0]
    _ = x
    _ = held.keeper
    return out


# ------------------------------------------------------------ Isomap (lane typed-core-L5, wave 4i)
# The old door (bindings/mani_decomp_native_door.mojo `_iso_fit` / `_iso_transform` / `_iso_reconstruction_error`,
# recoverable at the parent of the switch commit): one kit RUN per call over the estimator's x_decomp image. Here:
# UNPACK as the old door (mani_iso_plan before the image, the X the manifold entry admitted), RUN by the member
# (kind 16: the same iso_fit_run / iso_transform_run / iso_reconstruction_error_run on the same image), PACK in
# the old order with the same copies (embedding_ the fit's output, dist_matrix_ and the nine `_ManifoldMatrix`
# owners copied from the state's blocks, as `mk_out2` / `mk_owner`). THE VIEW HOLD keyed on the seven owners the
# queries read (`_mani_owner_key`, pinned; under the entry's shared context): transform and reconstruction_error
# find the held state, else import those owners ONCE. `_knn`, `_kind`, `_pw` and radius are read per call, as the old transform did.


def _iso_public_words(prefix: List[Float64], knn: Int, kind: Int, pw: Float64, use_radius: Bool, radius: Float64,
    text: String, nc: Int) -> List[Float64]:
    """The Isomap words (core/xdecomp_member.mojo kind 16): the route words [0 .. 3] of `prefix`, [4] n_neighbors
    (-1 for a radius model), [5] metric kind, [6] p, [8] n_components, a radius model's [9 .. 11] and its text."""
    var words = List[Float64](length=XDECOMP_ISOMAP_PARAM_COUNT, fill=0.0)
    for i in range(4):  # small-loop(the four route words)
        words[i] = prefix[i]
    words[4] = Float64(-1 if use_radius else knn)
    words[5] = Float64(kind)
    words[6] = pw
    words[8] = Float64(nc)
    if use_radius:
        words[9] = 1.0
        words[10] = radius
        words[11] = Float64(text.byte_length())
        member_words_append_text(words, text)
    return words^


#: THE CALLER of a partial Isomap import (round 2, behaviour): the hold word of a state that holds only what
#: that query reads (`_iso_public_held`); a complete import (both queries' owners) has no word.
comptime _ISO_READS_TRANSFORM = 1
comptime _ISO_READS_RECON = 2


def _iso_complete(fields: PythonObject, derive: Bool) raises -> Bool:
    """True when every owner BOTH queries read is a `_ManifoldMatrix` (the import of all seven then refuses nothing
    either old query would not have refused). Miss path only."""
    var names: List[String] = ["_fit_X", "dist_matrix_m_", "_k_col", "_k_all", "_Kc", "eigenvalues_m_"]
    names.append(String("eigenvectors_m_") if derive else String("_iso_v_m_"))
    for j in range(len(names)):  # driver-loop: seven owners, once per import
        var value = py_get(fields, PythonObject(names[j]))
        if value is None:
            return False
        try:
            _ = value.downcast_value_ptr[ManifoldMatrix]()[].rows
        except:
            return False
    return True


def _iso_public_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, reads: Int) raises -> Int:
    # THE VIEW HOLD's import fallback: what `_iso_transform` and `_iso_reconstruction_error` read (_fit_X,
    # dist_matrix_m_, _k_col, _k_all, _iso_v_m_; _Kc, eigenvalues_m_), once. A model saved before _iso_v_m_ was
    # kept: it is made here, once per miss, from eigenvalues_m_ / eigenvectors_m_ with the fit's kit operations, as
    # the old transform made it per call (`_mani_state` `iso_derive`; lane w6-FW-TB, the orchestrator's decision;
    # was refused). The member's transform is unchanged: a hit reads the imported block as before.
    # `reads` (round 2, behaviour): 0 all seven; _ISO_READS_TRANSFORM only the transform's five (the old
    # `_iso_transform` :423-451 never read _Kc / eigenvalues_m_); _ISO_READS_RECON only _Kc and eigenvalues_m_, in
    # the old `_iso_reconstruction_error`'s order (:480-483), so a model missing the other query's owners is served
    # as before instead of refused.
    var derive = py_get(fields, "_iso_v_m_") is None
    var components = py_get(fields, "n_connected_components_")
    # all seven in the old order (_fit_X, dist_matrix_m_, _k_col, _k_all, _iso_v_m_, _Kc, eigenvalues_m_), or the
    # caller's own: blocks 8, 0, 1, 2, 7 (transform), 6, 3 (reconstruction_error)
    var names = List[String](capacity=7)
    var blocks = List[Int](capacity=7)
    var width_of = 4
    if reads != _ISO_READS_RECON:
        names.append(String("_fit_X"))
        names.append(String("dist_matrix_m_"))
        names.append(String("_k_col"))
        names.append(String("_k_all"))
        names.append(String("_iso_v_m_"))
        blocks.append(8)
        blocks.append(0)
        blocks.append(1)
        blocks.append(2)
        blocks.append(7)
    if reads != _ISO_READS_TRANSFORM:
        names.append(String("_Kc"))
        names.append(String("eigenvalues_m_"))
        blocks.append(6)
        blocks.append(3)
    if reads == _ISO_READS_RECON:
        width_of = 1
        derive = False
    # n_connected_components_: read by neither old query; 1 when it does not convert. The owners in the old
    # words (`_mani_state` query).
    var fourth = 1.0
    if components is not None:
        try:
            fourth = Float64(decomp_int(components))
        except:
            fourth = 1.0
    return _mani_state(fields, context, plan, names, blocks, 9, width_of, fourth, True, derive)


def iso_public_fit(model: PythonObject, settings: ManifoldSettings, args: PythonObject, x: ArrayMetadata,
    context: PythonObject) raises -> PythonObject:
    """`Isomap.fit(X)` / fit_transform: returns embedding_ (the caller returns the model for fit)."""
    classical_connect_numpy(context)
    var iso = mani_iso_plan(settings.values, context)  # before the image, as the old door
    var binding = _mani_binding(settings, args, model, context)
    var pins = PythonObject(None)
    var plan = _mani_public_plan(model, settings, binding, XDECOMP_KIND_ISOMAP, XDECOMP_ISOMAP_PARAM_COUNT, -1,
        PythonObject(None), context, pins)
    var text = String("")
    if iso.use_radius:
        text = family_str(py_get(settings.values, "radius"))
    plan.params = _iso_public_words(plan.params, iso.nn, iso.kind, iso.pw, iso.use_radius, iso.radius, text, iso.nc)
    plan.params[7] = 1.0 if iso.topk else 0.0
    var call = member_new(plan)
    var rows = x.source.rows
    call.x = MemberMatrix(x.source.addr, rows, x.source.cols)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = pins
        member_free(plan, call)
        raise error^
    _ = x
    var nk = mani_keys()
    var fields = settings.fields
    var embedding = PythonObject(None)
    var dist = PythonObject(None)
    var scalars_view = MemberMatrix()
    var hold = PythonObject(None)
    var held_pins = PythonObject(None)
    try:
        scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        var components = Int(scalars[3])
        plan.params[8] = scalars[2]   # the fitted width: the transform's output columns
        if components > 1:
            metric_warn("The number of connected components of the neighbors graph is " + String(components)
                        + " > 1. Completing the graph to fit Isomap might be slow.",
                        native_loaded_module("builtins").UserWarning, context)
        # the old PACK's two public copies (`mk_out2`), from the state's blocks
        dist = _mani_public(_export(plan, call, XDECOMP_BLOCK_COMPONENTS), context)
        embedding = _mani_public(_export(plan, call, XDECOMP_BLOCK_COMPONENTS + 5), context)
        # the keep's hold context and pins, inside the try (round 3 safety, NEW-TO-KEEP: a raise frees the state)
        hold = _mani_hold(context)
        held_pins = Python.tuple(pins)
    except e:
        member_free(plan, call)
        raise e^
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var components = Int(scalars[3])
    var features = Int(scalars[1])
    # The old PACK's nine `mk_owner`s MOVED the RUN's matrices into the owners (no copy). Here the state holds them
    # once and the nine owners are VIEWS of its blocks pinned by the held owner (audit round 1, D1; THE VIEW FORM):
    # the owner first (it pins only the route's images: never its own views), then the views, then the keys of
    # the seven the queries read (`_mani_owner_key`). Matrix blocks 0 d, 1 col, 2 allm, 3 w, 4 v, 5 em, 6 kc, 7 iv,
    # 8 fit_x.
    var owner = member_held_object_keep(model, binding, hold, held_pins, plan, call.state, List[Float64]())
    var owners = List[PythonObject]()
    for block in range(9):  # driver-loop: the nine fitted matrices, once per fit
        owners.append(_mani_view(owner, plan, call, XDECOMP_BLOCK_COMPONENTS + block))
    var keys = List[Int](capacity=14)
    _mani_owner_key(keys, owners[8])
    _mani_owner_key(keys, owners[0])
    _mani_owner_key(keys, owners[1])
    _mani_owner_key(keys, owners[2])
    _mani_owner_key(keys, owners[7])
    _mani_owner_key(keys, owners[6])
    _mani_owner_key(keys, owners[3])
    member_held_view_identify(owner, keys, List[Int]())
    # the old `_iso_fit` PACK, in its order
    py_setitem(fields, nk[].k_numeric_mode_, settings.mode)
    py_setitem(fields, nk[].k__kind, PythonObject(iso.kind))
    py_setitem(fields, nk[].k__pw, PythonObject(iso.pw))
    py_setitem(fields, nk[].k_n_connected_components_, PythonObject(components))
    py_setitem(fields, nk[].k_dist_matrix_m_, owners[0])
    py_setitem(fields, nk[].k_dist_matrix_, dist)
    py_setitem(fields, nk[].k__k_col, owners[1])
    py_setitem(fields, nk[].k__k_all, owners[2])
    py_setitem(fields, nk[].k_eigenvalues_m_, owners[3])
    py_setitem(fields, nk[].k_eigenvectors_m_, owners[4])
    py_setitem(fields, nk[].k_embedding_m_, owners[5])
    py_setitem(fields, nk[].k_embedding_, embedding)
    py_setitem(fields, nk[].k__fit_X, owners[8])
    py_setitem(fields, nk[].k__knn, PythonObject(None) if iso.use_radius else PythonObject(iso.nn))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
    py_setitem(fields, nk[].k__Kc, owners[6])
    py_setitem(fields, nk[].k__iso_v_m_, owners[7])
    return embedding


def _iso_public_held(model: PythonObject, settings: ManifoldSettings, args: PythonObject,
    context: PythonObject, reads: Int) raises -> MemberHeldView:
    """The held Isomap state of this estimator (keyed on the seven fitted `_ManifoldMatrix` owners its queries
    read, `_mani_owner_key`), else those owners imported ONCE and kept under their identities, pinned (nothing
    re-published). `reads` the caller (_ISO_READS_TRANSFORM / _ISO_READS_RECON): when the other query's owners are
    not all there, only the caller's are imported and the state carries the word [reads], so it serves that caller
    alone (the second lookup runs on a miss only: a fitted model hits the first, as before)."""
    var fields = settings.values
    var nk = mani_keys()
    var binding = _mani_binding(settings, args, model, context)
    var keys = List[Int](capacity=14)
    _mani_owner_key(keys, py_get(fields, nk[].k__fit_X))
    _mani_owner_key(keys, py_get(fields, nk[].k_dist_matrix_m_))
    _mani_owner_key(keys, py_get(fields, nk[].k__k_col))
    _mani_owner_key(keys, py_get(fields, nk[].k__k_all))
    var iv = py_get(fields, nk[].k__iso_v_m_)  # read once: its key here, the import's choice below
    _mani_owner_key(keys, iv)
    _mani_owner_key(keys, py_get(fields, nk[].k__Kc))
    _mani_owner_key(keys, py_get(fields, nk[].k_eigenvalues_m_))
    var hold = _mani_hold(context)
    var held = member_held_object_view(model, binding, hold, keys, List[Float64]())
    if held.published:
        return held^
    var partial_words: List[Float64] = [Float64(reads)]
    held = member_held_object_view(model, binding, hold, keys, partial_words)
    if held.published:
        return held^
    # A model saved before `_iso_v_m_` was kept (lane w6-FW-TB): its import MAKES that block from eigenvalues_m_
    # and eigenvectors_m_ (`_iso_public_state`). Decided here, on the miss only (audit lane ATB, 2026-12-05: the
    # test and an eighth key, eigenvectors_m_, sat before the lookup, so every transform of every model paid them):
    # the hit path is the seven keys it was before that lane, the absent `_iso_v_m_` keying None's identity, the
    # same on every call, so such a model hits from its second call. A replaced eigenvalues_m_ misses (keyed); a
    # replaced eigenvectors_m_ alone is not keyed (the difference is listed in the audit's RESULT).
    var derive = iv is None
    # complete: both queries' owners present, all seven imported (no word); else the caller's own (word [reads])
    var scope = 0 if _iso_complete(fields, derive) else reads
    var pins = PythonObject(None)
    var plan = _mani_public_plan(model, settings, binding, XDECOMP_KIND_ISOMAP, XDECOMP_ISOMAP_PARAM_COUNT, -1,
        PythonObject(None), context, pins)
    var width = 0
    if scope == _ISO_READS_RECON:
        pass  # the old reconstruction_error read neither _iso_v_m_ nor eigenvectors_m_; no transform reads this state
    elif not derive:
        width = iv.downcast_value_ptr[ManifoldMatrix]()[].cols
    else:
        # the block the import makes has eigenvectors_m_'s columns (eigenvectors / sqrt(eigenvalues)); an absent
        # owner is refused by the import below in the old transform's words
        var vectors = py_get(fields, nk[].k_eigenvectors_m_)
        if vectors is not None:
            width = vectors.downcast_value_ptr[ManifoldMatrix]()[].cols
    plan.params = _iso_public_words(plan.params, 0, 0, 0.0, False, 0.0, String(""), width)
    # the seven owners the import reads, pinned so their identities (the keys) stay theirs while held; built
    # before the import (round 3 safety, NEW-TO-KEEP: nothing raises between the import's NEW and the keep)
    var kept = Python.tuple(pins, py_get(fields, nk[].k__fit_X), py_get(fields, nk[].k_dist_matrix_m_),
        py_get(fields, nk[].k__k_col), py_get(fields, nk[].k__k_all), py_get(fields, nk[].k__iso_v_m_),
        py_get(fields, nk[].k__Kc), py_get(fields, nk[].k_eigenvalues_m_))
    var state = _iso_public_state(fields, context, plan, scope)
    var held_words = List[Float64]()
    if scope != 0:
        held_words.append(Float64(scope))
    held.keeper = member_held_object_keep(model, binding, hold, kept, plan, state, held_words^)
    member_held_view_identify(held.keeper, keys, List[Int]())
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def iso_public_transform(model: PythonObject, settings: ManifoldSettings, args: PythonObject, x: ArrayMetadata,
    context: PythonObject) raises -> PythonObject:
    """`Isomap.transform(X)` by the held state, `_knn`, `_kind`, `_pw` and radius read now (`call.params`)."""
    var fields = settings.values
    var nk = mani_keys()
    _mani_check(model, fields, "embedding_m_")
    classical_connect_numpy(context)
    var held = _iso_public_held(model, settings, args, context, _ISO_READS_TRANSFORM)
    # the old transform's per-call reads, in its order
    var knn = mani_field(fields, nk[].k__knn, "_knn")
    var kind = _mani_int(mani_field(fields, nk[].k__kind, "_kind"), context)
    var pw = _mani_float(mani_field(fields, nk[].k__pw, "_pw"), context)
    var use_radius = knn is None
    var radius = 0.0
    var text = String("")
    var nn = 0
    if use_radius:
        var value = mani_field(fields, nk[].k_radius, "radius")
        radius = _mani_f32(_mani_float(value, context))
        text = family_str(value)
    else:
        nn = _mani_int(knn, context)
    var width = Int(held.plan.params[8])
    var words = _iso_public_words(held.plan.params, nn, kind, pw, use_radius, radius, text, width)
    var rows = x.source.rows
    var out = family_array(Python.tuple(rows, width), "<f4", context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.source.addr, rows, x.source.cols)
    call.dst = MemberMatrix(Int(py=classical_address(out)), rows, width)
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = held.keeper
        raise released_error^
    _ = len(words)
    _ = x
    _ = held.keeper
    return out


def iso_public_reconstruction_error(model: PythonObject, settings: ManifoldSettings, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`Isomap.reconstruction_error()` by the held state (XDECOMP_ISO_RECON)."""
    _mani_check(model, settings.values, "embedding_m_")
    var held = _iso_public_held(model, settings, args, context, _ISO_READS_RECON)
    var error = Array[Float64, 1](fill=0.0)
    var call = MemberCall(held.plan.route, held.state)
    call.flags = XDECOMP_ISO_RECON
    call.dst = MemberMatrix(Int(error.unsafe_ptr()), 1, 1, MEMBER_F64)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = held.keeper
        raise released_error^
    var value = error[0]
    _ = held.keeper
    return PythonObject(value)


# ------------------------------------------------------------ ClassicalMDS (lane typed-core-L5, wave 5)
# The old door (bindings/mani_decomp_native_door.mojo `_cmds_fit`, recoverable at the parent of the switch commit):
# the estimator's x_decomp image as a kit, X admitted into it, the metric and n_components read, `cmds_core`,
# PACK of dissimilarity_matrix_, eigenvalues_, embedding_m_ and embedding_. Here: the settings read in the old
# words before one member FIT (kind 19: the same `cmds_core` on the same image, moved), PACK in the old order
# with dissimilarity_matrix_, eigenvalues_ and embedding_ VIEWS of the state's blocks (were copies; mojolearn Arrays
# as before) pinned by the estimator's held owner, embedding_m_ the `_ManifoldMatrix` copy the old PACK made. An
# explicit first binding slot is the image, as the old door admitted it. ClassicalMDS has no query.


def cmds_public_fit(model: PythonObject, settings: ManifoldSettings, args: PythonObject, x: ArrayMetadata,
    context: PythonObject) raises -> PythonObject:
    """`ClassicalMDS.fit(X)` / fit_transform (the caller returns the model for fit); returns embedding_."""
    # the old order: the binding slots (`_mani_arguments`, an explicit first slot admitted), then NumPy's connection
    var binding = _mani_binding(settings, args, model, context)
    classical_connect_numpy(context)
    var fields = settings.values
    var nk = mani_keys()
    var pins = PythonObject(None)
    var plan = _mani_public_plan(model, settings, binding, XDECOMP_KIND_CMDS, XDECOMP_CMDS_PARAM_COUNT, -1,
        PythonObject(None), context, pins)
    var spec = _mani_metric(mani_field(fields, nk[].k_metric, "metric"),
                            mani_field(fields, nk[].k_metric_params, "metric_params"), "ClassicalMDS", context)
    var nc = _mani_int(mani_field(fields, nk[].k_n_components, "n_components"), context)
    plan.params[4] = Float64(spec[0])
    plan.params[5] = spec[1]
    plan.params[6] = Float64(nc)
    var call = member_new(plan)
    call.x = MemberMatrix(x.source.addr, x.source.rows, x.source.cols)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = pins
        member_free(plan, call)
        raise error^
    _ = x
    var state = call.state
    var features = 0
    var dis = MemberMatrix()
    var values = MemberMatrix()
    var em = MemberMatrix()
    var embedding_m = PythonObject(None)
    var out = MemberCall(plan.route, state)
    var hold = PythonObject(None)
    var held_pins = PythonObject(None)
    try:
        var scalars_view = _export(plan, out, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        features = Int(scalars[1])
        dis = _export(plan, out, XDECOMP_BLOCK_COMPONENTS)
        values = _export(plan, out, XDECOMP_BLOCK_COMPONENTS + 1)
        em = _export(plan, out, XDECOMP_BLOCK_COMPONENTS + 2)
        embedding_m = _mani_owner(em)  # the old `mk_owner`
        # the route's pins as item 0, as every manifold owner keeps them (`_mani_public_plan` reads item 0); the
        # keep's arguments inside the try (round 3 safety, NEW-TO-KEEP: a raise frees the state)
        hold = _mani_hold(context)
        held_pins = Python.tuple(pins)
    except error:
        member_free(plan, out)
        raise error^
    var owner = member_held_object_keep(model, binding, hold, held_pins, plan, state, List[Float64]())
    # mojolearn Arrays, as the old `mk_out` made them (`family_array` over THIS context's Array class, never a NumPy
    # array): the manifold context has no `output_context` (manifold_input adds one only around a sparse densify)
    var dissimilarity = member_view_native_array(owner, dis.data, dis.rows, dis.cols, "<f4", context)
    var eigenvalues = member_view_native_array(owner, values.data, values.rows * values.cols, 0, "<f4", context)
    var embedding = member_view_native_array(owner, em.data, em.rows, em.cols, "<f4", context)
    # THE OBJECT KEY of the two published views (no query reads them: a refit's plan reuse finds this owner)
    var keys = List[Int](capacity=4)
    member_held_key(keys, dissimilarity, dis.data)
    member_held_key(keys, embedding, em.data)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(settings.fields, nk[].k_numeric_mode_, settings.mode)
    py_setitem(settings.fields, nk[].k_dissimilarity_matrix_, dissimilarity)
    py_setitem(settings.fields, nk[].k_eigenvalues_, eigenvalues)
    py_setitem(settings.fields, nk[].k_embedding_m_, embedding_m)
    py_setitem(settings.fields, nk[].k_embedding_, embedding)
    py_setitem(settings.fields, nk[].k_n_features_in_, PythonObject(features))
    return embedding


# ------------------------------------------------------------ MDS (lane typed-core-L5, wave 4h)
# The old door (bindings/mani_decomp_native_door.mojo `_mds_fit`, recoverable at 2852b90f30): the dissimilarities,
# then the settings read, then the SMACOF starts. Here: the settings read in the old order before one member FIT
# (kind 18: the same mds_dissimilarity_run / mds_fit_run on the same image), an `init` array admitted as the old
# door did and LENT in `call.y` (XDECOMP_MDS_INIT_LENT, no copy); PACK in the old order with dissimilarity_matrix_
# and embedding_ VIEWS of the state's blocks (were copies), pinned by the estimator's held owner. MDS has no query.


def mds_public_fit(model: PythonObject, settings: ManifoldSettings, args: PythonObject, x: ArrayMetadata,
    context: PythonObject) raises -> PythonObject:
    """`MDS.fit_transform(X, init=init)` (fit: the caller returns the model); returns embedding_. args = (None,
    None, X, init)."""
    var binding = _mani_binding(settings, args, model, context)  # an explicit first slot, as before
    classical_connect_numpy(context)
    var bt = builtin_types()
    var fields = settings.values
    var nk = mani_keys()
    var pins = PythonObject(None)
    var plan = _mani_public_plan(model, settings, binding, XDECOMP_KIND_MDS, XDECOMP_MDS_PARAM_COUNT, -1,
        PythonObject(None), context, pins)
    var spec = _mani_metric(mani_field(fields, nk[].k_metric, "metric"),
                            mani_field(fields, nk[].k_metric_params, "metric_params"), "MDS", context)
    var metric_mds = _mani_truth(mani_field(fields, nk[].k_metric_mds, "metric_mds"), context)
    var normalized = mani_field(fields, nk[].k_normalized_stress, "normalized_stress")
    var norm = (normalized is PythonObject(True)) or (_mani_eq(normalized, "auto", context) and not metric_mds)
    var nc = _mani_int(mani_field(fields, nk[].k_n_components, "n_components"), context)
    var seed = _mani_seed(mani_field(fields, nk[].k_random_state, "random_state"))
    var init_arg = args[3]
    var init = mani_field(fields, nk[].k_init, "init")
    var defaults = MdsPlan()
    var init_code = defaults.init
    var restarts = defaults.restarts
    var seed_word = defaults.seed
    var init_pin = ArrayPin()
    var init_meta = Optional[ArrayMetadata]()
    if not (init_arg is None):
        init_meta = Optional(admit_family_meta(init_arg, 2, "init", context, init_pin, True))
        init_code = MDS_INIT_ARRAY
    elif _mani_eq(init, "classical_mds", context):
        init_code = MDS_INIT_CLASSICAL
    elif _mani_eq(init, "random", context):
        init_code = MDS_INIT_RANDOM
        restarts = _mani_int(mani_field(fields, nk[].k_n_init, "n_init"), context)
        seed_word = mk_seed_word(seed)
    else:
        raise Error("init must be 'random', 'classical_mds' or an array")
    plan.params[4] = Float64(spec[0])
    plan.params[5] = spec[1]
    plan.params[6] = 1.0 if metric_mds else 0.0
    plan.params[7] = 1.0 if norm else 0.0
    plan.params[8] = Float64(nc)
    plan.params[9] = Float64(init_code)
    plan.params[10] = Float64(restarts)
    plan.params[11] = Float64(seed_word)
    plan.params[12] = Float64(_mani_int(mani_field(fields, nk[].k_max_iter, "max_iter"), context))
    plan.params[13] = _mani_float(mani_field(fields, nk[].k_eps, "eps"), context)
    var call = member_new(plan)
    call.x = MemberMatrix(x.source.addr, x.source.rows, x.source.cols)
    if init_meta:
        call.flags = XDECOMP_MDS_INIT_LENT
        call.y = MemberMatrix(init_meta.value().source.addr, init_meta.value().source.rows,
            init_meta.value().source.cols)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = pins
        _ = init_pin
        _ = init
        member_free(plan, call)
        raise error^
    _ = init_meta^
    _ = init_pin^  # the door's pin held the init storage through the FIT
    _ = x
    var state = call.state
    var features = 0
    var stress = 0.0
    var iterations = 0
    var dis = MemberMatrix()
    var em = MemberMatrix()
    var out = MemberCall(plan.route, state)
    var hold = PythonObject(None)
    var held_pins = PythonObject(None)
    try:
        var scalars_view = _export(plan, out, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        features = Int(scalars[1])
        stress = scalars[3]
        iterations = Int(scalars[scalars_view.cols - 1])
        dis = _export(plan, out, XDECOMP_BLOCK_COMPONENTS)
        em = _export(plan, out, XDECOMP_BLOCK_COMPONENTS + 1)
        # the route's pins as item 0, as every manifold owner keeps them (`_mani_public_plan` reads item 0); the
        # keep's arguments inside the try (round 3 safety, NEW-TO-KEEP: a raise frees the state)
        hold = _mani_hold(context)
        held_pins = Python.tuple(pins)
    except error:
        member_free(plan, out)
        raise error^
    var owner = member_held_object_keep(model, binding, hold, held_pins, plan, state, List[Float64]())
    # mojolearn Arrays, as the old `mk_out2` made them (`family_array` over THIS context's Array class, never a
    # NumPy array). Wave 5 fix: this read `context["output_context"]`, a key the manifold context does not hold
    # (manifold_input adds it only around a sparse densify), so every MDS fit raised KeyError
    var dissimilarity = member_view_native_array(owner, dis.data, dis.rows, dis.cols, "<f4", context)
    var embedding = member_view_native_array(owner, em.data, em.rows, em.cols, "<f4", context)
    # THE OBJECT KEY of the two published views (no query reads them: a refit's plan reuse finds this owner)
    var keys = List[Int](capacity=4)
    member_held_key(keys, dissimilarity, dis.data)
    member_held_key(keys, embedding, em.data)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(settings.fields, nk[].k_numeric_mode_, settings.mode)
    py_setitem(settings.fields, nk[].k_dissimilarity_matrix_, dissimilarity)
    py_setitem(settings.fields, nk[].k__norm, PythonObject(norm))
    py_setitem(settings.fields, nk[].k_stress_, py_call(bt[].t_float, PythonObject(stress)))
    py_setitem(settings.fields, nk[].k_n_iter_, PythonObject(iterations))
    py_setitem(settings.fields, nk[].k_embedding_, embedding)
    py_setitem(settings.fields, nk[].k_n_features_in_, PythonObject(features))
    return embedding


# ================================================================ THE PUBLIC DOOR: AlternatingLeastSquares
# (audit lane A5, wave 5 second run.) `fit`, `recommend` and `similar_items` of bindings/als_native_door.mojo are
# UNPACK -> member_call -> PACK over this family's member (kind 20: the same core/als_run.mojo steps over the
# same kit). The old door (`als_fit`, `als_query`, `_fitted`, `_typed`, `_topn_pack`; recoverable at the parent of
# the switch commit) read the options and the fitted factors per call; its fit published the two factor arrays as
# copies of the kit's results, and each query wrote its ids and scores ONCE from its per-call kit into two fresh
# stores. Here the factor arrays are VIEWS of the state's blocks (the member made the one copy from the kit), held
# by the estimator's owner (THE OBJECT KEY on item_factors; user_factors an extra key, recommend only; frozen at the
# first query of a resident route, as the door's resident records froze them); a query hands its two final stores
# to the member as THE DESTINATION AS A TABLE OF STORE ADDRESSES, allocated at the bound min(N, n_items) and
# trimmed in place to the count (the same array.array stores, the same typecodes, the same one write per array,
# one owner per array).


def _als_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool, users_held: Bool) raises -> PythonObject:
    """PACK AS VIEWS: `state` to the estimator's held owner (one record write), item_factors (and user_factors when
    `users_held`) views of its blocks. THE KEY (audit lane A5c, wave 6 second run): item_factors, the one block both
    queries read, is the hold's key; user_factors, read by recommend alone, is its EXTRA key (only when the state
    holds that block), so similar_items never reads user_factors and an items-only state serves it.
    `fit`: the old `als_fit` PACK in its order (training_loss_ when asked, user_factors, item_factors, user_factors_,
    item_factors_ (the same objects), fit_loop_). Not `fit` (the import fallback): the imported fields re-pointed (and
    their `_` names when they were the same objects); user_factors is not touched when not imported. Returns the
    owner."""
    var nk = als_keys()
    var call = MemberCall(plan.route, state)
    var scalars_view = MemberMatrix()
    var users = MemberMatrix()
    var items = MemberMatrix()
    try:
        scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        if users_held:
            users = _export(plan, call, XDECOMP_BLOCK_COMPONENTS)
        items = _export(plan, call, XDECOMP_BLOCK_COMPONENTS + 1)
    except error:
        member_free(plan, call)
        raise error^
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var owner = member_held_object_keep(model, entries, context, entries, plan, state, List[Float64]())
    var output = py_item(context, nk[].k_output_context)
    var user_view = PythonObject(None)
    var item_view = member_view_array(owner, items.data, items.rows, items.cols, "<f4", output)
    var keys = List[Int](capacity=2)
    member_held_key(keys, item_view, items.data)
    var extras = List[Int](capacity=2)
    if users_held:
        user_view = member_view_array(owner, users.data, users.rows, users.cols, "<f4", output)
        member_held_key(extras, user_view, users.data)
    member_held_view_identify(owner, keys, extras)
    if not fit:
        var previous_items = py_get(fields, nk[].k_item_factors)
        # the re-point keeps each replaced field's read-only flag (`_prior_frozen_keep`)
        _prior_frozen_keep(item_view, fields, nk[].k_item_factors, fit)
        if users_held:
            var previous_users = py_get(fields, nk[].k_user_factors)
            _prior_frozen_keep(user_view, fields, nk[].k_user_factors, fit)
            py_setitem(fields, nk[].k_user_factors, user_view)
            if previous_users is not None and py_get(fields, nk[].k_user_factors_) is previous_users:
                py_setitem(fields, nk[].k_user_factors_, user_view)
        py_setitem(fields, nk[].k_item_factors, item_view)
        if previous_items is not None and py_get(fields, nk[].k_item_factors_) is previous_items:
            py_setitem(fields, nk[].k_item_factors_, item_view)
        return owner
    if plan.params[8] != 0.0:
        var losses = List[Float64]()
        # the recorded losses follow the member's six head words (core/xdecomp_member.mojo `_ALS_HEAD`)
        for k in range(6, scalars_view.rows * scalars_view.cols):  # driver-loop: the recorded losses, once per fit
            losses.append(scalars[k])
        py_setitem(fields, nk[].k_training_loss_, py_list_f64(losses))
    py_setitem(fields, nk[].k_user_factors, user_view)
    py_setitem(fields, nk[].k_item_factors, item_view)
    py_setitem(fields, nk[].k_user_factors_, user_view)
    py_setitem(fields, nk[].k_item_factors_, item_view)
    # `fit_loop_`: (sweeps, the sweep loop's milliseconds), Mojo values packed once per fit
    var loop = FitLoop(Int(scalars[3]), Int(scalars[4]), True)
    py_setitem(fields, nk[].k_fit_loop_, Python.tuple(PythonObject(loop.iterations), PythonObject(loop.milliseconds())))
    return owner


def als_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`AlternatingLeastSquares.fit(user_items)`: the old `als_fit`'s reads in its order, one member FIT into a NEW
    state (the GIL released, as the door released it around the same run), PACK as views."""
    var nk = als_keys()
    var fields = py_fields(model)
    # New factors replace the old: the held state's device copies go now, before the fit allocates (the old
    # door's `decomp_resident_drop(model)` at this point; audit lane AMISC, wave 6)
    _refit_release_device(model, XDECOMP_KIND_ALS)
    var mode = kit_mode(py_item(fields, nk[].k_numeric_mode), context)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    var entries = decomp_entries_routed(model, fields, mode, context)
    var plan = _kit_public_plan(model, XDECOMP_KIND_ALS, XDECOMP_ALS_PARAM_COUNT, entries, mode, context)
    # `args[0]` (user_items) read here, after the mode and the route, where the old `als_fit` read it
    var r = kit_input(args[0], "user_items", context)
    # The unit verdict is Python's `alpha == 1.0` on the caller's value; `float(alpha)` is read only off the unit
    # path (the old door's reads, tc-audit-L3)
    var alpha = py_item(fields, nk[].k_alpha)
    var unit = decomp_equal_admitted(alpha, PythonObject(1.0))
    var scale = 1.0
    if not unit:
        scale = kit_float(alpha)
    var seed = decomp_seed_word(kit_seed(py_item(fields, nk[].k_random_state)))
    var f = kit_int(py_item(fields, nk[].k_factors))
    var use_cg = Bool(py=py_item(fields, nk[].k_use_cg))
    var cg_steps = kit_int(py_item(fields, nk[].k_cg_steps))
    als_fit_check_cg(use_cg, cg_steps)
    var iterations = kit_int(py_item(fields, nk[].k_iterations))
    var loss = Bool(py=py_item(fields, nk[].k_calculate_training_loss))
    var regularization = kit_float(py_item(fields, nk[].k_regularization))
    var words = List[Float64](length=XDECOMP_ALS_PARAM_COUNT, fill=0.0)
    words[0] = Float64(XDECOMP_KIND_ALS)
    words[1] = 1.0 if unit else 0.0
    words[2] = scale
    words[3] = Float64(seed)
    words[4] = Float64(f)
    words[5] = 1.0 if use_cg else 0.0
    words[6] = Float64(cg_steps)
    words[7] = Float64(iterations)
    words[8] = 1.0 if loss else 0.0
    words[9] = regularization
    plan.params = words^
    # before NEW: no raise between NEW and the try (round 3 safety)
    var r_view = MemberMatrix(Int(py=classical_address(r)), Int(py=r.shape[0]), Int(py=r.shape[1]))
    var call = member_new(plan)
    call.x = r_view
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = r
        _ = entries
        member_free(plan, call)
        raise error^
    _ = r
    _ = _als_pack_views(model, fields, context, plan, call.state, entries, True, True)
    return model


def _als_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, users_needed: Bool) raises -> Int:
    """THE IMPORT (a loaded, unpickled or reassigned model): the factors the query reads, admitted as the old door's
    `_fitted` admitted them (the kit door's `decomp_input`, its words), in its order, and copied once into a new
    state: recommend (`users_needed`) user_factors then item_factors; similar_items item_factors alone (the old
    door never read user_factors there: the state holds no user block, n_users 0). Each block keeps its field's
    own width (the old door read each field per call)."""
    var nk = als_keys()
    var users = PythonObject(None)
    var users_n = 0
    var f = 0
    if users_needed:
        users = kit_input(py_item(fields, nk[].k_user_factors), "user_factors", context)
        users_n = Int(py=users.shape[0])
        f = Int(py=users.shape[1])
    var items = kit_input(py_item(fields, nk[].k_item_factors), "item_factors", context)
    var scalars: List[Float64] = [Float64(users_n), Float64(Int(py=items.shape[0])), Float64(f), 0.0, 0.0,
                                  Float64(Int(py=items.shape[1]))]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if users_needed:
            call.block = XDECOMP_BLOCK_COMPONENTS
            call.x = MemberMatrix(Int(py=classical_address(users)), users_n, f)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = XDECOMP_BLOCK_COMPONENTS + 1
        call.x = MemberMatrix(Int(py=classical_address(items)), Int(py=items.shape[0]), Int(py=items.shape[1]))
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = users
    _ = items
    _ = len(scalars)
    return call.state


def _als_hold(model: PythonObject, fields: PythonObject, entries: PythonObject, mode: PythonObject,
    context: PythonObject, users_needed: Bool, mut imported: Bool) raises -> MemberHeldView:
    """THE VIEW HOLD (THE OBJECT KEY): the held state when item_factors is still its view (for this route's table)
    and, for recommend (`users_needed`), user_factors is still the view of its user block (the owner's extra key,
    present only when the state holds that block: one more compare, recommend only); else the factors this query
    reads imported ONCE (`_als_state`) into a new state, kept and re-pointed (a state is never changed in place: an
    older view keeps its own state alive). similar_items never reads user_factors. A model fitted in this process
    holds both blocks, so it hits for either query; an import made for similar_items is replaced, once, by the
    first recommend's import of both, which then serves both queries.
    `imported`: True when this call imported them (their admission tested them, as the old door's `_fitted` did:
    the member does not test them again in this call)."""
    var nk = als_keys()
    var keys = List[Int](capacity=2)
    _held_field_key(keys, py_get(fields, nk[].k_item_factors))
    var held = member_held_object_view(model, entries, context, keys, List[Float64]())
    imported = False
    if held.published:
        if not users_needed:
            return held^
        var user_field = py_get(fields, nk[].k_user_factors)
        if member_held_object_extra(held, 0, user_field, _rp_field_address(user_field)):
            return held^
    imported = True
    # THE MISS RELEASE (lane AUDIT-T2NEIGH, 2026-12-06): the state the model holds now is being replaced, and no query
    # reaches it again (every later hold keys on the re-pointed views). Its host words stay alive while an older
    # view pins its owner (`item_factors_` after an assigned `item_factors`), but its device copies are unreachable:
    # they are released here, once per import, as a refit releases them (`_refit_release_device`; the old door
    # dropped its resident record when the array was replaced). A hit pays nothing.
    _refit_release_device(model, XDECOMP_KIND_ALS)
    var plan = _kit_public_plan(model, XDECOMP_KIND_ALS, XDECOMP_ALS_PARAM_COUNT, entries, mode, context)
    var state = _als_state(fields, context, plan, users_needed)
    held.keeper = _als_pack_views(model, fields, context, plan, state, entries, False, users_needed)
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def _als_store(count: Int, code: String) raises -> PythonObject:
    """A result store of `count` items: an array.array of `code` left unfilled (`native_array_unfilled`, the store
    the old device route's scores took through `decomp_kit_out_shape`): the member writes every item it keeps and
    the tail is deleted before anything reads it (audit lane A5c: the zero-filled `bytes(count * 4)` form paid a
    fill and a copy pass the old device route's scores did not)."""
    return native_array_unfilled(code, count)


def _als_take(store: PythonObject, count: Int, bound: Int, typestr: String, context: PythonObject) raises -> PythonObject:
    """PACK of one result store: trimmed in place to `count` items (an array.array tail delete, as `umap_graph_pack`
    trims: no copy of the kept words by this code), then wrapped as the old `_typed` wrapped its store."""
    var nk = als_keys()
    if count < bound:
        var tail = py_call(builtin_types()[].t_slice, PythonObject(count), PythonObject(None))
        _ = py_call(py_attr(store, "__delitem__"), tail)
    return classical_wrap_array(store, Python.tuple(count), typestr, "C", py_item(context, nk[].k_output_context))


def als_public_query(model: PythonObject, similar: Bool, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """recommend(userid, user_items, N, filter_already_liked_items) / similar_items(itemid, N): (ids int32, scores
    float32) as the old `als_query` returned them, RUN by the held state into the two final stores."""
    var nk = als_keys()
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_user_factors):
        raise Error("RuntimeError: AlternatingLeastSquares is not fitted; call fit first")
    var mode = py_get(fields, nk[].k_numeric_mode_)
    var entries = decomp_entries_routed(model, fields, mode, context)
    var imported = False
    var held = _als_hold(model, fields, entries, mode, context, not similar, imported)
    var flags = held.plan.route.flags
    if (flags & XDECOMP_ROUTE_KIT_RESIDENT) != 0 and (flags & XDECOMP_ROUTE_POOL) != 0:
        # the member keeps their device copies: frozen at the first query that uploads them, as the old door
        if not similar:
            _query_freeze(py_item(fields, nk[].k_user_factors))
        _query_freeze(py_item(fields, nk[].k_item_factors))
    var words = Array[Float64, XDECOMP_ALS_QUERY_WORDS](fill=0.0)
    var index = kit_int(args[0])
    # The old `als_query`'s row check of the id, right after the id and BEFORE N and user_items (round 2, behaviour:
    # since d7fc36ca95 it ran in the member, after the N refusal and the user_items admission, so a bad id beside a
    # bad N or a bad user_items raised the other refusal). The row counts are the held state's (n_users, n_items:
    # its scalars, one EXPORT, no Python), which also give the result bound below in place of the item_factors
    # shape read. The member's own row check stays (it never fires after this one).
    var probe = MemberCall(held.plan.route, held.state)
    var head = _export(held.plan, probe, MEMBER_BLOCK_SCALARS)
    var head_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=head.data)
    var item_rows = Int(head_words[1])
    var id_rows = item_rows if similar else Int(head_words[0])
    if index < 0 or index >= id_rows:
        raise Error("x_decomp: matrix store does not match its shape")
    var count_arg = args[1] if similar else args[2]
    var count = kit_int(count_arg)
    if als_count_refused(count):
        raise Error((String("similar_items") if similar else String("recommend")) + ": N must be non-negative, got "
                    + String(py=py_call(builtin_types()[].t_str, count_arg)))
    var user_items = PythonObject(None)
    var call = MemberCall(held.plan.route, held.state)
    if not similar and Bool(py=args[3]) and args[1] is not None:
        user_items = kit_input(args[1], "user_items", context)
        call.y = MemberMatrix(Int(py=classical_address(user_items)), Int(py=user_items.shape[0]),
                              Int(py=user_items.shape[1]))
        words[3] = 1.0
    words[0] = 1.0 if similar else 0.0
    words[1] = Float64(index)
    words[2] = Float64(count)
    # the bound of the count: min(N, n_items) (the top-N of one score row over the items)
    var bound = min(count, item_rows)
    var ids = _als_store(bound, "i")
    var scores = _als_store(bound, "f")
    var table: List[Int] = [umap_store_address(ids), umap_store_address(scores), bound]
    call.params = Int(words.unsafe_ptr())
    call.param_count = XDECOMP_ALS_QUERY_WORDS
    call.dst = MemberMatrix(Int(table.unsafe_ptr()), 1, 3, MEMBER_I64)
    # a held state's factors are re-tested where the old door admitted them per call; just imported, they were
    # admitted (and tested) by `_als_state` in this call (one scan, as the old door's one `_fitted` per factor)
    call.flags = 0 if imported else MEMBER_STATE_UNTESTED
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = ids
        _ = held.keeper
        _ = user_items
        _ = scores
        raise released_error^
    var c = call.out_cols
    _ = words[0]
    _ = table^
    _ = user_items
    _ = held.keeper
    return Python.tuple(_als_take(ids, c, bound, "<i4", context), _als_take(scores, c, bound, "<f4", context))
