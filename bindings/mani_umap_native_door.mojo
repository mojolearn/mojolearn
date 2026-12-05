# SPDX-License-Identifier: Apache-2.0
# UMAP's public methods, one native call each (python/mojolearn/_umap_impl.py:
# `fit`, `fit_transform`, `transform`). This owner selects exact retained
# compiled entries in the requested or fitted mode; it validates parameters with
# `_parameters` / `_extras` / `_target`'s refusals (same wording, same order),
# builds a 'random' or 'pca' start with the decomp kit's cells exactly as
# `_initial` did (the typed kit, bindings/mani_umap_init_run.mojo: the same
# x_decomp operations, operands and order; the identical-mode image,
# `_svd_flip_v` on the default-mode image),
# encodes a categorical target, runs `umap_fit_transform` /
# `umap_fit_transform_ex` / `umap_transform` with the argument lists they
# always took and stores the fitted attributes the saved-model schema reads.
# The same entries on the same operands: the bits do not move.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_family_door import admit_family_meta
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_get, py_setitem, py_contains, py_type, py_fields
from bindings.py_attr import py_attr
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.pca_exact_unpack import pca_copied
from bindings.manifold_settings_native_door import ManifoldSettings, mani_field, mani_route_context
from bindings.operation_names_mani import (
    MANI_OPN_FAMILY_MANI_UMAP_FIT, MANI_OPN_FAMILY_MANI_UMAP_FIT_TRANSFORM, MANI_OPN_FAMILY_MANI_UMAP_TRANSFORM,
)
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin, array_shape_once, array_metadata_once, array_python_shape
from bindings.classical_validate_unpack import classical_view
from bindings.umap_parameters_native_door import umap_parameters_fields, umap_neighbors_value_code, umap_scalar as _umap_scalar, umap_integer as _umap_integer
from bindings.native_array_storage_door import native_array_unfilled
from core.native_array_layout import native_array_code
from umap.spectral_init_notice import umap_init_fallback_words
from bindings.metrics_native_support_door import metric_warn
from x_ann.mani_umap_run import (
    umap_finite, umap_mode_code, umap_check_input, umap_check_neighbors, umap_check_spectral_samples,
    umap_init_shape_matches,
    umap_init_shape_refusal, umap_check_init_finite, umap_check_target_weight, umap_target_neighbors,
    umap_label_dtype_codable, umap_continuous_target_dims, umap_legacy_abi, umap_check_embedding,
    umap_check_transform_state, umap_check_transform_input, umap_transform_reuses_fit, umap_check_transform_output,
)
from bindings.family_common_unpack import (
    FAMILY_F32P,
    family_repr,
    family_is_str,
)
from bindings.family_common_pack import (
    family_array,
)
from providers.python.estimator_binding_pyapi_door import estimator_binding_routed
from core.mode_answer import fast_is_answered_by_identical, MODE_FAMILY_SPECTRAL
from core.neighbors_entry_table import NeighborsEntryKey
from core.neighbors_entry_table_umap import (
    UmapConfigWords, umap_fit_call, umap_fit_ex_call, umap_transform_call,
    UMAP_TAIL_LEGACY, UMAP_TAIL_RATES, UMAP_TAIL_EXTRAS, UMAP_FIT_WORD_COMPONENTS,
    UMAP_OP_FIT_KNN, UMAP_OP_FIT_CONN, UMAP_METRIC_PRECOMPUTED, umap_fit_supplied_call,
)
from bindings.umap_graph_input_unpack import umap_graph_input
from core.cast_in import CastIn, NPY_FLOAT
from core.cast_in import CAST_KIND_SIGNED, CAST_KIND_FLOAT
from bindings.label_input_sources_unpack import labels_list_scalar_kind, LABELS_LIST_INT, LABELS_LIST_FLOAT, LABELS_LIST_BOOL
from bindings.p3_labels_metrics_native_door import p3_text_codes, P3_TEXT_OK
from bindings.label_list_words_unpack import label_store_address
from bindings.label_list_words_pack import label_list_store
from core.label_words_impl import label_words_f64, label_words_i64, label_dense_codes, label_codes_i32_to_f32
from bindings.mani_kit_door import mk_image, mk_out2, mk_finish, mk_seed_word
from bindings.mani_kit_run import MRun
from bindings.mani_umap_init_run import umap_random_start_run, umap_pca_start_run
from bindings.mani_keys_unpack import mani_keys
from bindings.py_balanced import py_item

comptime _F32_MAX = 3.4028234663852886e+38
comptime _I64_MAX = 9223372036854775807


def _umap_mode(settings: ManifoldSettings, context: PythonObject) raises -> String:
    """`(self.numeric_mode or _backend.default_mode()).strip().lower()`."""
    var bt = builtin_types()
    var want = settings.requested
    if want is not None and py_type(want) is not bt[].t_str:
        raise Error("numeric_mode must be fast, identical or None")
    if not Bool(py=py_call(bt[].t_bool, want)):
        want = settings.default_mode
    return String(py=py_call(py_call(want.strip).lower))


def _umap_check_mode(binding: PythonObject, mode: String, message: String) raises -> NeighborsEntryKey:
    """`binding.umap_numeric_mode() != {"fast": 0, "identical": 1}[mode]`, as
    a key comparison: the UMAP operations table key
    (core/neighbors_entry_table_umap.mojo) the image behind `binding` recorded
    as its module attribute `umap_native_key` when it published, one exact
    dictionary read at UNPACK. Returns the key; the UMAP entries are then
    called natively. The word `fast`, where the identical set answers it
    (core/mode_answer.mojo, family SPECTRAL, the family whose route
    `spectral_umap_route` handed over the identical binding), is compared as
    `identical`; the fitted-mode word the transform compares stays the
    user's."""
    var want = umap_mode_code(mode)
    if mode == "fast" and fast_is_answered_by_identical(MODE_FAMILY_SPECTRAL):
        want = umap_mode_code("identical")
    if want < 0:
        raise Error("KeyError: " + family_repr(PythonObject(mode)))
    var b = native_loaded_module("builtins")
    if py_type(binding) is not py_type(b):
        raise Error("TypeError: spectral/UMAP binding must be an exact module")
    var key = py_get(py_fields(binding), PythonObject("umap_native_key"))
    if key is None or py_type(key) is not b.tuple or len(key) != 2:
        raise Error("ImportError: mojolearn: the UMAP binding publishes no native UMAP table; rebuild it")
    var native_key = NeighborsEntryKey(Int(py=key[0]), Int(py=key[1]))
    if native_key.mode != want:
        raise Error("RuntimeError: " + message)
    return native_key^


def _umap_config_words(config: PythonObject, extras: PythonObject) raises -> UmapConfigWords:
    """UNPACK of the validated `config` (11 values) and `extras` (4 values)
    of `umap_parameters_fields`, read once as plain words."""
    return _umap_config_words_at(config, extras, 0)


def _umap_config_words_at(config: PythonObject, extras: PythonObject, at: Int) raises -> UmapConfigWords:
    """`_umap_config_words` with the four extras read from index `at` of `extras` (lane LEFT, wave 6: 11 reads
    them out of the fit's joined `_transform_config`, `tuple(config) + tuple(extras)`, for `graph_`)."""
    return UmapConfigWords(
        Int(py=config[0]), Int(py=config[1]), Int(py=config[2]), Float64(py=config[3]), Float64(py=config[4]),
        Float64(py=config[5]), Float64(py=config[6]), Int(py=config[7]), Float64(py=config[8]),
        Float64(py=config[9]), Int(py=config[10]), Int(py=extras[at]), Float64(py=extras[at + 1]),
        Float64(py=extras[at + 2]), Float64(py=extras[at + 3]),
    )


def _umap_graph_words(value: PythonObject, context: PythonObject, mut pin: ArrayPin) raises -> ArrayMetadata:
    """THE GRAPH RECORD's words field `_umap_graph_words` (lane LEFT, wave 6; core/manifold_member.mojo
    MANIFOLD_FIT_GRAPH_KEEP): five C-order float64 words [neighbor search, target kind, dims, n_neighbors,
    weight], a view of the fitted state (an unpickled model's copy)."""
    var view = classical_view(value, context, "graph words")
    var shape = array_shape_once(view, context)
    var snapshot = array_metadata_once(view, shape^, "graph words", context, pin)
    if (len(snapshot.shape) != 1 or snapshot.source.count() != 5 or not snapshot.castable
            or snapshot.source.kind != CAST_KIND_FLOAT or snapshot.source.itemsize != 8 or not snapshot.c_order):
        raise Error("UMAP fitted graph words must be five float64 words")
    return snapshot^


def _umap_state(value: PythonObject, name: String, context: PythonObject, mut pin: ArrayPin) raises -> ArrayMetadata:
    var view = classical_view(value, context, name)
    var shape = array_shape_once(view, context)
    var snapshot = array_metadata_once(view, shape^, name, context, pin)
    if len(snapshot.shape) != 2 or not snapshot.f32_c():
        raise Error("UMAP fitted " + name + " must be a C-order float32 matrix")
    return snapshot^


# Lane i3-move-data-loops (2026-11-09): the label-word reads, the dense
# coding and the code widening run in core/label_words_impl.mojo (the loops
# P3 wrote here moved word for word, split across the host's cores); an exact
# list or tuple is unpacked by one array.array construction
# (bindings/label_list_words.mojo). This file keeps the unpack and the pack.


def _umap_native_codes(y: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    """(codes Array, codes address) of a 1-D numeric categorical target:
    labels other than -1 numbered 0.. in ascending value order, -1 kept as
    -1, exactly the codes the object path gives one-dtype labels. None when
    the source is not a 1-D array of n words of a supported dtype or holds
    NaN (the object path then decides, with its refusals)."""
    var shape = array_shape_once(y, context)
    if len(shape) != 1 or shape[0] != n:
        return PythonObject(None)
    var pin = ArrayPin()
    var meta = array_metadata_once(y, shape^, "y", context, pin, allow_non_native=True, allow_unsupported=True)
    if not meta.castable or not meta.native_byte_order:
        return PythonObject(None)
    var kind = meta.source.kind
    var item = meta.source.itemsize
    var stride = meta.source.s0
    var base = meta.source.addr
    if not umap_label_dtype_codable(kind, item):
        return PythonObject(None)
    if kind == CAST_KIND_FLOAT:
        var words = List[Float64]()
        var ok = label_words_f64(base, stride, item, n, words)
        _ = pin^  # the door's pin held the source through the reads above
        if not ok:
            return PythonObject(None)
        return _umap_codes(words, context)
    var ints = label_words_i64(base, stride, kind, item, n)
    _ = pin^  # the door's pin held the source through the reads above
    return _umap_codes(ints, context)


def _umap_codes[dt: DType, //](words: List[Scalar[dt]], context: PythonObject) raises -> PythonObject:
    """(codes Array, codes address): labels other than -1 numbered 0.. in
    ascending value order, -1 kept as -1 (`label_dense_codes`)."""
    var n = len(words)
    var t = family_array(Python.tuple(n), "<f4", context)
    var tp = FAMILY_F32P(unsafe_from_address=Int(py=classical_address(t)))
    label_dense_codes(words, tp)
    _ = t  # keep the Python object alive through the native writes above
    return Python.tuple(t, PythonObject(Int(tp)))


def _umap_list_codes(y: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    """(codes Array, codes address) of an exact list or tuple of n labels
    that are all exact ints, all exact bools, all exact floats (no NaN) or
    all exact strs: the codes the (type, value) object order gives one-type
    labels (one type, so the value order; -1 is unknown for numbers and never
    equals a str). Numbers are unpacked by one array.array construction
    (`label_list_store`), strs coded from their UTF-8 bytes. None for
    anything else (the object path then decides, with its refusals)."""
    var b = builtin_types()
    if (py_type(y) is not b[].t_list and py_type(y) is not b[].t_tuple) or len(y) != n or n == 0:
        return PythonObject(None)
    var kind = labels_list_scalar_kind(y)
    var is_tuple = py_type(y) is b[].t_tuple
    if kind == LABELS_LIST_FLOAT:
        var store = label_list_store(y, "d")
        if store is None:
            return PythonObject(None)
        var words = List[Float64]()
        var ok = label_words_f64(label_store_address(store), 8, 8, n, words)
        _ = store  # keep the unpacked words alive through the reads above
        if not ok:
            return PythonObject(None)
        return _umap_codes(words, context)
    if kind == LABELS_LIST_INT or kind == LABELS_LIST_BOOL:
        var store = label_list_store(y, "q")
        if store is None:
            return PythonObject(None)  # an int outside int64: the object path keeps it
        var ints = label_words_i64(label_store_address(store), 8, CAST_KIND_SIGNED, 8, n)
        _ = store  # keep the unpacked words alive through the reads above
        return _umap_codes(ints, context)
    var listed = y if not is_tuple else py_call(b[].t_list, y)
    var text = p3_text_codes(listed, False)
    if text.status != P3_TEXT_OK:
        return PythonObject(None)
    var out = family_array(Python.tuple(n), "<f4", context)
    var op = FAMILY_F32P(unsafe_from_address=Int(py=classical_address(out)))
    label_codes_i32_to_f32(text.codes, op)
    _ = out  # keep the Python object alive through the native writes above
    _ = listed
    return Python.tuple(out, PythonObject(Int(op)))


def _umap_target(settings: ManifoldSettings, y: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    """`_target(y, n)`: (kind, dims, codes, target_n_neighbors, weight, owner, address[, rows, dims]): an l2
    target's shape is tested here and its finite words by the member's fit (UMAP's public door,
    providers/python/member_manifold_boundary_door.mojo)."""
    var b = native_loaded_module("builtins")
    var op = native_loaded_module("operator")
    var fields = settings.values
    var nk = mani_keys()
    var tm = mani_field(fields, nk[].k_target_metric, "target_metric")
    var w = _umap_scalar(mani_field(fields, nk[].k_target_weight, "target_weight"), "target_weight", context)
    umap_check_target_weight(w)
    var tk = _umap_integer(mani_field(fields, nk[].k_target_n_neighbors, "target_n_neighbors"), "target_n_neighbors", -1, _I64_MAX, context)
    var tk_kept = PythonObject(umap_target_neighbors(Int(py=tk)))
    if Bool(py=py_call(b.bool, py_call(op.eq, tm, PythonObject("categorical")))):
        # A 1-D NumPy array or mojolearn Array of one numeric dtype: the codes
        # come from one native pass over its words (p3 rank 11). One dtype
        # means one Python type per label, so the (type, value) order is the
        # value order; NaN, uint64, float16 and every other source keep the
        # object path below.
        var y_type = py_type(y)
        if y_type is py_get(context, nk[].k_ndarray) or y_type is py_item(context, nk[].k_array_class):
            var fast = _umap_native_codes(y, n, context)
            if fast is not None:
                return Python.tuple(PythonObject(1), PythonObject(1), fast[0], tk_kept, PythonObject(w), fast[0], fast[1])
        # Lane p2-labels-lists-arrays: an exact list / tuple of one exact
        # scalar type or of exact strs is coded from its C storage
        # (_umap_list_codes); the object path below runs only for anything else.
        var listed = _umap_list_codes(y, n, context)
        if listed is not None:
            return Python.tuple(PythonObject(1), PythonObject(1), listed[0], tk_kept, PythonObject(w), listed[0], listed[1])
        # P1: only an exact list, tuple or NumPy array is read (ndarray.tolist
        # and list() are C code), and every label must be an exact int,
        # float, str or bool, refused before any comparison or hash: the
        # set, sort and equality below then run no Python method of a
        # caller's object (the former hasattr/tolist on any object and the
        # (type name, value) sort over arbitrary labels are removed).
        var y_cls = py_type(y)
        var vals: PythonObject
        if y_cls is py_get(context, nk[].k_ndarray):
            vals = py_call(py_attr(py_get(context, nk[].k_ndarray), "tolist"), y)
        elif y_cls is b.list or y_cls is b.tuple:
            vals = py_call(b.list, y)
        else:
            raise Error("TypeError: UMAP categorical y must be a list, tuple or NumPy array of labels")
        var count = Int(py=py_call(b.len, vals))
        var nested = False
        for i in range(count):  # cpu-route: categorical y label objects ordered by (type, value)
            var label_cls = py_type(vals[i])
            if label_cls is b.list or label_cls is b.tuple:
                nested = True
                break
            if label_cls is not b.int and label_cls is not b.float and label_cls is not b.str and label_cls is not b.bool:
                raise Error("TypeError: UMAP categorical y labels must be int, float, str or bool values")
        if count != n or nested:
            raise Error("UMAP categorical y must be one label per row")
        var unknown = PythonObject(-1)
        var labels = py_call(b.set)
        for i in range(count):  # cpu-route: categorical y label objects ordered by (type, value)
            if Bool(py=py_call(b.bool, py_call(op.ne, vals[i], unknown))):
                _ = py_call(labels.add, vals[i])
        var keyed = Python.list()
        for v in labels:  # cpu-route: categorical y label objects ordered by (type, value)
            _ = py_call(keyed.append, Python.tuple(py_call(b.str, py_type(v)), v))
        var order = py_call(b.sorted, keyed)
        var code = Python.dict()
        for i in range(Int(py=py_call(b.len, order))):  # cpu-route: categorical y label objects ordered by (type, value)
            py_setitem(code, order[i][1], PythonObject(Float64(i)))
        var t = family_array(Python.tuple(n), "<f4", context)
        var tp = FAMILY_F32P(unsafe_from_address=Int(py=classical_address(t)))
        _ = t  # keep the Python object alive through the native call above
        for i in range(count):  # cpu-route: categorical y label objects ordered by (type, value)
            if Bool(py=py_call(b.bool, py_call(op.eq, vals[i], unknown))):
                tp[i] = Float32(-1.0)
                _ = t  # keep the Python object alive through the native call above
            else:
                tp[i] = Float32(Float64(py=code[vals[i]]))
                _ = t  # keep the Python object alive through the native call above
        return Python.tuple(PythonObject(1), PythonObject(1), t, tk_kept, PythonObject(w), t, PythonObject(Int(tp)))
    if Bool(py=py_call(op.contains, Python.tuple(PythonObject("l2"), PythonObject("euclidean")), tm)):
        var target_pin = ArrayPin()
        var target = admit_family_meta(y, -1, "y", context, target_pin)
        # The shape test here (before the member's graph record keeps n x dims words); the finite scan is the member's
        # (core/manifold_member.mojo `_target`, at the old door's place, after the start), made once.
        var ndim = len(target.shape)
        if (ndim != 1 and ndim != 2) or target.source.rows != n:
            raise Error("UMAP continuous y must be finite with one row per sample")
        var dims = 1 if ndim == 1 else target.source.cols
        return Python.tuple(PythonObject(2), PythonObject(dims), target_pin.keep, tk_kept, PythonObject(w),
                            target_pin.owner, PythonObject(target.source.addr), PythonObject(target.source.rows),
                            PythonObject(dims))
    raise Error("NotImplementedError: UMAP target_metric=" + family_repr(tm) + " is not implemented; "
                + "'categorical' and 'l2' / 'euclidean' are")


#: The marker a fit from a supplied graph without X leaves (lane sc-umap-graph-1): read only on transform's
#: refusal path, to name the reason.
comptime _UMAP_SUPPLIED_NO_X = "_umap_supplied_graph_no_x"




# TOMBSTONE (lane LEFT, wave 6): `_umap_graph_record` (the Python tuple `(config, extras, neighbors, target words,
# mode)` UMAP's fit kept on the model for `graph_`, with a copy of an l2 y) and its `_umap_copy` deleted: the record
# is the member state's THE GRAPH RECORD (core/manifold_member.mojo MANIFOLD_FIT_GRAPH_KEEP: its five words and the
# l2 target's one copy, made by the state's export with the GIL held; published as `_umap_graph_words` /
# `_umap_graph_target` views; the settings and mode from `_transform_config` / `_transform_mode`). Recoverable at
# 7b534421fe.


# TOMBSTONE-NOTE (audit lane A5, wave 5 second run): `umap_graph_attribute` (`UMAP.graph_`) is gone: the attribute is
# providers/python/member_manifold_boundary_door.mojo `umap_public_graph`, UNPACK -> the UMAP member's
# MANIFOLD_GRAPH_OUT (core/manifold_member.mojo: the same `umap_fit_graph_call` on the same words) -> the same
# PACK (`umap_graph_pack`), the three final stores handed over as a table of their addresses. Recoverable at the
# parent of the switch commit.


def _umap_concat_tuple(config: PythonObject, extras: PythonObject) raises -> PythonObject:
    """`tuple(config) + tuple(extras)`."""
    var b = builtin_types()
    return py_call(native_loaded_module("operator").add, py_call(b[].t_tuple, config), py_call(b[].t_tuple, extras))


def umap_transform_refused_without_x(settings: ManifoldSettings) raises:
    """Raise transform's by-name refusal when this model was fitted from a supplied graph alone. Called ONLY on
    the refusal path of transform's lifecycle admission (bindings/manifold_native_pack.mojo): such a model's
    `n_features_in_` is the graph's n, so the width check refused any X before the door could name the reason
    (verify smoke 681314a2cc, test_umap_graph). An accepted transform never reaches it."""
    if py_contains(settings.values, PythonObject(_UMAP_SUPPLIED_NO_X)):
        raise Error("ValueError: UMAP transform needs the training rows: this model was fitted from a graph "
                    + "without X; fit(X, graph=...) keeps X for transform")


# TOMBSTONE-NOTE (lane typed-core-L5, wave 4i): `_umap_initial`, `_umap_fit`, `_umap_fit_supplied`,
# `_umap_transform` and `umap_operation` are gone: UMAP fit / fit_transform / transform are the public door's
# `umap_public_operation` over the manifold member (providers/python/member_manifold_boundary_door.mojo; the
# start, the fit entries and the graph fit run in core/manifold_member.mojo). Recoverable at the parent of the
# commit that removed them. `graph_` (`umap_graph_attribute`) and the target coding stay here.
