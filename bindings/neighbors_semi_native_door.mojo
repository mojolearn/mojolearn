# SPDX-License-Identifier: Apache-2.0
# The shared UNPACK / PACK steps of the `family_xn_semi_*` public operations (the chi2 samplers, LabelPropagation /
# LabelSpreading): their public methods are adapters over the XNEIGHBORS member
# (providers/python/xneighbors_public_door.mojo; lane typed-core-L4, waves 4b and 5), which read the helpers here:
# the scalar reads (`_semi_*`), the chi2 interval, the CSR pack of a sparse chi2 map, the seed word, the
# SkewedChi2Sampler weights property, the class decode (`_semi_class_array`) and alpha's float32 word. The
# operations themselves (once UNPACK / RUN / PACK here, lane native-neighbors-20261024) are deleted (TOMBSTONEs
# below). Import-time switches the Python module read once (MOJOLEARN_XN_UNFUSED_KNN) are read from the context.
from providers.python.x_neighbors_descriptor_pyapi_door import xn_module, xn_is_module
from providers.python.pcs_rng_pyapi_pack import pcs_seed, _pcs_connect
from std.python import Python, PythonObject
from bindings.image_identity_pack import image_identity_mode_of
from bindings.py_scalars import builtin_types
from bindings.admitted_family_door import admit_family
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_fields, py_setitem
from bindings.py_cpython_table import cpython_table
from bindings.classical_arrays_door import classical_address, classical_wrap_array
from bindings.native_array_storage_door import native_array_unfilled
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_unpack import (
    family_repr,
    family_is_int,
    family_isinstance,
)
from bindings.family_common_pack import (
    family_call,
    family_call_kw,
    family_array,
    family_field,
)
from bindings.classical_labels_door import classical_decode_labels
from core.shared_slot import SharedSlot
from neighbors.neighbors_graph_run import xn_f32_word
from std.python._cpython import GILReleased
from neighbors.chi2_run import achi2_csr_run


# ---------------------------------------------------------------- shared steps


def _semi_b() raises -> PythonObject:
    return native_loaded_module("builtins")


def _semi_truth(value: PythonObject) raises -> Bool:
    """`bool(value)`."""
    return Bool(py=family_call(_semi_b().bool, value))


def _semi_eq(a: PythonObject, b: PythonObject) raises -> Bool:
    """`bool(a == b)`, Python's own comparison."""
    return _semi_truth(family_call(native_loaded_module("operator").eq, a, b))


def _semi_int(value: PythonObject) raises -> Int:
    """`int(value)`."""
    return Int(py=family_call(_semi_b().int, value))


def _semi_float(value: PythonObject) raises -> Float64:
    """`float(value)`."""
    return Float64(py=family_call(_semi_b().float, value))


def _semi_out(shape: PythonObject, typestr: String, context: PythonObject) raises -> PythonObject:
    """`_buffer.empty(shape, typestr)` (and `_empty_out`): a zero-filled
    C-order Array, with `_check_shape`'s negative-dimension refusal."""
    for k in range(len(shape)):  # driver-loop: over (shape: array rank metadata): at most two dimensions
        if Int(py=shape[k]) < 0:
            raise Error("mojolearn: negative dimension in shape " + family_repr(shape))
    return family_array(shape, typestr, context)


def _semi_out_written(shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """A float32 C-order Array for an output its one writer stores in full
    before it is read or escapes (no zero-fill pass), with `_semi_out`'s
    negative-dimension refusal.

    Perf (lane fb12-rows, 2026-11-17; algos/additive-chi2 fit_transform and
    transform): `achi2_item` stores every one of its cell's 2 steps - 1
    outputs (zeros for a zero input), on the host route and on the device
    route's one full download (x_neighbors/device_ops.mojo op_achi2). Before:
    the zero-filled `_semi_out`, a host write over the whole map (100,000 x
    33 float32 = 13 MB on the board's taxi block; cost per output element on
    every shape) that the writer then overwrote."""
    var count = 1
    for k in range(len(shape)):  # driver-loop: over (shape: array rank metadata): at most two dimensions
        var extent = Int(py=shape[k])
        if extent < 0:
            raise Error("mojolearn: negative dimension in shape " + family_repr(shape))
        count *= extent
    return classical_wrap_array(native_array_unfilled("f", count), shape, "<f4", "C", context)


def _semi_x(source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_f32(X)`: a scipy.sparse matrix densified, then
    `as_f32_c(ndim=2, name="X")`."""
    return admit_family(source, 2, "X", context, dense=True).array


def _semi_at(value: PythonObject) raises -> Int:
    return Int(py=classical_address(value))


def _semi_numeric_mode_used(binding: PythonObject, context: PythonObject) raises -> PythonObject:
    """`NumericModeMixin.numeric_mode_used` on the resolved binding."""
    if not xn_is_module(binding):
        return PythonObject("identical")
    var b = _semi_b()
    var full = String(py_call(b.getattr, xn_module(binding), PythonObject("__name__")))
    var dotted = full.split(".")
    var name = String(dotted[len(dotted) - 1])
    var stem = String("mojolearn")
    if name != "_mojolearn":
        stem = String(name.removeprefix("_mojolearn_"))
    # Lane AIDR (wave 6): `<stem>_numeric_mode` from the image's identity record (core/image_identity.mojo) when
    # the module published one answering the stem; else the optional export by name, as before.
    var recorded = image_identity_mode_of(xn_module(binding), stem)
    var getter = PythonObject(None) if recorded >= 0 else family_call(b.getattr, xn_module(binding), PythonObject(stem + "_numeric_mode"), PythonObject(None))
    if recorded >= 0 or getter is not None:
        var code = PythonObject(recorded) if recorded >= 0 else family_call(getter)
        var table = context["backend_fields"]["_CODE_MODE"]
        if not py_contains(table, code):
            raise Error("RuntimeError: mojolearn: " + name + " returned unknown numeric mode " + family_repr(code))
        return table[code]
    if len(dotted) < 2:
        raise Error("IndexError: list index out of range")
    return PythonObject(String(dotted[len(dotted) - 2]))


def _semi_fast_tier(binding: PythonObject, context: PythonObject) -> Bool:
    """`_XNeighbors._fast_tier`: True on the FAST tier; any failure of the
    read-back answers False."""
    try:
        return _semi_eq(_semi_numeric_mode_used(binding, context), PythonObject("fast"))
    except:
        return False


# Perf (perf3-nbr-msel-trees): the flags are a property of the loaded
# compiled module (its numeric-mode read-back and its kfeat entry), so they
# are read once per module and mode table, not by a getattr chain per fit.
# The cache retains the module and table, so their identities are not reused.
struct _SemiKfeatCache(Defaultable, Movable):
    var module: PythonObject
    var table: PythonObject
    var flags: Int

    def __init__(out self):
        self.module = PythonObject(None)
        self.table = PythonObject(None)
        self.flags = 0


comptime _SEMI_KFEAT_CACHE = SharedSlot[_SemiKfeatCache, "MojolearnSemiKfeatFlagsV2"]


def _semi_kfeat_flags_read(binding: PythonObject, context: PythonObject) raises -> Int:
    if not _semi_fast_tier(binding, context):
        return 0
    var b = _semi_b()
    var fn_obj = family_call(b.getattr, xn_module(binding), PythonObject("x_neighbors_kfeat_flags"), PythonObject(None))
    if fn_obj is None:
        return 0
    return _semi_int(family_call(fn_obj))


def _semi_kfeat_flags(binding: PythonObject, context: PythonObject) raises -> Int:
    """`_kfeat_flags`: the chi2 samplers' FAST + Apple fit entries compiled
    into the bound binary; 0 off the FAST tier or without the read-back."""
    if not xn_is_module(binding):
        return _semi_kfeat_flags_read(binding, context)
    var module = xn_module(binding)
    var table = PythonObject(None)
    try:
        table = context["backend_fields"]["_CODE_MODE"]
    except:
        return _semi_kfeat_flags_read(binding, context)
    var cache = _SEMI_KFEAT_CACHE.get_or_create_ptr()
    if cache[].module is not None and cache[].module is module and cache[].table is table:
        return cache[].flags
    var flags = _semi_kfeat_flags_read(binding, context)
    cache[].module = module
    cache[].table = table
    cache[].flags = flags
    return flags


def _semi_seed(seed: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_expansion_neighbors._seed_word`: an int as given; None (numpy's
    global RandomState) or an exact numpy.random.RandomState gives one draw
    in [0, 2^31), drawn natively through NumPy's BitGenerator capsule
    (providers/python/pcs_rng_pyapi.mojo `pcs_seed`: the same word as
    `randint(0, 2**31, size=1)[0]`, no RandomState method runs); anything
    else is refused before any of its methods is looked up."""
    # TOMBSTONE: P1_SEMI_SEED_RANDOMSTATE (removed: numpy's global RandomState / caller RandomState .randint drawn through Python) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
    # Restore: experiments/removed/P1_SEMI_SEED_RANDOMSTATE.patch.
    if family_is_int(seed):
        return seed
    if seed is not None:
        # Without a loaded NumPy no RandomState exists; with it, only the
        # exact class (an identity check, no attribute hook) is drawn from.
        if py_get(native_loaded_module("sys").modules, "numpy.random.mtrand") is None:
            raise Error(family_repr(seed) + " cannot be used to seed a numpy.random.RandomState instance")
        var record = py_get(context, "family_pcs_rng")
        if record is None:
            record = _pcs_connect(context)
        if py_type(seed) is not record["randomstate"]:
            raise Error(family_repr(seed) + " cannot be used to seed a numpy.random.RandomState instance")
    return pcs_seed(seed, context)


# ---------------------------------------------------------------- AdditiveChi2Sampler
#
# Door split (lane dw-neighbors-b, 2026-11-21): UNPACK reads the fields and
# admits X into a typed request, RUN is neighbors/chi2_run.mojo (no Python
# object; one GIL release around it), PACK publishes. The x_neighbors image
# is reached through its native descriptor entry (`LofConnection`: the
# family's operation-local image pin), never through a Python export.


def _achi2_interval_unpack(fields: PythonObject) raises -> Tuple[Float64, Bool]:
    """`AdditiveChi2Sampler._interval` as (interval, valid). `valid` False:
    no interval was given and sample_steps has no default one; RUN's
    `achi2_interval_check` refuses it where the public method did."""
    var given = family_field(fields, "sample_interval")
    if given is not None:
        return (_semi_float(given), True)
    var table = Python.dict()
    py_setitem(table, PythonObject(1), PythonObject(0.8))
    py_setitem(table, PythonObject(2), PythonObject(0.5))
    py_setitem(table, PythonObject(3), PythonObject(0.4))
    var steps = family_field(fields, "sample_steps")
    if not Bool(py=family_call(builtin_types()[].t_bool, family_call(native_loaded_module("operator").contains, table, steps))):
        return (Float64(0.0), False)
    return (Float64(py=table[steps]), True)


# TOMBSTONE: `_achi2_fit` / `_achi2_transform` (the AdditiveChi2Sampler public
# fit, transform and fit_transform) deleted 2026-12-04 by lane typed-core-L4
# (wave 4b): the public methods are an adapter over the XNEIGHBORS member
# (providers/python/xneighbors_public_door.mojo; RUN core/xneighbors_member.mojo
# `_ac_fit`, `_ac_transform`: the same requests and kernels). Plain deletion,
# no define; code recoverable at ac1617edbe.
# Restore: git show ac1617edbe:bindings/neighbors_semi_native_door.mojo.


def achi2_csr_pack(dst: PythonObject, n: Int, width: Int, nnz: Int, context: PythonObject) raises -> PythonObject:
    """The CSR result of a sparse input's map (moved from the old door's
    transform PACK, unchanged): the CSR arrays are built natively from the
    dense map `dst` (count from the member, then fill: the entries SciPy's
    dense conversion keeps, row-major, columns ascending; `eliminate_zeros`
    had nothing left to drop), and SciPy is handed the three finished
    buffers. A sparse input implies SciPy is already loaded (the input is its
    matrix), so no import runs here."""
    var b = _semi_b()
    var sp = py_get(native_loaded_module("sys").modules, "scipy.sparse")
    if sp is None:
        _ = family_call(b.__import__, PythonObject("scipy.sparse"))
        sp = native_loaded_module("sys").modules["scipy.sparse"]
    var data = _semi_out(Python.tuple(nnz), "<f4", context)
    var indices = _semi_out(Python.tuple(nnz), "<i4", context)
    var indptr = _semi_out(Python.tuple(n + 1), "<i4", context)
    var dense_at = _semi_at(dst)
    var data_at = _semi_at(data)
    var indices_at = _semi_at(indices)
    var indptr_at = _semi_at(indptr)
    try:
        with GILReleased(Python()):
            achi2_csr_run(dense_at, n, width, data_at, indices_at, indptr_at)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = indptr
        _ = data
        _ = sp
        _ = indices
        _ = b
        raise released_error^
    _ = dst  # keep the Python object alive through the native pass above
    var keywords = Python.dict()
    py_setitem(keywords, "shape", Python.tuple(n, width))
    return family_call_kw(family_call(b.getattr, sp, PythonObject("csr_matrix")), keywords,
                          Python.tuple(data, indices, indptr))


# ---------------------------------------------------------------- SkewedChi2Sampler


# The pending-z paths are deleted (lane fx-leftovers item 10, 2026-11-21):
# `_schi2_z` (the FAST + Apple SCHI2_LAZYW fit's host-drawn z, expanded to
# the weights at the first read or transform) has had no producer since lane
# cpu3-python (5a2b5cecb9, 2026-10-04) made every fit take the counter-based
# draw (`schi2_fit`); the getter, the setter, the fit's pop, the transform's
# pending arm and `schi2_weights_run` existed only for it. The SCHI2_LAZYW
# one-call transform over the stored weights (kfeat bit 4) is unchanged.
# Plain deletion: no define; recoverable at this commit's parent.
def _schi2_set_weights(fields: PythonObject, w: PythonObject) raises:
    """The `random_weights_` setter: store the weights."""
    py_setitem(fields, "_random_weights", w)


def _schi2_weights(fields: PythonObject) raises -> PythonObject:
    """The `random_weights_` getter: the stored weights."""
    if py_contains(fields, PythonObject("_random_weights")):
        return fields["_random_weights"]
    if py_contains(fields, PythonObject("random_weights_")):
        return fields["random_weights_"]
    raise Error("AttributeError: 'SkewedChi2Sampler' object has no attribute 'random_weights_'")


def schi2_public_weights(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """The public `random_weights_` getter as one native call."""
    classical_connect_numpy(context)
    return _schi2_weights(py_fields(model))


def schi2_public_set_weights(model: PythonObject, value: PythonObject) raises:
    """The public `random_weights_` setter as one native call."""
    _schi2_set_weights(py_fields(model), value)


# TOMBSTONE: `_schi2_fit` / `_schi2_transform` (the SkewedChi2Sampler public fit,
# transform and fit_transform) deleted 2026-12-04 by lane typed-core-L4 (wave 4b):
# adapters over the XNEIGHBORS member (providers/python/xneighbors_public_door.mojo;
# RUN core/xneighbors_member.mojo `_sc_fit`, `_sc_transform`: the same requests and
# kernels). Plain deletion, no define; recoverable at e0300d75fe.
# Restore: git show e0300d75fe:bindings/neighbors_semi_native_door.mojo.


# ---------------------------------------------------------------- label propagation
#
# Door split (lane dw-neighbors-b, 2026-11-21): UNPACK reads the fields,
# admits X and y and allocates the published arrays; RUN is
# neighbors/label_propagation_run.mojo (no Python object; one GIL release
# around it; every intermediate is its native scratch); PACK refuses a
# non-finite X and publishes.


def _semi_class_at(classes: PythonObject, is_list: Bool, i: Int) raises -> PythonObject:
    """`classes[i]`; a list (or list subclass) by the borrowed PyList_GetItem,
    so no subclass `__getitem__` runs."""
    if is_list:
        var table = cpython_table()
        return PythonObject(from_borrowed=table[].PyList_GetItem(classes._obj_ptr, i))
    # held in a local first: never return a subscript of a borrowed PythonObject directly (AGENTS.md, Mojo 1.2 tail call)
    var item = classes[i]
    return item^


def _semi_class_array(classes: PythonObject, codes: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_class_array`: int or bool classes decode as ints, real classes as
    floats, anything else as the labels themselves."""
    var b = _semi_b()
    var all_int = True
    var all_real = True
    # The class tuples are built once per call, not twice per class.
    var int_kinds = Python.tuple(b.bool, b.int)
    var real_kinds = Python.tuple(b.int, b.float)
    # A list `classes_` (the fit's ClassLabels, a list subclass) is read by
    # PyList_GetItem: `classes[i]` ran ClassLabels.__getitem__, a Python frame
    # per class twice per predict (census py-census-30, 2026-11-15). Its int
    # index is list.__getitem__ itself, so the values are the same objects.
    var is_list = family_isinstance(classes, b.list)
    for i in range(len(classes)):  # driver-loop: over the k class labels (type test)
        var v = _semi_class_at(classes, is_list, i)
        if all_int and not family_isinstance(v, int_kinds):
            all_int = False
        if all_real and not family_isinstance(v, real_kinds):
            all_real = False
    if all_int or all_real:
        var values = Python.list()
        for i in range(len(classes)):  # driver-loop: over the k class values
            _ = py_call(values.append, family_call(b.int if all_int else b.float, _semi_class_at(classes, is_list, i)))
        return classical_decode_labels(values, codes, context)
    return classical_decode_labels(classes, codes, context)


def _lp_alpha_f32(fields: PythonObject, spreading: Bool) raises -> Float64:
    """`_f32_scalar(self.alpha)` for spreading, 0.0 for propagation."""
    if not spreading:
        return 0.0
    return xn_f32_word(_semi_float(family_field(fields, "alpha")))


# TOMBSTONE: `_lp_fit`, `_lp_query`, `_lp_proba`, `_lp_predict` (LabelPropagation / LabelSpreading's public fit,
# predict_proba, predict and score) and this door's dispatch `_neighbors_semi_operation_route` /
# `neighbors_semi_operation` deleted by lane typed-core-L4 wave 5: the public methods are adapters over the
# XNEIGHBORS member, kinds 7 / 8 (providers/python/xneighbors_public_door.mojo, section "LabelPropagation /
# LabelSpreading"; RUN core/xneighbors_member.mojo `_lp_fit`, `_lp_predict`, `_lp_proba`: the same
# `lp_fit_run` / `lp_query_run` requests), routed by bindings/neighbors_native_pack.mojo with the chi2 samplers
# (`xn_sampler_public_operation`, the same lifecycle). Kept here: `_semi_class_array`, `_lp_alpha_f32` (the
# adapter and the META pack read them) and `lp_query_unpack` (bindings/neighbors_lp_query_unpack.mojo: SHAP).
# Plain deletion, no define; recoverable at the parent of the commit that removed them.
# The deleted `_lp_fit` carried this inline marker (kept verbatim; its RUN, `lp_fit_run`, is the member's now):
# TOMBSTONE: label-propagation compact-graph binding loop (REFACTORED: lp_iterate_knn on every vendor and tier) deleted 2026-11-09 by lane/n4-mds-labelprop-nmf-loops; code recoverable at f59d913b0b.
# Restore: git apply -3 experiments/removed/N4_MDS_LABELPROP_NMF_HOST_LOOPS.patch; record in docs/TOMBSTONES.md.
