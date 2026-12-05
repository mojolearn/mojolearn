# SPDX-License-Identifier: Apache-2.0
# The native owner of mutual_info_classif / mutual_info_regression
# (dispatched by bindings/prep_owner_native_door.mojo). MOVED WHOLE, byte for
# byte, out of bindings/prep_select_native_door.mojo (lane host-split-1,
# 2026-11-28): that file also holds RFE, which nests a member of any family,
# so the prep host compiled every family's member door to reach these two
# functions. `_call` and `_attr` came with them (their one user is
# `_discrete_mask`). The mutual-information programs run on the encode
# owner's transport (bindings/prep_encode_native_door.mojo `EncProg`), staged
# by the typed builders of bindings/prep_select_run.mojo.
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.optimizer_public_words_unpack import stash_python_error
from bindings.py_balanced import py_call, py_type, py_item
from bindings.py_typed_call import py_call_typed
from bindings.classical_arrays_door import classical_address, classical_typed
from bindings.classical_labels_door import classical_encode_labels, ClassicalLabels
from bindings.admitted_input_unpack import admit_f32, admitted_vector
from bindings.scaler_door_unpack import _ptr
from bindings.scaler_lifecycle_native_door import _entries
from bindings.x_prep_native_owner_door import xprep_values
from bindings.prep_stateless_words_unpack import _fam
from bindings.prep_encode_words_unpack import _seed64
from bindings.prep_encode_native_door import _default_mode
from bindings.prep_select_run import mi_check_neighbors, mi_check_shape, mi_mask_of_bools, mi_mask_of_indices, mi_columns
# Lane L6g (pyout-w6-FW): the programs run on the Select member (`prep_mutual_info_call`).
from bindings.prep_encode_cats_unpack import _fast_unique, _cls2_cat
from bindings.prep_encode_cats_run import CAT_FIT_UNIQUE, CAT_FIT_SCAN, CAT_FIT_PACK_SORT, CAT_FIT_PACK_PRESENT
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.member_owner_unpack import MemberOwner
from core.member_abi import MemberMatrix, member_new, member_free, MEMBER_OP_FIT, MEMBER_I32
from core.member_families import MEMBER_FAMILY_SELECT
from core.select_member import (
    SELECT_KIND_KBEST, SELECT_MI_FUNCTION_HEAD, SELECT_SCORE_MI_CLASSIF, SELECT_SCORE_MI_REGRESSION,
    SELECT_SCORES_IN_ARENA, SELECT_Y_OF_ROWS, select_kbest_dst_words,
)
from providers.python.member_prep_route_unpack import prep_function_route
from providers.python.prep_binarizer_public_door import prep_record_x, prep_member_call_pinned
# Audit lane A6g (item 4a): the door's own route where the image publishes no Select member (`_mutual_info_door`,
# restored unchanged from 669693896f^ with `_mi_gather`), and what it reads.
from bindings.prep_encode_native_door import EncProg, _fit_categories, _take1, _take2, _cat_block, _record_sizes
from bindings.prep_encode_cats_unpack import _category_build
from bindings.prep_encode_words_unpack import IDN_STATS_BLOCKED
from bindings.prep_encode_cats_run import CatBlock
from bindings.prep_select_run import (
    mi_gather_stage, mi_class_count_stage, mi_int_words, mi_class_check, mi_discrete_check, mi_stage, mi_scatter,
    MiProgram,
)
from bindings.prep_keys_unpack import prep_keys, PREP_OPN_MUTUAL_INFO_CLASSIF
from bindings.py_scalars import builtin_types

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]


# ---------------------------------------------------------------- calls into estimators
def _call(callable: PythonObject, args: PythonObject, kwargs: PythonObject) raises -> PythonObject:
    """`callable(*args, **kwargs)` (args a tuple, kwargs a dict or None); an
    exception it raises is restored at the door unchanged."""
    ref cpy = Python().cpython()
    var keywords = PyObjectPtr()
    if kwargs is not None:
        keywords = kwargs._obj_ptr
    var result = cpy.PyObject_Call(callable._obj_ptr, args._obj_ptr, keywords)
    if not result:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=result)


def _attr(owner: PythonObject, var name: String) raises -> PythonObject:
    """`owner.name`; its AttributeError (or any other) reaches the caller unchanged."""
    ref cpy = Python().cpython()
    var result = cpy.PyObject_GetAttrString(owner._obj_ptr, name^)
    if not result:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=result)


# ---------------------------------------------------------------- mutual information
def _discrete_mask(df: PythonObject, d: Int, context: PythonObject) raises -> List[Bool]:
    """UNPACK of `discrete_features` (`_mi_discrete_mask`): 'auto' (none), a
    bool for every column, a bool mask of length d, or column indices, read
    into the typed mask (bindings/prep_select_run.mojo `mi_mask_of_bools`,
    `mi_mask_of_indices`)."""
    var nk = prep_keys()
    var b = native_loaded_module("builtins")
    if Bool(py=py_call(b.isinstance, df, b.str)):
        if String(df) != "auto":
            raise Error("mojolearn: Invalid string value for discrete_features.")
        return List[Bool](length=d, fill=False)
    if Bool(py=py_call(b.isinstance, df, b.bool)) or String(py_type(df).__name__) == "bool_":
        return List[Bool](length=d, fill=Bool(py=py_call(b.bool, df)))
    var vals = PythonObject(None)
    if Bool(py=py_call(b.hasattr, df, "tolist")):
        vals = _call(_attr(df, "tolist"), Python.tuple(), PythonObject(None))
    else:
        vals = py_call_typed(b.list, df)
    if Bool(py=py_call(b.isinstance, vals, b.bool)):
        return List[Bool](length=d, fill=Bool(py=vals))
    if py_type(vals) is not b.list:
        vals = py_call_typed(b.list, vals)
    var count = len(vals)
    var all_bool = count > 0
    for i in range(count):  # driver-loop: over the discrete_features argument
        if not Bool(py=py_call(b.isinstance, vals[i], b.bool)):
            all_bool = False
            break
    if all_bool:
        var given = List[Bool](capacity=count)
        for i in range(count):  # driver-loop: over the discrete_features mask
            given.append(Bool(py=vals[i]))
        return mi_mask_of_bools(given, d)
    # (int, numbers.Integral), connected once (python/mojolearn/_native_prep_encode_bridge.py);
    # the per-call numbers import fallback is gone.
    var integral = py_item(context, nk[].k_integral_type)
    var indices = List[Int](capacity=count)
    for i in range(count):  # driver-loop: over the discrete_features indices
        var v = vals[i]
        if Bool(py=py_call(b.isinstance, v, b.bool)) or not Bool(py=py_call(b.isinstance, v, integral)):
            # An earlier index out of bounds is refused first, as the one
            # admission loop refused it before reaching this entry.
            _ = mi_mask_of_indices(indices, d)
            raise Error("mojolearn: discrete_features must be 'auto', a bool, a bool mask or indices")
        indices.append(Int(py=py_call_typed(b.int, v)))
    return mi_mask_of_indices(indices, d)


# Lane L6g (pyout-w6-FW): the column gathers run in the Select member (core/select_member.mojo `_fit_mi_discrete`,
# `mi_gather_stage` over X as owner 0). Audit lane A6g (item 4a): `_mi_gather` and the door's body
# (`_mutual_info_door`) are restored UNCHANGED from 669693896f^ as the route of an image that publishes no Select
# member (`prep_function_route` False).
def _mi_gather(values: PythonObject, cols: List[Int], entries: PythonObject, context: PythonObject) raises -> PythonObject:
    """The columns `cols` of X (`xprep_values` record) as an `xprep_values`
    record (0, Array, None, n, k): UNPACK of X, the typed gather
    (bindings/prep_select_run.mojo `mi_gather_stage`), the run, PACK."""
    var n = Int(py=values[3])
    var k = len(cols)
    var p = EncProg()
    var x = p.own_x(values)
    var dst = mi_gather_stage(p.prog, x, n, Int(py=values[4]), cols)
    var ran = p.run(entries, context)
    return Python.tuple(0, _take2(ran, dst, n, k, context), PythonObject(None), n, k)


def _mutual_info_door(discrete_target: Bool, x: PythonObject, y: PythonObject, k: Int, mode: PythonObject,
                      entries: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`prep_mutual_info_call`'s body at 669693896f^ after its selection, UNCHANGED (audit lane A6g, item 4a): the
    door's own programs on the encode owner's transport, where the image publishes no Select member."""
    var nk = prep_keys()
    var values = xprep_values(x, entries, context)
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    mi_check_shape(n, d)
    var columns = mi_columns(_discrete_mask(args[2], d, context))
    var cont = columns[0].copy()
    var disc = columns[1].copy()
    var seed = _seed64(args[4])[0] & 0x3FFFFFFF
    var scratch = Bool(py=py_item(context, nk[].k_select_mi_work)) and String(mode) == "fast"
    # The image's IDN_STATS_BLOCKED word, read once, where the column
    # statistics run (a continuous column or a continuous target).
    var stats_blocked = False
    if len(cont) > 0 or not discrete_target:
        stats_blocked = (_fam(mode, entries) & IDN_STATS_BLOCKED) != 0
    var p = EncProg()
    var y_owner = -1
    var y_words = 0
    var counts = List[Int]()
    var target = PythonObject(None)
    if discrete_target:
        var labels = classical_encode_labels(y, context)
        if labels.n != n:
            raise Error("mojolearn: X and y have different numbers of rows")
        var K = len(labels.classes)
        y_words = Int(py=labels.codes.size)
        var pc = EncProg()
        var held = pc.own(labels.codes, y_words)
        var tot = mi_class_count_stage(pc.prog, held, y_words, n, K)
        var counted = pc.run(entries, context)
        counts = mi_int_words(Int(py=counted[0][1]), tot, K)
        _ = counted^  # the arena store lives through the reads above
        mi_class_check(counts, len(cont) > 0)
        y_owner = p.own(labels.codes, y_words)
    else:
        var t = admit_f32(y, 1, "y", context, finite=False)
        if t.rows != n:
            raise Error("mojolearn: X and y have different numbers of rows")
        target = admitted_vector(n, "<f4", context)
        unsafe_memcpy(dest=_ptr(target), src=F32P(unsafe_from_address=t.address), count=n)
        _ = target  # keep the Python object alive through the native call above
        _ = t^
        y_owner = p.own(target, n)
    var x_owner = -1
    if len(cont) > 0:
        x_owner = p.own_x(_mi_gather(values, cont, entries, context) if len(disc) > 0 else values)
    var xd_owner = -1
    var cats = CatBlock(-1, 0, 0, -1, 0)
    var kx = List[Int]()
    if len(disc) > 0:
        var xd = _mi_gather(values, disc, entries, context)
        var record = _category_build(_fit_categories(xd, mode, entries, context), context)
        kx = _record_sizes(record)
        if not discrete_target:
            mi_discrete_check(kx, disc, n)
        xd_owner = p.own_x(xd)
        cats = _cat_block(p, record, True)
    var staged = mi_stage(p.prog, MiProgram(n, k, seed, discrete_target, scratch, stats_blocked, cont.copy(),
                                            disc.copy(), x_owner, y_owner, y_words, counts^, xd_owner, cats^, kx^))
    var ran = p.run(entries, context)
    _ = target^
    if len(disc) == 0:
        var res = _take1(ran, staged.outc, d, context)
        _ = values^
        return res
    # PACK: the scores scattered to their columns, as a float32 Array
    var out = classical_typed(Python.tuple(d), "<f4", py_item(context, nk[].k_output_context))
    mi_scatter(Int(py=ran[0][1]), staged, cont, disc, Int(py=classical_address(out)))
    _ = out  # keep the Python object alive through the native call above
    _ = ran^  # the arena store lives through the scatter above
    _ = values^
    return out


def prep_mutual_info_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_mutual_info(X, y, discrete_target, discrete_features, n_neighbors,
    random_state)`. UNPACK: the arguments, X, the targets and the discrete
    block's categories as owners of the programs and typed words; RUN: the
    typed builders of bindings/prep_select_run.mojo (`mi_class_count_stage`,
    `mi_gather_stage`, `mi_stage`) on the encode owner's transport; PACK:
    the float32 scores Array."""
    var nk = prep_keys()
    var b = builtin_types()
    var discrete_target = op == PREP_OPN_MUTUAL_INFO_CLASSIF
    var x = args[0]
    var y = args[1]
    var k = Int(py=py_call_typed(b[].t_int, args[3]))
    mi_check_neighbors(k)
    var mode = _default_mode(context)
    var entries = _entries(mode, context)
    # Audit lane A6g (item 4a): the route, once per call before any row is read: the Select member of the x_prep
    # transport's own tier and vendor (no scaler table read), else the door's route where the image publishes none.
    var owner = MemberOwner()
    owner.plan.family = MEMBER_FAMILY_SELECT
    owner.plan.kind = SELECT_KIND_KBEST
    if not prep_function_route(entries, owner, MEMBER_FAMILY_SELECT):
        return _mutual_info_door(discrete_target, x, y, k, mode, entries, args, context)
    var values = xprep_values(x, entries, context)
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    mi_check_shape(n, d)
    var columns = mi_columns(_discrete_mask(args[2], d, context))
    var cont = columns[0].copy()
    var disc = columns[1].copy()
    var seed = _seed64(args[4])[0] & 0x3FFFFFFF
    var scratch = Bool(py=py_item(context, nk[].k_select_mi_work)) and String(mode) == "fast"
    # Lane L6g (pyout-w6-FW): the programs (a discrete target's class counts and their check, the column gathers,
    # the discrete block's category fit, a continuous target's discrete-column check, the scoring program and the
    # scatter) run on the Select member (core/select_member.mojo `_fit_kbest_mi` / `_fit_mi_discrete`, the same
    # builders, requests and order); the image words the door read for them (the family word, the category routes)
    # go as its words. UNPACK and PACK stay here, in the door's order.
    var x_rec = prep_record_x(values)
    var words = List[Float64](length=SELECT_MI_FUNCTION_HEAD + d, fill=0.0)
    words[0] = Float64(SELECT_KIND_KBEST)
    words[1] = Float64(SELECT_SCORE_MI_CLASSIF if discrete_target else SELECT_SCORE_MI_REGRESSION)
    words[4] = 1.0 if xprep_r3("work") else 0.0
    words[5] = 1.0  # every column kept: the scores only
    words[6] = 1.0 if scratch else 0.0
    words[7] = 1.0
    words[8] = 1.0
    words[9] = Float64(k)
    words[10] = Float64(seed)
    # The image's IDN_STATS_BLOCKED word, read where the column statistics run (a continuous column or a continuous
    # target), as before; the member reads it there only.
    if len(cont) > 0 or not discrete_target:
        words[3] = Float64(_fam(mode, entries))
    if len(disc) > 0:
        # the encode door's `_cat_fit` route order over the discrete block (read where `_fit_categories` read them)
        var fast = _fast_unique(mode, entries)
        var cls2 = _cls2_cat(mode, entries)
        if (cls2 & 1) != 0 and fast:
            words[11] = Float64((CAT_FIT_PACK_PRESENT if (cls2 & 2) != 0 else CAT_FIT_PACK_SORT) + 1)
        words[12] = Float64(CAT_FIT_SCAN if fast else CAT_FIT_UNIQUE)
        for i in range(len(disc)):  # driver-loop: over the discrete columns (feature count)
            words[SELECT_MI_FUNCTION_HEAD + disc[i]] = 1.0
    var y_owner = PythonObject(None)
    var y_view = MemberMatrix()
    var classes = 0
    if discrete_target:
        var labels = classical_encode_labels(y, context)
        if labels.n != n:
            raise Error("mojolearn: X and y have different numbers of rows")
        classes = len(labels.classes)
        y_owner = labels.codes
        y_view = MemberMatrix(Int(py=classical_address(y_owner)), n, 1, MEMBER_I32)
    else:
        var t = admit_f32(y, 1, "y", context, finite=False)
        if t.rows != n:
            raise Error("mojolearn: X and y have different numbers of rows")
        # The door's copy of the target, made here with the GIL held as before (the admitted array may be the
        # user's own: the GIL-released run reads this copy, never the user's words).
        var target = admitted_vector(n, "<f4", context)
        unsafe_memcpy(dest=_ptr(target), src=F32P(unsafe_from_address=t.address), count=n)
        _ = t^
        y_view = MemberMatrix(Int(py=classical_address(target)), n, 1)
        y_owner = target
    owner.plan.params = words^
    owner.plan.classes = classes
    var in_arena = len(disc) == 0  # the scoring arena's size is known before the run only with no discrete column
    var arena_words = 1
    var storage = PythonObject(None)
    var out = PythonObject(None)
    if in_arena:
        arena_words = max(select_kbest_dst_words(n, d, owner.plan.params, classes, owner.plan.route.flags), 1)
        storage = xprep_storage(arena_words, context)
    else:
        # The door's result Array of the scattered scores (audit lane A6g, class A: the member scatters them straight
        # into it, as the door's `mi_scatter` did, under SELECT_SCORES_IN_ARENA; no state copy, no EXPORT, no second
        # copy). Made here, with the GIL held, before the run.
        out = classical_typed(Python.tuple(d), "<f4", py_item(context, nk[].k_output_context))
    var call = member_new(owner.plan)
    try:
        call.y = y_view
        call.classes = classes
        if in_arena:
            call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
        else:
            call.dst = MemberMatrix(Int(py=classical_address(out)), 1, d)
        call.flags |= SELECT_SCORES_IN_ARENA
        if x_rec.row_index.rows > 0:
            call.flags |= SELECT_Y_OF_ROWS  # X is a fold of a device-resident base: y is the fold's own targets
        call.value = -1.0
        # y offered as its pin inside a scope: the door's EncProg owned it and its run kept it resident
        prep_member_call_pinned(owner.plan, call, MEMBER_OP_FIT, x_rec.x, x_rec.row_index, x_rec.record[1], y_owner,
                                PythonObject(None), context)
        if in_arena:
            # the door's `_take1(ran, staged.outc, d)` of the scoring program's storage
            out = xprep_take(storage[0], Int(call.value), d, 0, py_item(context, nk[].k_output_context))
    finally:
        member_free(owner.plan, call)
    _ = y_owner  # the targets live past the run
    _ = storage  # the scoring arena lives past the take above (a large view pins it, as the door's)
    _ = x_rec^
    _ = values^
    return out
