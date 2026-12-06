# SPDX-License-Identifier: Apache-2.0
# The helpers the bagged/boosted ensembles' door (bindings/trees_public_boost_door.mojo) and the DART /
# RandomTreesEmbedding door (bindings/trees_public_dart_door.mojo) both use, as a leaf (lane family-host-split-1,
# 2026-11-28). Moved WHOLE out of bindings/trees_public_boost_door.mojo, text unchanged, when that file was cut
# in two: the estimator's x_trees table and its glue entry, the scalar boxes, the float32 admission of X, the
# block copy (`trees_block_copy`, also the meta door's), the row argmax, and the assembly of a tree member from its
# class and stored state. Nothing here names a member of another family.
from std.python import PythonObject
from std.memory import unsafe_memcpy
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields
from bindings.trees_public_inputs_door import trees_builtins, trees_table, trees_address, trees_itemsize
from bindings.admitted_input_unpack import AdmittedX, admit_f32, admitted_vector, admitted_unfilled
from bindings.trees_public_forest_door import _check_mode, _store_model
from core.trees_entry_table import TreesEntryKey
from core.entry_table import EntryRef
from xtrees.glue_calls import xt_ref, xt_argmax_rows


def _mode(fields: PythonObject, context: PythonObject) raises -> String:
    """The tier `NumericModeMixin._bind` resolves: the estimator's
    `numeric_mode`, else the process default."""
    var mode = py_get(fields, "numeric_mode")
    if mode is None:
        mode = context["backend_fields"]["_DEFAULT_MODE"]
    return String(_check_mode(mode))


def _xt(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    """The estimator's x_trees binding (`_bind()`)."""
    return trees_table(context, _mode(fields, context), "_mojolearn_x_trees")


def _xr(table: PythonObject) raises -> EntryRef:
    """The glue entry of the x_trees image this tier connected, resolved once
    per operation and passed to every glue call of it (lane
    entry-table-zero-alloc)."""
    return xt_ref(_xk(table))


def _xk(table: PythonObject) raises -> TreesEntryKey:
    """The trees entry table key of the x_trees image this tier connected
    (the bridge records it at import as `x_trees_native_key`): the glue
    operations run through that image's published native entry
    (xtrees/glue_calls.mojo), not through its Python entries."""
    var key = py_get(table, PythonObject("x_trees_native_key"))
    if key is None:
        raise Error("ImportError: mojolearn: the x_trees binding publishes no native entry table")
    return TreesEntryKey(Int(py=key[0]), Int(py=key[1]))


def _x(table: PythonObject, name: String) raises -> PythonObject:
    # The refusal text is built only on a miss (it was concatenated before
    # every successful lookup); same wording as trees_need's.
    var entry = py_get(table, PythonObject(name))
    if entry is None:
        raise Error("ImportError: mojolearn: the x_trees binding has no " + name)
    return entry


def _P(v: Int) raises -> PythonObject:
    return PythonObject(v)


def _F(v: Float64) raises -> PythonObject:
    return PythonObject(v)


def _A(array: PythonObject) raises -> PythonObject:
    return PythonObject(trees_address(array))


def _i32_word(array: PythonObject, index: Int) raises -> Int:
    return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=trees_address(array))[index])


def _x_f32(source: PythonObject, context: PythonObject) raises -> AdmittedX:
    """`as_f32_c(X, ndim=2, name="X")`."""
    return admit_f32(source, 2, "X", context, finite=False)


def trees_block_copy(array: PythonObject, start: Int, stop: Int, typestr: String,
                     context: PythonObject) raises -> PythonObject:
    """`array[start:stop]` of a flat Array of dtype `typestr` as a new Array: one memcpy from the source's
    address into an unfilled Array. THE ONE BODY of the tree doors' block copies (audit lane AUDIT-T2TREES,
    2026-12-06): the meta door's `_copy_block` (Bagging members' model arrays, CV row blocks, MultiOutput
    columns; lane TFIX2-TREES moved it to this form) and the DART door's `_tree_base` copy (it was `_copy_i32`
    here: `memoryview(array._store)`, a slice, `tobytes` and `frombytes`, two copies, and a read-only view of a
    member state's block has no `_store`). The address reads a stored Array and a view alike."""
    var item = trees_itemsize(typestr)
    var count = stop - start
    var shape = List[Int](length=1, fill=count)
    var block = admitted_unfilled(shape, typestr, context)
    if count > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=block.addr),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=trees_address(array) + start * item),
                      count=count * item)
    _ = array  # the source words stay alive through the copy above
    return block.keep


def _argmax(xt: PythonObject, acc: PythonObject, n: Int, k: Int, context: PythonObject) raises -> PythonObject:
    var out = admitted_vector(n, "<i4", context)
    var glue = _xr(xt)
    _ = xt_argmax_rows(glue, trees_address(acc), trees_address(out), n, k)
    _ = out  # keep the Python object alive through the native call above
    return out


def _new_member(cls: PythonObject, settings: PythonObject, context: PythonObject) raises -> PythonObject:
    """`cls(**settings)` of a connected tree class: the state its
    constructor stores (every parameter, its default unless set, and the
    constructor flag), assembled without running Python."""
    var b = trees_builtins()
    var member = py_call(b.object.__new__, cls)
    var fields = py_fields(member)
    _ = py_call(fields.update, context["trees_defaults"][cls])
    _ = py_call(fields.update, settings)
    py_setitem(fields, "_has_constructor_parameters", PythonObject(True))
    return member


def _member_like(cls: PythonObject, first: PythonObject, member_seed: Int) raises -> PythonObject:
    """A `cls` member holding `first`'s validated state (a clone's fields
    after `forest_refresh` and `forest_capture_mode`) with its own
    `random_state`: the state `_clone_from` / `_new_member` +
    `forest_refresh` + `forest_capture_mode` give it, key for key in the same
    order. Members of one template differ only in `random_state`, and the
    only derived field that reads it is `_cfg`'s `random_state` entry (the RF
    and ET derivations store the int seed; a member seed is always an exact
    nonnegative int), which gets its own mapping (lane ne2-b-members,
    N049 / N061 / N064)."""
    var b = trees_builtins()
    var member = py_call(b.object.__new__, cls)
    var mf = py_fields(member)
    _ = py_call(mf.update, first)
    if py_contains(mf, "random_state"):
        var own_seed = _P(member_seed)
        py_setitem(mf, "random_state", own_seed)
        var cfg = py_get(mf, "_cfg")
        if cfg is not None and py_type(cfg) is b.dict and py_contains(cfg, "random_state"):
            var own = py_call(b.dict, cfg)
            py_setitem(own, "random_state", own_seed)
            py_setitem(mf, "_cfg", own)
    return member


def _fitted(member: PythonObject) raises:
    """The flag the fit wrapper sets after a member's `fit`."""
    py_setitem(py_fields(member), "_mojolearn_fitted", PythonObject(True))


def _member_store(member: PythonObject, result: PythonObject, cols: Int) raises:
    """A member fit's model arrays and dimensions (the member's own fit
    stored the same five arrays and three fields)."""
    _store_model(py_fields(member), result, cols)
