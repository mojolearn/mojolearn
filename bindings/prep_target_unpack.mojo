# SPDX-License-Identifier: Apache-2.0
"""TargetEncoder's UNPACK helpers (lane pyout-w5-L6, wave 5b): moved unchanged from the encode door
(bindings/prep_encode_native_door.mojo, which imports back what it still reads) so that the public adapter
(providers/python/prep_target_public_door.mojo) reads the target as the door read it, without a module cycle. A
leaf: it imports no preprocessing door and no member boundary.

  * the parameter check `_target_check` and the image switch `prep_target_scratch` (the door's `_target_scratch`);
  * the target's admission (`TargetInfo`, `_view_or_none`, `_v_type`, `_v_size`, `_v_addr`, `_numeric_dtype`,
    `_is_vector`, `_flat_copy`, `_f32_target`, `_class_target`) and the door's `_target_info` split in two
    (`target_y_admit`, `target_y_finish`) around its one program, `_all_integral`, which the Prep member runs now
    (core/prep_member.mojo `_target_integral`, in TargetEncoder's first FIT): the decisions, refusals, label
    encodings and casts are the door's, in its order.

SERIAL BY NATURE: one public fit's UNPACK of its target (one host finite scan, as the door).
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_arrays_door import classical_address
from bindings.classical_labels_door import ClassicalLabels, labels_address, labels_cast, classical_encode_labels
from bindings.admitted_input_unpack import admit_c_view, admitted_dtype, admitted_vector
from bindings.prep_entry_cache_unpack import prep_entry_word
from bindings.prep_encode_words_unpack import _is_str, _real_like
from bindings.prep_encode_cats_unpack import _cmp
from bindings.prep_stateless_words_unpack import _int_like, _repr
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]


def prep_target_scratch(mode: PythonObject, entries: PythonObject) raises -> Bool:
    # `_target_scratch`: the FAST binding's x_prep_target_scratch.
    if String(mode) != "fast":
        return False
    return prep_entry_word(entries, "x_prep_target_scratch") != 0  # read once per binding


struct TargetInfo(Copyable, Movable):
    """`_target_arrays` / `_target_kind`: the kind, the class list (None
    for a continuous target), the target words (a float32 vector, or the
    int32 class codes) and T (1, or the class count of a multiclass target)."""
    var kind: String
    var classes: PythonObject
    var target: PythonObject
    var T: Int
    var size: Int

    def __init__(out self, kind: String, classes: PythonObject, target: PythonObject, T: Int, size: Int):
        self.kind = kind
        self.classes = classes
        self.target = target
        self.T = T
        self.size = size


def _view_or_none(y: PythonObject, context: PythonObject) -> Optional[PythonObject]:
    # `_materialize(y)`: y in its own dtype, C order (bindings/admitted_input
    # admit_c_view; lane a1b: was labels_view), or None where it refuses
    # (str labels, objects, a dtype without an Array typestr).
    try:
        var view = admit_c_view(y, "y", context)
        _ = admitted_dtype(view, context)
        return view
    except:
        return None


def _v_type(view: PythonObject, context: PythonObject) raises -> String:
    return admitted_dtype(view, context)


def _v_size(view: PythonObject) raises -> Int:
    return Int(py=view.size)


def _v_addr(view: PythonObject) raises -> Int:
    return Int(py=classical_address(view))


def _numeric_dtype(typestr: String) -> Bool:
    # `_numeric_target`'s dtypes.
    return (typestr == "<f4" or typestr == "<f8" or typestr == "<i4" or typestr == "<i8" or typestr == "<u4"
            or typestr == "<u1" or typestr == "<i2" or typestr == "<u2" or typestr == "<i1")


def _is_vector(view: PythonObject) raises -> Bool:
    var big = 0
    var nd = Int(py=view.ndim)
    for k in range(nd):  # driver-loop: over array rank metadata
        big = max(big, Int(py=view.shape[k]))
    return nd >= 1 and _v_size(view) == big


def _flat_copy(view: PythonObject, context: PythonObject) raises -> PythonObject:
    # The flat Array of a contiguous label vector, its own dtype (`num`).
    var n = _v_size(view)
    var out = admitted_vector(n, _v_type(view, context), context)
    if n > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=labels_address(out)),
               src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=_v_addr(view)),
               count=n * Int(py=view.itemsize))
        _ = out  # keep the Python object alive through the native call above
    return out


def _f32_target(view: PythonObject, context: PythonObject) raises -> PythonObject:
    # `num.astype("<f4")`: the flat float32 target (cast_elements).
    # fb-boost-copy (2026-11-17): a float32 target is the C-order view
    # itself (`admit_c_view`); the program only reads it (EncProg.put), so
    # it is no longer copied into a zero-filled vector per fit (O(n)).
    var t = _v_type(view, context)
    if t == "<f4":
        return view
    var n = _v_size(view)
    var out = admitted_vector(n, "<f4", context)
    labels_cast(_v_addr(view), t, labels_address(out), "<f4", n, context)
    _ = out  # keep the Python object alive through the native call above
    return out


def _class_target(labels: ClassicalLabels, target_type: String) raises -> TargetInfo:
    var K = len(labels.classes)
    if target_type == "binary" or (target_type == "auto" and K <= 2):
        return TargetInfo("binary", labels.classes, labels.codes, 1, labels.n)
    return TargetInfo("multiclass", labels.classes, labels.codes, K, labels.n)


def _target_check(fields: PythonObject, context: PythonObject) raises:
    """TargetEncoder `_check`."""
    var b = native_loaded_module("builtins")
    var categories = fields["categories"]
    var auto = _is_str(categories) and String(categories) == "auto"
    if not auto and not Bool(py=py_call(b.isinstance, categories, Python.tuple(b.list, b.tuple))):
        raise Error("mojolearn: TargetEncoder categories must be 'auto' or a list of lists")
    var tt = fields["target_type"]
    var text = String(tt) if _is_str(tt) else String("")
    if text != "auto" and text != "binary" and text != "continuous" and text != "multiclass":
        raise Error("mojolearn: invalid target_type " + _repr(tt))
    var smooth = fields["smooth"]
    if not ((_is_str(smooth) and String(smooth) == "auto") or (_real_like(smooth, context) and _cmp("ge", smooth, PythonObject(0)))):
        raise Error("mojolearn: invalid smooth " + _repr(smooth))
    var cv = fields["cv"]
    if _int_like(cv, context) and _cmp("lt", cv, PythonObject(2)):
        raise Error("mojolearn: TargetEncoder cv must be an integer >= 2, a splitter or an iterable")


# ---------------------------------------------------------------- the target, around its integral test
#: `TargetY.pending`: the door's `_target_info` needs `_all_integral` of `view` before it decides: 0 none (the info
#: is ready); 1 its `_target_arrays` branch (an all-finite float vector, target_type 'auto'); 2 its `_target_kind`
#: branch (a numeric float view, target_type 'auto').
comptime TARGET_Y_READY = 0
comptime TARGET_Y_ARRAYS = 1
comptime TARGET_Y_KIND = 2


struct TargetY(Movable):
    """The target as the door's `_target_info` read it up to its integral test: `info` when it decided without one,
    else `pending` (TARGET_Y_*) with the float `view` to test, its size and whether y was a Python list."""
    var info: Optional[TargetInfo]
    var pending: Int
    var view: PythonObject
    var size: Int
    var listed: Bool

    def __init__(out self, var info: TargetInfo):
        self.info = Optional[TargetInfo](info^)
        self.pending = TARGET_Y_READY
        self.view = PythonObject(None)
        self.size = 0
        self.listed = False

    def __init__(out self, pending: Int, view: PythonObject, size: Int, listed: Bool):
        self.info = Optional[TargetInfo](None)
        self.pending = pending
        self.view = view
        self.size = size
        self.listed = listed


def _integral_guard(view: PythonObject, vector: Bool, context: PythonObject) raises:
    # The door's `_all_integral` refusal, raised where it raised it (before its program).
    var t = _v_type(view, context)
    var per = 1 if t == "<f4" else 2
    var n = _v_size(view)
    if (t != "<f4" and t != "<f8") or n == 0 or (vector and not _is_vector(view)) or n * per > 1073741824:
        raise Error("TypeError: mojolearn: the integral test takes a float32 or float64 vector")


def target_y_admit(y: PythonObject, target_type: String, context: PythonObject) raises -> TargetY:
    """The door's `_target_info` (`_target_arrays`, else `_target_kind`), in its order and words, up to its
    `_all_integral` test: the decided info, or the view the test reads (`target_y_finish` completes it)."""
    var b = builtin_types()
    var cls = py_type(y)
    var listed = cls is b[].t_list or cls is b[].t_tuple or cls is b[].t_str or cls is b[].t_bytes
    var found = _view_or_none(y, context)
    var has_view = Bool(found)
    if not listed and has_view:
        # `_target_arrays`
        var view = found.value()
        var t = _v_type(view, context)
        var kind = String(t[byte=1]) if t.byte_length() > 1 else String("")
        if _v_size(view) > 0 and _is_vector(view) and (kind == "f" or kind == "i" or kind == "u"):
            var floating = kind == "f"
            var ok = True
            if floating:
                # A label vector's finite test: the one host scan.
                ok = ((t == "<f4" and host_all_finite_f32(F32P(unsafe_from_address=_v_addr(view)), _v_size(view)))
                      or (t == "<f8" and host_all_finite_f64(
                          MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=_v_addr(view)), _v_size(view))))
                _ = view  # keep the Python object alive through the native call above
            if ok:
                if target_type == "continuous":
                    return TargetY(TargetInfo("continuous", PythonObject(None), _f32_target(view, context), 1,
                                              _v_size(view)))
                if target_type == "auto" and floating:
                    _integral_guard(view, True, context)
                    return TargetY(TARGET_Y_ARRAYS, view, _v_size(view), listed)
                return TargetY(_class_target(classical_encode_labels(y, context), target_type))
    # `_target_kind`
    var numeric = has_view and _numeric_dtype(_v_type(found.value(), context))
    var continuous = target_type == "continuous"
    if not continuous and target_type == "auto" and numeric:
        var view = found.value()
        var vt = _v_type(view, context)
        if _v_size(view) > 0 and (vt == "<f4" or vt == "<f8"):
            _integral_guard(view, False, context)
            return TargetY(TARGET_Y_KIND, view, _v_size(view), listed)
    if continuous:
        if not numeric:
            raise Error("mojolearn: a continuous TargetEncoder target must be numeric")
        var view = found.value()
        return TargetY(TargetInfo("continuous", PythonObject(None), _f32_target(view, context), 1, _v_size(view)))
    if numeric and listed:
        # a list's numbers as `_materialize` packed them (a bool leaf is the int 0 or 1)
        return TargetY(_class_target(classical_encode_labels(_flat_copy(found.value(), context), context), target_type))
    return TargetY(_class_target(classical_encode_labels(y, context), target_type))


def target_y_finish(y: PythonObject, target: TargetY, integral: Bool, target_type: String,
    context: PythonObject) raises -> TargetInfo:
    """The rest of the door's `_target_info` once `_all_integral` answered (`integral`: every value finite and an
    integer); the info itself when it was decided without the test."""
    if target.pending == TARGET_Y_READY:
        return target.info.value().copy()
    if target.pending == TARGET_Y_ARRAYS:
        # `cont = ... (target_type == "auto" and floating and not _all_integral(...))`
        if not integral:
            return TargetInfo("continuous", PythonObject(None), _f32_target(target.view, context), 1, target.size)
        return _class_target(classical_encode_labels(y, context), target_type)
    # `_target_kind`: `continuous = not _all_integral(...)` over a numeric view
    if not integral:
        return TargetInfo("continuous", PythonObject(None), _f32_target(target.view, context), 1, target.size)
    if target.listed:
        return _class_target(classical_encode_labels(_flat_copy(target.view, context), context), target_type)
    return _class_target(classical_encode_labels(y, context), target_type)
