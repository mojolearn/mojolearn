# SPDX-License-Identifier: Apache-2.0
# The classical estimators' shared native label, weight and score steps:
# `_labels.encode_labels` / `decode_labels` / `argmax_rows`,
# `_sample_weight.check_sample_weight`, `_class_weights._class_weight_rows`,
# `_buffer.shape_of` / `_as_typed`, and `_expansion_metrics.accuracy_fraction`
# (scikit-learn's ClassifierMixin.score), with their refusals and wording and
# the same native helpers in the same order (the base binding's casts,
# `prepare_targets`, gathers and argmax; the x_trees weight kernels; the
# x_metrics COUNT program run by the shared native program runner), so every
# byte a kernel reads is unchanged.
#
# Derived from the tree owner's input and score steps (lane migrate-trees,
# bindings/trees_public_inputs_door.mojo and trees_public_score.mojo) for the
# linear, discriminant and naive Bayes classifiers; fold the two copies into
# one module once both lanes are on main.
#
# No Python function runs here: inputs are read through the buffer protocol
# and the Array slots, outputs are mojolearn Arrays assembled from their
# slots (classical_wrap_array), and the only callables invoked are compiled
# entry points and C builtins connected at import
# (python/mojolearn/_native_labels_bridge.py `label_context`).
from core.mode_answer import MODE_FAMILY_LINEAR, answer_mode_word
from bindings.native_array_storage_door import native_array_from_bytes, native_array_from_values, native_array_zeros, native_array_empty, native_scratch_bytes, native_scratch_address
from bindings.native_loaded_module_door import native_loaded_module
from std.math import isfinite
from core.native_array_layout import NativeArrayLayout
from std.memory import bitcast, unsafe_memcpy
from core.native_label_codes import NativeLabelCodes
from bindings.classical_labels_run import _native_code, _encode_code, _LabelsCodeSource, _NativeLabelCodes
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_setattr, py_fields
from bindings.py_attr import py_attr
from std.python._cpython import PyObjectPtr, GILReleased
from bindings.py_typed_call import py_call_typed, typed_python_error
from bindings.native_buffer_owner_pack import native_buffer_view, native_storage_allocate
from bindings.native_f32_view_pack import native_f32_view_array
from bindings.classical_arrays_door import classical_wrap_array, _store_code, _buffer_typestr, classical_input
from bindings.arrow_table_unpack import arrow_table_kind, ARROW_NONE, ARROW_LAZY
from bindings.classical_pandas_door import native_pandas_exact, native_pandas_f32, _pd_fields, _pd_get, classical_admit_value
from bindings.sequential_admission_door import _ordinary_torch
from bindings.native_torch_admission_door import native_torch_numpy
from bindings.arena_prog_native_door import (
    _family_dictionary, metric_route_entries, metric_route_of, metric_inputs_unpack, metric_entry_run,
)
from core.entry_table import EntryRef
from core.labels_accuracy_plan import label_accuracy_plan
from core.metrics_cls_entry import (
    metrics_cls_entry_v1, METRICS_CLS_ACCURACY, METRICS_CLS_OP_ADMITTED, METRICS_CLS_ADDRESSES, METRICS_CLS_INTS,
    METRICS_CLS_FLOATS, METRICS_CLS_HEAD_WORDS, METRICS_CLS_FLAG_RANGES, METRICS_CLS_FLAG_OUTPUT_RANGES,
    METRICS_CLS_FLAG_STORE, METRICS_CLS_FLAG_CODES_ADMITTED, METRICS_CLS_FLAG_VALUES_ADMITTED,
)
from core.labels_score_keys import ScoreKeyIndex, score_integer_keys, score_key_codes
from bindings.labels_score_boundary_door import (
    ScoreKeyOwner, score_keys_unpack, score_keys_pack, score_keys_pack_pair, score_keys_index, score_keys_union,
)
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.label_admission_native_unpack import labels_primitive_kind, labels_admit_primitive, LabelTypeKinds, labels_refusal
from bindings.label_admission_native_pack import classifier_label_list
from bindings.py_balanced import py_call
from bindings.p3_labels_metrics_native_door import p3_array_numbers
from bindings.native_scalar_decode_unpack import NativeScalarBuffer
from core.native_scalar_decode import NativeRealBits, native_scalar_real
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin, array_shape_once, array_metadata_once
from bindings.label_integer_storage_unpack import _ndarray_buffer_address
from bindings.label_input_sources_unpack import (
    labels_list_scalar_kind,
    labels_text_storage,
    LABELS_LIST_OTHER,
    LABELS_LIST_BOOL,
    LABELS_LIST_FLOAT,
)
from bindings.label_input_sources_pack import (
    labels_series_values,
)
from bindings.str_labels_native_door import _read_source, str_unique_into
from bindings.str_labels_native_run import StrTable
from bindings.label_sequence_source_unpack import label_source_count, label_source_raw
from bindings.label_sequence_source_pack import label_source_value
from bindings.py_cpython_table import cpython_table
from bindings.class_weight_boundary_unpack import class_weight_admit_dictionary
from bindings.class_weight_rows_boundary_pack import class_weight_rows_admitted
from bindings.labels_descriptor_boundary_door import (
    labels_prepare_targets, labels_reduce_stat, labels_argmax_rows as labels_argmax_run,
    labels_gather, labels_fsum_f64,
)
from bindings.label_input_sources_unpack import LABELS_LIST_INT
from core.admitted_cast_elements import admitted_cast_elements
from bindings.admitted_input_unpack import (
    AdmittedX, admit_f32, admit_weight_words, admitted_words, admitted_array, admitted_vector, admit_c_view,
    admitted_dtype,
)
from bindings.classical_arrays_door import classical_address, classical_is_array, classical_dtype_str
from bindings.p3_labels_metrics_native_door import (
    p3_call_object, p3_decode_list, p3_text_codes, p3_text_classes, p3_text_lookup, p3_dict_codes,
    p3_item, p3_type_word, P3_TEXT_OK, P3_TEXT_NOT_STR,
    _p3_text_codes_source, _p3_text_classes_source)
from bindings.classical_keys_unpack import classical_keys
from bindings.py_balanced import py_item
from bindings.metrics_r2_key_unpack import metrics_r2_key_entry, metrics_r2_default_run
from core.metrics_entry_table import MR_R2, MR_R2_WEIGHTED


# ---- from bindings/label_snapshot_native_pack.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# Array label values from one retained logical dtype/shape/stride snapshot.
# Keep the GP-specific helper and its API intact; both use native scalar bits.
# The PACK half of the former `bindings/label_snapshot_native.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/label_snapshot_native_unpack.mojo`.


def _label_word(snapshot: ArrayMetadata, offset: Int) raises -> PythonObject:
    var letter = String(snapshot.dtype_name[byte=1:2])
    var width = snapshot.source.itemsize
    var code = String("q") if letter == "i" else String("Q")
    if letter == "f":
        code = String("e") if width == 2 else String("f") if width == 4 else String("d")
    elif letter == "b":
        code = "?"
    elif letter != "i" and letter != "u":
        raise Error("TypeError: Array labels require a real numeric dtype")
    var data = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=snapshot.source.addr)
    var real = native_scalar_real(data, offset, code, width, True)
    if letter == "b":
        return PythonObject(real.truth())
    var decoded = NativeScalarBuffer(real, NativeRealBits(), False, False)
    return decoded.to_python_number(letter != "f")


def _label_axis(snapshot: ArrayMetadata, axis: Int, offset: Int) raises -> PythonObject:
    if axis == len(snapshot.shape):
        return _label_word(snapshot, offset)
    if axis == len(snapshot.shape) - 1:
        # p3-labels-metrics: the innermost run of integer / float32 /
        # float64 labels becomes one presized list of exact Python ints /
        # floats made by C calls (the numbers `to_python_number` made, one
        # text parse and one Python append each). Bool, float16 and uint64
        # keep the general decoder below.
        var sizes: List[Int] = [snapshot.shape[axis]]
        var steps: List[Int] = [snapshot.strides[axis]]
        var fast = p3_array_numbers(snapshot.source.addr + offset, sizes, steps, snapshot.shape[axis],
                                    String(snapshot.dtype_name[byte=1:2]), snapshot.source.itemsize)
        if fast is not None:
            return fast
    var result = Python.list()
    for i in range(snapshot.shape[axis]):  # driver-loop: native values follow logical strides in each captured label dimension
        _ = py_call(result.append, _label_axis(snapshot, axis + 1, offset + i * snapshot.strides[axis]))
    return result

# ---- from bindings/label_snapshot_native_unpack.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# Array label values from one retained logical dtype/shape/stride snapshot.
# Keep the GP-specific helper and its API intact; both use native scalar bits.




def label_array_list(value: PythonObject, context: PythonObject) raises -> PythonObject:
    var shape = array_shape_once(value, context)
    var pin = ArrayPin()
    var snapshot = array_metadata_once(value, shape^, "labels", context, pin, allow_unsupported=True)
    # Higher rank metadata is admission-only for numerical CastIn. This label
    # decoder uses captured address/width/strides and declared dtype directly;
    # it never consumes the placeholder CastIn.kind when castable is false.
    var result = _label_axis(snapshot, 0, 0)
    _ = pin^  # the door's pin holds the label storage through the decode
    return result

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]



# ------------------------------------------------------------ connection


def labels_builtins() raises -> PythonObject:
    return native_loaded_module("builtins")


def labels_type_name(t: PythonObject) raises -> String:
    """A type's name through type's own C descriptor: no metaclass
    attribute hook runs (error messages name refused label types)."""
    var b = labels_builtins()
    var nk = classical_keys()
    return String(py_call(py_item(b.type.__dict__, nk[].k___name__).__get__, t))


def _labels_one_of(t: PythonObject, types: PythonObject) raises -> Bool:
    for i in range(len(types)):  # driver-loop: over a fixed tuple of connected exact scalar types
        if t is types[i]:
            return True
    return False


def _labels_connect(context: PythonObject) raises:
    """Connect NumPy's exact scalar types once NumPy is loaded, so label
    admission recognizes them by identity (never numbers ABC callbacks)."""
    var nk = classical_keys()
    if (py_get(context, nk[].k_ndarray) is None and py_contains(context, nk[].k_modules)
            and py_contains(context, nk[].k_native_module_type)):
        classical_connect_numpy(context)


def labels_real_type(t: PythonObject, context: PythonObject) raises -> Bool:
    """An exact native bool, integer or real scalar class: the former
    numbers.Real test (plus NumPy bool_) by identity."""
    _labels_connect(context)
    return labels_primitive_kind(t, context) >= 2


def labels_integral_type(t: PythonObject, context: PythonObject) raises -> Bool:
    """An exact native integer class (bool excluded): the former
    numbers.Integral test by identity."""
    _labels_connect(context)
    return labels_primitive_kind(t, context) == 3


def labels_table(context: PythonObject, mode: String, name: String) raises -> PythonObject:
    """The connected entry table of binding `name` in `mode`, or the
    refusal recorded at import ("<Class>: <message>")."""
    var nk = classical_keys()
    var tables = py_get(py_item(context, nk[].k_labels_bindings), PythonObject(mode))
    if tables is None:
        raise Error("numeric_mode must be fast, identical or None")
    var table = py_get(tables, PythonObject(name))
    if table is None:
        raise Error("ImportError: mojolearn: " + name + " is not connected to the tree owner")
    if py_type(table) is py_type(PythonObject("")):
        raise Error(String(table))
    return table


def labels_entry(table: PythonObject, name: String) raises -> PythonObject:
    """A connected compiled entry point, or None when the binary has none."""
    return py_get(table, PythonObject(name))


# TOMBSTONE: labels_helper / labels_call (the base binding's `_buffer._native` callables in the `labels_helpers` context table, one PyObject_CallObject per step) deleted 2026-11-09 by lane s1-shared-state-hardening-and-selector; code recoverable at 91863cfb35^ (244c15e707).
# Restore: experiments/removed/S1_LABELS_PY_CALL_SELECTOR.patch.
#
# Native numerical route/ownership lives in labels_descriptor_boundary.
comptime LABELS_GATHER_I32 = 0
comptime LABELS_GATHER_I64 = 1
comptime LABELS_GATHER_F64 = 2


def labels_argmax_rows(context: PythonObject, wide: Bool, scores_addr: Int, rows: Int,
    cols: Int, dst_addr: Int) raises:
    labels_argmax_run(context, wide, scores_addr, rows, cols, dst_addr)


# --------------------------------------------------------------- outputs


# The array admission copy (lane consol-a0-admission merged the trees copy
# into this one) is gone: X, targets and weights are admitted by
# bindings/admitted_input_unpack.mojo (admit_x / admit_f32 / admit_weight_words /
# admit_c_view / admit_ids, admitted_array / admitted_vector), the one path.
# TOMBSTONE: labels_empty / labels_vector / LabelsView / labels_view / labels_check_rank / labels_shape_repr / _view_of_array / _view_of_buffer / _any_contiguous_address / LabelsMatrix / labels_f32 / labels_f32_view / labels_forest_layout / labels_all_finite / labels_check_sample_weight / labels_prepare_weights (the second admission path, and its trees_* aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# labels_itemsize (a second copy of admitted_width) deleted 2026-11-12 by lane admitted-x-view:
# bindings/admitted_input_run.mojo admitted_width is the one Array item width.


def labels_full_f32(count: Int, value: Float64, context: PythonObject) raises -> PythonObject:
    """`_buffer.full((count,), value, '<f4')`: one float32 conversion of
    `value`, the store repeated in C (`array.array.__mul__`)."""
    var one = native_array_from_values(String("f"), Python.list(PythonObject(value)))
    var store = py_call(py_attr(one, "__mul__"), PythonObject(count))
    return classical_wrap_array(store, Python.tuple(count), "<f4", "C", context)


def labels_reshape(array: PythonObject, shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """`array.reshape(shape)` of a fresh C-order Array: the same store under
    a new shape (the Array the Python reshape returned)."""
    # The store may be an `array.array` (classical_wrap_array) or the
    # uninitialised bytearray of admitted_family.admitted_array, which has no
    # `itemsize`: the new Array shares the source's store, typed view and
    # address, and only the shape, strides and rank are new.
    var b = builtin_types()
    var rank = len(shape)
    var size = 1
    for k in range(rank):  # driver-loop: over array rank metadata
        size *= Int(py=shape[k])
    if size != Int(py=array.size):
        raise Error("RuntimeError: an array store does not match its shape")
    var item = Int(py=array.itemsize)
    var steps = List[Int](length=rank, fill=0)
    var step = item
    for k in range(rank):  # driver-loop: over array rank metadata
        steps[rank - 1 - k] = step
        step *= Int(py=shape[rank - 1 - k])
    var strides = Python.list()
    for k in range(rank):  # driver-loop: over array rank metadata
        _ = py_call(strides.append, steps[k])
    var nk = classical_keys()
    var out = native_storage_allocate(py_item(context, nk[].k_array_class))
    py_setattr(out, "_store", array._store)
    py_setattr(out, "_base", PythonObject(None))
    py_setattr(out, "_pin", PythonObject(None))
    py_setattr(out, "_mv", array._mv)
    py_setattr(out, "_addr", array._addr)
    py_setattr(out, "_readonly", PythonObject(False))
    py_setattr(out, "shape", py_call(b[].t_tuple, shape))
    py_setattr(out, "dtype", array.dtype)
    py_setattr(out, "ndim", PythonObject(rank))
    py_setattr(out, "size", PythonObject(size))
    py_setattr(out, "nbytes", PythonObject(size * item))
    py_setattr(out, "itemsize", PythonObject(item))
    py_setattr(out, "strides", py_call(b[].t_tuple, strides))
    py_setattr(out, "order", PythonObject("C"))
    return out


def labels_freeze(array: PythonObject) raises:
    """A fitted model array the caller cannot write through (the copy
    `_mojolearn_after_fit` took): the fresh export's own storage, marked
    read-only."""
    py_setattr(array, "_readonly", PythonObject(True))


def labels_address(array: PythonObject) raises -> Int:
    return Int(py=array._addr)


# ----------------------------------------------------------------- inputs


def _pandas_values(source: PythonObject) raises -> PythonObject:
    """The storage array of an exact single-block pandas Series (what its
    `tolist()` lists), read through pandas' native slots."""
    var nk = classical_keys()
    var manager = py_get(_pd_fields(source), nk[].k__mgr)
    var blocks = py_get(_pd_fields(manager), nk[].k_blocks)
    if py_type(blocks) is not labels_builtins().tuple or len(blocks) != 1:
        raise Error("TypeError: pandas Series requires native single-block storage")
    return _pd_get("pandas._libs.internals", "Block", "values", blocks[0])


def labels_cast(src: Int, source: String, dst: Int, target: String, count: Int, context: PythonObject) raises:
    """`Array.astype(target)` of a contiguous block (`_native_astype`): the
    core cast `cast_elements` in process, one conversion per element in
    storage order, element tasks across the host's cores."""
    # Lane A1 admit-trees-labels: this was a Python call into the base
    # binding's `cast_elements` (one task, `_tasks = 1`); the same typed
    # kernel now runs in process (core/admitted_cast_elements.mojo), split
    # across cores. Same conversion per element: no bit change.
    # TOMBSTONE: labels_cast / trees_cast py_call into the base binding's cast_elements deleted 2026-11-08 by lane a1-admit-trees-labels; code recoverable at f7d10d2b09.
    # Restore: experiments/removed/A1_ADMIT_TREES_LABELS.patch.
    if count == 0:
        return
    var refused = admitted_cast_elements(src, _native_code(source), dst, _native_code(target), count)
    if refused != 0:
        raise Error("TypeError: mojolearn: an element does not fit " + target)


# ----------------------------------------------------------------- labels


struct ClassicalLabels(Copyable, Movable):
    """`(classes, codes)`: the class list (Python label objects, the
    `classes_` attribute) and one int32 code per row (an Array)."""
    var classes: PythonObject
    var codes: PythonObject
    var n: Int

    def __init__(out self, classes: PythonObject, codes: PythonObject, n: Int):
        self.classes = classes
        self.codes = codes
        self.n = n


def _native_labels(view: PythonObject, bool_source: Bool, context: PythonObject) raises -> ClassicalLabels:
    """`_labels._encode_labels_native` over a C-ordered numeric label block
    (admit_c_view's view, or a fresh Array)."""
    return classical_encode_words(view, Int(py=classical_address(view)), Int(py=view.size),
                                  admitted_dtype(view, context), bool_source, context)


def classical_encode_words(keep: PythonObject, address: Int, n: Int, typestr: String, bool_source: Bool,
                           context: PythonObject) raises -> ClassicalLabels:
    """The one label encoder over `n` contiguous numeric labels of
    `typestr` at `address` (`keep` owns them): one `prepare_targets` call,
    the k class values as Python numbers (bools when `bool_source`)."""
    var wide_float = typestr == "<f4" or typestr == "<f8"
    var classes_store = admitted_vector(n, "<f8" if wide_float else "<i8", context)
    var codes = admitted_vector(n, "<i4", context)
    var y_addr = address
    var k = 0
    try:
        k = labels_prepare_targets(context, y_addr, _encode_code(typestr), n, labels_address(classes_store),
                                   labels_address(codes), 0, 0, 0)
        _ = codes  # keep the Python object alive through the native call above
        _ = classes_store  # keep the Python object alive through the native call above
    except error:
        var message = String(error)
        if "NaN label" in message:
            if message.startswith("ValueError: "):
                raise error^
            raise Error("ValueError: " + message)
        raise error^
    _ = keep
    var b = labels_builtins()
    var classes = Python.list()
    for i in range(k):  # driver-loop: over the k distinct classes
        if wide_float:
            _ = py_call(classes.append, PythonObject(_F64P(unsafe_from_address=labels_address(classes_store))[i]))
            _ = classes_store  # keep the Python object alive through the native call above
        else:
            var v = Int(_I64P(unsafe_from_address=labels_address(classes_store))[i])
            _ = classes_store  # keep the Python object alive through the native call above
            if bool_source:
                _ = py_call(classes.append, PythonObject(v != 0))
                _ = classes_store  # keep the Python object alive through the native call above
            else:
                _ = py_call(classes.append, PythonObject(v))
                _ = classes_store  # keep the Python object alive through the native call above
    var _keep_ret_classes_store = ClassicalLabels(classes, codes, n)
    _ = classes_store  # keep the Python object alive through the native call above
    return _keep_ret_classes_store^


def _label_list(var y: PythonObject, context: PythonObject) raises -> PythonObject:
    """`y.tolist()` of a label container that has one (an ndarray, an
    `array.array`, a pandas Series, an Array): the C methods of the exact
    native classes; any other buffer through its memoryview."""
    y = classifier_label_list(y, context)
    classical_admit_value(y, context)
    var b = labels_builtins()
    var cls = py_type(y)
    if cls is b.list or cls is b.tuple:
        return py_call(b.list, y)
    var nk = classical_keys()
    var ndarray = py_get(context, nk[].k_ndarray)
    if ndarray is not None and cls is ndarray:
        return py_call(ndarray.tolist, y)
    if cls is py_item(context, nk[].k_array_type):
        return py_call(py_item(context, nk[].k_array_type).tolist, y)
    if native_pandas_exact(y):
        return _label_list(_pandas_values(y), context)
    if cls is py_item(context, nk[].k_array_class):
        return label_array_list(y, context)
    # Only connected C buffer exporters: a Python class's __buffer__ hook
    # would run inside PyMemoryView_FromObject.
    var owners = py_get(context, nk[].k_buffer_owner_types)
    if cls is not b.memoryview and (owners is None or not _labels_one_of(cls, owners)):
        # Lane dataframe-1: a pyarrow or Polars column (or table, for a
        # multi-output target), where this refused it (every container above
        # returned first): its one array copy (bindings/arrow_table_unpack.mojo,
        # through the array reader), then that array's labels, as a pandas
        # Series' labels are read from its values.
        var arrow = arrow_table_kind(y)
        if arrow != ARROW_NONE and arrow != ARROW_LAZY:
            return _label_list(classical_input(y, context, "y"), context)
        raise Error("TypeError: mojolearn: y must be a list, tuple, array or native buffer of labels, not "
                    + labels_type_name(cls))
    return py_call(native_buffer_view(y).tolist)


def _flatten_label_source(var y: PythonObject, context: PythonObject, b: PythonObject) raises -> PythonObject:
    y = classifier_label_list(y, context)
    var item = y
    var cls = py_type(y)
    if cls is not b.list and cls is not b.tuple and cls is not b.str and cls is not b.bytes:
        item = _label_list(y, context)
        cls = py_type(item)
    if cls is b.str or cls is b.bytes:
        raise Error("mojolearn: y must be a sequence of labels")
    return item


def _flatten_labels(y: PythonObject, context: PythonObject) raises -> PythonObject:
    """Public Python-list output of the shared depth-first label walk."""
    var b = labels_builtins()
    var item = _flatten_label_source(y, context, b)
    var result = Python.list()
    var kinds = LabelTypeKinds()
    _flatten_into(item, result, Int(b.list._obj_ptr), Int(b.tuple._obj_ptr), context, kinds)
    _ = kinds^
    return result


def _flatten_label_pins(y: PythonObject, context: PythonObject) raises -> List[PythonObject]:
    """Private GP consumers keep only native pins for admitted scalar labels."""
    var b = labels_builtins()
    var item = _flatten_label_source(y, context, b)
    var result = List[PythonObject]()
    var kinds = LabelTypeKinds()
    _flatten_into_source[True](item, PythonObject(None), result,
                              Int(b.list._obj_ptr), Int(b.tuple._obj_ptr), context, kinds)
    _ = item
    _ = kinds^
    return result^


def _flatten_into(item: PythonObject, out_list: PythonObject, list_word: Int, tuple_word: Int,
                  context: PythonObject, mut kinds: LabelTypeKinds, depth: Int = 0) raises:
    var pins = List[PythonObject]()
    _flatten_into_source[False](item, out_list, pins, list_word, tuple_word, context, kinds, depth)


def _flatten_into_source[native: Bool](item: PythonObject, out_list: PythonObject,
                  mut pins: List[PythonObject], list_word: Int, tuple_word: Int,
                  context: PythonObject, mut kinds: LabelTypeKinds, depth: Int = 0) raises:
    # p3-labels-metrics: items are read borrowed from the exact container's C
    # storage and their classes compared by pointer; a container holding no
    # nested container is admitted label by label (same order, same
    # refusals) and copied with ONE list.extend; leaves of a mixed container
    # go in by PyList_Append. No boxed index, no Python append call per label.
    if depth > 64:
        raise Error("TypeError: label nesting exceeds the supported native depth")
    var cls = p3_type_word(item._obj_ptr)
    if cls == list_word or cls == tuple_word:
        var is_tuple = cls == tuple_word
        var n = len(item)
        var nested = False
        for k in range(n):  # driver-loop: exact native container slots by pointer, stops at the first nested one
            var child = p3_type_word(p3_item(item, k, is_tuple))
            if child == list_word or child == tuple_word:
                nested = True
                break
        if not nested:
            for k in range(n):  # driver-loop: exact native container slots, one memoized class admission per label
                _ = kinds.admit_raw(p3_item(item, k, is_tuple), context)
            comptime if native:
                for k in range(n):  # driver-loop: retain already-admitted public scalar identities
                    pins.append(PythonObject(from_borrowed=p3_item(item, k, is_tuple)))
            else:
                _ = py_call(out_list.extend, item)
            _ = item
            return
        ref cpy = Python().cpython()
        for k in range(n):  # driver-loop: exact native container slots, never subclass iteration/indexing hooks
            var raw = p3_item(item, k, is_tuple)
            var child = p3_type_word(raw)
            if child == list_word or child == tuple_word:
                _flatten_into_source[native](PythonObject(from_borrowed=raw), out_list, pins, list_word, tuple_word, context, kinds, depth + 1)
            else:
                _ = kinds.admit_raw(raw, context)
                comptime if native:
                    pins.append(PythonObject(from_borrowed=raw))
                else:
                    if Int(cpython_table()[].PyList_Append(out_list._obj_ptr, raw)) != 0:
                        raise cpy.unsafe_get_error()
        _ = item
        return
    _ = kinds.admit(item, context)
    comptime if native:
        pins.append(item)
    else:
        _ = py_call(out_list.append, item)


def _label_kind(t: PythonObject, b: PythonObject, context: PythonObject) raises -> Int:
    """`_labels._kind_of_type`: 1 str, 2 number, 0 refused. Exact native
    types only: a subclass's Python comparison/hash hooks never run."""
    _labels_connect(context)
    var kind = labels_primitive_kind(t, context)
    return 1 if kind == 1 else 2 if kind > 1 else 0


def _sorted_classes(var labels: PythonObject, context: PythonObject) raises -> ClassicalLabels:
    """`_labels.sorted_classes`: the ORDER RULE over Python label objects
    (numbers by value, strings by code point, the first of equal labels
    kept), its refusals in walk order, one dense code per label."""
    var b = labels_builtins()
    labels = classifier_label_list(labels, context)
    if py_type(labels) is not b.list and py_type(labels) is not b.tuple:
        raise Error("TypeError: sorted labels require an exact native list or tuple")
    var n = len(labels)
    if n == 0:
        raise Error("mojolearn: y is empty")
    var seen_str = False
    var seen_number = False
    _labels_connect(context)
    var kinds = LabelTypeKinds()
    var is_tuple = py_type(labels) is b.tuple
    var int_word = Int(b.int._obj_ptr)
    var bool_word = Int(b.bool._obj_ptr)
    for i in range(n):  # driver-loop: borrowed label reads by class pointer (p3-labels-metrics), the explicit label input step
        var raw = p3_item(labels, i, is_tuple)
        # Inspect identities before hashing a class: an application metaclass
        # can define Python __hash__, even when the label itself is untouched.
        var primitive = kinds.kind_raw(raw, context)
        var kind = 1 if primitive == 1 else 2 if primitive > 1 else 0
        if kind == 0:
            if PythonObject(from_borrowed=raw) is None:
                var _refusal = labels_refusal(PythonObject(None))
                raise _refusal^
            raise Error("TypeError: labels require exact native strings or real numeric scalars without Python protocols, got " + labels_type_name(py_type(PythonObject(from_borrowed=raw))))
        if kind == 2:
            # An exact int or bool is never NaN (`v != v` is False for it).
            var word = p3_type_word(raw)
            if word != int_word and word != bool_word:
                var item = PythonObject(from_borrowed=raw)
                if Bool(py=item != item):
                    raise Error("mojolearn: y contains a NaN label; NaN is not a class")
        seen_str = seen_str or kind == 1
        seen_number = seen_number or kind == 2
    _ = kinds^  # end admission reuse before sorting or numerical helpers
    if seen_str and seen_number:
        raise Error("mojolearn: y mixes numeric and str labels; encode one kind before fitting")
    var classes = py_call(b.sorted, py_call(b.dict.fromkeys, labels))
    var index = Python.dict()
    for i in range(len(classes)):  # driver-loop: over class index table (classes-sized: distinct classes)
        py_setitem(index, classes[i], PythonObject(i))
    var codes = admitted_vector(n, "<i4", context)
    # One borrowed read and one C dict probe per label (the label's own C
    # hash and equality, as `index[label]` ran them); every label is a key.
    p3_dict_codes(index, labels, labels_address(codes), -1)
    _ = codes  # keep the Python object alive through the native writes above
    return ClassicalLabels(classes, codes, n)


def _numeric_label_view(y: PythonObject, context: PythonObject, mut bool_source: Bool) raises -> Optional[PythonObject]:
    """The numeric label vector `_labels._encode_labels_native` encodes (a
    C-ordered view of its own dtype, admit_c_view), or None for what only
    the label input step reads (lists, str or object buffers, a pandas
    Series, a matrix, an empty vector)."""
    classical_admit_value(y, context)
    var b = labels_builtins()
    var cls = py_type(y)
    if cls is b.list or cls is b.tuple or cls is b.str or cls is b.bytes or native_pandas_exact(y):
        return None
    var view = PythonObject(None)
    var typestr = String("")
    try:
        var nk = classical_keys()
        if cls is not py_item(context, nk[].k_array_class):
            bool_source = String(native_buffer_view(y).format) == "?"
        elif String(y.dtype).endswith("b1"):
            return None  # a bool Array takes the label input step, as before
        view = admit_c_view(y, "y", context, True)
        typestr = admitted_dtype(view, context)
    except:
        return None
    var n = Int(py=view.size)
    var big = 0
    for k in range(Int(py=view.ndim)):  # driver-loop: over array rank metadata
        if Int(py=view.shape[k]) > big:
            big = Int(py=view.shape[k])
    if _encode_code(typestr) < 0 or n == 0 or n != big:
        return None
    return view


def _encode_label_view(y: PythonObject, context: PythonObject, mut bool_source: Bool) raises -> Optional[PythonObject]:
    """The numeric label block `classical_encode_labels` encodes with one
    native `prepare_targets` call (a C-ordered view or Array of a native
    encode dtype), or None for what only the label input step reads. Admits
    `y` (`classical_admit_value`) exactly once.

    Takes, each with exactly the classes and codes the label input step
    gives it (that step lists the same values in the same C order, then
    encodes the flat list natively or by the ORDER RULE, whose sorted
    distinct values and dense codes are the same): a numeric buffer or
    Array of any rank (read in C order: an F-ordered or strided one is one
    C-order copy, admit_c_view), a numpy-backed pandas Series (its stored
    ndarray, `labels_series_values`), a bool Array or buffer (bytes 0/1 read
    as uint8, the classes returned as bools: `bool_source`), and int8 /
    uint16 / float16 storage widened once to int64 / float64 by the native
    cast (the exact Python ints / floats `tolist()` gives)."""
    # Lane a1b-doors-opt-in-trees-linear: the block is read through
    # admit_c_view (the LabelsView copy is gone); an F-ordered matrix,
    # which took the label input step, is now its C-order copy: the same
    # C-order values, so the same classes and codes.
    classical_admit_value(y, context)
    var b = labels_builtins()
    var cls = py_type(y)
    if cls is b.list or cls is b.tuple or cls is b.str or cls is b.bytes:
        return None
    var source = y
    if native_pandas_exact(y):
        source = labels_series_values(y, context)
        if source is None:
            return None
        cls = py_type(source)
    var view = PythonObject(None)
    var typestr = String("")
    try:
        var nk = classical_keys()
        if cls is py_item(context, nk[].k_array_class):
            bool_source = String(source.dtype).endswith("b1")
        else:
            bool_source = String(native_buffer_view(source).format) == "?"
        view = admit_c_view(source, "y", context, True)
        typestr = admitted_dtype(view, context)
    except:
        bool_source = False
        return None
    var n = Int(py=view.size)
    if n == 0:
        bool_source = False
        return None
    if _encode_code(typestr) < 0:
        if typestr != "<i1" and typestr != "<u2" and typestr != "<f2":
            bool_source = False
            return None
        # Every element of this C-order block widens exactly.
        var target = String("<f8") if typestr == "<f2" else String("<i8")
        var wide = admitted_vector(n, target, context)
        labels_cast(Int(py=classical_address(view)), typestr, labels_address(wide), target, n, context)
        _ = view
        _ = source
        return wide
    _ = source  # the Series' stored ndarray is kept alive by the view
    return view


def _flat_list_labels(y: PythonObject, context: PythonObject) raises -> Optional[ClassicalLabels]:
    """An exact flat list or tuple of exact ints, exact floats or exact
    bools, encoded by one native `prepare_targets` call without the label
    input step's walks (flatten + per-label admission, then the
    `_list_labels` type walk): the item classes are read once through the
    container's C storage (`labels_list_scalar_kind`). Ints and floats get
    exactly `_list_labels`' result (the same native array of the same
    values). Bools: the ORDER RULE sorts them False < True with dense codes,
    which is what the native encoder gives their 0/1 values with the classes
    returned as bools. None for anything else, and for an int outside int64
    (the label input step then refuses or encodes it as before)."""
    var kind = labels_list_scalar_kind(y)
    if kind == LABELS_LIST_OTHER:
        return None
    var n = len(y)
    var integral = kind != LABELS_LIST_FLOAT
    var store = PythonObject(None)
    try:
        store = native_array_empty(String("q" if integral else "d"))
        # array.extend over an exact list or tuple whose items were all
        # checked exact int / float / bool above: C conversion per item, no
        # Python hook (native_array_from_values' own rule).
        _ = py_call(store.extend, y)
    except:
        return None  # an int outside int64: a class only Python can hold
    var array = classical_wrap_array(store, Python.tuple(n), "<i8" if integral else "<f8", "C", context)
    return _native_labels(array, kind == LABELS_LIST_BOOL, context)


trait _TextCodeStorage(Copyable & Movable & Deinitable):
    def __init__(out self, count: Int, context: PythonObject) raises: ...
    @staticmethod
    def from_values(var values: List[Int32], context: PythonObject) raises -> Self: ...
    def address(self) raises -> Int: ...


struct _PythonTextCodes(Copyable, Movable, _TextCodeStorage):
    var values: PythonObject

    def __init__(out self, count: Int, context: PythonObject) raises:
        self.values = admitted_vector(count, "<i4", context)

    @staticmethod
    def from_values(var values: List[Int32], context: PythonObject) raises -> Self:
        var result = Self(len(values), context)
        unsafe_memcpy(dest=_I32P(unsafe_from_address=result.address()), src=values.unsafe_ptr(), count=len(values))
        _ = values
        return result^

    def address(self) raises -> Int:
        return labels_address(self.values)


struct _NativeTextCodes(Copyable, Movable, _TextCodeStorage):
    var values: NativeLabelCodes

    def __init__(out self, count: Int, context: PythonObject) raises:
        self.values = NativeLabelCodes(count)

    @staticmethod
    def from_values(var values: List[Int32], context: PythonObject) raises -> Self:
        var result = Self(0, context)
        result.values = NativeLabelCodes(values^)
        return result^

    def address(self) raises -> Int:
        return self.values.address()


@fieldwise_init
struct _TextLabels[S: _TextCodeStorage](Copyable, Movable):
    var classes: PythonObject
    var codes: Self.S
    var count: Int


@fieldwise_init
struct NativeTextLabels(Movable):
    var classes: PythonObject
    var codes: NativeLabelCodes


def _text_buffer_labels_into[S: _TextCodeStorage](y: PythonObject, context: PythonObject) raises -> Optional[_TextLabels[S]]:
    """An exact ndarray of native unicode ('<U', rank >= 1, nonempty)
    encoded from its buffer: each element's UCS4 code points are read in C
    order (trailing NULs dropped, as `tolist()` drops them), the distinct
    labels ordered by code point (Python's str order) with the stable merge
    sort of `bindings/str_labels_native.mojo`, and the dense codes written
    natively. Only the k class strings are made, by `ndarray.item` at each
    class's first C-order index (the str `tolist()` gives there). The
    ORDER RULE's `sorted(dict.fromkeys(labels))` over the listed strs gives
    the same classes and codes. None for anything else."""
    if not labels_text_storage(y, context):
        return None
    var nk = classical_keys()
    var ndarray = py_item(context, nk[].k_ndarray)
    var rank = Int(py=y.ndim)
    var pyshape = y.shape
    var pystrides = y.strides
    var shape = List[Int]()
    var strides = List[Int]()
    var n = 1
    for k in range(rank):  # driver-loop: over array rank metadata
        shape.append(Int(py=pyshape[k]))
        strides.append(Int(py=pystrides[k]))
        n *= shape[k]
    if n == 0:
        return None
    var width = Int(py=y.itemsize) // 4
    var address = _ndarray_buffer_address(y)
    var table = StrTable()
    var index = List[Int](length=rank, fill=0)
    var offset = 0
    for _ in range(n):  # one native read per label, no CPython call (a data loop, not a driver loop)
        var source = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address + offset)
        var count = width
        while count > 0 and source[count - 1] == 0:  # driver-loop: over one label's trailing NUL padding
            count -= 1
        table.starts.append(len(table.points))
        table.lengths.append(count)
        for c in range(count):  # driver-loop: over one label's code points
            table.points.append(source[c])
        var axis = rank - 1
        while axis >= 0:  # driver-loop: over array rank metadata (C-order index step)
            index[axis] += 1
            offset += strides[axis]
            if index[axis] < shape[axis]:
                break
            offset -= strides[axis] * shape[axis]
            index[axis] = 0
            axis -= 1
    _ = y  # the caller's ndarray owns the buffer read above
    # perf-audit-3: the classes (each its FIRST label in C order) and the
    # codes from the parallel hash unique, which sorts only the k distinct
    # classes; the former stable sort of all n labels ran on one thread.
    var classes = Python.list()
    var codes = S(n, context)
    var firsts = str_unique_into(table, n, codes.address())
    var item = ndarray.item
    for c in range(len(firsts)):  # driver-loop: over the distinct classes (one str each)
        _ = py_call(classes.append, py_call(item, y, PythonObject(firsts[c])))
    _ = table
    _ = codes  # keep the Python object alive through the native writes above
    return _TextLabels[S](classes, codes^, n)


def _text_list_labels_into[S: _TextCodeStorage](flat: PythonObject, context: PythonObject) raises -> Optional[_TextLabels[S]]:
    var pins = List[PythonObject]()
    return _text_list_labels_source[S, False](flat, pins, context)


def _text_list_labels_into[S: _TextCodeStorage](flat: List[PythonObject], context: PythonObject) raises -> Optional[_TextLabels[S]]:
    return _text_list_labels_source[S, True](PythonObject(None), flat, context)


def _text_list_labels_source[S: _TextCodeStorage, native: Bool](flat: PythonObject, pins: List[PythonObject], context: PythonObject) raises -> Optional[_TextLabels[S]]:
    """A flat list of admitted str labels (exact str or NumPy's str scalar,
    the only text kinds the flatten admits) encoded by the native str-label
    reader: code points read once per label through the C API, ordered by
    code point with a stable merge sort, so each class is the first label
    of its run, as `dict.fromkeys` keeps the first. Same classes and codes
    as the ORDER RULE; None when a label is not a str (numbers and mixed
    lists keep the ORDER RULE's own refusals and encodings)."""
    var n = label_source_count[native](flat, pins)
    if n == 0:
        return None
    # p3-labels-metrics: hash to the k distinct labels by their UTF-8 bytes,
    # sort only the k classes (bindings/p3_labels_metrics_native.mojo): the
    # same classes (first label of each), order and codes. A str with no
    # UTF-8 form takes the code-point path below.
    var fast = _p3_text_codes_source[native](flat, pins, True)
    if fast.status == P3_TEXT_NOT_STR:
        return None
    if fast.status == P3_TEXT_OK:
        var values = List[Int32]()
        swap(values, fast.codes)
        var codes = S.from_values(values^, context)
        var classes = _p3_text_classes_source[native](flat, pins, fast.first)
        return _TextLabels[S](classes, codes^, n)

    var table = StrTable()
    if not _read_source[native](flat, pins, table):
        return None
    # perf-audit-3: hash unique across the host pool, sort only the k
    # distinct classes (was a one-thread stable sort of all n labels).
    var classes = Python.list()
    var codes = S(n, context)
    var firsts = str_unique_into(table, n, codes.address())
    for c in range(len(firsts)):  # driver-loop: over the distinct classes (one str each)
        _ = py_call(classes.append, label_source_value[native](flat, pins, firsts[c]))
    _ = table
    _ = flat
    _ = pins
    _ = codes  # keep the Python object alive through the native writes above
    return _TextLabels[S](classes, codes^, n)



def _text_buffer_labels(y: PythonObject, context: PythonObject) raises -> Optional[ClassicalLabels]:
    var found = _text_buffer_labels_into[_PythonTextCodes](y, context)
    if not found:
        return None
    var result = found.take()
    return ClassicalLabels(result.classes, result.codes.values, result.count)


def _text_list_labels(flat: PythonObject, context: PythonObject) raises -> Optional[ClassicalLabels]:
    var found = _text_list_labels_into[_PythonTextCodes](flat, context)
    if not found:
        return None
    var result = found.take()
    return ClassicalLabels(result.classes, result.codes.values, result.count)


def _list_labels(y: PythonObject, context: PythonObject) raises -> Optional[ClassicalLabels]:
    """`_labels._encode_label_list_native`: a flat list or tuple whose every
    label is exactly an int, or exactly a float, through the native encoder;
    None for anything else (and for an int outside int64)."""
    var b = labels_builtins()
    var n = len(y)
    if n == 0:
        return None
    # One borrowed class-pointer read per label through the container's C
    # storage, stopping at the first other label (p3-labels-metrics).
    var scalar_kind = labels_list_scalar_kind(y)
    var all_int = scalar_kind == LABELS_LIST_INT
    var all_float = scalar_kind == LABELS_LIST_FLOAT
    if not all_int and not all_float:
        return None
    var store = PythonObject(None)
    try:
        store = native_array_from_values(String("q" if all_int else "d"), y)
    except:
        return None  # an int outside int64: a class only Python can hold
    var array = classical_wrap_array(store, Python.tuple(n), "<i8" if all_int else "<f8", "C", context)
    return _native_labels(array, False, context)


def classical_encode_labels(var y: PythonObject, context: PythonObject) raises -> ClassicalLabels:
    """`_labels.encode_labels(y)`: `classes` the Python class list and one
    int32 code per row (an Array). One native `prepare_targets` call for a
    numeric label vector (a buffer or a flat list of exact ints or exact
    floats); the ORDER RULE over Python objects for str and object labels.
    THE one label encoder (lane a2-admit-family: labels_encode_labels and the
    SVM's svc_encode_1d were second names for it)."""
    # A context without the base binding's label helpers (an owner context
    # that connects none) takes the label input step only, as svc_encode_1d
    # did: the same sorted classes and codes.
    var nk = classical_keys()
    if py_get(context, nk[].k_labels_base_binding) is None:
        return _sorted_classes(_flatten_labels(y, context), context)
    var b = labels_builtins()
    y = classifier_label_list(y, context)
    var bool_source = False
    # perf2-labels: a numpy-backed Series, a C-ordered matrix, a bool Array
    # and int8/uint16/float16 storage join the numeric buffers here; flat
    # lists of exact ints/floats/bools and '<U' ndarrays skip the label input
    # step's per-label walks. Each gives the classes and codes that step
    # gives (see each helper); everything else takes that step unchanged.
    var numeric = _encode_label_view(y, context, bool_source)
    if numeric:
        return _native_labels(numeric.value(), bool_source, context)
    var direct = _flat_list_labels(y, context)
    if direct:
        return direct.value().copy()
    var text = _text_buffer_labels(y, context)
    if text:
        return text.value().copy()
    var flat = _flatten_labels(y, context)
    var listed = _list_labels(flat, context)
    if listed:
        return listed.value().copy()
    var named = _text_list_labels(flat, context)
    if named:
        return named.value().copy()
    return _sorted_classes(flat, context)


def labels_label_kind(var classes: PythonObject, context: PythonObject) raises -> String:
    classes = classifier_label_list(classes, context)
    var b = labels_builtins()
    if py_type(classes) is not b.list and py_type(classes) is not b.tuple:
        raise Error("TypeError: class labels require an exact native list or tuple")
    var all_int = True
    var all_real = True
    var kinds = LabelTypeKinds()
    var is_tuple = py_type(classes) is b.tuple
    for i in range(len(classes)):  # driver-loop: exact primitive kinds preserve bool/string object-label output
        var kind = kinds.admit_raw(p3_item(classes, i, is_tuple), context)
        all_int = all_int and kind == 3
        all_real = all_real and (kind == 3 or kind == 4)
    _ = kinds^
    return String("int") if all_int else String("float") if all_real else String("object")


@fieldwise_init
struct _PythonLabelCodes(Copyable, Movable, _LabelsCodeSource):
    var keep: PythonObject

    def address(self) raises -> Int:
        return labels_address(self.keep)


def labels_decode_labels(var classes: PythonObject, codes: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_labels.decode_labels(classes, codes)` for int64 or int32 codes."""
    var b = labels_builtins()
    classes = classifier_label_list(classes, context)
    var kind = labels_label_kind(classes, context)
    classical_admit_value(codes, context)
    var n = Int(py=codes.size)
    var k = len(classes)
    var code_dtype = String(codes.dtype)
    var source = _PythonLabelCodes(codes)
    return _labels_decode_codes(classes, kind, source, code_dtype, n, k, b, context)


def labels_decode_i32_codes(var classes: PythonObject, codes: List[Int32], context: PythonObject) raises -> PythonObject:
    # PACK for native prediction scratch. The caller retains the typed owner;
    # no private Array, memoryview, buffer export or input copy is needed.
    var b = labels_builtins()
    classes = classifier_label_list(classes, context)
    var kind = labels_label_kind(classes, context)
    var source = _NativeLabelCodes(Int(codes.unsafe_ptr()) if len(codes) else 0)
    var result = _labels_decode_codes(classes, kind, source, "<i4", len(codes), len(classes), b, context)
    _ = codes
    return result


def _labels_decode_codes[Codes: _LabelsCodeSource](classes: PythonObject, kind: String, codes: Codes,
    code_dtype: String, n: Int, k: Int, b: PythonObject, context: PythonObject) raises -> PythonObject:
    # One decode algorithm for legacy object inputs and native code storage.
    # The source type specializes address access at compile time, retaining
    # legacy admission/refusal order and pins without a runtime source switch.
    if kind != "int" and kind != "float" and (code_dtype == "<i4" or code_dtype == "<i8"):
        # p3-labels-metrics: str / bool / object classes decode as ONE
        # presized list filled in C from the code words (no widening copy,
        # no Python append per row). An out-of-range code takes the remaining
        # decode path, which raises Python's IndexError as before.
        var listed = p3_decode_list(classes, codes.address(), 4 if code_dtype == "<i4" else 8, n)
        _ = codes  # keep a legacy Python input owner alive through native reads
        if listed is not None:
            return listed
    var wide_codes = List[Int64]()
    var wide_address = 0
    if code_dtype == "<i4":
        var layout = NativeArrayLayout([n], 8)
        wide_codes = List[Int64](length=layout.count, fill=0)
        wide_address = Int(wide_codes.unsafe_ptr()) if n else 0
        labels_cast(codes.address(), "<i4", wide_address, "<i8", n, context)
        _ = codes
        _ = wide_codes  # keep native widening scratch alive through the cast/gather
    if (kind == "int" or kind == "float") and k > 0:
        var layout = NativeArrayLayout([k], 8)
        var integers = List[Int64]()
        var reals = List[Float64]()
        var table_address: Int
        if kind == "int":
            integers = List[Int64](length=layout.count, fill=0)
            table_address = Int(integers.unsafe_ptr())
        else:
            reals = List[Float64](length=layout.count, fill=0)
            table_address = Int(reals.unsafe_ptr())
        var fits = True
        for i in range(k):  # driver-loop: over the k class values into the gather table
            if kind == "int":
                var v = classes[i]
                if Bool(py=v < PythonObject(-9223372036854775808)) or Bool(py=v > PythonObject(9223372036854775807)):
                    fits = False
                    break
                _I64P(unsafe_from_address=table_address)[i] = Int64(Int(py=py_call(b.int, v)))
            else:
                _F64P(unsafe_from_address=table_address)[i] = Float64(py=py_call(b.float, classes[i]))
        if fits:
            var out = admitted_vector(n, "<i8" if kind == "int" else "<f8", context)
            labels_gather(context, LABELS_GATHER_I64 if kind == "int" else LABELS_GATHER_F64, table_address, k,
                          (wide_address if code_dtype == "<i4" else codes.address()), n, labels_address(out))
            _ = integers^
            _ = reals^
            _ = out  # keep the Python object alive through the native call above
            _ = codes
            _ = wide_codes^  # keep native widening scratch alive through the cast/gather
            return out
    # TOMBSTONE: labels_decode_labels per-row Python append loop (removed: one native list fill) deleted 2026-11-09 by lane p2-labels-lists-arrays; code recoverable at e68654a757.
    # Restore: git apply experiments/removed/P2_LABELS_LISTS_ARRAYS.patch
    # Classes the gathers cannot carry (str / bool / object, or ints outside
    # int64): ONE presized list filled in C from the int64 code words
    # (p3_decode_list). Lane p2-labels-lists-arrays: the per-row Python
    # append loop (cpu-route) is gone. Python's list index rule holds
    # (negative codes index from the end); an out-of-range code raises
    # Python's IndexError, as the subscript did.
    if code_dtype != "<i4" and code_dtype != "<i8":
        raise Error("TypeError: mojolearn: label codes must be int32 or int64, not " + code_dtype)
    var listed = p3_decode_list(classes, (wide_address if code_dtype == "<i4" else codes.address()), 8, n)
    _ = codes
    _ = wide_codes^  # keep native widening scratch alive through list packing
    if listed is None:
        raise Error("IndexError: list index out of range")
    return listed


def labels_argmax_rows(scores: PythonObject, rows: Int, cols: Int, wide: Bool, context: PythonObject) raises -> PythonObject:
    """`_labels.argmax_rows` of a C-order float32 or float64 block: the
    base binding's first-max scan, int64 codes."""
    var out = admitted_vector(rows, "<i8", context)
    if rows == 0:
        return out
    if cols == 0:
        raise Error("argmax_rows: scores have no columns")
    labels_argmax_rows(context, wide, labels_address(scores), rows, cols, labels_address(out))
    _ = out  # keep the Python object alive through the native call above
    return out


# ---------------------------------------------------------- class weights


def labels_class_weight_rows(class_weight: PythonObject, labels: ClassicalLabels, xtrees: PythonObject,
                            context: PythonObject) raises -> PythonObject:
    """Per-row Float32 weights through the existing native class-weight ops."""
    var b = labels_builtins()
    if class_weight is None:
        return PythonObject(None)
    var kind = py_type(class_weight)
    if kind is not b.str and kind is not b.dict:
        raise Error("TypeError: class_weight requires an exact native string or dictionary")
    if kind is b.dict:
        class_weight_admit_dictionary(class_weight, context)
    var classes = classifier_label_list(labels.classes, context)
    _ = labels_label_kind(classes, context)
    var k = len(classes)
    var n = labels.n
    return class_weight_rows_admitted(class_weight, classes, labels.codes, n, k,
                                      kind is b.str, xtrees, context)



# x_metrics stage ops (`_expansion_metrics._OPS`) and cm_epi kinds.
comptime _INT32_MAX = 2147483647



# ------------------------------------------------------------ shapes


def labels_shape_of(var value: PythonObject, context: PythonObject) raises -> List[Int]:
    """Shape from admitted native storage, without Array properties or protocols."""
    value = classifier_label_list(value, context)
    classical_admit_value(value, context)
    var b = labels_builtins()
    var cls = py_type(value)
    var shape = List[Int]()
    var nk = classical_keys()
    if cls is py_item(context, nk[].k_array_class):
        var dimensions = py_call(py_item(py_item(context, nk[].k_array_fields), nk[].k_shape), value)
        for k in range(len(dimensions)):  # driver-loop: native Array shape slots
            shape.append(Int(py=dimensions[k]))
        return shape^
    if native_pandas_exact(value):
        var storage = native_pandas_f32(value, context, False, True)
        var dimensions = storage.shape
        for k in range(len(dimensions)):  # driver-loop: admitted native pandas storage dimensions
            shape.append(Int(py=dimensions[k]))
        return shape^
    if cls is b.list or cls is b.tuple:
        shape.append(len(value))
        if len(value) > 0:
            var first = value[0]
            if py_type(first) is b.list or py_type(first) is b.tuple:
                shape.append(len(first))
        return shape^
    var storage = native_torch_numpy(value) if _ordinary_torch(cls, context) else value
    var view = native_buffer_view(storage)
    for k in range(Int(py=view.ndim)):  # driver-loop: native buffer dimensions
        shape.append(Int(py=view.shape[k]))
    _ = storage^
    return shape^


def _shape_text(shape: List[Int]) raises -> String:
    """The Python repr of a shape tuple."""
    var b = labels_builtins()
    var items = Python.list()
    for k in range(len(shape)):  # driver-loop: over array rank metadata
        _ = py_call(items.append, shape[k])
    return String(py_call(b.repr, py_call(b.tuple, items)))


def _buffer_format(value: PythonObject, context: PythonObject) raises -> String:
    """`linear_model._buffer_format`: the struct format code, byte order
    stripped; "" when the value exports no buffer."""
    var b = labels_builtins()
    var nk = classical_keys()
    if py_type(value) is py_item(context, nk[].k_array_class):
        var dtype = String(value.dtype)
        if dtype == "<f4":
            return "f"
        if dtype == "<f8":
            return "d"
        if dtype == "<i4":
            return "i"
        if dtype == "<i8":
            return "q"
        if dtype == "<u4":
            return "I"
        if dtype == "<u1":
            return "B"
        if dtype == "<f2":
            return "e"
        return ""
    try:
        return String(py_call(py_call(b.memoryview, value).format.lstrip, "<>=@!|"))
    except:
        return ""


def _has_float_leaf(value: PythonObject) raises -> Bool:
    """A Python float among the leaves of a nested list or tuple."""
    var b = labels_builtins()
    if py_type(value) is b.float:
        return True
    if py_type(value) is b.list or py_type(value) is b.tuple:
        for k in range(len(value)):  # cpu-route: the leaf types of a user Python list, the explicit input step
            if _has_float_leaf(value[k]):
                return True
    return False


# ------------------------------------------------------------ r2


def _as_f32_1d(source: PythonObject, name: String, context: PythonObject) raises -> AdmittedX:
    """`_metrics_impl._as_f32_1d`: a 1-D (or (n, 1) column) float32 vector,
    float64 refused by name, NaN or infinity refused."""
    var shape = labels_shape_of(source, context)
    var column = len(shape) == 2 and shape[1] == 1
    if len(shape) != 1 and not column:
        raise Error("mojolearn metrics: " + name + " must be 1-D, got shape " + _shape_text(shape))
    if shape[0] == 0:
        raise Error("mojolearn metrics: " + name + " is empty")
    var fmt = _buffer_format(source, context)
    var float64 = fmt == "d" if fmt.byte_length() > 0 else _has_float_leaf(source)
    if float64:
        raise Error("TypeError: mojolearn metrics: " + name + " is float64; the float64 overloads of "
                    + "r2_score, kl_divergence and silhouette_score are NOT implemented "
                    + "(no float64 on this GPU). Cast to float32 yourself so the "
                    + "precision you run at is the one you chose.")
    # The one admission (admit_f32): the finite test rides in its cast or
    # its one parallel scan; the metrics wording is kept.
    try:
        return admit_f32(source, len(shape), name, context)
    except error:
        if "contains NaN or infinity" in String(error):
            raise Error("mojolearn metrics: " + name + " contains NaN or infinity; refused "
                        + "here (metrics/README.md HAND-OFF ask 3) rather than letting it "
                        + "reach a kernel whose answer for it is a washed sentinel")
        raise error^


def _reduce(addr: Int, count: Int, what: Int, context: PythonObject) raises -> Float64:
    """`Array.min()` (0) / `max()` (1) of a float32 vector: `reduce_stat`."""
    return labels_reduce_stat(context, addr, 0, count, what).f


def labels_sample_weight_f32(source: PythonObject, n: Int, caller: String, context: PythonObject) raises -> AdmittedX:
    """`_metrics_impl._sample_weight_f32`: one finite, non-negative float32
    weight per sample with a positive total."""
    var shape = labels_shape_of(source, context)
    if len(shape) != 1:
        raise Error("mojolearn " + caller + ": sample_weight must be 1-D, got shape " + _shape_text(shape))
    if shape[0] != n:
        raise Error("mojolearn " + caller + ": sample_weight has " + String(shape[0]) + " entries for "
                    + String(n) + " samples")
    var refusal = "mojolearn " + caller + ": sample_weight must have finite nonnegative entries"
    var w = AdmittedX(PythonObject(None), PythonObject(None), 0, 0, 0, 1, False)
    try:
        w = admit_f32(source, 1, "sample_weight", context)
    except error:
        if "contains NaN or infinity" in String(error):
            raise Error(refusal)
        raise error^
    if _reduce(w.address, n, 0, context) < 0:
        raise Error(refusal)
    _ = w  # keep the Python object alive through the native calls above
    if not (_reduce(w.address, n, 1, context) > 0):
        raise Error("mojolearn " + caller + ": sample_weight must have positive total weight")
    _ = w  # keep the Python object alive through the native calls above
    return w^


def _metrics_mode(mode: PythonObject, context: PythonObject) raises -> String:
    """`_metrics_impl._get_binding`'s mode: the requested one or the
    package default."""
    var b = labels_builtins()
    var selected = mode
    if selected is not None:
        if py_type(selected) is not b.str:
            raise Error("numeric_mode must be 'fast' or 'identical'")
        var clean = String(py_call(b.str.lower, py_call(b.str.strip, selected)))
        if clean != "fast" and clean != "identical":
            raise Error("numeric_mode must be 'fast' or 'identical'")
        answer_mode_word(clean, MODE_FAMILY_LINEAR)
        return clean
    var nk = classical_keys()
    return String(py_call(py_call(py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE).strip).lower))


def labels_r2(y_true: PythonObject, prediction: PythonObject, sample_weight: PythonObject, mode: PythonObject,
             context: PythonObject) raises -> Float64:
    """`metrics.r2_score(y_true, prediction, sample_weight=..., numeric_mode=mode)`
    for 1-D targets (the default multioutput): the float32 R^2 kernel."""
    var y = _as_f32_1d(y_true, "y_true", context)
    var yh = _as_f32_1d(prediction, "y_pred", context)
    if y.rows != yh.rows:
        raise Error("mojolearn metrics: y_true has " + String(y.rows) + " entries and "
                    + "y_pred has " + String(yh.rows) + "; they must be the same length")
    var selected = _metrics_mode(mode, context)
    var metrics = labels_table(context, selected, "_mojolearn_score")
    var nk = classical_keys()
    # The metrics binary's numeric-mode probe runs once per scope and table
    # (lane fx-audit, audit-classical minor 1): the scope (a long-lived
    # context, `_xl_scope`) holds the table it verified; a later score on the
    # same table is one dict read and one identity compare, never a call
    # into the binary. A table for another mode is verified again.
    if py_get(context, nk[].k_metrics_mode_verified) is not metrics:
        # (audit-8: the dead `umap_numeric_mode` fallback read went; the score images register no such entry)
        var read_mode = labels_entry(metrics, "score_numeric_mode")
        if read_mode is not None:
            var code = Int(py=py_call_typed(read_mode))
            var actual = String("fast") if code == 0 else (String("identical") if code == 1 else String("None"))
            if actual != selected:
                raise Error("RuntimeError: mojolearn metrics: requested " + selected + ", binary reports "
                            + actual + "; rebuild it")
        py_setitem(context, nk[].k_metrics_mode_verified, metrics)
    # ONE typed call of the score image's R^2 table (lane SCR, wave 6): MR_R2 / MR_R2_WEIGHTED, reached from the key
    # that image published (bindings/metrics_r2_key_unpack.mojo), GIL released as the by-name entries released it.
    # Was `r2_score` / `r2_score_weighted` called by name with boxed addresses and a params list; those entries and
    # these operations run the same bodies (metrics/r2_entry_device.mojo, metrics/host/r2_entry_host.mojo
    # `_r2_value`, `_r2_weighted_value`), and a GPU build with no vendor word is served through its recorded entry.
    var ya = y.address
    var ha = yh.address
    var n = y.rows
    var value = Float64(0.0)
    if sample_weight is not None:
        var w = labels_sample_weight_f32(sample_weight, n, "r2_score", context)
        var wa = w.address
        var entry = metrics_r2_key_entry(py_item(metrics, nk[].k_metrics_r2_key))
        try:
            with GILReleased(Python()):
                value = metrics_r2_default_run(entry, MR_R2_WEIGHTED, ya, ha, wa, n)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = yh
            _ = w
            _ = metrics
            _ = y
            raise released_error^
        _ = w^  # keep the weights alive through the native call above
    else:
        var entry = metrics_r2_key_entry(py_item(metrics, nk[].k_metrics_r2_key))
        try:
            with GILReleased(Python()):
                value = metrics_r2_default_run(entry, MR_R2, ya, ha, 0, n)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = yh
            _ = y
            raise released_error^
    _ = y^  # keep the inputs alive through the native call above
    _ = yh^
    return value


# ------------------------------------------------------------ accuracy


struct ScoreLabels(Movable):
    """Native label keys with boundary-owned input/output storage pins."""
    var encoded: Bool
    var owner: ScoreKeyOwner
    var codes: PythonObject
    var n: Int
    var kind: String

    def __init__(out self, encoded: Bool, var owner: ScoreKeyOwner, codes: PythonObject,
                 n: Int, kind: String):
        self.encoded = encoded
        self.owner = owner^
        self.codes = codes
        self.n = n
        self.kind = kind


@fieldwise_init
struct NativeClassificationInput(Movable):
    var view: PythonObject
    var typestr: String


def _native_classification_input(var values: PythonObject, context: PythonObject) raises -> Optional[NativeClassificationInput]:
    """`_metrics_impl._native_classification_labels`: an integer or bool
    buffer (or a flat list of exact ints) through the native encoder."""
    values = classifier_label_list(values, context)
    classical_admit_value(values, context)
    var b = labels_builtins()
    var cls = py_type(values)
    if cls is b.str or cls is b.bytes:
        return None
    var view = PythonObject(None)
    if cls is b.list or cls is b.tuple:
        var n = len(values)
        if n == 0:
            return None
        # Every label exactly an int, read by class pointer through the
        # container's C storage (p3-labels-metrics).
        if labels_list_scalar_kind(values) != LABELS_LIST_INT:
            return None
        var store = PythonObject(None)
        try:
            store = native_array_from_values(String("q"), values)
        except:
            return None
        view = classical_wrap_array(store, Python.tuple(n), "<i8", "C", context)
    else:
        if native_pandas_exact(values):
            return None
        if len(labels_shape_of(values, context)) != 1:
            return None
        try:
            view = admit_c_view(values, "input", context, True)
            _ = admitted_dtype(view, context)
        except:
            return None
    if Int(py=view.ndim) != 1 or Int(py=view.size) < 1:
        return None
    var typestr = admitted_dtype(view, context)
    if typestr == "<u2" or typestr == "<i1":
        # exact; the encoder has no 8- or 16-bit arm (`astype('<i4')`)
        var count = Int(py=view.size)
        var wide = admitted_vector(count, "<i4", context)
        labels_cast(Int(py=classical_address(view)), typestr, labels_address(wide), "<i4", count, context)
        view = wide
        typestr = "<i4"
    if typestr != "<i4" and typestr != "<i8" and typestr != "<u4" and typestr != "<u1":
        return None
    return NativeClassificationInput(view, typestr)


def _native_classification(values: PythonObject, context: PythonObject) raises -> Optional[ScoreLabels]:
    var input = _native_classification_input(values, context)
    if not input:
        return None
    var view = input.value().view
    var typestr = input.value().typestr
    # A bool buffer's classes are read as the ints 0 and 1 (`int(c)`).
    # Preserve the existing device/host encoder, but keep its class words
    # native instead of boxing them and later probing Python sets/dicts.
    var n = Int(py=view.size)
    var classes = List[Int64](unsafe_uninit_length=n)
    var codes = admitted_vector(n, "<i4", context)
    var k = labels_prepare_targets(context, Int(py=classical_address(view)), _encode_code(typestr), n,
                                   Int(classes.unsafe_ptr()), labels_address(codes), 0, 0, 0)
    var owner = ScoreKeyOwner()
    try:
        with GILReleased(Python()):
            owner.keys = score_integer_keys(Int(classes.unsafe_ptr()), k)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = owner
        _ = codes
        _ = view
        raise released_error^
    _ = classes^
    _ = view
    return ScoreLabels(True, owner^, codes, n, "integer")


def _classification_labels(values: PythonObject, name: String, context: PythonObject) raises -> ScoreLabels:
    """`_metrics_impl._classification_labels`: one-dimensional single-label
    data of str or integer labels (bools read as ints)."""
    var shape = labels_shape_of(values, context)
    if len(shape) != 1:
        raise Error(name + " must be one-dimensional single-label data")
    var labels = _flatten_labels(values, context)
    var n = len(labels)
    if n == 0:
        raise Error(name + " must contain at least one label")
    var all_str = True
    var all_int = True
    var kinds = LabelTypeKinds()
    for i in range(n):  # driver-loop: borrowed label reads, one memoized class admission per label
        var kind = kinds.admit_raw(p3_item(labels, i, False), context)
        all_str = all_str and kind == 1
        all_int = all_int and (kind == 2 or kind == 3)
    _ = kinds^  # no cached classification spans the following conversions
    if all_str:
        return ScoreLabels(False, score_keys_unpack(labels, True, context), PythonObject(None), n, "string")
    if all_int:
        return ScoreLabels(False, score_keys_unpack(labels, False, context), PythonObject(None), n, "integer")
    raise Error("TypeError: " + name + " must contain only strings or only integers; "
                + "floating labels, missing labels and mixed types are unsupported")


def _classification_encoded(values: PythonObject, name: String, context: PythonObject) raises -> ScoreLabels:
    var fast = _native_classification(values, context)
    if fast:
        return fast.take()
    return _classification_labels(values, name, context)


def _codes(labels: ScoreLabels, index: ScoreKeyIndex, context: PythonObject,
           sorted_code: Bool = True) raises -> PythonObject:
    """Map native keys once, then retain the existing encoded-row gather."""
    var output = admitted_vector(labels.n, "<i4", context)
    if labels.encoded:
        var k = len(labels.owner.keys)
        var table = List[Int32](unsafe_uninit_length=k)
        try:
            with GILReleased(Python()):
                score_key_codes(index, labels.owner.keys, Int(table.unsafe_ptr()), sorted_code)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = output
            raise released_error^
        labels_gather(context, LABELS_GATHER_I32, Int(table.unsafe_ptr()), k,
                      labels_address(labels.codes), labels.n, labels_address(output))
        _ = table^
    else:
        var address = labels_address(output)
        try:
            with GILReleased(Python()):
                score_key_codes(index, labels.owner.keys, address, sorted_code)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = output
            raise released_error^
    _ = labels
    _ = index
    return output


def _refuse_multilabel(y: PythonObject, name: String, caller: String, context: PythonObject) raises:
    var shape = labels_shape_of(y, context)
    if len(shape) == 2 and shape[1] != 1:
        raise Error("NotImplementedError: mojolearn " + caller + ": " + name + " is 2-D; multilabel-indicator targets are NOT "
                    + "IMPLEMENTED (metrics/NOT_IMPLEMENTED.tsv), only binary and multiclass 1-D labels")


def _accuracy_context(context: PythonObject) raises -> PythonObject:
    # UNPACK the connected runner context once. All stage/offset state is
    # already native; the existing runner retains resident/range behavior.
    # The score tables' module (python/mojolearn/_metrics_common.py), which the
    # estimator hub imports; `_expansion_metrics` holds the same object but
    # loads the metric functions and their door (lane hub-reach-2).
    var sys = native_loaded_module("sys")
    var module = py_get(sys.modules, "mojolearn._metrics_common")
    if module is None:
        raise Error("ImportError: mojolearn: the metrics programs are not connected")
    var nk = classical_keys()
    var prog_context = py_get(py_fields(module), nk[].k__PROG_CONTEXT)
    if prog_context is None:
        raise Error("ImportError: mojolearn: the metrics programs are not connected")
    _family_dictionary(prog_context, labels_builtins())
    return prog_context


# TOMBSTONE: the accuracy program's build, run and result read in this door (`_accuracy_run` over
# `_metrics_run_plan` / `metrics_run_plan_entries` with a Python program context, and `_accuracy_codes`' arena
# reads) deleted 2026-12-04 by lane SC (wave 6): the typed entry core/metrics_cls_entry.mojo METRICS_CLS_ACCURACY
# runs the same plan (still built in `_accuracy_codes`) on the same route with the same inputs and slots; code
# recoverable at 4ea5aa659c.


def _accuracy_run(plan_at: Int, inputs: List[PythonObject], n: Int, L: Int, mode: PythonObject,
                  context: PythonObject, metrics: PythonObject) raises -> Float64:
    """UNPACK of the route and the inputs (the reads the runner made, in its
    order: the program context, the image's entries, its route, each input's
    address or resident slot), one call of the typed entry
    (METRICS_CLS_ACCURACY: the COUNT program, run with the GIL released;
    `metric_entry_run`), the slots released; PACK: the fraction from the
    result head. `plan_at`: the address of the caller's
    `label_accuracy_plan(n, L, weighted)` (the caller keeps it alive).
    `metrics`: None (the x_metrics image of `mode` in this process), or the
    connected entries of the image an estimator's device route names."""
    var prog_context = _accuracy_context(context)
    var entries = metrics
    if metrics is not None:
        classical_connect_numpy(prog_context)
    else:
        entries = metric_route_entries(mode, prog_context)
    var pin = metric_route_of(entries)
    var ins = metric_inputs_unpack(pin.route, inputs, List[Int](), UInt64(0), UInt64(0), PythonObject(None),
                                   prog_context)
    var call = pin.route.program
    # the codes this door encoded (their range is the encoder's) and the
    # admitted weights (`labels_sample_weight_f32`): no second scan
    var words = METRICS_CLS_FLAG_CODES_ADMITTED | METRICS_CLS_FLAG_VALUES_ADMITTED
    if pin.route.ranges:
        words |= METRICS_CLS_FLAG_RANGES
    if pin.route.output_ranges:
        words |= METRICS_CLS_FLAG_OUTPUT_RANGES
    if pin.route.store:
        words |= METRICS_CLS_FLAG_STORE
    var has_w = len(inputs) == 3
    var any_slot = len(ins.slots) > 0
    var head = Array[UInt32, METRICS_CLS_HEAD_WORDS](fill=UInt32(0))
    var a: Array[Int, METRICS_CLS_ADDRESSES] = [
        ins.addresses[0], ins.addresses[1], ins.addresses[2] if has_w else 0, Int(head.unsafe_ptr()),
        Int(MutPointer(to=call)), plan_at, 0, 0, 0,
    ]
    var q: Array[Int, METRICS_CLS_INTS] = [
        n, L, L, 0, 0, 0, 0, words,
        ins.slots[0] if any_slot else -1, ins.slots[1] if any_slot else -1,
        ins.slots[2] if any_slot and has_w else -1,
    ]
    var f: Array[Float64, METRICS_CLS_FLOATS] = [0.0]
    _ = metric_entry_run(ins, EntryRef(metrics_cls_entry_v1, 0), METRICS_CLS_ACCURACY + METRICS_CLS_OP_ADMITTED,
                         Int(a.unsafe_ptr()), METRICS_CLS_ADDRESSES, Int(q.unsafe_ptr()), METRICS_CLS_INTS,
                         Int(f.unsafe_ptr()), METRICS_CLS_FLOATS)
    # The request words are addresses, not owners: keep them past the call.
    _ = a
    _ = q
    _ = f
    _ = call
    _ = ins^
    _ = pin^
    _ = entries
    return bitcast[DType.float64](UInt64(head[8]) | (UInt64(head[9]) << 32))


def labels_accuracy(y_true: PythonObject, prediction: PythonObject, sample_weight: PythonObject, mode: PythonObject,
                   context: PythonObject) raises -> Float64:
    """`_expansion_metrics.accuracy_fraction(y_true, prediction,
    sample_weight, mode)`: the (weighted) matched fraction from the device
    COUNT tail."""
    return labels_accuracy_routed(y_true, prediction, sample_weight, mode, PythonObject(None), context)


def labels_accuracy_routed(y_true: PythonObject, prediction: PythonObject, sample_weight: PythonObject,
                           mode: PythonObject, metrics: PythonObject, context: PythonObject) raises -> Float64:
    """`labels_accuracy` for an estimator with a device route: `metrics` is
    None (the x_metrics image of `mode` in this process) or the connected
    x_metrics entries of the image the estimator's route names (the CPU image
    of a `device="cpu"` estimator beside a device set), which then runs the
    COUNT tail. Same admission, same codes, same program."""
    var caller = String("accuracy_score")
    _refuse_multilabel(y_true, "y_true", caller, context)
    _refuse_multilabel(prediction, "y_pred", caller, context)
    var true = _classification_encoded(y_true, "y_true", context)
    var pred = _classification_encoded(prediction, "y_pred", context)
    if true.n != pred.n:
        raise Error("mojolearn " + caller + ": y_true and y_pred lengths differ")
    if true.kind != pred.kind:
        raise Error("TypeError: mojolearn " + caller + ": y_true and y_pred must use the same label type")
    if true.n > _INT32_MAX:
        raise Error("mojolearn " + caller + ": at most INT32_MAX rows")
    var n = true.n
    var weighted = sample_weight is not None
    var w: Optional[AdmittedX] = None
    if weighted:
        w = labels_sample_weight_f32(sample_weight, n, caller, context)
    var joined = score_keys_union(true.owner, pred.owner)
    var index = score_keys_index(joined)
    var L = len(index.sorted_rows)
    var yt = _codes(true, index, context)
    var yp = _codes(pred, index, context)
    _ = joined^
    _ = true
    _ = pred
    return _accuracy_codes(yt, yp, n, L, w^, mode, context, metrics)


def _accuracy_codes(yt: PythonObject, yp: PythonObject, n: Int, L: Int, var w: Optional[AdmittedX],
                    mode: PythonObject, context: PythonObject, metrics: PythonObject) raises -> Float64:
    """The (weighted) matched fraction of two int32 code vectors over `L`
    labels (a code outside [0, L) never matches), from the device COUNT
    tail. The hit count (unweighted) and the soft binary64 weight sums over
    row blocks (weighted) do not depend on how the labels are numbered, so
    any numbering of the same labels gives the same bits (x_metrics
    cm_epi.mojo `_count`, group.mojo `pair_key_unit`)."""
    # `metrics` None: a classifier's CPU label scope (`labels_scope`, the
    # context of a `device="cpu"` estimator beside a device set) names its CPU
    # x_metrics entries (`labels_metrics_entries`); any other context names
    # none and runs the process's image of `mode`. One dictionary read with
    # the interned key per score.
    var routed = metrics
    if routed is None:
        routed = py_get(context, classical_keys()[].k_labels_metrics_entries)
    if routed is not None and py_type(routed) is py_type(PythonObject("")):
        # the CPU image did not connect at import: its recorded words
        raise Error(String(routed))
    var weighted = False
    if w:
        weighted = True
    # The plan (its one refusal, the Int32 arena bound) is built here, before
    # the image and the inputs are opened, as before; the entry runs it
    # (address word 5; audit ASC, wave 6: the entry had built it after).
    var plan = label_accuracy_plan(n, L, weighted)
    # Only lifetime pins cross the runner's existing boundary. No Python
    # stage records, input tuples, skip pairs or private program instance.
    var inputs: List[PythonObject] = [yt, yp]
    var w_array = PythonObject(None)
    if weighted:
        # fb-boost-copy (2026-11-17): a foreign float32 buffer (an ndarray)
        # is wrapped as a zero-copy Array view the runner reads in place; it
        # was copied into a new zero-filled Array per weighted call (O(n)).
        ref wv = w.value()
        var nk = classical_keys()
        w_array = wv.array if py_type(wv.array) is py_item(context, nk[].k_array_class) else native_f32_view_array(
            wv.array, wv.address, Python.tuple(wv.rows), wv.rows, 1, py_item(context, nk[].k_array_class))
        inputs.append(w_array)
    # the zero-total refusal (weighted) is the entry's, after the run, in the door's words
    var fraction = _accuracy_run(Int(MutPointer(to=plan)), inputs, n, L, mode, context, routed)
    _ = plan^  # read by address inside the entry
    _ = yt
    _ = yp
    _ = w^
    _ = w_array^
    return fraction


# ------------------------------------------- union encode, score from codes
# Lane ne1-h-labels (plan NATIVE_ENTRY_POINTS_AFTER_0866 section H): the
# metric doors encode both label vectors in ONE native call, and a
# classifier's score compares its predicted codes with y encoded against
# `classes_` (no decode of the prediction to label objects and no second
# encode of it). The metric kernels and their inputs per row are the ones
# `labels_accuracy` runs: no bit changes.


def _encoded_side(labels: ScoreLabels, context: PythonObject) raises -> ClassicalLabels:
    """PACK a side's public class list after native distinct-key planning."""
    if labels.encoded:
        return ClassicalLabels(score_keys_pack(labels.owner, List[Int](), True), labels.codes, labels.n)
    var index = score_keys_index(labels.owner.keys)
    var classes = score_keys_pack(labels.owner, index.sorted_rows)
    var codes = _codes(labels, index, context)
    _ = labels
    return ClassicalLabels(classes, codes, labels.n)


def labels_union_encode(y_true: PythonObject, y_pred: PythonObject, caller: String,
                        context: PythonObject) raises -> PythonObject:
    """`_expansion_metrics._pair` without the weights, in one native call:
    the multilabel refusals, both sides read as str or integer labels
    (`_classification_encoded`), the length, kind and INT32 checks in that
    order and with that wording, then `(true_classes, true_codes,
    pred_classes, pred_codes, kind, present)`: each side's sorted distinct
    labels and int32 codes into them, the kind ('string' or 'integer') and
    the sorted union of the two label sets."""
    _refuse_multilabel(y_true, "y_true", caller, context)
    _refuse_multilabel(y_pred, "y_pred", caller, context)
    var true = _classification_encoded(y_true, "y_true", context)
    var pred = _classification_encoded(y_pred, "y_pred", context)
    if true.n != pred.n:
        raise Error("ValueError: mojolearn " + caller + ": y_true and y_pred lengths differ")
    if true.kind != pred.kind:
        raise Error("TypeError: mojolearn " + caller + ": y_true and y_pred must use the same label type")
    if true.n > _INT32_MAX:
        raise Error("ValueError: mojolearn " + caller + ": at most INT32_MAX rows")
    var joined = score_keys_union(true.owner, pred.owner)
    var index = score_keys_index(joined)
    var present = score_keys_pack_pair(true.owner, pred.owner, index.sorted_rows)
    _ = joined^
    var t = _encoded_side(true, context)
    var p = _encoded_side(pred, context)
    return Python.tuple(t.classes, t.codes, p.classes, p.codes, PythonObject(true.kind), present)


def _classes_score_kind(classes: PythonObject, context: PythonObject) raises -> String:
    """'string' when every class is exactly str (or NumPy str_), 'integer'
    when every class is an exact integer scalar (bool excluded): the kind
    the decoded prediction would have been read as. '' for anything else
    (bool, float or object classes, an empty table), which keeps the decode
    route."""
    var b = labels_builtins()
    var cls = py_type(classes)
    if cls is not b.list and cls is not b.tuple:
        return String("")
    var k = len(classes)
    if k == 0:
        return String("")
    var is_tuple = cls is b.tuple
    var all_str = True
    var all_int = True
    var kinds = LabelTypeKinds()
    for i in range(k):  # driver-loop: over the k fitted classes
        var kind = kinds.admit_raw(p3_item(classes, i, is_tuple), context)
        all_str = all_str and kind == 1
        all_int = all_int and kind == 3
    _ = kinds^
    _ = classes  # keep the container alive through the borrowed item reads above
    if all_str:
        return String("string")
    if all_int:
        return String("integer")
    return String("")


def _codes_in_range(codes: PythonObject, code_dtype: String, n: Int, k: Int,
                    context: PythonObject) raises -> Bool:
    """Every code in [0, k): the base binding's `reduce_stat` min and max
    over the code vector (a device tile reduction on a GPU install, the core
    host helper on a CPU-only one); no per-code Python or host loop here."""
    if n == 0:
        return True
    var address = labels_address(codes)
    var native = _native_code(code_dtype)
    var low = labels_reduce_stat(context, address, native, n, 0).i
    var high = labels_reduce_stat(context, address, native, n, 1).i
    _ = codes  # keep the Python object alive through the native calls above
    return low >= 0 and high < k


def labels_score_from_codes(y_true: PythonObject, var classes: PythonObject, codes: PythonObject,
                            sample_weight: PythonObject, mode: PythonObject,
                            context: PythonObject) raises -> Float64:
    """`accuracy_fraction(y_true, classes[codes], sample_weight, mode)` from
    a classifier's predicted codes (an int32 or int64 vector Array into its
    fitted `classes`): y is encoded once against `classes` (a label not in
    it never matches) and the predicted codes go to the COUNT program as
    they are. Same refusals in the same order as the decode route; classes
    that are neither all str nor all integers, and any code outside
    [0, len(classes)) (checked by one native min/max reduction), take that
    route unchanged, so a bad code raises as the decode raised."""
    classes = classifier_label_list(classes, context)
    var kind = _classes_score_kind(classes, context)
    classical_admit_value(codes, context)
    var code_dtype = String(codes.dtype)
    if kind == "" or Int(py=codes.ndim) != 1 or (code_dtype != "<i4" and code_dtype != "<i8"):
        return labels_accuracy(y_true, labels_decode_labels(classes, codes, context), sample_weight, mode, context)
    var n = Int(py=codes.size)
    if not _codes_in_range(codes, code_dtype, n, len(classes), context):
        # The decode route's contract for a code outside [0, len(classes)):
        # the decode raises (IndexError) before y is read, exactly as
        # before; a bad code is never scored as a miss.
        return labels_accuracy(y_true, labels_decode_labels(classes, codes, context), sample_weight, mode, context)
    var caller = String("accuracy_score")
    _refuse_multilabel(y_true, "y_true", caller, context)
    var true = _classification_encoded(y_true, "y_true", context)
    if true.n != n:
        raise Error("mojolearn " + caller + ": y_true and y_pred lengths differ")
    if true.kind != kind:
        raise Error("TypeError: mojolearn " + caller + ": y_true and y_pred must use the same label type")
    if n > _INT32_MAX:
        raise Error("mojolearn " + caller + ": at most INT32_MAX rows")
    var w: Optional[AdmittedX] = None
    if sample_weight is not None:
        w = labels_sample_weight_f32(sample_weight, n, caller, context)
    # Preserve dictionary assignment semantics for rebound duplicate classes:
    # the final matching class wins, while unknown labels retain code -1.
    var order = score_keys_unpack(classes, kind == "string", context)
    var index = score_keys_index(order.keys, keep_last=True, ordered=False)
    var yt = _codes(true, index, context, sorted_code=False)
    _ = order
    _ = true
    var yp = codes
    if code_dtype == "<i8":
        yp = admitted_vector(n, "<i4", context)
        labels_cast(labels_address(codes), "<i8", labels_address(yp), "<i4", n, context)
        _ = codes  # keep the Python object alive through the native call above
        _ = yp  # keep the Python object alive through the native call above
    return _accuracy_codes(yt, yp, n, len(classes), w^, mode, context, PythonObject(None))




# ------------------------------------------------------------ public API
# The names the classical owners call.


# TOMBSTONE: labels_encode_labels (a second name of the one label encoder) deleted 2026-11-08 by lane a2-admit-family; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A2_FAMILY_ADMISSION_HELPERS.patch. Its body is
# classical_encode_labels above.


def classical_decode_labels(classes: PythonObject, codes: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_labels.decode_labels(classes, codes)` for an int32 or int64 codes
    Array."""
    return labels_decode_labels(classes, codes, context)


def classical_union_encode(y_true: PythonObject, y_pred: PythonObject, caller: String,
                           context: PythonObject) raises -> PythonObject:
    """`labels_union_encode`: both metric label vectors in one call."""
    return labels_union_encode(y_true, y_pred, caller, context)


def classical_score_from_codes(y_true: PythonObject, classes: PythonObject, codes: PythonObject,
                               sample_weight: PythonObject, mode: PythonObject,
                               context: PythonObject) raises -> Float64:
    """`labels_score_from_codes`: a classifier's accuracy from its
    predicted codes and fitted classes."""
    return labels_score_from_codes(y_true, classes, codes, sample_weight, mode, context)


def classical_accuracy(y_true: PythonObject, prediction: PythonObject, sample_weight: PythonObject,
                       mode: PythonObject, context: PythonObject) raises -> Float64:
    """`_expansion_metrics.accuracy_fraction(y_true, prediction,
    sample_weight, mode)`."""
    return labels_accuracy(y_true, prediction, sample_weight, mode, context)


def classical_accuracy_routed(y_true: PythonObject, prediction: PythonObject, sample_weight: PythonObject,
                              mode: PythonObject, metrics: PythonObject, context: PythonObject) raises -> Float64:
    """`classical_accuracy` on the x_metrics image an estimator's device route
    names (`metrics`: its connected entries; None is the process's image of
    `mode`)."""
    return labels_accuracy_routed(y_true, prediction, sample_weight, mode, metrics, context)
