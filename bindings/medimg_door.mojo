# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE DOOR OF python/mojolearn/medimg.py (lane nf-medimg, 2026-12-01): every public function is ONE native call,
# `x_medimg_call(op, args, context)`, compiled into both medimg bindings (`_mojolearn_x_medimg`,
# `_mojolearn_x_medimg_host`; the form of bindings/x_image_door.mojo). medimg.py connects the entry once, at import,
# and passes an operation code (`MI_DOOR_*` below, literals there). The codes belong to this door alone.
#
# UNPACK / RUN / PACK. Each function admits its Python arguments (the arrays through the one admission path,
# bindings/admitted_input_unpack.mojo, as C-order float32 words; every option through exact scalar admission,
# `host_inference_scalar`), makes the references' refusals in their order, works out every length and word, and
# hands them to the medimg binding's typed table "mojolearn.medimg.v1" (medimg/plan.mojo) with the GIL released (RUN
# holds no Python object). The per-volume finish of the overlap metrics (medimg/finish.mojo, Mojo on the host) runs
# here on the counts RUN wrote; the result is a new float32 `mojolearn.Array` (PACK). No Python callback, no Python
# arithmetic on data.
#
# Reference semantics (the docstrings of python/mojolearn/medimg.py say the same to users):
#   compute_dice, compute_iou, get_confusion_matrix, compute_confusion_matrix_metric,
#   compute_hausdorff_distance, compute_average_surface_distance: MONAI (monai.metrics) on binarized one-hot
#   (B, C, *spatial) arrays, 1 to 3 spatial axes; include_background, ignore_empty, percentile, directed,
#   symmetric, spacing (one value or one per spatial axis, for every batch item), distance_metric 'euclidean'.
#   compute_volume_similarity: SimpleITK LabelOverlapMeasuresImageFilter's VolumeSimilarity, y_pred the source.
# Every result is float32, as MONAI's. A value that is not 0 or 1 is refused (MONAI warns and computes on it): FIXED.
# Defines read here: none.
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_get, py_type
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_is_array
from bindings.classical_pandas_door import classical_admit_value
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admitted_typed_once, admitted_typed_c, admitted_unfilled, admitted_shape_tuple,
    classical_view,
)
from bindings.admitted_input_run import _typed_kind
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.native_loaded_module_door import native_loaded_module
from bindings.family_common_unpack import family_repr, family_type_name, family_is_str
from bindings.linalg_keys_unpack import linalg_keys
from core.function_device import FunctionDevice, function_device_default
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from medimg.body import MI_MAX_RANK
from medimg.plan import (
    MI_OPERATIONS, MEDIMG_NATIVE_ABI_NAME, MI_OP_OVERLAP, MI_OP_SURFACE, OC_TP, OC_FP, OC_TN, OC_FN, OC_WORDS,
    MI_KIND_HAUSDORFF, MI_KIND_AVERAGE,
)
from medimg.finish import (
    mi_dice, mi_iou, mi_volume_similarity, mi_confusion_metric, MI_CM_TPR, MI_CM_TNR, MI_CM_PPV, MI_CM_NPV,
    MI_CM_FNR, MI_CM_FPR, MI_CM_FDR, MI_CM_FOR, MI_CM_PT, MI_CM_TS, MI_CM_ACC, MI_CM_BA, MI_CM_F1, MI_CM_MCC,
    MI_CM_FM, MI_CM_BM, MI_CM_MK,
)

# The operation codes python/mojolearn/medimg.py passes (literals there, in this order).
comptime MI_DOOR_DICE = 1
comptime MI_DOOR_IOU = 2
comptime MI_DOOR_CONFUSION = 3
comptime MI_DOOR_CONFUSION_METRIC = 4
comptime MI_DOOR_VOLUME_SIMILARITY = 5
comptime MI_DOOR_HAUSDORFF = 6
comptime MI_DOOR_AVERAGE_SURFACE = 7

#: The medimg binding and its table's factory entry (bindings/_mojolearn_x_medimg.mojo).
comptime MI_BINDING = "_mojolearn_x_medimg"
#: Both columns exist (the device image and its host twin), so device="cpu" beside a GPU set runs the host image.
comptime MI_HAS_GPU = True
comptime MI_HAS_CPU = True
#: The kernels index with 32-bit words: an array of more elements (both sides of a surface metric together) is
#: refused by name.
comptime MI_MAX_ELEMENTS = 2147483647


# ---------------------------------------------------------------------------------------------------- scalars


def _where(name: String) -> String:
    return "mojolearn.medimg." + name


def _mi_real(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Float64:
    var b = native_loaded_module("builtins")
    if py_type(v) is b.bool or family_is_str(v) or v is None:
        raise Error("TypeError: " + where + ": " + what + " must be a real number, got " + family_type_name(v))
    host_inference_scalar(v, context)
    return Float64(py=v)


def _mi_flag(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Bool:
    if v is None or family_is_str(v):
        raise Error("TypeError: " + where + ": " + what + " must be True or False, got " + family_type_name(v))
    host_inference_scalar(v, context, True)
    return Bool(py=v)


def _mi_str(v: PythonObject, what: String, where: String) raises -> String:
    if not family_is_str(v):
        raise Error("TypeError: " + where + ": " + what + " must be a string, got " + family_type_name(v))
    return String(py=v)


def _mi_is_seq(v: PythonObject, context: PythonObject) raises -> Bool:
    var b = native_loaded_module("builtins")
    var cls = py_type(v)
    if cls is b.tuple or cls is b.list:
        return True
    var nk = linalg_keys()
    if cls is py_get(context, nk[].k_ndarray):
        return Int(py=v.ndim) == 1
    return False


def _mi_spacing(v: PythonObject, rank: Int, where: String, context: PythonObject) raises -> List[Float64]:
    """MONAI's `spacing`: None (1 on every axis), one positive value for every spatial axis, or one per spatial
    axis; padded at the front to MI_MAX_RANK axes with 1."""
    var out = List[Float64](length=MI_MAX_RANK, fill=1.0)
    if v is None:
        return out^
    if not _mi_is_seq(v, context):
        var x = _mi_real(v, "spacing", where, context)
        if not (x > 0.0):
            raise Error("ValueError: " + where + ": spacing must be positive, got " + String(x))
        for a in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            out[MI_MAX_RANK - rank + a] = x
        return out^
    var n = len(v)
    if n != rank:
        raise Error("ValueError: " + where + ": spacing must have one value per spatial axis (" + String(rank)
                    + "), got " + String(n) + " (one spacing for every batch item is supported)")
    for a in range(rank):  # small-loop(rank <= MI_MAX_RANK)
        var item = v[a]
        if _mi_is_seq(item, context):
            raise Error("ValueError: " + where + ": spacing must be one value per spatial axis; a spacing per batch "
                        + "item is not supported")
        var x = _mi_real(item, "spacing", where, context)
        if not (x > 0.0):
            raise Error("ValueError: " + where + ": spacing must be positive, got " + String(x))
        out[MI_MAX_RANK - rank + a] = x
    return out^


# ---------------------------------------------------------------------------------------------------- arrays


def _mi_admit(source: PythonObject, what: String, where: String, context: PythonObject) raises -> AdmittedBuf:
    """One array argument as C-order float32 words (borrowed when it already is): a numeric array of 3 to 5
    dimensions (batch, channel, 1 to 3 spatial axes), at least one element."""
    var nk = linalg_keys()
    classical_admit_value(source, context)
    var value = source
    if not classical_is_array(value, context) and py_type(value) is not py_get(context, nk[].k_ndarray):
        value = classical_view(value, context, what)
    var pin = AdmittedTypedPin()
    var view = admitted_typed_once(value, context, pin, True)
    var rank = len(view.shape)
    if rank < 3 or rank > 2 + MI_MAX_RANK:
        raise Error("ValueError: " + where + ": " + what + " must have shape (batch, channels, *spatial) with 1 to "
                    + String(MI_MAX_RANK) + " spatial axes, got " + String(rank) + " dimensions")
    var n = view.count()
    if n == 0:
        raise Error("ValueError: " + where + ": " + what + " is empty, shape "
                    + family_repr(admitted_shape_tuple(view.shape)))
    if n > MI_MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": " + what + " has " + String(n) + " elements; at most "
                    + String(MI_MAX_ELEMENTS) + " are supported")
    var item = 0
    var kind = _typed_kind(view, item)
    if kind < 0:
        raise Error("TypeError: " + where + ": " + what + " must be a numeric array")
    return admitted_typed_c(view, pin^, "<f4", what, context)


def _mi_pair(args: PythonObject, where: String, context: PythonObject, mut yp: AdmittedBuf,
             mut yt: AdmittedBuf) raises:
    """y_pred (args[1]) and y (args[2]), admitted, of one shape (MONAI's first refusal)."""
    yp = _mi_admit(args[1], "y_pred", where, context)
    yt = _mi_admit(args[2], "y", where, context)
    if len(yp.shape) != len(yt.shape):
        raise Error("ValueError: " + where + ": y_pred and y should have same shapes, got "
                    + family_repr(admitted_shape_tuple(yp.shape)) + " and "
                    + family_repr(admitted_shape_tuple(yt.shape)) + ".")
    for a in range(len(yp.shape)):  # small-loop(rank <= 5)
        if yp.shape[a] != yt.shape[a]:
            raise Error("ValueError: " + where + ": y_pred and y should have same shapes, got "
                        + family_repr(admitted_shape_tuple(yp.shape)) + " and "
                        + family_repr(admitted_shape_tuple(yt.shape)) + ".")


def _mi_spatial(shape: List[Int]) -> Int:
    var n = 1
    for a in range(2, len(shape)):  # small-loop(at most MI_MAX_RANK spatial axes)
        n *= shape[a]
    return n


def _mi_first_channel(include_background: Bool, channels: Int, where: String) raises -> Int:
    """c0: 1 drops the first channel (MONAI `ignore_background`), which needs a second one."""
    if include_background:
        return 0
    if channels < 2:
        raise Error("ValueError: " + where + ": include_background=False needs at least two channels, got "
                    + String(channels))
    return 1


def _mi_out(shape: List[Int], context: PythonObject) raises -> AdmittedBuf:
    return admitted_unfilled(shape, "<f4", context)


# ---------------------------------------------------------------------------------------------------- RUN


def _mi_provider(args: PythonObject, where: String, context: PythonObject) raises -> PythonObject:
    """The medimg table of the binding this call runs on: the last argument is `device`, the one before it
    `numeric_mode` (read once, after every refusal of the call's own arguments)."""
    var last = len(args) - 1
    var device = function_device_default()
    if args[last] is not None:
        device = function_device_admit(args[last], where, MI_HAS_GPU, MI_HAS_CPU, context,
                                       native_loaded_module("builtins"))
    var binding = estimator_binding_device(device, args[last - 1], MI_BINDING, context, True)
    return neural_descriptor_connect_once(binding, "medimg_native_api_v1", MEDIMG_NATIVE_ABI_NAME, MI_OPERATIONS)


def _mi_run(provider: PythonObject, op: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises:
    """One operation of the table with the GIL released; the kernel's own refusal propagates unchanged."""
    _ = neural_descriptor_execute(provider, op, addresses, ints, floats)


def _mi_counts(args: PythonObject, where: String, include_background: Bool, context: PythonObject,
               mut b: Int, mut cs: Int) raises -> List[Int64]:
    """RUN of the overlap counts of args = (slot, y_pred, y, ...): OC_WORDS words per volume."""
    var yp = AdmittedBuf(PythonObject(None), 0, List[Int]())
    var yt = AdmittedBuf(PythonObject(None), 0, List[Int]())
    _mi_pair(args, where, context, yp, yt)
    b = yp.shape[0]
    var c = yp.shape[1]
    var c0 = _mi_first_channel(include_background, c, where)
    cs = c - c0
    var counts = List[Int64](length=OC_WORDS * b * cs, fill=Int64(0))
    var ints = List[Int]()
    ints.append(b)
    ints.append(c)
    ints.append(c0)
    ints.append(_mi_spatial(yp.shape))
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_OVERLAP, [yp.addr, yt.addr, Int(counts.unsafe_ptr())], ints, List[Float64]())
    _ = yp^
    _ = yt^
    return counts^


# ---------------------------------------------------------------------------------------------------- overlap metrics


def _mi_overlap_metric(args: PythonObject, op: Int, context: PythonObject) raises -> PythonObject:
    """compute_dice: args = (slot, y_pred, y, include_background, ignore_empty, num_classes, numeric_mode, device);
    compute_iou: (slot, y_pred, y, include_background, ignore_empty, numeric_mode, device);
    compute_volume_similarity: (slot, y_pred, y, include_background, numeric_mode, device)."""
    var name = String("compute_dice") if op == MI_DOOR_DICE else (
        String("compute_iou") if op == MI_DOOR_IOU else String("compute_volume_similarity"))
    var where = _where(name)
    if op == MI_DOOR_DICE and args[5] is not None:
        raise Error("NotImplementedError: " + where + ": num_classes (a label-map y_pred) is not supported; pass "
                    + "one-hot arrays (mojolearn.adapters.medimage.one_hot makes them from label maps)")
    var include_background = _mi_flag(args[3], "include_background", where, context)
    var ignore_empty = True
    if op != MI_DOOR_VOLUME_SIMILARITY:
        ignore_empty = _mi_flag(args[4], "ignore_empty", where, context)
    var b = 0
    var cs = 0
    var counts = _mi_counts(args, where, include_background, context, b, cs)
    var out = _mi_out([b, cs], context)
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=out.addr)
    for g in range(b * cs):  # small-loop(per-volume finish of the counts)
        var tp = counts[OC_WORDS * g + OC_TP]
        var fp = counts[OC_WORDS * g + OC_FP]
        var fneg = counts[OC_WORDS * g + OC_FN]
        if op == MI_DOOR_DICE:
            dst[g] = mi_dice(tp, fp, fneg, ignore_empty)
        elif op == MI_DOOR_IOU:
            dst[g] = mi_iou(tp, fp, fneg, ignore_empty)
        else:
            dst[g] = mi_volume_similarity(tp, fp, fneg)
    return out.keep


def _mi_confusion(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """get_confusion_matrix: args = (slot, y_pred, y, include_background, numeric_mode, device); (B, C, 4) float32
    [tp, fp, tn, fn]."""
    var where = _where("get_confusion_matrix")
    var include_background = _mi_flag(args[3], "include_background", where, context)
    var b = 0
    var cs = 0
    var counts = _mi_counts(args, where, include_background, context, b, cs)
    var out = _mi_out([b, cs, OC_WORDS], context)
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=out.addr)
    for i in range(OC_WORDS * b * cs):  # small-loop(per-volume count words)
        dst[i] = Float32(counts[i])
    return out.keep


def _mi_metric_code(name_in: String, where: String) raises -> Int:
    """MONAI `check_confusion_matrix_metric_name`: spaces become underscores, lower case, then the aliases."""
    var name = String(String(name_in.replace(" ", "_")).lower())
    if name == "sensitivity" or name == "recall" or name == "hit_rate" or name == "true_positive_rate" or name == "tpr":
        return MI_CM_TPR
    if name == "specificity" or name == "selectivity" or name == "true_negative_rate" or name == "tnr":
        return MI_CM_TNR
    if name == "precision" or name == "positive_predictive_value" or name == "ppv":
        return MI_CM_PPV
    if name == "negative_predictive_value" or name == "npv":
        return MI_CM_NPV
    if name == "miss_rate" or name == "false_negative_rate" or name == "fnr":
        return MI_CM_FNR
    if name == "fall_out" or name == "false_positive_rate" or name == "fpr":
        return MI_CM_FPR
    if name == "false_discovery_rate" or name == "fdr":
        return MI_CM_FDR
    if name == "false_omission_rate" or name == "for":
        return MI_CM_FOR
    if name == "prevalence_threshold" or name == "pt":
        return MI_CM_PT
    if name == "threat_score" or name == "critical_success_index" or name == "ts" or name == "csi":
        return MI_CM_TS
    if name == "accuracy" or name == "acc":
        return MI_CM_ACC
    if name == "balanced_accuracy" or name == "ba":
        return MI_CM_BA
    if name == "f1_score" or name == "f1":
        return MI_CM_F1
    if name == "matthews_correlation_coefficient" or name == "mcc":
        return MI_CM_MCC
    if name == "fowlkes_mallows_index" or name == "fm":
        return MI_CM_FM
    if (name == "informedness" or name == "bookmaker_informedness" or name == "bm" or name == "youden_index"
            or name == "youden"):
        return MI_CM_BM
    if name == "markedness" or name == "deltap" or name == "mk":
        return MI_CM_MK
    raise Error("NotImplementedError: " + where + ": the metric is not implemented.")


def _mi_confusion_metric(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """compute_confusion_matrix_metric: args = (slot, metric_name, confusion_matrix). The matrix's last axis holds
    [tp, fp, tn, fn]; the result has the other axes. A per-volume table of four words: computed here, on the host,
    in Mojo (no device step: the table is the size of the batch times the channels)."""
    var where = _where("compute_confusion_matrix_metric")
    var code = _mi_metric_code(_mi_str(args[1], "metric_name", where), where)
    var nk = linalg_keys()
    var source = args[2]
    classical_admit_value(source, context)
    var value = source
    if not classical_is_array(value, context) and py_type(value) is not py_get(context, nk[].k_ndarray):
        value = classical_view(value, context, "confusion_matrix")
    var pin = AdmittedTypedPin()
    var view = admitted_typed_once(value, context, pin, True)
    var rank = len(view.shape)
    if rank < 1 or view.shape[rank - 1] != OC_WORDS:
        raise Error("ValueError: " + where + ": the size of the last dimension of confusion_matrix should be 4.")
    var item = 0
    if _typed_kind(view, item) < 0:
        raise Error("TypeError: " + where + ": confusion_matrix must be a numeric array")
    var shape = view.shape.copy()
    var cm = admitted_typed_c(view, pin^, "<f4", "confusion_matrix", context)
    var out_shape = List[Int]()
    for a in range(rank - 1):  # small-loop(the matrix's rank)
        out_shape.append(shape[a])
    var rows = 1
    for a in range(rank - 1):  # small-loop(the matrix's rank)
        rows *= shape[a]
    var out = _mi_out(out_shape, context)
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=cm.addr)
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=out.addr)
    for r in range(rows):  # small-loop(per-volume count words)
        dst[r] = mi_confusion_metric(code, src[OC_WORDS * r + OC_TP], src[OC_WORDS * r + OC_FP],
                                     src[OC_WORDS * r + OC_TN], src[OC_WORDS * r + OC_FN])
    _ = cm^
    return out.keep


# ---------------------------------------------------------------------------------------------------- surface metrics


def _mi_surface(args: PythonObject, hausdorff: Bool, context: PythonObject) raises -> PythonObject:
    """compute_hausdorff_distance: args = (slot, y_pred, y, include_background, distance_metric, percentile,
    directed, spacing, numeric_mode, device); compute_average_surface_distance: (slot, y_pred, y,
    include_background, symmetric, distance_metric, spacing, numeric_mode, device)."""
    var where = _where(String("compute_hausdorff_distance") if hausdorff else String("compute_average_surface_distance"))
    var include_background = _mi_flag(args[3], "include_background", where, context)
    var metric_at = 4 if hausdorff else 5
    var metric = _mi_str(args[metric_at], "distance_metric", where)
    if metric != "euclidean":
        if metric == "chessboard" or metric == "taxicab":
            raise Error("NotImplementedError: " + where + ": distance_metric '" + metric
                        + "' is not supported; use 'euclidean'")
        raise Error("ValueError: " + where + ": distance_metric must be 'euclidean', 'chessboard' or 'taxicab', got '"
                    + metric + "'")
    var percentile = -1.0
    var directed = False
    var symmetric = False
    if hausdorff:
        if args[5] is not None:
            percentile = _mi_real(args[5], "percentile", where, context)
            if not (percentile >= 0.0 and percentile <= 100.0):
                raise Error("ValueError: " + where + ": percentile should be a value between 0 and 100, get "
                            + String(percentile) + ".")
        directed = _mi_flag(args[6], "directed", where, context)
    else:
        symmetric = _mi_flag(args[4], "symmetric", where, context)
    var yp = AdmittedBuf(PythonObject(None), 0, List[Int]())
    var yt = AdmittedBuf(PythonObject(None), 0, List[Int]())
    _mi_pair(args, where, context, yp, yt)
    var rank = len(yp.shape) - 2
    var spacing = _mi_spacing(args[7 if hausdorff else 6], rank, where, context)
    var b = yp.shape[0]
    var c = yp.shape[1]
    var c0 = _mi_first_channel(include_background, c, where)
    var cs = c - c0
    var n = _mi_spatial(yp.shape)
    if 2 * b * cs * n > MI_MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": the two sides hold " + String(2 * b * cs * n) + " voxels; at most "
                    + String(MI_MAX_ELEMENTS) + " are supported")
    var ints = List[Int]()
    ints.append(b)
    ints.append(c)
    ints.append(c0)
    ints.append(rank)
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        var k = a - (MI_MAX_RANK - rank)
        ints.append(yp.shape[2 + k] if k >= 0 else 1)
    ints.append(MI_KIND_HAUSDORFF if hausdorff else MI_KIND_AVERAGE)
    ints.append(1 if directed else 0)
    ints.append(1 if symmetric else 0)
    var floats = List[Float64]()
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK spacings)
        floats.append(spacing[a])
    floats.append(percentile)
    var out = _mi_out([b, cs], context)
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_SURFACE, [yp.addr, yt.addr, out.addr], ints, floats)
    _ = yp^
    _ = yt^
    return out.keep


# ---------------------------------------------------------------------------------------------------- dispatch


def x_medimg_operation(operation: Int, var args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`operation` is an `MI_DOOR_*` code; `args` the public function's arguments in its signature's order, after a
    leading None (slot 0, unused), its last two items `numeric_mode` and `device` where the function has them."""
    classical_connect_numpy(context)
    if operation == MI_DOOR_DICE or operation == MI_DOOR_IOU or operation == MI_DOOR_VOLUME_SIMILARITY:
        return _mi_overlap_metric(args, operation, context)
    if operation == MI_DOOR_CONFUSION:
        return _mi_confusion(args, context)
    if operation == MI_DOOR_CONFUSION_METRIC:
        return _mi_confusion_metric(args, context)
    if operation == MI_DOOR_HAUSDORFF:
        return _mi_surface(args, True, context)
    if operation == MI_DOOR_AVERAGE_SURFACE:
        return _mi_surface(args, False, context)
    raise Error("RuntimeError: mojolearn.medimg: unknown operation " + String(operation))


def _python_error(error: Error) -> PyObjectPtr:
    """The Python exception of a refusal: its class from the message's prefix (bindings/x_image_door.mojo's
    mapping), ValueError when it names none."""
    var message = String(error)
    if message.startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if message.startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    if message.startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    if message.startswith("NotImplementedError:"):
        return raise_python_exception(error_without_class(error, "NotImplementedError"),
                                      ExceptionType("PyExc_NotImplementedError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)


def x_medimg_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_medimg_call(op, args, context)`: the public functions' one native call."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        if len(call) != 3:
            raise Error("TypeError: x_medimg_call takes (op, args, context)")
        var op = Int(py=call[0])
        var result = x_medimg_operation(op, call[1], call[2])
        return result.steal_data()
    except error:
        return _python_error(error)
