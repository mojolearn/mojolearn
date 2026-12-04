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
from medimg.region_body import MI_MAX_OFFSETS
from medimg.plan import (
    MI_OPERATIONS, MEDIMG_NATIVE_ABI_NAME, MI_OP_OVERLAP, MI_OP_SURFACE, OC_TP, OC_FP, OC_TN, OC_FN, OC_WORDS,
    MI_KIND_HAUSDORFF, MI_KIND_AVERAGE, MI_OP_LABEL, MI_OP_LABEL_MAX, MI_OP_BINCOUNT, MI_OP_LARGEST,
    MI_OP_FILL_HOLES, MI_OP_MORPH, MI_MORPH_ERODE, MI_MORPH_DILATE, MI_MORPH_OPEN, MI_MORPH_CLOSE, MI_OP_REGISTER,
    MI_OP_DEMONS, MI_OP_AFFINE, MI_OP_WARP, MI_OP_COMPOSE, MI_MAX_LEVELS, MI_OP_RATES,
)
from medimg.reg_body import MI_METRIC_MEAN_SQUARES, MI_METRIC_CORRELATION
from medimg.reg_finish import MI_TRANSFORM_RIGID, MI_TRANSFORM_AFFINE
from image.resample_body import (
    IMG_MODE_NEAREST, IMG_MODE_WRAP, IMG_MODE_REFLECT, IMG_MODE_MIRROR, IMG_MODE_CONSTANT, IMG_MODE_GRID_WRAP,
    IMG_MODE_GRID_CONSTANT,
)
from medimg.finish import (
    MI_FIN_NONE, MI_FIN_DICE, MI_FIN_DICE_ALL, MI_FIN_IOU, MI_FIN_IOU_ALL, MI_FIN_VOLSIM, MI_CM_TPR, MI_CM_TNR, MI_CM_PPV, MI_CM_NPV,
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
comptime MI_DOOR_LABEL = 8
comptime MI_DOOR_REGION_SIZES = 9
comptime MI_DOOR_LARGEST = 10
comptime MI_DOOR_FILL_HOLES = 11
comptime MI_DOOR_EROSION = 12
comptime MI_DOOR_DILATION = 13
comptime MI_DOOR_OPENING = 14
comptime MI_DOOR_CLOSING = 15
comptime MI_DOOR_REGISTER_RIGID = 16
comptime MI_DOOR_REGISTER_AFFINE = 17
comptime MI_DOOR_DEMONS = 18
comptime MI_DOOR_AFFINE_TRANSFORM = 19
comptime MI_DOOR_WARP = 20
comptime MI_DOOR_COMPOSE = 21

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
    var y_out = List[Float64](length=MI_MAX_RANK, fill=1.0)
    if v is None:
        return y_out^
    if not _mi_is_seq(v, context):
        var x = _mi_real(v, "spacing", where, context)
        if not (x > 0.0):
            raise Error("ValueError: " + where + ": spacing must be positive, got " + String(x))
        for a in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            y_out[MI_MAX_RANK - rank + a] = x
        return y_out^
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
        y_out[MI_MAX_RANK - rank + a] = x
    return y_out^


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
    var unused = AdmittedBuf(PythonObject(None), 0, List[Int]())
    return _mi_overlap(args, where, include_background, context, b, cs, MI_FIN_NONE, unused)


def _mi_overlap(args: PythonObject, where: String, include_background: Bool, context: PythonObject,
                mut b: Int, mut cs: Int, finish: Int, mut metric: AdmittedBuf) raises -> List[Int64]:
    """RUN of the overlap operation: the counts, and with a finish code (medimg/finish.mojo MI_FIN_*) each volume's
    metric, written by the same operation (device finish kernel or host finish) into `metric`, made here as a
    (B, C') float32 output once the shapes are admitted (lane cov-nf-d, 2026-12-01)."""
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
    ints.append(finish)
    var provider = _mi_provider(args, where, context)
    var metric_addr = Int(counts.unsafe_ptr())
    if finish != MI_FIN_NONE:
        metric = _mi_out([b, cs], context)
        metric_addr = metric.addr
    _mi_run(provider, MI_OP_OVERLAP, [yp.addr, yt.addr, Int(counts.unsafe_ptr()), metric_addr], ints,
            List[Float64]())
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
    # the operation writes the metric itself (the device finish kernel or the host finish; lane cov-nf-d,
    # 2026-12-01: was a loop here after the download)
    var code = MI_FIN_VOLSIM
    if op == MI_DOOR_DICE:
        code = MI_FIN_DICE if ignore_empty else MI_FIN_DICE_ALL
    elif op == MI_DOOR_IOU:
        code = MI_FIN_IOU if ignore_empty else MI_FIN_IOU_ALL
    var b = 0
    var cs = 0
    var y_out = AdmittedBuf(PythonObject(None), 0, List[Int]())
    var counts = _mi_overlap(args, where, include_background, context, b, cs, code, y_out)
    _ = len(counts)
    return y_out.keep


def _mi_confusion(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """get_confusion_matrix: args = (slot, y_pred, y, include_background, numeric_mode, device); (B, C, 4) float32
    [tp, fp, tn, fn]."""
    var where = _where("get_confusion_matrix")
    var include_background = _mi_flag(args[3], "include_background", where, context)
    var b = 0
    var cs = 0
    var counts = _mi_counts(args, where, include_background, context, b, cs)
    var y_out = _mi_out([b, cs, OC_WORDS], context)
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y_out.addr)
    for i in range(OC_WORDS * b * cs):  # small-loop(per-volume count words)
        dst[i] = Float32(counts[i])
    return y_out.keep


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
    """compute_confusion_matrix_metric: args = (slot, metric_name, confusion_matrix, numeric_mode, device). The
    matrix's last axis holds [tp, fp, tn, fn]; the result has the other axes. RUN: operation 14 of the table, one row
    per device thread or per host task (medimg/finish.mojo `mi_rates_row`, the one body; lane cov-nf-d,
    2026-12-01)."""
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
    var y_out = _mi_out(out_shape, context)
    var ints = List[Int]()
    ints.append(rows)
    ints.append(code)
    var provider = _mi_provider(args, where, context)
    if rows > 0:  # an empty table has no rows to rate (the table refuses a null address)
        _mi_run(provider, MI_OP_RATES, [cm.addr, y_out.addr], ints, List[Float64]())
    _ = cm^
    return y_out.keep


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
    var y_out = _mi_out([b, cs], context)
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_SURFACE, [yp.addr, yt.addr, y_out.addr], ints, floats)
    _ = yp^
    _ = yt^
    return y_out.keep


# ---------------------------------------------------------------------------------------------------- regions and morphology


def _mi_admit_image(source: PythonObject, what: String, where: String, context: PythonObject) raises -> AdmittedBuf:
    """One image argument as C-order float32 words: a numeric array of 1 to MI_MAX_RANK dimensions, at least one
    element."""
    var nk = linalg_keys()
    classical_admit_value(source, context)
    var value = source
    if not classical_is_array(value, context) and py_type(value) is not py_get(context, nk[].k_ndarray):
        value = classical_view(value, context, what)
    var pin = AdmittedTypedPin()
    var view = admitted_typed_once(value, context, pin, True)
    var rank = len(view.shape)
    if rank < 1 or rank > MI_MAX_RANK:
        raise Error("ValueError: " + where + ": " + what + " must have 1 to " + String(MI_MAX_RANK)
                    + " dimensions, got " + String(rank))
    var n = view.count()
    if n == 0:
        raise Error("ValueError: " + where + ": " + what + " is empty, shape "
                    + family_repr(admitted_shape_tuple(view.shape)))
    if n > MI_MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": " + what + " has " + String(n) + " elements; at most "
                    + String(MI_MAX_ELEMENTS) + " are supported")
    var item = 0
    if _typed_kind(view, item) < 0:
        raise Error("TypeError: " + where + ": " + what + " must be a numeric array")
    return admitted_typed_c(view, pin^, "<f4", what, context)


@always_inline
def _mi_code(o0: Int, o1: Int, o2: Int) -> Int:
    return (o0 + 1) * 9 + (o1 + 1) * 3 + (o2 + 1)


def _mi_connectivity_offsets(rank: Int, connectivity: Int) -> List[Int]:
    """skimage's neighbourhood: every offset on the real axes (the last `rank` of three) with 1 to `connectivity`
    non-zero steps."""
    var y_out = List[Int]()
    for o0 in range(-1, 2):  # small-loop(three steps per axis)
        for o1 in range(-1, 2):  # small-loop(three steps per axis)
            for o2 in range(-1, 2):  # small-loop(three steps per axis)
                if (rank < 3 and o0 != 0) or (rank < 2 and o1 != 0):
                    continue
                var nz = (1 if o0 != 0 else 0) + (1 if o1 != 0 else 0) + (1 if o2 != 0 else 0)
                if nz >= 1 and nz <= connectivity:
                    y_out.append(_mi_code(o0, o1, o2))
    return y_out^


def _mi_connectivity(v: PythonObject, rank: Int, default: Int, where: String, context: PythonObject) raises -> Int:
    if v is None:
        return default
    var b = native_loaded_module("builtins")
    if py_type(v) is b.bool or py_type(v) is b.float or family_is_str(v):
        raise Error("TypeError: " + where + ": connectivity must be an int, got " + family_type_name(v))
    host_inference_scalar(v, context)
    var c = Int(py=v)
    if c < 1 or c > rank:
        raise Error("ValueError: " + where + ": Connectivity for " + String(rank) + "D image should be in [1, ..., "
                    + String(rank) + "]. Got " + String(c) + ".")
    return c


def _mi_structure_offsets(v: PythonObject, rank: Int, where: String, context: PythonObject) raises -> List[Int]:
    """scipy's `structure`: None is the face cross (generate_binary_structure(rank, 1)); else an array of 3 per
    axis whose non-zero entries are the offsets about its centre (origin 0)."""
    if v is None:
        var cross = _mi_connectivity_offsets(rank, 1)
        cross.append(_mi_code(0, 0, 0))
        return cross^
    var st = _mi_admit_image(v, "structure", where, context)
    if len(st.shape) != rank:
        raise Error("RuntimeError: " + where + ": structure and input must have same dimensionality")
    for a in range(rank):  # small-loop(rank <= MI_MAX_RANK)
        if st.shape[a] != 3:
            raise Error("ValueError: " + where + ": structure must have length 3 on every axis (a 3^ndim "
                        + "neighbourhood about its centre); got shape " + family_repr(admitted_shape_tuple(st.shape)))
    var words = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=st.addr)
    var y_out = List[Int]()
    var count = 1
    for _ in range(rank):  # small-loop(rank <= MI_MAX_RANK)
        count *= 3
    for k in range(count):  # small-loop(at most 27 structure entries)
        if words[k] == Float32(0):
            continue
        var o = List[Int](length=MI_MAX_RANK, fill=0)
        var rest = k
        var ax = MI_MAX_RANK - 1
        for _ in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            o[ax] = rest % 3 - 1
            rest = rest // 3
            ax -= 1
        y_out.append(_mi_code(o[0], o[1], o[2]))
    _ = st^
    return y_out^


def _mi_region_words(shape: List[Int], offsets: List[Int]) -> List[Int]:
    """The region words (medimg/plan.mojo): rank, the padded lengths, the offset count and codes."""
    var rank = len(shape)
    var ints = List[Int]()
    ints.append(rank)
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        var k = a - (MI_MAX_RANK - rank)
        ints.append(shape[k] if k >= 0 else 1)
    ints.append(len(offsets))
    for k in range(MI_MAX_OFFSETS):  # small-loop(MI_MAX_OFFSETS code words)
        ints.append(offsets[k] if k < len(offsets) else 13)
    return ints^


def _mi_label(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """skimage.measure.label: args = (slot, label_image, background, return_num, connectivity, numeric_mode,
    device)."""
    var where = _where("label")
    var x = _mi_admit_image(args[1], "label_image", where, context)
    var rank = len(x.shape)
    var background = 0.0
    if args[2] is not None:
        background = _mi_real(args[2], "background", where, context)
    var return_num = _mi_flag(args[3], "return_num", where, context)
    var connectivity = _mi_connectivity(args[4], rank, rank, where, context)
    var ints = _mi_region_words(x.shape, _mi_connectivity_offsets(rank, connectivity))
    ints.append(1)
    var y_out = admitted_unfilled(x.shape, "<i8", context)
    var provider = _mi_provider(args, where, context)
    var count = neural_descriptor_execute(provider, MI_OP_LABEL, [x.addr, y_out.addr], ints, [background])
    _ = x^
    if return_num:
        return Python.tuple(y_out.keep, count)
    return y_out.keep


def _mi_region_sizes(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """region_sizes: args = (slot, label_image, numeric_mode, device); the voxel count of every label 0 .. max."""
    var where = _where("region_sizes")
    var x = _mi_admit_image(args[1], "label_image", where, context)
    var n = 1
    for a in range(len(x.shape)):  # small-loop(rank <= MI_MAX_RANK)
        n *= x.shape[a]
    var provider = _mi_provider(args, where, context)
    var top = neural_descriptor_execute(provider, MI_OP_LABEL_MAX, [x.addr], [n], List[Float64]())
    var y_out = admitted_unfilled([top + 1], "<i8", context)
    _mi_run(provider, MI_OP_BINCOUNT, [x.addr, y_out.addr], [n, top + 1], List[Float64]())
    _ = x^
    return y_out.keep


def _mi_largest(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """MONAI get_largest_connected_component_mask: args = (slot, img, connectivity, num_components, numeric_mode,
    device)."""
    var where = _where("get_largest_connected_component_mask")
    var x = _mi_admit_image(args[1], "img", where, context)
    var rank = len(x.shape)
    var connectivity = _mi_connectivity(args[2], rank, rank, where, context)
    var b = native_loaded_module("builtins")
    if py_type(args[3]) is b.bool or py_type(args[3]) is b.float or family_is_str(args[3]) or args[3] is None:
        raise Error("TypeError: " + where + ": num_components must be an int, got " + family_type_name(args[3]))
    host_inference_scalar(args[3], context)
    var picks = Int(py=args[3])
    if picks < 1:
        raise Error("ValueError: " + where + ": num_components must be at least 1, got " + String(picks))
    var ints = _mi_region_words(x.shape, _mi_connectivity_offsets(rank, connectivity))
    ints.append(picks)
    var y_out = admitted_unfilled(x.shape, "<u1", context)
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_LARGEST, [x.addr, y_out.addr], ints, List[Float64]())
    _ = x^
    return y_out.keep


def _mi_scipy_fixed(v: PythonObject, what: String, where: String) raises:
    """A scipy argument accepted at its default only (None, or 0 for an origin)."""
    if v is None:
        return
    raise Error("NotImplementedError: " + where + ": " + what + " is not supported (leave it at its default)")


def _mi_origin(v: PythonObject, where: String, context: PythonObject) raises:
    if _mi_is_seq(v, context):
        for k in range(len(v)):  # small-loop(one origin per axis)
            if _mi_real(v[k], "origin", where, context) != 0.0:
                raise Error("NotImplementedError: " + where + ": a non-zero origin is not supported")
        return
    if _mi_real(v, "origin", where, context) != 0.0:
        raise Error("NotImplementedError: " + where + ": a non-zero origin is not supported")


def _mi_fill_holes(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """scipy.ndimage.binary_fill_holes: args = (slot, input, structure, output, origin, numeric_mode, device)."""
    var where = _where("binary_fill_holes")
    var x = _mi_admit_image(args[1], "input", where, context)
    var rank = len(x.shape)
    var offsets = _mi_structure_offsets(args[2], rank, where, context)
    _mi_scipy_fixed(args[3], "output", where)
    _mi_origin(args[4], where, context)
    var ints = _mi_region_words(x.shape, offsets)
    var y_out = admitted_unfilled(x.shape, "<u1", context)
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_FILL_HOLES, [x.addr, y_out.addr], ints, List[Float64]())
    _ = x^
    return y_out.keep


def _mi_morph(args: PythonObject, op: Int, context: PythonObject) raises -> PythonObject:
    """scipy.ndimage binary_erosion / binary_dilation: args = (slot, input, structure, iterations, mask, output,
    border_value, origin, brute_force, numeric_mode, device); binary_opening / binary_closing: the same order."""
    var kind = MI_MORPH_ERODE
    var name = String("binary_erosion")
    if op == MI_DOOR_DILATION:
        kind = MI_MORPH_DILATE
        name = String("binary_dilation")
    elif op == MI_DOOR_OPENING:
        kind = MI_MORPH_OPEN
        name = String("binary_opening")
    elif op == MI_DOOR_CLOSING:
        kind = MI_MORPH_CLOSE
        name = String("binary_closing")
    var where = _where(name)
    var x = _mi_admit_image(args[1], "input", where, context)
    var rank = len(x.shape)
    var offsets = _mi_structure_offsets(args[2], rank, where, context)
    var b = native_loaded_module("builtins")
    if py_type(args[3]) is b.bool or py_type(args[3]) is b.float or family_is_str(args[3]) or args[3] is None:
        raise Error("TypeError: " + where + ": iterations must be an int, got " + family_type_name(args[3]))
    host_inference_scalar(args[3], context)
    var iterations = Int(py=args[3])
    _mi_scipy_fixed(args[4], "mask", where)
    _mi_scipy_fixed(args[5], "output", where)
    var border = 1 if _mi_flag(args[6], "border_value", where, context) else 0
    _mi_origin(args[7], where, context)
    _ = _mi_flag(args[8], "brute_force", where, context)
    var ints = _mi_region_words(x.shape, offsets)
    ints.append(kind)
    ints.append(iterations)
    ints.append(border)
    var y_out = admitted_unfilled(x.shape, "<u1", context)
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_MORPH, [x.addr, y_out.addr], ints, List[Float64]())
    _ = x^
    return y_out.keep


# ---------------------------------------------------------------------------------------------------- registration


def _mi_int(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Int:
    var b = native_loaded_module("builtins")
    if py_type(v) is b.bool or py_type(v) is b.float or family_is_str(v) or v is None:
        raise Error("TypeError: " + where + ": " + what + " must be an int, got " + family_type_name(v))
    host_inference_scalar(v, context)
    return Int(py=v)


def _mi_items(v: PythonObject, what: String, where: String, context: PythonObject) raises -> List[PythonObject]:
    """The items of a tuple, list or 1-D ndarray; a scalar is one item."""
    var y_out = List[PythonObject]()
    if not _mi_is_seq(v, context):
        y_out.append(v)
        return y_out^
    for i in range(len(v)):  # driver-loop: over a parameter's items (at most a few)
        y_out.append(v[i])
    return y_out^


def _mi_padded(real: List[Int]) -> List[Int]:
    var y_out = List[Int](length=MI_MAX_RANK, fill=1)
    for r in range(len(real)):  # small-loop(rank <= MI_MAX_RANK)
        y_out[MI_MAX_RANK - len(real) + r] = real[r]
    return y_out^


def _mi_scipy_mode(v: PythonObject, where: String) raises -> Int:
    var m = _mi_str(v, "mode", where)
    if m == "constant":
        return IMG_MODE_CONSTANT
    if m == "nearest":
        return IMG_MODE_NEAREST
    if m == "reflect" or m == "grid-mirror":
        return IMG_MODE_REFLECT
    if m == "mirror":
        return IMG_MODE_MIRROR
    if m == "wrap":
        return IMG_MODE_WRAP
    if m == "grid-wrap":
        return IMG_MODE_GRID_WRAP
    if m == "grid-constant":
        return IMG_MODE_GRID_CONSTANT
    raise Error("RuntimeError: " + where + ": boundary mode not supported: " + m)


def _mi_order(v: PythonObject, where: String, context: PythonObject) raises -> Int:
    var order = _mi_int(v, "order", where, context)
    if order < 0 or order > 5:
        raise Error("RuntimeError: " + where + ": spline order not supported")
    return order


def _mi_register(args: PythonObject, rigid: Bool, context: PythonObject) raises -> PythonObject:
    """register_rigid / register_affine: args = (slot, fixed, moving, metric, learning_rate, number_of_iterations,
    shrink_factors, smoothing_sigmas, numeric_mode, device); returns (matrix, offset, metric_values)."""
    var where = _where(String("register_rigid") if rigid else String("register_affine"))
    var fx = _mi_admit_image(args[1], "fixed", where, context)
    var mv = _mi_admit_image(args[2], "moving", where, context)
    var rank = len(fx.shape)
    if len(mv.shape) != rank:
        raise Error("ValueError: " + where + ": fixed and moving must have the same number of dimensions")
    var metric_name = _mi_str(args[3], "metric", where)
    var metric = MI_METRIC_MEAN_SQUARES
    if metric_name == "correlation":
        metric = MI_METRIC_CORRELATION
    elif metric_name != "mean_squares":
        raise Error("ValueError: " + where + ": metric must be 'mean_squares' or 'correlation', got '" + metric_name
                    + "'")
    var lr = _mi_real(args[4], "learning_rate", where, context)
    if not (lr > 0.0):
        raise Error("ValueError: " + where + ": learning_rate must be positive")
    var iterations = _mi_int(args[5], "number_of_iterations", where, context)
    if iterations < 0:
        raise Error("ValueError: " + where + ": number_of_iterations must be non-negative")
    var shrinks = _mi_items(args[6], "shrink_factors", where, context)
    var sigmas = _mi_items(args[7], "smoothing_sigmas", where, context)
    var levels = len(shrinks)
    if levels < 1 or levels > MI_MAX_LEVELS:
        raise Error("ValueError: " + where + ": shrink_factors must hold 1 to " + String(MI_MAX_LEVELS) + " levels")
    if len(sigmas) != levels:
        raise Error("ValueError: " + where + ": smoothing_sigmas must have one value per level of shrink_factors")
    var ints = List[Int]()
    ints.append(rank)
    var fp = _mi_padded(fx.shape)
    var mp = _mi_padded(mv.shape)
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(fp[a])
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(mp[a])
    var transform = MI_TRANSFORM_RIGID if rigid else MI_TRANSFORM_AFFINE
    ints.append(transform)
    ints.append(metric)
    ints.append(levels)
    ints.append(iterations)
    var floats = List[Float64]()
    floats.append(lr)
    for l in range(MI_MAX_LEVELS):  # small-loop(MI_MAX_LEVELS words)
        if l < levels:
            var s = _mi_int(shrinks[l], "shrink_factors", where, context)
            if s < 1:
                raise Error("ValueError: " + where + ": every shrink factor must be at least 1")
            ints.append(s)
            var g = _mi_real(sigmas[l], "smoothing_sigmas", where, context)
            if not (g >= 0.0):
                raise Error("ValueError: " + where + ": every smoothing sigma must be non-negative")
            floats.append(g)
        else:
            ints.append(1)
            floats.append(0.0)
    var init = List[Float32](length=12, fill=Float32(0))
    if not rigid:
        for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            init[i * rank + i] = Float32(1)
    var result = List[Float32](length=12, fill=Float32(0))
    var values = List[Float32](length=MI_MAX_LEVELS, fill=Float32(0))
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_REGISTER, [fx.addr, mv.addr, Int(init.unsafe_ptr()), Int(result.unsafe_ptr()),
                                       Int(values.unsafe_ptr())], ints, floats)
    _ = fx^
    _ = mv^
    _ = init^  # the run reads init through its address: keep it alive past the call
    var matrix = _mi_out([rank, rank], context)
    var offset = _mi_out([rank], context)
    var metric_values = _mi_out([levels], context)
    var mp_ = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=matrix.addr)
    var op_ = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=offset.addr)
    var vp_ = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=metric_values.addr)
    for k in range(rank * rank):  # small-loop(rank^2 words)
        mp_[k] = result[k]
    for i in range(rank):  # small-loop(rank words)
        op_[i] = result[rank * rank + i]
    for l in range(levels):  # small-loop(one word per level)
        vp_[l] = values[l]
    return Python.tuple(matrix.keep, offset.keep, metric_values.keep)


def _mi_demons(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """demons_registration: args = (slot, fixed, moving, number_of_iterations, standard_deviations,
    initial_displacement_field, numeric_mode, device); returns the field (ndim, *fixed.shape)."""
    var where = _where("demons_registration")
    var fx = _mi_admit_image(args[1], "fixed", where, context)
    var mv = _mi_admit_image(args[2], "moving", where, context)
    var rank = len(fx.shape)
    var same = len(mv.shape) == rank
    if same:
        for a in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            if mv.shape[a] != fx.shape[a]:
                same = False
    if not same:
        raise Error("ValueError: " + where + ": fixed and moving must have the same shape")
    var iterations = _mi_int(args[3], "number_of_iterations", where, context)
    if iterations < 0:
        raise Error("ValueError: " + where + ": number_of_iterations must be non-negative")
    var sds = _mi_items(args[4], "standard_deviations", where, context)
    var sigma = _mi_real(sds[0], "standard_deviations", where, context)
    for k in range(1, len(sds)):  # small-loop(one value per axis)
        if _mi_real(sds[k], "standard_deviations", where, context) != sigma:
            raise Error("NotImplementedError: " + where + ": standard_deviations must be one value for every axis")
    if not (sigma >= 0.0):
        raise Error("ValueError: " + where + ": standard_deviations must be non-negative")
    var out_shape = List[Int]()
    out_shape.append(rank)
    for a in range(rank):  # small-loop(rank <= MI_MAX_RANK)
        out_shape.append(fx.shape[a])
    var has_init = args[5] is not None
    var init_addr = fx.addr
    var init = AdmittedBuf(PythonObject(None), 0, List[Int]())
    if has_init:
        init = _mi_admit_field(args[5], "initial_displacement_field", where, context)
        if len(init.shape) != rank + 1:
            raise Error("ValueError: " + where + ": initial_displacement_field must have shape (ndim, *fixed.shape)")
        for a in range(rank + 1):  # small-loop(rank + 1 lengths)
            if init.shape[a] != out_shape[a]:
                raise Error("ValueError: " + where + ": initial_displacement_field must have shape (ndim, "
                            + "*fixed.shape)")
        init_addr = init.addr
    var ints = List[Int]()
    ints.append(rank)
    var dp = _mi_padded(fx.shape)
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(dp[a])
    ints.append(iterations)
    ints.append(1 if has_init else 0)
    var y_out = _mi_out(out_shape, context)
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_DEMONS, [fx.addr, mv.addr, init_addr, y_out.addr], ints, [sigma])
    _ = fx^
    _ = mv^
    _ = init^
    return y_out.keep


def _mi_admit_field(source: PythonObject, what: String, where: String, context: PythonObject) raises -> AdmittedBuf:
    """A displacement field (ndim, *spatial) as C-order float32 words: 2 to MI_MAX_RANK + 1 dimensions."""
    var nk = linalg_keys()
    classical_admit_value(source, context)
    var value = source
    if not classical_is_array(value, context) and py_type(value) is not py_get(context, nk[].k_ndarray):
        value = classical_view(value, context, what)
    var pin = AdmittedTypedPin()
    var view = admitted_typed_once(value, context, pin, True)
    var nd = len(view.shape)
    if nd < 2 or nd > MI_MAX_RANK + 1 or view.shape[0] != nd - 1:
        raise Error("ValueError: " + where + ": " + what + " must have shape (ndim, *spatial) with 1 to "
                    + String(MI_MAX_RANK) + " spatial axes, got " + family_repr(admitted_shape_tuple(view.shape)))
    if view.count() == 0 or view.count() > MI_MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": " + what + " is empty or too large")
    var item = 0
    if _typed_kind(view, item) < 0:
        raise Error("TypeError: " + where + ": " + what + " must be a numeric array")
    return admitted_typed_c(view, pin^, "<f4", what, context)


def _mi_affine_transform(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """scipy.ndimage.affine_transform: args = (slot, input, matrix, offset, output_shape, output, order, mode, cval,
    prefilter, numeric_mode, device)."""
    var where = _where("affine_transform")
    var x = _mi_admit_image(args[1], "input", where, context)
    var rank = len(x.shape)
    var order = _mi_order(args[6], where, context)
    var mode = _mi_scipy_mode(args[7], where)
    var cval = _mi_real(args[8], "cval", where, context)
    var prefilter = _mi_flag(args[9], "prefilter", where, context)
    _mi_scipy_fixed(args[5], "output", where)
    var m = _mi_admit_image(args[2], "matrix", where, context)
    var mw = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=m.addr)
    var words = List[Float32](length=rank * rank + rank, fill=Float32(0))
    var homogeneous = False
    if len(m.shape) == 1 and m.shape[0] == rank:
        for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            words[i * rank + i] = mw[i]
    elif len(m.shape) == 2 and m.shape[0] == rank and m.shape[1] == rank:
        for k in range(rank * rank):  # small-loop(rank^2 words)
            words[k] = mw[k]
    elif len(m.shape) == 2 and m.shape[0] == rank + 1 and m.shape[1] == rank + 1:
        homogeneous = True
        for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            for j in range(rank):  # small-loop(rank <= MI_MAX_RANK)
                words[i * rank + j] = mw[i * (rank + 1) + j]
            words[rank * rank + i] = mw[i * (rank + 1) + rank]
    else:
        raise Error("RuntimeError: " + where + ": invalid shape for the matrix (ndim,), (ndim, ndim) or (ndim + 1, "
                    + "ndim + 1)")
    if not homogeneous and classical_is_array(args[3], context):
        # a mojolearn Array offset (register_rigid and register_affine return one): its words, admitted as float32
        # like the matrix (the item path below took it for a scalar and refused it: "scalar model state requires
        # native values"; lane verify-fix, 2026-12-04, lane fn-medimg-registration). Float32 of each word, as below.
        var ob = _mi_admit_image(args[3], "offset", where, context)
        if len(ob.shape) != 1 or ob.shape[0] != rank:
            raise Error("RuntimeError: " + where + ": offset must have one value per axis")
        var ow = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=ob.addr)
        for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            words[rank * rank + i] = ow[i]
        _ = ob^
    elif not homogeneous:
        var off = _mi_items(args[3], "offset", where, context)
        if len(off) == 1 and not _mi_is_seq(args[3], context):
            var o = _mi_real(off[0], "offset", where, context)
            for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
                words[rank * rank + i] = Float32(o)
        elif len(off) == rank:
            for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
                words[rank * rank + i] = Float32(_mi_real(off[i], "offset", where, context))
        else:
            raise Error("RuntimeError: " + where + ": offset must have one value per axis")
    var out_real = x.shape.copy()
    if args[4] is not None:
        var shp = _mi_items(args[4], "output_shape", where, context)
        if len(shp) != rank:
            raise Error("RuntimeError: " + where + ": output_shape must have one length per axis")
        for a in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            out_real[a] = _mi_int(shp[a], "output_shape", where, context)
            if out_real[a] < 1:
                raise Error("ValueError: " + where + ": every output length must be positive")
    var ints = List[Int]()
    ints.append(rank)
    var ip = _mi_padded(x.shape)
    var op = _mi_padded(out_real)
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(ip[a])
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(op[a])
    ints.append(order)
    ints.append(mode)
    ints.append(1 if prefilter else 0)
    var y_out = _mi_out(out_real, context)
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_AFFINE, [x.addr, Int(words.unsafe_ptr()), y_out.addr], ints, [cval])
    _ = x^
    _ = m^
    _ = words^  # the run reads words through its address: keep it alive past the call
    return y_out.keep


def _mi_warp(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """warp: args = (slot, image, displacement_field, order, mode, cval, prefilter, numeric_mode, device)."""
    var where = _where("warp")
    var x = _mi_admit_image(args[1], "image", where, context)
    var rank = len(x.shape)
    var fld = _mi_admit_field(args[2], "displacement_field", where, context)
    if fld.shape[0] != rank:
        raise Error("ValueError: " + where + ": displacement_field must have one plane per axis of image ("
                    + String(rank) + "), got " + String(fld.shape[0]))
    var order = _mi_order(args[3], where, context)
    var mode = _mi_scipy_mode(args[4], where)
    var cval = _mi_real(args[5], "cval", where, context)
    var prefilter = _mi_flag(args[6], "prefilter", where, context)
    var grid = List[Int]()
    for a in range(1, len(fld.shape)):  # small-loop(rank <= MI_MAX_RANK)
        grid.append(fld.shape[a])
    var ints = List[Int]()
    ints.append(rank)
    var ip = _mi_padded(x.shape)
    var gp = _mi_padded(grid)
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(ip[a])
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(gp[a])
    ints.append(order)
    ints.append(mode)
    ints.append(1 if prefilter else 0)
    var y_out = _mi_out(grid, context)
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_WARP, [x.addr, fld.addr, y_out.addr], ints, [cval])
    _ = x^
    _ = fld^
    return y_out.keep


def _mi_compose(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """compose_displacement_fields: args = (slot, first, second, numeric_mode, device)."""
    var where = _where("compose_displacement_fields")
    var a1 = _mi_admit_field(args[1], "first", where, context)
    var a2 = _mi_admit_field(args[2], "second", where, context)
    var same = len(a1.shape) == len(a2.shape)
    if same:
        for a in range(len(a1.shape)):  # small-loop(rank + 1 lengths)
            if a1.shape[a] != a2.shape[a]:
                same = False
    if not same:
        raise Error("ValueError: " + where + ": first and second must have the same shape")
    var rank = a1.shape[0]
    var grid = List[Int]()
    for a in range(1, len(a1.shape)):  # small-loop(rank <= MI_MAX_RANK)
        grid.append(a1.shape[a])
    var ints = List[Int]()
    ints.append(rank)
    var gp = _mi_padded(grid)
    for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(gp[a])
    var y_out = _mi_out(a1.shape, context)
    var provider = _mi_provider(args, where, context)
    _mi_run(provider, MI_OP_COMPOSE, [a1.addr, a2.addr, y_out.addr], ints, List[Float64]())
    _ = a1^
    _ = a2^
    return y_out.keep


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
    if operation == MI_DOOR_LABEL:
        return _mi_label(args, context)
    if operation == MI_DOOR_REGION_SIZES:
        return _mi_region_sizes(args, context)
    if operation == MI_DOOR_LARGEST:
        return _mi_largest(args, context)
    if operation == MI_DOOR_FILL_HOLES:
        return _mi_fill_holes(args, context)
    if operation >= MI_DOOR_EROSION and operation <= MI_DOOR_CLOSING:
        return _mi_morph(args, operation, context)
    if operation == MI_DOOR_REGISTER_RIGID or operation == MI_DOOR_REGISTER_AFFINE:
        return _mi_register(args, operation == MI_DOOR_REGISTER_RIGID, context)
    if operation == MI_DOOR_DEMONS:
        return _mi_demons(args, context)
    if operation == MI_DOOR_AFFINE_TRANSFORM:
        return _mi_affine_transform(args, context)
    if operation == MI_DOOR_WARP:
        return _mi_warp(args, context)
    if operation == MI_DOOR_COMPOSE:
        return _mi_compose(args, context)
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
