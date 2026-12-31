# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEDIMG FUNCTIONS' TYPED ENTRY (lane P3-F4 FN-SIGNAL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN
the door sequences"): the work bindings/medimg_door.mojo does between its UNPACK and the medimg table
"mojolearn.medimg.v1" (medimg/plan.mojo), moved into core, Python-free: the refusals in the door's words and order,
every length, code and word, the table operations, the per-volume packing of the outputs. The generic C function
call reaches it through image/function_rows_image.mojo; the Python door keeps its own sequence until the Python pass,
which switches every `_mi_*` function to this entry and deletes them.

  0 compute_dice  1 compute_iou  2 get_confusion_matrix  3 compute_confusion_matrix_metric
  4 compute_volume_similarity  5 compute_hausdorff_distance  6 compute_average_surface_distance  7 label
  8 region_sizes  9 get_largest_connected_component_mask  10 binary_fill_holes  15 register_rigid  16 register_affine
  17 demons_registration  18 affine_transform  19 warp  20 compose_displacement_fields  21 ndimage.label

ON THE DEVICE (lane w912): an array the schema marks "device_read" and a session lends is read where it lies, and the array
answers stay there (image/ndi_lent.mojo `image_arg32`, `ImageFields`); a count and a registration's few numbers are host
values.

THE REQUEST (descriptor; borrowed until return):
  addresses (MEDIMG_FN_ADDRESSES): 0 the first array (y_pred, confusion_matrix, label_image, img, input, fixed,
    image, first) and 1 the second (y, structure, moving, matrix, displacement_field, second), each C-order float32
    (the call casts float64 / int32 / int64 / uint8 once, as the door's admission does), 2 the medimg table of the
    column (the route row's companion), 3 not lent and not read (the entry's fields are passed to its steps by
    reference; lane w912a), 4 list A (float64 words, count int 42:
    spacing | origin | shrink_factors | standard_deviations | offset, lent by the array form of a union or a list),
    5 list B (count int 43: smoothing_sigmas | output_shape), 6 the third array (demons'
    initial_displacement_field), 7 metric_name's UTF-8 bytes (count int 44), 8 the scipy.ndimage functions' `output`,
    written in place (image/ndi_output.mojo; its rank, extents and dtype ints 50 .. 59)
  ints (MEDIMG_FN_INTS): 0 / 9 / 18 the three arrays' ranks (rank_pack) and 1..8 / 10..17 / 19..26 their extents
    (extents_pack), 27 include_background, 28 ignore_empty, 29 directed, 30 symmetric, 31 distance_metric (0
    'euclidean', 1 'chessboard', 2 'taxicab'), 32 return_num (register_*: return_history), 33 connectivity, 34
    num_components (compute_dice: num_classes), 37 metric (0 'mean_squares', 1 'correlation'), 38
    number_of_iterations, 39 order, 40 mode (the IMG_MODE_* word), 41 prefilter, 42 43 44 the lists' and the
    text's counts, 45 connectivity's absent-value flag and 46 percentile's (`none_flag_word`: 0 None, else given;
    never an in-band sentinel), 47 spacing's form, 48 origin's form, 49 offset's form (the union's form word: 0
    None, 1 one number, 2 a sequence; read by `fn_word_int`: the VALUE KIND decides, never the length), 60 .. 62 the three
    arrays' dtypes
  floats (MEDIMG_FN_FLOATS): 0 percentile, 1 background (None packs 0, skimage's), 2 learning_rate, 3 cval, 4
    spacing given as one number, 5 origin / offset given as one number (request word 63 + j)
THE RESULT WORD: the RESULT this entry mints (`entry_result`, core/fn_entry_kit.mojo FnResult): every output is an
entry field, of Python's dtype: the metrics float32; label int64 labels and, with return_num, the rank-0 int64 num;
region_sizes int64; the masks (largest component, fill holes, morphology) uint8 0 / 1 (Python's '<u1': the kernel's
bytes are written straight into the field); register_*: matrix, offset, metric_values float32; demons the field;
affine_transform / warp / compose float32.

CARE: per call, as the door: the arrays cast once, a few per-axis words, the door's table operations, each output
allocated once and moved into the RESULT (no copy). State: none.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.device_write import on_device
from core.fn_entry_kit import (
    FnArray, fn_array, fn_numbers, fn_table_call, fn_shape_text, fn_text, FnResult,
    FN_F32, FN_I64, FN_U8, FnIntPtr, FnF64Ptr,
)
from core.fn_words import fn_given, fn_word_int
from core.fn_entry_kit import FN_F64  # lane w641 (T12): affine_transform's float64 answer
from core.fn_entry_kit import FN_I32  # lane w641 (T12): ndimage.label's int32 labels
from image.ndi_lent import ImageFields, image_arg32  # lane w912: arrays lent on the device
from image.ndi_output import ndi_land
from image.ndi_admit import ndi_axes, ndi_kept  # lane w753a: ndimage's calls past the region kernels
from image.ndi_binary import ndi_cross, ndi_structure
from image.ndi_distance import NDI_CHESSBOARD, NDI_EUCLIDEAN, NDI_TAXICAB
from image.ndi_label import ndi_fill_words, ndi_label_words
from medimg.affine_lent import (
    AFFINE_DIAGONAL, AFFINE_HOMOGENEOUS, AFFINE_SQUARE, AFFINE_WITH_OFFSET, affine_words_lent,
)
from medimg.body import MI_MAX_RANK, OM_ONE, OM_PRED, OM_RAW, OM_TRUE
from medimg.region_body import MI_MAX_OFFSETS
from medimg.plan import (
    MI_OP_OVERLAP, MI_OP_SURFACE, OC_WORDS, MI_KIND_HAUSDORFF, MI_KIND_AVERAGE, MI_OP_LABEL, MI_OP_LABEL_MAX,
    MI_OP_BINCOUNT, MI_OP_LARGEST, MI_OP_FILL_HOLES, MI_OP_REGISTER, MI_OP_DEMONS, MI_OP_AFFINE, MI_OP_WARP,
    MI_OP_COMPOSE, MI_MAX_LEVELS, MI_OP_RATES, MI_OP_LABEL_ANY, MI_OP_FILL_ANY, MI_LABEL_FEATURES, MI_LENT_SHIFT,
    RA_FIXED, RA_MOVING, RA_INIT, RA_RESULT, RA_VALUES, RA_HISTORY, RA_LEN,
)
from medimg.reg_body import MI_METRIC_MEAN_SQUARES, MI_METRIC_CORRELATION
from medimg.reg_finish import MI_TRANSFORM_RIGID, MI_TRANSFORM_AFFINE
from medimg.finish import (
    MI_FIN_COUNTS, MI_FIN_DICE, MI_FIN_DICE_ALL, MI_FIN_IOU, MI_FIN_IOU_ALL, MI_FIN_VOLSIM, MI_CM_TPR, MI_CM_TNR,
    MI_CM_PPV, MI_CM_NPV, MI_CM_FNR, MI_CM_FPR, MI_CM_FDR, MI_CM_FOR, MI_CM_PT, MI_CM_TS, MI_CM_ACC, MI_CM_BA,
    MI_CM_F1, MI_CM_MCC, MI_CM_FM, MI_CM_BM, MI_CM_MK,
)

comptime MEDIMG_FN_ABI = "mojolearn.medimg.functions.v1"
comptime MEDIMG_FN_OPERATION_COUNT = 22
comptime MEDIMG_FN_OPERATIONS = "0 compute_dice -;1 compute_iou -;2 get_confusion_matrix -;3 compute_confusion_matrix_metric -;4 compute_volume_similarity -;5 compute_hausdorff_distance -;6 compute_average_surface_distance -;7 label -;8 region_sizes -;9 get_largest_connected_component_mask -;10 binary_fill_holes -;15 register_rigid -;16 register_affine -;17 demons_registration -;18 affine_transform -;19 warp -;20 compose_displacement_fields -;21 ndimage.label -"
comptime MEDIMG_FN_ADDRESSES = 9
comptime MEDIMG_FN_INTS = 63
comptime _A_OUTPUT = 8
comptime _Q_OUTPUT = 50
comptime MEDIMG_FN_FLOATS = 6

comptime _OP_DICE = 0
comptime _OP_IOU = 1
comptime _OP_CONFUSION = 2
comptime _OP_CONFUSION_METRIC = 3
comptime _OP_VOLSIM = 4
comptime _OP_HAUSDORFF = 5
comptime _OP_AVERAGE = 6
comptime _OP_LABEL = 7
comptime _OP_REGION_SIZES = 8
comptime _OP_LARGEST = 9
comptime _OP_FILL_HOLES = 10
# (11 .. 14 were the binary morphology, image/ndi_binary_entry.mojo's since lane w753: no schema row names them, and the
# numbers are not reused; lane w912 deleted their body here)
comptime _OP_RIGID = 15
comptime _OP_AFFINE_REG = 16
comptime _OP_DEMONS = 17
comptime _OP_AFFINE_TRANSFORM = 18
comptime _OP_WARP = 19
comptime _OP_COMPOSE = 20
#: lane w641 (T12): SciPy's ndimage.label on medimg.label's body
comptime _OP_NDI_LABEL = 21

comptime _A_0 = 0
comptime _A_1 = 1
comptime _A_TABLE = 2
comptime _A_LA = 4
comptime _A_LB = 5
comptime _A_2 = 6
comptime _A_TEXT = 7
comptime _Q_0 = 0
comptime _Q_1 = 9
comptime _Q_2 = 18
comptime _Q_INCLUDE_BG = 27
comptime _Q_IGNORE_EMPTY = 28
comptime _Q_DIRECTED = 29
comptime _Q_SYMMETRIC = 30
comptime _Q_DISTANCE = 31
comptime _Q_RETURN_NUM = 32
comptime _Q_CONNECTIVITY = 33
comptime _Q_NUM_COMPONENTS = 34
comptime _Q_CLASSES = 34  # compute_dice's num_classes
#: the class numbers float32 words hold apart
comptime _MOST_CLASSES = 1 << 24
comptime _Q_METRIC = 37
comptime _Q_N_ITER = 38
comptime _Q_ORDER = 39
comptime _Q_MODE = 40
comptime _Q_PREFILTER = 41
comptime _Q_NA = 42
comptime _Q_NB = 43
comptime _Q_NTEXT = 44
comptime _Q_CONNECTIVITY_GIVEN = 45
comptime _Q_PERCENTILE_GIVEN = 46
comptime _Q_SPACING_FORM = 47
comptime _Q_ORIGIN_FORM = 48
comptime _Q_OFFSET_FORM = 49
#: lane w753a: binary_fill_holes' axes, their form and one number, in words its row leaves free (a sequence is list B)
comptime _Q_AXES_FORM = 38
comptime _Q_AXES_ONE = 39
#: the three arrays' dtypes, 60 .. 62 (lane w912; affine_transform's input, which takes one dtype, states the caller's: a
#: float64 input is answered in float64)
comptime _Q_DTYPE = 60
#: task T17: register_rigid / register_affine's return_history, in the word label's return_num takes (no function
#: has both; the request keeps its 50 words)
comptime _Q_RETURN_HISTORY = _Q_RETURN_NUM
comptime _F_PERCENTILE = 0
comptime _F_BACKGROUND = 1
comptime _F_LR = 2
comptime _F_CVAL = 3
comptime _F_SPACING_ONE = 4
comptime _F_VALUE_ONE = 5
#: a union's form word (module note): 0 None, 1 one number, 2 a sequence
comptime _FORM_NUMBER = 1
comptime _FORM_SEQUENCE = 2
#: The kernels index with 32-bit words (bindings/medimg_door.mojo MI_MAX_ELEMENTS).
comptime _MAX_ELEMENTS = 2147483647

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _where(name: String) -> String:
    """lane w641 (T12 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): SciPy's functions this entry runs are served
    in `ndimage` (core/schema/functions/ndimage.json), so they speak as mojolearn.ndimage."""
    if name == "binary_fill_holes" or name == "affine_transform":
        return "mojolearn.ndimage." + name
    return "mojolearn.medimg." + name


def _name(op: Int) -> String:
    if op == _OP_DICE:
        return String("compute_dice")
    if op == _OP_IOU:
        return String("compute_iou")
    if op == _OP_VOLSIM:
        return String("compute_volume_similarity")
    if op == _OP_HAUSDORFF:
        return String("compute_hausdorff_distance")
    if op == _OP_AVERAGE:
        return String("compute_average_surface_distance")
    if op == _OP_RIGID:
        return String("register_rigid")
    return String("register_affine")


def _run(fields: ImageFields, a: FnIntPtr, op: Int, var addresses: List[Int], ints: List[Int], floats: List[Float64],
         lent: Int = 0, answer: Int = -1) raises -> Int:
    """One operation of the column's medimg table; its result word (a label count, the largest label). `lent`: which of its
    addresses are arrays in device memory (`ImageArg.bit`); `answer`: the address of a field of `_out`, which is where the
    call's answers live (-1: every answer is a host word)."""
    var there = lent
    if answer >= 0 and fields.there():
        there |= 1 << answer
    return fn_table_call(a[unsafe_offset=_A_TABLE], op | (there << MI_LENT_SHIFT), addresses, ints, floats)


# ---------------------------------------------------------------------------------------------------- arrays


def _admit_volumes(x: FnArray, what: String, where: String) raises:
    """`_mi_admit`: (batch, channels, 1 to MI_MAX_RANK spatial axes), at least one element, the 32-bit bound."""
    var rank = x.rank()
    if rank < 3 or rank > 2 + MI_MAX_RANK:
        raise Error("ValueError: " + where + ": " + what + " must have shape (batch, channels, *spatial) with 1 to "
                    + String(MI_MAX_RANK) + " spatial axes, got " + String(rank) + " dimensions")
    _admit_count(x, what, where)


def _admit_image(x: FnArray, what: String, where: String) raises:
    """`_mi_admit_image`: 1 to MI_MAX_RANK dimensions, at least one element, the 32-bit bound."""
    var rank = x.rank()
    if rank < 1 or rank > MI_MAX_RANK:
        raise Error("ValueError: " + where + ": " + what + " must have 1 to " + String(MI_MAX_RANK)
                    + " dimensions, got " + String(rank))
    _admit_count(x, what, where)


def _admit_count(x: FnArray, what: String, where: String) raises:
    var n = x.count()
    if n == 0:
        raise Error("ValueError: " + where + ": " + what + " is empty, shape " + fn_shape_text(x.dims))
    if n > _MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": " + what + " has " + String(n) + " elements; at most "
                    + String(_MAX_ELEMENTS) + " are supported")


def _admit_field(x: FnArray, what: String, where: String) raises:
    """`_mi_admit_field`: (ndim, *spatial) with 1 to MI_MAX_RANK spatial axes."""
    var nd = x.rank()
    if nd < 2 or nd > MI_MAX_RANK + 1 or x.dims[0] != nd - 1:
        raise Error("ValueError: " + where + ": " + what + " must have shape (ndim, *spatial) with 1 to "
                    + String(MI_MAX_RANK) + " spatial axes, got " + fn_shape_text(x.dims))
    if x.count() == 0 or x.count() > _MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": " + what + " is empty or too large")


def _pair(a: FnIntPtr, q: FnIntPtr, where: String, mut yp: FnArray, mut yt: FnArray) raises:
    """`_mi_pair`: y_pred and y admitted, of one shape (MONAI's first refusal)."""
    yp = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    _admit_volumes(yp, "y_pred", where)
    yt = fn_array(a, q, _A_1, _Q_1, _Q_DTYPE + 1)
    _admit_volumes(yt, "y", where)
    var same = yp.rank() == yt.rank()
    if same:
        for k in range(yp.rank()):  # small-loop(rank <= 5)
            if yp.dims[k] != yt.dims[k]:
                same = False
    if not same:
        raise Error("ValueError: " + where + ": y_pred and y should have same shapes, got " + fn_shape_text(yp.dims)
                    + " and " + fn_shape_text(yt.dims) + ".")


def _spatial(shape: List[Int]) -> Int:
    var n = 1
    for k in range(2, len(shape)):  # small-loop(at most MI_MAX_RANK spatial axes)
        n *= shape[k]
    return n


def _first_channel(include_background: Bool, channels: Int, where: String) raises -> Int:
    """`_mi_first_channel`."""
    if include_background:
        return 0
    if channels < 2:
        raise Error("ValueError: " + where + ": include_background=False needs at least two channels, got "
                    + String(channels))
    return 1


def _padded(real: List[Int]) -> List[Int]:
    var y_out = List[Int](length=MI_MAX_RANK, fill=1)
    for r in range(len(real)):  # small-loop(rank <= MI_MAX_RANK)
        y_out[MI_MAX_RANK - len(real) + r] = real[r]
    return y_out^


def _out(mut fields: ImageFields, which: Int, var shape: List[Int]) raises -> Int:
    """Entry field `which` of the operation (`_fields`' order = the schema's outputs) of shape `shape`, where the call's
    answers live (`_run`'s `answer`)."""
    return fields.alloc(which, shape)


def _here(mut fields: ImageFields, which: Int, var shape: List[Int]) raises -> Int:
    """`_out` in host memory: a count, or the few numbers a registration's step algebra makes."""
    return fields.here(which, shape)


def _count_here(mut fields: ImageFields, count: Int) raises:
    """Output 1, an int64 number: how many the labels are."""
    _I64P(unsafe_from_address=_here(fields, 1, List[Int]()))[] = Int64(count)


def _fields(op: Int) -> FnResult:
    """The operation's entry fields, in its schema's output order, with Python's dtypes (module note)."""
    if op == _OP_LABEL:
        return FnResult([String("labels"), String("num")], [FN_I64, FN_I64])
    if op == _OP_NDI_LABEL:
        # lane w641 (T12): SciPy's (labeled int32, num_features)
        return FnResult([String("labeled"), String("num_features")], [FN_I32, FN_I64])
    if op == _OP_REGION_SIZES:
        return FnResult([String("out")], [FN_I64])
    if op == _OP_LARGEST or op == _OP_FILL_HOLES:
        return FnResult([String("out")], [FN_U8])
    if op == _OP_RIGID or op == _OP_AFFINE_REG:
        # task T17: metric_history only when return_history asks it (a field not allocated is absent)
        return FnResult([String("matrix"), String("offset"), String("metric_values"), String("metric_history")],
                        [FN_F32, FN_F32, FN_F32, FN_F32])
    return FnResult([String("out")], [FN_F32])


# ---------------------------------------------------------------------------------------------------- overlap metrics


def _dice_pair(a: FnIntPtr, q: FnIntPtr, where: String, include_background: Bool, mut yp: FnArray, mut yt: FnArray,
               mut c: Int, mut c0: Int) raises -> List[Int]:
    """compute_dice's two sides as MONAI reads them (monai/metrics/meandice.py DiceHelper): one batch and one volume; the classes
    are num_classes, or y_pred's channels (None); each side with one channel is a label map, whose words are class numbers, and
    any other a one-hot one, read at the classes' channels; of one class, the number 1 is counted, background or not.
    [c0, c): the classes counted. Answers the request's three words more (medimg/plan.mojo OW_MAPS)."""
    yp = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    _admit_volumes(yp, "y_pred", where)
    yt = fn_array(a, q, _A_1, _Q_1, _Q_DTYPE + 1)
    _admit_volumes(yt, "y", where)
    var same = yp.rank() == yt.rank()
    if same:
        for k in range(yp.rank()):  # small-loop(rank <= 5)
            if k != 1 and yp.dims[k] != yt.dims[k]:
                same = False
    if not same:
        raise Error("ValueError: " + where + ": y_pred and y should have same shapes, got " + fn_shape_text(yp.dims)
                    + " and " + fn_shape_text(yt.dims) + ".")
    var pred_c = yp.dims[1]
    var true_c = yt.dims[1]
    var classes = pred_c
    if q[unsafe_offset=_Q_CLASSES] != Int.MIN:
        classes = q[unsafe_offset=_Q_CLASSES]
        if classes < 1 or classes > _MOST_CLASSES:
            raise Error("ValueError: " + where + ": num_classes must be in [1, " + String(_MOST_CLASSES) + "], got "
                        + String(classes))
    c = max(classes, 2)
    c0 = 1 if classes == 1 or not include_background else 0
    if (pred_c != 1 and pred_c < c) or (true_c != 1 and true_c < c):
        raise Error("ValueError: " + where + ": class " + String(c - 1) + " needs a side of one channel, a label map, or of at least "
                    + String(c) + " one-hot channels, got " + fn_shape_text(yp.dims) + " and " + fn_shape_text(yt.dims) + ".")
    var maps = OM_RAW | (OM_PRED if pred_c == 1 else 0) | (OM_TRUE if true_c == 1 else 0)
    if classes == 1 and pred_c == 1 and true_c == 1:
        maps |= OM_ONE
    return [maps, pred_c, true_c]


def _overlap(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, where: String, include_background: Bool, finish: Int) raises:
    """`_mi_overlap`: the counts, and each volume's finish of them (medimg/finish.mojo MI_FIN_*) written by the same
    operation into output 0: (B, C') float32, or (B, C', 4) for the counts themselves."""
    var yp = FnArray(0, 0, List[Int]())
    var yt = FnArray(0, 0, List[Int]())
    var more = List[Int]()  # compute_dice's words (`_dice_pair`)
    var c = 0
    var c0 = 0
    if finish == MI_FIN_DICE or finish == MI_FIN_DICE_ALL:
        more = _dice_pair(a, q, where, include_background, yp, yt, c, c0)
    else:
        _pair(a, q, where, yp, yt)
        c = yp.dims[1]
        c0 = _first_channel(include_background, c, where)
    var b = yp.dims[0]
    var cs = c - c0
    var counts = List[Int64](length=max(OC_WORDS * b * cs, 1), fill=Int64(0))
    var ints = List[Int]()
    ints.append(b)
    ints.append(c)
    ints.append(c0)
    ints.append(_spatial(yp.dims))
    ints.append(finish)
    ints.extend(more^)
    var shape: List[Int] = [b, cs]
    if finish == MI_FIN_COUNTS:
        shape.append(OC_WORDS)
    var y = _out(fields, 0, shape^)
    var pf = image_arg32(yp)
    var tf = image_arg32(yt)
    _ = _run(fields, a, MI_OP_OVERLAP, [pf.address, tf.address, Int(counts.unsafe_ptr()), y], ints, List[Float64](),
             pf.bit(0) | tf.bit(1), 3)
    pf.keep()  # read through their addresses above
    tf.keep()
    _ = len(counts)


def _overlap_metric(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, op: Int) raises:
    """`_mi_overlap_metric` (compute_dice, compute_iou, compute_volume_similarity)."""
    var where = _where(_name(op))
    var include_background = q[unsafe_offset=_Q_INCLUDE_BG] != 0
    var ignore_empty = True
    if op != _OP_VOLSIM:
        ignore_empty = q[unsafe_offset=_Q_IGNORE_EMPTY] != 0
    var code = MI_FIN_VOLSIM
    if op == _OP_DICE:
        code = MI_FIN_DICE if ignore_empty else MI_FIN_DICE_ALL
    elif op == _OP_IOU:
        code = MI_FIN_IOU if ignore_empty else MI_FIN_IOU_ALL
    _overlap(fields, a, q, where, include_background, code)


def _confusion(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr) raises:
    """`_mi_confusion`: (B, C, 4) float32 [tp, fp, tn, fn], the operation's own finish (lane w912: was a loop here)."""
    _overlap(fields, a, q, _where("get_confusion_matrix"), q[unsafe_offset=_Q_INCLUDE_BG] != 0, MI_FIN_COUNTS)


def _metric_code(name_in: String, where: String) raises -> Int:
    """`_mi_metric_code` (MONAI `check_confusion_matrix_metric_name`): spaces become underscores, lower case, then
    the aliases."""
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


def _confusion_metric(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr) raises:
    """`_mi_confusion_metric`: the matrix's last axis [tp, fp, tn, fn]; the result has the other axes."""
    var where = _where("compute_confusion_matrix_metric")
    var code = _metric_code(fn_text(a[unsafe_offset=_A_TEXT], q[unsafe_offset=_Q_NTEXT]), where)
    var cm = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    var rank = cm.rank()
    if rank < 1 or cm.dims[rank - 1] != OC_WORDS:
        raise Error("ValueError: " + where + ": the size of the last dimension of confusion_matrix should be 4.")
    var out_shape = List[Int]()
    var rows = 1
    for k in range(rank - 1):  # small-loop(the matrix's rank)
        out_shape.append(cm.dims[k])
        rows *= cm.dims[k]
    var y = _out(fields, 0, out_shape^)
    if rows > 0:  # an empty table has no rows to rate (the table refuses a null address)
        var cf = image_arg32(cm)
        _ = _run(fields, a, MI_OP_RATES, [cf.address, y], [rows, code], List[Float64](), cf.bit(0), 1)
        cf.keep()  # read through its address above


# ---------------------------------------------------------------------------------------------------- surface metrics


def _spacing(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, rank: Int, where: String) raises -> List[Float64]:
    """`_mi_spacing`: None (1 on every axis), ONE number (positive, for every spatial axis), or a sequence of one
    per spatial axis; padded at the front to MI_MAX_RANK axes with 1. The union's form word says which: a sequence
    of one value for two spatial axes is refused as the door refuses it (audit P3-F4: the lane broadcast any
    one-element list)."""
    var y_out = List[Float64](length=MI_MAX_RANK, fill=1.0)
    var form = fn_word_int(q, _Q_SPACING_FORM)
    if form != _FORM_NUMBER and form != _FORM_SEQUENCE:
        return y_out^
    if form == _FORM_NUMBER:
        var x = f[unsafe_offset=_F_SPACING_ONE]
        if not (x > 0.0):
            raise Error("ValueError: " + where + ": spacing must be positive, got " + String(x))
        if x - x != 0.0:
            raise Error("ValueError: " + where + ": spacing must be finite, got " + String(x))
        for k in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            y_out[MI_MAX_RANK - rank + k] = x
        return y_out^
    var given = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA])
    if len(given) != rank:
        raise Error("ValueError: " + where + ": spacing must have one value per spatial axis (" + String(rank)
                    + "), got " + String(len(given)) + " (one spacing for every batch item is supported)")
    for k in range(rank):  # small-loop(rank <= MI_MAX_RANK)
        var x = given[k]
        if not (x > 0.0):
            raise Error("ValueError: " + where + ": spacing must be positive, got " + String(x))
        if x - x != 0.0:
            raise Error("ValueError: " + where + ": spacing must be finite, got " + String(x))
        y_out[MI_MAX_RANK - rank + k] = x
    return y_out^


def _surface(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, hausdorff: Bool) raises:
    """`_mi_surface` (compute_hausdorff_distance, compute_average_surface_distance)."""
    var where = _where(_name(_OP_HAUSDORFF if hausdorff else _OP_AVERAGE))
    var include_background = q[unsafe_offset=_Q_INCLUDE_BG] != 0
    var metric = NDI_EUCLIDEAN
    if q[unsafe_offset=_Q_DISTANCE] == 1:
        metric = NDI_CHESSBOARD
    elif q[unsafe_offset=_Q_DISTANCE] == 2:
        metric = NDI_TAXICAB
    var percentile = -1.0
    var directed = False
    var symmetric = False
    if hausdorff:
        # None by its absent-value flag (audit P3-F4: the lane read NaN as None, so percentile=NaN ran as the
        # maximum where the door refuses it, bindings/medimg_door.mojo:445-449)
        if fn_given(q, _Q_PERCENTILE_GIVEN):
            percentile = f[unsafe_offset=_F_PERCENTILE]
            if not (percentile >= 0.0 and percentile <= 100.0):
                raise Error("ValueError: " + where + ": percentile should be a value between 0 and 100, get "
                            + String(percentile) + ".")
        directed = q[unsafe_offset=_Q_DIRECTED] != 0
    else:
        symmetric = q[unsafe_offset=_Q_SYMMETRIC] != 0
    var yp = FnArray(0, 0, List[Int]())
    var yt = FnArray(0, 0, List[Int]())
    _pair(a, q, where, yp, yt)
    var rank = yp.rank() - 2
    var spacing = _spacing(a, q, f, rank, where)
    var b = yp.dims[0]
    var c = yp.dims[1]
    var c0 = _first_channel(include_background, c, where)
    var cs = c - c0
    var n = _spatial(yp.dims)
    if 2 * b * cs * n > _MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": the two sides hold " + String(2 * b * cs * n) + " voxels; at most "
                    + String(_MAX_ELEMENTS) + " are supported")
    var ints = List[Int]()
    ints.append(b)
    ints.append(c)
    ints.append(c0)
    ints.append(rank)
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        var j = k - (MI_MAX_RANK - rank)
        ints.append(yp.dims[2 + j] if j >= 0 else 1)
    ints.append(MI_KIND_HAUSDORFF if hausdorff else MI_KIND_AVERAGE)
    ints.append(1 if directed else 0)
    ints.append(1 if symmetric else 0)
    ints.append(metric)
    var floats = List[Float64]()
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK spacings)
        floats.append(spacing[k])
    floats.append(percentile)
    var y = _out(fields, 0, [b, cs])
    var pf = image_arg32(yp)
    var tf = image_arg32(yt)
    _ = _run(fields, a, MI_OP_SURFACE, [pf.address, tf.address, y], ints, floats, pf.bit(0) | tf.bit(1), 2)
    pf.keep()  # read through their addresses above
    tf.keep()


# ---------------------------------------------------------------------------------------------------- regions and morphology


@always_inline
def _code(o0: Int, o1: Int, o2: Int) -> Int:
    return (o0 + 1) * 9 + (o1 + 1) * 3 + (o2 + 1)


def _connectivity_offsets(rank: Int, connectivity: Int) -> List[Int]:
    """`_mi_connectivity_offsets`: every offset on the real axes with 1 to `connectivity` non-zero steps."""
    var y_out = List[Int]()
    for o0 in range(-1, 2):  # small-loop(three steps per axis)
        for o1 in range(-1, 2):  # small-loop(three steps per axis)
            for o2 in range(-1, 2):  # small-loop(three steps per axis)
                if (rank < 3 and o0 != 0) or (rank < 2 and o1 != 0):
                    continue
                var nz = (1 if o0 != 0 else 0) + (1 if o1 != 0 else 0) + (1 if o2 != 0 else 0)
                if nz >= 1 and nz <= connectivity:
                    y_out.append(_code(o0, o1, o2))
    return y_out^


def _connectivity(q: FnIntPtr, rank: Int, where: String) raises -> Int:
    """`_mi_connectivity` (None: the full neighbourhood, `rank`; None by its absent-value flag, audit P3-F4: the lane
    packed None as -2**63, so a caller giving that int got None's meaning where the door refuses it)."""
    if not fn_given(q, _Q_CONNECTIVITY_GIVEN):
        return rank
    var c = q[unsafe_offset=_Q_CONNECTIVITY]
    if c < 1 or c > rank:
        raise Error("ValueError: " + where + ": Connectivity for " + String(rank) + "D image should be in [1, ..., "
                    + String(rank) + "]. Got " + String(c) + ".")
    return c


def _structure_offsets(a: FnIntPtr, q: FnIntPtr, rank: Int, where: String) raises -> List[Int]:
    """`_mi_structure_offsets`: None the face cross; else an array of 3 per axis whose non-zero entries are the
    offsets about its centre."""
    var st = fn_array(a, q, _A_1, _Q_1, -1)
    if not st.given():
        var cross = _connectivity_offsets(rank, 1)
        cross.append(_code(0, 0, 0))
        return cross^
    _admit_image(st, "structure", where)
    if st.rank() != rank:
        raise Error("RuntimeError: " + where + ": structure and input must have same dimensionality")
    for k in range(rank):  # small-loop(rank <= MI_MAX_RANK)
        if st.dims[k] != 3:
            raise Error("ValueError: " + where + ": structure must have length 3 on every axis (a 3^ndim "
                        + "neighbourhood about its centre); got shape " + fn_shape_text(st.dims))
    var words = _F32P(unsafe_from_address=st.address)
    var y_out = List[Int]()
    var count = 1
    for _ in range(rank):  # small-loop(rank <= MI_MAX_RANK)
        count *= 3
    for k in range(count):  # small-loop(at most 27 structure entries)
        if words[unsafe_offset=k] == Float32(0):
            continue
        var o = List[Int](length=MI_MAX_RANK, fill=0)
        var rest = k
        var ax = MI_MAX_RANK - 1
        for _ in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            o[ax] = rest % 3 - 1
            rest = rest // 3
            ax -= 1
        y_out.append(_code(o[0], o[1], o[2]))
    return y_out^


def _region_words(shape: List[Int], offsets: List[Int]) -> List[Int]:
    """`_mi_region_words`: rank, the padded lengths, the offset count and codes."""
    var rank = len(shape)
    var ints = List[Int]()
    ints.append(rank)
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        var j = k - (MI_MAX_RANK - rank)
        ints.append(shape[j] if j >= 0 else 1)
    ints.append(len(offsets))
    for k in range(MI_MAX_OFFSETS):  # small-loop(MI_MAX_OFFSETS code words)
        ints.append(offsets[k] if k < len(offsets) else 13)
    return ints^


def _label(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_mi_label` (skimage.measure.label): int64 labels (field 0) and, with return_num, the count (field 1, rank 0
    int64: Python's (labels, num) tuple)."""
    var where = _where("label")
    var x = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    _admit_image(x, "label_image", where)
    var rank = x.rank()
    var background = f[unsafe_offset=_F_BACKGROUND]
    var connectivity = _connectivity(q, rank, where)
    var ints = _region_words(x.dims, _connectivity_offsets(rank, connectivity))
    ints.append(1)
    var y = _out(fields, 0, x.dims.copy())
    var xf = image_arg32(x)
    var count = _run(fields, a, MI_OP_LABEL, [xf.address, y], ints, [background], xf.bit(0), 1)
    xf.keep()  # read through its address above
    if q[unsafe_offset=_Q_RETURN_NUM] != 0:
        _count_here(fields, count)


#: scipy's documented condition on label's structure: without it two elements could join one way and not the other.
comptime _NOT_CENTROSYMMETRIC = "ValueError: mojolearn.ndimage.label: structure must be centrosymmetric (the same turned about its centre)"


def _ndi_label_any(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, mut x: FnArray, where: String) raises:
    """lane w753a: ndimage.label past the three dimensions the region kernels hold (image/ndi_label.mojo)."""
    _admit_count(x, "input", where)
    var rank = x.rank()
    var st = fn_array(a, q, _A_1, _Q_1, -1)
    var kept = ndi_cross(rank, 1)
    if st.given():
        if st.rank() != rank:
            raise Error("RuntimeError: structure and input must have equal rank")
        for k in range(rank):  # small-loop(at most 8 axes)
            if st.dims[k] != 3:
                raise Error("ValueError: structure dimensions must be equal to 3")
        kept = ndi_kept(st)
        for k in range(len(kept)):  # driver-loop: over a structure's elements (a parameter, not data)
            if kept[k] != kept[len(kept) - 1 - k]:
                raise Error(_NOT_CENTROSYMMETRIC)
    var y = _out(fields, 0, x.dims.copy())
    var xf = image_arg32(x)
    var count = _run(fields, a, MI_OP_LABEL_ANY, [xf.address, y], ndi_label_words(x.dims, kept), List[Float64](), xf.bit(0), 1)
    xf.keep()  # read through its address above
    _count_here(fields, count)


def _ndi_label(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr) raises:
    """lane w641 (T12 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): SciPy's ndimage.label(input, structure=None,
    output=None) -> (labeled, num_features) (scipy/ndimage/_measurements.py:43) on medimg.label's body (MI_OP_LABEL).
    SciPy labels the connected NON-ZERO voxels as features (any two non-zero neighbours join, whatever their values),
    where scikit-image's label joins equal values only: the operation's word MI_LABEL_FEATURES (lane w912: this entry made
    the non-zero mask and narrowed the labels itself, two passes on the host for either column). The neighbourhood is the
    structure's non-zero offsets about its centre (None: the face cross, SciPy's generate_binary_structure(rank, 1)).
    labeled is int32, SciPy's default output dtype."""
    var where = String("mojolearn.ndimage.label")
    var x = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    if x.rank() > MI_MAX_RANK:
        _ndi_label_any(fields, a, q, x, where)
        return
    _admit_image(x, "input", where)
    var rank = x.rank()
    var offsets = _structure_offsets(a, q, rank, where)
    for k in range(len(offsets)):  # small-loop(at most 27 offsets): an offset's code and its opposite's make 26
        if (MI_MAX_OFFSETS - 1 - offsets[k]) not in offsets:
            raise Error(_NOT_CENTROSYMMETRIC)
    var centre = _code(0, 0, 0)
    var around = List[Int]()
    for k in range(len(offsets)):  # small-loop(at most 27 offsets)
        if offsets[k] != centre:
            around.append(offsets[k])
    var ints = _region_words(x.dims, around)
    ints.append(MI_LABEL_FEATURES)
    var y = _out(fields, 0, x.dims.copy())
    var xf = image_arg32(x)
    var count = _run(fields, a, MI_OP_LABEL, [xf.address, y], ints, [0.0], xf.bit(0), 1)
    xf.keep()  # read through its address above
    _count_here(fields, count)


def _region_sizes(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr) raises:
    """`_mi_region_sizes`: the voxel count of every label 0 .. max, int64."""
    var where = _where("region_sizes")
    var x = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    _admit_image(x, "label_image", where)
    var n = x.count()
    var xf = image_arg32(x)
    var top = _run(fields, a, MI_OP_LABEL_MAX, [xf.address], [n], List[Float64](), xf.bit(0))
    var y = _out(fields, 0, [top + 1])
    _ = _run(fields, a, MI_OP_BINCOUNT, [xf.address, y], [n, top + 1], List[Float64](), xf.bit(0), 1)
    xf.keep()  # read through its address above


def _mask_run(mut fields: ImageFields, a: FnIntPtr, op: Int, mut x: FnArray, ints: List[Int]) raises:
    """A mask operation: the kernel writes its uint8 0 / 1 bytes straight into the uint8 field 0, the door's '<u1'
    output (audit P3-F4: the lane held the bytes and widened them to int32 in a second pass)."""
    var y = _out(fields, 0, x.dims.copy())
    var xf = image_arg32(x)
    _ = _run(fields, a, op, [xf.address, y], ints, List[Float64](), xf.bit(0), 1)
    xf.keep()  # read through its address above


def _largest(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr) raises:
    """`_mi_largest` (MONAI get_largest_connected_component_mask)."""
    var where = _where("get_largest_connected_component_mask")
    var x = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    _admit_image(x, "img", where)
    var rank = x.rank()
    var connectivity = _connectivity(q, rank, where)
    var picks = q[unsafe_offset=_Q_NUM_COMPONENTS]
    if picks < 1:
        raise Error("ValueError: " + where + ": num_components must be at least 1, got " + String(picks))
    var ints = _region_words(x.dims, _connectivity_offsets(rank, connectivity))
    ints.append(picks)
    _mask_run(fields, a, MI_OP_LARGEST, x, ints)


def _whole(value: Float64) raises -> Int:
    if Float64(Int(value)) != value:
        raise Error("TypeError: 'float' object cannot be interpreted as an integer")
    return Int(value)


def _fill_holes_any(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut x: FnArray,
                    where: String) raises -> Bool:
    """lane w753a: binary_fill_holes where the region kernels do not hold the call (more than three dimensions, a
    structure of another length than 3, an origin, some of the axes): image/ndi_binary.mojo `ndi_fill_program`. False
    when they do, decided once per call."""
    var rank = x.rank()
    var form = fn_word_int(q, _Q_AXES_FORM)
    var axes = List[Int]()
    if form == _FORM_NUMBER:
        axes.append(q[unsafe_offset=_Q_AXES_ONE])
    elif form == _FORM_SEQUENCE:
        var given = fn_numbers(a[unsafe_offset=_A_LB], q[unsafe_offset=_Q_NB])
        for k in range(len(given)):  # small-loop(the axes given)
            axes.append(_whole(given[k]))
    else:
        for k in range(rank):  # small-loop(the array's axes)
            axes.append(k)
    axes = ndi_axes(axes, rank)
    var origins = List[Int](length=len(axes), fill=0)
    if fn_word_int(q, _Q_ORIGIN_FORM) == _FORM_NUMBER:
        origins = List[Int](length=len(axes), fill=_whole(f[unsafe_offset=_F_VALUE_ONE]))
    else:
        var given = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA])
        if len(given) != len(axes):
            raise Error("RuntimeError: sequence argument must have length equal to input rank")
        for k in range(len(given)):  # small-loop(one origin per axis)
            origins[k] = _whole(given[k])
    var st = fn_array(a, q, _A_1, _Q_1, -1)
    var held = rank <= MI_MAX_RANK and len(axes) == rank
    for k in range(len(axes)):  # small-loop(the axes)
        if origins[k] != 0 or axes[k] != k:
            held = False
    for k in range(st.rank()):  # small-loop(the structure's axes)
        if st.dims[k] != 3:
            held = False
    if held:
        return False
    _admit_count(x, "input", where)
    var e = ndi_structure(st, axes, origins^, rank)
    _mask_run(fields, a, MI_OP_FILL_ANY, x, ndi_fill_words(x.dims, e))
    return True


def _fill_holes(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_mi_fill_holes` (scipy.ndimage.binary_fill_holes)."""
    var where = _where("binary_fill_holes")
    var x = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    if _fill_holes_any(fields, a, q, f, x, where):
        return
    _admit_image(x, "input", where)
    var rank = x.rank()
    var offsets = _structure_offsets(a, q, rank, where)
    var ints = _region_words(x.dims, offsets)
    _mask_run(fields, a, MI_OP_FILL_HOLES, x, ints)


# ---------------------------------------------------------------------------------------------------- registration


def _register(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, rigid: Bool) raises:
    """`_mi_register`: sized outputs 0 matrix (rank, rank), 1 offset (rank,), 2 metric_values (levels,)."""
    var where = _where(_name(_OP_RIGID if rigid else _OP_AFFINE_REG))
    var fx = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    _admit_image(fx, "fixed", where)
    var mv = fn_array(a, q, _A_1, _Q_1, _Q_DTYPE + 1)
    _admit_image(mv, "moving", where)
    var rank = fx.rank()
    if mv.rank() != rank:
        raise Error("ValueError: " + where + ": fixed and moving must have the same number of dimensions")
    var metric = MI_METRIC_CORRELATION if q[unsafe_offset=_Q_METRIC] == 1 else MI_METRIC_MEAN_SQUARES
    var lr = f[unsafe_offset=_F_LR]
    if not (lr > 0.0):
        raise Error("ValueError: " + where + ": learning_rate must be positive")
    var iterations = q[unsafe_offset=_Q_N_ITER]
    if iterations < 0:
        raise Error("ValueError: " + where + ": number_of_iterations must be non-negative")
    # the reader packs every param, a default too (core/member_schema.mojo `schema_words_staged_on`), so an empty
    # list here is one the caller gave: refused below as the door refuses () (audit P3-F4: the lane put the
    # defaults (4, 2, 1) / (2.0, 1.0, 0.0) in its place)
    var shrinks = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA])
    var sigmas = fn_numbers(a[unsafe_offset=_A_LB], q[unsafe_offset=_Q_NB])
    var levels = len(shrinks)
    if levels < 1 or levels > MI_MAX_LEVELS:
        raise Error("ValueError: " + where + ": shrink_factors must hold 1 to " + String(MI_MAX_LEVELS) + " levels")
    if len(sigmas) != levels:
        raise Error("ValueError: " + where + ": smoothing_sigmas must have one value per level of shrink_factors")
    var ints = List[Int]()
    ints.append(rank)
    var fp = _padded(fx.dims)
    var mp = _padded(mv.dims)
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(fp[k])
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(mp[k])
    ints.append(MI_TRANSFORM_RIGID if rigid else MI_TRANSFORM_AFFINE)
    ints.append(metric)
    ints.append(levels)
    ints.append(iterations)
    var floats = List[Float64]()
    floats.append(lr)
    for l in range(MI_MAX_LEVELS):  # small-loop(MI_MAX_LEVELS words)
        if l < levels:
            var s = Int(shrinks[l])
            if s < 1:
                raise Error("ValueError: " + where + ": every shrink factor must be at least 1")
            ints.append(s)
            var g = sigmas[l]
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
    # task T17: return_history=True asks every step's metric (SimpleITK's per-iteration GetMetricValue): the entry
    # field metric_history (levels x number_of_iterations float32) is allocated and handed to the operation, which
    # writes the value each step computes; not asked, the field is absent and the operation writes nothing
    var history = 0
    if q[unsafe_offset=_Q_RETURN_HISTORY] != 0:
        history = _here(fields, 3, [levels, iterations])
    var ff = image_arg32(fx)
    var mf = image_arg32(mv)
    var reg_addresses = List[Int](length=RA_LEN, fill=0)  # medimg/plan.mojo RA_*: the count check's own slots
    reg_addresses[RA_FIXED] = ff.address
    reg_addresses[RA_MOVING] = mf.address
    reg_addresses[RA_INIT] = Int(init.unsafe_ptr())
    reg_addresses[RA_RESULT] = Int(result.unsafe_ptr())
    reg_addresses[RA_VALUES] = Int(values.unsafe_ptr())
    reg_addresses[RA_HISTORY] = history if iterations > 0 else 0
    _ = _run(fields, a, MI_OP_REGISTER, reg_addresses^, ints, floats, ff.bit(RA_FIXED) | mf.bit(RA_MOVING))
    ff.keep()  # read through their addresses above
    mf.keep()
    _ = len(init)  # read through its address above
    var matrix = _F32P(unsafe_from_address=_here(fields, 0, [rank, rank]))
    var offset = _F32P(unsafe_from_address=_here(fields, 1, [rank]))
    var metric_values = _F32P(unsafe_from_address=_here(fields, 2, [levels]))
    for k in range(rank * rank):  # small-loop(rank^2 words)
        matrix[unsafe_offset=k] = result[k]
    for i in range(rank):  # small-loop(rank words)
        offset[unsafe_offset=i] = result[rank * rank + i]
    for l in range(levels):  # small-loop(one word per level)
        metric_values[unsafe_offset=l] = values[l]


def _demons(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr) raises:
    """`_mi_demons`: the field (ndim, *fixed.shape), sized output 0."""
    var where = _where("demons_registration")
    var fx = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    _admit_image(fx, "fixed", where)
    var mv = fn_array(a, q, _A_1, _Q_1, _Q_DTYPE + 1)
    _admit_image(mv, "moving", where)
    var rank = fx.rank()
    var same = mv.rank() == rank
    if same:
        for k in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            if mv.dims[k] != fx.dims[k]:
                same = False
    if not same:
        raise Error("ValueError: " + where + ": fixed and moving must have the same shape")
    var iterations = q[unsafe_offset=_Q_N_ITER]
    if iterations < 0:
        raise Error("ValueError: " + where + ": number_of_iterations must be non-negative")
    var sds = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA])
    if len(sds) == 0:
        # the reader packs the default 1.0 itself, so an empty list is the caller's: the door indexes its item 0
        # (bindings/medimg_door.mojo:889-890) and has no words for it; refused here, never read as the default
        # (audit P3-F4)
        raise Error("ValueError: " + where + ": standard_deviations must hold one value for every axis, got none")
    if len(sds) > rank:
        sds.shrink(rank)  # (values past the image's axes are not read, as SimpleITK's: its own default holds three)
    if len(sds) != 1 and len(sds) != rank:
        raise Error("ValueError: " + where + ": standard_deviations must be one value for every axis or one an axis ("
                    + String(rank) + "), got " + String(len(sds)))
    for k in range(len(sds)):  # small-loop(one value, or one an axis)
        if not (sds[k] >= 0.0):
            raise Error("ValueError: " + where + ": standard_deviations must be non-negative")
    var out_shape = List[Int]()
    out_shape.append(rank)
    for k in range(rank):  # small-loop(rank <= MI_MAX_RANK)
        out_shape.append(fx.dims[k])
    var init = fn_array(a, q, _A_2, _Q_2, _Q_DTYPE + 2)
    var has_init = init.given()
    if has_init:
        _admit_field(init, "initial_displacement_field", where)
        if init.rank() != rank + 1:
            raise Error("ValueError: " + where + ": initial_displacement_field must have shape (ndim, *fixed.shape)")
        for k in range(rank + 1):  # small-loop(rank + 1 lengths)
            if init.dims[k] != out_shape[k]:
                raise Error("ValueError: " + where + ": initial_displacement_field must have shape (ndim, "
                            + "*fixed.shape)")
    var ints = List[Int]()
    ints.append(rank)
    var dp = _padded(fx.dims)
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(dp[k])
    ints.append(iterations)
    ints.append(1 if has_init else 0)
    var y = _out(fields, 0, out_shape^)
    var ff = image_arg32(fx)
    var mf = image_arg32(mv)
    var nf = image_arg32(init)
    # (no initial field: the fixed image's address stands in its slot, which the operation's has_initial 0 leaves unread)
    _ = _run(fields, a, MI_OP_DEMONS, [ff.address, mf.address, nf.address if has_init else ff.address, y], ints, sds,
             ff.bit(0) | mf.bit(1) | nf.bit(2), 3)
    ff.keep()  # read through their addresses above
    mf.keep()
    nf.keep()


def _refuse_last_row(m: FnArray, x: FnArray, rank: Int) raises:
    """SciPy's words for a homogeneous matrix whose last row is not 0, .., 0, 1."""
    var last = String("[")
    for _ in range(rank):  # small-loop(rank <= MI_MAX_RANK)
        last += "0, "
    raise Error("ValueError: Expected homogeneous transformation matrix with shape " + fn_shape_text(m.dims)
                + " for image shape " + fn_shape_text(x.dims) + ", but bottom row was not equal to " + last + "1]")


def _affine_transform(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_mi_affine_transform` (scipy.ndimage.affine_transform)."""
    var where = _where("affine_transform")
    var x = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    var wide = x.dtype == FN_F64  # (the caller's dtype: `_Q_DTYPE`; the call lends float32 words whatever it is)
    if not on_device(x.dtype):
        x.dtype = FN_F32
    _admit_image(x, "input", where)
    var rank = x.rank()
    var order = q[unsafe_offset=_Q_ORDER]
    if order < 0 or order > 5:
        raise Error("RuntimeError: " + where + ": spline order not supported")
    var mode = q[unsafe_offset=_Q_MODE]
    var cval = f[unsafe_offset=_F_CVAL]
    var prefilter = q[unsafe_offset=_Q_PREFILTER] != 0
    var m = fn_array(a, q, _A_1, _Q_1, -1)
    _admit_image(m, "matrix", where)
    var there = on_device(q[unsafe_offset=_Q_DTYPE + 1])  # (the matrix lies on the device: medimg/affine_lent.mojo)
    var mw = _F32P(unsafe_from_address=m.address)
    var words = List[Float32](length=rank * rank + rank, fill=Float32(0))
    var form = AFFINE_DIAGONAL
    if m.rank() == 1 and m.dims[0] == rank:
        if not there:
            for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
                words[i * rank + i] = mw[unsafe_offset=i]
    elif m.rank() == 2 and m.dims[0] == rank and m.dims[1] == rank:
        form = AFFINE_SQUARE
        if not there:
            for k in range(rank * rank):  # small-loop(rank^2 words)
                words[k] = mw[unsafe_offset=k]
    elif m.rank() == 2 and (m.dims[0] == rank or m.dims[0] == rank + 1) and m.dims[1] == rank + 1:
        form = AFFINE_WITH_OFFSET if m.dims[0] == rank else AFFINE_HOMOGENEOUS
        if not there:
            if form == AFFINE_HOMOGENEOUS:
                var whole = mw[unsafe_offset=rank * (rank + 1) + rank] == Float32(1)
                for j in range(rank):  # small-loop(rank <= MI_MAX_RANK)
                    if mw[unsafe_offset=rank * (rank + 1) + j] != Float32(0):
                        whole = False
                if not whole:
                    _refuse_last_row(m, x, rank)
            for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
                for j in range(rank):  # small-loop(rank <= MI_MAX_RANK)
                    words[i * rank + j] = mw[unsafe_offset=i * (rank + 1) + j]
                words[rank * rank + i] = mw[unsafe_offset=i * (rank + 1) + rank]
    else:
        raise Error("RuntimeError: " + where + ": invalid shape for the matrix (ndim,), (ndim, ndim), (ndim, "
                    + "ndim + 1) or (ndim + 1, ndim + 1)")
    if form < AFFINE_WITH_OFFSET:
        # offset: ONE number for every axis, or a sequence (a list, tuple or 1-D array) of one per axis: the union's
        # form word decides (audit P3-F4: the lane broadcast any one-element list, which the door refuses for
        # rank > 1, bindings/medimg_door.mojo:990-1000)
        var given_as = fn_word_int(q, _Q_OFFSET_FORM)
        var off = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA]) if given_as == _FORM_SEQUENCE else List[Float64]()
        if given_as != _FORM_SEQUENCE:
            var one = f[unsafe_offset=_F_VALUE_ONE] if given_as == _FORM_NUMBER else 0.0
            for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
                words[rank * rank + i] = Float32(one)
        elif len(off) == rank:
            for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
                words[rank * rank + i] = Float32(off[i])
        else:
            raise Error("RuntimeError: " + where + ": offset must have one value per axis")
    var out_real = x.dims.copy()
    if a[unsafe_offset=_A_LB] != 0:
        var shp = fn_numbers(a[unsafe_offset=_A_LB], q[unsafe_offset=_Q_NB])
        if len(shp) != rank:
            raise Error("RuntimeError: " + where + ": output_shape must have one length per axis")
        for k in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            out_real[k] = Int(shp[k])
            if out_real[k] < 1:
                raise Error("ValueError: " + where + ": every output length must be positive")
    elif a[unsafe_offset=_A_OUTPUT] != 0:  # SciPy: an output array gives the shape when output_shape does not
        var given = fn_array(a, q, _A_OUTPUT, _Q_OUTPUT, _Q_OUTPUT + 9)
        if given.rank() != rank or given.count() < 1:
            raise Error("RuntimeError: output shape not correct")
        out_real = given.dims.copy()
    var ints = List[Int]()
    ints.append(rank)
    var ip = _padded(x.dims)
    var op = _padded(out_real)
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(ip[k])
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(op[k])
    ints.append(order)
    ints.append(mode)
    ints.append(1 if prefilter else 0)
    if wide:
        fields.kept.there = False  # (a float64 answer is widened on the host, below)
    var y = _out(fields, 0, out_real^)
    var xf = image_arg32(x)
    if there:
        var offset = List[Float32](length=MI_MAX_RANK, fill=Float32(0))
        for i in range(rank):  # small-loop(rank <= MI_MAX_RANK)
            offset[i] = words[rank * rank + i]
        var whole = True
        var made = affine_words_lent(m.address, rank, form, offset, whole)
        if not whole:
            _refuse_last_row(m, x, rank)
        _ = _run(fields, a, MI_OP_AFFINE, [xf.address, Int(made.unsafe_ptr()), y], ints, [cval], xf.bit(0) | 2, 2)
        _ = made^  # read through its address above
    else:
        _ = _run(fields, a, MI_OP_AFFINE, [xf.address, Int(words.unsafe_ptr()), y], ints, [cval], xf.bit(0), 2)
    xf.keep()  # read through its address above
    _ = len(words)  # read through its address above
    if wide:
        # lane w641 (T12): SciPy answers in the input's float dtype: a float64 input's float32 result widened once
        fields.fields.widen(0)


def _warp(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_mi_warp`."""
    var where = _where("warp")
    var x = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    _admit_image(x, "image", where)
    var rank = x.rank()
    var fld = fn_array(a, q, _A_1, _Q_1, _Q_DTYPE + 1)
    _admit_field(fld, "displacement_field", where)
    if fld.dims[0] != rank:
        raise Error("ValueError: " + where + ": displacement_field must have one plane per axis of image ("
                    + String(rank) + "), got " + String(fld.dims[0]))
    var order = q[unsafe_offset=_Q_ORDER]
    if order < 0 or order > 5:
        raise Error("RuntimeError: " + where + ": spline order not supported")
    var mode = q[unsafe_offset=_Q_MODE]
    var cval = f[unsafe_offset=_F_CVAL]
    var prefilter = q[unsafe_offset=_Q_PREFILTER] != 0
    var grid = List[Int]()
    for k in range(1, fld.rank()):  # small-loop(rank <= MI_MAX_RANK)
        grid.append(fld.dims[k])
    var ints = List[Int]()
    ints.append(rank)
    var ip = _padded(x.dims)
    var gp = _padded(grid)
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(ip[k])
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(gp[k])
    ints.append(order)
    ints.append(mode)
    ints.append(1 if prefilter else 0)
    var y = _out(fields, 0, grid^)
    var xf = image_arg32(x)
    var df = image_arg32(fld)
    _ = _run(fields, a, MI_OP_WARP, [xf.address, df.address, y], ints, [cval], xf.bit(0) | df.bit(1), 2)
    xf.keep()  # read through their addresses above
    df.keep()


def _compose(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr) raises:
    """`_mi_compose`."""
    var where = _where("compose_displacement_fields")
    var a1 = fn_array(a, q, _A_0, _Q_0, _Q_DTYPE)
    _admit_field(a1, "first", where)
    var a2 = fn_array(a, q, _A_1, _Q_1, _Q_DTYPE + 1)
    _admit_field(a2, "second", where)
    var same = a1.rank() == a2.rank()
    if same:
        for k in range(a1.rank()):  # small-loop(rank + 1 lengths)
            if a1.dims[k] != a2.dims[k]:
                same = False
    if not same:
        raise Error("ValueError: " + where + ": first and second must have the same shape")
    var rank = a1.dims[0]
    var grid = List[Int]()
    for k in range(1, a1.rank()):  # small-loop(rank <= MI_MAX_RANK)
        grid.append(a1.dims[k])
    var ints = List[Int]()
    ints.append(rank)
    var gp = _padded(grid)
    for k in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK padded lengths)
        ints.append(gp[k])
    var y = _out(fields, 0, a1.dims.copy())
    var f1 = image_arg32(a1)
    var f2 = image_arg32(a2)
    _ = _run(fields, a, MI_OP_COMPOSE, [f1.address, f2.address, y], ints, List[Float64](), f1.bit(0) | f2.bit(1), 2)
    f1.keep()  # read through their addresses above
    f2.keep()


def medimg_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The medimg functions' typed entry (module note)."""
    try:
        if (na != MEDIMG_FN_ADDRESSES or np != MEDIMG_FN_INTS or nf != MEDIMG_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: medimg function entry: the request layout differs")
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        var a = FnIntPtr(unsafe_from_address=aa)
        # lane w912: a call given an array on the device answers there, unless the caller gave `output`
        var fields = ImageFields(_fields(operation), (on_device(q[unsafe_offset=_Q_DTYPE]) or on_device(q[unsafe_offset=_Q_DTYPE + 1])
                                                      or on_device(q[unsafe_offset=_Q_DTYPE + 2])) and a[unsafe_offset=_A_OUTPUT] == 0)
        if operation == _OP_DICE or operation == _OP_IOU or operation == _OP_VOLSIM:
            _overlap_metric(fields, a, q, operation)
        elif operation == _OP_CONFUSION:
            _confusion(fields, a, q)
        elif operation == _OP_CONFUSION_METRIC:
            _confusion_metric(fields, a, q)
        elif operation == _OP_HAUSDORFF or operation == _OP_AVERAGE:
            _surface(fields, a, q, f, operation == _OP_HAUSDORFF)
        elif operation == _OP_LABEL:
            _label(fields, a, q, f)
        elif operation == _OP_REGION_SIZES:
            _region_sizes(fields, a, q)
        elif operation == _OP_LARGEST:
            _largest(fields, a, q)
        elif operation == _OP_FILL_HOLES:
            _fill_holes(fields, a, q, f)
        elif operation == _OP_RIGID or operation == _OP_AFFINE_REG:
            _register(fields, a, q, f, operation == _OP_RIGID)
        elif operation == _OP_DEMONS:
            _demons(fields, a, q)
        elif operation == _OP_AFFINE_TRANSFORM:
            _affine_transform(fields, a, q, f)
        elif operation == _OP_WARP:
            _warp(fields, a, q, f)
        elif operation == _OP_COMPOSE:
            _compose(fields, a, q)
        elif operation == _OP_NDI_LABEL:
            _ndi_label(fields, a, q)
        else:
            raise Error("RuntimeError: unknown medimg function " + String(operation))
        if a[unsafe_offset=_A_OUTPUT] != 0:
            ndi_land(fields.fields.fields, "labeled" if operation == _OP_NDI_LABEL else "out",
                     fn_array(a, q, _A_OUTPUT, _Q_OUTPUT, _Q_OUTPUT + 9), "RuntimeError: output shape not correct")
        # THE RESULT WORD: the RESULT of the fields this call allocated (entry_result)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
