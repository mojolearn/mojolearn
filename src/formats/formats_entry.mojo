# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MEDICAL IMAGE FILES' TYPED ENTRY (lane core-formats, 2026-12-07; Andrew: everything behind the C interface;
docs/plans/NOT_IN_CORE_2026-12-07.md row 39): the functions of the old `mojolearn.adapters.medimage`
(bindings/mojolearn/adapters/medimage.py), which read and wrote files through nibabel and pydicom and built the one-hot
masks with an ops.Session, as ONE core body every language reaches through the generic C function call
(core/schema/functions/medimage.json; route row core/function_rows_medimage.mojo):

  0 read_image  1 read_mask  2 one_hot  3 read_pairs  4 write_nifti  5 write_dicom  6 write_mask

predict_labels is the model's own method (Sequential.predict_labels, sequence/sequential_member.mojo): Python's
function was one call of it.

THE REQUEST (descriptor; borrowed until return):
  addresses (MEDIMAGE_FN_ADDRESSES 6): 0 labels (one_hot, write_*: the array as given, its dtype word int 9), 1 the
    first text (source | images | path | directory | destination: a TEXT, or a TEXTS list joined by chr(31)), 2 the
    second text (read_pairs' masks), 3 dtype's text (write_nifti, write_mask), 4 series_description's text, 5 like
    (write_*: the uint8 `geometry` field of the MedicalImage a read answered)
  ints (MEDIMAGE_FN_INTS 21): 0 labels' rank, 1 .. 8 its extents, 9 its dtype (MEMBER code), 10 slice_axis, 11
    classes, 12 like's byte count, 13 / 14 the first text's byte length and item count (0: one str, else a list of
    that many items), 15 / 16 the second text's, 17 dtype's byte length, 18 series_description's, 19 dtype given
    (write_mask: none_flag_word), 20 series_description given
  floats: none.
A source given as a list is a DICOM series (Python's `_is_dicom`); in read_pairs a list item that is itself a list of
DICOM files is those files joined by chr(30) (the C form of Python's nested list).
THE RESULT WORD: the RESULT this entry mints (core/fn_entry_kit.mojo FnResult): a read's fields are MedicalImage's
(array, affine, spacing, orientation, slice_axis (-1: None), format, header (a NIfTI file's header bytes), files (the
DICOM files in array order: what Python kept as `datasets`), dtype (the numpy name of the array's dtype as Python
returned it), `geometry` (below)); one_hot's `out`; read_pairs' `X` and `masks`; write_nifti's `path`, write_dicom's
`files`, write_mask's `written`.
THE LIKE FIELD: what a writer needs of the image it writes beside, in ONE uint8 field of the read's answer, so every
language gives the image back as a value it already holds (Python: the MedicalImage itself, read at its `geometry`
field, as woe_transform reads woe_binning's `_binning`; every other language: that output's array). The RESULT is
never held across calls and no handle is in any signature (was: `like` the RESULT handle of the read, which every
adapter had freed by the time the caller held the image, so no write could be made). Layout, little-endian words
(`_like_bytes`, read back by `_Like`): 8 bytes "MLLIKE1" and a NUL; six int64 counts (order, voxel_shape, spacing,
header bytes, format bytes, files bytes); order and voxel_shape as int64 (Python's private `_order`,
`_voxel_shape`); the 16 affine and the spacing float64 words; the format's bytes; the header's bytes; the files,
each NUL-ended.

ONE_HOT: labels lent on the device are taken there (lane w923; formats/one_hot_device.mojo). Labels in host memory: Python made the masks on the Session's device (eye(classes) taken by the labels, then permuted)
and copied them back; the result is a host array of exact 0.0 / 1.0 words on every column, so the core writes it
where it is returned, split across the host's workers, with no upload or download, and a GPU library's call says so in a
notice (core/host_ran.mojo). The refusal of a label outside [0, classes) is the Session take's own (autograd/embedding_ops.mojo
`embedding_refuse_ids`: the first position).

CARE: once per call: the texts read once, each file read and parsed once (DICOM files in parallel), the voxels
written once straight into the RESULT's field (no intermediate copy but read_pairs' labels, which Python also
concatenated before its one-hot); every element loop is split across the host's workers. State: none."""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import (
    FnArray, fn_array, fn_text, FnResult, FnIntPtr, FN_F32, FN_F64, FN_I32, FN_I64, FN_U8, FN_U32, FN_TEXT,
    field_text, field_i64, field_vector, field_matrix, field_bytes,
)
from core.device_lent import lent_home, on_device_array  # lane w923
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.lent_call import LentCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from formats.one_hot_device import one_hot_device
from core.result_array import result_ran_on_cpu
from core.result_store import ResultArray
from core.tensor_view import shape_text
from core.member_schema_text import schema_repr_text
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from formats.formats_io import (
    MiVolume, MI_OUT_F32, MI_OUT_F64, MI_OUT_I64, mi_is_dir, mi_ends_with, mi_i64, mi_f64, mi_put_u64, mi_put_f64,
    mi_text_bytes,
)
from formats.formats_nifti import NiftiFile, nifti_volume, nifti_fill
from formats.formats_load import mi_open_volume
from formats.formats_write import mi_write_labels
from formats.formats_dicom import DicomSeries, dicom_files, dicom_series, dicom_volume, dicom_fill, dicom_write

comptime MEDIMAGE_FN_ABI = "mojolearn.medimage.functions.v1"
comptime MEDIMAGE_FN_OPERATION_COUNT = 7
comptime MEDIMAGE_FN_OPERATIONS = "0 read_image -;1 read_mask -;2 one_hot -;3 read_pairs -;4 write_nifti -;5 write_dicom -;6 write_mask -"
comptime MEDIMAGE_FN_ADDRESSES = 6
comptime MEDIMAGE_FN_INTS = 21
comptime MEDIMAGE_FN_FLOATS = 0

comptime _OP_READ_IMAGE = 0
comptime _OP_READ_MASK = 1
comptime _OP_ONE_HOT = 2
comptime _OP_READ_PAIRS = 3
comptime _OP_WRITE_NIFTI = 4
comptime _OP_WRITE_DICOM = 5
comptime _OP_WRITE_MASK = 6

comptime _A_LABELS = 0
comptime _A_TEXT1 = 1
comptime _A_TEXT2 = 2
comptime _A_DTYPE = 3
comptime _A_DESCRIPTION = 4
comptime _A_LIKE = 5
comptime _Q_RANK = 0
comptime _Q_DTYPE = 9
comptime _Q_SLICE_AXIS = 10
comptime _Q_CLASSES = 11
comptime _Q_LIKE_BYTES = 12
comptime _Q_TEXT1_LEN = 13
comptime _Q_TEXT1_COUNT = 14
comptime _Q_TEXT2_LEN = 15
comptime _Q_TEXT2_COUNT = 16
comptime _Q_DTYPE_LEN = 17
comptime _Q_DESCRIPTION_LEN = 18
comptime _Q_DTYPE_GIVEN = 19
comptime _Q_DESCRIPTION_GIVEN = 20

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]

#: the `geometry` field's first bytes ("MLLIKE1" and a NUL) and its head (those 8 bytes and the six int64 counts)
comptime _LIKE_MAGIC = "MLLIKE1"
comptime _LIKE_HEAD = 56


def _read_result() -> FnResult:
    """A read's RESULT fields, in the schema's order (core/schema/functions/medimage.json)."""
    var names: List[String] = [String("array"), String("affine"), String("spacing"), String("orientation"),
                               String("slice_axis"), String("format"), String("header"), String("files"),
                               String("dtype"), String("geometry")]
    var dtypes: List[Int] = [FN_F32, FN_F64, FN_F64, FN_TEXT, FN_I64, FN_TEXT, FN_U8, FN_TEXT, FN_TEXT, FN_U8]
    return FnResult(names^, dtypes^)


def _one(name: String, dtype: Int) -> FnResult:
    var names: List[String] = [name.copy()]
    var dtypes: List[Int] = [dtype]
    return FnResult(names^, dtypes^)


def _put(mut r: FnResult, which: Int, var field: ResultArray):
    """A whole field built by the kit's one-field helpers, under the schema's name `which`."""
    field.name = r.names[which].copy()
    r.fields.append(field^)
    r.taken[which] = True


def _f64_bytes(values: List[Float64]) -> List[UInt8]:
    var data = field_bytes(len(values), FN_F64)
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(values)):  # small-loop(a few geometry values)
        p[unsafe_offset=k] = values[k]
    return data^


def _like_bytes(v: MiVolume) -> List[UInt8]:
    """The `geometry` field of a read (module note THE LIKE FIELD): built once per read, a few hundred bytes."""
    var format = mi_text_bytes(v.format)
    var files = List[UInt8]()
    for k in range(len(v.files)):  # small-loop(the series' files, once per read)
        files.extend(mi_text_bytes(v.files[k]))
        files.append(UInt8(0))
    var words = len(v.order) + len(v.voxel_shape) + 16 + len(v.spacing)
    var data = List[UInt8](length=_LIKE_HEAD + 8 * words + len(format) + len(v.header) + len(files), fill=UInt8(0))
    var magic = mi_text_bytes(String(_LIKE_MAGIC))
    for k in range(len(magic)):  # small-loop(the magic's seven bytes; the eighth stays NUL)
        data[k] = magic[k]
    var counts: List[Int] = [len(v.order), len(v.voxel_shape), len(v.spacing), len(v.header), len(format),
                             len(files)]
    for k in range(len(counts)):  # small-loop(the six counts)
        mi_put_u64(data, 8 + 8 * k, UInt64(counts[k]), False)
    var at = _LIKE_HEAD
    for k in range(len(v.order)):  # small-loop(three axes or none)
        mi_put_u64(data, at, UInt64(v.order[k]), False)
        at += 8
    for k in range(len(v.voxel_shape)):  # small-loop(three axes)
        mi_put_u64(data, at, UInt64(v.voxel_shape[k]), False)
        at += 8
    for k in range(16):  # small-loop(the 4 x 4 affine; every read writes all 16 words)
        mi_put_f64(data, at, v.affine[k] if k < len(v.affine) else 0.0, False)
        at += 8
    for k in range(len(v.spacing)):  # small-loop(a few spacings)
        mi_put_f64(data, at, v.spacing[k], False)
        at += 8
    for k in range(len(format)):  # small-loop(the format's few bytes)
        data[at + k] = format[k]
    at += len(format)
    for k in range(len(v.header)):  # small-loop(a header's bytes: 348 or 540 plus extensions)
        data[at + k] = v.header[k]
    at += len(v.header)
    for k in range(len(files)):  # small-loop(the files' names)
        data[at + k] = files[k]
    return data^


def _put_volume(mut r: FnResult, v: MiVolume):
    """Every read field but `array` (written by the fill), from the volume's words."""
    _put(r, 1, field_matrix("affine", FN_F64, 4, 4, _f64_bytes(v.affine)))
    _put(r, 2, field_vector("spacing", FN_F64, len(v.spacing), _f64_bytes(v.spacing)))
    _put(r, 3, field_text("orientation", v.orientation))
    _put(r, 4, field_i64("slice_axis", v.slice_axis))
    var format: List[String] = [v.format.copy()]
    _put(r, 5, field_text("format", format))
    _put(r, 6, field_vector("header", FN_U8, len(v.header), v.header.copy()))
    _put(r, 7, field_text("files", v.files))
    var dtype: List[String] = [v.dtype_name.copy()]
    _put(r, 8, field_text("dtype", dtype))
    var like = _like_bytes(v)
    var n_like = len(like)
    _put(r, 9, field_vector("geometry", FN_U8, n_like, like^))


def _texts(address: Int, length: Int, count: Int) raises -> List[String]:
    """A lent TEXT (count 0: one item) or TEXTS value (count items joined by chr(31))."""
    var text = fn_text(address, length)
    var items = List[String]()
    if count == 0:
        items.append(text^)
        return items^
    var bytes = text.as_bytes()
    var start = 0
    for k in range(len(bytes)):  # small-loop(the items' bytes: a few paths)
        if Int(bytes[k]) == 31:
            items.append(String(text[byte=start:k]))
            start = k + 1
    items.append(String(text[byte=start:len(bytes)]))
    if len(items) != count:
        raise Error("RuntimeError: mojolearn core: a TEXT list lent " + String(len(items)) + " items, its count says "
            + String(count))
    return items^


def _sources(address: Int, length: Int, count: Int) raises -> List[String]:
    """read_pairs' images / masks: one source (a str: Python's `single`), or a list of them; an empty list lends no
    bytes and no items."""
    if count == 0 and length == 0:
        return List[String]()
    return _texts(address, length, count)


def _split_files(item: String) -> List[String]:
    """A read_pairs item: one source, or a DICOM file list joined by chr(30)."""
    var out = List[String]()
    var bytes = item.as_bytes()
    var start = 0
    for k in range(len(bytes)):  # small-loop(one item's bytes)
        if Int(bytes[k]) == 30:
            out.append(String(item[byte=start:k]))
            start = k + 1
    out.append(String(item[byte=start:len(bytes)]))
    return out^


def _source_repr(files: List[String], listed: Bool) -> String:
    """Python's repr of a source: a str's repr, or a list's."""
    if not listed:
        return schema_repr_text(files[0])
    var out = String("[")
    for k in range(len(files)):  # small-loop(the files named, for a refusal)
        out += (", " if k > 0 else "") + schema_repr_text(files[k])
    return out + "]"


def _slice_axis(q: FnIntPtr) raises -> Int:
    """Python's `_slice_axis`: an int from -3 to 2 (the kind refusals are the schema's), as its value mod 3."""
    var axis = q[unsafe_offset=_Q_SLICE_AXIS]
    if axis < -3 or axis > 2:
        raise Error("ValueError: slice_axis must be 0, 1 or 2; got " + String(axis))
    return (axis + 3) % 3


struct _Opened(Movable):
    """One source opened: a NIfTI file or a DICOM series (the other list empty), and its volume."""
    var nifti: List[NiftiFile]
    var dicom: List[DicomSeries]
    var volume: MiVolume

    def __init__(out self, var volume: MiVolume):
        self.nifti = List[NiftiFile]()
        self.dicom = List[DicomSeries]()
        self.volume = volume^

    def fill(self, dst: Int):
        if len(self.nifti) > 0:
            nifti_fill(self.nifti[0], self.volume, dst)
        else:
            dicom_fill(self.dicom[0], self.volume, dst)


def _open(files: List[String], listed: Bool, image: Bool, q: FnIntPtr) raises -> _Opened:
    """Python's read_image / read_mask up to the voxels: DICOM for a list, a directory or a `.dcm` file, else the
    volume file nibabel.load reads (NIfTI, Analyze, MGH / MGZ, PAR/REC: medimg/formats_load.mojo) along slice_axis."""
    var first = files[0].copy()
    if listed or mi_is_dir(first) or mi_ends_with(first, ".dcm"):
        var paths = dicom_files(files, not listed and mi_is_dir(first))
        var series = dicom_series(paths)
        var opened = _Opened(dicom_volume(series, image))
        opened.dicom.append(series^)
        return opened^
    var axis = _slice_axis(q)
    var f = mi_open_volume(first)
    var opened = _Opened(nifti_volume(f, axis, image))
    opened.nifti.append(f^)
    return opened^


def _read(q: FnIntPtr, a: FnIntPtr, image: Bool) raises -> Int:
    """read_image / read_mask: the RESULT of one source's MedicalImage."""
    var count = q[unsafe_offset=_Q_TEXT1_COUNT]
    var files = _texts(a[unsafe_offset=_A_TEXT1], q[unsafe_offset=_Q_TEXT1_LEN], count)
    var opened = _open(files, count > 0, image, q)
    var r = _read_result()
    r.dtypes[0] = opened.volume.out_dtype
    var dst = r.alloc(0, opened.volume.shape)
    opened.fill(dst)
    _put_volume(r, opened.volume)
    comptime if HOST_RAN_REPORTS:
        result_ran_on_cpu(r.fields, "the image is a file, decoded into host memory")
    return r.mint()


def _first_bad(labels: FnArray, classes: Int) -> Tuple[Int, Int64]:
    """(position, value) of the first label outside [0, classes), (-1, 0) when every one is inside. The labels are
    scanned in parallel chunks; the first bad position of each chunk is kept and the lowest wins."""
    var n = labels.count()
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var found = List[Int64](length=2 * max(tasks, 1), fill=Int64(-1))
    var found_at = Int(found.unsafe_ptr())
    var src = labels.address
    var dtype = labels.dtype

    def task(worker: Int) {imm chunk, imm n, imm src, imm dtype, imm classes, imm found_at}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        for i in range(begin, end):
            var v = _label_at(src, dtype, i)
            if v < 0 or v >= Int64(classes):
                _I64P(unsafe_from_address=found_at)[unsafe_offset=2 * worker] = Int64(i)
                _I64P(unsafe_from_address=found_at)[unsafe_offset=2 * worker + 1] = v
                return

    host_parallelize(task, tasks)
    for w in range(max(tasks, 1)):  # small-loop(the scan's chunks, in order)
        if found[2 * w] >= 0:
            return (Int(found[2 * w]), found[2 * w + 1])
    return (-1, Int64(0))


@always_inline
def _label_at(src: Int, dtype: Int, i: Int) -> Int64:
    """Label i of an integer array as given (int32, int64, uint8, uint32, int8)."""
    if dtype == FN_I32:
        return Int64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])
    if dtype == FN_I64:
        return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i]
    if dtype == FN_U8:
        return Int64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])
    if dtype == FN_U32:
        return Int64(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])
    return Int64(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])


def _one_hot_into(labels: FnArray, classes: Int, dst: Int) raises:
    """(n, classes, *spatial) float32 at `dst`: channel c is 1.0 where the label is c (module note). Refused, before
    any word is written, at the first label outside [0, classes) in the Session take's words."""
    var bad = _first_bad(labels, classes)
    if bad[0] >= 0:
        raise Error("ValueError: embedding: id " + String(bad[1]) + " at position " + String(bad[0])
            + " is outside [0, " + String(classes) + ")")
    var n = labels.dims[0]
    var spatial = labels.count() // max(n, 1) if n > 0 else 0
    var rows = n * classes
    var tasks = host_predict_task_count_work(rows, rows * spatial)
    var chunk = host_predict_chunk(rows, tasks)
    var src = labels.address
    var dtype = labels.dtype

    def task(worker: Int) {imm chunk, imm rows, imm classes, imm spatial, imm src, imm dtype, imm dst}:
        var begin = worker * chunk
        var end = min(begin + chunk, rows)
        for row in range(begin, end):
            var i = row // classes
            var c = Int64(row % classes)
            var out = row * spatial
            var at = i * spatial
            for s in range(spatial):
                _F32P(unsafe_from_address=dst)[unsafe_offset=out + s] = Float32(1.0) if _label_at(src, dtype, at + s) == c else (
                    Float32(0.0))

    host_parallelize(task, tasks)


def _one_hot_shape(dims: List[Int], classes: Int) raises -> List[Int]:
    if len(dims) < 1:
        raise Error("ValueError: one_hot: labels must have a sample axis, shape (n_samples, *spatial); got shape ()")
    if classes < 0:
        raise Error("ValueError: negative dimensions are not allowed")
    if len(dims) + 1 > 8:
        raise Error("ValueError: one_hot: labels of shape " + shape_text(dims) + " have too many axes")
    var shape: List[Int] = [dims[0], classes]
    for k in range(1, len(dims)):  # small-loop(the labels' axes)
        shape.append(dims[k])
    return shape^


def _one_hot_there[D: DType](labels: FnArray, classes: Int, dst: Int) raises:
    """formats/one_hot_device.mojo for labels of dtype D, with `_one_hot_into`'s refusal."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var count = labels.count()
        if one_hot_device[D](labels.address, count, count // labels.dims[0], classes, dst):
            return
        var home = lent_home[D](labels.address, count)
        var bad = _first_bad(FnArray(Int(home.unsafe_ptr()), labels.dtype, labels.dims.copy()), classes)
        _ = len(home)  # read through its address above
        raise Error("ValueError: embedding: id " + String(bad[1]) + " at position " + String(bad[0])
            + " is outside [0, " + String(classes) + ")")


def _one_hot_lent(labels: FnArray, classes: Int, mut r: FnResult) raises -> Int:
    """one_hot of labels lent on the device (lane w923): the channels are a device field of the RESULT."""
    var lent = LentCall()
    lent.made.there = True
    var shape = _one_hot_shape(labels.dims, classes)
    var dst = lent.made.alloc(r, 0, shape)
    if labels.count() > 0:
        var there = dst if classes > 0 else 0
        if labels.dtype == FN_I32:
            _one_hot_there[DType.int32](labels, classes, there)
        elif labels.dtype == FN_I64:
            _one_hot_there[DType.int64](labels, classes, there)
        elif labels.dtype == FN_U8:
            _one_hot_there[DType.uint8](labels, classes, there)
        elif labels.dtype == FN_U32:
            _one_hot_there[DType.uint32](labels, classes, there)
        else:
            _one_hot_there[DType.int8](labels, classes, there)
    lent.made.give(r)  # (exact 0.0 and 1.0: no word to publish)
    return r.mint()


def _one_hot(q: FnIntPtr, a: FnIntPtr) raises -> Int:
    var labels = fn_array(a, q, _A_LABELS, _Q_RANK, _Q_DTYPE)
    var classes = q[unsafe_offset=_Q_CLASSES]
    var r = _one(String("out"), FN_F32)
    if on_device_array(labels):
        return _one_hot_lent(labels, classes, r)
    var dst = r.alloc(0, _one_hot_shape(labels.dims, classes))
    _one_hot_into(labels, classes, dst)
    comptime if HOST_RAN_REPORTS:
        r.notice(1, host_ran_text("adapters.medimage.one_hot", "the masks' channels",
                                  "the labels are in host memory and so is the answer; labels in a session's tensor "
                                  + "are taken on the GPU"))
    _ = labels.address
    return r.mint()


def _read_pairs(q: FnIntPtr, a: FnIntPtr) raises -> Int:
    """Python's read_pairs: every image and its mask read, checked, concatenated, and the masks one-hot."""
    var images = _sources(a[unsafe_offset=_A_TEXT1], q[unsafe_offset=_Q_TEXT1_LEN], q[unsafe_offset=_Q_TEXT1_COUNT])
    var masks = _sources(a[unsafe_offset=_A_TEXT2], q[unsafe_offset=_Q_TEXT2_LEN], q[unsafe_offset=_Q_TEXT2_COUNT])
    var classes = q[unsafe_offset=_Q_CLASSES]
    if len(images) != len(masks) or len(images) == 0:
        raise Error("ValueError: give one mask per image; got " + String(len(images)) + " images and "
            + String(len(masks)) + " masks")
    var opened_images = List[_Opened]()
    var opened_masks = List[_Opened]()
    # The sources are independent units (2 per pair: the image, then its mask). Volume files (no DICOM series) are
    # opened across the host cores (each a file read, a serial gunzip and a header parse, the units side by side).
    # The first refusal in source order is raised, as the serial loop raised it.
    # DECISION (care-io-prep, 2026-12-08), not a leftover: when any source is a DICOM series the outer loop over the
    # sources stays serial. A series' open (dicom_files / dicom_series / dicom_volume, medimg/formats_dicom.mojo)
    # already splits over its own files and frames with host_parallelize and uses every core; an outer split would
    # make each of those inner splits run inline on its one worker (core/host_parallel.mojo NESTED REGIONS), so a
    # few large series would get a few cores instead of all of them.
    var n_units = 2 * len(images)
    var unit_files = List[List[String]](capacity=n_units)
    var all_volume_files = True
    for k in range(len(images)):  # driver-loop: over the pairs (their file lists)
        unit_files.append(_split_files(images[k]))
        unit_files.append(_split_files(masks[k]))
    for u in range(n_units):  # driver-loop: over the sources (the DICOM test `_open` applies)
        ref files = unit_files[u]
        if len(files) > 1 or mi_is_dir(files[0]) or mi_ends_with(files[0], ".dcm"):
            all_volume_files = False
    var parallel = all_volume_files and n_units > 1
    var slots = List[List[_Opened]](capacity=n_units)
    var errors = List[String](capacity=n_units)
    for _ in range(n_units):  # driver-loop: over the sources (one empty slot each)
        slots.append(List[_Opened]())
        errors.append(String(""))
    if parallel:
        var files_at = Int(unit_files.unsafe_ptr())
        var slots_at = Int(slots.unsafe_ptr())
        var errors_at = Int(errors.unsafe_ptr())

        def task(u: Int) {imm files_at, imm slots_at, imm errors_at, imm q}:
            try:
                ref files = (MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=files_at).unsafe_offset(u))[]
                var one = _open(files, len(files) > 1, u % 2 == 0, q)
                (MutPointer[List[_Opened], MutUntrackedOrigin](unsafe_from_address=slots_at).unsafe_offset(u))[].append(one^)
            except error:
                (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at).unsafe_offset(u))[] = String(error)

        host_parallelize(task, n_units)
        _ = len(unit_files)  # read through their addresses above
    for k in range(len(images)):  # driver-loop: over the volumes
        ref image_files = unit_files[2 * k]
        ref mask_files = unit_files[2 * k + 1]
        var image: _Opened
        var mask: _Opened
        if parallel:
            if errors[2 * k].byte_length() > 0:
                raise Error(errors[2 * k].copy())
            image = slots[2 * k].pop()
            if errors[2 * k + 1].byte_length() > 0:
                raise Error(errors[2 * k + 1].copy())
            mask = slots[2 * k + 1].pop()
        else:
            image = _open(image_files, len(image_files) > 1, True, q)
            mask = _open(mask_files, len(mask_files) > 1, False, q)
        ref s = image.volume.shape
        ref m = mask.volume.shape
        var expected: List[Int] = [s[0], s[2], s[3]]
        if len(m) != 3 or m[0] != s[0] or m[1] != s[2] or m[2] != s[3]:
            raise Error("ValueError: " + _source_repr(mask_files, len(mask_files) > 1) + " has slices of shape "
                + shape_text(m) + ", and its image " + _source_repr(image_files, len(image_files) > 1) + " "
                + shape_text(expected))
        if mask.volume.out_dtype != MI_OUT_I64:
            raise Error("TypeError: labels must be integers; got " + mask.volume.dtype_name + " (save the mask with "
                + "an integer data type)")
        opened_images.append(image^)
        opened_masks.append(mask^)
    # numpy.concatenate's check: every image's (channels, height, width) as the first's
    ref first = opened_images[0].volume.shape
    var total = 0
    for k in range(len(opened_images)):  # driver-loop: over the volumes
        ref s = opened_images[k].volume.shape
        for d in range(1, 4):  # small-loop(the non-concatenated axes)
            if s[d] != first[d]:
                raise Error("ValueError: all the input array dimensions except for the concatenation axis must "
                    + "match exactly, but along dimension " + String(d) + ", the array at index 0 has size "
                    + String(first[d]) + " and the array at index " + String(k) + " has size " + String(s[d]))
        total += s[0]
    var x_shape: List[Int] = [total, first[1], first[2], first[3]]
    var names: List[String] = [String("X"), String("masks")]
    var dtypes: List[Int] = [FN_F32, FN_F32]
    var r = FnResult(names^, dtypes^)
    var x = r.alloc(0, x_shape)
    var plane = first[1] * first[2] * first[3]
    var label_plane = first[2] * first[3]
    var labels = List[Int64](length=max(total * label_plane, 1), fill=Int64(0))
    var at = 0
    for k in range(len(opened_images)):  # driver-loop: over the volumes, each written in its place once
        opened_images[k].fill(x + at * plane * 4)
        opened_masks[k].fill(Int(labels.unsafe_ptr()) + at * label_plane * 8)
        at += opened_images[k].volume.shape[0]
    var label_dims: List[Int] = [total, first[2], first[3]]
    var view = FnArray(Int(labels.unsafe_ptr()), FN_I64, label_dims.copy())
    var dst = r.alloc(1, _one_hot_shape(label_dims, classes))
    _one_hot_into(view, classes, dst)
    _ = labels.unsafe_ptr()
    comptime if HOST_RAN_REPORTS:
        r.notice(1, host_ran_text("adapters.medimage.read_pairs", "the reading of the files and the masks' channels",
                                  "the labels are read from files into host memory, where the answer is"))
    return r.mint()


def _bytes_text(data: List[UInt8], start: Int, end: Int) -> String:
    """The bytes [start, end) of the `geometry` field as text."""
    var part = List[UInt8](capacity=max(end - start, 0))
    for i in range(start, end):  # small-loop(one short value's bytes)
        part.append(data[i])
    return String(StringSlice(unsafe_from_utf8=Span(part)))


struct _Like(Movable):
    """The image a write is given: its read's `geometry` field (module note THE LIKE FIELD), the fields the writers read
    (lane formats2: the affine and spacing too, which a write to another format's file converts from, as nibabel's
    from_image)."""
    var format: String
    var header: List[UInt8]
    var files: List[String]
    var order: List[Int]
    var voxel_shape: List[Int]
    var affine: List[Float64]
    var spacing: List[Float64]

    def __init__(out self, var format: String, var header: List[UInt8], var files: List[String], var order: List[Int],
                 var voxel_shape: List[Int], var affine: List[Float64], var spacing: List[Float64]):
        self.format = format^
        self.header = header^
        self.files = files^
        self.order = order^
        self.voxel_shape = voxel_shape^
        self.affine = affine^
        self.spacing = spacing^


def _like_of(address: Int, count: Int, who: String) raises -> _Like:
    """The `geometry` field lent as `like` (uint8, `count` bytes), read back; anything that is not a read's `geometry` field
    is refused in the writer's words. Once per write: a few hundred bytes."""
    var refusal = String("TypeError: ") + who + ": like is the MedicalImage read_image or read_mask returned"
    if address == 0 or count < _LIKE_HEAD:
        raise Error(refusal)
    var given = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var data = List[UInt8](capacity=count)
    for k in range(count):  # small-loop(the field's few hundred bytes, copied once)
        data.append(given[unsafe_offset=k])
    var magic = mi_text_bytes(String(_LIKE_MAGIC))
    if data[len(magic)] != 0:
        raise Error(refusal)
    for k in range(len(magic)):  # small-loop(the magic's seven bytes)
        if data[k] != magic[k]:
            raise Error(refusal)
    var counts = List[Int](capacity=6)
    for k in range(6):  # small-loop(the six counts)
        var c = mi_i64(data, 8 + 8 * k, False)
        if c < 0 or c > count:
            raise Error(refusal)
        counts.append(c)
    if _LIKE_HEAD + 8 * (counts[0] + counts[1] + 16 + counts[2]) + counts[3] + counts[4] + counts[5] != count:
        raise Error(refusal)
    var at = _LIKE_HEAD
    var order = List[Int](capacity=counts[0])
    for _ in range(counts[0]):  # small-loop(three axes or none)
        order.append(mi_i64(data, at, False))
        at += 8
    # SAFE INPUT (w462, 2026-12-17): `order` indexes the three voxel axes in mi_label_layout (`volume[order[k]]` is
    # written): a read gives none (a 2-D image) or a permutation of 0, 1, 2; any other list was a write past the
    # three-entry volume
    if len(order) != 0:
        if len(order) != 3:
            raise Error(refusal)
        var mask = 0
        for k in range(3):  # small-loop(the three voxel axes)
            if order[k] < 0 or order[k] > 2:
                raise Error(refusal)
            mask |= 1 << order[k]
        if mask != 7:
            raise Error(refusal)
    var voxel_shape = List[Int](capacity=counts[1])
    for _ in range(counts[1]):  # small-loop(three axes)
        voxel_shape.append(mi_i64(data, at, False))
        at += 8
    var affine = List[Float64](capacity=16)
    for _ in range(16):  # small-loop(the 4 x 4 affine)
        affine.append(mi_f64(data, at, False))
        at += 8
    var spacing = List[Float64](capacity=counts[2])
    for _ in range(counts[2]):  # small-loop(a few spacings)
        spacing.append(mi_f64(data, at, False))
        at += 8
    var format = _bytes_text(data, at, at + counts[4])
    at += counts[4]
    var header = List[UInt8](capacity=counts[3])
    for k in range(at, at + counts[3]):  # small-loop(a header's bytes: 348 or 540 plus extensions)
        header.append(data[k])
    at += counts[3]
    var files = List[String]()
    var start = at
    for k in range(at, count):  # small-loop(the files' names)
        if data[k] == 0:
            files.append(_bytes_text(data, start, k))
            start = k + 1
    if start != count:
        raise Error(refusal)
    return _Like(format^, header^, files^, order^, voxel_shape^, affine^, spacing^)


def _labels(q: FnIntPtr, a: FnIntPtr) raises -> FnArray:
    """The labels array as given (Python's np.asarray(labels)): int32, int64, uint8, float32 or float64."""
    return fn_array(a, q, _A_LABELS, _Q_RANK, _Q_DTYPE)


def _write_nifti(q: FnIntPtr, a: FnIntPtr, like: _Like, path: String, dtype: String, name: String) raises -> Int:
    if like.format != "nifti":
        raise Error("ValueError: write_nifti needs an image read from a NIfTI file; this one is " + like.format)
    var labels = _labels(q, a)
    mi_write_labels(labels.address, labels.dtype, labels.dims, like.header, like.affine, like.spacing, like.order,
                    like.voxel_shape, path, dtype)
    _ = labels.address
    var r = _one(name, FN_TEXT)
    var value: List[String] = [path.copy()]
    _put(r, 0, field_text(name, value))
    return r.mint()


def _write_dicom(q: FnIntPtr, a: FnIntPtr, like: _Like, directory: String, description: String,
                 name: String) raises -> Int:
    if like.format != "dicom":
        raise Error("ValueError: write_dicom needs an image read from a DICOM series; this one is " + like.format)
    var labels = _labels(q, a)
    var written = dicom_write(labels.address, labels.dtype, labels.dims, like.files, like.voxel_shape, directory,
                              description)
    _ = labels.address
    var r = _one(name, FN_TEXT)
    _put(r, 0, field_text(name, written))
    return r.mint()


def medimage_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The medical image files' typed entry (module note)."""
    try:
        if na != MEDIMAGE_FN_ADDRESSES or np != MEDIMAGE_FN_INTS or nf != MEDIMAGE_FN_FLOATS or not aa or not pp or (
                not result):
            raise Error("RuntimeError: medimage function entry: the request layout differs")
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var handle = 0
        if operation == _OP_READ_IMAGE or operation == _OP_READ_MASK:
            handle = _read(q, a, operation == _OP_READ_IMAGE)
        elif operation == _OP_ONE_HOT:
            handle = _one_hot(q, a)
        elif operation == _OP_READ_PAIRS:
            handle = _read_pairs(q, a)
        elif operation == _OP_WRITE_NIFTI or operation == _OP_WRITE_DICOM or operation == _OP_WRITE_MASK:
            var who = String("write_nifti") if operation == _OP_WRITE_NIFTI else (
                String("write_dicom") if operation == _OP_WRITE_DICOM else String("write_mask"))
            var like = _like_of(a[unsafe_offset=_A_LIKE], q[unsafe_offset=_Q_LIKE_BYTES], who)
            var target = fn_text(a[unsafe_offset=_A_TEXT1], q[unsafe_offset=_Q_TEXT1_LEN])
            var dtype = fn_text(a[unsafe_offset=_A_DTYPE], q[unsafe_offset=_Q_DTYPE_LEN])
            var description = fn_text(a[unsafe_offset=_A_DESCRIPTION], q[unsafe_offset=_Q_DESCRIPTION_LEN])
            if operation == _OP_WRITE_NIFTI:
                if dtype.byte_length() == 0:
                    dtype = String("float64")  # dtype=None: numpy's np.dtype(None), float64
                handle = _write_nifti(q, a, like, target, dtype, String("path"))
            elif operation == _OP_WRITE_DICOM:
                handle = _write_dicom(q, a, like, target, description, String("files"))
            else:
                # Python's write_mask(labels, like, destination, **options): the format's writer, the options passed
                # on (an option the writer does not take is refused in Python's own words)
                if like.format == "dicom":
                    if q[unsafe_offset=_Q_DTYPE_GIVEN] != 0:
                        raise Error("TypeError: write_dicom() got an unexpected keyword argument 'dtype'")
                    if q[unsafe_offset=_Q_DESCRIPTION_GIVEN] == 0:
                        description = String("Mojolearn segmentation")
                    handle = _write_dicom(q, a, like, target, description, String("written"))
                else:
                    if q[unsafe_offset=_Q_DESCRIPTION_GIVEN] != 0:
                        raise Error("TypeError: write_nifti() got an unexpected keyword argument 'series_description'")
                    if q[unsafe_offset=_Q_DTYPE_GIVEN] == 0:
                        dtype = String("uint8")
                    handle = _write_nifti(q, a, like, target, dtype, String("written"))
        else:
            raise Error("RuntimeError: unknown medimage function " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
