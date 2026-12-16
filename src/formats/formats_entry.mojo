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
  addresses (MEDIMAGE_FN_ADDRESSES 5): 0 labels (one_hot, write_*: the array as given, its dtype word int 9), 1 the
    first text (source | images | path | directory | destination: a TEXT, or a TEXTS list joined by chr(31)), 2 the
    second text (read_pairs' masks), 3 dtype's text (write_nifti, write_mask), 4 series_description's text
  ints (MEDIMAGE_FN_INTS 21): 0 labels' rank, 1 .. 8 its extents, 9 its dtype (MEMBER code), 10 slice_axis, 11
    classes, 12 like (the RESULT handle a read answered: Python's MedicalImage), 13 / 14 the first text's byte length
    and item count (0: one str, else a list of that many items), 15 / 16 the second text's, 17 dtype's byte length,
    18 series_description's, 19 dtype given (write_mask: none_flag_word), 20 series_description given
  floats: none.
A source given as a list is a DICOM series (Python's `_is_dicom`); in read_pairs a list item that is itself a list of
DICOM files is those files joined by chr(30) (the C form of Python's nested list).
THE RESULT WORD: the RESULT this entry mints (core/fn_entry_kit.mojo FnResult): a read's fields are MedicalImage's
(array, affine, spacing, orientation, slice_axis (-1: None), format, header (a NIfTI file's header bytes), files (the
DICOM files in array order: what Python kept as `datasets`), order and voxel_shape (Python's private `_order`,
`_voxel_shape`, which the writers read back), dtype (the numpy name of the array's dtype as Python returned it));
one_hot's `out`; read_pairs' `X` and `masks`; write_nifti's `path`, write_dicom's `files`, write_mask's `written`.

ONE_HOT ON THE HOST: Python made the masks on the Session's device (eye(classes) taken by the labels, then permuted)
and copied them back; the result is a host array of exact 0.0 / 1.0 words on every column, so the core writes it
where it is returned, split across the host's workers, with no upload or download (`device` is accepted and names
nothing to run). The refusal of a label outside [0, classes) is the Session take's own (autograd/embedding_ops.mojo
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
from core.result_store import ResultArray, result_at, result_field, result_item_bytes
from core.tensor_view import shape_text
from core.member_schema_text import schema_repr_text
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from formats.formats_io import MiVolume, MI_OUT_F32, MI_OUT_F64, MI_OUT_I64, mi_is_dir, mi_ends_with
from formats.formats_nifti import NiftiFile, nifti_volume, nifti_fill
from formats.formats_load import mi_open_volume
from formats.formats_write import mi_write_labels
from formats.formats_dicom import DicomSeries, dicom_files, dicom_series, dicom_volume, dicom_fill, dicom_write

comptime MEDIMAGE_FN_ABI = "mojolearn.medimage.functions.v1"
comptime MEDIMAGE_FN_OPERATION_COUNT = 7
comptime MEDIMAGE_FN_OPERATIONS = "0 read_image -;1 read_mask -;2 one_hot -;3 read_pairs -;4 write_nifti -;5 write_dicom -;6 write_mask -"
comptime MEDIMAGE_FN_ADDRESSES = 5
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
comptime _Q_RANK = 0
comptime _Q_DTYPE = 9
comptime _Q_SLICE_AXIS = 10
comptime _Q_CLASSES = 11
comptime _Q_LIKE = 12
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

#: a read's RESULT fields, in the schema's order (core/schema/functions/medimage.json)
comptime _READ_FIELDS = 11


def _read_result() -> FnResult:
    var names: List[String] = [String("array"), String("affine"), String("spacing"), String("orientation"),
                               String("slice_axis"), String("format"), String("header"), String("files"),
                               String("order"), String("voxel_shape"), String("dtype")]
    var dtypes: List[Int] = [FN_F32, FN_F64, FN_F64, FN_TEXT, FN_I64, FN_TEXT, FN_U8, FN_TEXT, FN_I64, FN_I64, FN_TEXT]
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
        p[k] = values[k]
    return data^


def _i64_bytes(values: List[Int]) -> List[UInt8]:
    var data = field_bytes(len(values), FN_I64)
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(values)):  # small-loop(a few axis values)
        p[k] = Int64(values[k])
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
    _put(r, 8, field_vector("order", FN_I64, len(v.order), _i64_bytes(v.order)))
    _put(r, 9, field_vector("voxel_shape", FN_I64, len(v.voxel_shape), _i64_bytes(v.voxel_shape)))
    var dtype: List[String] = [v.dtype_name.copy()]
    _put(r, 10, field_text("dtype", dtype))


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
    var axis = q[_Q_SLICE_AXIS]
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
    var count = q[_Q_TEXT1_COUNT]
    var files = _texts(a[_A_TEXT1], q[_Q_TEXT1_LEN], count)
    var opened = _open(files, count > 0, image, q)
    var r = _read_result()
    r.dtypes[0] = opened.volume.out_dtype
    var dst = r.alloc(0, opened.volume.shape)
    opened.fill(dst)
    _put_volume(r, opened.volume)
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
                _I64P(unsafe_from_address=found_at)[2 * worker] = Int64(i)
                _I64P(unsafe_from_address=found_at)[2 * worker + 1] = v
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
        return Int64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)[i])
    if dtype == FN_I64:
        return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)[i]
    if dtype == FN_U8:
        return Int64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)[i])
    if dtype == FN_U32:
        return Int64(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=src)[i])
    return Int64(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=src)[i])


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
                _F32P(unsafe_from_address=dst)[out + s] = Float32(1.0) if _label_at(src, dtype, at + s) == c else (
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


def _one_hot(q: FnIntPtr, a: FnIntPtr) raises -> Int:
    var labels = fn_array(a, q, _A_LABELS, _Q_RANK, _Q_DTYPE)
    var classes = q[_Q_CLASSES]
    var r = _one(String("out"), FN_F32)
    var dst = r.alloc(0, _one_hot_shape(labels.dims, classes))
    _one_hot_into(labels, classes, dst)
    _ = labels.address
    return r.mint()


def _read_pairs(q: FnIntPtr, a: FnIntPtr) raises -> Int:
    """Python's read_pairs: every image and its mask read, checked, concatenated, and the masks one-hot."""
    var images = _sources(a[_A_TEXT1], q[_Q_TEXT1_LEN], q[_Q_TEXT1_COUNT])
    var masks = _sources(a[_A_TEXT2], q[_Q_TEXT2_LEN], q[_Q_TEXT2_COUNT])
    var classes = q[_Q_CLASSES]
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
                ref files = (MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=files_at) + u)[]
                var one = _open(files, len(files) > 1, u % 2 == 0, q)
                (MutPointer[List[_Opened], MutUntrackedOrigin](unsafe_from_address=slots_at) + u)[].append(one^)
            except error:
                (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at) + u)[] = String(error)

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
    return r.mint()


def _result_texts(field: ResultArray) -> List[String]:
    """A TEXT field's values (NUL-ended back to back)."""
    var out = List[String]()
    var start = 0
    for k in range(len(field.data)):  # small-loop(one TEXT field's bytes)
        if field.data[k] == 0:
            var part = List[UInt8]()
            for i in range(start, k):  # small-loop(one value's bytes)
                part.append(field.data[i])
            out.append(String(StringSlice(unsafe_from_utf8=Span(part))))
            start = k + 1
            if len(out) == field.rows:
                break
    return out^


def _result_ints(field: ResultArray) -> List[Int]:
    var out = List[Int]()
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))
    for k in range(field.count()):  # small-loop(a few axis values)
        out.append(Int(p[k]))
    return out^


def _result_floats(field: ResultArray) -> List[Float64]:
    var out = List[Float64]()
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))
    for k in range(field.count()):  # small-loop(the affine's 16 words, a few spacings)
        out.append(p[k])
    return out^


struct _Like(Movable):
    """The MedicalImage a write is given (the RESULT handle of a read): the fields the writers read (lane formats2:
    the affine and spacing too, which a write to another format's file converts from, as nibabel's from_image)."""
    var format: String
    var header: List[UInt8]
    var files: List[String]
    var order: List[Int]
    var voxel_shape: List[Int]
    var affine: List[Float64]
    var spacing: List[Float64]

    def __init__(out self, handle: Int, who: String) raises:
        var kept = result_at(handle)
        var at_format = 0
        var at_header = 0
        var at_files = 0
        var at_order = 0
        var at_shape = 0
        var at_affine = 0
        var at_spacing = 0
        try:
            at_format = result_field(kept, "format")
            at_header = result_field(kept, "header")
            at_files = result_field(kept, "files")
            at_order = result_field(kept, "order")
            at_shape = result_field(kept, "voxel_shape")
            at_affine = result_field(kept, "affine")
            at_spacing = result_field(kept, "spacing")
        except:
            raise Error("TypeError: " + who + ": like is the MedicalImage read_image or read_mask returned")
        var formats = _result_texts(kept[].arrays[at_format])
        self.format = formats[0].copy() if len(formats) > 0 else String("")
        ref header = kept[].arrays[at_header]
        self.header = List[UInt8](capacity=header.count())
        for k in range(header.count()):  # small-loop(a NIfTI header's bytes: 348 or 540 plus extensions)
            self.header.append(header.data[k])
        self.files = _result_texts(kept[].arrays[at_files])
        self.order = _result_ints(kept[].arrays[at_order])
        self.voxel_shape = _result_ints(kept[].arrays[at_shape])
        self.affine = _result_floats(kept[].arrays[at_affine])  # 16 words: every read writes its 4 x 4 affine
        self.spacing = _result_floats(kept[].arrays[at_spacing])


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
            var like = _Like(q[_Q_LIKE], who)
            var target = fn_text(a[_A_TEXT1], q[_Q_TEXT1_LEN])
            var dtype = fn_text(a[_A_DTYPE], q[_Q_DTYPE_LEN])
            var description = fn_text(a[_A_DESCRIPTION], q[_Q_DESCRIPTION_LEN])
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
                    if q[_Q_DTYPE_GIVEN] != 0:
                        raise Error("TypeError: write_dicom() got an unexpected keyword argument 'dtype'")
                    if q[_Q_DESCRIPTION_GIVEN] == 0:
                        description = String("Mojolearn segmentation")
                    handle = _write_dicom(q, a, like, target, description, String("written"))
                else:
                    if q[_Q_DESCRIPTION_GIVEN] != 0:
                        raise Error("TypeError: write_nifti() got an unexpected keyword argument 'series_description'")
                    if q[_Q_DTYPE_GIVEN] == 0:
                        dtype = String("uint8")
                    handle = _write_nifti(q, a, like, target, dtype, String("written"))
        else:
            raise Error("RuntimeError: unknown medimage function " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
