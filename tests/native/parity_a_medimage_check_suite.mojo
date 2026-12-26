# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""adapters.medimage at the public boundary (lane checks-a run 4, 2026-12-09; a check of its own since lane parity-link;
was a suite module, no `main`: checks/native_tests/parity_a_public_check.mojo ran it). Old test: python_capi/tests/test_parity_medimage.py on
origin/archive/python-tests-disaster-20261209. The functions are called by name (core/schema/functions/medimage.json,
module adapters.medimage); the NIfTI and DICOM inputs are written byte by byte here (the forms of
checks/native_tests/medimage_formats_check.mojo, with this check's shapes, dtypes and rescale), into a scratch
directory the check removes. Expected arrays are the written values in another axis order or the old literals.

    0  oR426 read_image(slice_axis=0) of the int16 volume arange(24).reshape(2, 3, 4) is (2, 1, 3, 4) = the volume;
       slice_axis=1 is (3, 1, 2, 4) = transpose(1, 0, 2); 3 and -4 refused naming slice_axis, and so are 1.0, True
       and '2'
    1  oR427 a 4-D NIfTI (2, 3, 4, 2) reads as (4, 2, 2, 3) = transpose(2, 3, 0, 1) (the last axis the channels)
    2  oR428 read_mask(slice_axis=0) of a uint8 label volume keeps its integer labels (2, 2, 2), not a float dtype
    3  oR430 a DICOM slice [[0, 1], [2, 3]] with RescaleSlope 2 and RescaleIntercept -10 reads as [[-10, -8], [-6, -4]]
    4  oR431 the files of two series read together are refused naming "more than one series"
    5  oR433 a fitted UNet(1, 2, 8, depth=1, base_channels=4)'s predict_labels are int32 (2, 8, 8), each a channel whose
       logit no other channel exceeds; predict_labels of a dense model is refused naming "segmentation model"
    6  oR434 read_pairs(images, masks, classes=2) gives X (8, 1, 2, 3) and float32 one-hot masks (8, 2, 2, 3) whose
       first four are the labels' slices one-hot; one pair alone is the first half; one mask for two images and a
       mask of other slices are refused ("one mask per image", "slices of shape"); a GPU library's call warns that it ran
       on the CPU, the CPU library's does not (lane w923a)
    7  oR429 the user's two calls: like = read_image(nifti); write_mask(labels, like, destination, dtype='int16') writes
       the file it answers, read_mask reads the labels back with the image's affine and int16 stored; write_nifti's
       default dtype stores uint8; write_dicom of that image, write_mask(series_description=) of it and a like of three
       bytes are refused in their words
    8  oR432 like = read_image([two DICOM files]); write_mask(labels, like, directory, series_description=...) answers
       two files whose labels read_mask reads back; write_mask(dtype=) of a series and write_nifti of it are refused
The writers' `like` is the read's `geometry` output given back as a uint8 array (formats/formats_entry.mojo THE LIKE
FIELD); was the read's RESULT handle, which the Mojo API's function call had already released, so no write was ever
made from the public name (the file bodies stay checked by checks/native_tests/medimage_formats_check.mojo).
The NIfTI and DICOM bytes are written with this program's own byte words and gzip (checks/native_tests/parity_a_files.mojo
`set_le`, `put_le`, `gzip_stored`; lane parity-link: were formats/formats_io.mojo's, a core module this linked program
cannot compile in). NIfTI-1's datatype codes: DT_UINT8 2, DT_INT16 4.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    has, expect_words, one_key, one_value, made, call, call_refusal, pseudo, same_f64, NdArg, nd_f32, admit_flags,
    ints2, ints4, configure_objects,
)
from native.parity_a_files import (
    scratch_dir, drop_dir, write_bytes, set_le, set_f32_le, put_le, gzip_stored, text_bytes,
)
from mojo_api.member import Member, named_int, named_float, named_bool, named_text, named_texts, f32_matrix
from mojo_api.functions import FunctionArray, FunctionOutputs
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_F32, MEMBER_I32, MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT, MEMBER_CLASSES_GIVEN

comptime NII_UINT8 = 2
comptime NII_INT16 = 4

comptime PARITY_MEDIMAGE_CASES = 9


# ---- NIfTI files


def _nifti(dims: List[Int], datatype: Int, values: List[Int], gz: Bool) raises -> List[UInt8]:
    """A NIfTI-1 single file: `dims` (3 or 4 axes), int16 or uint8 voxels `values` in the file's order (the first axis
    fastest), zooms (0.5, 0.75, 2) and the sform diag(0.5, 0.75, 2) (the old AFFINE), no scaling."""
    var h = List[UInt8](length=352, fill=UInt8(0))
    set_le(h, 0, 348, 4)
    set_le(h, 40, len(dims), 2)
    for k in range(7):  # small-loop(dim[1..7])
        set_le(h, 42 + 2 * k, dims[k] if k < len(dims) else 1, 2)
    set_le(h, 70, datatype, 2)
    set_le(h, 72, 16 if datatype == NII_INT16 else 8, 2)
    set_f32_le(h, 76, 1.0)
    set_f32_le(h, 80, 0.5)
    set_f32_le(h, 84, 0.75)
    set_f32_le(h, 88, 2.0)
    set_f32_le(h, 108, 352.0)
    set_le(h, 254, 1, 2)
    var srow: List[Float64] = [0.5, 0.0, 0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0]
    for k in range(12):  # small-loop(the sform rows)
        set_f32_le(h, 280 + 4 * k, srow[k])
    h[344] = UInt8(110)
    h[345] = UInt8(43)
    h[346] = UInt8(49)
    for i in range(len(values)):  # small-loop(voxels)
        if datatype == NII_INT16:
            put_le(h, UInt64(values[i] & 0xFFFF), 2)
        else:
            h.append(UInt8(values[i]))
    if gz:
        return gzip_stored(h)
    return h^


def _c_volume(d0: Int, d1: Int, d2: Int) -> List[Int]:
    """arange(d0 d1 d2).reshape(d0, d1, d2) written in the file's order: v[x, y, z] = (x d1 + y) d2 + z, x fastest."""
    var out = List[Int]()
    for z in range(d2):  # small-loop(axis 2)
        for y in range(d1):  # small-loop(axis 1)
            for x in range(d0):  # small-loop(axis 0)
                out.append((x * d1 + y) * d2 + z)
    return out^


def _read(function: String, path: String, axis: Int) raises -> FunctionOutputs:
    var keys = one_key(String("source"))
    var values = one_value(named_text(path))
    if axis >= 0:
        keys.append(String("slice_axis"))
        values.append(named_int(axis))
    return call(String("adapters.medimage.") + function, keys, values, List[String](), List[FunctionArray]())


def _slice_axis(d: String) raises:
    var path = d + "/a.nii"
    write_bytes(path, _nifti([2, 3, 4], NII_INT16, _c_volume(2, 3, 4), False))
    var first = _read(String("read_image"), path, 0).get(String("array"))
    require(len(first) == 24, "slice_axis=0 is not 2 x 1 x 3 x 4 values")
    for i in range(24):  # small-loop(voxels): (2, 1, 3, 4)[:, 0] is the volume itself
        require(first[i] == Float64(i), "slice_axis=0 is not the volume at " + String(i))
    var middle = _read(String("read_image"), path, 1).get(String("array"))
    require(len(middle) == 24, "slice_axis=1 is not 3 x 1 x 2 x 4 values")
    for y in range(3):  # small-loop(slices)
        for x in range(2):  # small-loop(rows)
            for z in range(4):  # small-loop(columns)
                require(middle[(y * 2 + x) * 4 + z] == Float64((x * 3 + y) * 4 + z), "slice_axis=1 is not transpose(1, 0, 2)")
    var bad: List[Int] = [3, -4]
    for k in range(2):  # small-loop(out-of-range axes)
        var keys: List[String] = ["source", "slice_axis"]
        var values = List[SchemaValue]()
        values.append(named_text(path))
        values.append(named_int(bad[k]))
        expect_words(call_refusal(String("adapters.medimage.read_image"), keys, values, List[String](),
                                  List[FunctionArray]()), "slice_axis", "slice_axis=" + String(bad[k]))
    for k in range(3):  # small-loop(1.0, True, '2')
        var keys: List[String] = ["source", "slice_axis"]
        var values = List[SchemaValue]()
        values.append(named_text(path))
        if k == 0:
            values.append(named_float(1.0))
        elif k == 1:
            values.append(named_bool(True))
        else:
            values.append(named_text("2"))
        expect_words(call_refusal(String("adapters.medimage.read_image"), keys, values, List[String](),
                                  List[FunctionArray]()), "slice_axis", "a slice_axis of another kind")


def _four_d(d: String) raises:
    var values = List[Int]()
    for c in range(2):  # small-loop(axis 3)
        for z in range(4):  # small-loop(axis 2)
            for y in range(3):  # small-loop(axis 1)
                for x in range(2):  # small-loop(axis 0)
                    values.append(((x * 3 + y) * 4 + z) * 2 + c)
    var path = d + "/c.nii.gz"
    write_bytes(path, _nifti([2, 3, 4, 2], NII_INT16, values, True))
    var a = _read(String("read_image"), path, -1).get(String("array"))
    require(len(a) == 48, "a 4-D NIfTI is not 4 x 2 x 2 x 3 values")
    for z in range(4):  # small-loop(slices)
        for c in range(2):  # small-loop(channels)
            for x in range(2):  # small-loop(rows)
                for y in range(3):  # small-loop(columns)
                    require(a[((z * 2 + c) * 2 + x) * 3 + y] == Float64(((x * 3 + y) * 4 + z) * 2 + c),
                            "a 4-D NIfTI is not transpose(2, 3, 0, 1)")


def _mask_labels(d: String) raises:
    # labels[x, y, z] = [[[0, 1], [2, 1]], [[1, 1], [0, 2]]]
    var c_order: List[Int] = [0, 1, 2, 1, 1, 1, 0, 2]
    var file = List[Int]()
    for z in range(2):  # small-loop(axis 2)
        for y in range(2):  # small-loop(axis 1)
            for x in range(2):  # small-loop(axis 0)
                file.append(c_order[(x * 2 + y) * 2 + z])
    var path = d + "/m.nii.gz"
    write_bytes(path, _nifti([2, 2, 2], NII_UINT8, file, True))
    var out = _read(String("read_mask"), path, 0)
    var a = out.get(String("array"))
    require(len(a) == 8, "the mask is not (2, 2, 2)")
    for i in range(8):  # small-loop(voxels)
        require(a[i] == Float64(c_order[i]), "the mask's labels changed at " + String(i))
    var dtype = out.text(String("dtype"))
    require(len(dtype) == 0 or not dtype[0].startswith("float"), "the mask reads as a float dtype")


# ---- DICOM files


def _el(mut dst: List[UInt8], group: Int, element: Int, vr: String, var value: List[UInt8]):
    """One explicit VR little-endian element (medimage_formats_check.mojo `_el`; the buffer is `dst`, never a
    parameter named `out`: AGENTS.md part 6)."""
    if len(value) % 2 == 1:
        value.append(UInt8(0) if vr == "UI" or vr == "OB" or vr == "OW" or vr == "US" else UInt8(32))
    put_le(dst, UInt64(group), 2)
    put_le(dst, UInt64(element), 2)
    var vb = vr.as_bytes()
    dst.append(vb[0])
    dst.append(vb[1])
    if vr == "OB" or vr == "OW" or vr == "SQ" or vr == "UN" or vr == "UT":
        put_le(dst, 0, 2)
        put_le(dst, UInt64(len(value)), 4)
    else:
        put_le(dst, UInt64(len(value)), 2)
    dst.extend(value^)


def _us(v: Int) -> List[UInt8]:
    var out = List[UInt8]()
    put_le(out, UInt64(v & 0xFFFF), 2)
    return out^


def _slice(pixels: List[Int], rows: Int, cols: Int, z: Int, series: String, instance: String, slope: String,
           intercept: String) -> List[UInt8]:
    """A CT slice (Explicit VR Little Endian), signed int16 pixels, orientation (1, 0, 0, 0, 1, 0), position z,
    spacing (0.5, 0.75), thickness 2, the given rescale (the old `dicom_series`)."""
    var meta = List[UInt8]()
    var version = List[UInt8]()
    version.append(UInt8(0))
    version.append(UInt8(1))
    _el(meta, 0x0002, 0x0001, "OB", version^)
    _el(meta, 0x0002, 0x0002, "UI", text_bytes("1.2.840.10008.5.1.4.1.1.2"))
    _el(meta, 0x0002, 0x0003, "UI", text_bytes(instance))
    _el(meta, 0x0002, 0x0010, "UI", text_bytes("1.2.840.10008.1.2.1"))
    var head = List[UInt8](length=128, fill=UInt8(0))
    head.extend(text_bytes("DICM"))
    var length = List[UInt8]()
    put_le(length, UInt64(len(meta)), 4)
    _el(head, 0x0002, 0x0000, "UL", length^)
    head.extend(meta^)
    var out = List[UInt8]()
    _el(out, 0x0008, 0x0008, "CS", text_bytes("ORIGINAL\\PRIMARY"))
    _el(out, 0x0008, 0x0016, "UI", text_bytes("1.2.840.10008.5.1.4.1.1.2"))
    _el(out, 0x0008, 0x0018, "UI", text_bytes(instance))
    _el(out, 0x0008, 0x0060, "CS", text_bytes("CT"))
    _el(out, 0x0018, 0x0050, "DS", text_bytes("2"))
    _el(out, 0x0020, 0x000E, "UI", text_bytes(series))
    _el(out, 0x0020, 0x0011, "IS", text_bytes("1"))
    _el(out, 0x0020, 0x0032, "DS", text_bytes("0\\0\\" + String(z)))
    _el(out, 0x0020, 0x0037, "DS", text_bytes("1\\0\\0\\0\\1\\0"))
    _el(out, 0x0028, 0x0002, "US", _us(1))
    _el(out, 0x0028, 0x0004, "CS", text_bytes("MONOCHROME2"))
    _el(out, 0x0028, 0x0010, "US", _us(rows))
    _el(out, 0x0028, 0x0011, "US", _us(cols))
    _el(out, 0x0028, 0x0030, "DS", text_bytes("0.5\\0.75"))
    _el(out, 0x0028, 0x0100, "US", _us(16))
    _el(out, 0x0028, 0x0101, "US", _us(16))
    _el(out, 0x0028, 0x0102, "US", _us(15))
    _el(out, 0x0028, 0x0103, "US", _us(1))
    _el(out, 0x0028, 0x1052, "DS", text_bytes(intercept))
    _el(out, 0x0028, 0x1053, "DS", text_bytes(slope))
    var px = List[UInt8]()
    for i in range(len(pixels)):  # small-loop(pixels)
        put_le(px, UInt64(pixels[i] & 0xFFFF), 2)
    _el(out, 0x7FE0, 0x0010, "OW", px^)
    head.extend(out^)
    return head^


def _rescale(d: String) raises:
    var px: List[Int] = [0, 1, 2, 3]
    write_bytes(d + "/s0.dcm", _slice(px, 2, 2, 0, String("1.2.3.4.1"), String("1.2.3.4.1.1"), String("2"),
                                      String("-10")))
    var keys = one_key(String("source"))
    var paths: List[String] = [d + "/s0.dcm"]
    var a = call(String("adapters.medimage.read_image"), keys, one_value(named_texts(paths)), List[String](),
                 List[FunctionArray]()).get(String("array"))
    var want: List[Float64] = [-10.0, -8.0, -6.0, -4.0]
    require(same_f64(a, want), "the DICOM rescale is not slope 2, intercept -10")


def _two_series(d: String) raises:
    var px: List[Int] = [0, 0, 0, 0]
    write_bytes(d + "/a.dcm", _slice(px, 2, 2, 0, String("1.2.3.4.1"), String("1.2.3.4.1.1"), String("1"), String("0")))
    write_bytes(d + "/b.dcm", _slice(px, 2, 2, 2, String("1.2.3.4.2"), String("1.2.3.4.2.1"), String("1"), String("0")))
    var paths: List[String] = [d + "/a.dcm", d + "/b.dcm"]
    expect_words(call_refusal(String("adapters.medimage.read_image"), one_key(String("source")),
                              one_value(named_texts(paths)), List[String](), List[FunctionArray]()),
                 "more than one series", "files of two series")


# ---- UNet predict_labels


def _unet_labels() raises:
    var keys: List[String] = ["in_channels", "out_channels", "size", "depth", "base_channels", "numeric_mode"]
    var values = List[SchemaValue]()
    values.append(named_int(1))
    values.append(named_int(2))
    values.append(named_int(8))
    values.append(named_int(1))
    values.append(named_int(4))
    values.append(named_text("identical"))
    var net = made(String("UNet"), keys, values)
    # (audit w685a: configure(DiceCELoss(), optim.Adam(lr=1e-3)), the object form; was the strings dice_ce, adam)
    configure_objects(net, String("DiceCELoss"), String("Adam"), 1e-3, False)
    var x = pseudo(2 * 64, 200)
    var masks = List[Float32](length=2 * 2 * 64, fill=0.0)
    for i in range(2):  # small-loop(images)
        for p in range(64):  # small-loop(pixels): one_hot(X > 0, 2)
            var c = 1 if x[i * 64 + p] > Float32(0.0) else 0
            masks[(i * 2 + c) * 64 + p] = 1.0
    var fk: List[String] = ["epochs", "batch_size", "seed"]
    var fv = List[SchemaValue]()
    fv.append(named_int(1))
    fv.append(named_int(2))
    fv.append(named_int(0))
    net.fit(f32_matrix(x, 2, 64, "X"), f32_matrix(masks, 2, 128, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN, fk, fv)
    _ = len(masks)  # y of the fit above; freed at its last named use otherwise (AGENTS.md part 6)
    var logits = List[Float32](length=2 * 128, fill=0.0)
    _ = net.apply(MEMBER_OP_PREDICT, f32_matrix(x, 2, 64, "X"), MemberMatrix(Int(logits.unsafe_ptr()), 2, 128, MEMBER_F32))
    var args = List[NdArg]()
    args.append(NdArg(Int(x.unsafe_ptr()), ints4(2, 1, 8, 8), MEMBER_F32))
    var words = List[Int64]()
    var r = admit_flags(net, MEMBER_OP_TRANSFORM, 126, List[String](), List[SchemaValue](), args, List[Bool](), words)
    _ = len(x)
    require(r.field_count() > 0 and r.dtype_of(r.name_at(0)) == MEMBER_I32 and r.count_of(r.name_at(0)) == 2 * 64,
            "predict_labels is not int32 (2, 8, 8)")
    var labels = r.ints(r.name_at(0))
    for i in range(2):  # small-loop(images)
        for p in range(64):  # small-loop(pixels)
            var k = labels[i * 64 + p]
            require(k >= 0 and k < 2, "a label outside the two channels")
            for j in range(2):  # small-loop(channels)
                require(logits[(i * 2 + k) * 64 + p] >= logits[(i * 2 + j) * 64 + p],
                        "a pixel's label is not a channel of the largest logit")
    var dense = made(String("Sequential"), List[String](), List[SchemaValue]())
    # (lane w690: linear(out_features), PyTorch's name; was units=)
    _ = dense.call_named(MEMBER_OP_TRANSFORM, 0, MemberMatrix(), MemberMatrix(), MemberMatrix(),
                         one_key(String("out_features")), one_value(named_int(2)), MemberMatrix(), MemberMatrix())
    configure_objects(dense, String("MSELoss"), String("Adam"), 1e-3, False)  # (audit w685a: was loss='mse')
    var rows = List[Float32](length=12, fill=0.0)
    var targets = List[Float32](length=8, fill=0.0)
    dense.fit(f32_matrix(rows, 4, 3, "X"), f32_matrix(targets, 4, 2, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN, fk, fv)
    _ = len(targets)  # y of the fit above (part 6)
    var dargs = List[NdArg]()
    dargs.append(nd_f32(rows, ints2(4, 3)))
    var problem = String("")
    try:
        _ = admit_flags(dense, MEMBER_OP_TRANSFORM, 126, List[String](), List[SchemaValue](), dargs, List[Bool](), words)
    except error:
        problem = String(error)
    _ = len(rows)
    expect_words(problem, "segmentation model", "predict_labels of a dense model")


# ---- read_pairs


def _pairs(images: List[String], masks: List[String]) raises -> FunctionOutputs:
    var keys: List[String] = ["images", "masks", "classes"]
    var values = List[SchemaValue]()
    values.append(named_texts(images))
    values.append(named_texts(masks))
    values.append(named_int(2))
    return call(String("adapters.medimage.read_pairs"), keys, values, List[String](), List[FunctionArray]())


def _pairs_refusal(images: List[String], masks: List[String]) -> String:
    try:
        var r = _pairs(images, masks)
        _ = len(r.names)
    except problem:
        return String(problem)
    return String("")


def _read_pairs(d: String) raises:
    var label_file = List[Int]()
    for z in range(4):  # small-loop(axis 2)
        for y in range(3):  # small-loop(axis 1)
            for x in range(2):  # small-loop(axis 0)
                label_file.append(((x * 3 + y) * 4 + z) % 2)
    var vol = _c_volume(2, 3, 4)
    write_bytes(d + "/i1.nii.gz", _nifti([2, 3, 4], NII_INT16, vol, True))
    write_bytes(d + "/i2.nii.gz", _nifti([2, 3, 4], NII_INT16, vol, True))
    write_bytes(d + "/m1.nii.gz", _nifti([2, 3, 4], NII_UINT8, label_file, True))
    write_bytes(d + "/m2.nii.gz", _nifti([2, 3, 4], NII_UINT8, label_file, True))
    var images: List[String] = [d + "/i1.nii.gz", d + "/i2.nii.gz"]
    var masks: List[String] = [d + "/m1.nii.gz", d + "/m2.nii.gz"]
    var both = _pairs(images, masks)
    var x = both.get(String("X"))
    var y = both.get(String("masks"))
    require(len(x) == 8 * 6 and len(y) == 8 * 2 * 6, "read_pairs is not X (8, 1, 2, 3), masks (8, 2, 2, 3)")
    for z in range(4):  # small-loop(slices)
        for c in range(2):  # small-loop(classes)
            for a in range(2):  # small-loop(rows)
                for b in range(3):  # small-loop(columns)
                    var want = 1.0 if ((a * 3 + b) * 4 + z) % 2 == c else 0.0
                    require(y[((z * 2 + c) * 2 + a) * 3 + b] == want, "the masks are not the labels' slices one-hot")
    # lane w923a: the files are read and the masks laid out on the CPU: a GPU library says so in one warning, the CPU
    # library in none. The library's own `vendor` answers the JSON text "cpu" or a GPU's word (its second and third byte)
    var word = call(String("vendor"), List[String](), List[SchemaValue](), List[String](), List[FunctionArray]()).get(
        String("value"))
    var on_cpu = len(word) == 5 and word[1] == 99.0 and word[2] == 112.0
    var said = 0
    for k in range(len(both.notices)):  # small-loop(the call's warnings: one at most)
        if both.notices[k].find("mojolearn adapters.medimage.read_pairs: ") >= 0 and both.notices[k].find(
                "ran on the CPU for this GPU request") >= 0:
            said += 1
    require(said == (0 if on_cpu else 1), "read_pairs gave " + String(said) + " warnings of where it ran")
    var one_i: List[String] = [d + "/i1.nii.gz"]
    var one_m: List[String] = [d + "/m1.nii.gz"]
    var one = _pairs(one_i, one_m)
    var ox = one.get(String("X"))
    var oy = one.get(String("masks"))
    require(len(ox) == 24 and len(oy) == 48, "one pair is not four slices")
    for i in range(24):  # small-loop(values)
        require(ox[i] == x[i], "one pair's X is not the first half")
    for i in range(48):  # small-loop(values)
        require(oy[i] == y[i], "one pair's masks are not the first half")
    expect_words(_pairs_refusal(images, one_m), "one mask per image", "two images and one mask")
    var small = List[Int]()
    for z in range(4):  # small-loop(axis 2)
        for yy in range(2):  # small-loop(axis 1)
            for xx in range(2):  # small-loop(axis 0)
                small.append(((xx * 3 + yy) * 4 + z) % 2)
    write_bytes(d + "/small.nii.gz", _nifti([2, 2, 4], NII_UINT8, small, True))
    var small_m: List[String] = [d + "/small.nii.gz"]
    expect_words(_pairs_refusal(one_i, small_m), "slices of shape", "a mask of other slices")


# ---- write_mask, write_nifti and write_dicom, given the image a read returned (its `geometry` output)


def geometry(image: FunctionOutputs) raises -> FunctionArray:
    """The read's `geometry` output as the uint8 array a writer takes as `like` (what every language gives back; Python
    gives the MedicalImage itself, read at that field)."""
    var words = image.get(String("geometry"))
    var data = List[UInt8](capacity=len(words))
    for i in range(len(words)):  # small-loop(the field's few hundred bytes)
        data.append(UInt8(Int(words[i])))
    var n = len(data)
    return FunctionArray.u8(data^, n, 0)


def _write(function: String, labels: List[Int32], shape: List[Int], like: FunctionArray, keys: List[String],
           values: List[SchemaValue]) raises -> FunctionOutputs:
    var rows = shape[0]
    var cols = len(labels) // max(rows, 1)
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.i32(labels.copy(), rows, cols).with_shape(shape))
    arrays.append(like.copy())
    var array_keys: List[String] = ["labels", "like"]
    return call(String("adapters.medimage.") + function, keys, values, array_keys, arrays)


def _write_refusal(function: String, labels: List[Int32], shape: List[Int], like: FunctionArray, keys: List[String],
                   values: List[SchemaValue]) -> String:
    try:
        var r = _write(function, labels, shape, like, keys, values)
        _ = len(r.names)
    except problem:
        return String(problem)
    return String("")


def _nifti_write(d: String) raises:
    var image = d + "/image.nii"
    write_bytes(image, _nifti([2, 3, 4], NII_INT16, _c_volume(2, 3, 4), False))
    var image_read = _read(String("read_image"), image, -1)
    var like = geometry(image_read)
    # labels (4, 2, 3): slice z, row x, column y, as read_image(slice_axis=2) answered the image
    var labels = List[Int32]()
    for z in range(4):  # small-loop(slices)
        for x in range(2):  # small-loop(rows)
            for y in range(3):  # small-loop(columns)
                labels.append(Int32((z + x + y) % 3))
    var shape: List[Int] = [4, 2, 3]
    var target = d + "/seg.nii.gz"
    var keys: List[String] = ["destination", "dtype"]
    var values = List[SchemaValue]()
    values.append(named_text(target))
    values.append(named_text("int16"))
    var written = _write(String("write_mask"), labels, shape, like, keys, values).text(String("written"))
    require(len(written) == 1 and written[0] == target, "write_mask did not answer the file it wrote")
    var back = _read(String("read_mask"), target, -1)
    var got = back.get(String("array"))
    require(len(got) == len(labels), "the written mask is not (4, 2, 3)")
    for i in range(len(labels)):  # small-loop(voxels)
        require(got[i] == Float64(labels[i]), "the written mask's label changed at " + String(i))
    require(same_f64(back.get(String("affine")), image_read.get(String("affine"))), "the written mask lost the image's affine")
    var stored = back.text(String("dtype"))
    require(len(stored) == 1 and stored[0] == "int16", "write_mask's dtype='int16' is not the stored type")
    # write_nifti's own default dtype is 'uint8'
    var plain = d + "/plain.nii"
    var written2 = _write(String("write_nifti"), labels, shape, like, one_key(String("path")),
                          one_value(named_text(plain))).text(String("path"))
    require(len(written2) == 1 and written2[0] == plain, "write_nifti did not answer its path")
    var stored2 = _read(String("read_mask"), plain, -1).text(String("dtype"))
    require(len(stored2) == 1 and stored2[0] == "uint8", "write_nifti's default dtype is not uint8")
    expect_words(_write_refusal(String("write_dicom"), labels, shape, like, one_key(String("directory")),
                                one_value(named_text(d + "/nope"))),
                 "needs an image read from a DICOM series", "write_dicom of a NIfTI image")
    var opt_keys: List[String] = ["destination", "series_description"]
    var opt_values = List[SchemaValue]()
    opt_values.append(named_text(d + "/nope.nii"))
    opt_values.append(named_text("x"))
    expect_words(_write_refusal(String("write_mask"), labels, shape, like, opt_keys, opt_values),
                 "unexpected keyword argument 'series_description'", "write_mask(series_description=) of a NIfTI image")
    var bytes3: List[UInt8] = [1, 2, 3]
    expect_words(_write_refusal(String("write_mask"), labels, shape, FunctionArray.u8(bytes3^, 3, 0),
                                one_key(String("destination")), one_value(named_text(d + "/nope.nii"))),
                 "like is the MedicalImage read_image or read_mask returned", "write_mask of three bytes as like")


def _dicom_write(d: String) raises:
    var px0: List[Int] = [0, 1, 2, 3]
    var px1: List[Int] = [4, 5, 6, 7]
    write_bytes(d + "/s0.dcm", _slice(px0, 2, 2, 0, String("1.2.3.4.1"), String("1.2.3.4.1.1"), String("1"),
                                      String("0")))
    write_bytes(d + "/s1.dcm", _slice(px1, 2, 2, 2, String("1.2.3.4.1"), String("1.2.3.4.1.2"), String("1"),
                                      String("0")))
    var paths: List[String] = [d + "/s0.dcm", d + "/s1.dcm"]
    var image_read = call(String("adapters.medimage.read_image"), one_key(String("source")), one_value(named_texts(paths)),
                    List[String](), List[FunctionArray]())
    var like = geometry(image_read)
    var labels: List[Int32] = [0, 1, 2, 3, 3, 2, 1, 0]
    var shape: List[Int] = [2, 2, 2]
    var keys: List[String] = ["destination", "series_description"]
    var values = List[SchemaValue]()
    values.append(named_text(d + "/seg"))
    values.append(named_text("labels of the test"))
    var written = _write(String("write_mask"), labels, shape, like, keys, values).text(String("written"))
    require(len(written) == 2, "write_mask of a two-slice series did not answer two files")
    var back = call(String("adapters.medimage.read_mask"), one_key(String("source")), one_value(named_texts(written)),
                    List[String](), List[FunctionArray]()).get(String("array"))
    require(len(back) == 8, "the written series is not (2, 2, 2)")
    for i in range(8):  # small-loop(pixels)
        require(back[i] == Float64(labels[i]), "the written series' label changed at " + String(i))
    var opt_keys: List[String] = ["destination", "dtype"]
    var opt_values = List[SchemaValue]()
    opt_values.append(named_text(d + "/seg2"))
    opt_values.append(named_text("int16"))
    expect_words(_write_refusal(String("write_mask"), labels, shape, like, opt_keys, opt_values),
                 "unexpected keyword argument 'dtype'", "write_mask(dtype=) of a DICOM series")
    expect_words(_write_refusal(String("write_nifti"), labels, shape, like, one_key(String("path")),
                                one_value(named_text(d + "/nope.nii"))),
                 "needs an image read from a NIfTI file", "write_nifti of a DICOM series")


def medimage_case(index: Int) raises:
    if index == 5:
        _unet_labels()
        return
    var d = scratch_dir(String("medimage") + String(index))
    try:
        if index == 0:
            _slice_axis(d)
        elif index == 1:
            _four_d(d)
        elif index == 2:
            _mask_labels(d)
        elif index == 3:
            _rescale(d)
        elif index == 4:
            _two_series(d)
        elif index == 6:
            _read_pairs(d)
        elif index == 7:
            _nifti_write(d)
        else:
            _dicom_write(d)
    except error:
        drop_dir(d + "/seg")  # the series case 8 writes (drop_dir removes one level)
        drop_dir(d)
        raise error^
    drop_dir(d + "/seg")
    drop_dir(d)


def run_checks() raises:
    check_cases_serial("parity_a medimage", PARITY_MEDIMAGE_CASES, medimage_case)


def test_medical_image_files() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
