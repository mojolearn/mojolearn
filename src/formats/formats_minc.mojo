# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MINC1 AND MINC2 IN CORE (lane hdf5, 2026-12-07; brief item 2): what nibabel.load read for a `.mnc` file through
its Minc1Image (NetCDF classic, nibabel/minc1.py) and Minc2Image (HDF5, nibabel/minc2.py), Python-free, on the core's
own readers (core/netcdf_read.mojo, core/hdf5_*.mojo). The same seven medical-image functions read it
(medimg/formats_load.mojo picks the class by the file's first bytes, as nibabel's sniff: b'CDF' and the version 1, 2 or 5
(nibabel takes 1 alone) MINC1, b'\\x89HDF' MINC2; a `.mnc.gz` file is inflated first).

THE IMAGE: MINC2 the dataset /minc-2.0/image/0/image, its dimension names its `dimorder` attribute (split at ',',
  cut to its rank; none: no dimensions), each dimension the dataset /minc-2.0/dimensions/<name>; MINC1 the variable
  `image`, its dimensions the variable's, each dimension the variable of that name. A dimension's `spacing` must be
  "regular__" (else nibabel's "Irregular spacing not supported"; none: nibabel's AttributeError).
THE ARRAY: the image's shape and C order (nibabel's array: h5py's / scipy's, unchanged). An integer image is
  normalised as Minc1File._normalize: clip(raw, valid_range) then * slope + inter in float64, where for each
  position of image-max / image-min (over the image's first one or two dimensions, which their own dimensions must
  be) slope = (imax - imin) / (dmax - dmin), inter = imin - dmin * slope; valid_range the image's attribute (MINC2:
  its `valid_range` attribute; MINC1: the variable's), else the stored type's full range (refused when outside it:
  "Valid range outside input data type range"). A floating-point image is returned as stored. MINC1's integer types
  take their signedness from `signtype` ("unsigned" / "signed__"), as nibabel's _dt_dict.
THE GEOMETRY: the affine is nibabel's get_affine (medimg/formats_orient.mojo mi_minc_affine: the three spatial
  dimensions - names ending in "space" - in the image's order, each one's direction_cosines (default x [1, 0, 0],
  y [0, 1, 0], z [0, 0, 1]), step (default 1) and start (default 0)); anything but three spatial dimensions is
  nibabel's MincError "Image does not have 3 spatial dimensions". The zooms: |step| of every dimension (1 without
  one); the orientation: aff2axcodes (RAS+).
THE ONE VOXEL SOURCE: the values are written once, in parallel over the image's elements, into the NiftiFile body as
  float64 words (float32 for a float32 or float16 image), in the Fortran order of the SAME axes (element (i0, i1, i2)
  at i0 + d0 i1 + d0 d1 i2), so nifti_volume / nifti_fill slice it as they slice every volume (the array nibabel
  returns, cut along slice_axis). `header` holds the five bytes "MINC1" / "MINC2" (formats_write's source class:
  a NIfTI header converted from it is a fresh one, as nibabel's from_header of a MincHeader).
WRITE: nibabel writes no MINC file; write_nifti's targets are unchanged (a `.mnc` target is nibabel's
  "Cannot work out file type").

CARE: once per file: one read (one inflate for `.mnc.gz`), one header / object parse, the image's chunks inflated in
parallel (core/hdf5_data.mojo), one parallel pass writing every voxel. State: none."""
from core.checked_size import checked_mul
from core.memory_room import memory_room
from std.math import isfinite
# contraction census (lane w95-census-d, 2026-12-14; cpc1-0018: _scaling 1/0, _volume 1/0 through mi_minc_affine, and
# its voxel task 1/0): the products that feed an add or a subtract are pinned (two roundings, numpy's); bits change on
# every column together (host code)
from checks.numerics import pinned_mul_f64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from formats.hdf5_file import H5File, H5_UNDEF, h5_from_bytes, H5T_FIXED, H5T_FLOAT
from formats.hdf5_read import H5Object, H5Attr, h5_object, h5_path, h5_attributes, h5_find_attr
from formats.hdf5_data import H5Data, h5_read_data, h5_attr_data, h5_f64_values, h5_texts, h5_is_text, h5_element_f64
from formats.netcdf_read import (
    NcFile, NcVar, NcAttr, nc_from_bytes, nc_attr_index, nc_runs, nc_gathered, nc_type_size, NC_BYTE, NC_CHAR, NC_SHORT,
    NC_INT, NC_FLOAT, NC_DOUBLE, NC_INT64,
)
from formats.formats_io import mi_file_unzipped, mi_ends_with, mi_text_bytes
from formats.formats_nifti import NiftiFile, NII_FLOAT32, NII_FLOAT64
from formats.formats_orient import mi_minc_affine

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def minc_is_path(path: String) -> Bool:
    return mi_ends_with(path, ".mnc") or mi_ends_with(path, ".mnc.gz")


struct _Minc(Movable):
    """What both MINC readers find before the voxels (module note): the image's shape, its dimensions' names and
    geometry, the element's form, and the normalisation."""
    var dims: List[Int]
    var names: List[String]
    var steps: List[Float64]
    var has_step: List[Bool]
    var starts: List[Float64]
    var cosines: List[Float64]
    var has_cosines: List[Bool]
    var size: Int
    var big: Bool
    var is_float: Bool
    var signed: Bool
    var scaled: Bool
    var dmin: Float64
    var dmax: Float64
    var nscales: Int
    var slopes: List[Float64]
    var inters: List[Float64]

    def __init__(out self):
        self.dims = List[Int]()
        self.names = List[String]()
        self.steps = List[Float64]()
        self.has_step = List[Bool]()
        self.starts = List[Float64]()
        self.cosines = List[Float64]()
        self.has_cosines = List[Bool]()
        self.size = 0
        self.big = False
        self.is_float = False
        self.signed = False
        self.scaled = False
        self.dmin = 0.0
        self.dmax = 0.0
        self.nscales = 0
        self.slopes = List[Float64]()
        self.inters = List[Float64]()

    def add_dim(mut self, var name: String, step: Float64, has_step: Bool, start: Float64, cosines: List[Float64]):
        self.names.append(name^)
        self.steps.append(step)
        self.has_step.append(has_step)
        self.starts.append(start)
        for k in range(3):  # small-loop(the direction cosines)
            self.cosines.append(cosines[k] if len(cosines) == 3 else 0.0)
        self.has_cosines.append(len(cosines) == 3)


def _mincerror(text: String) -> Error:
    return Error("ValueError: nibabel.minc1.MincError: " + text)


def _type_range(size: Int, signed: Bool) -> Tuple[Float64, Float64]:
    """numpy's iinfo(dtype).min / .max."""
    if signed:
        var half = Float64(1 << (8 * size - 1)) if size < 8 else 9223372036854775808.0
        return (-half, half - 1.0)
    var top = Float64((1 << (8 * size)) - 1) if size < 8 else 18446744073709551615.0
    return (0.0, top)


def _scaling(mut m: _Minc, valid: List[Float64], has_valid: Bool, max_names: List[String], min_names: List[String],
             imax: List[Float64], imin: List[Float64]) raises:
    """Minc1File._normalize's words for an integer image (module note, THE ARRAY)."""
    if m.is_float:
        return
    var same = len(max_names) == len(min_names)
    if same:
        for k in range(len(max_names)):  # small-loop(the scale dimensions)
            if max_names[k] != min_names[k]:
                same = False
    if not same:
        raise _mincerror("\"image-max\" and \"image-min\" do not have the same dimensions")
    var nscales = len(max_names)
    if nscales > 2:
        raise _mincerror("More than two scaling dimensions")
    for k in range(nscales):  # small-loop(the scale dimensions)
        if k >= len(m.names) or max_names[k] != m.names[k]:
            raise _mincerror("image-max and image dimensions do not match")
    var info = _type_range(m.size, m.signed)
    var dmin = info[0]
    var dmax = info[1]
    if has_valid:
        if len(valid) < 2:
            raise Error("IndexError: index 1 is out of bounds for axis 0 with size " + String(len(valid)))
        if valid[0] < info[0] or valid[1] > info[1]:
            raise Error("ValueError: Valid range outside input data type range")
        dmin = valid[0]
        dmax = valid[1]
    var slots = 1
    for k in range(nscales):  # small-loop(the scale dimensions)
        slots *= m.dims[k]
    if len(imax) != slots or len(imin) != slots:
        raise Error("ValueError: operands could not be broadcast together: image-max holds " + String(len(imax))
            + " values for " + String(slots) + " scale positions")
    m.scaled = True
    m.dmin = dmin
    m.dmax = dmax
    m.nscales = nscales
    for s in range(slots):  # small-loop(the scale positions: one per slice at most)
        var slope = (imax[s] - imin[s]) / (dmax - dmin)
        m.slopes.append(slope)
        m.inters.append(imin[s] - pinned_mul_f64(dmin, slope))


def _volume(path: String, m: _Minc, src: Int, tag: String) raises -> NiftiFile:
    """The one voxel source (module note): the geometry, then every element written once in parallel."""
    var spatial = List[Int]()
    for k in range(len(m.names)):  # small-loop(the image's dimensions)
        if mi_ends_with(m.names[k], "space"):
            spatial.append(k)
    if len(spatial) != 3:
        raise _mincerror("Image does not have 3 spatial dimensions")
    var cos = List[Float64]()
    var steps = List[Float64]()
    var starts = List[Float64]()
    for i in range(3):  # small-loop(the spatial dimensions)
        var k = spatial[i]
        if m.has_cosines[k]:
            for r in range(3):  # small-loop(the cosines)
                cos.append(m.cosines[3 * k + r])
        else:
            var name = m.names[k].copy()
            if name != "xspace" and name != "yspace" and name != "zspace":
                raise Error("KeyError: '" + name + "'")
            cos.append(1.0 if name == "xspace" else 0.0)
            cos.append(1.0 if name == "yspace" else 0.0)
            cos.append(1.0 if name == "zspace" else 0.0)
        steps.append(m.steps[k] if m.has_step[k] else 1.0)
        starts.append(m.starts[k])
    var f = NiftiFile()
    f.pair = True
    f.big = False
    f.offset = 0
    f.dims = m.dims.copy()
    f.affine = mi_minc_affine(cos, steps, starts)
    # SAFE INPUT (w462, 2026-12-17): a MINC2 `dimorder` may name fewer dimensions than the image has (nibabel's
    # get_zooms then gives one zoom per NAMED dimension); `steps` / `has_step` hold one entry per name, so the loop
    # stops at the names (it ran to the image's rank and read past them)
    for k in range(min(len(m.dims), len(m.names), 7)):  # small-loop(get_zooms: |step| of every named dimension)
        f.pixdim[k + 1] = abs(m.steps[k]) if m.has_step[k] else 1.0
    f.head = mi_text_bytes(tag)
    f.header_len = len(f.head)
    var wide = m.scaled or (m.is_float and m.size == 8)
    f.datatype = NII_FLOAT64 if wide else NII_FLOAT32
    var n = 1
    for k in range(len(m.dims)):  # small-loop(the image's axes)
        n *= m.dims[k]
    var item = 8 if wide else 4
    var rank = len(m.dims)
    if rank > 4:
        # nibabel reads any rank, and read_image / read_mask take a volume or a volume with channels: the shape goes on
        # as every other format's does, and `nifti_volume` refuses it in the one wording ("expected a 2-D or 3-D
        # volume ...; got shape") before a voxel is asked for. The index split below holds four axes
        return f^
    var nbytes = checked_mul(n, item, "a MINC volume's bytes")
    if not memory_room(nbytes):  # (a MINC2 image without stored chunks is its dimensions alone)
        raise Error("MemoryError: " + path + ": unable to allocate " + String(nbytes) + " bytes for the volume")
    f.body = List[UInt8](unsafe_uninit_length=max(nbytes, 1))  # unfilled: the pass writes every voxel
    if n == 0:
        return f^
    var dst = Int(f.body.unsafe_ptr())
    # C order (input) -> Fortran order of the same axes (output): the input strides and the output strides
    var cdims = List[Int](length=4, fill=1)
    for k in range(rank):  # small-loop(the image's axes)
        cdims[k] = m.dims[k]
    var inner = 1
    for k in range(m.nscales, rank):  # small-loop(the axes under one scale position)
        inner *= m.dims[k]
    var d0 = cdims[0]
    var d1 = cdims[1]
    var d2 = cdims[2]
    var d3 = cdims[3]
    var size = m.size
    var big = m.big
    var is_float = m.is_float
    var signed = m.signed
    var scaled = m.scaled
    var dmin = m.dmin
    var dmax = m.dmax
    var slopes_at = Int(m.slopes.unsafe_ptr())
    var inters_at = Int(m.inters.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(worker: Int) {imm chunk, imm n, imm src, imm dst, imm rank, imm d0, imm d1, imm d2, imm d3, imm size,
                           imm big, imm is_float, imm signed, imm scaled, imm dmin, imm dmax, imm inner, imm slopes_at,
                           imm inters_at, imm wide}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        for j in range(begin, end):
            # the element's index along each axis (C order: the last axis fastest)
            var rest = j
            var i3 = 0
            var i2 = 0
            var i1 = 0
            if rank == 4:
                i3 = rest % d3
                rest //= d3
            if rank >= 3:
                i2 = rest % d2
                rest //= d2
            if rank >= 2:
                i1 = rest % d1
                rest //= d1
            var i0 = rest
            var e = i0 + d0 * (i1 + d1 * (i2 + d2 * i3))
            var v = h5_element_f64(src + j * size, size, big, is_float, signed)
            if scaled:
                var s = j // inner
                var c = min(max(v, dmin), dmax)
                # contraction census (closure$_volume::task 1/0): the pinned product, then the add (numpy's
                # clip * slope + inter); one instruction, the loop scatters to e and is not vectorized
                var y = pinned_mul_f64(c, _F64P(unsafe_from_address=slopes_at)[unsafe_offset=s])
                v = y + _F64P(unsafe_from_address=inters_at)[unsafe_offset=s]
            if wide:
                _F64P(unsafe_from_address=dst)[unsafe_offset=e] = v
            else:
                _F32P(unsafe_from_address=dst)[unsafe_offset=e] = Float32(v)

    host_parallelize(task, tasks)
    _ = m.slopes.unsafe_ptr()
    _ = m.inters.unsafe_ptr()
    _ = f.body.unsafe_ptr()
    return f^


def minc_open(path: String) raises -> NiftiFile:
    """The MINC file at `path` (module note): MINC1 or MINC2 by its first bytes."""
    var data = mi_file_unzipped(path)
    # (nibabel sniffs version 1 alone; the same MINC1 variables in a file of version 2 or 5 are read here too)
    if len(data) >= 4 and data[0] == 67 and data[1] == 68 and data[2] == 70 and (data[3] == 1 or data[3] == 2 or data[3] == 5):
        return _minc1(path, data^)
    if len(data) >= 4 and data[0] == 0x89 and data[1] == 72 and data[2] == 68 and data[3] == 70:
        return _minc2(path, data^)
    raise Error("ValueError: Cannot work out file type of \"" + path + "\"")


# ---- MINC2 (HDF5)


def _h5_text(f: H5File, attrs: List[H5Attr], k: Int) raises -> String:
    var d = h5_attr_data(f, attrs[k])
    if not h5_is_text(f, attrs[k].type_index):
        raise Error("TypeError: " + f.path + ": attribute '" + attrs[k].name + "' is not a string")
    var texts = h5_texts(f, d, attrs[k].type_index)
    return texts[0].copy() if len(texts) > 0 else String("")


def _h5_numbers(f: H5File, attrs: List[H5Attr], k: Int) raises -> List[Float64]:
    var d = h5_attr_data(f, attrs[k])
    return h5_f64_values(f, d, attrs[k].type_index)


def _first(values: List[Float64]) raises -> Float64:
    """An attribute's first value (step, start): numpy's IndexError for an empty one (audit-dist: `[0]` of an empty
    attribute read past the list)."""
    if len(values) == 0:
        raise Error("IndexError: index 0 is out of bounds for axis 0 with size 0")
    return values[0]


def _dimorder(mut f: H5File, o: H5Object, rank: Int) raises -> List[String]:
    """Minc2File._get_dimensions: the `dimorder` attribute split at ',' and cut to the rank; none: no names."""
    var attrs = h5_attributes(f, o)
    var k = h5_find_attr(attrs, "dimorder")
    var out = List[String]()
    if k < 0:
        return out^
    var text = _h5_text(f, attrs, k)
    var parts = text.split(",")
    for i in range(min(len(parts), rank)):  # small-loop(the dimension names)
        out.append(String(parts[i]))
    return out^


def _h5_need(mut f: H5File, path: String) raises -> H5Object:
    var addr = h5_path(f, path)
    if addr == H5_UNDEF:
        raise Error("KeyError: \"Unable to open object (object '" + path + "' doesn't exist)\"")
    return h5_object(f, addr)


def _minc2(path: String, var data: List[UInt8]) raises -> NiftiFile:
    var f = h5_from_bytes(path, data^)
    var image = _h5_need(f, "/minc-2.0/image/0/image")
    if not image.is_dataset():
        raise Error("TypeError: " + path + ": /minc-2.0/image/0/image is not a dataset")
    var m = _Minc()
    m.dims = image.space.dims.copy()
    var names = _dimorder(f, image, len(m.dims))
    for k in range(len(names)):  # small-loop(the image's dimensions)
        var dim = _h5_need(f, "/minc-2.0/dimensions/" + names[k])
        var attrs = h5_attributes(f, dim)
        var at = h5_find_attr(attrs, "spacing")
        if at < 0:
            raise Error("AttributeError: 'Hdf5Bunch' object has no attribute 'spacing'")
        if _h5_text(f, attrs, at) != "regular__":
            raise Error("ValueError: Irregular spacing not supported")
        var step = 1.0
        var has_step = False
        var start = 0.0
        var cosines = List[Float64]()
        var a = h5_find_attr(attrs, "step")
        if a >= 0:
            step = _first(_h5_numbers(f, attrs, a))
            has_step = True
        a = h5_find_attr(attrs, "start")
        if a >= 0:
            start = _first(_h5_numbers(f, attrs, a))
        a = h5_find_attr(attrs, "direction_cosines")
        if a >= 0:
            cosines = _h5_numbers(f, attrs, a)
        m.add_dim(names[k].copy(), step, has_step, start, cosines)
    var image_max = _h5_need(f, "/minc-2.0/image/0/image-max")
    var image_min = _h5_need(f, "/minc-2.0/image/0/image-min")
    var cls = f.types[image.type_index].cls
    if cls != H5T_FIXED and cls != H5T_FLOAT:
        raise Error("TypeError: " + path + ": a MINC image of HDF5 datatype class " + String(cls))
    m.size = f.types[image.type_index].size
    m.big = f.types[image.type_index].big
    m.is_float = cls == H5T_FLOAT
    m.signed = f.types[image.type_index].signed
    if not m.is_float:
        var attrs = h5_attributes(f, image)
        var v = h5_find_attr(attrs, "valid_range")
        var valid = List[Float64]()
        if v >= 0:
            valid = _h5_numbers(f, attrs, v)
        var max_names = _dimorder(f, image_max, len(image_max.space.dims))
        var min_names = _dimorder(f, image_min, len(image_min.space.dims))
        var mx = h5_read_data(f, image_max, "image-max")
        var mn = h5_read_data(f, image_min, "image-min")
        var imax = h5_f64_values(f, mx, image_max.type_index)
        var imin = h5_f64_values(f, mn, image_min.type_index)
        _scaling(m, valid, v >= 0, max_names, min_names, imax, imin)
    var d = h5_read_data(f, image, "/minc-2.0/image/0/image")
    var out = _volume(path, m, d.address(f), "MINC2")
    _ = d.owned.unsafe_ptr()
    _ = f.data.unsafe_ptr()
    return out^


# ---- MINC1 (NetCDF classic)


def _nc_var(f: NcFile, name: String) raises -> Int:
    var k = f.var_index(name)
    if k < 0:
        raise Error("KeyError: '" + name + "'")
    return k


def _nc_values(f: NcFile, k: Int) raises -> List[Float64]:
    """A variable's values as float64 (image-max / image-min: getValue() of a scalar, .data of an array)."""
    var at = nc_runs(f, f.vars[k])
    var size = nc_type_size(f.vars[k].nc_type)
    var out = List[Float64]()
    for r in range(at.runs):  # small-loop(the records; one run without a record dimension)
        for i in range(at.values):  # small-loop(one value per slice at most)
            out.append(f.number(f.vars[k].nc_type, at.begin + r * at.stride + i * size))
    return out^


def _minc1(path: String, var data: List[UInt8]) raises -> NiftiFile:
    var f = nc_from_bytes(path, data^)
    var ik = _nc_var(f, "image")
    ref image = f.vars[ik]
    var m = _Minc()
    m.dims = f.dims_of(image)
    var names = f.dim_names_of(image)
    for k in range(len(names)):  # small-loop(the image's dimensions)
        var dk = _nc_var(f, names[k])
        ref attrs = f.vars[dk].attrs
        var at = nc_attr_index(attrs, "spacing")
        if at < 0:
            raise Error("AttributeError: 'netcdf_variable' object has no attribute 'spacing'")
        if f.attr_text(attrs[at]) != "regular__":
            raise Error("ValueError: Irregular spacing not supported")
        var step = 1.0
        var has_step = False
        var start = 0.0
        var cosines = List[Float64]()
        var a = nc_attr_index(attrs, "step")
        if a >= 0:
            step = _first(f.attr_numbers(attrs[a]))
            has_step = True
        a = nc_attr_index(attrs, "start")
        if a >= 0:
            start = _first(f.attr_numbers(attrs[a]))
        a = nc_attr_index(attrs, "direction_cosines")
        if a >= 0:
            cosines = f.attr_numbers(attrs[a])
        m.add_dim(names[k].copy(), step, has_step, start, cosines)
    var kmax = _nc_var(f, "image-max")
    var kmin = _nc_var(f, "image-min")
    var t = image.nc_type
    m.size = nc_type_size(t)
    m.big = True
    m.is_float = t == NC_FLOAT or t == NC_DOUBLE
    if t == NC_CHAR:
        raise Error("TypeError: " + path + ": a MINC image of NetCDF characters (numpy's 'S1') is not a number")
    if not m.is_float:
        var signtype = String("signed__" if t == NC_INT64 else "unsigned")
        if t < NC_DOUBLE:  # (the types of the 64-bit data format state their sign themselves)
            var s = nc_attr_index(image.attrs, "signtype")
            if s < 0:
                raise Error("AttributeError: 'netcdf_variable' object has no attribute 'signtype'")
            signtype = f.attr_text(image.attrs[s])
        if signtype == "signed__":
            m.signed = True
        elif signtype != "unsigned":
            raise Error("KeyError: ('" + ("b" if t == NC_BYTE else ("h" if t == NC_SHORT else "i")) + "', '"
                + signtype + "')")
        var v = nc_attr_index(image.attrs, "valid_range")
        var valid = List[Float64]()
        if v >= 0:
            valid = f.attr_numbers(image.attrs[v])
        _scaling(m, valid, v >= 0, f.dim_names_of(f.vars[kmax]), f.dim_names_of(f.vars[kmin]), _nc_values(f, kmax),
                 _nc_values(f, kmin))
    var at = nc_runs(f, image)
    if at.runs > 1:  # an image on the record dimension (one slice, or one frame, a record): its records end to end
        var gathered = nc_gathered(f, image, at)
        f.data = gathered^  # (the header is read: the file's bytes are not needed past this line)
        at.begin = 0
    var out = _volume(path, m, Int(f.data.unsafe_ptr()) + at.begin, "MINC1")
    _ = f.data.unsafe_ptr()
    return out^
