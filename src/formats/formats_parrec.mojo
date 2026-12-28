# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PHILIPS PAR/REC IN CORE (lane formats2, 2026-12-07; brief item 1): what the old mojolearn.adapters.medimage read
through nibabel's PARRECImage (nibabel/parrec.py, nib.load's defaults: scaling 'dv', strict_sort False, origin
'scanner'), Python-free. PAR/REC is read only: nibabel has no PAR/REC writer.

THE PAR FILE (a text file; `.par` with its `.rec`, either named, either case): '#' lines are comments (the first
  naming "image export tool <version>" gives the version), '.' lines the general information ("key : value"; the keys
  matched with their runs of spaces collapsed), every other line one image's row of numbers (versions 4, 4.1, 4.2:
  the first 30 columns are the same in all three: slice number 0, dynamic scan number 2, image pixel size 7, recon
  resolution 9-10, rescale intercept 11, rescale slope 12, scale slope 13, slice thickness 22, slice gap 23, slice
  orientation 25, pixel spacing 28-29).
THE SHAPE (PARRECHeader): recon resolution (x, y), the number of distinct slice numbers, and the number of full
  volumes when more than one (vol_numbers: the k-th row of a slice number is volume k; a volume is full when it holds
  every slice 1 .. max_slices; a slice number outside that range is refused in nibabel's words). The per-image
  properties (recon resolution, image pixel size, pixel spacing, slice thickness, slice gap, slice orientation) must
  be one value in every row ("Varying ... in image sequence"). The images in array order: numpy.lexsort of (slice
  number, volume number, not full) - full volumes first, then by volume, then by slice - the first slices x volumes.
THE VOXELS: the REC file is the images back to back, each x * y little-endian int8 / int16 (image pixel size 8 / 16)
  in Fortran order; each image's 'dv' scaling (rescale slope, rescale intercept) applied in float64 as nibabel's proxy
  applies it (raw * slope + intercept), so an image is that rounded to float32 and a mask is float64.
THE AFFINE (get_affine, origin 'scanner'): PSL_TO_RAS . (Rx Ry Rz, euler2mat, from the angulation (ap, fh, rl) in degrees) .
  ACQ_TO_PSL[slice orientation: 1 transverse, 2 sagittal, 3 coronal] . diag(zooms) . (translation to the volume's
  centre), the midslice off-centre (ap, fh, rl) added to the PSL translation. The zooms: pixel spacing (x, y), slice
  thickness + slice gap (and TR / 1000 for a 4-D dynamic scan: not a spacing). The orientation aff2axcodes (RAS+).
  The `header` field: the PAR file's bytes (write_nifti converts from them: nibabel's PARRECHeader.as_analyze_map).

CARE: once per file: one read of each file, one pass over the PAR's lines, one stable sort of the image rows; the
voxels are read where they lie in the REC file's bytes, the planes mapped in nifti_fill's PAR body. State: none."""
from std.os.path import isfile
# the angulations' sin and cos: the tree's own float64 sin(pi x) and cos(pi x) (signal/sig_math.mojo: exact reduction,
# pinned products), not the host libm, whose sin/cos (and the glibc `sincos` the compiler fused them into) differ in the
# last bits between machines (audit of lane host-math, 2026-12-09: the formats unit imported `sincos`)
from signal.sig_math import sinpi64, cospi64
from checks.numerics import pinned_mul_f64
from std.builtin.sort import sort
from core.member_schema_text import schema_parse_float
from formats.formats_io import mi_file_bytes, mi_ends_with, mi_ascii
from formats.formats_nifti import NiftiFile, NII_INT8, NII_INT16, mi_swap_ext, mi_unknown

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def parrec_is_path(path: String) -> Bool:
    return mi_ends_with(path, ".par") or mi_ends_with(path, ".rec")


def _collapsed(text: String) -> String:
    """`text` stripped, each run of spaces or tabs one space."""
    var out = String("")
    var space = False
    var b = text.strip().as_bytes()
    for k in range(len(b)):  # small-loop(one header key's bytes)
        var c = Int(b[k])
        if c == 32 or c == 9:
            space = True
            continue
        if space and out.byte_length() > 0:
            out += " "
        space = False
        out += chr(c)
    return out^


def _numbers(text: String) -> List[Float64]:
    """A whitespace-separated list of numbers (a value or an image row); stops at the first token that is not one."""
    var out = List[Float64]()
    var parts = text.split()
    for k in range(len(parts)):  # small-loop(one line's tokens: at most about 50)
        var parsed = schema_parse_float(String(parts[k]))
        if not parsed.ok:
            break
        out.append(parsed.number)
    return out^


struct ParHeader(Movable):
    """The parts of a PAR file the reader and write_nifti's conversion use."""
    var version: String
    var max_slices: Int
    var max_dynamics: Int
    var dyn_scan: Bool
    var repetition: List[Float64]
    var angulation: List[Float64]
    var off_center: List[Float64]
    var patient: String
    var exam: String
    var protocol: String
    var exam_date: String
    var rows: List[List[Float64]]

    def __init__(out self):
        self.version = String("")
        self.max_slices = -1
        self.max_dynamics = 1
        self.dyn_scan = False
        self.repetition = List[Float64]()
        self.angulation = List[Float64]()
        self.off_center = List[Float64]()
        self.patient = String("")
        self.exam = String("")
        self.protocol = String("")
        self.exam_date = String("")
        self.rows = List[List[Float64]]()


def parrec_parse(text: List[UInt8], path: String) raises -> ParHeader:
    """nibabel's parse_PAR_header (module note, THE PAR FILE)."""
    var hdr = ParHeader()
    var all = mi_ascii(text, 0, len(text))  # the PAR's ASCII (a Latin-1 byte in a name is dropped, never mis-decoded)
    var lines = all.split("\n")
    for k in range(len(lines)):  # driver-loop: over the PAR file's lines (once per read)
        var line = String(String(lines[k]).strip())
        if line.byte_length() == 0:
            continue
        if line.startswith("#"):
            if hdr.version.byte_length() == 0:
                var lower = line.lower()
                var at = lower.find("image export tool")
                if at >= 0:
                    var rest = String(String(line[byte=at + 17:line.byte_length()]).strip())
                    var parts = rest.split()
                    if len(parts) > 0:
                        hdr.version = String(parts[0])
            continue
        if line.startswith("."):
            var colon = line.find(":")
            if colon < 0:
                continue
            var key = _collapsed(String(line[byte=1:colon]))
            var value = String(String(line[byte=colon + 1:line.byte_length()]).strip())
            if key == "Max. number of slices/locations":
                var v = _numbers(value)
                # a count the file gives: converted only inside Int32's range (a huge or NaN word is no count)
                hdr.max_slices = Int(v[0]) if len(v) > 0 and v[0] >= 0.0 and v[0] < 2147483648.0 else -1
            elif key == "Max. number of dynamics":
                var v = _numbers(value)
                hdr.max_dynamics = Int(v[0]) if len(v) > 0 and v[0] >= 0.0 and v[0] < 2147483648.0 else 1
            elif key == "Repetition time [ms]" or key == "Repetition time [msec]":
                hdr.repetition = _numbers(value)
            elif key == "Angulation midslice(ap,fh,rl)[degr]":
                hdr.angulation = _numbers(value)
            elif key == "Off Centre midslice(ap,fh,rl) [mm]":
                hdr.off_center = _numbers(value)
            elif key == "Dynamic scan <0=no 1=yes> ?":
                var v = _numbers(value)
                hdr.dyn_scan = len(v) > 0 and v[0] != 0.0
            elif key == "Patient name":
                hdr.patient = value^
            elif key == "Examination name":
                hdr.exam = value^
            elif key == "Protocol name":
                hdr.protocol = value^
            elif key == "Examination date/time":
                hdr.exam_date = value^
            continue
        var row = _numbers(line)
        if len(row) < 30:
            raise Error("ValueError: nibabel.parrec.PARRECError: " + path + ": an image definition line holds "
                + String(len(row)) + " numbers; PAR versions 4 to 4.2 hold at least 41")
        hdr.rows.append(row^)
    if len(hdr.rows) == 0:
        raise Error("ValueError: nibabel.parrec.PARRECError: " + path + " defines no images")
    if hdr.max_slices < 0 or len(hdr.angulation) < 3 or len(hdr.off_center) < 3:
        raise Error("ValueError: nibabel.parrec.PARRECError: " + path + " lacks the general information nibabel "
            + "reads (Max. number of slices/locations, Angulation midslice, Off Centre midslice)")
    return hdr^


def _unique(hdr: ParHeader, column: Int, width: Int, name: String) raises -> List[Float64]:
    """PARRECHeader._get_unique_image_prop: the column's value(s), one in every row."""
    var first = List[Float64]()
    for w in range(width):  # small-loop(a property's one or two values)
        first.append(hdr.rows[0][column + w])
    for r in range(1, len(hdr.rows)):  # driver-loop: over the image rows
        for w in range(width):  # small-loop(a property's values)
            if hdr.rows[r][column + w] != first[w]:
                raise Error("ValueError: nibabel.parrec.PARRECError: Varying " + name + " in image sequence. This is "
                    + "not suppported.")
    return first^


def _mat4(a: List[Float64], b: List[Float64]) -> List[Float64]:
    var out = List[Float64](length=16, fill=0.0)
    for i in range(4):  # small-loop(4 x 4 product)
        for j in range(4):  # small-loop(4 x 4 product)
            var acc = 0.0
            for k in range(4):  # small-loop(4 x 4 product)
                # contraction census (lane w95-census-d, 2026-12-14; cpc1-0018: _mat4 1/0, parrec_affine 3/0 which
                # inlines it): the pinned product, then the add (numpy's dot of two roundings); bits change on every
                # column together (host code, once per file)
                acc += pinned_mul_f64(a[4 * i + k], b[4 * k + j])
            out[4 * i + j] = acc
    return out^


def _eye4() -> List[Float64]:
    var out = List[Float64](length=16, fill=0.0)
    for k in range(4):  # small-loop(the identity)
        out[5 * k] = 1.0
    return out^


def parrec_affine(hdr: ParHeader, shape: List[Int], zooms: List[Float64], orientation: Int) raises -> List[Float64]:
    """PARRECHeader.get_affine(origin='scanner') (module note, THE AFFINE)."""
    var to_center = _eye4()
    for k in range(3):  # small-loop(the translation to the centre)
        to_center[4 * k + 3] = -(Float64(shape[k]) - 1.0) / 2.0
    var zoomer = _eye4()
    for k in range(3):  # small-loop(the zooms)
        zoomer[5 * k] = zooms[k]
    var permute = List[Float64](length=16, fill=0.0)
    permute[15] = 1.0
    if orientation == 1:  # transverse: P <- j, S <- k, L <- i
        permute[1] = 1.0
        permute[6] = 1.0
        permute[8] = 1.0
    elif orientation == 2:  # sagittal: diag(1, -1, -1, 1)
        permute[0] = 1.0
        permute[5] = -1.0
        permute[10] = -1.0
    elif orientation == 3:  # coronal: P <- k, S <- -j, L <- i
        permute[2] = 1.0
        permute[5] = -1.0
        permute[8] = 1.0
    else:
        raise Error("ValueError: nibabel.parrec.PARRECError: Unknown slice orientation (" + String(orientation) + ").")
    # the angles in half turns (degrees / 180): sin(pi x) and cos(pi x) of them are the rotations' entries
    var ap = hdr.angulation[0] / 180.0
    var fh = hdr.angulation[1] / 180.0
    var rl = hdr.angulation[2] / 180.0
    var mx = _eye4()  # euler2mat(x=ap)
    mx[5] = cospi64(ap)
    mx[6] = -sinpi64(ap)
    mx[9] = sinpi64(ap)
    mx[10] = cospi64(ap)
    var my = _eye4()  # euler2mat(y=fh)
    my[0] = cospi64(fh)
    my[2] = sinpi64(fh)
    my[8] = -sinpi64(fh)
    my[10] = cospi64(fh)
    var mz = _eye4()  # euler2mat(z=rl)
    mz[0] = cospi64(rl)
    mz[1] = -sinpi64(rl)
    mz[4] = sinpi64(rl)
    mz[5] = cospi64(rl)
    # nibabel: euler2mat(*ang_rad[::-1]) = euler2mat(z=rl, y=fh, x=ap) = reduce(np.dot, [Rz, Ry, Rx][::-1]) = (Rx . Ry)
    # . Rz (the rotations about z, then y, then x); was Rz . Rx . Ry
    var rot = _mat4(_mat4(mx, my), mz)
    var psl = _mat4(_mat4(_mat4(rot, permute), zoomer), to_center)
    for k in range(3):  # small-loop(the isocentre offset (ap, fh, rl))
        psl[4 * k + 3] += hdr.off_center[k]
    var psl_to_ras = List[Float64](length=16, fill=0.0)
    psl_to_ras[2] = -1.0
    psl_to_ras[4] = -1.0
    psl_to_ras[9] = 1.0
    psl_to_ras[15] = 1.0
    return _mat4(psl_to_ras, psl)


def _rec_path(path: String) -> String:
    """The REC beside a PAR (or the PAR beside a REC) in the same case, else the other case when only it exists."""
    var b = path.as_bytes()
    var upper = len(b) >= 3 and Int(b[len(b) - 1]) >= 65 and Int(b[len(b) - 1]) <= 90
    var lower_rec = mi_ends_with(path, ".rec")
    var want = String(".par") if lower_rec else String(".rec")
    var other = String(".PAR") if lower_rec else String(".REC")
    var first = mi_swap_ext(path, ".rec" if lower_rec else ".par", other if upper else want)
    if isfile(first):
        return first^
    return mi_swap_ext(path, ".rec" if lower_rec else ".par", want if upper else other)


def parrec_open(path: String) raises -> NiftiFile:
    """The PAR/REC pair named by `path` (either file) as the one voxel source (module note)."""
    if not isfile(path):
        raise Error("FileNotFoundError: No such file or no access: '" + path + "'")
    var par_path = path.copy()
    var rec_path = path.copy()
    if mi_ends_with(path, ".rec"):
        par_path = _rec_path(path)
    else:
        rec_path = _rec_path(path)
    if not isfile(par_path):
        raise Error("FileNotFoundError: No such file or no access: '" + par_path + "'")
    var text = mi_file_bytes(par_path, "FileNotFoundError: No such file or no access: '" + par_path + "'")
    var hdr = parrec_parse(text, par_path)
    var n_images = len(hdr.rows)
    var inplane = _unique(hdr, 9, 2, "recon resolution")
    var bits = Int(_unique(hdr, 7, 1, "image pixel size")[0])
    var spacing = _unique(hdr, 28, 2, "pixel spacing")
    var thickness = _unique(hdr, 22, 1, "slice thickness")[0]
    var gap = _unique(hdr, 23, 1, "slice gap")[0]
    var orientation = Int(_unique(hdr, 25, 1, "slice orientation")[0])
    if bits != 8 and bits != 16:
        raise Error("ValueError: nibabel.parrec.PARRECError: Only 8- and 16-bit data supported (not " + String(bits)
            + ") in PAR files")
    # vol_numbers, vol_is_full (module note, THE SHAPE)
    var slice_nos = List[Int](capacity=n_images)
    var vol_nos = List[Int](capacity=n_images)
    # the range checked on the file's float before any conversion; `seen` sized by the largest slice number present
    # (max_slices is the file's word: a list of that length is not allocated on its say-so)
    var smax = 0
    for r in range(n_images):  # driver-loop: over the image rows
        var sf = hdr.rows[r][0]
        if not (sf >= 1.0 and sf <= Float64(hdr.max_slices)):
            raise Error("ValueError: Slice numbers outside inclusive range 1 to " + String(hdr.max_slices))
        smax = max(smax, Int(sf))
    var seen = List[Int](length=smax + 1, fill=0)
    var distinct = 0
    for r in range(n_images):  # driver-loop: over the image rows
        var s = Int(hdr.rows[r][0])
        if seen[s] == 0:
            distinct += 1
        slice_nos.append(s)
        vol_nos.append(seen[s])
        seen[s] += 1
    var max_vol = 0
    for r in range(n_images):  # driver-loop: over the image rows
        max_vol = max(max_vol, vol_nos[r])
    # a volume is full when it holds each of the max_slices slice numbers (once each: vol_numbers counts per slice)
    var per_vol = List[Int](length=max_vol + 1, fill=0)
    for r in range(n_images):  # driver-loop: over the image rows
        per_vol[vol_nos[r]] += 1
    var full_vols = 0
    for v in range(max_vol + 1):  # driver-loop: over the volumes
        if per_vol[v] == hdr.max_slices:
            full_vols += 1
    # lexsort's key packed primary first, its factors the bounds the rows reach (max_vol < n_images, slice numbers
    # <= smax); the product checked to stay inside Int64 (was packed with the file's max_slices, unchecked)
    if Float64(2 * (max_vol + 1)) * Float64(smax + 1) * Float64(n_images) >= 9.0e18:
        raise Error("ValueError: nibabel.parrec.PARRECError: " + par_path + " lists more images than are read")
    var keys = List[Int64](length=n_images, fill=Int64(0))
    for r in range(n_images):  # driver-loop: over the image rows (lexsort's key, primary first)
        var not_full = 0 if per_vol[vol_nos[r]] == hdr.max_slices else 1
        keys[r] = Int64(((not_full * (max_vol + 1) + vol_nos[r]) * (smax + 1) + slice_nos[r]) * n_images + r)
    var order = List[Int](capacity=n_images)
    for r in range(n_images):  # driver-loop: over the image rows
        order.append(r)
    var keys_at = Int(keys.unsafe_ptr())

    def less(a: Int, b: Int) {imm keys_at} -> Bool:
        return _I64P(unsafe_from_address=keys_at)[unsafe_offset=a] < _I64P(unsafe_from_address=keys_at)[unsafe_offset=b]

    var span = Span(unsafe_ptr=order.unsafe_ptr(), length=n_images)
    sort(span, less)
    _ = keys.unsafe_ptr()
    var f = NiftiFile()
    f.pair = True
    f.big = False
    f.datatype = NII_INT8 if bits == 8 else NII_INT16
    # the recon resolution is the file's float: a size only inside 0 .. 2^20 (else the REC size product could wrap)
    if not (inplane[0] >= 0.0 and inplane[0] <= 1048576.0 and inplane[1] >= 0.0 and inplane[1] <= 1048576.0):
        raise Error("ValueError: nibabel.parrec.PARRECError: " + par_path + " gives the recon resolution "
            + String(inplane[0]) + " x " + String(inplane[1]))
    var x = Int(inplane[0])
    var y = Int(inplane[1])
    f.dims = [x, y, distinct]
    var n_used = distinct
    if full_vols > 1:
        f.dims.append(full_vols)
        n_used = distinct * full_vols
    if n_used > n_images:
        raise Error("ValueError: nibabel.parrec.PARRECError: " + par_path + " defines " + String(n_images) + " images "
            + "for " + String(n_used) + " planes")
    for k in range(n_used):  # driver-loop: over the array's planes (slice, volume)
        f.planes.append(order[k])
    for r in range(n_images):  # driver-loop: over the image rows ('dv': rescale slope, rescale intercept)
        f.plane_slope.append(hdr.rows[r][12])
        f.plane_inter.append(hdr.rows[r][11])
    f.scaled = True
    f.wide = True
    var zooms: List[Float64] = [spacing[0], spacing[1], thickness + gap]
    for k in range(3):  # small-loop(the zooms)
        f.pixdim[k + 1] = zooms[k]
    f.affine = parrec_affine(hdr, f.dims, zooms, orientation)
    f.offset = 0
    if not isfile(rec_path):
        raise Error("FileNotFoundError: No such file or no access: '" + rec_path + "'")
    f.body = mi_file_bytes(rec_path, "FileNotFoundError: No such file or no access: '" + rec_path + "'")
    var need = x * y * n_images * (bits // 8)
    if len(f.body) < need:
        raise Error("ValueError: nibabel.parrec.PARRECError: REC file appears to be truncated (" + String(len(f.body))
            + " bytes for " + String(need) + ")")
    f.header_len = len(text)
    f.head = text^
    return f^


def parrec_descr(text: List[UInt8]) raises -> Tuple[String, Int]:
    """PARRECHeader.as_analyze_map: descr ("exam;patient;date without spaces;protocol", 80 bytes at most) and
    xyzt_units (mm, and sec when more than one dynamic)."""
    var hdr = parrec_parse(text, String("the PAR header"))
    var date = hdr.exam_date.replace(" ", "")
    var descr = hdr.exam + ";" + hdr.patient + ";" + date + ";" + hdr.protocol
    if descr.byte_length() > 80:
        var head = String(descr[byte=0:80])
        descr = head^
    return (descr^, 2 + (8 if hdr.max_dynamics > 1 else 0))
