# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AFNI BRIK / HEAD IN CORE (lane old-python-core r2 F5, 2026-12-08): what the old mojolearn.adapters.medimage read
through nibabel.load for an AFNI dataset (nibabel/brikhead.py AFNIImage, the last class of nibabel's
all_image_classes), Python-free. AFNI is read only: nibabel has no AFNI writer (AFNIImage.rw False).

THE FILES (AFNIImage.filespec_to_file_map): a `.HEAD` text file and its `.BRIK` voxels, either named (any case; one
  trailing `.gz`, `.bz2`, `.Z` or `.zst` taken off before the extension is matched, as splitext_addext does). The
  other file's extension takes the case of the given one when that is all upper or all lower case (types_filenames).
  A header path that does not exist loses its compressed suffixes; an image path that does not exist gains the first
  of `.gz`, `.bz2`, `.Z`, `.zst` that exists. A gzipped BRIK is inflated by the core's one zlib (medimg/formats_io.mojo);
  bzip2, compress and zstd BRIKs are refused in words.
THE HEAD FILE (parse_AFNI_header): its text (universal newlines) split at each blank line ("\\n\\n"); each piece one
  attribute: exactly one `type = string|integer|float-attribute` and one `name = <word>` (nibabel's TYPE_RE and NAME_RE,
  matched anywhere in the piece, each ending at a newline), the value the piece's lines from the fourth on joined by
  spaces: numbers (int() / float() of each word, a word that is not one refused in nibabel's words), or a string
  without its first "'" and its trailing "~". A later attribute of the same name replaces an earlier one.
THE IMAGE (AFNIHeader): the dtype from BRICK_TYPES (0 uint8, 1 int16, 3 float32; 5 complex64 refused as the NIfTI
  reader refuses complex; mixed types refused) in BYTEORDER_STRING's order (LSB_FIRST little, MSB_FIRST big, else
  native: little on every host the core runs on); the shape DATASET_DIMENSIONS[:DATASET_RANK[0]] then DATASET_RANK[1]
  sub-bricks (so a single-brick dataset is 4-D with one channel: read_image reads it, read_mask refuses a 4-D volume
  as the old `_slices` did); the zooms |DELTA| then TAXIS_FLOATS[1] (0 without it), one per axis; the voxels from
  byte 0 of the BRIK in Fortran order; the affine IJK_TO_DICOM_REAL (3 x 4) with its first two rows negated (AFNI's
  RAI is LPS: nibabel flips it to RAS+), last row (0, 0, 0, 1).
THE SCALING (get_data_scaling, AFNIArrayProxy._get_scaled): BRICK_FLOAT_FACS absent or all zero: none. Else one
  float64 factor per sub-brick (1 where the file's factor is 0) and every voxel raw * factor in float64 (numpy's
  result_type of the raw array and the float64 factors), so an image is that rounded to float32 and a mask float64:
  the planes body of nifti_fill (medimg/formats_nifti.mojo `_planes_fill`, PAR/REC's), each (slice, sub-brick) plane
  its own sub-brick's factor and intercept 0.
THE HEADER FIELD: the HEAD file's bytes (write_nifti converts from them as from any non-Analyze header: a fresh NIfTI-1
  header with the zooms, medimg/formats_write.mojo MI_HDR_AFNI).

CARE: once per read: one read of each file (one inflate of a gzipped BRIK), one pass over the HEAD's attributes; the
voxels are read where they lie in the BRIK's bytes; the per-plane factor table only when the dataset is scaled.
State: none."""
from std.os.path import isfile
from core.member_schema_text import schema_parse_int, schema_parse_float
from formats.formats_io import mi_file_unzipped, mi_ends_with, mi_ascii, mi_text_bytes
from formats.formats_nifti import NiftiFile, NII_UINT8, NII_INT16, NII_FLOAT32, nii_type_bytes

comptime _AFNI_STRING = 0
comptime _AFNI_INTEGER = 1
comptime _AFNI_FLOAT = 2


def _cut(text: String, count: Int) -> String:
    """`text` without its last `count` bytes."""
    var n = len(text.as_bytes())
    return String(text[byte=0:n - count])


def _tail(text: String, count: Int) -> String:
    """The last `count` bytes of `text`."""
    var n = len(text.as_bytes())
    return String(text[byte=n - count:n])


def _ends_exact(text: String, suffix: String) -> Bool:
    """`text.endswith(suffix)`, case kept (str.removesuffix's test)."""
    var t = text.as_bytes()
    var s = suffix.as_bytes()
    if len(s) > len(t):
        return False
    var base = len(t) - len(s)
    for k in range(len(s)):  # small-loop(the suffix's bytes)
        if t[base + k] != s[k]:
            return False
    return True


def _remove_suffix(text: String, suffix: String) -> String:
    if _ends_exact(text, suffix):
        return _cut(text, len(suffix.as_bytes()))
    return text.copy()


def _trailing_suffix(path: String) -> Int:
    """The byte length of the compressed suffix splitext_addext takes off (any case), 0 for none."""
    if mi_ends_with(path, ".gz"):
        return 3
    if mi_ends_with(path, ".bz2") or mi_ends_with(path, ".zst"):
        return 4
    if mi_ends_with(path, ".z"):
        return 2
    return 0


def afni_is_path(path: String) -> Bool:
    """A path nibabel.load gives to AFNIImage: `.brik` or `.head` (any case) before one compressed suffix."""
    var stem = _cut(path, _trailing_suffix(path))
    return mi_ends_with(stem, ".brik") or mi_ends_with(stem, ".head")


def afni_paths(path: String) -> Tuple[String, String]:
    """(HEAD file, BRIK file) of the dataset named by `path` (module note, THE FILES), before the existence fixes."""
    var n = _trailing_suffix(path)
    var ignored = _tail(path, n)
    var stem = _cut(path, n)
    var is_brik = mi_ends_with(stem, ".brik")
    var found = _tail(stem, 5)
    var root = _cut(stem, 5)
    var other = String(".head") if is_brik else String(".brik")
    if found == found.upper():
        other = other.upper()
    var made = root + other + ignored
    if is_brik:
        return (made^, path.copy())
    return (path.copy(), made^)


struct AfniAttr(Movable):
    """One HEAD attribute: `kind` _AFNI_STRING / _AFNI_INTEGER / _AFNI_FLOAT, its numbers or its string."""
    var present: Bool
    var kind: Int
    var values: List[Float64]
    var text: String

    def __init__(out self):
        self.present = False
        self.kind = -1
        self.values = List[Float64]()
        self.text = String("")


struct AfniHeader(Movable):
    """The HEAD attributes the reader uses (module note, THE IMAGE and THE SCALING)."""
    var byteorder: AfniAttr
    var brick_types: AfniAttr
    var rank: AfniAttr
    var dims: AfniAttr
    var delta: AfniAttr
    var taxis: AfniAttr
    var ijk: AfniAttr
    var facs: AfniAttr

    def __init__(out self):
        self.byteorder = AfniAttr()
        self.brick_types = AfniAttr()
        self.rank = AfniAttr()
        self.dims = AfniAttr()
        self.delta = AfniAttr()
        self.taxis = AfniAttr()
        self.ijk = AfniAttr()
        self.facs = AfniAttr()


@always_inline
def _space(c: Int) -> Bool:
    """The regex `\\s` of an ASCII byte."""
    return c == 32 or (c >= 9 and c <= 13)


@always_inline
def _word_char(c: Int) -> Bool:
    """The regex `\\w` of an ASCII byte."""
    return (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or c == 95


def _skip_space(b: List[UInt8], start: Int) -> Int:
    var k = start
    while k < len(b) and _space(Int(b[k])):  # small-loop(one run of spaces)
        k += 1
    return k


def _space_newline_end(b: List[UInt8], start: Int) -> Int:
    """The end of `\\s*\\n` matched at `start` (the greedy run backed off to its last newline); -1 for no match."""
    var k = start
    var last = -1
    while k < len(b) and _space(Int(b[k])):  # small-loop(one run of spaces)
        if Int(b[k]) == 10:
            last = k + 1
        k += 1
    return last


def _word_at(b: List[UInt8], at: Int, word: String) -> Bool:
    var w = word.as_bytes()
    if at + len(w) > len(b):
        return False
    for k in range(len(w)):  # small-loop(one keyword's bytes)
        if b[at + k] != w[k]:
            return False
    return True


def _type_matches(b: List[UInt8], mut kind: Int) -> Int:
    """re.findall(TYPE_RE) over one attribute: the count of `type\\s*=\\s*(string|integer|float)-attribute\\s*\\n`
    matches; `kind` the last one's type."""
    var count = 0
    var i = 0
    while i + 4 <= len(b):  # small-loop(one attribute's bytes)
        if _word_at(b, i, "type"):
            var j = _skip_space(b, i + 4)
            if j < len(b) and Int(b[j]) == 61:  # "="
                j = _skip_space(b, j + 1)
                var which = -1
                var after = j
                if _word_at(b, j, "string-attribute"):
                    which = _AFNI_STRING
                    after = j + 16
                elif _word_at(b, j, "integer-attribute"):
                    which = _AFNI_INTEGER
                    after = j + 17
                elif _word_at(b, j, "float-attribute"):
                    which = _AFNI_FLOAT
                    after = j + 15
                if which >= 0:
                    var end = _space_newline_end(b, after)
                    if end > 0:
                        count += 1
                        kind = which
                        i = end
                        continue
        i += 1
    return count


def _name_matches(b: List[UInt8], mut name: String) -> Int:
    """re.findall(NAME_RE) over one attribute: the count of `name\\s*=\\s*(\\w+)\\s*\\n` matches; `name` the last."""
    var count = 0
    var i = 0
    while i + 4 <= len(b):  # small-loop(one attribute's bytes)
        if _word_at(b, i, "name"):
            var j = _skip_space(b, i + 4)
            if j < len(b) and Int(b[j]) == 61:  # "="
                j = _skip_space(b, j + 1)
                var w = j
                while w < len(b) and _word_char(Int(b[w])):  # small-loop(the attribute's name)
                    w += 1
                if w > j:
                    var end = _space_newline_end(b, w)
                    if end > 0:
                        count += 1
                        name = mi_ascii(b, j, w - j)
                        i = end
                        continue
        i += 1
    return count


def _afni_string(text: String) -> String:
    """`text.replace("'", '', 1).rstrip('~')`."""
    var b = text.as_bytes()
    var kept = List[UInt8](capacity=len(b))
    var dropped = False
    for k in range(len(b)):  # small-loop(one string attribute's bytes)
        if not dropped and Int(b[k]) == 39:
            dropped = True
            continue
        kept.append(b[k])
    var end = len(kept)
    while end > 0 and Int(kept[end - 1]) == 126:  # small-loop(the trailing tildes)
        end -= 1
    return mi_ascii(kept, 0, end)


def _offending(chunk: String) -> String:
    return " Please check HEAD file to ensure it is AFNI compliant. Offending attribute:\n" + chunk


def afni_parse(head: List[UInt8]) raises -> AfniHeader:
    """parse_AFNI_header of a HEAD file's bytes (module note, THE HEAD FILE)."""
    var text = mi_ascii(head, 0, len(head))
    var normal = text.replace("\r\n", "\n").replace("\r", "\n")
    var chunks = normal.split("\n\n")
    var hdr = AfniHeader()
    for c in range(len(chunks)):  # driver-loop: over the HEAD file's attributes (once per read)
        var chunk = String(chunks[c])
        var b = mi_text_bytes(chunk)
        var kind = -1
        var name = String("")
        if _type_matches(b, kind) != 1:
            raise Error("ValueError: nibabel.brikhead.AFNIHeaderError: Invalid attribute type entry in HEAD file."
                + _offending(chunk))
        if _name_matches(b, name) != 1:
            raise Error("ValueError: nibabel.brikhead.AFNIHeaderError: Invalid attribute name entry in HEAD file."
                + _offending(chunk))
        var stripped = String(chunk.strip())
        var lines = stripped.split("\n")
        var joined = String("")
        for k in range(3, len(lines)):  # small-loop(one attribute's value lines)
            if k > 3:
                joined += " "
            joined += String(lines[k])
        var attr = AfniAttr()
        attr.present = True
        attr.kind = kind
        if kind == _AFNI_STRING:
            attr.text = _afni_string(joined)
        else:
            var tokens = joined.split()
            for k in range(len(tokens)):  # small-loop(one attribute's numbers)
                var token = String(tokens[k])
                var ok = False
                var number = 0.0
                if kind == _AFNI_INTEGER:
                    var p = schema_parse_int(token)
                    ok = p.ok
                    number = p.number
                else:
                    var p = schema_parse_float(token)
                    ok = p.ok
                    number = p.number
                if not ok:
                    raise Error("ValueError: nibabel.brikhead.AFNIHeaderError: Failed to read variable from HEAD "
                        + "file due to improper type casting." + _offending(chunk))
                attr.values.append(number)
        if name == "BYTEORDER_STRING":
            hdr.byteorder = attr^
        elif name == "BRICK_TYPES":
            hdr.brick_types = attr^
        elif name == "DATASET_RANK":
            hdr.rank = attr^
        elif name == "DATASET_DIMENSIONS":
            hdr.dims = attr^
        elif name == "DELTA":
            hdr.delta = attr^
        elif name == "TAXIS_FLOATS":
            hdr.taxis = attr^
        elif name == "IJK_TO_DICOM_REAL":
            hdr.ijk = attr^
        elif name == "BRICK_FLOAT_FACS":
            hdr.facs = attr^
    return hdr^


def _numbers(attr: AfniAttr, name: String, least: Int) raises:
    """The attribute is present, numeric and holds at least `least` numbers (nibabel indexes it as a list: one number
    is a scalar there, which it cannot index)."""
    if not attr.present:
        raise Error("KeyError: '" + name + "'")
    if attr.kind == _AFNI_STRING or len(attr.values) < least:
        raise Error("TypeError: the AFNI HEAD attribute " + name + " holds " + (String("a string") if attr.kind
            == _AFNI_STRING else String(len(attr.values)) + " number(s)") + "; AFNI writes at least " + String(least)
            + " numbers there")


def _size_word(x: Float64, name: String) raises -> Int:
    """A HEAD integer used as a size or count, inside Int32's range."""
    if not (x > -2147483648.0 and x < 2147483648.0):
        raise Error("ValueError: the AFNI HEAD attribute " + name + " holds " + String(x) + ", not a size")
    return Int(x)


def afni_is_head_text(h: List[UInt8]) -> Bool:
    """A `header` field that is a HEAD file's bytes (formats_write's source class): its first word "type"."""
    var k = _skip_space(h, 0)
    return _word_at(h, k, "type")


def afni_open(path: String) raises -> NiftiFile:
    """The AFNI dataset named by `path` (either file) as the one voxel source (module note)."""
    if not isfile(path):
        raise Error("FileNotFoundError: No such file or no access: '" + path + "'")
    var paths = afni_paths(path)
    var head_path = paths[0].copy()
    var brik_path = paths[1].copy()
    if not isfile(head_path):
        head_path = _remove_suffix(_remove_suffix(_remove_suffix(_remove_suffix(head_path, ".gz"), ".bz2"), ".Z"),
                                   ".zst")
    if not isfile(brik_path):
        if isfile(brik_path + ".gz"):
            brik_path = brik_path + ".gz"
        elif isfile(brik_path + ".bz2"):
            brik_path = brik_path + ".bz2"
        elif isfile(brik_path + ".Z"):
            brik_path = brik_path + ".Z"
        elif isfile(brik_path + ".zst"):
            brik_path = brik_path + ".zst"
    if not isfile(head_path):
        raise Error("FileNotFoundError: No such file or no access: '" + head_path + "'")
    var text = mi_file_unzipped(head_path)
    var hdr = afni_parse(text)
    var f = NiftiFile()
    f.pair = True
    # _get_datatype: the byte order, then one brick type
    if not hdr.byteorder.present:
        raise Error("KeyError: 'BYTEORDER_STRING'")
    f.big = hdr.byteorder.kind == _AFNI_STRING and hdr.byteorder.text == "MSB_FIRST"
    _numbers(hdr.brick_types, "BRICK_TYPES", 1)
    var bt = hdr.brick_types.values[0]
    for k in range(1, len(hdr.brick_types.values)):  # small-loop(one type per sub-brick)
        if hdr.brick_types.values[k] != bt:
            raise Error("ValueError: nibabel.brikhead.AFNIImageError: Can't load file with multiple data types.")
    if bt == 0.0:
        f.datatype = NII_UINT8
    elif bt == 1.0:
        f.datatype = NII_INT16
    elif bt == 3.0:
        f.datatype = NII_FLOAT32
    elif bt == 5.0:
        raise Error("TypeError: the image's data type complex64 is not read as voxel values (Mojolearn reads integer "
            + "and float32 / float64 volumes)")
    else:
        raise Error("ValueError: nibabel.brikhead.AFNIImageError: Can't deduce image data type.")
    # _calc_data_shape: DATASET_DIMENSIONS[:DATASET_RANK[0]] + (DATASET_RANK[1],), Python's slice of a negative stop
    _numbers(hdr.rank, "DATASET_RANK", 2)
    _numbers(hdr.dims, "DATASET_DIMENSIONS", 2)
    var spatial = _size_word(hdr.rank.values[0], "DATASET_RANK")
    var n_dims = len(hdr.dims.values)
    var take = spatial if spatial >= 0 else max(n_dims + spatial, 0)
    take = min(take, n_dims)
    for k in range(take):  # small-loop(the spatial axes)
        f.dims.append(_size_word(hdr.dims.values[k], "DATASET_DIMENSIONS"))
    var n_vols = _size_word(hdr.rank.values[1], "DATASET_RANK")
    f.dims.append(n_vols)
    for k in range(len(f.dims)):  # small-loop(the axes)
        if f.dims[k] < 0:
            raise Error("ValueError: nibabel.spatialimages.HeaderDataError: negative dimension " + String(f.dims[k]))
    # _calc_zooms: |DELTA| + (TAXIS_FLOATS[1],), one per axis (SpatialHeader.set_zooms)
    _numbers(hdr.delta, "DELTA", 2)
    var zooms = List[Float64]()
    for k in range(len(hdr.delta.values)):  # small-loop(the spatial zooms)
        zooms.append(abs(hdr.delta.values[k]))
    if hdr.taxis.present:
        _numbers(hdr.taxis, "TAXIS_FLOATS", 2)
        zooms.append(hdr.taxis.values[1])
    else:
        zooms.append(0.0)
    var nd = len(f.dims)
    if len(zooms) != nd:
        raise Error("ValueError: nibabel.spatialimages.HeaderDataError: Expecting " + String(nd) + " zoom values for "
            + "ndim " + String(nd))
    for k in range(nd):  # small-loop(the zooms)
        if zooms[k] < 0.0:
            raise Error("ValueError: nibabel.spatialimages.HeaderDataError: zooms must be positive")
    for k in range(min(nd, 7)):  # small-loop(pixdim[1..])
        f.pixdim[k + 1] = zooms[k]
    # get_affine: IJK_TO_DICOM_REAL as 3 x 4, the first two rows negated (LPS to RAS+)
    if not hdr.ijk.present:
        raise Error("KeyError: 'IJK_TO_DICOM_REAL'")
    if hdr.ijk.kind == _AFNI_STRING or len(hdr.ijk.values) != 12:
        raise Error("ValueError: cannot reshape array of size " + String(len(hdr.ijk.values)) + " into shape (3,4)")
    f.affine = List[Float64](length=16, fill=0.0)
    for i in range(3):  # small-loop(the three rows)
        var sign = -1.0 if i < 2 else 1.0
        for j in range(4):  # small-loop(one row)
            f.affine[4 * i + j] = hdr.ijk.values[4 * i + j] * sign
    f.affine[15] = 1.0
    # the BRIK: byte 0, every voxel present
    if _ends_exact(brik_path, ".bz2") or _ends_exact(brik_path, ".Z") or _ends_exact(brik_path, ".zst"):
        raise Error("NotImplementedError: " + brik_path + " is compressed with bzip2, compress or zstd; Mojolearn reads "
            + "an AFNI BRIK uncompressed or gzipped (.gz)")
    if not isfile(brik_path):
        raise Error("FileNotFoundError: No such file or no access: '" + brik_path + "'")
    f.body = mi_file_unzipped(brik_path)
    f.offset = 0
    var need = f.voxel_count() * nii_type_bytes(f.datatype)
    if need > len(f.body):
        raise Error("EOFError: Expected " + String(need) + " bytes, got " + String(len(f.body)) + " bytes from object")
    # get_data_scaling: one float64 factor per sub-brick when BRICK_FLOAT_FACS holds any non-zero
    if hdr.facs.present and hdr.facs.kind != _AFNI_STRING:
        var any = False
        for k in range(len(hdr.facs.values)):  # small-loop(one factor per sub-brick)
            if hdr.facs.values[k] != 0.0:
                any = True
        if any:
            if take < 2:
                raise Error("NotImplementedError: " + head_path + " scales a dataset of spatial rank "
                    + String(take) + "; Mojolearn reads scaled AFNI datasets of two or three spatial axes")
            for k in range(len(hdr.facs.values)):  # small-loop(one factor per sub-brick)
                if hdr.facs.values[k] != 0.0 and k >= n_vols:
                    raise Error("IndexError: index " + String(k) + " is out of bounds for axis 0 with size "
                        + String(n_vols))
            f.scaled = True
            f.wide = True
            # SAFE INPUT (w462, 2026-12-17): the plane tables are bounded by the BRIK's bytes only when the dataset
            # holds a voxel; with an axis of 0 (no voxel to scale) the sub-brick count and the other axes were free
            # HEAD words up to 2**31 each, and sized a 2**62-entry table here. An empty dataset builds none.
            if f.voxel_count() > 0:
                var scale = List[Float64](length=n_vols, fill=1.0)
                for k in range(len(hdr.facs.values)):  # small-loop(one factor per sub-brick)
                    if hdr.facs.values[k] != 0.0:
                        scale[k] = hdr.facs.values[k]
                # the planes nifti_fill's `_planes_fill` reads: plane p (Fortran index // (X Y)) is stored at p,
                # scaled by its sub-brick's factor (p // planes per sub-brick), intercept 0; sizes bounded by the
                # BRIK's bytes above (every axis is at least 1 here)
                var per_volume = 1
                for k in range(2, nd - 1):  # small-loop(the spatial axes past the plane)
                    per_volume *= f.dims[k]
                var n_planes = per_volume * n_vols
                f.planes = List[Int](capacity=n_planes)
                f.plane_slope = List[Float64](capacity=n_planes)
                f.plane_inter = List[Float64](length=n_planes, fill=0.0)
                for p in range(n_planes):  # driver-loop: over the dataset's planes (slice, sub-brick)
                    f.planes.append(p)
                    f.plane_slope.append(scale[p // per_volume])
    f.header_len = len(text)
    f.head = text^
    return f^
