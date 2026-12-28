# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NIBABEL.LOAD IN CORE (lane formats2, 2026-12-07; brief item 1): which reader takes a volume file, as nibabel.load
chose the image class that the old mojolearn.adapters.medimage `_nifti` used for every file that was not DICOM.
nibabel tries its classes in order (nibabel/imageclasses.py all_image_classes: Nifti1Pair, Nifti1Image, Nifti2Pair,
Cifti2Image, Nifti2Image, Spm2AnalyzeImage, Spm99AnalyzeImage, AnalyzeImage, Minc1Image, Minc2Image, MGHImage,
PARRECImage, GiftiImage, AFNIImage), each taking the files whose extension (any case, a compressed suffix after it) it
knows and whose header it recognises:

  .nii, .nii.gz                      NIfTI-1 / NIfTI-2 single (magic "n+1" / "n+2")   medimg/formats_nifti.mojo
  .hdr, .img (each maybe .gz)        NIfTI-1 / NIfTI-2 pair ("ni1" / "ni2"), else    medimg/formats_nifti.mojo
                                     SPM2 / SPM99 Analyze 7.5 (a 348-byte header)    medimg/formats_analyze.mojo
  .mgh, .mgz, .mgh.gz                FreeSurfer MGH                                  medimg/formats_mgh.mojo
  .par, .rec                         Philips PAR/REC                                 medimg/formats_parrec.mojo
  .mnc, .mnc.gz                      MINC1 (NetCDF classic, b'CDF\\x01') / MINC2 (HDF5)   medimg/formats_minc.mojo
                                     (lane hdf5: on core/netcdf_read.mojo and core/hdf5_*.mojo)
  .HEAD, .BRIK (maybe .gz)           AFNI (old-python-core r2 F5)                    medimg/formats_afni.mojo
  anything else, or a header no class recognises: nibabel's "Cannot work out file type".

NOT SERVED, refused in words (old-python-core r2 F5, 2026-12-08; each failed in the old reader too, which read
`img.affine` and `img.header.get_zooms()` that these classes do not have):
  CIFTI-2 (Cifti2Image: an uncompressed `.nii` with a NIfTI-2 header whose intent code is 3000 .. 3099; a gzipped one
    is nibabel's Nifti2Image and is read as a NIfTI-2 volume): a matrix over brainordinates (surface vertices and
    voxels), not a voxel grid.
  GIFTI (GiftiImage, `.gii`): a surface (vertices, faces, per-vertex data), not a volume.
  zstd compressed volume files (`.nii.zst`, ...): nibabel's opener reads them where an optional package is installed.
A volume named with `.bz2` behind its extension (`.nii.bz2`, `.hdr.bz2` / `.img.bz2`, `.mgh.bz2`, `.mnc.bz2`, `.BRIK.bz2`) is
read as the file it holds (formats/bz2_read.mojo).
ECAT (`.v`) and BrainVoyager (`.vmr`, `.vmp`, `.vtc`, `.msk`) are not classes nibabel.load tries (nibabel.ecat.load
and nibabel.brainvoyager are separate loaders): the old reader answered "Cannot work out file type" for them, as the
core does.

Every reader answers the one voxel source (NiftiFile) that nifti_volume and nifti_fill read: the slicing along
slice_axis, the MedicalImage fields and the parallel voxel fill are one body for every format. `format` stays
"nifti" for all of them, as Python returned it for every nibabel image.

CARE: once per read: one existence check, one extension test, the chosen reader's one read per file (the CIFTI-2 test
reads one word of the header already read). State: none."""
from std.os.path import isfile
from formats.formats_io import mi_ends_with, mi_file_unzipped, mi_i32
from formats.formats_nifti import (
    NiftiFile, nifti_open, nifti_parse, nifti_pair_magic, mi_is_pair_path, mi_pair_paths, mi_unknown,
)
from formats.formats_analyze import analyze_parse
from formats.formats_mgh import mgh_is_path, mgh_open
from formats.formats_parrec import parrec_is_path, parrec_open
from formats.formats_minc import minc_is_path, minc_open
from formats.formats_afni import afni_is_path, afni_open


def _cifti_intent(f: NiftiFile) -> Int:
    """The intent code of a single-file NIfTI-2 header (byte 504), 0 for any other file."""
    if f.version != 2 or f.pair or len(f.head) < 540:
        return 0
    return mi_i32(f.head, 504, f.big)


def _packed_as(path: String, suffix: String) -> Bool:
    """A volume file's name with `suffix` (four bytes) behind its extension."""
    if not mi_ends_with(path, suffix):
        return False
    var stem = String(path[byte=0:path.byte_length() - 4])
    return (mi_ends_with(stem, ".nii") or mi_ends_with(stem, ".hdr") or mi_ends_with(stem, ".img")
            or mi_ends_with(stem, ".mgh") or mi_ends_with(stem, ".mnc"))


def _open_packed(path: String) raises -> NiftiFile:
    """A volume in a `.bz2` file (`_packed_as`): by the extension before it, as `mi_open_volume` chooses."""
    var stem = String(path[byte=0:path.byte_length() - 4])
    var tail = String(path[byte=path.byte_length() - 4:path.byte_length()])
    if mi_ends_with(stem, ".nii"):
        return nifti_parse(path, mi_file_unzipped(path), False, String(""))
    if mi_ends_with(stem, ".mgh"):
        return mgh_open(path)
    if mi_ends_with(stem, ".mnc"):
        return minc_open(path)
    var paths = mi_pair_paths(stem)
    return _open_pair(path, paths[0] + tail, paths[1] + tail)


def _open_pair(path: String, header_path: String, image_path: String) raises -> NiftiFile:
    """A `.hdr` / `.img` pair: NIfTI by its magic, else Analyze 7.5."""
    if not isfile(header_path):
        raise Error("FileNotFoundError: No such file or no access: '" + header_path + "'")
    var h = mi_file_unzipped(header_path)
    if nifti_pair_magic(h):
        return nifti_parse(path, h^, True, image_path)
    if len(h) < 348:
        raise mi_unknown(path)
    return analyze_parse(path, h^, header_path, image_path)


def mi_open_volume(path: String) raises -> NiftiFile:
    """The volume file at `path` read by the class nibabel.load chooses (module note)."""
    if not isfile(path):
        raise Error("FileNotFoundError: No such file or no access: '" + path + "'")
    if mi_ends_with(path, ".nii") or mi_ends_with(path, ".nii.gz"):
        var f = nifti_open(path)
        var intent = _cifti_intent(f) if mi_ends_with(path, ".nii") else 0
        if intent >= 3000 and intent < 3100:
            raise Error("ValueError: " + path + " is a CIFTI-2 file (NIfTI-2 intent code " + String(intent) + "): a "
                + "matrix over brainordinates (surface vertices and voxels), not a volume; read_image and read_mask "
                + "read volumes")
        return f^
    if mi_is_pair_path(path):
        var paths = mi_pair_paths(path)
        return _open_pair(path, paths[0], paths[1])
    if mgh_is_path(path):
        return mgh_open(path)
    if parrec_is_path(path):
        return parrec_open(path)
    if minc_is_path(path):
        return minc_open(path)
    if afni_is_path(path):
        return afni_open(path)
    if mi_ends_with(path, ".gii"):
        raise Error("ValueError: " + path + " is a GIFTI surface file: vertices, faces and per-vertex data, not a "
            + "volume; read_image and read_mask read volumes")
    if _packed_as(path, ".bz2"):
        return _open_packed(path)
    if _packed_as(path, ".zst"):
        raise Error("NotImplementedError: " + path + " is compressed with zstd; Mojolearn reads volume files "
            + "uncompressed, gzipped (.gz) or packed with bzip2 (.bz2)")
    raise mi_unknown(path)
