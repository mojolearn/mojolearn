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
  bzip2 / zstd compressed volume files (`.nii.bz2`, `.mgh.zst`, ...): nibabel's opener reads them; the core reads gzip
    only (one zlib).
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


def _other_compression(path: String) -> Bool:
    """A volume file nibabel reads compressed with bzip2 or zstd (module note, NOT SERVED)."""
    var n = 0
    if mi_ends_with(path, ".bz2") or mi_ends_with(path, ".zst"):
        n = 4
    if n == 0:
        return False
    var b = path.as_bytes()
    var stem = String(path[byte=0:len(b) - n])
    return (mi_ends_with(stem, ".nii") or mi_ends_with(stem, ".hdr") or mi_ends_with(stem, ".img")
            or mi_ends_with(stem, ".mgh") or mi_ends_with(stem, ".mnc"))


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
        if not isfile(paths[0]):
            raise Error("FileNotFoundError: No such file or no access: '" + paths[0] + "'")
        var h = mi_file_unzipped(paths[0])
        if nifti_pair_magic(h):
            return nifti_parse(path, h^, True, paths[1])
        if len(h) < 348:
            raise mi_unknown(path)
        return analyze_parse(path, h^, paths[0], paths[1])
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
    if _other_compression(path):
        raise Error("NotImplementedError: " + path + " is compressed with bzip2 or zstd; Mojolearn reads volume files "
            + "uncompressed or gzipped (.gz)")
    raise mi_unknown(path)
