# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NIBABEL.LOAD IN CORE (lane formats2, 2026-12-07; brief item 1): which reader takes a volume file, as nibabel.load
chose the image class that the old mojolearn.adapters.medimage `_nifti` used for every file that was not DICOM.
nibabel tries its classes in order, each taking the files whose extension (any case, a `.gz` after it) it knows and
whose header it recognises:

  .nii, .nii.gz                      NIfTI-1 / NIfTI-2 single (magic "n+1" / "n+2")   medimg/formats_nifti.mojo
  .hdr, .img (each maybe .gz)        NIfTI-1 / NIfTI-2 pair ("ni1" / "ni2"), else    medimg/formats_nifti.mojo
                                     SPM2 / SPM99 Analyze 7.5 (a 348-byte header)    medimg/formats_analyze.mojo
  .mgh, .mgz, .mgh.gz                FreeSurfer MGH                                  medimg/formats_mgh.mojo
  .par, .rec                         Philips PAR/REC                                 medimg/formats_parrec.mojo
  .mnc                               MINC1 (NetCDF) / MINC2 (HDF5): refused by name: the repository has no HDF5 or
                                     NetCDF reader (rg hdf5 / h5ad: none; AnnData's .h5ad is read by its own
                                     adapter's library)
  anything else, or a header no class recognises: nibabel's "Cannot work out file type".

Every reader answers the one voxel source (NiftiFile) that nifti_volume and nifti_fill read: the slicing along
slice_axis, the MedicalImage fields and the parallel voxel fill are one body for every format. `format` stays
"nifti" for all of them, as Python returned it for every nibabel image.

CARE: once per read: one existence check, one extension test, the chosen reader's one read per file. State: none."""
from std.os.path import isfile
from medimg.formats_io import mi_ends_with, mi_file_unzipped
from medimg.formats_nifti import (
    NiftiFile, nifti_open, nifti_parse, nifti_pair_magic, mi_is_pair_path, mi_pair_paths, mi_unknown,
)
from medimg.formats_analyze import analyze_parse
from medimg.formats_mgh import mgh_is_path, mgh_open
from medimg.formats_parrec import parrec_is_path, parrec_open


def mi_open_volume(path: String) raises -> NiftiFile:
    """The volume file at `path` read by the class nibabel.load chooses (module note)."""
    if not isfile(path):
        raise Error("FileNotFoundError: No such file or no access: '" + path + "'")
    if mi_ends_with(path, ".nii") or mi_ends_with(path, ".nii.gz"):
        return nifti_open(path)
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
    if mi_ends_with(path, ".mnc") or mi_ends_with(path, ".mnc.gz"):
        raise Error("NotImplementedError: " + path + " is a MINC file (MINC1 is NetCDF, MINC2 is HDF5); Mojolearn "
            + "reads NIfTI, Analyze, MGH / MGZ and PAR/REC volumes and DICOM series")
    raise mi_unknown(path)
