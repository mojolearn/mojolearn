# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
#
# Engineering notes (lane med-image-io-1, 2026-11-28; Andrew: U-Net is the standard of medical image segmentation,
# and GPU training elsewhere is not repeatable).
#
# WHAT THIS IS. A front-end in the sense of AGENTS.md "Framework adapters are the same API in another format": it
# computes nothing. Files are decoded by the community's own readers (nibabel for NIfTI and the other formats it
# reads, nibabel.nicom over pydicom for DICOM): voxel values, the rescale slope and intercept, slice positions,
# the slice order key (`slice_indicator`), affines, spacings and orientation codes are all the libraries' own
# values. Our code only moves axes (NumPy transpose views), stacks the decoded slices of a series into one array
# and makes it C-contiguous float32 for the convolution layers (`numpy.ascontiguousarray`, a layout copy), and
# writes results back through the same libraries. The two steps that are arithmetic on data are made by
# public Mojolearn calls, never here: label map -> one channel per class (`one_hot`: `ops.Session.take` of
# identity rows, then `permute`) and logits -> label map (`predict_labels`: the model's own predict with the
# argmax over the class channels on its executor, first maximum wins). The loops below run over files, slices of a series being written, volumes of a training set, and axes
# (model structure), never over voxel values.
#
# WHAT A PIPELINE ALSO NEEDS, AND WHERE IT IS (none of it is written here; each is computation):
#   intensity normalisation (z-score, min-max)   mojolearn.StandardScaler / MinMaxScaler fitted on
#                                                X.reshape(-1, 1) (one statistic over the training set);
#                                                per-image statistics: a gap, no per-sample scaler kernel
#   clipping a CT window                         gap for a kernel lane (no public clip over an array outside a
#                                                Session; `ops.Session` elementwise min/max can compose it)
#   resampling to a target spacing               mojolearn.image.resample_to_spacing (nnU-Net's rule), resize,
#                                                zoom (audit-api: built in the 2026-11-29 wave)
#   reorientation to a canonical frame           nibabel.as_closest_canonical (the library's own, a permutation
#                                                and flips; the caller applies it before read_image)
#   patch or tile extraction                     gap for a kernel lane (strided windows of a volume)
#   augmentation (flips, rotations, elastic)     flips: Sequential.flip and sliding_window_inference's
#                                                mirror_axes; rotations and elastic: gap for a kernel lane
#   3-D U-Net on volumes                         mojolearn.UNet with a 3-D size (Conv3d, MaxPool3d,
#                                                ConvTranspose3d in the tape)
#   DICOM SEG objects (highdicom)                design row: write_dicom writes a derived image series, which
#                                                every viewer overlays; DICOM SEG needs its own writer library
#
# QUALIFICATION. Like the Torch and MAX adapters: no identity lanes, verifier rows or sabotage arms of its own (the
# estimators' lanes are the identity evidence). Its tests are Python boundary tests
# (bindings/mojolearn/tests/test_medimage_adapter.py) and the installed-wheel smoke phase `medimage` of
# tools/adapter_wheel_smoke.py (tools/check_medimage_adapter.py).
"""Read medical images into Mojolearn and write segmentations back.

``mojolearn.adapters.medimage`` turns NIfTI volumes and DICOM series into
the arrays Mojolearn's convolution layers and :func:`mojolearn.UNet` take,
and writes predicted masks back so that they line up with the scan in a
viewer. Reading and decoding are done by nibabel and pydicom; the
orientation, spacing and header of each file are kept beside its array.

Arrays are 2-D slices, channels first: an image is
``(n_slices, channels, height, width)`` float32 and a mask
``(n_slices, height, width)`` of integer labels. Element
``[k, c, a, b]`` is voxel ``(a, b)`` of slice ``k``, with ``a`` and ``b``
the two in-plane axes in the file's own order (for DICOM, the row and the
column), so no axis is flipped and the file's affine still applies.

A typical session::

    from mojolearn.adapters import medimage

    X, masks = medimage.read_pairs(["case1.nii.gz"], ["case1_seg.nii.gz"], classes=3)
    model = mojolearn.UNet(1, 3, X.shape[2:], depth=3, base_channels=16)
    model = model.compile(loss="dice_ce", optimizer="adam", lr=1e-3)
    model = model.fit(X, masks, epochs=20, batch_size=8, seed=0)

    scan = medimage.read_image("case2.nii.gz")
    labels = medimage.predict_labels(model, scan.array)
    medimage.write_mask(labels, scan, "case2_seg.nii.gz")

Importing ``mojolearn`` never imports nibabel or pydicom. This module
needs both, and refuses with an install hint when either is missing
(``pip install "mojolearn[medimage]"``).

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
"""
import copy as _copy
import operator as _operator
import os as _os

from .._optional_numpy import require_numpy as _require_numpy

__all__ = ["MedicalImage", "read_image", "read_mask", "read_pairs", "one_hot", "predict_labels", "write_nifti",
           "write_dicom", "write_mask"]


def _import_readers():
    try:
        import nibabel
        import pydicom.dataset
        import pydicom.sequence
        import pydicom.uid
        from nibabel.nicom import dicomwrappers
    except ImportError as exc:
        from .._optional import absent as _absent, refuse_missing as _refuse_missing
        _refuse_missing(exc, "nibabel" if _absent(exc, "nibabel") else "pydicom", feature="mojolearn.adapters.medimage",
                        package="nibabel and pydicom", extra="medimage")
    return nibabel, pydicom, dicomwrappers


_nib, _pydicom, _dicomwrappers = _import_readers()
_np = _require_numpy("mojolearn.adapters.medimage")

from .. import ops as _ops  # noqa: E402  (after the refusal above, so a missing reader is named first)

#: The world axes of a DICOM affine are the patient's LPS axes: x grows to the patient's left, y to posterior, z
#: to superior. `nibabel.aff2axcodes` takes the (negative, positive) label pair of each world axis.
_LPS_LABELS = (("R", "L"), ("A", "P"), ("I", "S"))
#: Elements of the source slices that describe the source's pixel values, not a label image (display windows,
#: lookup tables, value ranges, padding values); write_dicom leaves them out.
_SOURCE_PIXEL_ELEMENTS = ("WindowCenter", "WindowWidth", "WindowCenterWidthExplanation", "VOILUTSequence",
                          "ModalityLUTSequence", "RescaleType", "SmallestImagePixelValue", "LargestImagePixelValue",
                          "PixelPaddingValue", "PixelPaddingRangeLimit")


class MedicalImage:
    """An image or mask read from a file, with the file's geometry.

    Attributes
    ----------
    array : numpy.ndarray
        ``(n_slices, channels, height, width)`` float32 for an image read
        with :func:`read_image`; ``(n_slices, height, width)`` integer
        labels for a mask read with :func:`read_mask`.
    affine : numpy.ndarray
        The ``(4, 4)`` voxel-to-world matrix the reader reports: for NIfTI
        the file's affine (RAS+ millimetres), for DICOM nibabel's affine of
        the first slice of the series (LPS patient millimetres), mapping
        ``(row, column, slice)``.
    spacing : tuple of float
        Voxel size along the file's three voxel axes, in millimetres.
    orientation : tuple of str
        The world direction of each voxel axis, as ``nibabel.aff2axcodes``
        reports it (``('R', 'A', 'S')`` and so on).
    slice_axis : int
        The voxel axis the slices were taken along.
    format : {'nifti', 'dicom'}
        The kind of file it came from.
    header : object
        The NIfTI header (``None`` for DICOM).
    datasets : tuple of pydicom.Dataset
        The DICOM slices in array order (empty for NIfTI).
    """

    __slots__ = ("array", "affine", "spacing", "orientation", "slice_axis", "format", "header", "datasets",
                 "_order", "_voxel_shape", "_image_class")

    def __init__(self, array, affine, spacing, orientation, slice_axis, format, header, datasets, order,
                 voxel_shape, image_class):
        self.array = array
        self.affine = affine
        self.spacing = spacing
        self.orientation = orientation
        self.slice_axis = slice_axis
        self.format = format
        self.header = header
        self.datasets = datasets
        # the voxel axes (slice, a, b) the array's axes 0, -2, -1 were taken from; None for a 2-D file
        self._order = order
        self._voxel_shape = voxel_shape
        self._image_class = image_class

    def __repr__(self):
        return (f"MedicalImage(format={self.format!r}, shape={tuple(self.array.shape)}, "
                f"dtype={self.array.dtype}, spacing={self.spacing}, orientation={self.orientation})")


# ---------------------------------------------------------------------------- reading

def _is_dicom(source):
    """A directory, a list or tuple of files, or one file named *.dcm is DICOM; any other file is read by nibabel."""
    if isinstance(source, (list, tuple)):
        return True
    path = _os.fspath(source)
    return _os.path.isdir(path) or path.lower().endswith(".dcm")


def _dicom_files(source):
    if isinstance(source, (list, tuple)):
        files = [_os.fspath(f) for f in source]
    else:
        path = _os.fspath(source)
        if not _os.path.isdir(path):
            files = [path]
        else:
            # every regular file of the directory except the DICOMDIR index; a file that is not DICOM raises
            # pydicom's own error
            files = [_os.path.join(path, name) for name in sorted(_os.listdir(path))  # glue: over the files
                     if name.upper() != "DICOMDIR" and _os.path.isfile(_os.path.join(path, name))]
    if not files:
        raise ValueError(f"no DICOM files in {source!r}")
    return files


def _slice_axis(slice_axis):
    try:
        axis = None if isinstance(slice_axis, bool) else _operator.index(slice_axis)
    except TypeError:
        axis = None
    if axis is None or not -3 <= axis <= 2:
        raise ValueError(f"slice_axis must be 0, 1 or 2; got {slice_axis!r}")
    return axis % 3


def _slices(data, axis, channels_first):
    """`data` (a 2-D, 3-D or 4-D voxel array, the 4th axis channels) as slices along `axis`: (slice, a, b) with the
    in-plane axes in file order, and for images a channel axis after the slice axis. Transposes are views; the
    order (slice, a, b) is returned so a mask can be put back."""
    nd = data.ndim
    if nd == 2:
        view = data[None]
        order = None
    elif nd == 3 or (nd == 4 and channels_first):
        order = (axis,) + tuple(a for a in range(3) if a != axis)  # glue: over the three voxel axes
        view = data.transpose(order + ((3,) if nd == 4 else ()))
    else:
        raise ValueError(f"expected a 2-D or 3-D volume{' (or 4-D with channels last)' if channels_first else ''}; "
                         f"got shape {tuple(data.shape)}")
    if channels_first:
        # (slice, a, b[, c]) -> (slice, c, a, b): a view
        view = view[:, None] if view.ndim == 3 else view.transpose(0, 3, 1, 2)
    return view, order


def _nifti(path, axis, image):
    img = _nib.load(_os.fspath(path))
    # The decoding is nibabel's: get_fdata applies the file's scl_slope and scl_inter and returns float32;
    # dataobj without get_fdata gives the stored labels in their stored integer type.
    data = img.get_fdata(dtype=_np.float32) if image else _np.asanyarray(img.dataobj)
    view, order = _slices(data, axis, image)
    array = _np.ascontiguousarray(view)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])  # glue: the header's three voxel sizes
    return MedicalImage(array, img.affine, zooms, tuple(_nib.aff2axcodes(img.affine)), axis if order else None,
                        "nifti", img.header, (), order, tuple(img.shape[:3]), type(img))


def _dicom(source, image):
    wrappers = [_dicomwrappers.wrapper_from_file(f) for f in _dicom_files(source)]  # glue: over the files
    first = wrappers[0]
    if not all(first.is_same_series(w) for w in wrappers[1:]):  # glue: over the files
        raise ValueError("the DICOM files belong to more than one series; read each series on its own")
    if len(wrappers) > 1:
        # the slice order is nibabel's: each slice's position along the slice normal (`slice_indicator`)
        keys = [w.slice_indicator for w in wrappers]  # glue: over the files
        if any(k is None for k in keys):  # glue: over the files
            raise ValueError("a DICOM slice has no ImagePositionPatient or ImageOrientationPatient, so the "
                             "series cannot be put in order")
        wrappers = [wrappers[k] for k in sorted(range(len(keys)), key=keys.__getitem__)]  # glue: file order
    # get_data is nibabel's decoding with the slice's own RescaleSlope and RescaleIntercept applied
    planes = [w.get_data() for w in wrappers]  # glue: over the files
    if any(p.ndim != 2 for p in planes):  # glue: over the files
        raise ValueError("each DICOM file must hold one 2-D image (multi-frame and mosaic files are not read)")
    volume = _np.stack(planes)
    array = _np.ascontiguousarray(volume[:, None], dtype=_np.float32) if image else volume
    first = wrappers[0]
    affine = first.affine
    return MedicalImage(array, affine, tuple(first.voxel_sizes), tuple(_nib.aff2axcodes(affine, _LPS_LABELS)),
                        2, "dicom", None, tuple(w.dcm_data for w in wrappers), None,  # glue: over the files
                        (volume.shape[1], volume.shape[2], volume.shape[0]), None)


def read_image(source, *, slice_axis=2):
    """Read an image as 2-D slices, channels first.

    Parameters
    ----------
    source : str, path, or list of str
        A NIfTI file (``.nii`` or ``.nii.gz``; any other volume nibabel
        reads also works), or a DICOM series: a directory of its files, a
        list of the files, or one ``.dcm`` file.
    slice_axis : {0, 1, 2}, default 2
        For a volume file, the voxel axis to take the slices along (2: the
        third axis, the axial slices of most scans). A DICOM series is
        always read slice by slice, in the order of the slices' positions.

    Returns
    -------
    MedicalImage
        ``array`` is ``(n_slices, channels, height, width)`` float32: one
        channel, or for a 4-D NIfTI file the fourth axis as channels.
        Voxel values are the file's values after its rescale slope and
        intercept, as the reader decodes them.
    """
    if _is_dicom(source):
        return _dicom(source, True)
    return _nifti(source, _slice_axis(slice_axis), True)


def read_mask(source, *, slice_axis=2):
    """Read a label map as 2-D slices.

    Parameters
    ----------
    source : str, path, or list of str
        A NIfTI file or a DICOM series, as for :func:`read_image`, holding
        integer labels ``0`` to ``classes - 1``.
    slice_axis : {0, 1, 2}, default 2
        As for :func:`read_image`; use the same value as for the images.

    Returns
    -------
    MedicalImage
        ``array`` is ``(n_slices, height, width)`` in the file's integer
        type.
    """
    if _is_dicom(source):
        return _dicom(source, False)
    return _nifti(source, _slice_axis(slice_axis), False)


def one_hot(labels, classes, *, device=None):
    """One channel per class from a label map: the masks a U-Net fit takes.

    Parameters
    ----------
    labels : array of int, shape (n_samples, *spatial)
        Integer labels ``0`` to ``classes - 1``.
    classes : int
        Number of classes (the model's output channels).
    device : str or None, default None
        Device to compute on, as for :class:`mojolearn.ops.Session`.

    Returns
    -------
    numpy.ndarray
        ``(n_samples, classes, *spatial)`` float32: channel ``c`` is 1.0
        where the label is ``c`` and 0.0 elsewhere. A label outside
        ``[0, classes)`` raises an error that names it and its position.
    """
    labels = _np.ascontiguousarray(labels)
    if labels.dtype.kind not in "iu":
        raise TypeError(f"labels must be integers; got {labels.dtype} (save the mask with an integer data type)")
    nd = labels.ndim
    with _ops.Session(device=device) as s:
        rows = s.take(s.tensor(_np.eye(classes, dtype=_np.float32)), labels.reshape(-1), axis=0)
        grid = s.reshape(rows, tuple(labels.shape) + (classes,))
        return s.numpy(s.permute(grid, (0, nd) + tuple(range(1, nd))))  # glue: the axis order


def predict_labels(model, X, *, device=None, dtype="float32"):
    """The label map a segmentation model predicts: the class of largest logit at every pixel.

    Parameters
    ----------
    model : Sequential
        A fitted segmentation model, such as one built with
        :func:`mojolearn.UNet`, whose predictions are ``classes`` logits
        per pixel.
    X : array, shape (n_samples, channels, *spatial)
        The images, as :func:`read_image` returns them.
    device : str or None, default None
        Not used: the labels are computed on the device the model runs on.
    dtype : {'float32', 'float16'}, default 'float32'
        The precision of the model's predict, as for
        :meth:`mojolearn.Sequential.predict` (``'float16'``: as under
        ``torch.autocast(dtype=torch.float16)``). The accepted values are
        ``'float32'``, ``'float16'`` and ``'half'``; ``'bfloat16'`` and any
        other value are refused.

    Returns
    -------
    numpy.ndarray
        ``(n_samples, *spatial)`` int32 labels. Among equal logits the
        lowest class wins.
    """
    # one estimator call: the model's own predict with the argmax over the class channels on its executor; only
    # the labels come back (lane small-fixes-1: the logits no longer come down to be uploaded again)
    return model._predict_labels(X, dtype)


def read_pairs(images, masks, classes, *, slice_axis=2, device=None):
    """Training arrays from image files and their mask files.

    Parameters
    ----------
    images : source or list of sources
        One image per entry, each as :func:`read_image` takes it (to give a
        DICOM series as a list of files, put that list in the list).
    masks : source or list of sources
        The label map of each image, in the same order and with the same
        number of slices and in-plane size.
    classes : int
        Number of classes.
    slice_axis : {0, 1, 2}, default 2
        As for :func:`read_image`, for every file.
    device : str or None, default None
        Device for the one-hot conversion, as for :func:`one_hot`.

    Returns
    -------
    X : numpy.ndarray
        ``(n_slices, channels, height, width)`` float32, the slices of
        every image in order.
    masks : numpy.ndarray
        ``(n_slices, classes, height, width)`` float32, for
        ``fit(X, masks)`` with ``loss="dice"`` or ``loss="dice_ce"``.
    """
    single = lambda v: [v] if isinstance(v, (str, _os.PathLike)) else list(v)  # noqa: E731
    images, masks = single(images), single(masks)
    if len(images) != len(masks) or not images:
        raise ValueError(f"give one mask per image; got {len(images)} images and {len(masks)} masks")
    xs, ys = [], []
    for image_source, mask_source in zip(images, masks):  # glue: over the volumes
        image = read_image(image_source, slice_axis=slice_axis)
        mask = read_mask(mask_source, slice_axis=slice_axis)
        if image.array.shape[:1] + image.array.shape[2:] != mask.array.shape:
            raise ValueError(f"{mask_source!r} has slices of shape {tuple(mask.array.shape)}, and its image "
                             f"{image_source!r} {tuple(image.array.shape[:1] + image.array.shape[2:])}")
        xs.append(image.array)
        ys.append(mask.array)
    X = xs[0] if len(xs) == 1 else _np.concatenate(xs)
    labels = ys[0] if len(ys) == 1 else _np.concatenate(ys)
    return X, one_hot(labels, classes, device=device)


# ---------------------------------------------------------------------------- writing

def _labels(labels):
    labels = _np.asarray(labels)
    if labels.ndim == 4 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if labels.ndim != 3:
        raise ValueError(f"labels must be (n_slices, height, width); got shape {tuple(labels.shape)}")
    return labels


def write_nifti(labels, like, path, *, dtype="uint8"):
    """Write a label map as a NIfTI file aligned with an image read by :func:`read_image`.

    Parameters
    ----------
    labels : array, shape (n_slices, height, width)
        Integer labels, as :func:`predict_labels` returns them.
    like : MedicalImage
        The image the labels were predicted from (read from a NIfTI file).
    path : str or path
        The file to write (``.nii`` or ``.nii.gz``).
    dtype : str or numpy dtype, default "uint8"
        Data type stored in the file; use ``"int16"`` for more than 255
        classes.

    Returns
    -------
    str
        ``path``. The file has the image's affine and header (its
        orientation, spacing and coordinate codes), so viewers overlay it
        on the scan.
    """
    if like.format != "nifti":
        raise ValueError(f"write_nifti needs an image read from a NIfTI file; this one is {like.format}")
    labels = _labels(labels)
    if like._order is None:
        volume = labels[0]
    else:
        volume = labels.transpose(tuple(like._order.index(a) for a in range(3)))  # glue: the axis order
    if tuple(volume.shape) != like._voxel_shape[:volume.ndim]:
        raise ValueError(f"labels of shape {tuple(labels.shape)} do not match the image's voxels "
                         f"{like._voxel_shape}")
    # The new image takes the source's affine and a copy of its header (nibabel resets the scaling and sets the
    # shape from the labels); the stored type is set on the new image's own header, and nibabel converts on save.
    image = like._image_class(volume, like.affine, like.header)
    image.header.set_data_dtype(_np.dtype(dtype))
    _nib.save(image, _os.fspath(path))
    return _os.fspath(path)


def write_dicom(labels, like, directory, *, series_description="Mojolearn segmentation"):
    """Write a label map as a DICOM series aligned with a series read by :func:`read_image`.

    Each slice becomes one file that keeps the source slice's patient,
    study, frame of reference and geometry (position, orientation, pixel
    spacing) and references the source image, in a new series of derived
    images whose pixel values are the labels.

    Parameters
    ----------
    labels : array, shape (n_slices, rows, columns)
        Integer labels ``0`` to ``65535``, as :func:`predict_labels`
        returns them.
    like : MedicalImage
        The series the labels were predicted from (read from DICOM).
    directory : str or path
        Directory for the new files (created when missing).
    series_description : str, default "Mojolearn segmentation"
        The new series' description.

    Returns
    -------
    list of str
        The files written, one per slice in array order.
    """
    if like.format != "dicom":
        raise ValueError(f"write_dicom needs an image read from a DICOM series; this one is {like.format}")
    labels = _labels(labels)
    if labels.shape[0] != len(like.datasets) or tuple(labels.shape[1:]) != like._voxel_shape[:2]:
        raise ValueError(f"labels of shape {tuple(labels.shape)} do not match the series' "
                         f"{len(like.datasets)} slices of {like._voxel_shape[:2]}")
    directory = _os.fspath(directory)
    _os.makedirs(directory, exist_ok=True)
    series_uid = _pydicom.uid.generate_uid()
    pixels = labels.astype(_np.uint16)  # the 16-bit unsigned words DICOM stores (a type conversion)
    written = []
    for k, source in enumerate(like.datasets):  # glue: over the slices, one file each
        ds = _copy.deepcopy(source)
        for keyword in _SOURCE_PIXEL_ELEMENTS:  # glue: over element names
            if keyword in ds:
                delattr(ds, keyword)
        if getattr(ds, "file_meta", None) is None:
            ds.file_meta = _pydicom.dataset.FileMetaDataset()
        ds.set_pixel_data(pixels[k], "MONOCHROME2", 16)  # Rows, Columns, bits, transfer syntax, a new SOP UID
        if "RescaleSlope" in ds or "RescaleIntercept" in ds:
            ds.RescaleSlope, ds.RescaleIntercept = 1, 0
        ds.SeriesInstanceUID = series_uid
        ds.SeriesDescription = series_description
        ds.ImageType = ["DERIVED", "SECONDARY"]
        reference = _pydicom.dataset.Dataset()
        reference.ReferencedSOPClassUID = source.SOPClassUID
        reference.ReferencedSOPInstanceUID = source.SOPInstanceUID
        ds.SourceImageSequence = _pydicom.sequence.Sequence([reference])
        ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        if "TransferSyntaxUID" not in ds.file_meta:
            ds.file_meta.TransferSyntaxUID = _pydicom.uid.ExplicitVRLittleEndian
        path = _os.path.join(directory, f"mask_{k:05d}.dcm")
        ds.save_as(path, enforce_file_format=True)
        written.append(path)
    return written


def write_mask(labels, like, destination, **options):
    """Write a label map in the format of the image it was predicted from.

    Calls :func:`write_nifti` (``destination`` a file) for an image read
    from a NIfTI file and :func:`write_dicom` (``destination`` a directory)
    for a DICOM series; ``options`` are passed on.
    """
    if like.format == "dicom":
        return write_dicom(labels, like, destination, **options)
    return write_nifti(labels, like, destination, **options)
