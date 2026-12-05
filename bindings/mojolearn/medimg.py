# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes (lane nf-medimg, 2026-12-01): the Python door of the medimg family. Each public function is ONE
# native call, `_DOOR(op, args, _CONTEXT)`: the compiled door `x_medimg_call` (bindings/medimg_door.mojo, in both
# medimg bindings) admits the arguments, makes every refusal, selects the image that runs the call
# (`_mojolearn_x_medimg`, or its CPU column `_mojolearn_x_medimg_host` for device="cpu") and runs its table
# "mojolearn.medimg.v1" (medimg/plan.mojo) with the GIL released. Python here only forwards the arguments; the
# operation codes are the door's `MI_DOOR_*`.
"""Medical image analysis: segmentation metrics, connected regions, binary morphology and image registration.

The segmentation metrics follow ``monai.metrics`` and take one-hot arrays of shape
``(batch, channels, *spatial)`` with one to three spatial axes, every value 0 or 1, the way MONAI's
``compute_*`` functions do (:func:`mojolearn.adapters.medimage.one_hot` turns label maps into that form).
Every result is one value per batch item and channel:

* :func:`compute_dice`, :func:`compute_iou`, :func:`get_confusion_matrix` and
  :func:`compute_confusion_matrix_metric` (sensitivity, specificity, precision and the other rates MONAI names);
* :func:`compute_volume_similarity`, the volume similarity of SimpleITK's label overlap measures;
* :func:`compute_hausdorff_distance` (the maximum or a percentile, directed or not) and
  :func:`compute_average_surface_distance`, through an exact Euclidean distance transform with the voxel
  ``spacing`` you give.

Connected regions and binary morphology take an image of 1 to 3 dimensions:

* :func:`label` (``skimage.measure.label``), :func:`region_sizes` and
  :func:`get_largest_connected_component_mask` (MONAI);
* :func:`binary_erosion`, :func:`binary_dilation`, :func:`binary_opening`, :func:`binary_closing` and
  :func:`binary_fill_holes` (``scipy.ndimage``).

Registration aligns a moving image to a fixed one, in array-index coordinates:

* :func:`register_rigid` and :func:`register_affine` (SimpleITK's registration method's names: the
  ``'mean_squares'`` or ``'correlation'`` metric, a fixed number of gradient-descent steps per level of a
  multi-resolution pyramid of ``shrink_factors`` and ``smoothing_sigmas``) return the
  ``(matrix, offset)`` pair :func:`affine_transform` (``scipy.ndimage.affine_transform``) applies;
* :func:`demons_registration` (SimpleITK's ``DemonsRegistrationFilter``) returns a displacement field
  ``(ndim, *shape)``, which :func:`warp` applies and :func:`compose_displacement_fields` chains.

Metric results are float32, like MONAI's; masks are uint8 0 and 1; images and fields are float32. The computation runs on the installation's device, or on the CPU with
``device='cpu'``. In ``identical`` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Examples
--------
>>> import numpy as np, mojolearn
>>> y = np.zeros((1, 2, 8, 8), dtype=np.float32); y[0, 1, 2:6, 2:6] = 1; y[0, 0] = 1 - y[0, 1]
>>> p = np.zeros_like(y); p[0, 1, 3:7, 2:6] = 1; p[0, 0] = 1 - p[0, 1]
>>> dice = mojolearn.medimg.compute_dice(p, y, include_background=False)
>>> hd95 = mojolearn.medimg.compute_hausdorff_distance(p, y, percentile=95, spacing=(0.8, 0.8))
"""
from . import _backend as _medimg_backend
from . import _native_family_bridge as _medimg_bridge

__all__ = ["compute_dice", "compute_iou", "get_confusion_matrix", "compute_confusion_matrix_metric",
           "compute_volume_similarity", "compute_hausdorff_distance", "compute_average_surface_distance",
           "label", "region_sizes", "get_largest_connected_component_mask", "binary_fill_holes", "binary_erosion",
           "binary_dilation", "binary_opening", "binary_closing", "register_rigid", "register_affine",
           "demons_registration", "affine_transform", "warp", "compose_displacement_fields"]

# The medimg bindings (the GPU image and its CPU identical image), connected once, at this module's import, never
# on a call.
_medimg_bridge.connect_bindings("_mojolearn_x_medimg")
_CONTEXT = _medimg_bridge.shared_context()


def _connect():
    # glue: the door of the default tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_medimg"][_medimg_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.medimg needs the compiled _mojolearn_x_medimg binding: " + reason)
        return unavailable
    return record[0].x_medimg_call


_DOOR = _connect()


def compute_dice(y_pred, y, include_background=True, ignore_empty=True, num_classes=None, *, numeric_mode=None,
                 device=None):
    """Dice coefficient of every batch item and channel (``monai.metrics.compute_dice``).

    ``2 |y_pred and y| / (|y_pred| + |y|)``, counted over the spatial axes.

    Parameters
    ----------
    y_pred : array_like
        The prediction, one-hot, shape ``(batch, channels, *spatial)`` with 1 to 3 spatial axes, every value 0 or 1.
    y : array_like
        The ground truth, the same shape and form.
    include_background : bool, default True
        Whether to keep the first channel; False drops it.
    ignore_empty : bool, default True
        Where ``y`` is empty: NaN when True; when False, 1.0 if ``y_pred`` is empty too, else 0.0.
    num_classes : None
        MONAI's label-map form of ``y_pred``; only one-hot arrays are accepted here (None).
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    mojolearn.Array
        float32, shape ``(batch, channels)`` (one channel fewer without the background).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = np.zeros((2, 3, 16, 16, 16), dtype=np.float32); y[:, 1, 4:12, 4:12, 4:12] = 1
    >>> mojolearn.medimg.compute_dice(y, y).shape
    (2, 3)
    """
    return _DOOR(1, (None, y_pred, y, include_background, ignore_empty, num_classes, numeric_mode, device), _CONTEXT)


def compute_iou(y_pred, y, include_background=True, ignore_empty=True, *, numeric_mode=None, device=None):
    """Intersection over union (Jaccard index) of every batch item and channel (``monai.metrics.compute_iou``).

    ``|y_pred and y| / |y_pred or y|``, counted over the spatial axes.

    Parameters
    ----------
    y_pred, y : array_like
        One-hot prediction and ground truth, shape ``(batch, channels, *spatial)``, every value 0 or 1.
    include_background : bool, default True
        Whether to keep the first channel.
    ignore_empty : bool, default True
        Where ``y`` is empty: NaN when True; when False, 1.0 if the union is empty.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape ``(batch, channels)``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = np.zeros((1, 2, 4, 4), dtype=np.float32); y[0, 1, :2] = 1; y[0, 0] = 1 - y[0, 1]
    >>> mojolearn.medimg.compute_iou(y, y)
    """
    return _DOOR(2, (None, y_pred, y, include_background, ignore_empty, numeric_mode, device), _CONTEXT)


def get_confusion_matrix(y_pred, y, include_background=True, *, numeric_mode=None, device=None):
    """True positives, false positives, true negatives and false negatives of every batch item and channel
    (``monai.metrics.get_confusion_matrix``).

    Parameters
    ----------
    y_pred, y : array_like
        One-hot prediction and ground truth, shape ``(batch, channels, *spatial)``, every value 0 or 1.
    include_background : bool, default True
        Whether to keep the first channel.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape ``(batch, channels, 4)``: ``[tp, fp, tn, fn]``. The counts are exact integers; as float32
        words they are exact up to 2**24 voxels per volume.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = np.zeros((1, 2, 4, 4), dtype=np.float32); y[0, 1, :2] = 1; y[0, 0] = 1 - y[0, 1]
    >>> cm = mojolearn.medimg.get_confusion_matrix(y, y)
    >>> sens = mojolearn.medimg.compute_confusion_matrix_metric("sensitivity", cm)
    """
    return _DOOR(3, (None, y_pred, y, include_background, numeric_mode, device), _CONTEXT)


def compute_confusion_matrix_metric(metric_name, confusion_matrix, *, numeric_mode=None, device=None):
    """A rate computed from confusion counts (``monai.metrics.compute_confusion_matrix_metric``).

    Parameters
    ----------
    metric_name : str
        One of MONAI's names: ``'sensitivity'`` (``'recall'``, ``'tpr'``), ``'specificity'`` (``'tnr'``),
        ``'precision'`` (``'ppv'``), ``'negative predictive value'`` (``'npv'``), ``'miss rate'`` (``'fnr'``),
        ``'fall out'`` (``'fpr'``), ``'false discovery rate'`` (``'fdr'``), ``'false omission rate'`` (``'for'``),
        ``'prevalence threshold'`` (``'pt'``), ``'threat score'`` (``'ts'``, ``'csi'``), ``'accuracy'``
        (``'acc'``), ``'balanced accuracy'`` (``'ba'``), ``'f1 score'`` (``'f1'``),
        ``'matthews correlation coefficient'`` (``'mcc'``), ``'fowlkes mallows index'`` (``'fm'``),
        ``'informedness'`` (``'bm'``, ``'youden'``) and ``'markedness'`` (``'mk'``); spaces or underscores, any case.
    confusion_matrix : array_like
        Counts whose last axis is ``[tp, fp, tn, fn]``, as :func:`get_confusion_matrix` returns.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs; every device returns the same float32 words.

    Returns
    -------
    mojolearn.Array
        float32, the confusion matrix's shape without its last axis; NaN where the rate's denominator is 0.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> cm = np.array([[[8.0, 2.0, 85.0, 5.0]]], dtype=np.float32)
    >>> mojolearn.medimg.compute_confusion_matrix_metric("specificity", cm)
    """
    return _DOOR(4, (None, metric_name, confusion_matrix, numeric_mode, device), _CONTEXT)


def compute_volume_similarity(y_pred, y, include_background=True, *, numeric_mode=None, device=None):
    """Volume similarity of every batch item and channel (SimpleITK ``LabelOverlapMeasuresImageFilter``,
    ``GetVolumeSimilarity``, with ``y_pred`` as the source image).

    ``2 (|y_pred| - |y|) / (|y_pred| + |y|)``: 0 for equal volumes, positive when the prediction is larger.

    Parameters
    ----------
    y_pred, y : array_like
        One-hot prediction and ground truth, shape ``(batch, channels, *spatial)``, every value 0 or 1.
    include_background : bool, default True
        Whether to keep the first channel.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape ``(batch, channels)``; NaN where both are empty.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = np.zeros((1, 1, 6, 6), dtype=np.float32); y[0, 0, :3] = 1
    >>> mojolearn.medimg.compute_volume_similarity(y, y)
    """
    return _DOOR(5, (None, y_pred, y, include_background, numeric_mode, device), _CONTEXT)


def compute_hausdorff_distance(y_pred, y, include_background=False, distance_metric="euclidean", percentile=None,
                               directed=False, spacing=None, *, numeric_mode=None, device=None):
    """Hausdorff distance between the surfaces of prediction and ground truth
    (``monai.metrics.compute_hausdorff_distance``).

    The surface of a mask is its voxels with a face neighbour outside it. For every surface voxel of one mask the
    Euclidean distance to the nearest surface voxel of the other is read from an exact distance transform; the
    Hausdorff distance is the largest (or the ``percentile``) of these, the larger of the two directions unless
    ``directed``.

    Parameters
    ----------
    y_pred, y : array_like
        One-hot prediction and ground truth, shape ``(batch, channels, *spatial)`` with 1 to 3 spatial axes,
        every value 0 or 1.
    include_background : bool, default False
        Whether to keep the first channel.
    distance_metric : {'euclidean'}, default 'euclidean'
        The distance; MONAI's ``'chessboard'`` and ``'taxicab'`` are not supported.
    percentile : float, optional
        A percentile from 0 to 100 (95 gives the 95th-percentile Hausdorff distance), computed as
        ``torch.quantile``'s linear interpolation; None takes the maximum.
    directed : bool, default False
        Only the distances from the prediction's surface to the ground truth's.
    spacing : float or sequence of float, optional
        The voxel spacing, one value or one per spatial axis, for every batch item; None is 1 on every axis.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape ``(batch, channels)``: +inf where exactly one of the two masks is empty, NaN where both
        are.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = np.zeros((1, 2, 32, 32), dtype=np.float32); y[0, 1, 8:24, 8:24] = 1; y[0, 0] = 1 - y[0, 1]
    >>> p = np.roll(y, 2, axis=-1)
    >>> mojolearn.medimg.compute_hausdorff_distance(p, y, percentile=95, spacing=0.5)
    """
    return _DOOR(6, (None, y_pred, y, include_background, distance_metric, percentile, directed, spacing,
                     numeric_mode, device), _CONTEXT)


def compute_average_surface_distance(y_pred, y, include_background=False, symmetric=False,
                                     distance_metric="euclidean", spacing=None, *, numeric_mode=None, device=None):
    """Average surface distance from the prediction to the ground truth
    (``monai.metrics.compute_average_surface_distance``).

    The mean over the prediction's surface voxels of the Euclidean distance to the nearest surface voxel of the
    ground truth; with ``symmetric`` the mean over both surfaces' distances to the other.

    Parameters
    ----------
    y_pred, y : array_like
        One-hot prediction and ground truth, shape ``(batch, channels, *spatial)`` with 1 to 3 spatial axes,
        every value 0 or 1.
    include_background : bool, default False
        Whether to keep the first channel.
    symmetric : bool, default False
        Average over the distances of both surfaces.
    distance_metric : {'euclidean'}, default 'euclidean'
        The distance; MONAI's ``'chessboard'`` and ``'taxicab'`` are not supported.
    spacing : float or sequence of float, optional
        The voxel spacing, one value or one per spatial axis, for every batch item; None is 1 on every axis.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape ``(batch, channels)``: +inf where exactly one of the two masks is empty, NaN where both
        are. The sum is taken in a fixed order, so it can differ from MONAI's in the last digits.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> y = np.zeros((1, 2, 16, 16, 16), dtype=np.float32); y[0, 1, 4:12, 4:12, 4:12] = 1
    >>> y[0, 0] = 1 - y[0, 1]
    >>> mojolearn.medimg.compute_average_surface_distance(np.roll(y, 1, axis=2), y, symmetric=True)
    """
    return _DOOR(7, (None, y_pred, y, include_background, symmetric, distance_metric, spacing, numeric_mode,
                     device), _CONTEXT)


def label(label_image, background=None, return_num=False, connectivity=None, *, numeric_mode=None, device=None):
    """Label the connected regions of an integer image (``skimage.measure.label``).

    Neighbouring voxels with the same value belong to one region; voxels equal to ``background`` are labelled 0.
    Regions are numbered 1, 2, ... in the order of their first voxel in C (raster) order, as scikit-image numbers
    them.

    Parameters
    ----------
    label_image : array_like
        An image of 1 to 3 dimensions holding integers (any numeric dtype; values must be integers below 2**24 in
        magnitude).
    background : int, optional
        The background value; None is 0.
    return_num : bool, default False
        Also return the number of regions.
    connectivity : int, optional
        The largest number of axes a neighbour may differ along, 1 to ``ndim``; None is ``ndim`` (every voxel of
        the 3 x 3 x 3 neighbourhood).
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    labels : mojolearn.Array
        int64, the shape of ``label_image``.
    num : int
        The number of regions (with ``return_num``).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> img = np.array([[1, 1, 0, 2], [0, 1, 0, 2], [3, 0, 0, 0]])
    >>> labels, num = mojolearn.medimg.label(img, return_num=True, connectivity=1)
    >>> num
    3
    """
    return _DOOR(8, (None, label_image, background, return_num, connectivity, numeric_mode, device), _CONTEXT)


def region_sizes(label_image, *, numeric_mode=None, device=None):
    """The number of voxels of every label 0, 1, ..., ``max(label_image)``, as ``np.bincount`` of the flattened
    labels counts them.

    Parameters
    ----------
    label_image : array_like
        Non-negative integer labels (any numeric dtype), 1 to 3 dimensions, such as :func:`label` returns.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        int64, ``max(label_image) + 1`` counts; entry 0 is the background.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> mojolearn.medimg.region_sizes(np.array([[0, 1, 1], [2, 2, 2]]))
    """
    return _DOOR(9, (None, label_image, numeric_mode, device), _CONTEXT)


def get_largest_connected_component_mask(img, connectivity=None, num_components=1, *, numeric_mode=None,
                                         device=None):
    """Keep the largest connected regions of a binary image
    (``monai.transforms.utils.get_largest_connected_component_mask``).

    Parameters
    ----------
    img : array_like
        An image of 1 to 3 dimensions; every value other than 0 is foreground.
    connectivity : int, optional
        The largest number of axes a neighbour may differ along, 1 to ``ndim``; None is ``ndim``.
    num_components : int, default 1
        How many of the largest regions to keep. Regions of equal size are taken in the order of their first
        voxel.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        uint8 0 and 1, the shape of ``img`` (MONAI returns a bool mask).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> seg = np.zeros((10, 10), np.uint8); seg[1:4, 1:4] = 1; seg[6:8, 6:9] = 1
    >>> mojolearn.medimg.get_largest_connected_component_mask(seg)
    """
    return _DOOR(10, (None, img, connectivity, num_components, numeric_mode, device), _CONTEXT)


def binary_fill_holes(input, structure=None, output=None, origin=0, *, numeric_mode=None, device=None):
    """Fill the holes of a binary image (``scipy.ndimage.binary_fill_holes``): every background region that does
    not reach the image border becomes foreground.

    Parameters
    ----------
    input : array_like
        An image of 1 to 3 dimensions; every value other than 0 is foreground.
    structure : array_like, optional
        The connectivity of the background, a 3 x ... x 3 array; None is the face cross.
    output : None
        A new array is always returned.
    origin : 0
        The structure is centred.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        uint8 0 and 1 (scipy returns bool).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> ring = np.zeros((5, 5), np.uint8); ring[1:4, 1:4] = 1; ring[2, 2] = 0
    >>> mojolearn.medimg.binary_fill_holes(ring)
    """
    return _DOOR(11, (None, input, structure, output, origin, numeric_mode, device), _CONTEXT)


def _morph(op, input, structure, iterations, mask, output, border_value, origin, brute_force, numeric_mode, device):
    return _DOOR(op, (None, input, structure, iterations, mask, output, border_value, origin, brute_force,
                      numeric_mode, device), _CONTEXT)


def binary_erosion(input, structure=None, iterations=1, mask=None, output=None, border_value=0, origin=0,
                   brute_force=False, *, numeric_mode=None, device=None):
    """Binary erosion (``scipy.ndimage.binary_erosion``): a voxel stays foreground when every offset of the
    structure lands on foreground; outside the image reads ``border_value``.

    Parameters
    ----------
    input : array_like
        An image of 1 to 3 dimensions; every value other than 0 is foreground.
    structure : array_like, optional
        A 3 x ... x 3 array centred on the voxel; None is the face cross.
    iterations : int, default 1
        How many times to erode; less than 1 repeats until nothing changes.
    mask, output : None
        Not supported; a new array is always returned.
    border_value : int, default 0
        The value outside the image.
    origin : 0
        The structure is centred.
    brute_force : bool, default False
        Accepted for compatibility; the result is the same.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        uint8 0 and 1 (scipy returns bool).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> a = np.zeros((7, 7), np.uint8); a[1:6, 2:5] = 1
    >>> mojolearn.medimg.binary_erosion(a)
    """
    return _morph(12, input, structure, iterations, mask, output, border_value, origin, brute_force, numeric_mode,
                  device)


def binary_dilation(input, structure=None, iterations=1, mask=None, output=None, border_value=0, origin=0,
                    brute_force=False, *, numeric_mode=None, device=None):
    """Binary dilation (``scipy.ndimage.binary_dilation``): a voxel becomes foreground when the reflected structure
    centred on it covers a foreground voxel; outside the image reads ``border_value``.

    Parameters
    ----------
    input, structure, iterations, mask, output, border_value, origin, brute_force
        As in :func:`binary_erosion`.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        uint8 0 and 1.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> a = np.zeros((5, 5), np.uint8); a[2, 2] = 1
    >>> mojolearn.medimg.binary_dilation(a, iterations=2)
    """
    return _morph(13, input, structure, iterations, mask, output, border_value, origin, brute_force, numeric_mode,
                  device)


def binary_opening(input, structure=None, iterations=1, output=None, origin=0, mask=None, border_value=0,
                   brute_force=False, *, numeric_mode=None, device=None):
    """Binary opening (``scipy.ndimage.binary_opening``): ``iterations`` erosions, then as many dilations.

    Parameters
    ----------
    input, structure, iterations, output, origin, mask, border_value, brute_force
        As in :func:`binary_erosion`.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        uint8 0 and 1.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> a = np.zeros((7, 7), np.uint8); a[1:6, 1:6] = 1; a[0, 3] = 1
    >>> mojolearn.medimg.binary_opening(a)
    """
    return _morph(14, input, structure, iterations, mask, output, border_value, origin, brute_force, numeric_mode,
                  device)


def binary_closing(input, structure=None, iterations=1, output=None, origin=0, mask=None, border_value=0,
                   brute_force=False, *, numeric_mode=None, device=None):
    """Binary closing (``scipy.ndimage.binary_closing``): ``iterations`` dilations, then as many erosions.

    Parameters
    ----------
    input, structure, iterations, output, origin, mask, border_value, brute_force
        As in :func:`binary_erosion`.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        uint8 0 and 1.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> a = np.zeros((7, 7), np.uint8); a[1:6, 1:6] = 1; a[3, 3] = 0
    >>> mojolearn.medimg.binary_closing(a)
    """
    return _morph(15, input, structure, iterations, mask, output, border_value, origin, brute_force, numeric_mode,
                  device)


def _register(op, fixed, moving, metric, learning_rate, number_of_iterations, shrink_factors, smoothing_sigmas,
              numeric_mode, device):
    return _DOOR(op, (None, fixed, moving, metric, learning_rate, number_of_iterations, shrink_factors,
                      smoothing_sigmas, numeric_mode, device), _CONTEXT)


def register_rigid(fixed, moving, metric="mean_squares", learning_rate=1.0, number_of_iterations=100,
                   shrink_factors=(4, 2, 1), smoothing_sigmas=(2.0, 1.0, 0.0), *, numeric_mode=None, device=None):
    """Rigid registration: the rotation and translation that best map ``fixed`` onto ``moving``.

    The transform maps a fixed-image index ``x`` to the moving-image index ``R (x - c) + c + t``, with ``c`` the
    fixed image's centre, ``R`` a rotation (one angle in 2-D; in 3-D three angles composed as in SimpleITK's
    ``Euler3DTransform``) and ``t`` a translation. Each pyramid level smooths both images with a Gaussian of
    ``smoothing_sigmas`` voxels and shrinks them by ``shrink_factors``, then takes ``number_of_iterations``
    gradient-descent steps of the metric (every step runs: there is no early stop). The rotation's step is scaled
    by the inverse variance of the fixed image's centred index, so ``learning_rate`` moves angles and
    translations alike in voxels at the image's edge.

    Parameters
    ----------
    fixed, moving : array_like
        Images of 1 to 3 dimensions (the same number), any numeric dtype.
    metric : {'mean_squares', 'correlation'}, default 'mean_squares'
        SimpleITK's ``SetMetricAsMeanSquares`` (the mean of (m - f)^2) or ``SetMetricAsCorrelation`` (minus the
        squared normalized cross-correlation), over the fixed voxels that map inside the moving image.
    learning_rate : float, default 1.0
        The gradient-descent step.
    number_of_iterations : int, default 100
        Steps per pyramid level.
    shrink_factors : sequence of int, default (4, 2, 1)
        One factor per level, coarse to fine (at most 8 levels).
    smoothing_sigmas : sequence of float, default (2.0, 1.0, 0.0)
        The Gaussian's standard deviation in voxels, one per level.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    matrix : mojolearn.Array
        float32 ``(ndim, ndim)``.
    offset : mojolearn.Array
        float32 ``(ndim,)``: ``affine_transform(moving, matrix, offset, output_shape=fixed.shape)`` resamples the
        moving image onto the fixed one.
    metric_values : mojolearn.Array
        float32, the metric at the last step of each level.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> yy, xx = np.mgrid[:64, :64]
    >>> fixed = np.exp(-((yy - 30) ** 2 + (xx - 34) ** 2) / 80.0).astype(np.float32)
    >>> moving = np.roll(fixed, (3, -2), axis=(0, 1))
    >>> matrix, offset, values = mojolearn.medimg.register_rigid(fixed, moving, learning_rate=500.0)
    """
    return _register(16, fixed, moving, metric, learning_rate, number_of_iterations, shrink_factors,
                     smoothing_sigmas, numeric_mode, device)


def register_affine(fixed, moving, metric="mean_squares", learning_rate=1.0, number_of_iterations=100,
                    shrink_factors=(4, 2, 1), smoothing_sigmas=(2.0, 1.0, 0.0), *, numeric_mode=None, device=None):
    """Affine registration: the matrix and translation that best map ``fixed`` onto ``moving``.

    The transform maps a fixed-image index ``x`` to the moving-image index ``A (x - c) + c + t``; the matrix
    entries' steps are scaled as :func:`register_rigid` scales its angles. Every other parameter and the result are
    :func:`register_rigid`'s.

    Parameters
    ----------
    fixed, moving, metric, learning_rate, number_of_iterations, shrink_factors, smoothing_sigmas
        As in :func:`register_rigid`.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    matrix, offset, metric_values : mojolearn.Array
        As in :func:`register_rigid`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> zz, yy, xx = np.mgrid[:24, :24, :24]
    >>> fixed = np.exp(-((zz - 12) ** 2 + (yy - 11) ** 2 + (xx - 13) ** 2) / 30.0).astype(np.float32)
    >>> matrix, offset, _ = mojolearn.medimg.register_affine(fixed, fixed, shrink_factors=(2, 1),
    ...                                                       smoothing_sigmas=(1.0, 0.0))
    """
    return _register(17, fixed, moving, metric, learning_rate, number_of_iterations, shrink_factors,
                     smoothing_sigmas, numeric_mode, device)


def demons_registration(fixed, moving, number_of_iterations=50, standard_deviations=1.0,
                        initial_displacement_field=None, *, numeric_mode=None, device=None):
    """Deformable registration by Thirion's demons (SimpleITK ``DemonsRegistrationFilter``).

    Every iteration moves each voxel's displacement ``u`` by ``(f - m) grad f / (|grad f|^2 + (f - m)^2)``, with
    ``m`` the moving image read at ``x + u`` (linear interpolation) and ``grad f`` the fixed image's central
    difference, then smooths every plane of the field with a Gaussian of ``standard_deviations`` voxels. Every
    iteration runs (there is no early stop on the RMS change).

    Parameters
    ----------
    fixed, moving : array_like
        Images of the same shape, 1 to 3 dimensions.
    number_of_iterations : int, default 50
        The iterations.
    standard_deviations : float, default 1.0
        The Gaussian's standard deviation in voxels (one value for every axis); 0 does not smooth.
    initial_displacement_field : array_like, optional
        A starting field of shape ``(ndim, *fixed.shape)``; None starts from zero.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32 ``(ndim, *fixed.shape)``: plane ``i`` is the displacement along axis ``i`` in voxels, so
        ``warp(moving, field)`` is the moving image registered to the fixed one.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> yy, xx = np.mgrid[:48, :48]
    >>> fixed = np.exp(-((yy - 24) ** 2 + (xx - 24) ** 2) / 60.0).astype(np.float32)
    >>> moving = np.exp(-((yy - 26) ** 2 + (xx - 23) ** 2) / 60.0).astype(np.float32)
    >>> field = mojolearn.medimg.demons_registration(fixed, moving, number_of_iterations=100)
    """
    return _DOOR(18, (None, fixed, moving, number_of_iterations, standard_deviations, initial_displacement_field,
                      numeric_mode, device), _CONTEXT)


def affine_transform(input, matrix, offset=0.0, output_shape=None, output=None, order=3, mode="constant",
                     cval=0.0, prefilter=True, *, numeric_mode=None, device=None):
    """Apply an affine transform (``scipy.ndimage.affine_transform``): output voxel ``o`` reads the input at
    ``matrix @ o + offset``.

    Parameters
    ----------
    input : array_like
        An image of 1 to 3 dimensions.
    matrix : array_like
        ``(ndim, ndim)``, a diagonal ``(ndim,)``, or a homogeneous ``(ndim + 1, ndim + 1)`` matrix (its last column
        is then the offset).
    offset : float or sequence of float, default 0.0
        The offset, one value or one per axis.
    output_shape : sequence of int, optional
        The output's shape; None is the input's.
    output : None
        A new array is always returned.
    order : int, default 3
        Spline order 0 to 5.
    mode : str, default 'constant'
        scipy's boundary modes: ``'constant'``, ``'nearest'``, ``'reflect'``, ``'grid-mirror'``, ``'mirror'``,
        ``'wrap'``, ``'grid-wrap'``, ``'grid-constant'``.
    cval : float, default 0.0
        The value outside the input under ``'constant'``.
    prefilter : bool, default True
        Whether orders 2 to 5 run the spline prefilter first.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, ``output_shape``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> img = np.arange(16, dtype=np.float32).reshape(4, 4)
    >>> mojolearn.medimg.affine_transform(img, np.eye(2), offset=(0.5, 0.0), order=1)
    """
    return _DOOR(19, (None, input, matrix, offset, output_shape, output, order, mode, cval, prefilter,
                      numeric_mode, device), _CONTEXT)


def warp(image, displacement_field, order=1, mode="constant", cval=0.0, prefilter=True, *, numeric_mode=None,
         device=None):
    """Resample an image through a displacement field: output voxel ``x`` reads the image at
    ``x + displacement_field[:, x]`` (``scipy.ndimage.map_coordinates(image, grid + field)``; MONAI's ``Warp``
    without the batch axis).

    Parameters
    ----------
    image : array_like
        An image of 1 to 3 dimensions.
    displacement_field : array_like
        ``(ndim, *output_shape)``, in voxels, as :func:`demons_registration` returns.
    order : int, default 1
        Spline order 0 to 5 (1 is MONAI's ``'bilinear'``, 0 its ``'nearest'``).
    mode : str, default 'constant'
        scipy's boundary modes, as in :func:`affine_transform`.
    cval : float, default 0.0
        The value outside the image under ``'constant'``.
    prefilter : bool, default True
        Whether orders 2 to 5 run the spline prefilter first.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, the field's spatial shape.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> img = np.arange(16, dtype=np.float32).reshape(4, 4)
    >>> shift = np.zeros((2, 4, 4), np.float32); shift[1] = 1.0
    >>> mojolearn.medimg.warp(img, shift)
    """
    return _DOOR(20, (None, image, displacement_field, order, mode, cval, prefilter, numeric_mode, device),
                 _CONTEXT)


def compose_displacement_fields(first, second, *, numeric_mode=None, device=None):
    """Chain two displacement fields: the field ``c(x) = second(x) + first(x + second(x))`` (``first`` read
    linearly, its edge value outside), so ``warp(image, c)`` is ``warp(warp(image, first), second)`` up to
    interpolation.

    Parameters
    ----------
    first, second : array_like
        Fields of one shape ``(ndim, *spatial)``.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, the fields' shape.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> a = np.zeros((2, 8, 8), np.float32); a[0] = 1.0
    >>> b = np.zeros((2, 8, 8), np.float32); b[1] = -2.0
    >>> mojolearn.medimg.compose_displacement_fields(a, b)
    """
    return _DOOR(21, (None, first, second, numeric_mode, device), _CONTEXT)
