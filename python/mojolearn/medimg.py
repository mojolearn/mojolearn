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

Results are float32, like MONAI's. The computation runs on the installation's device, or on the CPU with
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
           "compute_volume_similarity", "compute_hausdorff_distance", "compute_average_surface_distance"]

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


def compute_confusion_matrix_metric(metric_name, confusion_matrix):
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
    return _DOOR(4, (None, metric_name, confusion_matrix), _CONTEXT)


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
