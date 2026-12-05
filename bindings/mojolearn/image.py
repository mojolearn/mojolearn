# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes (lane image-resample, 2026-11-29): the Python door of the image expansion lane. Each public
# function is ONE native call, `_DOOR(op, args, _CONTEXT)`: the compiled door `x_image_call`
# (bindings/x_image_door.mojo, in both image bindings) admits the arguments, makes every refusal, selects the image
# that runs the call (`_mojolearn_x_image`, or its CPU column `_mojolearn_x_image_host` for device="cpu") and runs
# its table "mojolearn.image.v1" (image/image_plan.mojo) with the GIL released. Python here only forwards the
# arguments; the operation codes are the door's `IMG_DOOR_*`.
"""Image and volume resampling: resize, rescale, spline zoom, arbitrary-coordinate interpolation, the B-spline
prefilter and resampling a volume to a target voxel spacing.

The functions follow the libraries they are named after:

* :func:`resize` and :func:`rescale` follow ``skimage.transform.resize`` and ``rescale`` (``convention='skimage'``,
  the default): bilinear and trilinear interpolation with ``order=1``, nearest with ``order=0``, B-splines up to
  ``order=5``, the boundary ``mode``, ``cval``, ``clip``, ``preserve_range`` and the Gaussian ``anti_aliasing``
  filter on downsampling. ``convention='pil'`` follows Pillow's ``Image.resize`` on floating-point images (its
  support-scaled box, bilinear, hamming, bicubic and lanczos filters, and nearest); ``convention='area'`` averages
  over windows as ``torch.nn.functional.interpolate(mode='area')`` does.
* :func:`zoom`, :func:`map_coordinates`, :func:`spline_filter` and :func:`spline_filter1d` follow
  ``scipy.ndimage``: spline orders 0 to 5 with the spline prefilter and the boundary modes ``'reflect'``,
  ``'grid-mirror'``, ``'mirror'``, ``'nearest'``, ``'constant'``, ``'grid-constant'``, ``'wrap'`` and
  ``'grid-wrap'``.
* :func:`resample_to_spacing` resamples a volume from one voxel spacing to another the way nnU-Net does, with a
  separate interpolation order for the out-of-plane axis of an anisotropic volume and a label mode for
  segmentations.

Arrays of any numeric dtype with 1 to 5 dimensions are accepted; the result is always a new float32
``mojolearn.Array``, computed in float32 (scikit-image returns float64 and ``scipy.ndimage`` the input's
dtype or the requested ``output``; here ``output`` must be None). The computation runs on the installation's device, or on the CPU with ``device='cpu'``.
In ``identical`` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Examples
--------
>>> import numpy as np, mojolearn
>>> img = np.arange(16, dtype=np.float32).reshape(4, 4)
>>> small = mojolearn.image.resize(img, (2, 2))
>>> big = mojolearn.image.zoom(img, 2.0, order=3)
"""
from . import _backend as _image_backend
from . import _native_family_bridge as _image_bridge

__all__ = ["resize", "rescale", "zoom", "map_coordinates", "spline_filter", "spline_filter1d",
           "resample_to_spacing"]

# The image bindings (the GPU image and its CPU identical image), connected once, at this module's import, never on
# a call.
_image_bridge.connect_bindings("_mojolearn_x_image")
_CONTEXT = _image_bridge.shared_context()


def _connect():
    # glue: the door of the default tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_image"][_image_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.image needs the compiled _mojolearn_x_image binding: " + reason)
        return unavailable
    return record[0].x_image_call


_DOOR = _connect()


def resize(image, output_shape, order=None, mode="reflect", cval=0.0, clip=True, preserve_range=False,
           anti_aliasing=None, anti_aliasing_sigma=None, *, convention="skimage", resample=None, box=None,
           reducing_gap=None, numeric_mode=None, device=None):
    """Resize an image or a volume to ``output_shape``.

    With ``convention='skimage'`` this is ``skimage.transform.resize``. With ``'pil'`` it is Pillow's
    ``Image.resize`` applied to every resized axis in turn, from the last; with ``'area'`` each output sample is
    the mean of the input samples its window covers.

    Parameters
    ----------
    image : array_like
        The input, 1 to 5 dimensions of any numeric dtype.
    output_shape : sequence of int
        The output's lengths. With one length fewer than ``image`` has axes, the last axis (channels) keeps its
        length; with more, ``image`` is read with trailing axes of length 1.
    order : int, optional
        Spline order 0 to 5 (``'skimage'`` only): 0 nearest, 1 bilinear / trilinear, 3 cubic. Default 0 for a
        bool image, else 1.
    mode : {'constant', 'edge', 'symmetric', 'reflect', 'wrap'}, default 'reflect'
        How the input is extended beyond its edges (``'skimage'`` only).
    cval : float, default 0.0
        The value outside the edges for ``mode='constant'`` (``'skimage'`` only).
    clip : bool, default True
        Clip the output to the input's range (widened to ``cval`` under ``'constant'``; ``'skimage'`` only).
    preserve_range : bool, default False
        Keep an integer image's values instead of scaling them to [0, 1] (unsigned) or [-1, 1] (signed)
        (``'skimage'`` only).
    anti_aliasing : bool, optional
        Smooth with a Gaussian before downsampling (``'skimage'`` only). Default: True when any axis shrinks,
        unless the image is bool or an integer image with ``order=0``.
    anti_aliasing_sigma : float or sequence of float, optional
        The Gaussian's standard deviation per axis; default ``max(0, (factor - 1) / 2)`` with ``factor`` the
        input length over the output length.
    convention : {'skimage', 'pil', 'area'}, default 'skimage'
        Whose arithmetic to follow.
    resample : {'nearest', 'box', 'bilinear', 'hamming', 'bicubic', 'lanczos'} or int, optional
        Pillow's filter (``'pil'`` only; Pillow's codes 0 to 5 are accepted). Default ``'bicubic'``, Pillow's
        default. A bool image is resized with ``'nearest'``, as Pillow resizes a binary image.
    box : sequence of float, optional
        The source region (``'pil'`` only): ``(left, upper, right, lower)`` for a 2-D image, else one
        ``(start, stop)`` pair per resized axis, flattened. Default: the whole image.
    reducing_gap : float, optional
        Pillow's two-step resize (``'pil'`` only, ignored for ``'nearest'``): each resized axis is first reduced by
        the integer factor ``int(extent / size / reducing_gap)`` (block means, as Pillow's ``Image.reduce``) when
        any factor exceeds 1, then resized with the filter. Must be 1.0 or greater. Default None: one step.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    mojolearn.Array
        float32, of shape ``output_shape`` (plus the kept channel axis).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> img = np.random.default_rng(0).random((64, 64, 3), dtype=np.float32)
    >>> out = mojolearn.image.resize(img, (32, 48))
    >>> out.shape
    (32, 48, 3)
    >>> pil = mojolearn.image.resize(img, (32, 48), convention="pil", resample="bilinear")
    """
    return _DOOR(1, (None, image, output_shape, order, mode, cval, clip, preserve_range, anti_aliasing,
                     anti_aliasing_sigma, convention, resample, box, reducing_gap, numeric_mode, device), _CONTEXT)


def rescale(image, scale, order=None, mode="reflect", cval=0.0, clip=True, preserve_range=False,
            anti_aliasing=None, anti_aliasing_sigma=None, *, channel_axis=None, numeric_mode=None, device=None):
    """Scale an image or a volume by ``scale`` (``skimage.transform.rescale``).

    The output length of each axis is ``max(round(scale * length), 1)``; the result is :func:`resize` to that
    shape with the same options.

    Parameters
    ----------
    image : array_like
        The input, 1 to 5 dimensions of any numeric dtype.
    scale : float or sequence of float
        One factor for every spatial axis, or one per spatial axis.
    order, mode, cval, clip, preserve_range, anti_aliasing, anti_aliasing_sigma
        As in :func:`resize` with ``convention='skimage'``.
    channel_axis : int, optional
        The axis that holds channels; it is not scaled.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> vol = np.zeros((20, 30, 40), dtype=np.float32)
    >>> mojolearn.image.rescale(vol, 0.5).shape
    (10, 15, 20)
    """
    return _DOOR(2, (None, image, scale, order, mode, cval, clip, preserve_range, anti_aliasing, anti_aliasing_sigma,
                     channel_axis, numeric_mode, device), _CONTEXT)


def zoom(input, zoom, output=None, order=3, mode="constant", cval=0.0, prefilter=True, *, grid_mode=False,
         numeric_mode=None, device=None):
    """Zoom an array with spline interpolation (``scipy.ndimage.zoom``).

    Parameters
    ----------
    input : array_like
        The input, 1 to 5 dimensions.
    zoom : float or sequence of float
        The factor along each axis; the output length is ``round(length * zoom)``.
    output : None
        Only None is accepted; the result is a new float32 Array.
    order : int, default 3
        Spline order 0 to 5.
    mode : str, default 'constant'
        One of 'reflect', 'grid-mirror', 'mirror', 'nearest', 'constant', 'grid-constant', 'wrap', 'grid-wrap'.
    cval : float, default 0.0
        The value outside the input for the constant modes.
    prefilter : bool, default True
        Apply the spline prefilter first (orders above 1), so the spline passes through the samples.
    grid_mode : bool, default False
        False: the first and last samples of each axis stay aligned. True: the pixel edges stay aligned (the
        convention of image resizing).
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> a = np.arange(12, dtype=np.float32).reshape(3, 4)
    >>> mojolearn.image.zoom(a, (2, 1.5), order=1).shape
    (6, 6)
    """
    return _DOOR(3, (None, input, zoom, output, order, mode, cval, prefilter, grid_mode, numeric_mode, device),
                 _CONTEXT)


def map_coordinates(input, coordinates, output=None, order=3, mode="constant", cval=0.0, prefilter=True, *,
                    numeric_mode=None, device=None):
    """Interpolate an array at given coordinates (``scipy.ndimage.map_coordinates``).

    Parameters
    ----------
    input : array_like
        The input, 1 to 5 dimensions.
    coordinates : array_like
        Shape ``(input.ndim, ...)``: column ``coordinates[:, i, ...]`` is the position (in input index units) of
        output element ``i, ...``. The output has shape ``coordinates.shape[1:]``.
    output : None
        Only None is accepted.
    order : int, default 3
        Spline order 0 to 5.
    mode : str, default 'constant'
        As in :func:`zoom`.
    cval : float, default 0.0
        The value outside the input for the constant modes.
    prefilter : bool, default True
        Apply the spline prefilter first (orders above 1).
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, of shape ``coordinates.shape[1:]``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> a = np.arange(12, dtype=np.float32).reshape(4, 3)
    >>> mojolearn.image.map_coordinates(a, [[0.5, 2], [0.5, 1]], order=1)
    """
    return _DOOR(4, (None, input, coordinates, output, order, mode, cval, prefilter, numeric_mode, device), _CONTEXT)


def spline_filter(input, order=3, output=None, mode="mirror", *, numeric_mode=None, device=None):
    """The multidimensional B-spline prefilter (``scipy.ndimage.spline_filter``): the coefficients whose spline
    of degree ``order`` passes through the samples.

    Parameters
    ----------
    input : array_like
        The input, 1 to 5 dimensions.
    order : int, default 3
        Spline order 0 to 5; orders 0 and 1 return the input's values.
    output : None
        Only None is accepted; the coefficients are a new float32 Array (SciPy's default is
        ``numpy.float64``; a dtype or an array raises ValueError).
    mode : str, default 'mirror'
        The boundary the coefficients assume, as in :func:`zoom`.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, the input's shape.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> c = mojolearn.image.spline_filter(np.eye(8, dtype=np.float32), order=3)
    """
    return _DOOR(5, (None, input, order, output, mode, numeric_mode, device), _CONTEXT)


def spline_filter1d(input, order=3, axis=-1, output=None, mode="mirror", *, numeric_mode=None, device=None):
    """The B-spline prefilter along one axis (``scipy.ndimage.spline_filter1d``).

    Parameters
    ----------
    input : array_like
        The input, 1 to 5 dimensions.
    order : int, default 3
        Spline order 0 to 5; orders 0 and 1 return the input's values.
    axis : int, default -1
        The axis to filter along.
    output : None
        Only None is accepted, as in :func:`spline_filter`.
    mode : str, default 'mirror'
        As in :func:`spline_filter`.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, the input's shape.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> c = mojolearn.image.spline_filter1d(np.eye(8, dtype=np.float32), axis=0)
    """
    return _DOOR(6, (None, input, order, axis, output, mode, numeric_mode, device), _CONTEXT)


def resample_to_spacing(data, current_spacing, new_spacing, *, is_seg=False, order=3, order_z=0,
                        force_separate_z=None, separate_z_anisotropy_threshold=3.0, channel_axis=None,
                        numeric_mode=None, device=None):
    """Resample a volume from ``current_spacing`` to ``new_spacing`` as nnU-Net does.

    The new length of each spatial axis is ``round(current / new * length)``. When the spacing (the current one,
    else the new one) is anisotropic, ``max / min > separate_z_anisotropy_threshold``, and exactly one axis has the
    largest spacing, that axis is resampled separately: the other axes first with ``order``, then that axis with
    ``order_z`` (mode ``'nearest'``). Otherwise every axis is resampled together with ``order``. Images are
    interpolated as ``skimage.transform.resize`` with ``mode='edge'``, no anti-aliasing and the output clipped to
    each channel's (and, separately resampled, each slice's) range; with ``is_seg=True`` the values are labels:
    each label's one-hot mask is resampled with the order's spline and each output takes the largest label whose
    resampled mask reaches one half (above one half along a separately resampled axis), else 0; order 0 takes the
    nearest label. Labels at order 2 to 5 must be integers below 2**24 in magnitude, at most 65536 values from the
    smallest to the largest.

    Parameters
    ----------
    data : array_like
        A 2-D or 3-D volume, with an optional channel axis.
    current_spacing, new_spacing : float or sequence of float
        The voxel size along each spatial axis.
    is_seg : bool, default False
        The values are segmentation labels.
    order : int, default 3
        The interpolation order, 0 to 5, for images and labels alike. nnU-Net's planner resamples labels with
        ``order=1``; pass it with ``is_seg=True``.
    order_z : int, default 0
        The order along a separately resampled axis.
    force_separate_z : bool, optional
        True or False forces the decision (True resamples the axis of the largest current spacing separately);
        None applies the anisotropy rule. None is what nnU-Net's planner passes; nnU-Net's resampling function
        itself defaults to False.
    separate_z_anisotropy_threshold : float, default 3.0
        The anisotropy ratio above which one axis is resampled separately.
    channel_axis : int, optional
        The axis that holds channels (nnU-Net's data are channel first: 0).
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, the volume at the new spacing.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> ct = np.random.default_rng(0).random((1, 40, 64, 64), dtype=np.float32)
    >>> out = mojolearn.image.resample_to_spacing(ct, (5.0, 0.8, 0.8), (1.0, 1.0, 1.0), channel_axis=0)
    >>> out.shape
    (1, 200, 51, 51)
    >>> seg = np.random.default_rng(0).integers(0, 3, (1, 40, 64, 64))
    >>> lab = mojolearn.image.resample_to_spacing(seg, (5.0, 0.8, 0.8), (1.0, 1.0, 1.0), is_seg=True, order=3,
    ...                                           order_z=1, channel_axis=0)
    """
    return _DOOR(7, (None, data, current_spacing, new_spacing, is_seg, order, order_z, force_separate_z,
                     separate_z_anisotropy_threshold, channel_axis, numeric_mode, device), _CONTEXT)


# The admission context's native owner slots (the Array storage owners the door pins through a call), connected
# once at import, as every family module that admits arrays connects them.
from ._native_owner_lifetime import connect_owner_context as _connect_owner_context  # noqa: E402
_connect_owner_context(_CONTEXT)
