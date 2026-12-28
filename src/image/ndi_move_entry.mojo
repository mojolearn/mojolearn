# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ndimage's FOURIER FILTERS, shift AND rotate (lane w753, 2026-12-23): SciPy 1.18.1's scipy/ndimage/_fourier.py and the
two functions of _interpolation.py that image/fn_entry.mojo does not serve, each formed once per call and run on the
column of image/ndi_entry.mojo's instance (its table, its request: core/schema/functions/ndimage_fourier.json and
ndimage_filters.json).

  fourier_*    image/ndi_fourier.mojo's factor times each element of the transform: float32 for a real array, complex64
               for a complex one; fourier_shift's answer is always complex64
  shift        the spline prefilter, then a gather at o - shift
  rotate       the same with the plane's rotation about the centres (cos and sin of the degrees, exact at whole quarter
               turns); the other axes keep their index
The request's own ints (image/ndi_admit.mojo NDI_Q_OPTION): 0 the real transform's n / the spline order, 1 prefilter,
2 reshape; its own float: rotate's angle."""
from checks.numerics import identical_mul64
from core.d64_words import dv, dw
from core.device_lent import on_device_array
from core.device_write import on_device
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FnResult, fn_shape_text
from core.special_elem_d64 import sx_cosdg, sx_sindg
from image.host.ndi_host import ndi_fourier_host
from image.host.resample_host import image_move_host
from image.image_plan import ImgStage, img_scipy_mode_word, img_stage
from image.ndi_admit import (
    NDI_A_OUTPUT, NDI_F_OPTION, NDI_F_SCALAR, NDI_LIST_AXES, NDI_LIST_FIRST, NDI_MAX_ELEMENTS, NdiRequest, ndi_input,
)
from image.ndi_lent import ImageFields, image_arg32
from image.ndi_pairs import ndi_is_complex, ndi_parts, ndi_weave
from image.ndi_device import ndi_fourier_device
from image.ndi_fourier import (
    NDI_FOURIER_BALL, NDI_FOURIER_DISC, NDI_FOURIER_GAUSSIAN, NDI_FOURIER_SHIFT, NDI_FOURIER_UNIFORM, NdiFourier,
)
from image.resample_body import IMG_MAX_RANK, IMG_MOVE_WORDS, IMG_RULE_ALIGNED
from image.resample_device import image_move_device


def _out(dtype: Int, there: Bool = False) -> ImageFields:
    """The call's one field; `there`: it stays on the device (lane w912)."""
    var names: List[String] = [String("out")]
    var dtypes: List[Int] = [dtype]
    return ImageFields(FnResult(names^, dtypes^), there)


def _fourier_run[DEVICE: Bool, KIND: Int](x: Int, f: NdiFourier, dst: Int, lent: Bool, stays: Bool) raises:
    comptime if DEVICE:
        ndi_fourier_device[KIND](x, f, dst, lent, stays)
    else:
        ndi_fourier_host[KIND](x, f, dst)


def ndi_fourier_call[DEVICE: Bool](r: NdiRequest, kind: Int, where: String) raises -> Int:
    """One Fourier filter: `kind` GAUSSIAN, UNIFORM, SHIFT, or DISC for the ellipsoid (its rank picks the body)."""
    var x = r.array(0)
    var lent = on_device_array(x)
    var rank = x.rank()
    if kind == NDI_FOURIER_DISC and rank > 3:
        raise Error("NotImplementedError: Only 1d, 2d and 3d inputs are supported")
    if x.count() > NDI_MAX_ELEMENTS // 2:
        raise Error("ValueError: " + where + ": input has " + String(x.count()) + " elements; at most "
                    + String(NDI_MAX_ELEMENTS // 2) + " are supported")
    var axis = r.axis(rank, where)
    var length = r.option(0)
    if length == 0:
        raise Error("ValueError: " + where + ": n is the length of the array before a real transform (above 0), or "
                    + "negative for a complex one")
    var pairs = x.dtype == FN_C64
    var f = NdiFourier(x.dims, r.reals(NDI_LIST_FIRST, r.f[unsafe_offset=NDI_F_SCALAR], rank), axis, length, pairs)
    var result = _out(FN_C64 if (pairs or kind == NDI_FOURIER_SHIFT) else FN_F32, lent and r.a[unsafe_offset=NDI_A_OUTPUT] == 0)
    var dst = result.alloc(0, x.dims)
    if f.n > 0:
        var stays = result.there()
        if kind == NDI_FOURIER_GAUSSIAN:
            _fourier_run[DEVICE, NDI_FOURIER_GAUSSIAN](x.address, f, dst, lent, stays)
        elif kind == NDI_FOURIER_SHIFT:
            _fourier_run[DEVICE, NDI_FOURIER_SHIFT](x.address, f, dst, lent, stays)
        elif kind == NDI_FOURIER_UNIFORM or rank == 1:
            _fourier_run[DEVICE, NDI_FOURIER_UNIFORM](x.address, f, dst, lent, stays)
        elif rank == 2:
            _fourier_run[DEVICE, NDI_FOURIER_DISC](x.address, f, dst, lent, stays)
        else:
            _fourier_run[DEVICE, NDI_FOURIER_BALL](x.address, f, dst, lent, stays)
    return result.mint()


struct _Move(Movable):
    """A moved gather being formed: the input's and the output's lengths (IMG_MAX_RANK of each), each axis' order (-1:
    it keeps its index) and its coordinate's words (image/resample_body.mojo `img_moved_coord`)."""
    var dims: List[Int]
    var made: List[Int]
    var orders: List[Int]
    var moves: List[Float32]

    def __init__(out self, dims: List[Int]):
        self.dims = List[Int](length=IMG_MAX_RANK, fill=1)
        self.orders = List[Int](length=IMG_MAX_RANK, fill=-1)
        self.moves = List[Float32](length=IMG_MAX_RANK * IMG_MOVE_WORDS, fill=Float32(0))
        for a in range(len(dims)):  # small-loop(rank <= IMG_MAX_RANK)
            self.dims[a] = dims[a]
        self.made = self.dims.copy()

    def axis(mut self, a: Int, order: Int, own: Float64, other: Float64, offset: Float64, partner: Int):
        self.orders[a] = order
        self.moves[IMG_MOVE_WORDS * a] = Float32(own)
        self.moves[IMG_MOVE_WORDS * a + 1] = Float32(other)
        self.moves[IMG_MOVE_WORDS * a + 2] = Float32(offset)
        self.moves[IMG_MOVE_WORDS * a + 3] = Float32(partner)


def _moved_part[DEVICE: Bool](src: List[Float32], stage: ImgStage, m: _Move, dst: List[Float32]) raises:
    """One part of a complex array through the moved gather."""
    comptime if DEVICE:
        image_move_device(Int(src.unsafe_ptr()), stage, m.moves, Int(dst.unsafe_ptr()))
    else:
        image_move_host(Int(src.unsafe_ptr()), stage, m.moves, Int(dst.unsafe_ptr()))
    _ = len(src)  # read through their addresses above
    _ = len(dst)


def ndi_move_call[DEVICE: Bool](r: NdiRequest, rotate: Bool, where: String) raises -> Int:
    """shift, or with `rotate` the rotation of a plane."""
    var order = r.option(0)
    if order < 0 or order > 5:
        raise Error("RuntimeError: spline order not supported")
    var x = ndi_input(r, where)
    var rank = x.rank()
    if rank > IMG_MAX_RANK:
        raise Error("ValueError: " + where + ": input must have at most " + String(IMG_MAX_RANK) + " dimensions, got "
                    + String(rank))
    if x.count() == 0:
        raise Error("ValueError: " + where + ": input is empty, shape " + fn_shape_text(x.dims))
    var mode = img_scipy_mode_word(r.mode_text())
    if mode < 0:
        raise Error("RuntimeError: boundary mode not supported")
    var m = _Move(x.dims)
    if rotate:
        _rotation(r, rank, order, m)
    else:
        var by = r.reals(NDI_LIST_FIRST, r.f[unsafe_offset=NDI_F_SCALAR], rank)
        for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
            m.axis(a, order, Float64(1), Float64(0), -by[a], a)
    var stage = img_stage(rank, m.dims, m.made, m.orders, mode, IMG_RULE_ALIGNED, r.option(1) != 0, Float32(r.cval()))
    var shape = List[Int]()
    var n = 1
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        shape.append(m.made[a])
        if m.made[a] > 0 and n > NDI_MAX_ELEMENTS // m.made[a]:
            raise Error("ValueError: " + where + ": the output would have more than " + String(NDI_MAX_ELEMENTS)
                        + " elements")
        n *= m.made[a]
    if ndi_is_complex(x):
        # scipy: the real and the imaginary part moved alike, cval belonging to the real one
        var pairs = _out(x.dtype)
        var to = pairs.alloc(0, shape)
        var parts = ndi_parts[DEVICE](x)
        var re = List[Float32](length=max(n, 1), fill=Float32(0))
        var im = List[Float32](length=max(n, 1), fill=Float32(0))
        var other = img_stage(rank, m.dims, m.made, m.orders, mode, IMG_RULE_ALIGNED, r.option(1) != 0, Float32(0))
        if n > 0:
            _moved_part[DEVICE](parts.re, stage, m, re)
            _moved_part[DEVICE](parts.im, other, m, im)
        ndi_weave[DEVICE](re, im, n, x.dtype == FN_C128, to)
        return pairs.mint()
    var result = _out(FN_F32, on_device(x.dtype) and r.a[unsafe_offset=NDI_A_OUTPUT] == 0)
    var dst = result.alloc(0, shape)
    var xf = image_arg32(x)
    if n > 0:
        comptime if DEVICE:
            image_move_device(xf.address, stage, m.moves, dst, xf.there, result.there())
        else:
            image_move_host(xf.address, stage, m.moves, dst)
    xf.keep()  # read through its address above
    if x.dtype == FN_F64:
        result.fields.widen(0)
    return result.mint()


def _rotation(r: NdiRequest, rank: Int, order: Int, mut m: _Move) raises:
    """scipy `rotate`: the plane's matrix [[c, s], [-s, c]] about the two planes' centres, the output plane large enough
    for the whole input when reshape is asked."""
    if rank < 2:
        raise Error("ValueError: input array should be at least 2D")
    var given = r.items(NDI_LIST_AXES)
    if len(given) != 2:
        raise Error("ValueError: axes should contain exactly two values")
    var plane = List[Int]()
    for k in range(2):  # small-loop(the plane's two axes)
        var a = Int(given[k])
        if Float64(a) != given[k]:
            raise Error("ValueError: axes should contain only integer values")
        if a < 0:
            a += rank
        if a < 0 or a >= rank:
            raise Error("ValueError: invalid rotation plane specified")
        plane.append(a)
    if plane[0] == plane[1]:
        raise Error("ValueError: invalid rotation plane specified")
    var first = min(plane[0], plane[1])
    var second = max(plane[0], plane[1])
    var angle = dw(r.f[unsafe_offset=NDI_F_OPTION])
    var c = dv(sx_cosdg(angle))
    var s = dv(sx_sindg(angle))
    var h = Float64(m.dims[first])
    var w = Float64(m.dims[second])
    if r.option(2) != 0:
        m.made[first] = _extent(identical_mul64(c, h), identical_mul64(s, w))
        m.made[second] = _extent(-identical_mul64(s, h), identical_mul64(c, w))
    var oh = Float64(m.made[first] - 1) / Float64(2)
    var ow = Float64(m.made[second] - 1) / Float64(2)
    m.axis(first, order, c, s, (h - 1) / 2 - (identical_mul64(c, oh) + identical_mul64(s, ow)), second)
    m.axis(second, order, c, -s, (w - 1) / 2 - (identical_mul64(c, ow) - identical_mul64(s, oh)), first)


def _extent(a: Float64, b: Float64) -> Int:
    """int(ptp of {0, a, b, a + b} + 0.5): the plane's length along one output axis."""
    var low = min(Float64(0), min(min(a, b), a + b))
    var high = max(Float64(0), max(max(a, b), a + b))
    return Int(high - low + Float64(0.5))
