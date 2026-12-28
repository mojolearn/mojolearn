# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A name of scipy.interpolate that is another function here under other arguments (lane w804, 2026-12-23): the older Rbf, which
is the radial basis system of rbf_interpolator without a polynomial. It writes the words of a request and calls that
function's own driver, so there is one body of the numbers; under a `norm` other than the euclidean one the distances are
interpolate/norm_run.mojo's (lane w806). make_splrep, which is make_interp_spline at s = 0, is in
interpolate/curve_entry.mojo and writes its request the same way. No state."""
from checks.numerics import identical_mul64, identical_pow64
from core.device_lent import LentAnswers
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult
from interpolate.admit import (
    INTERPOLATE_FN_ADDRESSES, INTERPOLATE_FN_FLOATS, INTERPOLATE_FN_INTS, IP_DTYPES, IP_LIST, IP_P, InterpArray, ip_field,
    ip_finite, ip_items, ip_ranges_of,
)
from interpolate.field_entry import rbf_values
from interpolate.norm_run import rbf_with_norm
from interpolate.piece_entry import axis_turned
from interpolate.run import InterpRun
from interpolate.words import NORM_EUCLIDEAN, RBF_LINEAR, RBF_MULTIQUADRIC, RBF_QUINTIC, RBF_THIN_PLATE


struct InterpRequest(Movable):
    """The words of a call that a function makes of another one here: nothing given, every number 0. (Its pointers are made
    here and nowhere else; the caller names the request after the call, `keep`.)"""
    var a: List[Int]
    var q: List[Int]
    var f: List[Float64]

    def __init__(out self):
        self.a = List[Int](length=INTERPOLATE_FN_ADDRESSES, fill=0)
        self.q = List[Int](length=INTERPOLATE_FN_INTS, fill=0)
        self.f = List[Float64](length=INTERPOLATE_FN_FLOATS, fill=0.0)

    def lend(mut self, k: Int, array: InterpArray):
        """Array k of the call, on the side it is on."""
        self.a[k] = array.address
        self.q[IP_DTYPES + k] = DEVICE_ARRAY_BIT if array.lent else 0
        self.q[9 * k] = len(array.dims)
        for e in range(len(array.dims)):  # small-loop(the axes: at most 8)
            self.q[9 * k + 1 + e] = array.dims[e]

    def addresses(mut self) -> FnIntPtr:
        return self.a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def ints(mut self) -> FnIntPtr:
        return self.q.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def floats(mut self) -> FnF64Ptr:
        return self.f.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def keep(self):
        """Named after the call that reads the words."""
        pass


struct _Rows[DEVICE: Bool](Movable):
    """n points of d coordinates, a row a point, from one array a coordinate: a host list, or, where a coordinate lies on the
    device, words of a run there."""
    var words: List[Float64]
    var run: List[InterpRun[Self.DEVICE]]
    var at: Int
    var n: Int
    var d: Int

    def __init__(out self, parts: List[InterpArray], d: Int, n: Int) raises:
        self.words = List[Float64]()
        self.run = List[InterpRun[Self.DEVICE]]()
        self.at = 0
        self.n = n
        self.d = d
        var lent = False
        for e in range(d):  # small-loop(the coordinates)
            lent = lent or parts[e].lent
        if lent:
            var laid = InterpRun[Self.DEVICE](2 * n * d)
            for e in range(d):  # driver-loop: over the coordinates' arrays
                laid.load(e * n, parts[e].address, n, parts[e].lent)
            self.at = axis_turned(laid, 0, d, n, 1)
            self.run.append(laid^)
            return
        self.words = List[Float64](length=n * d, fill=0.0)
        for e in range(d):  # small-loop(the coordinates)
            var from_at = parts[e].f64()
            for i in range(n):  # admission: the call's points laid as rows
                self.words[i * d + e] = from_at[unsafe_offset=i]

    def array(self) -> InterpArray:
        """The points where they lie; this value is named after the last run that reads them."""
        var dims: List[Int] = [self.n, self.d]
        if len(self.run) > 0:
            return InterpArray(self.run[0].address(self.at), dims^, True)
        return InterpArray(self.words, dims^)

    def keep(mut self) raises:
        """Named after the last run that reads the points. Waits where they are on the device."""
        if len(self.run) > 0:
            self.run[0].finish()


def fn_rbf_legacy[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """rbf(args, xi, function, epsilon, smooth, norm, mode): the lists at IP_LIST (the coordinates of the nodes, then the
    values) and at 2 (the coordinates asked for). 0 the kernel (RBF_*), 1 whether epsilon is given, 2 mode 'N-D', 3 the
    distance (NORM_*); floats epsilon, smooth."""
    var given = ip_items(a, IP_LIST)
    var asked = ip_items(a, 2)
    var d = len(given) - 1
    if d < 1:
        raise Error("ValueError: mojolearn.interpolate.rbf: args are the coordinates of the nodes, then their values: at least "
                    + "2 arrays, got " + String(len(given)))
    ref values = given[d]
    var several = q[unsafe_offset=IP_P + 2] != 0
    var n = given[0].count()
    if several and len(values.dims) != 2:
        raise Error("ValueError: mojolearn.interpolate.rbf: with mode='N-D' the values are (n, m)")
    for e in range(d):  # small-loop(the coordinates)
        if given[e].count() != n:
            raise Error("ValueError: All arrays must be equal length.")
    if (values.dims[0] if several else values.count()) != n:
        raise Error("ValueError: All arrays must be equal length.")
    if n == 0:
        raise Error("ValueError: mojolearn.interpolate.rbf: there are no nodes")
    if len(asked) != d:
        raise Error("ValueError: mojolearn.interpolate.rbf: the nodes have " + String(d) + " coordinates, the points asked for "
                    + String(len(asked)))
    for e in range(1, d):  # small-loop(the coordinates)
        if asked[e].dims != asked[0].dims:
            raise Error("ValueError: Array lengths must be equal")
    var count = asked[0].count()
    var node_rows = _Rows[DEVICE](given, d, n)
    var nodes = node_rows.array()
    var point_rows = _Rows[DEVICE](asked, d, count)
    var kind = q[unsafe_offset=IP_P]
    var call = InterpRequest()
    if kind >= RBF_MULTIQUADRIC and kind != RBF_THIN_PLATE:  # (the others have no scale)
        var epsilon = f[unsafe_offset=0]
        if q[unsafe_offset=IP_P + 1] == 0:  # the mean distance between the nodes of a box: its volume a node, to the power 1 / axes
            var volume = 1.0
            var axes = 0
            var low = List[Float64]()  # the box of the nodes
            var high = List[Float64]()
            ip_ranges_of(nodes, n, d, low, high)
            for e in range(d):  # small-loop(the coordinates)
                if high[e] != low[e]:
                    volume = identical_mul64(volume, high[e] - low[e])
                    axes += 1
            if axes == 0:
                raise Error("ZeroDivisionError: float division by zero")
            epsilon = volume / Float64(n)
            if axes > 1:
                epsilon = identical_pow64(epsilon, 1.0 / Float64(axes))
        if epsilon == 0.0:
            raise Error("ZeroDivisionError: float division by zero")
        call.f[1] = 1.0 / epsilon
        call.q[IP_P + 3] = 1
    # rbf_interpolator's system is K' + smoothing I with K' = -K for three kernels; the older one's is K - smooth I
    var turned = kind == RBF_LINEAR or kind == RBF_QUINTIC or kind == RBF_MULTIQUADRIC
    call.f[0] = f[unsafe_offset=1] if turned else -f[unsafe_offset=1]
    call.q[IP_P + 2] = kind
    call.q[IP_P + 4] = 1
    call.q[IP_P + 5] = -1  # no polynomial
    var curves = values.dims[1] if several else 1
    var value_shape: List[Int] = [n, curves]
    var heights = InterpArray(values.address, value_shape^, values.lent)
    var points = point_rows.array()
    var shape = asked[0].dims.copy()
    if curves > 1:
        shape.append(curves)
    var size = count * curves
    var norm = q[unsafe_offset=IP_P + 3]
    if norm == NORM_EUCLIDEAN:
        call.lend(0, nodes)
        call.lend(1, heights)
        call.lend(2, points)
        var made = rbf_values[DEVICE](call.addresses(), call.ints(), call.floats(), False, shape)
        call.keep()
        node_rows.keep()  # read through their addresses above
        point_rows.keep()
        return made^
    else:
        for e in range(d + 1):  # small-loop(the coordinates and the values)
            ip_finite(given[e], String("ValueError: mojolearn.interpolate.rbf: args must be finite"))
        for e in range(d):  # small-loop(the coordinates)
            ip_finite(asked[e], String("ValueError: mojolearn.interpolate.rbf: xi must be finite"))
        var fields = ip_field(String("f"))
        if size == 0:
            _ = fields.alloc(0, shape)
            return fields^
        var scale = call.f[1] if call.q[IP_P + 3] != 0 else 1.0
        var found = rbf_with_norm[DEVICE](nodes, heights, points, n, curves, count, d, norm, kind,
                                          identical_mul64(scale, scale), call.f[0])
        var kept = LentAnswers(nodes.lent or heights.lent or points.lent)
        found.write(kept, fields, 0, shape)  # (the call's one wait at its end)
        node_rows.keep()  # read through their addresses above
        point_rows.keep()
        kept.give(fields)
        return fields^
