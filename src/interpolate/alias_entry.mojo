# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A name of scipy.interpolate that is another function here under other arguments (lane w804, 2026-12-23): the older Rbf, which
is the radial basis system of rbf_interpolator without a polynomial. It writes the words of a request and calls that
function's own driver, so there is one body of the numbers; under a `norm` other than the euclidean one the distances are
interpolate/norm_run.mojo's (lane w806). make_splrep, which is make_interp_spline at s = 0, is in
interpolate/curve_entry.mojo and writes its request the same way. No state."""
from checks.numerics import identical_mul64, identical_pow64
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, fn_numbers
from interpolate.admit import (
    INTERPOLATE_FN_ADDRESSES, INTERPOLATE_FN_FLOATS, INTERPOLATE_FN_INTS, IP_LIST, IP_P, InterpArray, ip_field, ip_finite,
    ip_items, ip_write,
)
from interpolate.field_entry import fn_rbf
from interpolate.norm_run import rbf_with_norm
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
        """Array k of the call."""
        self.a[k] = array.address
        self.extents(k, array.dims)

    def lend_list(mut self, k: Int, values: List[Float64], dims: List[Int]):
        """A list of this function's as array k; the caller names it after the call."""
        self.a[k] = Int(values.unsafe_ptr())
        self.extents(k, dims)

    def extents(mut self, k: Int, dims: List[Int]):
        self.q[9 * k] = len(dims)
        for e in range(len(dims)):  # small-loop(the axes: at most 8)
            self.q[9 * k + 1 + e] = dims[e]

    def addresses(mut self) -> FnIntPtr:
        return self.a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def ints(mut self) -> FnIntPtr:
        return self.q.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def floats(mut self) -> FnF64Ptr:
        return self.f.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def keep(self):
        """Named after the call that reads the words."""
        pass


def _field(made: FnResult, which: Int) -> List[Float64]:
    """The float64 numbers of the which-th field allocated, copied."""
    ref data = made.fields[which].data
    return fn_numbers(Int(data.unsafe_ptr()), len(data) // 8)


def _rows(parts: List[InterpArray], d: Int, n: Int) -> List[Float64]:
    """n points of d coordinates, a row a point, from one array a coordinate."""
    var rows = List[Float64](length=n * d, fill=0.0)
    for e in range(d):  # small-loop(the coordinates)
        var from_at = parts[e].f64()
        for i in range(n):  # admission: the call's points laid as rows
            rows[i * d + e] = from_at[i]
    return rows^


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
    var several = q[IP_P + 2] != 0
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
    var nodes = _rows(given, d, n)
    var points = _rows(asked, d, count)
    var kind = q[IP_P]
    var call = InterpRequest()
    if kind >= RBF_MULTIQUADRIC and kind != RBF_THIN_PLATE:  # (the others have no scale)
        var epsilon = f[0]
        if q[IP_P + 1] == 0:  # the mean distance between the nodes of a box: its volume a node, to the power 1 / axes
            var volume = 1.0
            var axes = 0
            for e in range(d):  # small-loop(the coordinates)
                var low = nodes[e]
                var high = nodes[e]
                for i in range(n):  # admission: the box of the nodes
                    low = min(low, nodes[i * d + e])
                    high = max(high, nodes[i * d + e])
                if high != low:
                    volume = identical_mul64(volume, high - low)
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
    call.f[0] = f[1] if turned else -f[1]
    call.q[IP_P + 2] = kind
    call.q[IP_P + 4] = 1
    call.q[IP_P + 5] = -1  # no polynomial
    var curves = values.dims[1] if several else 1
    var node_shape: List[Int] = [n, d]
    var value_shape: List[Int] = [n, curves]
    var point_shape: List[Int] = [count, d]
    call.lend_list(0, nodes, node_shape)
    call.a[1] = values.address
    call.extents(1, value_shape)
    call.lend_list(2, points, point_shape)
    var found = List[Float64]()
    var size = count * curves
    var norm = q[IP_P + 3]
    if norm == NORM_EUCLIDEAN:
        var made = fn_rbf[DEVICE](call.addresses(), call.ints(), call.floats())
        _ = len(nodes) + len(points)  # read through the addresses above
        if size > 0:
            found = _field(made, 0)
    else:
        for e in range(d + 1):  # small-loop(the coordinates and the values)
            ip_finite(given[e], String("ValueError: mojolearn.interpolate.rbf: args must be finite"))
        for e in range(d):  # small-loop(the coordinates)
            ip_finite(asked[e], String("ValueError: mojolearn.interpolate.rbf: xi must be finite"))
        if size > 0:
            var scale = call.f[1] if call.q[IP_P + 3] != 0 else 1.0
            found = rbf_with_norm[DEVICE](nodes, values.numbers(), points, n, curves, count, d, norm, kind,
                                          identical_mul64(scale, scale), call.f[0])
    call.keep()
    var shape = asked[0].dims.copy()
    if curves > 1:
        shape.append(curves)
    var fields = ip_field(String("f"))
    ip_write(fields, 0, found, shape)
    return fields^
