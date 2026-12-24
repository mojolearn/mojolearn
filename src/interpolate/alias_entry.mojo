# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Names of scipy.interpolate that are another function here under other arguments (lane w804, 2026-12-23): make_splrep, which
is make_interp_spline at s = 0 and splrep's smoothing above it, and the older Rbf, which is the radial basis system of
rbf_interpolator without a polynomial. Each writes the words of a request and calls that function's own driver, so there
is one body of the numbers. No state."""
from checks.numerics import identical_mul64, identical_pow64
from core.fn_entry_kit import FN_F64, FN_I64, FnF64Ptr, FnIntPtr, FnResult
from interpolate.admit import (
    INTERPOLATE_FN_ADDRESSES, INTERPOLATE_FN_FLOATS, INTERPOLATE_FN_INTS, IP_LIST, IP_P, InterpArray, ip_items, ip_one,
    ip_write,
)
from interpolate.field_entry import fn_rbf
from interpolate.spline_entry import fn_make_interp_spline, fn_smooth
from interpolate.words import RBF_LINEAR, RBF_MULTIQUADRIC, RBF_QUINTIC, RBF_THIN_PLATE


struct _Request(Movable):
    """The words of a call this module makes: nothing given, every number 0."""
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

    def extents(mut self, k: Int, dims: List[Int]):
        self.q[9 * k] = len(dims)
        for e in range(len(dims)):  # small-loop(the axes: at most 8)
            self.q[9 * k + 1 + e] = dims[e]


def _field(made: FnResult, which: Int) -> List[Float64]:
    """The float64 numbers of the which-th field allocated, copied."""
    ref data = made.fields[which].data
    var from_at = data.unsafe_ptr().bitcast[Float64]()
    var values = List[Float64](capacity=len(data) // 8)
    for i in range(len(data) // 8):  # small-loop(a spline's coefficients)
        values.append(from_at[i])
    return values^


def fn_make_splrep[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """make_splrep(x, y, w, xb, xe, k, s, t, nest, bc_type). Arrays x, y, w, t; 0 k, 1 whether nest is given, 2 nest, 3 and 4
    whether xb and xe are, 5 bc_type (0 not-a-knot, 1 periodic); floats s, xb, xe."""
    var s = f[0]
    if not (s >= 0.0):
        raise Error("ValueError: `s` must be non-negative. Got s = " + String(s))
    var x = InterpArray(a, q, 0)
    var y = InterpArray(a, q, 1)
    var w = InterpArray(a, q, 2)
    var knots = InterpArray(a, q, 3)
    var k = q[IP_P]
    var periodic = q[IP_P + 5] != 0
    var call = _Request()
    call.lend(0, x)
    call.lend(1, y)
    call.q[IP_P] = k
    if s == 0.0:
        if knots.given or w.given or q[IP_P + 1] != 0:
            raise Error("ValueError: s==0 is for interpolation only")
        call.q[IP_P + 2] = 3 if periodic else 0
        call.q[IP_P + 3] = -2
        call.q[IP_P + 4] = 1
        var made = fn_make_interp_spline[DEVICE](FnIntPtr(unsafe_from_address=Int(call.a.unsafe_ptr())),
                                                 FnIntPtr(unsafe_from_address=Int(call.q.unsafe_ptr())))
        _ = len(call.a) + len(call.q)  # read through the pointers above
        return made^
    if periodic:
        raise Error("NotImplementedError: mojolearn.interpolate.make_splrep: bc_type='periodic' serves s=0, the periodic "
                    + "spline through the data; the periodic smoothing spline is not served")
    if knots.given:
        raise Error("NotImplementedError: mojolearn.interpolate.make_splrep: t (smoothing on given knots) is not served; "
                    + "make_lsq_spline fits given knots without smoothing")
    var m = x.count()
    if q[IP_P + 1] != 0:
        var nest = q[IP_P + 2]
        if nest < 2 * (k + 1):
            raise Error("ValueError: `nest` too small: nest = " + String(nest) + " < 2*(k+1) = " + String(2 * (k + 1)) + ".")
        if nest < m + k + 1:
            raise Error("NotImplementedError: mojolearn.interpolate.make_splrep: a nest below len(x) + k + 1, which stops the "
                        + "search for knots before s is met, is not served")
    if w.given:
        call.lend(2, w)
    call.q[IP_P + 2] = 1
    call.q[IP_P + 3] = q[IP_P + 3]
    call.q[IP_P + 4] = q[IP_P + 4]
    for i in range(3):  # small-loop(s, xb, xe)
        call.f[i] = f[i]
    var fit = fn_smooth[DEVICE](FnIntPtr(unsafe_from_address=Int(call.a.unsafe_ptr())),
                                FnIntPtr(unsafe_from_address=Int(call.q.unsafe_ptr())),
                                FnF64Ptr(unsafe_from_address=Int(call.f.unsafe_ptr())), String("make_splrep"))
    _ = len(call.a) + len(call.q) + len(call.f)  # read through the pointers above
    # splrep pads the coefficients to the knots' length; this name does not
    var t = _field(fit, 0)
    var padded = _field(fit, 1)
    var n = len(t) - k - 1
    var c = List[Float64](capacity=n)
    for i in range(n):  # small-loop(the coefficients)
        c.append(padded[i])
    var names: List[String] = [String("t"), String("c"), String("k")]
    var kinds: List[Int] = [FN_F64, FN_F64, FN_I64]
    var made = FnResult(names^, kinds^)
    ip_write(made, 0, t, ip_one(len(t)))
    ip_write(made, 1, c, ip_one(n))
    FnIntPtr(unsafe_from_address=made.alloc(2, List[Int]()))[0] = k
    return made^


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
    values) and at 2 (the coordinates asked for). 0 the kernel (RBF_*), 1 whether epsilon is given, 2 mode 'N-D'; floats
    epsilon, smooth."""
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
    var call = _Request()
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
    call.a[0] = Int(nodes.unsafe_ptr())
    call.a[1] = values.address
    call.a[2] = Int(points.unsafe_ptr())
    call.extents(0, node_shape)
    call.extents(1, value_shape)
    call.extents(2, point_shape)
    var made = fn_rbf[DEVICE](FnIntPtr(unsafe_from_address=Int(call.a.unsafe_ptr())),
                              FnIntPtr(unsafe_from_address=Int(call.q.unsafe_ptr())),
                              FnF64Ptr(unsafe_from_address=Int(call.f.unsafe_ptr())))
    _ = len(call.a) + len(call.q) + len(call.f) + len(nodes) + len(points)  # read through the addresses above
    var shape = asked[0].dims.copy()
    if curves > 1:
        shape.append(curves)
    var names: List[String] = [String("f")]
    var kinds: List[Int] = [FN_F64]
    var fields = FnResult(names^, kinds^)
    ip_write(fields, 0, _field(made, 0) if count * curves > 0 else List[Float64](), shape)
    return fields^
