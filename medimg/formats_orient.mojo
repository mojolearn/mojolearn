# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ORIENTATION CODES OF AN AFFINE (lane core-formats, 2026-12-07): nibabel's `aff2axcodes(affine, labels)` =
`ornt2axcodes(io_orientation(affine), labels)`, which bindings/mojolearn/adapters/medimage.py called for a
MedicalImage's `orientation` (NIfTI: RAS+ labels; DICOM: the LPS labels `_LPS_LABELS`). Python-free, no state.

io_orientation (nibabel/orientations.py): the 3 x 3 part of the affine, each column divided by its length (a zero
column left as it is), its closest shear-free matrix R by the polar decomposition (the SVD's P Q with the singular
values above S.max() * 3 * eps kept), then each input axis in the order of its column's minimum (ascending), its
output axis the row of the column's largest magnitude (first on ties) unless the column is all within 1e-8 of zero,
the sign of that entry its direction, and that row zeroed before the next axis. The SVD of a 3 x 3 matrix is taken
from the symmetric eigenproblem of RS^T RS by cyclic Jacobi rotations (Numerical Recipes' `jacobi`): Q's rows are the
eigenvectors, S the square roots of the eigenvalues, P's columns RS v / s.

CARE: once per image (a 3 x 3 matrix, a few sweeps); no loop over voxels."""
from std.math import sqrt


def _jacobi3(mut a: List[Float64], mut v: List[Float64]):
    """`a` (3 x 3 symmetric, row-major) diagonalised in place by cyclic Jacobi rotations; `v` (identity on entry)
    gathers the rotations: its columns are the eigenvectors of the original `a`."""
    for _sweep in range(64):  # small-loop(Jacobi sweeps of a 3 x 3 matrix; converges in a handful)
        var off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5]
        if off <= 1e-300:
            return
        for pair in range(3):  # small-loop(the three off-diagonal positions)
            var p = 0 if pair < 2 else 1
            var q = 1 if pair == 0 else 2
            var apq = a[3 * p + q]
            if apq == 0.0:
                continue
            var theta = (a[3 * q + q] - a[3 * p + p]) / (2.0 * apq)
            var t = 1.0 / (abs(theta) + sqrt(theta * theta + 1.0))
            if theta < 0.0:
                t = -t
            var c = 1.0 / sqrt(t * t + 1.0)
            var s = t * c
            # a <- P^T a P and v <- v P, P the identity with P[p][p] = P[q][q] = c, P[p][q] = s, P[q][p] = -s
            var rot = List[Float64](length=9, fill=0.0)
            rot[0] = 1.0
            rot[4] = 1.0
            rot[8] = 1.0
            rot[3 * p + p] = c
            rot[3 * q + q] = c
            rot[3 * p + q] = s
            rot[3 * q + p] = -s
            var ap = List[Float64](length=9, fill=0.0)
            for i in range(3):  # small-loop(3 x 3 product)
                for j in range(3):  # small-loop(3 x 3 product)
                    var acc = 0.0
                    for k in range(3):  # small-loop(3 x 3 product)
                        acc += a[3 * i + k] * rot[3 * k + j]
                    ap[3 * i + j] = acc
            for i in range(3):  # small-loop(3 x 3 product)
                for j in range(3):  # small-loop(3 x 3 product)
                    var acc = 0.0
                    for k in range(3):  # small-loop(3 x 3 product)
                        acc += rot[3 * k + i] * ap[3 * k + j]
                    a[3 * i + j] = acc
            a[3 * p + q] = 0.0
            a[3 * q + p] = 0.0
            var vp = List[Float64](length=9, fill=0.0)
            for i in range(3):  # small-loop(3 x 3 product)
                for j in range(3):  # small-loop(3 x 3 product)
                    var acc = 0.0
                    for k in range(3):  # small-loop(3 x 3 product)
                        acc += v[3 * i + k] * rot[3 * k + j]
                    vp[3 * i + j] = acc
            for k in range(9):  # small-loop(3 x 3 copy)
                v[k] = vp[k]


def mi_io_orientation(affine: List[Float64]) -> List[Int]:
    """nibabel's io_orientation of a 4 x 4 affine (row-major, 16 words) as 6 words: (output axis, direction) of each
    of the three input axes; an axis with no orientation has output axis -1 and direction 0."""
    var rs = List[Float64](length=9, fill=0.0)
    for j in range(3):  # small-loop(the three columns)
        var norm = 0.0
        for i in range(3):  # small-loop(a column's three entries)
            norm += affine[4 * i + j] * affine[4 * i + j]
        var zoom = sqrt(norm)
        if zoom == 0.0:
            zoom = 1.0
        for i in range(3):  # small-loop(a column's three entries)
            rs[3 * i + j] = affine[4 * i + j] / zoom
    # A = RS^T RS, its eigenvectors V (columns), eigenvalues the squared singular values
    var a = List[Float64](length=9, fill=0.0)
    for i in range(3):  # small-loop(3 x 3 product)
        for j in range(3):  # small-loop(3 x 3 product)
            var acc = 0.0
            for k in range(3):  # small-loop(3 x 3 product)
                acc += rs[3 * k + i] * rs[3 * k + j]
            a[3 * i + j] = acc
    var v = List[Float64](length=9, fill=0.0)
    v[0] = 1.0
    v[4] = 1.0
    v[8] = 1.0
    _jacobi3(a, v)
    var s = List[Float64](length=3, fill=0.0)
    var smax = 0.0
    for k in range(3):  # small-loop(the three singular values)
        s[k] = sqrt(max(a[3 * k + k], 0.0))
        smax = max(smax, s[k])
    var tol = smax * 3.0 * 2.220446049250313e-16
    # R = sum over the kept k of (RS v_k / s_k) v_k^T
    var r = List[Float64](length=9, fill=0.0)
    for k in range(3):  # small-loop(the three singular values)
        if not (s[k] > tol):
            continue
        for i in range(3):  # small-loop(3 x 3 outer product)
            var u = 0.0
            for m in range(3):  # small-loop(RS v_k)
                u += rs[3 * i + m] * v[3 * m + k]
            u /= s[k]
            for j in range(3):  # small-loop(3 x 3 outer product)
                r[3 * i + j] += u * v[3 * j + k]
    # the input axes in the order of their column's minimum (numpy's argsort; ties keep the lower axis)
    var minima = List[Float64](length=3, fill=0.0)
    for j in range(3):  # small-loop(the three columns)
        minima[j] = min(r[j], min(r[3 + j], r[6 + j]))
    var order: List[Int] = [0, 1, 2]
    for i in range(1, 3):  # small-loop(insertion sort of three axes)
        var k = i
        while k > 0 and minima[order[k]] < minima[order[k - 1]]:  # small-loop(insertion sort of three axes)
            var keep = order[k]
            order[k] = order[k - 1]
            order[k - 1] = keep
            k -= 1
    var ornt: List[Int] = [-1, 0, -1, 0, -1, 0]
    for n in range(3):  # small-loop(the three input axes)
        var in_ax = order[n]
        var zero = True
        for i in range(3):  # small-loop(a column's three entries)
            if abs(r[3 * i + in_ax]) > 1e-8:
                zero = False
        if zero:
            continue
        var out_ax = 0
        for i in range(1, 3):  # small-loop(a column's three entries; the first maximum wins)
            if abs(r[3 * i + in_ax]) > abs(r[3 * out_ax + in_ax]):
                out_ax = i
        ornt[2 * in_ax] = out_ax
        ornt[2 * in_ax + 1] = -1 if r[3 * out_ax + in_ax] < 0.0 else 1
        for j in range(3):  # small-loop(the chosen row's three entries)
            r[3 * out_ax + j] = 0.0
    return ornt^


def mi_axcodes(affine: List[Float64], lps: Bool) -> List[String]:
    """nibabel's aff2axcodes: one letter per input axis, "" for an axis with no orientation (Python's None). Labels:
    RAS+ (('L', 'R'), ('P', 'A'), ('I', 'S')), or with `lps` the DICOM patient axes (('R', 'L'), ('A', 'P'),
    ('I', 'S'))."""
    var negative: List[String] = [String("L"), String("P"), String("I")]
    var positive: List[String] = [String("R"), String("A"), String("S")]
    if lps:
        negative[0] = String("R")
        negative[1] = String("A")
        positive[0] = String("L")
        positive[1] = String("P")
    var ornt = mi_io_orientation(affine)
    var codes = List[String]()
    for k in range(3):  # small-loop(the three input axes)
        var axis = ornt[2 * k]
        if axis < 0:
            codes.append(String(""))
        elif ornt[2 * k + 1] < 0:
            codes.append(negative[axis])
        else:
            codes.append(positive[axis])
    return codes^
