# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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

CARE: once per image (a 3 x 3 matrix, a few sweeps); no loop over voxels.

ONE BODY FOR EVERY READER AND WRITER (lane formats2, 2026-12-07): the MGH, Analyze and PAR/REC readers name their
axes through mi_axcodes (RAS+ labels, as nibabel's aff2axcodes of their affines); the writers that set a NIfTI qform
from an affine (nibabel's Nifti1Header.set_qform: zooms the column lengths, qfac the sign of det(R), R made orthogonal
by the polar decomposition P Qs of its SVD, the quaternion nibabel's mat2quat) and an MGH header from an affine
(MGHImage._affine2header: voxel_sizes, Mdc) use mi_zooms, mi_polar3 and mi_mat2quat here: the same Jacobi
eigen-solver (`_jacobi`, n = 3 for the SVD, n = 4 for mat2quat's eigh) serves all of them."""
# lane mathlint (2026-12-09): the owned float64 sqrt (IEEE on the host, the same words), never std.math's raw call
from core.d64_words import dsqrt64
# CONTRACTION CENSUS (lane w95-census-d, 2026-12-14; box job cpc1-0018: _jacobi 6/0, mi_polar3 3/0, mi_axcodes 1/0,
# and every reader / writer that inlines mi_zooms): every product that feeds an add or a subtract below is the pinned
# product (two roundings, as numpy's own float64 arithmetic), so an affine's words, its zooms and its orientation no
# longer rest on what the x86-64 or arm64 host compiler fuses. Bits change on every column together (host code only).
# Once per image: a 3 x 3 / 4 x 4 matrix, no voxel loop.
from checks.numerics import pinned_mul_f64


def _jacobi(mut a: List[Float64], mut v: List[Float64], n: Int):
    """`a` (n x n symmetric, row-major) diagonalised in place by cyclic Jacobi rotations; `v` (identity on entry)
    gathers the rotations: its columns are the eigenvectors of the original `a`."""
    for _sweep in range(64):  # small-loop(Jacobi sweeps of a 3 x 3 or 4 x 4 matrix; converges in a handful)
        var off = 0.0
        for p in range(n):  # small-loop(the upper triangle)
            for q in range(p + 1, n):  # small-loop(the upper triangle)
                off += pinned_mul_f64(a[n * p + q], a[n * p + q])
        if off <= 1e-300:
            return
        for p in range(n):  # small-loop(the off-diagonal positions, cyclic order)
            for q in range(p + 1, n):  # small-loop(the off-diagonal positions, cyclic order)
                var apq = a[n * p + q]
                if apq == 0.0:
                    continue
                var theta = (a[n * q + q] - a[n * p + p]) / (2.0 * apq)
                var t = 1.0 / (abs(theta) + dsqrt64(pinned_mul_f64(theta, theta) + 1.0))
                if theta < 0.0:
                    t = -t
                var c = 1.0 / dsqrt64(pinned_mul_f64(t, t) + 1.0)
                var s = t * c
                # a <- P^T a P and v <- v P, P the identity with P[p][p] = P[q][q] = c, P[p][q] = s, P[q][p] = -s
                var rot = List[Float64](length=n * n, fill=0.0)
                for k in range(n):  # small-loop(the identity's diagonal)
                    rot[n * k + k] = 1.0
                rot[n * p + p] = c
                rot[n * q + q] = c
                rot[n * p + q] = s
                rot[n * q + p] = -s
                var ap = List[Float64](length=n * n, fill=0.0)
                for i in range(n):  # small-loop(n x n product)
                    for j in range(n):  # small-loop(n x n product)
                        var acc = 0.0
                        for k in range(n):  # small-loop(n x n product)
                            acc += pinned_mul_f64(a[n * i + k], rot[n * k + j])
                        ap[n * i + j] = acc
                for i in range(n):  # small-loop(n x n product)
                    for j in range(n):  # small-loop(n x n product)
                        var acc = 0.0
                        for k in range(n):  # small-loop(n x n product)
                            acc += pinned_mul_f64(rot[n * k + i], ap[n * k + j])
                        a[n * i + j] = acc
                a[n * p + q] = 0.0
                a[n * q + p] = 0.0
                var vp = List[Float64](length=n * n, fill=0.0)
                for i in range(n):  # small-loop(n x n product)
                    for j in range(n):  # small-loop(n x n product)
                        var acc = 0.0
                        for k in range(n):  # small-loop(n x n product)
                            acc += pinned_mul_f64(v[n * i + k], rot[n * k + j])
                        vp[n * i + j] = acc
                for k in range(n * n):  # small-loop(n x n copy)
                    v[k] = vp[k]


def mi_zooms(affine: List[Float64]) -> List[Float64]:
    """nibabel's voxel_sizes(affine): the lengths of the 3 x 3 part's columns."""
    var out = List[Float64](length=3, fill=0.0)
    for j in range(3):  # small-loop(the three columns)
        var norm = 0.0
        for i in range(3):  # small-loop(a column's three entries)
            norm += pinned_mul_f64(affine[4 * i + j], affine[4 * i + j])
        out[j] = dsqrt64(norm)
    return out^


def mi_polar3(rs: List[Float64], drop_small: Bool) -> List[Float64]:
    """The closest orthogonal matrix to the 3 x 3 `rs` (row-major): the SVD's P Qs, from the symmetric eigenproblem of
    RS^T RS (module note). `drop_small`: only the singular values above S.max() * 3 * eps kept (io_orientation's
    rule); else every non-zero one (set_qform's numpy.linalg.svd product)."""
    # A = RS^T RS, its eigenvectors V (columns), eigenvalues the squared singular values
    var a = List[Float64](length=9, fill=0.0)
    for i in range(3):  # small-loop(3 x 3 product)
        for j in range(3):  # small-loop(3 x 3 product)
            var acc = 0.0
            for k in range(3):  # small-loop(3 x 3 product)
                acc += pinned_mul_f64(rs[3 * k + i], rs[3 * k + j])
            a[3 * i + j] = acc
    var v = List[Float64](length=9, fill=0.0)
    v[0] = 1.0
    v[4] = 1.0
    v[8] = 1.0
    _jacobi(a, v, 3)
    var s = List[Float64](length=3, fill=0.0)
    var smax = 0.0
    for k in range(3):  # small-loop(the three singular values)
        s[k] = dsqrt64(max(a[3 * k + k], 0.0))
        smax = max(smax, s[k])
    var tol = smax * 3.0 * 2.220446049250313e-16 if drop_small else 0.0
    # R = sum over the kept k of (RS v_k / s_k) v_k^T
    var r = List[Float64](length=9, fill=0.0)
    for k in range(3):  # small-loop(the three singular values)
        if not (s[k] > tol):
            continue
        for i in range(3):  # small-loop(3 x 3 outer product)
            var u = 0.0
            for m in range(3):  # small-loop(RS v_k)
                u += pinned_mul_f64(rs[3 * i + m], v[3 * m + k])
            u /= s[k]
            for j in range(3):  # small-loop(3 x 3 outer product)
                r[3 * i + j] += pinned_mul_f64(u, v[3 * j + k])
    return r^


def mi_mat2quat(m: List[Float64]) -> List[Float64]:
    """nibabel.quaternions.mat2quat of a 3 x 3 rotation (row-major) as (w, x, y, z): the eigenvector of the largest
    eigenvalue of Bar-Itzhack's symmetric K, w made non-negative."""
    var qxx = m[0]
    var qyx = m[1]
    var qzx = m[2]
    var qxy = m[3]
    var qyy = m[4]
    var qzy = m[5]
    var qxz = m[6]
    var qyz = m[7]
    var qzz = m[8]
    var k = List[Float64](length=16, fill=0.0)
    k[0] = qxx - qyy - qzz
    k[4] = qyx + qxy
    k[5] = qyy - qxx - qzz
    k[8] = qzx + qxz
    k[9] = qzy + qyz
    k[10] = qzz - qxx - qyy
    k[12] = qyz - qzy
    k[13] = qzx - qxz
    k[14] = qxy - qyx
    k[15] = qxx + qyy + qzz
    for i in range(4):  # small-loop(K's lower triangle mirrored, then / 3)
        for j in range(i + 1, 4):  # small-loop(K's lower triangle mirrored)
            k[4 * i + j] = k[4 * j + i]
    for i in range(16):  # small-loop(K / 3)
        k[i] = k[i] / 3.0
    var v = List[Float64](length=16, fill=0.0)
    for i in range(4):  # small-loop(the identity)
        v[5 * i] = 1.0
    _jacobi(k, v, 4)
    var best = 0
    for i in range(1, 4):  # small-loop(the four eigenvalues; numpy's argmax: the first maximum)
        if k[5 * i] > k[5 * best]:
            best = i
    var q: List[Float64] = [v[4 * 3 + best], v[best], v[4 + best], v[8 + best]]
    if q[0] < 0.0:
        for i in range(4):  # small-loop(the quaternion's sign)
            q[i] = -q[i]
    return q^


def mi_det3(m: List[Float64]) -> Float64:
    var c0 = pinned_mul_f64(m[4], m[8]) - pinned_mul_f64(m[5], m[7])
    var c1 = pinned_mul_f64(m[3], m[8]) - pinned_mul_f64(m[5], m[6])
    var c2 = pinned_mul_f64(m[3], m[7]) - pinned_mul_f64(m[4], m[6])
    return pinned_mul_f64(m[0], c0) - pinned_mul_f64(m[1], c1) + pinned_mul_f64(m[2], c2)


def mi_qform_words(affine: List[Float64]) -> List[Float64]:
    """nibabel's Nifti1Header.set_qform(affine) as 10 words: quatern_b, quatern_c, quatern_d, qfac (pixdim[0]), the
    zooms (pixdim[1..3]: the column lengths), qoffset_x, qoffset_y, qoffset_z (the translation)."""
    var zooms = mi_zooms(affine)
    var r = List[Float64](length=9, fill=0.0)
    for i in range(3):  # small-loop(3 x 3)
        for j in range(3):  # small-loop(3 x 3)
            r[3 * i + j] = affine[4 * i + j] / zooms[j]
    var qfac = 1.0
    if not (mi_det3(r) > 0.0):
        qfac = -1.0
        for i in range(3):  # small-loop(R's last column flipped)
            r[3 * i + 2] = -r[3 * i + 2]
    var pr = mi_polar3(r, False)
    var q = mi_mat2quat(pr)
    var out: List[Float64] = [q[1], q[2], q[3], qfac, zooms[0], zooms[1], zooms[2], affine[3], affine[7], affine[11]]
    return out^


def mi_io_orientation(affine: List[Float64]) -> List[Int]:
    """nibabel's io_orientation of a 4 x 4 affine (row-major, 16 words) as 6 words: (output axis, direction) of each
    of the three input axes; an axis with no orientation has output axis -1 and direction 0."""
    var rs = List[Float64](length=9, fill=0.0)
    for j in range(3):  # small-loop(the three columns)
        var norm = 0.0
        for i in range(3):  # small-loop(a column's three entries)
            norm += pinned_mul_f64(affine[4 * i + j], affine[4 * i + j])
        var zoom = dsqrt64(norm)
        if zoom == 0.0:
            zoom = 1.0
        for i in range(3):  # small-loop(a column's three entries)
            rs[3 * i + j] = affine[4 * i + j] / zoom
    var r = mi_polar3(rs, True)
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


def mi_minc_affine(cosines: List[Float64], steps: List[Float64], starts: List[Float64]) -> List[Float64]:
    """nibabel's Minc1File.get_affine (lane hdf5, 2026-12-07; MINC1 and MINC2 alike), row-major 4 x 4: for the
    spatial dimensions in the image's dimension order (array axis i), column i of the rotation is that dimension's
    direction cosines (`cosines[3 i .. 3 i + 2]`), the 3 x 3 part rot_mat * steps (column i times step i), the
    translation rot_mat . starts (numpy's dot, summed in axis order)."""
    var a = List[Float64](length=16, fill=0.0)
    a[15] = 1.0
    for r in range(3):  # small-loop(the affine's rows)
        var origin = 0.0
        for i in range(3):  # small-loop(the spatial dimensions)
            var c = cosines[3 * i + r]
            a[4 * r + i] = c * steps[i]
            origin += pinned_mul_f64(c, starts[i])
        a[4 * r + 3] = origin
    return a^
