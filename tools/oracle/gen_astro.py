#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the astro family (`mojolearn.astro`, 28 functions; lane oracle-framework, 2026-12-04).

    python3 -I tools/oracle/gen_astro.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/astro/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Run with the repository's test environment (`pixi run -e test`, or
its interpreter): NumPy and SciPy are used here, offline, ONCE per regeneration; nothing here is imported by a test
or by the product. The format is tools/oracle/oracle_fixture.py's.

The references (each file's `reference` line names the one it uses):
- attitude: scipy.spatial.transform.Rotation / Slerp (SciPy's conventions are the family's: (x, y, z, w), matrices
  on column vectors, lower-case extrinsic Euler sequences).
- frames, Earth rotation, haversine: the float64 closed forms pymap3d and the IAU 2000 ERA use (pymap3d is not in the
  environment); ecef2geodetic's reference is the exact geodetic latitude iterated to convergence in float64, not
  Bowring's approximation the body uses.
- Vincenty: a float64 transcription of Vincenty (1975) in this file (no geodesy library is in the environment),
  checked here against Vincenty's own worked example (Flinders Peak to Buninyong, Geoscience Australia).
- Kepler: the two-body ODE solved by scipy.integrate.solve_ivp DOP853 at rtol 1e-12 (kepler_propagate), the float64
  perifocal closed form (kepler_to_state) and its inverse (state_to_kepler), checked against each other.
- propagate_orbits / ballistic_trajectory: scipy.integrate.solve_ivp('RK45') with the call's rtol / atol / max_step
  for method 'RK45' (the tolerance covers its distance from a DOP853 rtol 1e-12 solution, measured here); for the
  fixed-step methods the same method in float64 (classical RK4, velocity Verlet, Yoshida 4) with the body's step rule
  (n = ceil(span / dt) equal steps per output interval).

Every input is rounded to float32 first and every reference is computed in float64 FROM THOSE WORDS, so a tolerance
measures the float32 body's error, not the input's rounding. The boundary's own cases (an empty array, a list, a
Fortran-ordered or strided array, float64 / int input) are the edge-shape sweep's (tools/ops/edge_shapes_*.py, which
compares the same values in each layout bit for bit); the native entry receives C-order float32 words in every case,
so a fixture states those words once.
"""
import math
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "astro"
SEED = 20261204
REGEN = "python3 -I tools/oracle/gen_astro.py --write"
SCIPY = f"scipy {scipy.__version__}"
NUMPY = f"numpy {np.__version__}"

A = 6378137.0
F = 1.0 / 298.257223563
B = A * (1.0 - F)
E2 = F * (2.0 - F)
MU = 3.986004418e14
J2 = 1.08262668e-3
REQ = 6378137.0
OMEGA = 7.292115e-5
D2R = math.pi / 180.0


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn.astro." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def zero_items(fixture, op, ins, outs, extra=()):
    """The native table's refusal of a call with no items (the door refuses an empty array before it): every slot
    of the operation is named, the item count is 0."""
    c = fixture.case("zero_items").items(0).op(op)
    for name, value in extra:
        c.word(name, value)
    for w in ins:
        c.input(np.zeros(w), w)
    for w in outs:
        c.outslot(w, w)
    return c.refuse("astro native ABI: item count 0")


# ---------------------------------------------------------------------------------------------------- attitude


def unit_quats(r, n):
    q = r.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def as_sf(q, sf):
    return np.concatenate([q[:, 3:], q[:, :3]], axis=1) if sf else q


def hamilton(p, q):
    """(x, y, z, w) Hamilton product p q, float64."""
    px, py, pz, pw = p.T
    qx, qy, qz, qw = q.T
    return np.stack([pw * qx + px * qw + py * qz - pz * qy,
                     pw * qy - px * qz + py * qw + pz * qx,
                     pw * qz + px * qy - py * qx + pz * qw,
                     pw * qw - px * qx - py * qy - pz * qz], axis=1)


def gen_quaternion_multiply():
    fix = fx("quaternion_multiply", f"{SCIPY} scipy.spatial.transform.Rotation.__mul__ (the composition of unit "
             f"quaternions; the bare Hamilton product it forms, float64, scaled by |p||q| for non-unit inputs)",
             "mojolearn.astro.quaternion_multiply(p, q, scalar_first=sf)")
    r = rng("qmul")
    for name, n, scale, sf, bcast in (("random", 16, 1.0, 0, False), ("scalar_first", 8, 1.0, 1, False),
                                      ("broadcast_p", 8, 1.0, 0, True), ("one_item", 1, 1.0, 0, False),
                                      ("large_scale", 6, 1e15, 0, False), ("small_scale", 6, 1e-15, 0, False)):
        p = unit_quats(r, 1 if bcast else n) * scale * r.uniform(0.5, 2.0, size=(1 if bcast else n, 1))
        q = unit_quats(r, n) * r.uniform(0.5, 2.0, size=(n, 1))
        p, q = f32(p), f32(q)
        pp = np.repeat(p, n, axis=0) if bcast else p
        want = hamilton(pp, q)
        unit = (Rotation.from_quat(pp) * Rotation.from_quat(q)).as_quat(canonical=False)
        norms = (np.linalg.norm(pp, axis=1) * np.linalg.norm(q, axis=1))[:, None]
        assert np.allclose(want / norms, unit, atol=1e-12) or np.allclose(want / norms, -unit, atol=1e-12)
        mag = float(np.max(norms))
        (fix.case(name).items(n).op("ASTRO_OP_QUAT_MULTIPLY").word("OW_SF", sf)
         .input(as_sf(p, sf), 0 if bcast else 4).input(as_sf(q, sf), 4)
         .output(as_sf(want, sf), 4, 0.0, 8e-7 * mag)
         .why(f"16 float32 products and sums per item of words of magnitude up to {mag:.3g}: 8e-7 of that is ~13"
              f" float32 spacings"))
    p = f32(unit_quats(r, 2))
    p[1, 2] = np.nan
    q = f32(unit_quats(r, 2))
    want = hamilton(p, q)
    (fix.case("nan_propagates").items(2).op("ASTRO_OP_QUAT_MULTIPLY").word("OW_SF", 0).input(p, 4).input(q, 4)
     .output(want, 4, 0.0, 1e-6).why("a NaN word is data: every component of its item's product is NaN, the"
                                     " other item is unit-scale (1e-6, ~8 spacings)"))
    zero_items(fix, "ASTRO_OP_QUAT_MULTIPLY", [4, 4], [4])
    return fix


def gen_quaternion_rotate():
    fix = fx("quaternion_rotate", f"{SCIPY} scipy.spatial.transform.Rotation.from_quat(q).apply(v, inverse)",
             "mojolearn.astro.quaternion_rotate(q, vectors, inverse=inv, scalar_first=sf)")
    r = rng("qrot")
    for name, n, inv, sf, bq, scale in (("random", 16, 0, 0, False, 1e3), ("inverse", 8, 1, 0, False, 1e3),
                                        ("scalar_first", 8, 0, 1, False, 1.0), ("one_q_many_v", 12, 0, 0, True, 1e3),
                                        ("one_item", 1, 1, 0, False, 1.0), ("large_vectors", 6, 0, 0, False, 4.2e7),
                                        ("non_unit_q", 6, 0, 0, False, 10.0)):
        q = unit_quats(r, 1 if bq else n)
        if name == "non_unit_q":
            q = q * r.uniform(0.1, 30.0, size=(n, 1))
        v = r.normal(size=(n, 3)) * scale
        q, v = f32(q), f32(v)
        qq = np.repeat(q, n, axis=0) if bq else q
        want = Rotation.from_quat(qq).apply(v, inverse=bool(inv))
        mag = float(np.max(np.linalg.norm(v, axis=1)))
        (fix.case(name).items(n).op("ASTRO_OP_QUAT_ROTATE").word("OW_SF", sf).word("OW_INVERSE", inv)
         .input(as_sf(q, sf), 0 if bq else 4).input(v, 3).output(want, 3, 0.0, 1e-6 * mag)
         .why(f"normalisation then about 30 float32 operations on vectors up to {mag:.3g}: 1e-6 of the length,"
              f" ~16 spacings"))
    zero_items(fix, "ASTRO_OP_QUAT_ROTATE", [4, 3], [3])
    return fix


def gen_quaternion_slerp():
    fix = fx("quaternion_slerp", f"{SCIPY} scipy.spatial.transform.Slerp([0, 1], Rotation.from_quat([q0, q1]))(t)"
             f" per item (the shortest arc)", "mojolearn.astro.quaternion_slerp(q0, q1, t, scalar_first=sf)")
    r = rng("slerp")

    def ref(q0, q1, t):
        out = []
        for a, b, s in zip(q0, q1, t):
            out.append(Slerp([0.0, 1.0], Rotation.from_quat([a, b]))([s]).as_quat()[0])
        return np.array(out)

    for name, n, sf, kind in (("random", 16, 0, "random"), ("scalar_first", 6, 1, "random"),
                              ("ends", 4, 0, "ends"), ("nearly_equal", 6, 0, "close"),
                              ("opposite_sign", 6, 0, "flip"), ("shared_t", 8, 0, "shared"),
                              ("one_item", 1, 0, "random")):
        q0 = unit_quats(r, n)
        q1 = unit_quats(r, n)
        t = r.uniform(0.0, 1.0, size=n)
        if kind == "ends":
            t = np.array([0.0, 1.0, 0.0, 1.0])
        if kind == "close":
            q1 = q0 + r.normal(size=(n, 4)) * 1e-3
            q1 /= np.linalg.norm(q1, axis=1, keepdims=True)
        if kind == "flip":
            q1 = -(q0 + r.normal(size=(n, 4)) * 0.3)
            q1 /= np.linalg.norm(q1, axis=1, keepdims=True)
        if kind == "shared":
            t = np.full(1, 0.3)
        q0, q1, t = f32(q0), f32(q1), f32(t)
        tt = np.repeat(t, n) if kind == "shared" else t
        want = ref(q0, q1, tt)
        (fix.case(name).items(n).op("ASTRO_OP_QUAT_SLERP").word("OW_SF", sf).input(as_sf(q0, sf), 4)
         .input(as_sf(q1, sf), 4).input(t, 0 if kind == "shared" else 1)
         .output(as_sf(want, sf), 4, 0.0, 3e-6, "quat")
         .why("unit quaternions through acos, two sines and a normalisation in float32 (the linear blend above a"
              " dot of 0.9995): 3e-6, ~25 spacings of 1; compared up to sign (q and -q are one rotation)"))
    zero_items(fix, "ASTRO_OP_QUAT_SLERP", [4, 4, 1], [4])
    return fix


def gen_quaternion_to_matrix():
    fix = fx("quaternion_to_matrix", f"{SCIPY} scipy.spatial.transform.Rotation.from_quat(q).as_matrix()",
             "mojolearn.astro.quaternion_to_matrix(q, scalar_first=sf)")
    r = rng("q2m")
    for name, n, sf, scale in (("random", 16, 0, 1.0), ("scalar_first", 6, 1, 1.0), ("non_unit", 6, 0, 1e4),
                               ("tiny_norm", 4, 0, 1e-15), ("one_item", 1, 0, 1.0)):
        q = f32(unit_quats(r, n) * scale)
        want = Rotation.from_quat(q).as_matrix().reshape(n, 9)
        (fix.case(name).items(n).op("ASTRO_OP_QUAT_TO_MATRIX").word("OW_SF", sf).input(as_sf(q, sf), 4)
         .output(want, 9, 0.0, 2e-6)
         .why("a normalisation then products of unit-scale words: 2e-6, ~16 spacings of 1"))
    q = f32(np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]))
    want = np.vstack([np.full(9, np.nan), np.eye(3).ravel()])
    (fix.case("zero_quaternion").items(2).op("ASTRO_OP_QUAT_TO_MATRIX").word("OW_SF", 0).input(q, 4)
     .output(want, 9, 0.0, 0.0)
     .why("SciPy refuses a zero quaternion; the family pins NaN words for it (astro/attitude.mojo PINNED"
          " DECISIONS) beside an exact identity"))
    zero_items(fix, "ASTRO_OP_QUAT_TO_MATRIX", [4], [9])
    return fix


def gen_matrix_to_quaternion():
    fix = fx("matrix_to_quaternion", f"{SCIPY} scipy.spatial.transform.Rotation.from_matrix(m).as_quat()",
             "mojolearn.astro.matrix_to_quaternion(matrix, scalar_first=sf)")
    r = rng("m2q")
    for name, n, sf, kind in (("random", 16, 0, "random"), ("scalar_first", 6, 1, "random"),
                              ("near_half_turn", 6, 0, "pi"), ("identity", 1, 0, "eye")):
        if kind == "random":
            rot = Rotation.from_quat(unit_quats(r, n))
        elif kind == "pi":
            axis = r.normal(size=(n, 3))
            axis /= np.linalg.norm(axis, axis=1, keepdims=True)
            rot = Rotation.from_rotvec(axis * (math.pi - r.uniform(0, 1e-2, size=(n, 1))))
        else:
            rot = Rotation.identity(1)
        m = f32(rot.as_matrix().reshape(n, 9))
        want = Rotation.from_matrix(m.reshape(n, 3, 3)).as_quat()
        (fix.case(name).items(n).op("ASTRO_OP_MATRIX_TO_QUAT").word("OW_SF", sf).input(m, 9)
         .output(as_sf(want, sf), 4, 0.0, 3e-6, "quat")
         .why("the largest of (m00, m11, m22, trace), one square root and a normalisation on float32 words of a"
              " rotation matrix: 3e-6, ~25 spacings of 1; compared up to sign"))
    zero_items(fix, "ASTRO_OP_MATRIX_TO_QUAT", [9], [4])
    return fix


AXES = {"x": 0, "y": 1, "z": 2}


def euler_words(c, seq):
    ax = [AXES[s.lower()] for s in seq] + [0] * (3 - len(seq))
    c.word("OW_AXI", ax[0]).word("OW_AXJ", ax[1]).word("OW_AXK", ax[2])
    c.word("OW_EXTRINSIC", 1 if seq.islower() else 0).word("OW_NAXES", len(seq))
    return c


def gen_quaternion_to_euler():
    fix = fx("quaternion_to_euler", f"{SCIPY} scipy.spatial.transform.Rotation.from_quat(q).as_euler(seq, degrees)",
             "mojolearn.astro.quaternion_to_euler(q, seq, degrees=deg, scalar_first=sf)")
    r = rng("q2e")
    for seq, deg, sf in (("xyz", 0, 0), ("ZYX", 1, 0), ("zxz", 0, 0), ("XYX", 1, 1), ("yzx", 0, 1)):
        n = 12
        angles = np.column_stack([r.uniform(-170, 170, n), r.uniform(-75, 75, n), r.uniform(-170, 170, n)])
        if seq[0].lower() == seq[2].lower():
            angles[:, 1] = r.uniform(15, 165, n)
        q = f32(Rotation.from_euler(seq, angles, degrees=True).as_quat())
        want = Rotation.from_quat(q).as_euler(seq, degrees=bool(deg))
        tol, mode = (2e-3, "angle_deg") if deg else (3.5e-5, "angle_rad")
        c = fix.case(f"{seq}_{'deg' if deg else 'rad'}{'_sf' if sf else ''}").items(n).op("ASTRO_OP_QUAT_TO_EULER")
        euler_words(c, seq).word("OW_DEG", deg).word("OW_SF", sf).input(as_sf(q, sf), 4)
        (c.output(want, 3, 0.0, tol, mode)
         .why("atan2 of float32 sums of products of unit words, the middle angle kept 15 degrees or more from the"
              " degenerate (gimbal) values where SciPy and float32 pick different splits: 3.5e-5 rad (2e-3 deg),"
              " compared modulo a full turn"))
    c = fix.case("zero_items").items(0).op("ASTRO_OP_QUAT_TO_EULER")
    euler_words(c, "xyz").input(np.zeros(4), 4).outslot(3, 3)
    c.refuse("astro native ABI: item count 0")
    return fix


def gen_euler_to_quaternion():
    fix = fx("euler_to_quaternion", f"{SCIPY} scipy.spatial.transform.Rotation.from_euler(seq, angles, degrees)"
             f".as_quat()", "mojolearn.astro.euler_to_quaternion(seq, angles, degrees=deg, scalar_first=sf)")
    r = rng("e2q")
    for seq, deg, sf in (("xyz", 0, 0), ("ZYX", 1, 0), ("zxz", 1, 1), ("x", 0, 0), ("YZ", 1, 0),
                         ("xy", 0, 1)):
        n = 10
        k = len(seq)
        angles = r.uniform(-180, 180, size=(n, k))
        if not deg:
            angles = angles * D2R
        angles = f32(angles)
        want = Rotation.from_euler(seq, angles, degrees=bool(deg)).as_quat()
        c = fix.case(f"{seq}_{'deg' if deg else 'rad'}{'_sf' if sf else ''}").items(n).op("ASTRO_OP_EULER_TO_QUAT")
        euler_words(c, seq).word("OW_DEG", deg).word("OW_SF", sf).input(angles, k)
        (c.output(as_sf(want, sf), 4, 0.0, 2e-6, "quat")
         .why("half-angle sines and cosines of float32 angles and up to two quaternion products: 2e-6, ~16"
              " spacings of 1; compared up to sign"))
    c = fix.case("zero_items").items(0).op("ASTRO_OP_EULER_TO_QUAT")
    euler_words(c, "xyz").input(np.zeros(3), 3).outslot(4, 4)
    c.refuse("astro native ABI: item count 0")
    return fix


# ---------------------------------------------------------------------------------------------------- frames


def ecef(lat, lon, h):
    """radians, metres -> ECEF (float64)"""
    n = A / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
    return ((n + h) * np.cos(lat) * np.cos(lon), (n + h) * np.cos(lat) * np.sin(lon),
            (n * (1.0 - E2) + h) * np.sin(lat))


def geodetic(x, y, z):
    """ECEF -> exact geodetic (radians, metres): lat = atan2(z + e^2 N sin(lat), p) iterated to convergence in
    float64 (stable on the axis and on the equator)."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    p = np.hypot(x, y)
    lon = np.arctan2(y, x)
    lat = np.arctan2(z, p * (1.0 - E2))
    for _ in range(100):
        n = A / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + E2 * n * np.sin(lat), p)
    h = p * np.cos(lat) + z * np.sin(lat) - A * np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
    return lat, lon, h


def enu_rot(dx, dy, dz, lat0, lon0):
    t = np.cos(lon0) * dx + np.sin(lon0) * dy
    e = -np.sin(lon0) * dx + np.cos(lon0) * dy
    n = -np.sin(lat0) * t + np.cos(lat0) * dz
    u = np.cos(lat0) * t + np.sin(lat0) * dz
    return e, n, u


def enu_inv(e, n, u, lat0, lon0):
    t = -np.sin(lat0) * n + np.cos(lat0) * u
    dz = np.cos(lat0) * n + np.sin(lat0) * u
    dx = np.cos(lon0) * t - np.sin(lon0) * e
    dy = np.sin(lon0) * t + np.cos(lon0) * e
    return dx, dy, dz


def ang(v, deg):
    return v * D2R if deg else v


def spacing_atol(values, k, floor):
    """k float32 spacings of the largest |value| of an output slot (an angle word in its own unit), at least `floor`:
    a word near 160 degrees is spaced 1.5e-5 degrees (2.7e-7 rad), so a radian bound converted to degrees can be
    below one spacing of the word that carries it (lane oracle-3, 2026-12-05)."""
    big = float(np.max(np.abs(np.asarray(values, dtype=np.float64))))
    return max(floor, k * float(np.spacing(np.float32(big))))


def ang_out(v, deg):
    return v / D2R if deg else v


def points(r, n, hmax=4e5):
    lat = r.uniform(-85, 85, n)
    lon = r.uniform(-180, 180, n)
    h = r.uniform(-100.0, hmax, n)
    return lat, lon, h


def gen_geodetic2ecef():
    fix = fx("geodetic2ecef", "float64 closed form (pymap3d.geodetic2ecef's WGS-84 formula; pymap3d itself is not"
             " in the environment)", "mojolearn.astro.geodetic2ecef(lat, lon, alt, deg=deg)")
    r = rng("g2e")
    for name, n, deg, hmax in (("random_deg", 16, 1, 4e5), ("random_rad", 8, 0, 4e5), ("one_item", 1, 1, 1e3),
                               ("geostationary", 4, 1, 3.6e7)):
        lat, lon, h = points(r, n, hmax)
        if not deg:
            lat, lon = lat * D2R, lon * D2R
        lat, lon, h = f32(lat), f32(lon), f32(h)
        x, y, z = ecef(ang(lat, deg), ang(lon, deg), h)
        c = fix.case(name).items(n).op("ASTRO_OP_GEODETIC_TO_ECEF").word("OW_DEG", deg)
        c.input(lat, 1).input(lon, 1).input(h, 1)
        for v in (x, y, z):
            c.output(v, 1, 6e-7, 1.0)
        c.why("float32 ECEF words are spaced 0.5 m near 6.4e6 m (4 m near 4.2e7 m): rtol 6e-7 (~10 spacings of"
              " the coordinate) plus 1 m for a coordinate near zero")
    lat, lon, h = f32([90.0, -90.0, 0.0, 0.0]), f32([0.0, 45.0, 0.0, 180.0]), f32([0.0, 10.0, 0.0, 0.0])
    x, y, z = ecef(lat * D2R, lon * D2R, h)
    c = fix.case("poles_and_equator").items(4).op("ASTRO_OP_GEODETIC_TO_ECEF").word("OW_DEG", 1)
    c.input(lat, 1).input(lon, 1).input(h, 1)
    for v in (x, y, z):
        c.output(v, 1, 6e-7, 1.0)
    c.why("the poles (0, 0, +-b) and the equator (+-a, 0, 0): the same float32 bound as the random points")
    zero_items(fix, "ASTRO_OP_GEODETIC_TO_ECEF", [1, 1, 1], [1, 1, 1], (("OW_DEG", 1),))
    return fix


def gen_ecef2geodetic():
    fix = fx("ecef2geodetic", "float64 exact geodetic latitude iterated to convergence (pymap3d.ecef2geodetic's"
             " WGS-84 output; pymap3d is not in the environment)", "mojolearn.astro.ecef2geodetic(x, y, z, deg=deg)")
    r = rng("e2g")
    for name, n, deg, hmax in (("random_deg", 16, 1, 4e5), ("random_rad", 8, 0, 4e5), ("high_1000km", 6, 1, 1e6),
                               ("one_item", 1, 1, 1e3)):
        lat, lon, h = points(r, n, hmax)
        x, y, z = (f32(v) for v in ecef(lat * D2R, lon * D2R, h))
        la, lo, hh = geodetic(x, y, z)
        c = fix.case(name).items(n).op("ASTRO_OP_ECEF_TO_GEODETIC").word("OW_DEG", deg)
        c.input(x, 1).input(y, 1).input(z, 1)
        c.output(ang_out(la, deg), 1, 0.0, 6e-7 / (D2R if deg else 1.0), "angle_deg" if deg else "angle_rad")
        c.output(ang_out(lo, deg), 1, 0.0, 6e-7 / (D2R if deg else 1.0), "angle_deg" if deg else "angle_rad")
        c.output(hh, 1, 0.0, 2.0)
        c.why("Bowring's refined parametric latitude in float32 against the exact latitude: 6e-7 rad (4 m on the"
              " ground, ~10 float32 spacings of the angle), the height within 2 m (four ECEF word spacings)")
    x, y, z = f32([0.0, 1.0, A]), f32([0.0, 0.0, 0.0]), f32([B + 100.0, -(B + 50.0), 0.0])
    la, lo, hh = geodetic(x, y, z)
    c = fix.case("axis_and_equator").items(3).op("ASTRO_OP_ECEF_TO_GEODETIC").word("OW_DEG", 1)
    c.input(x, 1).input(y, 1).input(z, 1)
    c.output(ang_out(la, 1), 1, 0.0, 3.5e-5, "angle_deg").output(ang_out(lo, 1), 1, 0.0, 3.5e-5, "angle_deg")
    c.output(hh, 1, 0.0, 2.0)
    c.why("on the polar axis (longitude 0 by atan2(0, 0)), one metre off it, and on the equator: the random"
          " points' bound")
    zero_items(fix, "ASTRO_OP_ECEF_TO_GEODETIC", [1, 1, 1], [1, 1, 1], (("OW_DEG", 1),))
    return fix


LOCAL = {
    # name: (op, in_kind, out_kind, input kind, output kind)
    "ecef2enu": ("ASTRO_OP_TO_LOCAL", 0, 0, "ecef", "enu"),
    "ecef2ned": ("ASTRO_OP_TO_LOCAL", 0, 1, "ecef", "ned"),
    "geodetic2enu": ("ASTRO_OP_TO_LOCAL", 1, 0, "geodetic", "enu"),
    "geodetic2ned": ("ASTRO_OP_TO_LOCAL", 1, 1, "geodetic", "ned"),
    "enu2ecef": ("ASTRO_OP_FROM_LOCAL", 0, 0, "enu", "ecef"),
    "ned2ecef": ("ASTRO_OP_FROM_LOCAL", 1, 0, "ned", "ecef"),
    "enu2geodetic": ("ASTRO_OP_FROM_LOCAL", 0, 1, "enu", "geodetic"),
    "ned2geodetic": ("ASTRO_OP_FROM_LOCAL", 1, 1, "ned", "geodetic"),
}


def gen_local(name):
    op, kin, kout, src, dst = LOCAL[name]
    fix = fx(name, f"float64 closed form (pymap3d.{name}'s WGS-84 formulas through float64 ECEF; pymap3d is not in"
             f" the environment)", f"mojolearn.astro.{name}(a, b, c, lat0, lon0, h0, deg=deg)")
    r = rng(name)
    for case, n, deg, span, one_origin in (("nearby_deg", 12, 1, 1e4, False), ("far_rad", 8, 0, 3e5, False),
                                           ("one_origin", 10, 1, 5e4, True), ("one_item", 1, 1, 1e3, False)):
        no = 1 if one_origin else n
        lat0, lon0, h0 = points(r, no, 2e3)
        lat0 = np.clip(lat0, -80, 80)
        if not deg:
            lat0, lon0 = lat0 * D2R, lon0 * D2R
        lat0, lon0, h0 = f32(lat0), f32(lon0), f32(h0)
        # the origin per item (a broadcast origin repeated), in radians, and its float64 ECEF
        la0w, lo0w, h0w = (np.repeat(v, n) if one_origin else v for v in (lat0, lon0, h0))
        la0r, lo0r = ang(la0w, deg), ang(lo0w, deg)
        x0, y0, z0 = ecef(la0r, lo0r, h0w)
        e = r.uniform(-span, span, n)
        nn = r.uniform(-span, span, n)
        u = r.uniform(-span / 10, span / 10, n)
        if src in ("enu", "ned"):
            ins = (f32(e), f32(nn), f32(u)) if src == "enu" else (f32(nn), f32(e), f32(-u))
            ee, en, eu = (ins[0], ins[1], ins[2]) if src == "enu" else (ins[1], ins[0], -ins[2])
            dx, dy, dz = enu_inv(ee, en, eu, la0r, lo0r)
            x, y, z = x0 + dx, y0 + dy, z0 + dz
            if dst == "ecef":
                outs = (x, y, z)
                tols = [(6e-7, 1.0, "plain")] * 3
                why = ("origin ECEF plus the rotated offset in float32: the output is float32 ECEF (0.5 m spacing):"
                       " rtol 6e-7 plus 1 m")
            else:
                la, lo, hh = geodetic(x, y, z)
                outs = (ang_out(la, deg), ang_out(lo, deg), hh)
                at = 1.2e-7 / (D2R if deg else 1.0)
                mode = "angle_deg" if deg else "angle_rad"
                # lane oracle-3 (2026-12-05): the angle bound is one float32 spacing of the output word (a degree
                # word above 128 is spaced 1.5e-5, more than 1.2e-7 rad), and the height carries the correction's
                # own accuracy, `to_local`'s ~1e-7 of the offset (geodetic2enu's bound), over 1 cm
                off = float(np.max(np.sqrt(ee.astype(float) ** 2 + en.astype(float) ** 2 + eu.astype(float) ** 2)))
                tols = [(0.0, spacing_atol(outs[0], 1, at), mode), (0.0, spacing_atol(outs[1], 1, at), mode),
                        (0.0, 0.01 + 3e-7 * off, "plain")]
                why = ("the ECEF route then one local correction (astro/geodesy.mojo from_local): the angles within"
                       " about one float32 spacing of the output word (at least 1.2e-7 rad, 0.8 m north), the height"
                       " within 1 cm plus the correction's 3e-7 of the offset")
        else:
            if src == "ecef":
                dx, dy, dz = enu_inv(e, nn, u, la0r, lo0r)
                ins = (f32(x0 + dx), f32(y0 + dy), f32(z0 + dz))
                px, py, pz = ins
                tols = [(0.0, 1.5, "plain")] * 3
                why = ("the input is float32 ECEF (0.5 m spacing) and the origin's float32 ECEF is rounded the same"
                       " way: 1.5 m, three spacings (astro/geodesy.mojo to_local)")
            else:
                la = la0r + nn / A
                lo = lo0r + e / (A * np.cos(la0r))
                ins = (f32(ang_out(la, deg)), f32(ang_out(lo, deg)), f32(h0w + u))
                px, py, pz = ecef(ang(ins[0], deg), ang(ins[1], deg), ins[2])
                # lane oracle-3 (2026-12-05): 3e-7 of the OFFSET (the vector), as the reason states, not of each
                # component: an up of 1.3 km on a 250 km offset carries the offset's float32 error (~2 cm)
                ox, oy, oz = px - x0, py - y0, pz - z0
                off = float(np.max(np.sqrt(ox * ox + oy * oy + oz * oz)))
                tols = [(0.0, 3e-3 + 3e-7 * off, "plain")] * 3
                why = ("from angle and height differences (astro/geodesy.mojo geodetic_to_enu), ~1e-7 of the offset:"
                       " 3e-7 of the largest offset of the case plus 3 mm, on every component")
            oe, on, ou = enu_rot(px - x0, py - y0, pz - z0, la0r, lo0r)
            outs = (oe, on, ou) if dst == "enu" else (on, oe, -ou)
        c = fix.case(case).items(n).op(op).word("OW_DEG", deg).word("OW_IN_KIND", kin).word("OW_OUT_KIND", kout)
        for v in ins:
            c.input(v, 1)
        stride = 0 if one_origin else 1
        c.input(lat0, stride).input(lon0, stride).input(h0, stride)
        for v, (rt, at, mode) in zip(outs, tols):
            c.output(v, 1, rt, at, mode)
        c.why(why)
    zero_items(fix, op, [1] * 6, [1, 1, 1], (("OW_DEG", 1), ("OW_IN_KIND", kin), ("OW_OUT_KIND", kout)))
    return fix


def gen_eci(name):
    to_ecef = name == "eci_to_ecef"
    fix = fx(name, "float64 closed form: r_ECEF = R3(era) r_ECI (and its transpose), era in radians",
             f"mojolearn.astro.{name}(x, y, z, era)")
    r = rng(name)
    for case, n, rmax, beras in (("leo", 12, 7.5e6, False), ("geo", 6, 4.3e7, False), ("one_era", 8, 7.5e6, True),
                                 ("one_item", 1, 7e6, False)):
        v = r.normal(size=(n, 3))
        v = v / np.linalg.norm(v, axis=1, keepdims=True) * r.uniform(6.4e6, rmax, size=(n, 1))
        era = r.uniform(-7.0, 7.0, 1 if beras else n)
        x, y, z = (f32(v[:, k]) for k in range(3))
        era = f32(era)
        th = np.repeat(era, n) if beras else era
        c, s = np.cos(th), np.sin(th)
        if to_ecef:
            outs = (c * x + s * y, -s * x + c * y, z)
        else:
            outs = (c * x - s * y, s * x + c * y, z)
        mag = float(np.max(np.linalg.norm(v, axis=1)))
        cs = fix.case(case).items(n).op("ASTRO_OP_ECI_ROTATE").word("OW_OUT_KIND", 1 if to_ecef else 0)
        cs.input(x, 1).input(y, 1).input(z, 1).input(era, 0 if beras else 1)
        for o in outs:
            cs.output(o, 1, 0.0, 6e-7 * mag)
        cs.why(f"the angle wrapped to [-pi, pi] then one sine, one cosine and two products in float32 on radii up to"
               f" {mag:.3g} m: 6e-7 of the radius (~10 spacings)")
    zero_items(fix, "ASTRO_OP_ECI_ROTATE", [1, 1, 1, 1], [1, 1, 1], (("OW_OUT_KIND", 1 if to_ecef else 0),))
    return fix


def gen_earth_rotation_angle():
    fix = fx("earth_rotation_angle", "float64 IAU 2000 Earth rotation angle: 2 pi (0.7790572732640 +"
             " 1.00273781191135448 (jd - 2451545.0)), modulo 2 pi", "mojolearn.astro.earth_rotation_angle(jd_day,"
             " jd_fraction)")
    r = rng("era")
    day = f32(np.floor(r.uniform(2440000, 2470000, 12)) + 0.5)
    frac = f32(r.uniform(0, 1, 12))
    want = np.mod(2 * math.pi * (0.7790572732640 + 0.00273781191135448 * (day - 2451545.0)
                                 + np.mod(day - 2451545.0, 1.0) + frac * 1.00273781191135448), 2 * math.pi)
    (fix.case("random_dates").items(12).op("ASTRO_OP_EARTH_ROTATION").input(day, 1).input(frac, 1)
     .output(want, 1, 0.0, 4e-5, "angle_rad")
     .why("the float32 turn count ERA0 + rate d is near 30 for dates within a century of J2000 (spacing 1.9e-6"
          " of a turn, 1.2e-5 rad) before its fraction is taken: 4e-5 rad, compared modulo 2 pi"))
    day = f32([2451545.0])
    frac = f32([0.0])
    (fix.case("j2000").items(1).op("ASTRO_OP_EARTH_ROTATION").input(day, 1).input(frac, 1)
     .output([2 * math.pi * 0.7790572732640], 1, 0.0, 2e-6, "angle_rad")
     .why("at J2000.0 the angle is 2 pi 0.7790572732640 exactly; one float32 product: 2e-6 rad"))
    zero_items(fix, "ASTRO_OP_EARTH_ROTATION", [1, 1], [1])
    return fix


def gen_haversine_distance():
    fix = fx("haversine_distance", "float64 closed form (the haversine great-circle distance, 2 R asin(sqrt(h)))",
             "mojolearn.astro.haversine_distance(lat1, lon1, lat2, lon2, radius=R, deg=deg)")
    r = rng("hav")
    for case, n, deg, radius in (("random_deg", 16, 1, 6371008.8), ("random_rad", 8, 0, 6371008.8),
                                 ("unit_sphere", 6, 1, 1.0), ("one_item", 1, 1, 6371008.8)):
        r32 = float(np.float32(radius))  # the body reads its float words as float32
        la1, lo1, la2, lo2 = (r.uniform(-80, 80, n), r.uniform(-180, 180, n), r.uniform(-80, 80, n),
                              r.uniform(-180, 180, n))
        if not deg:
            la1, lo1, la2, lo2 = (v * D2R for v in (la1, lo1, la2, lo2))
        la1, lo1, la2, lo2 = (f32(v) for v in (la1, lo1, la2, lo2))
        a1, o1, a2, o2 = (ang(v, deg) for v in (la1, lo1, la2, lo2))
        h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
        d = 2 * r32 * np.arcsin(np.minimum(1.0, np.sqrt(h)))
        # asin's slope is unbounded at the antipode: the random pairs stay below sqrt(h) = 0.995
        sel = np.nonzero(np.sqrt(h) < 0.995)[0]
        (fix.case(case).items(len(sel)).op("ASTRO_OP_HAVERSINE").word("OW_DEG", deg).float("F_PARAM", radius)
         .input(la1[sel], 1).input(lo1[sel], 1).input(la2[sel], 1).input(lo2[sel], 1)
         .output(d[sel], 1, 3e-6, 1e-6 * radius)
         .why("sines and cosines of float32 angles, asin(sqrt(h)) kept below sqrt(h) = 0.995 (off the antipode):"
              " rtol 3e-6 plus 1e-6 R"))
    r32 = float(np.float32(6371008.8))
    (fix.case("same_point_and_one_degree").items(2).op("ASTRO_OP_HAVERSINE").word("OW_DEG", 1)
     .float("F_PARAM", 6371008.8).input(f32([10.0, 0.0]), 1).input(f32([20.0, 0.0]), 1)
     .input(f32([10.0, 0.0]), 1).input(f32([20.0, 1.0]), 1)
     .output([0.0, r32 * math.pi / 180.0], 1, 3e-6, 1e-3)
     .why("a point and itself is 0; one degree of the equator is R pi / 180: rtol 3e-6"))
    zero_items(fix, "ASTRO_OP_HAVERSINE", [1, 1, 1, 1], [1], (("OW_DEG", 1),))
    return fix


def vincenty_inverse64(lat1, lon1, lat2, lon2, tol=1e-12, max_iter=1000):
    """Vincenty (1975) inverse on WGS-84, float64, radians: (s, az1, az2) with az2 the forward azimuth at point 2."""
    u1 = math.atan((1 - F) * math.tan(lat1))
    u2 = math.atan((1 - F) * math.tan(lat2))
    L = math.remainder(lon2 - lon1, 2 * math.pi)
    su1, cu1, su2, cu2 = math.sin(u1), math.cos(u1), math.sin(u2), math.cos(u2)
    lam = L
    for _ in range(max_iter):
        sl, cl = math.sin(lam), math.cos(lam)
        ss = math.hypot(cu2 * sl, cu1 * su2 - su1 * cu2 * cl)
        if ss == 0.0:
            return 0.0, 0.0, 0.0
        cs = su1 * su2 + cu1 * cu2 * cl
        sigma = math.atan2(ss, cs)
        sa = cu1 * cu2 * sl / ss
        c2a = 1 - sa * sa
        c2m = cs - 2 * su1 * su2 / c2a if c2a != 0 else 0.0
        C = F / 16 * c2a * (4 + F * (4 - 3 * c2a))
        prev = lam
        lam = L + (1 - C) * F * sa * (sigma + C * ss * (c2m + C * cs * (-1 + 2 * c2m * c2m)))
        if abs(lam - prev) < tol:
            break
    else:
        return float("nan"), float("nan"), float("nan")
    u2_ = c2a * (A * A - B * B) / (B * B)
    big_a = 1 + u2_ / 16384 * (4096 + u2_ * (-768 + u2_ * (320 - 175 * u2_)))
    big_b = u2_ / 1024 * (256 + u2_ * (-128 + u2_ * (74 - 47 * u2_)))
    ds = big_b * ss * (c2m + big_b / 4 * (cs * (-1 + 2 * c2m * c2m) - big_b / 6 * c2m * (-3 + 4 * ss * ss)
                                          * (-3 + 4 * c2m * c2m)))
    s = B * big_a * (sigma - ds)
    sl, cl = math.sin(lam), math.cos(lam)
    az1 = math.atan2(cu2 * sl, cu1 * su2 - su1 * cu2 * cl)
    az2 = math.atan2(cu1 * sl, -su1 * cu2 + cu1 * su2 * cl)
    return s, az1, az2


def vincenty_direct64(lat1, lon1, az1, s, tol=1e-14, max_iter=1000):
    """Vincenty (1975) direct on WGS-84, float64, radians: (lat2, lon2, az2), az2 the forward azimuth at point 2."""
    u1 = math.atan((1 - F) * math.tan(lat1))
    su1, cu1 = math.sin(u1), math.cos(u1)
    sa1, ca1 = math.sin(az1), math.cos(az1)
    sigma1 = math.atan2(math.tan(u1), ca1)
    sa = cu1 * sa1
    c2a = 1 - sa * sa
    u2_ = c2a * (A * A - B * B) / (B * B)
    big_a = 1 + u2_ / 16384 * (4096 + u2_ * (-768 + u2_ * (320 - 175 * u2_)))
    big_b = u2_ / 1024 * (256 + u2_ * (-128 + u2_ * (74 - 47 * u2_)))
    sigma = s / (B * big_a)
    for _ in range(max_iter):
        c2m = math.cos(2 * sigma1 + sigma)
        ss, cs = math.sin(sigma), math.cos(sigma)
        ds = big_b * ss * (c2m + big_b / 4 * (cs * (-1 + 2 * c2m * c2m) - big_b / 6 * c2m * (-3 + 4 * ss * ss)
                                              * (-3 + 4 * c2m * c2m)))
        prev = sigma
        sigma = s / (B * big_a) + ds
        if abs(sigma - prev) < tol:
            break
    c2m = math.cos(2 * sigma1 + sigma)
    ss, cs = math.sin(sigma), math.cos(sigma)
    tmp = su1 * ss - cu1 * cs * ca1
    lat2 = math.atan2(su1 * cs + cu1 * ss * ca1, (1 - F) * math.hypot(sa, tmp))
    lam = math.atan2(ss * sa1, cu1 * cs - su1 * ss * ca1)
    C = F / 16 * c2a * (4 + F * (4 - 3 * c2a))
    L = lam - (1 - C) * F * sa * (sigma + C * ss * (c2m + C * cs * (-1 + 2 * c2m * c2m)))
    lon2 = math.remainder(lon1 + L, 2 * math.pi)
    az2 = math.atan2(sa, -tmp)
    return lat2, lon2, az2


def _dms(d, m, s):
    return math.copysign(abs(d) + m / 60 + s / 3600, d)


def check_vincenty_example():
    """Vincenty's worked example (Geoscience Australia): Flinders Peak to Buninyong."""
    lat1, lon1 = -_dms(37, 57, 3.72030), _dms(144, 25, 29.52440)
    lat2, lon2 = -_dms(37, 39, 10.15610), _dms(143, 55, 35.38390)
    s, a1, a2 = vincenty_inverse64(lat1 * D2R, lon1 * D2R, lat2 * D2R, lon2 * D2R)
    assert abs(s - 54972.271) < 1e-3, s
    assert abs((a1 / D2R) % 360 - _dms(306, 52, 5.37)) < 1e-5
    return lat1, lon1, lat2, lon2


def gen_vincenty_inverse():
    fix = fx("vincenty_inverse", "float64 Vincenty (1975) inverse on WGS-84 in tools/oracle/gen_astro.py (no geodesy"
             " library in the environment; checked against Vincenty's Flinders Peak to Buninyong example)",
             "mojolearn.astro.vincenty_inverse(lat1, lon1, lat2, lon2, deg=deg, tol=1e-7, max_iter=200)")
    lat1, lon1, lat2, lon2 = check_vincenty_example()
    r = rng("vinv")
    sets = [("flinders_buninyong", 1, 1, [lat1], [lon1], [lat2], [lon2])]
    for case, n, deg, spread in (("random_deg", 12, 1, 60.0), ("random_rad", 6, 0, 60.0), ("short_lines", 6, 1, 0.05)):
        la1 = r.uniform(-70, 70, n)
        lo1 = r.uniform(-180, 180, n)
        la2 = np.clip(la1 + r.uniform(-spread, spread, n), -80, 80)
        lo2 = lo1 + r.uniform(-spread, spread, n)
        lo2 = (lo2 + 180) % 360 - 180
        sets.append((case, n, deg, la1, lo1, la2, lo2))
    sets.append(("coincident", 2, 1, [12.0, -40.0], [33.0, 100.0], [12.0, -40.0], [33.0, 100.0]))
    for case, n, deg, la1, lo1, la2, lo2 in sets:
        conv = (lambda v: np.asarray(v, float)) if deg else (lambda v: np.asarray(v, float) * D2R)
        la1, lo1, la2, lo2 = (f32(conv(v)) for v in (la1, lo1, la2, lo2))
        res = [vincenty_inverse64(*(ang(np.float64(v), deg) for v in vals))
               for vals in zip(la1, lo1, la2, lo2)]
        s = np.array([x[0] for x in res])
        z1 = np.array([ang_out(x[1], deg) for x in res])
        z2 = np.array([ang_out(x[2], deg) for x in res])
        mode = "angle_deg" if deg else "angle_rad"
        at = 3e-5 / (D2R if deg else 1.0)
        c = fix.case(case).items(n).op("ASTRO_OP_VINCENTY_INVERSE").word("OW_DEG", deg).word("OW_MAXIT", 200)
        c.float("F_PARAM", 1e-7).input(la1, 1).input(lo1, 1).input(la2, 1).input(lo2, 1)
        c.output(s, 1, 3e-6, 0.5).output(z1, 1, 0.0, at, mode).output(z2, 1, 0.0, at, mode)
        c.why("the float32 iteration on lambda stops at tol 1e-7 rad (about 0.6 m of arc) and its series carry"
              " ~1e-6 relative error: the distance within rtol 3e-6 plus 0.5 m; the azimuths within 3e-5 rad"
              " (short lines' azimuths come from small float32 differences), compared modulo a full turn")
    zero_items(fix, "ASTRO_OP_VINCENTY_INVERSE", [1, 1, 1, 1], [1, 1, 1], (("OW_DEG", 1), ("OW_MAXIT", 200)))
    return fix


def gen_vincenty_direct():
    fix = fx("vincenty_direct", "float64 Vincenty (1975) direct on WGS-84 in tools/oracle/gen_astro.py (no geodesy"
             " library in the environment; checked against Vincenty's Flinders Peak to Buninyong example)",
             "mojolearn.astro.vincenty_direct(lat1, lon1, azimuth1, distance, deg=deg, tol=1e-7, max_iter=200)")
    lat1, lon1, lat2, lon2 = check_vincenty_example()
    s0, a10, _ = vincenty_inverse64(lat1 * D2R, lon1 * D2R, lat2 * D2R, lon2 * D2R)
    back = vincenty_direct64(lat1 * D2R, lon1 * D2R, a10, s0)
    assert abs(back[0] / D2R - lat2) < 1e-9 and abs(back[1] / D2R - lon2) < 1e-9
    r = rng("vdir")
    sets = [("flinders_buninyong", 1, 1, [lat1], [lon1], [a10 / D2R], [s0])]
    for case, n, deg, smax in (("random_deg", 12, 1, 5e6), ("random_rad", 6, 0, 5e6), ("short_lines", 6, 1, 1e3)):
        la1 = r.uniform(-70, 70, n)
        lo1 = r.uniform(-180, 180, n)
        az = r.uniform(-180, 180, n)
        s = r.uniform(1.0, smax, n)
        if not deg:
            la1, lo1, az = la1 * D2R, lo1 * D2R, az * D2R
        sets.append((case, n, deg, la1, lo1, az, s))
    sets.append(("zero_distance", 1, 1, [30.0], [60.0], [45.0], [0.0]))
    for case, n, deg, la1, lo1, az, s in sets:
        la1, lo1, az, s = (f32(v) for v in (la1, lo1, az, s))
        res = [vincenty_direct64(ang(a, deg), ang(o, deg), ang(z, deg), d) for a, o, z, d in zip(la1, lo1, az, s)]
        mode = "angle_deg" if deg else "angle_rad"
        at = 1.5e-7 / (D2R if deg else 1.0)
        c = fix.case(case).items(n).op("ASTRO_OP_VINCENTY_DIRECT").word("OW_DEG", deg).word("OW_MAXIT", 200)
        c.float("F_PARAM", 1e-7).input(la1, 1).input(lo1, 1).input(az, 1).input(s, 1)
        # lane oracle-3 (2026-12-05): "two float32 spacings of the angle" is two spacings of the output word (a
        # degree word near 150 is spaced 1.5e-5, a radian word near 3 2.4e-7), at least 1.5e-7 rad
        lat_out = [ang_out(x[0], deg) for x in res]
        lon_out = [ang_out(x[1], deg) for x in res]
        c.output(lat_out, 1, 0.0, spacing_atol(lat_out, 2, at), mode)
        c.output(lon_out, 1, 0.0, spacing_atol(lon_out, 2, at), mode)
        c.output([ang_out(x[2], deg) for x in res], 1, 0.0, 3e-5 / (D2R if deg else 1.0), mode)
        c.why("the end point within two float32 spacings of the output word (at least 1.5e-7 rad, about 1 m) after"
              " the float32 sigma iteration; the end azimuth within 3e-5 rad; compared modulo a full turn")
    zero_items(fix, "ASTRO_OP_VINCENTY_DIRECT", [1, 1, 1, 1], [1, 1, 1], (("OW_DEG", 1), ("OW_MAXIT", 200)))
    return fix


# ---------------------------------------------------------------------------------------------------- Kepler


def coe2rv64(a, e, inc, raan, argp, nu, mu):
    p = a * (1 - e * e)
    r = p / (1 + e * np.cos(nu))
    rp = np.stack([r * np.cos(nu), r * np.sin(nu), np.zeros_like(nu)], axis=-1)
    vp = np.stack([-np.sqrt(mu / p) * np.sin(nu), np.sqrt(mu / p) * (e + np.cos(nu)), np.zeros_like(nu)], axis=-1)
    co, so, cw, sw, ci, si = np.cos(raan), np.sin(raan), np.cos(argp), np.sin(argp), np.cos(inc), np.sin(inc)
    P = np.stack([co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si], axis=-1)
    Q = np.stack([-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si], axis=-1)
    return rp[..., :1] * P + rp[..., 1:2] * Q, vp[..., :1] * P + vp[..., 1:2] * Q


def rv2coe64(r, v, mu):
    h = np.cross(r, v)
    n = np.array([-h[1], h[0], 0.0])
    rn = np.linalg.norm(r)
    ev = ((v @ v - mu / rn) * r - (r @ v) * v) / mu
    e = np.linalg.norm(ev)
    hn = np.linalg.norm(h)
    p = h @ h / mu
    inc = math.acos(h[2] / hn)
    raan = math.atan2(n[1], n[0]) % (2 * math.pi)
    nu = math.atan2((h @ np.cross(ev, r)) / hn, r @ ev)
    px = r @ n
    py = (r @ np.cross(h, n)) / hn
    argp = (math.atan2(py, px) - nu) % (2 * math.pi)
    nu = math.remainder(nu, 2 * math.pi)
    return p / (1 - e * e), e, inc, raan, argp, nu


def gen_kepler_to_state():
    fix = fx("kepler_to_state", "float64 closed form (Vallado COE2RV: the perifocal state rotated by R3(-raan)"
             " R1(-inc) R3(-argp)), checked against its inverse", "mojolearn.astro.kepler_to_state(a, ecc, inc, raan,"
             " argp, nu, mu=GM_EARTH, deg=deg)")
    r = rng("k2s")
    for case, n, deg in (("random_rad", 12, 0), ("random_deg", 8, 1), ("one_item", 1, 0)):
        a = r.uniform(6.8e6, 4.2e7, n)
        e = r.uniform(0.0, 0.7, n)
        inc, raan, argp, nu = (r.uniform(0, math.pi, n), r.uniform(0, 2 * math.pi, n), r.uniform(0, 2 * math.pi, n),
                               r.uniform(-math.pi, math.pi, n))
        if deg:
            inc, raan, argp, nu = (v / D2R for v in (inc, raan, argp, nu))
        a, e, inc, raan, argp, nu = (f32(v) for v in (a, e, inc, raan, argp, nu))
        mu = float(np.float32(MU))
        rr, vv = coe2rv64(a, e, ang(inc, deg), ang(raan, deg), ang(argp, deg), ang(nu, deg), mu)
        back = rv2coe64(rr[0], vv[0], mu)
        assert abs(back[0] - a[0]) < 1e-6 * a[0] and abs(back[1] - e[0]) < 1e-9
        rmax = float(np.max(np.linalg.norm(rr, axis=1)))
        vmax = float(np.max(np.linalg.norm(vv, axis=1)))
        c = fix.case(case).items(n).op("ASTRO_OP_KEPLER_TO_STATE").word("OW_DEG", deg).float("F_PARAM", MU)
        for x in (a, e, inc, raan, argp, nu):
            c.input(x, 1)
        c.output(rr, 3, 0.0, 1e-6 * rmax).output(vv, 3, 0.0, 1e-6 * vmax)
        c.why("eight sines and cosines of float32 angles and about 20 products: 1e-6 of the largest radius and"
              " speed (~16 spacings)")
    zero_items(fix, "ASTRO_OP_KEPLER_TO_STATE", [1] * 6, [3, 3], (("OW_DEG", 0),))
    return fix


def gen_state_to_kepler():
    fix = fx("state_to_kepler", "float64 closed form (poliastro rv2coe, a = p / (1 - e^2); raan and argp in [0, 2"
             " pi), nu in [-pi, pi))", "mojolearn.astro.state_to_kepler(r, v, mu=GM_EARTH, deg=deg)")
    r = rng("s2k")
    mu = MU
    for case, n, deg in (("random_rad", 12, 0), ("random_deg", 6, 1)):
        a = r.uniform(6.8e6, 4.2e7, n)
        e = r.uniform(0.05, 0.7, n)
        inc = r.uniform(0.2, math.pi - 0.2, n)
        raan, argp, nu = r.uniform(0, 2 * math.pi, n), r.uniform(0, 2 * math.pi, n), r.uniform(-3, 3, n)
        rr, vv = coe2rv64(a, e, inc, raan, argp, nu, mu)
        rr, vv = f32(rr), f32(vv)
        el = np.array([rv2coe64(rr[k], vv[k], float(np.float32(mu))) for k in range(n)])
        c = fix.case(case).items(n).op("ASTRO_OP_STATE_TO_KEPLER").word("OW_DEG", deg).float("F_PARAM", mu)
        c.input(rr, 3).input(vv, 3)
        mode = "angle_deg" if deg else "angle_rad"
        u = 1.0 / D2R if deg else 1.0
        c.output(el[:, 0], 1, 1e-5, 0.0).output(el[:, 1], 1, 0.0, 3e-6)
        c.output(el[:, 2] * u, 1, 0.0, 3e-6 * u, mode).output(el[:, 3] * u, 1, 0.0, 3e-6 * u, mode)
        c.output(el[:, 4] * u, 1, 0.0, 1e-4 * u, mode).output(el[:, 5] * u, 1, 0.0, 1e-4 * u, mode)
        c.why("float32 cross products of r and v: a within 1e-5 of itself (a = p / (1 - e^2) amplifies), e within"
              " 3e-6, inc and raan within 3e-6 rad; argp and nu within 1e-4 rad (their split is e's direction,"
              " ill-conditioned as e falls: e >= 0.05 here), angles modulo a full turn")
    rr = f32([[7.0e6, 0.0, 0.0]])
    vv = f32([[0.0, math.sqrt(MU / 7.0e6), 0.0]])
    c = fix.case("circular_equatorial").items(1).op("ASTRO_OP_STATE_TO_KEPLER").word("OW_DEG", 0).float("F_PARAM", MU)
    c.input(rr, 3).input(vv, 3)
    c.output([7.0e6], 1, 1e-5, 0.0).output([0.0], 1, 0.0, 3e-6)
    for _ in range(4):
        c.output([0.0], 1, 0.0, 3e-6, "angle_rad")
    c.why("e and inc below the 1e-6 thresholds: raan = argp = 0 and nu the true longitude atan2(ry, rx) = 0 (the"
          " poliastro case), a within 1e-5")
    zero_items(fix, "ASTRO_OP_STATE_TO_KEPLER", [3, 3], [1] * 6, (("OW_DEG", 0),))
    return fix


def two_body(t, y, mu):
    r = y[:3]
    return np.concatenate([y[3:], -mu * r / np.linalg.norm(r) ** 3])


def gen_kepler_propagate():
    fix = fx("kepler_propagate", f"{SCIPY} scipy.integrate.solve_ivp(two-body ODE, method='DOP853', rtol=1e-12,"
             f" atol=1e-6) from t = 0 (the closed form's epoch)", "mojolearn.astro.kepler_propagate(r0, v0, t,"
             " mu=GM_EARTH, newton_iterations=12)")
    r = rng("kprop")
    for case, n, nt, emax in (("leo_ensemble", 4, 7, 0.1), ("eccentric", 3, 5, 0.6), ("one_body", 1, 9, 0.01)):
        a = r.uniform(6.8e6, 1.2e7, n)
        e = r.uniform(0.0, emax, n)
        inc, raan, argp, nu = (r.uniform(0, math.pi, n), r.uniform(0, 2 * math.pi, n), r.uniform(0, 2 * math.pi, n),
                               r.uniform(-math.pi, math.pi, n))
        r0, v0 = coe2rv64(a, e, inc, raan, argp, nu, MU)
        r0, v0 = f32(r0), f32(v0)
        t = f32(np.linspace(0.0, 5400.0, nt))
        mu = float(np.float32(MU))
        ro = np.zeros((n, nt, 3))
        vo = np.zeros((n, nt, 3))
        for k in range(n):
            sol = solve_ivp(two_body, (0.0, float(t[-1])), np.concatenate([r0[k], v0[k]]), method="DOP853",
                            t_eval=t, rtol=1e-12, atol=1e-6, args=(mu,))
            ro[k] = sol.y[:3].T
            vo[k] = sol.y[3:].T
        c = fix.case(case).items(n).op("ASTRO_OP_KEPLER_PROPAGATE").word("OW_T", nt).word("OW_MAXIT", 12)
        c.float("F_PARAM", MU).input(r0, 3).input(v0, 3).input(t, 0)
        c.output(ro, 3 * nt, 0.0, 30.0).output(vo, 3 * nt, 0.0, 0.03)
        c.why("float32 elements (a to ~0.5 m) and a float32 mean anomaly n t + M0 near 6 rad (spacing 4.8e-7 rad,"
              " 3.4 m along a 7e6 m orbit) through 12 Newton steps: 30 m and 3 cm/s")
    r0 = f32([[7.0e6, 0.0, 0.0]])
    v0 = f32([[0.0, 1.2e4, 0.0]])
    c = fix.case("hyperbolic_is_nan").items(1).op("ASTRO_OP_KEPLER_PROPAGATE").word("OW_T", 2).word("OW_MAXIT", 12)
    c.float("F_PARAM", MU).input(r0, 3).input(v0, 3).input(f32([0.0, 60.0]), 0)
    c.output(np.full(6, np.nan), 6, 0.0, 0.0).output(np.full(6, np.nan), 6, 0.0, 0.0)
    c.why("only elliptic orbits are propagated (the docstring): a hyperbolic body's rows are NaN")
    zero_items(fix, "ASTRO_OP_KEPLER_PROPAGATE", [3, 3, 1], [3, 3], (("OW_T", 1), ("OW_MAXIT", 12)))
    return fix


# ---------------------------------------------------------------------------------------------------- propagation


def force_rhs(model, p):
    """The family's force models in float64 (astro/orbit.mojo `accel`): two-body, J2, drag in an atmosphere turning
    with the Earth about z (height r - r_eq), and the flat-Earth ballistic model."""
    def f(t, y):
        r, v = y[:3], y[3:]
        if model == "ballistic":
            acc = np.array([0.0, 0.0, -p["g"]])
            if p["bc"] != 0.0:
                rho = p["rho0"] * math.exp(-(r[2] - p["h0"]) / p["hs"])
                acc = acc - 0.5 * rho * p["bc"] * np.linalg.norm(v) * v
            return np.concatenate([v, acc])
        rn = np.linalg.norm(r)
        acc = -p["mu"] * r / rn ** 3
        if model in ("j2", "j2_drag"):
            k = 1.5 * p["j2"] * p["mu"] * p["req"] ** 2 / rn ** 5
            f5 = 5.0 * r[2] ** 2 / rn ** 2
            acc = acc + k * np.array([r[0] * (f5 - 1), r[1] * (f5 - 1), r[2] * (f5 - 3)])
        if model in ("drag", "j2_drag"):
            vrel = np.array([v[0] + p["omega"] * r[1], v[1] - p["omega"] * r[0], v[2]])
            rho = p["rho0"] * math.exp(-((rn - p["req"]) - p["h0"]) / p["hs"])
            acc = acc - 0.5 * rho * p["bc"] * np.linalg.norm(vrel) * vrel
        return np.concatenate([v, acc])
    return f


def fixed_step64(method, f, y0, t0, times, dt):
    """The fixed-step methods in float64 with the body's step rule: per output interval n = ceil(span / dt) equal
    steps of span / n (astro/orbit.mojo propagate_item)."""
    y = np.array(y0, float)
    t = t0
    out = []
    c1, c2 = 0.6756035959798289, -0.17560359597982877
    d1, d2 = 1.3512071919596578, -1.7024143839193153

    def acc(yy):
        return f(0.0, yy)[3:]

    for target in times:
        span = target - t
        if span > 0:
            n = max(1, math.ceil(span / dt))
            h = span / n
            for _ in range(n):
                if method == "RK4":
                    k1 = f(0, y)
                    k2 = f(0, y + h / 2 * k1)
                    k3 = f(0, y + h / 2 * k2)
                    k4 = f(0, y + h * k3)
                    y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                elif method == "leapfrog":
                    y[3:] += h / 2 * acc(y)
                    y[:3] += h * y[3:]
                    y[3:] += h / 2 * acc(y)
                else:
                    for cc, dd in ((c1, d1), (c2, d2), (c2, d1), (c1, None)):
                        y[:3] += cc * h * y[3:]
                        if dd is not None:
                            y[3:] += dd * h * acc(y)
            t = target
        out.append(y.copy())
    return np.array(out)


OPS = {"RK4": "ASTRO_OP_PROPAGATE_RK4", "RK45": "ASTRO_OP_PROPAGATE_RK45", "leapfrog": "ASTRO_OP_PROPAGATE_LEAPFROG",
       "yoshida4": "ASTRO_OP_PROPAGATE_YOSHIDA4"}
FORCES = {"two_body": 0, "j2": 1, "drag": 2, "j2_drag": 3, "ballistic": 4}


def propagate_case(fix, case, method, model, r0, v0, t, p, t0=0.0, dt=None, rtol=1e-6, atol=1e-3,
                   max_step=float("inf"), floor_r=30.0, floor_v=0.03, why_fixed=None):
    n, nt = len(r0), len(t)
    f = force_rhs(model, p)
    ro = np.zeros((n, nt, 3))
    vo = np.zeros((n, nt, 3))
    spread_r, spread_v = 0.0, 0.0
    for k in range(n):
        y0 = np.concatenate([r0[k], v0[k]])
        if method == "RK45":
            sol = solve_ivp(f, (t0, float(t[-1])), y0, method="RK45", t_eval=t, rtol=rtol, atol=atol,
                            max_step=max_step)
            truth = solve_ivp(f, (t0, float(t[-1])), y0, method="DOP853", t_eval=t, rtol=1e-12, atol=1e-9)
            ys = sol.y.T
            spread_r = max(spread_r, float(np.max(np.abs(sol.y[:3] - truth.y[:3]))))
            spread_v = max(spread_v, float(np.max(np.abs(sol.y[3:] - truth.y[3:]))))
        else:
            ys = fixed_step64(method, f, y0, t0, t, dt)
        ro[k] = ys[:, :3]
        vo[k] = ys[:, 3:]
    tol_r = floor_r + 5.0 * spread_r
    tol_v = floor_v + 5.0 * spread_v
    c = fix.case(case).items(n).op(OPS[method]).word("OW_T", nt).word("OW_FORCE", FORCES[model])
    c.word("OW_MAXIT", 100000)
    keys = (("F_MU", "mu"), ("F_J2", "j2"), ("F_REQ", "req"), ("F_BC", "bc"), ("F_RHO0", "rho0"), ("F_H0", "h0"),
            ("F_HSCALE", "hs"), ("F_OMEGA", "omega"), ("F_G", "g"))
    for word, key in keys:
        if key in p:
            c.float(word, p[key])
    c.float("F_T0", t0).float("F_RTOL", rtol).float("F_ATOL", atol).float("F_MAXSTEP", max_step)
    if dt is not None:
        c.float("F_DT", dt)
    c.input(r0, 3 if n > 1 else 3).input(v0, 3).input(t, 0)
    c.output(ro, 3 * nt, 0.0, tol_r).output(vo, 3 * nt, 0.0, tol_v)
    if method == "RK45":
        c.why(f"SciPy's RK45 with the same rtol / atol / max_step in float64 against the body's float32 RK45: the"
              f" step decisions may part on float32 error estimates, so the bound is {floor_r} m / {floor_v} m/s of"
              f" float32 accumulation plus five times SciPy RK45's own distance from a DOP853 rtol 1e-12 solution"
              f" ({spread_r:.3g} m, {spread_v:.3g} m/s)")
    elif why_fixed is not None:
        c.why(why_fixed)
    else:
        c.why(f"the same method and step rule in float64: only float32 accumulation differs (state words spaced"
              f" 0.5 m near 7e6 m over every step): {floor_r} m and {floor_v} m/s")
    return c


def leapfrog_f32_bound(model, p, r0, v0, t, dt, t0=0.0):
    """The worst case of the float32 rounding of the body's kick-drift-kick along the float64 trajectory (lane
    oracle-3, 2026-12-05): each fused update rounds once, so a drift moves a position word by at most half its
    spacing and a kick a velocity word by at most half its spacing, which the drifts carry to the last output time.
    A constant acceleration on a fixed grid rounds the same way at every kick, so the errors add rather than
    average. The largest component of every body. Returns (position bound, velocity bound): the velocity's own bound
    is the same half spacing summed over every kick (lane nfix, 2026-12-06: the Linux native run of 77389f4a07 found
    vz off 2.06e-3 m/s at t = 20 against a fixed 1e-3, linear in t: 400 kicks near 200 m/s, each rounding up to
    7.6e-6 the same way, reach 3e-3; the product's float32 leapfrog is right, the check's velocity floor was not)."""
    f = force_rhs(model, p)
    t_end = float(t[-1])
    worst = 0.0
    worst_v = 0.0
    for k in range(len(r0)):
        y = np.concatenate([np.asarray(r0[k], float), np.asarray(v0[k], float)])
        tt, bound, bound_v = t0, 0.0, 0.0
        for target in t:
            span = float(target) - tt
            if span <= 0:
                continue
            n = max(1, math.ceil(span / dt))
            h = span / n
            for _ in range(n):
                y[3:] += h / 2 * f(0.0, y)[3:]
                half_v = 0.5 * float(np.max(np.spacing(np.abs(y[3:]).astype(np.float32))))
                bound += half_v * (t_end - tt)
                bound_v += half_v
                y[:3] += h * y[3:]
                bound += 0.5 * float(np.max(np.spacing(np.abs(y[:3]).astype(np.float32))))
                y[3:] += h / 2 * f(0.0, y)[3:]
                half_v = 0.5 * float(np.max(np.spacing(np.abs(y[3:]).astype(np.float32))))
                bound += half_v * (t_end - tt - h)
                bound_v += half_v
                tt += h
            tt = float(target)
        worst = max(worst, bound)
        worst_v = max(worst_v, bound_v)
    return worst, worst_v


def leo(r, n):
    a = r.uniform(6.7e6, 7.4e6, n)
    e = r.uniform(0.0, 0.02, n)
    inc, raan, argp, nu = (r.uniform(0.1, 3.0, n), r.uniform(0, 6.2, n), r.uniform(0, 6.2, n), r.uniform(-3, 3, n))
    r0, v0 = coe2rv64(a, e, inc, raan, argp, nu, MU)
    return f32(r0), f32(v0)


def gen_propagate_orbits():
    fix = fx("propagate_orbits", f"{SCIPY} scipy.integrate.solve_ivp(method='RK45', t_eval, rtol, atol, max_step) for"
             f" 'RK45'; float64 RK4 / velocity Verlet / Yoshida 4 with the body's step rule for the fixed-step"
             f" methods; the force model of astro/orbit.mojo `accel` in float64",
             "mojolearn.astro.propagate_orbits(r0, v0, t_eval, method=m, force_model=f, rtol=1e-6, atol=1e-3, dt=dt)")
    r = rng("prop")
    base = {"mu": float(np.float32(MU)), "j2": float(np.float32(J2)), "req": float(np.float32(REQ)),
            "bc": 0.0, "rho0": float(np.float32(1.225)), "h0": 0.0, "hs": float(np.float32(8500.0)),
            "omega": float(np.float32(OMEGA))}
    t = f32(np.linspace(0.0, 3000.0, 5))
    r0, v0 = leo(r, 3)
    propagate_case(fix, "rk45_two_body", "RK45", "two_body", r0, v0, t, base)
    propagate_case(fix, "rk45_j2", "RK45", "j2", r0, v0, t, base)
    drag = dict(base, bc=float(np.float32(0.02)), rho0=float(np.float32(3e-12)), h0=float(np.float32(4e5)),
                hs=float(np.float32(6e4)))
    propagate_case(fix, "rk45_j2_drag", "RK45", "j2_drag", r0, v0, t, drag)
    propagate_case(fix, "rk4_two_body", "RK4", "two_body", r0, v0, t, base, dt=10.0)
    propagate_case(fix, "rk4_drag", "RK4", "drag", r0, v0, t, drag, dt=10.0)
    propagate_case(fix, "leapfrog_j2", "leapfrog", "j2", r0, v0, t, base, dt=5.0, floor_r=60.0, floor_v=0.06)
    propagate_case(fix, "yoshida4_two_body", "yoshida4", "two_body", r0, v0, t, base, dt=10.0)
    r1, v1 = leo(r, 1)
    t1 = f32([0.0, 0.0, 900.0, 900.0, 1800.0])
    propagate_case(fix, "repeated_times_one_body", "RK4", "two_body", r1, v1, t1, base, dt=10.0)
    c = fix.case("decreasing_times").items(1).op("ASTRO_OP_PROPAGATE_RK4").word("OW_T", 3).word("OW_FORCE", 0)
    c.word("OW_MAXIT", 100000).float("F_MU", MU).float("F_DT", 10.0).float("F_RTOL", 1e-6).float("F_ATOL", 1e-3)
    c.float("F_MAXSTEP", float("inf")).input(r1, 3).input(v1, 3).input(f32([0.0, 600.0, 300.0]), 0)
    c.outslot(9, 9).outslot(9, 9)
    c.refuse("t_eval must be non-decreasing")
    return fix


def gen_ballistic_trajectory():
    fix = fx("ballistic_trajectory", f"{SCIPY} scipy.integrate.solve_ivp(method='RK45', t_eval, rtol, atol) of the"
             f" flat-Earth model (uniform gravity -z, drag in an exponential atmosphere of z); the parabola in closed"
             f" form without drag", "mojolearn.astro.ballistic_trajectory(r0, v0, t_eval, ballistic_coefficient=bc,"
             " rtol=1e-6, atol=1e-3)")
    r = rng("ball")
    p = {"g": float(np.float32(9.80665)), "bc": 0.0, "rho0": float(np.float32(1.225)), "h0": 0.0,
         "hs": float(np.float32(8500.0))}
    r0 = f32(np.column_stack([np.zeros(4), np.zeros(4), r.uniform(0, 100, 4)]))
    v0 = f32(np.column_stack([r.uniform(50, 300, 4), r.uniform(-20, 20, 4), r.uniform(50, 300, 4)]))
    t = f32(np.linspace(0.0, 20.0, 6))
    propagate_case(fix, "rk45_vacuum", "RK45", "ballistic", r0, v0, t, p, floor_r=0.02, floor_v=1e-3)
    pd = dict(p, bc=float(np.float32(1e-3)))
    propagate_case(fix, "rk45_drag", "RK45", "ballistic", r0, v0, t, pd, floor_r=0.05, floor_v=2e-3)
    propagate_case(fix, "rk4_drag", "RK4", "ballistic", r0, v0, t, pd, dt=0.05, floor_r=0.05, floor_v=2e-3)
    # lane oracle-3 (2026-12-05): the position bound is the worst case of float32 accumulation over the 200 steps
    # (`leapfrog_f32_bound`); the 0.02 m before (and its reason, "0.5 m near 7e6 m") was the orbit cases' text
    # lane nfix (2026-12-06): the velocity bound is the same worst case over the 400 kicks (it was a fixed 1e-3)
    bound, bound_v = leapfrog_f32_bound("ballistic", p, r0, v0, t, 0.1)
    propagate_case(fix, "leapfrog_vacuum", "leapfrog", "ballistic", r0, v0, t, p, dt=0.1, floor_r=max(0.02, bound),
                   floor_v=max(1e-3, bound_v),
                   why_fixed=(f"the same method and step rule in float64: only float32 accumulation differs, at most"
                              f" half a spacing per fused update, the velocity's carried to the last time (a"
                              f" constant acceleration rounds the same way at every kick): {max(0.02, bound):.3g} m"
                              f" and {max(1e-3, bound_v):.3g} m/s"))
    return fix


BUILDERS = [gen_quaternion_multiply, gen_quaternion_rotate, gen_quaternion_slerp, gen_quaternion_to_matrix,
            gen_matrix_to_quaternion, gen_quaternion_to_euler, gen_euler_to_quaternion, gen_geodetic2ecef,
            gen_ecef2geodetic] + [("local", k) for k in LOCAL] + [("eci", "eci_to_ecef"), ("eci", "ecef_to_eci")] + [
    gen_earth_rotation_angle, gen_haversine_distance, gen_vincenty_inverse, gen_vincenty_direct, gen_kepler_to_state,
    gen_state_to_kepler, gen_kepler_propagate, gen_propagate_orbits, gen_ballistic_trajectory]


def build(unit):
    if isinstance(unit, tuple):
        kind, name = unit
        return gen_local(name) if kind == "local" else gen_eci(name)
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
