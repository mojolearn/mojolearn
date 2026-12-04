# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nf-orbit's IDENTITY LANES (2026-12-01): mojolearn.astro (astro/items.mojo, the one body of every operation,
# run by the device column astro/device.mojo and the host column astro/host/host.mojo through the table
# "mojolearn.astro.v1").
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lanes are device-agnostic; they call the
# functions with no `device=` and the harness's view gives the side, so the same lane runs the host column and the
# device column and the two digests are compared with the reference. The inputs are each lane's own small arrays
# from the hashed stream (`_hw`), not the fixture matrix: LIGHT dedicated fixtures (AGENTS.md "Verification has
# light fixtures"), every code path once at the smallest size that reaches it (16 items for a map, 4 bodies and a
# few minutes of flight for a propagator). Host inputs only (form "scalar": the functions take no device-resident
# array). Reference OWED (recorded once, at the release's one verification).
#
# Loaded by tools/identity_break.py `_load_lane_fragments` in the harness namespace. This fragment's id sorts before
# `functions`, so nothing of functions.py is read at load time: `_functions_resident` and `_functions_d` are read
# when a lane RUNS (every fragment is loaded by then), and the batch proposition is spelled here. Helpers here are
# prefixed `_astro_`.

_ASTRO_BATCH_NA = ("n/a:function (a public function over the whole input it is given; a row subset is another "
                   "call, so there is no row-wise batch proposition)")


def _astro_quats(n, seed):
    """n unnormalised quaternions with no near-zero norm (the functions normalise; the product does not)."""
    q = _hw((n, 4), seed, -1.0, 1.0)
    q[:, 3] = q[:, 3] + np.float32(1.5)
    return np.ascontiguousarray(q)


def _astro_attitude_parts(ml):
    a = ml.astro
    d = _functions_d
    p = _astro_quats(16, "astro-att:p")
    q = _astro_quats(16, "astro-att:q")
    v = _hw((16, 3), "astro-att:v", -2.0, 2.0)
    t = _hw((16,), "astro-att:t", 0.0, 1.0)
    ang = _hw((16, 3), "astro-att:ang", -170.0, 170.0)
    m = np.asarray(a.quaternion_to_matrix(q))
    return dict(
        # the bare product, broadcast (one p for many q) and scalar-first
        product=d(a.quaternion_multiply(p, q), a.quaternion_multiply(p[0], q),
                  a.quaternion_multiply(p, q, scalar_first=True)),
        # rotation, its inverse, one rotation for many vectors
        rotate=d(a.quaternion_rotate(q, v), a.quaternion_rotate(q, v, inverse=True), a.quaternion_rotate(q[3], v)),
        # slerp: the sine form, the shortest-arc flip (q and -p), the linear blend of nearly equal rotations
        slerp=d(a.quaternion_slerp(p, q, t), a.quaternion_slerp(-p, q, t),
                a.quaternion_slerp(q, q + np.float32(1e-4), t)),
        matrix=d(m),
        # SciPy's four branches of from_matrix: the rotations of q cover the trace and each diagonal largest
        from_matrix=d(a.matrix_to_quaternion(m), a.matrix_to_quaternion(m, scalar_first=True)),
        # as_euler: a Tait-Bryan extrinsic sequence, a symmetric intrinsic one in degrees, a gimbal-lock rotation
        euler=d(a.quaternion_to_euler(q, "xyz"), a.quaternion_to_euler(q, "ZXZ", degrees=True),
                a.quaternion_to_euler(a.euler_to_quaternion("zyx", [30.0, 90.0, 10.0], degrees=True), "zyx",
                                      degrees=True)),
        # from_euler: three axes intrinsic in degrees, two extrinsic, one axis
        from_euler=d(a.euler_to_quaternion("ZYX", ang, degrees=True),
                     a.euler_to_quaternion("xz", ang[:, :2] * np.float32(0.01)),
                     a.euler_to_quaternion("y", ang[:, 0] * np.float32(0.01))),
    )


@lane("fn-astro-attitude")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.astro attitude (lane nf-orbit, 2026-12-01): quaternion_multiply, quaternion_rotate,
    quaternion_slerp, quaternion_to_matrix, matrix_to_quaternion, quaternion_to_euler and euler_to_quaternion, each
    code path once on 16 hashed-stream quaternions. Parts: product (broadcast, scalar-first), rotate (inverse,
    broadcast), slerp (sine form, shortest-arc flip, linear blend), matrix, from_matrix (the four branches),
    euler (Tait-Bryan extrinsic, symmetric intrinsic degrees, gimbal lock), from_euler (3, 2 and 1 axes). Arms
    coverage-astro-attitude-euler-gpu (every first Euler angle 1e-3 rad off, device only: euler moves on the device
    side) and coverage-astro-attitude-matrix-cpu (quaternion_to_matrix reads quaternions scalar-first, host only:
    matrix and from_matrix move on the host side). Body arms on both columns (lane cov-nf-b):
    coverage-astro-attitude-{multiply,rotate,slerp,to-matrix,from-matrix,to-euler,from-euler}, one per operation
    body, each moving its part on both sides."""
    return _functions_resident(ml, "astro", lambda put: _astro_attitude_parts(ml), form="scalar")


def _astro_frames_parts(ml):
    a = ml.astro
    d = _functions_d
    lat = _hw((16,), "astro-frm:lat", -89.0, 89.0)
    lon = _hw((16,), "astro-frm:lon", -179.0, 179.0)
    h = _hw((16,), "astro-frm:h", -100.0, 500000.0)
    x, y, z = a.geodetic2ecef(lat, lon, h)
    e = _hw((16,), "astro-frm:e", -5000.0, 5000.0)
    n = _hw((16,), "astro-frm:n", -5000.0, 5000.0)
    u = _hw((16,), "astro-frm:u", -100.0, 3000.0)
    era = a.earth_rotation_angle(2460000.5, _hw((16,), "astro-frm:frac", 0.0, 1.0))
    return dict(
        to_ecef=d(x, y, z, a.geodetic2ecef(np.radians(lat), np.radians(lon), h, deg=False)),
        to_geodetic=d(a.ecef2geodetic(x, y, z)),
        # one origin for many points (broadcast), both input kinds, both output frames
        to_local=d(a.ecef2enu(x, y, z, 45.0, 7.0, 300.0), a.ecef2ned(x, y, z, lat, lon, h),
                   a.geodetic2enu(lat, lon, h, 45.0, 7.0, 300.0),
                   a.geodetic2ned(lat, lon, h, lat, lon * np.float32(0.5), 0.0)),
        from_local=d(a.enu2geodetic(e, n, u, 45.0, 7.0, 300.0), a.ned2ecef(n, e, -u, lat, lon, h),
                     a.enu2ecef(e, n, u, lat, lon, h), a.ned2geodetic(n, e, -u, 45.0, 7.0, 300.0)),
        eci=d(era, a.eci_to_ecef(x, y, z, era), a.ecef_to_eci(x, y, z, era)),
    )


@lane("fn-astro-frames")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.astro frames (lane nf-orbit, 2026-12-01): geodetic2ecef, ecef2geodetic (Bowring), the local
    frames (all eight, one origin broadcast to every point or one origin per point), earth_rotation_angle,
    eci_to_ecef and ecef_to_eci on 16 hashed-stream points from below the ellipsoid to 500 km up. Arm
    coverage-astro-frames-bowring (one Bowring refinement instead of two, both columns: to_geodetic moves; the
    geodetic outputs of from_local are corrected after Bowring and need not). Body arms on both columns (lane cov-nf-b):
    coverage-astro-frames-{to-ecef,to-local,from-local,eci-rotate,era}."""
    return _functions_resident(ml, "astro", lambda put: _astro_frames_parts(ml), form="scalar")


def _astro_geodesy_parts(ml):
    a = ml.astro
    d = _functions_d
    lat1 = _hw((16,), "astro-geo:lat1", -80.0, 80.0)
    lon1 = _hw((16,), "astro-geo:lon1", -179.0, 179.0)
    lat2 = _hw((16,), "astro-geo:lat2", -80.0, 80.0)
    lon2 = _hw((16,), "astro-geo:lon2", -179.0, 179.0)
    az = _hw((16,), "astro-geo:az", 0.0, 360.0)
    s = _hw((16,), "astro-geo:s", 1000.0, 5.0e6)
    # one coincident pair and one on the equator line (the special cases of the inverse problem)
    lat2[0], lon2[0] = lat1[0], lon1[0]
    lat1[1], lat2[1] = np.float32(0.0), np.float32(0.0)
    return dict(
        haversine=d(a.haversine_distance(lat1, lon1, lat2, lon2), a.haversine_distance(lat1, lon1, 0.0, 0.0,
                                                                                        radius=1.0)),
        inverse=d(a.vincenty_inverse(lat1, lon1, lat2, lon2)),
        direct=d(a.vincenty_direct(lat1, lon1, az, s), a.vincenty_direct(np.radians(lat1), np.radians(lon1),
                                                                         np.radians(az), s, deg=False)),
    )


@lane("fn-astro-geodesy")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.astro geodesy (lane nf-orbit, 2026-12-01): haversine_distance, vincenty_inverse (with a coincident
    pair and an equatorial pair) and vincenty_direct on 16 hashed-stream pairs. Arm
    coverage-astro-geodesy-vincenty-tol-cpu (Vincenty's tolerance 1e4 times looser on the host only: inverse and
    direct move on the host side). Body arms on both columns (lane cov-nf-b):
    coverage-astro-geodesy-{haversine,vincenty-inverse,vincenty-direct}."""
    return _functions_resident(ml, "astro", lambda put: _astro_geodesy_parts(ml), form="scalar")


def _astro_orbits_parts(ml):
    a = ml.astro
    d = _functions_d
    # four LEO bodies: a near 7000 km, small eccentricities, every inclination
    el = _hw((4, 6), "astro-orb:el", 0.0, 1.0)
    sma = np.float32(6.9e6) + el[:, 0] * np.float32(4.0e5)
    ecc = el[:, 1] * np.float32(0.05)
    inc = el[:, 2] * np.float32(3.0)
    raan = el[:, 3] * np.float32(6.0)
    argp = el[:, 4] * np.float32(6.0)
    nu = el[:, 5] * np.float32(6.0) - np.float32(3.0)
    r0, v0 = a.kepler_to_state(sma, ecc, inc, raan, argp, nu)
    t = np.array([0.0, 60.0, 240.0, 600.0], np.float32)
    dense = dict(rho0=2.0e-11, h0=3.0e5, scale_height=5.0e4, ballistic_coefficient=0.02)
    return dict(
        elements=d(r0, v0, a.state_to_kepler(r0, v0), a.state_to_kepler(r0, v0, deg=True),
                   a.kepler_to_state(7.0e6, 0.0, 0.0, 0.0, 0.0, 30.0, deg=True)),
        kepler=d(a.kepler_propagate(r0, v0, t)),
        rk45=d(a.propagate_orbits(r0, v0, t), a.propagate_orbits(r0, v0, t, force_model="j2_drag", rtol=1e-5,
                                                                 **dense)),
        rk4=d(a.propagate_orbits(r0, v0, t, method="RK4", dt=20.0, force_model="j2")),
        symplectic=d(a.propagate_orbits(r0, v0, t, method="leapfrog", dt=10.0, force_model="j2"),
                     a.propagate_orbits(r0, v0, t, method="yoshida4", dt=30.0)),
        ballistic=d(a.ballistic_trajectory(np.zeros(3, np.float32), [120.0, 10.0, 150.0],
                                           np.linspace(0.0, 20.0, 5, dtype=np.float32), ballistic_coefficient=2e-3)),
    )


@lane("fn-astro-orbits")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.astro orbits (lane nf-orbit, 2026-12-01): kepler_to_state, state_to_kepler, kepler_propagate,
    propagate_orbits (RK45 two-body and J2 with drag, RK4 J2, leapfrog J2, Yoshida 4 two-body) and
    ballistic_trajectory (RK45 with drag) for four hashed-stream LEO bodies over ten minutes. Arms
    coverage-astro-orbits-rk45-rtol-cpu (RK45 at twice the relative tolerance, host only: rk45 moves on the host
    side), coverage-astro-orbits-rk4-dt-gpu (RK4 at half the step, device only: rk4 moves on the device side) and
    coverage-astro-orbits-kepler-velocity (the perifocal velocity's e + cos(nu) written cos(nu) - e, both columns:
    elements, kepler and every part that starts from kepler_to_state move). Body arms on both columns (lane
    cov-nf-b): coverage-astro-orbits-{state-to-kepler,kepler-propagate,rk4-body,rk45-body,leapfrog,yoshida4,j2,drag,
    ballistic-gravity}."""
    return _functions_resident(ml, "astro", lambda put: _astro_orbits_parts(ml), form="scalar")


_batch_decl(_ASTRO_BATCH_NA, "fn-astro-attitude", "fn-astro-frames", "fn-astro-geodesy", "fn-astro-orbits")
