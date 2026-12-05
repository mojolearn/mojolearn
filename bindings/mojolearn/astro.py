# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes (lane nf-orbit, 2026-12-01): the Python door of the astro family. Each public function is ONE
# native call, `_DOOR(op, args, _CONTEXT)`: the compiled door `x_astro_call` (bindings/astro_door.mojo, in both astro
# bindings) admits the arguments, makes every refusal, selects the image that runs the call (`_mojolearn_x_astro`, or
# its CPU column `_mojolearn_x_astro_host` for device="cpu") and runs its table "mojolearn.astro.v1"
# (astro/plan.mojo) with the GIL released. Python here only forwards the arguments; the operation codes are the
# door's `AS_DOOR_*`.
"""Attitude, coordinate frames, geodesy and orbit propagation.

* Quaternions and rotations follow ``scipy.spatial.transform.Rotation``: quaternions are ``(x, y, z, w)`` (or
  ``(w, x, y, z)`` with ``scalar_first=True``), matrices act on column vectors, Euler sequences are lower case for
  extrinsic and upper case for intrinsic rotations.
* The frame conversions follow ``pymap3d``: the same function names and argument order, angles in degrees unless
  ``deg=False``, on the WGS-84 ellipsoid.
* :func:`haversine_distance` is the great-circle distance on a sphere; :func:`vincenty_inverse` and
  :func:`vincenty_direct` solve the geodesic problems on the WGS-84 ellipsoid by Vincenty's method.
* :func:`propagate_orbits` integrates an ensemble of bodies under two-body gravity, the J2 oblateness term and
  atmospheric drag with RK45 (``scipy.integrate.solve_ivp``'s step control and ``t_eval``), classical RK4, or the
  symplectic leapfrog and Yoshida fourth-order methods; :func:`ballistic_trajectory` does the same for a projectile
  over a flat Earth. :func:`kepler_to_state`, :func:`state_to_kepler` and :func:`kepler_propagate` convert between
  classical orbital elements and state vectors and propagate a two-body orbit in closed form.

Inputs of any numeric dtype are computed in float32 and every result is a new float32 ``mojolearn.Array``. Inputs
are matched item by item: each input gives as many items as the others or exactly one, which is then used for every
item (one origin for many points, one rotation for many vectors). The computation runs on the installation's device,
or on the CPU with ``device='cpu'``. In ``identical`` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD
GPUs.

Examples
--------
>>> import numpy as np, mojolearn
>>> x, y, z = mojolearn.astro.geodetic2ecef(45.0, 7.0, 300.0)
>>> q = mojolearn.astro.euler_to_quaternion("zyx", [90.0, 0.0, 0.0], degrees=True)
>>> r, v = mojolearn.astro.kepler_propagate([7.0e6, 0, 0], [0, 7546.05, 0], np.linspace(0, 5400, 10))
"""
from . import _backend as _astro_backend
from . import _native_family_bridge as _astro_bridge

__all__ = [
    "quaternion_multiply", "quaternion_rotate", "quaternion_slerp", "quaternion_to_matrix", "matrix_to_quaternion",
    "quaternion_to_euler", "euler_to_quaternion",
    "geodetic2ecef", "ecef2geodetic", "ecef2enu", "ecef2ned", "geodetic2enu", "geodetic2ned", "enu2ecef", "ned2ecef",
    "enu2geodetic", "ned2geodetic", "eci_to_ecef", "ecef_to_eci", "earth_rotation_angle",
    "haversine_distance", "vincenty_inverse", "vincenty_direct",
    "kepler_to_state", "state_to_kepler", "kepler_propagate", "propagate_orbits", "ballistic_trajectory",
    "GM_EARTH", "J2_EARTH", "R_EARTH", "OMEGA_EARTH",
]

#: The Earth's gravitational parameter (m^3 / s^2, EGM96 / WGS-84).
GM_EARTH = 3.986004418e14
#: The Earth's second zonal harmonic (EGM96, unnormalised).
J2_EARTH = 1.08262668e-3
#: The WGS-84 equatorial radius (m).
R_EARTH = 6378137.0
#: The Earth's rotation rate (rad / s, WGS-84).
OMEGA_EARTH = 7.292115e-5

# The astro bindings (the GPU image and its CPU identical image), connected once, at this module's import, never on
# a call.
_astro_bridge.connect_bindings("_mojolearn_x_astro")
_CONTEXT = _astro_bridge.shared_context()


def _connect():
    # glue: the door of the default tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_astro"][_astro_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.astro needs the compiled _mojolearn_x_astro binding: " + reason)
        return unavailable
    return record[0].x_astro_call


_DOOR = _connect()

# ---------------------------------------------------------------------------------------------------- attitude


def quaternion_multiply(p, q, *, scalar_first=False, numeric_mode=None, device=None):
    """The Hamilton product ``p q`` of quaternions: the rotation ``q`` followed by ``p`` (SciPy's ``p * q``).

    The product is not normalised.

    Parameters
    ----------
    p, q : array_like, shape (..., 4) or (4,)
        Quaternions. One quaternion is used for every item of the other.
    scalar_first : bool, default False
        Quaternions are ``(w, x, y, z)`` instead of ``(x, y, z, w)``.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape (..., 4).

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.astro.quaternion_multiply([0, 0, 0.7071068, 0.7071068], [0, 0, 0.7071068, 0.7071068])
    """
    return _DOOR(1, (None, p, q, scalar_first, numeric_mode, device), _CONTEXT)


def quaternion_rotate(q, vectors, *, inverse=False, scalar_first=False, numeric_mode=None, device=None):
    """Rotate vectors by quaternions (SciPy ``Rotation.from_quat(q).apply(vectors, inverse)``).

    Each quaternion is normalised first.

    Parameters
    ----------
    q : array_like, shape (..., 4) or (4,)
        Rotations.
    vectors : array_like, shape (..., 3) or (3,)
        Vectors. One rotation is applied to every vector, or one vector rotated by every rotation.
    inverse : bool, default False
        Apply the inverse rotation.
    scalar_first : bool, default False
        Quaternions are ``(w, x, y, z)``.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape (..., 3).

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.astro.quaternion_rotate([0, 0, 0.7071068, 0.7071068], [1.0, 0.0, 0.0])
    """
    return _DOOR(2, (None, q, vectors, inverse, scalar_first, numeric_mode, device), _CONTEXT)


def quaternion_slerp(q0, q1, t, *, scalar_first=False, numeric_mode=None, device=None):
    """Spherical linear interpolation between rotations, along the shorter arc.

    ``t = 0`` gives ``q0`` and ``t = 1`` gives ``q1`` (up to sign). Nearly equal rotations are blended linearly and
    normalised.

    Parameters
    ----------
    q0, q1 : array_like, shape (..., 4) or (4,)
        The end rotations (normalised first).
    t : float or array_like, shape (...)
        The interpolation parameter of each item.
    scalar_first : bool, default False
        Quaternions are ``(w, x, y, z)``.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape (..., 4).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> mojolearn.astro.quaternion_slerp([0, 0, 0, 1], [0, 0, 1, 0], np.linspace(0, 1, 5))
    """
    return _DOOR(3, (None, q0, q1, t, scalar_first, numeric_mode, device), _CONTEXT)


def quaternion_to_matrix(q, *, scalar_first=False, numeric_mode=None, device=None):
    """Rotation matrices of quaternions (SciPy ``Rotation.from_quat(q).as_matrix()``).

    Parameters
    ----------
    q : array_like, shape (..., 4) or (4,)
        Rotations (normalised first).
    scalar_first : bool, default False
        Quaternions are ``(w, x, y, z)``.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape (..., 3, 3).

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.astro.quaternion_to_matrix([0, 0, 0.7071068, 0.7071068])
    """
    return _DOOR(4, (None, q, scalar_first, numeric_mode, device), _CONTEXT)


def matrix_to_quaternion(matrix, *, scalar_first=False, numeric_mode=None, device=None):
    """Quaternions of rotation matrices (SciPy ``Rotation.from_matrix(matrix).as_quat()``).

    Parameters
    ----------
    matrix : array_like, shape (..., 3, 3) or (3, 3)
        Rotation matrices.
    scalar_first : bool, default False
        Return ``(w, x, y, z)``.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape (..., 4), unit quaternions.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> mojolearn.astro.matrix_to_quaternion(np.eye(3))
    """
    return _DOOR(5, (None, matrix, scalar_first, numeric_mode, device), _CONTEXT)


def quaternion_to_euler(q, seq, degrees=False, *, scalar_first=False, numeric_mode=None, device=None):
    """Euler angles of rotations (SciPy ``Rotation.from_quat(q).as_euler(seq, degrees)``).

    In gimbal lock (the middle angle 0 or pi for a symmetric sequence, +-pi/2 for a Tait-Bryan one) the third angle
    is set to zero.

    Parameters
    ----------
    q : array_like, shape (..., 4) or (4,)
        Rotations (normalised first).
    seq : str
        Three axes from 'xyz' (extrinsic) or 'XYZ' (intrinsic), consecutive axes different, e.g. 'zyx' or 'ZXZ'.
    degrees : bool, default False
        Return degrees.
    scalar_first : bool, default False
        Quaternions are ``(w, x, y, z)``.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape (..., 3): the angles in the order of ``seq``; the first and third in [-180, 180] degrees
        (or [-pi, pi]).

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.astro.quaternion_to_euler([0, 0, 0.7071068, 0.7071068], "zyx", degrees=True)
    """
    return _DOOR(6, (None, q, seq, degrees, scalar_first, numeric_mode, device), _CONTEXT)


def euler_to_quaternion(seq, angles, degrees=False, *, scalar_first=False, numeric_mode=None, device=None):
    """Quaternions of Euler-angle rotations (SciPy ``Rotation.from_euler(seq, angles, degrees).as_quat()``).

    Parameters
    ----------
    seq : str
        One to three axes from 'xyz' (extrinsic) or 'XYZ' (intrinsic), consecutive axes different.
    angles : float or array_like
        Shape (..., len(seq)), or (...) for a single axis.
    degrees : bool, default False
        The angles are in degrees.
    scalar_first : bool, default False
        Return ``(w, x, y, z)``.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32, shape (..., 4).

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.astro.euler_to_quaternion("ZYX", [30.0, 10.0, -5.0], degrees=True)
    """
    return _DOOR(7, (None, seq, angles, degrees, scalar_first, numeric_mode, device), _CONTEXT)


# ---------------------------------------------------------------------------------------------------- frames

def geodetic2ecef(lat, lon, alt, ell=None, deg=True, *, numeric_mode=None, device=None):
    """Geodetic coordinates to Earth-centred Earth-fixed (pymap3d ``geodetic2ecef``).

    Parameters
    ----------
    lat, lon : float or array_like
        Geodetic latitude and longitude.
    alt : float or array_like
        Height above the WGS-84 ellipsoid (m).
    ell : None
        Only None (the WGS-84 ellipsoid) is accepted.
    deg : bool, default True
        Latitude and longitude are in degrees.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    x, y, z : mojolearn.Array
        float32 (m).

    Examples
    --------
    >>> import mojolearn
    >>> x, y, z = mojolearn.astro.geodetic2ecef(45.0, 7.0, 300.0)
    """
    return _DOOR(8, (None, lat, lon, alt, ell, deg, numeric_mode, device), _CONTEXT)


def ecef2geodetic(x, y, z, ell=None, deg=True, *, numeric_mode=None, device=None):
    """Earth-centred Earth-fixed to geodetic coordinates (pymap3d ``ecef2geodetic``), by Bowring's method.

    Parameters
    ----------
    x, y, z : float or array_like
        ECEF coordinates (m).
    ell : None
        Only None (the WGS-84 ellipsoid) is accepted.
    deg : bool, default True
        Return degrees.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    lat, lon, alt : mojolearn.Array
        float32: geodetic latitude, longitude and height (m).

    Examples
    --------
    >>> import mojolearn
    >>> lat, lon, alt = mojolearn.astro.ecef2geodetic(4510731.0, 4510731.0, 0.0)
    """
    return _DOOR(9, (None, x, y, z, ell, deg, numeric_mode, device), _CONTEXT)


def ecef2enu(x, y, z, lat0, lon0, h0, ell=None, deg=True, *, numeric_mode=None, device=None):
    """ECEF points to East-North-Up about a local origin (pymap3d ``ecef2enu``).

    Parameters
    ----------
    x, y, z : float or array_like
        ECEF coordinates (m).
    lat0, lon0, h0 : float or array_like
        The local origin: geodetic latitude and longitude, and height above the ellipsoid (m).
    ell : None
        Only None (the WGS-84 ellipsoid) is accepted.
    deg : bool, default True
        Latitudes and longitudes are in degrees.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    e, n, u : mojolearn.Array
        float32 (m).

    Examples
    --------
    >>> import mojolearn
    >>> e, n, u = mojolearn.astro.ecef2enu(4510731.0, 4510731.0, 0.0, 0.0, 45.0, 0.0)
    """
    return _DOOR(10, (None, x, y, z, lat0, lon0, h0, ell, deg, numeric_mode, device), _CONTEXT)


def ecef2ned(x, y, z, lat0, lon0, h0, ell=None, deg=True, *, numeric_mode=None, device=None):
    """ECEF points to North-East-Down about a local origin (pymap3d ``ecef2ned``).

    Parameters are those of :func:`ecef2enu`.

    Returns
    -------
    n, e, d : mojolearn.Array
        float32 (m).

    Examples
    --------
    >>> import mojolearn
    >>> n, e, d = mojolearn.astro.ecef2ned(4510731.0, 4510731.0, 0.0, 0.0, 45.0, 0.0)
    """
    return _DOOR(11, (None, x, y, z, lat0, lon0, h0, ell, deg, numeric_mode, device), _CONTEXT)


def geodetic2enu(lat, lon, h, lat0, lon0, h0, ell=None, deg=True, *, numeric_mode=None, device=None):
    """Geodetic points to East-North-Up about a local origin (pymap3d ``geodetic2enu``).

    Parameters
    ----------
    lat, lon, h : float or array_like
        Geodetic latitude, longitude and height (m) of the points.
    lat0, lon0, h0 : float or array_like
        The local origin.
    ell : None
        Only None (the WGS-84 ellipsoid) is accepted.
    deg : bool, default True
        Latitudes and longitudes are in degrees.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    e, n, u : mojolearn.Array
        float32 (m).

    Examples
    --------
    >>> import mojolearn
    >>> e, n, u = mojolearn.astro.geodetic2enu(45.001, 7.001, 310.0, 45.0, 7.0, 300.0)
    """
    return _DOOR(12, (None, lat, lon, h, lat0, lon0, h0, ell, deg, numeric_mode, device), _CONTEXT)


def geodetic2ned(lat, lon, h, lat0, lon0, h0, ell=None, deg=True, *, numeric_mode=None, device=None):
    """Geodetic points to North-East-Down about a local origin (pymap3d ``geodetic2ned``).

    Parameters are those of :func:`geodetic2enu`.

    Returns
    -------
    n, e, d : mojolearn.Array
        float32 (m).

    Examples
    --------
    >>> import mojolearn
    >>> n, e, d = mojolearn.astro.geodetic2ned(45.001, 7.001, 310.0, 45.0, 7.0, 300.0)
    """
    return _DOOR(13, (None, lat, lon, h, lat0, lon0, h0, ell, deg, numeric_mode, device), _CONTEXT)


def enu2ecef(e1, n1, u1, lat0, lon0, h0, ell=None, deg=True, *, numeric_mode=None, device=None):
    """East-North-Up about a local origin to ECEF (pymap3d ``enu2ecef``).

    Parameters
    ----------
    e1, n1, u1 : float or array_like
        Local East, North and Up (m).
    lat0, lon0, h0 : float or array_like
        The local origin.
    ell : None
        Only None (the WGS-84 ellipsoid) is accepted.
    deg : bool, default True
        Latitudes and longitudes are in degrees.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    x, y, z : mojolearn.Array
        float32 (m).

    Examples
    --------
    >>> import mojolearn
    >>> x, y, z = mojolearn.astro.enu2ecef(100.0, 50.0, 10.0, 45.0, 7.0, 300.0)
    """
    return _DOOR(14, (None, e1, n1, u1, lat0, lon0, h0, ell, deg, numeric_mode, device), _CONTEXT)


def ned2ecef(n, e, d, lat0, lon0, h0, ell=None, deg=True, *, numeric_mode=None, device=None):
    """North-East-Down about a local origin to ECEF (pymap3d ``ned2ecef``).

    Parameters are those of :func:`enu2ecef`, the local point given as North, East and Down (m).

    Returns
    -------
    x, y, z : mojolearn.Array
        float32 (m).

    Examples
    --------
    >>> import mojolearn
    >>> x, y, z = mojolearn.astro.ned2ecef(50.0, 100.0, -10.0, 45.0, 7.0, 300.0)
    """
    return _DOOR(15, (None, n, e, d, lat0, lon0, h0, ell, deg, numeric_mode, device), _CONTEXT)


def enu2geodetic(e, n, u, lat0, lon0, h0, ell=None, deg=True, *, numeric_mode=None, device=None):
    """East-North-Up about a local origin to geodetic coordinates (pymap3d ``enu2geodetic``).

    Parameters are those of :func:`enu2ecef`.

    Returns
    -------
    lat, lon, alt : mojolearn.Array
        float32: geodetic latitude, longitude and height (m).

    Examples
    --------
    >>> import mojolearn
    >>> lat, lon, alt = mojolearn.astro.enu2geodetic(100.0, 50.0, 10.0, 45.0, 7.0, 300.0)
    """
    return _DOOR(16, (None, e, n, u, lat0, lon0, h0, ell, deg, numeric_mode, device), _CONTEXT)


def ned2geodetic(n, e, d, lat0, lon0, h0, ell=None, deg=True, *, numeric_mode=None, device=None):
    """North-East-Down about a local origin to geodetic coordinates (pymap3d ``ned2geodetic``).

    Parameters are those of :func:`ned2ecef`.

    Returns
    -------
    lat, lon, alt : mojolearn.Array
        float32: geodetic latitude, longitude and height (m).

    Examples
    --------
    >>> import mojolearn
    >>> lat, lon, alt = mojolearn.astro.ned2geodetic(50.0, 100.0, -10.0, 45.0, 7.0, 300.0)
    """
    return _DOOR(17, (None, n, e, d, lat0, lon0, h0, ell, deg, numeric_mode, device), _CONTEXT)


def eci_to_ecef(x, y, z, era, *, numeric_mode=None, device=None):
    """Rotate inertial (ECI) positions into the Earth-fixed frame by the Earth's rotation angle.

    ``r_ecef = R3(era) r_eci``: a rotation about the z axis only (no precession, nutation or polar motion), so the
    inertial frame is the one of date whose x axis is the Earth rotation angle's origin. Use
    :func:`earth_rotation_angle` for ``era``.

    Parameters
    ----------
    x, y, z : float or array_like
        Inertial coordinates.
    era : float or array_like
        The rotation angle (rad) of each item.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    x, y, z : mojolearn.Array
        float32 Earth-fixed coordinates.

    Examples
    --------
    >>> import mojolearn
    >>> theta = mojolearn.astro.earth_rotation_angle(2460000.5, 0.25)
    >>> x, y, z = mojolearn.astro.eci_to_ecef(7.0e6, 0.0, 0.0, theta)
    """
    return _DOOR(18, (None, x, y, z, era, numeric_mode, device), _CONTEXT)


def ecef_to_eci(x, y, z, era, *, numeric_mode=None, device=None):
    """The inverse of :func:`eci_to_ecef`: ``r_eci = R3(-era) r_ecef``.

    Parameters
    ----------
    x, y, z : float or array_like
        Earth-fixed coordinates.
    era : float or array_like
        The rotation angle (rad) of each item.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    x, y, z : mojolearn.Array
        float32 inertial coordinates.

    Examples
    --------
    >>> import mojolearn
    >>> x, y, z = mojolearn.astro.ecef_to_eci(7.0e6, 0.0, 0.0, 1.0)
    """
    return _DOOR(19, (None, x, y, z, era, numeric_mode, device), _CONTEXT)


def earth_rotation_angle(jd_day, jd_fraction, *, numeric_mode=None, device=None):
    """The IAU 2000 Earth rotation angle (rad, in [0, 2 pi)) at a UT1 Julian date.

    The date is given in two parts so that float32 keeps the time of day: ``jd_day`` a whole or half-whole Julian day
    number (e.g. 2460000.5 for midnight) and ``jd_fraction`` the fraction of a day after it.

    Parameters
    ----------
    jd_day : float or array_like
        Julian day number, a multiple of 0.5.
    jd_fraction : float or array_like
        Fraction of a day, in [0, 1).
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32 (rad).

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.astro.earth_rotation_angle(2451545.0, 0.0)
    """
    return _DOOR(20, (None, jd_day, jd_fraction, numeric_mode, device), _CONTEXT)


# ---------------------------------------------------------------------------------------------------- geodesy


def haversine_distance(lat1, lon1, lat2, lon2, radius=6371008.8, deg=True, *, numeric_mode=None, device=None):
    """Great-circle distance on a sphere by the haversine formula.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float or array_like
        The two points' latitudes and longitudes.
    radius : float, default 6371008.8
        The sphere's radius (m; the default is the Earth's mean radius).
    deg : bool, default True
        Angles are in degrees.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        float32 distance (in the unit of ``radius``).

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.astro.haversine_distance(51.4778, -0.0014, 40.7128, -74.0060)
    """
    return _DOOR(21, (None, lat1, lon1, lat2, lon2, radius, deg, numeric_mode, device), _CONTEXT)


def vincenty_inverse(lat1, lon1, lat2, lon2, deg=True, tol=1e-7, max_iter=200, *, numeric_mode=None,
                     device=None):
    """Distance and azimuths between two points on the WGS-84 ellipsoid (Vincenty's inverse problem).

    The longitude difference is iterated until it changes by at most ``tol``; a pair that does not converge within
    ``max_iter`` iterations (nearly antipodal points) gives NaN.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float or array_like
        The two points' geodetic latitudes and longitudes.
    deg : bool, default True
        Angles in and out are in degrees.
    tol : float, default 1e-7
        Convergence tolerance on the auxiliary longitude (rad).
    max_iter : int, default 200
        The iteration limit.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    distance, azimuth1, azimuth2 : mojolearn.Array
        float32: the geodesic distance (m), the forward azimuth at the first point and the forward azimuth at the
        second point (clockwise from north).

    Examples
    --------
    >>> import mojolearn
    >>> s, a1, a2 = mojolearn.astro.vincenty_inverse(-37.9510334, 144.4248679, -37.6528211, 143.9264955)
    """
    return _DOOR(22, (None, lat1, lon1, lat2, lon2, deg, tol, max_iter, numeric_mode, device), _CONTEXT)


def vincenty_direct(lat1, lon1, azimuth1, distance, deg=True, tol=1e-7, max_iter=200, *, numeric_mode=None,
                    device=None):
    """The point reached by travelling a distance along a geodesic of the WGS-84 ellipsoid (Vincenty's direct
    problem).

    Parameters
    ----------
    lat1, lon1 : float or array_like
        The start point.
    azimuth1 : float or array_like
        The start azimuth, clockwise from north.
    distance : float or array_like
        The distance along the geodesic (m).
    deg : bool, default True
        Angles in and out are in degrees.
    tol : float, default 1e-7
        Convergence tolerance on the angular distance (rad).
    max_iter : int, default 200
        The iteration limit (NaN when not met).
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    lat2, lon2, azimuth2 : mojolearn.Array
        float32: the end point and the forward azimuth there.

    Examples
    --------
    >>> import mojolearn
    >>> lat2, lon2, az2 = mojolearn.astro.vincenty_direct(-37.9510334, 144.4248679, 306.86816, 54972.271)
    """
    return _DOOR(23, (None, lat1, lon1, azimuth1, distance, deg, tol, max_iter, numeric_mode, device), _CONTEXT)


# ---------------------------------------------------------------------------------------------------- Kepler


def kepler_to_state(a, ecc, inc, raan, argp, nu, mu=GM_EARTH, deg=False, *, numeric_mode=None, device=None):
    """State vectors of classical orbital elements (poliastro ``coe2rv``, with the semi-major axis in place of
    the semi-latus rectum).

    Parameters
    ----------
    a : float or array_like
        Semi-major axis (m).
    ecc : float or array_like
        Eccentricity (elliptic: 0 <= ecc < 1).
    inc, raan, argp, nu : float or array_like
        Inclination, right ascension of the ascending node, argument of periapsis and true anomaly.
    mu : float, default GM_EARTH
        The central body's gravitational parameter (m^3 / s^2).
    deg : bool, default False
        The angles are in degrees.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    r, v : mojolearn.Array
        float32, shape (..., 3): position (m) and velocity (m / s).

    Examples
    --------
    >>> import mojolearn
    >>> r, v = mojolearn.astro.kepler_to_state(7.0e6, 0.01, 51.6, 30.0, 10.0, 0.0, deg=True)
    """
    return _DOOR(24, (None, a, ecc, inc, raan, argp, nu, mu, deg, numeric_mode, device), _CONTEXT)


def state_to_kepler(r, v, mu=GM_EARTH, deg=False, *, numeric_mode=None, device=None):
    """Classical orbital elements of state vectors (poliastro ``rv2coe``, returning the semi-major axis).

    A circular orbit (ecc < 1e-6) has argp = 0 and nu the argument of latitude; an equatorial one (inc < 1e-6) has
    raan = 0 and argp the longitude of periapsis; one both circular and equatorial has nu the true longitude.

    Parameters
    ----------
    r, v : array_like, shape (..., 3) or (3,)
        Position (m) and velocity (m / s).
    mu : float, default GM_EARTH
        The central body's gravitational parameter (m^3 / s^2).
    deg : bool, default False
        Return the angles in degrees.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    a, ecc, inc, raan, argp, nu : mojolearn.Array
        float32: raan and argp in [0, 2 pi), nu in [-pi, pi) (or degrees).

    Examples
    --------
    >>> import mojolearn
    >>> a, ecc, inc, raan, argp, nu = mojolearn.astro.state_to_kepler([7.0e6, 0, 0], [0, 7546.05, 1000.0])
    """
    return _DOOR(25, (None, r, v, mu, deg, numeric_mode, device), _CONTEXT)


def kepler_propagate(r0, v0, t, mu=GM_EARTH, *, newton_iterations=12, numeric_mode=None, device=None):
    """Propagate two-body orbits in closed form: the elements of each initial state, the mean anomaly advanced by
    the mean motion, Kepler's equation by Newton's method, the state at each time.

    Only elliptic orbits are propagated; any other body's rows are NaN.

    Parameters
    ----------
    r0, v0 : array_like, shape (n_bodies, 3) or (3,)
        The initial positions (m) and velocities (m / s).
    t : float or array_like, shape (n_times,)
        Times after the initial state (s), shared by every body.
    mu : float, default GM_EARTH
        The gravitational parameter (m^3 / s^2).
    newton_iterations : int, default 12
        The number of Newton steps of Kepler's equation (a fixed count).
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    r, v : mojolearn.Array
        float32, shape (n_bodies, n_times, 3) (or (n_times, 3) for one body).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> r, v = mojolearn.astro.kepler_propagate([7.0e6, 0, 0], [0, 7546.05, 0], np.linspace(0, 5400, 10))
    """
    return _DOOR(26, (None, r0, v0, t, mu, newton_iterations, numeric_mode, device), _CONTEXT)


# ---------------------------------------------------------------------------------------------------- propagation


def propagate_orbits(r0, v0, t_eval, *, method="RK45", force_model="two_body", t0=0.0, dt=None, rtol=1e-3,
                     atol=1e-6, max_step=float("inf"), first_step=None, max_steps=100000, mu=GM_EARTH, j2=J2_EARTH,
                     r_eq=R_EARTH, ballistic_coefficient=0.0, rho0=1.225, h0=0.0, scale_height=8500.0,
                     omega=OMEGA_EARTH, numeric_mode=None, device=None):
    """Propagate an ensemble of orbits by numerical integration, every body at once.

    Each body starts at ``(r0, v0)`` at time ``t0`` and its state is returned at every time of ``t_eval``. With
    ``method='RK45'`` the integrator is ``scipy.integrate.solve_ivp``'s explicit Runge-Kutta 5(4) with its step-size
    control and dense output at ``t_eval``; ``'RK4'`` is the classical fourth-order method and ``'leapfrog'`` (velocity
    Verlet) and ``'yoshida4'`` the symplectic second- and fourth-order methods, all with a fixed step no larger than
    ``dt``. A body whose integration fails (the step becomes too small, the state is not finite, or ``max_steps`` is
    reached) has its remaining rows NaN.

    Parameters
    ----------
    r0, v0 : array_like, shape (n_bodies, 3) or (3,)
        Initial positions (m) and velocities (m / s) in an inertial frame centred on the Earth.
    t_eval : float or array_like, shape (n_times,)
        Output times (s), non-decreasing, none before ``t0``.
    method : {'RK45', 'RK4', 'leapfrog', 'yoshida4'}, default 'RK45'
        The integrator.
    force_model : {'two_body', 'j2', 'drag', 'j2_drag'}, default 'two_body'
        Point-mass gravity, plus the J2 oblateness term, plus drag in an exponential atmosphere turning with the
        Earth. The symplectic methods take no drag.
    t0 : float, default 0.0
        The time of ``r0`` and ``v0``.
    dt : float, optional
        The largest fixed step of 'RK4', 'leapfrog' and 'yoshida4' (required for them; not used by 'RK45'). Each
        interval between output times is cut into equal steps.
    rtol, atol : float, default 1e-3, 1e-6
        RK45's relative and absolute tolerances.
    max_step : float, default inf
        RK45's largest step.
    first_step : float, optional
        RK45's first step; None chooses it as SciPy does.
    max_steps : int, default 100000
        The most steps of one body.
    mu : float, default GM_EARTH
        The gravitational parameter (m^3 / s^2).
    j2 : float, default J2_EARTH
        The second zonal harmonic.
    r_eq : float, default R_EARTH
        The equatorial radius (m); heights are measured from a sphere of this radius.
    ballistic_coefficient : float, default 0.0
        ``Cd * A / m`` (m^2 / kg).
    rho0, h0, scale_height : float, default 1.225, 0.0, 8500.0
        The exponential atmosphere ``rho0 * exp(-(h - h0) / scale_height)`` (kg / m^3, m, m).
    omega : float, default OMEGA_EARTH
        The atmosphere's rotation rate about z (rad / s).
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    r, v : mojolearn.Array
        float32, shape (n_bodies, n_times, 3) (or (n_times, 3) for one body).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> r0 = np.array([[7.0e6, 0, 0], [7.1e6, 0, 0]])
    >>> v0 = np.array([[0, 7546.05, 0], [0, 7492.7, 100.0]])
    >>> r, v = mojolearn.astro.propagate_orbits(r0, v0, np.linspace(0, 5400, 7), force_model="j2")
    """
    return _DOOR(27, (None, r0, v0, t_eval, method, force_model, t0, dt, rtol, atol, max_step, first_step, max_steps,
                      mu, j2, r_eq, ballistic_coefficient, rho0, h0, scale_height, omega, numeric_mode, device),
                 _CONTEXT)


def ballistic_trajectory(r0, v0, t_eval, *, method="RK45", t0=0.0, dt=None, rtol=1e-3, atol=1e-6,
                         max_step=float("inf"), first_step=None, max_steps=100000, g=9.80665,
                         ballistic_coefficient=0.0, rho0=1.225, h0=0.0, scale_height=8500.0, numeric_mode=None,
                         device=None):
    """Projectile trajectories over a flat Earth with quadratic drag, every projectile at once.

    The z axis points up and z is the height; gravity is ``-g`` along z and the drag acceleration is
    ``-rho(z) * ballistic_coefficient * |v| * v / 2`` with ``rho(z) = rho0 * exp(-(z - h0) / scale_height)``.
    The integrators and the step parameters are those of :func:`propagate_orbits`; the symplectic methods take no
    drag (``ballistic_coefficient=0``).

    Parameters
    ----------
    r0, v0 : array_like, shape (n_bodies, 3) or (3,)
        Initial positions (m) and velocities (m / s).
    t_eval : float or array_like, shape (n_times,)
        Output times (s), non-decreasing, none before ``t0``.
    method : {'RK45', 'RK4', 'leapfrog', 'yoshida4'}, default 'RK45'
        The integrator.
    t0, dt, rtol, atol, max_step, first_step, max_steps
        As in :func:`propagate_orbits`.
    g : float, default 9.80665
        Gravity (m / s^2).
    ballistic_coefficient : float, default 0.0
        ``Cd * A / m`` (m^2 / kg).
    rho0, h0, scale_height : float, default 1.225, 0.0, 8500.0
        The exponential atmosphere.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    r, v : mojolearn.Array
        float32, shape (n_bodies, n_times, 3) (or (n_times, 3) for one body).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> r, v = mojolearn.astro.ballistic_trajectory([0, 0, 0], [100.0, 0, 100.0], np.linspace(0, 20, 21),
    ...                                             ballistic_coefficient=1e-3)
    """
    return _DOOR(28, (None, r0, v0, t_eval, method, t0, dt, rtol, atol, max_step, first_step, max_steps, g,
                      ballistic_coefficient, rho0, h0, scale_height, numeric_mode, device), _CONTEXT)
