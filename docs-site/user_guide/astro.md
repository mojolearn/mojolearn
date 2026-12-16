# Astrodynamics and geodesy

The `mojolearn.astro` module converts between coordinate frames, measures distances on the Earth, composes
rotations and propagates orbits. Every function works on arrays: give it a million points and it converts
them in one call. The frame conversions follow `pymap3d`.

| Task | Functions |
|---|---|
| Rotations | `quaternion_multiply`, `quaternion_rotate`, `quaternion_slerp`, `quaternion_to_matrix`, `matrix_to_quaternion`, `quaternion_to_euler`, `euler_to_quaternion` |
| Latitude, longitude and altitude to Earth-centred coordinates and back | `geodetic2ecef`, `ecef2geodetic` |
| Local east-north-up and north-east-down frames | `ecef2enu`, `ecef2ned`, `enu2ecef`, `ned2ecef`, `geodetic2enu`, `geodetic2ned`, `enu2geodetic`, `ned2geodetic` |
| Inertial and Earth-fixed frames | `eci_to_ecef`, `ecef_to_eci`, `earth_rotation_angle` |
| Distances on the Earth | `haversine_distance` (a sphere), `vincenty_inverse`, `vincenty_direct` (the WGS-84 ellipsoid) |
| Orbits | `kepler_to_state`, `state_to_kepler`, `kepler_propagate`, `propagate_orbits`, `ballistic_trajectory` |

The module also holds the constants `GM_EARTH`, `J2_EARTH`, `R_EARTH` and `OMEGA_EARTH`.

## Distance between two places

```python
import numpy as np
from mojolearn import astro

# from (0 N, 0 E) to (0 N, 90 E): a quarter of the equator
d = astro.haversine_distance(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([90.0]))
print(d)   # about 1.0007557e+07 metres
```

Angles are in degrees unless `deg=False`. `haversine_distance` treats the Earth as a sphere of the mean
radius (`radius=` changes it); `vincenty_inverse` gives the distance and the bearings on the ellipsoid.

## Rotations

Quaternions are stored as `(x, y, z, w)`; pass `scalar_first=True` for `(w, x, y, z)`. The identity
rotation leaves any rotation unchanged:

```python
identity = np.array([0.0, 0.0, 0.0, 1.0])
q = np.array([0.0, 0.0, 0.7071067811865476, 0.7071067811865476])   # a quarter turn about z

print(astro.quaternion_multiply(identity, q))   # q again
```

An argument may carry leading axes, for example a `(1000, 4)` array of quaternions, and a single
quaternion broadcasts against it.
