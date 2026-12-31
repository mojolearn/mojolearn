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

## Orbits

`propagate_orbits` follows many bodies at once, and each constant of the force (`mu`, `j2`, `r_eq` and the numbers of the drag) is
one number for all of them or an array with one value for each body:

```python
r0 = np.array([1.0, 0.0, 0.0])
v0 = np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])

# two circles of radius 1, about centres of gravitational parameter 1 and 4, after pi / 2
r, v = astro.propagate_orbits(r0, v0, np.array([np.pi / 2]), mu=np.array([1.0, 4.0]), rtol=1e-6)
print(r)   # about (0, 1, 0) and (-1, 0, 0)
```

One number out of its range (a `mu` that is not above 0) raises `ValueError`. In an array, the body it belongs to has rows of NaN
and the other bodies are answered.

In a recording session those constants may be tensors that require a gradient, as the starting state and the times may, so a mass
or a drag coefficient can be fitted to observed positions:

```python
from mojolearn import ops

with ops.Session(record=True) as s:
    r0 = s.tensor(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    v0 = s.tensor(np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    t = s.tensor(np.array([np.pi / 2], dtype=np.float32))
    mu = s.tensor(np.array([1.0], dtype=np.float32), requires_grad=True)
    r, v = s.astro.kepler_propagate(r0, v0, t, mu=mu)
    s.backward(s.sum(r))
    print(s.grad(mu))   # about 1 - pi
```
