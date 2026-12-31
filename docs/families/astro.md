# The astro family: attitude, frames, geodesy and orbit propagation

Lane nf-orbit, 2026-12-01 (plan group 1 of `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`: "Trajectory and orbit
propagation" and "Coordinate and attitude mathematics"). Public module `mojolearn.astro`; Mojo sources `src/astro/`;
bindings `_mojolearn_x_astro` (GPU) and `_mojolearn_x_astro_host` (CPU column); door `bindings/astro_door.mojo`;
verify lanes `tools/identity_lanes/astro_lanes.py`. Not yet compiled, measured or recorded.
(2026-12-08, lane old-python-core: the bindings, the door and the old verify lanes are deleted with the old Python
package; the family is reached through the C library (`src/capi/`, its schema entries in `src/core/schema/`) and verified by
the core verify, its `identity.*astro*` lanes in `src/core/schema/verify_lanes.d/G7.json`.)

## Methods

| Area | Public functions | Reference whose names and conventions they follow |
|---|---|---|
| attitude | `quaternion_multiply`, `quaternion_rotate`, `quaternion_slerp`, `quaternion_to_matrix`, `matrix_to_quaternion`, `quaternion_to_euler`, `euler_to_quaternion` | `scipy.spatial.transform.Rotation` (`*`, `apply`, `as_matrix`, `from_matrix`, `as_euler`, `from_euler`; scalar-last unless `scalar_first`) |
| frames | `geodetic2ecef`, `ecef2geodetic`, `ecef2enu`, `ecef2ned`, `geodetic2enu`, `geodetic2ned`, `enu2ecef`, `ned2ecef`, `enu2geodetic`, `ned2geodetic` | `pymap3d` (names, argument order, `deg=True`, `ell=None` = WGS-84 only) |
| Earth rotation | `earth_rotation_angle`, `eci_to_ecef`, `ecef_to_eci` | IAU 2000 ERA; a z rotation only (no precession, nutation, polar motion) |
| geodesy | `haversine_distance`, `vincenty_inverse`, `vincenty_direct` | Vincenty (1975) on WGS-84 |
| Kepler | `kepler_to_state`, `state_to_kepler`, `kepler_propagate` | poliastro `coe2rv` / `rv2coe` (semi-major axis in place of p), Vallado's Kepler solver |
| propagation | `propagate_orbits` (RK45, RK4, leapfrog, Yoshida 4; two-body, J2, drag, J2 + drag), `ballistic_trajectory` | `scipy.integrate.solve_ivp` (`t_eval`, `rtol`, `atol`, `max_step`, `first_step` for RK45) |

Everything is float32 (data and arithmetic), every operation is a map over items (a rotation, a point, a pair of
points, a body), and one body per operation (`src/astro/items.mojo`) is compiled into the device kernel
(`src/astro/device.mojo`, one thread per item, one launch per call) and the host column (`src/astro/host/host.mojo`, chunks of
items across the host cores). Every product, quotient and transcendental goes through the pinned helpers
(`src/astro/math.mojo`: `src/core/pinned_scalar.mojo`'s `pk_*` seams and src/checks/numerics.mojo's `identical_sin` / `identical_cos`); the family adds
the one portable `atan`, `atan2` and `asin` the tree lacked (Cephes single precision).

GPU and CPU: every function has both columns. The propagators are the GPU-for-ensembles case of the plan (one thread
per body); the attitude, frame and geodesy maps are small per item but batched the same way.

## A force's constants: one number, or one a body

`mu` (`kepler_to_state`, `state_to_kepler`, `kepler_propagate`, `propagate_orbits`), `j2`, `r_eq`, `ballistic_coefficient`,
`rho0`, `h0`, `scale_height`, `omega` (`propagate_orbits`; the drag's also `ballistic_trajectory`) and `g`
(`ballistic_trajectory`) are arguments of the same kind as the state: a number, or an array with one value for each body. One
body with many constants is as many bodies. A number out of its range is refused in words that name it; a body whose own constant is
out of its range has rows of NaN, as a body without an elliptic orbit has, and spoils no other body's rows. The references answer so:
SciPy's laws give NaN where a `scale` of an array is not above 0, and sgp4's `SatrecArray.sgp4` where a satellite fails.

| | the constants are | what a body reads |
|---|---|---|
| one number each | float words of the call (`F_MU` .. `F_G`, `src/astro/plan.mojo`) | those words, as before; one compare a body |
| an array, or a number on the device | one more slot, uploaded or read where it lies | its own, once a body (`forces_of_body`, `mu_of_body`, `src/astro/orbit.mojo`) |
| either, by RK23, DOP853, Radau, BDF, LSODA | as above | one row of ten words at every evaluation of the force: the call's, or a row of its own that it wrote before its first step (THE FORCE'S ROW, `src/astro/orbit_ivs.mojo`). Which row is one compare a body, so one kernel serves both and a step tests nothing |

### Gradients in them

Each may be a tensor of a session that requires a gradient, a number or one a body, and so may the state and the times
(`src/astro/rules_orbits.mojo`; `kepler_to_state` in `src/astro/rules_astro.mojo`). A constant that the force model does not read
has the gradient 0. The steps, the tolerances and `t0` are numbers.

- Two bodies: in units where a body's distance l and mu are 1 the motion is one and the same, so mu enters through the unit of
  speed sqrt(mu / l) alone, and the derivative is the chain rule through it. A check by hand: on the circle of radius 1 and mu = 1 a
  small dmu moves the body by -(1 - cos t) outwards and 2 (t - sin t) ahead, 4 pi after a whole turn: the period falls by twice dmu.
- J2, drag, uniform gravity: the motion written again by at most 48 Runge-Kutta steps, whose derivative is that of the
  sensitivity equations by the same steps; checked against the function's own answer to 1 percent before any gradient is given.
- The inclination and the node do not depend on mu: exactly 0.

## The pinned decisions (hazard rows)

| Where | Decision | What is pinned |
|---|---|---|
| `quaternion_slerp` | shortest arc, linear blend near equal | negate q1 when the dot product is < 0 (0 keeps it); linear blend when it is > 0.9995 |
| `matrix_to_quaternion` | SciPy's branch among (m00, m11, m22, trace) | the first largest wins (strict `>` in index order, NumPy argmax) |
| `quaternion_to_euler` | gimbal lock | the middle angle within 1e-6 rad of its singular value (`<=`); the third angle is then 0 |
| `quaternion_to_euler` | angle wrap | one add or subtract of 2 pi when strictly outside [-pi, pi] |
| `atan2` (src/astro/math.mojo) | quadrants and axes | Cephes' rule: x == 0 by the sign of y, y == 0 by the sign of x, a signed zero counts as zero |
| `ecef2geodetic` | iteration | a FIXED count of two Bowring refinements, no convergence test |
| `vincenty_inverse` | convergence, coincident and equatorial pairs | stop at the first `|lambda - lambda_prev| <= tol` on float32 words; NaN after `max_iter`; sin(sigma) == 0 gives distance 0; cos^2(alpha) == 0 gives cos(2 sigma_m) = 0 |
| `vincenty_direct` | convergence | stop at the first `|sigma - sigma_prev| <= tol`; NaN after `max_iter` |
| `earth_rotation_angle` | time in float32 | the day count and its fraction in two words, whole revolutions of the day count removed first |
| RK45 | accept / reject, step size | accept when the scaled RMS error (squares folded component 0..5) is `< 1`; the factor through the pinned `pow`; SciPy's safety 0.9 and factors 0.2 / 10; the minimum step 10 spacing(t); failures (too small, non-finite, `max_steps`) fill the body's remaining rows with NaN |
| RK4, leapfrog, Yoshida 4 | step count | each interval between output times cut into ceil(interval / dt) equal steps (pinned quotient and ceil) |
| leapfrog, Yoshida 4 | force | position-only forces; drag is refused by the door |
| `kepler_propagate` | Kepler's equation | a FIXED count of Newton steps (`newton_iterations`, default 12), started at M (e < 0.8) or pi |
| `state_to_kepler` | circular and equatorial orbits | e < 1e-6 circular, |i| < 1e-6 equatorial (poliastro's four cases; its tol is 1e-8 in float64) |

Growth of a one-bit difference (plan): attitude, frames and geodesy stay small (they depend on `sin`, `cos`,
`atan2`, here pinned); RK45's accept / reject can flip, and a long propagation diverges, so the step controller's
words are pinned and every column takes the same steps.

## Random streams

None: every method here is deterministic.

## The comparison to run later (not run here)

Correctness against the field's reference (float64 there, float32 here), at pinned settings:

- attitude: SciPy `Rotation` (1.14+) `from_quat(...).as_matrix()`, `as_euler(seq)` for all 24 sequence forms,
  `from_matrix`, `Slerp`; agreement to ~1e-6 (angles in rad).
- frames: pymap3d 3.x `geodetic2ecef`, `ecef2geodetic` (its You 2000 method), the six local-frame functions, at
  `deg=True`, WGS-84; agreement to ~1 m (float32 resolution of ECEF words).
- geodesy: geographiclib `Geodesic.WGS84.Inverse` / `Direct` (Karney, the reference solution), and pyproj
  `Geod(ellps="WGS84").inv` / `.fwd`; Vincenty agrees with Karney to ~0.1 mm in float64, so the gap is float32's.
- Kepler and propagation: poliastro / hapsira `Orbit.from_classical(...).propagate` (farnocchia) for the closed form;
  `scipy.integrate.solve_ivp(method="RK45", t_eval=..., rtol, atol, max_step, first_step)` with the same right-hand
  side for the RK45 path (same steps expected up to float32); Orekit or GMAT with J2-only and an exponential
  atmosphere for the perturbed models; REBOUND's `leapfrog` and Yoshida-style `whfast` for the symplectic ones (energy
  error over many orbits).
- cost: an ensemble of 10^5 to 10^6 bodies over a day against `solve_ivp` looping over bodies and against a
  vectorised NumPy RK4; pinned rtol, atol, dt and output times.
