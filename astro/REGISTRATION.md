# astro family: the shared-file edits the integrator makes (lane nf-orbit, 2026-12-01)

The lane created only `astro/`, `bindings/astro_*`, `bindings/lane_tests/astro.json`, `python/mojolearn/astro.py`,
`python/mojolearn/_astro_*`, `python/mojolearn/tests/test_astro_*`, `tools/identity_lanes/astro*.py` and
`docs/families/astro.md`. Everything below is for the integrator, in this order. The pattern family is `image`
(lane image-resample): a module of public functions (`mojolearn.image`), one door, a GPU binding and its host twin.

## 1. Renames (files the lane could only create under its own prefix)

```
git mv bindings/astro_binding_door.mojo       bindings/_mojolearn_x_astro.mojo
git mv bindings/astro_binding_host_door.mojo  bindings/_mojolearn_x_astro_host.mojo
git mv bindings/astro_build.sh                bindings/build_x_astro.sh
git mv bindings/astro_build_host.sh           bindings/build_x_astro_host.sh
git mv python/mojolearn/_astro_surface.py     python/mojolearn/_surface_astro.py
git mv python/mojolearn/_astro_expansion.py   python/mojolearn/_expansion_astro.py
git mv astro/checks/astro_checks_main.mojo    checks/native_tests/astro_check.mojo
```

Then delete the `# REGISTRATION (lane nf-orbit): the integrator renames ...` comment lines at the top of the first
two, of `_surface_astro.py` and `_expansion_astro.py`, the rename sentence in `build_x_astro.sh` / `_host.sh`, and
the "REGISTRATION: the integrator copies ..." sentence of the moved native check. No file imports the old names.

## 2. Generated files

```
the per-binding build (tools/merged_bindings.py entry)          # writes build/entry/entry__mojolearn_x_astro.mojo and
                                                  # build/entry/entry__mojolearn_x_astro_host.mojo
python3 tools/host_routes_table.py --write        # after step 3: _host_routes.py gains _mojolearn_x_astro
python3 tools/release_families.py derive --write  # after step 4 (the four lanes are declared: bindings/lane_tests/astro.json)
python3 tools/docs_facts.py ...                   # SUPPORT_MATRIX.md facts (the x_astro row), as for x_image
```

## 3. `python/mojolearn/host_surface.py` `EXPANSION_LANES`

Append after `"stats"`:

```
                   # lane nf-orbit (2026-12-01): mojolearn.astro (python/mojolearn/_surface_astro.py)
                   "astro",
```

## 4. `bindings/merged_groups.json`, `bindings/development_groups.json`, `bindings/release_families.json`

merged_groups.json, `dirs.fast.groups` and `dirs.identical.groups` (beside `_mojolearn_native_image`):

```
    "_mojolearn_native_astro": [
     "_mojolearn_x_astro"
    ],
```

`dirs.host.groups` (beside `_mojolearn_native_image_host`):

```
    "_mojolearn_native_astro_host": [
     "_mojolearn_x_astro_host"
    ],
```

`darwin_metal1` (the GPU binding builds with `--target-accelerator metal:1`, as `_mojolearn_x_image`): append
`"_mojolearn_x_astro"`.

development_groups.json, `groups.identical`: `"x_astro": ["_mojolearn_x_astro"]`; `groups.host`:
`"x_astro": ["_mojolearn_x_astro_host"]`.

release_families.json, `families`:

```
  "astro": [
   "_mojolearn_x_astro",
   "_mojolearn_x_astro_host"
  ],
```

`python.rules` (after the image rows):

```
   ["astro.py", "astro"],
   ["_astro_*.py", "astro"],
   ["_surface_astro.py", "astro"],
   ["_expansion_astro.py", "astro"],
```

The lanes `fn-astro-attitude`, `fn-astro-frames`, `fn-astro-geodesy`, `fn-astro-orbits` are declared as `astro` in
`bindings/lane_tests/astro.json`; `derive --write` fills `lanes` and `lane_shared`.

Source closure note for `tools/release_reuse.py`: `astro/orbit.mojo` and `astro/math.mojo` import `pkpd/bodies.mojo`
(the pinned helpers) and `pkpd/ode_bodies.mojo` (the Dormand-Prince tableau), so a pkpd edit to those two files
rebuilds the astro family. That is the reuse the brief asked for; if the integrator prefers no cross-family edge,
the tableau and the helpers move to a shared leaf (core/) in one change and both families import it.

## 5. `python/mojolearn/__init__.py`

`_LAZY_NAMES` (after the image entry):

```
    # lane nf-orbit (2026-12-01): attitude, frames, geodesy and orbit propagation (mojolearn.astro)
    "astro": None,
```

`__all__`: append `"astro",` after `"pharmacometrics",`.

## 6. `tools/identity_lanes/coverage_sabotage.tsv` (seven arms; patches under astro/sabotage/)

```
coverage-astro-attitude-euler-gpu	astro/sabotage/attitude_euler_gpu.patch	build_x_astro	gpu	fn-astro-attitude	astro/device.mojo astro_kernel adds 1e-3 rad to every first Euler angle of quaternion_to_euler on the GPU binding only, so part euler of fn-astro-attitude moves on the device side and every other part stays. Lane nf-orbit, 2026-12-01 (RECORD OWED: the lane has no reference yet, so the arm is proven at the release record).
coverage-astro-attitude-matrix-cpu	astro/sabotage/attitude_matrix_cpu.patch	build_x_astro_host	cpu	fn-astro-attitude	astro/host/host.mojo _run_host reads quaternion_to_matrix's quaternions scalar-first on the CPU binding only, so parts matrix and from_matrix of fn-astro-attitude move on the host side. Lane nf-orbit, 2026-12-01 (RECORD OWED).
coverage-astro-frames-bowring	astro/sabotage/frames_bowring.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-frames	astro/geodesy.mojo _GEO_REFINE (Bowring's refinements of ecef2geodetic, one body on both columns) is 1 instead of 2, so part to_geodetic of fn-astro-frames moves on both columns (from_local's geodetic outputs take a residual correction after Bowring since lane astro-precision, 2026-12-03, and need not move). Lane nf-orbit, 2026-12-01 (RECORD OWED).
coverage-astro-geodesy-vincenty-tol-cpu	astro/sabotage/geodesy_vincenty_tol_cpu.patch	build_x_astro_host	cpu	fn-astro-geodesy	astro/host/host.mojo _run_host loosens Vincenty's tolerance 1e4 times on the CPU binding only, so parts inverse and direct of fn-astro-geodesy move on the host side. Lane nf-orbit, 2026-12-01 (RECORD OWED).
coverage-astro-orbits-rk45-rtol-cpu	astro/sabotage/orbits_rk45_rtol_cpu.patch	build_x_astro_host	cpu	fn-astro-orbits	astro/host/host.mojo _run_host doubles RK45's rtol on the CPU binding only, so the accept / reject words and part rk45 of fn-astro-orbits move on the host side. Lane nf-orbit, 2026-12-01 (RECORD OWED).
coverage-astro-orbits-rk4-dt-gpu	astro/sabotage/orbits_rk4_dt_gpu.patch	build_x_astro	gpu	fn-astro-orbits	astro/device.mojo _run_device halves RK4's step on the GPU binding only, so part rk4 of fn-astro-orbits moves on the device side. Lane nf-orbit, 2026-12-01 (RECORD OWED).
coverage-astro-orbits-kepler-velocity	astro/sabotage/orbits_kepler_velocity.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-orbits	astro/orbit.mojo coe_to_rv writes the perifocal velocity's e + cos(nu) as cos(nu) - e (one body on both columns), so parts elements, kepler, rk45, rk4, symplectic of fn-astro-orbits move on both columns. Lane nf-orbit, 2026-12-01 (RECORD OWED).
```

## 7. `tools/identity_lanes/coverage_endpoints_declared.tsv` (one row per public name, the image form)

```
mojolearn.astro.quaternion_multiply.call	fn-astro-attitude	the astro attitude lane calls it on 16 hashed-stream quaternions (lane nf-orbit, 2026-12-01); RECORD OWED
mojolearn.astro.quaternion_rotate.call	fn-astro-attitude	(the same)
mojolearn.astro.quaternion_slerp.call	fn-astro-attitude	(the same)
mojolearn.astro.quaternion_to_matrix.call	fn-astro-attitude	(the same)
mojolearn.astro.matrix_to_quaternion.call	fn-astro-attitude	(the same)
mojolearn.astro.quaternion_to_euler.call	fn-astro-attitude	(the same)
mojolearn.astro.euler_to_quaternion.call	fn-astro-attitude	(the same)
mojolearn.astro.geodetic2ecef.call	fn-astro-frames	the astro frames lane calls it on 16 hashed-stream points (lane nf-orbit, 2026-12-01); RECORD OWED
mojolearn.astro.ecef2geodetic.call	fn-astro-frames	(the same)
mojolearn.astro.ecef2enu.call	fn-astro-frames	(the same)
mojolearn.astro.geodetic2ned.call	fn-astro-frames	(the same)
mojolearn.astro.enu2geodetic.call	fn-astro-frames	(the same)
mojolearn.astro.ned2ecef.call	fn-astro-frames	(the same)
mojolearn.astro.ecef2ned.call	fn-astro-frames	(the same)
mojolearn.astro.geodetic2enu.call	fn-astro-frames	(the same)
mojolearn.astro.enu2ecef.call	fn-astro-frames	(the same)
mojolearn.astro.ned2geodetic.call	fn-astro-frames	(the same)
mojolearn.astro.eci_to_ecef.call	fn-astro-frames	(the same)
mojolearn.astro.ecef_to_eci.call	fn-astro-frames	(the same)
mojolearn.astro.earth_rotation_angle.call	fn-astro-frames	(the same)
mojolearn.astro.haversine_distance.call	fn-astro-geodesy	the astro geodesy lane calls it on 16 hashed-stream pairs (lane nf-orbit, 2026-12-01); RECORD OWED
mojolearn.astro.vincenty_inverse.call	fn-astro-geodesy	(the same)
mojolearn.astro.vincenty_direct.call	fn-astro-geodesy	(the same)
mojolearn.astro.kepler_to_state.call	fn-astro-orbits	the astro orbits lane calls it for four hashed-stream LEO bodies (lane nf-orbit, 2026-12-01); RECORD OWED
mojolearn.astro.state_to_kepler.call	fn-astro-orbits	(the same)
mojolearn.astro.kepler_propagate.call	fn-astro-orbits	(the same)
mojolearn.astro.propagate_orbits.call	fn-astro-orbits	(the same)
mojolearn.astro.ballistic_trajectory.call	fn-astro-orbits	(the same)
```

(Write each "(the same)" out in full in the tsv, as the image rows do.)

## 8. Docs, README

`docs-site/api_exclude.txt`: until the release verification has recorded the four lanes, every public name stays
out of the docs (AGENTS.md part 7, "Omit, never caveat"):

```
# nf-orbit begin: mojolearn.astro (attitude, frames, geodesy, orbit propagation), not yet compiled or recorded
astro	not yet in a release verification (lane nf-orbit)
# nf-orbit end
```

After the record, remove that block and add to `docs-site/tools/gen_api.py` (after the image row):

```
    ("astro", "Attitude, frames, geodesy and orbits",
     "Quaternions, rotation matrices and Euler angles, WGS-84 frame conversions and geodesics, Kepler elements, "
     "and orbit and trajectory propagation for ensembles of bodies.",
     ("mojolearn.astro",), {"astro"}),
```

README family table, a new row after "signals and images":

```
| attitude, geodesy and orbits | quaternions, rotation matrices and Euler angles, WGS-84 frame conversions (geodetic, ECEF, ENU, NED), haversine and Vincenty geodesics, Kepler elements, orbit propagation of ensembles (RK45, RK4, leapfrog, Yoshida) with J2 and drag, ballistic trajectories |
```

## 9. What to build and run (orchestrator)

- `-O0` compile check: `sh bindings/build_x_astro.sh` and `sh bindings/build_x_astro_host.sh` (through the merged
  groups `_mojolearn_native_astro`, `_mojolearn_native_astro_host`), and the native check
  `checks/native_tests/astro_check.mojo` (CPU column, `# native-check: cpu`).
- GitHub build: the two bindings on every target (Linux CPU, sm_80, sm_89, gfx942) and the Apple unit (metal:1).
- Tests: `checks/native_tests/astro_check.mojo` (attitude, geodesy, orbit suites) and
  `python/mojolearn/tests/test_astro_boundary.py`.
- GPU smoke: the four lanes once per side.
- Release only: record the four lanes on every column; the seven sabotage arms.

## Depends on other nf lanes

None. (The propagators use no random stream; a Kalman or particle filter over these dynamics would call
`astro/orbit.mojo` `accel` / `rk4_step` through its own adapter.)

## Coverage round (2026-12-01)

Lane cov-nf-b (2026-12-01): one body-level arm for every operation body of `astro/items.mojo` that had none, or had
only a one-sided arm on a host or device input word (the body is one source compiled into both columns, so a fault
in it must move the lane on BOTH sides). Each patch applies to the tree as left (`git apply --check`). Append to
`tools/identity_lanes/coverage_sabotage.tsv` after the nf-orbit block (until then
`tools/sabotage_patches_apply_check.py` reports these 24 patches as ORPHAN). Not yet measured; RECORD OWED (release
only).

```
coverage-astro-attitude-multiply	astro/sabotage/attitude_multiply.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-attitude	astro/attitude.mojo quat_multiply_item composes q p for p q (one body on both columns): part product moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-attitude-rotate	astro/sabotage/attitude_rotate.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-attitude	astro/attitude.mojo quat_rotate_item stores -z of every rotated vector: part rotate moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-attitude-slerp	astro/sabotage/attitude_slerp.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-attitude	astro/attitude.mojo quat_slerp_item divides the second sine weight by 1.001 sin(theta0) (the sine form): part slerp moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-attitude-to-matrix	astro/sabotage/attitude_to_matrix.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-attitude	astro/attitude.mojo quat_to_matrix_item writes m01 as 2 (xy + zw) for 2 (xy - zw): parts matrix and from_matrix move on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-attitude-from-matrix	astro/sabotage/attitude_from_matrix.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-attitude	astro/attitude.mojo matrix_to_quat_item uses 1.001 + trace for w in the trace branch (the w-dominant rotations of the fixture take it): part from_matrix moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-attitude-to-euler	astro/sabotage/attitude_to_euler.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-attitude	astro/attitude.mojo quat_to_euler_item takes the half difference as atan2(d, 1.001 c): part euler moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-attitude-from-euler	astro/sabotage/attitude_from_euler.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-attitude	astro/attitude.mojo euler_to_quat_item turns the first elementary rotation by 1.001 times its angle: part from_euler (and the gimbal case of euler) moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-frames-to-ecef	astro/sabotage/frames_to_ecef.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-frames	astro/geodesy.mojo geodetic_to_ecef scales the height of z by 1.001: to_ecef and every part built on it move on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-frames-to-local	astro/sabotage/frames_to_local.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-frames	astro/geodesy.mojo ecef_delta_to_enu scales the meridian component of u by 1.001: part to_local moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-frames-from-local	astro/sabotage/frames_from_local.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-frames	astro/geodesy.mojo enu_to_ecef_delta scales the north component of dz by 1.001: part from_local moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-frames-eci-rotate	astro/sabotage/frames_eci_rotate.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-frames	astro/geodesy.mojo eci_rotate_item scales z by 1.001 in both directions: part eci moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-frames-era	astro/sabotage/frames_era.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-frames	astro/geodesy.mojo earth_rotation_angle adds 1e-4 turn: part eci (the angle and both rotations by it) moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-geodesy-haversine	astro/sabotage/geodesy_haversine.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-geodesy	astro/geodesy.mojo haversine uses a diameter of 2.002 radii: part haversine moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-geodesy-vincenty-inverse	astro/sabotage/geodesy_vincenty_inverse.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-geodesy	astro/geodesy.mojo vincenty_inverse scales sin(lambda) of the second azimuth by 1.001: part inverse moves on both sides (the one-sided tolerance arm only faults the host column's input words) (lane cov-nf-b). Not yet measured.
coverage-astro-geodesy-vincenty-direct	astro/sabotage/geodesy_vincenty_direct.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-geodesy	astro/geodesy.mojo vincenty_direct scales sin(alpha) of the final azimuth by 1.001: part direct moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-orbits-state-to-kepler	astro/sabotage/orbits_state_to_kepler.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-orbits	astro/orbit.mojo state_to_kepler_item writes 1.001 a: part elements moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-orbits-kepler-propagate	astro/sabotage/orbits_kepler_propagate.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-orbits	astro/orbit.mojo kepler_propagate_item advances the mean anomaly at 1.001 n: part kepler moves on both sides (every time after t = 0) (lane cov-nf-b). Not yet measured.
coverage-astro-orbits-rk4-body	astro/sabotage/orbits_rk4_body.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-orbits	astro/orbit.mojo rk4_step weights the bracket by h / 6.006: part rk4 moves on both sides (the step arm faults the device column's input only) (lane cov-nf-b). Not yet measured.
coverage-astro-orbits-rk45-body	astro/sabotage/orbits_rk45_body.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-orbits	astro/orbit.mojo rk45_step takes the RMS error over 3 words for 6 (hazard row: the accept test err < 1): the accepted steps and parts rk45 and ballistic move on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-orbits-leapfrog	astro/sabotage/orbits_leapfrog.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-orbits	astro/orbit.mojo leapfrog_step drifts 1.001 h: the leapfrog half of part symplectic moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-orbits-yoshida4	astro/sabotage/orbits_yoshida4.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-orbits	astro/orbit.mojo yoshida4_step's last drift is 1.001 c1 h: the Yoshida half of part symplectic moves on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-orbits-j2	astro/sabotage/orbits_j2.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-orbits	astro/orbit.mojo accel uses 1.25 J2 for 1.5 J2: parts rk45 (j2_drag), rk4 and symplectic (leapfrog, J2) move on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-orbits-drag	astro/sabotage/orbits_drag.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-orbits	astro/orbit.mojo _drag uses -1/4 rho B |v| v: parts rk45 (j2_drag) and ballistic move on both sides (lane cov-nf-b). Not yet measured.
coverage-astro-orbits-ballistic-gravity	astro/sabotage/orbits_ballistic_gravity.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-orbits	astro/orbit.mojo accel's uniform-gravity model uses 1.001 g: part ballistic moves on both sides (lane cov-nf-b). Not yet measured.
```
