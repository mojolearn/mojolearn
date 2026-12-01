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
python3 tools/merged_bindings.py entries          # writes bindings/entry/entry__mojolearn_x_astro.mojo and
                                                  # bindings/entry/entry__mojolearn_x_astro_host.mojo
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
coverage-astro-frames-bowring	astro/sabotage/frames_bowring.patch	build_x_astro,build_x_astro_host	cpu+gpu	fn-astro-frames	astro/geodesy.mojo _GEO_REFINE (Bowring's refinements of ecef2geodetic, one body on both columns) is 1 instead of 2, so parts to_geodetic and from_local of fn-astro-frames move on both columns. Lane nf-orbit, 2026-12-01 (RECORD OWED).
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
