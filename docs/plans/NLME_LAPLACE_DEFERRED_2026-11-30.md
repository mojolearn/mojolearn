# NLME Laplace, deferred (2026-11-30)

Andrew, 2026-11-30: "lets maybe comment out laplace for now... and put it in our notes plan... anything that depends
on laplace should also be commented out and saved for later." This is a deferral, not a deletion: the code stays in
the tree, behind one build define, and nothing is tombstoned.

## What was left out

`NonlinearMixedEffects(method='laplace')` (NONMEM `METHOD=COND LAPLACIAN INTERACTION`) and what exists only for it,
on every column together (Apple, NVIDIA, AMD and the CPU column), so the surface and the bits stay the same everywhere.
FO, FOCE, FOCEI and SAEM stay, at every width.

- The define: `-D MOJOLEARN_NLME_LAPLACE`, default off, read once in `nlme/layout.mojo` as
  `NLME_LAPLACE_BUILT` (with the one refusal text `NLME_LAPLACE_REFUSAL`). It reaches every unit through
  `MOJOLEARN_BUILD_DEFINES` or `MOJOLEARN_EXTRA_DEFINES` (`bindings/build_defines.sh`, the build scripts' compile line).
- Off, nothing Laplace is instantiated: the routes and columns (`nlme/route_device.mojo`, `route_host.mojo`,
  `route_cpu.mojo`, `device_column.mojo`, `host_column.mojo`, `unit_base_host.mojo`, `unit_k3l_*.mojo`,
  `unit_kxl_*.mojo`) take the Laplace branch only under `comptime if NLME_LAPLACE_BUILT`; the backends'
  `evaluate` (`nlme/host_backend.mojo`, `nlme/device_backend.mojo`) never instantiate the Laplace objective or
  enqueue `nlme_objective_laplace_kernel`; `nlme/subject.mojo` `nlme_subject_objective` asserts at compile time that
  its `LAPLACE=True` variant is instantiated only with the define, so a missed caller is a compile error.
- Off, the public entries refuse by name, in Mojo: `method='laplace'` in the door's admission
  (`bindings/nlme_native_door.mojo` `_parse`, before any record is read: "method='laplace' is not available in this
  release; use 'focei'"), and `LAPLACIAN` in a control stream (`nlme/nmtran.mojo`, the `$ESTIMATION` reader, so
  `read_nmtran` and `NonlinearMixedEffects.from_nmtran` refuse it). predict and simulate have no Laplace path (they run
  the plain instantiation), and no fitted Laplace model can exist to reload.
- The two Laplace-only units are in no list: `_mojolearn_nlme_three_laplace`, `_mojolearn_nlme_ext_laplace` and their
  `_host` twins (sources kept: `bindings/_mojolearn_nlme_{three,ext}_laplace{,_host}.mojo`, their entries and
  `bindings/build_nlme_{three,ext}_laplace{,_host}.sh`).
- The native checks keep their Laplace bodies behind the same define (`checks/native_tests/nlme_check.mojo`,
  `nlme_device_check.mojo`, `nlme_gaps2_check.mojo`, `jet_return_device_check.mojo`, `nmtran_check.mojo`); off they
  print a skip line, and nmtran_check checks the LAPLACIAN refusal.
- Verify: the `nlme` lane's three Laplace fits run FOCEI (`nlme_rform_`, was `nlme_laplace_`), FOCE
  (`nlme_three_oral_`) and FOCEI (`nlme_combined1_`), and one more part hashes the refusal (`nlme_laplace_refused`);
  `LANE_REVISIONS["nlme"]` moved. The e2e comparison cases `theo-laplace`, `nlme-fm1-laplace`, `nlme-fm2-laplace` and
  `tools/ops/nlme_side_diff.py`'s `laplace` method are out. Public docs say nothing of Laplace.

## Restore

1. Build with `MOJOLEARN_BUILD_DEFINES` carrying `MOJOLEARN_NLME_LAPLACE` on every leg (Linux sm_80 / sm_89 / gfx942,
   CPU, macOS); the tree then compiles as it did before the deferral.
2. Revert the list half of lane `laplace-defer-1` (branch `lane/laplace-defer-1`, the commit "the two Laplace units
   leave every build, pack, smoke, loader and route list"): it puts the units back into
   `bindings/development_groups.json`, `merged_groups.json`, `release_families.json`, `packaging/linux/build_sets.sh`,
   `pack_wheel.py`, `smoke.py`, `packaging/macos/build_release_wheel.sh`, `smoke.py`, `python/mojolearn/_backend.py`,
   `_pmx_estimator.py` (`_GPU_UNITS`, `_HOST_UNITS`), the two `host_surface.py` families (`nlme_three_laplace`,
   `nlme_ext_laplace`), `tools/release_linux_smoke.py`, `tools/verify_linux_surface_qualification.py`,
   `tools/identity_lanes/coverage_*.tsv`, the verify lane's three Laplace fits, the docs and the e2e cases. Then
   regenerate `python3 tools/host_routes_table.py --write` and `python3 tools/docs_facts.py --write`, and move
   `LANE_REVISIONS["nlme"]` again.
3. When the define becomes the default, remove it and its `comptime if` gates (AGENTS.md "remove what a change made
   unnecessary").

## Measured facts (laptop Apple GPU, metal 32023.883; lane nlme-fable-1)

- The Laplace kernels (third-order jets) are 20 to 54 MB of metallib each: the Laplace objective at width MK 8.5 MB,
  MK3 38.2 MB, MKX 54.4 MB (the MKX FOCEI kernel, for scale, 18.2 MB). A Metal unit is its embedded metallibs: the
  base unit `_mojolearn_native_nlme_m1.so` of main 504480fa9d is 58.2 MB, 55.6 MB of it 26 metallibs, one per kernel.
- Unit sizes at 504480fa9d: nlme 58,219,760 B; three_laplace 45,494,800 B; ext 41,916,208 B; ext_laplace
  62,551,008 B. The NLME Metal units put the Apple wheel at 255.5 MiB, over PyPI's 250 MiB.
- Apple's driver compiles a kernel at first use, about 3.5 to 4 s per MB of straight-line metallib (objective MK3
  FOCEI 14.4 MB: 56 s). The width-MK Laplace kernel (8.5 MB) did not finish in 900 s; the MK3 trace kernel (25.9 MB,
  then 16.4 MB after restructuring) did not compile in 400 s and killed Apple's compiler service after 232 s; at the
  wider widths the compiler service crashes.
- At MK a three-kernel split (value part 2.7 MB 10 s, trace part 5.0 MB 11 s, gradient words 0.03 MB 0.1 s) compiled;
  MK3 and MKX did not reach a working form.

Evidence: `~/mojolearn-evidence/briefs-20261130/nlme-fable-1.md`, `nlme-fable-1-RESULT.md`,
`~/mojolearn-evidence/nlme-fable-1/`.

## Open work

- Apple: Laplace kernels of about 1 MB or less each, so the first-use compile finishes and the wheel shrinks. The work
  in progress is branch `lane/nlme-fable-1` (the two-kernel and three-kernel splits, the words forms). Below one dosing
  pass per kernel the measurements point to a redesign of `nlme/pk.mojo` and `pkpd/engine.mojo` (a launch per record
  or a per-record state machine in device buffers) for every column.

## Condition to bring it back

All three, on the same build:
- the first Laplace fit on the Apple GPU starts and finishes in under 60 s at each of the three widths (MK, MK3, MKX);
- the bits are equal on every column (Apple, NVIDIA, AMD, CPU) in the release's one verification;
- the Apple wheel is under 250 MiB.

## Open option for Andrew

Ship Laplace as a separate optional add-on wheel, like the vendor plugin wheels, so its units never sit in the core
wheel's size. The core wheel would keep the refusal unless the add-on is installed. Not decided.
