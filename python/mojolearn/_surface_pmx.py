"""THE PHARMACOMETRICS LANE'S HOST SURFACE FRAGMENT (lane nlme-sim-1, 2026-11-29).

Owned by the `pmx` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
It adds the lane's GPU binding, `_mojolearn_x_pmx` (bindings/build_x_pmx.sh),
and its CPU family `x_pmx` (`_mojolearn_x_pmx_host`, bindings/build_x_pmx_host.sh):
the simulation diagnostics of population models in `mojolearn.pharmacometrics`
(vpc, npde), pmx/
"""
GPU_BINDINGS = ("_mojolearn_x_pmx",)
FAMILIES = (
    dict(
        family="x_pmx",
        binding="_mojolearn_x_pmx_host",
        routes="_mojolearn_x_pmx",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "pmx-vpc",
            "pmx-vpc-pc-blq",
            "pmx-npde",
            "pmx-npde-inverse",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "pharmacometrics.vpc",
            "pharmacometrics.npde",
        ),
        display="the pharmacometric simulation diagnostics (VPC, NPDE)",
        host_modules=(
            "pmx/words.mojo", "pmx/request.mojo", "pmx/host.mojo", "pmx/native_words.mojo", "pmx/native_host.mojo",
            # the diagnostics' entry and door (lane audit-build: they left the linalg door)
            "bindings/pmx_family_door.mojo", "bindings/linalg_ops_pmx_door.mojo",
        ),
        exports=(
            "pmx_native_api_v1",
            "x_pmx_host_numeric_mode", "x_pmx_host_vendor", "x_pmx_host_column", "x_pmx_host_sabotage",
            "x_pmx_numeric_mode", "x_pmx_vendor", "x_pmx_call",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=("Ships: the pharmacometrics lane's CPU route (VPC, NPDE), so mojolearn.pharmacometrics.vpc and "
                    "npde run on a CPU-only installation and on device='cpu' beside a GPU set."),
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "pmx-vpc": "vpc: equal-count bins, two strata, observed and simulated percentiles and their intervals",
    "pmx-vpc-pc-blq": "vpc: explicit bin edges, prediction correction, LLOQ censoring and the BLQ fractions",
    "pmx-npde": "npde: Cholesky decorrelation, pd / pde / npd / npde and the gof tests",
    "pmx-npde-inverse": "npde: inverse square-root decorrelation with LLOQ omission",
    "pmx-nlme-replicates": "NonlinearMixedEffects.simulate with n_replicates: the replicate streams in one launch",
}
# RECORD OWED (the next release record): the lanes are new
PUBLIC_PENDING_LANES = {
    "pmx-vpc": "no reference",
    "pmx-vpc-pc-blq": "no reference",
    "pmx-npde": "no reference",
    "pmx-npde-inverse": "no reference",
    "pmx-nlme-replicates": "no reference",
}
