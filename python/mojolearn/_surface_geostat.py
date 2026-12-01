"""THE GEOSTAT LANE'S HOST SURFACE FRAGMENT (lane nf-kriging, 2026-12-01).

Installed as python/mojolearn/_surface_geostat.py (geostat/REGISTRATION.md) and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The geostat family (release family `geostat`): empirical variograms, variogram models and their fit, simple,
ordinary and universal kriging; one host binding `_mojolearn_geostat_host` loaded by the glue itself
(python/mojolearn/_geostat_door.py) and the GPU binding `_mojolearn_geostat` (bindings/build_geostat.sh), which runs
the pair pass and the kriging systems on the device from the same bodies; the host binding exports the same RUN
entry (the host column) so it routes the GPU name on a CPU-only installation.
"""
GPU_BINDINGS = ("_mojolearn_geostat",)
FAMILIES = (
    dict(
        family="geostat",
        binding="_mojolearn_geostat_host",
        routes="_mojolearn_geostat",
        loaded_by="python/mojolearn/_geostat_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-kriging (2026-12-01); RECORD OWED
            "fn-geostat-variogram",
            "fn-geostat-fit",
            "fn-geostat-kriging",
            "fn-geostat-local",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("VariogramModel", "OrdinaryKriging", "UniversalKriging", "SimpleKriging", "OrdinaryKriging3D"),
        display="geostatistics (variograms, variogram fit, simple, ordinary and universal kriging)",
        host_modules=(
            "geostat/items.mojo", "geostat/fit.mojo", "geostat/run.mojo",
            "bindings/geostat_door.mojo", "bindings/_mojolearn_geostat_host.mojo",
            "cholesky/host/chol_oracle.mojo", "x_neighbors/items.mojo",
        ),
        exports=(
            "x_geostat_call",
            "x_geostat_host_numeric_mode", "x_geostat_host_vendor", "x_geostat_host_column",
            "x_geostat_host_sabotage",
            "x_geostat_run", "x_geostat_numeric_mode", "x_geostat_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the geostat family (host cores, every installation; the CPU route beside the GPU binding).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-geostat-variogram": "vario_estimate: isotropic and directional pair sums (Matheron, Cressie-Hawkins), bandwidth, standard_bins",
    "fn-geostat-fit": "VariogramModel.fit: spherical, exponential, Gaussian, Matern, nugget; soft_l1 and linear losses, logistic weights",
    "fn-geostat-kriging": "SimpleKriging, OrdinaryKriging (anisotropy), UniversalKriging (regional linear and specified drift), OrdinaryKriging3D: estimate and variance",
    "fn-geostat-local": "OrdinaryKriging and SimpleKriging with n_closest_points: neighbour selection, per-target systems",
}
PUBLIC_PENDING_LANES = {
    "fn-geostat-variogram": "no reference",
    "fn-geostat-fit": "no reference",
    "fn-geostat-kriging": "no reference",
    "fn-geostat-local": "no reference",
}
