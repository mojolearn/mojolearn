"""THE PDE LANE'S HOST SURFACE FRAGMENT (lane nf-pde, 2026-12-01). Lands as bindings/mojolearn/_surface_pde.py
(pde/REGISTRATION.md).

Owned by the `pde` expansion lane and merged by host_surface.py at import (`EXPANSION_LANES`). Literal data only:
no imports, no calls but dict(...). The lane's GPU binding is `_mojolearn_x_pde` (bindings/build_x_pde.sh) and
its host family `x_pde` (`_mojolearn_x_pde_host`, bindings/build_x_pde_host.sh): `mojolearn.pde`, every solver
on the device and on the host column from the same bodies (pde/).
"""
GPU_BINDINGS = ("_mojolearn_x_pde",)
FAMILIES = (
    dict(
        family="x_pde",
        binding="_mojolearn_x_pde_host",
        routes="_mojolearn_x_pde",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "fn-pde-heat",
            "fn-pde-transport",
            "fn-pde-shallow-water",
            "fn-pde-spectral",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "pde.heat", "pde.advection", "pde.wave", "pde.shallow_water", "pde.spectral_poisson",
            "pde.spectral_heat", "pde.spectral_burgers",
        ),
        display="the finite-difference, finite-volume and spectral PDE solvers of mojolearn.pde",
        host_modules=(
            "pde/pde_body.mojo", "pde/pde_plan.mojo", "pde/host/pde_host.mojo",
            "x_fft/fft_body.mojo", "x_fft/fft_plan.mojo", "x_fft/host/fft_host.mojo", "x_fft/fft_tables.mojo",
        ),
        exports=(
            "x_pde_host_numeric_mode", "x_pde_host_vendor", "x_pde_host_column", "x_pde_host_sabotage",
            "x_pde_call", "x_pde_run", "pde_native_api_v1", "x_pde_numeric_mode", "x_pde_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the CPU route of mojolearn.pde (every solver on an installed CPU).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-pde-heat": "heat: explicit, Jacobi and conjugate-gradient steps on 1-D, 2-D and 3-D grids with periodic, "
                   "Dirichlet and Neumann boundaries",
    "fn-pde-transport": "advection (upwind, Lax-Wendroff with cross terms) and wave (leapfrog, with and without an "
                        "initial velocity)",
    "fn-pde-shallow-water": "shallow_water: fixed and adaptive steps; periodic, wall and extrap boundaries",
    "fn-pde-spectral": "spectral_poisson, spectral_heat and spectral_burgers on the periodic box",
}
PUBLIC_PENDING_LANES = {
    "fn-pde-heat": "no reference",
    "fn-pde-transport": "no reference",
    "fn-pde-shallow-water": "no reference",
    "fn-pde-spectral": "no reference",
}
