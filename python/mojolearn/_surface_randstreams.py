"""THE RANDOM-STREAMS LANE'S HOST SURFACE FRAGMENT (lane nf-randstreams, 2026-12-01).

Owned by the `randstreams` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The random-streams family (release family `randstreams`): RandomStream (uniform,
normal, exponential, gamma, integers, permutation), Sobol and Halton, one host
binding `_mojolearn_x_randstreams_host` loaded by the glue itself
(python/mojolearn/_randstreams_door.py). The GPU binding `_mojolearn_x_randstreams`
(bindings/build_x_randstreams.sh) runs every draw on the device from the same
bodies; the host binding exports the same RUN entry (the host column) so it routes
the GPU name on a CPU-only installation.
"""
GPU_BINDINGS = ("_mojolearn_x_randstreams",)
FAMILIES = (
    dict(
        family="x_randstreams",
        binding="_mojolearn_x_randstreams_host",
        routes="_mojolearn_x_randstreams",
        loaded_by="python/mojolearn/_randstreams_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-randstreams (2026-12-01); RECORD OWED
            "fn-randstreams-draws",
            "fn-randstreams-qmc",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("RandomStream", "Sobol", "Halton"),
        display="random streams (Philox draws, permutations, Sobol and Halton sequences)",
        host_modules=(
            "randstreams/stream.mojo", "randstreams/fill.mojo", "randstreams/qmc.mojo", "randstreams/run.mojo",
            "core/philox.mojo", "core/philox_neural.mojo",
            "bindings/randstreams_door.mojo",
        ),
        exports=(
            "randstreams_call",
            "x_randstreams_host_numeric_mode", "x_randstreams_host_vendor", "x_randstreams_host_column",
            "x_randstreams_host_sabotage",
            # the RUN entry and read-backs of the GPU binding, the host column behind them
            "randstreams_run", "randstreams_native_api_v1", "x_randstreams_numeric_mode", "x_randstreams_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the random-streams family (host cores, every installation; the CPU route beside the GPU "
                   "binding).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-randstreams-draws": "RandomStream: uniform, normal, exponential, gamma (both arms of the boost), integers, permutation, a slice of a stream",
    "fn-randstreams-qmc": "Sobol and Halton: unscrambled and scrambled, random, random_base2, fast_forward",
}
PUBLIC_PENDING_LANES = {
    "fn-randstreams-draws": "no reference",
    "fn-randstreams-qmc": "no reference",
}
