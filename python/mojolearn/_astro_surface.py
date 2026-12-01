# REGISTRATION (lane nf-orbit): the integrator renames this file to python/mojolearn/_surface_astro.py (the lane may
# create only python/mojolearn/_astro_* files; astro/REGISTRATION.md).
"""THE ASTRO LANE'S HOST SURFACE FRAGMENT (lane nf-orbit, 2026-12-01).

Owned by the `astro` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The lane adds the attitude, frame, geodesy and orbit functions of
`mojolearn.astro`: the GPU binding `_mojolearn_x_astro`
(bindings/build_x_astro.sh) and its CPU column `_mojolearn_x_astro_host`.
"""
GPU_BINDINGS = ("_mojolearn_x_astro",)
FAMILIES = (
    dict(
        family="x_astro",
        binding="_mojolearn_x_astro_host",
        routes="_mojolearn_x_astro",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # lane nf-orbit (2026-12-01): RECORD OWED (the next release record)
        training_lanes=("fn-astro-attitude", "fn-astro-frames", "fn-astro-geodesy", "fn-astro-orbits"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("astro.quaternion_multiply", "astro.quaternion_rotate", "astro.quaternion_slerp",
                 "astro.quaternion_to_matrix", "astro.matrix_to_quaternion", "astro.quaternion_to_euler",
                 "astro.euler_to_quaternion", "astro.geodetic2ecef", "astro.ecef2geodetic", "astro.ecef2enu",
                 "astro.ecef2ned", "astro.geodetic2enu", "astro.geodetic2ned", "astro.enu2ecef", "astro.ned2ecef",
                 "astro.enu2geodetic", "astro.ned2geodetic", "astro.eci_to_ecef", "astro.ecef_to_eci",
                 "astro.earth_rotation_angle", "astro.haversine_distance", "astro.vincenty_inverse",
                 "astro.vincenty_direct", "astro.kepler_to_state", "astro.state_to_kepler", "astro.kepler_propagate",
                 "astro.propagate_orbits", "astro.ballistic_trajectory"),
        display="the attitude, frame, geodesy and orbit functions",
        host_modules=("astro/host/host.mojo", "astro/host/native.mojo", "astro/items.mojo", "astro/attitude.mojo",
                      "astro/geodesy.mojo", "astro/orbit.mojo", "astro/math.mojo", "astro/plan.mojo"),
        exports=(
            "x_astro_host_numeric_mode", "x_astro_host_vendor", "x_astro_host_column", "x_astro_host_sabotage",
            "x_astro_numeric_mode", "x_astro_vendor", "astro_native_api_v1", "x_astro_call",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the astro lane's CPU route (attitude, frames, geodesy, Kepler elements and orbit "
                   "propagation).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-astro-attitude": "the quaternion, rotation-matrix and Euler-angle functions",
    "fn-astro-frames": "the geodetic, ECEF, local-frame and Earth-rotation functions",
    "fn-astro-geodesy": "the haversine and Vincenty geodesic functions",
    "fn-astro-orbits": "the Kepler-element functions and the orbit and trajectory propagators",
}
PUBLIC_PENDING_LANES = {"fn-astro-attitude": "no reference", "fn-astro-frames": "no reference",
                        "fn-astro-geodesy": "no reference", "fn-astro-orbits": "no reference"}
