"""THE STATE-SPACE LANE'S HOST SURFACE FRAGMENT (lane nf-kalman, 2026-12-01).

Owned by the `statespace` expansion lane and merged by host_surface.py at import (`EXPANSION_LANES`). Literal data
only: no imports, no calls but dict(...). The lane's GPU binding is `_mojolearn_x_statespace`
(bindings/build_x_statespace.sh) and its host family `x_statespace` (`_mojolearn_x_statespace_host`,
bindings/build_x_statespace_host.sh): `mojolearn.statespace`, every filter, smoother and structural fit on the device
and on the host column from the same bodies (statespace/).
"""
GPU_BINDINGS = ("_mojolearn_x_statespace",)
FAMILIES = (
    dict(
        family="x_statespace",
        binding="_mojolearn_x_statespace_host",
        routes="_mojolearn_x_statespace",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "fn-statespace-kf",
            "fn-statespace-nl",
            "fn-statespace-uc",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "statespace.KalmanFilter", "statespace.ExtendedKalmanFilter", "statespace.UnscentedKalmanFilter",
            "statespace.UnobservedComponents",
        ),
        display="the Kalman filters, smoothers and structural time-series models of mojolearn.statespace",
        host_modules=(
            "statespace/arith.mojo", "statespace/mat.mojo", "statespace/request.mojo", "statespace/kalman.mojo",
            "statespace/nonlinear.mojo", "statespace/structural.mojo", "statespace/host.mojo",
        ),
        exports=(
            "x_statespace_host_numeric_mode", "x_statespace_host_vendor", "x_statespace_host_column",
            "x_statespace_host_sabotage", "x_statespace_call", "x_statespace_run", "statespace_native_api_v1",
            "x_statespace_numeric_mode", "x_statespace_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the CPU route of mojolearn.statespace (every filter on an installed CPU).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-statespace-kf": "KalmanFilter filter, smooth, loglikelihood and filter_information over the three dimension "
                        "buckets, shared and per-filter arrays and a missing step",
    "fn-statespace-nl": "ExtendedKalmanFilter and UnscentedKalmanFilter in the covariance and square-root forms on the "
                        "constant-turn / range-bearing and constant-velocity / position models",
    "fn-statespace-uc": "UnobservedComponents fits (a batch with a local linear trend and a seasonal, one local level "
                        "series with a missing step) and their smoothed states",
}
PUBLIC_PENDING_LANES = {
    "fn-statespace-kf": "no reference",
    "fn-statespace-nl": "no reference",
    "fn-statespace-uc": "no reference",
}
