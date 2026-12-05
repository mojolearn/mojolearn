"""THE CONFORMAL LANE'S HOST SURFACE FRAGMENT (lane nf-conformal, 2026-12-01).

THE INTEGRATOR RENAMES THIS FILE to bindings/mojolearn/_surface_conformal.py (conformal/REGISTRATION.md): the lane could
create files only under its own names. Owned by the `conformal` expansion lane and merged by host_surface.py at
import (`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The conformal family (release family `conformal`, bindings/release_families.json): split conformal regression and
classification, cross-conformal regression, conformalized quantile regression, adaptive conformal inference, the
metrics and MAPIE's estimator wrappers, one host binding `_mojolearn_x_conformal_host` loaded by the glue itself
(bindings/mojolearn/_conformal_door.py). The GPU binding `_mojolearn_x_conformal` (bindings/build_x_conformal.sh)
runs every conformal step on the device from the same bodies (lane cov-nf-c-gpu-conformal, 2026-12-01); the host
binding exports the same RUN entry (the host column) so it routes the GPU name on a CPU-only installation.
"""
GPU_BINDINGS = ("_mojolearn_x_conformal",)
FAMILIES = (
    dict(
        family="x_conformal",
        binding="_mojolearn_x_conformal_host",
        routes="_mojolearn_x_conformal",
        loaded_by="bindings/mojolearn/_conformal_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-conformal (2026-12-01); RECORD OWED
            "fn-conformal-split-regression",
            "fn-conformal-split-classification",
            "fn-conformal-cross",
            "fn-conformal-cqr",
            "fn-conformal-aci",
            "fn-conformal-split-estimators",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("SplitConformalRegressor", "SplitConformalClassifier", "CrossConformalRegressor",
                 "ConformalizedQuantileRegressor"),
        display="conformal prediction (split, cross / jackknife+, conformalized quantile regression, adaptive)",
        host_modules=(
            "conformal/common.mojo", "conformal/split.mojo", "conformal/classify.mojo", "conformal/metrics.mojo",
            "conformal/cross.mojo", "conformal/cqr.mojo", "conformal/aci.mojo", "conformal/words.mojo",
            "conformal/request.mojo", "conformal/run.mojo",
            "bindings/conformal_family_door.mojo", "bindings/conformal_column_door.mojo", "bindings/conformal_array_door.mojo",
            "bindings/conformal_estimator_door.mojo", "bindings/conformal_unpack.mojo",
        ),
        exports=(
            "x_conformal_call",
            "x_conformal_host_numeric_mode", "x_conformal_host_vendor", "x_conformal_host_column",
            "x_conformal_host_sabotage",
            # the RUN entry and read-backs of the GPU binding, the host column behind them
            # x_conformal_run: deleted (lane typed-core-L8 wave 5; the GPU image's typed table
            # x_conformal_native_api_v1, which this host binding does not export)
            "x_conformal_numeric_mode", "x_conformal_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the conformal family (host cores, every installation; the host column beside the GPU "
                   "binding).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-conformal-split-regression": "split_conformal_interval (absolute and residual_normalized scores, several levels, clipped and infinite ends), regression coverage and mean width",
    "fn-conformal-split-classification": "split_conformal_set (LAC, APS with True / False / randomized last label, RAPS with given and estimated k_reg), classification coverage and mean set size",
    "fn-conformal-cross": "conformal_folds (shuffled K-fold, leave-one-out) and cross_conformal_interval (CV+, minmax, base)",
    "fn-conformal-cqr": "conformalized_quantile_interval (symmetric and per-tail corrections, infinite ends)",
    "fn-conformal-aci": "adaptive_conformal_interval (every earlier step, a window, a fixed level, a level driven past 1)",
    "fn-conformal-split-estimators": "SplitConformalRegressor, SplitConformalClassifier, CrossConformalRegressor and ConformalizedQuantileRegressor over the native estimator entry",
}
PUBLIC_PENDING_LANES = {
    "fn-conformal-split-regression": "no reference",
    "fn-conformal-split-classification": "no reference",
    "fn-conformal-cross": "no reference",
    "fn-conformal-cqr": "no reference",
    "fn-conformal-aci": "no reference",
    "fn-conformal-split-estimators": "no reference",
}
