"""THE MIXED-MODELS LANE'S HOST SURFACE FRAGMENT (lane nf-mixed, 2026-12-01).

Owned by the `mixedmodels` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The mixed-models family (release family `mixedmodels`, bindings/release_families.json):
generalized estimating equations, linear mixed models (ML, REML) and generalized
linear mixed models (Laplace): the GPU binding `_mojolearn_x_mixedmodels`
(bindings/build_x_mixedmodels.sh; GEE on the device column, GPU-gap round, lane
cov-nf-b, 2026-12-01) and its CPU column `_mojolearn_x_mixedmodels_host`.
"""
GPU_BINDINGS = ("_mojolearn_x_mixedmodels",)
FAMILIES = (
    dict(
        family="x_mixedmodels",
        binding="_mojolearn_x_mixedmodels_host",
        routes="_mojolearn_x_mixedmodels",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-mixed (2026-12-01); RECORD OWED
            "fn-mixed-gee",
            "fn-mixed-lmm",
            "fn-mixed-glmm",
            # lane verify-new-api (c1be72b881, 2026-12-02; declared here by lane tfix3-c): GEE through families /
            # cov_struct and the results' digest_; RECORD OWED
            "fn-mixedmodels-explicit",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("GEE", "MixedLM", "MixedGLM"),
        display="generalized estimating equations and linear / generalized linear mixed models",
        host_modules=(
            "mixedmodels/common.mojo", "mixedmodels/nm.mojo", "mixedmodels/gee.mojo", "mixedmodels/lmm.mojo",
            "mixedmodels/glmm.mojo", "mixedmodels/gee_words.mojo", "mixedmodels/lmm_words.mojo",
            "mixedmodels/glmm_words.mojo", "mixedmodels/reads_words.mojo", "mixedmodels/reads.mojo",
            "mixedmodels/wptr.mojo", "mixedmodels/plan.mojo", "mixedmodels/host/native.mojo", "core/d64_words.mojo",
            "core/soft_f64.mojo", "core/tails64.mojo",
            "bindings/mixedmodels_family_door.mojo", "bindings/mixedmodels_gee_door.mojo",
            "bindings/mixedmodels_lmm_door.mojo", "bindings/mixedmodels_results_door.mojo",
            "bindings/mixedmodels_route_door.mojo",
            "bindings/mixedmodels_unpack.mojo",
        ),
        exports=(
            "x_mixedmodels_call",
            "x_mixedmodels_host_numeric_mode", "x_mixedmodels_host_vendor", "x_mixedmodels_host_column",
            "x_mixedmodels_host_sabotage", "x_mixedmodels_numeric_mode", "x_mixedmodels_vendor",
            "mixedmodels_native_api_v1",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the mixed-models family (host cores, every installation).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-mixed-gee": "GEE: Gaussian, binomial and Poisson; independence, exchangeable and AR(1); robust and naive covariance; offset and exposure; conf_int and predict",
    "fn-mixed-lmm": "MixedLM: random intercept (REML, ML) and random intercept and slope; fixed-effect covariance, cov_re, BLUPs",
    "fn-mixed-glmm": "MixedGLM: binomial and Poisson random intercepts by the Laplace approximation; conditional modes, covariance of the fixed effects",
    "fn-mixedmodels-explicit": "GEE with explicit families.Gaussian and cov_struct.Independence equal to the default fit; digest_ of GEEResults, MixedLMResults and MixedGLMResults",
}
PUBLIC_PENDING_LANES = {
    "fn-mixed-gee": "no reference",
    "fn-mixed-lmm": "no reference",
    "fn-mixed-glmm": "no reference",
    "fn-mixedmodels-explicit": "no reference",
}
