# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE OPTIMIZE LANE'S HOST SURFACE FRAGMENT (lane nf-lpqp, 2026-12-01).

REGISTRATION: the integrator renames this file to bindings/mojolearn/_surface_optimize.py and adds "optimize" to
host_surface.EXPANSION_LANES (optimize/REGISTRATION.md); host_surface.py merges it at import. Literal data only: no
imports, no calls but dict(...). The lane adds the quadratic and linear programs of `mojolearn.optimize` (solve_qp,
linprog): the GPU binding `_mojolearn_x_optimize` (bindings/build_x_optimize.sh) and its CPU column
`_mojolearn_x_optimize_host`.
"""
GPU_BINDINGS = ("_mojolearn_x_optimize",)
FAMILIES = (
    dict(
        family="x_optimize",
        binding="_mojolearn_x_optimize_host",
        routes="_mojolearn_x_optimize",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # lane nf-lpqp (2026-12-01): RECORD OWED (the next release record)
        training_lanes=("fn-optimize-qp", "fn-optimize-lp-pdlp", "fn-optimize-lp-simplex", "fn-optimize-minimize",
                        # lane nf-usermodels (registered by nf-leftovers-2): UserObjective; lane nf-leftovers-2: SLSQP
                        "usermodel-optimize", "fn-optimize-minimize-slsqp",
                        # lane verify-new-api (c1be72b881, 2026-12-02; declared here by lane tfix3-c): RECORD OWED
                        "fn-optimize-results-digest"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("optimize.solve_qp", "optimize.linprog", "optimize.minimize", "optimize.UserObjective"),
        display="the quadratic and linear programs and the minimizers",
        host_modules=("optimize/host/host.mojo", "optimize/host/native.mojo", "optimize/simplex_body.mojo",
                      "core/d64_words.mojo", "core/soft_f64.mojo", "optimize/qp_body.mojo", "optimize/lp_body.mojo",
                      "optimize/linalg_body.mojo",
                      "optimize/words.mojo", "optimize/min_body.mojo", "optimize/objective_body.mojo",
                      # lane nf-leftovers-2: SLSQP, and the UserObjective hook's modules (usermodel/REGISTRATION.md)
                      "optimize/slsqp_body.mojo",
                      "usermodel/arith.mojo", "usermodel/words.mojo", "usermodel/eval.mojo", "usermodel/lower.mojo",
                      "optimize/usermodel_objective.mojo", "bindings/usermodel_unpack.mojo",
                      "bindings/optimize_usermodel_door.mojo"),
        exports=(
            "x_optimize_host_numeric_mode", "x_optimize_host_vendor", "x_optimize_host_column",
            "x_optimize_host_sabotage", "x_optimize_numeric_mode", "x_optimize_vendor", "optimize_native_api_v1",
            "x_optimize_call",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the optimize lane's CPU route (OSQP-style QP, PDLP, the simplex method, L-BFGS and Nelder-Mead).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-optimize-qp": "batched dense quadratic programs by ADMM (OSQP's algorithm)",
    "fn-optimize-lp-pdlp": "batched linear programs by PDLP",
    "fn-optimize-lp-simplex": "linear programs by the revised simplex method with Bland's rule (CPU)",
    "fn-optimize-minimize": "L-BFGS and Nelder-Mead over the built-in objectives, batched",
    "usermodel-optimize": "UserObjective through L-BFGS-B (three starts) and Nelder-Mead",
    "fn-optimize-minimize-slsqp": "SLSQP under linear equality and inequality constraints and bounds, batched",
    "fn-optimize-results-digest": "digest_ of OptimizeResult, QPResult and QPInfo, stable across reads and equal to mojolearn.digest",
}
PUBLIC_PENDING_LANES = {
    "fn-optimize-qp": "no reference",
    "fn-optimize-lp-pdlp": "no reference",
    "fn-optimize-lp-simplex": "no reference",
    "fn-optimize-minimize": "no reference",
    "usermodel-optimize": "no reference",
    "fn-optimize-minimize-slsqp": "no reference",
    "fn-optimize-results-digest": "no reference",
}
