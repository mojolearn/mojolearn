# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RANDOM SURVIVAL FOREST'S HOST SURFACE FRAGMENT (lane nf-portfolio-rsf, 2026-12-01).

REGISTRATION: the integrator renames this file to bindings/mojolearn/_surface_survx_rsf.py and adds "survx_rsf" to
host_surface.EXPANSION_LANES (survx/REGISTRATION_RSF.md); host_surface.py merges it at import. Literal data only.
The lane adds `mojolearn.survx.RandomSurvivalForest`: the GPU binding `_mojolearn_x_survx_rsf`
(bindings/build_x_survx_rsf.sh) and its CPU column `_mojolearn_x_survx_rsf_host`.
"""
GPU_BINDINGS = ("_mojolearn_x_survx_rsf",)
FAMILIES = (
    dict(
        family="x_survx_rsf",
        binding="_mojolearn_x_survx_rsf_host",
        routes="_mojolearn_x_survx_rsf",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # lane nf-portfolio-rsf (2026-12-01): RECORD OWED (the next release record)
        training_lanes=("fn-survx-rsf",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("survx.RandomSurvivalForest",),
        display="the random survival forest",
        host_modules=("survx/rsf_host.mojo", "survx/rsf_host_native.mojo", "survx/rsf_body.mojo",
                      "survx/rsf_grid.mojo", "survx/rsf_words.mojo", "ensemble/host/rf_oracle.mojo"),
        exports=(
            "x_survx_rsf_host_numeric_mode", "x_survx_rsf_host_vendor", "x_survx_rsf_host_column",
            "x_survx_rsf_host_sabotage", "x_survx_rsf_numeric_mode", "x_survx_rsf_vendor",
            "survx_rsf_native_api_v1", "x_survx_rsf_call",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the random survival forest's CPU route (the host forest builder with the log-rank rule).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-survx-rsf": "random survival forests (log-rank splits, Nelson-Aalen and Kaplan-Meier leaves)",
}
PUBLIC_PENDING_LANES = {
    "fn-survx-rsf": "no reference",
}
