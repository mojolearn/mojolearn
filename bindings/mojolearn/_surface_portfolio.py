# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PORTFOLIO LANE'S HOST SURFACE FRAGMENT (lane nf-portfolio-rsf, 2026-12-01).

REGISTRATION: the integrator renames this file to bindings/mojolearn/_surface_portfolio.py and adds "portfolio" to
host_surface.EXPANSION_LANES (portfolio/REGISTRATION.md); host_surface.py merges it at import. Literal data only: no
imports, no calls but dict(...). The lane adds the portfolio functions of `mojolearn.portfolio` (min_variance,
mean_variance, max_sharpe, risk_parity): the GPU binding `_mojolearn_x_portfolio` (bindings/build_x_portfolio.sh)
and its CPU column `_mojolearn_x_portfolio_host`.
"""
GPU_BINDINGS = ("_mojolearn_x_portfolio",)
FAMILIES = (
    dict(
        family="x_portfolio",
        binding="_mojolearn_x_portfolio_host",
        routes="_mojolearn_x_portfolio",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # lane nf-portfolio-rsf (2026-12-01): RECORD OWED (the next release record)
        training_lanes=("fn-portfolio-qp", "fn-portfolio-risk-parity"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("portfolio.min_variance", "portfolio.mean_variance", "portfolio.max_sharpe",
                 "portfolio.risk_parity"),
        display="the portfolio construction functions",
        host_modules=("portfolio/host/host.mojo", "portfolio/host/native.mojo", "portfolio/qp_form.mojo",
                      "portfolio/rp_body.mojo", "portfolio/stats_body.mojo", "portfolio/words.mojo",
                      "optimize/qp_body.mojo", "optimize/linalg_body.mojo", "optimize/words.mojo"),
        exports=(
            "x_portfolio_host_numeric_mode", "x_portfolio_host_vendor", "x_portfolio_host_column",
            "x_portfolio_host_sabotage", "x_portfolio_numeric_mode", "x_portfolio_vendor", "portfolio_native_api_v1",
            "x_portfolio_call",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the portfolio lane's CPU route (minimum variance, mean-variance, maximum Sharpe, risk parity).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-portfolio-qp": "batched minimum variance, mean-variance and maximum Sharpe portfolios (ADMM)",
    "fn-portfolio-risk-parity": "batched risk parity portfolios by cyclical coordinate descent",
}
PUBLIC_PENDING_LANES = {
    "fn-portfolio-qp": "no reference",
    "fn-portfolio-risk-parity": "no reference",
}
