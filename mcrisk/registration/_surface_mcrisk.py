"""THE MCRISK LANE'S HOST SURFACE FRAGMENT (lane nf-montecarlo, 2026-12-01).

TEMPLATE: the integrator moves this file to python/mojolearn/_surface_mcrisk.py (mcrisk/REGISTRATION.md) and adds
"mcrisk" to host_surface.EXPANSION_LANES. Owned by the `mcrisk` expansion lane and merged by host_surface.py at
import. Literal data only: no imports, no calls but dict(...).
The Monte Carlo pricing and risk family (release family `mcrisk`): closed-form Black-Scholes prices, Greeks and
implied volatility, SDE path simulation, Monte Carlo option pricing (European, Asian, barrier, American by
least-squares Monte Carlo), value at risk and expected shortfall, stress scenarios and copulas. The GPU binding
`_mojolearn_mcrisk` (bindings/build_mcrisk.sh) and its CPU column `_mojolearn_mcrisk_host`
(bindings/build_mcrisk_host.sh), which also carries the family's entry `x_mcrisk_call`.
"""
GPU_BINDINGS = ("_mojolearn_mcrisk",)
FAMILIES = (
    dict(
        family="mcrisk",
        binding="_mojolearn_mcrisk_host",
        routes="_mojolearn_mcrisk",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # lane nf-montecarlo (2026-12-01): RECORD OWED (the next release record)
        training_lanes=(
            "fn-mcrisk-bs",
            "fn-mcrisk-iv",
            "fn-mcrisk-sde",
            "fn-mcrisk-price",
            "fn-mcrisk-american",
            "fn-mcrisk-var",
            "fn-mcrisk-mcvar",
            "fn-mcrisk-copula",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "mcrisk.black_scholes", "mcrisk.black_scholes_merton", "mcrisk.delta", "mcrisk.gamma", "mcrisk.vega",
            "mcrisk.theta", "mcrisk.rho", "mcrisk.implied_volatility", "mcrisk.simulate_gbm", "mcrisk.simulate_ou",
            "mcrisk.simulate_heston", "mcrisk.mc_european", "mcrisk.mc_asian", "mcrisk.mc_barrier", "mcrisk.mc_american",
            "mcrisk.var_es", "mcrisk.value_at_risk", "mcrisk.expected_shortfall", "mcrisk.monte_carlo_var",
            "mcrisk.stress_test", "mcrisk.GaussianCopula", "mcrisk.StudentTCopula", "mcrisk.ClaytonCopula",
            "mcrisk.GumbelCopula", "mcrisk.FrankCopula",
        ),
        display="option pricing and risk (Black-Scholes, SDE paths, Monte Carlo pricing, VaR and ES, copulas)",
        host_modules=(
            "mcrisk/host.mojo", "mcrisk/host_run.mojo", "mcrisk/units.mojo", "mcrisk/bs.mojo", "mcrisk/reduce.mojo",
            "mcrisk/arith.mojo", "mcrisk/streams.mojo", "mcrisk/dispatch.mojo", "mcrisk/api.mojo", "mcrisk/paths.mojo",
            "mcrisk/pricing.mojo", "mcrisk/requests.mojo", "mcrisk/publish.mojo", "mcrisk/risk.mojo",
            "mcrisk/sampling.mojo", "mcrisk/copula.mojo", "x_prep/stats.mojo", "core/special_scalar.mojo",
            "core/philox.mojo", "core/philox_neural.mojo",
            "bindings/mcrisk_family_door.mojo", "bindings/mcrisk_native_door.mojo", "bindings/mcrisk_opnames.mojo",
        ),
        exports=(
            "mcrisk_host_numeric_mode", "mcrisk_host_vendor", "mcrisk_host_column", "mcrisk_host_sabotage",
            "mcrisk_vendor", "mcrisk_numeric_mode", "mcrisk_native_api_v1", "x_mcrisk_call",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the option pricing and risk family's CPU route (every mojolearn.mcrisk function on a "
                   "CPU-only installation and on device='cpu' beside a GPU set).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-mcrisk-bs": "black_scholes, black_scholes_merton and the five analytical Greeks: arrays, flags, a broadcast spot, a scalar call",
    "fn-mcrisk-iv": "implied_volatility: the pinned safeguarded Newton root finder, the NaN bounds, non-convergence at a tight maxiter",
    "fn-mcrisk-sde": "simulate_gbm (euler, milstein, exact), simulate_ou (euler, exact), simulate_heston (euler, milstein): counter-based paths",
    "fn-mcrisk-price": "mc_european (plain, antithetic), mc_asian (arithmetic, geometric), mc_barrier (four kinds, rebate): fixed-order payoff mean",
    "fn-mcrisk-american": "mc_american: least-squares Monte Carlo, the pinned regression and strict exercise test, the t_0 rule",
    "fn-mcrisk-var": "var_es, value_at_risk, expected_shortfall (exact radix selection, the tie rule, three portfolios) and stress_test",
    "fn-mcrisk-mcvar": "monte_carlo_var: normal and Student t scenarios (the gamma rejection sampler), the simulated P&L",
    "fn-mcrisk-copula": "Gaussian, Student t, Clayton, Gumbel and Frank copulas: rvs, logpdf / pdf, cdf, fit_corr_param (Kendall's tau-b)",
}
PUBLIC_PENDING_LANES = {
    "fn-mcrisk-bs": "no reference",
    "fn-mcrisk-iv": "no reference",
    "fn-mcrisk-sde": "no reference",
    "fn-mcrisk-price": "no reference",
    "fn-mcrisk-american": "no reference",
    "fn-mcrisk-var": "no reference",
    "fn-mcrisk-mcvar": "no reference",
    "fn-mcrisk-copula": "no reference",
}
