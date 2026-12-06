"""THE BAYES LANE'S HOST SURFACE FRAGMENT (lane nf-mcmc, 2026-12-01).

Owned by the `bayes` expansion lane and merged by host_surface.py at import (`EXPANSION_LANES`). Literal data only:
no imports, no calls but dict(...). The Bayesian sampling family (release family `bayes`): random-walk Metropolis,
HMC and NUTS with Stan's windowed warmup, four built-in targets, and ArviZ's convergence diagnostics; one host
binding `_mojolearn_x_bayes_host` loaded by the glue itself (bindings/mojolearn/_bayes_door.py). The GPU binding
`_mojolearn_x_bayes` (bindings/build_x_bayes.sh) runs the samplers on the device from the same bodies (one thread per
chain); the host binding exports the same RUN entry (the host column) so it routes the GPU name on a CPU-only
installation. The diagnostics stay on the host.
"""
GPU_BINDINGS = ("_mojolearn_x_bayes",)
FAMILIES = (
    dict(
        family="x_bayes",
        binding="_mojolearn_x_bayes_host",
        routes="_mojolearn_x_bayes",
        loaded_by="bindings/mojolearn/_bayes_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-mcmc (2026-12-01); RECORD OWED
            "bayes-nuts",
            "bayes-hmc-rwm",
            "bayes-diagnostics",
            # lane nf-usermodels (2026-12-01); RECORD OWED
            "usermodel-bayes",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "bayes.MCMC", "bayes.NUTS", "bayes.HMC", "bayes.RandomWalkMetropolis", "bayes.MultivariateNormalModel",
            "bayes.LinearRegressionModel", "bayes.LogisticRegressionModel", "bayes.HierarchicalNormalModel",
            "bayes.UserModel",  # lane nf-usermodels (2026-12-01)
            "bayes.rhat", "bayes.ess", "bayes.mcse", "bayes.summary",
        ),
        display="Bayesian sampling (random-walk Metropolis, HMC, NUTS) and convergence diagnostics (R-hat, ESS, MCSE)",
        host_modules=(
            "bayes/common.mojo", "bayes/stream.mojo", "bayes/models.mojo", "bayes/samplers.mojo",
            "bayes/schedule.mojo", "bayes/run.mojo", "bayes/diagnostics.mojo", "bayes/d64_normal.mojo",
            "core/d64_words.mojo", "core/soft_f64.mojo",
            "bindings/bayes_family_door.mojo", "bindings/bayes_mcmc_door.mojo", "bindings/bayes_diag_door.mojo",
            # lane nf-usermodels (2026-12-01): a user model's language, lowering and the bayes view of it
            "usermodel/arith.mojo", "usermodel/words.mojo", "usermodel/eval.mojo", "usermodel/lower.mojo",
            "bayes/usermodel_body.mojo", "bayes/usermodel_view.mojo", "bindings/usermodel_unpack.mojo",
            "bindings/bayes_usermodel_door.mojo",
        ),
        exports=(
            "x_bayes_call",
            "x_bayes_host_numeric_mode", "x_bayes_host_vendor", "x_bayes_host_column", "x_bayes_host_sabotage",
            # the RUN entry and read-backs of the GPU binding, the host column behind them
            # x_bayes_run, x_bayes_diag: deleted (lane typed-core-L8 wave 5; the GPU image's typed table
            # x_bayes_native_api_v1, which this host binding does not export)
            "x_bayes_numeric_mode", "x_bayes_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the Bayesian sampling family (host cores, every installation; the CPU route of the "
                   "samplers and the diagnostics beside the GPU binding).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "bayes-nuts": "NUTS through MCMC: a correlated 3-D Gaussian with one adaptation window, and eight schools with "
                  "thinning; draws, extra fields and last state",
    "bayes-hmc-rwm": "HMC with num_steps and with trajectory_length on the linear and logistic regressions, and "
                     "random-walk Metropolis with caller initial points",
    "bayes-diagnostics": "rhat (rank, split, folded, z_scale, identity), ess (bulk, tail, quantile, local, mean, "
                         "sd, median, mad, z_scale, folded, identity; prob), mcse (mean, sd) and summary",
    "usermodel-bayes": "UserModel through NUTS (a user Gaussian) and HMC (a two-input user logistic regression)",
}
PUBLIC_PENDING_LANES = {
    "bayes-nuts": "no reference",
    "bayes-hmc-rwm": "no reference",
    "bayes-diagnostics": "no reference",
    "usermodel-bayes": "no reference",
}
