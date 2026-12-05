"""THE SURVIVAL LANE'S HOST SURFACE FRAGMENT (lane survival-2, 2026-11-29).

Owned by the `survival` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The survival family (release family `survival`, bindings/release_families.json):
Kaplan-Meier, the log-rank tests, the Cox proportional hazards model and the
survival metrics, one host binding `_mojolearn_x_survival_host` loaded by the
glue itself (bindings/mojolearn/_survival_door.py). The GPU binding
`_mojolearn_x_survival` (lane survival-3, bindings/build_x_survival.sh) runs the
Cox model and the survival metrics on the device from the same bodies; the host
binding exports the same RUN entry (the host column) so it routes the GPU name on a
CPU-only installation. Kaplan-Meier and the log-rank tests stay on the host.
"""
GPU_BINDINGS = ("_mojolearn_x_survival",)
FAMILIES = (
    dict(
        family="x_survival",
        binding="_mojolearn_x_survival_host",
        routes="_mojolearn_x_survival",
        loaded_by="bindings/mojolearn/_survival_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane survival-1 (2026-11-29), moved here from the prep fragment by lane survival-2; RECORD OWED
            "fn-survival-km",
            "fn-survival-logrank",
            # lane survival-2 (2026-11-29); RECORD OWED
            "fn-survival-cox",
            "fn-survival-metrics",
            # lane cov-audit-all (2026-12-01; registered by lane fault-verify, 2026-12-02); RECORD OWED
            "fn-survival-digest-km",
            "fn-survival-digest-cox",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("KaplanMeierFitter", "CoxPHFitter"),
        display="survival analysis (Kaplan-Meier, log-rank tests, Cox model, survival metrics)",
        host_modules=(
            "survival/common.mojo", "survival/km.mojo", "survival/logrank.mojo", "survival/cox.mojo",
            "survival/metrics.mojo", "core/tails64.mojo", "survival/scan.mojo", "survival/w64.mojo",
            "survival/run.mojo",
            "bindings/survival_family_door.mojo", "bindings/survival_native_door.mojo",
            "bindings/survival_cox_door.mojo", "bindings/survival_metrics_door.mojo", "bindings/survival_unpack.mojo",
        ),
        exports=(
            "x_survival_call",
            "x_survival_host_numeric_mode", "x_survival_host_vendor", "x_survival_host_column",
            "x_survival_host_sabotage",
            # lane survival-3: the RUN entry and read-backs of the GPU binding, the host column behind them
            # x_survival_run: deleted (lane typed-core-L8 wave 4g; the GPU image's typed table x_survival_native_api_v1,
            # which this host binding does not export: test_host_surface checks every name here on the host module)
            "x_survival_numeric_mode", "x_survival_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the survival family (host cores, every installation; the CPU route of the Cox model and "
                   "the metrics beside the GPU binding).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-survival-km": "KaplanMeierFitter: estimate, Greenwood bands (log-log, log, plain), medians, left truncation, weights, timeline reads",
    "fn-survival-logrank": "logrank_test and multivariate_logrank_test: log-rank, Wilcoxon, Tarone-Ware, Peto and Fleming-Harrington weights, t_0",
    "fn-survival-cox": "CoxPHFitter: Breslow and Efron ties, L2 and elastic-net penalizer, strata, weights, robust variance, baseline, predictions, concordance, likelihood-ratio test",
    "fn-survival-digest-km": "KaplanMeierFitter: digest_ and training_digest_ of the fitted estimate",
    "fn-survival-digest-cox": "CoxPHFitter: digest_ and training_digest_ of the fitted model",
    "fn-survival-metrics": "concordance_index (both tie conventions), concordance_index_ipcw, cumulative_dynamic_auc, brier_score, integrated_brier_score",
}
PUBLIC_PENDING_LANES = {
    "fn-survival-km": "no reference",
    "fn-survival-logrank": "no reference",
    "fn-survival-cox": "no reference",
    "fn-survival-metrics": "no reference",
    "fn-survival-digest-km": "no reference",
    "fn-survival-digest-cox": "no reference",
}
