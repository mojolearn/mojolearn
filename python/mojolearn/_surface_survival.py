"""THE SURVIVAL LANE'S HOST SURFACE FRAGMENT (lane survival-2, 2026-11-29).

Owned by the `survival` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The survival family (release family `survival`, bindings/release_families.json):
Kaplan-Meier, the log-rank tests, the Cox proportional hazards model and the
survival metrics, one host binding `_mojolearn_x_survival_host` loaded by the
glue itself (python/mojolearn/_survival_door.py). No GPU binding yet: the
family's operations run on the host cores of every installation.
"""
GPU_BINDINGS = ()
FAMILIES = (
    dict(
        family="x_survival",
        binding="_mojolearn_x_survival_host",
        routes=None,
        loaded_by="python/mojolearn/_survival_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane survival-1 (2026-11-29), moved here from the prep fragment by lane survival-2; RECORD OWED
            "fn-survival-km",
            "fn-survival-logrank",
            # lane survival-2 (2026-11-29); RECORD OWED
            "fn-survival-cox",
            "fn-survival-metrics",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("KaplanMeierFitter", "CoxPHFitter"),
        display="survival analysis (Kaplan-Meier, log-rank tests, Cox model, survival metrics)",
        host_modules=(
            "survival/common.mojo", "survival/km.mojo", "survival/logrank.mojo", "survival/cox.mojo",
            "survival/metrics.mojo", "survival/tails.mojo",
            "bindings/survival_family_door.mojo", "bindings/survival_native_door.mojo",
            "bindings/survival_cox_door.mojo", "bindings/survival_metrics_door.mojo", "bindings/survival_unpack.mojo",
        ),
        exports=(
            "x_survival_call",
            "x_survival_host_numeric_mode", "x_survival_host_vendor", "x_survival_host_column",
            "x_survival_host_sabotage",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the survival family (host cores, every installation).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-survival-km": "KaplanMeierFitter: estimate, Greenwood bands (log-log, log, plain), medians, left truncation, weights, timeline reads",
    "fn-survival-logrank": "logrank_test and multivariate_logrank_test: log-rank, Wilcoxon, Tarone-Ware, Peto and Fleming-Harrington weights, t_0",
    "fn-survival-cox": "CoxPHFitter: Breslow and Efron ties, L2 and elastic-net penalizer, strata, weights, robust variance, baseline, predictions, concordance, likelihood-ratio test",
    "fn-survival-metrics": "concordance_index (both tie conventions), concordance_index_ipcw, cumulative_dynamic_auc, brier_score, integrated_brier_score",
}
PUBLIC_PENDING_LANES = {
    "fn-survival-km": "no reference",
    "fn-survival-logrank": "no reference",
    "fn-survival-cox": "no reference",
    "fn-survival-metrics": "no reference",
}
