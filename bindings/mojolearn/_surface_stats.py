"""THE STATISTICS LANE'S HOST SURFACE FRAGMENT (lane stats-kit-2, 2026-11-29).

Owned by the `stats` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The statistics family (release family `stats`, bindings/release_families.json):
mannwhitneyu, ranksums, wilcoxon, ttest_ind, ttest_rel, ttest_1samp,
false_discovery_control and multipletests, one host binding
`_mojolearn_x_stats_host` loaded by the glue itself
(bindings/mojolearn/_stats_door.py). The tests' programs run on the x_prep
bindings (the device programs, or the CPU x_prep image), whose kernels they
share with rank_genes_groups; the float64 tails and the corrections run in this
binding on the host cores. Until lane stats-kit-2 these were prep lanes.
"""
GPU_BINDINGS = ()
FAMILIES = (
    dict(
        family="x_stats",
        binding="_mojolearn_x_stats_host",
        routes=None,
        loaded_by="bindings/mojolearn/_stats_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane stats-kit-1 (2026-11-29), moved here from the prep fragment by lane stats-kit-2; RECORD OWED
            "fn-stats-rank",
            "fn-stats-ttest",
            "fn-stats-fdr",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("mannwhitneyu", "ranksums", "wilcoxon", "ttest_ind", "ttest_rel", "ttest_1samp",
                 "false_discovery_control", "multipletests"),
        display="statistical tests and multiple-testing corrections",
        host_modules=(
            "bindings/stats_family_door.mojo", "bindings/stats_tests_native_door.mojo", "x_prep/stats_tests_run.mojo",
            "core/tails64.mojo", "core/padjust64.mojo",
        ),
        exports=(
            "x_stats_call",
            "x_stats_host_numeric_mode", "x_stats_host_vendor", "x_stats_host_column", "x_stats_host_sabotage",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the statistics functions' door (host cores, every installation; programs on x_prep).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-stats-rank": "mannwhitneyu (asymptotic, exact, continuity, alternatives), ranksums, wilcoxon (zero methods, exact, sign-flip, asymptotic), batched features, nan_policy omit; float64 p-values",
    "fn-stats-ttest": "ttest_ind (Student, Welch, Yuen trim), ttest_rel, ttest_1samp (per-feature popmean), alternatives, batched features, nan_policy omit, confidence intervals; float64 p-values",
    "fn-stats-fdr": "false_discovery_control (bh, by, both axes) and multipletests (bonferroni, sidak, holm, holm-sidak, fdr_bh, fdr_by, simes-hochberg, hommel, the two-stage and gbs methods, sorted forms) on float64 p-values",
}
PUBLIC_PENDING_LANES = {
    "fn-stats-rank": "no reference",
    "fn-stats-ttest": "no reference",
    "fn-stats-fdr": "no reference",
}
