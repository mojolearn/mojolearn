"""THE CAUSAL LANE'S HOST SURFACE FRAGMENT (lane nf-causal, 2026-12-01).

Owned by the `causal` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The causal family (release family `causal`, bindings/release_families.json):
propensity scores, trimming, overlap, inverse probability weighting, the
cross-fitted doubly robust learner, propensity-score matching, the S-, T- and
X-learner and the uplift curves; one host binding `_mojolearn_x_causal_host`
loaded by the glue itself (bindings/mojolearn/_causal_door.py). The GPU binding `_mojolearn_x_causal`
(bindings/build_x_causal.sh, lane cov-nf-c-gpu-causal, 2026-12-01; its typed table x_causal_native_api_v1) runs the
device column; the door connects it at import on a GPU installation and runs the host binding for device="cpu" and on
a CPU-only installation (it routes nothing: `routes` stays None). Declared here by lane tfix2-misc (2026-12-05): with
GPU_BINDINGS empty no merged group or pack list carried it, and every GPU-route call refused.
"""
GPU_BINDINGS = ("_mojolearn_x_causal",)
FAMILIES = (
    dict(
        family="x_causal",
        binding="_mojolearn_x_causal_host",
        routes=None,  # nf-integrate-1: a fragment routes only its GPU binding or None (host_surface._read_expansion_fragment); the door picks the host binding itself on a CPU-only installation
        loaded_by="bindings/mojolearn/_causal_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("fn-causal-ipw", "fn-causal-dr", "fn-causal-match", "fn-causal-uplift",
                        # lane fault-verify (2026-12-02): check of every class, OverlapResult digests; RECORD OWED
                        "fn-causal-check"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("LogisticRegressionPropensityModel", "IPWEstimator", "DRLearner", "NearestNeighborMatch",
                 "SLearner", "TLearner", "XLearner"),
        display="causal inference and uplift (propensity, IPW, AIPW, matching, meta-learners, uplift curves)",
        host_modules=(
            "causal/common.mojo", "causal/nuisance.mojo", "causal/propensity.mojo", "causal/ipw.mojo",
            "causal/folds.mojo", "causal/dr.mojo", "causal/matching.mojo", "causal/meta.mojo", "causal/uplift.mojo",
            "bindings/causal_family_door.mojo", "bindings/causal_unpack.mojo", "bindings/causal_ipw_door.mojo",
            "bindings/causal_dr_door.mojo", "bindings/causal_match_door.mojo", "bindings/causal_uplift_door.mojo",
        ),
        exports=(
            "x_causal_call",
            "x_causal_host_numeric_mode", "x_causal_host_vendor", "x_causal_host_column", "x_causal_host_sabotage",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the causal family (host cores, every installation; the CPU route beside the GPU "
                   "binding _mojolearn_x_causal, which runs the device column on a GPU installation).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-causal-ipw": "LogisticRegressionPropensityModel, compute_propensity_score, trim_propensity, overlap_diagnostics, IPWEstimator (ATE, ATT; Horvitz-Thompson, Hajek, stabilized; Crump and bounds trimming)",
    "fn-causal-dr": "DRLearner: stratified cross-fitting folds, out-of-fold nuisances, AIPW ATE and ATT, linear CATE final model",
    "fn-causal-match": "NearestNeighborMatch: caliper, ratio, with and without replacement, shuffled order, ATT on matched pairs",
    "fn-causal-check": "check of the causal classes (the GPU and CPU answers of one fitted model compared); OverlapResult digest_ and training_digest_",
    "fn-causal-uplift": "SLearner, TLearner, XLearner; uplift_curve, qini_curve, perfect curves, uplift_auc_score, qini_auc_score",
}
PUBLIC_PENDING_LANES = {
    "fn-causal-ipw": "no reference",
    "fn-causal-dr": "no reference",
    "fn-causal-match": "no reference",
    "fn-causal-uplift": "no reference",
    "fn-causal-check": "no reference",
}
