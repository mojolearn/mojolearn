"""THE SEQUENTIAL-MODELS LANE'S HOST SURFACE FRAGMENT (lane nf-particle-hmm, 2026-12-01).

Owned by the `seqmc` expansion lane and merged by host_surface.py at import (`EXPANSION_LANES`; the integrator adds
"seqmc" there, seqmc/REGISTRATION.md). Literal data only: no imports, no calls but dict(...).
The sequential-models family (release family `seqmc`): the hidden Markov models and the particle filters, one host
binding `_mojolearn_x_seqmc_host` loaded by the glue itself (bindings/mojolearn/_seqmc_door.py) and one GPU binding
`_mojolearn_x_seqmc` (bindings/build_x_seqmc.sh) that runs the same requests on the device from the same bodies; the
host binding exports the same RUN entry (the host column) so it routes the GPU name on a CPU-only installation.
"""
GPU_BINDINGS = ("_mojolearn_x_seqmc",)
FAMILIES = (
    dict(
        family="x_seqmc",
        binding="_mojolearn_x_seqmc_host",
        routes="_mojolearn_x_seqmc",
        loaded_by="bindings/mojolearn/_seqmc_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-particle-hmm (2026-12-01); RECORD OWED
            "fn-seqmc-hmm-categorical",
            "fn-seqmc-hmm-gaussian",
            "fn-seqmc-pf-bootstrap",
            "fn-seqmc-pf-auxiliary",
            # lane fault-verify (2026-12-02): digest_ and training_digest_ of the three classes; RECORD OWED
            "fn-seqmc-digest",
            # lane verify-new-api (c1be72b881, 2026-12-02; declared here by lane tfix3-c): UserStateSpace through the
            # bootstrap and auxiliary filters; RECORD OWED
            "fn-seqmc-user",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("CategoricalHMM", "GaussianHMM", "ParticleFilter"),
        display="sequential models (hidden Markov models, particle filters)",
        host_modules=(
            "seqmc/arith.mojo", "seqmc/streams.mojo", "seqmc/words.mojo", "seqmc/reduce.mojo", "seqmc/hmm.mojo",
            "seqmc/hmm_run.mojo", "seqmc/pf.mojo", "seqmc/pf_run.mojo", "seqmc/run.mojo",
            "bindings/seqmc_family_door.mojo", "bindings/seqmc_hmm_door.mojo", "bindings/seqmc_pf_door.mojo",
            "bindings/seqmc_unpack.mojo",
            # UserStateSpace (lane nf-leftovers, 2026-12-02): the user programs' lowering and the one body
            "usermodel/arith.mojo", "usermodel/words.mojo", "usermodel/eval.mojo", "usermodel/lower.mojo",
            "bindings/usermodel_unpack.mojo", "training/checkpoint.mojo",
        ),
        exports=(
            "x_seqmc_call",
            "x_seqmc_host_numeric_mode", "x_seqmc_host_vendor", "x_seqmc_host_column", "x_seqmc_host_sabotage",
            # the RUN entry and read-backs of the GPU binding, the host column behind them
            # x_seqmc_run: deleted (lane typed-core-L8 wave 5; the GPU image's typed table x_seqmc_native_api_v1,
            # which this host binding does not export)
            "x_seqmc_numeric_mode", "x_seqmc_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the sequential-models family (host cores, every installation; the CPU route beside the "
                   "GPU binding).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-seqmc-hmm-categorical": "CategoricalHMM: Baum-Welch with random emission start, priors, several sequences, score, posteriors, Viterbi and MAP decoding with ties",
    "fn-seqmc-hmm-gaussian": "GaussianHMM: diag and spherical Baum-Welch with priors, several sequences, score, posteriors, Viterbi and MAP decoding",
    "fn-seqmc-pf-bootstrap": "ParticleFilter (bootstrap): LinearGauss, MVLinearGauss, StochVol, BearingsOnly; systematic and stratified resampling, ESS threshold, a batch of filters",
    "fn-seqmc-digest": "digest_ and training_digest_ of CategoricalHMM, GaussianHMM and ParticleFilter, stable across reads",
    "fn-seqmc-pf-auxiliary": "ParticleFilter (auxiliary): StochVol and MVLinearGauss, systematic and stratified resampling",
    "fn-seqmc-user": "UserStateSpace (user transition and observation programs): bootstrap and auxiliary filters, a batch of filters, set_params",
}
PUBLIC_PENDING_LANES = {
    "fn-seqmc-user": "no reference",
    "fn-seqmc-hmm-categorical": "no reference",
    "fn-seqmc-hmm-gaussian": "no reference",
    "fn-seqmc-pf-bootstrap": "no reference",
    "fn-seqmc-pf-auxiliary": "no reference",
    "fn-seqmc-digest": "no reference",
}
