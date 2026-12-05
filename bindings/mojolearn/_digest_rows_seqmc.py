# SPDX-License-Identifier: Apache-2.0
"""The sequential-models family's rows of the digest field tables (`_digest_fields`, which holds the mechanism and
says what each table means). Entered once, at the import of bindings/mojolearn/_seqmc_hmm.py, before its classes
(lane cov-nf-a, 2026-12-01).

A fitted hidden Markov model is hashed by the shared rule (its public fitted fields: `startprob_`, `transmat_`,
`emissionprob_` or `means_` and `covars_`) plus the constructor parameters below, which the answer calls read at
the call (bindings/seqmc_hmm_door.mojo `seqmc_hmm_infer`). A particle filter needs no row: every public field it
holds after `filter` is a result.
"""
from . import _digest_fields

#: the parameters `score`, `score_samples`, `predict_proba`, `predict` and `decode` read: `algorithm` (Viterbi or
#: MAP for predict and decode), `implementation` (the log or the scaling forward pass), the categorical model's
#: `n_features` (the symbol count the inputs are checked against; fit sets it) and the Gaussian model's
#: `covariance_type` (how `covars_` is read back: diagonal or one variance per state). The fit-only parameters
#: (priors, `n_iter`, `tol`, `params`, `init_params`, `random_state`, `min_covar`) are not listed: their effect is
#: in the fitted arrays.
PARAMS_BY_NAME = {
    "CategoricalHMM": ("algorithm", "implementation", "n_features"),
    "GaussianHMM": ("algorithm", "implementation", "covariance_type"),
}

#: `monitor_` is the fit's record (a `ConvergenceMonitor`: the last log-likelihoods, the iteration count and the
#: convergence flag): it decides no answer, and as an object it has no canonical bytes, so neither digest reads it
#: (`CALL_RECORDS_BY_NAME`: the names neither digest hashes). Its numbers are read from `monitor_` itself.
CALL_RECORDS_BY_NAME = {
    "_BaseHMM": ("monitor_",),
}

_digest_fields.rows(PARAMS_BY_NAME=PARAMS_BY_NAME, CALL_RECORDS_BY_NAME=CALL_RECORDS_BY_NAME)
