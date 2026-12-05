# SPDX-License-Identifier: Apache-2.0
"""The survx family's rows of the digest field tables (`_digest_fields`, which holds the mechanism and says what each
table means). Entered once, at the import of `survx.py`, before its classes are defined (lane cov-nf-b, coverage
round, 2026-12-01).

Every survx fitter is a `CheckMixin`, so `digest_` hashes its public fitted fields (rule 2 of
bindings/fitted_digest_door.mojo). What these rows change:

* The fit records of the Cox door (bindings/survival_cox_door.mojo, run by FineGrayFitter and by each cause's model of
  CauseSpecificCoxFitter) and of the AFT door (bindings/survx_aft_door.mojo): the score vector at the optimum, the
  log-likelihoods, AIC / BIC, the concordance and the iteration count. No prediction reads them, so `digest_` leaves
  them out and `training_digest_` hashes them. They are entered in `CALL_RECORDS_BY_NAME`, which removes a public
  name from both digests for one class, and in `TRAINING_EXTRA_BY_NAME`, which puts it back into
  `training_digest_`. (`converged_` is already a public training name of `_digest_fields.TRAINING`.)
* CauseSpecificCoxFitter's `fitters_` is a dictionary keyed by the integer cause, which the walk does not enter
  (text keys only). The fit also keeps `_fitters`, the same models in ascending cause order
  (bindings/survx_cr_door.mojo `survx_cs_fit`); that list is hashed (each model by its own digest) and `fitters_`
  is not.

A row keyed by a base class (`_AFTFitter`) serves its subclasses: the compiled walk looks a class's rows up through
its ancestry (bindings/archive_schema_native_door.mojo `archive_schema_lookup`).
"""
from . import _digest_fields

#: the fit records: score at the optimum, log-likelihoods, information criteria, concordance, iterations
_COX_RECORDS = ("score_", "log_likelihood_", "log_likelihood_null_", "AIC_partial_", "concordance_index_",
                "iterations_")
_AFT_RECORDS = ("score_", "log_likelihood_", "AIC_", "BIC_", "iterations_")

EXTRA_BY_NAME = {
    "CauseSpecificCoxFitter": ("_fitters",),
    # lane nf-portfolio-rsf (2026-12-01): the private fitted arrays every prediction of the random survival forest
    # reads (rule 3 already takes `unique_times_` and `n_features_in_`)
    "RandomSurvivalForest": ("_offsets", "_colid", "_quesval", "_left", "_curves", "_slots"),
}

CALL_RECORDS_BY_NAME = {
    "FineGrayFitter": _COX_RECORDS,
    "_CauseCoxModel": _COX_RECORDS,
    "_AFTFitter": _AFT_RECORDS,
    "CauseSpecificCoxFitter": ("fitters_",),
}

TRAINING_EXTRA_BY_NAME = {
    "FineGrayFitter": _COX_RECORDS,
    "_CauseCoxModel": _COX_RECORDS,
    "_AFTFitter": _AFT_RECORDS,
    "CauseSpecificCoxFitter": ("_fitters",),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME, CALL_RECORDS_BY_NAME=CALL_RECORDS_BY_NAME,
                    TRAINING_EXTRA_BY_NAME=TRAINING_EXTRA_BY_NAME)
