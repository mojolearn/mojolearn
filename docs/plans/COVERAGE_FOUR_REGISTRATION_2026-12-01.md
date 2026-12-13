# Coverage round (2026-12-01): shared-file edits owed by lane cov-audit-all

Lane cov-audit-all wrote `tools/coverage_four.py` and closed the digest gaps of the existing families. These edits
to shared files it does not own are for the integrator, as exact lines.

## 1. `python/mojolearn/__init__.py`: the public `mojolearn.digest`

In `_LAZY_NAMES`, after the `"recipe": "._verify_recipe",` entry:

    # The digest of a fitted model or of any result (lane cov-audit-all, 2026-12-01: Andrew, "digests for
    # EVERYTHING ... so users can compare on their own algos"): `_mode.digest`, one native call through the
    # `digest_` walk (bindings/fitted_digest_door.mojo).
    "digest": "._mode",

In `__all__`, after `"recipe",`:

    "digest",

`_mode.py` is `shared` in `bindings/release_families.json` (python rules), so no rule is needed.

## 2. Generated files to rerun (orchestrator; each reads the tree)

- `python3 tools/verification_endpoints.py --write`: the census gains `mojolearn.digest.call` and the `digest_:get` /
  `training_digest_:get` endpoints of `KaplanMeierFitter`, `CoxPHFitter` and `NonlinearMixedEffects`, and drops
  the removed `MLPInference`, `SambaInference`, `SambaStack`, `SambaConfig`, `SmallMLPTrainer`,
  `ParallelNeuralTrainer` (cov-neural owns the `_verification_api_targets.py` side of that).
- `python3 tools/release_families.py derive --write`: the three new lanes (`fn-survival-digest-km`,
  `fn-survival-digest-cox`: survival; `nlme-digest`: nlme), declared in `bindings/lane_tests/functions.json` and
  `bindings/lane_tests/pharmacometrics.json`.
- `python3 tools/gen_digest_fields.py`: docs/api/DIGEST_FIELDS.md gains the `NonlinearMixedEffects` PARAMS row and
  the TRAINING names `iterations_`, `n_evaluations_`, `history_`.
- then `python3 tools/coverage_four.py` (the table) and `python3 tools/coverage_four.py --check`.

## 3. docs-site

`mojolearn.digest` (python/mojolearn/_mode.py `digest`) is a public function with a user-voice docstring; it joins
the API pages beside `check` when the docs are next published. `DigestMixin` and `Result` are not public names.

## 4. Lane revisions

None: the three lanes are new (no `LANE_REVISIONS` entry, as for the new families' lanes). Bits change for
`training_digest_` / `digest_` of any class holding `iterations_`, `n_evaluations_` or `history_`: today only
CoxPHFitter, NonlinearMixedEffects (both new to digests) and the survx AFT fitters (no digest yet); RECORD OWED.
