# survx: competing risks and parametric survival

Lane nf-survx, 2026-12-01, plan group 3 ("more survival analysis") of `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`.
New family `survx`; the `survival` family is read and called, never edited.

## Methods

| Public name | Reference | What runs |
|---|---|---|
| `AalenJohansenFitter` | lifelines `AalenJohansenFitter` | src/survx/aj.mojo over src/survival/km.mojo's event table and all-cause Kaplan-Meier |
| `FineGrayFitter` | R `cmprsk::crr` (coefficients), R `survival::finegray` + `coxph` (construction) | src/survx/finegray.mojo rows, then the survival Cox door (`survival_cox_fit`, `cox_fit_host`) |
| `CauseSpecificCoxFitter` | lifelines `CoxPHFitter`, one fit per cause | the survival Cox door per cause; src/survx/reads.mojo `csh_read_body` for the cumulative incidence (Aalen-Johansen, each step the exponential of its hazard matrix: R survival `survfit.coxphms`) |
| `WeibullAFTFitter`, `LogNormalAFTFitter`, `LogLogisticAFTFitter` | lifelines, same names | src/survx/aft.mojo |
| `ExponentialAFTFitter` | the Weibull AFT model with rho fixed at 1 (lifelines has no regression class of this name) | src/survx/aft.mojo |

Random survival forests (scope item 3) are not built in this pass: see "Left" below.

All of it runs on the host cores in float64 (the plan's "where it runs today" is CPU for both groups; `device="gpu"`
is refused by name). Every n-sized pass splits its rows, times or subjects across the cores; every float sum is a
fold in a fixed order that does not depend on the core count (src/survival/scan.mojo's chunk tree, src/survx/common.mojo
`prefix_columns`); every product feeding a sum is `identical_mul64` and every exp / log the portable one, so the CPU
column holds the same words on x86-64 and arm64.

## Pinned decisions (rows for the paper's hazards table)

| Where | Decision | Pinned rule |
|---|---|---|
| Aalen-Johansen | events of two causes at one time | counted at that time, exactly (lifelines jitters; `jitter_level` and `seed` are accepted and fixed) |
| Aalen-Johansen | population of a table row | at-risk weight less the row's entrants except on the first row (the survival family's Kaplan-Meier rule) |
| Aalen-Johansen | variance below 0 from the expanded sums | written as 0 |
| Aalen-Johansen | band where F is 0 or 1 or the variance is 0 | [F, F] |
| Fine-Gray | event and censoring at one time | the event precedes the censoring: the denominator is G(T_i-), the censorings at T_i enter G(T_i) |
| Fine-Gray | censoring curve reaches 0 | no row is written from there on (no event follows) |
| Fine-Gray / cause-specific | risk-set order, tie rule, Newton schedule and stop | the survival family's Cox model, unchanged (stratum, time descending, row index; Breslow or Efron; lifelines' step sizer) |
| Cause-specific incidence | fold order | causes ascending inside a time, times ascending, covariates ascending |
| AFT | starting point | slopes 0, intercept the weighted mean log time, log sigma the log of its weighted sd (0 if 0) |
| AFT | ancillary covariates | `ancillary` (True: X's; a matrix: its own) or `model_ancillary`: standardized as X, their coefficients published after the location's with the parameter's sign (log rho = -log sigma); the penalty covers their slopes, and the parameter's own value where it has no covariates (lifelines' rule: a constant is left out only beside covariates) |
| AFT | `fit_intercept=False` | no location intercept, and none for an ancillary parameter that has covariates; those covariates are scaled, never centred |
| AFT | Newton direction | Cholesky of -H, then -H + mu I with mu = 1e-8 m, x10, twenty tries (m the largest diagonal) |
| AFT | line search | t = 1, 1/2, ... (31 tries), first t with a finite log-likelihood at least the current one (ties accepted) |
| AFT | stopping test | converged when the step norm or the Newton decrement is below `precision`, or the relative log-likelihood change below `r_precision`; not converged at `max_steps` or a failed line search |
| AFT | log-normal tail | Q(w) from src/core/tails64.mojo below w = 30, the five-term Mills series above |

## Comparison to run later (not run here)

- `AalenJohansenFitter`: lifelines 0.30 `AalenJohansenFitter(jitter_level=0)` on data with no time shared by two
  causes (lifelines jitters otherwise): `cumulative_density_`, `variance_`, the band. A doubt on the variance's third
  term is recorded in the lane's RESULT; the comparison settles it.
- `FineGrayFitter`: R `cmprsk::crr(ftime, fstatus, cov1, failcode=k, cencode=0)` coefficients at `ties="breslow"`;
  standard errors are expected to differ (crr's variance accounts for the estimated censoring curve; ours is the
  model-based or the subject-cluster sandwich, the `finegray` + `coxph` convention). Also R
  `coxph(Surv(fgstart, fgstop, fgstatus) ~ ., weights = fgwt, data = finegray(...), ties = "breslow")` for exact rows.
- `CauseSpecificCoxFitter`: lifelines `CoxPHFitter` on the cause indicator, cause by cause (same settings: ties,
  penalizer, `fit_options`).
- AFT models: lifelines `WeibullAFTFitter`, `LogNormalAFTFitter`, `LogLogisticAFTFitter` with `penalizer=0`,
  the same columns; compare `params_` (lifelines' order is grouped and sorted: map by `param_names_`),
  `log_likelihood_` and standard errors; for the exponential model `WeibullAFTFitter` against R
  `survreg(dist="exponential")`.

## Left

Random survival forests: the forests family's builder is generic over an objective (`src/ensemble/randomforest.mojo`
`RandomForest.fit[O: ObjectiveLike]`, `src/ensemble/decisiontree/batched_levelalgo/objectives.mojo` `ObjectiveLike`), so a
log-rank objective could be supplied from outside, but three things are missing for it: (1) the objective receives
one label word per row and a class count (`nclasses`), not the node's risk-set table, so the log-rank statistic would
have to be packed as a (time, event) histogram of width 2T per feature bin, which the histogram kernels size per
class and will not fit for hundreds of unique times; (2) the leaf output is a float32 class-proportion vector set by
`SetLeafVector` from the node histogram, not a float64 Nelson-Aalen curve over the training times, and the forest
inference averages it as probabilities; (3) the forest's binned (quantile) splits and its float32 data path differ
from the exact float64 splits of scikit-survival's `RandomSurvivalForest`, and there is no host-column entry for a
caller-supplied objective. What is needed from the forests family: a build entry that takes a caller's objective with
a per-fit table (the unique event times), a leaf vector of caller-chosen length and type, and the same on the host
column.
