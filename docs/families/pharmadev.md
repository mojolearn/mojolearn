# The drug-development family (`pharmadev`)

Lane nf-pharmadev, 2026-12-01. Plan: `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`, group 4 (pharma beyond
pharmacometrics). Public module: `mojolearn.pharmadev`.

| Method | Public name | Reference (names, defaults) | Where it runs |
|---|---|---|---|
| Non-compartmental analysis | `nca` | PKNCA (`pk.nca`, `auc.method`, `min.hl.points`, `adj.r.squared.factor`, `allow.tmax.in.half.life`, `first.tmax`) | GPU, one thread per subject; CPU column the same body |
| Average bioequivalence (TOST) | `bioequivalence` | PowerTOST (`theta1`, `theta2`, `alpha`, designs `2x2`, `paired`, `parallel`) | GPU and CPU (float64 words, one thread per metric; one body `pd_be_metric`) |
| Flow-limited whole-body PBPK | `pbpk_simulate` | PK-Sim / Simcyp-style 15-compartment flow-limited model; records and solver options of `mojolearn.pharmacometrics.simulate` (NONMEM) | GPU, one thread per subject, integrated by the pkpd engine (BDF, RK45, expm); CPU column the same body |
| Dose-response / exposure-response fits | `drm` | drc (`drm`, `fct = LL.4 / LL.5`, `curveid`, `weights`, `start`, `maxIt`, `relTol`); DoseFinding (`emax`, `sigEmax`) | GPU, one thread per curve; CPU column the same body |

## Pinned decisions (the family's rows of the paper's hazards table)

Non-compartmental analysis (`src/pharmadev/nca_bodies.mojo`):

- Tmax tie: the first time of the largest concentration (`first_tmax=True`; `>` on the stored words), or the last
  (`>=`).
- AUC / AUMC: one term per interval, then ONE pairwise (binary tree) sum over the interval index, the same order on
  every column. Interval rule: linear; lin up/log down (log iff c2 < c1 and c2 > 0); lin-log (log iff t1 >= Tmax,
  both positive and different).
- Terminal slope: every point count from `min_hl_points` to all positive points after Tmax; eligible iff
  lambda_z > 0; chosen = the most points among fits with adjusted R^2 >= best - `adj_r_squared_factor` (compared on
  the stored words). Sums folded from the last sample backwards, means first.
- Missing samples (NaN) skipped; negative or infinite concentrations and non-increasing times refused.

Bioequivalence (`src/pharmadev/be_bodies.mojo`): every sum over subjects is a pairwise tree fold in float64; logarithms
and exponentials through the portable float64 seams; t quantile and tails from `src/pharmadev/be_tails.mojo` (src/core/tails64.mojo over float64 words, on the host and in the kernel). The decision
`bioequivalent` is the log-scale interval inside [log theta1, log theta2], both bounds inclusive.

Dose-response (`src/pharmadev/drc_bodies.mojo`), Levenberg-Marquardt with MINPACK's scaled damping:

- Start: the pinned self-starter (log-logistic: c = min y, d = max y, b and e from the logit line over x > 0 with the
  range widened 1 %; Emax: the mean responses at the smallest and largest dose, log ED50 the midpoint of the log
  doses; h = 1, f = 1).
- Step: Householder QR of [J; sqrt(lambda) D] (reflector sign -sign(a_jj), 0 positive); D the running column-norm
  maximum; lambda from 1e-3, x0.1 on acceptance (floor 1e-12), x10 on rejection.
- THE decision: a trial is accepted iff its RSS is finite and STRICTLY below the current RSS (float32 words).
- Stop: relative RSS decrease <= rel_tol (converged), lambda > 1e10 (stationary), or max_it Jacobians.
- Positive parameters (e, f, ED50) fitted on the log scale; standard errors by the delta method from the undamped QR.

PBPK (`src/pharmadev/pbpk_bodies.mojo`): the model is a native parameterized system: the rate matrix is built per
subject from the physiology (entries formed in one fixed order; the cardiac output folded over the flows ascending;
every arterial outflow returns to the venous blood, so mass balance holds by construction) and handed to the pkpd
family's dosing engine (`src/pkpd/engine.mojo pk_subject_run`, called, not copied), whose BDF / RK45 step control,
accept-reject test, event handling and steady-state test are pinned there (`src/pkpd/ode_bodies.mojo`). The saturable
hepatic term is the engine's Michaelis-Menten term on the unbound liver concentration. One-bit growth: stays small;
step control can flip (a rejected step), which the pinned controller keeps the same on every column.

Growth of a one-bit difference: stays small, except where it flips the terminal-slope choice (a point count) or a
Tmax tie, which moves every extrapolated parameter: the pinned rules above keep those decisions the same on every
column.

## Comparison against the reference implementations (to be measured later; not run)

- `nca`: PKNCA 0.11 (`PKNCA.options(auc.method="lin up/log down", min.hl.points=3, adj.r.squared.factor=1e-4,
  allow.tmax.in.half.life=FALSE, first.tmax=TRUE)`, `conc.na="drop"`, `conc.blq` keep), single-dose intervals 0 to
  Inf, the parameters above; correctness to 1e-5 relative (float32), time against PKNCA on 10,000 subjects of 12
  samples. Also NonCompart's `sNCA` (`down="Log"`, `R2ADJ=0`, its adjusted-R^2 rule) for the subset it reports.
- `drm`: drc 3.0 `drm(y ~ x, curveid, fct = LL.4())` / `LL.5()` with `drmc(maxIt = 500, relTol = 1e-7)` and
  DoseFinding 1.1 `fitMod(..., model = "emax" / "sigEmax")` (unbounded); coefficients to 1e-4 relative and standard
  errors to 1e-3 (float32), time against drc on 10,000 curves of 8 doses.
- `pbpk_simulate`: the same 15-compartment model written in R with `deSolve::lsoda` (rtol 1e-8) as the correctness
  reference (1e-4 relative at the observation times), and PK-Sim / Open Systems Pharmacology with the same organ
  volumes, flows and Kp (perfusion-limited, no permeability terms) for the venous plasma curve; time against
  deSolve on 10,000 subjects.
- `bioequivalence`: PowerTOST's `CI.BE` / `pvalues.TOST` on the same point estimate and MSE, and an `lm` of the 2x2
  crossover (sequence, subject within sequence, period, treatment) for the estimate and MSE; agreement to 1e-12.
