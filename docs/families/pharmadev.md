# The drug-development family (`pharmadev`)

Lane nf-pharmadev, 2026-12-01. Plan: `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`, group 4 (pharma beyond
pharmacometrics). Public module: `mojolearn.pharmadev`.

| Method | Public name | Reference (names, defaults) | Where it runs |
|---|---|---|---|
| Non-compartmental analysis | `nca` | PKNCA (`pk.nca`, `auc.method`, `min.hl.points`, `adj.r.squared.factor`, `allow.tmax.in.half.life`, `first.tmax`) | GPU, one thread per subject; CPU column the same body |
| Average bioequivalence (TOST) | `bioequivalence` | PowerTOST (`theta1`, `theta2`, `alpha`, designs `2x2`, `paired`, `parallel`) | CPU only (host float64, small and final) |

## Pinned decisions (the family's rows of the paper's hazards table)

Non-compartmental analysis (`pharmadev/nca_bodies.mojo`):

- Tmax tie: the first time of the largest concentration (`first_tmax=True`; `>` on the stored words), or the last
  (`>=`).
- AUC / AUMC: one term per interval, then ONE pairwise (binary tree) sum over the interval index, the same order on
  every column. Interval rule: linear; lin up/log down (log iff c2 < c1 and c2 > 0); lin-log (log iff t1 >= Tmax,
  both positive and different).
- Terminal slope: every point count from `min_hl_points` to all positive points after Tmax; eligible iff
  lambda_z > 0; chosen = the most points among fits with adjusted R^2 >= best - `adj_r_squared_factor` (compared on
  the stored words). Sums folded from the last sample backwards, means first.
- Missing samples (NaN) skipped; negative or infinite concentrations and non-increasing times refused.

Bioequivalence (`pharmadev/be_bodies.mojo`): every sum over subjects is a pairwise tree fold in float64; logarithms
and exponentials through the portable float64 seams; t quantile and tails from `core/tails64.mojo`. The decision
`bioequivalent` is the log-scale interval inside [log theta1, log theta2], both bounds inclusive.

Growth of a one-bit difference: stays small, except where it flips the terminal-slope choice (a point count) or a
Tmax tie, which moves every extrapolated parameter: the pinned rules above keep those decisions the same on every
column.

## Comparison against the reference implementations (to be measured later; not run)

- `nca`: PKNCA 0.11 (`PKNCA.options(auc.method="lin up/log down", min.hl.points=3, adj.r.squared.factor=1e-4,
  allow.tmax.in.half.life=FALSE, first.tmax=TRUE)`, `conc.na="drop"`, `conc.blq` keep), single-dose intervals 0 to
  Inf, the parameters above; correctness to 1e-5 relative (float32), time against PKNCA on 10,000 subjects of 12
  samples. Also NonCompart's `sNCA` (`down="Log"`, `R2ADJ=0`, its adjusted-R^2 rule) for the subset it reports.
- `bioequivalence`: PowerTOST's `CI.BE` / `pvalues.TOST` on the same point estimate and MSE, and an `lm` of the 2x2
  crossover (sequence, subject within sequence, period, treatment) for the estimate and MSE; agreement to 1e-12.
