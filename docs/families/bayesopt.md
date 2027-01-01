# Bayesian optimization (`mojolearn.bayesopt`, `src/bayesopt/`)

The largest or least value of a costly function of a few variables: a Gaussian process is fitted to what was tried, an
acquisition function says how much each new point is worth, and its largest value is the next point. The names are
BoTorch's.

## Files

| File | What it holds |
|---|---|
| `words.mojo` | the arrays that stand for a model and an acquisition function, the frame of a column's words, the launches |
| `kernel.mojo` | Matérn 5/2 and RBF with their slopes, and the logarithm of the expected improvement, in float64 words |
| `fit_cells.mojo` | the likelihood, its gradient, the factor, one function a launch |
| `acq_cells.mojo` | the posterior, its pull, the acquisition functions, the samples |
| `volume_cells.mojo` | the acquisition functions of several outcomes: hypervolumes over boxes (`moo/box_body.mojo`), a random scalarization |
| `point_cells.mojo` | lists of points: a baseline's that count, the rows kept, a gradient put back, choices to avoid |
| `cells.mojo` | one unit of a launch: what a host task's turn and a device thread run |
| `column.mojo`, `host_run.mojo`, `device.mojo` | where the launches run |
| `search.mojo` | many bounded L-BFGS searches in one launch, over `optimize/min_body.mojo` in its asking form |
| `fit.mojo`, `acquire.mojo`, `loop.mojo` | the drivers: the fit; the posterior, the functions and their optimization; the ask / tell record |
| `admit.mojo`, `bayesopt_fn_entry.mojo` | the request and the C table |
| `model_pull_cells.mojo`, `model_pull.mojo` | the gradients in a model, in an acquisition function's array, and at the point where one is largest |
| `fit_pull_cells.mojo`, `fit_pull.mojo` | the gradient of a fit in its data: K's, and the implicit function of the fitted numbers |
| `rules_bayesopt.mojo` | the gradients inside a recorded program, rules 22540 to 22548 |

RBF, Matérn 5/2 and its slope are `core/stationary_forms.mojo`, one body that the float32 estimators of `gaussian_process/` call at their
own width.

## The process

With the variables in the unit box and each outcome at mean 0 and deviation 1, `K = s c(X, X) + v I = L L'` and

    log p(y) = -1/2 (y - mu)' K^-1 (y - mu) - 1/2 log |K| - n/2 log 2 pi,    mu = 1' K^-1 y / 1' K^-1 1.

`mu` makes the likelihood largest given the rest, so its own derivative is 0 and it adds nothing to the others':

    d log p / d theta = 1/2 tr((a a' - K^-1) dK / d theta),    a = K^-1 (y - mu).

The search is over the logarithms of the lengthscales and the noise. Their priors (Hvarfner, Hellsten and Nardi, 2024) are
log-normal: `log l ~ N(sqrt 2 + log(d) / 2, 3)`, `log v ~ N(-4, 1)`, and the scale is 1. With `prior=False` there are none and
the scale is sought too. The kernel is the squared exponential unless `covar_module='matern52'` asks for the other, as in BoTorch,
and `BayesOptimizer` and `bayes_opt` fit it as well. `input_transform='normalize'` is ours: BoTorch's default is None, but the
priors expect points in the unit box.

## The posterior and its pull

`v = L^-1 k(X, x)`, `w = L^-T v`; `mean = mu + k' a` and `C_ij = k(x_i, x_j) - v_i' v_j`. Given the derivatives `g` in the
means and `G` in the covariances,

    d / d x_i = sum_t [g_i a_t - sum_j (G_ij + G_ji) w_jt] d k(x_i, x_t) + sum_{j != i} (G_ij + G_ji) d k(x_i, x_j).

With `vb_i = -sum_j (G_ij + G_ji) v_j` and `kb_i = g_i a + L^-T vb_i` the gradients in `v_i` and in `k(X, x_i)`, the gradient in
`x_i` is `sum_t kb_it d k(x_i, x_t)` and the priors' part, and those in the model's numbers are read off the same two:
`sum_i vb_i k_i'` in `L^-1`, `sum_i g_i k_i` in `a`, minus the slopes in `x` in the training points.

## The gradient in the data

A gradient `Mb` in `M = L^-1`, `ab` in `a = K^-1 (y - mu)` and `mub` in `mu` goes to `K` as `-(M' Phi(Mb M') M)`,
`-(K^-1 ab) a'` and `-(mub' / 1'K^-1 1) (K^-1 1) a'`, evened, and to `y` as `K^-1 ab` and `(mub' / 1'K^-1 1) K^-1 1`, with
`mub' = mub - 1'K^-1 ab`. `K`'s goes on to the points, the lengthscales, the scale and the noise. The fitted numbers `t` stand where
the slope of the objective `f` is 0, so a gradient `b` in them is worth `d / de` of `f`'s gradient in the data at `t + e l`, with
`-H l = b`, `H` the second derivative of `f`. Both are central differences of exact gradients in float64, a step of 2^-12 in a
logarithm. The point where an acquisition function is largest is taken back the same way, in its variables.

## The acquisition functions

One point: with `u = (mean - best_f) / sigma`, `h(u) = phi(u) + u Phi(u)`: `PI = Phi(u)`, `EI = sigma h(u)`,
`log EI = log sigma + log h(u)`. Below -1, `h(u) = phi(u) (1 - a R(a))` with `a = -u` and Mills' ratio `R`, and past a
hundred the series `1/a^2 - 3/a^4 + 15/a^6 - 105/a^8` of the second factor. Outcome constraints multiply by the
probabilities of independent outcomes.

q points: `f = mean + L z`, `z` the normal quantiles of a scrambled Sobol sequence that stays the same. `L` is taken back
by `S = L^-T Phi(L' Lbar) L^-1`, `Phi` the lower triangle with half the diagonal. A baseline and the pending points are
the FRONT: their posterior, factor and samples are made once, and the q points' rows are appended to the factor, so a step
of a search costs `q F^2` and not `(q + F)^3`. A noisy expected improvement leaves out of the front the baseline's points that are
the best in none of its samples (`prune_baseline`); the array says which of the points given each of the front's is, so a gradient
comes back in the points given, 0 at those.

An outcome's bound counts in a sample by a step of `t`, its distance inside the bound over `eta`: the logistic function, or where
`fat`, `s(t) = c(-t)` for `t < 0` and `1 - c(t)` above, `c(a) = (2/3) / (1 + (a + 1/sqrt 3)^2)`. Of the tails of that shape this is the
one whose two halves meet at 1/2 with the same slope and with a second derivative of 0, so `s` is twice differentiable and falls as
`1 / t^2`.

Several outcomes: with the region above the reference point that the front does not dominate cut in boxes `[l, u]`, outcomes `f` add
`sum_boxes prod_k (min(f_k, u_k) - l_k)+`. Of one point the mean is a product of `EI(l_k) - EI(u_k)`; of q points it is a mean over samples of
the sum over their subsets, by inclusion and exclusion, `2^q` of them. The noisy form draws the front as well and makes boxes a sample.

The knowledge gradient of a point over a list of points: `E max_j (mean_j + C_xj z / sqrt(C_xx + v)) - max_j mean_j`.

## Hazards

- A covariance of points that coincide is singular: 1e-9 of the prior's variance is added to its diagonal before it is
  factored. A smaller number would leave a pivot to rounding where the noise is 1e-8 of the outcomes' variance.
- `L^-1` is kept, not `K^-1`: the variance is then a sum of squares taken from the prior's, and never below 0 by more than
  rounding.
- A factor's column is one launch; the pivot is worked out by every unit of it, so no launch waits for the diagonal.
- The searches are float32 and the values they are answered float64 rounded once. `EI` itself is flat to float32 where an
  improvement is unlikely; optimize its logarithm.
- An acquisition function's array holds whole numbers below 2^24 and a seed in two halves, so it survives float32, which is
  how a backward may hold it.
