# Variational inference (`mojolearn.infer`)

A law q(x; theta) of the latent sites x of a model p(y, x), fitted to the posterior p(x | y) by the gradient of a bound on log p(y). The names are those of
`numpyro.infer` and `numpyro.infer.autoguide`; what differs stands in one place, "Differences from NumPyro" below. Code: `src/vi/`; schema:
`src/core/schema/functions/infer.json`; verify tests: `src/core/schema/verify_lanes.d/infer_w1298.json`; the unit `vi`. Written, not compiled, not run.

| public name | what it answers |
|---|---|
| `infer.Model(log_density, support, ...)`: `log_joint` | the model: a saved program and its sites (`infer.make_model`, `infer.log_density`, `infer.log_density_and_grad`) |
| `infer.AutoNormal`, `AutoMultivariateNormal`, `AutoLowRankMultivariateNormal`, `AutoDelta`, `AutoLaplaceApproximation`: `sample_posterior`, `median`, `quantiles` | the guides (`infer.auto_normal` and so on, `infer.guide_sample_posterior`, `guide_median`, `guide_quantiles`) |
| `infer.Guide(model, sample, log_prob, init_params)` | a guide of the caller's two programs (`infer.make_guide`) |
| `infer.SVI(model, guide, optim, loss)`: `init`, `update`, `run`, `evaluate`, `get_params` | the training (`infer.svi_init` and so on, `infer.svi_evaluate_and_grad`) |
| `infer.elbo_loss`, `infer.elbo_value_and_grad` | the loss at given parameters, and its gradient |
| `infer.Predictive(program, posterior_samples)` | a program at samples of the sites (`infer.predictive`) |
| `infer.guide_vjp`, `infer.predictive_vjp`, `infer.svi_run_vjp` | what a recording Session runs backward |

## The model

A saved `mojolearn.ops` program of the latent sites, one input each, then of the data, that answers one log density. A site has a support, and x = T(u) maps
unconstrained numbers u to it (`vi/sites.mojo`, which states each map with log |dT/du|). A prior is a term of the program, a program of the sites alone
(`log_prior`), or declared: 'normal', or 'lognormal' for a positive site. The lognormal density of x is the normal one of u = log x over x, and the map's Jacobian
is x, so in u a declared prior is always the normal density alone.

SUBSAMPLED DATA. With `data_size` N and `subsample_size` B a step reads the rows pi(0), .., pi(B - 1) of a permutation pi of N that is drawn anew each step, and
log p(y | x) is multiplied by N / B. The two priors are not.

## The loss (`vi/cells.mojo`)

A particle s has noise e_s, u_s = g(theta, e_s), x_s = T(u_s), and f_s = (N / B) log p(y | x_s) + log p(x_s) + log |dT/du| - log q(u_s):

    Trace_ELBO            - mean of f_s
    TraceMeanField_ELBO   the same; the part of a site with a declared prior is KL(N(m, s^2), N(m0, s0^2)) = ((s/s0)^2 + ((m - m0)/s0)^2 - 1) / 2 - log(s/s0)
    RenyiELBO             - log mean exp((1 - a) f_s) / (1 - a)
    TraceGraph_ELBO       - mean of f_s, differentiated by the score function

Where q is the posterior, f_s = log p(y) for every draw: each loss is then minus the log evidence exactly, which is what the first verify test asks.

THE GRADIENT. With G_s = d log joint / du at u_s and weights w_s (1 / S, or for Renyi the shares exp((1 - a) f_s) / sum):

    AutoNormal       u = m + s e         m: - sum w G        s: - sum w G e - 1 / s
    full rank        u = m + L e         L_ij: - sum w G_i e_j - [i = j] / L_ii
    low rank         u = m + W e + D e'  with a = Sigma^-1 (u - m):
                                         W_ik: - sum w ((G + a)_i e_k - a_i (W' a)_k) - (Sigma^-1 W)_ik
                                         d_i:  - sum w ((G + a)_i e'_i - a_i^2 d_i) - (Sigma^-1)_ii d_i
    a caller's       the pull of the draw with G - d log q / dx, less d log q / d theta
    score function   - sum w (f_s - b_s) d log q / d theta, b_s the mean of the other particles' f

In the first two -log q(u) is e' e / 2 and the scale's logarithm, whatever theta is, so its part has no noise. b_s does not read particle s, so the last is without
bias; f_s - b_s is (f_s - mean f) S / (S - 1). One particle has no baseline.

The optimizer moves a scale by its logarithm: d/dlog s = s d/ds. The updates are PyTorch's (`sequence/opt_torch_body.mojo`): Adam, SGD, momentum;
'ClippedAdam' holds every number of the gradient within `clip_norm` first.

LOW RANK. Sigma = W W' + D^2 is d x d and never formed: M = I + W' D^-2 W is r x r and at least the identity, Sigma^-1 = D^-2 - D^-2 W M^-1 W' D^-2,
log det Sigma = 2 sum log d_i + log det M. Work a step n_particles d r + d r^2.

## The Laplace approximation (`vi/scale_cells.mojo`)

Trained as the mode of the log joint in u. P = minus the Hessian there; for a program that runs inside a launch column j is
J' H_x J e_j + (dJ e_j)' g_x + the curvature of log |J| and of the declared priors, H_x times a vector being the program's reverse pass differentiated along it; for a
replayed one it is the central difference of the exact gradient at u +- 2^-6 max(1, |u_j|), the mean of its two places. The scale is the lower L with L L' = P^-1: with J the
order of the rows turned and J P J = R R', L is the inverse of (J R J)'. P^-1 is not formed. A pivot that is not positive refuses the call: no maximum was
reached. With subsampled data P is that of the next step's minibatch.

## Where a step runs

Everything after the call has begun is launches on one queue: the parameters, the minibatch, the noise, the particles (a thread each), the gradient (a thread a
parameter), the optimizer (a thread a parameter). No word crosses the host between the first step and the last.

A PROGRAM INSIDE A LAUNCH, a thread a particle: one that calls no function of the library and has at most 4096 terms an instruction, taken together. A launch costs about
what one thread does in 4096 terms (`usermodel/stages.mojo` UM_RUN), and a replay costs every particle a launch an instruction at least, so such a program is never slower in one
thread than its replay, whatever the particles are. Any other is REPLAYED by a session over the whole device, with the session's own waits. The choice is made of the program's
size when the model is made, never of the device, so that every column makes the same words.

THE PARTICLES OF A REPLAYED PROGRAM go together, in one replay, where every input and the answer are one number and the session says that each operation treats the elements of its
arrays by themselves (a prior, a draw or a prediction of one number). A log density that sums over its data, or multiplies matrices, has no axis for the particles, and is replayed for
one after another.

THE DRAWS of a step are a function of the seed and of the step's number, both kept in the state (`randstreams/stream.mojo`): n updates, a run of n steps, and a run
gone on from a state make the same words. A step that `stable_update` does not take is not counted; it moves the seed on by one, so the next step draws anew,
and its loss is NaN. A call that is given parameters and a seed draws what step 1 draws.

THE STATE is 3 p + 3 float32 numbers: the p numbers moved, the two moments, the steps taken, and the seed's two halves, each a whole number below 2^24.

## Gradients in a recorded program

Rules 22700 to 22707 (`vi/rules_vi.mojo`): `elbo_loss` in params and args, `guide_sample_posterior`, `guide_median` and `guide_quantiles` in params, `svi_get_params` in the
state, `svi_evaluate` in the state and args, `predictive` in the samples (or params) and args, `log_density` in the sites and args. So `elbo_loss` can be the objective of
any optimizer of the library, and a training step of a larger program.

A RUN (rules 22708 and 22709: `svi_run` and `svi_update` in svi_state and args, by `infer.svi_run_vjp`; a run that began from `init_params` in args, the start held). The steps are made again with every state kept, then taken backward
(`vi/adjoint_cells.mojo`). A step is x' = O(x, m, v, g), g = dL/dx (x, y): the gradient that reaches g is t = (dO/dg)' of what reached the state after, by the optimizer's own
derivative, and it goes on into x as (d^2 L / dx^2) t and into y as (d^2 L / dy dx) t. Both products are the difference of L's exact gradients at x + h t and x - h t over 2 h, on the
step's own draws and rows, h t being 2^-6 of the largest number of x (at least of 1) at its largest: off by h^2 / 6 of the third derivative, and by float32's rounding over 2 h. A
step costs four evaluations of the gradient. `TraceGraph_ELBO` is refused: its gradient is not the derivative of the loss it answers, so the difference would be of the wrong matrix;
so is a gradient in the parameters of an `AutoLaplaceApproximation`, a third derivative of the model.

## Differences from NumPyro

| subject | NumPyro | here |
|---|---|---|
| the model and the guide | Python functions of `sample` statements | saved programs: a latent `sample` is an input with a support, an observed one a term of the density |
| `optim`, `loss` | objects | words, with their numbers as arguments of `SVI` |
| the parameters | a dictionary of arrays | one vector, in the order each guide states |
| `init_loc_fn` | a function; `init_to_uniform` draws the start | `init_loc`, numbers; None is the image of 0. No draw |
| `sample_posterior(rng_key, params, sample_shape=)` | a shape | `num_samples`, a count |
| `rng_key` | a key array | a whole number below 2^48 |
| `Predictive` | runs the model again | runs a program of the sites, the data and its own noise |
| a scale's transform | softplus or exp by the constraint | the logarithm |
| `run` | a progress bar, printed | nothing is printed |

REFUSED, in words: a function of the caller's language; 'TraceMeanField_ELBO' with a guide other than `AutoNormal`; 'TraceGraph_ELBO' with a guide whose draws have
derivatives, and the other losses with one whose draws have none; more than one particle for a guide that is one point; quantiles of a caller's guide; the loss of an
`AutoLaplaceApproximation` at given parameters; discrete latent sites, by NumPyro's names of their supports ('boolean', 'nonnegative_integer' and so on; they are not enumerated: sum
them out in the program, or draw them by a `Guide` with `reparameterized=False`); a mode that is no maximum; the
log density of a subsampled model.

BY HAND. y = (1, 2, 3) of N(mu, 1), mu of N(0, 1): the posterior is N(6/4, 1/4). y is N(0, I + 1 1'), whose determinant is 4 and whose inverse is I - 1 1' / 4, so
log p(y) = -(3 log 2 pi + log 4 + 14 - 9) / 2 = -5.9499628.

## References

D. Blei, A. Kucukelbir and J. McAuliffe, Variational Inference: A Review for Statisticians, JASA 112 (2017) 859-877; A. Kucukelbir, D. Tran, R. Ranganath, A. Gelman and
D. Blei, Automatic Differentiation Variational Inference, JMLR 18 (2017) 1-45; Y. Li and R. Turner, Renyi Divergence Variational Inference, NIPS 2016; Y. Burda, R. Grosse and
R. Salakhutdinov, Importance Weighted Autoencoders, ICLR 2016; R. Ranganath, S. Gerrish and D. Blei, Black Box Variational Inference, AISTATS 2014; the interface of
`numpyro.infer` (https://num.pyro.ai/en/stable/svi.html, https://num.pyro.ai/en/stable/autoguide.html).
