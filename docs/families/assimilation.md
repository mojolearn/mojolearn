# Data assimilation (`mojolearn.statespace`, `src/assimilation/`): the ensemble Kalman methods, 3D-Var and 4D-Var

Members of the state-estimation family beside `KalmanFilter`, `ExtendedKalmanFilter`, `UnscentedKalmanFilter` (`src/statespace/`) and
`seqmc.ParticleFilter` (`src/seqmc/`), with pykalman's parameter names.

| Public name | What it computes |
|---|---|
| `ensemble_kalman_filter` | the stochastic filter (`method='enkf'`, perturbed observations) and the symmetric transform (`'etkf'`) |
| `ensemble_kalman_smoother` | every step's members given all the observations |
| `ensemble_kalman_inversion` | parameters of a model from its answers, without its derivative |
| `ensemble_kalman_filter_vjp`, `ensemble_kalman_inversion_vjp` | the gradients, with the draws held |
| `gaspari_cohn` | the taper of a localization |
| `EnsembleKalmanFilter` | the filter and the smoother with their model held |
| `three_d_var`, `four_d_var` | the state of least cost between a background and the observations, at one step or over a window of a model |
| `four_d_var_vjp` | the gradients of both, by implicit differentiation |
| `four_d_var_cost` | the full cost at a control, with its gradient, for an optimizer |

## Files

| File | What it holds |
|---|---|
| `words.mojo` | the launches, the layout of a described sum, the streams of the draws |
| `cells.mojo` | one unit of a launch, on a host task and on a device thread |
| `table.mojo` | the matrix products of a call, said once by the driver and run by rows |
| `programs.mojo` | the caller's program at every member, and its reverse sweep; the replay of one that calls the library |
| `run.mojo` | the filter, the smoother, the inversion, the matrix roots |
| `pull.mojo` | the way back |
| `ensemble_fn_entry.mojo`, `function_rows_ensemble.mojo` | the request and the C table |
| `rules_ensemble.mojo` | the gradients inside a recorded program, rules 23640 to 23643 |
| `variational_words.mojo`, `variational_cells.mojo` | the variational methods' launches beside the family's, and their units |
| `variational_program.mojo` | a program's tangent, its adjoint and the derivative of its adjoint, at every member |
| `variational_sweep.mojo` | the control, the sweeps through a window, the conjugate gradients |
| `variational_chain.mojo`, `variational_chain_cells.mojo` | a step of the weak constraint by blocks, with the cells of `src/optimize/lsq_chain_cells.mojo` |
| `variational_run.mojo` | the steps, the cycles, the analysis' covariance, the way back |
| `variational_fn_entry.mojo`, `rules_variational.mojo` | the request and the C table; rules 23644 to 23646 |

## The analysis

With `S` the members' observations about their mean times `R^-1/2` (N rows), `d` the observation's own residual, and
`G = (N - 1) I + S S'`, every analysis is `x <- W x` over the members:

    enkf   W = I + C G^-1,  C = (d + e_i - s_i) . s_j        etkf   W = 1 w' + ((N - 1)^-1 G)^-1/2,  w = G^-1 S d

What is solved has the size of the ensemble. With a localization each number of the state has its own `W`, in which an observation's products
count by the taper; the draws by its root. The smoother multiplies the later steps' `W` once, from the last back. The inversion is the
same step with `R / h`; the lengths `h` of the data misfit controller add up to 1.

`G^-1/2` and the covariances' roots come from the coupled Newton iteration, products alone; the turns follow from the trace, since no
eigenvalue of `G` is below `N - 1`. The gradient of a root is the derivative of the same iteration along the gradient given, because the
derivative of a symmetric matrix's root is its own adjoint.

The gradient of an inversion goes through the lengths that the misfits chose: a length stands in its step as `sqrt(h)` before every whitened
number, and hands its gradient to the misfits' mean (`h = m / (2 mean)`), to their variance (`h = sqrt(m / (2 variance))`), or, where the last step
took what was left to the time 1, to every length before it. How many iterations there were, by the time or by `tol`, is held.

## The variational methods

The cost is least squares in a control `z`: `x_0 = xb + B^1/2 z`, with the ensemble's part `b sum_m X'_m o (L^1/2 a_m)` and the model's errors
`Q^1/2 e_k` behind it, so its background part is `|z|^2 / 2` and no inverse of `B` is made. 3D-Var is a window of one step. A step linearizes the
window and solves `(I + J' R^-1 J) d = -g` by conjugate gradients, a run of the tangent-linear and of the adjoint model each; `'newton'` adds the
programs' curvature, weighed by the adjoint. Many windows, and the directions of the analysis' covariance, go in step as rows of one launch set.

The weak constraint is multiple shooting with a penalty: `integrate.multiple_shooting` with `continuity='penalty'` has the same least cost where `B`,
`Q` and `R` are single numbers, and a verify test holds the two together. With a covariance the model's error is a weighted gap too:
`e_k = Q^-1/2 (s_k - M(s_(k-1)))`, so the costs are one cost in two sets of unknowns.

ONE ELIMINATION SERVES BOTH. In the states `s_k` the linearized window is a chain of blocks, and `variational_chain.mojo` solves it with the cells that
take a shooting fit's steps (`src/optimize/lsq_chain_cells.mojo`, one body over float32 and over float64 words): segment `k` has the share
`(F' Q^-1 F + its observations', -F' Q^-1; ., Q^-1)`, the first one `B^-1` too, `F` the model's matrix over the segment. It is taken with
`control_variable_transform=False`, `method='incremental'` and two segments or more, where the sizes say that it costs less than the products
(`variational_chain_pays`). What of the weak constraint does not fit the chain stays with the conjugate gradients:

- with the transform the control counts in `B^1/2` and `Q^1/2`; the chain asks for `B^-1` and `Q^-1`, and a singular `Q` or `B`, which is served, has none;
- an ensemble's part, a localization's and the numbers of `background_root` are in no segment and may be more than the state's;
- `'newton'` and the system of a gradient weigh the programs' second derivatives, which are made as products alone;
- the products of `covariance_directions` have a right side for every direction of a window, where a segment's share holds one;
- a program that calls the library is replayed in single precision, and would keep a tape for every column and step;
- a large state: `F` is `n` by `n` a segment, where a product is two sweeps.

What the two calls compute otherwise differs:

| | `multiple_shooting` | the weak constraint |
|---|---|---|
| unknowns | the segments' starts `s_k` | the errors `e_k`, with `s_k = M(s_(k-1)) + Q^1/2 e_k` |
| of `Q` | `Q^-1/2`, which a singular `Q` has not | `Q^1/2`; a model that is exact in some numbers of the state is served |
| of the model | the matrix of each segment's derivatives, `n (1 + n + args)` integrated numbers, at most 16384, so `n` of 127 at most | two sweeps of the program an iteration and no matrix, or by blocks a segment's matrix |
| a row of a gap | its slopes in `s_k` and one number, -1, for `s_(k+1)`; a whole `Q^-1/2` would make that `n` numbers | none |
| the model | a differential equation between two times | any step, which may be such an integration |
| words | float32 | float64 |

So a covariance handed to `multiple_shooting` would change the layout of its rows for every fit and still not serve a large state. What a fit there can
have already is a whole `Q`: with the unknown `u = Q^-1/2 y` in the program the gaps of `u` have the weight 1.

The way back solves one system with the exact second derivative, whatever the method was. With `e` the adjoint of the number asked less that of
the product along the solution, and `lam` the cost's own adjoint, the gradient in the background is `e`, in `B` `-sym(e lam')`, in `R` `sym(a c')`.

## A unit of its own

The filters with a covariance (`src/statespace/`) are in the unit `series`, beside the forecasters and the particle filter. These methods run on the
column of 64-bit words (`optimize/word_column.mojo`) and replay programs that call the library (`optimize/asked_programs.mojo`), neither of which
`series` compiles and both of which are the `stats` family's: under `src/statespace/` they would join two families' units and rebuild the
forecasters with every edit of an analysis. The public module is one, `mojolearn.statespace`.

## Hazards

- The work is float64 words everywhere. A program that calls functions of the library is replayed in float32.
- An additive inflation is `transition_covariance`; `inflation` multiplies the members' deviations, not their covariance.
- Draws are centred over the members, so `enkf` has `etkf`'s mean when both start from the same members.
- A local analysis is a matrix of `N^2` words for each number of the state; they run in ranges of 2^24 words. The smoother keeps all of them for
  every step: `T n N^2`.
- `transition_covariance` as a matrix may be singular, but a gradient is then refused: a root has no derivative at 0. The gradient in a variance 0 is
  infinite where the variance moves anything; inside a recorded program it is refused by name.
- `etkf` refuses members whose observations stand so far apart that the trace of `G` is over 1e13 times `N - 1`: float64 keeps too little of the
  smallest eigenvalue for its root. `enkf` solves and takes no root.
- Of a covariance matrix the mean of it and its transpose is read.
- What comes home on a GPU: one number a step with `etkf` (the turns are launches, which the host counts out); three an iteration of an inversion
  whose lengths the misfits choose or that `tol` may end, else the record of the misfits once; one for each covariance given.

- Variational: a program that calls the library keeps its Jacobians for a linearization where they hold at most 2^24 numbers, else each product
  is a replay. Its steps end at 1e-5 of the first slope, for its values are in single precision.
- `status` 2 is a cost that no step lowers: with a replayed model that is where single precision ends. A gradient asks for the least cost, and refuses
  an analysis that is not near it.
- What comes home on a GPU: one number a step, a length tried and an iteration of a linear system, and a window's record once.

## The extended and the unscented filter over programs

`transition_functions` and `observation_functions` of `ExtendedKalmanFilter` and `UnscentedKalmanFilter` are paths of saved programs of the state.
The built-in models' body (`src/statespace/nonlinear.mojo`) has a compile-time variant `UM` that evaluates them inside the unit; the
Jacobians are forward sweeps of the program, a column each. Inside a recorded program their answers carry gradients in the observations, as the
built-in models' do: the rule (`src/statespace/rules_filters.mojo`) asks the programs' values, Jacobians and the Jacobians' own slopes
(`src/optimize/rule_program_at.mojo`). A state's digest holds the SHA-256 of the two programs as they are lowered, not their paths.
