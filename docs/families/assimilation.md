# The ensemble Kalman methods (`mojolearn.statespace`, `src/assimilation/`)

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

## Hazards

- The work is float64 words everywhere. A program that calls functions of the library is replayed in float32.
- An additive inflation is `transition_covariance`; `inflation` multiplies the members' deviations, not their covariance.
- Draws are centred over the members, so `enkf` has `etkf`'s mean when both start from the same members.
- A local analysis is a matrix of `N^2` words for each number of the state; they run in ranges of 2^24 words. The smoother keeps all of them for
  every step: `T n N^2`.
- `transition_covariance` as a matrix may be singular, but then has no gradient: a root has no derivative at 0.
- What comes home on a GPU: one number a step with `etkf`, three an iteration of an inversion, one for each covariance given.

## The extended and the unscented filter over programs

`transition_functions` and `observation_functions` of `ExtendedKalmanFilter` and `UnscentedKalmanFilter` are paths of saved programs of the state.
The built-in models' body (`src/statespace/nonlinear.mojo`) has a compile-time variant `UM` that evaluates them inside the unit; the
Jacobians are forward sweeps of the program, a column each.
