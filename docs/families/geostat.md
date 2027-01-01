# Geostatistics (family `geostat`)

Lane nf-kriging, 2026-12-01. Plan group 5, row "Kriging (simple, ordinary, universal, co-kriging), variogram
fitting": CPU and GPU; a one-bit difference stays small; reuses the Gaussian-process family's Cholesky and solves.

## Methods

| Public name | Reference it follows | Where it runs |
|---|---|---|
| `vario_estimate`, `standard_bins` | GSTools `vario_estimate`, `standard_bins` | pair pass: GPU kernel (one row of pairs per thread) and the host cores, one body |
| `VariogramModel` (`fit`, `variogram`, `covariance`) | PyKrige's models and `_calculate_variogram_model` fit | host in every column (a few lags, three parameters: the documented host finish of a fit) |
| `OrdinaryKriging`, `UniversalKriging`, `OrdinaryKriging3D` | PyKrige | GPU and host: covariance, factor, solves, per-target finish |
| `SimpleKriging` | GSTools `krige.Simple` semantics, PyKrige's interface | as above |
| `execute(..., n_closest_points=k)` | PyKrige's moving window | GPU (one target per thread: neighbours, k x k factor, solves) and host |

Not done in this lane: co-kriging with a linear model of coregionalization (scope item 4).

## How it is computed

Covariance form: `C(h) = psill rho(h)` off the diagonal, `psill + nugget` on it. With the drift matrix `F` (none for
simple kriging, the constant for ordinary, constant + coordinates + specified columns for universal) and the Cholesky
factor `L` of the data covariance: `[G | u] = L^-1 [F | z]`, `beta = (G^T G)^-1 G^T u`, `r = u - G beta`; per
target `v = L^-1 c0`, estimate `offset + v.r + f0.beta`, variance `sill - v.v + |La^-1 (f0 - G^T v)|^2` (clamped at
0). The global factor is computed at the first global `execute` and kept on the estimator.

## Pinned decisions (rows for the paper's hazards table)

| Decision | Rule |
|---|---|
| Every sum over data points | fixed 32-ary tree: leaves of 32 ascending, then groups of 32 ascending (`tree_dot`, `tree_sum`) |
| Variogram pair sums | row i owns pairs (i, j > i), j ascending in leaves of 256, leaf totals added to the row in order; rows folded by the tree; counts are exact integers |
| Bin of a pair | half open `edges[b] <= h < edges[b + 1]`, bisection on exact compares; outside the edges: no bin |
| Direction of a pair | `|dx.u| >= cos(angles_tol) h` and, with a bandwidth, `h^2 - (dx.u)^2 <= bandwidth^2`; a pair may count for several directions |
| Neighbours | k nearest by squared distance, ties to the lowest data index (x_neighbors `knn_sq_item`, strict `<` insertion in index order) |
| Positive-definiteness | a pivot that is not > 0 stops the factor; the global system is refused with the order, a local system reports it per target (no ridge is added) |
| Variogram fit | Levenberg-Marquardt, forward-difference Jacobian (step 2^-10 max(|theta|, upper)), IRLS for soft_l1, accept on a strictly smaller objective (tie rejects), lambda /10 or x10, stop on decrease <= 2^-20 F or move <= 2^-20 or lambda > 2^30, at most 200 iterations |
| Exact values | a target at distance exactly 0 from a datum takes the total sill as covariance (PyKrige `exact_values=True`) |
| Variance | clamped at +0 ('hole-effect': as computed) |
| Arithmetic | float32; adds through `ftz`; products `identical_mul`; product-sums `identical_mul_add`; `identical_div`, `identical_sqrt`, `identical_exp`, `identical_log` (h^exponent), `identical_cos` / `identical_sin` (angles, anisotropy) |

No random numbers are drawn.

## Differences from the references (stated in the docstrings)

- float32 results; the reference libraries return float64.
- PyKrige's custom functions are refused; the default model is 'spherical' (PyKrige: 'linear').
- 'linear' and 'power' have no covariance: ordinary and universal kriging solve the positive-definite
  `k(x, y) = g(|x - o|) + g(|y - o|) - g(|x - y|) + c` in its place (o a data point, c > 0; both cancel where the
  weights sum to 1, so the answers are PyKrige's). Simple kriging and `VariogramModel.covariance` refuse them.
- 'hole-effect' is a covariance along one dimension only, so its data matrix can have a negative eigenvalue. As PyKrige
  does, the bordered system `[[C, F], [F^T, 0]]` is inverted once per fitted state (LU with row pivoting), or solved
  per target for a moving window; its kriging variance is returned unclamped.
- The fit is a pinned Levenberg-Marquardt, not scipy's trust-region-reflective: parameters can differ where the
  objective is flat.
- Matern: nu in {0.5, 1.5, 2.5} with `range` as the length scale (scikit-learn's form).
- `coordinates_type='geographic'` and `pseudo_inv=True` solve the bordered system for every model, as PyKrige does. The
  pseudo-inverse comes from the symmetric system's eigendecomposition, cut off at SciPy's rule with float32's epsilon.
  The moving window solves each target's own system and does not use it (PyKrige's does not either).
- `enable_statistics=True` reads the statistics from the one factor of the data covariance: the leading blocks of a
  Cholesky factor are the factors of the points before each point.
- Style 'masked' returns NaN in the cells left out.
- Refused by name: GSTools' sampling, latlon, masks, normalizers, trends, structured meshes; PyKrige's plotting, custom
  variogram functions and functional drifts (Python functions; give their values as a 'specified' drift), anisotropy
  with geographic coordinates.
- OrdinaryKriging3D's anisotropy is one matrix, diag(1, scaling_y, scaling_z) Rz Ry Rx, each R the rotation by minus its
  angle, applied about the middle of the data's bounding box to the data and to the targets.

## Comparison to run later (not run)

- Variogram: GSTools 1.6 `vario_estimate(pos, field, bin_edges)` with the same edges, estimator, direction,
  `angles_tol` and `bandwidth`; compare gamma and counts (counts must be equal).
- Fit: PyKrige 1.7 `OrdinaryKriging(..., nlags, weight)` `variogram_model_parameters` at the same nlags and weight;
  report parameter differences and the objective at both.
- Kriging: PyKrige 1.7 `OrdinaryKriging` / `UniversalKriging` with `variogram_parameters` given explicitly (so both
  arms use the same model), `exact_values=True`, `backend='vectorized'` (global) and `'loop'` with
  `n_closest_points` (local); GSTools `krige.Simple` with the same model and mean. Compare estimates and variances
  (float32 tolerance) and time the same grid.
