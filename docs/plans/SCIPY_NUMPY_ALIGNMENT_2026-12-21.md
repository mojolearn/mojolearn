# Mojolearn against SciPy 1.18.1 and NumPy 2.5.3: the state on 2026-12-29

Current text only. The first reading (lanes w593 and w596, 2026-12-21), with its tasks T1 to T14, its counts, the plan of
L-BFGS-B with bounds and of HiGHS and the migration rows (now `docs/MIGRATION_0.9.2.md`), is in git:
`git show 37878d8620:docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md`. Notes in the code that cite a task (T3), a defect
"of part (b)" or a decision (D5) cite that text; the defects and decisions keep their numbers below. Its table,
`scipy_numpy_alignment_2026-12-21.tsv`, is the reading of 2026-12-21 and is not kept current:
`PROBED_ALIGNMENT_2026-12-29.tsv` (the families `scipy.*` and `scipy, numpy`) is.

The fixes named here are written; what has been compiled and run is in `OPEN_WORK_0.9.2.md`.

## (a) Final counts

| verdict | count | what |
|---|---|---|
| FIXED | 5 | `idctn`, `dstn`, `idstn` `orthogonalize` by name; `shgo`'s `sampling_method`; `fmin_l_bfgs_b`'s return |
| REFUSED in words | 7 | `NearestNDInterpolator` `tree_options`; `RegularGridInterpolator` `solver`, `solver_args`; `NonlinearConstraint` `finite_diff_jac_sparsity`; `check_finite` of the splines is accepted |
| OPEN | 0 | |
| BY DESIGN | 226 | below; and about 900 functions that are the methods of SciPy's objects for languages without objects |
| ARTEFACT | 378 | the program's reading: SciPy's objects taken apart, class methods, a ufunc's keywords |

Also fixed and not counted by the program: the return forms of the scalar root finders, `fsolve` and `leastsq`, and the
defaults of the univariate splines and `gaussian_kde`.

## (b) The differences

### The defects of 2026-12-21: each answers as SciPy or NumPy now

Another answer for the same call: 1 `bootstrap` (BCa, `paired=False`), 2 `permutation_test`'s exact test, 3 `solve` of a
singular matrix (`LinAlgError`), 4 the binary morphology's bool, 5 `fftshift` of any dtype, 6 `linprog` on NaN, 7
`convolve` and `correlate` of integers, 8 `rankdata`, 9 `qr`'s full Q, 10 `expm` of any order.
Code that stopped working: 11 `LinAlgError` is NumPy's class in Python, 12 `minimize` (SciPy's order, method rule, bounds,
options), 13 `cumsum` and `cumprod` of every dtype, 14 `fft` in SciPy's signature, 15 empty and stacked `linalg` input, 16
the `_periodic` and `_symmetric` windows, 17 `filtfilt(method='gust')` and two-sided `istft`, 18 `linalg`'s arguments, 19
`linprog(method='highs')`, the default, 20 and 21 the resampling functions and the module moves, 22 our own parameters by
name only, 23 `RandomStream`'s `dtype`, `out`, `axis`, 24 `lombscargle`'s complex answer, 25 bool in `special`, 26 the frozen
distributions, 27 `axes` of the morphology, 28 the docstrings, 29 the warnings.

### Forced

- **float32 arithmetic** in `linalg`, `fft`, the filters of `signal`, `sparse.csgraph` and the quasi-random points;
  each docstring says so. Visible: `linalg.cond` saturates near 1e7; an `lfilter` of high order with poles near the unit
  circle (use `sosfilt`); rank tests of values closer than 2^-24 relative see ties.
- `linalg.pinv`'s default `rtol` is `max(M, N)` times float32's eps for every input: the right cut for float32 values.
- **One order**: `cumsum` beyond 64 values, `cumprod`'s doubling tree and every fold run in one fixed order, so last bits
  differ from NumPy's. Subnormals are 0 in the float32 families.

### By design

- **Two references**: `medimg.label` follows scikit-image; `ndimage.label` is SciPy's.
- **The same answer on every run**: `rng=None` is a fixed seed; `RandomStream` is Philox4x32-10, so its distributions are
  the contract and never NumPy's numbers.
- **No function of the caller runs inside an operation**: an objective, a statistic or a density is a named one or a
  saved program; `rv_continuous` takes a program, not a subclass.
- **`seed` and `random_state` beside `rng`**: `rng` is SciPy's name; `bootstrap`, `permutation_test` and the
  quasi-random engines take the older one too. **`xp`** of the windows is not a choice here.
- **The exact derivative is used and nothing is printed**: `epsilon`, `disp`, `iprint` and their like default to None or 0.
- **`differential_evolution(updating='deferred')`**: a generation is evaluated at once.
- **Signs**: `qr`'s diagonal is not negative, `eigh`'s vectors have their largest entry positive, `svd` has one sign rule.
  A LAPACK driver's name is refused after SciPy's own checks. `eigh` refuses NaN with `check_finite=False` too.
- **Paths, not optima**: L-BFGS halves its step (Armijo) where SciPy runs More and Thuente's search; Nelder-Mead sorts equal
  values stably; `linprog` may end at another vertex of a degenerate problem than HiGHS.
- **Defects of SciPy 1.18.1 that are not copied**
  - `scipy.ndimage` (`SN` = scipy/ndimage): `axes` out of order with a footprint, structure or weights (`SN/_filters.py:528`
    against `:516`); `gaussian_gradient_magnitude(axes=)` (`:1242`), `gaussian_laplace(axes=)` (`:1129`); a sigma of 0 on a
    filtered axis and a box below 1 are refused; `iterations` below 1 whose images repeat is refused, where SciPy never
    returns (`SN/_morphology.py:293`); `distance_transform_edt` without a 0 answers +inf and -1; `fourier_uniform` and
    `fourier_ellipsoid` of size 0; NumPy's rule for NaN in the measurements with an index as without one, and -1 for a
    label that is not there; `label` refuses a structure that is not centrosymmetric; `watershed_ift` never crosses a row's
    end. Forms: `find_objects` answers arrays of (start, stop).
  - `scipy.integrate`: `cubature` over `(-inf, b]` reads the integrand where its own docstring says; `solve_bvp` answers
    status 2 on a NaN residual; QUADPACK's extrapolation without the mark in its table.
  - `interpolate.BarycentricInterpolator.add_xi` with an even number of nodes (`interpolate/_polyint.py:836`).
  - `stats.invwishart.entropy` beyond one dimension; `stats.qmc.PoissonDisk` from five dimensions on, whose search does not
    reach the radius.
- **Tie orders of our own**, where SciPy's documentation names none and compiled code decides (lane w762): the indices of
  `distance_transform_edt` (the first zero along the last axis, then the axis before it), `_bf` (the last zero in row-major
  order) and `_cdt` (the first in the structure's order); `watershed_ift` (positive markers last in first out, negative
  first in first out); `find_peaks(distance=)` (the later of two equal peaks).
- **Rules of our own in `interpolate`** (lanes w764, w764a): where a smoothing spline adds knots (the documented bound on
  the residual is kept); the grid on which `make_smoothing_spline` searches its score; the fixed order of
  `barycentric_interpolate`'s products; Schoenberg and Whitney's condition checked first in `make_lsq_spline`; nearest
  points on float32 coordinates, ties to the lower row.
- **`special.hyp2f1` at a real z above 1** (lane w769): the real part of the two values on either side of the cut.
- **`stats.qmc.MultivariateNormalQMC`** of a semidefinite covariance takes the Cholesky factor where SciPy takes the
  eigenvectors. `integrate.cubature` answers 'not_converged' at once where only rounding is left; `odeint` runs LSODA in
  float32, so its tolerances are at least ten roundings.

## (d) Decisions

D1 `linalg` follows SciPy; D2 `fft` follows SciPy; D3 a function lives in SciPy's module, no alias; D4 frozen
distributions; D5 one bf16 rounding (to nearest even, subnormals kept) under `linalg`; D6 the signal functions without a
SciPy counterpart stay; D7 `linprog`'s default is `'highs'`; D8 `RandomStream(seed=None)` is the fixed seed 0; D9 bool in
`special` and D10 empty `linalg` input answer as SciPy. None is open.

## (e) What reading could not settle

- HiGHS's own choice between its solvers is made in compiled code; its documented default for a linear program, the
  dual simplex, is what `'highs'` runs.
- The references of `stats.multipletests` and of the PyWavelets, MNE, astropy, osqp and pyriemann functions:
  `OTHER_REFERENCES_ALIGNMENT_2026-12-28.tsv` says which were read.
