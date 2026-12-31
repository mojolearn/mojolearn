# Differences from the reference libraries

Mojolearn follows scikit-learn and SciPy in names, parameters, their order, what a call returns and what the
operation means mathematically. For explanations, spatial statistics, graph layers, forecasting and kriging it follows
the library named in the section's title. This page is for moving code from one of them: it lists where the same call
gives something else on purpose. Each row's name has the details in its own entry of the
[API reference](../api/index.rst).

## Rules that hold everywhere

| Subject | The reference | Mojolearn | Why |
|---|---|---|---|
| A call with no seed (`random_state=None`, `rng=None`, `seed=None`) | draws new numbers on every call | uses one fixed seed, so every run gives the same answer | the same bits on every run and every device |
| A splitter with no seed (`train_test_split`, shuffled `KFold` and `ShuffleSplit`, `ParameterSampler`, the conformal splitters) | draws a new split on every call | draws a new split on every call | a loop over an unseeded splitter should see different splits |
| The numbers a seed gives | NumPy's generators | Mojolearn's own counter-based stream | the same draws on the CPU and on every GPU |
| Precision of matrix, signal and optimization functions | the input's type, often float64 | float32 (complex64 for complex input) unless the entry says float64; float64 input is converted once | one arithmetic that every GPU has |
| Tolerances below float32's precision | taken as given | raised to the smallest the values can show | a smaller one could never be met |
| Order of a sum | whatever the library or the thread count gives | one fixed order | the same bits on every device |
| Signs and phases a decomposition leaves free | LAPACK's | one stated rule for each function | the same vectors on every device |
| A Python function given as a parameter (`metric`, `statistic`, `callback`, `kernel`) | called | the name of a built-in choice, or a saved program where the entry says so; a Python function is refused | a computation on a device never calls back into Python |
| `overwrite_a`, `overwrite_b` | may write the caller's array | accepted; the input is never written | the input stays as it was |
| Printing (`verbose`, `disp`, `iprint`) | prints progress | nothing is printed | results are read from the answer |

## What is refused, and in which words

A setting Mojolearn does not take is never ignored: the call raises an error that names what to pass instead.

| Name | The reference | Mojolearn's words | Why |
|---|---|---|---|
| `optimize.minimize`: a Python function as `fun` | calls it | "a Python function is never called during the solve" | a solve runs on the device without calling back |
| `metrics.consensus_score`: a Python function as `similarity` | calls it | "must be the str 'jaccard' (a Python callable is never called inside the library)" | no call back into Python |
| `special` functions: `where` | computes only the marked elements | "every element is computed; pass where=True and select the elements of the result" | one operation on whole arrays |
| `special` functions: `casting` | converts by NumPy's rules | "the result's dtype follows the arguments (float32, else float64); pass casting='same_kind'" | one type rule on every device |
| `linalg.lstsq`: `lapack_driver='gelsy'` | runs that routine | "pass lapack_driver=None, 'gelsd' or 'gelss'" | one method on every device |
| `linalg.eigh`, `eigvalsh`: `driver='gv'`, `'gvd'`, `'gvx'` | solve the generalized problem | "Leave driver None and reduce the problem with linalg.cholesky and linalg.solve_triangular" | the standard problem is the one computed |
| Estimators: a `RandomState` object as `random_state` | draws from it | "random_state must be None or a nonnegative int (a RandomState object is refused: draws come from the library's own counter-based generator)" | the same draws on every device |
| `utils.random.sample_without_replacement`: `method='pool'` | another way to draw | "the draw is made one way, by place in the random stream, on every device; pass method='auto'" | the same draw on every device |
| `cluster.kmeans_plusplus`: `n_local_trials` | any count | "each pick keeps the best of 2 + int(log(n_clusters)) candidates, scikit-learn's default" | scikit-learn's default is the one served |
| `cluster.estimate_bandwidth`: `n_samples` | reads a random part of the rows | "every row is read"; "pass the rows to estimate from as X" | no hidden sampling |

## scikit-learn

| Name | scikit-learn | Mojolearn | Why |
|---|---|---|---|
| `PCA`, `TruncatedSVD`, `decomposition.randomized_svd`, `utils.extmath.randomized_range_finder`: power iteration normalizer `'auto'` | no normalization up to 2 power iterations, LU after | QR at every power iteration | more accurate |
| `GradientBoostingClassifier`, `GradientBoostingRegressor`: `subsample` | draws exactly that fraction of the rows | keeps each row with that probability | each row is decided alone, in parallel |
| `GradientBoostingClassifier`, `GradientBoostingRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`: `max_features` | draws the features at every split | draws them once per tree | the draw does not depend on the order of the splits |
| `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`: the 10000 training rows a scorer reads of a larger fit | drawn by NumPy's generator from `random_state` | drawn by the library's own seeded generator, with the same share of each class | the same rows on every device |
| `GradientBoostingClassifier`, `GradientBoostingRegressor`: `train_score_` with `subsample` below 1 | over the rows the tree was fitted on | over every training row | one measure for every stage |
| `DecisionTreeClassifier`, `DecisionTreeRegressor`: thresholds of `splitter='best'` | the middle of two neighbouring values | the edge of a quantile bin, one of the feature's own values | splits are searched over the bins |
| `LinearSVC`, `LinearSVR`: `intercept_scaling` | a positive number | also `None`, which leaves the intercept without a penalty | the limit scikit-learn approaches as the value grows |
| `Ridge`, `RidgeClassifier`: `solver='lbfgs'` with `positive=True` | L-BFGS-B, stopped by its tolerance | the same problem solved exactly by an active-set method | the exact minimizer to float32 |
| `GaussianProcessRegressor`: `alpha` | 1e-10 | 2**-20, about 9.5e-7 | 1e-10 added to a float32 diagonal near 1 is lost |
| `gaussian_process.kernels.PairwiseKernel`: gradient for `gamma` | a finite difference | exact | more accurate |
| `HalvingGridSearchCV`, `HalvingRandomSearchCV`: `n_required_iterations_`, `n_possible_iterations_` | a floating-point logarithm, which can fall one short at an exact power | counted in whole numbers | exact |
| `TSNE`: `min_grad_norm`, `n_iter_without_progress` | may stop early | runs `max_iter` steps; only the default values are taken | the same number of steps on every device |
| `MissingIndicator` | answers bool | answers float32 | the type every Mojolearn transformer answers |
| `AgglomerativeClustering`, `FeatureAgglomeration`: `linkage_matrix_` | no such attribute | SciPy's linkage matrix of the merges | an addition: it can be drawn or cut directly |
| `FeatureAgglomeration`: `pooling_func` | a Python function | `'mean'`, `'median'`, `'max'` or `'min'` | no call back into Python |
| `sort_graph_by_row_values` | may sort the graph in place, and warns for an unsorted one | always a new matrix, no warning | the input stays as it was |
| `LinearSVC` with `loss='hinge'`, `LinearSVR` with `loss='epsilon_insensitive'` | the dual solved one row at a time | the primal solved with the loss's corner rounded over a width of 2**-12 | every row is computed in parallel; the mean loss is within 1.3e-4 of the exact one |
| Linear models of a sparse X, but `LogisticRegression`, `LinearSVC` and `LinearSVR` | solved on the stored entries | made dense once, then solved as a dense X; refused above 2^31 - 1 places | the same answer as for the dense matrix |
| `SGDClassifier`, `SGDRegressor`, `SGDOneClassSVM`, `Perceptron`, `PassiveAggressiveClassifier`, `PassiveAggressiveRegressor` of a sparse X: the intercept | moved by a hundredth of the step | moved by the whole step, as for a dense X | the same answer as for the dense matrix |
| `FunctionTransformer`: `feature_names_out=None` | has no `get_feature_names_out` | returns the input names, as with 'one-to-one' | the functions served keep the columns one to one |

## scipy.stats

| Name | SciPy | Mojolearn | Why |
|---|---|---|---|
| `stats.irwinhall.fit` | raises `NotImplementedError` | estimates the parameters by maximum likelihood | an addition |
| `stats.kstwo` | chooses among several approximations by `n` and `x` | exact up to `n` = 140, and beyond where `n z^(3/2)` is at most 1.4 or in the upper tail; elsewhere an expansion with an error of the order 1 / `n`^2 | one stated rule on every device |
| `stats.t.mean` and `stats.t.stats` at `df` of 1 or less | the mean is `inf` | the mean is `nan` | the mean does not exist there; `stats.cauchy`, the same law at `df` = 1, answers `nan` in both libraries |
| `stats.invwishart.entropy` | subtracts one log 2 for every dimension `d` | subtracts `d` of them | the value of the formula |
| `stats.foldcauchy.entropy` | integrates numerically | the closed form | exact |
| `stats.multivariate_t`, singular shape matrix | keeps the full dimension in the constant | the density on the subspace the matrix spans, with its rank | a density that integrates to 1 |
| `stats.bayes_mvs`, `stats.mvsdist` | normal laws above 1,000 values | the posteriors themselves at every size | exact |
| `stats.bootstrap`, `stats.permutation_test`, `stats.monte_carlo_test`, `stats.power` | call a Python function for the statistic or the test | take the name of a built-in one, or a saved `mojolearn.ops` program (`optimize.UserObjective`) | no call back into Python |
| `sparse.expand_dims` | takes an array of any number of axes | takes a vector | a sparse matrix has two axes |
| `sparse.get_index_dtype` | returns a NumPy type | returns `"int32"` or `"int64"` | one answer in every language |
| `stats.cramervonmises`, `stats.kstest` | take a distribution function to call | take a distribution's name and its parameters | no call back into Python |
| `stats.fisher_exact`, tables larger than 2 by 2 | draws new random tables on every call | draws them from a fixed seed | the same answer on every run |
| `stats.levy_stable` | the parameterization is an attribute of the distribution | an argument of each call | no setting shared by other calls |
| `stats.trimboth`, `stats.trim1` | leave the order of the kept values open | ascending | one answer on every device |

## scipy.optimize

| Name | SciPy | Mojolearn | Why |
|---|---|---|---|
| `optimize.minimize`, `root`, `least_squares`, `curve_fit` and the other solvers: derivatives | finite differences when none are given | the exact derivatives of the saved program | more accurate |
| `optimize.differential_evolution`: `updating` | `'immediate'` | `'deferred'` | evaluates a whole generation at once |
| `optimize.shgo`: local method without constraints | SLSQP | L-BFGS-B | suited to problems with bounds only |
| `optimize.basinhopping` | the local search's settings go in `minimizer_kwargs` | they are arguments of the function | plain values |
| `optimize.direct` | divides a side until float64 is used up | at most 14 times | a finer division has no float32 value |
| `optimize.newton` with an array of starts | iterates until every start has converged | each start stops when it has converged | no extra steps |
| `optimize.Bounds`, `optimize.LinearConstraint` | an object | the array of its bounds or rows | plain arrays |
| `optimize.linprog`: `method='highs'` | HiGHS | Mojolearn's dual simplex method | the same bits on every device |

## scipy.linalg and scipy.sparse.linalg

| Name | SciPy | Mojolearn | Why |
|---|---|---|---|
| `linalg.svd`, `null_space`: `lapack_driver` | runs the LAPACK routine it names | every word runs one Jacobi method | one decomposition on every device |
| `linalg.eigh`, `eigvalsh`: `driver` | runs the LAPACK routine it names | every word runs one Jacobi method; `'gv'`, `'gvd'`, `'gvx'` and the generalized problem are refused | one decomposition on every device |
| `linalg.lstsq`: `lapack_driver` | `'gelsd'`, `'gelss'` or `'gelsy'` | `'gelsd'` and `'gelss'` run one SVD method; `'gelsy'` is refused | one method on every device |
| `linalg.solve`, `inv`: `assume_a='sym'` or `'her'` | a symmetric factorization | LU of the mirrored matrix | one factorization on every device |
| `linalg.expm`, an infinity or NaN | an answer of NaN | refused with `ValueError` | an early message |
| `linalg.lu_factor` | also takes a rectangular matrix | a square matrix; `linalg.lu` takes a rectangular one | the factor is made for `lu_solve` |
| `linalg.qr_update`, `qr_insert`, `qr_delete` | the signs follow the rotations | the diagonal of R is not negative | the rule `linalg.qr` follows |
| `linalg.rsf2csf` | keeps a real matrix real where it can | always complex64 | one type for every input |
| `linalg.funm` | calls a Python function on the eigenvalues | takes the function's name | no call back into Python |
| `linalg.slogdet`, `linalg.cond` | only in NumPy | offered here with NumPy's arguments | an addition |
| `sparse.linalg.cg`, `gmres`, `bicgstab` and the other iterative solvers: `M` | a matrix or an operator that calls a function | a matrix, a `LinearOperator`, or `preconditioner='jacobi'` | no call back into Python |
| `sparse.linalg.LinearOperator`: `matvec`, `rmatvec` | Python functions | saved programs of `mojolearn.ops` | the products run on the device inside the solve, with no call back into Python |
| `sparse.linalg.eigsh`, `eigs`, `svds`: start vector | random when none is given | fixed when none is given | the same answer on every run |
| `sparse.linalg.tfqmr` with `M` | mixes preconditioning from both sides, right only for an `M` that commutes with `A` | applied on the right | solves `A x = b` for every `M` |
| `sparse.linalg.spilu`: what `drop_rule` drops | SuperLU's own rule | a rule modelled on it, so the entries kept can differ | the same factor on every device |
| `sparse.linalg.factorized` | a function that solves | the factorization, for `splu_solve` | an object every language can hold |

## scipy.integrate, scipy.interpolate and scipy.signal

| Name | SciPy | Mojolearn | Why |
|---|---|---|---|
| `integrate.solve_ivp`, `integrate.ode`: `rtol` | any above float64's limit | at least 1.2e-5 | the finest float32 values can show |
| `integrate.odeint`: `mxstep=0` | stops after 500 steps | no limit | a long interval finishes |
| `integrate.qmc_quad` with a `PoissonDisk` that has no room for the points | adds up fewer points | raises `ValueError` | the answer is for the points asked for |
| `integrate.solve_bvp`: `sol` | an object to call | the spline's coefficients and nodes, for `interpolate.PPoly` | plain arrays |
| `interpolate.make_splprep` | returns the spline and `u` | returns the knots, the coefficients, the degree and `u` | plain arrays |
| `interpolate.spalde` at several points | a list of arrays | one array | one shape |
| `signal.ShortTimeFFT.istft` from a negative `k0` | leaves out slices before the start | sums every slice over the samples | a sample does not depend on `k0` |
| `signal.freqresp` of four matrices | uses the roots of the transfer function | solves the system at each frequency | keeps its digits for many states |

## scipy.ndimage

| Name | SciPy | Mojolearn | Why |
|---|---|---|---|
| `ndimage.generic_filter`, `generic_filter1d`, `vectorized_filter`: `function`; `generic_laplace`: `derivative2`; `geometric_transform`: `mapping`; `labeled_comprehension`: `func` | a Python function | a saved `mojolearn.ops` program in an `optimize.UserObjective` | no call back into Python; the same bits on every device |
| The same functions: `extra_arguments`, `extra_keywords` | any objects | numbers for the program's further inputs; `extra_keywords` must be `None` | a program has no keywords |
| `ndimage.generic_filter1d` | the function writes the filtered line into its second argument | the program answers the filtered line | a program has no argument to write |
| `ndimage.vectorized_filter` | calls the function on all the windows with `axis=`, which places several values where it likes | the program takes one window; several values are the answer's last axis | the windows run side by side on the device |
| `ndimage.vectorized_filter`: `mode='grid-mirror'` | continues the array as `'mirror'` does | as `'reflect'` does, as every other filter of SciPy's | one meaning for one name |
| `ndimage.generic_laplace`: `mode`, `cval` | always handed to the function | handed to a program with two inputs for them after the axis; refused for one without | a setting is never ignored |
| `ndimage.labeled_comprehension` without `labels` or `index` | the function's own type | `out_dtype` | the type asked for |
| `ndimage.labeled_comprehension`: an answer an integer `out_dtype` does not hold (NaN, too large, negative for an unsigned type) | a value that depends on the machine | refused | the same answer on every device |
| The filters of an integer input | rounded back to the input's type | float32 | the fraction is kept |

## scipy.special and scipy.spatial

| Name | SciPy | Mojolearn | Why |
|---|---|---|---|
| `special.sindg`, `cosdg`, `tandg`, `cotdg` above 1e14 | 0 | the angle reduced exactly | exact |
| `special.stirling2`, `exact=False` | an approximation for `N` above 50 | right to a few units of the last place at every `N` | more accurate |
| `stats.qmc.Sobol` | float64 points of `bits` bits | float32 points of 24 bits | the same points on every device |
| `stats.qmc.PoissonDisk.random` after the box is full | adds a point without checking its distance | returns fewer points | every pair of points keeps the radius |
| `cluster.hierarchy.to_tree` | one linked object per node | one object whose arrays hold every node | an object every language can hold |

## shap

| Name | shap | Mojolearn | Why |
|---|---|---|---|
| `KernelExplainer`, `PermutationExplainer` of a model whose answer for a row depends on the other rows of the call (a hidden Markov model, a `DummyClassifier` that draws) | the background rows of many feature coalitions are stacked in one call | each coalition's background rows are a call of their own | a coalition's value does not follow the coalitions evaluated before it |
| `KernelExplainer.shap_values`: `l1_reg` | keeps at most 10 features by default | `'auto'`, the default, gives every feature its value; `'num_features(k)'`, `'aic'`, `'bic'` and a penalty select as shap does | no feature is dropped unless asked |

## Squidpy

| Name | Squidpy | Mojolearn | Why |
|---|---|---|---|
| `ripley`: `mode='F'` | draws another random sample for each cluster and measures the simulations from the last one | one random sample for every cluster and simulation | a cluster's curve does not depend on the clusters before it |
| `ripley`: `metric` of `mode='L'` | a metric scikit-learn's `KDTree` has | those and the other metrics but `'haversine'` | the pairs are counted without a tree |
| `ripley`: the seed | `rng` (`seed` is its older name) | `seed` | one name for every seed that is a number |
| `ripley`: tables | long data frames | arrays, one row a cluster or simulation and one column a radius | plain arrays |

## PyTorch Geometric

| Name | PyTorch Geometric | Mojolearn | Why |
|---|---|---|---|
| `GCNConv`: `improved=True` over edges without weights | the added self loops weigh 1 for an edge list, 2 for a sparse matrix | they weigh 2 | one answer for one graph, the option's own definition, A + 2I |
| `GCNConv.cached` set to `False` after a forward that kept its graph | the kept graph stays in use | each forward uses its own edges | the layer does what its setting says |
| `SAGEConv(aggr='lstm')`: the order of a node's neighbours | the order of the edges, which must be sorted | ascending node number, for edges in any order | the same answer for the same graph |
| `SAGEConv`: `cached` | no such parameter | keeps the graph of the first forward | the same option on both graph layers |

## statsforecast

| Name | statsforecast | Mojolearn | Why |
|---|---|---|---|
| The theta models: `level` | quantiles of 200 simulated paths | the exact normal interval of the model | no sampling error, and an interval centred on the forecast |
| `ETS`: `level` of a model with a season | bounds that can differ from the published variances; with an additive error they depend on the horizon asked for | the variances of Hyndman, Koehler, Ord and Snyder, *Forecasting with Exponential Smoothing*, chapter 6 | a step's interval is the same whatever the horizon |
| `ETS`: `level` of a model whose trend multiplies | quantiles of simulated paths | quantiles of 5000 simulated paths, their random numbers fixed | the same interval on every run and on every device |
| The Croston models: `h` above the calibrated steps | with one calibrated step, its errors serve every step; otherwise an error | refused | an interval is calibrated for its own step |
| The Croston models: fitted values before the first positive observation of a series with negative ones | depend on whether a positive observation follows | the forecast from the observations before each step | a fitted value does not use later observations |

## PyKrige

| Name | PyKrige | Mojolearn | Why |
|---|---|---|---|
| The kriging classes: anisotropy with `coordinates_type='geographic'` | a warning, and the anisotropy is dropped | refused | a setting is never ignored |
| `UniversalKriging`: `external_drift_x`, `external_drift_y` in decreasing order | the grid's end values are used between any two nodes | refused | the drift at a point is that of the grid cell around it |
| The kriging classes: `enable_statistics=True` with two equal points, no nugget and `pseudo_inv=False` | the solver's error or an answer to a singular system | refused, naming the nugget and `pseudo_inv` | the same answer on every device |
| `execute('masked', ...)` | masked arrays | masked arrays in Python, NaN in the cells left out elsewhere | other languages have no masked arrays |

## Prophet

| Name | Prophet | Mojolearn | Why |
|---|---|---|---|
| `ProphetForecaster`: `cap` or `floor` with a linear or flat trend | ignored | refused | a setting is never ignored |
| `ProphetForecaster.predict`: `floor` for a model fitted without one | ignored | refused | a setting is never ignored |
