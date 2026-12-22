# Moving from 0.9.1 to 0.9.2

Names that moved, behaviours that changed and what to change in your code. One row per change.

## Parameters of the scikit-learn estimators

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
|---|---|---|
| `monotonic_cst` other than None raised `NotImplementedError` (`DecisionTree*`, `RandomForest*`) | the trees are grown under the constraints, scikit-learn's rule (rejected splits, bounds, clipped leaves); refused for multiclass classification, several outputs, `splitter='random'` and `ccp_alpha > 0`; `ExtraTrees*` still refuse it. The children's values are compared in float32, so a split whose children's values tie within float32 rounding may be judged differently from scikit-learn's float64 | nothing |
| `ccp_alpha` other than 0.0 raised `NotImplementedError` (`DecisionTree*`, `RandomForest*`, `ExtraTrees*`) | each tree is pruned by minimal cost-complexity pruning, scikit-learn's rule; one output, `criterion='squared_error'` for a regressor; `RandomForest*` refuses `oob_score=True` with it. The pruning's sums run in this library's node order, so the words are ours on every device, not scikit-learn's bit for bit | nothing |
| parsnip `decision_tree(cost_complexity)` other than 0 was refused | it is `ccp_alpha` (on the scale of the weighted impurity, not rpart's `cp`) | rescale a `cost_complexity` tuned for rpart |
| `Nystroem(kernel_params=...)` raised `NotImplementedError` | its `gamma`, `degree` and `coef0` are used where the parameter of that name is None | nothing |
| `kernel_params` (`KernelRidge`, `KernelPCA`, `SpectralClustering`), `degree` and `coef0` (`SpectralClustering`) other than their defaults were refused | accepted; as in scikit-learn they change nothing for the named kernels and affinities offered | nothing |
| `Lasso(precompute=True)`, `ElasticNet(precompute=True)` raised `NotImplementedError`; the default was False | True: the Gram-matrix coordinate descent for up to 256 features (a wider `X` raises `NotImplementedError`); False: never the Gram matrix, as in scikit-learn; the default is now 'auto' (the fit's size rule, the route every fit took before; scikit-learn's default is False) | nothing, unless code read `get_params()['precompute']` and expected False |
| `Lasso(positive=True)`, `ElasticNet(positive=True)` raised `NotImplementedError` | the coefficients are forced positive, by scikit-learn's rule | nothing |
| `Lasso(warm_start=True)`, `ElasticNet(warm_start=True)` raised `NotImplementedError` | a refit starts from the fitted `coef_` (zero before the first fit); a refit on another number of features raises `ValueError` | nothing |
| `MultiTaskElasticNet(warm_start=True)`, `MultiTaskLasso(warm_start=True)` raised `NotImplementedError` | a refit starts from the fitted `coef_`; another number of features or targets raises `ValueError` | nothing |
| `QNRegressor(warm_start=True)` raised `NotImplementedError` at construction | a refit starts from the fitted coefficients and intercept; another number of features raises `ValueError` | nothing |
| `LogisticRegression(warm_start=True)` refitted on another number of features or classes started from zero | raises `ValueError` ("Initialization coef is of shape ..."), as scikit-learn does | fit with `warm_start=False`, or a new estimator, when the shape changes |
| `LogisticRegression(warm_start=True)`, `QNRegressor(warm_start=True)` refitted after a `fit_intercept` change started from zero | the fitted coefficients start the refit (the intercept at the previous `intercept_`, zero, or dropped), as scikit-learn does | nothing |
| `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`, `HuberRegressor` with `warm_start=True` raised `NotImplementedError` | a refit starts from the fitted `coef_` and `intercept_` (Huber: and `scale_`); another number of features raises `ValueError` | nothing |
| `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor`, `RandomTreesEmbedding` with `warm_start=True` raised `NotImplementedError` | a refit keeps the fitted trees and grows `n_estimators - len(estimators_)` more; fewer raises scikit-learn's `ValueError`, the same count warns and fits nothing. THE SEED RULE: tree k's draws depend only on `random_state` and k, so warm fits to N trees give the forest a cold fit to N gives, word for word. scikit-learn reaches the same with an int `random_state` by drawing `len(estimators_)` seeds from a fresh `RandomState` before the new trees; with a `RandomState` instance as `random_state` its warm and cold forests differ, here an instance is not taken (`random_state` is an int or None, None meaning 0) | nothing; a refit on another number of features, classes or outputs, `oob_score=True` while adding trees to a `RandomForest*`, and a forest made from its arrays (or loaded from a model file written before this version, which keeps no importance accumulator) are refused: fit with `warm_start=False`. A forest saved and loaded by this version grows like a fitted one; its model file holds one more optional member, `importance_accumulator` (one float64 a feature) |
| `ExtraTreesClassifier`, `ExtraTreesRegressor` showed no fit warnings | their fit warnings reach the caller (the partial out-of-bag warning, the warm start's) | nothing |
| `verbose` other than its default raised `NotImplementedError` (forests, extra trees, isolation forest, `RandomTreesEmbedding`, gradient and histogram boosting, `SVC`, `SVR`, the MLPs, voting, stacking, bagging and one-vs-rest ensembles, `FeatureUnion`, `ColumnTransformer`, `Pipeline`, `ARIMA`, the HMMs, `ParticleFilter`, the krigings) | accepted; nothing is printed and the result is the same | nothing |
| `n_jobs` other than None raised `NotImplementedError` (forests, extra trees, isolation forest, `RandomTreesEmbedding`, `GaussianProcessClassifier`) | accepted; the result does not depend on it | nothing |
| `copy_X=False` (`Lasso`, `ElasticNet`), `copy_X_train=False` (the Gaussian processes) raised `NotImplementedError` | accepted; the caller's array is never written and the model keeps its own copy | nothing |
| `memory=` other than None (`Pipeline`, `AgglomerativeClustering`) raised `NotImplementedError` | accepted; nothing is cached and the result is the same | nothing |
| `show_progress=True` (`CoxPHFitter.fit`, `CoxTimeVaryingFitter.fit`) was refused | accepted; nothing is printed | nothing |
| `KernelDensity(atol=, rtol=, breadth_first=, leaf_size=)` other than the defaults were refused | accepted and range-checked as scikit-learn (`atol`, `rtol` >= 0, `leaf_size` >= 1); the estimate is exact | nothing |

## Neural networks

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
|---|---|---|
| `Sequential.parameters()` / `named_parameters()` returned copies; an optimizer given them changed nothing in the model | they name the model's own parameters: an optimizer given them (`optim.Adam(model.parameters())`) updates the model at each `step`; iterating them yields read-only copies | nothing for PyTorch-style code, which now trains the model; code that stepped the copies and loaded them back with `load_state_dict` can drop the load; code that writes into the iterated arrays copies them first (`a.copy()`) |
| a writable copy from `parameters()` given to an optimizer as an array was stepped | an array the optimizer writes in place that is read-only raises `ValueError` | give the optimizer `model.parameters()` itself |
| `parameters()` / `named_parameters()` took no arguments | `parameters(recurse=True)`, `named_parameters(prefix='', recurse=True, remove_duplicate=True)` as PyTorch | nothing |
| every language: an optimizer was constructed over arrays only | the construction keyword `module=model` makes it step a Sequential's own parameters in place (Python's `Adam(model.parameters())` sends it) | give `module=model` where the model's weights are to be trained; pass the gradient as one flat vector in the model's parameter order, as `loss_and_grads` returns it |
| `Sequential.compile(ignore_index=None)` (None meant -100) | `compile(ignore_index=-100)`, PyTorch's default; None still reads as -100 | nothing |
| `Sequential.compile(weight=...)` was an unknown keyword | `weight=` is PyTorch's per-class weight of `cross_entropy` and `nll` (the weighted mean over the kept targets' weights); any other loss refuses it | nothing; give one weight per class in the order of `classes_` |
| `Session.linear(x, weight, bias)` took the weight as `(inputs, outputs)` (`x @ weight`) | it takes PyTorch's `(out_features, in_features)` weight (`x @ weight.T`, as `torch.nn.functional.linear`) | give `W.T` where the old code built an `(inputs, outputs)` weight; a PyTorch weight is given as it is (and `Session.load_weights` loads it without `"transpose"`) |
| `Session.multihead_attention` took `in_proj_weight` `(E, 3E)` and `out_proj_weight` in the `(in, out)` layout; cross-attention's pair `(E, E)`, `(kdim, 2E)` | PyTorch's layouts: `in_proj_weight` `(3E, E)` (rows query, key, value), `out_proj_weight` `(E, E)` as `out_proj.weight`; the pair `(E, E)`, `(2E, kdim)` | give a `torch.nn.MultiheadAttention`'s `in_proj_weight` and `out_proj.weight` as they are; transpose weights built in the old layout |
| `Session.cross_entropy(logits, codes, reduction, weight, probabilities, ignore_index, label_smoothing, class_weight)`: `weight` one value per POSITION, `class_weight` per class, `ignore_index=None` (a -100 target refused) | `cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0, *, probabilities=False, position_weight=None)`: `weight` per CLASS, the per-position weight is `position_weight`, -100 targets ignored | rename `logits=` / `codes=` to `input=` / `target=`, `class_weight=` to `weight=`, the old `weight=` to `position_weight=`; pass `reduction` by keyword; give `ignore_index=None` to keep refusing every target outside the classes |
| `mojolearn.cross_entropy(logits, targets, ignore_index, reduction, label_smoothing, num_items, return_grad, numeric_mode, *, device, weight)` | `cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0, *, num_items=None, return_grad=False, numeric_mode=None, device=None)`, PyTorch's names and order | rename the arrays `logits` / `targets` to `input` / `target`; pass the options after `target` by keyword (the third positional is now `weight`) |
| `Session.backward(loss, accumulate=False, create_graph=False)` replaced the stored gradients | `backward(loss, *, create_graph=False)`, PyTorch's signature, adds the new gradients to the stored ones, as PyTorch's `.grad`; the `accumulate` keyword is gone (give no `accumulate=True`; `zero_grad()` then `backward` replaces); `create_graph=True` still replaces them | call `zero_grad()` before each step's backward when the session is not `reset()` between steps (a loop with `reset()` needs nothing); `create_graph` is keyword-only now (a positional option raises); drop `accumulate=True`, and write `accumulate=False` as `zero_grad()` before the backward |
| `Session.zero_grad()` | `zero_grad(set_to_none=True)`, PyTorch's; `set_to_none=False` sets the gradients to zeros | nothing |
| `mojolearn.cross_entropy`: `weight=` refused by an identical library; every target ignored under `'mean'` refused; NaN or infinite logits refused | `weight=` served everywhere (one body with `Session.cross_entropy`); the mean over no kept target is NaN and a NaN logit gives a NaN loss, as PyTorch | nothing; check for NaN where the refusal was caught |
| Go: `Session.Run`, `Program.Run`, `Program.RunIf`, `ImportedProgram.Run`, `ImportedProgram.RunTorch` and `ImportedProgram.RunIf` returned `(Array, error)`, and the `Array` was always nil | they return `(Output, error)`: the program's outputs are its `Items`, one per program output, in order | read `out.Items[k].Array` for output `k` |
| Mojo: a method's array argument (an imported model's `run` input) was of rank 1 or 2 only | `MemberMatrix(...).with_shape(extents)` gives an array of rank 3 to 8 to any such method | nothing; drop any by-hand `Member.call_admit_arrays` call made for a higher rank |

## Single-cell front-ends

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
|---|---|---|
| no `.h5ad` writer: a file was written through Python's anndata only | `adapters.h5ad.write_h5ad(filepath, adata, *, compression=None, compression_opts=None, as_dense=(), convert_strings_to_categoricals=True)` in every language, `adata` a `SingleCellData`; unlike anndata, the container is not changed by `convert_strings_to_categoricals` (only the file is), and `compression='lzf'`, h5py's `compression=<int>` / `compression=True`, `dataset_kwargs`, `use` and `compat` are refused | nothing for new code; replace an anndata round trip that existed only to write a file with `write_h5ad` |
| `adapters.single_cell.name_positions(mask=...)` takes uint8 0 / 1 only | it takes a boolean array too | nothing; drop any conversion of a boolean mask to uint8 |
| R: `name_positions` with a logical mask holding NA reads NA as false (with a warning) | the NA is refused in words | replace NA in the mask first |
| R `sce_run`: an optional statistic the fit did not make is written to `rowData` as an empty column | nothing is written | read the column only when it is present |
| R `sce_run`: a sparse result written to an assay (a sparse `logcounts` normalized or log-transformed) is stored dense | it is stored sparse, as the input was | nothing; code that relied on a dense assay converts with `as.matrix` |
| every language: `adapters.h5ad.read_h5ad(path, keys=...)` returned `keys`, `kinds` and one field per element named by its path (`"X.data"`, `"obsm/X_pca"`, `"obs/cell_type.codes"`) | it returns a `SingleCellData` container; each element is read with `get(slot, key)`, whose parts are `kind`, `data`, `indices`, `indptr`, `categories`, `mask`, `shape`, `ordered` | `r["obsm/X_pca"]` -> `data.get("obsm", "X_pca")["data"]`; `r["X.data"]` / `r["X.indices"]` / `r["X.indptr"]` / `r["X.shape"]` -> `data.get("X")` parts `data` / `indices` / `indptr` / `shape`; `r["obs/cell_type.codes"]` and `.categories` -> `data.get("obs", "cell_type")` parts `data` and `categories`; `r["obs.index"]` -> `data.get("obs")["data"]`; `r["uns/neighbors/params/n_neighbors"]` -> `data.get("uns", "neighbors/params/n_neighbors")["data"]`; `r["keys"]` -> `data.keys(slot)` per slot |
| `read_h5ad`: a bool dataset was read as uint8 | it is read as bool | nothing (the same bytes); code that tested for uint8 tests for bool |
| Python: `mojolearn.adapters.anndata` had no reader | `mojolearn.adapters.anndata.read_h5ad(filename)` returns an `anndata.AnnData` read by Mojolearn's reader; `as_single_cell_data(adata)` / `as_anndata(data)` convert | nothing |
| (new in 0.9.2) | `SingleCellData.set(slot, key, data, ...)`: `key` is required (`""` for X and a data frame's index), in every language | pass the key in every `set` call: `set("X", "", x)` |
| every language but Python and R: a Scanpy / Squidpy step needed `single_cell_plan` and your own code to read the inputs, call the estimator and write the results | `adapters.single_cell.run(function, arguments, container, *, container_type='anndata', modalities=None, contents='')` runs the step on a `SingleCellData` and writes its results into it under Scanpy's keys; it answers `slots`, `keys`, `forms` of what it wrote | `run("pp.pca", {"n_comps": 30}, data)`, then `data.get("obsm", "X_pca")`; `single_cell_plan` answers the plan of a run, and its `reads` the elements the step reads (to lend only those from your own object, then pass its description as `contents=`) |
| `single_cell_plan`'s answer echoed the request's `function` and `container` | the echo is gone; the answer has `reads` (every element the step reads, `[slot, key]` pairs) | read the words you passed |
| Python `mojolearn.adapters.anndata` / `mudata` and R `sce_run`: an argument that is no JSON value (an `adjacency=` matrix) was passed to the estimator as it was | the array goes into the step's container (uns `@object/<i>`); a value that is not an array (a NumPy `Generator` as `random_state`) is refused | give `random_state` an int |
| a categorical column with a missing value read as codes (`groupby=`, `batch_key=`, `key=`, `cluster_key=`): Python passed the code -1 on as a label, R read NA | refused in words naming the column, in every language | fill the missing values (a category of their own) or drop those cells first |
| Python: `uns` lists written by a step (Squidpy's `radius` interval, a list of groups) were Python lists | NumPy arrays | compare with `numpy.array_equal`, or `list(...)` them |
| R `sce_run`: `rank_genes_groups`, Ripley's and the autocorrelation answers were stored in `metadata` as the call's raw lists | stored as Scanpy lays them out: named lists of data frames (`names`, `scores`, ... with one column per group; Ripley's long frames) | read the data frames |
| R `sce_run`: `pp.pca`'s loadings were a `rowData` matrix column `PCs` written from a transposed copy | the same `rowData` matrix column, made by the core | nothing |
| every language: a list of strings was sent as `MOJOLEARN_VALUE_TEXTS` (each value followed by a NUL); a list holding a string with a NUL was sent as a nested value, or refused (Julia, R) | it is sent as one text column, `MOJOLEARN_VALUE_TEXT_COLUMN` (the strings' bytes and their offsets); a NUL inside a string is kept by `name_positions`, `category_codes` and `intersect_names` and refused, naming the string, by every other parameter that takes a list of strings; the C interface version is 16 | nothing in Python, R, Julia, Go, Rust, C++, MATLAB, Lean or Mojo code; a C caller may keep sending `MOJOLEARN_VALUE_TEXTS` (still accepted) and must rebuild against the version-16 header |
| a list of strings whose bytes are not valid UTF-8 (a NumPy `S` array, C bytes) had each bad byte replaced by U+FFFD | it is refused, naming the value | pass valid UTF-8 |
| `SingleCellData.set` refused a list of strings as `data` or `categories` ("element type code 5, which is no number or bool"); a text column was given as its UTF-8 bytes with `offsets`, or NUL-ended | a list of strings is a text column (kind `string-array` when no kind is given), always copied once into the container | pass the list itself; the bytes-and-offsets form is unchanged |
| `SingleCellData.set` kept a text column given as bytes (with `offsets`, or NUL-ended) without checking it | refused when its bytes are not valid UTF-8 or its offsets decrease | give valid UTF-8 text with non-decreasing offsets |

## Resampling and statistics

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
|---|---|---|
| `mojolearn.resample.bootstrap(data, statistic='mean', n_resamples, confidence_level, method, alternative, random_state=0, q_or_prop, r_first, numeric_mode, paired=True)` | `mojolearn.stats.bootstrap(data, statistic, *, n_resamples=9999, batch=None, vectorized=None, paired=False, axis=0, confidence_level=0.95, alternative='two-sided', method='BCa', bootstrap_result=None, rng=None, q_or_prop=0.5, r_first=0, numeric_mode=None, device=None, devices=None)`, as `scipy.stats.bootstrap` | Import from `stats`; pass `data` as a sequence of samples (`(x,)`), the statistic second, every other argument by keyword, the seed as `rng=` |
| `bootstrap` defaults `method='percentile'`, `paired=True` | `method='BCa'`, `paired=False` (SciPy's) | Pass `method='percentile'` for the old interval |
| `bootstrap` one `(n, 2)` array for `'pearson'` and paired `'diff_means'` | two 1-D samples, `data=(x, y), paired=True` | Give the two columns as two samples |
| `bootstrap` `random_state=0` (a fixed default seed) | `rng=None`: a new seed at every call; `random_state=` is still accepted (SciPy 1.18's legacy name, the same seed), not with `rng=` | Pass `rng=0` (any int) for a reproducible interval |
| `BootstrapResult.distribution` | `BootstrapResult.bootstrap_distribution` | Rename the attribute |
| `bootstrap(method='BCa')` refused for `'quantile'`, `'trimmed_mean'`, `'pearson'` | served | Nothing |
| `bootstrap` had no `bootstrap_result` | `bootstrap_result=` takes a previous result (as SciPy's) or its `bootstrap_distribution`; `n_resamples=0` re-reads it | Nothing |
| `bootstrap(method='BCa')` / `'pearson'` over degenerate data refused in `identical` | NaN in every mode, as SciPy's (no warning) | Test the interval for NaN where you caught the refusal |
| `batch=` / `vectorized=` refused unless None | `batch` bounds the resamples held at once; `vectorized` accepted; neither changes the answer | Nothing |
| `mojolearn.resample.permutation_test(x, y=None, statistic='diff_means', n_resamples, alternative, random_state=0, r_first, numeric_mode, permutation_type)` | `mojolearn.stats.permutation_test(data, statistic, *, permutation_type='independent', vectorized=None, n_resamples=9999, batch=None, alternative='two-sided', axis=0, rng=None, r_first=0, numeric_mode=None, device=None, devices=None)`, as `scipy.stats.permutation_test` | Import from `stats`; pass `data=(x, y)` (or `(x,)` for the sign flip), the statistic second, the seed as `rng=` |
| `permutation_test` p-values always from random permutations, `(count + 1) / (n_resamples + 1)` | exact when the distinct rearrangements number at most `n_resamples`: `count / n_max`, the null every rearrangement once | Nothing; a small sample's p-value is now SciPy's exact one |
| `mojolearn.resample.STATISTICS`, `METHODS`, `ALTERNATIVES` | `mojolearn.stats.STATISTICS`, `METHODS`, `ALTERNATIVES` | Import from `stats` |
| `resample.monte_carlo_integrate(..., i_first, numeric_mode)` and `resample.resample_indices(..., numeric_mode)` positional | keyword-only | Pass `i_first=` and `numeric_mode=` by keyword |
| `stats.rankdata` answered float32 ranks (exact below 2**23 values) | SciPy's dtype for every method: float64 ranks for float64, integer and bool input (exact at every length), float32 ranks for float32 input (bits change); the values are still compared as float32 | Nothing for float32 input; code that tested other input's ranks for float32 tests for float64 |
| `stats.norm`, `stats.t`, `stats.chi2`, `stats.f`, `stats.gamma`, `stats.beta` were namespaces of functions only | also callable, as SciPy's: `stats.norm(loc, scale)` is a frozen object whose `cdf`, `sf`, `ppf`, `isf`, `pdf`, `logpdf`, `logcdf`, `logsf` are the function forms called with the held arguments (the same bits), holding `args` and `kwds` as given and refusing a wrong argument name or count when made, as SciPy's; every other language has the same object in its idiom (`stats_norm$frozen(...)`, `StatsNorm.Frozen(...)`, `StatsNorm(...)`, `norm::frozen()`, `stats::norm::frozen(...)`, `mojolearn.stats.norm.frozen(...)`, `Stats.Norm.Frozen`, `StatsNormFrozen(...)`); the object has exactly the methods its module has | Nothing; `stats.norm.cdf(x, loc, scale)` stays |
| `stats.pearsonr` of a constant input answered NaN silently | NaN with SciPy's ConstantInputWarning (its text; its class, a RuntimeWarning subclass: SciPy's own when `scipy.stats` is imported, else `mojolearn.exceptions.ConstantInputWarning`), once per call | Filter `scipy.stats.ConstantInputWarning` or `RuntimeWarning` to silence it |

## Random streams and quasi-random sequences

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
|---|---|---|
| `RandomStream()` with no seed was seed 0 | a new seed from the operating system's entropy at each construction (`numpy.random.default_rng()`'s rule) | Pass `seed=0` for the old stream; any seed for draws that repeat |
| `RandomStream.permutation(x)` took an int only (an array refused, `a[stream.permutation(len(a))]` named) | an array x is answered shuffled along `axis` (NumPy's `permutation(x, axis=0)`), in its own element type; an int x as before | Nothing; `stream.permutation(a)` now works |
| `RandomStream.permutation(n)` of a negative n refused | an empty permutation (NumPy's `arange(n)`) | Nothing |
| `random`, `standard_normal`, `standard_exponential`, `standard_gamma` had no `dtype`, `out` or (`standard_exponential`) `method` | taken: `dtype` float32 (the default here; float64 raises `TypeError`), `out` only None, `method` 'inv' (the default here; NumPy's default 'zig' raises `ValueError`); NumPy's default dtype is float64, the default here float32 | Drop `dtype=np.float64` (the draws are float32); assign the result instead of `out=`; drop `method='zig'` |
| `stats.qmc.Sobol(seed=)`, `Halton(seed=)` | `rng=` (SciPy 1.18's name); `seed=` still taken with the same meaning; both together raise `TypeError` | Rename `seed=` to `rng=` |
| `Sobol` / `Halton` with no seed were seed 0 | `rng=None`: a new seed from OS entropy when scrambled (SciPy's rule) | Pass `rng=0` for the old scrambled points |
| `Sobol(bits=)` took 32 only (None was 32: 2**32 points) | 1 to 32, None is 30 (SciPy's): at most 2**bits points, SciPy's `ValueError` past them; up to 24 bits every coordinate is a multiple of 2**-bits | Pass `bits=32` for 2**32 points |
| `Sobol.random(n)` / `Halton.random(n)` had no `workers` | `random(n, *, workers=-1)`: -1 (every core, what is always run) is the default here and the only count taken (SciPy's default is 1); a positive count raises `ValueError`, 0 or below -1 SciPy's `ValueError` | Drop `workers=` or pass -1 |

## Linear algebra

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
|---|---|---|
| `linalg.qr(a, mode='reduced', *, device)`, numpy's modes `'reduced'`, `'complete'`, `'r'`, `'raw'`; a `QRResult` | `qr(a, overwrite_a=False, lwork=None, mode='full', pivoting=False, check_finite=True, *, device)`, SciPy's modes `'full'` (or `'qr'`), `'economic'`, `'r'`, `'raw'`; a plain tuple | Pass `mode='economic'` for the old default; `'complete'` is `'full'` |
| `qr(a, mode='r')` returned R, (N, N) for a tall a | the tuple `(R,)`, R (M, N) (zero rows below the N x N factor) | `r, = qr(a, mode='r')`; take `r[:n]` for the square factor |
| `qr(a, mode='raw')` returned `(h, tau)`, h (N, M) | `((qr, tau), R)`, qr (M, N) (geqrf's array as SciPy returns it), R (K, N) | `(qr, tau), r = qr(a, mode='raw')`; `qr` is the old `h.T` |
| `linalg.svd(a, full_matrices, compute_uv, hermitian)`; an `SVDResult` | `svd(a, full_matrices=True, compute_uv=True, overwrite_a=False, check_finite=True, lapack_driver='gesdd', *, hermitian=False)`; a plain tuple `(U, s, Vh)` | Pass `hermitian=` by keyword |
| `linalg.svdvals(a, *, device)`, `linalg.lu_factor(a, *, numeric_mode, device)` | `svdvals(a, overwrite_a=False, check_finite=True, ...)`, `lu_factor(a, overwrite_a=False, check_finite=True, ...)` | Nothing |
| `linalg.lu_solve(lu_and_piv, b, *, ..., trans=0, ...)` | `lu_solve(lu_and_piv, b, trans=0, overwrite_b=False, check_finite=True, *, ...)` | Nothing; `trans` may be passed third |
| `linalg.solve(a, b, *, numeric_mode, device)` (numpy's); a singular a gave non-finite x with a warning | `solve(a, b, lower=False, overwrite_a=False, overwrite_b=False, check_finite=True, assume_a=None, transposed=False, *, ...)` (SciPy's); a singular a raises `LinAlgError` | Catch the error where you tested x for non-finite values |
| `linalg.lstsq(a, b, rcond=None, ...)`, the cut eps * max(M, N) | `lstsq(a, b, cond=None, overwrite_a=False, overwrite_b=False, check_finite=True, lapack_driver=None, *, ...)`, the cut eps (SciPy's) | Rename `rcond=` to `cond=`; pass `cond=eps * max(M, N)` for the old cut |
| Python: linalg's `LinAlgError` refusals raised `mojolearn.MojolearnError` (a RuntimeError) | `numpy.linalg.LinAlgError` (SciPy's `scipy.linalg.LinAlgError`, a ValueError), also `mojolearn.linalg.LinAlgError` | Catch `numpy.linalg.LinAlgError` or `ValueError`, as with SciPy |
| `lstsq` residuals empty when rank < N < M | NaN, one per column (SciPy's) | Test the residues for NaN |
| `solve`, `lstsq`, `lu_factor`, `lu_solve`, `qr`, `svd`, `svdvals` refused stacks and empty arrays | stacks (..., M, N) and empty inputs answered as SciPy's | Nothing |
| `linalg.expm` refused above 17 x 17 and stacks of rank above 3 | any order and any stack rank | Nothing |
| `linalg.expm` of a matrix of order 64 or more ran in one thread | spread over every core or the whole GPU; the last bits of its result change (the same on every device) | Nothing |
| `linalg.matmul` refused stacks (operands above 2-D) | `(..., m, k) @ (..., k, n)` as numpy's, the leading axes broadcast; the product `(..., m, n)` | Nothing |
| `linalg.matmul` refused a 1-D operand | numpy's: a 1-D `a` is a row, a 1-D `b` a column, and the added axis is removed from the product (`transpose_a` / `transpose_b` with a 1-D operand are refused) | Nothing (code that reshaped a vector to `(1, k)` or `(k, 1)` keeps working) |
| `linalg.matmul` refused an operand with a zero extent | a zero inner extent gives zeros, a zero outer extent an empty product (numpy's) | Nothing |
| `mojolearn.linalg.expm_multiply` | `mojolearn.sparse.linalg.expm_multiply` (SciPy's module) | Import from `sparse.linalg` |
| `mojolearn.linalg_fast.to_bf16`, `from_bf16`, `matmul_bf16`, `has_bf16` | `linalg.to_bf16`, `from_bf16`, `matmul_bf16` (in the fast Apple library they run its own kernels); `linalg.profile().has_bf16` | Call the `linalg` names |
| `linalg.to_bf16` flushed float32 subnormals to zero in the identical build | rounds them to nearest even, kept (one rounding in every build) | Nothing |

## Optimization

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
| --- | --- | --- |
| `optimize.minimize(fun, x0, args, method='L-BFGS-B', jac, bounds, tol, options, *, constraints, ...)` | `minimize(fun, x0, args=(), method=None, jac=None, hess=None, hessp=None, bounds=None, constraints=(), tol=None, callback=None, options=None, *, ...)`, SciPy's order | Pass `tol` and `options` by name (they moved after `constraints`) |
| `minimize` default method `'L-BFGS-B'` | `method=None`: SciPy's rule, `'SLSQP'` with constraints, else `'L-BFGS-B'` | Nothing (a call without constraints runs L-BFGS-B as before) |
| `minimize(bounds=...)` refused unless `method='SLSQP'` | bounds honoured by L-BFGS-B (projected) and Nelder-Mead (SciPy's clip); x0 clipped into them | Nothing; drop any workaround |
| `bounds` of the wrong count or with an upper below its lower: the library's words | SciPy's words: "The number of bounds is not compatible with the length of `x0`." and "An upper bound is less than the corresponding lower bound." | Match the new words |
| `options={'maxfun': ...}` refused as an unknown key | L-BFGS-B's evaluation limit (status 1, "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT"); `eps`, `finite_diff_rel_step`, `workers` accepted | Nothing |
| an unknown `options` key raised `ValueError` | an `OptimizeWarning` "Unknown solver options: ..." and the solve runs | Catch the warning instead of the error |
| `hess`, `hessp`, `callback` were unknown keywords | accepted by name, refused unless None, in words | Nothing |
| Nelder-Mead `options={'adaptive': True}` refused | SciPy's adaptive coefficients (chi = 1 + 2/n, psi = 0.75 - 1/(2n), sigma = 1 - 1/n); `return_all=False` accepted, `True` refused in words | Nothing |
| L-BFGS-B `options={'disp': ...}` accepted (True refused) | an `OptimizeWarning` "Unknown solver options: disp", as SciPy 1.18's L-BFGS-B (which has no disp) | Drop `disp` for L-BFGS-B |
| `method=None` without bounds or constraints ran L-BFGS-B | still L-BFGS-B: SciPy's rule picks BFGS there, which this library does not build (stated in the docstring) | Expect L-BFGS-B's iterates, not BFGS's |
| the result has no `hess_inv` | still none: SciPy's L-BFGS-B `hess_inv` is a LinearOperator (`LbfgsInvHessProduct`) over its memory, which a native result does not hold; a dense array under that name would break `res.hess_inv.todense()` written for SciPy | Use `jac` and `nit`; form the inverse Hessian yourself if needed |
| `optimize.linprog` with NaN or infinite c / A_ub / b_ub / A_eq / b_eq answered | `ValueError: Invalid input for linprog: c must not contain values inf, nan, or None` (SciPy's words, per array) | Clean the data first |
| `linprog` had no `lower` / `upper` | `res.lower`, `res.upper` (residual, marginals) with `method='simplex'` | Nothing |
| no `optimize.isotonic_regression` | SciPy's `optimize.isotonic_regression(y, *, weights=None, increasing=True)` returning `x`, `weights`, `blocks`; `isotonic.isotonic_regression` (scikit-learn's) stays | Nothing |

## Image processing

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
| --- | --- | --- |
| `image.zoom`, `image.map_coordinates`, `image.spline_filter`, `image.spline_filter1d` | `ndimage.zoom`, `ndimage.map_coordinates`, `ndimage.spline_filter`, `ndimage.spline_filter1d` (SciPy's module), same arguments | Call the `ndimage` names |
| `medimg.affine_transform`, `binary_fill_holes`, `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing` | the same names in `ndimage` | Call the `ndimage` names |
| the binary functions returned uint8 0 / 1 (`~mask` gave 254 / 255) | a bool array, as SciPy | Drop any `.astype(bool)`; `~mask` is now the complement |
| the binary functions refused a bool input | bool input taken | Nothing |
| the binary functions had no `axes` | `axes=None` keyword-only; any other value refused in words | Nothing |
| the interpolation functions answered float32 for every input | a float64 input answers float64 (computed in float32, widened) | Nothing; cast if float32 is wanted |
| no `ndimage.label` | SciPy's `ndimage.label(input, structure=None, output=None)` returning `(labeled, num_features)`, labeled int32, every non-zero neighbour joined; `medimg.label` (scikit-image's) stays | Nothing |

## Clustering trees and graphs

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
| --- | --- | --- |
| `cluster.hierarchy.linkage`, `fcluster`, `cophenet`, `leaves_list`, `inconsistent` took `device` positionally | `device` keyword-only | Pass `device=` by keyword |
| `sparse.csgraph.connected_components`, `shortest_path`, `dijkstra`, `minimum_spanning_tree` took `numeric_mode` positionally | `numeric_mode` keyword-only | Pass `numeric_mode=` by keyword |
| `cluster.linkage_tree`, `cluster.get_bin_seeds`, `covariance.fast_mcd`, `causal.compute_propensity_score` took `device` positionally | `device` keyword-only | Pass `device=` by keyword |
| `refine`, `shared_neighbors_graph`, `clip_grad_norm_`, `layer_norm_forward`, `layer_norm_backward` and the `training` functions (`linear_*`, `rms_norm_*`, `embedding_*`, `accumulation_is_aligned`, `accumulate_grads`, `chunked_lm_head_loss`, `mlp_inference_sessions`) took `numeric_mode` positionally; `refine`'s `metric` was sixth, `clip_grad_norm_`'s `foreach` keyword-only | `numeric_mode` keyword-only; `refine(dataset, queries, candidates, k, metric, *, ...)`; `clip_grad_norm_(grads, max_norm, norm_type, error_if_nonfinite, foreach, *, ...)` as PyTorch | Pass `numeric_mode=` by keyword |

## Fourier transforms

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
| --- | --- | --- |
| `fft.fft(a, n, axis, norm, out, ...)` and every transform: the input `a`, `out` the fifth positional | SciPy's `fft(x, n, axis, norm, overwrite_x, workers, *, plan, out, ...)` (`fftn(x, s, axes, norm, overwrite_x, workers, *, plan, ...)`) | Pass the input as `x=` when by keyword; pass `out=` by keyword |
| `fftfreq` / `rfftfreq` had no `xp` | `xp=None` keyword-only; any other value refused in words | Nothing |
| `fft.fftshift` / `ifftshift` returned float32 for every input | the input's dtype, every numeric dtype (bool, int8 .. uint64, float16, float32, float64, complex64, complex128), its bytes unchanged | Nothing (drop any `.astype`) |
| `workers=` of the transforms was taken whatever its value | SciPy's check: `workers=0`, or a negative count beyond the CPU's cores, is refused (ValueError, SciPy's words) | Pass None, a positive count, or -1 |

## Signal processing

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
| --- | --- | --- |
| `mojolearn.signal.dpss(M, NW, ...)` | `mojolearn.signal.windows.dpss(M, NW, ...)` (SciPy's module; the same signature and answers) | Import it from `mojolearn.signal.windows` |
| window names ending `'_periodic'` / `'_symmetric'` were refused ("Unknown window type.") | accepted as SciPy 1.18: the suffix fixes the window's symmetry, overriding `fftbins` and the function's own choice | Nothing |
| `welch`, `csd`, `stft`, `istft` default `window='hann'`; `spectrogram` `('tukey', 0.25)` | `'hann_periodic'`; `('tukey_periodic', 0.25)` (the same windows, SciPy 1.18's spellings) | Nothing |
| `filtfilt(method='gust')` was refused; `irlen` was not read | Gustafsson's initial conditions as SciPy, `irlen` honoured (a positive integer) | Nothing |
| `istft(input_onesided=False)` was refused | the two-sided STFT is inverted by the complex inverse FFT; the signal comes back complex64 | Nothing |
| `istft` said nothing when the window and overlap fail the nonzero overlap-add condition | a `UserWarning` in SciPy's words ("NOLA condition failed, STFT may not be invertible.") | Nothing |
| `welch`, `csd`, `stft`, `spectrogram` cut `nperseg` to the signal's length silently | the same cut with SciPy's `UserWarning` | Pass a smaller `nperseg` to avoid the warning |
| an empty signal was refused by `welch`, `periodogram`, `csd`, `stft`, `spectrogram` | empty arrays of the signal's shape, as SciPy | Nothing |
| `convolve` / `correlate` of integer or bool inputs returned float32 (rounded above 2**24) | the exact sum in NumPy's result type: int64, int32 (wrapping as NumPy's), or bool for two bools, whatever `method` | Drop any rounding or `.astype` of the answer |
| `lombscargle(normalize='amplitude')` returned float64 (2 f,) (re, im) pairs | complex128 (f,), as SciPy | Use the complex values directly (`.real`, `.imag`, `abs`) |

## NumPy-level functions

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
| --- | --- | --- |
| no top-level `cumsum` / `cumprod` (the Session's `cumsum` / `cumprod`, float32 tensors, only) | `cumsum(a, axis=None, dtype=None, out=None)` and `cumprod(...)` on plain arrays with numpy's result dtypes: float32 for float32, float64 for float64, int64 for bool and signed integers, uint64 for unsigned integers; `dtype=` float32, float64 or an integer type; integers wrap around on overflow as numpy's | Nothing; code written for numpy's `cumsum` / `cumprod` runs unchanged |
| (numpy) `cumsum` of a float16 array is float16 | float32 (summed and returned in float32) | `.astype('float16')` on the result where float16 is wanted |
| (numpy) a floating array with an integer `dtype=` is truncated toward zero; NaN, infinity and values outside the type's range give the platform's answer (with a warning) | truncated toward zero; NaN, infinity and values outside the range give -2**63 (x86-64's answer), its low bytes for a narrower type, with no warning | Nothing for values in range |
| (numpy) the float sums in left-to-right order | one fixed order on every device: equal to numpy's up to 64 values along the axis (products: up to two), past that a float result can differ in the last bits; integer results are always numpy's | Nothing |
