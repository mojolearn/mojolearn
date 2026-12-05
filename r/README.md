# r/: the R adapter (first slice)

`r/mojolearn/` is an R source package that uses the mojolearn core through its flat C API
(`capi/mojolearn_core.h`, library `libmojolearn_core`) and nothing else: no Python, no `reticulate`,
no `Rcpp`, nothing from the Python adapter (`bindings/`). It is the second adapter beside
`bindings/`, and the test that the core boundary is language-neutral: everything it needs comes from
the header, and what the header lacks is listed below as findings rather than copied from Python.

The glue is written against `mojolearn_core.h` at lane CAPI commit `fc9c2ac58c`
(`MOJOLEARN_CORE_ABI_VERSION 2`); its call sequences, argument orders and buffer sizes follow
`capi/tests/capi_smoke.c`, the library's working C caller. The package's `.onLoad` compares the
library's `mojolearn_core_abi_version()` with the header's and refuses a mismatch (the message names
both versions); every new state checks it again.

## What the slice covers

Host CPU only, fit and predict / transform, four estimators. Parameter names and defaults are the
Python classes' where the slice passes them.

| R | core family | operations used |
|---|---|---|
| `standard_scaler(with_mean = TRUE, with_std = TRUE)`; `fit(m, X)`, `transform(m, X)`, `predict(m, X)` | `MOJOLEARN_FAMILY_SCALER` (kind 0) | defaults, new, fit, outputs, call TRANSFORM, shape, free |
| `kmeans_fit(X, n_clusters = 8, init = "k-means++", n_init = 1, max_iter = 300, tol = 1e-4, random_state = 0, metric = "euclidean", oversampling_factor = 2)`; `predict`, `centers`, `$cluster` | `MOJOLEARN_FAMILY_KMEANS` | defaults, new, fit with fit_output PREDICT (the training labels), outputs, call PREDICT, export BLOCK_FAMILY, shape, free |
| `linear_regression(fit_intercept = TRUE)`, `ridge(alpha = 1, fit_intercept = TRUE)`; `fit(m, X, y, sample_weight = NULL)`, `predict`, `coef` | `MOJOLEARN_FAMILY_LINEAR` (kind 0 / 1) | defaults, new, fit, outputs, call PREDICT, export COEF and SCALARS, shape, free |
| `random_forest("classifier" / "regressor", n_estimators = 100, criterion = NULL, max_depth = NULL, min_samples_split = 2, min_samples_leaf = 1, max_features = NULL, bootstrap = TRUE, random_state = NULL)` (NULL: the library's default word); `fit(m, X, y, sample_weight = NULL)`, `predict` | `MOJOLEARN_FAMILY_FOREST` (kind 0 / 1, RF layout) | defaults, new, fit, outputs, call PREDICT, shape, free |

Every model is an S3 object (`mojolearn_model` plus its estimator class); `print` names the estimator,
its parameters and its fitted shape. `fit` returns a NEW fitted model (R value semantics); the
unfitted model is unchanged. KMeans clusters and classifier codes are 1-based in R (the core's are
0-based); a classifier's `y` may be a factor, character or whole-number vector and `predict` returns a
factor with the fit's levels.

Hyperparameter words start from `mojolearn_member_defaults` (the Python constructors' defaults, from
the library); only the settings R was given are written over them. All four save and restore
(`mojolearn_save_state()` / `mojolearn_restore_state()`, below); `print` reads the fitted shape
(features, output columns, classes) from `mojolearn_member_shape`.

INPUT ADMISSION is the library's (capi/README.md "Admission", the Python doors' words): an empty X,
NaN / infinity in X (LinearRegression, Ridge, the forests, KMeans' kernel; the scalers take NaN as
data), a non-finite y, class codes out of range, bad sample weights, X / y row counts, too few classes,
a wrong column count. The R side checks R TYPES only (numeric matrix or data frame of numeric columns,
numeric vectors, flags) plus what the library does not do: hyperparameter ranges (the library's table
lists them as missing on the C path) and a classifier's labels to codes (the C API takes codes; an NA
label is refused in R because it has no code). An NA in X reaches the core as NaN; the library's
refusal text is the R error (`mojolearn core: <text>`, e.g. `Input X contains NaN or infinity
(LinearRegression).`).

## What is copied at the boundary, and when

The core's members take dense row-major float32 (header, "DTYPES"); R holds column-major doubles or
32-bit integers. Per call the glue makes:

- ONE copy of X: column-major double / integer to row-major float32, in C, into an `R_alloc` buffer
  (reclaimed by R when the call returns or raises). Values are ROUNDED to float32 here. An integer NA
  becomes NaN, a double NA stays NaN.
- one copy each of y (float32, or int32 class codes for a classifier) and of sample weights (float32).
- ONE copy of the output: the core writes row-major float32 / int32 into an `R_alloc` buffer; the glue
  writes the column-major R result from it.
- `centers()`, `coef()` and `mojolearn_save_state()` call `mojolearn_member_export` twice per block
  (size, then copy into an `R_alloc` buffer) and copy once into the R result.
- A classifier's int32 codes are passed without a copy (R integers are int32).
- KMeans' training labels are written by the fit itself (`fit_output` PREDICT) into an `R_alloc` int32
  buffer, then copied once into the R vector.

No conversion is done per row or per element in R code. A later version can avoid the X copy if the
C API takes float64 or a column-major (per-column stride) view (ABI 2: not planned for these four
members; the header says so).

## The model state

The fitted state belongs to the core. R holds its handle in an external pointer (address: a malloc'd
`{family, state}` pair) with a C finalizer (`R_RegisterCFinalizerEx`, also at R exit) that calls
`mojolearn_member_free` exactly once, frees the pair, clears the pointer and retags it
`mojolearn_freed`. A cleared pointer is never dereferenced: every call refuses it with a clear error.

`saveRDS()` / `save()` of a fitted MODEL: R writes an external pointer WITHOUT its address, so the
restored model has a NULL pointer. It is still refused in words ("this model's native state does not
survive saveRDS / readRDS ... save it with mojolearn_save_state() ..."), `is_live(model)` is `FALSE`
and `print` says the state is gone.

The supported way: `saved <- mojolearn_save_state(model)` exports every fitted block by index
(`mojolearn_member_export` with `MOJOLEARN_BLOCK_BY_INDEX`: name, shape, dtype, bytes as an R raw
vector) together with the NEW words (kept in the external pointer's `prot` slot), the class count and
the C API version: plain R data that `saveRDS()` writes. `mojolearn_restore_state(saved)` makes a new
state with the same words and imports every block (`mojolearn_member_import`, the last with
`MOJOLEARN_IMPORT_DONE`), as `capi_smoke.c` does. The bytes are in the saving machine's byte order;
a different C API version is refused.

## Building and testing (nothing here was compiled or run by the lane that wrote it)

R >= 4.0, a C compiler and `testthat` (>= 3). From the repository root (`REPO`):

```
cd "$REPO"
pixi run capi-build                      # build/capi/libmojolearn_core.dylib (.so on Linux)
export MOJOLEARN_CAPI_DIR="$REPO/capi"
export MOJOLEARN_LIB_DIR="$REPO/build/capi"
export MOJOLEARN_RUNTIME_LIB_DIR="$REPO/.pixi/envs/default/lib"   # libKGENCompilerRTShared, libAsyncRTMojoBindings
R CMD INSTALL r/mojolearn
Rscript -e 'testthat::test_dir("r/mojolearn/tests/testthat", package = "mojolearn", load_package = "installed")'
#    or a full check (undocumented exports warn: there is no man/ in this slice):
R CMD build r/mojolearn && R CMD check mojolearn_0.0.0.9000.tar.gz
```

`libmojolearn_core` links `@rpath/libKGENCompilerRTShared.dylib` and `@rpath/libAsyncRTMojoBindings.dylib`
(`otool -L build/capi/libmojolearn_core.dylib`); `@rpath` resolves against the LOADING image's rpaths,
so the package's shared object carries two: `$MOJOLEARN_LIB_DIR` and `$MOJOLEARN_RUNTIME_LIB_DIR`.
No `DYLD_LIBRARY_PATH` / `LD_LIBRARY_PATH` is needed; if either directory moves, reinstall.

`r/mojolearn/configure` checks the three directories (the header; `libmojolearn_core`; the two
runtime libraries) and writes `src/Makevars` from `src/Makevars.in`: `-I$MOJOLEARN_CAPI_DIR`,
`-L$MOJOLEARN_LIB_DIR -lmojolearn_core` and the two rpaths. The same three can be configure arguments:
`--configure-args="--with-mojolearn-capi=DIR --with-mojolearn-lib=DIR --with-mojolearn-runtime=DIR"`.

The tests (`r/mojolearn/tests/testthat/`): the scaler and KMeans cases of
`core/tests/core_member_smoke.mojo` (same data, same expected values and tolerances), an exactly
solvable LinearRegression system and a closed-form Ridge, two RandomForest sanity cases, a
column-major / row-major case (a non-square, non-symmetric X), the core's own refusal text for a wrong
column count at transform / predict (scaler, KMeans, LinearRegression), 1,000 models created and
dropped then `gc()`, an explicit double free, a `saveRDS` / `readRDS` refusal of a model, save /
restore round trips (scaler, KMeans, LinearRegression through `saveRDS`), the library's admission texts
(`Input X contains NaN or infinity (LinearRegression).`, `X has 3 features, but LinearRegression is
expecting 2 features as input.`, `X and y have different numbers of rows`, `y has fewer than 2
classes`) and the C smoke test's forest case from the library's defaults.

## License

The repository is Apache-2.0 (`LICENSE` at the root); its `NOTICE` (root) applies to this package.
`DESCRIPTION` says `License: Apache License (== 2.0)`. Apache-2.0 section 4(d) asks a redistributed
copy to carry the NOTICE: before `R CMD build` for distribution, `mkdir -p r/mojolearn/inst &&
cp NOTICE r/mojolearn/inst/NOTICE` (not committed, so the two cannot drift).

## Not covered

- GPU devices (the C API serves `MOJOLEARN_DEVICE_CPU` only in version 1), numeric modes other than
  the library's compiled one.
- The other estimators (about 150 in the Python adapter) and the other operations (predict_proba,
  score, inverse_transform, partial_fit, feature importances, out-of-bag).
- Some parameters of the four Python classes: KMeans `init` as a matrix / `init_centroids`, `verbose`,
  `copy_x`; Ridge `solver`, `normalize`, a 2-D y; the forests' `class_weight`, `oob_score`,
  `max_samples`, `ccp_alpha`, `max_leaf_nodes`, `min_impurity_decrease`, `min_weight_fraction_leaf`,
  `n_bins`, `n_streams`, `max_batch_size`, `inference_engine` (the slots take the documented defaults);
  `numeric_mode` and `device` everywhere.
- saveRDS of a model object itself (refused; use the save / restore pair).
- Roxygen / `man/` pages: the docs are this file and the comments in `R/`.

## Findings for the C API lane, and their status at ABI 2

| # | finding (ABI 1) | ABI 2 | R adapter |
|---|---|---|---|
| 1 | no output buffer at fit | fit takes `fit_output` + dst | KMeans labels from the fit |
| 2 | admission was the Python adapter's | the library admits, Python's words | R-side duplicates removed |
| 3 | float32 row-major only | unchanged, documented | one copy per call stays |
| 4 | no word for random_state=None | defaults: None is seed 0 (Python's reading) | NULL keeps the library's word |
| 5 | no import | `mojolearn_member_import`, export by index with name / count | `mojolearn_save_state` / `_restore_state` |
| 6 | forest defaults re-encoded per adapter | `mojolearn_member_defaults` | every family starts from it; no hard-coded words |
| 7 | no fitted-shape query | `mojolearn_member_shape` | `print`, `n_features_in` |
| 8 | loading in an R process unverified | the C test passes | still to be run by the orchestrator |

Still open for the C API lane: hyperparameter range checks (n_clusters >= 1, alpha >= 0, ...) are done
in R because the library does not do them; labels to codes stays an adapter job; whether a state saved
on one machine restores on another of a different byte order is not addressed (the blocks are raw bytes).
