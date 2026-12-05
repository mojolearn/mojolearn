# r/: the R adapter (first slice)

`r/mojolearn/` is an R source package that uses the mojolearn core through its flat C API
(`capi/mojolearn_core.h`, library `libmojolearn_core`) and nothing else: no Python, no `reticulate`,
no `Rcpp`, nothing from the Python adapter (`bindings/`). It is the second adapter beside
`bindings/`, and the test that the core boundary is language-neutral: everything it needs comes from
the header, and what the header lacks is listed below as findings rather than copied from Python.

The glue is written against `mojolearn_core.h` at lane CAPI commit `f341a65731`
(`MOJOLEARN_CORE_ABI_VERSION 1`). At load time every call compares the library's
`mojolearn_core_abi_version()` with the header's and refuses a mismatch in words.

## What the slice covers

Host CPU only, fit and predict / transform, four estimators. Parameter names and defaults are the
Python classes' where the slice passes them.

| R | core family | operations used |
|---|---|---|
| `standard_scaler(with_mean = TRUE, with_std = TRUE)`; `fit(m, X)`, `transform(m, X)`, `predict(m, X)` | `MOJOLEARN_FAMILY_SCALER` (kind 0) | new, fit, outputs, call TRANSFORM, free |
| `kmeans_fit(X, n_clusters = 8, init = "k-means++", n_init = 1, max_iter = 300, tol = 1e-4, random_state = 0, metric = "euclidean", oversampling_factor = 2)`; `predict`, `centers`, `$cluster` | `MOJOLEARN_FAMILY_KMEANS` | new, fit, outputs, call PREDICT, export BLOCK_FAMILY, free |
| `linear_regression(fit_intercept = TRUE)`, `ridge(alpha = 1, fit_intercept = TRUE)`; `fit(m, X, y, sample_weight = NULL)`, `predict`, `coef` | `MOJOLEARN_FAMILY_LINEAR` (kind 0 / 1) | new, fit, outputs, call PREDICT, export COEF and SCALARS, free |
| `random_forest("classifier" / "regressor", n_estimators = 100, criterion, max_depth = NULL, min_samples_split = 2, min_samples_leaf = 1, max_features ("sqrt" / 1.0), bootstrap = TRUE, random_state = NULL)`; `fit(m, X, y, sample_weight = NULL)`, `predict` | `MOJOLEARN_FAMILY_FOREST` (kind 0 / 1, RF layout) | new, fit, outputs, call PREDICT, free |

Every model is an S3 object (`mojolearn_model` plus its estimator class); `print` names the estimator,
its parameters and its fitted shape. `fit` returns a NEW fitted model (R value semantics); the
unfitted model is unchanged. KMeans clusters and classifier codes are 1-based in R (the core's are
0-based); a classifier's `y` may be a factor, character or whole-number vector and `predict` returns a
factor with the fit's levels.

The R side checks TYPE and RANK only (numeric matrix or data frame of numeric columns, flags, counts,
choices). It sets no value policy: NA / NaN / Inf and a wrong column count go to the core unchanged,
and the core's own refusal text is the R error (`mojolearn core: <text>`).

## What is copied at the boundary, and when

The core's members take dense row-major float32 (header, "DTYPES"); R holds column-major doubles or
32-bit integers. Per call the glue makes:

- ONE copy of X: column-major double / integer to row-major float32, in C, into an `R_alloc` buffer
  (reclaimed by R when the call returns or raises). Values are ROUNDED to float32 here. An integer NA
  becomes NaN, a double NA stays NaN.
- one copy each of y (float32, or int32 class codes for a classifier) and of sample weights (float32).
- ONE copy of the output: the core writes row-major float32 / int32 into an `R_alloc` buffer; the glue
  writes the column-major R result from it.
- `centers()` and `coef()` call `mojolearn_member_export` twice (size, then copy into an `R_alloc`
  buffer) and copy once into the R result.

No conversion is done per row or per element in R code. A later version can avoid the X copy if the
C API takes float64 or a column-major (per-column stride) view (finding 3).

## The model state

The fitted state belongs to the core. R holds its handle in an external pointer (address: a malloc'd
`{family, state}` pair) with a C finalizer (`R_RegisterCFinalizerEx`, also at R exit) that calls
`mojolearn_member_free` exactly once, frees the pair, clears the pointer and retags it
`mojolearn_freed`. A cleared pointer is never dereferenced: every call refuses it with a clear error.

`saveRDS()` / `save()` of a fitted model: R writes an external pointer WITHOUT its address, so the
restored model has a NULL pointer. It is refused in words ("this model's native state does not survive
saveRDS / readRDS, save / load or a new R session ... refit the model"), `is_live(model)` is `FALSE`
and `print` says the state is gone. Saving a model is NOT supported in this slice (finding 5).

## Building and testing (on a machine with R; nothing here was compiled or run)

R >= 4.0 and a C compiler; `testthat` (>= 3) for the tests. From the repository root:

```
# 1. the core library (capi/README.md; lane CAPI's build)
pixi run capi-build          # build/capi/libmojolearn_core.dylib (.so on Linux)

# 2. the R package, told where the header and the library are
MOJOLEARN_CAPI_DIR=$PWD/capi MOJOLEARN_LIB_DIR=$PWD/build/capi \
    R CMD INSTALL r/mojolearn
#    or: R CMD INSTALL --configure-args="--with-mojolearn-capi=$PWD/capi --with-mojolearn-lib=$PWD/build/capi" r/mojolearn

# 3. the tests
Rscript -e 'install.packages("testthat", repos = "https://cloud.r-project.org")'   # once
Rscript -e 'testthat::test_dir("r/mojolearn/tests/testthat", package = "mojolearn", load_package = "installed")'
#    or a full check (undocumented exports warn: there is no man/ in this slice):
MOJOLEARN_CAPI_DIR=$PWD/capi MOJOLEARN_LIB_DIR=$PWD/build/capi R CMD build r/mojolearn && \
    MOJOLEARN_CAPI_DIR=$PWD/capi MOJOLEARN_LIB_DIR=$PWD/build/capi R CMD check mojolearn_0.0.0.9000.tar.gz
```

`r/mojolearn/configure` checks both directories (the header, `libmojolearn_core.so` or `.dylib`)
and writes `src/Makevars` from `src/Makevars.in`: `-I$MOJOLEARN_CAPI_DIR`,
`-L$MOJOLEARN_LIB_DIR -lmojolearn_core` and an rpath to `$MOJOLEARN_LIB_DIR`, so the installed package
loads the library without `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`. If the library moves, reinstall.

The tests (`r/mojolearn/tests/testthat/`): the scaler and KMeans cases of
`core/tests/core_member_smoke.mojo` (same data, same expected values and tolerances), an exactly
solvable LinearRegression system and a closed-form Ridge, two RandomForest sanity cases, a
column-major / row-major case (a non-square, non-symmetric X), the core's own refusal text for a wrong
column count at transform / predict (scaler, KMeans, LinearRegression), 1,000 models created and
dropped then `gc()`, an explicit double free, and a `saveRDS` / `readRDS` refusal.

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
- Saving / loading a fitted model (above).
- Roxygen / `man/` pages: the docs are this file and the comments in `R/`.

## Findings for the C API lane

1. **No output buffer at fit.** `mojolearn_member_fit` has no `dst` (the member's `fit_output`), so
   KMeans training labels (`$cluster`) are a second PREDICT pass over X after the fit: one more pass,
   and not guaranteed identical to the fit's own last assignment (scikit-learn's `labels_`).
2. **Admission (finite X, shapes) is the caller's.** The linear member's fit and predict entries do
   not test finiteness ("the caller's UNPACK admits the data", glm/linear_member.mojo), the forest
   takes "X finite: the caller's admission" (core/forest_member_run.mojo); today that admission is in
   the Python adapter. The R adapter passes NaN through as told, so a NaN in X may come back as a NaN
   prediction instead of the refusal Python gives. The C API should run the admission so every adapter
   gets one policy.
3. **float32 row-major only.** R's doubles are rounded to float32 and transposed in one copy per
   call. A float64 X, or a column-major view (a column stride: `MemberMatrix` already has `stride`
   for rows), would remove the copy and the rounding.
4. **No "no seed" word.** Python's `random_state=None` has no C API meaning; the forest's slot 13
   default is 0, so R maps `NULL` to seed 0 (deterministic). The header should say what None is
   (fresh entropy or a fixed default) and give a word for it.
5. **No import.** The header lists `MOJOLEARN_OP_IMPORT` but no function serves it ("have their own
   functions": export has one, import does not), so an adapter cannot restore a saved model; with
   `mojolearn_member_import` (and an export of every block by index) R could serialize models through
   a `refhook` or an explicit `save_model()`.
6. **Hyperparameter defaults live with the caller.** The forest's 13 + 48 words need every slot's
   default (n_bins 128, n_streams 4, max_batch_size 4096, max_depth 2147483647, ...) re-encoded by
   each adapter. A `mojolearn_member_defaults(family, kind, params, cap, *n)` (the family's default
   word block, which the caller edits) or named setters would keep them in one place.
7. **No fitted-shape query.** There is no call for a fitted state's feature count or class count; R
   keeps its own copy for `print`. A `mojolearn_member_info(family, state, ...)` would let any adapter
   ask.
8. Not verified by any run here: whether `libmojolearn_core` loads in an R process at all (Mojo
   runtime libraries beside R's), and the behaviour beside a Python image in one process (capi/README).
