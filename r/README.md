# r/: the R adapter (a runtime plus wrappers generated from data)

`r/mojolearn/` is an R source package that uses the mojolearn core through its flat C API
(`capi/mojolearn_core.h` ABI 5, library `libmojolearn_core`) and nothing else: no Python, no `reticulate`,
no `Rcpp`, nothing from the Python adapter (`bindings/`). It is built the way every non-Python adapter is
(capi/README.md "ADDING A LANGUAGE"):

- a small hand-written RUNTIME, generic over estimators: `R/model.R` (R values to the core's named values,
  labels to class codes and back, S3 dispatch, save / restore) and `src/mojolearn_glue.c` (the `.Call` entry
  points `ml_abi_check`, `ml_new_named`, `ml_method`, `ml_fit`, `ml_call`, `ml_attribute`, `ml_shape`,
  `ml_save`, `ml_restore`, `ml_is_live`, `ml_free`: no entry names an estimator);
- WRAPPERS GENERATED from `capi/mojolearn_api.json` by `python3 tools/ops/gen_adapters.py --lang r`:
  `R/estimators_generated.R` (one constructor per estimator with the Python signature's names, order and
  defaults, and the data the runtime reads), `NAMESPACE`, and the conformance cases
  `tests/testthat/helper-conformance_generated.R`. Never edit them; edit `core/schema/*.json` and run
  `python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py`.

No R file holds a default, a choice list, a value check, a word position or where an attribute is stored:
a model is made BY NAME (`mojolearn_estimator_new_named`, the core's defaults), every invalid value is refused
by the core with the Python door's words at the stage Python refuses it (the constructor's checks when the R
constructor runs, the others at `fit`), and attributes are read by name (`attribute(model, "coef_")`). The
R error is the core's text.

`.onLoad` refuses a library of another C API version or another estimator schema (the hash the wrappers were
generated from, the header's and the library's must agree), naming both.

## What the package offers

Host CPU only. The estimators of the core schema: `standard_scaler()`, `min_max_scaler()`, `k_means()`,
`linear_regression()`, `ridge()`, `random_forest_classifier()`, `random_forest_regressor()` (every parameter of
the Python class, same names, order and defaults; Python's keyword-only parameters come after `...`, so they are
given by name: `standard_scaler(FALSE)` is refused, not read as `copy = FALSE`), and every method the schema lists through generics: `fit`, `predict`,
`transform`, `inverse_transform`, `predict_proba`, `fit_predict`, `fit_transform`, `score`, plus
`attribute(model, name)` for every fitted attribute. R's idiom on top (tools/ops/adapter_templates/r_template.py):
`kmeans_fit(X, ...)` fits at once and keeps the training clusters in `$cluster` (as `stats::kmeans`),
`random_forest("classifier" / "regressor", ...)` chooses the forest, `centers()` reads `cluster_centers_`,
`coef()` is `stats::lm`'s `(Intercept)` then one per feature.

Every model is an S3 object (`mojolearn_model` plus its estimator's class); `print` names the estimator, its
parameters and its fitted shape. `fit` returns a NEW fitted model (R value semantics); the unfitted model is
unchanged. Cluster numbers are 1-based in R (the method's role says "cluster labels"); a classifier's `y` may
be a factor, character or whole-number vector and `predict` returns a factor with the fit's levels (the role
"class codes"). A value R holds is passed as the core's kind: NULL is None, TRUE / FALSE a bool, a string a
str, an R integer an int, a `bit64::integer64` an int (its exact 64 bits), a double an int when the parameter
takes an int and the double is whole, and either the parameter takes no float or the double is above 1 in
magnitude (`n_clusters = 8`; `max_features = 3` is a count, `max_features = 0.5` a fraction), else a float. An
int reaches the core as an exact int64 (a whole double above 2**53 too); one outside int64 is refused. A numeric
vector of other than one element is a tuple where the parameter takes one (`feature_range = c(2, 3)`). An NA, any
other vector or a matrix is refused in R (it is not one value the core takes).

INPUT ADMISSION is the library's (capi/README.md "Admission", the Python doors' words). The R side checks R
TYPES only (numeric matrix or data frame of numeric columns, numeric vectors) and turns a classifier's labels
into codes (an NA label is refused in R because it has no code).

## What is copied at the boundary, and when

The core's members take dense row-major float32 (header, "DTYPES"); R holds column-major doubles or 32-bit
integers. Per call:

- X is passed AS IT IS (`MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR`, ABI 5): the core casts it ONCE into
  row-major float32 with the Python door's cast (core/member_host_door.mojo `member_host_cast` over
  core/admitted_input.mojo `admitted_cast_f32`, split over the host's cores; values are ROUNDED to float32 there). An integer matrix is made double in R first so that an NA
  stays NaN (one R copy, integer matrices only).
- A regressor's y is passed as doubles (the core casts it); a classifier's int32 codes are passed without a copy
  (R integers are int32). Sample weights are converted to float32 in the glue (the API takes float32 weights).
- ONE copy of the output: the core writes row-major float32 / int32 into an `R_alloc` buffer; the glue writes the
  column-major R result from it.
- `attribute()` (and `centers()`, `coef()`) call `mojolearn_estimator_attribute` twice (size, then copy into an
  `R_alloc` buffer) and copy once into the R result; `mojolearn_save_state()` does the same with
  `mojolearn_member_export` per block.
- KMeans' training labels (`fit_predict`, `kmeans_fit`) are written by the fit itself (`fit_output` PREDICT) into
  an `R_alloc` int32 buffer, then copied once into the R vector.

No conversion is done per row or per element in R code.

## The model state

The fitted state belongs to the core. R holds its handle in an external pointer (address: a malloc'd
`{family, state, estimator name}` record) with a C finalizer (`R_RegisterCFinalizerEx`, also at R exit) that calls
`mojolearn_member_free` exactly once, frees the pair, clears the pointer and retags it
`mojolearn_freed`. A cleared pointer is never dereferenced: every call refuses it with a clear error.

`saveRDS()` / `save()` of a fitted MODEL: R writes an external pointer WITHOUT its address, so the
restored model has a NULL pointer. It is still refused in words ("this model's native state does not
survive saveRDS / readRDS ... save it with mojolearn_save_state() ..."), `is_live(model)` is `FALSE`
and `print` says the state is gone.

The supported way: `saved <- mojolearn_save_state(model)` exports every fitted block by index
(`mojolearn_member_export` with `MOJOLEARN_BLOCK_BY_INDEX`: name, shape, dtype, bytes as an R raw
vector) together with the model (its estimator name and named values), the class count, the C API version
and the schema hash: plain R data that `saveRDS()` writes. `mojolearn_restore_state(saved)` makes a new
state BY NAME from the same named values and imports every block (`mojolearn_member_import`, the last with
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

- GPU devices (the C API serves `MOJOLEARN_DEVICE_CPU` only), numeric modes other than the library's compiled
  one (`numeric_mode = "fast"` is refused by the core in words).
- Estimators without a schema file yet (the family wave adds them: one JSON file, both generators, no R code).
- Values the schema has no kind for: KMeans `init` as a matrix / `init_centroids`, the forests'
  `class_weight` as a list, MinMaxScaler's `feature_range` tuple.
- Fit-time keywords (RandomForest `fit(..., feature_importances = TRUE)`): the schema's methods carry no
  parameters yet, so `attribute(m, "feature_importances_")` is refused by the core.
- saveRDS of a model object itself (refused; use the save / restore pair).
- Roxygen / `man/` pages: the docs are this file and the comments in `R/` (the generated constructors carry
  each parameter's one-line doc).
