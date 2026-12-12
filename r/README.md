# Mojolearn for R

Mojolearn is beta. `r/mojolearn/` is an R source package that uses the Mojolearn core through its flat C API
(`src/capi/mojolearn_core.h`, the interface version the wrappers were generated for: `.onLoad` refuses any other;
library `libmojolearn_core`) and nothing else: no Python, no `reticulate`,
no `Rcpp`, nothing from the Python adapter (`bindings/`). It is built the way every non-Python adapter is
(src/capi/README.md "ADDING A LANGUAGE"):

- a small hand-written RUNTIME, generic over estimators: `R/model.R` (R values to the core's named values,
  labels to class codes and back, S3 dispatch, save / restore) and `src/mojolearn_glue.c` (the `.Call` entry
  points `ml_abi_check`, `ml_new_named`, `ml_method`, `ml_fit`, `ml_call`, `ml_attribute`, `ml_shape`,
  `ml_save`, `ml_restore`, `ml_is_live`, `ml_free`: no entry names an estimator);
- WRAPPERS GENERATED from `src/capi/mojolearn_api.json` by `python3 tools/ops/gen_adapters.py --lang r`:
  `R/estimators_generated.R` (one constructor per estimator with the Python signature's names, order and
  defaults, and the data the runtime reads), `NAMESPACE`, and the conformance cases
  `tests/testthat/helper-conformance_generated.R`. Never edit them; edit `src/core/schema/*.json` and run
  `python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py`.

No R file holds a default, a choice list, a value check, a word position or where an attribute is stored:
a model is made BY NAME (`mojolearn_estimator_new_named`, the core's defaults), every invalid value is refused
by the core with the Python door's words at the stage Python refuses it (the constructor's checks when the R
constructor runs, the others at `fit`), and attributes are read by name (`attribute(model, "coef_")`). The
R error is the core's text.

`.onLoad` refuses a library of another C API version or another estimator schema (the hash the wrappers were
generated from, the header's and the library's must agree), naming both.

## What the package offers

The package runs on the column of the core library it is installed against. Every estimator and public function
of the manifest the R runtime has a form for (the generated file's header lists each one left out, with its
reason), for example `standard_scaler()`, `k_means()`, `ridge()`, `random_forest_classifier()` (every parameter of
the Python class, same names, order and defaults; Python's keyword-only parameters come after `...`, so they are
given by name: `standard_scaler(FALSE)` is refused, not read as `copy = FALSE`), and every method the schema lists through generics: `fit`, `predict`,
`transform`, `inverse_transform`, `predict_proba`, `fit_predict`, `fit_transform`, `score`, plus
`attribute(model, name)` for every fitted attribute. R's idiom on top (tools/ops/adapter_templates/r_template.py):
`kmeans_fit(X, ...)` fits at once and keeps the training clusters in `$cluster` (as `stats::kmeans`),
`random_forest("classifier" / "regressor", ...)` chooses the forest, `centers()` reads `cluster_centers_`,
`coef()` is `stats::lm`'s `(Intercept)` then one per feature.

Names follow the core, with one rule of R's: attaching the package never hides a function of R (base, stats,
utils, graphics, grDevices, methods, or testthat in the tests). A name of the core that is one of those takes R's
suffix: a constructor or a method `_model` (`arima_model()`, `eval_model(layer)`, `sum_model()`, Session's
`sub_model`, an optimizer's `step_model`), a top-level function or constant `_` (`solve_`), a module's environment
`_fns`. Each renamed name's help page gives its core name. `eval`, `names`, `sum`, `sub` and `local` stay R's own.

Methods of several outputs (`kneighbors`, `predict(return_std = TRUE)`) return a named list in Python's tuple order;
`get_feature_names_out` returns a character vector. Row, column and node positions (kneighbors' indices, a
splitter's train / test rows, `support_`) count from 1, as R does, and a position parameter is given from 1; "no
position" is `-1`, as in every language. A method that returns a Python result object (STL's `fit`) returns a named list of its
fields, the fitted model in its attribute `"model"`. An array-valued keyword (`exog`, `lengths`, `classes`) is
given by name. Python's `out=` is not taken: R values are not written in place, the output is returned.

Bioconductor (hand-written glue, `R/single_cell.R`): `sce_run(x, "pp.pca", ...)` and its namespaces
(`sce_pp$normalize_total(x)`, `sce_pp$log1p(x)`, `sce_pp$highly_variable_genes(x)`, `sce_pp$pca(x)`,
`sce_pp$neighbors(x)`, `sce_tl$umap(x)`, `sce_tl$leiden(x)`, `sce_gr$spatial_neighbors(x)`, ...) run Scanpy's and
Squidpy's functions on a `SingleCellExperiment` by the core's single-cell plan (the same plan as Python's AnnData
front-end) and return the same experiment with the results where Bioconductor tools read them. `SingleCellExperiment`
is a Suggest, checked when `sce_run()` is called. Worked example: `?"mojolearn-single-cell"`.

Every model is an S3 object (`mojolearn_model` plus its estimator's class); `print` names the estimator, its
parameters and its fitted shape. `fit` returns a NEW fitted model (R value semantics); the unfitted model is
unchanged. Cluster labels are ids from 0, as in every language (DBSCAN's noise is `-1`); a classifier's `y` may
be a character vector or a factor (its labels go to the core as text: the core encodes them, and
`attribute(model, "classes_")` is the labels SORTED AS PYTHON SORTS THEM, by code point, so `"B"` comes before `"a"`;
a factor is read as its labels, so the classes follow that sorted order and not the factor's level order, and a
level with no row is no class; `predict` returns a factor whose levels are the classes, `predict_proba`'s columns
are in that order), a logical vector (the core keeps the labels as booleans: `classes_` is `c(FALSE, TRUE)`, `predict` returns
TRUE / FALSE, as in MATLAB) or a
NUMERIC vector of labels (ABI 6: the core encodes them, `predict` returns the labels as numbers, `classes_` the sorted
classes; a non-integral or NaN label is refused in the core's words). A fit on text labels is not digested
(`fitted_digest` is refused in words, as Python's `digest_` of a fit on str labels). `fit(model, X, y, feature_importances = TRUE)`: a fit's keywords go by name to the core (an unknown one
is refused in Python's words). Ridge's `y` may be a matrix, one column per target. A value R holds is passed as the core's kind: NULL is None, TRUE / FALSE a bool, a string a
str, an R integer an int, a `bit64::integer64` an int (its exact 64 bits), a double an int when the parameter
takes an int and the double is whole, and either the parameter takes no float or the double is above 1 in
magnitude (`n_clusters = 8`; `max_features = 3` is a count, `max_features = 0.5` a fraction), else a float. An
int reaches the core as an exact int64 (a whole double above 2**53 too); one outside int64 is refused. A numeric,
integer or logical vector of other than one element, or a matrix, goes to the core AS R HOLDS IT and the core reads
it by the parameter's type: a tuple or list (`feature_range = c(2, 3)`), an array (a vector, or a matrix), exact
integers (R integers, `bit64::integer64`), a boolean mask (a logical vector), positions from 1; one string is a list of
one where the parameter takes a list of texts. A named numeric vector or a named list is a mapping (its names are the
keys). An NA, or an array of more than two dimensions, is refused in R (it is not one value the core takes).

`get_params(model)` is the core's whole answer, one call: a named list of every parameter (a nested model is the R
model you gave). `attribute(model, name)` answers what Python's attribute answers, assembled by the core where Python
builds it (a composed object such as `monitor_` a named list of its fields, keyed models a named list, a byte text a
string). A `ParameterGrid` or `ParameterSampler` candidate (`grid[[i]]`, and the list of all of them) is the
candidate's VALUES, a named list of parameter to value, as Python's `ParameterGrid[i]` answers. (Changed in this
version: before, a candidate answered the position of each value in its parameter's list of candidates.)

A refusal of the core is an R error of its Python class (`tryCatch(..., ValueError = )`), its message the core's
text without its field lines; each field line is a field of the condition (`e$source`), an import's per-construct
refusals `e$problems`. The core names these parts; R reads them, never the text.

INPUT ADMISSION is the library's (src/capi/README.md "Admission", the Python doors' words). The R side checks R
TYPES only (numeric or logical matrix, or a data frame / tibble of double, integer or logical columns; a Date,
date-time, list or integer64 column refused naming it; numeric vectors) and hands a classifier's labels to the core as they are (text packed once
into one UTF-8 buffer; an NA label is refused by the glue, a value the core cannot see in text): the core encodes
every label, text and numbers alike. Tables (R/frames.R): a fit from named columns keeps
the names in the R model (the core's schema has no feature names) and a later call with a named table is
reordered to them by name, a missing / unseen / repeated name refused; outputs keep the input's row names; a core
NaN refusal of an input holding R's NA says so. THE TABLE X (src/capi/mojolearn_core.h "A TABLE X"): a data frame with
character or factor columns is passed as ONE borrowed `mojolearn_table` (`MOJOLEARN_X_TABLE`), column by column, never
made a matrix: double columns by pointer (integer and logical ones as doubles, R's NA kept NaN), a factor by its
integer codes with `MOJOLEARN_COLUMN_ONE_BASED` (NA_integer_ missing; no code shifted) and its levels, a character
column laid out once as text cells (NA_character_ the missing category). Gradient boosting reads them where
`cat_features` names them (fit, predict, and a fit's `eval_set` X); every other estimator's core refuses a text column
in words. LIFETIME: the table is lent for the one call (the glue's descriptors are R_alloc'd for the .Call and the data
frame is its argument); the fitted model keeps its own copy of the categories. Articles: [Fitting from a data frame or tibble](articles/data_frames.md)
and [Using Mojolearn with tidymodels](articles/tidymodels.md) (the parsnip engine "mojolearn", R/tidymodels.R:
registered when parsnip loads; parsnip, generics, workflows, recipes, tibble and dplyr are Suggests only).

## What is copied at the boundary, and when

The core's members take dense row-major float32 (header, "DTYPES"); R holds column-major doubles or 32-bit
integers. Per call:

- X is passed AS IT IS (`MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR`): the core casts it ONCE into
  row-major float32 with the Python door's cast (src/core/member_host_door.mojo `member_host_cast` over
  src/core/admitted_input.mojo `admitted_cast_f32`, split over the host's cores; values are ROUNDED to float32 there). An integer matrix is made double in R first so that an NA
  stays NaN (one R copy, integer matrices only).
- A regressor's y (a vector, or Ridge's matrix of targets) and the sample weights are passed as R's doubles: the
  core casts them once (ABI 6); a classifier's numeric labels as R's doubles (the core encodes them); its text
  labels' int32 codes without a copy (R integers are int32).
- Every OUTPUT is allocated by the glue as the R matrix or vector it becomes (doubles for float outputs and labels,
  integers for cluster numbers and codes) and WRITTEN BY THE CORE in R's dtype and column-major layout (ABI 6,
  src/core/member_convert.mojo, once, over the host's cores): a predict, a transform, a fit output (KMeans' training
  labels for `fit_predict` / `kmeans_fit`), and `attribute()` (`centers()`, `coef()`). No copy is made in the glue.
- A function that takes float32 (or float16) only and refuses float64 by design (`cross_vendor$ordered_fold`,
  `cross_vendor$fold_pair`, `parallel_training$ordered_sum_gradients`, `models_safetensors$widen_f16`) takes R's
  float value: `as_float32(x)` / `as_float16(x)` (the core rounds once, `array_astype`) hold the elements' IEEE
  bytes in a raw vector of class `mojolearn_float32` / `mojolearn_float16`, sent by pointer as that dtype with no
  cast; a float32 output of such a call is answered in the same class, and `as.numeric()` gives the exact doubles.
- `mojolearn_save_state()` copies each block's bytes once into a raw vector (`mojolearn_member_export` per block).
- Complex arrays: R has only complex128, so a complex64 result comes back widened exactly (no rounding is added by
  the adapter), and a complex input to a parameter that takes complex64 is passed as complex128 and rounded once to
  complex64 in the core, by the core's rule.

No conversion is done per row or per element in R code or in the glue.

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

## Building and testing

R >= 4.0, a C compiler and `testthat` (>= 3). From the repository root (`REPO`):

```
cd "$REPO"
pixi run capi-build                      # build/capi/libmojolearn_core.dylib (.so on Linux)
export MOJOLEARN_CAPI_DIR="$REPO/src/capi"
export MOJOLEARN_LIB_DIR="$REPO/build/capi"
export MOJOLEARN_RUNTIME_LIB_DIR="$REPO/.pixi/envs/default/lib"   # libKGENCompilerRTShared, libAsyncRTMojoBindings
R CMD INSTALL r/mojolearn
Rscript -e 'testthat::test_dir("r/mojolearn/tests/testthat", package = "mojolearn", load_package = "installed")'
#    or a full check:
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

A GPU column: build its library (`pixi run capi-build --target sm_89 --mode identical` on Linux, `--target
metal` on macOS) and install with `MOJOLEARN_LIB_NAME=mojolearn_core_sm_89_identical` (or
`--with-mojolearn-lib-name=...`): every model of the package then runs on that GPU, in that numeric mode
(`mojolearn_column()` says which; src/capi/README.md "The libraries").

The tests (`r/mojolearn/tests/testthat/`): the scaler and KMeans cases of
`src/core/tests/core_member_smoke.mojo` (same data, same expected values and tolerances), an exactly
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

- A numeric mode other than the loaded library's: an `identical` library answers `numeric_mode = "fast"` with its
  `identical` kernels, and a `fast` library refuses `"identical"`, naming the library to install instead.
- saveRDS of a model object itself (refused; use the save / restore pair).
- The names the generated file's header lists as left out, each with its reason.
