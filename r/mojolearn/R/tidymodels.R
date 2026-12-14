# SPDX-License-Identifier: Apache-2.0
# THE TIDYMODELS ENGINE "mojolearn" (hand-written runtime, R's idiom only; lane R-FRAMES). parsnip, generics,
# workflows and recipes are Suggests: nothing here runs, and nothing is loaded, unless the user loads parsnip. When
# parsnip's namespace is (or later becomes) loaded, the engine is registered in parsnip's model database for the
# models below. Glue: a parsnip argument is renamed to the estimator's parameter (and, where the two count
# differently, converted once per fit: `mtry` a column count, `penalty` of logistic_reg as C = 1 / penalty); the
# estimator, its defaults, checks and refusals are the core's, through the same constructors and fit() as any
# other call. No arithmetic on data, nothing per row.

# parsnip model -> its modes (each the R constructor it makes), its main arguments (each the dials function that
# tunes it: parsnip's own choice for the same argument) and the prediction types each mode serves. An argument or a
# type is listed only where the estimator serves it.
.ml_parsnip_models <- list(
  rand_forest = list(
    modes = c(classification = "random_forest_classifier", regression = "random_forest_regressor"),
    args = c(mtry = "mtry", trees = "trees", min_n = "min_n"),
    types = list(classification = c("class", "prob"), regression = "numeric")),
  decision_tree = list(
    modes = c(classification = "decision_tree_classifier", regression = "decision_tree_regressor"),
    # cost_complexity is registered only to be refused in words (parsnip drops an unregistered argument silently)
    args = c(tree_depth = "tree_depth", min_n = "min_n", cost_complexity = "cost_complexity"),
    types = list(classification = c("class", "prob"), regression = "numeric")),
  linear_reg = list(
    modes = c(regression = "linear_regression"),
    args = c(penalty = "penalty", mixture = "mixture"),
    types = list(regression = "numeric")),
  logistic_reg = list(
    modes = c(classification = "logistic_regression"),
    args = c(penalty = "penalty", mixture = "mixture"),
    types = list(classification = c("class", "prob"))),
  nearest_neighbor = list(
    modes = c(classification = "k_neighbors_classifier", regression = "k_neighbors_regressor"),
    args = c(neighbors = "neighbors", weight_func = "weight_func", dist_power = "dist_power"),
    types = list(classification = c("class", "prob"), regression = "numeric")),
  svm_rbf = list(
    modes = c(classification = "svc", regression = "svr"),
    args = c(cost = "cost", rbf_sigma = "rbf_sigma", margin = "svm_margin"),
    types = list(classification = c("class", "prob"), regression = "numeric")),
  svm_poly = list(
    modes = c(classification = "svc", regression = "svr"),
    args = c(cost = "cost", degree = "prod_degree", scale_factor = "scale_factor", margin = "svm_margin"),
    types = list(classification = c("class", "prob"), regression = "numeric")),
  svm_linear = list(
    modes = c(classification = "linear_svc", regression = "linear_svr"),
    args = c(cost = "cost", margin = "svm_margin"),
    types = list(classification = "class", regression = "numeric")),
  mlp = list(
    modes = c(classification = "mlp_classifier", regression = "mlp_regressor"),
    # dropout is registered only to be refused in words when it is not 0 (the estimator has none)
    args = c(hidden_units = "hidden_units", penalty = "penalty", epochs = "epochs", learn_rate = "learn_rate",
             activation = "activation", dropout = "dropout"),
    types = list(classification = c("class", "prob"), regression = "numeric"))
)

# (lane adapters2, ABI 14 row 33: parsnip's arguments are translated by the CORE, mojolearn_estimator_new_framework
# ("parsnip", model, mode, arguments by parsnip's names): the renames, the counts, penalty as C = 1 / penalty, the
# elastic net choice, the activation and weighting names and every refusal in words; the R copy
# `.ml_parsnip_translate` is gone)
# The engine's fit function, called by parsnip by name (set_fit's func = c(pkg = "mojolearn", fun =
# "mojolearn_parsnip_fit"), the standard pattern: parsnip writes `mojolearn::mojolearn_parsnip_fit(x = , y = , <main
# arguments by parsnip's names>, <set_engine() arguments>, parsnip_model = , parsnip_mode = )`; the last two are
# set_fit's string defaults). The estimator made by its constructor from the translated values, fitted on x and y
# by the package's fit(). Returns the fitted mojolearn model (parsnip keeps it as the model_fit's `fit`). Called once
# per parsnip fit. (AUDIT-RFRAMES: replaces an S3 object put in the call as a default, which relied on parsnip
# inlining a non-scalar default.)
mojolearn_parsnip_fit <- function(x, y, parsnip_model, parsnip_mode, ...) {
  spec <- .ml_parsnip_models[[parsnip_model]]
  if (is.null(spec) || !(parsnip_mode %in% names(spec$modes))) {
    stop(sprintf("mojolearn_parsnip_fit() serves parsnip's %s; got the model '%s' in mode '%s'",
                 paste(names(.ml_parsnip_models), collapse = ", "), format(parsnip_model), format(parsnip_mode)),
         call. = FALSE)
  }
  # ABI 14 (row 33; lane adapters2): the core makes the state from parsnip's description (its arguments by parsnip's
  # names and set_engine()'s by the estimator's, as given: no type sorting here) and names its class
  v <- .ml_values("", list(...), readings = NULL)
  state <- .ml_classed(.Call(C_ml_new_framework, "parsnip", parsnip_model, parsnip_mode, v$keys, v$kinds, v$numbers,
                             v$integers, v$bits, v$texts, v$tuples))
  cls <- .ml_state_class(state)
  .Call(C_ml_name_state, state, cls)
  fit.mojolearn_model(.ml_wrap_state(state, cls), x, y)
}

# parsnip's prob predictions: the probability matrix as a data frame whose columns are in the outcome's LEVEL order
# (object$lvl, parsnip's convention: .pred_<level> in the order of the levels); parsnip names the columns
# .pred_<level>. The core's columns are its classes_ order (the labels sorted as Python sorts them, lane A2-R): the
# columns are selected by name into the level order (one column permutation per prob prediction, no arithmetic); a
# level with no row at fit is no class of the core and has no column, as scikit-learn drops it.
.ml_parsnip_prob <- function(result, object) {
  lvl <- object$lvl
  if (!is.null(lvl) && !is.null(colnames(result))) {
    lvl <- lvl[lvl %in% colnames(result)]
    if (!identical(lvl, colnames(result))) result <- result[, lvl, drop = FALSE]
  }
  out <- as.data.frame(result, stringsAsFactors = FALSE)
  rownames(out) <- NULL
  out
}

# parsnip's class predictions: the predicted labels as a plain character vector, which parsnip turns into a factor
# with the fitted levels (object$lvl) in their order. A plain vector is the form every parsnip version coerces
# (AUDIT-RFRAMES: the factor predict() returns carries row names, and older parsnip coerced is.vector() results only).
.ml_parsnip_class <- function(result, object) as.character(unname(result))

# Contracts (parsnip's set_pred value): func is called as func(<args>) with `object` the model_fit and `new_data`
# the predictors after parsnip's own encoding; post(result, object) returns, for numeric, a vector (parsnip unnames
# it and makes .pred), for class, a vector (parsnip makes the .pred_class factor), for prob, a data frame whose
# column names are the class levels (parsnip prefixes .pred_).
.ml_parsnip_pred <- function(type) {
  if (type == "prob") {
    return(list(pre = NULL, post = .ml_parsnip_prob, func = c(pkg = "mojolearn", fun = "predict_proba"),
                args = list(.model = quote(object$fit), X = quote(new_data))))
  }
  list(pre = NULL, post = if (type == "class") .ml_parsnip_class else NULL, func = c(pkg = "stats", fun = "predict"),
       args = list(object = quote(object$fit), newdata = quote(new_data)))
}

# Registers one parsnip model's engine (every mode, argument, fit, encoding and prediction type). Each call is
# parsnip's documented extension API ("How to build a parsnip model"); the main arguments keep parsnip's own names
# as `original` (mojolearn_parsnip_fit translates them, so parsnip's translate() renames nothing).
.ml_parsnip_register_model <- function(model, spec, with_mode) {
  for (mode in names(spec$modes)) {
    parsnip::set_model_engine(model, mode = mode, eng = "mojolearn")
    if (with_mode) {
      parsnip::set_dependency(model, eng = "mojolearn", pkg = "mojolearn", mode = mode)
    } else {
      parsnip::set_dependency(model, eng = "mojolearn", pkg = "mojolearn")
    }
  }
  for (arg in names(spec$args)) {
    parsnip::set_model_arg(model = model, eng = "mojolearn", parsnip = arg, original = arg,
                           func = list(pkg = "dials", fun = spec$args[[arg]]), has_submodel = FALSE)
  }
  for (mode in names(spec$modes)) {
    parsnip::set_fit(model = model, eng = "mojolearn", mode = mode,
                     value = list(interface = "data.frame", protect = c("x", "y"),
                                  func = c(pkg = "mojolearn", fun = "mojolearn_parsnip_fit"),
                                  defaults = list(parsnip_model = model, parsnip_mode = mode)))
    parsnip::set_encoding(model = model, eng = "mojolearn", mode = mode,
                          options = list(predictor_indicators = "traditional", compute_intercept = FALSE,
                                         remove_intercept = TRUE, allow_sparse_x = FALSE))
    for (type in spec$types[[mode]]) {
      parsnip::set_pred(model = model, eng = "mojolearn", mode = mode, type = type, value = .ml_parsnip_pred(type))
    }
  }
  invisible(NULL)
}

# Registers the engine in parsnip's model database, once per R session and model (a second call, as on a package
# reload, changes nothing). It runs inside parsnip's load hook or mojolearn's .onLoad, so it never raises: a model
# parsnip refuses to register (another parsnip version's API) is named in ONE warning and the others still register;
# loading parsnip and loading mojolearn always succeed (AUDIT-RFRAMES).
.ml_parsnip_register <- function(...) {
  if (!requireNamespace("parsnip", quietly = TRUE)) return(invisible(FALSE))
  failed <- character(0)
  with_mode <- tryCatch("mode" %in% names(formals(parsnip::set_dependency)), error = function(e) FALSE)
  for (model in names(.ml_parsnip_models)) {
    engines <- tryCatch(parsnip::show_engines(model), error = function(e) NULL)
    if (is.null(engines) || "mojolearn" %in% engines$engine) next
    msg <- tryCatch({
      .ml_parsnip_register_model(model, .ml_parsnip_models[[model]], with_mode)
      NULL
    }, error = function(e) conditionMessage(e))
    if (!is.null(msg)) failed <- c(failed, sprintf("%s (%s)", model, msg))
  }
  if (length(failed) > 0L) {
    warning(sprintf("mojolearn: the tidymodels engine \"mojolearn\" could not be registered with parsnip %s for: %s",
                    getNamespaceVersion("parsnip"), paste(failed, collapse = "; ")), call. = FALSE)
  }
  invisible(length(failed) == 0L)
}

# A fitted-model call through generics::fit (the fit() tidymodels attaches): the package's fit method, registered
# for that generic too, so that fit(model, X, y) works whichever of the two fit() functions is found first.
.ml_generics_register <- function(...) {
  tryCatch(registerS3method("fit", "mojolearn_model", fit.mojolearn_model, envir = asNamespace("generics")),
           error = function(e) warning(sprintf("mojolearn: generics::fit() could not take mojolearn models: %s",
                                               conditionMessage(e)), call. = FALSE))
  invisible(TRUE)
}

# The package's fit() given an object that is not a mojolearn model (a parsnip model_spec or a workflow, when this
# package is attached after tidymodels): handed to generics::fit, whose methods those objects have.
# (lane w80-r-adapter: the first formal is `.model`, the generic's, so a keyword `mode` / `m` stays in `...`)
.ml_fit_elsewhere <- function(.model, ...) {
  if (requireNamespace("generics", quietly = TRUE)) return(generics::fit(.model, ...))
  stop(sprintf("fit() has no method for an object of class %s", paste(class(.model), collapse = "/")), call. = FALSE)
}

# Runs `register` now if `pkg`'s namespace is loaded, and again whenever it is loaded later in the session.
.ml_when_loaded <- function(pkg, register) {
  if (isNamespaceLoaded(pkg)) register()
  setHook(packageEvent(pkg, "onLoad"), function(...) register())
  invisible(NULL)
}

# Called by .onLoad: costs two hook registrations and one S3 registration; loads nothing (isNamespaceLoaded and
# setHook load no package, in either attach order).
.ml_tidymodels_onload <- function(pkgname) {
  ns <- asNamespace(pkgname)
  registerS3method("fit", "default", .ml_fit_elsewhere, envir = ns)
  .ml_when_loaded("generics", .ml_generics_register)
  .ml_when_loaded("parsnip", .ml_parsnip_register)
  invisible(NULL)
}
