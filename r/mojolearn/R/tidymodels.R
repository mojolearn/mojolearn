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
    args = c(tree_depth = "tree_depth", min_n = "min_n"),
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
    args = c(hidden_units = "hidden_units", penalty = "penalty", epochs = "epochs", learn_rate = "learn_rate",
             activation = "activation"),
    types = list(classification = c("class", "prob"), regression = "numeric"))
)

# parsnip's names for an activation (mlp) and a kernel weighting (nearest_neighbor) -> the estimator's.
.ml_parsnip_activations <- c(relu = "relu", tanh = "tanh", sigmoid = "logistic", linear = "identity")
.ml_parsnip_weights <- c(rectangular = "uniform", inv = "distance")

# What parsnip puts in its fit call as `model`: the parsnip model and mode this fit is for (dispatches fit() to
# .ml_engine_fit).
.ml_engine <- function(model, mode) structure(list(model = model, mode = mode), class = "mojolearn_engine")

# A count parsnip gives as a double (mtry = 2): an R integer, so that the core reads a count (a whole double of 1
# would read as the fraction 1.0 of a parameter that takes both). Anything else is left as given: the core refuses it.
.ml_count <- function(v) {
  if (is.numeric(v) && all(is.finite(v)) && all(v == round(v))) as.integer(v) else v
}

# The estimator's constructor and named values for one parsnip fit: parsnip's main arguments (by parsnip's names)
# renamed or converted, the engine arguments of set_engine() (by the estimator's names) passed on unchanged.
# Called once per fit.
.ml_parsnip_translate <- function(model, mode, args) {
  take <- function(name) {
    v <- args[[name]]
    args[[name]] <<- NULL
    v
  }
  put <- function(ours, value, from) {
    if (is.null(value)) return(invisible(NULL))
    if (!is.null(args[[ours]])) {
      stop(sprintf("%s() with engine \"mojolearn\": give %s or the engine argument %s, not both", model, from, ours),
           call. = FALSE)
    }
    args[[ours]] <<- value
    invisible(NULL)
  }
  only_regression <- function(name) {
    v <- take(name)
    if (!is.null(v) && mode != "regression") {
      stop(sprintf("%s(%s = ) is the regression tube's width (epsilon); a %s model takes none", model, name, mode),
           call. = FALSE)
    }
    v
  }
  constructor <- .ml_parsnip_models[[model]]$modes[[mode]]
  switch(model,
    rand_forest = {
      put("max_features", .ml_count(take("mtry")), "mtry")
      put("n_estimators", .ml_count(take("trees")), "trees")
      put("min_samples_split", .ml_count(take("min_n")), "min_n")
    },
    decision_tree = {
      put("max_depth", .ml_count(take("tree_depth")), "tree_depth")
      put("min_samples_split", .ml_count(take("min_n")), "min_n")
    },
    linear_reg = {
      # no penalty: ordinary least squares; a penalty or a mixture: the elastic net, scikit-learn's ElasticNet
      # objective (1 / (2 n)) RSS + penalty * (mixture |b|_1 + (1 - mixture) / 2 |b|_2^2), glmnet's for the same
      # penalty and mixture
      penalty <- take("penalty")
      mixture <- take("mixture")
      if (!is.null(penalty) || !is.null(mixture)) {
        constructor <- "elastic_net"
        put("alpha", penalty, "penalty")
        put("l1_ratio", mixture, "mixture")
      }
    },
    logistic_reg = {
      # penalty: the strength, as 1 / C (scikit-learn's C is the inverse of the strength of a penalty on a SUMMED
      # loss); 0 is no penalty. mixture: 0 the l2 penalty, 1 the l1, between them the elastic net with that l1 share.
      penalty <- take("penalty")
      if (is.character(penalty)) {   # the estimator's own penalty (by name), given through set_engine()
        args[["penalty"]] <- penalty
        penalty <- NULL
      }
      mixture <- take("mixture")
      if (!is.null(penalty) && is.numeric(penalty) && length(penalty) == 1L && !is.na(penalty) && penalty == 0) {
        args["penalty"] <- list(NULL)
      } else {
        if (!is.null(penalty)) put("C", 1 / penalty, "penalty")
        if (!is.null(mixture)) {
          if (!is.null(args[["penalty"]])) {
            stop("logistic_reg() with engine \"mojolearn\": give mixture or the engine argument penalty, not both",
                 call. = FALSE)
          }
          if (identical(as.numeric(mixture), 0)) {
            args[["penalty"]] <- "l2"
          } else if (identical(as.numeric(mixture), 1)) {
            args[["penalty"]] <- "l1"
          } else {
            args[["penalty"]] <- "elasticnet"
            put("l1_ratio", mixture, "mixture")
          }
        }
      }
    },
    nearest_neighbor = {
      put("n_neighbors", .ml_count(take("neighbors")), "neighbors")
      wf <- take("weight_func")
      if (!is.null(wf)) {
        if (!(is.character(wf) && length(wf) == 1L && wf %in% names(.ml_parsnip_weights))) {
          stop(sprintf("nearest_neighbor(weight_func = ) with engine \"mojolearn\" is %s; got %s",
                       paste(sprintf("\"%s\"", names(.ml_parsnip_weights)), collapse = " or "),
                       paste(format(wf), collapse = ", ")), call. = FALSE)
        }
        put("weights", .ml_parsnip_weights[[wf]], "weight_func")
      }
      dp <- take("dist_power")
      if (!is.null(dp)) {
        put("p", dp, "dist_power")
        if (is.null(args[["metric"]])) args[["metric"]] <- "minkowski"
      }
    },
    svm_rbf = ,
    svm_poly = {
      put("C", take("cost"), "cost")
      if (model == "svm_rbf") {
        put("gamma", take("rbf_sigma"), "rbf_sigma")
      } else {
        put("degree", .ml_count(take("degree")), "degree")
        put("gamma", take("scale_factor"), "scale_factor")
      }
      put("epsilon", only_regression("margin"), "margin")
      if (is.null(args[["kernel"]])) args[["kernel"]] <- if (model == "svm_rbf") "rbf" else "poly"
    },
    svm_linear = {
      put("C", take("cost"), "cost")
      put("epsilon", only_regression("margin"), "margin")
    },
    mlp = {
      put("hidden_layer_sizes", .ml_count(take("hidden_units")), "hidden_units")
      put("alpha", take("penalty"), "penalty")
      put("max_iter", .ml_count(take("epochs")), "epochs")
      put("learning_rate_init", take("learn_rate"), "learn_rate")
      act <- take("activation")
      if (!is.null(act)) {
        if (!(is.character(act) && length(act) == 1L && act %in% names(.ml_parsnip_activations))) {
          stop(sprintf("mlp(activation = ) with engine \"mojolearn\" is one of %s; got %s",
                       paste(sprintf("\"%s\"", names(.ml_parsnip_activations)), collapse = ", "),
                       paste(format(act), collapse = ", ")), call. = FALSE)
        }
        put("activation", .ml_parsnip_activations[[act]], "activation")
      }
    })
  list(constructor = constructor, args = args)
}

# fit() of the engine object parsnip puts in its call (registered for class "mojolearn_engine" at load): the
# estimator made by its constructor from the translated values, fitted on x and y by the package's fit(). Returns
# the fitted mojolearn model (parsnip keeps it as the model_fit's `fit`).
.ml_engine_fit <- function(model, x, y, ...) {
  call <- .ml_parsnip_translate(model$model, model$mode, list(...))
  make <- get(call$constructor, envir = asNamespace("mojolearn"), mode = "function")
  fit(do.call(make, call$args), x, y)
}

# parsnip's prob predictions: the probability matrix (its columns named by the fit's class levels, in their order)
# as a data frame; parsnip names the columns .pred_<level>.
.ml_parsnip_prob <- function(result, object) {
  out <- as.data.frame(result, stringsAsFactors = FALSE)
  rownames(out) <- NULL
  out
}

.ml_parsnip_pred <- function(type) {
  if (type == "prob") {
    return(list(pre = NULL, post = .ml_parsnip_prob, func = c(pkg = "mojolearn", fun = "predict_proba"),
                args = list(model = quote(object$fit), X = quote(new_data))))
  }
  list(pre = NULL, post = NULL, func = c(pkg = "stats", fun = "predict"),
       args = list(object = quote(object$fit), newdata = quote(new_data)))
}

# Registers the engine in parsnip's model database, once per R session and model (a second call, as on a package
# reload, changes nothing).
.ml_parsnip_register <- function(...) {
  if (!requireNamespace("parsnip", quietly = TRUE)) return(invisible(FALSE))
  with_mode <- "mode" %in% names(formals(parsnip::set_dependency))
  for (model in names(.ml_parsnip_models)) {
    spec <- .ml_parsnip_models[[model]]
    engines <- tryCatch(parsnip::show_engines(model), error = function(e) NULL)
    if (is.null(engines) || "mojolearn" %in% engines$engine) next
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
                                    func = c(pkg = "mojolearn", fun = "fit"),
                                    defaults = list(model = .ml_engine(model, mode))))
      parsnip::set_encoding(model = model, eng = "mojolearn", mode = mode,
                            options = list(predictor_indicators = "traditional", compute_intercept = FALSE,
                                           remove_intercept = TRUE, allow_sparse_x = FALSE))
      for (type in spec$types[[mode]]) {
        parsnip::set_pred(model = model, eng = "mojolearn", mode = mode, type = type, value = .ml_parsnip_pred(type))
      }
    }
  }
  invisible(TRUE)
}

# A fitted-model call through generics::fit (the fit() tidymodels attaches): the package's fit method, registered
# for that generic too, so that fit(model, X, y) works whichever of the two fit() functions is found first.
.ml_generics_register <- function(...) {
  registerS3method("fit", "mojolearn_model", fit.mojolearn_model, envir = asNamespace("generics"))
  invisible(TRUE)
}

# The package's fit() given an object that is not a mojolearn model (a parsnip model_spec or a workflow, when this
# package is attached after tidymodels): handed to generics::fit, whose methods those objects have.
.ml_fit_elsewhere <- function(model, ...) {
  if (requireNamespace("generics", quietly = TRUE)) return(generics::fit(model, ...))
  stop(sprintf("fit() has no method for an object of class %s", paste(class(model), collapse = "/")), call. = FALSE)
}

# Runs `register` now if `pkg`'s namespace is loaded, and again whenever it is loaded later in the session.
.ml_when_loaded <- function(pkg, register) {
  if (isNamespaceLoaded(pkg)) register()
  setHook(packageEvent(pkg, "onLoad"), function(...) register())
  invisible(NULL)
}

# Called by .onLoad: costs two hook registrations and two S3 registrations; loads nothing.
.ml_tidymodels_onload <- function(pkgname) {
  ns <- asNamespace(pkgname)
  registerS3method("fit", "mojolearn_engine", .ml_engine_fit, envir = ns)
  registerS3method("fit", "default", .ml_fit_elsewhere, envir = ns)
  .ml_when_loaded("generics", .ml_generics_register)
  .ml_when_loaded("parsnip", .ml_parsnip_register)
  invisible(NULL)
}
