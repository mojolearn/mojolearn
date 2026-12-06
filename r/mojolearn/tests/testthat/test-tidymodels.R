# SPDX-License-Identifier: Apache-2.0
# The tidymodels engine "mojolearn": a fit through parsnip is the fit of the package's own wrapper with the
# translated parameters, bit for bit. parsnip, workflows and recipes are Suggests: every test skips without them.

pm_spec <- function(spec, mode, ...) parsnip::set_mode(parsnip::set_engine(spec, "mojolearn", ...), mode)

pm_iris_x <- function() iris[, 1:4]

test_that("the engine is listed for every model it serves", {
  skip_if_not_installed("parsnip")
  for (model in c("rand_forest", "decision_tree", "linear_reg", "logistic_reg", "nearest_neighbor", "svm_rbf",
                  "svm_poly", "svm_linear", "mlp")) {
    engines <- parsnip::show_engines(model)
    expect_true("mojolearn" %in% engines$engine, info = model)
  }
  modes <- parsnip::show_engines("rand_forest")
  expect_setequal(modes$mode[modes$engine == "mojolearn"], c("classification", "regression"))
  # registration again (a second load) changes nothing and raises nothing
  expect_silent(mojolearn:::.ml_parsnip_register())
  expect_identical(parsnip::show_engines("rand_forest"), modes)
  # a model the engine does not serve is not offered
  expect_false("mojolearn" %in% parsnip::show_engines("boost_tree")$engine)
})

test_that("rand_forest classification: identical classes and probabilities to the direct fit", {
  skip_if_not_installed("parsnip")
  x <- pm_iris_x()
  y <- iris$Species
  spec <- pm_spec(parsnip::rand_forest(mtry = 2, trees = 20, min_n = 3), "classification", random_state = 7)
  pf <- parsnip::fit_xy(spec, x = x, y = y)
  direct <- fit(random_forest_classifier(n_estimators = 20L, max_features = 2L, min_samples_split = 3L,
                                         random_state = 7), x, y)
  expect_s3_class(pf$fit, "mojolearn_random_forest_classifier")
  cls <- predict(pf, x)
  expect_identical(names(cls), ".pred_class")
  expect_identical(levels(cls$.pred_class), levels(y))
  expect_identical(unname(cls$.pred_class), unname(predict(direct, x)))
  prob <- predict(pf, x, type = "prob")
  expect_identical(names(prob), paste0(".pred_", levels(y)))
  expect_identical(unname(as.matrix(prob)), unname(predict_proba(direct, x)))
})

test_that("factor outcome levels round-trip exactly, in the factor's own order", {
  skip_if_not_installed("parsnip")
  x <- pm_iris_x()
  y <- factor(as.character(iris$Species), levels = c("virginica", "setosa", "versicolor"))
  spec <- pm_spec(parsnip::rand_forest(trees = 10), "classification", random_state = 1)
  pf <- parsnip::fit_xy(spec, x = x, y = y)
  expect_identical(levels(predict(pf, x)$.pred_class), c("virginica", "setosa", "versicolor"))
  expect_identical(names(predict(pf, x, type = "prob")), c(".pred_virginica", ".pred_setosa", ".pred_versicolor"))
  # the direct fit's classes are the core's (the labels sorted as Python sorts them; lane A2-R): parsnip's prob
  # columns above are put in the outcome's level order by the engine (.ml_parsnip_prob)
  direct <- fit(random_forest_classifier(n_estimators = 10L, random_state = 1), x, y)
  expect_identical(colnames(predict_proba(direct, x)), c("setosa", "versicolor", "virginica"))
})

test_that("rand_forest and decision_tree regression: identical predictions", {
  skip_if_not_installed("parsnip")
  x <- mtcars[, -1]
  y <- mtcars$mpg
  pf <- parsnip::fit_xy(pm_spec(parsnip::rand_forest(mtry = 3, trees = 15, min_n = 4), "regression",
                                random_state = 2), x = x, y = y)
  direct <- fit(random_forest_regressor(n_estimators = 15L, max_features = 3L, min_samples_split = 4L,
                                        random_state = 2), x, y)
  expect_identical(predict(pf, x)$.pred, unname(predict(direct, x)))
  dt <- parsnip::fit_xy(pm_spec(parsnip::decision_tree(tree_depth = 3, min_n = 5), "regression"), x = x, y = y)
  dt_direct <- fit(decision_tree_regressor(max_depth = 3L, min_samples_split = 5L), x, y)
  expect_identical(predict(dt, x)$.pred, unname(predict(dt_direct, x)))
})

test_that("linear_reg: no penalty is least squares, a penalty the elastic net", {
  skip_if_not_installed("parsnip")
  x <- mtcars[, c("wt", "hp", "disp")]
  y <- mtcars$mpg
  ols <- parsnip::fit_xy(pm_spec(parsnip::linear_reg(), "regression"), x = x, y = y)
  expect_s3_class(ols$fit, "mojolearn_linear_regression")
  expect_identical(predict(ols, x)$.pred, unname(predict(fit(linear_regression(), x, y), x)))
  enet <- parsnip::fit_xy(pm_spec(parsnip::linear_reg(penalty = 0.1, mixture = 0.5), "regression"), x = x, y = y)
  expect_s3_class(enet$fit, "mojolearn_elastic_net")
  expect_identical(predict(enet, x)$.pred,
                   unname(predict(fit(elastic_net(alpha = 0.1, l1_ratio = 0.5), x, y), x)))
  # penalty = 0 is no penalty: least squares, whatever the mixture
  zero <- parsnip::fit_xy(pm_spec(parsnip::linear_reg(penalty = 0, mixture = 0.3), "regression"), x = x, y = y)
  expect_s3_class(zero$fit, "mojolearn_linear_regression")
  expect_identical(predict(zero, x)$.pred, predict(ols, x)$.pred)
  # a mixture names no strength: refused, never ElasticNet's default alpha behind the user's back
  expect_error(parsnip::fit_xy(pm_spec(parsnip::linear_reg(mixture = 0.5), "regression"), x = x, y = y),
               "linear_reg(mixture = ) with engine \"mojolearn\" needs a penalty", fixed = TRUE)
  # the strength by the estimator's own name, through set_engine(), is the elastic net too
  by_alpha <- parsnip::fit_xy(pm_spec(parsnip::linear_reg(mixture = 0.5), "regression", alpha = 0.1), x = x, y = y)
  expect_identical(predict(by_alpha, x)$.pred, predict(enet, x)$.pred)
})

test_that("parsnip arguments the engine does not translate are refused in words, never dropped", {
  skip_if_not_installed("parsnip")
  x <- pm_iris_x()
  y <- iris$Species
  expect_error(parsnip::fit_xy(pm_spec(parsnip::decision_tree(cost_complexity = 0.01), "classification"),
                               x = x, y = y), "the estimator has no cost-complexity pruning", fixed = TRUE)
  expect_s3_class(parsnip::fit_xy(pm_spec(parsnip::decision_tree(cost_complexity = 0), "classification"),
                                  x = x, y = y)$fit, "mojolearn_decision_tree_classifier")
  expect_error(parsnip::fit_xy(pm_spec(parsnip::mlp(dropout = 0.2), "classification"), x = x, y = y),
               "the estimator has no dropout", fixed = TRUE)
  # dropout = 0 is no dropout: accepted
  m0 <- parsnip::fit_xy(pm_spec(parsnip::mlp(hidden_units = 3, epochs = 5, dropout = 0), "classification",
                                random_state = 1), x = x, y = y)
  expect_s3_class(m0$fit, "mojolearn_mlp_classifier")
  # the engine's fit function names the models it serves
  expect_error(mojolearn_parsnip_fit(x, y, parsnip_model = "boost_tree", parsnip_mode = "classification"),
               "mojolearn_parsnip_fit() serves parsnip's rand_forest", fixed = TRUE)
})

test_that("logistic_reg: penalty is 1 / C, mixture chooses the penalty", {
  skip_if_not_installed("parsnip")
  x <- mtcars[, c("mpg", "wt", "hp")]
  y <- factor(ifelse(mtcars$am == 1, "manual", "auto"))
  l2 <- parsnip::fit_xy(pm_spec(parsnip::logistic_reg(penalty = 0.5), "classification"), x = x, y = y)
  l2_direct <- fit(logistic_regression(C = 2), x, y)
  expect_identical(unname(predict(l2, x)$.pred_class), unname(predict(l2_direct, x)))
  expect_identical(unname(as.matrix(predict(l2, x, type = "prob"))), unname(predict_proba(l2_direct, x)))
  l1 <- parsnip::fit_xy(pm_spec(parsnip::logistic_reg(penalty = 0.5, mixture = 1), "classification"), x = x, y = y)
  expect_identical(unname(predict(l1, x)$.pred_class),
                   unname(predict(fit(logistic_regression(penalty = "l1", C = 2), x, y), x)))
  none <- parsnip::fit_xy(pm_spec(parsnip::logistic_reg(penalty = 0), "classification"), x = x, y = y)
  expect_identical(unname(predict(none, x)$.pred_class),
                   unname(predict(fit(logistic_regression(penalty = NULL), x, y), x)))
})

test_that("nearest_neighbor: neighbors, weight_func and dist_power", {
  skip_if_not_installed("parsnip")
  x <- pm_iris_x()
  y <- iris$Species
  pf <- parsnip::fit_xy(pm_spec(parsnip::nearest_neighbor(neighbors = 3, weight_func = "inv"), "classification"),
                        x = x, y = y)
  direct <- fit(k_neighbors_classifier(n_neighbors = 3L, weights = "distance"), x, y)
  expect_identical(unname(predict(pf, x)$.pred_class), unname(predict(direct, x)))
  expect_identical(unname(as.matrix(predict(pf, x, type = "prob"))), unname(predict_proba(direct, x)))
  mk <- parsnip::fit_xy(pm_spec(parsnip::nearest_neighbor(neighbors = 4, dist_power = 1), "regression"),
                        x = x[, 2:4], y = x[, 1])
  mk_direct <- fit(k_neighbors_regressor(n_neighbors = 4L, p = 1, metric = "minkowski"), x[, 2:4], x[, 1])
  expect_identical(predict(mk, x[, 2:4])$.pred, unname(predict(mk_direct, x[, 2:4])))
  expect_error(parsnip::fit_xy(pm_spec(parsnip::nearest_neighbor(weight_func = "triangular"), "classification"),
                               x = x, y = y), "is \"rectangular\" or \"inv\"", fixed = TRUE)
})

test_that("svm_rbf, svm_poly and svm_linear: cost, kernel parameters and margin", {
  skip_if_not_installed("parsnip")
  x <- pm_iris_x()
  y <- iris$Species
  rbf <- parsnip::fit_xy(pm_spec(parsnip::svm_rbf(cost = 2, rbf_sigma = 0.1), "classification", probability = TRUE),
                         x = x, y = y)
  rbf_direct <- fit(svc(C = 2, gamma = 0.1, kernel = "rbf", probability = TRUE), x, y)
  expect_identical(unname(predict(rbf, x)$.pred_class), unname(predict(rbf_direct, x)))
  expect_identical(unname(as.matrix(predict(rbf, x, type = "prob"))), unname(predict_proba(rbf_direct, x)))
  # class probabilities are off by default, as in scikit-learn: prob without probability = TRUE behaves exactly as
  # predict_proba() of the direct fit without it (the estimator's own answer or refusal, in its words)
  no_prob <- parsnip::fit_xy(pm_spec(parsnip::svm_rbf(cost = 2, rbf_sigma = 0.1), "classification"), x = x, y = y)
  direct <- tryCatch(predict_proba(fit(svc(C = 2, gamma = 0.1, kernel = "rbf"), x, y), x), error = function(e) e)
  if (inherits(direct, "error")) {
    expect_error(predict(no_prob, x, type = "prob"), conditionMessage(direct), fixed = TRUE)
  } else {
    expect_identical(unname(as.matrix(predict(no_prob, x, type = "prob"))), unname(direct))
  }
  reg <- parsnip::fit_xy(pm_spec(parsnip::svm_poly(cost = 1, degree = 2, scale_factor = 0.5, margin = 0.2),
                                 "regression"), x = x[, 2:4], y = x[, 1])
  reg_direct <- fit(svr(C = 1, degree = 2L, gamma = 0.5, epsilon = 0.2, kernel = "poly"), x[, 2:4], x[, 1])
  expect_identical(predict(reg, x[, 2:4])$.pred, unname(predict(reg_direct, x[, 2:4])))
  lin <- parsnip::fit_xy(pm_spec(parsnip::svm_linear(cost = 0.5), "classification"), x = x, y = y)
  expect_identical(unname(predict(lin, x)$.pred_class), unname(predict(fit(linear_svc(C = 0.5), x, y), x)))
  # margin is the regression tube: refused for a classifier, in words
  expect_error(parsnip::fit_xy(pm_spec(parsnip::svm_rbf(margin = 0.2), "classification"), x = x, y = y),
               "is the regression tube's width (epsilon)", fixed = TRUE)
})

test_that("mlp: hidden_units, penalty, epochs, learn_rate and activation", {
  skip_if_not_installed("parsnip")
  x <- pm_iris_x()
  y <- iris$Species
  spec <- parsnip::mlp(hidden_units = 5, penalty = 0.01, epochs = 30, learn_rate = 0.01, activation = "sigmoid")
  pf <- parsnip::fit_xy(pm_spec(spec, "classification", random_state = 1), x = x, y = y)
  direct <- fit(mlp_classifier(hidden_layer_sizes = 5L, alpha = 0.01, max_iter = 30L, learning_rate_init = 0.01,
                               activation = "logistic", random_state = 1), x, y)
  expect_identical(unname(predict(pf, x)$.pred_class), unname(predict(direct, x)))
  expect_identical(unname(as.matrix(predict(pf, x, type = "prob"))), unname(predict_proba(direct, x)))
  expect_error(parsnip::fit_xy(pm_spec(parsnip::mlp(activation = "elu"), "classification"), x = x, y = y),
               "mlp(activation = ) with engine \"mojolearn\" is one of", fixed = TRUE)
})

test_that("a main argument and its engine spelling together are refused", {
  skip_if_not_installed("parsnip")
  spec <- pm_spec(parsnip::rand_forest(trees = 10), "regression", n_estimators = 20)
  expect_error(parsnip::fit_xy(spec, x = mtcars[, -1], y = mtcars$mpg),
               "give trees or the engine argument n_estimators, not both", fixed = TRUE)
})

test_that("a formula fit encodes factor predictors as indicator columns (parsnip's traditional encoding)", {
  skip_if_not_installed("parsnip")
  df <- mtcars
  df$cyl <- factor(df$cyl)
  pf <- parsnip::fit(pm_spec(parsnip::linear_reg(), "regression"), mpg ~ cyl + wt, data = df)
  mm <- model.matrix(mpg ~ cyl + wt, df)[, -1, drop = FALSE]
  direct <- fit(linear_regression(), as.data.frame(mm), df$mpg)
  expect_identical(pf$fit$feature_names, colnames(mm))
  expect_identical(predict(pf, df)$.pred, unname(predict(direct, as.data.frame(mm))))
})

test_that("a workflow with a recipe fits and predicts", {
  skip_if_not_installed("parsnip")
  skip_if_not_installed("workflows")
  skip_if_not_installed("recipes")
  rec <- recipes::step_normalize(recipes::recipe(Species ~ ., data = iris), recipes::all_numeric_predictors())
  spec <- pm_spec(parsnip::rand_forest(trees = 10), "classification", random_state = 3)
  wf <- workflows::add_model(workflows::add_recipe(workflows::workflow(), rec), spec)
  wf_fit <- parsnip::fit(wf, data = iris)
  p <- predict(wf_fit, iris)
  expect_identical(levels(p$.pred_class), levels(iris$Species))
  expect_identical(nrow(p), nrow(iris))
})

test_that("fit() works whichever of mojolearn::fit and generics::fit is found first", {
  skip_if_not_installed("parsnip")
  skip_if_not_installed("generics")
  x <- pm_iris_x()
  y <- iris$Species
  m1 <- generics::fit(random_forest_classifier(n_estimators = 5L, random_state = 4), x, y)
  m2 <- mojolearn::fit(random_forest_classifier(n_estimators = 5L, random_state = 4), x, y)
  expect_identical(predict(m1, x), predict(m2, x))
  spec <- pm_spec(parsnip::rand_forest(trees = 5), "classification", random_state = 4)
  pf <- mojolearn::fit(spec, Species ~ ., data = iris)
  expect_s3_class(pf, "model_fit")
})

test_that("random_state comes from set_engine(); a fit consumes no R random numbers", {
  skip_if_not_installed("parsnip")
  x <- pm_iris_x()
  y <- iris$Species
  set.seed(11)
  before <- .Random.seed
  m <- fit(random_forest_classifier(n_estimators = 5L, random_state = 9), x, y)
  expect_identical(.Random.seed, before)
  spec <- pm_spec(parsnip::rand_forest(trees = 5), "classification", random_state = 9)
  a <- predict(parsnip::fit_xy(spec, x = x, y = y), x)
  b <- predict(parsnip::fit_xy(spec, x = x, y = y), x)
  expect_identical(a, b)
  expect_identical(unname(a$.pred_class), unname(predict(m, x)))
})
