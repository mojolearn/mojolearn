# SPDX-License-Identifier: Apache-2.0
#
# The paper's cross-language experiment, the R program (experiments/paper/cross_language/README.md), through the R
# adapter (r/mojolearn, installed by the entry script into a fresh library over the given core library). It only
# calls: one estimator with the experiment's settings (integers given as R integers, 3L), fit on the input files,
# predict or predict_proba as the adapter returns it, and the fitted-state digest (fitted_digest).
#
# R HAS NO FLOAT32. The float32 files are read with readBin(size = 4), which gives R doubles holding exactly the
# float32 values; the R adapter's estimator methods take X as R doubles (its float32 values, as_float32(), are for the
# functions that take float32 only), and the core converts them to float32 once at admission, which is exact for these
# values. The labels are R integers (4-byte). An answer comes back as R holds it: a float32 or float64 answer as R
# doubles (the core widens float32 exactly), an int32 answer as R integers. This program writes what R holds, without a
# conversion: R doubles as 8-byte words (dtype F64), R integers as 4-byte words (dtype I32); the entry script compares
# an F64 row with a float32 reference by exact widening and says so on the row.
#
#     Rscript xlang_paper.R <kmeans|random_forest|gradient_boosting|mlp> <inputs_dir> <out_dir> <n_train> <n_test> \
#         <features>
#
# Writes <out_dir>/<algo>.state, .pred (row-major bytes), .meta (dtype and shape), .settings; exit 1 with an
# "XLANG_PAPER error:" line on any error.
settings <- c(
  kmeans = paste("KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 metric=euclidean",
                 "oversampling_factor=2.0 numeric_mode=identical device=cpu | fit(X_train) | predict(X_test)"),
  random_forest = paste("RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2",
                        "min_samples_leaf=1 min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0",
                        "bootstrap=True random_state=11 ccp_alpha=0.0 n_bins=128 numeric_mode=identical device=cpu |",
                        "fit(X_train, y_train) | predict_proba(X_test)"),
  gradient_boosting = paste("GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 l2_leaf_reg=3.0",
                            "border_count=32 random_state=5 bootstrap_type=Bernoulli subsample=0.8",
                            "leaf_estimation_method=Newton leaf_estimation_iterations=1 grow_policy=SymmetricTree",
                            "boosting_type=Plain score_function=Cosine random_strength=1.0 min_data_in_leaf=1",
                            "feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0",
                            "boost_from_average=False numeric_mode=identical device=cpu | fit(X_train, y_train) |",
                            "predict_proba(X_test)"),
  mlp = paste("MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 batch_size=32",
              "learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001",
              "beta_1=0.9 beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 numeric_mode=identical device=cpu |",
              "fit(X_train, y_train) | predict_proba(X_test)")
)

read_words <- function(path, what, count) {
  if (file.size(path) != count * 4) stop(sprintf("%s is %.0f bytes, not %.0f", path, file.size(path), count * 4))
  con <- file(path, "rb")
  on.exit(close(con))
  readBin(con, what, n = count, size = 4L, endian = "little")
}

write_bytes <- function(path, values, size) {
  con <- file(path, "wb")
  on.exit(close(con))
  writeBin(values, con, size = size, endian = "little")
}

write_text <- function(path, text) {
  con <- file(path, "wb")
  on.exit(close(con))
  writeChar(text, con, eos = NULL)
}

run <- function(args) {
  if (length(args) != 6L) stop("usage: xlang_paper.R <algo> <inputs_dir> <out_dir> <n_train> <n_test> <features>")
  suppressPackageStartupMessages(library(mojolearn))
  algo <- args[[1]]; input <- args[[2]]; out <- args[[3]]
  n_train <- as.integer(args[[4]]); n_test <- as.integer(args[[5]]); d <- as.integer(args[[6]])
  # rows x features from the row-major file: byrow
  X <- matrix(read_words(file.path(input, "X_train.f32"), "double", n_train * d), nrow = n_train, ncol = d,
              byrow = TRUE)
  y <- read_words(file.path(input, "y_train.i32"), "integer", n_train)
  Xt <- matrix(read_words(file.path(input, "X_test.f32"), "double", n_test * d), nrow = n_test, ncol = d, byrow = TRUE)
  if (algo == "kmeans") {
    m <- k_means(n_clusters = 3L, init = "k-means++", n_init = 1L, max_iter = 50L, tol = 0.0001, random_state = 7L,
                 metric = "euclidean", oversampling_factor = 2.0, numeric_mode = "identical", device = "cpu")
    m <- fit(m, X)
    pred <- predict(m, Xt)
  } else if (algo == "random_forest") {
    m <- random_forest_classifier(n_estimators = 8L, criterion = "gini", max_depth = 6L, min_samples_split = 2L,
                                  min_samples_leaf = 1L, min_weight_fraction_leaf = 0.0, max_features = "sqrt",
                                  min_impurity_decrease = 0.0, bootstrap = TRUE, random_state = 11L, ccp_alpha = 0.0,
                                  n_bins = 128L, numeric_mode = "identical", device = "cpu")
    m <- fit(m, X, y)
    pred <- predict_proba(m, Xt)
  } else if (algo == "gradient_boosting") {
    m <- gradient_boosting_classifier(n_estimators = 16L, max_depth = 4L, learning_rate = 0.1, l2_leaf_reg = 3.0,
                                      border_count = 32L, random_state = 5L, bootstrap_type = "Bernoulli",
                                      subsample = 0.8, leaf_estimation_method = "Newton",
                                      leaf_estimation_iterations = 1L, grow_policy = "SymmetricTree",
                                      boosting_type = "Plain", score_function = "Cosine", random_strength = 1.0,
                                      min_data_in_leaf = 1L, feature_border_type = "GreedyLogSum", nan_mode = "Min",
                                      feature_fraction = 1.0, boost_from_average = FALSE,
                                      numeric_mode = "identical", device = "cpu")
    m <- fit(m, X, y)
    pred <- predict_proba(m, Xt)
  } else if (algo == "mlp") {
    m <- mlp_classifier(hidden_layer_sizes = 16L, activation = "relu", solver = "adam", alpha = 0.0001,
                        batch_size = 32L, learning_rate = "constant", learning_rate_init = 0.001, max_iter = 20L,
                        shuffle = TRUE, random_state = 3L, tol = 0.0001, beta_1 = 0.9, beta_2 = 0.999,
                        epsilon = 1e-08, n_iter_no_change = 10L, numeric_mode = "identical", device = "cpu")
    m <- fit(m, X, y)
    pred <- predict_proba(m, Xt)
  } else {
    stop(sprintf("unknown algorithm %s", algo))
  }
  digest <- fitted_digest(m)
  if (is.matrix(pred)) {
    shape <- sprintf("%dx%d", nrow(pred), ncol(pred))
    values <- as.vector(t(unname(pred)))  # row-major: the rows one after the other (R holds column-major)
  } else {
    shape <- sprintf("%d", length(pred))
    values <- as.vector(unname(pred))
  }
  if (is.integer(values)) {
    dtype <- "I32"; size <- 4L
  } else if (is.double(values)) {
    dtype <- "F64"; size <- 8L
  } else {
    stop(sprintf("the prediction is of R type %s", typeof(values)))
  }
  write_bytes(file.path(out, paste0(algo, ".pred")), values, size)
  write_text(file.path(out, paste0(algo, ".meta")), sprintf("dtype=%s\nshape=%s\n", dtype, shape))
  write_text(file.path(out, paste0(algo, ".state")), digest)
  write_text(file.path(out, paste0(algo, ".settings")), settings[[algo]])
  cat(sprintf("XLANG_PAPER r %s: state %s, %s %s\n", algo, digest, dtype, shape))
  0L
}

status <- tryCatch(run(commandArgs(trailingOnly = TRUE)), error = function(e) {
  cat("XLANG_PAPER error: ", conditionMessage(e), "\n", sep = "")
  1L
})
quit(save = "no", status = status)
