# SPDX-License-Identifier: Apache-2.0
# KMeans: the core's kmeans member, host CPU. Names and defaults as the Python
# class: n_clusters = 8, init = "k-means++", n_init = 1, max_iter = 300,
# tol = 1e-4, random_state = 0, metric = "euclidean", oversampling_factor = 2.
# Not in this slice: init as a matrix of starting centers (`init_centroids`),
# verbose, copy_x, numeric_mode, device.

.kmeans_init_codes <- c("k-means++" = 0, "random" = 1)
.kmeans_metric_codes <- c("euclidean" = 0, "l2_expanded" = 0, "l2_sqrt_expanded" = 1)

#' Fit KMeans
#'
#' @return a fitted model: `predict(model, X)` gives 1-based cluster numbers,
#'   `centers(model)` the n_clusters x features centers, `model$cluster` the
#'   training rows' clusters (1-based, as stats::kmeans).
kmeans_fit <- function(X, n_clusters = 8, init = "k-means++", n_init = 1, max_iter = 300,
                       tol = 1e-4, random_state = 0, metric = "euclidean",
                       oversampling_factor = 2.0) {
  X <- .check_x(X)
  if (is.matrix(init)) {
    stop("init as a matrix of starting centers is not in this slice of the R adapter; use 'k-means++' or 'random'",
         call. = FALSE)
  }
  params <- list(n_clusters = .check_count(n_clusters, "n_clusters"),
                 init = .check_choice(init, "init", names(.kmeans_init_codes)),
                 n_init = .check_count(n_init, "n_init"),
                 max_iter = .check_count(max_iter, "max_iter"),
                 tol = .check_number(tol, "tol", 0),
                 random_state = .check_seed(random_state),
                 metric = .check_choice(metric, "metric", names(.kmeans_metric_codes)),
                 oversampling_factor = .check_number(oversampling_factor, "oversampling_factor", 0))
  if (is.null(params$random_state)) {
    stop("random_state must be a whole number for KMeans (the Python class's default is 0)", call. = FALSE)
  }
  model <- .new_model("KMeans", "mojolearn_kmeans", params)
  res <- .Call(C_ml_kmeans_fit, X, params$n_clusters, .kmeans_init_codes[[params$init]],
               params$n_init, params$max_iter, params$tol, params$random_state,
               .kmeans_metric_codes[[params$metric]], params$oversampling_factor)
  model$state <- res[[1L]]
  # The core numbers clusters from 0; R numbers them from 1 (as stats::kmeans).
  model$cluster <- res[[2L]] + 1L
  model$n_samples_fit <- nrow(X)
  model$n_features_in <- ncol(X)
  model$fitted_shape <- sprintf("centers: %d x %d", params$n_clusters, ncol(X))
  model
}

predict.mojolearn_kmeans <- function(object, newdata, ...) {
  X <- .check_x(newdata, "newdata")
  as.vector(.Call(C_ml_predict, .state(object), X)) + 1L
}

centers.mojolearn_kmeans <- function(model, ...) {
  .Call(C_ml_kmeans_centers, .state(model))
}
