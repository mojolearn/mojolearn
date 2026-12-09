# SPDX-License-Identifier: Apache-2.0
# Data frames and tibbles end to end: columns read by name, refusals naming the column, row names kept.

frame_x <- function() {
  # y = 1 + 2 a - 3 b exactly; dyadic values, exact in float32
  data.frame(a = c(1, 2, 3, 4, 0.5, 2.5), b = c(2, 1, 5, 3, 0.25, 0.75))
}
frame_y <- function(df) 1 + 2 * df$a - 3 * df$b

test_that("a numeric data frame fits and predicts; the model remembers its column names", {
  df <- frame_x()
  m <- fit(linear_regression(), df, frame_y(df))
  expect_identical(m$feature_names, c("a", "b"))
  expect_equal(unname(predict(m, df)), frame_y(df), tolerance = 1e-4)
  expect_equal(names(coef(m)), c("(Intercept)", "a", "b"))
  # a matrix with the same columns and no names is taken by position: the same answer, bit for bit
  expect_identical(unname(predict(m, unname(as.matrix(df)))), unname(predict(m, df)))
})

test_that("the same names in another order are reordered to the fitted order", {
  df <- frame_x()
  m <- fit(linear_regression(), df, frame_y(df))
  expect_identical(predict(m, df[, c("b", "a")]), predict(m, df))
  # a named matrix is a named table too
  expect_identical(predict(m, as.matrix(df)[, c("b", "a")]), predict(m, df))
  # score reads X the same way (ElasticNet serves score; LinearRegression and Ridge do not)
  en <- fit(elastic_net(alpha = 0.01), df, frame_y(df))
  expect_identical(score(en, df[, c("b", "a")], frame_y(df)), score(en, df, frame_y(df)))
})

test_that("missing, unseen and repeated names are refused naming them", {
  df <- frame_x()
  m <- fit(linear_regression(), df, frame_y(df))
  expect_error(predict(m, data.frame(a = 1, c = 2)), "missing: 'b'; not seen at fit: 'c'", fixed = TRUE)
  expect_error(predict(m, data.frame(a = 1, b = 2, z = 3)), "not seen at fit: 'z'", fixed = TRUE)
  expect_error(predict(m, cbind(a = 1, a = 2, b = 3)), "names the column 'a' more than once", fixed = TRUE)
})

test_that("a transform of a named table returns a matrix with its column and row names", {
  df <- data.frame(a = c(1, 2, 3, 4), b = c(2, 0, 2, 8), row.names = c("r1", "r2", "r3", "r4"))
  m <- fit(standard_scaler(), df)
  out <- transform(m, df[, c("b", "a")])
  expect_true(is.matrix(out))
  expect_identical(colnames(out), c("a", "b"))
  expect_identical(rownames(out), c("r1", "r2", "r3", "r4"))
  expect_identical(out, transform(m, df))
})

test_that("predictions keep the input's row names (numbers, classes, clusters)", {
  df <- frame_x()
  rownames(df) <- paste0("s", seq_len(nrow(df)))
  m <- fit(linear_regression(), df, frame_y(df))
  expect_identical(names(predict(m, df)), rownames(df))
  x <- as.data.frame(smoke_kmeans_x())
  rownames(x) <- paste0("row", seq_len(nrow(x)))
  y <- factor(rep(c("low", "high"), each = 6L), levels = c("low", "high"))
  rf <- fit(random_forest_classifier(n_estimators = 5, random_state = 3), x, y)
  p <- predict(rf, x)
  expect_s3_class(p, "factor")
  expect_identical(names(p), rownames(x))
  expect_identical(rownames(predict_proba(rf, x)), rownames(x))
  km <- fit(k_means(n_clusters = 2, random_state = 0), x)
  expect_identical(names(predict(km, x)), rownames(x))
  # no row names of its own: none on the output
  expect_null(names(predict(m, frame_x())))
})

test_that("a tibble works end to end and gives the data frame's answers", {
  skip_if_not_installed("tibble")
  df <- frame_x()
  tb <- tibble::as_tibble(df)
  m_df <- fit(linear_regression(), df, frame_y(df))
  m_tb <- fit(linear_regression(), tb, frame_y(df))
  expect_identical(m_tb$feature_names, c("a", "b"))
  expect_identical(predict(m_tb, tb), predict(m_df, df))
  expect_identical(predict(m_tb, tb[, c("b", "a")]), predict(m_df, df))
  expect_null(names(predict(m_tb, tb)))       # a tibble has no row names of its own
  s <- fit(standard_scaler(), tb)
  expect_identical(transform(s, tb), transform(fit(standard_scaler(), df), df))
  # one column, and a classifier's factor outcome from a tibble column
  one <- tb[, "a"]
  expect_length(predict(fit(linear_regression(), one, frame_y(df)), one), nrow(df))
  x <- tibble::as_tibble(as.data.frame(smoke_kmeans_x()))
  y <- factor(rep(c("low", "high"), each = 6L), levels = c("low", "high"))
  rf <- fit(random_forest_classifier(n_estimators = 5, random_state = 3), x, y)
  # the classes are the core's sorted labels (scikit-learn's classes_), not the factor's level order (lane A2-R)
  expect_identical(levels(predict(rf, x)), c("high", "low"))
  # a list column is refused naming it
  tl <- tibble::tibble(a = c(1, 2, 3), b = list(1, 2, 3))
  expect_error(fit(standard_scaler(), tl), "column 'b' is a list column", fixed = TRUE)
})

test_that("a grouped data frame is read as its columns", {
  skip_if_not_installed("dplyr")
  df <- frame_x()
  df$g <- c(1, 1, 1, 2, 2, 2)
  gd <- dplyr::group_by(df, g)
  m <- fit(linear_regression(), gd, frame_y(df))
  expect_identical(m$feature_names, c("a", "b", "g"))
  expect_identical(predict(m, gd), predict(fit(linear_regression(), df, frame_y(df)), df))
})

test_that("a data.table is read as its columns, by name, whatever its own `[` does", {
  skip_if_not_installed("data.table")
  df <- frame_x()
  dt <- data.table::as.data.table(df)
  m_dt <- fit(linear_regression(), dt, frame_y(df))
  m_df <- fit(linear_regression(), df, frame_y(df))
  expect_identical(m_dt$feature_names, c("a", "b"))
  expect_identical(predict(m_dt, dt), predict(m_df, df))
  # the same columns in another order (setcolorder: data.table's own reordering, no `[` semantics involved)
  rev_dt <- data.table::setcolorder(data.table::copy(dt), c("b", "a"))
  expect_identical(predict(m_dt, rev_dt), predict(m_df, df))
  expect_error(predict(m_dt, data.table::data.table(a = 1, b = 2, z = 3)), "not seen at fit: 'z'", fixed = TRUE)
  # a logical column; a factor column makes it a table, which an estimator of numbers refuses in the core's words
  dt$flag <- c(TRUE, FALSE, TRUE, FALSE, TRUE, FALSE)
  expect_identical(fit(standard_scaler(with_mean = FALSE, with_std = FALSE), dt)$feature_names, c("a", "b", "flag"))
  dt$colour <- factor(c("red", "blue", "red", "blue", "red", "blue"))
  expect_error(fit(standard_scaler(), dt), "holds text, Python cells or categories", fixed = TRUE)
})

test_that("a bit64::integer64 column is refused naming it, never read as its bits", {
  skip_if_not_installed("bit64")
  df <- data.frame(a = c(1, 2, 3))
  df$n <- bit64::as.integer64(c(1, 2, 3))
  expect_error(fit(standard_scaler(), df), "column 'n' is bit64::integer64 (convert it with as.double())",
               fixed = TRUE)
})

test_that("a model fitted without names, or restored without them, takes any table by position", {
  df <- frame_x()
  m <- fit(linear_regression(), unname(as.matrix(df)), frame_y(df))
  expect_null(m$feature_names)
  # names at predict are not checked against a fit that had none: by position, as before
  expect_identical(unname(predict(m, data.frame(p = df$a, q = df$b))), unname(predict(m, df)))
  # a named fit whose saved model carries no names (an older save) is positional too
  named <- fit(linear_regression(), df, frame_y(df))
  named$feature_names <- NULL
  expect_identical(predict(named, df[, c("b", "a")]), predict(named, unname(as.matrix(df[, c("b", "a")]))))
})

test_that("feature names are saved and restored with the model", {
  df <- frame_x()
  m <- fit(linear_regression(), df, frame_y(df))
  back <- mojolearn_restore_state(mojolearn_save_state(m))
  expect_identical(back$feature_names, c("a", "b"))
  expect_identical(predict(back, df[, c("b", "a")]), predict(m, df))
})

test_that("a one-column data frame is one feature", {
  df <- data.frame(a = c(1, 2, 3, 4))
  m <- fit(linear_regression(), df, 2 * df$a + 1)
  expect_equal(as.numeric(attribute(m, "n_features_in_")), 1)
  expect_equal(unname(predict(m, df)), 2 * df$a + 1, tolerance = 1e-4)
})

test_that("columns of no table kind are refused naming each one; factor and text columns make a table", {
  df <- frame_x()
  df$colour <- factor(c("red", "blue", "red", "blue", "red", "blue"))
  df$label <- c("u", "v", "u", "v", "u", "v")
  df$day <- as.Date("2026-01-01") + 0:5
  df$when <- as.POSIXct("2026-01-01", tz = "UTC") + 0:5
  err <- tryCatch(fit(linear_regression(), df, frame_y(df)), error = conditionMessage)
  expect_match(err, "column 'day' is a Date", fixed = TRUE)
  expect_match(err, "column 'when' is a date-time", fixed = TRUE)
  expect_match(err, "every column must be numeric, logical, character or a factor", fixed = TRUE)
  expect_false(grepl("colour", err, fixed = TRUE) || grepl("label", err, fixed = TRUE))
  # lane forms-c (THE TABLE X): factor and character columns go to the core as a table; an estimator that reads
  # numbers only refuses it in the core's words (only gradient boosting's cat_features read text), at fit and predict
  df$day <- NULL
  df$when <- NULL
  expect_error(fit(linear_regression(), df, frame_y(df)), "holds text, Python cells or categories", fixed = TRUE)
  m <- fit(linear_regression(), frame_x(), frame_y(frame_x()))
  bad <- frame_x()
  bad$b <- factor(bad$b)
  expect_error(predict(m, bad), "holds text, Python cells or categories", fixed = TRUE)
})

test_that("a table X: every column kept as R holds it (integer and logical lent as int32), marked for the glue", {
  df <- data.frame(n = 1:3, flag = c(TRUE, NA, FALSE), city = c("Oslo", NA, "Kraków"),
                   colour = factor(c("red", NA, "blue")), x = c(0.5, 1.5, 2.5), stringsAsFactors = FALSE)
  t <- mojolearn:::.check_x(df)
  expect_s3_class(t, "mojolearn_table")
  expect_s3_class(t, "data.frame")
  # lane old-python-core r3 NA: no double copy in R; the core reads NA as NaN (MOJOLEARN_STRIDED_INT_NA)
  expect_identical(t$n, df$n)
  expect_identical(t$flag, df$flag)
  expect_identical(t$city, df$city)
  expect_identical(t$colour, df$colour)          # its codes (from 1, NA) and levels, as R holds them
  expect_identical(t$x, df$x)
  expect_identical(colnames(t), names(df))
  # a numeric data frame keeps the matrix path
  expect_true(is.matrix(mojolearn:::.check_x(data.frame(a = 1:2, b = c(0.5, 1)))))
  # an output of a table carries the frame's own row names only (as.matrix's rule)
  expect_null(mojolearn:::.ml_table_rows(t))
  named <- df
  rownames(named) <- c("r1", "r2", "r3")
  expect_identical(mojolearn:::.ml_table_rows(mojolearn:::.check_x(named)), c("r1", "r2", "r3"))
  # a data frame as an array argument (a fit's eval_set X): the table form, rank 2
  a <- mojolearn:::.ml_function_array(df)
  expect_identical(a[[4L]], "table")
  expect_identical(a[[2L]], c(3L, 5L))
  expect_s3_class(a[[1L]], "mojolearn_table")
})

test_that("warning classes name every notice category of the core (1 .. 8)", {
  expect_identical(mojolearn:::.ml_warning_classes,
                   c("UserWarning", "RuntimeWarning", "UndefinedMetricWarning", "DataConversionWarning",
                     "DeprecationWarning", "ComplexWarning", "NumericProfileSpeedWarning", "FitFailedWarning"))
})

test_that("logical columns are read as 0 / 1", {
  df <- data.frame(a = c(1, 2, 3, 4, 5, 6), flag = c(TRUE, FALSE, TRUE, TRUE, FALSE, FALSE))
  num <- data.frame(a = df$a, flag = as.numeric(df$flag))
  y <- 1 + 2 * df$a - 3 * num$flag
  m_l <- fit(linear_regression(), df, y)
  m_n <- fit(linear_regression(), num, y)
  expect_identical(predict(m_l, df), predict(m_n, num))
  expect_identical(predict(m_l, num), predict(m_n, num))
  # a logical matrix too
  lm_x <- cbind(c(TRUE, FALSE, TRUE, FALSE), c(FALSE, FALSE, TRUE, TRUE))
  s <- fit(standard_scaler(with_mean = FALSE, with_std = FALSE), lm_x)
  expect_equal(transform(s, lm_x), lm_x * 1)
})

test_that("an integer or logical NA reaches the core as NaN (MOJOLEARN_STRIDED_INT_NA, no copy in R)", {
  xi <- matrix(c(1L, NA, 3L, 5L), ncol = 1L)
  s <- fit(standard_scaler(with_mean = FALSE, with_std = FALSE), xi)
  out <- transform(s, xi)
  expect_true(is.nan(out[2L, 1L]))
  expect_equal(out[-2L, 1L], c(1, 3, 5))
  xl <- matrix(c(TRUE, NA, FALSE, TRUE), ncol = 1L)
  expect_equal(transform(s, xl)[c(1L, 3L, 4L), 1L], c(1, 0, 1))
  expect_true(is.nan(transform(s, xl)[2L, 1L]))
})

test_that("zero rows reach the core and are refused in its words", {
  df <- frame_x()[0, ]
  expect_error(fit(linear_regression(), df, numeric(0)), "0 sample(s)", fixed = TRUE)
})

test_that("NA, NaN and Inf: the core's refusal, and R's NA named in it", {
  df <- frame_x()
  m <- fit(linear_regression(), df, frame_y(df))
  with_na <- df
  with_na$b[2] <- NA
  err <- tryCatch(predict(m, with_na), error = conditionMessage)
  expect_match(err, "Input X contains NaN or infinity (LinearRegression).", fixed = TRUE)
  expect_match(err, "[R: newdata holds NA, which reaches the core as NaN", fixed = TRUE)
  # an integer NA and a logical NA are R's NA too
  with_int_na <- data.frame(a = c(1L, NA, 3L, 4L, 1L, 2L), b = df$b)
  expect_match(tryCatch(predict(m, with_int_na), error = conditionMessage), "newdata holds NA", fixed = TRUE)
  # at fit: X and y are both named when both hold NA
  y_na <- frame_y(df)
  y_na[1] <- NA
  err_fit <- tryCatch(fit(linear_regression(), with_na, y_na), error = conditionMessage)
  expect_match(err_fit, "NaN or infinity", fixed = TRUE)
  expect_match(err_fit, "X and y hold NA", fixed = TRUE)
  # NaN and Inf are not NA: the core's text alone
  with_nan <- df
  with_nan$b[2] <- NaN
  err_nan <- tryCatch(predict(m, with_nan), error = conditionMessage)
  expect_match(err_nan, "Input X contains NaN or infinity (LinearRegression).", fixed = TRUE)
  expect_false(grepl("holds NA", err_nan, fixed = TRUE))
  with_inf <- df
  with_inf$a[1] <- Inf
  err_inf <- tryCatch(predict(m, with_inf), error = conditionMessage)
  expect_match(err_inf, "Input X contains NaN or infinity (LinearRegression).", fixed = TRUE)
  expect_false(grepl("holds NA", err_inf, fixed = TRUE))
  # an estimator whose core takes NaN as missing (the scalers) takes R's NA the same way
  s <- fit(standard_scaler(), frame_x())
  out <- transform(s, with_na)
  expect_true(is.na(out[2, "b"]))
})
