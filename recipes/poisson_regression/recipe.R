# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Fit a generalized linear model of rates: Poisson regression with a log link.
library(mojolearn)

# 25 rows of a grid, the rate exp(1 + 0.4 a - 0.3 b)
X <- cbind(0:24 %% 5, 0:24 %/% 5) / 2 - 1
y <- exp(1 + as.vector(X %*% c(0.4, -0.3)))

model <- fit(poisson_regressor(alpha = 0), X, y)
weights <- as.numeric(attribute(model, "coef_"))
intercept <- as.numeric(attribute(model, "intercept_"))

cat("coef", weights, "intercept", intercept, "\n")
stopifnot(max(abs(weights - c(0.4, -0.3))) < 0.01,
          abs(intercept - 1) < 0.01,
          all(predict(model, X) > 0))
