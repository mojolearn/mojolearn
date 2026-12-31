# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Fit a ridge regression and recover the coefficients that made the data.
library(mojolearn)

# 125 rows of a 5 x 5 x 5 grid, y = 2 a - b + 0.5 c + 3
i <- 0:124
X <- cbind(i %% 5, (i %/% 5) %% 5, i %/% 25)
y <- as.vector(X %*% c(2, -1, 0.5)) + 3

model <- fit(ridge(alpha = 0.1), X, y)     # fit() returns the fitted model
weights <- as.numeric(attribute(model, "coef_"))
intercept <- as.numeric(attribute(model, "intercept_"))
r2 <- score(model, X, y)

cat("coef", weights, "intercept", intercept, "R2", r2, "\n")
stopifnot(max(abs(weights - c(2, -1, 0.5))) < 0.01,
          abs(intercept - 3) < 0.01,
          r2 > 0.999)
