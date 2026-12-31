# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Reduce four dependent columns to the two directions that hold their variance.
library(mojolearn)

# 25 rows (a, b, a + b, a - b): two numbers decide all four
a <- 0:24 %% 5 - 2
b <- 0:24 %/% 5 - 2
X <- unname(cbind(a, b, a + b, a - b))

model <- fit(pca(n_components = 2), X)
Z <- transform(model, X)
explained <- sum(attribute(model, "explained_variance_ratio_"))
back <- inverse_transform(model, Z)

cat("shape", dim(Z), "explained variance", explained, "\n")
stopifnot(identical(as.integer(dim(Z)), c(25L, 2L)),
          explained > 0.999,
          max(abs(back - X)) < 1e-3)
