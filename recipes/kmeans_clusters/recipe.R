# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Find three clusters with k-means and check their centers.
library(mojolearn)

# nine points around each of three centers
truth <- rbind(c(0, 0), c(5, 5), c(10, 0))
offsets <- as.matrix(expand.grid(c(-0.1, 0, 0.1), c(-0.1, 0, 0.1)))
X <- truth[rep(1:3, each = 9), ] + offsets[rep(1:9, times = 3), ]
dimnames(X) <- NULL

model <- fit(k_means(n_clusters = 3, n_init = 5, random_state = 7), X)
labels <- predict(model, X)                    # cluster numbers, from 0
found <- attribute(model, "cluster_centers_")
found <- found[order(found[, 1]), ]

cat("centers", format(t(found), digits = 4), "digest", fitted_digest(model), "\n")
stopifnot(max(abs(found - truth)) < 0.01,
          all(tapply(labels, rep(1:3, each = 9), function(l) length(unique(l))) == 1))
