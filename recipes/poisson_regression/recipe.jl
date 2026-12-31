# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Fit a generalized linear model of rates: Poisson regression with a log link.
using Mojolearn

# 25 rows of a grid, the rate exp(1 + 0.4 a - 0.3 b)
X = Float32[(j == 1 ? i % 5 : i ÷ 5) / 2 - 1 for i in 0:24, j in 1:2]
y = exp.(1 .+ X * Float32[0.4, -0.3])

model = PoissonRegressor(alpha = 0.0)
fit!(model, X, y)
coef = vec(model.coef_)

println("coef ", coef, " intercept ", model.intercept_)
@assert maximum(abs.(coef .- [0.4, -0.3])) < 0.01
@assert abs(model.intercept_ - 1) < 0.01
@assert all(predict(model, X) .> 0)
close(model)
