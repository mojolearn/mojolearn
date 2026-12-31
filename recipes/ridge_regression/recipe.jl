# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Fit a ridge regression and recover the coefficients that made the data.
using Mojolearn

# 125 rows of a 5 x 5 x 5 grid, y = 2 a - b + 0.5 c + 3
X = Float32[(j == 1 ? i % 5 : j == 2 ? i ÷ 5 % 5 : i ÷ 25) for i in 0:124, j in 1:3]
y = X * Float32[2, -1, 0.5] .+ 3.0f0

model = Ridge(alpha = 0.1)
fit!(model, X, y)
coef = vec(model.coef_)
intercept = first(model.intercept_)
r2 = score(model, X, y)

println("coef ", coef, " intercept ", intercept, " R2 ", r2)
@assert maximum(abs.(coef .- [2, -1, 0.5])) < 0.01
@assert abs(intercept - 3) < 0.01
@assert r2 > 0.999
close(model)
