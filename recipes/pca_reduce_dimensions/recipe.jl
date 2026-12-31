# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Reduce four dependent columns to the two directions that hold their variance.
using Mojolearn

# 25 rows (a, b, a + b, a - b): two numbers decide all four
a = Float32[i % 5 - 2 for i in 0:24]
b = Float32[i ÷ 5 - 2 for i in 0:24]
X = [a b (a .+ b) (a .- b)]

pca = PCA(n_components = 2)
fit!(pca, X)
Z = transform(pca, X)
explained = sum(pca.explained_variance_ratio_)
back = inverse_transform(pca, Z)

println("shape ", size(Z), " explained variance ", explained)
@assert size(Z) == (25, 2)
@assert explained > 0.999
@assert maximum(abs.(back .- X)) < 1e-3
close(pca)
