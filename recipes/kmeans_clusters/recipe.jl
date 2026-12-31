# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Find three clusters with k-means and check their centers.
using Mojolearn

# nine points around each of three centers
truth = Float32[0 0; 5 5; 10 0]
offsets = Float32[-0.1, 0, 0.1]
X = reduce(vcat, [truth[k:k, :] .+ [dx dy] for k in 1:3 for dx in offsets for dy in offsets])

model = KMeans(n_clusters = 3, n_init = 5, random_state = 7)
fit!(model, X)
labels = predict(model, X)                     # cluster numbers, from 0
centers = sortslices(model.cluster_centers_, dims = 1)

println("centers ", centers, " digest ", fitted_digest(model))
@assert maximum(abs.(centers .- truth)) < 0.01
@assert all(labels[i] == labels[9 * ((i - 1) ÷ 9) + 1] for i in 1:27)
close(model)
