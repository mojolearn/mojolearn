# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Check that a fit repeats to the bit: twice here, and from a saved file.
using Mojolearn

X = Float32[(i * step % 101) / 101 for i in 0:299, step in (21, 35, 49, 63)]
y = X[:, 1] .+ 2 .* X[:, 2] .* X[:, 3]

fitted() = fit!(GradientBoosting(iterations = 20, depth = 3, learning_rate = 0.2), X, y)
first_, second_ = fitted(), fitted()
expected = predict(first_, X)
loaded = mktempdir() do folder
    path = save_model(joinpath(folder, "same_bits.model"), first_)
    load_model(GradientBoosting, path)
end

println("ran on ", mojolearn_column().vendor, " fitted digest ", fitted_digest(first_))   # compare between machines
@assert fitted_digest(first_) == fitted_digest(second_)
@assert reinterpret(UInt32, expected) == reinterpret(UInt32, predict(second_, X))
@assert reinterpret(UInt32, expected) == reinterpret(UInt32, predict(loaded, X))
