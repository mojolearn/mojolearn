# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Solve Poisson's equation, laplacian(u) = f, on a periodic square and compare with the exact answer.
using Mojolearn

side = 32
at = [2pi * i / side for i in 0:side-1]
exact = [sin(x) * cos(2y) for x in at, y in at]
source = Float32.(-5 .* exact)                 # the laplacian of the exact answer: -(1 + 4) u

u = Mojolearn.Pde.spectral_poisson(source; length = 2pi)
error_ = maximum(abs.(u .- exact))

println("largest error ", error_)
@assert size(u) == (side, side)
@assert error_ < 1e-4
