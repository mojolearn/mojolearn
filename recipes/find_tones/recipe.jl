# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Find the tones in a signal: its spectrum, then the peaks of the power.
using Mojolearn

t = Float32.(0:255) ./ 256
samples = sinpi.(2 * 20 .* t) .+ 0.5f0 .* sinpi.(2 * 50 .* t)

spectrum = Mojolearn.Fft.rfft(samples)         # one term a frequency, from 0
power = abs2.(spectrum)
found = Mojolearn.Signal.find_peaks(power; height = 100.0)

tones = found.peaks .- 1                       # places count from 1 in Julia, frequencies from 0

println("tones at ", tones, " power ", found.peak_heights)
@assert tones == [20, 50]
# by hand: a sine of amplitude a over 256 samples has the power (128 a)^2
@assert maximum(abs.(found.peak_heights ./ [16384, 4096] .- 1)) < 1e-3
