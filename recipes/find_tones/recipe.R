# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Find the tones in a signal: its spectrum, then the peaks of the power.
library(mojolearn)

t <- (0:255) / 256
samples <- sin(2 * pi * 20 * t) + 0.5 * sin(2 * pi * 50 * t)

spectrum <- fft_fns$rfft(samples)              # one term a frequency, from 0
power <- Mod(spectrum)^2
found <- signal$find_peaks(power, height = 100)
peaks <- as.numeric(as.character(found$peaks)) # 64-bit integers, as R's numbers

cat("tones at", peaks, "power", found$peak_heights, "\n")
# by hand: a sine of amplitude a over 256 samples has the power (128 a)^2
stopifnot(all(peaks == c(20, 50)),             # the frequencies: places counted from 0
          max(abs(found$peak_heights / c(16384, 4096) - 1)) < 1e-3)
