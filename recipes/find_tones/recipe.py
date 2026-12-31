# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Find the tones in a signal: its spectrum, then the peaks of the power."""
import numpy as np
import mojolearn as ml

t = np.arange(256, dtype=np.float32) / 256
signal = (np.sin(2 * np.pi * 20 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)).astype(np.float32)

spectrum = np.asarray(ml.fft.rfft(signal))
power = (np.abs(spectrum) ** 2).astype(np.float32)
peaks, properties = ml.signal.find_peaks(power, height=100.0)

print("tones at", np.asarray(peaks).tolist(), "power", np.round(properties["peak_heights"], 1).tolist())
assert np.asarray(peaks).tolist() == [20, 50]
# by hand: a sine of amplitude a over 256 samples has the power (128 a)^2
assert np.abs(np.asarray(properties["peak_heights"]) / [16384.0, 4096.0] - 1).max() < 1e-3
