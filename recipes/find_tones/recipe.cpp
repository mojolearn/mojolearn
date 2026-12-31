// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
// Find the tones in a signal: its spectrum, then the peaks of the power.
#include <mojolearn/functions.hpp>

#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool holds, const char *what) { if (!holds) throw std::runtime_error(what); }

int main() try {
    const double turn = 2 * std::acos(-1.0);
    std::vector<float> samples;
    for (int i = 0; i < 256; ++i) {
        const double t = i / 256.0;
        samples.push_back(static_cast<float>(std::sin(turn * 20 * t) + 0.5 * std::sin(turn * 50 * t)));
    }

    const mojolearn::AnyArray spectrum = mojolearn::fft::rfft(samples);
    std::vector<float> power;
    for (std::int64_t k = 0; k < spectrum.size(); ++k) power.push_back(std::norm(spectrum.data<std::complex<float>>()[k]));

    mojolearn::signal::find_peaks_params params;
    params.height = 100.0;
    const mojolearn::Outputs found = mojolearn::signal::find_peaks(power, params);
    const mojolearn::AnyArray &peaks = found.array("peaks"), &heights = found.array("peak_heights");
    check(peaks.size() == 2, "two tones were expected");
    const std::int64_t *at = peaks.data<std::int64_t>();
    const double *height = heights.data<double>();

    std::cout << "tones at " << at[0] << " " << at[1] << " power " << height[0] << " " << height[1] << "\n";
    check(at[0] == 20 && at[1] == 50, "a tone is misplaced");
    // by hand: a sine of amplitude a over 256 samples has the power (128 a)^2
    check(std::fabs(height[0] / 16384 - 1) < 1e-3 && std::fabs(height[1] / 4096 - 1) < 1e-3, "a power is off");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
