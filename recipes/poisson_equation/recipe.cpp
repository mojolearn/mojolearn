// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
// Solve Poisson's equation, laplacian(u) = f, on a periodic square and compare with the exact answer.
#include <mojolearn/functions.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool holds, const char *what) { if (!holds) throw std::runtime_error(what); }

int main() try {
    constexpr int side = 32;
    const double turn = 2 * std::acos(-1.0);
    std::vector<double> exact;
    std::vector<float> source;
    for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j) {
            exact.push_back(std::sin(i * turn / side) * std::cos(2 * j * turn / side));
            source.push_back(static_cast<float>(-5 * exact.back()));      // the laplacian of u: -(1 + 4) u
        }

    mojolearn::pde::spectral_poisson_params params;
    params.length = turn;
    const mojolearn::AnyArray u =
        mojolearn::pde::spectral_poisson(mojolearn::MatrixView<const float>(source, side, side), params);
    double error = 0;
    for (std::size_t k = 0; k < exact.size(); ++k) error = std::max(error, std::fabs(u.data<float>()[k] - exact[k]));

    std::cout << "largest error " << error << "\n";
    check(u.rank() == 2 && u.extent(0) == side && u.extent(1) == side, "the shape is off");
    check(error < 1e-4, "the answer is off");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
