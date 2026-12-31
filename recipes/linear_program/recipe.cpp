// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
// Solve a small linear program and read which constraints are tight.
#include <mojolearn/functions.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool holds, const char *what) { if (!holds) throw std::runtime_error(what); }

int main() try {
    const std::vector<double> cost = {-1, -2};         // minimize -x1 - 2 x2, that is, maximize x1 + 2 x2
    const std::vector<double> limits = {1, 1, 1, 3};   // x1 + x2 <= 4 and x1 + 3 x2 <= 6, both x >= 0
    const std::vector<double> bounds_above = {4, 6};

    const mojolearn::Outputs result =
        mojolearn::optimize::linprog(cost, mojolearn::MatrixView<const double>(limits, 2, 2), bounds_above);
    const double *x = result.array("x").data<double>();
    const double *slack = result.array("slack").data<double>();

    std::cout << "x " << x[0] << " " << x[1] << " slack " << slack[0] << " " << slack[1] << "\n";
    check(std::fabs(x[0] - 3) < 1e-6 && std::fabs(x[1] - 1) < 1e-6, "the vertex is off");
    check(std::fabs(cost[0] * x[0] + cost[1] * x[1] + 5) < 1e-6, "the value is off");
    check(std::fabs(slack[0]) < 1e-6 && std::fabs(slack[1]) < 1e-6, "both constraints should be tight");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
