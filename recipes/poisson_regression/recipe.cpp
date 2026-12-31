// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
// Fit a generalized linear model of rates: Poisson regression with a log link.
#include <mojolearn/estimators.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool holds, const char *what) { if (!holds) throw std::runtime_error(what); }

int main() try {
    // 25 rows of a grid, the rate exp(1 + 0.4 a - 0.3 b)
    std::vector<float> x, y;
    for (int i = 0; i < 25; ++i) {
        const float a = static_cast<float>(i % 5) / 2 - 1, b = static_cast<float>(i / 5) / 2 - 1;
        x.insert(x.end(), {a, b});
        y.push_back(std::exp(1 + 0.4f * a - 0.3f * b));
    }
    const mojolearn::MatrixView<const float> rows(x, 25, 2);

    mojolearn::PoissonRegressor::Params params;
    params.alpha = 0.0;
    mojolearn::PoissonRegressor model(params);
    model.fit(rows, y);
    const auto coef = model.attribute<double>("coef_");
    const double intercept = model.attribute<double>("intercept_").data()[0];
    const auto rates = model.predict(rows);

    std::cout << "coef " << coef.data()[0] << " " << coef.data()[1] << " intercept " << intercept << "\n";
    check(std::fabs(coef.data()[0] - 0.4) < 0.01 && std::fabs(coef.data()[1] + 0.3) < 0.01, "a coefficient is off");
    check(std::fabs(intercept - 1.0) < 0.01, "the intercept is off");
    for (auto rate : rates) check(rate > 0, "a rate is not positive");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
