// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
// Fit a ridge regression and recover the coefficients that made the data.
#include <mojolearn/estimators.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool holds, const char *what) { if (!holds) throw std::runtime_error(what); }

int main() try {
    // 125 rows of a 5 x 5 x 5 grid, y = 2 a - b + 0.5 c + 3
    std::vector<float> x, y;
    for (int i = 0; i < 125; ++i) {
        const float a = static_cast<float>(i % 5), b = static_cast<float>(i / 5 % 5), c = static_cast<float>(i / 25);
        x.insert(x.end(), {a, b, c});
        y.push_back(2 * a - b + 0.5f * c + 3);
    }
    const mojolearn::MatrixView<const float> rows(x, 125, 3);

    mojolearn::Ridge::Params params;
    params.alpha = 0.1;
    mojolearn::Ridge model(params);
    model.fit(rows, y);
    const auto coef = model.coef_();
    const double intercept = model.intercept_().data()[0];
    const double r2 = model.score(rows, y);

    std::cout << "coef " << coef.data()[0] << " " << coef.data()[1] << " " << coef.data()[2] << " intercept "
              << intercept << " R2 " << r2 << "\n";
    const float want[] = {2.0f, -1.0f, 0.5f};
    for (int j = 0; j < 3; ++j) check(std::fabs(coef.data()[j] - want[j]) < 0.01f, "a coefficient is off");
    check(std::fabs(intercept - 3.0) < 0.01, "the intercept is off");
    check(r2 > 0.999, "the fit is poor");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
