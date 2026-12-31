// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
// Reduce four dependent columns to the two directions that hold their variance.
#include <mojolearn/estimators.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool holds, const char *what) { if (!holds) throw std::runtime_error(what); }

int main() try {
    // 25 rows (a, b, a + b, a - b): two numbers decide all four
    std::vector<float> x;
    for (int i = 0; i < 25; ++i) {
        const float a = static_cast<float>(i % 5 - 2), b = static_cast<float>(i / 5 - 2);
        x.insert(x.end(), {a, b, a + b, a - b});
    }
    const mojolearn::MatrixView<const float> rows(x, 25, 4);

    mojolearn::PCA::Params params;
    params.n_components = 2;
    mojolearn::PCA pca(params);
    pca.fit(rows);
    const auto z = pca.transform(rows);
    double explained = 0;
    const auto ratio = pca.explained_variance_ratio_();
    for (float r : ratio) explained += r;
    const auto back = pca.inverse_transform(z);

    std::cout << "shape " << z.rows() << " x " << z.cols() << " explained variance " << explained << "\n";
    check(z.rows() == 25 && z.cols() == 2, "the shape is off");
    check(explained > 0.999, "variance was lost");
    for (std::size_t k = 0; k < x.size(); ++k) check(std::fabs(back.data()[k] - x[k]) < 1e-3f, "a row did not come back");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
