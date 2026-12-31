// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
// Find three clusters with k-means and check their centers.
#include <mojolearn/estimators.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool holds, const char *what) { if (!holds) throw std::runtime_error(what); }

int main() try {
    // nine points around each of three centers
    const std::array<std::array<float, 2>, 3> truth = {{{0.0f, 0.0f}, {5.0f, 5.0f}, {10.0f, 0.0f}}};
    std::vector<float> x;
    for (const auto &center : truth)
        for (float dx : {-0.1f, 0.0f, 0.1f})
            for (float dy : {-0.1f, 0.0f, 0.1f}) x.insert(x.end(), {center[0] + dx, center[1] + dy});
    const mojolearn::MatrixView<const float> rows(x, 27, 2);

    mojolearn::KMeans::Params params;
    params.n_clusters = 3;
    params.n_init = 5;
    params.random_state = 7;
    mojolearn::KMeans model(params);
    model.fit(rows);
    const auto labels = model.predict(rows);
    const auto fitted = model.cluster_centers_();
    std::vector<std::array<float, 2>> centers;
    for (int k = 0; k < 3; ++k) centers.push_back({fitted(k, 0), fitted(k, 1)});
    std::sort(centers.begin(), centers.end());

    std::cout << "centers";
    for (const auto &c : centers) std::cout << " (" << c[0] << ", " << c[1] << ")";
    std::cout << " digest " << model.fitted_digest() << "\n";
    for (int k = 0; k < 3; ++k)
        check(std::fabs(centers[k][0] - truth[k][0]) < 0.01f && std::fabs(centers[k][1] - truth[k][1]) < 0.01f,
              "a center is off");
    for (int i = 0; i < 27; ++i) check(labels(i, 0) == labels(i / 9 * 9, 0), "a group was split");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
