// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
// Check that a fit repeats to the bit: twice here, and from a saved file.
#include <mojolearn/estimators.hpp>

#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool holds, const char *what) { if (!holds) throw std::runtime_error(what); }

static bool same(const mojolearn::Matrix<float> &a, const mojolearn::Matrix<float> &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), static_cast<std::size_t>(a.size()) * sizeof(float)) == 0;
}

int main() try {
    std::vector<float> x, y;
    for (int i = 0; i < 300; ++i) {
        float row[4];
        for (int j = 0; j < 4; ++j) row[j] = static_cast<float>(i * (21 + 14 * j) % 101) / 101.0f;
        x.insert(x.end(), row, row + 4);
        y.push_back(row[0] + 2 * row[1] * row[2]);
    }
    const mojolearn::MatrixView<const float> rows(x, 300, 4);

    mojolearn::GradientBoosting::Params params;
    params.iterations = 20;
    params.depth = 3;
    params.learning_rate = 0.2;
    mojolearn::GradientBoosting first(params), second(params);
    first.fit(rows, y);
    second.fit(rows, y);
    const auto expected = first.predict(rows);

    const std::string path = (std::filesystem::temp_directory_path() / "mojolearn_same_bits_cpp.model").string();
    first.save_model(path);
    auto loaded = mojolearn::load<mojolearn::GradientBoosting>(path);
    std::filesystem::remove(path);

    const mojolearn::Column column = mojolearn::column();
    std::cout << "ran on " << column.vendor << " fitted digest " << first.fitted_digest() << "\n";   // compare between machines
    check(first.fitted_digest() == second.fitted_digest(), "the two fits differ");
    check(same(expected, second.predict(rows)), "the two fits predict other bits");
    check(same(expected, loaded.predict(rows)), "the loaded model predicts other bits");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
