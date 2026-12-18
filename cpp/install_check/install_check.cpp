// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//
// The C++ install check (tools/ops/install_checks.sh): built by a fresh CMake project outside the checkout from the
// release's native archive alone (find_package(mojolearn) with CMAKE_PREFIX_PATH at the unpacked archive, as
// cpp/README.md says: its C++ headers, its CMake package and the library lib/mojolearn_select chooses). One small fit
// and predict over the real library, the same fit in every
// language's install check: KMeans with 2 clusters and seed 0 over the 6 rows below. It prints what the library says
// it is (runtime_report: its version, vendor and schema hash), the column it runs on and the predicted rows; exit 1
// on an error or when the prediction is not one label per row.
#include <mojolearn/estimators.hpp>
#include <mojolearn/functions.hpp>

#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

int main() {
    try {
        std::vector<double> X = {0, 0, 0, 1, 1, 0, 10, 10, 10, 11, 11, 10};  // 6 rows x 2 features, row-major
        mojolearn::KMeans::Params params;
        params.n_clusters = 2;
        params.random_state = 0;
        mojolearn::KMeans km(params);
        km.fit(mojolearn::MatrixView<const double>(X, 6, 2));
        mojolearn::Matrix<std::int32_t> labels = km.predict(mojolearn::MatrixView<const double>(X, 6, 2));
        const mojolearn::Column column = mojolearn::column();
        std::cout << "INSTALL_CHECK report " << mojolearn::runtime_report() << "\n";
        std::cout << "INSTALL_CHECK column device=" << column.device << " vendor=" << column.vendor
                  << " numeric_mode=" << column.numeric_mode << "\n";
        std::cout << "INSTALL_CHECK rows " << labels.rows() * labels.cols() << "\n";
        return labels.rows() * labels.cols() == 6 ? 0 : 1;
    } catch (const std::exception &e) {
        std::cout << "INSTALL_CHECK error: " << e.what() << "\n";
        return 1;
    }
}
