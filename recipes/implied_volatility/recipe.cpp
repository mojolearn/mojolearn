// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
// Price a row of options in closed form, then recover the volatility from each price.
#include <mojolearn/functions.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool holds, const char *what) { if (!holds) throw std::runtime_error(what); }

int main() try {
    const std::vector<double> strikes = {80, 90, 100, 110, 120}, volatility = {0.28, 0.24, 0.20, 0.19, 0.21};
    const std::vector<double> spot = {100}, years = {1}, rate = {0.05};      // one value serves every option

    mojolearn::mcrisk::black_scholes_params call;
    call.flag = "c";
    const mojolearn::AnyArray priced = mojolearn::mcrisk::black_scholes(spot, strikes, years, rate, volatility, call);
    const std::vector<float> prices(priced.data<float>(), priced.data<float>() + priced.size());

    mojolearn::mcrisk::implied_volatility_params same;
    same.flag = "c";
    const mojolearn::AnyArray implied =
        mojolearn::mcrisk::implied_volatility(prices, spot, strikes, years, rate, mojolearn::Input(), same);

    std::cout << "strike price implied\n";
    for (std::size_t i = 0; i < strikes.size(); ++i)
        std::cout << strikes[i] << " " << prices[i] << " " << implied.data<float>()[i] << "\n";
    check(std::fabs(prices[2] - 10.4506) < 1e-3, "the price at the money is off");
    for (std::size_t i = 0; i < strikes.size(); ++i)
        check(std::fabs(implied.data<float>()[i] - volatility[i]) < 1e-3, "a volatility did not come back");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
