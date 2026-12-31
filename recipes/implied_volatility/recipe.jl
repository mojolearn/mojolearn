# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Price a row of options in closed form, then recover the volatility from each price.
using Mojolearn
const Mcrisk = Mojolearn.Mcrisk

strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
volatility = [0.28, 0.24, 0.20, 0.19, 0.21]
spot, years, rate = [100.0], [1.0], [0.05]     # one value serves every option

prices = Mcrisk.black_scholes(spot, strikes, years, rate, volatility; flag = "c")
implied = Mcrisk.implied_volatility(prices, spot, strikes, years, rate; flag = "c")

println("prices ", prices, " implied ", implied)
@assert abs(prices[3] - 10.4506) < 1e-3
@assert maximum(abs.(implied .- volatility)) < 1e-3
