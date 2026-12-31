# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Price a row of options in closed form, then recover the volatility from each price.
library(mojolearn)

strikes <- c(80, 90, 100, 110, 120)
volatility <- c(0.28, 0.24, 0.20, 0.19, 0.21)

prices <- mcrisk$black_scholes("c", 100, strikes, 1, 0.05, volatility)
implied <- mcrisk$implied_volatility(prices, 100, strikes, 1, 0.05, "c")

cat("prices", prices, "implied", implied, "\n")
stopifnot(abs(prices[3] - 10.4506) < 1e-3,
          max(abs(implied - volatility)) < 1e-3)
