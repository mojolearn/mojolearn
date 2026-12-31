# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Price a row of options in closed form, then recover the volatility from each price."""
import numpy as np
from mojolearn import mcrisk

strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
volatility = np.array([0.28, 0.24, 0.20, 0.19, 0.21])

prices = np.asarray(mcrisk.black_scholes("c", 100.0, strikes, 1.0, 0.05, volatility))
implied = np.asarray(mcrisk.implied_volatility(prices, 100.0, strikes, 1.0, 0.05, "c"))

print("prices", np.round(prices, 3).tolist(), "implied", np.round(implied, 4).tolist())
assert abs(prices[2] - 10.4506) < 1e-3
assert np.abs(implied - volatility).max() < 1e-3
