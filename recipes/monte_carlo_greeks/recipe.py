# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Differentiate a Monte Carlo option price: delta and vega from one simulation, beside the closed form."""
import numpy as np
import mojolearn as ml

STRIKE, YEARS, RATE = 100.0, 1.0, 0.05

with ml.ops.Session(record=True) as s:
    spot = s.tensor(np.array([100.0], np.float32), requires_grad=True)
    volatility = s.tensor(np.array([0.2], np.float32), requires_grad=True)
    answer = s.mcrisk.mc_european("c", spot, STRIKE, YEARS, RATE, volatility, n_paths=100000, random_state=0)
    price = s.sum(answer.price)
    s.backward(price)
    simulated = float(s.scalar(price))
    delta, vega = float(s.grad(spot)[0]), float(s.grad(volatility)[0])

exact = ml.mcrisk.black_scholes("c", 100.0, STRIKE, YEARS, RATE, 0.2)
exact_delta = ml.mcrisk.delta("c", 100.0, STRIKE, YEARS, RATE, 0.2)
exact_vega = 100.0 * ml.mcrisk.vega("c", 100.0, STRIKE, YEARS, RATE, 0.2)    # vega() is per percentage point

print("price", round(simulated, 3), round(exact, 3), "delta", round(delta, 4), round(exact_delta, 4),
      "vega", round(vega, 2), round(exact_vega, 2))
assert abs(simulated - exact) < 0.25
assert abs(delta - exact_delta) < 0.02
assert abs(vega - exact_vega) < 1.5
