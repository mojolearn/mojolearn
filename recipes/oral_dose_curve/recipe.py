# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Simulate the drug amounts after one oral dose and check them against the one-compartment formula."""
import numpy as np
from mojolearn import pharmacometrics as pmx

KA, CLEARANCE, VOLUME, DOSE = 1.5, 2.0, 20.0, 100.0
time = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
amount = np.where(time == 0, DOSE, 0.0)

result = pmx.simulate(time, amt=amount, model="one_compartment_oral", params=[KA, CLEARANCE, VOLUME])
central = np.asarray(result.amounts)[:, -1]                  # columns: the depot, the central compartment

k = CLEARANCE / VOLUME
formula = DOSE * KA / (KA - k) * (np.exp(-k * time) - np.exp(-KA * time))
peak = float(time[np.argmax(central)])

print("concentration", np.round(central / VOLUME, 3).tolist(), "highest at", peak)
assert np.abs(central - formula).max() < 0.05
assert peak == 2.0
