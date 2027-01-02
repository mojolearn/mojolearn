# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A capacitor charged through a resistor, each part a component with connectors; without its ground the circuit is refused in words."""
import numpy as np
import mojolearn as ml


def part(*connectors):
    """A component with these connectors: a voltage, equal where two are joined, and the current into it, which sums to 0 there."""
    system = ml.integrate.EquationSystem()
    for name in connectors:
        system.variable(name + ".v", "across", unit="V")
        system.variable(name + ".i", "flow", unit="A")
    return system


resistor = part("p", "n")
resistor.parameter("R", 2.0, "ohm")
resistor.equations("p.i + n.i == 0", "p.v - n.v == R * p.i")

capacitor = part("p", "n")
capacitor.parameter("C", 0.5, "F")
capacitor.state("v", 0.0, "V")
capacitor.equations("p.i + n.i == 0", "v == p.v - n.v", "C * D(v) == p.i")

source = part("p")
source.parameter("V", 1.0, "V")
source.equations("p.v == V")

circuit = ml.integrate.EquationSystem()
circuit.component("s", source).component("r", resistor).component("c", capacitor).component("g", part("p"))
circuit.connect("s.p", "r.p").connect("r.n", "c.p").connect("c.n", "g.p")
try:
    circuit.compile()                                        # no equation says what the ground's voltage is
    words = ""
except ValueError as refusal:
    words = str(refusal)
print(words)

circuit.equations("g.p.v == 0")
model = circuit.compile()                                    # 13 equations become the one of the capacitor
names = list(model.names("states")[0])
charge = ml.optimize.UserObjective(model.to_program())
times = np.array([0.5, 1.0, 2.0])
solved = np.asarray(ml.integrate.solve_ivp(charge, (0, 2), model.y0, t_eval=times, args=model.args, rtol=1e-5, atol=1e-7).y)
exact = 1 - np.exp(-times)                                   # R C = 1 s
print("state", names, "largest error", float(np.abs(solved[0] - exact).max()))

assert "an equation is missing" in words
assert names == ["c.v"]
assert np.abs(solved[0] - exact).max() < 0.001
