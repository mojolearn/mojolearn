# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn how a cart answers to its motor from a record of both, then drive it with a predictive controller on the learned model."""
import numpy as np
from mojolearn.control import LinearMPC
from mojolearn.sindy import SINDy, STLSQ, PolynomialLibrary

# the cart, known here only to make the record: place and speed a tenth of a second later, with friction
A_TRUE = np.array([[1.0, 0.1], [0.0, 0.9]])
B_TRUE = np.array([[0.005], [0.1]])


def drive(state, force):
    return A_TRUE @ state + B_TRUE @ force


rng = np.random.default_rng(0)
forces = rng.uniform(-1, 1, (300, 1))
states = [np.array([0.5, 0.0])]
for force in forces[:-1]:
    states.append(drive(states[-1], force))

model = SINDy(STLSQ(threshold=0.002), PolynomialLibrary(degree=1), discrete_time=True)
model.fit(np.float32(states), u=np.float32(forces))
found = np.asarray(model.coefficients())                     # a row a state, over 1, place, speed, force
A, B = np.float32(found[:, 1:3]), np.float32(found[:, 3:])

controller = LinearMPC(A, B, np.diag(np.float32([1.0, 0.1])), np.float32([[0.01]]), horizon=20, u_lower=-1.0, u_upper=1.0)
state, used = np.array([2.0, 0.0]), []
for step in range(80):                                       # the plan is the model's; the cart moves by its own law
    force = np.asarray(controller.step(np.float32(state)).u0, np.float64).ravel()
    used.append(float(force[0]))
    state = drive(state, force)

print("largest error of the model", float(np.abs(np.hstack([A - A_TRUE, B - B_TRUE])).max()), "state at the end", np.round(state, 4).tolist())
assert np.abs(A - A_TRUE).max() < 1e-3 and np.abs(B - B_TRUE).max() < 1e-3
assert np.abs(used).max() <= 1 + 1e-5 and min(used) < -0.9   # the limit is kept, and it was met
assert np.abs(state).max() < 0.05
