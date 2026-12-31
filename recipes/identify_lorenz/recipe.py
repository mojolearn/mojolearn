# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Find the equations of the Lorenz system in measured states, simulate them, and refine one coefficient through the solver."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn.sindy import SINDy, STLSQ, FiniteDifference, PolynomialLibrary

# the system itself, over 1, x, y, z, x^2, x y, x z, y^2, y z, z^2: only to make the measurements
TRUE = np.zeros((3, 10), np.float32)
TRUE[0, [1, 2]] = -10, 10                                    # x' = 10 (y - x)
TRUE[1, [1, 2, 6]] = 28, -1, -1                              # y' = x (28 - z) - y
TRUE[2, [3, 5]] = -8 / 3, 1                                  # z' = x y - 8/3 z
start = np.array([-8.0, 7.0, 27.0], np.float32)
t = np.arange(0, 4, 0.002)
measured = np.asarray(SINDy(coef=TRUE).simulate(start, t, integrator="DOP853", rtol=1e-8, atol=1e-8))

model = SINDy(STLSQ(threshold=0.2), PolynomialLibrary(degree=2), FiniteDifference(order=4))
model.fit(measured, t)
for name, right in zip("xyz", model.equations()):
    print(name + "' =", right)
found = np.asarray(model.coefficients())
print("score", float(model.score(measured, t)))

# how far they can be off, from the data: on the features it kept a fit is least squares, so the error of an equation's coefficients is at most
# the length of what its derivatives are off by, over the smallest singular value of the features
features = np.asarray(PolynomialLibrary(degree=2).transform(measured), np.float64)
off = np.asarray(FiniteDifference(order=4)(measured, t), np.float64) - features @ TRUE.T
bound = np.linalg.norm(off, axis=0) / np.linalg.svd(features, compute_uv=False)[-1] + 1e-5  # (and float32's rounding of 28)
print("largest error", np.abs(found - TRUE).max(), "bound", bound)

# a coefficient known badly, 25 for 28, found again from a short run: the gradient goes back through integrate.solve_ivp
rough = found.copy()
rough[1, 1] = 25.0
times = np.linspace(0.05, 0.5, 10)
target = np.asarray(SINDy(coef=TRUE).simulate(start, np.concatenate([[0.0], times]), rtol=1e-6))[1:].T
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "lorenz.program")
    SINDy(coef=rough).to_program(path, coefficients_as_args=True)
    right_side = ml.optimize.UserObjective(path)
    which = np.zeros(30, np.float32)
    which[11] = 1.0                                          # the coefficient of x in the second equation
    with ml.ops.Session(record=True) as s:
        x0, goal = s.tensor(start), s.tensor(np.ascontiguousarray(target, np.float32))
        others, mark = s.tensor(np.where(which > 0, 0, rough.ravel()).astype(np.float32)), s.tensor(which)
        rho = s.tensor(np.array([25.0], np.float32), requires_grad=True)
        adam = s.optimizer("adam", lr=0.1)
        for step in range(150):
            run = s.integrate.solve_ivp(right_side, (0, 0.5), x0, t_eval=times, rtol=1e-6, args=s.add(others, s.mul(mark, rho)))
            s.backward(s.mse_loss(run.y, goal))
            s.step(adam, [rho])
            s.reset()
        refined = float(s.numpy(rho)[0])

print("refined", round(refined, 3), "true 28")
assert ((np.abs(found) > 0) == (TRUE != 0)).all()
assert (np.linalg.norm(found - TRUE, axis=1) <= bound).all()
assert abs(refined - 28) < abs(rough[1, 1] - 28) / 2          # at least half of what was wrong is mended
