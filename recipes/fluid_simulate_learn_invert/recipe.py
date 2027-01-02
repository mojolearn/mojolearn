# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Simulate fluids, teach a Fourier neural operator to predict them, and find a viscosity from observations by differentiating the simulation."""
import numpy as np
import mojolearn as ml

n, viscosity = 32, 0.02
rng = np.random.default_rng(0)
x = np.arange(n) * 2 * np.pi / n
X, Y = np.meshgrid(x, x)


def starts(count):
    """Random smooth vorticities: waves of one to three a side."""
    field = np.zeros((count, n, n))
    for a in range(4):
        for b in range(-3, 4):
            if (a, b) > (0, 0):
                size, phase = rng.normal(size=(2, count, 1, 1))
                field += size * np.cos(a * X + b * Y + 2 * np.pi * phase) / (a * a + b * b)
    return field.astype(np.float32)


def later(field, nu=viscosity):
    """The vorticity one unit of time on, of all the flows in one call."""
    return np.asarray(ml.pde.navier_stokes_2d(field, viscosity=nu, dt=0.05, steps=20).vorticity)


# 1, 2: simulate, and keep each flow with what it becomes as an example
before = starts(160)
after = later(before)

# 3: a Fourier neural operator from the one to the other
operator = (ml.nn.FNO((12, 12), 1, 1, 16, n_layers=3, size=(n, n))
            .configure(ml.nn.MSELoss(), ml.optim.Adam(lr=3e-3)))
operator.fit(before[:128, None], after[:128, None], epochs=40, batch_size=16, seed=0)

# 4: flows it has not seen, and, the operator applied to its own answer, two units of time on
once = np.asarray(operator.predict(before[128:, None])).reshape(-1, n, n)
twice = np.asarray(operator.predict(once[:, None])).reshape(-1, n, n)
unseen, further = after[128:], later(after[128:])
error = np.linalg.norm(once - unseen) / np.linalg.norm(unseen)
still = np.linalg.norm(before[128:] - unseen) / np.linalg.norm(unseen)          # the error of saying that nothing moves
print("error one step on", round(float(error), 4), "two", round(float(np.linalg.norm(twice - further) / np.linalg.norm(further)), 4),
      "of no change", round(float(still), 4))

# 5, 6: a fluid of unknown viscosity seen once; the loss is differentiated through every step of the simulation
start, seen = before[0], later(before[0], 0.05)
guess = np.log(0.2)
for step in range(10):                                             # Gauss-Newton's step in the one unknown
    with ml.ops.Session(record=True) as s:
        nu = s.tensor(np.exp([guess]).astype(np.float32), requires_grad=True)
        flow = s.pde.navier_stokes_2d(s.tensor(start), viscosity=nu, dt=0.05, steps=20)
        miss = s.sub(flow.vorticity, s.tensor(seen))
        loss = s.mean(s.mul(miss, miss))
        s.backward(loss)
        value, slope = float(s.numpy(loss)), float(s.grad(nu)[0]) * np.exp(guess)
    if value < 1e-9:                                               # the data are exact: the two fields agree, 3e-5 of a vorticity about 1
        break
    guess -= np.clip(2 * value / slope, -1.0, 1.0)                 # the loss is a square: its root falls along a line
print("viscosity", round(float(np.exp(guess)), 5))

assert error < still                                               # it knows more than that nothing moves
# every wave has one length or more a side, so a viscosity off by d changes the field's size, over the unit of time, by d of it or more: what
# the fields may miss each other by, 1e-9 ** 0.5, over that size bounds d; twice it, for the flow is not linear
assert value < 1e-9 and abs(np.exp(guess) - 0.05) < 2 * 1e-9 ** 0.5 / np.sqrt(np.mean(seen ** 2))
