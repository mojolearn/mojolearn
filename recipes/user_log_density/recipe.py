# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Write a log density of your own as a program and sample from it; its gradient is found for you."""
import os
import tempfile

import numpy as np
import mojolearn as ml

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "density.program")
    with ml.ops.Session(record=False) as c:
        theta = c.full([1], 0.0)
        z = c.scale(c.sub(theta, c.full([1], 3.0)), 2.0)                # (theta - 3) / 0.5
        c.capture(inputs=[theta], outputs=[c.scale(c.sum(c.mul(z, z)), -0.5)]).save(path)

    target = ml.bayes.UserModel(path)
    mcmc = ml.bayes.MCMC(ml.bayes.NUTS(target), num_warmup=300, num_samples=1000, num_chains=4)
    mcmc.run(rng_key=0)
    draws = np.asarray(mcmc.get_samples()["theta"]).ravel()

print("mean", round(float(draws.mean()), 3), "sd", round(float(draws.std()), 3))
assert draws.size == 4000
assert abs(draws.mean() - 3.0) < 0.1
assert abs(draws.std() - 0.5) < 0.07
