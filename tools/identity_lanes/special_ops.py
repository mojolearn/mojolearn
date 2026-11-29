# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE scvi-1's IDENTITY LANE (2026-11-29): the special-function family of ops.Session (autograd/special_api.mojo):
# lgamma, digamma, randn_like and the NB / ZINB / Poisson log-likelihoods, forward and backward, and a Program.fit
# whose reparameterised sample draws new noise each step.
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lane opens its sessions with no `device=`, so
# the same lane runs the host column and the device column and their digests are compared with the reference.
# Session and Program have no digest: the lane hashes the selected outputs, gradients and state directly.
#
# One lane, one part per operation, so a fault in one op names it. The fixture is the smallest that reaches each
# op's edges: a zero count and a count of 150 (the zero and positive branches of the zero-inflated likelihood, the
# lgamma shift and the Stirling side), a theta of 0.05 (lgamma and digamma deep in the shift), a per-gene theta
# broadcast with expand (its fold), two counters of the draw, three steps of Program.fit. Well under a second.
#
# Loaded by tools/identity_break.py `_load_lane_fragments` in the harness namespace: np, _h, _fit, _hw, _same_bytes,
# _batch_decl and `lane` are the harness's; helpers here are prefixed `_spf_`. Reference OWED (recorded once, at the
# release's one verification). Sabotage arms (tools/identity_lanes/coverage_sabotage.tsv, the scvi-1 group:
# autograd/special_sabotage.mojo DIGAMMA, ZINB_ZERO, RANDN_STREAM, each on one side) move this lane's parts on that
# side and leave the other side's cell.


def _spf_counts():
    x = np.array([[0.0, 1.0, 4.0, 150.0], [0.0, 9.0, 2.0, 0.0], [3.0, 0.0, 20.0, 7.0]], np.float32)
    mu = _hw((3, 4), "spf:mu", 0.1, 40.0)
    theta = _hw((3, 4), "spf:theta", 0.05, 6.0)
    logits = _hw((3, 4), "spf:pi", -3.0, 2.0)
    return x, mu, theta, logits


@lane("ops-special-count")
def _(ml, X, yc, yr, Xh=None):
    """ops.Session lgamma, digamma, randn_like, nb_log_prob, zinb_log_prob and poisson_log_prob on a (3, 4) block
    of counts with zeros and a count of 150. Parts: each op's forward, the gradients of mu, theta, pi and of the
    lgamma / digamma inputs through a weighted sum, a per-gene theta's gradient through expand, the draw at two
    counters, and the loss curve and trained weights of a three-step Program.fit over a reparameterised sample."""
    x0, mu0, th0, pi0 = _spf_counts()
    w0 = _hw((3, 4), "spf:w", -1.0, 1.0)
    parts = {}
    with ml.ops.Session(record=True, numeric_mode="identical") as s:
        x = s.tensor(x0)
        mu = s.tensor(mu0, requires_grad=True)
        th = s.tensor(th0, requires_grad=True)
        pi = s.tensor(pi0, requires_grad=True)
        outs = {
            "nb": s.nb_log_prob(x, mu, th),
            "zinb": s.zinb_log_prob(x, mu, th, pi),
            "poisson": s.poisson_log_prob(x, mu),
            "lgamma": s.lgamma(th),
            "digamma": s.digamma(mu),
        }
        for name, o in outs.items():  # driver-loop: over the five ops' outputs
            parts[name] = _h(np.asarray(s.numpy(o)))
        wt = s.tensor(w0)
        loss = None
        for o in outs.values():  # driver-loop: over the five ops' outputs
            t = s.sum(s.mul(o, wt))
            loss = t if loss is None else s.add(loss, t)
        s.backward(loss)
        parts["grad"] = _h(*[np.asarray(s.grad(t)) for t in (mu, th, pi)])  # glue: one array per input
    with ml.ops.Session(record=True, numeric_mode="identical") as s:
        x = s.tensor(x0)
        mu = s.tensor(mu0)
        row = s.tensor(th0[:1], requires_grad=True)
        s.backward(s.sum(s.nb_log_prob(x, mu, s.expand(row, (3, 4)))))
        parts["expand"] = _h(np.asarray(s.grad(row)))
    with ml.ops.Session(numeric_mode="identical") as s:
        z = s.tensor(np.zeros((5, 7), np.float32))
        parts["randn"] = _h(np.asarray(s.numpy(s.randn_like(z, seed=17, counter=0))),
                            np.asarray(s.numpy(s.randn_like(z, seed=17, counter=3))))
    counts = np.asarray(np.round(_hw((8, 4), "spf:counts", 0.0, 6.0)), np.float32)
    with ml.ops.Session(numeric_mode="identical") as s:
        w = s.tensor(np.zeros((1, 4), np.float32))
        lth = s.tensor(np.zeros((1, 4), np.float32))
        xin = s.tensor(np.zeros((4, 4), np.float32))
        eps = s.randn_like(xin, seed=5, counter=0)
        log_mu = s.add(s.expand(w, (4, 4)), s.scale(eps, 0.25))
        theta = s.exp(s.expand(lth, (4, 4)))
        nll = s.scale(s.sum(s.nb_log_prob(xin, s.exp(log_mu), theta)), -1.0)
        prog = s.capture(inputs=[xin], outputs=[nll])
        opt = s.optimizer("adam", lr=0.05)
        fitted = prog.fit(counts, optimizer=opt, parameters=[w, lth], loss="output", epochs=3, batch_size=4,
                          shuffle=False)
        parts["fit"] = _h(np.asarray(fitted.loss_curve_, np.float32), np.asarray(s.numpy(w)),
                          np.asarray(s.numpy(lth)))
    return _fit(parts)


_batch_decl("n/a:training-step (the fixture hashes a backward pass or a seeded optimizer update)",
            "ops-special-count")
