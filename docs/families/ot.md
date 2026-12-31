# Optimal transport (`mojolearn.ot`)

The least cost of moving one distribution to another, the plan that does it, and the gradients of both, with the names of POT (Python
Optimal Transport). Code: `src/ot/`; schema: `src/core/schema/functions/ot.json` and the `ot_*.json` beside it; verify tests:
`src/core/schema/verify_lanes.d/ot_w1291.json` and `ot_w1317.json`; the unit `ot`.

| public name | what it answers |
|---|---|
| `ot.dist` | the cost matrix between two sets of points |
| `ot.emd`, `ot.emd2` | the exact plan; its cost |
| `ot.emd_1d`, `ot.emd2_1d`, `ot.wasserstein_1d` | the same on a line, by sorting; the last one a problem a column |
| `ot.sinkhorn`, `ot.sinkhorn2` | the entropic plan; its cost, one problem or many |
| `ot.sinkhorn_unbalanced`, `ot.sinkhorn_unbalanced2` | the same where the two weights are held loosely |
| `ot.barycenter`, `ot.bregman.barycenter_sinkhorn` | the entropic barycenter of histograms on one support |
| `ot.sliced_wasserstein_distance`, `ot.max_sliced_wasserstein_distance` | the mean, the greatest, of the distances along directions |
| `ot.bregman.empirical_sinkhorn`, `empirical_sinkhorn2`, `empirical_sinkhorn_divergence` | from points: the plan, the cost, the divergence |
| `ot.partial.partial_wasserstein`, `partial_wasserstein2`, `entropic_partial_wasserstein` | a part of the mass moved |
| `ot.lp.free_support_barycenter` | the points of a barycenter of point clouds |
| `ot.gromov.gromov_wasserstein`, `gromov_wasserstein2`, and `entropic_` both | a plan between two spaces known by their own distances; its distortion |
| `ot.da.SinkhornTransport`, `ot.da.EMDTransport` | domain adaptation: `fit`, `fit_transform`, `transform`, `inverse_transform` |
| `ot.plan_vjp` | the gradient of a plan: what M, a and b get for a gradient in the plan |

Every sum is made in float64 words that are the same on the host and on every GPU, in a fixed order; an answer is rounded to float32 once.

## What it stands on

| need | whose it is |
|---|---|
| the distances between points, and their slopes | `spatial.distance.cdist` and its own derivative rule (`src/spatial/rules_distances.mojo`) |
| the arena of a call, the stable sort | the sparse constructors' (`src/formats/sparse_make_run.mojo`) |
| the kernel that runs a step a thread an item, and the host's split of the same items | `src/core/step_run.mojo` |
| float64 arithmetic that is the same word on the host and on every GPU | `src/core/d64_words.mojo` |
| the normal draws of the directions | `src/randstreams/stream.mojo` |

Where it runs: every step runs on the library's one column, the exact method too. Sinkhorn's steps are launches over all the problems of a
call at once; of a pivot of the exact method the prices are parallel and the walk around the cycle is one thread, since each of its steps
is found by the one before. The host reads a few numbers between batches of steps: whether the problems have ended. Arrays lent on the
device are read there and the answers stay; `reg_m` alone, one number or two, is read on the host.

Beside the library's other answers: `optimize.linear_sum_assignment` matches rows to columns one to one and the linear programs of
`optimize.linprog` (which `stats.wasserstein_distance_nd` asks) take any constraints; neither answers a plan of unequal weights in m + n
numbers. `stats.wasserstein_distance` is SciPy's function, one problem at p = 1 from the two distribution functions, in float64.

## Exact plans

`emd` runs the network simplex method. A basis is a spanning tree of the places and a root; a pivot prices every arc, a thread a run of
128 arcs, lets the one of the least reduced cost enter and walks one cycle. The library's linear program solvers would hold (m + n - 1) m n
numbers for the same optimum; the tree holds m + n. Two points decide that the answer is one and the same everywhere:

- **Among equal choices the rule is fixed**: the entering arc is the least by (reduced cost, source, sink); the leaving one is the last to
  empty along the cycle, which keeps the tree strongly feasible (Cunningham 1976), so the method ends on degenerate problems. Where several
  plans are optimal, one of them is the answer, the same one on the CPU and on every GPU.
- **The great cost of the starting arcs is counted, not added**: a dual is k L + x with k whole, so no digit of a cost is lost to L. Duals are
  made anew by a walk to the root in every pivot, so no error gathers.

With `log=True`, `u` and `v` are the duals; `center_dual` makes the two sides' weighted means equal. a and b must have one sum to 1e-5 of
it, which float32 weights have; b is then brought to a's.

On a line, every cost |x - y|^p with p >= 1 is minimized by the plan that keeps the order: the two running sums of weights are merged,
and piece k of the merge is found by itself. A metric that is not such a cost is refused.

`partial_wasserstein` gives the two sides `nb_dummies` idle places that take what is not moved, at no cost, and a cost between idle
places that no plan pays (Chapel, Alaya, Gasso 2020).

## Entropic plans

`sinkhorn` minimizes <P, M> + reg KL(P, a b') over the plans of a and b. Its answer is u K v with K = exp(-M / reg), and the methods find
the same u and v:

| method | what it iterates | when |
|---|---|---|
| `'sinkhorn'` | u = a / (K v), v = b / (K' u) | reg not small beside M |
| `'sinkhorn_log'` | the same on log u, log v | any reg: nothing underflows |
| `'sinkhorn_stabilized'` | the scalings; those above `tau` are taken into K (Schmitzer 2019) | a small reg at the price of a product |
| `'sinkhorn_epsilon_scaling'` | the stabilized one at regularizations falling from `epsilon0` to reg | a small reg, few iterations each |
| `'greenkhorn'` | one row or column a step, the farthest from its weight | few places far off |

A run is looked at in its first iteration and every tenth after it, against `stopThr`: the distance of the plan's column sums from b; for
the unbalanced and partial problems the change of the scalings. Many problems (b of one column a problem) run together and each stops by
itself, so an answer does not depend on what it is batched with. Where a scaling is no longer a number the run goes back one iteration, as
POT's does, and warns.

b is brought to the sum of a where the two agree to 1e-5 of it: float32 weights that sum to 1 are off by some 1e-8, and the iteration
would never come under 1e-9.

`returnCost='linear'` answers <P, M>, `'total'` what the problem minimizes.

The unbalanced problem adds reg_m KL of each marginal in the place of holding it (`reg_m` one number or a pair, infinity holds it): the
scalings get the power reg_m / (reg_m + reg). Where reg_m is large beside reg that power is near 1 and the iteration slow;
`'sinkhorn_translation_invariant'` moves the two sides against each other by the best shift after each iteration (Sejourne, Vialard, Peyre
2022), which leaves the plan and takes that slowness away. `reg_type='kl'` measures P from a b' (or from `c`), `'entropy'` by the sum of P log P - P.

`empirical_sinkhorn_divergence` is W(a, b) - (W(a, a) + W(b, b)) / 2, not below 0: 0 for equal clouds, which the entropic cost is not.

A barycenter of histograms is found by iterative Bregman projections (Benamou et al. 2015); one of clouds by Cuturi and Doucet's fixed
point (2014), an exact plan to each cloud an iteration.

## Gromov-Wasserstein

E(T) = sum of L(C1_ik, C2_jl) T_ij T_kl is made of two matrix products (Peyre, Cuturi, Solomon 2016), for `'square_loss'` and `'kl_loss'`.
`gromov_wasserstein` is a conditional gradient: the exact plan of the gradient, then the exact minimum of the quadratic along the way to it
(`armijo=True`: 0.99 of the way wherever the cost falls enough, else that minimum).
`entropic_gromov_wasserstein` repeats the entropic plan of the gradient until it stands (`solver='PGD'`; `'PPA'` measures from the last plan).
Both find a stationary plan from p q' or from `G0`, not the least of all.

## Domain adaptation

After `fit(Xs=.., Xt=..)`, `transform(Xs)` of the fitted samples answers the mean of the target samples each one's mass goes to. A new sample
moves by `out_of_sample_map`: `'continuous'` (SinkhornTransport's default) weighs the target samples by exp((beta - cost) / reg_e), the
plan's own map continued beyond its points; `'ferradans'` (EMDTransport's) adds the move of the nearest fitted sample. With labels `ys` and
`yt`, a finite `limit_max` makes samples of two different labels cost that multiple of the greatest cost; a target label of -1 is not known.

## Gradients

In a recording `Session` each function carries gradients in its points, values, cost matrix and weights. Three ideas serve all of them.

**The envelope.** A least cost V(M, a, b) moves as if its plan stood still, and with the weights by the duals: dV = <P, dM> + <u, da> +
<v, db>. It serves `emd2`, `partial_wasserstein2`, `gromov_wasserstein2`, and `returnCost='total'` of `sinkhorn2` and `sinkhorn_unbalanced2`.

**The converged plan.** A plan, and its linear cost, is no minimum of the regularized problem in itself, so it is differentiated as the
fixed point it is. With r and c the plan's sums and G what reached the plan, x and y solve

    r_i x_i + sum_j P_ij y_j = sum_j G_ij P_ij,        c_j y_j + sum_i P_ij x_i = sum_i G_ij P_ij

and M gets P (x + y - G) / reg, a gets x, b gets y. That is `ot.plan_vjp`: conjugate gradients on the columns' unknowns, no iteration stored,
and no answer where the solve falls short of eight digits. For an exact plan (reg = 0) the same system says x_i + y_j = G_ij on the arcs that
carry mass. For an unbalanced one the diagonals grow by 1 + reg / reg_m. It serves the plans of `sinkhorn`, `sinkhorn_unbalanced`, `emd`,
`partial_wasserstein` and `gromov_wasserstein`, and with them `returnCost='linear'`.

**The iteration written out.** `grad='autodiff'` of the Sinkhorn functions records the iterations, at most 100, in the logarithms' domain:
the gradient of the steps taken. `entropic_partial_wasserstein` and the barycenters of histograms are always differentiated so. The backward
is refused where 100 steps do not arrive at the answer: raise reg.

**An iteration that did not end has no gradient.** The first two ideas hold at the end of an iteration alone. So the backward is refused in
words where the plan's sums are not the weights to 0.002 of the greatest, where a relaxed run still moved, where a Gromov-Wasserstein plan
is not stationary, and where an exact one is a mixture of two plans (its arcs close a cycle), which the weights alone do not move. A plan
u K v is the exact answer for the sums it has, so within that bound the gradient is the one at weights that near.

| function | what serves it |
|---|---|
| `dist` | the metric's formula; at 0 distance the middle of the two sides, 0 |
| `emd2`, `partial_wasserstein2`, `gromov_wasserstein2`, `'total'` costs | the envelope |
| `sinkhorn`, `sinkhorn_unbalanced`, `'linear'` costs | the converged plan (`grad='autodiff'`: the iteration) |
| `emd`, `partial_wasserstein`, `gromov_wasserstein` | the converged plan, in the weights |
| `emd_1d`, `emd2_1d`, `wasserstein_1d`, the sliced distances | the formula of the merged pieces |
| the empirical functions, the divergence | `dist`'s formula and the function of a cost they are made of |
| `entropic_partial_wasserstein`, `barycenter`, `barycenter_sinkhorn` | the iteration written out |
| `free_support_barycenter` | the point the iteration stands at, with `emd`'s rule for its plans |
| `entropic_gromov_wasserstein`, and its cost | the converged plan inside the adjoint of the two products, 48 steps, refused where they do not settle |
| `entropic_gromov_wasserstein2` of `solver='PPA'` | the envelope: its plan is a stationary one of the cost without the entropy |
| `SinkhornTransport`, `EMDTransport` | the cost and `sinkhorn`'s rule in the fit, and `fit_transform`'s moved samples; the two maps by their formulas |

**What is not moved by what.** An exact plan stands still while the cost moves, between two jumps: its gradient in M is refused by name, and the
cost's (`emd2`) is what to train on. The weights of a balanced problem move only along changes that keep their sum, so their gradient is
given with the mean 0. The clouds of `free_support_barycenter` move its points; the start `X_init` does not.

**A point cloud learned.** The divergence of a parameter `x` from data, its backward and an optimizer's step:

```python
with ops.Session(record=True) as s:
    x, y = s.tensor(points, requires_grad=True), s.tensor(data)
    descent = s.optimizer("sgd", lr=10.0)                  # (a point's gradient has its weight, 1 / n, in it)
    for _ in range(50):
        s.backward(s.ot.bregman.empirical_sinkhorn_divergence(x, y, 0.1))
        s.step(descent, [x])
```

A program that calls an `ot` function can be saved, and `optimize.minimize` takes it as its function.

## Limits, stated plainly

- A plan is dense: one call holds m n numbers. Points are not cut in batches (`isLazy` is refused).
- The metrics are `spatial.distance.cdist`'s names. A Python function as a metric, a loss, a regularizer or a solver is refused.
- A plan on a line is answered dense: `dense=False`, a sparse matrix, is refused. The transports have no `fit_transform`: call `fit`, then
  `transform`.
- The unbalanced functions have `'sinkhorn'`, `'sinkhorn_stabilized'` and `'sinkhorn_translation_invariant'`; the barycenter `'sinkhorn'`,
  `'sinkhorn_log'` and `'sinkhorn_stabilized'`. `'sinkhorn_reg_scaling'` is refused.
- Gradients are refused in words for a metric that counts, for the plan of `solver='PPA'` (its cost has one), for an infinite `reg_m`, and
  for the logs of a call.
- Every problem of one `sinkhorn` call shares M and a.

References: G. Peyre and M. Cuturi, Computational Optimal Transport (2019); M. Cuturi, Sinkhorn distances (2013); B. Schmitzer, Stabilized
sparse scaling algorithms (2019); J. Altschuler, J. Weed and P. Rigollet, Near-linear time approximation algorithms (2017); L. Chizat et
al., Scaling algorithms for unbalanced transport problems (2018); J.-D. Benamou et al., Iterative Bregman projections (2015); M. Cuturi and
A. Doucet, Fast computation of Wasserstein barycenters (2014); G. Peyre, M. Cuturi and J. Solomon, Gromov-Wasserstein averaging (2016);
T. Vayer et al., Optimal transport for structured data (2019); L. Chapel, M. Alaya and G. Gasso, Partial optimal transport (2020); J. Feydy et
al., Interpolating between optimal transport and MMD using Sinkhorn divergences (2019); W. H. Cunningham, A network simplex method (1976).
