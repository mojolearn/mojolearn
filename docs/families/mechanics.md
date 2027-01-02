# Hamiltonian and Lagrangian mechanics (`mojolearn.mechanics`)

q' = dH/dp, p' = -dH/dq from a caller's energy H(t, q, p, args), a saved `mojolearn.ops` program of one value, by symplectic methods with a fixed
step; and the two networks that learn such a system from observations. Code: `src/mechanics/`; schema: `src/core/schema/functions/mechanics.json`;
verify tests: `src/core/schema/verify_lanes.d/mechanics_s6.json`, `mechanics_nets_s6.json` and `mechanics_s6a.json`; native check:
`src/checks/native_tests/mechanics_check.mojo`; the unit `mechanics`; the recipe `recipes/learn_pendulum_energy`.

| public name | what it answers |
|---|---|
| `mechanics.solve_hamiltonian`, `solve_hamiltonian_vjp` | the states at given times, and the gradient in `y0` and `args` |
| `mechanics.HamiltonianNN` | an energy learned from states and their derivatives: `fit`, `predict`, `solve`, `weights`, `losses`; by `hamiltonian_nn_init`, `_fit`, `_fit_vjp`, `_predict`, `_predict_vjp`, `_solve`, `_solve_vjp` |
| `mechanics.LagrangianNN` | a Lagrangian learned from coordinates, velocities and accelerations: `fit`, `predict`, `weights`, `losses`; by `lagrangian_nn_init`, `_fit`, `_fit_vjp`, `_predict`, `_predict_vjp` |

One trajectory, or one state of a batch, is one unit: a device thread, or a turn of a host task. Every body is one for the host and the devices
(`src/cde/column.mojo` `CdeCell`). The networks and, by default, the solve and its gradient are float32;
`solve_hamiltonian(dtype='float64')` runs the same steps over the 64-bit word (`pkpd/width_steps.mojo`), its iteration's two limits in that word's spacings,
and `solve_hamiltonian_vjp(dtype='float64')` takes them backward in the same word: a recording `Session` whose `y0` or `args` is a float64 tensor reads float64
gradients. Of float32 tensors alone a float64 solve has no gradient, and says so.

## What it shares

The order of the flows (`src/core/split_flow.mojo` `split_stage`, `split_leapfrog`) is the samplers' and the orbits' too: HMC, NUTS and MALA
take their leapfrog from it, `astro.propagate_orbits` its leapfrog and its Yoshida step. The derivatives of an energy are the evaluator's reverse sweep and its Hessian products (`src/usermodel/eval.mojo`). A network is a plan of the same
evaluator, so a learned energy and a written one are solved by the same code. AdamW's step and its transpose are `cde`'s, the matrices are inverted by
`src/core/lu_inverse.mojo`, the seeded stream is `src/randstreams/stream.mojo`.

## The methods

| `method` | `order` | the energy | a step |
|---|---|---|---|
| `symplectic_euler` | 1 | T(p) + V(q) | a kick, a drift |
| `leapfrog` | 2, or 4, 6, 8 | T(p) + V(q) | half a kick, a drift, half a kick (Stoermer, Verlet) |
| `ruth3` | 3 | T(p) + V(q) | three drifts and kicks (Ruth 1983) |
| `implicit_midpoint` | 2, or 4, 6, 8 | any | y' = y + h J grad H((y + y') / 2) |

A kick is p - a h dV/dq, a drift q + b h dT/dp. T and V may depend on t and args. Time is two clocks: V is read at the time the drifts have come to, T at
that of the kicks; this is the splitting of the system that has the time as one more coordinate, so the order stands for an energy that depends on time.

Whether an energy is T(p) + V(q) is read from its program's instructions (`src/mechanics/split_plan.mojo`): every value is one of q, of p, a sum of the
two, or a mixture. It is a property of how the program is written; an energy that is not seen to be a sum is refused by the explicit methods, in words
that name `implicit_midpoint`. Each part is then evaluated without the other's instructions. What those would have written is never written: as values it is
read by nothing that an answer depends on, as tangents it is read by the factor of a sum of both parts (H = k (T + V), in k) and has to be 0, so the second
derivatives of V and of T have a scratch each (`src/mechanics/words.mojo` `hp_work`).

A higher order is a composition (Yoshida 1990, Suzuki 1990): from a symmetric method of order 2k, steps of z h, (1 - 2z) h and z h with
z = 1 / (2 - 2^(1/(2k+1))) make one of order 2k + 2. The leapfrog of order 4 is the method of Forest and Ruth (1990). Of a composed leapfrog the kicks
that meet are one.

The midpoint's unknown is z = (g / 2) J grad H(y + z), found by Newton's iteration from the field of the step before. Its matrix is made from 2n Hessian
products, inverted once and kept while the iteration contracts by 4 a turn, else made again. The iteration ends where a turn moves the middle by at most `tol` of its
largest number (two of float32's spacings where it is not given), or by 1.2e-5 where the turns no longer contract, which is where they are rounding; after
`max_iter` turns (30) the trajectory stops. The rule is symplectic for the exact solution of its equation, so the step is to that tolerance and no further, and its
gradient, which is the exact solution's at the middle that was found, as well.

The order conditions, for drifts b_j with kicks a_j behind them, c_j = b_1 + .. + b_j and s_j = a_1 + .. + a_(j-1): `ruth3` has b = (1, -2/3, 2/3) and
a = (-1/24, 3/4, 7/24), so c = (1, 1/3, 1) and s = (0, -1/24, 17/24): sum a = sum b = 1, sum a c = 12/24, sum a c^2 = 8/24 = 1/3, sum b s = 1/2 and
sum b s^2 = (2/3) (289 - 1) / 576 = 1/3. The composition: a symmetric method of order 2k has the error C h^(2k+1) and no even term, so three steps of z, 1 - 2z
and z have 2 z^(2k+1) + (1 - 2z)^(2k+1) of it, which is 0 where 1 - 2z = -2^(1/(2k+1)) z; they are symmetric again, so the next order is even.

Between two times of `t` the steps are equal and at most `step_size` long. A symplectic method keeps its long-time behaviour where all steps are equal.

How far the energy moves along an answer is `integrate.invariant_drift(t, y, hamiltonian, args)`: the energy's program is a quantity as it stands
(docs/families/invariants.md, with what each method keeps). The solve itself computes no energy.

## The gradient of a solve

Every step is an invertible map, and is differentiated as it was taken: the gradient is that of the numbers the solve answers, not of the equation. With
lq, lp the gradients in q and p, a step's parts go back, the last one first:

    a kick of w      lq -= w V''(q) lp,    args -= w d(lp . dV/dq)/dargs
    a drift of w     lp += w T''(p) lq,    args += w d(lq . dT/dp)/dargs
    a midpoint step  (I - (g/2) J H''(m))^T u = g l,   l += H''(m) J^T u,   args += d((J^T u) . grad H(m))/dargs

each one Hessian product, whose answer holds the part in args beside the state's. The last kick of a step and the first one of the next read one q: one
product serves both.

`adjoint` says where the states of that walk come from:

* `discrete` keeps the state before every step (of an implicit method, before every substep). The memory grows with the steps.
* `reversible` keeps none. The steps are undone: a kick and a drift with their signs turned, a midpoint step by one of length -g. In exact arithmetic
  that gives the states that were there. In float32 it does not: an undone state differs from the one that was solved by rounding, and the
  difference grows with time as any difference in the state does, in a chaotic system exponentially. The walk therefore begins again at the answered
  state at each time of `t`; more times make it closer. It is the exact derivative of the steps along a trajectory that is off by that rounding.

A trajectory that stopped (a number no longer finite, or a midpoint equation without a solution near the state) holds NaN from there on, its gradient is
NaN, and a warning counts such trajectories.

## The networks

N(x) = r . s(W_l s(.. s(W_1 x + b_1) ..) + b_l), s `tanh` or `softplus`. Three programs are written as plans (`src/mechanics/network.mojo`):

    E(x; w)               the energy
    S(x, d; w)            = d . grad E
    T(x, d, e, g; w)      = e . grad_x S + g . grad_d S = d . E_xx e + g . grad E

and no derivative of a layer is written anywhere else: what a fit needs are sweeps over these.

**Hamiltonian** (Greydanus, Dzamba and Yosinski 2019). The answer is (E_p, -E_q). A gradient (rq, rp) in it has in the weights and the state the gradient of S
at d = (-rp, rq). `separable=True` learns V(q) + K(p) by two networks, which the explicit methods can solve.

**Lagrangian** (Cranmer and others 2020). L(q, v) = mass |v|^2 / 2 + N(q, v), and the accelerations a solve

    R = L_vv a + L_vq v - L_q = 0

a system of n equations whose matrix is n Hessian products. The first term is a mass that the network corrects: with the default 1
the first matrix is near 1; `mass=0` is the paper's Lagrangian, the network alone. A matrix one of whose pivots is at most n spacings of float32 of its column's largest
number has no inverse in float32: NaN there, and a fit that meets one raises. T is made of N alone: the mass term holds no weight and reaches no gradient. With
L_vv u = r the gradient in the weights and the state is that of -u . R, and u . R = T at d = (0, u), e = (v, a), g = (-u, 0). The learned motion is
`integrate.solve_ivp` over a program that calls `lagrangian_nn_predict`.

**A fit** is AdamW (0.9, 0.999, 1e-8) on the mean square error of each batch, in the order of the states. Its gradient `_fit_vjp` keeps four numbers a weight
and step and walks the steps backward. What passes through a step's gradient g = dl/dw, with u the gradient in it, is the derivative of u . g:

* Hamiltonian: u . g = S_w . u, one Hessian product of S along u, and a gradient of S for what moves through the residual.
* Lagrangian: with a' the change of the accelerations along u, L_vv a' = -R_w u, and L_vv m the residual, u . g = -m . (L_vv a' + R_w u): two Hessian products of T at
  m and a' held, then one gradient of T for what moves a.

## What is not here

A solve with a step chosen by an error is `integrate.solve_ivp`'s: a step that varies with the state destroys the property these methods are for. Second
derivatives of the gradients (`_vjp` of a `_vjp`) are not offered, so no function here is marked twice differentiable: a `_vjp` reads H'' (a fit's the
third derivatives of the network, by T), and its own gradient needs one derivative more; the evaluator of a saved program has the value, the
gradient and a Hessian product (`src/usermodel/eval.mojo`) and no third sweep.

## Why a module and a unit of their own

Every solver of `integrate` takes the field f(t, y); these take the energy, from which the two flows, the midpoint's matrix and both adjoints are made, and they
are words of one `method`. The networks are energies of the same form and use the same solve, evaluator and sweeps. `cde` keeps its solver and its ready
model together in the same way, and an edit here rebuilds this unit alone.

## References

Ruth 1983, IEEE Trans. Nucl. Sci. 30. Forest and Ruth 1990, Physica D 43. Yoshida 1990, Phys. Lett. A 150. Suzuki 1990, Phys. Lett. A 146. Hairer, Lubich
and Wanner 2006, Geometric Numerical Integration. Greydanus, Dzamba and Yosinski 2019, Hamiltonian Neural Networks. Cranmer and others 2020,
Lagrangian Neural Networks.
