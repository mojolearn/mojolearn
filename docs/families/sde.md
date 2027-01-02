# Stochastic differential equations (`mojolearn.sde`)

dy = f(t, y, args) dt + g(t, y, args) dW in Ito's sense, or o dW in Stratonovich's, over a caller's drift f and diffusion g, each a
saved `mojolearn.ops` program. Code: `src/sde/`; schema: `src/core/schema/functions/sde.json`; verify tests:
`src/core/schema/verify_lanes.d/sde_w1189.json`; native check: `src/checks/native_tests/sde_check.mojo`; the unit `sde`.

| public name | what it answers |
|---|---|
| `sde.sdeint` | the paths at the times `ts` |
| `sde.sdeint_vjp` | the gradient in `y0` and `args` of a number whose gradient in the paths is given: what a recorded `sdeint` runs backward |
| `sde.brownian_interval` | the Brownian path itself: increments and integrals over any intervals |

One path is one unit: a device thread, or a turn of a host task. The step, the path and the adjoint are one body on every column.

## What it shares with the ordinary equations

`src/optimize/stepper_call.mojo` (the host side: the caller's function admitted, tolerances, times, the answer's states) and
`src/optimize/stepper_field.mojo` (the kernel side: t, y and args into a program's inputs, one evaluation, an event's crossing) are read
by `integrate`'s solvers and by these. A solver of delay or algebraic equations gives its further arguments behind y in the same
form. The step, its error control and what lies between two steps are each solver's own: an ordinary step has an interpolant, and
between two steps of a stochastic equation there is only more of the path.

## The Brownian path

A path is a function of the seed, its number, the interval [t0, t1] and the time. [t0, t1] is cut into 2^24 ticks and a time is its
nearest tick. An interval of length h has the increment W and the space-time area H = (1/h) int (W_s - (s/h) W) ds, independent of
W, H ~ N(0, h/12). Its halves, with Z ~ N(0, h/16) and N ~ N(0, h/12):

    left   W/2 + (3H/2 + Z),  H/4 - Z/2 + N/2
    right  W/2 - (3H/2 + Z),  H/4 - Z/2 - N/2

Derivation at h = 1, B the bridge and X = B(1/2): Var X = 1/4; Cov(X, int B) = int_0^(1/2) s/2 ds + int_(1/2)^1 (1-s)/2 ds = 1/8;
Var int B = 1/12. So X = (3/2) H + Z with Var Z = 1/4 - (9/4)/12 = 1/16. The halves' own areas H1, H2 are independent of X, each of
variance 1/24, and int B = (H1 + H2)/2 + X/2, so H1 + H2 = 2H - X, while H1 - H2 ~ N(0, 1/12).

Every interval of the tree reads its own block of the path's stream, so the answer does not depend on what was asked before. An
interval between two ticks is the sum of its largest dyadic pieces from left to right, W = Wa + Wb, U = Ua + hb Wa + Ub, with
U = int (W_s - W_start) ds = h (W/2 + H).

With `dtype='float64'` the same bodies run over a binary64 word. The interval has 2^48 ticks, and a normal is the quantile of a uniform of 52
bits made of the same two words of the stream (`src/randstreams/stream_d64.mojo`), so a seed's float64 path is another one than its float32
path, of the same law. A step that does not end on a time of `ts` ends on a 2^24th of the interval, so it asks the path for no more pieces
than a float32 step. `sdeint_vjp` takes `dtype` too: the same steps backward over that word, on the same float64 path, a kept tick held in
two 32-bit ints.

## The methods

`src/sde/tableaus.mojo` holds each method as a table that one step body runs.

| method | calculus and noise | strong order |
|---|---|---|
| `euler` | Ito, all | 1/2; 1 for additive noise |
| `milstein` | both, all | 1; general noise: below |
| `srk` | Ito; diagonal, scalar (SRI1W1), additive (SRA1) | 1.5 |
| `midpoint`, `heun`, `euler_heun` | Stratonovich, all | 1; 1/2 for general noise |

References: P. Kloeden and E. Platen, Numerical Solution of Stochastic Differential Equations (1992); A. Roessler, Runge-Kutta
methods for the strong approximation of solutions of stochastic differential equations, SIAM J. Numer. Anal. 48 (2010) 922.

The order conditions of SRI1W1, worked with e the vector of ones: alpha e = 1; the four weights' sums 1, 0, 0, 0; beta2 B1 e = 1;
beta4 (B1 e)^2 = 2; beta4 B1 B1 e = 1; alpha B0 e = 1; alpha A0 e = 1/2; alpha (B0 e)^2 = 3/2; beta3 A1 e = -1; beta1 A1 e = 1; the
others 0. For g = b y without a drift the step is y (1 + b W + b^2 I11 + b^3 I111), the Ito-Taylor step.

GENERAL NOISE. Milstein's term needs int W_j dW_k over the step, which the increments do not give. The step is cut into `levy_steps`
pieces of the same path and the integral is the sum of (S_j + dW_j/2) dW_k. Its mean square error is of the order h^2 / levy_steps: at a
fixed count the strong order is 1/2 with a smaller constant, and order 1 needs a count that grows like 1/h.

## Adaptive steps

A step is made whole and in two halves on one path; the halves' end is kept and the difference judges it. A refused step asks the
same path again, so refusing adds no bias. J. Gaines and T. Lyons (SIAM J. Appl. Math. 57 (1997) 1455) show that a method of strong
order 1/2 whose steps are chosen along the path can converge to another equation's solution: those pairs are refused.

## The gradient

The discrete adjoint of the steps taken, their lengths held. With lambda the gradient in the step's end: each stage's values get
their weight in the end times lambda; the stages run last to first, each by the reverse sweep of its program, whose gradient in the
state goes to the start and, by the stage's own coefficients, to the earlier stages, and whose gradient in args is added up. For
Milstein's term phi = <C, Dg(y)[u]>: the gradient in u is Dg^T C, the reverse sweep, and that in (y, args) is the derivative of this
sweep along u (`um_backward_tangent`). The noise is asked again of the path, never stored.

MEMORY. By default every state of the solve is kept: 4 d bytes and a 4-byte tick for each step of each path (twice that
where a step was halved), so 1,000 steps of 10,000 paths of 10 components hold 440 MB, and in float64 twice that. A float64 solve without a gradient keeps no state and is an
instance of its own, which asks for none (`sd_solve`'s KEEPS). On a device the paths run in ranges whose
workspace fits; the host holds one path's states a worker. With `checkpoint_every=k` the tick of every step is kept and the state
of every k-th; the states between are made again by the solver's own step on the same path, word for word, so the gradients are
the same for every k (`sde/solve_body.mojo` THE KEPT STATES). A path of R states then holds about R / k + k of them, fewest near
the square root of R, for fewer than R more steps.

By hand, two Euler steps of dy = a y dt + b y dW: y2 = y0 A B, A = 1 + a h + b W1, B = 1 + a h + b W2; d/dy0 = A B,
d/da = y0 h (A + B), d/db = y0 (W1 B + W2 A).

`ts` has no gradient: the path is a function of its ends. A solve with a path that is not finite is refused in words.

## Jumps

`sdeint(jump_rate=, jump_effect=)`: dy = f dt + g dW + sum_j c_j(t, y-) dN_j, N_j counting at the rate lambda_j(t, y). Code:
`src/sde/jump_body.mojo`, `jump_run.mojo`; a call without jumps enters neither. Each channel has a unit Poisson process of its own and a
clock that runs at its rate; the path goes by the solver's own step to the tick in which the first clock runs out, on the same Brownian
path, and jumps there: the jump-adapted scheme of E. Platen (Liet. Mat. Rink. 22 (1982) 124), with the times found by the random time change of
D. Anderson, J. Chem. Phys. 127 (2007) 214107. The rate is read at a step's start and after a jump and held between: exact for a constant rate but for the tick,
and for a rate that changes at the jumps alone; else the law of the times is off by the order of dt. Fixed steps alone. No gradient: a path
is not continuous in a rate. With `dtype='float64'` the tick is 2^-48 of the interval and a clock's number is -log u of the stream's uniform of 52
bits.

## Reaction networks (`mojolearn.kinetics`)

| public name | what it answers |
|---|---|
| `kinetics.network_structure` | the stoichiometry, its conservation laws, rank and deficiency, the reversible pairs, the Jacobian's pattern |
| `kinetics.network_program` | the rate equations, the propensities or the Langevin noise as a program |
| `kinetics.simulate_network` | the jump process, by `direct`, `next_reaction` or `tau_leaping`, with the score |
| `kinetics.ReactionNetwork` | the object whose methods are these three |

THE MODULE has the name that is looked for: a network's rate equations are no stochastic equation. Its code stays in this unit, whose streams,
saved programs and launches the jump process uses. Code: `src/sde/network*.mojo`, the table `mojolearn.kinetics.functions.v1`; schema:
`functions/kinetics.json`; verify tests: `verify_lanes.d/networks_s17.json`.

THE STRUCTURE is worked out in whole numbers on the host: (N | I) is brought to echelon form by rows p row - q pivot row, each divided by its
common divisor, and the rows whose left half is 0 are the laws. They are the `weights` of `integrate.invariant_drift`, and `integrate.system_conserved` asks
this function for those of an equation system (docs/families/invariants.md). A number past 2^31 is refused. The deficiency is complexes - linkage classes -
rank (M. Feinberg, Chem. Eng. Sci. 42 (1987) 2229).

THE COUNTS are int32, so a conserved sum is conserved to the last one. Mass action is k x (x - 1) .. in the jump process and k x x .. in the
rate equations, so the constants are the same where an amount is a count; the two differ by what is lost when x is large.

THE METHODS: D. Gillespie, J. Phys. Chem. 81 (1977) 2340; M. Gibson and J. Bruck, J. Phys. Chem. A 104 (2000) 1876, as D. Anderson, J. Chem.
Phys. 127 (2007) 214107, states it; Y. Cao, D. Gillespie and L. Petzold, J. Chem. Phys. 124 (2006) 044109, with their n_c = 10, ten waiting
times and a hundred single reactions. `next_reaction` looks for the first clock by a pass over the reactions, not in a heap: a path is one
device thread, and both exact methods make again only the propensities that read what changed. More times in `ts` between the same ends
answer the same path but for rounding, since what is left of a waiting time goes on behind a time.

A REJECTED LEAP (one that would leave a count below 0) is thrown away whole; as the publication says, the length before the critical reactions
is halved and the step begun again, with new Poisson numbers and a new time for the critical reactions, and below ten waiting times single
reactions are taken; for a `tau` of the caller's that happens after 32 halvings. `max_steps` bounds the reactions, or the leaps and single
reactions, of a path: one that needs more is NaN from the next time on, is counted in a warning, and is never cut short in silence.

THE LAUNCHES. A path is a thread, and all paths go in one launch of 512 turns each, repeated until the last has ended; one that has ended returns
at once. Between two launches two ints a path come home.

THE SCORE. With a_r(x, c) the propensities, the log likelihood of a path is sum over the firings of log a_mu less the integral of sum_r a_r, so
its derivative is sum (da_mu / dc) / a_mu - integral sum_r da_r / dc, and d E[f] / dc = E[f times it]. `log_ratio` is 0 with that
derivative, so `mean(f(ys) exp(log_ratio))` has the estimator as its gradient. It is unbiased in a rate above 0 (at 0 the law of
the paths with a larger rate is not continuous in that of the paths drawn, and the firings it would add are not seen); its variance is large by nature
and grows with the number of firings: for n independent decays the score alone has the variance n (1 - e^(-k t)) / k^2. A path itself has no derivative in c, and a backward through `ys` is refused. Leaps have no score: their lengths depend on c.

## The financial models

`mcrisk.simulate_gbm`, `simulate_ou` and `simulate_heston` keep their kernels, which draw one normal a step (Heston's two) from streams
of their own (purpose 1 of the stream; the Brownian tree here is purpose 5, a network's reactions 11, its leaps 12, sdeint's jumps 13). So for one `random_state` the two families answer DIFFERENT
paths by construction, of the same law. For the same normals they are the same schemes: the native check runs `sde_path_unit`'s whole
path of four steps and the general step on that path's own normals, for the three models by `euler` and for geometric Brownian
motion by `milstein`, and holds them to a few roundings, not to the same bits (the products are grouped otherwise). Heston's
`milstein` in `mcrisk` corrects each component by itself; the general `milstein` has the terms between the price and the variance
too, so those two are different schemes and are not compared.
