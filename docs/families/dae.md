# Differential-algebraic equations (`mojolearn.dae`)

F(t, y, y') = 0 with dF/dy' singular, or M(t, y) y' = f(t, y) with M singular, of index 1, over saved `mojolearn.ops` programs. Code:
`src/dae/`; schema: `src/core/schema/functions/dae.json`; verify tests: `src/core/schema/verify_lanes.d/dae_w1202.json`; the unit `dae`.

| public name | what it answers |
|---|---|
| `dae.solve_dae` | the solution, in `solve_ivp`'s result |
| `dae.solve_dae_vjp` | the gradient in `y0`, `yp0` and `args` of a number whose gradient in y is given: what a recorded `solve_dae` runs backward |
| `dae.consistent_initial_conditions` | the pair (y, y') at t0 that a solve begins from |
| `dae.consistent_initial_conditions_vjp` | the gradient through it |

One state is one unit: a device thread, or a turn of a host task. Every body is one on every column.

## What it shares with the ordinary equations

| part | home | how the equations enter |
|---|---|---|
| a step of BDF or of Radau IIA: predictor, Newton iteration, error, step size, order | `src/pkpd/ode_bodies.mojo` `bdf_step_of`, `radau_step_of` | the compile-time parameter `ImplicitSystem`; an ordinary equation is `OdeSystem`, F = y' - f |
| the loop over the steps: events, `t_eval`, the record, launches | `src/optimize/ivp_body.mojo` `stepper_problem` | `IvpStepper`; solve_ivp's is `ProgramStepper` |
| its runners | `src/optimize/device_ivp.mojo`, `host/host_ivp.mojo` | the same parameter |
| the run and scipy's answer, dense output, what stays on a device | `src/optimize/stepper_answer.mojo` | the caller's operation table |
| programs, times, tolerances, events' attributes | `src/optimize/stepper_call.mojo`, `stepper_field.mojo` | y' and args behind t and y |

RESETS (`reset`, `event_times`, lane S5a; `reset_steps`, lane S14a; written, not compiled, not run). The loop is the ordinary equations'
(`src/optimize/hybrid_body.mojo`, the parameter RESETS of the same runners). `DaeStepper.settle` makes the state a reset left a consistent pair at the
event's time by the start's own Newton iteration (`start_body.mojo` `dae_settled`): the differential components stay, the slope of the last step's
end is the guess; `anew` begins the method on that pair. With `reset_steps` the state at the end of every step goes the same way through the last row and
`settle`, and the method goes on with its history (`hybrid_body.mojo` AT EVERY STEP). No pair found ends the state with status -1. A program that calls the library, and a
gradient, are refused with resets. Verify tests: `hybrid_s5a.json`.

`src/dae/` holds the rest: the system's evaluation (`system.mojo`), what the steps ask of it (`stepper.mojo`), the consistent start
(`start_body.mojo`) and the backward pass (`pull_body.mojo`).

## A program that calls functions of the library

`solve_dae` and `consistent_initial_conditions` take programs with `Session.function` nodes (audit w1253a, 2026-12-31; written, not
compiled, not run): each program is replayed between the runs of a step, as the ordinary equations' are
(`src/optimize/asked_step_cells.mojo`), and the start is found in rounds of its own, each from the beginning
(`dae_start_asked_unit`). J and M of the implicit form are one pull an equation; with a mass matrix J is a pull an equation of f,
and d(mass y') / dy one of the mass matrix's program with y' as the cotangent. A step asks an evaluation an iteration (Radau
three) and one more for each matrix it makes. The two gradients take such a program too (lane w1265;
written, not compiled, not run): each reverse sweep below is one pull of a replay, the backward pass in rounds as the steps are, and the
implicit form's second derivative at the start a difference of two pulls. A function without a derivative rule is refused where the first matrix is asked, by name.

## The steps

J = dF/dy, M = dF/dy', both the programs' exact derivatives.

BDF of order k with c = h / alpha_k: y = y_pred + d, y' = (psi + d) / c. Newton: (M + c J) dd = -c F.

Radau IIA, three stages: Y_s = y + Z_s, slopes K = A^-1 Z / h, F(t_s, Y_s, K_s) = 0. With A^-1 = T L T^-1 and W = T^-1 Z:
(mu M + h J) dW = -h T^-1 F for the real eigenvalue mu and the complex pair. The error is
(mu_0 M + h J)^-1 M (h y'_0 + e . Z): Hairer and Wanner's for a mass matrix with M y'_0 for f(t_0, y_0), y'_0 the last stage's slope of the
step before. The factor M takes the algebraic equations out of the right-hand side, so an algebraic component's estimate is what the
differential ones' errors make of it. BDF's estimate, a constant times d, is not filtered and covers the algebraic components, as
IDA's does unless told otherwise.

BY HAND. y1' = -y1 + y2, 0 = y1 - 2 y2 from (1, 1/2), h = 1. BDF: D_1 = (-1/2, -1/4), y_pred = (1/2, 1/4), c = 1 / 1.185, psi / c = D_1; the
second equation gives d2 = d1 / 2 and the first 1.185 d1 - 1/2 + (1/2 + d1) - (1/4 + d1 / 2) = 0: d1 = 0.25 / 1.685, y1 = 0.648368,
which is R(-1/2). The Newton matrix M + c J = [[1 + c, -c], [-c, 2 c]] gives that d in one correction. Radau: 0.8125 / 1.3395833 = 0.606532
(e^(-1/2) = 0.606531).

Both methods are stiffly accurate: the algebraic equations hold at every step's end to the Newton tolerance. In float32 an equation
that joins a large and a small component is known to the large one's rounding only, so a Newton iteration whose correction stops
shrinking under a tenth of the error tolerance ends there. The ordinary solvers do not have this rule.

`dtype='float64'` runs the start, the steps, the events and the resets in float64 by the same bodies over the 64-bit word, with y0, yp0, args, the
mass matrix and the programs' numbers in it. The two `_vjp` functions take it too: the kept steps, the transposed solves, the reverse sweeps and the
answers are then float64 (`identity.w1467.dae-float64-gradient-step`). A recording Session's backward through a float64 call is refused in words, as
are programs that call functions of the library.

## The consistent start

Q is the orthogonal projector onto the null space of M. The correction is one vector x: y = y0 + Q x, y' = y'0 + (I - Q) x, so only the
algebraic part of the state and the slopes of the rest move. dF/dx = J Q + M (I - Q) = M + (J - M) Q, nonsingular exactly where the
index is 1 (Griepentrog and Maerz 1986). Newton's iteration has fresh matrices and is damped by the natural monotonicity test
(Deuflhard 2004). Q is taken once, at the pair given, so the answer is a function of that pair also where M's null space turns with
the state. The matrix is scaled by rows and columns; singular, or with a condition number above 2^22 (in float64 2^51), the start is refused.

## The gradient

The implicit function rule: where G(z, p) = 0 gives z, dz = -(dG/dz)^-1 (dG/dp) dp, so a gradient zb in z gives (dG/dz)^T mu = zb and
the gradient -(dG/dp)^T mu in p. J^T mu, M^T mu and (dF/dargs)^T mu are one reverse sweep of the program.

RADAU. z = Z (3 n numbers), p = the start y and args. Zb is w_s(x) yb for an answered time at the fraction x of the step, w_s the
interpolant's weights, and the end's gradient on Z_3. (h dG/dZ)^T has the blocks [j, s] = a_sj M_s^T + (j = s) h J_s^T, a = A^-1. The
start's gradient is the end's and the answered times' less the sum of J_s^T mu_s.

BDF. Between steps the state is the backward differences D_0 .. D_k. A step of length h after one of length h_0 takes
D' = (R U)^T D for the factor h / h_0, then d from F(t, sum D' + d, (sum gamma_l D'_l + alpha_k d) / h) = 0, then
D_(k+1) = d and D_i = D'_i + D_(i+1) downward. With E the gradients in the new rows: db = sum of E; (M + c J)^T mu = c db; the
gradient in D'_l is E_0 + .. + E_l - J^T mu - (gamma_l / h) M^T mu; that in D is R U times it. A change of order changes how many rows
the next step reads and nothing else. The first step has D_0 = y0 and D_1 = h y'0. A time inside a step enters by Newton's weights.

Lengths and orders are held as the forward pass took them. The start is then taken back: with (yb, sb) the gradient in the
consistent pair, B = M + (J - M) Q, B^T nu = Q yb + (I - Q) sb; with Q held the gradients are y1 = yb - J^T nu, s1 = sb - M^T nu, -(dF/dargs)^T nu. That is all of it
where M is a matrix of numbers.

Else Q = Q(y0, s0, args) moves. For a rank that holds, dQ = -(M+ dM Q) - (M+ dM Q)^T. The pair moves by (dQ x, -dQ x) besides, x = (y - y0) + (s - s0),
which adds (y1 - s1) . dQ x. Q y1 = 0 and (I - Q) s1 = 0 by the equation of nu, Q x = y - y0 and (I - Q) x = s - s0, so that is
-p^T dM (y - y0) + q^T dM s1 with M^T p = y1 and M^T q = s - s0, solved through B0^T p = y1 and B0^T q = s - s0, B0 the matrix B at what was given:
the gradient of -p^T M(y0, s0, args) (y - y0) + q^T M(y0, s0, args) s1 with the four vectors held. For a mass program it is a reverse sweep;
for F(t, y, y'), whose M is dF/dy', a reverse sweep differentiated along the vector on the right. It is 0 where the null space
does not turn, as in every semi-explicit system. Where the rank of M changes at the very point given, the pair jumps there and the
gradient is that of the side taken.

BY HAND. y1' + a y2 y2' = 1, 0 = y2 - 2, from (y1, b), y'0 = 0. The null space at the start is (-a b, 1), so y1 becomes y1 - a b (2 - b) and
y' = (1, a b) / (1 + 2 a^2 b). For the number y1 + 49 y2' at b = 3, a = 1: 4 + 49 / 49 = 5 in b, 1 in y1, 3 - 15 = -12 in a. With Q held: 3 in b, -18
in a; the rest is p = (1, 0), q = (1/7, 0), y - y0 = (3, -1), s1 = (-21, 7): d/dy2 = 1 + 1 = 2 and d/da = 3 (1 + 1) = 6.

BY HAND. y1' = k y1, 0 = y1 - y2, one step h = 1, the number y2(1). BDF: y1(1) = y1(0) R(z), R = 1 + z + z^2 / (1.185 - z), so the
gradients are R(k) and y1(0) R'(k). At k = -1 with b = 1 / 2.185: mu = (b, 1); the gradient in D' is (1 - b, 0) and (1 - 2 b, 0); y'(0) = k y1(0)
turns them into 1 - b - (1 - 2 b) = b = R(-1), and args get b^2 + 1 - 2 b = (1 - b)^2 = 0.2941 = R'(-1).

MEMORY: a step's row, 4 (2 n + 5) bytes for BDF and 4 (5 n + 5) for Radau, in blocks of 512 rows a state.

## References

K. Brenan, S. Campbell and L. Petzold, Numerical Solution of Initial-Value Problems in Differential-Algebraic Equations (1996); E. Hairer
and G. Wanner, Solving Ordinary Differential Equations II (1996), IV.8 and VI.1; E. Griepentrog and R. Maerz,
Differential-Algebraic Equations and Their Numerical Treatment (1986); P. Deuflhard, Newton Methods for Nonlinear Problems (2004); L. Shampine
and M. Reichelt, The MATLAB ODE Suite, SIAM J. Sci. Comput. 18 (1997) 1 (the formulas of BDF).
