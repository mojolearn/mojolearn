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

`src/dae/` holds the rest: the system's evaluation (`system.mojo`), what the steps ask of it (`stepper.mojo`), the consistent start
(`start_body.mojo`) and the backward pass (`pull_body.mojo`).

## The steps

J = dF/dy, M = dF/dy', both the programs' exact derivatives.

BDF of order k with c = h / alpha_k: y = y_pred + d, y' = (psi + d) / c. Newton: (M + c J) dd = -c F.

Radau IIA, three stages: Y_s = y + Z_s, slopes K = A^-1 Z / h, F(t_s, Y_s, K_s) = 0. With A^-1 = T L T^-1 and W = T^-1 Z:
(mu M + h J) dW = -h T^-1 F for the real eigenvalue mu and the complex pair. The error is
(mu_0 M + h J)^-1 M (h y'_0 + e . Z): Hairer and Wanner's for a mass matrix with M y'_0 for f(t_0, y_0), y'_0 the last stage's slope of the
step before.

Both methods are stiffly accurate: the algebraic equations hold at every step's end to the Newton tolerance. In float32 an equation
that joins a large and a small component is known to the large one's rounding only, so a Newton iteration whose correction stops
shrinking under a tenth of the error tolerance ends there. The ordinary solvers do not have this rule.

## The consistent start

Q is the orthogonal projector onto the null space of M. The correction is one vector x: y = y0 + Q x, y' = y'0 + (I - Q) x, so only the
algebraic part of the state and the slopes of the rest move. dF/dx = J Q + M (I - Q) = M + (J - M) Q, nonsingular exactly where the
index is 1 (Griepentrog and Maerz 1986). Newton's iteration has fresh matrices and is damped by the natural monotonicity test
(Deuflhard 2004). The matrix is scaled by rows and columns; singular, or with a condition number above 2^22, the start is refused.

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
consistent pair, B = M + (J - M) Q, B^T nu = Q yb + (I - Q) sb; the gradients are yb - J^T nu, sb - M^T nu, -(dF/dargs)^T nu. Q is held, which is exact
where M's null space does not turn with the state, as in every semi-explicit system.

BY HAND. y1' = k y1, 0 = y1 - y2, one step h = 1, the number y2(1). BDF: y1(1) = y1(0) R(z), R = 1 + z + z^2 / (1.185 - z), so the
gradients are R(k) and y1(0) R'(k). At k = -1 with b = 1 / 2.185: mu = (b, 1); the gradient in D' is (1 - b, 0) and (1 - 2 b, 0); y'(0) = k y1(0)
turns them into 1 - b - (1 - 2 b) = b = R(-1), and args get b^2 + 1 - 2 b = (1 - b)^2 = 0.2941 = R'(-1).

MEMORY: a step's row, 4 (2 n + 5) bytes for BDF and 4 (5 n + 5) for Radau, in blocks of 512 rows a state.

## References

K. Brenan, S. Campbell and L. Petzold, Numerical Solution of Initial-Value Problems in Differential-Algebraic Equations (1996); E. Hairer
and G. Wanner, Solving Ordinary Differential Equations II (1996), IV.8 and VI.1; E. Griepentrog and R. Maerz,
Differential-Algebraic Equations and Their Numerical Treatment (1986); P. Deuflhard, Newton Methods for Nonlinear Problems (2004); L. Shampine
and M. Reichelt, The MATLAB ODE Suite, SIAM J. Sci. Comput. 18 (1997) 1 (the formulas of BDF).
