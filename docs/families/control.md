# Control (`mojolearn.control`)

Linear systems by their matrices with python-control's names, trajectory optimization over a plant and a cost given as saved `mojolearn.ops`
programs, and linear and nonlinear model predictive control; all differentiable. Code: `src/control/`; schemas:
`src/core/schema/functions/control.json` (the matrices) and `control_trajectory.json` (the programs); verify tests:
`src/core/schema/verify_lanes.d/control_w1296.json`, `control_w1314.json` and `control_s2.json`; the unit `control`.

| public name | what it answers |
|---|---|
| `lqr`, `dlqr` | the regulator's gain K, the Riccati solution S, the closed loop's eigenvalues E |
| `lqe`, `dlqe` | the steady Kalman filter's gain L, the error's covariance P, E |
| `ctrb`, `obsv`, `gram` | controllability, observability, the gramians and their factors |
| `c2d` | a continuous system sampled: `zoh`, `bilinear`, `euler`, `backward_diff`, `gbt`, `foh`, `impulse` |
| `series`, `parallel`, `feedback`, `poles`, `zeros` | two systems as one; a system's poles and zeros |
| `margin` | a loop's gain and phase margins and where they stand |
| `minreal` | the states that inputs reach and outputs see |
| `ilqr`, `ilqr_vjp` | the plan of least cost over a horizon by iLQR, DDP or multiple shooting, and the gradient through it |
| `MPC`: `step`, `simulate` | nonlinear model predictive control (`mpc_step`, `mpc_simulate`, `mpc_simulate_vjp`) |
| `LinearMPC`: `step`, `simulate` | a linear plant with bounds on controls and states (`linear_mpc`, `linear_mpc_simulate`) |

## The regulator and its derivative (`control/linear_fn_entry.mojo`, `control/rules_control.mojo`)

X solves A'X + XA - (XB + N) R^-1 (B'X + N') + Q = 0 (`linalg.solve_continuous_are`), K = R^-1 (B'X + N'). Of a discrete system
A'XA - X - (A'XB + N) W^-1 (B'XA + N') + Q = 0, W = R + B'XB, and K = W^-1 (B'XA + N'). The filter is the regulator of (A', C') with the
weights G QN G' and RN.

Write the equation's left side as F(X; A, B, Q, R, N). Its derivative in X at the solution is H -> M'H + HM, or M'HM - H, with M = A - BK the
closed loop: the terms in dK are 0 because K makes F least. So dX solves the Lyapunov equation

    M' dX + dX M = -dF    (discrete: M' dX M - dX + dF = 0),    dF the change of F with A, B, Q, R, N at that X,

and dK follows from K's own formula at X + dX. The rule states exactly that, and its transpose is one more Lyapunov equation. M is stable, so the
equation always has its solution.

An eigenvalue w of M - w J, with p (M - w J) = 0 and (M - w J) x = 0, moves by p dM x / (p J x). J is the identity for E and for the poles, and
diag(I, 0) for the zeros of [[A, B], [C, D]].

## Systems, and which body computes them

`c2d` is `signal.cont2discrete` of the four matrices, at the step `prewarp_frequency` makes of Ts; `series` and `parallel` are `signal.system_series` and
`signal.system_parallel`, whose states are put in python-control's order (the first system's first); their gradients are those functions' own rules.
They compute in float64 and the matrices of `control` are float32, rounded once. `poles` is `linalg.eigvals`. `feedback` and `zeros` have no
other body in the library.

`margin` (`control/margins.mojo`) reads the response `signal.system_freqresp` answers on the frequencies the poles and zeros place, finds the changes
of sign of Im H (with Re H < 0) and of |H|^2 - 1, and cuts each interval until its ends are neighbours. Its derivative: at a crossing w, F(w, p) = 0
gives dw = -(dF/dp) / (dF/dw), with H = C (z I - A)^-1 B + D and dH/dw = -C (z I - A)^-2 B dz/dw.

`minreal` (`control/reduction.mojo`) is the staircase form: orthonormal V_1 of B, V_(k+1) of A V_k less what V_1 .. V_k hold, as many columns as singular
values above `tol`; A <- V'AV, B <- V'B, C <- C V, and the same of (A', C'). Unlike the balanced form it serves an unstable system.
Its derivative: a minimal system is answered as it was given, so each matrix has the gradient of its answer; D has it always. Where states were taken
out, A, B and C are refused in words: their coordinates are a choice.

## A plan (`control/traj_cells.mojo`, `control/stage_solve.mojo`)

min over u of the sum of l(x_t, u_t) for t < T and of e(x_T), x_(t+1) = f(x_t, u_t), lo <= u <= hi. About the plan at hand, with z = (x, u),
F_t = df/dz and H_t the second derivative of l (`ddp`: and of lambda_(t+1)' f, lambda the costate), from the last stage back:

    Q = H_t + F_t' V F_t,    q = dl/dz + F_t' v,    V, v the value's derivatives at t + 1
    k = argmin 1/2 k' (Quu + mu I) k + qu' k  within  lo - u <= k <= hi - u,    K = -Quu^-1 Qux on the controls that are free
    V <- Qxx + K' (Quu K + Qux) + Qxu K,    v <- qx + K' (Quu k + qu) + Qxu k

The bounded step is found by projected Newton steps on the faces of the box (Bertsekas 1982; Tassa, Mansard and Todorov 2014). Then
u <- u + a k + K (x_new - x) for the step lengths a = 1, d, d^2, .. , rolled out at once, one thread each; the longest that lowers the cost by a
share of what the sweep predicted is taken. mu is 0 until a block Quu is not positive definite or no length lowers the cost. The search ends when
no control moves by more than `eps` of its size. The work is O(T (n + m)^3) an iteration.

MULTIPLE SHOOTING (`method='multiple_shooting'`; Bock and Plitt 1984, Giftthaler et al. 2018). The states are unknowns too: the search starts from
states that need not follow from one another (`x_init`, or x_0 at every stage), with the gaps d_t = f(x_t, u_t) - x_(t+1). The sweep takes the
plant as x_(t+1) + F_t dz + d_t, so v is replaced by v + V d_t before the stage is solved, and a step of length a leaves (1 - a) d_t of each gap:
x_(t+1) <- f(x_t, u_t) - (1 - a) d_t. A length is judged by the cost and nu times the sum of |d|, nu twice the largest |v + V d_t| met, which is
above every multiplier of the plant's equation. The search ends with every gap 0 and is then at the plan of `ilqr`. No trajectory is rolled out
before the first step, so a plant that runs away under `u_init` has a start; its closed loop (`mpc_simulate`) goes on from the plan's own states.

A LONG CHAIN IS SERIAL IN t: a state follows from the one before it, and a value from the one after. What is parallel is everything beside it: the
problems of a batch, the step lengths, and each stage's derivatives, which are most of the work.

## The derivative of a plan

At the solution the optimality conditions of (x, u, lambda) are a linear system in their changes. For a number whose gradient in the plan is
(gx, gu), the transposed system is again a linear quadratic problem over the horizon: the matrices H_t (always with the plant's second derivatives,
for `ilqr` too: the solution is the same) and F_t, the linear terms gx and gu, dx_0 = 0, and the controls that stand at a bound held at 0. One
sweep solves it for (dz_t, dlambda_t). Then

    d / dx_0   = dlambda_0
    d / dargs  = the sum over t of  d2/dargs dz (l + lambda' f) dz_t  +  (df/dargs)' dlambda_(t+1)

    d / dbound = gu_t + (H_t dz_t)_u + (df/du)' dlambda_(t+1)   in the row of a control that the bound holds; 0 for one that is free

(the last is what the transposed system leaves in the row it does not solve). A gradient c given in the plan's cost J is one in its states and
controls, gx = c dJ/dx and gu = c dJ/du, for which dz = 0 and dlambda = c lambda, and args' own c dl/dargs beside it: the envelope theorem.
The controls a search starts from do not move the plan it ends at; a gradient in them is refused.

(Amos et al. 2018, "Differentiable MPC for end-to-end planning and control"). No iteration is differentiated, so the memory does not grow with
their number. The rule starts the solve at the plan the call answered. A plan that did not converge is refused.

THE CLOSED LOOP. x_(s+1) = f(x_s, u_s) with u_s the first control of the plan from x_s. Backward, step by step: the gradient in x_(s+1) gives, through
f, one in u_s and one in x_s; the one in u_s is the only gradient given to step s's plan, whose dlambda_0 is added to that of x_s and whose share
of args to theirs.

## The linear plant with bounds (`control/horizon.mojo`)

The states are Phi x_0 + Gamma u, so the program in u alone has the Hessian Gamma' Q_ Gamma + R_, the same at every step: it is made once, and only the
linear term and the sides change. `optimize.solve_qp` solves it and refines the answer on the bounds it found active. Its iteration (OSQP's) stops at
`eps`, about 1e-5 of the controls, and where no bound is active it refines nothing; there one step u <- u - H^-1 (H u + q), its slope in float64 and
H^-1 by one Cholesky factor kept for the loop, makes the plan exact to float32. A program without bounds is solved by two such steps alone. It stays
on `solve_qp` and not on `cvxlayers.quadratic_program`: a side may be infinite, or two sides equal, as they lie on the device. The derivative is that of the
linear system the active bounds make, whose other unknowns are the multipliers. A horizon of T stages is a dense program of T m unknowns: for a long horizon without bounds on the states `ilqr`
is the faster one.

## Programs that call the library

A plant or a cost that calls a function of the library is replayed (`control/asked_cells.mojo`): its first derivatives are the functions' own rules, its
second ones central differences of those with a step of 2^-7. Its values are float32, so `eps` is not taken below 3e-5.

## Compatibility

python-control takes a `StateSpace` object where these take its matrices, in its order; `gram(A, B, C, type, dt)` and
`c2d(A, B, C, D, Ts, method, alpha, prewarp_frequency)` name what that object holds. `signal.StateSpace` is SciPy's object, in float64. From
mpc.pytorch: a control has the axes (batch, horizon, m), where it puts time first; `lqr_iter` is 100, not 10, and a plan that did not
converge is answered with a warning.
