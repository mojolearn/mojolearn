# Delay differential equations (`mojolearn.dde`)

y'(t) = f(t, y(t), y(t - tau_1), .., y(t - tau_k), args) for t in [t0, tf], y(t) = history(t, history_args) up to t0; f, the history and,
where they are no constants, the delays are saved `mojolearn.ops` programs. Code: `src/dde/`; schema:
`src/core/schema/functions/dde.json`; verify tests: `src/core/schema/verify_lanes.d/dde_w1203.json`; native check:
`src/checks/native_tests/dde_check.mojo`; the unit `dde`.

| public name | what it answers |
|---|---|
| `dde.solve_dde` | the solution at `t_eval`, or at the solver's own steps, and its events |
| `dde.solve_dde_vjp` | the gradient in `y0`, `args` and `history_args` of a number whose gradient in the solution is given: what a recorded `solve_dde` runs backward |

One trajectory is one unit: a device thread, or a turn of a host task. The step, the delayed states and the adjoint are one body on every
column.

`dtype='float64'` of `solve_dde` and `solve_dde_vjp` runs the same bodies over binary64 held in 64 bits (`src/pkpd/width_steps.mojo`; on Apple integer
arithmetic): the workspace, the history buffer and the float block hold 64-bit words, and every threshold below that is stated in
spacings of float32 is as many of float64's (2^-49 of the interval for 2^-20). Its `rtol` goes down to 2.2e-14. Programs that call the
library are float32 alone. Tests: `dde_float64_s10b.json`, `dde_float64_vjp_w1464.json`.

## What it shares with the ordinary equations

The step of the explicit pairs, its error control and its first step (`src/pkpd/ode_bodies.mojo` `ode_step`), their coefficients and
interpolants (`src/core/rk_tableau.mojo`), the caller's function admitted and loaded (`src/optimize/stepper_call.mojo`,
`stepper_field.mojo`) and the root finder (`src/optimize/root_body.mojo`) are those of `integrate.solve_ivp`. A delay equation is an
`OdeField` whose evaluation looks the delayed states up. New here: the history buffer, the interpolant written by the weights of the
slopes (its transpose is needed), the breakpoints, the adjoint.

## The method of steps

A step from t of length h, with slopes K_s = f(t + c_s h, Y_s, z_s), has the interpolant y(t + x h) = y + h sum_s w_s(x) K_s. A delayed
state is the interpolant of the earlier step that holds its time, or the history. No step is longer than the smallest delay, so
that step is always finished: the method stays explicit. Longer steps would need their own interpolant while they are made: an
iteration whose count varies, and a derivative that is the solution of a linear system instead of a sweep. The price: a delay much
shorter than the solution's own scale makes at least (tf - t0) / tau steps. For a program's delays the bound is the smallest delay at
the step's start; a stage that still reaches past the solution's end refuses the step, which is tried again shorter. A delay that
falls to 0 ends the solve with status -1.

## Discontinuities

y' jumps at t0 (the history's slope is not the equation's), y'' at t0 + tau, y''' at t0 + 2 tau, and so on through sums of the delays.
With `y0` the state itself may jump at t0 and each of these is one derivative lower. A pair of order p loses its order in a step that holds a
jump in a derivative up to the p-th, so steps end on those times.

* Constant delays: the sums are formed in float64 before the first step, two nearer than 2^-20 of the interval as one, at most
  65,536 of them (whole orders; the rest is left to the error control). A step ends on the number itself.
* A program's delays: a jump arrives at t where t - tau_j(t, y(t)) passes the time of an earlier one, in either direction. The step is
  made, the crossing found by Brent's method on its interpolant, and the step made again to end there. 64 times a trajectory are
  remembered.

At a time whose delayed time is t0 and with a state that jumps there, f has a left and a right value: the step before ends with the left
one, and f is evaluated again for the next.

## Resets

`reset` and `event_times` (lane S5a; written, not compiled, not run; verify tests `hybrid_s5a.json`) follow the rules of the ordinary equations
(`src/optimize/hybrid_body.mojo`): the first root cuts the step, simultaneous events are reset in the order of their index, the method begins anew.
The state then jumps at the reset's time T, a jump of order 0 in the list above: y' jumps at T + tau, y'' at T + tau + tau', .. Since T is not
known before the first step, a call with resets remembers its times for constant delays too, and meets the next one at that time plus the delay
itself; steps end there. The history buffer holds both states at T: the step that ends there the one before, the next one the one after, and a
delayed time is read on the side it is on (`src/dde/field.mojo` `_sided`).

BY HAND. y' = -y(t - 1), y = 1 up to 0, with 1 added at 1/2: 1 - t, then 2 - t up to 1, where y = 1; then y' = t - 2 up to 3/2, where y = 5/8;
there the delayed state is the one after the reset, y' = t - 3, and y(2) = 0. By RK45 with first_step 1/2: four steps, ends 1/2, 1, 3/2, 2, and
1 + 1 + 1 + 4 x 6 = 27 evaluations of f (the start, the start behind the reset, the other side at 3/2, the steps).

The call is an instance of its own (the parameter RESETS of `dd_solve`): one without resets runs the kernel it ran. No gradient is served.

## Memory

A step's row holds its ends, its state and its slopes: n (1 + r) words and 4 + k, r = 7 for `RK45`, 4 for `RK23`, 16 for `DOP853`. With
constant delays and `t_eval` a trajectory keeps the steps within the largest delay's reach: the buffer's first length is
2 ceil(min(tau_max, tf - t0) / min(tau_min, max_step)) + 16 rows, since at least half of that many steps lie within the reach; when it is
full the rows out of reach go, and where fewer than half would, it is made twice as long. A program's delays may reach back to t0 at
any time, the solver's own steps are answered from the rows, and the gradient reads them all: there every row is kept, from 64 on. With a
gradient a row is twice as long. On a device the trajectories run in ranges whose workspaces fit 256 MiB; a range whose buffers grow past
that is begun again with fewer trajectories.

## The gradient

The discrete adjoint of the steps taken, their ends held. The forward pass is a list of assignments: for step n, with slope K_(n,s)
computed at (t_(n,s), Y_(n,s), z_(n,s)), y_(n+1) = y_n + h sum b_j K_(n,j), and every delayed state z = y_m + h_m sum_r w_r(x) K_(m,r) of an
earlier step m. Let a bar be the gradient of the number asked for. Taking the assignments in reverse:

    lambda = bar y_(n+1)                                 all steps after n are done, those that read step n included
    for s, the last slope first:
        (Y', z', theta') = (Df at slope s)^T bar K_(n,s)     the reverse sweep of f's program
        theta += theta'
        bar y_n += Y',  bar K_(n,j) += h a_(s,j) Y'          (the last slope's state is y_(n+1): Y' goes to lambda, and lambda through b)
        for each delay: with v = z', step m and x where z was read,
            bar y_m += v,  bar K_(m,r) += h_m w_r(x) v       THE ADVANCED TERM: the solution at t is read again at t + tau
            or, before t0, history_args += (D history)^T v

In the limit of short steps this is -lambda' = f_y^T lambda + (f_z^T lambda)(t + tau). The slope at a step's end is the next step's
first one, so that one's bar is added to it, unless f was evaluated again there.

DELAYS BY A PROGRAM. z also moves with its time: dz = -y'(t - tau) dtau, so bar tau = -v . y'(t - tau), y' the interpolant's
derivative sum_r w_r'(x) K_(m,r) or the history's, and the reverse sweep of the delays' program takes bar tau to Y and args.

THE JUMP'S ARRIVAL. With `y0`, f is f- before the time t* at which a delayed time reaches t0 and f+ after it. Constant delays keep t*
where it is. For a program's, t* - tau(t*, y(t*), args) = 0 gives (1 - tau_t - tau_y . f-) dt* = tau_y . dy + tau_args . dargs, and moving t* by
dt* changes the state after it by (f- - f+) dt*. So with c = lambda . (f- - f+) / (1 - tau_t - tau_y . f-): lambda += c tau_y, theta += c tau_args.
Where the state does not jump f- = f+, and a moved breakpoint changes the solution in second order only.

BY HAND, two Euler steps of length 1 of y' = -k y(t - 1), history c, y(0) = y0: K_0 = -k c, y_1 = y0 + K_0, K_1 = -k y0 (the delayed time of
the second step's start is 0), y_2 = y_1 + K_1 = y0 - k c - k y0. Backward from bar y_2 = 1: bar y_1 = 1, bar K_1 = 1: theta' = -y0 for k, z' = -k,
which belongs to step 0's state (x = 0): bar y_0 += -k. Then bar K_0 = 1: theta' = -c, z' = -k to c; bar y_0 += 1. So d/dy0 = 1 - k,
d/dk = -y0 - c, d/dc = -k: the derivatives of y_2 above. Without the advanced term d/dy0 would be 1. The native check runs these two steps
through the solver's own bodies, over Euler's table (`src/dde/checks/dde_suite.mojo` `_euler`).

A solve that ended before a time of `t_eval` answers the times it reached, and `grad_y` has the same columns; in a batch, where every time has
a column, those a trajectory did not reach hold NaN and their gradient is not read. The steps taken are what is differentiated, those of a
trajectory that failed too.

Without `y0` the slope at t0 + tau is not evaluated again, since the history's value and y(t0) are one number: it is read through the history, and its
gradient goes there. So `grad_history_args` is the whole gradient, and `grad_y0`, the part that came by the first step's own state, lacks that
slope's share (35/384 of a step's for `RK45`): the gradient in y(t0) alone is that of a call that gives `y0`.

`t_span`, `t_eval` and constant `delays` have no gradient; to learn a delay, give `delays` as a program that answers one of `args`.

## Not here

A neutral equation (f reads y'(t - tau)) is refused in those words: f is handed no delayed slope, and a program that takes n numbers more for
some or all of the delays is taken for one (`dde_entry.mojo` `_delayed_program`). Its jumps are not smoothed from one delay to the
next, which the breakpoints' orders above rest on.

References: A. Bellen and M. Zennaro, Numerical Methods for Delay Differential Equations (2003); L. Shampine and S. Thompson, Solving DDEs
in Matlab, Appl. Numer. Math. 37 (2001) 441; E. Hairer, S. Norsett and G. Wanner, Solving Ordinary Differential Equations I, II.17.
