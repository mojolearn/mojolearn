# Convex optimization layers (`mojolearn.cvxlayers`)

Reference: CVXPYlayers (Agrawal et al., 2019), which turns a program written in a modelling language into the cone form, solves it and
differentiates it. Here the cone form is the function, with the names SCS and diffcp give it, and OptNet's quadratic program
(Amos and Kolter, 2017) with the names and the order of its library, qpth. There is no modelling language.

| Function | Program |
|---|---|
| `cone_program(A, b, c, P, z=, l=, q=)` | minimize x'P x / 2 + c'x, A x + s = b, s in {0}^z x R+^l x SOC(q1) x .. |
| `quadratic_program(Q, p, G, h, A, b)` | minimize x'Q x / 2 + p'x, G x <= h, A x = b |
| `linear_program(c, G, h, A, b, regularization=0.01)` | minimize c'x + regularization x'x / 2, the same rows |
| `constrained_least_squares(C, d, G, h, A, b)` | minimize (C x - d)'(C x - d) / 2, the same rows |
| `project_polytope(v, G, h, A, b)` | minimize (x - v)'(x - v) / 2, the same rows |
| `cone_program_vjp(A, x, y, s, grad_x, grad_y, grad_s, P)` | the gradient of a solution in A, b, c and P |
| `project_simplex(v, radius)`, `sparsemax(input, dim)` | projections with a formula |

Onto a box a point is moved by the Session's `clamp`, whose bounds may be tensors. Inside a `Sequential`, `sparsemax(dim)` and the class
`nn.Sparsemax` are the layer. `quadratic_program(n_ineq, n_eq=0)` and the class `nn.QuadraticProgram` are OptNet's layer: the input is the
linear cost, and the quadratic cost and the rows are weights the model learns, written so that every program has one solution:
Q = M M' + regularization I with M the identity plus the lower triangle of `L`, h = G z0 + s0^2 and b = A z0. A program whose rows are the
network's answer takes several arrays and stands beside a `Sequential` in a session. `equilibrium(max_iter=50, tol=1e-8)` and the class
`nn.Equilibrium` are the layer over a root: z = tanh(W z + x + b), solved by Newton's method and differentiated at the root, refused where a line
does not settle. The optimum or the root of a system of your own is `optimize.minimize` or `optimize.root` of a saved program in a session, whose
`args` may be a network's answer.

`optimize.solve_qp` is another algorithm for a quadratic program: OSQP's operator splitting (ADMM) in float32, on rows l <= A x <= u whose
sides may be infinite or equal. The functions here run a primal-dual interior-point method in 64-bit arithmetic, on cones. `optimize.linprog`'s
interior-point method is a third, for linear programs with bounds alone, on their normal equations, and ends at a vertex.

Served: equations, inequalities, second-order cones; batches, with any array shared; float32 arrays, 64-bit arithmetic inside. Not
served: semidefinite, exponential and power cones, integer variables, sparse matrices, a second derivative of a program's solution.

## The method

`cvxlayers/cone_body.mojo` states the interior-point method, its start, its stop and its certificates; `cvxlayers/system_cells.mojo` the
scaling and the factor. An active row's slack and another row's multiplier are written as 0 exactly: that is the record the backward
reads.

`status` 2 says that no point meets the rows: none, that is, with a sum of sizes under 2^24 times the greatest right side, beyond which float32
rows do not say. `status` 3 is as exact in the cost. Neither depends on the units of the program's numbers. `status` 5 says that P has an
eigenvalue below 0 by more than its float32 entries can be off.

## The gradient

`cvxlayers/adjoint_body.mojo` states the system. It is the derivative of the optimality conditions with the projection onto the cone
differentiated at y - s (Busseti, Moursi and Boyd, 2019), which on inequalities is the active set, written so that its matrix is
symmetric. The gradient does not go through the iterations.

A solution has no derivative where a row holds as an equation with a multiplier of 0, or where it is not unique. The forward says the
first in `differentiable`, `cone_program_vjp` the second in `status`, and a recorded backward is refused in words for both.

A linear program's solution is a corner: its gradient in c is 0. `regularization` makes it unique and lets it move.

The value `objective` has its gradient by the envelope theorem, with no system solved.

## Where it runs

A batch's problems run side by side, one device thread (or host task) each. A problem whose system is large (about 415 variables and
equations alone) runs each stage of its method across the whole device. The rule reads the sizes alone and changes no bit.
