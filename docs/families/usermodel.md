# User-defined models (lane nf-usermodels, 2026-12-01)

A user states a model as a **captured `mojolearn.ops` program**, never as a Python function: the log density of
`mojolearn.bayes.UserModel`, the objective of `mojolearn.optimize.UserObjective`. The program's inputs are the
unknowns (sampled parameters, minimized variables), the tensors it reads that are not inputs are its data, and its
one output is the scalar. Nothing of the user's Python runs during sampling or minimization (AGENTS.md "No calls
back into Python", "Exported graph boundary").

## The language

The autograd captured program (`Session.capture`), in the record form `program_words` writes and `Program.save`
stores. `src/usermodel/lower.mojo` lowers it once per call into a plan (`src/usermodel/words.mojo`); `src/usermodel/eval.mojo`
evaluates the plan in one thread (one chain, one problem): forward for the value, reverse mode for the gradient.
Operations: add, sub, mul, div, pow, minimum, maximum, scale, exp, log, sqrt, sigmoid, tanh, softplus, abs, sin, cos,
reciprocal, relu, erf, sum, mean, matmul, transpose, reshape, slices (with a step), concat, pad, full, detach; tensors of one or two dimensions with
NumPy broadcasting; any number of inputs (a `UserModel`, whose inputs are named sites, at most four); one output. Anything else is refused by name with the list above.

A slice, a concatenation and a padding are strided copies (the evaluator's `UO_COPY`), and a slice whose words lie together is its
operand's words again: a program that couples neighbours on a grid costs O(n), not a matrix of n^2 numbers. Their derivatives are the
copies'. A program evaluated in launches (`src/usermodel/stages.mojo`) reads a slice in a stage behind the one that wrote it, because its
element e is another thread's.

Why not the autograd tape itself: the samplers and minimizers run one chain or problem per device thread, and a
thread cannot launch the tape's kernels. The language and its file format are the tape's; the evaluator is a
per-thread body over the same seams (`src/checks/numerics.mojo`).

## Pinned decisions (hazard rows)

| Row | Decision | Pinned as |
|---|---|---|
| U1 | the order of every sum (reductions, matrix products) | term k into partial k mod 4, ascending; (p0 + p1) + (p2 + p3) |
| U2 | an adjoint several broadcast elements send to one word | added in ascending row-major order of the senders |
| U3 | minimum / maximum | A when A <= B (A >= B); a tie takes A; the gradient follows the pick |
| U4 | relu and abs at 0 | relu(0) = 0 with zero gradient; abs gradient 0 at 0 and at NaN |
| U5 | the mean | the sum times the float32 word 1 / K (`_nd_div`), computed once at lowering; in a 64-bit evaluation (the quadrature functions, `solve_bvp`) 1 / K in float64 |
| U6 | every product and function | `_nd_mul` (never fused), `identical_exp` / `_log` / ... flushed |
| U7 | a number float32 does not hold | the float32 word everywhere but in a 64-bit evaluation, which reads the float64 kept behind the record (`src/autograd/program_literals.mojo`) |

The samplers' and minimizers' own decisions (accept / reject, U-turns, Armijo, the Nelder-Mead order) are those of
`docs/families/bayes.md` and `docs/families/optimize.md`: a user model only supplies the value and gradient.

## Identity

The evaluator is one `@always_inline` body called by the host task and the device kernel alike, so the host column
and every vendor give the same words. A user program equal to a built-in model gives the built-in's draws word for
word where the two compute the same operations in the same order (`src/bayes/checks/usermodel_checks.mojo`: the user
Gaussian against `MultivariateNormalModel` with the identity covariance, for NUTS, HMC and random-walk Metropolis).

## Comparison owed (not run)

- `UserModel` against NumPyro's NUTS on a model written in NumPyro (same data, `target_accept_prob`, `max_tree_depth`,
  `num_warmup`, `num_samples`, diagonal mass, float32 via `jax_enable_x64=False`): posterior means and R-hat agree,
  draws do not (different streams). Stan (CmdStanPy) as a second reference with `adapt delta` and `max_depth` pinned.
- `UserObjective` against `scipy.optimize.minimize(fun, x0, jac=True, method='L-BFGS-B')` with the same function in
  NumPy, `maxcor`, `gtol`, `ftol`, `maxiter` pinned: the minimizer agrees to the tolerance; iteration counts differ
  (backtracking Armijo here, More-Thuente in SciPy).

## Left

- Sequential Monte Carlo (`seqmc`): user transition and observation programs for the particle filters. Not written in
  this lane: the particle filter keeps its state in a fixed 16-word per-particle scratch and a 4-dimension state
  (`src/seqmc/pf.mojo` PF_SCRATCH, SEQ_PF_DIM), so a user program needs a per-particle scratch buffer in the table and a
  random-noise input; the plan and evaluator here serve it unchanged (`um_outputs` evaluates a vector-valued program).
- Constraints for `minimize` (scipy's `constraints=`): the family has no nonlinear constrained minimizer to hook; a
  user constraint program needs one (an augmented Lagrangian around the L-BFGS body).
