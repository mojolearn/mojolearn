# The PDE family (`mojolearn.pde`)

Lane nf-pde, 2026-12-01 (plan group 5, "Fields and physical simulation"). Code: `src/pde/` (bodies, request, host
column, device column, native checks, sabotage patches), the door `bindings/pde_door.mojo`, the bindings
`_mojolearn_x_pde` and `_mojolearn_x_pde_host`, the module `python/mojolearn/pde.py`, the verify lanes
`tools/identity_lanes/pde.py`.
(2026-12-08, lane old-python-core: the door, the bindings, the Python module and the old verify lanes are deleted with
the old Python package; the family is reached through the C library (`src/capi/`) and verified by the core verify,
`src/core/schema/verify_lanes.d/G7.json`.)

## Methods

| public name | method | grids | where it runs |
|---|---|---|---|
| `heat` | FTCS (explicit); backward Euler by a fixed number of Jacobi sweeps or conjugate-gradient iterations | 1-D, 2-D, 3-D; periodic, Dirichlet, Neumann | GPU and CPU, one body |
| `advection` | first-order upwind; Lax-Wendroff (second-order Taylor step, cross-derivative terms on 2-D and 3-D) | as above | GPU and CPU |
| `wave` | leapfrog, second-order Taylor start step from an initial velocity | as above | GPU and CPU |
| `shallow_water` | 2-D finite volume, Rusanov (local Lax-Friedrichs) flux, fixed or CFL-adaptive step | 2-D; periodic, wall, extrap | GPU and CPU |
| `spectral_poisson` | FFT, divide by -k^2, mean-free | periodic 1-D, 2-D, 3-D | GPU and CPU (the FFT family's passes) |
| `spectral_heat` | FFT, exact exponential decay | periodic 1-D, 2-D, 3-D | GPU and CPU |
| `spectral_burgers` | pseudo-spectral, two-thirds dealiasing, implicit-explicit Euler | periodic 1-D | GPU and CPU |

Every method is a GPU method: one thread per grid point, mode or cell for every stage of a step, the steps and
iterations as the driver loop, nothing on the host between the upload and the download. The host column runs the
same bodies across the host's cores in fixed chunks.

`dtype='float64'` of every solver runs the same bodies over float64 words (`src/core/width_words.mojo`): the fields, the
coefficients, the conjugate gradients' products, the Fourier transforms of the spectral solvers with their tables, and the answer, with
the same bits on every device (an Apple GPU computes them with integers). The backward functions of `heat`, `advection` and `wave` take
`dtype` too, and a recording `Session` whose fields are float64 tensors reads float64 gradients of those three, `spectral_poisson`,
`spectral_heat` (in `u0`, and in a diffusivity given as a tensor), `spectral_burgers` and `shallow_water` (the last two by their steps
written again in float64). A float64 call given float32 tensors has no gradient, and a `Session` says so.

Neural operators are the neuralops family's (`docs/families/neuralops.md`): `neuralops.deeponet` and the spectral
convolution, also a `Sequential` layer kind (`spectral_conv1d`, `src/autograd/nn_graph_kinds.mojo`).

## Coefficient fields and gradients in the coefficients (lane w1187)

`heat`, `advection` (upwind) and `wave` take `coefficient`, a field that multiplies the diffusivity, the velocity or the
speed at each point (`src/pde/pde_rates.mojo`: a heat face takes the mean of its two points' rates, so the total is kept).
A call without one runs the constant step's kernels and reads no field.

| solver | coefficients that take a gradient | how |
|---|---|---|
| `heat`, `advection`, `wave` | diffusivity / velocity (one, or one an axis) / speed, `coefficient`, `bc_value` | `heat_backward`, `advection_backward`, `wave_backward`: the transpose of each step the solver runs; the gradient in the rate of every axis at every point, then the chain rule (`src/pde/rules_linear_steps.mojo` `_by_rates`) |
| `spectral_heat` | diffusivity | du / dD = t lap u(t), by one real transform an axis of the answer |
| `spectral_burgers`, `shallow_water` | viscosity, `grav` | the steps written again and differentiated (`src/pde/rules_field_steps.mojo`) |
| `spectral_poisson` | none (its source term is its field `f`) | the function itself |

The implicit steps: `method='cg'` by the implicit function theorem (one more solve, symmetric but for the mirrored boundary's
trapezoid weights); `method='jacobi'` by the transpose of the sweeps that ran. MEMORY: the backward keeps every k-th state and
computes those between again. Holding S / k + k fields for S steps is least at k = sqrt(S), the default; `checkpoint_every`
sets k, and a k of at least S keeps every state. The gradients are the same words for every k.

THE TWO WAYS TO A GRADIENT IN `u0`. A call whose coefficients are plain numbers takes the function run again (the transpose of a
linear step is a step: `rules_linear_steps.mojo` THE GRID); a call with a tensor for a coefficient or the boundary's value takes
the compiled backward, which answers `u0`'s gradient beside theirs. For the explicit heat, `method='cg'`, upwind and
Lax-Wendroff the two are the same words (the backward's constant step is written in the step's own operations;
`identity.w1187.gradient-two-ways`). The Jacobi sweeps' transpose and the leapfrog's add the same terms in another order: equal
to rounding, and the same words on every column.

VALUES OF A FIELD. NaN, an infinity, or (a diffusivity's, a speed's) a value below 0 is refused, as the numbers they multiply
are: the run's first launch over the field, its first step, leaves one word, read once at the end. A backward may run no
forward step (one step of an explicit scheme), so it looks in a launch of its own. A call of 0 steps reads no field.
STABILITY is not checked, for a number or a field: the bound (explicit heat: sum of D k dt / dx^2 at most 1/2; upwind: sum of
|v k| dt / dx at most 1; wave: sum of (c k dt / dx)^2 at most 1, at the largest k) is in each function's documentation.
A FIELD WITH LAX-WENDROFF is refused: where c varies u_tt is c (c u_x)_x and not c^2 u_xx, so the second-order step has terms in
the velocity's own differences. That is another scheme, which this family does not have.

## Pinned decisions (hazard rows)

| row | decision | what is pinned |
|---|---|---|
| stencil order | every finite-difference sum | (left + right) - (u + u) per axis, the axes slowest first, every product the pinned multiply (no fused multiply-add on any vendor or on the host), every sum flushed |
| reduction tree | conjugate-gradient inner products, shallow-water speed maximum | blocks of 256 words, zero padded, pairs at strides 128 .. 1, then the block words the same way; the shape is a function of the word count only; the device's shared-memory tree and the host's local block add the same pairs |
| conjugate-gradient ratio | alpha = rho / pAp, beta = rho' / rho | a denominator not > 0 or a zero numerator gives 0 (a converged or broken-down iteration leaves x and p unchanged); a fixed iteration count, no stopping test |
| upwind direction | sign of the Courant number | decided on the input velocity word, never on a computed value; zero takes the >= 0 branch |
| dry cell | shallow-water h <= 0 | velocity 0, wave speed from max(h, 0) |
| face speed and step | Rusanov speed, adaptive dt | the total-order maximum of the words (`portable_fmaxf`), so neither argument order nor fold order changes it; a maximum that is not > 0 gives dt = 0 |
| spectral zero mode and dealiasing | Poisson's k = 0; Burgers' modes | |k|^2 == 0 gives 0; |m| > n // 3 is zeroed by an integer test |
| math functions | exp, sqrt, division | the portable correctly rounded or one-arithmetic forms (`identical_exp`, `identical_sqrt`, `identical_div`) |
| coefficients | r, nu, s, kf, 1 / diag | made once on the host from the call's parameters (float64 products and quotients rounded once; float32 flushed adds for diag), carried in the request words, the same words on every column |

Growth of a one-bit difference: diffusion and the implicit solves stay small; advection and the wave equation carry
it unchanged (non-dissipative schemes keep it); shallow water can steepen it into a shock position; Burgers at low
viscosity steepens it; the conjugate-gradient iteration count is fixed, so no stopping decision can flip.

## Comparison to be measured later (do not run here)

- Finite differences: against a NumPy float64 reference of the same stencils (`np.roll` for periodic, the same
  ghost rules), and against `py-pde` (`DiffusionPDE(diffusivity=...)`, `solver="explicit"` with fixed `dt`, or
  `"implicit"`), settings pinned: grid, `dt`, step count, boundary, float32 vs float64 stated. CG: against
  `scipy.sparse.linalg.cg` with `maxiter` = our `iterations`, `rtol=0` (reference only, never a dependency).
- Shallow water: Clawpack / PyClaw `riemann.shallow_roe_with_efix_2D` is the field's reference; compare with the
  Rusanov flux settings stated (first order, no limiter, `cfl_desired` = our `cfl`, fixed `dt` mode with
  `dt_variable=False`), on a dam break and a Gaussian hump.
- Spectral: against `numpy.fft` float64 implementations of the same multipliers; Burgers against Dedalus or a NumPy
  pseudo-spectral reference with the same 2/3 rule and IMEX Euler step.
- Cost: our GPU against the NumPy / CuPy references at the same grid, step count and dtype.
