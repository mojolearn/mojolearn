# The PDE family (`mojolearn.pde`)

Lane nf-pde, 2026-12-01 (plan group 5, "Fields and physical simulation"). Code: `pde/` (bodies, request, host
column, device column, native checks, sabotage patches), the door `bindings/pde_door.mojo`, the bindings
`_mojolearn_x_pde` and `_mojolearn_x_pde_host`, the module `python/mojolearn/pde.py`, the verify lanes
`tools/identity_lanes/pde.py`. Shared-file edits the integrator makes: `pde/REGISTRATION.md`.
(2026-12-08, lane old-python-core: the door, the bindings, the Python module and the old verify lanes are deleted with
the old Python package; the family is reached through the C library (`capi/`) and verified by the core verify,
`core/schema/verify_lanes.d/G7.json`.)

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

Neural operators (a Fourier neural operator layer and model, DeepONet) are not in this family yet: they need a
spectral-convolution op on the autograd tape, a Sequential layer kind for it and a two-input (branch and trunk)
model container, all in the neural family's shared files. `pde/REGISTRATION.md` "Left" has the design.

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
