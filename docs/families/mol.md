# The method of lines

`mojolearn.pde.method_of_lines` and `method_of_lines_sparsity` (`src/mol`, unit `mol`, lane S9, 2027-01-01; written, not compiled, not run).

| Function | Answer |
|---|---|
| `method_of_lines(x, y, z, program, *, terms, bounds, boundary, boundary_values, boundary_coefficients, boundary_program, flux, flux_terms, scheme, wave_speed, order, n_components, path)` | the saved program `f(t, y, args)` of the equation at the nodes, which every integrator takes |
| `method_of_lines_sparsity(...)` | the places its Jacobian fills, a csr matrix, `solve_ivp`'s `jac_sparsity` |

The equation is `du/dt = program(t, terms, args) - div flux(t, flux_terms, args)`. Nothing here solves it: the answer is a program of the
language of `mojolearn.ops`, so the explicit and implicit steppers, their events and their adjoints serve it as any other right-hand side.
The solvers of fixed equations (`pde.heat`, `advection`, `wave`, `shallow_water`, the spectral ones) stay: their steps are one kernel each.

## The derivatives

At a node, the derivative of order `d` to the even order `p` is a weighted sum over the `2 h + 1` nearest places,
`h = (d + 1) // 2 + p / 2 - 1`. The weights are Fornberg's (Math. Comp. 51, 1988), `src/sindy/fornberg.mojo`, in float64 words. On equal spacing
there is one set, and places the same distance off are joined before they are scaled, so an odd derivative of a constant is exactly 0. On unequal
spacing every node has its own set, exact for polynomials of degree `2 h`; the order falls by one for a second derivative unless the spacing
changes smoothly.

A mixed derivative is taken along its first axis under the conditions of `u`, then along the next one of the field so made, whose ends are open:
the conditions of `u` say nothing of its derivatives.

## The ends

`h` ghost values stand beyond each end. On a periodic axis they are the other end's nodes. Elsewhere they are values of the polynomial of
degree `m` through the `m` nearest nodes that satisfies `alpha u + beta du/dn = g` at the boundary (`dirichlet` 1, 0; `neumann` 0, 1; `robin`
`c`, 1; `n` outward). With `w(z)` the product of `z - x_q` over those nodes and `B` the condition applied to a function,

    ghost(z) = sum_q (l_q(z) - w(z) B l_q / B w) u_q + w(z) / B w g

An `open` end takes the polynomial through `m + 1` nodes and no condition. `m = p + d - 2`: the ghost's error is of order `m + 1`, which divided
by the spacing's power `d` is `p - 1`, one below the interior's. A solution loses nothing by it, because the error stands at a bounded number of
nodes and the equation smooths or carries it off (Gustafsson, Math. Comp. 29, 1975).

Ghosts are the nodes mirrored at the boundary. Where the boundary lies more than three quarters of a spacing beyond the last node it is itself
the first ghost, so that the inner nodes of an equally spaced grid stay equally spaced with their ends.

`boundary_program` gives `g` as a function of the time and `args`; otherwise the values are numbers of the program.

Places count as equally spaced where each is within float32's rounding of them (5e-7 of the largest), and within a thousandth of a step, of where
it would stand; where every node is a float32 number, whose steps may be as small as its rounding, within a quarter of a step. An end less than a
thousandth of a step from its node is that node's place.

## Advection

`flux` is taken in conservation form: the rate is `-(h(i + 1/2) - h(i - 1/2)) / dx`. On a periodic axis the rates sum to 0. With a wave speed
`c >= max |f'(u)|`, `f = (f + c u) / 2 + (f - c u) / 2`, a part that moves up and one that moves down (Lax and Friedrichs), each reconstructed at
the face from its upstream side:

| `scheme` | At the face, from `v_0 .. v_4`, `v_2` the cell upstream of it |
|---|---|
| `upwind` | `v_2` |
| `upwind3` | `(-v_1 + 5 v_2 + 2 v_3) / 6` |
| `weno5` | the three parabolas weighted by `0.1, 0.6, 0.3` over `(1e-6 + roughness)^2` (Jiang and Shu, J. Comput. Phys. 126, 1996) |
| `central` | the means of the pairs of nodes around the face, orders 2, 4 and 6, without `c` |

`u_x-` and `u_x+` are the same reconstruction of the differences of neighbours (Jiang and Peng, SIAM J. Sci. Comput. 21, 2000), for an advection that
is written out: `a > 0` takes `u_x-`. `upwind` takes unequal spacing, the others refuse it.

## The program

`u` is `(components, nodes)`, `z` the fastest axis. To differentiate along an axis the field is turned so that the axis comes first; a shift is then
a slice of whole rows, whose words lie together, and the lowering makes no copy of it (`src/usermodel/lower.mojo`). A stencil is a few
element-wise operations over all nodes, which the GPU runs in one launch each (`src/usermodel/stages.mojo`); in a batch each state runs in one thread.
The size of the program does not grow with the grid, but for the nodes' places and uneven weights, one number a node. A caller's program is set
inside it node by node, those alone that its answer is made of; one that calls a function of the library is refused. A flux program runs once an axis,
on the nodes and that axis' ghosts; where its answer is joined of one piece a component and axis, only the axis' own pieces are computed.

Gradients are the integrator's (`solve_ivp`'s `adjoint`, its stepwise derivatives, `args` and `y0`): the program is differentiated as text. No
rule stands here.

## The places

A rate reads the nodes of its stencils, those its ghosts are made of, and for a mixed derivative the product of both axes' nodes; every
component reads every component there. The structure is written by rows over the cores. It holds places whose number may be 0 (the middle of a
centred first derivative) and never lacks one.

## Limits

The answers are made on the host: a program is text, and `solve_ivp` reads `jac_sparsity` there. A saved program's words are float32, and
beside them stand the float64 numbers that float32 does not hold: those of its operations always, and with `dtype='float64'` those of its constant
matrices too (`autograd/program_literals.mojo`), which a solve with `dtype='float64'` reads. Nodes given in float64 are then equally spaced only
where they are so to sixteen of float64's spacings. Each
axis needs as many nodes as its stencils and ends read, which the refusal names.

## Tests

`src/core/schema/verify_lanes.d/pde_lines_s9.json` (`identity.s9.*`): every operator at given numbers by hand, each boundary condition,
conservation, the order of accuracy from two grids, the heat equation's eigenvalue, a manufactured solution with a moving boundary, gradients, the
structures. Rows of `src/core/schema/property_tests.tsv`: `lines-ring-mass` (a flux's sum is kept to rounding, by a third-order scheme and by
`weno5`) and `lines-order-at-the-end` (second order at a node whose ghost is first order). Native: `src/mol/checks/mol_suite.mojo`, where the
structure stands beside the Jacobian of the program itself. Fault arms: block `# ---- lane S9` of `tools/identity_lanes/coverage_sabotage.tsv`, and
`native_faults.checks`.
