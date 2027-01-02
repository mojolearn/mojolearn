# Finite elements (`mojolearn.fem`)

Meshes, Lagrange elements and the assembly of forms over them, on the device, with gradients. A mesh is arrays; a form is a
word, or the saved programs of its integrand; what is assembled is a sparse matrix or a vector that every solver of the library takes, or
nothing: a residual's products with its Jacobian are made without one. Code: `src/fem/`; schema:
`src/core/schema/functions/fem.json` and `fem_forms.json`; verify tests: `src/core/schema/verify_lanes.d/fem_w1234.json`, `fem_s12.json`, `fem_w1484.json` and
the rows `fem-*` of `src/core/schema/property_tests.tsv`; native check: `src/checks/native_tests/fem_check.mojo`; the unit `fem`.

| public name | what it answers |
|---|---|
| `fem.create_interval`, `create_rectangle`, `create_box` | a mesh of a line, a rectangle, a box: points, cells, the boundary's facets and their tags |
| `fem.create_mesh` | a mesh of your own points and cells: simplices put in order, the boundary's facets found |
| `fem.refine` | every cell cut by halving its edges, or the marked ones and the neighbours that must follow; every cell's parent |
| `fem.function_space` | the Lagrange element of degree 1, 2 or 3: the nodes of every cell (`dofmap`), their coordinates, their count, a cell of each |
| `fem.locate_dofs` | the unknowns on tagged facets |
| `fem.quadrature`, `fem.tabulate` | a cell's Gauss rule; an element's functions and gradients at points of the reference cell |
| `fem.assemble_matrix` | the csr matrix of `'mass'`, `'stiffness'`, `'advection'`, `'elasticity'` or `'robin'` |
| `fem.assemble_vector` | the vector of `'source'` or `'neumann'` |
| `fem.assemble_operator` | a bilinear form as a `LinearOperator`, no matrix of the mesh made |
| `fem.dirichlet_bc` | an assembled system with unknowns held at values, symmetric |
| `fem.assemble_vjp` | the gradient of an assembled matrix or vector back to the coefficients, the points and a program's numbers |
| `fem.assemble_residual` | the residual R(u) of a weak form given as programs, over cells, boundary facets and facets between cells |
| `fem.assemble_jacobian` | dR/du, a csr matrix, by the programs' own derivatives |
| `fem.residual_jvp`, `fem.residual_vjp` | dR/du times a vector, and its transpose times one with the gradients in everything else, no matrix made |
| `fem.solve`, `fem.solve_vjp` | R(u) = 0 by Newton's method with unknowns held at values; the gradient of its solution by the adjoint |
| `fem.estimate_error`, `fem.mark_cells` | an error a cell, by the equation's residual or a recovered gradient; the cells to cut, and how far that choice is from another |
| `fem.estimate_error_vjp` | the gradient of the estimate back to the solution, the fields, the programs' numbers and the points |
| `fem.points_vjp` | the gradient of a mesh's made points (`refine`'s, `function_space`'s) back to the points they were made from |
| `fem.evaluate`, `fem.evaluate_vjp` | a finite element function and its gradient at places; the transfer of a solution to a finer mesh; the way back |
| `fem.read_mesh`, `fem.write_mesh` | a mesh from and into Gmsh's `.msh` and legacy VTK files |

## What it stands on

Nothing below is written a second time in `src/fem`.

| need | whose it is |
|---|---|
| the arena of a call, the stable sort of keys, the scan of counts, the merge of entries that share a place | the sparse constructors' (`src/formats/sparse_make_run.mojo`, `sparse_make_body.mojo`) |
| the kernel that runs a step a thread an item, and the host's split of the same items | `src/core/step_run.mojo` |
| float64 arithmetic that is the same word on the host and on every GPU | `src/core/d64_words.mojo` |
| Gauss-Legendre nodes | the quadrature family's (`src/core/special_orth_d64.mojo` `sx_nodes_legendre`) |
| a caller's function as a saved program, its value and its reverse sweep | `optimize.UserObjective`, `src/usermodel/eval.mojo` |
| a linear operator, its products, every Krylov solver, the eigensolvers | `sparse.linalg` (`src/operators/`, `src/spectral/`) |
| a preconditioner | `sparse.linalg`'s algebraic multigrid (`src/multigrid/`) |
| the gradient through a linear solve | the solvers' own rules (`src/spectral/rules_operator.mojo`, `src/multigrid/rules_multigrid.mojo`) |
| a program's derivative along a direction, in each input, and back | `src/usermodel/eval.mojo`, which every solver over a caller's function runs |
| one structure factored again each Newton step | `src/decomposition/iteration_factor_run.mojo`, the stiff integrators' (seam 627) |
| Krylov solvers over a matrix known by its product | `src/spectral/` (`seam_called_solve.mojo`, seam 629: the named solvers' own steps) |
| reading and writing numbers as text, a file's bytes | `src/formats/text_parts.mojo`, `svmlight.mojo` (`svm_number`), `src/tokenizer/lm_corpus_files_run.mojo` |
| time stepping | `integrate.solve_ivp(linear=, mass=)`, and of two coupled problems `coupling.solve_coupled(first_linear=, first_mass=, ...)`, which take the assembled sparse matrices as they are ([stiff.md](stiff.md), [coupling.md](coupling.md)) |

## Cells, elements, rules

| cell | vertices | reference cell | elements | nodes (degree 1, 2, 3) |
|---|---|---|---|---|
| interval | 2 | 0, 1 | P1, P2, P3 | 2, 3, 4 |
| triangle | 3 | (0, 0), (1, 0), (0, 1) | P1, P2, P3 | 3, 6, 10 |
| quadrilateral | 4 | the unit square, vertex v at the corner whose coordinates are the bits of v | Q1, Q2 | 4, 9 |
| tetrahedron | 4 | the origin and the three unit points | P1, P2, P3 | 4, 10, 20 |
| hexahedron | 8 | the unit cube, as the quadrilateral | Q1, Q2 | 8, 27 |

A node is a vertex, then the middle of an edge, then of a hexahedron's face, then of a quadrilateral or hexahedron; of degree 3 a vertex, the
two thirds of an edge (the one near the edge's first vertex first), a tetrahedron's face's middle, a triangle's middle. In a mesh the two
nodes of an edge are numbered from its lesser vertex on, whichever end a cell names first. Local edges:
triangle (1, 2), (0, 2), (0, 1); quadrilateral (0, 1), (0, 2), (1, 3), (2, 3); tetrahedron (2, 3), (1, 3), (1, 2), (0, 3), (0, 2),
(0, 1); hexahedron (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7). Facets: of a
simplex the one opposite each vertex; of a quadrilateral its edges; of a hexahedron (0, 1, 2, 3), (0, 1, 4, 5), (0, 2, 4, 6),
(1, 3, 5, 7), (2, 3, 6, 7), (4, 5, 6, 7).

Every basis function is a product of at most three polynomials c0 + c1 t + c2 t^2, each in one coordinate (a barycentric one
of a simplex, a Cartesian one of the others), so one formula evaluates all of them from twelve whole numbers a node and no
kernel chooses among formulas. The geometry of a cell is its degree 1 element: straight edges, the middle nodes at the middles; of a form given
as programs, with `geometry`, its degree 2 element, whose nodes stand where you put them.

In a mesh the vertices keep their numbers as nodes; the edges follow in the order of (lesser vertex, greater), then a
hexahedral mesh's faces in the order of (least vertex, the vertex opposite it), then the cells. `fem.refine` numbers its new
vertices the same way, so the nodes of the degree 2 element are the refined mesh's vertices.

The rules are Gauss-Legendre: n points a direction on the interval, the square and the cube; on a triangle and a tetrahedron
the same points in the collapsed coordinates (x, y, z) = (u, v (1 - u), w (1 - u)(1 - v)), exact to total degree 2 n - 2 and
2 n - 3. Unless `quadrature_degree` says otherwise a form's rule is exact to twice the element's degree k on a simplex (total
degree) and one more on the others (in each variable), and to one more again where a coefficient by vertices raises the form above
that: mass and robin with one on a simplex (2 k + 1), advection with one for the coefficient and one for the velocity. The integrand's
degrees are 2 k for mass and robin, 2 k - 2 for stiffness and elasticity, 2 k - 1 for advection, k for source and neumann, plus one a
coefficient by vertices, so on simplices, parallelograms and parallelepipeds every form is integrated exactly. On another
quadrilateral or hexahedron det J is itself a polynomial (of degree 1 a variable in the plane, 2 in space) and J^-1 a quotient of
polynomials: there stiffness, advection and elasticity are approximated by the rule, and a mass matrix in space too; a higher `quadrature_degree` brings
them closer.

`create_mesh` refuses in words a cell of no volume, a quadrilateral or hexahedron whose map turns over at a corner (its vertices are not
in the order of the tensor product), a point no cell uses, a vertex that does not exist and a number that is none; a form refuses a
tagged facet between two cells. An index is checked before any step reads by it.

`fem.refine` without `marked` halves every edge. Whatever happens inside a cell, each of its faces is cut in the same way from both sides, so a refined
mesh has no hanging node. A halved tetrahedron leaves an octahedron, cut in four along the shortest of its three diagonals (the first of
equal ones): cut along a fixed one, half the tetrahedra of `create_box` would be cut along the longest, 1.7 times as long, into flatter cells.

## Assembly

A cell is one device thread (one item of a host task). With J the Jacobian of the cell's map at a quadrature point, G_a =
J^-T grad phi_a, w the weight, c the coefficient and p the program's value there:

| form | what a cell adds |
|---|---|
| `'mass'` | w det J c p phi_a phi_b |
| `'stiffness'` | w det J c p G_a . G_b |
| `'advection'` | w det J c p phi_a (velocity . G_b) |
| `'elasticity'` | w det J p [lmbda G_ai G_bj + mu (G_aj G_bi + delta_ij G_a . G_b)], mu the coefficient |
| `'source'` | w det J p c_i phi_a |
| `'robin'`, `'neumann'` | the same as mass and source over the cell's tagged facets, with the facet's measure for det J |

A coefficient is one number, a number a cell, or a number a vertex (interpolated by the geometry's functions); a program
c(x, *args) is evaluated at every quadrature point by the evaluator the solvers over a caller's function run, and multiplies
the form. A tagged facet is found by the cell that has it: the facets given are sorted by their key and each cell looks its
own up, so a cell's facets are added in the cell's own order, and a facet given that is no facet of exactly one cell is
refused.

**The order of every sum is fixed.** A cell adds its points in the rule's order, in float64 words. The entries of all cells
are sorted by (row, column) by a stable sort, and those of one place are added in the order of the cells and, within a cell,
of its local unknowns; the sum is rounded to `dtype` once. So `identical` gives the same bits on the CPU and on every GPU. Every
matrix of one mesh and one element stores the same pattern, whatever the form (an entry for every two unknowns that share a
cell, zeros kept), so K + dt M is the sum of two `data` arrays.

**`dtype='float64'`** of the mesh makers, `refine`, `function_space`, `tabulate`, `assemble_matrix`, `assemble_vector`, `assemble_vjp` and
`dirichlet_bc` reads the points, the coefficients, `args` and the numbers of `program` in float64, evaluates the program in float64 and
answers float64. The default is float32, whose sums are float64 words too: what changes is the rounding of what is read and answered.
`locate_dofs` reads a mesh in the dtype its points have. `assemble_operator` takes `dtype` too: the operator then holds float64 numbers, which
`integrate.solve_ivp` takes as `linear` or `mass` in float64 and `sparse.linalg`'s solvers, which are float32, refuse. Of the forms given as programs
`assemble_residual`, `assemble_jacobian`, `residual_jvp`, `solve`, `estimate_error` and `evaluate` take it, and the ways back `residual_vjp`, `solve_vjp` and
`evaluate_vjp`: the state, the programs, the answers and the gradients are then float64. `solve`'s factorization is float64 between float64 vectors; a Krylov
iteration stays float32 on the float64 residual divided by its norm, and Newton's next step takes what it leaves. In `solve_vjp`, which has no such step, the
iteration is run again on the float64 residual of the transposed system until that is rounding, and `linear_rtol` is judged on it; a system too ill
conditioned for that is refused in words, and `linear_solver='sparse'` solves it. `estimate_error_vjp` and `points_vjp` take it too. In a recording `Session` a
float64 call has a float64 gradient in the arrays that are float64 tensors of the session; `dirichlet_bc` and `assemble_operator` have none there and say so.

`fem.assemble_operator` answers the product G^T B G as a `LinearOperator`: G takes the unknowns to each cell's own (one 1 a
row), B holds the cells' matrices side by side. No entry is sorted or added; the operator's products run on the device inside
every Krylov solver. The assembled matrix is the reference; the operator's answers agree with its to rounding, not bit for bit, because
they are different sums: the matrix adds the cells' numbers in float64, rounds each entry to `dtype` once and then multiplies by x; the
operator rounds each cell's numbers, multiplies by x and then adds the cells. Each of the two is by itself the same bits on the CPU and
on every GPU.

## Forms given as programs

A residual R(u; v) of first order is linear in the test function v, so at a point it is a sum of coefficients times v and grad v, and the
program answers those coefficients; no test function stands in it. With gd coordinates and C components of u (all fields' of a mixed space, one
after another):

| program | takes, in this order | answers |
|---|---|---|
| `program`, over cells | x (gd), u (C), grad u (C rows of gd), the given fields, args | C rows [f0_i, f1_i1 .. f1_i,gd], or the C numbers f0 |
| `boundary_program`, over facets with the tag | x, u, grad u, the outward unit normal n (gd), the height h (1), the given fields, args | the same |
| `interior_program`, over facets between two cells | x, u+, grad u+, u-, grad u-, n out of the + side, h, the given fields + and -, args | the + side's C rows, then the - side's |

R_i is the integral of f0 . v_i + f1 : grad v_i. So - div(k grad u) = f is the row [-f, k grad u]. h is det J / ds: a simplex' height over the facet, a
box's side across it, between cells the lesser of the two. `fields` are values the programs read at every point: one row for the mesh, one a cell, or
one a node of the first field, interpolated.

With T_a = (phi_a, G_a), U = (u, grad u) and W the weight times det J or ds:

| what | sum over the points |
|---|---|
| residual | r_(a,i) = W f_i . T_a |
| Jacobian | K_(a,i)(b,j) = W T_a . (d f_i / d U_j) T_b, the slopes by one tangent sweep of the program an input |
| its product with v | the residual of the program's derivative along (v, grad v): one sweep a point, no matrix |
| its transpose times w | one reverse sweep a point from W (w, grad w); what reaches x, the fields, args, det J, J^-1, n and h is the gradient in the rest |

The items' numbers are added into an unknown by one thread, in the order cells, tagged facets, facets between cells. The order is sorted once a call;
Newton's steps and Krylov iterations run over it and allocate nothing.

**Mixed spaces.** `spaces` is a row a field, its degree and its components: `[[2, 2], [1, 1]]` is Taylor and Hood's element. The unknowns stand field
after field. **Discontinuous elements.** `element='DG'` gives every cell nodes of its own; `interior_program` ties the cells together: the symmetric
interior penalty method and the upwind flux are programs of a line or two (property tests `fem-interior-penalty` and `fem-upwind-adjoint`).
For - div(k grad u) = f the interior program answers, [u] = u+ - u- and {k grad u} the mean of the two sides, (s k [u] / h - {k grad u} . n) for v+ and its
negative for v-, and - k [u] n / 2 for grad v on both sides; the boundary program (s' k u / h - k grad u . n) for v and - k u n for grad v. The numbers s and
s' are yours, constants of the program or args. On simplices s' above (d + 1) m (m + d - 1) and s above half of that make the method stable for an element
of degree m in d dimensions, times the square of the largest k over the smallest where k varies: a polynomial of degree m - 1 has on a facet at most m (m + d - 1) / h
of its square integral over the cell, h the height over the facet (T. Warburton, J. S. Hesthaven, Comput. Methods Appl. Mech. Eng. 192 (2003) 2765),
which is the h a program is given, so the cells' shape does not enter. With + in place of - before the terms of grad v the method is the nonsymmetric
one, stable for every s above 0; without those terms the incomplete one.
**Curves and surfaces.** Cells of fewer dimensions than the points have coordinates: J is completed by unit normals, so one inverse gives the gradients
along the surface and det J its measure; the normal of a facet is the one in the surface. **Curved cells.** `geometry` holds the places of the degree 2
nodes, `function_space(degree=2).dof_points` moved onto the true boundary, or `read_mesh`'s for a file of order 2.

## Newton's method and its adjoint

`fem.solve`: J d = R, u <- u - s d, s = 1, 1/2, ... until |R| has fallen by the part 1e-4 s of itself; it ends at max(atol, rtol |R at the start|) or where a
whole step is at most `xtol` of u. `linear_solver='sparse'` factors the assembled Jacobian, its structure analysed once; `'gmres'`, `'bicgstab'`, `'cg'`
and `'minres'` ask for products alone. Their preconditioner is the diagonal, an incomplete or a complete factorization of the assembled Jacobian, or, with
`preconditioner_program`, of the Jacobian of a second form: for Stokes' equations the velocity's Laplacian and the pressure's mass matrix, the two
diagonal blocks. Held unknowns have the identity's rows and columns, so a symmetric Jacobian stays symmetric.

The gradient of a number L of the solution is one system with the transposed Jacobian at the solution, lam = J^-T dL/du on the free unknowns, and one
reverse sweep of the forms with - lam. Newton's steps are neither kept nor run again. It differentiates R(u) = 0, so a backward through a solve whose `success`
is False is refused in words. A step of a time-dependent equation is a solve whose form reads the
last solution in `fields`; a semidiscrete system can also go to `integrate.solve_ivp` with the assembled matrices.

## Estimating, marking, refining, transferring

`fem.estimate_error`, h the longest distance between two vertices of cell K:

- `'residual'`: eta_K^2 = h^2 |f0 - div f1|^2_K + (h / 2) sum over its facets between cells of |f1+ . n+ + f1- . n-|^2 + h sum over its tagged boundary facets of |f1 . n + g0|^2.
  div f1 is the program's derivative along (e_k, d_k u, d_k grad u), which needs the second derivatives of the functions; J is taken as constant over the
  cell, exact on straight simplices and parallelograms. A boundary facet that carries a natural condition of 0 is counted where a
  `boundary_program` that answers 0 is given on it.
- `'recovery'`: at every node the cells' gradients are averaged, weighed by det J; eta_K^2 is the integral of |G - grad u|^2.

`fem.mark_cells(eta, theta)` takes the fewest cells that hold the part theta of the sum of eta^2. `fem.refine(..., marked=)` cuts marked cells at all their
edges. Then, until nothing changes, a cell with a cut edge has its refinement edge cut too, and a cell is halved at its cut edges one after another:
**in two dimensions** by newest-vertex bisection (`edge='newest'`, the refinement edge opposite the cell's first vertex; the answer lists the newest
vertex first, for the next call) or at the longest edge (`'longest'`, the default); **in three dimensions by longest-edge bisection**, not by red and green
patterns: the cut edges of a tetrahedron are halved in one order of all the mesh's edges (longer first, equal ones by number), so two cells cut
their common face alike and no vertex hangs. The rounds end because a mark is never taken back and the mesh's edges are finitely many: every edge cut is
the most there is, which is the whole mesh refined. A cut quadrilateral would leave a hanging vertex, so a mesh of quadrilaterals or hexahedra is refined whole.

A solution goes to the new mesh by `fem.evaluate(u, points, cells, space.dof_points, mesh.parents[space.dof_cells])`, `space` the new mesh's function space. Every new cell lies in
its parent, where the old solution is one polynomial of the same degree, so the values are the same function. A place outside the cell named for it is read on
that cell's polynomial; one that the map of a cell with curved or unparallel sides does not reach is refused.

### Gradients through an adaptive computation

Solve, estimate, mark, refine, solve again: inside a recording Session the whole of it has a gradient, and it is the gradient of the computation **with
the marked cells held**. Which cells are cut is a choice, a step function of the errors: a small change of a parameter leaves it as it is, and then
the gradient is exact, through the new vertices, which move with the ends of the edges they halve, and through every solve. It is so everywhere except
where a cell is about to enter or to leave the marked set. There the mesh itself changes, the number you look at may jump by the discretization's error,
and no derivative describes the jump.

`fem.mark_cells(eta, theta, return_margin=True)` says how near that is. It answers `(marked, margin)`:

- `margin[0]` is the least error marked less the largest one not marked, over the total error: at 0 two cells are about to change places (where every cell is
  marked, the least error itself);
- `margin[1]` is how far the sum of the marked squares is from ending one cell sooner or later, over the sum of all squares. With `theta = 1` it is the share
  of the smallest marked cell, or 0 where a cell without an error is left: it is marked as soon as it has one. Without any error both are 0.

With d the change of `eta / total` that a step in a shape or a coefficient makes, and |d| the square root of the sum of its squares, the same cells are
marked while both numbers are above 2 |d|. Below that the step may cross to another mesh, and a shorter step or a new start of a line search is the remedy. `recipes/fem_adaptive` takes such a gradient through two passes.

The estimate itself has a gradient in u, fields, args, points and geometry (`eta` and `total` of `estimate_error`, by `estimate_error_vjp`): the error can be
what you minimize, by moving the vertices or changing the equation's data. With s = g / (2 eta) what reaches eta^2 of a cell, each term of it is run backward:

| what | gets |
|---|---|
| r = f0 - div f1 at a point | 2 W h^2 s r; f0 that, and the flux's derivative along axis k, J d_k, minus it |
| the direction d_k = (e_k, d_k u, d_k grad u, d_k fields) | J^T c, c what reached J d_k; then u, the fields, and the map's inverse |
| the program's inputs and args | the sum over its answers o of c_o H_o d_k, H_o the second derivatives of answer o, by the program's own sweeps |
| a facet's jump a = f1+ . n+ + f1- . n- | 2 W a times the sum over its cells of s h / 2 (at the boundary s h, a = f1 . n + g0); the fluxes that times n, n that times the flux |
| h | of a cell the two vertices of its longest side (of equal ones the first) |
| `'recovery'`: G - grad u at a point | 2 W s (G - grad u); the average at a node by the quotient's rule to det J grad u and det J of every cell around it |

A cell whose eta is 0 gives nothing, and neither does a total of 0: both are least there, and 0 is the gradient answered. `estimate_error_vjp` itself is not differentiated again.

## Files

`fem.read_mesh` reads Gmsh's `.msh` (2 and 4.1, ASCII) and legacy VTK unstructured grids (ASCII, to version 5.1); the format is read from the file's first
words. The cells of the highest dimension are the mesh, those one lower its facets, their numbers the first physical group or the cells' array `tags`. A
quadrilateral's and a hexahedron's corners go around in the files and by the tensor product here. Cells of order 2 answer `geometry`. `fem.write_mesh` writes
`.msh` 2.2 and VTK 3.0 with data at vertices and in cells, every float32 in the fewest digits that read back as it. A file that breaks its format is refused with the line.

## Boundary conditions

Neumann and Robin conditions are the forms `'neumann'` and `'robin'` over facets chosen by `tag`. A Dirichlet condition is
`fem.dirichlet_bc(A, b, dofs, values)`: with D the held unknowns,

    data'_ij = a_ij (i, j not in D), 1 (i = j in D), 0 otherwise        b'_i = b_i - sum over j in D of a_ij values_j (i not in D), values_i (i in D)

so a symmetric matrix stays symmetric. The pattern is A's own: the answer is the new `data` and the new right side.

## Gradients

Inside a recording Session, `data` of `assemble_matrix` and `b` of `assemble_vector` carry gradients in `coefficient`, `lmbda`,
`velocity`, `points` and `args`; `data` and `b` of `dirichlet_bc` in A's stored values, `b` and `values`; the points of `refine`,
`function_space` and `create_mesh` in `points` (a node on an edge, a face or a cell is the mean of its vertices, whose shares its
gradient is split by); the points of `create_interval`, `create_rectangle` and `create_box` in the corners; `values` of `tabulate` in
`points`. So a shape is differentiated through its refinement, of every cell or of the marked ones with those the closure adds: a cut edge's middle gives half
of its gradient to each end, whichever cell asked for the cut. The gradient of a
solution of an assembled system is then the chain the session makes: these rules and the solver's own (one solve with the transpose). Of the forms given
as programs, R of `assemble_residual` in `u`, `fields`, `args`, `points` and `geometry`; `jv` of `residual_jvp` in `v`; u of `solve` in `values`, `fields`,
`args`, `points` and `geometry`; `values` of `evaluate` in `u`, `x`, `points` and `geometry`; `eta` and `total` of `estimate_error` in `u`, `fields`, `args`, `points` and `geometry`. An assembled Jacobian and every answer that is itself
a gradient have second derivatives of the programs, which are refused in words.

`fem.assemble_vjp` runs the cells backward. With Q the sum, over the numbers a cell adds at one point, of (what reached the
number) times (the number):

| what | gets |
|---|---|
| the coefficient at the point | dQ/dc: to the one number, the cell's, or by the geometry's functions the vertices' |
| J, through the determinant | Q J^-T, because d det J = det J tr(J^-1 dJ) |
| J, through the gradients | -G^T Gbar J^-T, Gbar what reached G, because dG = -G dJ J^-1 |
| J, through a facet's measure ds | (dQ/dds / ds) [((b.b) a - (a.b) b) t1^T + ((a.a) b - (a.b) a) t2^T], a = J t1, b = J t2 the images of the facet's tangents |
| a vertex x_v | dJ grad g_v, g_v the geometry's function of the vertex, and the program's gradient in the place times g_v |
| the program's numbers | dc/dargs by the program's reverse sweep, times what reached its value, added over all points |

The cells' parts that meet in one vertex are added by the same sorted merge as a vector's; a sum over all cells is added in
runs of 256, the runs' sums again. Refused in words: a gradient in `cells`, `facets`, `facet_tags`, `dofmap` and `dofs` (whole
numbers), and a second derivative of a form.

## Worked examples

`recipes/fem_poisson` (Poisson on a square, conjugate gradients preconditioned by a multigrid cycle), `recipes/fem_heat`
(the heat equation: finite elements in space, `integrate.solve_ivp(method='BDF')` in time), `recipes/fem_elasticity` (a
clamped plate under its weight), `recipes/fem_eigenmodes` (K x = w M x by `sparse.linalg.lobpcg`),
`recipes/fem_conductivity_gradient` (the gradient of a solution in every cell's conductivity, the held values and the points),
`recipes/fem_adaptive` (a nonlinear equation by `fem.solve` on a mesh that is refined where the estimate says, and the gradient of the solution's
integral in the equation's load through two adaptive passes).

## What the grid solvers of `mojolearn.pde` are, beside this

They stay as they are, because as a case of a general assembly each would pay for what it does not need today:

- `pde.heat`: a stencil fused into its time step keeps no matrix; assembled, it would store five or seven numbers and as many columns a
  grid point and read them every step.
- `pde.advection`: upwind and Lax-Wendroff are stencils that lean on the side the flow comes from; the `'advection'` form is the
  centred scheme, another method, and would store a matrix besides.
- `pde.wave`: its two-level step reads two grids and a stencil; assembled, it would add the same stored matrix and a sparse product a step.
- `pde.shallow_water`: a finite volume scheme of a nonlinear system, whose fluxes are computed from the state at every face and step.
- `pde.spectral_poisson`, `spectral_heat`, `spectral_burgers`: diagonal in a Fourier transform; a sparse system in their place costs a
  solve and gives up their accuracy.

A finite element discretization of the same equations is available beside them for meshes that are not grids.

## Limits, stated plainly

- Degrees 1, 2 and, on simplices, 3; a mesh of one kind of cell. The named forms take cells with straight edges, of the dimension of their points;
  curved cells, curves and surfaces are for the forms given as programs.
- A form given as programs has up to four fields and eight components together, and derivatives of first order.
- A mesh of quadrilaterals or hexahedra is refined whole. Binary mesh files, and hexahedra of order 2 in a VTK file, are refused in words.
- One call holds at most 2^31 - 2 words of each kind, the unmerged entries with their keys and order among them: a few
  million hexahedra of degree 1 with one unknown a node, fewer with degree 2 or elasticity; a larger mesh is refused in words. `fem.assemble_operator` keeps the cells' matrices, as many numbers as the unmerged entries.
- A facet of a hexahedral mesh is given with its four vertices in the order of the tensor product (the first opposite the
  last), as the generators and `create_mesh` answer them.
- `create_rectangle` cuts along one diagonal (`'right'` or `'left'`); the crossed and alternating cuts are refused in words.

References: P. G. Ciarlet, The Finite Element Method for Elliptic Problems (1978); T. J. R. Hughes, The Finite Element
Method (1987); A. Logg, K.-A. Mardal and G. Wells (eds.), Automated Solution of Differential Equations by the Finite Element
Method (2012), for the vocabulary and the numbering of the reference cells; J. Bey, Tetrahedral grid refinement, Computing 55
(1995) 355; M.-C. Rivara, Int. J. Numer. Meth. Eng. 20 (1984) 745, and W. F. Mitchell, ACM Trans. Math. Softw. 15 (1989) 326, for bisection;
W. Doerfler, SIAM J. Numer. Anal. 33 (1996) 1106; O. C. Zienkiewicz and J. Z. Zhu, Int. J. Numer. Meth. Eng. 24 (1987) 337; R. Verfuerth, A Posteriori
Error Estimation Techniques for Finite Element Methods (2013); D. N. Arnold, F. Brezzi, B. Cockburn and L. D. Marini, SIAM J. Numer. Anal. 39 (2002)
1749, for interior penalties; A. H. Stroud, Approximate Calculation of Multiple Integrals (1971), for the collapsed rules.
