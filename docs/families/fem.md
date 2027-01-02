# Finite elements (`mojolearn.fem`)

Meshes, Lagrange elements and the assembly of forms over them, on the device, with gradients. A mesh is arrays; a form is a
word; what is assembled is a sparse matrix or a vector that every solver of the library takes. Code: `src/fem/`; schema:
`src/core/schema/functions/fem.json`; verify tests: `src/core/schema/verify_lanes.d/fem_w1234.json`; native check:
`src/checks/native_tests/fem_check.mojo`; the unit `fem`.

| public name | what it answers |
|---|---|
| `fem.create_interval`, `create_rectangle`, `create_box` | a mesh of a line, a rectangle, a box: points, cells, the boundary's facets and their tags |
| `fem.create_mesh` | a mesh of your own points and cells: simplices put in order, the boundary's facets found |
| `fem.refine` | every cell cut by halving its edges |
| `fem.function_space` | the Lagrange element of degree 1 or 2: the nodes of every cell (`dofmap`), their coordinates, their count |
| `fem.locate_dofs` | the unknowns on tagged facets |
| `fem.quadrature`, `fem.tabulate` | a cell's Gauss rule; an element's functions and gradients at points of the reference cell |
| `fem.assemble_matrix` | the csr matrix of `'mass'`, `'stiffness'`, `'advection'`, `'elasticity'` or `'robin'` |
| `fem.assemble_vector` | the vector of `'source'` or `'neumann'` |
| `fem.assemble_operator` | a bilinear form as a `LinearOperator`, no matrix of the mesh made |
| `fem.dirichlet_bc` | an assembled system with unknowns held at values, symmetric |
| `fem.assemble_vjp` | the gradient of an assembled matrix or vector back to the coefficients, the points and a program's numbers |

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
| time stepping | `integrate.solve_ivp(linear=, mass=)`, which takes the assembled sparse matrices as they are ([stiff.md](stiff.md)) |

## Cells, elements, rules

| cell | vertices | reference cell | elements | nodes (degree 1, 2) |
|---|---|---|---|---|
| interval | 2 | 0, 1 | P1, P2 | 2, 3 |
| triangle | 3 | (0, 0), (1, 0), (0, 1) | P1, P2 | 3, 6 |
| quadrilateral | 4 | the unit square, vertex v at the corner whose coordinates are the bits of v | Q1, Q2 | 4, 9 |
| tetrahedron | 4 | the origin and the three unit points | P1, P2 | 4, 10 |
| hexahedron | 8 | the unit cube, as the quadrilateral | Q1, Q2 | 8, 27 |

A node is a vertex, then the middle of an edge, then of a hexahedron's face, then of a quadrilateral or hexahedron. Local edges:
triangle (1, 2), (0, 2), (0, 1); quadrilateral (0, 1), (0, 2), (1, 3), (2, 3); tetrahedron (2, 3), (1, 3), (1, 2), (0, 3), (0, 2),
(0, 1); hexahedron (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7). Facets: of a
simplex the one opposite each vertex; of a quadrilateral its edges; of a hexahedron (0, 1, 2, 3), (0, 1, 4, 5), (0, 2, 4, 6),
(1, 3, 5, 7), (2, 3, 6, 7), (4, 5, 6, 7).

Every basis function is a product of at most three polynomials c0 + c1 t + c2 t^2, each in one coordinate (a barycentric one
of a simplex, a Cartesian one of the others), so one formula evaluates all of them from twelve whole numbers a node and no
kernel chooses among formulas. The geometry of a cell is its degree 1 element: straight edges, the middle nodes at the middles.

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

`fem.refine` halves every edge. Whatever happens inside a cell, each of its faces is cut in the same way from both sides, so a refined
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
`locate_dofs` reads a mesh in the dtype its points have. The numbers an operator of `assemble_operator` stores are float32, and a recording `Session` says so where it is asked to differentiate a float64 call.

`fem.assemble_operator` answers the product G^T B G as a `LinearOperator`: G takes the unknowns to each cell's own (one 1 a
row), B holds the cells' matrices side by side. No entry is sorted or added; the operator's products run on the device inside
every Krylov solver. The assembled matrix is the reference; the operator's answers agree with its to rounding, not bit for bit, because
they are different sums: the matrix adds the cells' numbers in float64, rounds each entry to float32 once and then multiplies by x; the
operator rounds each cell's numbers, multiplies by x and then adds the cells. Each of the two is by itself the same bits on the CPU and
on every GPU.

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
`points`. So a shape is differentiated through its refinement. The gradient of a
solution is then the chain the session makes: these rules and the solver's own (one solve with the transpose). No derivative
of a solve is written in `src/fem`.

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
`recipes/fem_conductivity_gradient` (the gradient of a solution in every cell's conductivity, the held values and the points).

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

- Degrees 1 and 2; cells with straight edges (the geometry is the degree 1 element); a mesh of one kind of cell, of the
  dimension of its points (no surface in space).
- One call holds at most 2^31 - 2 words of each kind, the unmerged entries with their keys and order among them: a few
  million hexahedra of degree 1 with one unknown a node, fewer with degree 2 or elasticity; a larger mesh is refused in words. `fem.assemble_operator` keeps the cells' matrices, as many numbers as the unmerged entries.
- A facet of a hexahedral mesh is given with its four vertices in the order of the tensor product (the first opposite the
  last), as the generators and `create_mesh` answer them.
- `create_rectangle` cuts along one diagonal (`'right'` or `'left'`); the crossed and alternating cuts are refused in words.

References: P. G. Ciarlet, The Finite Element Method for Elliptic Problems (1978); T. J. R. Hughes, The Finite Element
Method (1987); A. Logg, K.-A. Mardal and G. Wells (eds.), Automated Solution of Differential Equations by the Finite Element
Method (2012), for the vocabulary and the numbering of the reference cells; J. Bey, Tetrahedral grid refinement, Computing 55
(1995) 355; A. H. Stroud, Approximate Calculation of Multiple Integrals (1971), for the collapsed rules.
