function varargout = solve(varargin)
%SOLVE  The finite element solution of a weak form, linear or not: the u for which assemble_residual's R is 0 at every unknown but those of dofs, which are held at values. Newton's method with the Jacobian of assemble_jacobian, whose steps are halved until the residual falls. Every linear system is the library's: by default the Jacobian is factored, its structure analysed once; 'gmres', 'bicgstab', 'cg' and 'minres' ask only for its products (residual_jvp) and make no matrix but a preconditioner's. A linear form is solved by one step, and a second one that confirms it. A step of a time-dependent equation is a solve whose form reads the last solution as a given field: (u - u_old) / dt is then a term of f0. Returns a result with u, residual_norm, nit (Newton's steps), success and message; without success u is the best iterate. In a recording mojolearn.ops Session u carries gradients in values, fields, args, points and geometry, by one transposed solve (solve_vjp), whatever the steps were; of a solve without success a backward is refused. Example: with a program that answers [-args, du/dx] on create_interval(2) and both ends held at 0, args = 8 gives u'' = -8, whose value in the middle is 1.
%   [u, residual_norm, nit, success, message] = mojolearn.fem.solve(program, points, cells, dofs, values, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     points: an array (F32/F64). The vertices' coordinates, (N, dim): dim 1, 2 or 3; (N,) for points on a line. With more coordinates than a cell has dimensions (intervals in the plane or in space, triangles and quadrilaterals in space) the mesh is a curve or a surface, and the gradients are those along it.
%     cells: an array (I32). The vertices of every cell, as in assemble_matrix.
%     dofs: an array (I32), optional. The unknowns to hold, each once, as locate_dofs answers them for a field; those of a mixed space's later fields lie behind the unknowns of the fields before. None holds none.
%     values: an array (F32/F64), optional. What the unknowns of dofs are held at: one number for all of them, or one each. None is 0.
%     u: an array (F32/F64), optional. Where Newton's method starts, one number an unknown: the last time step, the solution of a neighbouring problem. None is 0. The held unknowns take their values first.
%     spaces: an array (I64), optional. A mixed space: a row a field, the degree of its element and its components, up to four fields and eight components together. [[2, 2], [1, 1]] is Taylor and Hood's element in the plane, a velocity of degree 2 and a pressure of degree 1: the unknowns are all the velocity's, then the pressure's. None: one field of degree and block_size, which are refused beside spaces. Read on the host.
%     dofmap: an array (I32), optional. The nodes on every cell of the element of the highest degree, as function_space answers it. None: numbered again in this call, the same.
%     fields: an array (F32/F64), optional. Given fields the programs read at every point: (m,) numbers for all the mesh, (E, m) a row a cell, or (nodes, m) a row a node of the first field's element, interpolated by its functions: a material, a load, the solution of the last time step.
%     args: an array (F32/F64), optional. The numbers of the programs' last inputs, the same for every program of the call.
%     facets: an array (I32), optional. The vertices of facets of the boundary, a row a facet, as create_mesh and the generators answer them: where boundary_program is integrated.
%     facet_tags: an array (I32), optional. One whole number a facet, which names the part of the boundary it belongs to.
%     geometry: an array (F32/F64), optional. Curved cells: where the nodes of the element of degree 2 stand, (nodes, dim), in the order of function_space(degree=2), whose dof_points you move onto the curved boundary. The map of a cell is then of degree 2, whatever the solution's degree. None: straight edges between the points.
%     program: The form over the cells, the integral of f0 . v + f1 : grad v for every test function v, given by its coefficients f0 and f1: a UserObjective whose saved program takes, in this order, the point (dim), u (its C components), grad u (C rows of dim), the given fields there and args, and answers C rows of 1 + dim numbers, [f0_i, f1_i], or the C numbers f0 alone. So - div(k grad u) = f is the row [-f, k grad u]. None: no integral over cells (estimator|None, default null).
%     cell_type: The cell, as in assemble_matrix. None reads it from the shapes of points and cells; quadrilaterals in space are named (str|None, default null).
%     degree: The degree of the element: 1, 2 or, on intervals, triangles and tetrahedra, 3 (int, default 1).
%     block_size: The components of u, up to 8 (int, default 1).
%     element: 'Lagrange': neighbours share the nodes on their common facet, u is continuous. 'DG': every cell has nodes of its own, node k of cell e the number e * (nodes a cell) + k, and only interior_program ties the cells together (str, default "Lagrange").
%     fields_on: Whether the rows of fields are the cells' or the nodes'. None reads it from their number, and is refused in words for a mesh with as many cells as nodes (str|None, default null).
%     boundary_program: The form over the facets with the tag: as program, and between grad u and the fields it takes the outward unit normal (dim) and the height of the cell over the facet (one number; what a penalty is divided by). A flux g that leaves through the boundary is the answer g (estimator|None, default null).
%     tag: The facets that count: those whose number in facet_tags is this one. None: every facet given (int|None, default null).
%     interior_program: The form over every facet between two cells, for a discontinuous Galerkin method or a penalty on jumps: its program takes the point, u and grad u on the + side, u and grad u on the - side, the unit normal out of the + side, the lesser of the two heights over the facet, the given fields on the + side and on the - side, and args; it answers the coefficients of the + side's test function, C rows as program's, and then those of the - side's. The + side is the cell listed first (estimator|None, default null).
%     quadrature_degree: The polynomial degree the rule integrates exactly, up to 30. None: for elements of degree k, 2 k + 1 on a simplex and 2 k + 2 in each variable on a quadrilateral or hexahedron, and two more with geometry. A program of a high power of u asks for more (int|None, default null).
%     linear_solver: How a step's system is solved: 'sparse' assembles the Jacobian and factors it in float64; the others iterate on its products, made by the programs' derivatives without a matrix. 'cg' needs a symmetric positive definite Jacobian, 'minres' a symmetric one, as the named solvers of sparse.linalg do (str, default "sparse").
%     preconditioner: What an iteration is preconditioned by: 'jacobi', the inverse of the Jacobian's diagonal; 'ilu', an incomplete factorization of it assembled; 'sparse', a complete one, of use with preconditioner_program (str|None, default null).
%     preconditioner_program: A second form over the cells, of program's inputs and answers, whose Jacobian is assembled and used by preconditioner in the place of the first's. Of a mixed space it is where the blocks are stated: for Stokes' equations [[0, grad u], [p, 0]], the velocity's Laplacian and the pressure's mass matrix, with 'minres' and preconditioner='sparse' (estimator|None, default null).
%     rtol: The residual's 2-norm at the end, in parts of its norm at the start (float, default 1e-06).
%     atol: The same norm in absolute terms: the iteration ends at the larger of the two bounds (float, default 0.0).
%     xtol: It ends too where a whole Newton step is at most this part of u: below about 1e-7, or 1e-16 with dtype='float64', a step is rounding. In float64 give a smaller rtol and xtol where more digits are wanted (float, default 1e-06).
%     maxiter: The most Newton steps (int, default 50).
%     linear_rtol: The relative residual an iteration ends at, as rtol of sparse.linalg's solvers; not read by 'sparse'. An iteration runs in float32, with dtype='float64' too: 1e-6 is then the least one ends at. What it leaves of the float64 system Newton's next step takes in solve, and in solve_vjp further iterations, until the rest is rounding; where they stop before that, solve_vjp raises RuntimeError (float, default 1e-05).
%     linear_maxiter: The most iterations of one linear system ('gmres' starts again every 50); not read by 'sparse' (int, default 1000).
%     dtype: The precision the real numbers are read, the programs evaluated and the answers given in: None is 'float32'; 'float64' gives the same bits on every device too (str|None, default null).
%     device: Where the computation runs: None uses this library's device; another device is refused naming the library that serves it (str|None, default null).
%   Outputs, in this order: u, residual_norm, nit, success, message
%     u: The solution, one number an unknown.
%     residual_norm: The 2-norm of the residual over the unknowns that are not held.
%     nit: Newton's steps.
%     success: Whether one of the bounds was met.
%     message: Why the iteration ended.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('fem.solve'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('fem.solve', entry.spec, varargin{:});
end
