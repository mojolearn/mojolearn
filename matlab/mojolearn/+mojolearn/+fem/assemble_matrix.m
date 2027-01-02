function varargout = assemble_matrix(varargin)
%ASSEMBLE_MATRIX  The matrix of a bilinear form over a mesh, a csr SparseMatrix, assembled on the device, a cell a thread: 'mass', the integral of c u v; 'stiffness', of c grad u . grad v; 'advection', of c (velocity . grad u) v; 'elasticity', of lmbda div u div v + 2 mu eps(u) : eps(v) for a displacement of dim components (mu is coefficient); 'robin', the integral of c u v over the facets with the tag. c is coefficient (one number, one a cell or one a vertex), times program's value at the point where one is given. Entry (i, j) pairs the test function of unknown i with the trial function of unknown j. Every form of one mesh and element has the same stored pattern (an entry for every two unknowns that share a cell, zeros kept), so two matrices are added by adding their data. The entries that meet in one place are added in the order of the cells, in float64, and rounded once to dtype: the same bits on the CPU and on every GPU. In a recording mojolearn.ops Session data carries gradients with respect to coefficient, lmbda, velocity, points and args (fem.assemble_vjp). Raises ValueError for a cell of no or of negative volume. Example: assemble_matrix('stiffness', [[0], [1], [2]], [[0, 1], [1, 2]]) is [[1, -1, 0], [-1, 2, -1], [0, -1, 1]].
%   [format, shape, nnz, data, indices, indptr, row, col, offsets] = mojolearn.fem.assemble_matrix(form, points, cells, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     points: an array (F32/F64). The vertices' coordinates, (N, dim): dim 1, 2 or 3. (N,) for points on a line.
%     cells: an array (I32). The vertices of every cell, (E, 2) intervals, (E, 3) triangles, (E, 4) quadrilaterals or tetrahedra, (E, 8) hexahedra. A quadrilateral's and a hexahedron's vertices are in the order of the tensor product: (0, 0), (1, 0), (0, 1), (1, 1), then the same with z = 1.
%     dofmap: an array (I32), optional. The nodes of the element on every cell, (E, nodes a cell), as function_space answers it. None: the cells' vertices for degree 1; for degree 2 the nodes are numbered again in this call, the same as function_space numbers them.
%     coefficient: an array (F32/F64), optional. The coefficient of the form: one number, one a cell (E,), or one a vertex (N,), which is interpolated inside a cell. For 'elasticity' it is the shear modulus mu; for 'source' and 'neumann' it is the density itself, with block_size numbers a place for a vector unknown: (block_size,), (E, block_size) or (N, block_size). None is 1.
%     velocity: an array (F32/F64), optional. The velocity of 'advection': (dim,) for all the mesh, (E, dim) a cell, or (N, dim) a vertex.
%     lmbda: an array (F32/F64), optional. Lame's first parameter of 'elasticity': one number, one a cell or one a vertex. None is 1.
%     args: an array (F32/F64), optional. The numbers of program's inputs after the point, in their order.
%     facets: an array (I32), optional. The vertices of facets of the boundary, a row a facet: one vertex (intervals), two (triangles and quadrilaterals), three (tetrahedra) or four (hexahedra; in the order of the tensor product, the first opposite the last), as create_mesh and the generators answer them.
%     facet_tags: an array (I32), optional. One whole number a facet, which names the part of the boundary it belongs to.
%     form: The bilinear form: 'mass', 'stiffness', 'advection', 'elasticity' or 'robin' (str, required).
%     cell_type: The cell: 'interval', 'triangle', 'quadrilateral', 'tetrahedron' or 'hexahedron'. None reads it from the shapes of points and cells, which name one cell alone (str|None, default null).
%     degree: The degree of the Lagrange element: 1 (a node a vertex), 2 (also a node on every edge, on every face of a hexahedron and inside a quadrilateral and a hexahedron) or, on intervals, triangles and tetrahedra, 3 (two nodes on every edge, one inside every triangle and on every face of a tetrahedron) (int, default 1).
%     block_size: The unknowns of one node, up to 8: unknown number is node * block_size + component. 'elasticity' has dim, whatever is given (int, default 1).
%     coefficient_on: Whether coefficient, lmbda and velocity hold a number a cell ('cells') or a vertex ('vertices'). None reads it from their length, and is refused in words for a mesh with as many cells as vertices (str|None, default null).
%     program: A coefficient given as a function of the place: a UserObjective whose saved program takes a point (dim values) and args' numbers and answers one number. It is evaluated at every quadrature point and multiplies the form beside coefficient (estimator|None, default null).
%     tag: The facets that count: those whose number in facet_tags is this one. None: every facet given (int|None, default null).
%     quadrature_degree: The polynomial degree the rule integrates exactly, up to 30. None: twice the element's degree on a simplex and one more on a quadrilateral or hexahedron, and one more where a coefficient by vertices raises the form's degree above that. Every form is then integrated exactly on simplices, parallelograms and parallelepipeds; on other quadrilaterals and hexahedra, and for a program's values, the rule approximates (int|None, default null).
%     dtype: The precision the real numbers are read and answered in: None is 'float32'; 'float64' gives the same bits on every device. In a recording Session a float64 call has a float64 gradient in the arrays given as float64 tensors; dirichlet_bc's has none (str|None, default null).
%     device: Where the computation runs: None uses this library's device; another device is refused naming the library that serves it (str|None, default null).
%   Outputs, in this order: format, shape, nnz, data, indices, indptr, row, col, offsets
%     format: 'csr'.
%     shape: The rows and the columns: the unknowns, twice.
%     nnz: The stored entries.
%     data: The values, (nnz,).
%     indices: The column of each entry, ascending in a row.
%     indptr: Where each row's entries start, and the end.
%     row: Not of a csr matrix.
%     col: Not of a csr matrix.
%     offsets: Not of a csr matrix.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('fem.assemble_matrix'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('fem.assemble_matrix', entry.spec, varargin{:});
end
