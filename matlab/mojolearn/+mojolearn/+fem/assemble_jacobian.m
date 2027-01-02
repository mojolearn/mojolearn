function varargout = assemble_jacobian(varargin)
%ASSEMBLE_JACOBIAN  The derivative of assemble_residual's R in u, a csr SparseMatrix: entry (i, j) is dR_i / du_j. No derivative is written by hand: the slopes of f0 and f1 in u and grad u are the programs' own, one tangent sweep a number, exact but for rounding, and the sparse matrix is assembled from them in the pattern of the mesh (an entry for every two unknowns that share a cell, and with interior_program for every two of neighbouring cells; zeros kept). The arguments are assemble_residual's. It is what a Newton step solves with; of a linear form it is the form's matrix, whatever u. Example: for the program [0, u du/dx] on the one interval [0, 1] at u = [1, 3] it is [[1, -3], [-1, 3]].
%   [format, shape, nnz, data, indices, indptr, row, col, offsets] = mojolearn.fem.assemble_jacobian(program, u, points, cells, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     u: an array (F32/F64). The solution's numbers, one an unknown, in any shape of that many: unknown number is node * block_size + component, field after field of a mixed space.
%     points: an array (F32/F64). The vertices' coordinates, (N, dim): dim 1, 2 or 3; (N,) for points on a line. With more coordinates than a cell has dimensions (intervals in the plane or in space, triangles and quadrilaterals in space) the mesh is a curve or a surface, and the gradients are those along it.
%     cells: an array (I32). The vertices of every cell, as in assemble_matrix.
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
%     dtype: The precision the real numbers are read, the programs evaluated and the answers given in: None is 'float32'; 'float64' gives the same bits on every device too (str|None, default null).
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
if isempty(entry), entry = mojolearn.internal.ml_function_spec('fem.assemble_jacobian'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('fem.assemble_jacobian', entry.spec, varargin{:});
end
