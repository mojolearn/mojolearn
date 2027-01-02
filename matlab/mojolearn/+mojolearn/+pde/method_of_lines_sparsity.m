function varargout = method_of_lines_sparsity(varargin)
%METHOD_OF_LINES_SPARSITY  The places that the Jacobian of method_of_lines' program in y can fill, known from the stencils: a csr SparseMatrix of ones, (N, N) for N numbers of y, what integrate.solve_ivp takes as jac_sparsity, so that an implicit step costs a few sweeps of the program and a sparse factorization and no matrix of N by N numbers is made. Give it the arguments method_of_lines was given but the boundaries' values and path: values that hold at an end, moving with the time or not, are no unknowns, and a 'robin' end's coefficient is. The programs are not read, and every component of a node may depend on every component there. It is a structure, made on the host, where solve_ivp reads it. Example: for x = [0.25, 0.5, 0.75], bounds=[0, 1], boundary='dirichlet' and terms='u_xx' it is the tridiagonal pattern of seven entries; on a periodic axis every node has two neighbours and there are nine.
%   [format, shape, nnz, data, indices, indptr, row, col, offsets] = mojolearn.pde.method_of_lines_sparsity(x, y, z, program, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     x: an array (F64). The nodes' places along the first axis, (n,), rising, equally spaced or not. Read on the host.
%     y: an array (F64), optional. The nodes' places along the second axis; None: a grid of one axis. Read on the host.
%     z: an array (F64), optional. The nodes' places along the third axis. Read on the host.
%     bounds: an array (F64), optional. The two ends of every axis, (axes, 2), or (2,) for one axis. None: an axis ends at its first and last nodes, and a periodic one a step behind its last. Where a boundary's value is given ('dirichlet') its place is no node, so bounds is needed. Read on the host.
%     boundary_coefficients: an array (F64), optional. The number c of a 'robin' end, du/dn + c u = g: one number, or one for each end in boundary's order. None is 0. Read on the host.
%     program: The rate of u as a function of the terms: a UserObjective whose saved program takes the time (one number), every term of terms in its order, each at all the nodes, and then args' numbers, and answers du/dt at all the nodes. A term of u and the answer hold n_components rows of a number a node (one row: as many numbers in any shape), a place one number a node. Each node's rate is to be made of that node's numbers: what couples nodes is the terms. None: the rate is the flux's alone (estimator|None, default null).
%     terms: What program reads, by name, one or a list: 'u'; 'x', 'y', 'z', the nodes' places; 'u_' and the axes of a derivative, 'u_x', 'u_xx', 'u_xy' (at most four along one axis); 'u_x-' and 'u_x+', and so along every axis ('u_y-', 'u_z+'), the first derivative by scheme from the low side and from the high one, for an advection whose velocity is above 0 and below it; 'laplacian', the sum of the second derivatives. None is ['u'] (str|list|None, default null).
%     boundary: What holds at the ends: 'periodic'; 'dirichlet', u = g; 'neumann', du/dn = g, the derivative outward; 'robin', du/dn + c u = g, c from boundary_coefficients; 'open', nothing, the solution goes on as the polynomial through the last nodes (an outflow). One name for all ends, or a list: one name for each axis, or one for each end, x low, x high, then y's and z's. None is 'periodic' (str|list|None, default null).
%     flux: A flux f(u) whose divergence the rate loses, du/dt = program - div f: a UserObjective whose saved program takes the time, the terms of flux_terms, each (n,) or (n_components, n), and then args' numbers, and answers the flux along x at every node, then along y and z. It is taken face by face, what leaves a node entering the next, so the sum of u over equal cells changes at the ends alone. The program is run on the nodes and on the values beyond the ends, so no operation of it may name the count of the nodes (a reshape to it, a tensor of one number a node). Join the fluxes with cat along the first axis, one (n,) or (1, n) piece for each component and axis: along an axis its own pieces alone are then computed (estimator|None, default null).
%     flux_terms: What flux reads, one name or a list: 'u' and the nodes' places 'x', 'y', 'z'. None is ['u']. The flux of a diffusion is a term of program (str|list|None, default null).
%     scheme: How a flux and the terms 'u_x-' and 'u_x+' are made: 'upwind', of first order, which makes no new extremes; 'upwind3', of third order, for smooth solutions; 'weno5', Jiang and Shu's weighted essentially non-oscillatory scheme, of fifth order where the solution is smooth and without oscillations at a jump (its weights hold fourth powers of the differences between neighbours, in float32: choose units in which those of a flux stay under 1e8); 'central', a flux of the accuracy order, without a wave speed, for a flux beside a diffusion (str, default "upwind").
%     wave_speed: A number at least as large as the size of the flux's derivative in u, the fastest wave, anywhere in the solution: by it a flux is split in the part that moves up an axis and the part that moves down it. Needed by every scheme of a flux but 'central'; a larger one only smooths more (float|None, default null).
%     order: The accuracy of the centred derivatives on equally spaced nodes: 2, 4, 6 or 8 (a 'central' flux: 2, 4 or 6) (int, default 2).
%     n_components: The unknowns of a node, as the species of a reaction. The state holds them one behind another, each at all the nodes (int, default 1).
%     device: The library that answers; another device is refused naming the library that serves it. The answer is a structure, made on the host (str|None, default null).
%   Outputs, in this order: format, shape, nnz, data, indices, indptr, row, col, offsets
%     format: 'csr'.
%     shape: The rows and the columns: the numbers of y, twice.
%     nnz: The stored entries.
%     data: A 1 for each entry, (nnz,).
%     indices: The column of each entry, ascending in a row.
%     indptr: Where each row's entries start, and the end.
%     row: Not of a csr matrix.
%     col: Not of a csr matrix.
%     offsets: Not of a csr matrix.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('pde.method_of_lines_sparsity'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('pde.method_of_lines_sparsity', entry.spec, varargin{:});
end
