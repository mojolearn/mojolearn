function varargout = spilu(varargin)
%SPILU  Incomplete sparse LU factorization of a square A (scipy.sparse.linalg.spilu): splu with small entries left out, an approximate inverse for preconditioning. Returns the SuperLU result splu returns; splu_solve applies it. drop_rule says what is dropped once a column is finished: 'basic' a multiplier below drop_tol and an entry of U below drop_tol times the largest entry of its column of A; 'area' (or 'prows' or 'column') then all but the largest entries, so that L and U hold, beside their diagonals, at most fill_factor times A's entries, which bounds the working storage too: a column's fill is never stored. A drop_rule with none of these words bounds nothing, and a warning says so when the factors hold more. The columns are taken level by level of the elimination tree, those of a level at once on the device, in float64 arithmetic on every device, so the same bits come out on the CPU and on every GPU. Differences from SciPy: the words of drop_rule are SciPy's and what each drops is this library's own rule, modelled on SuperLU's, whose columns are taken one at a time and dropped by groups, so the entries kept can differ from SciPy's; L and U are CSR. Raises RuntimeError when a pivot is zero, 'Factor is exactly singular', and ValueError for an A that is not square or a drop_rule with another word. Example: spilu([[4, 1], [0.0004, 2]], drop_tol=0.01, permc_spec='NATURAL') has L = [[1, 0], [0, 1]] and U = [[4, 1], [0, 2]].
%   [L, U, perm_r, perm_c, shape, nnz, execution] = mojolearn.sparse.linalg.spilu(A, drop_tol, fill_factor, drop_rule, permc_spec, diag_pivot_thresh, relax, panel_size, options, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     A: an array (F32/F64). The matrix: a CSR, CSC or COO matrix, or a dense array (its nonzeros are taken). Repeated entries are summed.
%     drop_tol: The relative size below which an entry is dropped, 0 to 1 (None: 1e-4) (float|None, default null).
%     fill_factor: The most entries L and U hold beside their diagonals, as a multiple of A's, at least 1 (None: 10). The drop rules 'prows', 'column', 'area' and 'secondary' apply it, and then it is never passed; without one of them a warning says when the factors hold more (float|None, default null).
%     drop_rule: The rules' words between commas, in any order and case (None: 'basic,area'). 'basic': drop by drop_tol. What bounds a column's entries by fill_factor, the first given of 'prows' (every column alike), 'column' (by the column's own entries of A) and 'area' (by all of A's entries so far, less what L and U already hold); 'secondary' is all three. 'dynamic': the tolerance doubles while the factors hold more than 'area' allows. 'interp': the cut among a column's entries is interpolated between the largest and the least, not ranked; where that would keep more than the column's share, the rank cuts (str|None, default null).
%     permc_spec: The order the columns are eliminated in, which decides the fill: 'NATURAL' as they are, 'MMD_ATA' and 'MMD_AT_PLUS_A' minimum degree on the graph of A^T A or of A^T + A, 'COLAMD' column approximate minimum degree. None (SciPy: 'COLAMD') is COLAMD's order too, unless its elimination tree is deep, as a tridiagonal or banded matrix makes it, and an order with a shallow tree costs less: then that one, whose solve takes about log N rounds of independent work instead of N. The choice reads A's structure alone and is the same on every device. An incomplete factorization always takes COLAMD's under None (str|None, default null).
%     diag_pivot_thresh: The diagonal entry is the pivot when its magnitude is at least this times the column's largest, 0 to 1. None is 1 for splu (partial pivoting) and 0.1 for spilu; 0 takes the diagonal unless it is zero (float|None, default null).
%     relax: SuperLU's grouping of columns for speed. An incomplete factorization here takes every column by itself, so the value changes nothing (int|None, default null).
%     panel_size: SuperLU's count of columns taken together for speed; as relax, the value changes nothing here (int|None, default null).
%     options: SuperLU's options by name, which win over the keywords, as in SciPy: ColPerm, DiagPivotThresh, Relax, PanelSize, SymmetricMode (True: perm_c is the ordering itself, not regrouped by its elimination tree), and for spilu ILU_DropRule, ILU_DropTol, ILU_FillFactor and ILU_MILU ('SMILU_1', 'SMILU_2' or 'SMILU_3' add what is dropped to the diagonal). Equil, IterRefine, Trans, RowPerm, ConditionNumber, PivotGrowth, PrintStat, ReplaceTinyPivot, SolveInitialized, RefineInitialized, ILU_Norm and ILU_FillTol are taken and change nothing: they belong to SuperLU's solve drivers, or to steps this factorization does not take (dict|None, default null).
%     device: Where the computation runs: None uses this library's device; another device is refused naming the library that serves it (str|None, default null).
%   Outputs, in this order: L, U, perm_r, perm_c, shape, nnz, execution
%     L: The unit lower triangular factor, a CSR matrix.
%     U: The upper triangular factor, a CSR matrix.
%     perm_r: The row of L U that holds each row of A, (N,).
%     perm_c: The column of L U that holds each column of A, (N,).
%     shape: (N, N).
%     nnz: The number of entries of L and U.
%     execution: Three integers about where the work was done (not SciPy's): 1, every number was computed on the device asked for; 1, the column ordering and the elimination tree, which read the structure and no value, were made on the host's cores; the levels of the tree, each a round of independent work.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent spec;
if isempty(spec)
    entry = mojolearn.internal.ml_function_spec('sparse.linalg.spilu');
    spec = entry.spec;
end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('sparse.linalg.spilu', spec, varargin{:});
end
