function varargout = parafac(varargin)
%PARAFAC  CANDECOMP/PARAFAC decomposition by alternating least squares (tensorly.decomposition.parafac): R components, each a weight times the outer product of one column of every factor, whose sum is near the tensor. Returns weights (R,) and factors, a list of (I_n, R), and with return_errors the errors. The order and the signs are fixed: components by descending size, the largest entry of every column positive but in the first factor. In Python the answer is a tuple (weights, factors) with the attribute errors and the method to_tensor. In a recording mojolearn.ops Session weights and factors carry gradients to the tensor where the sweeps have come to rest, without mask and fixed_modes, for a rank times the sum of the tensor's extents of at most 4096. Differences from TensorLy: whether to end is looked at every 8 sweeps, by the error of the last two; without normalize_factors a component's size is shared equally by the factors; factors to begin with are init_factors; results are float32. Raises ValueError for a tensor of zeros or fewer than two modes. Example: the tensor [[3, 4], [6, 8]] at rank 1 with normalize_factors=True has the weight 11.1803 and the factors (0.4472, 0.8944) and (0.6, 0.8).
%   [weights, factors, errors, sparse_component] = mojolearn.tensor.parafac(tensor, rank, n_iter_max, init, svd, normalize_factors, orthogonalise, tol, random_state, verbose, return_errors, sparsity, l2_reg, mask, cvg_criterion, fixed_modes, svd_mask_repeats, linesearch, callback, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     tensor: an array (F32). The tensor, of 1 to 8 modes (axes).
%     mask: an array (F32), optional. An array of the tensor's shape, 1 (or True) where a value is known and 0 where it is missing. Missing values are filled from the model at the start of each sweep.
%     init_factors: an array (F32), optional, or a cell of them. The factors the first sweep begins with, one a mode, in the place of init's. (TensorLy takes them as init.)
%     rank: The number of components R (int, required).
%     n_iter_max: The most sweeps over the modes (int, default 100).
%     init: How the first factors are made: 'svd', the leading left singular vectors of every unfolding, or 'random', numbers of random_state's stream. init_factors gives your own (str, default "svd").
%     svd: How singular vectors are found: those of init='svd', in every sweep of tucker and partial_tucker, and in every split of a tensor train or ring. 'truncated_svd': linalg.svd's leading ones. 'symeig_svd': the eigenvectors of the unfolding times its transpose, cheaper where the mode is short, and half the digits for the small ones. 'randomized_svd': from a range found by drawn columns, five more than the rank, and two power rounds (Halko, Martinsson and Tropp 2011); the draws are random_state's, or where there is none the fixed seed 0's (str, default "truncated_svd").
%     normalize_factors: True: every column of a factor has length 1 and the sizes are in the weights. False: the weights are ones and every factor has an equal share of each component's size (bool, default false).
%     orthogonalise: Begin a sweep with orthonormal factors (those with as many rows as components): a number, that many first sweeps; True, all of them (bool|int, default false).
%     tol: The iteration ends when the relative error of two sweeps differs by less. It is looked at every 8 sweeps by the CP fits and every 4 by the Tucker ones (float, default 1e-08).
%     random_state: The seed of the random numbers, the same numbers on the CPU and on every GPU; None is the fixed seed 0. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     verbose: Accepted for TensorLy's callers: nothing is printed, whatever it says (int|bool, default 0).
%     return_errors: Also answer the relative error |tensor - model| / |tensor| after every sweep (bool, default false).
%     sparsity: The tensor is taken for the sum of the components and a sparse tensor: how many numbers of that one are not 0, a whole number, or what share of them, a float above 0 and at most 1. They stand where the tensor is farthest from the components, and each sweep fits the components to what is left. It is answered as sparse_component. None: no sparse tensor (int|float|None, default null).
%     l2_reg: The weight of the factors' squared sizes, added to the squared error (float|int, default 0).
%     cvg_criterion: 'abs_rec_error': end when the error's change, up or down, is below tol. 'rec_error': when its fall is, so a rise ends it too (str, default "abs_rec_error").
%     fixed_modes: The modes whose factor stays as init_factors gives it. The components then keep its order, and the last free factor has their sizes (list|tuple|None, default null).
%     svd_mask_repeats: Accepted for TensorLy's callers: the start of a fit with a mask reads the known values once, whatever it says (int, default 5).
%     linesearch: True: after every second sweep t from the sixth on, go on along the way it took, t^(1/3) times as far, and stay there where the tensor is nearer (Bro 1998). It costs two reconstructions each time and can save many sweeps of a slow fit (bool, default false).
%     callback: Must be None (None, default null).
%     device: Where the computation runs: None uses this library's device; another device is refused naming the library that serves it (str|None, default null).
%   Outputs, in this order: weights, factors, errors, sparse_component
%     weights: The size of each component, (R,), descending; ones without normalize_factors.
%     factors: The factors, (I_n, R), one a mode.
%     errors: With return_errors: the relative error after every sweep.
%     sparse_component: With sparsity: the sparse tensor beside the components, of the tensor's shape.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('tensor.parafac'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('tensor.parafac', entry.spec, varargin{:});
end
