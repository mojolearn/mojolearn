% SPDX-License-Identifier: Apache-2.0
%
% sparse_tensor.m: a sparse matrix whose parts are tensors of an ops Session, hand-written runtime part of the MATLAB
% adapter (lane w885).
function A = sparse_tensor(data, indices, indptr, shape, format)
%SPARSE_TENSOR  A sparse matrix whose parts are tensors of a Session, by the names of SciPy's parts.
%   A = mojolearn.sparse_tensor(data, indices, indptr, shape) is a CSR matrix; with a fifth argument 'csc' a CSC one, with
%   'coo' one whose indices are the columns and indptr the rows. shape is [rows columns], or a tensor holding them. A
%   session's function takes it where its reference takes a sparse matrix, and answers one: A('data') is its values. Rows
%   and columns count from 0.
%
%   x = s.function_('sparse.linalg.spsolve', mojolearn.sparse_tensor(data, indices, indptr, [3 3]), b);
    if nargin < 5
        format = 'csr';
    end
    parts = {'indices', 'indptr'};
    if strcmp(format, 'coo')
        parts = {'col', 'row'};
    end
    A = containers.Map({'@sparse', 'data', parts{1}, parts{2}, 'shape'}, {format, data, indices, indptr, shape}, ...
                       'UniformValues', false);
end
