# SPDX-License-Identifier: Apache-2.0
#
# MojolearnSparseArraysExt: Julia's standard sparse matrix (SparseArrays, a stdlib) as an X the core reads sparse (ABI 10,
# decision (g); capi/mojolearn_core.h `mojolearn_sparse`). Loaded by Julia only when SparseArrays is loaded too (an
# optional integration: Mojolearn itself depends on nothing but Libdl). It adds one method to the runtime's
# `_sparse_descriptor` (src/runtime.jl), which a method whose inputs carry MOJOLEARN_INPUT_SPARSE asks; every other
# method copies a sparse X once into a dense Matrix (the copy rule).
#
#   SparseMatrixCSC A                 MOJOLEARN_SPARSE_CSC of A: pointers A.colptr (cols + 1), indices A.rowval
#   transpose(A) / adjoint(A) (real)  MOJOLEARN_SPARSE_CSR of the logical matrix A': pointers and indices the same
#                                     arrays (the CSC arrays of A are the CSR arrays of its transpose)
#
# Indices and pointers count from 1 (MOJOLEARN_SPARSE_ONE_BASED). Values of Float32 / Float64 / Int32 / Int64 and
# indices of Int32 / Int64 are passed by pointer, never copied; a value or index of another type is copied ONCE into
# Float64 / Int64. Canonical form is not promised (the core makes its ascending scan): a SparseMatrixCSC built by hand
# need not be sorted.
module MojolearnSparseArraysExt

using Mojolearn
using SparseArrays: SparseMatrixCSC, nnz
using LinearAlgebra: Transpose, Adjoint

const M = Mojolearn
const _Accepted = Union{Float32,Float64,Int32,Int64}

_values(v::Vector{T}) where {T<:_Accepted} = v
_values(v::AbstractVector) = Vector{Float64}(v)
_indices(v::Vector{T}) where {T<:Union{Int32,Int64}} = v
_indices(v::AbstractVector) = Vector{Int64}(v)

function _hold(A::SparseMatrixCSC, layout::Int64, rows::Int, cols::Int)
    data = _values(A.nzval)
    rowval = _indices(A.rowval)
    colptr = _indices(A.colptr)
    d = M._Sparse(layout, rows, cols, nnz(A), Ptr{Cvoid}(pointer(data)), M._code(eltype(data)),
                  Ptr{Cvoid}(pointer(rowval)), M._code(eltype(rowval)), Ptr{Cvoid}(pointer(colptr)),
                  M._code(eltype(colptr)), M._SPARSE_ONE_BASED, 0)
    # the arrays the descriptor points into travel with it (kept alive by the call's GC.@preserve of the hold)
    return M._SparseHold(Ref(d), (A, data, rowval, colptr))
end

M._sparse_descriptor(A::SparseMatrixCSC) = _hold(A, M._SPARSE_CSC, size(A, 1), size(A, 2))
M._sparse_descriptor(A::Transpose{<:Real,<:SparseMatrixCSC}) = _hold(parent(A), M._SPARSE_CSR, size(A, 1), size(A, 2))
M._sparse_descriptor(A::Adjoint{<:Real,<:SparseMatrixCSC}) = _hold(parent(A), M._SPARSE_CSR, size(A, 1), size(A, 2))

end # module MojolearnSparseArraysExt
