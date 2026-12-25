# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# MojolearnSparseArraysExt: Julia's standard sparse matrix (SparseArrays, a stdlib) as an X the core reads sparse (ABI 10,
# decision (g); capi/mojolearn_core.h `mojolearn_sparse`). Loaded by Julia only when SparseArrays is loaded too (an
# optional integration: Mojolearn itself depends on nothing but Libdl). It adds one method to the runtime's
# `_sparse_descriptor` (src/runtime.jl), asked for every X: a method whose inputs carry MOJOLEARN_INPUT_SPARSE takes
# it sparse, every other with MOJOLEARN_SPARSE_DENSIFY (ABI 14: the core makes it dense, never this package).
#
#   SparseMatrixCSC A                 MOJOLEARN_SPARSE_CSC of A: pointers A.colptr (cols + 1), indices A.rowval
#   transpose(A) / adjoint(A) (real)  MOJOLEARN_SPARSE_CSR of the logical matrix A': pointers and indices the same
#                                     arrays (the CSC arrays of A are the CSR arrays of its transpose)
#
# Indices and pointers count from 1 (MOJOLEARN_SPARSE_ONE_BASED). ABI 15: the descriptor carries the three arrays'
# lengths (MOJOLEARN_SPARSE_COUNTED), so the core refuses a hand-built matrix whose arrays are short in words. Values of Float32 / Float64 / Int32 / Int64 and
# indices of Int32 / Int64 are passed by pointer, never copied; a matrix with a value or index of another type gives its
# parts described (MOJOLEARN_SPARSE_STRIDED_PARTS) and the core converts them once. Canonical form is not promised (the core makes its ascending scan): a SparseMatrixCSC built by hand
# need not be sorted.
module MojolearnSparseArraysExt

using Mojolearn
using SparseArrays: SparseMatrixCSC, nnz, spzeros
using LinearAlgebra: Transpose, Adjoint

const M = Mojolearn
const _Accepted = Union{Float32,Float64,Int32,Int64}

# Parts of the types above go by pointer as they are. Lane del-g2 (core12, MOJOLEARN_SPARSE_STRIDED_PARTS): a matrix
# with a value or index of another type gives its three parts as rank-1 strided descriptors (`M._describe`) and the
# core admits each once (deleted: the two refusals here, `_values` / `_indices`).
function _hold(A::SparseMatrixCSC, layout::Int64, rows::Int, cols::Int)
    data, rowval, colptr = A.nzval, A.rowval, A.colptr
    if !(data isa Vector{<:_Accepted} && rowval isa Vector{<:Union{Int32,Int64}} &&
         colptr isa Vector{<:Union{Int32,Int64}})
        dd, di, dp = M._describe(data, "X"), M._describe(rowval, "X"), M._describe(colptr, "X")
        d = M._Sparse(layout, rows, cols, nnz(A), M._data_ptr(dd), Int64(0), M._data_ptr(di), Int64(0),
                      M._data_ptr(dp), Int64(0), M._SPARSE_ONE_BASED | M._SPARSE_COUNTED | M._SPARSE_STRIDED_PARTS,
                      0, length(colptr), length(rowval), length(data))
        # the descriptors and the arrays they point into travel with it
        return M._SparseHold(Ref(d), (A, dd, di, dp))
    end
    d = M._Sparse(layout, rows, cols, nnz(A), Ptr{Cvoid}(pointer(data)), M._code(eltype(data)),
                  Ptr{Cvoid}(pointer(rowval)), M._code(eltype(rowval)), Ptr{Cvoid}(pointer(colptr)),
                  M._code(eltype(colptr)), M._SPARSE_ONE_BASED | M._SPARSE_COUNTED, 0, length(colptr),
                  length(rowval), length(data))
    # the arrays the descriptor points into travel with it (kept alive by the call's GC.@preserve of the hold)
    return M._SparseHold(Ref(d), (A, data, rowval, colptr))
end

# lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): the answer of a method that keeps a sparse X's form, from
# the RESULT's fields: `data` in X's stored order when the core keeps X's structure (no indices / indptr given: X's own
# colptr and rowval, the structure `_hold` lent), else the logical matrix's 0-based CSR (indptr rows + 1, indices the
# columns). Either is described as it is and written by the core into the three arrays of a new SparseMatrixCSC
# (mojolearn_sparse_write; lane w712, deleted: the shift of the indices, the widening of the values and the transpose
# here, up to five copies). A matrix of X's structure keeps X's index type.
_field(fields, k::Symbol) = fields isa NamedTuple && haskey(fields, k) ? getfield(fields, k) : nothing

function _answer(A::SparseMatrixCSC, fields, transposed::Bool)
    data = something(_field(fields, :data), Float64[])
    pointers, indices, shape = _field(fields, :indptr), _field(fields, :indices), _field(fields, :shape)
    layout, base, Ti, n = M._SPARSE_CSR, Int64(0), Int64, length(data)
    if pointers === nothing || indices === nothing
        # (a SparseMatrixCSC's rowval may be longer than its stored entries)
        pointers, indices, shape = A.colptr, view(A.rowval, 1:n), nothing
        layout, base = transposed ? M._SPARSE_CSR : M._SPARSE_CSC, M._SPARSE_ONE_BASED
        eltype(indices) <: Union{Int32,Int64} && (Ti = eltype(indices))
    end
    rows, cols = shape === nothing ? (transposed ? (size(A, 2), size(A, 1)) : size(A)) : (Int(shape[1]), Int(shape[2]))
    dd, di, dp = M._describe(data, "data"), M._describe(indices, "indices"), M._describe(pointers, "indptr")
    colptr, rowval, nzval = Vector{Ti}(undef, cols + 1), Vector{Ti}(undef, n), Vector{Float64}(undef, n)
    GC.@preserve dd di dp colptr rowval nzval begin
        src = M._Sparse(layout, rows, cols, n, M._data_ptr(dd), Int64(0), M._data_ptr(di), Int64(0),
                        M._data_ptr(dp), Int64(0), base | M._SPARSE_STRIDED_PARTS, 0, 0, 0, 0)
        dst = M._Sparse(M._SPARSE_CSC, rows, cols, n, M._data_ptr(nzval), M._code(Float64), M._data_ptr(rowval),
                        M._code(Ti), M._data_ptr(colptr), M._code(Ti), M._SPARSE_ONE_BASED, 0, 0, 0, 0)
        M._sparse_write(src, dst)
    end
    return SparseMatrixCSC(rows, cols, colptr, rowval, nzval)
end

# (thin2-g2: deleted `_csr`, the CSR container attribute's SparseMatrixCSC maker, and the `_answer` method for an answer
# already made sparse: a "csr" container attribute is again the Vector of its three arrays, src/runtime.jl `_csr_items`)

# A method's CSR answer of any X (its four fields are always given: the matrix here stands for no structure of X's)
M._csr_answer(::Val{:csr}, fields::NamedTuple) = _answer(spzeros(0, 0), fields, false)

M._sparse_answer(A::SparseMatrixCSC, fields) = _answer(A, fields, false)
M._sparse_answer(A::Transpose{<:Real,<:SparseMatrixCSC}, fields) = _answer(parent(A), fields, true)
M._sparse_answer(A::Adjoint{<:Real,<:SparseMatrixCSC}, fields) = _answer(parent(A), fields, true)

M._sparse_descriptor(A::SparseMatrixCSC) = _hold(A, M._SPARSE_CSC, size(A, 1), size(A, 2))
M._sparse_descriptor(A::Transpose{<:Real,<:SparseMatrixCSC}) = _hold(parent(A), M._SPARSE_CSR, size(A, 1), size(A, 2))
M._sparse_descriptor(A::Adjoint{<:Real,<:SparseMatrixCSC}) = _hold(parent(A), M._SPARSE_CSR, size(A, 1), size(A, 2))

end # module MojolearnSparseArraysExt
