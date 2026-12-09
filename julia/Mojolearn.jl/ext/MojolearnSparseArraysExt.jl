# SPDX-License-Identifier: Apache-2.0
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
# indices of Int32 / Int64 are passed by pointer, never copied; a value or index of another type is refused in words
# (the descriptor takes no strided form). Canonical form is not promised (the core makes its ascending scan): a SparseMatrixCSC built by hand
# need not be sorted.
module MojolearnSparseArraysExt

using Mojolearn
using SparseArrays: SparseMatrixCSC, nnz
using LinearAlgebra: Transpose, Adjoint

const M = Mojolearn
const _Accepted = Union{Float32,Float64,Int32,Int64}

# ABI 14 (lane adapters2; NOT_IN_CORE row 2): the sparse descriptor takes its parts by pointer and no strided form, so a
# value or index of another type is refused in words, never converted here
_values(v::Vector{T}) where {T<:_Accepted} = v
_values(v::AbstractVector) = throw(ArgumentError("a sparse matrix's values are Float32, Float64, Int32 or Int64 (got " *
                                                 "$(eltype(v))): the core's sparse descriptor takes them as they are"))
_indices(v::Vector{T}) where {T<:Union{Int32,Int64}} = v
_indices(v::AbstractVector) = throw(ArgumentError("a sparse matrix's indices are Int32 or Int64 (got $(eltype(v))): " *
                                                  "the core's sparse descriptor takes them as they are"))

function _hold(A::SparseMatrixCSC, layout::Int64, rows::Int, cols::Int)
    data = _values(A.nzval)
    rowval = _indices(A.rowval)
    colptr = _indices(A.colptr)
    d = M._Sparse(layout, rows, cols, nnz(A), Ptr{Cvoid}(pointer(data)), M._code(eltype(data)),
                  Ptr{Cvoid}(pointer(rowval)), M._code(eltype(rowval)), Ptr{Cvoid}(pointer(colptr)),
                  M._code(eltype(colptr)), M._SPARSE_ONE_BASED | M._SPARSE_COUNTED, 0, length(colptr),
                  length(rowval), length(data))
    # the arrays the descriptor points into travel with it (kept alive by the call's GC.@preserve of the hold)
    return M._SparseHold(Ref(d), (A, data, rowval, colptr))
end

# lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): the answer of a method that keeps a sparse X's form, from
# the RESULT's fields: `data` in X's stored order when the core keeps X's structure (no indices / indptr given: a
# SparseMatrixCSC on copies of X's own colptr and rowval), else the logical matrix's 0-based CSR (indptr rows + 1,
# indices the columns), which is the CSC of its transpose (one conversion to 1-based indices, one transpose copy).
_field(fields, k::Symbol) = fields isa NamedTuple && haskey(fields, k) ? getfield(fields, k) : nothing

function _answer(A::SparseMatrixCSC, fields, transposed::Bool)
    data = Vector{Float64}(something(_field(fields, :data), Float64[]))
    indptr = _field(fields, :indptr)
    indices = _field(fields, :indices)
    if indptr === nothing || indices === nothing
        B = SparseMatrixCSC(size(A, 1), size(A, 2), copy(A.colptr), copy(A.rowval), data)
        return transposed ? copy(transpose(B)) : B
    end
    shape = _field(fields, :shape)
    rows, cols = shape === nothing ? (transposed ? (size(A, 2), size(A, 1)) : size(A)) : (Int(shape[1]), Int(shape[2]))
    T = SparseMatrixCSC(cols, rows, Vector{Int64}(indptr) .+ 1, Vector{Int64}(indices) .+ 1, data)
    return copy(transpose(T))
end

# (an answer the runtime's nested reader already made sparse: a CSR RESULT, `_csr` below)
_answer(::SparseMatrixCSC, fields::SparseMatrixCSC, ::Bool) = fields

# ABI 15 (lane adapters-thin, K1 / K4): a RESULT of MOJOLEARN_RESULT_FORM_CSR (a "csr" container attribute, a sparse
# answer): data, indices, indptr (0-based CSR of the logical matrix) and shape, as Julia's SparseMatrixCSC (the CSC of
# its transpose, one conversion to 1-based indices, one transpose copy, as `_answer`). Set as the runtime's CSR maker.
function _csr(fields)
    fields isa NamedTuple || return fields
    data = Vector{Float64}(something(_field(fields, :data), Float64[]))
    indptr, indices, shape = _field(fields, :indptr), _field(fields, :indices), _field(fields, :shape)
    (indptr === nothing || indices === nothing || shape === nothing) && return fields
    T = SparseMatrixCSC(Int(shape[2]), Int(shape[1]), Vector{Int64}(vec(indptr)) .+ 1,
                        Vector{Int64}(vec(indices)) .+ 1, data)
    return copy(transpose(T))
end

__init__() = (M._CSR_ANSWER[] = _csr)

M._sparse_answer(A::SparseMatrixCSC, fields) = _answer(A, fields, false)
M._sparse_answer(A::Transpose{<:Real,<:SparseMatrixCSC}, fields) = _answer(parent(A), fields, true)
M._sparse_answer(A::Adjoint{<:Real,<:SparseMatrixCSC}, fields) = _answer(parent(A), fields, true)

M._sparse_descriptor(A::SparseMatrixCSC) = _hold(A, M._SPARSE_CSC, size(A, 1), size(A, 2))
M._sparse_descriptor(A::Transpose{<:Real,<:SparseMatrixCSC}) = _hold(parent(A), M._SPARSE_CSR, size(A, 1), size(A, 2))
M._sparse_descriptor(A::Adjoint{<:Real,<:SparseMatrixCSC}) = _hold(parent(A), M._SPARSE_CSR, size(A, 1), size(A, 2))

end # module MojolearnSparseArraysExt
