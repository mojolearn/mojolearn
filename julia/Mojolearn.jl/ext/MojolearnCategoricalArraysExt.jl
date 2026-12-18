# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# MojolearnCategoricalArraysExt: a CategoricalArrays column of a table X (lane forms-c, ABI 15; capi/mojolearn_core.h
# "A TABLE X", MOJOLEARN_COLUMN_CODES). Loaded by Julia only when CategoricalArrays is loaded too (a weak dependency:
# Mojolearn itself depends on nothing but Libdl and Dates). It adds one method to the runtime's `_codes_of`
# (src/runtime.jl `_table_arg`), asked for every column of a table: a CategoricalVector answers its refs and its levels,
# which the runtime lends as one CODES piece.
#
#   refs     the codes AS THE ARRAY HOLDS THEM (unsigned, UInt32 by default): level i is code i, 0 is missing
#            (MOJOLEARN_COLUMN_ONE_BASED; the core reads them so, no code is shifted or copied here)
#   levels   the categories in code order (the pool's own vector), one category piece of the CODES piece
#
# A view or a SubArray of a CategoricalArray is not a CategoricalVector: its elements are CategoricalValues, cells
# the core refuses in words (pass the array itself, or `String.(v)`).
module MojolearnCategoricalArraysExt

using Mojolearn
using CategoricalArrays: CategoricalVector, levels

const M = Mojolearn

M._codes_of(A::CategoricalVector) = (A.refs, levels(A))

end # module MojolearnCategoricalArraysExt
