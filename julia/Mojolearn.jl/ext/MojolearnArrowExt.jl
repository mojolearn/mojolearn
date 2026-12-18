# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# MojolearnArrowExt: an Arrow.jl dictionary-encoded column of a table X (lane caps2-adapt, item 2; capi/mojolearn_core.h
# "A TABLE X", MOJOLEARN_COLUMN_CODES). Loaded by Julia only when Arrow is loaded too (a weak dependency). It adds one
# method to the runtime's `_codes_of` (src/runtime.jl `_table_arg`), asked for every column of a table (a NamedTuple:
# `Tables.columntable(Arrow.Table(...))`): a DictEncoded column without missing values answers
#
#   refs     its indices AS ARROW HOLDS THEM (signed, counting from 0: flags 0, the CODES default; lent by pointer)
#   levels   the dictionary in code order (the encoding's own values), the CODES piece's one category piece
#   flags    0 (codes from 0)
#
# so the column goes to the core as the table column it is: number levels are read as those numbers by every family
# and text levels are categories (GradientBoosting's cat_features), the core's rule. Was: a DictEncoded column of numbers
# laid out here by `collect` (src/runtime.jl `_describe`), one of text read cell by cell. A column that may hold
# `missing` keeps the cells route (`nothing` here): its indices at a missing row are not a code the core can read.
module MojolearnArrowExt

using Mojolearn
using Arrow

const M = Mojolearn

function M._codes_of(A::Arrow.DictEncoded)
    Missing <: eltype(A) && return nothing
    return (A.indices, A.encoding.data, Int64(0))
end

end # module MojolearnArrowExt
