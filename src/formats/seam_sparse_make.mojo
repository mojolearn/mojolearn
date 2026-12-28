# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE MATRIX PUT IN A FORMAT, HANDED OUT (lane w1046, 2026-12-28): formats/sparse_make_entry.mojo `sparse_formatted`, the
sparse constructors' one conversion, for datasets.make_sparse_spd_matrix (randstreams/datasets_fn_entry.mojo), whose unit holds
no conversion.

In the single library this is the direct call, inlined. A split build stages capi/split/front/formats/seam_sparse_make.mojo
over this file: the same name, one call of the constructors' unit (capi/split/unit_sparsemake.mojo answers
SEAM_SPARSE_FORMATTED).

COST (Care): once per call that asks for csc, coo, dia or bsr; the conversion's own steps run inside the callee."""
# the id the split form and the constructors' unit use (imported here too so tools/ops/capi_split.py's staging walk
# stages it)
from core.seam_ids_u3 import SEAM_SPARSE_FORMATTED
from formats.sparse_make_entry import sparse_formatted


@always_inline
def seam_sparse_formatted(descriptor: Int, rows: Int, cols: Int, format: Int) raises -> Int:
    """The RESULT handle of the matrix in `format` (formats/sparse_make_run.mojo SP_*); the caller keeps the descriptor and the
    arrays it names past the call."""
    return sparse_formatted(descriptor, rows, cols, format)
