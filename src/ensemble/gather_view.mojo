# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE x_trees GLUE'S ROW AND COLUMN GATHER OVER VIEWS (lane w1001): `xt_gather_f32` takes four addresses, so every caller
took its lists' addresses and had to name each list again after the call, or a list's last use before the gather freed it.
Here the row and column numbers are views and the destination is the list itself: the borrows hold them for the call, and
the addresses are taken in this one place.

The source stays an address: X or y as the member call carries it, host words or a hand-off slot. A second form takes the
row numbers as an address, for the ones a member call carries (a row index, a fold's rows).

CARE: inlined; the glue call is the one the callers made, with nothing before or after it."""
from core.entry_table import EntryRef
from xtrees.glue_calls import xt_gather_f32


@always_inline
def gather_view_f32(glue: EntryRef, src: Int, src_rows: Int, src_cols: Int, rows: Span[Int32, _], n_rows: Int,
                    cols: Span[Int32, _], n_cols: Int, mut dst: List[Float32]) raises:
    """dst[i, j] = src[rows[i], cols[j]] for the first `n_rows` of `rows` and `n_cols` of `cols`, of the row-major
    src_rows x src_cols float32 words at `src`; `dst` holds at least n_rows x n_cols words."""
    _ = xt_gather_f32(glue, src, Int(rows.unsafe_ptr()), Int(cols.unsafe_ptr()), Int(dst.unsafe_ptr()), src_rows, src_cols,
                      n_rows, n_cols)


@always_inline
def gather_view_f32(glue: EntryRef, src: Int, src_rows: Int, src_cols: Int, rows_at: Int, n_rows: Int,
                    cols: Span[Int32, _], n_cols: Int, mut dst: List[Float32]) raises:
    """`gather_view_f32` of the `n_rows` int32 row numbers at `rows_at`."""
    _ = xt_gather_f32(glue, src, rows_at, Int(cols.unsafe_ptr()), Int(dst.unsafe_ptr()), src_rows, src_cols, n_rows,
                      n_cols)
