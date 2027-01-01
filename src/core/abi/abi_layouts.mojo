# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The layouts a few kinds take or answer beside dense rows: column-major words, a caller's arena, a table of columns, a
block of bytes, a field of four axes."""

#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PREDICT / MEMBER_OP_SCORE
#: (appended, lane typed-core-L1 wave 4): X's float32 words are COLUMN-major
#: (F order: element (r, c) at `data + 4 * (c * rows + r)`), as the
#: estimator's public door admitted them for an entry that reads F order
#: (the coordinate-descent pair). Only a kind that documents it reads it; 0
#: (the default, every existing caller): row-major as `dense_host` says.
comptime MEMBER_X_F_ORDER = 8
#: `call.flags` of MEMBER_OP_EXPORT (appended, lane typed-core-L1 wave 4c; the
#: value 16777216 is this lane's): a block the state keeps as one byte a
#: element (0 / 1 flags, e.g. an outlier mask) is handed as THOSE bytes
#: (`dst.dtype` MEMBER_U8) instead of the int32 words made from them, so a
#: PACK that reads each flag once makes no widened copy. Only a kind that
#: documents it reads it; 0 (the default, every existing caller): int32 words.
comptime MEMBER_EXPORT_BYTES = 16777216
#: `call.flags` of MEMBER_OP_TRANSFORM (and MEMBER_OP_FIT with fit_output
#: TRANSFORM) to a member whose public door ran its program in a zeroed host
#: arena of its own and returned the output from it (lane pyout-w4e-L6):
#: `call.dst` is that arena, MEMBER_F32 1 x H words, allocated by the caller
#: exactly as the door allocated it (H and the output's first word come from
#: the family's own layout function, e.g. x_prep/prep_member.mojo
#: `prep_dst_arena`), and the member runs the program in it and copies
#: nothing; the caller takes the output from it as the door did (a view or one
#: copy, by the door's own thresholds). A layout whose output goes to the
#: image's output region (H = 0) keeps the n x d `dst`. 0 (the default): `dst`
#: is the n x d output and the member runs in an arena of its own.
comptime MEMBER_DST_ARENA = 2048
#: `call.flags` of MEMBER_OP_TRANSFORM (and MEMBER_OP_FIT with fit_output
#: TRANSFORM) to a member whose public door returned the output in
#: column-major (F) order by a transpose stage of its own program (lane
#: pyout-w4f-L6; PolynomialFeatures order='F'): the member runs the same
#: transpose and writes `dst` (or the output's words of a MEMBER_DST_ARENA
#: arena) column-major, n x out_cols. 0 (the default): row-major.
comptime MEMBER_DST_F_ORDER = 2147483648
#: `call.flags` of MEMBER_OP_FIT of a multi-output META kind (lane
#: typed-core-L7, wave 4j): y is a COLUMN TABLE: `y.data` is `y.cols`
#: int64 addresses, each of one dense host column of `y.rows` words of the
#: kind's y dtype (int32 codes, float32 targets), so per-output columns the
#: caller already holds are handed over without interleaving them. 0 (the
#: default): y is one dense rows x outputs block, as before. With it, a
#: given `y_given` (a regressor's, lane 7 wave 5) is a column table too:
#: `y_given.cols` int64 addresses of float64 columns of `y_given.rows` words
#: (MEMBER_F64), output j's at entry j. And a nonzero `y_pin` is a table
#: too (audit A7b, wave 5): the address of `y.cols` int64 pin tokens, one
#: reference on each column's owner (0: none for that column); the FIT offers
#: token j to output j's nested members as THE PIN RULE offers `y_pin`, and
#: zeroes entry j when a nested cache took it; the caller returns the rest.
comptime MEMBER_Y_COLUMNS = 137438953472

#: Element types of a `MemberMatrix`: THE ONE DTYPE TABLE (MEMBER_F32 .. MEMBER_TIMEDELTA, MEMBER_DTYPE_MASK and
#: `member_dtype_bytes`) is in core/member_dtypes.mojo, imported back at the top of this module.
#: lane doors-data D2: an export view's `steps` word below this, for a RESULT output whose rank the member decides
#: ("rank": "call", out_ranks -2; core/member_result.mojo `member_result_array`), is a RANK-4 field with square trailing
#: axes: (rows, T, s, s) with T = MEMBER_STEPS_RANK4_BASE - steps and s * s = cols / T (a filter's covariances per
#: (filter, step): KalmanFilter's (n_filters, T, n, n)). Above it the rule is unchanged (> 0 rank 3, 0 rank 2, -1 rank
#: 1, -2 rank 0)
comptime MEMBER_STEPS_RANK4_BASE = -3
#: task T10 (2026-12-22): a rank-4 field whose trailing axes are NOT square (a filter's gains per (filter, step):
#: KalmanFilter's (n_filters, T, n, m)) says its third axis a too: steps = MEMBER_STEPS_RANK4_BASE - (T + a *
#: MEMBER_STEPS_RANK4_SPAN), the field (rows, T, a, cols / (T a)); a = 0 is the square form above, unchanged. The span
#: is 2^32 (audit w530-t10a; was 2^24, which read a square field of 2^24 steps or more as a non-square one): T stays
#: below it for any series a host holds, and a (a state width) times it stays far inside the Int word
comptime MEMBER_STEPS_RANK4_SPAN = 4294967296
