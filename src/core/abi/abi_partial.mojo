# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The flags of a fit that goes on from an earlier one: the caller's sample counts, a kept checkpoint."""

#: Flag bit 2^32 (4294967296) is taken, family-local: core/xdecomp_member.mojo `XDECOMP_CODER_LENT` (SparseCoder's
#: lent dictionary, lane typed-core-L5 wave 4h). Do not reuse it. Bit 2^33 (8589934592) likewise:
#: core/xdecomp_member.mojo `XDECOMP_MDS_INIT_LENT` (MDS's lent init array, wave 4h).
#: Bits 2^51 .. 2^55 likewise, family-local (lane typed-core-L5, wave 4i): core/manifold_member.mojo
#: `MANIFOLD_FIT_IVF`, `MANIFOLD_FIT_CURVE`, `MANIFOLD_Y_CODES`, `MANIFOLD_FIT_GRAPH`, `MANIFOLD_DST_ZEROED` (UMAP's
#: public door). (The free bits: THE FIT FLAG TABLE below MEMBER_X_COO.)
#: `call.flags` of MEMBER_OP_PARTIAL_FIT (lane pyout-w4c-L6): `call.y` holds
#: the caller's fitted sample count(s), read in place of the state's (the
#: estimator's door read its `n_samples_seen_` on every partial_fit): a
#: MEMBER_I64 or MEMBER_F32 row of 1 x features (per-feature counts or weight
#: sums), or MEMBER_F64 1 x 2 [value, 1 if a native int else 0]. 0 (the
#: default): the state's own counts.
comptime MEMBER_SEEN_GIVEN = 1024
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PARTIAL_FIT of a trainer with
#: an optimizer (lane typed-core-L7, wave 4c): KEEP THE CHECKPOINT, as the
#: estimator's public fit does: the optimizer moments, the progress words,
#: the saved shuffle order and the fit loop's record stay in the state as
#: EXPORT blocks (the kind documents their ids), and PARTIAL_FIT continues
#: from them (one epoch), a first PARTIAL_FIT starting fresh. 0 (the
#: default): no checkpoint is kept and PARTIAL_FIT is refused, as before.
comptime MEMBER_FIT_CHECKPOINT = 67108864
