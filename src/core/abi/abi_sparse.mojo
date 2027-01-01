# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sparse rows and documents in a member call: the bits of the kinds that take or answer them, the flags of a call that
holds them, and the question whether a transform's answer is a sparse matrix."""
from core.abi.abi_core import MEMBER_OP_TRANSFORM, MemberCall, MemberPlan, member_call_of, member_outputs_of
from core.member_families import MEMBER_FAMILY_ENSEMBLE

#: KIND-EXACT, on every column (lane w1095; a CAPABILITY bit, never a call flag: the call word's 2^53 is each family's
#: own). FIT and every operation that reads X take the core's CSR block (MEMBER_X_CSR below) in the place of dense rows, and
#: test its stored values themselves; FIT keeps nothing of it once it returned, whatever MEMBER_BORROWS_FIT says of dense
#: rows: LogisticRegression, LinearSVC, LinearSVR, TfidfTransformer, a search whose every candidate has the bit
#: and a Pipeline whose first fitted step has it. A Pipeline hands a step with the bit the CSR that the step before it
#: answers (core/member_chain.mojo), and a search draws its folds' rows as CSR blocks (core/member_csr_x.mojo). A kind that
#: reads an operation's X on the device too (MEMBER_DEVICE_X_FIT, _PREDICT) reads a block whose arrays are in slots there.
#: Every block of this form has its rows' columns ascending and no place twice: made so once, where X is admitted.
comptime MEMBER_CAN_X_CSR = 9007199254740992           # 2^53 (capability)
#: KIND-EXACT, on every column (audit w1095a; a CAPABILITY bit, never a call flag, as those above). FIT and every operation
#: that reads X take a list of documents (core/member_csr_x.mojo FORM_DOCUMENTS) and no matrix: CountVectorizer,
#: TfidfVectorizer, HashingVectorizer as steps, a Pipeline whose first fitted step has the bit and a search whose every
#: candidate has it. FIT keeps no address of a text once it returned.
comptime MEMBER_X_DOCUMENTS = 18014398509481984        # 2^54 (capability)
#: KIND-EXACT and ROUTE-EXACT (audit w1095a; a CAPABILITY bit, never a call flag). A TRANSFORM (and a FIT asked for that
#: output) that answers a CSR leaves its three arrays in hand-off slots when its dst is core/member_csr_x.mojo
#: `CsrSlots.dst`'s: the next step reads them on the device and only the number of entries comes home.
comptime MEMBER_DEVICE_DST_CSR = 36028797018963968     # 2^55 (capability)
#: `call.flags` of MEMBER_OP_TRANSFORM (or MEMBER_OP_FIT with `fit_output` =
#: MEMBER_OP_TRANSFORM) to a kind whose transform has a sparse public form
#: (AdditiveChi2Sampler of a sparse X): after the dense `dst` is written, its
#: stored (nonzero) entry count goes to `call.value`; the caller builds the
#: sparse result from `dst`. 0 (the default): no count.
comptime MEMBER_DST_NONZEROS = 262144
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_TRANSFORM (with any bit above):
#: X is the dense copy of a SPARSE input (the caller densified it, as the
#: estimator's public door does). A member whose door routes a sparse input
#: differently takes that route (the random projections: no fused fit, the
#: plain product). 0 (the default): X was given dense; nothing changes.
comptime MEMBER_X_FROM_SPARSE = 16  # 8 is MEMBER_X_F_ORDER (lane L1)


#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_TRANSFORM (lane typed-core-L5,
#: wave 4d; L5 owns 4194304 and 8388608): X is a SciPy-layout CSR, never
#: densified: `call.x.data` is the address of the caller's CSR request block
#: (core/tsvd_csr_api.mojo, TSVD_CSR_WORDS Int words: ptr, idx, val, nnz; the
#: member writes the route words 4..7 of that block), `call.x.rows` x
#: `call.x.cols` the CSR's shape, `dtype` MEMBER_F32. The caller has decided
#: the sparse route applies (a kind documents its rule, PCA:
#: core/decomposition_member.mojo `pca_csr_plan`). 0 (the default, every
#: existing caller): X is a dense view.
comptime MEMBER_X_CSR = 4194304
#: public door). Bit 2^56 likewise: core/xdecomp_member.mojo `XDECOMP_ISO_RECON` (Isomap
#: reconstruction_error, wave 4i). (The free bits: THE FIT FLAG TABLE below MEMBER_X_COO.)
#: `call.flags` of MEMBER_OP_FIT (lane typed-core-L4, wave 5; bit 2^58, the value reserved to that lane):
#: X GIVEN AS COO TRIPLES. `call.x.data` is the address of four host Int words [rows, columns, values,
#: count]: the addresses of the caller's int32 row indices, int32 column indices and float32 values
#: (`count` entries each), as the estimator's public door read them from an exact sparse container's
#: stored buffers; `call.x.rows` x `call.x.cols` is the matrix's shape. Borrowed for the fit only: the
#: state keeps no address of them. A kind documents which of its fits read it (the Spectral member,
#: kind 0: an affinity read as an n x n matrix, 'precomputed' and 'precomputed_nearest_neighbors').
#: 0 (the default, every existing caller): X is a dense view.
comptime MEMBER_X_COO = 288230376151711744
#: Bit 2^51 is also family-local in core/xdecomp_member.mojo (lane typed-core-L5, wave 5; L5's own range 2^51 ..
#: 2^56, read only by that member): `XDECOMP_LDA_PERPLEXITY` (a LatentDirichletAllocation MEMBER_OP_SCORE is the
#: perplexity). Bits 2^52 and 2^53 likewise (wave 5): `XDECOMP_MCD_SUPPORT_GIVEN` (MinCovDet / EllipticEnvelope FIT
#: with the caller's support size) and `XDECOMP_MCD_MAHALANOBIS` (SCORE_SAMPLES as mahalanobis). No shared value is
#: added. Bit 2^56 is also family-local in core/manifold_member.mojo (audit lane A5, wave 5; L5's range, read only
#: by that member): `MANIFOLD_GRAPH_OUT` (`UMAP.graph_`: a TRANSFORM whose `call.dst.data` is a table of the
#: caller's final store addresses, written in place). No shared value is added.
#: THE FIT FLAG TABLE (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C19), call.flags of
#: MEMBER_OP_FIT, one note: 4 MEMBER_X_UNTESTED (core), 64 MEMBER_W_TESTED (core admission only), 16384
#: MEMBER_X_TESTED (core admission only), 2^27 MEMBER_FIT_OPTIONS (core; also on a non-fit call: the call-stage
#: option words, spec C22), 2^32 XDECOMP_CODER_LENT, 2^33 XDECOMP_MDS_INIT_LENT, 2^35 MEMBER_FAMILY_QUERY (core: a
#: method's query, spec C24), 2^46 GP_FIT_CLASS_RANGE (gaussian_process/gp_member.mojo; hand-numbers 2026-12-08, was
#: 2^48), 2^47 XDECOMP_DEVICE_RELEASE, 2^48 XDECOMP_MANI_EXPORT_DEVICE / FM_FLAG_TREE_START, 2^51 MANIFOLD_FIT_IVF /
#: XDECOMP_LDA_PERPLEXITY, 2^52 XDECOMP_MCD_SUPPORT_GIVEN, 2^53 XDECOMP_MCD_MAHALANOBIS, 2^56 TSNE_FIT_RESOLVE
#: (umap/tsne_member.mojo) / XDECOMP_ISO_RECON / MANIFOLD_GRAPH_OUT / KERNEL_RIDGE_Y_TESTED
#: (core/kernel_family_admit.mojo: set by the core admission), 2^58 MEMBER_X_COO; the bits named for one member
#: family are read by that member only. A C caller sets none of them: capi/mojolearn_core_capi.mojo refuses a
#: nonzero fit `flags` in words, and a call's flags are its query field only (ABI 8). 2^59 MEMBER_X_NONFINITE. Next free: 2^60.


#: A composition's OUTPUTS answer of TRANSFORM, in `call.dst.dtype`: scikit-learn's answer is a sparse matrix (the
#: layout bit a sparse X's dtype word carries). Said by a Pipeline, a FeatureUnion and a ColumnTransformer only
comptime MEMBER_OUTPUTS_SPARSE = 1024
#: ... beside it (audit w1095a): a TRANSFORM given no dst and a result list appends that matrix's four CSR fields itself,
#: float32 values (a Pipeline whose last step does: core/member_chain.mojo `member_writes_csr`; lane w1108: a FeatureUnion
#: and a ColumnTransformer that join their entries' blocks, ensemble/meta_union_run.mojo `union_transform_csr`), so no
#: caller holds rows x columns words for it
comptime MEMBER_OUTPUTS_ENTRIES = 2048
#: ... or, alone (lane w1108), that those float32 values are for a step that reads float32: a union with a block of another
#: type, each such block rounded to float32 and then weighed in it, whose float64 answer they are not. That one is answered
#: too, by the same call given the dst of core/member_csr_x.mojo `csr_own_dst` (audit w1108a: a caller's answer)
comptime MEMBER_OUTPUTS_ENTRIES_F32 = 4096


def member_said_sparse(plan: MemberPlan, asked: MemberCall) -> Bool:
    """After an OUTPUTS ask of TRANSFORM (`asked`): the plan's transform is a sparse matrix. An encoder's plan says it
    itself, a composition's fitted state in the ask. One test for every plan that never answers one."""
    if not plan.answers_sparse:
        return False
    return plan.family != MEMBER_FAMILY_ENSEMBLE or (asked.dst.dtype & MEMBER_OUTPUTS_SPARSE) != 0


def member_answers_sparse(plan: MemberPlan, state: Int) raises -> Bool:
    """The fitted `state`'s transform is a sparse matrix: one OUTPUTS ask (`member_said_sparse`)."""
    var asked = member_call_of(plan, state)
    _ = member_outputs_of(plan, asked, MEMBER_OP_TRANSFORM)
    return member_said_sparse(plan, asked)
