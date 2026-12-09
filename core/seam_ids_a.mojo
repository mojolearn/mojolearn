# SPDX-License-Identifier: Apache-2.0
"""SEAM IDS of the front's calls into the meta and trees units (lane split-seams-a, round 3, 2026-12-08; range 20-59 of
core/split_unit.mojo SPLIT_OP_SEAM). One light module both forms of each seam module and the unit roots import: the
single form (core/seam_meta.mojo, core/seam_trees.mojo) makes the direct call, the split form
(capi/split/front/core/seam_*.mojo, staged over it) sends the id to the unit, and the unit root answers it. Words only:
no import."""

#: core/seam_meta.mojo `seam_cross_vendor_port_word`: addresses [answer Int]; ints [handle].
comptime SEAM_CROSS_VENDOR_PORT_WORD = 20
#: `seam_meta_admit_named`: addresses [e SchemaEstimator, keys, values, nested List[MetaNested], answer MemberPlan].
comptime SEAM_META_ADMIT_NAMED = 21
#: `seam_meta_admit_renew`: addresses [y MemberMatrix, fit_keys, fit_values, answer MetaAdmitFit]; ints [entry
#: address, classes, rows, cols].
comptime SEAM_META_ADMIT_RENEW = 22
#: `seam_meta_admit_result`: addresses [name String, answer List[ResultArray]]; ints [entry address].
comptime SEAM_META_ADMIT_RESULT = 23
#: `seam_meta_admit_release`: addresses [plan MemberPlan].
comptime SEAM_META_ADMIT_RELEASE = 24
#: `seam_meta_admit_causal_release`: addresses [plan MemberPlan].
comptime SEAM_META_CAUSAL_RELEASE = 25
#: `seam_meta_fitted_clone`: addresses [keys, values, src MemberPlan, labels List[MemberLabels], answer Int]; ints
#: [index, src_state].
comptime SEAM_META_FITTED_CLONE = 26
#: `seam_meta_state_view`: addresses [answer MetaStateView]; ints [state].
comptime SEAM_META_STATE_VIEW = 27
#: `seam_meta_state_nested_plan`: addresses [answer MemberPlan]; ints [state, u, family, kind].
comptime SEAM_META_STATE_NESTED_PLAN = 28
#: `seam_meta_state_nested_words`: addresses [words List[List[Float64]]]; ints [state].
comptime SEAM_META_STATE_NESTED_WORDS = 29
#: `seam_meta_search_notices_keep`: ints [entry address].
comptime SEAM_META_SEARCH_NOTICES_KEEP = 30
#: `seam_parallel_member_attach`: addresses [record MemberSchemaRecord, keys, values]; ints [state].
comptime SEAM_PARALLEL_MEMBER_ATTACH = 31
#: `seam_par_twin_release_handle`: ints [handle].
comptime SEAM_PAR_TWIN_RELEASE = 32
