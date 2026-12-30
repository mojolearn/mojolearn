# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
#: `seam_meta_fitted_clone`: addresses [keys, values, src MemberPlan, labels List[MemberLabels], answer Int,
#: fitted_shape List[Int]]; ints [index, src_state, y_dtype] (y_dtype: the labels' fit y word, lane w15-audit;
#: fitted_shape: the source's record shape, kept by a META clone, lane w62a-audit).
comptime SEAM_META_FITTED_CLONE = 26
#: `seam_meta_state_view`: addresses [answer MetaStateView]; ints [state].
comptime SEAM_META_STATE_VIEW = 27
#: `seam_meta_state_nested_plan`: addresses [answer MemberPlan]; ints [state, u, family, kind].
comptime SEAM_META_STATE_NESTED_PLAN = 28
#: `seam_meta_state_nested_words`: addresses [words List[List[Float64]]]; ints [state].
comptime SEAM_META_STATE_NESTED_WORDS = 29
#: `seam_meta_search_notices_keep`: ints [entry address].
comptime SEAM_META_SEARCH_NOTICES_KEEP = 30
#: 31 is retired (lane w540-p4): it was `seam_parallel_member_attach`, the PARALLEL holders' attach after NEW, deleted
#: with the four holder classes (NO_DUPLICATES P4); not reused, so a stale split unit refuses it rather than answering
#: another seam.
#: `seam_par_twin_release_handle`: ints [handle].
comptime SEAM_PAR_TWIN_RELEASE = 32
# ---- core/seam_metrics.mojo (the metricsfn unit): a composed score's metric, once per score call; each answer is a
# Float64 at addresses[0]
#: `seam_score_accuracy`: ints [y_codes address, pred_codes address, n, 1 for int64 predicted codes].
comptime SEAM_SCORE_ACCURACY = 33
#: `seam_score_accuracy_weighted`: ints [y_codes, pred_codes, n, classes, weights address].
comptime SEAM_SCORE_ACCURACY_WEIGHTED = 34
#: `seam_score_r2_weighted`: ints [y, pred, rows, cols, weights address, 1 for float64 predictions, the address of a
#: float64 a column of pred or 0].
comptime SEAM_SCORE_R2_WEIGHTED = 36
# ---- core/seam_sequence.mojo (the nnmodels unit: fam2g's Sequence): once per state_dict / load_state_dict call
#: `seam_sequence_state_dict`: addresses [plan MemberPlan, record MemberSchemaRecord, result List[ResultArray]];
#: ints [state].
comptime SEAM_SEQUENCE_STATE_DICT = 37
#: `seam_sequence_load_state_dict`: addresses [plan, record, keys, values]; ints [state].
comptime SEAM_SEQUENCE_LOAD_STATE_DICT = 38
# ---- core/seam_dart.mojo (the trees unit)
#: `seam_dart_schema_finish`: addresses [words List[Float64], rewritten in place]; ints [kind].
comptime SEAM_DART_SCHEMA_FINISH = 39
# ---- core/seam_meta.mojo (lane w28-compose): a composition's get_feature_names_out
#: `seam_meta_names_out`: addresses [plan MemberPlan, record MemberSchemaRecord, keys, values, answer ResultArray];
#: ints [state].
comptime SEAM_META_NAMES_OUT = 41
#: (lane w37-audit) `seam_meta_admit_carry`: addresses [from_plan MemberPlan, to_plan MemberPlan]; once per carried
#: set_params of a fitted META (ensemble/meta_admit.mojo `meta_admit_carry`).
comptime SEAM_META_ADMIT_CARRY = 42
#: `seam_meta_search_load_best`: addresses [plan MemberPlan, record MemberSchemaRecord, words List[Float64], answer
#: List[Int]]; ints [the holder's plan store entry or 0, the search's place in it]; once per loaded search.
comptime SEAM_META_SEARCH_LOAD_BEST = 43
