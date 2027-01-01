# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The flags of the calls that a few kinds answer: a second operand, a derived matrix, log probabilities, the reader's
finals, the caller's splits."""

#: `call.flags` of MEMBER_OP_PREDICT_PROBA (appended, lane typed-core-L1 wave
#: 4b): `dst` receives log(p) (predict_log_proba) from the same fused entry
#: the probabilities come from. Only a kind that documents it reads it; 0 (the
#: default): the probabilities.
comptime MEMBER_PROBA_LOG = 128
#: `call.flags` of MEMBER_OP_FIT (appended, lane typed-core-L1 wave 4e; the
#: value 33554432 is this lane's): THE CALLER'S SPLITS. `call.column_index` is
#: then NOT a column selection: it holds the cv splits the estimator's public
#: door admitted (its own index lists, in split order) as MEMBER_I64 rows of
#: four words (train address, train count, test address, test count; address
#: 0 for an empty side), which the caller keeps alive through the call;
#: `call.route.fourth` is the base helper table their rows gather through and
#: `call.route.fifth` the R^2 entry the door scored with. A kind that
#: documents it runs the door's split route over exactly those splits in
#: place of its own split plan, writes one notice per split event (split
#: index + code) before any stop's refusal, and raises the stop after them.
#: Only a kind that documents it reads it; 0 (the default): no change.
comptime MEMBER_SPLITS_GIVEN = 33554432
#: `call.flags` of MEMBER_OP_TRANSFORM / MEMBER_OP_INVERSE_TRANSFORM, and of
#: MEMBER_OP_FIT with `fit_output` (lane typed-core-L2, wave 4d; PLS): the
#: call has a second operand in `y` (TRANSFORM: Y; INVERSE_TRANSFORM: the Y
#: scores; FIT: the target it fits) and the member writes that operand's
#: result to `weights`, a host output view of the result's rows x cols (no
#: weights are read). 0 (the default): X only, as before.
comptime MEMBER_PAIRED = 17179869184
#: `call.flags` of an ADMIT method's call (C59; lane wire-core, interface version 13, docs/plans/WIRE_WAVE1_CONTRACT.md
#: A2): with MEMBER_FAMILY_QUERY, the call carries the reader's finals in `values` / `value_count` (and the array and
#: dst blocks of the appended words). Read only by the families whose methods are admit methods (62, 65, 71, 72, ...);
#: 2^43, a bit no core flag holds. A family's own local flag does NOT reuse it (hand-numbers 2026-12-08: a meta caller
#: forwards `call.flags`, so GBDT's host-admitted flag on 2^43 could have skipped its refusals; it moved to 2^54).
comptime MEMBER_VALUES_GIVEN = 8796093022208
#: `call.flags` of MEMBER_OP_TRANSFORM (lane typed-core-L5, wave 4b; L5 owns
#: 256 and 512): X is NOT read; `dst` receives the fitted state's DERIVED
#: matrix numbered `call.block`, as the kind documents it (FactorAnalysis: 1
#: get_covariance, 2 get_precision, each n_features_in_ x n_features_in_).
#: 0 (the default, every existing caller): an ordinary transform of X.
comptime MEMBER_DERIVED = 256
