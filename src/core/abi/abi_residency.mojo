# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE HAND-OFF's capability bits: which operation of a kind reads its X, y or weights in a slot, or leaves its
answer in one (core/abi/abi_core.mojo: the views; core/io: the slots)."""

#: STATE-EXACT, asked of a fitted classifier of one output (audit w1069a; CAPABILITY bits, never call flags: the call
#: word's 2^50 and 2^51 are each family's own). PREDICT's class codes are what x_metrics/split.mojo `largest_code_unit`
#: reads off the float32 rows of another operation: 1 for a number above zero where they are one column, else the first of
#: the largest. The rows are DECISION's or PREDICT_PROBA's, as a hand-off dst holds them. A hand-off slot holds no class
#: codes (MEMBER_DEVICE_DST_PREDICT), so a caller that reads the codes on the device alone (a search's scorers) asks those
#: rows into a slot and reads the codes off them there. Answered only where the codes are decided on those very words.
comptime MEMBER_CODES_OF_DECISION = 1125899906842624  # 2^50 (capability)
comptime MEMBER_CODES_OF_PROBA = 2251799813685248     # 2^51 (capability)
#: THE DEVICE HAND-OFF (lane w29-device-io, 2026-12-12; module note "THE DEVICE HAND-OFF"). Capability bits, never call
#: flags (the call word's 2^40 is an RFE / GBDT family flag and its 2^43 MEMBER_VALUES_GIVEN: another word). KIND-EXACT and ROUTE-EXACT: asked of a live state on
#: the route its calls use (a family answers them only where its entries read and write THE FOLD X WORD, the x_prep
#: store of its route's image). Each bit names an operation group whose view may be MEMBER_HOME_HANDOFF; a member
#: without a bit is never handed one there (the carrier keeps that step on host views and reports it).
comptime MEMBER_DEVICE_X_FIT = 549755813888            # 2^39: FIT reads a hand-off X
comptime MEMBER_DEVICE_X_PREDICT = 1099511627776       # 2^40: PREDICT / PREDICT_PROBA / DECISION / SCORE / SCORE_SAMPLES read a hand-off X
comptime MEMBER_DEVICE_X_TRANSFORM = 2199023255552     # 2^41: TRANSFORM reads a hand-off X
comptime MEMBER_DEVICE_DST_TRANSFORM = 4398046511104   # 2^42: TRANSFORM (and a FIT's fit_output TRANSFORM) writes a hand-off dst
comptime MEMBER_DEVICE_DST_PREDICT = 8796093022208     # 2^43: PREDICT / PREDICT_PROBA / DECISION / SCORE_SAMPLES write a hand-off dst
# (audit w1027a, of MEMBER_DEVICE_DST_PREDICT above) A hand-off dst is FLOAT32 ROWS, whatever the operation: a member
# writes there only an answer that is float32 rows (values, a float32 vote, scores), device to device where its route
# computes it on the device, else by ONE counted upload (core/member_device_io.mojo `member_handoff_write_view`). An
# answer of another kind (a classifier's class codes, int64 values) is REFUSED in words, never written as other words
# into the slot, which every reader would take for numbers; a caller hands a slot only for an operation whose OUTPUTS
# it reads as float32 or float64 (the forests: ensemble/forest_member_run.mojo `_predict_handed`; the explainers ask
# so, xtrees/agnostic_values_run.mojo `AgnMember.out_handed`).
#: THE MEMBER'S OWN PROBABILITY TYPE (2026-12-15; a capability bit of the CAPABILITIES answer, never a call flag: the
#: call word's 2^44 is family-local, GBDT's text-fit request). A kind whose PREDICT_PROBA answers float64 in OUTPUTS
#: (scikit-learn's public dtype) while it COMPUTES the probabilities in float32 (the forests and trees: a float32 vote,
#: then one widening pass) writes a float32 dst as exactly those float32 words, with no widening and no narrowing. A
#: composition (Voting, Stacking, Bagging, Calibrated, MultiOutput: ensemble/ensemble_member.mojo `_nested_outputs`)
#: then sizes the member's probability buffer float32, read once per fit where it records the member's OUTPUTS dtype,
#: so a nested member's call skips the member's widening pass and the vote's narrowing pass (same values: widening a
#: float32 and narrowing it back is exact). A kind without the bit is asked in its OUTPUTS dtype, as before.
comptime MEMBER_PROBA_F32_EXACT = 17592186044416       # 2^44
#: THE DEVICE HAND-OFF of a predicting method served as a FAMILY QUERY (lane w833; with MEMBER_DEVICE_X_PREDICT): the
#: schema's `predict` of the causal learners, the conformal wrappers and the mixed models is a PREDICT query, whose X may
#: be a hand-off view too. A kind without the bit is handed one at its plain operations only.
comptime MEMBER_DEVICE_X_QUERY = 35184372088832        # 2^45
#: THE DEVICE HAND-OFF of a supervised fit's y (lane w1090; a CAPABILITY bit, never a call flag: the call word's 2^56 is
#: each family's own; KIND-EXACT and ROUTE-EXACT as the MEMBER_DEVICE_* bits above, and only beside MEMBER_DEVICE_X_FIT).
#: FIT takes `call.y` as a hand-off view too, beside a hand-off X: n x 1 words, float32 targets (`dtype` MEMBER_F32), or a
#: classifier's int32 class codes 0 .. classes-1 (MEMBER_I32), each class of which its rows hold: the C door codes the
#: caller's labels on the device (core/member_handed_y.mojo). The member reads THE FOLD X WORD of the slot where it reads
#: y's address (core/member_device_io.mojo `member_handoff_enter`); a fit that reads y on the host in some setting (a class
#: weight, a row weight, several targets) brings it home itself, once and counted (`member_y_home`). It keeps nothing of
#: the slot, as of X's. A kind without the bit is never handed one: its caller gives it a host y.
comptime MEMBER_DEVICE_Y_FIT = 72057594037927936       # 2^56 (capability)
#: THE DEVICE HAND-OFF of a fit's sample weights (lane w1090c; a CAPABILITY bit, never a call flag: the call word's 2^57 is
#: each family's own; KIND-EXACT and ROUTE-EXACT, and only beside MEMBER_DEVICE_X_FIT). FIT takes `call.weights` as a
#: hand-off view too: n x 1 float32 words, admitted on the device by the C door in the words of the host admission (a NaN
#: or an infinity, a negative weight, all zero: core/member_handed_y.mojo `handed_weights`). The member reads THE FOLD X
#: WORD of the slot where it reads the weights' address (`member_handoff_enter`), and keeps nothing of the slot. A setting
#: whose fit reads the weights on the host brings them home itself, once and counted (core/member_device_io.mojo
#: `member_w_home`). A kind without the bit is never handed one: the session gives it host weights.
comptime MEMBER_DEVICE_W_FIT = 144115188075855872      # 2^57 (capability)
#: KIND-EXACT and ROUTE-EXACT (lane w1108; a CAPABILITY bit, never a call flag: the call word's 2^58 is MEMBER_X_COO).
#: PARTIAL_FIT takes `call.x` as a hand-off view, as FIT does under MEMBER_DEVICE_X_FIT, and keeps nothing of the slot. For
#: a kind that also answers MEMBER_DEVICE_Y_FIT and whose partial_fit reads a y, y beside it: float32 targets, or int32
#: codes 0 .. classes-1 of the FIRST call's classes, which the rows of a batch need not all hold (a fit's rows do); under
#: MEMBER_DEVICE_W_FIT the sample weights too. A fit's bits say nothing of a partial_fit: a kind may step from host rows.
comptime MEMBER_DEVICE_X_STEP = 288230376151711744     # 2^58 (capability)
#: KIND-EXACT and ROUTE-EXACT (lane w1132b; a CAPABILITY bit, never a call flag; 2^59 to 2^61 are the chain's words above).
#: PREDICT writes its int32 answer (a classifier's class codes, a clustering's labels, an outlier detector's -1 and 1) in a
#: hand-off dst of element type MEMBER_I32: rows x cols integer words, which the entry copies or stores between int32 views
#: (core/fold_x_device.mojo `fold_x_emit`), never as floats. A dst of float32 rows is refused for such an answer, as
#: before (MEMBER_DEVICE_DST_PREDICT, above). A classifier whose codes are read off a slot of its own scores
#: (MEMBER_CODES_OF_DECISION, MEMBER_CODES_OF_PROBA) needs no such form: its caller makes the labels of those rows.
#: The place is SEARCH_PAIRWISE's in a search candidate's word (model_selection/msel_search_run.mojo `msel_pairwise_mask`).
comptime MEMBER_DEVICE_DST_CODES = 4611686018427387904  # 2^62 (capability; the last: 2^63 is an Int's sign)
