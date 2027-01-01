# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The kinds that read X or y in the caller's own form: any label, any dtype, texts, column kinds, fingerprint words, the
rows of a call together."""

#: KIND-EXACT (answered with `call.state != 0`, or the NEW words; the
#: family's union with 0). Appended 2026-11-23 (lane mf-tail5), layout
#: unchanged. This kind's FIT reads `call.y_given` (THE GIVEN y, at the
#: field): a REGRESSOR whose own splitter is stratified (it stratifies on
#: the targets' values, as the splitter door does with the y it was given),
#: or a META regressor holding a member that reads it. Not a "can": a
#: caller that HAS the given y hands it to a member with the bit (gathering
#: it with a drawn member's rows); to a member without it, never (no
#: gather is made for a member that does not read it).
comptime MEMBER_READS_Y_GIVEN = 1073741824   # 2^30: fit reads call.y_given (the targets as the caller was given them)
#: KIND-EXACT (audit w1055a; a CAPABILITY bit, never a call flag: the call word's 2^49 is each family's own). The kind's
#: fit reads a target when it is given one and is a whole fit without (UMAP, supervised or not): a composition fitted with
#: no y (Pipeline.fit(X)) refuses only for a step with neither this bit nor MEMBER_IGNORES_Y.
comptime MEMBER_Y_OPTIONAL = 562949953421312  # 2^49 (capability)
# ---- capability-mask bits above 2^31 (audit-p3-m-prep SN1, wired by lane W1C-CORE). These are bits of the
# CAPABILITIES answer (the state's mask), never of `call.flags` (where 2^32 / 2^33 / 2^34 are family-local or
# MEMBER_PAIRED: another word). x_prep/prep_member.mojo PREP_LABELS_ANY / PREP_Y_AS_GIVEN / PREP_LABEL_TRANSFORMER
# mirror them.
comptime MEMBER_LABELS_ANY = 4294967296          # 2^32: fit takes any number as a class (no "continuous" refusal; inf a class, NaN refused): kind 18's C-form LabelEncoder / MultiLabelBinarizer
comptime MEMBER_Y_AS_GIVEN = 8589934592          # 2^33: fit reads y as the caller gave it, no float32 cast: TargetEncoder
comptime MEMBER_LABEL_TRANSFORMER = 17179869184  # 2^34: TRANSFORM's y labels looked up, INVERSE_TRANSFORM's codes decoded: kind 18's C form
#: THE ONE GENERAL "READ AS GIVEN" PAIR (audit-p3-n-prophet X1 = audit-p3-n-surv SN-ASGIVEN = audit-p3-n-sigspec X1;
#: lane W2-CORE): a kind that answers MEMBER_X_AS_GIVEN (with MEMBER_Y_AS_GIVEN for y) gets X at every core cast site
#: (core/member_host_door.mojo `_fit_steps`, `_apply`, `_score_composed`) exactly as the caller gave it (dtype word,
#: layout, stride) and admits or converts it itself with a core body (core/admitted_input.mojo admitted_cast_f32 /
#: admitted_cast_f64). No family list: ProphetForecaster's time column, Pelt's float64 signal, the survival kinds, the
#: splitters, the biomedical time-varying fit opt in through their kind-exact CAPABILITIES answer.
comptime MEMBER_X_AS_GIVEN = 34359738368         # 2^35 (capability): X reaches the member as the caller gave it (no float32 cast; the member admits its dtype)
#: lane doors-data D5 (capability, never a call flag; the same number as the call flag MEMBER_Y_UNTESTED, another
#: word): X may be FINGERPRINT WORDS (the k-NN member form on the 'tanimoto' / 'jaccard' / 'minmax' metrics): the C
#: entry takes an X described as uint8 / int8 / bool / int16 / uint16 / uint32 / uint64 by pointer (capi
#: `_strided_in`; the deleted door fingerprint_input_unpack.mojo `fp_input` read the words as their bytes), never
#: converted to float32; the core's cast passes those dtypes through to the member
comptime MEMBER_X_FP_WORDS = 68719476736  # 2^36
#: KIND-EXACT, on every column. Not a "can": a property the caller must honor (lane w839). A prediction reads its rows
#: TOGETHER (a hidden Markov model: one sequence; a mixed-effects model: records grouped by subject), so a row's answer
#: changes with the rows beside it and copies of X stacked in one call are not the copies' answers: a caller with
#: several copies makes one call each. A meta-estimator or a conformal wrapper answers it for the models it holds.
#: A transform or a draw that is joint over the call says it too (audit w994a): NMF and MiniBatchNMF (one start and one stop
#: for all rows), an IterativeImputer that samples its posterior and a DummyClassifier that draws (by the row's number).
comptime MEMBER_ROWS_TOGETHER = 70368744177664         # 2^46 (the call word's 2^46 is another word)
#: KIND-EXACT, on every column (lane w938a): FIT and TRANSFORM take a table X whose columns may hold texts, read from its
#: category keys (`MemberCall.x_text`): OneHotEncoder, OrdinalEncoder, TargetEncoder, and a Pipeline whose first step has
#: the bit, a FeatureUnion and a ColumnTransformer, which hand each step the keys of its columns. Any other member's table
#: is numbers (GradientBoosting and an imported CatBoost model read the keys by their own rule).
comptime MEMBER_X_TEXTS = 140737488355328              # 2^47 (the call word's 2^47 is each family's own)
#: STATE-EXACT, on every column (lane w1085; a CAPABILITY bit, never a call flag: the call word's 2^52 is each family's
#: own). The state reads each column's KIND off a table X (a HistGradientBoosting made with
#: categorical_features='from_dtype'), so the admission keys an Arrow dictionary of numbers and marks it categorical
#: (core/admission_table.mojo TABLE_INFO_CATEGORICAL). For a state without the bit such a column is its numbers, and no
#: key is made for it.
comptime MEMBER_X_KINDS = 4503599627370496             # 2^52 (capability)
