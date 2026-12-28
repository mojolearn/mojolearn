# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GBDT CLASSES' KINDS, MODEL-FREE (lane split-seams-a, round 3, 2026-12-08): a split build's front compiles this
file and none of the GBDT fit code gbdt/gbdt_schema.mojo imports. The other libraries' parameter names that were here
are rows of core/schema/gbdt.json, resolved by core/member_param_aliases.mojo (lane w1057)."""

# ---- the member kinds (gbdt/gbdt_member.mojo `_KIND_*`; core/schema/gbdt.json "kind")
comptime GBDT_KIND_CLASSIFIER = 0
comptime GBDT_KIND_BOOSTER = 1
comptime GBDT_KIND_REGRESSOR = 2
comptime GBDT_KIND_FEATURE_FREQ = 3
comptime GBDT_KIND_ORDERED = 4
#: HistGradientBoostingClassifier / HistGradientBoostingRegressor (lane w520-s4a): their own NEW kind words, so a saved
#: or nested state names its class; the member serves them as kinds 0 and 2 (gbdt/gbdt_member.mojo `_kind_word`), the
#: scikit-learn words telling the two pairs apart (gbdt/gbdt_schema.mojo `_sk_words`)
comptime GBDT_KIND_HIST_CLASSIFIER = 7
comptime GBDT_KIND_HIST_REGRESSOR = 8

#: NEW's kind word of GradientBoosting.from_text: the booster with its saved model in its words (gbdt/gbdt_member.mojo `_KIND_TEXT_MODEL`; kind 5, HostGBDT, deleted 2026-12-17)
comptime GBDT_KIND_TEXT_MODEL = 6
