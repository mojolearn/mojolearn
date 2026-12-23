# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMBER FAMILY DUMMY (lane w743, 2026-12-23; core/member_families.mojo's module note, A NEW FAMILY IS A LEAF):
DummyClassifier and DummyRegressor, x_prep/dummy_member.mojo, routed by x_prep/member_route_rows_dummy.mojo and held
by the prepsel unit of the split library (tools/ops/capi_units.json). Imported by that family's own files and by the
one statement of core/member_host_door.mojo that matches DummyClassifier's constant to the fit's classes. A leaf:
constants only, no import. 81 is CLUSTER_EXT (lane w738) and 82 IMAGE_FEATURES (lane w742);
core/member_family_count.mojo's MEMBER_FAMILY_COUNT is 84 with it."""

comptime MEMBER_FAMILY_DUMMY = 83
comptime MEMBER_FAMILY_DUMMY_NAME = "Dummy"

#: DummyClassifier's kind, its NEW word of the strategy and that word's 'constant', and the word that says a constant
#: was given: the statement of core/member_host_door.mojo reads them
comptime DUMMY_KIND_CLASSIFIER = 0
comptime DUMMY_WORD_STRATEGY = 1
comptime DUMMY_WORD_CONSTANT = 2
comptime DUMMY_STRATEGY_CONSTANT = 4
