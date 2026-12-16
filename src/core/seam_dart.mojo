# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCHEMA TABLE'S CALL INTO THE DART PACKER (lane split-seams-a, round 3, 2026-12-08; the form of
core/seam_neural.mojo; apart from core/seam_trees.mojo, whose Explain member reaches the schema table, so one module
each keeps the import graph free of a cycle): core/trees_dart_words.mojo `dart_schema_finish` turns a DART
construction's raw words into the member's NEW words with core/trees_dart_new_words.mojo's body. In the single library a
direct call, inlined (@always_inline: no call added). A split build stages capi/split/front/core/seam_dart.mojo over
this file: the same name through the trees unit's entry (core/split_unit.mojo SPLIT_OP_SEAM; id core/seam_ids_a.mojo).
Once per DART construction."""
from gbdt.trees_dart_new_words import dart_schema_finish_words


@always_inline
def seam_dart_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """core/trees_dart_new_words.mojo `dart_schema_finish_words` (once per DART construction)."""
    dart_schema_finish_words(kind, words)
