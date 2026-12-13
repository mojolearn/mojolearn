# SPDX-License-Identifier: Apache-2.0
"""THE DART SCHEMA'S FINISH, THE ENTRY THE SCHEMA TABLE NAMES (core/schema/dart.json "finish": core/trees_dart_words.mojo
dart_schema_finish; lane split-seams-a, 2026-12-08). The body (the DART NEW words from the settings: `dart_new_words`,
`dart_schema_finish_words`) moved unchanged to core/trees_dart_new_words.mojo; this entry calls it through
core/seam_dart.mojo: inlined in the single library, the trees unit in a split build, so the generated schema table
imports no trees code. Once per DART construction."""
from core.seam_dart import seam_dart_schema_finish


def dart_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """The raw signature-order words the schema packed become the member's NEW words (core/trees_dart_new_words.mojo
    `dart_schema_finish_words`). Once per construction."""
    seam_dart_schema_finish(kind, words)
