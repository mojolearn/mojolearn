# SPDX-License-Identifier: Apache-2.0
"""THE SEAM IDS OF LANE split-seams-b (2026-12-08; range 60-99, core/split_unit.mojo SPLIT_OP_SEAM): the front's calls
into a family unit that this lane cut. The front's split forms (capi/split/front/core/seam_*.mojo) send them; the unit
roots answer them (capi/split/unit_<unit>.mojo `_seam`). Words only."""

#: a model file's members of a fitted state (core/seam_archive.mojo `seam_archive_save`): addresses [plan, record, the
#: caller's List[NativeArchiveMember]], ints [seam, state]. Once per model save.
comptime SEAM_ARCHIVE_SAVE = 60
#: a model file's load body (core/seam_archive.mojo `seam_archive_load`): addresses [members, tag, saved, the caller's
#: ArchiveLoad], ints [seam, schema index]. Once per model load.
comptime SEAM_ARCHIVE_LOAD = 61
