# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT BOOSTING MODEL TEXT'S PART OF THE ARCHIVE READER (lane split-seams-b, 2026-12-08): the function of
core/native_archive_reader.mojo that parses a saved GBDT model text (`host_archive_gbdt_text`, which compiles the
gbdt model, CTR and oblivious-tree code), moved here so that the shared reader imports no gbdt module. Its caller is
gbdt/archive_member_gbdt.mojo. (`native_archive_gbdt_text_plan` and `_archive_gbdt_parse`, HostGBDT.from_file's and
host_model's part, were deleted 2026-12-17 with those names, audit post091a: load_model reads a GBDT file through
core/native_archive_reader.mojo `native_archive_public_gbdt_plan`.) Once per load; nothing per call or per row."""
from core.native_archive_read import NativeArchiveDecoded
from gbdt.host_archive_gbdt import host_archive_gbdt_text
from core.native_archive_reader import archive_utf8_text, archive_exact


def native_archive_gbdt_dim(members: List[NativeArchiveDecoded]) raises -> Int:
    """The output dimension the native text reader parses (the CPU binding's
    route for a CTR text)."""
    var model = archive_exact(members, "model", "<u1")
    return host_archive_gbdt_text(archive_utf8_text(members[model])).metadata["dim"]
