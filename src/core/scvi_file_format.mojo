# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The SCVI model file's format tag. Moved unchanged out of autograd/scvi_schema.mojo by lane untangle-front
(2026-12-09): the front's model-format question (core/archive_member_entry.mojo) compares a file's tag with it for every
model file, and shared code never imports family or stack code. autograd/scvi_schema.mojo imports it back. One word."""

#: The model file's format tag (bindings/scvi_pyapi_door.mojo:401 `_SCVI_FILE_FORMAT`).
comptime SCVI_FILE_FORMAT = "mojolearn-scvi-1"
