# SPDX-License-Identifier: Apache-2.0
"""The citation this library answers: the paper's BibTeX entry, then a software entry carrying THIS library's version
and the software concept DOI, which covers every release (Andrew, 2026-12-08). One text, built in the core, so
every language prints the same words: the C entry `mojolearn_core_citation` (capi/mojolearn_core_capi.mojo) and the
runtime function `cite` (core/runtime_fn_entry.mojo) both return it; an adapter prints it and computes nothing.

The words come from capi/citation.json through the generated core/citation_words.mojo; the version is the one the
library was generated with (core/package_version_read.mojo `package_version()`, what mojolearn_core_version answers;
read at run time, audit changed-only D1). Serial by nature: one short text built once per ask (a few replaces over
under 2 KB); nothing to split.
"""
from core.citation_words import CITATION_TEXT, CITATION_VERSION_MARK
from core.package_version_read import package_version


def citation_text() -> String:
    """The citation text with this library's version in place of each mark. Once per ask."""
    var text = String(CITATION_TEXT)
    return text.replace(String(CITATION_VERSION_MARK), package_version())
