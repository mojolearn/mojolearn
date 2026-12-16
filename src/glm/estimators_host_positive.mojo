# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host entries' positive-dimension refusal, moved whole out of
`glm/estimators_host_impl.mojo` by lane binding-split-2 (2026-11-28) so the
linear, decomposition and density host code each import it without compiling
the other families' host bodies. The body and its error text are that file's,
character for character."""


def _positive(value: Int, what: String) raises:
    if value < 1:
        raise Error("estimators host: " + what + " must be at least 1, got " + String(value))
