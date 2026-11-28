# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# UNPACK leaf: the metrics entries' `params` length check, moved whole out of
# bindings/_mojolearn_metrics.mojo by lane metrics-split-1 (2026-11-28) so the
# metrics binding and the score binding that left it (bindings/_mojolearn_score.mojo,
# through bindings/score_entries_pack.mojo and score_entries_host_pack.mojo) share
# the one body. The body and its error text are the metrics binding's, character
# for character.
from std.python import PythonObject


def _want(name: String, params: PythonObject, k: Int) raises:
    if len(params) != k:
        raise Error(
            name + ": params must contain " + String(k) + " values, got "
            + String(len(params))
        )
