# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Multiclass strategies, under scikit-learn's module name."""

from ._trees_one_vs_rest import OneVsRestClassifier

__all__ = ["OneVsRestClassifier"]
