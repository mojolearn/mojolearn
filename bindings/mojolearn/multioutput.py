# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Multi-output wrappers, under scikit-learn's module name."""

from ._trees_multioutput import MultiOutputClassifier, MultiOutputRegressor

__all__ = ["MultiOutputClassifier", "MultiOutputRegressor"]
