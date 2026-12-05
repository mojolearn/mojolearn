# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Probability calibration, under scikit-learn's module name."""

from ._trees_calibration import CalibratedClassifierCV

__all__ = ["CalibratedClassifierCV"]
