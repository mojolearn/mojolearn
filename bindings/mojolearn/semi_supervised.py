# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Semi-supervised label propagation, under scikit-learn's module name."""

from ._neighbors_label_propagation import LabelPropagation, LabelSpreading

__all__ = ["LabelPropagation", "LabelSpreading"]
