# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The layout of a state's metric_params words (neighbors/metric_space.mojo THE WORDS): the forms and the tail's places,
shared by the schema's hook, the members and the model file (neighbors/archive_metric_params.mojo). A leaf: it imports
nothing."""

#: seuclidean / mahalanobis without the matrix or the variances they need
comptime MSPACE_FORM_MISSING_V = -1
comptime MSPACE_FORM_MISSING_VI = -2
comptime MSPACE_FORM_NONE = 0
#: minkowski's w
comptime MSPACE_FORM_W = 1
#: seuclidean's V, the variances
comptime MSPACE_FORM_V = 2
#: mahalanobis' V, the covariance matrix
comptime MSPACE_FORM_COV = 3
#: mahalanobis' VI, its inverse
comptime MSPACE_FORM_VI = 4

#: the first word of the tail, and the first of its values
comptime MSPACE_TAIL = 8
comptime MSPACE_TAIL_VALUES = 11
