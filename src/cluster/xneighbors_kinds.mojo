# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The XNeighbors member's kind words and LabelPropagation / LabelSpreading's unlabeled-marker word (lane
untangle-series-stats, 2026-12-09): moved unchanged out of cluster/xneighbors_member.mojo, which imports them
back. A layering leaf of the cluster family (tools/ops/layering.json): it imports only x_decomp/kpca_member_words.mojo
(an x_decomp leaf, words), so the meta vote admission (ensemble/meta_admit_vote.mojo, which recognizes a nested
LabelPropagation / LabelSpreading) reads the words without linking the XNeighbors member. Words only; no state.
"""
from x_decomp.kpca_member_words import KPCA_MEMBER_KIND

comptime XNEIGHBORS_KIND_NEAREST_CENTROID = 0
comptime XNEIGHBORS_KIND_LOF = 1
comptime XNEIGHBORS_KIND_OCSVM = 2
comptime XNEIGHBORS_KIND_KERNEL_PCA = KPCA_MEMBER_KIND  # 3 (x_decomp/kpca_member_words.mojo, lane L4d)
comptime XNEIGHBORS_KIND_PCS = 4
comptime XNEIGHBORS_KIND_ACHI2 = 5
comptime XNEIGHBORS_KIND_SCHI2 = 6
comptime XNEIGHBORS_KIND_LABEL_PROPAGATION = 7
comptime XNEIGHBORS_KIND_LABEL_SPREADING = 8
comptime XNEIGHBORS_KIND_IMPUTER = 9
comptime XNEIGHBORS_KIND_SVGP = 10
#: Lane typed-core-L4 wave 5b: PageRank (fit and export only; its public fit is an adapter over this kind).
comptime XNEIGHBORS_KIND_PAGERANK = 11
#: Lane typed-core-L4 wave 5b: Louvain (fit and export only; fit and fit_predict are adapters over this kind).
comptime XNEIGHBORS_KIND_LOUVAIN = 12
#: Lane typed-core-L4 wave 5b: Leiden (fit and export only; fit and fit_predict are adapters over this kind; the
#: blocks are Louvain's: 64 labels, 65 [communities, quality, iterations]).
comptime XNEIGHBORS_KIND_LEIDEN = 13
#: Lane typed-core-L4 wave 5b: PAGA (fit and export only; its fit is an adapter over this kind).
comptime XNEIGHBORS_KIND_PAGA = 14
#: Lane typed-core-L4 wave 5b: PhenoGraph (fit and export only; fit and fit_predict are adapters over this kind).
comptime XNEIGHBORS_KIND_PHENOGRAPH = 15
comptime XNEIGHBORS_KIND_COUNT = 16
#: LabelPropagation / LabelSpreading's word [13] (lane mf-meta5): THE UNLABELED MARKER, the caller's class
#: code of the label -1 (its rows take part in the graph, not in classes_; -1: no marker).
comptime LP_MARKER_WORD = 13
