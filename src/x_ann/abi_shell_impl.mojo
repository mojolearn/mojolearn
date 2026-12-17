# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed checks and sizes the x_ann bindings ran inline (lane thin-core,
2026-10-21: moved word for word, no Python import, no bit change)."""


def rabitq_padded_dim(dim: Int) -> Int:
    """The smallest power of two >= dim (1 when dim <= 1), the RaBitQ code width."""
    var D = 1
    while D < dim:
        D *= 2
    return D


# (`cagra_check_graph`, the serial walk over the graph's n x graph_degree ids on every host CAGRA search, deleted
# 2026-12-17 by w463a: the ids are proven once, in parallel, where a graph enters a state, cluster/ann_member_form.mojo
# `_cagra_graph_check`)
