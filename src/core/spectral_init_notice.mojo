# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The words of the UMAP spectral start's fallback warning, written once
(lane sc-hotpath-fix-1, 2026-11-28): the native report's `message`
(umap/spectral_components_math.mojo `sc_fallback_message`) and the door's
UserWarning (bindings/mani_umap_native_door.mojo) are this one text.

Also (Andrew, 2026-12-06) the truncated-n_neighbors rule and its warning
words: the member's fit and transform (core/manifold_member.mojo), the
public door (bindings/member_manifold_boundary_door.mojo) and the notices
PACK (bindings/member_fit_notices_pack.mojo) read this one copy.

A leaf with no imports, so the door does not take the numeric kernels'
modules for a string. No module state."""


def umap_neighbors_kept(n_neighbors: Int, n: Int) -> Int:
    """The n_neighbors a fit (and its transform) over `n` training rows uses. umap-learn (umap_.py `UMAP.fit`):
    `if X.shape[0] <= self.n_neighbors: warn(...); self._n_neighbors = X.shape[0] - 1`. The one difference:
    the graph kernels take at least 2 neighbors (self and one other, umap/params.mojo `validate`), so two rows
    keep 2 (= n, which the kernels accept, as every release before this one did) where umap-learn's 1 builds
    a graph with no edges; with two rows and n_neighbors=2 nothing is truncated, so no warning is raised where
    umap-learn warns. ONE ROW (audit-decisions, Andrew 2026-12-06): umap-learn returns a zero embedding before
    it truncates or warns, so nothing is truncated here either (the n_neighbors given is answered; no graph is
    built: core/manifold_member.mojo `_fit_one_row`). One compare, once per fit or transform call; never in a
    loop."""
    if n < 2:
        return n_neighbors
    if n <= n_neighbors:
        return max(n - 1, 2)
    return n_neighbors


def umap_neighbors_truncated_words(n_neighbors: Int, n: Int) -> String:
    """The UserWarning of a truncated n_neighbors: umap-learn's words ("n_neighbors is larger than the dataset
    size; truncating to ..."), with the value used, the value given and the row count."""
    return ("n_neighbors is larger than the dataset size; truncating to " + String(umap_neighbors_kept(n_neighbors, n))
            + " (n_neighbors=" + String(n_neighbors) + ", " + String(n) + " samples)")


#: umap-learn's refusal of a transform after a one-row fit (umap_.py `UMAP.transform`, its first check); the
#: member's transform (core/manifold_member.mojo `_transform_rows`) raises it for every adapter.
comptime UMAP_ONE_ROW_TRANSFORM = "ValueError: Transform unavailable when model was fit with only a single data sample."


def umap_init_fallback_words(n_fallback: Int, n_graph_components: Int) -> String:
    """umap-learn's warning text, with the count."""
    return (
        "UMAP spectral initialisation failed for " + String(n_fallback) + " of "
        + String(n_graph_components) + " connected component(s): the eigenvector solver"
        + " failed (likely too small an eigengap); consider adding some noise or jitter"
        + " to the data. Falling back to random initialisation for those rows."
    )
