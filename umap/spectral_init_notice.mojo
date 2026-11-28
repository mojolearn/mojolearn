# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The words of the UMAP spectral start's fallback warning, written once
(lane sc-hotpath-fix-1, 2026-11-28): the native report's `message`
(umap/spectral_components_math.mojo `sc_fallback_message`) and the door's
UserWarning (bindings/mani_umap_native_door.mojo) are this one text.

A leaf with no imports, so the door does not take the numeric kernels'
modules for a string. No module state."""


def umap_init_fallback_words(n_fallback: Int, n_graph_components: Int) -> String:
    """umap-learn's warning text, with the count."""
    return (
        "UMAP spectral initialisation failed for " + String(n_fallback) + " of "
        + String(n_graph_components) + " connected component(s): the eigenvector solver"
        + " failed (likely too small an eigengap); consider adding some noise or jitter"
        + " to the data. Falling back to random initialisation for those rows."
    )
