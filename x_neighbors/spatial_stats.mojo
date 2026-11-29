# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The stage chain of the spatial statistics (lane spatial-2, 2026-11-29): the stage ids after spatial_par.mojo's
graph stages (SP_NST) and the one dispatch the executors' second chain calls (x_neighbors/spatial_dev.mojo
`ss_kernel`, x_neighbors/spatial_host.mojo `ss_host_run`). Each statistic's stages are a contiguous range in its
own module; graph_par's scan and sort stages (ids 0 .. 4) stay on the first chain, so the drivers here call
`gp_sort` as it is.

  spatial_autocorr.mojo   SA_BASE .. SA_END - 1   Moran's I, Geary's C
  spatial_ripley.mojo     RP_BASE .. RP_END - 1   Ripley's F, G, K, L
  spatial_nhood.mojo      NH_BASE .. NH_END - 1   neighbourhood enrichment, co-occurrence
"""
from x_neighbors.graph_par import GA
from x_neighbors.spatial_autocorr import SA_BASE, SA_END, sa_item
from x_neighbors.spatial_ripley import RP_BASE, RP_END, rp_item
from x_neighbors.spatial_nhood import NH_BASE, NH_END, nh_item

comptime SS_FIRST = SA_BASE
comptime SS_END = NH_END


@always_inline
def ss_item[S: Int](t: Int, g: GA):
    """Stage S's item t: the statistic module that owns S's range (a range without an owner has no item)."""
    comptime if S >= SA_BASE and S < SA_END:
        sa_item[S](t, g)
    elif S >= RP_BASE and S < RP_END:
        rp_item[S](t, g)
    elif S >= NH_BASE and S < NH_END:
        nh_item[S](t, g)
