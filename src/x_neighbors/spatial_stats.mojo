# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The stage chain of the spatial statistics (lane spatial-2, 2026-11-29): the stage ids after spatial_par.mojo's
graph stages (SP_NST) and the one dispatch the executors' second chain calls (x_neighbors/spatial_dev.mojo
`ss_kernel`, x_neighbors/spatial_host.mojo `ss_host_run`). Each statistic's stages are a contiguous range in its
own module; graph_par's scan and sort stages (ids 0 .. 4) stay on the first chain, so the drivers here call
`gp_sort` as it is.

  spatial_autocorr.mojo   SA_BASE .. SA_END - 1   Moran's I, Geary's C
  spatial_ripley.mojo     RP_BASE .. RP_END - 1   Ripley's F, G, K, L
  spatial_nhood.mojo      NH_BASE .. NH_END - 1   neighbourhood enrichment, co-occurrence

and, after spatial_par's later ranges, the grid stages RG / CG (lane spatial-3) and RF (lane spatial-4: Ripley's
F / G on the grids, the hull's blocks).
"""
from x_neighbors.graph_par import GA
from x_neighbors.spatial_autocorr import SA_BASE, SA_END, sa_item
from x_neighbors.spatial_ripley import RP_BASE, RP_END, rp_item
from x_neighbors.spatial_nhood import NH_BASE, NH_END, nh_item
from x_neighbors.spatial_par import SG_BASE, SG_END
from x_neighbors.spatial_ripley import RG_BASE, RG_END
from x_neighbors.spatial_nhood import CG_BASE, CG_END, CW_BASE, CW_END, NC_BASE, NC_END
from x_neighbors.spatial_par import SD_BASE, SD_END
from x_neighbors.spatial_ripley import RF_BASE, RF_END
from x_neighbors.spatial_psort import PS_BASE, PS_END, ps_item

comptime SS_FIRST = SA_BASE
comptime SS_END = NH_END
# lane spatial-3 (2026-11-29): the statistics' grid stages, after spatial_par's third chain (SG_BASE ..
# SG_END - 1, which starts after SS_END): the executors' fourth chain
comptime SS_GRID_FIRST = RG_BASE
comptime SS_GRID_END = CG_END
# lane spatial-4 (2026-11-29): Ripley's F / G grid and hull-block stages, after spatial_par's 3-D Delaunay
# range (SD_BASE .. SD_END - 1, which starts after SS_GRID_END): the executors' sixth chain
comptime SS_LATE_FIRST = RF_BASE
comptime SS_LATE_END = RF_END
# lane devices-gaps-a (2026-11-29): the permutation sort's stages (ids PS_BASE = CG_END .. PS_END - 1, in the gap
# below spatial-4's SD_BASE), the executors' last chain (merge-wave-11: tested after spatial-4's chains)
comptime SS_PSORT_FIRST = PS_BASE
comptime SS_PSORT_END = CW_END  # (and after them the co-occurrence stages CW_BASE .. CW_END - 1)
# lane w1379: nhood_enrichment's normalization='conditional' (NC_BASE = RF_END .. NC_END - 1), the executors' last chain
comptime SS_COND_FIRST = NC_BASE
comptime SS_COND_END = NC_END


@always_inline
def ss_item[S: Int](t: Int, g: GA):
    """Stage S's item t: the statistic module that owns S's range (a range without an owner has no item)."""
    comptime assert SG_BASE >= SS_END and RG_BASE == SG_END and CG_BASE == RG_END, "spatial stage ranges overlap"
    comptime assert SD_BASE >= CG_END and RF_BASE == SD_END, "spatial stage ranges overlap (lane spatial-4)"
    comptime if S >= SA_BASE and S < SA_END:
        sa_item[S](t, g)
    elif S >= RP_BASE and S < RP_END:
        rp_item[S](t, g)
    elif S >= NH_BASE and S < NH_END:
        nh_item[S](t, g)
    elif S >= RG_BASE and S < RG_END:
        rp_item[S](t, g)
    elif S >= CG_BASE and S < CG_END:
        nh_item[S](t, g)
    elif S >= RF_BASE and S < RF_END:
        rp_item[S](t, g)
    elif S >= PS_BASE and S < PS_END:
        # lane devices-gaps-a: the replicates' permutation sort across the threads (x_neighbors/spatial_psort.mojo)
        comptime assert PS_BASE == CG_END, "the permutation sort's range starts after the co-occurrence grid's"
        comptime assert PS_END <= SD_BASE, "the permutation sort's range overlaps spatial-4's 3-D Delaunay range"
        ps_item[S](t, g)
    elif S >= CW_BASE and S < CW_END:
        comptime assert CW_BASE == PS_END and CW_END <= SD_BASE, "the co-occurrence stages' range overlaps another"
        nh_item[S](t, g)
    elif S >= NC_BASE and S < NC_END:
        comptime assert NC_BASE == RF_END, "the conditional enrichment's range starts after every other"
        nh_item[S](t, g)
