# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The units of the drug-development family (lane nf-pharmadev, 2026-12-01): one subject's non-compartmental
analysis, one dose-response curve. The device kernels (pharmadev/kernels.mojo, one thread per unit) and the host column
(pharmadev/pharmadev_host_run.mojo, contiguous unit ranges across the host cores) call these same functions over
their own spans of one workspace buffer, so a unit never waits on another and the two columns write the same words.
No GPU import: both bindings compile this file."""
from pkpd.bodies import FPtr, IPtr
from pharmadev.nca_bodies import pd_nca_subject
from pharmadev.drc_bodies import pd_drc_curve


@always_inline
def pd_nca_unit(auc_method: Int, route: Int, min_points: Int, allow_tmax: Bool, first_tmax: Bool,
                adj_factor: Float32, t: FPtr, c: FPtr, off: IPtr, dose: FPtr, dur: FPtr, ws: FPtr, dst: FPtr,
                ist: IPtr, rows: Int, subjects: Int, s: Int):
    """Subject s: rows [off[s], off[s + 1]) (the door built the offsets: ascending, inside [0, rows])."""
    pd_nca_subject(auc_method, route, min_points, allow_tmax, first_tmax, adj_factor, t, c, Int(off[s]),
                   Int(off[s + 1]), rows, dose[s], dur[s], ws, dst, ist, s, subjects)


@always_inline
def pd_drc_unit(model: Int, p: Int, dose: FPtr, resp: FPtr, wts: FPtr, has_w: Bool, start: FPtr, has_start: Bool,
                off: IPtr, max_iter: Int, rel_tol: Float32, ws: FPtr, params: FPtr, se: FPtr, stats: FPtr, ist: IPtr,
                cv: Int):
    """Curve cv: rows [off[cv], off[cv + 1])."""
    pd_drc_curve(model, p, dose, resp, wts, has_w, start, has_start, off, max_iter, rel_tol, ws, params, se, stats, ist,
                 cv)
