# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device kernels of the drug-development family (lane nf-pharmadev, 2026-12-01): one thread per unit of
pharmadev/units.mojo (a subject or a curve), each over its own span of one workspace buffer. Only the GPU binding imports this
file."""
from max.gpu import block_dim, block_idx, thread_idx
from pkpd.bodies import FPtr, IPtr
from pharmadev.units import pd_nca_unit, pd_drc_unit, pd_pbpk_unit
from pharmadev.pbpk_bodies import pb_conc_tangent_unit  # lane w1121
from pharmadev.codes import PB_N
from pkpd.codes import PK_ROUTE_IV
from pkpd.engine import PkOptions
from pharmadev.be_bodies import WPtr, pd_be_metric, pd_be_ws_words


from core.launch_words import launch_tid as _tid


def pd_nca_kernel(t: FPtr, c: FPtr, off: IPtr, dose: FPtr, dur: FPtr, ws: FPtr, dst: FPtr, ist: IPtr,
                  subjects: Int32, rows: Int32, auc_method: Int32, route: Int32, min_points: Int32,
                  allow_tmax: Int32, first_tmax: Int32, adj_factor: Float32):
    var s = _tid()
    if s < Int(subjects):
        pd_nca_unit(Int(auc_method), Int(route), Int(min_points), allow_tmax != Int32(0), first_tmax != Int32(0),
                    adj_factor, t, c, off, dose, dur, ws, dst, ist, Int(rows), Int(subjects), s)


def pd_drc_kernel(dose: FPtr, resp: FPtr, wts: FPtr, start: FPtr, off: IPtr, ws: FPtr, params: FPtr, se: FPtr,
                  stats: FPtr, ist: IPtr, curves: Int32, model: Int32, p: Int32, max_iter: Int32, has_w: Int32,
                  has_start: Int32, rel_tol: Float32):
    var cv = _tid()
    if cv < Int(curves):
        pd_drc_unit(Int(model), Int(p), dose, resp, wts, has_w != Int32(0), start, has_start != Int32(0), off,
                    Int(max_iter), rel_tol, ws, params, se, stats, ist, cv)


def pd_be_kernel(test: WPtr, reference: WPtr, sequence: IPtr, ws: WPtr, dst: WPtr, err: IPtr, design: Int32,
                 n_t: Int32, n_r: Int32, metrics: Int32, alpha: UInt64, theta1: UInt64, theta2: UInt64):
    """Bioequivalence: one thread per metric (lane cov-nf-c-gpu-bayesbe, 2026-12-01), its workspace at
    ws + j pd_be_ws_words(n_t, n_r); the body pharmadev/be_bodies.mojo `pd_be_metric`, the host column's."""
    var j = _tid()
    if j < Int(metrics):
        var nt = Int(n_t)
        var nr = Int(n_r)
        pd_be_metric(Int(design), test, nt, reference, nr, sequence, Int(metrics), j, alpha, theta1, theta2,
                     ws.unsafe_offset(j * pd_be_ws_words(nt, nr)), dst, err)


def pd_pbpk_kernel[METHOD: Int](rf: FPtr, ri: IPtr, off: IPtr, phys: FPtr, dmod: FPtr, x0: FPtr, spec: IPtr,
                                dst: FPtr, conc: FPtr, stat: IPtr, ws: FPtr, piv: IPtr, subjects: Int32,
                                n_rec: Int32, mm: Int32, dense: Int32, max_steps: Int32, max_ss_iter: Int32,
                                rtol: Float32, atol: Float32, max_step: Float32, first_step: Float32,
                                ss_rtol: Float32, ss_atol: Float32, words: Int32):
    var s = _tid()
    if s < Int(subjects):
        var opt = PkOptions(PK_ROUTE_IV, PB_N, dense != Int32(0), rtol, atol, max_step, first_step, Int(max_steps),
                            ss_rtol, ss_atol, Int(max_ss_iter))
        pd_pbpk_unit[METHOD](opt, phys, mm != Int32(0), spec, rf, ri, off, dmod, x0, dst, conc, stat, ws, piv,
                             Int(words), Int(n_rec), s)


def pd_conc_kernel(sens: FPtr, amounts: FPtr, phys: FPtr, off: IPtr, dst: FPtr, subjects: Int32, dirs: Int32,
                   first_word: Int32):
    """pbpk_simulate's `concentration_sensitivities` on the device (lane w1121): one thread per unit (subject,
    direction), unit d S + i; the body pharmadev/pbpk_bodies.mojo `pb_conc_tangent_unit`, the host column's."""
    var u = _tid()
    var s = Int(subjects)
    if u < s * Int(dirs):
        pb_conc_tangent_unit(sens, amounts, phys, off, Int(dirs), Int(first_word), u % s, u // s, dst)
