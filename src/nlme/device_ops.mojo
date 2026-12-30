# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column's operations at one instantiation (lane nlme-light-1; the bodies of nlme/device_column.mojo's
`_device_*`, moved here unchanged but for the objective variant `L`, nlme/layout.mojo NLME_OBJ_*).

Generic over the width K (and the fit over L), so a binary compiles only the kernels of the instantiations it calls
(the device column nlme/device_column.mojo: the C library's GPU column and the native checks; the old per-binary
units nlme/route_device.mojo and nlme/unit_*_device.mojo were deleted by lane caps-behind-c). predict, simulate and SAEM's FOCEI backend never launch the Laplace kernel: NLME_OBJ_PLAIN."""
from nlme.layout import SP_METHOD, METHOD_FOCEI, NLME_OBJ_PLAIN
from nlme.records import NlmeRecords
from nlme.records_device import NlmeHandedRecords
from nlme.driver import NlmeFitResult, _phi32
from nlme.fit import NlmeRequest, nlme_fit_on, nlme_predict_on, nlme_simulate_on
from nlme.device_backend import NlmeDevice
from nlme.saem_types import SaemSettings, SaemFitResult, saem_classes, saem_words, saem_check
from nlme.saem_driver import saem_fit_on, saem_seed, SAEM_TAG_MCMC, SAEM_TAG_IS
from nlme.saem_device import SaemDevice


# `X` (lane w802; nlme/pk.mojo `HdWords`): the pass variant, as nlme/host_ops.mojo; every kernel a backend launches
# is that variant's instantiation.
def nlme_device_fit[K: Int, L: Int, X: Bool = False](var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
    var n_sub = rec.n_sub
    var be = NlmeDevice[K, L, X](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    var res = nlme_fit_on(be, req, n_sub)
    # the records back from the backend, and in the X variant the subjects' IDs it kept beside them (moves)
    swap(res.records, be.h_rec)
    comptime if X:
        swap(res.records.sub_id, be.h_ids)
    _ = be^
    return res^


def nlme_device_predict[K: Int, X: Bool = False](var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
    var be = NlmeDevice[K, NLME_OBJ_PLAIN, X](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    var dg = nlme_predict_on(be, req)
    _ = be^
    return dg^


def nlme_device_predict_handed[K: Int, X: Bool = False](
    mut h: NlmeHandedRecords, req: NlmeRequest, ids: List[Float32], etas: List[Float32], word: Int, into: Int
) raises -> List[Float32]:
    """`nlme_device_predict` over records built on the device (lane w839): the fitted etas are looked up there too, and
    only the answer, one word a record in input order, comes back (`into` negative: left in that slot)."""
    var be = NlmeDevice[K, NLME_OBJ_PLAIN, X](req.spec.copy(), req.fs.copy(), h.for_backend(), req.sh.q, req.sh.p)
    be.look_etas(h.sub_id, ids, etas, req.sh.q)
    var out = be.predicted(_phi32(req.phi), h.order, word, into)
    _ = be^
    return out^


def nlme_device_simulate[K: Int, X: Bool = False](var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
    var be = NlmeDevice[K, NLME_OBJ_PLAIN, X](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    var dv = nlme_simulate_on(be, req)
    _ = be^
    return dv^


def nlme_device_fit_saem[K: Int, X: Bool = False](var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
    # lane saem-1: SAEM's passes on their own device backend, the linearisation, conditional modes and
    # diagnostics on the family's FOCEI device backend. Lane devices-gaps-b: the records are uploaded ONCE, by
    # the FOCEI backend; SAEM's backend reads them through handles onto its buffers (one context, one queue).
    var n_sub = rec.n_sub
    var n_obs = rec.n_obs
    var ncov = rec.ncov
    saem_check(st, n_sub)
    var cls = saem_classes(req.spec, req.sh)
    var spec = req.spec.copy()
    spec[SP_METHOD] = Int32(METHOD_FOCEI)
    var be = NlmeDevice[K, NLME_OBJ_PLAIN, X](spec^, req.fs.copy(), rec^, req.sh.q, req.sh.p)
    # lane w802: the X variant's SAEM backend names a subject in its one refusal; the IDs the FOCEI backend kept
    var ids = List[Float32]()
    comptime if X:
        ids = be.h_ids.copy()
    var sb = SaemDevice[K, X](req.spec.copy(), req.fs.copy(), saem_words(cls, st, n_sub), n_sub, ncov, req.sh.p,
                           cls.bmask.copy(), st.n_chains, saem_seed(st.seed, SAEM_TAG_MCMC),
                           saem_seed(st.seed, SAEM_TAG_IS), be.d_rf.copy(), be.d_ri.copy(), be.d_off.copy(),
                           be.d_cov.copy(), ids^)
    var res = saem_fit_on(sb, be, req, st, cls, n_sub, n_obs)
    _ = be^
    _ = sb^
    return res^
