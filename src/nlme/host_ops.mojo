# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column's operations at one instantiation (lane nlme-light-1; the bodies of nlme/host_column.mojo's
`_host_*`, moved here unchanged but for the objective variant `L`, nlme/layout.mojo NLME_OBJ_*).

Every function is generic over the width K (and the fit over L), so a binary compiles only the instantiations it
calls: the host column (nlme/host_column.mojo: the C library's CPU column and the native checks) calls every one
(the old per-binary units nlme/route_host.mojo and nlme/unit_*_host.mojo were deleted by lane caps-behind-c). predict, simulate and SAEM's FOCEI backend never
evaluate a Laplace objective, so they run the FO / FOCE / FOCEI instantiation (NLME_OBJ_PLAIN; before this lane they
ran the backend that compiled both and evaluated neither Laplace)."""
from nlme.layout import SP_METHOD, METHOD_FOCEI, NLME_OBJ_PLAIN
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeRequest, nlme_fit_on, nlme_predict_on, nlme_simulate_on
from nlme.host_backend import NlmeHost
from nlme.saem_types import SaemSettings, SaemFitResult, saem_classes, saem_words, saem_check
from nlme.saem_driver import saem_fit_on, saem_seed, SAEM_TAG_MCMC, SAEM_TAG_IS
from nlme.saem_host import SaemHost


# `X` (lane w802; nlme/pk.mojo `HdWords`): the pass variant, a compile-time word like the width, picked once per
# public call from the admitted records (nlme/column_route.mojo `nlme_dose_x`). X False is the instantiation every
# call ran before the lane.
def nlme_host_fit[K: Int, L: Int, X: Bool = False](var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
    var n_sub = rec.n_sub
    var be = NlmeHost[K, L, X](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    var res = nlme_fit_on(be, req, n_sub)
    swap(res.records, be.rec)  # the records back from the backend (a move: `NlmeFitResult.records`)
    return res^


def nlme_host_predict[K: Int, X: Bool = False](var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
    var be = NlmeHost[K, NLME_OBJ_PLAIN, X](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    return nlme_predict_on(be, req)


def nlme_host_simulate[K: Int, X: Bool = False](var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
    var be = NlmeHost[K, NLME_OBJ_PLAIN, X](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    return nlme_simulate_on(be, req)


def nlme_host_fit_saem[K: Int, X: Bool = False](var rec: NlmeRecords, req: NlmeRequest,
                                                st: SaemSettings) raises -> SaemFitResult:
    # lane saem-1: SAEM's passes on their own backend (a copy of the records), the linearisation,
    # conditional modes and diagnostics on the family's FOCEI backend (the records themselves)
    var n_sub = rec.n_sub
    var n_obs = rec.n_obs
    saem_check(st, n_sub)
    var cls = saem_classes(req.spec, req.sh)
    var sb = SaemHost[K, X](req.spec.copy(), req.fs.copy(), saem_words(cls, st, n_sub), rec, req.sh.p, cls.bmask.copy(),
                         st.n_chains, saem_seed(st.seed, SAEM_TAG_MCMC), saem_seed(st.seed, SAEM_TAG_IS))
    var spec = req.spec.copy()
    spec[SP_METHOD] = Int32(METHOD_FOCEI)
    var be = NlmeHost[K, NLME_OBJ_PLAIN, X](spec^, req.fs.copy(), rec^, req.sh.q, req.sh.p)
    return saem_fit_on(sb, be, req, st, cls, n_sub, n_obs)
