# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`MiniBatchNMF.fit_transform`, `partial_fit` and `transform` as ONE native operation each (lane w736, 2026-12-23),
on `RKit` as NMF's (x_decomp/nmf_owner.mojo `nmf_run`): X's finite and negativity test in one total, NMF's
initialization, the mini-batch solver (`DecompDev.nmf_batch`: x_decomp/nmf_batch.mojo or its device twin) and, for a
fit, NMF's reconstruction error. The solver reads X where it is: the pool id the test left it in on a GPU binding."""
from x_decomp.cells import F32Ptr
from x_decomp.exec_trait import Exec
from x_decomp.pca_randomized import RDev, RKit
from x_decomp.decomp_owner_kit import DecompDev
from x_decomp.nmf_batch_words import NMF_BATCH_FIRST, NMF_BATCH_FIT, NMF_BATCH_SOLVE
from x_decomp.nmf_native_api import NMFBatchRequest, NMFBatchResult
from x_decomp.nmf_owner import _any_negative, _check_start, _err, _init, _nonfinite_or_negative
from x_decomp.nmf_words import NMF_INIT_GIVEN

comptime _NEGATIVE = "ValueError: Negative values in data passed to MiniBatchNMF (input X)"


def nmf_batch_owner_run[E: Exec, D: RDev, RES: Bool, X: DecompDev](
    r: NMFBatchRequest, x: F32Ptr, x_dev: Int
) raises -> NMFBatchResult:
    """One request over x (rows x features: the host words at `x`, or the caller's pool id `x_dev`). A non-finite X
    under `test_finite` stops it with nothing written (`finite` 1; the member refuses)."""
    if x_dev >= 0 and not RES:
        raise Error("x_decomp: a resident X needs a GPU binding")
    var n = r.rows
    var d = r.features
    var nc = r.components
    var kit = RKit[E, D, RES]()
    try:
        var m = kit.add(Int(x) if x_dev < 0 else 0, x_dev, n, d)
        if r.test_finite:
            var verdict = _nonfinite_or_negative(kit, m)
            if verdict == 1:
                kit.close()
                return NMFBatchResult(0, 0.0, 1)
            if verdict == 2:
                raise Error(_NEGATIVE)
        elif _any_negative(kit, m):
            raise Error(_NEGATIVE)
        var w: Int
        var h: Int
        var fits = r.what == NMF_BATCH_FIT
        # lane w1042: W asked into a hand-off slot (a negative `w_output`) starts and stays on the device
        var stays = False
        comptime if RES:
            stays = r.w_output < 0
        if fits or r.what == NMF_BATCH_FIRST:
            if r.initialization == NMF_INIT_GIVEN:
                w = kit.add(r.w_initial, -1, n, nc)
                h = kit.add(r.h_initial, -1, nc, d)
                _check_start(kit, h, "H")
                _check_start(kit, w, "W")
            else:
                var started = _init[E, D, RES, X](kit, m, nc, r.initialization, r.seed)
                w = started[0]
                h = started[1]
            h = kit.copy_host(h)
            if fits and not stays:
                w = kit.copy_host(w)
        else:
            var fitted = kit.add(r.h_initial, -1, nc, d)
            h = kit.copy_host(fitted)
            var solves = r.what == NMF_BATCH_SOLVE
            if stays:  # (a transform: the solve writes every word)
                w = kit.device_output(n, nc)
            else:
                w = kit.zeros(n if solves else 1, nc if solves else 1)  # a later partial_fit reads no W
        # the accumulators, in the request's own stores (a word of the kit's for a solve, which has none)
        var spare = kit.zeros(1, 1)
        var pa = F32Ptr(unsafe_from_address=r.numerator) if r.numerator != 0 else kit.ptr(spare)
        var pb = F32Ptr(unsafe_from_address=r.denominator) if r.denominator != 0 else kit.ptr(spare)
        var id = -1
        comptime if RES:
            id = kit.mats[m].dev  # -1 when the test left X on the host
        # read first: `kit.ptr` borrows the kit mutably, and would bring a device X home
        var px = F32Ptr(unsafe_from_address=Int(0)) if id >= 0 else kit.ptr(m)
        var w_id = kit.device(w) if stays else -1
        # (`pw` is not read beside a `w_id`: the spare word)
        var steps = X.nmf_batch(px, id, kit.ptr(spare if stays else w), kit.ptr(h), pa, pb, n, d, nc, r.what, r.args, w_id)
        var err = Float64(0.0)
        if fits:
            err = _err(kit, m, w, h, r.args.beta)
        if r.w_output != 0:
            kit.copy_out(w, F32Ptr(unsafe_from_address=r.w_output), n * nc)
        if r.h_output != 0:
            kit.copy_out(h, F32Ptr(unsafe_from_address=r.h_output), nc * d)
        kit.close()
        return NMFBatchResult(steps, err, 0)
    except error:
        kit.close()
        raise error^
