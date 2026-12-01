# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the Laplace objective by directional passes (lane laplace-scratch-1, experimental): the five
stages of experiments/laplace_scratch/lap.mojo in order, and `LapHost`, a backend that answers the outer optimiser
with them so a whole fit can be compared with the present method's.

Serial on the host by design: a measurement driver for the laptop inside its core limit (one process, one core).
The product form runs each stage's units through `host_parallelize` as nlme/host_backend.mojo does."""
from nlme.layout import MQ, OUT_STRIDE, OUT_LO
from nlme.host_backend import NlmeHost, _fp, _ip, host_column_sums
from nlme.driver import NlmeBackend
from nlme.jet import NlmeArena
from nlme.spec import NF, NI
from experiments.laplace_scratch.pkh import HdLayout
from experiments.laplace_scratch.hd import HW
from experiments.laplace_scratch.lap import (
    NP2, NP3, CW, lap_stage_search, lap_stage_pair, lap_stage_mid, lap_stage_trace, lap_stage_final,
)


def host_stages(sp: NI, fsp: NF, php: NF, rfp: NF, rip: NI, offp: NI, cov: NF, ncov: Int, n_sub: Int, eta_in: NF,
                eta: NF, y: NF, want_grad: Bool):
    """The five stages on the host: the bodies the device kernels run, in the same order. `eta_in`: the warm start,
    `eta`: the etas found, `y`: OUT_STRIDE words a subject."""
    var r2 = List[Float32](length=n_sub * NP2 * HW, fill=Float32(0.0))
    var r3 = List[Float32](length=n_sub * NP3 * HW, fill=Float32(0.0))
    var carry = List[Float32](length=n_sub * CW, fill=Float32(0.0))
    var lw = List[Float32](length=HdLayout.WORDS, fill=Float32(0.0))
    var lp = _fp(lw)
    var ar = NlmeArena(lp, lp + HdLayout.E)
    for t in range(n_sub):
        lap_stage_search(sp, fsp, php, rfp, rip, offp, cov, ncov, eta_in, eta, t, ar)
    for g in range(n_sub * NP2):
        lap_stage_pair(sp, fsp, php, rfp, rip, offp, cov, ncov, eta, _fp(r2), g // NP2, g % NP2, ar)
    for t in range(n_sub):
        lap_stage_mid(sp, fsp, php, cov, ncov, eta, _fp(r2), _fp(carry), y, t)
    if want_grad:
        for g in range(n_sub * NP3):
            lap_stage_trace(sp, fsp, php, rfp, rip, offp, cov, ncov, eta, _fp(carry), _fp(r3), g // NP3, g % NP3, ar)
        for t in range(n_sub):
            lap_stage_final(sp, fsp, php, cov, ncov, eta, _fp(carry), _fp(r3), y, t)
    _ = lw^
    _ = carry^
    _ = r3^
    _ = r2^


struct LapHost[K: Int](NlmeBackend):
    """The present host backend with its Laplace objective replaced by the directional passes: `evaluate` writes the
    per-subject words and the trial etas where the present one writes them, so every other pass (cross products,
    diagnostics, shrinkage, simulation) is the present backend's own."""
    var h: NlmeHost[Self.K]

    def __init__(out self, var h: NlmeHost[Self.K]):
        self.h = h^

    def evaluate(mut self, phi: List[Float32], want_grad: Bool) raises -> List[Float32]:
        self.h._set_phi(phi)
        var ein = self.h._acc()
        var eout = self.h._trial()
        host_stages(_ip(self.h.spec), _fp(self.h.fs), _fp(self.h.phi), _fp(self.h.rec.rf), _ip(self.h.rec.ri),
                    _ip(self.h.rec.sub_off), _fp(self.h.rec.sub_cov), self.h.rec.ncov, self.h.rec.n_sub, ein, eout,
                    _fp(self.h.out), want_grad)
        return host_column_sums(_fp(self.h.out), self.h.rec.n_sub, OUT_STRIDE, OUT_STRIDE, OUT_LO)

    def accept(mut self) raises:
        self.h.accept()

    def cross_products(mut self, p: Int) raises -> List[Float32]:
        return self.h.cross_products(p)

    def diagnostics(mut self, phi: List[Float32], posthoc: Bool, residuals: Bool) raises -> List[Float32]:
        return self.h.diagnostics(phi, posthoc, residuals)

    def stats(mut self, q: Int) raises -> List[Float32]:
        return self.h.stats(q)

    def etas(mut self) raises -> List[Float32]:
        return self.h.etas()

    def ebv(mut self, phi: List[Float32], q: Int) raises -> List[Float32]:
        return self.h.ebv(phi, q)

    def set_etas(mut self, eta: List[Float32]) raises:
        self.h.set_etas(eta)

    def simulate(mut self, phi: List[Float32], seed: UInt64, n_rep: Int) raises -> List[Float32]:
        return self.h.simulate(phi, seed, n_rep)
