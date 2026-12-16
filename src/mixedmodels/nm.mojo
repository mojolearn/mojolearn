# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The family's one optimizer (lane nf-mixed, 2026-12-01): Nelder-Mead with SciPy's schedule, as an ask / tell
state machine, so the linear and the generalized mixed models drive the same decisions with their own objective.

THE SCHEDULE (SciPy `optimize.minimize(method="Nelder-Mead")`, adaptive=False, its coefficients rho 1, chi 2,
psi 1/2, sigma 1/2):
  * the start simplex: vertex 0 is x0; vertex k (1 .. n) is x0 with coordinate k - 1 times 1.05, or 0.00025 where
    that coordinate is 0;
  * an iteration orders the vertices by value (PINNED TIE RULE: a stable order, the earlier vertex first; SciPy's
    argsort is not stable), stops when max |x_k - x_0| <= xatol over every coordinate AND max |f_k - f_0| <= fatol
    (both tests on the words, `<=`), or when `maxiter` iterations ran, then reflects the worst vertex through the
    centroid of the others (summed in vertex order, then divided by n);
  * the accept tests are SciPy's, word for word: expand when f_r < f_0, keep the expansion when f_e < f_r; accept
    the reflection when f_0 <= f_r < f_{n-1}; an outside contraction (f_r < f_n) is kept when f_c <= f_r, an
    inside one when f_cc < f_n; otherwise every vertex but the best shrinks halfway toward it.
  * PINNED: a NaN objective is read as +infinity (it never wins a comparison).
The optimizer is SERIAL BY NATURE (every step reads the last); each objective evaluation it asks for runs across
the cores (the fold over groups of the model's own file). No Python, no module state.
"""
from mixedmodels.common import mul, mm_inf

comptime NM_INIT = 0
comptime NM_REFLECT = 1
comptime NM_EXPAND = 2
comptime NM_CONTRACT_OUT = 3
comptime NM_CONTRACT_IN = 4
comptime NM_SHRINK = 5
comptime NM_DONE = 6


struct MmNelderMead(Movable):
    """The simplex and where the schedule is. `trial` is the point whose value the next `tell` gives."""
    var n: Int
    var pts: List[Float64]
    var f: List[Float64]
    var trial: List[Float64]
    var centroid: List[Float64]
    var xr: List[Float64]
    var fr: Float64
    var phase: Int
    var k: Int
    var iters: Int
    var evals: Int
    var maxiter: Int
    var xatol: Float64
    var fatol: Float64
    var converged: Bool

    def __init__(out self, x0: List[Float64], maxiter: Int, xatol: Float64, fatol: Float64):
        var n = len(x0)
        var pts = List[Float64](length=(n + 1) * n if n > 0 else 1, fill=0.0)
        for k in range(n + 1):  # small-loop(vertices)
            for d in range(n):  # small-loop(coordinates)
                var v = x0[d]
                if k == d + 1:
                    v = mul(1.05, x0[d]) if x0[d] != 0.0 else 0.00025
                pts[k * n + d] = v
        self.n = n
        self.pts = pts^
        self.f = List[Float64](length=n + 1, fill=0.0)
        self.trial = x0.copy()
        self.centroid = List[Float64](length=n if n > 0 else 1, fill=0.0)
        self.xr = List[Float64](length=n if n > 0 else 1, fill=0.0)
        self.fr = 0.0
        self.phase = NM_INIT
        self.k = 0
        self.iters = 0
        self.evals = 0
        self.maxiter = maxiter
        self.xatol = xatol
        self.fatol = fatol
        self.converged = False

    def done(self) -> Bool:
        return self.phase == NM_DONE

    def best(self) -> List[Float64]:
        """Vertex 0 (the best after the last ordering)."""
        var out = List[Float64](length=self.n if self.n > 0 else 1, fill=0.0)
        for d in range(self.n):  # small-loop
            out[d] = self.pts[d]
        return out^

    def best_value(self) -> Float64:
        return self.f[0]

    def _set_trial_vertex(mut self, k: Int):
        for d in range(self.n):  # small-loop
            self.trial[d] = self.pts[k * self.n + d]

    def _replace_worst(mut self, src: List[Float64], value: Float64):
        var w = self.n
        for d in range(self.n):  # small-loop
            self.pts[w * self.n + d] = src[d]
        self.f[w] = value

    def _order(mut self):
        """Stable insertion sort of the vertices by value (ties keep the earlier vertex first)."""
        var n = self.n
        for i in range(1, n + 1):  # small-loop(vertices)
            var j = i
            while j > 0 and self.f[j] < self.f[j - 1]:  # small-loop: strict, so equal values keep their order
                var tf = self.f[j]
                self.f[j] = self.f[j - 1]
                self.f[j - 1] = tf
                for d in range(n):  # small-loop
                    var tp = self.pts[j * n + d]
                    self.pts[j * n + d] = self.pts[(j - 1) * n + d]
                    self.pts[(j - 1) * n + d] = tp
                j -= 1

    def _iterate(mut self):
        """Order, test the stop rules, then ask for the reflection."""
        var n = self.n
        self._order()
        if n == 0:
            self.converged = True
            self.phase = NM_DONE
            return
        var xspan = 0.0
        var fspan = 0.0
        for k in range(1, n + 1):  # small-loop(vertices)
            for d in range(n):  # small-loop
                var dx = abs(self.pts[k * n + d] - self.pts[d])
                if dx > xspan:
                    xspan = dx
            var df = abs(self.f[k] - self.f[0])
            if not (df <= fspan):
                fspan = df
        if xspan <= self.xatol and fspan <= self.fatol:
            self.converged = True
            self.phase = NM_DONE
            return
        if self.iters >= self.maxiter:
            self.phase = NM_DONE
            return
        self.iters += 1
        for d in range(n):  # small-loop(coordinates)
            var s = 0.0
            for k in range(n):  # small-loop(every vertex but the worst, in order)
                s += self.pts[k * n + d]
            self.centroid[d] = s / Float64(n)
        for d in range(n):  # small-loop
            # SciPy: (1 + rho) xbar - rho x_worst
            self.trial[d] = mul(2.0, self.centroid[d]) - self.pts[n * n + d]
        self.phase = NM_REFLECT

    def tell(mut self, value: Float64):
        """The objective at `trial`; advances the schedule and sets the next `trial` (or `done()`)."""
        var fx = value if value == value else mm_inf()
        self.evals += 1
        var n = self.n
        if self.phase == NM_INIT:
            self.f[self.k] = fx
            self.k += 1
            if self.k <= n:
                self._set_trial_vertex(self.k)
                return
            self._iterate()
            return
        if self.phase == NM_REFLECT:
            self.fr = fx
            for d in range(n):  # small-loop
                self.xr[d] = self.trial[d]
            if fx < self.f[0]:
                for d in range(n):  # small-loop
                    # (1 + rho chi) xbar - rho chi x_worst
                    self.trial[d] = mul(3.0, self.centroid[d]) - mul(2.0, self.pts[n * n + d])
                self.phase = NM_EXPAND
                return
            if fx < self.f[n - 1]:
                var keep = self.xr.copy()
                self._replace_worst(keep, fx)
                self._iterate()
                return
            if fx < self.f[n]:
                for d in range(n):  # small-loop
                    # (1 + psi rho) xbar - psi rho x_worst
                    self.trial[d] = mul(1.5, self.centroid[d]) - mul(0.5, self.pts[n * n + d])
                self.phase = NM_CONTRACT_OUT
                return
            for d in range(n):  # small-loop
                # (1 - psi) xbar + psi x_worst
                self.trial[d] = mul(0.5, self.centroid[d]) + mul(0.5, self.pts[n * n + d])
            self.phase = NM_CONTRACT_IN
            return
        if self.phase == NM_EXPAND:
            if fx < self.fr:
                var xe = self.trial.copy()
                self._replace_worst(xe, fx)
            else:
                var keep = self.xr.copy()
                self._replace_worst(keep, self.fr)
            self._iterate()
            return
        if self.phase == NM_CONTRACT_OUT or self.phase == NM_CONTRACT_IN:
            var kept = (fx <= self.fr) if self.phase == NM_CONTRACT_OUT else (fx < self.f[n])
            if kept:
                var xc = self.trial.copy()
                self._replace_worst(xc, fx)
                self._iterate()
                return
            # shrink every vertex but the best halfway toward it: sim[0] + sigma (sim[j] - sim[0])
            for k in range(1, n + 1):  # small-loop(vertices)
                for d in range(n):  # small-loop
                    self.pts[k * n + d] = self.pts[d] + mul(0.5, self.pts[k * n + d] - self.pts[d])
            self.k = 1
            self._set_trial_vertex(1)
            self.phase = NM_SHRINK
            return
        if self.phase == NM_SHRINK:
            self.f[self.k] = fx
            self.k += 1
            if self.k <= n:
                self._set_trial_vertex(self.k)
                return
            self._iterate()
            return
