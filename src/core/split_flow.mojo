# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ORDER OF THE FLOWS of a split Hamiltonian, once (lane S6): H = T(p) + V(q) is followed by turns of the flow of V, a KICK p + h F(q) with
F = -dV/dq, and that of T, a DRIFT q + h dT/dp. What a kick and a drift are is the caller's (`SplitFlow`): a sampler's log density and mass
matrix (bayes/samplers.mojo), a caller's energy (mechanics/step_body.mojo), an orbit's acceleration and velocity (astro/orbit.mojo).

    split_stage      a drift, the force where it ended, a kick: one stage of every such method
    split_leapfrog   half a kick, then one stage: the leapfrog, velocity Verlet or Stoermer-Verlet step

Every function is inlined into its caller's loop: no launch, no allocation, no state."""


trait SplitFlow:
    """One trajectory's position, momentum and the force at its position, and its two flows."""

    comptime W: DType  # the word of its numbers: float32, or a float64 as its 64 bits (pkpd/width_steps.mojo; lane S10c)

    def kick(mut self, h: Scalar[Self.W]):
        """p + h F, F the force held."""
        ...

    def drift(mut self, h: Scalar[Self.W]):
        """q + h dT/dp."""
        ...

    def force(mut self):
        """The force at q, held until the next call."""
        ...


@always_inline
def split_stage[S: SplitFlow](mut s: S, drift: Scalar[S.W], kick: Scalar[S.W]):
    """One stage: a drift of `drift`, the force there, a kick of `kick`."""
    s.drift(drift)
    s.force()
    s.kick(kick)


@always_inline
def split_leapfrog[S: SplitFlow](mut s: S, half: Scalar[S.W], h: Scalar[S.W]):
    """One leapfrog step of h, `half` its half; the force held is that at q, before and after."""
    s.kick(half)
    split_stage(s, h, half)
