# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A METHOD OF A SPREAD INTEGRATION IS (lane S11): the steps' common face, which the run (stiff/run.mojo) drives, and the two rules they
share. A method holds its vectors' addresses on the run's column and its step-size state; the decisions are taken on the host from norms, once
for all the states of a batch, which so share every step. A leaf of this directory's steps. State: none."""
from core.pinned_scalar import pk_m, pk_max, pk_min, pk_q, pk_sqrt
from pkpd.implicit_coefficients import _EPS32, _MIN_STEP_FLOOR
from pkpd.scalar_steps import pk_ulp_next
from spectral.krylov import KrylovOps
from stiff.system import StiffOps


trait StiffSteps:
    def begin[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], first: Float32, span: Float32) raises:
        """The method at time 0 from the state its `y` holds: `first` the first step, 0: the method's to choose."""
        ...

    def step[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], bound: Float32) raises -> Int:
        """One accepted step that does not pass `bound`: PK_ODE_OK, or why there is none."""
        ...

    def at[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], tl: Float32, dst: Int) raises:
        """The state at a time of the last step."""
        ...

    def slope_now[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O]) raises -> Int:
        """Where dy/dt at the time reached stands."""
        ...

    def state(self) -> Int:
        """Where the state at the time reached stands."""
        ...

    def now(self) -> Float32:
        """The time reached."""
        ...


@always_inline
def newton_bound(rtol: Float32) -> Float32:
    """SciPy's: max(10 EPS / rtol, min(0.03, rtol ** 0.5))."""
    return pk_max(pk_q(pk_m(Float32(10.0), _EPS32), rtol), pk_min(Float32(0.03), pk_sqrt(rtol)))


@always_inline
def least_step(t: Float32) -> Float32:
    return pk_max(pk_m(Float32(10.0), pk_ulp_next(t)), _MIN_STEP_FLOOR)
