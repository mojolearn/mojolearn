# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A METHOD OF A SPREAD INTEGRATION IS (lane S11): the steps' common face, which the run (stiff/run.mojo) drives, and the two rules they
share. A method holds its vectors' addresses on the run's column and its step-size state; the decisions are taken on the host from norms, once
for all the states of a batch, which so share every step. E, the integration's word: its times and numbers are words of it (pkpd/width_steps.mojo).
A leaf of this directory's steps. State: none."""
from pkpd.implicit_coefficients import ode_eps
from pkpd.width_steps import oint, om, omax, omin, onum, oq, osqrt, oulp_next
from spectral.krylov import KrylovOps
from stiff.system import StiffOps


trait StiffSteps:
    comptime E: DType

    def begin[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.E], first: Scalar[Self.E],
                                                                 span: Scalar[Self.E]) raises:
        """The method at time 0 from the state its `y` holds: `first` the first step, 0: the method's to choose."""
        ...

    def step[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.E], bound: Scalar[Self.E]) raises -> Int:
        """One accepted step that does not pass `bound`: PK_ODE_OK, or why there is none."""
        ...

    def at[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.E], tl: Scalar[Self.E], dst: Int) raises:
        """The state at a time of the last step."""
        ...

    def slope_now[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.E]) raises -> Int:
        """Where dy/dt at the time reached stands."""
        ...

    def state(self) -> Int:
        """Where the state at the time reached stands."""
        ...

    def now(self) -> Scalar[Self.E]:
        """The time reached."""
        ...


@always_inline
def newton_bound[W: DType, //](rtol: Scalar[W]) -> Scalar[W]:
    """SciPy's: max(10 EPS / rtol, min(0.03, rtol ** 0.5))."""
    return omax(oq(om(oint[W](10), ode_eps[W]()), rtol), omin(onum[W, 0.03](), osqrt(rtol)))


@always_inline
def least_step[W: DType, //](t: Scalar[W]) -> Scalar[W]:
    """Ten spacings of the times at t, and at least ten times the word's smallest normal number."""
    var floor = onum[W, 2.2250738585072014e-307]() if W == DType.uint64 else onum[W, 1.1754943508222875e-37]()
    return omax(om(oint[W](10), oulp_next(t)), floor)
