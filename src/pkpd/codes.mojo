# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pharmacometrics numerics' codes and sizes (lane pk-ode-1, 2026-11-29), ONE definition each: read by the
stats library only (pkpd, pmx, pharmadev, nlme, optimize). A caller in another library reads pkpd/expm_call.mojo (the
matrix exponential's status and PK_NMAX, moved there unchanged by lane w814), so a new dosing code rebuilds the stats
library alone."""
# PK_NMAX, the largest state count of a subject: defined in the leaf, re-exported here for this package's importers
from pkpd.expm_call import PK_NMAX

#: Largest matrix order the exponential body takes: a state system plus its one input column (the augmented form).
comptime PK_MMAX = PK_NMAX + 1

# the propagators of the event engine (pkpd/engine.mojo)
comptime PK_METHOD_ANALYTIC3 = 0
comptime PK_METHOD_EXPM = 1
comptime PK_METHOD_RK45 = 2
comptime PK_METHOD_BDF = 3
# lane pkpd-unify-1: a closed-form linear model in modal form whose state lives outside the workspace (the population
# estimator's jets over the structural parameters, nlme/pk.mojo `PkModal`); the engine's event logic is the same.
comptime PK_METHOD_MODAL = 4
# lane w741: integrate.solve_ivp's other two explicit Runge-Kutta pairs (optimize/ivp_body.mojo); the engine runs neither
comptime PK_METHOD_RK23 = 5
comptime PK_METHOD_DOP853 = 6
comptime PK_METHOD_RADAU = 7  # lane w741a: and its implicit Runge-Kutta method (Radau IIA, order 5)
# lane w802: PK_METHOD_MODAL with the dose records the estimators did not serve before it (pkpd/engine.mojo "THE TWO
# MODAL VARIANTS"): the steady-state infusion record, infusions told to the state with their kind and duration, and
# the earlier infusions of a steady-state regimen held as one train. A fit whose records need none of that runs
# PK_METHOD_MODAL, whose operations are the ones it had before the lane.
comptime PK_METHOD_MODAL_X = 8
# lane w1116: THE TANGENT RUNS, asked only by a caller who wants sensitivities (pkpd/tangent_bodies.mojo; a request
# of any method above runs the statements it ran before these codes). A tangent unit is one subject along ONE
# direction of its parameters: 2 m states, the m amounts x and their directional derivative s, and a parameter row
# of two halves, the subject's own row and the direction's.
#   PK_METHOD_RK45_TANGENT  the engine's RK45 over the tangent system: the step sizes, the accept / reject decisions
#                           and the steady-state test read the amounts alone, so x takes the steps of the plain run
#                           word for word and s is the exact derivative of those steps;
#   PK_METHOD_BDF_TANGENT   the engine's BDF over the tangent system, x and s both under its error and Newton tests
#                           (an implicit step's derivative is no better than its Newton tolerance, so s is held to
#                           the tolerances instead);
#   PK_METHOD_EXPM_TANGENT  the engine's linear propagator (PK_METHOD_EXPM's statements) on the 2 m x 2 m matrix
#                           [[K, 0], [dK, K]], with the wider pivot rows below; an instantiation of its own since
#                           lane w1116c, for what a dose gives the derivative's compartments along a bioavailability
#                           or lag direction (pkpd/engine.mojo THE DOSE DIRECTIONS).
comptime PK_METHOD_RK45_TANGENT = 9
comptime PK_METHOD_BDF_TANGENT = 10
comptime PK_METHOD_EXPM_TANGENT = 11
#: Largest state count of a tangent unit, and the pivot words of one (the exponential's matrix has one column more).
comptime PK_TANGENT_NMAX = 2 * PK_NMAX
comptime PK_TANGENT_PIV = 2 * PK_MMAX

# a subject's status word
comptime PK_OK = 0
comptime PK_ERR_RECORD = 1
comptime PK_ERR_RATE = 2
comptime PK_ERR_DEGENERATE = 3
comptime PK_ERR_MAX_STEPS = 4
comptime PK_ERR_TOO_SMALL = 5
comptime PK_ERR_NONFINITE = 6
comptime PK_ERR_SS = 7
comptime PK_ERR_QUEUE = 8
comptime PK_ERR_SINGULAR = 9
comptime PK_ERR_SS2_LAG = 10
comptime PK_ERR_PARAMS = 11

#: Words of a subject's statistics row: status, failing row, nfev, njev, nlu, nsteps.
comptime PK_STAT_WORDS = 6
#: Float32 and int32 words of one record row (TIME, AMT, RATE, II; EVID, CMT, SS, ADDL).
comptime PK_REC_F = 4
comptime PK_REC_I = 4

# ---- how an infusion's rate and duration were given (lane w802): what the engine tells a modal state of each
# infusion (pkpd/engine.mojo `PkModalState.modal_stream`), so a state whose bioavailability, rate or duration carries
# derivatives can rebuild them from the record's kind
comptime PK_RATE_GIVEN = 0      # RATE > 0: the rate is the record's, the duration F AMT / RATE
comptime PK_RATE_MODELLED = 1   # RATE -1: the rate is the compartment's R, the duration F AMT / R
comptime PK_DUR_MODELLED = 2    # RATE -2: the duration is the compartment's D, the rate F AMT / D

# the closed-form model (pkpd/linear3_bodies.mojo)
comptime PK_ROUTE_IV = 0
comptime PK_ROUTE_ORAL = 1
#: Words of a subject's parameter row for the closed-form model: CL, V1, Q2, V2, Q3, V3, KA.
comptime PK3_PARAMS = 7

# the matrix exponential's status (PK_EXPM_*): pkpd/expm_call.mojo

# the right-hand-side term catalogue (pkpd/rhs_bodies.mojo)
comptime PK_TERM_MM = 1
comptime PK_TERM_IDR = 2
comptime PK_TERM_TMDD = 3
comptime PK_TERM_ZERO = 4
comptime PK_TERM_TRANSIT = 5
comptime PK_TERM_WORDS = 5
comptime PK_TERMS_MAX = 8


@always_inline
def pk_term_params(code: Int) -> Int:
    """Parameter words of one term."""
    if code == PK_TERM_MM:
        return 3
    if code == PK_TERM_IDR:
        return 6
    if code == PK_TERM_TMDD:
        return 2
    return 1
