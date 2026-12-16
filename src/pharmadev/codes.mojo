# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The drug-development family's codes and sizes (lane nf-pharmadev, 2026-12-01), ONE definition each. A leaf: no
import, so the door (bindings/pharmadev_native_door.mojo) reads them without pulling the bodies into its closure.

The family: non-compartmental analysis (pharmadev/nca_bodies.mojo), bioequivalence by two one-sided tests
(pharmadev/be_bodies.mojo, host float64), dose-response curve fitting (pharmadev/drc_bodies.mojo) and the
flow-limited whole-body PBPK model (pharmadev/pbpk_bodies.mojo, integrated by the pkpd family's dosing engine)."""

# ---------------------------------------------------------------- non-compartmental analysis
#: AUC interpolation (PKNCA's `auc.method`)
comptime PD_AUC_LINEAR = 0          # "linear": linear trapezoids everywhere
comptime PD_AUC_LINUP_LOGDOWN = 1   # "lin up/log down": log trapezoid where the concentration falls, both positive
comptime PD_AUC_LINLOG = 2          # "lin-log": linear before tmax, log from tmax on (both positive and different)

#: the dosing route (PKNCA's `route`)
comptime PD_ROUTE_EXTRAVASCULAR = 0
comptime PD_ROUTE_INTRAVASCULAR = 1

#: The output words of one subject, written column-major over the subjects (out[w * S + s]) so each parameter is one
#: contiguous row the door hands back as its own array. The names are PKNCA's with '.' written '_'.
comptime PD_NCA_CMAX = 0
comptime PD_NCA_TMAX = 1
comptime PD_NCA_TLAST = 2
comptime PD_NCA_CLAST_OBS = 3
comptime PD_NCA_AUCLAST = 4
comptime PD_NCA_AUMCLAST = 5
comptime PD_NCA_LAMBDA_Z = 6
comptime PD_NCA_R_SQUARED = 7
comptime PD_NCA_ADJ_R_SQUARED = 8
comptime PD_NCA_LAMBDA_Z_INTERCEPT = 9
comptime PD_NCA_LAMBDA_Z_TIME_FIRST = 10
comptime PD_NCA_SPAN_RATIO = 11
comptime PD_NCA_HALF_LIFE = 12
comptime PD_NCA_CLAST_PRED = 13
comptime PD_NCA_AUCINF_OBS = 14
comptime PD_NCA_AUCINF_PRED = 15
comptime PD_NCA_AUCPEXT_OBS = 16
comptime PD_NCA_AUCPEXT_PRED = 17
comptime PD_NCA_AUMCINF_OBS = 18
comptime PD_NCA_AUMCINF_PRED = 19
comptime PD_NCA_MRT_OBS = 20
comptime PD_NCA_CL_OBS = 21
comptime PD_NCA_VZ_OBS = 22
comptime PD_NCA_VSS_OBS = 23
comptime PD_NCA_WORDS = 24
#: int32 words of one subject: status, then lambda_z_n_points
comptime PD_NCA_INTS = 2

#: a subject's status word (non-compartmental analysis); the door raises by name for any of these but 0
comptime PD_OK = 0
comptime PD_ERR_TIME = 1     # a non-finite time, or times that do not increase strictly within a subject
comptime PD_ERR_CONC = 2     # a negative or infinite concentration (NaN is a missing sample and is skipped)
comptime PD_ERR_DOSE = 3     # a dose-response row with a negative or non-finite dose, non-finite response or weight <= 0

# ---------------------------------------------------------------- dose-response
#: the model (drc's `fct` names LL.4 and LL.5; DoseFinding's `emax` and `sigEmax`)
comptime PD_DRC_LL4 = 0
comptime PD_DRC_LL5 = 1
comptime PD_DRC_EMAX = 2
comptime PD_DRC_SIGEMAX = 3
#: the largest parameter count of a model
comptime PD_DRC_PMAX = 5

#: a curve's fit status (the curves of one call are fitted independently; a status is reported, never raised)
comptime PD_FIT_CONVERGED = 0     # the relative decrease of the residual sum of squares fell to rel_tol
comptime PD_FIT_STATIONARY = 1    # no step decreases the residual sum of squares at the largest damping (a minimum
                                  # at float32 resolution)
comptime PD_FIT_MAX_ITER = 2      # max_iter accepted steps without either test
comptime PD_FIT_TOO_FEW = 3       # no more observations than parameters
comptime PD_FIT_FAILED = 4        # a non-finite start or residual, or a singular system

#: float32 statistics words of one curve: rss, sigma (residual standard error)
comptime PD_DRC_STATS = 2
#: int32 words of one curve: status, iterations, residual degrees of freedom, row status (0 or PD_ERR_DOSE)
comptime PD_DRC_INTS = 4

# The Levenberg-Marquardt schedule (pinned: the same words on every column; MINPACK's scaled damping)
comptime PD_LM_LAMBDA0 = Float32(1.0e-3)
comptime PD_LM_DOWN = Float32(0.1)
comptime PD_LM_UP = Float32(10.0)
comptime PD_LM_LAMBDA_MIN = Float32(1.0e-12)
comptime PD_LM_LAMBDA_MAX = Float32(1.0e10)

# ---------------------------------------------------------------- PBPK
#: The states of the flow-limited whole-body model (amounts), in this order. The gut lumen is the oral dosing
#: compartment (CMT 1), the venous blood the intravenous one (CMT 2).
comptime PB_LUMEN = 0
comptime PB_VEN = 1
comptime PB_ART = 2
comptime PB_LUNG = 3
comptime PB_ADIPOSE = 4
comptime PB_BONE = 5
comptime PB_BRAIN = 6
comptime PB_HEART = 7
comptime PB_KIDNEY = 8
comptime PB_MUSCLE = 9
comptime PB_SKIN = 10
comptime PB_LIVER = 11
comptime PB_GUT = 12
comptime PB_SPLEEN = 13
comptime PB_REST = 14
comptime PB_N = 15

#: The physiology row of one subject (float32 words):
#:   volumes [0, 14): venous, arterial, lung, adipose, bone, brain, heart, kidney, muscle, skin, liver, gut, spleen,
#:                    rest (the states PB_VEN .. PB_REST, L)
#:   flows  [14, 25): adipose, bone, brain, heart, kidney, muscle, skin, gut, spleen, hepatic artery, rest (L/h);
#:                    the cardiac output is their sum (every arterial outflow returns to the venous blood)
#:   Kp     [25, 37): lung, adipose, bone, brain, heart, kidney, muscle, skin, liver, gut, spleen, rest
#:   drug   [37, 44): blood-to-plasma ratio, fraction unbound, hepatic intrinsic clearance (unbound, L/h), renal
#:                    clearance (plasma, L/h), first-order absorption rate ka (1/h), Vmax (amount/h), Km
#:                    (concentration; Vmax and Km are read only when the saturable hepatic term is on)
comptime PB_V0 = 0
comptime PB_NV = 14
comptime PB_Q0 = 14
comptime PB_NQ = 11
comptime PB_KP0 = 25
comptime PB_NKP = 12
comptime PB_BP = 37
comptime PB_FU = 38
comptime PB_CLINT = 39
comptime PB_CLR = 40
comptime PB_KA = 41
comptime PB_VMAX = 42
comptime PB_KM = 43
comptime PB_PHYS = 44

#: The engine parameter row of one subject (the pkpd engine's layout, pkpd/rhs_bodies.mojo): the column-major rate
#: matrix, then the Michaelis-Menten term's Vmax, Km and volume.
comptime PB_PRM = PB_N * PB_N + 3
#: Concentration columns of a record: one per state (the lumen column holds its amount) and the venous plasma.
comptime PB_CONC = PB_N + 1
