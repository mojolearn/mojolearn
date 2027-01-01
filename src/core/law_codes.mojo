# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAWS' CODES (out of core/contin_laws.mojo and core/special_tails_eval.mojo, lane w969, 2026-12-27): the row numbers LAW_*, the
distribution codes ST_* and the methods'. WORDS AND NOTHING ELSE (lane w1434, 2027-01-01: the questions asked of a number moved to
core/law_kinds.mojo): every statement here is a `comptime` name, so a library's key holds the names its files import from here and no
other (tools/ops/mojo_words.py), and a code added for one law rebuilds the libraries that read a word it moves. A `def` or an import
here would key the whole file for every one of its importers again: it goes to core/law_kinds.mojo.

THE GROUPS (core/prep_stage_words.mojo LAW_CODE_* states the same cuts for the stages' op words). A law's bodies stand in the file
of its group, and the stages and kernels of a group's rows compile that file and no other group's (x_prep/launch_laws.mojo):
    0 ..  12  norm .. gamma and the seven first laws on whole numbers     core/law_six.mojo
   13 ..  48  core/contin_d64.mojo's 36                                   core/law_further.mojo
   49 ..  76  LAW_ALPHA .. LAW_JF_SKEW_T, 28 maps                         core/law_maps_first.mojo
   77 .. 104  LAW_KAPPA3 .. LAW_WRAPCAUCHY, 28 maps                       core/law_maps_more.mojo
  105 .. 129  the further laws on whole numbers, LAW_IRWINHALL .. LAW_LEVY_STABLE, poisson_binom and the two noncentral
              hypergeometric laws; from 130 on the continuous laws added later core/law_last.mojo
ADDING A LAW (lane w1434): its row LAW_LATER + k, LAW_COUNT one more, its name at the end of LATER_LAW_NAMES (core/law_later.mojo), its
body in the last group's table, its moments in core/law_moments_last.mojo. No other number here moves.
The numbers core/contin_d64.mojo and core/discrete_d64.mojo give their own rows are written here a second time, so that this file
imports neither; core/law_further.mojo, core/law_six.mojo and core/law_last.mojo hold them equal at compile time."""

#: core/contin_d64.mojo's CONT_COUNT, and those of its rows a question of core/law_kinds.mojo names
comptime LAW_FURTHER_COUNT = 36
comptime LAW_TRUNCNORM = 18
comptime LAW_VONMISES = 29
comptime LAW_NCT = 30
comptime LAW_NCX2 = 31
comptime LAW_NCF = 32

#: the rows after core/contin_d64.mojo's (scipy.stats' name, its shape parameters in SciPy's order)
comptime LAW_ALPHA = LAW_FURTHER_COUNT          # a
comptime LAW_ANGLIT = LAW_FURTHER_COUNT + 1
comptime LAW_ARCSINE = LAW_FURTHER_COUNT + 2
comptime LAW_ARGUS = LAW_FURTHER_COUNT + 3      # chi
comptime LAW_BETAPRIME = LAW_FURTHER_COUNT + 4  # a, b
comptime LAW_BRADFORD = LAW_FURTHER_COUNT + 5   # c
comptime LAW_BURR = LAW_FURTHER_COUNT + 6       # c, d
comptime LAW_BURR12 = LAW_FURTHER_COUNT + 7     # c, d
comptime LAW_COSINE = LAW_FURTHER_COUNT + 8
comptime LAW_CRYSTALBALL = LAW_FURTHER_COUNT + 9        # beta, m
comptime LAW_DGAMMA = LAW_FURTHER_COUNT + 10    # a
comptime LAW_DWEIBULL = LAW_FURTHER_COUNT + 11  # c
comptime LAW_ERLANG = LAW_FURTHER_COUNT + 12    # a
comptime LAW_EXPONNORM = LAW_FURTHER_COUNT + 13         # K
comptime LAW_FATIGUELIFE = LAW_FURTHER_COUNT + 14       # c
comptime LAW_FOLDCAUCHY = LAW_FURTHER_COUNT + 15        # c
comptime LAW_FOLDNORM = LAW_FURTHER_COUNT + 16  # c
comptime LAW_GENEXPON = LAW_FURTHER_COUNT + 17  # a, b, c
comptime LAW_GENGAMMA = LAW_FURTHER_COUNT + 18  # a, c
comptime LAW_GENHALFLOGISTIC = LAW_FURTHER_COUNT + 19   # c
comptime LAW_GENLOGISTIC = LAW_FURTHER_COUNT + 20       # c
comptime LAW_GENNORM = LAW_FURTHER_COUNT + 21   # beta
comptime LAW_GIBRAT = LAW_FURTHER_COUNT + 22
comptime LAW_HALFGENNORM = LAW_FURTHER_COUNT + 23       # beta
comptime LAW_HALFLOGISTIC = LAW_FURTHER_COUNT + 24
comptime LAW_HYPSECANT = LAW_FURTHER_COUNT + 25
comptime LAW_INVWEIBULL = LAW_FURTHER_COUNT + 26        # c
comptime LAW_JF_SKEW_T = LAW_FURTHER_COUNT + 27         # a, b
comptime LAW_KAPPA3 = LAW_FURTHER_COUNT + 28    # a
comptime LAW_KAPPA4 = LAW_FURTHER_COUNT + 29    # h, k
comptime LAW_KSTWOBIGN = LAW_FURTHER_COUNT + 30
comptime LAW_LAPLACE_ASYMMETRIC = LAW_FURTHER_COUNT + 31        # kappa
comptime LAW_LEVY = LAW_FURTHER_COUNT + 32
comptime LAW_LEVY_L = LAW_FURTHER_COUNT + 33
comptime LAW_LOGUNIFORM = LAW_FURTHER_COUNT + 34        # a, b
comptime LAW_LOMAX = LAW_FURTHER_COUNT + 35     # c
comptime LAW_MIELKE = LAW_FURTHER_COUNT + 36    # k, s
comptime LAW_MOYAL = LAW_FURTHER_COUNT + 37
comptime LAW_NAKAGAMI = LAW_FURTHER_COUNT + 38  # nu
comptime LAW_PEARSON3 = LAW_FURTHER_COUNT + 39  # skew
comptime LAW_POWERLOGNORM = LAW_FURTHER_COUNT + 40      # c, s
comptime LAW_POWERNORM = LAW_FURTHER_COUNT + 41         # c
comptime LAW_RDIST = LAW_FURTHER_COUNT + 42     # c
comptime LAW_RECIPINVGAUSS = LAW_FURTHER_COUNT + 43     # mu
comptime LAW_REL_BREITWIGNER = LAW_FURTHER_COUNT + 44   # rho
comptime LAW_RICE = LAW_FURTHER_COUNT + 45      # b
comptime LAW_SEMICIRCULAR = LAW_FURTHER_COUNT + 46
comptime LAW_SKEWCAUCHY = LAW_FURTHER_COUNT + 47        # a
comptime LAW_TRAPEZOID = LAW_FURTHER_COUNT + 48         # c, d
comptime LAW_TRUNCEXPON = LAW_FURTHER_COUNT + 49        # b
comptime LAW_TRUNCPARETO = LAW_FURTHER_COUNT + 50       # b, c
comptime LAW_TRUNCWEIBULL_MIN = LAW_FURTHER_COUNT + 51  # c, a, b
comptime LAW_TUKEYLAMBDA = LAW_FURTHER_COUNT + 52       # lam
comptime LAW_VONMISES_LINE = LAW_FURTHER_COUNT + 53     # kappa
comptime LAW_WALD = LAW_FURTHER_COUNT + 54
comptime LAW_WRAPCAUCHY = LAW_FURTHER_COUNT + 55        # c
#: (lane w808) the rows whose tails are an integral or a finite sum, their bodies core/contin_laws_integral.mojo's. They stand
#: after the discrete laws in the tables' codes (core/law_kinds.mojo `law_row`), so no earlier law's code moved.
comptime LAW_INTEGRAL_FIRST = LAW_FURTHER_COUNT + 56
comptime LAW_IRWINHALL = LAW_INTEGRAL_FIRST          # n
comptime LAW_KSONE = LAW_INTEGRAL_FIRST + 1          # n
comptime LAW_KSTWO = LAW_INTEGRAL_FIRST + 2          # n
comptime LAW_LANDAU = LAW_INTEGRAL_FIRST + 3
comptime LAW_NORMINVGAUSS = LAW_INTEGRAL_FIRST + 4   # a, b
comptime LAW_GENINVGAUSS = LAW_INTEGRAL_FIRST + 5    # p, b
comptime LAW_GENHYPERBOLIC = LAW_INTEGRAL_FIRST + 6  # p, a, b
comptime LAW_GAUSSHYPER = LAW_INTEGRAL_FIRST + 7     # a, b, c, z
comptime LAW_DPARETO_LOGNORM = LAW_INTEGRAL_FIRST + 8        # u, s, a, b
comptime LAW_STUDENTIZED_RANGE = LAW_INTEGRAL_FIRST + 9      # k, df
comptime LAW_LEVY_STABLE = LAW_INTEGRAL_FIRST + 10   # alpha, beta; its third word: 0 Nolan's S1 parameterization, 1 S0
#: (lane w1434) THE LAWS ADDED LATER take the rows from here on, and the codes from ST_LATER on: this number and every one above
#: it is fixed, so an added law moves no other law's row or code
comptime LAW_LATER = LAW_INTEGRAL_FIRST + 11
#: one past the last row: the one number of the rows that an added law raises. Only what holds every later law reads it
comptime LAW_COUNT = LAW_LATER

#: core/discrete_d64.mojo's DISC_FIRST and DISC_COUNT: its rows below the first are the seven that stand among the first codes
comptime COUNT_FIRST = 7
comptime COUNT_ROWS = 18

#: THE DISTRIBUTIONS' CODES, by which every table and stage names a law
comptime ST_NORM = 0
comptime ST_T = 1
comptime ST_CHI2 = 2
comptime ST_F = 3
comptime ST_BETA = 4
comptime ST_GAMMA = 5
#: the first continuous distributions are codes 0 .. ST_CONTINUOUS - 1 (the further ones ST_MORE ..)
comptime ST_CONTINUOUS = 6
#: lane w731: the discrete distributions, ST_CONTINUOUS + core/discrete_d64.mojo's row (their body)
comptime ST_BINOM = ST_CONTINUOUS
comptime ST_BERNOULLI = ST_CONTINUOUS + 1
comptime ST_POISSON = ST_CONTINUOUS + 2
comptime ST_GEOM = ST_CONTINUOUS + 3
comptime ST_NBINOM = ST_CONTINUOUS + 4
comptime ST_HYPERGEOM = ST_CONTINUOUS + 5
comptime ST_RANDINT = ST_CONTINUOUS + 6
#: lanes w745, w803: the further continuous distributions, ST_MORE + the row (the rows below LAW_FURTHER_COUNT are
#: core/contin_d64.mojo's)
comptime ST_MORE = ST_CONTINUOUS + COUNT_FIRST
#: lane w803: the further discrete distributions, ST_DISC_MORE + core/discrete_d64.mojo's row less its DISC_FIRST
comptime ST_DISC_MORE = ST_MORE + LAW_INTEGRAL_FIRST
#: lane w808: the rows from LAW_INTEGRAL_FIRST on (irwinhall .. levy_stable), after them poisson_binom (its
#: parameter is a list) and the two noncentral hypergeometric laws (four shape parameters: M, n, N, odds)
comptime ST_LAWS_LAST = ST_DISC_MORE + COUNT_ROWS - COUNT_FIRST
comptime ST_LEVY_STABLE = ST_LAWS_LAST + LAW_LEVY_STABLE - LAW_INTEGRAL_FIRST
comptime ST_STUDENTIZED_RANGE = ST_LAWS_LAST + LAW_STUDENTIZED_RANGE - LAW_INTEGRAL_FIRST
comptime ST_DISC_LAST = ST_LAWS_LAST + LAW_LATER - LAW_INTEGRAL_FIRST
comptime ST_POISSON_BINOM = ST_DISC_LAST
comptime ST_NCH_FISHER = ST_DISC_LAST + 1
comptime ST_NCH_WALLENIUS = ST_DISC_LAST + 2
#: (lane w1434) the codes of the continuous laws added later, ST_LATER + the row less LAW_LATER: laws of core/law_last.mojo's table
comptime ST_LATER = ST_DISC_LAST + 3
#: one past the last code. IT MOVES WITH EVERY ADDED LAW, so only what holds the last group's laws reads it (the table's END, and
#: a loop over every law). A file that asks whether a number can be a law's code compares with ST_DIST_ROOM, and the table or
#: the stage that holds the laws refuses a code it has none for
comptime ST_DIST_COUNT = ST_LATER + LAW_COUNT - LAW_LATER
#: the codes' room, a number no added law moves: every table of codes, operations and stages is laid out for so many
comptime ST_DIST_ROOM = 160
#: the first codes of the two halves of the maps
comptime ST_MAPS = ST_MORE + LAW_FURTHER_COUNT
comptime ST_MAPS_MORE = ST_MORE + LAW_KAPPA3

#: THE METHODS
comptime ST_CDF = 0
comptime ST_SF = 1
comptime ST_PPF = 2
comptime ST_ISF = 3
comptime ST_PDF = 4
comptime ST_LOGPDF = 5
#: audit w656a (SCIPY_NUMPY_ALIGNMENT T9: the methods of SciPy's frozen object whose function form is one of this
#: body's): scipy.stats' logcdf and logsf, the free slots 6 and 7 of each distribution's eight codes
comptime ST_LOGCDF = 6
comptime ST_LOGSF = 7
comptime ST_METHOD_COUNT = 8
