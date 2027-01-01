# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FITS AND THE NEGATIVE LOG LIKELIHOOD (lane w745, 2026-12-23; its audit w745a: every continuous distribution, the
method of moments and nnlf): scipy.stats.<d>.fit(data, f0=, .., floc=, fscale=, method=) and .nnlf(theta, x), the typed entry
of the table "mojolearn.stats.fit.v1" (metricsfn/function_rows_stats_fit.mojo routes it).

THE OPERATIONS: d the fit of distribution d (core/special_tails_eval.mojo ST_NORM .., ST_MORE + CONT_*; the discrete codes are
none), SF_FN_NNLF + d its nnlf.
THE REQUEST (borrowed for the call):
  addresses (SF_FN_ADDRESSES): 0 the data (the fits: float32; nnlf: float64), any rank, read flat; 1 nnlf's theta (float64)
  ints (SF_FN_INTS): 0 the data's rank, 1 .. 8 its extents, 9 the method (0 'MLE', 1 'MM'), 10 .. 14: 1 where f0, f1, f2, floc,
    fscale is given (0: None), 15 theta's rank, 16 .. 23 its extents, 24 .. 28: 1 where a starting guess is given, of the
    shapes, loc and scale, 29: 1 where the data are CensoredData's rows (low, high), 30: 1 where f3 is given, 31: where the
    fourth shape's guess is, 32 the data's dtype word, 33 theta's
  floats (SF_FN_FLOATS): 0 .. 2 f0, f1, f2, 3 floc, 4 fscale, 5 .. 9 the starting guesses, 10 f3, 11 the fourth shape's guess
THE RESULT: a fit's shape parameters by their names, loc, scale; nnlf's `result`.

THE ESTIMATES (y = x - loc). Closed from sums: norm, expon, uniform, halfnorm, laplace (the median), lognorm, loglaplace,
pareto, powerlaw, invgauss, johnsonsu and johnsonsb (the normal law of asinh z and logit z). One scalar root of two sums:
gamma, and through it chi2 (a = df / 2), chi (y^2), invgamma (1 / y) and loggamma at a given scale (e^(x / scale)); beta; the
von Mises kappa. Roots over the data by the units of x_prep/stats_fit.mojo: gumbel_r, gumbel_l (-x), weibull_min and
weibull_max (-log |y|), logistic, fisk (log y), rayleigh, maxwell, cauchy, halfcauchy.
THE SEARCH (lane w774, `_search`): every other free set of every law, among them a free loc of the laws on one side of it and t,
f, triang, genextreme, genpareto, truncnorm, exponweib, exponpow, gompertz, nct, ncx2, ncf and skewnorm whole. It is SciPy's
own method, rv_continuous.fit: the start of the law's `_fitstart` (`_start`), then scipy.optimize.fmin on the penalized
negative log likelihood over the free parameters, one fixed start and one fixed order, so one answer. It ends at a local
maximum of the likelihood near the start, as SciPy's does, or where fmin's 200 evaluations a parameter end it (a likelihood
that grows without bound as loc nears the data has no other end). The Cauchy law comes to it where half of its data or more
are one value (lane w778).
THE LOCATION'S EQUATION (`_lognorm_edge`, `_pareto_edge`, `_powerlaw_edge`): with loc free SciPy overrides these three fits
with an equation in loc and brackets it from the smallest value outwards; so here, the bracket's points evaluated together
and narrowed in one program, the search where the equation has no root.
THE METHOD OF MOMENTS matches as many raw moments as there are free parameters, as SciPy: SciPy's formulas for gamma,
weibull_min and skewnorm; closed for the laws with no shape parameter that have moments, and at a given loc for chi2, lognorm,
invgamma, invgauss, pareto, powerlaw and beta; else SciPy's objective, the squared relative errors of the moments, by the
search over scalars (`_moment_search`).
THE STARTING GUESSES (SciPy's positional shapes, loc= and scale=) are where a search starts, and a Pareto's bracket. A guess
the estimate has no use for (a formula, a bracketed root, a held parameter), which SciPy ignores, is named in a notice.

WHAT IS REFUSED. Every parameter held, data that are not finite or outside a held support, a search that ends outside the
law's parameters, a law without the moments to match, data all equal where a closed scale would be 0, in SciPy's words where
it has them.

THE GPU PATH: one x_prep program for the sums, a second for a root over the data (both on this library's transport,
fn_select_plan), a program every _SEARCH_ROUNDS iterations of a search, whose steps are its own stages: the host reads the
simplex between two programs only. The host forms a few scalars from the summed answers over binary64 words (the same words
on every column).
AN ARRAY THAT LIES ON THE DEVICE (lane w1279; x_prep/stats_lent.mojo): the data and nnlf's theta are read where they lie, as slots
that the programs copy device to device; nnlf's number is made by its program's last stage and stays there. So do a fit's parameters
where a program of the fit makes them (`_Held.left`, audit w1303): a search's best vertex (`_Leaves`), and with nothing held loc and
scale of the laws without a shape, from the sums or a root's state (x_prep/stats_fit.mojo `_put_estimate`). The others are formed by
the host from the sums, among estimates it compares (the location's equation), by a scalar root (gamma, beta, von Mises) or by the
moments: a handful of numbers, no value of the sample among them.
Once per call. No state: a second binary compiling this file holds nothing.
"""
from std.memory import bitcast
from core.contin_d64 import (
    CONT_CAUCHY, CONT_CHI, CONT_COUNT, CONT_EXPON, CONT_EXPONPOW, CONT_EXPONWEIB, CONT_FISK, CONT_GENEXTREME, CONT_GENPARETO,
    CONT_GOMPERTZ, CONT_GUMBEL_L, CONT_GUMBEL_R, CONT_HALFCAUCHY, CONT_HALFNORM, CONT_INVGAMMA, CONT_INVGAUSS,
    CONT_JOHNSONSB, CONT_JOHNSONSU, CONT_LAPLACE, CONT_LOGGAMMA, CONT_LOGISTIC, CONT_LOGLAPLACE, CONT_LOGNORM, CONT_MAXWELL,
    CONT_NCF, CONT_NCT, CONT_NCX2, CONT_PARETO, CONT_POWERLAW, CONT_RAYLEIGH, CONT_SKEWNORM, CONT_TRIANG, CONT_TRUNCNORM,
    CONT_UNIFORM, CONT_VONMISES, CONT_WEIBULL_MAX, CONT_WEIBULL_MIN,
)
from core.law_codes import (
    LAW_ALPHA, LAW_ARGUS, LAW_BETAPRIME, LAW_BURR, LAW_BURR12, LAW_CRYSTALBALL, LAW_INTEGRAL_FIRST, LAW_DGAMMA, LAW_ERLANG,
    LAW_EXPONNORM, LAW_FOLDCAUCHY, LAW_FOLDNORM, LAW_GENEXPON, LAW_GENGAMMA, LAW_GENNORM, LAW_HALFGENNORM, LAW_HALFLOGISTIC,
    LAW_INVWEIBULL, LAW_JF_SKEW_T, LAW_KAPPA3, LAW_KAPPA4, LAW_LAPLACE_ASYMMETRIC, LAW_LOGUNIFORM, LAW_MIELKE, LAW_NAKAGAMI,
    LAW_PEARSON3, LAW_POWERLOGNORM, LAW_RECIPINVGAUSS, LAW_REL_BREITWIGNER, LAW_RICE, LAW_SKEWCAUCHY, LAW_TRAPEZOID,
    LAW_TRUNCEXPON, LAW_TRUNCPARETO, LAW_TRUNCWEIBULL_MIN, LAW_TUKEYLAMBDA, LAW_VONMISES_LINE, LAW_WRAPCAUCHY,
    LAW_DPARETO_LOGNORM, LAW_GAUSSHYPER, LAW_GENHYPERBOLIC, LAW_GENINVGAUSS, LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO,
    LAW_LEVY_STABLE, LAW_NORMINVGAUSS, LAW_STUDENTIZED_RANGE, ST_BETA, ST_CHI2, ST_CONTINUOUS, ST_DISC_LAST, ST_F, ST_GAMMA,
    ST_LAWS_LAST, ST_LEVY_STABLE, ST_MORE, ST_NORM, ST_T,
)
from core.law_kinds import dist_discrete, dist_fourth, law_row
from core.law_reads import _dist_lower, _dist_ok, _dist_upper
from core.contin_laws_integral import stable_zeta
from core.contin_laws_moments import law_raw_moment, law_stat
from core.contin_moments import cont_stat, CONT_MEAN, CONT_SKEW, CONT_VAR
from core.stats_dist_eval import _raw_moment, _std_moment_step, _std_var
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_INF, D64_NAN, D64_NEG_INF, dw, dv, dadd, dsub, dmul, ddiv, dsqrt, dexp,
    dlog, dabs, dneg, dmax, dmin, dfloor, deq, dge, dgt, dle, dlt, disnan, dfrom_int, dto_int,
)
from core.device_lent import LentAnswers, LentSlots, is_lent_word, on_device_array, publish_words
from core.device_write import on_device
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, FN_F64, fn_array, fn_ints, fn_numbers
from core.fold_x_word import fold_x_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.session_context import sequence_ctx
from core.special_bessel_d64 import sx_iv
from core.special_d64 import sd_digamma, sd_log1p, sd_polygamma
from core.special_tails_entry import _dist_name, cont_shape_count
from core.tails_d64 import _q as _quotient, d_stdtr
from optimize.nelder_mead_cells import NM_EXPAND, NM_OUTSIDE, NM_REFLECT, nm_asks, nm_point, nm_shrunk, nm_takes
from x_prep.fn_prog_run import fn_prog_run, fn_prog_run_kept, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_fit import (
    SF_ANSWER, SF_CAUCHY, SF_CAUCHY_STEP, SF_FOLD, SF_GUMBEL, SF_GUMBEL_LOC_STEP, SF_INVERSE, SF_LINEAR, SF_LOGISTIC,
    SF_LOGISTIC_LOC_STEP, SF_LOGISTIC_SCALE_STEP, SF_MAP, SF_POWER_STEP, SF_PUT, SF_STATE, SFM_ASINH, SFM_COS, SFM_EXP,
    SFM_INVERSE, SFM_LOG, SFM_LOG_BELOW, SFM_LOG_REST, SFM_LOGIT, SFM_SHIFT, SFM_SIN,
    SF_SEARCH_STEP, SF_EDGE, SF_EDGE_POINTS, SF_EDGE_STATE,
    SF_EDGE_STEP, SFE_LOGNORM, SFE_PARETO, SFE_POWER, SFK_EXPON, SFK_HALFNORM, SFK_LAPLACE, SFK_NORM, SFK_POWER, SFK_STATE,
    SFK_TURNED, SFK_UNIFORM, sf_edge_point, sf_edge_shape, sf_edge_value, sf_side,
)
from x_prep.stats_lent import StatsLent
from x_prep.stats_search_step import (
    SEARCH_RISE, SF_SEARCH_HEAD, SFS_ENDED, sf_search_places, sf_search_points, sf_search_rows_at, sf_search_state, sf_stepped,
)
from x_prep.stats_ktests import SK_AD_GUMBEL_STEP, SK_AD_LOGISTIC_STEP, SK_AD_REC, SK_BLOCK, SK_DIST, SK_DIST_NLL, SK_DIST_SPACING
from core.prep_stage_words import SX_CENSORED, SX_PLACE
from x_prep.stats_measures import SM_FLAG_INT_BELOW
from x_prep.stats_measures_entry import _copy_words, _flag_word, _mint, _read_d, _refuse_if, _sorted_lines, _words
from x_prep.stats_nulls_run import sorted_lines64

comptime SF_FN_ABI = "mojolearn.stats.fit.v1"
comptime SF_FN_NNLF = 256
#: one past the largest operation code (a limit, not a dense count: the discrete distributions have none)
# (the three discrete laws past ST_DISC_LAST have no fit: the codes end with the last law that has one)
comptime SF_FN_OPERATION_COUNT = SF_FN_NNLF + ST_DISC_LAST
#: The operation list a tool reads (code, public name, the float words of what may be held; the starting guesses follow them).
comptime SF_FN_OPERATIONS = "0 norm.fit floc fscale;1 t.fit f0 floc fscale;2 chi2.fit f0 floc fscale;3 f.fit f0 f1 floc fscale;4 beta.fit f0 f1 floc fscale;5 gamma.fit f0 floc fscale;13 expon.fit floc fscale;14 lognorm.fit f0 floc fscale;15 uniform.fit floc fscale;16 weibull_min.fit f0 floc fscale;17 weibull_max.fit f0 floc fscale;18 cauchy.fit floc fscale;19 logistic.fit floc fscale;20 laplace.fit floc fscale;21 gumbel_r.fit floc fscale;22 gumbel_l.fit floc fscale;23 genextreme.fit f0 floc fscale;24 pareto.fit f0 floc fscale;25 genpareto.fit f0 floc fscale;26 rayleigh.fit floc fscale;27 invgamma.fit f0 floc fscale;28 invgauss.fit f0 floc fscale;29 halfnorm.fit floc fscale;30 halfcauchy.fit floc fscale;31 truncnorm.fit f0 f1 floc fscale;32 triang.fit f0 floc fscale;33 powerlaw.fit f0 floc fscale;34 loggamma.fit f0 floc fscale;35 fisk.fit f0 floc fscale;36 maxwell.fit floc fscale;37 chi.fit f0 floc fscale;38 exponweib.fit f0 f1 floc fscale;39 exponpow.fit f0 floc fscale;40 gompertz.fit f0 floc fscale;41 loglaplace.fit f0 floc fscale;42 vonmises.fit f0 floc fscale;43 nct.fit f0 f1 floc fscale;44 ncx2.fit f0 f1 floc fscale;45 ncf.fit f0 f1 f2 floc fscale;46 skewnorm.fit f0 floc fscale;47 johnsonsu.fit f0 f1 floc fscale;48 johnsonsb.fit f0 f1 floc fscale;49 alpha.fit f0 floc fscale;50 anglit.fit floc fscale;51 arcsine.fit floc fscale;52 argus.fit f0 floc fscale;53 betaprime.fit f0 f1 floc fscale;54 bradford.fit f0 floc fscale;55 burr.fit f0 f1 floc fscale;56 burr12.fit f0 f1 floc fscale;57 cosine.fit floc fscale;58 crystalball.fit f0 f1 floc fscale;59 dgamma.fit f0 floc fscale;60 dweibull.fit f0 floc fscale;61 erlang.fit f0 floc fscale;62 exponnorm.fit f0 floc fscale;63 fatiguelife.fit f0 floc fscale;64 foldcauchy.fit f0 floc fscale;65 foldnorm.fit f0 floc fscale;66 genexpon.fit f0 f1 f2 floc fscale;67 gengamma.fit f0 f1 floc fscale;68 genhalflogistic.fit f0 floc fscale;69 genlogistic.fit f0 floc fscale;70 gennorm.fit f0 floc fscale;71 gibrat.fit floc fscale;72 halfgennorm.fit f0 floc fscale;73 halflogistic.fit floc fscale;74 hypsecant.fit floc fscale;75 invweibull.fit f0 floc fscale;76 jf_skew_t.fit f0 f1 floc fscale;77 kappa3.fit f0 floc fscale;78 kappa4.fit f0 f1 floc fscale;79 kstwobign.fit floc fscale;80 laplace_asymmetric.fit f0 floc fscale;81 levy.fit floc fscale;82 levy_l.fit floc fscale;83 loguniform.fit f0 f1 floc fscale;84 lomax.fit f0 floc fscale;85 mielke.fit f0 f1 floc fscale;86 moyal.fit floc fscale;87 nakagami.fit f0 floc fscale;88 pearson3.fit f0 floc fscale;89 powerlognorm.fit f0 f1 floc fscale;90 powernorm.fit f0 floc fscale;91 rdist.fit f0 floc fscale;92 recipinvgauss.fit f0 floc fscale;93 rel_breitwigner.fit f0 floc fscale;94 rice.fit f0 floc fscale;95 semicircular.fit floc fscale;96 skewcauchy.fit f0 floc fscale;97 trapezoid.fit f0 f1 floc fscale;98 truncexpon.fit f0 floc fscale;99 truncpareto.fit f0 f1 floc fscale;100 truncweibull_min.fit f0 f1 f2 floc fscale;101 tukeylambda.fit f0 floc fscale;102 vonmises_line.fit f0 floc fscale;103 wald.fit floc fscale;104 wrapcauchy.fit f0 floc fscale;116 irwinhall.fit f0 floc fscale;117 ksone.fit f0 floc fscale;118 kstwo.fit f0 floc fscale;119 landau.fit floc fscale;120 norminvgauss.fit f0 f1 floc fscale;121 geninvgauss.fit f0 f1 floc fscale;122 genhyperbolic.fit f0 f1 f2 floc fscale;123 gausshyper.fit f0 f1 f2 floc fscale f3;124 dpareto_lognorm.fit f0 f1 f2 floc fscale f3;125 studentized_range.fit f0 f1 floc fscale;126 levy_stable.fit f0 f1 floc fscale;256 norm.nnlf -;257 t.nnlf -;258 chi2.nnlf -;259 f.nnlf -;260 beta.nnlf -;261 gamma.nnlf -;269 expon.nnlf -;270 lognorm.nnlf -;271 uniform.nnlf -;272 weibull_min.nnlf -;273 weibull_max.nnlf -;274 cauchy.nnlf -;275 logistic.nnlf -;276 laplace.nnlf -;277 gumbel_r.nnlf -;278 gumbel_l.nnlf -;279 genextreme.nnlf -;280 pareto.nnlf -;281 genpareto.nnlf -;282 rayleigh.nnlf -;283 invgamma.nnlf -;284 invgauss.nnlf -;285 halfnorm.nnlf -;286 halfcauchy.nnlf -;287 truncnorm.nnlf -;288 triang.nnlf -;289 powerlaw.nnlf -;290 loggamma.nnlf -;291 fisk.nnlf -;292 maxwell.nnlf -;293 chi.nnlf -;294 exponweib.nnlf -;295 exponpow.nnlf -;296 gompertz.nnlf -;297 loglaplace.nnlf -;298 vonmises.nnlf -;299 nct.nnlf -;300 ncx2.nnlf -;301 ncf.nnlf -;302 skewnorm.nnlf -;303 johnsonsu.nnlf -;304 johnsonsb.nnlf -;305 alpha.nnlf -;306 anglit.nnlf -;307 arcsine.nnlf -;308 argus.nnlf -;309 betaprime.nnlf -;310 bradford.nnlf -;311 burr.nnlf -;312 burr12.nnlf -;313 cosine.nnlf -;314 crystalball.nnlf -;315 dgamma.nnlf -;316 dweibull.nnlf -;317 erlang.nnlf -;318 exponnorm.nnlf -;319 fatiguelife.nnlf -;320 foldcauchy.nnlf -;321 foldnorm.nnlf -;322 genexpon.nnlf -;323 gengamma.nnlf -;324 genhalflogistic.nnlf -;325 genlogistic.nnlf -;326 gennorm.nnlf -;327 gibrat.nnlf -;328 halfgennorm.nnlf -;329 halflogistic.nnlf -;330 hypsecant.nnlf -;331 invweibull.nnlf -;332 jf_skew_t.nnlf -;333 kappa3.nnlf -;334 kappa4.nnlf -;335 kstwobign.nnlf -;336 laplace_asymmetric.nnlf -;337 levy.nnlf -;338 levy_l.nnlf -;339 loguniform.nnlf -;340 lomax.nnlf -;341 mielke.nnlf -;342 moyal.nnlf -;343 nakagami.nnlf -;344 pearson3.nnlf -;345 powerlognorm.nnlf -;346 powernorm.nnlf -;347 rdist.nnlf -;348 recipinvgauss.nnlf -;349 rel_breitwigner.nnlf -;350 rice.nnlf -;351 semicircular.nnlf -;352 skewcauchy.nnlf -;353 trapezoid.nnlf -;354 truncexpon.nnlf -;355 truncpareto.nnlf -;356 truncweibull_min.nnlf -;357 tukeylambda.nnlf -;358 vonmises_line.nnlf -;359 wald.nnlf -;360 wrapcauchy.nnlf -;372 irwinhall.nnlf -;373 ksone.nnlf -;374 kstwo.nnlf -;375 landau.nnlf -;376 norminvgauss.nnlf -;377 geninvgauss.nnlf -;378 genhyperbolic.nnlf -;379 gausshyper.nnlf -;380 dpareto_lognorm.nnlf -;381 studentized_range.nnlf -;382 levy_stable.nnlf -"
comptime SF_FN_ADDRESSES = 2
comptime SF_FN_INTS = 34
comptime SF_FN_FLOATS = 12
#: a distribution's parameters: at most three shapes, loc and scale; and (lane w810) the fourth shape of the laws that have one
comptime _PARAMETERS = 5
comptime _FOURTH = _PARAMETERS

comptime _A_THETA = 1
comptime _Q_METHOD = 9
comptime _Q_GIVEN = 10
comptime _Q_THETA_RANK = 15
comptime _Q_STARTED = 24
comptime _Q_CENSORED = 29
comptime _Q_FOURTH = 30
#: the data's dtype word and nnlf's theta's (lane w1279): what tells an array that lies on the device
comptime _Q_DATA_DTYPE = 32
comptime _Q_THETA_DTYPE = 33
#: the parameters' words, held (f0, f1, f2, floc, fscale) and started (the shapes, loc, scale) alike
comptime _LOC = 3
comptime _SCALE = 4

#: the location's equation: rounds of the bracket's narrowing (33 parts a round: 5e16 in all), the doublings on either side of
#: a Pareto's start, and how many times the sample's range a location is followed below it (2^20: past it the equation is
#: rounding, and the search answers)
comptime _EDGE_ROUNDS = 11
comptime _EDGE_DOUBLINGS = 64
comptime _EDGE_FAR = bitcast[DType.uint64](Float64(1048576.0))
#: the smallest normal float64: where a location steps off 0
comptime _LEAST = UInt64(0x0010000000000000)

#: rounds of the roots over the data: Newton doubles the digits a round and a bisection halves the bracket where it leaves
#: it; the last rounds move nothing (anderson's own counts for the two fits it shares). The Cauchy law's reweighting halves
#: the error a round
comptime _GUMBEL_ROUNDS = 40
comptime _LOGISTIC_ROUNDS = 30
comptime _HELD_ROUNDS = 60
comptime _CAUCHY_ROUNDS = 120
#: iterations of a search in one program (its data go up once a program; rounds after its end return at once)
comptime _SEARCH_ROUNDS = 64
#: scipy.optimize.fmin's evaluations a free parameter
comptime _SEARCH_LIMIT = 200
#: Newton steps of a scalar root
comptime _SCALAR_STEPS = 60
comptime _MAX_VALUES = 268435456
comptime _VALUES_WHY = " (2 GB of float64: with their logarithms and blocks, the program's 32-bit word numbers end there)"
#: a step of a scalar root this small beside it is the last
comptime _LAST_PLACES = bitcast[DType.uint64](Float64(1.0e-15))

comptime _PI = UInt64(0x400921FB54442D18)
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct _Held(Copyable, Movable):
    """The parameters held (f0, f1, f2, floc, fscale, f3) and their values, the starting guesses (three shapes, loc, scale, the
    fourth shape) and which of them the estimate read. Of a sample that lies on the device (audit w1303), `left`: the slots of the
    estimates' own device words, in SciPy's order (none for a host sample: every program then ends as it always did), and `stays`:
    whether the last program of the estimate wrote them there."""
    var left: List[Int]
    var stays: Bool
    var given: List[Bool]
    var values: List[D64]
    var started: List[Bool]
    var starts: List[D64]
    var used: List[Bool]

    def __init__(out self, q: FnIntPtr, f: FnF64Ptr):
        self.left = List[Int]()
        self.stays = False
        self.given = List[Bool]()
        self.values = List[D64]()
        self.started = List[Bool]()
        self.starts = List[D64]()
        self.used = List[Bool](length=_PARAMETERS + 1, fill=False)
        for k in range(_PARAMETERS):  # small-loop(the five words)
            self.given.append(q[unsafe_offset=_Q_GIVEN + k] != 0)
            self.values.append(dw(f[unsafe_offset=k]))
            self.started.append(q[unsafe_offset=_Q_STARTED + k] != 0)
            self.starts.append(dw(f[unsafe_offset=_PARAMETERS + k]))
        self.given.append(q[unsafe_offset=_Q_FOURTH] != 0)
        self.values.append(dw(f[unsafe_offset=2 * _PARAMETERS]))
        self.started.append(q[unsafe_offset=_Q_FOURTH + 1] != 0)
        self.starts.append(dw(f[unsafe_offset=2 * _PARAMETERS + 1]))

    def start(mut self, k: Int, own: D64) -> D64:
        """Where parameter k starts: the guess given, or `own`."""
        if not self.started[k]:
            return own
        self.used[k] = True
        return self.starts[k]


struct _Stat(ImplicitlyCopyable, Movable):
    """What one map's sums say of its values: the mean, the variance (over n), the mean distance from the median (or from 0),
    the smallest, the largest and the median value."""
    var mean: D64
    var square: D64
    var away: D64
    var low: D64
    var high: D64
    var median: D64

    def __init__(out self, s: List[D64], which: Int, n: Int, centred: Bool):
        var at = which * SF_ANSWER
        var nn = dfrom_int(n)
        var shift = ddiv(s[at], nn)
        self.median = s[at + 7]
        self.mean = dadd(self.median, shift) if centred else shift
        self.square = dmax(D64_ZERO, dsub(ddiv(s[at + 1], nn), dmul(shift, shift)))
        self.away = ddiv(s[at + 2], nn)
        var falling = dlt(s[at + 6], s[at + 5])
        self.low = s[at + 6] if falling else s[at + 5]
        self.high = s[at + 5] if falling else s[at + 6]


# ---------------------------------------------------------------- refusals


def _outside(name: String, lower: String, upper: String) -> String:
    """SciPy's FitDataError, a ValueError."""
    return ("ValueError: Invalid values in `data`.  Maximum likelihood estimation with '" + name + "' requires that " + lower
            + " < (x - loc)/scale  < " + upper + " for each x in `data`.")


def _all_equal(where: String) -> String:
    return "ValueError: " + where + ": the data are all equal, and the likelihood has no maximum"


#: SciPy's FitError (lane w805: the class word itself; Python raises a RuntimeError subclass of that name, SciPy's own when
#: scipy.stats is imported), for a search that ends outside the parameters
comptime _LEFT_THE_DOMAIN = "FitError: Optimization converged to parameters that are outside the range allowed by the distribution."


# ---------------------------------------------------------------- the programs


def _place_estimate(mut prog: EncProgram, left: List[Int]) -> List[Int]:
    """The place of loc and scale (two float64 words) that a program's SF_FOLD writes (its ESTIMATE), as the regions that the run copies
    into the slots `left` (x_prep/fn_prog_run.mojo `fn_prog_run_kept`); none for no slot."""
    if len(left) == 0:
        return List[Int]()
    var at = prog.alloc(4)
    var kept: List[Int] = [at, 2, left[0], at + 2, 2, left[1]]
    return kept^


def _sums(a: FnIntPtr, n: Int, maps: List[Int], centred: Bool, loc: D64, scale: D64, powers: Int = 0) raises -> List[D64]:
    """`_sums_left` of an estimate that the host forms."""
    return _sums_left(a, n, maps, centred, loc, scale, powers, 0, List[Int]())


def _sums_left(a: FnIntPtr, n: Int, maps: List[Int], centred: Bool, loc: D64, scale: D64, powers: Int, estimate: Int,
               left: List[Int]) raises -> List[D64]:
    """SF_FOLD's answer for each of `maps` (x_prep/stats_fit.mojo SFM_*, with these loc and scale): sum v, sum v^2, sum |v| over
    the values less their median (`centred`) or less 0, with `powers` 1, 2 or 3 sum v^3 and sum v^4 (else 0; 2: sum v^5 in the
    place of sum |v|, 3: sum v^6), the first, last and median
    value in the sample's order, the sample's smallest and largest value. Refuses data that are not finite. `estimate` (SFK_*; one
    map) with slots `left`: the program's last stage makes loc and scale of them too, and they stay on the device."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, n, 0)
    var start = prog.work(2)
    var seg = _sorted_lines(prog, xo, n, 1, start)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var given: List[D64] = [loc, scale]
    var state = _words(prog, given)
    var folded = List[Int]()
    var beside = 0  # where the cosines' stage writes the sines, the next map's values
    var kept = List[Int]()
    if estimate != 0:
        kept = _place_estimate(prog, left)
    var made = estimate if len(kept) > 0 else 0
    var place = kept[0] if made != 0 else 0
    for k in range(len(maps)):  # driver-loop: over the maps (at most three)
        var v = beside
        if maps[k] != SFM_SIN:
            v = prog.work(2 * n)
            beside = prog.work(2 * n) if maps[k] == SFM_COS else 0
            prep_program_stage(prog.program, SF_MAP + maps[k], nb, seg, n, v, state, beside)
        var rec = prog.work(2 * SK_AD_REC * nb)
        prep_program_stage(prog.program, SF_LINEAR, nb, v, n, nb, rec, 1 if centred else 0, 0, powers)
        folded.append(prog.alloc(2 * SF_ANSWER))
        prep_program_stage(prog.program, SF_FOLD, 1, seg, n, nb, rec, v, folded[k], 0, 0, made, place)
    var nanw = _flag_word(prog, start + 1, 2, n, 1, SM_FLAG_INT_BELOW)
    var ran = fn_prog_run_kept(fn_select_plan().route, prog, owners, List[Int](), kept)
    _refuse_if(ran.address(), nanw, "ValueError: The data contains non-finite values.")
    var answer = List[D64](capacity=len(maps) * SF_ANSWER)
    for k in range(len(maps)):  # small-loop(the maps)
        for j in range(SF_ANSWER):  # small-loop(the folded words)
            answer.append(_read_d(ran.address(), folded[k] + 2 * j))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    for j in range(8, 10):  # small-loop(the two ends)
        if not deq(dsub(answer[j], answer[j]), D64_ZERO):
            raise Error("ValueError: The data contains non-finite values.")
    return answer^


def _root(a: FnIntPtr, n: Int, map: Int, loc: D64, scale: D64, given: List[D64], sums: Int, step: Int, rounds: Int,
          flag: Int, locate: Bool) raises -> List[D64]:
    """`_root_left` of an estimate that the host forms."""
    return _root_left(a, n, map, loc, scale, given, sums, step, rounds, flag, locate, 0, List[Int]())


def _root_left(a: FnIntPtr, n: Int, map: Int, loc: D64, scale: D64, given: List[D64], sums: Int, step: Int, rounds: Int,
               flag: Int, locate: Bool, estimate: Int, left: List[Int]) raises -> List[D64]:
    """The state after `rounds` of a sums stage and a step stage from `given` (x_prep/stats_fit.mojo THE STATE) over the values
    of `map` (with these loc and scale), then the sums once more, the first two behind it; `locate`: the Gumbel's location
    from those last sums (SK_AD_GUMBEL_STEP's LAST). `estimate` (SFK_STATE and after) with slots `left`: loc and scale are made of
    the state there too, and stay on the device."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, n, 0)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var placed: List[D64] = [loc, scale]
    var mapped = _words(prog, placed)
    var first = _words(prog, given)
    var state = prog.work(2 * SF_STATE)
    var v = prog.work(2 * n)
    var rec = prog.work(2 * SK_AD_REC * nb)
    prep_program_stage(prog.program, SF_MAP + map, nb, xo, n, v, mapped)
    prep_program_stage(prog.program, SF_PUT, SF_STATE, first, state)
    for _ in range(rounds):  # driver-loop: over the fit's fixed rounds
        prep_program_stage(prog.program, sums, nb, v, n, nb, rec, state)
        prep_program_stage(prog.program, step, 1, n, nb, rec, state, flag)
    prep_program_stage(prog.program, sums, nb, v, n, nb, rec, state)
    if locate:
        prep_program_stage(prog.program, SK_AD_GUMBEL_STEP, 1, n, nb, rec, state, 1)
    var o_state = prog.alloc(2 * SF_STATE)
    prep_program_stage(prog.program, SF_PUT, SF_STATE, state, o_state)
    var o_sums = prog.alloc(2 * SF_ANSWER)
    var kept = _place_estimate(prog, left)
    var there = len(kept) > 0
    prep_program_stage(prog.program, SF_FOLD, 1, xo, n, nb, rec, -1, o_sums, 0, 0, estimate if there else 0, kept[0] if there else 0, state)
    var ran = fn_prog_run_kept(fn_select_plan().route, prog, owners, List[Int](), kept)
    var answer = List[D64](capacity=SF_STATE + 2)
    for k in range(SF_STATE):  # small-loop(the state's words)
        answer.append(_read_d(ran.address(), o_state + 2 * k))
    answer.append(_read_d(ran.address(), o_sums))
    answer.append(_read_d(ran.address(), o_sums + 2))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return answer^


# ---------------------------------------------------------------- the scalar roots


def _gamma_shape(s: D64) -> D64:
    """a with log a - psi(a) = s, s > 0: SciPy's start, then Newton steps on 1 / a (in which the equation is nearly a
    line)."""
    var t = dsub(s, dfrom_int(3))
    var root = dsqrt(dadd(dmul(t, t), dmul(dfrom_int(24), s)))
    var b = ddiv(dmul(dfrom_int(12), s), dsub(root, t))  # 1 / a
    for _ in range(_SCALAR_STEPS):  # small-loop(Newton steps of one scalar)
        var at = ddiv(D64_ONE, b)
        var g = dsub(dsub(dlog(at), sd_digamma(at)), s)
        var slope = dmul(dmul(at, at), dsub(b, sd_polygamma(D64_ONE, at)))
        var d = ddiv(g, slope)
        var next_ = dadd(b, d)
        if not dgt(next_, D64_ZERO):
            next_ = dmul(D64_HALF, b)
        b = next_
        if dle(dabs(d), dmul(_LAST_PLACES, b)):
            break
    return ddiv(D64_ONE, b)


def _digamma_inverse(y: D64) -> D64:
    """a > 0 with psi(a) = y: Minka's start, then Newton steps (psi is concave and rises: they never overshoot from the
    left)."""
    var a: D64
    if dge(y, _quotient(-222, 100)):
        a = dadd(dexp(y), D64_HALF)
    else:
        a = ddiv(D64_ONE, dsub(sd_digamma(D64_ONE), y))
    for _ in range(_SCALAR_STEPS):  # small-loop(Newton steps of one scalar)
        var d = ddiv(dsub(sd_digamma(a), y), sd_polygamma(D64_ONE, a))
        var next_ = dsub(a, d)
        if not dgt(next_, D64_ZERO):
            next_ = dmul(D64_HALF, a)
        a = next_
        if dle(dabs(d), dmul(_LAST_PLACES, a)):
            break
    return a


@always_inline
def _positive_step(x: D64, d: D64) -> D64:
    """x + d, or half of x where that is not above 0."""
    var next_ = dadd(x, d)
    return next_ if dgt(next_, D64_ZERO) else dmul(D64_HALF, x)


def _beta_shapes(g1: D64, g2: D64, a0: D64, b0: D64, a_held: Bool, b_held: Bool) -> List[D64]:
    """a and b with psi(a) - psi(a + b) = g1 and psi(b) - psi(a + b) = g2 (the means of log z and log(1 - z)), the equation of a
    held one left out: Newton steps on the concave log likelihood from (a0, b0)."""
    var a = a0
    var b = b0
    for _ in range(_SCALAR_STEPS):  # small-loop(Newton steps of two scalars)
        var s = dadd(a, b)
        var ps = sd_digamma(s)
        var ts = sd_polygamma(D64_ONE, s)
        # a held shape's equation is not solved: its psi and psi' are not formed (audit w760)
        var e1 = D64_ZERO if a_held else dsub(g1, dsub(sd_digamma(a), ps))
        var e2 = D64_ZERO if b_held else dsub(g2, dsub(sd_digamma(b), ps))
        var h1 = D64_ZERO if a_held else dsub(sd_polygamma(D64_ONE, a), ts)
        var h2 = D64_ZERO if b_held else dsub(sd_polygamma(D64_ONE, b), ts)
        var da = D64_ZERO
        var db = D64_ZERO
        if a_held:
            db = ddiv(e2, h2)
        elif b_held:
            da = ddiv(e1, h1)
        else:
            var det = dsub(dmul(h1, h2), dmul(ts, ts))
            da = ddiv(dadd(dmul(e1, h2), dmul(e2, ts)), det)
            db = ddiv(dadd(dmul(e2, h1), dmul(e1, ts)), det)
        a = _positive_step(a, da)
        b = _positive_step(b, db)
        if dle(dabs(da), dmul(_LAST_PLACES, a)) and dle(dabs(db), dmul(_LAST_PLACES, b)):
            break
    var both: List[D64] = [a, b]
    return both^


def _vonmises_kappa(r: D64) -> D64:
    """kappa with I1(kappa) / I0(kappa) = r, 0 < r < 1: between r / (1 - r^2) and twice that (Amos 1973), Newton steps with the
    ratio's slope 1 - A^2 - A / kappa, the bracket's middle where one leaves it."""
    var lo = ddiv(r, dmul(dsub(D64_ONE, r), dadd(D64_ONE, r)))
    var hi = dadd(lo, lo)
    var kappa = lo
    for _ in range(_SCALAR_STEPS):  # small-loop(Newton steps of one scalar)
        var ratio = ddiv(sx_iv(D64_ONE, kappa, D64_ONE), sx_iv(D64_ZERO, kappa, D64_ONE))
        var g = dsub(ratio, r)
        if dgt(g, D64_ZERO):
            hi = kappa
        else:
            lo = kappa
        var slope = dsub(dsub(D64_ONE, dmul(ratio, ratio)), ddiv(ratio, kappa))
        var next_ = dsub(kappa, ddiv(g, slope))
        if not (dge(next_, lo) and dle(next_, hi)):
            next_ = dmul(D64_HALF, dadd(lo, hi))
        var d = dabs(dsub(next_, kappa))
        kappa = next_
        if dle(d, dmul(_LAST_PLACES, kappa)):
            break
    return kappa


def _angle(s: D64, c: D64) -> D64:
    """The angle in (-pi, pi] whose sine and cosine are proportional to s and c: arctan(t) = pi (F(t) - 1/2), F Student's
    distribution function with one degree of freedom."""
    if deq(c, D64_ZERO):
        return dmul(D64_HALF, _PI) if dge(s, D64_ZERO) else dneg(dmul(D64_HALF, _PI))
    var base = dmul(_PI, dsub(d_stdtr(D64_ONE, ddiv(s, c)), D64_HALF))
    if dgt(c, D64_ZERO):
        return base
    return dadd(base, _PI) if dge(s, D64_ZERO) else dsub(base, _PI)


# ---------------------------------------------------------------- the roots over the data


@always_inline
def _moment_scale(sd: D64, bound: D64) -> D64:
    """The Gumbel's scale to start from: the moment estimate sd sqrt(6) / pi, half of `bound` where it is not below it."""
    var s = ddiv(dmul(sd, dsqrt(dfrom_int(6))), _PI)
    return s if dlt(s, bound) and dgt(s, D64_ZERO) else dmul(D64_HALF, bound)


def _gumbel(a: FnIntPtr, n: Int, map: Int, shift: D64, negate: Bool, seen: _Stat, has_loc: Bool, loc: D64, has_scale: Bool,
            scale: D64, where: String, left: List[Int]) raises -> List[D64]:
    """The Gumbel's loc and scale over the values v of `map` (what `seen` says of them), or (`negate`) over -v, one of them
    held or neither, which leaves the law's own loc and scale in the slots `left`."""
    var low = dneg(seen.high) if negate else seen.low
    var high = dneg(seen.low) if negate else seen.high
    var mean = dneg(seen.mean) if negate else seen.mean
    var sd = dsqrt(seen.square)
    var sign = dneg(D64_ONE) if negate else D64_ONE
    if has_loc:
        var most = dmax(dabs(dsub(high, loc)), dabs(dsub(low, loc)))
        if not dgt(most, D64_ZERO):
            raise Error(_all_equal(where))
        var given: List[D64] = [loc, _moment_scale(sd, most), D64_ZERO, dadd(most, most), loc, dsub(mean, loc), D64_ZERO,
                                sign]
        var got = _root(a, n, map, shift, D64_ONE, given, SF_GUMBEL, SF_GUMBEL_LOC_STEP, _HELD_ROUNDS, 0, False)
        var held: List[D64] = [loc, got[1]]
        return held^
    var over = dsub(mean, low)
    if has_scale:
        var given: List[D64] = [D64_ZERO, scale, D64_ZERO, D64_ZERO, low, over, D64_ZERO, sign]
        var got = _root(a, n, map, shift, D64_ONE, given, SF_GUMBEL, SK_AD_GUMBEL_STEP, 0, 0, True)
        var held: List[D64] = [got[0], scale]
        return held^
    if not dgt(over, D64_ZERO):
        raise Error(_all_equal(where))
    var given: List[D64] = [D64_ZERO, _moment_scale(sd, over), D64_ZERO, over, low, over, D64_ZERO, sign]
    var got = _root_left(a, n, map, shift, D64_ONE, given, SF_GUMBEL, SK_AD_GUMBEL_STEP, _GUMBEL_ROUNDS, 0, True,
                         SFK_TURNED if negate else SFK_STATE, left)
    var both: List[D64] = [got[0], got[1]]
    return both^


def _logistic(a: FnIntPtr, n: Int, map: Int, shift: D64, seen: _Stat, has_loc: Bool, loc: D64, has_scale: Bool, scale: D64,
              where: String, left: List[Int]) raises -> List[D64]:
    """The logistic's loc and scale over the values v of `map`; with neither held they are left in the slots `left`."""
    if has_loc:
        # y = (v - loc) / rms, theta = rms / scale: the equation is above 0 at theta = 2 M / rms, M the largest |v - loc|
        # (z tanh(z / 2) / z^2 falls in |z|, so the sum is at least n theta (rms / M) tanh(theta M / (2 rms)))
        var off = dsub(seen.mean, loc)
        var rms = dsqrt(dadd(seen.square, dmul(off, off)))
        var most = dmax(dabs(dsub(seen.high, loc)), dabs(dsub(seen.low, loc)))
        if not dgt(rms, D64_ZERO):
            raise Error(_all_equal(where))
        var given: List[D64] = [loc, rms, D64_ONE, D64_ZERO, loc, rms, D64_ZERO, ddiv(dmul(D64_TWO, most), rms)]
        var got = _root(a, n, map, shift, D64_ONE, given, SF_LOGISTIC, SF_LOGISTIC_SCALE_STEP, _HELD_ROUNDS, 0, False)
        var held: List[D64] = [loc, got[1]]
        return held^
    if has_scale:
        var lo = ddiv(dsub(seen.low, seen.mean), scale)
        var hi = ddiv(dsub(seen.high, seen.mean), scale)
        var given: List[D64] = [seen.mean, scale, D64_ONE, D64_ZERO, seen.mean, scale, lo, hi]
        var got = _root(a, n, map, shift, D64_ONE, given, SF_LOGISTIC, SF_LOGISTIC_LOC_STEP, _HELD_ROUNDS, 0, False)
        var held: List[D64] = [got[0], scale]
        return held^
    var sd = dsqrt(seen.square)
    if not dgt(sd, D64_ZERO):
        raise Error(_all_equal(where))
    var theta = ddiv(_PI, dsqrt(dfrom_int(3)))
    var given: List[D64] = [seen.mean, sd, theta, D64_ZERO, seen.mean, sd, D64_ZERO, D64_ZERO]
    var got = _root_left(a, n, map, shift, D64_ONE, given, SF_LOGISTIC, SK_AD_LOGISTIC_STEP, _LOGISTIC_ROUNDS, 0, False, SFK_STATE, left)
    var both: List[D64] = [got[0], got[1]]
    return both^


def _power(a: FnIntPtr, n: Int, k: Int, seen: _Stat, has_scale: Bool, scale: D64, where: String, left: List[Int]) raises -> List[D64]:
    """The loc (below the smallest value) and scale of the law of density y^(k - 1) e^(-y^2 / (2 scale^2)), loc free: the
    Rayleigh's k 2, the Maxwell's 3; with the scale free too they are left in the slots `left`."""
    var over = dsub(seen.mean, seen.low)
    var rms = dsqrt(dadd(dmul(over, over), seen.square))
    if not dgt(rms, D64_ZERO) and not has_scale:
        raise Error(_all_equal(where))
    var m = dfrom_int(k - 1)
    # above 0 at d = 2 rms (scale free: n (d (1 - m / k) + mean (1 - 2 m / k) - m rms^2 / (k d)) is at least 0 there for k 2
    # and 3) and at d = scale sqrt(m) (held)
    var hi = dmul(scale, dsqrt(m)) if has_scale else dadd(rms, rms)
    var d = dmul(D64_HALF, hi)
    var given: List[D64] = [dsub(seen.low, d), scale, m, dfrom_int(k), seen.low, D64_ZERO, D64_ZERO, hi]
    var got = _root_left(a, n, SFM_SHIFT, D64_ZERO, D64_ONE, given, SF_INVERSE, SF_POWER_STEP, _HELD_ROUNDS,
                         1 if has_scale else 0, False, SFK_POWER + k, left)
    var fitted = scale if has_scale else dsqrt(ddiv(got[SF_STATE + 1], dfrom_int(k * n)))
    var both: List[D64] = [got[0], fitted]
    return both^


#: the square root of float64's smallest normal, where SciPy's bracket of the half-Cauchy's scale starts
comptime _LEAST_ROOT = UInt64(0x2000000000000000)


def _percentiles(a: FnIntPtr, n: Int, at: List[Int]) raises -> List[D64]:
    """numpy.percentile of the sample at each of `at`: the two sorted values beside each and numpy's step between them."""
    var count = len(at)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, n, 0)
    var start = prog.work(2)
    var seg = _sorted_lines(prog, xo, n, 1, start)
    var plain: List[D64] = [D64_ZERO, D64_ONE]
    var placed = _words(prog, plain)
    var v = prog.work(2 * n)
    prep_program_stage(prog.program, SF_MAP + SFM_SHIFT, (n + SK_BLOCK - 1) // SK_BLOCK, seg, n, v, placed, 0)
    var kept = prog.alloc(4 * count + 4)
    prep_program_stage(prog.program, SF_PUT, 1, v, kept + 4 * count)
    prep_program_stage(prog.program, SF_PUT, 1, v + 2 * (n - 1), kept + 4 * count + 2)
    for k in range(count):  # small-loop(the percentiles: at most five)
        var lo = (n - 1) * at[k] // 100
        prep_program_stage(prog.program, SF_PUT, 1, v + 2 * lo, kept + 4 * k)
        prep_program_stage(prog.program, SF_PUT, 1, v + 2 * min(lo + 1, n - 1), kept + 4 * k + 2)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var answer = List[D64](capacity=count)
    for k in range(count):  # small-loop(the percentiles: at most five)
        var below = _read_d(ran.address(), kept + 4 * k)
        var above = _read_d(ran.address(), kept + 4 * k + 2)
        var part = (n - 1) * at[k] % 100  # hundredths of the way
        var step = dsub(above, below)
        if part >= 50:
            answer.append(dsub(above, dmul(step, _quotient(100 - part, 100))))
        else:
            answer.append(dadd(below, dmul(step, _quotient(part, 100))))
    # (the sorted ends: a NaN is the last, an infinity either)
    var finite = _finite_word(_read_d(ran.address(), kept + 4 * count)) and _finite_word(_read_d(ran.address(), kept + 4 * count + 2))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    if not finite:
        raise Error("ValueError: The data contains non-finite values.")
    return answer^


def _cauchy(d: Int, a: FnIntPtr, n: Int, mut held: _Held, seen: _Stat, has_loc: Bool, loc: D64, has_scale: Bool,
            scale: D64, where: String, left: List[Int]) raises -> List[D64]:
    """The Cauchy's loc and scale (the half-Cauchy's scale with its loc held), which the root leaves in the slots `left` (given by the
    caller for a fit that holds nothing) and a search in the fit's own. Where half of the data or more are one value
    the likelihood has no maximum: it rises as the scale falls to 0 there. The Cauchy's answer is then where SciPy's search
    ends (`_search`, from the median and half of the interquartile range), that value and a scale near 0; the half-Cauchy's
    is the start of SciPy's bracket with exactly half of the data at loc, and with more it is refused, as SciPy's is."""
    var half = d - ST_MORE == CONT_HALFCAUCHY
    var most = dmax(dabs(dsub(seen.high, loc)), dabs(dsub(seen.low, loc))) if has_loc else dsub(seen.high, seen.low)
    if has_scale:
        var given: List[D64] = [seen.median, scale, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO]
        var got = _root(a, n, SFM_SHIFT, D64_ZERO, D64_ONE, given, SF_CAUCHY, SF_CAUCHY_STEP, _CAUCHY_ROUNDS, 1, False)
        var placed: List[D64] = [got[0], scale]
        return placed^
    if not dgt(most, D64_ZERO):
        if half:
            raise Error(_all_equal(where))
        return _search(d, a, n, held)
    var found: List[D64]
    if has_loc:
        var given: List[D64] = [loc, dmul(D64_HALF, most), D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, most]
        found = _root_left(a, n, SFM_SHIFT, D64_ZERO, D64_ONE, given, SF_CAUCHY, SF_CAUCHY_STEP, _HELD_ROUNDS, 2, False, SFK_STATE, left)
    else:
        var given: List[D64] = [seen.median, seen.away, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO]
        found = _root_left(a, n, SFM_SHIFT, D64_ZERO, D64_ONE, given, SF_CAUCHY, SF_CAUCHY_STEP, _CAUCHY_ROUNDS, 0, False, SFK_STATE, left)
    # (with exactly half of the data one value the scale falls to 0 ever more slowly: the last round still moved it)
    var settled = has_loc or dlt(dabs(found[2]), _quotient(1, 10000000000))
    var none = not settled or not dgt(found[1], dmul(_quotient(1, 1000000000000), most))
    if has_loc and not dgt(found[1], dmul(dmul(dsqrt(dfrom_int(n)), _quotient(1, 1 << 25)), most)):
        # under this scale the other values' weights, (scale / y)^2, are lost in the rounding of the sum, and it is n / 2 to
        # the last bit where half of the values are loc: they are counted, by the weights at the least scale (one launch)
        var least: List[D64] = [loc, _LEAST_ROOT, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO]
        found[SF_STATE] = _root(a, n, SFM_SHIFT, D64_ZERO, D64_ONE, least, SF_CAUCHY, SF_CAUCHY_STEP, 0, 2, False)[SF_STATE]
        none = not dlt(found[SF_STATE], dmul(D64_HALF, dfrom_int(n)))
    if none:
        if not half:
            return _search(d, a, n, held)
        # (the sum of the weights counts the values at loc)
        if not dlt(found[SF_STATE], dmul(D64_HALF, dadd(dfrom_int(n), D64_HALF))):
            raise Error("ValueError: " + where + ": more than half of the data are the value loc, and the likelihood has no "
                        + "maximum")
        found[1] = _LEAST_ROOT
        held.stays = False  # (the bracket's start is the host's, not the root's)
    var both: List[D64] = [found[0], found[1]]
    return both^


# ---------------------------------------------------------------- maximum likelihood


def _gamma_pair(mean: D64, mean_log: D64, spread: Bool, shape_held: Bool, shape: D64, theta_held: Bool, theta: D64,
                where: String) raises -> List[D64]:
    """The gamma law's shape and scale for values of this mean and mean logarithm (`spread`: they are not all one value)."""
    var a = shape
    var s = theta
    if theta_held:
        a = _digamma_inverse(dsub(mean_log, dlog(theta)))
    else:
        if not shape_held:
            var gap = dsub(dlog(mean), mean_log)
            if not spread or not dgt(gap, D64_ZERO):
                raise Error(_all_equal(where))
            a = _gamma_shape(gap)
        s = ddiv(mean, a)
    var both: List[D64] = [a, s]
    return both^


def _likeliest(d: Int, a: FnIntPtr, n: Int, mut held: _Held, name: String, where: String) raises -> List[D64]:
    """The maximum-likelihood estimate: the shape parameters, loc, scale."""
    if d - ST_MORE == LAW_HALFLOGISTIC and not held.given[_LOC]:
        # the density falls from the support's end on: the smallest value is the location, as SciPy's fit has it
        var maps: List[Int] = [SFM_SHIFT]
        held.given[_LOC] = True
        held.values[_LOC] = _sums(a, n, maps, True, D64_ZERO, D64_ONE, 1)[8]
        if held.given[_SCALE]:
            var both: List[D64] = [held.values[_LOC], held.values[_SCALE]]
            return both^
    if _searched(d):
        return _search(d, a, n, held)
    var r = d - ST_MORE
    var h0 = held.given[0]
    var f0 = held.values[0]
    var h1 = held.given[1]
    var f1 = held.values[1]
    var has_loc = held.given[_LOC]
    var loc = held.values[_LOC] if has_loc else D64_ZERO
    var has_scale = held.given[_SCALE]
    var scale = held.values[_SCALE] if has_scale else D64_ONE
    # the laws with no shape parameter: x itself
    if d == ST_NORM or _is_plain(r) or r == CONT_CAUCHY or r == CONT_HALFCAUCHY:
        var maps: List[Int] = [SFM_SHIFT]
        # (audit w1303) with nothing held, loc and scale are the last stage's of the program that sums or of the root's: of a sample
        # on the device they stay there
        var left = List[Int]() if has_loc or has_scale else held.left.copy()
        held.stays = len(left) > 0
        var closed = 0
        if d == ST_NORM:
            closed = SFK_NORM
        elif r == CONT_EXPON:
            closed = SFK_EXPON
        elif r == CONT_HALFNORM:
            closed = SFK_HALFNORM
        elif r == CONT_UNIFORM:
            closed = SFK_UNIFORM
        elif r == CONT_LAPLACE:
            closed = SFK_LAPLACE
        var sums = _sums_left(a, n, maps, not has_loc, loc, D64_ONE, 0, closed, left)
        var y = _Stat(sums, 0, n, not has_loc)  # of x, or of x - loc where loc is held
        var low = sums[8]
        var high = sums[9]
        # what the root finders read: the statistics of x itself
        var x = y
        x.low = low
        x.high = high
        if has_loc:
            x.mean = dadd(y.mean, loc)
            x.median = dadd(y.median, loc)
        var got: List[D64]
        if d == ST_NORM:
            if not has_loc:
                loc = y.mean
            if not has_scale:
                scale = dsqrt(dadd(y.square, dmul(y.mean, y.mean))) if has_loc else dsqrt(y.square)
        elif r == CONT_EXPON or r == CONT_HALFNORM:
            if has_loc and dlt(low, loc):
                raise Error(_outside(name, String(dv(loc)), "inf"))
            if not has_loc:
                loc = low
            if not has_scale:
                var over = dsub(x.mean, loc)
                scale = over if r == CONT_EXPON else dsqrt(dadd(x.square, dmul(over, over)))
        elif r == CONT_UNIFORM:
            var ptp = dsub(high, low)
            if has_scale:
                if dgt(ptp, scale):
                    raise Error("ValueError: Invalid values in `data`.  Maximum likelihood estimation with the uniform "
                                + "distribution and fixed scale requires that np.ptp(data) <= fscale, but np.ptp(data) = "
                                + String(dv(ptp)) + " and fscale = " + String(dv(scale)) + ".")
                loc = dsub(low, dmul(D64_HALF, dsub(scale, ptp)))
            else:
                if has_loc and dlt(low, loc):
                    raise Error(_outside(name, String(dv(loc)), String(dv(high))))
                if not has_loc:
                    loc = low
                scale = dsub(high, loc)
        elif r == CONT_LAPLACE:
            if not has_loc:
                loc = y.median
            if not has_scale:
                scale = y.away
        elif r == CONT_LOGISTIC:
            got = _logistic(a, n, SFM_SHIFT, D64_ZERO, x, has_loc, loc, has_scale, scale, where, left)
            loc = got[0]
            scale = got[1]
        elif r == CONT_GUMBEL_R:
            got = _gumbel(a, n, SFM_SHIFT, D64_ZERO, False, x, has_loc, loc, has_scale, scale, where, left)
            loc = got[0]
            scale = got[1]
        elif r == CONT_GUMBEL_L:
            got = _gumbel(a, n, SFM_SHIFT, D64_ZERO, True, x, has_loc, dneg(loc), has_scale, scale, where, left)
            loc = loc if has_loc else dneg(got[0])
            scale = got[1]
        elif r == CONT_CAUCHY:
            got = _cauchy(d, a, n, held, x, has_loc, loc, has_scale, scale, where, left)
            loc = got[0]
            scale = got[1]
        elif r == CONT_HALFCAUCHY:
            if has_loc and dlt(low, loc):
                raise Error(_outside(name, String(dv(loc)), "inf"))
            if not has_loc:
                loc = low
            if not has_scale:
                got = _cauchy(d, a, n, held, x, True, loc, False, scale, where, left)
                scale = got[1]
        else:
            var k = 2 if r == CONT_RAYLEIGH else 3
            if has_loc:
                if not dgt(low, loc):
                    raise Error(_outside(name, "0", "inf"))
                scale = dsqrt(ddiv(dadd(y.square, dmul(y.mean, y.mean)), dfrom_int(k)))
            else:
                got = _power(a, n, k, x, has_scale, scale, where, left)
                loc = got[0]
                scale = got[1]
        var plain: List[D64] = [loc, scale]
        return plain^
    if r == CONT_VONMISES:
        if has_scale and not deq(scale, D64_ONE):
            raise Error("ValueError: " + where + ": fscale must be 1: the data are angles in radians")
        var maps: List[Int] = [SFM_COS, SFM_SIN]
        var sums = _sums(a, n, maps, False, loc, D64_ONE)
        var c = ddiv(sums[0], dfrom_int(n))
        var s = ddiv(sums[SF_ANSWER], dfrom_int(n))
        var length = c
        if not has_loc:
            loc = _angle(s, c)
            length = dsqrt(dadd(dmul(c, c), dmul(s, s)))
        var kappa = f0
        if not h0:
            if not dlt(length, dsub(D64_ONE, _LAST_PLACES)):
                raise Error(_all_equal(where))
            kappa = _vonmises_kappa(length) if dgt(length, D64_ZERO) else D64_ZERO
        var turn = dadd(_PI, _PI)
        loc = dsub(loc, dmul(turn, dfloor(ddiv(dadd(loc, _PI), turn))))  # in [-pi, pi), as SciPy's
        var circular: List[D64] = [kappa, loc, D64_ONE]
        return circular^
    if r == CONT_LOGGAMMA:
        # e^((x - top) / scale) is a gamma sample of shape c and scale e^((loc - top) / scale), top the largest value
        if not has_scale:
            return _search(d, a, n, held)
        var ends: List[Int] = [SFM_SHIFT]
        var plainly = _sums(a, n, ends, True, D64_ZERO, D64_ONE)
        var top = plainly[9]
        var maps: List[Int] = [SFM_EXP, SFM_SHIFT]
        var sums = _sums(a, n, maps, False, top, scale)
        var grown = _Stat(sums, 0, n, False)
        var mean_log = ddiv(_Stat(sums, 1, n, False).mean, scale)
        var got = _gamma_pair(grown.mean, mean_log, dgt(top, sums[8]), h0, f0, has_loc,
                              dexp(ddiv(dsub(loc, top), scale)), where)
        if not has_loc:
            loc = dadd(top, dmul(scale, dlog(got[1])))
        var plain: List[D64] = [f0 if h0 else got[0], loc, scale]
        return plain^
    if d == ST_BETA or r == CONT_JOHNSONSB or r == CONT_JOHNSONSU:
        if not has_loc or not has_scale:
            return _search(d, a, n, held)
        var maps = List[Int]()
        if d == ST_BETA:
            maps.append(SFM_LOG)
            maps.append(SFM_LOG_REST)
            maps.append(SFM_SHIFT)
        else:
            maps.append(SFM_LOGIT if r == CONT_JOHNSONSB else SFM_ASINH)
        var sums = _sums(a, n, maps, True, loc, scale)
        if r != CONT_JOHNSONSU and not (dgt(sums[8], loc) and dlt(dsub(sums[9], loc), scale)):
            raise Error(_outside(name, "0", "1"))
        if d == ST_BETA:
            var y = _Stat(sums, 2, n, True)
            var z = ddiv(y.mean, scale)
            var square = ddiv(ddiv(y.square, scale), scale)
            if not dgt(square, D64_ZERO) and not h0 and not h1:
                raise Error(_all_equal(where))
            # SciPy's start, the moments'; at a held shape the other one from the mean
            var rest = dsub(D64_ONE, z)
            var grow = dsub(ddiv(dmul(z, rest), square), D64_ONE) if dgt(square, D64_ZERO) else D64_ONE
            var a0 = f0 if h0 else (ddiv(dmul(f1, z), rest) if h1 else dmul(z, grow))
            var b0 = f1 if h1 else (ddiv(dmul(f0, rest), z) if h0 else dmul(rest, grow))
            var shapes = _beta_shapes(dsub(_Stat(sums, 0, n, True).mean, dlog(scale)), _Stat(sums, 1, n, True).mean, a0, b0,
                                      h0, h1)
            var ended: List[D64] = [shapes[0], shapes[1], loc, scale]
            return ended^
        # a + b w is standard normal, w = logit z or asinh z: sum b w (a + b w) = n and mean (a + b w) = 0
        var w = _Stat(sums, 0, n, True)
        var second = dadd(w.square, dmul(w.mean, w.mean))
        var b = f1
        if not h1:
            var top = second if h0 else w.square
            if not dgt(top, D64_ZERO):
                raise Error(_all_equal(where))
            if h0:
                var am = dmul(f0, w.mean)
                var root = dsqrt(dadd(dmul(am, am), dmul(dfrom_int(4), second)))
                b = ddiv(dsub(root, am), dmul(D64_TWO, second))
            else:
                b = ddiv(D64_ONE, dsqrt(w.square))
        var shifted = f0 if h0 else dneg(dmul(b, w.mean))
        var johnson: List[D64] = [shifted, b, loc, scale]
        return johnson^
    # the laws of y = x - loc on one side of a known loc
    var placed = r == CONT_PARETO and not has_loc and has_scale
    if placed:
        # the smallest value is where the support starts: loc + scale
        var ends: List[Int] = [SFM_SHIFT]
        var plainly = _sums(a, n, ends, True, D64_ZERO, D64_ONE)
        loc = dsub(plainly[8], scale)
        has_loc = True
    if not has_loc:
        # the laws SciPy solves for loc; where their equation has no root it takes the search too
        var solved = List[D64]()
        if r == CONT_LOGNORM:
            solved = _lognorm_edge(a, n, held)
        elif r == CONT_PARETO:
            solved = _pareto_edge(a, n, held)
        elif r == CONT_POWERLAW:
            solved = _powerlaw_edge(a, n, held)
        if len(solved) > 0:
            return solved^
        return _search(d, a, n, held)
    var below = r == CONT_WEIBULL_MAX
    var maps: List[Int] = [SFM_LOG_BELOW if below else SFM_LOG]
    if not (below or r == CONT_WEIBULL_MIN or r == CONT_LOGNORM or r == CONT_FISK or r == CONT_LOGLAPLACE or r == CONT_PARETO
            or r == CONT_POWERLAW):
        maps.append(SFM_INVERSE if r == CONT_INVGAMMA or r == CONT_INVGAUSS else SFM_SHIFT)
        if r == CONT_INVGAUSS:
            maps.append(SFM_SHIFT)
    var sums = _sums(a, n, maps, True, loc, D64_ONE)
    var low = sums[8]
    var high = sums[9]
    if below:
        if not dlt(high, loc):
            raise Error(_outside(name, "-inf", "0"))
    elif not dgt(low, loc):
        raise Error(_outside(name, "0", "inf"))
    var spread = dgt(high, low)
    var logs = _Stat(sums, 0, n, True)
    var shape = f0 if h0 else D64_ONE
    if r == CONT_LOGNORM:
        var centre = dlog(scale) if has_scale else logs.mean
        if not has_scale:
            scale = dexp(logs.mean)
        if not h0:
            var off = dsub(logs.mean, centre)
            shape = dsqrt(dadd(logs.square, dmul(off, off)))
    elif r == CONT_LOGLAPLACE:
        # log y follows the Laplace law of location log(scale) and scale 1 / c
        var centre = logs.median
        var away = logs.away
        if has_scale and not h0:
            centre = dlog(scale)
            away = _mean_distance(a, n, loc, centre)
        if not has_scale:
            scale = dexp(centre)
        if not h0:
            if not dgt(away, D64_ZERO):
                raise Error(_all_equal(where))
            shape = ddiv(D64_ONE, away)
    elif r == CONT_PARETO:
        var room = dsub(low, loc)
        if has_scale and not placed and dlt(room, scale):
            raise Error(_outside(name, "1", "inf"))
        if not has_scale:
            scale = room
        if not h0:
            var rise = dsub(logs.mean, dlog(scale))
            if not dgt(rise, D64_ZERO):
                raise Error(_all_equal(where))
            shape = ddiv(D64_ONE, rise)
    elif r == CONT_POWERLAW:
        var room = dsub(high, loc)
        if has_scale and dgt(room, scale):
            raise Error(_outside(name, "0", "1"))
        if not has_scale:
            scale = room
        if not h0:
            var fall = dsub(dlog(scale), logs.mean)
            if not dgt(fall, D64_ZERO):
                raise Error(_all_equal(where))
            shape = ddiv(D64_ONE, fall)
    elif r == CONT_FISK:
        # log y follows the logistic law of location log(scale) and scale 1 / c
        var got = _logistic(a, n, SFM_LOG, loc, logs, has_scale, dlog(scale), h0, ddiv(D64_ONE, shape), where, List[Int]())
        if not has_scale:
            scale = dexp(got[0])
        if not h0:
            shape = ddiv(D64_ONE, got[1])
    elif r == CONT_WEIBULL_MIN or below:
        # -log |y| follows the Gumbel law of location -log(scale) and scale 1 / c
        var got = _gumbel(a, n, maps[0], loc, True, logs, has_scale, dneg(dlog(scale)), h0, ddiv(D64_ONE, shape), where, List[Int]())
        if not has_scale:
            scale = dexp(dneg(got[0]))
        if not h0:
            shape = ddiv(D64_ONE, got[1])
    elif r == CONT_INVGAUSS:
        # y = scale X, X of mean mu and shape 1: the mean is mu scale, and with it the scale is n / sum (1 / y - 1 / mean)
        var back = _Stat(sums, 1, n, True).mean
        var mean = _Stat(sums, 2, n, True).mean
        if not has_scale:
            if h0:
                # back s^2 - s - mean / mu^2 = 0
                var part = ddiv(ddiv(dmul(dfrom_int(4), dmul(back, mean)), shape), shape)
                scale = ddiv(dadd(D64_ONE, dsqrt(dadd(D64_ONE, part))), dmul(D64_TWO, back))
            else:
                var rest = dsub(back, ddiv(D64_ONE, mean))
                if not spread or not dgt(rest, D64_ZERO):
                    raise Error(_all_equal(where))
                scale = ddiv(D64_ONE, rest)
        if not h0:
            shape = ddiv(mean, scale)
    else:
        var y = _Stat(sums, 1, n, True)
        var got: List[D64]
        if r == CONT_INVGAMMA:
            # 1 / y is a gamma sample of shape a and scale 1 / scale
            got = _gamma_pair(y.mean, dneg(logs.mean), spread, h0, shape, has_scale, ddiv(D64_ONE, scale), where)
            shape = got[0]
            scale = scale if has_scale else ddiv(D64_ONE, got[1])
        elif r == CONT_CHI:
            # y^2 is a gamma sample of shape df / 2 and scale 2 scale^2
            var square = dadd(y.square, dmul(y.mean, y.mean))
            got = _gamma_pair(square, dadd(logs.mean, logs.mean), spread, h0, dmul(D64_HALF, shape), has_scale,
                              dmul(D64_TWO, dmul(scale, scale)), where)
            shape = shape if h0 else dadd(got[0], got[0])
            scale = scale if has_scale else dsqrt(dmul(D64_HALF, got[1]))
        elif d == ST_CHI2:
            got = _gamma_pair(y.mean, logs.mean, spread, h0, dmul(D64_HALF, shape), has_scale, dadd(scale, scale), where)
            shape = shape if h0 else dadd(got[0], got[0])
            scale = scale if has_scale else dmul(D64_HALF, got[1])
        else:
            got = _gamma_pair(y.mean, logs.mean, spread, h0, shape, has_scale, scale, where)
            shape = got[0]
            scale = got[1]
    var answer: List[D64] = [shape, loc, scale]
    return answer^


def _mean_distance(a: FnIntPtr, n: Int, loc: D64, centre: D64) raises -> D64:
    """The mean of |log(x - loc) - centre|."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, n, 0)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var given: List[D64] = [loc, D64_ONE, centre]
    var words = _words(prog, given)
    var v = prog.work(2 * n)
    var rec = prog.work(2 * SK_AD_REC * nb)
    prep_program_stage(prog.program, SF_MAP + SFM_LOG, nb, xo, n, v, words)
    prep_program_stage(prog.program, SF_LINEAR, nb, v, n, nb, rec, 2, words + 4)
    var folded = prog.alloc(2 * SF_ANSWER)
    prep_program_stage(prog.program, SF_FOLD, 1, xo, n, nb, rec, -1, folded)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var total = _read_d(ran.address(), folded + 4)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return ddiv(total, dfrom_int(n))


# ---------------------------------------------------------------- the search in several parameters


def _searched(d: Int) -> Bool:
    """A law whose likelihood equations have no closed or one-dimensional form, whatever is held."""
    var r = d - ST_MORE
    return (d == ST_T or d == ST_F or r == CONT_GENEXTREME or r == CONT_GENPARETO or r == CONT_TRUNCNORM or r == CONT_TRIANG
            or r == CONT_EXPONWEIB or r == CONT_EXPONPOW or r == CONT_GOMPERTZ or r == CONT_NCT or r == CONT_NCX2
            or r == CONT_NCF or r == CONT_SKEWNORM or r >= CONT_COUNT)


struct _Spread(ImplicitlyCopyable, Movable):
    """What a search's start reads of the sample: the mean, the variance (over n), the skewness and the excess kurtosis
    (NaN where the data are all equal, as SciPy's), the smallest and the largest value."""
    var mean: D64
    var square: D64
    var skew: D64
    var kurt: D64
    var low: D64
    var high: D64

    def __init__(out self, s: List[D64], n: Int):
        # the sums are of y, the distance from the median: the central moments by the binomial in d, the mean of y
        var nn = dfrom_int(n)
        var d = ddiv(s[0], nn)
        var p2 = ddiv(s[1], nn)
        var p3 = ddiv(s[3], nn)
        var p4 = ddiv(s[4], nn)
        var d2 = dmul(d, d)
        var m2 = dmax(D64_ZERO, dsub(p2, d2))
        var m3 = dadd(dsub(p3, dmul(dfrom_int(3), dmul(d, p2))), dmul(D64_TWO, dmul(d2, d)))
        var m4 = dsub(dadd(dsub(p4, dmul(dfrom_int(4), dmul(d, p3))), dmul(dfrom_int(6), dmul(d2, p2))),
                      dmul(dfrom_int(3), dmul(d2, d2)))
        self.mean = dadd(s[7], d)
        self.square = m2
        self.skew = ddiv(m3, dmul(m2, dsqrt(m2)))
        self.kurt = dsub(ddiv(m4, dmul(m2, m2)), dfrom_int(3))
        self.low = s[8]
        self.high = s[9]


struct _Law(ImplicitlyCopyable, Movable):
    """The standardized law at given shape parameters: its mean, its variance (SciPy's `stats`: infinite or NaN where they do
    not exist) and the ends of its support."""
    var mean: D64
    var square: D64
    var lower: D64
    var upper: D64

    def __init__(out self, d: Int, s1: D64, s2: D64, s3: D64):
        self.mean = D64_NAN
        self.square = D64_NAN
        self.lower = D64_NEG_INF
        self.upper = D64_INF
        comptime for k in range(ST_CONTINUOUS):
            if d == k:
                self.mean = _std_moment_step[k](1, D64_ONE, D64_ZERO, s1, s2)
                self.square = _std_var[k](s1, s2)
                self.lower = _dist_lower[k](s1, s2)
                self.upper = _dist_upper[k](s1, s2)
        comptime for k in range(LAW_INTEGRAL_FIRST):
            if d == ST_MORE + k:
                if not ((k == CONT_TRUNCNORM or k == LAW_LOGUNIFORM) and not dlt(s1, s2)):  # (no law between equal ends)
                    self.mean = law_stat[k, CONT_MEAN](s1, s2, s3)
                    self.square = law_stat[k, CONT_VAR](s1, s2, s3)
                self.lower = _dist_lower[ST_MORE + k](s1, s2, s3)
                self.upper = _dist_upper[ST_MORE + k](s1, s2, s3)
        # (lane w810) the laws whose tails are an integral; levy_stable's start reads percentiles
        comptime for k in range(ST_LAWS_LAST, ST_DISC_LAST):
            comptime if k != ST_LEVY_STABLE:
                if d == k:
                    if _dist_ok[k](s1, s2, s3, D64_ONE):
                        self.mean = law_stat[law_row(k), CONT_MEAN](s1, s2, s3, D64_ONE)
                        self.square = law_stat[law_row(k), CONT_VAR](s1, s2, s3, D64_ONE)
                    self.lower = _dist_lower[k](s1, s2, s3)
                    self.upper = _dist_upper[k](s1, s2, s3)


def _weibull_start(skew: D64) -> D64:
    """c between 0.02 and 10^4 whose Weibull law has this skewness, which falls as c rises (weibull_min.fit's start)."""
    var lo = _quotient(2, 100)
    var hi = dfrom_int(10000)
    for _ in range(_SCALAR_STEPS):  # small-loop(bisections of one scalar: 10^4 / 2^60 is left)
        var c = dmul(D64_HALF, dadd(lo, hi))
        if dgt(cont_stat[CONT_WEIBULL_MIN, CONT_SKEW](c, D64_ONE, D64_ZERO), skew):
            lo = c
        else:
            hi = c
    return dmul(D64_HALF, dadd(lo, hi))


def _skewnorm_start(skew: D64, moments: Bool) -> D64:
    """a whose skew-normal law has this skewness, held to 0.99 (skewnorm.fit's start) or, for the estimate by `moments`, to
    the largest a skew-normal law has, where a is infinite: with u = |skew|^(2/3) and v = ((4 - pi) / 2)^(2/3),
    delta^2 = pi / 2 u / (u + v) and a = delta / sqrt(1 - delta^2)."""
    var size = dabs(skew)
    if not dgt(size, D64_ZERO):
        return D64_ZERO if deq(size, D64_ZERO) else D64_NAN
    if not moments and dgt(size, _quotient(99, 100)):
        size = _quotient(99, 100)
    var third = _quotient(2, 3)
    var u = dexp(dmul(third, dlog(size)))
    var v = dexp(dmul(third, dlog(dmul(D64_HALF, dsub(dfrom_int(4), _PI)))))
    var square = ddiv(dmul(dmul(D64_HALF, _PI), u), dadd(u, v))
    var a = dsqrt(ddiv(square, dsub(D64_ONE, square))) if dlt(square, D64_ONE) else D64_INF
    return a if dgt(skew, D64_ZERO) else dneg(a)


def _beta_start(m: _Spread) -> List[D64]:
    """a and b of the beta law with the sample's skewness and kurtosis, the two equations of SciPy's `_fitstart` in closed form
    (Pearson's first type: r = a + b = 6 (B2 - B1 - 1) / (6 + 3 B1 - 2 B2), B1 the skewness squared, B2 the kurtosis); 1 and
    1, where SciPy's solver starts, for a sample no beta law has the two of."""
    var ones: List[D64] = [D64_ONE, D64_ONE]
    var b1 = dmul(m.skew, m.skew)
    var b2 = dadd(m.kurt, dfrom_int(3))
    var top = dmul(dfrom_int(6), dsub(dsub(b2, b1), D64_ONE))
    var below = dsub(dadd(dfrom_int(6), dmul(dfrom_int(3), b1)), dmul(D64_TWO, b2))
    if not dgt(top, D64_ZERO) or not dgt(below, D64_ZERO):
        return ones^
    var r = ddiv(top, below)
    var r2 = dadd(r, D64_TWO)
    var part = dsqrt(dadd(dmul(dmul(r2, r2), b1), dmul(dfrom_int(16), dadd(r, D64_ONE))))
    var tilt = ddiv(dmul(r2, m.skew), part)  # above 0 where the longer tail is on the right: a below b
    var half = dmul(D64_HALF, r)
    var both: List[D64] = [dmul(half, dsub(D64_ONE, tilt)), dmul(half, dadd(D64_ONE, tilt))]
    return both^


def _start(d: Int, m: _Spread, mut held: _Held, moments: Bool = False) -> List[D64]:
    """Where SciPy's search starts, a parameter row (the two shapes, loc, scale, the third shape). The law's `_fitstart`: its
    shapes (1 unless named below), then loc and scale from the mean and the variance, or where that support does not hold the
    data one that does with a tenth of their range to spare (`_fit_loc_scale_support`); the caller's guesses stand in the
    place of each. weibull_min and skewnorm have their own: the shape by the skewness, loc and scale by the mean and the
    variance at what is held or guessed; `moments`: that row is their estimate by the method of moments, which reads no
    guess."""
    var r = d - ST_MORE
    var row_of = law_row(d) if d >= ST_LAWS_LAST else r
    var s1 = D64_ONE
    var s2 = D64_ONE
    var s3 = D64_ONE
    var by_skew = r == CONT_SKEWNORM
    if r == CONT_WEIBULL_MIN:
        # (below the skewness of c = 10^4 SciPy takes the common start)
        by_skew = moments or held.given[0] or held.started[0] or not dlt(
            m.skew, cont_stat[CONT_WEIBULL_MIN, CONT_SKEW](dfrom_int(10000), D64_ONE, D64_ZERO))
    if by_skew:
        if held.given[0]:
            s1 = held.values[0]
        elif held.started[0] and not moments:
            s1 = held.start(0, s1)
        else:
            s1 = _skewnorm_start(m.skew, moments) if r == CONT_SKEWNORM else _weibull_start(m.skew)
    elif d == ST_GAMMA:
        s1 = ddiv(dfrom_int(4), dadd(_quotient(1, 100000000), dmul(m.skew, m.skew)))
    elif d == ST_BETA:
        var both = _beta_start(m)
        s1 = both[0]
        s2 = both[1]
    elif r == CONT_GENEXTREME:
        s1 = D64_HALF if dlt(m.skew, D64_ZERO) else dneg(D64_HALF)
    elif r == CONT_TRUNCNORM or r == LAW_LOGUNIFORM:
        s1 = m.low
        s2 = m.high
    elif r == LAW_ERLANG:
        s1 = dmax(D64_ONE, dfloor(ddiv(dfrom_int(4), dadd(_quotient(1, 100000000), dmul(m.skew, m.skew)))))
    elif r == LAW_INVWEIBULL:
        s1 = D64_TWO
    elif r == LAW_CRYSTALBALL:
        s2 = _quotient(3, 2)
    elif r == LAW_TRUNCWEIBULL_MIN:
        s2 = D64_ZERO
    elif row_of == LAW_NORMINVGAUSS:
        s2 = D64_HALF
    elif row_of == LAW_GENHYPERBOLIC:
        s3 = D64_HALF
    elif row_of == LAW_STUDENTIZED_RANGE:
        s1 = D64_TWO
    elif r == LAW_TRAPEZOID:
        s1 = _quotient(33, 100)
        s2 = _quotient(66, 100)
    elif r == LAW_WRAPCAUCHY or r == LAW_NAKAGAMI or r == LAW_TRUNCPARETO:
        # the laws whose start is a support that begins at the smallest value (truncpareto's ends at the largest too: SciPy
        # starts it at a Pareto law's estimate)
        var span = dsub(m.high, m.low)
        var over = dsub(m.mean, m.low)
        var place = m.low
        var wide = ddiv(span, dadd(_PI, _PI))
        if r == LAW_WRAPCAUCHY:
            s1 = D64_HALF
        elif r == LAW_NAKAGAMI:
            wide = dsqrt(dadd(m.square, dmul(over, over)))
        else:
            s2 = D64_TWO
            wide = span
            place = dsub(m.low, span)
        var placed: List[D64] = [s1, s2, place, wide, D64_ONE]
        for k in range(_PARAMETERS):  # small-loop(the parameters)
            if not held.given[k]:
                placed[_row_word(k)] = held.start(k, placed[_row_word(k)])
        return placed^
    var law = _Law(d, s1, s2, s3)
    var scale = dsqrt(ddiv(m.square, law.square))
    if by_skew:
        if held.given[_SCALE]:
            scale = held.values[_SCALE]
        elif not moments:
            scale = held.start(_SCALE, scale)
        var place = dsub(m.mean, dmul(scale, law.mean))
        if not moments and not held.given[_LOC]:
            place = held.start(_LOC, place)
        var own: List[D64] = [s1, s2, place, scale, D64_ONE]
        return own^
    var loc = dsub(m.mean, dmul(scale, law.mean))
    if not deq(dsub(loc, loc), D64_ZERO):
        loc = D64_ZERO
    if not dgt(scale, D64_ZERO) or deq(scale, D64_INF):
        scale = D64_ONE
    var wide = dsub(law.upper, law.lower)
    if dgt(wide, D64_ZERO) and not (dlt(dadd(loc, dmul(law.lower, scale)), m.low)
                                    and dlt(m.high, dadd(loc, dmul(law.upper, scale)))):
        var span = dsub(m.high, m.low)
        var margin = dmul(_quotient(1, 10), span)
        scale = D64_ONE
        if dlt(wide, D64_INF):
            loc = dsub(dsub(m.low, law.lower), margin)
            scale = ddiv(dadd(span, dmul(D64_TWO, margin)), wide)
        elif dgt(law.lower, D64_NEG_INF):
            loc = dsub(dsub(m.low, law.lower), margin)
        else:
            loc = dadd(dsub(m.high, law.upper), margin)
    var row: List[D64] = [s1, s2, loc, scale, s3]
    if dist_fourth(d):
        row.append(D64_ONE)
    for k in range(len(row)):  # small-loop(the parameters)
        if not held.given[k]:
            row[_row_word(k)] = held.start(k, row[_row_word(k)])
    return row^


@always_inline
def _row_word(k: Int) -> Int:
    """Parameter k's word of a parameter row (the two shapes, loc, scale, the third shape, the fourth)."""
    if k == _FOURTH:
        return k
    return (4 if k == 2 else k) if k < _LOC else k - 1


def _split(d: Int, held: _Held, mut row: List[D64], mut order: List[Int], mut free: List[Int]):
    """What is held written into the row; `order` every parameter's word of it, in SciPy's order (the shapes, loc, scale), and
    `free` those of the free ones."""
    var shapes = cont_shape_count(d)
    for i in range(_PARAMETERS + 1):  # small-loop(f0, f1, f2, f3, floc, fscale)
        if i <= _LOC and i >= shapes:
            continue
        var k = i if i < _LOC else (_FOURTH if i == _LOC else i - 1)
        var at = _row_word(k)
        order.append(at)
        if held.given[k]:
            row[at] = held.values[k]
        else:
            free.append(at)


def _picked(row: List[D64], order: List[Int]) -> List[D64]:
    """The answer: the row's words in SciPy's order."""
    var answer = List[D64](capacity=len(order))
    for k in range(len(order)):  # small-loop(over the parameters)
        answer.append(row[order[k]])
    return answer^


def _placed(d: Int, rows: Int, n: Int, mut sample: List[Float32], slot: Int) raises -> Int:
    """(lane w805) CensoredData's n rows (low, high) at `rows`: the value that stands for each written to `sample`, or (`slot` not
    -1) left on the device in that slot (x_prep/stats_censored.mojo `place_block`); how many of them are censored."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [rows]
    var xo = enc_input(prog, 2 * n, 0)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var stood = prog.alloc(n)
    var rec = prog.work(2 * SK_AD_REC * nb)
    prep_program_stage(prog.program, SX_PLACE, nb, xo, n, stood, nb, 0, rec)
    var folded = prog.alloc(2 * SF_ANSWER)
    prep_program_stage(prog.program, SF_FOLD, 1, xo, n, nb, rec, -1, folded)
    var kept = List[Int]()
    if slot >= 0:
        kept = [stood, n, slot]
    var ran = fn_prog_run_kept(fn_select_plan().route, prog, owners, List[Int](), kept)
    if slot < 0:
        _copy_words(Int(sample.unsafe_ptr()), ran.address(), stood, n)
    var censored = dto_int(_read_d(ran.address(), folded))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return censored


struct _Leaves(Copyable, Movable):
    """What a search's programs leave on the device (audit w1303): the slots of the estimates (none: nothing), and of each estimate the free
    parameter whose vertex word it is, or -1 and its held value."""
    var left: List[Int]
    var which: List[Int]
    var values: List[D64]

    def __init__(out self):
        self.left = List[Int]()
        self.which = List[Int]()
        self.values = List[D64]()

    def __init__(out self, left: List[Int], order: List[Int], free: List[Int], row: List[D64]):
        """`order` and `free`: the estimates' and the free parameters' words of the parameter row `row`."""
        self.left = left.copy()
        self.which = List[Int]()
        self.values = List[D64]()
        for k in range(len(left)):  # small-loop(the estimates)
            var at = -1
            for j in range(len(free)):  # small-loop(the free parameters)
                if free[j] == order[k]:
                    at = j
            self.which.append(at)
            self.values.append(row[order[k]])

    def put(self, mut prog: EncProgram, state: Int) -> List[Int]:
        """The stages that place the best vertex of the search's state at `state`, and what is held, in the regions which the run copies into
        the slots: a program that is not the search's last leaves what the next one writes over."""
        var kept = List[Int]()
        for k in range(len(self.left)):  # small-loop(the estimates; none of a host sample)
            var src = state + 2 * (SF_SEARCH_HEAD + 1 + self.which[k])
            if self.which[k] < 0:
                var held: List[D64] = [self.values[k]]
                src = _words(prog, held)
            var to = prog.alloc(2)
            prep_program_stage(prog.program, SF_PUT, 1, src, to)
            kept.append(to)
            kept.append(2)
            kept.append(self.left[k])
        return kept^


def _censored_program(d: Int, rows: Int, n: Int, given: List[D64], free: Int, places: Int, wide: Int, leaves: _Leaves) raises -> List[D64]:
    """(lane w805) `_search_program` over CensoredData's n rows (low, high): the rows widened, and each round's blocks the
    censored log likelihood's, which holds its own log(scale) (0 values for the step's). A trial point's parameter row is `wide`
    words, as `_search_program`'s (lane w815's merge: six with a fourth shape; the block reads the same count, at compile time)."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [rows]
    var xo = enc_input(prog, 2 * n, 0)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var plain: List[D64] = [D64_ZERO, D64_ONE]
    var placed = _words(prog, plain)
    var first = _words(prog, given)
    var words = len(given)
    var points = sf_search_points(free)
    var state = prog.work(2 * words)
    var row_words = state + 2 * sf_search_rows_at(free)
    var v = prog.work(4 * n)
    var rec = prog.work(2 * SK_AD_REC * nb * points)
    prep_program_stage(prog.program, SF_MAP + SFM_SHIFT, (2 * n + SK_BLOCK - 1) // SK_BLOCK, xo, 2 * n, v, placed)
    prep_program_stage(prog.program, SF_PUT, words, first, state)
    for _ in range(_SEARCH_ROUNDS):  # driver-loop: over the search's iterations
        prep_program_stage(prog.program, SX_CENSORED + d, nb * points, v, n, 0, nb, row_words, rec)
        prep_program_stage(prog.program, SF_SEARCH_STEP, 1, 0, nb, rec, state, free, places, _SEARCH_LIMIT * free, wide)
    var kept = prog.alloc(2 * words)
    prep_program_stage(prog.program, SF_PUT, words, state, kept)
    var stay = leaves.put(prog, state)
    var ran = fn_prog_run_kept(fn_select_plan().route, prog, owners, List[Int](), stay)
    var answer = List[D64](capacity=words)
    for k in range(words):  # small-loop(the state's words: at most 100)
        answer.append(_read_d(ran.address(), kept + 2 * k))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return answer^


def _search_program(d: Int, a: FnIntPtr, n: Int, given: List[D64], free: Int, places: Int, wide: Int, kind: Int,
                    leaves: _Leaves) raises -> List[D64]:
    """The search's state (x_prep/stats_fit.mojo THE SEARCH'S STATE) after _SEARCH_ROUNDS more iterations: the sample widened
    once (and sorted for the spacings), then a round is the blocks of every trial point (its parameter row `wide` words) and one
    step."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, n, 0)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var plain: List[D64] = [D64_ZERO, D64_ONE]
    var placed = _words(prog, plain)
    var first = _words(prog, given)
    var words = len(given)
    var points = sf_search_points(free)
    var state = prog.work(2 * words)
    var rows = state + 2 * sf_search_rows_at(free)
    var v = prog.work(2 * n)
    var rec = prog.work(2 * SK_AD_REC * nb * points)
    prep_program_stage(prog.program, SF_MAP + SFM_SHIFT, nb, xo, n, v, placed)
    prep_program_stage(prog.program, SF_PUT, words, first, state)
    var scaled = n  # (a density's sum lacks n log(scale); a distribution function's has no such term)
    if kind == SK_DIST_SPACING:
        v = sorted_lines64(prog, v, n, 1)
        scaled = 0
    for _ in range(_SEARCH_ROUNDS):  # driver-loop: over the search's iterations
        prep_program_stage(prog.program, SK_DIST + d, nb * points, v, n, 0, nb, rows, rec, kind)
        prep_program_stage(prog.program, SF_SEARCH_STEP, 1, scaled, nb, rec, state, free, places, _SEARCH_LIMIT * free, wide)
    var kept = prog.alloc(2 * words)
    prep_program_stage(prog.program, SF_PUT, words, state, kept)
    var stay = leaves.put(prog, state)
    var ran = fn_prog_run_kept(fn_select_plan().route, prog, owners, List[Int](), stay)
    var answer = List[D64](capacity=words)
    for k in range(words):  # small-loop(the state's words: at most 100)
        answer.append(_read_d(ran.address(), kept + 2 * k))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return answer^


def _between(table: List[Int], columns: Int, rows_at: List[Int], columns_at: List[Int], y: D64, x: D64) -> D64:
    """The table's value, thousandths, at row coordinate y and column coordinate x: linear in each between the coordinates given
    (thousandths, ascending), the table's edge beyond them (SciPy's RectBivariateSpline of degree 1)."""
    var i = 0
    while i < len(rows_at) - 2 and dgt(y, _quotient(rows_at[i + 1], 1000)):  # small-loop(at most 15 rows)
        i += 1
    var j = 0
    while j < columns - 2 and dgt(x, _quotient(columns_at[j + 1], 1000)):  # small-loop(at most 6 columns)
        j += 1
    var y0 = _quotient(rows_at[i], 1000)
    var x0 = _quotient(columns_at[j], 1000)
    var u = ddiv(dsub(y, y0), dsub(_quotient(rows_at[i + 1], 1000), y0))
    var v = ddiv(dsub(x, x0), dsub(_quotient(columns_at[j + 1], 1000), x0))
    u = dmin(D64_ONE, dmax(D64_ZERO, u))
    v = dmin(D64_ONE, dmax(D64_ZERO, v))
    var at = i * columns + j
    var near = dadd(dmul(dsub(D64_ONE, v), dfrom_int(table[at])), dmul(v, dfrom_int(table[at + 1])))
    var far = dadd(dmul(dsub(D64_ONE, v), dfrom_int(table[at + columns])), dmul(v, dfrom_int(table[at + columns + 1])))
    return ddiv(dadd(dmul(dsub(D64_ONE, u), near), dmul(u, far)), dfrom_int(1000))


def _stable_start(a: FnIntPtr, n: Int) raises -> List[D64]:
    """Where SciPy's search for levy_stable's parameters starts (`_fitstart_S1`): J. H. McCulloch, "Simple consistent estimators
    of stable distribution parameters", Communications in Statistics - Simulation and Computation 15 (1986), its tables III, IV,
    V and VII (thousandths), read from five percentiles of the sample. A parameter row, its third word 0: Nolan's S1."""
    # rows: nu_alpha (III, IV), alpha rising (V, VII); columns: nu_beta, beta
    var nu_alphas: List[Int] = [2439, 2500, 2600, 2700, 2800, 3000, 3200, 3500, 4000, 5000, 6000, 8000, 10000, 15000, 25000]
    var nu_betas: List[Int] = [0, 100, 200, 300, 500, 700, 1000]
    var alphas: List[Int] = [500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000]
    var betas: List[Int] = [0, 250, 500, 750, 1000]
    var alpha_of: List[Int] = [
        2000, 2000, 2000, 2000, 2000, 2000, 2000,
        1916, 1924, 1924, 1924, 1924, 1924, 1924,
        1808, 1813, 1829, 1829, 1829, 1829, 1829,
        1729, 1730, 1737, 1745, 1745, 1745, 1745,
        1664, 1663, 1663, 1668, 1676, 1676, 1676,
        1563, 1560, 1553, 1548, 1547, 1547, 1547,
        1484, 1480, 1471, 1460, 1448, 1438, 1438,
        1391, 1386, 1378, 1364, 1337, 1318, 1318,
        1279, 1273, 1266, 1250, 1210, 1184, 1150,
        1128, 1121, 1114, 1101, 1067, 1027, 973,
        1029, 1021, 1014, 1004, 974, 935, 874,
        896, 892, 884, 883, 855, 823, 769,
        818, 812, 806, 801, 780, 756, 691,
        698, 695, 692, 689, 676, 656, 597,
        593, 590, 588, 586, 579, 563, 513]
    var beta_of: List[Int] = [
        0, 2160, 1000, 1000, 1000, 1000, 1000,
        0, 1592, 3390, 1000, 1000, 1000, 1000,
        0, 759, 1800, 1000, 1000, 1000, 1000,
        0, 482, 1048, 1694, 1000, 1000, 1000,
        0, 360, 760, 1232, 2229, 1000, 1000,
        0, 253, 518, 823, 1575, 1000, 1000,
        0, 203, 410, 632, 1244, 1906, 1000,
        0, 165, 332, 499, 943, 1560, 1000,
        0, 136, 271, 404, 689, 1230, 2195,
        0, 109, 216, 323, 539, 827, 1917,
        0, 96, 190, 284, 472, 693, 1759,
        0, 82, 163, 243, 412, 601, 1596,
        0, 74, 147, 220, 377, 546, 1482,
        0, 64, 128, 191, 330, 478, 1362,
        0, 56, 112, 167, 285, 428, 1274]
    var width_of: List[Int] = [
        2588, 3073, 4534, 6636, 9144,
        2337, 2634, 3542, 4808, 6247,
        2189, 2392, 3004, 3844, 4775,
        2098, 2244, 2676, 3265, 3912,
        2040, 2149, 2461, 2886, 3356,
        2000, 2085, 2311, 2624, 2973,
        1980, 2040, 2205, 2435, 2696,
        1965, 2007, 2125, 2294, 2491,
        1955, 1984, 2067, 2188, 2333,
        1946, 1967, 2022, 2106, 2211,
        1939, 1952, 1988, 2045, 2116,
        1933, 1940, 1962, 1997, 2043,
        1927, 1930, 1943, 1961, 1987,
        1921, 1922, 1927, 1936, 1947,
        1914, 1915, 1916, 1918, 1921,
        1908, 1908, 1908, 1908, 1908]
    var shift_of: List[Int] = [
        0, -61, -279, -659, -1198,
        0, -78, -272, -581, -997,
        0, -89, -262, -520, -853,
        0, -96, -250, -469, -742,
        0, -99, -237, -424, -652,
        0, -98, -223, -380, -576,
        0, -95, -208, -346, -508,
        0, -90, -192, -310, -447,
        0, -84, -173, -276, -390,
        0, -75, -154, -241, -335,
        0, -66, -134, -206, -283,
        0, -56, -111, -170, -232,
        0, -43, -88, -132, -179,
        0, -30, -61, -92, -123,
        0, -17, -32, -49, -64,
        0, 0, 0, 0, 0]
    var hundredths: List[Int] = [5, 25, 50, 75, 95]
    var at = _percentiles(a, n, hundredths)
    var middle = dsub(at[3], at[1])
    var whole = dsub(at[4], at[0])
    var nu_alpha = ddiv(whole, middle)
    var nu_beta = ddiv(dsub(dadd(at[4], at[0]), dmul(D64_TWO, at[2])), whole)
    var lean = dabs(nu_beta)  # (both tables of beta are odd in it)
    var below = dlt(nu_beta, D64_ZERO)
    var alpha = D64_TWO
    var beta = D64_ZERO if not dgt(lean, D64_ZERO) else D64_ONE
    if dge(nu_alpha, _quotient(2439, 1000)):
        alpha = _between(alpha_of, 7, nu_alphas, nu_betas, nu_alpha, lean)
        beta = dmin(D64_ONE, _between(beta_of, 7, nu_alphas, nu_betas, nu_alpha, lean))
    var scale = ddiv(middle, _between(width_of, 5, alphas, betas, alpha, beta))
    var shift = _between(shift_of, 5, alphas, betas, alpha, beta)
    if below:
        beta = dneg(beta)
        shift = dneg(shift)
    # delta = zeta - beta c tan(pi alpha / 2), zeta alone at alpha = 1
    var loc = dadd(at[2], dmul(scale, dadd(shift, stable_zeta(alpha, beta))))
    var row: List[D64] = [alpha, beta, loc, scale, D64_ZERO]
    return row^


def _search(d: Int, a: FnIntPtr, n: Int, mut held: _Held, rows: Int = 0) raises -> List[D64]:
    """The shape parameters, loc and scale where scipy.optimize.fmin ends on the penalized negative log likelihood over what is
    not held, from `_start` (module note, THE SEARCH). `rows`, when not 0: the address of CensoredData's rows, whose
    likelihood is then the one searched (the sample at a[0] is what stands for them, `_placed`: every start, levy_stable's
    percentiles too, reads that sample)."""
    var maps: List[Int] = [SFM_SHIFT]
    var row: List[D64]
    if d - ST_MORE == CONT_CAUCHY or d - ST_MORE == LAW_SKEWCAUCHY:
        # the law has no moments: its `_fitstart` reads the quartiles
        var quarters: List[Int] = [25, 50, 75]
        var at = _percentiles(a, n, quarters)
        row = [D64_ONE, D64_ONE, at[1], dmul(D64_HALF, dsub(at[2], at[0])), D64_ONE]
        if d - ST_MORE == LAW_SKEWCAUCHY and not held.given[0]:
            row[0] = held.start(0, D64_ZERO)
        if not held.given[_LOC]:
            row[2] = held.start(_LOC, row[2])
        if not held.given[_SCALE]:
            row[3] = held.start(_SCALE, row[3])
    elif d == ST_LEVY_STABLE:
        row = _stable_start(a, n)
        for k in range(_PARAMETERS):  # small-loop(alpha, beta, loc, scale)
            if k != 2 and not held.given[k]:
                row[_row_word(k)] = held.start(k, row[_row_word(k)])
    else:
        row = _start(d, _Spread(_sums(a, n, maps, True, D64_ZERO, D64_ONE, 1), n), held)
    var order = List[Int]()
    var free = List[Int]()
    _split(d, held, row, order, free)
    held.stays = len(held.left) > 0  # (every program of the search leaves its best vertex: the last one's is the estimate)
    var leaves = _Leaves(held.left, order, free, row)
    if not _walked(d, a, n, row, free, SK_DIST_NLL, rows, leaves):
        raise Error(String(_LEFT_THE_DOMAIN))
    return _picked(row, order)


def searched_row(d: Int, a: FnIntPtr, n: Int, mut row: List[D64], free: List[Int], kind: Int) raises -> Bool:
    """`_walked` for another function's search (stats.fit: x_prep/stats_fit_bounds_entry.mojo), which reads its answer on the host."""
    return _walked(d, a, n, row, free, kind, 0, _Leaves())


def _walked(d: Int, a: FnIntPtr, n: Int, mut row: List[D64], free: List[Int], kind: Int, rows: Int, leaves: _Leaves) raises -> Bool:
    """scipy.optimize.fmin from the parameter row over its words `free`, on the penalized negative log likelihood (SK_DIST_NLL) or the
    penalized sum of the log spacings (SK_DIST_SPACING: lane w810, stats.fit); the row where it ends, False where no point had a
    finite value. `rows`, when not 0 (lane w805; the likelihood alone): the address of CensoredData's n rows, whose censored
    likelihood each program then sums in the place of the sample's (one compare a program, none in a block)."""
    var count = len(free)
    var places = sf_search_places(free)
    var wide = len(row)  # (six words with a fourth shape, else five)
    var state = sf_search_state(row, free, SEARCH_RISE)
    while not deq(state[0], dfrom_int(SFS_ENDED)):  # driver-loop: over the programs (each iteration evaluates a point: at most 19)
        if rows != 0:
            state = _censored_program(d, rows, n, state, count, places, wide, leaves)
            continue
        state = _search_program(d, a, n, state, count, places, wide, kind, leaves)
    if not dlt(state[SF_SEARCH_HEAD], D64_INF):
        return False
    for j in range(count):  # small-loop(over the free parameters)
        row[free[j]] = state[SF_SEARCH_HEAD + 1 + j]
    return True


# ---------------------------------------------------------------- the location by its equation (SciPy's own fits)


@always_inline
def _finite_word(v: D64) -> Bool:
    return deq(dsub(v, v), D64_ZERO)


@always_inline
def _next(v: D64, up: Bool) -> D64:
    """numpy.nextafter towards +inf (`up`) or -inf of a finite v; from 0 the smallest normal number."""
    if deq(v, D64_ZERO):
        return _LEAST if up else dneg(_LEAST)
    return v + 1 if up != dlt(v, D64_ZERO) else v - 1


struct _Edge(Movable):
    """The location's equation of one law over one sample (x_prep/stats_fit.mojo `sf_edge_value`): the smallest value, the
    centre of its logarithms, what is held, and the sums at a list of distances d of the location below the smallest value."""
    var law: Int
    var held: Int
    var n: Int
    var low: D64
    var centre: D64
    var shape: D64
    var log_scale: D64
    var points: List[D64]
    var sums: List[D64]

    def __init__(out self, law: Int, n: Int, low: D64, centre: D64, held: _Held):
        self.law = law
        self.held = (1 if held.given[0] else 0) + (2 if held.given[_SCALE] else 0)
        self.n = n
        self.low = low
        self.centre = centre
        self.shape = held.values[0] if held.given[0] else D64_ZERO
        self.log_scale = dlog(held.values[_SCALE]) if held.given[_SCALE] else D64_ZERO
        self.points = List[D64]()
        self.sums = List[D64]()

    def reach(mut self, first: D64, span: D64):
        """The points d: `first`, then doublings up to _EDGE_FAR times `span`, from at least 2^-60 of it (a location nearer
        the smallest value than that but `first` says nothing more)."""
        self.points.append(first)
        var d = dmax(dadd(first, first), ddiv(ddiv(span, _EDGE_FAR), dmul(_EDGE_FAR, _EDGE_FAR)))
        var far = dmul(_EDGE_FAR, span)
        while dlt(d, far):  # small-loop(at most 80 doublings)
            self.points.append(d)
            d = dadd(d, d)

    def measure(mut self, a: FnIntPtr) raises:
        """The sums at every point, in one program."""
        var count = len(self.points)
        var prog = EncProgram(xprep_r3("work"))
        var owners: List[Int] = [a[unsafe_offset=0]]
        var xo = enc_input(prog, self.n, 0)
        var nb = (self.n + SK_BLOCK - 1) // SK_BLOCK
        var placed: List[D64] = [self.low, D64_ONE, self.centre]
        var words = _words(prog, placed)
        var at = _words(prog, self.points)
        var v = prog.work(2 * self.n)
        var rec = prog.work(2 * SK_AD_REC * nb * count)
        prep_program_stage(prog.program, SF_MAP + SFM_SHIFT, nb, xo, self.n, v, words)
        prep_program_stage(prog.program, SF_EDGE, nb * count, v, self.n, nb, rec, at, words + 4)
        var folded = prog.alloc(2 * SF_ANSWER * count)
        prep_program_stage(prog.program, SF_FOLD, count, xo, self.n, nb, rec, -1, folded)
        var ran = fn_prog_run(fn_select_plan().route, prog, owners)
        self.sums = List[D64](capacity=4 * count)
        for c in range(count):  # small-loop(the points: at most 128)
            for k in range(4):  # small-loop(a point's sums)
                self.sums.append(_read_d(ran.address(), folded + 2 * (SF_ANSWER * c + k)))
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run

    def value(self, c: Int) -> D64:
        """The equation at point c."""
        return sf_edge_value(self.law, self.held, dfrom_int(self.n), self.sums[4 * c], self.sums[4 * c + 1],
                             self.sums[4 * c + 2], self.sums[4 * c + 3], self.points[c], self.centre, self.shape,
                             self.log_scale)

    def leaves(self, first: Int) -> Int:
        """The first point after `first` where the equation has not the sign it has there; -1 when there is none or a value
        is not finite."""
        var side = sf_side(self.value(first))
        if side == 2:
            return -1
        for c in range(first + 1, len(self.points)):  # small-loop(the points)
            var other = sf_side(self.value(c))
            if other == 2:
                return -1
            if other != side:
                return c
        return -1

    def root(mut self, a: FnIntPtr, near: Int, far: Int) raises:
        """The equation's root between points `near` and `far` appended to the points, with its sums: _EDGE_ROUNDS narrowings
        in one program."""
        var lo = self.points[near]
        var hi = self.points[far]
        var side = sf_side(self.value(near))
        var prog = EncProgram(xprep_r3("work"))
        var owners: List[Int] = [a[unsafe_offset=0]]
        var xo = enc_input(prog, self.n, 0)
        var nb = (self.n + SK_BLOCK - 1) // SK_BLOCK
        var placed: List[D64] = [self.low, D64_ONE]
        var words = _words(prog, placed)
        var given: List[D64] = [lo, hi, self.centre, self.shape, self.log_scale]
        var first = _words(prog, given)
        var apart = List[D64](capacity=SF_EDGE_POINTS)
        for c in range(SF_EDGE_POINTS):  # small-loop(the first points)
            apart.append(sf_edge_point(lo, hi, c))
        var begun = _words(prog, apart)
        var v = prog.work(2 * self.n)
        var state = prog.work(2 * SF_EDGE_STATE)
        var at = prog.work(2 * SF_EDGE_POINTS)
        var rec = prog.work(2 * SK_AD_REC * nb * SF_EDGE_POINTS)
        prep_program_stage(prog.program, SF_MAP + SFM_SHIFT, nb, xo, self.n, v, words)
        prep_program_stage(prog.program, SF_PUT, SF_EDGE_STATE, first, state)
        prep_program_stage(prog.program, SF_PUT, SF_EDGE_POINTS, begun, at)
        for k in range(_EDGE_ROUNDS):  # driver-loop: over the root's fixed rounds
            prep_program_stage(prog.program, SF_EDGE, nb * SF_EDGE_POINTS, v, self.n, nb, rec, at, state + 4)
            prep_program_stage(prog.program, SF_EDGE_STEP, 1, self.n, nb, rec, at, state, self.law, self.held,
                               1 if k == _EDGE_ROUNDS - 1 else 0, side)
        prep_program_stage(prog.program, SF_EDGE, nb, v, self.n, nb, rec, at, state + 4)
        var folded = prog.alloc(2 * SF_ANSWER)
        prep_program_stage(prog.program, SF_FOLD, 1, xo, self.n, nb, rec, -1, folded)
        var found = prog.alloc(2)
        prep_program_stage(prog.program, SF_PUT, 1, at, found)
        var ran = fn_prog_run(fn_select_plan().route, prog, owners)
        self.points.append(_read_d(ran.address(), found))
        for k in range(4):  # small-loop(the root's sums)
            self.sums.append(_read_d(ran.address(), folded + 2 * k))
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run


def _lognorm_edge(a: FnIntPtr, n: Int, held: _Held) raises -> List[D64]:
    """lognorm.fit with loc free, SciPy's method: the root of the likelihood's slope in loc (at the best shape and scale
    there) next to the smallest value, or the location one step below that value where the likelihood is larger there. Empty
    where SciPy takes the search: the slope has no such root, or the smallest value is not above 0 (its first step,
    numpy.spacing, is then no step down)."""
    var none = List[D64]()
    var maps: List[Int] = [SFM_SHIFT]
    var plainly = _sums(a, n, maps, True, D64_ZERO, D64_ONE)
    var low = plainly[8]
    if not dgt(low, D64_ZERO):
        return none^
    var edge = _Edge(SFE_LOGNORM, n, low, dsub(_Stat(plainly, 0, n, True).mean, low), held)
    edge.reach(dsub(_next(low, True), low), dmax(low, dsub(plainly[9], low)))
    edge.measure(a)
    var near = -1
    for c in range(len(edge.points)):  # small-loop(the points)
        if not dge(edge.value(c), _quotient(-1, 1000000)):
            near = c
            break
    if near < 0 or not _finite_word(edge.value(near)):
        return none^
    var far = edge.leaves(near)
    if far < 0:
        return none^
    edge.root(a, near, far)
    var best = len(edge.points) - 1
    if not dlt(_lognorm_cost(edge, best), _lognorm_cost(edge, 0)):
        best = 0
    var whole = dadd(edge.centre, edge.points[best])
    var mean = dadd(dlog(whole), ddiv(edge.sums[4 * best], dfrom_int(n)))
    var shape = held.values[0] if held.given[0] else dsqrt(_lognorm_square(edge, best))
    var scale = held.values[_SCALE] if held.given[_SCALE] else dexp(mean)
    if not dgt(shape, D64_ZERO) or not dgt(scale, D64_ZERO):
        return none^
    var three: List[D64] = [shape, dsub(low, edge.points[best]), scale]
    return three^


def _lognorm_square(edge: _Edge, c: Int) -> D64:
    """The square of the lognormal's shape at point c, held or the likeliest."""
    var over = dsub(edge.log_scale, dlog(dadd(edge.centre, edge.points[c])))
    return sf_edge_shape(SFE_LOGNORM, edge.held, dfrom_int(edge.n), edge.sums[4 * c], edge.sums[4 * c + 1], edge.shape, over)


def _lognorm_cost(edge: _Edge, c: Int) -> D64:
    """The negative log likelihood at point c, less n log(2 pi) / 2: the sum of log y, n log s and the sum of
    (log y - log scale)^2 / (2 s^2)."""
    var n = dfrom_int(edge.n)
    var log_whole = dlog(dadd(edge.centre, edge.points[c]))
    var s0 = edge.sums[4 * c]
    var mean = ddiv(s0, n)
    var off = dsub(mean, dsub(edge.log_scale, log_whole)) if edge.held & 2 != 0 else D64_ZERO
    var spread = dadd(dsub(ddiv(edge.sums[4 * c + 1], n), dmul(mean, mean)), dmul(off, off))
    var square = _lognorm_square(edge, c)
    var part = dadd(dmul(D64_HALF, dlog(square)), ddiv(spread, dmul(D64_TWO, square)))
    return dadd(dadd(dmul(n, log_whole), s0), dmul(n, part))


def _pareto_edge(a: FnIntPtr, n: Int, mut held: _Held) raises -> List[D64]:
    """pareto.fit with loc and scale free, SciPy's method: the support starts at the smallest value, and the scale is the root
    of the difference of the two slopes in a bracket that grows by doublings on both sides of the caller's `scale` (1 when
    none is given). Empty where it has no root: the search answers."""
    var none = List[D64]()
    var maps: List[Int] = [SFM_SHIFT]
    var plainly = _sums(a, n, maps, True, D64_ZERO, D64_ONE)
    var low = plainly[8]
    var span = dsub(plainly[9], low)
    var begun = held.start(_SCALE, D64_ONE)
    if not dgt(span, D64_ZERO) or not dgt(begun, D64_ZERO) or deq(begun, D64_INF):
        return none^
    var far = dmul(_EDGE_FAR, span)
    var edge = _Edge(SFE_PARETO, n, low, D64_ZERO, held)
    var under = begun
    var over = begun
    for _ in range(_EDGE_DOUBLINGS):  # small-loop(the brackets)
        under = dmul(D64_HALF, under)
        over = dadd(over, over)
        edge.points.append(under if dlt(under, far) else dmul(D64_HALF, far))
        edge.points.append(over if dlt(over, far) else far)
    edge.measure(a)
    for c in range(_EDGE_DOUBLINGS):  # small-loop(the brackets)
        var one = sf_side(edge.value(2 * c))
        var other = sf_side(edge.value(2 * c + 1))
        if one == 2 or other == 2:
            return none^
        if one != other:
            edge.root(a, 2 * c, 2 * c + 1)
            var best = len(edge.points) - 1
            var scale = edge.points[best]
            var loc = dsub(low, scale)
            if not dlt(dadd(scale, loc), low):
                scale = _next(dsub(low, loc), False)  # (SciPy's: the smallest value stays inside)
            var shape = sf_edge_shape(SFE_PARETO, edge.held, dfrom_int(n), edge.sums[4 * best], edge.sums[4 * best + 1],
                                      edge.shape, D64_ZERO)
            var three: List[D64] = [shape, loc, scale]
            return three^
    return none^


def _powerlaw_edge(a: FnIntPtr, n: Int, held: _Held) raises -> List[D64]:
    """powerlaw.fit with loc free, SciPy's method. For a shape up to 1 the likelihood is largest with loc one step below the
    smallest value; for a larger one at the root of the difference of its slopes in loc and scale, the support's end at the
    largest value; the likelier of the two where the shape is free. With the scale held the two ends of what loc may be are
    compared. Empty where SciPy takes the search."""
    var none = List[D64]()
    var maps: List[Int] = [SFM_SHIFT]
    var plainly = _sums(a, n, maps, True, D64_ZERO, D64_ONE)
    var low = plainly[8]
    var high = plainly[9]
    var span = dsub(high, low)
    if not dgt(span, D64_ZERO):
        return none^
    var nn = dfrom_int(n)
    var edge = _Edge(SFE_POWER, n, low, span, held)
    var step = _next(low, False)
    if held.given[_SCALE]:
        var scale = held.values[_SCALE]
        if not dgt(scale, span):
            raise Error("ValueError: `fscale` must be greater than the range of data.")
        var other = _next(dsub(high, scale), True)
        edge.points.append(dsub(low, step))
        edge.points.append(dsub(low, other))
        edge.measure(a)
        var shapes = List[D64]()
        var costs = List[D64]()
        for c in range(2):  # small-loop(the two ends)
            # the sum of log((x - loc) / scale)
            var logs = dadd(edge.sums[4 * c], dmul(nn, dlog(ddiv(dadd(span, edge.points[c]), scale))))
            shapes.append(edge.shape if held.given[0] else dneg(ddiv(nn, logs)))
            costs.append(_power_cost(nn, shapes[c], dlog(scale), logs))
        var c = 0 if dlt(costs[0], costs[1]) else 1
        var three: List[D64] = [shapes[c], step if c == 0 else other, scale]
        return three^
    edge.reach(dsub(low, step), span)
    edge.measure(a)
    # the support one step wider than the sample, the shape up to 1
    var wide = _next(dsub(high, step), True)
    var small = sf_edge_shape(SFE_POWER, edge.held, nn, edge.sums[0], edge.sums[1], edge.shape, D64_ZERO)
    var near_end: List[D64] = [small, step, wide]
    if held.given[0] and dle(small, D64_ONE):
        return near_end^
    var near = -1
    for c in range(len(edge.points)):  # small-loop(the points)
        if dge(sf_edge_shape(SFE_POWER, edge.held, nn, edge.sums[4 * c], edge.sums[4 * c + 1], edge.shape, D64_ZERO), D64_ONE):
            near = c
            break
    var far = edge.leaves(near) if near >= 0 else -1
    if far < 0:
        return none^
    edge.root(a, near, far)
    var best = len(edge.points) - 1
    var large = sf_edge_shape(SFE_POWER, edge.held, nn, edge.sums[4 * best], edge.sums[4 * best + 1], edge.shape, D64_ZERO)
    var loc = _next(dsub(low, edge.points[best]), False)
    var solved: List[D64] = [large, loc, _next(dsub(high, loc), True)]
    if held.given[0]:
        return solved^
    var first = _power_cost(nn, small, dlog(dadd(span, edge.points[0])), edge.sums[0])
    var second = _power_cost(nn, large, dlog(dadd(span, edge.points[best])), edge.sums[4 * best])
    if dle(first, second) and dle(small, D64_ONE):
        return near_end^
    if dgt(first, second) and dgt(large, D64_ONE):
        return solved^
    return none^


@always_inline
def _power_cost(n: D64, shape: D64, log_scale: D64, logs: D64) -> D64:
    """The power law's negative log likelihood: n log(scale) - n log(shape) - (shape - 1) `logs`, the sum of log z."""
    return dsub(dmul(n, dsub(log_scale, dlog(shape))), dmul(dsub(shape, D64_ONE), logs))


# ---------------------------------------------------------------- the method of moments


def _is_plain(r: Int) -> Bool:
    """Row r of core/contin_d64.mojo has no shape parameter and has moments."""
    return (r == CONT_EXPON or r == CONT_UNIFORM or r == CONT_HALFNORM or r == CONT_LAPLACE or r == CONT_LOGISTIC
            or r == CONT_GUMBEL_R or r == CONT_GUMBEL_L or r == CONT_RAYLEIGH or r == CONT_MAXWELL)


def _unit_moments(d: Int) -> List[D64]:
    """The mean and variance of a law with no shape parameter at loc 0 and scale 1."""
    var r = d - ST_MORE
    var both: List[D64] = [D64_ZERO, D64_ONE]
    comptime for k in range(CONT_COUNT):
        comptime if _is_plain(k):
            if r == k:
                both[0] = cont_stat[k, CONT_MEAN](D64_ZERO, D64_ZERO, D64_ZERO)
                both[1] = cont_stat[k, CONT_VAR](D64_ZERO, D64_ZERO, D64_ZERO)
    return both^


def _law_moments(d: Int, row: List[D64], count: Int) -> List[D64]:
    """The first `count` raw moments of the law of a parameter row; none for parameters outside its domain."""
    var got = List[D64](capacity=count)
    if not dgt(row[3], D64_ZERO):
        return got^
    comptime for k in range(ST_CONTINUOUS):
        if d == k and _dist_ok[k](row[0], row[1]):
            for i in range(1, count + 1):  # small-loop(at most six moments)
                got.append(_raw_moment[k](dfrom_int(i), row[0], row[1], row[2], row[3]))
    comptime for k in range(LAW_INTEGRAL_FIRST):
        if d == ST_MORE + k and _dist_ok[ST_MORE + k](row[0], row[1], row[4]):
            for i in range(1, count + 1):  # small-loop(at most six moments)
                got.append(law_raw_moment[k](dfrom_int(i), row[0], row[1], row[4], row[2], row[3]))
    comptime for k in range(ST_LAWS_LAST, ST_DISC_LAST):  # (lane w810: the laws whose tails are an integral)
        if d == k:  # (the fourth shape is read only from the row of a law that has one)
            var s4 = row[_FOURTH] if dist_fourth(k) else D64_ZERO
            if _dist_ok[k](row[0], row[1], row[4], s4):
                for i in range(1, count + 1):  # small-loop(at most six moments)
                    got.append(law_raw_moment[law_row(k)](dfrom_int(i), row[0], row[1], row[4], row[2], row[3], s4))
    return got^


def _moment_error(d: Int, row: List[D64], data: List[D64]) raises -> D64:
    """SciPy's `_moment_error`: the sum of ((m - m') / max(|m|, 1e-8))^2 over the data's raw moments m and the law's m'; +inf
    outside the law's parameters."""
    var law = _law_moments(d, row, len(data))
    if len(law) == 0:
        return D64_INF
    var total = D64_ZERO
    for i in range(len(data)):  # small-loop(at most six moments)
        if disnan(law[i]):
            raise Error("ValueError: Method of moments encountered a non-finite distribution moment and cannot continue. "
                        + "Consider trying method='MLE'.")
        var apart = ddiv(dsub(data[i], law[i]), dmax(dabs(data[i]), _quotient(1, 100000000)))
        total = dadd(total, dmul(apart, apart))
    return D64_INF if disnan(total) else total


def _settled(mut simplex: List[List[D64]], at: Int):
    """Vertex `at` (its value first) moved up among the sorted ones before it, past every larger value."""
    var k = at
    while k > 0 and dgt(simplex[k - 1][0], simplex[k][0]):  # small-loop(at most 5 vertices)
        for j in range(len(simplex[k])):  # small-loop(a vertex's words: at most 6)
            var above = simplex[k - 1][j]
            var below = simplex[k][j]
            simplex[k - 1][j] = below
            simplex[k][j] = above
        k -= 1


def _root_of_mean(d: Int, mut row: List[D64], word: Int, mean: D64):
    """loc (row word 2) or scale (3), the one free parameter, put where the law's mean, loc + scale times the unit law's, is the
    data's; the row stays as it is where the law has no finite mean, or one of 0, or the scale would not be above 0."""
    var unit = row.copy()
    unit[2] = D64_ZERO
    if word == 3:
        unit[3] = D64_ONE
    var own = _law_moments(d, unit, 1)
    if len(own) == 0 or not dlt(dabs(own[0]), D64_INF):
        return
    if word == 2:
        row[2] = dsub(mean, own[0])
        return
    var scale = ddiv(dsub(mean, row[2]), own[0])
    if dgt(dabs(own[0]), _quotient(1, 100000000)) and dgt(scale, D64_ZERO):
        row[3] = scale


def _moment_search(d: Int, a: FnIntPtr, n: Int, mut held: _Held) raises -> List[D64]:
    """SciPy's method of moments where no formula solves it: scipy.optimize.fmin on `_moment_error` over as many raw moments as
    there are free parameters, from `_start`, or from the solution itself where loc or scale alone is free. The data are summed
    once; the search is over scalars, its arithmetic and decisions optimize/nelder_mead_cells.mojo's."""
    var maps: List[Int] = [SFM_SHIFT]
    if d == ST_LEVY_STABLE:  # (its search starts from percentiles, not from the mean and the variance)
        raise Error("ValueError: Method of moments encountered a non-finite distribution moment and cannot continue. "
                    + "Consider trying method='MLE'.")
    var row = _start(d, _Spread(_sums(a, n, maps, True, D64_ZERO, D64_ONE, 1), n), held)
    var order = List[Int]()
    var free = List[Int]()
    _split(d, held, row, order, free)
    var count = len(free)
    var powers = _sums(a, n, maps, False, D64_ZERO, D64_ONE, 2)
    var raw: List[D64] = [powers[0], powers[1], powers[3], powers[4], powers[2]]
    if count > len(raw):
        # (lane w816) the two laws of four shape parameters with nothing held: the sixth moment, one more pass over the data
        raw.append(_sums(a, n, maps, False, D64_ZERO, D64_ONE, 3)[2])
    var data = List[D64]()
    for i in range(count):  # small-loop(at most six moments)
        data.append(ddiv(raw[i], dfrom_int(n)))
    if count == 1 and (free[0] == 2 or free[0] == 3):
        # (run r36: from erlang's start on data without skewness, a shape of 4e8 and a scale of 5e-5, fmin's first two points
        # agree within its 1e-4, and the start was the answer)
        _root_of_mean(d, row, free[0], data[0])
    var simplex = List[List[D64]]()  # a vertex: its value, then its coordinates
    for k in range(count + 1):  # small-loop(at most seven vertices)
        var vertex = List[D64](length=count + 1, fill=D64_ZERO)
        for j in range(count):  # small-loop(at most five parameters)
            vertex[1 + j] = sf_stepped(row[free[j]], SEARCH_RISE) if k == j + 1 else row[free[j]]
        simplex.append(vertex^)
    for k in range(count + 1):  # small-loop(at most seven vertices)
        var error = _vertex_error(d, simplex[k], free, row, data)
        simplex[k][0] = error
    for k in range(1, count + 1):  # small-loop(at most seven vertices)
        _settled(simplex, k)
    var tried = count + 1
    var share = ddiv(D64_ONE, dfrom_int(count))
    var factors: List[D64] = [_quotient(3, 1), D64_TWO, _quotient(3, 2), D64_HALF, D64_HALF, dneg(D64_HALF)]
    var near = _quotient(1, 10000)  # (fmin's xtol and ftol)
    var centre = List[D64](length=count + 1, fill=D64_ZERO)
    while tried < _SEARCH_LIMIT * count:  # small-loop(fmin's iterations over scalars: at most 1000 evaluations)
        var close = True
        for k in range(1, count + 1):  # small-loop(at most seven vertices)
            for j in range(count + 1):  # small-loop(a vertex's words)
                close = close and dle(dabs(dsub(simplex[k][j], simplex[0][j])), near)
        if close:
            break
        for j in range(1, count + 1):  # small-loop(at most five parameters)
            centre[j] = D64_ZERO
            for k in range(count):  # small-loop(over the vertices but the worst)
                centre[j] = dadd(centre[j], simplex[k][j])
            centre[j] = dmul(centre[j], share)
        var largest = simplex[count][0]
        var taken = _trial(simplex[count], centre, D64_TWO, D64_ONE)
        var reflected = _vertex_error(d, taken, free, row, data)
        taken[0] = reflected
        tried += 1
        var asked = nm_asks[DType.uint64](reflected, simplex[0][0], simplex[count - 1][0], largest)
        var shrinks = False
        if asked != NM_REFLECT:
            var at = 0 if asked == NM_EXPAND else (2 if asked == NM_OUTSIDE else 4)
            var second = _trial(simplex[count], centre, factors[at], factors[at + 1])
            var other = _vertex_error(d, second, free, row, data)
            second[0] = other
            tried += 1
            if nm_takes[DType.uint64](asked, other, reflected, largest):
                taken = second^
            else:
                shrinks = asked != NM_EXPAND
        if not shrinks:
            simplex[count] = taken^
            _settled(simplex, count)
            continue
        for k in range(1, count + 1):  # small-loop(over the vertices but the best)
            for j in range(1, count + 1):  # small-loop(at most five parameters)
                var nearer = nm_shrunk[DType.uint64](simplex[0][j], simplex[k][j], D64_HALF)
                simplex[k][j] = nearer
            var error = _vertex_error(d, simplex[k], free, row, data)
            simplex[k][0] = error
        tried += count
        for k in range(1, count + 1):  # small-loop(at most seven vertices)
            _settled(simplex, k)
    for j in range(count):  # small-loop(at most five parameters)
        row[free[j]] = simplex[0][1 + j]
    if len(_law_moments(d, row, 1)) == 0:
        raise Error(String(_LEFT_THE_DOMAIN))
    if not dlt(simplex[0][0], D64_INF):
        raise Error("FitError: Optimization failed: either a data moment or fitted distribution moment is non-finite.")
    return _picked(row, order)


def _trial(last: List[D64], centre: List[D64], a: D64, c: D64) -> List[D64]:
    """The vertex a centre - c last, its value not yet known."""
    var vertex = List[D64](length=len(last), fill=D64_ZERO)
    for j in range(1, len(last)):  # small-loop(at most five parameters)
        vertex[j] = nm_point[DType.uint64](a, centre[j], c, last[j])
    return vertex^


def _vertex_error(d: Int, vertex: List[D64], free: List[Int], mut row: List[D64], data: List[D64]) raises -> D64:
    """`_moment_error` at a vertex's parameters, written over the row's free words; the held ones are the row's."""
    for j in range(len(free)):  # small-loop(at most five parameters)
        row[free[j]] = vertex[1 + j]
    return _moment_error(d, row, data)


def _gamma_moments(m: _Spread, held: _Held) -> List[D64]:
    """gamma.fit's own formulas (SciPy's): the shape a, loc and scale from the mean, the variance and, with nothing held, the
    third central moment."""
    var has_a = held.given[0]
    var has_loc = held.given[_LOC]
    var has_scale = held.given[_SCALE]
    var a = held.values[0]
    var loc = held.values[_LOC]
    var scale = held.values[_SCALE]
    if not has_scale:
        if has_loc:
            scale = ddiv(dsub(m.mean, loc), a) if has_a else ddiv(m.square, dsub(m.mean, loc))
        elif has_a:
            scale = dsqrt(ddiv(m.square, a))
        else:
            scale = dmul(D64_HALF, dmul(m.skew, dsqrt(m.square)))  # the third central moment over twice the variance
    if not has_a:
        a = ddiv(dsub(m.mean, loc), scale) if has_loc else ddiv(m.square, dmul(scale, scale))
    if not has_loc:
        loc = dsub(m.mean, dmul(a, scale))
    var three: List[D64] = [a, loc, scale]
    return three^


def _by_moments(d: Int, a: FnIntPtr, n: Int, mut held: _Held) raises -> List[D64]:
    """The method of moments: as many raw moments of the data as parameters are free (SciPy's rule), by the law's own
    formulas where SciPy has them (gamma, weibull_min, skewnorm), in closed form where they solve the moments, else by
    SciPy's search."""
    var r = d - ST_MORE
    if d == ST_GAMMA or r == CONT_WEIBULL_MIN or r == CONT_SKEWNORM:
        var maps: List[Int] = [SFM_SHIFT]
        var seen = _Spread(_sums(a, n, maps, True, D64_ZERO, D64_ONE, 1), n)
        if d == ST_GAMMA:
            return _gamma_moments(seen, held)
        var row = _start(d, seen, held, True)
        var order = List[Int]()
        var free = List[Int]()
        _split(d, held, row, order, free)
        return _picked(row, order)
    var solved = _closed_moments(d, a, n, held)
    if len(solved) > 0:
        return solved^
    return _moment_search(d, a, n, held)


def _closed_moments(d: Int, a: FnIntPtr, n: Int, held: _Held) raises -> List[D64]:
    """The parameters whose first raw moments, as many as are free, are the data's, where a formula gives them; empty where
    none does or no parameters of the law have these moments."""
    var r = d - ST_MORE
    var h0 = held.given[0]
    var f0 = held.values[0]
    var has_loc = held.given[_LOC]
    var loc = held.values[_LOC] if has_loc else D64_ZERO
    var has_scale = held.given[_SCALE]
    var scale = held.values[_SCALE] if has_scale else D64_ONE
    var plain = d == ST_NORM or _is_plain(r)
    if not (plain or (has_loc and (d == ST_CHI2 or (d == ST_BETA and has_scale) or r == CONT_LOGNORM or r == CONT_INVGAMMA
                                   or r == CONT_INVGAUSS or r == CONT_PARETO or r == CONT_POWERLAW))):
        return List[D64]()
    var maps: List[Int] = [SFM_SHIFT]
    var y = _Stat(_sums(a, n, maps, True, loc, D64_ONE), 0, n, True)  # of x - loc
    var m = y.mean
    if plain:
        var unit = _unit_moments(d)
        if has_loc:
            if deq(unit[0], D64_ZERO) or not dgt(ddiv(m, unit[0]), D64_ZERO):
                return List[D64]()
            scale = ddiv(m, unit[0])
        else:
            if not has_scale:
                if not dgt(y.square, D64_ZERO):
                    return List[D64]()
                scale = dsqrt(ddiv(y.square, unit[1]))
            loc = dsub(m, dmul(scale, unit[0]))
        var both: List[D64] = [loc, scale]
        return both^
    var free = not h0 and not has_scale
    if not dgt(m, D64_ZERO) or (free and not dgt(y.square, D64_ZERO)):
        return List[D64]()
    var shape = f0
    if d == ST_BETA:
        var h1 = held.given[1]
        var f1 = held.values[1]
        var z = ddiv(m, scale)
        var rest = dsub(D64_ONE, z)
        if not dgt(rest, D64_ZERO):
            return List[D64]()
        var b = f1
        if h0:
            b = ddiv(dmul(f0, rest), z)
        elif h1:
            shape = ddiv(dmul(f1, z), rest)
        else:
            var square = ddiv(ddiv(y.square, scale), scale)
            var grow = dsub(ddiv(dmul(z, rest), square), D64_ONE) if dgt(square, D64_ZERO) else D64_ZERO
            if not dgt(grow, D64_ZERO):
                return List[D64]()
            shape = dmul(z, grow)
            b = dmul(rest, grow)
        var four: List[D64] = [shape, b, loc, scale]
        return four^
    # the squared coefficient of variation, and the ratio q / (q - 1) of q = 1 + it
    var cv = ddiv(ddiv(y.square, m), m)
    var turn = dadd(D64_ONE, ddiv(D64_ONE, cv)) if free else D64_ONE
    var bad = False
    if d == ST_CHI2:
        # mean df scale, variance 2 df scale^2
        shape = shape if h0 else (ddiv(m, scale) if has_scale else ddiv(D64_TWO, cv))
        scale = scale if has_scale else ddiv(m, shape)
    elif r == CONT_LOGNORM:
        # mean scale e^(s^2 / 2), variance mean^2 (e^(s^2) - 1)
        if not h0:
            var square = sd_log1p(cv) if free else dmul(D64_TWO, dlog(ddiv(m, scale)))
            bad = not dgt(square, D64_ZERO)
            shape = dsqrt(square)
        if not has_scale:
            scale = dmul(m, dexp(dneg(dmul(D64_HALF, dmul(shape, shape)))))
    elif r == CONT_INVGAUSS:
        # mean mu scale, variance mu^3 scale^2: mu is the squared coefficient of variation
        if not h0:
            shape = cv if free else ddiv(m, scale)
        if not has_scale:
            scale = ddiv(m, shape)
    elif r == CONT_INVGAMMA:
        # mean scale / (a - 1), variance mean^2 / (a - 2)
        if not h0:
            shape = dadd(D64_TWO, ddiv(D64_ONE, cv)) if free else dadd(D64_ONE, ddiv(scale, m))
        bad = not dgt(shape, D64_ONE)
        if not has_scale:
            scale = dmul(m, dsub(shape, D64_ONE))
    elif r == CONT_PARETO:
        # mean b scale / (b - 1), E y^2 = b scale^2 / (b - 2): (b - 1)^2 = q / (q - 1)
        if not h0:
            bad = not free and not dgt(m, scale)
            shape = dadd(D64_ONE, dsqrt(turn)) if free else ddiv(m, dsub(m, scale))
        bad = bad or not dgt(shape, D64_ONE)
        if not has_scale:
            scale = ddiv(dmul(m, dsub(shape, D64_ONE)), shape)
    else:
        # powerlaw: mean a scale / (a + 1), E y^2 = a scale^2 / (a + 2): (a + 1)^2 = q / (q - 1); a = 1 / (cv + sqrt(cv^2 + cv))
        if not h0:
            bad = not free and not dlt(m, scale)
            shape = (ddiv(D64_ONE, dadd(cv, dsqrt(dadd(dmul(cv, cv), cv)))) if free else ddiv(m, dsub(scale, m)))
        if not has_scale:
            scale = ddiv(dmul(m, dadd(shape, D64_ONE)), shape)
    if bad:
        return List[D64]()
    var three: List[D64] = [shape, loc, scale]
    return three^


# ---------------------------------------------------------------- the entries


def _law_shapes(r: Int) -> String:
    """The shape parameters' names of a row of core/contin_laws.mojo that has some, SciPy's, in its order."""
    if r == LAW_BETAPRIME or r == LAW_JF_SKEW_T or r == LAW_LOGUNIFORM:
        return "a b"
    if r == LAW_BURR or r == LAW_BURR12 or r == LAW_TRAPEZOID:
        return "c d"
    if r == LAW_ALPHA or r == LAW_DGAMMA or r == LAW_ERLANG or r == LAW_KAPPA3 or r == LAW_SKEWCAUCHY:
        return "a"
    if r == LAW_GENNORM or r == LAW_HALFGENNORM:
        return "beta"
    if r == LAW_RICE or r == LAW_TRUNCEXPON:
        return "b"
    if r == LAW_LAPLACE_ASYMMETRIC or r == LAW_VONMISES_LINE:
        return "kappa"
    if r == LAW_ARGUS:
        return "chi"
    if r == LAW_CRYSTALBALL:
        return "beta m"
    if r == LAW_EXPONNORM:
        return "K"
    if r == LAW_GENEXPON:
        return "a b c"
    if r == LAW_GENGAMMA:
        return "a c"
    if r == LAW_KAPPA4:
        return "h k"
    if r == LAW_MIELKE:
        return "k s"
    if r == LAW_NAKAGAMI:
        return "nu"
    if r == LAW_PEARSON3:
        return "skew"
    if r == LAW_POWERLOGNORM:
        return "c s"
    if r == LAW_RECIPINVGAUSS:
        return "mu"
    if r == LAW_REL_BREITWIGNER:
        return "rho"
    if r == LAW_TRUNCPARETO:
        return "b c"
    if r == LAW_TRUNCWEIBULL_MIN:
        return "c a b"
    if r == LAW_TUKEYLAMBDA:
        return "lam"
    if r == LAW_IRWINHALL or r == LAW_KSONE or r == LAW_KSTWO:
        return "n"
    if r == LAW_NORMINVGAUSS:
        return "a b"
    if r == LAW_GENINVGAUSS:
        return "p b"
    if r == LAW_GENHYPERBOLIC:
        return "p a b"
    if r == LAW_GAUSSHYPER:
        return "a b c z"
    if r == LAW_DPARETO_LOGNORM:
        return "u s a b"
    if r == LAW_STUDENTIZED_RANGE:
        return "k df"
    if r == LAW_LEVY_STABLE:
        return "alpha beta"
    return "c"


def _shape_names(d: Int) -> List[String]:
    """The shape parameters' names of a fitted distribution, SciPy's."""
    var r = d - ST_MORE
    var names = List[String]()
    if r >= CONT_COUNT:
        if cont_shape_count(d) == 0:
            return names^
        var words = String(_law_shapes(law_row(d)))
        for part in words.split(" "):  # small-loop(at most four names)
            names.append(String(part))
        return names^
    if d == ST_BETA or r == CONT_JOHNSONSB or r == CONT_JOHNSONSU or r == CONT_TRUNCNORM:
        names.append(String("a"))
        names.append(String("b"))
    elif r == CONT_EXPONWEIB:
        names.append(String("a"))
        names.append(String("c"))
    elif d == ST_F or r == CONT_NCF:
        names.append(String("dfn"))
        names.append(String("dfd"))
        if r == CONT_NCF:
            names.append(String("nc"))
    elif r == CONT_NCT or r == CONT_NCX2:
        names.append(String("df"))
        names.append(String("nc"))
    elif d == ST_T or d == ST_CHI2 or r == CONT_CHI:
        names.append(String("df"))
    elif d == ST_GAMMA or r == CONT_INVGAMMA or r == CONT_POWERLAW or r == CONT_SKEWNORM:
        names.append(String("a"))
    elif r == CONT_LOGNORM:
        names.append(String("s"))
    elif r == CONT_PARETO or r == CONT_EXPONPOW:
        names.append(String("b"))
    elif r == CONT_INVGAUSS:
        names.append(String("mu"))
    elif r == CONT_VONMISES:
        names.append(String("kappa"))
    elif not (d == ST_NORM or _is_plain(r) or r == CONT_CAUCHY or r == CONT_HALFCAUCHY):
        names.append(String("c"))
    return names^


def _own_check(d: Int) -> Bool:
    """The laws whose maximum-likelihood fit SciPy overrides with its shared input check (`_check_fit_input_parameters`)."""
    var r = d - ST_MORE
    return (r == CONT_GUMBEL_R or r == CONT_GUMBEL_L or r == CONT_HALFCAUCHY or r == CONT_HALFNORM or r == CONT_LAPLACE
            or r == CONT_LOGISTIC or r == CONT_LOGLAPLACE or r == CONT_LOGNORM or r == CONT_PARETO or r == CONT_POWERLAW
            or r == CONT_RAYLEIGH or r == CONT_SKEWNORM or r == CONT_WEIBULL_MIN or r == CONT_INVGAUSS or r == CONT_VONMISES
            or r == LAW_HALFLOGISTIC or r == LAW_REL_BREITWIGNER)


def _held_domain(d: Int, k: Int) -> Int:
    """What a held shape k may be: 0 above 0, 1 from 0 up, 2 any number (each finite); 3 above 0, infinity too."""
    if d >= ST_LAWS_LAST:
        var row = law_row(d)
        if row == LAW_STUDENTIZED_RANGE and k == 1:
            return 3
        if ((k == 0 and (row == LAW_GENINVGAUSS or row == LAW_GENHYPERBOLIC or row == LAW_DPARETO_LOGNORM))
                or (k == 1 and (row == LAW_NORMINVGAUSS or row == LAW_LEVY_STABLE)) or (k == 2 and row == LAW_GENHYPERBOLIC)
                or (k >= 2 and row == LAW_GAUSSHYPER)):
            return 2
        return 0
    var r = d - ST_MORE
    if (r == LAW_PEARSON3 or r == LAW_TUKEYLAMBDA or r == LAW_KAPPA4 or r == LAW_SKEWCAUCHY
            or (r == LAW_GENGAMMA and k == 1) or (r == LAW_TRUNCPARETO and k == 0)):
        return 2
    if (r == LAW_FOLDCAUCHY or r == LAW_FOLDNORM or r == LAW_RICE or r == LAW_VONMISES_LINE or r == LAW_TRAPEZOID
            or (r == LAW_TRUNCWEIBULL_MIN and k == 1)):
        return 1
    if (r == CONT_VONMISES or r == CONT_TRIANG) or (r == CONT_NCX2 and k == 1) or (r == CONT_NCF and k == 2):
        return 1
    if (r == CONT_TRUNCNORM or (r == CONT_NCT and k == 1)
            or (k == 0 and (r == CONT_JOHNSONSB or r == CONT_JOHNSONSU or r == CONT_GENEXTREME or r == CONT_GENPARETO
                            or r == CONT_SKEWNORM))):
        return 2
    return 0


@always_inline
def _finite(v: Float64) -> Bool:
    return v - v == 0.0


def _held_checked(d: Int, shapes: Int, held: _Held, where: String, shape: String, other: String) raises:
    """Refuses a held parameter outside its domain: a shape by `shape` and its place, loc and scale behind `other` (fit's f0,
    floc and fscale; goodness_of_fit's known ones)."""
    for k in range(shapes):  # small-loop(the held shapes)
        var domain = _held_domain(d, k)
        var at = k if k < _LOC else _FOURTH
        var v = dv(held.values[at])
        if held.given[at] and not ((domain == 3 and v > 0.0) or (_finite(v) and (
                domain == 2 or v > 0.0 or (domain == 1 and v == 0.0)))):
            raise Error("ValueError: " + where + ": " + shape + String(k) + " must be "
                        + (String("finite") if domain == 2 else (
                            String("non-negative and finite") if domain == 1 else (
                                String("positive") if domain == 3 else String("positive and finite")))))
    var scale = dv(held.values[_SCALE])  # (fscale, or the 1 loguniform's fit holds it at)
    if held.given[_SCALE] and not (scale > 0.0 and _finite(scale)):
        raise Error("ValueError: " + where + ": " + other + "scale must be positive and finite")
    if held.given[_LOC] and not _finite(dv(held.values[_LOC])):
        raise Error("ValueError: " + where + ": " + other + "loc must be finite")


def law_fit_row(d: Int, data: Int, n: Int, asked: Int, row: Int) raises:
    """THE FIT OF DISTRIBUTION d FOR ANOTHER FUNCTION (goodness_of_fit: x_prep/stats_goodness_entry.mojo, through
    x_prep/seam_law_fit.mojo): `<d>.fit`'s own maximum-likelihood estimate over the n float32 values at `data`, so no second table
    of the laws' estimates. `row`: six float64 words in a parameter row's order (the two shapes, loc, scale, the third shape,
    the fourth): on entry what is held, on return the whole row. `asked`: one int, on entry a bit a held word of the row, on
    return a bit a word that was fitted (loguniform's scale and von Mises' are held at 1, as their fits hold them). Once per call."""
    var word = fn_ints(asked)
    var known = word[unsafe_offset=0]
    var at = FnF64Ptr(unsafe_from_address=row)
    var shapes = cont_shape_count(d)
    var ints = List[Int](length=SF_FN_INTS, fill=0)
    var floats = List[Float64](length=SF_FN_FLOATS, fill=0.0)
    var places = List[Int]()  # (the parameters of the law in SciPy's order: the shapes, loc, scale)
    for i in range(_PARAMETERS + 1):  # small-loop(f0, f1, f2, f3, floc, fscale)
        if i <= _LOC and i >= shapes:
            continue
        places.append(i if i < _LOC else (_FOURTH if i == _LOC else i - 1))
    for i in range(len(places)):  # small-loop(over the parameters)
        var k = places[i]
        if (known >> _row_word(k)) & 1 == 0:
            continue
        ints[_Q_FOURTH if k == _FOURTH else _Q_GIVEN + k] = 1
        floats[2 * _PARAMETERS if k == _FOURTH else k] = at[unsafe_offset=_row_word(k)]
    var held = _Held(fn_ints(Int(ints.unsafe_ptr())), FnF64Ptr(unsafe_from_address=Int(floats.unsafe_ptr())))
    if (d - ST_MORE == LAW_LOGUNIFORM or d - ST_MORE == CONT_VONMISES) and not held.given[_SCALE]:
        held.given[_SCALE] = True  # (`_fit`'s rule, and `_likeliest`'s for angles in radians)
        held.values[_SCALE] = D64_ONE
        at[unsafe_offset=_row_word(_SCALE)] = 1.0
    var where = String("goodness_of_fit")
    _held_checked(d, shapes, held, where, "known_shapes ", "known_")
    var fitted = 0
    for i in range(len(places)):  # small-loop(over the parameters)
        if not held.given[places[i]]:
            fitted |= 1 << _row_word(places[i])
    word[unsafe_offset=0] = fitted
    if fitted == 0:
        _ = len(ints)  # (`held` read them through their addresses: named past its last use)
        _ = len(floats)
        return
    var address: List[Int] = [data]
    var answer = _likeliest(d, fn_ints(Int(address.unsafe_ptr())), n, held, _dist_name(d), where)
    _ = len(address)
    _ = len(ints)  # (`held` read them through their addresses: named past its last use)
    _ = len(floats)
    for i in range(len(places)):  # small-loop(over the parameters)
        at[unsafe_offset=_row_word(places[i])] = dv(answer[i])


def _censored_fit(d: Int, a: FnIntPtr, q: FnIntPtr, values: Int, mut held: _Held, name: String, where: String) raises -> List[D64]:
    """(lane w805) The estimate over scipy.stats.CensoredData, the data being its rows (low, high): SciPy's search on the
    censored likelihood for every law, from the start of the values that stand for the rows; the law's own estimate where no
    row is censored."""
    if q[unsafe_offset=_Q_METHOD] == 1:
        raise Error("ValueError: For censored data, the method must be \"MLE\".")
    if q[unsafe_offset=0] != 2 or q[unsafe_offset=2] != 2:
        raise Error("ValueError: " + where + ": censored data are rows of two values, low and high (CensoredData's interval)")
    var n = values // 2
    var rows = a[unsafe_offset=0]
    # the values that stand for the rows: host words, or, of rows that lie on the device, a slot of the run's own there
    var there = is_lent_word(rows)
    var rooms = LentAnswers(there)
    var slots = LentSlots()
    var slot = slots.slot(rooms.room(n), n) if there else -1
    var sample = List[Float32](length=1 if there else n, fill=0.0)
    var censored = _placed(d, rows, n, sample, slot)
    a[unsafe_offset=0] = fold_x_word(slot) if there else Int(sample.unsafe_ptr())
    var answer: List[D64]
    if censored == 0:
        answer = _likeliest(d, a, n, held, name, where)
    else:
        answer = _search(d, a, n, held, rows)
    a[unsafe_offset=0] = rows
    slots.keep()  # (the slot, then the room it views: both past the last run)
    _ = len(rooms.rooms)
    _ = len(sample)  # (read by the runs through its address: named again past them)
    return answer^


def _fit(d: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """The fit of distribution d (module note)."""
    var name = _dist_name(d)
    var where = "mojolearn.stats." + name + ".fit"
    var held = _Held(q, f)
    if d - ST_MORE == LAW_LOGUNIFORM and not held.given[_SCALE]:
        # a, b and scale say one thing too many: SciPy's fit holds the scale at 1
        held.given[_SCALE] = True
        held.values[_SCALE] = D64_ONE
    var shapes = cont_shape_count(d)
    var names = _shape_names(d)
    var free = 0
    for k in range(_PARAMETERS):  # small-loop(the parameters)
        if (k < shapes or k >= _LOC) and not held.given[k]:
            free += 1
    if dist_fourth(d) and not held.given[_FOURTH]:
        free += 1
    if free == 0:
        # (the laws whose fits read their input through SciPy's `_check_fit_input_parameters` raise its RuntimeError)
        raise Error(String("RuntimeError" if q[unsafe_offset=_Q_METHOD] == 0 and _own_check(d) else "ValueError")
                    + ": All parameters fixed. There is nothing to optimize.")
    _held_checked(d, shapes, held, where, "f", "f")
    var xa = fn_array(a, q, 0, 0, -1)
    var n = xa.count() if xa.given() else 0
    if n == 0:
        raise Error("ValueError: " + where + ": data must not be empty")
    if n > _MAX_VALUES:
        raise Error("ValueError: " + where + ": at most " + String(_MAX_VALUES) + " values, got " + String(n) + _VALUES_WHY)
    # (lane w1279) a sample that lies on the device is a slot, and its hand-off word stands in the place of the host address: every
    # program of the fit reads the one word (x_prep/fn_prog_run.mojo `_run`), so none of them knows which it is
    var slots = LentSlots()
    var data = a[unsafe_offset=0]
    var there = on_device(q[unsafe_offset=_Q_DATA_DTYPE])
    a[unsafe_offset=0] = slots.word(data, n, there)
    # (audit w1303) the estimates' own device words, which the estimate's last program writes where it makes them itself
    var stay = LentAnswers(there)
    if there:
        for _ in range(shapes + 2):  # small-loop(the parameters)
            held.left.append(slots.slot(stay.alloc(8), 2))
    var answer: List[D64]
    if q[unsafe_offset=_Q_CENSORED] != 0:
        answer = _censored_fit(d, a, q, n, held, name, where)
    elif q[unsafe_offset=_Q_METHOD] == 1:
        answer = _by_moments(d, a, n, held)
    else:
        answer = _likeliest(d, a, n, held, name, where)
    a[unsafe_offset=0] = data
    slots.keep()  # (past the last run that reads it)
    var unread = String("")
    for k in range(_PARAMETERS + 1):  # small-loop(the starting guesses)
        if held.started[k] and not held.used[k]:
            if unread.byte_length() > 0:
                unread += ", "
            if k < _LOC or k == _FOURTH:
                unread += names[k if k < _LOC else _LOC]
            else:
                unread += "loc" if k == _LOC else "scale"
    names.append(String("loc"))
    names.append(String("scale"))
    var dtypes = List[Int](length=len(names), fill=FN_F64)
    var fields = FnResult(names^, dtypes^)
    if unread.byte_length() > 0:
        fields.notice(1, where + ": the starting guess given for " + unread + " is not used: "
                      + "the parameter is held, or the estimate is the solution of its equations and needs no start")
    var scalar = List[Int]()
    if held.stays:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:  # (a CPU library is lent nothing, so nothing stays)
            var ctx = sequence_ctx()
            for k in range(len(answer)):  # small-loop(the parameters)
                publish_words(ctx, stay.made[k].address, 1, FN_F64)
            ctx.synchronize()
            for k in range(len(answer)):  # small-loop(the parameters)
                var field = stay.field(k, fields.names[k].copy(), FN_F64, scalar)
                fields.fields.append(field^)
    else:
        for k in range(len(answer)):  # small-loop(the parameters)
            _F64P(unsafe_from_address=fields.alloc(k, scalar))[unsafe_offset=0] = dv(answer[k])
    _ = len(stay.made)  # (the words the programs' slots viewed: past the last run)
    _mint(result, fields)


def _nnlf(d: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.<d>.nnlf(theta, x): -sum log f((x - loc) / scale) + n log(scale), theta the shape parameters, loc, scale;
    +inf for a parameter outside its domain or a value outside the support (SciPy's)."""
    var where = "mojolearn.stats." + _dist_name(d) + ".nnlf"
    var shapes = cont_shape_count(d)
    var ta = fn_array(a, q, _A_THETA, _Q_THETA_RANK, _Q_THETA_DTYPE)
    var theta_there = on_device_array(ta)
    var given = ta.count()
    if given < shapes + 2:
        raise Error("ValueError: Not enough input arguments.")
    if given > shapes + 2:
        raise Error("TypeError: " + where + ": theta holds the distribution's " + String(shapes)
                    + " shape parameter(s), then loc and scale; got " + String(given) + " values")
    var xa = fn_array(a, q, 0, 0, _Q_DATA_DTYPE)
    var n = xa.count() if xa.given() else 0
    var x_there = on_device_array(xa) and n > 0
    if n > _MAX_VALUES:
        raise Error("ValueError: " + where + ": at most " + String(_MAX_VALUES) + " values, got " + String(n) + _VALUES_WHY)
    var there = theta_there or x_there
    var par = List[D64](length=_PARAMETERS + (1 if dist_fourth(d) else 0), fill=D64_ZERO)
    if not theta_there:
        var theta = fn_numbers(ta.address, given)
        for k in range(given):  # small-loop(the parameters: at most six)
            par[_theta_word(k, shapes)] = dw(theta[k])
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F64]
    var fields = FnResult(names^, dtypes^)
    var scalar = List[Int]()
    var scale = par[_row_word(_SCALE)]  # (0 where theta lies on the device: the program reads it)
    if not there and (n == 0 or not dgt(scale, D64_ZERO)):  # (nothing to sum: a scale outside its domain, or no value)
        var value = dmul(D64_ZERO, dlog(scale)) if dgt(scale, D64_ZERO) else D64_INF
        _F64P(unsafe_from_address=fields.alloc(0, scalar))[unsafe_offset=0] = dv(value)
        _mint(result, fields)
        return
    # (a host array is float64 by the call's cast; a float32 one on the device is widened there: x_prep/stats_lent.mojo)
    var lent = StatsLent()
    var owners: List[Int] = [
        lent.word(xa.address, n, q[unsafe_offset=_Q_DATA_DTYPE], True) if x_there else xa.address,
        lent.word(ta.address, given, q[unsafe_offset=_Q_THETA_DTYPE], True) if theta_there else ta.address]
    var prog = EncProgram(xprep_r3("work"))
    var xo = enc_input(prog, 2 * n, 0)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var parw = _theta_row(prog, shapes, len(par)) if theta_there else _words(prog, par)
    var rec = prog.work(2 * SK_AD_REC * nb)
    if n > 0:
        prep_program_stage(prog.program, SK_DIST + d, nb, xo, n, 0, nb, parw, rec, SK_DIST_NLL)
    var folded = prog.work(2 * SF_ANSWER)
    var answer = prog.alloc(2)
    prep_program_stage(prog.program, SF_FOLD, 1, xo, n, nb, rec, -1, folded, parw + 1, answer)
    lent.put(fields, 0, scalar, answer)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    lent.keep()
    _mint(result, fields)


@always_inline
def _theta_word(k: Int, shapes: Int) -> Int:
    """Where value k of nnlf's theta (the shapes, loc, scale) stands in a parameter row."""
    if k >= shapes:
        return _row_word(k - shapes + _LOC)
    return _row_word(k if k < _LOC else _FOURTH)


def _theta_row(mut prog: EncProgram, shapes: Int, wide: Int) -> Int:
    """The parameter row (`wide` words) of nnlf's theta that lies on the device, owner 1 of the program: its values put in their
    places there (`_theta_word`), so none of them comes to the host. Only a call with a lent theta stages it."""
    var at = enc_input(prog, 2 * (shapes + 2), 1)
    var none = List[D64](length=wide, fill=D64_ZERO)
    var cleared = _words(prog, none)
    var row = prog.work(2 * wide)
    prep_program_stage(prog.program, SF_PUT, wide, cleared, row)
    if shapes > 0:
        prep_program_stage(prog.program, SF_PUT, min(shapes, 2), at, row)
    prep_program_stage(prog.program, SF_PUT, 2, at + 2 * shapes, row + 4)
    if shapes > 2:
        prep_program_stage(prog.program, SF_PUT, shapes - 2, at + 4, row + 8)
    return row


def stats_fit_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.fit.v1" (module note): programs on this library's x_prep transport."""
    try:
        if (na != SF_FN_ADDRESSES or np != SF_FN_INTS or nf != SF_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats fit entry: the request layout differs")
        var likelihood = operation >= SF_FN_NNLF
        var d = operation - SF_FN_NNLF if likelihood else operation
        if d < 0 or d >= ST_DISC_LAST or dist_discrete(d):
            raise Error("RuntimeError: stats fit entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        if likelihood:
            _nnlf(d, a, q, result)
        else:
            _fit(d, a, q, FnF64Ptr(unsafe_from_address=ff), result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
