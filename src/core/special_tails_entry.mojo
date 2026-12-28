# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PUBLIC TAIL FUNCTIONS' ENTRY (lane w530-t2, 2026-12-20; task T2 of the expose list,
~/mojolearn-evidence/briefs-20261220b/w522-expose-result.md section D): `mojolearn.special.tails.v1`, one
`NativeDescriptorCall` for the functions of core/schema/functions/special_tails.json (scipy.special's distribution
tails: betainc, betaincc, betaincinv, betainccinv, gammainc, gammaincc, gammaincinv, gammainccinv, stdtr, stdtrit,
chdtr, chdtrc, chdtri, fdtr, fdtrc, fdtri, gdtr, gdtrc) and of core/schema/functions/stats_<distribution>.json
(scipy.stats.norm, t, chi2, f, beta, gamma: cdf, sf, ppf, isf, pdf, logpdf, and since audit w656a logcdf and logsf,
with loc and scale; since lane w731 the discrete scipy.stats.binom, bernoulli, poisson, geom, nbinom, hypergeom and
randint: cdf, sf, ppf, pmf, logpmf, with loc, on core/discrete_d64.mojo over the same tails; since lane w745 the 36
further continuous ones, expon .. johnsonsb, on core/contin_d64.mojo, the eight methods of the first six). Every one is the ONE
tail body, core/tails_d64.mojo, which the statistics tests and every family that computes a tail call too
("One body per operation"); the operation codes are core/special_tails_eval.mojo's.

THE C FORM. Every argument is an array of any rank (a Python number is a rank-0 array), float64 or float32 as given
(every other numeric dtype cast once to float64 by the core's admission, before this entry), BROADCAST as NumPy
broadcasts a ufunc's operands; the result has the broadcast shape (rank 0 for an all-scalar call: Python's float).
scipy.special returns float32 when its 'f' loop runs (the float64 body on the exactly widened operands, rounded once,
to nearest even), else float64, by NumPy 2's promotion: the loop is float32 when every operand of rank 1 or more is
float32 (a Python number, a rank-0 operand, does not widen it, and is cast to float32 first, as NumPy casts it), or in
an all-scalar call when every operand is float32. The C interface does not tell a Python number from a NumPy rank-0
array, so a rank-0 float64 NumPy array counts as a Python number here (NumPy would widen to float64 for it); the rule
is lane w530-t1's entry's too (core/special_fn_entry.mojo), one for the module. scipy.stats always float64. `out`
(optional) is NumPy's: an array of the broadcast shape (the operands broadcast to it), float64 or float32, written in
place; the call then keeps no RESULT (Python returns `out`).

THE OPERATION WORD: the table's code (core/special_tails_eval.mojo ST_*).
THE REQUEST (borrowed until return):
  addresses (SPECIAL_TAILS_ADDRESSES): 0 .. 4 the operand slots (special: SciPy's order; stats: x or q, the shape
            parameters, loc, scale; 0 for an absent loc / scale: 0 and 1), 5 out (0: not given; stats.ncf, which takes no
            out as no distribution does: its third shape parameter nc, in out's int words too), 6 the column's compute
            entry (the address of a `NativeDescriptorCall`: core/special_tails_host.mojo on the CPU column,
            core/special_tails_device.mojo on a GPU column; the route row's companion)
  ints (SPECIAL_TAILS_INTS): 0 .. 4 the operands' ranks, 5 + 8 k operand k's eight extents, 45 + k its dtype word
            (MEMBER_F64 / MEMBER_F32), 50 out's rank, 51 .. 58 its extents, 59 its dtype
  a special function's `where` (lane w844, `_run_where`): address 7 and ints 60 .. 69, a fourth shape parameter's words
  floats (SPECIAL_TAILS_FLOATS): one word, unused
THE RESULT WORD: the RESULT handle this entry mints (one field "result"), or 0 when `out` was given.

Refusals: NumPy's words for operands that do not broadcast and an `out` of another shape. The dtypes and kinds are
refused before this entry by the schema (in NumPy's ufunc words). A value outside a function's domain is not an error:
the element is NaN, as SciPy answers.

Care: once per public call (the shapes, at most six operands of at most eight axes, the plan's 99 words, one
allocation of the result's words when no `out` is given); every element's work is the compute entry's, parallel
across the host's cores or the device's threads. No state, no global: a second binary compiling this file holds
nothing.
"""
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.device_lent import LentAnswers
from core.lent_operand import LENT_RECAST, lent_bit
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_call
from core.member_abi import MEMBER_F32, MEMBER_F64
from core.result_store import ResultArray, result_at, result_release
from core.tails_request import TAILS_WHERE_OPERATION
from core.ufunc_where import where_bits, where_plan
from std.memory import bitcast
from core.d64_words import dw
from core.fn_f5_shared import F5IntPtr, f5_rank_shape, f5_count, f5_field, f5_addr, f5_floats, f5_mint, f5_singles
from core.cast_in import f64_to_f32_bits, f32_to_f64_bits
from core.special_tails_eval import (
    tails_op_known, ST_SPECIAL_COUNT, ST_DIST_BASE, ST_CODE_LIMIT, ST_BETAINC, ST_BETAINCC, ST_BETAINCINV,
    ST_BETAINCCINV, ST_GAMMAINC, ST_GAMMAINCC, ST_GAMMAINCINV, ST_GAMMAINCCINV, ST_STDTR, ST_STDTRIT, ST_CHDTR,
    ST_CHDTRC, ST_CHDTRI, ST_FDTR, ST_FDTRC, ST_FDTRI, ST_GDTR, ST_GDTRC, ST_NORM, ST_T, ST_CHI2, ST_F,
    ST_BETA, ST_PDF, ST_BINOM, ST_BERNOULLI, ST_POISSON, ST_GEOM, ST_NBINOM, ST_HYPERGEOM, ST_RANDINT, ST_MORE,
    ST_DISC_LAST, ST_DISC_MORE, ST_LAWS_LAST, ST_LEVY_STABLE, ST_POISSON_BINOM, disc_row,
    dist_discrete, dist_fourth, dist_third, law_row,
)
from core.tails_plan import (
    TAILS_PLAN_WORDS, TAILS_RANK_MAX, TP_N, TP_RANK, TP_EXT, TP_OUT_F32, TP_OPS, TP_OP_WORDS, TP_MODE, TP_DTYPE, TP_DEFAULT,
    TP_COUNT, TP_STRIDES, TP_BEYOND, TP_FOURTH, TM_ABSENT, TM_ONE, TM_SAME, TM_BROADCAST, TD_F64, TD_F32,
)
from core.law_codes import law_shape_count  # (lane w976: its own module: contin_laws only passes it on; tails* and special no longer rebuild on a law edit)
from core.discrete_d64 import disc_shape_count
from core.contin_d64 import (
    CONT_COUNT, CONT_EXPON, CONT_UNIFORM, CONT_CAUCHY, CONT_LOGISTIC, CONT_LAPLACE, CONT_GUMBEL_R, CONT_GUMBEL_L, CONT_RAYLEIGH,
    CONT_HALFNORM, CONT_HALFCAUCHY, CONT_MAXWELL, CONT_TRUNCNORM, CONT_EXPONWEIB, CONT_NCT, CONT_NCX2, CONT_NCF,
    CONT_JOHNSONSU, CONT_JOHNSONSB,
)

comptime SPECIAL_TAILS_ABI = "mojolearn.special.tails.v1"
#: (lane w822) the same entry, request and operation codes for the laws of the further two ranges (core/law_ranges.mojo)
comptime SPECIAL_TAILS_FURTHER_ABI = "mojolearn.special.tails.further.v1"
comptime SPECIAL_TAILS_LAST_ABI = "mojolearn.special.tails.last.v1"
comptime SPECIAL_TAILS_OPERATION_COUNT = ST_CODE_LIMIT
#: ONE REQUEST LAYOUT FOR THE TABLE (lane w815; lane w808 had a longer request for the laws with a fourth shape alone, which no
#: schema row could state): the words every function had, 7 addresses and 60 ints, then the fourth shape parameter's, address
#: 7 and ints 60 .. 69. A function without a fourth shape leaves them 0; none of the earlier words moved.
comptime SPECIAL_TAILS_ADDRESSES = 8
comptime SPECIAL_TAILS_INTS = 70
comptime SPECIAL_TAILS_FLOATS = 1
#: The operation list a tool reads (code, public name, the float word's parameter).
comptime SPECIAL_TAILS_OPERATIONS = "0 betainc -;1 betaincc -;2 betaincinv -;3 betainccinv -;4 gammainc -;5 gammaincc -;6 gammaincinv -;7 gammainccinv -;8 stdtr -;9 stdtrit -;10 chdtr -;11 chdtrc -;12 chdtri -;13 fdtr -;14 fdtrc -;15 fdtri -;16 gdtr -;17 gdtrc -;32 norm.cdf -;33 norm.sf -;34 norm.ppf -;35 norm.isf -;36 norm.pdf -;37 norm.logpdf -;38 norm.logcdf -;39 norm.logsf -;40 t.cdf -;41 t.sf -;42 t.ppf -;43 t.isf -;44 t.pdf -;45 t.logpdf -;46 t.logcdf -;47 t.logsf -;48 chi2.cdf -;49 chi2.sf -;50 chi2.ppf -;51 chi2.isf -;52 chi2.pdf -;53 chi2.logpdf -;54 chi2.logcdf -;55 chi2.logsf -;56 f.cdf -;57 f.sf -;58 f.ppf -;59 f.isf -;60 f.pdf -;61 f.logpdf -;62 f.logcdf -;63 f.logsf -;64 beta.cdf -;65 beta.sf -;66 beta.ppf -;67 beta.isf -;68 beta.pdf -;69 beta.logpdf -;70 beta.logcdf -;71 beta.logsf -;72 gamma.cdf -;73 gamma.sf -;74 gamma.ppf -;75 gamma.isf -;76 gamma.pdf -;77 gamma.logpdf -;78 gamma.logcdf -;79 gamma.logsf -;80 binom.cdf -;81 binom.sf -;82 binom.ppf -;84 binom.pmf -;85 binom.logpmf -;88 bernoulli.cdf -;89 bernoulli.sf -;90 bernoulli.ppf -;92 bernoulli.pmf -;93 bernoulli.logpmf -;96 poisson.cdf -;97 poisson.sf -;98 poisson.ppf -;100 poisson.pmf -;101 poisson.logpmf -;104 geom.cdf -;105 geom.sf -;106 geom.ppf -;108 geom.pmf -;109 geom.logpmf -;112 nbinom.cdf -;113 nbinom.sf -;114 nbinom.ppf -;116 nbinom.pmf -;117 nbinom.logpmf -;120 hypergeom.cdf -;121 hypergeom.sf -;122 hypergeom.ppf -;124 hypergeom.pmf -;125 hypergeom.logpmf -;128 randint.cdf -;129 randint.sf -;130 randint.ppf -;132 randint.pmf -;133 randint.logpmf -;136 expon.cdf -;137 expon.sf -;138 expon.ppf -;139 expon.isf -;140 expon.pdf -;141 expon.logpdf -;142 expon.logcdf -;143 expon.logsf -;144 lognorm.cdf -;145 lognorm.sf -;146 lognorm.ppf -;147 lognorm.isf -;148 lognorm.pdf -;149 lognorm.logpdf -;150 lognorm.logcdf -;151 lognorm.logsf -;152 uniform.cdf -;153 uniform.sf -;154 uniform.ppf -;155 uniform.isf -;156 uniform.pdf -;157 uniform.logpdf -;158 uniform.logcdf -;159 uniform.logsf -;160 weibull_min.cdf -;161 weibull_min.sf -;162 weibull_min.ppf -;163 weibull_min.isf -;164 weibull_min.pdf -;165 weibull_min.logpdf -;166 weibull_min.logcdf -;167 weibull_min.logsf -;168 weibull_max.cdf -;169 weibull_max.sf -;170 weibull_max.ppf -;171 weibull_max.isf -;172 weibull_max.pdf -;173 weibull_max.logpdf -;174 weibull_max.logcdf -;175 weibull_max.logsf -;176 cauchy.cdf -;177 cauchy.sf -;178 cauchy.ppf -;179 cauchy.isf -;180 cauchy.pdf -;181 cauchy.logpdf -;182 cauchy.logcdf -;183 cauchy.logsf -;184 logistic.cdf -;185 logistic.sf -;186 logistic.ppf -;187 logistic.isf -;188 logistic.pdf -;189 logistic.logpdf -;190 logistic.logcdf -;191 logistic.logsf -;192 laplace.cdf -;193 laplace.sf -;194 laplace.ppf -;195 laplace.isf -;196 laplace.pdf -;197 laplace.logpdf -;198 laplace.logcdf -;199 laplace.logsf -;200 gumbel_r.cdf -;201 gumbel_r.sf -;202 gumbel_r.ppf -;203 gumbel_r.isf -;204 gumbel_r.pdf -;205 gumbel_r.logpdf -;206 gumbel_r.logcdf -;207 gumbel_r.logsf -;208 gumbel_l.cdf -;209 gumbel_l.sf -;210 gumbel_l.ppf -;211 gumbel_l.isf -;212 gumbel_l.pdf -;213 gumbel_l.logpdf -;214 gumbel_l.logcdf -;215 gumbel_l.logsf -;216 genextreme.cdf -;217 genextreme.sf -;218 genextreme.ppf -;219 genextreme.isf -;220 genextreme.pdf -;221 genextreme.logpdf -;222 genextreme.logcdf -;223 genextreme.logsf -;224 pareto.cdf -;225 pareto.sf -;226 pareto.ppf -;227 pareto.isf -;228 pareto.pdf -;229 pareto.logpdf -;230 pareto.logcdf -;231 pareto.logsf -;232 genpareto.cdf -;233 genpareto.sf -;234 genpareto.ppf -;235 genpareto.isf -;236 genpareto.pdf -;237 genpareto.logpdf -;238 genpareto.logcdf -;239 genpareto.logsf -;240 rayleigh.cdf -;241 rayleigh.sf -;242 rayleigh.ppf -;243 rayleigh.isf -;244 rayleigh.pdf -;245 rayleigh.logpdf -;246 rayleigh.logcdf -;247 rayleigh.logsf -;248 invgamma.cdf -;249 invgamma.sf -;250 invgamma.ppf -;251 invgamma.isf -;252 invgamma.pdf -;253 invgamma.logpdf -;254 invgamma.logcdf -;255 invgamma.logsf -;256 invgauss.cdf -;257 invgauss.sf -;258 invgauss.ppf -;259 invgauss.isf -;260 invgauss.pdf -;261 invgauss.logpdf -;262 invgauss.logcdf -;263 invgauss.logsf -;264 halfnorm.cdf -;265 halfnorm.sf -;266 halfnorm.ppf -;267 halfnorm.isf -;268 halfnorm.pdf -;269 halfnorm.logpdf -;270 halfnorm.logcdf -;271 halfnorm.logsf -;272 halfcauchy.cdf -;273 halfcauchy.sf -;274 halfcauchy.ppf -;275 halfcauchy.isf -;276 halfcauchy.pdf -;277 halfcauchy.logpdf -;278 halfcauchy.logcdf -;279 halfcauchy.logsf -;280 truncnorm.cdf -;281 truncnorm.sf -;282 truncnorm.ppf -;283 truncnorm.isf -;284 truncnorm.pdf -;285 truncnorm.logpdf -;286 truncnorm.logcdf -;287 truncnorm.logsf -;288 triang.cdf -;289 triang.sf -;290 triang.ppf -;291 triang.isf -;292 triang.pdf -;293 triang.logpdf -;294 triang.logcdf -;295 triang.logsf -;296 powerlaw.cdf -;297 powerlaw.sf -;298 powerlaw.ppf -;299 powerlaw.isf -;300 powerlaw.pdf -;301 powerlaw.logpdf -;302 powerlaw.logcdf -;303 powerlaw.logsf -;304 loggamma.cdf -;305 loggamma.sf -;306 loggamma.ppf -;307 loggamma.isf -;308 loggamma.pdf -;309 loggamma.logpdf -;310 loggamma.logcdf -;311 loggamma.logsf -;312 fisk.cdf -;313 fisk.sf -;314 fisk.ppf -;315 fisk.isf -;316 fisk.pdf -;317 fisk.logpdf -;318 fisk.logcdf -;319 fisk.logsf -;320 maxwell.cdf -;321 maxwell.sf -;322 maxwell.ppf -;323 maxwell.isf -;324 maxwell.pdf -;325 maxwell.logpdf -;326 maxwell.logcdf -;327 maxwell.logsf -;328 chi.cdf -;329 chi.sf -;330 chi.ppf -;331 chi.isf -;332 chi.pdf -;333 chi.logpdf -;334 chi.logcdf -;335 chi.logsf -;336 exponweib.cdf -;337 exponweib.sf -;338 exponweib.ppf -;339 exponweib.isf -;340 exponweib.pdf -;341 exponweib.logpdf -;342 exponweib.logcdf -;343 exponweib.logsf -;344 exponpow.cdf -;345 exponpow.sf -;346 exponpow.ppf -;347 exponpow.isf -;348 exponpow.pdf -;349 exponpow.logpdf -;350 exponpow.logcdf -;351 exponpow.logsf -;352 gompertz.cdf -;353 gompertz.sf -;354 gompertz.ppf -;355 gompertz.isf -;356 gompertz.pdf -;357 gompertz.logpdf -;358 gompertz.logcdf -;359 gompertz.logsf -;360 loglaplace.cdf -;361 loglaplace.sf -;362 loglaplace.ppf -;363 loglaplace.isf -;364 loglaplace.pdf -;365 loglaplace.logpdf -;366 loglaplace.logcdf -;367 loglaplace.logsf -;368 vonmises.cdf -;369 vonmises.sf -;370 vonmises.ppf -;371 vonmises.isf -;372 vonmises.pdf -;373 vonmises.logpdf -;374 vonmises.logcdf -;375 vonmises.logsf -;376 nct.cdf -;377 nct.sf -;378 nct.ppf -;379 nct.isf -;380 nct.pdf -;381 nct.logpdf -;382 nct.logcdf -;383 nct.logsf -;384 ncx2.cdf -;385 ncx2.sf -;386 ncx2.ppf -;387 ncx2.isf -;388 ncx2.pdf -;389 ncx2.logpdf -;390 ncx2.logcdf -;391 ncx2.logsf -;392 ncf.cdf -;393 ncf.sf -;394 ncf.ppf -;395 ncf.isf -;396 ncf.pdf -;397 ncf.logpdf -;398 ncf.logcdf -;399 ncf.logsf -;400 skewnorm.cdf -;401 skewnorm.sf -;402 skewnorm.ppf -;403 skewnorm.isf -;404 skewnorm.pdf -;405 skewnorm.logpdf -;406 skewnorm.logcdf -;407 skewnorm.logsf -;408 johnsonsu.cdf -;409 johnsonsu.sf -;410 johnsonsu.ppf -;411 johnsonsu.isf -;412 johnsonsu.pdf -;413 johnsonsu.logpdf -;414 johnsonsu.logcdf -;415 johnsonsu.logsf -;416 johnsonsb.cdf -;417 johnsonsb.sf -;418 johnsonsb.ppf -;419 johnsonsb.isf -;420 johnsonsb.pdf -;421 johnsonsb.logpdf -;422 johnsonsb.logcdf -;423 johnsonsb.logsf -;424 alpha.cdf -;425 alpha.sf -;426 alpha.ppf -;427 alpha.isf -;428 alpha.pdf -;429 alpha.logpdf -;430 alpha.logcdf -;431 alpha.logsf -;432 anglit.cdf -;433 anglit.sf -;434 anglit.ppf -;435 anglit.isf -;436 anglit.pdf -;437 anglit.logpdf -;438 anglit.logcdf -;439 anglit.logsf -;440 arcsine.cdf -;441 arcsine.sf -;442 arcsine.ppf -;443 arcsine.isf -;444 arcsine.pdf -;445 arcsine.logpdf -;446 arcsine.logcdf -;447 arcsine.logsf -;448 argus.cdf -;449 argus.sf -;450 argus.ppf -;451 argus.isf -;452 argus.pdf -;453 argus.logpdf -;454 argus.logcdf -;455 argus.logsf -;456 betaprime.cdf -;457 betaprime.sf -;458 betaprime.ppf -;459 betaprime.isf -;460 betaprime.pdf -;461 betaprime.logpdf -;462 betaprime.logcdf -;463 betaprime.logsf -;464 bradford.cdf -;465 bradford.sf -;466 bradford.ppf -;467 bradford.isf -;468 bradford.pdf -;469 bradford.logpdf -;470 bradford.logcdf -;471 bradford.logsf -;472 burr.cdf -;473 burr.sf -;474 burr.ppf -;475 burr.isf -;476 burr.pdf -;477 burr.logpdf -;478 burr.logcdf -;479 burr.logsf -;480 burr12.cdf -;481 burr12.sf -;482 burr12.ppf -;483 burr12.isf -;484 burr12.pdf -;485 burr12.logpdf -;486 burr12.logcdf -;487 burr12.logsf -;488 cosine.cdf -;489 cosine.sf -;490 cosine.ppf -;491 cosine.isf -;492 cosine.pdf -;493 cosine.logpdf -;494 cosine.logcdf -;495 cosine.logsf -;496 crystalball.cdf -;497 crystalball.sf -;498 crystalball.ppf -;499 crystalball.isf -;500 crystalball.pdf -;501 crystalball.logpdf -;502 crystalball.logcdf -;503 crystalball.logsf -;504 dgamma.cdf -;505 dgamma.sf -;506 dgamma.ppf -;507 dgamma.isf -;508 dgamma.pdf -;509 dgamma.logpdf -;510 dgamma.logcdf -;511 dgamma.logsf -;512 dweibull.cdf -;513 dweibull.sf -;514 dweibull.ppf -;515 dweibull.isf -;516 dweibull.pdf -;517 dweibull.logpdf -;518 dweibull.logcdf -;519 dweibull.logsf -;520 erlang.cdf -;521 erlang.sf -;522 erlang.ppf -;523 erlang.isf -;524 erlang.pdf -;525 erlang.logpdf -;526 erlang.logcdf -;527 erlang.logsf -;528 exponnorm.cdf -;529 exponnorm.sf -;530 exponnorm.ppf -;531 exponnorm.isf -;532 exponnorm.pdf -;533 exponnorm.logpdf -;534 exponnorm.logcdf -;535 exponnorm.logsf -;536 fatiguelife.cdf -;537 fatiguelife.sf -;538 fatiguelife.ppf -;539 fatiguelife.isf -;540 fatiguelife.pdf -;541 fatiguelife.logpdf -;542 fatiguelife.logcdf -;543 fatiguelife.logsf -;544 foldcauchy.cdf -;545 foldcauchy.sf -;546 foldcauchy.ppf -;547 foldcauchy.isf -;548 foldcauchy.pdf -;549 foldcauchy.logpdf -;550 foldcauchy.logcdf -;551 foldcauchy.logsf -;552 foldnorm.cdf -;553 foldnorm.sf -;554 foldnorm.ppf -;555 foldnorm.isf -;556 foldnorm.pdf -;557 foldnorm.logpdf -;558 foldnorm.logcdf -;559 foldnorm.logsf -;560 genexpon.cdf -;561 genexpon.sf -;562 genexpon.ppf -;563 genexpon.isf -;564 genexpon.pdf -;565 genexpon.logpdf -;566 genexpon.logcdf -;567 genexpon.logsf -;568 gengamma.cdf -;569 gengamma.sf -;570 gengamma.ppf -;571 gengamma.isf -;572 gengamma.pdf -;573 gengamma.logpdf -;574 gengamma.logcdf -;575 gengamma.logsf -;576 genhalflogistic.cdf -;577 genhalflogistic.sf -;578 genhalflogistic.ppf -;579 genhalflogistic.isf -;580 genhalflogistic.pdf -;581 genhalflogistic.logpdf -;582 genhalflogistic.logcdf -;583 genhalflogistic.logsf -;584 genlogistic.cdf -;585 genlogistic.sf -;586 genlogistic.ppf -;587 genlogistic.isf -;588 genlogistic.pdf -;589 genlogistic.logpdf -;590 genlogistic.logcdf -;591 genlogistic.logsf -;592 gennorm.cdf -;593 gennorm.sf -;594 gennorm.ppf -;595 gennorm.isf -;596 gennorm.pdf -;597 gennorm.logpdf -;598 gennorm.logcdf -;599 gennorm.logsf -;600 gibrat.cdf -;601 gibrat.sf -;602 gibrat.ppf -;603 gibrat.isf -;604 gibrat.pdf -;605 gibrat.logpdf -;606 gibrat.logcdf -;607 gibrat.logsf -;608 halfgennorm.cdf -;609 halfgennorm.sf -;610 halfgennorm.ppf -;611 halfgennorm.isf -;612 halfgennorm.pdf -;613 halfgennorm.logpdf -;614 halfgennorm.logcdf -;615 halfgennorm.logsf -;616 halflogistic.cdf -;617 halflogistic.sf -;618 halflogistic.ppf -;619 halflogistic.isf -;620 halflogistic.pdf -;621 halflogistic.logpdf -;622 halflogistic.logcdf -;623 halflogistic.logsf -;624 hypsecant.cdf -;625 hypsecant.sf -;626 hypsecant.ppf -;627 hypsecant.isf -;628 hypsecant.pdf -;629 hypsecant.logpdf -;630 hypsecant.logcdf -;631 hypsecant.logsf -;632 invweibull.cdf -;633 invweibull.sf -;634 invweibull.ppf -;635 invweibull.isf -;636 invweibull.pdf -;637 invweibull.logpdf -;638 invweibull.logcdf -;639 invweibull.logsf -;640 jf_skew_t.cdf -;641 jf_skew_t.sf -;642 jf_skew_t.ppf -;643 jf_skew_t.isf -;644 jf_skew_t.pdf -;645 jf_skew_t.logpdf -;646 jf_skew_t.logcdf -;647 jf_skew_t.logsf -;648 kappa3.cdf -;649 kappa3.sf -;650 kappa3.ppf -;651 kappa3.isf -;652 kappa3.pdf -;653 kappa3.logpdf -;654 kappa3.logcdf -;655 kappa3.logsf -;656 kappa4.cdf -;657 kappa4.sf -;658 kappa4.ppf -;659 kappa4.isf -;660 kappa4.pdf -;661 kappa4.logpdf -;662 kappa4.logcdf -;663 kappa4.logsf -;664 kstwobign.cdf -;665 kstwobign.sf -;666 kstwobign.ppf -;667 kstwobign.isf -;668 kstwobign.pdf -;669 kstwobign.logpdf -;670 kstwobign.logcdf -;671 kstwobign.logsf -;672 laplace_asymmetric.cdf -;673 laplace_asymmetric.sf -;674 laplace_asymmetric.ppf -;675 laplace_asymmetric.isf -;676 laplace_asymmetric.pdf -;677 laplace_asymmetric.logpdf -;678 laplace_asymmetric.logcdf -;679 laplace_asymmetric.logsf -;680 levy.cdf -;681 levy.sf -;682 levy.ppf -;683 levy.isf -;684 levy.pdf -;685 levy.logpdf -;686 levy.logcdf -;687 levy.logsf -;688 levy_l.cdf -;689 levy_l.sf -;690 levy_l.ppf -;691 levy_l.isf -;692 levy_l.pdf -;693 levy_l.logpdf -;694 levy_l.logcdf -;695 levy_l.logsf -;696 loguniform.cdf -;697 loguniform.sf -;698 loguniform.ppf -;699 loguniform.isf -;700 loguniform.pdf -;701 loguniform.logpdf -;702 loguniform.logcdf -;703 loguniform.logsf -;704 lomax.cdf -;705 lomax.sf -;706 lomax.ppf -;707 lomax.isf -;708 lomax.pdf -;709 lomax.logpdf -;710 lomax.logcdf -;711 lomax.logsf -;712 mielke.cdf -;713 mielke.sf -;714 mielke.ppf -;715 mielke.isf -;716 mielke.pdf -;717 mielke.logpdf -;718 mielke.logcdf -;719 mielke.logsf -;720 moyal.cdf -;721 moyal.sf -;722 moyal.ppf -;723 moyal.isf -;724 moyal.pdf -;725 moyal.logpdf -;726 moyal.logcdf -;727 moyal.logsf -;728 nakagami.cdf -;729 nakagami.sf -;730 nakagami.ppf -;731 nakagami.isf -;732 nakagami.pdf -;733 nakagami.logpdf -;734 nakagami.logcdf -;735 nakagami.logsf -;736 pearson3.cdf -;737 pearson3.sf -;738 pearson3.ppf -;739 pearson3.isf -;740 pearson3.pdf -;741 pearson3.logpdf -;742 pearson3.logcdf -;743 pearson3.logsf -;744 powerlognorm.cdf -;745 powerlognorm.sf -;746 powerlognorm.ppf -;747 powerlognorm.isf -;748 powerlognorm.pdf -;749 powerlognorm.logpdf -;750 powerlognorm.logcdf -;751 powerlognorm.logsf -;752 powernorm.cdf -;753 powernorm.sf -;754 powernorm.ppf -;755 powernorm.isf -;756 powernorm.pdf -;757 powernorm.logpdf -;758 powernorm.logcdf -;759 powernorm.logsf -;760 rdist.cdf -;761 rdist.sf -;762 rdist.ppf -;763 rdist.isf -;764 rdist.pdf -;765 rdist.logpdf -;766 rdist.logcdf -;767 rdist.logsf -;768 recipinvgauss.cdf -;769 recipinvgauss.sf -;770 recipinvgauss.ppf -;771 recipinvgauss.isf -;772 recipinvgauss.pdf -;773 recipinvgauss.logpdf -;774 recipinvgauss.logcdf -;775 recipinvgauss.logsf -;776 rel_breitwigner.cdf -;777 rel_breitwigner.sf -;778 rel_breitwigner.ppf -;779 rel_breitwigner.isf -;780 rel_breitwigner.pdf -;781 rel_breitwigner.logpdf -;782 rel_breitwigner.logcdf -;783 rel_breitwigner.logsf -;784 rice.cdf -;785 rice.sf -;786 rice.ppf -;787 rice.isf -;788 rice.pdf -;789 rice.logpdf -;790 rice.logcdf -;791 rice.logsf -;792 semicircular.cdf -;793 semicircular.sf -;794 semicircular.ppf -;795 semicircular.isf -;796 semicircular.pdf -;797 semicircular.logpdf -;798 semicircular.logcdf -;799 semicircular.logsf -;800 skewcauchy.cdf -;801 skewcauchy.sf -;802 skewcauchy.ppf -;803 skewcauchy.isf -;804 skewcauchy.pdf -;805 skewcauchy.logpdf -;806 skewcauchy.logcdf -;807 skewcauchy.logsf -;808 trapezoid.cdf -;809 trapezoid.sf -;810 trapezoid.ppf -;811 trapezoid.isf -;812 trapezoid.pdf -;813 trapezoid.logpdf -;814 trapezoid.logcdf -;815 trapezoid.logsf -;816 truncexpon.cdf -;817 truncexpon.sf -;818 truncexpon.ppf -;819 truncexpon.isf -;820 truncexpon.pdf -;821 truncexpon.logpdf -;822 truncexpon.logcdf -;823 truncexpon.logsf -;824 truncpareto.cdf -;825 truncpareto.sf -;826 truncpareto.ppf -;827 truncpareto.isf -;828 truncpareto.pdf -;829 truncpareto.logpdf -;830 truncpareto.logcdf -;831 truncpareto.logsf -;832 truncweibull_min.cdf -;833 truncweibull_min.sf -;834 truncweibull_min.ppf -;835 truncweibull_min.isf -;836 truncweibull_min.pdf -;837 truncweibull_min.logpdf -;838 truncweibull_min.logcdf -;839 truncweibull_min.logsf -;840 tukeylambda.cdf -;841 tukeylambda.sf -;842 tukeylambda.ppf -;843 tukeylambda.isf -;844 tukeylambda.pdf -;845 tukeylambda.logpdf -;846 tukeylambda.logcdf -;847 tukeylambda.logsf -;848 vonmises_line.cdf -;849 vonmises_line.sf -;850 vonmises_line.ppf -;851 vonmises_line.isf -;852 vonmises_line.pdf -;853 vonmises_line.logpdf -;854 vonmises_line.logcdf -;855 vonmises_line.logsf -;856 wald.cdf -;857 wald.sf -;858 wald.ppf -;859 wald.isf -;860 wald.pdf -;861 wald.logpdf -;862 wald.logcdf -;863 wald.logsf -;864 wrapcauchy.cdf -;865 wrapcauchy.sf -;866 wrapcauchy.ppf -;867 wrapcauchy.isf -;868 wrapcauchy.pdf -;869 wrapcauchy.logpdf -;870 wrapcauchy.logcdf -;871 wrapcauchy.logsf -;872 betabinom.cdf -;873 betabinom.sf -;874 betabinom.ppf -;876 betabinom.pmf -;877 betabinom.logpmf -;880 betanbinom.cdf -;881 betanbinom.sf -;882 betanbinom.ppf -;884 betanbinom.pmf -;885 betanbinom.logpmf -;888 boltzmann.cdf -;889 boltzmann.sf -;890 boltzmann.ppf -;892 boltzmann.pmf -;893 boltzmann.logpmf -;896 dlaplace.cdf -;897 dlaplace.sf -;898 dlaplace.ppf -;900 dlaplace.pmf -;901 dlaplace.logpmf -;904 logser.cdf -;905 logser.sf -;906 logser.ppf -;908 logser.pmf -;909 logser.logpmf -;912 nhypergeom.cdf -;913 nhypergeom.sf -;914 nhypergeom.ppf -;916 nhypergeom.pmf -;917 nhypergeom.logpmf -;920 planck.cdf -;921 planck.sf -;922 planck.ppf -;924 planck.pmf -;925 planck.logpmf -;928 skellam.cdf -;929 skellam.sf -;930 skellam.ppf -;932 skellam.pmf -;933 skellam.logpmf -;936 yulesimon.cdf -;937 yulesimon.sf -;938 yulesimon.ppf -;940 yulesimon.pmf -;941 yulesimon.logpmf -;944 zipf.cdf -;945 zipf.sf -;946 zipf.ppf -;948 zipf.pmf -;949 zipf.logpmf -;952 zipfian.cdf -;953 zipfian.sf -;954 zipfian.ppf -;956 zipfian.pmf -;957 zipfian.logpmf -;960 irwinhall.cdf -;961 irwinhall.sf -;962 irwinhall.ppf -;963 irwinhall.isf -;964 irwinhall.pdf -;965 irwinhall.logpdf -;966 irwinhall.logcdf -;967 irwinhall.logsf -;968 ksone.cdf -;969 ksone.sf -;970 ksone.ppf -;971 ksone.isf -;972 ksone.pdf -;973 ksone.logpdf -;974 ksone.logcdf -;975 ksone.logsf -;976 kstwo.cdf -;977 kstwo.sf -;978 kstwo.ppf -;979 kstwo.isf -;980 kstwo.pdf -;981 kstwo.logpdf -;982 kstwo.logcdf -;983 kstwo.logsf -;984 landau.cdf -;985 landau.sf -;986 landau.ppf -;987 landau.isf -;988 landau.pdf -;989 landau.logpdf -;990 landau.logcdf -;991 landau.logsf -;992 norminvgauss.cdf -;993 norminvgauss.sf -;994 norminvgauss.ppf -;995 norminvgauss.isf -;996 norminvgauss.pdf -;997 norminvgauss.logpdf -;998 norminvgauss.logcdf -;999 norminvgauss.logsf -;1000 geninvgauss.cdf -;1001 geninvgauss.sf -;1002 geninvgauss.ppf -;1003 geninvgauss.isf -;1004 geninvgauss.pdf -;1005 geninvgauss.logpdf -;1006 geninvgauss.logcdf -;1007 geninvgauss.logsf -;1008 genhyperbolic.cdf -;1009 genhyperbolic.sf -;1010 genhyperbolic.ppf -;1011 genhyperbolic.isf -;1012 genhyperbolic.pdf -;1013 genhyperbolic.logpdf -;1014 genhyperbolic.logcdf -;1015 genhyperbolic.logsf -;1016 gausshyper.cdf -;1017 gausshyper.sf -;1018 gausshyper.ppf -;1019 gausshyper.isf -;1020 gausshyper.pdf -;1021 gausshyper.logpdf -;1022 gausshyper.logcdf -;1023 gausshyper.logsf -;1024 dpareto_lognorm.cdf -;1025 dpareto_lognorm.sf -;1026 dpareto_lognorm.ppf -;1027 dpareto_lognorm.isf -;1028 dpareto_lognorm.pdf -;1029 dpareto_lognorm.logpdf -;1030 dpareto_lognorm.logcdf -;1031 dpareto_lognorm.logsf -;1032 studentized_range.cdf -;1033 studentized_range.sf -;1034 studentized_range.ppf -;1035 studentized_range.isf -;1036 studentized_range.pdf -;1037 studentized_range.logpdf -;1038 studentized_range.logcdf -;1039 studentized_range.logsf -;1040 levy_stable.cdf -;1041 levy_stable.sf -;1042 levy_stable.ppf -;1043 levy_stable.isf -;1044 levy_stable.pdf -;1045 levy_stable.logpdf -;1046 levy_stable.logcdf -;1047 levy_stable.logsf -;1048 poisson_binom.cdf -;1049 poisson_binom.sf -;1050 poisson_binom.ppf -;1052 poisson_binom.pmf -;1053 poisson_binom.logpmf -;1056 nchypergeom_fisher.cdf -;1057 nchypergeom_fisher.sf -;1058 nchypergeom_fisher.ppf -;1060 nchypergeom_fisher.pmf -;1061 nchypergeom_fisher.logpmf -;1064 nchypergeom_wallenius.cdf -;1065 nchypergeom_wallenius.sf -;1066 nchypergeom_wallenius.ppf -;1068 nchypergeom_wallenius.pmf -;1069 nchypergeom_wallenius.logpmf -"

#: the operand slots a function of this table lends (the plan's seventh is the summaries' alone: it stays absent)
comptime _SLOTS = 6
comptime _A_OUT = 5
comptime _A_COMPUTE = 6
comptime _I_RANK = 0
comptime _I_EXTENTS = 5
comptime _I_DTYPE = 45
comptime _I_OUT_RANK = 50
comptime _I_OUT_EXTENTS = 51
comptime _I_OUT_DTYPE = 59
#: (lane w808) the fourth shape parameter of gausshyper, dpareto_lognorm and the noncentral hypergeometric laws: the request's last
#: words (its rank, eight extents and dtype word)
comptime _A_FOURTH = 7
comptime _I_FOURTH_RANK = 60
comptime _I_FOURTH_EXTENTS = 61
comptime _I_FOURTH_DTYPE = 69
#: the compute request's address of the answer (core/special_tails_host.mojo THE REQUEST)
comptime _RUN_ANSWER = 7
#: the binary64 words of the absent loc (0) and scale (1)
comptime _W_ZERO = UInt64(0)
comptime _W_ONE = UInt64(0x3FF0000000000000)


def _special_name(op: Int) -> String:
    if op == ST_BETAINC:
        return "betainc"
    if op == ST_BETAINCC:
        return "betaincc"
    if op == ST_BETAINCINV:
        return "betaincinv"
    if op == ST_BETAINCCINV:
        return "betainccinv"
    if op == ST_GAMMAINC:
        return "gammainc"
    if op == ST_GAMMAINCC:
        return "gammaincc"
    if op == ST_GAMMAINCINV:
        return "gammaincinv"
    if op == ST_GAMMAINCCINV:
        return "gammainccinv"
    if op == ST_STDTR:
        return "stdtr"
    if op == ST_STDTRIT:
        return "stdtrit"
    if op == ST_CHDTR:
        return "chdtr"
    if op == ST_CHDTRC:
        return "chdtrc"
    if op == ST_CHDTRI:
        return "chdtri"
    if op == ST_FDTR:
        return "fdtr"
    if op == ST_FDTRC:
        return "fdtrc"
    if op == ST_FDTRI:
        return "fdtri"
    if op == ST_GDTR:
        return "gdtr"
    return "gdtrc"


#: the further distributions' names: the continuous ones in core/contin_laws.mojo's order (CONT_EXPON .., LAW_ALPHA ..), then
#: the discrete ones in core/discrete_d64.mojo's from DISC_FIRST on
comptime _MORE_NAMES = "expon lognorm uniform weibull_min weibull_max cauchy logistic laplace gumbel_r gumbel_l genextreme pareto genpareto rayleigh invgamma invgauss halfnorm halfcauchy truncnorm triang powerlaw loggamma fisk maxwell chi exponweib exponpow gompertz loglaplace vonmises nct ncx2 ncf skewnorm johnsonsu johnsonsb alpha anglit arcsine argus betaprime bradford burr burr12 cosine crystalball dgamma dweibull erlang exponnorm fatiguelife foldcauchy foldnorm genexpon gengamma genhalflogistic genlogistic gennorm gibrat halfgennorm halflogistic hypsecant invweibull jf_skew_t kappa3 kappa4 kstwobign laplace_asymmetric levy levy_l loguniform lomax mielke moyal nakagami pearson3 powerlognorm powernorm rdist recipinvgauss rel_breitwigner rice semicircular skewcauchy trapezoid truncexpon truncpareto truncweibull_min tukeylambda vonmises_line wald wrapcauchy betabinom betanbinom boltzmann dlaplace logser nhypergeom planck skellam yulesimon zipf zipfian irwinhall ksone kstwo landau norminvgauss geninvgauss genhyperbolic gausshyper dpareto_lognorm studentized_range levy_stable poisson_binom nchypergeom_fisher nchypergeom_wallenius"


def _dist_name(dist: Int) -> String:
    if dist >= ST_MORE:
        var names = String(_MORE_NAMES)
        var at = dist - ST_MORE
        for part in names.split(" "):  # small-loop(the names, once per call)
            if at == 0:
                return String(part)
            at -= 1
    if dist == ST_NORM:
        return "norm"
    if dist == ST_T:
        return "t"
    if dist == ST_CHI2:
        return "chi2"
    if dist == ST_F:
        return "f"
    if dist == ST_BETA:
        return "beta"
    if dist == ST_BINOM:
        return "binom"
    if dist == ST_BERNOULLI:
        return "bernoulli"
    if dist == ST_POISSON:
        return "poisson"
    if dist == ST_GEOM:
        return "geom"
    if dist == ST_NBINOM:
        return "nbinom"
    if dist == ST_HYPERGEOM:
        return "hypergeom"
    if dist == ST_RANDINT:
        return "randint"
    return "gamma"


def _method_name(method: Int) -> String:
    if method == 0:
        return "cdf"
    if method == 1:
        return "sf"
    if method == 2:
        return "ppf"
    if method == 3:
        return "isf"
    if method == 4:
        return "pdf"
    if method == 6:
        return "logcdf"  # audit w656a: ST_LOGCDF
    if method == 7:
        return "logsf"  # audit w656a: ST_LOGSF
    return "logpdf"


def tails_public_name(op: Int) -> String:
    """The public path of operation `op` (for refusals)."""
    if op < ST_SPECIAL_COUNT:
        return "mojolearn.special." + _special_name(op)
    var k = op - ST_DIST_BASE
    var name = "mojolearn.stats." + _dist_name(k // 8) + "."
    if dist_discrete(k // 8) and k % 8 >= ST_PDF:
        # lane w731: a discrete distribution's mass
        return name + (String("pmf") if k % 8 == ST_PDF else String("logpmf"))
    return name + _method_name(k % 8)


def _arity(op: Int) -> Int:
    """The special function's operand count (slots 0 .. arity - 1)."""
    if (op >= ST_GAMMAINC and op <= ST_CHDTRI):
        return 2
    return 3


def _shape_count(op: Int) -> Int:
    """The distribution's shape parameter count (slots 1 .. count, at most two; a discrete one's third is slot 4,
    `_shape_in_scale`, a continuous one's slot 5, `_third_shape`)."""
    var dist = (op - ST_DIST_BASE) // 8
    if dist >= ST_DISC_LAST:
        return 1 if dist == ST_POISSON_BINOM else 2
    if dist >= ST_LAWS_LAST:
        return min(law_shape_count(law_row(dist)), 2)
    if dist >= ST_DISC_MORE:
        return min(disc_shape_count(disc_row(dist)), 2)
    if dist >= ST_MORE + CONT_COUNT:
        return min(law_shape_count(dist - ST_MORE), 2)
    if dist >= ST_MORE:
        var r = dist - ST_MORE
        if (r == CONT_EXPON or r == CONT_UNIFORM or r == CONT_CAUCHY or r == CONT_LOGISTIC or r == CONT_LAPLACE
                or r == CONT_GUMBEL_R or r == CONT_GUMBEL_L or r == CONT_RAYLEIGH or r == CONT_HALFNORM
                or r == CONT_HALFCAUCHY or r == CONT_MAXWELL):
            return 0
        if (r == CONT_TRUNCNORM or r == CONT_EXPONWEIB or r == CONT_NCT or r == CONT_NCX2 or r == CONT_NCF
                or r == CONT_JOHNSONSU or r == CONT_JOHNSONSB):
            return 2
        return 1
    if dist == ST_NORM:
        return 0
    if dist == ST_F or dist == ST_BETA:
        return 2
    if dist == ST_BINOM or dist == ST_NBINOM or dist == ST_HYPERGEOM or dist == ST_RANDINT:
        return 2
    return 1


def _shape_in_scale(op: Int) -> Bool:
    """Slot 4 holds a shape parameter, which has no default: a discrete distribution's third (hypergeom's N, lane w731)."""
    var dist = (op - ST_DIST_BASE) // 8
    if dist >= ST_DISC_LAST:
        return dist != ST_POISSON_BINOM
    return dist_discrete(dist) and disc_shape_count(disc_row(dist)) == 3


def _third_shape(op: Int) -> Bool:
    """Slot 5 holds a third shape parameter beside loc and scale (lane w745: ncf's nc; `dist_third`), which has no default. Its
    words are those of `out`, which no distribution takes."""
    return dist_third((op - ST_DIST_BASE) // 8)


def cont_shape_count(dist: Int) -> Int:
    """The shape parameters of a continuous distribution, SciPy's count (once per call): every shape its slots hold but
    levy_stable's third word, which is its parameterization and no parameter of the law."""
    var code = ST_DIST_BASE + 8 * dist
    return (_shape_count(code) + (1 if _third_shape(code) and dist != ST_LEVY_STABLE else 0)
            + (1 if dist_fourth(dist) else 0))


def _slot_used(op: Int, k: Int) -> Bool:
    if op < ST_SPECIAL_COUNT:
        return k < _arity(op)
    if k == 5:
        return _third_shape(op)
    if k == 0 or k >= 3:
        return True
    return k <= _shape_count(op)


def _np_shape(shape: List[Int]) -> String:
    """NumPy's spelling of a shape in its broadcast refusals: () (3,) (3,1)."""
    var text = String("(")
    for k in range(len(shape)):  # small-loop(an array's axes, at most eight)
        if k > 0:
            text += ","
        text += String(shape[k])
    if len(shape) == 1:
        text += ","
    return text + ")"


def _broadcast(shapes: List[List[Int]]) raises -> List[Int]:
    """NumPy's broadcast shape of the operands (aligned on the right, each axis equal or 1), or its refusal."""
    var rank = 0
    for k in range(len(shapes)):  # small-loop(the operands, at most five)
        rank = max(rank, len(shapes[k]))
    var out = List[Int](length=rank, fill=1)
    for k in range(len(shapes)):  # small-loop(the operands)
        var s = shapes[k].copy()
        var off = rank - len(s)
        for d in range(len(s)):  # small-loop(an operand's axes)
            var e = s[d]
            if e == 1:
                continue
            if out[off + d] == 1:
                out[off + d] = e
            elif out[off + d] != e:
                var text = String("ValueError: operands could not be broadcast together with shapes")
                for j in range(len(shapes)):  # small-loop(the operands)
                    text += " " + _np_shape(shapes[j])
                raise Error(text + " ")
    return out^


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(an array's axes)
        if a[k] != b[k]:
            return False
    return True


@always_inline
def _dtype_at(slot: Int) -> Int:
    """The request's dtype word of an operand slot (slot 5, a third shape, is lent in `out`'s words)."""
    return _I_OUT_DTYPE if slot == 5 else _I_DTYPE + slot


def _put_operand(mut plan: List[UInt64], k: Int, shape: List[Int], dtype: Int, result_shape: List[Int]):
    """Operand k's plan words (the module note of core/special_tails_eval.mojo): its mode, dtype, count and the
    element strides of its broadcast against the result's shape (0 on an axis it does not have or has as 1)."""
    _put_operand_at(plan, TP_OPS + k * TP_OP_WORDS, shape, dtype, result_shape)


def put_words_beyond(mut plan: List[UInt64], address: Int, dtype: Int, count: Int):
    """`count` lent float64 or float32 elements after the plan's words, as float64 words (lane w808: a fourth shape parameter's, or
    poisson_binom's probabilities; one copy a call of these distributions alone)."""
    plan[TP_BEYOND] = UInt64(count)
    plan.reserve(TAILS_PLAN_WORDS + count)
    if dtype == MEMBER_F32:
        var narrow = f5_singles(address)
        for i in range(count):  # small-loop(the parameter's elements)
            plan.append(f32_to_f64_bits(UInt64(bitcast[DType.uint32](narrow[unsafe_offset=i]))))
        return
    var words = f5_floats(address)
    for i in range(count):  # small-loop(the parameter's elements)
        plan.append(dw(words[unsafe_offset=i]))


def put_fourth(mut plan: List[UInt64], address: Int, dtype: Int, shape: List[Int], result_shape: List[Int]):
    """The fourth shape parameter (special_tails_eval `plan_fourth`): its plan words, its elements after the plan."""
    _put_operand_at(plan, TP_FOURTH, shape, MEMBER_F64, result_shape)
    put_words_beyond(plan, address, dtype, f5_count(shape))


def put_probabilities(mut plan: List[UInt64], address: Int, dtype: Int, shape: List[Int], where: String) raises -> List[Int]:
    """poisson_binom's p, its trials along the last axis, after the plan's words; the axes before it, which broadcast with the other
    operands (`put_batch` writes their plan words once the result's shape is known)."""
    if len(shape) == 0:
        raise Error("ValueError: " + where + ": p must hold the trials' probabilities along its last axis, got a number")
    put_words_beyond(plan, address, dtype, f5_count(shape))
    var batch = shape.copy()
    _ = batch.pop()
    return batch^


def put_batch(mut plan: List[UInt64], batch: List[Int], result_shape: List[Int]):
    """The plan words of poisson_binom's batch of lists (core/special_tails_eval.mojo `plan_list`)."""
    _put_operand_at(plan, TP_FOURTH, batch, MEMBER_F64, result_shape)


def _put_operand_at(mut plan: List[UInt64], base: Int, shape: List[Int], dtype: Int, result_shape: List[Int]):
    """`_put_operand` at the operand's first plan word."""
    var count = f5_count(shape)
    plan[base + TP_DTYPE] = UInt64(TD_F32 if dtype == MEMBER_F32 else TD_F64)
    plan[base + TP_COUNT] = UInt64(count)
    if count == 1:
        plan[base + TP_MODE] = UInt64(TM_ONE)
        return
    if _same(shape, result_shape):
        plan[base + TP_MODE] = UInt64(TM_SAME)
        return
    plan[base + TP_MODE] = UInt64(TM_BROADCAST)
    var rank = len(result_shape)
    var off = rank - len(shape)
    var stride = 1
    for back in range(len(shape)):  # small-loop(an operand's axes, last first: its row-major strides)
        var d = len(shape) - 1 - back
        plan[base + TP_STRIDES + off + d] = UInt64(0 if shape[d] == 1 else stride)
        stride *= shape[d]


def _made_there(op: Int, compute: NativeDescriptorCall, mut addresses: List[Int], mut ints: List[Int], dtype: Int,
                shape: List[Int]) raises -> ResultArray:
    """The answer of a call one of whose operands lies on the device, made there by the compute entry (core/device_lent.mojo
    LentAnswers): `addresses` and `ints` its request, less the answer's address and dtype word."""
    var made = LentAnswers(True)
    addresses[_RUN_ANSWER] = made.alloc(ints[0] * (4 if dtype == MEMBER_F32 else 8))
    ints[1] = dtype | DEVICE_ARRAY_BIT
    _ = native_descriptor_call(compute, op, addresses, ints, List[Float64]())
    return made.field(0, String("result"), dtype, shape)


def _run(op: Int, a: F5IntPtr, q: F5IntPtr, compute: NativeDescriptorCall) raises -> Int:
    var where = tails_public_name(op)
    var plan = List[UInt64](length=TAILS_PLAN_WORDS, fill=UInt64(0))
    var shapes = List[List[Int]]()
    var present = List[Int]()
    # NumPy 2's promotion (NEP 50): a Python number (a rank-0 operand) does not widen an array's dtype. The loop is
    # float32 when every operand of rank 1 or more is float32 (and there is one), or, in an all-scalar call, when
    # every operand is float32.
    var arrays_f32 = True
    var any_array = False
    var scalars_f32 = True
    var third = op >= ST_DIST_BASE and _third_shape(op)
    var dist = (op - ST_DIST_BASE) // 8  # (below 0 for a special function)
    var fourth = dist >= 0 and dist_fourth(dist)
    var batch = List[Int]()  # (poisson_binom's lists)
    var lent = 0  # (the operands that lie on the device: core/lent_operand.mojo)
    for k in range(_SLOTS):  # driver-loop: over this table's six operand slots
        var base = TP_OPS + k * TP_OP_WORDS
        if not _slot_used(op, k):
            plan[base + TP_MODE] = UInt64(TM_ABSENT)
            continue
        if k == 5 and dist == ST_LEVY_STABLE:
            # its parameterization, a word of the request: 0 S1, 1 S0
            plan[base + TP_MODE] = UInt64(TM_ABSENT)
            plan[base + TP_DEFAULT] = _W_ONE if q[unsafe_offset=_I_OUT_RANK] != 0 else _W_ZERO
            continue
        if a[unsafe_offset=k] == 0:
            if op >= ST_DIST_BASE and (k == 3 or (k == 4 and not _shape_in_scale(op))):
                # an absent loc / scale: SciPy's defaults 0 and 1
                plan[base + TP_MODE] = UInt64(TM_ABSENT)
                plan[base + TP_DEFAULT] = _W_ONE if k == 4 else _W_ZERO
                continue
            raise Error("RuntimeError: " + where + ": a required argument is not lent")
        var dtype = q[unsafe_offset=_dtype_at(k)] & ~DEVICE_ARRAY_BIT
        lent |= lent_bit(q[unsafe_offset=_dtype_at(k)], k)
        if dtype != MEMBER_F64 and dtype != MEMBER_F32:
            raise Error("TypeError: ufunc '" + where + "' not supported for the input types (dtype code "
                        + String(dtype) + ")")
        var shape = (f5_rank_shape(q, _I_OUT_RANK, _I_OUT_EXTENTS) if k == 5
                     else f5_rank_shape(q, _I_RANK + k, _I_EXTENTS + 8 * k))
        if k == 1 and dist == ST_POISSON_BINOM:
            plan[base + TP_MODE] = UInt64(TM_ABSENT)
            batch = put_probabilities(plan, a[unsafe_offset=1], dtype, shape, where)
            continue
        if len(shape) == 0:
            if dtype != MEMBER_F32:
                scalars_f32 = False
        else:
            any_array = True
            if dtype != MEMBER_F32:
                arrays_f32 = False
        shapes.append(shape^)
        present.append(k)
    if fourth:
        var dtype = q[unsafe_offset=_I_FOURTH_DTYPE]
        if a[unsafe_offset=_A_FOURTH] == 0 or (dtype != MEMBER_F64 and dtype != MEMBER_F32):
            raise Error("TypeError: ufunc '" + where + "' not supported for the input types (dtype code "
                        + String(dtype) + ")")
        shapes.append(f5_rank_shape(q, _I_FOURTH_RANK, _I_FOURTH_EXTENTS))
    elif dist == ST_POISSON_BINOM:
        shapes.append(batch.copy())
    var result_shape = _broadcast(shapes)
    var out_at = 0 if third else a[unsafe_offset=_A_OUT]  # the caller's out (ncf's words there are its third shape parameter's)
    var dst = out_at
    var loop_f32 = op < ST_SPECIAL_COUNT and len(present) > 0 and (arrays_f32 if any_array else scalars_f32)
    var out_f32 = loop_f32
    var out_word = 0
    if dst != 0:
        var given = f5_rank_shape(q, _I_OUT_RANK, _I_OUT_EXTENTS)
        var with_out = shapes.copy()
        with_out.append(given.copy())
        var joint = _broadcast(with_out)
        if not _same(joint, given):
            raise Error("ValueError: non-broadcastable output operand with shape " + _np_shape(given)
                        + " doesn't match the broadcast shape " + _np_shape(joint))
        # (lane w701b: a device tensor's word carries core/device_write.mojo DEVICE_ARRAY_BIT, handed to the compute
        # entry below; only a GPU column is ever given one)
        out_word = q[unsafe_offset=_I_OUT_DTYPE]
        var out_dtype = out_word & ~DEVICE_ARRAY_BIT
        if out_dtype != MEMBER_F64 and out_dtype != MEMBER_F32:
            raise Error("TypeError: " + where + ": out must be a float64 or float32 array (dtype code "
                        + String(out_dtype) + ")")
        result_shape = given^
        out_f32 = out_dtype == MEMBER_F32
    if len(result_shape) > TAILS_RANK_MAX:
        raise Error("ValueError: " + where + ": the result has " + String(len(result_shape))
                    + " axes; the C interface holds arrays of at most " + String(TAILS_RANK_MAX))
    for j in range(len(present)):  # driver-loop: over the present operands
        var slot = present[j]
        var dtype = q[unsafe_offset=_dtype_at(slot)] & ~DEVICE_ARRAY_BIT
        if loop_f32 and len(shapes[j]) == 0 and dtype != MEMBER_F32:
            # a Python number in a float32 loop is cast to float32 first, as NumPy casts it (round to nearest even):
            # its one word goes in the plan (the operand reads no memory), a lent one is rounded by the run, on the device
            if (lent >> slot) & 1 != 0:
                lent |= 1 << (LENT_RECAST + slot)
                _put_operand(plan, slot, shapes[j], MEMBER_F32, result_shape)
                continue
            var w = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=slot])[unsafe_offset=0]
            var at = TP_OPS + slot * TP_OP_WORDS
            plan[at + TP_MODE] = UInt64(TM_ABSENT)
            plan[at + TP_DTYPE] = UInt64(TD_F64)
            plan[at + TP_COUNT] = UInt64(1)
            plan[at + TP_DEFAULT] = f32_to_f64_bits(UInt64(f64_to_f32_bits(w)))
            continue
        _put_operand(plan, slot, shapes[j], dtype, result_shape)
    if fourth:
        put_fourth(plan, a[unsafe_offset=_A_FOURTH], q[unsafe_offset=_I_FOURTH_DTYPE], shapes[len(shapes) - 1], result_shape)
    elif dist == ST_POISSON_BINOM:
        put_batch(plan, batch, result_shape)
    var n = f5_count(result_shape)
    plan[TP_N] = UInt64(n)
    plan[TP_RANK] = UInt64(len(result_shape))
    for d in range(len(result_shape)):  # driver-loop: over the result's axes
        plan[TP_EXT + d] = UInt64(result_shape[d])
    plan[TP_OUT_F32] = UInt64(1 if out_f32 else 0)
    var fields = List[ResultArray]()
    # (a call with a lent operand answers where that lies: the field is made with the run)
    var there = lent != 0 and dst == 0 and n > 0
    if dst == 0 and not there:
        fields.append(f5_field(String("result"), MEMBER_F32 if out_f32 else MEMBER_F64, result_shape, False))
        dst = f5_addr(fields[0])
    if n > 0:
        var addresses: List[Int] = [Int(plan.unsafe_ptr()), a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5] if third else 0, dst]
        var ints: List[Int] = [n, out_word, lent]
        if there:
            fields.append(_made_there(op, compute, addresses, ints, MEMBER_F32 if out_f32 else MEMBER_F64, result_shape))
        else:
            _ = native_descriptor_call(compute, op, addresses, ints, List[Float64]())
    _ = len(plan)  # read by the compute entry through its address: named again past the call
    if out_at != 0:
        return 0
    var handle_at = List[Int](length=1, fill=0)
    f5_mint(fields^, Int(handle_at.unsafe_ptr()))
    return handle_at[0]


def _land_kept_there(op: Int, a: F5IntPtr, q: F5IntPtr, mut addresses: List[Int], mut ints: List[Int], mask: List[Int],
                     bits: Int, compute: NativeDescriptorCall) raises:
    """`_run_where` with an `out` and an operand that lies on the device: the call into device words of its own shaped as
    `out`, landed from there (nothing but the mask, and an `out` in host memory, crosses). `addresses` and `ints` the call's
    own copy of the request."""
    var word = q[unsafe_offset=_I_OUT_DTYPE]
    var dtype = word & ~DEVICE_ARRAY_BIT
    var dims = f5_rank_shape(q, _I_OUT_RANK, _I_OUT_EXTENTS)
    var item = 4 if dtype == MEMBER_F32 else 8
    var both: List[List[Int]] = [dims.copy(), mask.copy()]
    var shape = _broadcast(both)
    if not _same(shape, dims):
        raise Error("ValueError: non-broadcastable output operand with shape " + _np_shape(dims)
                    + " doesn't match the broadcast shape " + _np_shape(shape))
    var made = LentAnswers(True)
    var src = made.alloc(f5_count(dims) * item)
    addresses[_A_OUT] = src
    ints[_I_OUT_DTYPE] = dtype | DEVICE_ARRAY_BIT
    _ = _run(op, F5IntPtr(unsafe_from_address=Int(addresses.unsafe_ptr())),
             F5IntPtr(unsafe_from_address=Int(ints.unsafe_ptr())), compute)
    _ = len(addresses)  # read through their addresses by the call
    _ = len(ints)
    var plan = where_plan(dims, mask, shape, item, True)
    var request: List[Int] = [Int(plan.unsafe_ptr()), src, bits, 0, 0, 0, 0, a[unsafe_offset=_A_OUT]]
    var words: List[Int] = [f5_count(shape), word, 1]
    _ = native_descriptor_call(compute, TAILS_WHERE_OPERATION, request, words, List[Float64]())
    _ = len(plan)
    made.release()


def _run_where(op: Int, a: F5IntPtr, q: F5IntPtr, compute: NativeDescriptorCall) raises -> Int:
    """A special function with `where` (lane w844; its words are the fourth shape's, which no special function has): the call
    without it, into words of its own shaped as `out` where one is given, landed through the mask by the column's compute
    entry (core/ufunc_where.mojo) in `out` or in a new RESULT."""
    var addresses = List[Int](capacity=SPECIAL_TAILS_ADDRESSES)
    var ints = List[Int](capacity=SPECIAL_TAILS_INTS)
    for k in range(SPECIAL_TAILS_ADDRESSES):  # small-loop(the request's addresses)
        addresses.append(0 if k == _A_FOURTH else a[unsafe_offset=k])
    for k in range(SPECIAL_TAILS_INTS):  # small-loop(the request's ints)
        ints.append(q[unsafe_offset=k])
    var mask = f5_rank_shape(q, _I_FOURTH_RANK, _I_FOURTH_EXTENTS)
    var one = List[UInt8]()
    var bits = where_bits(a[unsafe_offset=_A_FOURTH], q[unsafe_offset=_I_FOURTH_DTYPE], len(mask), one)
    var out_word = 0
    var held = List[UInt8]()
    var fields = List[ResultArray]()
    var handle = 0
    var there = False  # an operand lies on the device, and so does the answer (core/lent_operand.mojo)
    try:
        var src: Int
        var dst: Int
        var dims: List[Int]
        var dtype: Int
        var shapes = List[List[Int]]()
        var keep = a[unsafe_offset=_A_OUT] != 0
        for k in range(_arity(op)):  # small-loop(the operands: at most three)
            if on_device(q[unsafe_offset=_dtype_at(k)]):
                there = True
        if there and keep:
            _land_kept_there(op, a, q, addresses, ints, mask, bits, compute)
            _ = len(one)  # read through its address by the compute entry
            return 0
        if keep:
            out_word = q[unsafe_offset=_I_OUT_DTYPE]
            dtype = out_word & ~DEVICE_ARRAY_BIT
            dims = f5_rank_shape(q, _I_OUT_RANK, _I_OUT_EXTENTS)
            held = List[UInt8](unsafe_uninit_length=f5_count(dims) * (4 if dtype == MEMBER_F32 else 8) + 8)
            src = Int(held.unsafe_ptr())
            addresses[_A_OUT] = src
            ints[_I_OUT_DTYPE] = dtype
            handle = _run(op, F5IntPtr(unsafe_from_address=Int(addresses.unsafe_ptr())),
                          F5IntPtr(unsafe_from_address=Int(ints.unsafe_ptr())), compute)
            dst = a[unsafe_offset=_A_OUT]
        else:
            handle = _run(op, F5IntPtr(unsafe_from_address=Int(addresses.unsafe_ptr())),
                          F5IntPtr(unsafe_from_address=Int(ints.unsafe_ptr())), compute)
            ref made = result_at(handle)[].arrays[0]
            there = made.on_device()  # (an answer of no element is a host field)
            dtype = made.dtype & ~DEVICE_ARRAY_BIT
            dims = made.shape.copy()
            if made.rank == 1 or made.rank == 2:
                dims.append(made.rows)
                if made.rank == 2:
                    dims.append(made.cols)
            src = made.device_word(0) if there else f5_addr(made)
            dst = 0
        shapes.append(dims.copy())
        shapes.append(mask.copy())
        var shape = _broadcast(shapes)
        if keep and not _same(shape, dims):
            raise Error("ValueError: non-broadcastable output operand with shape " + _np_shape(dims)
                        + " doesn't match the broadcast shape " + _np_shape(shape))
        if not keep and not there:
            fields.append(f5_field(String("result"), dtype, shape, False))
            dst = f5_addr(fields[0])
        var plan = where_plan(dims, mask, shape, 4 if dtype == MEMBER_F32 else 8, keep)
        var request: List[Int] = [Int(plan.unsafe_ptr()), src, bits, 0, 0, 0, 0, dst]
        var words: List[Int] = [f5_count(shape), out_word, 1 if there else 0]
        if there:
            fields.append(_made_there(TAILS_WHERE_OPERATION, compute, request, words, dtype, shape))
        else:
            _ = native_descriptor_call(compute, TAILS_WHERE_OPERATION, request, words, List[Float64]())
        _ = len(plan)  # read through their addresses by the compute entry
        _ = len(one)
        _ = len(held)
        _ = len(addresses)
        _ = len(ints)
    except problem:
        result_release(handle)
        raise problem^
    result_release(handle)
    if len(fields) == 0:
        return 0
    var handle_at = List[Int](length=1, fill=0)
    f5_mint(fields^, Int(handle_at.unsafe_ptr()))
    return handle_at[0]


def special_tails_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if not tails_op_known(operation):
            raise Error("RuntimeError: mojolearn.special tails entry: unknown operation " + String(operation))
        if (na != SPECIAL_TAILS_ADDRESSES or np != SPECIAL_TAILS_INTS or nf != SPECIAL_TAILS_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: mojolearn.special tails entry: the request layout differs")
        var a = F5IntPtr(unsafe_from_address=aa)
        var q = F5IntPtr(unsafe_from_address=pp)
        if not a[unsafe_offset=_A_COMPUTE]:
            raise Error("RuntimeError: mojolearn.special tails entry: no compute entry on this column")
        var compute = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_COMPUTE])[unsafe_offset=0]
        var masked = operation < ST_SPECIAL_COUNT and a[unsafe_offset=_A_FOURTH] != 0
        var handle = _run_where(operation, a, q, compute) if masked else _run(operation, a, q, compute)
        F5IntPtr(unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
