# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTIONS' SUMMARIES' ENTRY (lane w705b, 2026-12-23; docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md T9):
`mojolearn.stats.distributions.v1`, one `NativeDescriptorCall` for scipy.stats.<d>'s mean, var, std, median, support,
interval, stats, moment, entropy, expect and rvs (core/schema/functions/stats_<d>_summary.json, d norm, t, chi2, f, beta,
gamma): the methods of SciPy's frozen object that are no density, tail or quantile (those: core/special_tails_entry.mojo,
whose broadcasting and operand plan this entry uses). The formulas: core/stats_dist_eval.mojo. Lane w731: mean, var, std
and stats of the discrete binom, bernoulli, poisson, geom, nbinom, hypergeom and randint (operand 4 is hypergeom's N).
Lane w745: the 36 further continuous distributions, expon .. johnsonsb (operand 5 is ncf's nc); their formulas
core/contin_moments.mojo. Lane w803: 56 more, alpha .. wrapcauchy (core/law_moments_maps.mojo; operand 5 the third shape of
genexpon and truncweibull_min), and the discrete betabinom .. zipfian (operand 4 a third shape).

THE OPERATIONS: DM_STRIDE d + m (d special_tails_eval's distribution codes, m DM_*).
THE REQUEST (borrowed until return):
  addresses (STATS_DIST_ADDRESSES): 0 the method's own array (interval's confidence, moment's order, expect's lb),
            1, 2 the shape parameters, 3 loc, 4 scale (0: absent), 5 ncf's nc, 6 stats' moments text or rvs' size
            (float64 lengths; 0: None), 7 the column's compute entry (the route row's companion), 8 expect's ub
  ints (STATS_DIST_INTS): 0 .. 5 the operands' ranks, 6 + 8 k operand k's extents, 54 + k its dtype word, 60 the text's
            bytes or the size's length, 61 expect's conditional, 62 rvs' seed, 63 1 when rvs' random_state is given (0:
            None), 64 the rank of expect's ub, 65 .. 72 its extents, 73 its dtype word, 74 expect's function (0 x, 1 x^2,
            2 log x)
  floats    none
THE RESULT WORD: the RESULT handle this entry mints: `result`, or support's and interval's `low`, `high`, or stats'
`mean`, `variance`, `skewness`, `kurtosis`, those the letters of `moments` name.

THE REFERENCE: SciPy 1.18's rv_continuous. Every array argument broadcasts (SciPy's moment, expect and their order, lb
and ub are scalars: here the order is one number, lb and ub broadcast too); float64 answers. expect integrates the
function SciPy defaults to, x itself, or x^2 or log x by name: a callable is refused by the schema.
rvs draws from this library's counter-based stream (one 52-bit uniform a draw, inverted): one seed gives the same draws
on every device; None is the fixed seed of core/seed_none.mojo (SciPy's None draws a new seed); a RandomStream gives the
seed its next draw gives
(core/seed_stream.mojo). Refusals in SciPy's words: a confidence outside [0, 1], an order that is no non-negative
integer, a shape or scale outside its domain for rvs (a scale of 0 draws loc), a size the parameters do not broadcast to.
Elsewhere an element outside the domain is NaN.

Care: once per public call: the shapes, the plan's words, one allocation and one compute call per answered array; the
admission reads only the parameters SciPy checks (`_count_bad`, chunked across the cores), the elements' work is the
compute entry's. No state, no global. AN OPERAND THAT LIES ON THE DEVICE is read there and the answers made there
(core/lent_operand.mojo), every one of them (lane w1279): what is checked by value before the run (interval's confidence, moment's
order, rvs' scale and shape parameters) is checked there by the host's own rules (core/dist_admit.mojo) and the law's own domain
(`_outside_there`), and what stands in the plan (a fourth shape, poisson_binom's lists) is put into the device's plan there.
"""
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.d64_words import dw
from core.dist_admit import (
    CHECK_CONFIDENCE, CHECK_COUNTED, CHECK_DF, CHECK_FINITE, CHECK_NUMBER, CHECK_ORDER, CHECK_RULES, CHECK_SCALE, CHECK_SHAPE,
    CHECK_UNIT, DIST_ORDER_MAX, RuleRuns, order_fault, rule_broken,
)
from core.host_parallel import host_parallelize
from core.device_lent import LENT_NAN, LentAnswers, lent_marks
from core.lent_operand import LENT_BEYOND, lent_bit
from core.session_context import sequence_ctx
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_call
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.result_store import ResultArray
from core.fn_entry_kit import fn_text
from core.fn_f5_shared import F5IntPtr, f5_rank_shape, f5_count, f5_field, f5_addr, f5_mint
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.special_tails_entry import (
    _dist_name, _shape_count, _shape_in_scale, _third_shape, put_batch, put_fourth, put_probabilities,
)
from core.tails_operands import _broadcast, _np_shape, _put_operand
from core.law_codes import ST_DISC_MORE, ST_DIST_ROOM, ST_LEVY_STABLE, ST_MORE, ST_POISSON_BINOM, ST_T
from core.law_kinds import dist_discrete, dist_fourth, dist_third
from core.law_table import LawTable
from core.special_tails_eval import plan_fourth
from core.tails_ops import ST_DIST_BASE
from core.words_up import TailsP
from core.tails_plan import (
    _operand, TAILS_OPERANDS, TAILS_PLAN_WORDS, TAILS_RANK_MAX, TP_N, TP_RANK, TP_EXT, TP_OPS, TP_OP_WORDS, TP_MODE,
    TP_DEFAULT, TP_C0, TP_C1, TP_FLAG, TP_SEED, TP_BEYOND, TM_ABSENT,
)
from core.contin_d64 import (  # lane w745: the rows whose shape parameters have a domain of their own
    CONT_COUNT, CONT_GENEXTREME, CONT_GENPARETO, CONT_JOHNSONSB, CONT_JOHNSONSU, CONT_NCF, CONT_NCT, CONT_NCX2, CONT_SKEWNORM,
    CONT_TRIANG, CONT_TRUNCNORM, CONT_VONMISES,
)
from core.stats_dist_words import (
    DK_STRIDE, DK_MEAN, DK_VAR, DK_STD, DK_SKEW, DK_KURT, DK_MOMENT, DK_ENTROPY, DK_EXPECT, DK_EXPECT_LOG,
    DK_EXPECT_SQUARE, DK_QUANTILE, DK_RVS,
)
from core.tails_request import request_words

comptime STATS_DIST_ABI = "mojolearn.stats.distributions.v1"
#: (lane w822) the same entry, request and operation codes for the laws of the further two ranges (core/law_ranges.mojo)
comptime STATS_DIST_FURTHER_ABI = "mojolearn.stats.distributions.further.v1"
comptime STATS_DIST_LAST_ABI = "mojolearn.stats.distributions.last.v1"
#: the public operations are DM_STRIDE d + m
comptime DM_STRIDE = 16
comptime DM_MEAN = 0
comptime DM_VAR = 1
comptime DM_STD = 2
comptime DM_MEDIAN = 3
comptime DM_SUPPORT = 4
comptime DM_INTERVAL = 5
comptime DM_STATS = 6
comptime DM_MOMENT = 7
comptime DM_ENTROPY = 8
comptime DM_EXPECT = 9
comptime DM_RVS = 10
comptime DM_COUNT = 11
#: one past the largest operation code (a limit, not a dense count: DM_STRIDE d + m)
#: of the codes' room (lane w1434): the loops that hold the laws refuse a code they have none for
comptime DM_CODE_LIMIT = DM_STRIDE * (ST_DIST_ROOM - 1) + DM_COUNT
comptime STATS_DIST_OPERATION_COUNT = DM_CODE_LIMIT
#: The operation list a tool reads (code, public name, the float word's parameter). A comment: core/special_tails_entry.mojo's note.
# comptime STATS_DIST_OPERATIONS = "0 norm.mean -;1 norm.var -;2 norm.std -;3 norm.median -;4 norm.support -;5 norm.interval -;6 norm.stats -;7 norm.moment -;8 norm.entropy -;9 norm.expect -;10 norm.rvs -;16 t.mean -;17 t.var -;18 t.std -;19 t.median -;20 t.support -;21 t.interval -;22 t.stats -;23 t.moment -;24 t.entropy -;25 t.expect -;26 t.rvs -;32 chi2.mean -;33 chi2.var -;34 chi2.std -;35 chi2.median -;36 chi2.support -;37 chi2.interval -;38 chi2.stats -;39 chi2.moment -;40 chi2.entropy -;41 chi2.expect -;42 chi2.rvs -;48 f.mean -;49 f.var -;50 f.std -;51 f.median -;52 f.support -;53 f.interval -;54 f.stats -;55 f.moment -;56 f.entropy -;57 f.expect -;58 f.rvs -;64 beta.mean -;65 beta.var -;66 beta.std -;67 beta.median -;68 beta.support -;69 beta.interval -;70 beta.stats -;71 beta.moment -;72 beta.entropy -;73 beta.expect -;74 beta.rvs -;80 gamma.mean -;81 gamma.var -;82 gamma.std -;83 gamma.median -;84 gamma.support -;85 gamma.interval -;86 gamma.stats -;87 gamma.moment -;88 gamma.entropy -;89 gamma.expect -;90 gamma.rvs -;96 binom.mean -;97 binom.var -;98 binom.std -;102 binom.stats -;112 bernoulli.mean -;113 bernoulli.var -;114 bernoulli.std -;118 bernoulli.stats -;128 poisson.mean -;129 poisson.var -;130 poisson.std -;134 poisson.stats -;144 geom.mean -;145 geom.var -;146 geom.std -;150 geom.stats -;160 nbinom.mean -;161 nbinom.var -;162 nbinom.std -;166 nbinom.stats -;176 hypergeom.mean -;177 hypergeom.var -;178 hypergeom.std -;182 hypergeom.stats -;192 randint.mean -;193 randint.var -;194 randint.std -;198 randint.stats -;208 expon.mean -;209 expon.var -;210 expon.std -;211 expon.median -;212 expon.support -;213 expon.interval -;214 expon.stats -;215 expon.moment -;216 expon.entropy -;217 expon.expect -;218 expon.rvs -;224 lognorm.mean -;225 lognorm.var -;226 lognorm.std -;227 lognorm.median -;228 lognorm.support -;229 lognorm.interval -;230 lognorm.stats -;231 lognorm.moment -;232 lognorm.entropy -;233 lognorm.expect -;234 lognorm.rvs -;240 uniform.mean -;241 uniform.var -;242 uniform.std -;243 uniform.median -;244 uniform.support -;245 uniform.interval -;246 uniform.stats -;247 uniform.moment -;248 uniform.entropy -;249 uniform.expect -;250 uniform.rvs -;256 weibull_min.mean -;257 weibull_min.var -;258 weibull_min.std -;259 weibull_min.median -;260 weibull_min.support -;261 weibull_min.interval -;262 weibull_min.stats -;263 weibull_min.moment -;264 weibull_min.entropy -;265 weibull_min.expect -;266 weibull_min.rvs -;272 weibull_max.mean -;273 weibull_max.var -;274 weibull_max.std -;275 weibull_max.median -;276 weibull_max.support -;277 weibull_max.interval -;278 weibull_max.stats -;279 weibull_max.moment -;280 weibull_max.entropy -;281 weibull_max.expect -;282 weibull_max.rvs -;288 cauchy.mean -;289 cauchy.var -;290 cauchy.std -;291 cauchy.median -;292 cauchy.support -;293 cauchy.interval -;294 cauchy.stats -;295 cauchy.moment -;296 cauchy.entropy -;297 cauchy.expect -;298 cauchy.rvs -;304 logistic.mean -;305 logistic.var -;306 logistic.std -;307 logistic.median -;308 logistic.support -;309 logistic.interval -;310 logistic.stats -;311 logistic.moment -;312 logistic.entropy -;313 logistic.expect -;314 logistic.rvs -;320 laplace.mean -;321 laplace.var -;322 laplace.std -;323 laplace.median -;324 laplace.support -;325 laplace.interval -;326 laplace.stats -;327 laplace.moment -;328 laplace.entropy -;329 laplace.expect -;330 laplace.rvs -;336 gumbel_r.mean -;337 gumbel_r.var -;338 gumbel_r.std -;339 gumbel_r.median -;340 gumbel_r.support -;341 gumbel_r.interval -;342 gumbel_r.stats -;343 gumbel_r.moment -;344 gumbel_r.entropy -;345 gumbel_r.expect -;346 gumbel_r.rvs -;352 gumbel_l.mean -;353 gumbel_l.var -;354 gumbel_l.std -;355 gumbel_l.median -;356 gumbel_l.support -;357 gumbel_l.interval -;358 gumbel_l.stats -;359 gumbel_l.moment -;360 gumbel_l.entropy -;361 gumbel_l.expect -;362 gumbel_l.rvs -;368 genextreme.mean -;369 genextreme.var -;370 genextreme.std -;371 genextreme.median -;372 genextreme.support -;373 genextreme.interval -;374 genextreme.stats -;375 genextreme.moment -;376 genextreme.entropy -;377 genextreme.expect -;378 genextreme.rvs -;384 pareto.mean -;385 pareto.var -;386 pareto.std -;387 pareto.median -;388 pareto.support -;389 pareto.interval -;390 pareto.stats -;391 pareto.moment -;392 pareto.entropy -;393 pareto.expect -;394 pareto.rvs -;400 genpareto.mean -;401 genpareto.var -;402 genpareto.std -;403 genpareto.median -;404 genpareto.support -;405 genpareto.interval -;406 genpareto.stats -;407 genpareto.moment -;408 genpareto.entropy -;409 genpareto.expect -;410 genpareto.rvs -;416 rayleigh.mean -;417 rayleigh.var -;418 rayleigh.std -;419 rayleigh.median -;420 rayleigh.support -;421 rayleigh.interval -;422 rayleigh.stats -;423 rayleigh.moment -;424 rayleigh.entropy -;425 rayleigh.expect -;426 rayleigh.rvs -;432 invgamma.mean -;433 invgamma.var -;434 invgamma.std -;435 invgamma.median -;436 invgamma.support -;437 invgamma.interval -;438 invgamma.stats -;439 invgamma.moment -;440 invgamma.entropy -;441 invgamma.expect -;442 invgamma.rvs -;448 invgauss.mean -;449 invgauss.var -;450 invgauss.std -;451 invgauss.median -;452 invgauss.support -;453 invgauss.interval -;454 invgauss.stats -;455 invgauss.moment -;456 invgauss.entropy -;457 invgauss.expect -;458 invgauss.rvs -;464 halfnorm.mean -;465 halfnorm.var -;466 halfnorm.std -;467 halfnorm.median -;468 halfnorm.support -;469 halfnorm.interval -;470 halfnorm.stats -;471 halfnorm.moment -;472 halfnorm.entropy -;473 halfnorm.expect -;474 halfnorm.rvs -;480 halfcauchy.mean -;481 halfcauchy.var -;482 halfcauchy.std -;483 halfcauchy.median -;484 halfcauchy.support -;485 halfcauchy.interval -;486 halfcauchy.stats -;487 halfcauchy.moment -;488 halfcauchy.entropy -;489 halfcauchy.expect -;490 halfcauchy.rvs -;496 truncnorm.mean -;497 truncnorm.var -;498 truncnorm.std -;499 truncnorm.median -;500 truncnorm.support -;501 truncnorm.interval -;502 truncnorm.stats -;503 truncnorm.moment -;504 truncnorm.entropy -;505 truncnorm.expect -;506 truncnorm.rvs -;512 triang.mean -;513 triang.var -;514 triang.std -;515 triang.median -;516 triang.support -;517 triang.interval -;518 triang.stats -;519 triang.moment -;520 triang.entropy -;521 triang.expect -;522 triang.rvs -;528 powerlaw.mean -;529 powerlaw.var -;530 powerlaw.std -;531 powerlaw.median -;532 powerlaw.support -;533 powerlaw.interval -;534 powerlaw.stats -;535 powerlaw.moment -;536 powerlaw.entropy -;537 powerlaw.expect -;538 powerlaw.rvs -;544 loggamma.mean -;545 loggamma.var -;546 loggamma.std -;547 loggamma.median -;548 loggamma.support -;549 loggamma.interval -;550 loggamma.stats -;551 loggamma.moment -;552 loggamma.entropy -;553 loggamma.expect -;554 loggamma.rvs -;560 fisk.mean -;561 fisk.var -;562 fisk.std -;563 fisk.median -;564 fisk.support -;565 fisk.interval -;566 fisk.stats -;567 fisk.moment -;568 fisk.entropy -;569 fisk.expect -;570 fisk.rvs -;576 maxwell.mean -;577 maxwell.var -;578 maxwell.std -;579 maxwell.median -;580 maxwell.support -;581 maxwell.interval -;582 maxwell.stats -;583 maxwell.moment -;584 maxwell.entropy -;585 maxwell.expect -;586 maxwell.rvs -;592 chi.mean -;593 chi.var -;594 chi.std -;595 chi.median -;596 chi.support -;597 chi.interval -;598 chi.stats -;599 chi.moment -;600 chi.entropy -;601 chi.expect -;602 chi.rvs -;608 exponweib.mean -;609 exponweib.var -;610 exponweib.std -;611 exponweib.median -;612 exponweib.support -;613 exponweib.interval -;614 exponweib.stats -;615 exponweib.moment -;616 exponweib.entropy -;617 exponweib.expect -;618 exponweib.rvs -;624 exponpow.mean -;625 exponpow.var -;626 exponpow.std -;627 exponpow.median -;628 exponpow.support -;629 exponpow.interval -;630 exponpow.stats -;631 exponpow.moment -;632 exponpow.entropy -;633 exponpow.expect -;634 exponpow.rvs -;640 gompertz.mean -;641 gompertz.var -;642 gompertz.std -;643 gompertz.median -;644 gompertz.support -;645 gompertz.interval -;646 gompertz.stats -;647 gompertz.moment -;648 gompertz.entropy -;649 gompertz.expect -;650 gompertz.rvs -;656 loglaplace.mean -;657 loglaplace.var -;658 loglaplace.std -;659 loglaplace.median -;660 loglaplace.support -;661 loglaplace.interval -;662 loglaplace.stats -;663 loglaplace.moment -;664 loglaplace.entropy -;665 loglaplace.expect -;666 loglaplace.rvs -;672 vonmises.mean -;673 vonmises.var -;674 vonmises.std -;675 vonmises.median -;676 vonmises.support -;677 vonmises.interval -;678 vonmises.stats -;679 vonmises.moment -;680 vonmises.entropy -;681 vonmises.expect -;682 vonmises.rvs -;688 nct.mean -;689 nct.var -;690 nct.std -;691 nct.median -;692 nct.support -;693 nct.interval -;694 nct.stats -;695 nct.moment -;696 nct.entropy -;697 nct.expect -;698 nct.rvs -;704 ncx2.mean -;705 ncx2.var -;706 ncx2.std -;707 ncx2.median -;708 ncx2.support -;709 ncx2.interval -;710 ncx2.stats -;711 ncx2.moment -;712 ncx2.entropy -;713 ncx2.expect -;714 ncx2.rvs -;720 ncf.mean -;721 ncf.var -;722 ncf.std -;723 ncf.median -;724 ncf.support -;725 ncf.interval -;726 ncf.stats -;727 ncf.moment -;728 ncf.entropy -;729 ncf.expect -;730 ncf.rvs -;736 skewnorm.mean -;737 skewnorm.var -;738 skewnorm.std -;739 skewnorm.median -;740 skewnorm.support -;741 skewnorm.interval -;742 skewnorm.stats -;743 skewnorm.moment -;744 skewnorm.entropy -;745 skewnorm.expect -;746 skewnorm.rvs -;752 johnsonsu.mean -;753 johnsonsu.var -;754 johnsonsu.std -;755 johnsonsu.median -;756 johnsonsu.support -;757 johnsonsu.interval -;758 johnsonsu.stats -;759 johnsonsu.moment -;760 johnsonsu.entropy -;761 johnsonsu.expect -;762 johnsonsu.rvs -;768 johnsonsb.mean -;769 johnsonsb.var -;770 johnsonsb.std -;771 johnsonsb.median -;772 johnsonsb.support -;773 johnsonsb.interval -;774 johnsonsb.stats -;775 johnsonsb.moment -;776 johnsonsb.entropy -;777 johnsonsb.expect -;778 johnsonsb.rvs -;784 alpha.mean -;785 alpha.var -;786 alpha.std -;787 alpha.median -;788 alpha.support -;789 alpha.interval -;790 alpha.stats -;791 alpha.moment -;792 alpha.entropy -;793 alpha.expect -;794 alpha.rvs -;800 anglit.mean -;801 anglit.var -;802 anglit.std -;803 anglit.median -;804 anglit.support -;805 anglit.interval -;806 anglit.stats -;807 anglit.moment -;808 anglit.entropy -;809 anglit.expect -;810 anglit.rvs -;816 arcsine.mean -;817 arcsine.var -;818 arcsine.std -;819 arcsine.median -;820 arcsine.support -;821 arcsine.interval -;822 arcsine.stats -;823 arcsine.moment -;824 arcsine.entropy -;825 arcsine.expect -;826 arcsine.rvs -;832 argus.mean -;833 argus.var -;834 argus.std -;835 argus.median -;836 argus.support -;837 argus.interval -;838 argus.stats -;839 argus.moment -;840 argus.entropy -;841 argus.expect -;842 argus.rvs -;848 betaprime.mean -;849 betaprime.var -;850 betaprime.std -;851 betaprime.median -;852 betaprime.support -;853 betaprime.interval -;854 betaprime.stats -;855 betaprime.moment -;856 betaprime.entropy -;857 betaprime.expect -;858 betaprime.rvs -;864 bradford.mean -;865 bradford.var -;866 bradford.std -;867 bradford.median -;868 bradford.support -;869 bradford.interval -;870 bradford.stats -;871 bradford.moment -;872 bradford.entropy -;873 bradford.expect -;874 bradford.rvs -;880 burr.mean -;881 burr.var -;882 burr.std -;883 burr.median -;884 burr.support -;885 burr.interval -;886 burr.stats -;887 burr.moment -;888 burr.entropy -;889 burr.expect -;890 burr.rvs -;896 burr12.mean -;897 burr12.var -;898 burr12.std -;899 burr12.median -;900 burr12.support -;901 burr12.interval -;902 burr12.stats -;903 burr12.moment -;904 burr12.entropy -;905 burr12.expect -;906 burr12.rvs -;912 cosine.mean -;913 cosine.var -;914 cosine.std -;915 cosine.median -;916 cosine.support -;917 cosine.interval -;918 cosine.stats -;919 cosine.moment -;920 cosine.entropy -;921 cosine.expect -;922 cosine.rvs -;928 crystalball.mean -;929 crystalball.var -;930 crystalball.std -;931 crystalball.median -;932 crystalball.support -;933 crystalball.interval -;934 crystalball.stats -;935 crystalball.moment -;936 crystalball.entropy -;937 crystalball.expect -;938 crystalball.rvs -;944 dgamma.mean -;945 dgamma.var -;946 dgamma.std -;947 dgamma.median -;948 dgamma.support -;949 dgamma.interval -;950 dgamma.stats -;951 dgamma.moment -;952 dgamma.entropy -;953 dgamma.expect -;954 dgamma.rvs -;960 dweibull.mean -;961 dweibull.var -;962 dweibull.std -;963 dweibull.median -;964 dweibull.support -;965 dweibull.interval -;966 dweibull.stats -;967 dweibull.moment -;968 dweibull.entropy -;969 dweibull.expect -;970 dweibull.rvs -;976 erlang.mean -;977 erlang.var -;978 erlang.std -;979 erlang.median -;980 erlang.support -;981 erlang.interval -;982 erlang.stats -;983 erlang.moment -;984 erlang.entropy -;985 erlang.expect -;986 erlang.rvs -;992 exponnorm.mean -;993 exponnorm.var -;994 exponnorm.std -;995 exponnorm.median -;996 exponnorm.support -;997 exponnorm.interval -;998 exponnorm.stats -;999 exponnorm.moment -;1000 exponnorm.entropy -;1001 exponnorm.expect -;1002 exponnorm.rvs -;1008 fatiguelife.mean -;1009 fatiguelife.var -;1010 fatiguelife.std -;1011 fatiguelife.median -;1012 fatiguelife.support -;1013 fatiguelife.interval -;1014 fatiguelife.stats -;1015 fatiguelife.moment -;1016 fatiguelife.entropy -;1017 fatiguelife.expect -;1018 fatiguelife.rvs -;1024 foldcauchy.mean -;1025 foldcauchy.var -;1026 foldcauchy.std -;1027 foldcauchy.median -;1028 foldcauchy.support -;1029 foldcauchy.interval -;1030 foldcauchy.stats -;1031 foldcauchy.moment -;1032 foldcauchy.entropy -;1033 foldcauchy.expect -;1034 foldcauchy.rvs -;1040 foldnorm.mean -;1041 foldnorm.var -;1042 foldnorm.std -;1043 foldnorm.median -;1044 foldnorm.support -;1045 foldnorm.interval -;1046 foldnorm.stats -;1047 foldnorm.moment -;1048 foldnorm.entropy -;1049 foldnorm.expect -;1050 foldnorm.rvs -;1056 genexpon.mean -;1057 genexpon.var -;1058 genexpon.std -;1059 genexpon.median -;1060 genexpon.support -;1061 genexpon.interval -;1062 genexpon.stats -;1063 genexpon.moment -;1064 genexpon.entropy -;1065 genexpon.expect -;1066 genexpon.rvs -;1072 gengamma.mean -;1073 gengamma.var -;1074 gengamma.std -;1075 gengamma.median -;1076 gengamma.support -;1077 gengamma.interval -;1078 gengamma.stats -;1079 gengamma.moment -;1080 gengamma.entropy -;1081 gengamma.expect -;1082 gengamma.rvs -;1088 genhalflogistic.mean -;1089 genhalflogistic.var -;1090 genhalflogistic.std -;1091 genhalflogistic.median -;1092 genhalflogistic.support -;1093 genhalflogistic.interval -;1094 genhalflogistic.stats -;1095 genhalflogistic.moment -;1096 genhalflogistic.entropy -;1097 genhalflogistic.expect -;1098 genhalflogistic.rvs -;1104 genlogistic.mean -;1105 genlogistic.var -;1106 genlogistic.std -;1107 genlogistic.median -;1108 genlogistic.support -;1109 genlogistic.interval -;1110 genlogistic.stats -;1111 genlogistic.moment -;1112 genlogistic.entropy -;1113 genlogistic.expect -;1114 genlogistic.rvs -;1120 gennorm.mean -;1121 gennorm.var -;1122 gennorm.std -;1123 gennorm.median -;1124 gennorm.support -;1125 gennorm.interval -;1126 gennorm.stats -;1127 gennorm.moment -;1128 gennorm.entropy -;1129 gennorm.expect -;1130 gennorm.rvs -;1136 gibrat.mean -;1137 gibrat.var -;1138 gibrat.std -;1139 gibrat.median -;1140 gibrat.support -;1141 gibrat.interval -;1142 gibrat.stats -;1143 gibrat.moment -;1144 gibrat.entropy -;1145 gibrat.expect -;1146 gibrat.rvs -;1152 halfgennorm.mean -;1153 halfgennorm.var -;1154 halfgennorm.std -;1155 halfgennorm.median -;1156 halfgennorm.support -;1157 halfgennorm.interval -;1158 halfgennorm.stats -;1159 halfgennorm.moment -;1160 halfgennorm.entropy -;1161 halfgennorm.expect -;1162 halfgennorm.rvs -;1168 halflogistic.mean -;1169 halflogistic.var -;1170 halflogistic.std -;1171 halflogistic.median -;1172 halflogistic.support -;1173 halflogistic.interval -;1174 halflogistic.stats -;1175 halflogistic.moment -;1176 halflogistic.entropy -;1177 halflogistic.expect -;1178 halflogistic.rvs -;1184 hypsecant.mean -;1185 hypsecant.var -;1186 hypsecant.std -;1187 hypsecant.median -;1188 hypsecant.support -;1189 hypsecant.interval -;1190 hypsecant.stats -;1191 hypsecant.moment -;1192 hypsecant.entropy -;1193 hypsecant.expect -;1194 hypsecant.rvs -;1200 invweibull.mean -;1201 invweibull.var -;1202 invweibull.std -;1203 invweibull.median -;1204 invweibull.support -;1205 invweibull.interval -;1206 invweibull.stats -;1207 invweibull.moment -;1208 invweibull.entropy -;1209 invweibull.expect -;1210 invweibull.rvs -;1216 jf_skew_t.mean -;1217 jf_skew_t.var -;1218 jf_skew_t.std -;1219 jf_skew_t.median -;1220 jf_skew_t.support -;1221 jf_skew_t.interval -;1222 jf_skew_t.stats -;1223 jf_skew_t.moment -;1224 jf_skew_t.entropy -;1225 jf_skew_t.expect -;1226 jf_skew_t.rvs -;1232 kappa3.mean -;1233 kappa3.var -;1234 kappa3.std -;1235 kappa3.median -;1236 kappa3.support -;1237 kappa3.interval -;1238 kappa3.stats -;1239 kappa3.moment -;1240 kappa3.entropy -;1241 kappa3.expect -;1242 kappa3.rvs -;1248 kappa4.mean -;1249 kappa4.var -;1250 kappa4.std -;1251 kappa4.median -;1252 kappa4.support -;1253 kappa4.interval -;1254 kappa4.stats -;1255 kappa4.moment -;1256 kappa4.entropy -;1257 kappa4.expect -;1258 kappa4.rvs -;1264 kstwobign.mean -;1265 kstwobign.var -;1266 kstwobign.std -;1267 kstwobign.median -;1268 kstwobign.support -;1269 kstwobign.interval -;1270 kstwobign.stats -;1271 kstwobign.moment -;1272 kstwobign.entropy -;1273 kstwobign.expect -;1274 kstwobign.rvs -;1280 laplace_asymmetric.mean -;1281 laplace_asymmetric.var -;1282 laplace_asymmetric.std -;1283 laplace_asymmetric.median -;1284 laplace_asymmetric.support -;1285 laplace_asymmetric.interval -;1286 laplace_asymmetric.stats -;1287 laplace_asymmetric.moment -;1288 laplace_asymmetric.entropy -;1289 laplace_asymmetric.expect -;1290 laplace_asymmetric.rvs -;1296 levy.mean -;1297 levy.var -;1298 levy.std -;1299 levy.median -;1300 levy.support -;1301 levy.interval -;1302 levy.stats -;1303 levy.moment -;1304 levy.entropy -;1305 levy.expect -;1306 levy.rvs -;1312 levy_l.mean -;1313 levy_l.var -;1314 levy_l.std -;1315 levy_l.median -;1316 levy_l.support -;1317 levy_l.interval -;1318 levy_l.stats -;1319 levy_l.moment -;1320 levy_l.entropy -;1321 levy_l.expect -;1322 levy_l.rvs -;1328 loguniform.mean -;1329 loguniform.var -;1330 loguniform.std -;1331 loguniform.median -;1332 loguniform.support -;1333 loguniform.interval -;1334 loguniform.stats -;1335 loguniform.moment -;1336 loguniform.entropy -;1337 loguniform.expect -;1338 loguniform.rvs -;1344 lomax.mean -;1345 lomax.var -;1346 lomax.std -;1347 lomax.median -;1348 lomax.support -;1349 lomax.interval -;1350 lomax.stats -;1351 lomax.moment -;1352 lomax.entropy -;1353 lomax.expect -;1354 lomax.rvs -;1360 mielke.mean -;1361 mielke.var -;1362 mielke.std -;1363 mielke.median -;1364 mielke.support -;1365 mielke.interval -;1366 mielke.stats -;1367 mielke.moment -;1368 mielke.entropy -;1369 mielke.expect -;1370 mielke.rvs -;1376 moyal.mean -;1377 moyal.var -;1378 moyal.std -;1379 moyal.median -;1380 moyal.support -;1381 moyal.interval -;1382 moyal.stats -;1383 moyal.moment -;1384 moyal.entropy -;1385 moyal.expect -;1386 moyal.rvs -;1392 nakagami.mean -;1393 nakagami.var -;1394 nakagami.std -;1395 nakagami.median -;1396 nakagami.support -;1397 nakagami.interval -;1398 nakagami.stats -;1399 nakagami.moment -;1400 nakagami.entropy -;1401 nakagami.expect -;1402 nakagami.rvs -;1408 pearson3.mean -;1409 pearson3.var -;1410 pearson3.std -;1411 pearson3.median -;1412 pearson3.support -;1413 pearson3.interval -;1414 pearson3.stats -;1415 pearson3.moment -;1416 pearson3.entropy -;1417 pearson3.expect -;1418 pearson3.rvs -;1424 powerlognorm.mean -;1425 powerlognorm.var -;1426 powerlognorm.std -;1427 powerlognorm.median -;1428 powerlognorm.support -;1429 powerlognorm.interval -;1430 powerlognorm.stats -;1431 powerlognorm.moment -;1432 powerlognorm.entropy -;1433 powerlognorm.expect -;1434 powerlognorm.rvs -;1440 powernorm.mean -;1441 powernorm.var -;1442 powernorm.std -;1443 powernorm.median -;1444 powernorm.support -;1445 powernorm.interval -;1446 powernorm.stats -;1447 powernorm.moment -;1448 powernorm.entropy -;1449 powernorm.expect -;1450 powernorm.rvs -;1456 rdist.mean -;1457 rdist.var -;1458 rdist.std -;1459 rdist.median -;1460 rdist.support -;1461 rdist.interval -;1462 rdist.stats -;1463 rdist.moment -;1464 rdist.entropy -;1465 rdist.expect -;1466 rdist.rvs -;1472 recipinvgauss.mean -;1473 recipinvgauss.var -;1474 recipinvgauss.std -;1475 recipinvgauss.median -;1476 recipinvgauss.support -;1477 recipinvgauss.interval -;1478 recipinvgauss.stats -;1479 recipinvgauss.moment -;1480 recipinvgauss.entropy -;1481 recipinvgauss.expect -;1482 recipinvgauss.rvs -;1488 rel_breitwigner.mean -;1489 rel_breitwigner.var -;1490 rel_breitwigner.std -;1491 rel_breitwigner.median -;1492 rel_breitwigner.support -;1493 rel_breitwigner.interval -;1494 rel_breitwigner.stats -;1495 rel_breitwigner.moment -;1496 rel_breitwigner.entropy -;1497 rel_breitwigner.expect -;1498 rel_breitwigner.rvs -;1504 rice.mean -;1505 rice.var -;1506 rice.std -;1507 rice.median -;1508 rice.support -;1509 rice.interval -;1510 rice.stats -;1511 rice.moment -;1512 rice.entropy -;1513 rice.expect -;1514 rice.rvs -;1520 semicircular.mean -;1521 semicircular.var -;1522 semicircular.std -;1523 semicircular.median -;1524 semicircular.support -;1525 semicircular.interval -;1526 semicircular.stats -;1527 semicircular.moment -;1528 semicircular.entropy -;1529 semicircular.expect -;1530 semicircular.rvs -;1536 skewcauchy.mean -;1537 skewcauchy.var -;1538 skewcauchy.std -;1539 skewcauchy.median -;1540 skewcauchy.support -;1541 skewcauchy.interval -;1542 skewcauchy.stats -;1543 skewcauchy.moment -;1544 skewcauchy.entropy -;1545 skewcauchy.expect -;1546 skewcauchy.rvs -;1552 trapezoid.mean -;1553 trapezoid.var -;1554 trapezoid.std -;1555 trapezoid.median -;1556 trapezoid.support -;1557 trapezoid.interval -;1558 trapezoid.stats -;1559 trapezoid.moment -;1560 trapezoid.entropy -;1561 trapezoid.expect -;1562 trapezoid.rvs -;1568 truncexpon.mean -;1569 truncexpon.var -;1570 truncexpon.std -;1571 truncexpon.median -;1572 truncexpon.support -;1573 truncexpon.interval -;1574 truncexpon.stats -;1575 truncexpon.moment -;1576 truncexpon.entropy -;1577 truncexpon.expect -;1578 truncexpon.rvs -;1584 truncpareto.mean -;1585 truncpareto.var -;1586 truncpareto.std -;1587 truncpareto.median -;1588 truncpareto.support -;1589 truncpareto.interval -;1590 truncpareto.stats -;1591 truncpareto.moment -;1592 truncpareto.entropy -;1593 truncpareto.expect -;1594 truncpareto.rvs -;1600 truncweibull_min.mean -;1601 truncweibull_min.var -;1602 truncweibull_min.std -;1603 truncweibull_min.median -;1604 truncweibull_min.support -;1605 truncweibull_min.interval -;1606 truncweibull_min.stats -;1607 truncweibull_min.moment -;1608 truncweibull_min.entropy -;1609 truncweibull_min.expect -;1610 truncweibull_min.rvs -;1616 tukeylambda.mean -;1617 tukeylambda.var -;1618 tukeylambda.std -;1619 tukeylambda.median -;1620 tukeylambda.support -;1621 tukeylambda.interval -;1622 tukeylambda.stats -;1623 tukeylambda.moment -;1624 tukeylambda.entropy -;1625 tukeylambda.expect -;1626 tukeylambda.rvs -;1632 vonmises_line.mean -;1633 vonmises_line.var -;1634 vonmises_line.std -;1635 vonmises_line.median -;1636 vonmises_line.support -;1637 vonmises_line.interval -;1638 vonmises_line.stats -;1639 vonmises_line.moment -;1640 vonmises_line.entropy -;1641 vonmises_line.expect -;1642 vonmises_line.rvs -;1648 wald.mean -;1649 wald.var -;1650 wald.std -;1651 wald.median -;1652 wald.support -;1653 wald.interval -;1654 wald.stats -;1655 wald.moment -;1656 wald.entropy -;1657 wald.expect -;1658 wald.rvs -;1664 wrapcauchy.mean -;1665 wrapcauchy.var -;1666 wrapcauchy.std -;1667 wrapcauchy.median -;1668 wrapcauchy.support -;1669 wrapcauchy.interval -;1670 wrapcauchy.stats -;1671 wrapcauchy.moment -;1672 wrapcauchy.entropy -;1673 wrapcauchy.expect -;1674 wrapcauchy.rvs -;1680 betabinom.mean -;1681 betabinom.var -;1682 betabinom.std -;1686 betabinom.stats -;1696 betanbinom.mean -;1697 betanbinom.var -;1698 betanbinom.std -;1702 betanbinom.stats -;1712 boltzmann.mean -;1713 boltzmann.var -;1714 boltzmann.std -;1718 boltzmann.stats -;1728 dlaplace.mean -;1729 dlaplace.var -;1730 dlaplace.std -;1734 dlaplace.stats -;1744 logser.mean -;1745 logser.var -;1746 logser.std -;1750 logser.stats -;1760 nhypergeom.mean -;1761 nhypergeom.var -;1762 nhypergeom.std -;1766 nhypergeom.stats -;1776 planck.mean -;1777 planck.var -;1778 planck.std -;1782 planck.stats -;1792 skellam.mean -;1793 skellam.var -;1794 skellam.std -;1798 skellam.stats -;1808 yulesimon.mean -;1809 yulesimon.var -;1810 yulesimon.std -;1814 yulesimon.stats -;1824 zipf.mean -;1825 zipf.var -;1826 zipf.std -;1830 zipf.stats -;1840 zipfian.mean -;1841 zipfian.var -;1842 zipfian.std -;1846 zipfian.stats -;1856 irwinhall.mean -;1857 irwinhall.var -;1858 irwinhall.std -;1859 irwinhall.median -;1860 irwinhall.support -;1861 irwinhall.interval -;1862 irwinhall.stats -;1863 irwinhall.moment -;1864 irwinhall.entropy -;1865 irwinhall.expect -;1866 irwinhall.rvs -;1872 ksone.mean -;1873 ksone.var -;1874 ksone.std -;1875 ksone.median -;1876 ksone.support -;1877 ksone.interval -;1878 ksone.stats -;1879 ksone.moment -;1880 ksone.entropy -;1881 ksone.expect -;1882 ksone.rvs -;1888 kstwo.mean -;1889 kstwo.var -;1890 kstwo.std -;1891 kstwo.median -;1892 kstwo.support -;1893 kstwo.interval -;1894 kstwo.stats -;1895 kstwo.moment -;1896 kstwo.entropy -;1897 kstwo.expect -;1898 kstwo.rvs -;1904 landau.mean -;1905 landau.var -;1906 landau.std -;1907 landau.median -;1908 landau.support -;1909 landau.interval -;1910 landau.stats -;1911 landau.moment -;1912 landau.entropy -;1913 landau.expect -;1914 landau.rvs -;1920 norminvgauss.mean -;1921 norminvgauss.var -;1922 norminvgauss.std -;1923 norminvgauss.median -;1924 norminvgauss.support -;1925 norminvgauss.interval -;1926 norminvgauss.stats -;1927 norminvgauss.moment -;1928 norminvgauss.entropy -;1929 norminvgauss.expect -;1930 norminvgauss.rvs -;1936 geninvgauss.mean -;1937 geninvgauss.var -;1938 geninvgauss.std -;1939 geninvgauss.median -;1940 geninvgauss.support -;1941 geninvgauss.interval -;1942 geninvgauss.stats -;1943 geninvgauss.moment -;1944 geninvgauss.entropy -;1945 geninvgauss.expect -;1946 geninvgauss.rvs -;1952 genhyperbolic.mean -;1953 genhyperbolic.var -;1954 genhyperbolic.std -;1955 genhyperbolic.median -;1956 genhyperbolic.support -;1957 genhyperbolic.interval -;1958 genhyperbolic.stats -;1959 genhyperbolic.moment -;1960 genhyperbolic.entropy -;1961 genhyperbolic.expect -;1962 genhyperbolic.rvs -;1968 gausshyper.mean -;1969 gausshyper.var -;1970 gausshyper.std -;1971 gausshyper.median -;1972 gausshyper.support -;1973 gausshyper.interval -;1974 gausshyper.stats -;1975 gausshyper.moment -;1976 gausshyper.entropy -;1977 gausshyper.expect -;1978 gausshyper.rvs -;1984 dpareto_lognorm.mean -;1985 dpareto_lognorm.var -;1986 dpareto_lognorm.std -;1987 dpareto_lognorm.median -;1988 dpareto_lognorm.support -;1989 dpareto_lognorm.interval -;1990 dpareto_lognorm.stats -;1991 dpareto_lognorm.moment -;1992 dpareto_lognorm.entropy -;1993 dpareto_lognorm.expect -;1994 dpareto_lognorm.rvs -;2000 studentized_range.mean -;2001 studentized_range.var -;2002 studentized_range.std -;2003 studentized_range.median -;2004 studentized_range.support -;2005 studentized_range.interval -;2006 studentized_range.stats -;2007 studentized_range.moment -;2008 studentized_range.entropy -;2009 studentized_range.expect -;2010 studentized_range.rvs -;2016 levy_stable.mean -;2017 levy_stable.var -;2018 levy_stable.std -;2019 levy_stable.median -;2020 levy_stable.support -;2021 levy_stable.interval -;2022 levy_stable.stats -;2023 levy_stable.moment -;2024 levy_stable.entropy -;2025 levy_stable.expect -;2026 levy_stable.rvs -;2032 poisson_binom.mean -;2033 poisson_binom.var -;2034 poisson_binom.std -;2038 poisson_binom.stats -;2048 nchypergeom_fisher.mean -;2049 nchypergeom_fisher.var -;2050 nchypergeom_fisher.std -;2054 nchypergeom_fisher.stats -;2064 nchypergeom_wallenius.mean -;2065 nchypergeom_wallenius.var -;2066 nchypergeom_wallenius.std -;2070 nchypergeom_wallenius.stats -"
#: (lane w815) one layout for the table: the 9 addresses and 75 ints every function had, then the fourth shape parameter's
#: (address 9, ints 75 .. 84), 0 where a law has none
comptime STATS_DIST_ADDRESSES = 10
comptime STATS_DIST_INTS = 85
comptime STATS_DIST_FLOATS = 0
#: the lent word's bits of the shape parameters
comptime _LENT_SHAPES = (1 << 1) | (1 << 2) | (1 << 5) | (1 << LENT_BEYOND)

#: operand slot 6, expect's upper bound: its address and its int words stand after the first six's
comptime _UPPER = 6
comptime _A_EXTRA = 6
comptime _A_COMPUTE = 7
comptime _A_UPPER = 8
comptime _I_UPPER_RANK = 64
comptime _I_UPPER_EXTENTS = 65
comptime _I_UPPER_DTYPE = 73
#: expect's function: 0 x, 1 x^2, 2 log x
comptime _I_FUNC = 74
comptime _I_EXTENTS = 6
comptime _I_DTYPE = 54
comptime _I_EXTRA_COUNT = 60
comptime _I_CONDITIONAL = 61
comptime _I_SEED = 62
#: 1 when a random_state was given (the schema's none_flag_word: core/member_schema.mojo `_put_modifiers`)
comptime _I_SEED_GIVEN = 63
#: (lane w808) the fourth shape parameter: the request's last words (lane w815: of every function's request, 0 where the law
#: has no fourth shape; one layout for the table)
comptime _A_FOURTH = 9
comptime _I_FOURTH_RANK = 75
comptime _I_FOURTH_EXTENTS = 76
comptime _I_FOURTH_DTYPE = 84
comptime _CHECK_CHUNK = 4096
comptime _MAX_ELEMENTS = 9007199254740992  # 2**53

comptime _W_ZERO = UInt64(0)
comptime _W_ONE = UInt64(0x3FF0000000000000)
comptime _W_HALF = UInt64(0x3FE0000000000000)
comptime _W_NEG_HALF = UInt64(0xBFE0000000000000)
comptime _W_INF = UInt64(0x7FF0000000000000)
comptime _W_NEG_INF = UInt64(0xFFF0000000000000)

def _shape_rule(d: Int, k: Int) -> Int:
    """The rule (core/dist_admit.mojo) of distribution d's shape operand k (once per operand of an rvs call)."""
    if d < ST_MORE:
        return CHECK_DF if d == ST_T else CHECK_SHAPE
    var r = d - ST_MORE
    if r == CONT_GENEXTREME or r == CONT_GENPARETO or r == CONT_SKEWNORM:
        return CHECK_FINITE
    if r == CONT_TRIANG:
        return CHECK_UNIT
    if r == CONT_TRUNCNORM:
        return CHECK_NUMBER
    if r == CONT_VONMISES or (r == CONT_NCX2 and k == 2) or (r == CONT_NCF and k == 5):
        return CHECK_COUNTED
    if r == CONT_NCT:
        return CHECK_DF if k == 1 else CHECK_FINITE
    if (r == CONT_JOHNSONSU or r == CONT_JOHNSONSB) and k == 1:
        return CHECK_FINITE
    return CHECK_SHAPE


def _method_name(m: Int) -> String:
    if m == DM_MEAN:
        return "mean"
    if m == DM_VAR:
        return "var"
    if m == DM_STD:
        return "std"
    if m == DM_MEDIAN:
        return "median"
    if m == DM_SUPPORT:
        return "support"
    if m == DM_INTERVAL:
        return "interval"
    if m == DM_STATS:
        return "stats"
    if m == DM_MOMENT:
        return "moment"
    if m == DM_ENTROPY:
        return "entropy"
    if m == DM_EXPECT:
        return "expect"
    return "rvs"


def _number(address: Int, dtype: Int, i: Int) -> Float64:
    """Element i of a lent float64 or float32 array, as float64."""
    if dtype == MEMBER_F32:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i])
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]


def _count_bad[RULE: Int](address: Int, dtype: Int, count: Int) -> Int:
    """How many of the lent array's elements break RULE (fixed chunks across the host's cores; the dtype is read once a
    chunk)."""
    if count <= 0:
        return 0
    var chunks = (count + _CHECK_CHUNK - 1) // _CHECK_CHUNK
    var bad = List[Int](length=chunks, fill=0)
    var counts = bad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def one(c: Int) {imm address, imm dtype, imm count, imm counts}:
        var found = 0
        var lo = c * _CHECK_CHUNK
        var hi = min(lo + _CHECK_CHUNK, count)
        if dtype == MEMBER_F32:
            var singles = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
            for i in range(lo, hi):  # one chunk's elements
                if rule_broken[RULE](dw(Float64(singles[unsafe_offset=i]))):
                    found += 1
        else:
            var doubles = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
            for i in range(lo, hi):  # one chunk's elements
                if rule_broken[RULE](dw(doubles[unsafe_offset=i])):
                    found += 1
        counts[unsafe_offset=c] = found

    host_parallelize(one, chunks, count)
    var total = 0
    for c in range(chunks):  # small-loop(the chunks' counts)
        total += bad[c]
    return total


def _count_broken(address: Int, dtype: Int, count: Int, rule: Int) -> Int:
    """`_count_bad` of a rule known at the call (one compare per rule, once per operand)."""
    comptime for r in range(CHECK_RULES):
        if rule == r:
            return _count_bad[r](address, dtype, count)
    return 0


def _count_outside[T: LawTable, DIST: Int](plan: List[UInt64], a: F5IntPtr, count: Int) -> Int:
    """How many of the first `count` draws have shape parameters outside law DIST's domain (truncnorm's a not below b among them),
    broadcast by the plan (fixed chunks across the host's cores)."""
    if count <= 0:
        return 0
    var chunks = (count + _CHECK_CHUNK - 1) // _CHECK_CHUNK
    var bad = List[Int](length=chunks, fill=0)
    var counts = bad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var words = TailsP(unsafe_from_address=Int(plan.unsafe_ptr()))
    var first = request_words(Int(a), 1)
    var second = request_words(Int(a), 2)
    var third = request_words(Int(a), 5)

    def one(c: Int) {imm words, imm first, imm second, imm third, imm count, imm counts}:
        var found = 0
        for i in range(c * _CHECK_CHUNK, min((c + 1) * _CHECK_CHUNK, count)):  # one chunk's draws
            var s3 = _W_ZERO
            comptime if dist_third(DIST):
                s3 = _operand(words, 5, i, third)
            var s4 = _W_ZERO
            comptime if dist_fourth(DIST):
                s4 = plan_fourth(words, i)
            if not T.ok[DIST](_operand(words, 1, i, first), _operand(words, 2, i, second), s3, s4):
                found += 1
        counts[unsafe_offset=c] = found

    host_parallelize(one, chunks, count)
    var total = 0
    for c in range(chunks):  # small-loop(the chunks' counts)
        total += bad[c]
    _ = len(plan)  # read by the tasks through its address: named again past them
    return total


def _outside_there(op: Int, a: F5IntPtr, mut plan: List[UInt64], checked: Int, lent: Int, compute: NativeDescriptorCall) raises -> Bool:
    """`_count_outside` above 0, of shape parameters one of which lies on the device (lane w1279): the lower ends of the standard
    law's support at the first `checked` draws' shapes, by the law's own quantile kernel (the quantile at 0, which solves nothing),
    where one is NaN exactly when the shapes are outside the law's domain (core/law_table.mojo `dist_eval_of`). No parameter comes
    to the host. The plan is the draws' again on return."""
    if checked <= 0:
        return False
    var n = plan[TP_N]
    plan[TP_N] = UInt64(checked)
    var held = List[UInt64](capacity=4)
    for k in range(3, 5):  # small-loop(loc and scale: absent, 0 and 1)
        var base = TP_OPS + k * TP_OP_WORDS
        held.append(plan[base + TP_MODE])
        held.append(plan[base + TP_DEFAULT])
        plan[base + TP_MODE] = UInt64(TM_ABSENT)
        plan[base + TP_DEFAULT] = _W_ONE if k == 4 else _W_ZERO
    var ends = LentAnswers(True)
    var at = ends.room(2 * checked)
    _compute(op // DM_STRIDE, a, op, plan, lent, compute, DK_QUANTILE, _W_ZERO, _W_ZERO, at)
    var outside = (lent_marks[DType.uint64](sequence_ctx(), at, checked) & LENT_NAN) != 0
    _ = len(ends.rooms)  # (read by the two launches: named past the wait)
    for k in range(3, 5):  # small-loop(loc and scale)
        var base = TP_OPS + k * TP_OP_WORDS
        plan[base + TP_MODE] = held[2 * (k - 3)]
        plan[base + TP_DEFAULT] = held[2 * (k - 3) + 1]
    plan[TP_N] = n
    return outside


def _outside_of[T: LawTable](dist: Int, plan: List[UInt64], a: F5IntPtr, checked: Int) -> Bool:
    """`_count_outside` above 0 of distribution `dist`, a law of the table T (one compare a law of it, once per call)."""
    comptime for d in range(max(T.FIRST, ST_MORE), T.END):
        comptime if (d == ST_MORE + CONT_TRUNCNORM or d >= ST_MORE + CONT_COUNT) and not dist_discrete(d):
            if dist == d:
                return _count_outside[T, d](plan, a, checked) > 0
    return False


def _refuse_outside[A: LawTable, B: LawTable](op: Int, where: String, mut plan: List[UInt64], a: F5IntPtr, counts: List[Int], n: Int,
                                              lent: Int, compute: NativeDescriptorCall, later: StaticString) raises:
    """The refusal of rvs' shape parameters for truncnorm and the rows of core/contin_laws.mojo, whose domains join several
    shapes: one check for scalar parameters, else one a draw."""
    var more = counts[1] > 1 or counts[2] > 1 or counts[5] > 1 or Int(plan[TP_BEYOND]) > 1
    var checked = n if more else min(n, 1)
    if lent & _LENT_SHAPES != 0:
        if _outside_there(op, a, plan, checked, lent, compute):
            raise Error(_domain_text(op, where, later))
        return
    # (lane w1434: the range's own two tables, core/law_table.mojo; it was every law's, in each range's unit)
    var outside = _outside_of[A](op // DM_STRIDE, plan, a, checked)
    comptime if B.FIRST >= A.END:
        outside = outside or _outside_of[B](op // DM_STRIDE, plan, a, checked)
    if outside:
        raise Error(_domain_text(op, where, later))


def _operand_used(op: Int, k: Int) -> Bool:
    var m = op % DM_STRIDE
    if k == 0:
        return m == DM_INTERVAL or m == DM_MOMENT or m == DM_EXPECT
    if k == 5:
        return _third_shape(ST_DIST_BASE + 8 * (op // DM_STRIDE))
    if k == _UPPER:
        return m == DM_EXPECT
    if k >= 3:
        return True
    return k <= _shape_count(ST_DIST_BASE + 8 * (op // DM_STRIDE))


@always_inline
def _operand_address(a: F5IntPtr, k: Int) -> Int:
    return a[unsafe_offset=_A_UPPER] if k == _UPPER else a[unsafe_offset=k]


@always_inline
def _operand_dtype(q: F5IntPtr, k: Int) -> Int:
    return q[unsafe_offset=_I_UPPER_DTYPE] if k == _UPPER else q[unsafe_offset=_I_DTYPE + k]


def _operand_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    if k == _UPPER:
        return f5_rank_shape(q, _I_UPPER_RANK, _I_UPPER_EXTENTS)
    return f5_rank_shape(q, k, _I_EXTENTS + 8 * k)


def _without_leading_ones(shape: List[Int]) -> List[Int]:
    """`shape` less its leading axes of one (scipy/stats `_argcheck_rvs` squeeze_left)."""
    var out = List[Int]()
    for k in range(len(shape)):  # small-loop(an array's axes)
        if len(out) > 0 or shape[k] != 1:
            out.append(shape[k])
    return out^


def _rvs_shape(a: F5IntPtr, q: F5IntPtr, where: String, params: List[Int]) raises -> List[Int]:
    """scipy/stats `_argcheck_rvs`: size None draws the parameters' broadcast shape (its leading axes of one dropped);
    a given size (an int is one length) must be a shape they broadcast to."""
    var base = _without_leading_ones(params)
    if a[unsafe_offset=_A_EXTRA] == 0:
        return base^
    var given = List[Int]()
    var lengths = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_EXTRA])
    for k in range(q[unsafe_offset=_I_EXTRA_COUNT]):  # small-loop(the size's axes)
        var e = Int(lengths[unsafe_offset=k])
        if e < 0:
            raise Error("ValueError: negative dimensions are not allowed")
        given.append(e)
    var size = List[Int](length=max(len(base) - len(given), 0), fill=1)
    size.extend(given.copy())
    var lead = len(size) - len(base)
    for k in range(len(base)):  # small-loop(the parameters' axes)
        if base[k] != 1 and base[k] != size[lead + k]:
            raise Error("ValueError: " + where + ": size does not match the broadcast shape of the parameters. "
                        + _np_shape(given) + ", " + _np_shape(size) + ", " + _np_shape(base))
    return size^


def _refuse_rvs_domain(op: Int, where: String, a: F5IntPtr, q: F5IntPtr, counts: List[Int], lent: Int, later: StaticString) raises:
    """SciPy's one refusal of rvs' arguments: a shape outside its domain or a scale below 0. A parameter that lies on the device
    is read there."""
    var bad = 0
    var there = RuleRuns()
    for k in range(1, _UPPER):  # small-loop(the shape and scale operands)
        if k == 3 or a[unsafe_offset=k] == 0 or not _operand_used(op, k):
            continue
        if k != 4 and op // DM_STRIDE >= ST_MORE + CONT_COUNT:
            continue  # (its shapes: `_refuse_outside`)
        var rule = CHECK_SCALE if k == 4 else _shape_rule(op // DM_STRIDE, k)
        if (lent >> k) & 1 != 0:
            there.add(rule, a[unsafe_offset=k], counts[k], q[unsafe_offset=_I_DTYPE + k] & ~DEVICE_ARRAY_BIT == MEMBER_F32)
            continue
        bad += _count_broken(a[unsafe_offset=k], q[unsafe_offset=_I_DTYPE + k], counts[k], rule)
    if lent != 0:
        for found in there.faults():  # small-loop(the parameters read on the device)
            bad += found
    if bad > 0:
        raise Error(_domain_text(op, where, later))


def _domain_text(op: Int, where: String, later: StaticString) -> String:
    """SciPy's words for a parameter outside its domain."""
    return ("ValueError: " + where + ": Domain error in arguments. The `scale` parameter must be positive for "
            + "all distributions, and many distributions have restrictions on shape parameters. Please see the "
            + "`scipy.stats." + _dist_name(op // DM_STRIDE, later) + "` documentation for details.")


def _order_check(where: String, address: Int, dtype_word: Int, rank: Int) raises:
    """moment's order, in SciPy's words: one non-negative integer. An order that lies on the device is read there."""
    if rank != 0:
        raise Error("ValueError: " + where + ": order must be one integer, got an array of rank " + String(rank))
    var dtype = dtype_word & ~DEVICE_ARRAY_BIT
    var fault: Int
    if on_device(dtype_word):
        var there = RuleRuns()
        there.add(CHECK_ORDER, address, 1, dtype == MEMBER_F32)
        fault = there.faults()[0]
    else:
        fault = order_fault(dw(_number(address, dtype, 0)))
    if fault == 1:
        raise Error("ValueError: Moment must be an integer.")
    if fault == 2:
        raise Error("ValueError: Moment must be positive.")
    if fault == 3:
        raise Error("ValueError: " + where + ": order must be at most " + String(DIST_ORDER_MAX))


def _confidence_check(where: String, address: Int, dtype_word: Int, count: Int) raises:
    """interval's confidence, in SciPy's words. One that lies on the device is read there."""
    var bad = 0
    if on_device(dtype_word):
        var there = RuleRuns()
        there.add(CHECK_CONFIDENCE, address, count, dtype_word & ~DEVICE_ARRAY_BIT == MEMBER_F32)
        for found in there.faults():  # small-loop(the one array)
            bad += found
    else:
        bad = _count_bad[CHECK_CONFIDENCE](address, dtype_word, count)
    if bad > 0:
        raise Error("ValueError: " + where + ": confidence must be between 0 and 1 inclusive")


@always_inline
def _compute(d: Int, a: F5IntPtr, op: Int, mut plan: List[UInt64], lent: Int, compute: NativeDescriptorCall, code: Int,
             c0: UInt64, c1: UInt64, dst: Int) raises:
    """One answered array: compute code `code` of distribution d with the quantile's two words, into `dst`: a host field, or,
    of a call with a lent operand, device memory (core/stats_dist_host.mojo THE REQUEST)."""
    plan[TP_C0] = c0
    plan[TP_C1] = c1
    var addresses: List[Int] = [Int(plan.unsafe_ptr()), a[unsafe_offset=0] if _operand_used(op, 0) else 0, a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3],
                                a[unsafe_offset=4], a[unsafe_offset=5] if _operand_used(op, 5) else 0, dst,
                                a[unsafe_offset=_A_UPPER] if op % DM_STRIDE == DM_EXPECT else 0]
    var ints: List[Int] = [Int(plan[TP_N]), MEMBER_F64 | DEVICE_ARRAY_BIT if lent != 0 else 0, lent]
    _ = native_descriptor_call(compute, DK_STRIDE * d + code, addresses, ints, List[Float64]())


def _made_there(d: Int, a: F5IntPtr, op: Int, mut plan: List[UInt64], lent: Int, compute: NativeDescriptorCall,
                names: List[String], codes: List[Int], c0: List[UInt64], c1: List[UInt64],
                shape: List[Int]) raises -> List[ResultArray]:
    """The answered arrays of a call one of whose operands lies on the device, made there (core/device_lent.mojo
    LentAnswers), one compute call each."""
    var nbytes = 8 * Int(plan[TP_N])
    var made = LentAnswers(True)
    for f in range(len(names)):  # driver-loop: over the answered arrays (at most four)
        _compute(d, a, op, plan, lent, compute, codes[f], c0[f], c1[f], made.alloc(nbytes))
    var fields = List[ResultArray]()
    for f in range(len(names)):  # driver-loop: over the answered arrays
        fields.append(made.field(f, names[f].copy(), MEMBER_F64, shape))
    return fields^


def _run[A: LawTable, B: LawTable](op: Int, a: F5IntPtr, q: F5IntPtr, compute: NativeDescriptorCall, later: StaticString) raises -> Int:
    var d = op // DM_STRIDE
    var m = op % DM_STRIDE
    var where = "mojolearn.stats." + _dist_name(d, later) + "." + _method_name(m)
    var plan = List[UInt64](length=TAILS_PLAN_WORDS, fill=UInt64(0))
    var shapes = List[List[Int]]()
    var present = List[Int]()
    var counts = List[Int](length=TAILS_OPERANDS, fill=0)
    var batch = List[Int]()  # (poisson_binom's lists)
    var lent = 0  # (the operands that lie on the device: core/lent_operand.mojo)
    for k in range(TAILS_OPERANDS):  # driver-loop: over the seven operand slots
        var base = TP_OPS + k * TP_OP_WORDS
        var used = _operand_used(op, k)
        if k == 5 and d == ST_LEVY_STABLE:
            # its parameterization, a word of the request: 0 S1, 1 S0
            plan[base + TP_MODE] = UInt64(TM_ABSENT)
            plan[base + TP_DEFAULT] = _W_ONE if q[unsafe_offset=5] != 0 else _W_ZERO
            continue
        if not used or _operand_address(a, k) == 0:
            if used and (k == 1 or k == 2 or k == 5 or (k == 0 and m != DM_EXPECT)
                         or (k == 4 and _shape_in_scale(ST_DIST_BASE + 8 * d))):
                raise Error("RuntimeError: " + where + ": a required argument is not lent")
            plan[base + TP_MODE] = UInt64(TM_ABSENT)
            if k == 4:
                plan[base + TP_DEFAULT] = _W_ONE
            elif m == DM_EXPECT and k == 0:
                plan[base + TP_DEFAULT] = _W_NEG_INF  # lb None: the support's lower end
            elif k == _UPPER:
                plan[base + TP_DEFAULT] = _W_INF  # ub None: its upper end
            continue
        var dtype = _operand_dtype(q, k) & ~DEVICE_ARRAY_BIT
        lent |= lent_bit(_operand_dtype(q, k), k)
        if dtype != MEMBER_F64 and dtype != MEMBER_F32:
            raise Error("TypeError: " + where + ": an argument is not a real numeric array (dtype code "
                        + String(dtype) + ")")
        var shape = _operand_shape(q, k)
        if k == 1 and d == ST_POISSON_BINOM:
            plan[base + TP_MODE] = UInt64(TM_ABSENT)
            batch = put_probabilities(plan, lent, a[unsafe_offset=1], q[unsafe_offset=_I_DTYPE + 1], shape, where)
            continue
        counts[k] = f5_count(shape)
        shapes.append(shape^)
        present.append(k)
    var fourth = dist_fourth(d)
    if fourth:
        var dtype = q[unsafe_offset=_I_FOURTH_DTYPE] & ~DEVICE_ARRAY_BIT
        if a[unsafe_offset=_A_FOURTH] == 0 or (dtype != MEMBER_F64 and dtype != MEMBER_F32):
            raise Error("TypeError: " + where + ": an argument is not a real numeric array (dtype code "
                        + String(dtype) + ")")
        shapes.append(f5_rank_shape(q, _I_FOURTH_RANK, _I_FOURTH_EXTENTS))
    elif d == ST_POISSON_BINOM:
        shapes.append(batch.copy())
    if m == DM_MOMENT:
        _order_check(where, a[unsafe_offset=0], q[unsafe_offset=_I_DTYPE], q[unsafe_offset=0])
    elif m == DM_INTERVAL:
        _confidence_check(where, a[unsafe_offset=0], q[unsafe_offset=_I_DTYPE], counts[0])
    var result_shape = _broadcast(shapes)
    if m == DM_RVS:
        _refuse_rvs_domain(op, where, a, q, counts, lent, later)
        result_shape = _rvs_shape(a, q, where, result_shape)
        for j in range(len(shapes)):  # small-loop(the parameters: their leading ones may pass the size's rank)
            shapes[j] = _without_leading_ones(shapes[j])
        # (lane w742: the flag was read as 1 for None, so a given seed drew seed 0's values)
        plan[TP_SEED] = UInt64(q[unsafe_offset=_I_SEED]) if q[unsafe_offset=_I_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, where)
    if len(result_shape) > TAILS_RANK_MAX:
        raise Error("ValueError: " + where + ": the result has " + String(len(result_shape))
                    + " axes; the C interface holds arrays of at most " + String(TAILS_RANK_MAX))
    var n = 1
    for k in range(len(result_shape)):  # small-loop(the result's axes)
        if result_shape[k] > 0 and n > _MAX_ELEMENTS // result_shape[k]:
            raise Error("ValueError: array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum "
                        + "possible size.")
        n *= result_shape[k]
    for j in range(len(present)):  # driver-loop: over the present operands
        _put_operand(plan, present[j], shapes[j], _operand_dtype(q, present[j]) & ~DEVICE_ARRAY_BIT, result_shape)
    if fourth:
        put_fourth(plan, lent, a[unsafe_offset=_A_FOURTH], q[unsafe_offset=_I_FOURTH_DTYPE], shapes[len(shapes) - 1], result_shape)
    elif d == ST_POISSON_BINOM:
        put_batch(plan, batch, result_shape)
    plan[TP_N] = UInt64(n)
    plan[TP_RANK] = UInt64(len(result_shape))
    for k in range(len(result_shape)):  # driver-loop: over the result's axes
        plan[TP_EXT + k] = UInt64(result_shape[k])
    plan[TP_FLAG] = UInt64(1 if m == DM_EXPECT and q[unsafe_offset=_I_CONDITIONAL] != 0 else 0)
    if m == DM_RVS and (d == ST_MORE + CONT_TRUNCNORM or d >= ST_MORE + CONT_COUNT):
        _refuse_outside[A, B](op, where, plan, a, counts, n, lent, compute, later)
    # the answered arrays: each its name, its compute code and the quantile's two words
    var names = List[String]()
    var codes = List[Int]()
    var c0 = List[UInt64](length=4, fill=_W_ZERO)
    var c1 = List[UInt64](length=4, fill=_W_ZERO)
    if m == DM_SUPPORT or m == DM_INTERVAL:
        names.append(String("low"))
        names.append(String("high"))
        codes.append(DK_QUANTILE)
        codes.append(DK_QUANTILE)
        if m == DM_SUPPORT:
            c0[1] = _W_ONE  # the quantiles at 0 and 1
        else:
            c0[0] = _W_HALF  # (1 - confidence) / 2 and (1 + confidence) / 2
            c1[0] = _W_NEG_HALF
            c0[1] = _W_HALF
            c1[1] = _W_HALF
    elif m == DM_STATS:
        var letters = fn_text(a[unsafe_offset=_A_EXTRA], q[unsafe_offset=_I_EXTRA_COUNT]) if a[unsafe_offset=_A_EXTRA] != 0 else String("mv")
        for k in range(letters.byte_length()):  # small-loop(the letters of one short text, by byte: m v s k)
            var letter = Int(letters.as_bytes()[k])
            if letter != 109 and letter != 118 and letter != 115 and letter != 107:
                raise Error("ValueError: " + where + ": moments is made of the letters 'mvsk', got '" + letters + "'")
        if "m" in letters:
            names.append(String("mean"))
            codes.append(DK_MEAN)
        if "v" in letters:
            names.append(String("variance"))
            codes.append(DK_VAR)
        if "s" in letters:
            names.append(String("skewness"))
            codes.append(DK_SKEW)
        if "k" in letters:
            names.append(String("kurtosis"))
            codes.append(DK_KURT)
        if len(names) == 0:
            raise Error("ValueError: " + where + ": moments must name at least one of 'm', 'v', 's', 'k'")
    else:
        names.append(String("result"))
        c0[0] = _W_HALF  # (the median's: the quantile at 1/2)
        if m == DM_MEAN:
            codes.append(DK_MEAN)
        elif m == DM_VAR:
            codes.append(DK_VAR)
        elif m == DM_STD:
            codes.append(DK_STD)
        elif m == DM_MEDIAN:
            codes.append(DK_QUANTILE)
        elif m == DM_MOMENT:
            codes.append(DK_MOMENT)
        elif m == DM_ENTROPY:
            codes.append(DK_ENTROPY)
        elif m == DM_EXPECT:
            var func = q[unsafe_offset=_I_FUNC]
            codes.append(DK_EXPECT if func == 0 else (DK_EXPECT_SQUARE if func == 1 else DK_EXPECT_LOG))
        else:
            codes.append(DK_RVS)
    var fields = List[ResultArray]()
    if lent != 0 and n > 0:
        fields = _made_there(d, a, op, plan, lent, compute, names, codes, c0, c1, result_shape)
    else:
        for f in range(len(names)):  # driver-loop: over the answered arrays (at most four), one compute call each
            fields.append(f5_field(names[f].copy(), MEMBER_F64, result_shape, False))
            if n == 0:
                continue
            _compute(d, a, op, plan, 0, compute, codes[f], c0[f], c1[f], f5_addr(fields[f]))
    _ = len(plan)  # read by the compute entry through its address: named again past the calls
    var handle_at = List[Int](length=1, fill=0)
    f5_mint(fields^, Int(handle_at.unsafe_ptr()))
    return handle_at[0]


def stats_dist_fn_entry_v1[A: LawTable, B: LawTable, LATER: StaticString](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """A and B: the range's tables (core/law_table.mojo), the same one twice where it has one. LATER: the names of the laws added
    later where the range holds them, else "" (core/law_later.mojo)."""
    try:
        if (na != STATS_DIST_ADDRESSES or np != STATS_DIST_INTS or nf != STATS_DIST_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: mojolearn.stats distributions entry: the request layout differs")
        # (lane w731) a discrete distribution serves mean, var, std and stats; a continuous one all
        if (operation < 0 or operation >= DM_STRIDE * ST_DIST_ROOM or operation % DM_STRIDE >= DM_COUNT
                or (dist_discrete(operation // DM_STRIDE) and operation % DM_STRIDE > DM_STD
                    and operation % DM_STRIDE != DM_STATS)):
            raise Error("RuntimeError: mojolearn.stats distributions entry: unknown operation " + String(operation))
        var a = F5IntPtr(unsafe_from_address=aa)
        var q = F5IntPtr(unsafe_from_address=pp)
        if not a[unsafe_offset=_A_COMPUTE]:
            raise Error("RuntimeError: mojolearn.stats distributions entry: no compute entry on this column")
        var compute = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_COMPUTE])[unsafe_offset=0]
        F5IntPtr(unsafe_from_address=result)[] = _run[A, B](operation, a, q, compute, LATER)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
