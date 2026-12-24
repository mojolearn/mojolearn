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
core/contin_moments.mojo. Lane w803: 56 more, alpha .. wrapcauchy (core/contin_laws_moments.mojo; operand 5 the third shape of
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
compute entry's. No state, no global.
"""
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_call
from core.member_abi import MEMBER_F32, MEMBER_F64
from core.result_store import ResultArray
from core.fn_entry_kit import fn_text
from core.fn_f5_shared import F5IntPtr, f5_rank_shape, f5_count, f5_field, f5_addr, f5_mint
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.special_tails_entry import (
    _broadcast, _dist_name, _np_shape, _put_operand, _shape_count, _shape_in_scale, _third_shape,
)
from core.special_tails_eval import (
    TailsP, _dist_ok, _operand, dist_discrete, dist_third, TAILS_OPERANDS, TAILS_PLAN_WORDS, TAILS_RANK_MAX, TP_N, TP_RANK,
    TP_EXT, TP_OPS, TP_OP_WORDS, TP_MODE, TP_DEFAULT, TP_C0, TP_C1, TP_FLAG, TP_SEED, TM_ABSENT, ST_DIST_BASE, ST_DISC_MORE,
    ST_DIST_COUNT, ST_MORE, ST_T,
)
from core.contin_d64 import (  # lane w745: the rows whose shape parameters have a domain of their own
    CONT_COUNT, CONT_GENEXTREME, CONT_GENPARETO, CONT_JOHNSONSB, CONT_JOHNSONSU, CONT_NCF, CONT_NCT, CONT_NCX2, CONT_SKEWNORM,
    CONT_TRIANG, CONT_TRUNCNORM, CONT_VONMISES,
)
from core.special_tails_host import request_words
from core.stats_dist_eval import (
    DK_STRIDE, DK_MEAN, DK_VAR, DK_STD, DK_SKEW, DK_KURT, DK_MOMENT, DK_ENTROPY, DK_EXPECT, DK_EXPECT_LOG,
    DK_EXPECT_SQUARE, DK_QUANTILE, DK_RVS,
)

comptime STATS_DIST_ABI = "mojolearn.stats.distributions.v1"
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
comptime DM_CODE_LIMIT = DM_STRIDE * (ST_DIST_COUNT - 1) + DM_COUNT
comptime STATS_DIST_OPERATION_COUNT = DM_CODE_LIMIT
#: The operation list a tool reads (code, public name, the float word's parameter).
comptime STATS_DIST_OPERATIONS = "0 norm.mean -;1 norm.var -;2 norm.std -;3 norm.median -;4 norm.support -;5 norm.interval -;6 norm.stats -;7 norm.moment -;8 norm.entropy -;9 norm.expect -;10 norm.rvs -;16 t.mean -;17 t.var -;18 t.std -;19 t.median -;20 t.support -;21 t.interval -;22 t.stats -;23 t.moment -;24 t.entropy -;25 t.expect -;26 t.rvs -;32 chi2.mean -;33 chi2.var -;34 chi2.std -;35 chi2.median -;36 chi2.support -;37 chi2.interval -;38 chi2.stats -;39 chi2.moment -;40 chi2.entropy -;41 chi2.expect -;42 chi2.rvs -;48 f.mean -;49 f.var -;50 f.std -;51 f.median -;52 f.support -;53 f.interval -;54 f.stats -;55 f.moment -;56 f.entropy -;57 f.expect -;58 f.rvs -;64 beta.mean -;65 beta.var -;66 beta.std -;67 beta.median -;68 beta.support -;69 beta.interval -;70 beta.stats -;71 beta.moment -;72 beta.entropy -;73 beta.expect -;74 beta.rvs -;80 gamma.mean -;81 gamma.var -;82 gamma.std -;83 gamma.median -;84 gamma.support -;85 gamma.interval -;86 gamma.stats -;87 gamma.moment -;88 gamma.entropy -;89 gamma.expect -;90 gamma.rvs -;96 binom.mean -;97 binom.var -;98 binom.std -;102 binom.stats -;112 bernoulli.mean -;113 bernoulli.var -;114 bernoulli.std -;118 bernoulli.stats -;128 poisson.mean -;129 poisson.var -;130 poisson.std -;134 poisson.stats -;144 geom.mean -;145 geom.var -;146 geom.std -;150 geom.stats -;160 nbinom.mean -;161 nbinom.var -;162 nbinom.std -;166 nbinom.stats -;176 hypergeom.mean -;177 hypergeom.var -;178 hypergeom.std -;182 hypergeom.stats -;192 randint.mean -;193 randint.var -;194 randint.std -;198 randint.stats -;208 expon.mean -;209 expon.var -;210 expon.std -;211 expon.median -;212 expon.support -;213 expon.interval -;214 expon.stats -;215 expon.moment -;216 expon.entropy -;217 expon.expect -;218 expon.rvs -;224 lognorm.mean -;225 lognorm.var -;226 lognorm.std -;227 lognorm.median -;228 lognorm.support -;229 lognorm.interval -;230 lognorm.stats -;231 lognorm.moment -;232 lognorm.entropy -;233 lognorm.expect -;234 lognorm.rvs -;240 uniform.mean -;241 uniform.var -;242 uniform.std -;243 uniform.median -;244 uniform.support -;245 uniform.interval -;246 uniform.stats -;247 uniform.moment -;248 uniform.entropy -;249 uniform.expect -;250 uniform.rvs -;256 weibull_min.mean -;257 weibull_min.var -;258 weibull_min.std -;259 weibull_min.median -;260 weibull_min.support -;261 weibull_min.interval -;262 weibull_min.stats -;263 weibull_min.moment -;264 weibull_min.entropy -;265 weibull_min.expect -;266 weibull_min.rvs -;272 weibull_max.mean -;273 weibull_max.var -;274 weibull_max.std -;275 weibull_max.median -;276 weibull_max.support -;277 weibull_max.interval -;278 weibull_max.stats -;279 weibull_max.moment -;280 weibull_max.entropy -;281 weibull_max.expect -;282 weibull_max.rvs -;288 cauchy.mean -;289 cauchy.var -;290 cauchy.std -;291 cauchy.median -;292 cauchy.support -;293 cauchy.interval -;294 cauchy.stats -;295 cauchy.moment -;296 cauchy.entropy -;297 cauchy.expect -;298 cauchy.rvs -;304 logistic.mean -;305 logistic.var -;306 logistic.std -;307 logistic.median -;308 logistic.support -;309 logistic.interval -;310 logistic.stats -;311 logistic.moment -;312 logistic.entropy -;313 logistic.expect -;314 logistic.rvs -;320 laplace.mean -;321 laplace.var -;322 laplace.std -;323 laplace.median -;324 laplace.support -;325 laplace.interval -;326 laplace.stats -;327 laplace.moment -;328 laplace.entropy -;329 laplace.expect -;330 laplace.rvs -;336 gumbel_r.mean -;337 gumbel_r.var -;338 gumbel_r.std -;339 gumbel_r.median -;340 gumbel_r.support -;341 gumbel_r.interval -;342 gumbel_r.stats -;343 gumbel_r.moment -;344 gumbel_r.entropy -;345 gumbel_r.expect -;346 gumbel_r.rvs -;352 gumbel_l.mean -;353 gumbel_l.var -;354 gumbel_l.std -;355 gumbel_l.median -;356 gumbel_l.support -;357 gumbel_l.interval -;358 gumbel_l.stats -;359 gumbel_l.moment -;360 gumbel_l.entropy -;361 gumbel_l.expect -;362 gumbel_l.rvs -;368 genextreme.mean -;369 genextreme.var -;370 genextreme.std -;371 genextreme.median -;372 genextreme.support -;373 genextreme.interval -;374 genextreme.stats -;375 genextreme.moment -;376 genextreme.entropy -;377 genextreme.expect -;378 genextreme.rvs -;384 pareto.mean -;385 pareto.var -;386 pareto.std -;387 pareto.median -;388 pareto.support -;389 pareto.interval -;390 pareto.stats -;391 pareto.moment -;392 pareto.entropy -;393 pareto.expect -;394 pareto.rvs -;400 genpareto.mean -;401 genpareto.var -;402 genpareto.std -;403 genpareto.median -;404 genpareto.support -;405 genpareto.interval -;406 genpareto.stats -;407 genpareto.moment -;408 genpareto.entropy -;409 genpareto.expect -;410 genpareto.rvs -;416 rayleigh.mean -;417 rayleigh.var -;418 rayleigh.std -;419 rayleigh.median -;420 rayleigh.support -;421 rayleigh.interval -;422 rayleigh.stats -;423 rayleigh.moment -;424 rayleigh.entropy -;425 rayleigh.expect -;426 rayleigh.rvs -;432 invgamma.mean -;433 invgamma.var -;434 invgamma.std -;435 invgamma.median -;436 invgamma.support -;437 invgamma.interval -;438 invgamma.stats -;439 invgamma.moment -;440 invgamma.entropy -;441 invgamma.expect -;442 invgamma.rvs -;448 invgauss.mean -;449 invgauss.var -;450 invgauss.std -;451 invgauss.median -;452 invgauss.support -;453 invgauss.interval -;454 invgauss.stats -;455 invgauss.moment -;456 invgauss.entropy -;457 invgauss.expect -;458 invgauss.rvs -;464 halfnorm.mean -;465 halfnorm.var -;466 halfnorm.std -;467 halfnorm.median -;468 halfnorm.support -;469 halfnorm.interval -;470 halfnorm.stats -;471 halfnorm.moment -;472 halfnorm.entropy -;473 halfnorm.expect -;474 halfnorm.rvs -;480 halfcauchy.mean -;481 halfcauchy.var -;482 halfcauchy.std -;483 halfcauchy.median -;484 halfcauchy.support -;485 halfcauchy.interval -;486 halfcauchy.stats -;487 halfcauchy.moment -;488 halfcauchy.entropy -;489 halfcauchy.expect -;490 halfcauchy.rvs -;496 truncnorm.mean -;497 truncnorm.var -;498 truncnorm.std -;499 truncnorm.median -;500 truncnorm.support -;501 truncnorm.interval -;502 truncnorm.stats -;503 truncnorm.moment -;504 truncnorm.entropy -;505 truncnorm.expect -;506 truncnorm.rvs -;512 triang.mean -;513 triang.var -;514 triang.std -;515 triang.median -;516 triang.support -;517 triang.interval -;518 triang.stats -;519 triang.moment -;520 triang.entropy -;521 triang.expect -;522 triang.rvs -;528 powerlaw.mean -;529 powerlaw.var -;530 powerlaw.std -;531 powerlaw.median -;532 powerlaw.support -;533 powerlaw.interval -;534 powerlaw.stats -;535 powerlaw.moment -;536 powerlaw.entropy -;537 powerlaw.expect -;538 powerlaw.rvs -;544 loggamma.mean -;545 loggamma.var -;546 loggamma.std -;547 loggamma.median -;548 loggamma.support -;549 loggamma.interval -;550 loggamma.stats -;551 loggamma.moment -;552 loggamma.entropy -;553 loggamma.expect -;554 loggamma.rvs -;560 fisk.mean -;561 fisk.var -;562 fisk.std -;563 fisk.median -;564 fisk.support -;565 fisk.interval -;566 fisk.stats -;567 fisk.moment -;568 fisk.entropy -;569 fisk.expect -;570 fisk.rvs -;576 maxwell.mean -;577 maxwell.var -;578 maxwell.std -;579 maxwell.median -;580 maxwell.support -;581 maxwell.interval -;582 maxwell.stats -;583 maxwell.moment -;584 maxwell.entropy -;585 maxwell.expect -;586 maxwell.rvs -;592 chi.mean -;593 chi.var -;594 chi.std -;595 chi.median -;596 chi.support -;597 chi.interval -;598 chi.stats -;599 chi.moment -;600 chi.entropy -;601 chi.expect -;602 chi.rvs -;608 exponweib.mean -;609 exponweib.var -;610 exponweib.std -;611 exponweib.median -;612 exponweib.support -;613 exponweib.interval -;614 exponweib.stats -;615 exponweib.moment -;616 exponweib.entropy -;617 exponweib.expect -;618 exponweib.rvs -;624 exponpow.mean -;625 exponpow.var -;626 exponpow.std -;627 exponpow.median -;628 exponpow.support -;629 exponpow.interval -;630 exponpow.stats -;631 exponpow.moment -;632 exponpow.entropy -;633 exponpow.expect -;634 exponpow.rvs -;640 gompertz.mean -;641 gompertz.var -;642 gompertz.std -;643 gompertz.median -;644 gompertz.support -;645 gompertz.interval -;646 gompertz.stats -;647 gompertz.moment -;648 gompertz.entropy -;649 gompertz.expect -;650 gompertz.rvs -;656 loglaplace.mean -;657 loglaplace.var -;658 loglaplace.std -;659 loglaplace.median -;660 loglaplace.support -;661 loglaplace.interval -;662 loglaplace.stats -;663 loglaplace.moment -;664 loglaplace.entropy -;665 loglaplace.expect -;666 loglaplace.rvs -;672 vonmises.mean -;673 vonmises.var -;674 vonmises.std -;675 vonmises.median -;676 vonmises.support -;677 vonmises.interval -;678 vonmises.stats -;679 vonmises.moment -;680 vonmises.entropy -;681 vonmises.expect -;682 vonmises.rvs -;688 nct.mean -;689 nct.var -;690 nct.std -;691 nct.median -;692 nct.support -;693 nct.interval -;694 nct.stats -;695 nct.moment -;696 nct.entropy -;697 nct.expect -;698 nct.rvs -;704 ncx2.mean -;705 ncx2.var -;706 ncx2.std -;707 ncx2.median -;708 ncx2.support -;709 ncx2.interval -;710 ncx2.stats -;711 ncx2.moment -;712 ncx2.entropy -;713 ncx2.expect -;714 ncx2.rvs -;720 ncf.mean -;721 ncf.var -;722 ncf.std -;723 ncf.median -;724 ncf.support -;725 ncf.interval -;726 ncf.stats -;727 ncf.moment -;728 ncf.entropy -;729 ncf.expect -;730 ncf.rvs -;736 skewnorm.mean -;737 skewnorm.var -;738 skewnorm.std -;739 skewnorm.median -;740 skewnorm.support -;741 skewnorm.interval -;742 skewnorm.stats -;743 skewnorm.moment -;744 skewnorm.entropy -;745 skewnorm.expect -;746 skewnorm.rvs -;752 johnsonsu.mean -;753 johnsonsu.var -;754 johnsonsu.std -;755 johnsonsu.median -;756 johnsonsu.support -;757 johnsonsu.interval -;758 johnsonsu.stats -;759 johnsonsu.moment -;760 johnsonsu.entropy -;761 johnsonsu.expect -;762 johnsonsu.rvs -;768 johnsonsb.mean -;769 johnsonsb.var -;770 johnsonsb.std -;771 johnsonsb.median -;772 johnsonsb.support -;773 johnsonsb.interval -;774 johnsonsb.stats -;775 johnsonsb.moment -;776 johnsonsb.entropy -;777 johnsonsb.expect -;778 johnsonsb.rvs -"
comptime STATS_DIST_ADDRESSES = 9
comptime STATS_DIST_INTS = 75
comptime STATS_DIST_FLOATS = 0
#: the largest order of `moment` (the recurrence's length; float64 moments overflow long before)
comptime DIST_ORDER_MAX = 10000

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
comptime _CHECK_CHUNK = 4096
comptime _MAX_ELEMENTS = 9007199254740992  # 2**53

comptime _W_ZERO = UInt64(0)
comptime _W_ONE = UInt64(0x3FF0000000000000)
comptime _W_HALF = UInt64(0x3FE0000000000000)
comptime _W_NEG_HALF = UInt64(0xBFE0000000000000)
comptime _W_INF = UInt64(0x7FF0000000000000)
comptime _W_NEG_INF = UInt64(0xFFF0000000000000)

#: `_count_bad`'s rules
comptime _CHECK_CONFIDENCE = 0  # outside [0, 1] (NaN passes, as SciPy's comparison lets it)
comptime _CHECK_SHAPE = 1       # not positive, not finite or NaN
comptime _CHECK_DF = 2          # not positive or NaN (Student's t takes an infinite df)
comptime _CHECK_SCALE = 3       # negative or NaN
comptime _CHECK_FINITE = 4      # not finite or NaN (a shape of any sign)
comptime _CHECK_COUNTED = 5     # negative, not finite or NaN (a noncentrality, vonmises' kappa)
comptime _CHECK_UNIT = 6        # outside [0, 1] or NaN (triang's c)
comptime _CHECK_NUMBER = 7      # NaN (truncnorm's a and b, whose order `_count_outside` reads)
comptime _CHECK_RULES = 8


def _shape_rule(d: Int, k: Int) -> Int:
    """The rule of distribution d's shape operand k (once per operand of an rvs call)."""
    if d < ST_MORE:
        return _CHECK_DF if d == ST_T else _CHECK_SHAPE
    var r = d - ST_MORE
    if r == CONT_GENEXTREME or r == CONT_GENPARETO or r == CONT_SKEWNORM:
        return _CHECK_FINITE
    if r == CONT_TRIANG:
        return _CHECK_UNIT
    if r == CONT_TRUNCNORM:
        return _CHECK_NUMBER
    if r == CONT_VONMISES or (r == CONT_NCX2 and k == 2) or (r == CONT_NCF and k == 5):
        return _CHECK_COUNTED
    if r == CONT_NCT:
        return _CHECK_DF if k == 1 else _CHECK_FINITE
    if (r == CONT_JOHNSONSU or r == CONT_JOHNSONSB) and k == 1:
        return _CHECK_FINITE
    return _CHECK_SHAPE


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
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[i])
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[i]


@always_inline
def _breaks[RULE: Int](v: Float64) -> Bool:
    """v breaks RULE."""
    comptime if RULE == _CHECK_CONFIDENCE:
        return v < 0.0 or v > 1.0
    elif RULE == _CHECK_SCALE:
        return not (v >= 0.0)
    elif RULE == _CHECK_DF:
        return not (v > 0.0)
    elif RULE == _CHECK_FINITE:
        return v - v != 0.0
    elif RULE == _CHECK_COUNTED:
        return not (v >= 0.0) or v - v != 0.0
    elif RULE == _CHECK_UNIT:
        return not (v >= 0.0 and v <= 1.0)
    elif RULE == _CHECK_NUMBER:
        return v != v
    else:
        return not (v > 0.0) or v - v != 0.0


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
                if _breaks[RULE](Float64(singles[i])):
                    found += 1
        else:
            var doubles = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
            for i in range(lo, hi):  # one chunk's elements
                if _breaks[RULE](doubles[i]):
                    found += 1
        counts[c] = found

    host_parallelize(one, chunks, count)
    var total = 0
    for c in range(chunks):  # small-loop(the chunks' counts)
        total += bad[c]
    return total


def _count_broken(address: Int, dtype: Int, count: Int, rule: Int) -> Int:
    """`_count_bad` of a rule known at the call (one compare per rule, once per operand)."""
    comptime for r in range(_CHECK_RULES):
        if rule == r:
            return _count_bad[r](address, dtype, count)
    return 0


def _count_outside[DIST: Int](plan: List[UInt64], a: F5IntPtr, count: Int) -> Int:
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
            if not _dist_ok[DIST](_operand(words, 1, i, first), _operand(words, 2, i, second), s3):
                found += 1
        counts[c] = found

    host_parallelize(one, chunks, count)
    var total = 0
    for c in range(chunks):  # small-loop(the chunks' counts)
        total += bad[c]
    _ = len(plan)  # read by the tasks through its address: named again past them
    return total


def _refuse_outside(op: Int, where: String, plan: List[UInt64], a: F5IntPtr, counts: List[Int], n: Int) raises:
    """The refusal of rvs' shape parameters for truncnorm and the rows of core/contin_laws.mojo, whose domains join several
    shapes: one check for scalar parameters, else one a draw."""
    var checked = n if counts[1] > 1 or counts[2] > 1 or counts[5] > 1 else min(n, 1)
    comptime for d in range(ST_MORE, ST_DISC_MORE):
        comptime if d == ST_MORE + CONT_TRUNCNORM or d >= ST_MORE + CONT_COUNT:
            if op // DM_STRIDE == d:
                if _count_outside[d](plan, a, checked) > 0:
                    raise Error(_domain_text(op, where))
                return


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
    return a[_A_UPPER] if k == _UPPER else a[k]


@always_inline
def _operand_dtype(q: F5IntPtr, k: Int) -> Int:
    return q[_I_UPPER_DTYPE] if k == _UPPER else q[_I_DTYPE + k]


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
    if a[_A_EXTRA] == 0:
        return base^
    var given = List[Int]()
    var lengths = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[_A_EXTRA])
    for k in range(q[_I_EXTRA_COUNT]):  # small-loop(the size's axes)
        var e = Int(lengths[k])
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


def _refuse_rvs_domain(op: Int, where: String, a: F5IntPtr, q: F5IntPtr, counts: List[Int]) raises:
    """SciPy's one refusal of rvs' arguments: a shape outside its domain or a scale below 0."""
    var bad = 0
    for k in range(1, _UPPER):  # small-loop(the shape and scale operands)
        if k == 3 or a[k] == 0 or not _operand_used(op, k):
            continue
        if k != 4 and op // DM_STRIDE >= ST_MORE + CONT_COUNT:
            continue  # (its shapes: `_refuse_outside`)
        var rule = _CHECK_SCALE if k == 4 else _shape_rule(op // DM_STRIDE, k)
        bad += _count_broken(a[k], q[_I_DTYPE + k], counts[k], rule)
    if bad > 0:
        raise Error(_domain_text(op, where))


def _domain_text(op: Int, where: String) -> String:
    """SciPy's words for a parameter outside its domain."""
    return ("ValueError: " + where + ": Domain error in arguments. The `scale` parameter must be positive for "
            + "all distributions, and many distributions have restrictions on shape parameters. Please see the "
            + "`scipy.stats." + _dist_name(op // DM_STRIDE) + "` documentation for details.")


def _order_check(where: String, address: Int, dtype: Int, rank: Int) raises:
    """moment's order, in SciPy's words: one non-negative integer."""
    if rank != 0:
        raise Error("ValueError: " + where + ": order must be one integer, got an array of rank " + String(rank))
    var v = _number(address, dtype, 0)
    if not (v >= -Float64(_MAX_ELEMENTS) and v <= Float64(_MAX_ELEMENTS)) or Float64(Int(v)) != v:
        raise Error("ValueError: Moment must be an integer.")
    if v < 0.0:
        raise Error("ValueError: Moment must be positive.")
    if v > Float64(DIST_ORDER_MAX):
        raise Error("ValueError: " + where + ": order must be at most " + String(DIST_ORDER_MAX))


def _run(op: Int, a: F5IntPtr, q: F5IntPtr, compute: NativeDescriptorCall) raises -> Int:
    var d = op // DM_STRIDE
    var m = op % DM_STRIDE
    var where = "mojolearn.stats." + _dist_name(d) + "." + _method_name(m)
    var plan = List[UInt64](length=TAILS_PLAN_WORDS, fill=UInt64(0))
    var shapes = List[List[Int]]()
    var present = List[Int]()
    var counts = List[Int](length=TAILS_OPERANDS, fill=0)
    for k in range(TAILS_OPERANDS):  # driver-loop: over the seven operand slots
        var base = TP_OPS + k * TP_OP_WORDS
        var used = _operand_used(op, k)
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
        var dtype = _operand_dtype(q, k)
        if dtype != MEMBER_F64 and dtype != MEMBER_F32:
            raise Error("TypeError: " + where + ": an argument is not a real numeric array (dtype code "
                        + String(dtype) + ")")
        var shape = _operand_shape(q, k)
        counts[k] = f5_count(shape)
        shapes.append(shape^)
        present.append(k)
    if m == DM_MOMENT:
        _order_check(where, a[0], q[_I_DTYPE], q[0])
    elif m == DM_INTERVAL and _count_bad[_CHECK_CONFIDENCE](a[0], q[_I_DTYPE], counts[0]) > 0:
        raise Error("ValueError: " + where + ": confidence must be between 0 and 1 inclusive")
    var result_shape = _broadcast(shapes)
    if m == DM_RVS:
        _refuse_rvs_domain(op, where, a, q, counts)
        result_shape = _rvs_shape(a, q, where, result_shape)
        for j in range(len(shapes)):  # small-loop(the parameters: their leading ones may pass the size's rank)
            shapes[j] = _without_leading_ones(shapes[j])
        # (lane w742: the flag was read as 1 for None, so a given seed drew seed 0's values)
        plan[TP_SEED] = UInt64(q[_I_SEED]) if q[_I_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, where)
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
        _put_operand(plan, present[j], shapes[j], _operand_dtype(q, present[j]), result_shape)
    plan[TP_N] = UInt64(n)
    plan[TP_RANK] = UInt64(len(result_shape))
    for k in range(len(result_shape)):  # driver-loop: over the result's axes
        plan[TP_EXT + k] = UInt64(result_shape[k])
    plan[TP_FLAG] = UInt64(1 if m == DM_EXPECT and q[_I_CONDITIONAL] != 0 else 0)
    if m == DM_RVS and (d == ST_MORE + CONT_TRUNCNORM or d >= ST_MORE + CONT_COUNT):
        _refuse_outside(op, where, plan, a, counts, n)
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
        var letters = fn_text(a[_A_EXTRA], q[_I_EXTRA_COUNT]) if a[_A_EXTRA] != 0 else String("mv")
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
            var func = q[_I_FUNC]
            codes.append(DK_EXPECT if func == 0 else (DK_EXPECT_SQUARE if func == 1 else DK_EXPECT_LOG))
        else:
            codes.append(DK_RVS)
    var fields = List[ResultArray]()
    for f in range(len(names)):  # driver-loop: over the answered arrays (at most four), one compute call each
        fields.append(f5_field(names[f].copy(), MEMBER_F64, result_shape, False))
        if n == 0:
            continue
        plan[TP_C0] = c0[f]
        plan[TP_C1] = c1[f]
        var addresses: List[Int] = [Int(plan.unsafe_ptr()), a[0] if _operand_used(op, 0) else 0, a[1], a[2], a[3],
                                    a[4], a[5] if _operand_used(op, 5) else 0, f5_addr(fields[f]),
                                    a[_A_UPPER] if m == DM_EXPECT else 0]
        var ints: List[Int] = [n]
        _ = native_descriptor_call(compute, DK_STRIDE * d + codes[f], addresses, ints, List[Float64]())
    _ = len(plan)  # read by the compute entry through its address: named again past the calls
    var handle_at = List[Int](length=1, fill=0)
    f5_mint(fields^, Int(handle_at.unsafe_ptr()))
    return handle_at[0]


def stats_dist_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != STATS_DIST_ADDRESSES or np != STATS_DIST_INTS or nf != STATS_DIST_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: mojolearn.stats distributions entry: the request layout differs")
        # (lane w731) a discrete distribution serves mean, var, std and stats; a continuous one all
        if (operation < 0 or operation >= DM_STRIDE * ST_DIST_COUNT or operation % DM_STRIDE >= DM_COUNT
                or (dist_discrete(operation // DM_STRIDE) and operation % DM_STRIDE > DM_STD
                    and operation % DM_STRIDE != DM_STATS)):
            raise Error("RuntimeError: mojolearn.stats distributions entry: unknown operation " + String(operation))
        var a = F5IntPtr(unsafe_from_address=aa)
        var q = F5IntPtr(unsafe_from_address=pp)
        if not a[_A_COMPUTE]:
            raise Error("RuntimeError: mojolearn.stats distributions entry: no compute entry on this column")
        var compute = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[_A_COMPUTE])[0]
        F5IntPtr(unsafe_from_address=result)[] = _run(operation, a, q, compute)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
