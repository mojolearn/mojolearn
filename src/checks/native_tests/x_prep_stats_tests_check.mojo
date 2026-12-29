# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The statistics functions' programs (lane stats-kit-1, 2026-11-29; bindings/stats_tests_run.mojo builders and, since
lane stats-kit-2, its float64 tail passes `st_rank_tails` / `st_t_tails`;
x_prep/stats_tests.mojo units) on the host program runner (x_prep/host/program.mojo `run_program_host_ptr`, the
same units the device launches one thread each), against hand-computed values.

    Mann-Whitney (SciPy's documentation example): males {19, 22, 16, 29, 24}, females {20, 11, 17, 12}. Pooled
        ranks give R1 = 32, U1 = 17, mu = 10, s = sqrt(5 * 4 * 10 / 12) = 4.0824829. Asymptotic two-sided p with
        the continuity correction 0.11134688653314041, without it 0.0864107329737 (z = 7 / s = 1.7146428, also
        ranksums' z). Exact: U = max(17, 3) = 17, sf(17) = cdf(3) = (1 + 1 + 2 + 3) / C(9, 4) = 7 / 126, two-sided
        1/9; females 'less': U1 = 3, sf(U2 = 17) = 1/18.
    Wilcoxon signed-rank (SciPy's example) d = 6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75:
        r- = 10 + 14 = 24, r+ = 96; exact two-sided 2 * 676 / 2^15 = 0.041259765625, 'greater' 0.0206298828125;
        asymptotic z = (96 - 60) / sqrt(15 * 16 * 31 / 24) = 2.0446665.
    Zeros: d = 0, 0, 1, -2, 3, 4, -5, 6. 'wilcox': ranks 1 .. 6 of the six nonzero, r+ = 14, r- = 7, z = 3.5 /
        sqrt(22.75) = 0.7337994; 'auto' (zeros, 8 samples) the sign-flip enumeration: #(subset sums of
        {1 .. 6} <= 7) = 18 of 64, two-sided 0.5625. 'pratt': zeros take ranks 1.5, r+ = 22, r- = 11, mean 18 -
        1.5, se^2 = (1224 - 30) / 24, z = 5.5 / 7.0533680 = 0.7797694. 'zsplit': r+ = 23.5, r- = 12.5, the zeros'
        tie T = 6, se^2 = (1224 - 3) / 24, z = 5.5 / 7.1326713 = 0.7711053.
    t-tests: females against males (SciPy's example): Student t = -2.239334696520584, 'less' p =
        0.030068441095757924, df 7, se = sqrt(152 / 7 * 0.45) = 3.1259284, estimate -7; Welch t = -7 / sqrt(4.5 +
        4.9) = -2.2831516, df = 9.4^2 / (4.5^2 / 3 + 4.9^2 / 4) = 6.9288375. Yuen (SciPy's example, trim 0.2) a =
        56, 128.6, 12, 123.8, 64.34, 78, 763.3, b = 1.1, 2.9, 4.2: t = 3.4463884028073513, p = 0.01369338726499547,
        df 6. One sample {5.1, 4.9, 5.6, 5.8, 6.0} against 5: t = 0.48 / sqrt(0.217 / 5) = 2.3040755, df 4.
        Paired {5, 6, 7, 9} - {4, 6.5, 5, 7} = {1, -0.5, 2, 2}: t = 1.125 / sqrt(1.3958333 / 4) = 1.9044331, df 3.
    Corrections (float64, core/padjust64.mojo, lane stats-kit-2) of [0.01, 0.04, 0.03, 0.2]: Benjamini-Hochberg [0.04, 0.0533333, 0.0533333, 0.2]; Yekutieli
        times 25 / 12; Holm [0.04, 0.09, 0.09, 0.2]; Holm-Sidak [0.03940399, 0.087327, 0.087327, 0.2]; Sidak
        [0.03940399, 0.15065344, 0.11470719, 0.5904]; Bonferroni [0.04, 0.16, 0.12, 0.8].
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from x_prep.common import FP, IP
from x_prep.host.program import run_program_host_ptr
from x_prep.prep_encode_prog_run import EncProgram, ENC_STAGE_WORDS
from core.padjust_words import (
    PW, PB, PJ_CHUNK, MT_OK, MT_OOPS, MT_HOMMEL, MT_SIMES_HOCHBERG, MT_FDR_TSBH, MT_FDR_TSBKY, MT_FDR_GBS, MT_LFDR, pj_set_serial,
    pj_set_words, pj_step, mt_hommel_c_unit, mt_hommel_fold_unit,
)
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_TWO, D64_INF, D64_NEG_INF, dabs, dadd, dsub, dmul, ddiv, dexp, dlog, dlt, dle, dgt, dfrom_int, deq, dv, dw,
)
from core.special_d64 import sd_ndtri
from core.tails_d64 import d_normal_past_30, d_normal_sf2
from x_prep.stats_kde import kd_box_unit
from x_prep.stats_ktests import sk_normaltest_unit, sk_shapiro_fin_unit
from x_prep.stats_measures import SM_CS_VAR, _get_d, _put_d
from core.d64_math import dpow
from x_prep.host.padjust_host import sc_multitest_host
from std.builtin.sort import sort
from core.padjust64 import harmonic, padjust_set, padjust_set_wide, ADJ_BONFERRONI, ADJ_SIDAK, ADJ_HOLM, ADJ_HOLM_SIDAK, ADJ_BH, ADJ_BY
from core.tails64 import student_ppf, student_p
from x_prep.stats_tests_run import (
    StOperand, StPlan, rank_sum_stage, signed_rank_stage, ttest_ind_stage, ttest_one_stage, st_rank_tails,
    st_t_tails, resample_stage, ST_RS_MWU, ST_RS_WILCOXON, ST_RS_TTEST,
)
from core.msel_split_words import StResample  # audit layer-ens: moved from x_prep/stats_tests_run.mojo
from x_prep.stats_tests import (
    ST_ALT_TWO, ST_ALT_LESS, ST_ALT_GREATER, ST_F_CONT, ST_F_OMIT, ST_F_MWU, ST_M_ASYMPTOTIC, ST_M_EXACT,
    ST_M_AUTO, ST_F_FITS, ST_Z_SHIFT, ST_Z_WILCOX, ST_Z_PRATT, ST_Z_ZSPLIT, ST_T_WELCH, ST_T_STUDENT,
)

comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _close(got: Float32, want: Float64, tol: Float64, what: String) raises:
    require(abs(Float64(got) - want) <= tol, what + ": " + String(got) + ", expected " + String(want))


def _close(got: Float64, want: Float64, tol: Float64, what: String) raises:
    require(abs(got - want) <= tol, what + ": " + String(got) + ", expected " + String(want))


def _rank_out(arena: List[Float32], plan: StPlan, alt: Int) -> List[Float64]:
    """[statistic, p-value, z, NaN flag] of one feature: the door's float64 tail pass (`st_rank_tails`)."""
    var vals = List[Float64](length=3, fill=0.0)
    var base = Int(vals.unsafe_ptr())
    st_rank_tails(Int(arena.unsafe_ptr()), plan.out, 1, alt, _F64P(unsafe_from_address=base),
                  _F64P(unsafe_from_address=base + 8), _F64P(unsafe_from_address=base + 16))
    var flag = Float64(Int(bitcast[DType.int32](arena[plan.flag])))
    var out: List[Float64] = [vals[0], vals[1], vals[2], flag]
    return out^


struct _Prog(Movable):
    """A typed program and the caller buffers its input records name (owner i = buffers[i])."""
    var prog: EncProgram
    var buffers: List[List[Float32]]

    def __init__(out self):
        self.prog = EncProgram(False)
        self.buffers = List[List[Float32]]()

    def own(mut self, var values: List[Float32]) -> Int:
        self.buffers.append(values^)
        return len(self.buffers) - 1

    def run(mut self) raises -> List[Float32]:
        """The arena with every input record's words in place (bit for bit), after the program ran."""
        var arena = List[Float32](length=max(self.prog.host, 1), fill=Float32(0))
        var dst = _U32P(unsafe_from_address=Int(arena.unsafe_ptr()))
        for i in range(len(self.prog.inputs)):  # small-loop: the program's input records
            var rec = self.prog.inputs[i]
            var src: _U32P
            if rec.owner >= 0:
                src = _U32P(unsafe_from_address=Int(self.buffers[rec.owner].unsafe_ptr()))
            else:
                src = _U32P(unsafe_from_address=rec.address)
            for w in range(rec.words):  # small-loop: one record's words
                dst[rec.offset + w] = src[w]
        var words = self.prog.stage_words()
        run_program_host_ptr(FP(unsafe_from_address=Int(arena.unsafe_ptr())), len(arena),
                             IP(unsafe_from_address=Int(words.unsafe_ptr())), len(words) // ENC_STAGE_WORDS)
        _ = words^
        return arena^


def _vec(mut p: _Prog, var values: List[Float32]) -> StOperand:
    var n = len(values)
    return StOperand(p.own(values^), n, n, 1, 0)


def _males() -> List[Float32]:
    var v: List[Float32] = [19.0, 22.0, 16.0, 29.0, 24.0]
    return v^


def _females() -> List[Float32]:
    var v: List[Float32] = [20.0, 11.0, 17.0, 12.0]
    return v^


def _mwu(var x: List[Float32], var y: List[Float32], flags: Int, kmax: Int, par: Int = 0) raises -> List[Float64]:
    var p = _Prog()
    var xo = _vec(p, x^)
    var yo = _vec(p, y^)
    var plan = rank_sum_stage(p.prog, xo, yo, 1, flags, (flags & ST_F_MWU) != 0, kmax, par)
    var arena = p.run()
    return _rank_out(arena, plan, flags & 3)


def test_mannwhitneyu_asymptotic() raises:
    var r = _mwu(_males(), _females(), ST_F_MWU + ST_F_CONT + ST_M_ASYMPTOTIC + ST_ALT_TWO, -1)
    _close(r[0], 17.0, 0.0, "U1")
    _close(r[1], 0.11134688653314041, 2e-6, "two-sided p with the continuity correction")
    var r2 = _mwu(_males(), _females(), ST_F_MWU + ST_M_ASYMPTOTIC, -1)
    _close(r2[1], 0.0864107329737, 2e-6, "two-sided p without it")
    _close(r2[2], 1.7146428199482247, 2e-6, "z")


def test_mannwhitneyu_exact() raises:
    var r = _mwu(_males(), _females(), ST_F_MWU + ST_M_EXACT + ST_F_FITS, 10)
    _close(r[1], 1.0 / 9.0, 1e-7, "exact two-sided p (7 / 126, doubled)")
    var less = _mwu(_females(), _males(), ST_F_MWU + ST_M_EXACT + ST_F_FITS + ST_ALT_LESS, 10)
    _close(less[0], 3.0, 0.0, "females' U1")
    _close(less[1], 1.0 / 18.0, 1e-7, "exact 'less' p")
    # 'auto': a sample of at most 8 and no ties: the exact counts
    var auto_ = _mwu(_males(), _females(), ST_F_MWU + ST_M_AUTO + ST_F_FITS, 10)
    _close(auto_[1], 1.0 / 9.0, 1e-7, "'auto' takes the exact test")


def test_ranksums() raises:
    var r = _mwu(_males(), _females(), ST_ALT_TWO, -1)
    _close(r[0], 1.7146428199482247, 2e-6, "ranksums z")
    _close(r[1], 0.0864107329737, 2e-6, "ranksums two-sided p")
    var g = _mwu(_males(), _females(), ST_ALT_GREATER, -1)
    _close(g[1], 0.04320536648685, 2e-6, "ranksums 'greater' p")


def test_rank_sum_nan_policy() raises:
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var xs: List[Float32] = [19.0, nan, 22.0, 16.0, 29.0, 24.0]
    var omit = _mwu(xs^, _females(), ST_F_MWU + ST_F_CONT + ST_F_OMIT + ST_M_ASYMPTOTIC, -1)
    _close(omit[0], 17.0, 0.0, "U1 with the NaN left out")
    _close(omit[1], 0.11134688653314041, 2e-6, "p with the NaN left out")
    require(omit[3] == 1.0, "the NaN flag is set")
    var xs2: List[Float32] = [19.0, nan, 22.0, 16.0, 29.0, 24.0]
    var prop = _mwu(xs2^, _females(), ST_F_MWU + ST_F_CONT + ST_M_ASYMPTOTIC, -1)
    require(prop[0] != prop[0] and prop[1] != prop[1], "'propagate' gives NaN")


def _sr(var d: List[Float32], flags: Int, zmode: Int, hw: Int, par: Int = 0) raises -> List[Float64]:
    var p = _Prog()
    var xo = _vec(p, d^)
    var plan = signed_rank_stage(p.prog, xo, xo.copy(), False, 1, flags + (zmode << ST_Z_SHIFT), zmode,
                                 zmode == ST_Z_WILCOX, hw, par)
    var arena = p.run()
    return _rank_out(arena, plan, flags & 3)


def _doc_d() -> List[Float32]:
    var v: List[Float32] = [6.0, 8.0, 14.0, 16.0, 23.0, 24.0, 28.0, 29.0, 41.0, -48.0, 49.0, 56.0, 60.0, -67.0, 75.0]
    return v^


def _zeros_d() -> List[Float32]:
    var v: List[Float32] = [0.0, 0.0, 1.0, -2.0, 3.0, 4.0, -5.0, 6.0]
    return v^


def test_wilcoxon_exact_and_asymptotic() raises:
    var hw = 2 * ((15 * 16 // 2) // 2 + 1)
    var two = _sr(_doc_d(), ST_M_AUTO, ST_Z_WILCOX, hw)
    _close(two[0], 24.0, 0.0, "two-sided statistic min(r+, r-)")
    _close(two[1], 0.041259765625, 1e-7, "'auto' exact two-sided p")
    var gr = _sr(_doc_d(), ST_M_EXACT + ST_ALT_GREATER, ST_Z_WILCOX, hw)
    _close(gr[0], 96.0, 0.0, "'greater' statistic r+")
    _close(gr[1], 0.0206298828125, 1e-7, "exact 'greater' p")
    var asy = _sr(_doc_d(), ST_M_ASYMPTOTIC, ST_Z_WILCOX, 0)
    _close(asy[2], -2.0446626032894333, 2e-6, "asymptotic z (two-sided: -|z|)")


def test_wilcoxon_zero_methods() raises:
    var w = _sr(_zeros_d(), ST_M_ASYMPTOTIC + ST_ALT_GREATER, ST_Z_WILCOX, 0)
    _close(w[0], 14.0, 0.0, "'wilcox' r+")
    _close(w[2], 0.7337994, 2e-6, "'wilcox' z")
    var pr = _sr(_zeros_d(), ST_M_ASYMPTOTIC + ST_ALT_GREATER, ST_Z_PRATT, 0)
    _close(pr[0], 22.0, 0.0, "'pratt' r+")
    _close(pr[2], 0.7797694, 2e-6, "'pratt' z")
    var zs = _sr(_zeros_d(), ST_M_ASYMPTOTIC + ST_ALT_GREATER, ST_Z_ZSPLIT, 0)
    _close(zs[0], 23.5, 0.0, "'zsplit' r+")
    _close(zs[2], 0.7710996009560598, 2e-6, "'zsplit' z")
    # 'auto' with zeros and 8 samples: the sign-flip enumeration of the six nonzero
    var perm = _sr(_zeros_d(), ST_M_AUTO, ST_Z_WILCOX, 2 * ((8 * 9 // 2) // 2 + 1))
    _close(perm[0], 7.0, 0.0, "two-sided statistic")
    _close(perm[1], 0.5625, 1e-7, "sign-flip two-sided p (2 * 18 / 64)")


def _t_out(arena: List[Float32], plan: StPlan, alt: Int) -> List[Float64]:
    """The five float64 results of one feature (statistic, p-value, df, standard error, estimate): the door's
    float64 tail pass (`st_t_tails`)."""
    var vals = List[Float64](length=5, fill=0.0)
    st_t_tails(Int(arena.unsafe_ptr()), plan.out, 1, alt, _F64P(unsafe_from_address=Int(vals.unsafe_ptr())))
    return vals^


def _t_two(var a: List[Float32], var b: List[Float32], flags: Int, kind: Int,
           trim_g: List[Int], par: Int = 0) raises -> List[Float64]:
    var p = _Prog()
    var xo = _vec(p, a^)
    var yo = _vec(p, b^)
    var plan = ttest_ind_stage(p.prog, xo, yo, 1, flags, kind, trim_g, par)
    var arena = p.run()
    return _t_out(arena, plan, flags & 3)


def test_ttest_ind() raises:
    var none = List[Int]()
    var s = _t_two(_females(), _males(), ST_ALT_LESS, ST_T_STUDENT, none)
    _close(s[0], -2.239334696520584, 2e-6, "Student t")
    _close(s[1], 0.030068441095757924, 5e-6, "Student 'less' p")
    _close(s[2], 7.0, 0.0, "Student df")
    _close(s[3], 3.1259284, 2e-6, "Student standard error")
    _close(s[4], -7.0, 0.0, "estimate")
    var w = _t_two(_females(), _males(), ST_ALT_TWO, ST_T_WELCH, none)
    _close(w[0], -2.2831482556870477, 2e-6, "Welch t")  # -7 / 3.0659419433511785 (float64)
    _close(w[2], 6.9288375, 2e-5, "Welch df")
    _close(w[3], 3.0659419, 2e-6, "Welch standard error")
    var a: List[Float32] = [56.0, 128.6, 12.0, 123.8, 64.34, 78.0, 763.3]
    var b: List[Float32] = [1.1, 2.9, 4.2]
    var g: List[Int] = [0, 0, 0, 0, 0, 1, 1, 1]
    var y = _t_two(a^, b^, ST_ALT_TWO, ST_T_STUDENT, g)
    _close(y[0], 3.4463884028073513, 3e-4, "Yuen t")
    _close(y[1], 0.01369338726499547, 5e-6, "Yuen p")
    _close(y[2], 6.0, 0.0, "Yuen df")


def test_ttest_one_and_paired() raises:
    var p = _Prog()
    var av: List[Float32] = [5.1, 4.9, 5.6, 5.8, 6.0]
    var xo = _vec(p, av^)
    var plan = ttest_one_stage(p.prog, xo, xo.copy(), False, 1, ST_ALT_TWO, xo.copy(), False, 5.0)
    var arena = p.run()
    _close(arena[plan.out], 2.3040755, 2e-5, "one-sample t")
    _close(arena[plan.out + 2], 4.0, 0.0, "one-sample df")
    # SciPy's ttest_1samp: TtestResult(estimate=mean), 27.4 / 5 = 5.48 (not mean - popmean = 0.48)
    _close(arena[plan.out + 4], 5.48, 1e-6, "one-sample estimate")
    var q = _Prog()
    var a: List[Float32] = [5.0, 6.0, 7.0, 9.0]
    var b: List[Float32] = [4.0, 6.5, 5.0, 7.0]
    var ao = _vec(q, a^)
    var bo = _vec(q, b^)
    var plan2 = ttest_one_stage(q.prog, ao, bo, True, 1, ST_ALT_TWO, ao.copy(), False, 0.0)
    var arena2 = q.run()
    _close(arena2[plan2.out], 1.9044331, 2e-5, "paired t")
    _close(arena2[plan2.out + 2], 3.0, 0.0, "paired df")
    _close(arena2[plan2.out + 4], 1.125, 1e-6, "paired estimate")


def test_sample_route_known_values() raises:
    """Lane devices-gaps-a: the sample route (bindings/stats_tests_run.mojo `st_par_chunk`, forced here with chunks
    and fold groups of 2 and 3, so a fold runs several levels and a chunk straddles the two samples) gives the
    hand-computed values above: the exact integers (U, r+, the exact counts) equal, the float folds within the
    same tolerances."""
    for par in range(2, 4):  # small-loop: two forced chunk sizes
        var r = _mwu(_males(), _females(), ST_F_MWU + ST_F_CONT + ST_M_ASYMPTOTIC + ST_ALT_TWO, -1, par)
        _close(r[0], 17.0, 0.0, "sample route U1")
        _close(r[1], 0.11134688653314041, 2e-6, "sample route two-sided p with the continuity correction")
        var ex = _mwu(_males(), _females(), ST_F_MWU + ST_M_EXACT + ST_F_FITS, 10, par)
        _close(ex[1], 1.0 / 9.0, 1e-7, "sample route exact two-sided p")
        var rs = _mwu(_males(), _females(), ST_ALT_GREATER, -1, par)
        _close(rs[1], 0.04320536648685, 2e-6, "sample route ranksums 'greater' p")
        var nan = bitcast[DType.float32](UInt32(0x7FC00000))
        var xs: List[Float32] = [19.0, nan, 22.0, 16.0, 29.0, 24.0]
        var omit = _mwu(xs^, _females(), ST_F_MWU + ST_F_CONT + ST_F_OMIT + ST_M_ASYMPTOTIC, -1, par)
        _close(omit[0], 17.0, 0.0, "sample route U1 with the NaN left out")
        require(omit[3] == 1.0, "sample route NaN flag")
        var hw = 2 * ((15 * 16 // 2) // 2 + 1)
        var two = _sr(_doc_d(), ST_M_AUTO, ST_Z_WILCOX, hw, par)
        _close(two[0], 24.0, 0.0, "sample route min(r+, r-)")
        _close(two[1], 0.041259765625, 1e-7, "sample route exact signed-rank p")
        var asy = _sr(_doc_d(), ST_M_ASYMPTOTIC, ST_Z_WILCOX, 0, par)
        _close(asy[2], -2.0446626032894333, 2e-6, "sample route asymptotic z")
        var pr = _sr(_zeros_d(), ST_M_ASYMPTOTIC + ST_ALT_GREATER, ST_Z_PRATT, 0, par)
        _close(pr[0], 22.0, 0.0, "sample route 'pratt' r+")
        _close(pr[2], 0.7797694, 2e-6, "sample route 'pratt' z")
        var zs = _sr(_zeros_d(), ST_M_ASYMPTOTIC + ST_ALT_GREATER, ST_Z_ZSPLIT, 0, par)
        _close(zs[0], 23.5, 0.0, "sample route 'zsplit' r+")
        _close(zs[2], 0.7710996009560598, 2e-6, "sample route 'zsplit' z")
        var perm = _sr(_zeros_d(), ST_M_AUTO, ST_Z_WILCOX, 2 * ((8 * 9 // 2) // 2 + 1), par)
        _close(perm[1], 0.5625, 1e-7, "sample route sign-flip p")
        var none = List[Int]()
        var s = _t_two(_females(), _males(), ST_ALT_LESS, ST_T_STUDENT, none, par)
        _close(s[0], -2.239334696520584, 2e-6, "sample route Student t")
        _close(s[2], 7.0, 0.0, "sample route Student df")
        var w = _t_two(_females(), _males(), ST_ALT_TWO, ST_T_WELCH, none, par)
        _close(w[2], 6.9288375, 2e-5, "sample route Welch df")
        var a: List[Float32] = [56.0, 128.6, 12.0, 123.8, 64.34, 78.0, 763.3]
        var b: List[Float32] = [1.1, 2.9, 4.2]
        var g: List[Int] = [0, 0, 0, 0, 0, 1, 1, 1]
        var y = _t_two(a^, b^, ST_ALT_TWO, ST_T_STUDENT, g, par)
        _close(y[0], 3.4463884028073513, 3e-4, "sample route Yuen t")
        _close(y[2], 6.0, 0.0, "sample route Yuen df")
        var p = _Prog()
        var av: List[Float32] = [5.1, 4.9, 5.6, 5.8, 6.0]
        var xo = _vec(p, av^)
        var plan = ttest_one_stage(p.prog, xo, xo.copy(), False, 1, ST_ALT_TWO, xo.copy(), False, 5.0, par)
        var arena = p.run()
        _close(arena[plan.out], 2.3040755, 2e-5, "sample route one-sample t")
        var q = _Prog()
        var a2: List[Float32] = [5.0, 6.0, 7.0, 9.0]
        var b2: List[Float32] = [4.0, 6.5, 5.0, 7.0]
        var ao = _vec(q, a2^)
        var bo = _vec(q, b2^)
        var plan2 = ttest_one_stage(q.prog, ao, bo, True, 1, ST_ALT_TWO, ao.copy(), False, 0.0, par)
        var arena2 = q.run()
        _close(arena2[plan2.out], 1.9044331, 2e-5, "sample route paired t")
        _close(arena2[plan2.out + 4], 1.125, 1e-6, "sample route paired estimate")


def test_student_quantile() raises:
    """Lane stats-kit-2: the t quantiles confidence_interval() reads (core/tails64.mojo `student_ppf`): the table
    values t(0.975; 4) = 2.7764451051977987, t(0.975; 7) = 2.3646242515927847 (the printed table's 2.364624251 rounds the 10th digit), t(0.95; 1) = 6.313751514675043,
    and the round trip through the float64 Student tail."""
    _close(student_ppf(0.975, 4.0), 2.7764451051977987, 1e-12, "t(0.975; 4)")
    _close(student_ppf(0.975, 7.0), 2.3646242515927847, 1e-12, "t(0.975; 7)")  # 40-digit root of I_x(3.5, 1/2) = 0.05
    _close(student_ppf(0.95, 1.0), 6.313751514675043, 1e-11, "t(0.95; 1)")
    _close(student_ppf(0.025, 4.0), -2.7764451051977987, 1e-12, "t(0.025; 4)")
    _close(student_p(student_ppf(0.9, 6.9288375), 6.9288375, ST_ALT_LESS), 0.9, 1e-13, "the round trip")


def _ps() -> List[Float64]:
    var v: List[Float64] = [0.01, 0.04, 0.03, 0.2]
    return v^


def _adj(method: Int, cm: Float64, returnsorted: Bool) -> List[Float64]:
    """The float64 correction of `_ps()` (core/padjust64.mojo `padjust_set`, the door's call)."""
    var p = _ps()
    var q = List[Float64](length=4, fill=0.0)
    var s = List[Float64](length=4, fill=0.0)
    padjust_set(_F64P(unsafe_from_address=Int(p.unsafe_ptr())), 1, 4, method, cm,
                _F64P(unsafe_from_address=Int(q.unsafe_ptr())), 1, False, returnsorted,
                _F64P(unsafe_from_address=Int(s.unsafe_ptr())), 1)
    _ = p^
    _ = s^
    return q^


def test_word_bodies_match_the_host_set() raises:
    """lane gpu-owed: core/padjust_words.mojo `pj_set_serial` (the device's one-set-per-thread body) gives
    `padjust_set`'s words for every padjust method, and multipletests' stages give BH's values and step-up rejects."""
    for method in range(6):  # small-loop: the six padjust methods
        var cm = 25.0 / 12.0 if method == ADJ_BY else 1.0
        var host = _adj(method, cm, False)
        var p = _ps()
        var dst = List[UInt64](length=4, fill=0)
        var work = List[UInt64](length=pj_set_words(4), fill=0)
        pj_set_serial(PW(unsafe_from_address=Int(p.unsafe_ptr())), 1, 4, method, bitcast[DType.uint64](cm),
                      PW(unsafe_from_address=Int(dst.unsafe_ptr())), 1, PW(unsafe_from_address=Int(work.unsafe_ptr())))
        for i in range(4):  # small-loop: the four values
            require(dst[i] == bitcast[DType.uint64](host[i]), "pj_set_serial word " + String(i) + " method " + String(method))
        _ = p^
        _ = work^
    var srt: List[Float64] = [0.01, 0.03, 0.04, 0.2]
    var got = _mt_staged(srt, ADJ_BH, 4, 0.05, 1.0)
    require(got[2][0] == UInt64(MT_OK), "status")
    require(bitcast[DType.float64](got[0][0]) == 0.04 and got[1][0] == 1 and got[1][3] == 0, "BH at 0.05")


# ---------------------------------------------------------------- multipletests in stages (lane gpu-owed-2)
#
# The oracle: lane gpu-owed's `mt_sorted_words` (core/padjust_words.mojo before lane gpu-owed-2), the serial rules
# statement for statement, kept here only as the reference the staged units must reproduce word for word.

def _oracle_step_up(srt: PW, m: Int, alpha: D64, cm: D64, reject: PB) -> Int:
    """fdrcorrection's rule (:423-426): the last p_(l) <= ecdffactor_l alpha, ecdffactor = (l + 1) / m [/ cm], and
    every position before it rejected. Returns the rejection count."""
    var fm = dfrom_int(m)
    var last = -1
    for l in range(m):  # serial by nature: the step-up's last passing position (one set)
        var e = ddiv(dfrom_int(l + 1), fm)
        if not deq(cm, D64_ONE):
            e = ddiv(e, cm)
        if dle(srt[l], dmul(e, alpha)):
            last = l
    for l in range(m):  # the set's positions: the decisions
        reject[l] = UInt8(1) if l <= last else UInt8(0)
    return last + 1


def _oracle_clip(q: PW, m: Int):
    for l in range(m):  # the set's positions: statsmodels :312-313
        if dgt(q[l], D64_ONE):
            q[l] = D64_ONE


def _oracle_sorted_words(srt: PW, m: Int, method: Int, alpha: D64, maxiter: Int, cm: D64, sidak_level: D64,
                    bonf_level: D64, q: PW, reject: PB) -> Int:
    """statsmodels' `multipletests` on the m ascending p-values `srt` (core/multitest64.mojo's rules): the corrected
    values into q, the reject flags into `reject`. MT_HOMMEL: q holds `mt_hommel_fold_unit`'s values on entry (the
    two passes ran first). Returns MT_OK, or MT_OOPS for statsmodels' two-stage assertion."""
    if m == 0:
        return MT_OK
    var fm = dfrom_int(m)
    if method <= ADJ_BY:
        pj_step(srt, m, method, cm, q)
        if method == ADJ_BONFERRONI or method == ADJ_SIDAK:
            var level = bonf_level if method == ADJ_BONFERRONI else sidak_level
            for l in range(m):  # the set's positions
                reject[l] = UInt8(1) if dle(srt[l], level) else UInt8(0)
        elif method == ADJ_HOLM or method == ADJ_HOLM_SIDAK:
            var stop = m
            for l in range(m):  # serial by nature: the step-down's first non-rejection (one set)
                var k = dfrom_int(m - l)
                var level: D64
                if method == ADJ_HOLM:
                    level = ddiv(alpha, k)
                else:
                    level = dsub(D64_ONE, dpow(dsub(D64_ONE, alpha), ddiv(D64_ONE, k)))
                if dgt(srt[l], level):
                    stop = l
                    break
            for l in range(m):  # the set's positions: the decisions
                reject[l] = UInt8(1) if l < stop else UInt8(0)
        else:
            _ = _oracle_step_up(srt, m, alpha, cm, reject)
        return MT_OK
    if method == MT_SIMES_HOCHBERG:
        var last = -1
        for l in range(m):  # serial by nature: the step-up's last passing position (one set)
            if dle(srt[l], ddiv(alpha, dfrom_int(m - l))):
                last = l
        var running = D64_ZERO
        var l = m - 1
        while l >= 0:  # serial by nature: the running minimum from the top (one set)
            var v = dmul(dfrom_int(m - l), srt[l])
            running = v if (l == m - 1 or dlt(v, running)) else running
            q[l] = running
            reject[l] = UInt8(1) if l <= last else UInt8(0)
            l -= 1
        _oracle_clip(q, m)
        return MT_OK
    if method == MT_HOMMEL:
        for l in range(m):  # the set's positions: the decisions, before the clip as :267
            reject[l] = UInt8(1) if dle(q[l], alpha) else UInt8(0)
        _oracle_clip(q, m)
        return MT_OK
    if method == MT_FDR_GBS:
        var running = D64_ZERO
        for l in range(m):  # serial by nature: the running maximum from the bottom (one set)
            var i = dfrom_int(l + 1)
            var v = ddiv(dmul(ddiv(dsub(dadd(fm, D64_ONE), i), i), srt[l]), dsub(D64_ONE, srt[l]))
            running = v if (l == 0 or dgt(v, running)) else running
            q[l] = running
        var low = D64_ZERO
        var l = m - 1
        while l >= 0:  # serial by nature: the running minimum from the top (one set)
            low = q[l] if (l == m - 1 or dlt(q[l], low)) else low
            q[l] = low
            reject[l] = UInt8(1) if dle(low, alpha) else UInt8(0)
            l -= 1
        _oracle_clip(q, m)
        return MT_OK
    # the two-stage FDR methods (fdrcorrection_twostage :682-751): BH's corrected values do not depend on alpha
    var bky = method == MT_FDR_TSBKY
    var fact = dadd(D64_ONE, alpha) if bky else D64_ONE
    var alpha_prime = ddiv(alpha, fact) if bky else alpha
    pj_step(srt, m, ADJ_BH, D64_ONE, q)
    var r1 = _oracle_step_up(srt, m, alpha_prime, D64_ONE, reject)
    if r1 == 0 or r1 == m:
        for l in range(m):  # the set's positions
            q[l] = dmul(q[l], fact)
    else:
        var ri_old = r1
        var ri = r1
        var ntests0 = fm
        var it = 0
        while it < maxiter:  # driver-loop: over the procedure's stages (at most maxiter)
            ntests0 = dsub(fm, dfrom_int(ri_old))
            var alpha_star = ddiv(dmul(alpha_prime, fm), ntests0)
            ri = _oracle_step_up(srt, m, alpha_star, D64_ONE, reject)
            if it >= maxiter - 1 or ri == ri_old:
                break
            if ri < ri_old:
                return MT_OOPS
            ri_old = ri
            it += 1
        var shrink = ddiv(dmul(ntests0, D64_ONE), fm)
        for l in range(m):  # the set's positions
            q[l] = dmul(q[l], shrink)
            if bky:
                q[l] = dmul(q[l], dadd(D64_ONE, alpha))
    _oracle_clip(q, m)
    return MT_OK


def _mt_staged(srt: List[Float64], method: Int, maxiter: Int, alpha: Float64, cm: Float64) raises -> Tuple[
        List[UInt64], List[UInt8], List[UInt64]]:
    """x_prep/host/padjust_host.mojo `sc_multitest_host` (the stages across the cores) on the ascending values
    `srt` (is_sorted): the corrected words, the reject flags, the status."""
    var m = len(srt)
    var q = List[UInt64](length=m, fill=0)
    var rej = List[UInt8](length=m, fill=0)
    var status = List[Int64](length=1, fill=0)
    var a: List[Int] = [Int(srt.unsafe_ptr()), Int(q.unsafe_ptr()), Int(rej.unsafe_ptr()), Int(status.unsafe_ptr())]
    var sidak = 1.0 - (1.0 - alpha) ** (1.0 / Float64(m))
    var bonf = alpha / Float64(m)
    var p: List[Int] = [m, method, maxiter, 1, Int(bitcast[DType.int64](alpha)), Int(bitcast[DType.int64](cm)),
                        Int(bitcast[DType.int64](sidak)), Int(bitcast[DType.int64](bonf))]
    sc_multitest_host(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(a.unsafe_ptr())),
                      MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(p.unsafe_ptr())))
    _ = len(a)
    _ = len(p)
    var st: List[UInt64] = [UInt64(status[0]), bitcast[DType.uint64](sidak), bitcast[DType.uint64](bonf)]
    return (q^, rej^, st^)


def _mt_fixture(m: Int, seed: Int) raises -> List[Float64]:
    """m ascending p-values: a third tiny (hash / 2^40), the rest a hash in [0, 1), every 97th value repeated (ties),
    so the step decisions land inside the set and across chunk boundaries."""
    var v = List[Float64](length=m, fill=0.0)
    for i in range(m):  # small-loop: the fixture's values
        var h = ((i + seed) * 2654435761 + 40503) % 1000003
        var u = Float64(h) / 1000003.0
        v[i] = u * 1e-4 if i % 3 == 0 else u
        if i % 97 == 1:
            v[i] = v[i - 1]
    sort(v)
    return v^


def _mt_compare(srt: List[Float64], method: Int, maxiter: Int, alpha: Float64, cm: Float64, what: String) raises:
    var m = len(srt)
    var got = _mt_staged(srt, method, maxiter, alpha, cm)
    var q = List[UInt64](length=m, fill=0)
    var rej = List[UInt8](length=m, fill=0)
    var sp = PW(unsafe_from_address=Int(srt.unsafe_ptr()))
    var qp = PW(unsafe_from_address=Int(q.unsafe_ptr()))
    if method == MT_HOMMEL:
        var cim = List[UInt64](length=m + 1, fill=0)
        var cp = PW(unsafe_from_address=Int(cim.unsafe_ptr()))
        for mm in range(2, m + 1):  # small-loop: the oracle's hommel stages
            mt_hommel_c_unit(mm, sp, m, cp)
        for l in range(m):  # small-loop: the oracle's hommel positions
            mt_hommel_fold_unit(l, sp, m, cp, qp)
        _ = len(cim)
    # The staged words and the reject pointer as locals: a reference into `got` held across the
    # construction of a later argument is an invalidated interior reference.
    var staged1 = got[2][1]
    var staged2 = got[2][2]
    var rp = PB(unsafe_from_address=Int(rej.unsafe_ptr()))
    var status = _oracle_sorted_words(sp, m, method, bitcast[DType.uint64](alpha), maxiter, bitcast[DType.uint64](cm),
                                      staged1, staged2, qp, rp)
    require(UInt64(status) == got[2][0], what + ": status")
    if status != MT_OK:
        return
    for l in range(m):  # small-loop: every position, word for word
        require(got[0][l] == q[l], what + ": corrected word at " + String(l))
        require(got[1][l] == rej[l], what + ": reject flag at " + String(l))


def test_multitest_stages_match_the_serial_rules() raises:
    """lane gpu-owed-2: multipletests' staged units (blocked running extrema, blocked step decisions, the two-stage
    iterations) give the serial rules' words and flags for every method, on a set of three chunks (the cutoffs and
    the scans cross chunk boundaries) and, for hommel's O(m^2) passes, a set of 300."""
    var big = _mt_fixture(2 * PJ_CHUNK + 1234, 7)
    var small = _mt_fixture(300, 11)
    var cm_big = harmonic(len(big))
    for method in range(11):  # small-loop: the eleven methods
        var srt = small.copy() if method == MT_HOMMEL else big.copy()
        var cm = cm_big if method == ADJ_BY else 1.0
        for ai in range(3):  # small-loop: three alphas
            var alpha = 0.05 if ai == 0 else (0.2 if ai == 1 else 1e-6)
            var what = "method " + String(method) + " alpha " + String(alpha)
            if method == MT_FDR_TSBH or method == MT_FDR_TSBKY:
                _mt_compare(srt, method, len(srt), alpha, cm, what + " maxiter m")
                _mt_compare(srt, method, 1, alpha, cm, what + " maxiter 1")
                _mt_compare(srt, method, 0, alpha, cm, what + " maxiter 0")
            else:
                _mt_compare(srt, method, 1, alpha, cm, what)


def _lfdr_serial(srt: List[Float64]) -> List[Float64]:
    """The local false discovery rates of ascending p-values above 0 by the pooling pass statsmodels runs (Grenander's
    estimate as a weighted isotonic regression, from the left): the oracle of core/lfdr_words.mojo's hulls."""
    var m = len(srt)
    var ends = List[Int]()  # each pooled block's last count
    var at = List[Float64]()  # and its right end
    for l in range(m):  # small-loop: the oracle's p-values
        if l + 1 < m and srt[l + 1] == srt[l]:
            continue
        ends.append(l + 1)
        at.append(srt[l])
        while len(ends) >= 2:
            var b = len(ends)
            var s = ends[b - 3] if b >= 3 else 0
            var x = at[b - 3] if b >= 3 else 0.0
            var before = Float64(ends[b - 2] - s) / (at[b - 2] - x)
            var here = Float64(ends[b - 1] - ends[b - 2]) / (at[b - 1] - at[b - 2])
            if before > here:
                break
            ends[b - 2] = ends[b - 1]
            at[b - 2] = at[b - 1]
            _ = ends.pop()
            _ = at.pop()
    var rates = List[Float64](capacity=m)
    var b = 0
    for l in range(m):  # small-loop: the oracle's p-values
        if l + 1 > ends[b]:
            b += 1
        var s = ends[b - 1] if b > 0 else 0
        var x = at[b - 1] if b > 0 else 0.0
        rates.append(min(1.0, Float64(m) * (at[b] - x) / Float64(ends[b] - s)))
    return rates^


def test_local_false_discovery_rates() raises:
    """Audit w1092b: method='lfdr'. By hand, 0.01, 0.03, 0.04, 0.2: the slopes 25, 12.5, 25 and 1.5625 of the empirical
    distribution pool to 25, 50/3 twice and 1.5625, so 0.04, 0.06, 0.06, 0.64. Over three chunks, against the serial
    pooling pass: a set whose chunks keep few corners or none, and the cubes (i / m)^3, of which every point is a corner."""
    var hand: List[Float64] = [0.01, 0.03, 0.04, 0.2]
    var want: List[Float64] = [0.04, 0.06, 0.06, 0.64]
    var few = _mt_staged(hand, MT_LFDR, 1, 0.05, 1.0)
    for i in range(4):  # small-loop: the four values
        _close(bitcast[DType.float64](few[0][i]), want[i], 1e-15, "lfdr " + String(i))
        require(few[1][i] == UInt8(1 if i == 0 else 0), "lfdr: 0.04 alone is at most 0.05, position " + String(i))
    for form in range(2):  # small-loop: the two sets
        var srt = _mt_fixture(2 * PJ_CHUNK + 1234, 7)
        var m = len(srt)
        for i in range(m):  # small-loop: the fixture
            if form == 1:
                var u = Float64(i + 1) / Float64(m)
                srt[i] = u * u * u
            elif srt[i] == 0.0:
                srt[i] = 1e-12
        var rates = _lfdr_serial(srt)
        var got = _mt_staged(srt, MT_LFDR, 1, 0.05, 1.0)
        for i in range(m):  # small-loop: every position
            var v = bitcast[DType.float64](got[0][i])
            require(abs(v - rates[i]) <= 1e-9 * rates[i],
                    "lfdr of set " + String(form) + " at " + String(i) + ": " + String(v) + ", expected " + String(rates[i]))


def test_corrections() raises:
    """Lane stats-kit-2: false_discovery_control's and multipletests' float64 forms (statsmodels' arithmetic)."""
    var bh = _adj(ADJ_BH, 1.0, False)
    var want_bh: List[Float64] = [0.04, 0.16 / 3.0, 0.16 / 3.0, 0.2]
    for i in range(4):  # small-loop: the four values
        _close(bh[i], want_bh[i], 1e-15, "BH " + String(i))
    var by = _adj(ADJ_BY, 25.0 / 12.0, False)
    for i in range(4):  # small-loop: the four values
        _close(by[i], min(1.0, want_bh[i] * 25.0 / 12.0), 1e-15, "BY " + String(i))
    var holm = _adj(ADJ_HOLM, 1.0, False)
    var want_h: List[Float64] = [0.04, 0.09, 0.09, 0.2]
    for i in range(4):  # small-loop: the four values
        _close(holm[i], want_h[i], 1e-15, "Holm " + String(i))
    var hs = _adj(ADJ_HOLM_SIDAK, 1.0, False)
    var want_hs: List[Float64] = [0.03940399, 0.087327, 0.087327, 0.2]
    for i in range(4):  # small-loop: the four values
        _close(hs[i], want_hs[i], 1e-14, "Holm-Sidak " + String(i))
    var sd = _adj(ADJ_SIDAK, 1.0, False)
    var want_s: List[Float64] = [0.03940399, 0.15065344, 0.11470719, 0.5904]
    for i in range(4):  # small-loop: the four values
        _close(sd[i], want_s[i], 1e-14, "Sidak " + String(i))
    var bf = _adj(ADJ_BONFERRONI, 1.0, False)
    var want_b: List[Float64] = [0.04, 0.16, 0.12, 0.8]
    for i in range(4):  # small-loop: the four values
        _close(bf[i], want_b[i], 1e-15, "Bonferroni " + String(i))
    var srt = _adj(ADJ_HOLM, 1.0, True)
    for i in range(4):  # small-loop: the sorted positions
        _close(srt[i], want_h[0] if i == 0 else (0.09 if i < 3 else 0.2), 1e-15, "Holm returnsorted " + String(i))


def test_corrections_wide_equal_serial() raises:
    """Lane devices-gaps-a: `padjust_set_wide` (one set across the cores: the parallel sort, the blocked running
    extremum) writes `padjust_set`'s words for every method, in input and in sorted order, on 40000 p-values with
    ties (rounded to 1e-3 every seventh value) and exact zeros and ones."""
    var m = 40000
    var p = List[Float64](length=m, fill=0.0)
    var state = UInt64(0x2545F4914F6CDD1D)
    for i in range(m):  # small-loop: the fixture
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var u = Float64(Int(state >> 11)) * (1.0 / 9007199254740992.0)
        var v = u * u * u
        if i % 7 == 0:
            v = Float64(Int(v * 1000.0)) / 1000.0
        if i % 997 == 0:
            v = 0.0
        if i % 991 == 0:
            v = 1.0
        p[i] = v
    var pp = _F64P(unsafe_from_address=Int(p.unsafe_ptr()))
    var methods: List[Int] = [ADJ_BONFERRONI, ADJ_SIDAK, ADJ_HOLM, ADJ_HOLM_SIDAK, ADJ_BH, ADJ_BY]
    for k in range(len(methods)):  # small-loop: the six methods
        for rs in range(2):  # small-loop: input order, sorted order
            var a = List[Float64](length=m, fill=-1.0)
            var b = List[Float64](length=m, fill=-1.0)
            var sa = List[Float64](length=m, fill=-1.0)
            var sb = List[Float64](length=m, fill=-1.0)
            var cm = 10.5 if methods[k] == ADJ_BY else 1.0
            padjust_set(pp, 1, m, methods[k], cm, _F64P(unsafe_from_address=Int(a.unsafe_ptr())), 1, False, rs == 1,
                        _F64P(unsafe_from_address=Int(sa.unsafe_ptr())), 1)
            padjust_set_wide(pp, 1, m, methods[k], cm, _F64P(unsafe_from_address=Int(b.unsafe_ptr())), 1, False,
                             rs == 1, _F64P(unsafe_from_address=Int(sb.unsafe_ptr())), 1)
            for i in range(m):  # small-loop: every word
                require(bitcast[DType.uint64](a[i]) == bitcast[DType.uint64](b[i]),
                        "method " + String(methods[k]) + " order " + String(rs) + " position " + String(i))
                require(bitcast[DType.uint64](sa[i]) == bitcast[DType.uint64](sb[i]),
                        "sorted p-values, method " + String(methods[k]) + " position " + String(i))
    _ = p^  # pp is its address, read by every call above


# ---------------------------------------------------------------- the resampling methods (lane stats-resample-1)
#
# Hand-enumerated exact permutation p-values (x_prep/stats_tests_run.mojo `resample_stage`, x_prep/stats_tests.mojo
# "the resampling methods"):
#     Mann-Whitney, males against females: of the C(9, 5) = 126 splits, U1 >= 17 in 7 (= #{U1 <= 3}, the exact
#         distribution above), so 'greater' 7 / 126 and two-sided 14 / 126 (n_resamples >= 126 enumerates them).
#     Wilcoxon, the documentation d: of the 2^15 sign flips r+ >= 96 in 676 ('greater' exact above), so two-sided
#         1352 / 32768 when n_resamples >= 32768; the zeros example's 2^8 <= 9999 flips: 2 * 18 / 64 = 0.5625.
#     Student, females against males: the pooled values 11, 12, 16, 17, 19, 20, 22, 24, 29; t is increasing in the first
#         sample's sum (the total and the total sum of squares are fixed), observed 60; the four-value subsets with
#         sum <= 60 are {11, 12} with {16, 17}, {16, 19}, {16, 20}, {17, 19}, {17, 20}: five, so 'less' 5 / 126 and
#         two-sided 10 / 126.
# A sampled null's total is n_resamples + 1 and its count at least 1; the same seed gives the same words.


def _i64w(arena: List[Float32], at: Int) -> Int:
    var lo = UInt64(bitcast[DType.uint32](arena[at]))
    var hi = UInt64(bitcast[DType.uint32](arena[at + 1]))
    return Int(bitcast[DType.int64]((hi << UInt64(32)) | lo))


def _mwu_perm(var x: List[Float32], var y: List[Float32], alt: Int, rs: StResample, par: Int = 0) raises -> List[Float64]:
    """[statistic, p-value, count, total] of one feature's Mann-Whitney permutation test."""
    var p = _Prog()
    var xo = _vec(p, x^)
    var yo = _vec(p, y^)
    var flags = ST_F_MWU + ST_M_ASYMPTOTIC + alt
    var plan = rank_sum_stage(p.prog, xo, yo, 1, flags, True, -1, par)
    _ = resample_stage(p.prog, plan, rs, ST_RS_MWU, xo, yo, 1, flags, 0, List[Int](), False)
    var arena = p.run()
    var r = _rank_out(arena, plan, alt)
    var out_: List[Float64] = [r[0], r[1], Float64(_i64w(arena, plan.out + 3)), Float64(_i64w(arena, plan.out + 5))]
    return out_^


def _sr_perm_method(var d: List[Float32], alt: Int, zmode: Int, rs: StResample, par: Int = 0) raises -> List[Float64]:
    var p = _Prog()
    var xo = _vec(p, d^)
    var flags = ST_M_ASYMPTOTIC + alt + (zmode << ST_Z_SHIFT)
    var plan = signed_rank_stage(p.prog, xo, xo.copy(), False, 1, flags, zmode, zmode == ST_Z_WILCOX, 0, par)
    _ = resample_stage(p.prog, plan, rs, ST_RS_WILCOXON, xo, xo.copy(), 1, flags, 0, List[Int](),
                       zmode == ST_Z_WILCOX)
    var arena = p.run()
    var r = _rank_out(arena, plan, alt)
    var out_: List[Float64] = [r[0], r[1], Float64(_i64w(arena, plan.out + 3)), Float64(_i64w(arena, plan.out + 5))]
    return out_^


def _t_perm(var a: List[Float32], var b: List[Float32], alt: Int, kind: Int, trim_g: List[Int], rs: StResample,
            par: Int = 0) raises -> List[Float64]:
    """[t, p-value, df, count, total] of one feature's resampled ttest_ind."""
    var p = _Prog()
    var xo = _vec(p, a^)
    var yo = _vec(p, b^)
    var plan = ttest_ind_stage(p.prog, xo, yo, 1, alt, kind, trim_g, par)
    var pw = resample_stage(p.prog, plan, rs, ST_RS_TTEST, xo, yo, 1, alt, kind, trim_g, False)
    var arena = p.run()
    var vals = List[Float64](length=5, fill=0.0)
    st_t_tails[True](Int(arena.unsafe_ptr()), plan.out, 1, alt, _F64P(unsafe_from_address=Int(vals.unsafe_ptr())), pw)
    var out_: List[Float64] = [vals[0], vals[1], vals[2], Float64(_i64w(arena, pw)), Float64(_i64w(arena, pw + 2))]
    return out_^


def test_permutation_mannwhitneyu_exact() raises:
    for par in range(0, 3):  # small-loop: the per-feature route, then the sample route forced at two chunk sizes
        var two = _mwu_perm(_males(), _females(), ST_ALT_TWO, StResample(False, 9999, 0), 0 if par == 0 else par + 1)
        _close(two[0], 17.0, 0.0, "U1")
        require(two[3] == 126.0 and two[2] == 14.0, "every split enumerated, two-sided count 2 * 7")
        _close(two[1], 14.0 / 126.0, 1e-15, "exact permutation two-sided p")
    var gr = _mwu_perm(_males(), _females(), ST_ALT_GREATER, StResample(False, -1, 0))
    _close(gr[1], 7.0 / 126.0, 1e-15, "n_resamples=inf 'greater' p")
    var ls = _mwu_perm(_females(), _males(), ST_ALT_LESS, StResample(False, 126, 4))
    _close(ls[1], 7.0 / 126.0, 1e-15, "females 'less' p (n_resamples = C(9, 4) enumerates)")


def test_permutation_wilcoxon_exact() raises:
    for par in range(0, 2):  # small-loop: the per-feature route, then the sample route forced
        var w = _sr_perm_method(_doc_d(), ST_ALT_TWO, ST_Z_WILCOX, StResample(False, 40000, 0), 0 if par == 0 else 3)
        _close(w[0], 24.0, 0.0, "two-sided statistic")
        require(w[3] == 32768.0 and w[2] == 1352.0, "every sign flip enumerated, count 2 * 676")
        _close(w[1], 1352.0 / 32768.0, 1e-15, "exact sign-flip two-sided p")
    var z = _sr_perm_method(_zeros_d(), ST_ALT_TWO, ST_Z_WILCOX, StResample(False, 9999, 0))
    _close(z[1], 0.5625, 1e-15, "zeros: 2^8 <= 9999, the 2^6 patterns of the nonzero differences")
    var pr = _sr_perm_method(_zeros_d(), ST_ALT_GREATER, ST_Z_PRATT, StResample(False, 9999, 0))
    require(pr[3] == 64.0, "'pratt': the zero differences carry ranks but no sign; 2^6 patterns")


def test_permutation_ttest_exact() raises:
    var none = List[Int]()
    var less = _t_perm(_females(), _males(), ST_ALT_LESS, ST_T_STUDENT, none, StResample(False, 9999, 0))
    _close(less[0], -2.239334696520584, 2e-6, "the statistic is the t-distribution call's")
    _close(less[2], 7.0, 0.0, "df")
    require(less[4] == 126.0 and less[3] == 5.0, "five of the 126 splits at or below the observed t")
    _close(less[1], 5.0 / 126.0, 1e-15, "exact permutation 'less' p")
    var two = _t_perm(_females(), _males(), ST_ALT_TWO, ST_T_STUDENT, none, StResample(False, 9999, 0), 2)
    _close(two[1], 10.0 / 126.0, 1e-15, "exact permutation two-sided p (the sample route forced)")
    # Yuen: C(10, 3) = 120 splits, every one enumerated; a count of them
    var a: List[Float32] = [56.0, 128.6, 12.0, 123.8, 64.34, 78.0, 763.3]
    var b: List[Float32] = [1.1, 2.9, 4.2]
    var g: List[Int] = [0, 0, 0, 0, 0, 1, 1, 1]
    var y = _t_perm(a^, b^, ST_ALT_GREATER, ST_T_STUDENT, g, StResample(False, 9999, 0))
    require(y[4] == 120.0 and y[3] >= 1.0 and y[3] <= 120.0, "Yuen: 120 splits enumerated")
    _close(y[0], 3.4463884028073513, 3e-4, "Yuen t, the t-distribution call's")


def test_resampled_counts_and_seed() raises:
    var none = List[Int]()
    var s1 = _mwu_perm(_males(), _females(), ST_ALT_TWO, StResample(False, 99, 5))
    var s2 = _mwu_perm(_males(), _females(), ST_ALT_TWO, StResample(False, 99, 5))
    require(s1[3] == 100.0 and s1[2] >= 2.0, "sampled: total n_resamples + 1, two-sided count 2 (k + 1)")
    require(s1[1] == s2[1], "the same seed gives the same p-value")
    var mc = _t_perm(_females(), _males(), ST_ALT_TWO, ST_T_WELCH, none, StResample(True, 999, 3))
    require(mc[4] == 1000.0 and mc[3] >= 2.0, "Monte Carlo: total n_resamples + 1")
    var a: List[Float32] = [56.0, 128.6, 12.0, 123.8, 64.34, 78.0, 763.3]
    var b: List[Float32] = [1.1, 2.9, 4.2]
    var g: List[Int] = [0, 0, 0, 0, 0, 1, 1, 1]
    var mcy = _t_perm(a^, b^, ST_ALT_LESS, ST_T_STUDENT, g, StResample(True, 199, 1))
    require(mcy[4] == 200.0 and mcy[3] >= 1.0, "Monte Carlo Yuen: total n_resamples + 1")
    var w = _sr_perm_method(_doc_d(), ST_ALT_GREATER, ST_Z_WILCOX, StResample(False, 999, 2))
    require(w[3] == 1000.0 and w[2] >= 1.0, "sampled sign flips: total n_resamples + 1")


def test_normal_test_far_p() raises:
    """The normal p-value of skewtest (x_prep/stats_ktests.mojo `sk_normaltest_unit`) in the far tail (audit w1002a). The unit
    publishes the statistic z beside p, so p has one right value for the z published: 2 Phi(-|z|), here by the other form of that
    tail, Mills' series at z > 30 (core/tails_d64.mojo `d_normal_past_30`). erfc at the rounded z / sqrt 2 alone, which stood there,
    is off by up to z^2 2^-53 = 1.4e-13 of it; held to 32 last places, 7e-15, at sixteen z.
    n = 1e4, mean 0, variance 1, skewness g = 1 + j / 256: y = 40.837 g, delta = 33.397, alpha = 33.383, z = delta asinh(y / alpha), 34.43
    at g = 1 and 35.9 at the last, by D'Agostino's formulas."""
    var words = List[Float32](length=16, fill=Float32(0.0))
    var ints = List[Int32](length=9, fill=Int32(0))
    var f = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    var q = IP(unsafe_from_address=Int(ints.unsafe_ptr()))
    words[SM_CS_VAR] = 1.0
    words[0] = 10000.0  # (the count; SM_CS_MEAN's word stays 0)
    words[9] = 30000.0  # the fourth powers' sum: a kurtosis of 3
    ints[1] = 8         # the third powers' sum, and past it the fourth's
    ints[2] = 1
    ints[3] = 10000
    ints[5] = 10
    ints[6] = 12
    ints[7] = 1         # skewtest
    for j in range(16):  # small-loop(the points)
        for tail in range(3):  # small-loop(two-sided, less, greater)
            for sign in range(2):  # small-loop(the skewness and its negative)
                var third = Float32(10000.0) + Float32(39.0625) * Float32(j)
                words[8] = third if sign == 0 else -third
                ints[8] = Int32(tail)
                sk_normaltest_unit(0, f, q)
                var z = _get_d(f, 10)
                var got = dv(_get_d(f, 12))
                var far = dv(z) if sign == 0 else -dv(z)
                require(far > 34.3 and far < 36.1, "skewtest's z: " + String(dv(z)))
                var want = dv(d_normal_past_30(dabs(z), D64_TWO if tail == 0 else D64_ONE))
                if tail != 0 and (tail == 1) == (sign == 0):  # (the side the statistic is not on)
                    want = 1.0
                require(abs(got - want) <= 7.2e-15 * want, "skewtest's p-value of its own z, " + String(dv(z)) + ", alternative "
                        + String(tail) + ": " + String(got) + ", not " + String(want))
    _ = len(words)  # (read through their addresses: named again past the reads)
    _ = len(ints)


def test_shapiro_far_p() raises:
    """Shapiro and Wilk's p-value in the far tail, from the W the unit publishes (audit w1002a). A hundred values, ninety-nine equal and one
    above: the unit's sums are of the expected order statistics m_i = ndtri((i - 3/8) / 100.25). Royston's approximation for n >= 12
    (Algorithm AS R94, Applied Statistics 44 (1995) 547-551): log(1 - W) is normal with the mean 0.0038915 l^3 - 0.083751 l^2 - 0.31082 l - 1.5861
    and the logarithm of the deviation 0.0030302 l^2 - 0.082676 l - 0.4803, l = log 100 = 4.6051701859880914: mean -4.4136, deviation 0.4508. W is
    near a_100^2 100 / 99, about 0.07, so z is near 9.6 and p some 4e-22, which 1 less the lower tail would answer as 0."""
    var n = 100
    var words = List[Float32](length=n + 32, fill=Float32(0.0))
    var ints = List[Int32](length=8, fill=Int32(0))
    var f = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    var q = IP(unsafe_from_address=Int(ints.unsafe_ptr()))
    words[n - 1] = 1.0  # (the sorted line)
    var squares = D64_ZERO
    var last = D64_ZERO
    for i in range(n):  # small-loop(the order statistics)
        last = sd_ndtri(ddiv(dadd(dfrom_int(i), dw(0.625)), dw(100.25)))
        squares = dadd(squares, dmul(last, last))
    var at = n + 2
    ints[1] = Int32(n)
    ints[2] = Int32(n)  # START: two words, the second the count
    words[n + 1] = bitcast[DType.float32](Int32(n))
    ints[3] = 1
    ints[4] = Int32(at)  # the one block's record: sum m^2, sum y, sum m y, sum y^2
    _put_d(f, at, squares)
    _put_d(f, at + 2, D64_ONE)
    _put_d(f, at + 4, last)
    _put_d(f, at + 6, D64_ONE)
    ints[6] = Int32(at + 8)
    ints[7] = Int32(at + 10)
    sk_shapiro_fin_unit(0, f, q)
    var w = dv(_get_d(f, at + 8))
    var got = dv(_get_d(f, at + 10))
    require(w > 0.05 and w < 0.09, "Shapiro and Wilk's W of one value above ninety-nine: " + String(w))
    var l = 4.6051701859880914
    var mean = 0.0038915 * l * l * l - 0.083751 * l * l - 0.31082 * l - 1.5861
    var deviation = dv(dexp(dw(0.0030302 * l * l - 0.082676 * l - 0.4803)))
    var z = (dv(dlog(dw(1.0 - w))) - mean) / deviation
    require(z > 9.0 and z < 10.2, "Royston's z: " + String(z))
    var want = 0.5 * dv(d_normal_sf2(dw(z)))
    # (z's own roundings, some 1e-15 of it, move p by z^2 times that: 1e-13)
    require(abs(got - want) <= 1e-12 * want, "Shapiro and Wilk's p-value: " + String(got) + ", not " + String(want))
    _ = len(words)  # (read through their addresses: named again past the reads)
    _ = len(ints)


def test_kde_far_box() raises:
    """The mass of a Gaussian kernel at 0 of unit spread above 10 (x_prep/stats_kde.mojo `kd_box_unit`): Phi(-10) = 7.6198530241605260660e-24, and
    below -10 the same. As Phi(inf) - Phi(10) it was 0 (audit w1002a)."""
    var words = List[Float32](length=12, fill=Float32(0.0))
    var ints = List[Int32](length=6, fill=Int32(0))
    var f = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    var q = IP(unsafe_from_address=Int(ints.unsafe_ptr()))
    _put_d(f, 0, D64_ZERO)  # the point, its weight, the covariance, the two ends, the sum
    _put_d(f, 2, D64_ONE)
    _put_d(f, 4, D64_ONE)
    ints[1] = 2
    ints[2] = 1
    ints[3] = 4
    ints[4] = 6
    ints[5] = 10
    for side in range(2):  # small-loop(above, below)
        _put_d(f, 6, dw(10.0) if side == 0 else D64_NEG_INF)
        _put_d(f, 8, D64_INF if side == 0 else dw(-10.0))
        kd_box_unit(0, f, q)
        var got = dv(_get_d(f, 10))
        require(abs(got - 7.6198530241605260660e-24) <= 4e-13 * 7.6e-24, "a far interval's mass: " + String(got))
    _ = len(words)  # (read through their addresses: named again past the reads)
    _ = len(ints)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
