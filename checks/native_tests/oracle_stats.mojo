# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The statistics functions against their pinned reference fixtures (lane oracle-framework, 2026-12-04).

`mannwhitneyu`, `ranksums`, `wilcoxon`, `ttest_ind`, `ttest_rel`, `ttest_1samp`, `false_discovery_control` and
`multipletests` each have one file under checks/oracle_fixtures/stats/ (written once, offline, by
tools/oracle/gen_stats.py from SciPy; the file names the reference and its version). A case gives the operands'
float32 words (p-values: float64) and layouts and the call's options as this family's words (gen_stats.py's
docstring); this check makes the door's decisions through the same typed functions the door calls
(bindings/stats_tests_run.mojo `st_mwu_words`, `st_signed_rank_hw`, `st_trim_sizes`, `st_check_sets`,
`st_multitest_method`, `st_multitest_levels`), builds the same program (`rank_sum_stage`, `signed_rank_stage`,
`ttest_ind_stage`, `ttest_one_stage`), runs it on the host program runner (x_prep/host/program.mojo, the units the
device launches one thread each), takes the float64 tails (`st_rank_tails`, `st_t_tails`), or runs the corrections'
host column (x_prep/host/padjust_host.mojo, SC_OP_PADJUST and SC_OP_MULTITEST), and compares every output with the
case's tolerance and reason. nan_policy='raise' refuses as the door does, from the program's NaN flag. The files are
independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_stats.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from x_prep.common import FP, IP
from x_prep.host.program import run_program_host_ptr
from x_prep.host.padjust_host import sc_padjust_host, sc_multitest_host
from bindings.prep_encode_prog_run import EncProgram, ENC_STAGE_WORDS
from bindings.stats_tests_run import (
    StOperand, StPlan, rank_sum_stage, signed_rank_stage, ttest_ind_stage, ttest_one_stage, st_rank_tails,
    st_t_tails, st_mwu_words, st_signed_rank_hw, st_trim_sizes, st_check_sets, st_multitest_method,
    st_multitest_levels,
)
from x_prep.stats_tests import (
    ST_ALT_TWO, ST_ALT_LESS, ST_ALT_GREATER, ST_F_CONT, ST_F_OMIT, ST_F_MWU, ST_M_ASYMPTOTIC, ST_M_EXACT,
    ST_M_AUTO, ST_Z_SHIFT, ST_Z_WILCOX, ST_Z_PRATT, ST_Z_ZSPLIT, ST_T_WELCH, ST_T_STUDENT,
)
from core.padjust64 import harmonic
from core.padjust_words import ADJ_BH, ADJ_BY

comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]

#: One file per public function of the family.
comptime STATS_ORACLE_FILES = 8
#: The door's refusal under nan_policy='raise' (bindings/stats_tests_native_door.mojo `_raise_nan`).
comptime _NAN_REFUSAL = "ValueError: The input contains nan values"


struct _Prog(Movable):
    """A typed program and the buffers its input records name (owner i = buffers[i]); the existing native check's
    form (checks/native_tests/x_prep_stats_tests_check.mojo)."""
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


def _alt(w: Int) raises -> Int:
    if w == 0:
        return ST_ALT_TWO
    if w == 1:
        return ST_ALT_LESS
    if w == 2:
        return ST_ALT_GREATER
    raise Error("unknown ALTERNATIVE word " + String(w))


def _method(w: Int) raises -> Int:
    if w == 0:
        return ST_M_ASYMPTOTIC
    if w == 1:
        return ST_M_EXACT
    if w == 2:
        return ST_M_AUTO
    raise Error("unknown METHOD word " + String(w))


def _zero(w: Int) raises -> Int:
    if w == 0:
        return ST_Z_WILCOX
    if w == 1:
        return ST_Z_PRATT
    if w == 2:
        return ST_Z_ZSPLIT
    raise Error("unknown ZERO word " + String(w))


def _operand(mut p: _Prog, c: OracleCase, slot: Int, prefix: String) -> StOperand:
    """Input slot `slot` as an operand: its words owned by the program, its samples and strides from the case."""
    var words = c.ins[slot].words.copy()
    var count = len(words)
    var owner = p.own(words^)
    return StOperand(owner, count, c.word(prefix + "_N", count), c.word(prefix + "_SI", 1), c.word(prefix + "_SC", 0))


def _raise_nan(c: OracleCase, arena: List[Float32], plan: StPlan) raises:
    if c.word("POLICY", 0) == 2 and Int(bitcast[DType.int32](arena[plan.flag])) != 0:
        raise Error(_NAN_REFUSAL)


def _block(vals: List[Float64], at: Int, d: Int) -> List[Float64]:
    var out = List[Float64](length=d, fill=0.0)
    for k in range(d):  # small-loop(one result block's features)
        out[k] = vals[at + k]
    return out^


def _rank_tails(c: OracleCase, arena: List[Float32], plan: StPlan, alt: Int) raises -> List[List[Float64]]:
    """statistic, p-value, z of every feature (the door's `_publish_rank`)."""
    _raise_nan(c, arena, plan)
    var d = c.items
    var vals = List[Float64](length=3 * d, fill=0.0)
    var base = Int(vals.unsafe_ptr())
    st_rank_tails(Int(arena.unsafe_ptr()), plan.out, d, alt, _F64P(unsafe_from_address=base),
                  _F64P(unsafe_from_address=base + 8 * d), _F64P(unsafe_from_address=base + 16 * d))
    var out = List[List[Float64]]()
    out.append(_block(vals, 0, d))
    out.append(_block(vals, d, d))
    out.append(_block(vals, 2 * d, d))
    return out^


def _t_tails(c: OracleCase, arena: List[Float32], plan: StPlan, alt: Int) raises -> List[List[Float64]]:
    """statistic, p-value, df, standard error, estimate of every feature (the door's `_publish_t`)."""
    _raise_nan(c, arena, plan)
    var d = c.items
    var vals = List[Float64](length=5 * d, fill=0.0)
    st_t_tails(Int(arena.unsafe_ptr()), plan.out, d, alt, _F64P(unsafe_from_address=Int(vals.unsafe_ptr())))
    var out = List[List[Float64]]()
    for k in range(5):  # small-loop(five result blocks)
        out.append(_block(vals, k * d, d))
    return out^


def _rank_sum(c: OracleCase) raises -> List[List[Float64]]:
    """mannwhitneyu / ranksums (the door's `stats_rank_sum`)."""
    var mwu = c.op == "STATS_OP_MANNWHITNEYU"
    var alt = _alt(c.word("ALTERNATIVE", 0))
    var method = _method(c.word("METHOD", 0)) if mwu else ST_M_ASYMPTOTIC
    var omit = c.word("POLICY", 0) == 1
    var cont = mwu and c.word("CONT", 0) != 0
    var p = _Prog()
    var x = _operand(p, c, 0, "X")
    var y = _operand(p, c, 1, "Y")
    var flags = alt + (ST_F_CONT if cont else 0) + (ST_F_OMIT if omit else 0) + (ST_F_MWU if mwu else 0) + method
    var kmax = -1
    if mwu:
        var words = st_mwu_words(x.n, y.n, method, omit)
        flags += words.fits
        kmax = words.kmax
    var plan = rank_sum_stage(p.prog, x, y, c.items, flags, mwu, kmax)
    var arena = p.run()
    return _rank_tails(c, arena, plan, alt)


def _wilcoxon(c: OracleCase) raises -> List[List[Float64]]:
    """wilcoxon (the door's `stats_wilcoxon`)."""
    var zmode = _zero(c.word("ZERO", 0))
    var alt = _alt(c.word("ALTERNATIVE", 0))
    var method = _method(c.word("METHOD", 0))
    var omit = c.word("POLICY", 0) == 1
    var cont = c.word("CONT", 0) != 0
    var paired = c.word("PAIRED", 0) != 0
    var p = _Prog()
    var x = _operand(p, c, 0, "X")
    var y = x.copy()
    if paired:
        y = _operand(p, c, 1, "Y")
    var hw = st_signed_rank_hw(x.n, method, omit)
    var flags = alt + (ST_F_CONT if cont else 0) + (ST_F_OMIT if omit else 0) + method + (zmode << ST_Z_SHIFT)
    var plan = signed_rank_stage(p.prog, x, y, paired, c.items, flags, zmode, zmode == ST_Z_WILCOX, hw)
    var arena = p.run()
    return _rank_tails(c, arena, plan, alt)


def _ttest_ind(c: OracleCase) raises -> List[List[Float64]]:
    """ttest_ind (the door's `stats_ttest_ind`)."""
    var alt = _alt(c.word("ALTERNATIVE", 0))
    var omit = c.word("POLICY", 0) == 1
    var p = _Prog()
    var x = _operand(p, c, 0, "X")
    var y = _operand(p, c, 1, "Y")
    var trim_g = st_trim_sizes(x.n, y.n, c.real("TRIM", 0.0))
    var kind = ST_T_STUDENT if c.word("EQUAL_VAR", 1) != 0 else ST_T_WELCH
    var plan = ttest_ind_stage(p.prog, x, y, c.items, alt + (ST_F_OMIT if omit else 0), kind, trim_g)
    var arena = p.run()
    return _t_tails(c, arena, plan, alt)


def _ttest_one(c: OracleCase) raises -> List[List[Float64]]:
    """ttest_rel / ttest_1samp (the door's `stats_ttest_one`)."""
    var paired = c.op == "STATS_OP_TTEST_REL"
    var alt = _alt(c.word("ALTERNATIVE", 0))
    var omit = c.word("POLICY", 0) == 1
    var p = _Prog()
    var x = _operand(p, c, 0, "X")
    var y = x.copy()
    var pop = StOperand(x.owner, x.words, c.items, 1, 0)
    var pop_given = False
    var pop_value = Float64(0)
    if paired:
        y = _operand(p, c, 1, "Y")
    elif c.word("POP_GIVEN", 0) != 0:
        var words = c.ins[1].words.copy()
        var count = len(words)
        pop = StOperand(p.own(words^), count, c.items, 1, 0)
        pop_given = True
    else:
        pop_value = c.real("POPMEAN", 0.0)
    var plan = ttest_one_stage(p.prog, x, y, paired, c.items, alt + (ST_F_OMIT if omit else 0), pop, pop_given,
                               pop_value)
    var arena = p.run()
    return _t_tails(c, arena, plan, alt)


def _fdr(c: OracleCase) raises -> List[List[Float64]]:
    """false_discovery_control (the door's `stats_fdr`, its RUN the image's SC_OP_PADJUST: the host column)."""
    var src = c.ins[0].wide.copy()
    var m = c.word("X_N", len(src))
    var d = c.items
    var si = c.word("X_SI", 1)
    var sc = c.word("X_SC", 0)
    if not st_check_sets(_F64P(unsafe_from_address=Int(src.unsafe_ptr())), m, d, si, sc):
        raise Error("ValueError: false_discovery_control: `ps` must include only numbers between 0 and 1.")
    var by = c.word("ADJ", 0) == 1
    var method = ADJ_BY if by else ADJ_BH
    var cm = harmonic(m) if by else 1.0
    var dst = List[Float64](length=len(src), fill=0.0)
    var a: List[Int] = [Int(src.unsafe_ptr()), Int(dst.unsafe_ptr())]
    var pw: List[Int] = [m, d, si, sc, method, Int(bitcast[DType.int64](cm))]
    sc_padjust_host(_IntP(unsafe_from_address=Int(a.unsafe_ptr())), _IntP(unsafe_from_address=Int(pw.unsafe_ptr())))
    _ = len(a)
    _ = len(pw)
<<<<<<< HEAD
    _ = src^  # the words `a` points at stay alive past the run
=======
    _ = src^  # the source words outlive every address list that names them
>>>>>>> origin/lane/oracle-G5
    var out = List[List[Float64]]()
    out.append(dst^)
    return out^


def _multipletests(c: OracleCase) raises -> List[List[Float64]]:
    """multipletests (the door's `stats_multipletests`, its RUN the image's SC_OP_MULTITEST: the host column)."""
    var names: List[String] = ["bonferroni", "sidak", "holm-sidak", "holm", "fdr_bh", "fdr_by", "simes-hochberg"]
    var src = c.ins[0].wide.copy()
    var m = c.word("X_N", len(src))
    var alpha = c.real("ALPHA", 0.05)
    var method = st_multitest_method(names[c.word("MT", 0)])
    var maxiter = c.word("MAXITER", -1)
    if maxiter == -1:
        maxiter = m
    if m > 0 and not st_check_sets(_F64P(unsafe_from_address=Int(src.unsafe_ptr())), m, 1, 1, 0):
        raise Error("ValueError: multipletests: `pvals` must include only numbers between 0 and 1.")
    var levels = st_multitest_levels(alpha, m)
    var cm = harmonic(m) if method == ADJ_BY else 1.0
    var corrected = List[Float64](length=max(m, 1), fill=0.0)
    var mask = List[UInt8](length=max(m, 1), fill=0)
    var status = List[Int64](length=1, fill=0)
    var flags = (1 if c.word("IS_SORTED", 0) != 0 else 0) | (2 if c.word("RETURNSORTED", 0) != 0 else 0)
    var a: List[Int] = [Int(src.unsafe_ptr()), Int(corrected.unsafe_ptr()), Int(mask.unsafe_ptr()),
                        Int(status.unsafe_ptr())]
    var pw: List[Int] = [m, method, maxiter, flags, Int(bitcast[DType.int64](alpha)), Int(bitcast[DType.int64](cm)),
                         Int(bitcast[DType.int64](levels[0])), Int(bitcast[DType.int64](levels[1]))]
    sc_multitest_host(_IntP(unsafe_from_address=Int(a.unsafe_ptr())), _IntP(unsafe_from_address=Int(pw.unsafe_ptr())))
    _ = len(a)
    _ = len(pw)
<<<<<<< HEAD
    _ = src^  # the words `a` points at stay alive past the run
=======
    _ = src^  # the source words outlive every address list that names them
>>>>>>> origin/lane/oracle-G5
    if status[0] != 0:
        raise Error("RuntimeError:  oops - should not be here")
    var reject = List[Float64](length=m, fill=0.0)
    for i in range(m):  # driver-loop: over the reject flags (a widening copy for the comparison)
        reject[i] = Float64(Int(mask[i]))
    var out = List[List[Float64]]()
    out.append(reject^)
    out.append(_block(corrected, 0, m))
    var sidak: List[Float64] = [levels[0]]
    var bonf: List[Float64] = [levels[1]]
    out.append(sidak^)
    out.append(bonf^)
    return out^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "STATS_OP_MANNWHITNEYU" or c.op == "STATS_OP_RANKSUMS":
        return _rank_sum(c)
    if c.op == "STATS_OP_WILCOXON":
        return _wilcoxon(c)
    if c.op == "STATS_OP_TTEST_IND":
        return _ttest_ind(c)
    if c.op == "STATS_OP_TTEST_REL" or c.op == "STATS_OP_TTEST_1SAMP":
        return _ttest_one(c)
    if c.op == "STATS_OP_FDR":
        return _fdr(c)
    if c.op == "STATS_OP_MULTIPLETESTS":
        return _multipletests(c)
    raise Error("unknown statistics operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _stats_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("stats")
    var fx = oracle_read(paths[unit], "stats")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a program over its features)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_stats_oracle() raises:
    var n = len(oracle_index("stats"))
    require(n == STATS_ORACLE_FILES, "checks/oracle_fixtures/stats/INDEX lists " + String(n) + " files, expected "
            + String(STATS_ORACLE_FILES) + " (one per public function)")
    check_cases("stats oracle", n, _stats_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
