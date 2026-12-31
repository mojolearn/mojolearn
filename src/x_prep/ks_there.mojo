# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TWO-SAMPLE KOLMOGOROV-SMIRNOV TEST OF SAMPLES ON THE DEVICE (lane w1280): what surrounds the scorecard's operation (SC_OP_KS,
x_prep/scorecard_table.mojo) for a call that was lent a sample, in stats.ks_2samp (survival/scorecard_fn_entry.mojo) and in stats.kstest
with a second sample (x_prep/stats_ktests_entry.mojo). The operation reads a sample by its address word, as it always did; here a
sample whose tested axes do not lie as it reads them is laid out there, its two records stay there, and one stage
(x_prep/stats_finish.mojo `fi_ks_unit`) makes the answers of them.

CARE: once per call that was lent a sample; a call over host samples enters nothing of this. State: none."""
from core.device_lent import is_lent_word, words_home
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnArray, FnF32, FnResult
from core.fold_x_word import fold_x_word
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.prep_stage_words import FI_KS_WORD
from x_prep.axis_plan import _Plan, _desc
from x_prep.fn_prog_run import fn_prog_run_kept, fn_select_plan
from x_prep.ks_record import SC_KS_OF, SC_KS_OI
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_ORDER_GATHER
from x_prep.scorecard_table import SC_OP_KS, KsTwoSample, ks_sample
from x_prep.stats_lent import StatsLent


def _sample_word(mut lent: StatsLent, x: FnArray, target: _Plan, lines: Bool, mut held: List[FnF32]) raises -> Int:
    """The address word of a sample for the operation: on the device where it lies there, else its host words, kept in `held`."""
    if is_lent_word(x.address):
        return ks_sample_there(lent, x, target, lines)
    held.append(ks_sample(x, target, lines))
    return held[len(held) - 1].address


def ks_there(mut lent: StatsLent, table: NativeDescriptorCall, x: FnArray, y: FnArray, plan: KsTwoSample, lines: Bool,
             mut fields: FnResult, narrow: Bool, refusal: String) raises:
    """The test of samples `x` and `y`, one of which at least lies on the device (a host sample is cast and laid out on the host, as it
    always is, and goes up with the operation): `fields`' four answers (`KsRecords.answer`)."""
    var held = List[FnF32]()
    var first = _sample_word(lent, x, plan.first, lines, held)
    var second = _sample_word(lent, y, plan.second, lines, held)
    var records = KsRecords(lent, plan.d)
    var addresses: List[Int] = [first, second, records.words[0], records.words[1]]
    _ = native_descriptor_call(table, SC_OP_KS, addresses, plan.words, List[Float64]())
    _ = len(held)  # the host samples, alive past the call
    records.answer(lent, plan, fields, narrow, refusal)


def ks_sample_there(mut lent: StatsLent, x: FnArray, target: _Plan, lines: Bool) raises -> Int:
    """The hand-off word of sample `x`, whose address is one, laid out as SC_OP_KS reads it (x_prep/scorecard_table.mojo `ks_sample`): its own
    where it lies so, else that of a gather of it."""
    var laid = False
    var desc = _desc(x.dims, target, lines, laid)
    var total = target.d * target.n
    if laid or total == 0:
        return x.address
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [x.address]
    var at = enc_input(prog, x.count(), 0)
    var words = prog.put_ints(desc)
    var o = prog.alloc(total)
    prep_program_stage(prog.program, SP_ORDER_GATHER, total, at, words, o)
    var slot = lent.there.slots.slot(lent.there.answers.room(total), total)
    var kept: List[Int] = [o, total, slot]
    _ = fn_prog_run_kept(fn_select_plan().route, prog, owners, List[Int](), kept)
    return fold_x_word(slot)


struct KsRecords(Movable):
    """SC_OP_KS's two records of a call on the device: `words` their hand-off words, `signs` the first one's address."""
    var words: List[Int]
    var signs: Int

    def __init__(out self, mut lent: StatsLent, d: Int) raises:
        self.signs = lent.there.answers.room(SC_KS_OI * d)
        var numbers = lent.there.answers.room(SC_KS_OF * d)
        self.words = [lent.there.slots.word(self.signs, SC_KS_OI * d, True), lent.there.slots.word(numbers, SC_KS_OF * d, True)]

    def answer(self, mut lent: StatsLent, plan: KsTwoSample, mut fields: FnResult, narrow: Bool, refusal: String) raises:
        """The fields 0 to 3 (the statistic, its p-value, where it is attained and its sign) of the tests, after the operation: float32
        and int32 (`narrow`), or float64 and int64. `refusal`: the words that refuse a NaN in a sample (none: it is answered)."""
        var d = plan.d
        if refusal.byte_length() > 0:
            var said = words_home[DType.int32](self.signs, SC_KS_OI * d)
            for j in range(d):  # small-loop(the tests: the word that decides the refusal)
                if said[j * SC_KS_OI + 1] == -1:
                    raise Error(refusal)
        var size = 1 if narrow else 2
        var prog = EncProgram(xprep_r3("work"))
        var signs = enc_input(prog, SC_KS_OI * d, 0)
        var numbers = enc_input(prog, SC_KS_OF * d, 1)
        var o = prog.alloc(4 * size * d)
        prep_program_stage(prog.program, FI_KS_WORD, d, signs, numbers, SC_KS_OI, SC_KS_OF, o, d, size)
        for k in range(4):  # small-loop(the four answers)
            lent.put(fields, k, plan.shape, o + k * size * d)
        var ran = lent.run(prog, self.words, fields)
        lent.land(ran)
        _ = ran^  # read above
