# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The next-token pick, parallel inside a row (transformer/generation_sampling_f32.mojo's policy): lm_pick's host arm
(autograd/generation_host.mojo `lm_pick_host`, the units on the host pool) on every column, and on a GPU column the
device driver (autograd/generation_ops.mojo `lm_pick_run`) on the same inputs, which must give the same ids and status
words.

Every expected id is worked out by hand from the rule (the module note of generation_sampling_f32.mojo). The draws use
the integer-only SplitMix64 oracle of tokenizer/checks/generation_policy_check.mojo: for seed 0, row 0, positions
0 .. 7 the top two bits of the draw word are [3, 1, 0, 3, 0, 1, 0, 3] (its uniform-4 literal ids), so the top bit is
[1, 0, 0, 1, 0, 0, 0, 1]. With n equal weights the prefix sums are the exact integers 1 .. n, so a draw over the first
c ranks picks rank floor(u c): for c = 4 the two top bits, for c = 2 the top bit.

  A  uniform (four logits 0.0), top_k 0, top_p 1: ids [3, 1, 0, 3, 0, 1, 0, 3]; top_k 4 (= the vocabulary) the same.
  B  top_p at a boundary: four logits 0.0, top_p 0.5: limit = 0.5 * 4 = 2 = P(1) exactly, so the nucleus is ranks 0
     and 1 (the boundary token is in): ids = the top bit [1, 0, 0, 1, 0, 0, 0, 1]. top_p the next float above 0.5:
     the nucleus is three ranks, and a draw whose two top bits are 3 (positions 0, 3, 7) takes rank floor(3 u) = 2.
     A tie at the top_k cut is kept whole: four logits 0.0 with top_k 2 are four ranks, as case A.
  C  ties: logits [1, 3, 3, 2]: greedy 1 (the lowest id of the maximum); top_k 1 keeps both 3s, as top_k 2 does: ids 1
     and 2 with equal weights in id order: [2, 1, 1, 2, 1, 1, 1, 2]. Logits [-0.0, +0.0, -1.0]: one key, greedy 0; top_k
     1 keeps both zeros, and position 0's top bit takes id 1. 300 logits, 100 of them 3.0 at the ids 200 .. 299 and the
     rest 1.0, top_k 65: the cut and the tie end in different tiles; the ids are 200 + floor(100 u), whose range the two
     top bits q give: [200 + 25 q, 200 + 25 (q + 1)).
  D  k above the vocabulary: top_k 5 over 4 logits is refused by generation_op_check; top_k 4 is admitted (case A).
  E  a non-finite logit refuses the row with its lowest non-finite id: [0, NaN, +inf, 0] gives status 1 and the pad id,
     greedy and sampled; a finished row gives the pad id and status -1 whatever its logits.
  F  one row of 200,000 logits: -1000.0 everywhere (weight exp(-1000) = 0), 0.0 at ids 77 and 199,994: the network
     sorts 262,144 words, 3,125 tiles under a tree of 49 and 1 nodes; the nucleus is the two zeros (77 first), so
     the ids are [199994, 77, 77, 199994, 77, 77, 77, 199994]; greedy over 200,000 logits with 5.0 at ids 150,001
     and 199,999: 150,001.
  G  two rows at once, top_k 1: row 0 four logits 0.0, which all tie (position 3's two top bits: 3), row 1
     [1, 3, 2.5, 2], whose cut has no tie: [3, 1] (the rows do not mix).
  H  temperature. Huge (3e38) over [0, -1, -2, -3]: every delta / T is below the smallest normal float, flushed to
     zero, exp(0) = 1: uniform, ids = the two top bits [3, 1, 0, 3, 0, 1, 0, 3]. Tiny ordinary (1e-30) over
     [0, -1, 0.5, 0.5]: the two maxima weigh 1, the others exp(-5e29) = 0: ids 2 + the top bit. Subnormal (1e-40,
     the scaled branch) over the same logits: -0.5 * 2^24 / (1e-40 * 2^24) overflows to -inf, exp = 0: the same ids.
  I  top_p below the first probability: [2, 0, 0, 0] and top_p 1e-6: the nucleus is rank 0 alone: always id 0; tied
     maxima [1, 1, 0, 0] and top_p 0.1: rank 0 alone, the lowest id of the maximum: 0.
  J  -inf refuses as every non-finite logit: [0, -inf, 0, 0] gives status 1; one finite logit among -inf
     ([-inf, -inf, 3, -inf]) gives status 0 (the lowest non-finite id), greedy and sampled.
  K  a tree of three levels above the tiles: one row of 300,000 logits (4,688 tiles; 74, 2 and 1 nodes above):
     -1000.0 everywhere, 0.0 at ids 5 and 299,000: positions 0 .. 3 give [299000, 5, 5, 299000] (total = P(299,999)
     walks every level); 300,000 equal logits with top_p 0.5: limit 150,000 = P(149,999), so the nucleus is ranks
     0 .. 149,999 (tile 2,343, level-1 node 36), and a draw whose two top bits are q takes an id in
     [37,500 q, 37,500 (q + 1)) (u in [q / 4, (q + 1) / 4), target = u * 150,000 rounded, ids = ranks); greedy over
     300,000 logits with 5.0 at ids 280,000 and 299,999: 280,000.

The planted fault: transformer/sabotage/sampler_top_p_boundary.patch (tools/identity_lanes/native_faults.checks)
makes the nucleus leave out its boundary token (`p > limit`); case B's top_p 0.5 then keeps three ranks and position
0 picks 2, not 1, on both columns.
"""
from std.math import nan, inf
from std.memory import bitcast
from std.testing import TestSuite
from sequence.ops import FP
from sequence.exec_device import DeviceExec
from autograd.generation_ops import (
    lm_pick_run, lm_pick_scratch_words, lm_rows_words, generation_op_check, OPS_LM_PICK, LM_PICK_GREEDY,
    LM_PICK_SAMPLE, lm_ruled_pick_check, lm_ruled_pick_run,
)
from transformer.generation_policy_impl import (
    GenerationSamplingScratch, generation_row_result, generation_ruled_pick_rows,
)
from autograd.generation_beam_ops import lm_beam_step_run
from core.f32_pointer import floats_of
from transformer.generation_beams import BeamDraw, BeamScratch, beam_sequences, beam_state, beam_step_host
from transformer.generation_rules import GenerationRules, rules_ban_units, ruled_words
from autograd.generation_host import lm_pick_host
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD

comptime _PAD = 9


def _fail(message: String) raises:
    print("FAIL GENERATION_SAMPLING", message)
    raise Error(message)


def _rows(b: Int, position: Int, finished: List[Bool]) -> List[Float32]:
    """A rows state of b rows at `position`, no eos ids (generation_ops.mojo's layout)."""
    var w = List[Float32](length=lm_rows_words(b, 0), fill=bitcast[DType.float32](Int32(0)))
    for r in range(b):  # small-loop(the check's rows)
        w[r] = bitcast[DType.float32](Int32(1 if finished[r] else 0))
        w[2 * b + r] = bitcast[DType.float32](Int32(-1))
    w[3 * b] = bitcast[DType.float32](Int32(1))
    w[3 * b + 1] = bitcast[DType.float32](Int32(-1))
    w[3 * b + 2] = bitcast[DType.float32](Int32(position))
    return w^


def _ints(b: Int, v: Int, sample: Bool, top_k: Int) -> List[Int]:
    var ints: List[Int] = [b, v, _PAD, LM_PICK_SAMPLE if sample else LM_PICK_GREEDY, top_k, 0, 0]
    return ints^


struct _Pick(Movable):
    var ids: List[Int]
    var status: List[Int]

    def __init__(out self, b: Int):
        self.ids = List[Int]()
        self.status = List[Int]()


def _host(logits: List[Float32], b: Int, v: Int, sample: Bool, top_k: Int, top_p: Float32, position: Int,
          finished: List[Bool], temperature: Float32) raises -> _Pick:
    var ints = _ints(b, v, sample, top_k)
    var fs: List[Float32] = [temperature, top_p]
    generation_op_check(OPS_LM_PICK, 2, ints, fs)
    var rows = _rows(b, position, finished)
    var ids = List[Float32](length=b, fill=Float32(0))
    lm_pick_host(FP(unsafe_from_address=Int(logits.unsafe_ptr())), len(logits),
                 FP(unsafe_from_address=Int(rows.unsafe_ptr())), len(rows), ints, fs,
                 FP(unsafe_from_address=Int(ids.unsafe_ptr())))
    var out = _Pick(b)
    for r in range(b):  # small-loop(the check's rows)
        out.ids.append(Int(bitcast[DType.int32](ids[r])))
        out.status.append(Int(bitcast[DType.int32](rows[2 * b + r])))
    _ = logits
    return out^


def _device(logits: List[Float32], b: Int, v: Int, sample: Bool, top_k: Int, top_p: Float32, position: Int,
            finished: List[Bool], temperature: Float32) raises -> _Pick:
    var ints = _ints(b, v, sample, top_k)
    var fs: List[Float32] = [temperature, top_p]
    generation_op_check(OPS_LM_PICK, 2, ints, fs)
    var rows = _rows(b, position, finished)
    var words = lm_pick_scratch_words(b, v, ints[3])
    var ex = DeviceExec()
    var dl = ex.alloc(len(logits))
    var dr = ex.alloc(len(rows))
    var di = ex.alloc(b)
    var dk = ex.alloc(words[0])
    var dord = ex.alloc(words[0])
    var dw = ex.alloc(words[1])
    ex.upload(dl, FP(unsafe_from_address=Int(logits.unsafe_ptr())), len(logits))
    ex.upload(dr, FP(unsafe_from_address=Int(rows.unsafe_ptr())), len(rows))
    lm_pick_run(ex, dl, len(logits), dr, len(rows), ints, fs, di, dk, dord, dw)
    ex.sync()
    var ids = List[Float32](length=b, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(ids.unsafe_ptr())), di, b)
    ex.download(FP(unsafe_from_address=Int(rows.unsafe_ptr())), dr, len(rows))
    ex.sync()
    var out = _Pick(b)
    for r in range(b):  # small-loop(the check's rows)
        out.ids.append(Int(bitcast[DType.int32](ids[r])))
        out.status.append(Int(bitcast[DType.int32](rows[2 * b + r])))
    _ = logits
    return out^


def _expect(logits: List[Float32], b: Int, v: Int, sample: Bool, top_k: Int, top_p: Float32, position: Int,
            finished: List[Bool], want_ids: List[Int], want_status: List[Int], what: String) raises:
    _expect_t(logits, b, v, sample, top_k, top_p, position, finished, want_ids, want_status, what, Float32(1.0))


def _expect_t(logits: List[Float32], b: Int, v: Int, sample: Bool, top_k: Int, top_p: Float32, position: Int,
              finished: List[Bool], want_ids: List[Int], want_status: List[Int], what: String,
              temperature: Float32) raises:
    """The host arm gives `want_ids` and `want_status`; a GPU column's device driver gives the same."""
    var h = _host(logits, b, v, sample, top_k, top_p, position, finished, temperature)
    for r in range(b):  # small-loop(the check's rows)
        if h.ids[r] != want_ids[r] or h.status[r] != want_status[r]:
            _fail(what + ", the host: row " + String(r) + " gave id " + String(h.ids[r]) + " status "
                  + String(h.status[r]) + ", want " + String(want_ids[r]) + " status " + String(want_status[r]))
    comptime if not CPU_COLUMN_BUILD:
        var d = _device(logits, b, v, sample, top_k, top_p, position, finished, temperature)
        for r in range(b):  # small-loop(the check's rows)
            if d.ids[r] != h.ids[r] or d.status[r] != h.status[r]:
                _fail(what + ", the device: row " + String(r) + " gave id " + String(d.ids[r]) + " status "
                      + String(d.status[r]) + ", the host " + String(h.ids[r]) + " status " + String(h.status[r]))


def _one(logits: List[Float32], v: Int, sample: Bool, top_k: Int, top_p: Float32, position: Int, want: Int,
         what: String) raises:
    var finished: List[Bool] = [False]
    var ids: List[Int] = [want]
    var status: List[Int] = [-1]
    _expect(logits, 1, v, sample, top_k, top_p, position, finished, ids, status,
            what + " position " + String(position))


def _one_t(logits: List[Float32], v: Int, top_p: Float32, temperature: Float32, position: Int, want: Int,
           what: String) raises:
    """One sampled row, top_k 0, at `temperature`."""
    var finished: List[Bool] = [False]
    var ids: List[Int] = [want]
    var status: List[Int] = [-1]
    _expect_t(logits, 1, v, True, 0, top_p, position, finished, ids, status,
              what + " position " + String(position), temperature)


def test_uniform_and_boundary() raises:
    var uniform: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    var two_bits: List[Int] = [3, 1, 0, 3, 0, 1, 0, 3]
    var top_bit: List[Int] = [1, 0, 0, 1, 0, 0, 0, 1]
    var above_half = bitcast[DType.float32](UInt32(0x3F000001))
    for p in range(8):  # small-loop(8 draw positions)
        _one(uniform, 4, True, 0, Float32(1.0), p, two_bits[p], "A uniform")
        _one(uniform, 4, True, 4, Float32(1.0), p, two_bits[p], "A uniform, top_k = the vocabulary")
        _one(uniform, 4, True, 0, Float32(0.5), p, top_bit[p], "B top_p 0.5 (the boundary token in)")
        _one(uniform, 4, True, 2, Float32(1.0), p, two_bits[p], "B top_k 2, a tie at the cut")
        if two_bits[p] == 3:
            _one(uniform, 4, True, 0, above_half, p, 2, "B top_p above 0.5 (three ranks)")
        if two_bits[p] == 0:
            _one(uniform, 4, True, 0, above_half, p, 0, "B top_p above 0.5 (three ranks)")
    print("PASS GENERATION_SAMPLING uniform and boundary")


def test_ties_and_refusals() raises:
    var tied: List[Float32] = [1.0, 3.0, 3.0, 2.0]
    var top_bit: List[Int] = [1, 0, 0, 1, 0, 0, 0, 1]
    _one(tied, 4, False, 0, Float32(1.0), 0, 1, "C greedy tie")
    for p in range(8):  # small-loop(8 draw positions)
        _one(tied, 4, True, 1, Float32(1.0), p, 1 + top_bit[p], "C top_k 1, a tie at the cut")
        _one(tied, 4, True, 2, Float32(1.0), p, 1 + top_bit[p], "C top_k 2 tie")
    var zeros: List[Float32] = [-0.0, 0.0, -1.0]
    _one(zeros, 3, False, 0, Float32(1.0), 0, 0, "C signed zero greedy")
    _one(zeros, 3, True, 1, Float32(1.0), 0, 1, "C signed zero top_k 1")
    # the tie runs past the tile of its cut
    var across = List[Float32](length=300, fill=Float32(1.0))
    for k in range(200, 300):  # small-loop(the tied ids)
        across[k] = Float32(3.0)
    var two_bits: List[Int] = [3, 1, 0, 3]
    var alone: List[Bool] = [False]
    for p in range(4):  # small-loop(4 draw positions)
        var h = _host(across, 1, 300, True, 65, Float32(1.0), p, alone, Float32(1.0))
        var lo = 200 + 25 * two_bits[p]
        if h.status[0] != -1 or h.ids[0] < lo or h.ids[0] >= lo + 25:
            _fail("C a tie across tiles, the host: position " + String(p) + " gave id " + String(h.ids[0])
                  + ", want an id in [" + String(lo) + ", " + String(lo + 25) + ")")
        comptime if not CPU_COLUMN_BUILD:
            var d = _device(across, 1, 300, True, 65, Float32(1.0), p, alone, Float32(1.0))
            if d.ids[0] != h.ids[0] or d.status[0] != h.status[0]:
                _fail("C a tie across tiles, the device: position " + String(p) + " gave id " + String(d.ids[0])
                      + ", the host " + String(h.ids[0]))
    # D: top_k above the vocabulary is refused before any work
    var refused = False
    try:
        var ints = _ints(1, 4, True, 5)
        var fs: List[Float32] = [Float32(1.0), Float32(1.0)]
        generation_op_check(OPS_LM_PICK, 2, ints, fs)
    except:
        refused = True
    if not refused:
        _fail("D top_k 5 over 4 logits was admitted")
    # E: the lowest non-finite id refuses the row; a finished row gives the pad id
    var bad: List[Float32] = [0.0, nan[DType.float32](), inf[DType.float32](), 0.0]
    var active: List[Bool] = [False]
    var pad: List[Int] = [_PAD]
    var one: List[Int] = [1]
    _expect(bad, 1, 4, False, 0, Float32(1.0), 0, active, pad, one, "E greedy non-finite")
    _expect(bad, 1, 4, True, 0, Float32(1.0), 0, active, pad, one, "E sampled non-finite")
    var done: List[Bool] = [True]
    var none: List[Int] = [-1]
    _expect(bad, 1, 4, True, 0, Float32(1.0), 0, done, pad, none, "E finished row")
    print("PASS GENERATION_SAMPLING ties and refusals")


def test_wide_row_and_batch() raises:
    var v = 200000
    var wide = List[Float32](length=v, fill=Float32(-1000.0))
    wide[77] = Float32(0.0)
    wide[199994] = Float32(0.0)
    var want: List[Int] = [199994, 77, 77, 199994, 77, 77, 77, 199994]
    for p in range(8):  # small-loop(8 draw positions)
        _one(wide, v, True, 0, Float32(1.0), p, want[p], "F 200,000 logits")
    var peak = List[Float32](length=v, fill=Float32(-1.0))
    peak[150001] = Float32(5.0)
    peak[199999] = Float32(5.0)
    _one(peak, v, False, 0, Float32(1.0), 0, 150001, "F greedy over 200,000 logits")
    var pair: List[Float32] = [0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 2.5, 2.0]
    var active: List[Bool] = [False, False]
    var ids: List[Int] = [0, 1]
    var drawn: List[Int] = [3, 1]
    var status: List[Int] = [-1, -1]
    _expect(pair, 2, 4, True, 1, Float32(1.0), 3, active, drawn, status, "G two rows, top_k 1")
    _expect(pair, 2, 4, False, 0, Float32(1.0), 3, active, ids, status, "G two rows, greedy")
    print("PASS GENERATION_SAMPLING wide row and batch")


def test_temperature_nucleus_and_infinities() raises:
    var two_bits: List[Int] = [3, 1, 0, 3, 0, 1, 0, 3]
    var top_bit: List[Int] = [1, 0, 0, 1, 0, 0, 0, 1]
    var falling: List[Float32] = [0.0, -1.0, -2.0, -3.0]
    var pair_top: List[Float32] = [0.0, -1.0, 0.5, 0.5]
    for p in range(8):  # small-loop(8 draw positions)
        # H: huge, tiny ordinary and subnormal temperatures
        _one_t(falling, 4, Float32(1.0), Float32(3.0e38), p, two_bits[p], "H temperature 3e38 (uniform)")
        _one_t(pair_top, 4, Float32(1.0), Float32(1.0e-30), p, 2 + top_bit[p], "H temperature 1e-30")
        _one_t(pair_top, 4, Float32(1.0), Float32(1.0e-40), p, 2 + top_bit[p], "H temperature 1e-40 (scaled)")
        # I: top_p below the first probability
        var lead: List[Float32] = [2.0, 0.0, 0.0, 0.0]
        _one(lead, 4, True, 0, Float32(1.0e-6), p, 0, "I top_p 1e-6")
        var tied: List[Float32] = [1.0, 1.0, 0.0, 0.0]
        _one(tied, 4, True, 0, Float32(0.1), p, 0, "I top_p 0.1 over tied maxima")
    # J: -inf refuses as every non-finite logit; one finite logit among -inf
    var ninf = -inf[DType.float32]()
    var one_ninf: List[Float32] = [0.0, ninf, 0.0, 0.0]
    var one_finite: List[Float32] = [ninf, ninf, 3.0, ninf]
    var active: List[Bool] = [False]
    var pad: List[Int] = [_PAD]
    var at1: List[Int] = [1]
    var at0: List[Int] = [0]
    for s in range(2):  # small-loop(greedy, sampled)
        _expect(one_ninf, 1, 4, s == 1, 0, Float32(1.0), 0, active, pad, at1, "J one -inf")
        _expect(one_finite, 1, 4, s == 1, 0, Float32(1.0), 0, active, pad, at0, "J one finite logit")
    print("PASS GENERATION_SAMPLING temperature, nucleus and infinities")


def test_three_level_tree() raises:
    var v = 300000
    var top_bit: List[Int] = [1, 0, 0, 1, 0, 0, 0, 1]
    var two_bits: List[Int] = [3, 1, 0, 3, 0, 1, 0, 3]
    # K: two zeros among -1000.0: total = P(299,999) walks every level of the tree
    var sparse = List[Float32](length=v, fill=Float32(-1000.0))
    sparse[5] = Float32(0.0)
    sparse[299000] = Float32(0.0)
    for p in range(4):  # small-loop(4 draw positions: both top bits)
        _one(sparse, v, True, 0, Float32(1.0), p, 299000 if top_bit[p] == 1 else 5, "K 300,000 logits, two zeros")
    # K: 300,000 equal logits, top_p 0.5: the nucleus ends at rank 149,999; the id is the rank, in the quarter of
    # [0, 150,000) the draw's two top bits name
    var flat = List[Float32](length=v, fill=Float32(0.0))
    var active: List[Bool] = [False]
    for p in range(4):  # small-loop(4 draw positions: quarters 3, 1, 0)
        var h = _host(flat, 1, v, True, 0, Float32(0.5), p, active, Float32(1.0))
        var lo = 37500 * two_bits[p]
        if h.status[0] != -1 or h.ids[0] < lo or h.ids[0] >= lo + 37500:
            _fail("K 300,000 equal logits, top_p 0.5, the host: position " + String(p) + " gave id "
                  + String(h.ids[0]) + " status " + String(h.status[0]) + ", want an id in [" + String(lo) + ", "
                  + String(lo + 37500) + ")")
        comptime if not CPU_COLUMN_BUILD:
            var d = _device(flat, 1, v, True, 0, Float32(0.5), p, active, Float32(1.0))
            if d.ids[0] != h.ids[0] or d.status[0] != h.status[0]:
                _fail("K 300,000 equal logits, top_p 0.5, the device: position " + String(p) + " gave id "
                      + String(d.ids[0]) + ", the host " + String(h.ids[0]))
    # K: greedy over three levels
    var peak = List[Float32](length=v, fill=Float32(-1.0))
    peak[280000] = Float32(5.0)
    peak[299999] = Float32(5.0)
    _one(peak, v, False, 0, Float32(1.0), 0, 280000, "K greedy over 300,000 logits")
    print("PASS GENERATION_SAMPLING three-level tree")


def _ruled(logits: List[Float32], v: Int, sample: Bool, rules: GenerationRules, prompt: List[Int32],
           position: Int) raises -> Int:
    """One row's pick under `rules` after `prompt`: the id, by the CPU column's own pick."""
    var table = rules.table(prompt, 1, len(prompt), 8, List[Int]())
    var workspace = GenerationSamplingScratch()
    generation_ruled_pick_rows(FP(unsafe_from_address=Int(logits.unsafe_ptr())), 1, 1, v, not sample, Float32(1.0), 0, 1.0,
                               UInt64(0), position, rules, table, 1, workspace)
    _ = len(logits)  # read through its address above
    return generation_row_result(workspace, 1, v, 0)[0]


def _ruled_there(logits: List[Float32], v: Int, sample: Bool, rules: GenerationRules, prompt: List[Int32],
                 position: Int) raises -> Int:
    """The same pick by the device driver (a function of its own: the CPU build never makes its kernels)."""
    var table = rules.table(prompt, 1, len(prompt), 8, List[Int]())
    var active: List[Bool] = [False]
    var rows = _rows(1, position, active)
    var at = len(rows)
    var bans = rules_ban_units(FP(unsafe_from_address=Int(table.unsafe_ptr())), 1)
    var ints = _ints(1, v, sample, 0)
    ints.append(at)
    ints.append(bans)
    ints.append(Int(table[0]))
    for i in range(len(table)):  # small-loop(the check's table)
        rows.append(bitcast[DType.float32](table[i]))
    var fs = rules.floats(Float32(1.0), Float32(1.0))
    lm_ruled_pick_check(ints, fs)
    var ids = List[Float32](length=1, fill=Float32(0))
    var words = lm_pick_scratch_words(1, v, ints[3])
    var ex = DeviceExec()
    var dl = ex.bind(FP(unsafe_from_address=Int(logits.unsafe_ptr())), v)
    var dr = ex.bind(FP(unsafe_from_address=Int(rows.unsafe_ptr())), len(rows))
    var di = ex.alloc(1)
    var dk = ex.alloc(words[0])
    var dord = ex.alloc(words[0])
    var dw = ex.alloc(words[1])
    var ds = ex.alloc(v)
    var d2 = ex.alloc(ruled_words(1, v))
    lm_ruled_pick_run(ex, dl, v, dr, len(rows), ints, fs, di, dk, dord, dw, ds, d2)
    ex.download(FP(unsafe_from_address=Int(ids.unsafe_ptr())), di, 1)
    ex.sync()
    _ = len(logits)  # read through the pointers above
    _ = len(rows)
    return Int(bitcast[DType.int32](ids[0]))


def _expect_ruled(logits: List[Float32], v: Int, sample: Bool, rules: GenerationRules, prompt: List[Int32], position: Int,
                  want: Int, what: String) raises:
    var h = _ruled(logits, v, sample, rules, prompt, position)
    if h != want:
        _fail(what + ", the host: position " + String(position) + " gave id " + String(h) + ", want " + String(want))
    comptime if not CPU_COLUMN_BUILD:
        var d = _ruled_there(logits, v, sample, rules, prompt, position)
        if d != h:
            _fail(what + ", the device: position " + String(position) + " gave id " + String(d) + ", the host " + String(h))


def test_rules_and_cuts() raises:
    """L: 101 logits in two tiles, ln 300 at id 70 and 0 elsewhere: probabilities 3/4 and 1/400. The entropy is 1.714, the
    surprises 0.288 and 5.991, so id 70 is the nearer (1.426 against 4.278) and typical_p 1/2 keeps it alone; without the
    cut the first draw, 0.883, is past 3/4. Greedy: a penalty of 6 on id 70, in the prompt, leaves 5.704 / 6 = 0.951, still
    the largest; an n-gram size of 1 bans it, and then the lowest id of the rest. A penalty of 2 on a negative maximum: ids
    at -1 (id 3, in the prompt) and -3/2: -2 is below -3/2, so another id. min_p 1/2: the others are 1/300 of the largest:
    id 70 alone. top_h 1/10: over the 100 best the entropy's terms are 0.2144 for id 70 and 99 of 0.01501, 1.700 in all, so
    the second rank passes 0.1700 (the first already does, and stays): id 70 alone."""
    var wide = List[Float32](length=101, fill=Float32(0.0))
    wide[70] = Float32(5.70378247)
    var prompt: List[Int32] = [70]
    var typical = GenerationRules()
    typical.typical = 0.5
    for p in range(4):  # small-loop(4 draw positions)
        _expect_ruled(wide, 101, True, typical, prompt, p, 70, "L typical 1/2")
    var ratio = GenerationRules()
    ratio.min_p = 0.5
    var share = GenerationRules()
    share.top_h = 0.1
    for p in range(4):  # small-loop(4 draw positions)
        _expect_ruled(wide, 101, True, ratio, prompt, p, 70, "L min_p 1/2")
        _expect_ruled(wide, 101, True, share, prompt, p, 70, "L top_h 1/10")
    var penalty = GenerationRules()
    penalty.penalty = 6.0
    _expect_ruled(wide, 101, False, penalty, prompt, 0, 70, "L penalty 6")
    var once = GenerationRules()
    once.ngram = 1
    _expect_ruled(wide, 101, False, once, prompt, 0, 0, "L n-gram size 1")
    var low = List[Float32](length=5, fill=Float32(-1.5))
    low[3] = Float32(-1.0)
    var held: List[Int32] = [3]
    var twice = GenerationRules()
    twice.penalty = 2.0
    _expect_ruled(low, 5, False, twice, held, 0, 0, "L penalty 2 on a negative score")
    print("PASS GENERATION_SAMPLING rules and cuts")


def test_sampled_beam_step() raises:
    """M: one step of a sampled search outside a decode program (transformer/generation_beams.mojo `beam_step_host`; on a GPU
    column the same launches over host words, `lm_beam_step_run`). One prompt, two beams, one new token, both rows the
    logits ln (0.05, 0.4, 0.35, 0.1, 0.1), seed 0: the keys of the first beam's ids are -3.760, -0.345, 2.570, -3.566, -0.117
    (verify's identity.w1088b.generate-beam-sample works them out), so 2, 4, 1, 3 are drawn. The length ends every one: the
    two beams are the first two drawn, 2 then 4 by their scores, both from row 0; 1e9 below, the four are equal in float32,
    so the rows run on with the first two drawn too, 2 and 4. A state array of a row a word, 7 and 9, follows the rows: 7 and 7."""
    var logits: List[Float32] = [-2.995732, -0.916291, -1.049822, -2.302585, -2.302585,
                                 -2.995732, -0.916291, -1.049822, -2.302585, -2.302585]
    var draw = BeamDraw()
    draw.sample = True
    draw.cuts = GenerationRules().floats(Float32(1.0), Float32(1.0))
    var arms = 1 if CPU_COLUMN_BUILD else 2
    for arm in range(arms):  # small-loop(the host step, the device's)
        var what = String("M the host") if arm == 0 else String("M the device")
        var words = _rows(2, 0, [False, False])
        var at = len(words)
        var state = beam_state(1, 2, 1, 1.0)
        for i in range(len(state)):  # small-loop(the search's words)
            words.append(bitcast[DType.float32](state[i]))
        var next = List[Float32](length=2, fill=Float32(0))
        var array: List[Float32] = [7.0, 9.0]
        var wp = floats_of(words)
        if arm == 0:
            var scratch = BeamScratch()
            beam_step_host(floats_of(logits), 1, 5, 1, 2, 1, wp, 0, wp.unsafe_offset(at), wp, False, 0, draw, 0, False,
                           scratch, floats_of(next))
        else:
            comptime if not CPU_COLUMN_BUILD:
                var ints: List[Int] = [1, 5, 2, 1, 0, 0, 0, at, 0, 0, 0, 1, 0, 0, 0]
                var pieces: List[Int] = [Int(array.unsafe_ptr())]
                var floats: List[Int] = [2]
                lm_beam_step_run(floats_of(logits), len(logits), wp, len(words), ints, draw.cuts, floats_of(next), pieces, floats)
                if array[0] != 7 or array[1] != 7:
                    _fail(what + ": the state array is " + String(array[0]) + ", " + String(array[1]) + ", want 7, 7")
        for i in range(len(state)):  # small-loop(the search's words)
            state[i] = bitcast[DType.int32](words[at + i])
        if Int(bitcast[DType.int32](next[0])) != 2 or Int(bitcast[DType.int32](next[1])) != 4:
            _fail(what + ": the rows run on with " + String(Int(bitcast[DType.int32](next[0]))) + ", "
                  + String(Int(bitcast[DType.int32](next[1]))) + ", want 2, 4")
        var prompt: List[Int32] = [0, 0]
        var answer = beam_sequences(state, prompt, 1, 2, 1, 1, 2, 0)
        var want: List[Int32] = [0, 2, 0, 4]
        for i in range(4):  # small-loop(two sequences of two ids)
            if answer.wrote != 1 or answer.ids[i] != want[i]:
                _fail(what + ": id " + String(i) + " of the sequences is " + String(answer.ids[i]) + ", want " + String(want[i]))
        if answer.origins[0] != 0 or answer.origins[1] != 0:
            _fail(what + ": a sequence is not from row 0")
        _ = len(next)  # read through their views above
        _ = len(words)
        _ = len(array)
    _ = len(logits)
    print("PASS GENERATION_SAMPLING a sampled beam step")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
