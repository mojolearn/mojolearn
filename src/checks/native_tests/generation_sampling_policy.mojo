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
  C  ties: logits [1, 3, 3, 2]: greedy 1 (the lowest id of the maximum); top_k 1: always 1; top_k 2: ids 1 and 2
     with equal weights in id order: [2, 1, 1, 2, 1, 1, 1, 2]. Logits [-0.0, +0.0, -1.0]: one key, greedy 0, top_k 1: 0.
  D  k above the vocabulary: top_k 5 over 4 logits is refused by generation_op_check; top_k 4 is admitted (case A).
  E  a non-finite logit refuses the row with its lowest non-finite id: [0, NaN, +inf, 0] gives status 1 and the pad id,
     greedy and sampled; a finished row gives the pad id and status -1 whatever its logits.
  F  one row of 200,000 logits: -1000.0 everywhere (weight exp(-1000) = 0), 0.0 at ids 77 and 199,994: the network
     sorts 262,144 words, 3,125 tiles in 49 groups; the nucleus is the two zeros (77 first), so the ids are
     [199994, 77, 77, 199994, 77, 77, 77, 199994]; greedy over 200,000 logits with 5.0 at ids 150,001 and 199,999:
     150,001.
  G  two rows at once: row 0 four logits 0.0, row 1 [1, 3, 3, 2], top_k 1: [0, 1] (the rows do not mix).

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
    LM_PICK_SAMPLE,
)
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
          finished: List[Bool]) raises -> _Pick:
    var ints = _ints(b, v, sample, top_k)
    var fs: List[Float32] = [Float32(1.0), top_p]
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
            finished: List[Bool]) raises -> _Pick:
    var ints = _ints(b, v, sample, top_k)
    var fs: List[Float32] = [Float32(1.0), top_p]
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
    """The host arm gives `want_ids` and `want_status`; a GPU column's device driver gives the same."""
    var h = _host(logits, b, v, sample, top_k, top_p, position, finished)
    for r in range(b):  # small-loop(the check's rows)
        if h.ids[r] != want_ids[r] or h.status[r] != want_status[r]:
            _fail(what + ", the host: row " + String(r) + " gave id " + String(h.ids[r]) + " status "
                  + String(h.status[r]) + ", want " + String(want_ids[r]) + " status " + String(want_status[r]))
    comptime if not CPU_COLUMN_BUILD:
        var d = _device(logits, b, v, sample, top_k, top_p, position, finished)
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


def test_uniform_and_boundary() raises:
    var uniform: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    var two_bits: List[Int] = [3, 1, 0, 3, 0, 1, 0, 3]
    var top_bit: List[Int] = [1, 0, 0, 1, 0, 0, 0, 1]
    var above_half = bitcast[DType.float32](UInt32(0x3F000001))
    for p in range(8):  # small-loop(8 draw positions)
        _one(uniform, 4, True, 0, Float32(1.0), p, two_bits[p], "A uniform")
        _one(uniform, 4, True, 4, Float32(1.0), p, two_bits[p], "A uniform, top_k = the vocabulary")
        _one(uniform, 4, True, 0, Float32(0.5), p, top_bit[p], "B top_p 0.5 (the boundary token in)")
        _one(uniform, 4, True, 2, Float32(1.0), p, top_bit[p], "B top_k 2")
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
        _one(tied, 4, True, 1, Float32(1.0), p, 1, "C top_k 1 tie")
        _one(tied, 4, True, 2, Float32(1.0), p, 1 + top_bit[p], "C top_k 2 tie")
    var zeros: List[Float32] = [-0.0, 0.0, -1.0]
    _one(zeros, 3, False, 0, Float32(1.0), 0, 0, "C signed zero greedy")
    _one(zeros, 3, True, 1, Float32(1.0), 0, 0, "C signed zero top_k 1")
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
    var pair: List[Float32] = [0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 3.0, 2.0]
    var active: List[Bool] = [False, False]
    var ids: List[Int] = [0, 1]
    var status: List[Int] = [-1, -1]
    _expect(pair, 2, 4, True, 1, Float32(1.0), 3, active, ids, status, "G two rows, top_k 1")
    _expect(pair, 2, 4, False, 0, Float32(1.0), 3, active, ids, status, "G two rows, greedy")
    print("PASS GENERATION_SAMPLING wide row and batch")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
