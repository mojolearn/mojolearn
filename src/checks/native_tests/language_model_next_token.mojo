# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device ids must be the host column's, which follow from equal bits
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A language model's greedy next token (lane p090n-bytelm, 2026-12-01): `agm_next_token_launch`
(autograd/model_ops.mojo: OP_AGM_NEXT_TOKEN_LANE over the lanes of every row, OP_AGM_NEXT_TOKEN_LEVEL a level of the
candidate tree, then OP_AGM_NEXT_TOKEN a row, the root), the body of model_predict OUT_NEXT_TOKEN
(Sequential.next_tokens), on a hand-written logits table.

Three rows of 4 positions by 5 vocabulary logits ((length, vocab) row-major a row, lm_head's output; one lane a row,
the tree's only leaf and root):
  - row 0, last position (3): logits [0.5, 2.0, -1.0, 2.0, 1.5]: a tie at ids 1 and 3, the lowest id wins: 1;
  - row 1, last position: [-3.0, -2.0, -2.5, -1.0, -4.0]: 3;
  - row 2, last position: [NaN, 0.25, 0.75, 0.75, 0.5]: a NaN at id 0 never replaces and is never replaced by a
    comparison (agm_first_max starts from it: best stays NaN, id 0), so the id is 0, the row argmax's rule;
  - with lengths [2, 4, 1]: row 0 at position 1 ([1.0, 0.0, 3.0, 3.0, 0.0] -> 2), row 1 at its last (3), row 2
    at position 0 ([-1.0, -0.5, -0.5, -2.0, -0.75] -> 1).
Every other position holds 9.0 at id 4, so a wrong position shows as id 4. The ids are int32 bit patterns.
A second table (`_wide_tokens`): two rows of 1000 logits, 16 lanes a row (one tree level: the root reads the 16
lanes), a NaN first in its lane and a tie across lanes (517), and a maximum one before the last id (998). A third
(`_deep_token`): one row of 300,000 logits, 4,688 lanes, a tree of three levels above the lanes (74, 2, 1 nodes): a
NaN first in its lane and a tie across level-2 nodes (280,000).
Columns: the CPU column runs on HostExec; the device column runs DeviceExec AND HostExec and requires the same ids.
Fault arms: coverage-autograd-lm_next_token_id_cpu / _gpu (every id one off)."""
from std.math import nan
from std.memory import bitcast
from std.testing import TestSuite
from autograd.model_ops import agm_next_token_launch, agm_next_token_lanes
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD

comptime _ROWS = 3
comptime _LEN = 4
comptime _VOCAB = 5


def _fail(message: String) raises:
    print("FAIL LM_NEXT_TOKEN", message)
    raise Error(message)


def _logits() -> List[Float32]:
    var v = List[Float32](length=_ROWS * _LEN * _VOCAB, fill=Float32(0))
    for r in range(_ROWS):  # small-loop(3 rows of the check table)
        for p in range(_LEN):  # small-loop(4 positions)
            v[(r * _LEN + p) * _VOCAB + 4] = Float32(9.0)
    var last0: List[Float32] = [0.5, 2.0, -1.0, 2.0, 1.5]
    var last1: List[Float32] = [-3.0, -2.0, -2.5, -1.0, -4.0]
    var last2: List[Float32] = [nan[DType.float32](), 0.25, 0.75, 0.75, 0.5]
    var pos1_row0: List[Float32] = [1.0, 0.0, 3.0, 3.0, 0.0]
    var pos0_row2: List[Float32] = [-1.0, -0.5, -0.5, -2.0, -0.75]
    for k in range(_VOCAB):  # small-loop(5 vocabulary logits)
        v[(0 * _LEN + 3) * _VOCAB + k] = last0[k]
        v[(1 * _LEN + 3) * _VOCAB + k] = last1[k]
        v[(2 * _LEN + 3) * _VOCAB + k] = last2[k]
        v[(0 * _LEN + 1) * _VOCAB + k] = pos1_row0[k]
        v[(2 * _LEN + 0) * _VOCAB + k] = pos0_row2[k]
    return v^


def _next_tokens[E: Exec](mut ex: E, ragged: Bool) raises -> List[Int]:
    var host = _logits()
    var n = len(host)
    var logits = ex.alloc(n)
    ex.upload(logits, FP(unsafe_from_address=Int(host.unsafe_ptr())), n)
    var picks = ex.alloc(_ROWS)
    var lengths: List[Float32] = [2.0, 4.0, 1.0]
    var dlen: Optional[FP] = None
    if ragged:
        var held = ex.alloc(_ROWS)
        ex.upload(held, FP(unsafe_from_address=Int(lengths.unsafe_ptr())), _ROWS)
        dlen = held
    agm_next_token_launch(ex, logits, picks, _ROWS, _LEN, _VOCAB, dlen)
    ex.sync()
    var back = List[Float32](length=_ROWS, fill=Float32(-7))
    ex.download(FP(unsafe_from_address=Int(back.unsafe_ptr())), picks, _ROWS)
    ex.sync()
    var ids = List[Int]()
    for r in range(_ROWS):  # small-loop(3 rows)
        ids.append(Int(bitcast[DType.int32](back[r])))
    _ = host^
    _ = lengths^
    return ids^


def _check(ids: List[Int], want: List[Int], what: String) raises:
    for r in range(len(want)):  # small-loop(3 rows)
        if ids[r] != want[r]:
            _fail(what + ": row " + String(r) + " gave id " + String(ids[r]) + ", want " + String(want[r]))


def _deep_token[E: Exec](mut ex: E) raises -> Int:
    # One row of one position by 300,000 logits: agm_next_token_lanes = 4,688 lanes of at most 64 ids; the candidate
    # tree has levels of 74, 2 and 1 nodes above the lanes. -1.0 everywhere, a NaN at id 3,408 (lane 3,408's first
    # id), 7.5 at ids 280,000 (lane 3,408, after the NaN; level-1 node 53, level-2 node 0) and 299,999 (lane 4,655;
    # level-1 node 72, level-2 node 1): the NaN never replaces, and the tie keeps the lowest id: 280,000.
    var v = 300000
    var host = List[Float32](length=v, fill=Float32(-1.0))
    host[3408] = nan[DType.float32]()
    host[280000] = Float32(7.5)
    host[299999] = Float32(7.5)
    var logits = ex.alloc(v)
    ex.upload(logits, FP(unsafe_from_address=Int(host.unsafe_ptr())), v)
    var picks = ex.alloc(1)
    agm_next_token_launch(ex, logits, picks, 1, 1, v, None)
    ex.sync()
    var back = List[Float32](length=1, fill=Float32(-7))
    ex.download(FP(unsafe_from_address=Int(back.unsafe_ptr())), picks, 1)
    ex.sync()
    _ = host^
    return Int(bitcast[DType.int32](back[0]))


def _wide_tokens[E: Exec](mut ex: E) raises -> List[Int]:
    # Two rows of one position by 1000 logits (16 lanes of at most 64 ids: agm_next_token_lanes(1000) = 16):
    #   row 0: -1.0 everywhere, a NaN at id 5 (lane 5's first id), 7.5 at ids 999 (lane 7) and 517 (lane 5, after
    #          the NaN): the NaN never replaces, and the tie across lanes keeps the lowest id: 517;
    #   row 1: k * 0.001 at id k, ascending, with id 998 raised to 2.0: 998 (not the last id).
    var v = 1000
    var host = List[Float32](length=2 * v, fill=Float32(-1.0))
    host[5] = nan[DType.float32]()
    host[999] = Float32(7.5)
    host[517] = Float32(7.5)
    for k in range(v):  # small-loop(1000 logits of the check row)
        host[v + k] = Float32(k) * Float32(0.001)
    host[v + 998] = Float32(2.0)
    var logits = ex.alloc(2 * v)
    ex.upload(logits, FP(unsafe_from_address=Int(host.unsafe_ptr())), 2 * v)
    var picks = ex.alloc(2)
    agm_next_token_launch(ex, logits, picks, 2, 1, v, None)
    ex.sync()
    var back = List[Float32](length=2, fill=Float32(-7))
    ex.download(FP(unsafe_from_address=Int(back.unsafe_ptr())), picks, 2)
    ex.sync()
    var ids: List[Int] = [Int(bitcast[DType.int32](back[0])), Int(bitcast[DType.int32](back[1]))]
    _ = host^
    return ids^


def test_next_token_wide_rows() raises:
    if agm_next_token_lanes(1000) != 16 or agm_next_token_lanes(1024) != 16 or agm_next_token_lanes(1025) != 17:
        _fail("agm_next_token_lanes is not one lane a 64 ids")
    var want: List[Int] = [517, 998]
    var host = HostExec()
    _check(_wide_tokens(host), want, "the host, 1000 logits a row")
    var deep: List[Int] = [_deep_token(host)]
    var deep_want: List[Int] = [280000]
    _check(deep, deep_want, "the host, 300,000 logits (three tree levels)")
    comptime if not CPU_COLUMN_BUILD:
        var dev = DeviceExec()
        _check(_wide_tokens(dev), want, "the device, 1000 logits a row")
        var deep_dev: List[Int] = [_deep_token(dev)]
        _check(deep_dev, deep_want, "the device, 300,000 logits (three tree levels)")
    print("PASS LM_NEXT_TOKEN_WIDE", len(want))


def test_next_token_columns() raises:
    var last: List[Int] = [1, 3, 0]
    var ragged: List[Int] = [2, 3, 1]
    var host = HostExec()
    _check(_next_tokens(host, False), last, "the host, last position")
    _check(_next_tokens(host, True), ragged, "the host, lengths")
    comptime if not CPU_COLUMN_BUILD:
        var dev = DeviceExec()
        _check(_next_tokens(dev, False), last, "the device, last position")
        _check(_next_tokens(dev, True), ragged, "the device, lengths")
    print("PASS LM_NEXT_TOKEN", len(last))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
