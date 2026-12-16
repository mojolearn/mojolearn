# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Embedding forward's refusals name the FIRST bad input (audit parity-tests E, 2026-12-09; moved from
bindings/mojolearn/tests/test_ne3_blocks_embedding_entries.py at e8b04101e1^,
`test_embedding_refuses_first_bad_id_by_position` and `test_embedding_refuses_nonfinite_table_at_first_index`,
whose Python entry `embedding_forward` is gone).

The call is the typed body the host Embedding forward runs (embedding/host/embedding_host_words_run.mojo
`embedding_host_config`, `embedding_host_forward_released`, as checks/native_tests/embedding_host_fold.mojo calls
it; sequence/nn_graph_layer_member.mojo serves it through the C library). Its refusals scan eight cells at a time
and re-walk a block with a hit (`emb_refuse_ids_at`, `refuse_nonfinite_at`), so the cases put the bad cell in the
first block, at a block's last and next cells, and in the scalar tail, with a SECOND bad cell after it that must not
be the one named. Expected words are the old test's literals.

    cases 0-3  V 11, d 3, T 29; ids all 0 but ids[bad_at] = 11 (bad_at 0, 7, 8, 28) and ids[28] = -1 (11 when
               bad_at is 28): refused with "id 11 at position <bad_at> is outside"
    case 4     V 9, d 4, T 3, ids 0; W ones with W[5, 2] = inf (flat 22) and W[7, 0] = NaN (flat 28): refused with
               "infinity in W at flat index 22"

Each case owns its buffers, so the table runs across the host cores (`check_cases`).
"""
from std.math import inf, nan
from std.testing import TestSuite
from embedding.checks.embedding_oracle import EMB_NO_PADDING_IDX
from embedding.host.embedding_host_words_run import embedding_host_config, embedding_host_forward_released
from core.hostptr import f32_ptr, i32_ptr
from checks.native_tests.testsuite_cases import check_cases, require

comptime PARITY_NE3_CASES = 5


def _refusal(var w: List[Float32], var ids: List[Int32], vocab: Int, width: Int) raises -> String:
    """The forward's refusal text ("" when it does not refuse)."""
    var cfg = embedding_host_config(vocab, width, EMB_NO_PADDING_IDX, False)
    var y = List[Float32](length=len(ids) * width, fill=Float32(-7))
    var text = String("")
    try:
        embedding_host_forward_released(f32_ptr(Int(w.unsafe_ptr())), i32_ptr(Int(ids.unsafe_ptr())), len(ids), cfg,
                                        Int(y.unsafe_ptr()))
    except problem:
        text = String(problem)
    _ = w  # read through its address by the synchronous call above
    _ = ids
    _ = y
    return text^


def _case(unit: Int) raises:
    if unit < 4:
        var positions: List[Int] = [0, 7, 8, 28]
        var bad_at = positions[unit]
        var w = List[Float32](length=11 * 3, fill=Float32(1))
        var ids = List[Int32](length=29, fill=Int32(0))
        ids[bad_at] = 11
        ids[28] = Int32(-1) if bad_at != 28 else Int32(11)
        var text = _refusal(w^, ids^, 11, 3)
        var want = "id 11 at position " + String(bad_at) + " is outside"
        require(text.find(want) >= 0, "bad_at " + String(bad_at) + ": expected '" + want + "', got '" + text + "'")
        return
    var w = List[Float32](length=9 * 4, fill=Float32(1))
    w[5 * 4 + 2] = inf[DType.float32]()
    w[7 * 4 + 0] = nan[DType.float32]()
    var ids = List[Int32](length=3, fill=Int32(0))
    var text = _refusal(w^, ids^, 9, 4)
    require(text.find("infinity in W at flat index 22") >= 0,
            "the first non-finite cell of W must be named: got '" + text + "'")


def test_embedding_refuses_the_first_bad_input() raises:
    check_cases("parity_ne3_embedding", PARITY_NE3_CASES, _case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
