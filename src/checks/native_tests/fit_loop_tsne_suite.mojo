# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The fit loop clock of TSNE's gradient loop (lane ab-loop-mode / alm-iter,
2026-11-24): `tsne_fit_device` and `tsne_fit_host` on an 8-row fixture with
max_iter K. The loop always runs max_iter steps (TSNE's n_iter_), so the check
is that each column writes a non-negative loop time through `loop_word`
(the fit's `fit_loop_` milliseconds). Also here, on the same fixture (audit
w1050a): a fit by another metric whose distances are held in several blocks of
rows is bit for bit the fit of one block, on each column.

Suite module (no `main`): checks/native_tests/fit_loop_tsne.mojo runs
`run_checks`."""
from checks.native_tests.testsuite_cases import require
from core.pairwise_ask import PairwiseAsk
from neighbors.impl.distance.detail.distance_cells import PD_CITYBLOCK
from x_ann.tsne_core import TS_BLOCK_WORDS, tsne_block_rows
from x_ann.tsne_device import tsne_fit_device
from x_ann.host.tsne_host import tsne_fit_host

comptime K = 6
comptime N = 8


def _fixture() -> List[Float32]:
    var values: List[Float32] = [0.0, 0.1, 1.0, 1.2, 0.2, 0.0, 1.1, 0.9, 3.0, 3.1, 4.0, 4.2, 3.2, 3.0, 4.1, 3.9]
    return values^


def _start() -> List[Float32]:
    var values = List[Float32](length=2 * N, fill=Float32(0.0))
    for i in range(2 * N):  # small-loop(16 start coordinates)
        values[i] = Float32(i % 5) * Float32(1e-4)
    return values^


def _fit(device: Bool) raises:
    var word = List[Int](length=1, fill=-1)
    var y = List[Float32]()
    var kl = Float32(0.0)
    if device:
        _ = tsne_fit_device(_fixture(), N, 2, _start(), Float32(2.0), Float32(12.0), Float32(50.0), Float32(1.0), K, 2,
                            y, kl, 0, Int(word.unsafe_ptr()))
    else:
        _ = tsne_fit_host(_fixture(), N, 2, _start(), Float32(2.0), Float32(12.0), Float32(50.0), Float32(1.0), K, 2,
                          y, kl, Int(word.unsafe_ptr()))
    var column = String(" device") if device else String(" host")
    require(word[0] >= 0, "TSNE" + column + ": the loop time was not written")
    require(len(y) == 2 * N, "TSNE" + column + ": embedding size")


def _asked_fit[BLOCK_WORDS: Int](device: Bool) raises -> List[Float32]:
    """The fixture's fit by the manhattan distance, its distances held BLOCK_WORDS words at a time; two neighbours a row."""
    var ask = PairwiseAsk()
    ask.code = PD_CITYBLOCK
    var words = List[Int]()
    ask.put_ints(words)
    var y = List[Float32]()
    var kl = Float32(0.0)
    if device:
        _ = tsne_fit_device[BLOCK_WORDS](_fixture(), N, 2, _start(), Float32(0.5), Float32(12.0), Float32(50.0), Float32(1.0),
                                         K, 2, y, kl, asked=words)
    else:
        _ = tsne_fit_host[BLOCK_WORDS](_fixture(), N, 2, _start(), Float32(0.5), Float32(12.0), Float32(50.0), Float32(1.0),
                                       K, 2, y, kl, asked=words)
    return y^


def _blocks(device: Bool) raises:
    """A fit whose rows take several blocks is the fit of one block (audit w1050a: the product's block holds 8,192 rows, so
    no small fit reaches a second one): 3 rows a block, blocks of 3, 3 and 2; then a block a row."""
    var column = String(" device") if device else String(" host")
    require(tsne_block_rows[3 * N](N) == 3 and tsne_block_rows[1](N) == 1 and tsne_block_rows(N) == N,
            "TSNE" + column + ": the rows a block holds")
    var whole = _asked_fit[TS_BLOCK_WORDS](device)
    var threes = _asked_fit[3 * N](device)
    var ones = _asked_fit[1](device)
    require(len(whole) == 2 * N and len(threes) == 2 * N and len(ones) == 2 * N, "TSNE" + column + ": embedding size")
    var moved = False
    var start = _start()
    for i in range(2 * N):  # small-loop(16 coordinates)
        require(threes[i] == whole[i] and ones[i] == whole[i], "TSNE" + column + ": coordinate " + String(i)
                + " of a fit in blocks is not the fit's in one block")
        moved = moved or whole[i] != start[i]
    require(moved, "TSNE" + column + ": the fit moved nothing")


def run_checks() raises:
    _fit(False)
    _fit(True)
    _blocks(False)
    _blocks(True)
