# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The doublet detector's bodies and host column (lane sc-scrublet-1, 2026-11-28; x_prep/scrublet.mojo,
x_prep/host/scrublet_host.mojo, the same bodies the device kernels run one thread per item).

    the parents: item draws are the words a serial walk of the splitmix64 stream reaches
    numpy's round: half to even
    the embedding: a dense X and its CSR form give the same words; every observed gene column has mean 0 after the
        z-score (to float32 rounding) and a doublet's row is its parents' rows added, then normalised
    the score: a cell whose k neighbours are all simulated against one with none, Scrublet's formula by hand
    the automatic threshold: two separated bumps give a centre between them; one bump is refused
    the table layouts (lane sc-scrublet-2): DB_OP_FIT's spans and the host column's refusal of it; the device-view
        ops appended at the END of the PCA and neighbors tables (the existing ids unchanged) and their spans
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.fixture_rng import splitmix64_next
from x_decomp.decomp_entry_table_pca import (
    PCA_OP_FIT_OWNED, PCA_OP_FIT_DEVICE_X, PCA_OPERATION_COUNT, pca_ops_check_spans, pca_device_x_check_spans,
)
from neighbors.neighbors_entry_table import (
    NB_OP_SEARCH, NB_OP_INDEX_PREPARE_FOLD, NB_OP_SEARCH_DEVICE, NB_OPERATION_COUNT, nb_ops_check_spans,
)
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from x_prep.scrublet_table import DB_OP_EMBED, DB_OP_PROJECT, DB_OP_SCORE, DB_OP_FIT, DB_OPERATION_COUNT, db_ops_check_spans
from x_prep.host.scrublet_host import scrublet_ops_host_v1
from x_prep.scrublet import (
    DbF32P, DbI32P, DbU32P, DB_BINS, DB_THRESHOLD_OK, DB_THRESHOLD_NO_MODES, db_draw, db_round_half_even, db_score,
    db_threshold_minimum,
)
from x_prep.host.scrublet_host import scrublet_embed_host


def _fp(mut v: List[Float32]) -> DbF32P:
    return DbF32P(unsafe_from_address=Int(v.unsafe_ptr()))


def _ip(mut v: List[Int32]) -> DbI32P:
    return DbI32P(unsafe_from_address=Int(v.unsafe_ptr()))


def test_draws_are_the_serial_stream() raises:
    var seed = UInt64(7)
    var s = seed
    for k in range(64):  # small-loop: 64 words of the stream
        var serial = Int(splitmix64_next(s) % UInt64(13))
        require(db_draw(seed, k, 13) == serial, "draw " + String(k) + " differs from the serial stream")


def test_round_half_even() raises:
    require(db_round_half_even(2.5) == 2, "2.5 -> 2")
    require(db_round_half_even(3.5) == 4, "3.5 -> 4")
    require(db_round_half_even(1.4142) == 1, "1.41 -> 1")
    require(db_round_half_even(8.66) == 9, "8.66 -> 9")
    require(db_round_half_even(22.5) == 22, "22.5 -> 22")


def test_dense_and_csr_embeddings_agree() raises:
    # 6 cells x 4 genes, genes 0, 2, 3 selected, 6 doublets
    var n = 6
    var genes_all = 4
    var m = 6
    var g = 3
    var x: List[Float32] = [1.0, 0.0, 2.0, 3.0, 0.0, 4.0, 1.0, 0.0, 2.0, 2.0, 0.0, 1.0,
                            5.0, 0.0, 0.0, 1.0, 0.0, 1.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0]
    var genes: List[Int32] = [0, 2, 3]
    # the CSR form, zeros dropped
    var indptr = List[Int32]()
    var indices = List[Int32]()
    var data = List[Float32]()
    indptr.append(Int32(0))
    for r in range(n):  # small-loop: the fixture's rows
        for c in range(genes_all):
            if x[r * genes_all + c] != Float32(0):
                indices.append(Int32(c))
                data.append(x[r * genes_all + c])
        indptr.append(Int32(len(indices)))
    var cells = n + m
    var zd = List[Float32](length=cells * g, fill=Float32(0))
    var zc = List[Float32](length=cells * g, fill=Float32(0))
    var pd = List[Int32](length=2 * m, fill=Int32(0))
    var pc = List[Int32](length=2 * m, fill=Int32(0))
    scrublet_embed_host(Int(x.unsafe_ptr()), 0, 0, Int(genes.unsafe_ptr()), Int(zd.unsafe_ptr()), Int(pd.unsafe_ptr()),
                        n, genes_all, 0, False, g, m, 3, False)
    scrublet_embed_host(Int(data.unsafe_ptr()), Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()),
                        Int(genes.unsafe_ptr()), Int(zc.unsafe_ptr()), Int(pc.unsafe_ptr()), n, genes_all, len(data),
                        True, g, m, 3, False)
    for i in range(2 * m):  # small-loop: the same parents
        require(pd[i] == pc[i], "parents differ at " + String(i))
        require(Int(pd[i]) >= 0 and Int(pd[i]) < n, "a parent outside the observed cells")
    for i in range(cells * g):  # small-loop: the same words
        require(zd[i] == zc[i], "dense and CSR embeddings differ at " + String(i))
    for j in range(g):  # small-loop: each selected gene's observed mean
        var s = Float64(0)
        for r in range(n):
            s += Float64(zd[r * g + j])
        require(abs(s / Float64(n)) < 1e-5, "observed mean of gene " + String(j) + " is " + String(s / Float64(n)))
    _ = x^
    _ = genes^
    _ = data^
    _ = indptr^
    _ = indices^


def test_score_by_hand() raises:
    # n = 2 observed, m = 2 simulated, k = 2 (kq = 3): cell 0's neighbours are itself and the two doublets, cell 1's
    # itself and cell 0 then a doublet; rho = 0.1, se_rho = 0.02
    var ids: List[UInt32] = [0, 2, 3, 1, 0, 2, 2, 3, 0, 3, 2, 1]
    var scores = List[Float32](length=4, fill=Float32(0))
    var errors = List[Float32](length=4, fill=Float32(0))
    var ip = DbU32P(unsafe_from_address=Int(ids.unsafe_ptr()))
    for r in range(4):  # small-loop: the four cells
        db_score(ip, 3, 2, 2, 2, Float32(0.1), Float32(0.02), r, _fp(scores), _fp(errors))
    # cell 0: nd = 2, q = 3/4, r_s = 1: Ld = 0.075 / (0.9 - 0.75 * 0.8) = 0.25
    require(abs(Float64(scores[0]) - 0.25) < 1e-6, "cell 0 score " + String(scores[0]))
    # cell 1: nd = 1 (cell 0, then doublet 2), q = 1/2: Ld = 0.05 / (0.9 - 0.5 * 0.8) = 0.1
    require(abs(Float64(scores[1]) - 0.1) < 1e-6, "cell 1 score " + String(scores[1]))
    require(scores[0] > scores[1], "the cell with only simulated neighbours scores higher")
    require(errors[0] > Float32(0) and errors[1] > Float32(0), "positive standard errors")
    _ = ids^


def test_threshold_two_modes() raises:
    var hist = List[Int32](length=DB_BINS, fill=Int32(0))
    for k in range(DB_BINS):  # small-loop: two bumps, at bins 40 and 200
        var a = k - 40
        var b = k - 200
        var v = 0
        if a > -20 and a < 20:
            v += 400 - a * a
        if b > -20 and b < 20:
            v += 200 - (b * b) // 2
        hist[k] = Int32(max(v, 0))
    var rng: List[Float32] = [0.0, 1.0]
    var h = List[Float32](length=DB_BINS, fill=Float32(0))
    var nh = List[Float32](length=DB_BINS, fill=Float32(0))
    var two = List[Int32](length=2, fill=Int32(0))
    var out = List[Float32](length=1, fill=Float32(-1))
    var status = db_threshold_minimum(_ip(hist), _fp(rng), _fp(h), _fp(nh), _ip(two), _fp(out))
    require(status == DB_THRESHOLD_OK, "two bumps: no threshold")
    var lo = Float32(60.0 / 256.0)
    var hi = Float32(180.0 / 256.0)
    require(out[0] > lo and out[0] < hi, "the threshold " + String(out[0]) + " is not between the bumps")
    # one bump: refused
    for k in range(DB_BINS):  # small-loop: one bump at bin 128
        var a = k - 128
        hist[k] = Int32(max(400 - a * a, 0))
    status = db_threshold_minimum(_ip(hist), _fp(rng), _fp(h), _fp(nh), _ip(two), _fp(out))
    require(status == DB_THRESHOLD_NO_MODES, "one bump must give no threshold")
    _ = hist^
    _ = rng^
    _ = h^
    _ = nh^
    _ = two^
    _ = out^


def _refused(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, rr: Int, which: Int) -> Bool:
    """Whether the span check `which` (0 scrublet, 1 pca owned, 2 pca device-view, 3 neighbors) refuses."""
    try:
        if which == 0:
            db_ops_check_spans(op, aa, na, pp, np, ff, nf, rr)
        elif which == 1:
            pca_ops_check_spans(op, aa, na, pp, np, ff, nf, rr)
        elif which == 2:
            pca_device_x_check_spans(aa, na, pp, np, ff, nf, rr)
        else:
            nb_ops_check_spans(op, aa, na, pp, np, ff, nf, rr)
        return False
    except:
        return True


def test_table_layouts() raises:
    var words = List[Int](length=16, fill=0)
    var reals = List[Float64](length=2, fill=0.0)
    var result = List[Int](length=1, fill=0)
    var aa = Int(words.unsafe_ptr())
    var ff = Int(reals.unsafe_ptr())
    var rr = Int(result.unsafe_ptr())
    # the Scrublet table: the three host-word ids keep their spans, DB_OP_FIT is the fourth
    require(DB_OP_EMBED == 0 and DB_OP_PROJECT == 1 and DB_OP_SCORE == 2 and DB_OP_FIT == 3
            and DB_OPERATION_COUNT == 4, "scrublet operation ids")
    require(not _refused(DB_OP_FIT, aa, 11, aa, 14, ff, 2, rr, 0), "DB_OP_FIT's spans refused")
    require(_refused(DB_OP_FIT, aa, 7, aa, 5, ff, 2, rr, 0), "DB_OP_FIT with the score's spans accepted")
    require(not _refused(DB_OP_SCORE, aa, 7, aa, 5, ff, 2, rr, 0), "DB_OP_SCORE's spans refused")
    # the PCA table: the owned fit keeps id 0 and its spans; the device-view fit is id 1 with its own check, and the
    # owned fit's check refuses id 1 (the CPU column's refusal)
    require(PCA_OP_FIT_OWNED == 0 and PCA_OP_FIT_DEVICE_X == 1 and PCA_OPERATION_COUNT == 2, "pca operation ids")
    require(not _refused(PCA_OP_FIT_OWNED, aa, 9, aa, 6, ff, 1, rr, 1), "the owned fit's spans refused")
    require(_refused(PCA_OP_FIT_DEVICE_X, aa, 3, aa, 3, ff, 0, rr, 1), "the owned check accepted the device-view id")
    require(not _refused(PCA_OP_FIT_DEVICE_X, aa, 3, aa, 3, ff, 0, rr, 2), "the device-view spans refused")
    require(_refused(PCA_OP_FIT_DEVICE_X, aa, 9, aa, 6, ff, 1, rr, 2), "the device-view check accepted 9 addresses")
    # the neighbors table: SEARCH and the fold prepare keep their ids; the device-view search keeps 15 (the radius
    # votes of lane radius-est-1, lane w709's metric space and the code counts were appended after it: 20 operations)
    require(NB_OP_SEARCH == 9 and NB_OP_INDEX_PREPARE_FOLD == 14 and NB_OP_SEARCH_DEVICE == 15
            and NB_OPERATION_COUNT == 20, "neighbors operation ids")
    require(not _refused(NB_OP_SEARCH, aa, 4, aa, 7, ff, 1, rr, 3), "SEARCH's spans refused")
    require(not _refused(NB_OP_SEARCH_DEVICE, aa, 4, aa, 5, ff, 0, rr, 3), "SEARCH_DEVICE's spans refused")
    require(_refused(NB_OP_SEARCH_DEVICE, aa, 4, aa, 7, ff, 1, rr, 3), "SEARCH_DEVICE with SEARCH's spans accepted")
    # the CPU column refuses DB_OP_FIT before it reads any word
    var entry: NativeDescriptorCall = scrublet_ops_host_v1
    var addrs = List[Int](length=11, fill=8)
    var ints = List[Int](length=14, fill=1)
    var floats = List[Float64](length=2, fill=0.1)
    var refused = False
    try:
        _ = native_descriptor_call(entry, DB_OP_FIT, addrs, ints, floats)
    except:
        refused = True
    require(refused, "the CPU column ran DB_OP_FIT")
    _ = words^
    _ = reals^
    _ = result^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
