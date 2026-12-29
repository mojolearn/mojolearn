# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the chem family (lane nf-chem, 2026-12-01): the per-molecule items of chem/graph.mojo,
chem/smiles.mojo, chem/morgan.mojo, chem/paths.mojo and chem/descriptors.mojo, the same statements the device
threads run (chem/chem_dev.mojo), split across the host's cores CHEM_HOST_GRAIN molecules a task
(`core/host_parallel.host_parallelize`). No item of a step reads what another item of the same step writes (each
molecule owns its atoms', bonds', row's and workspace slice's words), so the bits are the ascending loop's.

Serial by nature and stated: the offsets of the SMILES read (a running sum over M molecule counts, before any
molecule's atoms exist), the scan of the block sums (one item over M / CHEM_SCAN_BLOCK words) and the choice of the
first refused molecule (the lowest index, THE TIE RULE of every refusal here).
"""
from core.host_parallel import host_parallelize
from x_neighbors.fp_cells import FP, IP, BP
from chem.graph import GL, UP, GC_OK, graph_check_item, graph_check_text, prepare_item
from chem.scan import LP, CHEM_SCAN_BLOCK, scan_blocks, scan_part_item, scan_top_item, scan_fill_item
from chem.smiles import (
    SM_OK, smiles_body, smiles_status_text, chirality_item, aromatic_fix_item, implicit_h_item, kekulize_item,
    aromaticity_item,
)
from chem.morgan import morgan_words_item, morgan_item
from chem.paths import path_item
from chem.descriptors import DESC_COUNT, descriptor_item

comptime CHEM_HOST_GRAIN = 16
"""Molecules per host task. One molecule's item walks its atoms a few times (a fingerprint up to radius or path
length times its bonds), so 16 of them outweigh a pool hop while 10^4 molecules still spread over 625 tasks. A cost
rule over the molecule count, not a dataset size."""


@always_inline
def _tasks(count: Int) -> Int:
    return (count + CHEM_HOST_GRAIN - 1) // CHEM_HOST_GRAIN if count > 0 else 0


struct MolBatch(Movable):
    """A packed graph (chem/graph.mojo layout) the host owns: the SMILES reader's result."""
    var words: List[Int32]
    var m: Int
    var a: Int
    var b: Int

    def __init__(out self, var words: List[Int32], m: Int, a: Int, b: Int):
        self.words = words^
        self.m = m
        self.a = a
        self.b = b

    def layout(self) -> GL:
        return GL(self.m, self.a, self.b)

    def address(self) -> Int:
        return Int(self.words.unsafe_ptr())


def _first_refusal(stat: IP, m: Int, stride: Int) -> Int:
    """The lowest molecule index whose status word (every `stride` words) is not 0, or -1."""
    for i in range(m):
        if Int(stat[unsafe_offset=i * stride]) != 0:
            return i
    return -1


def host_check[IMPLICIT_H: Bool = False](g_addr: Int, l: GL, who: String) raises:
    """A caller's graph is admitted molecule by molecule (`graph_check_item`); the lowest refused molecule raises."""
    var pg = IP(unsafe_from_address=g_addr)
    var scratch = List[Int32](length=max(l.a, 1), fill=Int32(0))  # the degree counts (graph_check_item)
    var stat = List[Int32](length=max(l.m, 1), fill=Int32(0))
    var pw = IP(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var ps = IP(unsafe_from_address=Int(stat.unsafe_ptr()))
    var count = l.m
    # graph_check_item reads its own atoms' degree slot at nlo() == 0: the scratch is A words
    var lw = GL(l.m, l.a, l.b)

    def task(k: Int) {imm pg, imm pw, imm ps, imm count, imm lw}:
        var lo = k * CHEM_HOST_GRAIN
        var hi = min(lo + CHEM_HOST_GRAIN, count)
        for m in range(lo, hi):  # the task's molecules in ascending order
            graph_check_item[IMPLICIT_H](m, pg, pw, ps, lw)

    host_parallelize(task, _tasks(count), 1024 * count)
    var bad = _first_refusal(ps, count, 1)
    if bad >= 0:
        var code = Int(stat[bad])
        _ = scratch^
        raise Error("ValueError: " + who + ": molecule " + String(bad) + " of the graph is refused: "
                    + graph_check_text(code))
    _ = scratch^
    _ = stat^


def host_prepare(g_addr: Int, w_addr: Int, l: GL):
    """`prepare_item` for every molecule (adjacency and ring flags into the workspace at w_addr)."""
    var pg = IP(unsafe_from_address=g_addr)
    var pw = IP(unsafe_from_address=w_addr)
    var count = l.m

    def task(k: Int) {imm pg, imm pw, imm count, imm l}:
        var lo = k * CHEM_HOST_GRAIN
        var hi = min(lo + CHEM_HOST_GRAIN, count)
        for m in range(lo, hi):  # the task's molecules in ascending order
            prepare_item(m, pg, pw, l)

    host_parallelize(task, _tasks(count), 4096 * count)


def host_read_smiles(text_addr: Int, offs_addr: Int, m: Int, who: String) raises -> MolBatch:
    """Read m SMILES strings: string i is bytes [offs[i], offs[i + 1]) of the text at text_addr (module docstring
    of chem/smiles.mojo). Refuses the lowest-index string that does not read, with its byte position."""
    var text = BP(unsafe_from_address=text_addr)
    var offs = LP(unsafe_from_address=offs_addr)
    var stat = List[Int32](length=max(4 * m, 4), fill=Int32(0))
    var ps = IP(unsafe_from_address=Int(stat.unsafe_ptr()))
    var none = List[Int32](length=1, fill=Int32(0))
    var pnone = IP(unsafe_from_address=Int(none.unsafe_ptr()))
    var l0 = GL(m, 0, 0)

    def count_task(k: Int) {imm text, imm offs, imm ps, imm pnone, imm m, imm l0}:
        var lo = k * CHEM_HOST_GRAIN
        var hi = min(lo + CHEM_HOST_GRAIN, m)
        for i in range(lo, hi):  # the task's molecules in ascending order
            _ = smiles_body(i, text, offs, False, pnone, l0, pnone, ps)

    host_parallelize(count_task, _tasks(m), 4096 * m)
    var bad = _first_refusal(ps, m, 4)
    if bad >= 0:
        raise Error("ValueError: " + who + ": SMILES " + String(bad) + " does not read at character "
                    + String(Int(stat[4 * bad + 1])) + ": " + smiles_status_text(Int(stat[4 * bad])))
    # the offsets: a running sum over the molecules (serial by nature, O(M))
    var na = 0
    var nb = 0
    for i in range(m):
        na += Int(stat[4 * i + 2])
        nb += Int(stat[4 * i + 3])
    if na > 2147483647 or nb > 2147483647:
        raise Error("ValueError: " + who + ": more than 2^31 - 1 atoms or bonds in one call")
    var l = GL(m, na, nb)
    var words = List[Int32](length=l.graph_words(), fill=Int32(0))
    var pg = IP(unsafe_from_address=Int(words.unsafe_ptr()))
    var ra = 0
    var rb = 0
    for i in range(m):
        pg[unsafe_offset=l.atom_ptr() + i] = Int32(ra)
        pg[unsafe_offset=l.bond_ptr() + i] = Int32(rb)
        ra += Int(stat[4 * i + 2])
        rb += Int(stat[4 * i + 3])
    pg[unsafe_offset=l.atom_ptr() + m] = Int32(ra)
    pg[unsafe_offset=l.bond_ptr() + m] = Int32(rb)
    # the fill pass's per-atom bond lists (chem/smiles.mojo _add_bond: the duplicate-bond test walks the two atoms'
    # bonds; was every earlier bond of the molecule), one allocation per call; each molecule writes only its own
    # atoms' and bonds' words
    var links = List[Int32](length=max(na + 2 * nb, 1), fill=Int32(-1))
    var pk = IP(unsafe_from_address=Int(links.unsafe_ptr()))

    def fill_task(k: Int) {imm text, imm offs, imm ps, imm pg, imm pk, imm m, imm l}:
        var lo = k * CHEM_HOST_GRAIN
        var hi = min(lo + CHEM_HOST_GRAIN, m)
        for i in range(lo, hi):  # the task's molecules in ascending order
            _ = smiles_body(i, text, offs, True, pg, l, pk, ps)

    host_parallelize(fill_task, _tasks(m), 4096 * m)
    _ = links^  # read only through pk: kept alive to here (AGENTS part 6), freed before the finishing passes
    bad = _first_refusal(ps, m, 4)
    if bad >= 0:
        raise Error("ValueError: " + who + ": SMILES " + String(bad) + " does not read at character "
                    + String(Int(stat[4 * bad + 1])) + ": " + smiles_status_text(Int(stat[4 * bad])))
    # the reader's own graph: num_hs is -1 on the organic subset until implicit_h_item below (the strict check
    # refused every molecule with an organic-subset atom: chem_check "num_hs or isotope is negative")
    host_check[True](Int(words.unsafe_ptr()), l, who)
    var work = List[Int32](length=l.work_words(), fill=Int32(0))
    var pw = IP(unsafe_from_address=Int(work.unsafe_ptr()))

    def finish_task(k: Int) {imm pg, imm pw, imm ps, imm m, imm l}:
        var lo = k * CHEM_HOST_GRAIN
        var hi = min(lo + CHEM_HOST_GRAIN, m)
        for i in range(lo, hi):  # the task's molecules in ascending order
            prepare_item(i, pg, pw, l)
            chirality_item(i, pg, pw, l)
            aromatic_fix_item(i, pg, pw, l)
            implicit_h_item(i, pg, pw, l)
            kekulize_item(i, pg, pw, l, ps)
            aromaticity_item(i, pg, pw, l)

    host_parallelize(finish_task, _tasks(m), 16384 * m)
    bad = _first_refusal(ps, m, 4)
    if bad >= 0:
        raise Error("ValueError: " + who + ": SMILES " + String(bad) + " does not read: "
                    + smiles_status_text(Int(stat[4 * bad])))
    _ = work^
    _ = stat^
    _ = none^
    return MolBatch(words^, m, na, nb)


def _host_scan(cnt: LP, off: LP, count: Int) -> Int:
    """The exclusive scan of count Int64 words (chem/scan.mojo items) into off; returns the total."""
    var nb = scan_blocks(count)
    var part = List[Int64](length=max(nb, 1), fill=Int64(0))
    var total = List[Int64](length=1, fill=Int64(0))
    var pp = LP(unsafe_from_address=Int(part.unsafe_ptr()))
    var pt = LP(unsafe_from_address=Int(total.unsafe_ptr()))

    def part_task(b: Int) {imm cnt, imm pp, imm count}:
        scan_part_item(b, cnt, pp, count)

    host_parallelize(part_task, nb, 2 * count)
    scan_top_item(0, pp, pt, nb)

    def fill_task(b: Int) {imm cnt, imm pp, imm off, imm count}:
        scan_fill_item(b, cnt, pp, off, count)

    host_parallelize(fill_task, nb, 2 * count)
    var t = Int(total[0])
    _ = part^
    _ = total^
    return t


def host_morgan[CHIRAL: Bool = False](
    g_addr: Int, l: GL, radius: Int, fp_size: Int, count: Int, redundant: Int, out_addr: Int,
):
    """Morgan fingerprints of every molecule into the output at out_addr (packed bytes, or UInt32 counts); `CHIRAL`:
    include_chirality."""
    var pg = IP(unsafe_from_address=g_addr)
    var work = List[Int32](length=l.work_words(), fill=Int32(0))
    var pw = IP(unsafe_from_address=Int(work.unsafe_ptr()))
    host_prepare(g_addr, Int(work.unsafe_ptr()), l)
    var n = l.m
    var cnt = List[Int64](length=max(n, 1), fill=Int64(0))
    var off = List[Int64](length=max(n, 1), fill=Int64(0))
    var pc = LP(unsafe_from_address=Int(cnt.unsafe_ptr()))
    var po = LP(unsafe_from_address=Int(off.unsafe_ptr()))

    def words_task(k: Int) {imm pg, imm pc, imm n, imm l, imm radius}:
        var lo = k * CHEM_HOST_GRAIN
        var hi = min(lo + CHEM_HOST_GRAIN, n)
        for m in range(lo, hi):  # the task's molecules in ascending order
            morgan_words_item(m, pg, l, radius, pc)

    host_parallelize(words_task, _tasks(n), 4096 * n)
    var total = _host_scan(pc, po, n)
    var ws = List[UInt32](length=max(total, 1), fill=UInt32(0))
    var inv = List[UInt32](length=max(2 * l.a, 1), fill=UInt32(0))
    var pws = UP(unsafe_from_address=Int(ws.unsafe_ptr()))
    var pinv = UP(unsafe_from_address=Int(inv.unsafe_ptr()))
    var bits = BP(unsafe_from_address=out_addr)
    var counts = UP(unsafe_from_address=out_addr)

    def fp_task(k: Int) {imm pg, imm pw, imm pws, imm pinv, imm po, imm bits, imm counts, imm n, imm l, imm radius,
                         imm fp_size, imm count, imm redundant}:
        var lo = k * CHEM_HOST_GRAIN
        var hi = min(lo + CHEM_HOST_GRAIN, n)
        for m in range(lo, hi):  # the task's molecules in ascending order
            morgan_item[CHIRAL](m, pg, pw, l, radius, fp_size, count, redundant,
                                pinv, pws, po, bits, counts)

    host_parallelize(fp_task, _tasks(n), 32768 * n)
    _ = work^
    _ = cnt^
    _ = off^
    _ = ws^
    _ = inv^


def host_paths(g_addr: Int, l: GL, min_path: Int, max_path: Int, fp_size: Int, count: Int, out_addr: Int):
    """Path fingerprints of every molecule into the output at out_addr."""
    var pg = IP(unsafe_from_address=g_addr)
    var work = List[Int32](length=l.work_words(), fill=Int32(0))
    var pw = IP(unsafe_from_address=Int(work.unsafe_ptr()))
    host_prepare(g_addr, Int(work.unsafe_ptr()), l)
    var n = l.m
    var bits = BP(unsafe_from_address=out_addr)
    var counts = UP(unsafe_from_address=out_addr)

    def task(k: Int) {imm pg, imm pw, imm bits, imm counts, imm n, imm l, imm min_path, imm max_path, imm fp_size,
                      imm count}:
        var lo = k * CHEM_HOST_GRAIN
        var hi = min(lo + CHEM_HOST_GRAIN, n)
        for m in range(lo, hi):  # the task's molecules in ascending order
            path_item(m, pg, pw, l, min_path, max_path, fp_size, count, bits, counts)

    host_parallelize(task, _tasks(n), 65536 * n)
    _ = work^


def host_descriptors(g_addr: Int, l: GL, out_addr: Int):
    """The DESC_COUNT descriptors of every molecule into the float32 (M, DESC_COUNT) output at out_addr."""
    var pg = IP(unsafe_from_address=g_addr)
    var work = List[Int32](length=l.work_words(), fill=Int32(0))
    var pw = IP(unsafe_from_address=Int(work.unsafe_ptr()))
    host_prepare(g_addr, Int(work.unsafe_ptr()), l)
    var n = l.m
    var res = FP(unsafe_from_address=out_addr)

    def task(k: Int) {imm pg, imm pw, imm res, imm n, imm l}:
        var lo = k * CHEM_HOST_GRAIN
        var hi = min(lo + CHEM_HOST_GRAIN, n)
        for m in range(lo, hi):  # the task's molecules in ascending order
            descriptor_item(m, pg, pw, l, res)

    host_parallelize(task, _tasks(n), 16384 * n)
    _ = work^
