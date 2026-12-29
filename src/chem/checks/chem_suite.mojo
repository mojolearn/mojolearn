# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The chem family's host-column checks (lane nf-chem, 2026-12-01), every expected value derived by hand in the
check (no external oracle): the SMILES reader's atoms, hydrogens, bonds and refusals; ring bonds; the descriptors of
ethanol, benzene, pyridine, acetic acid, acetamide, butane and cyclohexane (the TPSA values are Ertl's table rows,
the weights the element counts times the table); the Morgan fingerprint's environment count on ethanol with and
without redundant environments, its invariance under atom order, its count / bit agreement; the path count of
propane and benzene; Butina and MaxMin on four hand-made packed rows. `run_checks()` is the suite; the standalone
wrappers are chem/checks/chem_check.mojo (CPU) and chem/checks/chem_device_check.mojo (GPU against the host)."""
from std.testing import assert_equal, assert_true, assert_raises
from chem.graph import GL, BOND_SINGLE, BOND_DOUBLE, BOND_QUADRUPLE, BOND_AROMATIC
from chem.chem_host import MolBatch, host_read_smiles, host_morgan, host_paths, host_descriptors, host_prepare
from chem.descriptors import (
    DESC_COUNT, D_MOLWT, D_HEAVY_MOLWT, D_HEAVY_ATOMS, D_HETERO, D_RINGS, D_DONORS, D_ACCEPTORS, D_NHOH, D_NO,
    D_ROTATABLE, D_TPSA, D_VALENCE_E,
)
from chem.select import host_butina, host_maxmin
from x_neighbors.fp_cells import FP_TANIMOTO


def read(smiles: List[String]) raises -> MolBatch:
    """The host reader over a list of strings (the door's text layout: the strings back to back, Int64 offsets)."""
    var text = List[UInt8]()
    var offs = List[Int64](length=len(smiles) + 1, fill=Int64(0))
    for i in range(len(smiles)):
        for c in smiles[i].as_bytes():
            text.append(UInt8(Int(c)))
        offs[i + 1] = Int64(len(text))
    if len(text) == 0:
        text.append(UInt8(0))
    var batch = host_read_smiles(Int(text.unsafe_ptr()), Int(offs.unsafe_ptr()), len(smiles), "check")
    _ = text^
    _ = offs^
    return batch^


def read_one(s: String) raises -> MolBatch:
    var one: List[String] = [s]
    return read(one)


def _near(got: Float32, want: Float64, tol: Float64) -> Bool:
    var d = Float64(got) - want
    return d <= tol and d >= -tol


def check_read_ethanol() raises:
    var b = read_one("CCO")
    var l = b.layout()
    assert_equal(l.m, 1)
    assert_equal(l.a, 3)
    assert_equal(l.b, 2)
    assert_equal(Int(b.words[l.z() + 0]), 6)
    assert_equal(Int(b.words[l.z() + 2]), 8)
    assert_equal(Int(b.words[l.hs() + 0]), 3)
    assert_equal(Int(b.words[l.hs() + 1]), 2)
    assert_equal(Int(b.words[l.hs() + 2]), 1)
    assert_equal(Int(b.words[l.bt() + 0]), BOND_SINGLE)
    assert_equal(Int(b.words[l.bb() + 1]), 1)
    assert_equal(Int(b.words[l.be() + 1]), 2)


def check_read_aromatic_and_bracket() raises:
    var mols: List[String] = ["c1ccccc1", "[NH4+]", "[13CH4]", "C(=O)O", "c1ccccc1c1ccccc1", "c1cc[nH]c1",
                              "Cl/C=C/Cl", "CC.O title text"]
    var b = read(mols)
    var l = b.layout()
    assert_equal(l.m, 8)
    # benzene: six aromatic CH, six aromatic bonds
    for a in range(6):
        assert_equal(Int(b.words[l.arom() + a]), 1)
        assert_equal(Int(b.words[l.hs() + a]), 1)
    for e in range(6):
        assert_equal(Int(b.words[l.bt() + e]), BOND_AROMATIC)
    # [NH4+]
    var a1 = Int(b.words[l.atom_ptr() + 1])
    assert_equal(Int(b.words[l.chg() + a1]), 1)
    assert_equal(Int(b.words[l.hs() + a1]), 4)
    # [13CH4]
    var a2 = Int(b.words[l.atom_ptr() + 2])
    assert_equal(Int(b.words[l.iso() + a2]), 13)
    assert_equal(Int(b.words[l.hs() + a2]), 4)
    # formic acid: C(H)(=O)O(H)
    var a3 = Int(b.words[l.atom_ptr() + 3])
    assert_equal(Int(b.words[l.hs() + a3]), 1)
    assert_equal(Int(b.words[l.hs() + a3 + 1]), 0)
    assert_equal(Int(b.words[l.hs() + a3 + 2]), 1)
    var e3 = Int(b.words[l.bond_ptr() + 3])
    assert_equal(Int(b.words[l.bt() + e3]), BOND_DOUBLE)
    # biphenyl written without a bond symbol: the ring junction is single, the twelve ring bonds aromatic
    var e4 = Int(b.words[l.bond_ptr() + 4])
    var e4end = Int(b.words[l.bond_ptr() + 5])
    var singles = 0
    var aromatic = 0
    for e in range(e4, e4end):
        if Int(b.words[l.bt() + e]) == BOND_SINGLE:
            singles += 1
        if Int(b.words[l.bt() + e]) == BOND_AROMATIC:
            aromatic += 1
    assert_equal(singles, 1)
    assert_equal(aromatic, 12)
    # pyrrole: [nH] keeps its one H, each c one H
    var a5 = Int(b.words[l.atom_ptr() + 5])
    assert_equal(Int(b.words[l.hs() + a5 + 3]), 1)
    assert_equal(Int(b.words[l.hs() + a5]), 1)
    # directional bonds read as single
    var e6 = Int(b.words[l.bond_ptr() + 6])
    assert_equal(Int(b.words[l.bt() + e6]), BOND_SINGLE)
    assert_equal(Int(b.words[l.bt() + e6 + 1]), BOND_DOUBLE)
    # 'CC.O title text': three atoms, one bond, the title ignored
    assert_equal(Int(b.words[l.atom_ptr() + 8]) - Int(b.words[l.atom_ptr() + 7]), 3)
    assert_equal(Int(b.words[l.bond_ptr() + 8]) - Int(b.words[l.bond_ptr() + 7]), 1)


def check_read_refusals() raises:
    with assert_raises(contains="never closed"):
        _ = read_one("C1CC")
    with assert_raises(contains="branch is opened"):
        _ = read_one("C(C")
    with assert_raises(contains="tetrahedral"):
        _ = read_one("C[Pt@SP1](F)(Cl)Br")
    with assert_raises(contains="not an element's symbol"):
        _ = read_one("[Xx]")
    with assert_raises(contains="not an element's symbol"):
        _ = read_one("CNa")
    with assert_raises(contains="not followed by an atom"):
        _ = read_one("C=")
    with assert_raises(contains="closes no branch"):
        _ = read_one("CC)")
    with assert_raises(contains="itself"):
        _ = read_one("C11")
    with assert_raises(contains="same pair"):
        _ = read_one("C12CC12")
    with assert_raises(contains="SMILES 1 "):
        var two: List[String] = ["CC", "C&C"]
        _ = read(two)


def check_read_elements_and_wildcard() raises:
    # every kind of symbol: one letter (K, W), two letters whose first is an element too (Sc, Co, Os), the last (Og)
    var mols: List[String] = ["[K+]", "[W]", "[Sc]", "[Co]", "[Os]", "[Og]", "[as]1ccccc1", "[Mo]$[Mo]", "C*", "c1*cccc1",
                              "[3*H]"]
    var b = read(mols)
    var l = b.layout()
    var want: List[Int] = [19, 74, 21, 27, 76, 118, 33, 42, 6, 6, 0]
    for m in range(len(want)):
        assert_equal(Int(b.words[l.z() + Int(b.words[l.atom_ptr() + m])]), want[m])
    assert_equal(Int(b.words[l.bt() + Int(b.words[l.bond_ptr() + 7])]), BOND_QUADRUPLE)
    # C*: a methyl on a wildcard, which holds no hydrogen
    var a8 = Int(b.words[l.atom_ptr() + 8])
    assert_equal(Int(b.words[l.hs() + a8]), 3)
    assert_equal(Int(b.words[l.z() + a8 + 1]), 0)
    assert_equal(Int(b.words[l.hs() + a8 + 1]), 0)
    # c1*cccc1: pyridine with its n unknown, six aromatic bonds
    for e in range(Int(b.words[l.bond_ptr() + 9]), Int(b.words[l.bond_ptr() + 10])):
        assert_equal(Int(b.words[l.bt() + e]), BOND_AROMATIC)
    # [3*H]: a label and a stated hydrogen
    var a10 = Int(b.words[l.atom_ptr() + 10])
    assert_equal(Int(b.words[l.iso() + a10]), 3)
    assert_equal(Int(b.words[l.hs() + a10]), 1)
    # table salt: 22.990 + 35.453, 1 + 7 valence electrons, the charges cancelling
    var salt: List[String] = ["[Na+].[Cl-]", "C*"]
    var d = descriptors_of(salt)
    assert_true(_near(d[D_MOLWT], 58.443, 1e-4))
    assert_equal(Int(d[D_VALENCE_E]), 8)
    assert_equal(Int(d[DESC_COUNT + D_HEAVY_ATOMS]), 1)
    assert_equal(Int(d[DESC_COUNT + D_HETERO]), 1)


def _hands(mols: List[String], at: Int) raises -> List[Int]:
    """The chirality word of each molecule's first marked atom (0 when none)."""
    var b = read(mols)
    var l = b.layout()
    var res = List[Int]()
    for m in range(l.m):
        var word = 0
        for a in range(Int(b.words[l.atom_ptr() + m]), Int(b.words[l.atom_ptr() + m + 1])):
            if word == 0:
                word = Int(b.words[l.chi() + a])
        res.append(word)
    assert_equal(len(res), at)
    return res^


def check_chirality() raises:
    # as written: '@' anticlockwise, '@@' clockwise; @TH1 / @TH2 the same; a mark with no four directions is dropped
    var mols: List[String] = ["N[C@](Br)(O)C", "N[C@@](Br)(O)C", "N[C@TH2](Br)(O)C", "N[C@H](O)C", "[C@H](N)(O)C",
                              "C[C@H2]N", "[C@](N)(O)(F)C"]
    var h = _hands(mols, 7)
    var want: List[Int] = [1, 2, 2, 1, 2, 0, 1]
    for m in range(len(want)):
        assert_equal(h[m], want[m])
    # one molecule, written several ways (the OpenSMILES specification's own list, and its ring example), and its
    # mirror image
    var same: List[String] = ["N[C@](Br)(O)C", "Br[C@](O)(N)C", "O[C@](Br)(C)N", "Br[C@](C)(O)N", "C[C@](Br)(N)O",
                              "C[C@@](Br)(O)N", "[C@@](C)(Br)(O)N", "FC1C[C@](Br)(Cl)CCC1", "[C@]1(Br)(Cl)CCCC(F)C1",
                              "N[C@@](Br)(O)C", "FC1C[C@@](Br)(Cl)CCC1", "N[C@H](O)C", "N[C@]([H])(O)C"]
    var b = read(same)
    var l = b.layout()
    var fp = 256
    var res = List[UInt32](length=l.m * fp, fill=UInt32(0))
    host_morgan[True](b.address(), l, 2, fp, 1, 0, Int(res.unsafe_ptr()))
    var plain = List[UInt32](length=l.m * fp, fill=UInt32(0))
    host_morgan(b.address(), l, 2, fp, 1, 0, Int(plain.unsafe_ptr()))
    _ = b^  # the batch outlives the calls that read it through b.address()
    var mirror = False
    var ring_mirror = False
    for f in range(fp):
        for m in range(1, 7):
            assert_equal(Int(res[m * fp + f]), Int(res[f]))
        assert_equal(Int(res[8 * fp + f]), Int(res[7 * fp + f]))
        assert_equal(Int(res[12 * fp + f]), Int(res[11 * fp + f]))
        assert_equal(Int(plain[9 * fp + f]), Int(plain[f]))  # without the mark a mirror image is the same molecule
        mirror = mirror or res[9 * fp + f] != res[f]
        ring_mirror = ring_mirror or res[10 * fp + f] != res[7 * fp + f]
    assert_true(mirror)
    assert_true(ring_mirror)


def check_rings() raises:
    var b = read_one("C1CC1C")
    var l = b.layout()
    var work = List[Int32](length=l.work_words(), fill=Int32(0))
    host_prepare(b.address(), Int(work.unsafe_ptr()), l)
    _ = b^  # the batch outlives the call that reads it through b.address()
    var ring = 0
    for e in range(l.b):
        ring += Int(work[l.rbond() + e])
    assert_equal(ring, 3)
    assert_equal(Int(work[l.ratom() + 3]), 0)


def descriptors_of(mols: List[String]) raises -> List[Float32]:
    var b = read(mols)
    var l = b.layout()
    var res = List[Float32](length=l.m * DESC_COUNT, fill=Float32(0))
    host_descriptors(b.address(), l, Int(res.unsafe_ptr()))
    _ = b^
    return res^


def check_descriptors() raises:
    var mols: List[String] = ["CCO", "c1ccccc1", "c1ccncc1", "CC(=O)O", "CC(N)=O", "CCCC", "C1CCCCC1"]
    var d = descriptors_of(mols)
    # ethanol: 2 C 6 H 1 O
    assert_true(_near(d[D_MOLWT], 46.069, 1e-3))
    assert_true(_near(d[D_HEAVY_MOLWT], 40.021, 1e-3))
    assert_equal(Int(d[D_HEAVY_ATOMS]), 3)
    assert_equal(Int(d[D_HETERO]), 1)
    assert_equal(Int(d[D_RINGS]), 0)
    assert_equal(Int(d[D_DONORS]), 1)
    assert_equal(Int(d[D_ACCEPTORS]), 1)
    assert_equal(Int(d[D_NHOH]), 1)
    assert_equal(Int(d[D_NO]), 1)
    assert_equal(Int(d[D_ROTATABLE]), 0)
    assert_true(_near(d[D_TPSA], 20.23, 1e-4))
    assert_equal(Int(d[D_VALENCE_E]), 20)
    # benzene
    var o = DESC_COUNT
    assert_true(_near(d[o + D_MOLWT], 78.114, 1e-3))
    assert_equal(Int(d[o + D_RINGS]), 1)
    assert_equal(Int(d[o + D_ACCEPTORS]), 0)
    assert_true(_near(d[o + D_TPSA], 0.0, 0.0))
    assert_equal(Int(d[o + D_VALENCE_E]), 30)
    # pyridine: the aromatic n is an acceptor, 12.89
    o = 2 * DESC_COUNT
    assert_equal(Int(d[o + D_ACCEPTORS]), 1)
    assert_equal(Int(d[o + D_DONORS]), 0)
    assert_true(_near(d[o + D_TPSA], 12.89, 1e-4))
    # acetic acid: OH donor; =O acceptor, the OH beside C=O is not; 17.07 + 20.23
    o = 3 * DESC_COUNT
    assert_equal(Int(d[o + D_DONORS]), 1)
    assert_equal(Int(d[o + D_ACCEPTORS]), 1)
    assert_true(_near(d[o + D_TPSA], 37.30, 1e-4))
    # acetamide: NH2 donor; the amide N is no acceptor; 26.02 + 17.07
    o = 4 * DESC_COUNT
    assert_equal(Int(d[o + D_DONORS]), 1)
    assert_equal(Int(d[o + D_ACCEPTORS]), 1)
    assert_equal(Int(d[o + D_NHOH]), 2)
    assert_true(_near(d[o + D_TPSA], 43.09, 1e-4))
    # butane: one rotatable bond (the middle one)
    o = 5 * DESC_COUNT
    assert_equal(Int(d[o + D_ROTATABLE]), 1)
    # cyclohexane: ring bonds never rotate
    o = 6 * DESC_COUNT
    assert_equal(Int(d[o + D_ROTATABLE]), 0)
    assert_equal(Int(d[o + D_RINGS]), 1)


def morgan_counts(mols: List[String], radius: Int, fp_size: Int, redundant: Int) raises -> List[UInt32]:
    var b = read(mols)
    var l = b.layout()
    var res = List[UInt32](length=l.m * fp_size, fill=UInt32(0))
    host_morgan(b.address(), l, radius, fp_size, 1, redundant, Int(res.unsafe_ptr()))
    _ = b^
    return res^


def check_morgan() raises:
    var eth: List[String] = ["CCO", "OCC"]
    var c = morgan_counts(eth, 2, 1024, 0)
    var s0 = 0
    var s1 = 0
    for f in range(1024):
        s0 += Int(c[f])
        s1 += Int(c[1024 + f])
        assert_equal(Int(c[f]), Int(c[1024 + f]))  # atom order moves no identifier
    # radius 0: 3 atoms; radius 1: 3 distinct bond sets; radius 2: every set repeats {both bonds}
    assert_equal(s0, 6)
    var r = morgan_counts(eth, 2, 1024, 1)
    var sr = 0
    for f in range(1024):
        sr += Int(r[f])
    assert_equal(sr, 9)
    # the bit vector sets exactly the columns the count vector fills
    var one: List[String] = ["CC(=O)Oc1ccccc1C(=O)O"]
    var cnt = morgan_counts(one, 2, 256, 0)
    var b = read(one)
    var l = b.layout()
    var bits = List[UInt8](length=32, fill=UInt8(0))
    host_morgan(b.address(), l, 2, 256, 0, 0, Int(bits.unsafe_ptr()))
    _ = b^  # the batch outlives the call that reads it through b.address()
    for f in range(256):
        var bit = (Int(bits[f // 8]) >> (7 - f % 8)) & 1
        assert_equal(bit, 1 if Int(cnt[f]) > 0 else 0)


def check_paths() raises:
    var mols: List[String] = ["CCC", "c1ccccc1", "CCO", "OCC"]
    var b = read(mols)
    var l = b.layout()
    var fp = 512
    var res = List[UInt32](length=l.m * fp, fill=UInt32(0))
    host_paths(b.address(), l, 1, 7, fp, 1, Int(res.unsafe_ptr()))
    _ = b^  # the batch outlives the call that reads it through b.address()
    var sums = List[Int](length=4, fill=0)
    for m in range(4):
        for f in range(fp):
            sums[m] += Int(res[m * fp + f])
    assert_equal(sums[0], 3)   # propane: two 1-bond paths, one 2-bond path
    assert_equal(sums[1], 30)  # benzene: six simple paths of each length 1 .. 5
    for f in range(fp):
        assert_equal(Int(res[2 * fp + f]), Int(res[3 * fp + f]))  # a path reads the same from either end


def check_butina_maxmin() raises:
    # A = 11110000, B = 11100000, C = 00001111, D = 00000111: d(A,B) = d(C,D) = 0.25, every other pair 1
    var rows: List[UInt8] = [0xF0, 0xE0, 0x0F, 0x07]
    var r = host_butina(Int(rows.unsafe_ptr()), 4, 1, FP_TANIMOTO, Float32(0.3))
    # visiting order: every count is 1, so the higher index first: D opens (D, C), then B opens (B, A)
    assert_equal(len(r.starts), 3)
    assert_equal(Int(r.members[0]), 3)
    assert_equal(Int(r.members[1]), 2)
    assert_equal(Int(r.members[2]), 1)
    assert_equal(Int(r.members[3]), 0)
    var first: List[Int] = [0]
    var p = host_maxmin(Int(rows.unsafe_ptr()), 4, 1, FP_TANIMOTO, 3, first, UInt64(0))
    # after A: C and D tie at 1 -> C (lower index); then B and D tie at 0.25 -> B
    assert_equal(len(p), 3)
    assert_equal(Int(p[0]), 0)
    assert_equal(Int(p[1]), 2)
    assert_equal(Int(p[2]), 1)
    # a seeded first pick is a pure function of (seed, n)
    var none = List[Int]()
    var q1 = host_maxmin(Int(rows.unsafe_ptr()), 4, 1, FP_TANIMOTO, 2, none, UInt64(7))
    var q2 = host_maxmin(Int(rows.unsafe_ptr()), 4, 1, FP_TANIMOTO, 2, none, UInt64(7))
    assert_equal(Int(q1[0]), Int(q2[0]))
    assert_equal(Int(q1[1]), Int(q2[1]))
    _ = rows^


def run_checks() raises:
    check_read_ethanol()
    check_read_aromatic_and_bracket()
    check_read_refusals()
    check_read_elements_and_wildcard()
    check_chirality()
    check_rings()
    check_descriptors()
    check_morgan()
    check_paths()
    check_butina_maxmin()
    print("chem_suite PASS")
