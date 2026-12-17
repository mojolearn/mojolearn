# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.chem mojolearn.chem.read_smiles mojolearn.chem.molecular_descriptors
# oracle-invariant: mojolearn.chem.morgan_fingerprint mojolearn.chem.path_fingerprint
# oracle-invariant: mojolearn.chem.butina_clustering mojolearn.chem.maxmin_pick mojolearn.chem.DESCRIPTOR_NAMES
"""The chem family against documented formulas, and its invariants (lane oracle-G4c, 2026-12-04).

1. checks/oracle_fixtures/chem/molecular_descriptors.oracle (tools/oracle/gen_chem.py; no RDKit in the oracle
   environment, so the reference is each molecule's documented formula in float64): the SMILES reader's element
   counts (implicit hydrogens from the normal valences, bracket hydrogens, explicit H atoms), MolWt and
   HeavyAtomMolWt (isotope labels weigh their isotope's mass), HeavyAtomCount, NumHeteroatoms, RingCount and
   NumValenceElectrons through `host_read_smiles` + `host_descriptors`, the RUN the door hands the admitted words
   to; three refusals.
2. Invariants that need no reference:
   - read_smiles / molecular_descriptors: a molecule written in another atom order, or Kekulé for aromatic, gives
     the same element counts and the same descriptor row (the integer columns exactly, the two weights exactly,
     TPSA to 1e-5: its atom-order sum moves the last bit).
   - morgan_fingerprint / path_fingerprint: atom-order invariance of the count vectors; folding (an identifier
     lands in column id mod fp_size, so the 1024-column counts are the 2048-column counts folded in halves); the
     closed-form path counts of hexane (15 = 5 + 4 + 3 + 2 + 1) and cyclopentane (20 = 5 paths of each length 1..4).
   - butina_clustering: a brute float64 Taylor-Butina from the docstring's rule (static neighbour counts, most
     first, higher index first on ties; a free point opens a cluster with its free neighbours) over 48 seeded
     16-bit rows at threshold 0.55 (no Tanimoto distance of 16-bit rows lies within 1/320 of it): the same
     centroids in the same order, the same member sets.
   - maxmin_pick: a brute float64 MaxMin (largest smallest distance, lowest index on ties) from two first picks:
     the same picks in the same order; with a seed, the first pick is the seeded draw and the rest follow it.
   - DESCRIPTOR_NAMES: the column names the native table carries, in order.

    pixi run mojo run -I . checks/native_tests/oracle_chem.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from chem.graph import GL, elem_slot, ELEM_SLOTS, BOND_AROMATIC, BOND_SINGLE, prepare_item
from chem.smiles import _relevant_cycles
from x_neighbors.fp_cells import IP
from chem.chem_host import MolBatch, host_read_smiles, host_morgan, host_paths, host_descriptors
from chem.descriptors import DESC_COUNT, D_MOLWT, D_HEAVY_MOLWT, D_HEAVY_ATOMS, D_HETERO, D_RINGS, D_VALENCE_E, D_TPSA
from chem.descriptors import desc_name
from chem.select import host_butina, host_maxmin, maxmin_first_pick
from x_neighbors.fp_cells import FP_TANIMOTO

comptime CHEM_ORACLE_FILES = 1


# ---- the reader over raw bytes ------------------------------------------

def _read_bytes(texts: List[List[UInt8]]) raises -> MolBatch:
    """host_read_smiles over the strings back to back with Int64 offsets (the door's text layout)."""
    var text = List[UInt8]()
    var offs = List[Int64](length=len(texts) + 1, fill=Int64(0))
    for i in range(len(texts)):  # driver-loop: over the molecules
        for k in range(len(texts[i])):  # driver-loop: over the string's bytes
            text.append(texts[i][k])
        offs[i + 1] = Int64(len(text))
    if len(text) == 0:
        text.append(UInt8(0))
    var batch = host_read_smiles(Int(text.unsafe_ptr()), Int(offs.unsafe_ptr()), len(texts), "oracle")
    _ = text^
    _ = offs^
    return batch^


def _bytes(s: String) -> List[UInt8]:
    var out = List[UInt8]()
    for c in s.as_bytes():
        out.append(UInt8(Int(c)))
    return out^


def _read(smiles: List[String]) raises -> MolBatch:
    var texts = List[List[UInt8]]()
    for i in range(len(smiles)):  # driver-loop: over the molecules
        texts.append(_bytes(smiles[i]))
    return _read_bytes(texts)


def _element_counts(b: MolBatch, m: Int) -> List[Int]:
    """Molecule m's atoms per element slot, hydrogens (held and as atoms) in slot 0."""
    var l = b.layout()
    var counts = List[Int](length=ELEM_SLOTS, fill=0)
    for a in range(Int(b.words[l.atom_ptr() + m]), Int(b.words[l.atom_ptr() + m + 1])):  # driver-loop: over atoms
        counts[elem_slot(Int(b.words[l.z() + a]))] += 1
        counts[0] += Int(b.words[l.hs() + a])
    return counts^


def _descriptors(b: MolBatch) raises -> List[Float32]:
    var l = b.layout()
    var res = List[Float32](length=l.m * DESC_COUNT, fill=Float32(0))
    host_descriptors(b.address(), l, Int(res.unsafe_ptr()))
    _ = b.words[0]  # the batch outlives the call that reads it through b.address()
    return res^


# ---- 1. the fixture -----------------------------------------------------

def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op != "DESCRIPTORS":
        raise Error("unknown chem operation " + c.op)
    var one = List[UInt8]()
    for k in range(c.ins[0].count):  # driver-loop: over the SMILES bytes
        one.append(UInt8(Int(c.ins[0].words[k])))
    var texts = List[List[UInt8]]()
    texts.append(one^)
    var b = _read_bytes(texts)
    var counts = _element_counts(b, 0)
    var d = _descriptors(b)
    var out = List[List[Float64]]()
    var cv = List[Float64]()
    for s in range(ELEM_SLOTS):  # small-loop(the element slots)
        cv.append(Float64(counts[s]))
    out.append(cv^)
    var wv: List[Float64] = [Float64(d[D_MOLWT]), Float64(d[D_HEAVY_MOLWT])]
    out.append(wv^)
    var iv: List[Float64] = [Float64(d[D_HEAVY_ATOMS]), Float64(d[D_HETERO]), Float64(d[D_RINGS]),
                             Float64(d[D_VALENCE_E])]
    out.append(iv^)
    return out^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) != len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _chem_file(unit: Int) raises:
    var paths = oracle_index("chem")
    var fx = oracle_read(paths[unit], "chem")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over the molecules (each one read)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_chem_oracle() raises:
    var n = len(oracle_index("chem"))
    require(n == CHEM_ORACLE_FILES, "src/checks/oracle_fixtures/chem/INDEX lists " + String(n) + " files, expected "
            + String(CHEM_ORACLE_FILES))
    check_cases("chem oracle", n, _chem_file)


# ---- 2. invariants ------------------------------------------------------

def _same_molecule_pairs() -> List[String]:
    """Pairs (2k, 2k + 1) of one molecule written two ways."""
    var p: List[String] = [
        "CCO", "OCC",
        "CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1OC(C)=O",
        "c1ccccc1", "C1=CC=CC=C1",
        "c1ccncc1", "C1=CC=NC=C1",
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "OC(=O)C(C)c1ccc(CC(C)C)cc1",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "O=c1n(C)c(=O)c2c(ncn2C)n1C",
        "ClC(Cl)Cl", "C(Cl)(Cl)Cl",
        # the Kekulé spellings RDKit's sanitisation reads aromatic (its canonical SMILES first): pyrrole and
        # thiophene (a two-electron N-H and S), caffeine (exocyclic C=O gives none), 2-pyridone, naphthalene, and
        # azulene (neither ring alone has 4n + 2 electrons, the fused pair has 10)
        "c1cc[nH]c1", "C1=CNC=C1",
        "c1ccsc1", "S1C=CC=C1",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
        "O=c1cccc[nH]1", "O=C1C=CC=CN1",
        "c1ccc2ccccc2c1", "C1=CC=C2C=CC=CC2=C1",
        "c1ccc2cccc2cc1", "C1=CC=C2C=CC=C2C=C1",
    ]
    return p^


def _same_aromaticity() -> List[Int]:
    """The pairs of `_same_molecule_pairs` compared on every column and fingerprint: all of them. The reader
    perceives aromaticity as RDKit's sanitisation does (chem/smiles.mojo `aromaticity_item`), so a Kekulé spelling
    (pairs 2, 3 and 7 to 12) is the aromatic molecule (oracle-3, 2026-12-05; before, pairs 2 and 3 were left out
    because the reader kept Kekulé rings Kekulé, and pyridine's TPSA failed: 12.36, the [N](-*)=* fragment, against
    12.89)."""
    # Pair 12, azulene, too (lane audit-num, 2026-12-05; audit-o3 had left it out): RDKit marks only the bonds in
    # exactly one ring of an aromatic subset, so Kekule azulene keeps its fusion bond single (the RDKit Book: "the
    # fusing bonds here are not considered to be aromatic"), and RDKit reads c1ccc2cccc2cc1 the same way by
    # kekulising it first; the reader now kekulises an aromatic spelling (chem/smiles.mojo `kekulize_item`), and the
    # fusion bond is single in both of azulene's Kekule structures, so the two spellings give one record.
    var k: List[Int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    return k^


def test_chem_atom_order_and_kekule() raises:
    var p = _same_molecule_pairs()
    var b = _read(p)
    var d = _descriptors(b)
    for k in range(len(p) // 2):  # driver-loop: over the pairs
        var i = 2 * k
        var ci = _element_counts(b, i)
        var cj = _element_counts(b, i + 1)
        for s in range(ELEM_SLOTS):  # small-loop(the element slots)
            require(ci[s] == cj[s], p[i] + " / " + p[i + 1] + ": element slot " + String(s) + " differs")
        for col in range(DESC_COUNT):  # small-loop(the descriptor columns)
            var a = d[i * DESC_COUNT + col]
            var z = d[(i + 1) * DESC_COUNT + col]
            var formula_level = (col == D_RINGS or col == D_HEAVY_ATOMS or col == D_MOLWT or col == D_HEAVY_MOLWT
                                 or col == D_VALENCE_E or col == D_HETERO)
            if col == D_TPSA:
                require(abs(Float64(a) - Float64(z)) <= 1e-5, p[i] + ": TPSA " + String(a) + " vs " + String(z))
            elif formula_level:
                require(a == z, p[i] + " / " + p[i + 1] + ": " + desc_name(col) + " " + String(a) + " vs "
                        + String(z))
    # every column of every pair (the Kekulé spellings included: the reader perceives aromaticity, as RDKit)
    var same = _same_aromaticity()
    for t in range(len(same)):  # small-loop(the pairs of one aromaticity)
        var i = 2 * same[t]
        for col in range(DESC_COUNT):  # small-loop(the descriptor columns)
            if col == D_TPSA:
                continue
            require(d[i * DESC_COUNT + col] == d[(i + 1) * DESC_COUNT + col],
                    p[i] + " / " + p[i + 1] + ": " + desc_name(col))


def _counts(b: MolBatch, fp: Int, paths: Bool) -> List[UInt32]:
    var l = b.layout()
    var res = List[UInt32](length=l.m * fp, fill=UInt32(0))
    if paths:
        host_paths(b.address(), l, 1, 7, fp, 1, Int(res.unsafe_ptr()))
    else:
        host_morgan(b.address(), l, 2, fp, 1, 0, Int(res.unsafe_ptr()))
    _ = b.words[0]  # the batch outlives the call that reads it through b.address()
    return res^


def test_chem_aromaticity_perception() raises:
    """The reader's perception (chem/smiles.mojo `aromaticity_item`) on rings RDKit's default model leaves
    non-aromatic: cyclopentadiene and cycloheptatriene (a CH2 gives no electron), fulvene (5 electrons: the exocyclic
    C=C carbon gives one), cyclooctatetraene (8 electrons), and on Kekulé benzene: every atom and ring bond
    aromatic, its six hydrogens kept."""
    var p: List[String] = ["C1=CCC=C1", "C1=CC=CCC=C1", "C=C1C=CC=C1", "C1=CC=CC=CC=C1", "C1=CC=CC=C1"]
    var b = _read(p)
    var l = b.layout()
    for m in range(len(p)):  # small-loop(five molecules)
        var want = 1 if m == len(p) - 1 else 0
        for a in range(Int(b.words[l.atom_ptr() + m]), Int(b.words[l.atom_ptr() + m + 1])):  # driver-loop: atoms
            require(Int(b.words[l.arom() + a]) == want, p[m] + ": atom " + String(a) + " is_aromatic "
                    + String(Int(b.words[l.arom() + a])) + ", RDKit's is " + String(want))
        for e in range(Int(b.words[l.bond_ptr() + m]), Int(b.words[l.bond_ptr() + m + 1])):  # driver-loop: bonds
            var aromatic = Int(b.words[l.bt() + e]) == BOND_AROMATIC
            require(aromatic == (want == 1), p[m] + ": bond " + String(e) + " type "
                    + String(Int(b.words[l.bt() + e])))
    var c = _element_counts(b, len(p) - 1)
    require(c[0] == 6, "Kekulé benzene holds " + String(c[0]) + " hydrogens, not 6")
    # Kekule azulene (audit-o3, 2026-12-05): neither ring alone has 4n + 2 electrons (5 and 7), the fused pair has
    # 10, so RDKit marks every atom and the ten bonds in exactly one ring aromatic; the fusion bond keeps its order
    var az: List[String] = ["C1=CC=C2C=CC=C2C=C1"]
    var ab = _read(az)
    var al = ab.layout()
    for a in range(Int(ab.words[al.atom_ptr()]), Int(ab.words[al.atom_ptr() + 1])):  # driver-loop: atoms
        require(Int(ab.words[al.arom() + a]) == 1, "azulene: atom " + String(a) + " is not aromatic")
    var plain = 0
    for e in range(Int(ab.words[al.bond_ptr()]), Int(ab.words[al.bond_ptr() + 1])):  # driver-loop: bonds
        if Int(ab.words[al.bt() + e]) != BOND_AROMATIC:
            plain += 1
            var ends = 0
            for end in range(2):  # small-loop(the two ends of a bond)
                var x = Int(ab.words[al.bb() + e]) if end == 0 else Int(ab.words[al.be() + e])
                var deg = 0
                for f in range(Int(ab.words[al.bond_ptr()]), Int(ab.words[al.bond_ptr() + 1])):  # driver-loop
                    if Int(ab.words[al.bb() + f]) == x or Int(ab.words[al.be() + f]) == x:
                        deg += 1
                if deg == 3:
                    ends += 1
            require(ends == 2, "azulene: the non-aromatic bond " + String(e) + " is not the fusion bond")
    require(plain == 1, "azulene: " + String(plain) + " bonds not aromatic, RDKit's is 1 (the fusion bond)")


def test_chem_azulene_aromatic_spelling() raises:
    """c1ccc2cccc2cc1 read as RDKit reads it (lane audit-num, 2026-12-05): kekulised, then perceived, every atom
    aromatic and every bond but the fusion bond, which is single (in both of azulene's Kekule structures), the
    same words as the Kekule spelling's; and an aromatic spelling with no Kekule structure (c1cccc1: five atoms that
    each need a double bond) is refused, as RDKit's "Can't kekulize"."""
    var both: List[String] = ["c1ccc2cccc2cc1", "C1=CC=C2C=CC=C2C=C1"]
    var b = _read(both)
    var l = b.layout()
    var na = Int(b.words[l.atom_ptr() + 1]) - Int(b.words[l.atom_ptr()])
    var nb = Int(b.words[l.bond_ptr() + 1]) - Int(b.words[l.bond_ptr()])
    var plain = 0
    for e in range(Int(b.words[l.bond_ptr()]), Int(b.words[l.bond_ptr() + 1])):  # driver-loop: bonds
        if Int(b.words[l.bt() + e]) != BOND_AROMATIC:
            plain += 1
            require(Int(b.words[l.bt() + e]) == BOND_SINGLE, "aromatic azulene: the fusion bond is not single")
    require(plain == 1, "aromatic azulene: " + String(plain) + " bonds not aromatic, RDKit's is 1")
    for a in range(Int(b.words[l.atom_ptr()]), Int(b.words[l.atom_ptr() + 1])):  # driver-loop: atoms
        require(Int(b.words[l.arom() + a]) == 1, "aromatic azulene: atom " + String(a) + " is not aromatic")
    require(na == Int(b.words[l.atom_ptr() + 2]) - Int(b.words[l.atom_ptr() + 1]) and
            nb == Int(b.words[l.bond_ptr() + 2]) - Int(b.words[l.bond_ptr() + 1]), "azulene: two sizes")
    var refused = False
    try:
        var bad: List[String] = ["c1cccc1"]
        _ = _read(bad)
    except e:
        refused = String(e).find("kekulize") >= 0
    require(refused, "c1cccc1 (no Kekule structure) was not refused")


def test_chem_duplicate_bonds() raises:
    """Two bonds between one pair of atoms are refused at the ring digit that makes the second (chem/smiles.mojo
    _add_bond walks the two atoms' bond lists in step; SAFE INPUT, w462a, 2026-12-17): a ring bond over a chain bond
    (C1C1), over an earlier ring bond (C12CCC12), and over a chain bond made before the ring opened, found on the
    second atom's list only (C(C(C)1)1). Rings over distinct pairs in one call still read, with their bond counts."""
    var good: List[String] = ["C1CC1", "C(C1)C1", "C12CC1C2", "CCCCCC"]
    var b = _read(good)
    var l = b.layout()
    var want: List[Int] = [3, 3, 5, 5]
    for i in range(4):  # small-loop(the four molecules)
        var nb = Int(b.words[l.bond_ptr() + i + 1]) - Int(b.words[l.bond_ptr() + i])
        require(nb == want[i], good[i] + " reads " + String(nb) + " bonds, not " + String(want[i]))
    var bad: List[String] = ["C1C1", "C12CCC12", "C(C(C)1)1"]
    var at: List[Int] = [3, 7, 8]
    for i in range(3):  # small-loop(the three refusals)
        var text = String("")
        try:
            var one: List[String] = [bad[i].copy()]
            _ = _read(one)
        except e:
            text = String(e)
        require(text.find("at character " + String(at[i]) + ": two bonds join the same pair of atoms") >= 0,
                bad[i] + " was not refused at character " + String(at[i]) + " as a duplicate bond: " + text)


def test_chem_relevant_cycles() raises:
    """The ring set is RDKit's symmetrised SSSR, the relevant cycles (lane audit-num, 2026-12-05), counted by hand:
    cubane all six faces (cyclomatic number 5, every face a 4-ring, any five a basis); bicyclo[2.2.2]octane all
    three 6-rings (any two a basis); norbornane its two 5-rings (the 6-ring is their sum); naphthalene its two
    6-rings (the 10-ring is their sum); spiro[4.4]nonane two 5-rings."""
    var p: List[String] = ["C12C3C4C1C5C2C3C45", "C1CC2CCC1CC2", "C1CC2CCC1C2", "c1ccc2ccccc2c1", "C1CCC2(C1)CCCC2"]
    var count: List[Int] = [6, 3, 2, 2, 2]
    var size: List[Int] = [4, 6, 5, 6, 5]
    var b = _read(p)
    var l = b.layout()
    var work = List[Int32](length=l.work_words(), fill=Int32(0))
    var pg = IP(unsafe_from_address=Int(b.words.unsafe_ptr()))
    var pw = IP(unsafe_from_address=Int(work.unsafe_ptr()))
    for m in range(len(p)):  # small-loop(five molecules)
        prepare_item(m, pg, pw, l)
        var rings = _relevant_cycles(pg, pw, l, Int(b.words[l.atom_ptr() + m]), Int(b.words[l.atom_ptr() + m + 1]),
                                     Int(b.words[l.bond_ptr() + m]), Int(b.words[l.bond_ptr() + m + 1]))
        require(len(rings) == count[m], p[m] + ": " + String(len(rings)) + " relevant cycles, want " + String(count[m]))
        for r in range(len(rings)):  # small-loop(the rings)
            require(len(rings[r]) == size[m], p[m] + ": a ring of " + String(len(rings[r])) + " bonds")
    _ = work^
    _ = b.words[0]  # the batch outlives the pointers into it


def test_chem_fingerprint_invariants() raises:
    var p = _same_molecule_pairs()
    var b = _read(p)
    for which in range(2):  # small-loop(Morgan, then paths)
        var paths = which == 1
        var name = String("path_fingerprint") if paths else String("morgan_fingerprint")
        var c1 = _counts(b, 1024, paths)
        var c2 = _counts(b, 2048, paths)
        for m in range(len(p)):  # driver-loop: over the molecules
            for f in range(1024):  # driver-loop: over the columns
                require(Int(c1[m * 1024 + f]) == Int(c2[m * 2048 + f]) + Int(c2[m * 2048 + 1024 + f]),
                        name + ": " + p[m] + " column " + String(f) + " is not the 2048 vector folded")
        var same = _same_aromaticity()
        for t in range(len(same)):  # small-loop(the pairs whose two spellings have the same aromaticity)
            var i = 2 * same[t]
            for f in range(1024):  # driver-loop: over the columns
                require(c1[i * 1024 + f] == c1[(i + 1) * 1024 + f],
                        name + ": " + p[i] + " / " + p[i + 1] + " differ in column " + String(f))
    var closed: List[String] = ["CCCCCC", "C1CCCC1"]
    var cb = _read(closed)
    var pc = _counts(cb, 512, True)
    var sums: List[Int] = [0, 0]
    for m in range(2):
        for f in range(512):  # driver-loop: over the columns
            sums[m] += Int(pc[m * 512 + f])
    require(sums[0] == 15, "path_fingerprint: hexane has 15 simple paths of 1..5 bonds, got " + String(sums[0]))
    require(sums[1] == 20, "path_fingerprint: cyclopentane has 20 simple paths of 1..4 bonds, got " + String(sums[1]))


def _rows(n: Int, width: Int, seed: UInt64) -> List[UInt8]:
    """n seeded rows of `width` bytes (splitmix64), each with at least one bit set."""
    var out = List[UInt8](length=n * width, fill=UInt8(0))
    var s = seed
    for i in range(n * width):  # driver-loop: over the bytes
        s += 0x9E3779B97F4A7C15
        var z = s
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        z = z ^ (z >> 31)
        out[i] = UInt8(Int(z & 0xFF))
    for i in range(n):  # driver-loop: over the rows
        out[i * width] = out[i * width] | UInt8(1)
    return out^


def _pop(v: Int) -> Int:
    var c = 0
    var x = v
    while x != 0:
        c += x & 1
        x >>= 1
    return c


def _tanimoto_distance(x: List[UInt8], i: Int, j: Int, width: Int) -> Float64:
    var inter = 0
    var uni = 0
    for k in range(width):  # small-loop(row bytes)
        var a = Int(x[i * width + k])
        var b = Int(x[j * width + k])
        inter += _pop(a & b)
        uni += _pop(a | b)
    return 1.0 - Float64(inter) / Float64(uni)


def test_chem_butina_brute() raises:
    var n = 48
    var width = 2
    var thresh = 0.55
    var x = _rows(n, width, 20261204)
    var near = List[Bool](length=n * n, fill=False)
    var cnt = List[Int](length=n, fill=0)
    for i in range(n):  # driver-loop: over the rows
        for j in range(n):  # driver-loop: over the rows
            if i != j and _tanimoto_distance(x, i, j, width) <= thresh:
                near[i * n + j] = True
                cnt[i] += 1
    # the visiting order: count descending, higher index first
    var order = List[Int]()
    for i in range(n):
        order.append(i)
    for a in range(n):  # driver-loop: a selection sort of 48 indices
        var best = a
        for q in range(a + 1, n):
            var u = order[q]
            var v = order[best]
            if cnt[u] > cnt[v] or (cnt[u] == cnt[v] and u > v):
                best = q
        var t = order[a]
        order[a] = order[best]
        order[best] = t
    var taken = List[Bool](length=n, fill=False)
    var want_centroids = List[Int]()
    var want_members = List[List[Int]]()
    for q in range(n):  # driver-loop: over the visiting order
        var c = order[q]
        if taken[c]:
            continue
        taken[c] = True
        var members = List[Int]()
        for j in range(n):
            if near[c * n + j] and not taken[j]:
                taken[j] = True
                members.append(j)
        want_centroids.append(c)
        want_members.append(members^)
    var r = host_butina(Int(x.unsafe_ptr()), n, width, FP_TANIMOTO, Float32(thresh))
    _ = x[0]
    require(len(r.starts) - 1 == len(want_centroids), "butina_clustering: " + String(len(r.starts) - 1)
            + " clusters, the brute pass opens " + String(len(want_centroids)))
    for k in range(len(want_centroids)):  # driver-loop: over the clusters
        var lo = Int(r.starts[k])
        var hi = Int(r.starts[k + 1])
        require(Int(r.members[lo]) == want_centroids[k], "butina_clustering: cluster " + String(k) + " centroid "
                + String(Int(r.members[lo])) + ", want " + String(want_centroids[k]))
        require(hi - lo - 1 == len(want_members[k]), "butina_clustering: cluster " + String(k) + " size")
        for q in range(lo + 1, hi):  # driver-loop: over the members
            var found = False
            for u in range(len(want_members[k])):  # driver-loop: over the wanted members
                if want_members[k][u] == Int(r.members[q]):
                    found = True
            require(found, "butina_clustering: cluster " + String(k) + " holds " + String(Int(r.members[q])))


def _brute_maxmin(x: List[UInt8], n: Int, width: Int, var picks: List[Int], size: Int) -> List[Int]:
    while len(picks) < size:  # driver-loop: over the picks
        var best = -1
        var best_d = -1.0
        for i in range(n):  # driver-loop: over the rows
            var picked = False
            var nearest = 2.0
            for u in range(len(picks)):  # driver-loop: over the picks so far
                if picks[u] == i:
                    picked = True
                nearest = min(nearest, _tanimoto_distance(x, i, picks[u], width))
            if not picked and nearest > best_d:
                best_d = nearest
                best = i
        picks.append(best)
    return picks^


def test_chem_maxmin_brute() raises:
    var n = 40
    var width = 2
    var x = _rows(n, width, 7)
    var first: List[Int] = [3, 17]
    var got = host_maxmin(Int(x.unsafe_ptr()), n, width, FP_TANIMOTO, 12, first, UInt64(0))
    var want = _brute_maxmin(x, n, width, first.copy(), 12)
    for q in range(12):  # small-loop(the picks)
        require(Int(got[q]) == want[q], "maxmin_pick: pick " + String(q) + " is " + String(Int(got[q]))
                + ", the brute MaxMin picks " + String(want[q]))
    var none = List[Int]()
    var seeded = host_maxmin(Int(x.unsafe_ptr()), n, width, FP_TANIMOTO, 6, none, UInt64(42))
    var start: List[Int] = [Int(maxmin_first_pick(UInt64(42), n))]
    var want2 = _brute_maxmin(x, n, width, start^, 6)
    _ = x[0]
    for q in range(6):  # small-loop(the picks)
        require(Int(seeded[q]) == want2[q], "maxmin_pick (seed 42): pick " + String(q))


def test_chem_descriptor_names() raises:
    var names: List[String] = ["MolWt", "HeavyAtomMolWt", "HeavyAtomCount", "NumHeteroatoms", "RingCount",
                               "NumHDonors", "NumHAcceptors", "NHOHCount", "NOCount", "NumRotatableBonds", "TPSA",
                               "NumValenceElectrons"]
    require(len(names) == DESC_COUNT, "DESCRIPTOR_NAMES: " + String(DESC_COUNT) + " native columns")
    for k in range(DESC_COUNT):  # small-loop(the descriptor columns)
        require(desc_name(k) == names[k], "DESCRIPTOR_NAMES[" + String(k) + "] is " + desc_name(k))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
