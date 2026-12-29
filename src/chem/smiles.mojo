# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The SMILES reader of the chem family (lane nf-chem, 2026-12-01): OpenSMILES text into the packed graph of
chem/graph.mojo. Host column only: reading text is input conversion that runs before any device work (as a
tokenizer's does); it runs one molecule per task across the host's cores (chem/chem_host.mojo `op_read_smiles`).

WHAT IS READ (the OpenSMILES specification, opensmiles.org, section 3): the organic subset (B C N O P S F Cl Br I and
aromatic b c n o p s) with implicit hydrogens; bracket atoms [isotope symbol chirality H-count charge :class] over the
118 elements (aromatic b c n o p s se as, the specification's list); the wildcard '*', bare or in brackets: atomic
number 0, no weight, no hydrogen but the ones it states, and on a ring beside aromatic atoms whatever lets that ring
be aromatic; bonds - = # $ : and the directional / \\ (read as single: no double-bond stereo is kept); branches; ring
closures 0-9 and %nn with an optional bond on either side; '.' between components; the tetrahedral marks @ @@ @TH1
@TH2 (THE HANDEDNESS below). Text after the first space, tab or line break is the title and is ignored; atom classes
are read and ignored. REFUSED BY NAME (the status codes below): the other chirality classes (@AL @SP @TB @OH), a
branch or ring bond with no atom, unbalanced branches, unclosed rings, a ring bond whose two bond symbols differ, a
ring closing on its own atom, two bonds between one pair of atoms, branches nested deeper than SMILES_MAX_DEPTH.

THE HANDEDNESS: a mark says how a centre's neighbours turn in the order they are written: the atom before it, its
bracket hydrogen, its ring-closure digits, its branches; a centre with nothing before it is seen from its hydrogen. The
record says it in the order of the bonds (chem/graph.mojo chirality[A]), and the two orders differ only by a ring digit
that OPENS at the centre: its bond is made when the ring closes, after neighbours written later. Each such neighbour
turns the mark over once (`_turn`). The hydrogen, or the lone pair of a centre of three bonds, moves from its written
place to last: past two neighbours after an atom before it (no turn), past three without one (one turn:
`chirality_item`). A mark on an atom that has no four directions, or two hydrogens, is dropped.

TWO PASSES, THE SAME FUNCTION: `smiles_body(fill=False)` counts a molecule's atoms and bonds; the caller turns the
counts into offsets; `smiles_body(fill=True)` writes the atoms and bonds at those offsets. Then, per molecule, in
this order: `graph_check_item`, `prepare_item` (adjacency, ring bonds), `chirality_item`, `aromatic_fix_item` (an
aromatic bond that lies on no ring becomes single: the bond between two aromatic rings written without a symbol, as
RDKit's sanitisation leaves it), `implicit_h_item` (the organic subset's hydrogens), `kekulize_item` (the atoms written
aromatic given single and double bonds, as RDKit's sanitisation kekulises; refused when impossible) and
`aromaticity_item` (RDKit's aromaticity perception: a ring that is aromatic in RDKit's default model is read
aromatic, however it was written).

IMPLICIT HYDROGENS (OpenSMILES): an organic-subset atom takes the lowest normal valence at least its bond-order
sum (an aromatic bond counts 1) and fills it with hydrogens; an aromatic atom counts one more bond (its share of the
pi system) and uses its lowest normal valence only, so c in benzene has one H, n in pyridine and o / s in furan /
thiophene none. Normal valences: B 3; C 4; N 3, 5; O 2; P 3, 5; S 2, 4, 6; F Cl Br I 1. Above the highest: none.
An aromatic n with a hydrogen must be written [nH], as RDKit requires. A ring written aromatic is kekulised, then
perceived (`kekulize_item`, `aromaticity_item`), as RDKit's sanitisation does.

Integers only; each molecule's words are a pure function of its own text.
"""
from x_neighbors.fp_cells import IP, BP
from chem.graph import (
    GL, BOND_SINGLE, BOND_DOUBLE, BOND_TRIPLE, BOND_QUADRUPLE, BOND_AROMATIC, elem_outer,
)
from chem.scan import LP
from core.int_sort import sort_ints

#: IUPAC's 118 element symbols in atomic-number order, two bytes each (a one-letter symbol padded with a space): the
#: periodic table as data, read by `_element`.
comptime ELEMENT_SYMBOLS: StaticString = (
    "H HeLiBeB C N O F NeNaMgAlSiP S ClArK CaScTiV CrMnFeCoNiCuZnGaGeAsSeBrKrRbSrY ZrNbMoTcRuRhPdAgCdInSnSbTeI Xe"
    "CsBaLaCePrNdPmSmEuGdTbDyHoErTmYbLuHfTaW ReOsIrPtAuHgTlPbBiPoAtRn"
    "FrRaAcThPaU NpPuAmCmBkCfEsFmMdNoLrRfDbSgBhHsMtDsRgCnNhFlMcLvTsOg"
)

comptime SMILES_MAX_DEPTH = 64
comptime SMILES_RINGS = 100

#: The status codes of a SMILES read (0: read).
comptime SM_OK = 0
comptime SM_UNEXPECTED = 1
comptime SM_ELEMENT = 2
comptime SM_BRACKET = 3
comptime SM_BRANCH_START = 4
comptime SM_UNBALANCED = 5
comptime SM_DEPTH = 6
comptime SM_DANGLING_BOND = 7
comptime SM_TWO_BONDS = 8
comptime SM_RING_NO_ATOM = 9
comptime SM_RING_SELF = 10
comptime SM_RING_MISMATCH = 11
comptime SM_UNCLOSED_RING = 12
comptime SM_UNCLOSED_BRANCH = 13
comptime SM_EMPTY = 14
comptime SM_DUPLICATE_BOND = 15
comptime SM_CHIRALITY = 16
comptime SM_LONG = 17
comptime SM_KEKULE = 18


def smiles_status_text(code: Int) -> String:
    """The words of a read's status code."""
    if code == SM_UNEXPECTED:
        return "unexpected character"
    if code == SM_ELEMENT:
        return ("not an element's symbol (outside brackets: B C N O P S F Cl Br I, aromatic b c n o p s, the wildcard *; "
                + "any other element is written in brackets)")
    if code == SM_BRACKET:
        return "malformed bracket atom"
    if code == SM_BRANCH_START:
        return "a branch opens before any atom or after a bond symbol"
    if code == SM_UNBALANCED:
        return "a ')' closes no branch"
    if code == SM_DEPTH:
        return "branches nested deeper than " + String(SMILES_MAX_DEPTH)
    if code == SM_DANGLING_BOND:
        return "a bond symbol is not followed by an atom"
    if code == SM_TWO_BONDS:
        return "two bond symbols in a row"
    if code == SM_RING_NO_ATOM:
        return "a ring-closure digit comes before any atom"
    if code == SM_RING_SELF:
        return "a ring closure joins an atom to itself"
    if code == SM_RING_MISMATCH:
        return "the two bond symbols of a ring closure differ"
    if code == SM_UNCLOSED_RING:
        return "a ring is opened and never closed"
    if code == SM_UNCLOSED_BRANCH:
        return "a branch is opened and never closed"
    if code == SM_EMPTY:
        return "no atom"
    if code == SM_DUPLICATE_BOND:
        return "two bonds join the same pair of atoms"
    if code == SM_CHIRALITY:
        return "only the tetrahedral chirality marks @, @@, @TH1 and @TH2 are read"
    if code == SM_LONG:
        return "the molecule has more than 2^31 - 1 atoms or bonds"
    if code == SM_KEKULE:
        return "the atoms written aromatic cannot be given alternating single and double bonds (can't kekulize)"
    return "not a SMILES string"


@always_inline
def _is_digit(c: Int) -> Bool:
    return c >= 48 and c <= 57


@always_inline
def _is_lower(c: Int) -> Bool:
    return c >= 97 and c <= 122


@always_inline
def _is_end(c: Int) -> Bool:
    """Space, tab, line feed or carriage return: the title starts."""
    return c == 32 or c == 9 or c == 10 or c == 13


@always_inline
def _bond_symbol(c: Int) -> Int:
    """The bond type of a bond character, 0 when it is not one."""
    if c == 45 or c == 47 or c == 92:  # - / \
        return BOND_SINGLE
    if c == 61:  # =
        return BOND_DOUBLE
    if c == 35:  # #
        return BOND_TRIPLE
    if c == 58:  # :
        return BOND_AROMATIC
    if c == 36:  # $
        return BOND_QUADRUPLE
    return 0


@always_inline
def _organic(c: Int, n: Int) -> Int:
    """The organic-subset atom at characters (c, n): atomic number * 4 + aromatic * 2 + width - 1 (width 1 or 2),
    or 0 when (c, n) starts none."""
    if c == 66:  # B
        if n == 114:  # r
            return 35 * 4 + 1
        return 5 * 4
    if c == 67:  # C
        if n == 108:  # l
            return 17 * 4 + 1
        return 6 * 4
    if c == 78:
        return 7 * 4
    if c == 79:
        return 8 * 4
    if c == 80:
        return 15 * 4
    if c == 83:
        return 16 * 4
    if c == 70:
        return 9 * 4
    if c == 73:
        return 53 * 4
    if c == 98:  # b
        return 5 * 4 + 2
    if c == 99:
        return 6 * 4 + 2
    if c == 110:
        return 7 * 4 + 2
    if c == 111:
        return 8 * 4 + 2
    if c == 112:
        return 15 * 4 + 2
    if c == 115:
        return 16 * 4 + 2
    return 0


def _element(c: Int, n: Int) -> Int:
    """The atomic number of the symbol of characters c and n (n a space for a one-letter symbol), 0 when none: the
    periodic table as data, two characters an element (IUPAC's 118 symbols, in atomic-number order)."""
    var table = ELEMENT_SYMBOLS.unsafe_ptr()
    for k in range(118):  # small-loop(the elements)
        if Int(table[2 * k]) == c and Int(table[2 * k + 1]) == n:
            return k + 1
    return 0


@always_inline
def _bracket_symbol(c: Int, n: Int) -> Int:
    """The symbol at the start of a bracket atom: atomic number * 4 + aromatic * 2 + width - 1 (0 for the wildcard '*'),
    -1 when none. A capital followed by a small letter is a two-letter symbol whenever the two are one."""
    if _is_lower(n):
        var z = _element(c, n)
        if z != 0:
            return z * 4 + 1
        if c == 115 and n == 101:
            return 34 * 4 + 2 + 1  # se
        if c == 97 and n == 115:
            return 33 * 4 + 2 + 1  # as
    if c == 72:
        return 1 * 4  # H
    if c == 66:
        return 5 * 4
    if c == 67:
        return 6 * 4
    if c == 78:
        return 7 * 4
    if c == 79:
        return 8 * 4
    if c == 70:
        return 9 * 4
    if c == 80:
        return 15 * 4
    if c == 83:
        return 16 * 4
    if c == 73:
        return 53 * 4
    if c == 98:
        return 5 * 4 + 2
    if c == 99:
        return 6 * 4 + 2
    if c == 110:
        return 7 * 4 + 2
    if c == 111:
        return 8 * 4 + 2
    if c == 112:
        return 15 * 4 + 2
    if c == 115:
        return 16 * 4 + 2
    if c == 42:  # *
        return 0
    var one = _element(c, 32)  # K V Y W U
    return one * 4 if one != 0 else -1


@always_inline
def _at(text: BP, i: Int, end: Int) -> Int:
    """The byte at i, or 0 past the end."""
    if i >= end:
        return 0
    return Int(text[unsafe_offset=i])


@always_inline
def _fail(stat: IP, m: Int, code: Int, pos: Int, lo: Int) -> Int:
    stat[unsafe_offset=4 * m] = Int32(code)
    stat[unsafe_offset=4 * m + 1] = Int32(pos - lo)
    return code


def _add_bond(
    fill: Bool, g: IP, l: GL, link: IP, atom_base: Int, bond_base: Int, nb: Int, u: Int, v: Int, sym: Int,
) -> Bool:
    """Bond nb of the molecule between its atoms u and v (local indices); `sym` 0 is the implicit bond: aromatic
    between two aromatic atoms or an aromatic atom and a wildcard (single again off every ring: `aromatic_fix_item`),
    else single. False when the pair is already bonded (fill pass only).

    `link` (fill pass): each atom's bonds as a list, newest first: link[atom] the atom's last bond (-1: none), and
    link[l.a + 2 e] / link[l.a + 2 e + 1] the next bond of bond e's first / second atom. SAFE INPUT (w462a,
    2026-12-17): the duplicate test walks the two atoms' lists in step and stops when either ends, a pair's bond being
    on both lists (was every earlier bond of the molecule for every bond: quadratic in a long SMILES). A chain bond
    to a new atom finds its list empty at once. The same bonds are found, so the same strings are refused."""
    if not fill:
        return True
    var gu = atom_base + u
    var gv = atom_base + v
    var a = Int(link[unsafe_offset=gu])
    var b = Int(link[unsafe_offset=gv])
    while a >= 0 and b >= 0:  # small-loop(as many steps as the atom of fewer bonds has bonds)
        var x = Int(g[unsafe_offset=l.bb() + a])
        var y = Int(g[unsafe_offset=l.be() + a])
        if (x == gu and y == gv) or (x == gv and y == gu):
            return False
        var p = Int(g[unsafe_offset=l.bb() + b])
        var q = Int(g[unsafe_offset=l.be() + b])
        if (p == gu and q == gv) or (p == gv and q == gu):
            return False
        a = Int(link[unsafe_offset=l.a + 2 * a + (0 if x == gu else 1)])
        b = Int(link[unsafe_offset=l.a + 2 * b + (0 if p == gv else 1)])
    var t = sym
    if t == 0:
        t = BOND_SINGLE
        var fu = Int(g[unsafe_offset=l.arom() + gu]) != 0
        var fv = Int(g[unsafe_offset=l.arom() + gv]) != 0
        if fu and fv:
            t = BOND_AROMATIC
        elif fu or fv:
            if Int(g[unsafe_offset=l.z() + (gv if fu else gu)]) == 0:
                t = BOND_AROMATIC
    var e = bond_base + nb
    g[unsafe_offset=l.bb() + e] = Int32(gu)
    g[unsafe_offset=l.be() + e] = Int32(gv)
    g[unsafe_offset=l.bt() + e] = Int32(t)
    link[unsafe_offset=l.a + 2 * e] = link[unsafe_offset=gu]
    link[unsafe_offset=gu] = Int32(e)
    link[unsafe_offset=l.a + 2 * e + 1] = link[unsafe_offset=gv]
    link[unsafe_offset=gv] = Int32(e)
    return True


def _turn(g: IP, l: GL, atom: Int, x: Int, at: Int, ring_atom: Array[Int32, SMILES_RINGS],
          ring_pos: Array[Int32, SMILES_RINGS]):
    """A bond is made at the marked centre `atom` (its global index; x its local one), written at text position `at`:
    each ring digit still open at the centre and written before it will get a later bond, so it turns the mark over
    once (module docstring, THE HANDEDNESS)."""
    var word = Int(g[unsafe_offset=l.chi() + atom]) - 1
    for r in range(SMILES_RINGS):  # small-loop(the ring numbers)
        if Int(ring_atom[r]) == x and Int(ring_pos[r]) < at:
            word = word ^ 1
    g[unsafe_offset=l.chi() + atom] = Int32(word + 1)


def chirality_item(m: Int, g: IP, w: IP, l: GL):
    """Molecule m's marks as written (`smiles_body`: 1 '@', 2 '@@', and 2 more for a centre with no atom before it) into
    the record's words, after `prepare_item` (module docstring, THE HANDEDNESS)."""
    for a in range(Int(g[unsafe_offset=l.atom_ptr() + m]), Int(g[unsafe_offset=l.atom_ptr() + m + 1])):
        var word = Int(g[unsafe_offset=l.chi() + a])
        if word == 0:
            continue
        var bonds = Int(w[unsafe_offset=l.nhi() + a]) - Int(w[unsafe_offset=l.nlo() + a])
        var hs = Int(g[unsafe_offset=l.hs() + a])
        if hs > 1 or not (bonds == 3 or (bonds == 4 and hs == 0)):
            word = 0
        elif word > 2:
            word = word - 2 if bonds == 4 else 5 - word
        g[unsafe_offset=l.chi() + a] = Int32(word)


def smiles_body(
    m: Int, text: BP, offs: LP, fill: Bool, g: IP, l: GL, link: IP, stat: IP,
) -> Int:
    """Read molecule m: its text is bytes [offs[m], offs[m + 1]). Count pass (`fill` False): stat[4m + 2] and
    stat[4m + 3] get its atom and bond counts. Fill pass: the atoms at atom_ptr[m] on and the bonds at bond_ptr[m]
    on are written (num_hs -1 for an organic-subset atom, whose hydrogens `implicit_h_item` sets; the chirality as
    `chirality_item` reads it). `link` (fill pass only): the per-atom bond lists of `_add_bond` (l.a + 2 l.b words),
    every word -1 on entry. Returns the status code; on a refusal stat[4m] is the code and stat[4m + 1] its byte
    position in the string."""
    var lo = Int(offs[unsafe_offset=m])
    var end = Int(offs[unsafe_offset=m + 1])
    stat[unsafe_offset=4 * m] = 0
    stat[unsafe_offset=4 * m + 1] = 0
    var atom_base = Int(g[unsafe_offset=l.atom_ptr() + m]) if fill else 0
    var bond_base = Int(g[unsafe_offset=l.bond_ptr() + m]) if fill else 0
    var stack = Array[Int32, SMILES_MAX_DEPTH](fill=Int32(-1))
    var ring_atom = Array[Int32, SMILES_RINGS](fill=Int32(-1))
    var ring_sym = Array[Int32, SMILES_RINGS](fill=Int32(0))
    var ring_pos = Array[Int32, SMILES_RINGS](fill=Int32(0))  # where each open digit was written
    var marked = False  # a chirality mark was read (fill pass)
    var open_rings = 0
    var depth = 0
    var na = 0
    var nb = 0
    var prev = -1
    var pend = 0
    var have_pend = False
    var pos = lo
    while pos < end:
        var c = Int(text[unsafe_offset=pos])
        if _is_end(c):
            break
        if c == 40:  # (
            if prev < 0 or have_pend:
                return _fail(stat, m, SM_BRANCH_START, pos, lo)
            if depth >= SMILES_MAX_DEPTH:
                return _fail(stat, m, SM_DEPTH, pos, lo)
            stack[depth] = Int32(prev)
            depth += 1
            pos += 1
            continue
        if c == 41:  # )
            if depth == 0:
                return _fail(stat, m, SM_UNBALANCED, pos, lo)
            if have_pend:
                return _fail(stat, m, SM_DANGLING_BOND, pos, lo)
            depth -= 1
            prev = Int(stack[depth])
            pos += 1
            continue
        var sym = _bond_symbol(c)
        if sym != 0:
            if have_pend:
                return _fail(stat, m, SM_TWO_BONDS, pos, lo)
            pend = sym
            have_pend = True
            pos += 1
            continue
        if c == 46:  # .
            if have_pend:
                return _fail(stat, m, SM_DANGLING_BOND, pos, lo)
            prev = -1
            pos += 1
            continue
        if _is_digit(c) or c == 37:  # a ring-closure number
            var r = 0
            if c == 37:
                var d1 = _at(text, pos + 1, end)
                var d2 = _at(text, pos + 2, end)
                if not (_is_digit(d1) and _is_digit(d2)):
                    return _fail(stat, m, SM_UNEXPECTED, pos, lo)
                r = (d1 - 48) * 10 + (d2 - 48)
                pos += 3
            else:
                r = c - 48
                pos += 1
            if prev < 0:
                return _fail(stat, m, SM_RING_NO_ATOM, pos - 1, lo)
            if Int(ring_atom[r]) < 0:
                ring_atom[r] = Int32(prev)
                ring_sym[r] = Int32(pend)
                ring_pos[r] = Int32(pos - lo)
                open_rings += 1
            else:
                var other = Int(ring_atom[r])
                if other == prev:
                    return _fail(stat, m, SM_RING_SELF, pos - 1, lo)
                var s1 = Int(ring_sym[r])
                if s1 != 0 and pend != 0 and s1 != pend:
                    return _fail(stat, m, SM_RING_MISMATCH, pos - 1, lo)
                var s = s1 if s1 != 0 else pend
                if not _add_bond(fill, g, l, link, atom_base, bond_base, nb, other, prev, s):
                    return _fail(stat, m, SM_DUPLICATE_BOND, pos - 1, lo)
                nb += 1
                if marked:
                    if Int(g[unsafe_offset=l.chi() + atom_base + other]) != 0:
                        _turn(g, l, atom_base + other, other, Int(ring_pos[r]), ring_atom, ring_pos)
                    if open_rings > 1 and Int(g[unsafe_offset=l.chi() + atom_base + prev]) != 0:
                        _turn(g, l, atom_base + prev, prev, pos - lo, ring_atom, ring_pos)
                ring_atom[r] = -1
                ring_sym[r] = 0
                open_rings -= 1
            pend = 0
            have_pend = False
            continue
        # an atom
        var z = 0
        var arom = 0
        var chg = 0
        var hs = -1
        var iso = 0
        var chi = 0
        if c == 91:  # [
            var p = pos + 1
            while p < end and _is_digit(Int(text[unsafe_offset=p])):
                iso = iso * 10 + (Int(text[unsafe_offset=p]) - 48)
                if iso > 999:
                    return _fail(stat, m, SM_BRACKET, p, lo)
                p += 1
            var code = _bracket_symbol(_at(text, p, end), _at(text, p + 1, end))
            if code < 0:
                return _fail(stat, m, SM_ELEMENT, p, lo)
            z = code // 4
            arom = (code // 2) % 2
            p += code % 2 + 1
            if _at(text, p, end) == 64:  # @
                p += 1
                chi = 1
                if _at(text, p, end) == 64:
                    p += 1
                    chi = 2
                elif _at(text, p, end) == 84 and _at(text, p + 1, end) == 72:  # @TH1 is @, @TH2 is @@
                    chi = _at(text, p + 2, end) - 48
                    if chi != 1 and chi != 2:
                        return _fail(stat, m, SM_CHIRALITY, p, lo)
                    p += 3
                var after = _at(text, p, end)
                if after >= 65 and after <= 90 and after != 72:  # @SP1, @AL1, @TB1, @OH1: not read
                    return _fail(stat, m, SM_CHIRALITY, p, lo)
            hs = 0
            if _at(text, p, end) == 72:  # H
                p += 1
                hs = 1
                if _is_digit(_at(text, p, end)):
                    hs = _at(text, p, end) - 48
                    p += 1
            var sc = _at(text, p, end)
            if sc == 43 or sc == 45:  # + or -
                var sign = 1 if sc == 43 else -1
                p += 1
                var mag = 1
                if _is_digit(_at(text, p, end)):
                    mag = _at(text, p, end) - 48
                    p += 1
                    if _is_digit(_at(text, p, end)):
                        mag = mag * 10 + (_at(text, p, end) - 48)
                        p += 1
                else:
                    while _at(text, p, end) == sc:
                        mag += 1
                        p += 1
                chg = sign * mag
            if _at(text, p, end) == 58:  # :class
                p += 1
                if not _is_digit(_at(text, p, end)):
                    return _fail(stat, m, SM_BRACKET, p, lo)
                while _is_digit(_at(text, p, end)):
                    p += 1
            if _at(text, p, end) != 93:  # ]
                return _fail(stat, m, SM_BRACKET, p, lo)
            pos = p + 1
        else:
            var code = _organic(c, _at(text, pos + 1, end))
            if code == 0:
                if c >= 65 and c <= 90 or _is_lower(c):
                    return _fail(stat, m, SM_ELEMENT, pos, lo)
                if c != 42:
                    return _fail(stat, m, SM_UNEXPECTED, pos, lo)
                hs = 0  # '*': atomic number 0, no hydrogen
            z = code // 4
            arom = (code // 2) % 2
            pos += code % 2 + 1
        if fill:
            var ga = atom_base + na
            g[unsafe_offset=l.z() + ga] = Int32(z)
            g[unsafe_offset=l.chg() + ga] = Int32(chg)
            g[unsafe_offset=l.arom() + ga] = Int32(arom)
            g[unsafe_offset=l.hs() + ga] = Int32(hs)
            g[unsafe_offset=l.iso() + ga] = Int32(iso)
            if chi != 0:
                marked = True
                g[unsafe_offset=l.chi() + ga] = Int32(chi if prev >= 0 else chi + 2)
        if prev >= 0:
            if not _add_bond(fill, g, l, link, atom_base, bond_base, nb, prev, na, pend):
                return _fail(stat, m, SM_DUPLICATE_BOND, pos - 1, lo)
            nb += 1
            if marked and open_rings > 0 and Int(g[unsafe_offset=l.chi() + atom_base + prev]) != 0:
                _turn(g, l, atom_base + prev, prev, pos - lo, ring_atom, ring_pos)
        elif have_pend:
            return _fail(stat, m, SM_DANGLING_BOND, pos - 1, lo)
        pend = 0
        have_pend = False
        prev = na
        na += 1
        if na > 2147483646 or nb > 2147483646:
            return _fail(stat, m, SM_LONG, pos - 1, lo)
    if have_pend:
        return _fail(stat, m, SM_DANGLING_BOND, pos, lo)
    if depth != 0:
        return _fail(stat, m, SM_UNCLOSED_BRANCH, pos, lo)
    if open_rings != 0:
        return _fail(stat, m, SM_UNCLOSED_RING, pos, lo)
    if na == 0:
        return _fail(stat, m, SM_EMPTY, pos, lo)
    stat[unsafe_offset=4 * m + 2] = Int32(na)
    stat[unsafe_offset=4 * m + 3] = Int32(nb)
    return SM_OK


def aromatic_fix_item(m: Int, g: IP, w: IP, l: GL):
    """An aromatic bond of molecule m that lies on no ring becomes single (after `prepare_item`)."""
    for e in range(Int(g[unsafe_offset=l.bond_ptr() + m]), Int(g[unsafe_offset=l.bond_ptr() + m + 1])):
        if Int(g[unsafe_offset=l.bt() + e]) == BOND_AROMATIC and Int(w[unsafe_offset=l.rbond() + e]) == 0:
            g[unsafe_offset=l.bt() + e] = Int32(BOND_SINGLE)


@always_inline
def _valence(z: Int, k: Int) -> Int:
    """The k-th normal valence of an organic-subset element, 0 past its last."""
    if z == 5:
        return 3 if k == 0 else 0
    if z == 6:
        return 4 if k == 0 else 0
    if z == 7 or z == 15:
        if k == 0:
            return 3
        return 5 if k == 1 else 0
    if z == 8:
        return 2 if k == 0 else 0
    if z == 16:
        if k == 0:
            return 2
        if k == 1:
            return 4
        return 6 if k == 2 else 0
    return 1 if k == 0 else 0  # F Cl Br I


def implicit_h_item(m: Int, g: IP, w: IP, l: GL):
    """The hydrogens of molecule m's organic-subset atoms (num_hs -1 after the fill pass), after `prepare_item`."""
    for a in range(Int(g[unsafe_offset=l.atom_ptr() + m]), Int(g[unsafe_offset=l.atom_ptr() + m + 1])):
        if Int(g[unsafe_offset=l.hs() + a]) >= 0:
            continue
        var s = 0
        for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
            var t = Int(g[unsafe_offset=l.bt() + Int(w[unsafe_offset=l.nbond() + k])])
            s += t if t <= BOND_QUADRUPLE else 1  # a bond type is its order, but the aromatic one
        var z = Int(g[unsafe_offset=l.z() + a])
        var aromatic = Int(g[unsafe_offset=l.arom() + a]) != 0
        if aromatic:
            s += 1
        var h = 0
        for k in range(3):  # small-loop(three valences at most)
            var v = _valence(z, k)
            if v == 0:
                break
            if v >= s:
                h = v - s
                break
            if aromatic:
                break
        g[unsafe_offset=l.hs() + a] = Int32(h)


# ------------------------------------------------------------------ kekulisation (RDKit's Kekulize, before perception)
#
# RDKit's sanitisation kekulises a molecule written aromatic (Code/GraphMol/Kekulize.cpp: markDbondCands, then
# kekulizeWorker's search with backtracking), clears the aromatic flags and perceives aromaticity afresh, so an
# aromatic spelling and a Kekule spelling of one molecule come out the same (lane audit-num, 2026-12-05: the reader
# took an aromatic spelling as written, and azulene's fusion bond stayed aromatic where RDKit's is single).
# - the candidates (markDbondCands): an atom written aromatic needs a double bond when the valence it reaches
#   equals its bond-order sum plus 1, every aromatic bond counted 1 and its hydrogens counted (c of benzene: 3 + 1
#   = 4; n of pyridine: 2 + 1 = 3; [nH], o, s: no); the valence is the element's first normal valence at or above
#   that sum, shifted by the charge (an early element such as B, and C+, by the negated charge); an atom whose
#   degree with hydrogens already reaches it takes none;
# - every aromatic bond becomes single; a perfect matching of the candidates over the bonds between two candidates
#   becomes the double bonds: the lowest unmatched candidate takes its first free candidate neighbour in bond order,
#   over aromatic bonds only, backtracking on a dead end (a guard of KEK_BACKTRACKS steps back, then refused, where
#   RDKit stops at its maxBackTracks); no matching refuses the molecule (RDKit: "Can't kekulize mol");
# - the aromatic flags are cleared; `aromaticity_item` then perceives.
# Not RDKit's: where several Kekule structures exist RDKit's search visits atoms in canonical-rank order, this one
# in atom order. The perceived record is the same whenever perception marks the system's ring bonds aromatic or
# every Kekule structure gives a left-over bond the same order (azulene's fusion bond is single in both of its
# structures); a bond that is double in one structure, single in another and left non-aromatic can differ.

comptime KEK_BACKTRACKS = 4096


@always_inline
def _kek_valence(z: Int, k: Int) -> Int:
    """The k-th normal valence of an element written aromatic (Se as S, As as P), 0 past its last."""
    if z == 34:
        return _valence(16, k)
    if z == 33:
        return _valence(15, k)
    if z == 14:
        return 4 if k == 0 else 0
    return _valence(z, k)


def kekulize_item(m: Int, g: IP, w: IP, l: GL, stat: IP):
    """Molecule m's atoms written aromatic kekulised (the section comment above), after `implicit_h_item`, before
    `aromaticity_item`; stat[4 m] = SM_KEKULE when no Kekule structure exists. Host only; integers only."""
    var a0 = Int(g[unsafe_offset=l.atom_ptr() + m])
    var a1 = Int(g[unsafe_offset=l.atom_ptr() + m + 1])
    var b0 = Int(g[unsafe_offset=l.bond_ptr() + m])
    var b1 = Int(g[unsafe_offset=l.bond_ptr() + m + 1])
    var has_arom = False
    for a in range(a0, a1):
        if Int(g[unsafe_offset=l.arom() + a]) != 0:
            has_arom = True
            break
    if not has_arom:
        return
    var n = a1 - a0
    var need = List[Bool](length=n, fill=False)
    for a in range(a0, a1):
        if Int(g[unsafe_offset=l.arom() + a]) == 0:
            continue
        var sbo = Int(g[unsafe_offset=l.hs() + a])
        var degree = Int(g[unsafe_offset=l.hs() + a])
        for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
            var t = Int(g[unsafe_offset=l.bt() + Int(w[unsafe_offset=l.nbond() + k])])
            degree += 1
            sbo += t if t <= BOND_QUADRUPLE else 1
        var z = Int(g[unsafe_offset=l.z() + a])
        var shift = Int(g[unsafe_offset=l.chg() + a])
        if z == 5 or (z == 6 and shift > 0):
            shift = -shift
        var dv = -1
        for k in range(3):  # small-loop(three valences at most)
            var v = _kek_valence(z, k)
            if v == 0:
                break
            dv = v + shift
            if dv >= sbo:
                break
        if dv < 0 or degree >= dv:
            continue
        need[a - a0] = dv == sbo + 1
    # every aromatic bond single; the matching over bonds between two candidates
    var was_arom = List[Bool](length=b1 - b0, fill=False)
    for e in range(b0, b1):
        if Int(g[unsafe_offset=l.bt() + e]) == BOND_AROMATIC:
            was_arom[e - b0] = True
            g[unsafe_offset=l.bt() + e] = Int32(BOND_SINGLE)
    var mate = List[Int](length=n, fill=-1)  # the bond matched at an atom
    var stack_atom = List[Int]()
    var stack_k = List[Int]()
    var back = 0
    var ok = True
    var resume = False
    while True:  # data-loop: the matching search, one choice or one step back per pass
        var x = -1
        var k = 0
        if resume:
            # retry the last choice's atom from its next neighbour
            x = stack_atom[len(stack_atom) - 1]
            k = stack_k[len(stack_k) - 1] + 1
            var e_old = mate[x]
            var o_old = Int(g[unsafe_offset=l.be() + e_old]) if Int(g[unsafe_offset=l.bb() + e_old]) == a0 + x else Int(g[unsafe_offset=l.bb() + e_old])
            mate[x] = -1
            mate[o_old - a0] = -1
            _ = stack_atom.pop()
            _ = stack_k.pop()
            resume = False
        else:
            for i in range(n):  # the lowest unmatched candidate
                if need[i] and mate[i] < 0:
                    x = i
                    break
            if x < 0:
                break  # every candidate matched
            k = Int(w[unsafe_offset=l.nlo() + a0 + x])
        var placed = False
        while k < Int(w[unsafe_offset=l.nhi() + a0 + x]):  # small-loop(degree <= MAX_DEGREE)
            var e = Int(w[unsafe_offset=l.nbond() + k])
            var o = Int(w[unsafe_offset=l.natom() + k]) - a0
            # a wildcard needs no double bond and may take one ('*' in c1*cccc1 stands for the n of pyridine)
            if was_arom[e - b0] and mate[o] < 0 and o != x and (need[o] or Int(g[unsafe_offset=l.z() + a0 + o]) == 0):
                mate[x] = e
                mate[o] = e
                stack_atom.append(x)
                stack_k.append(k)
                placed = True
                break
            k += 1
        if placed:
            continue
        # a dead end: step back to the last choice
        if len(stack_atom) == 0 or back >= KEK_BACKTRACKS:
            ok = False
            break
        back += 1
        resume = True
    if not ok:
        stat[unsafe_offset=4 * m] = Int32(SM_KEKULE)
        stat[unsafe_offset=4 * m + 1] = Int32(0)
        return
    for i in range(n):
        if mate[i] >= 0:
            g[unsafe_offset=l.bt() + mate[i]] = Int32(BOND_DOUBLE)
    for a in range(a0, a1):
        g[unsafe_offset=l.arom() + a] = Int32(0)


# ------------------------------------------------------------------ aromaticity perception (RDKit's default model)
#
# RDKit's MolOps::setAromaticity, AROMATICITY_RDKIT (Code/GraphMol/Aromaticity.cpp: aromaticityHelper with no ring
# size limits and fused systems on), written whole (audit-o3, 2026-12-05; lane oracle-3 tried single rings and fused
# PAIRS only, and marked every bond of an aromatic ring):
# - the rings: RDKit's symmetrised SSSR, which is the relevant cycles (`_relevant_cycles`; FindRings.cpp
#   symmetrizeSSSR answers RingInfo::atomRelevantCycles; lane audit-num, 2026-12-05: was one smallest ring per ring
#   bond, which differs on cage-like and some bridged graphs), shortest first; in that order each ring atom gets, at
#   its first ring, its donor type (`_donor`) and whether it is a candidate (`_candidate`); a ring of candidates
#   only is a candidate ring;
# - the fused systems: candidate rings of at most 24 bonds are linked when they share exactly one bond, and joined
#   transitively (findAromaticFusedSystems);
# - each system's subsets of 1, 2, ... min(rings, 6) rings, every size whole, stopping before a size once every ring
#   bond of the system is done (and after pairs when the system holds more than 300 rings); a subset counts only
#   when its rings are connected through rings sharing exactly one bond (areRingsFused);
# - the Huckel test (applyHuckel) on the atoms in one or two of the subset's rings: the donors' electrons sum to 2,
#   or to at least 6 with sum - 2 a multiple of 4; a wildcard '*' gives 0 to 2 (1 with a double bond of a ring), and a
#   ring of wildcards only is no candidate;
# - the marking (markAtomsBondsArom): every bond in exactly ONE ring of an aromatic subset; a single or double one
#   becomes aromatic with both its atoms. A bond shared by two rings that are aromatic only together (azulene's
#   fusion bond) keeps its order, as RDKit's (the RDKit Book: "the fusing bonds here are not considered to be
#   aromatic"); a ring triple bond keeps its type (RDKit flags it aromatic and keeps the type; the graph record has
#   no separate flag).
# An atom written aromatic reaches this after `kekulize_item` (its flags cleared, its bonds single and double), as
# in RDKit's sanitisation. Not RDKit's: the order of rings of one size (`_relevant_cycles`).


@always_inline
def _default_valence(z: Int) -> Int:
    """RDKit's default valence (PeriodicTable::getDefaultValence) of an element up to Kr and of I; -1 for any
    other."""
    if z == 1 or z == 3 or z == 9 or z == 11 or z == 17 or z == 35 or z == 53:
        return 1
    if z == 4 or z == 8 or z == 12 or z == 16 or z == 34:
        return 2
    if z == 5 or z == 7 or z == 13 or z == 15 or z == 31 or z == 33:
        return 3
    if z == 6 or z == 14 or z == 32:
        return 4
    if z == 2 or z == 10 or z == 18 or z == 36:
        return 0
    return -1


@always_inline
def _more_electronegative(z1: Int, z2: Int) -> Bool:
    """RDKit's PeriodicTable::moreElectroNegative: more outer electrons, then the lower atomic number."""
    var n1 = elem_outer(z1)
    var n2 = elem_outer(z2)
    if n1 != n2:
        return n1 > n2
    return z1 < z2


comptime _DON_NONE = -1  # RDKit's NoElectronDonorType
comptime _DON_VACANT = 0  # VacantElectronDonorType: gives 0
comptime _DON_ONE = 1  # OneElectronDonorType
comptime _DON_TWO = 2  # TwoElectronDonorType
#: AnyElectronDonorType, a wildcard's: 0 to 2 electrons. One word past every sum of the others, so a subset's sum holds
#: both the electrons given (the sum modulo it) and the wildcards that may give up to two each (the sum over it)
comptime _DON_ANY = 1 << 20


def _donor(g: IP, w: IP, l: GL, a: Int) -> Int:
    """Atom a's donor type (the electrons it gives a ring's pi system), RDKit's getAtomDonorTypeArom over
    countAtomElec, read from the bonds (after `kekulize_item`) and the hydrogens `implicit_h_item` gave them;
    _DON_NONE for an atom still flagged aromatic or bonded aromatically (none after `kekulize_item`; kept for a
    caller's graph)."""
    if Int(g[unsafe_offset=l.arom() + a]) != 0:
        return _DON_NONE
    var z = Int(g[unsafe_offset=l.z() + a])
    var dv = _default_valence(z)
    if dv <= 1:
        if z != 0:
            return _DON_NONE
        # a wildcard is whatever its ring needs; with a double bond of a ring it gives one electron
        for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
            var e = Int(w[unsafe_offset=l.nbond() + k])
            if Int(w[unsafe_offset=l.rbond() + e]) != 0 and Int(g[unsafe_offset=l.bt() + e]) != BOND_SINGLE:
                return _DON_ONE
        return _DON_ANY
    var degree = Int(g[unsafe_offset=l.hs() + a])
    var unsat = 0
    var ring_multiple = False
    var exo_partner = -1
    for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
        var e = Int(w[unsafe_offset=l.nbond() + k])
        var t = Int(g[unsafe_offset=l.bt() + e])
        degree += 1
        if t == BOND_AROMATIC:
            return _DON_NONE
        if t != BOND_SINGLE:
            unsat += t - 1  # a bond type is its order
            if Int(w[unsafe_offset=l.rbond() + e]) != 0:
                ring_multiple = True
            else:
                exo_partner = Int(w[unsafe_offset=l.natom() + k])
    # countAtomElec
    if degree > 3:
        return _DON_NONE
    var chg = Int(g[unsafe_offset=l.chg() + a])
    var nlp = max(elem_outer(z) - dv - chg, 0)
    var nelec = (dv - degree) + nlp
    if nelec > 1 and unsat > 1:
        nelec = 1
    if nelec < 0:
        return _DON_NONE
    # getAtomDonorTypeArom (an exocyclic multiple bond to a more electronegative atom steals an electron)
    var steals = exo_partner >= 0 and _more_electronegative(Int(g[unsafe_offset=l.z() + exo_partner]), z)
    if nelec == 0:
        if exo_partner >= 0:
            return _DON_VACANT
        if ring_multiple:
            return _DON_ONE
        return _DON_NONE
    if nelec == 1:
        if exo_partner >= 0:
            return _DON_VACANT if steals else _DON_ONE
        if ring_multiple:
            return _DON_ONE
        return _DON_VACANT if chg == 1 else _DON_NONE  # the tropylium and cyclopropenyl cations
    if steals:
        nelec -= 1
    return _DON_ONE if nelec % 2 == 1 else _DON_TWO


def _candidate(g: IP, w: IP, l: GL, a: Int, donor: Int) -> Bool:
    """RDKit's isAtomCandForArom with its default switches: a donor; nothing past argon but Se; a total valence
    within the default valence of the isoelectronic element (Z - charge); at most one multiple bond."""
    if donor == _DON_NONE:
        return False
    var z = Int(g[unsafe_offset=l.z() + a])
    if z > 18 and z != 34:
        return False
    var total = Int(g[unsafe_offset=l.hs() + a])
    var multiples = 0
    for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
        var t = Int(g[unsafe_offset=l.bt() + Int(w[unsafe_offset=l.nbond() + k])])
        if t != BOND_SINGLE and t != BOND_AROMATIC:
            total += t  # a bond type is its order
            multiples += 1
        else:
            total += 1
    if _default_valence(z) > 0 and total > _default_valence(z - Int(g[unsafe_offset=l.chg() + a])):
        return False
    return multiples <= 1


comptime _RC_PATH_CAP = 4096
"""The most shortest paths `_relevant_cycles` enumerates from one root to one atom (a guard against a graph with
exponentially many: a family past it keeps the paths found; RingDecomposerLib has none, no molecule reaches it)."""


def _rc_paths(x: Int, r: Int, pv: List[List[Int]], pb: List[List[Int]], mut cur_v: List[Int], mut cur_b: List[Int],
              mut out_v: List[List[Int]], mut out_b: List[List[Int]]):
    """Every shortest path from local atom x back to the root r over the parent lists (pv: the parent atoms, pb: the
    bonds to them, in discovery order), each as its atoms (x .. excluding r) and its bonds, appended in parent order
    (so the enumeration is a pure function of the graph); stops at _RC_PATH_CAP paths."""
    if len(out_v) >= _RC_PATH_CAP:
        return
    if x == r:
        out_v.append(cur_v.copy())
        out_b.append(cur_b.copy())
        return
    cur_v.append(x)
    for i in range(len(pv[x])):  # small-loop(the atom's shortest-path parents)
        cur_b.append(pb[x][i])
        _rc_paths(pv[x][i], r, pv, pb, cur_v, cur_b, out_v, out_b)
        _ = cur_b.pop()
    _ = cur_v.pop()


def _rc_disjoint(a: List[Int], b: List[Int]) -> Bool:
    """Whether two paths' atoms (the root excluded) share none."""
    for i in range(len(a)):
        for j in range(len(b)):
            if a[i] == b[j]:
                return False
    return True


def _rc_reduce(mut bits: List[UInt64], basis: List[List[UInt64]], pivots: List[Int]) -> Int:
    """bits reduced over GF(2) by the basis rows (each with its pivot, the lowest set bit, rows in insertion order
    and each reduced by the earlier ones): the lowest set bit left, or -1 when bits is in the span."""
    for i in range(len(basis)):
        var pw = pivots[i] // 64
        if (bits[pw] >> UInt64(pivots[i] % 64)) & UInt64(1) != UInt64(0):
            for k in range(len(bits)):
                bits[k] = bits[k] ^ basis[i][k]
    for k in range(len(bits)):
        if bits[k] != UInt64(0):
            var low = 0
            while (bits[k] >> UInt64(low)) & UInt64(1) == UInt64(0):
                low += 1
            return k * 64 + low
    return -1


def _relevant_cycles(g: IP, w: IP, l: GL, a0: Int, a1: Int, b0: Int, b1: Int) -> List[List[Int]]:
    """The relevant cycles of molecule's ring bonds (Vismara, "Union of all the minimum cycle bases of a graph",
    Electron. J. Combin. 4 (1997)), each as its bond ids: the cycles that are not a GF(2) sum of shorter cycles, the
    union of every minimum cycle basis. This is RDKit's ring set: MolOps::symmetrizeSSSR answers
    RingInfo::atomRelevantCycles (RingDecomposerLib's relevant cycles; Code/GraphMol/FindRings.cpp, the default
    since the legacy Figueras route became opt-in), which its sanitisation stores and setAromaticity reads.
    Vismara's construction: for each root r (atoms in index order), a breadth-first search over ring bonds among the
    atoms of lower index than r and r itself gives each atom its distance and ALL its shortest-path parents; a
    prototype cycle has r as its highest atom: odd, a bond (y, z) with d(y) = d(z) joined to two shortest paths to r
    that share only r; even, an atom p with two neighbours y < z at d(p) - 1, the same. Prototypes sorted by length
    are reduced over GF(2) against every strictly shorter prototype: an independent one is relevant, and with it
    every cycle of its family (every pair of shortest paths of the same r, y, z or p that share only r; they differ
    by shorter cycles). Answered sorted by length, then by their sorted bond ids (RDKit's ring order is
    RingDecomposerLib's; the perception reads the order only through an atom's first ring, its smallest here)."""
    var n = a1 - a0
    var nbw = max((b1 - b0 + 63) // 64, 1)
    var fam_len = List[Int]()
    var fam_bits = List[List[UInt64]]()
    var fam_cycles = List[List[List[Int]]]()
    var dist = List[Int](length=n, fill=-1)
    for r in range(n):  # the roots, ascending
        var has_ring = False
        for k in range(Int(w[unsafe_offset=l.nlo() + a0 + r]), Int(w[unsafe_offset=l.nhi() + a0 + r])):  # small-loop(degree <= MAX_DEGREE)
            if Int(w[unsafe_offset=l.rbond() + Int(w[unsafe_offset=l.nbond() + k])]) != 0:
                has_ring = True
        if not has_ring:
            continue
        # the search over ring bonds among the atoms up to r: distances and every shortest-path parent
        for i in range(n):
            dist[i] = -1
        var pv = List[List[Int]](capacity=n)
        var pb = List[List[Int]](capacity=n)
        for _ in range(n):
            pv.append(List[Int]())
            pb.append(List[Int]())
        var queue: List[Int] = [r]
        dist[r] = 0
        var head = 0
        while head < len(queue):  # data-loop: the breadth-first search over atoms up to r
            var x = queue[head]
            head += 1
            for k in range(Int(w[unsafe_offset=l.nlo() + a0 + x]), Int(w[unsafe_offset=l.nhi() + a0 + x])):  # small-loop(degree <= MAX_DEGREE)
                var f = Int(w[unsafe_offset=l.nbond() + k])
                if Int(w[unsafe_offset=l.rbond() + f]) == 0:
                    continue
                var y = Int(w[unsafe_offset=l.natom() + k]) - a0
                if y > r:
                    continue
                if dist[y] < 0:
                    dist[y] = dist[x] + 1
                    queue.append(y)
                if dist[y] == dist[x] + 1:
                    pv[y].append(x)
                    pb[y].append(f)
        # the prototypes of this root: [y, z, closing bond(s)], odd ones (a bond y - z, y < z, at equal distance)
        # then even ones (an atom q with two parents y < z)
        var ends = List[List[Int]]()
        var lens = List[Int]()
        for y in range(r):
            if dist[y] <= 0:
                continue
            for k in range(Int(w[unsafe_offset=l.nlo() + a0 + y]), Int(w[unsafe_offset=l.nhi() + a0 + y])):  # small-loop(degree <= MAX_DEGREE)
                var f = Int(w[unsafe_offset=l.nbond() + k])
                var z = Int(w[unsafe_offset=l.natom() + k]) - a0
                if Int(w[unsafe_offset=l.rbond() + f]) == 0 or z <= y or z > r or dist[z] != dist[y]:
                    continue
                var e1: List[Int] = [y, z, f]
                ends.append(e1^)
                lens.append(2 * dist[y] + 1)
        for q in range(r):
            if dist[q] <= 1:
                continue
            for i in range(len(pv[q])):
                for j in range(i + 1, len(pv[q])):
                    var y = pv[q][i]
                    var z = pv[q][j]
                    var e2: List[Int] = [min(y, z), max(y, z), pb[q][i], pb[q][j]]
                    ends.append(e2^)
                    lens.append(2 * dist[q])
        # each prototype's family: every pair of shortest paths to its two ends that share only r
        for t in range(len(ends)):
            var yv = List[List[Int]]()
            var yb = List[List[Int]]()
            var zv = List[List[Int]]()
            var zb = List[List[Int]]()
            var cv = List[Int]()
            var cb = List[Int]()
            _rc_paths(ends[t][0], r, pv, pb, cv, cb, yv, yb)
            _rc_paths(ends[t][1], r, pv, pb, cv, cb, zv, zb)
            var members = List[List[Int]]()
            for i in range(len(yv)):
                for j in range(len(zv)):
                    if not _rc_disjoint(yv[i], zv[j]):
                        continue
                    var cyc = List[Int]()
                    for k in range(len(yb[i])):
                        cyc.append(yb[i][k])
                    for k in range(len(zb[j])):
                        cyc.append(zb[j][k])
                    for k in range(2, len(ends[t])):
                        cyc.append(ends[t][k])
                    members.append(cyc^)
            if len(members) == 0:
                continue  # no two paths share only r: no cycle here
            var bits = List[UInt64](length=nbw, fill=UInt64(0))
            for k in range(len(members[0])):
                var e = members[0][k] - b0
                bits[e // 64] = bits[e // 64] | (UInt64(1) << UInt64(e % 64))
            fam_len.append(lens[t])
            fam_bits.append(bits^)
            fam_cycles.append(members^)
    # by length: a family is relevant when its prototype is independent of every strictly shorter prototype
    var order = List[Int]()
    for t in range(len(fam_len)):
        order.append(t)
    for i in range(1, len(order)):  # insertion sort by (length, index): stable, a pure function of the graph
        var cur = order[i]
        var j = i - 1
        while j >= 0 and fam_len[order[j]] > fam_len[cur]:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = cur
    var basis = List[List[UInt64]]()
    var pivots = List[Int]()
    var found = List[List[Int]]()
    var i = 0
    while i < len(order):  # data-loop: the length classes, shortest first
        var length = fam_len[order[i]]
        var hi = i
        while hi < len(order) and fam_len[order[hi]] == length:
            hi += 1
        for t in range(i, hi):  # this class against the shorter ones only
            var bits = fam_bits[order[t]].copy()
            if _rc_reduce(bits, basis, pivots) >= 0:
                for c in range(len(fam_cycles[order[t]])):
                    found.append(fam_cycles[order[t]][c].copy())
        for t in range(i, hi):  # then the class joins the basis
            var bits = fam_bits[order[t]].copy()
            var pivot = _rc_reduce(bits, basis, pivots)
            if pivot >= 0:
                basis.append(bits^)
                pivots.append(pivot)
        i = hi
    # each cycle once (its sorted bonds), sorted by length then bonds
    var keyed = List[List[Int]]()
    for c in range(len(found)):
        var ring = found[c].copy()
        sort_ints(ring)
        var dup = False
        for k in range(len(keyed)):
            if not _ring_less(keyed[k], ring) and not _ring_less(ring, keyed[k]):
                dup = True
                break
        if not dup:
            keyed.append(ring^)
    for x in range(1, len(keyed)):  # insertion sort by (length, bonds)
        var j = x
        while j > 0 and _ring_less(keyed[j], keyed[j - 1]):
            var tmp = keyed[j].copy()
            keyed[j] = keyed[j - 1].copy()
            keyed[j - 1] = tmp^
            j -= 1
    return keyed^


def _ring_less(a: List[Int], b: List[Int]) -> Bool:
    """Shorter first, then the sorted bond ids lexicographically."""
    if len(a) != len(b):
        return len(a) < len(b)
    for i in range(len(a)):
        if a[i] != b[i]:
            return a[i] < b[i]
    return False


def _shared_bonds(a: List[Int], b: List[Int]) -> Int:
    """The bonds two rings share."""
    var n = 0
    for i in range(len(a)):
        for j in range(len(b)):
            if a[i] == b[j]:
                n += 1
    return n


def _subset_fused(ids: List[Int], shared: List[Int], nr: Int) -> Bool:
    """RDKit's areRingsFused on a subset of the candidate rings (ids): every ring reached from the first through
    rings sharing exactly one bond (`shared`, nr x nr over the candidate rings)."""
    var k = len(ids)
    var reached = List[Bool](length=k, fill=False)
    reached[0] = True
    var count = 1
    var grew = True
    while grew and count < k:  # data-loop: at most k passes, each reaching one more ring or ending
        grew = False
        for i in range(k):  # small-loop(the subset's rings, at most 6)
            if reached[i]:
                continue
            for j in range(k):  # small-loop(the subset's rings, at most 6)
                if reached[j] and shared[ids[i] * nr + ids[j]] == 1:
                    reached[i] = True
                    count += 1
                    grew = True
                    break
    return count == k


def aromaticity_item(m: Int, g: IP, w: IP, l: GL):
    """RDKit's sanitisation perceives aromaticity: a ring written in Kekule form (C1=CC=NC=C1) is read as the
    aromatic ring it is (c1ccncc1), so every descriptor, fingerprint and graph record of the two spellings agree.
    After `implicit_h_item` (the hydrogens come from the bonds as written, as RDKit's). The model is RDKit's default,
    whole (the section comment above). Host only (the reader's column); integers only; the result is a pure function
    of the molecule's own graph."""
    var b0 = Int(g[unsafe_offset=l.bond_ptr() + m])
    var b1 = Int(g[unsafe_offset=l.bond_ptr() + m + 1])
    var a0 = Int(g[unsafe_offset=l.atom_ptr() + m])
    var a1 = Int(g[unsafe_offset=l.atom_ptr() + m + 1])
    var n = a1 - a0
    # the common case first: no ring bond between two possible candidates (the donor before the macrocycle rule,
    # which only removes candidates) leaves nothing to perceive; a molecule without ring bonds reads nothing more
    var pre = List[Int](length=n, fill=0)  # 0 not looked at, 1 possible candidate, 2 not
    var any_pair = False
    for e in range(b0, b1):  # the molecule's bonds
        if Int(w[unsafe_offset=l.rbond() + e]) == 0:
            continue
        var both = True
        for end in range(2):  # small-loop(the two ends of a bond)
            var a = Int(g[unsafe_offset=l.bb() + e]) if end == 0 else Int(g[unsafe_offset=l.be() + e])
            if pre[a - a0] == 0:
                pre[a - a0] = 1 if _candidate(g, w, l, a, _donor(g, w, l, a)) else 2
            if pre[a - a0] != 1:
                both = False
        if both:
            any_pair = True
    if not any_pair:
        return
    # the rings: RDKit's symmetrised SSSR, the relevant cycles (`_relevant_cycles`), shortest first
    var rings = _relevant_cycles(g, w, l, a0, a1, b0, b1)
    # donors and candidates at each atom's first ring (aromaticityHelper); the candidate rings
    var edon = List[Int](length=n, fill=_DON_NONE)
    var cand = List[Bool](length=n, fill=False)
    var seen = List[Bool](length=n, fill=False)
    var members = List[Int]()  # the candidate rings' ids, ascending
    for r in range(len(rings)):
        var size = len(rings[r])
        var all_cand = True
        for i in range(size):
            for end in range(2):  # small-loop(the two ends of a bond)
                var a = Int(g[unsafe_offset=l.bb() + rings[r][i]]) if end == 0 else Int(g[unsafe_offset=l.be() + rings[r][i]])
                if seen[a - a0]:
                    if not cand[a - a0]:
                        all_cand = False
                    continue
                seen[a - a0] = True
                var d = _donor(g, w, l, a)
                var z = Int(g[unsafe_offset=l.z() + a])
                if (d == _DON_TWO and size >= 9 and (z == 8 or z == 16) and Int(g[unsafe_offset=l.chg() + a]) == 0
                        and Int(w[unsafe_offset=l.nhi() + a]) - Int(w[unsafe_offset=l.nlo() + a]) + Int(g[unsafe_offset=l.hs() + a]) == 2):
                    # RDKit: the ether or thioether bridge of a macrocycle (ring of 9 or more, degree 2, uncharged,
                    # no multiple bond) gives no electrons
                    var plain = True
                    for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(its two bonds)
                        var t = Int(g[unsafe_offset=l.bt() + Int(w[unsafe_offset=l.nbond() + k])])
                        if t == BOND_DOUBLE or t == BOND_TRIPLE:
                            plain = False
                    if plain:
                        d = _DON_NONE
                edon[a - a0] = d
                cand[a - a0] = _candidate(g, w, l, a, d)
                if not cand[a - a0]:
                    all_cand = False
        if all_cand and Int(g[unsafe_offset=l.z() + Int(g[unsafe_offset=l.bb() + rings[r][0]])]) == 0:
            # a wildcard: a ring of nothing else is not aromatic, whatever they stand for
            all_cand = False
            for i in range(size):
                if (Int(g[unsafe_offset=l.z() + Int(g[unsafe_offset=l.bb() + rings[r][i]])]) != 0
                        or Int(g[unsafe_offset=l.z() + Int(g[unsafe_offset=l.be() + rings[r][i]])]) != 0):
                    all_cand = True
        if all_cand:
            members.append(r)
    var nr = len(members)
    if nr == 0:
        return
    var shared = List[Int](length=nr * nr, fill=0)
    for i in range(nr):
        for j in range(i + 1, nr):
            var s = _shared_bonds(rings[members[i]], rings[members[j]])
            shared[i * nr + j] = s
            shared[j * nr + i] = s
    # the fused systems: rings of at most 24 bonds sharing exactly one bond are linked; union-find (root: lowest id)
    var root = List[Int](length=nr, fill=0)
    for i in range(nr):
        root[i] = i
    for i in range(nr):
        if len(rings[members[i]]) > 24:
            continue
        for j in range(i):
            if len(rings[members[j]]) > 24 or shared[i * nr + j] != 1:
                continue
            var ri = i
            while root[ri] != ri:
                ri = root[ri]
            var rj = j
            while root[rj] != rj:
                rj = root[rj]
            if ri != rj:
                root[max(ri, rj)] = min(ri, rj)
    var acount = List[Int](length=n, fill=0)
    var bcount = List[Int](length=b1 - b0, fill=0)
    var done = List[Bool](length=b1 - b0, fill=False)
    for sys_root in range(nr):
        var members_of = List[Int]()  # the system's candidate rings (indices into members), ascending
        for i in range(nr):
            var ri = i
            while root[ri] != ri:
                ri = root[ri]
            if ri == sys_root:
                members_of.append(i)
        var ns = len(members_of)
        if ns == 0:
            continue
        var ring_bonds = 0  # the system's distinct bonds
        for i in range(ns):
            var ri = members[members_of[i]]
            for j in range(len(rings[ri])):
                var e = rings[ri][j]
                if bcount[e - b0] == 0:
                    ring_bonds += 1
                bcount[e - b0] = 1
        for i in range(ns):
            var ri = members[members_of[i]]
            for j in range(len(rings[ri])):
                bcount[rings[ri][j] - b0] = 0
        var done_count = 0
        var cur = 0
        while True:  # data-loop: the subset sizes of one fused system (at most 6)
            if cur == 2 and ns > 300:  # RDKit's guard: no subset past pairs in a system of more than 300 rings
                break
            cur += 1
            if cur > min(ns, 6) or done_count >= ring_bonds:
                break
            var comb = List[Int](length=cur, fill=0)
            for i in range(cur):  # small-loop(at most 6)
                comb[i] = i
            var ids = List[Int](length=cur, fill=0)
            while True:  # data-loop: the subsets of this size, in lexicographic order
                for i in range(cur):  # small-loop(the subset's rings, at most 6)
                    ids[i] = members_of[comb[i]]
                if cur == 1 or _subset_fused(ids, shared, nr):
                    # the atoms in one or two of the subset's rings: an atom is met twice per ring it is in (its two
                    # bonds of that ring), so a count of 2 or 4; their electrons, each atom once (its counter
                    # cleared at its first meeting)
                    for i in range(cur):  # small-loop(the subset's rings, at most 6)
                        var ri = members[ids[i]]
                        for j in range(len(rings[ri])):
                            var e = rings[ri][j]
                            acount[Int(g[unsafe_offset=l.bb() + e]) - a0] += 1
                            acount[Int(g[unsafe_offset=l.be() + e]) - a0] += 1
                    var electrons = 0
                    for i in range(cur):  # small-loop(the subset's rings, at most 6)
                        var ri = members[ids[i]]
                        for j in range(len(rings[ri])):
                            var e = rings[ri][j]
                            for end in range(2):  # small-loop(the two ends of a bond)
                                var a = Int(g[unsafe_offset=l.bb() + e]) if end == 0 else Int(g[unsafe_offset=l.be() + e])
                                var c = acount[a - a0]
                                if c > 0:
                                    if c == 2 or c == 4:
                                        electrons += max(edon[a - a0], 0)
                                    acount[a - a0] = 0
                    # the least and the most electrons: they differ by the wildcards' (_DON_ANY); applyHuckel: a most
                    # of 2, or one of at least 6 with some 4 n + 2 between the two
                    var least = electrons % _DON_ANY
                    var most = least + 2 * (electrons // _DON_ANY)
                    if most == 2 or (most >= 6 and most - (most - 2) % 4 >= least):
                        # markAtomsBondsArom: the bonds in exactly one of the subset's rings
                        for i in range(cur):  # small-loop(the subset's rings, at most 6)
                            var ri = members[ids[i]]
                            for j in range(len(rings[ri])):
                                bcount[rings[ri][j] - b0] += 1
                        for i in range(cur):  # small-loop(the subset's rings, at most 6)
                            var ri = members[ids[i]]
                            for j in range(len(rings[ri])):
                                var e = rings[ri][j]
                                if bcount[e - b0] == 1:
                                    var t = Int(g[unsafe_offset=l.bt() + e])
                                    if t == BOND_SINGLE or t == BOND_DOUBLE:
                                        g[unsafe_offset=l.bt() + e] = Int32(BOND_AROMATIC)
                                        g[unsafe_offset=l.arom() + Int(g[unsafe_offset=l.bb() + e])] = Int32(1)
                                        g[unsafe_offset=l.arom() + Int(g[unsafe_offset=l.be() + e])] = Int32(1)
                                    if not done[e - b0]:
                                        done[e - b0] = True
                                        done_count += 1
                        for i in range(cur):  # small-loop(the subset's rings, at most 6)
                            var ri = members[ids[i]]
                            for j in range(len(rings[ri])):
                                bcount[rings[ri][j] - b0] = 0
                # the next combination of cur out of ns (lexicographic); none left ends this size
                var p = cur - 1
                while p >= 0 and comb[p] == ns - cur + p:
                    p -= 1
                if p < 0:
                    break
                comb[p] += 1
                for i in range(p + 1, cur):  # small-loop(at most 6)
                    comb[i] = comb[i - 1] + 1
