# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The SMILES reader of the chem family (lane nf-chem, 2026-12-01): OpenSMILES text into the packed graph of
chem/graph.mojo. Host column only: reading text is input conversion that runs before any device work (as a
tokenizer's does); it runs one molecule per task across the host's cores (chem/chem_host.mojo `op_read_smiles`).

WHAT IS READ: the organic subset (B C N O P S F Cl Br I and aromatic b c n o p s) with implicit hydrogens; bracket
atoms [isotope symbol chirality H-count charge :class] over H B C N O F Si P S Cl Se Br I (aromatic b c n o p s se);
bonds - = # : and the directional / \\ (read as single); branches; ring closures 0-9 and %nn with an optional bond on
either side; '.' between components. Text after the first space, tab or line break is the title and is ignored.
Chirality marks and atom classes are read and ignored (no stereo is kept). REFUSED BY NAME (the status codes below):
the quadruple bond '$', the wildcard '*', any other element, chirality forms other than @ / @@, a branch or ring
bond with no atom, unbalanced branches, unclosed rings, a ring bond whose two bond symbols differ, a ring closing
on its own atom, two bonds between one pair of atoms, branches nested deeper than SMILES_MAX_DEPTH.

TWO PASSES, THE SAME FUNCTION: `smiles_body(fill=False)` counts a molecule's atoms and bonds; the caller turns the
counts into offsets; `smiles_body(fill=True)` writes the atoms and bonds at those offsets. Then, per molecule, in
this order: `graph_check_item`, `prepare_item` (adjacency, ring bonds), `aromatic_fix_item` (an aromatic bond that
lies on no ring becomes single: the bond between two aromatic rings written without a symbol, as RDKit's
sanitisation leaves it) and `implicit_h_item` (the organic subset's hydrogens).

IMPLICIT HYDROGENS (OpenSMILES): an organic-subset atom takes the lowest normal valence at least its bond-order
sum (an aromatic bond counts 1) and fills it with hydrogens; an aromatic atom counts one more bond (its share of the
pi system) and uses its lowest normal valence only, so c in benzene has one H, n in pyridine and o / s in furan /
thiophene none. Normal valences: B 3; C 4; N 3, 5; O 2; P 3, 5; S 2, 4, 6; F Cl Br I 1. Above the highest: none.
An aromatic n with a hydrogen must be written [nH], as RDKit requires. No kekulisation is attempted: a ring marked
aromatic is taken as given.

Integers only; each molecule's words are a pure function of its own text.
"""
from x_neighbors.fp_cells import IP, BP
from chem.graph import (
    GL, BOND_SINGLE, BOND_DOUBLE, BOND_TRIPLE, BOND_AROMATIC, elem_supported,
)
from chem.scan import LP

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
comptime SM_QUADRUPLE = 15
comptime SM_WILDCARD = 16
comptime SM_DUPLICATE_BOND = 17
comptime SM_CHIRALITY = 18
comptime SM_LONG = 19


def smiles_status_text(code: Int) -> String:
    """The words of a read's status code."""
    if code == SM_UNEXPECTED:
        return "unexpected character"
    if code == SM_ELEMENT:
        return "unsupported element (supported: H B C N O F Si P S Cl Se Br I)"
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
    if code == SM_QUADRUPLE:
        return "quadruple bonds ('$') are not supported"
    if code == SM_WILDCARD:
        return "the wildcard atom '*' is not supported"
    if code == SM_DUPLICATE_BOND:
        return "two bonds join the same pair of atoms"
    if code == SM_CHIRALITY:
        return "only the chirality marks @ and @@ are read"
    if code == SM_LONG:
        return "the molecule has more than 2^31 - 1 atoms or bonds"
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
    """The bond type of a bond character, 0 when it is not one ('$' is refused by the caller)."""
    if c == 45 or c == 47 or c == 92:  # - / \
        return BOND_SINGLE
    if c == 61:  # =
        return BOND_DOUBLE
    if c == 35:  # #
        return BOND_TRIPLE
    if c == 58:  # :
        return BOND_AROMATIC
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


@always_inline
def _bracket_symbol(c: Int, n: Int) -> Int:
    """The element symbol at the start of a bracket atom: atomic number * 4 + aromatic * 2 + width - 1, 0 when none."""
    if c == 67 and n == 108:
        return 17 * 4 + 1  # Cl
    if c == 66 and n == 114:
        return 35 * 4 + 1  # Br
    if c == 83 and n == 105:
        return 14 * 4 + 1  # Si
    if c == 83 and n == 101:
        return 34 * 4 + 1  # Se
    if c == 115 and n == 101:
        return 34 * 4 + 2 + 1  # se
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
    return 0


@always_inline
def _at(text: BP, i: Int, end: Int) -> Int:
    """The byte at i, or 0 past the end."""
    if i >= end:
        return 0
    return Int(text[i])


@always_inline
def _fail(stat: IP, m: Int, code: Int, pos: Int, lo: Int) -> Int:
    stat[4 * m] = Int32(code)
    stat[4 * m + 1] = Int32(pos - lo)
    return code


def _add_bond(
    fill: Bool, g: IP, l: GL, atom_base: Int, bond_base: Int, nb: Int, u: Int, v: Int, sym: Int,
) -> Bool:
    """Bond nb of the molecule between its atoms u and v (local indices); `sym` 0 is the implicit bond: aromatic
    between two aromatic atoms, else single. False when the pair is already bonded (fill pass only)."""
    if not fill:
        return True
    var gu = atom_base + u
    var gv = atom_base + v
    for e in range(bond_base, bond_base + nb):
        var x = Int(g[l.bb() + e])
        var y = Int(g[l.be() + e])
        if (x == gu and y == gv) or (x == gv and y == gu):
            return False
    var t = sym
    if t == 0:
        t = BOND_AROMATIC if (Int(g[l.arom() + gu]) != 0 and Int(g[l.arom() + gv]) != 0) else BOND_SINGLE
    g[l.bb() + bond_base + nb] = Int32(gu)
    g[l.be() + bond_base + nb] = Int32(gv)
    g[l.bt() + bond_base + nb] = Int32(t)
    return True


def smiles_body(
    m: Int, text: BP, offs: LP, fill: Bool, g: IP, l: GL, stat: IP,
) -> Int:
    """Read molecule m: its text is bytes [offs[m], offs[m + 1]). Count pass (`fill` False): stat[4m + 2] and
    stat[4m + 3] get its atom and bond counts. Fill pass: the atoms at atom_ptr[m] on and the bonds at bond_ptr[m]
    on are written (num_hs -1 for an organic-subset atom, whose hydrogens `implicit_h_item` sets). Returns the
    status code; on a refusal stat[4m] is the code and stat[4m + 1] its byte position in the string."""
    var lo = Int(offs[m])
    var end = Int(offs[m + 1])
    stat[4 * m] = 0
    stat[4 * m + 1] = 0
    var atom_base = Int(g[l.atom_ptr() + m]) if fill else 0
    var bond_base = Int(g[l.bond_ptr() + m]) if fill else 0
    var stack = Array[Int32, SMILES_MAX_DEPTH](fill=Int32(-1))
    var ring_atom = Array[Int32, SMILES_RINGS](fill=Int32(-1))
    var ring_sym = Array[Int32, SMILES_RINGS](fill=Int32(0))
    var open_rings = 0
    var depth = 0
    var na = 0
    var nb = 0
    var prev = -1
    var pend = 0
    var have_pend = False
    var pos = lo
    while pos < end:
        var c = Int(text[pos])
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
        if c == 36:  # $
            return _fail(stat, m, SM_QUADRUPLE, pos, lo)
        if c == 42:  # *
            return _fail(stat, m, SM_WILDCARD, pos, lo)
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
                open_rings += 1
            else:
                var other = Int(ring_atom[r])
                if other == prev:
                    return _fail(stat, m, SM_RING_SELF, pos - 1, lo)
                var s1 = Int(ring_sym[r])
                if s1 != 0 and pend != 0 and s1 != pend:
                    return _fail(stat, m, SM_RING_MISMATCH, pos - 1, lo)
                var s = s1 if s1 != 0 else pend
                if not _add_bond(fill, g, l, atom_base, bond_base, nb, other, prev, s):
                    return _fail(stat, m, SM_DUPLICATE_BOND, pos - 1, lo)
                nb += 1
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
        if c == 91:  # [
            var p = pos + 1
            while p < end and _is_digit(Int(text[p])):
                iso = iso * 10 + (Int(text[p]) - 48)
                if iso > 999:
                    return _fail(stat, m, SM_BRACKET, p, lo)
                p += 1
            var code = _bracket_symbol(_at(text, p, end), _at(text, p + 1, end))
            if code == 0:
                return _fail(stat, m, SM_ELEMENT, p, lo)
            z = code // 4
            arom = (code // 2) % 2
            p += code % 2 + 1
            if _at(text, p, end) == 64:  # @
                p += 1
                if _at(text, p, end) == 64:
                    p += 1
                var after = _at(text, p, end)
                if after >= 65 and after <= 90 and after != 72:  # @TH1, @SP1, @AL1, @OH1: not read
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
                return _fail(stat, m, SM_UNEXPECTED, pos, lo)
            z = code // 4
            arom = (code // 2) % 2
            pos += code % 2 + 1
        if not elem_supported(z):
            return _fail(stat, m, SM_ELEMENT, pos - 1, lo)
        if fill:
            var ga = atom_base + na
            g[l.z() + ga] = Int32(z)
            g[l.chg() + ga] = Int32(chg)
            g[l.arom() + ga] = Int32(arom)
            g[l.hs() + ga] = Int32(hs)
            g[l.iso() + ga] = Int32(iso)
        if prev >= 0:
            if not _add_bond(fill, g, l, atom_base, bond_base, nb, prev, na, pend):
                return _fail(stat, m, SM_DUPLICATE_BOND, pos - 1, lo)
            nb += 1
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
    stat[4 * m + 2] = Int32(na)
    stat[4 * m + 3] = Int32(nb)
    return SM_OK


def aromatic_fix_item(m: Int, g: IP, w: IP, l: GL):
    """An aromatic bond of molecule m that lies on no ring becomes single (after `prepare_item`)."""
    for e in range(Int(g[l.bond_ptr() + m]), Int(g[l.bond_ptr() + m + 1])):
        if Int(g[l.bt() + e]) == BOND_AROMATIC and Int(w[l.rbond() + e]) == 0:
            g[l.bt() + e] = Int32(BOND_SINGLE)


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
    for a in range(Int(g[l.atom_ptr() + m]), Int(g[l.atom_ptr() + m + 1])):
        if Int(g[l.hs() + a]) >= 0:
            continue
        var s = 0
        for k in range(Int(w[l.nlo() + a]), Int(w[l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
            var t = Int(g[l.bt() + Int(w[l.nbond() + k])])
            if t == BOND_DOUBLE:
                s += 2
            elif t == BOND_TRIPLE:
                s += 3
            else:
                s += 1
        var z = Int(g[l.z() + a])
        var aromatic = Int(g[l.arom() + a]) != 0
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
        g[l.hs() + a] = Int32(h)
