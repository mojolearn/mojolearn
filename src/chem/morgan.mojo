# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Morgan (ECFP-style circular) fingerprints of the chem family (lane nf-chem, 2026-12-01), one item per molecule,
the same statements on the device (chem/chem_dev.mojo, one thread per molecule) and the host (chem/chem_host.mojo).

THE IDENTIFIERS (unsigned 32-bit words, wrapping arithmetic; integers only, so the bits are identical by
construction on every column):
  hc(seed, v) = seed ^ (v + 0x9E3779B9 + (seed << 6) + (seed >> 2))     (boost's hash_combine, as RDKit uses)
  radius 0, heavy atom a: hc over (atomic number, total degree = heavy degree + hydrogens, hydrogens, formal
      charge as its 32-bit two's-complement word, isotope (0 when none), then 1 when a is a ring atom), from 0.
  radius r >= 1: the pairs (bond type, neighbour's radius r - 1 identifier) of a's heavy neighbours, sorted
      ascending by (bond type, identifier) (insertion sort; an equal pair is equal in every field, so the order of
      equals moves no word), then hc from r - 1 over a's radius r - 1 identifier, then each pair's bond type and
      identifier. Bond types are RDKit's numbers (1, 2, 3, 12).
THE ENVIRONMENTS: atom a's radius r environment is the set of bonds within it (radius 0: none; radius r: its radius
r - 1 set, its bonds to heavy neighbours and their radius r - 1 sets), held as a bit set over the molecule's bonds.
Unless `include_redundant_environments`, an environment of radius r >= 1 is emitted only when its bond set is
non-empty and differs from every environment emitted before it, in the order (radius ascending, then atom index
ascending): THE TIE RULE when two atoms of one radius reach the same bond set is "the lower atom index is kept".
Every atom keeps iterating whatever was emitted. RDKit keeps the first of such atoms in its own sort order and stops
iterating some atoms, so the two may differ on molecules with symmetric environments; agreement with RDKit's bits
is not claimed (docs/families/chem.md).
THE HANDEDNESS (`CHIRAL`, include_chirality=True): a tetrahedral centre (chem/graph.mojo chirality) whose heavy
neighbours' pairs all differ at this radius adds one more word to its identifier, last: 1 when, seen from its first
pair, the others in ascending order and then its hydrogen or lone pair run anticlockwise, 2 when clockwise. The order
of the pairs is the molecule's own, so the word does not depend on how the molecule is written, and a molecule and its
mirror image differ in it. (RDKit adds a word from the centre's R / S label instead.)
THE BITS: identifier % fp_size; a bit vector sets bit (identifier % fp_size) in the packed row (numpy.packbits
order: bit b is byte b // 8, mask 0x80 >> (b % 8)); a count vector adds 1 to that column.

Workspace (UInt32): inv[2A] (radius r - 1 and r identifiers, by global atom), and per molecule m at offset boff[m]
the bit sets of every (radius, atom) followed by the emitted flags: (radius + 1) * atoms_m * (words_m + 1) words,
words_m = max(1, ceil(bonds_m / 32)) (`morgan_words_item`).
"""
from std.memory import bitcast
from x_neighbors.fp_cells import IP, BP
from chem.graph import GL, UP, MAX_DEGREE, total_h, heavy_degree
from chem.scan import LP


@always_inline
def hash_combine(seed: UInt32, v: UInt32) -> UInt32:
    """boost::hash_combine on 32-bit words: wraps, no float."""
    return seed ^ (v + UInt32(0x9E3779B9) + (seed << 6) + (seed >> 2))


@always_inline
def _w32(v: Int) -> UInt32:
    """A small signed integer's 32-bit two's-complement word."""
    return bitcast[DType.uint32](Int32(v))


@always_inline
def morgan_atom_invariant(g: IP, w: IP, l: GL, a: Int) -> UInt32:
    """The radius 0 identifier of heavy atom a (module docstring)."""
    var th = total_h(g, w, l, a)
    var h = UInt32(0)
    h = hash_combine(h, _w32(Int(g[unsafe_offset=l.z() + a])))
    h = hash_combine(h, _w32(heavy_degree(g, w, l, a) + th))
    h = hash_combine(h, _w32(th))
    h = hash_combine(h, _w32(Int(g[unsafe_offset=l.chg() + a])))
    h = hash_combine(h, _w32(Int(g[unsafe_offset=l.iso() + a])))
    if Int(w[unsafe_offset=l.ratom() + a]) != 0:
        h = hash_combine(h, UInt32(1))
    return h


@always_inline
def morgan_mol_words(g: IP, l: GL, m: Int) -> Int:
    """Bit-set words per (radius, atom) of molecule m."""
    var nb = Int(g[unsafe_offset=l.bond_ptr() + m + 1]) - Int(g[unsafe_offset=l.bond_ptr() + m])
    return max(1, (nb + 31) // 32)


@always_inline
def morgan_words_item(m: Int, g: IP, l: GL, radius: Int, cnt: LP):
    """cnt[m] = molecule m's workspace words (module docstring)."""
    var na = Int(g[unsafe_offset=l.atom_ptr() + m + 1]) - Int(g[unsafe_offset=l.atom_ptr() + m])
    cnt[unsafe_offset=m] = Int64((radius + 1) * na * (morgan_mol_words(g, l, m) + 1))


@always_inline
def _emit(id: UInt32, m: Int, fp_size: Int, count: Int, bits: BP, counts: UP):
    var b = Int(id % UInt32(fp_size))
    if count != 0:
        var at = m * fp_size + b
        counts[unsafe_offset=at] = counts[unsafe_offset=at] + 1
    else:
        var at = m * (fp_size // 8) + b // 8
        bits[unsafe_offset=at] = bits[unsafe_offset=at] | (UInt8(0x80) >> UInt8(b % 8))


@always_inline
def morgan_item[CHIRAL: Bool](
    m: Int, g: IP, w: IP, l: GL, radius: Int, fp_size: Int, count: Int, redundant: Int,
    inv: UP, ws: UP, boff: LP, bits: BP, counts: UP,
):
    """Molecule m's fingerprint row (module docstring). Writes only row m, its atoms' inv words and its own
    workspace slice."""
    var a0 = Int(g[unsafe_offset=l.atom_ptr() + m])
    var a1 = Int(g[unsafe_offset=l.atom_ptr() + m + 1])
    var b0 = Int(g[unsafe_offset=l.bond_ptr() + m])
    var na = a1 - a0
    var nw = morgan_mol_words(g, l, m)
    var base = Int(boff[unsafe_offset=m])
    var flags = base + (radius + 1) * na * nw
    if count != 0:
        for f in range(fp_size):
            counts[unsafe_offset=m * fp_size + f] = 0
    else:
        for f in range(fp_size // 8):
            bits[unsafe_offset=m * (fp_size // 8) + f] = 0
    # radius 0: every heavy atom's identifier is emitted; its bond set is empty
    for a in range(a0, a1):
        var set0 = base + (a - a0) * nw
        for k in range(nw):
            ws[unsafe_offset=set0 + k] = 0
        ws[unsafe_offset=flags + (a - a0)] = 0
        if Int(g[unsafe_offset=l.z() + a]) == 1:
            continue
        var h0 = morgan_atom_invariant(g, w, l, a)
        inv[unsafe_offset=a] = h0
        _emit(h0, m, fp_size, count, bits, counts)
        ws[unsafe_offset=flags + (a - a0)] = 1
    for r in range(1, radius + 1):
        var cur = ((r - 1) % 2) * l.a
        var nxt = (r % 2) * l.a
        # the radius r identifiers and bond sets of every heavy atom
        for a in range(a0, a1):
            var sr = base + (r * na + (a - a0)) * nw
            var sp = base + ((r - 1) * na + (a - a0)) * nw
            for k in range(nw):
                ws[unsafe_offset=sr + k] = ws[unsafe_offset=sp + k]
            ws[unsafe_offset=flags + r * na + (a - a0)] = 0
            if Int(g[unsafe_offset=l.z() + a]) == 1:
                continue
            var pt = Array[UInt32, MAX_DEGREE](fill=UInt32(0))
            var pv = Array[UInt32, MAX_DEGREE](fill=UInt32(0))
            var n = 0
            var swaps = 0  # CHIRAL: the exchanges from the bonds' order to the sorted pairs, then the hydrogen
            var h_atoms = 0
            for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
                var v = Int(w[unsafe_offset=l.natom() + k])
                if Int(g[unsafe_offset=l.z() + v]) == 1:
                    comptime if CHIRAL:
                        h_atoms += 1
                    continue
                comptime if CHIRAL:
                    swaps += h_atoms  # a hydrogen atom moves past every pair after it
                var e = Int(w[unsafe_offset=l.nbond() + k])
                var t = UInt32(Int(g[unsafe_offset=l.bt() + e]))
                var iv = inv[unsafe_offset=cur + v]
                # insertion by (bond type, identifier) ascending
                var s = n
                while s > 0 and (pt[s - 1] > t or (pt[s - 1] == t and pv[s - 1] > iv)):
                    pt[s] = pt[s - 1]
                    pv[s] = pv[s - 1]
                    s -= 1
                pt[s] = t
                pv[s] = iv
                comptime if CHIRAL:
                    swaps += n - s
                n += 1
                # the environment grows by the bond and the neighbour's radius r - 1 set
                var lb = e - b0
                ws[unsafe_offset=sr + lb // 32] = ws[unsafe_offset=sr + lb // 32] | (UInt32(1) << UInt32(lb % 32))
                var sv = base + ((r - 1) * na + (v - a0)) * nw
                for k2 in range(nw):
                    ws[unsafe_offset=sr + k2] = ws[unsafe_offset=sr + k2] | ws[unsafe_offset=sv + k2]
            var h = hash_combine(UInt32(r - 1), inv[unsafe_offset=cur + a])
            for i in range(n):  # small-loop(degree <= MAX_DEGREE)
                h = hash_combine(h, pt[i])
                h = hash_combine(h, pv[i])
            comptime if CHIRAL:
                var hand = Int(g[unsafe_offset=l.chi() + a])
                if hand != 0 and h_atoms + Int(g[unsafe_offset=l.hs() + a]) <= 1:
                    var distinct = True
                    for i in range(1, n):  # small-loop(degree <= MAX_DEGREE)
                        if pt[i] == pt[i - 1] and pv[i] == pv[i - 1]:
                            distinct = False
                    if distinct:
                        h = hash_combine(h, UInt32(1 + (hand - 1 + swaps) % 2))
            inv[unsafe_offset=nxt + a] = h
        # emission in atom order (the tie rule)
        for a in range(a0, a1):
            if Int(g[unsafe_offset=l.z() + a]) == 1:
                continue
            var sr = base + (r * na + (a - a0)) * nw
            var keep = True
            if redundant == 0:
                var empty = True
                for k in range(nw):
                    if ws[unsafe_offset=sr + k] != 0:
                        empty = False
                keep = not empty
                var s2 = 1
                while keep and s2 <= r:
                    for b in range(a0, a1):
                        if s2 == r and b >= a:
                            break
                        if ws[unsafe_offset=flags + s2 * na + (b - a0)] == 0:
                            continue
                        var so = base + (s2 * na + (b - a0)) * nw
                        var same = True
                        for k in range(nw):
                            if ws[unsafe_offset=sr + k] != ws[unsafe_offset=so + k]:
                                same = False
                                break
                        if same:
                            keep = False
                            break
                    s2 += 1
            if keep:
                ws[unsafe_offset=flags + r * na + (a - a0)] = 1
                _emit(inv[unsafe_offset=nxt + a], m, fp_size, count, bits, counts)
