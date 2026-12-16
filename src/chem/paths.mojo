# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Path fingerprints of the chem family (lane nf-chem, 2026-12-01): every simple linear path of `min_path` to
`max_path` bonds between heavy atoms, the Daylight / RDKit topological fingerprint with RDKit's
`branchedPaths=False`. One item per molecule, the same statements on the device and the host.

THE ENUMERATION: from each heavy atom s ascending, a depth-first walk over neighbours in ascending bond order
(chem/graph.mojo adjacency) that never revisits an atom of the current path, to depth `max_path`. A path is found
once from each end; it is EMITTED only from the end with the lower atom index (s < the last atom), so a count
vector counts every path once.
THE IDENTIFIER of a path of L bonds: the sequence (atom 0, bond 1, atom 1, ..., bond L, atom L) with atom terms
atomic number | aromatic << 8 and bond terms RDKit's bond type numbers, read forward or reversed, whichever is
lexicographically smaller (THE TIE RULE: a palindromic path reads forward; both readings are then the same words);
then hc (chem/morgan.mojo `hash_combine`) from L over that sequence. Unsigned 32-bit words, integers only.
THE BITS: as the Morgan fingerprint's (identifier % fp_size, numpy.packbits order, or a count per column).
"""
from x_neighbors.fp_cells import IP, BP
from chem.graph import GL, UP
from chem.morgan import hash_combine

#: The longest path read (RDKit's default max_path is 7). A path's atoms sit in per-thread arrays of this size + 1.
comptime PATH_MAX = 16


@always_inline
def _term(g: IP, l: GL, atoms: Array[Int32, PATH_MAX + 1], bonds: Array[Int32, PATH_MAX + 1], j: Int) -> UInt32:
    """Element j (0 .. 2L) of the forward sequence."""
    if j % 2 == 0:
        var a = Int(atoms[j // 2])
        return UInt32(Int(g[l.z() + a]) | (Int(g[l.arom() + a]) << 8))
    return UInt32(Int(g[l.bt() + Int(bonds[(j + 1) // 2])]))


@always_inline
def path_identifier(g: IP, l: GL, atoms: Array[Int32, PATH_MAX + 1], bonds: Array[Int32, PATH_MAX + 1],
                    depth: Int) -> UInt32:
    """The identifier of the path atoms[0 .. depth] (bonds[i] joins atoms[i - 1] and atoms[i])."""
    var last = 2 * depth
    var reverse = False
    for j in range(last + 1):  # small-loop(2 * PATH_MAX + 1)
        var f = _term(g, l, atoms, bonds, j)
        var r = _term(g, l, atoms, bonds, last - j)
        if f != r:
            reverse = r < f
            break
    var h = UInt32(depth)
    for j in range(last + 1):  # small-loop(2 * PATH_MAX + 1)
        h = hash_combine(h, _term(g, l, atoms, bonds, last - j if reverse else j))
    return h


@always_inline
def path_item(
    m: Int, g: IP, w: IP, l: GL, min_path: Int, max_path: Int, fp_size: Int, count: Int, bits: BP, counts: UP,
):
    """Molecule m's path fingerprint row (module docstring)."""
    var a0 = Int(g[l.atom_ptr() + m])
    var a1 = Int(g[l.atom_ptr() + m + 1])
    if count != 0:
        for f in range(fp_size):
            counts[m * fp_size + f] = 0
    else:
        for f in range(fp_size // 8):
            bits[m * (fp_size // 8) + f] = 0
    var atoms = Array[Int32, PATH_MAX + 1](fill=Int32(-1))
    var bonds = Array[Int32, PATH_MAX + 1](fill=Int32(-1))
    var cursor = Array[Int32, PATH_MAX + 1](fill=Int32(0))
    for s in range(a0, a1):
        if Int(g[l.z() + s]) == 1:
            continue
        var depth = 0
        atoms[0] = Int32(s)
        cursor[0] = w[l.nlo() + s]
        while depth >= 0:
            var u = Int(atoms[depth])
            var k = Int(cursor[depth])
            if depth == max_path or k >= Int(w[l.nhi() + u]):
                depth -= 1
                continue
            cursor[depth] = Int32(k + 1)
            var v = Int(w[l.natom() + k])
            if Int(g[l.z() + v]) == 1:
                continue
            var seen = False
            for i in range(depth + 1):  # small-loop(path length <= PATH_MAX)
                if Int(atoms[i]) == v:
                    seen = True
                    break
            if seen:
                continue
            depth += 1
            atoms[depth] = Int32(v)
            bonds[depth] = w[l.nbond() + k]
            cursor[depth] = w[l.nlo() + v]
            if depth >= min_path and s < v:
                var b = Int(path_identifier(g, l, atoms, bonds, depth) % UInt32(fp_size))
                if count != 0:
                    counts[m * fp_size + b] = counts[m * fp_size + b] + 1
                else:
                    var at = m * (fp_size // 8) + b // 8
                    bits[at] = bits[at] | (UInt8(0x80) >> UInt8(b % 8))
