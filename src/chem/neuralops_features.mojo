# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The molecular message-passing network's input features (`mojolearn.neuralops.mpnn`, lane nf-neural-ops,
2026-12-01): the atom and bond feature bodies over the chem family's batched molecular graph (chem/graph.mojo, the
record `mojolearn.chem.read_smiles` returns). Called through neuralops/no_body.mojo `no_step_point` by both columns,
one thread (or host element) per feature word. Integer reads, exact float32 small integers written: no rounding,
no decision on a float. No GPU import.

ATOM FEATURES (NO_ATOM_FEATURES = 16 words per atom, in this order):
  0 .. 12   one-hot of the element's slot in the chem family's table (`elem_slot`: H, B, C, N, O, F, Si, P, S, Cl,
            Se, Br, I); an unsupported element (refused by the door before RUN) would be all zeros
  13        is_aromatic (0 or 1)
  14        the formal charge
  15        the hydrogens the atom holds (`num_hs`)
The body reads the record's four int32 atom columns in place (uploaded once): atomic_num, formal_charge,
is_aromatic, num_hs (round 2: no packing on the host).

BOND FEATURES (NO_BOND_FEATURES = 4 words per directed edge): one-hot of single, double, triple, aromatic (RDKit's
BondType 1, 2, 3, 12). The plan writes each bond's type once per direction (the edge list holds both directions of
every bond, the forward edge first: edge e reads bond e for e < B, bond e - B above).
"""
from chem.graph import elem_slot, BOND_SINGLE, BOND_DOUBLE, BOND_TRIPLE, BOND_AROMATIC

comptime FeatPtr = MutPointer[Float32, MutAnyOrigin]
comptime FeatIPtr = MutPointer[Int32, MutAnyOrigin]

comptime NO_ATOM_ELEMENT_SLOTS = 13
comptime NO_ATOM_FEATURES = 16
comptime NO_BOND_FEATURES = 4


@always_inline
def no_atom_feature_point(i: Int, z: FeatIPtr, charge: FeatIPtr, arom: FeatIPtr, hs: FeatIPtr, dst: FeatPtr):
    """Word f of atom a's features (module docstring)."""
    var a = i // NO_ATOM_FEATURES
    var f = i - a * NO_ATOM_FEATURES
    var v = 0
    if f < NO_ATOM_ELEMENT_SLOTS:
        v = 1 if elem_slot(Int(z[unsafe_offset=a])) == f else 0
    elif f == NO_ATOM_ELEMENT_SLOTS:
        v = Int(arom[unsafe_offset=a])
    elif f == NO_ATOM_ELEMENT_SLOTS + 1:
        v = Int(charge[unsafe_offset=a])
    else:
        v = Int(hs[unsafe_offset=a])
    dst[unsafe_offset=i] = Float32(v)


@always_inline
def no_bond_feature_point(i: Int, q: FeatIPtr, dst: FeatPtr, bonds: Int):
    """Word f of directed edge e's features: 1 when its bond's type is the f-th of (single, double, triple,
    aromatic), else 0."""
    var e = i // NO_BOND_FEATURES
    var f = i - e * NO_BOND_FEATURES
    var t = Int(q[unsafe_offset=e if e < bonds else e - bonds])
    var slot = -1
    if t == BOND_SINGLE:
        slot = 0
    elif t == BOND_DOUBLE:
        slot = 1
    elif t == BOND_TRIPLE:
        slot = 2
    elif t == BOND_AROMATIC:
        slot = 3
    dst[unsafe_offset=i] = Float32(1) if slot == f else Float32(0)
