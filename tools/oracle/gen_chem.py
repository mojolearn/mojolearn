#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the chemistry family (lane oracle-G4c, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_chem.py [--write]

Without --write it reports whether the files differ from what it would write (exit 1 when one does); with --write
it rewrites them. No RDKit is in the oracle environment, so the reference is the molecules' DOCUMENTED molecular
formulas (PubChem's, written below by hand with each name) and float64 arithmetic over them: the element counts
(hydrogens included), the average molecular weight from the IUPAC conventional atomic weights RDKit's periodic table
carries, the heavy-atom weight, the heavy-atom and heteroatom counts, the ring count (the cyclomatic number, which
is RDKit's SSSR ring count for these molecules) and the valence-electron count (sum of outer electrons minus the
total formal charge). An isotope-labelled atom weighs its isotope's atomic mass (AME2020), as RDKit's
Atom.GetMass() does; an H atom RDKit's RemoveHs keeps ([2H], [H][H]) is on the heavy side of HeavyAtomMolWt.

One case per molecule. Input slot 0: the SMILES bytes, each as a float32 value (stride 0). Output slot 0: the 13
element counts in the product's slot order (H, B, C, N, O, F, Si, P, S, Cl, Se, Br, I), exact. Output slot 1: MolWt
and HeavyAtomMolWt. Output slot 2: HeavyAtomCount, NumHeteroatoms, RingCount, NumValenceElectrons, exact. The
check is checks/native_tests/oracle_chem.mojo (it also holds the invariants that need no reference).
"""
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_chem.py --write"
SLOTS = ("H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I")
# IUPAC conventional atomic weights, the values of RDKit's periodic table (and of chem/graph.mojo elem_weight)
WEIGHT = dict(H=1.008, B=10.812, C=12.011, N=14.007, O=15.999, F=18.998, Si=28.086, P=30.974, S=32.067,
              Cl=35.453, Se=78.971, Br=79.904, I=126.904)
OUTER = dict(H=1, B=3, C=4, N=5, O=6, F=7, Si=4, P=5, S=6, Cl=7, Se=6, Br=7, I=7)
# AME2020 atomic masses of the labels used below
ISOTOPE = {("C", 13): 13.00335483507, ("H", 2): 2.01410177812, ("O", 18): 17.99915961286, ("N", 15): 15.00010889888}

# (name, SMILES, documented formula, total formal charge, ring count, labelled atoms [(element, A)], kept H atoms)
MOLECULES = (
    ("methane", "C", "CH4", 0, 0, (), 0),
    ("ethanol", "CCO", "C2H6O", 0, 0, (), 0),
    ("benzene", "c1ccccc1", "C6H6", 0, 1, (), 0),
    ("pyridine", "c1ccncc1", "C5H5N", 0, 1, (), 0),
    ("pyrrole", "c1cc[nH]c1", "C4H5N", 0, 1, (), 0),
    ("thiophene", "c1ccsc1", "C4H4S", 0, 1, (), 0),
    ("furan", "c1ccoc1", "C4H4O", 0, 1, (), 0),
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O", "C9H8O4", 0, 1, (), 0),
    ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "C8H10N4O2", 0, 2, (), 0),
    ("paracetamol", "CC(=O)Nc1ccc(O)cc1", "C8H9NO2", 0, 1, (), 0),
    ("ibuprofen", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "C13H18O2", 0, 1, (), 0),
    ("naphthalene", "c1ccc2ccccc2c1", "C10H8", 0, 2, (), 0),
    ("glycine", "NCC(=O)O", "C2H5NO2", 0, 0, (), 0),
    ("dimethyl sulfoxide", "CS(C)=O", "C2H6OS", 0, 0, (), 0),
    ("phosphoric acid", "OP(=O)(O)O", "H3O4P", 0, 0, (), 0),
    ("sulfuric acid", "OS(=O)(=O)O", "H2O4S", 0, 0, (), 0),
    ("chloroform", "ClC(Cl)Cl", "CHCl3", 0, 0, (), 0),
    ("bromobenzene", "Brc1ccccc1", "C6H5Br", 0, 1, (), 0),
    ("iodomethane", "CI", "CH3I", 0, 0, (), 0),
    ("trifluoroacetic acid", "OC(=O)C(F)(F)F", "C2HF3O2", 0, 0, (), 0),
    ("tetramethylsilane", "C[Si](C)(C)C", "C4H12Si", 0, 0, (), 0),
    ("trimethyl borate", "COB(OC)OC", "C3H9BO3", 0, 0, (), 0),
    ("dimethyl selenide", "C[Se]C", "C2H6Se", 0, 0, (), 0),
    ("ammonium chloride", "[NH4+].[Cl-]", "H4ClN", 0, 0, (), 0),
    ("nitrobenzene", "O=[N+]([O-])c1ccccc1", "C6H5NO2", 0, 1, (), 0),
    ("acetonitrile", "CC#N", "C2H3N", 0, 0, (), 0),
    ("acetate", "CC(=O)[O-]", "C2H3O2", -1, 0, (), 0),
    ("cubane", "C12C3C4C1C5C2C3C45", "C8H8", 0, 5, (), 0),
    ("adamantane", "C1C2CC3CC1CC(C2)C3", "C10H16", 0, 3, (), 0),
    ("glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "C6H12O6", 0, 1, (), 0),
    ("methane-13C", "[13CH4]", "CH4", 0, 0, (("C", 13),), 0),
    ("methane-d4", "[2H]C([2H])([2H])[2H]", "CH4", 0, 0, (("H", 2),) * 4, 0),
    ("methane, explicit H atoms", "[H]C([H])([H])[H]", "CH4", 0, 0, (), 0),
    ("hydrogen", "[H][H]", "H2", 0, 0, (), 2),
    ("water-18O", "[18OH2]", "H2O", 0, 0, (("O", 18),), 0),
    ("glycine-15N", "[15NH2]CC(=O)O", "C2H5NO2", 0, 0, (("N", 15),), 0),
)


def formula(text):
    counts = dict.fromkeys(SLOTS, 0)
    for sym, n in re.findall(r"([A-Z][a-z]?)(\d*)", text):
        counts[sym] += int(n) if n else 1
    return counts


def expected(text, charge, labels, kept_h):
    """float64 MolWt, HeavyAtomMolWt, heavy count, heteroatoms, valence electrons of a documented formula."""
    counts = formula(text)
    plain = dict(counts)
    own_heavy = 0.0
    for sym, a in labels:
        plain[sym] -= 1
        own_heavy += ISOTOPE[(sym, a)]  # RDKit keeps a labelled atom, H included, as an atom
    plain["H"] -= kept_h
    own_heavy += kept_h * WEIGHT["H"]
    heavy_wt = sum(plain[s] * WEIGHT[s] for s in SLOTS if s != "H") + own_heavy
    # plain["H"] is now the hydrogens RemoveHs folds into heavy atoms: MolWt only
    wt = heavy_wt + plain["H"] * WEIGHT["H"]
    heavy = sum(counts[s] for s in SLOTS if s != "H")
    hetero = sum(counts[s] for s in SLOTS if s not in ("H", "C"))
    valence = sum(counts[s] * OUTER[s] for s in SLOTS) - charge
    return counts, wt, heavy_wt, heavy, hetero, valence


def gen_descriptors():
    f = Fixture("chem", "mojolearn.chem.molecular_descriptors",
                "documented molecular formulas (PubChem), float64 weights from the IUPAC conventional atomic weights "
                "(RDKit's periodic table) and AME2020 isotope masses; no RDKit in the oracle environment",
                "chem.molecular_descriptors([smiles]) columns MolWt HeavyAtomMolWt HeavyAtomCount NumHeteroatoms "
                "RingCount NumValenceElectrons, and the element counts of chem.read_smiles", REGEN)
    for name, smiles, text, charge, rings, labels, kept_h in MOLECULES:
        counts, wt, heavy_wt, heavy, hetero, valence = expected(text, charge, labels, kept_h)
        c = f.case(name.replace(" ", "_").replace(",", ""))
        c.items(1).op("DESCRIPTORS")
        c.input(np.frombuffer(smiles.encode(), dtype=np.uint8).astype(np.float32), 0)
        c.output([counts[s] for s in SLOTS], 0, 0.0, 0.0)
        c.output([wt, heavy_wt], 0, 1e-6, 0.0)
        c.output([heavy, hetero, rings, valence], 0, 0.0, 0.0)
        c.why(f"{name} ({text}): counts exact; the two weights are float32 sums of float32-rounded table weights "
              "(each rounded to 6e-8 relative, one rounded multiply-add per element), so 1e-6 relative")
    for bad, reason in (("C1CC", "never closed"), ("[Xx]", "not an element's symbol"), ("C[C@SP1](F)Cl", "tetrahedral")):
        c = f.case("refuse_" + re.sub(r"\W", "_", bad))
        c.items(1).op("DESCRIPTORS")
        c.input(np.frombuffer(bad.encode(), dtype=np.uint8).astype(np.float32), 0)
        c.outslot(13, 0).outslot(2, 0).outslot(4, 0)
        c.refuse(reason)
    return f


def main():
    write = main_args(sys.argv[1:])
    differ = write_family("chem", [gen_descriptors()], write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
