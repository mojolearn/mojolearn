# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE CHEM FAMILY'S LANES (release family `chem`; lane nf-chem, 2026-12-01; RECORD OWED at the release).
#
# tools/identity_break.py executes this file in its own namespace after `functions` (fragments load in id order),
# so the `_functions_*` helpers defined there exist. Every lane here loads the chem bindings (`_mojolearn_chem_host`,
# and `_mojolearn_chem` on a GPU) and, through the fingerprint admission the clustering shares, nothing that runs
# another family's operation, so a chem change re-records only these lanes (bindings/lane_tests/chem.json).
# The fingerprints and descriptors have a GPU route (chem/chem_dev.mojo, the same items as the host column): their
# lanes record both sides and the GPU column must equal the CPU column word for word. read_smiles, Butina and MaxMin
# run on the host cores of every installation: their lanes are one-sided, missing their GPU side.
# Fixtures are light: 75 molecules (a fixed list of 25 written three times, so ties and repeats are certain), each
# code path once.

_CHEM_SMILES = (
    "CCO", "c1ccccc1", "c1ccncc1", "CC(=O)O", "CC(N)=O", "CCCC", "C1CCCCC1", "CC(=O)Oc1ccccc1C(=O)O",
    "[NH4+].[Cl-]", "[H]C([H])([H])O", "C1CC1C", "c1ccc2ccccc2c1", "O=[N+]([O-])c1ccccc1", "FC(F)(F)C#N",
    "CCN(CC)CC", "c1cc[nH]c1", "S1C=CC=C1", "CC(C)(C)c1ccc(O)cc1", "OC1CCOC1", "N#Cc1ccccc1Br", "C=CC=O",
    "CSC", "P(=O)(O)(O)O", "[13CH3]/C=C/C(=O)[O-] acrylate title", "c1ccccc1c1ccccc1",
)


def _chem_fixture():
    return list(_CHEM_SMILES) * 3


@lane("chem-read")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.chem.read_smiles (lane nf-chem, 2026-12-01; RECORD OWED): the 75-molecule fixture (aromatic and
    charged atoms, bracket hydrogens and isotopes, directional bonds, ring closures, a two-component molecule, a
    title, biphenyl written without its junction bond); the part digests every array of the graph record, and a
    second part reads one string (the scalar input path; lane cov-nf-d). read_smiles runs on the host cores of every
    installation (text input conversion, before any device work): the lane is one-sided (below)."""
    import mojolearn.chem as chem
    g = chem.read_smiles(_chem_fixture())
    one = chem.read_smiles("CC(=O)Oc1ccccc1C(=O)O")
    return _functions_resident(ml, "read_smiles", lambda p: dict(graph=_functions_d(dict(vars(g))),
                                                                 one=_functions_d(dict(vars(one)))), form="scalar")


@lane("chem-morgan")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.chem.morgan_fingerprint (lane nf-chem, 2026-12-01; RECORD OWED): the fixture's bits at radius 2
    over 2048 bits, its counts at radius 3 over 1024, with redundant environments, at radius 0, and from the graph
    record (the same molecules, read once)."""
    import mojolearn.chem as chem
    mols = _chem_fixture()
    g = chem.read_smiles(mols)
    return _functions_resident(ml, "morgan_fingerprint", lambda p: dict(
        bits=_functions_d(chem.morgan_fingerprint(mols)),
        counts=_functions_d(chem.morgan_fingerprint(mols, radius=3, fp_size=1024, count=True)),
        redundant=_functions_d(chem.morgan_fingerprint(mols, radius=3, fp_size=1024, count=True,
                                                       include_redundant_environments=True)),
        radius0=_functions_d(chem.morgan_fingerprint(mols, radius=0, fp_size=256)),
        graph=_functions_d(chem.morgan_fingerprint(g, fp_size=512))), form="scalar")


@lane("chem-paths")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.chem.path_fingerprint (lane nf-chem, 2026-12-01; RECORD OWED): the fixture's bits at the default
    1 .. 7 bonds over 2048 bits, its counts at 2 .. 5 bonds over 512, and from the graph record (lane cov-nf-d)."""
    import mojolearn.chem as chem
    mols = _chem_fixture()
    g = chem.read_smiles(mols)
    return _functions_resident(ml, "path_fingerprint", lambda p: dict(
        bits=_functions_d(chem.path_fingerprint(mols)),
        counts=_functions_d(chem.path_fingerprint(mols, min_path=2, max_path=5, fp_size=512, count=True)),
        graph=_functions_d(chem.path_fingerprint(g, max_path=4, fp_size=256))), form="scalar")


@lane("chem-descriptors")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.chem.molecular_descriptors (lane nf-chem, 2026-12-01; RECORD OWED): every column of the fixture,
    a selection in another order, every column from the graph record, and the column names DESCRIPTOR_NAMES as
    UTF-8 bytes (lane cov-nf-d)."""
    import mojolearn.chem as chem
    mols = _chem_fixture()
    g = chem.read_smiles(mols)
    names = np.frombuffer(",".join(chem.DESCRIPTOR_NAMES).encode(), dtype=np.uint8)
    return _functions_resident(ml, "molecular_descriptors", lambda p: dict(
        all=_functions_d(chem.molecular_descriptors(mols)),
        some=_functions_d(chem.molecular_descriptors(mols, names=["TPSA", "NumHAcceptors", "MolWt"])),
        graph=_functions_d(chem.molecular_descriptors(g)),
        names=_functions_d(names)), form="scalar")


@lane("chem-select")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.chem.butina_clustering and maxmin_pick (lane nf-chem, 2026-12-01; RECORD OWED): the fixture's
    Morgan bits (every molecule three times, so distance-0 ties are certain), Butina at two thresholds and on
    MinMax counts, MaxMin seeded and from first picks; the 'jaccard' spelling, MaxMin without a seed (the draw
    from seed 0) and on MinMax counts (lane cov-nf-d). Both run on the host cores of every installation (greedy,
    one decision after another; device='gpu' is refused by name): the lane is one-sided (below)."""
    import mojolearn.chem as chem
    mols = _chem_fixture()
    fps = chem.morgan_fingerprint(mols, fp_size=1024, device="cpu")
    counts = chem.morgan_fingerprint(mols, fp_size=256, count=True, device="cpu")
    return _functions_resident(ml, "butina_clustering", lambda p: dict(
        butina=_functions_d(chem.butina_clustering(fps, 0.35)),
        butina_wide=_functions_d(chem.butina_clustering(fps, 0.8)),
        butina_minmax=_functions_d(chem.butina_clustering(counts, 0.5, metric="minmax")),
        maxmin=_functions_d(chem.maxmin_pick(fps, 20, seed=11)),
        maxmin_first=_functions_d(chem.maxmin_pick(fps, 30, first_picks=[5, 40])),
        butina_jaccard=_functions_d(chem.butina_clustering(fps, 0.35, metric="jaccard")),
        maxmin_noseed=_functions_d(chem.maxmin_pick(fps, 10)),
        maxmin_minmax=_functions_d(chem.maxmin_pick(counts, 10, seed=3, metric="minmax"))), form="scalar")


_one_sided("chem-read", missing="gpu",
           reason="read_smiles reads text on the host cores (input conversion, before any device work)")
_one_sided("chem-select", missing="gpu",
           reason="butina_clustering and maxmin_pick are greedy and run on the host cores; device='gpu' is refused by name")
_batch_decl(_FUNCTIONS_BATCH_NA, "chem-read", "chem-morgan", "chem-paths", "chem-descriptors", "chem-select")
