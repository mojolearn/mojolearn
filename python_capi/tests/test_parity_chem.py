# SPDX-License-Identifier: Apache-2.0
"""mojolearn.chem at the Python boundary: what the old package's bindings/mojolearn/tests/test_chem_boundary.py (last
at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 2). The kernels' values (the reader's
atoms and refusals, the Morgan and path counts, Butina and MaxMin) are the native suite src/chem/checks/chem_suite.mojo
(src/checks/native_tests/chem_check.mojo); the conformance replay holds one case per function. Here what Python adds:
the returned objects, their dtypes and shapes, the option refusals with their exception classes, a record passed in
place of SMILES, and the Python types refused. Expected values are the old test's hand-derived literals.

The old test's comparison with the binding's own DESCRIPTOR_NAMES (`_chem_door`) was a mechanism of the old package
(gone with it); the constant is checked against the descriptor count here. PARALLEL PLAN: every test is independent
(`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

chem = ml.chem
GRAPH_FIELDS = ("atom_ptr", "atomic_num", "formal_charge", "is_aromatic", "num_hs", "isotope", "bond_ptr",
                "bond_begin", "bond_end", "bond_type")
ROWS = np.asarray([[0xF0], [0xE0], [0x0F], [0x07]], dtype=np.uint8)


def test_read_smiles_record():
    g = chem.read_smiles(["CCO", "c1ccccc1"])
    assert g.n_molecules == 2
    for name in GRAPH_FIELDS:
        assert np.asarray(getattr(g, name)).dtype == np.int32, name
    assert np.asarray(g.atom_ptr).tolist() == [0, 3, 9]
    assert np.asarray(g.bond_ptr).tolist() == [0, 2, 8]
    assert np.asarray(g.num_hs).tolist() == [3, 2, 1, 1, 1, 1, 1, 1, 1]
    assert np.asarray(g.bond_type).tolist() == [1, 1, 12, 12, 12, 12, 12, 12]
    assert np.asarray(g.is_aromatic).tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1]


def test_read_smiles_one_string():
    g = chem.read_smiles("[NH4+]")
    assert g.n_molecules == 1
    assert np.asarray(g.formal_charge).tolist() == [1]
    assert np.asarray(g.num_hs).tolist() == [4]


def test_read_smiles_refusals():
    with pytest.raises(ValueError, match="SMILES 1 does not read at character 1"):
        chem.read_smiles(["CC", "C*C"])
    with pytest.raises(ValueError, match="never closed"):
        chem.read_smiles(["C1CC"])
    with pytest.raises(TypeError):
        chem.read_smiles(42)
    with pytest.raises(TypeError):
        chem.read_smiles(["CC", 3])
    with pytest.raises(ValueError, match="no molecules"):
        chem.read_smiles([])


def test_morgan_shapes_and_dtypes():
    fps = np.asarray(chem.morgan_fingerprint(["CCO", "CCN", "c1ccccc1O"], radius=2, fp_size=1024))
    assert fps.shape == (3, 128) and fps.dtype == np.uint8
    c = np.asarray(chem.morgan_fingerprint(["CCO", "OCC"], radius=2, fp_size=1024, count=True))
    assert c.shape == (2, 1024) and c.dtype == np.uint32
    assert int(c[0].sum()) == 6 and (c[0] == c[1]).all()
    redundant = np.asarray(chem.morgan_fingerprint(["CCO"], fp_size=1024, count=True,
                                                   include_redundant_environments=True))
    assert int(redundant.sum()) == 9


def test_morgan_from_record_equals_smiles():
    mols = ["CC(=O)Oc1ccccc1C(=O)O", "c1cc[nH]c1"]
    a = np.asarray(chem.morgan_fingerprint(mols, fp_size=512))
    b = np.asarray(chem.morgan_fingerprint(chem.read_smiles(mols), fp_size=512))
    assert (a == b).all()


def test_morgan_refusals():
    # 1001: 1000 = 8 x 125 is a multiple of 8 and is admitted
    with pytest.raises(ValueError, match="multiple of 8"):
        chem.morgan_fingerprint(["CC"], fp_size=1001)
    with pytest.raises(ValueError, match="include_chirality"):
        chem.morgan_fingerprint(["CC"], include_chirality=True)
    with pytest.raises(ValueError, match="radius"):
        chem.morgan_fingerprint(["CC"], radius=-1)
    with pytest.raises(TypeError):
        chem.morgan_fingerprint(["CC"], radius=True)


def test_record_refusals():
    g = chem.read_smiles(["CCO"])
    bad = type(g)(**{k: v for k, v in vars(g).items() if k != "bond_type"})
    with pytest.raises(TypeError, match="bond_type"):
        chem.morgan_fingerprint(bad)
    fields = dict(vars(g))
    fields["bond_end"] = np.asarray([1, 7], dtype=np.int32)
    with pytest.raises(ValueError, match="outside its molecule"):
        chem.morgan_fingerprint(type(g)(**fields))


def test_paths():
    c = np.asarray(chem.path_fingerprint(["CCC", "c1ccccc1"], fp_size=512, count=True))
    assert c.shape == (2, 512) and c.dtype == np.uint32
    assert int(c[0].sum()) == 3 and int(c[1].sum()) == 30
    with pytest.raises(ValueError, match="branched_paths"):
        chem.path_fingerprint(["CC"], branched_paths=True)
    with pytest.raises(ValueError, match="max_path"):
        chem.path_fingerprint(["CC"], min_path=3, max_path=2)


def test_descriptors():
    d = np.asarray(chem.molecular_descriptors(["CCO", "CC(N)=O"]))
    assert d.shape == (2, len(chem.DESCRIPTOR_NAMES)) and d.dtype == np.float32
    sel = np.asarray(chem.molecular_descriptors(["CCO", "CC(N)=O"], names=["NumHDonors", "HeavyAtomCount"]))
    assert sel.tolist() == [[1.0, 3.0], [1.0, 4.0]]
    with pytest.raises(ValueError, match="unknown descriptor"):
        chem.molecular_descriptors(["CC"], names=["LogP"])
    with pytest.raises(TypeError):
        chem.molecular_descriptors(["CC"], names="TPSA")


def test_butina():
    clusters = chem.butina_clustering(ROWS, 0.3)
    assert clusters == ((3, 2), (1, 0))
    with pytest.raises(ValueError, match="reordering"):
        chem.butina_clustering(ROWS, 0.3, reordering=True)
    with pytest.raises(ValueError, match="dist_thresh"):
        chem.butina_clustering(ROWS, 1.5)
    # every device gives the same clusters (a function with both implementations runs device='cpu' on any column)
    assert chem.butina_clustering(ROWS, 0.3, device="cpu") == clusters


def test_maxmin():
    picks = np.asarray(chem.maxmin_pick(ROWS, 3, first_picks=[0]))
    assert picks.dtype == np.int64 and picks.tolist() == [0, 2, 1]
    a = np.asarray(chem.maxmin_pick(ROWS, 2, seed=7))
    b = np.asarray(chem.maxmin_pick(ROWS, 2, seed=7))
    assert a.tolist() == b.tolist()
    with pytest.raises(ValueError, match="pick_size"):
        chem.maxmin_pick(ROWS, 5)
    with pytest.raises(ValueError, match="twice"):
        chem.maxmin_pick(ROWS, 3, first_picks=[1, 1])
    assert np.asarray(chem.maxmin_pick(ROWS, 3, first_picks=[0], device="cpu")).tolist() == [0, 2, 1]
