# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Cheminformatics: molecular graphs from SMILES, Morgan and path fingerprints, QSAR descriptors, Butina clustering
and MaxMin diversity picking.

Each function is one native call (bindings/chem_family_door.mojo through _chem_door.CALL): the SMILES reading,
the graph checks, the fingerprints, the descriptors, the clustering and the picking run in Mojo (chem/).
References read for names, defaults and meaning: RDKit's Chem.MolFromSmiles, rdFingerprintGenerator
(GetMorganGenerator, GetRDKitFPGenerator), Descriptors / Lipinski / rdMolDescriptors, rdkit.ML.Cluster.Butina and
SimDivFilters.MaxMinPicker. RDKit is never imported.
"""
from ._chem_door import CALL as _CALL, CONTEXT as _CONTEXT
from . import _chem_door as _OP

__all__ = [
    "DESCRIPTOR_NAMES", "read_smiles", "morgan_fingerprint", "path_fingerprint", "molecular_descriptors",
    "butina_clustering", "maxmin_pick",
]

#: The columns of :func:`molecular_descriptors`, in order (RDKit's descriptor names).
DESCRIPTOR_NAMES = (
    "MolWt", "HeavyAtomMolWt", "HeavyAtomCount", "NumHeteroatoms", "RingCount", "NumHDonors", "NumHAcceptors",
    "NHOHCount", "NOCount", "NumRotatableBonds", "TPSA", "NumValenceElectrons",
)


def read_smiles(smiles):
    """Read SMILES strings into a batched molecular graph.

    The organic subset (B, C, N, O, P, S, F, Cl, Br, I and aromatic b, c, n, o, p, s) with implicit hydrogens,
    bracket atoms over H, B, C, N, O, F, Si, P, S, Cl, Se, Br and I with isotope, hydrogen count and charge, single,
    double, triple, aromatic and directional bonds, branches, ring closures (``0``-``9`` and ``%nn``) and ``.``
    between components. Text after the first space is the molecule's title and is ignored. Chirality marks and atom
    classes are read and not kept. Aromatic rings are taken as written (an aromatic nitrogen that carries a
    hydrogen is written ``[nH]``); a bond between two aromatic atoms that lies on no ring is single, as RDKit's
    sanitisation leaves it.

    Parameters
    ----------
    smiles : str or sequence of str
        One SMILES string or a list or tuple of them.

    Returns
    -------
    graph : record
        A ``types.SimpleNamespace`` with ``n_molecules`` and int32 arrays: ``atom_ptr`` (molecule ``m`` owns atoms
        ``atom_ptr[m]:atom_ptr[m + 1]``), ``atomic_num``, ``formal_charge``, ``is_aromatic`` (0 or 1), ``num_hs``
        (hydrogens held by the atom), ``isotope`` (0 when none), ``bond_ptr`` (molecule ``m`` owns bonds
        ``bond_ptr[m]:bond_ptr[m + 1]``), ``bond_begin`` and ``bond_end`` (atom indices into the whole batch, as a
        PyTorch Geometric ``edge_index``) and ``bond_type`` (RDKit's ``BondType`` numbers: 1 single, 2 double,
        3 triple, 12 aromatic). Every function of this module takes the record in place of SMILES.

    Raises
    ------
    ValueError
        If a string does not read; the message names the string's index, the character position and the reason
        (for example an unclosed ring, an unsupported element or the quadruple bond).
    TypeError
        If ``smiles`` is not a str or a list or tuple of str.

    Examples
    --------
    >>> from mojolearn import chem
    >>> g = chem.read_smiles(["CCO", "c1ccccc1"])
    >>> g.n_molecules, [int(v) for v in g.atom_ptr]
    (2, [0, 3, 9])
    """
    return _CALL(_OP.READ_SMILES, (smiles,), _CONTEXT)


def morgan_fingerprint(molecules, radius=2, fp_size=2048, *, count=False, include_chirality=False,
                       include_redundant_environments=False, device=None):
    """Morgan (ECFP-style circular) fingerprints.

    Each heavy atom starts from an identifier of its element, degree, hydrogens, charge, isotope and ring
    membership; each of ``radius`` rounds combines it with its neighbours' identifiers and bond types. Every
    identifier sets bit ``identifier % fp_size``. An environment whose set of bonds repeats one already counted is
    left out unless ``include_redundant_environments``. ``radius=2`` with 2048 bits is the common ECFP4 setting.
    The identifiers are exact integer hashes, so the bits are the same on every device. They follow RDKit's scheme
    but are not bit-for-bit RDKit's: compare fingerprints made by the same library.

    Parameters
    ----------
    molecules : str, sequence of str or graph record
        SMILES strings or a graph from :func:`read_smiles`.
    radius : int, default 2
        Number of rounds (0 to 16).
    fp_size : int, default 2048
        Number of bits, a multiple of 8.
    count : bool, default False
        Return how many identifiers fall on each bit instead of the bits.
    include_chirality : bool, default False
        Only False is supported: stereo marks are not kept.
    include_redundant_environments : bool, default False
        Count every atom's environment at every radius, repeats included.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    fingerprints : ndarray
        ``(n_molecules, fp_size // 8)`` uint8 rows packed as ``numpy.packbits(bits, axis=1)`` packs them, the
        input of :func:`mojolearn.tanimoto_similarity`; with ``count=True`` a ``(n_molecules, fp_size)`` uint32
        array, the input of :func:`mojolearn.minmax_similarity`.

    Examples
    --------
    >>> from mojolearn import chem
    >>> import mojolearn
    >>> fps = chem.morgan_fingerprint(["CCO", "CCN", "c1ccccc1O"], radius=2, fp_size=1024)
    >>> fps.shape
    (3, 128)
    >>> S = mojolearn.tanimoto_similarity(fps)
    """
    return _CALL(_OP.MORGAN, (molecules, radius, fp_size, count, include_chirality, include_redundant_environments,
                              device), _CONTEXT)


def path_fingerprint(molecules, min_path=1, max_path=7, fp_size=2048, *, count=False, branched_paths=False,
                     device=None):
    """Path (topological, Daylight-style) fingerprints.

    Every linear path of ``min_path`` to ``max_path`` bonds between heavy atoms is hashed from its elements,
    aromaticity and bond types, read in the direction that gives the smaller sequence, and sets bit
    ``hash % fp_size``. The hashes are exact integers, so the bits are the same on every device.

    Parameters
    ----------
    molecules : str, sequence of str or graph record
        SMILES strings or a graph from :func:`read_smiles`.
    min_path : int, default 1
        Shortest path, in bonds.
    max_path : int, default 7
        Longest path, in bonds (at most 16).
    fp_size : int, default 2048
        Number of bits, a multiple of 8.
    count : bool, default False
        Return how many paths fall on each bit instead of the bits.
    branched_paths : bool, default False
        Only False (linear paths) is supported. RDKit's default is True, which adds branched subgraphs.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    fingerprints : ndarray
        ``(n_molecules, fp_size // 8)`` packed uint8 rows, or ``(n_molecules, fp_size)`` uint32 counts.

    Examples
    --------
    >>> from mojolearn import chem
    >>> fps = chem.path_fingerprint(["CCOC", "c1ccncc1"], max_path=5, fp_size=512)
    >>> fps.shape
    (2, 64)
    """
    return _CALL(_OP.PATHS, (molecules, min_path, max_path, fp_size, count, branched_paths, device), _CONTEXT)


def molecular_descriptors(molecules, names=None, *, device=None):
    """QSAR descriptors, one row per molecule.

    The columns are :data:`DESCRIPTOR_NAMES` (RDKit's names): ``MolWt``, ``HeavyAtomMolWt``, ``HeavyAtomCount``,
    ``NumHeteroatoms``, ``RingCount``, ``NumHDonors`` and ``NumHAcceptors`` (RDKit's Lipinski patterns),
    ``NHOHCount``, ``NOCount``, ``NumRotatableBonds``, ``TPSA`` (Ertl's polar surface area over N and O) and
    ``NumValenceElectrons``. ``NumRotatableBonds`` counts single bonds on no ring between two atoms that each have
    another heavy neighbour and no triple bond (RDKit's ``NonStrict`` definition; RDKit's default also leaves out
    amide C-N bonds and bonds to CF3 and tert-butyl groups). Values are float32.

    Parameters
    ----------
    molecules : str, sequence of str or graph record
        SMILES strings or a graph from :func:`read_smiles`.
    names : sequence of str, default None
        The columns to return, in this order. None returns every column of :data:`DESCRIPTOR_NAMES`.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    values : ndarray of shape (n_molecules, n_names), float32

    Examples
    --------
    >>> from mojolearn import chem
    >>> d = chem.molecular_descriptors(["CC(=O)Oc1ccccc1C(=O)O"], names=["HeavyAtomCount", "NumHDonors"])
    >>> d.shape
    (1, 2)
    """
    return _CALL(_OP.DESCRIPTORS, (molecules, names, device), _CONTEXT)


def butina_clustering(fingerprints, dist_thresh, *, reordering=False, metric="tanimoto", device=None):
    """Butina (Taylor-Butina) clustering of fingerprints.

    Two fingerprints are neighbours when their distance (one minus the Tanimoto or MinMax similarity, as
    :func:`mojolearn.fingerprint_distances` returns it) is at most ``dist_thresh``. Points are taken in order of
    their number of neighbours, most first and the higher index first among equal counts; a point not yet in a
    cluster opens one with its neighbours not yet in a cluster.

    Parameters
    ----------
    fingerprints : array-like of shape (n_samples, n_columns)
        Packed bit fingerprints (as :func:`morgan_fingerprint` returns them) for 'tanimoto', or counts for
        'minmax'.
    dist_thresh : float
        Largest distance between neighbours, from 0 to 1.
    reordering : bool, default False
        Only False is supported.
    metric : {'tanimoto', 'jaccard', 'minmax'}, default 'tanimoto'
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU, 'cpu' on the CPU. Every
        device returns the same result.

    Returns
    -------
    clusters : tuple of tuples of int
        One tuple of row indices per cluster, its centroid first, the clusters in the order they open.

    Examples
    --------
    >>> from mojolearn import chem
    >>> fps = chem.morgan_fingerprint(["CCO", "CCCO", "c1ccccc1", "c1ccccc1C"], fp_size=1024)
    >>> clusters = chem.butina_clustering(fps, 0.6)
    """
    return _CALL(_OP.BUTINA, (fingerprints, dist_thresh, reordering, metric, device), _CONTEXT)


def maxmin_pick(fingerprints, pick_size, *, first_picks=None, seed=None, metric="tanimoto", device=None):
    """MaxMin diversity picking.

    After the first picks, each pick is the fingerprint farthest from all those picked so far (the largest
    smallest distance; the lowest index among equal ones). Without ``first_picks`` the first pick is drawn at random
    from ``seed``.

    Parameters
    ----------
    fingerprints : array-like of shape (n_samples, n_columns)
        Packed bit fingerprints for 'tanimoto', or counts for 'minmax'.
    pick_size : int
        Number of fingerprints to pick, at most ``n_samples``.
    first_picks : sequence of int, default None
        Indices picked first, in this order.
    seed : int, default None
        Seed of the first random pick; None uses 0, so calls repeat. RDKit draws it from an unseeded generator
        when no seed is given.
    metric : {'tanimoto', 'jaccard', 'minmax'}, default 'tanimoto'
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU, 'cpu' on the CPU. Every
        device returns the same result.

    Returns
    -------
    picks : ndarray of shape (pick_size,), int64
        The picked row indices in the order picked.

    Examples
    --------
    >>> from mojolearn import chem
    >>> fps = chem.morgan_fingerprint(["CCO", "CCCO", "c1ccccc1", "c1ccccc1C", "CC(=O)O"], fp_size=1024)
    >>> picks = chem.maxmin_pick(fps, 3, seed=42)
    """
    return _CALL(_OP.MAXMIN, (fingerprints, pick_size, first_picks, seed, metric, device), _CONTEXT)
