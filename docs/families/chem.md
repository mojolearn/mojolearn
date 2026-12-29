# The chem family (lane nf-chem, 2026-12-01)

Plan group 4 of `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`: "Molecular descriptors and QSAR, more fingerprint
types" (CPU and GPU; a one-bit difference stays small) and the cheminformatics additions (fingerprint generation,
Butina clustering, diversity picking). It builds on the fingerprint search already in the tree
(`tanimoto_similarity`, `minmax_similarity`, `fingerprint_distances`, `fingerprint_kneighbors`,
`fingerprint_radius_neighbors_graph`): every fingerprint here comes out in the packed form those functions read.

## Methods

| Public name (`mojolearn.chem`) | Reference (names, defaults) | Where it runs |
|---|---|---|
| `read_smiles` | RDKit `Chem.MolFromSmiles` (OpenSMILES) | host cores (text reading is input conversion) |
| `morgan_fingerprint` | RDKit `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)` | GPU (one thread per molecule) and host |
| `path_fingerprint` | RDKit `GetRDKitFPGenerator(minPath=1, maxPath=7, fpSize=2048, branchedPaths=False)` | GPU and host |
| `molecular_descriptors`, `DESCRIPTOR_NAMES` | RDKit `Descriptors` / `Lipinski` / `rdMolDescriptors` names | GPU and host |
| `butina_clustering` | `rdkit.ML.Cluster.Butina.ClusterData(..., distThresh, reordering)` | GPU and host cores: `reordering=False` the independent set in rounds, `reordering=True` one cluster per round over the live counts (the same clusters as RDKit's sequential pass in both) |
| `maxmin_pick` | `SimDivFilters.MaxMinPicker.LazyBitVectorPick(fps, n, pickSize, firstPicks, seed)` | GPU and host cores: per-point updates, block arg-max (lowest index) |

The molecular graph record of `read_smiles` (CSR by molecule; `bond_begin` / `bond_end` are batch-wide atom indices,
PyTorch Geometric's `edge_index` convention; RDKit's `BondType` numbers) is the input every other function also
takes, and the input of a future message-passing network (see "Not done").

Sources: the grammar, the wildcard, the quadruple bond, the aromatic symbols and the meaning of `@` are the OpenSMILES
specification's (opensmiles.org, a public document); the element symbols and standard atomic weights are IUPAC's. These,
and the electrons a wildcard gives an aromatic ring (RDKit's 0 to 2), were written from knowledge of those documents,
not with them open: `~/mojolearn-evidence/w1099/probes.txt` Q1 to Q3 are the checks to run against RDKit. The
kekulisation and aromaticity rules name the RDKit files they follow in `src/chem/smiles.mojo`.

## Pinned decisions (the family's rows for the paper's hazards table)

Integers decide everything but three float sums; each decision is named with its tie rule.

| Decision | What is pinned |
|---|---|
| SMILES implicit hydrogens | lowest normal valence >= bond-order sum (aromatic bond 1, aromatic atom +1, aromatic atoms use their first valence only); integers |
| aromatic bond on no ring | becomes single (after the bridge search) |
| chirality | the mark as written, turned over once per exchange from the written order to the order of the bonds, the hydrogen or lone pair last; integers |
| ring bonds | Tarjan bridges, iterative, started at the lowest unvisited atom, neighbours in ascending bond order; integers |
| Morgan identifier | boost `hash_combine` on 32-bit words, wrapping; neighbour pairs sorted by (bond type, identifier) (equal pairs are equal words: no tie) |
| Morgan redundant environment | bond-set equality against every environment emitted before it, order (radius, atom index); same radius, same set: the LOWER atom index kept |
| fingerprint bit | identifier % fp_size; numpy.packbits bit order |
| path identifier | forward or reversed sequence, the lexicographically smaller; a palindrome reads forward; a path is emitted from its lower-index end only |
| MolWt / HeavyAtomMolWt | exact element counts, then one rounded multiply-add per element slot in a fixed order (H last) |
| TPSA | atoms in index order, each add rounded once; the fallback formula one rounded multiply-add per term |
| Butina neighbours | float32 Tanimoto / MinMax distance (one correctly rounded division of exact integer counts for Tanimoto) `<=` the threshold rounded to float32 |
| Butina visiting order | neighbour count descending, the HIGHER index first among equal counts (RDKit's reverse sort of (count, index)) |
| MaxMin pick | the largest smallest distance; the LOWEST index among equals (blocks of 1024 scanned ascending, strict `>`) |
| MaxMin first pick | `draw_row_index(resample_key(seed, 0x434D), 0, 0, n)`, the counter-based stream of `src/core/resample_index_map.mojo`; seed None is 0 |

A one-bit difference cannot arise in the fingerprints or the integer descriptors (they are integers on every
column); in MolWt and TPSA it would stay in the last digit; in Butina and MaxMin a different distance word could
flip a threshold or argmax decision, which is why those decisions are made on the stated float32 words only.

## Differences from RDKit (stated in the docstrings)

- Morgan bits follow RDKit's scheme (connectivity invariants, `hash_combine`, redundant-environment removal) but are
  not claimed bit-for-bit: RDKit's tie order among equal bond sets and its dead-atom rule differ.
- `NumRotatableBonds` is RDKit's NonStrict pattern; RDKit's default (Strict) also excludes amide C-N, CF3 and t-butyl
  bonds.
- `path_fingerprint` reads linear paths only. `branched_paths=True`, RDKit's default, is refused: RDKit's book says the
  fingerprint hashes the connected subgraphs of min to max bonds and publishes no rule for a branched one's hash, so
  there is nothing to follow but its source.
- `morgan_fingerprint(include_chirality=True)` tells mirror images apart by the turn of a centre's sorted neighbour
  pairs (the rule is in `src/chem/morgan.mojo`); RDKit's word comes from the centre's R / S label. A centre is told
  apart where its neighbours' identifiers differ, at whatever radius that is.
- `NumValenceElectrons` of an element between groups 3 and 12 counts the electrons outside its noble-gas core (Fe 8,
  Zn 12), the group number.
- A molecule written aromatic is kekulised, then its aromaticity perceived, as RDKit's sanitisation does (RDKit's
  default model over its ring set, the relevant cycles: fused systems of rings sharing one bond, subsets of up to six
  rings, the bonds in exactly one ring of an aromatic subset marked, so azulene's fusion bond keeps its order, written
  either way). A molecule written aromatic that has no Kekule structure is refused, as RDKit refuses it. Where
  several Kekule structures exist RDKit picks one in canonical-rank order and Mojolearn in atom order; the record
  differs only for a bond left non-aromatic whose order differs between those structures.
- Double-bond stereo (`/`, `\`) is read as single bonds and not kept, and of the chirality classes only the tetrahedral
  one is read.
- `maxmin_pick(seed=None)` is reproducible (seed 0); RDKit's is not.

## Comparison to run later (not run)

Against RDKit 2024.09 (`pip install rdkit`) on a public set (ChEMBL 10 000 random compounds, the SMILES RDKit and
this reader both accept): read atom counts, H counts and bond types per molecule (exact agreement expected but for
kekulisation-dependent molecules); `CalcTPSA`, `NumHDonors`, `NumHAcceptors`, `NHOHCount`, `NOCount`, `RingCount`,
`HeavyAtomCount`, `MolWt` (float32 rounding), `NumRotatableBonds(strict=NonStrict)`; Morgan radius 2, 2048 bits:
report the per-molecule Tanimoto of ours against RDKit's (agreement, not identity); Butina at 0.35 and MaxMin with
`firstPicks=[0]` on RDKit's own fingerprints read as packed bytes (identical clusters / picks expected when the
distances agree). Speed: Morgan and descriptors at 10^5 molecules against RDKit single-threaded and with
`multiprocessing` over all cores, same box.

## Not done (left, with the reason)

- Crippen logP (`MolLogP`) and the Lipinski rule-of-five flags that need it: the Wildman-Crippen atom-type table
  (about 110 SMARTS types with fitted values) was not at hand (no web lookups in this lane) and writing it from
  memory would be guessing. Needs: the published table (Wildman and Crippen 1999, J. Chem. Inf. Comput. Sci. 39,
  868; RDKit's `Crippen.txt`), then one item `crippen_atom` in src/chem/descriptors.mojo.
- Molecular MPNN (scope item 4): Chemprop's D-MPNN is the `dmpnn` method of the neural session
  (`src/core/schema/nn_session.json`); its atom and bond features and bond endpoints are built from what `read_smiles`
  returns.
- Substructure search (SMARTS): not in this lane's scope.
