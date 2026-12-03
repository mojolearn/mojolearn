# chem family: the shared-file edits the integrator makes (lane nf-chem, 2026-12-01)

Lane `nf-chem` created only family files. Nothing here was compiled, imported or run. Every edit below is to a
shared file the lane may not touch. Names: release family `chem`; expansion lane `chem`; host binding
`_mojolearn_chem_host`; GPU binding `_mojolearn_chem`.

## 0. Files created outside the allowed patterns (forced by a hook)

`bindings/_mojolearn_chem_host.mojo` and `bindings/_mojolearn_chem.mojo` (not `bindings/chem_*`):
`tools/python_free_dirs.sh` (pre-push) refuses a Python-holding binding module unless it matches
`bindings/_mojolearn*`, and `bindings/build_host_family.sh` derives the source path from the module name.

## 1. Renames (git mv)

- `bindings/chem_build.sh` -> `bindings/build_chem.sh` (the GPU binding's builder; its body already names itself
  `bindings/build_chem.sh`).
- `bindings/chem_build_host.sh` -> `bindings/build_chem_host.sh` (`exec sh .../build_host_family.sh chem`).
- `chem/checks/chem_check.mojo` -> `checks/native_tests/chem_check.mojo` and `chem/checks/chem_device_check.mojo`
  -> `checks/native_tests/chem_device_check.mojo` (the native-check runner reads `checks/native_tests/`; both are
  two-function wrappers over `chem/checks/chem_suite.mojo`).

## 2. Generated entries

the per-binding build (`tools/merged_bindings.py entry`) (writes `build/entry/entry__mojolearn_chem_host.mojo` and
`build/entry/entry__mojolearn_chem.mojo` from the two module bodies `build__mojolearn_chem_host` and
`build__mojolearn_chem`). Then regenerate `python/mojolearn/_host_routes.py` the way the survival rows were
(`'chem'` in the expansion lane tuple, `'_mojolearn_chem'` in the GPU route tuples, and
`'_mojolearn_chem': '_mojolearn_chem_host'` in both host maps).

## 3. bindings/merged_groups.json

- a new host group (one family per file), beside `_mojolearn_native_x_survival_host`:
  `"_mojolearn_native_chem_host": ["_mojolearn_chem_host"]`
- a new GPU group, beside `_mojolearn_native_survival`: `"_mojolearn_native_chem": ["_mojolearn_chem"]`, and
  `"_mojolearn_chem"` in the device-set lists where `"_mojolearn_x_survival"` appears (lines 113 and 210 at
  c0c7087ca7) and in `darwin_metal1` (line 483: the macOS GPU build passes `--target-accelerator metal:1`).
- the doc line: `"2026-12-01 (lane nf-chem): _mojolearn_native_chem_host holds the chem family's host binding
  _mojolearn_chem_host and _mojolearn_native_chem its GPU binding _mojolearn_chem (release family chem)."`

## 4. bindings/development_groups.json

Beside the two `x_survival` rows (GPU set, then host set): `"chem": ["_mojolearn_chem"]` and
`"chem": ["_mojolearn_chem_host"]`.

## 5. bindings/release_families.json

- families: `"chem": ["_mojolearn_chem", "_mojolearn_chem_host"]`
- lanes (until `derive` runs; `bindings/lane_tests/chem.json` declares them): `"chem-descriptors": "chem"`,
  `"chem-morgan": "chem"`, `"chem-paths": "chem"`, `"chem-read": "chem"`, `"chem-select": "chem"`
- python rules: `python/mojolearn/chem.py`, `python/mojolearn/_chem_door.py`, `python/mojolearn/_surface_chem.py`,
  `python/mojolearn/_expansion_chem.py` -> `chem`.
- The chem bindings compile `x_neighbors/fp_cells.mojo` (the fingerprint metric cells),
  `bindings/fingerprint_input_unpack.mojo`, `neighbors/fp_run.mojo` (metric names and checks) and
  `core/resample_index_map.mojo` (the MaxMin first pick): an edit to those rebuilds chem too (the reuse rule reads
  the source closure; nothing to declare by hand).

## 6. python/mojolearn/host_surface.py

`EXPANSION_LANES`: append after `"stats"`:
```
                   # lane nf-chem (2026-12-01): the chem family (python/mojolearn/_surface_chem.py)
                   "chem")
```

## 7. python/mojolearn/_surface_chem.py (new file, the fragment)

```python
"""THE CHEM LANE'S HOST SURFACE FRAGMENT (lane nf-chem, 2026-12-01).

Owned by the `chem` expansion lane and merged by host_surface.py at import (`EXPANSION_LANES`). Literal data only.
The chem family (release family `chem`): read_smiles, Morgan and path fingerprints, the QSAR descriptors, Butina
clustering and MaxMin picking, one host binding `_mojolearn_chem_host` loaded by the glue itself
(python/mojolearn/_chem_door.py). The GPU binding `_mojolearn_chem` (bindings/build_chem.sh) runs the fingerprints
and descriptors on the device from the same items; the host binding exports the same RUN entry (the host column).
read_smiles, Butina and MaxMin stay on the host.
"""
GPU_BINDINGS = ("_mojolearn_chem",)
FAMILIES = (
    dict(
        family="chem",
        binding="_mojolearn_chem_host",
        routes="_mojolearn_chem",
        loaded_by="python/mojolearn/_chem_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-chem (2026-12-01); RECORD OWED
            "chem-read", "chem-morgan", "chem-paths", "chem-descriptors", "chem-select",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="cheminformatics (SMILES graphs, Morgan and path fingerprints, descriptors, Butina, MaxMin)",
        host_modules=(
            "chem/graph.mojo", "chem/scan.mojo", "chem/smiles.mojo", "chem/morgan.mojo", "chem/paths.mojo",
            "chem/descriptors.mojo", "chem/select.mojo", "chem/chem_host.mojo", "chem/run.mojo",
            "bindings/chem_family_door.mojo", "bindings/chem_door.mojo",
        ),
        exports=(
            "chem_call",
            "chem_host_numeric_mode", "chem_host_vendor", "chem_host_column", "chem_host_sabotage",
            "chem_run", "chem_numeric_mode", "chem_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the chem family (host cores, every installation; the CPU route of the fingerprints and "
                   "descriptors beside the GPU binding).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "chem-read": "read_smiles: organic subset, bracket atoms, charges, isotopes, ring closures, aromatic fix-up, implicit hydrogens",
    "chem-morgan": "morgan_fingerprint: bits and counts, radius 0 to 3, redundant environments, graph-record input",
    "chem-paths": "path_fingerprint: linear paths 1 to 7 and 2 to 5 bonds, bits and counts",
    "chem-descriptors": "molecular_descriptors: the twelve columns and a selection",
    "chem-select": "butina_clustering (Tanimoto and MinMax) and maxmin_pick (seeded and first picks)",
}
PUBLIC_PENDING_LANES = {lane: "no reference" for lane in TRAINING_LANE_NAMES}
```
(If the fragment rule forbids the comprehension, spell the five entries out.)

## 8. python/mojolearn/_expansion_chem.py (new file, the lane's door)

```python
# SPDX-License-Identifier: Apache-2.0
"""THE CHEM LANE'S DOOR (lane nf-chem, 2026-12-01). The lane's public functions live in `mojolearn.chem`, so
`__all__` is empty; it carries no saved-model formats."""
__all__ = ()
```

## 9. python/mojolearn/__init__.py

- the lazy name, beside `"image": None,`:
  `# lane nf-chem (2026-12-01): cheminformatics (mojolearn.chem), loaded on first touch` / `"chem": None,`
- `__all__`: `"chem",` after `"image",`.

## 10. Packaging, smoke and qualification lists

Wherever `_mojolearn_x_survival` / `_mojolearn_x_survival_host` are listed (wheel lists Linux and macOS, smoke
lists, `_backend` module lists if the survival pair is there, `tools/release_github_build.py` peak rows), add
`_mojolearn_chem` / `_mojolearn_chem_host` the same way. `tools/release_github_build.py` line 339 holds per-group
job rows: add `("host", "_mojolearn_native_chem_host", "cuda"): 14, ("host", "_mojolearn_native_chem_host", "hip"):
13` (copied from survival's; measure at the first build). SUPPORT_MATRIX.md row:
`| chem | _mojolearn_chem_host.so | _mojolearn_chem | chem-read, chem-morgan, chem-paths, chem-descriptors, chem-select | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |`

## 11. core/resample_index_map.mojo (the kinds list, comment only)

Record the MaxMin first pick's kind beside kinds 1 .. 7: `0x434D` ("CM"), chem/select.mojo `CHEM_KIND_MAXMIN`,
`draw_row_index(resample_key(seed, 0x434D), 0, 0, n)`. No code change.

## 12. tools/identity_break.py

`LANE_REVISIONS` (new lanes, first record at the release):
```
    # lane nf-chem (2026-12-01): the chem family's lanes (tools/identity_lanes/chem.py); RECORD OWED
    "chem-read": "nf-chem-20261201-1",
    "chem-morgan": "nf-chem-20261201-1",
    "chem-paths": "nf-chem-20261201-1",
    "chem-descriptors": "nf-chem-20261201-1",
    "chem-select": "nf-chem-20261201-1",
```
The fragment loads by its file name (`tools/identity_lanes/chem.py`) after `functions`; if fragments are listed by
name anywhere, add `chem` there. Fixture floors (`tools/fixture_floors.py`): 75 molecules per lane; the select lane
75 x 1024-bit rows.

## 13. tools/identity_lanes/coverage_sabotage.tsv (TAB separated; one arm per line)

```
coverage-chem-morgan-hash	chem/sabotage/morgan_hash.patch	build_chem,build_chem_host	cpu+gpu	chem-morgan	chem/morgan.mojo hash_combine (the one body both columns run) adds 0x9E3779B8: every identifier past radius 0's first combine and every bit move on both sides (lane nf-chem). Not yet measured.
coverage-chem-morgan-gpu	chem/sabotage/morgan_device_radius.patch	build_chem	gpu	chem-morgan	chem/chem_dev.mojo chem_morgan_kernel runs one round fewer than asked: the device column's radius 2 and 3 parts move; the host is untouched (lane nf-chem). Not yet measured.
coverage-chem-morgan-cpu	chem/sabotage/morgan_host_radius.patch	build_chem_host	cpu	chem-morgan	chem/chem_host.mojo host_morgan runs one round fewer than asked: the CPU column's parts move; the device is untouched (lane nf-chem). Not yet measured.
coverage-chem-path-reverse	chem/sabotage/path_reverse.patch	build_chem,build_chem_host	cpu+gpu	chem-paths	chem/paths.mojo path_identifier reads a path the lexicographically LARGER way: every non-palindromic path's identifier moves on both sides (lane nf-chem). Not yet measured.
coverage-chem-path-gpu	chem/sabotage/path_device.patch	build_chem	gpu	chem-paths	chem/chem_dev.mojo chem_path_kernel drops the shortest paths (min_path + 1): the device column moves (lane nf-chem). Not yet measured.
coverage-chem-tpsa	chem/sabotage/tpsa_table.patch	build_chem,build_chem_host	cpu+gpu	chem-descriptors	chem/descriptors.mojo tpsa_atom's hydroxyl row 20.23 -> 20.24: TPSA of every molecule with an OH moves on both sides (lane nf-chem). Not yet measured.
coverage-chem-desc-gpu	chem/sabotage/desc_device.patch	build_chem	gpu	chem-descriptors	chem/chem_dev.mojo chem_desc_kernel adds 1 to MolWt: the device column moves (lane nf-chem). Not yet measured.
coverage-chem-ring-bridge	chem/sabotage/ring_bridge.patch	build_chem,build_chem_host	cpu+gpu	chem-read,chem-morgan,chem-descriptors	chem/graph.mojo ring_item never marks a bridge: every bond is a ring bond, the biphenyl junction stays aromatic (read), ring membership enters every Morgan identifier, NumRotatableBonds falls to 0 (lane nf-chem). Not yet measured.
coverage-chem-smiles-h	chem/sabotage/smiles_implicit_h.patch	build_chem_host	cpu	chem-read	chem/smiles.mojo implicit_h_item gives every organic-subset atom one hydrogen more: num_hs moves (host only: reading SMILES is host-only; lane nf-chem). Not yet measured.
coverage-chem-butina-tie	chem/sabotage/butina_tie.patch	build_chem_host	cpu	chem-select	chem/select.mojo host_butina visits equal neighbour counts lower index first: the fixture's three copies of each molecule tie, so the centroids and cluster order move (lane nf-chem). Not yet measured.
coverage-chem-maxmin-tie	chem/sabotage/maxmin_tie.patch	build_chem_host	cpu	chem-select	chem/select.mojo host_maxmin keeps the highest index among a block's equal smallest distances: the fixture's repeats tie, so the picks move (lane nf-chem). Not yet measured.
```

## 14. docs-site, README

- `docs-site/user_guide/chemistry.md` (new page; the content of `docs/families/chem.md` "User guide" section) and
  its line in `docs-site/user_guide/index.md` after `fingerprints`. Until the lanes are recorded at the release,
  `docs-site/api_exclude.txt` lists `mojolearn.chem.*` ("no reference record yet").
- README table: the "chemistry and credit risk" row (line 90 at c0c7087ca7) becomes `| chemistry and credit risk |
  SMILES reading, Morgan and path fingerprints, QSAR descriptors (TPSA, Lipinski counts), Butina clustering, MaxMin
  picking, Tanimoto and MinMax fingerprint similarity and kernels, weight-of-evidence binning, scorecards, stability
  indices |`.

## Depends on other lanes

- `post090-neural-1` (method 4 of the scope, the molecular MPNN): `Sequential` has no graph layer kinds on
  `lane/post090-next` (GCNConv / SAGEConv exist only as standalone layers driven step by step from Python, and the
  `Session` segment ops would put the training loop in Python). The MPNN needs, in `Sequential` (or its native
  model builder): a graph-conv kind (GCNConv, SAGEConv or GIN/NNConv message passing over `edge_index`) and a
  per-graph readout kind (segment sum / mean over the `batch` vector, the `atom_ptr` of `read_smiles`), trained by
  the native `fit` / `train_steps` loop. Its input is exactly what `read_smiles` returns: atom features from
  `atomic_num`, `formal_charge`, `is_aromatic`, `num_hs`; `edge_index` = (`bond_begin`, `bond_end`) both ways;
  edge features from `bond_type`. The chem side would then be one adapter function
  (`python/mojolearn/_chem_mpnn.py`, a featurizer kernel in chem/) and nothing else.

## Coverage round (2026-12-01)

Lane cov-nf-d. Eight more sabotage arms for `tools/identity_lanes/coverage_sabotage.tsv` (append after the chem
rows; TAB separated; every patch passes `git apply --check` on lane/cov-nf-d). No other shared-file edit: the lanes
keep their names and declarations (bindings/lane_tests/chem.json unchanged); the new parts of chem-read, chem-paths,
chem-descriptors and chem-select change only never-recorded hashes (RECORD OWED).

coverage-chem-path-cpu	chem/sabotage/path_host.patch	build_chem_host	cpu	chem-paths	chem/chem_host.mojo host_paths starts every path one bond longer than asked: the CPU column's parts move; the device is untouched (lane cov-nf-d). Not yet measured.
coverage-chem-desc-cpu	chem/sabotage/desc_host.patch	build_chem_host	cpu	chem-descriptors	chem/chem_host.mojo host_descriptors adds 1 to every MolWt after the shared body: the CPU column moves; the device is untouched (lane cov-nf-d). Not yet measured.
coverage-chem-prepare-cpu	chem/sabotage/prepare_host.patch	build_chem_host	cpu	chem-morgan	chem/chem_host.mojo host_prepare clears every ring-atom flag after prepare_item: the radius-0 invariant of every ring atom (benzene, pyridine, ...) moves on the CPU column; the device is untouched (lane cov-nf-d). Not yet measured.
coverage-chem-prepare-gpu	chem/sabotage/prepare_device.patch	build_chem	gpu	chem-morgan	chem/chem_dev.mojo chem_prepare_kernel clears every ring-atom flag after prepare_item: the device column's Morgan parts move; the host is untouched (lane cov-nf-d). Not yet measured.
coverage-chem-rotatable	chem/sabotage/rotatable.patch	build_chem,build_chem_host	cpu+gpu	chem-descriptors	chem/descriptors.mojo descriptor_item (the one body both columns run) counts each rotatable bond twice: NumRotatableBonds of CCCC, CCN(CC)CC, ... moves on both sides (lane cov-nf-d). Not yet measured.
coverage-chem-molwt	chem/sabotage/molwt_carbon.patch	build_chem,build_chem_host	cpu+gpu	chem-descriptors	chem/graph.mojo elem_weight gives carbon 12.012: MolWt and HeavyAtomMolWt of every carbon molecule move on both sides (lane cov-nf-d). Not yet measured.
coverage-chem-aromatic-fix	chem/sabotage/aromatic_fix.patch	build_chem_host	cpu	chem-read,chem-morgan	chem/smiles.mojo aromatic_fix_item leaves an aromatic bond on no ring aromatic: biphenyl's junction bond type moves in the graph record (read_smiles runs on the host cores of every installation; the record is the device's input) (lane cov-nf-d). Not yet measured.
coverage-chem-charge-sign	chem/sabotage/charge_sign.patch	build_chem_host	cpu	chem-read	chem/smiles.mojo smiles_body reads a bracket charge with the opposite sign: [NH4+], [Cl-], [N+], [O-] move in the graph record (or the molecule is refused: REFUSED counts as caught) (lane cov-nf-d). Not yet measured.

Not armed, with the reason: chem_words_kernel / morgan_words_item and the three scan kernels (chem/scan.mojo, and
chem/chem_host.mojo `_host_scan`) only size and place the Morgan workspace: no hashed value is computed from them,
and a wrong offset makes molecules share workspace, which races instead of moving a hash deterministically. Their
faults surface through the Morgan arms (a wrong size is an out-of-range write, caught as REFUSED or a crash).

### GPU-gap round (2026-12-01): Butina and MaxMin on both columns

Lane cov-nf-d. `butina_clustering` and `maxmin_pick` gained the device column (chem/select.mojo items, chem/chem_dev.mojo
kernels, RUN_BUTINA / RUN_MAXMIN requests). chem-select loses its `_one_sided` record and records both sides
(RECORD OWED). In `tools/identity_lanes/coverage_sabotage.tsv` REPLACE the two rows coverage-chem-butina-tie and
coverage-chem-maxmin-tie (their patches were rewritten for the new bodies) and append the other eight:

coverage-chem-butina-tie	chem/sabotage/butina_tie.patch	build_chem,build_chem_host	cpu+gpu	chem-select	chem/select.mojo butina_before visits equal neighbour counts lower index first (the item both columns run): the fixture's three copies of each molecule tie, so the centroids and cluster order move. REPLACES the nf-chem row of the same name (was build_chem_host, cpu) (lane cov-nf-d). Not yet measured.
coverage-chem-maxmin-tie	chem/sabotage/maxmin_tie.patch	build_chem,build_chem_host	cpu+gpu	chem-select	chem/select.mojo maxmin_block_item keeps the highest index among a block's equal smallest distances (both columns): the fixture's repeats tie, so the picks move. REPLACES the nf-chem row of the same name (was build_chem_host, cpu) (lane cov-nf-d). Not yet measured.
coverage-chem-butina-near	chem/sabotage/butina_near.patch	build_chem,build_chem_host	cpu+gpu	chem-select	chem/select.mojo butina_near takes d < thresh for d <= thresh: the distance-0 repeats stay neighbours but every pair at the threshold word leaves; the counts, the visiting order and the clusters move on both columns (lane cov-nf-d). Not yet measured.
coverage-chem-butina-round	chem/sabotage/butina_round.patch	build_chem,build_chem_host	cpu+gpu	chem-select	chem/select.mojo butina_round_item stops waiting for an open neighbour visited before it: points become centroids early, so the clusters move on both columns (lane cov-nf-d). Not yet measured.
coverage-chem-butina-owner	chem/sabotage/butina_owner.patch	build_chem,build_chem_host	cpu+gpu	chem-select	chem/select.mojo butina_owner_item gives a member to its lowest-index neighbouring centroid, not the first visited: members change clusters on both columns (lane cov-nf-d). Not yet measured.
coverage-chem-maxmin-update	chem/sabotage/maxmin_update.patch	build_chem,build_chem_host	cpu+gpu	chem-select	chem/select.mojo maxmin_update_item skips the first pick of each update: the smallest distances stop shrinking, so the picks move on both columns (lane cov-nf-d). Not yet measured.
coverage-chem-butina-gpu	chem/sabotage/butina_thresh_gpu.patch	build_chem	gpu	chem-select	chem/chem_dev.mojo dev_butina launches the count and fill kernels with half the threshold: the device's neighbour lists and clusters move; the host column is untouched (lane cov-nf-d). Not yet measured.
coverage-chem-maxmin-gpu	chem/sabotage/maxmin_update_gpu.patch	build_chem	gpu	chem-select	chem/chem_dev.mojo dev_maxmin launches the update over the last pick only: with two first picks (maxmin_first) the first is never folded in on the device; the host column is untouched (lane cov-nf-d). Not yet measured.
coverage-chem-butina-cpu	chem/sabotage/butina_thresh_cpu.patch	build_chem_host	cpu	chem-select	chem/select.mojo host_butina_into runs the count and fill items with half the threshold: the host's clusters move; the device runs dev_butina and is untouched (lane cov-nf-d). Not yet measured.
coverage-chem-maxmin-cpu	chem/sabotage/maxmin_update_cpu.patch	build_chem_host	cpu	chem-select	chem/select.mojo host_maxmin_into updates over the last pick only: maxmin_first moves on the host column; the device is untouched (lane cov-nf-d). Not yet measured.

Groups to build: `_mojolearn_chem` (new kernels) and `_mojolearn_native_chem_host`.

