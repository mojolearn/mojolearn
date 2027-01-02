# Hot compile groups: what each merged group costs, the guard split and the host split

(A dated study. `tools/record_identity_column.sh`, which it names, is gone: a column by hand is
`tools/release_core_columns.py record`.)

Lane split-hot-groups, 2026-11-04, on integ/tooling-20261104 at 9ee5208756. Everything here is static: the
retained release receipts under `~/mojolearn-evidence/release/*/` (fields only), the closure-v2 import walk
(`tools/compile_closures.py`) and `git log`. Nothing was compiled. Follows docs/build/COMPILE_CLOSURES.md
(closure-v2 keys), whose "recommended order" this lane carries out: split the hot shared file, then split the
compiler-limited groups selectively instead of a wholesale regroup.

**A record, not a procedure.** The merged binding groups, the host and family-door groups and their build scripts
that sections 1, 2 and 4 to 11 measure and split were deleted with the old Python package (`bindings/`, last held at
216b2387dc); those sections stay as the measurements they were. Section 3, the guard split, describes files that
exist: the guard modules `src/core/six_lane_experiment_guards.mojo` and `src/core/experiment_guards_<family>.mojo`, checked
by `tools/experiment_guards.py`. The product is now one C library built by `tools/ops/capi_build.sh` and split
into compile units by `tools/ops/capi_split.py` (`src/capi/split/`); see docs/build/COMPILE_CLOSURES.md.

Scripts and raw outputs: `~/mojolearn-evidence/split-hot-groups-notes/` (collect_receipts.py, group_table.py,
host_clusters.py, define_reach*.py, split_guards2.py, write_modules.py, edit_bindings.py, history_attrib2.py,
scope.py and their JSON).

## 1. Per merged group: retained compile time, peak memory, closure, change frequency

Sources: Linux = every GitHub shard of the 0.8.63, 0.8.64 and 0.8.65 legs (`legs/<leg>/GHA/jobs.tsv` names the
shard's group, `shards/<n>/build_logs/<set>_merged_<group>.log` its `BINCACHE ... seconds=` compile line,
`shards/<n>/memory.txt` the cgroup peak); macOS = every `macos-build.log` (`BINCACHE` line after
`== merged <set>/<group>.so`; no peak is recorded on the Mac). Misses only (hits excluded). Closure and commit
counts are at 9ee5208756 (closure-v2 walk; commits since 2026-10-04 that touched any file of the closure,
out of 4,830 `.mojo` commits).

| platform | set | group | members | closure files | commits since 2026-10-04 touching the closure | retained builds | compile s min / median / max | peak GiB max (median) |
|---|---|---|---:|---:|---:|---:|---|---|
| darwin | identical | `_mojolearn_native` | 3 | 320 | 593 | 15 | 28 / 63 / 176 | not recorded |
| darwin | identical | `_mojolearn_native_m1` | 6 | 539 | 673 | 16 | 53 / 96 / 912 | not recorded |
| darwin | identical | `_mojolearn_native_trees` | 8 | 564 | 703 | 16 | 51 / 99 / 612 | not recorded |
| darwin | identical | `_mojolearn_native_trees_m1` | 2 | 92 | 273 | 16 | 12 / 21 / 118 | not recorded |
| darwin | identical | `_mojolearn_native_sequence` | 5 | 340 | 813 | 16 | 40 / 79 / 339 | not recorded |
| darwin | identical | `_mojolearn_native_sequence_m1` | 2 | 318 | 976 | 16 | 32 / 58 / 618 | not recorded |
| darwin | identical | `_mojolearn_native_cluster` | 3 | 236 | 446 | 16 | 20 / 42 / 164 | not recorded |
| darwin | identical | `_mojolearn_native_cluster_m1` | 4 | 387 | 701 | 16 | 34 / 58 / 481 | not recorded |
| darwin | host | `_mojolearn_native_host` | 7 | 702 | 1475 | 16 | 112 / 217 / 3925 | not recorded |
| darwin | host | `_mojolearn_native_tokenizer_host` | 6 | 741 | 1928 | 16 | 99 / 182 / 3973 | not recorded |
| darwin | host | `_mojolearn_native_neural_host` | 9 | 421 | 1046 | 15 | 58 / 110 / 606 | not recorded |
| darwin | host | `_mojolearn_native_forest_host` | 15 | 440 | 581 | 16 | 30 / 58 / 188 | not recorded |
| darwin | host | `_mojolearn_native_x_host` | 9 | 555 | 1142 | 16 | 46 / 95 / 751 | not recorded |
| linux | identical | `_mojolearn_native` | 9 | 660 | 793 | 15 | 332 / 508 / 574 | 13.67 (10.32) |
| linux | identical | `_mojolearn_native_trees` | 10 | 609 | 720 | 15 | 346 / 579 / 656 | 12.95 (10.18) |
| linux | identical | `_mojolearn_native_sequence` | 7 | 511 | 1208 | 15 | 434 / 693 / 802 | 11.58 (8.21) |
| linux | identical | `_mojolearn_native_cluster` | 7 | 486 | 746 | 15 | 227 / 399 / 436 | 13.11 (9.29) |
| linux | host | `_mojolearn_native_host` | 7 | 702 | 1475 | 13 | 1146 / 1563 / 2281 | 14.75 (14.27) |
| linux | host | `_mojolearn_native_tokenizer_host` | 6 | 741 | 1928 | 12 | 1039 / 1397 / 2106 | 14.33 (13.97) |
| linux | host | `_mojolearn_native_neural_host` | 9 | 421 | 1046 | 13 | 348 / 512 / 577 | 11.67 (7.51) |
| linux | host | `_mojolearn_native_forest_host` | 15 | 440 | 581 | 13 | 107 / 153 / 212 | 9.01 (4.92) |
| linux | host | `_mojolearn_native_x_host` | 9 | 555 | 1142 | 13 | 320 / 410 / 491 | 11.58 (7.54) |

The two host groups `_mojolearn_native_host` and `_mojolearn_native_tokenizer_host` are the outliers on every
axis: 3 to 10 times the compile seconds of the 440-file forest group, the highest peaks (14.75 / 14.33 GiB on a
16 GiB runner) and the most-changed closures (1,475 / 1,928 commits).

## 2. Closure clusters of the two largest host groups

Per member: closure files, commits touching it, files no other member of the group reads.

| group | member | files | commits | own files |
|---|---|---:|---:|---:|
| `_mojolearn_native_host` (702) | `_mojolearn_runtime_classical_host` | 442 | 1,210 | 391 |
| | `_mojolearn_estimators_host` | 191 | 466 | 69 |
| | `_mojolearn_metrics_host` | 106 | 312 | 34 |
| | `_mojolearn_linalg_host` | 100 | 348 | 9 |
| | `_mojolearn_solver_host` | 85 | 350 | 25 |
| | `_mojolearn_core_host` | 74 | 328 | 14 |
| | `_mojolearn_preprocessing_host` | 15 | 238 | 2 |
| `_mojolearn_native_tokenizer_host` (741) | `_mojolearn_tokenizer_host` | 655 | 1,906 | 626 |
| | `_mojolearn_tsa_host` | 57 | 251 | 15 |
| | `_mojolearn_forecast_host` | 53 | 254 | 1 |
| | `_mojolearn_x_metrics_host` | 39 | 238 | 22 |
| | `_mojolearn_resample_host` | 27 | 220 | 10 |
| | `_mojolearn_arima_host` | 22 | 217 | 1 |

Each group is one big member plus small neighbours that share almost nothing with it (the runtime classical host
shares at most 37 files with any neighbour; the tokenizer at most 17). The neighbours change far less often than
the big member, yet every change to the big member's 391 / 626 own files recompiled them too.

## 3. The guard split (implemented)

`src/core/six_lane_experiment_guards.mojo` (476 body lines, 348 asserts, 142 TOMBSTONE lines) was in every group's
closure through `src/checks/numerics.mojo` and changed in 204 commits since 2026-10-04. It is now nine modules:

| module | body lines | bindings that import it | Linux groups reached (of 11) | macOS groups (of 15) | guard commits since 10-04 now in it |
|---|---:|---:|---:|---:|---:|
| `src/core/six_lane_experiment_guards.mojo` (shared) | 70 | 81 (via `src/checks/numerics.mojo`) | 11 | 15 | 21 |
| `src/core/experiment_guards_neural.mojo` | 235 | 19 | 4 | 5 | 54 |
| `src/core/experiment_guards_cluster.mojo` | 60 | 15 | 3 | 4 | 32 |
| `src/core/experiment_guards_linear.mojo` | 51 | 11 | 4 | 5 | 27 |
| `src/core/experiment_guards_trees.mojo` | 42 | 9 | 2 | 3 | 30 |
| `src/core/experiment_guards_decomposition.mojo` | 39 | 3 | 2 | 2 | 19 |
| `src/core/experiment_guards_base.mojo` | 23 | 10 | 4 | 5 | 13 |
| `src/core/experiment_guards_series.mojo` | 17 | 7 | 2 | 3 | 8 |
| `src/core/experiment_guards_kernel.mojo` | 10 | 7 | 2 | 2 | 5 |

- **Who imports what.** Each guard module exports `<FAMILY>_GUARDS_OK` and is a leaf (`std` imports only). The
  bindings that imported and asserted them were deleted with the old Python package. Since 2026-12-09 (lane
  lost-mechanisms) the C library asserts them: `src/capi/mojolearn_core_capi.mojo` asserts every module's constant in
  `mojolearn_core_abi_version` (the single library and every split front), and each split unit root
  (`src/capi/split/unit_*.mojo`) asserts the shared one and its families' in its `mjunit_*` entry, so a removed or illegal
  define is refused in every build, at compile time. `tools/experiment_guards.py roots` (merge check `guards`) fails
  when a module is asserted by no root. `tools/six_lane_grid.py` also reads them as files.
- **Placement** (`split_guards2.py`; per entry in docs/build/guard_split.json): an entry whose defines are read in
  code (`is_defined`/`get_defined_*` outside comments) by bindings of one family goes to that family; read by
  several families, to the shared file; read nowhere (removed or retired defines) to the family that its
  family-local evidence names unanimously (family-local files mentioning it, its experiments/removed patch paths),
  else the family its name belongs to, else the shared file. A removed define changes no build, so its placement
  only chooses which module keeps the record; `tools/six_lane_grid.py` still evaluates every module.
- **Permanent record, byte for byte.** Entries moved whole, in order. An entry is a comment run with the code lines
  it heads; a comment run heading code lines of several families (the grid-lane batch headers) is carried verbatim
  to each module that receives one of its lines (65 extra copies of 37 header lines); `# ---- lane` blocks moved
  whole; a line using a `comptime` name moved with it. Proof (`python3 tools/experiment_guards.py check`, also
  `tools/test_experiment_guards.py`): the 360 code lines appear exactly once (sorted-line sha256 b090fc25...ceb
  before and after), all 116 comment lines appear (sorted unique sha256 0f05de92...876 before and after), every
  module keeps the old relative order, 348 asserts before and after.
- **Old references.** `docs/TOMBSTONES.md` entries cite `src/core/six_lane_experiment_guards.mojo:<line>`; those entries are
  permanent and are not rewritten. docs/build/guard_split.json maps every line of the pre-split file (9ee5208756)
  to its module. The procedure texts that name the old file (CLAUDE.md step 4 of "Deleting an experiment",
  docs/TOMBSTONES.md lines 17 and 28) are the owner's to update: a refusal now goes in the family module
  (`python3 tools/experiment_guards.py files` lists them), a cross-family one in the shared file.
- **New refusals** go in the family module of the code they guard (`python3 tools/experiment_guards.py files` lists
  them), a refusal shared across families in `src/core/six_lane_experiment_guards.mojo`.

History, attributed line by line (`history_attrib2.py`: each commit's added lines, located in today's modules;
31 commits whose lines were later rewritten are counted as shared): of 204 guard commits, 138 would have touched
one family module, 14 several, 21 the shared file. Linux group rebuilds per leg from guard edits: 1,836
(204 x 9) -> 1,102 (2 to 4 of 11 groups for 142 commits, 11 for 52); macOS 2,652 -> 1,460.

## 4. The host-group split (implemented)

`bindings/merged_groups.json`, along the clusters above (same members, sources and flags; link units only):

| before | after | closure files |
|---|---|---:|
| `_mojolearn_native_host` (7 members, 702) | `_mojolearn_native_host`: core, linalg, estimators, metrics, preprocessing, solver | 313 |
| | `_mojolearn_native_classical_host`: runtime_classical | 443 |
| `_mojolearn_native_tokenizer_host` (6 members, 741) | `_mojolearn_native_tokenizer_host`: tokenizer | 656 |
| | `_mojolearn_native_series_host`: tsa, arima, forecast, resample, x_metrics | 117 |

The kept stems hold the core host binding (`_mojolearn_native_host.so`, named by packaging tests) and the tokenizer
host (`_mojolearn_native_tokenizer_host.so`, the forest boundary file), so those file names do not move. Consumers:

- `tools/merged_bindings.py` `member_file`: the merged file that holds a member, from the manifest or an installed index.
- `tools/release_incremental_gate.py` `HOST` and `tools/qualify_release_host_boundary.py` (installed index) name the
  tokenizer host's file through it instead of the stem.
- `tools/release_github_build.py` `unit_peak_gib`: a stem with no measured `UNIT_PEAK_GIB` row plans at the largest
  measured row of its tier and vendor (14 GiB host, cuda and hip), not the 48 GiB whole-directory peak; a split only
  removes members, so the largest measured group bounds it. Its first build records its own peak; raise or add the
  row then. The two kept rows stay (measured on a superset; never lowered).
- the old package's light-verifier reference: unchanged then (it and its generator were deleted with the old package).
- `tools/test_box_merged_verify.py` counts groups from the manifest.
- Packaging (`_mojolearn_*_host.so` globs), the loader index, `bindings/merged_build.sh`,
  `bindings/linux/build_sets.sh`, `tools/release_reuse.py`, `tools/release_host_composition.py`,
  `tools/development_build.py` and `bindings/development_groups.json` (same member set) already follow the manifest.

Expected effect (`scope.py`, 4,830 `.mojo` commits since 2026-10-04): host closure files recompiled per commit
868.5 -> 765.1 (-12%); largest host closure 739 -> 656; host full build 2,857 -> 2,954 files in 7 groups instead
of 5 (+97 files compiled twice, the shared core of the split groups). On the GitHub legs each group is its own
shard, so the host wall time is bounded by the slowest group: today 1,563 s median for `_mojolearn_native_host`;
after, two compiles of 313 and 443 files. Their seconds and peaks are measured by their first build.

## 5. One-time cost and per-change scope

- **One-time:** every closure changes once (the shared guard file shrank, all 81 binding files gained two lines,
  and the host groups have new stems): the first build after this lane misses every group (15 macOS, 11 per Linux
  leg), and every identity lane's closure changes once, so the next `tools/record_identity_column.sh` re-records all
  lanes (513) on each column. Bits do not change (module boundaries only), so the re-record must reproduce the
  admitted digests; a mismatch is a bug.
- **After:** a family-local refusal or tombstone rebuilds 2 to 4 of 11 Linux groups (2 to 5 of 15 on macOS) and
  re-records only the lanes whose closure holds that family's bindings (3 to 19 of 81 bindings), where it rebuilt
  9 of 9 / 13 of 13 and re-recorded every lane; a shared guard edit still rebuilds everything. A change inside the
  runtime classical host or the tokenizer host compiles 443 / 656 files instead of 702 / 741, and a change to
  their small neighbours compiles 313 / 117.

## 6. The 2026-11-07 split: the classical and tokenizer hosts by family

Lane post-split-host-groups, on main at bc4ecd4518. Static, like sections 1 to 5: nothing was compiled.

**Why.** On the 0.8.66 macOS wheel build (release run e, `macos-bincache/provenance/provenance.tsv`, column 5)
`_mojolearn_native_classical_host` took 8,163 s and `_mojolearn_native_tokenizer_host` 8,119 s (0.8.65: 4,282 and
4,214 s), then `_mojolearn_native_x_host` 2,540 s; every other host group took 54 to 1,005 s. The Mac builds its
groups four at a time, heaviest first, so the wheel cannot finish before its longest group. Each of the two was one
member after section 4, and the native entry point program (plan NATIVE_ENTRY_POINTS_AFTER_0866 (git history)) had
added most of its code to them. The same two members compiled alone, one worker, in 1,020 s (5.93 GiB peak) and
1,131 s (5.08 GiB) on the same Mac that day (development cache, `~/.cache/mojolearn-development/peaks/`): the
release's 8x comes from four such compiles paging together on 16 GiB (plan section 4, lesson 11).

**What moved.** Each member registered many independent C entries; they now register in their own bindings, one
merged group each (preprocessing and linear share one), so each group is one `mojo build` of only what its entries
reach:

- `classical_native_call` stays one entry. Its tree, density, saved-model inference and host archive branches and its
  `family_*` branch (with the coded routes) moved unchanged into `bindings/classical_trees_door.mojo` and
  `bindings/classical_family_door.mojo`, registered by `_mojolearn_runtime_trees_host` and
  `_mojolearn_runtime_family_host` as `trees_native_call` and `family_native_call`. The classical door hands them the
  caller's own argument tuple (`PyObject_Call` of the entry, no Python frame), so the steps, their order, the contexts
  and the error mapping are the ones it ran before. Import setup retains the two entries in the classical connection
  context (`bindings/mojolearn/_native_classical_bridge.py` `_classical_doors`); `src/core/classical_door_routes.mojo`
  (a leaf) names which operations go where, so `family_native` and `trees_public_native` left the classical compile.
- The other entries moved as they were: the same function under the same name. The tokenizer host keeps a native
  refusal under every moved name (`runtime_classical_unavailable_c`, the 0.8.60 classical precedent), and
  `host_surface.HOST_IMPORT_ALIASES` replaces each with its owner's entry at import, one spec per owner, the
  classical owner first. The ownership witness `tokenizer_host_runtime_classical_abi` is 2: an older tokenizer that
  registers the moved entries itself is refused with the complete-layout message.
- Types: every Python type stays registered where it was (the classical host for the resident tree types, the
  compiled-binding snapshot, the scaler snapshot and the linear-algebra pin; the tokenizer host for its neural and
  generation types), because import setup loads those owners first; the two whose only allocator moved
  (`ParallelByteOwner`, `RemoteStateLifetime`) moved with it, under lookup-guarded registrars.
- `_mojolearn_native_x_host` gave its byte LM, model-selection and manifold members to
  `_mojolearn_native_orchestration_host` (link units only).

**The groups.** Closure files: the closure-v2 walk (`tools/compile_closures.py closure_of`). Reachable functions: the
union over the binding's exports of `tools/lane_select.py` `_MojoDefGraph` closures (it does not see the indexed
`neural_block_c[i]` / `causal_public_c[i]` registrations, before or after, so the two neural rows are low). Expected
seconds: the parent's measured single-worker seconds per reachable function (classical 1,020 s / 6,207, tokenizer
1,131 s / 5,711; 0.164 and 0.198 s), times the group's functions; the x groups from their members' measured
single-worker seconds (development runs mac-n1, mac-n11, mac-n13, the largest of each). A group's functions are
the union over its members. A linear share of a superlinear compile, so an
upper estimate; the first build measures each group.

| group | members | closure files | reachable functions | expected s, one worker (Mac) |
|---|---|---:|---:|---:|
| `_mojolearn_native_classical_host` | runtime_classical | 163 | 789 | 130 |
| `_mojolearn_native_classical_trees_host` | runtime_trees | 316 | 2,156 | 355 |
| `_mojolearn_native_classical_family_host` | runtime_family | 353 | 3,148 | 520 |
| `_mojolearn_native_classical_prep_host` | runtime_prep, runtime_linear | 210 | 2,229 | 365 |
| `_mojolearn_native_classical_decomp_host` | runtime_decomp | 217 | 1,700 | 280 |
| `_mojolearn_native_tokenizer_host` | tokenizer | 322 | 2,247 | 445 |
| `_mojolearn_native_catalog_host` | runtime_catalog | 334 | 866 | 170 |
| `_mojolearn_native_xseq_host` | runtime_xseq | 289 | 1,914 | 380 |
| `_mojolearn_native_byte_trainer_host` | runtime_byte_trainer | 267 | 1,165 | 230 |
| `_mojolearn_native_parallel_host` | runtime_parallel | 383 | 2,132 | 420 |
| `_mojolearn_native_neural_doors_host` | runtime_neural | 223 | 1,381 | 275 |
| `_mojolearn_native_orchestration_host` | byte_lm, runtime_model_selection, runtime_manifold | 287 | 2,222 | 190 |
| `_mojolearn_native_x_host` | x_linear, x_cluster, x_neighbors, x_decomp, x_prep, x_ann | 342 | 4,321 | 340 |
| before: `_mojolearn_native_classical_host` | runtime_classical | 488 | 6,207 | 1,020 measured |
| before: `_mojolearn_native_tokenizer_host` | tokenizer | 691 | 5,711 | 1,131 measured |

The largest expected group is about 520 s on one worker, against 1,020 and 1,131 s for the two it replaces. At four
builds at a time the release saw 1.8x to 8x its single-worker seconds per group (neural host 1,005 s, x host 2,540 s,
the two giants above); a group of 0.5 to 3 GiB does not page with three others beside it, so the release should
see the low end of that range. The host set grows from 7 to 17 groups on both platforms (the Linux sets read the
same manifest); `tools/release_github_build.py` mints 24 upload-slot jobs per set (4 identical + 17 host compiles +
the assemble job), and every new group's sizing row starts at its parent's peak until its first build records its own.

**One-time cost.** Every split group is a new compile key, and the tokenizer host is in every lane's closure, so the
first build after this lane misses all 17 host groups on every platform and the next identity record re-records
every lane whose closure holds any of the twelve split bindings (in practice every lane). Bits do not change: the
same functions compile from the same sources with the same flags into different link units, and the two doors run
the moved branches unchanged; a digest that differs is a bug.

**Was regenerated after the first compile (the old package's light-verifier reference and its generator were
deleted with it):** the sizing rows above from measured peaks, and this table's expected seconds from the measured
ones.

## 7. The 2026-11-28 regroup: one release family per merged file

A release rebuilds and re-records only the families that changed (`bindings/release_families.json`,
`tools/release_families.py`). A merged file is one `mojo build` and one `.so`, so a file that held two families tied
them: a build of either rebuilt the other's bytes. Until this regroup every family was tied to `shared` that way.
After it no merged file held bindings of two families, on any directory set; the release-families check
(`merged_span_problems`, deleted with the merged groups) refused one that did.

**The rule that kept memory bounded.** Every group is a subset of exactly one group it was split from. No two
members compile together that did not already, so each compile's peak is at most its parent's measured peak
(the rule of sections 4 and 6). `tools/release_github_build.py` plans each new group at its parent's row.

| set | before | after | what left which group |
|---|---|---|---|
| fast, identical | 4 | 10 | `_mojolearn_native` keeps `_mojolearn` (shared); `_native_linear`, `_native_prep` left it. `_native_kernel`, `_native_series` left `_native_trees`. `_native_tokenizer`, `_native_decomp` left `_native_cluster`. `_native_sequence` (neural) is unchanged |
| host | 18 | 29 | `_native_linear_host`, `_native_prep_host` left `_native_host` (now `_mojolearn_core_host` alone). `_native_classical_linear_host` left `_native_classical_prep_host`. `_native_x_metrics_host` left `_native_series_host`. `_native_kernel_host`, `_native_cluster_host` left `_native_forest_host`. `_native_byte_lm_host`, `_native_manifold_host` left `_native_orchestration_host` (now model selection alone). `_native_x_linear_host`, `_native_x_decomp_host`, `_native_x_prep_host` left `_native_x_host` (now the cluster members) |

On macOS a device group is written as `<stem>` and `<stem>_m1` by compile flags, as before; both are subsets of the
group. `_mojolearn_native_prep` has only Metal 1 members, so only `_mojolearn_native_prep_m1.so` exists there, and
`_mojolearn_native_trees_m1.so` now holds `_mojolearn_x_trees` alone (the registered device-free glue of
`bindings/linux/device_glue.py`, which `bindings/macos/check_gpu_embedded.py` audits through its delegates).

**What it costs.** 49 merged compiles per Linux set instead of 26 (`MERGED_JOBS_PER_SET` 24 -> 56), and the code
members share (the standard library, the common kernels) is embedded once per file, so the wheels grow. The size
is known only from a build: `bindings/linux/pack_wheel.py` fails a wheel over its PyPI limit. Groups of one family
that were split only because their parents differed (the two prep host groups with `_native_x_prep_host` and
`_native_x_metrics_host`; the linear host groups) may be combined once a build has recorded their peaks.

**The metrics and linalg families (2026-11-28, lane lane-loads-2).** `metrics` (the four metrics bindings) left the
`prep` family and `linalg` (`_mojolearn_solver`, `_mojolearn_linalg` and their host twins) left `linear`, because
scoring and linear algebra are loaded far beyond the scalers and the GLMs. Each took its own files, again a subset
of the group it left: `_native_metrics` (metrics, x_metrics) left `_native_prep`; `_native_linalg` (solver, linalg)
left `_native_linear`; `_native_metrics_host` left `_native_prep_host`; `_native_linalg_host` left
`_native_linear_host`. Device sets 10 -> 12 groups, host 29 -> 31; 55 merged compiles per Linux set
(`MERGED_JOBS_PER_SET` 56 -> 64). On macOS `_mojolearn_native_linear` and `_mojolearn_native_metrics` have only
Metal 1 members (their `_m1` files alone); `_mojolearn_native_linalg` has none.

**Coordinate descent is linear's again (2026-12-02, lane untangle-bridges-2).** Once the linkage left for
`_mojolearn_linkage` (cluster), `_mojolearn_solver` held only coordinate descent (`cd_fit`, `cd_predict`: Lasso,
ElasticNet), linear's own solver, connected only by the linear bridge; 112 lanes loaded `linalg` through it alone, every
one of them already `linear`'s. `_mojolearn_solver` returns to `_native_linear` and `_mojolearn_solver_host` to
`_native_linear_host`, the groups they compiled in before the split (peaks bounded by those pre-split groups);
`_native_linalg` / `_native_linalg_host` keep `_mojolearn_linalg` / `_mojolearn_linalg_host` alone. Same sources and
flags, no bit change.

**How a member is found at import, and why each still resolves.** Nothing in the package or the packers names a
group stem; each path below reads the directory's `_mojolearn_merged.json`, which `bindings/merged_build.sh` writes
from this manifest (`tools/merged_bindings.py index`), or lists files.

| path | where | resolves through |
|---|---|---|
| a member's own `<name>.so` (development, bisecting) | `_merged.binding_path` | the file; it wins over a merged one |
| `from . import _mojolearn_x` in the package directory (macOS fast) | `_merged.MergedFinder`, `_backend` `_CANONICAL_PATHS` | `_merged.merged_file(directory, name)`: the index |
| the `identical/` tier and the Linux vendor sets (`cuda/<arch>/`, `hip/<arch>/`, with `identical/` below) | `_backend` explicit load | `_merged.binding_path(tier_dir, name)`: the index of that directory |
| host bindings, the door bindings loaded by path, and the runtime owners connected by `HOST_IMPORT_ALIASES` | `_backend.load_host_module`, `door_host_binary_path` | `_merged.binding_path(host_dir(), basename)`, `_merged.merged_members(host_dir())` |
| which host bindings are built | `_backend` host listing | `_mojolearn_*_host.so` in `host/` plus `merged_members`; every host stem still ends in `_host` |
| vendor plugin wheels (`mojolearn-nvidia`, `mojolearn-amd`, the PTX set) | `gpu_plugins.py` | the plugin's manifest rows per merged file with their `members`, and the hash of each directory's index |

The packers check the same thing before staging: `tools/merged_bindings.py check-index` refuses a directory whose
index does not name exactly the plan's files and members, and `bindings/linux/merged_layout.py` and
`bindings/check_ext_lists.py` compare the members with the packing lists. Each member already loads from a file
of its own in the development layout (`bindings/development_groups.json`, one member per unit), so a member does
not depend on sharing a file with its former neighbours.

## 8. The 2026-11-28 composition split: a family host holds its own family

A member's door (`bindings/member_<family>_boundary_door.mojo`, providers/python/ until lane SPLIT) imports its family's own doors, so a binding
that can nest a member of any family compiles every family. Three hosts did: the model selection host (`shared`), the
trees host (Voting, Stacking, MultiOutput, OneVsRest, CalibratedClassifierCV, Bagging, AdaBoost, the model-agnostic
explainers, and the archive readers that restore any estimator) and the prep host (IterativeImputer, RFE). A change in
any family therefore changed the trees and prep binaries.

`_mojolearn_runtime_composition_host` (merged file `_mojolearn_native_composition_host`, release family `shared`) now
carries those estimators. The split is static: the owners moved whole, the member calls inside them are the same
compiled calls, and nothing is looked up at run time that was not before.

| entry | door | what it serves |
|---|---|---|
| `composition_native_call` | `bindings/classical_composition_door.mojo`, `bindings/trees_composition_native_door.mojo` | the `trees_public_meta_*`, `trees_meta_*`, `trees_public_boost_*`, `trees_boost_*`, `trees_agnostic_*` and bagging-member operations, and `host_archive_predict[_proba]`, `host_archive_model`, `host_archive_load`, `host_archive_classical_model` |
| `prep_composition_native_call` | `bindings/prep_composition_native_door.mojo` | IterativeImputer and RFE |

`classical_native_call` forwards a composition operation to `context["classical_composition_door"]` exactly as it
forwards the tree and family operations; which operation is one is a range test on its leaf code
(`src/core/classical_door_routes.mojo`); for the `trees_*` composition leaves it is run once, when the operation table
is built, and stored in its `doors` column (`src/core/native_operation_codes.mojo`), which the classical door and the
composition door read on a call.
IterativeImputer and RFE call `prep_composition_native_call`, resolved once at
import (`bindings/mojolearn/_native_prep_encode_bridge.py` `connect_composition`). DART and RandomTreesEmbedding share
the boost owner's file and operation names with Bagging and AdaBoost, so they are served there too.

Two general entries left the prep host for the shared classical host in the same change, because every classical
family calls them: `labels_native_call` (label encoding) and `standard_scaler_attribute_call` (the generic public
attribute read, now `bindings/classical_public_attribute_door.mojo`).

Import closures (text pass over import lines): trees host 1,499 -> 481 files, prep host 1,449 -> 392, composition host
1,499; no member door is reachable from the trees or prep host. Files in two or more non-shared families: 1,708 -> 902.

## 9. The 2026-11-28 family host split: one release family per family door

`_mojolearn_runtime_family_host` (release family `kernel`) registered `family_native_call`, whose one dispatcher
(`bindings/family_native_door.mojo`) routed twenty-two owners of five release families by the owner word of the
operation table (`family_route`). Its closure therefore held clustering, kernel methods, linalg and metrics together,
and a change in any of them changed the one binary.

Each owner now compiles in the host binding of its release family. The owners moved whole: every branch, the
estimator-argument step and the cluster refusal are the text that ran in the one dispatcher, in the same order.

| entry | binding (merged file, release family) | door | owners |
|---|---|---|---|
| `family_native_call` | `_mojolearn_runtime_family_host` (`_mojolearn_native_classical_family_host`, kernel) | `bindings/classical_family_door.mojo`, `bindings/family_native_door.mojo` | FR_KM, FR_SVM, FR_SVC, FR_GP; the context forwards FR_MSEL and FR_MANI |
| `family_cluster_native_call` | `_mojolearn_runtime_cluster_host` (`_mojolearn_native_classical_cluster_host`, cluster) | `bindings/classical_cluster_door.mojo` | FR_DENSITY, FR_KMEANS, FR_XC, FR_XN, FR_HDBSCAN_PUBLIC, FR_CFA, FR_CFB, FR_MIX |
| `family_metrics_native_call` | `_mojolearn_runtime_metrics_host` (`_mojolearn_native_classical_metrics_host`, metrics) | `bindings/classical_metrics_door.mojo` | FR_METRIC, FR_MCLS, FR_MEXP |
| `family_linalg_native_call` | `_mojolearn_runtime_linalg_host` (`_mojolearn_native_classical_linalg_host`, linalg) | `bindings/classical_linalg_door.mojo` | FR_CHOL, FR_LOW, FR_LINALG_OPS |
| `family_parallel_native_call` | `_mojolearn_runtime_parallel_host` (`_mojolearn_native_parallel_host`, shared) | `bindings/classical_parallel_door.mojo` | FR_PAR_PUBLIC, FR_PAR_RUN |

`classical_native_call` forwards a `family_*` operation to `context["classical_<family>_door"]` exactly as it forwards
the tree and composition operations. The door of every operation is resolved once per process, when the operation
table is filled, into its `doors` column (`src/core/native_operation_codes.mojo` `OP_DOOR_*`, `family_route_door`); a
call reads that one word, which replaces the route read and compares and the tree leaf's range tests. A `family_*`
name the table does not hold goes to the door its prefix names, for that owner's own unknown-operation text.

The parallel drivers run an owner of any family, so they are in the shared parallel host, and that host compiles the
four family dispatchers: `family_par_run` with a family owner (owner entry None) calls the owner by a static call, as
it did inside the one dispatcher. Nothing is added to a driver call. The four family hosts each compile their own
family only; the parallel host, like the composition host, holds every family.

The boundary owner types moved with the entry that allocates them: KMeans, KernelDensity, DBSCAN, agglomerative and
HDBSCAN query records to the cluster host, the pooled forest owner to the parallel host; the GP and SVR prepared types
stay in the family host. Each is still registered by one binding.

Left in the kernel host by file: `bindings/svm_mixture_native_door.mojo` (FR_SVM) serves LinearSVC and LinearSVR's
queries (linear family) and `GaussianMixture.sample` (cluster) from one file. Left in the linalg host by file:
`family_rs_*` (resampling) and `family_pg_*` (parallel graph) share `bindings/linalg_ops_native_unpack.mojo` with the
linalg functions.

## 10. The 2026-11-28 device binding split: a second family's estimator leaves a device binding

Two device bindings and their host twins compiled an estimator of a second release family, so a change to either
family rebuilt and re-recorded both. Each moved estimator now has bindings of its own family; the entry bodies moved
character for character, under the same Python-visible entry names; only the read-back probes are new.

| estimator | was | now (merged file, release family) | kernels' compile flags |
|---|---|---|---|
| IsolationForest | `_mojolearn_svm`, `_mojolearn_svm_host` (kernel) | `_mojolearn_iforest` (`_mojolearn_native_trees`), `_mojolearn_iforest_host` (`_mojolearn_native_forest_host`), trees | as before: neither binding is a `darwin_metal1` member |
| single linkage (AgglomerativeClustering's Boruvka route) | `_mojolearn_solver`, `_mojolearn_solver_host` (linalg) | `_mojolearn_linkage` (`_mojolearn_native_cluster`), `_mojolearn_linkage_host` (`_mojolearn_native_cluster_host`), cluster | as before |

The host code moved with them: `src/isolation_forest/iforest_host_impl.mojo`, `iforest_host_binding_run.mojo`,
`forest_io_host.mojo`, `iforest_binding_run.mojo` (out of `src/svm/`), `src/hierarchy/linkage_fit_host_impl.mojo` (out of
`src/solver/`). The svm and solver host bindings' `_index` helpers are leaves both twins import
(`bindings/host_index_unpack.mojo`, `bindings/host_solver_index_unpack.mojo`). The entries are published under the same
(tier, vendor) keys, and the process state they use is named SharedSlots (the resident forest stores, the entry and
member tables, the solver DeviceContext slot the linkage launches on), so nothing is held per binary. The trees and
cluster merged groups now compile a binding they did not compile when their peaks were recorded; their recorded device
peaks are withdrawn in `tools/release_github_build.py` until a build records them.

Lane binding-split-2 (2026-11-28) split `_mojolearn_estimators` and `_mojolearn_estimators_host` (linear) the same way:

| estimators | was | now (merged file, release family) | kernels' compile flags |
|---|---|---|---|
| PCA, TruncatedSVD (and the PCA / TruncatedSVD member entry) | `_mojolearn_estimators`, `_mojolearn_estimators_host` (linear) | `_mojolearn_decomp` (`_mojolearn_native_decomp`), `_mojolearn_decomp_host` (`_mojolearn_native_x_decomp_host`), decomp | as before: `darwin_metal1` members, as the estimators binding is |
| DBSCAN, KernelDensity, the labeled-reference queries of DBSCAN and AgglomerativeClustering (and their member entries) | `_mojolearn_estimators`, `_mojolearn_estimators_host` (linear) | `_mojolearn_density` (`_mojolearn_native_cluster`), `_mojolearn_density_host` (`_mojolearn_native_cluster_host`), cluster | as before |

The host bodies left `src/glm/estimators_host_impl.mojo` (which compiled every family's host body into each binding that
imported one) for `src/decomposition/decomp_host_impl.mojo` and `src/dbscan/density_host_impl.mojo`; `_positive` for
`src/core/estimators_host_positive.mojo`; the estimators host's `_index` for `bindings/host_estimators_index_unpack.mojo`.
Both new device bindings launch on the estimators binding's named DeviceContext slot
("MojolearnEstimatorsContext*V3", `src/decomposition/mojolearn_decomp_run.mojo`, `src/dbscan/mojolearn_density_run.mojo`), and
`estimators_store_v1` is exported by the estimators and density bindings over the one named store. The estimators host
binding's saved-model copies (the scalers' transforms, `cd_predict`, the kernel methods' predict and transforms) are
deleted: the preprocessing, solver and kernel methods host bindings ship and serve the same entries. The decomp device
group's recorded peak is withdrawn; the host groups keep theirs (DOUBT, `tools/release_github_build.py`).

Lane binding-split-3 (2026-11-28) split `_mojolearn_metrics` and `_mojolearn_metrics_host` (metrics) the same way:

| estimators | was | now (merged file, release family) | kernels' compile flags |
|---|---|---|---|
| SpectralClustering, SpectralEmbedding (`spectral_native_api_v1`, `spectral_predict_count`, the spectral member entry) | `_mojolearn_metrics`, `_mojolearn_metrics_host` (metrics) | `_mojolearn_spectral` (`_mojolearn_native_cluster`), `_mojolearn_spectral_host` (`_mojolearn_native_cluster_host`), cluster | as before: `darwin_metal1` members, as the metrics binding is |
| UMAP (the four UMAP exports, the UMAP operations table, `umap_native_key`, the manifold member entry) | `_mojolearn_metrics`, `_mojolearn_metrics_host` (metrics) | `_mojolearn_umap` (`_mojolearn_native_decomp`), `_mojolearn_umap_host` (`_mojolearn_native_x_decomp_host`), decomp | as before |

Two bindings, not one: the spectral lanes never execute UMAP, and UMAP calls no entry of the spectral binding (its
spectral start compiles the spectral kernels it needs into its own binary). The metrics bindings keep the cluster
label-pair table (`_publish_cluster_ops`, the half of `_publish_umap_ops` that was not UMAP's) and `umap_numeric_mode` as
a tier read-back alias. The resident store both members share (`src/metrics/metrics_store.mojo`) stays one named slot on
the metrics DeviceContext slot ("MojolearnMetricsContext*V3"); both new device bindings publish it under the same
(tier, vendor) key with the shared table's entry, so the second publication is the idempotent repeat
`src/core/entry_table.mojo` accepts. The metrics host's `_index` is the leaf `bindings/host_metrics_index_unpack.mojo`; each
host binding's sabotage probe answers for its own oracles.

Lane metrics-split-1 (2026-11-28) took the estimators' score part out of the same two bindings:

| entries | was | now (merged file, release family) | kernels' compile flags |
|---|---|---|---|
| `accuracy_score`, `accuracy_score_weighted`, `r2_score`, `r2_score_weighted` (the estimators' `score()`), the native R^2 table (`src/core/metrics_entry_table.mojo`) | `_mojolearn_metrics`, `_mojolearn_metrics_host` (metrics) | `_mojolearn_score` (`_mojolearn_native_score`), `_mojolearn_score_host` (`_mojolearn_native_score_host`), shared | the metrics binding's (a `darwin_metal1` member; the host column's `build_host_family.sh`) |

Every estimator family's hub imports `bindings/mojolearn/_metrics_common.py`, which connected the whole metrics binding
for these four entries and the R^2 table it published; it now connects the score binding, and the metric functions'
owner (`_metrics_door.py`) connects `_mojolearn_metrics` itself. The four Python entries are one body for both bindings
on each column (`bindings/score_entries_pack.mojo`, `bindings/score_entries_host_pack.mojo`; `_want` is the leaf
`bindings/metrics_params_unpack.mojo`); the metrics bindings still register them for `mojolearn.metrics`. The R^2 table
is published by the score bindings only: `src/core/entry_table.mojo` refuses a second publication of a key with other
endpoints, and its native readers (the x_linear fold scores, the sequence scores, the members, the search RUN) are
estimator paths. The score device binding launches on the metrics DeviceContext slot ("MojolearnMetricsContext*V3").
Its kernels' host-list bodies (`accuracy_score_host`, `accuracy_score_weighted_host`, `r2_score_host`,
`r2_score_weighted_host`, `regression_error_host`) left `src/metrics/estimator.mojo` for `src/metrics/score_estimator.mojo`
and the address loads left `src/metrics/mojolearn_metrics_run.mojo` for `src/metrics/metrics_loads_run.mojo`, so the device
score binding's source closure holds no other metric's kernel. The score host binding still compiles
`src/metrics/host/metrics_oracle.mojo` and `src/metrics/host/classification_oracle.mojo` whole (DOUBT: a host oracle edit
rebuilds it).
The metric programs the score runs (accuracy's COUNT tail and the R^2 programs) are `_mojolearn_x_metrics`, one
program runner executed whole by every estimator's score: lane audit-8 (2026-11-28) moved `_mojolearn_x_metrics` and
`_mojolearn_x_metrics_host` to the `shared` family, and `_mojolearn_native_metrics` split into `_mojolearn_native_metrics`
(`_mojolearn_metrics`) and `_mojolearn_native_x_metrics` (`_mojolearn_x_metrics`), each a subset of the group it left
(the host twin `_mojolearn_native_x_metrics_host` already stood alone). A metric function edit no longer records the
estimator lanes; an x_metrics runner edit records every lane, as it executes in every score.

Lane binding-split-e-1 (2026-11-28) took DART out of the x_trees bindings, which every tree, forest, boost and meta
lane loads for its glue (one family, but a DART kernel edit rebuilt and re-recorded all of them):

| entries | was | now (merged file, release family) | kernels' compile flags |
|---|---|---|---|
| the DART entry (`publish_x_trees_dart_device` / `publish_x_trees_dart_host`: round, predict, kept forest) and the DART member entry (`dart_member_publish_image`, member family 17) | `_mojolearn_x_trees`, `_mojolearn_x_trees_host` (trees) | `_mojolearn_dart` (`_mojolearn_native_trees`), `_mojolearn_dart_host` (`_mojolearn_native_forest_host`), trees | the x_trees binding's (`bindings/build_dart.sh` is `build_x_trees.sh`; a `darwin_metal1` member as x_trees is) |

Both are published under the x_trees glue key (`x_trees_glue_vendor`) and found by (tier, vendor); the DART
DeviceContext ("MojolearnXTreesDartContextV3"), the DART table and the member store are named SharedSlots. The DART
round's glue operations (positive codes, softmax, `x_trees_dart_thresholds`, `x_trees_dart_rescale`) stay in the x_trees
glue table, so DART still loads x_trees. RandomTreesEmbedding has no entry of its own in any binding: its kernels are
x_trees glue operations (`x_trees_leaf_numbering`, `x_trees_onehot_leaves`, apply, uniform) and the ExtraTrees fit of
`_mojolearn_trees`. Python connects `_mojolearn_dart` when the first DART class registers
(`_native_trees_bridge.register_boost`).

## 11. The 2026-11-29 nlme split: one family in four units by width and objective

Lane nlme-light-1 (src/nlme/unit_abi.mojo; inventory ~/mojolearn-evidence/briefs-20261129/nlme-light-1-work/instantiations.md).
`_mojolearn_native_nlme` (identical, every GPU target) and `_mojolearn_native_nlme_host` did not compile inside a 15 GiB
runner: the weight is instantiation (third-order jets of up to 120 lanes, every PK closed form inlined at every
subject pass), at three derivative widths, with both objective variants in every backend, and the GPU binary also
compiled the whole host column for `device='cpu'`.

| unit (GPU / host) | serves | share of the per-tier weight (rough, linear) |
|---|---|---:|
| `_mojolearn_nlme` / `_mojolearn_nlme_host` | the door, NM-TRAN; MK every method; MK3 FO/FOCE/FOCEI/SAEM, predict, simulate | 22% |
| `_mojolearn_nlme_three_laplace` / `_host` | MK3 Laplace fit | 29% |
| `_mojolearn_nlme_ext` / `_host` | MKX FO/FOCE/FOCEI/SAEM, predict, simulate | 16% |
| `_mojolearn_nlme_ext_laplace` / `_host` | MKX Laplace fit | 39% |

The backends take the objective variant as a compile-time parameter (`NlmeHost[K, L]`, `NlmeDevice[K, L]`), so a unit
compiles only its own. The door's route (src/nlme/route_*.mojo) runs the base unit directly and the others through each
unit's one-entry table (src/core/entry_table.mojo), records, request and result passed by address and moved by swap (the
cross-image heap form of src/checks/cross_image_heap). `device='cpu'` on a GPU installation runs the host units (the
GPU binary compiles no host body). bindings/mojolearn/_pmx_estimator.py loads every unit at import. No group has a
recorded peak; each plans at its tier's largest row in `tools/release_github_build.py` until a build records it.

## 12. The 2026-12-24 split of the metrics function unit: ten units by family and law range

Lane w822 (what the unit held, table by table: `~/mojolearn-evidence/w822/metricsfn.tsv`). In the laptop's rounds r30, r31
and r33 the unit `metricsfn` of the split C library compiled in 1,381, 1,458 and 2,921 s. Its time grew with the
distributions (220 s in r25, 879 s in r27, 1,429 s in r29), and those rounds held 49 of today's 130. The weight is
instantiation: a loop per distribution and method family, a summary loop per distribution, the fits' steps per law.

| unit | tables | public functions | rebuilt by a change of |
|---|---|---:|---|
| `metricsfn` | the metrics, the preprocessing functions, the array order statistics, the numerical utilities, model selection | 142 | the metrics' and model selection's entries; `x_prep/prep_fn_entry.mojo`, `order_stats_entry.mojo`, `utils_fn_entry.mojo` |
| `statfn` | the nineteen tables of `metricsfn/function_rows_f2a.mojo` | 249 | `x_prep/stats_*_entry.mojo` and the programs' words; the laws (kstest reads them) |
| `statfit` | `mojolearn.stats.fit.v1` | 217 | `x_prep/stats_fit*`, `stats_search_step.mojo`; the laws; `core/stats_dist_eval.mojo` |
| `tails`, `tailsmore`, `tailslast` | `mojolearn.special.tails.v1`, `.further.v1`, `.last.v1` | 389, 448, 158 | `core/special_tails_*`; the laws |
| `dists`, `distsmore`, `distslast` | `mojolearn.stats.distributions.v1`, `.further.v1`, `.last.v1` | 490, 616, 177 | `core/stats_dist_*`; the laws |
| `laws` | `mojolearn.stats.objects.v2` | 55 | `core/dist_law_*`; the laws |

THE RANGES (`core/law_ranges.mojo`): 49 laws (norm .. gamma, seven discrete, `core/contin_d64.mojo`'s 36), 56
(`core/contin_laws.mojo`'s alpha .. wrapcauchy), 25 (the later discrete laws, the laws whose tails are an integral). A
function's entry table names its range (the schema templates' `tables`), so the unit follows from the function's path at its
plan and no call compares ranges.

THE SEAMS. A quantile and a draw of the summaries run the tail unit of their range, one call per answered array
(`core/seam_tails.mojo`); a summary step of an object runs the summaries' unit of its law's range (`core/seam_dists.mojo`: no
summary stands in an object's search; the entry is looked up once per range per run, `core/dist_law_host.mojo` `SummaryLoops`);
sobol_indices' plan holds the objects' entry (`core/seam_law_objects.mojo`).

COMPILED TWICE. The method loops of `core/dist_method_loop.mojo` (tail, quantile, density), the 390 of 130 laws in the tail unit
of their range and 387 of them in `laws` too (not poisson_binom's, which is no base of an object, and without the median's and
the draw's methods, which only the summaries name): an object's law comes with the call, `core/dist_law_run.mojo` repeats the tails 64 times in the
search of a quantile and the quantiles and densities 22 times in the search of a mode, and a call through a library boundary
is not put on a repeated path. The scalar bodies (`core/special_tails_eval.mojo`, `core/contin_*.mojo`, `core/discrete_*.mojo`,
`core/tails_d64.mojo`), the shape helpers of `core/special_tails_entry.mojo` and the program glue of `x_prep/` are compiled into
every unit that uses them. A law's formula rebuilds the tail unit of its range and not the two others, which read their laws through
the tables their roots name (`core/law_table.mojo`; lane w1434), the three summaries' units, `laws`, `statfit` and `statfn`; a table's
own admission or results rebuild few.

SIZE (lane w828). By source lines reached (`tools/ops/core_reach_budget.tsv`) `metricsfn` is the largest of the ten (232,692)
and `laws` holds 43,362; `trees` holds 363,114. Lines do not count instantiations: by compiled loops `laws` is the largest of the
ten (387 method loops and the objects' cells). It is not cut by law range: a Mixture may hold components of two ranges, and the
search of its quantile runs every component's tails in each of its 64 rounds, so a unit a range would put a call through a
library boundary in that loop.

## 13. The 2026-12-25 split of the series and statistics units: twelve units by family

Lane w860 (what the two units held, table by table, and every edge between the new ones: `~/mojolearn-evidence/w860/series.tsv`).
In the laptop's round r37 `series` compiled in 1,902 s and `stats` in 1,550 s; on the rented box `series` took 2,570 compiler
seconds, alone at the end of the build. What grew them is instantiation: a loop, and on a GPU column a kernel, per special
function, per filter-design step, per optimizer cell.

| unit | families and tables | public functions | rebuilt by a change of |
|---|---|---:|---|
| `series` | ForecastX, SeqMC, StateSpace; runtime, stationarity | 25 | `tsa/`, `arima/`, `holtwinters/`, `seqmc/`, `statespace/` |
| `signal` | Signal, Fft, SignalSpatial; signal, spectral, cross-spectral, FFT | 85 | `signal/host/`, `signal/device/`, `signal/fn_entry.mojo`, `x_fft/` |
| `filters` | `signal/function_rows_filters.mojo` (designs, responses, transforms, peaks, systems) | 189 | `signal/*_fn_entry.mojo`, `signal/design_*.mojo`, `samples_*`, `line_*`, `pole_*` |
| `image` | ImageFeatures; image, ndimage, medimg, neuralops, feature_extraction.image | 112 | `image/`, `medimg/`, `neuralops/` |
| `special` | special, special.elementwise, special.lse, array.cumulative | 306 | `core/special_elem_entry.mojo`, `special_fn_entry.mojo`, `lse_*`; the bodies `core/special_elem_eval.mojo` imports |
| `specialmore` | groups 1 to 12 of the elementwise table (no table of its own) | - | `core/special_group_run.mojo`, `special_elem_wide.mojo` and every body it imports |
| `speciallast` | groups 13 to 25 | - | the same |
| `stats` | MixedModels, Bayes, Geostat, Covariance, Causal; astro, pde, causal, bayes, chem, geostat, covariance, spatial | 122 | those directories |
| `optimize` | optimize, optimize.search, integrate, stats.density, portfolio (three units since section 14) | 134 | `optimize/`, `portfolio/` |
| `survival` | Survival, Survx, Biomed; survival, scorecard, time-varying Cox, Cox path, ECG | 32 | `survival/`, `survx/`, `biomed/`, `combat/`, `ecg/` |
| `pharma` | Nlme; pharmadev, pharmacometrics, NM-TRAN | 8 | `nlme/`, `pkpd/`, `pharmadev/`, `pmx/` |
| `random` | Copula, RandStream; mcrisk, datasets | 40 | `randstreams/`, `mcrisk/` |

THE SEAMS. The elementwise special functions keep one table and one admission, in `special`; a kernel that stands in a family's
group (`core/special_elem_eval.mojo` `sx_group`) runs in the unit that compiles its half of the groups, one call a run
(`core/seam_special_groups.mojo`, `SPECIAL_GROUPS_LATER` in `core/seam_ids_series.mojo` is the boundary). `order_filter`, `medfilt`
and `medfilt2d` run ndimage's rank filter in `image`, one call each (`image/seam_ndi.mojo`). The seams `stats` answered are
answered by the unit that now holds the code: a transport problem by `optimize`, Sobol' points and program values by `integrate`, the pkpd
table and from_nmtran's values by `pharma`; the condensed distances stay in `stats`.

COMPILED TWICE. The FFT pass (`x_fft/fft_*.mojo`, its host and device files) in `signal`, `filters`, `image` and `stats`; the table
windows' and the coherence's eight loops (`signal/table_windows.mojo`, `samples_run.mojo`) in `signal` and `filters`; the Sobol'
and Halton fills (`randstreams/qmc.mojo`) in `random` and `optimize`, whose launches read them on their own context; the scalar
bodies the directories read of one another (`usermodel/`, `pkpd/bodies.mojo`, `pmx/words.mojo`, `astro/math.mojo`,
`randstreams/stream.mojo`). Their state is in process-wide named slots, so a second copy shares it.

SIZE, MEASURED (box round r40, b24aa6235d, host identical, 32 cores, compiler seconds; the round's own `logs/lib-cpu.log`): series
1,075, optimize 757, pharma 319, stats 300, signal 190, survival 163, random 125, image 92, filters 80, special 56, specialmore
45, speciallast 43. CALIBRATION: the share of loop names this section first estimated by does not predict seconds. A name cost
0.08 to 0.12 s in the special functions, filters and image, about 0.2 in signal, stats, survival and random, 0.5 in optimize and
pharma, and 3.2 in series: what an instance unrolls decides, not how many there are.

## 14. The second cut: series, optimize and the prep unit's memory

Lane w860, 2026-12-25, after round r40. Written, not compiled, not measured: every number below marked "about" is an estimate.

| unit | holds | before | expected |
|---|---|---:|---:|
| `series` | as section 13, less the state-space host run | 1,075 s | about 230 s |
| `kalman` | `statespace/host_run.mojo`, dimension buckets 4 and 8, every operation | in `series` | about 360 s |
| `kalmanwide` | bucket 16: the linear, information and nonlinear filters, the smoother | in `series` | about 250 s |
| `kalmanfit` | bucket 16: the structural models' fit and forecasts | in `series` | about 250 s |
| `optimize` | optimize (differential equations among it), portfolio | 757 s | about 400 s |
| `optsearch` | `mojolearn.optimize.search.v1` | in `optimize` | about 250 s |
| `integrate` | integrate's quadrature and boundary problems, stats.density | in `optimize` | about 170 s |
| `prep` | as before, less its host stages | 428 s, 56.1 GiB | about 100 s, 2 to 4 GiB |
| `stagebase` .. `stagelast`, `stagefunctions` | the files `x_prep/host/stages.mojo` names, by range of op words (`core/host_stage_ranges.mojo`) | in `prep` | about 50 to 90 s, 7 to 9 GiB each |

SERIES. The state-space host run instantiates every filter, smoother and structural fit at three widths, and a width's matrix
products unroll lane by lane (`statespace/arith.mojo` `tdot`). It was found by elimination: `seqmc`'s checks compile in 28 s, the
unit that holds the ARIMA bodies too in 114, and the GPU columns, which have no host run, take 254 to 331. The split by width
assumes seconds in proportion to the width; the halves of bucket 16 are assumed equal. The run is asked once a request
(`statespace/seam_host_run.mojo`). On a GPU column the three units hold nothing.

OPTIMIZE. The parts are estimated by source lines. An older name's or a global search's inner minimization is one call of
`optimize` (`optimize/seam_inner.mojo`). COMPILED TWICE, in `optimize` and `optsearch`: the constrained solver's three launches
(`optimize/rules_fn_run.mojo`), `lsq_covariance`, the plan and request helpers of `optimize/fn_shared.mojo`.

PREP'S MEMORY. `x_prep/host/program.mojo` instantiated one stage runner for each op word: 1,212 in round r40, each unrolling
its family's dispatch (`_host_unit`, `x_prep/units.mojo` `run_unit` and the statistics' twin of it) twice, all in one module.
The peak followed the count: 25.6 GiB at about 397 stages (round r3), 56.1 at 1,212; the GPU columns are 58.0, so the device kernels, a module each, add 2. That the dispatch chain rather than one stage is what fills it is read from that
proportion, not from a profile. A stage is now a C entry reached by its address: a program looks its table up once and a stage is
one read and one call, where it was nine compares and a call (`capi/split/front/x_prep/host/seam_stages.mojo`). The single
library keeps the compares. A native check that imports the runner itself is compiled from the single form and still takes
about 58 GiB.

THE STAGE KERNELS (lane w956, 2026-12-27; written, not yet measured). On a GPU column `prep` still compiled every stage kernel
of the generic launch (`x_prep/device.mojo`): 9.5 GiB against the host's 1.0, and on the 16 GiB laptop that builds the Apple
library more than 16 once a continuous law was six kernels (654 of that kind), before one kernel was linked. A kernel is a
module of its own with a copy of everything it reaches, so the memory follows the kernels' count times what each reaches. They
are cut out by range of op words (`core/device_launch_ranges.mojo`) into the units `launchbase`, `launchrows`,
`launchrowsmore`, `launchlaws`, `launchlawsmore`, `launchlawslast`, `launchfunctions`, `launchfits`, `launchsums` and
the three of the censored fits (`x_prep/launch.mojo`), predicted at 2 to 5 GiB each on Metal and `prep` near 1.5; a stage's generic
launch is one read of a kept address and two calls (one out of line, one by the address) where it was nine compares and a call
(`capi/split/front/x_prep/seam_launch.mojo`). The censored fits' words and `goodness_of_fit`'s tail logarithms (audit w961a) are
two kernels a law; `launchcensored` holds those of codes 0 .. 48, `launchcensoredmaps` 49 .. 104 and `launchcensoredlast` 105 on
(lane w969; before, a unit had one of the two words of every law). On a CPU column they hold nothing. The prediction and what
refutes it: `~/mojolearn-evidence/w956/MODEL.txt`; the sizes of the three are not measured.

WHAT AN EDIT REBUILDS (audit w956a, lane w962; read from the imports, `tools/tests/test_capi_split.py` holds it). A unit's key is
its files' import closure, so what a unit imports decides, not its range. The kernels stand in one file a group of families and a
unit imports its own: `x_prep/launch_base.mojo` and `launch_score_tail.mojo` (`launchbase`), `launch_ktests.mojo` (`launchrows`),
`launch_laws.mojo` (the five units of the laws' rows), `launch_functions.mojo`, `launch_fits.mojo`, `launch_sums.mojo` and
`launch_censored.mojo` (three units). The laws stand in one file a group (lane w969), each group a table of functions
(`core/law_table.mojo` `LawTable`) that a row's kernel takes as a compile-time parameter, and a unit imports the tables of its range:
`core/law_six.mojo`, `law_further.mojo`, `law_maps_first.mojo`, `law_maps_more.mojo` and `law_last.mojo`. The host's stages stand the same way
since lane w962: `x_prep/host/stages_base.mojo` (`stagebase`, `stagemap`), `stages_prep.mojo` (`stagemap`), `stages_cells.mojo` and
`stages_tests.mojo` (`stagecells`), `stages_rows.mojo` (`stagetests`), `stages_functions.mojo` (`stagefunctions`),
`stages_fits.mojo` (`stagefits`), `stages_sums.mojo` (`stagesums`) and `stages_censored.mojo` (`stagelast`). Before, the seven
`stage*` units compiled one file and every edit below rebuilt all seven.

| edited file | host stage units (eight) | stage kernels' units (twelve) |
|---|---|---|
| `core/law_maps_first.mojo` (the first half of the maps) | `stagetests`, `stagelast` | `launchlaws`, `launchcensoredmaps` |
| `core/law_maps_more.mojo` (the second half) | `stagetests`, `stagelast` | `launchlawsmore`, `launchcensoredmaps` |
| `core/law_maps.mojo`, `core/law_gamma.mojo` (what the halves share) | `stagetests`, `stagelast` | those three |
| `core/law_six.mojo` | `stagetests`, `stagelast` | `launchrows`, `launchcensored` |
| `core/law_further.mojo` | `stagetests`, `stagelast` | those and `launchrowsmore` |
| `core/law_last.mojo` | `stagetests`, `stagelast` | `launchlawslast`, `launchcensoredlast` |
| `core/law_kinds.mojo`, `core/law_words.mojo`, `core/law_table.mojo` | `stagetests`, `stagelast` | the five rows' and the three censored |
| `core/law_codes.mojo` (words alone) | those that read a word the edit moves (`tools/ops/mojo_words.py`) | the same |
| `core/contin_laws.mojo`, `core/law_reads.mojo`, `core/special_tails_eval.mojo` | none | none |
| `core/contin_d64.mojo`, `core/discrete_d64.mojo` | `stagetests`, `stagelast`, `stagefits` and `stagesums` | those that import it, `launchbase` never |
| `core/tails_d64.mojo` | all | all |
| `core/special_elem_eval.mojo` | `stagefunctions` | `launchfunctions` |
| `x_prep/stats_ktests.mojo` | `stagetests` | `launchrows` |
| `x_prep/stats_rows.mojo` | `stagetests` | the five rows' |
| `x_prep/stats_censored.mojo` | `stagelast` | the three censored |
| another statistic's file | the unit of its group, and `stagesums` where that calls it | the same |

The host's two units hold every group (`core/law_all.mojo`): their compile is small. The units `laws` and `statfit` hold every
law too. Since 2027-01-01 (lane w1434) `tails`, `tailsmore`, `tailslast`, `dists`, `distsmore` and `distslast` hold their range's
alone, the moments included, which stand a file a group as the laws do (`core/law_moments_further.mojo`, `law_moments_maps.mojo`
and `law_moments_last.mojo`, tables of `core/law_moments.mojo` `LawMoments`); `statfn` holds none: the fits' search is
`x_prep/stats_fit_search.mojo`, which evaluates a law by a stage. AN ADDED LAW (`core/law_codes.mojo`, its note says what to write)
moves no other law's code: the tables are laid out for `ST_DIST_ROOM` codes, and only what holds the last group's laws reads how
many there are. It rebuilds `front`, `tailslast`, `distslast`, `laws`, `statfit`, `stagetests`, `stagelast`, `launchlawslast` and
`launchcensoredlast`; `statfn`, whose derivative rules read the law's row of `metricsfn/rules_laws_table.mojo` (a test that takes a
law by its name); and `evidence`, whose verify runner names every function. `prep` itself imports
no family's units (audit w956a) and, since lane w969, no tail: the p-values of its scorecard's logistic fit and of its `fast`
selectors are stages (`x_prep/score_tail.mojo`, in `stagebase` and `launchbase`), as is the exact Kolmogorov-Smirnov law behind
`ks_2samp`'s asymptotic p-value (`x_prep/ks_tail.mojo`, in `stagetests` and `launchlawslast` beside the rows of that law).

ROOM. 77 units of the 128 `SPLIT_UNIT_SLOTS` allows (64 until lane w956).

## 15. The core's hubs: what a routine edit rebuilds (2026-12-27)

A library compiles every file its imports reach, so a hub imported for one name puts the whole hub behind every edit. Import
the module that holds the name:

| wanted | import | never, for that name alone |
|---|---|---|
| a state made by name, adopted, its record | `core/member_host_make.mojo` | `core/member_host_door.mojo` (the fit and the calls) |
| a state output minted, a state freed | `core/member_state_mint.mojo` | `core/member_state_ops.mojo` (the renderer, the model file) |
| a float's or a text's repr | `core/float_text.mojo`, `core/py_str_repr.mojo` | `core/member_schema_text.mojo` (the schema's types) |
| a function entry's arrays and fields | `core/fn_entry_kit.mojo` | the schema's types |

A new constant of the member ABI or of the schema is its own leaf module, imported by its producer and its reader: a line added
to `core/member_abi.mojo` rebuilds every library, one added to `core/member_schema_types.mojo` every library that reads a schema.
A new operation of the resident store is a leaf too (2026-12-31): its number in `core/xp_dev_<topic>.mojo`, the count leaf
`core/xp_dev_count.mojo` raised, its shape a row of `x_prep/store_transport_schema.mojo` and its body a row of the store's dispatch;
`core/transport_abi.mojo`, which every library compiles, is frozen and `XP_OP_COUNT` with it. The prep unit and the callers' libraries
rebuild, no other (`tools/tests/test_xp_dev_numbers.py`; `tools/ops/untangle_demo.py` scenario `device_op`; `tools/ops/check_hand_numbers.py`
`XP_DEV_OPERATION_END`). A wrapper of several callers belongs in its topic file of `core/io/` once `tools/ops/abi_split_apply.py` is applied;
until then `core/member_device_io.mojo` imports every leaf, and a leaf's edit rebuilds that file's importers.
Since 2027-01-01 a key reads a module of words by the names a library's files import from it (section 16): a word added to a
topic file of `core/abi/` rebuilds the libraries whose files import THAT word, not the topic's other importers, so a file of its
own for each word is no longer what keeps an edit narrow. Import a word by name from the file that states it
(`from core.abi.abi_series import MEMBER_SERIES_MAJOR`); a file that takes the module itself holds every word of it.
A split form that asks the family map for a fixed set of families has a row in `SPLIT_FAMILY_LEAVES` (`tools/ops/capi_split.py`).
`tools/tests/test_untangle_demo.py` holds these import lines; `docs/plans/OPEN_WORK_0.9.2.md` F2 has the counts.

## 16. What each key holds, and what it leaves out (2026-12-28)

A Mojo file is read by every key as its code: its text without comments, docstrings, blank lines and trailing white space
(`tools/ops/mojo_code.py`, the one reader; the digests are `tools/ops/core_reach.py` `code_items`). It is read by its raw
bytes when the reader has any doubt, when the file asks for its caller's place, and under a debug or assertion flag. An equal
key can hide one thing: the line number printed by a crash. Every other file is read by its bytes.

A module whose code is nothing but `comptime` statements and imports (a topic of the member interface, a leaf of numbers) is
read, in each library build key and each verify row key, by the names that library's files import from it: the statements of
those names and of the names they read (`tools/ops/mojo_words.py`, 2027-01-01, which holds the proof; `core_reach.tree_facts`,
`capi_split.verify_keys`). A word added to it, and a word only another library reads, move no key here. A file that reaches the
module any other way (`import m`, `from pkg import m`, a star) holds the whole file, and so does a library no file of which
imports a name of it. The check programs' keys read every file whole.

| key | holds | leaves out, and why |
|---|---|---|
| library build (`core_reach.py`) | its closure, its seam with the front, flags, environment, C compiler, toolchain pin, build steps | verify's data, the other units: no byte of the library comes from them |
| check program (`native_testsuite_cache.unit_fields`) | members, driver, member copies, closure, flags, toolchain, device architecture, ptxas | the built libraries: it opens them when it runs |
| native check (`check_fields`) | its closure, the data files it names (a check that calls the verify: the verify's index), copy, flags, toolchain, timeout, every library's build key | the runner's scripts: a failed row always runs again |
| device check (`verdict_table.compute_device_keys`) | the same, the CPU column's library, a fast column's identical library, GPU model, driver | as above |
| by what it opened (`verdict_table.opened_key`) | all of the check's key but the libraries, and the build key of each library its process opened | the libraries it did not open: it cannot reach one before a library it did open changes |
| verify row (`capi_split.verify_keys`, `verdict_table.verify_key`) | the front, the unit, every unit its lanes can reach, the C runner, the unit's table, references and fixtures by content | the other units' verify data; of the function directory, the entries no test of the unit can ask for (`tools/ops/front_names.py`, which holds the proof, the names rules join at run time among them) |
| verify row by what its lanes opened (`verdict_table.opened_key`) | the front, each library the unit's own process opened, the C runner, the unit's table, references and fixtures, the toolchain pin | the libraries its lanes could reach and did not open: as for a check |
| release column's unit (`tools/release_changed.py`) | the verify key or, when it moved, the front's bytes; the bytes of each library its process opened (no record: every one it can reach, and the CPU library beside a GPU one); the helpers, the runtime, the verify harness, the GPU model and the driver | as above |

What a process opened is said by the loader (`tools/ops/opened_lib.sh` reads it): glibc's `LD_DEBUG=files` on Linux, the GPU
boxes included, and dyld's `DYLD_PRINT_LIBRARIES` on macOS. A native check is one process; the release runs a verify unit's
lanes in one process too (`tools/ops/capi_smoke.sh` `MOJOLEARN_VERIFY_EACH`, `tools/ops/core_verify_column.sh`). With no
such record the row's own key decides, over the whole reach. The verify smoke of the development rounds always does.

## 17. The seven slowest units cut by their entries (2026-12-28)

What a unit's compile costs is the code its root's entries instantiate, not the files it reads: two units that read
299,000 and 302,000 lines compile in 48 and 50 s, and one that reads 297,000 took 395 s (the laptop's host build of
2026-12-28: 79 libraries, 5,464 s; nnrt 407, nnseq 395, decomposition 270, cluster 231, trees 221, metricsfn 190,
lmcausal 186). So a slow unit is cut by its ENTRIES, each entry in exactly one unit, and a cut that only moves imports
saves rebuilds and no seconds. The rules the cuts kept:

- An entry two rows name is compiled by one unit; the other row asks for its address through a seam, ONCE per route
  or function plan (the glue of the tree families, `xtrees/seam_trees_glue.mojo`; UMAP's operations for the graph
  functions, `decomposition/seam_umap_ops.mojo`). A call still goes through the route's EntryRef: nothing per call.
- Families whose rows name each other's entries stay one unit (XCluster and Mixture; Density, Hdbscan and Hierarchy).
- A table of many operations that different routes call is an entry PER GROUP of operations, each in a file of its own
  (`sequence/model_host_dispatch.mojo`, `fits_host_dispatch.mojo`, `layer_ops_host_dispatch.mojo` and their device
  twins; `sequence/neural_model_ops.mojo` THE TABLE'S THREE GROUPS). One source with a compile-time group compiles one
  group per unit too, but every unit reads all three, so an edit of one group moves three build keys.
- A getter read at a layer's or a step's call is never a seam. The block layers' tables are asked once, when a block or
  a model is built, and held in its record (`mamba/nn_block_entries.mojo`): the call reads a pointer.
- A member entry whose operations instantiate different engines is cut into PARTS behind it (`autograd/session_parts.mojo`):
  the route holds each part's entry, the member hands the part its own MemberCall and the slot it looked up, and the
  part answers into that call. One indirect call per method where a direct one was; no second lookup, no list.

| was | now (unit: what its entries are) |
|---|---|
| nnrt | nnrt: the session member (a Session's own operations), gradcheck, seal, the BatchSource seams. nnprogram: a Program's methods. nnprogfit: Program.fit and fit_if. nnowned: the distributed and partitioned programs. nnimport: the import, catalog verification and model_verify tables. nnscvirun: a whole SCVI fit or inference |
| nnseq | nnseq: a Sequential's whole-model operations, the member device store. nnfits: the MLP, RNN and CNN fits and their outputs. nnops: LayerNorm, the MoE block, the class-code cross entropy |
| decomposition | decomposition: the six member families, the decomposition, manifold and estimator-forms tables. linalgfn: linalg, tridiag, eig, matrix, structured, sparse.direct. interpolate. graphfn: the graph table |
| cluster | cluster: XCluster, Mixture, KMeans, ClusterExt, the cluster tables. neighbors: Neighbors, XNeighbors, Graph. density: Density, Hdbscan, Hierarchy, the hierarchy tables. spectral: Spectral, the sparse.linalg tables |
| trees | trees: Forest, Tree, ExtraTrees, Dart, IsolationForest. gbdt: Gbdt, the auto-rate table. explain: Explain and the x_trees glue entry |
| metricsfn | metricsfn: the metrics tables, the splitters and scorers. prepfn: the preprocessing functions, order statistics, utilities. mselcv: the cross-validation tools |
| lmcausal | lmcausal: LmCausal and the two verify captures (one model core). lmhub: the HF models' function tables. nnblocks: the block layers' kernel tables, which nnsession compiled too |

ROOM. 97 units (98 libraries with the front) of the 128 `SPLIT_UNIT_SLOTS` allowed (192 since 2027-01-01, at 130 units); the last unit that holds a member family is at index 52 of the 70 the
owners' byte allows; 44 function rows modules of 70.

TWO NEW TABLES, TWO NEW UNITS (lane w1000, 2026-12-28), appended to the map, so no unit's index moves; neither asks a unit nor answers one:

| unit | table | an edit of it does not rebuild |
|---|---|---|
| sparsemake | `mojolearn.sparse_make.functions.v1`: scipy.sparse's constructors, find, save_npz, load_npz (`formats/sparse_*.mojo`) | formats, whose readers of images and .h5ad files it does not call; the units of `sparse.linalg` and `sparse.csgraph` |
| rotations | `mojolearn.rotation.functions.v1`: scipy.spatial.transform (`astro/rotation_*.mojo`) | stats, which holds mojolearn.astro (float32 kernels it shares no body with) and four more families |

Both read and write a step's words through `core/step_words.mojo`; the units that compile `x_neighbors/graph_par.mojo` (PageRank, Louvain, Leiden, PhenoGraph, PAGA) read their arenas through it too, and no other unit imports it. Both stand on `core/step_run.mojo`, which `decomposition/matrix_balance.mojo`, `hierarchy/dendro_steps.mojo` and `optimize/lsa_body.mojo` import too: a change of that file rebuilds their units as well.

THE STOCHASTIC SOLVERS (lane w1189, 2026-12-30), one unit appended: `sde`, the table `mojolearn.sde.functions.v1` and its rule
(`sde/`). `optimize/stepper_call.mojo`, `stepper_field.mojo` and `rule_arguments.mojo`, what every solver over a caller's function shares,
are compiled by optimize (the ordinary equations) and by sde: an edit of them rebuilds both. An edit under `sde/` rebuilds sde alone.
Since lane S17 (2027-01-01) the unit has a second table, `mojolearn.kinetics.functions.v1` (the public module `mojolearn.kinetics`, reaction
networks: `sde/network*.mojo`), and sdeint's jumps (`sde/jump_*.mojo`). `usermodel/record_writer.mojo` (moved out of `sindy/program.mojo`) and
`usermodel/record_save.mojo` are compiled by sindy and by sde, the second by the other units that answer a program too.

THE CATALOG (lane w1211, 2026-12-31), one unit appended: `catalog`, the table `mojolearn.catalog.functions.v1` (`catalog/`). An edit there
rebuilds catalog alone; it is a family of its own in `tools/ops/layering.json`, so an import of it by a family, or of a family by it, fails
the layering check. The catalog's files are data no key reads. From the floor it compiles the JSON value, the packaged files' lookup
(`core/package_models.mojo`) and the runtime report (`core/runtime_fn_entry.mojo`), whose edits rebuild it beside the front.

FINITE ELEMENTS (lane w1234, 2026-12-31), one unit appended: `fem`, the table `mojolearn.fem.functions.v2` and its rules (`fem/`). An
edit under `fem/` rebuilds fem alone. It compiles the sparse constructors' arena and steps (`formats/sparse_make_run.mojo`,
`sparse_make_body.mojo`, two leaves of the family tools in `tools/ops/layering.json`), `core/step_run.mojo`, the program form of a
caller's function (`optimize/fn_shared.mojo`, `usermodel/`), the words of a linear operator (`operators/words.mojo`) and the text helpers of
the file formats (the leaves `formats/text_parts.mojo`, `svmlight.mojo`, `tokenizer/lm_corpus_files_run.mojo`): an edit of one of those rebuilds one library more than before. Since lane S12
(2027-01-01) `fem.solve` asks two units through the front and compiles nothing of them but their words: the linear algebra unit for a structure
factored again (seam 627) and the spectral unit for a Krylov solve of a matrix known by its product (seam 629, `core/called_words.mojo`). It
answers none.

THE CONVEX LAYERS (lane w1295, 2026-12-31), one unit appended: `cvxlayers`, the table `mojolearn.cvxlayers.functions.v1` and its rules
(`cvxlayers/`). An edit under `cvxlayers/` rebuilds cvxlayers alone. It compiles `optimize/simplex_body.mojo`, `optimize/words.mojo`,
`optimize/rule_arguments.mojo` and `cholesky/trsm_cell.mojo`: an edit of one of those rebuilds one library more than before. The
projection onto a simplex is `core/simplex_line.mojo`, which Sequential's layer sparsemax runs too (`autograd/nn_sparsemax_ops.mojo`):
an edit of it rebuilds cvxlayers and the libraries that hold `sequence/dispatch.mojo`.

ALGEBRAIC MULTIGRID (lane w1204, 2026-12-31), one unit appended: `multigrid`, the table `mojolearn.sparse.multigrid.v1` and its rule
(`multigrid/`). An edit there rebuilds multigrid alone. The cycle is a node of a linear operator (`operators/words.mojo`, `steps.mojo`,
`cells.mojo`, `device.mojo`, `host_run.mojo`), so an edit of the cycle rebuilds every unit that applies an operator: operators, spectral,
linalgfn and multigrid. Products of sparse matrices and the coarsest level's pseudo-inverse are linalgfn's, a Krylov solve is
spectral's, asked through their seams once a level or a call. In turn spectral asks multigrid, once a fit of `SpectralEmbedding` or
`SpectralClustering` with `eigen_solver='amg'`, for the cycle of a Laplacian (`multigrid/seam_laplacian_cycle.mojo`), so an edit of the
setup rebuilds no estimator.

THE SPARSE MATRIX TYPES (lane w1238, 2026-12-31), one unit appended: `sparsearrays`, the table `mojolearn.sparse.arrays.v1` and its rules
(`sparse/`). An edit under `sparse/` rebuilds sparsearrays alone. It compiles, with sparsemake, the conversion between the formats
(`formats/sparse_make_body.mojo`, `sparse_make_run.mojo`, `sparse_matrix.mojo`, `sparse_lent.mojo`, `sparse_values.mojo`): an edit of those rebuilds both, and
an edit of the constructors' entry or of the .npz files rebuilds sparsemake alone. It runs a product through the linear operators' leaves
(`operators/product.mojo`, `steps.mojo`, `cells.mojo`, `device.mojo`, `host_run.mojo`), so it stands beside operators, spectral, linalgfn,
interpolative and multigrid in what an edit of them rebuilds. A dia or bsr matrix is a node of an operator of its own (`ON_BANDED`,
`ON_BLOCKED`).

INTERPOLATIVE DECOMPOSITIONS (lane w1236, 2026-12-31), one unit appended: `interpolative`, the table
`mojolearn.linalg.interpolative.v1` and its rules (`interpolative/`). An edit there rebuilds interpolative alone. It compiles the linalg
request and kit (`gemm/linalg_fn_entry.mojo`), the complex steps (`decomposition/planar_kit.mojo`, `factor_fn_run.mojo`) and the runner of
a linear operator (`operators/`), so an edit of those rebuilds it beside linalgfn. The pivoted column order
(`x_decomp/pivot_order.mojo`) is compiled by linalg and by the units that hold its device kernels, as before.

THE DIFFERENTIAL-ALGEBRAIC SOLVER (lane w1202, 2026-12-31), one unit appended: `dae`, the table `mojolearn.dae.functions.v1` and its
rules (`dae/`). An edit under `dae/` rebuilds dae alone. What it shares with integrate's implicit solvers is compiled by both, and an
edit of it rebuilds both: `optimize/ivp_body.mojo` (the loop over the steps, whose equations are a parameter, `IvpStepper`), its runners
`device_ivp.mojo` and `host/host_ivp.mojo`, `stepper_answer.mojo` (the run and scipy's answer, out of `ivp_fn_entry.mojo`, which dae does
not compile), `ivp_lent.mojo`, `dense_steps.mojo` and, by their imports, `lsoda_body.mojo` and `vode_body.mojo`. The steps of BDF and
Radau, `pkpd/ode_bodies.mojo`, take the equations as a parameter too (`ImplicitSystem`): the units that compiled that file before now
have dae beside them. `optimize/program_work.mojo` is read by sde, dae and dde.

THE DELAY EQUATIONS (lane w1203, 2026-12-31), one unit appended: `dde`, the table `mojolearn.dde.functions.v1` and its rule (`dde/`). An
edit under `dde/` rebuilds dde alone. It compiles the three stepper files above, `pkpd/ode_bodies.mojo` (the explicit pairs' step),
`core/rk_tableau.mojo` and `optimize/root_body.mojo`: an edit of one of those rebuilds one library more than before.

THE CONTROLLED EQUATIONS (lane w1299, 2026-12-31), one unit appended: `cde`, the table `mojolearn.cde.functions.v1` and its rules (`cde/`).
An edit under `cde/` rebuilds cde alone. It compiles `pkpd/ode_bodies.mojo`, `core/rk_tableau.mojo`, `optimize/stepper_call.mojo`,
`stepper_field.mojo`, `asked_stepper.mojo`, `asked_step_cells.mojo` and `program_work.mojo`, `usermodel/`, `sequence/opt_torch_body.mojo` and
`randstreams/stream.mojo`: an edit of one of those rebuilds one library more than before.

THE LARGE STIFF INTEGRATIONS (lane S11, 2027-01-01), one unit appended: `stiff`, no table: the solver seam `stiff/seam_stiff.mojo`, which
`optimize/stiff_call.mojo` calls for `integrate.solve_ivp`, `solve_ivp_vjp` and `forward_sensitivity`. An edit under `stiff/` rebuilds stiff alone;
the request, `core/stiff_ask.mojo`, is compiled by the front and by optimize too. It compiles `spectral/krylov*.mojo`, `operators/`, `usermodel/` and
`pkpd/implicit_coefficients.mojo`: an edit of one of those rebuilds one library more than before. The sparse factorization is asked of
linalgfn through `decomposition/seam_iteration_factor.mojo`, so an edit of it does not rebuild stiff.

THE ORTHOGONAL DISTANCE REGRESSION (lane w1239, 2026-12-31), one unit appended: `odr`, the table `mojolearn.odr.functions.v1` and its rule
(`odr/`). An edit under `odr/` rebuilds odr alone. It compiles the program form of a caller's function (`usermodel/`,
`optimize/fn_shared.mojo`, `optimize/program_work.mojo`, `optimize/rule_arguments.mojo`), `optimize/quad_words.mojo`, `optimize/words.mojo` and
`cholesky/chol_cell.mojo`: an edit of one of those rebuilds one library more than before.

CONTROL (lane w1296, 2026-12-31), one unit appended: `control`, the tables `mojolearn.control.linear.v1` and `mojolearn.control.trajectory.v1` and
their rules (`control/`). An edit under `control/` rebuilds control alone. It compiles the program form of a caller's function (`usermodel/`,
`optimize/fn_shared.mojo`, `optimize/program_work.mojo`, `optimize/rule_arguments.mojo`, `optimize/stepper_call.mojo`, and for programs that call
the library `optimize/asked_programs.mojo` and `optimize/points_asked_plan.mojo`), `cholesky/chol_cell.mojo` and the kit
`x_decomp/linalg_ops_kit_run.mojo`: an edit of one of those rebuilds one library more than before. The Riccati and Lyapunov equations, the
eigenvalues, the exponential and the quadratic program are called through the C interface and are in no key of it.

THE NUMERICAL DERIVATIVES (lane w1240, 2026-12-31), one unit appended: `differentiate`, the table `mojolearn.differentiate.functions.v1` and its
rules (`differentiate/`). An edit under `differentiate/` rebuilds it alone. It compiles `optimize/fn_shared.mojo`, `program_work.mojo` and
`rule_arguments.mojo`, `usermodel/` and `core/lent_operand.mojo`: an edit of one of those rebuilds one library more than before.
MANY ROOTS AND MINIMA AT ONCE (lane w1235, 2026-12-31), one unit appended: `elementwise`, the table `mojolearn.optimize.elementwise.v1`
and its rules (`optimize/elementwise_*.mojo`, `rules_elementwise.mojo`, `rule_rows_elementwise.mojo`). An edit of those files rebuilds
elementwise alone: optimize and optsearch import none of them. It compiles `optimize/fn_shared.mojo`, `program_work.mojo` and `usermodel/`,
whose edits rebuild one library more than before.
THE POLYNOMIALS AS VALUES (lane w1242, 2026-12-31), one unit appended: `orthopoly`, the table `mojolearn.special.orthopoly.v1` and its
rules (`orthopoly/`). An edit under `orthopoly/` rebuilds orthopoly alone. It compiles `core/special_orth_d64.mojo`, `special_poly_d64.mojo`
and `special_orth_rule.mojo` with the special functions' units: an edit of one of those rebuilds one library more than before. An edit of
`core/special_orth_slope_d64.mojo` (the derivatives in a polynomial's parameters) rebuilds special, specialmore and speciallast.
THE SAMPLERS (lane w1237, 2026-12-31), one unit appended: `sampling`, the table `mojolearn.stats.sampling.v1` and its rule
(`sampling/`). An edit under `sampling/` rebuilds sampling alone. It compiles `core/dist_law_run.mojo` (a law's list of steps),
`core/step_run.mojo`, `optimize/fn_shared.mojo` and `usermodel/`: an edit of one of those rebuilds one library more than before. The laws and
the quasi-random engines are asked of their units, so an edit of a law or of an engine does not rebuild it.
SENSITIVITY ANALYSIS (lane w1294, 2027-01-01), one unit appended: `sensitivity`, the table `mojolearn.sensitivity.functions.v1` and its rules
(`sensitivity/`). An edit under `sensitivity/` rebuilds sensitivity alone. It compiles `randstreams/qmc.mojo`, `optimize/points_asked_run.mojo`,
`points_asked_plan.mojo`, `points_asked_cells.mojo` and `usermodel/`: an edit of one of those rebuilds one library more than before. So do
(audit w1307, 2026-12-31) `core/cell_call.mojo`, `core/contin_d64.mojo`, `core/tails_d64.mojo` and `cholesky/chol_cell.mojo`, called in the
place of copies. One file of it, the leaf `sensitivity/sobol_terms.mojo` (the estimators of the Sobol' indices), is compiled by the units of
`x_prep/stats_kde.mojo` and `stats_sensitivity.mojo` too, stats.sobol_indices' stages: its edit rebuilds those with sensitivity.
CONSTANTS, FILES, COORDINATES OF PICTURES (lane w1243, 2026-12-31), three units appended: `constants` (`constants/`), `fileio`
(`formats/io_*.mojo`) and `plots` (`plots/`). An edit of one's files rebuilds that library alone. fileio compiles `formats/formats_io.mojo`,
`netcdf_read.mojo`, `svmlight.mojo`, `sparse_matrix.mojo`, `sparse_values.mojo`, `sparse_make_run.mojo` and, for MATLAB's version 7.3, the
HDF5 reader (`hdf5_file.mojo`, `hdf5_heap.mojo`, `hdf5_read.mojo`, `hdf5_data.mojo`) with formats, sparsemake and sparsearrays: an edit of
one of those rebuilds one library more than before.
CAUSAL ESTIMATES (lane w1363, 2026-12-31), one unit appended: `causalx`, the table `mojolearn.causalx.functions.v1` and its rules
(`causalx/`). An edit under `causalx/` rebuilds causalx alone. It compiles the linalg request and kit (`gemm/linalg_fn_entry.mojo`),
`decomposition/planar_kit.mojo`, `tri_wave_run.mojo`, `interpolative/decompose.mojo`, `dmd/steps.mojo`, the convex layers' solver
(`cvxlayers/` but its entry and its rules), `causal/folds.mojo`, `geostat/items.mojo` and the forest entry's calls
(`ensemble/forest_calls.mojo`, `forest_fit_request.mojo`; no builder): an edit of one of those rebuilds one library more than before. The
models and the trees it fits run in their own units (`core/nested_start.mojo`, the forest image's entry).
LEARNING FROM A STREAM (lane w1368, 2026-01-02), one unit appended: `streaming`, the table `mojolearn.streaming.functions.v1` and its rules
(`streaming/`). An edit under `streaming/` rebuilds streaming alone. It compiles `optimize/word_column.mojo` and `randstreams/stream.mojo`: an
edit of one of those rebuilds one library more than before. `streaming.progressive_val_score` is mselcv's.
MACHINE LEARNING ON TIME SERIES (lane w1361, 2026-12-31), one unit appended: `tsml`, the table `mojolearn.tsml.functions.v1` and its rules
(`tsml/`). An edit under `tsml/` rebuilds tsml alone. It compiles the arena of lists and matrices (`formats/list_arena.mojo`,
`list_cells.mojo`, `list_words.mojo`, which ot compiles too), the sparse constructors' arena (`formats/sparse_make_run.mojo`,
`sparse_make_body.mojo`) and `randstreams/stream.mojo`: an edit of one of those rebuilds one library more than before, an edit under `ot/`
ot alone.
TENSOR DECOMPOSITIONS (lane w1362, 2026-12-31), one unit appended: `tensordec`, the table `mojolearn.tensor.functions.v1` and its rules
(`tensordec/`). An edit under `tensordec/` rebuilds tensordec alone. It compiles the linalg request and kit (`gemm/linalg_fn_entry.mojo`),
`decomposition/planar_kit.mojo`, `factor_fn_run.mojo` and `interpolative/decompose.mojo`: an edit of one of those rebuilds one library more
than before.
RECOMMENDATION (lane w1366, 2026-12-31), one unit appended: `recsys`, the table `mojolearn.recsys.functions.v1` and its rules (`recsys/`). An
edit under `recsys/` rebuilds recsys alone. It compiles `cde/column.mojo`, `column_device.mojo`, `request.mojo`, `row_sums.mojo` and
`run.mojo`, `operators/held.mojo`, `formats/sparse_lent.mojo`, `optimize/linalg_body.mojo` and `sequence/opt_torch_body.mojo`: an edit of one of those
rebuilds one library more than before.
DYNAMIC MODE DECOMPOSITION (lane w1293, 2026-12-31), one unit appended: `dmd`, the table `mojolearn.dmd.functions.v1` and its rules
(`dmd/`). An edit under `dmd/` rebuilds dmd alone. It compiles the linalg request and kit (`gemm/linalg_fn_entry.mojo`), the complex steps
(`decomposition/planar_kit.mojo`, `factor_fn_run.mojo`, `tri_wave_*.mojo`, `matfun_run.mojo`, `eig_general_*.mojo`) and
`interpolative/decompose.mojo`: an edit of one of those rebuilds one library more than before. Its reduced models (lane S20, `dmd/reduced.mojo`,
`rules_reduced.mojo`) also compile `x_decomp/lu_rect.mojo`; the one that writes a program, `dmd.reduced_program`, is the sindy unit's.
THE IDENTIFICATION OF DYNAMICS (lane w1292, 2026-12-31), one unit appended: `sindy`, the table `mojolearn.sindy.functions.v1` and its rules
(`sindy/`), and the table `mojolearn.sindy.reduced.v1` (lane S20, `sindy/reduced.mojo`: dmd.reduced_program, over the same writer of records).
An edit under `sindy/` rebuilds sindy alone. It compiles `usermodel/`, `optimize/fn_shared.mojo`, `rule_arguments.mojo`,
`quad_words.mojo` and `words.mojo`, `cholesky/trsm_cell.mojo`, `randstreams/stream.mojo` and `training/checkpoint.mojo`: an
edit of one of those rebuilds one library more than before. A simulation calls `integrate.solve_ivp`, a smoothing window `signal.savgol_coeffs` and a
spectral derivative `fftpack.diff` by name through the C interface, so an edit of a solver, a filter or a transform does not rebuild it.
POLYNOMIAL CHAOS EXPANSIONS (lane w1297, 2026-01-01), one unit appended: `pce`, the table `mojolearn.pce.functions.v1` and its rules
(`pce/`). An edit under `pce/` rebuilds pce alone. The runner of a family's steps, once `orthopoly/run.mojo`, is `core/cell_call.mojo` and
serves both: an edit of it rebuilds orthopoly and pce. It compiles `core/dist_law_run.mojo` (a law's list of steps) and
`core/special_orth_d64.mojo`: an edit of one of those rebuilds one library more than before. The laws' steps and `linalg.lstsq` are asked of
their units, so an edit of a law or of the solver does not rebuild it.
REINFORCEMENT LEARNING (lane w1365, 2026-12-31), one unit appended: `rl`, the table `mojolearn.rl.functions.v1` and its rules (`rl/`). An edit
under `rl/` rebuilds rl alone. It compiles `optimize/word_column.mojo`, `word_given.mojo`, `quad_words.mojo`, `fn_shared.mojo`,
`points_asked_plan.mojo`, `program_work.mojo`, `stepper_call.mojo`, `asked_programs.mojo`, the evaluator and the replay (`usermodel/`),
`sequence/lr_table.mojo`, `sequence/sequence_schedule_schema.mojo` and `randstreams/stream.mojo`: an edit of one of those rebuilds one
library more than before.
THE METHOD OF LINES (lane S9, 2027-01-01), one unit: `mol`, the table `mojolearn.mol.functions.v1` (`mol/`), host code. An edit under `mol/`
rebuilds mol alone. It compiles `usermodel/`, `optimize/record_slopes.mojo` and `fn_shared.mojo`, `autograd/program_literals.mojo` and
`sindy/fornberg.mojo`, which sindy compiles too, as it does `usermodel/record_save.mojo`: an edit of one of those rebuilds one library more than
before. No solver is compiled in it: its answer is a program.
COUPLED PROBLEMS (lane S16, 2027-01-01), one unit appended: `coupling`, the table `mojolearn.coupling.functions.v2` and its rules (`coupling/`). An
edit under `coupling/` rebuilds coupling alone. It compiles `stiff/column.mojo`, `cells.mojo`, `program.mojo`, `structure.mojo` and `iteration_matrix.mojo`
(the column, the staged program and the factored matrix of the stiff unit, no integrator), `mol/record.mojo`, `usermodel/`, `optimize/record_slopes.mojo` and `fn_shared.mojo` and `formats/sparse_matrix.mojo`:
an edit of one of those rebuilds one library more than before.
THE FLOWS (lane S15, 2027-01-01), one unit: `flow`, the table `mojolearn.flow.functions.v2` and its rules (`flow/`), pde's simulations of fluids, gases and
porous media. An edit under `flow/` rebuilds flow alone. It compiles the Fourier passes (`x_fft/`), `stiff/column.mojo` and `ark_table.mojo`,
`pde/pde_body.mojo`, `mol/weno5_numbers.mojo` (six numbers, which mol reads too), `signal/design_words.mojo`, the evaluator (`usermodel/`), `optimize/asked_programs.mojo` and `stepper_call.mojo`: an edit of one
of those rebuilds one library more than before. `core/given_words.mojo` (lane w1471a), an array of a call in the word it computes in, is compiled by flow, by
the unit of the `fft` functions and by every unit that reads `optimize/ivp_lent.mojo`, and with it `core/resident_kept.mojo`, the scopes' table and what a
scope keeps of a conversion: a leaf cut out of `core/resident_scope.mojo`, whose own edits, and those of the arena's stores, rebuild none of these.
`core/width_cells.mojo` (lane S10e; moved out of `x_decomp/` by lane w1479) is compiled by the units that hold `x_decomp/pivot_order.mojo`, the general
eigenproblem (`decomposition/eig_general_cells.mojo`) or dmd, as before the move; `core/width_num.mojo`, which took `tf_ldexp` and `td_pow2_exponent`, is now
compiled by every unit that reads `x_decomp/eigh_tridiag_cells.mojo`.
BANDITS (lane w1364, 2026-12-31), one unit appended: `bandits`, the table `mojolearn.bandits.functions.v1` and its rules (`bandits/`). An edit
under `bandits/` rebuilds bandits alone. It compiles `optimize/word_column.mojo`, `word_given.mojo`, `quad_words.mojo`, `cholesky/trsm_cell.mojo` and
`randstreams/stream.mojo`: an edit of one of those rebuilds one library more than before.

CONTINUATION (lane S18, 2027-01-01), one unit appended: `continuation`, the table `mojolearn.integrate.continuation.v1` (`continuation/`) and its
rule. An edit under `continuation/` rebuilds continuation alone. It compiles `usermodel/` (the evaluator and the lowering),
`optimize/record_slopes.mojo`, `sensitivity_program.mojo`, `fn_shared.mojo` and the new leaves `usermodel/record_value.mojo` (moved out of
`sindy/simulate.mojo`: an edit rebuilds sindy, equations and continuation) and `core/library_call.mojo` (moved out of `control/linear_run.mojo`: control
and continuation); `usermodel/tangent_element.mojo` is compiled by the stiff integrations' unit and by this one: an edit of one of those rebuilds one library more than before. Eigenvalues, integrations and Krylov solves are asked by name.

EQUATION SYSTEMS (lane S13, 2027-01-01), one unit appended: `equations`, the table `mojolearn.integrate.equations.v1` (`equations/`), no rules. An
edit under `equations/` rebuilds equations alone. It compiles the program and its passes (`autograd/program.mojo`, `function_rules_build.mojo`,
`rule_duplicates.mojo`) and `usermodel/lower.mojo`, `packing.mojo` and `record_save.mojo`: an edit of one of those rebuilds one library more than
before, and an edit under `sindy/` none (the words of a text and of a whole number moved from `sindy/library.mojo` to `usermodel/packing.mojo`). The graph functions are asked of their unit by name, and no solver knows of the
unit: it writes a program, which they take as any. Lane w1468 (2027-01-02): the unit has a second table, `mojolearn.integrate.estimate.v1`, and the
rule of `system_fit`; it also compiles `sindy/session_calls.mojo` (the interface to a Session's operations; it imports nothing of `sindy/`),
`usermodel/replay.mojo`, `optimize/rule_arguments.mojo` and, for the first guess of a fit's segments, the leaf
`optimize/shooting_guess.mojo` (the one body of that guess, out of `shooting_cells.mojo`; `sindy` compiles the leaf alone now): an edit of one of those rebuilds it too. Its two launches, over
observations lent on the device, are `equations/observations.mojo`'s. The estimators, the analyses and the designs are
asked of their units by name.

LINPROG'S SOLVERS (lane w996 and its audit, 2026-12-28). No unit is added and no row of `tools/ops/capi_units.json`
changes: the map names roots and rows, and each new file is reached by an import. Which units compile which file:

| file | units |
|---|---|
| `optimize/lp_spread.mojo` (the float64 methods' one device operation, its four kernels and the cost rule's branch), `optimize/host/host_lp64.mojo` (the CPU column's) | linprog |
| `optimize/primal_simplex_body.mojo`, `dual_simplex_body.mojo`, `ipm_body.mojo`, `milp_body.mojo`, `lp_drive.mojo` | linprog, and the unit of QuantileRegressor (it runs them on its own buffers: `x_linear/quantile_lp_device.mojo`) |
| `optimize/simplex_body.mojo` (the shared layout, and the word types) | those two, optimize, optsearch and integrate |
| `optimize/one_cells.mojo` | optimize and optsearch (they compile `optimize/search_cells.mojo`) |
| `optimize/one_device.mojo` | optimize and optsearch (they compile `optimize/scalar_fn_entry.mojo`) |
| `optimize/pdlp_device.mojo` (operation 2: PDLP's open, advance and close kernels) | optimize |
| `optimize/lp_body.mojo`, `pdlp_drive.mojo` (PDLP's stages and their driver) | optimize and portfolio (`portfolio.min_cvar` runs them on its own rows) |
| `optimize/lsq_model.mojo` (the factorizations and solves of `least_squares`, `curve_fit`, `root(method='lm')`), `lsq_region.mojo` (a step's decisions), `lsq_small.mojo` (an iteration of few unknowns, one launch a step) | the units that compile `optimize/lsq_body.mojo` |
| `optimize/lsq_products.mojo` (LSMR on the column, `tr_solver='lsmr'`) | the units that compile `optimize/lsq_lsmr_body.mojo` |

The four kernels and `optimize_lp64_device` stood in `optimize/device.mojo`, whose transfers and grid every run of the
family imports, so an edit of one solver moved the keys of optsearch and integrate too. They moved to
`lp_spread.mojo`, which `optimize/native.mojo` and `transport_lp.mojo` alone imported: an edit of one solver rebuilds two
libraries.

THE FLOAT64 LINEAR PROGRAMS, A UNIT OF THEIR OWN (lane w1434, 2027-01-01; written, not compiled: every line is by reading). One
stack unit is appended, `linprog`: operations 3, 7, 8 and 9 of the optimize table on every column. The table and the transport
problems ask it once a call, which is one whole solve of a batch (`optimize/seam_lp64.mojo` on a GPU column,
`optimize/host/seam_lp64.mojo` on the CPU column, seam 768), and the optimize unit compiles none of the four methods. Two files gave
what they did not need to: `optimize/host/host.mojo` held the four helpers every host run begins with beside every method
(now `optimize/host/host_words.mojo`), so the differential-algebraic equations' library compiled the linear programs; `optimize/device.mojo` held the kernels of operations 1 and 4 beside the family's transfers (now
`optimize/table_device.mojo`), so a run that wanted a transfer compiled `qp_body.mojo` and `min_body.mojo`.

THE LEFTOVERS (lane w1083, 2026-12-28; written, not compiled: every line is by reading). No unit is added.

| what moved | from | to | an edit of it no longer rebuilds |
|---|---|---|---|
| the resident Mamba decode sessions of a GPU column (`mamba/native_decode_dispatch.mojo`) | every unit that holds the NN_BLOCK member | nnblocks, which compiled the same executor for the block table | nnsession, lmcausal |
| the admission answers (`member_admit_{cluster,neighbors,density,spectral}.mojo`) and the model-file answers (`archive_unit_*`, `archive_member_*`) | one module for four families' units, one for trees and gbdt | a module a unit (`core/seam_family_map.mojo`, `core/seam_admit.mojo`, `core/seam_archive.mojo`); `check_split_seams.py` refuses a module two units answer with | the other three units of cluster, neighbors, density, spectral; trees for a booster's file, and the reverse |
| the `x_cluster` dispatcher (every `x_cluster` fit) | spectral, for one operation | cluster only, asked once per route (`x_cluster/seam_spectral_assign.mojo`, seam 508) | spectral |
| the k-means kernels of a spectral fit and predict on a GPU column | spectral | cluster only, asked once per fit or predict (`cluster/kmeans_ivf_seam.mojo`, seams 503 to 505 and 507) | spectral |
| the blocks' constants, shapes and host weights (`mamba/mamba{1,2,3}_shape.mojo`, `transformer/block_shape.mojo`) | four test fixtures that 43 kernel, binding and host-column modules imported | leaves of their own | every neural unit, for an edit of a test case |

What a call pays. A decode step was a direct call after three compares of the kind (four with step against run). It is one
indirect call: each kind has a step entry and an N-token entry, a session takes its two once at its open
(`resident_step`, `resident_decode` of its record), and all four kinds take one envelope, so nothing is compared before the
body, on a Transformer's step either (audit w1083a; the lane's form had one entry and up to five compares inside it). A
Mamba-2 or Mamba-3 session no longer copies its reports to the host at each call: nothing could read them. A model file
or an admission asks one module, as before. A spectral route reads one address (an acquire load after the first); a
spectral fit makes three calls of the cluster unit and a predict one, each around a whole k-means stage.

What stays compiled in more than one unit, and why:

- `mixture/` and `x_cluster/` call the k-means fit directly: they are in the cluster unit with it, and BisectingKMeans
  calls it once per split, inside its loop.
- `hierarchy/` instantiates `x_cluster/ops.mojo`, `device_ops.mojo` and `bodies.mojo` with its own body: they are called
  per launch and per merge step, so a seam would be an indirect call a step. `device_ops.mojo` names the k-means fit for
  BisectingKMeans, so an edit of `cluster/estimator.mojo` still rebuilds density, which runs none of it.
- `cluster/host/kmeans_oracle.mojo` (the CPU column's k-means) is a leaf that spectral, nbr and the series units call.
- `transformer/verify_lm_capture.mojo` stays in lmcausal, and `autograd/model_verify_entry.mojo` and
  `hf_catalog_verify.mojo` in nnimport: they are public functions with schema rows (`verification.generation` and
  `verification.causal_lm`, `core/schema/functions/verify_commands.json`; `model_verify.json`; `models.verify_catalog_entry`,
  `lm_models.json`) that run the unit's own model core or importer, which another unit would have to compile again. No
  unit imports a verify table (section 16).

One body for the seams' address reads (audit w1083a): `core/seam_archive_answers.mojo` and `core/seam_admit_answers.mojo`
read a model file's or an admission's request for every unit that answers one (13 and 12 modules had a copy each). An edit
of either rebuilds those units.

Deleted: operations 8, 21 to 28 and 33 to 41 of the sequence model table, operations 20 to 43 of `mamba_block_v1`, and
the agglomerative entry of `x_cluster/entries.mojo`; none had a caller. Their numbers stay taken and are refused.
