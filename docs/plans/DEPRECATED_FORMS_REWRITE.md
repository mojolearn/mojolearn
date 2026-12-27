# Pointer subscripts: from `p[i]` to `p[unsafe_offset=i]`, in one pass

The compiler deprecates the positional subscript of a pointer. A toolchain that removes the form would stop every
library, so the source is converted in one mechanical pass by `tools/ops/getitem_rewrite.py`, after the wave of
2026-12-27 merges. The pass changes how an index is written and nothing else: the same pointer, the same offset, no call
added or removed in any loop, the same bits. State: the tool and its tests are written and not run.

## The rule

A pointer and a list are indexed alike in source, so the places come only from the compiler's warnings (file, line,
column of the bracket), never from a pattern. At each place the word `unsafe_offset=` goes before the index.

| What draws the warning | Before | After |
|---|---|---|
| a read | `var n = Int(pw[SW_N])` | `var n = Int(pw[unsafe_offset=SW_N])` |
| a store, also `+=` | `out[0] = SPLIT_UNIT_LAYOUT` | `out[unsafe_offset=0] = SPLIT_UNIT_LAYOUT` |
| an index that reads a pointer | `a[p[i]]` | `a[unsafe_offset=p[unsafe_offset=i]]` |
| a pointer made in place | `_IntPtr(unsafe_from_address=span)[at]` | `_IntPtr(unsafe_from_address=span)[unsafe_offset=at]` |
| a pointer held in a field | `ws[L.s + k * cols + j]` | `ws[unsafe_offset=L.s + k * cols + j]` |
| an index on the next line | `sy[` / `    order[j]` / `]` | `sy[` / `    unsafe_offset=order[j]` / `]` |

Left as they are: `p[]` (a dereference), a list, a span, a SIMD value's lane, a type's parameters. None draws the warning.
The new form is already in 116 files (`src/hierarchy/impl/sparse/solver/detail/mst_kernels.mojo`,
`src/ensemble/randomforest.mojo`), in kernels and on the host.

Refused and listed, never guessed: a line that is not the line the log shows, a slice, two indexes, an empty subscript, an
index under another keyword, a string or a comment, a file a generator writes.

## The places, by directory of `src/`

Counted from the last whole Apple build (`~/mojolearn-evidence/local-long-21f806b660/apple/libs/logs`, 124 logs, 81,496
lines of warning), each place once: 54,595 in 1,671 files. (The 54,282 counted by lane w943 leave out the C entry file,
which the log names by an absolute path.) The host build of the join names 37,115, all of the same form.

| Directory | Places | Directory | Places | Directory | Places | Directory | Places |
|---|---|---|---|---|---|---|---|
| optimize | 7,686 | causal | 683 | seqmc | 418 | cholesky | 206 |
| x_prep | 3,569 | neighbors | 641 | conformal | 411 | recipe | 194 |
| core | 3,374 | autograd | 640 | pharmadev | 407 | mixture | 184 |
| gbdt | 2,114 | training | 621 | gaussian_process | 402 | dbscan | 184 |
| x_cluster | 1,907 | formats | 608 | medimg | 384 | isolation_forest | 173 |
| survival | 1,838 | chem | 600 | astro | 352 | transformer | 150 |
| signal | 1,685 | model_selection | 594 | capi | 344 | extratrees | 140 |
| decomposition | 1,550 | svm | 547 | bayes | 339 | pmx | 132 |
| x_neighbors | 1,477 | hierarchy | 537 | x_ann | 338 | combat | 130 |
| interpolate | 1,431 | hdbscan | 536 | portfolio | 296 | naive_bayes | 125 |
| metrics | 1,315 | mixedmodels | 523 | ecg | 295 | geostat | 118 |
| x_decomp | 1,155 | cluster | 523 | mcrisk | 290 | mamba | 96 |
| ensemble | 1,061 | statespace | 503 | glm | 285 | covariance | 90 |
| tokenizer | 1,038 | survx | 496 | pde | 284 | x_fft | 84 |
| sequence | 828 | arima | 484 | ivf | 278 | parallel | 79 |
| x_linear | 730 | umap | 458 | neuralops | 268 | solver | 77 |
| image | 723 | xtrees | 457 | x_cnn | 258 | preprocessing | 71 |
| spectral | 688 | randstreams | 457 | tsa | 250 | kde | 56 |
| pkpd | 686 | nlme | 440 | spatial | 236 | x_metrics | 34 |
| | | gemm | 421 | usermodel | 229 | kernel_methods | 24 |
| | | | | resample | 219 | scvi | 18 |

holtwinters 8, biomed 6, metricsfn 5, embedding 4. A kernel compiled only for NVIDIA or AMD is in neither count: its places
are in those columns' logs, which the pass reads too. The tool prints this table for the tree it is given.

## What moves with the source

- **The sabotage patches.** 5,274 patches under `src/` quote source lines. The tool rewrites each patch that touches a
  converted file: quoted lines exactly, added lines where the function's other subscripts of the same base decide it,
  the rest listed as `LEFT` (they compile while the form exists). `experiments/removed/` is never touched.
- **Generated files.** Three template lines, by hand, then the generators:
  - `tools/ops/gen_member_schema.py:7919`: `(Int(p[k * 4 + j]) - 48)` -> `(Int(p[unsafe_offset=k * 4 + j]) - 48)`
  - `tools/ops/gen_function_schema.py:4068` and `:4111`: `return Int(p[index]) - 48` -> `return Int(p[unsafe_offset=index]) - 48`
- **Every library.** A converted file is a changed file, so every library's key moves once. The pass therefore goes into a
  compile that is owed anyway.

## The order, for the orchestrator

1. The wave is merged into the join; the tree is clean and committed.
2. The tool's tests, then the pass over one directory and its count. `--moved` finds the lines the wave shifted, so the
   logs of the last builds serve and no compile is spent on making new ones. Each build's logs are one `--log` argument; add
   the newest NVIDIA and AMD library logs (`box-persist/<job>/fetched/x/lib/<target>`).
3. The three template lines, the generators, the pass over the whole tree, one commit.
4. The static checks (`tools/ops/merge_checks.sh`, `tools/sabotage_patches_apply_check.py`) and the tool tests. The source
   lints read brackets, so a new finding of theirs is a finding about the lint's pattern.
5. The wave's one compile. Its logs name what was refused or was new: the pass runs once more without `--moved`, and its
   result goes into the next round that compiles those libraries, not into a round of its own.

Done when a build's logs hold no `positional __getitem__` warning. The commands are in `~/mojolearn-evidence/w967/needs.txt`.

The same logs hold the other deprecated forms, which this tool does not rewrite: `__add__` on a pointer (17,236 lines of
warning), `UnsafePointer` (3,037), `bitcast` (1,539), `load` (350), `store` (336), `alloc` without a `Layout` (250), `free`
(219), `unsafe_ptr` (185), `as_c_string_slice` (184).
