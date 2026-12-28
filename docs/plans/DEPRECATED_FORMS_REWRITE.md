# The deprecated pointer forms (`p[i]`, `p + i`, `UnsafePointer`, ..), rewritten in one pass

Mojo 1.0 made one pointer type of two and gave each unchecked operation a name with `unsafe_` in it; the old forms still
compile and draw a warning. A toolchain that removes them would stop every library, so the source is converted in one
mechanical pass by `tools/ops/getitem_rewrite.py`, after the wave of 2026-12-27 merges. The pass changes how an operation is
written and nothing else: the same pointer, the same offset, no call added or removed in any loop, the same bits. State: WRITTEN
at 93047bca7d: 64,523 places. Refused: 259, of which 257 because the line the log shows is gone and two in generated files. Left:
the pass once more on the logs of the newest build, without `--moved` (`OPEN_WORK_0.9.2.md`, brief `text-and-forms` of its table).

## The rules

A pointer and a list are indexed alike in source, and a pointer and a number are added alike, so the places come only from
the compiler's warnings (file, line, column), never from a pattern.

| Form | Before | After |
|---|---|---|
| subscript: a read | `var n = Int(pw[SW_N])` | `var n = Int(pw[unsafe_offset=SW_N])` |
| a store, also `+=` | `out[0] = SPLIT_UNIT_LAYOUT` | `out[unsafe_offset=0] = SPLIT_UNIT_LAYOUT` |
| an index that reads a pointer | `a[p[i]]` | `a[unsafe_offset=p[unsafe_offset=i]]` |
| a pointer made in place | `_IntPtr(unsafe_from_address=span)[at]` | `_IntPtr(unsafe_from_address=span)[unsafe_offset=at]` |
| an index on the next line | `sy[` / `    order[j]` / `]` | `sy[` / `    unsafe_offset=order[j]` / `]` |
| `__add__` | `tsp + 2 * c` | `tsp.unsafe_offset(2 * c)` |
| with its right side in brackets | `pfw + (xty_o + d)` | `pfw.unsafe_offset(xty_o + d)` |
| two sums in a row (two warnings) | `tsp + 2 * c + 1` | `tsp.unsafe_offset(2 * c).unsafe_offset(1)` |
| the left side ends in a number | `words + 1 + 4 * k` | `words.unsafe_offset(1).unsafe_offset(4 * k)` |
| `__sub__` | `mp - 6 * d` | `mp.unsafe_offset(-Int(6 * d))` |
| `__iadd__`, `__isub__` | `px += MG_TC` | `px = px.unsafe_offset(MG_TC)` |
| `UnsafePointer` | `UnsafePointer(to=word)` | `Pointer(to=word)` |
| `bitcast`, `load`, `store`, `free` | `p.load[width=4](i)` | `p.unsafe_load[width=4](i)` (`unsafe_bitcast`, `unsafe_store`, `unsafe_free`) |
| `as_c_string_slice`, `unsafe_ptr` of its answer or of a literal | `path.as_c_string_slice().unsafe_ptr()` | `path.as_c_string_span().ptr()` |
| `alloc` without a `Layout` | `alloc[Int64](count)` | `unsafe_alloc[Int64](count)`, with `from std.memory.alloc import unsafe_alloc` |
| `__del__` | `def __del__(deinit self):` | `def __deinit__(deinit self):` |

`p + i` may only be rewritten when both sides are known. The tool reads them from the source (the right side is a product, up
to the next operator that binds no tighter) and then compares them with the marks the compiler printed under the expression;
where the two differ the place is refused. `+` and `-` group from the left, so in `p + 1 + n` the second sum's left side is the
whole first sum, `p + 1`, and never the `1`: the tool takes it so when the operand before the operator ends exactly where the
right side of a sum it has just rewritten ends, and the marks, which start at `p`, confirm it. The offsets are applied in the
order they were. When the first sum is not one the logs name, the second is refused. The minus of `__sub__` stands before an `Int`: a negated `UInt32` would wrap.

`UnsafePointer` and `alloc` are also named by import lines, which draw no warning. When the pass leaves a file no other use of
the name, the import line loses it; `Pointer` is in the prelude. `unsafe_alloc` is not in the prelude nor in `std.memory`'s own
list, so a file that calls it imports it from `std.memory.alloc`: in place of `from std.memory import alloc`, else on one new
line before the file's first import. That is the only line the pass ever adds.

## Why each is the same operation, for every index type

Read in the standard library's source at the tag `mojo/v1.2.0`, the version we build with. Every file named here carries the
header "Apache License v2.0 with LLVM Exceptions" (`docs/MODULAR_LICENSE_REVIEW.md`, the row on source so marked); read on
2026-12-27 through a page reader, `Mojo/stdlib/std/`:

- `memory/pointer.mojo`: the positional `__getitem__[I: Indexer](self, offset: I)` is one line,
  `return self[unsafe_offset=offset]`, and the keyword form takes the same `I: Indexer`. So the word is right for **every**
  index type the old form took (`Int`, `UInt`, each fixed-width integer, a literal): the type is passed on as it is, and both
  convert it once with `index()`. There is no index type for which the tool has to ask.
- The same file: `__add__` is `return self.unsafe_offset(offset)`; `__iadd__` is `self = self.unsafe_offset(offset)`; `__sub__`
  and `__isub__` offset by `-1 * index(offset)`, the minus after the conversion, as `-Int(..)` has it. `bitcast` calls
  `unsafe_bitcast`; the three `load` and three `store` overloads call their `unsafe_` twins with every parameter; `free` frees.
- `memory/unsafe_pointer.mojo`: `UnsafePointer` is an alias of `Pointer` with the same parameters in the same order.
- `memory/alloc.mojo`: the `alloc` that takes a count is `return unsafe_alloc[type](count, alignment=alignment)`.
- `ffi/cstring.mojo`, `builtin/string_literal.mojo`, `collections/string/string.mojo`: `unsafe_ptr` answers `ptr()`,
  `as_c_string_slice` answers `as_c_string_span()`.
- `__deinit__`: the 1.0 release notes (mojolang.org/releases/v1.0.0): the destructor's new spelling, the old one still works.

What stands to the left of the bracket decides whether there is a warning at all:

| Value | Warned | The pass |
|---|---|---|
| `Pointer`, `MutPointer`, `ImmPointer`, `UnsafePointer`, our aliases of them, in any address space; what `unsafe_ptr()` of a list, a host buffer or a device buffer answers | yes: the message stands on the overload whose twin takes the word | rewritten |
| `List`, `Span`, `InlineArray`, `SIMD` (a lane), `String`, a dictionary, a host buffer itself | no: the compiler does not call their `[i]` deprecated | left |
| `p[]`, `f[T]`, `SIMD[T, n]` | no | left |

A place whose value cannot be a pointer therefore cannot be in a log of the same source. A wrong place (a log of another tree)
does not compile: only a pointer has these forms.

Refused and listed, never guessed: a line that is not the line the log shows, a slice, two indexes, an empty subscript, an
index under another keyword, text and comments, a sum whose sides are not plain, a `+=` on anything but a name, a file a
generator writes, a file with no import line that would need one, and any deprecation the tool has no rule for.

A split build stages a file of `src/capi/split/front/` over the file of the same path, so one logged path can mean two source
files. The line the log shows decides; when both files hold that line at that number, both are rewritten. One log may hold both
stagings: the line shown is part of a place's key, so neither hides the other.

## The places, by directory of `src/`

Counted from the last whole Apple build (`~/mojolearn-evidence/local-long-21f806b660/apple/libs/logs`), each place
once. A kernel compiled only for NVIDIA or AMD is in none of these counts: its places are in those columns'
logs, which the pass reads too. The tool prints the table for the tree it is given (`GETITEM DIR`, `GETITEM FORM`).

| Form | Lines of warning | Places |
|---|---|---|
| `__getitem__` | 81,496 | 54,595 (1,671 files) |
| `__add__` | 17,236 | 7,870 |
| `UnsafePointer` | 3,037 | 992 |
| `bitcast` | 1,539 | 535 |
| `load`, `store` | 350, 336 | 51, 23 |
| `alloc`, `free` | 250, 219 | 66, 76 |
| `unsafe_ptr`, `as_c_string_slice` | 185, 184 | 28, 27 |
| `__del__` | 117 | 22 |
| `__iadd__`, `__sub__` | 44, 12 | 44, 7 |
| all but the subscript | 23,509 | 9,741 (1,066 files) |

The subscripts:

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

holtwinters 8, biomed 6, metricsfn 5, embedding 4.

The sums (`__add__`, `__iadd__`, `__sub__`; 7,921): optimize 1,576, decomposition 760, autograd 545, gbdt 503, sequence 451,
x_linear 451, interpolate 404, signal 291, x_prep 287, x_decomp 242, statespace 220, core 216, x_neighbors 145, nlme 132, seqmc
104, gemm 103, spectral 87, ensemble 84, x_cluster 74, preprocessing 67, survival 65, bayes 62, gaussian_process 62, portfolio
57, training 57, xtrees 57, tokenizer 53, tsa 53, transformer 44, causal 43, neighbors 36, hierarchy 35, image 35, x_cnn 34, glm
31, parallel 30, cluster 29, conformal 28, randstreams 28, usermodel 27, cholesky 24, pmx 24, holtwinters 20, svm 18,
isolation_forest 17, model_selection 17, medimg 16, dbscan 15, geostat 15, extratrees 13, formats 13, covariance 12, resample 12,
arima 10, mamba 10, metrics 10, ivf 9, ecg 7, survx 7, kde 6, kernel_methods 6, pharmadev 6, hdbscan 4, pde 4, solver 4,
x_metrics 3, capi 2, chem 2, mixture 2, spatial 2, combat 1, scvi 1, x_ann 1.

The names (all the others; 1,820): core 414, autograd 167, sequence 137, x_prep 106, gbdt 95, capi 72, neighbors 67, xtrees 64,
training 61, cluster 51, ensemble 49, tokenizer 49, x_decomp 47, gemm 36, x_cnn 30, transformer 29, x_ann 28, mamba 26, x_cluster
23, spectral 22, x_linear 19, model_selection 18, formats 13, tsa 13, x_neighbors 12, isolation_forest 11, kernel_methods 11,
arima 10, hierarchy 10, optimize 9, umap 9, decomposition 8, extratrees 8, holtwinters 8, randstreams 7, gaussian_process 6, glm
6, survival 6, dbscan 5, hdbscan 5, mixture 5, svm 5, x_fft 5, ivf 4, metrics 4, parallel 4, covariance 3, pkpd 3, pmx 3, signal
3, conformal 2, resample 2, statespace 2, chem 1, cholesky 1, embedding 1, image 1, preprocessing 1, solver 1, spatial 1, survx 1.

## What moves with the source

- **The sabotage patches.** 5,274 patches under `src/` quote source lines. The tool rewrites each patch that touches a
  converted file: quoted lines exactly, added lines where the function's other uses of the same base decide it, the rest listed
  as `LEFT` (they compile while the form exists). `experiments/removed/` is never touched.
- **Generated files.** The four template lines are written in the new form (`_owner_at` twice in
  `tools/ops/gen_function_schema.py` and once in `tools/ops/gen_member_schema.py`, `schema_public_index` in the latter); the two
  generators are run before the pass, which refuses a generated file.
- **The lints.** `tools/pointer_lifetime_lint.py`, `tools/mojo_lastuse_audit.py` and `tools/metal_float64_lint.py` read the new
  spellings as the old. Without that the lifetime lint would have stopped seeing every address taken as `Int(Pointer(to=x))`.
- **Every library.** A converted file is a changed file, so every library's key moves once. The pass therefore goes into a
  compile that is owed anyway.

## The order, for the orchestrator

1. The wave is merged into the join; the tree is clean and committed.
2. The tool's tests, the two generators, then the pass over one directory and its count. `--moved` finds the lines the wave
   shifted, so the logs of the last builds serve and no compile is spent on making new ones. Each build's logs are one `--log`
   argument; add the newest NVIDIA and AMD library logs (`box-persist/<job>/fetched/x/lib/<target>`).
3. The pass over the whole tree, one commit.
4. The static checks (`tools/ops/merge_checks.sh`, `tools/sabotage_patches_apply_check.py`) and the tool tests. The source
   lints read brackets, so a new finding of theirs is first a question about the lint's pattern.
5. The wave's one compile. Its logs name what was refused or was new: the pass runs once more without `--moved`, and its
   result goes into the next round that compiles those libraries, not into a round of its own.

Done when a build's logs hold no `deprecated` warning. The commands are in `~/mojolearn-evidence/w967/needs.txt`.
