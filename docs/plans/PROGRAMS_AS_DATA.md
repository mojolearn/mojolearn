# Programs as data: what runs as one today, what it would take for more (lane w1470, 2027-01-02)

Andrew, 2027-01-02: "With composable mathematical programs, the ambition becomes considerably greater: Users can create
computations you never anticipated and still benefit from cross-vendor reproducibility ... we can refactor to do a lot
of what we already do as data maybe? what is the opportunity?" And: "we won't need to verify things composed as data
RIGHT?"

Read from the sources at fd69da4d0f and the two repairs of this lane. Nothing was compiled or run, so every statement of
equal bits below is a reading of the code and not a result of a run. Every number comes from one search, named beside it
as [n]; the searches are listed at the end.

**The short answer.**

- The direction is right, and the evaluators, the rules and the writers of programs exist. No public numeric function
  has a stored program for its body today.
- "No verification for what is composed as data" holds under conditions. The ones that matter are in section 10. Three of
  them are not met: no test composes primitives at random, no test shows that each primitive is verified on each vendor,
  and the evaluator is compiled again into every family that uses it, so one family's evidence is not another's.
- The families that can move first hold 2,004 of 30,803 verify tests (6.5 %). Of those, 57 need no new primitive. A
  second group that needs the special functions as primitives brings it to 3,423 (11.1 %). That is a start and not
  most of the cost: most tests are of searches, sorts, factorizations, fits, layers and refusals.

**State (lane w1474, 2027-01-02; written, not compiled, not run).** Of lane 0: the runner (`src/composed/`, unit `composed`), the seven primitives
(`src/usermodel/elementary.mojo`, codes 320 to 324 for the five functions, 68 and 69 for the choice and the comparison; the five functions' one body is
`src/core/elementary_words.mojo`) and the three functions of `constants` of lane 1 exist. A Session replays and differentiates a program that holds the five too. A program's text stands in its family's source, so an edit of it changes that family's library
and not the library that runs it. The composition tests and the mark are lane w1473's. The sections below are the
inventory as it was read before that, and are not rewritten: where they say that no function has a stored body, or that the seven are missing,
this paragraph holds.

## 1. The primitives

There are two evaluators of one record format (`autograd/program.mojo` `program_words`), and they do not give the same
words for the same program.

| | the point evaluator | the session's replay |
|---|---|---|
| table | `usermodel/words.mojo` 84 to 111: 25 operations (7 of two values, 16 of one, a reduction, a matrix product) [1] | `autograd/program_tools.mojo` `program_op_name` and the `OPS_*` constants: 183 codes [2] |
| what a saved program may hold | 34 record codes (`usermodel/lower.mojo` 60 to 93) [3], one or two dimensions, one output | all 183, up to eight dimensions, any outputs, calls of the library |
| where it runs | one thread an evaluation, inside another family's kernel (`usermodel/eval.mojo`), or cut in launches (`usermodel/stages.mojo`) | a launch an operation |
| word | float32, or float64 as a 64-bit word | float32; float64 in rules only (code 314, `autograd/wide.mojo`) |
| order of a sum | term k into partial k mod 4, then (p0 + p1) + (p2 + p3) (`usermodel/arith.mojo` `ufold4`); above 4,096 terms in runs of 4,096 where a caller cuts it in launches | a tree of blocks of 64 terms (`autograd/fold.mojo`) |
| matrix product | each product rounded, then added (`_dot_one`) | fused multiply-add in ascending k, or the split order, by a rule of (M, N, K) (`sequence/gemm_split.mojo`) |
| a tie of minimum and maximum, in the gradient | all to the first operand | half to each (`autograd/program_derive.mojo`, AT A KINK) |

Which evaluator a call takes is decided by what the program holds and by its size (`optimize/program_work.mojo`
`program_wide`: "by size and never by the device"), so the columns agree. A function moved from one evaluator to the other
changes its bits on every column together.

By class. "Kernel on all four" means one body that the host task and every device kernel call; that is the form of the
code, read, not a run.

| class | operations | kernel on all four, with a fixed order | refused on a vendor | float64 |
|---|---|---|---|---|
| elementwise | 23 of the point evaluator; the session adds comparisons, `where`, logic, floor, ceil, round, sign, clip, gelu and its like | yes: `usermodel/arith.mojo`, `autograd/ops.mojo`, `autograd/import_ops.mojo` over `checks/numerics.mojo` | none | point evaluator: all 23. Session: 13 kinds of the wide operation, in rules |
| reductions | sum, mean in both; max, argmax, cumsum, any / all, logsumexp, segment sum / mean / max in the session | yes, the two orders above | none | point evaluator: sum and mean. Session: none |
| linear algebra | matmul, transpose in both; linear, convolutions in the session | yes | none | point evaluator: matmul. Session: none |
| indexing and layout | slice, concat, pad, reshape in both; take, index, gather, scatter, expand, topk in the session | yes; no arithmetic but scatter's and segments' sums | none | point evaluator: the four |
| draws | dropout, randperm, randn_like, gamma, poisson, bernoulli | yes, by a counter; the stream is the order among the draws | none | none |
| solver calls and library functions | code 310, a public function or an estimator's method: 4,919 of 5,142 operations can stand in a program [4] | as the function called: a program inherits that function's state and no more | as the function | as the function |

One door is refused on a vendor: a program run on the caller's own device arrays takes CUDA and ROCm buffers and refuses
Apple's (`autograd/program_device_execution.mojo` 133). Host arrays run there.

A float64 number is one 64-bit word everywhere: the double unit on the host, NVIDIA and AMD, integer arithmetic on Apple
(`core/d64_words.mojo`). So the float64 form has two bodies an operation, and only a run on Apple shows that they agree.

NaN: an operation's NaN carries the vendor's own bits. The results are made one NaN word when they are published
(`core/nan_canon.mojo`), and no primitive above reads a NaN's bits.

## 2. The rewrites

27 rewrites [5]. Every one is host code over the program's words that reads no device, so each library makes the same
rewrite of the same program. Four are `fast` alone. Of the 23 an `identical` build may run, 18 keep the operations and
their order, and 5 can give other words than the program as written, the same ones on every column.

| rewrite | where | words |
|---|---|---|
| a reshape of a reshape; an axis order of an axis order | `autograd/program_optimize.mojo` `_views` (2) | kept: no arithmetic |
| an operation of constants as its answer | `autograd/number_fold.mojo` | kept, EXCEPT for numbers below 1.2e-38: hole 2 |
| unread operations dropped | `_prune` | kept |
| a map moved before an expansion | `_hoist_word_maps` | kept: the same function of the same word, fewer times |
| two equal operations made one | `_duplicates` | kept |
| product, bias and activation as one layer | `_fuse_linear` | kept: the bias is added to the finished sum |
| elementwise steps as one launch, with its backward and its closing sum | `_fuse_chains`, `autograd/chain_rule.mojo` | kept, by a proof that no run has confirmed: hole 5 |
| a value written over its operand; the order slots are handed back in | `in_place_operands`, `program_extent.mojo` | kept: storage only |
| a training step's storage plan | `step_placement_of` | kept: storage only |
| recomputed segments of a step | `checkpoint_segments` | kept: the same operations again |
| a fit's and a loop's constants computed once | `autograd/program_fold.mojo` | kept: the kernel's own words, copied |
| a rule's repeated values computed once | `autograd/rule_duplicates.mojo` | kept |
| two equal calls of a function made one (off) | `autograd/program_calls.mojo` `GRAPH_FUNCTION_MERGE` | kept where the function's row says "repeatable" truthfully; nobody has read the rows body by body |
| gradients only toward what is asked | `autograd/asked_gradients.mojo` | kept |
| a map over units: what no unit changes runs once; unread nodes dropped | `autograd/program_vmap.mojo` (2) | kept |
| a solver's adjoint without the part nobody asked for | `autograd/solver_node.mojo` | changed, every column together |
| a program mapped over units | `program_vmap` | may change a unit's sum order; `Program.vmap_report` says "same_bits" |
| the derivative written as a program | `autograd/program_derive.mojo`, `usermodel/lower.mojo` `_Adjoint` | a program of its own; other words than the session's backward may give |
| an equation simplified and its numbers folded | `equations/expr.mojo` `Pool.made` | changed: c1 (c2 x) is (c1 c2) x, -(a - b) is b - a |
| the lowering: a mean as a sum times 1 / K, long sums cut in runs | `usermodel/lower.mojo`, `usermodel/stages.mojo` | changed for sums above 4,096 terms |
| `fast` alone: a scale of a scale, half-precision products, fused multiply-add in a chain, merges through gradients | `program_optimize_fast.mojo`, `chain_ops_fast.mojo` | changed; refused in an `identical` build at compile time |

**Hole 1, repaired here.** `equations/expr.mojo` `_of_one` folded tanh and softplus of a small number by a series written
with plain `*` and `-`. The compiler fuses such a pair where the host has the instruction
(`tools/ops/contraction_census.py`: "`mojo build` fuses `a*b + c` into one fma by default"), so an Arm host (the Apple
column) and an x86-64 host could write another last digit into the same saved program. `equations/reduction.mojo`
`_stable` had the same form for systems of index 4 and above. Each product is now rounded by itself (`product_apart`).
Bits change for those numbers. Test `identity.w1470.small-numbers-folded`, arm `w1470-series-cut`. The test shows that the
series is the right one; that two hosts agree is shown only by running it on both.

**Hole 2, open** (`autograd/number_fold.mojo` 66 to 124, called by `program_optimize.mojo` `_fold_numbers`). Its note says
each folded word "is the one the run computed". A kernel flushes numbers below 1.2e-38 when it loads and when it stores
(`sequence/ops.mojo` 392 to 398); the fold does not. 1e-5 / 1e-40 is infinite in the run and 1e35 folded. Every column
folds alike, so this does not part the vendors; it parts the optimized program from the unoptimized one. The repair is
one test a fold: leave the node where an operand or the answer is subnormal. It is an optimizer pass, so a Fable lane's
(AGENTS.md part 5); the exact text is in `~/mojolearn-evidence/w1470/tasks.txt`.

## 3. What is already data

Ten places where a public function makes, rewrites or runs a program [6].

| family | what becomes a program | where |
|---|---|---|
| differential operators | the right side u' = F(t, u) of an equation stated by terms and boundaries | `mol/build.mojo` 528, answered at `mol/mol_entry.mojo` 227 |
| equation systems | named quantities and equations, and the projection and selection of a reduced system | `equations/compiled.mojo` 490, `equations_entry.mojo` 349 |
| coupled problems | two programs and their exchange, and two weak forms, as one | `coupling/record.mojo` 160, 326, 376; `coupling_entry.mojo` 54 |
| identified models | SINDy's equation, a reduced model, a universal equation with its network | `sindy/sindy_entry.mojo` 847, `reduced.mojo` 320, `universal.mojo` 236 |
| reaction networks | the rates of a network | `sde/network_program.mojo` 63, `network_entry.mojo` 207 |
| solvers that extend the caller's program | the state with its sensitivities, its resets, a Hessian's product, scenarios, a continuation's system | `optimize/sensitivity_program.mojo` 303, `hybrid_program.mojo` 165, `hessian_program.mojo` 46, `robust_program.mojo` 183, `continuation/program.mojo` 119 |
| operators | the Jacobian of a program and its transpose as a linear operator | `operators/of_program.mojo` |
| networks of coordinates | a network, its derivatives in space and the loss | `autograd/network_graph.mojo` |
| derivative rules | the function's own formula once; the backward is derived | `autograd/function_rule_state.mojo` 160: 1,564 functions over a `RuleStatement` in 245 files, 77 rule families [7] |
| log densities of the laws | one line of text a law | `metricsfn/rules_laws_table.mojo` 104 on |

Finite-element forms, flows' closures, samplers, filters and the solvers take the caller's program and run it; they write
none of their own (`fem/form_program.mojo`, `flow/point_program.mojo`). 24 directories beside `autograd` and `usermodel`
name the point evaluator's functions directly [8].

Two things look like programs and are not in this language: the preprocessing and metrics stages (a list of coarse kernels:
`metrics/metrics_reg_run.mojo`, `x_prep/units.mojo`) and the window filters' passes (`image/ndi_program.mojo`).

An unused fact: most rules of derivative state the function's formula as a program beside the kernel that computes it.
Nothing compares the two values. That comparison would be an independent check of the kernel, or the first candidate body.

## 4. What is a hand kernel

No public numeric function runs a stored program as its body, so all of them are hand kernels; the count is the catalog's
by domain (`docs/tests/latest/capability_coverage.md`, 5,142 operations, of which 601 are estimators; 192 of them answer
text or objects and compute nothing). "Recorded win" means a win written beside the code or in
`docs/apple-fast/EXPERIMENTS.md`. 278 source files cite a measured ratio or a before and after time, losers among them [9].

| domain | operations | recorded win | citation |
|---|---:|---|---|
| stats | 2,806 | no | none found in `core/law_*`, `core/contin_d64.mojo`, `core/special_tails_*` or the experiments' table |
| special | 342 | no | none found in `core/special_*` |
| signal | 201 | no | none found in `src/signal` |
| linalg | 127 | yes | `x_decomp/tsqr_core.mojo` 189, `x_decomp/eigh_tridiag.mojo` 151 |
| nn, language models, transformer, mamba | 140 | yes | `training/neural_identical_experiments.mojo` 132, `autograd/lm_embedding_op.mojo` 21 |
| sparse | 106 | no | none found in `src/sparse`, `src/spectral`, `src/multigrid` |
| metrics | 100 | yes, the label tables | `metrics/metric_labels_device.mojo` 47 |
| optimize, integrate | 109 | no | none found in `src/optimize` |
| ndimage, image | 77 | no | none found in `src/image` |
| cluster, neighbors, manifold | 88 | yes | `x_cluster/minibatch_ptr.mojo` 87, `neighbors/impl/ball_cover/registers.mojo` 915, `x_ann/switches.mojo` 174 |
| interpolate, spatial | 108 | no | none found |
| linear_model, svm | 53 | yes | `core/classical_identical_controls/linear_controls.mojo` 48, `svm/impl/smosolver.mojo` 338 |
| ensemble, tree | 30 | yes | `gbdt/trees_identical_switches.mojo` 65, `xtrees/agnostic_device.mojo` 133 |
| preprocessing, feature_selection, impute | 50 | yes | `preprocessing/minmax.mojo` 50, `x_prep/dradix.mojo` 80, `x_neighbors/nan_cells_words.mojo` 43 |
| density, gaussian_process | 17 | yes | `kde/impl/neighbors/kernel_density.mojo` 3610, `x_neighbors/svgp_b32_gate.mojo` 5 |
| astro, mcrisk, portfolio, constants | 68 | no | `mcrisk/arith_fast.mojo` cites an error bound, not a time |

A domain marked yes holds the named win; a kernel in it without one is still "no". "No" means that the search found none: a
win told in other words is missed by it, so a conversion lane looks again at its own files and says how.

## 5. Candidates

The orchestrator's guess (metrics, preprocessing, simple linear models, pipelines, scorers) does not hold, for reasons in
the code:

- **Metrics** add in float64 by groups of rows (`metrics/metrics_reg_run.mojo`: "the grouped binary64 sums"), which
  neither evaluator can do over a data array on the device; ranking metrics sort; the label tables have a recorded win.
- **Preprocessing**: a transform is a subtraction and a division, but the fits are blocked moments, radix sorts and the
  minmax kernel with a recorded win, and a transformer whose two halves live in two mechanisms is worse than one.
- **Linear models** are a factorization or an iteration: solver calls. Recorded wins.
- **Pipelines and scorers** compose estimators already; they hold no arithmetic to move.

What is a plain composition:

| family | functions | primitives missing | recorded win |
|---|---:|---|---|
| `signal.windows` without parzen, tukey, lanczos and those of Bessel functions or eigenvectors | 17 | none | no: no A/B needed |
| `constants.convert_temperature`, `lambda2nu`, `nu2lambda` | 3 | none | no: no A/B needed |
| the distributions whose tails are elementary (48 laws, eight methods each) | 384 | comparison, selection, log1p, expm1, arctan, arcsin, tan | no: no A/B needed |
| `special`'s elementary functions (expit .. diric) | 30 | the same | no: no A/B needed |
| `astro`'s quaternions and frames | 18 | selection, arctan2, arcsin, floor | no: no A/B needed |
| `mcrisk`'s closed-form prices and Greeks | 7 | selection, the normal distribution with its tail's digits | no: no A/B needed |
| the distributions over ndtr, gammainc, betainc (40 laws) | 320 | those functions and their inverses | no: no A/B needed |

The missing primitives exist as bodies (`core/special_d64.mojo` `sd_log1p`, `sd_expm1`, and the others of `core/special_*`);
they are not in the evaluator's table.

NOT candidates, though elementary at first sight: a quantile found by iteration (the cosine and genexpon laws' `ppf` and
`isf`), semicircular's (an inverse incomplete beta), `ecef2geodetic` with `enu2geodetic` and `ned2geodetic`
behind it and `ballistic_trajectory` in `astro` (loops), and `implied_volatility`. They stay functions that a program may call.

## 6. The evidence the claim needs

**What verify has.** `tools/ops/gen_property_tests.py` writes 91 property tests [10], each of one function (or a few in a
chain), 64 of them with a saved program written by hand. Those programs hold sums, products, divisions, matrix products,
exp and tanh, and the longest has about twenty operations. No generator draws a program, and a search of `tools` and `src`
for a random composition finds none [11]. 8,288 captures of a program stand in the verify tests [12], nearly all of
them a few operations around one call. The native check `usermodel_check` runs on the CPU and a GPU and covers the sums,
the matrix product, numbers, slices and broadcasting, not every operation.

**The smallest addition**, as this inventory stated it (written by lane w1473: section 11 says what it became):

- **Files.** New: `tools/ops/gen_program_tests.py`, `src/core/schema/verify_lanes.d/program_gen_point.json` and
  `program_gen_session.json` (written by it), a tool test. Arms: patches under `src/usermodel/sabotage/` and
  `src/autograd/sabotage/`, and their rows in `tools/identity_lanes/coverage_sabotage.tsv`.
- **What it draws.** A program from a fixed counter (`_hash_unit` of `gen_verify_table.py`, never a library's generator):
  a list of operations, each reading values made before it, from the operations of the evaluator's own table, read from
  `usermodel/words.mojo` so that a new operation is drawn without an edit. Every ordered pair of neighbouring operations
  stands in some program, because a compiler's fusion is between neighbours: 25 by 25 is 625 pairs.
- **Counts.** Point evaluator: 48 programs of depth 16 (48 times 15 is 720 places for the 625 pairs), each in float32 and
  in float64, and its gradient: 48 tests of four calls. Session: 24 programs, of depth 4, 16 and 48, over the 61 tensor
  operations. Two programs hold a sum of more than 64 and of more than 4,096 terms. 74 tests in all, arrays of at most 8
  numbers but for those two.
- **The inputs** hold 0, -0, a subnormal number, a tie, and numbers whose product's rounding differs from a fused one.
- **What decides.** One digest on every column: that is the claim. Beside it, in the session tests, the run as captured and
  the optimized run answer equal words (`same_as`): this is what fails on hole 2. And for the programs of depth 4 a value
  by hand, so that two columns cannot agree on a wrong one.
- **Arms.** One per class: a fused multiply-add in `_dot_one`; partial k mod 3 for k mod 4 in `_reduce_one`; the other
  operand at a tie; a slice's step dropped; an operation left unflushed; a chain that stores between two steps; a fold of
  a subnormal number. An arm that only one column sees (`cpu+gpu` would hide it) is written for the GPU alone.

Depth and classes are then facts in the repository, and a program outside them (deeper, or with another operation) is
outside the evidence.

## 7. What a conversion removes, and what it adds

Measured from the tree: the lines each library compiles are `tools/ops/core_reach_budget.tsv`'s, its units 144 in
`tools/ops/capi_units.json` [13].

| unit | lines compiled | verify tests of the candidate in it | after the conversion |
|---|---:|---:|---|
| `tails` | 51,451 | 747 (21 laws) | stays: it holds the other 15 of its 36 laws, and norm to gamma |
| `tailsmore` | 51,855 | 958 (27 laws) | stays: the other maps |
| `special` | 66,039 | 98 | stays |
| `stats` | 233,385 | at most 102 (`astro`) | stays |
| `filters` | 75,696 | 39 (windows) | stays |
| `random` | 120,069 | 42 | stays: the paths and copulas |
| `constants` | 42,014 | 18 | stays: the table of constants |

So no library disappears in the first wave. What goes is kernels: "one loop, and on a GPU column one kernel, per
distribution and method family" (the map's note on `tails`) for 48 laws.

**The bodies stay until every reader moves.** The laws' files are named by 53 files: the entries of `dists`, `launchrows`,
`launchlaws`, `launchcensored` and their siblings, `statfit`, `pce`, `sensitivity` [14]. They use the same tails for fits,
draws, tests and moments. If `cdf` becomes a program and a fit keeps the Mojo body, one law has two bodies, which AGENTS.md
forbids ("One body per operation"). Either those readers run the program too, or the body is not deleted and the
conversion is not one. The lanes of section 9 say which.

**What it adds.** In `usermodel/eval.mojo` `um_forward_placed`: twelve words read an instruction (278 to 289), once an
instruction, and the choice of the operation inside the loop over elements (`um_binary`, `um_unary`: up to 6 and 14
compares a value, 294 and 298). Run one element an evaluation, both are paid an element. Run a block of elements as the
columns of one evaluation, the twelve words are paid once a block and the compares an element; choosing the operation
before the loop over the columns removes those too, and is the form the runner is written in. Against today's kernels,
which hold the operation at compile time, the rest is a store and a load of every value between two operations. No run
says what that costs. In float64 on Apple an operation is dozens of integer instructions and the difference is likely
small; for a window of a few multiplications it is not.

## 8. What cannot carry the guarantee

- **A user's own kernel**, or a custom operation's own code: none of it is ours. A custom operation written as two
  programs (code 126) is inside.
- **A `fast` library**, and the four `fast` rewrites: `fast` promises no bits.
- **A function that reads entropy without a seed**: the splitters of Andrew's list of 2026-12-08 (`core/seed_none.mojo`,
  group SPLITTER: `train_test_split`, the `KFold` and `ShuffleSplit` families with shuffling, `check_cv`,
  `learning_curve`, `ParameterSampler`, the conformal splitters). With a seed they are inside.
- **A function that reads the process's state, a file or the time.** The planner is told of the first (`OPN_WORLD`).
- **A program that calls a library function** carries that function's evidence, no more: one unverified function inside
  and the whole program is unverified.
- **Another framework's part** of the computation.
- **The same mathematics written in two ways**, or run by the two evaluators: two programs, two answers.
- **Another version of the library.** The guarantee is within one.

## 9. The conversion order

"Now" means before the release. The order is the brief's: no recorded win and nothing missing first, then by the number
of verify tests. Lane 0 comes before every other: without it a converted function gains nothing and loses speed.

| lane | family | functions | tests today [15] | units today | missing |
|---|---|---:|---:|---|---|
| 0 | the runner, the seven primitives, the composition tests, the mark | 0 | 0 | 1 new | it is what is missing |
| 1 | windows and temperature | 20 | 57 | `filters`, `constants` | nothing |
| 2 | the laws of the second range | 27 laws, 216 | 958 | `tailsmore` | lane 0's |
| 3 | the laws of the first range | 21 laws, 168 | 747 | `tails` | lane 0's |
| 4 | quaternions and frames | 18 | at most 102 | `stats` | lane 0's, arctan2, floor |
| 5 | elementary special functions | 30 | 98 | `special` | lane 0's |
| 6 | option prices | 7 | 42 | `random` | the normal distribution |
| later | the laws over ndtr, gammainc, betainc | 40 laws, 320 | 1,419 | `tails`, `tailsmore` | nine special functions as primitives |

Lanes 2 and 3 share `core/law_table.mojo` and the entry `core/special_tails_entry.mojo`. Lane 2 owns both and lane 3
follows it. The others own disjoint files and can run side by side after lane 0.

**Lane 0 (Fable for the evaluator; before everything).** A unit `composed` with one kernel a word (float32, float64) and one
host loop that run any stored record over broadcast arrays, a block of elements an evaluation, the operation chosen before
the loop over the block (`usermodel/eval.mojo`, a new `src/composed/`). Comparison, selection, log1p, expm1, arctan, arcsin
and tan in `usermodel/words.mojo`, `arith.mojo`, `eval.mojo` (value, slope, tangent, reverse) and `lower.mojo`. Bodies
to call: `core/special_d64.mojo` (log1p, expm1), `core/atan_d64.mojo` and, in float32, `identical_log1p` of `checks/numerics.mojo`
and `as_atan` of `astro/math.mojo`; float32's expm1 and tan were not found by name. The tests of section 6, the mark of
section 10. Nothing is deleted.

**Lane 1, windows and temperature.** Files: `signal/design.mojo`, `signal/windows.mojo`, `signal/table_windows.mojo`,
`constants/convert.mojo`, `constants/constants_entry.mojo`. A window is a program of the point's number i and the length n:
a sum of cosines, a Gaussian, a line. A temperature is four numbers and three operations in float64. Deleted afterwards:
the cases of the window loop for these 17 names, the temperature kernel and its host loop. Filter design and
the spectra read the same windows (ten files of `src/signal` import `signal/windows.mojo`), so they read the programs too, or the
case stays.
This is the trial: small, nothing missing, and it shows what the runner costs on the cheapest functions there are.

**Lane 2, the second range of the laws.** anglit, arcsine, bradford, burr, burr12, cosine, dweibull, foldcauchy, genexpon,
genhalflogistic, genlogistic, halflogistic, hypsecant, invweibull, kappa3, kappa4, laplace_asymmetric, loguniform, lomax,
mielke, semicircular, skewcauchy, trapezoid, truncexpon, truncpareto, truncweibull_min, wrapcauchy. Files:
`core/law_maps.mojo`, `law_maps_first.mojo`, `law_maps_more.mojo`, `law_table.mojo`, `special_tails_entry.mojo`,
`metricsfn/function_rows_tails_further.mojo`. A law is one hazard or one map and its inverse, from which the eight methods
follow (the head of `core/contin_laws.mojo` lists them): one program for the map, the methods composed of it. The form that
keeps a small tail's digits is part of the program; a formula copied from the schema's "law" text loses them. Deleted: the
law's kernels in `tailsmore`, and the Mojo body only when `launchlaws`, `launchlawsmore`, `launchcensoredmaps`, `distsmore`
and `statfit` read the program. Six quantiles stay as they are (section 5).

**Lane 3, the first range.** expon, uniform, weibull_min, weibull_max, cauchy, logistic, laplace, gumbel_r, gumbel_l,
genextreme, pareto, genpareto, rayleigh, halfcauchy, triang, powerlaw, fisk, exponweib, exponpow, gompertz, loglaplace.
Files: `core/contin_d64.mojo`, `core/law_further.mojo`, `metricsfn/function_rows_special_tails.mojo`. As lane 2; the other
readers are `launchrows`, `launchrowsmore`, `launchcensored`, `dists`.

**Lane 4, quaternions and frames.** Files: `astro/attitude.mojo`, `astro/geodesy.mojo`, `astro/items.mojo`, and nothing of
`rotation_*.mojo`. A program of one quaternion or one place, a few numbers in and out: what a point evaluation is. float32
with its own reductions of an angle (`astro/math.mojo`), which the program holds as operations. Deleted: the item cells of
these functions and their dispatch.

**Lane 5, elementary special functions.** Files: `core/special_elem_entry.mojo`, `signal/function_rows_special_elem.mojo` and
the groups' cells. log1p, expm1, expit and softplus become primitives by name; boxcox, kl_div, entr, xlogy, huber and the
rest are short programs of them. `FunctionTransformer` and the laws read some of the same cells (units `stagefunctions`,
`launchfunctions`), so a cell is deleted only when they do not.

**Lane 6, option prices.** Files: `mcrisk/bs.mojo`, `mcrisk/units.mojo`. One program of (S, K, t, r, sigma, q) that answers
the price and the five Greeks. `implied_volatility` reads the same core in its loop: it runs the program inside its Newton
step, or the core stays. The normal distribution needs its lower tail's digits (`mc_ncdf`), which 1/2 + erf/2 does not keep.

Kernels with a recorded win are in no lane. They stay as operations a program calls.

## 10. What verification becomes

**Today.** `tools/ops/gen_verify_table.py` writes one row a test; 30,803 tests [15]. A release runs each test on five columns
(`tools/ops/release_targets.py`: x86-64 and Arm CPUs, NVIDIA, AMD, Apple), records the reference from the x86-64 column,
and admits the columns together (`tools/ops/core_verify_admit.py`). `tools/release_changed.py` takes a test from an earlier
record when the bytes of the libraries it opened, its data, the device and the driver are the same.

That last rule already gives part of what is wanted. A composed function is a data file. A change to it changes no
library's bytes, so on a GPU column nothing else runs again. What the mark below adds is that the function itself does not
run there either.

**(a) Running the function on each vendor: not needed, if all of these hold.**

| condition | today |
|---|---|
| 1. Every primitive the program uses is verified on every vendor, in the word used | NOT TRUE: no list ties `usermodel/words.mojo` 84 to 111 to tests. `checks/native_tests/op_facts_rows.mojo` does it for the session's codes on a CPU and a GPU, without comparing vendors |
| 2. Every pass that touches the program gives the same words on every vendor | true by reading (section 2), with hole 1 repaired and not run. That each also keeps the unoptimized words: not at `autograd/number_fold.mojo` 66 to 124 |
| 3. Random compositions cover its operations and its depth | NOT TRUE: no such test exists (section 6) |
| 4. The machine code that runs it is the code that was verified | NOT TRUE, and the most easily missed. The evaluator is `@always_inline` (`usermodel/eval.mojo` 254 on) and is compiled again into the kernels of 24 families. Evidence from one says nothing of what the compiler made of another. It becomes true with lane 0's one unit: then the program is data to bytes already verified |
| 5. Every route the program may take agrees | NOT SHOWN: an Apple library runs a chain's steps one by one and the others in one kernel (`autograd/chain_rule.mojo` 48); the proof has not been run. The point runner has no chains |
| 6. What the program calls is itself verified or inherits | to be checked by the generator for code 310 |

A program written in Mojo source by a generator and then compiled does not meet 4: it is new machine code.

**(b) That the program is the right mathematics: needed, on one column.** The digest cannot show it, and neither can five
columns that agree. Values by hand or from a reference library's fixture, the refusals, the shapes and the dtype: on the
x86-64 CPU column, which is free. The gradient's check is of this kind too.

**(c) Fault arms: on one column**, for faults in the function's own program or its admission. The arms of the primitives
and of the runner stay on the CPU and the GPU.

**(d) Residency stays a GPU's question**, as AGENTS.md says: a count on the CPU proves nothing. It is the runner's: one test
of the runner in each word and each way of handing it arrays replaces a test a function.

**The mechanism.** A schema row gets `"composed": {"program": "<file>", "word": "f32" | "f64"}`, nothing typed by hand
beyond that. `gen_function_schema.py` reads the record, takes its set of operations and its depth, and refuses the row if
an operation or the depth is outside what the composition tests of section 6 cover (read from their files) or if the
function's entry is not the runner. `gen_verify_table.py` then marks the function's tests `inherits`. The runner's
report says so for such a test on a GPU column in a release record: an outcome beside NOT_ON_COLUMN
(`core/verify_types.mojo` 28), for which `core_verify_admit.py` requires, in the same record, MATCHED for every
composition test and every primitive test that the row names. Without them it is a failure and not a pass.

Three rules keep it honest: a missing or moved piece of evidence makes the tests run on every column as now; the mark is
derived and no one can set it; and a user's `python -m mojolearn verify` on a GPU still runs the test, because public
verify is not narrowed. Whether the release may leave these runs out is Andrew's to confirm, since the verify command is
protected (AGENTS.md "The verify command is protected").

**What moves.**

| | tests today | of them residency | to one column | left to the runner |
|---|---:|---:|---:|---:|
| lanes 2 and 3 | 1,705 | 338 | 1,367 | 338 |
| lanes 1, 4, 5 and 6 | 299 | at most 118 | at least 181 | at most 118 |
| first wave | 2,004 | at most 456 | at least 1,548 | at most 456 |
| the laws over special functions | 1,419 | not counted | | |
| all of section 9 | 3,423 | | | |

These are upper limits. A count is of the tests whose name holds the function or the law, so the laws' 1,705 include
tests of moments, fits and draws, which are not converted; the tests named for exactly the eight methods of the 48 laws are
384, and the gradient and residency tests are grouped by law. Of 30,803 the first wave is 6.5 % and everything in section 9
11.1 %, on each of the three GPU columns and the Arm one. Lane 0 adds some 74 tests and one a primitive on every column.

**What this does not say.** Tests are not seconds. Nothing here shows how long the 2,004 take on a GPU column; they are
small elementwise calls, and the slow ones are likely elsewhere. The repository holds no times file yet
(`tools/ops/verify_times.py` writes one a column, of every test's seconds). Before lanes 2 and 3 are started for the sake of
verification cost, a recorded column's seconds should be added up by family: the command is in
`~/mojolearn-evidence/w1470/needs.txt`. If time is the aim, a family with few slow
tests is worth more than one with many fast ones. The other reason for the conversion (one evaluator, one derivative,
formulas a user can read, save and compose) does not depend on that answer.

## 11. The composition tests and the mark (lane w1473, 2027-01-02)

What sections 6 and 10 ask for is written: `tools/ops/program_compositions.py` (the draw, the values, the arms, the mark), called by
`tools/ops/gen_property_tests.py`. Nothing of it has been generated, compiled or run.

**The conditions, and what shows each.**

| a function's identity is inherited if | shown by |
|---|---|
| 1. every primitive its program holds gives the same bits on every vendor | `identity.composed.primitive-*`: a test of its own for every operation of `usermodel/lower.mojo`, for the two library functions and for the solver, each answer stated from a float64 evaluation that is not the library's. A program with an operation that has none does not inherit |
| 2. every rewrite keeps the words, or moves them alike everywhere | `identity.composed.pass-*`: a program on which each graph pass of an `identical` build has work, as written and optimized, held to one digest on each column, so the CPU column alone finds a pass that moves a bit; each drawn program is run both ways too |
| 3. programs nobody planned agree across the columns | `identity.composed.session-*` and `.point-*`: one digest on every column |
| 4. the machine code that runs the program is the code that was verified | a test follows only where it runs its program through the session, by the calls the composition tests make. A solver's evaluator is compiled into the solver's own unit, so a test that hands the program to a solver runs on every column |
| 5. what else it calls is verified | each other function of the test has tests of its own that run on every column, and they are part of the evidence |

**The tests: 127, and 138 where the evaluator has log1p, expm1, arctan, arcsin and tan** (a Session has no method for these five, so no drawn program holds them: the
programs that the library writes for equations do).

| programs | each | tests |
|---|---|---:|
| 35 of one operation (the comparison and the choice among them) | as written | 35 |
| of equations, where the tree has the five: one a function; 2 of 14 functions one in another, 16 operations deep, each of the five in both | as written; of the 2 also optimized, with the gradient, and in float64 by the point evaluator with the slope | 5 + 6 |
| 6 small ones, one a class, whose gradient is worked out by hand | the gradient as written and optimized, in one test | 6 |
| 12 for the session, 16 operations deep, six classes (elementwise, reductions, linear algebra, indexing, library functions, a solver), all 36 ordered pairs | as written twice; by default and optimized; its gradient, pushforward and pullback as written, and optimized | 48 |
| 8 for the point evaluator, 16 deep, four classes, all 16 pairs | in float64 by a quadrature of one node; in float32 by a line search, which asks the value and the exact gradient | 16 |
| 10 for the passes: one each, one for all together, one with a constant below float32's least normal number | as written; optimized, with the report that the pass had work | 20 |
| 1 fit of two steps | as a fit plans it; with its activations recomputed | 2 |

Why the number is enough for the claim made: a compiler joins an operation with its neighbour, so what matters is which operations stand beside which. The walk takes a pair
nobody took first, then a class with an operation nobody took, and a program is kept only where the set is on its way to all 36 pairs and every operation (16 pairs in the point
evaluator), so a whole set leaves nothing out whatever was drawn; there are 180 and 120 places for them. The values are worked out in `+ - * /` and square roots alone, which every machine rounds alike, so every
machine writes the same file. It is not every
pair of operations (23 by 23 in elementwise alone): the claim is by class, and the operation itself has to be in the tests. The rows of the inputs are 5, 65, 7, 130, 6 and 67 numbers, so every second
program adds more than one block of 64. Depth 16 is the claim's limit; a deeper program is not covered.

**What is stated.** The answer of each program; a gradient by hand for each class; of the drawn programs the slope of the pushforward and the pulled-back gradient, from differences of
the float64 value, where both sides of the point agree. Elsewhere (a kink, an input of more than 130 numbers, the gradient of the answer's sum, the line search's) the digest alone holds it.

**Which passes must keep the words: all eight.** The five rewrites of section 2 that may give other words are none of them: a solver's adjoint, `vmap`, the derived
programs, the equations' own simplifier and the lowering run elsewhere. So each pass's optimized digest is held to the written one's.

**The fault arms: 17.** One a class, the reductions' on the CPU library alone and on the GPU libraries alone (each block added from its last term: inside every
tolerance, found by the digest of the two tests whose answer is the sum itself), and one a pass: a step dropped with a view, an order dropped, a constant rounded twice, a value shifted, a fused
activation or factor left out. The GPU one is in `autograd/fold_kernels.mojo` `ag_fold_staged_kernel`, the one kernel that adds a row's blocks on NVIDIA, AMD and Apple.

**Found by these tests.** Hole 2 of section 2 is the program `pass-number-fold-below-normal`: as written it answers tanh(x), optimized tanh(x) + 1. Lane w1463's commit 4641ca07fa
repairs it: a constant is read as a kernel reads it, the product is then 0 where its float64 number is 1e-10, so the fold leaves it an operation and both runs answer tanh(x).

**The mark.** A function's row says `"composed": {"writer": [..], "classes": [..], "passes": [..]}`. `gen_function_schema.py` reads the operations out of the writers'
sources, every branch of them, and refuses a mark that is not theirs; it refuses a list of writers that leaves out a file beside them which makes a record or puts another operation. Of a function that is
handed no program of the caller's, a test that states a program with an operation the writers do not put is refused too. A function whose BODY is a stored program says
`"composed": {"body": <the file>, "program": <the text's name>, "word": "f32" | "f64" | "f32+f64", "classes": [..]}`: the operations and the depth are read from that text, and the text must be the one the
function's own entry asks the runner for, in that word. Its tests run on every column: the runner's kernel is a compilation of its own (the unit `composed`), which no composition test reaches. A mark by itself gives nothing. `gen_verify_table.py` decides each TEST of the function and writes `src/core/verify_inherited.tsv`: a
test follows only where it states the program's words (`int_words`), so that the CPU column holds the function to that program, and where the operations,
the pairs, the depth and the passes of that program lie in what the composition tests cover. Otherwise the row says `runs` and what is missing.

**The release.** A GPU column leaves such tests out only when it is run with `--inherit` (`tools/ops/core_verify_column.sh`; `CORE_INHERIT=1` for the release's job). Its document then
names them under `inherited`, with no cell, no digest and no count. `core_verify_admit.py` lists each as inherited, with its evidence, only where that evidence ran and matched on that
same column and the test itself matched on the CPU columns given; otherwise the admission fails. The release command needs the switch as well: without `CORE_INHERIT=1` in its own
environment the admission and the ledger refuse every column that left a test out. The column's row in `docs/tests/latest` says how many did not run. The switch is off and stays off until Andrew says so: for 0.9.2 every function is verified on every column, marked or not
(AGENTS.md "Algorithms are composable programs wherever they can be"), and that run is the evidence for the marks. A user's
`python -m mojolearn verify` runs every test, always. Both CPU columns run them all, because a writer of programs is host code and the two processors are where it can differ.

**The worked examples.** `integrate.system_program` and `pde.method_of_lines`, each with one test that states its whole program by hand (`composed_marks_w1473.json`: 5 and 11 operations
deep) and runs it in a session. Their other tests do not state the words, so they run on every column as before.

**What is not covered.** A user's own kernel; a `fast` library; a function that draws without a seed; programs mapped over units (`vmap`), loops and branches of programs; a test that runs its
program inside a solver; the session's operations beyond those a saved program may hold for the point evaluator, except the expansion and the named axis order of the pass programs; the
host code of a GPU package, which is the same source for the same two processors and is not run by itself.

## The searches

All with `rg` over `src`, `tools` and `docs`.

1. `usermodel/words.mojo`, the `UO_*` constants, read whole. 2. The `OPS_*` constants of `src/autograd` and
`program_op_name`, counted by hand without the reserved 47, the deleted 22 and the plan's own 315. 3. `usermodel/lower.mojo`
lines 60 to 93. 4. `program_capturable` in `docs/tests/latest/capability_coverage.md` line 8. 5. The passes of
`program_optimize.mojo` `_passes` and the `is_defined["MOJOLEARN_GRAPH_..."]` switches of `src/autograd`, each opened; the
table's rows that name two count as two and the four of `fast` as four. 6. Files with `um_record_answer(`, `UmRecord(`,
`MolRecord(` or `RecordWriter(`, and the two rule tables. 7. `def ...(... mut s: RuleStatement`: 1,564 lines in 245 files,
helpers among them; `RuleFamily)`: 77 files. 8. Counted by hand from the files that name `um_forward`, `um_backward`,
`um_outputs` or `um_lower_record`, without checks and without the trees, whose `num_outputs` the pattern also meets. 9. `[0-9]\.[0-9]+x` or `a -> b ms`, without checks: 278 files;
the citations from `to the IDENTICAL default` and `measured winner`. 10. Rows of `src/core/schema/property_tests.tsv`.
11. `fuzz|random program|random composition|randomly composed`. 12. `"method": "capture"` in `verify_lanes.d`.
13. `{"unit":` in `capi_units.json`. 14. Files that name `core.contin_d64`, `core.law_further`, `core.law_maps*`,
`core.law_last` or `core.law_gamma`. 15. First column of `src/core/verify_expectations.tsv`: all rows 30,803, and the rows
whose test name holds the family's functions.
