# One body: the symmetric tridiagonal eigenproblem (lane w530-t8, 2026-12-20)

Task T8 of the expose list (`linalg.eigh_tridiagonal`, `linalg.eigvalsh_tridiagonal`). The rule is AGENTS.md "One body
per operation". This file lists every site of the operation that the task's row names, what each now calls, and why
its words do or do not move. It is the record of the fold. The runs that check it are the release's native checks and
verify tests named at the end.

## The two bodies, one per precision

| Precision | Body | Who calls it |
|---|---|---|
| float32 | `src/x_decomp/eigh_tridiag_cells.mojo`: `td_sturm_kern`, `td_bisect_item`, `td_gap_item`, `td_vec_item` (bisection in double-float, twisted vectors) | the dense eigh's tridiagonal route (`host_eigh_td`, `eigh_td_enqueue`), the executor op `eigh_op_tridiag` / `eigh_op_tridiag_host` (the Lanczos T solve of KernelPCA, Isomap and MDS), and `linalg.eigh_tridiagonal` / `eigvalsh_tridiagonal` on float32 input (`src/decomposition/tridiag_fn_run.mojo`) |
| float64 | `src/core/tridiag64.mojo`: `t64_sturm`, `t64_eig_unit`, `t64_inverse_iteration`, `t64_cluster_unit` (bisection and inverse iteration over float64 words) | `scipy.signal.windows.dpss`'s tapers (`src/signal/dpss.mojo`, through `signal/host/dpss_host.mojo` and `signal/device/dpss_device.mojo`) and the multitaper estimators that read them, and the two public functions on float64 input |

Why two and not one: the float32 body is the dense eigh's measured route (EXP:476, the tridiagonal route's KEEP
verdict) and runs inside fits on float32 data; replacing it with float64 words would change the hand-tuned kernels
of those fits (AGENTS.md "When a removal needs a measurement"). The float64 body is what DPSS needs: its
concentration ratios decide `low_bias` and the adaptive weights, which the float32 body cannot give. This is the rule
the special functions follow (one float32 and one float64 body). Inside each precision there is now one body.

## The sites

| Site (as the task's row names it) | Before | Now | Words |
|---|---|---|---|
| `signal/dpss.mojo` `dpss_sturm` | DPSS's own Sturm count, `d_t` and `e_t` recomputed from the closed forms in every step | `core/tridiag64.mojo` `t64_sturm`, reading arrays that `dpss_de_unit` fills once per design with the same `dpss_diag` / `dpss_off` words | unchanged: the same statements on the same words |
| `signal/dpss.mojo` `dpss_eig_unit` | DPSS's own bisection (Gershgorin from the positive `e_t`, `pivmin` from the closed-form largest `e_t`) | `t64_eig_unit(d, e, M, M - 1 - k)`; Gershgorin reads `abs(e)` (the same word for a positive `e_t`), `pivmin` from the scanned largest `abs(e)` (the same word: `t (M - t) / 2` is largest at `t = M / 2`) | unchanged |
| `signal/dpss.mojo` `dpss_vec_unit` | DPSS's own dgttrf / dgtts2 inverse iteration from the ramp, then SciPy's sign | `t64_inverse_iteration(d, e, M, lambda, ws, row, 1, 0)` (no earlier cluster vectors: the ramp start, the same statements), then the same SciPy sign in `dpss_vec_unit` | unchanged |
| `x_decomp/eigh_tridiag_host.mojo:302` `host_eigh_td` | already calls `host_td_solve` (the items `td_bisect_item`, `td_gap_item`, `td_vec_item`; folded by lane integ-w2) | the same; `td_vec_item`'s call passes its column and row stride (`k, n`) | unchanged (indices only) |
| `x_decomp/eigh_ops_host.mojo:99` `eigh_op_tridiag_host`, `x_decomp/eigh_ops.mojo:250` `eigh_op_tridiag` | `host_td_solve` / `td_solve_enqueue` on the items, the Jacobi fallback | the same; also the public functions' fallback for a refused float32 problem | unchanged |
| `x_decomp/eigh_tridiag_cells.mojo:191` `td_sturm_kern` | the Sturm count of the bisection | the same; also the public functions' select='v' count (`td_count_item`) | unchanged |
| `x_decomp/lanczos_host.mojo:82`, `x_decomp/lanczos_dev.mojo:228` (the Lanczos T solve) | call `eigh_op_tridiag_host` / `eigh_op_tridiag` | the same | unchanged |

Searched for other copies: `rg -i 'sturm|tridiag|stebz|steqr|tqli'` over `src/` finds no other tridiagonal
eigensolver (the spectral Lanczos restart solves an arrowhead-plus-tridiagonal matrix by Jacobi:
`spectral/checks/symmetric_eig_host.mojo`, a different matrix).

## What each changed function costs its existing callers (AGENTS.md "Care")

| Function | Callers, how often | Old work | What an existing caller pays now |
|---|---|---|---|
| `td_vec_item` | `td_vec_kernel` (one thread per eigenvalue), `host_td_solve` (one task per eigenvalue), once per solve | row index `i * n + k` | row index `i * ld + col` with `col = k`, `ld = n`: the same multiply and add; nothing added in the row loops |
| `dpss_eig_unit` | one unit per taper, once per design | Sturm steps recomputed `d_t` (two products) and `e_t` (one product) per point per halving | two loads per point per halving (fewer operations); one scan of `e` (M words) per unit for `pivmin`, outside the halvings |
| `dpss_vec_unit` | one unit per taper, once per design | `d_t`, `e_t` computed per point once per factorization | loaded per point; one scan of `e` per unit for the pivot floor; the Gram-Schmidt loop runs zero times (no cluster) |
| DPSS host and device runs | once per design | none | one stage writing the design's `d`, `e` (2M words, one item per point, across the cores or threads) and their two buffers |

## Bits

None of the decompositions' answers move (the float32 body's arithmetic is unchanged). DPSS's tapers and ratios keep
their words (the same statements on the same words). The two public functions are new.

## The checks that decide it (release tier)

- Verify tests: `linalg.eigh_tridiagonal` (float32 body, vectors, split T), `linalg.eigvalsh_tridiagonal` (float64
  body), and `src/core/schema/verify_lanes.d/linalg_t8.json` (float64 vectors, float32 select='i', select='v' counts,
  a broadcast batch, a zero T); the existing DPSS / multitaper and eigh / KernelPCA verify tests (their references
  must hold: the words are unchanged).
- Fault arms: `coverage-linalg-tridiag-vec-norm` (`src/x_decomp/sabotage/tridiag_vec_norm.patch`) and
  `coverage-linalg-tridiag64` (`src/core/sabotage/tridiag64_body.patch`) in `tools/identity_lanes/coverage_sabotage.tsv`.
