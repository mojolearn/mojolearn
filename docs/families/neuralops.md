# neuralops: graph layers, a molecular message-passing network, neural operators (lane nf-neural-ops, 2026-12-01)

`mojolearn.neuralops`. Code: `src/neuralops/` (body, fold, program, host and device runners, checks, sabotage),
`src/pde/neuralops_spectral.mojo` (the spectral convolution's mode bodies, beside the PDE family's spectral solvers),
`src/chem/neuralops_features.mojo` (the network's atom and bond features over the chem family's graph record),
`bindings/neuralops_door.mojo` (deleted with the old Python package, 2026-12-08: the family is reached through the C
library, `src/capi/`). Nothing here has been compiled or run yet.

## Methods

| public name | what | reference module and names |
|---|---|---|
| `gcn_conv`, `gcn_conv_backward` | Kipf-Welling graph convolution, add_remaining_self_loops, symmetric normalisation | PyG `GCNConv`: `lin.weight`, `bias`; `improved`, `add_self_loops`, `normalize`, `edge_weight` |
| `sage_conv`, `sage_conv_backward` | GraphSAGE, mean aggregation, root weight | PyG `SAGEConv(aggr="mean")`: `lin_l.weight`, `lin_l.bias`, `lin_r.weight` |
| `gat_conv`, `gat_conv_backward` | graph attention, H heads, concat or mean, no dropout | PyG `GATConv`: `lin.weight`, `att_src`, `att_dst`, `bias`; `heads`, `concat`, `negative_slope`, `add_self_loops` |
| `gin_conv`, `gin_conv_backward` | GIN with nn = Linear, ReLU, Linear | PyG `GINConv(nn)`: `nn.0.*`, `nn.2.*`; `eps` |
| `mpnn`, `mpnn_backward` | Gilmer et al.'s MPNN: lin0 + ReLU; T rounds of the edge network (NNConv, aggr mean or add, root + bias, ReLU) and a GRU update; Set2Set readout; lin1 + ReLU; lin2 | PyG's QM9 example (`examples/qm9_nn_conv.py`): `lin0`, `conv.nn`, `conv.lin`, `conv.bias`, `gru.*_l0`, `set2set.lstm.*_l0`, `lin1`, `lin2` |
| `spectral_conv1d`, `spectral_conv1d_backward` | FNO spectral convolution, 1-D | neuraloperator `SpectralConv` (n_modes=(m,)): weight (in, out, m) complex as (..., 2) |
| `spectral_conv2d`, `spectral_conv2d_backward` | FNO spectral convolution, 2-D (two corner mode blocks) | neuraloperator `SpectralConv` (n_modes=(m1, m2)), FNO2d's weights1 / weights2 stacked: (in, out, 2 m1, m2, 2) |
| `spectral_conv3d`, `spectral_conv3d_backward` | FNO spectral convolution, 3-D (four corner mode blocks): the 2-D bodies over flattened rows | neuraloperator `SpectralConv` (n_modes=(m1, m2, m3)): (in, out, 2 m1, 2 m2, m3, 2) |
| `deeponet`, `deeponet_backward` | unstacked DeepONet, branch last layer linear, trunk all activated, scalar bias | DeepXDE `DeepONet` |
| `network_init`, `network_fit`, `network_fit_backward` (the fit's steps transposed: `src/autograd/program_fit_back.mojo`), `network_evaluate`, `network_evaluate_backward`; the classes `PINN`, `DeepONet` | a field u(x) or an operator G(a)(x) fitted to an equation's residual and to values at points (`src/autograd/network_fit.mojo`, `network_graph.mojo`: session operations, `program_jvp`, Program.fit's loop; no kernel of its own) | Raissi et al. 2019; Lu et al. 2021 (DeepONet; residual-based refinement); names: DeepXDE's `FNN` and `DeepONet` (`layer_sizes`, `layer_sizes_branch`, `layer_sizes_trunk`) |
| `pino_init`, `pino_fit`, `pino_fit_backward`, `pino_evaluate`, `pino_evaluate_backward`; the class `PINO` | `nn.FNO`'s model fitted to an equation's residual on its grid and to solutions (`src/autograd/pino_fit.mojo`; the layers: `src/autograd/fno_layers.mojo`, which `nn.FNO` reads too; no kernel of its own) | Li et al. 2021 (PINO); names: neuraloperator's `FNO` |

Every method has a device path and a host path from one body: the program of `src/neuralops/no_plan.mojo` runs step by
step, each step's elements through `no_step_point` (one GPU thread per element; the host splits the elements across
its cores). Nothing is CPU only. The graph views (CSR by target and by source) are built by the program's own steps
on the running column (round 2): the edge list with the self-loop rule, a bitonic sort per view (key: row, neighbour,
edge id; unique, so the schedule cannot reach a word), a binary search per row. The host reads the edge index once,
in UNPACK, only to refuse an index outside the graph.

## One body with `mojolearn.GCNConv` and `mojolearn.SAGEConv` (round 2)

Compared by reading `python/mojolearn/_cnn_graph.py`, `src/x_cnn/graph_layer_run.mojo` (`gcn_graph_run`,
`gcn_forward_host_run`, `sage_forward_host_run`) and `src/x_cnn/ops.mojo` (`spmm_at`, `gcn_deg_at`, `gcn_norm_at`):

| | x_cnn GCNConv / SAGEConv | neuralops gcn_conv / sage_conv (round 1) | now |
|---|---|---|---|
| GCN self loops | add_remaining_self_loops, last existing loop's weight, fill 1 / 2, ONLY when normalize | added whenever add_self_loops | same algorithm (fixed here: loops only when normalize, as PyG) |
| GCN normalisation | deg = row fold of weights, `identical_rsqrt`, dis[src] w dis[dst] | 1 / `identical_sqrt` | one body: `gcn_dis`, `gcn_norm_value` (x_cnn's expressions) |
| propagation | CSR SpMM, slots in (neighbour, edge) order, ordered chain | NoFold leaves of 16 | one body: `graph_row_fold` (the GEMM contract's fold: x_cnn's chain up to 128 slots) |
| transform | the pinned GEMM (contract leaves + tree, rtf multiply-add) | mul-then-add dot | one body: `NoFold.push_mul_add` IS the contract cell (its helpers `_fold_push`, `_fold_drain`, `rtf_mul_add`) |
| bias | ftz(y + b) after the propagation | the same | the same |
| SAGE mean | sum / count (+0 for an empty row), lin_l + bias, then + lin_r x | sum / count unflushed | one body: `graph_mean` |
| SAGE options | aggr sum / mean / max, normalize, project, root_weight | mean, root only | the same algorithm for the default options; x_cnn keeps max, L2 normalize and project |
| activation | none | none | the same |

Same algorithm: x_cnn's spmm / degree / norm bodies now CALL `src/neuralops/no_graph_fold.mojo`; the serial loops that
stood there are deleted. Bits of x_cnn change only for a graph row of more than 128 slots (the contract's tree past
the first leaf); the lane fixtures' rows hold at most four. The boundary test
`test_one_body_with_the_layer_classes` asserts equal words for the forward of both classes. Different, kept under
distinct names: SAGE's max aggregation, L2 normalisation and projection (x_cnn only). NOT unified (owed): the
backward compositions (x_cnn's go through src/autograd/graph_tape.mojo; the order in which the tape adds the root and
neighbour terms of dx was not verified against this family's), ops.Session's `nn_conv` / `dmpnn`
(src/autograd/gnn_edge.mojo, the Exec tape world) against this family's edge network, and the neural family's GRU / LSTM
bodies against `src/neuralops/no_cells.mojo`.

## The spectral convolution's backward

y = Re IFFT(Y) (the inverse scaled 1 / N), with Y_k = sum_i X_ik W_iok for k < m and Y_{N-k} = conj(Y_k) for 1 <= k < m (m <= N // 2).
With G = FFT(g): dL/dY_k = Gamma_k = (2 / N) G_k for 1 <= k < m and Re(G_0) / N for k = 0 (the imaginary part of
Y_0 does not reach y). Then dL/dX_ik = sum_o Gamma_ok conj(W_iok), dL/dW_iok = sum_b Gamma_bok conj(X_bik), and
dx = Re of the unscaled inverse DFT of dX (zero above the modes). The native check holds the bilinear identity
<g, y> = <dx, x> = <dW, W>.

## Pinned decisions (the hazard rows)

| row | where | rule |
|---|---|---|
| products | every body | `identical_mul`, every sum and product flushed (`ftz`): no fused multiply-add anywhere |
| reductions | `src/neuralops/no_fold.mojo` `NoFold` | the pinned GEMM contract's fold by its own helpers: leaves of `contract_leaf_size(k)` (one ordered chain up to 128 terms), the balanced tree above; dots by `rtf_mul_add`; terms in the stated order (channels ascending; graph rows in CSR slot order; batch and node rows ascending) |
| graph views | `src/neuralops/no_graph_build.mojo` | bitonic sort on (row, neighbour, edge id), unique keys; binary search per row |
| GRU / LSTM | `src/neuralops/no_cells.mojo` | PyTorch's gate order and formulas, portable sigmoid / tanh, every product pinned |
| neighbourhood order | `src/neuralops/no_plan.mojo` `_csr` | two stable counting passes: a row's slots in ascending (neighbour, edge id) |
| self loops | `no_graph_build` | GCN: one per node, an existing loop keeps its weight (the last in edge order), others 1 or 2 (`improved`); GAT: existing removed, one per node; SAGE, GIN, MPNN: as given |
| ReLU | `no_act`, `no_act_back` | y > 0 keeps v; the backward passes g where the OUTPUT is > 0 (nothing at 0) |
| leaky ReLU (GAT) | `no_leaky`, `no_edge_softmax_back_point` | s > 0 the identity; the backward reads the stored score (slope >= 0 is refused otherwise) |
| softmax maximum | `no_edge_softmax_point` | the first maximum in slot order (`core/lse_line.mojo`, the one softmax body: serial `>`, a NaN never replaces) |
| GCN degree | `no_gcn_deg_point` | deg > 0: 1 / sqrt(deg) (`identical_sqrt`, `identical_div`); otherwise 0 |
| empty mean | `no_agg_point`, `no_mean_scale_point` | a row with no slot gives 0 |
| spectral truncation | `no_spec_mul_point`, `no_spec_dx_point` | integer tests on the mode index |
| transcendental | every body | `identical_exp`, `identical_tanh`, `identical_sqrt`, `identical_div` |
| coefficients | `no_plan`, the door | 1 + eps, 1 / N, 2 / N, the slope: one rounding of a float64 expression on the host, read by both columns |

No random numbers are drawn: every parameter is the caller's.

## The comparison to measure later (not run)

- Graph layers: PyTorch Geometric 2.x on the same GPU, `GCNConv`, `SAGEConv(aggr="mean")`, `GATConv(dropout=0)`,
  `GINConv(Sequential(Linear, ReLU, Linear))`, float32, the same weights loaded into the modules, forward plus
  `backward()` of `(out * g).sum()`; pin `cached=False`, `add_self_loops`, `normalize`, `improved`, `heads`,
  `concat`, `negative_slope`, `eps`, `torch.backends.cudnn.deterministic` irrelevant (scatter ops), and record
  `torch.use_deterministic_algorithms(False)` (PyG's scatter is atomic). Graphs: ogbn-arxiv-sized random graphs
  and a non-board graph.
- MPNN: the same architecture written in PyG (`MessagePassing` with the linear edge term, sum aggregation,
  `global_add_pool`), weights copied; RDKit is not used (the graph comes from `mojolearn.chem.read_smiles`).
- Spectral convolution: neuraloperator's `SpectralConv(in, out, n_modes=(m,))` with the complex weight copied,
  float32, `fft_norm="backward"`.
- DeepONet: DeepXDE's `DeepONet` (PyTorch backend), `activation` relu / tanh, the same layer sizes and weights.
- Quality: each forward against a float64 evaluation of the same definition; each backward against the identities
  of the native check.
