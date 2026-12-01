# neuralops: graph layers, a molecular message-passing network, neural operators (lane nf-neural-ops, 2026-12-01)

`mojolearn.neuralops`. Code: `neuralops/` (body, fold, program, host and device runners, checks, sabotage),
`pde/neuralops_spectral.mojo` (the spectral convolution's mode bodies, beside the PDE family's spectral solvers),
`chem/neuralops_features.mojo` (the network's atom and bond features over the chem family's graph record),
`bindings/neuralops_door.mojo`. Nothing here has been compiled or run yet.

## Methods

| public name | what | reference module and names |
|---|---|---|
| `gcn_conv`, `gcn_conv_backward` | Kipf-Welling graph convolution, add_remaining_self_loops, symmetric normalisation | PyG `GCNConv`: `lin.weight`, `bias`; `improved`, `add_self_loops`, `normalize`, `edge_weight` |
| `sage_conv`, `sage_conv_backward` | GraphSAGE, mean aggregation, root weight | PyG `SAGEConv(aggr="mean")`: `lin_l.weight`, `lin_l.bias`, `lin_r.weight` |
| `gat_conv`, `gat_conv_backward` | graph attention, H heads, concat or mean, no dropout | PyG `GATConv`: `lin.weight`, `att_src`, `att_dst`, `bias`; `heads`, `concat`, `negative_slope`, `add_self_loops` |
| `gin_conv`, `gin_conv_backward` | GIN with nn = Linear, ReLU, Linear | PyG `GINConv(nn)`: `nn.0.*`, `nn.2.*`; `eps` |
| `mpnn`, `mpnn_backward` | message passing over molecules: h0 = relu(lin_in x); T rounds of m = relu(msg_node h_src + msg_edge e), sum, h = relu(upd_msg sum + upd_node h); sum readout; lin_out | a simplified Gilmer et al. MPNN: the edge network is a linear edge term, the update one ReLU layer (no GRU), the readout a sum (no Set2Set) |
| `spectral_conv1d`, `spectral_conv1d_backward` | FNO spectral convolution, 1-D | neuraloperator `SpectralConv` (n_modes=(m,)): weight (in, out, m) complex as (..., 2) |
| `deeponet`, `deeponet_backward` | unstacked DeepONet, branch last layer linear, trunk all activated, scalar bias | DeepXDE `DeepONet` |

Every method has a device path and a host path from one body: the program of `neuralops/no_plan.mojo` runs step by
step, each step's elements through `no_step_point` (one GPU thread per element; the host splits the elements across
its cores). Nothing is CPU only. The graph views (CSR by target and by source) are made once per call on the host
from the integer edge list, before RUN (integer work, the same words for every column).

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
| reductions | `neuralops/no_fold.mojo` `NoFold` | terms in the stated order (channels k ascending; graph rows in CSR slot order, ascending neighbour then edge id; batch and node rows ascending), leaves of 16 left to right, leaf sums by the binary-counter tree |
| neighbourhood order | `neuralops/no_plan.mojo` `_csr` | two stable counting passes: a row's slots in ascending (neighbour, edge id) |
| self loops | `no_graph_build` | GCN: one per node, an existing loop keeps its weight (the last in edge order), others 1 or 2 (`improved`); GAT: existing removed, one per node; SAGE, GIN, MPNN: as given |
| ReLU | `no_act`, `no_act_back` | y > 0 keeps v; the backward passes g where the OUTPUT is > 0 (nothing at 0) |
| leaky ReLU (GAT) | `no_leaky`, `no_edge_softmax_back_point` | s > 0 the identity; the backward reads the stored score (slope >= 0 is refused otherwise) |
| softmax maximum | `no_edge_softmax_point` | `portable_fmaxf` in slot order (a total order of the words: no tie depends on the fold) |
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
