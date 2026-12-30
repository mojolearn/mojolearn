# Mojolearn's neural networks against PyTorch 2.14.1: the state on 2026-12-29

Current text only. The first reading (lanes w594 and w595, 2026-12-21) with its fix tasks (S, N, O, L, I, V1, V2, U, M),
the update formulas read term by term and the evidence for the construction question is in git,
`git show 37878d8620:docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md`; notes in the code that cite a task, a step (N5) or a
decision (D8) cite that text, and the defects and decisions keep their numbers below. Its table,
`pytorch_alignment_2026-12-21.tsv`, is the reading of 2026-12-21 and is not kept current: `PROBED_ALIGNMENT_2026-12-29.tsv`
(families `torch`, `torch.nn`, `torch.nn.functional`, `torch.optim`) is.

The rule is AGENTS.md part 2, "The interface hierarchy": names, order and return forms follow PyTorch; a default never
follows it into an answer that varies between runs. The fixes named here are written; the probe (lane w1104, Q1) has
not been run again on the last of them, and what has been compiled and run is in `OPEN_WORK_0.9.2.md`.

## (a) Final counts

| verdict | count | what |
|---|---|---|
| FIXED | 119 | the first argument of 96 Session operations and of 6 `training` functions is `input`; `RMSNorm`'s eps; the schedulers' `get_lr`; the layers' `reset_parameters` |
| REFUSED in words | 123 | 94 arguments (22 in `torch.optim`, 72 in `torch.nn`) that stand at their place, PyTorch's default accepted; 29 methods: the optimizers' hooks and `profile_hook_step`, `get_lr` where PyTorch's raises, `reset_parameters` of the three layers that hold no weights |
| OPEN | 0 | |
| BY DESIGN | 32 | below |

Also removed: `count_include_pad` of the max pools and `binding` of `importers.onnx.read`, which were taken and not read.

Refused in words: `foreach`, `fused`, `capturable`, `differentiable` of the optimizers; `device`, `dtype`, `bias` of the
norms, `padding_mode`, `return_indices`, `inplace`, `elementwise_affine` of the layers, `dim` of `Softmax`, `start_dim`
and `end_dim` of `Flatten`, `beta` and `threshold` of `Softplus` where the layer has one value.

## (b) The differences

### The fifteen defects of 2026-12-21: each answers as PyTorch now

1. `Sequential.parameters()` gives the model's own parameters; an optimizer's `step` updates the model.
2. `Session.linear` takes the weight as (out, in). 3. `multihead_attention` takes PyTorch's two weight layouts.
4. `cross_entropy`: `weight` per class, `ignore_index=-100`; ours by position is `position_weight`.
5. `backward` accumulates. 6. `ConstantLR` multiplies by `factor` for `total_iters` steps. 7. `OneCycleLR` cycles momentum.
8. Positional orders of the pools, the convolutions and `Embedding.from_pretrained`.
9. `lstm`, `gru`, `rnn`: gradients reach `h_0` and `c_0` and start from `c_n`.
10. `tensor` and `arange` keep the shape (n,). 11. `argmax`, `argmin`: `dim=None` reads the input flat.
12. `pad` lists pairs from the last axis. 13. `take` reads flat. 14. `flatten(start_dim=0)`.
15. `equal` answers one value; the elementwise comparison is `eq`.

### By design

- **float32 and ids**: a session holds float32 values and int32 ids. Comparisons, logical operations and `one_hot` answer
  0 and 1; the Fourier transforms a last axis of 2; `argmax` float positions unless `int32=True`.
- **One order on every device**: sums, scans and scatters fold in one fixed order; equal values are taken at the lowest
  index; subnormal results are 0; dropout and draws come from seeded streams; `gradcheck` has float32 tolerances.
- **A finite answer or a refusal where PyTorch gives NaN**: a query whose every key is masked answers 0;
  `logsumexp`'s gradient on an infinite row is 0; centered `RMSprop` clamps a negative variance (decision D9, open).
- **No function of the caller runs inside an operation**: a custom `forward`, hooks, `LambdaLR` with a Python function and
  `step(closure)` are refused; `Session.custom_op` and an ONNX file are the ways in.
- **Older or private spellings**: `min_value`, `max_value` of `Hardtanh`; `_weight`, `_freeze` of `Embedding`.
- **NumPy's `axis` and `keepdims`** are taken beside `dim` and `keepdim` (one parameter; both given is refused).
- **`reset_parameters` draws from this library's seeded sequence**: PyTorch's distribution for the layer, other numbers.
- **`device` of a layer is by name; `dim` is -1 where PyTorch's None warns.**
- **Names kept on the Session**: `tensor(x)` and `upload` take a host array, not a tensor (PyTorch's `data`); `nn_conv`
  has PyTorch Geometric's `x`; `transpose` takes `a, b`; `tile` takes `reps`; in `split` an int is the number of pieces, as
  NumPy's, where PyTorch's is a size.
- `LAMB` and `Lion` have no reference in PyTorch; they follow their documented formulas.

## (d) Decisions

D1 both the declarations and the builder, one representation, one documented style per language; D2 the modules `nn`,
`nn.functional`, `nn.init`, `optim`; D3 `compile` is `configure`; D4 real `torch.nn` objects only in the whole-model adapter;
D5 `batch_first` both ways, PyTorch's default; D6 both convolution bodies stay until measured; D7 the Session's defects 9 to
15 fixed as PyTorch; D8 `hardsigmoid` with PyTorch's slope 1/6 (`alpha=0.2` gives ONNX's).
Still Andrew's: D9, PyTorch's NaN answers where a Session's are finite or refused. Until then ours are kept and documented.

## Part 4: construction (decision D)

A layer has one schema row. The generator makes the builder's method and the declaration's class from it, with the same
parameter names; both reach one admission (`src/autograd/sequential_admit.mojo` `seq_layer_words`) and one append, and
after the append the declaration is not read again. The class adds the explicit input size, checked against the width of the
layer before it; the builder's method and the `Lazy*` classes infer it.

Documented style: Python, Julia and MATLAB the declarations; R the builder through the pipe; C, C++, Rust, Go, Mojo and
Lean the builder. A Python `nn.Module` with a `forward` is refused, naming the ONNX export. Training loops: `fit` runs
wholly in the core; `train_step` is one call per step; `loss_and_grads` with `apply_gradients` two; PyTorch's own loop runs
on the Session.

## (e) What could not be determined by reading

- Whether the two convolution bodies (D6) are equally fast: a measurement.
- `LAMB` and `Lion` against timm and lion-pytorch, which are not among the reference sources on this machine.
- `fit`'s stopping rule has no reference in PyTorch.
