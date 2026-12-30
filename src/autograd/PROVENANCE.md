# Provenance of the derivative rules' reference conventions

Where a function has no derivative, the value a rule gives there is a convention. This file records the conventions taken
from a reference library, and how each was established. No source code of another library was used to write a rule, and no
Modular source (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| The gradient of a distance at two equal rows: 0, for every metric and every `p` | `../spatial/rules_distances.mojo` | `torch.cdist`, by the run below (for the metrics PyTorch has: `p` = 0.5, 1, 1.5, 2, 3, inf). For the others (Jensen-Shannon among them) it is Mojolearn's own extension of the same rule |
| A tie for the greatest difference (`'chebyshev'`, `'minkowski'` with `p=inf`): every tied coordinate takes the whole gradient | `pair_adjoint_ops.mojo`, `../spatial/rules_distances.mojo` | `torch.cdist` with `p=inf`, by the run below |
| A tie for a norm (`linalg.norm`, `linalg.cond`): shared equally | `../decomposition/rules_linalg.mojo`, `../decomposition/rules_linalg2.mojo` | The documentation of `torch.amax` in the installed package (`torch/_torch_docs.py`: "evenly distribute gradients between equal values") |
| Which in-place writes of an expanded tensor are made, when its `reshape` is a copy, and `embedding(max_norm=)` of an expanded table | `tape.mojo` (`_write_chain`, `reshaped`, `_embedding_to`), `function_node.mojo` (`FN_SP_FILLS`) | PyTorch, by the second run below |
| The integer ids of an embedding, of `index_select`, of a reduction by index and of the gathers, scatters and tensor indexings are saved with their version; an upload into a tensor is an in-place write | `tape.mojo` (`_kept_ids`, `keep_index`), `nn_scatter.mojo`, `session_ops_extra.mojo`, `import_api.mojo`, `tensor_ops.mojo`, `gnn_rules.mojo`, `rules_step_ops.mojo`, `ops_api.mojo` (`_overwrite`) | PyTorch, by the run of the ids below |
| An optimizer's step is an in-place write of its parameters: a second backward that needs their old values is refused | `ops_api.mojo` (`_mark_step`, `_settle_steps`), `tape.mojo` (`written_by_steps`) | PyTorch, by the run of an optimizer's step below |
| A view of a parameter reads the stepped words | `ops_api.mojo` (`_settle_steps`), `tape.mojo` (`refresh_views`) | PyTorch's meaning of a view (the run of an expanded tensor's writes below: a view reads its base's words) and of a step (an in-place write, the run of an optimizer's step below); the two together were not run |
| Every tensor given to a checkpointed segment is saved with its version, whether it takes a gradient or not | `ops_api.mojo` (`_ckpt_admit`), `tape.mojo` (`keep_operand`) | PyTorch, by the run of an optimizer's step below (its last two lines), both forms of `torch.utils.checkpoint` |
| Which optimizers step a table whose gradient is sparse, eagerly and in a captured program | `optim.mojo` (`optimizer_refuse_sparse`), `program.mojo` (`program_sparse_tables`) | `torch/optim` of the installed package (BSD-3-Clause), read for behaviour, and the run of the ids below (SGD's `weight_decay`) |
| `hidden_act` 'gelu_10', 'laplace' and 'relu2' of the mixture-of-experts block, and 'prelu' | `../sequence/moe_act.mojo`, `../sequence/moe_act_words.mojo`, `kernels/moe.mojo` | The formulas and constants of `transformers/activations.py`, 5.17.0 (Apache-2.0), read for behaviour; 'laplace' is arXiv 2209.10655, 'relu2' arXiv 2109.08668, 'gelu_10' arXiv 2004.09602; the slopes are their derivatives |

## The run of `torch.cdist`

PyTorch 2.11.0, the package installed in the repository's `test` environment, run by the orchestrator on 2026-12-29. The
package's Python files, `derivatives.yaml` and headers name the backward (`_cdist_backward`) and state neither value.

`a = [[1, 2], [2, 3]]`, `b = [[1, 2], [3, 4]]`, `torch.cdist(a, b, p).sum().backward()`, `a.grad`:

| `p` | `a.grad` |
| --- | --- |
| 0.5 | `[[-2, -2], [0, 0]]` |
| 1 | `[[-1, -1], [0, 0]]` |
| 1.5 | `[[-0.7937, -0.7937], [0, 0]]` |
| 2 | `[[-0.7071, -0.7071], [0, 0]]` |
| 3 | `[[-0.63, -0.63], [0, 0]]` |
| inf | `[[-1, -1], [0, 0]]` |

Row 0 is equal to the first row of `b` and differs from the second by (-2, -2): each value is the second pair's gradient
alone, so the equal pair adds 0. At `p` = inf both coordinates of that pair reach the greatest difference, 2, and each has
the whole gradient, -1. Row 1 lies halfway between the two rows of `b`, and its two gradients cancel.

## The run of a write of the integer ids, and of SGD over a sparse gradient

PyTorch 2.11.0, the same installed package, run by the orchestrator on 2026-12-28. In each of the first five lines the
operation is recorded, its index `i` is written in place, and the backward from the sum of the result is asked for:

| Operation, then the write | Answer of the backward |
| --- | --- |
| `F.embedding(i, w)`, `i` 1-D; `i.copy_(...)` | refused: "RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation" |
| `w.index_select(0, i)`; `i.copy_(...)` | refused in the same words |
| `F.embedding(i.t(), w)`, a view of the ids; `i.copy_(...)` | refused in the same words |
| `zeros(2, 1).index_add(0, i, x)`; `i.copy_(...)` | refused in the same words |
| `zeros(2, 1).scatter_add(0, i, x)`; `i.zero_()` | refused in the same words |
| `SGD([w], lr=.5, weight_decay=.1).step()` after `embedding(..., sparse=True)` | refused: "RuntimeError: add(sparse, dense) is not supported. Use add(dense, sparse) instead." |

The rule taken from it: an operation whose gradient needs its index saves the index, whatever its own kernels read. It is
applied to `gather`, `scatter`, `scatter_reduce`, `scatter_nd`, tensor indexing and the edge gather of the graph layers,
which were not run. SGD's `momentum`, `dampening` and `nesterov` over a sparse gradient are taken as served from
`torch/optim/sgd.py` (`_single_tensor_sgd`: a sparse buffer is cloned, scaled and added to; only `weight_decay` adds the
dense parameter to the sparse gradient), read for behaviour.

## The run of an optimizer's step, and of a checkpointed segment's operands

PyTorch 2.11.0, the same installed package, run by the orchestrator on 2026-12-28. `w = Parameter([[2.], [3.]])` and `SGD([w],
lr=.25)` in the first three lines, each made anew; every first backward is `backward(retain_graph=True)`:

| Statements | Answer of the last backward |
| --- | --- |
| `l = (w * w).sum()`; backward; step; `l.backward()` | refused: "RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation" |
| `t = w.t(); l = (t * t).sum()`; backward; step; `l.backward()` | refused in the same words |
| `l = (w + [[10.], [20.]]).sum()`; backward; step; `zero_grad()`; `l.backward()` | made; `w.grad = [[1.0], [1.0]]` |
| `u = [[2.], [3.]]`, `v = [[5.], [7.]]`, `a = (u * u).sum()`, `b = (v * v).sum()`, SGD over `u` alone; `a` backward; step; `b.backward()` | made; `v.grad = [[10.0], [14.0]]` |
| `l = checkpoint(lambda a, j: a * embedding(j, w), x, i, use_reentrant=True).sum(); i.fill_(1); l.backward()` | refused in the same words |
| the same with `use_reentrant=False` | refused in the same words |

The rule taken from it: a step is an in-place write of the parameters it is given and of nothing else, an addition saves
no operand, and a checkpointed segment saves each tensor it is given.

## The run of an expanded tensor's writes, reshape and rescaling

PyTorch 2.11.0, the same installed package, run by the orchestrator on 2026-12-30. `b = tensor([[1., 2., 3.]])`,
`e = b.expand(2, 3)`, made anew for each line:

| Statement | Answer |
| --- | --- |
| `r = e.reshape(6); r[0] = 9` | made; `r = [9, 2, 3, 1, 2, 3]`, `b` unchanged: `r` is a copy |
| `e.add_(1.)`, `e.copy_(zeros(2, 3))`, `e[:, 0] = 7.` | refused: "unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation." |
| `e[0, 0] = 5.` | made; `e = [[5, 2, 3], [5, 2, 3]]` |
| `e.fill_(2.)` | made; `[[2, 2, 2], [2, 2, 2]]` |
| `embedding([0, 2], w, max_norm=1)`, `w` the row `[[3, 4]]` expanded to (3, 2) | made; `[[0.6, 0.8], [0.6, 0.8]]`, and the row becomes `[[0.6, 0.8]]` |
| the same, `w` a (3, 1) column expanded to (3, 2) | refused in the same words |
| `e[0] = tensor([7., 8., 9.])` | made; `b = [[7, 8, 9]]`, both rows of `e` equal to it |
| then `e[:, 0].fill_(5.)` | made; `b = [[5, 8, 9]]`, both rows of `e` equal to it |
| `t = arange(6.).reshape(2, 3).t(); r = t.reshape(6); r[0] = 99.` | made; `r = [99, 3, 1, 4, 2, 5]`, `t = [[0, 3], [1, 4], [2, 5]]` unchanged: `r` is a copy |

The rule taken from it: a write is refused when two elements of the written region are one memory location, except a fill,
which gives every element one value. A `reshape` or a `flatten`, of any tensor, is a view when some strides over the
operand's words give its result, and otherwise a copy.
