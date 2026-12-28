# Provenance of the derivative rules' reference conventions

Where a function has no derivative, the value a rule gives there is a convention. This file records the conventions taken
from a reference library, and how each was established. No source code of another library was used to write a rule, and no
Modular source (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| The gradient of a distance at two equal rows: 0, for every metric and every `p` | `function_rules_metrics.mojo` | `torch.cdist`, by the run below (for the metrics PyTorch has: `p` = 0.5, 1, 1.5, 2, 3, inf). For the others (Jensen-Shannon among them) it is Mojolearn's own extension of the same rule |
| A tie for the greatest difference (`'chebyshev'`, `'minkowski'` with `p=inf`): every tied coordinate takes the whole gradient | `pair_adjoint_ops.mojo`, `function_rules_metrics.mojo` | `torch.cdist` with `p=inf`, by the run below |
| A tie for a norm (`linalg.norm`, `linalg.cond`): shared equally | `function_rules_linalg.mojo`, `function_rules_linalg2.mojo` | The documentation of `torch.amax` in the installed package (`torch/_torch_docs.py`: "evenly distribute gradients between equal values") |
| Which in-place writes of an expanded tensor are made, when its `reshape` is a copy, and `embedding(max_norm=)` of an expanded table | `tape.mojo` (`_write_chain`, `reshaped`, `_embedding_to`), `function_node.mojo` (`FN_SP_FILLS`) | PyTorch, by the second run below |
| The integer ids of an embedding, of `index_select` and of a reduction by index are saved with their version; an upload into a tensor is an in-place write | `tape.mojo` (`_kept_ids`), `nn_scatter.mojo`, `gnn_rules.mojo`, `rules_step_ops.mojo`, `ops_api.mojo` (`_overwrite`) | PyTorch's meaning of a saved tensor (BSD-3-Clause), read for behaviour |
| Which optimizers step a table whose gradient is sparse, in a captured program | `optim.mojo` (`optimizer_refuse_sparse`), `program.mojo` (`program_sparse_tables`) | `torch/optim` of the installed package (BSD-3-Clause), read for behaviour |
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
