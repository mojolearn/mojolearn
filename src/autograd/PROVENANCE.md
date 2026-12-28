# Provenance of the derivative rules' reference conventions

Where a function has no derivative, the value a rule gives there is a convention. This file records the conventions taken
from a reference library, and how each was established. No source code of another library was used to write a rule, and no
Modular source (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| The gradient of a distance at two equal rows: 0, for every metric and every `p` | `function_rules_metrics.mojo` | `torch.cdist`, by the run below (for the metrics PyTorch has: `p` = 0.5, 1, 1.5, 2, 3, inf). For the others (Jensen-Shannon among them) it is Mojolearn's own extension of the same rule |
| A tie for the greatest difference (`'chebyshev'`, `'minkowski'` with `p=inf`): every tied coordinate takes the whole gradient | `pair_adjoint_ops.mojo`, `function_rules_metrics.mojo` | `torch.cdist` with `p=inf`, by the run below |
| A tie for a norm (`linalg.norm`, `linalg.cond`): shared equally | `function_rules_linalg.mojo`, `function_rules_linalg2.mojo` | The documentation of `torch.amax` in the installed package (`torch/_torch_docs.py`: "evenly distribute gradients between equal values") |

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
