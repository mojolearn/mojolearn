# Multi-objective optimization (`mojolearn.moo`, `src/moo/`)

Evolutionary searches of several objectives, and what sorts, selects, measures and scalarizes a set of points. The names are pymoo's
(the searches, the indicators) and BoTorch's (`is_non_dominated`, the partitioning). The hypervolume acquisition functions are
`mojolearn.bayesopt`'s (`src/bayesopt/volume_cells.mojo`) and take the boxes from here.

## Files

| File | What it holds |
|---|---|
| `words.mojo` | the launches, the words of a member's scores and of a run's settings, the streams of the draws |
| `sort_cells.mojo` | fronts, crowding and its pull, selection, the sums |
| `volume_cells.mojo` | the hypervolume by its faces, and their pulls |
| `indicator_cells.mojo` | distances to a front, the spread, their pulls |
| `scalar_body.mojo` | the scalarizations and their pulls: `scalarize`, its vjp and MOEA/D's replacement |
| `box_body.mojo` | the region a front does not dominate, as boxes (a leaf; `bayesopt` compiles it too) |
| `evolve_cells.mojo` | the first members, the evaluation, the contest, the crossover, the mutation |
| `direction_cells.mojo` | reference directions, NSGA-III's selection, MOEA/D's replacement |
| `cells.mojo` | one unit of a launch, on a host task and on a device thread |
| `run.mojo`, `evolve.mojo` | the drivers |
| `moo_fn_entry.mojo`, `function_rows_moo.mojo` | the request and the C table |
| `rules_moo.mojo` | the gradients inside a recorded program, rules 22900 to 22903 |

## The fronts

A round gives the next number to every member without one that no other such member dominates; each unit reads the ranks of the round before.
Rounds go in batches of 4, 8, 16 and so on, and two numbers come home after each: how many have no rank and how many ranks there are. A
chain of n fronts is `log2 n` of those and `n` rounds of `n^2` comparisons at the worst; most members stop at one word.

## The hypervolume

With the points ordered by objective `k` the region at a height of `k` is the union of the boxes of the points before, so

    HV = sum_i (r_k - p_ik) face_ik,    d HV / d p_ik = -face_ik,    d HV / d r_k = sum_i face_ik,

`face_ik` the (M - 1)-dimensional volume that point `i` has beyond those before it in `k`. In two objectives it is a length, in three an area
found by one walk over the points ascending in another objective, and from four on the recursion of WFG (While, Bradstreet and Barone,
2012): the point's box less the volume of the points before it limited to that box. Each face is a unit, so the value is one launch
over `n` and the gradient one over `n M`.

## Selection

Members have a rank and a worth, and each finds its own place: NSGA-II's worth is the crowding distance. NSGA-III's published step fills
places one at a time, always from the direction that holds the fewest. A direction that holds `r` members takes its first new one at turn
`r`, its next at `r + 1`; taking members in the order of turns is the same choice, so a member's worth is minus its turn and a draw orders
the ones of a turn. MOEA/D moves every direction at once: each takes the best of its own member and the new ones made in a
neighbourhood it is in, where the paper takes directions one after another.

## Hazards

- The crowding distance is the mean over the objectives, as pymoo has it; the paper has the sum. The order is the same.
- A member's constraints count by their sum above 0. One that is not a number counts as infinite.
- The boxes are `(n + 1)^(M - 1)`, known before any outcome is read. For three objectives a partition made for a front has fewer.
- A face from four objectives on holds `M - 3` lists of `n` rows in words of its own; the driver runs as many faces at a time as the memory
  allows.
- Arrays are float64 words everywhere; float32 tensors of a session are widened where they lie (`core/lent_wide.mojo`).
