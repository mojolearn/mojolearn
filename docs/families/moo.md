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
| `direction_cells.mojo` | reference directions, NSGA-III's selection, MOEA/D's turns and replacement |
| `strength_cells.mojo` | SPEA2's fitness and the leaving of an archive that is too large |
| `prefer_cells.mojo` | R-NSGA-II's preference distance and its clearing |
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

THE COST of a face is `n` steps in two and three objectives and up to `n (n / 2)^(M - 3)` from four on. A call in which
`8 n (n / 2)^(M - 3)` passes `2^32` is refused: 100 points are taken in 6 objectives and not in 7, 50 in 8 and not in 9. Dominated points and
twins leave the lists early, so a front costs far less than the bound.

## Selection

Members have a rank and a worth, and each finds its own place: NSGA-II's worth is the crowding distance. NSGA-III's published step fills
places one at a time, always from the direction that holds the fewest. A direction that holds `r` members takes its first new one at turn
`r`, its next at `r + 1`; taking members in the order of turns is the same choice, so a member's worth is minus its turn and a draw orders
the ones of a turn.

MOEA/D runs the paper's loop over the directions. Two directions whose neighbourhoods share no direction neither read nor write a member of
the other's, so before the first generation each direction gets a turn, the least that none that shares a neighbour with it and was drawn
before it has, and the directions of a turn move together: new members, evaluation, the ideal point, replacement. The ideal point direction `i`
of a turn is judged from holds the new members of the directions before it and its own. That is the loop one direction at a time, in the
order of the turns, but for one thing: parents from outside the neighbourhood (`prob_neighbor_mating` below 1, which is not in the paper of 2007)
are read as the turn before left them. With `T` neighbours a generation has at least `T` turns or so, each of five launches; with as many
neighbours as directions every turn is one direction.

SPEA2 keeps its raw fitness, a whole number, as the rank and minus its density as the worth. Of an archive that is too large one member
leaves at a time, a launch each: every leaving changes the distances the next is decided by. R-NSGA-II ranks the members of a front by
their distance to each reference point and keeps the best rank; its clearing, a chain in an order of chance, is found in rounds, each member
deciding once those near it and drawn before it have. `normalization` says what both measure a distance in: the range of the first front
(R-NSGA-II's default), nothing (SPEA2's, as published) or the range of every member there has been. R-NSGA-II's `weights` count in the
distance to a reference point and not in the clearing; with `extreme_points_as_reference_points` the members of the first front nearest to
the axes are found each generation and stand behind the caller's points.

## Hazards

- The crowding distance is the mean over the objectives, as pymoo has it; the paper has the sum. The order is the same.
- A member's constraints count by their sum above 0. One that is not a number counts as infinite.
- The boxes are `(n + 1)^(M - 1)`, known before any outcome is read. For three objectives a partition made for a front has fewer.
- A face from four objectives on holds `M - 3` lists of `n` rows in words of its own; the driver runs as many faces at a time as the memory
  allows.
- SPEA2 holds `8 pop_size^2` words of distances and their order, and sorts them with `8 pop_size^3` comparisons a generation.
- A program that calls functions of the library is replayed once a generation, mapped over the members (`Program.vmap`); where the session does
  not map it, once a member. The mapped program's inputs stand one behind another, each with the members along it.
- `'asf'` divides by the weights: one below 1e-6 counts as 1e-6, as the directions along the axes have zeros.
- Arrays are float64 words everywhere; float32 tensors of a session are widened where they lie (`core/lent_wide.mojo`).
