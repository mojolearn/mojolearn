# Multi-objective optimization

`mojolearn.moo` is for problems with more than one objective: accuracy and latency, yield and cost. There is seldom one best
point. What is sought is the Pareto front, the points of which no other is at least as good in every objective and better in one.
Every objective is made small; for one to be made large, answer its negative.

## Searching for the front

Write the objectives as a program of one point, save it and give it to `minimize` with the bounds of the variables:

```python
import numpy as np
from mojolearn import moo, ops, optimize

with ops.Session(record=False) as s:
    x = s.full([1], 0.0)
    near_two = s.square(s.sub(x, s.tensor(np.array([2.0], np.float32))))
    s.capture(inputs=[x], outputs=[s.cat([s.square(x), near_two], dim=0)]).save("two.program")

result = moo.minimize(optimize.UserObjective("two.program"), [-4.0], [4.0], pop_size=40, n_gen=50, seed=0)
front = np.asarray(result.F)[np.asarray(result.rank) == 0]
```

| `algorithm` | When |
|---|---|
| `'nsga2'` | two or three objectives; needs nothing else |
| `'nsga3'` | three or more; give it `ref_dirs` |
| `'moead'` | one member for each of `ref_dirs`, each with an objective of its own (`decomposition`) |
| `'spea2'` | a small population (`pop_size` at most 4096) that should cover the front evenly |
| `'rnsga2'` | the part of the front near objectives you would like: give it `ref_points`; `epsilon` says how wide a part |

```python
ref_dirs = moo.get_reference_directions("das-dennis", 3, 12)   # 91 directions for 3 objectives
```

CONSTRAINTS are the program's last numbers, met at 0 or below: answer them after the objectives and say how many there are with
`n_ieq_constr`. A member that breaks them by less is always preferred, and `result.CV` says by how much each one does.

The same seed gives the same population on every device. `prob_crossover`, `eta_crossover`, `prob_mutation` and `eta_mutation` set how new
members are made, and `sampling` gives the first ones.

## Measuring a front

| Function | What it says |
|---|---|
| `hypervolume(F, ref_point)` | the volume the points dominate up to a reference point: larger is better |
| `igd(F, pf)`, `igd_plus(F, pf)` | how far a known front is from the points: smaller is better |
| `gd(F, pf)`, `gd_plus(F, pf)` | how far the points are from a known front |
| `spread(F)` | how evenly a front of two objectives is spaced |

```python
moo.hypervolume([[1, 3], [2, 2], [3, 1]], [4, 4])   # 6
```

The hypervolume is exact. From four objectives on its time grows by a factor of up to half the number of points with every objective more, and
a set that would take too long, such as 100 points in 7 objectives, is refused: give the points that no other dominates.

`non_dominated_sort` sorts points into fronts, `is_non_dominated` marks the first of them, and `crowding_distance` says how much room
each point has.

## One objective out of several

`scalarize` makes one number of the objectives, by `'weighted_sum'`, `'tchebycheff'`, `'pbi'`, `'asf'` or `'epsilon_constraint'`. Inside a
program it follows the objectives, and `optimize.minimize` then finds one point of the front with gradients:

```python
with ops.Session(record=False) as s:
    x = s.full([1], 0.0)
    near_two = s.square(s.sub(x, s.tensor(np.array([2.0], np.float32))))
    both = s.cat([s.square(x), near_two], dim=0)
    one = s.moo.scalarize(both, [0.25, 0.75])
    s.capture(inputs=[x], outputs=[s.sum(one)]).save("one.program")

optimize.minimize(optimize.UserObjective("one.program"), [0.0]).x   # 1.5
```

`hypervolume`, the indicators and `crowding_distance` carry gradients inside a recording session as well, so a set of points can be moved
to cover a front.

## When an evaluation is costly

`mojolearn.bayesopt` chooses each next point from a model of the outcomes, by the hypervolume it is expected to add:
see [Bayesian optimization](bayesopt.md).
