# Bandits (`mojolearn.bandits`, `src/bandits/`)

Policies that choose among arms and learn from the rewards, with and without contexts; the value of a policy from logged
rounds; regret. A policy is one float64 array, its record, and the ask / tell words are those of `bayesopt.BayesOptimizer`.

## Files

| File | What it holds |
|---|---|
| `words.mojo` | the record and where its parts stand, the frame of a column's words, the launches |
| `arm_cells.mojo` | the policies without contexts: bounds, draws, probabilities, the choice, what rounds teach, one function a launch |
| `linear_cells.mojo` | the regressions: sums, factors, the shared part's elimination, Newton's step, scores and their gradients |
| `value_cells.mojo` | off-policy estimators, regret, their gradients |
| `cells.mojo` | one unit of a launch, and the two columns it runs on (`optimize/word_column.mojo`) |
| `decide.mojo`, `learn.mojo`, `value.mojo` | the drivers: choices and probabilities; `observe`; values and regret |
| `check.mojo` | the counts of arms, rewards and probabilities that are out of range |
| `record.mojo`, `admit.mojo`, `bandits_fn_entry.mojo` | the record's settings, the request, the C table |
| `rules_bandits.mojo` | the gradients inside a recorded program, rules 22980 to 22987 |

## The draws

They are `randstreams/stream.mojo`'s, stream 0 of the policy's seed. Round t of a policy that draws an arm takes the uniforms 2 t
(does it explore) and 2 t + 1 (which arm); a Thompson sampler without contexts takes draw t K + a for arm a; a linear one the normals
t (s + K) and on, the s shared ones first. A choice is so a function of the record, the seed and the round's number.

## The regressions

The hybrid model of Li, Chu, Langford and Schapire (2010), of which the disjoint one is the case without features of the arms. The
record keeps each arm's sum of products G over (x, z) and the sums h; what a choice needs is made of them once a batch:

    A_a = G_xx = L L',   V_a = L^-1,   C_a = V_a G_xz,
    A0 = lambda I + sum_a (G_zz - C_a' C_a),   b0 = sum_a (h_z - C_a' V_a h_x),   beta = A0^-1 b0,   theta_a = V_a' (V_a h_x - C_a beta).

The paper updates A0 and b0 round by round; these are where its updates end. With `w = V_a x`, `v = z - C_a' w` and `q = V0 v` the
variance of a mean is `|w|^2 + |q|^2`, and a Thompson draw moves the means by `alpha (q' e0 + |w| e_a)`, the joint law of all arms'
means in s + K normals.

The logistic policies keep a normal law of each arm's coefficients and move it by a batch's likelihood: Newton's steps, shortened by
`log(1 + c) / c` with c the step's length times the longest context, which every step lowers the objective with, then the curvature at the
end (Laplace's approximation).

## What the host reads

The record's 24 settings, by which the work is laid out (counted where the record lies on a GPU), and how many arms, rewards and
probabilities are out of range. `estimate_policy_value`, `cumulative_regret` and `choose_arms` take no record and bring no array home.

## Order of the sums

Sums over rounds are in runs of 256 whose sums are added in order; an arm's sums of products go over its own rounds in their order, one
thread an entry.
