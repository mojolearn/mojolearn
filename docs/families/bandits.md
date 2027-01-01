# Bandits (`mojolearn.bandits`, `src/bandits/`)

Policies that choose among arms and learn from the rewards, with and without contexts; the value of a policy from logged
rounds; regret. A policy is one float64 array, its record, and the ask / tell words are those of `bayesopt.BayesOptimizer`.

## Files

| File | What it holds |
|---|---|
| `words.mojo` | the record and where its parts stand, the frame of a column's words, the launches |
| `arm_cells.mojo` | the policies without contexts: bounds, draws, probabilities, the choice, what rounds teach, one function a launch |
| `linear_cells.mojo` | the regressions: sums, factors, the shared part's elimination, Newton's step, scores and their gradients |
| `thompson_cells.mojo` | the probability with which a Thompson sampler takes each arm: an integral over the arms' laws in pieces as narrow as the narrowest |
| `pull_cells.mojo` | the gradient of the arms' numbers in the record of a regression, and of the record a batch leaves in the batch and in the record before |
| `value_cells.mojo` | off-policy estimators, regret, their gradients |
| `cells.mojo` | one unit of a launch, and the two columns it runs on (`optimize/word_column.mojo`) |
| `decide.mojo`, `learn.mojo`, `pull.mojo`, `value.mojo` | the drivers: choices and probabilities; `observe`; the gradients of `observe` and of the scores in the record; values and regret |
| `check.mojo` | the counts of arms, rewards and probabilities that are out of range |
| `record.mojo`, `admit.mojo`, `bandits_fn_entry.mojo` | the record's settings, the request (arrays, whole numbers and answers by `optimize/word_given.mojo`, which `rl` shares), the C table |
| `rules_bandits.mojo` | the gradients inside a recorded program, rules 22980 to 22991 |
| `along.mojo`, `along_cells.mojo` | the derivative of an answer in a direction of one argument |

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

## The gradients

A record's settings and counts are constants; everything else in it that a function reads has a gradient. `arm_scores` is
differentiated in the record (of `BernoulliTS` by the quantile at each draw's level), in the contexts and
in the arms' features; `arm_probabilities` and the propensities of `suggest` in the record and in EXP4's advice, and a Thompson sampler's
probabilities in the record, in the contexts and in the arms' features, through the centre and the width of each arm's law
(`thompson_cells.mojo`; of a `LinTS` with arm features with the draws of what the arms share held); `observe` in the rewards,
the record before, the contexts, the arms' features, the advice and the propensities. So a loss on a later choice goes back through
every batch the policy was told.

For a regression the coefficients solve one symmetric system K c = h, so a gradient c' in them is l = K^-1 c' in h and
-(l c^T + c l^T) / 2 in K; the gradients in `V_a`, `C_a` and `V0` are pulled back through the two Cholesky factors
(`pull_cells.mojo` has the formulas). A logistic policy's is the gradient of the most likely coefficients, where Newton's steps end, and
not of the steps. Of a matrix of sums of products the lower triangle is read, by `observe` and so by its gradient.

THE SECOND DERIVATIVES. The gradient functions, and the functions themselves, answer with `along` their derivative in a direction of one
argument: the central difference, in float64, of two calls whose argument lies a small step to either side (`along.mojo`). A gradient's own
gradient in the record is such a derivative, since the matrix of second derivatives is symmetric (`rules_bandits.mojo` `_pulled_again`).

## What the host reads

The record's 24 settings, by which the work is laid out (counted where the record lies on a GPU), and how many arms, rewards and
probabilities are out of range. `estimate_policy_value`, `cumulative_regret` and `choose_arms` take no record and bring no array home.

## Order of the sums

Sums over rounds are in runs of 256 whose sums are added in order. What belongs to the arm taken (counts, rewards, EXP3's gains) is made
in one pass: a run's thread reads its rounds once and adds each to its arm's place of that run. The gradient policy's step is made of the
batch's counts and sums of each arm and reads no round. Every expert of EXP4 reads every round, since each counts for all of them. An
arm's sums of products go over its own rounds in their order, one thread an entry.
