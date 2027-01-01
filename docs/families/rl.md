# Reinforcement learning (`mojolearn.rl`, `src/rl/`)

Dynamic programming on a given decision process; tabular agents; environments that are saved programs; deep agents over them; returns,
advantages, targets and losses as functions. An environment and an agent are each one float64 array, a record.

## Files

| File | What it holds |
|---|---|
| `words.mojo` | the records, the frame of a column's words, the streams, the launches |
| `value_cells.mojo` | the scalar bodies (advantage, clipped term, soft update) and the launches of dynamic programming, returns, targets and losses |
| `mdp.mojo`, `value.mojo` | their drivers |
| `env_body.mojo` | an environment inside a launch: reset, step, what is seen, and the step's gradient |
| `env.mojo`, `env_ready.mojo` | the record of an environment, a caller's programs joined into one, the ready environments |
| `table_cells.mojo`, `table.mojo` | Q-learning, SARSA, Expected SARSA |
| `net.mojo` | dense towers as plans whose constants are the weights |
| `agent_cells.mojo`, `agent.mojo` | the agents' walks, losses, gradients and steps; the record and the drivers |
| `cells.mojo` | one unit of a launch, and the two columns it runs on (`optimize/word_column.mojo`) |
| `admit.mojo`, `rl_fn_entry.mojo` | the request, the C table |
| `rules_rl.mojo` | the gradients inside a recorded program, rules 23240 to 23249 |

## An environment

`Env` takes saved programs of single states: `dynamics(x, u[, w])`, `reward(x, u[, x'])`, `reset(w)`, `termination(x')` and
`observation(x)`, w uniform numbers. The first two and the end are joined on the host into one program of a step, which the evaluator
(`usermodel/eval.mojo`) runs in the thread of each environment. A program that calls functions of the library can not run inside a launch
and is refused. A walk of many steps is one launch: its steps are serial by nature, the environments are not.

## A network

A plan's constants lie behind its instructions. A network's plan names its weights as those constants, and the weights stand behind the
plan in the column, so the evaluator's forward and backward sweeps are the network's. They leave the adjoint of every value of a sample, and
the gradient in the weight from input i to output j is the sum over the samples of adjoint(z_j) a_i: one launch, a thread a weight. An update
is at most five launches: the samples, the weights' gradients, the norm's runs, the rate, the step.

## The draws

Every draw is at a place of a stream of the seed (`words.mojo` RS_*): an action's by the environment's step, an episode's first state by
the episode's number, a batch's by the update's number, and pass e over a rollout is the permutation of stream 1024 + e. The record counts
the steps, the episodes, the updates and the passes, so learning in two calls is learning in one. (DQN's exploration falls over a share of
each call's steps, as in Stable-Baselines3.)

## Tables and many environments

Every target is worked out from the table as it stands, and each Q(s, a) then takes its own targets one after another, in the order of the
environments. One environment alone is the published algorithm, and is walked many steps a launch.

## Dynamic programming

A sweep is one launch over all states; the largest change is read after every eighth. The gradient of the values solves the same linear
equation for a costate by the same sweeps. Of the best values it is the best policy's.

## What the host reads

An agent's 64 settings and its environment's numbers, a few hundred, by which the work is laid out (counted where the record lies on a
GPU); how many states, actions or rows of probabilities are out of range; the largest change of eight sweeps. Nothing while an agent
learns.

## Where it departs from Stable-Baselines3

The first weights are uniform in +- 1 / sqrt(a layer's inputs) with biases of 0, and a hundredth of that in the last layer of A2C's and PPO's
policy. `predict` is deterministic by default. Every number is float64. The learning rate and the clip range are constants.
