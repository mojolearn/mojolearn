# Reinforcement learning (`mojolearn.rl`, `src/rl/`)

Dynamic programming on a given decision process; tabular agents; environments that are saved programs; deep agents over them; returns,
advantages, targets and losses as functions. An environment and an agent are each one float64 array, a record.

## Files

| File | What it holds |
|---|---|
| `words.mojo` | the records, the frame of a column's words, the streams, the launches |
| `value_cells.mojo` | the scalar bodies (advantage, clipped term, soft update) and the launches of dynamic programming, returns, targets and losses |
| `mdp.mojo`, `value.mojo` | their drivers |
| `env_body.mojo` | the draws, the evaluator's one site, and an environment inside a launch: reset, step, what is seen, and the step's gradient |
| `env.mojo`, `env_ready.mojo` | the record of an environment, a caller's programs joined into one or kept as files, the ready environments |
| `asked.mojo`, `asked_cells.mojo` | an environment whose programs call functions of the library: replayed for all environments together |
| `table_cells.mojo`, `table.mojo` | Q-learning, SARSA, Expected SARSA, n-step targets, Dyna-Q's model and planning |
| `net.mojo` | dense towers as plans whose constants are the weights |
| `policy_cells.mojo` | what a network's answer means: an action, its probability, a value |
| `walk_cells.mojo` | the walks: learning, judging, and back through the steps |
| `agent_cells.mojo` | the samples' losses, prioritized replay, the gradients and the optimizers' steps |
| `schedule.mojo` | a learning rate or a clip range that follows a schedule object |
| `agent.mojo`, `agent_ask.mojo` | the agents' record and learning; what else an agent is asked |
| `cells.mojo` | one unit of a launch, and the two columns it runs on (`optimize/word_column.mojo`) |
| `admit.mojo`, `rl_fn_entry.mojo` | the request, the C table; ids in and answers out are `optimize/word_given.mojo`'s, which `bandits` uses too |
| `update_back_cells.mojo`, `update_back.mojo` | the gradient of observe for A2C and PPO, back through the updates a rollout paid for |
| `rules_rl.mojo` | the gradients inside a recorded program, rules 23302 to 23316 |

## An environment

`Env` takes saved programs of single states: `dynamics(x, u[, w])`, `reward(x, u[, x'])`, `reset(w)`, `termination(x')` and
`observation(x)`, w uniform numbers. The first two and the end are joined on the host into one program of a step, which the evaluator
(`usermodel/eval.mojo`) runs in the thread of each environment. A walk of many steps is one launch: its steps are serial by nature, the
environments are not.

Where one of the programs calls a function of the library, no launch can hold it. The record then keeps the programs' files, and each step
of all environments together is one mapped replay a program (`optimize/asked_programs.mojo`, as `moo`'s problems), with the agent's own launches
between. What the library's functions answer stays on the device where they serve it.

## A network

A plan's constants lie behind its instructions. A network's plan names its weights as those constants, and the weights stand behind the
plan in the column, so the evaluator's forward and backward sweeps are the network's. They leave the adjoint of every value of a sample, and
the gradient in the weight from input i to output j is the sum over the samples of adjoint(z_j) a_i: one launch, a thread a weight. An update
without a bound on the norm is two launches, the samples and the step; with one it is five: the samples, the weights' gradients, the squares' runs, the
factor, the step. An actor's update can not share the critics' launch: the published order gives it the critics as they stand after theirs.

## The draws

A stream of the seed is one thing of one environment, update, pass or episode: stream 16 i + k for number i and kind k (`words.mojo` RS_*), and
inside it the places are counted from 0 by that environment's own steps or episodes. So no draw moves with the number of environments beside it, the
batch, the device's memory or the threads, and environments 0 and 1 of two are those of three. The record counts the steps, the
episodes, the updates and the passes, so learning in two calls is learning in one. (DQN's exploration falls over a share of each call's
steps, as in Stable-Baselines3.)

## Tables and many environments

Every target is worked out from the table as it stands, and each Q(s, a) then takes its own targets one after another, in the order of the
environments. One environment alone is the published algorithm, and is walked many steps a launch. With `n_steps` an environment keeps its last pairs
and rewards, and where an episode ends the targets that are left are closed together. With `planning_steps` the agent keeps the last reward and
next state of every pair it has seen, and each environment draws that many of them after a step.

## Prioritized replay

The leaves are (|error| + eps) ** alpha, and the sums over them are made anew before every update, level by level of 256, each a fold in
the order of the transitions, so a draw is the same on every device. A draw is a uniform number times the whole sum, and walks down the levels to
the transition it falls on. A transition counts (the least leaf / its own) ** beta in the loss.

## Dynamic programming

A sweep is one launch over all states; the largest change is read after every eighth. The gradient of the values solves the same linear
equation for a costate by the same sweeps. Of the best values it is the best policy's.

## What the host reads

An agent's 80 settings and its environment's numbers, a few hundred, by which the work is laid out (counted where the record lies on a
GPU); how many states, actions or rows of probabilities are out of range; the largest change of eight sweeps. Nothing while an agent
learns, unless its environment's programs call a function of the library that the host serves.

## Gradients

A function's `_vjp` is its own; `rules_rl.mojo` lists them. `learn`, `train` and `learn_table` have none: what they learn by is drawn as they go, and a
sampled discrete action has no pathwise derivative. APG is the learner that follows the gradient through an environment.

## Where it departs from Stable-Baselines3

The first weights are uniform in +- 1 / sqrt(a layer's inputs) with biases of 0, and a hundredth of that in the last layer of A2C's and PPO's
policy. `predict` is deterministic by default. Every number is float64. A schedule is an object of `mojolearn.optim.lr_scheduler`, which moves with the
updates, in place of a function of the progress. The prioritized replay's names are Stable Baselines 2's DQN's.
