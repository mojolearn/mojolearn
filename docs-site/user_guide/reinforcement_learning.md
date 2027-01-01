# Reinforcement learning

`mojolearn.rl` trains agents that act in an environment and learn from its rewards. The same seed gives the same trajectories and the same
learned weights on every run, on Apple, NVIDIA and AMD GPUs and on the CPU, so a result can be reproduced and a change can be judged.

## An agent in a ready environment

```python
from mojolearn.rl import PPO, make

agent = PPO(make("CartPole-v1"), n_envs=16, n_steps=256)
agent.learn(100_000)
print(agent.evaluate(n_eval_episodes=20).mean_reward)
actions = agent.predict(observations)
```

The names and the parameters are those of Stable-Baselines3. `n_envs` environments step together in one launch.

| Agent | Actions | How it learns |
|---|---|---|
| `DQN` | numbered | from a replay of transitions; `double_q`, `dueling`, `n_steps` and `prioritized_replay` are parameters |
| `A2C`, `PPO` | numbered, or numbers | from its own rollouts; `A2C(env, baseline=False)` is REINFORCE |
| `DDPG`, `TD3`, `SAC` | numbers between bounds | from a replay of transitions, with critics |
| `APG` | numbers | by the exact gradient, back through the environment |

An agent is one array: save `agent.state` and go on from it later. Learning in two calls gives the weights of learning in one, except that
DQN's exploration falls over a share of each call's steps.

`learning_rate`, and PPO's `clip_range` and `clip_range_vf`, take a number or a schedule of `mojolearn.optim.lr_scheduler`, which moves with every update:

```python
from mojolearn.optim import SGD
from mojolearn.optim.lr_scheduler import ExponentialLR

rate = ExponentialLR(SGD(lr=3e-4), gamma=0.999)
agent = PPO(make("CartPole-v1"), learning_rate=rate)
```

## An environment of your own

An environment is a few saved programs over a single state, written with a `mojolearn.ops` Session. Here the state is a number that the action
moves, and both cost their square:

```python
from mojolearn.ops import Session
from mojolearn.optimize import UserObjective
from mojolearn.rl import APG, Env

s = Session(record=False)
x, u, after, w = (s.full([1], 0.0) for _ in range(4))

def saved(inputs, output, path):
    s.capture(inputs=inputs, outputs=[output]).save(path)
    return UserObjective(path)

plant = saved([x, u], s.add(x, u), "plant.prog")
cost = s.add(s.mul(u, u), s.mul(after, after))
price = saved([x, u, after], s.sub(s.mul(x, s.tensor([0.0])), cost), "price.prog")
begin = saved([w], s.sub(s.mul(w, s.tensor([2.0])), s.tensor([1.0])), "begin.prog")   # uniform in [-1, 1)

env = Env(plant, price, begin, max_episode_steps=50)
agent = APG(env, horizon=8, net_arch=[])      # a linear policy
agent.learn(20_000)
```

`termination` is a program that answers a number above 0 where an episode ends, and `observation` one of what the agent sees. A `dynamics` that
takes a third input is given uniform numbers, for an environment that leaves something to chance. `env.reset` and `env.step` step it by hand.

A program may call functions of the library, such as a solver or a fitted estimator's `predict`. It is then replayed for all environments
together at every step, which takes longer than a program of plain operations, and its file must stay where it was saved.

`APG` differentiates these programs. In a recording Session `step_env` carries gradients too, so any policy of yours can be trained through
the dynamics.

## An environment outside the library

A robot, a simulator or a game is served by asking and telling:

```python
agent = SAC(sizes)                            # an Env that only says the sizes and the bounds
actions = agent.predict(observations, deterministic=False, first_draw=steps_so_far)
agent.observe(observations, actions, rewards, next_observations, terminated)
agent.train(gradient_steps=1)
```

`A2C` and `PPO` are told a whole rollout at a time.

## Tables

Where the states can be numbered, `QLearning`, `SARSA` and `ExpectedSARSA` learn a table:

```python
from mojolearn.rl import QLearning, value_iteration

agent = QLearning(n_states=16, n_actions=4)
agent.learn(transitions, rewards, 10_000, terminal_states)
print(agent.values().policy)
```

`n_steps` makes a target of that many rewards, and `QLearning(..., planning_steps=10)` is Dyna-Q: after every step it also learns from ten pairs it
remembers.

`transitions` holds the probability of each next state, `(n_states, n_actions, n_states)`. Where it is known, `value_iteration(transitions,
rewards)` and `policy_iteration` find the best policy without acting at all.

## The pieces

`gae`, `discounted_returns`, `td_target`, `ppo_loss` and `polyak_update` are functions of their own. In a recording Session they carry
gradients, for an agent whose network is your own. `mojolearn.bandits` has the choices and the values of problems whose actions move no state.
