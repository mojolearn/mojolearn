# Bandits

`mojolearn.bandits` is for decisions that are made again and again: which of a few options to take, when only the option taken
shows what it earns. A policy answers an arm for each round and is told the rewards.

## A policy step by step

```python
from mojolearn.bandits import UCB

policy = UCB(n_arms=3)
for _ in range(100):
    arms, propensities = policy.suggest(1)
    policy.observe(arms, [pull(arm) for arm in arms])     # pull is yours
print(policy.best().arm)
```

`suggest(64)` answers the arms of 64 rounds at once. Rounds whose rewards are not in yet are told of with `pending`. The choice
depends on what was observed, the seed and the number of the round, so a policy takes the same arms on every device.

| Policy | How it explores |
|---|---|
| `EpsilonGreedy` | a share of the rounds at random, which `decay` lets fall |
| `UCB` | the arm with the largest upper bound: `bound='ucb1'`, `'tuned'` or `'kl'` |
| `BernoulliTS`, `GaussianTS` | Thompson sampling of rewards from 0 to 1, or with normal noise |
| `SoftmaxExplorer` | an arm by e^(mean / tau) |
| `EXP3`, `EXP4` | for rewards an adversary may choose; `EXP4` weighs experts' advice |
| `GradientBandit` | a softmax over preferences |

## With contexts

```python
from mojolearn.bandits import LinUCB

policy = LinUCB(n_arms=5, n_features=8, alpha=1.0)
arms, propensities = policy.suggest(X)          # a row of X a round
policy.observe(arms, rewards, X)
```

`LinTS` and `LinGreedy` are over the same regressions, `LogisticUCB` and `LogisticTS` over logistic ones, for clicks and other
rewards from 0 to 1. With `n_arm_features` the arms bring features of their own, whose coefficients they share; with
`n_features=0` those are all there is, which suits arms that come and go.

Any other model is a policy by its predictions, one column an arm:

```python
from mojolearn.bandits import choose_arms

arms, propensities = choose_arms(model.predict(X), epsilon=0.1, first_round=rounds_so_far)
```

For a neural network, give its last layer's outputs to `LinUCB` or `LinTS` as contexts.

## What another policy would have earned

Rounds that were logged with the probability of each choice value a policy that was never run:

```python
from mojolearn.bandits import estimate_policy_value

value, error = estimate_policy_value(reward, action, action_dist, pscore, predictions, estimator="dr")
```

`action_dist` is the new policy's probability of each action in each round. `'ips'` weighs the logged rewards, `'snips'`
normalizes the weights, `'dm'` believes the model's predictions, and `'dr'` joins the two: it is right where either is.
In a recording `mojolearn.ops` Session the value has a gradient in `action_dist`, so a network is trained as a policy by it.

In such a Session a policy can also be trained through what it learns: `observe` carries gradients in the rewards, the contexts and the
record before, and `arm_scores` in the record, so a network that makes the contexts is trained by the choices they lead to.

`cumulative_regret(mean_rewards, arms)` adds up what the choices cost against the best arm, where the true means are known.
