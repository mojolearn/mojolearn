# Training on several GPUs

Mojolearn trains a composed model on several GPUs of one machine, or across machines, with data parallelism. In
`identical` mode the result does not depend on how many GPUs did the work.

## The device-count rule

A fit splits every batch into `logical_shards` pieces and adds their gradients in a fixed order. The bits depend on
`logical_shards`, never on the number of devices: any count from 1 to `logical_shards` gives the same parameters, and
a CPU-only install replays the same fit with `devices=[0]`.

## Estimators on several GPUs

Many estimators take `devices`, a list of GPU indices, as a constructor parameter. Their `fit` and their methods
then spread the work over those GPUs, and the answers are the answers of one GPU:

```python
import mojolearn

model = mojolearn.RandomForestClassifier(n_estimators=200, devices=[0, 1])
model.fit(X, y)                 # the trees are split between the two GPUs
labels = model.predict(X_test)

svc = mojolearn.SVC(kernel="rbf", devices=[0, 1, 2, 3]).fit(X, y)
```

- `devices=None`, the default, runs on one GPU. `devices=[0]` is the same call as `devices=None`; another single
  device is refused.
- A CPU-only install does not read `devices`: the ordinary fit runs.
- `set_params(devices=[0, 1])` on a fitted model applies at once: its next `predict`, `transform` or `score` runs
  on the new devices, and the fit is kept.
- `sample_weight` is honoured as on one GPU.
- An estimator inside a `Pipeline`, a search or another meta-estimator keeps its `devices`: the meta-estimator's own
  `fit` and methods run with those devices. Nested estimators that name different device lists are refused, as is a
  scaler or `RBFSampler` with `devices` inside a meta-estimator (their split is of their own `fit` and `transform`):
  fit those on their own.
- Where a call cannot be spread (a forest fit with several targets, an `ARIMA` fit or forecast with regressors, a
  sparse or strided `X` for a row-split method), it is refused with a message that names `devices=None`; it never
  runs on one GPU without saying so.
- Some estimators also take a shard width beside `devices`: `trees_per_shard` (the forests), `columns_per_shard` (the
  scalers), `rows_per_shard` (`RBFSampler`) and `series_per_shard` (`ARIMA`, `ExponentialSmoothing`).

`bootstrap`, `permutation_test` and `monte_carlo_integrate` take `devices=` to spread their replicates, and
`cross_val_score(estimator, X, y, devices=[0, 1])` fits one fold per GPU. Set `devices` either on `cross_val_score` or
on the estimator, not on both.

## Sequential models

Pass `devices` and `logical_shards` to `fit`:

```python
import mojolearn

model = mojolearn.Sequential().linear(256).relu().linear(10)
model = model.configure(mojolearn.nn.CrossEntropyLoss(), mojolearn.optim.Adam(lr=1e-3))
model = model.fit(X, y, epochs=3, batch_size=4096, seed=0, devices=[0, 1], logical_shards=2)
```

`model.fit(X, y, epochs=3, batch_size=4096, seed=0, devices=[0], logical_shards=2)` gives the same parameters on one
GPU.

## Checkpoints and resuming

`checkpoint_every` writes a checkpoint every that many optimizer steps, inside an epoch as well as at its end. The
checkpoint holds the parameters, the optimizer state and the position in the data, and carries no device ids, so you
can resume on a different number of GPUs:

```python
model.fit(X, y, epochs=3, batch_size=4096, seed=0, devices=[0, 1], logical_shards=2,
          checkpoint_every=50, checkpoint_path="run.ckpt")

# later, after an interruption
model = mojolearn.Sequential.from_checkpoint("run.ckpt")
model.fit(X, y, epochs=3, batch_size=4096, seed=0, devices=[0], logical_shards=2, resume=True)
```

The resumed fit ends with the parameters of the uninterrupted one.

## Fitting from a batch source

A fit that reads its batches from a `BatchSource` takes the same two arguments. Each batch the source gives is split
into the same logical shards as an array fit's batch:

```python
source = mojolearn.BatchSource("shards/", batch_size=4096, inputs=("steps",), target="targets")
model.fit(source=source, epochs=3, devices=[0, 1], logical_shards=2)
```

## Training steps

`train_step` and `train_steps` take `devices` and `logical_shards` too, for a training loop of your own:

```python
for X_batch, y_batch in batches:
    loss = model.train_step(X_batch, y_batch, devices=[0, 1], logical_shards=2)
```

The parameters and the optimizer state stay on the GPUs between steps, on every device named, and the first call
places them there. A step gives the same values as the same batch trained by `fit` with the same `logical_shards`.

## Captured programs

A program captured in a session is distributed with `distribute`:

```python
from mojolearn import ops

session = ops.Session(record=True)
# ... build the model on session tensors, then:
program = session.capture(inputs=[x], outputs=[out])
opt = session.optimizer(kind="adamw", lr=0.01)
dp = program.distribute(devices=[0, 1], logical_shards=4, optimizer=opt, seed=0)
dp.fit(X, targets=y, loss="mse", epochs=5, batch_size=256,
       checkpoint_every=100, checkpoint_path="program.ckpt")

restored = session.load_distributed("program.ckpt", devices=[0])
```

`Program.fit` on arrays writes the same kind of checkpoint inside an epoch. `Session.load_training` reads it back,
and a fit on the same arrays with the same `batch_size`, `shuffle` and `seed` continues at the next batch:

```python
program.fit(X, targets=y, optimizer=opt, loss="mse", epochs=5, batch_size=256,
            checkpoint_every=100, checkpoint_path="train.ckpt")

# later, in a new session
program, opt, params = session.load_training("train.ckpt")
program.fit(X, targets=y, optimizer=opt, loss="mse", epochs=1, batch_size=256)
```

## Across processes and machines

Each process joins a `cross_vendor.Coordinator` and trains its share of the logical shards. The group's result is
the result of one process holding every shard, its loss curve included: every process records the loss of every
shard, not only of its own. A program with two outputs, the summed loss and its denominator (`loss="output"`), trains
the same way.

```python
coordinator = mojolearn.cross_vendor.Coordinator(port=29500, workers=2, logical_shards=4, steps=1000)
# in each worker process
dp.join("10.0.0.1:29500", shards=[0, 1])     # the other process joins with shards=[2, 3]
dp.fit(X_local, targets=y_local, loss="mse", epochs=5, batch_size=256)
rounds = dp.leave()
```

## Optimizers with your own training loop

Every optimizer has `step_all_reduce`, which averages the replicas' gradients in a fixed order (each divided by the
world size, then summed in rank order) and takes the optimizer's step. Parameters may live on the GPU
(`params_to_device`):

```python
opt = mojolearn.nn.Adam(params, lr=1e-3)
opt.step_all_reduce([grads_replica_0, grads_replica_1], world_size=2)
```

After `opt.join(address, ranks=[0, 1], world_size=4)`, the other replicas' gradients come from the other processes.
