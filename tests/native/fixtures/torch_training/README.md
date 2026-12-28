# Training behaviour pinned from PyTorch

One JSON record per optimizer and per learning-rate schedule: the loss of each of ten steps and the final weights of
a small fixed model, computed once, offline, by PyTorch (CPU, float32, one thread, deterministic algorithms). The records are written by
`tools/oracle/gen_torch_training.py --write` and never edited by hand; the same command writes the verify tests that
read these numbers (`src/core/schema/verify_lanes.d/nn_training_fixtures.json`, tests
`identity.torch-training.<case>`).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_torch_training.py          # report what differs
    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_torch_training.py --write  # rewrite

Each record holds: the PyTorch version and every setting it ran under, the largest distance between that run and the
same run in float64 (`float64_distance`), the optimizer's and the schedule's class and arguments, the model, the
initial weights, the data, `loss_per_step` (ten values, each read before that step's update), `final_state` (the
`state_dict` after the tenth step) and the tolerance with its reason. PyTorch never runs inside a test or the
library.
