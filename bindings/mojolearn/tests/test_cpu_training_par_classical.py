# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU training for the par-* lanes whose driver shards through the native
local pool (one worker process per device index on the CPU route): the
column-sharded scaler and the class-sharded GaussianProcessClassifier.

Runtime checks (skipped, and SAID to be skipped, when a binding is absent or
a GPU set loaded): a sharded fit runs one worker request per shard and
equals the plain fit byte for byte (the cooperative driver's CPU refusal
is in test_parallel_boundary.py); the driver negative control is off by default, inert at
one device and fires at two.
The bit claim against the GPU columns is the CPU identity gate's.

    cd bindings && python3 -m mojolearn.tests.test_cpu_training_par_classical
"""

# Gate-runner scope: host runtime checks require the CPU-only route.
GATE_BACKENDS = ("cpu",)
import sys
from pathlib import Path

import mojolearn
from mojolearn import _backend


def _cpu_only_with(*basenames):
    if _backend._CPU_ONLY is None:
        print("SKIP: a GPU set loaded; the host route is not taken here")
        return False
    for basename in basenames:
        if not Path(_backend.host_module_path(basename)).exists():
            print(f"SKIP: {basename} is not built")
            return False
    return True


def test_sharded_gpc_equals_the_plain_fit_when_built():
    """The class shards are real and the merge is byte exact: one
    `gpc_class_fit` per one-vs-rest column (ONE for two classes, THREE for
    three), one `gpc_class_predict` per fitted class, and the published state
    and the merged posterior equal the plain estimator's bytes. This is the
    in-cell oracle the `par-gpc-fit` and `par-gpc-predict` lanes carry, held
    here as well so a CPU box with no record can still see it fail."""
    if not _cpu_only_with("_mojolearn_gp_host"):
        return
    import numpy as np
    from mojolearn.parallel_gaussian_process import (fit_gaussian_process_classifier,
                                                     predict_gaussian_process_classifier)
    rng = np.random.default_rng(7)
    X = np.ascontiguousarray(rng.standard_normal((64, 3)).astype(np.float32))
    q = np.ascontiguousarray(rng.standard_normal((16, 3)).astype(np.float32))
    kernel = mojolearn.ConstantKernel(1.0) * mojolearn.RBF(1.0)
    from mojolearn._native_parallel_shard import _native_parallel_shard

    def sent():
        # every request the native pools served since the last read
        return [call["operation"] for entry in _native_parallel_shard("trace_take", ())
                for call in entry["calls"]]

    for labels, n_fits in (((X[:, 0] > 0).astype(np.int64), 1),
                           ((X[:, 0] > 0).astype(np.int64) + (X[:, 1] > 0).astype(np.int64), 3)):
        sent()
        par = fit_gaussian_process_classifier(
            mojolearn.GaussianProcessClassifier(kernel=kernel), X, labels, devices=(0,))
        proba = predict_gaussian_process_classifier(par, q, devices=(0,), method="predict_proba")
        served = sent()
        assert served == ["gpc_class_fit"] * n_fits + ["gpc_class_predict"] * n_fits, served
        plain = mojolearn.GaussianProcessClassifier(kernel=kernel).fit(X, labels)
        assert len(par.estimators_) == n_fits, len(par.estimators_)
        for i in range(n_fits):
            for name in ("L_", "pi_", "W_sr_"):
                assert (np.asarray(getattr(par.estimators_[i], name)).tobytes()
                        == np.asarray(getattr(plain.estimators_[i], name)).tobytes()), (i, name)
        assert np.asarray(proba).tobytes() == np.asarray(plain.predict_proba(q)).tobytes()


def test_sharded_scaler_equals_the_plain_fit_when_built():
    if not _cpu_only_with("_mojolearn_preprocessing_host"):
        return
    import numpy as np
    from mojolearn.parallel_preprocessing import fit_scaler, transform_scaler
    X = np.random.default_rng(5).standard_normal((40, 10)).astype(np.float32)
    from mojolearn._native_parallel_shard import _native_parallel_shard
    _native_parallel_shard("trace_take", ())
    par = fit_scaler(mojolearn.StandardScaler(), X, columns_per_shard=4)
    t = transform_scaler(par, X, columns_per_shard=4)
    sent = [call["operation"] for entry in _native_parallel_shard("trace_take", ()) for call in entry["calls"]]
    assert sent == ["scaler_fit"] * 3 + ["scaler_transform"] * 3, sent
    plain = mojolearn.StandardScaler().fit(X)
    for name in ("mean_", "var_", "scale_"):
        assert np.asarray(getattr(par, name)).tobytes() == np.asarray(getattr(plain, name)).tobytes(), name
    assert np.asarray(t).tobytes() == np.asarray(plain.transform(X)).tobytes()


# (test_sharded_samba_publishes_the_ordered_sum_of_its_shard_gradients_when_built left with
# ParallelNeuralTrainer and SambaStack, 2026-12-01; the ordered sum keeps its lane, ordered-gradient-sum.)


def test_par_driver_sabotage_switch_is_off_by_default_and_inert_at_one_device():
    """The non-cooperative drivers' negative control, now native
    (bindings/parallel_shard_common_door.mojo `shard_read_shift`).

    Three properties, and the third is the one that was measured WRONG first.
    A switch that quietly returns wrong answers on ONE env var is a footgun
    (`model_selection._sabotage_fold_order`, 2026-09-17). A switch never seen
    to fire is not a switch, so the ON case is here too. And an arm that is not
    INERT AT ONE DEVICE cannot attribute a moved cell to itself rather than to
    the second device: gated on the shard INDEX, the arm moved the same 15
    `par-*` cells at one device as at two (measured 2026-09-20), because a
    Python-sharded driver cuts as many shards as its `*_per_shard` argument
    asks for whatever the device count. It is gated on the shard's WORKER RANK
    (`index % len(devices)`) instead. On the CPU route a device index is one
    worker process, so the two-device case runs here as two processes.
    """
    if not _cpu_only_with("_mojolearn_preprocessing_host"):
        return
    import numpy as np
    from mojolearn.parallel_preprocessing import fit_scaler
    X = np.random.default_rng(5).standard_normal((40, 10)).astype(np.float32)
    plain = np.asarray(mojolearn.StandardScaler().fit(X).mean_).tobytes()

    def mean(devices):
        return np.asarray(fit_scaler(mojolearn.StandardScaler(), X, devices=devices,
                                     columns_per_shard=4).mean_).tobytes()

    # The environment is read once per process (tools/identity_break.py sets
    # both variables for the process it starts); inside this process the
    # native arm sets the same switch.
    from mojolearn._native_parallel_shard import _native_parallel_shard
    try:
        assert mean((0, 1)) == plain, "off by default"
        _native_parallel_shard("sabotage_arm", (True,))
        assert mean((0,)) == plain, "THE CONTROL: the arm must be inert at one device, at every shard count"
        assert mean((0, 1)) != plain, "the arm must fire on every shard whose worker rank is above 0"
    finally:
        _native_parallel_shard("sabotage_arm", (False,))

if __name__ == "__main__":
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    for name in names:
        globals()[name]()
        print("ok", name)
    print(f"{len(names)} passed")
    sys.exit(0)
