# SPDX-License-Identifier: Apache-2.0
"""CPU-training relations at the Python boundary that no current check holds (audit parity-tests E, chunk 1,
2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/test_cpu_training_d.py, test_cpu_training_gp.py and
test_cpu_training_e3_gbdt_rmse.py).

- the host thread count moves no bit: HDBSCAN and the four Gaussian process kernels fit (and predict) in a fresh
  process with MOJOLEARN_CPU_THREADS unset, 1 and 4, and every run prints the same bytes. The thread policy is read
  once per process (core/host_predict_threads.mojo), so each count runs in its own interpreter; that is why this is
  a Python test and not a native check (one native check is one process).
- GradientBoosting under RMSE with boost_from_average unset seeds a bias: the model text carries a `bias` record and
  `bias_` is not 0; two fits give the same text and predictions, also at two leaf iterations.

Expected values are invariants (equal bytes, a record present), never computed with NumPy.

PARALLEL PLAN: every test is independent; the thread-count tests start their child interpreters one after another
inside the test (each child uses the cores its MOJOLEARN_CPU_THREADS allows), and pytest -n <cores> spreads the tests.
"""
import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _generated_estimators as gen  # noqa: E402

COLUMN = ml.column()


def _run_with_threads(threads, code):
    """`code` in a fresh interpreter importing the package under test (the installed `mojolearn`, or this checkout's
    `mojolearn_capi` over MOJOLEARN_LIB_DIR) with MOJOLEARN_CPU_THREADS = `threads` (None: unset); its stdout lines."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if threads is None:
        env.pop("MOJOLEARN_CPU_THREADS", None)
    else:
        env["MOJOLEARN_CPU_THREADS"] = threads
    parent = os.path.dirname(os.path.dirname(os.path.abspath(ml.__file__)))
    boot = ("import sys, importlib; sys.path.insert(0, sys.argv.pop(1)); "
            "ml = importlib.import_module(sys.argv.pop(1)); exec(sys.argv.pop(1))")
    proc = subprocess.run([sys.executable, "-I", "-c", boot, parent, ml.__name__, code],
                          env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, (threads, proc.stdout[-2000:], proc.stderr[-4000:])
    return proc.stdout.strip().splitlines()


_HDBSCAN_CODE = """
import numpy as np
rng = np.random.default_rng(0)
x = rng.standard_normal((96, 4)).astype(np.float32)
m = ml.HDBSCAN(min_cluster_size=5).fit(x)
print(np.asarray(m.labels_).tobytes().hex())
print(np.asarray(m.core_distances_).tobytes().hex())
print(m.n_clusters_, m.n_outliers_, m.n_boruvka_rounds_)
"""


def test_hdbscan_default_workers_equal_one_task():
    default = _run_with_threads(None, _HDBSCAN_CODE)
    serial = _run_with_threads("1", _HDBSCAN_CODE)
    assert len(default) == 3 and default == serial, (default, serial)


_GP_CODE = """
import hashlib
import numpy as np
rng = np.random.default_rng(0)
x = rng.standard_normal((96, 4)).astype(np.float32)
y = (x[:, 0] - 0.5 * x[:, 2]).astype(np.float32)
xs = rng.standard_normal((16, 4)).astype(np.float32)
def kernel(base):
    return ml.Sum(ml.Product(ml.ConstantKernel(1.0), base), ml.WhiteKernel(0.1))
kernels = (
    lambda: kernel(ml.RBF(1.0)),
    lambda: kernel(ml.Matern(1.0, nu=0.5)),
    lambda: kernel(ml.Matern(1.0, nu=1.5)),
    lambda: kernel(ml.Matern([1.0, 2.0, 0.5, 4.0], nu=2.5)),
)
for make in kernels:
    m = ml.GaussianProcessRegressor(kernel=make()).fit(x, y)
    assert m.info_ == 0, m.info_
    assert np.isfinite(m.log_marginal_likelihood_value_)
    mean, std = m.predict(xs, return_std=True)
    h = hashlib.sha256()
    for part in (np.asarray(m.L_).tobytes(), np.asarray(m.alpha_).tobytes(),
                 np.float64(m.log_marginal_likelihood_value_).tobytes(),
                 np.asarray(mean).tobytes(), np.asarray(std).tobytes()):
        h.update(part)
    print(h.hexdigest())
"""


def test_gaussian_process_bytes_do_not_move_with_the_cpu_thread_count():
    outs = [_run_with_threads(threads, _GP_CODE) for threads in ("1", "4")]
    assert len(outs[0]) == 4, outs[0]
    assert outs[0] == outs[1], "GP bytes moved with the CPU thread count"


def _gbdt_data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((600, 6)).astype(np.float32)
    y = (x[:, 3] + 0.5 * x[:, 4] + 2.0).astype(np.float32)  # the input, not an expected value
    return x, y


def test_gradient_boosting_rmse_seeds_a_bias_and_repeats():
    x, y = _gbdt_data()
    outs = []
    for _ in range(2):
        m = gen.GradientBoosting(n_estimators=3, max_depth=3, loss="RMSE").fit(x, y)
        outs.append((str(m.model_), np.asarray(m.predict(x)).tobytes()))
    assert outs[0] == outs[1], "two RMSE fits returned different bytes"
    assert "\nbias " in outs[0][0], "an unset boost_from_average under RMSE must seed a bias record"
    assert float(m.bias_) != 0.0


def test_gradient_boosting_rmse_two_leaf_iterations_repeat():
    x, y = _gbdt_data()
    twice = []
    for _ in range(2):
        m = gen.GradientBoosting(n_estimators=2, max_depth=3, loss="RMSE", leaf_estimation_iterations=2).fit(x, y)
        twice.append((str(m.model_), np.asarray(m.predict(x)).tobytes()))
    assert twice[0] == twice[1], "two RMSE fits at two leaf iterations returned different bytes"
