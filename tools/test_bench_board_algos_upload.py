# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""tools/bench_board_algos.py OUR separate upload clock (`_ours_upload_probe`).

The probe ran after every clock of a round had closed and records `upload_separate`; the conductor puts
`upload_ms_separate` + the derived `fit_minus_upload_ms` in OUR span only. The upload itself went through the old
package's resident-array door (`x_cnn_res_upload`), which the C library does not serve (lane old-python-tools,
2026-12-08): until the core offers a resident upload the probe records why it could not run, and the span derives
nothing from it. No GPU, no Mojo build. They run under pytest, or as `python3 tools/test_bench_board_algos_upload.py`
(needs NumPy) where pytest is not installed.
"""
import importlib.util
import json
import os
import subprocess
import sys
import textwrap

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load():
    spec = importlib.util.spec_from_file_location("t_bba_upload", os.path.join(HERE, "bench_board_algos.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load()


def _runner(info=None, inputs=None):
    r = A.Runner(info if info is not None else {"library": "mojolearn", "input_home": "host"},
                 lambda: None, lambda: {})
    if inputs is not None:
        A._with_upload(r, inputs)
    return r


def test_probe_says_why_it_cannot_upload_and_times_nothing():
    # the C library serves no resident-array upload: the record names the gap, never a guessed time
    X = np.ones((10, 3), dtype=np.float64)
    for runner in (_runner(inputs=[("X", X), ("none", None)]), _runner()):
        rec = A._ours_upload_probe(runner)
        assert "serves no resident-array upload" in rec["unavailable"] and "ms" not in rec


def test_probe_stands_down_with_device_inputs():
    dev = A._ours_upload_probe(_runner(info={"library": "mojolearn", "input_home": "device"},
                                       inputs=[("X", np.ones(4))]))
    assert "input_home=device" in dev["unavailable"] and "ms" not in dev


def test_ours_span_carries_the_separate_clock_and_opponents_do_not():
    ms = [10.0, 12.0, 11.0]
    ours = {"info": {"library": "mojolearn", "input_home": "host"}, "ms": list(ms), "median_ms": 11.0,
            "upload_separate": [dict(ms=9.0, bytes=400, inputs=["X"], round=0, warmup=True),
                                dict(ms=2.0, bytes=400, inputs=["X"], round=1, warmup=False),
                                dict(ms=4.0, bytes=400, inputs=["X"], round=2, warmup=False),
                                dict(ms=3.0, bytes=400, inputs=["X"], round=3, warmup=False)]}
    span = A.arm_span("eigh", "ours", ours, True)
    assert span["upload_ms_separate"] == 3.0                     # the scored rounds only
    assert span["fit_minus_upload_ms"] == 8.0
    assert span["upload_bytes_separate"] == 400 and span["upload_inputs_separate"] == ["X"]
    assert span["upload_scope_separate"] == "host_to_device_upload_separate"
    assert span["input_home"] == "host"
    # the stored clock is untouched
    assert ours["ms"] == ms and ours["median_ms"] == 11.0
    torch = {"info": {"library": "torch", "input_home": "device"}, "ms": [5.0], "median_ms": 5.0}
    tspan = A.arm_span("eigh", "torch-eager-fp32", torch, True)
    assert not any("upload_ms_separate" in k or "fit_minus" in k or k.endswith("_separate") for k in tspan)
    # a probe that could not run says why and derives nothing
    miss = {"info": {"library": "mojolearn"}, "ms": [1.0], "median_ms": 1.0,
            "upload_separate": [{"unavailable": "no resident-array binding", "round": 1, "warmup": False}]}
    mspan = A.arm_span("eigh", "ours-fast", miss, True)
    assert mspan["upload_ms_separate"] is None and mspan["fit_minus_upload_ms"] is None
    assert mspan["upload_separate_unavailable"] == "no resident-array binding"


def test_board_audit_derives_our_kernel_clock_from_the_span():
    spec = importlib.util.spec_from_file_location("t_bca", os.path.join(HERE, "board_clock_audit.py"))
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    ours = {"info": {"library": "mojolearn", "input_home": "host"}, "ms": [11.0], "median_ms": 11.0,
            "upload_separate": [dict(ms=3.0, bytes=400, inputs=["X"], round=1, warmup=False)]}
    cell = {"library": "mojolearn", "family": "algos", "phase": "fit", "status": "ok", "median_ms": 11.0,
            "device": "gpu", "comparability": {"span": A.arm_span("eigh", "ours", ours, True)}}
    c = audit.cell_clock(cell)
    assert c["whole_ms"] == 11.0 and c["kernel_ms"] == 8.0 and c["copy_source"] == "upload_ms_separate"


_WORKER_DRIVER = textwrap.dedent(r'''
    import importlib.util, io, json, os, sys, time, types
    import numpy as np
    here, arm = sys.argv[1], sys.argv[2]
    sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location("bba", os.path.join(here, "bench_board_algos.py"))
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)

    class Mem:
        def __init__(self, *a, **k): pass
        def start(self): pass
        def stop(self): return {}
    # the worker reads the executed iteration count after every clock of a round (lane ab-harness-speed,
    # 2026-11-24): the stub carries the probe's real iteration_receipt
    import bench_board_probe as P
    A._MODS["bench_board_probe"] = types.SimpleNamespace(MemProbe=Mem, library_identity=lambda info: {},
                                                         iteration_receipt=P.iteration_receipt)
    A._load_block = lambda lane, ds, data: ({}, {})
    A.lane_arrays = lambda lane, B_: {"X": np.ones((64, 4), dtype=np.float32)}
    lib = "mojolearn" if arm in A.OURS_ARMS else "torch"

    def build(lane, a, D):
        r = A.Runner({"library": lib, "input_home": "host" if lib == "mojolearn" else "device"},
                     lambda: None, lambda: {"y": np.zeros(2)})
        return A._with_upload(r, [("X", D["X"])]) if a in A.OURS_ARMS else r
    A.build = build
    args = types.SimpleNamespace(arm=arm, lane="eigh", dataset="synthetic", data="-", neural_ab_config=None)
    sys.exit(A.worker(args))
''')


def _worker_rounds(arm, tmpdir):
    drv = os.path.join(tmpdir, "drv.py")
    with open(drv, "w") as fh:
        fh.write(_WORKER_DRIVER)
    env = dict(os.environ)
    p = subprocess.run([sys.executable, drv, HERE, arm], input="round 0\nround 1\nquit\n",
                       capture_output=True, text=True, timeout=120, env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    msgs = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()]
    return [m for m in msgs if m.get("event") == "round"]


def test_worker_probe_runs_after_the_clocks_for_ours_only(tmp_path=None):
    import tempfile
    d = str(tmp_path) if tmp_path is not None else tempfile.mkdtemp(prefix="bba-upload-")
    rounds = _worker_rounds("ours", d)
    assert len(rounds) == 2
    for m in rounds:
        # OUR arm takes the probe after the round's clocks; with no resident upload in the C library it records why
        up = m["upload_separate"]
        assert "serves no resident-array upload" in up["unavailable"] and "ms" not in up
        assert m["ms"] < 100.0 and m["operation"]["ms"] < 100.0
    for m in _worker_rounds("torch-eager-fp32", d):
        assert m["upload_separate"] is None


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(exc)[:500])
    sys.exit(1 if fails else 0)
