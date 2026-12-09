#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE AUTOGRAD SMOKE ENTRIES (2026-10-19, lane ag-bench): does the tape start on this vendor.

"Does it start" entries per vendor (metal, nvidia, amd), 5 s each, nothing timed:

  autograd-gradients     autograd/checks/gpu.mojo, the gradient suite on the vendor's GPU (every
                         case prints PASS and its digest; the digests equal the CPU column's).
  autograd-mlp-identity  autograd/checks/mlp_gpu.mojo, the MLP tape fits checked against the stored
                         48-case digests when the binary finishes (the hand trainer was deleted).
  autograd-fit-smoke     tests/test_autograd_smoke.py through the installed bindings: a tiny MLP
                         and a tiny LSTM fit on the default (tape) path, finite losses, the
                         expected-digest file present.
  autograd-public        bindings/mojolearn/tests/test_autograd_public.py: the docs' Sequential and
                         ops.Session examples run verbatim; PUBLIC_DIGEST lines in its log.
  autograd-sequential-smoke
                         (2026-10-19, lane ag-board-twins) the board's sequential-fit recipe in
                         miniature through the installed bindings: mojolearn.Sequential linear,
                         relu, linear(1), BCE with logits, Adam, one fit and predict_proba on a
                         seeded 256 x 8 set; finite probabilities, a SMOKE_DIGEST line (params_).
  autograd-session-smoke (2026-10-19, lane ag-board-twins) the board's ops-session-step in
                         miniature: one Session(record=True) step (linear, relu, linear, softmax
                         cross-entropy, backward, native Session.step); finite loss and gradients,
                         and the updated parameters checked against an independent SGD oracle.
  causal-lm-generate-smoke
                         (2026-10-19, lane ag-inference-board) the board's causal-lm-generate lanes
                         in miniature: a seeded two-layer checkpoint in the byte-LM format (no final
                         norm, the 162M's layout) written to a temporary directory, CausalLM.load and
                         greedy generate(prompt, 4); ids in the vocabulary, the prompt echoed, a
                         SMOKE_DIGEST line (the new ids).
  sequential-predict-smoke
                         (2026-10-19, lane ag-inference-board) the board's sequential-predict lane in
                         miniature: a tiny Sequential fit, then predict_proba inside the board's
                         untimed memory pass (its NVML / KFD counters); finite probabilities, a
                         SMOKE_DIGEST line (the probabilities) and the memory figures read.
  autograd-higher        (2026-10-19, lane ag-ho-checks) autograd/checks/higher_gpu.mojo, the
                         higher-order suite (create_graph, second and third backward) on the
                         vendor's GPU; one HIGHER_DIGEST line per case.
  import-model-smoke     (2026-10-20, lane ag-import-docs) mojolearn.import_model of the tests' tiny
                         Conv/Relu/MaxPool/Flatten/Gemm ONNX fixture, written in process to a
                         temporary directory, then one Program.run; finite logits of the
                         expected shape, a SMOKE_DIGEST line (the logits).
  import-torch-smoke     (2026-10-20, lane ag-torch-twins; 2026-10-22 the two-step path) a tiny
                         nn.Module (linear, layer norm, linear: the shared fixture's shapes and
                         weights) exported in process with torch.onnx.export, the file imported with
                         mojolearn.import_model, then one Program.run;
                         prints `RUN torch <version>` and a SMOKE_DIGEST line, or `SKIPPED no torch
                         (<reason>)` and exits 0 when torch is missing (MOJOLEARN_REQUIRE_TORCH=1 makes
                         that a failure). The row's status reads `SKIPPED` then, never `ok`.
  real-model-smoke       (2026-10-20, lane ag-real-models) tools/real_model_import.py in miniature:
                         torchvision's squeezenet1_1 with its published weights, torch.onnx.export at a
                         1 x 3 x 64 x 64 input, import_model of the file, one Program.run; finite (1, 1000)
                         logits and a SMOKE_DIGEST line, or SMOKE_REFUSED lines naming each node.

The registry also covers dropout/resume, validation and best-state restore, Program.fit and dynamic
replay, program persistence, session optimizers, rank-N operations, and public higher-order derivatives
(including LayerNorm). Native import operations and the Mamba, LM, small-MLP and Samba tape checks
are pinned too. `list` is the complete list; both vendor gates consume this registry.

A check binary is built ONCE per vendor by the orchestrator (`build-commands` prints the lines; this
tool never builds), then `run` starts each entry with a 5 s timer:

    python3 tools/autograd_smoke.py build-commands --vendor nvidia --mojo MOJO --bin-dir DIR
    python3 tools/autograd_smoke.py run --vendor nvidia --bin-dir DIR --python PY --out FILE.json

The timer times OUR code: a probe that needs third-party setup first (torch import, torch.onnx.export, a published
weight download: import-torch-smoke, real-model-smoke) prints SMOKE_SETUP_BEGIN / SMOKE_SETUP_END around it and the
timer pauses there, that span bounded on its own by SETUP_TIMEOUT_S (past it: `failed`, our code not reached).

A row is `ok` (exited 0 inside its timer), `STARTED` (still running at the timer: it started, no
verdict), `failed` (non-zero exit, with its last lines) or `not built` (no binary: refused by name,
never a pass); a probe that prints a `SKIPPED <reason>` line reads `SKIPPED` (never silence, never
`ok`). A model refusal reads `REFUSED`; incomplete pytest coverage reads `SKIPPED` or `PARTIAL`
and fails the gate. Each Python entry checks its actual compiled binding vendor and numeric mode before
running. Installed-package checks use isolated Python; --source-package explicitly selects a source
tree and labels that scope in the report. This is smoke coverage, not performance or identity qualification.
tools/apple_smoke_set.py lists these entries beside its derived lanes (the old release gate's box runner, which ran
them after the board smoke on NVIDIA and AMD, is deleted: lane verify-in-core round 3, 2026-12-08).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: THE TESTS COME FROM THE FROZEN SOURCE, THE TOOL FROM THE TOOLING CHECKOUT (tools/release.py: the source is
#: frozen, the tooling runs from HEAD). MOJOLEARN_SMOKE_SOURCE_ROOT names the source tree the pytest entries and
#: the tests' fixture are read from (the CPU checks job checks the frozen commit out beside the tooling);
#: unset, the tool's own tree.
SOURCE = Path(os.environ.get("MOJOLEARN_SMOKE_SOURCE_ROOT") or ROOT).resolve()
VENDORS = ("metal", "nvidia", "amd")
BINDING_VENDOR = {"metal": "metal", "nvidia": "cuda", "amd": "hip", "cpu": "cpu"}
#: THE CPU ROUTE (release.py --identity-on-wheels, Andrew 2026-11-05: every check that needs no card runs on
#: GitHub's free runners). `run --vendor cpu` starts the Python entries through the installed host bindings
#: (MOJOLEARN_VENDOR=cpu); the `source` entries are compiled device check executables (autograd/checks/*gpu.mojo,
#: the *_tape_*_check.mojo programs) and stay on the GPU box.
RUN_VENDORS = VENDORS + ("cpu",)

#: Andrew, 2026-10-14: smoke is a 5 s "does it start"
TIMEOUT_S = 5
#: the vendor column define a GPU check is built with (bindings/build_byte_lm.sh's rule)
COLUMN_DEFINE = {"metal": [], "nvidia": ["-D", "MOJOLEARN_COLUMN_NVIDIA"], "amd": ["-D", "MOJOLEARN_COLUMN_AMD"]}
# The Linux gate executables move from CPU build boxes to different GPU
# hosts. Match the wheels' portable host ISA instead of inheriting the build
# machine's AVX-512/other features. Metal keeps its existing build command.
HOST_TARGET_CPU = {"nvidia": "x86-64-v3", "amd": "x86-64-v3"}
ENTRIES = (
    {"name": "autograd-gradients", "source": "autograd/checks/gpu.mojo",
     "what": "the autograd gradient suite on the vendor's GPU, one PASS line and digest per case"},
    {"name": "autograd-mlp-identity", "source": "autograd/checks/mlp_gpu.mojo",
     "what": "48 MLP tape fits against stored digests when the GPU check completes"},
    {"name": "autograd-fit-smoke", "pytest": "tests/test_autograd_smoke.py",
     "what": "a tiny MLP and LSTM fit through the installed bindings' default path"},
    # timeout_s (optional, any entry): this entry's own timer in place of the caller's, still bounded by the
    # caller's deadline, recorded in its row. autograd-public: pytest start + torch import + the 45 MB
    # published ResNet-18 weights download of test_guide_import_pretrained + a TorchScript/ONNX export, 21
    # tests; 14.8 s on an L4, killed past 30 s on an MI300X droplet at 0.8.64.
    {"name": "autograd-public", "torch": True, "pytest": "bindings/mojolearn/tests/test_autograd_public.py", "pytest_args": ["-s"],
     "timeout_s": 180,
     "what": "the public Sequential and ops.Session examples of the docs, PUBLIC_DIGEST lines"},
    # 2026-10-19 (lane ag-board-twins): the two board lanes of the public tape API, in miniature
    {"name": "autograd-sequential-smoke", "probe": "sequential",
     "what": "a tiny Sequential fit + predict_proba (the sequential-fit board lane) through the installed bindings"},
    {"name": "autograd-session-smoke", "probe": "session",
     "what": "one tiny ops.Session(record=True) step (the ops-session-step board lane) through the installed bindings"},
    {"name": "autograd-program-smoke", "probe": "program",
     "what": "the program-run board runner: repeated captured inference equals the eager runner"},
    {"name": "autograd-usability", "pytest": "bindings/mojolearn/tests/test_autograd_usability.py",
     "what": "validation labels against the training vocabulary (the values are the native check training_autograd_usability)"},
    # autograd-dropout (test_dropout_trains) moved to the native check training_autograd_model (lane tmig-training-2).
    {"name": "autograd-program", "pytest": "bindings/mojolearn/tests/test_ops_program.py",
     "what": "captured inference, embedding inputs, save/load and replay refusals"},
    {"name": "autograd-optimizer", "pytest": "bindings/mojolearn/tests/test_ops_optimizer.py",
     "what": "native session updates, schedules, optimizer save/load and accumulation"},
    {"name": "autograd-rankn", "pytest": "bindings/mojolearn/tests/test_ops_rankn.py",
     "what": "rank-N shapes, reductions, broadcasting, convolution and their gradients"},
    {"name": "autograd-higher-public", "pytest": "bindings/mojolearn/tests/test_ops_higher.py",
     "what": "public HVP/JVP/VJP and LayerNorm Hessian-vector products"},
    # 2026-10-19 (lane ag-inference-board): the inference board lanes, in miniature
    {"name": "causal-lm-generate-smoke", "probe": "generate", "binding": "byte_lm",
     "what": "CausalLM.load + greedy generate of a tiny byte-LM checkpoint (the causal-lm-generate board lanes)"},
    {"name": "sequential-predict-smoke", "probe": "predict",
     "what": "a tiny Sequential predict_proba inside the board's memory pass (the sequential-predict board lane)"},
    # 2026-10-19 (lane ag-ho-checks): higher-order gradients, plan AUTOGRAD_HIGHER_ORDER (git history) section 6
    {"name": "autograd-higher", "source": "autograd/checks/higher_gpu.mojo",
     "what": "the higher-order gradient suite (create_graph) on the vendor's GPU, HIGHER_DIGEST lines"},
    {"name": "autograd-import-ops", "source": "autograd/checks/import_gpu.mojo",
     "what": "native importer operations, including boolean reductions, cumulative sums and multi-index gather"},
    {"name": "autograd-mamba-tape", "source": "mamba/checks/mamba_tape_backward_check.mojo",
     "what": "Mamba-1/2 tape backward against stored gradient digests and the Mamba-1 host oracle"},
    # byte LM: its hand step and tape backward wrapper (autograd/rules_lm.mojo) were deleted with plan row X7
    # (2026-11-09) and restored as the default step on 2026-11-13 (the program-step B arm was deleted
    # 2026-11-15); the stored-digest check stays deleted. Covered by the public
    # SmallByteLanguageModelTrainer tests (bindings/mojolearn/tests/test_byte_lm_step_routes.py) and the `byte-lm` identity lane.
    # small MLP: its hand step and tape-rule check were deleted with plan row X2 (2026-11-09); the trainer
    # (SmallMLPTrainer) left the product on 2026-12-01.
    # Samba: its whole-stack tape check (training/checks/samba_tape_step_check.mojo) left with SambaStack
    # (2026-12-01); the Mamba-3 layer's tape rules are proved by the sequence-composed-blocks lane.
    # 2026-10-20 (lane ag-import-docs): model import, plan MODEL_IMPORT (git history)
    {"name": "import-model-smoke", "probe": "import",
     "what": "mojolearn.import_model of a tiny ONNX file written in process, then one Program.run"},
    # 2026-10-20 (lane ag-torch-twins; 2026-10-22 two-step): a torch module through ONNX; RUN or SKIPPED, never silent
    # "setup": the probe brackets its third-party setup with SETUP_BEGIN / SETUP_END and the timer pauses there
    {"name": "import-torch-smoke", "torch": True, "probe": "import-torch", "setup": True,
     "what": "a tiny torch module exported with torch.onnx.export, the file imported, then one Program.run (SKIPPED without torch)"},
    # 2026-10-20 (lane ag-real-models): a real pretrained model, tools/real_model_import.py in miniature
    {"name": "real-model-smoke", "torch": True, "probe": "real-model", "setup": True,
     "what": "torchvision squeezenet1_1 (published weights) exported at 1x3x64x64, imported, one Program.run"},
)


def _probe_digest(arrays):
    import hashlib
    import numpy as np
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def probe_sequential():
    """autograd-sequential-smoke: does Sequential fit + predict_proba start and give finite probabilities."""
    import numpy as np
    import mojolearn
    rng = np.random.default_rng(7)
    X = rng.standard_normal((256, 8), dtype=np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.float32)       # the fixture's labels (no runtime math)
    model = mojolearn.Sequential().linear(16).relu().linear(1)
    model.compile(loss="bce_with_logits", optimizer="adam", lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8,
                  weight_decay=0.0, schedule="constant", tol=0.0, n_iter_no_change=0)
    model.fit(X, y, epochs=1, batch_size=64, shuffle=True, seed=7)
    proba = np.asarray(model.predict_proba(X))
    if proba.shape != (256, 2) or not np.isfinite(proba).all() or not np.isfinite(model.params_).all():
        print("SMOKE_FAIL sequential proba shape %s finite %s" % (proba.shape, bool(np.isfinite(proba).all())))
        return 1
    print("SMOKE_DIGEST sequential params %s vendor %s mode %s" % (_probe_digest([model.params_]),
                                                                   mojolearn.vendor(), mojolearn.numeric_mode()))
    return 0


def probe_session():
    """autograd-session-smoke: does one recorded ops.Session step start and give finite gradients."""
    import numpy as np
    import mojolearn
    from mojolearn import ops
    rng = np.random.default_rng(7)
    X = rng.standard_normal((32, 8)).astype(np.float32)
    codes = rng.integers(0, 3, (32, 1)).astype(np.float32)
    init = [rng.uniform(-0.3, 0.3, s).astype(np.float32) for s in ((8, 16), (1, 16), (16, 3), (1, 3))]
    with ops.Session(record=True) as s:
        x, c = s.tensor(X), s.tensor(codes)
        ps = [s.tensor(p, requires_grad=True) for p in init]
        logits = s.linear(s.relu(s.linear(x, ps[0], ps[1])), ps[2], ps[3])
        loss = s.cross_entropy(logits, c)
        s.backward(loss)
        value = s.scalar(loss)
        grads = [s.grad(p) for p in ps]
        opt = s.optimizer("sgd", lr=0.05, momentum=0.0, weight_decay=0.0)
        s.step(opt, ps)
        updated = [s.numpy(p) for p in ps]
    finite = np.isfinite(value) and all(np.isfinite(a).all() for a in grads + updated)
    if not finite:
        print("SMOKE_FAIL session loss %r finite %s" % (value, finite))
        return 1
    for initial, grad, actual in zip(init, grads, updated):
        np.testing.assert_allclose(actual, initial - np.float32(0.05) * grad, rtol=2e-6, atol=2e-7)
    print("SMOKE_DIGEST session grads %s loss %.6f vendor %s mode %s"
          % (_probe_digest(grads), value, mojolearn.vendor(), mojolearn.numeric_mode()))
    print("SMOKE_DIGEST session updated %s" % _probe_digest(updated))
    return 0


def probe_program():
    """Exercise the actual board's captured/eager runners on its small correctness fixture."""
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("bench_board_neural", ROOT / "tools/bench_board_neural.py")
    board = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(board)
    data = board.ops_arrays("small", np.random.default_rng(board.SEED), {})
    captured = board.OursProgramRun("program-run", "small", data)
    eager = board.OursProgramRun("program-run", "small", data, eager=True)
    try:
        for _ in range(2):
            captured.call()
            eager.call()
            np.testing.assert_array_equal(captured.out.view(np.uint32), eager.out.view(np.uint32))
            assert np.isfinite(captured.out).all()
        print("SMOKE_DIGEST program output %s" % _probe_digest([captured.out]))
    finally:
        captured.s.close()
        eager.s.close()
    return 0


def probe_generate():
    """causal-lm-generate-smoke: does CausalLM load a byte-LM checkpoint (no final norm) and generate greedily."""
    import json as _json
    import tempfile
    import numpy as np
    import mojolearn
    from mojolearn.models import CausalLM
    from mojolearn._causal_lm_fixtures import write_safetensors
    rng = np.random.default_rng(7)
    L, D, H, F, V = 2, 32, 2, 64, 64
    cfg = {"format": "mojolearn.byte-lm", "n_layers": L, "d_model": D, "n_heads": H, "n_kv": H, "head_dim": D // H,
           "intermediate": F, "vocab_size": V, "max_position_embeddings": 64, "rope_theta": 10000.0,
           "rms_norm_eps": 1e-6, "positional_encoding": "rotary", "rope_pairing": "rotate_half", "norm": "rmsnorm",
           "norm_placement": "pre-norm, no final norm", "mlp": "swiglu", "bias": False, "tie_word_embeddings": False}
    shapes = {"embed": (V, D), "lm_head": (V, D)}
    for i in range(L):              # the fixture's tensor names (no runtime math)
        shapes.update({"block%d.norm1_w" % i: (D,), "block%d.norm2_w" % i: (D,), "block%d.w_q" % i: (D, D),
                       "block%d.w_k" % i: (D, D), "block%d.w_v" % i: (D, D), "block%d.w_o" % i: (D, D),
                       "block%d.w_gate" % i: (F, D), "block%d.w_up" % i: (F, D), "block%d.w_down" % i: (D, F)})
    tensors = {}
    for name, shape in shapes.items():
        a = (np.ones(shape, dtype=np.float32) if name.endswith("_w") and len(shape) == 1
             else rng.uniform(-0.1, 0.1, shape).astype(np.float32))
        tensors[name] = ("F32", shape, a.tobytes())
    prompt = rng.integers(0, V, (1, 8)).astype(np.int32)
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w") as fh:
            _json.dump(cfg, fh)
        write_safetensors(os.path.join(d, "model.safetensors"), tensors)
        lm = CausalLM.load(d, weight_format="float32", numeric_profile="fp32_v1")
        out = np.asarray(lm.generate(prompt, 4))
    ok = out.shape == (1, 12) and np.array_equal(out[:, :8], prompt) and out.min() >= 0 and out.max() < V
    if not ok:
        print("SMOKE_FAIL generate shape %s ids %s" % (out.shape, out.tolist()))
        return 1
    print("SMOKE_DIGEST generate ids %s vendor %s mode %s" % (
        _probe_digest([out[:, 8:].astype(np.float32)]), mojolearn.vendor(), mojolearn.numeric_mode()))
    return 0


def probe_predict():
    """sequential-predict-smoke: does a Sequential predict_proba run inside the board's untimed memory pass."""
    import numpy as np
    import mojolearn
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bench_board_neural as bbn
    rng = np.random.default_rng(7)
    X = rng.standard_normal((256, 8), dtype=np.float32)
    y = (X[:, 0] - 0.5 * X[:, 2] > 0).astype(np.float32)       # the fixture's labels (no runtime math)
    dm = bbn.DeviceMemory()
    before = dm.read()
    model = mojolearn.Sequential().linear(16).relu().linear(1)
    model.compile(loss="bce_with_logits", optimizer="adam", lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8,
                  weight_decay=0.0, schedule="constant", tol=0.0, n_iter_no_change=0)
    model.fit(X, y, epochs=1, batch_size=64, shuffle=True, seed=7)
    resident = bbn._mem_delta(before, dm.read())
    got = {}

    def predict():
        got["proba"] = np.asarray(model.predict_proba(X))
    mem = bbn.memory_pass(dm, resident, predict)
    proba = got.get("proba")
    if proba is None or proba.shape != (256, 2) or not np.isfinite(proba).all():
        print("SMOKE_FAIL predict proba %s" % (None if proba is None else proba.shape,))
        return 1
    print("SMOKE_DIGEST predict proba %s peak_bytes %s process_peak_bytes %s vendor %s mode %s" % (
        _probe_digest([proba]), json.dumps(mem.get("peak_bytes"), sort_keys=True), mem.get("process_peak_bytes"),
        mojolearn.vendor(), mojolearn.numeric_mode()))
    return 0



def probe_import():
    """import-model-smoke: does an ONNX import start and its Program run. The fixture (Conv, Relu,
    MaxPool, Flatten, Gemm) is written by the tests' own encoder, loaded by path because the wheel ships
    no tests, into a temporary directory; no onnx or torch."""
    import importlib.util
    import tempfile
    import numpy as np
    import mojolearn
    spec = importlib.util.spec_from_file_location(
        "smoke_onnx_fixture", SOURCE / "bindings" / "mojolearn" / "tests" / "_onnx_fixture.py")
    fx = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fx      # its dataclasses resolve their module by name
    spec.loader.exec_module(fx)
    with tempfile.TemporaryDirectory() as tmp:
        fixture = fx.write_fixture("conv_relu_maxpool_flatten_gemm", tmp)
        model = mojolearn.import_model(fixture.path, shapes={"x": (4, 3, 8, 8)})
        x = np.random.default_rng(7).standard_normal((4, 3, 8, 8), dtype=np.float32)
        y = np.asarray(model.run(x))
    if y.shape != (4, 10) or not np.isfinite(y).all():
        print("SMOKE_FAIL import output %s finite %s" % (y.shape, bool(np.isfinite(y).all())))
        return 1
    print("SMOKE_DIGEST import logits %s vendor %s mode %s"
          % (_probe_digest([y]), mojolearn.vendor(), mojolearn.numeric_mode()))
    return 0


def _load_onnx_fixture():
    """The tests' fixture module, loaded by path (the wheel ships no tests)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "smoke_onnx_fixture", SOURCE / "bindings" / "mojolearn" / "tests" / "_onnx_fixture.py")
    fx = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fx      # its dataclasses resolve their module by name
    spec.loader.exec_module(fx)
    return fx


def probe_import_torch():
    """import-torch-smoke: does the two-step torch import (torch.onnx.export to a file, then
    mojolearn.import_model of the file) start and its Program run. The module is the shared
    linear_layernorm_linear fixture (x [4, 6] -> Linear 5 -> LayerNorm -> Linear 3) rebuilt as an
    nn.Sequential holding the fixture's weights, exported at batch 4. Prints RUN or SKIPPED, always.
    (2026-10-22, lane purge-user-objects: retargeted from the removed torch.export reader.)"""
    import tempfile
    import numpy as np
    # mojolearn BEFORE torch (2026-10-26, amd-torch-interop): on AMD the import loads the
    # ROCm runtime the MAX runtime uses, and torch then reuses it. In the other order torch
    # maps its bundled copy first and mojolearn refuses at import unless LD_LIBRARY_PATH
    # leads with torch/lib (bindings/mojolearn/_rocm_runtime.py); real-model-smoke already
    # imports mojolearn first.
    import mojolearn
    print(SETUP_BEGIN + " torch import, module build, torch.onnx.export", flush=True)
    try:
        import torch
        import torch.onnx  # noqa: F401
    except Exception as exc:  # torch absent, or without its ONNX exporter
        print(SETUP_END, flush=True)
        print("SKIPPED no torch (%s: %s)" % (type(exc).__name__, str(exc)[:160]), flush=True)
        if os.environ.get("MOJOLEARN_REQUIRE_TORCH") == "1":
            print("SMOKE_FAIL import-torch MOJOLEARN_REQUIRE_TORCH=1 and torch does not import")
            return 1
        return 0
    print("RUN torch %s" % torch.__version__, flush=True)
    fx = _load_onnx_fixture()
    with tempfile.TemporaryDirectory() as tmp:
        f = fx.write_fixture("linear_layernorm_linear", tmp)
    I = {k: torch.frombuffer(bytearray(v.data), dtype=torch.float32).reshape(v.shape).clone()
         for k, v in f.initializers.items()}
    fc1, ln, fc2 = torch.nn.Linear(6, 5), torch.nn.LayerNorm(5, eps=1e-5), torch.nn.Linear(5, 3)
    with torch.no_grad():
        fc1.weight.copy_(I["w1"]); fc1.bias.copy_(I["b1"])
        ln.weight.copy_(I["ln_scale"]); ln.bias.copy_(I["ln_bias"])
        fc2.weight.copy_(I["w2"]); fc2.bias.copy_(I["b2"])
    module = torch.nn.Sequential(fc1, ln, fc2).eval()
    x = np.random.default_rng(7).standard_normal((4, 6), dtype=np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "module.onnx")
        with torch.no_grad():
            torch.onnx.export(module, (torch.from_numpy(x),), path, opset_version=17)
        print(SETUP_END, flush=True)
        model = mojolearn.import_model(path)
    y = model.run(x)
    y = np.asarray(y[0] if isinstance(y, (list, tuple)) else y)
    if y.shape != (4, 3) or not np.isfinite(y).all():
        print("SMOKE_FAIL import-torch output %s finite %s" % (y.shape, bool(np.isfinite(y).all())))
        return 1
    print("SMOKE_DIGEST import-torch logits %s vendor %s mode %s"
          % (_probe_digest([y]), mojolearn.vendor(), mojolearn.numeric_mode()))
    return 0


def probe_real_model():
    """real-model-smoke: does a real pretrained model start through the importer. torchvision's
    squeezenet1_1 with its published weights, exported by tools/real_model_import.py's own source step
    at a tiny 1 x 3 x 64 x 64 input, imported and run once; a refusal prints its nodes and counts as
    started (the import ran and named what it cannot run)."""
    import importlib.util
    import numpy as np
    import mojolearn
    from mojolearn.importers import UnsupportedModel
    spec = importlib.util.spec_from_file_location("real_model_import", ROOT / "tools" / "real_model_import.py")
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    print(SETUP_BEGIN + " torch/torchvision import, published weights download, torch.onnx.export", flush=True)
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError as exc:
        print(SETUP_END, flush=True)
        # The CPU column installs no torch: the framework interop runs on a GPU (the adapters refuse
        # MOJOLEARN_VENDOR=cpu by design), so there it reads SKIPPED with the reason, like import-torch-smoke.
        if mojolearn.vendor() == "cpu" and os.environ.get("MOJOLEARN_REQUIRE_TORCH") != "1":
            print("SKIPPED no torch or torchvision on the cpu column (%s: %s)"
                  % (type(exc).__name__, str(exc)[:160]), flush=True)
            return 0
        print("SMOKE_FAIL real-model torch or torchvision is not installed (%s)" % exc)
        return 1
    model = dict(rm.MODELS["squeezenet1_1"], input=(lambda b: (1, 3, 64, 64), "image"))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path, shapes, arrays, _ = rm.source_torchvision(model, 1, 7, {}, tmp)
        print(SETUP_END, flush=True)
        try:
            prog = mojolearn.import_model(path, shapes=shapes)
        except UnsupportedModel as e:
            for name, op, why in e.problems:
                print("SMOKE_REFUSED real-model squeezenet1_1 %s %s: %s" % (op, name, why))
            return 0
    y = np.asarray(prog.run(*arrays))
    if y.shape != (1, 1000) or not np.isfinite(y).all():
        print("SMOKE_FAIL real-model output %s finite %s" % (y.shape, bool(np.isfinite(y).all())))
        return 1
    print("SMOKE_DIGEST real-model squeezenet1_1 %s vendor %s mode %s"
          % (_probe_digest([y]), mojolearn.vendor(), mojolearn.numeric_mode()))
    return 0


PROBES = {"sequential": probe_sequential, "session": probe_session, "program": probe_program, "generate": probe_generate,
          "predict": probe_predict, "import": probe_import, "import-torch": probe_import_torch,
          "real-model": probe_real_model}


def _probe_status(log, offset=0):
    """A refusal or skip from this invocation, never from an earlier appended log."""
    try:
        with open(log, "rb") as fh:
            fh.seek(offset)
            text = fh.read().decode(errors="replace")
        for line in text.splitlines():
            if line.startswith("SMOKE_REFUSED "):
                return "REFUSED", line[:300]
            if line.startswith("SKIPPED "):
                return "SKIPPED", line[:300]
    except OSError:
        pass
    return None


def check_binding(vendor, family="x_sequence"):
    """Read the binary actually used by the probe, not the package-wide vendor selector."""
    import hashlib
    import mojolearn
    from mojolearn import _backend
    b = _backend.binding("_mojolearn_" + family, "identical")
    info = {"package": mojolearn.__file__, "version": getattr(mojolearn, "__version__", None),
            "binding": getattr(b, "__file__", None), "family": family,
            "vendor": getattr(b, family + "_vendor")(),
            "numeric_mode": getattr(b, family + "_numeric_mode")()}
    if info["vendor"] != BINDING_VENDOR[vendor] or info["numeric_mode"] != 1:
        raise RuntimeError("wrong smoke binding: requested %s/identical, read %s" % (vendor, info))
    if info["binding"]:
        with open(info["binding"], "rb") as stream:
            info["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return info


def python_entry(entry, vendor, binding_report, junit, source_package=None):
    """One isolated child process, including binding readback before pytest can skip missing APIs."""
    if source_package:
        sys.path.insert(0, str(Path(source_package).resolve()))
    info = check_binding(vendor, entry.get("binding", "x_sequence"))
    Path(binding_report).write_text(json.dumps(info, indent=2) + "\n")
    print("SMOKE_BINDING " + json.dumps(info, sort_keys=True), flush=True)
    if "probe" in entry:
        return PROBES[entry["probe"]]()
    import pytest
    # MOJOLEARN_GATE_DESELECT_K: the release gate with adapters off deselects the Torch
    # interop tests (torchvision models) by name; deselected tests are not counted.
    deselect = os.environ.get("MOJOLEARN_GATE_DESELECT_K")
    return int(pytest.main(["-q", "-s", "-x", "-p", "no:cacheprovider", "--import-mode=importlib",
                           *(["-k", deselect] if deselect else []),
                           "--junitxml=" + str(junit), str(SOURCE / entry["pytest"])]))


def pytest_result(path):
    root = ET.parse(path).getroot()
    counts = {key: sum(int(s.get(key, 0)) for s in root.iter("testsuite"))
              for key in ("tests", "failures", "errors", "skipped")}
    if counts["failures"] or counts["errors"] or not counts["tests"]:
        status = "failed"
    elif counts["skipped"] == counts["tests"]:
        status = "SKIPPED"
    elif counts["skipped"]:
        status = "PARTIAL"
    else:
        status = "ok"
    return status, counts


def check_mlp_digests(log, offset=0):
    """A completed MLP binary emits hashes; the controller must actually compare them."""
    reference = ROOT / "autograd/checks/mlp_cases_digests.tsv"
    expected = {int(case): (int(epochs), digest) for line in reference.read_text().splitlines()
                if line and not line.startswith(("#", "case"))
                for case, epochs, digest in [line.split()]}
    epochs, digests = {}, {}
    with open(log, "rb") as stream:
        stream.seek(offset)
        for line in stream.read().decode(errors="replace").splitlines():
            fields = line.split()
            if fields[:1] == ["CASE"]:
                case = int(fields[1])
                if case in epochs:
                    raise ValueError("duplicate MLP case %s" % case)
                epochs[case] = int(fields[3])
            elif fields[:1] == ["DIGEST"]:
                case = int(fields[1])
                if case in digests:
                    raise ValueError("duplicate MLP digest %s" % case)
                digests[case] = fields[2]
    if len(expected) != 48 or set(epochs) != set(expected) or set(digests) != set(expected):
        raise ValueError("incomplete MLP coverage: expected 48 cases and digests, got %d/%d"
                         % (len(epochs), len(digests)))
    mismatches = [case for case, want in expected.items() if (epochs[case], digests[case]) != want]
    if mismatches:
        raise ValueError("MLP stored-digest mismatch in cases %s" % mismatches)
    return {"cases": len(expected), "reference": str(reference)}


def binary(bin_dir, entry, vendor):
    return Path(bin_dir) / ("%s-%s" % (entry["name"], vendor))


def build_commands(vendor, mojo, bin_dir, target=None):
    """The `mojo build` line of every check entry for `vendor` (IDENTICAL, the vendor's column define)."""
    out = []
    for e in ENTRIES:
        if "source" not in e:
            continue
        cmd = [mojo, "build", "-j", "1", "-D", "MOJOLEARN_NUMERIC_IDENTICAL=1"] + COLUMN_DEFINE[vendor]
        if vendor in HOST_TARGET_CPU:
            cmd += ["--target-cpu", HOST_TARGET_CPU[vendor]]
        if target:
            cmd += ["--target-accelerator", target]
        cmd += ["-I", str(ROOT), str(ROOT / e["source"]), "-o", str(binary(bin_dir, e, vendor))]
        out.append(cmd)
    return out


def _tail(path, n=6, width=300):
    try:
        lines = [l for l in Path(path).read_text(errors="replace").splitlines() if l.strip()]
    except OSError:
        return []
    return [l[:width] for l in lines[-n:]]


def _kill_group(proc):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=2)
            break
        except subprocess.TimeoutExpired:
            continue


#: the markers a probe prints around THIRD-PARTY setup (torch / torchvision import, torch.onnx.export, a published
#: weight download): the smoke timer is paused between them, so the 5 s "does it start" (Andrew, 2026-10-14) times
#: our code only. 0.9.1.dev0+669a8529a4d4 NVIDIA gate (2026-12-02): import-torch-smoke printed its SMOKE_DIGEST at
#: 5.5 s, most of it torch import + export, and real-model-smoke was still downloading squeezenet weights at 5 s;
#: both read STARTED. Our part (interpreter start, binding readback, import mojolearn, import_model, Program.run)
#: still runs on the entry's own timer, so a hang in our import or run still reads STARTED and a crash `failed`.
SETUP_BEGIN = "SMOKE_SETUP_BEGIN"
SETUP_END = "SMOKE_SETUP_END"
#: the bound on one third-party setup span (a cold torch import + export + a ~5 MB weight download on a slow link);
#: past it the row is `failed` with a detail naming the setup, never a pass (our code was never reached)
SETUP_TIMEOUT_S = 300


def start(cmd, log, timeout, env=None, cwd=None, setup_timeout=0, timing=None):
    """(status, rc, seconds): ok / STARTED / failed for one bounded start; the process group is
    killed at the timer. SETUP_TIMEOUT > 0: the timer is paused while the process is between a
    SETUP_BEGIN and a SETUP_END line of its log (third-party setup), each such span bounded by
    SETUP_TIMEOUT; TIMING (a dict) receives setup_seconds and, on that bound, setup_timed_out."""
    t0 = time.time()
    if timeout <= 0:
        return "failed", 124, 0.0
    timing = {} if timing is None else timing
    with open(log, "ab", buffering=0) as stream:
        pos = os.fstat(stream.fileno()).st_size
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                env=env, cwd=cwd)
        if setup_timeout <= 0:
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                rc = None
                _kill_group(proc)
        else:
            began, paused, pending, rc = None, 0.0, b"", None
            while True:
                rc = proc.poll()
                with open(log, "rb") as fh:
                    fh.seek(pos)
                    chunk = fh.read()
                pos += len(chunk)
                lines = (pending + chunk).split(b"\n")
                pending = lines.pop()
                now = time.time()
                for line in lines:
                    if line.startswith(SETUP_BEGIN.encode()) and began is None:
                        began = now
                    elif line.startswith(SETUP_END.encode()) and began is not None:
                        paused, began = paused + (now - began), None
                if rc is not None:
                    break
                in_setup = now - began if began is not None else 0.0
                if in_setup > setup_timeout:
                    timing["setup_timed_out"] = round(in_setup, 2)
                    _kill_group(proc)
                    break
                if now - t0 - paused - in_setup > timeout:
                    _kill_group(proc)
                    break
                time.sleep(0.05)
            if began is not None:
                paused += time.time() - began
            timing["setup_seconds"] = round(paused, 2)
            if timing.get("setup_timed_out") is not None:
                return "failed", 124, round(time.time() - t0, 2)
    seconds = round(time.time() - t0, 2)
    if rc is None:
        return "STARTED", None, seconds
    return ("ok" if rc == 0 else "failed"), rc, seconds


#: the pytest the Python entries run under, in the TARGET venv (the gate's identity venv on a box installs the
#: wheels and numpy only: 0.8.66 run h, 2026-11-07, every pytest entry failed "No module named 'pytest'" on the AMD
#: gate and in the CPU checks). The same pin light-checks.yml uses.
PYTEST_PIN = "pytest==8.3.5"


def ensure_pytest(python, log):
    """Install PYTEST_PIN into PYTHON's environment when `import pytest` fails there; a harness package, never the runtime."""
    probe = subprocess.run([str(python), "-c", "import pytest"], capture_output=True, text=True)
    if probe.returncode == 0:
        return False
    with open(log, "w") as stream:
        done = subprocess.run([str(python), "-m", "pip", "install", "-q", "--no-cache-dir", PYTEST_PIN],
                              stdout=stream, stderr=subprocess.STDOUT, text=True)
    if done.returncode != 0:
        raise RuntimeError("could not install %s into %s (see %s)" % (PYTEST_PIN, python, log))
    return True


#: a compiled GPU check's timer when the entry names none: the first module load on a cold card is most of it
COMPILED_TIMEOUT_S = 120


def has_module(python, module):
    return subprocess.run([str(python), "-c", "import " + module], capture_output=True).returncode == 0


def torch_python_for(python, logs, torch_python=None):
    """The python the torch entries run under. TORCH_PYTHON (`run --torch-python`, what the old gate's check units
    passed: the adapters unit runs first and its scratch venv holds the installed wheel's own `[torch]` extra; the
    gate's identity venv holds the wheels and numpy only, 0.8.66 run i 2026-11-08) is tried first, then PYTHON
    itself when it imports torch, then MOJOLEARN_AUTOGRAD_TORCH_PYTHON; None when no python has torch (the probes
    then print SKIPPED no torch, as before). The old glob for <units>/adapters/**/venv is gone (2026-11-09): that
    venv is a scratch venv outside the evidence folder now. torchvision, which real-model-smoke needs, is
    installed into that venv from the index its torch build came from when missing (the old gate's check units
    installed it once after the adapters unit, so this found it present and installed nothing)."""
    if torch_python and Path(torch_python).is_file() and has_module(torch_python, "torch"):
        chosen = str(torch_python)
    elif has_module(python, "torch"):
        chosen = str(python)
    else:
        candidates = [os.environ.get("MOJOLEARN_AUTOGRAD_TORCH_PYTHON", "")]
        chosen = next((c for c in candidates if c and Path(c).is_file() and has_module(c, "torch")), None)
        if chosen is None:
            return None
    if not has_module(chosen, "torchvision"):
        ensure_torchvision(chosen, Path(logs) / "ensure-torchvision.log")
    return chosen


def wheel_libs(python):
    """The installed wheel's runtime library dirs in PYTHON's venv (site-packages/mojolearn/.libs first, then any
    other mojolearn*/.libs): on Linux they hold the Mojo runtime (libKGENCompilerRTShared.so and the rest,
    bindings/linux/stage_libs.py). PYTHON is not resolved: a venv interpreter is a symlink to the base one."""
    import glob
    site = str(Path(python).absolute().parent.parent / "lib" / "python*" / "site-packages")
    first = sorted(glob.glob(site + "/mojolearn/.libs"))
    return first + [d for d in sorted(glob.glob(site + "/mojolearn*/.libs")) if d not in first]


def compiled_env(python, base=None):
    """The explicit environment of the compiled checks: BASE (default os.environ) with LD_LIBRARY_PATH led by the
    installed wheel's own runtime (wheel_libs of PYTHON), the same runtime the old gate runner's autograd stage gave
    them. The executables name the Mojo runtime by RUNPATH into the pixi env of the checkout that built them, and
    tools/gate_autograd_artifacts.py reuses an executable built under another checkout when its inputs are
    unchanged: 0.8.66 run t (freeze 43b5f7c320e0, AMD gate) ran the binaries built at bc4ecd4518a9, whose RUNPATH
    /root/release-gate/src/bc4ecd4518a9/.pixi/envs/default/lib is not on that box, and every compiled check exited
    127 "libKGENCompilerRTShared.so: cannot open shared object file" (run j, the build checkout's own box, found it
    by RUNPATH). LD_LIBRARY_PATH is searched before RUNPATH, so the wheel's runtime is the one loaded wherever the
    executable was built. macOS (no LD_LIBRARY_PATH) is BASE unchanged."""
    env = dict(os.environ if base is None else base)
    libs = wheel_libs(python) if sys.platform.startswith("linux") else []
    if libs:
        env["LD_LIBRARY_PATH"] = ":".join(libs + [p for p in env.get("LD_LIBRARY_PATH", "").split(":")
                                                  if p and p not in libs])
    return env


def read_torch_env(path):
    """(python, overrides) from a tools/adapter_gate.py TORCH_ENV file ({"python", "env"}), (None, {}) without one."""
    if not path:
        return None, {}
    doc = json.loads(Path(path).read_text())
    return doc.get("python"), dict(doc.get("env") or {})


def ensure_torchvision(python, log):
    """torchvision from the same index as the installed torch build (+rocmX.Y / +cuXYZ local tags name it)."""
    probe = subprocess.run([str(python), "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    local = probe.stdout.strip().split("+", 1)[1] if "+" in probe.stdout else ""
    index = ["--index-url", "https://download.pytorch.org/whl/" + local] if local and not local.startswith("cpu") else []
    with open(log, "w") as stream:
        subprocess.run([str(python), "-m", "pip", "install", "-q", "--no-cache-dir", *index, "torchvision"],
                       stdout=stream, stderr=subprocess.STDOUT, text=True)
    return has_module(python, "torchvision")


def run(vendor, bin_dir, python, out, timeout=TIMEOUT_S, *, entries=None, source_package=None, deadline=None,
        torch_python=None, torch_env=None):
    """Start every selected entry once. TORCH_ENV (`run --torch-env`, a tools/adapter_gate.py TORCH_ENV file): the
    interpreter the adapters smoke ran torch under and the variables it ran with beyond this process's own; the
    torch entries that run under that interpreter get them (on AMD torch/lib first in LD_LIBRARY_PATH: without
    it the ROCm torch import failed under mojolearn-first, 0.8.66 run t). Its python stands in for TORCH_PYTHON
    when none is given. The compiled checks run with compiled_env (the wheel's own Mojo runtime), never with
    whatever LD_LIBRARY_PATH this process inherited alone."""
    pool = [e for e in ENTRIES if vendor != "cpu" or "source" not in e]
    if vendor == "cpu" and entries is not None and set(entries) - {e["name"] for e in pool}:
        raise ValueError("compiled device checks need a GPU: %s" % sorted(set(entries) - {e["name"] for e in pool}))
    selected = list(pool) if entries is None else [e for e in pool if e["name"] in entries]
    unknown = set(entries or ()) - {e["name"] for e in ENTRIES}
    if unknown or not selected:
        raise ValueError("empty or unknown smoke selection: %s" % sorted(unknown))
    logs = Path(out).resolve().with_suffix("")
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "tmp").mkdir(exist_ok=True)
    env_python, torch_overrides = read_torch_env(torch_env)
    torch_python = (torch_python_for(python, logs, torch_python or env_python) if any(e.get("torch") for e in selected)
                    else None)

    def python_of(e):
        return torch_python if e.get("torch") and torch_python else python
    # pytest in EVERY interpreter a pytest entry runs under: the torch entries run under the adapters venv, not the
    # identity venv (0.8.66 run t AMD gate: autograd-public "No module named 'pytest'" under the adapters venv)
    for i, py in enumerate(dict.fromkeys(str(python_of(e)) for e in selected if "pytest" in e)):
        ensure_pytest(py, logs / ("ensure-pytest.log" if i == 0 else "ensure-pytest-%d.log" % i))
    base_env = dict(os.environ)
    exe_env = compiled_env(python, base_env)
    rows = []
    for e in selected:
        log = logs / ("%s-%s.log" % (e["name"], vendor))
        # an entry's own timer replaces the caller's; a compiled GPU check gets COMPILED_TIMEOUT_S (0.8.66 run i,
        # 2026-11-08: four of them read STARTED at the 5 s default on gfx942, their first HIP module load alone
        # takes longer; the other compiled checks finished under 1 s. Slow is not broken; the digest is the judge.)
        entry_timeout = e.get("timeout_s", COMPILED_TIMEOUT_S if "source" in e else timeout)
        row = {"name": e["name"], "vendor": vendor, "what": e["what"], "timeout_s": entry_timeout, "log": str(log)}
        if "source" in e:
            exe = binary(bin_dir, e, vendor).resolve()
            if not exe.is_file():
                row.update(status="not built", detail="no %s (tools/autograd_smoke.py build-commands)" % exe)
                rows.append(row)
                continue
            cmd = [str(exe)]
            env = dict(exe_env)
        else:
            binding_report = log.with_suffix(".binding.json")
            junit = log.with_suffix(".xml")
            # Stale reports must not turn an incomplete new process into a pass.
            binding_report.unlink(missing_ok=True)
            junit.unlink(missing_ok=True)
            entry_python = python_of(e)
            cmd = [entry_python, "-I", str(Path(__file__).resolve()), "entry", e["name"], "--vendor", vendor,
                   "--binding-report", str(binding_report), "--junit", str(junit)]
            if source_package:
                cmd += ["--source-package", str(Path(source_package).resolve())]
            env = dict(base_env)
            if e.get("torch") and torch_overrides and env_python and str(entry_python) == str(env_python):
                # the adapters smoke's torch environment (tools/adapter_gate.py framework_env), for its interpreter
                for k, v in torch_overrides.items():
                    if v is None:
                        env.pop(k, None)
                    else:
                        env[k] = str(v)
            env["MOJOLEARN_AUTOGRAD_SMOKE_OUT"] = str(logs / ("fit-digests-%s.json" % vendor))
            env.pop("PYTHONPATH", None)
            env.pop("MOJOLEARN_VENDOR_FORCE", None)
            env.pop("MOJOLEARN_VENDOR", None)
            if vendor != "metal":
                env["MOJOLEARN_VENDOR"] = BINDING_VENDOR[vendor]
            env.update(MOJOLEARN_NUMERIC_MODE="identical", TMPDIR=str(logs / "tmp"))
            if e.get("torch") and "pytest" in e and not has_module(entry_python, "torchvision"):
                # the same filter the gates use with adapters off: the torchvision guide test is deselected,
                # never left to read PARTIAL (the old gate runner's TORCH_INTEROP_TESTS)
                env.setdefault("MOJOLEARN_GATE_DESELECT_K", "not test_guide_import_pretrained")
            row["python"] = entry_python
            row.update(binding_report=str(binding_report))
            if "pytest" in e:
                row["junit"] = str(junit)
        offset = log.stat().st_size if log.exists() else 0
        remaining = max(0, deadline - 2 - time.time()) if deadline else None
        limit = min(entry_timeout, remaining) if deadline else entry_timeout
        # third-party setup (torch import, export, weight download) is off the timer, bounded on its own and by
        # the caller's deadline (SETUP_BEGIN above)
        setup = (min(SETUP_TIMEOUT_S, max(0, remaining - limit)) if deadline else SETUP_TIMEOUT_S) if e.get("setup") else 0
        timing = {}
        status, rc, seconds = start(cmd, log, limit, env=env, cwd=str(ROOT), setup_timeout=setup, timing=timing)
        row.update(command=cmd, status=status, rc=rc, seconds=seconds)
        if e.get("setup"):
            row.update(setup_timeout_s=setup, setup_seconds=timing.get("setup_seconds"))
            if timing.get("setup_timed_out") is not None:
                row["detail"] = ("third-party setup (torch import, export, weight download) still running after %s s; "
                                 "our code was not reached, no verdict" % timing["setup_timed_out"])
        if status == "ok":
            try:
                if "source" not in e:
                    row["binding"] = json.loads(binding_report.read_text())
                if "probe" in e:
                    result = _probe_status(log, offset)
                    if result:
                        status, row["detail"] = result
                elif "pytest" in e:
                    status, row["tests"] = pytest_result(junit)
                elif e["name"] == "autograd-mlp-identity":
                    row["identity"] = check_mlp_digests(log, offset)
            except (OSError, ValueError, ET.ParseError, IndexError) as exc:
                status, row["detail"] = "failed", str(exc)
            row["status"] = status
        if status == "failed":
            row["tail"] = _tail(log)
        rows.append(row)
        print("AUTOGRAD-SMOKE vendor=%s entry=%s status=%s seconds=%s" % (vendor, e["name"], status, seconds),
              flush=True)
    doc = {"schema": "mojolearn-autograd-smoke/1", "vendor": vendor, "rows": rows,
           "coverage": "full registry" if entries is None else "selected entries",
           "package_scope": "source" if source_package else "installed",
           "source_package": str(Path(source_package).resolve()) if source_package else None,
           "counts": {s: sum(1 for r in rows if r["status"] == s) for s in sorted({r["status"] for r in rows})}}
    tmp = str(out) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    os.replace(tmp, out)
    bad = [r for r in rows if r["status"] in ("failed", "not built")
           or ("junit" in r and r["status"] in ("SKIPPED", "PARTIAL"))]
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-commands", help="print the check binaries' build lines (never builds)")
    b.add_argument("--vendor", required=True, choices=VENDORS)
    b.add_argument("--mojo", default="mojo")
    b.add_argument("--bin-dir", required=True)
    b.add_argument("--target-accelerator", default=None, help="e.g. sm_89 or gfx942 for a cross build")
    r = sub.add_parser("run", help="start every entry once with its 5 s timer")
    r.add_argument("--vendor", required=True, choices=RUN_VENDORS)
    r.add_argument("--bin-dir", required=True)
    r.add_argument("--python", default=sys.executable)
    r.add_argument("--out", required=True)
    r.add_argument("--timeout", type=float, default=TIMEOUT_S)
    r.add_argument("--entries", help="comma-separated subset; omitted means the whole registry")
    r.add_argument("--source-package", help="explicit source package parent (e.g. repo/python); default: installed")
    r.add_argument("--torch-python", default=None,
                   help="the interpreter the torch entries run under when it imports torch (the adapters venv)")
    r.add_argument("--torch-env", default=None,
                   help="tools/adapter_gate.py TORCH_ENV file: the torch interpreter and its environment overrides")
    sub.add_parser("list", help="the entries, one line each")
    pr = sub.add_parser("probe", help="one installed-bindings probe (what the probe entries start)")
    pr.add_argument("kind", choices=sorted(PROBES))
    child = sub.add_parser("entry", help="internal isolated Python entry with compiled-binding readback")
    child.add_argument("name", choices=[e["name"] for e in ENTRIES if "source" not in e])
    child.add_argument("--vendor", choices=RUN_VENDORS, required=True)
    child.add_argument("--binding-report", required=True)
    child.add_argument("--junit", required=True)
    child.add_argument("--source-package")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for e in ENTRIES:
            print("%-26s %s" % (e["name"], e.get("source") or e.get("pytest") or "probe " + e["probe"]))
        return 0
    if a.cmd == "probe":
        return PROBES[a.kind]()
    if a.cmd == "entry":
        entry = next(e for e in ENTRIES if e["name"] == a.name)
        return python_entry(entry, a.vendor, a.binding_report, a.junit, a.source_package)
    if a.cmd == "build-commands":
        for cmd in build_commands(a.vendor, a.mojo, a.bin_dir, a.target_accelerator):
            print(" ".join(cmd))
        return 0
    return run(a.vendor, a.bin_dir, a.python, a.out, a.timeout,
               entries=a.entries.split(",") if a.entries is not None else None, source_package=a.source_package,
               torch_python=a.torch_python, torch_env=a.torch_env)


if __name__ == "__main__":
    sys.exit(main())
