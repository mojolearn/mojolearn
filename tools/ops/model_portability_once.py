#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE SAVED-MODEL PORTABILITY TEST (a model trained and saved on one vendor's GPU, loaded on another vendor's).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/model-portability.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier.
# ============================================================================================================
"""THE SAVED-MODEL PORTABILITY TEST'S STAGES, COMPARE AND RECORD (lane w901, 2026-12-25). Started by
tools/ops/model_portability_once.sh, which prepares the package; procedure: docs/verification/MODEL_PORTABILITY_ONCE.md.

The claim: a model trained and saved on an NVIDIA GPU is carried to an Apple Mac, loaded there, and its inference
results are bitwise identical. The models are made, trained, saved, loaded and run through the public Python package;
every digest of an output is the library's own (`mojolearn.digest`). This file makes the fixed inputs (small integers
over a power of two, exact in float32), hashes files, and says whether the digests are the same.

    model_portability_once.py stage --stage save|load|tamper --device D --commit C --out DIR [--from SAVE_DIR]
            --package wheels|installed|checkout [--package-files F] [--imported ONNX] [--rehearsal] [--workers N]
            [--timeout S]
        one machine's stage; writes DIR/<stage>.json, DIR/files/ (save: the model files), DIR/outputs/, DIR/logs/
          save    every model made, trained and saved with its public save; the trained model's inference
          load    every carried file's sha256 checked, the file loaded in a process that never trained, the same
                  inference; and, in processes of their own that never see the file, every model trained from scratch
                  on this device, the same inference
          tamper  THE FAULT ARM: one byte of one weight of a COPY of each carried file flipped, the copy loaded, the
                  same inference (a refusal by the library is the expected answer and is recorded)
        One model, resnet18_imported, is not trained but imported with its published weights from an ONNX file
        (--imported; default IMPORTED), whose sha256 is pinned here: "trained from scratch" is, for it, imported again.
        A unit whose model did not run on the device's vendor in `identical` mode, as the model itself reports it, is an
        error and the stage fails: a GPU request served on the CPU never passes as the GPU's
    model_portability_once.py compare --commit C --source D --target D --save DIR --load DIR [--tampered DIR]
            [--tamper-digest] [--rehearsal] --out FILE
        the rules (`judge`) over the stages' documents; exit 0 PASS, 1 FAIL. --load may be a tamper stage's directory:
        it must then FAIL. --tamper-digest moves the last hex digit of one loaded output's digest: it must then FAIL
    model_portability_once.py record --verdict FILE --commit C
        copies a PASSING NVIDIA -> Apple verdict to docs/verification/model-portability.json (refused otherwise)

PARALLEL PLAN: a stage's units (one model of one part) are independent processes, run side by side, as many at once as
there are units, limited by the cores this process may use and by the machine's memory over the memory of one unit
(MB_PER_WORKER, or the largest peak the carried save stage measured when that is more); the library
spreads each unit's own work over the cores and the GPU. One probe process runs before them, alone: it refuses a wrong
device at once and leaves a packed GPU library unpacked. Each unit's peak memory and seconds, and the stage's busy
cores of the allocation, are in its document. The compare is a few string compares."""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "docs" / "verification" / "model-portability.json"
CONSTANTS = ROOT / "python_capi" / "mojolearn_capi" / "_generated_constants.py"
STAGE_FORMAT = "mojolearn-model-portability-stage/1"
FORMAT = "mojolearn-model-portability/1"
#: each device and the vendor word its library reports (runtime_report's "vendor")
DEVICES = {"cpu": "cpu", "nvidia": "cuda", "amd": "hip", "apple": "metal"}
#: the pair the paper claims: the only one `record` writes
CLAIM = ("nvidia", "apple")
#: a stage's parts, each run once per model
PARTS = {"save": ("save",), "load": ("load", "scratch"), "tamper": ("tamper",)}
#: host memory planned for one unit before any was measured: an estimate, about twice the 1,800 MB the import of this
#: ResNet-18 was planned at (tests/custom_models/cases.json before 827410d518). Every stage records each unit's peak, and
#: the load and tamper stages plan with the save stage's largest when it is more (`mb_per_worker`)
MB_PER_WORKER = 4096
TIMEOUT = 1800
#: the pretrained network of the 2026-10-20 run: torchvision's ResNet-18 with its published ImageNet weights, as the
#: dataset store's prepared ONNX file (key models/custom_models/resnet18.onnx, put here and on a box by
#: tools/dataset_store.sh) and that file's pinned sha256 (bench/results/dataset_store/manifest.tsv)
IMPORTED = Path.home() / ".cache" / "mojolearn-evidence" / "custom_models" / "resnet18.onnx"
IMPORTED_SHA256 = "782a314d100c49b9edf797c72d334d35e249a9b014bb6fd227d079d00147e264"


def die(text):
    print("model_portability_once: " + text, file=sys.stderr)
    sys.exit(2)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- the models (public names only)


def _ints(np, shape, salt, modulus):
    """Fixed integers in [0, modulus): the same on every machine (int64 arithmetic, no random generator)."""
    k = np.arange(int(np.prod(shape)), dtype=np.int64)
    return ((31 * k * k + salt * k + 7) % modulus).reshape(shape)


def _values(np, shape, salt):
    """Fixed float32 values: integers in [-128, 128] over 64, each exact in float32."""
    return ((_ints(np, shape, salt, 257) - 128) / 64.0).astype(np.float32)


def _count(what, got, want):
    if int(got) != want:
        raise RuntimeError("%s holds %d parameters, not %d: it is not the model the record names" % (what, got, want))


def resnet18_make(ml, np):
    """ResNet-18 (He et al. 2015) as torchvision's resnet18(num_classes=10), layer for layer, for 3 x 32 x 32 images.
    Its stem's MaxPool2d(3, stride=2, padding=1), which pads with minus infinity, is a zero padding of 1 and a pool
    without padding (`Sequential.max_pool2d` has no padding): the same values, because what is padded is the output of
    the stem's ReLU, which is never below zero, and every window holds at least one of its values."""
    model = (ml.Sequential(input_shape=(3, 32, 32))
             .conv2d(64, 7, stride=2, padding=3, bias=False).batch_norm2d(64).relu()
             .zero_pad2d(1).max_pool2d(3, stride=2))
    channels = 64
    for width, first_stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
        for stride in (first_stride, 1):
            body = (ml.Sequential().conv2d(width, 3, stride=stride, padding=1, bias=False).batch_norm2d(width).relu()
                    .conv2d(width, 3, stride=1, padding=1, bias=False).batch_norm2d(width))
            shortcut = None
            if stride != 1 or channels != width:
                shortcut = ml.Sequential().conv2d(width, 1, stride=stride, bias=False).batch_norm2d(width)
            model.residual_block(body, shortcut)
            model.relu()
            channels = width
    model.adaptive_avg_pool2d(1).flatten().linear(10)
    model.configure(ml.nn.CrossEntropyLoss(), ml.optim.SGD(lr=0.01, momentum=0.9))
    # 20 images, two of each of the 10 classes, in batches of 10 for 2 epochs: 4 steps
    model.fit(_values(np, (20, 3, 32, 32), 3), np.arange(20, dtype=np.int64) % 10, epochs=2, batch_size=10,
              shuffle=False, seed=0)
    # torchvision's resnet18 has 11,689,512 parameters with 1000 classes; 990 classes fewer of 512 weights and a bias
    _count("ResNet-18", sum(a.size for a in model.parameters()), 11689512 - 990 * 513)
    return model


def resnet18_infer(ml, np, model):
    x = _values(np, (4, 3, 32, 32), 11)
    return {"predict_proba": model.predict_proba(x), "logits": model.eval().forward(x)}


def logistic_make(ml, np):
    x = _values(np, (200, 8), 5)
    y = (x[:, 0] + x[:, 3] > x[:, 5]).astype(np.int32)
    return ml.LogisticRegression(C=1.0, max_iter=20).fit(x, y)


def logistic_infer(ml, np, model):
    x = _values(np, (32, 8), 13)
    return {"predict_proba": model.predict_proba(x), "decision_function": model.decision_function(x)}


def transformer_make(ml, np):
    """The causal transformer of the joint AMD + NVIDIA test (docs/verification/CROSS_VENDOR_ONCE.md), its sizes and
    starting parameters (src/core/multi_gpu_evidence.mojo), trained here in one process on one device."""
    shape = ml.LanguageModelConfig(batch=2, length=8, d_model=16, n_heads=4, n_kv=2, head_dim=4, intermediate=32,
                                   n_layers=2, vocab_size=32)
    n = int(shape.n_total)
    _count("the causal transformer", n, 5696)
    start = (((np.arange(n, dtype=np.int64) * 37 + 11) % 17 - 8) / 256.0).astype(np.float32)
    trainer = ml.LanguageModelTrainer(start, shape=shape, lr=0.01,
                                      data_schedule={"corpus": "mojolearn-model-portability", "planned_steps": 4})
    trainer.train_steps(_ints(np, (4, 2, 9), 3, 32).astype(np.int32))
    return trainer


def transformer_infer(ml, np, model):
    return {"logits": model.logits(_ints(np, (2, 8), 11, 32).astype(np.int32))}


#: the sessions of loaded programs, open for the life of the unit's process (a program runs in its session)
_SESSIONS = []


def imported_make(ml, np, onnx):
    return ml.import_model(str(onnx))


def imported_load(ml, path):
    session = ml.ops.Session()
    _SESSIONS.append(session)
    return session.load_program(path)


def imported_infer(ml, np, model):
    logits = model.run(_values(np, (1, 3, 224, 224), 11))
    if tuple(np.shape(logits)) != (1, 1000):
        raise RuntimeError("the imported ResNet-18 answers %s, not (1, 1000): it is not the model the record names"
                           % (tuple(np.shape(logits)),))
    return {"logits": logits}


def imported_weights(ml, np, onnx):
    """The convolution and matrix weights of the ONNX file, one flat float32 array each, read by the library's own
    reader (a loaded program has no public weights; its file holds these)."""
    graph = ml.importers.onnx.read(str(onnx))
    at = [t["data"] for t in graph.initializers.values() if t["dtype"] == "float32" and len(t["shape"]) >= 2]
    return [np.frombuffer(bytes(graph.data_bytes(d["buffer"], d["start"], d["stop"])), dtype="<f4") for d in at]


#: name -> its class, the carried file's name, what was trained, and its public calls. `weights`: arrays of values that
#: the file holds as weights (the fault arm finds their bytes in the file). `report`: the library writes
#: <file>.verify.json at the save, and mojolearn.verification.model judges the carried file against it. `imported`: made
#: from the ONNX file (which `make` and `weights` then take), not trained
MODELS = {
    "resnet18": {
        "class": "Sequential", "file": "resnet18.ckpt", "report": True,
        "trained": "ResNet-18 (torchvision's layers, 10 classes, 11,181,642 parameters) on 20 images of 3 x 32 x 32: "
                   "cross-entropy, SGD (learning rate 0.01, momentum 0.9), 4 steps of 10 images, seed 0; saved with "
                   "save(path, optimizer=False)",
        "make": resnet18_make, "infer": resnet18_infer,
        "save": lambda model, path: model.save(path, optimizer=False),
        "load": lambda ml, path: ml.Sequential.load(path),
        "weights": lambda ml, np, model, onnx: [np.asarray(model.params_)[-5130:-10]]},   # (the last linear layer)
    "resnet18_imported": {
        "class": "Program", "file": "resnet18_imported.program", "report": True, "imported": True,
        "trained": "ResNet-18 with torchvision's published ImageNet weights (IMAGENET1K_V1), the network of the "
                   "2026-10-20 run: imported from its ONNX file (sha256 " + IMPORTED_SHA256 + ") with import_model, not "
                   "trained here; saved with save(path)",
        "make": imported_make, "infer": imported_infer,
        "save": lambda model, path: model.save(path),
        "load": imported_load, "weights": lambda ml, np, model, onnx: imported_weights(ml, np, onnx)},
    "logistic_regression": {
        "class": "LogisticRegression", "file": "logistic_regression.model", "report": False,
        "trained": "logistic regression on 200 rows of 8 features: C 1.0, at most 20 L-BFGS iterations; saved with "
                   "save(path)",
        "make": logistic_make, "infer": logistic_infer,
        "save": lambda model, path: model.save(path),
        "load": lambda ml, path: ml.LogisticRegression.load(path),
        "weights": lambda ml, np, model, onnx: [np.asarray(model.coef_).ravel()]},
    "causal_transformer": {
        "class": "LanguageModelTrainer", "file": "causal_transformer.json", "report": False,
        "trained": "causal transformer language model (2 blocks, width 16, 4 heads over 2 key/value heads, vocabulary "
                   "32, 5,696 parameters): AdamW (learning rate 0.01), 4 steps of 2 sequences of 8 tokens; saved with "
                   "save(path)",
        "make": transformer_make, "infer": transformer_infer,
        "save": lambda model, path: model.save(path),
        "load": lambda ml, path: ml.LanguageModelTrainer.load(path),
        "weights": lambda ml, np, model, onnx: [np.asarray(model.parameters_)[-512:]]},   # (the output head)
}


# ---------------------------------------------------------------- one unit (a process of its own)


def _package(checkout):
    """(the public package, numpy): the installed `mojolearn`, or this checkout's adapter over MOJOLEARN_LIB_DIR."""
    import numpy as np
    if checkout:
        sys.path.insert(0, str(ROOT / "python_capi"))
        import mojolearn_capi as ml
    else:
        import mojolearn as ml
    return ml, np


def _described(ml, np, outputs, stem):
    """{output: shape, dtype, the library's digest, and the sha256 of its bytes written to a file}."""
    rows = {}
    for name, value in outputs.items():
        a = np.ascontiguousarray(value)
        if not np.isfinite(a).all() or a.min() == a.max():
            raise RuntimeError("the output %s holds a value that is not finite, or one value only" % name)
        path = "%s-%s.bin" % (stem, name)
        a.tofile(path)
        # (digest takes arrays of one or two axes: a (batch, length, vocabulary) answer goes as rows of its last axis)
        rows[name] = {"shape": list(a.shape), "dtype": a.dtype.str,
                      "digest": ml.digest(a if a.ndim <= 2 else a.reshape(-1, a.shape[-1])), "sha256": sha256_of(path)}
    return rows


def flip_weight_byte(np, data, arrays):
    """(a copy of the file's bytes with one bit of one weight's most significant byte flipped, where). The weight is
    found by the bytes of 8 neighbouring values of the first of `arrays` (flat weight arrays) that the file holds,
    float32 or float64, raw or as hex text: the file's format is not read. The flipped bit is an exponent bit, so the
    weight changes by a power of two."""
    for weights in arrays:
        span = min(8, weights.size)
        at = int(np.argmax(np.abs(weights[:weights.size - span + 1])))
        window = weights[at:at + span]
        for dtype in ("<f4", "<f8"):
            raw = window.astype(dtype).tobytes()
            size = len(raw) // span
            found = data.find(raw)
            if found >= 0:
                place, out = found + size - 1, bytearray(data)
                out[place] ^= 1
                return bytes(out), "byte %d (a raw %s weight)" % (place, dtype)
            found = data.find(raw.hex().encode())
            if found >= 0:
                place, out = found + 2 * (size - 1), bytearray(data)
                out[place:place + 2] = b"%02x" % (int(data[place:place + 2], 16) ^ 1)
                return bytes(out), "byte %d (a %s weight as hex text)" % (place, dtype)
    raise RuntimeError("the file does not hold the loaded model's weights as float32 or float64 bytes or hex text: "
                       "the fault arm cannot flip one")


def ran_on(model, device):
    """The vendor the model ran on, read from the model itself; refused when it is not the stage's device's, or when
    the model did not run in `identical` mode (a GPU request served on the CPU is an error, never the GPU's answer)."""
    vendor, mode = model.vendor_used(), model.numeric_mode_used()
    if vendor != DEVICES[device] or mode != "identical":
        raise RuntimeError("the model ran on %s in %s mode, not on %s (%s) in identical mode"
                           % (vendor, mode, device, DEVICES[device]))
    return vendor


def run_unit(part, name, out, source, expect, checkout, device, onnx):
    """One model of one part; the row the stage's document holds."""
    spec = MODELS[name]
    ml, np = _package(checkout)
    row = {}
    stem = str(out / "outputs" / ("%s-%s" % (part, name)))
    if part in ("save", "scratch"):
        model = spec["make"](ml, np, onnx) if spec.get("imported") else spec["make"](ml, np)
        row["ran_on"] = ran_on(model, device)
        if part == "save":
            path = out / "files" / spec["file"]
            spec["save"](model, str(path))
            row.update(file=spec["file"], file_bytes=path.stat().st_size, file_sha256=sha256_of(path))
            if spec["report"] and not Path(str(path) + ".verify.json").is_file():
                raise RuntimeError("the save wrote no %s.verify.json beside the model" % spec["file"])
    else:
        path = source / "files" / spec["file"]
        got = sha256_of(path)
        row.update(file=spec["file"], file_bytes=path.stat().st_size, file_sha256=got)
        if got != expect:
            raise RuntimeError("the carried file's sha256 is %s, the source machine's is %s: not loaded" % (got, expect))
        model = spec["load"](ml, str(path))
        row["ran_on"] = ran_on(model, device)
        if part == "tamper":
            data, where = flip_weight_byte(np, path.read_bytes(), spec["weights"](ml, np, model, onnx))
            path = out / "files" / spec["file"]
            path.write_bytes(data)
            row.update(file_sha256=sha256_of(path), flipped=where)
            try:
                model = spec["load"](ml, str(path))
            except Exception as e:   # the library's own refusal, in its words
                row["refused"] = "%s: %s" % (type(e).__name__, " ".join(str(e).split())[:600])
                return row
        elif spec["report"]:
            # the library's own judgement of the carried file: its report of the save, run again here
            judged = ml.verification.model(str(path))
            row["report"] = {"verdict": judged["comparison"]["verdict"], "notes": judged["comparison"]["notes"]}
    row["outputs"] = _described(ml, np, spec["infer"](ml, np, model), stem)
    return row


def unit_main(a):
    """The process of one unit (`unit`) or of the probe: writes its JSON, exit 0 when the unit gave its row."""
    import resource
    began, row = time.time(), {}
    try:
        if a.part == "probe":
            ml, _np = _package(a.checkout)
            row["library"] = {k: v for k, v in ml.runtime_report().items()
                              if k in ("version", "vendor", "numeric_mode", "gpu_arch", "library", "schema_hash")}
        else:
            row = run_unit(a.part, a.model, Path(a.out), Path(a.source) if a.source else None, a.expect, a.checkout,
                           a.device, Path(a.imported))
    except Exception as e:
        traceback.print_exc()
        row["error"] = "%s: %s" % (type(e).__name__, " ".join(str(e).split())[:1200])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row["seconds"] = round(time.time() - began, 2)
    row["peak_mb"] = int(peak / (1 << 20 if sys.platform == "darwin" else 1 << 10))
    Path(a.json).write_text(json.dumps(row, indent=1, sort_keys=True) + "\n")
    return 1 if "error" in row else 0


# ---------------------------------------------------------------- one machine's stage


def _said(*command):
    """A program's standard output, or "" (no such program, or it failed)."""
    try:
        r = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def machine(device):
    """What ran: recorded, never judged."""
    gpu = driver = "none"
    if device == "nvidia":
        line = (_said("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").splitlines() or [","])[0]
        gpu, _, driver = (w.strip() for w in line.partition(","))
    elif device == "amd":
        found = re.search(r"Card [Ss]eries:\s*(.+)", _said("rocm-smi", "--showproductname"))
        version = Path("/sys/module/amdgpu/version")
        gpu, driver = found.group(1).strip() if found else "", version.read_text().strip() if version.is_file() else ""
    elif device == "apple":
        found = re.search(r"Chipset Model:\s*(.+)", _said("system_profiler", "SPDisplaysDataType"))
        gpu, driver = found.group(1).strip() if found else "", "Metal, macOS " + platform.mac_ver()[0]
    if sys.platform == "darwin":
        system, cpu = "macOS " + platform.mac_ver()[0], _said("sysctl", "-n", "machdep.cpu.brand_string")
    else:
        info = Path("/proc/cpuinfo")
        found = re.search(r"^model name\s*:\s*(.+)$", info.read_text() if info.is_file() else "", re.M)
        system, cpu = platform.platform(), found.group(1).strip() if found else platform.machine()
    return {"gpu": gpu or "unknown", "driver": driver or "unknown", "os": system, "cpu": cpu or "unknown",
            "host": platform.node(), "python": platform.python_version()}


def cores():
    if hasattr(os, "sched_getaffinity"):
        n = len(os.sched_getaffinity(0))
    else:
        n = os.cpu_count() or 1
    limit = Path("/sys/fs/cgroup/cpu.max")   # (a rented box's allocation, not the host's processors)
    if limit.is_file():
        quota, _, period = limit.read_text().strip().partition(" ")
        if quota.isdigit() and period.isdigit():
            n = min(n, max(1, int(quota) // int(period)))
    return n


def memory_mb():
    n = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    limit = Path("/sys/fs/cgroup/memory.max")
    if limit.is_file() and limit.read_text().strip().isdigit():
        n = min(n, int(limit.read_text()))
    return n >> 20


def schema_of_tree():
    found = re.search(r"^SCHEMA_HASH = (-?\d+)$", CONSTANTS.read_text(), re.M)
    if not found:
        die("%s states no SCHEMA_HASH" % CONSTANTS)
    return found.group(1)


def mb_per_worker(save):
    """The host memory planned for one unit: MB_PER_WORKER, or the largest peak the save stage's document measured when
    that is more (`save` {}: this is the save stage)."""
    measured = [r.get("peak_mb") or 0 for r in (save.get("parts") or {}).get("save", {}).values()]
    return max([MB_PER_WORKER] + measured)


def read_doc(directory, stages):
    """The one stage document of a stage's directory, of one of `stages`."""
    found = [Path(directory) / (s + ".json") for s in stages if (Path(directory) / (s + ".json")).is_file()]
    if len(found) != 1:
        die("%s holds %d of %s: give one stage's directory" % (directory, len(found),
                                                             ", ".join(s + ".json" for s in stages)))
    doc = json.loads(found[0].read_text())
    if doc.get("format") != STAGE_FORMAT or doc.get("stage") not in stages:
        die("%s is not this test's %s document" % (found[0], " or ".join(stages)))
    return doc


def stage_main(a):
    out = Path(a.out).resolve()
    carried, save = {}, {}
    if a.stage != "save":
        if not a.source:
            die("the %s stage takes --from, the save stage's directory as it was carried here" % a.stage)
        save = read_doc(a.source, ("save",))
        if save["commit"] != a.commit:
            die("the carried save.json is of commit %s, not %s" % (save["commit"], a.commit))
        carried = {n: r.get("file_sha256") for n, r in save["parts"]["save"].items()}
        if Path(a.source).resolve() == out:
            die("--out is the save stage's own directory: give the %s stage its own" % a.stage)
    onnx = Path(a.imported).resolve()
    if not onnx.is_file():
        die("no %s: the ONNX file of resnet18_imported (tools/dataset_store.sh, key models/custom_models/resnet18.onnx; "
            "--imported names another place)" % onnx)
    if sha256_of(onnx) != IMPORTED_SHA256:
        die("%s is not the pinned file (its sha256 is not %s)" % (onnx, IMPORTED_SHA256))
    for d in ("files", "outputs", "logs", "units"):
        (out / d).mkdir(parents=True, exist_ok=True)
        for old in (out / d).iterdir():   # (nothing of an earlier attempt is read as this one's)
            old.unlink()
    for s in PARTS:
        (out / (s + ".json")).unlink(missing_ok=True)
    # every variable that names a library, a mode or a directory is this stage's, none the caller's: the package
    # chooses the GPU's library as on a user's machine, and the CPU library is named
    keep = ("MOJOLEARN_LIB_DIR", "MOJOLEARN_RUNTIME_LIB_DIR") if a.package == "checkout" else ()
    env = {k: v for k, v in os.environ.items() if not k.startswith("MOJOLEARN_") or k in keep}
    if a.device == "cpu":
        env["MOJOLEARN_LIB_NAME"] = "mojolearn_core"
    elif a.package == "checkout" and os.environ.get("MOJOLEARN_LIB_NAME"):
        env["MOJOLEARN_LIB_NAME"] = os.environ["MOJOLEARN_LIB_NAME"]   # (a build directory without the selector)
    base = [sys.executable] + (["-I"] if a.package != "checkout" else []) + [str(Path(__file__).resolve()), "unit",
                                                                            "--out", str(out), "--device", a.device,
                                                                            "--imported", str(onnx)]
    if a.package == "checkout":
        base.append("--checkout")

    def run(unit):
        part, name = unit
        stem = part + ("-" + name if name else "")
        answer, log = out / "units" / (stem + ".json"), out / "logs" / (stem + ".log")
        command = base + ["--part", part, "--json", str(answer)]
        if name:
            command += ["--model", name]
        if part in ("load", "tamper"):
            if not carried.get(name):
                return {"error": "the save stage left no file of this model (its row in save.json says why)"}
            command += ["--from", str(Path(a.source).resolve()), "--expect", carried[name]]
        with open(log, "w") as f:
            try:
                rc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env=env,
                                    cwd=str(out), timeout=a.timeout).returncode
            except subprocess.TimeoutExpired:
                return {"error": "stopped after %d seconds (logs/%s.log)" % (a.timeout, stem)}
        if answer.is_file():
            row = json.loads(answer.read_text())
            if rc and "error" not in row:
                row["error"] = "the process gave its answer and then ended with status %d (logs/%s.log)" % (rc, stem)
            return row
        return {"error": "the process ended with status %d and no answer (logs/%s.log)" % (rc, stem)}

    probe = run(("probe", None))
    library = probe.get("library") or {}
    if "error" in probe:
        die("the package did not load: %s" % probe["error"])
    if library.get("vendor") != DEVICES[a.device] or library.get("numeric_mode") != "identical":
        die("the %s stage takes the %s library in identical mode; the package loaded vendor %r, mode %r"
            % (a.device, DEVICES[a.device], library.get("vendor"), library.get("numeric_mode")))
    if str(library.get("schema_hash")) != schema_of_tree():
        die("the package's schema hash is %s, this commit's is %s: the package is another commit's"
            % (library.get("schema_hash"), schema_of_tree()))
    units = [(part, name) for part in PARTS[a.stage] for name in MODELS]
    per_worker = mb_per_worker(save)
    workers = a.workers or max(1, min(len(units), cores(), memory_mb() // per_worker))
    began, cpu = time.time(), os.times()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run, units))
    took, now = max(time.time() - began, 0.01), os.times()
    busy = (now.children_user - cpu.children_user + now.children_system - cpu.children_system) / took
    doc = {"format": STAGE_FORMAT, "stage": a.stage, "device": a.device, "rehearsal": bool(a.rehearsal),
           "commit": a.commit, "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
           "library": library, "machine": machine(a.device),
           "package": {"from": a.package,
                       "files": Path(a.package_files).read_text().split("\n")[:-1] if a.package_files else []},
           "seconds": round(took, 1), "workers": workers, "mb_per_worker": per_worker, "busy_cores": round(busy, 1),
           "cores": cores(), "parts": {}}
    for (part, name), row in zip(units, rows):
        doc["parts"].setdefault(part, {})[name] = row
    (out / (a.stage + ".json")).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    bad = 0
    for (part, name), row in zip(units, rows):
        said = "error: " + row["error"] if "error" in row else "refused: " + row["refused"] if "refused" in row else "ran"
        bad += "error" in row
        print("%s %s: %s (%s s, peak %s MB)" % (part, name, said, row.get("seconds", "-"), row.get("peak_mb", "-")))
    print("%s on %s (%s): %d of %d units ran; busy cores %.1f of %d; %s"
          % (a.stage, a.device, doc["machine"]["gpu"], len(units) - bad, len(units), busy, cores(),
             out / (a.stage + ".json")))
    return 1 if bad else 0


# ---------------------------------------------------------------- the compare


def _compare_outputs(saved, other, what):
    """The findings of one other run's outputs against the source machine's; [] when every one is equal."""
    found = []
    if sorted(saved) != sorted(other):
        return ["%s gave the outputs %s, the source machine %s" % (what, sorted(other), sorted(saved))]
    for name in sorted(saved):
        for key in ("dtype", "shape", "digest", "sha256"):
            if saved[name].get(key) != other[name].get(key) or not saved[name].get(key):
                found.append("%s: %s's %s is %s, the source machine's %s"
                             % (what, name, key, other[name].get(key), saved[name].get(key)))
    return found


def judge_model(name, save, load, source, target):
    """One model's row of the verdict: its findings, [] when the claim holds for it."""
    tampered = load["stage"] == "tamper"
    s = save["parts"].get("save", {}).get(name)
    t = load["parts"].get("tamper" if tampered else "load", {}).get(name)
    parts = [("the save on the source", s, source), ("the load on the target", t, target)]
    if not tampered:
        again = "the import on the target" if MODELS[name].get("imported") else "the training from scratch on the target"
        parts.append((again, load["parts"].get("scratch", {}).get(name), target))
    found = []
    for what, row, device in parts:
        if row is None:
            found.append("%s has no row" % what)
        elif "error" in row:
            found.append("%s failed: %s" % (what, row["error"]))
        elif "refused" in row:
            found.append("the library refused the file: %s" % row["refused"])
        elif row.get("ran_on") != DEVICES[device]:
            found.append("%s ran on %s, not %s" % (what, row.get("ran_on"), DEVICES[device]))
    s, t = s or {}, t or {}
    if not s.get("file_sha256") or s.get("file_sha256") != t.get("file_sha256") \
            or s.get("file_bytes") != t.get("file_bytes"):
        found.append("the file loaded (sha256 %s, %s bytes) is not the file saved (sha256 %s, %s bytes)"
                     % (t.get("file_sha256"), t.get("file_bytes"), s.get("file_sha256"), s.get("file_bytes")))
    for what, row, _device in parts[1:]:
        if s.get("outputs") and (row or {}).get("outputs"):
            found += _compare_outputs(s["outputs"], row["outputs"], what)
        elif row and "error" not in row and "refused" not in row:
            found.append("%s gave no outputs to compare" % what)
    if MODELS[name]["report"] and not tampered and "error" not in t and (t.get("report") or {}).get("verdict") != "MATCH":
        found.append("the library's own report of the carried file says %s" % json.dumps(t.get("report")))
    row = {"model": name, "class": MODELS[name]["class"], "trained": MODELS[name]["trained"],
           "file": s.get("file"), "file_bytes": s.get("file_bytes"), "file_sha256": s.get("file_sha256"),
           "outputs": {k: v.get("digest") for k, v in (s.get("outputs") or {}).items()},
           "verdict": "DIFFER" if found else "MATCH", "findings": found}
    if tampered:
        # what beyond the changed sha256 saw the flipped weight: a fault arm that nothing in the library sees is weak
        row["caught_by"] = ("the library refused the file" if t.get("refused") else "the outputs differ"
                            if s.get("outputs") and t.get("outputs") and _compare_outputs(s["outputs"], t["outputs"], "")
                            else "nothing")
    return row


def judge(save, load, tampered, commit, source, target, rehearsal):
    """THE RULES over the stages' documents; the verdict's document. Every finding is named; PASS has none:
      1. the documents are of this commit, of the devices asked for, each on its device's own library, in `identical`
         mode, and of the SAME library version and schema;
      2. the two devices are of DIFFERENT vendors (a rehearsal may be of one, says so, and is never recorded);
      3. every model is there and ran in every part, on the device's vendor as the model itself reports it;
      4. the file loaded is the file saved, byte for byte (sha256 and length);
      5. every output of the loaded model equals the source machine's: dtype, shape, the library's digest, the bytes;
      6. and so does every output of the model trained from scratch (the imported one: imported again) on the target;
      7. the library's own report of the carried file (both ResNet-18 rows) says MATCH;
      8. with a tamper stage: the same rules over it FAIL for every model, by the library's refusal or by an output
         that differs, never by the file's sha256 alone."""
    found = []
    docs = [("save", save, source), ("load", load, target)] + ([("tamper", tampered, target)] if tampered else [])
    for what, doc, device in docs:
        if doc["commit"] != commit:
            found.append("the %s stage is of commit %s, not %s" % (what, doc["commit"], commit))
        if doc["device"] != device:
            found.append("the %s stage ran on %s, not %s" % (what, doc["device"], device))
        if doc["library"].get("vendor") != DEVICES[device] or doc["library"].get("numeric_mode") != "identical":
            found.append("the %s stage's library is %s in %s mode, not %s in identical mode"
                         % (what, doc["library"].get("vendor"), doc["library"].get("numeric_mode"), DEVICES[device]))
        for key in ("version", "schema_hash"):
            if not doc["library"].get(key) or doc["library"][key] != save["library"].get(key):
                found.append("the %s stage's library %s is %s, the save stage's %s"
                             % (what, key, doc["library"].get(key), save["library"].get(key)))
        if doc["rehearsal"] and not rehearsal:
            found.append("the %s stage is a rehearsal's" % what)
    if DEVICES[source] == DEVICES[target] and not rehearsal:
        found.append("the source and the target are of one vendor (%s): nothing was carried to another" % source)
    models = [judge_model(name, save, load, source, target) for name in MODELS]
    verdict = {"format": FORMAT, "form": "rehearsal" if rehearsal else "model-portability", "commit": commit,
               "date": load["date"][:10], "source": source, "target": target, "models": models, "findings": found}
    ok = not found and all(m["verdict"] == "MATCH" for m in models)
    if tampered:
        arm = [judge_model(name, save, tampered, source, target) for name in MODELS]
        caught = all(m["verdict"] == "DIFFER" and m["caught_by"] != "nothing" for m in arm)
        verdict["tampered"] = {"verdict": "FAIL" if all(m["verdict"] == "DIFFER" for m in arm) else "PASS",
                               "caught": caught,
                               "models": [{k: m[k] for k in ("model", "verdict", "caught_by", "findings")} for m in arm]}
        if not caught:
            found.append("a flipped weight byte was not caught: %s"
                         % ", ".join(m["model"] for m in arm if m["verdict"] != "DIFFER" or m["caught_by"] == "nothing"))
            ok = False
    verdict["status"] = "PASS" if ok else "FAIL"
    verdict["stages"] = {what: doc for what, doc, _device in docs}
    return verdict


def compare_main(a):
    save, load = read_doc(a.save, ("save",)), read_doc(a.load, ("load", "tamper"))
    tampered = read_doc(a.tampered, ("tamper",)) if a.tampered else None
    if a.tamper_digest:
        part = load["parts"]["load" if load["stage"] == "load" else "tamper"]
        moved = [o for row in part.values() for o in (row.get("outputs") or {}).values()]
        if not moved:
            die("--tamper-digest: the load stage holds no output digest to move")
        last = moved[0]["digest"][-1]
        moved[0]["digest"] = moved[0]["digest"][:-1] + ("0" if last != "0" else "1")
    v = judge(save, load, tampered, a.commit, a.source, a.target, a.rehearsal)
    Path(a.out).write_text(json.dumps(v, indent=1, sort_keys=True) + "\n")
    print("model portability %s -> %s: %s%s" % (a.source, a.target, v["status"],
                                                " (a rehearsal: never the claim)" if a.rehearsal else ""))
    for f in v["findings"]:
        print("  finding " + f)
    for m in v["models"]:
        print("  %s: %s%s" % (m["model"], m["verdict"],
                              " (caught by: %s)" % m["caught_by"] if "caught_by" in m else ""))
        for f in m["findings"]:
            print("    finding " + f)
    for m in (v.get("tampered") or {}).get("models", ()):
        print("  tampered %s: %s, caught by: %s" % (m["model"], m["verdict"], m["caught_by"]))
    return 0 if v["status"] == "PASS" else 1


def record_refusal(v, commit):
    """Why a verdict is not written as the claim's record, or ""."""
    if v.get("format") != FORMAT:
        return "it is not this test's verdict"
    if v.get("form") != "model-portability":
        return "it is a rehearsal's: a rehearsal is never recorded"
    if (v.get("source"), v.get("target")) != CLAIM:
        return "it is %s -> %s; the record is the claim's, %s -> %s" % (v.get("source"), v.get("target"), *CLAIM)
    if v.get("commit") != commit:
        return "it is of commit %s, not %s" % (v.get("commit"), commit)
    if v.get("status") != "PASS":
        return "it says %s: the repository holds passing evidence only" % v.get("status")
    stages = v.get("stages") or {}
    if sorted(stages) != ["load", "save", "tamper"]:
        return "it was judged without the fault arm (compare --tampered)"
    if any(d["package"]["from"] != "wheels" for d in stages.values()):
        return "a stage did not run the installed wheels (--dist or --url)"
    # judged again from the stages it holds: the verdict is theirs, whatever the file states
    if judge(stages["save"], stages["load"], stages["tamper"], commit, *CLAIM, False) != v:
        return "its own stages do not give the verdict it states"
    return ""


def record_main(a):
    v = json.loads(Path(a.verdict).read_text())
    why = record_refusal(v, a.commit)
    if why:
        die("%s is not recorded: %s" % (a.verdict, why))
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_bytes(Path(a.verdict).read_bytes())
    print("%s written (the verdict, unchanged); commit it" % RECORD.relative_to(ROOT))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="The saved-model portability test (one time, on request).")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--stage", choices=sorted(PARTS), required=True)
    s.add_argument("--device", choices=sorted(DEVICES), required=True)
    s.add_argument("--commit", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--from", dest="source")
    s.add_argument("--package", choices=("wheels", "installed", "checkout"), required=True)
    s.add_argument("--package-files")
    s.add_argument("--imported", default=str(IMPORTED))
    s.add_argument("--rehearsal", action="store_true")
    s.add_argument("--workers", type=int, default=0)
    s.add_argument("--timeout", type=int, default=TIMEOUT)
    u = sub.add_parser("unit")   # (one unit's process, started by `stage` only)
    u.add_argument("--part", choices=("probe", "save", "load", "scratch", "tamper"), required=True)
    u.add_argument("--model", choices=sorted(MODELS))
    u.add_argument("--out", required=True)
    u.add_argument("--json", required=True)
    u.add_argument("--from", dest="source")
    u.add_argument("--expect")
    u.add_argument("--checkout", action="store_true")
    u.add_argument("--device", choices=sorted(DEVICES), required=True)
    u.add_argument("--imported", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--commit", required=True)
    c.add_argument("--source", choices=sorted(DEVICES), required=True)
    c.add_argument("--target", choices=sorted(DEVICES), required=True)
    c.add_argument("--save", required=True)
    c.add_argument("--load", required=True)
    c.add_argument("--tampered")
    c.add_argument("--tamper-digest", action="store_true")
    c.add_argument("--rehearsal", action="store_true")
    c.add_argument("--out", required=True)
    r = sub.add_parser("record")
    r.add_argument("--verdict", required=True)
    r.add_argument("--commit", required=True)
    a = p.parse_args(argv)
    return {"stage": stage_main, "unit": unit_main, "compare": compare_main, "record": record_main}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
