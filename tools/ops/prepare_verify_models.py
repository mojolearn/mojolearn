#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PREPARES THE PACKAGED VERIFY MODELS (lane w526, 2026-12-21; Andrew: "can we add this 2 in the next release. these 2
extra models? in our verify that we ship and in the repo.? i think that is a good idea. if it is please do it").

The public verify runs three real pretrained networks from files the package ships (never from a compiled library, never
downloaded: verify is offline and needs no PyTorch): MNIST-12, MobileNet V3 Small (torchvision's IMAGENET1K_V1 weights,
BSD-3-Clause) and BERT-Tiny (google/bert_uncased_L-2_H-128_A-2, Apache-2.0). Their verify tests are
identity.models-catalog.{mnist-12,mobilenet-v3-small,bert-tiny}-run (src/core/schema/verify_lanes.d/G10.json), which read
the file "{models_dir}/<file>" and check its SHA-256 against its catalog entry's pin (src/transformer/model_catalog.json
"package") before importing it. THIS TOOL makes those files once and writes their pins; the orchestrator runs it when a
file is absent or a pin is empty, then commits what it wrote. A TESTING TOOL: never run by the product or by verify.

    python3 tools/ops/prepare_verify_models.py [--models NAME,...] [--work DIR] [--check] [--push] [--revision SHA]

For each model (default all three; NAME is the catalog name: mnist-12, mobilenet_v3_small, bert-tiny):
  1. THE FILE, python_capi/mojolearn_capi/models/<package file>:
     - mnist-12: the committed file (the ONNX model zoo's mnist-12.onnx converted to opset 13); nothing is made.
     - mobilenet_v3_small: THE DATASET STORE'S PREPARED FILE, models/custom_models/mobilenet_v3_small.onnx (pinned in
       bench/results/dataset_store/manifest.tsv, made by tests/custom_models/export_pretrained.py route torchvision on the
       CPU box: torch.onnx.export of torchvision.models.mobilenet_v3_small with the state dict of
       mobilenet_v3_small-047dcff4.pth, eval(), opset_version=17, dynamo=True: opset 18), pulled with
       `sh tools/dataset_store.sh pull`. Without the store it is exported again by the same route from the published
       weights (their SHA-256 pinned) and must give the same bytes.
     - bert-tiny: the Hugging Face repository at its pinned revision (config.json and the weights file, both pinned:
       the revision a 40-hex commit given once with --revision and then read from the catalog, the weights' SHA-256
       written on the first run and required after), exported by
       export_pretrained.py route hf-encoder (transformers.AutoModel, the plain attention, last hidden state and pooled
       output for input_ids and attention_mask, opset_version=17, dynamo=True), with the verify test's own ids and mask
       as the example inputs. When the store holds models/custom_models/bert_tiny.onnx (pinned), that file is used.
     Fixed exporter options, no timestamp in the file: a fresh export is made TWICE and the two must be byte-identical.
     The weights stay float32: every float initializer is float32. BERT's are also unchanged: every float weight of the
     source with 4096 or more values is among the initializers (compared as sorted values, so a weight the exporter
     stored transposed still counts). MobileNet's exporter folds each eval-mode BatchNormalization into its
     convolution (the file has no BatchNormalization node), so its convolution weights are those folded float32
     values; the store's pinned file is that export, and a fresh export must give its bytes. The graph is not simplified to dodge an operator: every operator the file uses
     must be one the importer lowers (src/core/schema/imports/onnx_ops.json), else the tool stops and names it.
  2. THE PIN: the file's SHA-256, bytes and operator counts (and the export, the weights' SHA-256 and, BERT, the
     revision) in the catalog entry's "package" (and "source"). A pinned file is never overwritten with other bytes:
     an existing file or a fresh export whose SHA-256 is not the pin stops the tool, naming both digests and the
     package versions.
  3. THE JUDGED ANSWER: the verify test's input (read from its lane: the ramp fill by the core's rule, or its data) run
     through ONNX Runtime (CPU, graph optimizations off) on the file; the first eight values of output 0 are written as
     the lane's "expect" (the oracle form of G10: leading values within an atol), so verify judges the answer and does
     not only compare digests. BERT's export is also run in PyTorch and must agree with ONNX Runtime.
  4. THE NOTICE beside the file (<NAME>-NOTICE.txt: the source, the licence text, the export, the digest), written whole.
--check writes nothing: every file, pin, notice and expectation must already be in place (exit 1 naming what is not).
--push (after a fresh export): the file into the dataset store as well (`sh tools/dataset_store.sh manifest` and
`push models/custom_models/<file>`), so the next run uses the stored bytes.

Needs (not --check): numpy, onnx and onnxruntime; for an export also torch with torchvision (MobileNet without the
store) or transformers and huggingface_hub (BERT-Tiny). VERIFY ITSELF NEEDS NONE OF THEM: it reads the committed files.
THE ORCHESTRATOR'S STEPS (audit w526a), on a Linux CPU machine with network, in a checkout of the branch:
  1. python3 -m venv ~/mojolearn-evidence/venvs/pvm && . ~/mojolearn-evidence/venvs/pvm/bin/activate
     pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu torchvision==0.29.2+cpu \
       onnx==1.23.2 onnxruntime numpy transformers huggingface_hub
     (torch, torchvision and onnx at the versions MobileNet's pin was exported with, the catalog's "export", so a run
     without the store gives the pinned bytes; onnxruntime, numpy, transformers and huggingface_hub at their current
     releases: the versions used are recorded in BERT-Tiny's "export")
  2. (the tool pulls the store's pinned MobileNet itself: tools/dataset_store.sh pull, R2 credentials set)
  3. python3 tools/ops/prepare_verify_models.py --revision <the 40-hex commit of google/bert_uncased_L-2_H-128_A-2>
     (writes the two files and notices into python_capi/mojolearn_capi/models/, the pins into
     src/transformer/model_catalog.json and each test's "expect" into src/core/schema/verify_lanes.d/G10.json;
     add --push to store the fresh BERT-Tiny export)
  4. python3 tools/ops/prepare_verify_models.py --check   (everything in place; writes nothing)
  5. git add the files, the notices, the catalog and G10.json; commit
  6. the generators, in the usual order: gen_import_formats (onnx_ops.json gained CastLike and GatherElements),
     embed_model_catalog (the catalog's "package" pins), gen_member_schema, gen_function_schema, gen_adapters,
     gen_verify_table (the "catalog" file form needs every pin), gen_expected_calls.
Fixed export options (tests/custom_models/export_pretrained.py `_torch_export`): module.eval() (training mode off),
opset_version=17, the dynamo exporter with its default constant folding (its `optimize` pass), static shapes (no
dynamic axes: the verify tests use one shape), external_data=False (the weights inside the file); BERT-Tiny's export
then gets a fixed producer string and no doc strings or metadata (`_fixed_metadata`). MobileNet's file is the store's,
pinned as it was made.
Prints one JSON line per model: {"model", "file", "sha256", "bytes", "opset", "ops", "expect", "action"}.

PARALLEL PLAN (AGENTS.md hard rules): the models are independent units, prepared side by side, one process each
(workers = min(models, cores, available memory / 3 GB: an export of BERT-Tiny peaks near 2 GB). Inside one model the
steps are serial by nature: one download, one export (a third-party exporter, one process), one ONNX Runtime session.
The catalog and G10.json are written once, at the end, from the results of every worker, in the parent.
"""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "src" / "transformer" / "model_catalog.json"
LANES = ROOT / "src" / "core" / "schema" / "verify_lanes.d" / "G10.json"
OPS = ROOT / "src" / "core" / "schema" / "imports" / "onnx_ops.json"
MODELS_DIR = ROOT / "python_capi" / "mojolearn_capi" / "models"
STORE = ROOT / "tools" / "dataset_store.sh"
STORE_MANIFEST = ROOT / "bench" / "results" / "dataset_store" / "manifest.tsv"
EXPORTER = ROOT / "tests" / "custom_models" / "export_pretrained.py"
LICENSE = ROOT / "LICENSE"

#: each model's verify test, its route and its tolerance for the judged leading values. THE TOLERANCES (audit w526a,
#: the arithmetic): both sides compute in float32 (unit roundoff u = 2^-24 = 6e-8), ours in the fixed order of the
#: `identical` bodies, ONNX Runtime in its own; two orders of a K-term sum differ by about sqrt(K) * u * |sum| (at most
#: K * u * sum |terms|), and the differences of the layers add along the graph's depth.
#:   MobileNet V3 Small: about 20 sums deep (convolutions of up to 576 terms, the depthwise ones of 9, the means over the
#:   spatial positions, the classifier's 1024), so about 20 * sqrt(1024) * u = 4e-5 of a logit relative, on logits of
#:   order 10: about 4e-4 typical; HardSwish, HardSigmoid and Relu are exact piecewise-linear steps. atol 2e-3 is five
#:   times that, and a sabotage of one ulp per activation (19 HardSwish layers) or one weight still moves the digest.
#:   BERT-Tiny: about 12 sums deep (projections of 128 terms, the feed-forward's 512, the attention's 16 positions, two
#:   layer normalizations a layer, which scale by 1 / the standard deviation of their input, up to about 10 here), the
#:   erf body and the softmax's exp within a few ulp of ONNX Runtime's: about 12 * sqrt(512) * u * 10 = 2e-4 on hidden
#:   values of order 1. atol 5e-4.
#: A tolerance only judges the answer against the reference framework; the same bits on every vendor are the digest's.
MODELS = {
    "mnist-12": {"lane": "identity.models-catalog.mnist-12-run", "route": "committed", "atol": None},
    "mobilenet_v3_small": {
        "lane": "identity.models-catalog.mobilenet-v3-small-run", "route": "torchvision", "atol": 2e-3,
        "arch": "mobilenet_v3_small", "weights_file": "mobilenet_v3_small-047dcff4.pth",
        "weights_url": "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"},
    "bert-tiny": {
        "lane": "identity.models-catalog.bert-tiny-run", "route": "hf-encoder", "atol": 5e-4,
        "repo": "google/bert_uncased_L-2_H-128_A-2"},
}
#: how many leading values of output 0 the lane judges
LEADING = 8
#: a source weight with at least this many values must be among the file's initializers (smaller ones, a token-type
#: table of 2 x 128 or a bias, may be folded into a constant by the exporter)
WEIGHT_FLOOR = 4096


class Stop(Exception):
    """A refusal: the tool writes nothing more and exits 1 with the message."""


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _versions():
    out = {}
    for p in ("onnx", "onnxruntime", "torch", "torchvision", "transformers", "huggingface_hub"):
        try:
            out[p] = __import__(p).__version__
        except Exception:  # noqa: BLE001 - an absent package is recorded as None
            out[p] = None
    return out


def _exporter():
    spec = importlib.util.spec_from_file_location("export_pretrained", EXPORTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _catalog():
    text = CATALOG.read_text()
    doc = json.loads(text)
    return text, doc


def _entry(doc, name):
    for m in doc["models"]:
        if m.get("name") == name:
            if not isinstance(m.get("package"), dict):
                raise Stop("catalog entry %s has no \"package\" object" % name)
            return m
    raise Stop("the catalog has no model %s" % name)


def _dump_catalog(doc):
    return json.dumps(doc, indent=1, sort_keys=True) + "\n"


def _supported_ops():
    return {r["op"] for r in json.loads(OPS.read_text())["ops"]}


def _lane(name):
    """The verify test `name` of G10.json (its record as JSON)."""
    for lane in json.loads(LANES.read_text())["lanes"]:
        if lane.get("lane") == name:
            return lane
    raise Stop("G10.json has no verify test %s" % name)


def _ramp(shape, j):
    """The core's ramp fill of array j (src/core/verify_run.mojo `_ramp_bytes`): float32 element k is
    ((k * 37 + j * 11) % 17 - 8) / 256, + 1 for array 0, computed in float32 as the core computes it."""
    import numpy as np
    count = int(np.prod(shape))
    k = np.arange(count, dtype=np.int64)
    v = ((k * 37 + j * 11) % 17 - 8).astype(np.float32) / np.float32(256.0)
    if j == 0:
        v = v + np.float32(1.0)
    return v.astype(np.float32).reshape(shape)


def _lane_inputs(lane):
    """The arrays the verify test hands its digested call, in order (numpy), from its record: the core's ramp fill,
    explicit data, or the generator's hash rule (tools/ops/gen_verify_table.py `generated_values`)."""
    import numpy as np
    call = next(c for c in lane["calls"] if c.get("digest"))
    out = []
    for j, a in enumerate(call["arrays"]):
        shape = [int(e) for e in a["shape"]]
        if a.get("fill") == "ramp":
            out.append(_ramp(shape, j))
        elif "data" in a:
            dtype = {"F32": np.float32, "I64": np.int64, "I32": np.int32}[a["dtype"]]
            out.append(np.asarray(a["data"], dtype=dtype).reshape(shape))
        elif a.get("gen") == "hash":
            rows, cols = shape[0], int(np.prod(shape[1:]))
            vals = [float(((i + 1) * 2654435761 + (jj + 7) * 40503 + (i * 31 + jj) * (jj + 3)) % 1024 - 512) / 512.0
                    for i in range(rows) for jj in range(cols)]
            out.append(np.asarray(vals, dtype=np.float32).reshape(shape))
        else:
            raise Stop("%s: array %d has no form this tool reads" % (lane["lane"], j))
    return out


def _check_file(path, supported):
    """(opset, ops, float initializers as numpy arrays) of an ONNX file, refused when an operator is not one the
    importer lowers or a float initializer is not float32."""
    import onnx
    from onnx import numpy_helper
    model = onnx.load(str(path), load_external_data=False)
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    ops = {}
    for n in model.graph.node:
        key = n.op_type if n.domain in ("", "ai.onnx") else "%s.%s" % (n.domain, n.op_type)
        ops[key] = ops.get(key, 0) + 1
    missing = sorted(op for op in ops if op not in supported)
    if missing:
        raise Stop("%s uses operators the importer does not lower: %s (add them to the importer on existing "
                   "kernels, src/autograd/import_resolve.mojo and import_lower.mojo, with their rows in %s; never "
                   "simplify the graph here)" % (path.name, ", ".join(missing), OPS.relative_to(ROOT)))
    floats = []
    for t in model.graph.initializer:
        if t.data_type in (onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16, onnx.TensorProto.DOUBLE):
            raise Stop("%s: initializer %s is not float32 (the weights stay float32)" % (path.name, t.name))
        if t.data_type == onnx.TensorProto.FLOAT:
            floats.append(numpy_helper.to_array(t))
    return opset, dict(sorted(ops.items())), floats


def _weights_kept(floats, state, where):
    """Every float source weight of WEIGHT_FLOOR values or more is among the initializers, as sorted values; or, for a
    table of rows (2-D), its LEADING ROWS are (audit w526a: at a static sequence length the exporter's constant folding
    replaces the gather of BERT's position table by the 16 rows the test reads, unchanged values, so the whole table is
    not in the file and the whole-table test alone would stop the tool on a correct export)."""
    import numpy as np

    def key(v):
        return hashlib.sha256(np.sort(v.astype(np.float32).ravel()).tobytes()).hexdigest()

    have = {key(a) for a in floats}
    sizes = {a.size for a in floats}
    lost = []
    for name, t in state.items():
        a = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
        if a.dtype != np.float32 or a.size < WEIGHT_FLOOR:
            continue
        if key(a) in have:
            continue
        rows = [s // a.shape[1] for s in sizes if a.ndim == 2 and s % a.shape[1] == 0 and 0 < s // a.shape[1]
                < a.shape[0]]
        if not any(key(a[:r]) in have for r in rows):
            lost.append(name)
    if lost:
        raise Stop("%s: source weights not found unchanged among the file's float32 initializers: %s" % (
            where, ", ".join(lost[:8])))


def _ort_leading(path, inputs):
    """ONNX Runtime's output 0 (CPU, graph optimizations off) for `inputs`: (its first LEADING values, every output)."""
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    if len(names) != len(inputs):
        raise Stop("%s takes %d inputs; its verify test gives %d" % (path.name, len(names), len(inputs)))
    outs = sess.run(None, dict(zip(names, inputs)))
    return [float(v) for v in outs[0].ravel()[:LEADING]], outs


def _store_has(key):
    """The dataset store's pin (sha256) of `key`, or None."""
    if not STORE_MANIFEST.is_file():
        return None
    for line in STORE_MANIFEST.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[0] == key:
            return parts[2]
    return None


def _pull(key, dest):
    """`sh tools/dataset_store.sh pull <key> <dest>` (it verifies size and SHA-256 against the store's pins); True when
    the file arrived."""
    r = subprocess.run(["sh", str(STORE), "pull", key, str(dest)], cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0 and Path(dest).is_file()


def _download(url, dest, pinned):
    import urllib.request
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:  # noqa: S310 - a pinned https URL
        shutil.copyfileobj(r, f)
    got = _sha256(dest)
    if got != pinned:
        raise Stop("%s has SHA-256 %s, not the pinned %s" % (url, got, pinned))


def _export_twice(ex, entry, sources, work, file_name):
    """Two exports of one route; the bytes must be identical. Returns the first file's path and its summary."""
    a, b = work / ("a-" + file_name), work / ("b-" + file_name)
    first = ex.export(entry, str(sources), str(a))
    second = ex.export(entry, str(sources), str(b))
    if first["sha256"] != second["sha256"]:
        raise Stop("two exports of %s differ (%s, %s): the exporter's options do not give fixed bytes with %s" % (
            file_name, first["sha256"], second["sha256"], json.dumps(first["versions"], sort_keys=True)))
    return a, first


def _prepare_mobilenet(spec, pkg, work, supported):
    """The dataset store's file, else the same export from the pinned weights (module note)."""
    out = work / pkg["file"]
    store_pin = _store_has(pkg["store"])
    if store_pin and _pull(pkg["store"], out):
        if pkg.get("sha256") and _sha256(out) != pkg["sha256"]:
            raise Stop("the store's %s has SHA-256 %s, not the catalog's %s" % (pkg["store"], _sha256(out),
                                                                                pkg["sha256"]))
        return out, {"action": "store", "export": pkg.get("export", "")}, None
    ex = _exporter()
    src = work / "src"
    src.mkdir(exist_ok=True)
    _download(spec["weights_url"], src / spec["weights_file"], pkg["weights_sha256"])
    entry = {"route": "torchvision", "prepare": {"arch": spec["arch"]}, "files": [{"name": spec["weights_file"]}],
             "input_shape": [1, 3, 224, 224], "input_dtype": "F32"}
    path, summ = _export_twice(ex, entry, src, work, pkg["file"])
    # (no `_weights_kept` here: the exporter folds each eval-mode BatchNormalization into its convolution, so the
    # file's convolution weights are the folded float32 values, as in the store's pinned file; its pin decides)
    return path, {"action": "export", "export": pkg.get("export", ""), "versions": summ["versions"]}, None


def _prepare_bert(spec, entry_doc, pkg, work, supported, lane, revision_given=""):
    """The store's file, else the pinned revision exported by route hf-encoder (module note). Returns (file, facts,
    the PyTorch output 0 for the lane's inputs or None). THE REVISION is a commit hash (40 hex digits): the catalog's
    "source"."revision" when it is pinned, else the one given with --revision (audit w526a: was the repository's latest
    commit at the time of the run, looked up silently); a given one that is not the pinned one is refused."""
    out = work / pkg["file"]
    store_pin = _store_has(pkg["store"])
    if store_pin and pkg.get("sha256") and _pull(pkg["store"], out):
        if _sha256(out) != pkg["sha256"]:
            raise Stop("the store's %s has SHA-256 %s, not the catalog's %s" % (pkg["store"], _sha256(out),
                                                                                pkg["sha256"]))
        return out, {"action": "store"}, None
    from huggingface_hub import snapshot_download
    source = entry_doc.get("source") or {}
    pinned = source.get("revision") or ""
    if pinned and revision_given and revision_given != pinned:
        raise Stop("--revision %s is not the revision %s the catalog pins for %s" % (revision_given, pinned,
                                                                                    spec["repo"]))
    revision = pinned or revision_given
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise Stop("%s: no commit pinned (catalog \"source\".\"revision\" is %r): pass --revision <the 40-hex "
                   "commit of https://huggingface.co/%s/commits/main to pin>" % (spec["repo"], pinned, spec["repo"]))
    src = Path(snapshot_download(spec["repo"], revision=revision, local_dir=str(work / "src"),
                                 allow_patterns=["config.json", "pytorch_model.bin", "model.safetensors"]))
    weights = "model.safetensors" if (src / "model.safetensors").is_file() else "pytorch_model.bin"
    wsha = _sha256(src / weights)
    if pkg.get("weights_sha256") and pkg["weights_sha256"] != wsha:
        raise Stop("%s@%s %s has SHA-256 %s, not the pinned %s" % (spec["repo"], revision, weights, wsha,
                                                                   pkg["weights_sha256"]))
    inputs = _lane_inputs(lane)
    ex = _exporter()
    entry = {"route": "hf-encoder", "input_shape": list(inputs[0].shape),
             "examples": [a.ravel().tolist() for a in inputs]}
    path, summ = _export_twice(ex, entry, src, work, pkg["file"])
    import torch
    import transformers
    model = transformers.AutoModel.from_pretrained(str(src), torch_dtype=torch.float32, attn_implementation="eager")
    model.eval()
    _, _, floats = _check_file(path, supported)
    _weights_kept(floats, model.state_dict(), pkg["file"])
    with torch.no_grad():
        o = model(input_ids=torch.from_numpy(inputs[0]), attention_mask=torch.from_numpy(inputs[1]), return_dict=True)
    reference = o.last_hidden_state.numpy()
    export = ("torch.onnx.export(<last_hidden_state and pooler_output of transformers.AutoModel.from_pretrained(%r "
              "at revision %s, torch_dtype=float32, attn_implementation='eager')>, (input_ids, attention_mask), "
              "input_names=['input_ids', 'attention_mask'], output_names=['last_hidden_state', 'pooler_output'], "
              "opset_version=17, dynamo=True, external_data=False), the example inputs those of the verify test %s; "
              "tests/custom_models/export_pretrained.py route hf-encoder (%s)" % (
                  spec["repo"], revision, lane["lane"],
                  ", ".join("%s %s" % (k, v) for k, v in sorted(summ["versions"].items()) if v)))
    return path, {"action": "export", "export": export, "revision": revision, "weights": weights,
                  "weights_sha256": wsha, "versions": summ["versions"]}, reference


def prepare_one(name, work_root, check, revision=""):
    """One model, in its own process (module note, PARALLEL PLAN): the file in a work directory, its facts, its judged
    leading values. Writes only the work directory; the parent installs and pins."""
    spec = MODELS[name]
    _text, doc = _catalog()
    entry = _entry(doc, name)
    pkg = entry["package"]
    supported = _supported_ops()
    lane = _lane(spec["lane"])
    dest = MODELS_DIR / pkg["file"]
    work = Path(work_root) / name
    work.mkdir(parents=True, exist_ok=True)
    facts = {"model": name, "file": pkg["file"]}
    reference = None
    if dest.is_file():
        have = _sha256(dest)
        if pkg.get("sha256") and have != pkg["sha256"]:
            raise Stop("%s has SHA-256 %s, not the %s its catalog entry pins: a pinned file is never replaced; restore "
                       "it (git checkout) or decide the new pin by hand" % (dest.relative_to(ROOT), have,
                                                                            pkg["sha256"]))
        path = dest
        facts["action"] = "kept"
        if not pkg.get("sha256") and not check:
            # a file with no pin: made again, and pinned only when the fresh bytes are these bytes
            fresh, more, reference = (_prepare_bert(spec, entry, pkg, work, supported, lane, revision)
                                      if spec["route"] == "hf-encoder"
                                      else _prepare_mobilenet(spec, pkg, work, supported))
            if _sha256(fresh) != have:
                raise Stop("%s is not pinned and a fresh preparation gives other bytes (%s, %s)" % (
                    dest.relative_to(ROOT), have, _sha256(fresh)))
            facts.update(more)
    elif check:
        raise Stop("%s is absent (run tools/ops/prepare_verify_models.py)" % dest.relative_to(ROOT))
    elif spec["route"] == "committed":
        raise Stop("%s is absent: it is committed with the repository (git checkout it)" % dest.relative_to(ROOT))
    elif spec["route"] == "hf-encoder":
        path, more, reference = _prepare_bert(spec, entry, pkg, work, supported, lane, revision)
        facts.update(more)
    else:
        path, more, reference = _prepare_mobilenet(spec, pkg, work, supported)
        facts.update(more)
    sha = _sha256(path)
    if pkg.get("sha256") and sha != pkg["sha256"]:
        raise Stop("the prepared %s has SHA-256 %s, not the pinned %s (package versions: %s): a pinned file is never "
                   "replaced with other bytes" % (pkg["file"], sha, pkg["sha256"],
                                                  json.dumps(facts.get("versions") or _versions(), sort_keys=True)))
    opset, ops, _floats = _check_file(path, supported)
    facts.update({"path": str(path), "sha256": sha, "bytes": os.path.getsize(path), "opset": opset, "ops": ops})
    if spec["atol"] is not None and not check:
        leading, outs = _ort_leading(path, _lane_inputs(lane))
        if reference is not None:
            import numpy as np
            worst = float(np.max(np.abs(outs[0] - reference)))
            if worst > spec["atol"]:
                raise Stop("%s: ONNX Runtime and PyTorch differ by %g in output 0 (more than %g): the export does not "
                           "compute the model" % (pkg["file"], worst, spec["atol"]))
        facts["expect"] = {"values": leading, "atol": spec["atol"]}
    return facts


# ---------------------------------------------------------------- what the parent writes (once, after every worker)

def _notice(name, entry, facts):
    """The NOTICE beside the file: the source, the licence text, the export, the digest."""
    pkg = entry["package"]
    head = "File: %s, %d bytes, SHA-256 %s\nCatalog entry: %s (src/transformer/model_catalog.json, \"package\")\n" % (
        pkg["file"], facts["bytes"], facts["sha256"], name)
    if name == "mobilenet_v3_small":
        return (
            "MobileNet V3 Small verification fixture\n\n"
            "torchvision publishes these ImageNet-1K weights (MobileNet_V3_Small_Weights.IMAGENET1K_V1) under the BSD\n"
            "3-Clause License of the torchvision repository, reproduced below. Mojolearn exported the network to ONNX\n"
            "with the weights unchanged in float32; Mojolearn's verify imports and runs it on a fixed input.\n\n"
            "Weights: %s\n  SHA-256 %s\n"
            "Export: %s\n%s\n"
            "Model license\n%s" % (MODELS[name]["weights_url"], pkg["weights_sha256"], pkg["export"], head, BSD3))
    if name == "bert-tiny":
        src = entry.get("source") or {}
        return (
            "BERT-Tiny verification fixture\n\n"
            "Google Research publishes BERT-Tiny (BERT uncased, 2 layers, hidden size 128, 2 attention heads; Turc et al.,\n"
            "\"Well-Read Students Learn Better\", 2019) under the Apache License, Version 2.0, reproduced below, as the\n"
            "Hugging Face repository %s. Mojolearn exported the network to ONNX with the weights unchanged in\n"
            "float32; Mojolearn's verify imports and runs it on fixed token ids.\n\n"
            "Copyright 2018 The Google AI Language Team Authors.\n\n"
            "Source: https://huggingface.co/%s at revision %s\n  %s SHA-256 %s\n"
            "Export: %s\n%s\n"
            "Model license\n%s" % (src.get("repo"), src.get("repo"), src.get("revision"), src.get("weights"),
                                   pkg["weights_sha256"], pkg["export"], head, LICENSE.read_text()))
    return None  # MNIST-NOTICE.txt is committed as it is


def _with_expect(text, lane, expect):
    """G10.json's text with verify test `lane`'s "expect" set to `expect` (its record's one "expect" line replaced, or
    added as its last line). The file's own layout is kept: one record a few lines, each record starting
    `  {"lane": `."""
    lines = text.split("\n")
    start = next((i for i, l in enumerate(lines) if l.startswith('  {"lane": "%s"' % lane)), None)
    if start is None:
        raise Stop("G10.json has no record line for %s" % lane)
    end = start
    while end + 1 < len(lines) and lines[end + 1].startswith("   "):
        end += 1
    value = '   "expect": [{"values": [%s], "atol": %s}]' % (
        ", ".join("%.9g" % v for v in expect["values"]), repr(float(expect["atol"])))
    at = next((i for i in range(start, end + 1) if lines[i].startswith('   "expect": ')), None)
    if at is not None:
        tail = "}," if lines[at].rstrip().endswith("},") and at == end else ("}" if at == end else ",")
        lines[at] = value + tail
    else:
        last = lines[end].rstrip()
        if last.endswith("},"):
            lines[end] = last[:-2] + ","
            lines.insert(end + 1, value + "},")
        elif last.endswith("}"):
            lines[end] = last[:-1] + ","
            lines.insert(end + 1, value + "}")
        else:
            raise Stop("G10.json: the record of %s does not end with '}' or '},'" % lane)
    out = "\n".join(lines)
    got = next(l for l in json.loads(out)["lanes"] if l.get("lane") == lane)
    if got.get("expect") != [{"values": [float("%.9g" % v) for v in expect["values"]],
                              "atol": float(expect["atol"])}]:
        raise Stop("G10.json: the expectation of %s did not read back" % lane)
    return out


def install(results, push):
    """Copy each fresh file into the package's models directory (never over another file), then write the catalog
    pins, the lanes' expectations and the notices once."""
    text, doc = _catalog()
    if _dump_catalog(json.loads(text)) != text:
        raise Stop("src/transformer/model_catalog.json is not in the layout this tool writes (json indent 1, sorted "
                   "keys): write the pins by hand")
    lanes_text = LANES.read_text()
    for facts in results:
        name = facts["model"]
        entry = _entry(doc, name)
        pkg = entry["package"]
        dest = MODELS_DIR / pkg["file"]
        if not dest.is_file():
            shutil.copyfile(facts["path"], dest)
        elif _sha256(dest) != facts["sha256"]:
            raise Stop("%s changed while the tool ran" % dest.relative_to(ROOT))
        pkg["sha256"] = facts["sha256"]
        pkg["bytes"] = facts["bytes"]
        pkg["ops"] = facts["ops"]
        for k in ("export", "weights_sha256"):
            if facts.get(k):
                pkg[k] = facts[k]
        if facts.get("revision"):
            entry["source"]["revision"] = facts["revision"]
            entry["source"]["weights"] = facts["weights"]
        if facts.get("expect"):
            lanes_text = _with_expect(lanes_text, MODELS[name]["lane"], facts["expect"])
        notice = _notice(name, entry, facts)
        if notice is not None:
            (MODELS_DIR / pkg["notice"]).write_text(notice)
        if push and facts.get("action") == "export":
            cache = Path.home() / ".cache" / "mojolearn-evidence" / "custom_models" / pkg["file"]
            cache.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dest, cache)
            for cmd in (["sh", str(STORE), "manifest"], ["sh", str(STORE), "push", pkg["store"]]):
                subprocess.run(cmd, cwd=ROOT, check=True)
    CATALOG.write_text(_dump_catalog(doc))
    LANES.write_text(lanes_text)


def check_installed(results):
    """--check: the pins, the notices and the lanes' expectations are all in place."""
    _text, doc = _catalog()
    lanes = {l.get("lane"): l for l in json.loads(LANES.read_text())["lanes"]}
    problems = []
    for facts in results:
        name = facts["model"]
        entry = _entry(doc, name)
        pkg = entry["package"]
        if pkg.get("sha256") != facts["sha256"]:
            problems.append("%s: catalog pin %r, file %s" % (name, pkg.get("sha256"), facts["sha256"]))
        if not (MODELS_DIR / pkg["notice"]).is_file():
            problems.append("%s: %s is absent" % (name, pkg["notice"]))
        if MODELS[name]["atol"] is not None and not lanes.get(MODELS[name]["lane"], {}).get("expect"):
            problems.append("%s: verify test %s has no judged answer (\"expect\")" % (name, MODELS[name]["lane"]))
    if problems:
        raise Stop("; ".join(problems))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default=",".join(MODELS), help="catalog names, comma-separated (default all)")
    ap.add_argument("--work", default="", help="work directory (default a new temporary directory, removed after)")
    ap.add_argument("--check", action="store_true", help="write nothing; require every file, pin and answer")
    ap.add_argument("--push", action="store_true", help="put a fresh export into the dataset store as well")
    ap.add_argument("--revision", default="", help="BERT-Tiny: the 40-hex commit to pin when the catalog pins none")
    args = ap.parse_args(argv)
    names = [n for n in args.models.split(",") if n]
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        print("prepare_verify_models: unknown model %s (known: %s)" % (", ".join(unknown), ", ".join(MODELS)),
              file=sys.stderr)
        return 2
    work = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix="mojolearn-verify-models-"))
    try:
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        try:
            avail = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            avail = 3 << 30
        workers = max(1, min(len(names), cores, int(avail // (3 << 30)) or 1))
        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(prepare_one, n, str(work), args.check, args.revision): n for n in names}
            for fut in concurrent.futures.as_completed(futures):
                results.append(fut.result())
        results.sort(key=lambda f: names.index(f["model"]))
        if args.check:
            check_installed(results)
        else:
            install(results, args.push)
        for facts in results:
            print(json.dumps({k: facts.get(k) for k in ("model", "file", "sha256", "bytes", "opset", "ops", "expect",
                                                        "action")}, sort_keys=True))
        return 0
    except Stop as stop:
        print("prepare_verify_models: %s" % stop, file=sys.stderr)
        return 1
    finally:
        if not args.work:
            shutil.rmtree(work, ignore_errors=True)


#: torchvision's licence (https://github.com/pytorch/vision/blob/main/LICENSE), the licence of its published weights
BSD3 = """BSD 3-Clause License

Copyright (c) Soumith Chintala 2016,
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""


if __name__ == "__main__":
    sys.exit(main())
