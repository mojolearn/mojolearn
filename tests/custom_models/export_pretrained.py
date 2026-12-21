# SPDX-License-Identifier: Apache-2.0
"""PREPARES ONE PRETRAINED MODEL OF THE CUSTOM-MODEL EVIDENCE (lane custom-evidence2; the cases: the "pretrained" table
of tests/custom_models/cases.json, whose files give each model's published URL and SHA-256). TEST TOOLING ONLY: it runs
in the evidence's own environment, never in the product, and the product never runs a user's Python `forward`
(AGENTS.md part 2): Mojolearn's import_model takes an ONNX file (opset 13 or later) and nothing else, so this writes
that file once from the fetched bytes (fetched by hand, each checked against its pinned SHA-256; the evidence tool that
fetched them, tools/ops/custom_model_evidence.py `pin` / `fetch`, went 2026-12-15). The prepared file's SHA-256 is
pinned in the table (prepared.sha256) and the file is put once into the dataset store (tools/dataset_store.sh push
models/custom_models/<file>), from which the release pulls it for the release check
tests/native/release_pretrained.mojo, which imports it.

    python3 tests/custom_models/export_pretrained.py <cases.json> <model id> <sources dir> <out.onnx>

Routes (the entry's "route"):
- "onnx": an ONNX model zoo file; opset below 13 is converted with onnx.version_converter.convert_version(model, 13)
  (the conversion the 0.8.54 record used). Needs `onnx`.
- "torchvision": the published torchvision weights file (.pth) loaded into torchvision.models.<arch>(weights=None)
  (so the fetched, checksummed bytes are what is exported, not torchvision's own download), eval(), exported with
  torch.onnx.export(model, (x,), out, opset_version=17, dynamo=True) at the entry's input shape. Needs torch and
  torchvision.
- "hf-causal-lm": the pinned Hugging Face revision's config.json and model.safetensors loaded with
  transformers.AutoModelForCausalLM.from_pretrained(<sources dir>, torch_dtype=float32), the logits of input_ids
  exported the same way at the entry's input shape (use_cache=False). Needs torch and transformers.
- "hf-encoder" (lane w526): a Hugging Face encoder (BERT-Tiny of the packaged verify models,
  tools/ops/prepare_verify_models.py, which calls `export` below): transformers.AutoModel with the plain attention, its
  last hidden state and pooled output for (input_ids, attention_mask), the inputs and outputs named. Needs torch and
  transformers.

The export input is zeros of the entry's shape and dtype (the export traces shapes, not values). Prints ONE JSON line
last: {"sha256", "bytes", "opset", "ops": {op_type: count}, "versions": {package: version}}; the driver pins or checks
it. An exporter's bytes can differ between package versions: the driver refuses a prepared file whose SHA-256 is not
the pinned one and names the versions, so two machines never compare two different models.

Serial by nature: one model, one export (the driver runs the models side by side, one process each, within the
host's memory).
"""
import hashlib
import json
import os
import sys
from collections import Counter


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _version(name):
    try:
        return __import__(name).__version__
    except Exception:  # noqa: BLE001 - absent package: recorded as None
        return None


def _onnx(entry, sources, out):
    import onnx
    from onnx import version_converter
    model = onnx.load(os.path.join(sources, entry["files"][0]["name"]))
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    want = entry.get("prepare", {}).get("opset", 13)
    if opset is not None and opset < want:
        model = version_converter.convert_version(model, want)
    onnx.save(model, out)


def _torch_export(module, examples, out, input_names=None, output_names=None):
    """The one export of every torch route: `examples` the tuple of example inputs, fixed options (opset 17, the dynamo
    exporter, the weights inside the file), names given only by a route that names its inputs and outputs."""
    import torch
    module.eval()
    with torch.no_grad():
        torch.onnx.export(module, tuple(examples), out, opset_version=17, dynamo=True, external_data=False,
                          input_names=input_names, output_names=output_names)


def _example(entry):
    import torch
    shape = entry["input_shape"]
    dtype = {"F32": torch.float32, "I64": torch.int64}[entry["input_dtype"]]
    return torch.zeros(shape, dtype=dtype)


def _torchvision(entry, sources, out):
    import torch
    import torchvision
    model = getattr(torchvision.models, entry["prepare"]["arch"])(weights=None)
    state = torch.load(os.path.join(sources, entry["files"][0]["name"]), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    _torch_export(model, (_example(entry),), out)


def _hf_causal_lm(entry, sources, out):
    import torch
    import transformers

    lm = transformers.AutoModelForCausalLM.from_pretrained(sources, torch_dtype=torch.float32)

    class Logits(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids):
            return self.inner(input_ids=input_ids, use_cache=False).logits

    _torch_export(Logits(lm), (_example(entry),), out)


def _hf_encoder(entry, sources, out):
    """lane w526 (2026-12-21): a Hugging Face ENCODER (BERT-Tiny, tools/ops/prepare_verify_models.py): the pinned
    revision's config.json and weights loaded with transformers.AutoModel.from_pretrained(<sources dir>,
    torch_dtype=float32, attn_implementation="eager") (the plain attention, written as matrix products and a softmax),
    its last hidden state and pooled output exported for (input_ids, attention_mask) of the entry's input shape. The
    example inputs are the entry's "examples" (the verify test's own ids and mask, so nothing the export traces is
    specialised on other values), else zeros and ones. Then the header and the debug text are made fixed
    (`_fixed_metadata`: no torch build, no stack traces of the exporting machine in the shipped file)."""
    import torch
    import transformers

    enc = transformers.AutoModel.from_pretrained(sources, torch_dtype=torch.float32, attn_implementation="eager")

    class Encoder(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            o = self.inner(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            return o.last_hidden_state, o.pooler_output

    shape = entry["input_shape"]
    given = entry.get("examples")
    if given:
        examples = tuple(torch.tensor(v, dtype=torch.int64).reshape(shape) for v in given)
    else:
        examples = (torch.zeros(shape, dtype=torch.int64), torch.ones(shape, dtype=torch.int64))
    _torch_export(Encoder(enc), examples, out, input_names=["input_ids", "attention_mask"],
                  output_names=["last_hidden_state", "pooler_output"])
    _fixed_metadata(out)


#: the producer every hf-encoder export carries in place of the exporter's own (audit w526a: fixed bytes that name no
#: torch build, and the file's provenance is its NOTICE and catalog entry, not its header)
FIXED_PRODUCER = ("mojolearn tests/custom_models/export_pretrained.py", "1")


def _fixed_metadata(out):
    """audit w526a: the export's header and debug text made fixed. torch.onnx.export's dynamo exporter writes its own
    producer name and version (the torch build), and on each node, and on the graph's values, metadata_props and
    doc_strings that carry the exporting machine's source stack traces (absolute paths of the Python installation and
    the work directory) and module names: they ship in the package and would differ from machine to machine. The
    producer becomes FIXED_PRODUCER and every doc_string and metadata_props entry of the model, its graph, its values,
    its nodes and its functions is cleared. Nothing the graph computes changes (no node, initializer, input or output
    is touched); the file is saved again with the weights inside it."""
    import onnx
    model = onnx.load(out, load_external_data=False)
    model.producer_name, model.producer_version = FIXED_PRODUCER
    model.doc_string = ""
    del model.metadata_props[:]
    graphs = [model.graph] + [f for f in model.functions]
    for g in graphs:
        g.doc_string = ""
        if hasattr(g, "metadata_props"):
            del g.metadata_props[:]
        values = list(getattr(g, "input", [])) + list(getattr(g, "output", [])) + list(getattr(g, "value_info", []))
        values += list(getattr(g, "initializer", []))
        for v in values:
            if hasattr(v, "doc_string"):
                v.doc_string = ""
            if hasattr(v, "metadata_props"):
                del v.metadata_props[:]
        for n in g.node:
            n.doc_string = ""
            if hasattr(n, "metadata_props"):
                del n.metadata_props[:]
    onnx.save(model, out)


ROUTES = {"onnx": _onnx, "torchvision": _torchvision, "hf-causal-lm": _hf_causal_lm, "hf-encoder": _hf_encoder}


def summary(out):
    """The prepared file's {"sha256", "bytes", "opset", "ops": {op_type: count}, "versions": {package: version}}."""
    import onnx
    model = onnx.load(out, load_external_data=False)
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    ops = Counter(n.op_type if n.domain in ("", "ai.onnx") else "%s.%s" % (n.domain, n.op_type)
                  for n in model.graph.node)
    versions = {p: _version(p) for p in ("onnx", "torch", "torchvision", "transformers")}
    return dict(sha256=_sha256(out), bytes=os.path.getsize(out), opset=opset, ops=dict(sorted(ops.items())),
                versions=versions)


def export(entry, sources, out):
    """One entry's route into `out`, then its `summary` (the one export body: this file's command line and
    tools/ops/prepare_verify_models.py call it)."""
    ROUTES[entry["route"]](entry, sources, out)
    return summary(out)


def main(argv):
    if len(argv) != 5:
        print("usage: export_pretrained.py <cases.json> <model id> <sources dir> <out.onnx>", file=sys.stderr)
        return 2
    cases, mid, sources, out = argv[1:]
    with open(cases) as f:
        entry = json.load(f)["pretrained"][mid]
    print(json.dumps(export(entry, sources, out), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
