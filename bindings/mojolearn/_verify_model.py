# SPDX-License-Identifier: Apache-2.0
"""``python -m mojolearn verify-model``: a model's verification report.

A report names the install that ran the model (mojolearn version, numeric
mode, vendor, device), the model file (its SHA-256 and description hash),
every input (shape, dtype, digest) and every output (shape, digest). With an
expected report written on another install, every output is judged MATCH or
DIFFER: save a model on one GPU, verify it on another.

``Program.save``, ``Sequential.save_checkpoint`` and ``Sequential.export``
write the producing install's report beside the model as
``<file>.verify.json`` in the same call, so the model file and its report are
all a receiver needs. ``--device cpu|gpu`` runs the saved model on that device
of this install, so one GPU machine checks its CPU against the report its GPU
wrote (and the reverse).
"""
# Engineering note: every number of a report comes from Mojo
# (autograd/model_verify.mojo through the x_sequence binding): the FNV-1a64
# identity digest of each input and output, the file's SHA-256, the model's
# kind and description hash, and the seeded inputs (Philox4x32-10, exact in
# float32). Python loads the model, passes buffers and formats the JSON.
from __future__ import annotations

import json
import os
import sys

FORMAT = "mojolearn-model-verify/1"
SIDECAR_SUFFIX = ".verify.json"
DEFAULT_SEED = 0
# rows of the seeded input of a Sequential model's report
SEQUENTIAL_ROWS = 16
# autograd/model_verify.mojo VERIFY_KIND_*
_PROGRAM = "program"
_SEQUENTIAL = ("sequential", "sequential-export")
# Sequential._forward's raw output (autograd/model.mojo OUT_RAW)
_OUT_RAW = 0

EXIT_MATCH, EXIT_DIFFER, EXIT_USAGE, EXIT_CANNOT_RUN = 0, 1, 2, 4


def sidecar_path(path):
    """The report path written beside a saved model."""
    return os.fspath(path) + SIDECAR_SUFFIX


def _np():
    try:
        import numpy
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        raise ModuleNotFoundError(
            "mojolearn: verify-model requires optional NumPy support. "
            "Install it with `pip install numpy`.") from None
    return numpy


def _binding(numeric_mode=None):
    # KEPT (plan VERIFY_DECOUPLE_2026-11-15 (git history)): verify-model's own
    # native entries (verify_digest, verify_fill, verify_file_sha256,
    # verify_model_info) live in the x_sequence binding; this is the one
    # place verify resolves them, so no product API exposes them.
    from . import _backend
    return _backend.binding("_mojolearn_x_sequence", numeric_mode)


def _digest(b, a, name):
    if not a.flags.c_contiguous:
        raise ValueError(f"{name} must be a C-contiguous array")
    # Mojo folds the array's bytes (FNV-1a64, the identity digest)
    return str(b.verify_digest(a.ctypes.data, a.nbytes))  # verification: verification digest of a host array after the run


def _seeded(b, shapes, seed, kinds=None, id_range=0):
    """Seeded inputs, one per model input. An input that holds token ids (a program input kind 1) gets
    int32 zeros: every id table has row 0, and the report only needs a deterministic, valid input.
    ``id_range`` n > 0 (a Sequential model whose first layer reads ids, an embedding): Mojo writes seeded
    ids in [0, n) as float32, the probe the save's report made (autograd/model_verify.mojo verify_fill)."""
    np = _np()
    arrays = []
    for k, shape in enumerate(shapes):  # glue: one buffer per model input
        if kinds is not None and k < len(kinds) and int(kinds[k]) == 1:
            arrays.append(np.zeros(tuple(shape), dtype=np.int32))
            continue
        a = np.empty(tuple(shape), dtype=np.float32)
        # Mojo writes the seeded values (input k is Philox stream k)
        b.verify_fill(a.ctypes.data, a.size, int(seed), k, int(id_range))  # verification: verification inputs made before the run
        arrays.append(a)
    return arrays


def _sequential_id_range(model, exp_in):
    """The id range of a Sequential model's seeded input: the expected report's (the save wrote it beside
    its input), else n when the model's first layer is an embedding of n ids (its first argument), else 0."""
    if exp_in and "id_range" in exp_in[0]:
        return int(exp_in[0]["id_range"])
    layers = model.layers
    if layers and layers[0][0] == "embedding":
        return int(layers[0][1][0])
    return 0


# The probe graph of a model with graph layers (autograd/model_verify.mojo VERIFY_GRAPH_RING, verify_ring_graph)
_GRAPH_RING = "ring"
def _graph_words(model, expect):
    """The probe graph's words: the expected report's ``graph`` (the save wrote it beside its input), else, for a
    model with graph layers, the ring over its samples' nodes (what the save writes); None for any other model."""
    words = (expect or {}).get("graph")
    if words is not None:
        if words.get("kind") != _GRAPH_RING:
            raise ValueError(f"the expected report's probe graph {words.get('kind')!r} is not {_GRAPH_RING!r}")
        return {"kind": _GRAPH_RING, "nodes": int(words["nodes"]), "edges": int(words["edges"])}
    # Sequential's graph layers (autograd/nn_graph_kinds.mojo: gcn_conv .. gin_conv read the call's graph)
    from ._verify_api_neural import SEQUENTIAL_GRAPH_LAYERS
    if not any(layer[0] in SEQUENTIAL_GRAPH_LAYERS for layer in model.layers):  # glue: the model's layer names
        return None
    # the edge count is the native ring's (`_ring_graph` fills it in): 2N, or N for one or two nodes
    return {"kind": _GRAPH_RING, "nodes": int(model._sample_shape[0]), "edges": None}


def _ring_graph(b, words):
    """The probe's ring graph as the edge index (2, edges) int32: Mojo writes it (verify_ring_graph) and says how
    many edges it has (at most 2 * nodes); an expected report's edge count must agree. Fills ``words["edges"]``."""
    np = _np()
    nodes = int(words["nodes"])
    flat = np.empty(4 * max(nodes, 1), dtype=np.int32)  # room for (2, 2 * nodes)
    made = int(b.verify_ring_graph(flat.ctypes.data, nodes))  # verification: probe graph made before the run
    if words["edges"] is not None and made != int(words["edges"]):
        raise ValueError(f"the probe ring over {nodes} nodes has {made} edges; the report says {words['edges']}")
    words["edges"] = made
    return np.ascontiguousarray(flat[:2 * made].reshape(2, made))


def _install(numeric_mode):
    from . import runtime_report
    from ._verify import describe_device
    try:
        report = runtime_report()
        version, vendor, default_mode = report["version"], report["vendor"], report["default_mode"]
    except Exception as exc:
        version, vendor, default_mode = "unknown", f"unknown ({type(exc).__name__})", None
    import platform
    return {
        "mojolearn_version": version,
        "numeric_mode": numeric_mode or default_mode,
        "vendor": vendor or "unknown",
        "device": describe_device(),
        "platform": f"{platform.system()} {platform.machine()}",
    }


def _model_entry(b, path):
    sha, size = b.verify_file_sha256(os.fspath(path))  # verification: model file hashed on the host
    kind, desc = b.verify_model_info(os.fspath(path))  # verification: model file read on the host
    return {"file": os.path.basename(os.fspath(path)), "kind": str(kind), "sha256": str(sha),
            "bytes": int(size), "description_hash": str(desc)}


def _report(b, path, numeric_mode, names_in, arrays, source, seed, names_out, outs, device=None):
    inputs = []
    for k, (name, a) in enumerate(zip(names_in, arrays)):  # glue: one entry per model input
        inputs.append({"name": name, "shape": list(a.shape), "dtype": str(a.dtype),
                       "digest": _digest(b, a, f"input {name!r}")})
    outputs = []
    for name, y in zip(names_out, outs):  # glue: one entry per model output
        outputs.append({"name": name, "shape": list(y.shape), "digest": _digest(b, y, f"output {name!r}")})
    install = _install(numeric_mode)
    install["execution_device"] = device or "default"
    rep = {"format": FORMAT, "install": install, "model": _model_entry(b, path),
           "input_source": source, "inputs": inputs, "outputs": outputs}
    if source == "seeded":
        rep["seed"] = int(seed)
    return rep


def _write(rep, path):
    with open(path, "w") as fh:  # verification: report file written on the host
        json.dump(rep, fh, indent=2, sort_keys=True)
        fh.write("\n")


def _names(entries, items, stem):
    # the given names when there is one per item, else stem0, stem1, ...
    if entries and len(entries) == len(items):
        return [str(e) for e in entries]  # glue: the model's input or output names
    return [f"{stem}{k}" for k, _ in enumerate(items)]  # glue: one label per model input or output


# The save-time report is written natively beside the saved file
# (autograd/program_save.mojo, bindings/sequential_checkpoint_door.mojo); the
# Python copies record_program / record_sequential were never called and
# could drift from the native writer, so they were removed.


# ------------------------------------------------------------ at verify time

def _load_inputs(path, want_names, n):
    np = _np()
    with np.load(os.fspath(path), allow_pickle=False) as z:  # verification: input file read on the host
        files = list(z.files)
        if len(files) != n:
            raise ValueError(f"{os.fspath(path)} holds {len(files)} arrays; the model takes {n} inputs")
        # the expected report's input order when the file holds the same names
        order = want_names if want_names and set(want_names) == set(files) else files  # glue: input names
        return list(order), [z[k] for k in order]  # glue: one array per model input


def verify(path, *, inputs=None, expect=None, numeric_mode=None, device=None):
    """The report of the saved model at ``path`` run on this install.

    ``inputs`` is an ``.npz`` file (one array per model input) or None for
    the seeded inputs; ``expect`` a report dict whose seed, input shapes and
    names are reused when ``inputs`` is None; ``device`` ('cpu' or 'gpu', None
    for the install's default) the device the model runs on, through the
    public ``device=`` of ``Session`` and ``Sequential.load``."""
    from .ops import Session
    from . import Sequential
    b = _binding(numeric_mode)
    try:
        kind, _ = b.verify_model_info(os.fspath(path))  # verification: model file read on the host
    except Exception as exc:  # the binding's refusal names what is wrong with the file
        raise ValueError(f"{os.fspath(path)} is not a saved model: {exc}") from None
    kind = str(kind)
    exp_in = (expect or {}).get("inputs") or []
    exp_names_in = [e.get("name") for e in exp_in]  # glue: the expected report's input names
    exp_names_out = [e.get("name") for e in (expect or {}).get("outputs") or []]  # glue: the expected report's output names
    seed = int((expect or {}).get("seed", DEFAULT_SEED))
    if inputs is None and expect is not None and expect.get("input_source") != "seeded":
        raise ValueError("the expected report ran on inputs from a file: pass the same file with --inputs")
    if kind == _PROGRAM:
        with Session(numeric_mode=numeric_mode, device=device) as s:
            prog = s.load_program(path)
            n = len(prog.input_shapes)
            if inputs is None:
                arrays, names_in, source = _seeded(b, prog.input_shapes, seed, getattr(prog, "input_kinds", None)), _names(exp_names_in, prog.input_shapes, "input"), "seeded"
            else:
                names_in, arrays = _load_inputs(inputs, exp_names_in, n)
                source = "file"
            outs = prog.run(*arrays)
            outs = outs if isinstance(outs, tuple) else (outs,)
            names_out = _names(exp_names_out, outs, "output")
            return _report(b, path, numeric_mode, names_in, arrays, source, seed, names_out, outs, device)
    if kind in _SEQUENTIAL:
        model = Sequential.load(path, numeric_mode=numeric_mode, device=device)
        graph_words = _graph_words(model, expect)
        if inputs is None:
            rows = int(exp_in[0]["shape"][0]) if exp_in else (1 if graph_words else SEQUENTIAL_ROWS)
            id_range = _sequential_id_range(model, exp_in)
            arrays, names_in, source = _seeded(b, [(rows, model.n_features_in_)], seed, id_range=id_range), ["X"], "seeded"
        else:
            names_in, arrays = _load_inputs(inputs, exp_names_in, 1)
            source = "file"
        graph = _ring_graph(b, graph_words) if graph_words else None
        out = model._forward(arrays[0], _OUT_RAW, graph=graph)
        rep = _report(b, path, numeric_mode, names_in, arrays, source, seed, ["output"], [out], device)
        if graph_words:
            rep["graph"] = dict(graph_words)
        return rep
    raise ValueError(f"{os.fspath(path)} is not a saved model")


def compare(report, expect):
    """``(verdict, rows, notes)``: each output's MATCH or DIFFER against
    ``expect``, and the reasons the comparison itself differs (another model
    file, other inputs). The verdict is MATCH only when the model file, every
    input and every output are the expected ones."""
    if expect.get("format") != FORMAT:
        raise ValueError(f"the expected report is not a {FORMAT} report")
    notes = []
    m, em = report["model"], expect.get("model", {})
    if m["sha256"] != em.get("sha256"):
        notes.append("the model file differs from the expected report's (sha256 "
                     f"{m['sha256'][:16]}... vs {str(em.get('sha256'))[:16]}...)")
    if m["description_hash"] != em.get("description_hash"):
        notes.append("the model description differs from the expected report's")
    ins, eins = report["inputs"], expect.get("inputs", [])
    if len(ins) != len(eins):
        notes.append(f"the model takes {len(ins)} inputs; the expected report has {len(eins)}")
    for k, (a, e) in enumerate(zip(ins, eins)):  # glue: one check per model input
        if a["shape"] != e.get("shape") or a["dtype"] != e.get("dtype") or a["digest"] != e.get("digest"):
            notes.append(f"input {a['name']!r} differs from the expected report's")
    if report.get("graph") != expect.get("graph"):
        notes.append("the probe graph differs from the expected report's")
    rows = []
    outs, eouts = report["outputs"], expect.get("outputs", [])
    if len(outs) != len(eouts):
        notes.append(f"the model has {len(outs)} outputs; the expected report has {len(eouts)}")
    for k, y in enumerate(outs):  # glue: one verdict per model output
        e = eouts[k] if k < len(eouts) else {}
        same = y["shape"] == e.get("shape") and y["digest"] == e.get("digest")
        rows.append({"name": y["name"], "digest": y["digest"], "expected": e.get("digest"),
                     "verdict": "MATCH" if same else "DIFFER"})
    ok = not notes and all(r["verdict"] == "MATCH" for r in rows)  # glue: the per-output verdicts
    return ("MATCH" if ok else "DIFFER"), rows, notes


def _shape_text(shape):
    return "x".join(str(d) for d in shape)  # glue: format a shape


def _lines(rep, result, expect, expect_from):
    inst, m = rep["install"], rep["model"]
    out = [f"model    {m['file']}  kind={m['kind']}  sha256={m['sha256']}",
           f"         description={m['description_hash']}  bytes={m['bytes']}",
           f"install  mojolearn {inst['mojolearn_version']}  numeric_mode={inst['numeric_mode']}  "
           f"vendor={inst['vendor']}  device={inst['device']}  ran on={inst.get('execution_device', 'default')}"]
    src = f"seeded, seed {rep['seed']}" if rep["input_source"] == "seeded" else "from file"
    if rep.get("graph"):
        src += f", on the {rep['graph']['kind']} graph over {rep['graph']['nodes']} nodes"
    for a in rep["inputs"]:  # glue: one line per model input
        out.append(f"input    {a['name']}  shape={_shape_text(a['shape'])}  dtype={a['dtype']}  "
                   f"digest={a['digest']}  ({src})")
    verdicts = {} if result is None else {r["name"]: r for r in result[1]}  # glue: index the verdict rows
    for y in rep["outputs"]:  # glue: one line per model output
        line = f"output   {y['name']}  shape={_shape_text(y['shape'])}  digest={y['digest']}"
        r = verdicts.get(y["name"])
        if r is not None:
            line += f"  {r['verdict']}" + ("" if r["verdict"] == "MATCH" else f" (expected {r['expected']})")
        out.append(line)
    if result is not None:
        verdict, _, notes = result
        einst = expect.get("install", {})
        out.append(f"expected {expect_from}: mojolearn {einst.get('mojolearn_version')}  "
                   f"vendor={einst.get('vendor')}  device={einst.get('device')}")
        for note in notes:  # glue: one line per note
            out.append(f"note     {note}")
        out.append(f"verdict  {verdict}")
    return out


def cmd_verify_model(args):
    """`python -m mojolearn verify-model MODEL [--inputs F] [--expect R]`."""
    path = args.model
    if not os.path.isfile(path):
        print(f"verify-model: no file {path}", file=sys.stderr)
        return EXIT_USAGE
    expect_from = args.expect
    if expect_from is None and not args.no_sidecar and os.path.isfile(sidecar_path(path)):
        expect_from = sidecar_path(path)
    expect = None
    if expect_from is not None:
        try:
            with open(expect_from) as fh:  # verification: report file read on the host
                expect = json.load(fh)
        except (OSError, ValueError) as exc:
            print(f"verify-model: cannot read the expected report {expect_from}: {exc}", file=sys.stderr)
            return EXIT_USAGE
    try:
        rep = verify(path, inputs=args.inputs, expect=expect, numeric_mode=args.numeric_mode,
                     device=getattr(args, "device", None))
        result = None if expect is None else compare(rep, expect)
    except (ValueError, TypeError) as exc:
        print(f"verify-model: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (RuntimeError, OSError) as exc:
        print(f"verify-model: cannot run the model: {exc}", file=sys.stderr)
        return EXIT_CANNOT_RUN
    if args.out:
        _write(rep, args.out)
    if args.json:
        payload = dict(rep)
        if result is not None:
            payload["comparison"] = {"expected": expect_from, "verdict": result[0], "outputs": result[1],
                                     "notes": result[2]}
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print("\n".join(_lines(rep, result, expect, expect_from)))
    if result is None:
        return EXIT_MATCH
    return EXIT_MATCH if result[0] == "MATCH" else EXIT_DIFFER


def add_parser(sub):
    p = sub.add_parser(
        "verify-model",
        help="run a saved model on this install and report (or check) its output bits",
        description=(
            "Load a saved Program, Sequential checkpoint or Sequential export, run it on this "
            "install and print its report: mojolearn version, numeric mode, vendor and device, the "
            "model file's SHA-256 and description hash, and the shape, dtype and digest of every "
            "input and output. With an expected report (--expect, or the <model>.verify.json the "
            "save wrote beside the model), every output is judged MATCH or DIFFER. "
            "Exit codes: 0 match (or no expected report), 1 differ, 2 usage, 4 cannot run."))
    p.add_argument("model", help="the saved model file")
    p.add_argument("--inputs", metavar="FILE.npz", default=None,
                   help="one array per model input (default: the seeded inputs of the expected report)")
    p.add_argument("--expect", metavar="REPORT.json", default=None,
                   help="a report written on another install (default: <model>.verify.json when present)")
    p.add_argument("--no-sidecar", action="store_true",
                   help="do not compare against <model>.verify.json")
    p.add_argument("--out", metavar="REPORT.json", default=None, help="also write this install's report here")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--device", choices=("cpu", "gpu"), default=None,
                   help="run the saved model on this device of the install (default: the install's own); "
                        "on a GPU install, --device cpu checks the CPU against the report the GPU wrote")
    p.add_argument("--numeric-mode", dest="numeric_mode", choices=("identical", "fast"), default=None,
                   help="numeric mode (default: the library default, identical)")
    p.set_defaults(func=cmd_verify_model)
    return p
