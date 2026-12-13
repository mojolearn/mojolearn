# SPDX-License-Identifier: Apache-2.0
"""THE RUNNER OF THE CUSTOM-MODEL EVIDENCE CASES (lane custom-evidence; the record and how to regenerate it:
verification/records/custom_models/latest/README.md). It drives ONE case of tests/custom_models/cases.json through the
C library with the Python-over-C adapter (python_capi/mojolearn_capi: the classes and functions generated from the
schema, never the `mojolearn` wheel), and computes nothing: every value it writes is the core's (the C library's
`digest` of an array or a text, a digest or verdict of the core's `verify_model` report).

    PYTHONPATH=python_capi python3 tests/custom_models/run_cases.py <cases.json> <out_dir> <case_id> [<peer_models_dir>]

Writes <out_dir>/<case>.<output>.value (one line: the digest or the verdict) for every output of the case, and
<out_dir>/<case>.status: "ok", or the error's text. A saved model (and the sidecar the core wrote beside it) goes to
<out_dir>/models/, which a later run on another machine verifies as its peer. A peer case with no peer directory
writes "skipped: ..." as its status; a peer case that ran also writes <out_dir>/<case>.peer.json (the saving machine's
output digest from its sidecar and this machine's from the reload, both the core's). A tier "pretrained" case imports
the prepared file from MOJOLEARN_EVIDENCE_MODELS_DIR (the driver sets it, after checking the file's pinned SHA-256).
The library is the one mojolearn_capi loads (MOJOLEARN_LIB_DIR,
MOJOLEARN_RUNTIME_LIB_DIR, MOJOLEARN_LIB_NAME). Needs numpy (the adapter's arrays). Serial by nature: one case, a few
small calls sharing one library load; the driver runs the cases side by side, one process each.
"""
import json
import os
import sys

import numpy as np

import mojolearn_capi as ml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DTYPES = {"F32": "<f4", "F64": "<f8", "I32": "<i4", "I64": "<i8"}


class Skipped(Exception):
    pass


def load(spec):
    a = np.fromfile(os.path.join(ROOT, spec["file"]), dtype=DTYPES[spec["dtype"]])
    return a.reshape(spec["shape"])


class Arrays(dict):
    """The committed arrays, each read at its first use (a case reads only its own files)."""

    def __init__(self, specs):
        super().__init__()
        self.specs = specs

    def __missing__(self, name):
        self[name] = load(self.specs[name])
        return self[name]


def public(dotted):
    """A generated class or function by its public name (`ops.Session` or `Session`, as the manifest places it)."""
    obj = ml
    for part in dotted.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            break
    if obj is None and "." in dotted:
        obj = getattr(ml, dotted.rsplit(".", 1)[1], None)
    if obj is None:
        raise LookupError("mojolearn_capi has no %s (the generated adapter is older than the schema)" % dotted)
    return obj


def text_of(answer):
    """A JSON-text answer of a core function as the adapter returns it (a str, bytes, or the decoded value)."""
    if isinstance(answer, (bytes, bytearray)):
        answer = answer.decode("utf-8")
    if isinstance(answer, str):
        try:
            return json.loads(answer)
        except ValueError:
            return answer
    return answer


def digest(value):
    """The core's digest of an array or a text (the C library's digest function), its 64 hex digits."""
    if not isinstance(value, str):
        value = np.ascontiguousarray(np.asarray(value))
    return str(text_of(public("digest")(value)))


def verify(path):
    """The core's verify_model of a saved model against the sidecar the save wrote beside it."""
    return text_of(public("verify_model")(path))


def first_output(outputs):
    return outputs[0] if isinstance(outputs, (tuple, list)) else outputs


def case_program_saved(case, arrays, models, put):
    Session = public("ops.Session")
    s = Session()
    try:
        x = s.tensor(arrays[case["inputs"]["x"]])
        w = s.tensor(arrays[case["inputs"]["w"]])
        b = s.tensor(arrays[case["inputs"]["b"]])
        program = s.capture([x], [s.relu(s.add(s.matmul(x, w), b))])
        put("run", digest(first_output(program.run(arrays[case["inputs"]["x"]]))))
        path = os.path.join(models, case["id"] + ".program")
        program.save(path)
    finally:
        s.close()
    report = verify(path)
    put("sidecar_output", report["outputs"][0]["digest"])
    put("verify", report["comparison"]["verdict"])


def case_onnx(case, arrays, models, put):
    program = public("import_model")(os.path.join(ROOT, case["model"]))
    outputs = program.run(arrays[case["input"]])
    put("output0", digest(first_output(outputs)))


def case_sequential(case, arrays, models, put):
    X, y, X_test = (arrays[case["inputs"][k]] for k in ("X", "y", "X_test"))
    model = public("Sequential")()
    for layer in case["layers"]:
        model = getattr(model, layer[0])(*layer[1:])
    model = model.compile(**case["compile"])
    recipe_path = os.path.join(models, case["id"] + ".recipe.json")
    # the recipe the core writes (recipe(): the model, the fit keywords, the data beside it by its SHA-256, the method
    # and the parameters to compare): the specification the core's runner trains from
    public("recipe")(model, X, y, fit_params=case["fit"], X_test=X_test, method="predict_proba", parameters=True,
                     path=recipe_path)
    with open(recipe_path) as f:
        put("recipe", digest(f.read()))  # the recipe's text as the core wrote it
    # lane recipe-core: the core's runner (verify_recipe) builds, trains and answers the recipe step by step on this
    # library's column, writes its record, and saves the trained model (save=) for verify_model; this runner reads
    # the report's values (every one the core's) and sequences no training call itself
    path = os.path.join(models, case["id"] + ".ckpt")
    report = text_of(public("verify_recipe")(recipe_path, record_out=os.path.join(models, case["id"] + ".record.json"),
                                             save=path))
    if report.get("exit") not in (0, 4) or "results" not in report:
        raise RuntimeError("verify_recipe answered exit %r: %s" % (report.get("exit"), report.get("reason")))
    side = list(report["results"].values())[-1]
    if not side.get("ran"):
        raise RuntimeError("verify_recipe did not run: %s" % side.get("reason"))
    outputs = {o["name"]: o for o in side["outputs"]}
    put("digest", outputs["digest"]["value"])
    put("params", ",".join(o["sha256"] for o in side["outputs"] if o["name"].startswith("param:")))
    put("predict_proba", outputs["predict_proba"]["sha256"])
    # the record's verdict in the evidence's word (IDENTICAL is the core's MATCH; any other verdict is shown as it is)
    verdict = report["verdict"]["verdict"]
    put("recipe_verdict", "MATCH" if verdict == "IDENTICAL" else verdict)
    report = verify(path)
    put("sidecar_output", report["outputs"][0]["digest"])
    put("verify", report["comparison"]["verdict"])


def case_session(case, arrays, models, put):
    Session = public("ops.Session")
    s = Session()
    try:
        X = arrays[case["inputs"]["x"]]
        x = s.tensor(X)
        w = s.tensor(arrays[case["inputs"]["w0"]])
        program = s.capture([x], [s.matmul(x, w)])
        opt = s.optimizer(case["optimizer"]["name"], lr=case["optimizer"]["lr"])
        program.fit(X, targets=arrays[case["inputs"]["y"]], optimizer=opt, **case["fit"])
        put("loss_curve", digest(program.loss_curve_))
        put("weights", digest(s.numpy(w)))
        put("predictions", digest(first_output(program.run(arrays[case["inputs"]["X_test"]], dynamic_shapes=True))))
        path = os.path.join(models, case["id"] + ".program")
        program.save(path)
    finally:
        s.close()
    put("verify", verify(path)["comparison"]["verdict"])


def case_pretrained(case, arrays, models, put, spec):
    """A tier "pretrained" case: the prepared file of the "pretrained" table in MOJOLEARN_EVIDENCE_MODELS_DIR (the
    driver checked its SHA-256 against the pin before this process started), imported, run on its fixed input; with
    "save" the imported program is saved (the core writes the sidecar) and verified against its own sidecar."""
    entry = spec["pretrained"][case["model"]]
    source = os.path.join(os.environ["MOJOLEARN_EVIDENCE_MODELS_DIR"], entry["prepared"]["file"])
    shapes = {k: tuple(v) for k, v in entry["shapes"].items()} if entry.get("shapes") else None
    program = public("import_model")(source, shapes=shapes) if shapes else public("import_model")(source)
    put("output0", digest(first_output(program.run(arrays[entry["input"]]))))
    if case.get("save"):
        path = os.path.join(models, case["id"] + ".program")
        program.save(path)
        report = verify(path)
        put("sidecar_output", report["outputs"][0]["digest"])
        put("verify", report["comparison"]["verdict"])


def case_peer(case, arrays, models, put, peer, out):
    if not peer:
        raise Skipped("no peer run given (run --peer <another machine's run directory>)")
    path = os.path.join(peer, case["model"])
    if not os.path.isfile(path):
        raise Skipped("the peer run saved no %s" % case["model"])
    report = verify(path)
    comparison = report.get("comparison") or {}
    saved = [o.get("expected") for o in comparison.get("outputs") or []]
    # the saving machine's output digest (its sidecar) and this machine's (the reload's), both the core's: the record
    # shows them beside the verdict
    with open(os.path.join(out, case["id"] + ".peer.json"), "w") as f:
        json.dump(dict(saved_output=saved[0] if saved else None,
                       reloaded_output=(report.get("outputs") or [{}])[0].get("digest")), f, sort_keys=True)
    put("verify", comparison["verdict"])


RUN = {"program_saved": case_program_saved, "onnx": case_onnx, "sequential": case_sequential,
       "session": case_session}


def main(argv):
    if len(argv) not in (4, 5):
        print("usage: run_cases.py <cases.json> <out_dir> <case_id> [<peer_models_dir>]", file=sys.stderr)
        return 2
    cases_path, out, case_id = argv[1], argv[2], argv[3]
    peer = argv[4] if len(argv) == 5 else None
    with open(cases_path) as f:
        spec = json.load(f)
    case = next((c for c in spec["cases"] if c["id"] == case_id), None)
    if case is None:
        print("run_cases: no case %r" % case_id, file=sys.stderr)
        return 2
    models = os.path.join(out, "models")
    os.makedirs(models, exist_ok=True)
    arrays = Arrays(spec["arrays"])

    def put(name, value):
        with open(os.path.join(out, "%s.%s.value" % (case_id, name)), "w") as f:
            f.write(str(value) + "\n")

    status, rc = "ok", 0
    try:
        if case["kind"] == "peer":
            case_peer(case, arrays, models, put, peer, out)
        elif case["kind"] == "pretrained":
            case_pretrained(case, arrays, models, put, spec)
        else:
            RUN[case["kind"]](case, arrays, models, put)
    except Skipped as e:
        status = "skipped: %s" % e
    except Exception as e:  # noqa: BLE001 - the case's text is its record
        status, rc = "%s: %s" % (type(e).__name__, e), 1
    with open(os.path.join(out, case_id + ".status"), "w") as f:
        f.write(status)
    print("custom_models: %s %s" % (case_id, status if status != "ok" else "ok"))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
