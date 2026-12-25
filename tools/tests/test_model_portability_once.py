# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE SAVED-MODEL PORTABILITY TEST (a model trained and saved on one vendor's GPU, loaded on another vendor's).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/model-portability.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier.
# ============================================================================================================
"""The saved-model portability test's command, compare and record (lane w901, 2026-12-25), with no box, no library and
no network: `plan` and the refusals, the shell forms, that nothing automatic runs it, every rule of the compare over
made-up stage documents (each wrong document FAILS, by its words), the record's refusals and the byte the fault arm
flips. The models themselves are trained, saved and loaded only by the test."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import once_tests  # noqa: E402  (the one-time tests' shared checks)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import model_portability_once as mp  # noqa: E402

DRIVER = ROOT / "tools/ops/model_portability_once.sh"
CONTROLLER = ROOT / "tools/ops/model_portability_once.py"
DOC = ROOT / "docs/verification/MODEL_PORTABILITY_ONCE.md"
NOTICE = (
    "THE SAVED-MODEL PORTABILITY TEST (a model trained and saved on one vendor's GPU, loaded on another vendor's).",
    "ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.",
    "It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository",
    "(docs/verification/model-portability.json), where the release archive (and so Zenodo) holds it.",
    "Do NOT add it to CI, to verify, to the release tool or to any tier.",
)
COMMIT = "a" * 40


def _run(*args):
    return subprocess.run(["bash", str(DRIVER), *args], capture_output=True, text=True, timeout=60, cwd=ROOT)


def test_plan_names_every_step_and_runs_nothing():
    r = _run("plan")
    assert r.returncode == 0
    for word in ("rehearse [--source D]", "save --device D --commit C --out DIR", "load --device D --commit C --from",
                 "--tamper, THE FAULT ARM", "compare MUST FAIL", "record --commit C --verdict FILE", "MP_STAGE"):
        assert word in r.stdout, word


def test_refusals_say_what_is_missing():
    assert "save --device D --commit C --out DIR" in _run("save").stderr
    assert "load --from SAVE_DIR" in _run("load", "--device", "cpu", "--commit", "HEAD", "--out", "x").stderr
    assert "--tamper is the load stage's" in _run("save", "--device", "cpu", "--commit", "HEAD", "--out", "x",
                                                  "--tamper").stderr
    assert "a device is cpu, nvidia, amd or apple, not metal" in _run("rehearse", "--target", "metal").stderr
    assert "--url is the https download base" in _run("save", "--url", "ftp://x").stderr
    assert "compare --commit C --source D" in _run("compare").stderr
    assert "record --commit C --verdict FILE" in _run("record").stderr
    assert "no commit nosuchcommit here" in _run("record", "--commit", "nosuchcommit", "--verdict", "x").stderr
    assert "plan | rehearse | save | load | compare | record" in _run("rent").stderr


def test_every_file_opens_with_the_one_time_notice():
    for path in (DRIVER, CONTROLLER, DOC, Path(__file__).resolve()):
        head = path.read_text()[:3000]
        for line in NOTICE:
            assert line in head, "%s does not open with: %s" % (path.name, line)


def test_the_script_uses_no_gnu_only_forms():
    assert once_tests.gnu_only_forms((DRIVER,)) == []


def test_nothing_runs_it_automatically():
    found = once_tests.automatic_callers(("model_portability_once", "model-portability.json"))
    assert found == [], "the saved-model portability test is run on request only: %s" % found


def test_it_rents_nothing_and_names_no_apple_rental():
    text = (DRIVER.read_text() + CONTROLLER.read_text()).lower()
    for word in ("nvidia_central.sh up", "do_amd_steward.sh up", "dev_pod.sh", "runpodctl", "mac1.", "mac2.",
                 "macstadium", "scaleway", "allocate-hosts"):
        assert word not in text, word


# ---------------------------------------------------------------- the compare over made-up stages


def _outputs(name):
    return {"logits": {"shape": [2, 3], "dtype": "<f4", "digest": ("%x" % len(name)) * 64, "sha256": "5" * 64}}


def _stage(stage, device):
    parts = {}
    for part in mp.PARTS[stage]:
        for name, spec in mp.MODELS.items():
            row = {"ran_on": mp.DEVICES[device], "outputs": _outputs(name), "seconds": 1.0, "peak_mb": 9}
            if part != "scratch":
                row.update(file=spec["file"], file_bytes=100, file_sha256="7" * 64)
            if part == "load" and spec["report"]:
                row["report"] = {"verdict": "MATCH", "notes": []}
            if part == "tamper":
                row.pop("outputs"), row.pop("ran_on")
                row.update(file_sha256="8" * 64, flipped="byte 7", refused="ValueError: the file hash differs")
            parts.setdefault(part, {})[name] = row
    return {"format": mp.STAGE_FORMAT, "stage": stage, "device": device, "rehearsal": False, "commit": COMMIT,
            "date": "2026-12-25T00:00Z", "machine": {"gpu": device}, "package": {"from": "wheels", "files": []},
            "library": {"version": "0.9.2", "vendor": mp.DEVICES[device], "numeric_mode": "identical",
                        "schema_hash": 5}, "parts": parts}


@pytest.fixture
def stages():
    return {"save": _stage("save", "nvidia"), "load": _stage("load", "apple"), "tamper": _stage("tamper", "apple")}


def _judge(s, source="nvidia", target="apple", rehearsal=False, tamper=True):
    return mp.judge(s["save"], s["load"], s["tamper"] if tamper else None, COMMIT, source, target, rehearsal)


def _said(v):
    return " | ".join(v["findings"] + [f for m in v["models"] for f in m["findings"]])


def test_equal_stages_pass_and_every_model_is_judged(stages):
    v = _judge(stages)
    assert v["status"] == "PASS" and _said(v) == ""
    assert [m["model"] for m in v["models"]] == ["resnet18", "resnet18_imported", "logistic_regression",
                                                 "causal_transformer"]
    assert v["tampered"]["verdict"] == "FAIL" and v["tampered"]["caught"]


@pytest.mark.parametrize("name", sorted(mp.MODELS))
@pytest.mark.parametrize("part, key, words", [
    ("load", "digest", "the load on the target: logits's digest is"),
    ("load", "sha256", "the load on the target: logits's sha256 is"),
    ("load", "dtype", "the load on the target: logits's dtype is"),
    ("scratch", "digest", "the training from scratch on the target: logits's digest is")])
def test_one_different_output_fails(stages, name, part, key, words):
    stages["load"]["parts"][part][name]["outputs"]["logits"][key] = "f" * 64
    v = _judge(stages)
    assert v["status"] == "FAIL" and words in _said(v).replace("the import on", "the training from scratch on")
    assert [m["model"] for m in v["models"] if m["verdict"] == "DIFFER"] == [name]


def test_every_other_rule_fails_in_words(stages):
    def one(change, words, **how):
        s = copy.deepcopy(stages)
        change(s)
        v = _judge(s, **how)
        assert v["status"] == "FAIL" and words in _said(v), (words, _said(v))
    loads = lambda s: s["load"]["parts"]["load"]["resnet18"]   # noqa: E731
    one(lambda s: loads(s).update(file_sha256="9" * 64), "is not the file saved")
    one(lambda s: loads(s).update(file_bytes=99), "is not the file saved")
    one(lambda s: loads(s).update(ran_on="cpu"), "the load on the target ran on cpu, not metal")
    one(lambda s: loads(s).update(error="RuntimeError: x"), "the load on the target failed: RuntimeError: x")
    one(lambda s: loads(s).pop("outputs"), "gave no outputs to compare")
    one(lambda s: loads(s).update(report={"verdict": "DIFFER", "notes": []}), "the library's own report")
    one(lambda s: s["load"]["parts"]["load"].pop("resnet18"), "the load on the target has no row")
    one(lambda s: s["load"]["parts"]["scratch"].pop("resnet18"), "the training from scratch on the target has no row")
    one(lambda s: s["save"]["parts"]["save"].pop("causal_transformer"), "the save on the source has no row")
    one(lambda s: s["load"].update(commit="b" * 40), "the load stage is of commit")
    one(lambda s: s["load"].update(rehearsal=True), "the load stage is a rehearsal's")
    one(lambda s: s["load"]["library"].update(version="0.9.1"), "the load stage's library version is 0.9.1")
    one(lambda s: s["load"]["library"].update(schema_hash=6), "the load stage's library schema_hash is 6")
    one(lambda s: s["load"]["library"].update(vendor="cpu"), "the load stage's library is cpu")
    one(lambda s: s["load"]["library"].update(numeric_mode="fast"), "in fast mode")
    one(lambda s: None, "the load stage ran on apple, not amd", target="amd")
    one(lambda s: s["load"]["parts"].pop("scratch"), "the training from scratch on the target has no row")
    one(lambda s: s["load"]["parts"]["scratch"]["resnet18"].pop("outputs"), "gave no outputs to compare")
    one(lambda s: loads(s)["outputs"].update(extra=_outputs("x")["logits"]), "gave the outputs")


def test_one_vendor_is_no_claim_and_is_allowed_to_a_rehearsal():
    s = {k: _stage(k, "cpu") for k in mp.PARTS}
    v = _judge(s, "cpu", "cpu")
    assert v["status"] == "FAIL" and "of one vendor" in _said(v)
    v = _judge(s, "cpu", "cpu", rehearsal=True)
    assert v["status"] == "PASS" and v["form"] == "rehearsal"


def test_the_fault_arm_must_be_caught_beyond_the_files_hash(stages):
    row = stages["tamper"]["parts"]["tamper"]["resnet18"]
    row.pop("refused")
    row.update(outputs=_outputs("resnet18"), ran_on="metal")   # loaded, and the same answers: nothing saw the flip
    v = _judge(stages)
    assert v["status"] == "FAIL" and "a flipped weight byte was not caught: resnet18" in _said(v)
    row["outputs"]["logits"]["digest"] = "e" * 64               # loaded, and other answers: caught
    v = _judge(stages)
    assert v["status"] == "PASS" and v["tampered"]["models"][0]["caught_by"] == "the outputs differ"


def _write(tmp_path, stages):
    for what, doc in stages.items():
        (tmp_path / what).mkdir(exist_ok=True)
        (tmp_path / what / (what + ".json")).write_text(json.dumps(doc))


def _compare(tmp_path, *words):
    return mp.main(["compare", "--commit", COMMIT, "--source", "nvidia", "--target", "apple", "--save",
                    str(tmp_path / "save"), "--out", str(tmp_path / "v.json"), *words])


def test_the_compare_over_tampered_files_or_a_moved_digest_fails(tmp_path, stages, capsys):
    _write(tmp_path, stages)
    load, tamper = str(tmp_path / "load"), str(tmp_path / "tamper")
    assert _compare(tmp_path, "--load", load, "--tampered", tamper) == 0
    assert _compare(tmp_path, "--load", tamper) == 1
    assert "the library refused the file" in capsys.readouterr().out
    assert _compare(tmp_path, "--load", load, "--tamper-digest") == 1
    assert "digest is" in capsys.readouterr().out


def test_record_writes_only_the_claims_passing_verdict(tmp_path, stages, monkeypatch):
    monkeypatch.setattr(mp, "ROOT", tmp_path)
    monkeypatch.setattr(mp, "RECORD", tmp_path / "docs" / "model-portability.json")
    _write(tmp_path, stages)
    assert _compare(tmp_path, "--load", str(tmp_path / "load"), "--tampered", str(tmp_path / "tamper")) == 0
    good = json.loads((tmp_path / "v.json").read_text())

    def refused(change):
        v = copy.deepcopy(good)
        change(v)
        return mp.record_refusal(v, COMMIT)
    assert "a rehearsal is never recorded" in refused(lambda v: v.update(form="rehearsal"))
    assert "nvidia -> apple" in refused(lambda v: v.update(target="amd"))
    assert "it is of commit" in refused(lambda v: v.update(commit="b" * 40))
    assert "passing evidence only" in refused(lambda v: v.update(status="FAIL"))
    assert "without the fault arm" in refused(lambda v: v["stages"].pop("tamper"))
    assert "installed wheels" in refused(lambda v: v["stages"]["load"]["package"].update({"from": "checkout"}))
    assert "do not give the verdict" in refused(
        lambda v: v["stages"]["load"]["parts"]["load"]["resnet18"]["outputs"]["logits"].update(digest="f" * 64))
    assert "do not give the verdict" in refused(lambda v: v["models"].pop())
    assert "do not give the verdict" in refused(lambda v: v["stages"]["save"].update(rehearsal=True))
    assert not mp.RECORD.exists()
    assert mp.main(["record", "--verdict", str(tmp_path / "v.json"), "--commit", COMMIT]) == 0
    assert mp.RECORD.read_bytes() == (tmp_path / "v.json").read_bytes()


def test_the_fault_arm_flips_one_weight_byte_raw_or_hex():
    np = pytest.importorskip("numpy")
    weights = np.array([0.5, -3.25, 1.0, 2.0, -0.125, 0.75, 1.5, 0.25, 3.0, -1.0], dtype=np.float32)
    for body in (weights.tobytes(), weights.astype("<f8").tobytes(), weights.tobytes().hex().encode()):
        data = b"head" + body + b"tail"
        out, where = mp.flip_weight_byte(np, data, [weights])
        assert len(out) == len(data) and out != data and where.startswith("byte ")
        changed = [i for i in range(len(data)) if data[i] != out[i]]
        assert len(changed) == 1 and 4 <= changed[0] < 4 + len(body)
    with pytest.raises(RuntimeError, match="cannot flip one"):
        mp.flip_weight_byte(np, b"no weights here", [weights])


def test_the_fault_arm_takes_the_first_weights_the_file_holds():
    np = pytest.importorskip("numpy")
    absent, held = np.arange(9, dtype=np.float32) + 0.5, np.arange(20, dtype=np.float32) - 7.25
    out, _where = mp.flip_weight_byte(np, b"x" + held.tobytes(), [absent, held])
    assert out != b"x" + held.tobytes()


class _Model:
    def __init__(self, vendor, mode="identical"):
        self.vendor_used, self.numeric_mode_used = (lambda: vendor), (lambda: mode)


def test_a_model_that_ran_elsewhere_fails_the_stage_in_words():
    assert mp.ran_on(_Model("cuda"), "nvidia") == "cuda"
    with pytest.raises(RuntimeError, match="ran on cpu in identical mode, not on nvidia"):
        mp.ran_on(_Model("cpu"), "nvidia")
    with pytest.raises(RuntimeError, match="ran on metal in fast mode, not on apple"):
        mp.ran_on(_Model("metal", "fast"), "apple")


def test_the_memory_of_a_worker_is_the_measured_one_when_it_is_more(stages):
    assert mp.mb_per_worker({}) == mp.mb_per_worker(stages["save"]) == mp.MB_PER_WORKER
    stages["save"]["parts"]["save"]["resnet18"]["peak_mb"] = 3 * mp.MB_PER_WORKER
    assert mp.mb_per_worker(stages["save"]) == 3 * mp.MB_PER_WORKER


def test_the_imported_networks_file_is_the_pinned_one(tmp_path):
    rows = [line.split("\t") for line in (ROOT / "bench/results/dataset_store/manifest.tsv").read_text().splitlines()]
    assert [r[2] for r in rows if r[0] == "models/custom_models/resnet18.onnx"] == [mp.IMPORTED_SHA256]
    stage = ["stage", "--stage", "save", "--device", "cpu", "--commit", COMMIT, "--out", str(tmp_path / "o"),
             "--package", "installed", "--imported"]
    (tmp_path / "other.onnx").write_bytes(b"another file")
    for name in ("absent.onnx", "other.onnx"):   # (refused before anything is made or run)
        with pytest.raises(SystemExit):
            mp.main(stage + [str(tmp_path / name)])
    assert not (tmp_path / "o").exists()
