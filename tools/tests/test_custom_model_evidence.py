# SPDX-License-Identifier: Apache-2.0
"""tools/ops/custom_model_evidence.py `compare` (xlang_identity's compare with the custom-model words) can fail: two
devices whose digests agree give rc 0 and MATCH cells; one differing digest gives rc 1 and a DIFFER cell; a core verdict
that is not MATCH gives rc 1 even when it is the only cell; one ok cell of a digest row compares nothing (rc 1); a
failed case fails the compare; the peer rows are expected only once some run verified a peer; the record directory
keeps its README.md and holds the last comparison only. The cases file is the committed one: every case has outputs
and every verdict kind is a known one. No library, no runner: the rows are written here. (The module is loaded by
path.)"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("custom_model_evidence_under_test",
                                               ROOT / "tools/ops/custom_model_evidence.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)

D1 = "c" * 64
D2 = "c" * 63 + "d"


def spec():
    return ce.load_cases()


def values(override=None, peer=False):
    """{(case, output): value} of every case of the committed cases file: digests D1, verdicts MATCH."""
    out = {}
    for cid, name, kind in ce.outputs_of(spec(), peer=None):
        is_peer = cid.startswith("peer_")
        if is_peer and not peer:
            continue
        out[(cid, name)] = "MATCH" if kind in ce.VERDICT_KINDS else D1
    out.update(override or {})
    return out


def write_run(d, device, vals, host="hostA", status=None, failed=False):
    d.mkdir(parents=True)
    rows = []
    for cid, name, kind in ce.outputs_of(spec(), peer=None):
        st = (status or {}).get((cid, name))
        if (cid, name) not in vals:
            st = st or "skipped: no peer run given"
        st = st or "ok"
        v = vals.get((cid, name)) if st == "ok" else None
        rows.append(dict(case=cid, output=name, language=ce.ADAPTER, device=device, mode="identical", dtype=kind,
                         status=st, value=v, sha256=v, host=host))
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    box = dict(host=host, device=device, mode="identical", langs=[ce.ADAPTER],
               languages={ce.ADAPTER: dict(state="run_failed" if failed else "ran", rc=1 if failed else 0, why="")})
    (d / "box.json").write_text(json.dumps(box))
    return d


def compare(tmp_path, dirs, record="record"):
    class Args:
        pass
    args = Args()
    args.dirs = [str(d) for d in dirs]
    args.write = str(tmp_path / record)
    return ce.cmd_compare(args)


def test_cases_file_is_complete():
    s = spec()
    assert s["cases"] and all(c["outputs"] for c in s["cases"])
    kinds = {o["kind"] for c in s["cases"] for o in c["outputs"]}
    assert kinds <= {"digest", "report", "verdict", "own_verdict"}
    assert {c["kind"] for c in s["cases"]} <= {"program_saved", "onnx", "sequential", "session", "peer"}
    # the paper's six imported models, one case each
    assert len([c for c in s["cases"] if c["kind"] == "onnx"]) == 6
    for c in s["cases"]:
        for a in (c.get("inputs") or {}).values():
            assert a in s["arrays"], (c["id"], a)


def test_equal_devices_match(tmp_path):
    a = write_run(tmp_path / "cpu", "cpu", values())
    b = write_run(tmp_path / "gpu", "sm_89", values())
    assert compare(tmp_path, [a, b]) == 0
    md = (tmp_path / "record/table.md").read_text()
    assert "Custom-model identity table" in md and "| cpu | sm_89 |" in md
    assert "**DIFFER**" not in md and "| MATCH |" in md


def test_one_differing_digest_fails(tmp_path):
    a = write_run(tmp_path / "cpu", "cpu", values())
    b = write_run(tmp_path / "gpu", "sm_89", values({("onnx_resnet18", "output0"): D2}))
    assert compare(tmp_path, [a, b]) == 1
    table = json.loads((tmp_path / "record/table.json").read_text())
    row = next(t for t in table["rows"] if t["case"] == "onnx_resnet18")
    assert row["differs"] == ["sm_89"]
    assert "**DIFFER**" in (tmp_path / "record/table.md").read_text()


def test_verdict_must_be_match_even_alone(tmp_path):
    a = write_run(tmp_path / "cpu", "cpu", values())
    b = write_run(tmp_path / "metal", "metal", values({("peer_program", "verify"): "DIFFER"}, peer=True))
    assert compare(tmp_path, [a, b]) == 1
    table = json.loads((tmp_path / "record/table.json").read_text())
    assert any("peer_program.verify" in p and "not MATCH" in p for p in table["problems"])
    # the same peer verdict MATCH on its one device is enough
    c = write_run(tmp_path / "metal2", "metal", values(peer=True), host="hostB")
    assert compare(tmp_path, [a, c], "record2") == 0


def test_one_cell_of_a_digest_compares_nothing(tmp_path):
    a = write_run(tmp_path / "cpu", "cpu", values())
    assert compare(tmp_path, [a]) == 1


def test_failed_case_fails(tmp_path):
    a = write_run(tmp_path / "cpu", "cpu", values(), status={("onnx_smollm2", "output0"): "failed: KeyError: x"})
    b = write_run(tmp_path / "gpu", "sm_89", values(), failed=True)
    assert compare(tmp_path, [a, b]) == 1
    assert "FAIL" in (tmp_path / "record/table.md").read_text()


def test_peer_rows_expected_only_after_a_peer_run(tmp_path):
    a = write_run(tmp_path / "cpu", "cpu", values())
    b = write_run(tmp_path / "gpu", "sm_89", values())
    pairs = ce.expected_pairs(spec(), [a, b])
    assert not [p for p in pairs if p[0].startswith("peer_")]
    c = write_run(tmp_path / "metal", "metal", values(peer=True))
    pairs = ce.expected_pairs(spec(), [a, b, c])
    assert ("peer_program", "verify", "verdict") in pairs


def test_record_keeps_readme_and_last_comparison_only(tmp_path):
    record = tmp_path / "record"
    record.mkdir()
    (record / "README.md").write_text("kept")
    a = write_run(tmp_path / "cpu", "cpu", values())
    b = write_run(tmp_path / "gpu", "sm_89", values())
    assert compare(tmp_path, [a, b]) == 0
    c = write_run(tmp_path / "gpu2", "sm_80", values(), host="hostC")
    assert compare(tmp_path, [a, c]) == 0
    assert (record / "README.md").read_text() == "kept"
    assert (record / "hostC-sm_80").is_dir() and not (record / "hostA-sm_89").exists()
