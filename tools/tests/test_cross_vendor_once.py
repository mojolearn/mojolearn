# SPDX-License-Identifier: Apache-2.0
"""tools/ops/cross_vendor_once.sh and tools/ops/cross_vendor_once_job.sh (lane w507, 2026-12-19): the one-time
cross-vendor test's driver and box job. No box, no network: `plan`, the refusals (asserted by message) and `record`
over a fetched record that a stand-in `python3` writes. The roles and the verdict are the core's and run on the two
machines only."""
import json
import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "tools/ops/cross_vendor_once.sh"
JOB = ROOT / "tools/ops/cross_vendor_once_job.sh"


def _run(*args, env=None):
    return subprocess.run(["bash", str(DRIVER), *args], capture_output=True, text=True, timeout=60, cwd=ROOT,
                          env=dict(os.environ, **(env or {})))


def test_plan_names_every_step_and_runs_nothing():
    r = _run("plan")
    assert r.returncode == 0
    for word in ("prepare <commit> <worktree>", "train <commit>", "record <commit> --tag"):
        assert word in r.stdout


def test_refusals_say_what_is_missing():
    assert "prepare <commit> <worktree>" in _run("prepare").stderr
    assert "train <commit>" in _run("train").stderr
    assert "record <commit> --tag" in _run("record", "HEAD").stderr
    assert "--port is a number" in _run("train", "HEAD", "--port", "x").stderr
    assert "plan | prepare" in _run("rent").stderr


def test_it_rents_nothing_and_never_names_an_apple_machine():
    text = DRIVER.read_text() + JOB.read_text()
    for line in text.splitlines():
        if "nvidia_central.sh up" in line or "do_amd_steward.sh up" in line:
            # named only in a comment or in the words that tell the orchestrator how to bring a machine up
            assert line.lstrip().startswith("#") or "die " in line, line
    assert "dev_pod.sh up" not in text and "runpodctl" not in text
    for apple in ("mac1.", "mac2.", "macstadium", "scaleway", "allocate-hosts"):
        assert apple not in text.lower()


def _fake_python(tmp_path, record):
    """A `python3` that, for `tools/box_persist.py fetch ... --dest D`, writes RECORD as D/job/record.json."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)   # (each case has its own directory under the test's)
    payload = tmp_path / "record.json"
    payload.write_text(json.dumps(record, indent=1))   # `"key": "value"`, as the core writes its documents
    fake = bin_dir / "python3"
    fake.write_text("#!/bin/bash\n"
                    "dest=''\nwhile [ $# -gt 0 ]; do [ \"$1\" = --dest ] && dest=$2; shift; done\n"
                    f"mkdir -p \"$dest/job\" && cp {payload} \"$dest/job/record.json\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return {"PATH": f"{bin_dir}:{os.environ['PATH']}", "MOJOLEARN_EVIDENCE": str(tmp_path / "ev")}


def _record(commit, status="PASS", form="cross-vendor"):
    return {"format": "mojolearn-cross-vendor-training/1", "form": form, "commit": commit, "status": status,
            "cases": []}


def test_record_copies_only_a_passing_cross_vendor_record_of_the_commit(tmp_path):
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    target = ROOT / "docs/verification/cross-vendor-training.json"
    before = target.read_bytes() if target.is_file() else None
    try:
        r = _run("record", head, "--tag", "t", env=_fake_python(tmp_path / "a", _record(head, status="FAIL")))
        assert r.returncode == 2 and "does not say PASS" in r.stderr
        r = _run("record", head, "--tag", "t", env=_fake_python(tmp_path / "b", _record(head, form="os processes")))
        assert r.returncode == 2 and "not of the cross-vendor form" in r.stderr
        r = _run("record", head, "--tag", "t", env=_fake_python(tmp_path / "c", _record("0" * 40)))
        assert r.returncode == 2 and "is not of commit" in r.stderr
        r = _run("record", head, "--tag", "t", env=_fake_python(tmp_path / "d", _record(head)))
        assert r.returncode == 0, r.stderr
        assert json.loads(target.read_text())["status"] == "PASS"
    finally:
        if before is None:
            target.unlink(missing_ok=True)
        else:
            target.write_bytes(before)


def test_job_refuses_without_its_words(tmp_path):
    r = subprocess.run(["bash", str(JOB)], capture_output=True, text=True, timeout=60, cwd=ROOT,
                       env=dict(os.environ, MOJOLEARN_RESULTS_DIR=str(tmp_path)))
    assert r.returncode != 0 and "XV_STEP" in r.stderr
