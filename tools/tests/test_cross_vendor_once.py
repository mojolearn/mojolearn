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
    for word in ("rehearse [--column cpu|gpu]", "prepare <commit> <worktree>", "train <commit>",
                 "record <commit> --tag", "transformer", "cross=rehearsal", "tamper=yes", "--timeout S",
                 "THE REQUIRED REHEARSAL IS --column gpu", "Apple GPU", "never sufficient"):
        assert word in r.stdout, word


def test_refusals_say_what_is_missing():
    assert "prepare <commit> <worktree>" in _run("prepare").stderr
    assert "train <commit>" in _run("train").stderr
    assert "record <commit> --tag" in _run("record", "HEAD").stderr
    assert "--port is a number" in _run("train", "HEAD", "--port", "x").stderr
    assert "--port is 1024 .." in _run("train", "HEAD", "--port", "80").stderr
    assert "--port is 1024 .." in _run("rehearse", "--port", "65533").stderr
    assert "--wait-min is a number" in _run("train", "HEAD", "--wait-min", "soon").stderr
    assert "--column is cpu or gpu" in _run("rehearse", "--column", "metal").stderr
    assert "--timeout is a number of seconds" in _run("train", "HEAD", "--timeout", "1h").stderr
    assert "--timeout is 60 seconds or more" in _run("rehearse", "--timeout", "5").stderr
    assert "no commit nosuchcommit here" in _run("train", "nosuchcommit").stderr
    assert "plan | rehearse | prepare" in _run("rent").stderr


def test_the_scripts_use_no_gnu_only_forms():
    """The driver runs on the Mac (bash 3.2, BSD grep / sed / date), the job also there in a rehearsal: no GNU-only
    grep word boundary or alternation in a basic pattern, no in-place sed, no GNU date or readlink forms, no `wait -n`
    (bash 4.3)."""
    for path in (DRIVER, JOB):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#", 1)[0] if not line.lstrip().startswith("#") else ""
            for bad in ("\\b", "\\|", "sed -i", "date -d", "readlink -f", "wait -n", "declare -A", "mapfile", "${!"):
                assert bad not in code, f"{path.name}:{n} uses {bad!r}: {line.strip()}"


def test_nothing_runs_it_automatically():
    """Ad hoc only: no release step, CI workflow, verify lane, box tier or check tier names the test's command, its job
    or its C function (the callers are the test's own files and the documents that describe it)."""
    allowed = {"tools/ops/cross_vendor_once.sh", "tools/ops/cross_vendor_once_job.sh", "tools/tests/test_cross_vendor_once.py",
               "tests/native/cross_vendor_once.mojo"}
    words = ("cross_vendor_once", "mojolearn_verify_multi_gpu")
    bases = ("tools/release_capi.py", "tools/release_changed.py", "tools/release_core_columns.py", "tools/release_tool",
             "tools/gha_release_box.sh", ".github/workflows", "src/core/schema/verify_lanes.d", "tools/ops/check_tiers.py",
             "tools/ops/capi_gpu_gate_job.sh", "tools/ops/cpu_box_checks_job.sh", "tools/ops/native_checks_gpu_job.sh")
    for base in bases:
        path = ROOT / base
        assert path.exists(), f"{base} is gone: name the file that now does its part"
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for f in files:
            rel = str(f.relative_to(ROOT))
            if rel in allowed:
                continue
            text = f.read_text(errors="replace")
            for word in words:
                assert word not in text, f"{rel} names {word}: the cross-vendor test is run on request only"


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


def _record(commit, status="PASS", form="cross-vendor", cases=("cross_vendor.transformer",
                                                                 "distributed.uninterrupted_replay"), first="MATCH"):
    return {"format": "mojolearn-cross-vendor-training/1", "form": form, "commit": commit, "status": status,
            "cases": [{"case": c, "verdict": first if i == 0 else "MATCH"} for i, c in enumerate(cases)]}


def test_record_copies_only_a_passing_cross_vendor_record_of_the_commit(tmp_path):
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    target = ROOT / "docs/verification/cross-vendor-training.json"
    before = target.read_bytes() if target.is_file() else None
    try:
        r = _run("record", head, "--tag", "t", env=_fake_python(tmp_path / "a", _record(head, status="FAIL")))
        assert r.returncode == 2 and "does not say PASS" in r.stderr
        r = _run("record", head, "--tag", "t", env=_fake_python(tmp_path / "b", _record(head, form="os processes")))
        assert r.returncode == 2 and "not of the cross-vendor form" in r.stderr
        r = _run("record", head, "--tag", "t", env=_fake_python(tmp_path / "r", _record(head, form="rehearsal")))
        assert r.returncode == 2 and "a rehearsal is never recorded" in r.stderr
        r = _run("record", head, "--tag", "t", env=_fake_python(tmp_path / "c", _record("0" * 40)))
        assert r.returncode == 2 and "is not of commit" in r.stderr
        r = _run("record", head, "--tag", "t",
                 env=_fake_python(tmp_path / "e", _record(head, cases=("distributed.uninterrupted_replay",))))
        assert r.returncode == 2 and "holds no transformer case" in r.stderr
        r = _run("record", head, "--tag", "t", env=_fake_python(tmp_path / "n", _record(head, first="NOT_ON_COLUMN")))
        assert r.returncode == 2 and "the transformer case is NOT_ON_COLUMN, not MATCH" in r.stderr
        assert before is None or target.read_bytes() == before, "a refused record changed the repository's"
        assert before is not None or not target.exists(), "a refused record was written"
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


def test_the_driver_and_the_job_name_the_same_cases_and_ports():
    """The cases are named once, in the driver, and passed to every roles job; each takes two ports (the transformer's
    two Coordinator sessions), the tunnel carries all of them."""
    driver, job = DRIVER.read_text(), JOB.read_text()
    assert 'CASES="0,1,2"' in driver and "NPORTS=6" in driver
    assert driver.count("XV_CASES=") >= 3   # the pod's roles, the droplet's roles, the rehearsal
    assert "XV_CASES:?" in job and "PORT + 2 * case_" in job
    assert "trap close_all EXIT" in driver and "trap stop_roles EXIT" in job
    # both machines' roles get the same join timeout, and the droplet starts only once the pod runs its job
    assert driver.count("XV_TIMEOUT=$xt") == 2
    assert driver.index("runs: the droplet's roles start now") < driver.index("XV_ROLES=worker:1,reference:1")
