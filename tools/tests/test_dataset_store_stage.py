# SPDX-License-Identifier: Apache-2.0
"""tools/dataset_store.sh staging, with a fake `aws`, `ssh` and `curl` (no network, no R2, no box): `stage` and
`box-cmd` (the presigned URL never in an argument list or a log, the credentials never leave the Mac side, a file at
its pins is kept, a partial or wrong file is never taken, an interrupted transfer resumes, one failed key fails the
call after the others finished, an unpinned key is refused before any box is reached, a box home other than /root
and one with a space), `release-keys` (every file of the two release checks' tables, each pinned) and `release-job`
(the one rule of which submits stage the release files; tools/nvidia_central.sh and tools/do_amd_steward.sh ask it).

The fake ssh runs the remote command here, so "the box" is a scratch directory (MOJOLEARN_STAGE_BOX_HOME). Each test
uses only its own temporary directory; pytest runs them in one process in seconds (tools/run_tool_tests.sh splits the
tool tests across the cores by file).

    python3 -m pytest -q tools/tests/test_dataset_store_stage.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "dataset_store.sh"
SIGNATURE = "SECRETSIG0123456789"
SECRET = "topsecretvalue/123"
#: the shells the script must run under: POSIX sh (bash 3.2 on macOS), bash, and dash where present
SHELLS = [s for s in ("sh", "bash", "dash") if shutil.which(s)]
KEYS = ["models/custom_models/hf_tokenizers/t-a.json", "models/custom_models/hf_tokenizers/t-b.json",
        "models/custom_models/t-c.onnx"]

FAKE_AWS = """#!/bin/sh
printf '%s\\n' "$*" >> "$FAKE_LOG/aws.argv"
[ "$1 $2" = "s3 presign" ] || exit 2
key=${3#s3://*/}
[ ! -e "$FAKE_STORE/$key.nopresign" ] || { echo "presign refused" >&2; exit 1; }
echo "https://fake-r2.invalid/$key?X-Amz-Credential=AKFAKE&X-Amz-Signature=""" + SIGNATURE + """"
"""

FAKE_SSH = """#!/bin/sh
printf '%s\\n' "$*" >> "$FAKE_LOG/ssh.argv"
while [ $# -gt 0 ]; do case "$1" in -o|-p|-i) shift 2 ;; -*) shift ;; *) break ;; esac; done
shift
exec sh -c "$*"
"""

FAKE_CURL = """import os, sys
log = os.environ["FAKE_LOG"]
with open(os.path.join(log, "curl.argv"), "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
args, url, out, resume, i = sys.argv[1:], None, None, False, 0
while i < len(args):
    a = args[i]
    if a == "-K":
        text = sys.stdin.read() if args[i + 1] == "-" else open(args[i + 1]).read()
        for line in text.splitlines():
            if line.strip().startswith("url"):
                url = line.split("=", 1)[1].strip().strip('"')
        i += 2
    elif a in ("-o", "-C", "--retry", "--retry-delay"):
        if a == "-o":
            out = args[i + 1]
        if a == "-C":
            resume = args[i + 1] == "-"
        i += 2
    else:
        if a.startswith("http"):
            url = a
        i += 1
key = url.split("fake-r2.invalid/", 1)[1].split("?", 1)[0]
store = os.environ["FAKE_STORE"]
data = open(os.path.join(store, key), "rb").read()
start = os.path.getsize(out) if resume and os.path.exists(out) else 0
fail = os.path.exists(os.path.join(store, key + ".fail"))
end = max(start, len(data) // 2) if fail else len(data)
with open(out, "ab" if start else "wb") as f:
    f.write(data[start:end])
with open(os.path.join(log, "curl.fetches"), "a") as f:
    f.write("%s %d %d\\n" % (key, start, end))
sys.exit(18 if fail else 0)
"""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def store(tmp_path):
    """A fake R2 (FAKE_STORE), a manifest pinning KEYS, fake aws/ssh/curl on PATH, a Mac HOME and a box home with a
    space; returns (env, box root of the models, the bytes by key, the log directory)."""
    bin_dir, log, fake, home = tmp_path / "bin", tmp_path / "log", tmp_path / "r2", tmp_path / "home"
    box = tmp_path / "box home"
    for d in (bin_dir, log, fake, home, box):
        d.mkdir()
    (bin_dir / "aws").write_text(FAKE_AWS)
    (bin_dir / "ssh").write_text(FAKE_SSH)
    (bin_dir / "curl").write_text("#!" + sys.executable + "\n" + FAKE_CURL)
    for name in ("aws", "ssh", "curl"):
        (bin_dir / name).chmod(0o755)
    blobs, rows = {}, []
    for n, key in enumerate(KEYS):
        data = (("file %d " % n) * (300 + 97 * n)).encode()
        blobs[key] = data
        (fake / key).parent.mkdir(parents=True, exist_ok=True)
        (fake / key).write_bytes(data)
        rows.append("%s\t%d\t%s\n" % (key, len(data), _sha(data)))
    (tmp_path / "manifest.tsv").write_text("".join(rows))
    (tmp_path / "r2").joinpath("creds").write_text(
        "R2_ACCOUNT_ID=acct\nR2_ACCESS_KEY_ID=AKFAKE\nR2_SECRET_ACCESS_KEY=%s\nR2_BUCKET=fakebucket\n" % SECRET)
    env = {"PATH": "%s:%s" % (bin_dir, os.environ.get("PATH", "")), "HOME": str(home), "TMPDIR": str(tmp_path),
           "FAKE_LOG": str(log), "FAKE_STORE": str(fake), "MOJOLEARN_R2_CREDS": str(fake / "creds"),
           "MOJOLEARN_DATASET_MANIFEST": str(tmp_path / "manifest.tsv"), "MOJOLEARN_STAGE_BOX_HOME": str(box)}
    return env, box / ".cache/mojolearn-evidence/custom_models", blobs, log


def _run(shell, env, *args, cwd=None):
    return subprocess.run([shell, str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=120,
                          cwd=cwd)


def _box_path(models: Path, key: str) -> Path:
    return models / key[len("models/custom_models/"):]


def _fetches(log: Path) -> list[str]:
    f = log / "curl.fetches"
    return f.read_text().splitlines() if f.exists() else []


@pytest.mark.parametrize("shell", SHELLS)
def test_stage_fetches_verifies_and_no_secret_reaches_an_argument_or_a_log(store, shell):
    env, models, blobs, log = store
    r = _run(shell, env, "stage", "-p 22 root@fakebox", *KEYS)
    assert r.returncode == 0, r.stderr
    assert "staged 3 key(s)" in r.stdout
    for key, data in blobs.items():
        assert _box_path(models, key).read_bytes() == data
        assert not Path(str(_box_path(models, key)) + ".part").exists()
    curl_argv = (log / "curl.argv").read_text()
    assert curl_argv.count("-K -") == 3 and "fake-r2.invalid" not in curl_argv
    # every argument list the Mac side and the box gave (aws, ssh, curl) and everything printed
    for text in [r.stdout, r.stderr] + [p.read_text() for p in log.iterdir()]:
        assert SIGNATURE not in text and SECRET not in text


@pytest.mark.parametrize("shell", SHELLS)
def test_a_file_at_its_pins_is_kept_and_a_wrong_one_of_the_right_size_replaced(store, shell):
    env, models, blobs, log = store
    assert _run(shell, env, "stage", "root@fakebox", KEYS[0]).returncode == 0
    r = _run(shell, env, "stage", "root@fakebox", KEYS[0])
    assert r.returncode == 0 and "already staged" in r.stdout and len(_fetches(log)) == 1
    _box_path(models, KEYS[0]).write_bytes(b"x" * len(blobs[KEYS[0]]))
    assert _run(shell, env, "stage", "root@fakebox", KEYS[0]).returncode == 0
    assert _box_path(models, KEYS[0]).read_bytes() == blobs[KEYS[0]] and len(_fetches(log)) == 2


@pytest.mark.parametrize("shell", SHELLS)
def test_an_interrupted_transfer_is_never_taken_and_the_next_staging_resumes_it(store, shell):
    env, models, blobs, log = store
    fail = Path(env["FAKE_STORE"]) / (KEYS[1] + ".fail")
    fail.write_text("")
    r = _run(shell, env, "stage", "root@fakebox", KEYS[1])
    assert r.returncode != 0 and "staging FAILED: " + KEYS[1] in r.stderr
    final, part = _box_path(models, KEYS[1]), Path(str(_box_path(models, KEYS[1])) + ".part")
    assert not final.exists() and part.stat().st_size == len(blobs[KEYS[1]]) // 2
    fail.unlink()
    assert _run(shell, env, "stage", "root@fakebox", KEYS[1]).returncode == 0
    assert final.read_bytes() == blobs[KEYS[1]] and not part.exists()
    assert _fetches(log)[-1].split()[1] == str(len(blobs[KEYS[1]]) // 2)   # resumed where it stopped


@pytest.mark.parametrize("shell", SHELLS)
def test_a_part_of_the_wrong_bytes_is_dropped_and_never_moved_into_place(store, shell):
    env, models, blobs, log = store
    part = Path(str(_box_path(models, KEYS[2])) + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(b"y" * len(blobs[KEYS[2]]))   # the pinned size, the wrong bytes: hashed, refused, dropped
    r = _run(shell, env, "stage", "root@fakebox", KEYS[2])
    assert r.returncode != 0 and "sha256" in r.stderr
    assert not _box_path(models, KEYS[2]).exists() and not part.exists() and _fetches(log) == []
    assert _run(shell, env, "stage", "root@fakebox", KEYS[2]).returncode == 0
    assert _box_path(models, KEYS[2]).read_bytes() == blobs[KEYS[2]]


@pytest.mark.parametrize("shell", SHELLS)
def test_one_failed_key_fails_the_call_after_the_others_finish(store, shell):
    env, models, blobs, log = store
    (Path(env["FAKE_STORE"]) / (KEYS[0] + ".nopresign")).write_text("")
    r = _run(shell, env, "stage", "root@fakebox", *KEYS)
    assert r.returncode != 0 and "1 of 3 key(s) FAILED" in r.stderr and "presign FAILED: " + KEYS[0] in r.stderr
    assert not _box_path(models, KEYS[0]).exists()
    for key in KEYS[1:]:
        assert _box_path(models, key).read_bytes() == blobs[key]


@pytest.mark.parametrize("shell", SHELLS)
def test_an_unpinned_key_is_refused_before_any_box_is_reached(store, shell):
    env, models, blobs, log = store
    r = _run(shell, env, "stage", "root@fakebox", KEYS[0], "models/custom_models/not-pinned.onnx")
    assert r.returncode != 0 and "no pin for models/custom_models/not-pinned.onnx" in r.stderr
    assert not (log / "ssh.argv").exists() and not (log / "aws.argv").exists()


def test_box_cmd_writes_under_root_by_default_and_never_puts_the_url_in_an_argument(store):
    env, models, blobs, log = store
    env = dict(env)
    del env["MOJOLEARN_STAGE_BOX_HOME"]
    r = _run("sh", env, "box-cmd", KEYS[0])
    assert r.returncode == 0, r.stderr
    want = "/root/.cache/mojolearn-evidence/custom_models/hf_tokenizers/t-a.json"
    # tools/stage_from_r2.sh reads the box path as the first quoted /root path of this text
    first = r.stdout.split('"/root', 1)[1].split('"', 1)[0]
    assert "/root" + first == want
    curl_lines = [line for line in r.stdout.splitlines() if "curl " in line and not line.lstrip().startswith("#")]
    assert curl_lines and all("-K -" in line and "$URL" not in line.split("curl ", 1)[1] for line in curl_lines)
    assert 'mv -f "$part" "%s"' % want in r.stdout


def test_the_release_keys_are_every_file_of_the_two_tables_and_each_is_pinned():
    r = subprocess.run(["sh", str(SCRIPT), "release-keys"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    keys = r.stdout.split()
    cases = json.loads((ROOT / "tests/custom_models/cases.json").read_text())
    hf = json.loads((ROOT / "tests/custom_models/hf_tokenizers.json").read_text())
    files = [m["prepared"]["file"] for m in cases["pretrained"].values() if isinstance(m, dict) and "prepared" in m]
    references = [v["file"] for k, v in hf.items() if k.startswith("reference")]
    # (lane w507, 2026-12-19) the release checks read ONE small model and ONE tokenizer with its reference: the counts
    # are the tables' own, never a number written here
    assert len(references) >= 1 and len(files) >= 1
    files += references + [m["file"] for m in hf["models"].values()]
    assert sorted(keys) == sorted({"models/custom_models/" + f for f in files})
    assert len([k for k in keys if k.endswith(".onnx")]) == len([f for f in files if f.endswith(".onnx")]) >= 1
    assert len([k for k in keys if "/hf_tokenizers/" in k]) == len(hf["models"]) + len(references)
    pinned = {line.split("\t")[0] for line in
              (ROOT / "bench/results/dataset_store/manifest.tsv").read_text().splitlines() if line}
    missing = [k for k in keys if k not in pinned]
    assert not missing, "release files with no pin (hash and push them: tools/dataset_store.sh manifest, push): %s" % missing
    # each has its path by rule, under the box's models directory
    box = subprocess.run(["sh", str(SCRIPT), "box-cmd", keys[0]], capture_output=True, text=True, timeout=60)
    assert '"/root/.cache/mojolearn-evidence/custom_models/%s"' % keys[0][len("models/custom_models/"):] in box.stdout


@pytest.mark.parametrize("words, stages", [
    (["cpu_box_checks_job.sh", "CPU_CHECK_TIER=release"], True),
    (["cpu_box_checks_job.sh", "CPU_CHECK_TIER=affected"], False),
    (["cpu_box_checks_job.sh", "CPU_CHECK_TIER=main", "CPU_CHECK_SHA=abc"], False),
    (["cpu_box_checks_job.sh", "CPU_CHECK_TIER=suite", "MOJOLEARN_RELEASE_RECORD=1", "NC_FILTER=release_%"], True),
    (["cpu_box_checks_job.sh", "CPU_CHECK_TIER=suite", "MOJOLEARN_RELEASE_RECORD=1",
      "NC_FILTER=release_byte_lm_check"], False),
    (["native_checks_gpu_job.sh"], True),
    (["native_checks_gpu_job.sh", "NC_FILTER=spectral_%"], False),
    (["native_checks_gpu_job.sh", "NC_FILTER=spectral_%,release_hf%"], True),
    (["native_checks_gpu_job.sh", "NC_FILTER=%"], True),
    (["native_checks_gpu_job.sh", "NC_KEYS_ONLY=1"], False),
    (["release_core_columns.py"], True),
    (["capi_gpu_gate_job.sh"], True),   # (lane w507) the gate alone runs the device column's checks
    (["capi_build_job.sh", "CAPI_SHA=abc"], False),
    # (lane w507, 2026-12-19) a filter quoted on the command line still matches the release checks
    (["MOJOLEARN_RESULTS_DIR=/r NC_FILTER='release_%' bash tools/ops/native_checks_gpu_job.sh"], True),
    (["MOJOLEARN_RESULTS_DIR=/r NC_FILTER=\"release_hf%\" bash tools/ops/native_checks_gpu_job.sh"], True),
    (["MOJOLEARN_RESULTS_DIR=/r NC_FILTER='spectral_%' bash tools/ops/native_checks_gpu_job.sh"], False),
    # tools/do_amd_steward.sh run: the whole command as one word
    (["MOJOLEARN_RESULTS_DIR=/r NC_FILTER=release_pretrained_check bash tools/ops/native_checks_gpu_job.sh"], True),
    (["MOJOLEARN_RESULTS_DIR=/r bash tools/ops/" "other_job.sh"], False),
])
def test_release_job_is_the_one_rule_of_which_submits_stage(tmp_path, words, stages):
    # a file in the working directory that a glob would expand to: the words are read with pathname expansion off
    (tmp_path / "release_pretrained_check").write_text("")
    r = subprocess.run(["sh", str(SCRIPT), "release-job", *words], capture_output=True, text=True, timeout=60,
                       cwd=tmp_path)
    assert r.returncode == (0 if stages else 1), (words, r.stderr)


def test_both_submits_ask_the_one_rule_and_refuse_on_a_failed_staging():
    central = (ROOT / "tools/nvidia_central.sh").read_text()
    steward = (ROOT / "tools/do_amd_steward.sh").read_text()
    assert 'dataset_store.sh" release-job "$(basename "$script")" $jobenv; then' in central
    assert 'dataset_store.sh" release-job "$cmd"; then' in steward
    for text in (central, steward):
        assert 'stage-release "$SSH_OPTS' in text and "release_core_columns.py)" not in text
    assert "nothing was queued" in central.split('stage-release "$SSH_OPTS', 1)[1].split("fi\n", 1)[0]
    assert "nothing ran" in steward.split('stage-release "$SSH_OPTS', 1)[1].split("fi\n", 1)[0]


@pytest.mark.parametrize("shell", SHELLS)
def test_a_missing_manifest_is_said_first_and_both_submits_print_the_first_lines(store, shell, tmp_path):
    """(w496, 2026-12-18) both 0.9.1 gate submits failed with only "could not be staged": the cause, "no
    .../manifest.tsv; run 'manifest' first" (the release worktree was a lean one, with no bench/results/), was the
    log's first line and matched none of the words the callers grepped for. The callers print the first lines."""
    env, models, blobs, log = store
    env = dict(env, MOJOLEARN_DATASET_MANIFEST=str(tmp_path / "absent" / "manifest.tsv"))
    r = _run(shell, env, "stage-release", "-p 22 root@fakebox")
    assert r.returncode != 0
    first = r.stderr.splitlines()[:12]
    assert any("absent/manifest.tsv; run 'manifest' first" in ln for ln in first), r.stderr
    assert not (log / "ssh.argv").exists()
    for name, words in (("nvidia_central.sh", "nothing was queued"), ("do_amd_steward.sh", "nothing ran")):
        block = (ROOT / "tools" / name).read_text().split('stage-release "$SSH_OPTS', 1)[1].split("fi\n", 1)[0]
        head = block.index("sed -n '1,12p' \"$TMPD/stage-release.log\"")
        assert head < block.index("die ") and words in block and "its lines above" in block


def test_a_lean_worktree_keeps_the_dataset_pins(tmp_path):
    """tools/lean_worktree.sh leaves bench/results/ out but keeps bench/results/dataset_store/ (manifest.tsv, groups/,
    repo-data/), which tools/dataset_store.sh stage-release reads when a release gate is submitted from it."""
    if not shutil.which("git") or not shutil.which("bash"):
        pytest.skip("needs git and bash")
    repo, wt = tmp_path / "repo", tmp_path / "wt"
    files = ["src/a.txt", "bench/results/dataset_store/manifest.tsv", "bench/results/dataset_store/groups/g.txt",
             "bench/results/dataset_store/repo-data/r.txt", "bench/results/old-run/log.txt",
             "bench/results/bench_board/m3ultra-0834/board.json", "verification/records/rec.json"]
    for f in files:
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text(f + "\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t.invalid", "-c", "commit.gpgsign=false"]
    # no inherited GIT_* (a git hook running these tests sets GIT_DIR, GIT_INDEX_FILE, ...: they would point the
    # scratch init, commit and worktree add at the real repository)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "x"],
                 ["branch", "lane"]):
        subprocess.run(git + args, cwd=repo, env=env, check=True, capture_output=True)
    r = subprocess.run(["bash", str(ROOT / "tools" / "lean_worktree.sh"), str(wt), "lane"], cwd=repo, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    for f in files:
        kept = not f.startswith(("bench/results/old-run/", "verification/records/"))
        assert (wt / f).is_file() == kept, f
