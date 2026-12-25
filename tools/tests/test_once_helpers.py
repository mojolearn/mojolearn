# SPDX-License-Identifier: Apache-2.0
"""tools/ops/once_packages.sh and tools/ops/once_driver.sh (lane w843, 2026-12-24): what the two one-time tests' jobs and
commands share. No box, no network: the queue's answer is a stand-in tools/nvidia_central.sh, the trees are small git
repositories of the test, a release is a directory curl reads as file://."""
import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import once_tests  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PACKAGES, DRIVER = ROOT / "tools/ops/once_packages.sh", ROOT / "tools/ops/once_driver.sh"
SHIM = ('say() { echo "$*"; }\n'
        'command -v sha256sum > /dev/null 2>&1 || sha256sum() { shasum -a 256 "$@"; }\n')


def _bash(source, script, *args, cwd=ROOT, env=""):
    return subprocess.run(["bash", "-c", "set -u\n%s%s. %s\n%s" % (SHIM, env, source, script), "_", *map(str, args)],
                          capture_output=True, text=True, timeout=60, cwd=cwd)


def _git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@localhost",
                        "-c", "commit.gpgsign=false", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_the_helpers_use_no_gnu_only_forms():
    assert once_tests.gnu_only_forms((PACKAGES, DRIVER)) == []


def test_a_candidates_download_base_must_name_the_commit():
    base, commit = "https://github.com/o/r/releases/download/release-candidate-0.9.2-", "a0bed0ba0e07" + "1" * 28
    assert _bash(PACKAGES, 'once_url_of_commit "$1" "$2"', base + "a0bed0ba0e07", commit).returncode == 0
    r = _bash(PACKAGES, 'once_url_of_commit "$1" "$2"', base + "b" * 12, commit)
    assert r.returncode == 1 and "holds the packages of commit " + "b" * 12 in r.stdout
    gates = "https://github.com/o/r/releases/download/gate-linux-0.9.2-"
    assert _bash(PACKAGES, 'once_url_of_commit "$1" "$2"', gates + "a0bed0ba0e07", commit).returncode == 0
    assert _bash(PACKAGES, 'once_url_of_commit "$1" "$2"', gates + "b" * 12, commit).returncode == 1
    assert _bash(PACKAGES, 'once_url_of_commit "$1" "$2"', "https://x/releases/download/v0.9.2/", commit).returncode == 0


def _release(tmp_path, spoil=False):
    rel = tmp_path / "release"
    rel.mkdir()
    lines = []
    for name in ("mojolearn-1-manylinux_x86_64.whl", "mojolearn-1-macosx_arm64.whl"):
        (rel / name).write_text(name)
        lines.append("%s  %s\n" % (hashlib.sha256(name.encode()).hexdigest(), name))
    if spoil:
        (rel / "mojolearn-1-manylinux_x86_64.whl").write_text("other bytes")
    (rel / "SHA256SUMS").write_text("".join(lines))
    return rel


def test_a_download_is_this_platforms_files_checked_against_their_sums(tmp_path):
    rel, dest = _release(tmp_path), tmp_path / "in"
    r = _bash(PACKAGES, 'once_download "$1" SHA256SUMS manylinux "$2"', "file://%s" % rel, dest)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (dest / "mojolearn-1-manylinux_x86_64.whl").is_file() and not (dest / "mojolearn-1-macosx_arm64.whl").exists()
    assert (dest / "SHA256SUMS").read_text().count("\n") == 1
    r = _bash(PACKAGES, 'once_download "$1" SHA256SUMS musllinux "$2"', "file://%s" % rel, dest)
    assert r.returncode == 1 and "names no musllinux file" in r.stdout
    r = _bash(PACKAGES, 'once_download "$1" NATIVE-SHA256SUMS manylinux "$2"', "file://%s" % rel, dest)
    assert r.returncode == 1 and "has no NATIVE-SHA256SUMS" in r.stdout


def test_a_file_of_other_bytes_is_refused(tmp_path):
    r = _bash(PACKAGES, 'once_download "$1" SHA256SUMS manylinux "$2"', "file://%s" % _release(tmp_path, spoil=True),
              tmp_path / "in")
    assert r.returncode == 1 and "not downloaded whole" in r.stdout


def test_a_synced_tree_is_moved_to_the_commit_and_another_tree_is_refused(tmp_path):
    """The pod's tree: HEAD at the merge base, the commit's files over it. HEAD and the index move, no file is touched;
    a tracked file that is not the commit's is refused, named."""
    tree = tmp_path / "tree"
    tree.mkdir()
    _git(tree, "init", "-q")
    (tree / "a").write_text("base\n")
    _git(tree, "add", "-A")
    _git(tree, "commit", "-q", "-m", "base")
    base = _git(tree, "rev-parse", "HEAD")
    (tree / "a").write_text("lane\n")
    (tree / "b").write_text("new\n")
    _git(tree, "add", "-A")
    _git(tree, "commit", "-q", "-m", "lane")
    commit = _git(tree, "rev-parse", "HEAD")
    _git(tree, "reset", "-q", "--mixed", base)   # (what a patch sync leaves)
    r = _bash(PACKAGES, 'once_tree_at "$1" "$2"', tree, commit)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _git(tree, "rev-parse", "HEAD") == commit and (tree / "a").read_text() == "lane\n"
    (tree / "a").write_text("neither\n")
    r = _bash(PACKAGES, 'once_tree_at "$1" "$2"', tree, commit)
    assert r.returncode == 1 and "tracked files of" in r.stdout and " a" in r.stdout


def test_headers_of_another_commit_are_refused(tmp_path):
    archive = tmp_path / "archive"
    (archive / "include").mkdir(parents=True)
    for h in ("mojolearn_core.h", "mojolearn_estimators.h", "mojolearn_functions.h"):
        (archive / "include" / h).write_bytes((ROOT / "src/capi" / h).read_bytes())
    assert _bash(PACKAGES, 'once_headers "$1" "$2"', archive, ROOT).returncode == 0
    (archive / "include" / "mojolearn_functions.h").write_text("/* another */\n")
    r = _bash(PACKAGES, 'once_headers "$1" "$2"', archive, ROOT)
    assert r.returncode == 1 and "include/mojolearn_functions.h is not this commit's" in r.stdout


def _pod(tmp_path, answer):
    """A checkout whose tools/nvidia_central.sh prints `answer`."""
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/nvidia_central.sh").write_text("cat <<'EOF'\n%sEOF\n" % answer)
    return tmp_path


def test_a_jobs_state_is_the_answers_first_line_never_a_word_of_its_log(tmp_path):
    pod = _pod(tmp_path, "job 0003: done\nLANE=xvendor\nlog: /q/0003/log (9 bytes); last lines:\nroles running, queued\n")
    assert _bash(DRIVER, "once_nv_state nvc1-0003", cwd=pod).stdout.strip() == "done"
    assert _bash(DRIVER, "once_nv_live nvc1-0003", cwd=pod).returncode == 1


def test_a_running_job_with_a_long_log_is_live(tmp_path):
    pod = _pod(tmp_path, "job 0003: running\nLANE=xvendor\n" + "a line of the log\n" * 15)
    assert _bash(DRIVER, "once_nv_live nvc1-0003", cwd=pod).returncode == 0


def test_no_answer_never_reads_as_an_ended_job(tmp_path):
    pod = _pod(tmp_path, "")
    r = _bash(DRIVER, "once_nv_state nvc1-0003; once_nv_live nvc1-0003", cwd=pod, env="ONCE_ASK_AGAIN=0\n")
    assert r.returncode == 0 and r.stdout.strip() == "unknown"


def test_tags_are_found_by_the_pod_job_and_by_prefix(tmp_path):
    tag = "nvc-xlang-20261224T010203Z-abc123"
    (tmp_path / tag).mkdir()
    (tmp_path / tag / "job.txt").write_text("nvc1-0003\txlang\tjob.sh\tbox-out/xl\n")
    (tmp_path / "xl-a0bed0ba0e07-20261224T010203Z-abc123").mkdir()
    env = "MOJOLEARN_PERSIST_HOME=%s\n" % tmp_path
    assert _bash(DRIVER, "once_tag_of_job nvc1-0003", env=env).stdout.strip() == tag
    assert _bash(DRIVER, "once_tag_of_job nvc1-0004", env=env).stdout.strip() == ""
    assert _bash(DRIVER, "once_newest_tag xl-a0bed0ba0e07", env=env).stdout.strip().startswith("xl-a0bed0ba0e07-2026")


def test_a_droplet_job_counts_as_started_only_on_its_own_words(tmp_path):
    log = tmp_path / "run.log"
    log.write_text("staging\n")
    assert _bash(DRIVER, 'true & p=$!; wait $p; once_started "$1" $p "job start on" 4', log).returncode == 1
    log.write_text("[01:02:03 cross-language] job start on amd: columns amd\n")
    assert _bash(DRIVER, 'once_started "$1" $$ "job start on" 4', log).returncode == 0
