# SPDX-License-Identifier: Apache-2.0
"""Tool test for the `stage` row of tools/ops/merge_checks.sh (AGENTS.md part 7, 2026-12-16: no public text states a
maturity stage). The script is read, not run (running it starts every merge check); its pattern and paths are taken
from the script itself and handed to `git grep` in a small repository: the stage phrases are found in the scanned
paths, a parameter, a method or a distribution is never found, and a file outside the paths is not scanned."""
import re
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = (ROOT / "tools" / "ops" / "merge_checks.sh").read_text()
STAGE_RE = re.search(r"^stage_re='([^']*)'$", SCRIPT, re.M).group(1)
STAGE_PATHS = shlex.split(re.search(r"^stage_paths=\(([^)]*)\)$", SCRIPT, re.M).group(1))

FOUND = [
    "Mojolearn is in beta.",
    "Mojolearn is beta. The adapter",
    "While mojolearn is alpha, bits may change.",
    "Mojolearn for C++ (beta): a header-only adapter",
    "Classifier: Development Status :: 4 - Beta",
    "the next beta release",
    "Alpha API changes are allowed.",
    "Mojolearn is pre-release software",
]
NOT_FOUND = [
    "Ridge(alpha=0.5)",
    "conf_int(alpha) returns the interval",
    "TypeError: mojolearn.optimize.minimize: args[2] (alpha) must be a real number",
    "beta_loss: the beta divergence",
    "Adam's beta1 and beta2",
    "a Beta distribution",
    "pointwise band, level 1 - alpha",
    "D^2 of the pinball loss against y_true's alpha-quantile",
    "a falsy value is alpha 1.0",
    "any transA, transB, alpha and beta",
    "a pre-release 0.9.2rc1 is 0.9.2-rc.1 here",
]


def git(repo, *args, check=True):
    return subprocess.run(["git", "-C", str(repo), *args], check=check, capture_output=True, text=True)


def grep(repo):
    return git(repo, "grep", "-n", "-I", "-i", "-E", "-e", STAGE_RE, "--", *STAGE_PATHS, check=False)


def repo_with(tmp_path, files):
    repo = tmp_path / "repo"
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text + "\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    return repo


def test_the_stage_check_is_wired_in_the_four_places_a_merge_check_needs():
    names = re.search(r"^names=\(([^)]*)\)$", SCRIPT, re.M).group(1).split()
    assert "stage" in names and len(names) == len(set(names))
    assert "        stage) echo tools/ops/merge_checks.sh ;;\n" in SCRIPT
    assert '        stage) git grep -n -I -i -E -e "$stage_re" -- "${stage_paths[@]}"' in SCRIPT
    assert "        stage) count=$(grep -c '^STAGE ' \"$log\") ;;\n" in SCRIPT
    assert "CHANGELOG.md" not in STAGE_PATHS   # its past entries are history


def test_every_stage_phrase_is_found_in_a_scanned_path(tmp_path):
    repo = repo_with(tmp_path, {"docs-site/page%d.md" % i: line for i, line in enumerate(FOUND)})
    out = grep(repo)
    assert out.returncode == 0, out.stderr
    assert sorted(line.split(":", 1)[0] for line in out.stdout.splitlines()) == \
        sorted("docs-site/page%d.md" % i for i in range(len(FOUND)))


def test_a_parameter_a_method_or_a_distribution_is_never_found(tmp_path):
    repo = repo_with(tmp_path, {"README.md": "\n".join(NOT_FOUND),
                                "src/core/schema/x.json": "\n".join(NOT_FOUND),
                                "docs/release/GO.md": "\n".join(NOT_FOUND)})
    out = grep(repo)
    assert out.returncode == 1 and out.stdout == "", out.stdout + out.stderr


def test_the_metadata_paths_are_scanned_and_other_paths_are_not(tmp_path):
    repo = repo_with(tmp_path, {"python_capi/pyproject.toml": FOUND[4], "cpp/CMakeLists.txt": FOUND[3],
                                "r/mojolearn/DESCRIPTION": FOUND[0], "src/glm/x.mojo": FOUND[0],
                                "CHANGELOG.md": "bits may change between alpha releases."})
    found = {line.split(":", 1)[0] for line in grep(repo).stdout.splitlines()}
    assert found == {"python_capi/pyproject.toml", "cpp/CMakeLists.txt", "r/mojolearn/DESCRIPTION"}


def test_the_repository_states_no_stage():
    out = subprocess.run(["git", "-C", str(ROOT), "grep", "-n", "-I", "-i", "-E", "-e", STAGE_RE, "--", *STAGE_PATHS],
                         capture_output=True, text=True)
    assert out.returncode == 1, out.stdout[:2000] + out.stderr
