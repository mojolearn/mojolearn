# SPDX-License-Identifier: Apache-2.0
"""Tool test of tools/ops/check_shell_syntax.sh, the merge check `shsyntax` (audit w1114a): a tracked script that does not
parse is found, two apostrophes that close each other in unquoted `${name:?message}` words are found though the file parses,
an untracked file and a comment are not read, and the checkout's own scripts have no finding. The check runs in small
repositories; tools/ops/merge_checks.sh is read, not run."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECK = ROOT / "tools" / "ops" / "check_shell_syntax.sh"
#: the line that kept tools/ops/core_verify_column.sh from parsing, and its repair
BROKEN = "case $1 in\n    --models-dir) d=${2:?--models-dir needs the package's models directory}; shift 2 ;;\nesac\n"
FIXED = BROKEN.replace("?--models-dir needs the package's models directory", '?"--models-dir needs the package\'s models directory"')


def checked(tmp_path, files, untracked=()):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    for rel in untracked:
        (repo / rel).write_text("if\n")
    got = subprocess.run(["bash", str(CHECK), str(repo)], capture_output=True, text=True)
    return got.returncode, got.stdout.splitlines()


def test_a_script_that_does_not_parse_is_a_finding(tmp_path):
    rc, said = checked(tmp_path, {"a.sh": BROKEN, "deep/b c.sh": "echo b\n", "d.sh": "if true; then\n"})
    assert rc == 1 and said[-1].startswith("check_shell_syntax: 3 scripts, ")
    assert {re.match(r"SHSYNTAX ([^:]*):", x).group(1) for x in said[:-1]} == {"a.sh", "d.sh"}


def test_two_apostrophes_that_close_each_other_are_a_finding_though_the_file_parses(tmp_path):
    text = "A=${A:?the core's cases}\necho between\nB=${B:?every role's documents}\n"
    assert subprocess.run(["bash", "-n"], input=text, text=True).returncode == 0
    rc, said = checked(tmp_path, {"pair.sh": text})
    assert rc == 1 and [x.split(": ")[0] for x in said[:-1]] == ["SHSYNTAX pair.sh:1", "SHSYNTAX pair.sh:3"]
    assert said[-1] == "check_shell_syntax: 1 scripts, 2 findings"


def test_scripts_that_parse_pass_and_what_is_not_tracked_is_not_read(tmp_path):
    quoted = 'say "${STATE:+STATE=\'$STATE\' }run"\n# ${X:?a comment\'s word}\nC=${C:-$(printf \'%s\' x)}\n'
    rc, said = checked(tmp_path, {"a.sh": FIXED, "b.sh": quoted}, untracked=("scratch.sh",))
    assert (rc, said) == (0, ["check_shell_syntax: 2 scripts, 0 findings"])


def test_every_script_of_this_checkout_parses():
    got = subprocess.run(["bash", str(CHECK)], capture_output=True, text=True)
    assert got.returncode == 0, got.stdout


def test_the_check_is_wired_in_the_places_a_merge_check_needs():
    script = (ROOT / "tools" / "ops" / "merge_checks.sh").read_text()
    assert "shsyntax" in re.search(r"^names=\(([^)]*)\)$", script, re.M).group(1).split()
    for line in ("        shsyntax) echo tools/ops/check_shell_syntax.sh ;;\n",
                 "        shsyntax) bash tools/ops/check_shell_syntax.sh ;;\n",
                 "        shsyntax) count=$(grep -c '^SHSYNTAX ' \"$log\") ;;\n"):
        assert script.count(line) == 1, line
