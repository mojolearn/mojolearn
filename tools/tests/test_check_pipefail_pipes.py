# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_pipefail_pipes.py: each early-exit reader that decides something in a pipefail script is a finding;
its here-string, capture-then-test and read-everything forms are not; text another shell runs (single quotes,
double-quoted literals, here-documents), comments, scripts without pipefail and marked lines are not checked; and the
repository's own tools/ is clean (lane pipefail-scripts)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import check_pipefail_pipes as cpp  # noqa: E402

E = "#!/bin/bash\nset -euo pipefail\n"   # errexit and pipefail
P = "#!/bin/bash\nset -uo pipefail\n"    # pipefail only
U = "#!/bin/bash\nset -u\n"              # neither


def found(text):
    return [(line, label) for line, label, _why in cpp.findings_for_text(text)]


def test_grep_q_after_a_pipe_is_a_finding():
    assert found(E + 'printf \'%s\\n\' "$out" | grep -qx active || die "no"\n') == [(3, "grep -qx")]
    assert found(P + 'if ssh h "echo OK" | grep -q OK; then break; fi\n') == [(3, "grep -q")]
    assert found(P + 'x | grep --quiet y\n') == [(3, "grep --quiet")]
    assert found(P + 'x | grep -E -q y && z\n') == [(3, "grep -q")]
    assert found(P + 'x | grep -m 1 -q y\n') == [(3, "grep -q")]
    assert found(P + 'x | tee /dev/stderr | grep -qx STOPPED\n') == [(3, "grep -qx")]


def test_a_pipe_continued_on_the_next_line_is_seen():
    assert found(P + 'ssh h "echo OK" \\\n    | grep -q OK || die x\n') == [(4, "grep -q")]


def test_the_fixed_forms_are_clean():
    assert found(E + 'grep -qx active <<< "$out" || die "no"\n') == []
    assert found(E + 'if out=$(ssh h "echo OK") && grep -q OK <<< "$out"; then :; fi\n') == []
    assert found(E + 'x=$(sed -n \'s/^K=//p\' f | sed -n 1p)\n') == []
    assert found(E + 'last=$(ssh h "bash -s" < f | tail -1)\n') == []
    assert found(E + 'n=$(x | grep -c .)\n') == []
    assert found(E + 'x | while read -r a; do echo "$a"; done\n') == []


def test_no_pipefail_no_finding():
    assert found(U + 'printf x | grep -q x || die no\nx=$(a | head -1)\n') == []
    assert found(U + 'echo \'set -o pipefail\'\nprintf x | grep -q x\n') == []


def test_text_another_shell_runs_is_not_checked():
    assert found(P + "ssh h 'a | grep -q x && b'\n") == []
    assert found(P + 'ssh h "a | grep -q x && b"\n') == []
    assert found(P + "cat > f <<'EOF'\nset -euo pipefail\na | grep -q x || exit 1\nEOF\necho done\n") == []
    assert found(P + "# a | grep -q x\necho ok  # b | grep -q y\n") == []
    # a substitution inside a double-quoted string is code
    assert found(P + 'echo "seen: $(a | grep -q x && echo yes)"\n') == [(3, "grep -q")]


def test_head_and_friends_only_when_their_status_is_used():
    # a condition, a list element before && / ||
    assert found(P + 'if a | head -1 | grep x; then :; fi\n') == [(3, "head")]
    assert found(P + 'a | head -n 1 && b\n') == [(3, "head")]
    assert found(P + 'a | head -n 1 || b\n') == [(3, "head")]
    assert found(P + 'while a | grep -m1 x\ndo :; done\n') == [(3, "grep -m1")]
    assert found(P + 'if a | sed 1q | grep x; then :; fi\n') == [(3, "sed q")]
    assert found(P + "if a | awk '{print; exit}' | grep x; then :; fi\n") == [(3, "awk exit")]
    assert found(P + 'a | read -r first || b\n') == [(3, "read")]
    # displayed only, or the status discarded
    assert found(P + 'a | head -n 5\nx=$(a | head -1)\n') == []
    assert found(E + 'a | head -n 5 >&2 || true\nx=$(a | head -1 || true)\n') == []
    assert found(E + 'echo "first: $(a | head -1)"\n[ -n "$(a | head -1)" ] || b\n') == []
    assert found(E + 'local x=$(a | head -1)\n') == []
    assert found(E + 't=$(basename "$(dirname "$(ls -t $h | head -n 1)")")\n') == []
    assert found(P + 'echo "$([ -n "$P" ] && "$P" --version 2>&1 | head -n 1)"\n') == []


def test_under_set_e_a_statement_or_an_assignment_decides():
    assert found(E + 'a | head -n 5\n') == [(3, "head")]
    assert found(E + 'x=$(a | head -1)\n') == [(3, "head")]
    assert found(E + 'x="$(find d -name "*.whl" | head -n 1)"\n') == [(3, "head")]
    assert found(E + '[ "$c" = 200 ] && ref=$(ids | head -1 | cut -d" " -f1)\n') == [(3, "head")]
    assert found(E + 'f() {\n    case "$1" in\n    a) x | head -1 ;;\n    esac\n}\n') == [(5, "head")]


def test_the_mark_exempts_a_line():
    assert found(P + 'a | grep -q x || b  # pipefail-ok: a is one write\n') == []
    assert found(P + '# pipefail-ok: a is one write\na | grep -q x || b\n') == []


def test_main_counts_and_fails(tmp_path, capsys):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "bad.sh").write_text(P + 'a | grep -q x || b\n')
    (tmp_path / "tools" / "ok.sh").write_text(P + 'grep -q x <<< "$a" || b\n')
    (tmp_path / "tools" / "plain.sh").write_text(U + 'a | grep -q x || b\n')
    assert cpp.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "PIPEFAIL tools/bad.sh:3: grep -q:" in out
    assert "check_pipefail_pipes: 2 scripts with pipefail, 1 findings" in out


def test_a_sourced_file_runs_under_its_callers_options(tmp_path, capsys):
    # audit of lane pipefail-scripts (2026-12-09): tools/ops/box_job_lib.sh sets no pipefail but runs under its callers'
    ops = tmp_path / "tools" / "ops"
    ops.mkdir(parents=True)
    (tmp_path / "tools" / "lib.sh").write_text('f() { a | grep -q x; }\ng() { x=$(a | head -1); }\n')
    (ops / "lib2.sh").write_text('h() { a | grep -q y; }\n. "$(dirname "${BASH_SOURCE[0]}")/lib3.sh"\n')
    (ops / "lib3.sh").write_text('k() { y=$(a | head -1); }\n')
    (ops / "job.sh").write_text(E + '. "$ROOT/tools/lib.sh"\n')
    (ops / "pjob.sh").write_text(P + 'source "$(dirname "$0")/lib2.sh"\n. "$f"\n')
    (tmp_path / "tools" / "plain.sh").write_text(U + '. "$ROOT/tools/ops/lib3.sh"\n')
    assert cpp.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "PIPEFAIL tools/lib.sh:1: grep -q:" in out
    assert "PIPEFAIL tools/lib.sh:2: head: the whole of an assignment under set -e" in out   # job.sh's set -e
    assert "PIPEFAIL tools/ops/lib2.sh:1: grep -q:" in out
    assert "lib3.sh" not in out    # pjob.sh has no set -e; plain.sh no pipefail
    assert "check_pipefail_pipes: 5 scripts with pipefail, 3 findings" in out


def test_grep_l_is_an_early_reader():
    assert found(P + 'if a | grep -l x; then :; fi\n') == [(3, "grep -l")]
    assert found(P + 'x=$(a | grep -l x)\n') == []


def test_the_repository_tools_are_clean(capsys):
    assert cpp.main(["--root", str(ROOT)]) == 0, capsys.readouterr().out
