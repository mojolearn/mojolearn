#!/usr/bin/env python3
"""Reject Python/provider dependencies from the six neural native source trees.

Source architecture guard only: it does not establish runtime callback freedom
for the Python adapter's orchestration.
"""
from pathlib import Path
from check_generation_native_boundary import audit

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"  # the Mojo import root (2026-12-09): a ROOT argument below is an import root
NATIVE_TREES = ('autograd', 'sequence', 'training', 'transformer', 'mamba', 'core')
# The three training checks that once imported Python (cross_vendor_resume,
# peer_copy_check, train_gradient_capture) are native now, so the testing
# exclusion list they needed is gone.


def moved_core_files(src=SRC):
    """Files that left core/ for their family (tools/ops/core_move_map.tsv, 2026-11-28). (Moved here from
    tools/check_admitted_call.py, deleted with the old Python package's doors, old-python-core r3.)"""
    table = ROOT / "tools" / "ops" / "core_move_map.tsv"  # its paths are import-root-relative, under SRC
    if not table.is_file():
        return []
    rows = (line.split("\t") for line in table.read_text().splitlines()[1:])
    return sorted(src / r[2] for r in rows if len(r) > 2 and r[1] == "move" and (src / r[2]).is_file())


def native_roots(root=SRC):
    # The files that left core/ for their family (tools/ops/core_move_map.tsv, 2026-11-28) stay roots: the move
    # changed where they live, not what they may import. Those inside a listed tree are already walked.
    paths = [path for tree in NATIVE_TREES for path in sorted((root / tree).rglob('*.mojo'))]
    walked = set(paths)
    paths.extend(path for path in moved_core_files(root) if path not in walked)
    return tuple(path.relative_to(root).with_suffix('').as_posix().replace('/', '.') for path in paths)


def check(root=SRC, *, require_native_only=False):
    # The default reports missing local source dependencies;
    # require_native_only adds the existing opt-in
    # import-purity assertion of check_generation_native_boundary.audit.
    roots = native_roots(root)
    seen, problems = audit(root, roots, require_native_only=require_native_only)
    return roots, seen, problems


def main():
    roots, seen, problems = check()
    for chain, reason in problems:
        print(f'FAIL {reason}: {" -> ".join(chain)}')
    print(f'neural native layout: {len(roots)} roots, {len(seen)} closure modules, '
          f'{len(problems)} violations')
    return int(bool(problems))


if __name__ == '__main__':
    raise SystemExit(main())
