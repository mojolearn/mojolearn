#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Future queued M2 builder for frozen Apple FAST classical A/B arms.

SOURCE ONLY DELIVERY: this program has not been compiled, run or checked.
It never imports the adapter, launches a kernel, checks model quality or
times an estimator.

Rewritten 2026-12-08 (lane old-python-core r3 E) over the core C library: each arm (baseline/candidate, or every
factorial configuration) is ONE core library, the Metal column in the fast mode, built with the arm's -D defines
by tools/ops/capi_arms.sh (it calls tools/ops/capi_build.sh) into <output>/arms/<name>/ (tools/capi_ab_arm.py),
and run_pair.py loads it through the shipped adapter with the arm's arm.env. The old text built every classical
binding of build_bindings.json per arm (each with the defines of the cards whose source it imported), plus
identical-mode transport bindings, copied the old package per arm and staged its dylibs: one library holds every
family, so an arm's defines are simply the union of its cards' controls, and the per-binding import closures,
transport dependencies, package copy and dylib staging have no counterpart. The arms are built in one
capi_arms.sh call (its parallel plan: one at a time on macOS, where one compile holds the machine's memory).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# The adjacent source-configuration tool is called select.py. Prevent it from
# shadowing the standard-library select extension imported by subprocess.
sys.path = [p for p in sys.path if Path(p or os.getcwd()).resolve() != HERE]
sys.path.append(str(ROOT / 'tools'))
import apple_fast_cards  # noqa: E402  (the card tables; lanes/*.json and the rest are addresses in cards.json)
import capi_ab_arm  # noqa: E402  (an arm is one core library)

LIBRARY_TARGET, LIBRARY_MODE = 'metal', 'fast'

LANE_CARDS = ['experiments/apple_fast_classical_20261006/lanes/' + n + '.json' for n in ('geometry', 'linear', 'preprocessing', 'trees')]


def source_digest(relative: str) -> str:
    """A card's canonical-JSON digest from its table, or a file's byte digest."""
    if apple_fast_cards.is_card_path(relative, ROOT):
        return apple_fast_cards.digest(relative, ROOT)
    return digest(ROOT / relative)

import argparse
import hashlib
import importlib.util
import itertools
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from typing import Any


class BuildError(RuntimeError):
    pass


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_command(argv: list[str], cwd: Path = ROOT) -> str:
    result = subprocess.run(argv, cwd=cwd, text=True, capture_output=True)
    if result.returncode:
        raise BuildError(f'Metadata command failed rc={result.returncode}: {argv[0]}')
    return result.stdout.strip()


def load_selection() -> Any:
    spec = importlib.util.spec_from_file_location('_afcl_selection', HERE / 'select.py')
    if spec is None or spec.loader is None:
        raise BuildError('Cannot load frozen card selection source')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configurations(ids: list[str], factorial: bool) -> tuple[list[dict], dict[str, dict]]:
    selection = load_selection()
    entries = selection.catalog()
    if len(set(ids)) != len(ids) or any(key not in entries for key in ids):
        raise BuildError('Select distinct, known AFCL IDs')
    for group in selection.EXCLUSIVE_CARDS:
        if group <= set(ids):
            raise BuildError('Mutually exclusive caller routes: ' + ', '.join(sorted(group)))
    if factorial and len(ids) > 6:
        raise BuildError('Factorial packages support at most six selected cards')
    chosen = [entries[key] for key in ids]
    choices = (itertools.product(('baseline', 'candidate'), repeat=len(chosen)) if factorial
               else [('baseline',) * len(chosen), ('candidate',) * len(chosen)])
    result = []
    for index, arms in enumerate(choices):
        config = selection.configuration(chosen, tuple(arms))
        config['name'] = f'configuration_{index:03d}' if factorial else ('baseline', 'candidate')[index]
        absent = {'MOJOLEARN_NUMERIC_IDENTICAL', 'MOJOLEARN_NUMERIC_DETERMINISTIC'}
        for entry in chosen:
            absent.update(entry.get('defines_absent_in_both_arms', []))
            # Prerequisites are deliberately equal; a candidate is additive.
            if not set(entry['baseline_defines']) <= set(entry['candidate_defines']):
                raise BuildError(entry['id'] + ': asymmetric prerequisites need a separate recipe')
        tokens = config['defines']
        if any(not re.fullmatch(r'MOJOLEARN_[A-Z0-9_]+', token) for token in tokens):
            raise BuildError('AFCL defines must be bare supported compiler define names')
        if absent.intersection(tokens):
            raise BuildError('Selected cards preempt an explicitly required caller route')
        config['exclude_defines'] = sorted(absent)
        # the cards' own runtime controls only: the column and the mode are the arm's library's (column()), so the
        # old MOJOLEARN_NUMERIC_MODE / MOJOLEARN_VENDOR choices are gone with the old package
        config['runtime_environment'] = dict(config['environment'])
        result.append(config)
    return result, {key: entries[key] for key in ids}


def run_logged(argv: list[str], cwd: Path, env: dict[str, str], log: Path) -> int:
    with log.open('x') as stream:
        return subprocess.run(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                              stdout=stream, stderr=subprocess.STDOUT).returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--idea', action='append', required=True, help='Repeat for a combined candidate')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source-sha', required=True, help='Exact frozen HEAD commit')
    parser.add_argument('--factorial', action='store_true', help='Build every combination, up to six cards')
    parser.add_argument('--pixi-environment', type=Path, default=ROOT / '.pixi',
                        help='Existing provisioned .pixi directory; no environment installation here')
    args = parser.parse_args()
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise BuildError('Use the established Apple M2 build queue')
    chip = read_command(['sysctl', '-n', 'machdep.cpu.brand_string'])
    if not chip.startswith('Apple M2'):
        raise BuildError('Compile this frozen Apple round on the cheap M2 queue')
    if os.environ.get('MOJOLEARN_PERFORMANCE_QUEUE_JOB') != '1':
        raise BuildError('Run as an owned queued build job with MOJOLEARN_PERFORMANCE_QUEUE_JOB=1')
    source_sha = read_command(['git', 'rev-parse', 'HEAD'])
    if source_sha != args.source_sha:
        raise BuildError('Frozen source SHA does not equal this checkout HEAD')
    if read_command(['git', 'status', '--porcelain']):
        raise BuildError('Commit all source before a frozen build')
    output = args.output.resolve()
    if output.is_relative_to(ROOT):
        raise BuildError('Save build evidence outside the source worktree')
    if output.exists() and any(output.iterdir()):
        raise BuildError('Use a new empty output directory; active artifacts are never overwritten')
    environment = args.pixi_environment.resolve()
    compiler = environment / 'envs/default/bin/mojo'
    if not compiler.is_file():
        raise BuildError('Provision the supported frozen pixi environment on the build worker first')
    configs, entries = configurations(args.idea, args.factorial)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir()
    package_file = output / 'paired-build.json'
    library = capi_ab_arm.library_name(LIBRARY_TARGET, LIBRARY_MODE)
    toolchain = {'compiler_path': str(compiler.resolve()), 'compiler_sha256': digest(compiler),
                 'pixi_environment': str(environment), 'pixi_lock_sha256': digest(ROOT / 'pixi.lock'),
                 'os': platform.platform(), 'chip': chip, 'compile_jobs': 1,
                 'target_column': LIBRARY_TARGET, 'numeric_mode': LIBRARY_MODE, 'library': library,
                 'target_policy': 'tools/ops/capi_arms.sh -> tools/ops/capi_build.sh --target metal --mode fast'}
    # Preserve package/compiler inventory as provenance without running Mojo or
    # importing MAX. Hash the actual runtime dylibs before either arm is built;
    # the shared environment must not change between the arms.
    toolchain['environment_package_sha256'] = {
        str(path.relative_to(environment)): digest(path)
        for path in sorted((environment / 'envs/default/conda-meta').glob('*.json'))}
    toolchain['runtime_input_sha256'] = {
        path.name: digest(path)
        for path in sorted((environment / 'envs/default/lib').glob('*.dylib')) if path.is_file()}
    receipt: dict[str, Any] = {
        'schema': 2, 'ideas': args.idea, 'source_sha': source_sha, 'vendor': 'apple',
        'numeric_mode': LIBRARY_MODE, 'status': 'building', 'started_at': stamp(),
        'toolchain': toolchain, 'arms': {},
        'card_manifest_sha256': {name: source_digest(name) for name in sorted(LANE_CARDS)},
        'device_smoke': 'not_run_build_only', 'quality': 'pending', 'measurement': 'pending',
    }
    input_sources = [str((HERE / name).relative_to(ROOT)) for name in ('build_pair.py',
                     'select.py', 'ideas.json', 'full_workloads.json', 'run_pair.py')]
    input_sources += ['tools/performance_ideas.py', 'tools/apple_fast_cards.py', 'tools/capi_ab_arm.py',
                      'tools/ops/capi_arms.sh', 'tools/ops/capi_build.sh']
    input_sources += LANE_CARDS
    input_sources += ['experiments/performance_ideas/' + idea + '/manifest.json' for idea in args.idea]
    receipt['input_source_sha256'] = {name: source_digest(name)
                                      for name in sorted(set(input_sources)) if apple_fast_cards.exists(name, ROOT)}
    write_json(package_file, receipt)
    scratch = output / 'frozen-source'
    try:
        rc = run_logged(['git', 'worktree', 'add', '--detach', str(scratch), source_sha], ROOT,
                        dict(os.environ), output / 'logs/source-worktree.log')
        if rc:
            raise BuildError(f'Frozen worktree creation failed rc={rc}; see logs/source-worktree.log')
        # The existing provisioned toolchain is reused; no compiler patching,
        # cross-target override, unsupported IR extraction or install occurs.
        (scratch / '.pixi').symlink_to(environment, target_is_directory=True)
        slot = scratch / 'tools/compile_slot.sh'
        if not slot.is_file():
            raise BuildError('Existing machine compile-slot semaphore is missing: ' + str(slot))
        for config in configs:
            receipt['arms'][config['name']] = {
                'status': 'building', 'cards': config['cards'], 'defines': config['defines'],
                'exclude_defines': config['exclude_defines'],
                'runtime_environment': config['runtime_environment'],
                'library_relative': f"arms/{config['name']}", 'source_sha': source_sha,
                'artifacts': {}, 'quality': 'pending', 'measurement': 'pending'}
        write_json(package_file, receipt)
        builds = capi_ab_arm.build_arms({config['name']: config['defines'] for config in configs}, output / 'arms',
                                        output / 'logs' / 'arms.build.log', target=LIBRARY_TARGET,
                                        mode=LIBRARY_MODE, cwd=scratch, slot=slot)
        if digest(compiler) != toolchain['compiler_sha256'] or digest(scratch / 'pixi.lock') != toolchain['pixi_lock_sha256']:
            raise BuildError('Compiler or lockfile changed during compilation')
        if read_command(['git', 'status', '--porcelain', '--untracked-files=no'], scratch):
            raise BuildError('Tracked frozen source changed during compilation')
        for library_input, expected in toolchain['runtime_input_sha256'].items():
            if digest(environment / 'envs/default/lib' / library_input) != expected:
                raise BuildError('Frozen runtime library changed during the round: ' + library_input)
        failed = []
        for name, item in builds.items():
            arm = receipt['arms'][name]
            if item['status'] != 'built':
                arm.update(status='build_failed', build=item)
                failed.append(f"{name} (log {item['build_log']})")
                continue
            path = Path(item['path'])
            path.chmod(0o444)
            arm['artifacts'][path.name] = dict(item, artifact=str(path), size_bytes=path.stat().st_size,
                                               role='classical_fast_library', status='built_unverified_unmeasured')
            arm['status'] = 'build_complete_unverified_unmeasured'
            write_json(output / 'arms' / name / 'arm.json', arm)
        write_json(package_file, receipt)
        if failed:
            raise BuildError('arm build failed: ' + ', '.join(failed))
        receipt['status'] = 'build_complete_unverified_unmeasured'
    except BaseException as exc:
        receipt.update(status='build_failed', error=str(exc))
        raise
    finally:
        receipt['finished_at'] = stamp()
        # Preserve the frozen worktree, logs and completed artifacts on every
        # failure. Nothing is automatically rebuilt, deleted, resumed or run.
        write_json(package_file, receipt)
    print('AFCL_BUILD status=build_complete_unverified_unmeasured receipt=' + str(package_file))


if __name__ == '__main__':
    try:
        main()
    except BuildError as exc:
        print('AFCL_BUILD status=failed reason=' + str(exc), file=sys.stderr)
        raise SystemExit(2)
