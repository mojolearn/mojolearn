#!/usr/bin/env python3
"""Retain compact maintainer results in MojoLearn without moving their originals.

No network, Git mutations, reference promotion, or background collection. The
caller owns execution/admission; retention never turns a partial run into a pass.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MAX_SUMMARY_BYTES = 4 * 1024 * 1024
MAX_BOARD_BYTES = 64 * 1024 * 1024


def repository(repo=None):
    root = Path(repo or os.environ.get('MOJOLEARN_SUMMARY_REPO') or ROOT).resolve()
    if not (root / '.git').exists() or not (root / 'tools').is_dir():
        raise ValueError(f'{root} is not a MojoLearn checkout; retain on the collecting checkout')
    return root


def slug(value):
    value = re.sub(r'[^a-zA-Z0-9_.-]+', '-', str(value)).strip('.-')
    if not value or len(value) > 160:
        raise ValueError('invalid summary stream name')
    return value


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_bytes(path, limit=MAX_SUMMARY_BYTES):
    with Path(path).open('rb') as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f'{path} exceeds the {limit}-byte retention input limit')
    return raw


def read_json(path, limit=MAX_SUMMARY_BYTES):
    return json.loads(read_bytes(path, limit))


def pick(doc, keys):
    return {key: doc[key] for key in keys.split() if key in doc}


def json_safe(value):
    # Existing board JSON can contain infinity (e.g. an unbounded parameter)
    # or NaN from a failed score. Preserve the value explicitly, never as zero
    # or null, while producing JSON readable outside Python.
    if isinstance(value, float) and not math.isfinite(value):
        return {'$float': 'NaN' if math.isnan(value) else ('Infinity' if value > 0 else '-Infinity')}
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def atomic_json(path, doc, limit=MAX_SUMMARY_BYTES):
    """Bound the output before replacing the previous, complete snapshot."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            size = 0
            for chunk in json.JSONEncoder(sort_keys=True, ensure_ascii=True,
                                          allow_nan=False, separators=(',', ':')).iterencode(json_safe(doc)):
                raw = chunk.encode()
                size += len(raw)
                if size + 1 > limit:
                    raise ValueError(f'summary exceeds {limit} bytes; original results remain in place')
                stream.write(raw)
            stream.write(b'\n')
        if path.exists() and digest(path) == digest(temp):
            return path
        os.replace(temp, path)
        return path
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def destination(root, relative):
    path = root / relative
    if path.resolve() != path:
        raise ValueError(f'retention destination must not contain symlinks: {path}')
    return path


#: where each kind's latest summaries go. Verification results live in the one fixed place of test evidence,
#: docs/tests/latest/ (AGENTS.md "Test results in the repository"; lane w32-tools-audit, 2026-12-12: this wrote
#: docs/verification/latest/auto/, a second place the evidence table retired). tools/ops/verdict_table.py write replaces
#: docs/tests/latest/ whole, so a summary retained under it lasts until the next evidence table is written.
PLACES = {'measurements': Path('docs') / 'measurements' / 'latest' / 'auto',
          'verification': Path('docs') / 'tests' / 'latest' / 'auto'}


def retain(kind, stream, payload, repo=None):
    if kind not in PLACES:
        raise ValueError('unknown retention category')
    root = repository(repo)
    path = destination(root, PLACES[kind] / (slug(stream) + '.json'))
    return atomic_json(path, dict(schema='mojolearn.run-summary.v1',
        kind=kind, stream=stream, results=payload,
        scope='Retained results only; no automatic admission, reference regeneration or release qualification.'))


def try_retain(function, *args, **kwargs):
    """Report retention errors separately, preserving the run's original verdict."""
    try:
        return function(*args, **kwargs)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        print(f'RETENTION FAILED: {exc}', file=sys.stderr)
        return None


def intern(contexts, value):
    value = json_safe(value)
    key = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    contexts.setdefault(key, value)
    return key


def compact_board(board, contexts=None):
    own_contexts = contexts is None
    if own_contexts:
        contexts = {}
    result = pick(board, 'schema commit updated created vendor plan measurement_selection '
                        'skipped_recipes failed_preflight_recipes')
    # Config is a defined selection, never a copy of controller environments or credentials.
    result['config_ref'] = intern(contexts, pick(board.get('config') or {},
        'vendor modes rows rounds neural_shape families lanes datasets source_commit '
        'mojolearn_version artifact_identity smoke_gate smoke shard data data_sha256 harness_sha256 seed'))
    result['box_ref'] = intern(contexts, pick(board.get('box') or {}, 'gpu host mojolearn repo os python packages'))
    result['races'] = {}
    for key, race in board.get('races', {}).items():
        row = pick(race, 'status rc family lane dataset started finished measurement_completion '
                        'evidence_failure evidence_receipt audit rerace skipped reason')
        for phase in ('cells', 'infer_cells'):
            row[phase] = [pick(cell, 'arm library mode status reason error median_ms rounds '
                'times_ms warmup_ms quality hash params timing_boundary hardware '
                'comparability admitted_opponents pairs_with') for cell in race.get(phase, [])]
            for saved, cell in zip(row[phase], race.get(phase, [])):
                measurement = cell.get('measurement') or {}
                saved['provenance_ref'] = intern(contexts, pick(measurement,
                    'source artifacts dataset shape seed software timing retained_outputs'))
                saved['measurement'] = pick(measurement, 'id schema completeness missing phase')
        result['races'][key] = row
    if own_contexts:
        result['contexts'] = contexts
    return result


def retain_board(out, board, *, smoke=False, exit_code=None, repo=None):
    vendor = board.get('vendor') or board.get('config', {}).get('vendor') or 'unknown'
    stream = 'bench-board-' + str(vendor) + ('-smoke' if smoke else '')
    payload = dict(source_directory=str(Path(out).resolve()), exit_code=exit_code,
                   execution_state='in-progress' if exit_code is None else 'finished',
                   run_kind='smoke' if smoke else 'measurement', board=compact_board(board))
    smoke_path = Path(out) / 'smoke.json'
    if smoke and exit_code is not None and smoke_path.exists():
        payload['smoke'] = read_json(smoke_path)
    return retain('measurements', stream, payload, repo)


def retain_campaign(config, journal):
    out = Path(config['out'])
    paths = []
    for vendor in config['vendors']:
        name = vendor['vendor']
        if name not in journal.get('vendors', {}):
            continue
        boards, contexts = {}, {}
        for path in sorted((out / name / 'boards').glob('*.json')):
            boards[path.name] = compact_board(read_json(path, MAX_BOARD_BYTES), contexts)
            boards[path.name]['original_sha256'] = digest(path)
        payload = dict(source_directory=str(out.resolve()),
            config=pick(config, 'source_commit version data_keys'),
            controller=pick(journal, 'source_commit started finished stopped status error'),
            vendor=journal.get('vendors', {}).get(name, {'status': 'not-started'}),
            boards=boards, contexts=contexts)
        paths.append(retain('measurements', 'campaign-' + name, payload, config['repo']))
    return paths


def retain_verification(producer, reports, *, metadata=None, repo=None):
    payload = dict(metadata=metadata or {}, reports={}, originals=[])
    for path in map(Path, reports):
        if path.name in payload['reports']:
            raise ValueError(f'duplicate report name: {path.name}')
        raw = read_bytes(path)
        payload['reports'][path.name] = json.loads(raw)
        payload['originals'].append(dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest()))
    if not payload['reports']:
        raise ValueError('no verification reports to retain')
    return retain('verification', producer, payload, repo)


# The identity-column retention (retain_identity, identity_companions, index_identity, immutable_bytes and the
# `identity` subcommand) retained the old Python verify's *.identical.json columns into the record index its table
# builder read (bindings/mojolearn/_verify_reference.py, deleted; at 838ad63a2e). The core verify's columns are
# admitted by tools/ops/core_verify_admit.py.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path)
    sub = parser.add_subparsers(dest='kind', required=True)
    verification = sub.add_parser('verification', help='collect existing JSON results without rerunning')
    verification.add_argument('--producer', required=True)
    verification.add_argument('reports', nargs='+', type=Path)
    args = parser.parse_args()
    path = try_retain(retain_verification, args.producer, args.reports, repo=args.repo)
    if path:
        print(path)
    return 0 if path else 1


if __name__ == '__main__':
    raise SystemExit(main())
