#!/usr/bin/env python3
"""Run a real-caller fixture, one process per arm, from frozen verified A/B arms.

No builds, installs in the source tree, opponent reraces, or implicit GPU route.
Frozen Apple build manifests must attest both FAST arms and exact defines. Each
arm is ONE core library (build_pair.py); its caller runs through the shipped
adapter (mojolearn_capi) with MOJOLEARN_LIB_DIR = the arm's directory and
MOJOLEARN_LIB_NAME = its library (tools/capi_ab_arm.py). Every capture includes
the loaded library's hash; a copied receipt cannot admit a run.

Rewritten 2026-12-08 (lane old-python-core r3 E): the old text copied the old
package into an isolated directory per arm with the arm's binding, its
prerequisite bindings and an identical "input transport" binding. The adapter
and one core library replace all of it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from support import ROOT, LIBRARY_MODE, apple_fast, card as load_card, caller
import capi_ab_arm

# The FAST quality rule (AGENTS.md, Andrew 2026-10-04), formerly tools/fast_quality_rule.py (deleted 2026-11 by
# tools-prune as unreachable; this harness is its caller). PASS = no material drop against FAST main (arm A) AND
# at least as good as the best opponent (when the fixture carries one). Every metric is lower-is-better; the noise
# band of r is r + max(rtol * |r|, atol). A strict `B <= A` test is reported as `strict_le_info` only.
RULE = 'fast-quality-v1: B within noise of A (no material drop) and <= best opponent within noise; strict B<=A info only'


def band(ref, rtol, atol):
    ref = float(ref)
    return ref + max(rtol * abs(ref), atol)


def judge(av, bv, rtol, atol, opponent=None):
    av, bv = float(av), float(bv)
    allowed = band(av, rtol, atol)
    ok = bv == bv and bv <= allowed  # NaN never passes
    out = dict(A=av, B=bv, allowed=allowed, rtol=rtol, atol=atol, ok=bool(ok), strict_le_info=bool(bv <= av))
    if opponent is not None:
        opp_allowed = band(opponent, rtol, atol)
        out.update(opponent=float(opponent), opponent_allowed=opp_allowed, opponent_ok=bool(bv <= opp_allowed))
        out['ok'] = bool(ok and out['opponent_ok'])
    return out


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--idea', required=True)
    p.add_argument('--arms', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--variant', default='default')
    p.add_argument('--correctness-only',action='store_true',help='Untimed public correctness verification; permits user-authorized local M4')
    args = p.parse_args()
    correctness_only=args.correctness_only or os.environ.get('MOJOLEARN_EXPERIMENT_CORRECTNESS_ONLY')=='1'
    if correctness_only:os.environ['MOJOLEARN_EXPERIMENT_CORRECTNESS_ONLY']='1'
    apple_fast(load_product=False)
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--'], cwd=ROOT, check=True)
    card = load_card(args.idea)
    if card['status'].startswith('blocked_'):
        raise RuntimeError(card['blocker'])
    manifest = json.loads((args.arms / 'manifest.json').read_text())
    assert manifest['source_sha'] == source and manifest['numeric_mode'] == LIBRARY_MODE
    defines = card.get('variants', {}).get(args.variant)
    if defines is None:
        assert args.variant == 'default'
        defines = card['candidate_defines']
    assert [token for token in manifest['defines_A'].split() if token != '-D'] == card.get('variant_baseline_defines', {}).get(args.variant, card['baseline_defines'])
    assert [token for token in manifest['defines_B'].split() if token != '-D'] == defines
    library = manifest['library']
    libraries = {arm: args.arms / manifest['libraries'][arm] for arm in ('A', 'B')}
    assert all(path == capi_ab_arm.library_path(args.arms / arm, library) for arm, path in libraries.items())
    hashes = {arm: sha(path) for arm, path in libraries.items()}
    assert hashes == manifest['hashes']
    assert manifest['binding'] == card.get('variant_bindings', {}).get(args.variant, card['binding'])
    args.output.mkdir(parents=True, exist_ok=False)
    # Independent structural/gradient gates run before measured public calls.
    required=card.get('variant_native_checks',{}).get(args.variant,card.get('native_checks',[]))
    assert set(manifest.get('native_checks',{}))=={check['name'] for check in required}
    for check in required:
        receipt=manifest['native_checks'][check['name']]
        binary=args.arms/check['name']
        assert receipt['source_sha']==source and receipt['numeric_mode']==LIBRARY_MODE and receipt['vendor']=='apple'
        assert receipt['defines']==defines and receipt['sha256']==sha(binary)
        with (args.output/(check['name']+'.log')).open('x') as stream:
            outcome=subprocess.run([str(binary.resolve())],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if outcome.returncode:raise RuntimeError('independent prerequisite failed rc='+str(outcome.returncode)+'; '+str(args.output/(check['name']+'.log')))
    records = {}
    # One process per arm, serial: only one arm uses the owned GPU at a time (a timing harness, serial by design).
    for arm in ('A', 'B'):
        env = capi_ab_arm.arm_env(libraries[arm].parent, pythonpath=[ROOT / 'tools'])
        assert env['MOJOLEARN_LIB_NAME'] == library
        env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        output = args.output / (arm + '.json')
        command = [sys.executable, str(caller(args.idea, card.get('variant_callers', {}).get(args.variant, 'caller.py'))),
                   '--arm', arm, '--variant', args.variant, '--output', str(output)]
        with (args.output / (arm + '.log')).open('x') as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('capture failed rc=' + str(result.returncode) + '; retained ' + str(args.output / (arm + '.log')))
        packet = json.loads(output.read_text())
        assert packet['source_sha'] == source and packet['arm'] == arm
        assert packet['binding']['sha256'] == hashes[arm]
        records[arm] = packet
    A, B = records['A'], records['B']
    assert set(A['cases']) == set(B['cases']) and A['cases']
    metrics = {}
    for case in A['cases']:
        left, right = A['cases'][case], B['cases'][case]
        assert left['contract'] == right['contract']
        for field in card.get('variant_semantic_equal_fields',{}).get(args.variant,card.get('semantic_equal_fields',[])):
            assert field in left and field in right, 'missing semantic field '+field
            assert left[field] == right[field], 'semantic contract changed: '+case+'/'+field
        for name, spec in left['metrics'].items():
            other = right['metrics'][name]
            assert spec['rtol'] == other['rtol'] and spec['atol'] == other['atol']
            metrics[case + '/' + name] = judge(spec['value'], other['value'], spec['rtol'], spec['atol'], spec.get('opponent'))
    ok = all(item['ok'] for item in metrics.values())
    result = dict(schema=1, id=args.idea, status='PASS' if ok else 'HOLD_quality', source_sha=source,
                  hashes=hashes, variants=args.variant, records=records, metrics=metrics, rule=RULE,
                  promotion_authorized=False,correctness_only=correctness_only,performance='pending',
                  qualification='untimed actual caller A/B correctness; performance/opponent gates pending' if correctness_only else 'actual caller A/B; opponent admission and repeated-call speed review owed')
    (args.output / 'receipt.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print('APPLE_FAST_PAIR status=' + result['status'] + ' metrics=' + str(len(metrics)) + ' receipt=' + str(args.output / 'receipt.json'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
