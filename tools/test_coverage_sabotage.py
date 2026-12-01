"""Fault evidence must establish detection and restoration, not merely difference."""
import copy
import hashlib
import json
import subprocess

import pytest

import coverage_sabotage as gate


@pytest.fixture
def trial(tmp_path):
    arm = dict(arm='coverage-test', patch='unit.patch', bindings=['build_core_host'], lanes=['one'])
    (tmp_path / 'unit.patch').write_text('a retained injected value fault\n')
    clean = dict(commit='a' * 40, vendor='cpu-test', platform='test', mode='identical',
                 repeats=1, complete=True, heldout={'base': {'X': 'held'}, 'odd': {'X': 'held-odd'}},
                 fixtures={'base': {'X': 'same'}, 'odd': {'X': 'odd'}},
                 package={'version': 'alpha', 'python': '3', 'numpy': '2', 'bindings': [
                     {'module': '_mojolearn_core_host', 'sha256': 'a' * 64, 'size': 10}]},
                 resume_signature={'source_sha256': 'c' * 64, 'environment_sha256': 'd' * 64,
                                   'options': {'lanes': 'one', 'fixtures': 'base,odd', 'repeats': 1}},
                 cells={f'one/{fx}': {'verdict': 'STABLE', 'hashes': ['a' * 16],
                                     'infer_verdict': 'STABLE', 'infer': ['c' * 16]}
                        for fx in ('base', 'odd')})
    sab = copy.deepcopy(clean)
    sab['package']['bindings'][0]['sha256'] = 'b' * 64
    sab['resume_signature']['source_sha256'] = 'e' * 64
    sab['cells']['one/base']['hashes'] = ['d' * 16]
    restored = copy.deepcopy(clean)

    def run(evidence=None, batch_bindings=()):
        paths = []
        for label, data in zip(('clean', 'sabotaged', 'restored'), (clean, sab, restored)):
            path = tmp_path / (label + '.json')
            path.write_text(json.dumps(data))
            paths.append(path)
        review = None
        if evidence is not None:
            evidence.update(arm=arm['arm'], patch_sha256=hashlib.sha256((tmp_path / arm['patch']).read_bytes()).hexdigest(),
                            records={key: hashlib.sha256(path.read_bytes()).hexdigest()
                                     for key, path in zip(('clean', 'sabotaged', 'restored'), paths)})
            review = tmp_path / 'review.json'
            review.write_text(json.dumps(evidence))
        return gate.check(arm, *paths, evidence_path=review, root=tmp_path, batch_bindings=batch_bindings)

    return arm, clean, sab, restored, run


def test_complete_changed_result_and_exact_restoration_pass(trial):
    assert trial[-1]() == 0


@pytest.mark.parametrize("record_index", [1, 2, 3])
def test_partial_binding_inventory_cannot_qualify_a_fault_record(trial, record_index):
    trial[record_index]["package"]["bindings_error"] = "native module has no retained path"
    assert trial[-1]() == 1


def test_new_loaded_inventory_cannot_be_replaced_by_installed_host_files(trial):
    _, clean, sab, restored, run = trial
    for record in (clean, sab, restored):
        record["host"] = {"families": {"installed": dict(sha256="b" * 64, size=1)}}
    clean["package"].update(binding_provenance_protocol="loaded-native-v2", bindings=[])
    assert run() == 1


@pytest.mark.parametrize('failure', [
    'unstable-clean', 'wrong-commit', 'wrong-vendor', 'wrong-fixture', 'missing-fault-cell',
    'missing-clean-cell', 'missing-restored-cell', 'missing-part', 'incomplete',
    'restore-moved', 'restore-binary', 'unchanged-binary', 'unrelated-binary',
    'no-build-provenance', 'wrong-options', 'wrong-source-restoration', 'unstable-part',
    'missing-fixture-everywhere', 'empty-fault-hash', 'failed-probe',
])
def test_invalid_evidence_never_counts_as_a_catch(trial, failure):
    _, clean, sab, restored, run = trial
    if failure == 'unstable-clean': clean['cells']['one/base']['verdict'] = 'DIVERGENT'
    elif failure == 'wrong-commit': sab['commit'] = 'b' * 40
    elif failure == 'wrong-vendor': sab['vendor'] = 'other-device'
    elif failure == 'wrong-fixture': sab['fixtures']['base']['X'] = 'changed'
    elif failure == 'missing-fault-cell': del sab['cells']['one/odd']
    elif failure == 'missing-clean-cell': del clean['cells']['one/odd']
    elif failure == 'missing-restored-cell': del restored['cells']['one/odd']
    elif failure == 'missing-part': del sab['cells']['one/base']['infer']
    elif failure == 'incomplete': sab['complete'] = False
    elif failure == 'restore-moved': restored['cells']['one/base']['hashes'] = ['d' * 16]
    elif failure == 'restore-binary': restored['package']['bindings'][0]['sha256'] = 'b' * 64
    elif failure == 'unchanged-binary': sab['package'] = copy.deepcopy(clean['package'])
    elif failure == 'unrelated-binary':
        for r in (clean, sab, restored):
            r['package']['bindings'].append(dict(module='unrelated', size=10, sha256='f' * 64))
        sab['package']['bindings'][1]['sha256'] = 'e' * 64
    elif failure == 'no-build-provenance': clean['package']['bindings'] = []
    elif failure == 'wrong-options': sab['resume_signature']['options']['repeats'] = 2
    elif failure == 'wrong-source-restoration': restored['resume_signature']['source_sha256'] = 'f' * 64
    elif failure == 'unstable-part': clean['cells']['one/base']['infer_verdict'] = 'REFUSED'
    elif failure == 'missing-fixture-everywhere':
        for r in (clean, sab, restored):
            del r['fixtures']['odd']
            del r['cells']['one/odd']
    elif failure == 'empty-fault-hash': sab['cells']['one/base']['hashes'] = ['']
    elif failure == 'failed-probe': sab['cells']['one/base']['infer_verdict'] = 'REFUSED'
    assert run() == 1


@pytest.mark.parametrize('error', ['ImportError: missing extension', 'ModuleNotFoundError: numpy',
                                  'MemoryError: out of memory', 'ValueError: unnamed refusal'])
def test_unreviewed_or_infrastructure_refusal_is_not_detection(trial, error):
    _, _, sab, _, run = trial
    sab['cells']['one/base'] = dict(verdict='REFUSED', hashes=[], error=error)
    assert run() == 1
    if error.startswith('ValueError'):
        return
    assert run({'refusals': {'one/base': dict(error=error, product_check='kernel.validate',
                                             why_fault_reaches_check='reviewed')}}) == 1


def test_reviewed_product_refusal_requires_exact_record_bytes(trial):
    _, _, sab, _, run = trial
    error = 'ValueError: weights must have positive total'
    sab['cells']['one/base'] = dict(verdict='REFUSED', hashes=[], error=error)
    review = {'refusals': {'one/base': dict(error=error, product_check='weights.validate',
                                          why_fault_reaches_check='injected weight became zero')}}
    assert run(review) == 0
    review['refusals']['one/base']['error'] = 'different'
    assert run(review) == 1


def test_no_restore_record_is_incomplete(trial):
    arm = trial[0]
    assert gate.check(arm, 'absent-clean', 'absent-sab') == 1


def test_equivalence_reads_git_diff_and_rejects_runtime_changes(tmp_path, trial):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(tmp_path), *args], text=True).strip()
    git('init', '-q')
    git('config', 'user.name', 'Test')
    git('config', 'user.email', 'test@example.invalid')
    (tmp_path / 'runtime.mojo').write_text('original\n')
    git('add', 'runtime.mojo'); git('commit', '-qm', 'base')
    base = git('rev-parse', 'HEAD')
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'docs' / 'receipt.md').write_text('retained evidence\n')
    git('add', 'docs'); git('commit', '-qm', 'evidence')
    documentation = git('rev-parse', 'HEAD')
    _, clean, sab, restored, run = trial
    clean['commit'] = restored['commit'] = base
    sab['commit'] = documentation
    assert run({'source_equivalence': {'commits': [base, documentation], 'reason': 'documentation only'}}) == 0
    (tmp_path / 'runtime.mojo').write_text('changed\n')
    git('add', 'runtime.mojo'); git('commit', '-qm', 'runtime change')
    changed = git('rev-parse', 'HEAD')
    sab['commit'] = changed
    assert run({'source_equivalence': {'commits': [base, changed], 'reason': 'claimed equivalent'}}) == 1


def test_recorded_batch_movement_is_value_evidence_not_infrastructure_failure(trial):
    _, clean, sab, restored, run = trial
    for record in (clean, sab, restored):
        for cell in record['cells'].values():
            record['batch_protocol'] = {'alone': 16}
            cell.update(batch=['a' * 16], batch_verdict='STABLE')
    sab['cells']['one/base'].update(batch=['BATCH_MOVED:row:0'], batch_verdict='BATCH_MOVED')
    assert run() == 0


def test_reviewed_independent_oracle_failure_needs_every_repeat(trial):
    _, _, sab, _, run = trial
    errors = ['distributed distances and the independent plain distances differ: 512 bytes']
    sab['cells']['one/base'] = dict(verdict='DIVERGENT', hashes=[], oracle_errors=errors)
    assert run() == 1
    review = {'oracles': {'one/base': dict(errors=errors, product_check='identity_break._same_bytes',
                                         why_fault_reaches_check='fault changes the distributed merge distances')}}
    assert run(review) == 0
    sab['cells']['one/base']['oracle_errors'] = []
    assert run(review) == 1


def test_base_build_script_maps_to_the_base_extension(trial):
    arm, clean, sab, restored, run = trial
    arm['bindings'] = ['build']
    for record in (clean, sab, restored):
        record['package']['bindings'][0]['module'] = '_mojolearn'
    assert run() == 0


def test_batch_bindings_let_other_arms_change_their_bindings(trial):
    arm, clean, sab, restored, run = trial
    for record in (clean, sab, restored):
        record['package']['bindings'].append({'module': '_mojolearn_gbdt_host', 'sha256': 'f' * 64, 'size': 10})
    sab['package']['bindings'][1]['sha256'] = '9' * 64
    assert run() == 1          # alone, another binding's change is not this arm's closure
    assert run(batch_bindings=['build_gbdt_host']) == 0
    sab['package']['bindings'][0]['sha256'] = 'a' * 64
    assert run(batch_bindings=['build_gbdt_host']) == 1   # this arm's own binding must still change


def test_batch_plan_separates_arms_whose_patches_reach_each_others_lanes():
    table = {
        'a': dict(arm='a', patch='a.patch', bindings=['build_x_decomp'], lanes=['la']),
        'b': dict(arm='b', patch='b.patch', bindings=['build_x_decomp_host'], lanes=['lb']),
        'c': dict(arm='c', patch='c.patch', bindings=['build_x_decomp'], lanes=['lc']),
        'd': dict(arm='d', patch='d.patch', bindings=['build_gbdt'], lanes=['ld']),
    }
    audit = {'native': [
        dict(entry='e1', sabotage_patches=['a.patch'], lanes=['la']),
        dict(entry='e2', sabotage_patches=['c.patch'], lanes=['la', 'lc']),   # c's patch moves a's lane
        dict(entry='e3', sabotage_patches=['b.patch'], lanes=['lb']),
    ]}
    batches = gate.batch_plan(table, audit, triage=lambda r: ('covered', r['lanes'], ''),
                              co_apply=lambda patches: True)
    got = {b['id']: b['arms'] for b in batches}
    assert got == {'gbdt-1': ['d'], 'x_decomp-1': ['a', 'b'], 'x_decomp-2': ['c']}
    first = [b for b in batches if 'a' in b['arms']][0]
    assert first['builds'] == ['build_x_decomp', 'build_x_decomp_host']
    assert first['columns'] == ['cpu', 'device']


def test_batch_plan_splits_patches_that_do_not_apply_together():
    table = {n: dict(arm=n, patch=n + '.patch', bindings=['build'], lanes=['l' + n]) for n in ('a', 'b')}
    audit = {'native': [dict(sabotage_patches=[a['patch']], lanes=a['lanes']) for a in table.values()]}
    batches = gate.batch_plan(table, audit, triage=lambda r: ('covered', r['lanes'], ''),
                              co_apply=lambda patches: len(patches) < 2)
    assert sorted(b['arms'] for b in batches) == [['a'], ['b']]
    assert {b['family'] for b in batches} == {'core'}


def test_unmapped_patch_remains_the_only_fault_in_its_batch():
    table = {n: dict(arm=n, patch=n + '.patch', bindings=['build'], lanes=['l' + n]) for n in ('a', 'b')}
    audit = {'native': [dict(sabotage_patches=['b.patch'], lanes=['lb'])]}
    batches = gate.batch_plan(table, audit, triage=lambda r: ('covered', r['lanes'], ''),
                              co_apply=lambda patches: True)
    assert [b['arms'] for b in batches] == [['a'], ['b']]


def test_broad_and_precise_native_reach_both_exclude_a_batch_partner():
    table = {n: dict(arm=n, patch=n + '.patch', bindings=['build'], lanes=['l' + n]) for n in ('a', 'b')}
    audit = {'native': [dict(sabotage_patches=['a.patch'], lanes=['la'], lanes_wide=['lb'], lanes_closure=2),
                        dict(sabotage_patches=['b.patch'], lanes=['lb'], lanes_wide=[], lanes_closure=1)]}
    batches = gate.batch_plan(table, audit, triage=lambda r: ('covered', r['lanes'], ''), co_apply=lambda p: True)
    assert [b['arms'] for b in batches] == [['a'], ['b']]


def test_reload_fault_requires_real_disagreement_in_predictions():
    clean = {'model_verdict': 'STABLE', 'model': ['a' * 16]}
    fault = dict(clean, model_verdict='RELOAD-MOVED', infer=['b' * 16], reload=['c' * 16])
    assert gate.negative_control_moves(fault, clean, 'model')
    for invalid in ([], ['uncomputed'], fault['infer']):
        assert not gate.negative_control_moves(dict(fault, reload=invalid), clean, 'model')


def test_batch_plan_keeps_arms_of_one_patch_in_one_build():
    table = {n: dict(arm=n, patch='same.patch', bindings=['build_rf'], lanes=['l' + n]) for n in ('a', 'b')}
    audit = {'native': [dict(entry='e', sabotage_patches=['same.patch'], lanes=['la', 'lb'])]}
    batches = gate.batch_plan(table, audit, triage=lambda r: ('covered', r['lanes'], ''),
                              co_apply=lambda patches: len(patches) == len(set(patches)))
    assert [b['arms'] for b in batches] == [['a', 'b']]
    assert batches[0]['patches'] == ['same.patch']


# Declared reviews (lane sab-missed-5, 2026-11-23): a committed review binds to a run only for a
# matching refusal under the reviewed patch bytes, and `check` still decides.
def _declared(arm, tmp_path, pattern=r'ValueError: weights must have positive total', patch_sha=None):
    patch_sha = patch_sha or hashlib.sha256((tmp_path / arm['patch']).read_bytes()).hexdigest()
    return {arm['arm']: {'one/base': dict(product_check='weights.validate', why_fault_reaches_check='zeroed weight',
                                          error_match=pattern, patch_sha256=patch_sha)}}


def _bind(trial, tmp_path, reviews):
    arm, clean, sab, restored, _ = trial
    paths = []
    for label, data in zip(('clean', 'sabotaged', 'restored'), (clean, sab, restored)):
        path = tmp_path / (label + '.json')
        path.write_text(json.dumps(data))
        paths.append(path)
    out = tmp_path / 'declared-evidence.json'
    n = gate.review(arm, *paths, out, reviews=reviews, root=tmp_path)
    verdict = gate.check(arm, *paths, evidence_path=out if out.exists() else None, root=tmp_path)
    return n, verdict


def test_declared_review_binds_a_matching_refusal(trial, tmp_path):
    arm, _, sab, _, _ = trial
    sab['cells']['one/base'] = dict(verdict='REFUSED', hashes=[], error='ValueError: weights must have positive total\nTraceback ...')
    assert _bind(trial, tmp_path, _declared(arm, tmp_path)) == (1, 0)


def test_declared_review_binds_a_matching_byte_oracle(trial, tmp_path):
    arm, _, sab, _, _ = trial
    errors = ['DistributedIVFIndex distances and plain IVFIndex distances differ: 512 bytes of 2048']
    sab['cells']['one/base'] = dict(verdict='DIVERGENT', hashes=['5d3b3464bad871b8'], oracle_errors=errors)
    pattern = r'DistributedIVFIndex distances and plain IVFIndex distances differ: [0-9]+ bytes of [0-9]+'
    assert _bind(trial, tmp_path, _declared(arm, tmp_path, pattern=pattern)) == (1, 0)
    sab['cells']['one/base']['oracle_errors'] = ['a different oracle differs: 1 bytes of 8']
    assert _bind(trial, tmp_path, _declared(arm, tmp_path, pattern=pattern)) == (0, 1)


@pytest.mark.parametrize('case', ['other-error', 'other-patch', 'infrastructure', 'not-refused'])
def test_declared_review_never_binds_anything_else(trial, tmp_path, case):
    arm, _, sab, _, _ = trial
    error = 'ValueError: weights must have positive total'
    reviews = _declared(arm, tmp_path)
    if case == 'other-error':
        error = 'ValueError: a different refusal'
    elif case == 'other-patch':
        reviews = _declared(arm, tmp_path, patch_sha='0' * 64)
    elif case == 'infrastructure':
        error = 'ImportError: cannot load the binding'
        reviews = _declared(arm, tmp_path, pattern=r'ImportError: .*')
    sab['cells']['one/base'] = dict(verdict='REFUSED', hashes=[], error=error)
    if case == 'not-refused':
        sab['cells']['one/base'] = dict(verdict='STABLE', hashes=['a' * 16], infer_verdict='STABLE', infer=['c' * 16])
    n, verdict = _bind(trial, tmp_path, reviews)
    assert verdict == 1
    assert n == (1 if case == 'infrastructure' else 0)


def test_committed_reviews_name_existing_arms_lanes_and_current_patch_bytes():
    table = gate.arms()
    for arm_name, cells in gate.declared_reviews().items():
        arm = table[arm_name]
        digest = hashlib.sha256(open(gate.os.path.join(gate.ROOT, arm['patch']), 'rb').read()).hexdigest()
        for key, entry in cells.items():
            assert key.split('/', 1)[0] in arm['lanes'], (arm_name, key)
            assert entry['patch_sha256'] == digest, (arm_name, key, 'a changed patch needs a new review')


def _sided_records(tmp_path, lane, sab_cell):
    """clean, sabotaged and restored CPU-side records of one lane, the sabotaged cell replaced."""
    base = dict(complete=True, side='cpu', vendor='cpu-test', platform='test', mode='identical', repeats=1,
                fixtures={'base': {'X': 'same'}},
                cells={f'{lane}/base': {'verdict': 'STABLE', 'hashes': ['a' * 16]}})
    sab = copy.deepcopy(base)
    sab['cells'][f'{lane}/base'] = sab_cell
    paths = []
    for label, data in zip(('clean', 'sabotaged', 'restored'), (base, sab, copy.deepcopy(base))):
        path = tmp_path / f'{lane}-{label}.json'
        path.write_text(json.dumps(data))
        paths.append(path)
    return paths


_MISMATCH = ('AssertionError: check-generic-other (cpu side): ARIMA: MISMATCH: output 0, first differing element at '
             'index [0, 2] (flat 2): gpu=0.3421683609485626 cpu=0.342168390750885\nTraceback ...')


def test_a_twin_lane_moves_with_its_faulted_side_on_the_other_side(tmp_path):
    # lane sab-triage-1: check-generic-* compares both sides in one cell, so a GPU-only fault refuses its CPU cell too
    arm = dict(arm='coverage-test-gpu', side='gpu', bindings=['build'], lanes=['check-generic-other'])
    paths = _sided_records(tmp_path, 'check-generic-other', {'verdict': 'REFUSED', 'hashes': [], 'error': _MISMATCH})
    assert gate.stays_put(arm, 'cpu', *paths) == []


def test_identical_refusals_are_not_a_stable_unaffected_side(tmp_path):
    arm = dict(arm='gpu-arm', side='gpu', lanes=['one'])
    refused = {'verdict': 'REFUSED', 'error': 'could not load'}
    paths = _sided_records(tmp_path, 'one', refused)
    for path in paths:
        doc = json.loads(path.read_bytes())
        doc['cells']['one/base'] = refused
        path.write_text(json.dumps(doc))
    assert gate.stays_put(arm, 'cpu', *paths)


@pytest.mark.parametrize('lane, error', [
    ('one', _MISMATCH),                                            # not a twin lane: the fault reached the CPU code
    ('check-generic-other', 'AssertionError: check-generic-other (cpu side): ARIMA.check raised RuntimeError: x'),
])
def test_any_other_movement_on_the_other_side_still_fails(tmp_path, lane, error):
    arm = dict(arm='coverage-test-gpu', side='gpu', bindings=['build'], lanes=[lane])
    paths = _sided_records(tmp_path, lane, {'verdict': 'REFUSED', 'hashes': [], 'error': error})
    assert any('moved' in failure for failure in gate.stays_put(arm, 'cpu', *paths))


@pytest.mark.parametrize("problem", [None, "missing", "wrong backend", "different fixture", "unmoved", "N/A"])
def test_gpu_batch_requires_cpu_only_evidence_for_samba(tmp_path, trial, problem, monkeypatch):
    from identity_break import GPU_INSTALL_CPU_NA

    # The table is empty since the SambaStack lanes left (2026-12-01); the rule is held on a
    # lane planted in it for this test ("samba" is only the fixture's lane name here).
    monkeypatch.setitem(GPU_INSTALL_CPU_NA, "samba", "a training-stack lane's CPU column is verified on the "
                        "CPU-only installation")
    arm, clean, sab, restored, _ = trial
    arm.update(side="cpu+gpu", lanes=["samba"])
    exclusion = {"verdict": "N/A", "hashes": ["n/a:gpu-install: " + GPU_INSTALL_CPU_NA["samba"]]}
    paths = {}
    for run in ("gpu", "cpu", "cpu-only"):
        if run == "cpu-only" and problem == "missing":
            continue
        paths[run] = []
        for phase, source in zip(("clean", "sab", "restored"), (clean, sab, restored)):
            record = copy.deepcopy(source)
            record["side"] = "gpu" if run == "gpu" else "cpu"
            record["vendor"] = "nvidia-test" if run == "gpu" else "cpu-test"
            record["package"]["loaded_backend"] = "cpu" if run == "cpu-only" else "cuda"
            record["resume_signature"]["options"]["lanes"] = "samba"
            for fixture in record["fixtures"]:
                value = record["cells"].pop("one/" + fixture)
                record["cells"]["samba/" + fixture] = exclusion if run == "cpu" else value
            if run == "cpu-only" and phase == "sab":
                if problem == "wrong backend":
                    record["package"]["loaded_backend"] = "cuda"
                if problem == "different fixture":
                    record["fixtures"]["base"]["X"] = "unrelated"
                if problem == "unmoved":
                    record["cells"]["samba/base"] = clean["cells"]["one/base"]
            if run == "cpu-only" and problem == "N/A":
                record["cells"]["samba/base"] = exclusion
            path = tmp_path / f"{run}-{phase}.json"
            path.write_text(json.dumps(record))
            paths[run].append(path)
    assert gate.check_sides(arm, paths, root=tmp_path) == (0 if problem is None else 1)


def test_full_fault_receipt_requires_every_current_arm_once():
    table = {"a": {"lanes": ["alpha"]}, "b": {"lanes": ["beta"]}}
    plan = {"batches": [{"id": "one", "arms": ["a"]}, {"id": "two", "arms": ["b"]}]}
    a = "a\tbuild\tCAUGHT\talpha\tjob\trestored\t1"
    b = "b\tbuild\tCAUGHT\tbeta\tjob\trestored\t1"
    complete = gate.batch_receipt(plan, ["one", "two"], True, [a, b], table, 0)
    assert complete["complete_current_manifest"]
    for rows in ([a], [a, a], [a, b.replace("CAUGHT", "GPU-OWED")], [a, b.replace("beta", "alpha")]):
        assert not gate.batch_receipt(plan, ["one", "two"], True, rows, table, 0)["selection_passed"]
    targeted = gate.batch_receipt(plan, ["one"], False, [a], table, 0)
    assert targeted["selection_passed"] and not targeted["complete_current_manifest"]
    assert not gate.batch_receipt(plan, ["one"], True, [a], table, 0)["selection_passed"]
