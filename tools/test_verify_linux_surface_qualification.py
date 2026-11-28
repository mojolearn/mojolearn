#!/usr/bin/env python3
"""Small synthetic evidence tests. Main lane alone runs this file."""
import copy
import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import verify_linux_surface_qualification as gate


def bits(n, d):
    return {'shape': [n, d], 'uint32': [[0] * d for _ in range(n)],
            'float32_le_sha256': hashlib.sha256(struct.pack('<I', 0) * n * d).hexdigest()}


def quality():
    rows = []
    for profile, (n, q, d) in gate.FIXTURES.items():
        rows.append({'profile': profile, 'passed': True, 'binding_sha256': 'abc',
                     'binding_mode_code': 1, 'fitted_mode': 'identical',
                     'training_input': bits(n, 3), 'query_input': bits(q, 3),
                     'training_embedding': bits(n, d), 'query_embedding': bits(q, d),
                     'quality': {'trustworthiness': 0.9, 'retention': 0.5},
                     'control_margins': {'trustworthiness': 0.4, 'retention': 0.3},
                     'controls': {name: {'trustworthiness': 0.5, 'retention': 0.2} for name in
                                  ('query_embedding_permutation', 'training_embedding_permutation')}})
    return {'status': 'PASS', 'profile': 'expanded', 'mode': 'identical', 'k': 5,
            'thresholds': {'trustworthiness': 0.85, 'retention': 0.35, 'minimum_control_margin': 0.15},
            'results': rows}


class AdmissionTests(unittest.TestCase):
    def test_all_mamba_corpora_are_hashed_and_nested_mutations_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'tools').mkdir()
            (root / 'tools/linux_surface_qualification.sh').write_text('# fixture driver')
            for case in gate.CORPUS_CASES:
                path = root / 'checks/native_tests/fixtures/mamba' / case
                path.mkdir(parents=True)
                (path / 'x.f32').write_bytes(b'input')
                (path / 'reference.f64').write_bytes(b'reference')
            first = gate.sources(root)
            for case in gate.CORPUS_CASES:
                self.assertIn('checks/native_tests/fixtures/mamba/' + case + '/x.f32', first)
            changed = root / 'checks/native_tests/fixtures/mamba/mamba2/m2_base_b2_l4_d32/reference.f64'
            changed.write_bytes(b'changed reference')
            self.assertNotEqual(first, gate.sources(root))

    def test_missing_nested_mamba_corpus_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'tools').mkdir()
            (root / 'tools/linux_surface_qualification.sh').write_text('# fixture driver')
            for case in gate.CORPUS_CASES[:-1]:
                path = root / 'checks/native_tests/fixtures/mamba' / case
                path.mkdir(parents=True)
                (path / 'x.f32').write_bytes(b'input')
            with self.assertRaisesRegex(ValueError, 'mamba3/m3_base'):
                gate.sources(root)

    def test_complete_expanded_quality(self):
        gate.check_quality(quality(), 'identical', 'abc')

    def test_missing_duplicate_and_wrong_mode(self):
        for mutation in ('missing', 'duplicate', 'mode', 'binding'):
            record = quality()
            if mutation == 'missing':
                record['results'].pop()
            elif mutation == 'duplicate':
                record['results'][1] = copy.deepcopy(record['results'][0])
            elif mutation == 'mode':
                record['results'][0]['binding_mode_code'] = 0
            else:
                record['results'][0]['binding_sha256'] = 'different'
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                gate.check_quality(record, 'identical', 'abc')

    def test_pass_boolean_cannot_hide_failed_metric(self):
        record = quality()
        record['results'][0]['quality']['trustworthiness'] = 0.8
        with self.assertRaises(ValueError):
            gate.check_quality(record, 'identical', 'abc')

    def test_raw_hash_and_nonfinite(self):
        for value in (1, 0x7f800000, 0x7fc00000, -1):
            record = quality()
            record['results'][0]['query_embedding']['uint32'][0][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                gate.check_quality(record, 'identical', 'abc')

    def test_weakened_contract_refused(self):
        record = quality()
        record['thresholds']['trustworthiness'] = 0.1
        with self.assertRaises(ValueError):
            gate.check_quality(record, 'identical', 'abc')


    def test_compare_matches_and_rejects_wrong_source_or_bits(self):
        left = {'vendor': 'hip', 'source_sha256': 'source', 'wheel_sha256': 'hipwheel',
                'evidence_sha256': {'qualification-sources.json': 'tests'}}
        right = dict(left, vendor='cuda', wheel_sha256='cudawheel')
        qa = quality()
        for row in qa['results']:
            row.update(parameters={}, transform_schedule={}, fitted_config=[])
        qb = copy.deepcopy(qa)
        with mock.patch.object(gate, 'retained', side_effect=[(left, qa), (right, qb)]), \
                mock.patch.object(gate, 'sha', return_value='certificate'):
            result = gate.compare(Path('/fetched/amd'), Path('/fetched/nvidia'))
        self.assertEqual(result['compared_arrays'], 24)
        for mismatch in ('source', 'bits', 'vendor'):
            r, q = copy.deepcopy(right), copy.deepcopy(qb)
            if mismatch == 'source':
                r['source_sha256'] = 'stale'
            elif mismatch == 'vendor':
                r['vendor'] = 'hip'
            else:
                q['results'][0]['query_embedding']['uint32'][0][0] = 1
            with self.subTest(mismatch=mismatch), \
                    mock.patch.object(gate, 'retained', side_effect=[(left, qa), (r, q)]), \
                    self.assertRaises(ValueError):
                gate.compare(Path('/fetched/amd'), Path('/fetched/nvidia'))



class PluginArches(unittest.TestCase):
    """Each plugin's sets come from gpu_plugins.required_sets: mojolearn-nvidia
    carries native sm_89 and the PTX slot sm_80 (Andrew 2026-10-10: PTX is a
    normal target; no flag), mojolearn-amd gfx942."""

    def test_plugin_arches_read_from_the_registry(self):
        # the PTX slot is in the release while gpu_plugins ships it (`ptx_shipped`, off since
        # 0.8.39 while the wheel is over PyPI's 100 MiB limit)
        ptx = gate.load_gpu_plugins().PLUGINS['cuda'].get('ptx_shipped', True)
        cuda = ['cuda/sm_89'] + (['cuda/sm_80'] if ptx else [])
        self.assertEqual(gate.PLUGIN_ARCHES['cuda'], frozenset(cuda))
        self.assertEqual(gate.PLUGIN_ARCHES['hip'], frozenset({'hip/gfx942'}))
        self.assertTrue(gate.plugin_arch_set_ok('cuda', cuda))
        self.assertEqual(gate.plugin_arch_set_ok('cuda', ['cuda/sm_89', 'cuda/sm_80']), ptx)
        self.assertFalse(gate.plugin_arch_set_ok('cuda', ['cuda/sm_89', 'hip/gfx942']))

    def test_gfx950_is_an_optional_amd_set(self):
        # lane amd-gfx950-1 (2026-11-28): MI350X/MI355X ride beside the gfx942 slot, as sm_90a beside sm_89
        self.assertEqual(gate.OPTIONAL_ARCHES['hip'], frozenset({'hip/gfx950'}))
        self.assertNotIn('hip/gfx950', gate.RELEASE_ARCHES)
        self.assertIn('hip/gfx950', gate.REGISTERED_ARCHES)
        self.assertTrue(gate.plugin_arch_set_ok('hip', ['hip/gfx942']))
        self.assertTrue(gate.plugin_arch_set_ok('hip', ['hip/gfx942', 'hip/gfx950']))
        self.assertFalse(gate.plugin_arch_set_ok('hip', ['hip/gfx950']))
        self.assertFalse(gate.plugin_arch_set_ok('hip', ['hip/gfx942', 'hip/gfx90a']))
        plugins = gate.load_gpu_plugins()
        self.assertTrue(plugins.valid_arches('amd', ['gfx942']))
        self.assertTrue(plugins.valid_arches('amd', ['gfx942', 'gfx950']))
        self.assertFalse(plugins.valid_arches('amd', ['gfx950']))
        self.assertEqual(plugins.required_sets('hip'), {('hip', 'gfx942')})

if __name__ == '__main__':
    unittest.main()
