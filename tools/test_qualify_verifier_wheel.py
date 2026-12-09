"""tools/qualify_verifier_wheel.py against what the core verify really prints (lane verify-in-core round 3, sub-lane T3,
2026-12-08): the coverage listing, the evidence document (mojolearn.core-verify-evidence.v1) and the tamper test, the
identical PTX column's library (mojolearn_core_sm_80_identical), the installed guard over the C library's adapter, and
the wheel / installed-interpreter routes. The old package's reports (cells per lane/fixture/part/side, IDENTICAL /
DIVERGENT, the models manifest, the v2 self-test sides, the PTX selection receipt) are gone with that package; nothing
here builds them. Nothing here installs or runs a wheel: every subprocess is faked.
"""
import copy
import json
import unittest

from qualify_verifier_wheel import (EVIDENCE_FORMAT, EXPANDED_API_GUARD, LIBRARY_RE, OUTCOMES, PTX_LIBRARY,
                                    TAMPER_FORMAT, admit, admit_ptx_selection, expanded_checks, parse_coverage,
                                    ptx_smoke_device, verdict_of)

ALL = ('mojolearn', 'mojolearn-core', 'mojolearn-nvidia', 'mojolearn-amd')


def ptx_install():
    return dict(vendor='cuda', gpu_arch='sm_80', library=PTX_LIBRARY, numeric_mode='identical')


def quick(outcomes):
    """A --quick evidence document whose cells carry OUTCOMES, with counts, verdict and exit as the core derives them."""
    cells = []
    for i, outcome in enumerate(outcomes):
        digest = '%016x' % (i + 1) if outcome in ('MATCHED', 'OWED', 'DIFFERS') else ''
        expected = digest if outcome == 'MATCHED' else ('f' * 16 if outcome == 'DIFFERS' else '')
        cells.append(dict(lane='lane%d' % i, kind='estimator', outcome=outcome, digest=digest, expected=expected,
                          text='', ns=1000))
    counts = {k: 0 for k in ('matched', 'differs', 'owed', 'refused', 'not_on_column', 'unstable')}
    for outcome in outcomes:
        counts[outcome.lower()] += 1
    verdict, code = verdict_of(counts)
    return dict(format=EVIDENCE_FORMAT, provenance=dict(numeric_mode='identical', column='cpu'),
                contract='identical', selection=dict(quick=True), cells=cells, counts=counts, verdict=verdict,
                exit=code)


def tamper(n=2):
    return dict(format=TAMPER_FORMAT, provenance=dict(numeric_mode='identical'), passed=True,
                lanes=[dict(lane='lane%d' % i, untouched='MATCHED', tampered='DIFFERS', digest='%016x' % (i + 1),
                            tampered_digest='%016x' % (i + 100), caught=True) for i in range(n)])


COVERAGE = ("digest 1  fixture base  kind estimator  lane 1  lanes 1  name KMeans  reference 1  unlisted 0  why listed\n"
            "digest 0  fixture -  kind function  lane 0  lanes 0  name pairwise  reference 0  unlisted 1  why no lane yet\n"
            "coverage: 2 rows\n")


class PTXQualificationTests(unittest.TestCase):
    def test_the_ptx_column_is_the_sm_80_identical_library(self):
        self.assertEqual(admit_ptx_selection(ptx_install()),
                         dict(library=PTX_LIBRARY, arch='sm_80', numeric_mode='identical'))
        self.assertEqual(ptx_smoke_device(ptx_install()), 'sm_80')

    def test_any_other_library_never_qualifies(self):
        changes = [
            lambda d: d.update(vendor='cpu'),
            lambda d: d.update(vendor='hip'),
            lambda d: d.update(gpu_arch='sm_89'),
            lambda d: d.update(gpu_arch=None),
            lambda d: d.update(library='mojolearn_core_sm_89_identical'),
            lambda d: d.update(library='mojolearn_core_sm_80_fast'),
            lambda d: d.update(library='mojolearn_core'),
            lambda d: d.update(numeric_mode='fast'),
            lambda d: d.pop('library'),
        ]
        for change in changes:
            installed = ptx_install()
            change(installed)
            with self.subTest(change=change):
                with self.assertRaises(AssertionError):
                    admit_ptx_selection(installed)
                self.assertIsNone(ptx_smoke_device(installed))

    def test_library_names_parse_into_target_and_mode(self):
        for name, target in (('mojolearn_core', None), ('mojolearn_core_sm_80_identical', 'sm_80'),
                             ('mojolearn_core_sm_89_fast', 'sm_89'), ('mojolearn_core_gfx942_identical', 'gfx942'),
                             ('mojolearn_core_metal_identical', 'metal')):
            with self.subTest(name=name):
                self.assertEqual(LIBRARY_RE.fullmatch(name).group(1), target)
        for name in ('mojolearn_core_sm_80', 'mojolearn_core_sm_80_exact', 'mojolearn_native', 'libmojolearn_core'):
            with self.subTest(name=name):
                self.assertIsNone(LIBRARY_RE.fullmatch(name))

    def test_ptx_scope_refuses_cpu_only_before_starting_jobs(self):
        from unittest.mock import patch
        from qualify_verifier_wheel import main
        with patch('sys.argv', ['qualifier', '--require-ptx', '--scope', 'cpu-only',
                               '--output', '/nonexistent']), patch('subprocess.Popen') as spawn:
            with self.assertRaises(SystemExit):
                main()
            spawn.assert_not_called()

    def test_wrong_library_stops_before_the_verify_jobs(self):
        from pathlib import Path
        from qualify_verifier_wheel import qualify_jobs
        calls = []

        def run(name, *args, **kw):
            calls.append(name)
            return dict(vendor='cuda', gpu_arch='sm_89', library='mojolearn_core_sm_89_identical',
                        numeric_mode='identical')
        with self.assertRaises(AssertionError):
            qualify_jobs(run, lambda: None, dict(require_ptx=True, source_commit=None),
                         '/python', Path('/work'), Path('/out'), 'expanded', None, '1.0')
        self.assertEqual(calls, ['installed'])


class VerifyQuickAdmissionTests(unittest.TestCase):
    def test_every_lane_matched_is_admitted(self):
        doc = quick(['MATCHED'] * 3)
        self.assertEqual((doc['verdict'], doc['exit']), ('VERIFIED', 0))
        admit('verify-quick', doc)

    def test_owed_lanes_with_their_digest_are_the_honest_no_reference_answer(self):
        doc = quick(['MATCHED', 'OWED'])
        self.assertEqual((doc['verdict'], doc['exit']), ('NO REFERENCE', 5))
        admit('verify-quick', doc)
        broken = copy.deepcopy(doc)
        broken['cells'][1]['digest'] = ''
        with self.assertRaises(AssertionError):
            admit('verify-quick', broken)

    def test_a_difference_an_unstable_lane_or_a_refusal_fails(self):
        for outcome, verdict in (('DIFFERS', 'MISMATCH'), ('UNSTABLE', 'MISMATCH'), ('REFUSED', 'CANNOT RUN')):
            doc = quick(['MATCHED', outcome])
            with self.subTest(outcome=outcome):
                self.assertEqual(doc['verdict'], verdict)
                with self.assertRaises(AssertionError):
                    admit('verify-quick', doc)

    def test_the_headline_cannot_hide_a_cell(self):
        doc = quick(['MATCHED', 'DIFFERS'])
        doc.update(verdict='VERIFIED', exit=0)
        with self.assertRaises(AssertionError):
            admit('verify-quick', doc)
        doc = quick(['MATCHED', 'DIFFERS'])
        doc['counts'].update(differs=0, matched=2)
        with self.assertRaises(AssertionError):
            admit('verify-quick', doc)

    def test_malformed_documents_refuse(self):
        changes = [
            lambda d: d.update(format='mojolearn.verify-report.v2'),
            lambda d: d['provenance'].update(numeric_mode='fast'),
            lambda d: d['selection'].update(quick=False),
            lambda d: d.update(cells=[]),
            lambda d: d['cells'].append(dict(d['cells'][0])),
            lambda d: d['cells'][0].update(outcome='IDENTICAL'),
            lambda d: d['cells'][0].update(expected='e' * 16),
            lambda d: d['cells'][0].update(digest=''),
        ]
        for change in changes:
            doc = quick(['MATCHED', 'MATCHED'])
            change(doc)
            with self.subTest(change=change), self.assertRaises((AssertionError, KeyError)):
                admit('verify-quick', doc)

    def test_verdict_of_follows_the_core(self):
        zero = {k: 0 for k in ('matched', 'differs', 'owed', 'refused', 'not_on_column', 'unstable')}
        self.assertEqual(verdict_of(dict(zero, matched=4, not_on_column=2)), ('VERIFIED', 0))
        self.assertEqual(verdict_of(dict(zero, owed=1, refused=1)), ('CANNOT RUN', 4))
        self.assertEqual(verdict_of(dict(zero, owed=1, refused=1, unstable=1)), ('MISMATCH', 1))
        self.assertEqual(verdict_of(dict(zero, owed=1)), ('NO REFERENCE', 5))
        self.assertEqual(len(OUTCOMES), 6)


class TamperAndCoverageAdmissionTests(unittest.TestCase):
    def test_every_lane_caught_is_admitted(self):
        admit('self-test', tamper())
        doc = tamper()
        doc['lanes'][0]['untouched'] = 'OWED'
        admit('self-test', doc)

    def test_a_missed_tamper_or_a_bad_untouched_run_fails(self):
        changes = [
            lambda d: d.update(passed=False),
            lambda d: d.update(lanes=[]),
            lambda d: d.update(format=EVIDENCE_FORMAT),
            lambda d: d['provenance'].update(numeric_mode='fast'),
            lambda d: d['lanes'][0].update(untouched='DIFFERS'),
            lambda d: d['lanes'][0].update(digest=''),
            lambda d: d['lanes'][0].update(tampered='MATCHED'),
            lambda d: d['lanes'][0].update(tampered_digest=d['lanes'][0]['digest']),
            lambda d: d['lanes'][1].update(caught=False),
        ]
        for change in changes:
            doc = tamper()
            change(doc)
            with self.subTest(change=change), self.assertRaises(AssertionError):
                admit('self-test', doc)

    def test_the_coverage_listing_parses_and_is_admitted(self):
        doc = parse_coverage(COVERAGE)
        self.assertEqual(doc['count'], 2)
        self.assertEqual(doc['rows'][0]['name'], 'KMeans')
        self.assertEqual(doc['rows'][1]['why'], 'no lane yet')
        admit('coverage', doc)

    def test_a_coverage_listing_without_a_lane_or_its_count_fails(self):
        no_lane = COVERAGE.replace('lane 1  lanes 1', 'lane 0  lanes 0')
        with self.assertRaises(AssertionError):
            admit('coverage', parse_coverage(no_lane))
        with self.assertRaises(AssertionError):
            admit('coverage', parse_coverage(COVERAGE.replace('coverage: 2 rows', 'coverage: 3 rows')))
        for text in ('', COVERAGE.replace('coverage: 2 rows\n', '')):
            with self.assertRaises(AssertionError):
                parse_coverage(text)


class InstalledGuardTests(unittest.TestCase):
    def guard(self, file, version='1', library='mojolearn_core', column=None):
        from contextlib import redirect_stdout
        import io
        import sys
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch
        from qualify_verifier_wheel import INSTALLED_GUARD
        pkg = ModuleType('mojolearn')
        pkg.__file__ = file
        pkg.__version__ = version
        pkg.column = lambda: dict(column or dict(device='cpu', vendor='cpu', numeric_mode='identical'))
        pkg._runtime = SimpleNamespace(LIBRARY_NAME=library)
        out = io.StringIO()
        with patch.dict(sys.modules, {'mojolearn': pkg}), patch.object(sys, 'argv', ['', '1', LIBRARY_RE.pattern]):
            with redirect_stdout(out):
                exec(INSTALLED_GUARD, {})
        return json.loads(out.getvalue())

    def test_the_guard_refuses_a_checkout_and_a_wrong_version(self):
        from pathlib import Path
        import sys
        prefix = Path(sys.prefix).resolve()
        with self.assertRaisesRegex(RuntimeError, 'site-packages'):
            self.guard(str(prefix / 'src/mojolearn/__init__.py'))
        installed = str(prefix / 'lib/site-packages/mojolearn/__init__.py')
        with self.assertRaisesRegex(RuntimeError, 'version'):
            self.guard(installed, version='2')
        got = self.guard(installed)
        self.assertEqual((got['library'], got['vendor'], got['numeric_mode'], got['gpu_arch']),
                         ('mojolearn_core', 'cpu', 'identical', None))

    def test_the_guard_names_the_gpu_target_of_the_loaded_library(self):
        from pathlib import Path
        import sys
        installed = str(Path(sys.prefix).resolve() / 'lib/site-packages/mojolearn/__init__.py')
        got = self.guard(installed, library=PTX_LIBRARY,
                         column=dict(device='gpu', vendor='cuda', numeric_mode='identical'))
        self.assertEqual(got['gpu_arch'], 'sm_80')
        admit_ptx_selection(got)
        got = self.guard(installed, library='mojolearn_core_metal_identical',
                         column=dict(device='gpu', vendor='metal', numeric_mode='identical'))
        self.assertIsNone(got['gpu_arch'])

    def test_the_expanded_api_guard_reads_the_core_listing(self):
        self.assertIn('estimator_names', EXPANDED_API_GUARD)
        self.assertIn('LIBRARY_NAME', EXPANDED_API_GUARD)


class QualifyJobsTests(unittest.TestCase):
    def jobs(self, manifest, scope='cpu-only', quick_doc=None):
        from pathlib import Path
        import tempfile
        from qualify_verifier_wheel import qualify_jobs
        calls = []
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)

            def run(name, command, cwd, json_output=False, allowed_exits=(0,)):
                calls.append((name, command, allowed_exits))
                if name == 'installed':
                    return dict(vendor='cpu', gpu_arch=None, library='mojolearn_core', numeric_mode='identical')
                if name == 'coverage':
                    (output / 'coverage.log').write_text(COVERAGE)
                    return None
                if name == 'verify-quick':
                    return quick_doc or quick(['MATCHED', 'OWED'])
                if name == 'self-test':
                    return tamper()
                return None
            manifest = dict(dict(require_ptx=False, source_commit=None), **manifest)
            qualify_jobs(run, lambda: None, manifest, '/python', Path('/work'), output, scope, None, '1.0')
        return manifest, calls

    def test_the_cpu_scope_runs_coverage_and_the_quick_verify_and_records_owed_lanes(self):
        manifest, calls = self.jobs({})
        self.assertEqual([n for n, _, _ in calls], ['installed', 'loaded-lm-cpu', 'coverage', 'verify-quick'])
        self.assertEqual(calls[2][1][-3:], ['mojolearn', 'verify', '--coverage'])
        self.assertEqual(calls[3][1][-3:], ['verify', '--quick', '--json'])
        self.assertEqual(calls[3][2], (0, 5))
        self.assertEqual(manifest['coverage_counts']['coverage'], dict(rows=2, with_lane=1, with_reference=1))
        self.assertEqual(manifest['coverage_counts']['verify-quick']['verdict'], 'NO REFERENCE')
        self.assertEqual(manifest['unqualified_lanes'], ['lane1'])

    def test_the_one_column_record_drops_the_identity_lane_jobs(self):
        manifest, calls = self.jobs(dict(identity_lanes='recorded-once'))
        self.assertEqual([n for n, _, _ in calls], ['installed', 'loaded-lm-cpu', 'coverage'])
        self.assertNotIn('verify-quick', manifest['coverage_counts'])

    def test_a_failing_quick_verify_stops_the_jobs(self):
        with self.assertRaises(AssertionError):
            self.jobs({}, quick_doc=quick(['MATCHED', 'DIFFERS']))


class ExpandedWheelTests(unittest.TestCase):
    def run_scope(self, scope='expanded', vendor='cuda', devices=None, fail=None, calls=None):
        from pathlib import Path
        calls = [] if calls is None else calls

        def run(name, command, cwd, json_output=False):
            calls.append((name, command))
            if name == fail:
                raise RuntimeError('simulated installed failure')
            return {'estimators': 3} if json_output else None
        result = expanded_checks(run, '/installed/python', Path('/external'), Path('/results'),
                                 vendor=vendor, scope=scope, devices=devices)
        return result, calls

    def test_default_runs_the_listing_and_the_cpu_gpu_language_model_capture(self):
        result, calls = self.run_scope()
        self.assertEqual([n for n, _ in calls], ['expanded-api', 'loaded-lm-cpu', 'loaded-lm-gpu',
                                               'loaded-lm-cpu-gpu-compare'])
        self.assertEqual(calls[0][1], ['/installed/python', '-c', EXPANDED_API_GUARD])
        cpu = calls[1][1]
        self.assertEqual(cpu[1:4], ['-m', 'mojolearn', 'verify-causal-lm'])
        self.assertEqual(cpu[cpu.index('--device') + 1], 'cpu')
        self.assertEqual(cpu[cpu.index('--formats') + 1], 'float32,bfloat16,int8')
        compare = calls[3][1]
        self.assertTrue(compare[compare.index('--compare-left') + 1].endswith('loaded-lm-cpu-capture.json'))
        self.assertTrue(compare[compare.index('--compare-right') + 1].endswith('loaded-lm-gpu-capture.json'))
        self.assertEqual(result['multi_gpu'], 'OWED')
        self.assertFalse(result['release_qualified'])
        self.assertEqual(result['apis'], {'estimators': 3})

    def test_cpu_scope_is_explicit_and_does_not_claim_gpu_proof(self):
        result, calls = self.run_scope(scope='cpu-only', vendor='cpu')
        self.assertEqual([n for n, _ in calls], ['loaded-lm-cpu'])
        self.assertEqual(result['scope'], 'cpu-only')
        self.assertFalse(result['release_qualified'])
        with self.assertRaises(RuntimeError):
            self.run_scope(vendor='cpu')
        with self.assertRaises(RuntimeError):
            self.run_scope(vendor='metal', devices=(0, 1))
        self.assertEqual(self.run_scope(vendor='metal')[0]['multi_gpu'], 'NOT_APPLICABLE')

    def test_two_gpu_scope_is_refused_not_reported_as_checked(self):
        calls = []
        with self.assertRaisesRegex(RuntimeError, 'multi-GPU'):
            self.run_scope(devices=(2, 0), calls=calls)
        self.assertNotIn('distributed', [n for n, _ in calls])

    def test_every_expanded_stage_failure_propagates(self):
        _, calls = self.run_scope()
        for name, _ in calls:
            with self.subTest(name=name):
                with self.assertRaises(RuntimeError):
                    self.run_scope(fail=name)

    def _wheel(self, root, name, members):
        import zipfile
        path = root / name
        with zipfile.ZipFile(path, 'w') as archive:
            for member in members:
                archive.writestr(member, 'inert')
        return path

    def _split_wheels(self, root, plugin_version='0.8.7'):
        core = self._wheel(root, 'mojolearn_core-0.8.7-py3-none-manylinux_2_35_x86_64.whl',
                           ('mojolearn/__main__.py', 'mojolearn/lib/libmojolearn_core.so'))
        plugin = self._wheel(root, f'mojolearn_nvidia-{plugin_version}-py3-none-manylinux_2_35_x86_64.whl',
                             ('mojolearn/lib/libmojolearn_core_sm_89_identical.so',))
        return core, plugin

    def test_source_commit_pin_is_refused_before_install(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from qualify_verifier_wheel import main
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            core, _ = self._split_wheels(root)
            argv = ['qualifier', str(core), '--output', str(root / 'out'), '--expected-source-commit', 'b' * 40]
            with patch('sys.argv', argv), patch('subprocess.Popen') as spawn:
                with self.assertRaises(SystemExit):
                    main()
                spawn.assert_not_called()

    def test_a_wheel_without_the_c_library_is_refused_before_install(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from qualify_verifier_wheel import main
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for members in (('mojolearn/__init__.py', 'mojolearn/_mojolearn_native.so'),
                            ('mojolearn/__main__.py',), ('mojolearn/lib/libmojolearn_core.so',)):
                wheel = self._wheel(root, 'mojolearn_core-0.8.7-py3-none-manylinux_2_35_x86_64.whl', members)
                argv = ['qualifier', str(wheel), '--output', str(root / 'out')]
                with self.subTest(members=members), patch('sys.argv', argv), patch('subprocess.Popen') as spawn:
                    with self.assertRaises(SystemExit):
                        main()
                    spawn.assert_not_called()

    def test_split_plugin_is_installed_with_the_core_and_named_in_the_receipt(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from qualify_verifier_wheel import main
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            core, plugin = self._split_wheels(root)
            argv = ['qualifier', str(core), '--plugin', str(plugin), '--output', str(root / 'out')]
            commands = []

            def spawn(command, **kw):
                commands.append(command)

                class P:
                    pid = 0

                    def wait(self, timeout=None):
                        return 0 if len(commands) == 1 else 1
                return P()
            with patch('sys.argv', argv), patch('subprocess.Popen', side_effect=spawn):
                self.assertEqual(main(), 1)
            install = commands[1]
            self.assertIn(str(core.resolve()), install)
            self.assertIn(str(plugin.resolve()), install)
            receipt = json.loads((root / 'out' / 'results.json').read_text())
            self.assertEqual(receipt['plugins'], [dict(wheel=str(plugin.resolve()), distribution='mojolearn-nvidia',
                                                       wheel_sha256=hashlib.sha256(plugin.read_bytes()).hexdigest())])
            self.assertEqual((receipt['status'], receipt['source_commit']), ('FAILED', None))

    def test_split_plugin_of_another_version_refused_before_install(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from qualify_verifier_wheel import main
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            core, plugin = self._split_wheels(root, plugin_version='0.8.6')
            argv = ['qualifier', str(core), '--plugin', str(plugin), '--output', str(root / 'out')]
            with patch('sys.argv', argv), patch('subprocess.Popen') as spawn:
                with self.assertRaises(SystemExit):
                    main()
                spawn.assert_not_called()

    def _installed(self, root, versions, extra=()):
        """Qualify a fake installed package (--installed-python): the first job reports where it is and the split
        projects' versions, the next fails."""
        from unittest.mock import patch
        from qualify_verifier_wheel import main
        located = dict(package=str(root / 'site' / 'mojolearn'), distributions=versions)
        argv = ['qualifier', '--installed-python', '/venv/bin/python', '--expected-version', '0.9.0',
                '--output', str(root / 'out'), *extra]
        commands = []

        def spawn(command, **kw):
            commands.append(command)
            if len(commands) == 1:
                kw['stdout'].write(json.dumps(located))

            class P:
                pid = 0

                def wait(self, timeout=None):
                    return 0 if len(commands) == 1 else 1
            return P()
        with patch('sys.argv', argv), patch('subprocess.Popen', side_effect=spawn):
            rc = main()
        return rc, commands, json.loads((root / 'out' / 'results.json').read_text())

    def test_installed_python_qualifies_what_pip_resolved_without_installing(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            every = {n: '0.9.0' for n in ALL}
            rc, commands, receipt = self._installed(Path(temp), every)
            self.assertEqual(rc, 1)   # the fake pip check fails; everything before it ran
            self.assertEqual(commands[0][:2], ['/venv/bin/python', '-c'])
            self.assertEqual(commands[1], ['/venv/bin/python', '-m', 'pip', 'check'])
            self.assertFalse(any('install' in c for c in commands if 'pip' in c))
            self.assertEqual(receipt['installed_from']['distributions'], every)
            self.assertIsNone(receipt['source_commit'])
            self.assertIsNone(receipt['wheel_sha256'])

    def test_installed_python_refuses_a_wrong_version_or_a_source_commit_pin(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from qualify_verifier_wheel import main
        with tempfile.TemporaryDirectory() as temp:
            for missing in ('mojolearn-amd', 'mojolearn-core'):
                versions = {n: '0.9.0' for n in ALL}
                versions[missing] = '0.8.99'
                rc, commands, receipt = self._installed(Path(temp) / missing, versions)
                self.assertEqual((rc, len(commands), receipt['status']), (1, 1, 'FAILED'))
                self.assertIn(missing, receipt['reason'])
        argv = ['qualifier', '--installed-python', '/p', '--expected-version', '0.9.0', '--output', '/nonexistent',
                '--expected-source-commit', 'b' * 40]
        with patch('sys.argv', argv), patch('subprocess.Popen') as spawn:
            with self.assertRaises(SystemExit):
                main()
            spawn.assert_not_called()

    def test_vendor_install_does_not_require_other_vendor_or_meta_distributions(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            versions = {'mojolearn': None, 'mojolearn-core': '0.9.0', 'mojolearn-amd': '0.9.0',
                        'mojolearn-nvidia': None}
            rc, commands, receipt = self._installed(Path(temp) / 'vendor', versions)
            # The fake pip check fails; the location admission completed.
            self.assertEqual(len(commands), 2)
            self.assertIn('dependencies failed', receipt['reason'])
            versions['mojolearn-core'] = None
            rc, commands, receipt = self._installed(Path(temp) / 'missing-core', versions)
            self.assertEqual(len(commands), 1)
            self.assertIn('mojolearn-core', receipt['reason'])

    def test_core_wheel_alone_is_a_cpu_install_and_meta_is_required_only_without_it(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            versions = {'mojolearn': None, 'mojolearn-core': '0.9.0', 'mojolearn-amd': None,
                        'mojolearn-nvidia': None}
            rc, commands, receipt = self._installed(Path(temp) / 'cpu', versions)
            self.assertEqual(len(commands), 2)   # admitted; the fake pip check fails
            self.assertIn('dependencies failed', receipt['reason'])
            versions['mojolearn-core'] = None
            rc, commands, receipt = self._installed(Path(temp) / 'nothing', versions)
            self.assertEqual(len(commands), 1)
            self.assertIn("'mojolearn': None", receipt['reason'])
            versions['mojolearn'] = '0.9.0'
            rc, commands, receipt = self._installed(Path(temp) / 'single', versions)
            self.assertEqual(len(commands), 2)

    def test_installed_python_refuses_a_wheel_beside_it(self):
        from unittest.mock import patch
        from qualify_verifier_wheel import main
        argv = ['qualifier', 'x.whl', '--installed-python', '/p', '--expected-version', '1', '--output', '/nonexistent']
        with patch('sys.argv', argv), patch('subprocess.Popen') as spawn:
            with self.assertRaises(SystemExit):
                main()
            spawn.assert_not_called()

    def test_optimized_interpreter_cannot_disable_admission_checks(self):
        import subprocess
        import sys
        from pathlib import Path
        script = Path(__file__).with_name('qualify_verifier_wheel.py')
        result = subprocess.run([sys.executable, '-O', str(script), '--help'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Python -O is refused', result.stderr)

    def test_imported_admission_checks_work_with_optimization(self):
        import os
        from pathlib import Path
        import subprocess
        import sys
        checks = [
            'VerifyQuickAdmissionTests.test_the_headline_cannot_hide_a_cell',
            'TamperAndCoverageAdmissionTests.test_a_missed_tamper_or_a_bad_untouched_run_fails',
            'PTXQualificationTests.test_any_other_library_never_qualifies',
            'InstalledGuardTests.test_the_guard_refuses_a_checkout_and_a_wrong_version',
        ]
        result = subprocess.run(
            [sys.executable, '-O', '-m', 'unittest', *['test_qualify_verifier_wheel.' + name for name in checks]],
            cwd=Path(__file__).parent, env=dict(os.environ, PYTHONOPTIMIZE='1'), capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
