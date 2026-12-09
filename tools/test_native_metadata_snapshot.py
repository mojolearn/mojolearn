# SPDX-License-Identifier: Apache-2.0
"""Source guards for known metadata callbacks; not compiled runtime evidence."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def function(path, name):
    source = (ROOT / path).read_text()
    return re.search(rf"^def {name}\(.*?(?=^def |^struct |\Z)", source,
                     flags=re.M | re.S).group()


class NativeMetadataSnapshotSourceTests(unittest.TestCase):
    def test_stacking_member_loop_reuses_metadata(self):
        source = function('bindings/trees_public_meta_door.mojo', '_stacking_fit')
        # The folds run in waves (one unit set per wave of folds, train blocks
        # gathered once per fold for every member, then the test outputs).
        start = source.index('    while f0 < n_folds:')
        waves = source[start:source.index('    if passthrough:')]
        train = waves[:waves.index('for f in range(f0, f1):  # driver-loop: over the wave\'s cv folds (test outputs)')]
        test = waves[len(train):]
        # Regression guard for the demonstrated callbacks/repeated field reads,
        # not a claim that arbitrary PythonObject calls are interpreted Python.
        for pattern in (r'len\((y_full|tr|te)\)', r'trees_address\((Xa|y_full|sw)\)',
                        r'_attr\(model,', r'_view_of_array\('):
            self.assertNotRegex(waves, pattern)
        for name in ('x_view', 'y_view', 'meta_view', 'cols_view', 'native_methods', 'native_widths'):
            self.assertIn('var ' + name + ' =', source[:start])
        self.assertIn('var tr_view =', train[:train.index('for i in range(n_members):')])
        self.assertIn('var te_view =', test[:test.index('for i in range(n_members):')])

    def test_prepared_helpers_use_native_metadata_and_retain_owners(self):
        cases = (
            ('bindings/trees_public_boost_door.mojo', '_gather', ('rows', 'cols')),
            ('bindings/trees_public_boost_door.mojo', '_gather_codes', ('codes', 'rows')),
            ('bindings/trees_public_meta_door.mojo', '_place', ('dst', 'rows')),
            ('bindings/trees_public_meta_door.mojo', '_indicator', ('codes',)),
        )
        for path, name, owners in cases:
            with self.subTest(name=name):
                source = function(path, name)
                # Lane a1b: the helpers take the Arrays themselves and read each
                # one's address slot once (trees_address); no view struct.
                self.assertNotRegex(source, r'len\(|_view_of_array\(')
                # the helpers call the typed glue entry (`_ = xt_<op>(glue, ...)`), not a Python-typed call
                self.assertNotIn('py_call_typed', source)
                after_call = source[source.index('    _ = xt_'):]
                for owner in owners:
                    self.assertIn('    _ = ' + owner + '\n', after_call.replace('  #', '\n#'))

    def test_binary_stacking_output_uses_supplied_shape_and_option(self):
        source = function('bindings/trees_public_meta_door.mojo', '_stack_out')
        self.assertNotIn('_attr(', source)
        self.assertNotIn('_rows(', source)
        self.assertIn('n: Int, binary: Bool', source)

    # TOMBSTONE: test_admission_reads_shape_and_strides_once (classical_labels _view_of_array / _view_of_buffer) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear: the helpers are gone (bindings/admitted_input_unpack.mojo admit_c_view reads the exporter's view once).

    def test_known_array_lengths_do_not_reappear_in_glue(self):
        for path, names in (
            ('bindings/trees_public_boost_door.mojo', ('_gather', '_gather_codes', '_gather_vec', '_acc_cols')),
            # `_acc_cols_w` deleted (audit A7, wave 5: dead code, no caller); `_indicator` deleted by wave 4i
            # (OneVsRest's indicators are ensemble/ensemble_member.mojo `_fit_ovr`'s `xt_indicator_codes`).
            ('bindings/trees_public_meta_door.mojo', ('_place', '_splits')),
        ):
            for name in names:
                with self.subTest(name=name):
                    self.assertNotRegex(function(path, name), r'len\((rows|cols|codes)\)')


if __name__ == '__main__':
    unittest.main()
