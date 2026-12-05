"""Source-only public-door contracts; no product import or native build."""
import ast
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from boundary_keys_plain import plain  # noqa: E402


def classes_from(path, names, namespace, keep=None):
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    if keep is not None:
        for node in nodes:
            node.body = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name in keep]
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)


class CompositionDoors(unittest.TestCase):
    def setUp(self):
        self.installed = []
        self.calls = []
        self.result = object()
        context = object()
        self.context = context
        ns = dict(
            install_public_outputs=lambda cls: self.installed.append(('outputs', cls)),
            install_fit_tracking=lambda cls, **kw: self.installed.append(('fits', cls)),
            _application_subclass=lambda cls: False,
            _ENCODE_CONTEXT=context,
            # lane host-split-1: RFE and IterativeImputer call the composition host's entry
            _COMPOSITION_CALL=lambda *args: self.calls.append(args) or self.result,
            # _mode.py's `declare as _digest_declare` (the digest tables'
            # once-per-class row, entered by CheckMixin.__init_subclass__): inert.
            _digest_declare=lambda cls: None,
        )
        # Execute the actual class-definition hooks with inert installers, then
        # the actual two public class definitions. No mojolearn import occurs.
        # CheckMixin: PublicOutputsMixin's base (the `check(X)` method, 2026-11-20).
        classes_from(ROOT / 'bindings/mojolearn/_mode.py',
                     {'CheckMixin', 'PublicOutputsMixin', 'SklearnTagsMixin'}, ns, {'__init_subclass__', 'check'})
        ns['_PrepBase'] = ns['_SelectorMixin'] = ns['SklearnTagsMixin']
        classes_from(ROOT / 'bindings/mojolearn/_prep_encode.py', {'RFE', 'IterativeImputer'}, ns)
        self.models = dict(RFE=ns['RFE'](object()), IterativeImputer=ns['IterativeImputer']())
        self.owner_classes = {type(model) for model in self.models.values()}

    def test_actual_definition_hooks_do_not_wrap_composition_classes(self):
        self.assertFalse([row for row in self.installed if row[1] in self.owner_classes])

    def test_public_calls_preserve_arguments_and_return_identity(self):
        x, y, weights = object(), object(), object()
        cases = [
            ('RFE', 'fit', (x, y), {'sample_weight': weights}),
            ('RFE', 'fit_transform', (x, y), {'sample_weight': weights}),
            ('RFE', 'transform', (x,), {}), ('RFE', 'predict', (x,), {}),
            ('RFE', 'predict_proba', (x,), {}), ('RFE', 'decision_function', (x,), {}),
            ('RFE', 'score', (x, y), {}), ('RFE', 'get_support', (True,), {}),
            ('IterativeImputer', 'fit', (x, y), {}),
            ('IterativeImputer', 'fit', (x,), {}),
            ('IterativeImputer', 'fit_transform', (x, y), {}),
            ('IterativeImputer', 'fit_transform', (x,), {}),
            ('IterativeImputer', 'transform', (x,), {}),
        ]
        for owner, operation, args, kwargs in cases:
            with self.subTest(owner=owner, operation=operation):
                self.calls.clear()
                model = self.models[owner]
                self.assertIs(getattr(model, operation)(*args, **kwargs), self.result)
                self.assertEqual(len(self.calls), 1)
                actual_model, actual_operation, actual_args, actual_context = self.calls[0]
                self.assertIs(actual_model, model)
                self.assertEqual(actual_operation, operation)
                self.assertIs(actual_context, self.context)
                self.assertEqual(actual_args[:len(args)], args)
                if kwargs:
                    self.assertIs(actual_args[-1]['sample_weight'], weights)
                if owner == 'IterativeImputer' and operation in ('fit', 'fit_transform') and len(args) == 1:
                    self.assertEqual(actual_args, (x, None))

    def test_uninitialized_inner_context_connects_before_keyword_admission(self):
        source = (ROOT / 'bindings/msel_estimator_native_door.mojo').read_text()
        section = source.split('if keywords is not None:', 1)[1].split('var values = Python.list()', 1)[0]
        self.assertLess(section.index('classical_connect_numpy(context)'),
                        section.index('classical_admit_value(keywords[keys[k]], context)'))
        self.assertIn('py_type(keywords) is not b.dict', section)
        self.assertIn('py_type(keys[k]) is not b.str', section)

    def test_lifecycle_admits_before_conversion_and_dispatch(self):
        source = (ROOT / 'bindings/prep_composition_lifecycle_door.mojo').read_text()
        before = source.split('def composition_before(', 1)[1]
        self.assertLess(before.index('composition_value(args[2][keys[i]], context)'),
                        before.index('classical_check_x(args[0]'))
        self.assertIn('prep_estimator_admit(value,', source)
        self.assertNotIn('model.fit(', source)
        # lane host-split-1 (2026-11-28): the two composition branches are the composition door's
        # (prep_composition_native_call), moved whole out of prep_owner_native_door.mojo.
        owner = (ROOT / 'bindings/prep_composition_native_door.mojo').read_text()
        for kind, entry in [('rfe', 'prep_rfe_call'), ('iterative_imputer', 'prep_iterimp_call')]:
            section = owner.split('if kind == "' + kind + '":', 1)[1].split('elif ', 1)[0]
            self.assertLess(section.index('composition_before('), section.index(entry + '('))
        # The branches run in the estimator's route context (`run`, since the device routes of
        # 2026-11-20; these two lines still named `context`).
        self.assertIn('composition_after_fit(model, args[0], run)', owner)
        self.assertIn('parallel_public_result(result, operation, PythonObject(None), run)', owner)
        family = (ROOT / 'bindings/prep_owner_native_door.mojo').read_text()
        self.assertNotIn('prep_rfe_call', family)
        self.assertNotIn('prep_iterimp_call', family)

    def test_instance_dictionary_type_is_checked_before_iteration(self):
        rel = 'bindings/prep_composition_lifecycle_door.mojo'
        source = plain(rel, (ROOT / rel).read_text())
        fields = source.split('def composition_fields(', 1)[1].split('def composition_require_fitted(', 1)[0]
        descriptor = fields.index('var fields = py_call(plan["fields_get"], model, cls)')
        guard = fields.index('if py_type(fields) is not b.dict:')
        iterate = fields.index('var keys = py_call(b.list, fields)')
        self.assertLess(descriptor, guard)
        self.assertLess(guard, iterate)


if __name__ == '__main__':
    unittest.main()
