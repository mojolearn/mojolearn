#!/usr/bin/env python3
"""Run GPU RF/ET, linear, scoring and scaler smoke checks with NumPy imports blocked.

The package under test is the shipped Python adapter over the core's C library (source tree
python_capi/mojolearn_capi, installed as the import package `mojolearn`), which works without NumPy through its
Array type. Run with an installed wheel (--installed, no PYTHONPATH) for wheel qualification, or with
PYTHONPATH=python_capi and MOJOLEARN_LIB_DIR set for a source-tree correctness check. Requires a GPU column unless
--no-gpu. This is deliberately not a performance benchmark.

old-python-core r3 L (2026-12-08): converted from the old package (bindings/mojolearn, deleted). Its wheel-layout
part (gpu_plugins' exact split-plugin pins) went with it: the C library ships one library per column
(`column()` names the loaded one), and tools/ops/capi_wheel.py audits the split projects' Requires-Dist itself.
"""
import argparse, importlib, importlib.abc, importlib.metadata, pathlib, sys, json, re


def metadata_errors(required, extras):
 """Allow optional NumPy / test / framework extras, never a base dependency.

 This audit runs in a clean environment, so it uses only the standard library. `required` is the Requires-Dist list
 of the distribution that owns the package files (mojolearn on macOS, mojolearn-core on Linux: both have no base
 dependency; the file-free mojolearn and the vendor wheels are audited by tools/ops/capi_wheel.py).
 """
 errors = []
 for dependency in required:
  name, separator, marker = dependency.partition(';')
  def gated(allowed):
   return bool(separator) and any(extra in extras
                                  and re.fullmatch(r"\s*extra\s*==\s*[\"']" + extra + r"[\"']\s*", marker)
                                  for extra in allowed)
  # NumPy is the `numpy` extra (outputs as numpy arrays) and part of the `test` extra; pytest only in `test`.
  optional_numpy = re.fullmatch(r"numpy(?:\s*[<>=!~].*)?", name.strip(), re.I) and gated(('numpy', 'test'))
  optional_test = re.fullmatch(r"(pytest|pytest-xdist)(?:\s*[<>=!~].*)?", name.strip(), re.I) and gated(('test',))
  # torch belongs only to the declared torch extra; it is no base dependency. (Lane onnx-port, 2026-12-10: onnx and
  # onnxscript are no requirement at all any more: the core reads and writes .onnx itself.)
  # anndata and mudata belong only to the `anndata` extra (the AnnData and MuData front-ends).
  framework = re.match(r"\s*(torch|max|anndata|mudata)(?=\s*[<>=!~]|\s*$)", name, re.I)
  framework_extra = ({"max": "max", "anndata": "anndata", "mudata": "anndata"}.get(framework.group(1).lower(), "torch")
                     if framework else None)
  optional_framework = framework and gated((framework_extra,))
  if not (optional_numpy or optional_test or optional_framework):
   errors.append('unexpected runtime requirement: ' + dependency)
 return errors


def main():
 parser = argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--no-gpu", action="store_true")
 parser.add_argument("--installed", action="store_true")
 args = parser.parse_args()
 class RejectNumpy(importlib.abc.MetaPathFinder):
  def find_spec(self, fullname, path=None, target=None):
   if fullname=='numpy' or fullname.startswith('numpy.'):
    # The error an install without NumPy raises.
    raise ModuleNotFoundError("No module named 'numpy' (blocked for runtime qualification)", name='numpy')
 sys.meta_path.insert(0,RejectNumpy())
 # the installed wheel's import name is `mojolearn`; the source tree's is the generator's `mojolearn_capi`
 package = 'mojolearn' if args.installed else 'mojolearn_capi'
 ml = importlib.import_module(package)
 if args.installed:
  try:
   importlib.metadata.distribution('numpy')
  except importlib.metadata.PackageNotFoundError:
   pass
  else:
   raise AssertionError('Installed qualification requires a clean environment without NumPy')
  assert pathlib.Path(ml.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix).resolve()), ml.__file__
  owners = importlib.metadata.packages_distributions().get(package, [])
  assert len(set(owners)) == 1, 'expected one installed distribution owning %s, found %r' % (package, owners)
  distribution = importlib.metadata.distribution(owners[0])  # mojolearn-core on Linux, mojolearn on macOS
  errors = metadata_errors(distribution.requires or [], distribution.metadata.get_all('Provides-Extra', []))
  assert not errors, errors
 column = ml.column()
 if args.no_gpu:
  assert ml.Array.from_list([1, 2], '<i4').tolist() == [1, 2]
  print(json.dumps(dict(numpy_loaded=False, package_file=ml.__file__, column=column,
                        scope='import and Array only; GPU not tested')))
  sys.exit(0)
 assert column['device'] == 'gpu', 'no GPU column loaded: %r' % (column,)
 X=ml.Array.from_list([[float(i),float(i%3)] for i in range(16)],'<f4')
 y=ml.Array.from_list([i%2 for i in range(16)],'<i4')
 results=[]
 for cls in (ml.RandomForestClassifier,ml.ExtraTreesClassifier):
  m=cls(n_estimators=2,max_depth=2,numeric_mode='identical')
  m.fit(X,y)
  pred=m.predict(X)
  score=ml.metrics.accuracy_score(y,pred,numeric_mode='identical')
  results.append(dict(estimator=cls.__name__,shape=pred.shape,score=score))
 for cls in (ml.StandardScaler,ml.MinMaxScaler):
  m=cls(numeric_mode='identical');out=m.fit_transform(X);restored=m.inverse_transform(out)
  assert out.shape==X.shape and restored.shape==X.shape
  results.append(dict(estimator=cls.__name__,shape=out.shape))
 target=ml.Array.from_list([float(i%2) for i in range(16)],'<f4')
 for cls in (ml.LinearRegression,ml.Ridge):
  m=cls(numeric_mode='identical').fit(X,target)
  pred=m.predict(X)
  assert type(pred) is ml.Array and type(m.coef_) is ml.Array and pred.shape==(16,)
  results.append(dict(estimator=cls.__name__,shape=pred.shape,score=m.score(X,target)))
 folds=ml.cross_val_score(ml.RandomForestClassifier(n_estimators=2,max_depth=2,numeric_mode='identical'),X,y,cv=2)
 scores=folds.tolist() if hasattr(folds,'tolist') else list(folds)
 assert len(scores)==2, scores
 results.append(dict(operation='cross_val_score',scores=scores))
 assert not any(n=='numpy' or n.startswith('numpy.') for n in sys.modules)
 print(json.dumps(dict(numpy_loaded=False,scope='GPU correctness smoke, not timing',package_file=ml.__file__,
                       column=column,results=results)))


if __name__ == '__main__':
 main()
